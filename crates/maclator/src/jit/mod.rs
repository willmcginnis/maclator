//! JIT runtime: code cache, dispatcher, block chaining, indirect-branch
//! cache, invalidation. Blocks can also come from the AOT cache (`aot.rs`).

pub mod signal_budget_selftest;
pub mod emit;
pub mod selftest;
pub mod fp_mode_selftest;
pub mod loop_selftest;
pub mod budget_flags_selftest;
pub mod csel_selftest;

use emit::{StubKind, Unit, EXIT_CONTINUE, EXIT_PENDING, EXIT_SVC, HELPER_COMMPAGE, HELPER_INTERP};
use iced_x86::BlockEncoderOptions;
use maclator_core::cpu::Cpu;
use maclator_core::interp::{self, Exit};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

/// Cheap multiplicative hasher for u64 keys (guest pcs / host addresses).
#[derive(Default, Clone, Copy)]
pub struct Fx(u64);
impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0.rotate_left(5) ^ x as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}
type FastMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<Fx>>;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use crate::forksync::{FMutex, FRwLock};
use crate::forksync::FOnceLock;

/// Entries in each thread's indirect-branch translation cache.
pub const IBTC_SIZE: usize = 32768;

const CODE_CACHE_SIZE: u64 = 4 << 30;

std::arch::global_asm!(
    ".globl _maclator_jit_enter_register",
    ".globl _maclator_jit_enter_memory",
    ".globl _maclator_jit_exit_register",
    ".globl _maclator_jit_exit_memory",
    ".p2align 4",
    "_maclator_jit_enter_register:",
    "push rbp",
    "mov rbp, rsp",
    "push rbx",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "sub rsp, 8",
    "mov r15, rdi",
    "mov r14, [r15 + {budget}]",
    "jmp rsi",
    ".p2align 4",
    "_maclator_jit_enter_memory:",
    "push rbp",
    "mov rbp, rsp",
    "push rbx",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "sub rsp, 8",
    "mov r15, rdi",
    "jmp rsi",
    ".p2align 4",
    "_maclator_jit_exit_register:",
    "mov [r15 + {budget}], r14",
    "_maclator_jit_exit_memory:",
    "add rsp, 8",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbx",
    "pop rbp",
    "ret",
    budget = const maclator_core::cpu::off::BUDGET,
);

extern "C" {
    fn maclator_jit_enter_register(cpu: *mut Cpu, code: u64);
    fn maclator_jit_enter_memory(cpu: *mut Cpu, code: u64);
    fn maclator_jit_exit_register();
    fn maclator_jit_exit_memory();
}

#[inline(always)]
unsafe fn maclator_jit_enter(cpu: *mut Cpu, code: u64) {
    if emit::register_budget() {
        maclator_jit_enter_register(cpu, code);
    } else {
        maclator_jit_enter_memory(cpu, code);
    }
}

pub struct CodeCache {
    base: u64,
    end: u64,
    /// Code grows up from `base`.
    code_ptr: AtomicU64,
    /// Chaining slots grow down from `end`.
    slot_ptr: AtomicU64,
}

static CODE: FOnceLock<Option<CodeCache>> = FOnceLock::new();
/// guest pc -> host code
pub(crate) static BLOCKS: FRwLock<Option<FastMap<u64, u64>>> = FRwLock::new(None);
pub(crate) static TRANSLATE: FMutex<()> = FMutex::new(());
static EPOCH: AtomicU64 = AtomicU64::new(0);
pub static JIT_ENABLED: AtomicBool = AtomicBool::new(true);

/// One translated unit: the guest range it was built from and where its code lives.
struct UnitRec {
    entry: u64,
    host: u64,
    /// Guest byte range [lo, hi) the unit's instructions may come from.
    lo: u64,
    hi: u64,
    alive: bool,
}

/// Bookkeeping that makes invalidation precise: which units cover which guest
/// pages, which chained exit slots jump into which unit, and each slot's
/// default (return-to-dispatcher) continuation.
#[derive(Default)]
pub(crate) struct JitIndex {
    units: Vec<UnitRec>,
    /// 16 KiB guest page -> unit ids overlapping it.
    pages: FastMap<u64, Vec<u32>>,
    /// unit entry host address -> chain slots currently pointing at it.
    incoming: FastMap<u64, Vec<u64>>,
    slot_cont: FastMap<u64, u64>,
}

pub(crate) static INDEX: FMutex<Option<JitIndex>> = FMutex::new(None);

/// One thread's indirect-branch table, guest pc -> host code: read by that thread's generated code (emit.rs, `indirect`),
/// filled by its dispatcher, and emptied of dropped blocks by whichever thread drops them (`forget_in_tables`). So its
/// words are atomics here; generated code reads them as plain words.
struct Ibtc(Box<[[AtomicU64; 2]]>);

/// Every live thread's indirect-branch table, by address (`forget_in_tables`). In a fork's child only the forking
/// thread's table is kept (`reset_in_child`).
pub(crate) static TABLES: FMutex<Vec<usize>> = FMutex::new(Vec::new());

impl Ibtc {
    fn new() -> Self {
        let t: Box<[[AtomicU64; 2]]> = (0..IBTC_SIZE).map(|_| [AtomicU64::new(1), AtomicU64::new(0)]).collect();
        TABLES.lock().unwrap().push(t.as_ptr() as usize);
        Ibtc(t)
    }
}

impl Drop for Ibtc {
    fn drop(&mut self) {
        let me = self.0.as_ptr() as usize;
        TABLES.lock().unwrap_or_else(|e| e.into_inner()).retain(|&t| t != me);
    }
}

/// A key no branch can match in slot `i` of a table: a pc that equal to it would be looked up in slot `i ^ 1`. What an
/// invalidation leaves in a slot it clears, with the slot's host word as it was (`forget_in_tables`).
fn cleared_key(i: usize) -> u64 {
    ((i ^ 1) as u64) << 2
}

/// Take the dropped blocks at `pcs` out of every thread's indirect-branch table, as QEMU and FEX-Emu clear every vCPU's or
/// thread's lookup cache of what they drop: no thread's next indirect branch to one of them runs the old code, however long
/// it stays in generated code. Only the key is changed, to one no branch can match there (`cleared_key`), and the host
/// word is left as it was, so a thread that has just matched the key still jumps to code that exists (translated code is
/// never freed): that one branch is the window every translator leaves. Called once the blocks have left BLOCKS (under its
/// write lock), so an entry a dispatcher puts in its table under the read lock (`lookup_for_dispatch`) is for a block
/// still there, or is cleared here. Past FORGET_ALL blocks, every key of every table is cleared instead: one store per
/// slot, not a compare-and-swap per block per table, while TRANSLATE and INDEX are held.
fn forget_in_tables(pcs: &[u64]) {
    if pcs.is_empty() {
        return;
    }
    let tables = TABLES.lock().unwrap();
    for &t in tables.iter() {
        let t = t as *const [AtomicU64; 2];
        if pcs.len() > FORGET_ALL {
            for i in 0..IBTC_SIZE {
                unsafe { (*t.add(i))[0].store(cleared_key(i), Ordering::Release) };
            }
            continue;
        }
        for &pc in pcs {
            let i = ((pc >> 2) as usize) & (IBTC_SIZE - 1);
            let key = unsafe { &(*t.add(i))[0] };
            let _ = key.compare_exchange(pc, cleared_key(i), Ordering::SeqCst, Ordering::Relaxed);
        }
    }
}

/// See forget_in_tables.
const FORGET_ALL: usize = IBTC_SIZE / 8;

/// In a fork's child: only the forking thread's indirect-branch table is in use there (the parent's other threads are not
/// in the child, and their tables, never freed there, are dead memory), so TABLES keeps only it, and an invalidation in the
/// child writes to no other (each such write would copy a page of the parent's).
pub(crate) fn reset_in_child() {
    let mine = IBTC.with(|t| t.borrow().as_ref().map(|t| t.0.as_ptr() as usize));
    TABLES.lock().unwrap().retain(|&t| Some(t) == mine);
}
static STATS_BLOCKS: AtomicU64 = AtomicU64::new(0);
static STATS_INSNS: AtomicU64 = AtomicU64::new(0);
static STATS_FALLBACK: AtomicU64 = AtomicU64::new(0);

static STATS_TRANSLATE_NS: AtomicU64 = AtomicU64::new(0);
static STATS_INTERP_BLOCKS: AtomicU64 = AtomicU64::new(0);
static STATS_JIT_ENTRIES: AtomicU64 = AtomicU64::new(0);

/// Executions of a block in the interpreter before it is JIT-compiled.
fn hot_threshold() -> u32 {
    static T: FOnceLock<u32> = FOnceLock::new();
    *T.get_or_init(|| std::env::var("MACLATOR_JIT_THRESHOLD").ok().and_then(|v| v.parse().ok()).unwrap_or(24))
}

thread_local! {
    static HOT: RefCell<FastMap<u64, u32>> = RefCell::new(FastMap::default());
    static PENDING: Cell<Option<Exit>> = const { Cell::new(None) };
    static IBTC: RefCell<Option<Ibtc>> = const { RefCell::new(None) };
    static MY_EPOCH: Cell<u64> = const { Cell::new(0) };
    /// Blocks whose code could not be read to translate them, with the calls to `translate` left before it tries to
    /// read them again: both the dispatcher's tiering and its chaining ask, and neither retries the read at
    /// every turn.
    static UNREADABLE: RefCell<FastMap<u64, u32>> = RefCell::new(FastMap::default());
}

/// True for an errno that means the kernel REFUSED a MAP_JIT mapping, rather than ran out of room
/// for it. macOS's Seatbelt operation `dynamic-code-generation` is what denies one, and 27's own
/// profile for sandboxd denies it: measured on 27.0.1, every anonymous MAP_JIT mmap under
/// `(deny dynamic-code-generation)` fails with EINVAL -- the same errno Rosetta 2 prints as
/// "unable to mmap ExecutableHeap: 22" before it aborts. EPERM and EACCES are here because the
/// refusal is a policy decision and the kernel may report it either way; EACCES is also what an
/// RWX anonymous mapping without MAP_JIT returns.
///
/// A process denied dynamic code generation can still run. It must not translate.
///
/// EINVAL is the widest of the three, and it is the cost of this design: mmap also returns EINVAL
/// for a malformed request. So a future bug in THIS call -- a bad length, a bad flag combination --
/// would show up as the one refusal line and a slow interpreted run, not as an abort. That is the
/// trade taken deliberately, because EINVAL is the errno the real policy was measured to produce;
/// if the refusal line ever appears on a host with no such profile, suspect the arguments here
/// before suspecting the sandbox.
fn is_refusal(errno: i32) -> bool {
    errno == libc::EPERM || errno == libc::EACCES || errno == libc::EINVAL
}

/// Map `len` bytes of RWX anonymous MAP_JIT space for translated code. None ONLY when the kernel
/// refused the mapping, and then one line says so. Any other mmap failure aborts with the message
/// this code has always used: a refusal is a configuration the process can live with (in the
/// interpreter: see `cache_ready`), and an allocation failure is not, so an operator should see it.
///
/// It reads and writes no global, so a test can drive both outcomes directly, in process.
fn map_code_cache(len: u64) -> Option<CodeCache> {
    // MAP_JIT: macOS 27's x86 kernel refuses an anonymous mapping that asks for write and
    // execute at creation (EACCES) unless it is a JIT mapping. On x86 the region stays RWX.
    let p = unsafe {
        libc::mmap(std::ptr::null_mut(), len as usize, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_ANON | libc::MAP_PRIVATE | libc::MAP_JIT, -1, 0)
    };
    if p == libc::MAP_FAILED {
        let e = std::io::Error::last_os_error();
        let errno = e.raw_os_error().unwrap_or(0);
        assert!(is_refusal(errno), "cannot allocate the JIT code cache: {e}");
        eprintln!("[maclator] the JIT code cache was refused: mmap MAP_JIT {len:#x} failed with {e} (errno {errno}); running in the interpreter");
        return None;
    }
    let base = p as u64;
    Some(CodeCache { base, end: base + len, code_ptr: AtomicU64::new(base), slot_ptr: AtomicU64::new(base + len) })
}

/// The JIT code cache, mapped once, or None when the kernel refused it.
pub fn try_code_cache() -> Option<&'static CodeCache> {
    CODE.get_or_init(|| map_code_cache(CODE_CACHE_SIZE)).as_ref()
}

pub fn code_cache() -> &'static CodeCache {
    try_code_cache().expect("the JIT code cache was refused, so the interpreter should be running")
}

impl CodeCache {
    /// Reserve `len` bytes of code space (16-byte aligned).
    pub fn alloc(&self, len: u64) -> u64 {
        let len = (len + 15) & !15;
        let p = self.code_ptr.fetch_add(len, Ordering::SeqCst);
        if p + len > self.slot_ptr.load(Ordering::SeqCst) {
            panic!("maclator: JIT code cache exhausted");
        }
        crate::memlimit::check();
        p
    }
    /// Reserve `len` bytes of code space (16-byte aligned) at `at`, the cursor the caller read, if no other allocation has
    /// moved the cursor since: `at`, or None.
    pub fn alloc_at(&self, at: u64, len: u64) -> Option<u64> {
        let len = (len + 15) & !15;
        self.code_ptr.compare_exchange(at, at + len, Ordering::SeqCst, Ordering::SeqCst).ok()?;
        if at + len > self.slot_ptr.load(Ordering::SeqCst) {
            panic!("maclator: JIT code cache exhausted");
        }
        crate::memlimit::check();
        Some(at)
    }
    pub fn cursor(&self) -> u64 {
        self.code_ptr.load(Ordering::SeqCst)
    }
    pub fn contains(&self, a: u64) -> bool {
        a >= self.base && a < self.end
    }
    /// Bytes handed out, code and chaining slots: the part of the cache the process has written.
    fn committed(&self) -> u64 {
        (self.code_ptr.load(Ordering::Relaxed) - self.base) + (self.end - self.slot_ptr.load(Ordering::Relaxed))
    }
}

/// Bytes of the JIT code cache in use; 0 before it exists.
pub fn code_committed() -> u64 {
    CODE.get().and_then(Option::as_ref).map_or(0, CodeCache::committed)
}

pub fn lookup(pc: u64) -> Option<u64> {
    BLOCKS.read().unwrap().as_ref().and_then(|m| m.get(&pc).copied())
}

/// Register externally produced code (AOT) for `pc`.
pub fn register_block(pc: u64, host: u64) {
    let mut g = BLOCKS.write().unwrap();
    g.get_or_insert_with(FastMap::default).entry(pc).or_insert(host);
}

/// Register a complete AOT image without taking the global write lock for
/// every block. Keep any live JIT translation that was already published.
pub fn register_blocks(blocks: impl ExactSizeIterator<Item = (u64, u64)>) {
    let mut g = BLOCKS.write().unwrap();
    let map = g.get_or_insert_with(FastMap::default);
    map.reserve(blocks.len());
    for (pc, host) in blocks {
        map.entry(pc).or_insert(host);
    }
}

// ---------------- helpers called from generated code ----------------

static HIST_ON: FOnceLock<bool> = FOnceLock::new();
fn hist_on() -> bool {
    *HIST_ON.get_or_init(|| std::env::var_os("MACLATOR_FALLBACK_HIST").is_some())
}
pub(crate) static HIST: FMutex<Option<HashMap<String, u64>>> = FMutex::new(None);
static HIST_N: AtomicU64 = AtomicU64::new(0);

/// Count executions of instructions that fall back to the interpreter, by mnemonic,
/// and periodically write the top of the histogram to /tmp/maclator-hist-<pid>.txt.
fn note_fallback_exec(insn: u32) {
    thread_local! { static TICK: Cell<u32> = const { Cell::new(0) }; }
    // Sample 1 in 16 executions to keep the overhead small.
    let t = TICK.with(|c| { c.set(c.get().wrapping_add(1)); c.get() });
    if t % 16 != 0 {
        return;
    }
    let text = maclator_core::disasm::disasm(insn);
    // mnemonic plus operand shape (register numbers and immediates collapsed)
    let mn: String = text.chars().map(|c| if c.is_ascii_digit() { 'N' } else { c }).collect::<String>().split_whitespace().collect::<Vec<_>>().join(" ");
    let mn = if mn.len() > 60 { mn[..60].to_string() } else { mn };
    let mut g = HIST.lock().unwrap();
    *g.get_or_insert_with(HashMap::new).entry(mn).or_insert(0) += 1;
    if HIST_N.fetch_add(1, Ordering::Relaxed) % 5_000 == 4_999 {
        let mut v: Vec<_> = g.as_ref().unwrap().iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        let mut out = String::new();
        for (k, n) in v.iter().take(60) {
            out.push_str(&format!("{n:>12} {k}\n"));
        }
        let _ = std::fs::write(format!("/tmp/maclator-hist-{}.txt", std::process::id()), out);
    }
}

/// Tests: a function called once, on the thread the interpreter runs on, when it is called for the instruction at
/// TEST_INTERP_HOOK_AT (0: none), before that instruction runs, so a test can change code while that thread is inside a
/// translated block (its address in TEST_INTERP_HOOK, a `fn()`).
#[cfg(test)]
pub(crate) static TEST_INTERP_HOOK_AT: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
pub(crate) static TEST_INTERP_HOOK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

extern "C" fn helper_interp(cpu: *mut Cpu, insn: u32, pc: u64) -> u64 {
    if hist_on() {
        note_fallback_exec(insn);
    }
    #[cfg(test)]
    if pc != 0 && pc == TEST_INTERP_HOOK_AT.load(Ordering::SeqCst) {
        let f = TEST_INTERP_HOOK.swap(0, Ordering::SeqCst);
        if f != 0 {
            TEST_INTERP_HOOK_AT.store(0, Ordering::SeqCst);
            let f: fn() = unsafe { std::mem::transmute::<usize, fn()>(f) };
            f();
        }
    }
    let cpu = unsafe { &mut *cpu };
    cpu.pc = pc;
    match interp::exec(cpu, insn) {
        Ok(()) => 0,
        Err(e) => {
            PENDING.with(|p| p.set(Some(e)));
            cpu.exit_reason = EXIT_PENDING;
            1
        }
    }
}

extern "C" fn helper_commpage(addr: u64) -> u64 {
    maclator_core::mem::host(addr) as u64
}

pub fn commpage_checks() -> bool {
    maclator_core::mem::COMMPAGE_REDIRECT.load(Ordering::Relaxed) != 0
}

/// Read guest instruction words, verifying page readability once per page.
pub fn guest_reader() -> impl Fn(u64) -> Option<u32> {
    let last_ok = Cell::new(u64::MAX);
    move |a: u64| {
        let page = a & !0xfff;
        if last_ok.get() != page {
            let mut b = [0u8; 4];
            if !crate::guestmem::read(a, &mut b) {
                return None;
            }
            last_ok.set(page);
        }
        Some(unsafe { std::ptr::read_unaligned(a as *const u32) })
    }
}

// ---------------- translation ----------------

fn verify_mode() -> bool {
    static V: FOnceLock<bool> = FOnceLock::new();
    *V.get_or_init(|| std::env::var_os("MACLATOR_JIT_VERIFY").is_some())
}

fn emit_unit(pc: u64, slot_padding: usize) -> Unit {
    let mut u = Unit::new(StubKind::Patchable, commpage_checks());
    u.slot_padding = slot_padding;
    u.no_internal_jumps = verify_mode();
    let l = u.a.create_label();
    u.labels.insert(pc, l);
    let read = guest_reader();
    emit::emit_block(&mut u, pc, &read);
    u.finish();
    u
}

/// The host code for the block at `pc`, translated now; None when the instruction at `pc` cannot be read through
/// guestmem::read. A block built there would be nothing but an exit back to `pc`, which the dispatcher would enter
/// again forever. The guest may still be able to execute it -- a policy
/// that refuses mach_vm_read_overwrite on this task refuses a page the interpreter, which loads code directly, reads
/// -- so the caller interprets the block instead, and a genuinely bad address faults there as it always has. After a
/// failed read, the next `hot_threshold()` calls for that block on this thread answer None without reading.
fn translate(pc: u64) -> Option<u64> {
    let waiting = UNREADABLE.with(|u| match u.borrow_mut().get_mut(&pc) {
        Some(n) if *n > 0 => {
            *n -= 1;
            true
        }
        _ => false,
    });
    if waiting {
        return None;
    }
    let t0 = std::time::Instant::now();
    let r = translate_inner(pc);
    STATS_TRANSLATE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if r.is_none() {
        UNREADABLE.with(|u| u.borrow_mut().insert(pc, hot_threshold()));
    }
    r
}

fn translate_inner(pc: u64) -> Option<u64> {
    let _g = TRANSLATE.lock().unwrap();
    if let Some(h) = lookup(pc) {
        return Some(h);
    }
    if guest_reader()(pc).is_none() {
        return None;
    }
    let cc = code_cache();
    // The unit is assembled for the address it will run at, the cache's cursor, and takes that space only if the cursor
    // has not moved: a translation file's code copied into the cache by another thread (aot::load_file, which does not
    // take this lock: it loads under aot::IMAGES, which is taken after it) may have moved it in between, and the unit is
    // then assembled again at the new cursor.
    let (u, res, at) = loop {
        let ip = cc.cursor();
        // Assemble; if the slot table isn't 8-byte aligned, redo with padding so
        // slot patches are single aligned stores.
        let mut u = emit_unit(pc, 0);
        let mut res = u.a.assemble_options(ip, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).expect("assemble");
        if let Some(first) = u.first_slot {
            let at = res.label_ip(&first).expect("slot label");
            if at % 8 != 0 {
                let pad = (8 - (at % 8)) as usize;
                u = emit_unit(pc, pad);
                res = u.a.assemble_options(ip, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).expect("assemble");
            }
        }
        #[cfg(test)]
        before_code_alloc();
        if let Some(at) = cc.alloc_at(ip, res.inner.code_buffer.len() as u64) {
            break (u, res, at);
        }
    };
    STATS_BLOCKS.fetch_add(1, Ordering::Relaxed);
    STATS_INSNS.fetch_add(u.insns_translated, Ordering::Relaxed);
    STATS_FALLBACK.fetch_add(u.insns_fallback, Ordering::Relaxed);
    let bytes = &res.inner.code_buffer;
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
    let mut ix_guard = INDEX.lock().unwrap();
    let ix = ix_guard.get_or_insert_with(JitIndex::default);
    for s in &u.finished_stubs {
        let cont = res.label_ip(&s.cont).expect("stub label");
        let slot = res.label_ip(&s.slot).expect("slot label");
        unsafe { std::ptr::write_volatile(slot as *mut u64, cont) };
        ix.slot_cont.insert(slot, cont);
    }
    crate::aot::note_translated(pc);
    let (mut lo, mut hi) = (pc, pc);
    for &lpc in u.labels.keys() {
        lo = lo.min(lpc);
        hi = hi.max(lpc);
    }
    // The last block can run up to MAX_BLOCK_INSNS instructions past its label.
    let hi = hi + (emit::MAX_BLOCK_INSNS as u64 + 1) * 4;
    let id = ix.units.len() as u32;
    ix.units.push(UnitRec { entry: pc, host: at, lo, hi, alive: true });
    for page in (lo >> 14)..=((hi - 1) >> 14) {
        ix.pages.entry(page).or_default().push(id);
    }
    drop(ix_guard);
    let mut g = BLOCKS.write().unwrap();
    g.get_or_insert_with(FastMap::default).insert(pc, at);
    Some(at)
}

/// For the selftests, whose code is in pages of their own that always read.
fn lookup_or_translate(pc: u64) -> u64 {
    lookup(pc).or_else(|| translate(pc)).expect("the selftest's own code could not be read")
}

/// Drop the translations built from guest code in [addr, addr+len) (self-modifying code,
/// JIT-generated code being rewritten). Chained jumps into dropped units are reset to
/// return to the dispatcher; threads currently inside old code leave it through their
/// exit slots, at their next indirect branch (the dropped blocks are taken out of every thread's
/// indirect-branch table: `forget_in_tables`) and at their next ISB (the epoch has moved: emit.rs, `isb`).
pub fn invalidate_range(addr: u64, len: u64) {
    let _g = TRANSLATE.lock().unwrap();
    let mut ix_guard = INDEX.lock().unwrap();
    let end = addr.saturating_add(len.max(1));
    drop_translation_files_in(ix_guard.as_mut(), addr, end);
    let Some(ix) = ix_guard.as_mut() else { return };
    let (p0, p1) = (addr >> 14, (end - 1) >> 14);
    let mut victims: Vec<u32> = Vec::new();
    if p1 - p0 < ix.pages.len() as u64 {
        for p in p0..=p1 {
            if let Some(v) = ix.pages.get(&p) {
                victims.extend(v.iter().copied());
            }
        }
    } else {
        for (p, v) in ix.pages.iter() {
            if *p >= p0 && *p <= p1 {
                victims.extend(v.iter().copied());
            }
        }
    }
    victims.retain(|&id| {
        let u = &ix.units[id as usize];
        u.alive && u.lo < end && u.hi > addr
    });
    if victims.is_empty() {
        return;
    }
    victims.sort_unstable();
    victims.dedup();
    if std::env::var_os("MACLATOR_TRACE").is_some() {
        eprintln!("[maclator] invalidating {} units ({:#x}+{:#x})", victims.len(), addr, len);
    }
    let mut blocks = BLOCKS.write().unwrap();
    let mut pcs = Vec::with_capacity(victims.len());
    for id in victims {
        let (entry, host) = {
            let u = &mut ix.units[id as usize];
            u.alive = false;
            (u.entry, u.host)
        };
        pcs.push(entry);
        if let Some(m) = blocks.as_mut() {
            if m.get(&entry) == Some(&host) {
                m.remove(&entry);
            }
        }
        if let Some(slots) = ix.incoming.remove(&host) {
            for slot in slots {
                if let Some(cont) = ix.slot_cont.get(&slot) {
                    unsafe { std::ptr::write_volatile(slot as *mut u64, *cont) };
                }
            }
        }
    }
    drop(blocks);
    forget_in_tables(&pcs);
    // Stale pages entries (dead units) are dropped lazily.
    for p in p0..=p1.min(p0 + 64) {
        if let Some(v) = ix.pages.get_mut(&p) {
            let units = &ix.units;
            v.retain(|&id| units[id as usize].alive);
        }
    }
    EPOCH.fetch_add(1, Ordering::SeqCst);
}

/// Drop the blocks of every translation file whose image overlaps [addr, end) (aot::take_translated_overlapping), under
/// TRANSLATE and INDEX: all of each such image's blocks, since a file's blocks jump straight to one another inside its
/// code, where no single link can be undone. A chained slot into a dropped block goes back to the dispatcher.
fn drop_translation_files_in(ix: Option<&mut JitIndex>, addr: u64, end: u64) {
    let images = crate::aot::take_translated_overlapping(addr, end);
    if images.is_empty() {
        return;
    }
    let mut gone = Vec::new();
    let mut pcs = Vec::new();
    if let Some(m) = BLOCKS.write().unwrap().as_mut() {
        m.retain(|&pc, &mut host| {
            let stale = images.iter().any(|&(s, e)| pc >= s && pc < e);
            if stale {
                gone.push(host);
                pcs.push(pc);
            }
            !stale
        });
    }
    forget_in_tables(&pcs);
    if let Some(ix) = ix {
        for host in gone {
            if let Some(slots) = ix.incoming.remove(&host) {
                for slot in slots {
                    if let Some(cont) = ix.slot_cont.get(&slot) {
                        unsafe { std::ptr::write_volatile(slot as *mut u64, *cont) };
                    }
                }
            }
        }
    }
    if std::env::var_os("MACLATOR_TRACE").is_some() || std::env::var_os("MACLATOR_STATS").is_some() {
        eprintln!("[maclator] aot: dropped the translations of {} image(s) at {addr:#x}+{:#x}: code was mapped or changed there", images.len(), end - addr);
    }
    EPOCH.fetch_add(1, Ordering::SeqCst);
}

/// Point an exit slot straight at the block for `pc`, remembering the link so the
/// target can be unlinked if it is invalidated.
fn chain_slot(slot: u64, pc: u64, target: u64) {
    let _g = TRANSLATE.lock().unwrap();
    if lookup(pc) != Some(target) {
        return;
    }
    let mut ix_guard = INDEX.lock().unwrap();
    let ix = ix_guard.get_or_insert_with(JitIndex::default);
    if !ix.slot_cont.contains_key(&slot) {
        return; // not a slot we own (AOT code)
    }
    unsafe { std::ptr::write_volatile(slot as *mut u64, target) };
    ix.incoming.entry(target).or_default().push(slot);
}

/// (blocks translated, ms translating, cold blocks interpreted, translated-block entries, fallback insns)
pub fn stats_snapshot() -> (u64, u64, u64, u64, u64) {
    (
        STATS_BLOCKS.load(Ordering::Relaxed),
        STATS_TRANSLATE_NS.load(Ordering::Relaxed) / 1_000_000,
        STATS_INTERP_BLOCKS.load(Ordering::Relaxed),
        STATS_JIT_ENTRIES.load(Ordering::Relaxed),
        STATS_FALLBACK.load(Ordering::Relaxed),
    )
}

pub fn flush_profile(goes_on: bool) {
    if goes_on {
        crate::aot::save_profile_and_go_on();
    } else {
        crate::aot::save_profile();
    }
    if std::env::var_os("MACLATOR_STATS").is_some() {
        eprintln!(
            "[maclator] jit: {} blocks, {} insns translated ({} via interpreter helper), {:.1} ms translating; {} block entries; {} blocks interpreted (cold)",
            STATS_BLOCKS.load(Ordering::Relaxed),
            STATS_INSNS.load(Ordering::Relaxed),
            STATS_FALLBACK.load(Ordering::Relaxed),
            STATS_TRANSLATE_NS.load(Ordering::Relaxed) as f64 / 1e6,
            STATS_JIT_ENTRIES.load(Ordering::Relaxed),
            STATS_INTERP_BLOCKS.load(Ordering::Relaxed),
        );
        eprintln!("[maclator] loop cache: {} blocks ({} with vector registers)",
            emit::LOOP_CACHE_BLOCKS.load(Ordering::Relaxed),
            emit::VECTOR_LOOP_CACHE_BLOCKS.load(Ordering::Relaxed));
    }
}

// ---------------- dispatcher ----------------

fn setup_cpu(cpu: &mut Cpu) {
    cpu.budget = JIT_BUDGET;
    cpu.jit_exit = if emit::register_budget() {
        maclator_jit_exit_register as *const () as usize as u64
    } else {
        maclator_jit_exit_memory as *const () as usize as u64
    };
    cpu.helpers[HELPER_INTERP] = helper_interp as usize as u64;
    cpu.helpers[HELPER_COMMPAGE] = helper_commpage as usize as u64;
    IBTC.with(|t| {
        let mut t = t.borrow_mut();
        if t.is_none() {
            *t = Some(Ibtc::new());
        }
        cpu.ibtc = t.as_ref().unwrap().0.as_ptr() as u64;
    });
    cpu.epoch = &EPOCH as *const AtomicU64 as u64;
    sync_epoch(cpu);
}

/// Empty this thread's indirect-branch table if translations were dropped since it was last emptied, and tell its generated
/// code at which epoch that was (Cpu::epoch_seen; an ISB leaves to the dispatcher once the epoch has moved past it: emit.rs,
/// `isb`). Acquire, so the removals the epoch's increment follows are seen by the lookups made after this.
fn sync_epoch(cpu: &mut Cpu) {
    let epoch = EPOCH.load(Ordering::Acquire);
    if MY_EPOCH.with(|e| e.get()) != epoch {
        ibtc_clear();
        MY_EPOCH.with(|e| e.set(epoch));
    }
    cpu.epoch_seen = MY_EPOCH.with(|e| e.get());
}

/// A long chained loop must return regularly to deliver signals and observe
/// cache invalidation. This is a guest instruction limit, not a timer.
const JIT_BUDGET: u64 = 65_536;

fn ibtc_insert(pc: u64, host: u64) {
    IBTC.with(|t| {
        if let Some(t) = t.borrow().as_ref() {
            let e = &t.0[((pc >> 2) as usize) & (IBTC_SIZE - 1)];
            e[1].store(host, Ordering::Relaxed);
            e[0].store(pc, Ordering::Release);
        }
    });
}

fn ibtc_clear() {
    IBTC.with(|t| {
        if let Some(t) = t.borrow().as_ref() {
            for e in t.0.iter() {
                e[0].store(1, Ordering::Relaxed);
                e[1].store(0, Ordering::Relaxed);
            }
        }
    });
}

/// The host code for `pc` and, unless verifying, its entry put in this thread's indirect-branch table, both under BLOCKS'
/// read lock. An invalidation takes a block out of BLOCKS under the write lock and only then out of every table
/// (`forget_in_tables`), so the entry put here is for a block still there, or is taken out by it.
fn lookup_for_dispatch(pc: u64) -> Option<u64> {
    let g = BLOCKS.read().unwrap();
    let host = g.as_ref().and_then(|m| m.get(&pc).copied())?;
    if !verify_mode() {
        ibtc_insert(pc, host);
    }
    Some(host)
}

fn cpu_clone(c: &Cpu) -> Box<Cpu> {
    let mut n = Cpu::new();
    n.x = c.x;
    n.pc = c.pc;
    n.set_nzcv(c.nzcv());
    n.v = c.v;
    n.fpcr = c.fpcr;
    n.fpsr = c.fpsr;
    n.tpidr_el0 = c.tpidr_el0;
    n.tpidrro_el0 = c.tpidrro_el0;
    n.excl_addr = c.excl_addr;
    n.excl_val = c.excl_val;
    n.excl_val2 = c.excl_val2;
    n.excl_size = c.excl_size;
    n
}

/// Run one block in the interpreter (reference), undo its memory writes,
/// then run the translated block and compare.
fn verify_block(cpu: &mut Cpu, host: u64) {
    use maclator_core::mem;
    mem::LOGGING_ENABLED.store(true, Ordering::Relaxed);
    let start_pc = cpu.pc;
    let mut r = cpu_clone(cpu);
    mem::log_start();
    let mut ref_exit = None;
    let mut executed = Vec::new();
    for _ in 0..emit::MAX_BLOCK_INSNS {
        let insn = unsafe { mem::r32(r.pc) };
        executed.push((r.pc, insn));
        let term = emit::is_terminator(insn);
        if let Err(e) = interp::exec(&mut r, insn) {
            ref_exit = Some(e);
            break;
        }
        if term {
            break;
        }
    }
    let log = mem::log_stop();
    // Final bytes written by the reference, then undo.
    let finals: Vec<(u64, Vec<u8>)> = log.iter().map(|(a, _, n)| {
        let mut b = vec![0u8; *n];
        unsafe { std::ptr::copy_nonoverlapping(mem::host(*a), b.as_mut_ptr(), *n) };
        (*a, b)
    }).collect();
    for (a, old, n) in log.iter().rev() {
        unsafe { std::ptr::copy_nonoverlapping(old.as_ptr(), mem::host(*a), *n) };
    }
    cpu.budget = JIT_BUDGET;
    unsafe { maclator_jit_enter(cpu, host) };
    // Blocks with atomics race with other threads between the two runs.
    let racy = executed.iter().any(|&(_, i)| {
        (i & 0x3F00_0000 == 0x0800_0000) || (i & 0x3B20_0C00 == 0x3820_0000 && (i >> 26) & 1 == 0)
    });
    if racy {
        return;
    }
    let mut diffs = Vec::new();
    let jit_pending = cpu.exit_reason == EXIT_PENDING;
    if ref_exit.is_some() != (jit_pending || cpu.exit_reason == EXIT_SVC) {
        diffs.push(format!("exit: ref={:?} jit reason={}", ref_exit, cpu.exit_reason));
    }
    for i in 0..32 {
        if r.x[i] != cpu.x[i] {
            diffs.push(format!("x{i}: ref={:#x} jit={:#x}", r.x[i], cpu.x[i]));
        }
    }
    if r.nzcv() != cpu.nzcv() {
        diffs.push(format!("nzcv: ref={:x} jit={:x}", r.nzcv(), cpu.nzcv()));
    }
    if r.pc != cpu.pc && ref_exit.is_none() {
        diffs.push(format!("pc: ref={:#x} jit={:#x}", r.pc, cpu.pc));
    }
    for i in 0..32 {
        if r.v[i] != cpu.v[i] {
            diffs.push(format!("v{i}: ref={:x?} jit={:x?}", r.v[i], cpu.v[i]));
        }
    }
    for (a, want) in &finals {
        let mut got = vec![0u8; want.len()];
        unsafe { std::ptr::copy_nonoverlapping(mem::host(*a), got.as_mut_ptr(), want.len()) };
        if &got != want {
            diffs.push(format!("mem {:#x}: ref={:x?} jit={:x?}", a, want, got));
        }
    }
    if !diffs.is_empty() {
        eprintln!("\n[verify] MISMATCH in block at {:#x} {}", start_pc, crate::symbols::describe(start_pc));
        for (pc, insn) in &executed {
            eprintln!("    {:#x}: {:08x}  {}", pc, insn, maclator_core::disasm::disasm(*insn));
        }
        for d in diffs.iter().take(12) {
            eprintln!("  {d}");
        }
        std::process::exit(99);
    }
    if let Some(e) = PENDING.with(|p| p.take()) {
        PENDING.with(|p| p.set(Some(e)));
    }
}

/// Interpret one basic block. Returns false when the thread should stop.
fn interp_block(cpu: &mut Cpu) -> bool {
    for _ in 0..emit::MAX_BLOCK_INSNS {
        let insn = unsafe { maclator_core::mem::r32(cpu.pc) };
        let term = emit::is_terminator(insn);
        if let Err(e) = interp::exec(cpu, insn) {
            return crate::engine::handle_exit(cpu, e);
        }
        if term {
            break;
        }
    }
    true
}

/// Whether the JIT may be used, given the cache (or the absence of one). False only when the kernel
/// refused the mapping; then the JIT and the AOT cache -- whose blocks are copied into that same
/// mapping (aot.rs) unless mapped from their files, and in either case run only through the JIT's
/// entry -- are turned off for the life of this process, so every guest thread takes the
/// interpreter and nothing reaches `code_cache()`. Takes the cache as an argument so a test can
/// drive the refusal arm without a refused mapping.
fn cache_ready(cache: Option<&CodeCache>) -> bool {
    if cache.is_some() {
        return true;
    }
    JIT_ENABLED.store(false, Ordering::Relaxed);
    crate::aot::set_enabled(false);
    false
}

/// Map the code cache before anything needs it, and say whether the JIT may be used. It must run
/// before `aot::ensure_loaded()` below, which is the first thing that would reach the cache.
fn jit_cache_ready() -> bool {
    cache_ready(try_code_cache())
}

pub fn run(cpu: &mut Cpu) {
    if !JIT_ENABLED.load(Ordering::Relaxed) || !jit_cache_ready() {
        crate::engine::interp_loop(cpu);
        return;
    }
    crate::aot::ensure_loaded();
    setup_cpu(cpu);
    let (mut last_pc, mut repeats) = (u64::MAX, 0u64);
    loop {
        if let Err(code) = crate::signals::poll(cpu) {
            unsafe { libc::_exit(code); }
        }
        if cpu.pc == last_pc {
            repeats += 1;
            if repeats == 20000 && std::env::var_os("MACLATOR_SPIN_DEBUG").is_some() {
                let found = lookup(cpu.pc);
                let hot = HOT.with(|h| h.borrow().get(&cpu.pc).copied());
                let msg = format!("[spin] pc={:#x} lookup={:?} hot={:?} exit_reason={} exit_data={:#x} epoch={} my_epoch={}\n", cpu.pc, found, hot, cpu.exit_reason, cpu.exit_data, EPOCH.load(Ordering::Relaxed), MY_EPOCH.with(|e| e.get()));
                unsafe { libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len()) };
                if let Some(h) = found {
                    let bytes = unsafe { std::slice::from_raw_parts(h as *const u8, 160) };
                    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
                    let m2 = format!("[spin] code {hex}\n");
                    unsafe { libc::write(2, m2.as_ptr() as *const libc::c_void, m2.len()) };
                }
            }
        } else {
            last_pc = cpu.pc;
            repeats = 0;
        }
        sync_epoch(cpu);
        let pc = cpu.pc;
        let host = match lookup_for_dispatch(pc) {
            Some(h) => h,
            None => {
                // Tiering: interpret cold blocks, compile hot ones.
                let n = HOT.with(|h| {
                    let mut h = h.borrow_mut();
                    let c = h.entry(pc).or_insert(0);
                    // Saturating: a block whose code is never readable is never translated, so its count never stops.
                    *c = c.saturating_add(1);
                    *c
                });
                if n == 1 {
                    crate::aot::note_translated(pc);
                }
                // None from translate: its code could not be read to translate it, so it is interpreted too. A unit
                // translated now goes in the table as one found would, unless an invalidation took it out of BLOCKS
                // already: then it runs this once, not from the table.
                let host = if n < hot_threshold() { None } else { translate(pc).map(|h| lookup_for_dispatch(pc).unwrap_or(h)) };
                match host {
                    Some(h) => h,
                    None => {
                        STATS_INTERP_BLOCKS.fetch_add(1, Ordering::Relaxed);
                        if !interp_block(cpu) {
                            return;
                        }
                        continue;
                    }
                }
            }
        };
        STATS_JIT_ENTRIES.fetch_add(1, Ordering::Relaxed);
        cpu.budget = JIT_BUDGET;
        if verify_mode() {
            verify_block(cpu, host);
        } else {
            unsafe { maclator_jit_enter(cpu, host) };
        }
        match cpu.exit_reason {
            EXIT_CONTINUE => {
                let slot = cpu.exit_data;
                if slot != 0 && !verify_mode() {
                    // Chain: point the exit slot straight at the target block. A target whose code cannot be read is
                    // not chained, so its exit keeps returning here, and the turn below interprets it.
                    if let Some(target) = lookup(cpu.pc).or_else(|| translate(cpu.pc)) {
                        chain_slot(slot, cpu.pc, target);
                    }
                }
            }
            EXIT_SVC => {
                let imm = cpu.exit_data as u16;
                if !crate::engine::handle_exit(cpu, Exit::Svc(imm)) {
                    return;
                }
            }
            EXIT_PENDING => {
                let e = PENDING.with(|p| p.take()).expect("pending exit");
                if !crate::engine::handle_exit(cpu, e) {
                    return;
                }
            }
            r => panic!("bad exit reason {r}"),
        }
        cpu.exit_reason = EXIT_CONTINUE;
        cpu.exit_data = 0;
    }
}

#[cfg(test)]
mod forget_tests {
    use super::*;

    /// A thread's table entry for a dropped block is cleared by another thread's invalidation, to a key no branch can match
    /// in that slot, with its host word kept; one for a block not dropped is kept; and past FORGET_ALL blocks every key is
    /// cleared the same way. The table is this thread's own (Ibtc::new registers it; dropping it at the end takes it out).
    #[test]
    fn a_dropped_blocks_entry_is_cleared_in_another_threads_table_to_a_key_no_branch_matches() {
        let t = Ibtc::new();
        // pc in slot 0, where the key the tables start with (1) is a pc a branch to address 1 would match.
        let (pc, other) = (0x7e20_0002_0000u64, 0x7e20_0000_2000u64);
        let (i, j) = (((pc >> 2) as usize) & (IBTC_SIZE - 1), ((other >> 2) as usize) & (IBTC_SIZE - 1));
        assert_eq!(i, 0, "control: the dropped block's slot is 0");
        assert_ne!(i, j, "control: two slots");
        for (k, p, h) in [(i, pc, 0xdead_0000u64), (j, other, 0xbeef_0000)] {
            t.0[k][1].store(h, Ordering::SeqCst);
            t.0[k][0].store(p, Ordering::SeqCst);
        }
        assert!(TABLES.lock().unwrap().contains(&(t.0.as_ptr() as usize)), "control: the table is registered");
        std::thread::spawn(move || forget_in_tables(&[pc])).join().unwrap();
        let key = t.0[i][0].load(Ordering::SeqCst);
        assert_ne!(key, pc, "the dropped block's key was cleared");
        assert_ne!(((key >> 2) as usize) & (IBTC_SIZE - 1), i, "no branch can match the cleared key in its slot ({key:#x})");
        assert_eq!(t.0[i][1].load(Ordering::SeqCst), 0xdead_0000, "its host word kept");
        assert_eq!(t.0[j][0].load(Ordering::SeqCst), other, "another block's entry kept");
        let many: Vec<u64> = (0..=FORGET_ALL as u64).map(|n| 0x7e30_0000_0000 + 4 * n).collect();
        std::thread::spawn(move || forget_in_tables(&many)).join().unwrap();
        assert!((0..IBTC_SIZE).all(|k| t.0[k][0].load(Ordering::SeqCst) == cleared_key(k)), "past FORGET_ALL every key is cleared");
        assert!((0..IBTC_SIZE).all(|k| ((cleared_key(k) >> 2) as usize) & (IBTC_SIZE - 1) != k), "no cleared key matches in its slot");
        let me = t.0.as_ptr() as usize;
        drop(t);
        assert!(!TABLES.lock().unwrap().contains(&me), "a table dropped is taken out of TABLES");
    }

    /// A fork's child keeps in TABLES only the forking thread's table, not that of another thread of the parent, which the
    /// child does not have. The control: before the fork both are there.
    #[test]
    fn a_fork_child_keeps_only_the_forking_threads_branch_table() {
        use std::sync::atomic::AtomicUsize;
        static OTHER: AtomicUsize = AtomicUsize::new(0);
        static RELEASE: AtomicBool = AtomicBool::new(false);
        let other = std::thread::spawn(|| {
            let t = Ibtc::new();
            OTHER.store(t.0.as_ptr() as usize, Ordering::SeqCst);
            let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
            while !RELEASE.load(Ordering::SeqCst) && std::time::Instant::now() < until {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            drop(t);
        });
        let mut cpu = Cpu::new();
        setup_cpu(&mut cpu);
        let mine = cpu.ibtc as usize;
        let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while OTHER.load(Ordering::SeqCst) == 0 && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let theirs = OTHER.load(Ordering::SeqCst);
        let before: Vec<usize> = TABLES.lock().unwrap().clone();
        let pid = crate::forksafe::fork();
        if pid == 0 {
            let after: Vec<usize> = TABLES.lock().unwrap().clone();
            unsafe { libc::_exit(if after == vec![mine] { 0 } else { 1 }) };
        }
        RELEASE.store(true, Ordering::SeqCst);
        other.join().unwrap();
        assert!(pid > 0, "fork");
        let mut st = 0;
        let waited = loop {
            let w = unsafe { libc::waitpid(pid, &mut st, 0) };
            if w != -1 || std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                break w;
            }
        };
        assert_eq!(waited, pid);
        assert!(theirs != 0 && before.contains(&mine) && before.contains(&theirs), "control: both tables before the fork: {before:?}");
        assert!(libc::WIFEXITED(st) && libc::WEXITSTATUS(st) == 0, "the child kept a table other than the forking thread's (status {st:#x})");
    }
}

#[cfg(test)]
mod committed_tests {
    use super::*;

    #[test]
    fn committed_counts_code_and_slots() {
        let cc = CodeCache { base: 0x10000, end: 0x20000, code_ptr: AtomicU64::new(0x10000), slot_ptr: AtomicU64::new(0x20000) };
        assert_eq!(cc.committed(), 0);
        assert_eq!(cc.alloc(5), 0x10000);
        assert_eq!(cc.committed(), 16);
        cc.slot_ptr.store(0x20000 - 64, Ordering::SeqCst);
        assert_eq!(cc.committed(), 80);
    }

    #[test]
    fn code_committed_reads_the_cache() {
        // In a child: the cache is a 4 GiB executable mapping, and with it every later fork of the
        // test process is slow (under Rosetta 2, 7 s became 47 s for one fork-heavy test).
        let pid = unsafe { libc::fork() };
        if pid == 0 {
            let before = code_committed();
            code_cache().alloc(4096);
            let ok = code_committed() >= before + 4096;
            unsafe { libc::_exit(if ok { 0 } else { 1 }) };
        }
        assert!(pid > 0);
        let mut st = 0;
        assert_eq!(unsafe { libc::waitpid(pid, &mut st, 0) }, pid);
        assert!(libc::WIFEXITED(st) && libc::WEXITSTATUS(st) == 0, "child status {st:#x}");
    }
}

#[cfg(test)]
mod jit_refusal_tests {
    use super::*;

    /// Three arm64 instructions: `movz x0, #5` / `movz x1, #37` / `add x0, x0, x1`, so x0 ends at
    /// 42. Encodings taken from clang (`otool -t`), not computed by hand.
    const BLOCK: [u32; 3] = [0xd280_00a0, 0xd280_04a1, 0x8b01_0000];

    /// NOTHING HERE FORKS. An earlier version drove the refusal in a forked child so that it could
    /// set a test-only cache length; forking a multi-threaded test binary can inherit a held lock
    /// and hang, and that version also had to skip itself when another test had already mapped the
    /// cache -- a skip that printed "ok". Splitting `map_code_cache(len)` out, with no global in it,
    /// removed the need for the fork, the test-only length and the skip together.
    ///
    /// A refused mapping is reported, not fatal. The errno comes from the real kernel: measured on
    /// 27.0.1 a zero length gives EINVAL, which is the errno
    /// `(deny dynamic-code-generation)` gives for the real 4 GiB request, and the one Rosetta 2
    /// reports as "unable to mmap ExecutableHeap: 22". So this proves the MECHANISM; that the
    /// sandbox produces this errno is a separate measurement, and that a translated daemon survives
    /// under 27's real profile is the guest boot.
    #[test]
    fn a_refused_mapping_is_reported_not_fatal() {
        assert!(map_code_cache(0).is_none(), "a refused mapping must be reported, not fatal");
    }

    /// The positive control for the same function: a mapping the kernel accepts comes back usable.
    /// 64 KiB, not the real 4 GiB -- mapping that much executable space in the test binary makes
    /// every later fork in it slow (see `committed_tests::code_committed_reads_the_cache`), and
    /// `CodeCache` has no unmap.
    #[test]
    fn an_accepted_mapping_is_a_usable_cache() {
        let cc = map_code_cache(0x10000).expect("the kernel refused a 64 KiB MAP_JIT mapping");
        assert_eq!(cc.end - cc.base, 0x10000);
        let a = cc.alloc(64);
        assert!(a >= cc.base && a < cc.end, "alloc {a:#x} outside [{:#x}, {:#x})", cc.base, cc.end);
        assert!(cc.contains(a));
        assert_eq!(cc.committed(), 64);
    }

    /// With no cache, the JIT and the AOT cache are both turned off; with one, neither is touched.
    /// Both flags are process-wide, so they are put back immediately; no test here runs `jit::run`,
    /// which is the only reader of JIT_ENABLED.
    #[test]
    fn no_cache_turns_the_jit_and_the_aot_cache_off() {
        let (jit0, aot0) = (JIT_ENABLED.load(Ordering::Relaxed), crate::aot::enabled());
        let refused = cache_ready(None);
        let (jit1, aot1) = (JIT_ENABLED.load(Ordering::Relaxed), crate::aot::enabled());
        JIT_ENABLED.store(jit0, Ordering::Relaxed);
        crate::aot::set_enabled(aot0);
        assert!(!refused, "cache_ready(None) must report the JIT unusable");
        assert!(!jit1, "the JIT was left on after a refusal");
        assert!(!aot1, "the AOT cache was left on after a refusal; its blocks go in the same mapping");

        let cc = map_code_cache(0x10000).expect("the kernel refused a 64 KiB MAP_JIT mapping");
        assert!(cache_ready(Some(&cc)), "cache_ready must accept a mapped cache");
        assert_eq!(JIT_ENABLED.load(Ordering::Relaxed), jit0, "a usable cache must not touch the flag");
        assert_eq!(crate::aot::enabled(), aot0, "a usable cache must not touch the AOT cache");
    }

    /// The interpreter -- the path a refused process takes -- computes the right answer. Guest
    /// addresses are host addresses, so a plain anonymous page is a guest page, as
    /// `jit::selftest` already does.
    #[test]
    fn the_interpreter_computes_the_right_answer() {
        let page = unsafe {
            libc::mmap(std::ptr::null_mut(), 0x1000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_ANON | libc::MAP_PRIVATE, -1, 0)
        };
        assert!(page != libc::MAP_FAILED, "no guest page");
        let page = page as u64;
        for (i, w) in BLOCK.iter().enumerate() {
            unsafe { std::ptr::write((page as *mut u32).add(i), *w) };
        }
        let mut cpu = Cpu::default();
        cpu.pc = page;
        for _ in 0..BLOCK.len() {
            let insn = unsafe { std::ptr::read(cpu.pc as *const u32) };
            interp::exec(&mut cpu, insn).expect("the interpreter refused an instruction");
        }
        assert_eq!(cpu.x[0], 42, "the interpreter did not compute 42");
    }

    /// A block whose first instruction guestmem::read refuses is not translated, so nothing is left for the dispatcher
    /// to re-enter forever; the caller interprets it. The refusal is checked before the code cache is touched,
    /// so this maps no 4 GiB cache in the test process (see `committed_tests::code_committed_reads_the_cache`).
    #[test]
    fn a_block_whose_code_read_is_refused_is_not_translated() {
        let page = unsafe {
            libc::mmap(std::ptr::null_mut(), 0x1000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_ANON | libc::MAP_PRIVATE, -1, 0)
        };
        assert!(page != libc::MAP_FAILED, "no guest page");
        let page = page as u64;
        // BLOCK, then `ret` (encoding from clang), so the interpreted block ends there rather than at a zero word.
        for (i, w) in BLOCK.iter().chain([0xd65f_03c0u32].iter()).enumerate() {
            unsafe { std::ptr::write((page as *mut u32).add(i), *w) };
        }
        assert_eq!(guest_reader()(page), Some(BLOCK[0]), "control: unrefused, the block's first instruction reads");
        crate::guestmem::REFUSE_READS_IN.with(|c| c.set((page, page + 0x1000)));
        let unread = guest_reader()(page);
        let got = translate(page);
        crate::guestmem::REFUSE_READS_IN.with(|c| c.set((0, 0)));
        assert!(unread.is_none(), "control: the refusal is in force");
        assert!(got.is_none(), "a block whose code read is refused must not be translated");
        assert!(lookup(page).is_none(), "no block may be published for it, or the dispatcher re-enters it forever");
        let mut cpu = Cpu::default();
        cpu.pc = page;
        assert!(interp_block(&mut cpu), "the interpreter, which the caller takes instead, runs the block");
        assert_eq!(cpu.x[0], 42, "and computes 42");
    }

    /// After a refused code read, the dispatcher's next `hot_threshold()` requests for that block -- from tiering or from
    /// chaining, which asks at every exit into it -- do not read again; the one after that does.
    /// Counted with guestmem's per-thread tally of refused reads.
    #[test]
    fn a_refused_block_is_not_read_again_until_its_backoff_has_passed() {
        let page = unsafe {
            libc::mmap(std::ptr::null_mut(), 0x1000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_ANON | libc::MAP_PRIVATE, -1, 0)
        };
        assert!(page != libc::MAP_FAILED, "no guest page");
        let page = page as u64;
        unsafe { std::ptr::write(page as *mut u32, BLOCK[0]) };
        let noted = || crate::guestmem::REFUSALS_NOTED.with(|c| c.get());
        assert!(hot_threshold() > 0, "control: a backoff of zero requests would test nothing");
        crate::guestmem::REFUSE_READS_IN.with(|c| c.set((page, page + 0x1000)));
        let before = noted();
        let first = translate(page);
        let after_first = noted();
        let mut answers = Vec::new();
        for _ in 0..hot_threshold() {
            answers.push(translate(page));
        }
        let during = noted() - after_first;
        let again = translate(page);
        let after_again = noted() - after_first;
        crate::guestmem::REFUSE_READS_IN.with(|c| c.set((0, 0)));
        UNREADABLE.with(|u| u.borrow_mut().remove(&page));
        unsafe { libc::munmap(page as *mut libc::c_void, 0x1000) };
        assert!(after_first == before + 1, "control: the first request read the block and was refused");
        assert!(first.is_none() && again.is_none() && answers.iter().all(Option::is_none), "a refused block is never translated");
        assert!(during == 0, "a refused block was read again {during} times within its backoff");
        assert!(after_again == 1, "after its backoff a refused block must be read again, once ({after_again})");
    }

    /// EINVAL, EPERM and EACCES are refusals the process survives; ENOMEM is not. ENOMEM is what a
    /// too-large length really returns (measured on 27.0.1), so this is the line between the
    /// fallback and the assert that `map_code_cache` keeps.
    #[test]
    fn only_a_policy_errno_is_a_refusal() {
        assert!(is_refusal(libc::EINVAL));
        assert!(is_refusal(libc::EPERM));
        assert!(is_refusal(libc::EACCES));
        assert!(!is_refusal(libc::ENOMEM));
        assert!(!is_refusal(libc::EBADF));
    }
}

/// For the AOT tests: enter the translated code at `host` once for `cpu`, as the dispatcher enters a block.
#[cfg(test)]
pub(crate) fn enter_for_tests(cpu: &mut Cpu, host: u64) {
    setup_cpu(cpu);
    cpu.budget = JIT_BUDGET;
    unsafe { maclator_jit_enter(cpu, host) };
}

/// For the AOT tests: the host code for the block at `pc`, translated now if it has none, as the dispatcher asks.
#[cfg(test)]
pub(crate) fn translate_for_tests(pc: u64) -> Option<u64> {
    translate(pc)
}

/// For the AOT tests: chain the exit slot of the JIT unit whose code starts at `unit` (the lowest slot after it) to the block
/// at `pc`, as the dispatcher chains a slot a unit left through: the slot's value afterwards, None when there is none.
#[cfg(test)]
pub(crate) fn chain_first_slot_for_tests(unit: u64, pc: u64) -> Option<u64> {
    let target = lookup(pc)?;
    let slot = INDEX.lock().unwrap().as_ref()?.slot_cont.keys().copied().filter(|&s| s > unit && s < unit + 0x1000).min()?;
    chain_slot(slot, pc, target);
    Some(unsafe { std::ptr::read_volatile(slot as *const u64) })
}

/// For the AOT tests: a function (`fn()`, as a usize; 0 for none) the next translation runs once, after it has read where
/// in the code cache its code will go and before it takes that space, so a test can make another allocation at that
/// instant.
#[cfg(test)]
pub(crate) static BEFORE_CODE_ALLOC: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
fn before_code_alloc() {
    let f = BEFORE_CODE_ALLOC.swap(0, Ordering::SeqCst);
    if f != 0 {
        let f: fn() = unsafe { std::mem::transmute::<usize, fn()>(f) };
        f();
    }
}
