//! Guest thread state for inspection tools (thread_get_state).
//!
//! macOS's sampling and crash tools (spindump, sample, CoreSymbolication) read a thread's registers with
//! thread_get_state(thread, ARM_THREAD_STATE64). A translated thread's arm64 registers exist only in its engine's
//! memory, and the host kernel cannot give them, so the answer is made in user space, as Apple's tools do for the
//! threads Rosetta 2 runs: each engine publishes the state of its guest threads in its own memory, and the engine of the
//! asking program reads it, through the task port the program got the thread from (task_threads), for a thread of
//! another engine process. A thread of the asking process itself is not answered (see `state_with`).
//!
//! The publisher: a table at a fixed address in every engine process (`TABLE_AT`), so another process can find it
//! with nothing but the task port. A guest thread owns one slot, named by its host thread id (the id
//! THREAD_IDENTIFIER_INFO reports, unique for the boot). At every guest system call the thread writes its
//! architectural state into the slot (pc already after the SVC, as an arm64 kernel reports a thread in a trap) and
//! marks it as in a system call; on return it marks it running. Only a thread in a system call has a state that is
//! whole in memory (the JIT writes the pc field only when it leaves generated code), so only that state is given out;
//! for a running thread the answer stays KERN_FAILURE, the answer every thread got before.
//!
//! The reader is a seqlock reader: header words, the slot, the header words again, and the state is used only if the
//! slot is the asked thread's both times, in a system call both times, with the same even sequence number.

use maclator_core::cpu::Cpu;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{fence, AtomicU64, Ordering};

use crate::forksync::FMutex;

/// Where every engine process maps its table: clear of the engine's other fixed regions (main 0x5_0000_0000, dyld
/// 0x5_8000_0000, shared cache 0x6_0000_0000, the arena's candidates 0x8_0000_0000..0x50_0000_0000 and
/// 0x80_0000_0000..0x1010_0000_0000, the commpage 0xf_ffff_4000, guest thread stacks from 0x7000_0000_0000), far
/// above where the host places anything it is not told where to put, and outside the range an arm64 kernel reserves in
/// every process (0x10_0000_0000..0x70_0000_0000), so the same address serves an engine run under Rosetta 2.
pub(crate) const TABLE_AT: u64 = 0x1fff_0000_0000;
pub(crate) const TABLE_SIZE: u64 = 2 << 20;
pub(crate) const MAGIC: u64 = u64::from_le_bytes(*b"MCLTSTA1");
pub(crate) const VERSION: u64 = 1;
pub(crate) const NSLOTS: usize = 4096;
pub(crate) const SLOT_SIZE: usize = 320;

// Header words.
const H_MAGIC: usize = 0;
const H_VERSION: usize = 8;
const H_SLOT_SIZE: usize = 16;
const H_NSLOTS: usize = 24;
const H_HIGH: usize = 32;
const H_PID: usize = 40;
const HEADER: usize = 64;
/// tids[NSLOTS]: the owning host thread id of each slot, 0 when free.
const TIDS: usize = HEADER;
/// slots[NSLOTS], each SLOT_SIZE bytes.
const SLOTS: usize = TIDS + NSLOTS * 8;
pub(crate) const TABLE_BYTES: usize = SLOTS + NSLOTS * SLOT_SIZE;
const _: () = assert!(TABLE_BYTES as u64 <= TABLE_SIZE && SLOTS % 64 == 0);

// Slot words.
const S_OWNER: usize = 0;
const S_SEQ: usize = 8;
const S_STATE: usize = 16;
const S_HEAD: usize = 32;
/// x0..x28, fp, lr, sp, pc, then cpsr: arm_thread_state64's order.
const S_REGS: usize = 32;
pub(crate) const NREGS: usize = 34;
const _: () = assert!(S_REGS + NREGS * 8 <= SLOT_SIZE);

pub(crate) const STATE_RUNNING: u64 = 0;
pub(crate) const STATE_IN_SVC: u64 = 1;

/// x0..x28, fp, lr, sp, pc, cpsr.
pub(crate) type Regs = [u64; NREGS];

const ARM_THREAD_STATE64: u32 = 6;
const ARM_THREAD_STATE64_COUNT: u32 = 68;
const KERN_INVALID_ARGUMENT: u32 = 4;
const KERN_FAILURE: u32 = 5;
/// __DARWIN_ARM_THREAD_STATE64_FLAGS_NO_PTRAUTH: the engine runs PAC instructions without signing, so pc, lr, sp and
/// fp are plain.
const FLAGS_NO_PTRAUTH: u32 = 1;

const ID_TASK_THREADS: u32 = 3402;
const ID_THREAD_GET_STATE: u32 = 3603;
const MACH_MSGH_BITS_COMPLEX: u32 = 0x8000_0000;
const MACH_MSG_OOL_PORTS_DESCRIPTOR: u8 = 2;

/// This process's table, 0 when there is none.
static BASE: AtomicU64 = AtomicU64::new(0);

fn word(base: u64, off: usize) -> &'static AtomicU64 {
    // Safety: callers pass a base of a table (TABLE_BYTES long, 8-aligned) that lives as long as the process (the
    // mapping at TABLE_AT is never unmapped once made) or, in tests, longer than every use.
    unsafe { &*((base as usize + off) as *const AtomicU64) }
}

fn slot_at(i: usize) -> usize {
    SLOTS + i * SLOT_SIZE
}

/// Write an empty table's header at `base`.
pub(crate) fn format(base: u64, pid: u64) {
    word(base, H_VERSION).store(VERSION, Ordering::Relaxed);
    word(base, H_SLOT_SIZE).store(SLOT_SIZE as u64, Ordering::Relaxed);
    word(base, H_NSLOTS).store(NSLOTS as u64, Ordering::Relaxed);
    word(base, H_HIGH).store(0, Ordering::Relaxed);
    word(base, H_PID).store(pid, Ordering::Relaxed);
    word(base, H_MAGIC).store(MAGIC, Ordering::Release);
}

/// Map this process's table at TABLE_AT. Without it (the address is taken) the engine runs as before: every
/// thread_get_state about its threads is answered KERN_FAILURE.
pub(crate) fn init() {
    if BASE.load(Ordering::SeqCst) != 0 {
        return;
    }
    let p = unsafe {
        libc::mmap(TABLE_AT as *mut libc::c_void, TABLE_SIZE as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0)
    };
    let trace = crate::syscalls::TRACE.load(Ordering::Relaxed);
    if p == libc::MAP_FAILED || p as u64 != TABLE_AT {
        if p != libc::MAP_FAILED {
            unsafe { libc::munmap(p, TABLE_SIZE as usize) };
        }
        if trace {
            eprintln!("[maclator] thread-state table: {TABLE_AT:#x} not available (got {p:?}); thread_get_state answers KERN_FAILURE");
        }
        return;
    }
    format(TABLE_AT, unsafe { libc::getpid() } as u64);
    BASE.store(TABLE_AT, Ordering::SeqCst);
    if trace {
        eprintln!("[maclator] thread-state table at {TABLE_AT:#x}");
    }
}

/// Claim a free slot for host thread `tid`. None when the table is full.
pub(crate) fn claim(base: u64, tid: u64) -> Option<usize> {
    for i in 0..NSLOTS {
        if word(base, TIDS + i * 8).compare_exchange(0, tid, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            let s = slot_at(i);
            word(base, s + S_STATE).store(STATE_RUNNING, Ordering::Relaxed);
            word(base, s + S_OWNER).store(tid, Ordering::Release);
            word(base, H_HIGH).fetch_max(i as u64 + 1, Ordering::AcqRel);
            return Some(i);
        }
    }
    None
}

/// Give slot `i` back (only if `tid` still owns it).
pub(crate) fn release(base: u64, i: usize, tid: u64) {
    if word(base, TIDS + i * 8).load(Ordering::Acquire) != tid {
        return;
    }
    let s = slot_at(i);
    word(base, s + S_STATE).store(STATE_RUNNING, Ordering::Release);
    word(base, s + S_OWNER).store(0, Ordering::Release);
    word(base, TIDS + i * 8).store(0, Ordering::Release);
}

/// The slot owner's write: `regs` as the state of a thread in a system call.
pub(crate) fn publish(base: u64, i: usize, regs: &Regs) {
    let s = slot_at(i);
    let seq = word(base, s + S_SEQ);
    let n = seq.load(Ordering::Relaxed);
    // Not in a system call while the words change, and an odd sequence number: a reader refuses both.
    word(base, s + S_STATE).store(STATE_RUNNING, Ordering::Relaxed);
    seq.store(n | 1, Ordering::Relaxed);
    fence(Ordering::Release);
    for (k, v) in regs.iter().enumerate() {
        word(base, s + S_REGS + k * 8).store(*v, Ordering::Relaxed);
    }
    seq.store((n | 1) + 1, Ordering::Release);
    word(base, s + S_STATE).store(STATE_IN_SVC, Ordering::Release);
}

/// The slot owner left its system call.
pub(crate) fn mark_running(base: u64, i: usize) {
    word(base, slot_at(i) + S_STATE).store(STATE_RUNNING, Ordering::Release);
}

/// In a fork child: only the forking thread exists. Its slot (`keep`) is re-owned by its new thread id; every other
/// slot is freed; the pid is the child's.
pub(crate) fn reset_table_in_child(base: u64, keep: Option<usize>, tid: u64, pid: u64) {
    for i in 0..NSLOTS {
        let t = word(base, TIDS + i * 8);
        if t.load(Ordering::Relaxed) == 0 {
            continue;
        }
        if Some(i) == keep {
            t.store(tid, Ordering::Relaxed);
            word(base, slot_at(i) + S_OWNER).store(tid, Ordering::Relaxed);
        } else {
            word(base, slot_at(i) + S_STATE).store(STATE_RUNNING, Ordering::Relaxed);
            word(base, slot_at(i) + S_OWNER).store(0, Ordering::Relaxed);
            t.store(0, Ordering::Relaxed);
        }
    }
    word(base, H_PID).store(pid, Ordering::Release);
}

/// The arm64 state of `cpu` at a system call, as arm_thread_state64 orders it.
pub(crate) fn regs_of(cpu: &Cpu) -> Regs {
    let mut r = [0u64; NREGS];
    r[..32].copy_from_slice(&cpu.x[..32]); // x0..x28, fp (x29), lr (x30), sp (x[31])
    r[32] = cpu.pc;
    r[33] = (cpu.nzcv() as u64) << 28; // EL0t, AArch64: only NZCV is set
    r
}

// ---- this thread's slot ----

const NONE: usize = usize::MAX;

struct Mine {
    base: Cell<u64>,
    idx: Cell<usize>,
    tid: Cell<u64>,
}

impl Drop for Mine {
    fn drop(&mut self) {
        if self.idx.get() != NONE {
            release(self.base.get(), self.idx.get(), self.tid.get());
        }
    }
}

thread_local! {
    static MINE: Mine = const { Mine { base: Cell::new(0), idx: Cell::new(NONE), tid: Cell::new(0) } };
}

pub(crate) fn current_tid() -> u64 {
    let mut t = 0u64;
    unsafe { libc::pthread_threadid_np(0 as libc::pthread_t, &mut t) };
    t
}

/// This thread now runs guest code from `base`'s table (claimed once per host thread).
pub(crate) fn thread_running_in(base: u64) {
    if base == 0 {
        return;
    }
    MINE.with(|m| {
        if m.idx.get() == NONE || m.base.get() != base {
            let tid = current_tid();
            if let Some(i) = claim(base, tid) {
                m.base.set(base);
                m.idx.set(i);
                m.tid.set(tid);
            }
            return;
        }
        mark_running(base, m.idx.get());
    });
}

/// This thread left run_thread. A parked workqueue worker keeps its slot (it shows its last trap, as a worker parked
/// in the kernel does); any other thread gives its slot back.
pub(crate) fn thread_left(parked: bool) {
    if parked {
        return;
    }
    MINE.with(|m| {
        if m.idx.get() != NONE {
            release(m.base.get(), m.idx.get(), m.tid.get());
            m.idx.set(NONE);
        }
    });
}

/// engine::run_thread's start.
pub(crate) fn thread_running() {
    thread_running_in(BASE.load(Ordering::Relaxed));
}

/// A thread's slot, for a parked workqueue worker to hand on with itself (workq::take_worker).
#[derive(Clone, Copy)]
pub(crate) struct SlotRef {
    base: u64,
    idx: usize,
    tid: u64,
}

/// This thread's slot, if it has one.
pub(crate) fn mine() -> Option<SlotRef> {
    MINE.with(|m| (m.idx.get() != NONE).then(|| SlotRef { base: m.base.get(), idx: m.idx.get(), tid: m.tid.get() }))
}

/// A parked workqueue worker is being taken for a job: another thread is about to write the job's events into its
/// stack, where the state it still shows (the trap it parked in) has its sp and fp. Stop giving that state out now.
/// Its owner is parked and publishes nothing until run_thread starts it again.
pub(crate) fn invalidate(r: SlotRef) {
    if word(r.base, TIDS + r.idx * 8).load(Ordering::Acquire) == r.tid {
        mark_running(r.base, r.idx);
    }
}

/// handle_svc's start: publish the state at this SVC.
pub(crate) fn enter_svc(cpu: &Cpu) {
    MINE.with(|m| {
        if m.idx.get() != NONE {
            publish(m.base.get(), m.idx.get(), &regs_of(cpu));
        }
    });
}

/// handle_svc's end. A thread leaving run_thread through this call (terminated, parked, exited) keeps showing the
/// trap it left through.
pub(crate) fn leave_svc(leaving: bool) {
    if leaving {
        return;
    }
    MINE.with(|m| {
        if m.idx.get() != NONE {
            mark_running(m.base.get(), m.idx.get());
        }
    });
}

/// The fork child's forking thread (engine::reset_in_child).
pub(crate) fn reset_in_child() {
    let base = BASE.load(Ordering::SeqCst);
    if base == 0 {
        return;
    }
    let tid = current_tid();
    let keep = MINE.with(|m| {
        let i = m.idx.get();
        if i != NONE && m.base.get() == base {
            m.tid.set(tid);
            Some(i)
        } else {
            None
        }
    });
    reset_table_in_child(base, keep, tid, unsafe { libc::getpid() } as u64);
}

// ---- reading a table, here or in another process ----

/// Reads `buf.len()` bytes (a multiple of 8, 8-aligned) at `addr` of some process.
pub(crate) trait Mem {
    fn read(&self, addr: u64, buf: &mut [u64]) -> bool;
}

/// This process's own memory, read word by word with acquire loads (the slot owner writes concurrently).
pub(crate) struct Local;

impl Mem for Local {
    fn read(&self, addr: u64, buf: &mut [u64]) -> bool {
        for (k, w) in buf.iter_mut().enumerate() {
            *w = word(addr, k * 8).load(Ordering::Acquire);
        }
        true
    }
}

extern "C" {
    fn mach_vm_read_overwrite(task: u32, address: u64, size: u64, data: u64, outsize: *mut u64) -> i32;
    fn thread_info(thread: u32, flavor: u32, info: *mut u32, count: *mut u32) -> i32;
    fn pid_for_task(task: u32, pid: *mut i32) -> i32;
}

/// Another process's memory, through a task port (a read port is enough).
pub(crate) struct Task(pub(crate) u32);

impl Mem for Task {
    fn read(&self, addr: u64, buf: &mut [u64]) -> bool {
        let size = (buf.len() * 8) as u64;
        let mut out = 0u64;
        let kr = unsafe { mach_vm_read_overwrite(self.0, addr, size, buf.as_mut_ptr() as u64, &mut out) };
        kr == 0 && out == size
    }
}

/// The slot of host thread `tid` in the table at `base`, if the table is one (magic, version, layout) and lists it.
/// `pid`: the process the table must say it belongs to, when known.
pub(crate) fn find_slot(mem: &dyn Mem, base: u64, tid: u64, pid: Option<u64>) -> Option<usize> {
    if tid == 0 {
        return None;
    }
    let mut h = [0u64; HEADER / 8];
    if !mem.read(base, &mut h) {
        return None;
    }
    if h[H_MAGIC / 8] != MAGIC || h[H_VERSION / 8] != VERSION || h[H_SLOT_SIZE / 8] != SLOT_SIZE as u64 || h[H_NSLOTS / 8] != NSLOTS as u64 {
        return None;
    }
    if pid.is_some_and(|p| p != h[H_PID / 8]) {
        return None;
    }
    let high = (h[H_HIGH / 8] as usize).min(NSLOTS);
    if high == 0 {
        return None;
    }
    let mut tids = vec![0u64; high];
    if !mem.read(base + TIDS as u64, &mut tids) {
        return None;
    }
    tids.iter().position(|&t| t == tid)
}

/// Slot `i`'s state if host thread `tid` owns it and is in a system call, read whole (see the module comment).
pub(crate) fn read_state(mem: &dyn Mem, base: u64, i: usize, tid: u64) -> Option<Regs> {
    if i >= NSLOTS {
        return None;
    }
    let at = base + slot_at(i) as u64;
    let mut h1 = [0u64; S_HEAD / 8];
    let mut s = [0u64; SLOT_SIZE / 8];
    let mut h2 = [0u64; S_HEAD / 8];
    if !mem.read(at, &mut h1) {
        return None;
    }
    let ok = |h: &[u64]| h[S_OWNER / 8] == tid && h[S_STATE / 8] == STATE_IN_SVC && h[S_SEQ / 8] & 1 == 0;
    if !ok(&h1) || !mem.read(at, &mut s) || !mem.read(at, &mut h2) {
        return None;
    }
    if !ok(&h2) || h2[S_SEQ / 8] != h1[S_SEQ / 8] || s[S_OWNER / 8] != tid {
        return None;
    }
    let mut r = [0u64; NREGS];
    r.copy_from_slice(&s[S_REGS / 8..S_REGS / 8 + NREGS]);
    Some(r)
}

// ---- which task a thread port came from ----

#[derive(Default)]
pub(crate) struct Inspect {
    /// thread port name -> the task port name task_threads returned it for.
    tasks: HashMap<u32, u32>,
    /// thread port name -> how many of its suspends went to the kernel and wait for their resume (`to_the_kernel`).
    stopped: HashMap<u32, u32>,
    /// (task port name, host thread id) -> slot, a hint checked on every read.
    slots: HashMap<(u32, u64), usize>,
}

const MAX_NAMES: usize = 1 << 16;

pub(crate) static TASKS: FMutex<Option<Inspect>> = FMutex::new(None);

/// A task_threads reply was received in `msg` for the request sent to `task`: remember which task each returned
/// thread port names. Anything that is not a well-formed reply is ignored.
///
/// # Safety
/// `msg` is the address of a received message of at least its msgh_size bytes, and when it is a well-formed
/// task_threads reply its OOL ports array is mapped (the kernel just placed it).
pub(crate) unsafe fn note_task_threads(task: u32, msg: u64) {
    let Some(names) = task_threads_names(msg) else { return };
    note_into(TASKS.lock().unwrap().get_or_insert_with(Inspect::default), task, &names);
}

fn note_into(st: &mut Inspect, task: u32, names: &[u32]) {
    if st.tasks.len() + names.len() > MAX_NAMES {
        st.tasks.clear();
        st.slots.clear();
    }
    for &n in names {
        st.tasks.insert(n, task);
    }
}

/// The thread port names of a task_threads reply (msgh_id 3502, one OOL ports descriptor, act_listCnt equal to its
/// count), None for anything else.
///
/// # Safety
/// As `note_task_threads`.
pub(crate) unsafe fn task_threads_names(msg: u64) -> Option<Vec<u32>> {
    let b = msg as *const u8;
    let rd32 = |o: usize| std::ptr::read_unaligned(b.add(o) as *const u32);
    let bits = rd32(0);
    let size = rd32(4) as usize;
    if bits & MACH_MSGH_BITS_COMPLEX == 0 || rd32(20) != ID_TASK_THREADS + 100 || size < 56 || rd32(24) != 1 {
        return None;
    }
    let addr = std::ptr::read_unaligned(b.add(28) as *const u64);
    let kind = *b.add(39);
    let count = rd32(40);
    if kind != MACH_MSG_OOL_PORTS_DESCRIPTOR || count != rd32(52) || count as usize > MAX_NAMES || (count > 0 && addr == 0) {
        return None;
    }
    let mut v = Vec::with_capacity(count as usize);
    for k in 0..count as usize {
        v.push(std::ptr::read_unaligned((addr as *const u32).add(k)));
    }
    Some(v)
}

fn thread_id_of(thread: u32) -> Option<u64> {
    // THREAD_IDENTIFIER_INFO (4): thread_id, thread_handle, dispatch_qaddr.
    let mut info = [0u32; 6];
    let mut count = 6u32;
    let kr = unsafe { thread_info(thread, 4, info.as_mut_ptr(), &mut count) };
    if kr != 0 || count < 2 {
        return None;
    }
    Some(info[0] as u64 | (info[1] as u64) << 32)
}

/// The arm64 state of the thread named `thread` in this task's port space, read from the table of the task
/// task_threads gave the name for.
fn state_of(thread: u32) -> Option<Regs> {
    state_with(BASE.load(Ordering::Relaxed), Some(unsafe { libc::getpid() } as u64), thread)
}

/// state_of with this process's table (`own`, 0 for none) and pid (`own_pid`) given, so a test can read this process as
/// if it were another.
///
/// A thread of the asking process is not answered (KERN_FAILURE, as before): thread_suspend is a no-op in the engine
/// (iokit.rs), so a caller that suspended a sibling in order to read it (a garbage collector scanning its stack) would act
/// on a thread that is still running. Another process's threads are answered: a sampler stops that process with
/// task_suspend2, which reaches the kernel. Rosetta answers a process's own threads too; that needs a real suspend here
/// first.
pub(crate) fn state_with(own: u64, own_pid: Option<u64>, thread: u32) -> Option<Regs> {
    let tid = thread_id_of(thread)?;
    if own != 0 && find_slot(&Local, own, tid, None).is_some() {
        return None;
    }
    let (task, hint) = {
        let g = TASKS.lock().unwrap();
        let st = g.as_ref()?;
        let task = *st.tasks.get(&thread)?;
        (task, st.slots.get(&(task, tid)).copied())
    };
    // pid_for_task is a trap and fails at once for a name that is no longer a task port (the tool released it and the
    // name was reused); mach_vm_read_overwrite is a message, which a port of another kind may never answer. So nothing
    // is read through a name that does not name a task now.
    let mut pid = 0i32;
    if unsafe { pid_for_task(task, &mut pid) } != 0 {
        return None;
    }
    let pid = Some(pid as u64);
    if pid == own_pid {
        return None;
    }
    let mem = Task(task);
    if let Some(i) = hint {
        if let Some(r) = read_state(&mem, TABLE_AT, i, tid) {
            return Some(r);
        }
    }
    let i = find_slot(&mem, TABLE_AT, tid, pid)?;
    if let Some(st) = TASKS.lock().unwrap().as_mut() {
        if st.slots.len() >= MAX_NAMES {
            st.slots.clear();
        }
        st.slots.insert((task, tid), i);
    }
    read_state(&mem, TABLE_AT, i, tid)
}

/// Whether a thread_suspend (`suspend`) or thread_resume of `thread` is the kernel's to answer: a suspend is, for a thread of
/// another process; a resume is, for a thread whose suspend was, even if the program has given up the task's name since.
pub(crate) fn to_the_kernel(suspend: bool, thread: u32) -> bool {
    let another = of_another_process(thread);
    counted(TASKS.lock().unwrap().get_or_insert_with(Inspect::default), suspend, thread, another)
}

fn counted(st: &mut Inspect, suspend: bool, thread: u32, another: bool) -> bool {
    if suspend {
        if another {
            *st.stopped.entry(thread).or_insert(0) += 1;
        } else {
            // The name is this process's own thread's now: what was counted under it was another's.
            st.stopped.remove(&thread);
        }
        return another;
    }
    match st.stopped.get_mut(&thread) {
        Some(n) if *n > 1 => *n -= 1,
        Some(_) => {
            st.stopped.remove(&thread);
        }
        None => return another,
    }
    true
}

/// Whether the thread named `thread` is one of another process's: task_threads gave its name for a task that is not this
/// process now. A thread of this process, or a name of which nothing is known, is not.
pub(crate) fn of_another_process(thread: u32) -> bool {
    of_another_than(BASE.load(Ordering::Relaxed), unsafe { libc::getpid() }, thread)
}

/// of_another_process with this process's table (0 for none) and pid given, as state_with.
pub(crate) fn of_another_than(own: u64, own_pid: i32, thread: u32) -> bool {
    let Some(task) = TASKS.lock().unwrap().as_ref().and_then(|st| st.tasks.get(&thread).copied()) else { return false };
    let mut pid = 0i32;
    if unsafe { pid_for_task(task, &mut pid) } != 0 || pid == own_pid {
        return false;
    }
    // The name may have been given up and be one of this process's threads' now.
    thread_id_of(thread).is_some_and(|tid| own == 0 || find_slot(&Local, own, tid, None).is_none())
}

/// The state reply and the null trailer the kernel appends to every received message.
const REPLY_BYTES: u32 = 40 + ARM_THREAD_STATE64_COUNT * 4;
const TRAILER_BYTES: u32 = 8;

/// Answer the thread_get_state request in `m` in place, as the kernel's MIG reply would arrive: the state for
/// ARM_THREAD_STATE64 when `state` has it and the caller's receive buffer (`rcv_size` bytes) holds it with its
/// trailer, KERN_INVALID_ARGUMENT for a count under 68 (as an arm64 kernel answers), KERN_FAILURE otherwise (the
/// answer before).
///
/// # Safety
/// `m` is a message with msgh_id 3603 of `send_size` bytes (at least a 24-byte header) in a buffer of at least
/// `rcv_size` bytes (MIG sizes it for THREAD_STATE_MAX words). `send_size` is the trap's, not the header's msgh_size
/// word, which a sender need not write.
///
/// Returns how many bytes it wrote.
pub(crate) unsafe fn answer(m: *mut u32, send_size: u32, rcv_size: u32, state: impl FnOnce(u32) -> Option<Regs>) -> u32 {
    let thread = *m.add(2);
    let reply_port = *m.add(3);
    // A request shorter than thread_get_state's 40 bytes has no flavor and count to read: the old answer.
    if send_size < 40 {
        return write_error(m, rcv_size, reply_port, KERN_FAILURE);
    }
    let flavor = *m.add(8);
    let count = *m.add(9);
    let kr = if flavor != ARM_THREAD_STATE64 {
        KERN_FAILURE
    } else if count < ARM_THREAD_STATE64_COUNT {
        KERN_INVALID_ARGUMENT
    } else if rcv_size < REPLY_BYTES + TRAILER_BYTES {
        KERN_FAILURE
    } else if let Some(r) = state(thread) {
        write_reply(m, reply_port, &r);
        return REPLY_BYTES + TRAILER_BYTES;
    } else {
        KERN_FAILURE
    };
    write_error(m, rcv_size, reply_port, kr)
}

/// mig_reply_error_t (36 bytes), as before, and the null trailer after it when the receive buffer holds it. Its length.
unsafe fn write_error(m: *mut u32, rcv_size: u32, reply_port: u32, kr: u32) -> u32 {
    crate::iokit::write_error_reply(m, ID_THREAD_GET_STATE, reply_port, kr);
    if rcv_size >= 36 + TRAILER_BYTES {
        *m.add(9) = 0;
        *m.add(10) = TRAILER_BYTES;
        return 36 + TRAILER_BYTES;
    }
    36
}

unsafe fn write_reply(m: *mut u32, reply_port: u32, r: &Regs) {
    *m = 0x1200;
    *m.add(1) = 40 + ARM_THREAD_STATE64_COUNT * 4;
    *m.add(2) = 0;
    *m.add(3) = reply_port;
    *m.add(4) = 0;
    *m.add(5) = ID_THREAD_GET_STATE + 100;
    *m.add(6) = 0; // NDR record, as the kernel writes it
    *m.add(7) = 1;
    *m.add(8) = 0; // KERN_SUCCESS
    *m.add(9) = ARM_THREAD_STATE64_COUNT;
    for (k, v) in r[..33].iter().enumerate() {
        *m.add(10 + 2 * k) = *v as u32;
        *m.add(11 + 2 * k) = (*v >> 32) as u32;
    }
    *m.add(76) = r[33] as u32; // cpsr
    *m.add(77) = FLAGS_NO_PTRAUTH;
    // mach_msg_trailer_t: MACH_MSG_TRAILER_FORMAT_0, its size.
    *m.add(78) = 0;
    *m.add(79) = TRAILER_BYTES;
}

/// iokit::intercept's thread_get_state branch.
///
/// # Safety
/// As `answer`.
pub(crate) unsafe fn answer_get_state(m: *mut u32, send_size: u32, rcv_size: u32) -> u32 {
    answer(m, send_size, rcv_size, state_of)
}

#[cfg(test)]
#[path = "tstate_tests.rs"]
mod tests;
