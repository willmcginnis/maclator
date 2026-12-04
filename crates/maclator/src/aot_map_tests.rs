//! Mapped translations, seen from outside. A "build" is this test binary run again for one test, which maps an image of
//! real arm64 code at a fixed address, registers it and saves its profile with MACLATOR_AOT_SYNC, so the image is built in
//! that process. A "load" is the binary run again, which maps the same image, loads what the store has (ensure_loaded),
//! runs the image's first block through the JIT's own entry, and writes what it found to MCL_MAP_REPORT: how many of the
//! file's blocks were registered, the block's host address and the memory region it is in (the file backing the region,
//! its share mode, its resident pages, its object), the process's footprint before and after the load and after every
//! page of the code was read, the block's result, and how many mappings were tried.
//!
//! These use the engine's own entry points (register_main, ensure_loaded, save_profile, jit::lookup, the
//! environment) and test hooks that observe or force single operations (`crate::jit::enter_for_tests`, the count of
//! mappings tried, and any others below).

use super::*;
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// mmap calls made by `map_code` in this process (a load counts its own and reports them).
static MAP_ATTEMPTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Called by `map_code` before each mmap.
pub(super) fn note_map_attempt() {
    MAP_ATTEMPTS.fetch_add(1, Ordering::SeqCst);
}

/// Called by `load_file` after a translation passed its checks and before its code is mapped or copied: with
/// MCL_MAP_SWAP_AFTER_CHECKS set, rename that file over the translation's path (once), as a new build is published; with
/// MCL_MAP_DUP2_AFTER_CHECKS set, a guest thread's dup2 of the file it names onto the descriptor the checks read
/// (`dup2_after_checks`).
pub(super) fn after_checks(path: &std::path::Path) {
    if let Some(swap) = std::env::var_os("MCL_MAP_SWAP_AFTER_CHECKS") {
        let swap = std::path::PathBuf::from(swap);
        if swap.exists() {
            std::fs::rename(&swap, path).unwrap();
        }
    }
    if let Some(decoy) = std::env::var_os("MCL_MAP_DUP2_AFTER_CHECKS") {
        dup2_after_checks(path, std::path::Path::new(&decoy));
    }
}

/// The descriptor number `dup2_after_checks` aimed the guest's dup2 at (-1: none yet), the guest's answer (the new
/// number, or minus the errno; i64::MIN: no answer yet), and whether the dup2 had answered before the load went on
/// (-1: not asked).
static DUP2_TARGET: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(-1);
static DUP2_ANSWER: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(i64::MIN);
static DUP2_ANSWERED_BEFORE_LOAD: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(-1);
/// Whether that dup2 had come to the engine's descriptor lock before the load went on (the test's control).
static DUP2_CAME_TO_LOCK: AtomicBool = AtomicBool::new(false);

/// The guest's system call `n` with `args`, made now on this thread: its answer (x0, or minus the errno).
fn guest_call(n: u64, args: &[u64]) -> i64 {
    let mut cpu = maclator_core::cpu::Cpu::new();
    cpu.x[16] = n;
    cpu.x[..args.len()].copy_from_slice(args);
    crate::syscalls::handle_svc(&mut cpu);
    if cpu.cf != 0 { -(cpu.x[0] as i64) } else { cpu.x[0] as i64 }
}

/// A guest posix_spawn of /usr/bin/true, no attributes, with the file actions `kind` names, made as the guest's libSystem
/// makes it: the kernel's file-action list, built here by this process's own libSystem, which lays it out as the guest's
/// does (syscalls::spawn_sources); its answer, and where it ran, the child reaped (an answer of 0 whose child could not be
/// reaped or did not exit 0 is given as i64::MIN). dup2-from-free: a dup2 from the number `free` onto `fd` (natively
/// EBADF); close-free: a close of `free` (natively EBADF); dup2-from-open: a dup2 from `fd` onto `free` (it runs);
/// open-then-dup2: an open of /dev/null at `free`, then a dup2 from it onto `fd` (it runs); refused-open-then-dup2: the same
/// with the engine's reads of the list refused (as under a policy that refuses mach_vm_read_overwrite); none: no file
/// actions (it runs).
fn guest_spawn(kind: &str, fd: i32, free: i32) -> i64 {
    guest_spawn_of("/usr/bin/true", kind, fd, free)
}

/// guest_spawn of the program at `path`.
fn guest_spawn_of(path: &str, kind: &str, fd: i32, free: i32) -> i64 {
    let mut fa: libc::posix_spawn_file_actions_t = std::ptr::null_mut();
    assert_eq!(unsafe { libc::posix_spawn_file_actions_init(&mut fa) }, 0, "the file actions");
    let null = std::ffi::CString::new("/dev/null").unwrap();
    let count: u64 = match kind {
        "dup2-from-free" => {
            assert_eq!(unsafe { libc::posix_spawn_file_actions_adddup2(&mut fa, free, fd) }, 0);
            1
        }
        "dup2-from-open" => {
            assert_eq!(unsafe { libc::posix_spawn_file_actions_adddup2(&mut fa, fd, free) }, 0);
            1
        }
        "close-free" => {
            assert_eq!(unsafe { libc::posix_spawn_file_actions_addclose(&mut fa, free) }, 0);
            1
        }
        "open-then-dup2" | "refused-open-then-dup2" => {
            assert_eq!(unsafe { libc::posix_spawn_file_actions_addopen(&mut fa, free, null.as_ptr(), libc::O_RDONLY, 0) }, 0);
            assert_eq!(unsafe { libc::posix_spawn_file_actions_adddup2(&mut fa, free, fd) }, 0);
            2
        }
        "none" => 0,
        other => panic!("guest_spawn {other}"),
    };
    // The argument descriptor (XNU's user64__posix_spawn_args_desc): attr_size, attrp, file_actions_size, file_actions,
    // then its other pairs, here none. The list's size is the kernel's for its count: 8 + 1,040 for each action.
    let mut adesc = [0u64; 32];
    if count > 0 {
        adesc[2] = 8 + count * 1040;
        adesc[3] = fa as u64;
    }
    let path = std::ffi::CString::new(path).unwrap();
    let argv = [path.as_ptr(), std::ptr::null()];
    let envp: [*const libc::c_char; 1] = [std::ptr::null()];
    let mut pid: libc::pid_t = 0;
    if kind.starts_with("refused-") {
        // The descriptor's file-action pair (its size at 16, its address at 24), which only the list's reader reads.
        crate::guestmem::REFUSE_READS_IN.with(|c| c.set((adesc.as_ptr() as u64 + 16, adesc.as_ptr() as u64 + 32)));
    }
    let r = guest_call(244, &[&mut pid as *mut libc::pid_t as u64, path.as_ptr() as u64, adesc.as_ptr() as u64, argv.as_ptr() as u64, envp.as_ptr() as u64]);
    crate::guestmem::REFUSE_READS_IN.with(|c| c.set((0, 0)));
    let mut r = r;
    if r == 0 {
        let mut st = 0;
        let w = loop {
            let w = unsafe { libc::waitpid(pid, &mut st, 0) };
            if w >= 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                break w;
            }
        };
        if w != pid || !libc::WIFEXITED(st) || libc::WEXITSTATUS(st) != 0 {
            r = i64::MIN;
        }
    }
    unsafe { libc::posix_spawn_file_actions_destroy(&mut fa) };
    r
}

/// A MIG request with id `id` and `body` (what follows the 24-byte header) sent to this task's own port through the
/// guest's mach_msg2 trap (-47), as a 64-bit libsyscall's MIG stub sends one: options MACH_SEND_MSG | MACH_RCV_MSG |
/// MACH64_SEND_KOBJECT_CALL, not vector mode, the header's fields in the registers as well as in the buffer, a reply port
/// of this thread's (mig_get_reply_port), `descriptors` port descriptors (a complex message when not 0). With `refused`, the
/// engine's own reads of guest memory (guestmem::read, mach_vm_read_overwrite) are refused over the buffer meanwhile, as a
/// process whose policy refuses that call has them (the engine cannot read what the request changes); without, they are
/// read (the control: they can be). The trap's answer, and the reply's RetCode (None: no reply with the request's id plus
/// 100 came back).
fn guest_vm_rpc(id: u32, body: &[u8], descriptors: u32, refused: bool) -> (i64, Option<i32>) {
    extern "C" {
        fn mig_get_reply_port() -> u32;
    }
    let task = crate::guestmem::task();
    let reply = unsafe { mig_get_reply_port() };
    // MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, MACH_MSG_TYPE_MAKE_SEND_ONCE), MACH_MSGH_BITS_COMPLEX when it has descriptors.
    let bits: u32 = 19 | (21 << 8) | if descriptors != 0 { 0x8000_0000 } else { 0 };
    let size = (24 + body.len()) as u32;
    let mut buf = vec![0u8; 512];
    for (o, v) in [(0, bits), (4, size), (8, task), (12, reply), (16, 0), (20, id)] {
        buf[o..o + 4].copy_from_slice(&v.to_le_bytes()[..]);
    }
    buf[24..24 + body.len()].copy_from_slice(body);
    let args = [
        buf.as_mut_ptr() as u64,
        1 | 2 | (1u64 << 33),
        bits as u64 | ((size as u64) << 32),
        task as u64 | ((reply as u64) << 32),
        (id as u64) << 32,
        descriptors as u64 | ((reply as u64) << 32),
        buf.len() as u64,
        0,
    ];
    let (lo, hi) = (buf.as_ptr() as u64, buf.as_ptr() as u64 + buf.len() as u64);
    if refused {
        crate::guestmem::REFUSE_READS_IN.with(|c| c.set((lo, hi)));
        assert!(!crate::guestmem::read(lo, &mut [0u8; 8]), "control: the engine's reads of the buffer are refused");
    } else {
        assert!(crate::guestmem::read(lo, &mut [0u8; 8]), "control: the engine's reads of the buffer are not refused");
    }
    let r = guest_call((-47i64) as u64, &args);
    crate::guestmem::REFUSE_READS_IN.with(|c| c.set((0, 0)));
    let u32_at = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
    (r, (u32_at(20) == id + 100).then(|| u32_at(32) as i32))
}

/// A body's bytes, little endian, in order.
fn body(fields: &[&[u8]]) -> Vec<u8> {
    fields.concat()
}

/// A port descriptor naming `port` with disposition MACH_MSG_TYPE_COPY_SEND (12 bytes: name, two pads, disposition, type 0).
fn port_descriptor(port: u32) -> Vec<u8> {
    let mut d = port.to_le_bytes().to_vec();
    d.extend_from_slice(&[0, 0, 0, 0, 0, 0, 19, 0]);
    d
}

/// NDR_record: little endian integers, IEEE floats, ASCII.
const NDR: [u8; 8] = [0, 0, 0, 0, 1, 0, 0, 0];

/// (device, inode) of the file open at descriptor `fd`, None when it is not open.
fn fd_identity(fd: i32) -> Option<(u64, u64)> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    (unsafe { libc::fstat(fd, &mut st) } == 0).then_some((st.st_dev as u64, st.st_ino))
}

/// (device, inode) of the file at `path`.
fn path_identity(path: &std::path::Path) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    let md = std::fs::metadata(path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    (md.dev() as u64, md.ino())
}

/// A guest thread, on a thread of its own, makes the guest's dup2 system call of `decoy` (opened now) onto the number of the
/// descriptor this process has `path` open at, as a program redirecting a descriptor on one thread while another loads a
/// library would. The load goes on 500 ms after the call has come to the engine's descriptor lock (at most 30 s after
/// it began).
fn dup2_after_checks(path: &std::path::Path, decoy: &std::path::Path) {
    use std::os::unix::io::IntoRawFd;
    let want = path_identity(path);
    let fds: Vec<i32> = std::fs::read_dir("/dev/fd").unwrap().flatten().filter_map(|e| e.file_name().to_str()?.parse().ok()).collect();
    let target = *fds.iter().find(|&&fd| fd_identity(fd) == Some(want)).expect("no descriptor of this process has the translation open");
    let source = std::fs::File::open(decoy).unwrap().into_raw_fd();
    DUP2_TARGET.store(target as i64, Ordering::SeqCst);
    let asking = crate::syscalls::TEST_CALLS_ASKING.load(Ordering::SeqCst);
    std::thread::spawn(move || DUP2_ANSWER.store(guest_call(90, &[source as u64, target as u64]), Ordering::SeqCst));
    let until = Instant::now() + Duration::from_secs(30);
    while crate::syscalls::TEST_CALLS_ASKING.load(Ordering::SeqCst) == asking && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(1));
    }
    DUP2_CAME_TO_LOCK.store(crate::syscalls::TEST_CALLS_ASKING.load(Ordering::SeqCst) != asking, Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(500));
    DUP2_ANSWERED_BEFORE_LOAD.store((DUP2_ANSWER.load(Ordering::SeqCst) != i64::MIN) as i64, Ordering::SeqCst);
}

/// Called by `build_image` as it publishes a translation (MCL_MAP_PUBLISH_LOG): a line "<what> <temporary file's name>"
/// appended to that file, so a test sees what was done to the temporary file, and in which order.
pub(super) fn publish_hook(what: &str, tmp: &std::path::Path) {
    let Some(log) = std::env::var_os("MCL_MAP_PUBLISH_LOG") else { return };
    use std::os::unix::fs::OpenOptionsExt;
    if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).mode(0o600).open(&log) {
        let _ = f.write_all(format!("{what} {}\n", tmp.file_name().unwrap_or_default().to_string_lossy()).as_bytes());
    }
}

/// Called by `map_code` after its mmap, with mmap's result and the errno it took: with MCL_TEST_MMAP_ERRNO=<n> the
/// mapping is undone and map_code sees mmap fail with errno n, so a test can drive any errno through the code that reads
/// it; otherwise both are handed back as they were.
pub(super) fn fail_mapping_for_tests(p: *mut libc::c_void, e: i32, len: usize) -> (*mut libc::c_void, i32) {
    let Some(forced) = std::env::var("MCL_TEST_MMAP_ERRNO").ok().and_then(|v| v.parse::<i32>().ok()) else { return (p, e) };
    if p != libc::MAP_FAILED {
        unsafe { libc::munmap(p, len) };
    }
    (libc::MAP_FAILED, forced)
}

/// Reads of a file's attributes by `quarantined` in this process (a load counts its own and reports them).
static XATTR_READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Called by `quarantined` each time it reads a file's attributes.
pub(super) fn note_xattr_read() {
    XATTR_READS.fetch_add(1, Ordering::SeqCst);
}

/// Where the images are mapped: each at one address every time, so a build and a later load register one key.
const SMALL_AT: u64 = 0x7e10_0000_0000;
const SMALL_AT_2: u64 = 0x7e10_0001_0000;
/// Where the replace role maps the source of a remap or memory entry sent as a message (a 16 KiB boundary).
const SOURCE_AT: u64 = 0x7e10_0002_0000;
const BIG_AT: u64 = 0x7e10_0010_0000;
/// The big image: BLOCK, then this many blocks of `movz x0, #k` / `ret`.
const BIG_BLOCKS: usize = 40_000;
/// The block every load runs: `movz x0, #5` / `movz x1, #37` / `add x0, x0, x1` (encodings from clang, as
/// jit_refusal_tests' BLOCK) and `ret`, so x0 ends at 42 and the block leaves to x30.
const BLOCK: [u32; 4] = [0xd280_00a0, 0xd280_04a1, 0x8b01_0000, 0xd65f_03c0];
const RET_TO: u64 = 0x5555_0000;

fn path_of(tag: u8) -> String {
    format!("/x/mcl-map-{tag}")
}

/// Map an image's code at `at` (a hint, checked): BLOCK, then, when `big`, BIG_BLOCKS blocks more. Its range and its
/// entry points (every block's first instruction).
fn map_image(at: u64, big: bool) -> (u64, u64, Vec<u64>) {
    let words = BLOCK.len() + if big { 2 * BIG_BLOCKS } else { 0 };
    let len = (words * 4 + 0x3fff) & !0x3fff;
    let p = unsafe { libc::mmap(at as *mut _, len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
    assert_eq!(p as u64, at, "the image could not be mapped at its address");
    let w = unsafe { std::slice::from_raw_parts_mut(p as *mut u32, words) };
    w[..BLOCK.len()].copy_from_slice(&BLOCK);
    let mut entries = vec![at];
    if big {
        for k in 0..BIG_BLOCKS {
            let i = BLOCK.len() + 2 * k;
            w[i] = 0xd280_0000 | (((k & 0xffff) as u32) << 5);
            w[i + 1] = 0xd65f_03c0;
            entries.push(at + 4 * i as u64);
        }
    }
    (at, at + 4 * words as u64, entries)
}

fn key_of(tag: u8, at: u64) -> String {
    image_key("main", &[tag; 16], &path_of(tag), at)
}

fn footprint() -> u64 {
    let mut ri: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let r = unsafe { libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, &mut ri as *mut _ as *mut libc::rusage_info_t) };
    assert_eq!(r, 0, "proc_pid_rusage");
    ri.ri_phys_footprint
}

extern "C" {
    fn proc_pidinfo(pid: libc::c_int, flavor: libc::c_int, arg: u64, buffer: *mut libc::c_void, buffersize: libc::c_int) -> libc::c_int;
}

/// The memory region containing `addr` (PROC_PIDREGIONPATHINFO, read by the offsets of the SDK's sys/proc_info.h):
/// (path of the file backing it or "-", share mode, ref count, object id, resident, private resident, shared
/// resident pages). None: no region contains `addr` (the call answers with the next region after a hole).
fn region(addr: u64) -> Option<(String, u32, u32, u32, u32, u32, u32)> {
    let mut b = [0u8; 1272];
    let r = unsafe { proc_pidinfo(libc::getpid(), 8, addr, b.as_mut_ptr() as *mut libc::c_void, b.len() as libc::c_int) };
    if r != b.len() as libc::c_int {
        return None;
    }
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let (start, size) = (u64_at(80), u64_at(88));
    if addr < start || addr >= start + size {
        return None;
    }
    let path = std::ffi::CStr::from_bytes_until_nul(&b[248..]).ok().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
    Some((if path.is_empty() { "-".into() } else { path }, u32_at(60), u32_at(52), u32_at(72), u32_at(36), u32_at(64), u32_at(68)))
}

/// A translation file's block count, code length and code offset, and its (pc, offset) entries, read as the format is
/// written, without its checks (what a damaged file says), and without reading its code: a whole-file read would leave
/// megabytes in the heap of a process whose footprint is being measured.
fn file_layout(path: &std::path::Path) -> (usize, usize, usize, Vec<(u64, u64)>) {
    let Ok(mut f) = std::fs::File::open(path) else { return (0, 0, 0, vec![]) };
    let len = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let mut h = [0u8; 32];
    if f.read_exact(&mut h).is_err() {
        return (0, 0, 0, vec![]);
    }
    let rd = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let n = (rd(&h, 16) as usize).min(len.saturating_sub(32) / 16);
    let mut idx = vec![0u8; 16 * n];
    let n = if f.read_exact(&mut idx).is_ok() { n } else { 0 };
    let entries = (0..n).map(|i| (rd(&idx, 16 * i), rd(&idx, 16 * i + 8))).collect();
    (n, rd(&h, 24) as usize, code_offset(n), entries)
}

/// `k` bytes of `path` at `off`.
fn file_bytes(path: &std::path::Path, off: usize, k: usize) -> Vec<u8> {
    use std::os::unix::fs::FileExt;
    let mut b = vec![0u8; k];
    match std::fs::File::open(path).and_then(|f| f.read_exact_at(&mut b, off as u64)) {
        Ok(()) => b,
        Err(_) => vec![],
    }
}

/// The real path of `p` (as a region names its file: the store may be reached through a symbolic link, /var).
fn real(p: &std::path::Path) -> String {
    std::fs::canonicalize(p).unwrap_or_else(|e| panic!("{p:?}: {e}")).to_string_lossy().into_owned()
}

fn build_in_child() {
    let tag: u8 = std::env::var("MCL_MAP_TAG").unwrap().parse().unwrap();
    let at = u64::from_str_radix(&std::env::var("MCL_MAP_AT").unwrap(), 16).unwrap();
    let (start, end, entries) = map_image(at, std::env::var_os("MCL_MAP_BIG").is_some());
    register_main(&path_of(tag), [tag; 16], start, end, entries);
    save_profile();
}

/// One block run at `host` for a cpu at `pc`: (x0, the pc it left at).
fn run_block(pc: u64, host: u64) -> (u64, u64) {
    let mut cpu = maclator_core::cpu::Cpu::new();
    cpu.pc = pc;
    cpu.x[30] = RET_TO;
    crate::jit::enter_for_tests(&mut *cpu, host);
    (cpu.x[0], cpu.pc)
}

fn write_report(path: &std::path::Path, text: &str) {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, text).unwrap();
    std::fs::rename(&tmp, path).unwrap();
}

fn load_in_child() {
    let report = std::path::PathBuf::from(std::env::var_os("MCL_MAP_REPORT").unwrap());
    let tag: u8 = std::env::var("MCL_MAP_TAG").unwrap().parse().unwrap();
    let at = u64::from_str_radix(&std::env::var("MCL_MAP_AT").unwrap(), 16).unwrap();
    let (start, end, entries) = map_image(at, std::env::var_os("MCL_MAP_BIG").is_some());
    let second = std::env::var("MCL_MAP_TAG2").ok().map(|t| {
        let t: u8 = t.parse().unwrap();
        let (s, e, en) = map_image(SMALL_AT_2, false);
        (t, s, e, en)
    });
    if let Ok(profile) = std::env::var("MCL_MAP_SANDBOX") {
        assert!(crate::sandboxcheck::tests::apply(&profile), "the sandbox profile could not be applied");
    }
    register_main(&path_of(tag), [tag; 16], start, end, entries);
    if let Some((t, s, e, en)) = &second {
        register_main(&path_of(*t), [*t; 16], *s, *e, en.clone());
    }
    // MCL_MAP_CHANGE_BEFORE_LOAD: the image's code changed between its registration and its load (an invalidation over its
    // range, as another thread's mapping or instruction-cache invalidation makes while this one registers a library).
    if std::env::var_os("MCL_MAP_CHANGE_BEFORE_LOAD").is_some() {
        crate::jit::invalidate_range(start, end - start);
    }
    let file = cache_dir().join(format!("{}.{}.aot", key_of(tag, at), format_tag()));
    let (n, code_len, code_off, index) = file_layout(&file);
    // MCL_MAP_RUN_IN_CACHE_FIRST: code run in the code cache before the load, at its start, so a copy made next begins
    // in a page whose code has run.
    if std::env::var_os("MCL_MAP_RUN_IN_CACHE_FIRST").is_some() {
        let p = crate::jit::code_cache().alloc(1);
        unsafe { (p as *mut u8).write(0xc3) }; // ret
        let ret: extern "C" fn() = unsafe { std::mem::transmute::<u64, extern "C" fn()>(p) };
        ret();
    }
    // MCL_MAP_SLOW_CALL=close|dup2|dup2-from-free|dup|dupfd|dupfd-cloexec|dupfd-highbits|spawn-<kind>: a guest call stopped between its check and its host call
    // (syscalls::TEST_CALL_BARRIER), as a call that blocks would be, while this thread asks whether it holds the engine's
    // descriptor section (whether a writer could take it now) and, if it does not, loads now, while the call is stopped;
    // then the call goes on, and the load follows if it was not made. The calls: a close of a descriptor of the guest's
    // own (open: it must let the section go, or a close that blocks would hold up the load); a dup2 of that descriptor onto
    // the number that is free now (the lowest, which the load's open would take); a dup2 from that free number onto the
    // open descriptor; a dup, an fcntl F_DUPFD and an fcntl F_DUPFD_CLOEXEC of the free number (and F_DUPFD with bits set
    // above the command's 32); a posix_spawn with the file actions guest_spawn names.
    let slow = std::env::var("MCL_MAP_SLOW_CALL").ok().map(|what| {
        use std::os::unix::io::IntoRawFd;
        let fd = std::fs::File::open("/dev/null").unwrap().into_raw_fd();
        let free = std::fs::File::open("/dev/null").unwrap().into_raw_fd();
        unsafe { libc::close(free) };
        if let Some(kind) = what.strip_prefix("spawn-").map(str::to_string) {
            crate::syscalls::TEST_CALL_BARRIER.store(1, Ordering::SeqCst);
            let call = std::thread::spawn(move || guest_spawn(&kind, fd, free));
            let until = Instant::now() + Duration::from_secs(30);
            while crate::syscalls::TEST_CALL_BARRIER.load(Ordering::SeqCst) != 2 && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(1));
            }
            let stopped = crate::syscalls::TEST_CALL_BARRIER.load(Ordering::SeqCst) == 2;
            let holds = stopped && crate::syscalls::GUEST_DESCRIPTOR_CHANGES.try_write().is_err();
            return (call, fd, free, stopped, holds);
        }
        let (n, args): (u64, [u64; 2]) = match what.as_str() {
            "close" => (6, [fd as u64, 0]),
            "dup2" => (90, [fd as u64, free as u64]),
            "dup2-from-free" => (90, [free as u64, fd as u64]),
            "dup" => (41, [free as u64, 0]),
            "dupfd" => (92, [free as u64, libc::F_DUPFD as u64]),
            "dupfd-cloexec" => (92, [free as u64, libc::F_DUPFD_CLOEXEC as u64]),
            // The command is an int: the upper half of its register is whatever the caller left there.
            "dupfd-highbits" => (92, [free as u64, (1u64 << 32) | libc::F_DUPFD as u64]),
            other => panic!("MCL_MAP_SLOW_CALL={other}"),
        };
        crate::syscalls::TEST_CALL_BARRIER.store(1, Ordering::SeqCst);
        let call = std::thread::spawn(move || guest_call(n, &args));
        let until = Instant::now() + Duration::from_secs(30);
        while crate::syscalls::TEST_CALL_BARRIER.load(Ordering::SeqCst) != 2 && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        let stopped = crate::syscalls::TEST_CALL_BARRIER.load(Ordering::SeqCst) == 2;
        let holds = stopped && crate::syscalls::GUEST_DESCRIPTOR_CHANGES.try_write().is_err();
        (call, fd, free, stopped, holds)
    });
    let fp0 = footprint();
    // The call stopped, holding nothing: the load is made now, while it is stopped.
    let loaded_while_stopped = slow.as_ref().is_some_and(|s| s.3 && !s.4);
    if loaded_while_stopped {
        ensure_loaded();
    }
    let slow = slow.map(|(call, fd, free, stopped, holds)| {
        crate::syscalls::TEST_CALL_BARRIER.store(3, Ordering::SeqCst);
        (call.join().unwrap(), fd, free, stopped, holds)
    });
    if !loaded_while_stopped {
        ensure_loaded();
    }
    let fp1 = footprint();
    let registered = index.iter().filter(|(pc, _)| crate::jit::lookup(*pc).is_some()).count();
    let mut r = format!("blocks={n}\nregistered={registered}\ncode_len={code_len}\nfp0={fp0}\nfp1={fp1}\n");
    if let Some((answer, fd, free, stopped, holds)) = slow {
        let null = Some(path_identity(std::path::Path::new("/dev/null")));
        r += &format!(
            "slow_stopped={}\nslow_holds={}\nslow_loaded_while_stopped={}\nslow_answer={answer}\nfree={free}\n\
             null_at_free={}\nfd_is_null={}\nbarrier_timed_out={}\n",
            stopped as u8,
            holds as u8,
            loaded_while_stopped as u8,
            (fd_identity(free) == null) as u8,
            (fd_identity(fd) == null) as u8,
            crate::syscalls::TEST_CALL_BARRIER_TIMED_OUT.load(Ordering::SeqCst) as u8
        );
    }
    // MCL_MAP_DUP2_AFTER_CHECKS: the guest's dup2 made during the load, its answer (waited for, at most 10 s) and what is
    // at its target number afterwards.
    let target = DUP2_TARGET.load(Ordering::SeqCst);
    if target >= 0 {
        let until = Instant::now() + Duration::from_secs(10);
        while DUP2_ANSWER.load(Ordering::SeqCst) == i64::MIN && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(5));
        }
        let decoy = std::path::PathBuf::from(std::env::var_os("MCL_MAP_DUP2_AFTER_CHECKS").unwrap());
        let is_decoy = fd_identity(target as i32) == Some(path_identity(&decoy));
        r += &format!(
            "dup2_target={target}\ndup2_answer={}\ndup2_answered_before_load={}\nfd_after_is_decoy={}\ndup2_came_to_lock={}\n",
            DUP2_ANSWER.load(Ordering::SeqCst),
            DUP2_ANSWERED_BEFORE_LOAD.load(Ordering::SeqCst),
            is_decoy as u8,
            DUP2_CAME_TO_LOCK.load(Ordering::SeqCst) as u8
        );
    }
    let host = crate::jit::lookup(start);
    if let Some(h) = host {
        let (path, share, refs, obj, res, private, shared) = region(h).unwrap_or(("none".into(), 0, 0, 0, 0, 0, 0));
        r += &format!("host={h:#x}\nregion_file={path}\nshare_mode={share}\nref_count={refs}\nobj_id={obj:#x}\nresident={res}\nprivate_resident={private}\nshared_resident={shared}\n");
        // The block's code as the process sees it, against the file's bytes for it.
        if let Some(&(_, off)) = index.iter().find(|(pc, _)| *pc == start) {
            let k = 32.min(code_len.saturating_sub(off as usize));
            let want = file_bytes(&file, code_off + off as usize, k);
            let got = unsafe { std::slice::from_raw_parts(h as *const u8, k) };
            r += &format!("bytes_equal={}\n", (k > 0 && got == &want[..]) as u8);
            // Read every page of the code, as a run that touches it all would.
            let base = h - off;
            let mut sum = 0u64;
            for o in (0..code_len).step_by(4096) {
                sum = sum.wrapping_add(unsafe { std::ptr::read_volatile((base + o as u64) as *const u8) } as u64);
            }
            std::hint::black_box(sum);
        }
        r += &format!("fp2={}\n", footprint());
        let (x0, pc) = run_block(start, h);
        // After the block has run: the footprint, and whether running it made any page of the region the process's own.
        let private_after = region(h).map(|x| x.5).unwrap_or(u32::MAX);
        r += &format!("x0={x0}\npc={pc:#x}\nfp3={}\nprivate_resident_after={private_after}\n", footprint());
    } else {
        r += "host=none\n";
    }
    if let Some((t, s, _, _)) = &second {
        let k2 = key_of(*t, *s);
        r += &format!("registered2={}\n", file_layout(&cache_dir().join(format!("{k2}.{}.aot", format_tag()))).3.iter().filter(|(pc, _)| crate::jit::lookup(*pc).is_some()).count());
        if let Some(h2) = crate::jit::lookup(*s) {
            r += &format!("region_file2={}\n", region(h2).map(|x| x.0).unwrap_or_else(|| "none".into()));
            let (x0, _) = run_block(*s, h2);
            r += &format!("x0_2={x0}\n");
        }
    }
    r += &format!("attempts={}\nxattr_reads={}\n", MAP_ATTEMPTS.load(Ordering::SeqCst), XATTR_READS.load(Ordering::SeqCst));
    write_report(&report, &r);
    // MCL_MAP_HOLD: stay mapped until the parent makes that file (at most 60 s), then (MCL_MAP_RERUN) run the block again.
    if let Some(hold) = std::env::var_os("MCL_MAP_HOLD") {
        let end = Instant::now() + Duration::from_secs(60);
        while !std::path::Path::new(&hold).exists() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(20));
        }
        // Whether the parent let it go on, or the wait ran out: a rerun before the parent acted proves nothing.
        let released = std::path::Path::new(&hold).exists() as u8;
        if std::env::var_os("MCL_MAP_RERUN").is_some() {
            if let Some(h) = host {
                let (x0, pc) = run_block(start, h);
                write_report(&report.with_extension("after"), &format!("x0_after={x0}\npc_after={pc:#x}\nreleased={released}\n"));
            }
        }
    }
}

/// The race role: an image registered, its translation in the store and not loaded yet. A block its translation lacks (the
/// image's second instruction) is translated, and while that translation has read where in the code cache its code will go
/// and has not yet taken the space, the image's translation is loaded (copied into the code cache) on another thread. Then
/// both blocks run.
fn race_in_child() {
    let report = std::path::PathBuf::from(std::env::var_os("MCL_MAP_REPORT").unwrap());
    let tag: u8 = std::env::var("MCL_MAP_TAG").unwrap().parse().unwrap();
    let at = u64::from_str_radix(&std::env::var("MCL_MAP_AT").unwrap(), 16).unwrap();
    let (start, end, entries) = map_image(at, false);
    register_main(&path_of(tag), [tag; 16], start, end, entries);
    fn load_now() {
        std::thread::spawn(ensure_loaded).join().unwrap();
    }
    crate::jit::BEFORE_CODE_ALLOC.store(load_now as fn() as usize, Ordering::SeqCst);
    let jit = crate::jit::translate_for_tests(start + 4).expect("the second instruction's block is translated");
    let hook_ran = crate::jit::BEFORE_CODE_ALLOC.load(Ordering::SeqCst) == 0;
    let aot = crate::jit::lookup(start).expect("the translation was loaded");
    let (x0_aot, pc_aot) = run_block(start, aot);
    let (x0_jit, pc_jit) = run_block(start + 4, jit);
    write_report(&report, &format!("hook_ran={}\nx0_aot={x0_aot}\npc_aot={pc_aot:#x}\nx0_jit={x0_jit}\npc_jit={pc_jit:#x}\n", hook_ran as u8));
}

/// The replace role: an image's translation loaded (ensure_loaded) and its first block run; a JIT unit elsewhere (`b` to that
/// block) translated, its exit slot chained into the translation's block, and run. Then the guest puts other code over the
/// image's first 16 KiB, `movz x0, #7` / `ret`, through its own system calls (MCL_MAP_REPLACE_HOW): `mmap` (the default),
/// mapped executable from a file (MAP_FIXED, as a library loaded where an unloaded one was); `mach-protect`, mapped from
/// the file readable only, then made executable by mach_vm_protect; `mach-map`, anonymous memory mapped over it by
/// mach_vm_map (fixed, overwriting), readable, writable and executable, and the code written there; and the same Mach calls
/// sent as messages to the task's port (`guest_vm_rpc`), which is the only way a remap goes: `msg-remap` (4813, mach_vm_remap
/// and, from a 64-bit libsyscall, vm_remap) of the file's mapping elsewhere over it, copied; `msg-remap-new` (4821, the same
/// by mach_vm_remap_new and vm_remap_new); `msg-map` (4811, mach_vm_map with a memory object, and vm_map) of a memory entry
/// for the file's mapping, executable; `msg-protect` (4802), mapped from the file readable only, then made executable. Their
/// reply's RetCode is reported (rpc_ret). A message changes two pages (32 KiB), not one: the page after the image's and the
/// page after that are mapped first, each with a block translated at its start, so the report says whether the block on
/// the request's last page lost its translation and the one past its end kept its own. Then the block at that
/// address is looked up and run, as the dispatcher would (translated now if it has no translation), and the JIT unit is run
/// again.
fn replace_in_child() {
    let report = std::path::PathBuf::from(std::env::var_os("MCL_MAP_REPORT").unwrap());
    let tag: u8 = std::env::var("MCL_MAP_TAG").unwrap().parse().unwrap();
    let at = u64::from_str_radix(&std::env::var("MCL_MAP_AT").unwrap(), 16).unwrap();
    let (start, end, entries) = map_image(at, false);
    register_main(&path_of(tag), [tag; 16], start, end, entries);
    ensure_loaded();
    let before = crate::jit::lookup(start).expect("the translation was loaded");
    let (x0_before, _) = run_block(start, before);
    // `b start` at SMALL_AT_2, translated by the JIT, its slot chained into the translation's block, run through the chain.
    let p = unsafe { libc::mmap(SMALL_AT_2 as *mut _, 0x4000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
    assert_eq!(p as u64, SMALL_AT_2, "the branch could not be mapped at its address");
    let off = (start.wrapping_sub(SMALL_AT_2) as i64 >> 2) as u32 & 0x03ff_ffff;
    unsafe { (SMALL_AT_2 as *mut u32).write(0x1400_0000 | off) };
    let unit = crate::jit::translate_for_tests(SMALL_AT_2).expect("the branch is translated");
    let chained = crate::jit::chain_first_slot_for_tests(unit, start);
    let (x0_chain_before, pc_chain_before) = run_block(SMALL_AT_2, unit);
    let how = std::env::var("MCL_MAP_REPLACE_HOW").unwrap_or_else(|_| "mmap".into());
    // A message's range: two guest pages. The page after the image's (the request's last) and the one after it (past the
    // request's end), each with a block (`movz x0, #8` / `ret`) translated at its start.
    let two_pages = how.starts_with("msg-");
    let size: u64 = if two_pages { 0x8000 } else { 0x4000 };
    let (last, past) = (start + 0x4000, start + 0x8000);
    let mut pages = String::new();
    let mut past_host = None;
    if two_pages {
        let p = unsafe { libc::mmap(last as *mut _, 0x8000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
        assert_eq!(p as u64, last, "the two pages after the image could not be mapped at their address");
        for pc in [last, past] {
            unsafe {
                (pc as *mut u32).write(0xd280_0100); // movz x0, #8
                ((pc + 4) as *mut u32).write(0xd65f_03c0); // ret
            }
        }
        let last_host = crate::jit::translate_for_tests(last).expect("the block on the request's last page is translated");
        past_host = Some(crate::jit::translate_for_tests(past).expect("the block past the request is translated"));
        pages = format!("pages_translated={}\n", (crate::jit::lookup(last) == Some(last_host) && crate::jit::lookup(past) == past_host) as u8);
    }
    let code = report.with_extension("code");
    let mut bytes = vec![0u8; size as usize];
    bytes[..4].copy_from_slice(&0xd280_00e0u32.to_le_bytes()); // movz x0, #7
    bytes[4..8].copy_from_slice(&0xd65f_03c0u32.to_le_bytes()); // ret
    std::fs::write(&code, &bytes).unwrap();
    use std::os::unix::io::AsRawFd;
    let f = std::fs::File::open(&code).unwrap();
    let task = crate::guestmem::task() as u64;
    let mut rpc = String::new();
    match how.as_str() {
        "mmap" | "mach-protect" => {
            let prot = if how == "mmap" { libc::PROT_READ | libc::PROT_EXEC } else { libc::PROT_READ };
            let r = guest_call(197, &[start, 0x4000, prot as u64, (libc::MAP_FIXED | libc::MAP_PRIVATE) as u64, f.as_raw_fd() as u64, 0]);
            assert_eq!(r, start as i64, "the guest's mmap");
            if how == "mach-protect" {
                // mach_vm_protect(task, address, size, set_maximum = FALSE, VM_PROT_READ | VM_PROT_EXECUTE)
                assert_eq!(guest_call((-14i64) as u64, &[task, start, 0x4000, 0, 5]), 0, "the guest's mach_vm_protect");
            }
        }
        "mach-map" => {
            let mut at = start;
            // mach_vm_map(task, &at, size, mask 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, VM_PROT_ALL)
            let r = guest_call((-15i64) as u64, &[task, &mut at as *mut u64 as u64, 0x4000, 0, 0x4000, 7]);
            assert_eq!((r, at), (0, start), "the guest's mach_vm_map");
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), start as *mut u8, 8) };
        }
        "msg-remap" | "msg-remap-new" | "msg-map" | "msg-protect" => {
            const FIXED_OVERWRITE: u32 = 0x4000;
            let (id, req, descriptors) = match how.as_str() {
                "msg-protect" => {
                    let r = guest_call(197, &[start, size, libc::PROT_READ as u64, (libc::MAP_FIXED | libc::MAP_PRIVATE) as u64, f.as_raw_fd() as u64, 0]);
                    assert_eq!(r, start as i64, "the guest's mmap, readable only");
                    // NDR, address, size, set_maximum FALSE, VM_PROT_READ | VM_PROT_EXECUTE
                    (4802, body(&[&NDR[..], &start.to_le_bytes()[..], &size.to_le_bytes()[..], &0u32.to_le_bytes()[..], &5u32.to_le_bytes()[..]]), 0)
                }
                _ => {
                    // The file's code mapped elsewhere by the host (not the guest: that mapping is only a source), readable
                    // and executable for the map's memory entry; at a 16 KiB boundary, as a guest's own mapping is, since a
                    // remap from a source inside a guest page reaches further (data_size) than the two pages tested here.
                    let src = unsafe { libc::mmap(SOURCE_AT as *mut _, size as usize, libc::PROT_READ | libc::PROT_EXEC, libc::MAP_PRIVATE, f.as_raw_fd(), 0) };
                    assert_eq!(src as u64, SOURCE_AT, "the source mapping: {}", std::io::Error::last_os_error());
                    let src = src as u64;
                    let tail: Vec<u8> = match how.as_str() {
                        // ..., copy TRUE, VM_INHERIT_DEFAULT
                        "msg-remap" => body(&[&1u32.to_le_bytes()[..], &1u32.to_le_bytes()[..]]),
                        // ..., copy TRUE, cur and max VM_PROT_READ, VM_INHERIT_DEFAULT
                        "msg-remap-new" => body(&[&1u32.to_le_bytes()[..], &1u32.to_le_bytes()[..], &1u32.to_le_bytes()[..], &1u32.to_le_bytes()[..]]),
                        _ => vec![],
                    };
                    match how.as_str() {
                        "msg-map" => {
                            extern "C" {
                                fn mach_make_memory_entry_64(target: u32, size: *mut u64, offset: u64, permission: i32, handle: *mut u32, parent: u32) -> i32;
                            }
                            let (mut entry_size, mut entry) = (size, 0u32);
                            let kr = unsafe { mach_make_memory_entry_64(task as u32, &mut entry_size, src, 5, &mut entry, 0) };
                            assert_eq!(kr, 0, "the memory entry for the code");
                            let id = 4811;
                            // object, NDR, address, size, mask 0, flags, offset 0, copy FALSE, cur and max R|X, VM_INHERIT_DEFAULT
                            (id, body(&[&1u32.to_le_bytes()[..], &port_descriptor(entry)[..], &NDR[..], &start.to_le_bytes()[..], &size.to_le_bytes()[..], &0u64.to_le_bytes()[..],
                                &FIXED_OVERWRITE.to_le_bytes()[..], &0u64.to_le_bytes()[..], &0u32.to_le_bytes()[..], &5u32.to_le_bytes()[..], &5u32.to_le_bytes()[..], &1u32.to_le_bytes()[..]]), 1)
                        }
                        _ => {
                            let id = if how == "msg-remap" { 4813 } else { 4821 };
                            // src_task, NDR, target_address, size, mask 0, flags, src_address, then the tail above
                            (id, body(&[&1u32.to_le_bytes()[..], &port_descriptor(task as u32)[..], &NDR[..], &start.to_le_bytes()[..], &size.to_le_bytes()[..], &0u64.to_le_bytes()[..],
                                &FIXED_OVERWRITE.to_le_bytes()[..], &src.to_le_bytes()[..], &tail[..]]), 1)
                        }
                    }
                }
            };
            let (r, ret) = guest_vm_rpc(id, &req, descriptors, std::env::var_os("MCL_MAP_RPC_REFUSED").is_some());
            rpc = format!("rpc_answer={r}\nrpc_ret={}\n", ret.map_or("none".into(), |v| v.to_string()));
        }
        other => panic!("MCL_MAP_REPLACE_HOW={other}"),
    }
    let after = crate::jit::lookup(start);
    // The JIT unit at SMALL_AT_2 is outside the changed range: kept by a change read from the request, dropped with every
    // other translation where the request could not be read.
    let unit_kept = crate::jit::lookup(SMALL_AT_2) == Some(unit);
    if two_pages {
        pages += &format!("last_page_dropped={}\npast_page_kept={}\n", crate::jit::lookup(last).is_none() as u8, (crate::jit::lookup(past) == past_host) as u8);
    }
    let host = after.or_else(|| crate::jit::translate_for_tests(start)).expect("the new code's block is translated");
    let (x0_after, pc_after) = run_block(start, host);
    let (x0_chain_after, pc_chain_after) = run_block(SMALL_AT_2, unit);
    write_report(
        &report,
        &format!(
            "x0_before={x0_before}\nlookup_after={}\nsame_host={}\nx0_after={x0_after}\npc_after={pc_after:#x}\n\
             chained_to_old={}\nx0_chain_before={x0_chain_before}\npc_chain_before={pc_chain_before:#x}\n\
             x0_chain_after={x0_chain_after}\npc_chain_after={pc_chain_after:#x}\nunit_kept={}\n{rpc}{pages}",
            after.map_or("none".into(), |h| format!("{h:#x}")),
            (after == Some(before)) as u8,
            (chained == Some(before)) as u8,
            unit_kept as u8
        ),
    );
}

/// `xpaclri`, which the JIT leaves to the interpreter (a helper call each time). Sixteen in every turn of the loops below
/// make a turn slow, so a loop comes back to its dispatcher (when its budget, 65,536 instructions, runs out) far less often:
/// without them, one of those returns fell between another thread's change and its flag about three times in four on the
/// reproduction run, and before the fix such a return is what ended a stale run, so the test could not tell.
const SLOW: [u32; 16] = [0xd503_20ff; 16];

/// The loop a guest thread runs in the ibtc role (encodings from clang, `otool -t`), x9 the block it calls, x10 three words
/// (a flag, its answer, its count of turns): `ldar x3, [x10]` / `blr x9` / SLOW / `cmp x3, #0` / `cinc x5, x5, ne` / `add x6,
/// x6, #1` / `str x6, [x10, #16]` / `ccmp x0, #7, #0, ne` / `b.ne` to the start: it reads the flag, then calls the block,
/// counts in x5 the calls it made after reading the flag set, and loops until a call made after it read the flag set returns
/// 7. Then `str x5, [x10, #8]` and the thread's own end: bsdthread_terminate (x16 = 361) with every argument 0.
fn ibtc_loop() -> Vec<u32> {
    [
        &[0xc8df_fd43, 0xd63f_0120][..],
        &SLOW[..],
        &[0xf100_007f, 0x9a85_04a5, 0x9100_04c6, 0xf900_0946, 0xfa47_1800, 0x54ff_fd21, 0xf900_0545, 0xd280_2d30, 0xd280_0000, 0xd280_0001, 0xd280_0002, 0xd280_0003, 0xd400_1001][..],
    ]
    .concat()
}

/// The loop a guest thread runs in the isb role (encodings from clang, `otool -t`), x10 three words (a flag, its answer, its
/// count of turns): SLOW / `ldar x3, [x10]` / `isb` / `movz x0, #1` / `add x6, x6, #1` / `str x6, [x10, #16]` / `cbz x3` to
/// the start: one block that branches back to itself while the flag is clear, so it loops inside its translation. Then
/// `str x0, [x10, #8]` and the thread's own end (as ibtc_loop's). `ISB_NEW` is `movz x0, #2`, which the role writes over the
/// `movz x0, #1`, the loop's word ISB_NEW_AT.
fn isb_loop() -> Vec<u32> {
    [
        &SLOW[..],
        &[0xc8df_fd43, 0xd503_3fdf, 0xd280_0020, 0x9100_04c6, 0xf900_0946, 0xb4ff_fd63, 0xf900_0540, 0xd280_2d30, 0xd280_0000, 0xd280_0001, 0xd280_0002, 0xd280_0003, 0xd400_1001][..],
    ]
    .concat()
}
const ISB_NEW: u32 = 0xd280_0040;
const ISB_NEW_AT: u64 = 4 * 18;

/// A guest thread of its own that runs from `pc` through the dispatcher (jit::run), as a guest thread runs, with x9 = `target`
/// and x10 = `cell`, until it ends itself (bsdthread_terminate).
fn spawn_guest_loop(pc: u64, target: u64, cell: u64) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut cpu = maclator_core::cpu::Cpu::new();
        cpu.pc = pc;
        cpu.x[9] = target;
        cpu.x[10] = cell;
        crate::jit::run(&mut cpu);
    })
}

/// Three words a guest loop reads and writes (a flag, its answer, its count of turns), for the life of the process.
fn loop_cell() -> &'static [std::sync::atomic::AtomicU64; 3] {
    Box::leak(Box::new([std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)]))
}

/// Wait (at most 60 s) until the loop has turned `n` times; the count it reached.
fn wait_turns(cell: &[std::sync::atomic::AtomicU64; 3], n: u64) -> u64 {
    let until = Instant::now() + Duration::from_secs(60);
    while cell[2].load(Ordering::SeqCst) < n && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(2));
    }
    cell[2].load(Ordering::SeqCst)
}

/// Wait (at most 60 s) until the loop has written its answer and ended; whether it did, and the answer.
fn wait_answer(cell: &[std::sync::atomic::AtomicU64; 3], t: std::thread::JoinHandle<()>) -> (bool, u64) {
    let until = Instant::now() + Duration::from_secs(60);
    while cell[1].load(Ordering::SeqCst) == 0 && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(2));
    }
    let answer = cell[1].load(Ordering::SeqCst);
    if answer != 0 {
        t.join().unwrap();
    }
    (answer != 0, answer)
}

/// The ibtc role: a guest thread loops calling a block by `blr`, so through its indirect-branch table (ibtc_loop), until it
/// has turned at least 20,000 times, long translated and chained, its table filled. The block: an image's first block, its
/// translation loaded (ensure_loaded); or, in the ibtc-jit role, `movz x0, #42` / `ret` of its own, which the JIT translates.
/// Then this thread puts other code there as the guest does, and only after that sets the loop's flag: for the image, its
/// mmap of a file over the image (as the replace role: `movz x0, #7` / `ret`); for the JIT's block, `movz x0, #7` written over
/// its first instruction and the instruction cache invalidated over it (the guest's IC IVAU, taken in handle_exit). The
/// loop's answer is how many calls it made after it had read the flag, the last being the first that ran the new code: 1
/// when its first call after the flag ran it.
fn ibtc_in_child(jit: bool) {
    let report = std::path::PathBuf::from(std::env::var_os("MCL_MAP_REPORT").unwrap());
    let tag: u8 = std::env::var("MCL_MAP_TAG").unwrap().parse().unwrap();
    let at = u64::from_str_radix(&std::env::var("MCL_MAP_AT").unwrap(), 16).unwrap();
    let p = unsafe { libc::mmap(SMALL_AT_2 as *mut _, 0x4000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
    assert_eq!(p as u64, SMALL_AT_2, "the loop could not be mapped at its address");
    let words = ibtc_loop();
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), SMALL_AT_2 as *mut u32, words.len()) };
    let target = if jit {
        let t = SMALL_AT_2 + 0x1000;
        unsafe {
            (t as *mut u32).write(0xd280_0540); // movz x0, #42
            ((t + 4) as *mut u32).write(0xd65f_03c0); // ret
        }
        t
    } else {
        let (start, end, entries) = map_image(at, false);
        register_main(&path_of(tag), [tag; 16], start, end, entries);
        ensure_loaded();
        start
    };
    let before = if jit { None } else { Some(crate::jit::lookup(target).expect("the translation was loaded")) };
    let cell = loop_cell();
    let t = spawn_guest_loop(SMALL_AT_2, target, cell.as_ptr() as u64);
    let turns = wait_turns(cell, 20_000);
    let before = before.or_else(|| crate::jit::lookup(target));
    if jit {
        unsafe { (target as *mut u32).write_volatile(0xd280_00e0) }; // movz x0, #7
        let mut cpu = maclator_core::cpu::Cpu::new();
        assert!(crate::engine::handle_exit(&mut cpu, maclator_core::interp::Exit::IcInvalidate(target)), "the IC IVAU");
    } else {
        let code = report.with_extension("code");
        let mut bytes = vec![0u8; 0x4000];
        bytes[..4].copy_from_slice(&0xd280_00e0u32.to_le_bytes()[..]); // movz x0, #7
        bytes[4..8].copy_from_slice(&0xd65f_03c0u32.to_le_bytes()[..]); // ret
        std::fs::write(&code, &bytes).unwrap();
        use std::os::unix::io::AsRawFd;
        let f = std::fs::File::open(&code).unwrap();
        let r = guest_call(197, &[target, 0x4000, (libc::PROT_READ | libc::PROT_EXEC) as u64, (libc::MAP_FIXED | libc::MAP_PRIVATE) as u64, f.as_raw_fd() as u64, 0]);
        assert_eq!(r, target as i64, "the guest's mmap");
    }
    let dropped = before.is_some() && crate::jit::lookup(target) != before;
    cell[0].store(1, Ordering::SeqCst);
    let (ended, answer) = wait_answer(cell, t);
    write_report(&report, &format!("turns_before={turns}\ndropped={}\nended={}\ncalls_after_flag={answer}\n", dropped as u8, ended as u8));
}

/// The isb role: a guest thread loops in one translated block that branches back to itself (isb_loop) until it has turned at
/// least 20,000 times. Then this thread writes a new instruction over the loop's `movz x0, #1` and invalidates the instruction
/// cache over it, as a guest thread does (its IC IVAU, which the engine takes in handle_exit), and only after that sets the
/// loop's flag. The loop's answer is x0 as the iteration that read the flag set left it: after its ISB, Arm requires the new
/// instruction (2), not the old (1).
fn isb_in_child() {
    let report = std::path::PathBuf::from(std::env::var_os("MCL_MAP_REPORT").unwrap());
    let p = unsafe { libc::mmap(SMALL_AT_2 as *mut _, 0x4000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
    assert_eq!(p as u64, SMALL_AT_2, "the loop could not be mapped at its address");
    let words = isb_loop();
    assert_eq!(words[ISB_NEW_AT as usize / 4], 0xd280_0020, "control: the word the role changes is the loop's movz x0, #1");
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), SMALL_AT_2 as *mut u32, words.len()) };
    let cell = loop_cell();
    let t = spawn_guest_loop(SMALL_AT_2, 0, cell.as_ptr() as u64);
    let turns = wait_turns(cell, 20_000);
    // The loop's translation now; once dropped, the loop may well translate itself again (fixed, it leaves at its ISB and
    // comes back to its start), so "dropped" is "not this translation", not "none".
    let before = crate::jit::lookup(SMALL_AT_2);
    let translated = before.is_some();
    unsafe { ((SMALL_AT_2 + ISB_NEW_AT) as *mut u32).write_volatile(ISB_NEW) };
    let mut cpu = maclator_core::cpu::Cpu::new();
    assert!(crate::engine::handle_exit(&mut cpu, maclator_core::interp::Exit::IcInvalidate(SMALL_AT_2 + ISB_NEW_AT)), "the IC IVAU");
    let dropped = translated && crate::jit::lookup(SMALL_AT_2) != before;
    cell[0].store(1, Ordering::SeqCst);
    let (ended, answer) = wait_answer(cell, t);
    write_report(&report, &format!("turns_before={turns}\ntranslated={}\ndropped={}\nended={}\nx0={answer}\n", translated as u8, dropped as u8, ended as u8));
}

/// The isb-hooked role: as the isb role, but the change (and then the flag) is made by the looping thread itself, from the
/// interpreter's test hook (jit::TEST_INTERP_HOOK), when after 20,000 turns it next reaches the last of SLOW: inside the
/// loop's translated block, after its entry and before its `ldar` and ISB, every time (the isb role's change, made by
/// another thread, lands there only when the timing puts it there). The loop's answer is x0 as that turn left it.
fn isb_hooked_in_child() {
    let report = std::path::PathBuf::from(std::env::var_os("MCL_MAP_REPORT").unwrap());
    let p = unsafe { libc::mmap(SMALL_AT_2 as *mut _, 0x4000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
    assert_eq!(p as u64, SMALL_AT_2, "the loop could not be mapped at its address");
    let words = isb_loop();
    assert_eq!(words[SLOW.len() - 1], 0xd503_20ff, "control: the hooked word is the last of SLOW");
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), SMALL_AT_2 as *mut u32, words.len()) };
    let cell = loop_cell();
    ISB_HOOK_CELL.store(cell.as_ptr() as u64, Ordering::SeqCst);
    let t = spawn_guest_loop(SMALL_AT_2, 0, cell.as_ptr() as u64);
    let turns = wait_turns(cell, 20_000);
    let before = crate::jit::lookup(SMALL_AT_2);
    ISB_HOOK_BEFORE.store(before.unwrap_or(0), Ordering::SeqCst);
    crate::jit::TEST_INTERP_HOOK.store(isb_hook as fn() as usize, Ordering::SeqCst);
    crate::jit::TEST_INTERP_HOOK_AT.store(SMALL_AT_2 + 4 * (SLOW.len() as u64 - 1), Ordering::SeqCst);
    let (ended, answer) = wait_answer(cell, t);
    write_report(
        &report,
        &format!(
            "turns_before={turns}\ntranslated={}\nhooked={}\ndropped={}\nended={}\nx0={answer}\n",
            before.is_some() as u8,
            ISB_HOOK_RAN.load(Ordering::SeqCst) as u8,
            ISB_HOOK_DROPPED.load(Ordering::SeqCst) as u8,
            ended as u8
        ),
    );
}

static ISB_HOOK_CELL: AtomicU64 = AtomicU64::new(0);
static ISB_HOOK_BEFORE: AtomicU64 = AtomicU64::new(0);
static ISB_HOOK_RAN: AtomicBool = AtomicBool::new(false);
static ISB_HOOK_DROPPED: AtomicBool = AtomicBool::new(false);

/// isb_hooked_in_child's change, on the looping thread: the new instruction over the loop's `movz x0, #1`, the instruction
/// cache invalidated over it (the guest's IC IVAU, taken in handle_exit), then the loop's flag.
fn isb_hook() {
    unsafe { ((SMALL_AT_2 + ISB_NEW_AT) as *mut u32).write_volatile(ISB_NEW) };
    let mut cpu = maclator_core::cpu::Cpu::new();
    assert!(crate::engine::handle_exit(&mut cpu, maclator_core::interp::Exit::IcInvalidate(SMALL_AT_2 + ISB_NEW_AT)), "the IC IVAU");
    let before = ISB_HOOK_BEFORE.load(Ordering::SeqCst);
    ISB_HOOK_DROPPED.store(before != 0 && crate::jit::lookup(SMALL_AT_2) != Some(before), Ordering::SeqCst);
    ISB_HOOK_RAN.store(true, Ordering::SeqCst);
    let flag = ISB_HOOK_CELL.load(Ordering::SeqCst) as *const AtomicU64;
    unsafe { (*flag).store(1, Ordering::SeqCst) };
}

/// The badtail role: a mach_vm_remap request (4813) to this task whose 24-byte header is readable and whose body runs into
/// a page with no access, sent through the guest's trap -47 with its full send size. Natively the kernel refuses the send
/// (MACH_SEND_INVALID_DATA) and the program goes on; the engine must too, not fault reading the body. Its answer.
fn badtail_in_child() {
    let report = std::path::PathBuf::from(std::env::var_os("MCL_MAP_REPORT").unwrap());
    let p = unsafe { libc::mmap(std::ptr::null_mut(), 0x8000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
    assert!(p != libc::MAP_FAILED, "two pages");
    let page2 = p as u64 + 0x4000;
    // Unreadable, and kept so (an unmapped hole could be reused by an allocation in between).
    assert_eq!(unsafe { libc::mprotect(page2 as *mut _, 0x4000, libc::PROT_NONE) }, 0, "the second page unreadable");
    let msg = page2 - 40;
    let task = crate::guestmem::task();
    let (bits, size, id): (u32, u32, u32) = (19 | 0x8000_0000, 92, 4813);
    for (o, v) in [(0u64, bits), (4, size), (8, task), (12, 0), (16, 0), (20, id), (24, 1), (28, task)] {
        unsafe { ((msg + o) as *mut u32).write_unaligned(v) };
    }
    let mut probe = [0u8; 92];
    let readable = crate::guestmem::read(msg, &mut probe[..40]) && !crate::guestmem::read(msg, &mut probe);
    // MCL_MAP_BADTAIL_REFUSED: the engine's own reads (guestmem::read) refused over the message while it is sent, as under
    // a policy that refuses mach_vm_read_overwrite: the engine cannot tell the body is unreadable and must not read it.
    if std::env::var_os("MCL_MAP_BADTAIL_REFUSED").is_some() {
        crate::guestmem::REFUSE_READS_IN.with(|c| c.set((msg, msg + size as u64)));
    }
    // MACH_SEND_MSG | MACH64_SEND_KOBJECT_CALL; no receive.
    let args = [msg, 1 | (1u64 << 33), bits as u64 | ((size as u64) << 32), task as u64, (id as u64) << 32, 1, 0, 0];
    let r = guest_call((-47i64) as u64, &args);
    crate::guestmem::REFUSE_READS_IN.with(|c| c.set((0, 0)));
    write_report(&report, &format!("answer={r:#x}\nheader_readable_body_not={}\n", readable as u8));
}

/// The spawn-no-lock role: the engine's descriptor lock held to write by this thread (own_descriptor_section, as a load or a
/// save holds it while it has a store file open), and a guest posix_spawn made on another thread with the file actions
/// MCL_MAP_SPAWN_KIND names (guest_spawn). Reported: whether the spawn asked for the lock (TEST_CALLS_ASKING moved), whether
/// it answered while the lock was held (within 30 s; or, once it asked, within 500 ms more), its answer once the lock was
/// let go ("none" if it did not answer within 60 s more), and the reads refused on its thread (the refused kind's
/// control).
fn spawn_no_lock_in_child() {
    use std::os::unix::io::IntoRawFd;
    let report = std::path::PathBuf::from(std::env::var_os("MCL_MAP_REPORT").unwrap());
    let kind = std::env::var("MCL_MAP_SPAWN_KIND").unwrap();
    let fd = std::fs::File::open("/dev/null").unwrap().into_raw_fd();
    let free = std::fs::File::open("/dev/null").unwrap().into_raw_fd();
    unsafe { libc::close(free) };
    let held = crate::syscalls::own_descriptor_section();
    let asking = crate::syscalls::TEST_CALLS_ASKING.load(Ordering::SeqCst);
    let (tx, rx) = std::sync::mpsc::channel();
    let call = std::thread::spawn(move || {
        let before = crate::guestmem::REFUSALS_NOTED.with(|c| c.get());
        let r = guest_spawn(&kind, fd, free);
        let _ = tx.send((r, crate::guestmem::REFUSALS_NOTED.with(|c| c.get()) - before));
    });
    let until = Instant::now() + Duration::from_secs(30);
    let mut early = None;
    while early.is_none() && Instant::now() < until {
        if crate::syscalls::TEST_CALLS_ASKING.load(Ordering::SeqCst) != asking {
            early = rx.recv_timeout(Duration::from_millis(500)).ok();
            break;
        }
        early = rx.recv_timeout(Duration::from_millis(5)).ok();
    }
    let asked = crate::syscalls::TEST_CALLS_ASKING.load(Ordering::SeqCst) != asking;
    drop(held);
    let answered = early.or_else(|| rx.recv_timeout(Duration::from_secs(60)).ok());
    // A spawn that never answered is left as it is: the report says so, and the process ends with it.
    if answered.is_some() {
        call.join().unwrap();
    }
    let (answer, refusals) = answered.map_or(("none".to_string(), 0), |(r, n)| (r.to_string(), n));
    write_report(&report, &format!("asked={}\nanswered_while_held={}\nanswer={answer}\nrefusals={refusals}\n", asked as u8, early.is_some() as u8));
}

/// The spawn-fifo role: a guest posix_spawn of a FIFO with no writer (mode 755), made on another thread, with the file
/// actions MCL_MAP_SPAWN_KIND names (guest_spawn_of): a dup2 from a free number, for which the spawn holds the engine's
/// descriptor lock across its host call, or none. Reported: whether the spawn asked for the lock, whether it answered within
/// 10 s, whether this thread could then take the lock to write (within 5 s), the spawn's answer (if it had not answered, a
/// writer is opened on the FIFO and closed, which lets an open of it go on, and the answer awaited 10 s more; "none" if it
/// still did not come), and the same spawn's answer natively (this process's libSystem posix_spawn, its error as minus the
/// errno, or 0).
fn spawn_fifo_in_child() {
    use std::os::unix::io::IntoRawFd;
    let report = std::path::PathBuf::from(std::env::var_os("MCL_MAP_REPORT").unwrap());
    let kind = std::env::var("MCL_MAP_SPAWN_KIND").unwrap();
    let dir = std::env::temp_dir().join(format!("mcl-map-fifo-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fifo = dir.join("f").to_string_lossy().into_owned();
    let fc = std::ffi::CString::new(fifo.as_str()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(fc.as_ptr(), 0o755) }, 0, "mkfifo");
    let fd = std::fs::File::open("/dev/null").unwrap().into_raw_fd();
    let free = std::fs::File::open("/dev/null").unwrap().into_raw_fd();
    unsafe { libc::close(free) };
    let asking = crate::syscalls::TEST_CALLS_ASKING.load(Ordering::SeqCst);
    let (tx, rx) = std::sync::mpsc::channel();
    let (path, k) = (fifo.clone(), kind.clone());
    std::thread::spawn(move || {
        let _ = tx.send(guest_spawn_of(&path, &k, fd, free));
    });
    let mut answer = rx.recv_timeout(Duration::from_secs(10)).ok();
    let in_time = answer.is_some();
    let (ltx, lrx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        drop(crate::syscalls::own_descriptor_section());
        let _ = ltx.send(());
    });
    let lock_free = lrx.recv_timeout(Duration::from_secs(5)).is_ok();
    if answer.is_none() {
        let w = unsafe { libc::open(fc.as_ptr(), libc::O_WRONLY | libc::O_NONBLOCK) };
        std::thread::sleep(Duration::from_millis(200));
        if w >= 0 {
            unsafe { libc::close(w) };
        }
        answer = rx.recv_timeout(Duration::from_secs(10)).ok();
    }
    let asked = crate::syscalls::TEST_CALLS_ASKING.load(Ordering::SeqCst) != asking;
    // Natively: the same file actions, made by this process's libSystem.
    let mut fa: libc::posix_spawn_file_actions_t = std::ptr::null_mut();
    assert_eq!(unsafe { libc::posix_spawn_file_actions_init(&mut fa) }, 0, "the file actions");
    if kind == "dup2-from-free" {
        assert_eq!(unsafe { libc::posix_spawn_file_actions_adddup2(&mut fa, free, fd) }, 0);
    }
    let argv = [fc.as_ptr() as *mut libc::c_char, std::ptr::null_mut()];
    let envp: [*mut libc::c_char; 1] = [std::ptr::null_mut()];
    let mut pid: libc::pid_t = 0;
    let n = unsafe { libc::posix_spawn(&mut pid, fc.as_ptr(), &fa, std::ptr::null(), argv.as_ptr(), envp.as_ptr()) };
    if n == 0 {
        let mut st = 0;
        unsafe { libc::waitpid(pid, &mut st, 0) };
    }
    unsafe { libc::posix_spawn_file_actions_destroy(&mut fa) };
    let _ = std::fs::remove_file(&fifo);
    let _ = std::fs::remove_dir(&dir);
    let answer = answer.map_or("none".to_string(), |r| r.to_string());
    write_report(
        &report,
        &format!("asked={}\nanswered_in_time={}\nlock_free={}\nanswer={answer}\nnative={}\n", asked as u8, in_time as u8, lock_free as u8, -n),
    );
}

/// The mach-map-unaligned role: a block translated at the start of a page of the guest's, then that page mapped over by the
/// guest's mach_vm_map trap (fixed, overwriting, VM_PROT_ALL) whose address out-parameter is 4 bytes past an 8-byte
/// boundary, as a packed structure of the guest's can place it. Reported: whether the block had its translation, the call's
/// answer, the address the kernel wrote back, whether the page's old instruction is gone (the new anonymous memory reads
/// 0), and whether the block's translation was dropped.
fn mach_map_unaligned_in_child() {
    let report = std::path::PathBuf::from(std::env::var_os("MCL_MAP_REPORT").unwrap());
    let task = crate::guestmem::task() as u64;
    let rw = (libc::PROT_READ | libc::PROT_WRITE) as u64;
    let page = guest_call(197, &[0, 0x4000, rw, (libc::MAP_PRIVATE | libc::MAP_ANON) as u64, (-1i64) as u64, 0]);
    assert!(page > 0 && page & 0x3fff == 0, "the guest's mmap gave a page: {page:#x}");
    let page = page as u64;
    unsafe {
        (page as *mut u32).write(0xd280_00e0); // movz x0, #7
        ((page + 4) as *mut u32).write(0xd65f_03c0); // ret
    }
    let host = crate::jit::translate_for_tests(page).expect("the block is translated");
    let translated = crate::jit::lookup(page) == Some(host);
    let mut slot = [0u64; 2];
    let at = slot.as_mut_ptr() as u64 + 4;
    unsafe { (at as *mut u64).write_unaligned(page) };
    // mach_vm_map(task, at, size, mask 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, VM_PROT_ALL)
    let r = guest_call((-15i64) as u64, &[task, at, 0x4000, 0, 0x4000, 7]);
    let mapped = unsafe { (at as *const u64).read_unaligned() };
    let erased = unsafe { (page as *const u32).read_volatile() } == 0;
    write_report(
        &report,
        &format!(
            "translated={}\nanswer={r}\nmapped_at={mapped:#x}\npage={page:#x}\nerased={}\ndropped={}\n",
            translated as u8,
            erased as u8,
            crate::jit::lookup(page).is_none() as u8
        ),
    );
}

type Report = HashMap<String, String>;

fn parse(text: &str) -> Report {
    text.lines().filter_map(|l| l.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

fn get<'a>(r: &'a Report, k: &str) -> &'a str {
    r.get(k).map(String::as_str).unwrap_or("absent")
}

fn num(r: &Report, k: &str) -> u64 {
    get(r, k).parse().unwrap_or_else(|_| panic!("{k} is {:?} in {r:?}", get(r, k)))
}

/// A test's own store; removed when the test ends.
struct MapRun {
    dir: std::path::PathBuf,
    test: &'static str,
    loads: std::cell::Cell<u32>,
}

impl MapRun {
    fn new(test: &'static str, tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mcl-map-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = dir.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&cache, std::fs::Permissions::from_mode(0o700)).unwrap();
        MapRun { dir, test, loads: std::cell::Cell::new(0) }
    }

    fn store(&self) -> std::path::PathBuf {
        self.dir.join("cache")
    }

    fn aot(&self, tag: u8, at: u64) -> std::path::PathBuf {
        self.store().join(format!("{}.{}.aot", key_of(tag, at), format_tag()))
    }

    /// The command for one run of the child in `role`. Every setting a test's child can read is cleared first
    /// (once_tests::TEST_SETTINGS), then this run's are set.
    fn cmd(&self, role: &str, tag: u8, at: u64, big: bool, env: &[(&str, &str)]) -> std::process::Command {
        let mut c = std::process::Command::new(std::env::current_exe().unwrap());
        for k in super::once_tests::TEST_SETTINGS {
            c.env_remove(k);
        }
        c.args(["--exact", self.test, "--test-threads=1", "--nocapture"])
            .env("MCL_MAP_ROLE", role)
            .env("MCL_MAP_TAG", tag.to_string())
            .env("MCL_MAP_AT", format!("{at:x}"))
            .env("MACLATOR_CACHE", self.store())
            .env("MACLATOR_STATS", "1");
        if big {
            c.env("MCL_MAP_BIG", "1");
        }
        for (k, v) in env {
            c.env(k, v);
        }
        c.stdout(std::process::Stdio::null()).stderr(std::process::Stdio::piped());
        c
    }

    /// Build image `tag` at `at` (in the child, synchronously); its translation must then exist.
    fn build(&self, tag: u8, at: u64, big: bool) {
        let out = self.cmd("build", tag, at, big, &[("MACLATOR_AOT_SYNC", "1")]).output().unwrap();
        assert!(out.status.success(), "a build failed: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
        assert!(self.aot(tag, at).is_file(), "the build left no translation: {}", String::from_utf8_lossy(&out.stderr));
    }

    fn report_path(&self) -> std::path::PathBuf {
        self.loads.set(self.loads.get() + 1);
        self.dir.join(format!("report-{}.txt", self.loads.get()))
    }

    /// One load, to its end; it must succeed. Its report (and its stderr, as `stderr`).
    fn load(&self, tag: u8, at: u64, big: bool, env: &[(&str, &str)]) -> Report {
        self.run_role("load", tag, at, big, env)
    }

    /// One run of the child in `role`, to its end; it must succeed. Its report (and its stderr, as `stderr`).
    fn run_role(&self, role: &str, tag: u8, at: u64, big: bool, env: &[(&str, &str)]) -> Report {
        let rp = self.report_path();
        let out = self.cmd(role, tag, at, big, env).env("MCL_MAP_REPORT", &rp).env("MACLATOR_NO_AOT_BUILD", "1").output().unwrap();
        assert!(out.status.success(), "a {role} failed: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
        let mut r = parse(&std::fs::read_to_string(&rp).unwrap_or_else(|e| panic!("no report ({e}): {}", String::from_utf8_lossy(&out.stderr))));
        r.insert("stderr".into(), String::from_utf8_lossy(&out.stderr).replace('\n', " | "));
        r
    }

    /// A load that stays mapped until `release` is called: the child, its report (once written) and the hold file.
    fn load_held(&self, tag: u8, at: u64, big: bool, env: &[(&str, &str)], rerun: bool) -> (std::process::Child, Report, std::path::PathBuf, std::path::PathBuf) {
        let rp = self.report_path();
        let hold = rp.with_extension("hold");
        let mut c = self.cmd("load", tag, at, big, env);
        c.env("MCL_MAP_REPORT", &rp).env("MACLATOR_NO_AOT_BUILD", "1").env("MCL_MAP_HOLD", &hold);
        if rerun {
            c.env("MCL_MAP_RERUN", "1");
        }
        let child = c.spawn().unwrap();
        let end = Instant::now() + Duration::from_secs(60);
        while !rp.exists() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(20));
        }
        let r = parse(&std::fs::read_to_string(&rp).unwrap_or_else(|e| panic!("a held load wrote no report in 60 s: {e}")));
        (child, r, hold, rp)
    }
}

/// Let a held load go on, and wait for its end: it must succeed.
fn release(child: std::process::Child, hold: &std::path::Path) {
    std::fs::write(hold, b"").unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "a held load failed: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
}

impl Drop for MapRun {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

macro_rules! child_or {
    () => {
        match std::env::var("MCL_MAP_ROLE").as_deref() {
            Ok("build") => {
                build_in_child();
                return;
            }
            Ok("load") => {
                load_in_child();
                return;
            }
            Ok("race") => {
                race_in_child();
                return;
            }
            Ok("replace") => {
                replace_in_child();
                return;
            }
            Ok("ibtc") => {
                ibtc_in_child(false);
                return;
            }
            Ok("ibtc-jit") => {
                ibtc_in_child(true);
                return;
            }
            Ok("isb") => {
                isb_in_child();
                return;
            }
            Ok("badtail") => {
                badtail_in_child();
                return;
            }
            Ok("isb-hooked") => {
                isb_hooked_in_child();
                return;
            }
            Ok("spawn-no-lock") => {
                spawn_no_lock_in_child();
                return;
            }
            Ok("mach-map-unaligned") => {
                mach_map_unaligned_in_child();
                return;
            }
            Ok("spawn-fifo") => {
                spawn_fifo_in_child();
                return;
            }
            _ => {}
        }
    };
}

const MAP_ON: (&str, &str) = ("MACLATOR_AOT_MAP", "1");

/// A mapping test's run clears every setting a test's child can read before it sets its own (as an exit does: once_tests'
/// every_test_setting_an_exit_can_read_is_set_or_cleared_by_its_command), so a setting left in the environment the tests
/// were started in (a disk-pressure test's MCL_TEST_NO_ROOM_IF, say) does not change what it does.
#[test]
fn every_test_setting_a_mapping_run_can_read_is_set_or_cleared_by_its_command() {
    let run = MapRun::new("aot::map_tests::every_test_setting_a_mapping_run_can_read_is_set_or_cleared_by_its_command", "envscan");
    let cmd = run.cmd("load", 1, SMALL_AT, false, &[]);
    let given: std::collections::BTreeSet<String> = cmd.get_envs().map(|(k, _)| k.to_string_lossy().into_owned()).collect();
    assert!(given.contains("MCL_TEST_NO_ROOM_IF"), "control: the setting this test was written for");
    let missing: Vec<&&str> = super::once_tests::TEST_SETTINGS.iter().filter(|k| !given.contains(**k)).collect();
    assert!(missing.is_empty(), "settings a mapping run neither sets nor clears: {missing:?}");
    let cleared: Vec<String> = cmd.get_envs().filter(|(_, v)| v.is_none()).map(|(k, _)| k.to_string_lossy().into_owned()).collect();
    assert!(cleared.contains(&"MCL_TEST_NO_ROOM_IF".to_string()), "it clears MCL_TEST_NO_ROOM_IF: {cleared:?}");
}


/// With mapping on, the translation's code is the file's: the block is in a region backed by the translation file, private
/// and with no page of its own, holds the file's bytes, and runs (x0 = 42, left to x30). The control: with mapping off (the
/// default) the same load copies, and the block runs from the code cache.
#[test]
fn a_translation_is_mapped_from_its_file_and_runs() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_translation_is_mapped_from_its_file_and_runs", "runs");
    run.build(1, SMALL_AT, false);
    let aot = real(&run.aot(1, SMALL_AT));
    let copy = run.load(1, SMALL_AT, false, &[]);
    assert!(num(&copy, "registered") >= 1, "control: the translation loads: {copy:?}");
    assert_eq!((num(&copy, "x0"), get(&copy, "pc")), (42, "0x55550000"), "control: the copied block runs: {copy:?}");
    assert_ne!(get(&copy, "region_file"), aot, "control: a copy is not in the file's region: {copy:?}");
    assert_eq!(num(&copy, "attempts"), 0, "control: with mapping off nothing is mapped: {copy:?}");
    let map = run.load(1, SMALL_AT, false, &[MAP_ON]);
    assert!(num(&map, "registered") >= 1, "the translation loads: {map:?}");
    assert_eq!(num(&map, "registered"), num(&map, "blocks"), "every block of the file is registered: {map:?}");
    assert_eq!(get(&map, "region_file"), aot, "the block is in a region backed by the translation file: {map:?}");
    assert_eq!(num(&map, "private_resident"), 0, "a mapped translation has no page of the process's own: {map:?}");
    assert_eq!(num(&map, "private_resident_after"), 0, "nor after its block has run: {map:?}");
    assert_eq!(num(&map, "bytes_equal"), 1, "the block's code is the file's: {map:?}");
    assert_eq!((num(&map, "x0"), get(&map, "pc")), (42, "0x55550000"), "the mapped block runs: {map:?}");
    assert_eq!(num(&map, "attempts"), 1, "one mapping, for the one image: {map:?}");
}

/// The point of mapping: a large translation copied is the process's own memory, its whole length; mapped, it costs almost
/// none of it, though every page of its code is read.
#[test]
fn mapping_reduces_translation_footprint() {
    child_or!();
    let run = MapRun::new("aot::map_tests::mapping_reduces_translation_footprint", "footprint");
    let t0 = Instant::now();
    run.build(2, BIG_AT, true);
    let built = t0.elapsed();
    let copy = run.load(2, BIG_AT, true, &[]);
    let map = run.load(2, BIG_AT, true, &[MAP_ON]);
    let code_len = num(&map, "code_len");
    // Loading registers every block in the dispatcher's table, in either mode (the heap); the code is what differs. The
    // cost is taken after every page was read and a block has run.
    let cost = |r: &Report| num(r, "fp3").saturating_sub(num(r, "fp0"));
    let load = |r: &Report| num(r, "fp1").saturating_sub(num(r, "fp0"));
    let read = |r: &Report| num(r, "fp2").saturating_sub(num(r, "fp1"));
    let ran = |r: &Report| num(r, "fp3").saturating_sub(num(r, "fp2"));
    println!(
        "map-footprint| blocks {} code_len {code_len} B (built in {:.1} s); copied: load {} B, reading every page {} B, running a block {} B, total {} B; mapped: load {} B, reading {} B, running {} B, total {} B; copied - mapped {} B",
        num(&map, "blocks"),
        built.as_secs_f64(),
        load(&copy),
        read(&copy),
        ran(&copy),
        cost(&copy),
        load(&map),
        read(&map),
        ran(&map),
        cost(&map),
        cost(&copy) as i64 - cost(&map) as i64
    );
    assert!(code_len >= 2 << 20, "control: the translation is large ({code_len} B)");
    assert!(cost(&copy) >= code_len * 3 / 4, "control: a copied translation is charged ({} B for {code_len} B): {copy:?}", cost(&copy));
    assert_eq!(get(&map, "region_file"), real(&run.aot(2, BIG_AT)), "mapped: {map:?}");
    assert!(cost(&copy).saturating_sub(cost(&map)) >= code_len * 3 / 4, "mapping saved only {} B of footprint for {code_len} B of code: {copy:?} {map:?}", cost(&copy).saturating_sub(cost(&map)));
    assert!(read(&map) < code_len / 8, "reading every page of the mapped code cost {} B of footprint for {code_len} B: {map:?}", read(&map));
    // Running a block charges the thread's first entry too (its CPU state), in either mode: what running mapped code may
    // add is the difference from the copy's run, and no page of the mapped region may become the process's own.
    assert!(ran(&map).saturating_sub(ran(&copy)) < code_len / 8, "running a mapped block cost {} B more than a copied one: {copy:?} {map:?}", ran(&map).saturating_sub(ran(&copy)));
    assert_eq!(num(&map, "private_resident_after"), 0, "no page of the mapped translation is the process's own after the run: {map:?}");
    assert_eq!((num(&map, "x0"), num(&copy, "x0")), (42, 42), "both run");
}

/// Two processes that map one translation map one object: the second sees the first's mapping in the object's reference
/// count, and has no page of its own. The control: two copies, alive together, are two objects.
#[test]
fn two_processes_share_a_mapped_translation() {
    child_or!();
    let run = MapRun::new("aot::map_tests::two_processes_share_a_mapped_translation", "share");
    run.build(3, BIG_AT, true);
    let (ca, a, hold_a, _) = run.load_held(3, BIG_AT, true, &[], false);
    let (cb, b, hold_b, _) = run.load_held(3, BIG_AT, true, &[], false);
    release(ca, &hold_a);
    release(cb, &hold_b);
    assert_ne!(get(&a, "obj_id"), get(&b, "obj_id"), "control: two copies alive together are two objects: {a:?} {b:?}");
    let (cm, m, hold_m, _) = run.load_held(3, BIG_AT, true, &[MAP_ON], false);
    let n = run.load(3, BIG_AT, true, &[MAP_ON]);
    release(cm, &hold_m);
    let aot = real(&run.aot(3, BIG_AT));
    assert_eq!((get(&m, "region_file"), get(&n, "region_file")), (aot.as_str(), aot.as_str()), "both mapped: {m:?} {n:?}");
    assert_eq!(get(&m, "obj_id"), get(&n, "obj_id"), "two processes mapping one translation map one object: {m:?} {n:?}");
    assert!(num(&n, "ref_count") > num(&m, "ref_count"), "the second mapping is counted on the first's object: {m:?} {n:?}");
    assert_eq!(num(&n, "private_resident"), 0, "the second has no page of its own: {n:?}");
    assert!(num(&n, "shared_resident") >= 1, "its pages are shared: {n:?}");
}

/// A mapping the kernel refuses (here its sandbox, asked by no check first) leaves the translation copied, and running; a
/// refusal by policy is not tried again: a second image in the same process is copied without a mapping. The control:
/// with mapping off nothing is tried.
#[test]
fn a_refused_mapping_falls_back_to_a_copy() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_refused_mapping_falls_back_to_a_copy", "refused");
    run.build(4, SMALL_AT, false);
    run.build(5, SMALL_AT_2, false);
    let store = std::fs::canonicalize(run.store()).unwrap();
    let deny = format!("(version 1)(allow default)(deny file-map-executable (subpath \"{}\"))", store.display());
    let aot = real(&run.aot(4, SMALL_AT));
    let off = run.load(4, SMALL_AT, false, &[("MCL_MAP_SANDBOX", &deny), ("MCL_MAP_TAG2", "5")]);
    assert_eq!((num(&off, "attempts"), num(&off, "x0"), num(&off, "x0_2")), (0, 42, 42), "control: mapping off: {off:?}");
    let r = run.load(4, SMALL_AT, false, &[MAP_ON, ("MCL_MAP_SANDBOX", &deny), ("MCL_TEST_NO_MAP_PRECHECK", "1"), ("MCL_MAP_TAG2", "5")]);
    assert_eq!(num(&r, "attempts"), 1, "the first image's mapping was tried and refused; the second's was not tried: {r:?}");
    assert!(num(&r, "registered") >= 1 && num(&r, "registered2") >= 1, "both translations are loaded: {r:?}");
    assert_ne!(get(&r, "region_file"), aot, "the refused translation is copied: {r:?}");
    assert_eq!((num(&r, "x0"), num(&r, "x0_2")), (42, 42), "both copied blocks run: {r:?}");
}

/// A mapping that fails for a reason other than policy (EINVAL or ENOMEM, made by a test hook) is copied, and the next
/// image's mapping is still tried; one refused by policy (EPERM or EACCES, the same hook) is copied and stops later
/// mappings.
#[test]
fn only_a_refusal_by_policy_stops_later_mappings() {
    child_or!();
    let run = MapRun::new("aot::map_tests::only_a_refusal_by_policy_stops_later_mappings", "transient");
    run.build(13, SMALL_AT, false);
    run.build(14, SMALL_AT_2, false);
    let later = "copied: an earlier mapping was refused";
    for (errno, attempts, why) in [
        ("22", 2, "copied: the mapping was refused (errno 22)"),
        ("12", 2, "copied: the mapping was refused (errno 12)"),
        ("13", 1, later),
        ("1", 1, later),
    ] {
        let r = run.load(13, SMALL_AT, false, &[MAP_ON, ("MCL_MAP_TAG2", "14"), ("MCL_TEST_MMAP_ERRNO", errno)]);
        assert_eq!(num(&r, "attempts"), attempts, "errno {errno}: mappings tried: {r:?}");
        assert_eq!((num(&r, "x0"), num(&r, "x0_2")), (42, 42), "errno {errno}: both copied blocks run: {r:?}");
        assert!(get(&r, "stderr").contains(why), "errno {errno}: {r:?}");
    }
}

/// A sandbox that does not allow mapping the file executable is asked first, so nothing is mapped (and the sandbox logs no
/// refusal). The store is reached through a symbolic link and the profile names its real path, so the sandbox must
/// resolve the path it is asked with. The control: a sandbox that allows it maps.
#[test]
fn a_sandbox_that_forbids_mapping_is_asked_before_mapping() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_sandbox_that_forbids_mapping_is_asked_before_mapping", "precheck");
    run.build(6, SMALL_AT, false);
    let store = std::fs::canonicalize(run.store()).unwrap();
    let link = run.dir.join("via-link");
    std::os::unix::fs::symlink(&run.dir, &link).unwrap();
    let via = link.join("cache");
    let via = via.to_str().unwrap();
    let aot = real(&run.aot(6, SMALL_AT));
    let allow = run.load(6, SMALL_AT, false, &[MAP_ON, ("MACLATOR_CACHE", via), ("MCL_MAP_SANDBOX", "(version 1)(allow default)")]);
    assert_eq!(get(&allow, "region_file"), aot, "control: sandboxed, with mapping allowed, it maps: {allow:?}");
    let deny = format!("(version 1)(allow default)(deny file-map-executable (subpath \"{}\"))", store.display());
    let r = run.load(6, SMALL_AT, false, &[MAP_ON, ("MACLATOR_CACHE", via), ("MCL_MAP_SANDBOX", &deny)]);
    assert_eq!(num(&r, "attempts"), 0, "a mapping the sandbox forbids is not tried: {r:?}");
    assert!(num(&r, "registered") >= 1, "the translation is copied instead: {r:?}");
    assert!(get(&r, "stderr").contains("copied: the sandbox did not say it may map it executable"), "for that reason: {r:?}");
    assert_eq!(num(&r, "x0"), 42, "and runs: {r:?}");
}

/// A sandbox that does not let the process read the file's attributes is asked first, so they are not read (and the
/// sandbox logs no refusal): the translation is copied, for that reason, and runs. The control: with the pre-asks off the
/// attributes are read, the read is refused (EPERM), and it copies, the reason being that errno.
#[test]
fn a_sandbox_that_forbids_reading_attributes_is_asked_before_reading_them() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_sandbox_that_forbids_reading_attributes_is_asked_before_reading_them", "xattrs");
    run.build(11, SMALL_AT, false);
    let store = std::fs::canonicalize(run.store()).unwrap();
    let deny = format!("(version 1)(allow default)(deny file-read-xattr (subpath \"{}\"))", store.display());
    let raw = run.load(11, SMALL_AT, false, &[MAP_ON, ("MCL_MAP_SANDBOX", &deny), ("MCL_TEST_NO_MAP_PRECHECK", "1")]);
    assert_eq!((num(&raw, "xattr_reads"), num(&raw, "attempts"), num(&raw, "x0")), (1, 0, 42), "control: read, refused, copied, runs: {raw:?}");
    assert!(get(&raw, "stderr").contains("copied: its attributes could not be read (errno 1)"), "control: {raw:?}");
    let r = run.load(11, SMALL_AT, false, &[MAP_ON, ("MCL_MAP_SANDBOX", &deny)]);
    assert_eq!((num(&r, "xattr_reads"), num(&r, "attempts"), num(&r, "x0")), (0, 0, 42), "not read, not mapped, copied, runs: {r:?}");
    assert!(get(&r, "stderr").contains("copied: the sandbox did not say it may read the file's attributes"), "{r:?}");
}

/// A translation that fails a check the store makes of every translation (a cut file, another format, an index entry
/// outside the image, a file others may write) is neither mapped nor loaded. The control: the sound file maps.
#[test]
fn a_translation_that_fails_its_checks_is_not_mapped() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_translation_that_fails_its_checks_is_not_mapped", "checks");
    run.build(7, SMALL_AT, false);
    let p = run.aot(7, SMALL_AT);
    let sound = std::fs::read(&p).unwrap();
    let ok = run.load(7, SMALL_AT, false, &[MAP_ON]);
    assert_eq!(get(&ok, "region_file"), real(&p), "control: the sound file maps: {ok:?}");
    let put = |b: &[u8], mode: u32| {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(&p, b).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(mode)).unwrap();
    };
    let mut version = sound.clone();
    version[8] ^= 1;
    let mut outside = sound.clone();
    outside[32..40].copy_from_slice(&(SMALL_AT + 0x10_0000).to_le_bytes());
    for (what, bytes, mode) in [
        ("a file cut short", sound[..sound.len() - 1].to_vec(), 0o600),
        ("another format", version, 0o600),
        ("an index entry outside the image", outside, 0o600),
        ("a group-writable file", sound.clone(), 0o620),
    ] {
        put(&bytes, mode);
        let r = run.load(7, SMALL_AT, false, &[MAP_ON]);
        assert_eq!((get(&r, "host"), num(&r, "attempts"), num(&r, "registered")), ("none", 0, 0), "{what}: {r:?}");
    }
    put(&sound, 0o600);
    let again = run.load(7, SMALL_AT, false, &[MAP_ON]);
    assert_eq!(get(&again, "region_file"), real(&p), "control: sound again, it maps: {again:?}");
}

/// A translation published again (by rename, as a build publishes) or retired (unlinked) while a process has it mapped
/// leaves that process on the file as it mapped it: its block runs on. The new file's code here is all int3, so a process
/// that ran it would trap.
#[test]
fn a_mapped_translation_runs_on_after_its_file_is_replaced() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_mapped_translation_runs_on_after_its_file_is_replaced", "replaced");
    run.build(8, SMALL_AT, false);
    let p = run.aot(8, SMALL_AT);
    let (child, r, hold, rp) = run.load_held(8, SMALL_AT, false, &[MAP_ON], true);
    assert_eq!(get(&r, "region_file"), real(&p), "mapped: {r:?}");
    let (n, _, code_off, _) = file_layout(&p);
    assert!(n >= 1, "control: the file has blocks");
    let mut traps = std::fs::read(&p).unwrap();
    traps[code_off..].fill(0xcc);
    let tmp = p.with_extension("aot.replace.tmp");
    std::fs::write(&tmp, &traps).unwrap();
    std::fs::rename(&tmp, &p).unwrap();
    release(child, &hold);
    let after = parse(&std::fs::read_to_string(rp.with_extension("after")).unwrap());
    assert_eq!(num(&after, "released"), 1, "the block ran again only after the file was replaced: {after:?}");
    assert_eq!((num(&after, "x0_after"), get(&after, "pc_after")), (42, "0x55550000"), "the block runs on from the file as mapped: {after:?}");
    // Retired: another image's translation, unlinked (as the store retires one) under a process that has it mapped.
    run.build(10, SMALL_AT_2, false);
    let q = run.aot(10, SMALL_AT_2);
    let (child, r, hold, rp) = run.load_held(10, SMALL_AT_2, false, &[MAP_ON], true);
    assert_eq!(get(&r, "region_file"), real(&q), "mapped: {r:?}");
    std::fs::remove_file(&q).unwrap();
    release(child, &hold);
    let after = parse(&std::fs::read_to_string(rp.with_extension("after")).unwrap());
    assert_eq!(num(&after, "released"), 1, "the block ran again only after the file was unlinked: {after:?}");
    assert_eq!(num(&after, "x0_after"), 42, "the block runs on from the unlinked file: {after:?}");
}

/// A translation published again (by rename) between its checks and its mapping: what is mapped is the file that was
/// checked, through the descriptor the checks read, not whatever the path names by then. The new file's code is all int3,
/// so a process that mapped or copied it would trap. The control: the same replacement with mapping off (the copy reads
/// the same descriptor).
#[test]
fn a_translation_is_mapped_from_the_descriptor_its_checks_read() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_translation_is_mapped_from_the_descriptor_its_checks_read", "descriptor");
    run.build(12, SMALL_AT, false);
    let p = run.aot(12, SMALL_AT);
    let sound = std::fs::read(&p).unwrap();
    let (n, _, code_off, _) = file_layout(&p);
    assert!(n >= 1, "control: the file has blocks");
    let mut traps = sound.clone();
    traps[code_off..].fill(0xcc);
    let swap = p.with_extension("aot.swap.tmp");
    for (what, env) in [("copied", vec![]), ("mapped", vec![MAP_ON])] {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(&swap, &traps).unwrap();
        std::fs::set_permissions(&swap, std::fs::Permissions::from_mode(0o600)).unwrap();
        let mut e: Vec<(&str, &str)> = env;
        let s = swap.to_str().unwrap().to_string();
        e.push(("MCL_MAP_SWAP_AFTER_CHECKS", &s));
        let r = run.load(12, SMALL_AT, false, &e);
        assert!(!swap.exists(), "{what}: the replacement was published between the checks and the load: {r:?}");
        assert_eq!((num(&r, "x0"), get(&r, "pc")), (42, "0x55550000"), "{what}: the checked translation runs, not the replacement: {r:?}");
        assert_eq!(num(&r, "attempts"), if what == "mapped" { 1 } else { 0 }, "{what}: {r:?}");
        // How it was loaded, as the load line says: a mapping that failed and fell back to the copy is no answer here.
        assert!(get(&r, "stderr").contains(&format!("ms, {what}")), "{what}: its load line: {r:?}");
        std::fs::write(&p, &sound).unwrap();
    }
}

/// A process whose code-signing flags enforce code signing copies (a translation is unsigned, and an unsigned page run
/// under enforcement is a violation it may be killed for). The control: the flags read for a translated platform program
/// (fstyp, 0x26014801: no enforcement) map.
#[test]
fn a_process_under_code_signing_enforcement_copies() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_process_under_code_signing_enforcement_copies", "signing");
    run.build(9, SMALL_AT, false);
    let aot = real(&run.aot(9, SMALL_AT));
    let ok = run.load(9, SMALL_AT, false, &[MAP_ON, ("MCL_TEST_CS_FLAGS", "26014801")]);
    assert_eq!(get(&ok, "region_file"), aot, "control: no enforcement, it maps: {ok:?}");
    for flags in ["26015801", "26016801"] {
        let r = run.load(9, SMALL_AT, false, &[MAP_ON, ("MCL_TEST_CS_FLAGS", flags)]);
        assert_eq!((num(&r, "attempts"), num(&r, "x0")), (0, 42), "flags {flags}: copied, not mapped, and runs: {r:?}");
        assert_ne!(get(&r, "region_file"), aot, "flags {flags}: {r:?}");
    }
}

/// A guest thread's dup2 onto the number of the descriptor a translation is being loaded through (after its checks, before
/// its code is mapped or copied) waits until the load is done with that descriptor: the code loaded is the checked file's,
/// and the guest's dup2 then takes effect, its file at that number (the load did not close it). The decoy's code is all
/// int3, so a process that mapped or copied it would trap. In both modes.
#[test]
fn a_guest_dup2_onto_a_translations_descriptor_waits_for_the_load() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_guest_dup2_onto_a_translations_descriptor_waits_for_the_load", "dup2");
    run.build(15, SMALL_AT, false);
    let p = run.aot(15, SMALL_AT);
    let (n, _, code_off, _) = file_layout(&p);
    assert!(n >= 1, "control: the file has blocks");
    let mut traps = std::fs::read(&p).unwrap();
    traps[code_off..].fill(0xcc);
    let decoy = run.dir.join("decoy");
    std::fs::write(&decoy, &traps).unwrap();
    let d = decoy.to_str().unwrap().to_string();
    for (what, mut env) in [("copied", vec![]), ("mapped", vec![MAP_ON])] {
        env.push(("MCL_MAP_DUP2_AFTER_CHECKS", d.as_str()));
        let r = run.load(15, SMALL_AT, false, &env);
        assert!(num(&r, "dup2_target") >= 3, "{what}: control: the descriptor the load read was found: {r:?}");
        assert_eq!((num(&r, "x0"), get(&r, "pc")), (42, "0x55550000"), "{what}: the checked translation runs, not the decoy: {r:?}");
        assert_eq!(num(&r, "dup2_came_to_lock"), 1, "{what}: control: the guest's dup2 came to the lock before the load went on: {r:?}");
        assert_eq!(num(&r, "dup2_answered_before_load"), 0, "{what}: the guest's dup2 waited for the load: {r:?}");
        assert_eq!(get(&r, "dup2_answer"), get(&r, "dup2_target"), "{what}: and then succeeded, onto that number: {r:?}");
        assert_eq!(num(&r, "fd_after_is_decoy"), 1, "{what}: the guest's file is at that number afterwards: {r:?}");
        assert!(get(&r, "stderr").contains(&format!("ms, {what}")), "{what}: its load line: {r:?}");
    }
}

/// One load with a guest descriptor call stopped between its check and its host call (MCL_MAP_SLOW_CALL, in load_in_child),
/// image `tag`; its report, with the controls every such test reads: the call stopped there, and the barrier did not run
/// out.
fn load_with_call_stopped(test: &'static str, name: &str, tag: u8, call: &str) -> Report {
    let run = MapRun::new(test, name);
    run.build(tag, SMALL_AT, false);
    let r = run.load(tag, SMALL_AT, false, &[("MCL_MAP_SLOW_CALL", call)]);
    assert_eq!(num(&r, "slow_stopped"), 1, "{call}: control: the call stopped between its check and its host call: {r:?}");
    assert_eq!(num(&r, "barrier_timed_out"), 0, "{call}: control: the call was let go by the test: {r:?}");
    assert_eq!(num(&r, "registered"), num(&r, "blocks"), "{call}: the translation loaded: {r:?}");
    r
}

/// A guest close of a descriptor of its own that is slow (stopped between its check and its host call, as a close that
/// blocks on a terminal's unread output would be) does not hold up a load: a close of a number that is open does not keep
/// the engine's descriptor lock across its host call, and a load made while it is stopped loads.
#[test]
fn a_slow_guest_close_does_not_hold_up_a_load() {
    child_or!();
    let r = load_with_call_stopped("aot::map_tests::a_slow_guest_close_does_not_hold_up_a_load", "slowclose", 20, "close");
    assert_eq!(num(&r, "slow_holds"), 0, "the close let the engine's descriptor lock go: {r:?}");
    assert_eq!(num(&r, "slow_loaded_while_stopped"), 1, "the load was made while the close was stopped: {r:?}");
    assert_eq!((get(&r, "slow_answer"), num(&r, "fd_is_null")), ("0", 0), "then the close succeeded: {r:?}");
}

/// A guest dup2 onto a number that is free, stopped in the same way, keeps the engine's descriptor lock across its host
/// call: a load waits for it (its open would otherwise take that number and lose its file to the dup2), then loads, and the
/// dup2's file is at that number.
#[test]
fn a_slow_guest_dup2_onto_a_free_number_holds_up_a_load() {
    child_or!();
    let r = load_with_call_stopped("aot::map_tests::a_slow_guest_dup2_onto_a_free_number_holds_up_a_load", "slowdup2", 21, "dup2");
    assert_eq!(num(&r, "slow_holds"), 1, "the dup2 kept the engine's descriptor lock: {r:?}");
    assert_eq!((get(&r, "slow_answer"), num(&r, "null_at_free")), (get(&r, "free"), 1), "the dup2 took effect: {r:?}");
    assert_eq!((num(&r, "x0"), get(&r, "pc")), (42, "0x55550000"), "and the translation runs: {r:?}");
}

/// A guest dup2 from a number that is free onto one of its own descriptors (a redirection from an optional descriptor the
/// program did not inherit) keeps the engine's descriptor lock across its host call: a store file the engine opened in
/// between could take that number and be put in place of the guest's descriptor, where natively the dup2 fails with EBADF
/// and leaves it alone.
#[test]
fn a_guest_dup2_from_a_free_number_holds_up_a_load() {
    child_or!();
    let r = load_with_call_stopped("aot::map_tests::a_guest_dup2_from_a_free_number_holds_up_a_load", "dup2src", 24, "dup2-from-free");
    assert_eq!(num(&r, "slow_holds"), 1, "the dup2 kept the engine's descriptor lock: {r:?}");
    assert_eq!(get(&r, "slow_answer"), (-libc::EBADF).to_string(), "the dup2 failed with EBADF, as natively: {r:?}");
    assert_eq!(num(&r, "fd_is_null"), 1, "and the guest's descriptor is still its own: {r:?}");
}

/// A guest dup, or fcntl F_DUPFD or F_DUPFD_CLOEXEC, of a number that is free keeps the engine's descriptor lock across its
/// host call: a store file the engine opened in between could take that number and be handed to the guest, where natively
/// the call fails with EBADF. F_DUPFD too when the command's register has bits set above its 32 (the kernel reads an int).
#[test]
fn a_guest_dup_of_a_free_number_holds_up_a_load() {
    child_or!();
    for (call, tag) in [("dup", 25), ("dupfd", 26), ("dupfd-cloexec", 28), ("dupfd-highbits", 29)] {
        let r = load_with_call_stopped("aot::map_tests::a_guest_dup_of_a_free_number_holds_up_a_load", call, tag, call);
        assert_eq!(num(&r, "slow_holds"), 1, "{call}: the call kept the engine's descriptor lock: {r:?}");
        assert_eq!(get(&r, "slow_answer"), (-libc::EBADF).to_string(), "{call}: it failed with EBADF, as natively: {r:?}");
    }
}

/// A translation copied into the code cache right after code that has run there (so its first page holds that code) loads
/// and runs. Under Rosetta 2, read(2) into a page of the code cache whose code has run fails with EFAULT, where a store
/// from user space succeeds; a copy made by read(2) loaded nothing then. The control: the same load with nothing run first.
/// This can fail only where such a read fails (Rosetta 2); on x86 hardware it passes with or without what it tests.
#[test]
fn a_translation_copied_after_code_ran_in_the_code_cache_loads() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_translation_copied_after_code_ran_in_the_code_cache_loads", "ranfirst");
    run.build(16, SMALL_AT, false);
    let plain = run.load(16, SMALL_AT, false, &[]);
    assert_eq!(num(&plain, "registered"), num(&plain, "blocks"), "control: the copy loads: {plain:?}");
    assert_eq!(num(&plain, "x0"), 42, "control: and runs: {plain:?}");
    let r = run.load(16, SMALL_AT, false, &[("MCL_MAP_RUN_IN_CACHE_FIRST", "1")]);
    assert!(num(&r, "blocks") >= 1, "control: the file has blocks: {r:?}");
    assert_eq!(num(&r, "registered"), num(&r, "blocks"), "every block of the copy is registered: {r:?}");
    assert_eq!((num(&r, "x0"), get(&r, "pc")), (42, "0x55550000"), "the copied block runs: {r:?}");
    assert!(get(&r, "stderr").contains("ms, copied"), "its load line: {r:?}");
}

/// A translation copied into the code cache while another thread is translating a block (between reading where in the
/// cache that block's code will go and taking the space) leaves both in the cache, each where it was put: the translated
/// block and the copied one both run.
#[test]
fn a_translation_copied_while_a_block_is_translated_leaves_both_runnable() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_translation_copied_while_a_block_is_translated_leaves_both_runnable", "race");
    run.build(17, SMALL_AT, false);
    let r = run.run_role("race", 17, SMALL_AT, false, &[]);
    assert_eq!(num(&r, "hook_ran"), 1, "control: the copy was made while the block was being translated: {r:?}");
    assert_eq!((num(&r, "x0_aot"), get(&r, "pc_aot")), (42, "0x55550000"), "the copied block runs: {r:?}");
    assert_eq!((num(&r, "x0_jit"), get(&r, "pc_jit")), (37, "0x55550000"), "the translated block runs: {r:?}");
}

/// Code mapped by the guest over an image whose translation was loaded (as a library loaded where an unloaded one was) runs
/// as the new code, not as the old translation, and a JIT unit whose exit was chained into the old translation's block goes
/// back to the dispatcher there. In both modes. The controls: the old block ran from the translation first, and the unit's
/// chain ran it.
#[test]
fn code_mapped_over_a_translated_image_runs_as_the_new_code() {
    child_or!();
    let run = MapRun::new("aot::map_tests::code_mapped_over_a_translated_image_runs_as_the_new_code", "replace");
    run.build(18, SMALL_AT, false);
    for (what, env) in [("copied", vec![]), ("mapped", vec![MAP_ON])] {
        let r = run.run_role("replace", 18, SMALL_AT, false, &env);
        assert_eq!(num(&r, "x0_before"), 42, "{what}: control: the translation ran before: {r:?}");
        assert!(get(&r, "stderr").contains(&format!("ms, {what}")), "{what}: control: its load line: {r:?}");
        assert_eq!(num(&r, "same_host"), 0, "{what}: the old translation is not the block's any more: {r:?}");
        assert_eq!((num(&r, "x0_after"), get(&r, "pc_after")), (7, "0x55550000"), "{what}: the new code runs: {r:?}");
        assert_eq!(num(&r, "chained_to_old"), 1, "{what}: control: the unit's slot was chained into the old block: {r:?}");
        assert_eq!((num(&r, "x0_chain_before"), get(&r, "pc_chain_before")), (42, "0x55550000"), "{what}: control: the chain ran the old block: {r:?}");
        assert_eq!((num(&r, "x0_chain_after"), get(&r, "pc_chain_after")), (0, "0x7e1000000000"), "{what}: the unit's exit now goes to the dispatcher at the replaced code: {r:?}");
    }
}

/// Code made executable over an image whose translation was loaded by the guest's Mach calls (mach_vm_protect over code
/// mapped from a file readable only, or mach_vm_map of memory written with code) runs as the new code, as code mapped by
/// mmap does (code_mapped_over_a_translated_image_runs_as_the_new_code), and the chained JIT unit goes back to the
/// dispatcher there. In both modes. The controls are that test's.
#[test]
fn code_made_executable_over_a_translated_image_by_mach_calls_runs_as_the_new_code() {
    child_or!();
    let run = MapRun::new("aot::map_tests::code_made_executable_over_a_translated_image_by_mach_calls_runs_as_the_new_code", "machreplace");
    run.build(27, SMALL_AT, false);
    for how in ["mach-protect", "mach-map"] {
        for (what, mut env) in [("copied", vec![]), ("mapped", vec![MAP_ON])] {
            env.push(("MCL_MAP_REPLACE_HOW", how));
            let r = run.run_role("replace", 27, SMALL_AT, false, &env);
            assert_eq!(num(&r, "x0_before"), 42, "{how} {what}: control: the translation ran before: {r:?}");
            assert!(get(&r, "stderr").contains(&format!("ms, {what}")), "{how} {what}: control: its load line: {r:?}");
            assert_eq!(num(&r, "same_host"), 0, "{how} {what}: the old translation is not the block's any more: {r:?}");
            assert_eq!((num(&r, "x0_after"), get(&r, "pc_after")), (7, "0x55550000"), "{how} {what}: the new code runs: {r:?}");
            assert_eq!(num(&r, "chained_to_old"), 1, "{how} {what}: control: the unit's slot was chained into the old block: {r:?}");
            assert_eq!((num(&r, "x0_chain_after"), get(&r, "pc_chain_after")), (0, "0x7e1000000000"), "{how} {what}: the unit goes to the dispatcher: {r:?}");
        }
    }
}

/// A thread that keeps calling a translated block through its indirect-branch table runs the new code at its first call
/// after another thread has put other code there and then told it so through memory: the entry its table kept for the
/// dropped block is not used again. Before, such a thread ran the dropped block until it next came back to the dispatcher
/// (up to 65,536 instructions later). The block: an image's, with other code mapped over the image (the guest's mmap of a
/// file), in both modes, twice each; and the JIT's own, with a new instruction written over it and the instruction cache
/// invalidated (the guest's IC IVAU), twice. The controls: the loop turned at least 20,000 times first (translated,
/// chained, its table filled), and the block's translation was dropped before the flag was set.
#[test]
fn a_call_through_the_branch_table_after_another_thread_changed_its_target_runs_the_new_code() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_call_through_the_branch_table_after_another_thread_changed_its_target_runs_the_new_code", "ibtc");
    run.build(31, SMALL_AT, false);
    for (role, what, env) in [("ibtc", "copied", vec![]), ("ibtc", "mapped", vec![MAP_ON]), ("ibtc-jit", "jit", vec![])] {
        for round in 1..=2 {
            let r = run.run_role(role, 31, SMALL_AT, false, &env);
            if role == "ibtc" {
                assert!(get(&r, "stderr").contains(&format!("ms, {what}")), "{what} {round}: control: its load line: {r:?}");
            }
            assert!(num(&r, "turns_before") >= 20_000, "{what} {round}: control: the loop ran long before the change: {r:?}");
            assert_eq!(num(&r, "dropped"), 1, "{what} {round}: control: the block's translation was dropped: {r:?}");
            assert_eq!(num(&r, "ended"), 1, "{what} {round}: the loop saw the new code and ended: {r:?}");
            assert_eq!(num(&r, "calls_after_flag"), 1, "{what} {round}: the first call after the flag ran the new code: {r:?}");
        }
    }
}

/// A thread looping inside one translated block, which reads a flag that another thread set after it wrote a new instruction
/// into that loop and invalidated the instruction cache over it (the guest's IC IVAU), and then executes an ISB, runs the new
/// instruction, not its old translation: the ISB is where Arm requires a thread to see code another thread changed (the Arm
/// ARM's rule for concurrent modification and execution of instructions). Three times. The controls: the loop turned at
/// least 20,000 times in its translation first, and the invalidation dropped it.
#[test]
fn an_isb_after_another_thread_changed_the_code_runs_the_new_instruction() {
    child_or!();
    let run = MapRun::new("aot::map_tests::an_isb_after_another_thread_changed_the_code_runs_the_new_instruction", "isb");
    for round in 1..=3 {
        let r = run.run_role("isb", 32, SMALL_AT, false, &[]);
        assert!(num(&r, "turns_before") >= 20_000, "{round}: control: the loop ran long before the change: {r:?}");
        assert_eq!(num(&r, "translated"), 1, "{round}: control: the loop ran in its translation: {r:?}");
        assert_eq!(num(&r, "dropped"), 1, "{round}: control: the invalidation dropped the loop's translation: {r:?}");
        assert_eq!(num(&r, "ended"), 1, "{round}: the loop ended: {r:?}");
        assert_eq!(num(&r, "x0"), 2, "{round}: after its ISB the loop ran the new instruction (1 is the old one's): {r:?}");
    }
}

/// Code put over an image whose translation was loaded by the guest's Mach calls sent as messages to its task's port (the
/// only route of every remap, of every vm_map, and of a mach_vm_map with a memory object or a protection or inheritance not
/// the default; and of protect when sent so) runs as the new code, as by the traps
/// (code_made_executable_over_a_translated_image_by_mach_calls_runs_as_the_new_code), and the chained JIT unit goes back to
/// the dispatcher there: mach_vm_remap (4813) of the code mapped elsewhere, mach_vm_remap_new (4821) the same, mach_vm_map
/// (4811) of a memory entry for it, executable, and mach_vm_protect (4802) making it executable where it was mapped readable
/// only. Copied mode (the mapped mode's drop is the same). Each request changes two pages (32 KiB): a block translated on
/// its last page loses its translation, and one on the page past its end keeps it, so a range a page short or a page long
/// is seen. Each twice: with the engine's reads of the request allowed, so the range is read from it and the JIT unit
/// outside it is kept; and refused (as under a policy), so every translation is dropped, that unit's and the block's past
/// the range too. The controls: the kernel's reply said it did it (RetCode 0), both blocks had their translations, and
/// that test's. The allowed arm needs a host whose policy lets the engine read its own memory (mach_vm_read_overwrite):
/// where that is refused, its control fails.
#[test]
fn code_put_over_a_translated_image_by_mach_messages_runs_as_the_new_code() {
    child_or!();
    let run = MapRun::new("aot::map_tests::code_put_over_a_translated_image_by_mach_messages_runs_as_the_new_code", "msgreplace");
    run.build(33, SMALL_AT, false);
    for (how, refused) in ["msg-remap", "msg-remap-new", "msg-map", "msg-protect"].into_iter().flat_map(|h| [(h, false), (h, true)]) {
        let mut env = vec![("MCL_MAP_REPLACE_HOW", how)];
        if refused {
            env.push(("MCL_MAP_RPC_REFUSED", "1"));
        }
        let how = &format!("{how}{}", if refused { " (reads refused)" } else { "" });
        let r = run.run_role("replace", 33, SMALL_AT, false, &env);
        assert_eq!(num(&r, "pages_translated"), 1, "{how}: control: the blocks on the last page and past it were translated: {r:?}");
        assert_eq!(num(&r, "last_page_dropped"), 1, "{how}: the block on the request's last page lost its translation: {r:?}");
        assert_eq!(num(&r, "past_page_kept"), (!refused) as u64, "{how}: the block past the request's end: {r:?}");
        assert_eq!(num(&r, "unit_kept"), (!refused) as u64, "{how}: the unit outside the range: {r:?}");
        assert_eq!(num(&r, "x0_before"), 42, "{how}: control: the translation ran before: {r:?}");
        assert_eq!((get(&r, "rpc_answer"), get(&r, "rpc_ret")), ("0", "0"), "{how}: control: the kernel did it: {r:?}");
        assert_eq!(num(&r, "same_host"), 0, "{how}: the old translation is not the block's any more: {r:?}");
        assert_eq!((num(&r, "x0_after"), get(&r, "pc_after")), (7, "0x55550000"), "{how}: the new code runs: {r:?}");
        assert_eq!(num(&r, "chained_to_old"), 1, "{how}: control: the unit's slot was chained into the old block: {r:?}");
        assert_eq!((num(&r, "x0_chain_after"), get(&r, "pc_chain_after")), (0, "0x7e1000000000"), "{how}: the unit goes to the dispatcher: {r:?}");
    }
}

/// A guest posix_spawn whose file actions read a number free in the guest's own view (a dup2 from it, a close of it) keeps
/// the engine's descriptor lock across its host call: the kernel applies the actions in the child, from a copy of this
/// table, where a store file the engine opened in between could be at that number and be handed to the child (or closed
/// there, the spawn going on), where natively the spawn fails with EBADF. One whose actions read only numbers that are open
/// (a dup2 from one) holds nothing, so an action that blocks (an open of a FIFO whose writer this process has yet to start)
/// cannot hold up a load or a fork. (One whose actions read no number does not ask for the lock at all:
/// a_guest_posix_spawn_whose_file_actions_read_no_number_does_not_wait_for_the_descriptor_lock.) The controls: the spawn
/// stopped at its check (load_with_call_stopped), and each answered as natively (one that ran: its child reaped, exit 0).
#[test]
fn a_guest_posix_spawn_holds_the_descriptor_lock_only_for_a_free_number_its_file_actions_read() {
    child_or!();
    const T: &str = "aot::map_tests::a_guest_posix_spawn_holds_the_descriptor_lock_only_for_a_free_number_its_file_actions_read";
    for (call, name, tag) in [("spawn-dup2-from-free", "spawnfree", 36), ("spawn-close-free", "spawnclose", 40)] {
        let r = load_with_call_stopped(T, name, tag, call);
        assert_eq!(num(&r, "slow_holds"), 1, "{call}: the spawn kept the engine's descriptor lock: {r:?}");
        assert_eq!(get(&r, "slow_answer"), (-libc::EBADF).to_string(), "{call}: and failed with EBADF, as natively: {r:?}");
    }
    let (call, name, tag) = ("spawn-dup2-from-open", "spawnopenfd", 42);
    let r = load_with_call_stopped(T, name, tag, call);
    assert_eq!(num(&r, "slow_holds"), 0, "{call}: the spawn held nothing: {r:?}");
    assert_eq!(num(&r, "slow_loaded_while_stopped"), 1, "{call}: the load was made while it was stopped: {r:?}");
    assert_eq!(get(&r, "slow_answer"), "0", "{call}: and it ran: {r:?}");
}

/// A guest posix_spawn whose file actions read no number of this process's table (it has none; an open, then a dup2 from
/// the number the open made; or a list the engine may not read, as under a policy) does not ask for the engine's descriptor
/// lock: it runs while the engine holds that lock to write, as a load or a save does while it has a store file open. Before,
/// it took the lock to read, and so waited for each load and save. The control: a spawn whose actions read a free number
/// (a dup2 from it) asks for the lock, waits there while it is held, and then fails with EBADF, as natively.
#[test]
fn a_guest_posix_spawn_whose_file_actions_read_no_number_does_not_wait_for_the_descriptor_lock() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_guest_posix_spawn_whose_file_actions_read_no_number_does_not_wait_for_the_descriptor_lock", "spawnnolock");
    for kind in ["none", "open-then-dup2", "refused-open-then-dup2"] {
        let r = run.run_role("spawn-no-lock", 43, SMALL_AT, false, &[("MCL_MAP_SPAWN_KIND", kind)]);
        assert_eq!(num(&r, "asked"), 0, "{kind}: the spawn did not ask for the descriptor lock: {r:?}");
        assert_eq!(num(&r, "answered_while_held"), 1, "{kind}: it ran while the lock was held to write: {r:?}");
        assert_eq!(get(&r, "answer"), "0", "{kind}: and it ran: {r:?}");
        if kind.starts_with("refused-") {
            assert!(num(&r, "refusals") >= 1, "{kind}: control: the engine's reads of the list were refused: {r:?}");
        }
    }
    let r = run.run_role("spawn-no-lock", 43, SMALL_AT, false, &[("MCL_MAP_SPAWN_KIND", "dup2-from-free")]);
    assert_eq!(num(&r, "asked"), 1, "control: a spawn that reads a free number asked for the lock: {r:?}");
    assert_eq!(num(&r, "answered_while_held"), 0, "control: and waited while it was held: {r:?}");
    assert_eq!(get(&r, "answer"), (-libc::EBADF).to_string(), "control: then failed with EBADF, as natively: {r:?}");
}

/// A guest posix_spawn of a FIFO with no writer answers as natively, within 10 s, and leaves the engine's descriptor lock
/// free: with a dup2 from a free number (natively EBADF: the kernel applies the file actions before it looks at the
/// program), for which the spawn holds that lock to read across its host call; and with no file actions (natively EACCES:
/// the kernel execs only a regular file). Before, the translator opened the FIFO to read its slices and waited there for a
/// writer, so the spawn did not answer, and with the dup2 it held the lock meanwhile, which no load, save or fork of the
/// process could then take. The controls: the spawn with the dup2 asked for the lock and the one without did not, and the
/// native answer is an error.
#[test]
fn a_guest_posix_spawn_of_a_fifo_answers_as_natively_without_holding_the_descriptor_lock() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_guest_posix_spawn_of_a_fifo_answers_as_natively_without_holding_the_descriptor_lock", "spawnfifo");
    for kind in ["dup2-from-free", "none"] {
        let r = run.run_role("spawn-fifo", 44, SMALL_AT, false, &[("MCL_MAP_SPAWN_KIND", kind)]);
        assert_eq!(num(&r, "asked"), (kind != "none") as u64, "{kind}: control: the spawn asked for the lock only for the dup2: {r:?}");
        assert!(get(&r, "native").starts_with('-'), "{kind}: control: natively the spawn fails: {r:?}");
        assert_eq!(num(&r, "answered_in_time"), 1, "{kind}: the spawn answered within 10 s: {r:?}");
        assert_eq!(get(&r, "answer"), get(&r, "native"), "{kind}: as natively: {r:?}");
        assert_eq!(num(&r, "lock_free"), 1, "{kind}: the descriptor lock could then be taken to write: {r:?}");
    }
}

/// A request to this task whose header is readable and whose body is not (a buffer shorter than its send size) is refused
/// by the kernel, MACH_SEND_INVALID_DATA, as natively; reading it to decode a VM change does not fault the process. The
/// control: the header is readable and the whole of it is not.
#[test]
fn a_vm_request_whose_body_is_unreadable_is_refused_not_faulted() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_vm_request_whose_body_is_unreadable_is_refused_not_faulted", "badtail");
    let r = run.run_role("badtail", 34, SMALL_AT, false, &[]);
    assert_eq!(num(&r, "header_readable_body_not"), 1, "control: {r:?}");
    let a = u64::from_str_radix(get(&r, "answer").trim_start_matches("0x"), 16).unwrap();
    assert_eq!(a & 0xffff_c000, 0x1000_0000, "the kernel refused the send (a MACH_SEND_ error), and the process ran on: {r:?}");
    let r = run.run_role("badtail", 34, SMALL_AT, false, &[("MCL_MAP_BADTAIL_REFUSED", "1")]);
    assert_eq!(num(&r, "header_readable_body_not"), 1, "control, the engine's reads refused: {r:?}");
    let a = u64::from_str_radix(get(&r, "answer").trim_start_matches("0x"), 16).unwrap();
    assert_eq!(a & 0xffff_c000, 0x1000_0000, "the engine's reads refused, the same: {r:?}");
}

/// As an_isb_after_another_thread_changed_the_code_runs_the_new_instruction, with the JIT's branch class left to the
/// interpreter (MACLATOR_JIT_DISABLE=branch, whose class the ISB is in): the ISB is still translated as its check, so in
/// the turn that read the flag the loop runs the new instruction after its ISB, where the interpreter, run for the ISB
/// alone, would let the block's old translation run on to its end. A translation file built with that setting is loaded
/// by runs without it. The change is made inside the block every time (the isb-hooked role): with every branch left to the
/// interpreter the loop comes back to its dispatcher at every turn's end, so another thread's change would land between
/// turns most of the time.
#[test]
fn an_isb_still_checks_for_changed_code_when_branches_are_left_to_the_interpreter() {
    child_or!();
    let run = MapRun::new("aot::map_tests::an_isb_still_checks_for_changed_code_when_branches_are_left_to_the_interpreter", "isbnobranch");
    for round in 1..=3 {
        let r = run.run_role("isb-hooked", 39, SMALL_AT, false, &[("MACLATOR_JIT_DISABLE", "branch")]);
        assert!(num(&r, "turns_before") >= 20_000, "{round}: control: the loop ran long before the change: {r:?}");
        assert_eq!(num(&r, "translated"), 1, "{round}: control: the loop ran in its translation: {r:?}");
        assert_eq!(num(&r, "hooked"), 1, "{round}: control: the change was made inside the loop's block: {r:?}");
        assert_eq!(num(&r, "dropped"), 1, "{round}: control: the invalidation dropped the loop's translation: {r:?}");
        assert_eq!(num(&r, "ended"), 1, "{round}: the loop ended: {r:?}");
        assert_eq!(num(&r, "x0"), 2, "{round}: after its ISB the loop ran the new instruction (1 is the old one's): {r:?}");
    }
}

/// An image whose code changed between its registration and its load (an invalidation over its range, from another thread)
/// gets none of its translation's blocks: they are the file's old code. In both modes. The control: the same load without
/// the change registers them.
#[test]
fn a_translation_is_not_loaded_for_an_image_changed_before_its_load() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_translation_is_not_loaded_for_an_image_changed_before_its_load", "changedfirst");
    run.build(35, SMALL_AT, false);
    for (what, mut env) in [("copied", vec![]), ("mapped", vec![MAP_ON])] {
        let c = run.load(35, SMALL_AT, false, &env);
        assert!(num(&c, "registered") >= 1 && get(&c, "host") != "none", "{what}: control: unchanged, it loads: {c:?}");
        env.push(("MCL_MAP_CHANGE_BEFORE_LOAD", "1"));
        let r = run.load(35, SMALL_AT, false, &env);
        assert_eq!((num(&r, "registered"), get(&r, "host")), (0, "none"), "{what}: no block of the old file: {r:?}");
        assert!(!get(&r, "stderr").contains("aot: loaded"), "{what}: no load line: {r:?}");
    }
}

/// A change of the protection or mapping of one byte makes the whole guest page it touches executable (16 KiB, as arm64
/// macOS rounds it): a block translated anywhere in that page loses its translation, not only one in the bytes named. Here
/// a block at the page's offset 0x100 and one at 0x3000, then the byte at the page's offset 0x2000 made executable by the
/// guest's mprotect or mach_vm_protect, or mapped over by its mach_vm_map (so both ends of the range are rounded: one block
/// lies before the byte, one after it). And an mprotect of no bytes, which natively succeeds and changes nothing, keeps
/// both translations. The control: the blocks had their translations before.
#[test]
fn a_change_of_one_byte_of_a_page_drops_the_translations_of_the_whole_page() {
    let task = crate::guestmem::task() as u64;
    for how in ["mprotect", "mach-protect", "mach-map", "mprotect-nothing"] {
        let rw = (libc::PROT_READ | libc::PROT_WRITE) as u64;
        let page = guest_call(197, &[0, 0x4000, rw, (libc::MAP_PRIVATE | libc::MAP_ANON) as u64, (-1i64) as u64, 0]);
        assert!(page > 0 && page & 0x3fff == 0, "{how}: control: the guest's mmap gave a page: {page:#x}");
        let page = page as u64;
        let pc = page + 0x100;
        let byte = page + 0x2000;
        let after = page + 0x3000;
        unsafe {
            (pc as *mut u32).write(0xd280_00e0); // movz x0, #7
            ((pc + 4) as *mut u32).write(0xd65f_03c0); // ret
            (after as *mut u32).write(0xd280_0100); // movz x0, #8
            ((after + 4) as *mut u32).write(0xd65f_03c0); // ret
        }
        let host = crate::jit::translate_for_tests(pc).expect("the block is translated");
        assert_eq!(crate::jit::lookup(pc), Some(host), "{how}: control: the block has its translation");
        let host_after = crate::jit::translate_for_tests(after).expect("the block after the byte is translated");
        assert_eq!(crate::jit::lookup(after), Some(host_after), "{how}: control: the block after the byte has its translation");
        let r = match how {
            "mprotect" => guest_call(74, &[byte, 1, (libc::PROT_READ | libc::PROT_EXEC) as u64]),
            "mprotect-nothing" => guest_call(74, &[page, 0, (libc::PROT_READ | libc::PROT_EXEC) as u64]),
            // mach_vm_protect(task, byte, 1, set_maximum = FALSE, VM_PROT_READ | VM_PROT_EXECUTE)
            "mach-protect" => guest_call((-14i64) as u64, &[task, byte, 1, 0, 5]),
            // mach_vm_map(task, &byte, 1, mask 0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, VM_PROT_ALL)
            _ => {
                let mut at = byte;
                guest_call((-15i64) as u64, &[task, &mut at as *mut u64 as u64, 1, 0, 0x4000, 7])
            }
        };
        assert_eq!(r, 0, "{how}: the guest's call");
        if how == "mprotect-nothing" {
            assert_eq!(crate::jit::lookup(pc), Some(host), "{how}: the block's translation is kept");
            assert_eq!(crate::jit::lookup(after), Some(host_after), "{how}: the block after the byte keeps its translation");
        } else {
            assert_eq!(crate::jit::lookup(pc), None, "{how}: the block's translation was dropped");
            assert_eq!(crate::jit::lookup(after), None, "{how}: the block after the byte lost its translation too");
        }
    }
}

/// The guest's mach_vm_map trap reads the address it mapped at from its out-parameter wherever the guest put it, here 4
/// bytes past an 8-byte boundary (the kernel writes it there as it is): code mapped over a translated block that way drops
/// the block's translation, and the process goes on. In a process built with debug assertions, an aligned read of that
/// pointer stops it (a misaligned pointer dereference), so run this test in such a build too (`cargo test` without
/// `--release` has them). The controls: the block had its translation, and the call mapped at the address it asked
/// for, replacing the page's code.
#[test]
fn a_mach_vm_map_whose_address_is_not_8_byte_aligned_drops_the_code_it_mapped_over() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_mach_vm_map_whose_address_is_not_8_byte_aligned_drops_the_code_it_mapped_over", "mapunaligned");
    let r = run.run_role("mach-map-unaligned", 44, SMALL_AT, false, &[]);
    assert_eq!(num(&r, "translated"), 1, "control: the block had its translation: {r:?}");
    assert_eq!((get(&r, "answer"), get(&r, "mapped_at")), ("0", get(&r, "page")), "control: the call mapped where it asked: {r:?}");
    assert_eq!(num(&r, "erased"), 1, "control: the map replaced the page's code: {r:?}");
    assert_eq!(num(&r, "dropped"), 1, "the block's translation was dropped: {r:?}");
}

/// A translation is published only once its data was flushed to the disk: its temporary file is synced (F_FULLFSYNC, which
/// the test's local volume takes), then renamed into place, so a crash of the system after the rename cannot leave a
/// published file whose code was never written. The test reads the order of the two steps from a hook, not the disk.
#[test]
fn a_translation_is_flushed_to_disk_before_it_is_published() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_translation_is_flushed_to_disk_before_it_is_published", "fsync");
    let log = run.dir.join("publish.log");
    let out = run.cmd("build", 19, SMALL_AT, false, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_MAP_PUBLISH_LOG", log.to_str().unwrap())]).output().unwrap();
    assert!(out.status.success(), "the build failed: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
    assert!(run.aot(19, SMALL_AT).is_file(), "control: the build published its translation");
    let text = std::fs::read_to_string(&log).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    let published: Vec<&str> = lines.iter().filter_map(|l| l.strip_prefix("published ")).collect();
    assert_eq!(published.len(), 1, "control: one translation was published: {lines:?}");
    let tmp = published[0];
    let synced = lines.iter().position(|l| *l == format!("synced F_FULLFSYNC {tmp}"));
    let renamed = lines.iter().position(|l| *l == format!("published {tmp}"));
    assert!(synced.is_some_and(|s| renamed.is_some_and(|p| s < p)), "its temporary file was synced before it was renamed: {lines:?}");
}

/// Where the file system refuses F_FULLFSYNC as one that does not take it does (ENOTSUP; a test hook makes it fail so), the
/// temporary file is synced with fsync instead, still before it is renamed into place.
#[test]
fn a_translation_is_synced_with_fsync_where_f_fullfsync_is_refused() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_translation_is_synced_with_fsync_where_f_fullfsync_is_refused", "fsyncfallback");
    let log = run.dir.join("publish.log");
    let enotsup = libc::ENOTSUP.to_string();
    let env = [("MACLATOR_AOT_SYNC", "1"), ("MCL_MAP_PUBLISH_LOG", log.to_str().unwrap()), ("MCL_TEST_FULLFSYNC_ERRNO", enotsup.as_str())];
    let out = run.cmd("build", 22, SMALL_AT, false, &env).output().unwrap();
    assert!(out.status.success(), "the build failed: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
    assert!(run.aot(22, SMALL_AT).is_file(), "the build published its translation");
    let text = std::fs::read_to_string(&log).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    let published: Vec<&str> = lines.iter().filter_map(|l| l.strip_prefix("published ")).collect();
    assert_eq!(published.len(), 1, "control: one translation was published: {lines:?}");
    let tmp = published[0];
    let synced = lines.iter().position(|l| *l == format!("synced fsync {tmp}"));
    let renamed = lines.iter().position(|l| *l == format!("published {tmp}"));
    assert!(synced.is_some_and(|s| renamed.is_some_and(|p| s < p)), "synced with fsync before it was renamed: {lines:?}");
}

/// Where F_FULLFSYNC fails for any other reason than ENOTSUP (EIO: the data may not have reached the disk; a test hook makes
/// it fail so; an interrupted call, EINTR, is made again and is not a failure), the translation is not published, and its
/// temporary file is removed: a published file must be on the disk, and the store keeps what it had. The control: the
/// build came as far as the sync.
#[test]
fn a_translation_whose_sync_fails_is_not_published() {
    child_or!();
    let run = MapRun::new("aot::map_tests::a_translation_whose_sync_fails_is_not_published", "fsyncfails");
    let log = run.dir.join("publish.log");
    let eio = libc::EIO.to_string();
    let env = [("MACLATOR_AOT_SYNC", "1"), ("MCL_MAP_PUBLISH_LOG", log.to_str().unwrap()), ("MCL_TEST_FULLFSYNC_ERRNO", eio.as_str())];
    let out = run.cmd("build", 23, SMALL_AT, false, &env).output().unwrap();
    assert!(out.status.success(), "the run failed: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
    let text = std::fs::read_to_string(&log).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    assert!(lines.iter().any(|l| l.starts_with(&format!("sync-failed {eio} "))), "control: the build came to its sync, which failed: {lines:?}");
    assert!(!lines.iter().any(|l| l.starts_with("synced ") || l.starts_with("published ")), "nothing was synced another way or published: {lines:?}");
    assert!(!run.aot(23, SMALL_AT).exists(), "no translation was published");
    let left: Vec<String> = std::fs::read_dir(run.store()).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.contains(".tmp")).collect();
    assert!(left.is_empty(), "the temporary file was removed: {left:?}");
    let records: Vec<String> = std::fs::read_dir(run.store()).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".build")).map(|e| std::fs::read_to_string(e.path()).unwrap_or_default()).collect();
    assert!(records.len() == 1 && records[0].starts_with("state=deferred "), "the build was deferred, to be made again later, not failed for good: {records:?}");
}
