//! How often an image is built, seen from outside: each "exit" is this test binary run again for one test, which
//! registers an image of real arm64 code at a fixed address, notes the blocks it ran and saves its profile, as a
//! translated program does at its exit. Every build appends a line to the file named by MCL_TEST_BUILD_LOG
//! (`build_hook`), so a test counts builds and sees when each one ran, in whichever process built it.
//!
//! These tests use only what the store had before builds were counted (register_main, ensure_loaded,
//! note_translated, save_profile, the environment), so the same file runs against the engine as it was, where they
//! fail: there, every exit that saw a new block or could not load a translation built the image again, at once, in
//! a builder of its own.

use super::*;
use std::time::{Duration, Instant};

/// Every setting a test's child can read (an exit here, or a run of the mapping tests, whose hooks run in an exit too):
/// each child's command clears them all, then sets what its test asks, so a child does only that, whatever the
/// environment the tests were started in (`every_test_setting_an_exit_can_read_is_set_or_cleared_by_its_command`).
pub(super) const TEST_SETTINGS: &[&str] = &[
    "MACLATOR_AOT_SYNC", "MACLATOR_NO_AOT_BUILD", "MACLATOR_AOT_DONE_FILE", "MACLATOR_AOT_MAP",
    "MCL_TEST_BUILD_LOG", "MCL_TEST_BUILD_DELAY_MS", "MCL_TEST_BUILD_HOLD_FILE", "MCL_TEST_ENGINE_ID", "MCL_TEST_FREE_BYTES",
    "MCL_TEST_BOOT", "MCL_TEST_NO_ROOM_IF", "MCL_TEST_SAVE_WAIT_MS", "MCL_TEST_CS_FLAGS", "MCL_TEST_VOLUME_FLAGS",
    "MCL_TEST_NO_MAP_PRECHECK", "MCL_TEST_MMAP_ERRNO", "MCL_TEST_FULLFSYNC_ERRNO", "MCL_TEST_QUEUE_WAIT_MS", "MCL_TEST_MAX_AOT_CODE",
    "MCL_TEST_WAIT_MAX_MS", "MCL_ONCE_LOCK_TURNS", "MCL_TEST_VOLUME_THAT_MAY_GO", "MCL_TEST_STARTED_AS", "MCL_ONCE_FROM_VOLUME",
    "MCL_ONCE_ROLE", "MCL_ONCE_TAG", "MCL_ONCE_BLOCK", "MCL_ONCE_SLID", "MCL_ONCE_HOLD", "MCL_ONCE_LIB", "MCL_ONCE_REPLACE",
    "MCL_ONCE_UNMAPPED", "MCL_ONCE_SECOND_PAGE", "MCL_ONCE_NOLOAD", "MCL_ONCE_LIB_AGAIN", "MCL_ONCE_TAG2", "MCL_ONCE_EXEC", "MCL_ONCE_EXEC_REPORT",
    "MCL_ONCE_EXEC_TAG2", "MCL_ONCE_EXEC_FAIL", "MCL_ONCE_SAVE_RACE", "MCL_ONCE_CHILD_STORE", "MCL_ONCE_SAVE_TIMEOUT",
    "MCL_ONCE_DUP2_DURING_SAVE", "MCL_ONCE_CHANGE_CODE", "MCL_ONCE_CHANGE_BEFORE_FORK", "MCL_ONCE_GOES_ON",
    "MCL_ONCE_IGNORES_SIGCHLD", "MCL_ONCE_FSIZE", "MCL_TEST_AOT_READ_ERRNO",
    "MCL_MAP_ROLE", "MCL_MAP_TAG", "MCL_MAP_AT", "MCL_MAP_BIG", "MCL_MAP_TAG2", "MCL_MAP_SANDBOX", "MCL_MAP_HOLD",
    "MCL_MAP_RERUN", "MCL_MAP_REPORT", "MCL_MAP_SWAP_AFTER_CHECKS", "MCL_MAP_DUP2_AFTER_CHECKS", "MCL_MAP_RUN_IN_CACHE_FIRST",
    "MCL_MAP_PUBLISH_LOG", "MCL_MAP_SLOW_CALL", "MCL_MAP_REPLACE_HOW", "MCL_MAP_OPT", "MCL_MAP_OPT_OUT", "MCL_MAP_WHY",
    "MCL_MAP_WHY_OUT", "MCL_MAP_CHANGE_BEFORE_LOAD", "MCL_MAP_BADTAIL_REFUSED", "MCL_MAP_RPC_REFUSED", "MCL_MAP_SPAWN_KIND",
    // The JIT's own settings, so the guest loops of the branch-table and ISB tests run translated as they expect.
    "MACLATOR_JIT_THRESHOLD", "MACLATOR_JIT_VERIFY", "MACLATOR_JIT_DISABLE", "MACLATOR_JIT_REGISTER_BUDGET",
    "MACLATOR_JIT_BUDGET_COLD", "MACLATOR_JIT_FMA", "MACLATOR_JIT_OPERANDS", "MACLATOR_JIT_CSEL_CHAIN",
    "MACLATOR_JIT_PACKED_FLAGS", "MACLATOR_JIT_LOOP_CACHE", "MACLATOR_JIT_FIXED_LHS",
    "MCL_AOT_DONE", "MCL_AOT_PROFILE", "MCL_AOT_SBX", "MCL_AOT_TMP_LEFT", "MCL_AOT_UMASK",
];

/// Called by build(): a line per build start and end in MCL_TEST_BUILD_LOG, and, at the start, a sleep of
/// MCL_TEST_BUILD_DELAY_MS so a test can watch a builder that is building, or kill it there.
pub(super) fn build_hook(img: &Image, what: &str) {
    let Some(log) = std::env::var_os("MCL_TEST_BUILD_LOG") else { return };
    // The settings are read before the line is written: a test may fork once it sees a "start" line, and a fork while
    // this thread reads the environment would leave std's environment lock held in the child, where a set_var would then
    // wait for ever.
    let (delay, release) = if what == "start" {
        (std::env::var("MCL_TEST_BUILD_DELAY_MS").ok().and_then(|v| v.parse::<u64>().ok()), std::env::var_os("MCL_TEST_BUILD_HOLD_FILE"))
    } else {
        (None, None)
    };
    let ns = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let bg = unsafe { libc::getpriority(libc::PRIO_DARWIN_PROCESS, 0) };
    let limit = |r| {
        let mut l: libc::rlimit = unsafe { std::mem::zeroed() };
        unsafe { libc::getrlimit(r, &mut l) };
        l.rlim_cur
    };
    let line = format!(
        "{what} pid={} key={} t={ns} bg={bg} cpu={} core={}\n",
        std::process::id(),
        img.key,
        limit(libc::RLIMIT_CPU),
        limit(libc::RLIMIT_CORE)
    );
    {
        use std::os::unix::fs::OpenOptionsExt;
        if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).mode(0o600).open(&log) {
            let _ = f.write_all(line.as_bytes());
        }
    }
    if what == "start" {
        if let Some(ms) = delay {
            std::thread::sleep(Duration::from_millis(ms));
        }
        // MCL_TEST_BUILD_HOLD_FILE: the first build this process starts waits until that file exists, which only the
        // test makes; any later one goes ahead. A hold the test never ends stops after 600 s: it writes a "hold-timeout"
        // line and ends the process, so the test fails rather than hangs or passes on a wait it did not control.
        static HELD_ONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if let Some(release) = release {
            if !HELD_ONE.swap(true, std::sync::atomic::Ordering::SeqCst) {
                let until = Instant::now() + Duration::from_secs(600);
                while !std::path::Path::new(&release).exists() {
                    if Instant::now() >= until {
                        use std::os::unix::fs::OpenOptionsExt;
                        if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).mode(0o600).open(&log) {
                            let _ = f.write_all(format!("hold-timeout pid={} key={} t={ns}\n", std::process::id(), img.key).as_bytes());
                        }
                        // The exit fails, whether or not the line could be written: the test reads it as a failure
                        // (an _exit, so no crash report is written for it).
                        unsafe { libc::_exit(134) };
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
    }
}

/// The number save_section_hook aimed the guest's dup2 at (-1: not yet), the dup2's answer (the new number, or minus the
/// errno; i64::MIN: none yet), whether it had answered before the save went on, and whether it had answered by the end of
/// the save's section (save_section_end_hook; -1: not reached).
static SAVE_DUP2_TARGET: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(-1);
static SAVE_DUP2_ANSWER: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(i64::MIN);
static SAVE_DUP2_BEFORE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Whether that dup2 had come to the engine's descriptor lock before the save went on (the test's control).
static SAVE_DUP2_CAME: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SAVE_DUP2_AT_END: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(-1);

/// Called by save_profile just before it lets its section go (before its fork): whether save_section_hook's dup2 has
/// answered by then.
pub(super) fn save_section_end_hook() {
    if SAVE_DUP2_TARGET.load(Ordering::SeqCst) >= 0 {
        SAVE_DUP2_AT_END.store((SAVE_DUP2_ANSWER.load(Ordering::SeqCst) != i64::MIN) as i64, Ordering::SeqCst);
    }
}

/// Called by save_profile once it holds the engine's descriptor section, before it opens the store's files: with
/// MCL_ONCE_DUP2_DURING_SAVE set, a guest thread's dup2 (the guest's own system call) of /dev/null onto the number that is
/// free now (the lowest, which the save's next open would take), given 300 ms to answer, from when it has come to the
/// engine's descriptor lock, before the save goes on. Once.
pub(super) fn save_section_hook() {
    use std::os::unix::io::IntoRawFd;
    if std::env::var_os("MCL_ONCE_DUP2_DURING_SAVE").is_none() || SAVE_DUP2_TARGET.load(Ordering::SeqCst) >= 0 {
        return;
    }
    let source = std::fs::File::open("/dev/null").unwrap().into_raw_fd();
    let free = std::fs::File::open("/dev/null").unwrap().into_raw_fd();
    unsafe { libc::close(free) };
    SAVE_DUP2_TARGET.store(free as i64, Ordering::SeqCst);
    let asking = crate::syscalls::TEST_CALLS_ASKING.load(Ordering::SeqCst);
    std::thread::spawn(move || {
        let mut cpu = maclator_core::cpu::Cpu::new();
        cpu.x[16] = 90; // dup2
        cpu.x[0] = source as u64;
        cpu.x[1] = free as u64;
        crate::syscalls::handle_svc(&mut cpu);
        SAVE_DUP2_ANSWER.store(if cpu.cf != 0 { -(cpu.x[0] as i64) } else { cpu.x[0] as i64 }, Ordering::SeqCst);
    });
    let until = Instant::now() + Duration::from_secs(30);
    while crate::syscalls::TEST_CALLS_ASKING.load(Ordering::SeqCst) == asking && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(1));
    }
    SAVE_DUP2_CAME.store(crate::syscalls::TEST_CALLS_ASKING.load(Ordering::SeqCst) != asking, Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(300));
    SAVE_DUP2_BEFORE.store(SAVE_DUP2_ANSWER.load(Ordering::SeqCst) != i64::MIN, Ordering::SeqCst);
}

/// Called by save_profile once it has chosen what to build and let its descriptor section go, just before its fork (or,
/// under MACLATOR_AOT_SYNC, its build in this process), holding nothing: with MCL_ONCE_CHANGE_BEFORE_FORK set, the image at
/// CODE_AT changes its first instruction and the instruction cache is invalidated over it, as another thread of the program
/// patching that code while the save ran would.
pub(super) fn before_fork_hook() {
    if std::env::var_os("MCL_ONCE_CHANGE_BEFORE_FORK").is_none() {
        return;
    }
    unsafe { (CODE_AT as *mut u32).write(0xd280_00e0) }; // movz x0, #7
    crate::jit::invalidate_range(CODE_AT & !63, 64);
}

/// Called in the builder child right after the fork: a "forked" line, so a test can tell an exit that forked nothing.
pub(super) fn fork_hook() {
    let Some(log) = std::env::var_os("MCL_TEST_BUILD_LOG") else { return };
    let ns = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    use std::os::unix::fs::OpenOptionsExt;
    if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).mode(0o600).open(&log) {
        let _ = f.write_all(format!("forked pid={} key=- t={ns}\n", std::process::id()).as_bytes());
    }
}

/// Where the image's code lives in every exit: one address, so every run registers the same image (the key names
/// the base).
const CODE_AT: u64 = 0x7e00_0000_0000;
const CODE_INSNS: usize = 64;

/// Map CODE_INSNS arm64 `ret`s at CODE_AT in this process (a hint, checked: never MAP_FIXED over a mapping we do not
/// know). Each `ret` is a block of its own.
fn map_code(at: u64) -> (u64, u64) {
    let len = 0x4000usize;
    let p = unsafe { libc::mmap(at as *mut _, len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
    assert_eq!(p as u64, at, "the code could not be mapped at its address");
    let words = unsafe { std::slice::from_raw_parts_mut(p as *mut u32, CODE_INSNS) };
    words.fill(0xd65f_03c0);
    (at, at + 4 * CODE_INSNS as u64)
}

/// A second address for the same image: a run whose preferred base is taken slides there.
const CODE_AT_SLID: u64 = 0x7e00_0010_0000;
/// Where a library (a Mach-O header, then code) is mapped and registered as dyld's mmap of its __TEXT would.
const LIB_AT: u64 = 0x7e00_0020_0000;

/// A second address for a library: the same library loaded again after it was unloaded.
const LIB_AT_AGAIN: u64 = 0x7e00_0030_0000;

/// Map a library with UUID [tag; 16] at `at`: a header of one __TEXT segment (vmaddr 0, 16 KiB) and an LC_UUID, and
/// CODE_INSNS `ret`s at +0x1000.
fn map_library(at: u64, tag: u8) -> (u64, u64) {
    let p = unsafe { libc::mmap(at as *mut _, 0x4000, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
    assert_eq!(p as u64, at, "the library could not be mapped at its address");
    let mut h: Vec<u8> = Vec::new();
    let w32 = |h: &mut Vec<u8>, v: u32| h.extend_from_slice(&v.to_le_bytes());
    let w64 = |h: &mut Vec<u8>, v: u64| h.extend_from_slice(&v.to_le_bytes());
    for v in [0xfeed_facf, 0x0100_000c, 0, 6, 2, 72 + 24, 0, 0] {
        w32(&mut h, v);
    }
    w32(&mut h, 0x19);
    w32(&mut h, 72);
    let mut name = [0u8; 16];
    name[..6].copy_from_slice(b"__TEXT");
    h.extend_from_slice(&name);
    for v in [0u64, 0x4000, 0, 0x4000] {
        w64(&mut h, v);
    }
    for v in [5u32, 5, 0, 0] {
        w32(&mut h, v);
    }
    w32(&mut h, 0x1b);
    w32(&mut h, 24);
    h.extend_from_slice(&[tag; 16]);
    let mem = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, 0x4000) };
    mem[..h.len()].copy_from_slice(&h);
    let code = unsafe { std::slice::from_raw_parts_mut((at + 0x1000) as *mut u32, CODE_INSNS) };
    code.fill(0xd65f_03c0);
    (at, at + 0x4000)
}

/// The UUID offset of map_library's header: 32 + 72 + 8.
const LIB_UUID_AT: u64 = 112;

/// The image of one test: its UUID's bytes are `tag`.
fn uuid(tag: u8) -> [u8; 16] {
    [tag; 16]
}

fn path_of(tag: u8) -> String {
    format!("/x/mcl-once-{tag}")
}

/// The store key of image `tag`, as register_main makes it.
fn key_of(tag: u8) -> String {
    image_key("main", &uuid(tag), &path_of(tag), CODE_AT)
}

/// One exit, run in the child: register image MCL_ONCE_TAG (at its slid address with MCL_ONCE_SLID), load what the store
/// has, run block MCL_ONCE_BLOCK, save. With MCL_ONCE_HOLD, it first takes a flock on that file and keeps it open, as a
/// daemon holds its single-instance lock.
fn exit_in_child() {
    // MCL_ONCE_EXEC_FAIL: three execve calls that fail, as the guest makes them (an SVC), with the program running on
    // between them: a new block before the second, none before the third. Writes to the file it names the profile's
    // blocks after the second, and whether the third, with nothing new, wrote a profile, and the exit after it.
    if let Ok(report) = std::env::var("MCL_ONCE_EXEC_FAIL") {
        let tag: u8 = std::env::var("MCL_ONCE_TAG").unwrap().parse().unwrap();
        let (start, end) = map_code(CODE_AT);
        register_main(&path_of(tag), uuid(tag), start, end, vec![start]);
        let profile = cache_dir().join(format!("{}.profile", key_of(tag)));
        let missing = std::ffi::CString::new(cache_dir().join("no-such-program").to_str().unwrap()).unwrap();
        let argv = [missing.as_ptr() as u64, 0u64];
        let envp = [0u64];
        let execve = || {
            let mut cpu = maclator_core::cpu::Cpu::new();
            cpu.x[16] = 59;
            cpu.x[0] = missing.as_ptr() as u64;
            cpu.x[1] = argv.as_ptr() as u64;
            cpu.x[2] = envp.as_ptr() as u64;
            crate::syscalls::handle_svc(&mut cpu);
            assert!(cpu.cf != 0, "the execve failed");
        };
        note_translated(start);
        execve();
        note_translated(start + 4);
        execve();
        let second: Vec<u64> = read_profile(&profile).into_iter().collect();
        std::fs::remove_file(&profile).unwrap();
        execve();
        let third = profile.exists();
        save_profile();
        std::fs::write(report, format!("blocks {second:x?} third-wrote {third} exit-wrote {}", profile.exists())).unwrap();
        return;
    }
    // MCL_ONCE_LOCK_TURNS (a number): this process is a builder like others: it takes the builder lock, blocking until it is
    // free, holds it for a second and lets it go, that many times.
    if let Some(turns) = std::env::var("MCL_ONCE_LOCK_TURNS").ok().and_then(|v| v.parse::<u32>().ok()) {
        use std::os::unix::io::AsRawFd;
        let f = open_store_file(&cache_dir().join("aot-builder.lock"), true).unwrap();
        for _ in 0..turns {
            for (kind, then) in [(libc::F_WRLCK, 1000), (libc::F_UNLCK, 100)] {
                let mut l = whole_file_lock(kind as libc::c_short);
                assert_eq!(unsafe { libc::fcntl(f.as_raw_fd(), libc::F_SETLKW, &mut l) }, 0);
                std::thread::sleep(Duration::from_millis(then));
            }
        }
        return;
    }
    // MCL_ONCE_GOES_ON (a report file): the program forks, as a guest does, and waits for its child; then a new block, and an
    // execve that fails. After each, a wait for any child, not blocking: its answer and errno go to the report. With
    // MCL_ONCE_IGNORES_SIGCHLD the program ignores SIGCHLD and has another child, which lives on past the test (a minute).
    if let Ok(report) = std::env::var("MCL_ONCE_GOES_ON") {
        let tag: u8 = std::env::var("MCL_ONCE_TAG").unwrap().parse().unwrap();
        let (start, end) = map_code(CODE_AT);
        register_main(&path_of(tag), uuid(tag), start, end, vec![start]);
        note_translated(start);
        let any_child = || match unsafe { libc::waitpid(-1, std::ptr::null_mut(), libc::WNOHANG) } {
            -1 => format!("errno {}", std::io::Error::last_os_error().raw_os_error().unwrap()),
            pid => format!("{pid}"),
        };
        let ignores = std::env::var_os("MCL_ONCE_IGNORES_SIGCHLD").is_some();
        let mut other = 0;
        if ignores {
            unsafe { libc::signal(libc::SIGCHLD, libc::SIG_IGN) };
            other = unsafe { libc::fork() };
            assert!(other >= 0, "the other child: {}", std::io::Error::last_os_error());
            if other == 0 {
                unsafe { libc::sleep(60) };
                unsafe { libc::_exit(0) };
            }
        }
        let mut cpu = maclator_core::cpu::Cpu::new();
        cpu.x[16] = 2; // SYS_FORK
        crate::syscalls::handle_svc(&mut cpu);
        if cpu.x[1] == 1 {
            unsafe { libc::_exit(0) };
        }
        assert!(cpu.cf == 0, "the fork");
        if !ignores {
            let mut st = 0;
            assert_eq!(unsafe { libc::waitpid(cpu.x[0] as libc::pid_t, &mut st, 0) }, cpu.x[0] as libc::pid_t, "the program's own child");
        }
        let after_fork = any_child();
        // Another image, so the execve's save has one of its own to ask for (the first is held by its builder).
        exec_failed();
        let (s2, e2) = map_code(CODE_AT_SLID);
        register_main(&path_of(tag + 1), uuid(tag + 1), s2, e2, vec![s2]);
        note_translated(s2);
        let missing = std::ffi::CString::new(cache_dir().join("no-such-program").to_str().unwrap()).unwrap();
        let (argv, envp) = ([missing.as_ptr() as u64, 0u64], [0u64]);
        let mut cpu = maclator_core::cpu::Cpu::new();
        cpu.x[16] = 59;
        (cpu.x[0], cpu.x[1], cpu.x[2]) = (missing.as_ptr() as u64, argv.as_ptr() as u64, envp.as_ptr() as u64);
        crate::syscalls::handle_svc(&mut cpu);
        assert!(cpu.cf != 0, "the execve failed");
        std::fs::write(report, format!("fork {after_fork}, execve {}", any_child())).unwrap();
        if ignores {
            unsafe { libc::kill(other, libc::SIGKILL) };
        }
        return;
    }
    // MCL_ONCE_SAVE_RACE: a save on another thread that builds in this process (MACLATOR_AOT_SYNC), its build held until
    // the file MCL_TEST_BUILD_HOLD_FILE names exists. Meanwhile, on this thread: a guest fork (this process's one save is
    // spent, so the fork's own save returns at once) whose child, after a failed execve, runs a block of its own and saves
    // into the store MCL_ONCE_CHILD_STORE names, and says whether its block reached that store's profile; then a failed
    // execve, a new block, and the guest's exit, whose save meets the other thread's still under way. A thread here lets
    // the held build go once a save has waited for it (or after 120 s) and says whether one did. The exit ends this
    // process: what it saved is read from outside.
    if std::env::var_os("MCL_ONCE_SAVE_RACE").is_some() {
        let tag: u8 = std::env::var("MCL_ONCE_TAG").unwrap().parse().unwrap();
        let (start, end) = map_code(CODE_AT);
        register_main(&path_of(tag), uuid(tag), start, end, vec![start]);
        let log = std::path::PathBuf::from(std::env::var_os("MCL_TEST_BUILD_LOG").unwrap());
        let release = std::path::PathBuf::from(std::env::var_os("MCL_TEST_BUILD_HOLD_FILE").unwrap());
        let child_store = std::path::PathBuf::from(std::env::var_os("MCL_ONCE_CHILD_STORE").unwrap());
        let starts = || std::fs::read_to_string(&log).unwrap_or_default().lines().filter(|l| l.starts_with("start ")).count();
        let missing = std::ffi::CString::new(cache_dir().join("no-such-program").to_str().unwrap()).unwrap();
        let argv = [missing.as_ptr() as u64, 0u64];
        let envp = [0u64];
        let execve = || {
            let mut cpu = maclator_core::cpu::Cpu::new();
            cpu.x[16] = 59;
            cpu.x[0] = missing.as_ptr() as u64;
            cpu.x[1] = argv.as_ptr() as u64;
            cpu.x[2] = envp.as_ptr() as u64;
            crate::syscalls::handle_svc(&mut cpu);
            assert!(cpu.cf != 0, "the execve failed");
        };
        note_translated(start);
        let _saver = std::thread::spawn(save_profile);
        let until = Instant::now() + Duration::from_secs(20);
        while starts() == 0 && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(starts(), 1, "the other thread's save began its build");
        let mut cpu = maclator_core::cpu::Cpu::new();
        cpu.x[16] = 2; // SYS_FORK
        crate::syscalls::handle_svc(&mut cpu);
        if cpu.x[1] == 1 {
            // The fork child has one thread: setting its environment races nothing.
            std::env::set_var("MACLATOR_CACHE", &child_store);
            std::env::set_var("MACLATOR_NO_AOT_BUILD", "1");
            execve();
            note_translated(start + 8);
            save_profile();
            let wrote = read_profile(&child_store.join(format!("{}.profile", key_of(tag)))).contains(&(start + 8));
            let _ = std::fs::write(child_store.join("child-saved"), wrote.to_string());
            unsafe { libc::_exit(0) };
        }
        assert!(cpu.cf == 0, "the fork");
        let mut st = 0;
        unsafe { libc::waitpid(cpu.x[0] as libc::pid_t, &mut st, 0) };
        let waited_file = cache_dir().join("a-save-waited");
        std::thread::spawn(move || {
            let until = Instant::now() + Duration::from_secs(120);
            while TEST_SAVE_WAITS.load(Ordering::SeqCst) == 0 && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(5));
            }
            let _ = std::fs::write(&waited_file, (TEST_SAVE_WAITS.load(Ordering::SeqCst) > 0).to_string());
            // The build is let go only once the waiting save has waited longer than SAVE_WAIT: what the save does is
            // then the wait this test gives it (MCL_TEST_SAVE_WAIT_MS), not the engine's own, which a loaded machine could
            // run out.
            std::thread::sleep(SAVE_WAIT + Duration::from_secs(1));
            let _ = std::fs::write(&release, "");
        });
        // The fork above let this process save again: spent here, so the save that waits is the exit's, not this execve's.
        SAVED.store(true, Ordering::SeqCst);
        execve();
        note_translated(start + 4);
        let mut cpu = maclator_core::cpu::Cpu::new();
        cpu.x[16] = 1; // SYS_EXIT
        cpu.x[0] = 0;
        crate::syscalls::handle_svc(&mut cpu);
        panic!("the guest's exit came back");
    }
    // MCL_ONCE_SAVE_TIMEOUT (a report file): a save on another thread that builds in this process (MACLATOR_AOT_SYNC), its
    // build held until the file MCL_TEST_BUILD_HOLD_FILE names exists. Meanwhile a third thread, after a failed execve (so it
    // may save again), runs a block (left in its own batch: fewer than the 256 that publish one) and asks to save; that save
    // waits MCL_TEST_SAVE_WAIT_MS for the other, gives up, and the thread ends. Then the build is let go, and once its save
    // is over this thread saves. The report: whether the third thread's save gave up while the other was under way, and
    // whether its block reached the profile.
    if let Ok(report) = std::env::var("MCL_ONCE_SAVE_TIMEOUT") {
        let tag: u8 = std::env::var("MCL_ONCE_TAG").unwrap().parse().unwrap();
        let (start, end) = map_code(CODE_AT);
        register_main(&path_of(tag), uuid(tag), start, end, vec![start]);
        let log = std::path::PathBuf::from(std::env::var_os("MCL_TEST_BUILD_LOG").unwrap());
        let release = std::path::PathBuf::from(std::env::var_os("MCL_TEST_BUILD_HOLD_FILE").unwrap());
        let starts = || std::fs::read_to_string(&log).unwrap_or_default().lines().filter(|l| l.starts_with("start ")).count();
        note_translated(start);
        let saver = std::thread::spawn(save_profile);
        let until = Instant::now() + Duration::from_secs(20);
        while starts() == 0 && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(starts(), 1, "the other thread's save began its build");
        let gave_up = std::thread::spawn(move || {
            exec_failed();
            note_translated(start + 8);
            let waits = TEST_SAVE_WAITS.load(Ordering::SeqCst);
            save_profile();
            // It waited, and the other save is still under way: it gave up.
            TEST_SAVE_WAITS.load(Ordering::SeqCst) > waits && SAVE_RUNNING.load(Ordering::SeqCst)
        })
        .join()
        .unwrap();
        std::fs::write(&release, "").unwrap();
        saver.join().unwrap();
        save_profile();
        let has = read_profile(&cache_dir().join(format!("{}.profile", key_of(tag)))).contains(&(start + 8));
        std::fs::write(report, format!("gave-up {gave_up} has-block {has}")).unwrap();
        return;
    }
    if let Ok(tag) = std::env::var("MCL_ONCE_LIB") {
        // A library: registered as dyld's mapping registers it, run, and (MCL_ONCE_REPLACE) another library mapped over
        // its addresses before the exit: its header now names that one.
        let tag: u8 = tag.parse().unwrap();
        let (start, _) = map_library(LIB_AT, tag);
        register_image_at(start);
        note_translated(start + 0x1000);
        if std::env::var_os("MCL_ONCE_REPLACE").is_some() {
            let uuid = unsafe { std::slice::from_raw_parts_mut((LIB_AT + LIB_UUID_AT) as *mut u8, 16) };
            uuid.fill(tag.wrapping_add(1));
        }
        // MCL_ONCE_LIB_AGAIN: the same library loaded again, elsewhere, and run there.
        if std::env::var_os("MCL_ONCE_LIB_AGAIN").is_some() {
            let (again, _) = map_library(LIB_AT_AGAIN, tag);
            register_image_at(again);
            note_translated(again + 0x1000);
        }
        save_profile();
        return;
    }
    if let Some(hold) = std::env::var_os("MCL_ONCE_HOLD") {
        use std::os::unix::io::IntoRawFd;
        let fd = std::fs::OpenOptions::new().read(true).write(true).create(true).open(hold).unwrap().into_raw_fd();
        assert_eq!(unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) }, 0, "the child takes its lock");
    }
    let tag: u8 = std::env::var("MCL_ONCE_TAG").unwrap().parse().unwrap();
    let block: u64 = std::env::var("MCL_ONCE_BLOCK").unwrap().parse().unwrap();
    let at = if std::env::var_os("MCL_ONCE_SLID").is_some() { CODE_AT_SLID } else { CODE_AT };
    // MCL_ONCE_UNMAPPED: the image registered but its code not mapped, so nothing of it can be read at the exit.
    let (start, end) = if std::env::var_os("MCL_ONCE_UNMAPPED").is_some() { (at, at + 4 * CODE_INSNS as u64) } else { map_code(at) };
    // MCL_ONCE_SECOND_PAGE: the image has more code, 16 KiB on: "run", its first block runs too; "hidden", the program has
    // taken away its own access to that page.
    let second = std::env::var("MCL_ONCE_SECOND_PAGE").ok().map(|how| (map_code(start + 0x4000).1, how == "hidden"));
    let end = second.map_or(end, |(end, _)| end);
    register_main(&path_of(tag), uuid(tag), start, end, vec![start]);
    // MCL_ONCE_TAG2: a second image in the same exit, at the slid address, built after the first.
    if let Ok(tag2) = std::env::var("MCL_ONCE_TAG2") {
        let tag2: u8 = tag2.parse().unwrap();
        let (s2, e2) = map_code(CODE_AT_SLID);
        register_main(&path_of(tag2), uuid(tag2), s2, e2, vec![s2]);
        note_translated(s2);
    }
    // MCL_ONCE_FSIZE ("<soft> <hard>", bytes; a hard limit of 0: as it is): the program's limit on the size of a file it writes.
    if let Ok(v) = std::env::var("MCL_ONCE_FSIZE") {
        let (soft, hard) = v.split_once(' ').unwrap();
        let mut l: libc::rlimit = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_FSIZE, &mut l) }, 0);
        l.rlim_cur = soft.parse().unwrap();
        l.rlim_max = if hard == "0" { l.rlim_max } else { hard.parse().unwrap() };
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_FSIZE, &l) }, 0);
    }
    // MCL_ONCE_NOLOAD: an exit before the store was read (an image registered after the last load, say).
    if std::env::var_os("MCL_ONCE_NOLOAD").is_none() {
        ensure_loaded();
    }
    // MCL_ONCE_CHANGE_CODE (a report file): the program changes its first instruction, as a program patching its own code
    // does: a new instruction written there and the instruction cache invalidated over it (the IC IVAU the engine handles in
    // engine::handle_exit). The report: whether that block ran from a translation before the change, and after.
    if let Ok(report) = std::env::var("MCL_ONCE_CHANGE_CODE") {
        let before = crate::jit::lookup(start).is_some();
        unsafe { (start as *mut u32).write(0xd280_00e0) }; // movz x0, #7
        crate::jit::invalidate_range(start & !63, 64);
        std::fs::write(report, format!("before {before} after {}", crate::jit::lookup(start).is_some())).unwrap();
    }
    // MCL_ONCE_FROM_VOLUME (a directory): the program runs from there: its code, and a page of data, are mapped from a file in
    // it, and it is the working directory.
    if let Some(dir) = std::env::var_os("MCL_ONCE_FROM_VOLUME") {
        use std::os::unix::io::AsRawFd;
        let file = std::path::Path::new(&dir).join("program");
        let code = unsafe { std::slice::from_raw_parts(start as *const u8, 0x4000) };
        std::fs::write(&file, [code, &[7u8; 0x4000][..]].concat()).unwrap();
        let f = std::fs::File::open(&file).unwrap();
        for (at, off) in [(start, 0), (LIB_AT, 0x4000)] {
            let p = unsafe { libc::mmap(at as *mut _, 0x4000, libc::PROT_READ, libc::MAP_PRIVATE | libc::MAP_FIXED, f.as_raw_fd(), off) };
            assert_eq!(p as u64, at, "mapped from the volume");
        }
        std::env::set_current_dir(&dir).unwrap();
    }
    note_translated(start + 4 * (block % CODE_INSNS as u64));
    match second {
        Some((_, true)) => assert_eq!(unsafe { libc::mprotect((start + 0x4000) as *mut _, 0x4000, libc::PROT_NONE) }, 0),
        Some((_, false)) => note_translated(start + 0x4000),
        None => {}
    }
    save_profile();
    // MCL_ONCE_DUP2_DURING_SAVE (a report file): what became of the guest's dup2 made during the save (save_section_hook).
    if let Ok(report) = std::env::var("MCL_ONCE_DUP2_DURING_SAVE") {
        let until = Instant::now() + Duration::from_secs(10);
        while SAVE_DUP2_ANSWER.load(Ordering::SeqCst) == i64::MIN && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(5));
        }
        let target = SAVE_DUP2_TARGET.load(Ordering::SeqCst);
        let id = |fd: i32| {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            (unsafe { libc::fstat(fd, &mut st) } == 0).then_some((st.st_dev as u64, st.st_ino))
        };
        use std::os::unix::fs::MetadataExt;
        let null = std::fs::metadata("/dev/null").map(|m| (m.dev() as u64, m.ino())).ok();
        let at_target = if target >= 0 { id(target as i32) } else { None };
        std::fs::write(
            report,
            format!(
                "target {target} answered-before {} answer {} null-at-target {} answered-at-end {} came-to-lock {}",
                SAVE_DUP2_BEFORE.load(Ordering::SeqCst),
                SAVE_DUP2_ANSWER.load(Ordering::SeqCst),
                at_target.is_some() && at_target == null,
                SAVE_DUP2_AT_END.load(Ordering::SeqCst),
                SAVE_DUP2_CAME.load(Ordering::SeqCst)
            ),
        )
        .unwrap();
    }
    // MCL_ONCE_EXEC: not an exit but an exec, as execve saves the profile first: this binary again, for the test it
    // names, in its after-exec role (the kept re-launch execs the translator itself, as this does).
    if let Ok(test) = std::env::var("MCL_ONCE_EXEC") {
        exec_self(&test);
    }
}

/// Exec this test binary for `test` in its after-exec role, with a descriptor of a file in the store left open across
/// the exec on purpose (no close-on-exec): the control that the new program's listing sees what an exec hands it.
fn exec_self(test: &str) -> ! {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::IntoRawFd;
    let store = std::path::PathBuf::from(std::env::var_os("MACLATOR_CACHE").unwrap());
    let canary = std::fs::OpenOptions::new().read(true).write(true).create(true).open(store.join("exec-canary")).unwrap().into_raw_fd();
    assert_eq!(unsafe { libc::fcntl(canary, libc::F_SETFD, 0) }, 0, "the canary is kept open across the exec");
    let exe = std::ffi::CString::new(std::env::current_exe().unwrap().as_os_str().as_bytes()).unwrap();
    let argv: Vec<std::ffi::CString> =
        [exe.to_bytes(), b"--exact", test.as_bytes(), b"--test-threads=1", b"--nocapture"].iter().map(|a| std::ffi::CString::new(*a).unwrap()).collect();
    let envp: Vec<std::ffi::CString> = std::env::vars_os()
        .filter(|(k, _)| k != "MCL_ONCE_ROLE")
        .map(|(k, v)| [k.as_bytes(), b"=", v.as_bytes()].concat())
        .chain([b"MCL_ONCE_ROLE=after-exec".to_vec()])
        .map(|e| std::ffi::CString::new(e).unwrap())
        .collect();
    let mut av: Vec<*const libc::c_char> = argv.iter().map(|a| a.as_ptr()).collect();
    av.push(std::ptr::null());
    let mut ev: Vec<*const libc::c_char> = envp.iter().map(|e| e.as_ptr()).collect();
    ev.push(std::ptr::null());
    unsafe { libc::execve(exe.as_ptr(), av.as_ptr(), ev.as_ptr()) };
    panic!("the exec failed: {}", std::io::Error::last_os_error());
}

/// The files of the store this process has open: the name of each open descriptor's file (by device and inode) among
/// the store's files.
fn store_fds(store: &std::path::Path) -> Vec<String> {
    use std::os::unix::fs::MetadataExt;
    let files: Vec<((u64, u64), String)> = std::fs::read_dir(store)
        .unwrap()
        .flatten()
        .filter_map(|e| Some(((e.metadata().ok()?.dev() as u64, e.metadata().ok()?.ino()), e.file_name().to_string_lossy().into_owned())))
        .collect();
    let fds: Vec<i32> = std::fs::read_dir("/dev/fd").unwrap().flatten().filter_map(|e| e.file_name().to_str()?.parse().ok()).collect();
    let mut names = Vec::new();
    for fd in fds {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(fd, &mut st) } != 0 {
            continue;
        }
        if let Some((_, name)) = files.iter().find(|(id, _)| *id == (st.st_dev as u64, st.st_ino)) {
            names.push(name.clone());
        }
    }
    names.sort();
    names
}

/// The pid of the process holding a lock on `path` (another one: a process's own locks do not show), "none", or
/// "missing" when there is no such file.
fn lock_holder(path: &std::path::Path) -> String {
    use std::os::unix::io::AsRawFd;
    let Ok(f) = std::fs::OpenOptions::new().read(true).write(true).open(path) else { return "missing".into() };
    let mut l = whole_file_lock(libc::F_WRLCK as libc::c_short);
    assert_eq!(unsafe { libc::fcntl(f.as_raw_fd(), libc::F_GETLK, &mut l) }, 0, "F_GETLK on {path:?}");
    if l.l_type == libc::F_UNLCK as libc::c_short {
        "none".into()
    } else {
        l.l_pid.to_string()
    }
}

/// The program an exit exec'd into: what of the store it was handed, in MCL_ONCE_EXEC_REPORT (the store's files it has
/// open; who holds the record of the image asked for before the exec, once that image's builder, if it forked one, is
/// building), then its own exit, of that image again (as dyld and the shared cache are the same images in the new
/// program) and of MCL_ONCE_EXEC_TAG2 (its own main image).
fn after_exec_in_child() {
    let store = std::path::PathBuf::from(std::env::var_os("MACLATOR_CACHE").unwrap());
    let tag: u8 = std::env::var("MCL_ONCE_TAG").unwrap().parse().unwrap();
    let mut report: String = store_fds(&store).iter().map(|n| format!("fd {n}\n")).collect();
    if std::env::var_os("MACLATOR_AOT_SYNC").is_none() {
        let log = std::env::var_os("MCL_TEST_BUILD_LOG").unwrap();
        let building = || std::fs::read_to_string(&log).unwrap_or_default().lines().any(|l| l.starts_with("start ") && l.contains(&format!(" key={} ", key_of(tag))));
        let end = Instant::now() + Duration::from_secs(30);
        while !building() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    let record = store.join(format!("{}.{}.build", identity_prefix(&key_of(tag)).unwrap(), format_tag()));
    report.push_str(&format!("holder {}\nself {}\n", lock_holder(&record), std::process::id()));
    std::fs::write(std::env::var_os("MCL_ONCE_EXEC_REPORT").unwrap(), report).unwrap();
    let (start, end) = map_code(CODE_AT);
    register_main(&path_of(tag), uuid(tag), start, end, vec![start]);
    if let Ok(tag2) = std::env::var("MCL_ONCE_EXEC_TAG2") {
        let tag2: u8 = tag2.parse().unwrap();
        let (s2, e2) = map_code(CODE_AT_SLID);
        register_main(&path_of(tag2), uuid(tag2), s2, e2, vec![s2]);
        note_translated(s2);
    }
    ensure_loaded();
    note_translated(start + 4);
    save_profile();
}

/// A test's own store and build log, and the builders it started: any still running when the test ends are killed.
struct Run {
    dir: std::path::PathBuf,
    test: &'static str,
}

impl Run {
    fn new(test: &'static str, tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mcl-once-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = dir.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&cache, std::fs::Permissions::from_mode(0o700)).unwrap();
        Run { dir, test }
    }

    fn cache(&self) -> std::path::PathBuf {
        self.dir.join("cache")
    }

    fn log(&self) -> std::path::PathBuf {
        self.dir.join("builds.log")
    }

    /// The command for one exit of image `tag` that ran block `block`, with `env` added. Every other setting an exit can
    /// read is cleared (TEST_SETTINGS; `every_test_setting_an_exit_can_read_is_set_or_cleared_by_its_command`).
    fn exit_cmd(&self, tag: u8, block: u64, env: &[(&str, &str)]) -> std::process::Command {
        let mut c = std::process::Command::new(std::env::current_exe().unwrap());
        for k in TEST_SETTINGS {
            c.env_remove(k);
        }
        c.args(["--exact", self.test, "--test-threads=1", "--nocapture"])
            .env("MCL_ONCE_ROLE", "exit")
            .env("MCL_ONCE_TAG", tag.to_string())
            .env("MCL_ONCE_BLOCK", block.to_string())
            .env("MACLATOR_CACHE", self.cache())
            .env("MCL_TEST_BUILD_LOG", self.log())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped());
        for (k, v) in env {
            c.env(k, v);
        }
        c
    }

    /// Run one exit to its end (the builder it may fork is not waited for); it must succeed.
    fn exit(&self, tag: u8, block: u64, env: &[(&str, &str)]) {
        let out = self.exit_cmd(tag, block, env).output().unwrap();
        assert!(out.status.success(), "an exit failed: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
    }

    /// The build log's lines, as (what, pid, key, t).
    fn builds(&self) -> Vec<(String, u32, String, u128)> {
        let text = std::fs::read_to_string(self.log()).unwrap_or_default();
        text.lines()
            .filter_map(|l| {
                let mut it = l.split(' ');
                let what = it.next()?.to_string();
                let field = |s: Option<&str>, k: &str| s.and_then(|s| s.strip_prefix(k)).map(str::to_string);
                let pid = field(it.next(), "pid=")?.parse().ok()?;
                let key = field(it.next(), "key=")?;
                let t = field(it.next(), "t=")?.parse().ok()?;
                Some((what, pid, key, t))
            })
            .collect()
    }

    /// The value of `name=` on each build log line of `what`.
    fn field(&self, what: &str, name: &str) -> Vec<String> {
        let text = std::fs::read_to_string(self.log()).unwrap_or_default();
        let pre = format!("{name}=");
        text.lines()
            .filter(|l| l.split(' ').next() == Some(what))
            .filter_map(|l| l.split(' ').find_map(|f| f.strip_prefix(pre.as_str())).map(str::to_string))
            .collect()
    }

    fn count(&self, what: &str) -> usize {
        self.builds().iter().filter(|b| b.0 == what).count()
    }

    /// Wait (at most `secs`) until the log has `n` lines of `what`; whether it got there.
    fn wait_for(&self, what: &str, n: usize, secs: u64) -> bool {
        let end = Instant::now() + Duration::from_secs(secs);
        while Instant::now() < end {
            if self.count(what) >= n {
                return true;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        self.count(what) >= n
    }

    /// Builders that logged a start and no end or failure.
    fn running(&self) -> Vec<u32> {
        let b = self.builds();
        b.iter().filter(|s| s.0 == "start" && !b.iter().any(|e| e.1 == s.1 && (e.0 == "end" || e.0 == "fail"))).map(|s| s.1).collect()
    }

    /// The build record of image `tag` in this process's format.
    fn record(&self, tag: u8) -> std::path::PathBuf {
        self.cache().join(format!("{}.{}.build", identity_prefix(&key_of(tag)).unwrap(), format_tag()))
    }

    /// The pid on the `n`th build log line of `what`.
    fn pid_of(&self, what: &str, n: usize) -> u32 {
        self.builds().iter().filter(|b| b.0 == what).nth(n).map(|b| b.1).unwrap()
    }

    /// The translation of image `tag` in this process's format, and the guest addresses its index lists.
    fn translation(&self, tag: u8) -> (std::path::PathBuf, Vec<u64>) {
        let path = self.cache().join(format!("{}.{}.aot", key_of(tag), format_tag()));
        let bytes = std::fs::read(&path).unwrap();
        let rd = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        (path, (0..rd(16) as usize).map(|i| rd(32 + 16 * i)).collect())
    }

    /// Make image `tag`'s profile hold `n` blocks, as other runs would: those it has, and blocks at addresses where nothing
    /// is mapped (a build skips what it cannot read, so they reach no translation).
    fn grow_profile(&self, tag: u8, n: usize) {
        let path = self.cache().join(format!("{}.profile", key_of(tag)));
        let mut blocks = read_profile(&path);
        blocks.extend((blocks.len() as u64..n as u64).map(|i| 0x7d00_0000_0000 + 4 * i));
        assert_eq!(blocks.len(), n);
        std::fs::write(&path, blocks.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        for pid in self.running() {
            unsafe { libc::kill(pid as i32, libc::SIGKILL) };
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn is_gone(pid: u32) -> bool {
    unsafe { libc::kill(pid as i32, 0) != 0 && *libc::__error() == libc::ESRCH }
}

fn gone(pid: u32, secs: u64) -> bool {
    let end = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < end {
        if is_gone(pid) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
}

macro_rules! child_or {
    () => {
        match std::env::var("MCL_ONCE_ROLE").as_deref() {
            Ok("exit") => {
                exit_in_child();
                return;
            }
            Ok("after-exec") => {
                after_exec_in_child();
                return;
            }
            _ => {}
        }
    };
}

/// (1) N exits of one image build it once, though each saw a block the last build lacked.
#[test]
fn n_exits_of_one_image_build_it_once() {
    child_or!();
    let r = Run::new("aot::once_tests::n_exits_of_one_image_build_it_once", "n");
    for i in 0..6u64 {
        r.exit(31, i, &[("MACLATOR_AOT_SYNC", "1")]);
    }
    assert_eq!(r.count("start"), 1, "builds over six exits of one image: {:?}", r.builds());
    assert_eq!(r.count("end"), 1, "and the one build finished");
}

/// (1) Two engine formats sharing a store (the same engine with a code-generation switch, as two engines that
/// produce different translations) build an image once each, not once per exit: each cannot load the other's file.
#[test]
fn two_formats_sharing_a_store_build_once_each() {
    child_or!();
    let r = Run::new("aot::once_tests::two_formats_sharing_a_store_build_once_each", "fmt");
    for i in 0..6u64 {
        let env: &[(&str, &str)] = if i % 2 == 0 { &[("MACLATOR_AOT_SYNC", "1")] } else { &[("MACLATOR_AOT_SYNC", "1"), ("MACLATOR_JIT_OPERANDS", "0")] };
        r.exit(32, 0, env);
    }
    assert_eq!(r.count("start"), 2, "builds over six exits alternating between two formats, once each: {:?}", r.builds());
}

/// (1) Two formats sharing a store keep a translation each: once each has built the image, an exit of either loads its own
/// translation, and a later boot builds neither again. (With one file for both, the second build made the first format's
/// translation unloadable: its next exit ran without one and, after the hour or in a later boot, built it again, which
/// in turn made the other's unloadable.)
#[test]
fn two_formats_sharing_a_store_keep_a_translation_each() {
    child_or!();
    let r = Run::new("aot::once_tests::two_formats_sharing_a_store_keep_a_translation_each", "fmtkeep");
    let a: &[(&str, &str)] = &[("MACLATOR_AOT_SYNC", "1")];
    let b: &[(&str, &str)] = &[("MACLATOR_AOT_SYNC", "1"), ("MACLATOR_JIT_OPERANDS", "0")];
    r.exit(28, 0, a);
    r.exit(28, 0, b);
    assert_eq!(r.count("end"), 2, "control: each format built the image once: {:?}", r.builds());
    for (which, env) in [("the first", a), ("the second", b)] {
        let mut env = env.to_vec();
        env.extend([("MCL_TEST_BOOT", "a-later-boot"), ("MACLATOR_STATS", "1")]);
        let out = r.exit_cmd(28, 1, &env).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "an exit failed: {}: {err}", out.status);
        assert!(err.contains("aot: loaded "), "an exit of {which} format, after both built, loaded no translation: {err}");
    }
    assert_eq!(r.count("start"), 2, "builds after each format's exit in a later boot: {:?}", r.builds());
}

/// (1) An image that alternates between two bases (its preferred one taken now and then) is built once, not again after
/// every run at the other base: such a run's profile retires the translation at the first base.
#[test]
fn an_image_that_alternates_between_two_bases_is_built_once() {
    child_or!();
    let r = Run::new("aot::once_tests::an_image_that_alternates_between_two_bases_is_built_once", "alt");
    for i in 0..6u64 {
        let env: &[(&str, &str)] = if i % 2 == 0 { &[("MACLATOR_AOT_SYNC", "1")] } else { &[("MACLATOR_AOT_SYNC", "1"), ("MCL_ONCE_SLID", "1")] };
        r.exit(33, i, env);
    }
    assert_eq!(r.count("start"), 1, "builds over six exits alternating between two bases: {:?}", r.builds());
}

/// (2) Two images whose exits come together are built one after the other, never at once, and both are built.
#[test]
fn two_images_queue_and_never_build_at_once() {
    child_or!();
    let r = Run::new("aot::once_tests::two_images_queue_and_never_build_at_once", "queue");
    let slow = [("MCL_TEST_BUILD_DELAY_MS", "1500")];
    let mut a = r.exit_cmd(41, 0, &slow).spawn().unwrap();
    let mut b = r.exit_cmd(42, 0, &slow).spawn().unwrap();
    assert!(a.wait().unwrap().success() && b.wait().unwrap().success(), "the two exits");
    assert!(r.wait_for("end", 2, 60), "both images were built within 60 s: {:?}", r.builds());
    let b = r.builds();
    let span = |key: &str| {
        let s = b.iter().find(|x| x.0 == "start" && x.2 == key).map(|x| x.3).unwrap();
        let e = b.iter().find(|x| x.0 == "end" && x.2 == key).map(|x| x.3).unwrap();
        (s, e)
    };
    let (a, c) = (span(&key_of(41)), span(&key_of(42)));
    assert!(a.1 <= c.0 || c.1 <= a.0, "the two builds overlapped: {a:?} and {c:?} ({b:?})");
    assert_eq!(r.count("start"), 2, "one build each");
    // A builder at background priority, with a CPU deadline and no core file.
    assert_eq!(r.field("start", "bg"), vec!["1", "1"], "PRIO_DARWIN_BG");
    assert!(r.field("start", "cpu").iter().all(|v| v.parse::<u64>().is_ok_and(|s| (AOT_BUILD_CPU_S..AOT_BUILD_CPU_S + 60).contains(&s))), "a CPU limit: {:?}", r.field("start", "cpu"));
    assert_eq!(r.field("start", "core"), vec!["0", "0"], "no core file");
}

/// (3) A builder keeps nothing the program had open: the program's lock is free while the builder it left waits or
/// builds, so the program can be started again.
#[test]
fn a_builder_keeps_nothing_the_program_had_open() {
    child_or!();
    let r = Run::new("aot::once_tests::a_builder_keeps_nothing_the_program_had_open", "fds");
    let lock = r.dir.join("held.lock");
    r.exit(52, 0, &[("MCL_TEST_BUILD_DELAY_MS", "5000"), ("MCL_ONCE_HOLD", lock.to_str().unwrap())]);
    assert!(r.wait_for("start", 1, 30), "the builder started");
    use std::os::unix::io::AsRawFd;
    let f = std::fs::OpenOptions::new().read(true).write(true).open(&lock).unwrap();
    let got = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    assert_eq!(r.running().len(), 1, "control: the builder was still building when the lock was asked for");
    assert_eq!(got, 0, "the program's lock is held by the builder it left (errno {})", std::io::Error::last_os_error());
}

/// (1) A translation found unloadable since it was built (torn by an unclean shutdown, say) is built again,
/// but not at the next exit: after the hour, or in a later boot.
#[test]
fn an_unloadable_translation_is_built_again_later_not_at_once() {
    child_or!();
    let r = Run::new("aot::once_tests::an_unloadable_translation_is_built_again_later_not_at_once", "torn");
    r.exit(34, 0, &[("MACLATOR_AOT_SYNC", "1")]);
    assert_eq!(r.count("end"), 1, "the first exit builds: {:?}", r.builds());
    std::fs::write(r.cache().join(format!("{}.{}.aot", key_of(34), format_tag())), b"MCLAOT04 torn by an unclean shutdown").unwrap();
    r.exit(34, 1, &[("MACLATOR_AOT_SYNC", "1")]);
    assert_eq!(r.count("start"), 1, "an exit right after it found the file torn and built at once: {:?}", r.builds());
    r.exit(34, 2, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_TEST_BOOT", "a-later-boot")]);
    assert_eq!(r.count("end"), 2, "an exit in a later boot builds it again: {:?}", r.builds());
}

/// (3) A builder killed while building is recovered: while it lives, another exit of its image builds nothing; once
/// it is dead, the next exit builds the image, once, and later exits build nothing.
#[test]
fn a_killed_builder_is_recovered() {
    child_or!();
    let r = Run::new("aot::once_tests::a_killed_builder_is_recovered", "kill");
    r.exit(51, 0, &[("MCL_TEST_BUILD_DELAY_MS", "30000")]);
    assert!(r.wait_for("start", 1, 30), "the first builder started");
    let victim = r.builds()[0].1;
    r.exit(51, 1, &[("MACLATOR_AOT_SYNC", "1")]);
    assert_eq!(r.count("start"), 1, "an exit while the image is being built built it again: {:?}", r.builds());
    unsafe { libc::kill(victim as i32, libc::SIGKILL) };
    assert!(gone(victim, 10), "the builder died");
    r.exit(51, 2, &[("MACLATOR_AOT_SYNC", "1")]);
    assert_eq!((r.count("start"), r.count("end")), (2, 1), "the exit after the kill built the image: {:?}", r.builds());
    r.exit(51, 3, &[("MACLATOR_AOT_SYNC", "1")]);
    r.exit(51, 4, &[("MACLATOR_AOT_SYNC", "1")]);
    assert_eq!(r.count("start"), 2, "and later exits built nothing: {:?}", r.builds());
}

/// (4) A build that fails is not tried again at every exit, only when the engine changes, and then not within the
/// hour; and it leaves no temporary file.
#[test]
fn a_failed_build_is_not_retried_until_the_engine_changes() {
    child_or!();
    let r = Run::new("aot::once_tests::a_failed_build_is_not_retried_until_the_engine_changes", "fail");
    // The translation's own name is taken by a directory: every build of this image fails at its last step.
    std::fs::create_dir_all(r.cache().join(format!("{}.{}.aot", key_of(61), format_tag())).join("x")).unwrap();
    let one = [("MACLATOR_AOT_SYNC", "1"), ("MCL_TEST_ENGINE_ID", "engine-one")];
    let two = [("MACLATOR_AOT_SYNC", "1"), ("MCL_TEST_ENGINE_ID", "engine-two")];
    // Engine two in a later boot: another engine retries a failure, once, but not within the hour of the first.
    let two_later = [("MACLATOR_AOT_SYNC", "1"), ("MCL_TEST_ENGINE_ID", "engine-two"), ("MCL_TEST_BOOT", "a-later-boot")];
    let mut seen = Vec::new();
    for (i, env) in [&one[..], &one[..], &one[..], &two[..], &one[..], &two_later[..], &two_later[..]].into_iter().enumerate() {
        r.exit(61, i as u64, env);
        seen.push(r.count("start"));
    }
    assert_eq!(seen, vec![1, 1, 1, 1, 1, 2, 2], "builds begun after each exit (engine one three times, the two engines taking turns, then engine two in a later boot): {:?}", r.builds());
    assert_eq!(r.count("fail"), 2, "and each of them failed");
    let tmps: Vec<String> = std::fs::read_dir(r.cache()).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.ends_with(".tmp")).collect();
    assert!(tmps.is_empty(), "temporary files left: {tmps:?}");
}

/// A request that finds the queue full waits for a place: with a build running and every place in the queue taken, an exit
/// forks a builder, which builds nothing while they stay taken and builds once they are free. Another exit of the same image
/// meanwhile forks nothing: the waiting builder holds the image's record. (A request dropped for a full queue was built by
/// no later exit of a program that runs once.)
#[test]
fn a_request_made_while_the_queue_is_full_is_built_once_it_frees() {
    child_or!();
    let r = Run::new("aot::once_tests::a_request_made_while_the_queue_is_full_is_built_once_it_frees", "full");
    // This test process holds the builder lock and every queue place, as a running builder and its waiters would.
    let held = hold_locks(&r, &FULL_QUEUE);
    r.exit(71, 0, &[]);
    assert!(r.wait_for("forked", 1, 10), "the exit forked no builder for a full queue: {:?}", r.builds());
    assert!(!r.wait_for("start", 1, 3), "a build began while the queue was full: {:?}", r.builds());
    r.exit(71, 1, &[]);
    assert!(!r.wait_for("forked", 2, 3), "another exit of the image forked a second builder while the first waited: {:?}", r.builds());
    drop(held);
    assert!(r.wait_for("end", 1, 60), "the request made while the queue was full was not built within 60 s of a place freeing: {:?}", r.builds());
    assert_eq!(r.count("start"), 1, "built once: {:?}", r.builds());
}

/// The builder lock and both places in the queue.
const FULL_QUEUE: [&str; 3] = ["aot-builder.lock", "aot-queue-0.lock", "aot-queue-1.lock"];

/// A write lock on each of `names` in the run's store, held by this test process (as a running builder and its waiters
/// would hold them) until the files returned are dropped.
fn hold_locks(r: &Run, names: &[&str]) -> Vec<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;
    names
        .iter()
        .map(|name| {
            let f = std::fs::OpenOptions::new().read(true).write(true).create(true).mode(0o600).open(r.cache().join(name)).unwrap();
            let mut l: libc::flock = unsafe { std::mem::zeroed() };
            l.l_type = libc::F_WRLCK as libc::c_short;
            l.l_whence = libc::SEEK_SET as libc::c_short;
            assert_eq!(unsafe { libc::fcntl(f.as_raw_fd(), libc::F_SETLK, &mut l) }, 0, "lock {name}");
            f
        })
        .collect()
}

/// With the queue full and every place waiting for it taken too, an exit forks nothing: the forked copies of exited
/// programs waiting at once are bounded (AOT_WAIT_PLACES). The control: with one waiting place free, the next exit forks a
/// builder, which waits there and builds once the queue frees.
#[test]
fn a_request_finding_every_waiting_place_taken_forks_nothing() {
    child_or!();
    let r = Run::new("aot::once_tests::a_request_finding_every_waiting_place_taken_forks_nothing", "waitcap");
    let waiting: Vec<String> = (0..AOT_WAIT_PLACES).map(|i| format!("aot-wait-{i}.lock")).collect();
    let mut held = hold_locks(&r, &FULL_QUEUE);
    let mut held_waiting = hold_locks(&r, &waiting.iter().map(String::as_str).collect::<Vec<_>>());
    r.exit(73, 0, &[]);
    assert!(!r.wait_for("forked", 1, 3), "an exit forked a builder with every waiting place taken: {:?}", r.builds());
    held_waiting.pop();
    r.exit(73, 1, &[]);
    assert!(r.wait_for("forked", 1, 10), "control: with a waiting place free the exit forked no builder: {:?}", r.builds());
    assert!(!r.wait_for("start", 1, 2), "a build began while the queue was full: {:?}", r.builds());
    held.clear();
    assert!(r.wait_for("end", 1, 60), "the waiting builder did not build within 60 s of the queue freeing: {:?}", r.builds());
    drop(held_waiting);
}

/// An exit that builds in its own process (MACLATOR_AOT_SYNC) does not wait for a place when the queue is full: it ends at
/// once, having built nothing (a forked builder waits; an exit must not).
#[test]
fn an_in_process_build_does_not_wait_for_a_full_queue() {
    child_or!();
    let r = Run::new("aot::once_tests::an_in_process_build_does_not_wait_for_a_full_queue", "fullsync");
    let held = hold_locks(&r, &FULL_QUEUE);
    let mut c = r.exit_cmd(72, 0, &[("MACLATOR_AOT_SYNC", "1")]).stderr(std::process::Stdio::null()).spawn().unwrap();
    let until = Instant::now() + Duration::from_secs(30);
    let st = loop {
        if let Some(st) = c.try_wait().unwrap() {
            break Some(st);
        }
        if Instant::now() >= until {
            let _ = c.kill();
            let _ = c.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(st.is_some_and(|s| s.success()), "the in-process exit did not end within 30 s of a full queue: {st:?}");
    assert_eq!(r.count("start"), 0, "it built while the queue was full: {:?}", r.builds());
    drop(held);
}

/// A builder that gives up because its turn did not come (the builder lock held past its wait in the queue, here the 1 s
/// MCL_TEST_QUEUE_WAIT_MS gives) leaves the image's record saying so, not empty: "dropped" and why, which reads as no
/// record (build_due: due at once), as an empty one did. (An empty record said nothing, and looked like a
/// builder that died between its claim and its first write.) A record that read as one before the claim (here a build
/// deferred long ago, so due) is left as it was by such a drop. The control: with the builder lock free, the next exit
/// after a dropped record builds the image and its record says built.
#[test]
fn a_request_whose_turn_did_not_come_leaves_its_record_saying_so() {
    child_or!();
    let r = Run::new("aot::once_tests::a_request_whose_turn_did_not_come_leaves_its_record_saying_so", "dropped");
    let record = || -> Vec<(String, Vec<u8>)> {
        let mut v: Vec<_> = std::fs::read_dir(r.cache())
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".build"))
            .map(|e| (e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).unwrap_or_default()))
            .collect();
        v.sort();
        v
    };
    let held = hold_locks(&r, &["aot-builder.lock"]);
    r.exit(74, 0, &[("MCL_TEST_QUEUE_WAIT_MS", "1000")]);
    assert!(r.wait_for("forked", 1, 10), "the exit forked no builder: {:?}", r.builds());
    let pid = r.builds().iter().find(|b| b.0 == "forked").map(|b| b.1).unwrap();
    assert!(gone(pid, 30), "the builder did not give up within 30 s of its 1 s wait");
    assert_eq!(r.count("start"), 0, "control: nothing was built while the builder lock was held: {:?}", r.builds());
    let recs = record();
    assert_eq!(recs.len(), 1, "the image's one record: {recs:?}");
    let text = String::from_utf8_lossy(&recs[0].1).into_owned();
    assert!(!recs[0].1.is_empty(), "the dropped request left its record empty");
    assert!(text.starts_with("state=dropped ") && text.contains(" why=its-turn-did-not-come "), "the record after the drop: {text:?}");
    let parsed = BuildRecord::parse(&recs[0].1);
    assert!(parsed.as_ref().is_some_and(|r| r.state == BuildState::Dropped && r.why == "its-turn-did-not-come"), "it reads back as dropped, with why: {text:?}");
    let me = Asker { engine: "another".into(), boot: String::new(), now: 0 };
    assert_eq!(build_due(parsed.as_ref(), &me, 0, false), Due::Yes { attempts: 0 }, "it reads as due at once: {text:?}");
    let dropped = recs[0].1.clone();
    // A record that reads as one, and due (deferred long ago), is claimed and then dropped the same way: it stays as it was.
    let body = "state=deferred engine=another base=0 boot= attempts=0 time=0 pid=1 blocks=1";
    let deferred = format!("{body} sum={}\n", fnv(&[body.as_bytes()]));
    std::fs::write(r.cache().join(&recs[0].0), &deferred).unwrap();
    r.exit(74, 1, &[("MCL_TEST_QUEUE_WAIT_MS", "1000")]);
    assert!(r.wait_for("forked", 2, 10), "the exit after the deferred record forked no builder: {:?}", r.builds());
    let pid = r.builds().iter().filter(|b| b.0 == "forked").nth(1).map(|b| b.1).unwrap();
    assert!(gone(pid, 30), "the second builder did not give up within 30 s of its 1 s wait");
    assert_eq!(r.count("start"), 0, "control: nothing was built while the builder lock was held: {:?}", r.builds());
    let again = record();
    assert_eq!(again.len(), 1, "the image's one record: {again:?}");
    assert_eq!(String::from_utf8_lossy(&again[0].1), deferred, "a record that read as one was changed by the drop");
    // The control, from the dropped record: with the builder lock free, the next exit asks for the build and it is made.
    std::fs::write(r.cache().join(&recs[0].0), &dropped).unwrap();
    drop(held);
    r.exit(74, 2, &[]);
    assert!(r.wait_for("end", 1, 60), "control: with the builder lock free the next exit did not build within 60 s: {:?}", r.builds());
    let end = Instant::now() + Duration::from_secs(10);
    while Instant::now() < end && !record().first().is_some_and(|(_, b)| b.starts_with(b"state=built ")) {
        std::thread::sleep(Duration::from_millis(50));
    }
    let recs = record();
    assert!(recs.len() == 1 && recs[0].1.starts_with(b"state=built "), "control: the record says built after the build: {recs:?}");
}

/// An exit that builds in its own process (MACLATOR_AOT_SYNC) and gives up waiting for its turn writes nothing to the record
/// it claimed: the record's descriptor is in the table the guest shares, and by then its number may be another file's. The
/// control: a forked builder that gives up the same way writes the record.
#[test]
fn an_in_process_build_that_gives_up_writes_no_record() {
    child_or!();
    let r = Run::new("aot::once_tests::an_in_process_build_that_gives_up_writes_no_record", "syncdrop");
    let _held = hold_locks(&r, &["aot-builder.lock"]);
    r.exit(75, 0, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_TEST_QUEUE_WAIT_MS", "300")]);
    let record = r.record(75);
    assert_eq!(std::fs::read(&record).ok(), Some(vec![]), "the record the in-process build claimed, after it gave up");
    r.exit(75, 1, &[("MCL_TEST_QUEUE_WAIT_MS", "300")]);
    assert!(r.wait_for("forked", 1, 10), "control: the exit forked no builder: {:?}", r.builds());
    assert!(gone(r.pid_of("forked", 0), 30), "control: the forked builder did not give up");
    let text = std::fs::read_to_string(&record).unwrap();
    assert!(text.starts_with("state=dropped "), "control: the record after the forked builder gave up: {text:?}");
    assert_eq!(r.count("start"), 0, "nothing was built while the builder lock was held: {:?}", r.builds());
}

/// A builder lock that cannot be opened (here a directory has its name: EISDIR) is recorded as that, and only a lock file
/// that others can write as "not a file of ours".
#[test]
fn a_dropped_request_says_whether_the_builder_lock_could_not_be_opened_or_is_not_ours() {
    child_or!();
    let test = "aot::once_tests::a_dropped_request_says_whether_the_builder_lock_could_not_be_opened_or_is_not_ours";
    let why = |tag: u8, make: &dyn Fn(&std::path::Path)| {
        let r = Run::new(test, &format!("lock{tag}"));
        make(&r.cache().join("aot-builder.lock"));
        r.exit(tag, 0, &[]);
        assert!(r.wait_for("forked", 1, 10), "the exit forked no builder: {:?}", r.builds());
        assert!(gone(r.pid_of("forked", 0), 30), "the builder did not give up");
        BuildRecord::parse(&std::fs::read(r.record(tag)).unwrap()).map(|b| (b.state, b.why))
    };
    let unopened = why(76, &|p| std::fs::create_dir(p).unwrap());
    assert_eq!(unopened, Some((BuildState::Dropped, "the-builder-lock-could-not-be-opened".into())));
    let not_ours = why(77, &|p| {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(p, b"").unwrap();
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o666)).unwrap();
    });
    assert_eq!(not_ours, Some((BuildState::Dropped, "the-builder-lock-is-not-a-file-of-ours".into())));
}

/// An image whose profile has outgrown its translation (twice the blocks it was built from, and AOT_GROWN_MIN more) is built
/// again by a run that loaded that translation: once, from the whole profile, in a later boot (or after the hour), not
/// at once. A profile twice as large but by fewer blocks, and one larger by more but not twice as large, build nothing. A
/// process that has the old translation open keeps it as it was.
#[test]
fn an_image_whose_profile_has_outgrown_its_translation_is_built_again_once() {
    child_or!();
    let r = Run::new("aot::once_tests::an_image_whose_profile_has_outgrown_its_translation_is_built_again_once", "grown");
    let sync = ("MACLATOR_AOT_SYNC", "1");
    let at = |i: u64| CODE_AT + 4 * i;
    r.exit(21, 0, &[sync]);
    assert_eq!(r.count("end"), 1, "the first exit builds: {:?}", r.builds());
    let (file, first) = r.translation(21);
    assert_eq!(first, vec![at(0)], "the first translation covers what the first run ran");
    r.grow_profile(21, AOT_GROWN_MIN);
    r.exit(21, 0, &[sync, ("MCL_TEST_BOOT", "boot-2")]);
    assert_eq!(r.count("start"), 1, "a profile {AOT_GROWN_MIN} times as large, but by fewer than {AOT_GROWN_MIN} blocks: {:?}", r.builds());
    r.grow_profile(21, 3000);
    let out = r.exit_cmd(21, 1, &[sync, ("MACLATOR_STATS", "1")]).output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && err.contains("aot: loaded 1 blocks"), "control: the run loaded the first translation: {err}");
    assert!(err.contains("not building (built, and its file gone, unloadable or outgrown since, within the hour)"), "and says why it builds nothing: {err}");
    assert_eq!(r.count("start"), 1, "outgrown, in the boot and the hour it was built: {:?}", r.builds());
    let old = std::fs::read(&file).unwrap();
    let mut open = std::fs::File::open(&file).unwrap();
    r.exit(21, 2, &[sync, ("MCL_TEST_BOOT", "boot-2")]);
    assert_eq!((r.count("start"), r.count("end")), (2, 2), "outgrown, in a later boot: {:?}", r.builds());
    assert_eq!(r.translation(21).1, vec![at(0), at(1), at(2)], "the new translation covers what every run ran");
    let mut still = Vec::new();
    open.read_to_end(&mut still).unwrap();
    assert!(still == old, "the old translation changed under a process that had it open");
    let rec = BuildRecord::parse(&std::fs::read(r.record(21)).unwrap()).unwrap();
    assert_eq!((rec.state, rec.blocks, rec.why.as_str()), (BuildState::Built, 3002, REBUILD));
    r.grow_profile(21, 3002 + 2 * AOT_GROWN_MIN);
    r.exit(21, 3, &[sync, ("MCL_TEST_BOOT", "boot-3")]);
    assert_eq!(r.count("start"), 2, "larger by {} blocks, but not twice as large: {:?}", 2 * AOT_GROWN_MIN, r.builds());
}

/// A rebuild covers what the translation it replaces covered, though the profile lost blocks since (two exits writing it at
/// once can do that) and grew past it without them: runs that load the old translation do not note its blocks again.
#[test]
fn a_rebuild_keeps_what_the_old_translation_covered() {
    child_or!();
    let r = Run::new("aot::once_tests::a_rebuild_keeps_what_the_old_translation_covered", "keeps");
    let sync = ("MACLATOR_AOT_SYNC", "1");
    let at = |i: u64| CODE_AT + 4 * i;
    r.exit(28, 5, &[sync]);
    assert_eq!(r.translation(28).1, vec![at(0), at(5)], "the first translation: the entry point and the block that ran");
    std::fs::write(r.cache().join(format!("{}.profile", key_of(28))), []).unwrap();
    r.grow_profile(28, 3000);
    r.exit(28, 1, &[sync, ("MCL_TEST_BOOT", "a-later-boot")]);
    assert_eq!(r.count("end"), 2, "control: it was built again: {:?}", r.builds());
    assert_eq!(r.translation(28).1, vec![at(0), at(1), at(5)], "the new translation");
}

/// A rebuild that cannot cover all the old translation covered is not made: here the program has hidden a page of its code
/// before it ended. The old translation stays, and the build is deferred to a later run, which makes it.
#[test]
fn a_rebuild_is_not_made_where_a_page_of_the_old_translation_is_hidden() {
    child_or!();
    let r = Run::new("aot::once_tests::a_rebuild_is_not_made_where_a_page_of_the_old_translation_is_hidden", "hidden");
    let sync = ("MACLATOR_AOT_SYNC", "1");
    let at = |i: u64| CODE_AT + 4 * i;
    r.exit(31, 0, &[sync, ("MCL_ONCE_SECOND_PAGE", "run")]);
    let (file, first) = r.translation(31);
    assert_eq!(first, vec![at(0), CODE_AT + 0x4000], "the first translation covers both pages");
    let old = std::fs::read(&file).unwrap();
    r.grow_profile(31, 3000);
    r.exit(31, 1, &[sync, ("MCL_TEST_BOOT", "boot-2"), ("MCL_ONCE_SECOND_PAGE", "hidden")]);
    assert_eq!(r.count("start"), 2, "control: the image was asked for again: {:?}", r.builds());
    assert!(std::fs::read(&file).unwrap() == old, "the old translation was replaced by one that covers less");
    assert_eq!(BuildRecord::parse(&std::fs::read(r.record(31)).unwrap()).map(|b| b.state), Some(BuildState::Deferred));
    r.exit(31, 2, &[sync, ("MCL_TEST_BOOT", "boot-3"), ("MCL_ONCE_SECOND_PAGE", "run")]);
    assert_eq!(r.translation(31).1, vec![at(0), at(1), at(2), CODE_AT + 0x4000], "a later run makes it, whole");
}

/// A loaded translation whose build record was torn is built once more, and has a record again; it is not left without
/// one, and so without the rule, for good.
#[test]
fn a_loaded_translation_with_a_torn_record_gets_a_record_again() {
    child_or!();
    let r = Run::new("aot::once_tests::a_loaded_translation_with_a_torn_record_gets_a_record_again", "tornrec");
    let sync = ("MACLATOR_AOT_SYNC", "1");
    r.exit(32, 0, &[sync]);
    std::fs::write(r.record(32), b"state=built engine=torn").unwrap();
    for block in [1, 2] {
        r.exit(32, block, &[sync]);
        assert_eq!(r.count("end"), 2, "one build more, then none: {:?}", r.builds());
    }
    assert_eq!(BuildRecord::parse(&std::fs::read(r.record(32)).unwrap()).map(|b| (b.state, b.blocks)), Some((BuildState::Built, 2)));
}

/// A builder killed while it builds an outgrown image again is recovered, as a first build's is: the old translation, still
/// there and still loaded, is not taken for the one that builder was making.
#[test]
fn a_killed_rebuild_is_recovered() {
    child_or!();
    let r = Run::new("aot::once_tests::a_killed_rebuild_is_recovered", "regrow-kill");
    let sync = ("MACLATOR_AOT_SYNC", "1");
    let later = ("MCL_TEST_BOOT", "a-later-boot");
    r.exit(22, 0, &[sync]);
    r.grow_profile(22, 3000);
    r.exit(22, 1, &[later, ("MCL_TEST_BUILD_DELAY_MS", "30000")]);
    assert!(r.wait_for("start", 2, 30), "the exit's builder began to build the image again: {:?}", r.builds());
    let victim = r.pid_of("start", 1);
    unsafe { libc::kill(victim as i32, libc::SIGKILL) };
    assert!(gone(victim, 10), "the builder died");
    for block in [2, 3] {
        let out = r.exit_cmd(22, block, &[sync, later, ("MACLATOR_STATS", "1")]).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && err.contains("aot: loaded "), "the run loaded a translation: {err}");
        assert_eq!((r.count("start"), r.count("end")), (3, 2), "the exit after the kill builds it, and the next does not: {:?}", r.builds());
    }
    assert!(r.translation(22).1.contains(&(CODE_AT + 4)), "the translation covers what the killed builder's run ran");
}

/// An outgrown image whose new translation is too large to load keeps the old one: the build fails, and is not tried again by
/// this engine.
#[test]
fn a_rebuild_too_large_to_load_leaves_the_old_translation() {
    child_or!();
    let r = Run::new("aot::once_tests::a_rebuild_too_large_to_load_leaves_the_old_translation", "toolarge");
    let sync = ("MACLATOR_AOT_SYNC", "1");
    r.exit(25, 0, &[sync]);
    let file = r.translation(25).0;
    let old = std::fs::read(&file).unwrap();
    // As large as the first translation's code, which one block more exceeds.
    let limit = u64::from_le_bytes(old[24..32].try_into().unwrap()).to_string();
    r.grow_profile(25, 3000);
    let small = [sync, ("MCL_TEST_MAX_AOT_CODE", limit.as_str())];
    for (block, boot) in [(1, "boot-2"), (2, "boot-3")] {
        let out = r.exit_cmd(25, block, &[small[0], small[1], ("MCL_TEST_BOOT", boot), ("MACLATOR_STATS", "1")]).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && err.contains("aot: loaded 1 blocks"), "the run loaded the first translation: {err}");
        assert_eq!((r.count("start"), r.count("fail")), (2, 1), "one build more, which failed: {:?}", r.builds());
        assert!(std::fs::read(&file).unwrap() == old, "the first translation was replaced");
    }
}

/// Two formats sharing a store share a profile, and each is compared with what its own translation was built from: the
/// one built early is built again, the one built from the grown profile is not.
#[test]
fn only_the_format_whose_translation_was_outgrown_is_built_again() {
    child_or!();
    let r = Run::new("aot::once_tests::only_the_format_whose_translation_was_outgrown_is_built_again", "fmtgrown");
    let early = [("MACLATOR_AOT_SYNC", "1")];
    let late = [("MACLATOR_AOT_SYNC", "1"), ("MACLATOR_JIT_OPERANDS", "0")];
    r.exit(23, 0, &early);
    r.grow_profile(23, 3000);
    r.exit(23, 1, &late);
    assert_eq!(r.count("end"), 2, "control: each format built the image once: {:?}", r.builds());
    let later = ("MCL_TEST_BOOT", "a-later-boot");
    r.exit(23, 2, &[late[0], late[1], later]);
    assert_eq!(r.count("start"), 2, "the format built from the grown profile: {:?}", r.builds());
    r.exit(23, 2, &[early[0], later]);
    assert_eq!(r.count("end"), 3, "the format built before it grew: {:?}", r.builds());
}

/// A translation with no build record (`maclator --aot` writes none) is not built again by a run that loaded it, whatever
/// its profile holds: nothing says what it was built from.
#[test]
fn a_loaded_translation_with_no_record_is_not_built_again() {
    child_or!();
    let r = Run::new("aot::once_tests::a_loaded_translation_with_no_record_is_not_built_again", "norecord");
    let later = [("MACLATOR_AOT_SYNC", "1"), ("MCL_TEST_BOOT", "a-later-boot")];
    r.exit(24, 0, &[("MACLATOR_AOT_SYNC", "1")]);
    r.grow_profile(24, 3000);
    let kept = std::fs::read(r.record(24)).unwrap();
    std::fs::remove_file(r.record(24)).unwrap();
    r.exit(24, 1, &later);
    assert_eq!((r.count("start"), r.record(24).exists()), (1, false), "an exit with no record: {:?}", r.builds());
    std::fs::write(r.record(24), kept).unwrap();
    r.exit(24, 1, &later);
    assert_eq!(r.count("end"), 2, "control: with the record back the image is built again: {:?}", r.builds());
}

/// Whether the process group `pid` (a builder's own) has anything of `dir` or of the file "program" in it: mapped, open, or as
/// its working directory.
fn has_of(pid: u32, dir: &std::path::Path) -> bool {
    extern "C" {
        fn proc_listpidspath(kind: u32, info: u32, path: *const libc::c_char, flags: u32, buffer: *mut i32, size: i32) -> i32;
    }
    const PROC_PGRP_ONLY: u32 = 2;
    use std::os::unix::ffi::OsStrExt;
    [dir.to_path_buf(), dir.join("program")].iter().any(|p| {
        let c = std::ffi::CString::new(p.as_os_str().as_bytes()).unwrap();
        let mut pids = [0i32; 64];
        let n = unsafe { proc_listpidspath(PROC_PGRP_ONLY, pid, c.as_ptr(), 0, pids.as_mut_ptr(), 256) };
        assert!(n >= 0, "proc_listpidspath of {p:?}: {}", std::io::Error::last_os_error());
        pids[..n as usize / 4].contains(&(pid as i32))
    })
}

/// A builder that waits for its turn keeps nothing of a volume its program ran from, so the volume can be unmounted, and
/// still builds what the program ran. The control, first: on a volume that stays, it keeps the program's mappings and its
/// working directory. (The volume is a directory here: volumes::volume_of.)
#[test]
fn a_waiting_builder_keeps_nothing_of_a_volume_that_may_go() {
    child_or!();
    for goes in [false, true] {
        let r = Run::new("aot::once_tests::a_waiting_builder_keeps_nothing_of_a_volume_that_may_go", if goes { "volume" } else { "volume-stays" });
        let volume = r.dir.join("volume");
        std::fs::create_dir(&volume).unwrap();
        // As the kernel names it: /var is a link.
        let volume = std::fs::canonicalize(volume).unwrap();
        let v = volume.to_str().unwrap();
        let held = hold_locks(&r, &["aot-builder.lock"]);
        let mut env = vec![("MCL_ONCE_FROM_VOLUME", v)];
        if goes {
            env.push(("MCL_TEST_VOLUME_THAT_MAY_GO", v));
        }
        r.exit(33, 0, &env);
        assert!(r.wait_for("forked", 1, 10), "the exit forked no builder: {:?}", r.builds());
        let pid = r.pid_of("forked", 0);
        // It waits once it has a place in the queue.
        let place = r.cache().join("aot-queue-0.lock");
        let until = Instant::now() + Duration::from_secs(30);
        while lock_holder(&place) != pid.to_string() {
            assert!(Instant::now() < until && !is_gone(pid), "the builder does not wait: {:?} {:?}", r.builds(), std::fs::read_to_string(r.record(33)));
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(has_of(pid, &volume), !goes, "what a waiting builder has of the volume");
        drop(held);
        assert!(r.wait_for("end", 1, 60) && gone(pid, 30), "it built once its turn came: {:?}", r.builds());
        assert_eq!(r.translation(33).1, vec![CODE_AT], "from the code its program ran");
    }
}

/// A builder that would keep its volume from being unmounted whatever it lets go, as the kernel started its process from there,
/// does not wait: with the builder lock taken it ends, and its record says why; with the lock free it builds. The same
/// where the program's file is gone, and nothing says which volume it was on.
#[test]
fn a_builder_the_kernel_started_from_a_volume_that_may_go_does_not_wait() {
    child_or!();
    let r = Run::new("aot::once_tests::a_builder_the_kernel_started_from_a_volume_that_may_go_does_not_wait", "volume-text");
    let volume = r.dir.join("volume");
    std::fs::create_dir(&volume).unwrap();
    let program = volume.join("program");
    let env = |program| [("MCL_TEST_VOLUME_THAT_MAY_GO", volume.to_str().unwrap()), ("MCL_TEST_STARTED_AS", program)];
    let held = hold_locks(&r, &["aot-builder.lock"]);
    for (i, program) in [program.to_str().unwrap(), ""].into_iter().enumerate() {
        let tag = 34 + i as u8;
        r.exit(tag, 0, &env(program));
        assert!(r.wait_for("forked", i + 1, 10) && gone(r.pid_of("forked", i), 30), "the builder waits: {program:?} {:?}", r.builds());
        let rec = BuildRecord::parse(&std::fs::read(r.record(tag)).unwrap()).expect("a record");
        assert!(rec.state == BuildState::Dropped && rec.why.contains("could-not-be-unmounted") && r.count("start") == 0, "{program:?} {:?} {}", rec.state, rec.why);
    }
    drop(held);
    r.exit(34, 1, &env(program.to_str().unwrap()));
    assert!(r.wait_for("end", 1, 60), "control: with its turn free at once it builds: {:?}", r.builds());
}

/// How long a builder waits, on a clock of the test's own: the time it has for one builder starts again each time another one
/// has the turn and at no other time, and however often it does the wait ends when it must, not later.
#[test]
fn a_wait_starts_again_with_each_builder_and_ends_when_it_must() {
    let (each, most) = (Duration::from_secs(4), Duration::from_secs(60));
    let tick = Duration::from_millis(200);
    // The tick at which a wait is over, asked at every tick, with what the lock says of its holder then.
    let over_after = |holder: &dyn Fn(Duration) -> Result<Option<libc::pid_t>, ()>| {
        let mut p = Patience::new(each, most);
        let from = p.last - most;
        (0..1000).map(|i| tick * i).find(|&t| p.over_at(from + t, holder(t))).expect("a wait that ends")
    };
    let (a, b) = (Ok(Some(71)), Ok(Some(72)));
    assert_eq!(over_after(&|_| a), each, "one builder");
    assert_eq!(over_after(&|t| if t.as_millis() % 1100 < 1000 { a } else { Ok(None) }), each, "one builder that has the turn again and again");
    assert_eq!(over_after(&|t| if t.as_secs() == 2 { Err(()) } else { a }), each, "a moment when the lock says nothing");
    assert_eq!(over_after(&|t| if t < Duration::from_secs(3) { a } else { b }), Duration::from_secs(7), "a second builder after 3 s");
    assert_eq!(over_after(&|t| if t < Duration::from_secs(3) { a } else if t < Duration::from_secs(4) { Ok(None) } else { b }), Duration::from_secs(8), "with a moment between them");
    assert_eq!(over_after(&|t| if t.as_secs() % 2 == 0 { a } else { b }), most, "two that pass it to each other every second");
}

/// Wait until the first builder an exit forked has either begun its build, which it does not go on with before `go` is
/// there, or ended without one. A build begun says it had its turn: then it holds the builder lock. How long after its fork
/// that was, and which.
fn turn_or_end(r: &Run) -> (Duration, bool) {
    assert!(r.wait_for("forked", 1, 10), "the exit forked no builder: {:?}", r.builds());
    let (pid, forked) = r.builds().iter().find(|b| b.0 == "forked").map(|b| (b.1, b.3)).unwrap();
    let since = |t: u128| Duration::from_nanos(t.saturating_sub(forked) as u64);
    let until = Instant::now() + Duration::from_secs(60);
    loop {
        // (Asked in this order: a builder gone without a start line will write none.)
        let ended = is_gone(pid);
        if let Some(t) = r.builds().iter().find(|b| b.0 == "start").map(|b| b.3) {
            assert_eq!(lock_holder(&r.cache().join("aot-builder.lock")), pid.to_string(), "the builder builds without the builder lock: {:?}", r.builds());
            std::fs::write(r.dir.join("go"), "").unwrap();
            return (since(t), true);
        }
        if ended {
            return (since(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()), false);
        }
        assert!(Instant::now() < until, "the builder neither had its turn nor gave up: {:?}", r.builds());
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Two other builders that pass the builder lock to each other every second, five times each, running once the first has it.
fn passing_the_turn(r: &Run) -> Vec<std::process::Child> {
    let spawn = || r.exit_cmd(27, 0, &[("MCL_ONCE_LOCK_TURNS", "5")]).stderr(std::process::Stdio::null()).spawn().unwrap();
    let first = spawn();
    let until = Instant::now() + Duration::from_secs(30);
    while !open_store_file(&r.cache().join("aot-builder.lock"), false).is_ok_and(|f| locked_elsewhere(&f)) {
        assert!(Instant::now() < until, "the first builder did not take the lock");
        std::thread::sleep(Duration::from_millis(5));
    }
    vec![first, spawn()]
}

/// A waiting builder's patience is with one builder that has the turn: while the turn passes from builder to builder it goes
/// on waiting, past the wait it has for one (4 s here, in ten turns of a second), and builds when the turn is free.
/// (a_request_whose_turn_did_not_come_leaves_its_record_saying_so is the other half: one holder, and it gives up.)
#[test]
fn a_waiting_builder_does_not_give_up_while_the_turn_passes_on() {
    child_or!();
    // Between two holders the lock is free for a moment, and a builder that asks for it just then has its turn early. Such a
    // run says nothing of the wait: it is made again.
    assert!((0..6).any(|_| waits_past_its_patience_with_one_builder()), "the builder's turn came early six times running");
}

/// Whether the builder had to wait longer than it does for one other builder; it must build in any case.
fn waits_past_its_patience_with_one_builder() -> bool {
    let r = Run::new("aot::once_tests::a_waiting_builder_does_not_give_up_while_the_turn_passes_on", "turns");
    let others = passing_the_turn(&r);
    r.exit(27, 0, &[("MCL_TEST_QUEUE_WAIT_MS", "4000"), ("MCL_TEST_BUILD_HOLD_FILE", r.dir.join("go").to_str().unwrap())]);
    let (waited, built) = turn_or_end(&r);
    assert!(built, "it gave up after {waited:?}, though the turn passed on: {:?}", std::fs::read_to_string(r.record(27)));
    assert!(r.wait_for("end", 1, 60), "the image was not built: {:?}", r.builds());
    for mut c in others {
        assert!(c.wait().unwrap().success());
    }
    waited > Duration::from_secs(5)
}

/// A builder that waited for its turn builds from the profile as it is then: what other runs added while it waited is in the
/// translation it makes, and in the count its record gives.
#[test]
fn a_builder_that_waited_builds_from_the_profile_as_it_is_then() {
    child_or!();
    let r = Run::new("aot::once_tests::a_builder_that_waited_builds_from_the_profile_as_it_is_then", "fresh");
    let held = hold_locks(&r, &["aot-builder.lock"]);
    r.exit(30, 0, &[("MCL_TEST_BUILD_HOLD_FILE", r.dir.join("go").to_str().unwrap())]);
    // Once its builder holds the image's record, no later exit forks another.
    let until = Instant::now() + Duration::from_secs(30);
    while !open_store_file(&r.record(30), false).is_ok_and(|f| locked_elsewhere(&f)) {
        assert!(Instant::now() < until, "no builder holds the record: {:?}", r.builds());
        std::thread::sleep(Duration::from_millis(5));
    }
    r.exit(30, 7, &[]);
    assert_eq!((r.count("start"), r.count("forked")), (0, 1), "control: one builder, waiting: {:?}", r.builds());
    drop(held);
    assert!(turn_or_end(&r).1, "it had its turn, and with it the builder lock: {:?}", r.builds());
    assert!(r.wait_for("end", 1, 60) && gone(r.pid_of("forked", 0), 30), "it built once its turn came: {:?}", r.builds());
    assert_eq!(r.translation(30).1, vec![CODE_AT, CODE_AT + 28]);
    assert_eq!(BuildRecord::parse(&std::fs::read(r.record(30)).unwrap()).map(|b| b.blocks), Some(2));
}

/// However often the turn passes on, a builder waits no longer than it may in all (6 s here; AOT_WAIT_MAX).
#[test]
fn a_waiting_builder_gives_up_in_the_end_though_the_turn_passes_on() {
    child_or!();
    // Between two holders the lock is free for a moment, and a builder that asks for it just then has its turn, and
    // rightly builds. Such a run says nothing of the wait: it is made again.
    assert!((0..6).any(|_| gives_up_unless_its_turn_comes()), "the builder's turn came six times running");
}

/// Whether the builder's turn did not come, in which case it gave up when it should.
fn gives_up_unless_its_turn_comes() -> bool {
    let r = Run::new("aot::once_tests::a_waiting_builder_gives_up_in_the_end_though_the_turn_passes_on", "turnsmax");
    let others = passing_the_turn(&r);
    r.exit(27, 0, &[("MCL_TEST_QUEUE_WAIT_MS", "4000"), ("MCL_TEST_WAIT_MAX_MS", "6000"), ("MCL_TEST_BUILD_HOLD_FILE", r.dir.join("go").to_str().unwrap())]);
    let (waited, built) = turn_or_end(&r);
    if built {
        assert!(waited < Duration::from_secs(8), "it still waited after {waited:?}: {:?}", r.builds());
        assert!(gone(r.pid_of("forked", 0), 30), "the builder did not end: {:?}", r.builds());
    } else {
        assert!(waited > Duration::from_secs(5), "it gave up after {waited:?}, as if one builder had kept the turn");
        let rec = BuildRecord::parse(&std::fs::read(r.record(27)).unwrap());
        assert!(rec.is_some_and(|b| b.state == BuildState::Dropped && b.why == "its-turn-did-not-come"), "the record says it gave up: {:?}", r.builds());
    }
    for mut c in others {
        assert!(c.wait().unwrap().success());
    }
    !built
}

/// An exit that retires its image's translation of an earlier engine's writes nothing to the program's stderr, unless it is
/// asked to say what it does (MACLATOR_STATS). Seen on file descriptor 2 of the exit itself, past what the test harness prints.
#[test]
fn retiring_an_earlier_engines_translation_is_not_said_unasked() {
    child_or!();
    let r = Run::new("aot::once_tests::retiring_an_earlier_engines_translation_is_not_said_unasked", "quiet");
    let old = r.cache().join(format!("{}.v27-9be.aot", key_of(29)));
    for (stats, said) in [(None, false), (Some("1"), true)] {
        std::fs::write(&old, b"MCLAOT04 of an earlier engine").unwrap();
        let mut c = r.exit_cmd(29, said as u64, &[("MACLATOR_AOT_SYNC", "1")]);
        c.env_remove("MACLATOR_TRACE").env_remove("MACLATOR_STATS");
        if let Some(v) = stats {
            c.env("MACLATOR_STATS", v);
        }
        let out = c.output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && !old.exists(), "the exit retired the file: {err}");
        assert_eq!(err.contains("of an earlier version"), said, "with MACLATOR_STATS {stats:?} the exit's stderr: {err}");
        assert!(said || err.is_empty(), "the exit wrote to the program's stderr: {err}");
    }
}

/// Under the floor of free space nothing is built, nor forked for; above it the next exit builds.
#[test]
fn nothing_is_built_without_room() {
    child_or!();
    let r = Run::new("aot::once_tests::nothing_is_built_without_room", "room");
    r.exit(81, 0, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_TEST_FREE_BYTES", "4096")]);
    assert_eq!(r.count("start"), 0, "a build with 4 KiB free: {:?}", r.builds());
    r.exit(81, 1, &[("MACLATOR_AOT_SYNC", "1")]);
    assert_eq!(r.count("end"), 1, "control: with room the next exit builds: {:?}", r.builds());
}

/// (1) A translation this engine can load, which the run did not load (it exited before it read the store), is not built
/// again: rebuilding would change nothing.
#[test]
fn a_translation_this_run_did_not_load_is_not_built_again() {
    child_or!();
    let r = Run::new("aot::once_tests::a_translation_this_run_did_not_load_is_not_built_again", "noload");
    r.exit(35, 0, &[("MACLATOR_AOT_SYNC", "1")]);
    assert_eq!(r.count("end"), 1, "the first exit builds: {:?}", r.builds());
    r.exit(35, 1, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_ONCE_NOLOAD", "1")]);
    r.exit(35, 2, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_ONCE_NOLOAD", "1"), ("MCL_TEST_BOOT", "a-later-boot")]);
    assert_eq!(r.count("start"), 1, "exits that did not load a loadable translation built it again: {:?}", r.builds());
}

/// (1) A translation whose header and length are sound but whose index is damaged cannot be loaded, so it is built
/// again, after the hour or in a later boot, as a torn one is.
#[test]
fn a_translation_with_a_damaged_index_is_built_again_later() {
    child_or!();
    let r = Run::new("aot::once_tests::a_translation_with_a_damaged_index_is_built_again_later", "index");
    r.exit(36, 0, &[("MACLATOR_AOT_SYNC", "1")]);
    assert_eq!(r.count("end"), 1, "the first exit builds: {:?}", r.builds());
    let file = r.cache().join(format!("{}.{}.aot", key_of(36), format_tag()));
    let mut bytes = std::fs::read(&file).unwrap();
    // The first index entry's pc (right after the 32-byte header), set outside the image.
    bytes[32..40].copy_from_slice(&1u64.to_le_bytes());
    std::fs::write(&file, &bytes).unwrap();
    r.exit(36, 1, &[("MACLATOR_AOT_SYNC", "1")]);
    assert_eq!(r.count("start"), 1, "an exit right after it found the index damaged built at once: {:?}", r.builds());
    r.exit(36, 2, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_TEST_BOOT", "a-later-boot")]);
    assert_eq!(r.count("end"), 2, "an exit in a later boot builds it again: {:?}", r.builds());
}

/// (4) A build with nothing it can read (the image's code not mapped at that exit) is deferred, not failed: an exit in
/// a later boot, with the code mapped, builds it.
#[test]
fn a_build_with_nothing_to_read_is_deferred_not_failed() {
    child_or!();
    let r = Run::new("aot::once_tests::a_build_with_nothing_to_read_is_deferred_not_failed", "unread");
    r.exit(37, 0, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_ONCE_UNMAPPED", "1")]);
    assert_eq!(r.count("end"), 1, "the build ran and published nothing: {:?}", r.builds());
    assert!(!r.cache().join(format!("{}.{}.aot", key_of(37), format_tag())).exists(), "nothing was published");
    r.exit(37, 1, &[("MACLATOR_AOT_SYNC", "1")]);
    assert_eq!(r.count("start"), 1, "the next exit, in the same boot, built at once: {:?}", r.builds());
    r.exit(37, 2, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_TEST_BOOT", "a-later-boot")]);
    assert_eq!(r.count("start"), 2, "an exit in a later boot, with the code mapped, builds it: {:?}", r.builds());
    assert!(r.cache().join(format!("{}.{}.aot", key_of(37), format_tag())).exists(), "and publishes it");
}

/// (1) A library unmapped and replaced by another at its addresses before the exit is not built: its translation would
/// be the other library's code under its UUID. The same library still in place is built (the control).
#[test]
fn a_library_replaced_at_its_addresses_is_not_built_under_its_name() {
    child_or!();
    let r = Run::new("aot::once_tests::a_library_replaced_at_its_addresses_is_not_built_under_its_name", "lib");
    let key = |tag: u8| format!("lib-{}-{:x}", hex(&[tag; 16]), LIB_AT);
    r.exit(0, 0, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_ONCE_LIB", "38"), ("MCL_ONCE_REPLACE", "1")]);
    assert!(!r.cache().join(format!("{}.{}.aot", key(38), format_tag())).exists(), "a translation was published under the replaced library's name: {:?}", r.builds());
    r.exit(0, 0, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_ONCE_LIB", "39")]);
    assert!(r.cache().join(format!("{}.{}.aot", key(39), format_tag())).exists(), "control: a library still in place is built: {:?}", r.builds());
}

/// (1) A library unloaded, and loaded again elsewhere before the exit, is built where it lives now: its stale first
/// registration does not stand in for the live copy (they share one build record).
#[test]
fn a_live_copy_of_a_library_is_built_though_a_stale_one_came_first() {
    child_or!();
    let r = Run::new("aot::once_tests::a_live_copy_of_a_library_is_built_though_a_stale_one_came_first", "relib");
    let key = |at: u64| format!("lib-{}-{:x}", hex(&[40u8; 16]), at);
    r.exit(0, 0, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_ONCE_LIB", "40"), ("MCL_ONCE_REPLACE", "1"), ("MCL_ONCE_LIB_AGAIN", "1")]);
    assert!(r.cache().join(format!("{}.{}.aot", key(LIB_AT_AGAIN), format_tag())).exists(), "the live copy was not built: {:?}", r.builds());
    assert!(!r.cache().join(format!("{}.{}.aot", key(LIB_AT), format_tag())).exists(), "and the stale one was not");
}

/// (1) A library unloaded and loaded again elsewhere, and built there: at a later exit its stale first registration,
/// which comes before the live copy, retires nothing, so the live copy's translation stays.
#[test]
fn a_stale_registration_retires_no_live_copys_translation() {
    child_or!();
    let r = Run::new("aot::once_tests::a_stale_registration_retires_no_live_copys_translation", "staleret");
    let key = |at: u64| format!("lib-{}-{:x}", hex(&[42u8; 16]), at);
    let env = [("MACLATOR_AOT_SYNC", "1"), ("MCL_ONCE_LIB", "42"), ("MCL_ONCE_REPLACE", "1"), ("MCL_ONCE_LIB_AGAIN", "1")];
    r.exit(0, 0, &env);
    let live = r.cache().join(format!("{}.{}.aot", key(LIB_AT_AGAIN), format_tag()));
    assert!(live.exists(), "control: the live copy was built: {:?}", r.builds());
    r.exit(0, 0, &env);
    assert!(live.exists(), "the live copy's translation was retired by the stale registration: {:?}", r.builds());
}

/// (3) A dead builder's temporary file may be what leaves the store without room, and only a builder used to sweep: the
/// exit sweeps it, finds room, and builds.
#[test]
fn an_exit_sweeps_a_dead_builders_file_before_it_gives_up_for_room() {
    child_or!();
    let r = Run::new("aot::once_tests::an_exit_sweeps_a_dead_builders_file_before_it_gives_up_for_room", "sweep");
    let tmp = r.cache().join(format!("{}.aot.999.tmp", key_of(93)));
    std::fs::write(&tmp, b"half a translation").unwrap();
    let old = std::time::SystemTime::now() - std::time::Duration::from_secs(AOT_TMP_STALE_S + 60);
    std::fs::File::options().write(true).open(&tmp).unwrap().set_modified(old).unwrap();
    r.exit(93, 0, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_TEST_NO_ROOM_IF", tmp.to_str().unwrap())]);
    assert!(!tmp.exists(), "the dead builder's file is still there");
    assert_eq!(r.count("end"), 1, "and the image was built: {:?}", r.builds());
}

/// (3) Room is asked about before each image: the first image's build can take the last of it, and the second is then
/// deferred, not built.
#[test]
fn room_is_asked_about_before_each_image() {
    child_or!();
    let r = Run::new("aot::once_tests::room_is_asked_about_before_each_image", "rooms");
    let first = r.cache().join(format!("{}.{}.aot", key_of(94), format_tag()));
    let second = r.cache().join(format!("{}.{}.aot", image_key("main", &uuid(95), &path_of(95), CODE_AT_SLID), format_tag()));
    r.exit(94, 0, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_ONCE_TAG2", "95"), ("MCL_TEST_NO_ROOM_IF", first.to_str().unwrap())]);
    assert!(first.exists(), "control: the first image was built: {:?}", r.builds());
    assert!(!second.exists(), "the second was built though the first took the room: {:?}", r.builds());
}

/// The report an after-exec program wrote: the store's files it had open, who held the record, and its pid.
fn exec_report(path: &std::path::Path) -> (Vec<String>, String, u32) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("no report from the program the exit exec'd ({e})"));
    let fds = text.lines().filter_map(|l| l.strip_prefix("fd ")).map(str::to_string).collect();
    let holder = text.lines().find_map(|l| l.strip_prefix("holder ")).unwrap().to_string();
    let me = text.lines().find_map(|l| l.strip_prefix("self ")).unwrap().parse().unwrap();
    (fds, holder, me)
}

/// Run one exit that execs (MCL_ONCE_EXEC) to the end of the program it exec'd, which keeps its pid; that pid.
fn exec_exit(r: &Run, tag: u8, env: &[(&str, &str)]) -> u32 {
    let child = r.exit_cmd(tag, 0, env).spawn().unwrap();
    let pid = child.id();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "the exit or the program it exec'd failed: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
    pid
}

/// Across an exec: the image the exiting program asked to build stays held by its builder (the lock is the builder's,
/// not the program's, so the exec neither carries it nor drops it), the new program is handed no file of the store, and
/// it asks for the same image no second time while its own image is asked for once. The exec is of this binary itself,
/// as the kept re-launch execs the translator; a program the kernel starts is a new image of the translator too.
#[test]
fn an_exec_hands_the_new_program_nothing_of_the_store_and_asks_once() {
    child_or!();
    const NAME: &str = "aot::once_tests::an_exec_hands_the_new_program_nothing_of_the_store_and_asks_once";
    let r = Run::new(NAME, "exec");
    // An earlier exit, so the store holds a builder lock, a queue's files and a record the exec'd program could be handed.
    r.exit(43, 0, &[("MACLATOR_AOT_SYNC", "1")]);
    assert_eq!(r.count("end"), 1, "the earlier exit built its image: {:?}", r.builds());
    let report = r.dir.join("exec-report.txt");
    let env = [("MCL_ONCE_EXEC", NAME), ("MCL_ONCE_EXEC_REPORT", report.to_str().unwrap()), ("MCL_ONCE_EXEC_TAG2", "45"), ("MCL_TEST_BUILD_DELAY_MS", "3000")];
    let pid = exec_exit(&r, 44, &env);
    let (fds, holder, me) = exec_report(&report);
    assert_eq!(me, pid, "the report is the exec'd program's, in the exit's own process");
    assert_eq!(fds, vec!["exec-canary".to_string()], "the store's files open in the program the exit exec'd (the canary, kept open on purpose, is the control)");
    let builder = r.builds().iter().find(|b| b.0 == "start" && b.2 == key_of(44)).map(|b| b.1);
    assert!(builder.is_some_and(|b| b != pid), "the image asked for before the exec was built by a builder of its own: {:?}", r.builds());
    assert_eq!(holder, builder.unwrap().to_string(), "who held the image's record while the exec'd program ran (the builder forked before the exec)");
    assert!(r.wait_for("end", 3, 60), "the builds ended within 60 s: {:?}", r.builds());
    let starts = |key: &str| r.builds().iter().filter(|b| b.0 == "start" && b.2 == key).count();
    assert_eq!(starts(&key_of(44)), 1, "builds of the image asked for before the exec and seen again after it: {:?}", r.builds());
    assert_eq!(starts(&image_key("main", &uuid(45), &path_of(45), CODE_AT_SLID)), 1, "builds of the exec'd program's own image: {:?}", r.builds());
    assert_eq!(r.count("forked"), 2, "one builder for the exit's exec and one for the exec'd program's exit: {:?}", r.builds());
}

/// A build made in the exiting process itself (MACLATOR_AOT_SYNC) lets go of every lock and file of the store before
/// the exec: the new program holds none, and its own image is built once.
#[test]
fn a_build_in_the_exiting_process_holds_nothing_across_its_exec() {
    child_or!();
    const NAME: &str = "aot::once_tests::a_build_in_the_exiting_process_holds_nothing_across_its_exec";
    let r = Run::new(NAME, "execsync");
    let report = r.dir.join("exec-report.txt");
    let env = [("MACLATOR_AOT_SYNC", "1"), ("MCL_ONCE_EXEC", NAME), ("MCL_ONCE_EXEC_REPORT", report.to_str().unwrap()), ("MCL_ONCE_EXEC_TAG2", "47")];
    let pid = exec_exit(&r, 46, &env);
    let (fds, holder, me) = exec_report(&report);
    assert_eq!(me, pid, "the report is the exec'd program's, in the exit's own process");
    assert_eq!(fds, vec!["exec-canary".to_string()], "the store's files open in the program the exit exec'd (the canary, kept open on purpose, is the control)");
    assert_eq!(holder, "none", "who held the record of the image built before the exec, after it");
    let by = |key: &str| r.builds().iter().filter(|b| b.0 == "start" && b.2 == key).map(|b| b.1).collect::<Vec<_>>();
    assert_eq!(by(&key_of(46)), vec![pid], "builds of the image built before the exec (and loaded after it): {:?}", r.builds());
    assert_eq!(by(&image_key("main", &uuid(47), &path_of(47), CODE_AT_SLID)), vec![pid], "builds of the exec'd program's own image: {:?}", r.builds());
    assert_eq!(r.count("forked"), 0, "nothing forked in-process builds");
}

/// A program that goes on after a save (a fork, an execve that failed) has no builder among its children, so a program that
/// waits for all its children does not wait for a build: with the queue full, the builders of both saves are waiting when
/// the program asks for any child, and it has none (ECHILD). Both build once the queue frees.
#[test]
fn a_program_that_goes_on_has_no_builder_among_its_children() {
    child_or!();
    let r = Run::new("aot::once_tests::a_program_that_goes_on_has_no_builder_among_its_children", "goeson");
    let held = hold_locks(&r, &FULL_QUEUE);
    let report = r.dir.join("children.txt");
    r.exit(26, 0, &[("MCL_ONCE_GOES_ON", report.to_str().unwrap())]);
    let none = format!("errno {}", libc::ECHILD);
    assert_eq!(std::fs::read_to_string(&report).unwrap(), format!("fork {none}, execve {none}"));
    assert!(r.wait_for("forked", 2, 10), "control: a builder for each save: {:?}", r.builds());
    assert_eq!(r.count("start"), 0, "control: they were waiting: {:?}", r.builds());
    drop(held);
    assert!(r.wait_for("end", 2, 60), "both images were built once the queue freed: {:?}", r.builds());
}

/// A program that ignores SIGCHLD and has another child goes on from its fork, and from an execve that fails, at once: the
/// kernel takes the engine's own short-lived child there without waking a wait for it while the other child lives.
#[test]
fn a_program_that_ignores_its_children_is_not_held_by_the_engines() {
    child_or!();
    let r = Run::new("aot::once_tests::a_program_that_ignores_its_children_is_not_held_by_the_engines", "ignores");
    let held = hold_locks(&r, &FULL_QUEUE);
    let report = r.dir.join("children.txt");
    let env = [("MCL_ONCE_GOES_ON", report.to_str().unwrap()), ("MCL_ONCE_IGNORES_SIGCHLD", "1")];
    let begun = Instant::now();
    r.exit(26, 0, &env);
    let took = begun.elapsed();
    // The other child lives for a minute: a wait that slept would have ended only with it.
    assert!(took < Duration::from_secs(30), "the program was held for {took:?}");
    assert_eq!(std::fs::read_to_string(&report).unwrap(), "fork 0, execve 0", "control: its other child was alive throughout");
    assert!(r.wait_for("forked", 2, 10), "control: a builder for each save: {:?}", r.builds());
    drop(held);
}

/// An execve that fails, and the program runs on: what it runs afterwards still reaches the profile at its next save
/// (the save before the exec spent the process's one save), and a save with nothing new since the last writes nothing
/// (the failed tries of a PATH search, and the exit after them).
#[test]
fn a_failed_exec_leaves_the_profile_to_the_next_save() {
    child_or!();
    let r = Run::new("aot::once_tests::a_failed_exec_leaves_the_profile_to_the_next_save", "execfail");
    let report = r.dir.join("exec-fail.txt");
    r.exit(48, 0, &[("MCL_ONCE_EXEC_FAIL", report.to_str().unwrap()), ("MACLATOR_NO_AOT_BUILD", "1")]);
    let text = std::fs::read_to_string(&report).unwrap();
    assert_eq!(text, format!("blocks {:x?} third-wrote false exit-wrote false", vec![CODE_AT, CODE_AT + 4]), "after the second failed exec, the third, and the exit");
}

/// One save at a time: after a failed execve a thread may ask to save while another thread's save is still building in
/// this process (MACLATOR_AOT_SYNC), where the image's lock, this process's own, would not keep a second build of the
/// image out. That save waits for the other to end, then writes what its thread ran, before the guest's exit ends the
/// process; and a fork child, where the parent's save is not under way, saves. The other save's build is held for longer
/// than the engine's own wait (SAVE_WAIT), and the waiting save is given a wait of its own here, two minutes, so how long
/// it waits is this test's to say and a loaded machine does not decide the result.
#[test]
fn a_save_asked_for_while_another_thread_saves_waits_for_the_next() {
    child_or!();
    let r = Run::new("aot::once_tests::a_save_asked_for_while_another_thread_saves_waits_for_the_next", "saverace");
    let child_store = r.dir.join("child-store");
    std::fs::create_dir_all(&child_store).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&child_store, std::fs::Permissions::from_mode(0o700)).unwrap();
    let release = r.dir.join("release-build");
    r.exit(
        49,
        0,
        &[
            ("MCL_ONCE_SAVE_RACE", "1"),
            ("MACLATOR_AOT_SYNC", "1"),
            ("MCL_TEST_BUILD_HOLD_FILE", release.to_str().unwrap()),
            ("MCL_ONCE_CHILD_STORE", child_store.to_str().unwrap()),
            ("MCL_TEST_SAVE_WAIT_MS", "120000"),
        ],
    );
    let read = |p: std::path::PathBuf| std::fs::read_to_string(p).unwrap_or_else(|_| "no-file".into());
    assert_eq!(r.count("hold-timeout"), 0, "control: the build was held until the test let it go: {:?}", r.builds());
    assert_eq!(read(r.cache().join("a-save-waited")), "true", "control: the exit's save met the other thread's under way");
    assert_eq!(r.count("start"), 1, "builds begun: {:?}", r.builds());
    let blocks: Vec<u64> = read_profile(&r.cache().join(format!("{}.profile", key_of(49)))).into_iter().collect();
    assert_eq!(blocks, vec![CODE_AT, CODE_AT + 4], "the profile after the exit: the block run after the failed execve");
    assert_eq!(read(child_store.join("child-saved")), "true", "the fork child's save");
}

/// A save that gives up waiting for another thread's (here after a test's short wait) has published what its thread ran
/// first, so the next save writes it though that thread has ended. The control: that save did give up while the other was
/// still under way.
#[test]
fn a_save_that_gives_up_waiting_leaves_its_threads_blocks_to_the_next_save() {
    child_or!();
    let r = Run::new("aot::once_tests::a_save_that_gives_up_waiting_leaves_its_threads_blocks_to_the_next_save", "savetimeout");
    let report = r.dir.join("save-timeout.txt");
    let release = r.dir.join("release-build");
    r.exit(
        50,
        0,
        &[
            ("MCL_ONCE_SAVE_TIMEOUT", report.to_str().unwrap()),
            ("MACLATOR_AOT_SYNC", "1"),
            ("MCL_TEST_BUILD_HOLD_FILE", release.to_str().unwrap()),
            ("MCL_TEST_SAVE_WAIT_MS", "300"),
        ],
    );
    let text = std::fs::read_to_string(&report).unwrap();
    assert_eq!(r.count("hold-timeout"), 0, "control: the build was held until the test let it go: {:?}", r.builds());
    assert!(text.starts_with("gave-up true "), "control: the third thread's save gave up while the other was under way: {text}");
    assert_eq!(text, "gave-up true has-block true", "its block reached the profile at the next save");
}

/// A run that changed its own code saves nothing of that image: a build reads the code from the run's memory, and would
/// publish the changed code under the image's key for every later run. Here the image's translation, made by an earlier
/// run, has no build record (as one made ahead of time with --aot has none), so a run whose translation was dropped for the
/// change would otherwise build it again and write its profile; and an image with no translation at all, changed in its
/// first run, is not built or profiled either. The controls: the first run built; the translation ran the block before
/// the change and not after.
#[test]
fn a_run_that_changed_its_code_builds_and_profiles_nothing_of_it() {
    child_or!();
    let r = Run::new("aot::once_tests::a_run_that_changed_its_code_builds_and_profiles_nothing_of_it", "changed");
    r.exit(54, 0, &[("MACLATOR_AOT_SYNC", "1")]);
    assert_eq!(r.count("end"), 1, "control: the first run built: {:?}", r.builds());
    let aot = r.cache().join(format!("{}.{}.aot", key_of(54), format_tag()));
    let profile = r.cache().join(format!("{}.profile", key_of(54)));
    let (aot_bytes, profile_bytes) = (std::fs::read(&aot).unwrap(), std::fs::read(&profile).unwrap());
    let mut records = 0;
    for e in std::fs::read_dir(r.cache()).unwrap().flatten() {
        if e.file_name().to_string_lossy().ends_with(".build") {
            std::fs::remove_file(e.path()).unwrap();
            records += 1;
        }
    }
    assert_eq!(records, 1, "control: the first run's build record was there to remove");
    let report = r.dir.join("changed.txt");
    r.exit(54, 1, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_ONCE_CHANGE_CODE", report.to_str().unwrap())]);
    assert_eq!(std::fs::read_to_string(&report).unwrap(), "before true after false", "control: the change dropped the block's translation");
    assert_eq!(r.count("start"), 1, "the changed run built the image: {:?}", r.builds());
    assert!(std::fs::read(&aot).unwrap() == aot_bytes, "the translation is the first run's");
    assert!(std::fs::read(&profile).unwrap() == profile_bytes, "the profile is the first run's");

    let r = Run::new("aot::once_tests::a_run_that_changed_its_code_builds_and_profiles_nothing_of_it", "changed-new");
    let report = r.dir.join("changed.txt");
    r.exit(55, 0, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_ONCE_CHANGE_CODE", report.to_str().unwrap())]);
    assert_eq!(std::fs::read_to_string(&report).unwrap(), "before false after false", "control: no translation was in use");
    assert_eq!(r.count("start"), 0, "an image changed in its first run was built: {:?}", r.builds());
    assert!(!r.cache().join(format!("{}.profile", key_of(55))).exists(), "an image changed in its first run was profiled");
}

/// An image whose code changes after its save chose to build it (another thread patching it while the save reads and
/// writes the store) is not built: the builder would read the changed code. The control: the same exit, unchanged, builds.
#[test]
fn an_image_changed_while_its_save_runs_is_not_built() {
    child_or!();
    let r = Run::new("aot::once_tests::an_image_changed_while_its_save_runs_is_not_built", "changedsave");
    r.exit(56, 0, &[("MACLATOR_AOT_SYNC", "1")]);
    assert_eq!(r.count("start"), 1, "control: the exit with no change built: {:?}", r.builds());
    let r = Run::new("aot::once_tests::an_image_changed_while_its_save_runs_is_not_built", "changedsave2");
    r.exit(57, 0, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_ONCE_CHANGE_BEFORE_FORK", "1")]);
    assert_eq!(r.count("start"), 0, "an image changed after its save chose it was built: {:?}", r.builds());
}

/// Every test setting an exit can read (an MCL_ name given to std::env::var or var_os in the store's code, these tests or
/// the mapping tests, whose hooks run in an exit too) is set or cleared by exit_cmd, so an exit does only what its test
/// asks, whatever the environment the tests were started in. The control: the scan finds settings it must.
#[test]
fn every_test_setting_an_exit_can_read_is_set_or_cleared_by_its_command() {
    let mut names = std::collections::BTreeSet::new();
    for text in [include_str!("aot.rs"), include_str!("volumes.rs"), include_str!("aot_once_tests.rs"), include_str!("aot_map_tests.rs")] {
        for call in ["var(\"", "var_os(\""] {
            for (i, _) in text.match_indices(call) {
                let name: String = text[i + call.len()..].chars().take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_').collect();
                if name.starts_with("MCL_") {
                    names.insert(name);
                }
            }
        }
    }
    for known in ["MCL_ONCE_TAG", "MCL_TEST_BUILD_LOG", "MCL_TEST_BUILD_HOLD_FILE", "MCL_MAP_SWAP_AFTER_CHECKS", "MCL_TEST_CS_FLAGS"] {
        assert!(names.contains(known), "control: the scan finds {known}: {names:?}");
    }
    let r = Run::new("aot::once_tests::every_test_setting_an_exit_can_read_is_set_or_cleared_by_its_command", "envscan");
    let cmd = r.exit_cmd(1, 0, &[]);
    let given: std::collections::BTreeSet<String> = cmd.get_envs().map(|(k, _)| k.to_string_lossy().into_owned()).collect();
    let missing: Vec<&String> = names.iter().filter(|n| !given.contains(*n)).collect();
    assert!(missing.is_empty(), "settings an exit can read that its command neither sets nor clears: {missing:?}");
    let unlisted: Vec<&String> = names.iter().filter(|n| !TEST_SETTINGS.contains(&n.as_str())).collect();
    assert!(unlisted.is_empty(), "settings a test's child can read that TEST_SETTINGS lacks: {unlisted:?}");
}

/// A guest thread's dup2 onto a number that is free while a save has the store's files open waits until the save has closed
/// them (the save's next open would take that number, and lose its file to the guest's call): through the whole save, up
/// to its fork of a builder; then it takes effect.
#[test]
fn a_guest_dup2_onto_a_free_number_waits_while_a_save_has_the_store_open() {
    child_or!();
    let r = Run::new("aot::once_tests::a_guest_dup2_onto_a_free_number_waits_while_a_save_has_the_store_open", "savedup2");
    let report = r.dir.join("save-dup2.txt");
    r.exit(51, 0, &[("MCL_ONCE_DUP2_DURING_SAVE", report.to_str().unwrap())]);
    let text = std::fs::read_to_string(&report).unwrap();
    let f: Vec<&str> = text.split(' ').collect();
    assert!(f.len() == 12 && f[1].parse::<i64>().is_ok_and(|t| t >= 3), "control: the dup2 was aimed at a free number: {text}");
    assert_eq!(f[11], "true", "control: the guest's dup2 came to the lock before the save went on: {text}");
    assert_eq!(f[9], "0", "control and claim: the save reached its fork, the dup2 still waiting: {text}");
    assert_eq!(f[3], "false", "the guest's dup2 waited while the save had the store open: {text}");
    assert_eq!((f[5], f[7]), (f[1], "true"), "and then took effect, /dev/null at that number: {text}");
}

/// The builder of a program with a small limit on a file's size (a shell's `ulimit -f`) builds all the same: the limit is
/// the program's, not its translation's. Where the hard limit is small too, the build fails and is put off, not given up
/// (another program may have no such limit), and the builder is not ended by SIGXFSZ.
#[test]
fn a_programs_file_size_limit_is_not_its_builders() {
    child_or!();
    let r = Run::new("aot::once_tests::a_programs_file_size_limit_is_not_its_builders", "fsize");
    // The smallest translation is larger than this (its code starts 16 KiB in); the profile and the build log are not.
    r.exit(71, 0, &[("MCL_ONCE_FSIZE", "4096 0")]);
    assert!(r.wait_for("end", 1, 60), "the soft limit alone: no build was finished: {:?}", r.builds());
    r.exit(72, 0, &[("MCL_ONCE_FSIZE", "4096 4096")]);
    assert!(r.wait_for("fail", 1, 60), "the hard limit too: the builder did not see its write fail: {:?}", r.builds());
    let record = r.cache().join(format!("{}.{}.build", identity_prefix(&key_of(72)).unwrap(), format_tag()));
    let state = || std::fs::read(&record).ok().and_then(|b| BuildRecord::parse(&b)).map(|b| b.state);
    let until = Instant::now() + Duration::from_secs(30);
    while state() == Some(BuildState::Building) && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(state(), Some(BuildState::Deferred), "and the build was not put off");
}

/// A record that is neither empty nor one of ours to read (a torn write, or an engine whose records differ) is as none: the
/// image is built, once, and has a record again.
#[test]
fn a_record_that_does_not_parse_is_as_none() {
    child_or!();
    let r = Run::new("aot::once_tests::a_record_that_does_not_parse_is_as_none", "badrec");
    use std::os::unix::fs::OpenOptionsExt;
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(r.record(73)).unwrap();
    // This engine's own record of a failed build, which would keep it from building the image, but for its checksum.
    let failed = BuildRecord { state: BuildState::Failed, engine: "engine-one".into(), base: CODE_AT, boot: "x".into(), attempts: 1, time: 1, pid: 1, blocks: 9, why: String::new() };
    f.write_all(failed.line().replace("attempts=1", "attempts=2").as_bytes()).unwrap();
    drop(f);
    for i in 0..3 {
        r.exit(73, i, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_TEST_ENGINE_ID", "engine-one")]);
    }
    assert_eq!((r.count("start"), r.count("end")), (1, 1), "builds after three exits: {:?}", r.builds());
    assert_eq!(BuildRecord::parse(&std::fs::read(r.record(73)).unwrap()).map(|b| b.state), Some(BuildState::Built), "the record");
}

/// A store removed while a builder waits for its turn: once the turn comes the builder ends, and makes no store again.
#[test]
fn a_store_removed_while_a_builder_waits_stays_removed() {
    child_or!();
    let r = Run::new("aot::once_tests::a_store_removed_while_a_builder_waits_stays_removed", "nostore");
    use std::os::unix::io::AsRawFd;
    let turn = open_store_file(&r.cache().join("aot-builder.lock"), true).unwrap();
    let mut l = whole_file_lock(libc::F_WRLCK as libc::c_short);
    assert_eq!(unsafe { libc::fcntl(turn.as_raw_fd(), libc::F_SETLK, &mut l) }, 0, "the test has the turn");
    r.exit(74, 0, &[]);
    assert!(r.wait_for("forked", 1, 30), "a builder was forked");
    let builder = r.pid_of("forked", 0);
    let queue = r.cache().join("aot-queue-0.lock");
    let until = Instant::now() + Duration::from_secs(30);
    while lock_holder(&queue) != builder.to_string() && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(lock_holder(&queue), builder.to_string(), "control: the builder waits in the queue");
    std::fs::remove_dir_all(r.cache()).unwrap();
    drop(turn);
    let ended = gone(builder, 30);
    if !ended {
        unsafe { libc::kill(builder as i32, libc::SIGKILL) };
    }
    assert!(ended, "the builder ran on without a store");
    assert!(!r.cache().exists(), "the store was made again");
}

/// A rebuild that cannot read the translation it would replace, for a reason that passes (EIO), leaves it as it is and is put
/// off: one made without it would lack the blocks only it covers.
#[test]
fn a_rebuild_that_cannot_read_the_old_translation_leaves_it() {
    child_or!();
    let r = Run::new("aot::once_tests::a_rebuild_that_cannot_read_the_old_translation_leaves_it", "eio");
    r.exit(75, 1, &[("MACLATOR_AOT_SYNC", "1")]);
    let (path, blocks) = r.translation(75);
    assert_eq!(blocks, vec![CODE_AT, CODE_AT + 4], "control: the first translation");
    let old = std::fs::read(&path).unwrap();
    std::fs::remove_file(r.cache().join(format!("{}.profile", key_of(75)))).unwrap();
    r.exit(75, 7, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_TEST_BOOT", "a-later-boot"), ("MCL_TEST_AOT_READ_ERRNO", "5")]);
    assert_eq!((r.count("start"), r.count("fail")), (2, 1), "a build was begun and failed: {:?}", r.builds());
    assert!(std::fs::read(&path).unwrap() == old, "the old translation was replaced");
    assert_eq!(BuildRecord::parse(&std::fs::read(r.record(75)).unwrap()).map(|b| b.state), Some(BuildState::Deferred), "the record");
    r.exit(75, 7, &[("MACLATOR_AOT_SYNC", "1"), ("MCL_TEST_BOOT", "a-boot-after-that")]);
    assert_eq!(r.translation(75).1, vec![CODE_AT, CODE_AT + 4, CODE_AT + 28], "control: read again, it is built upon");
}
