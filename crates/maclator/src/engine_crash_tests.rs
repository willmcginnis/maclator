//! A guest fault seen from outside: the test binary is run again for one case, the guest CPU in it executes the
//! faulting exit, and this process reads how the child ended and what it left in its store. Only what the engine had
//! before (handle_exit, the store from MACLATOR_CACHE) is used, so the same file runs against the engine as it was,
//! where the child exited with status 134 and wrote no file.

use super::*;
use std::os::unix::process::ExitStatusExt;

const NAME: &str = "engine::crash_tests::a_guest_fault_ends_the_process_by_its_signal";

/// In the child: fault as MCL_CRASH_CASE says.
fn fault_in_child(case: &str) {
    if case == "control-saves" {
        // No fault: an image whose profile a save writes, and a guest fork, which saves first.
        register_an_image_to_save();
        guest_fork_marking(&std::path::PathBuf::from(std::env::var_os("MCL_CHILD_MARKS").unwrap()).join("saves-control"));
        std::process::exit(0);
    }
    if case.ends_with("-fsize") {
        // No file may grow: the report cannot be written, and SIGXFSZ, at its default action, would end the process.
        let mut l: libc::rlimit = unsafe { std::mem::zeroed() };
        unsafe { libc::getrlimit(libc::RLIMIT_FSIZE, &mut l) };
        l.rlim_cur = 0;
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_FSIZE, &l) }, 0, "the file size limit was set");
    }
    if case.contains("-sandboxed") {
        assert!(crate::sandboxcheck::tests::apply("(version 2)(allow default)"), "the sandbox was applied");
    }
    if case.contains("-child-during") {
        starts_a_child_during_the_crash();
    }
    if case.contains("-child-held") {
        a_child_start_is_held_as_the_crash_begins();
    }
    if case.contains("-child-saves") {
        register_an_image_to_save();
        a_child_start_comes_once_the_crash_is_under_way();
    }
    if case.ends_with("-signal-held-off") {
        // The program ignores the signal it is to end by, and blocks it.
        unsafe {
            libc::signal(libc::SIGTRAP, libc::SIG_IGN);
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            libc::sigaddset(&mut set, libc::SIGTRAP);
            libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        }
    }
    if case.contains("-told-") {
        what_the_crash_reporter_would_read();
    }
    if case.contains("-exit-during") {
        an_exit_comes_once_the_crash_is_under_way();
    }
    if case.contains("-child-recheck") {
        a_child_start_is_reached_as_the_crash_begins();
    }
    if case.ends_with("-stderr-full") {
        // Fill stderr, a pipe the parent does not read, then make it blocking again: a write to it now waits forever.
        // Filled last, once the children started before the fault (the controls) have started: what their starts write
        // there (statistics, with MACLATOR_STATS set) must not wait on it.
        unsafe {
            let fl = libc::fcntl(2, libc::F_GETFL);
            libc::fcntl(2, libc::F_SETFL, fl | libc::O_NONBLOCK);
            let junk = [b'x'; 4096];
            while libc::write(2, junk.as_ptr() as *const libc::c_void, junk.len()) > 0 {}
            libc::fcntl(2, libc::F_SETFL, fl & !libc::O_NONBLOCK);
        }
    }
    if let Some(how) = case.strip_prefix("signal-") {
        a_signal_that_cannot_be_delivered(how);
    }
    let mut cpu = Cpu::new();
    let e = if case.starts_with("brk") { Exit::Brk(1) } else { Exit::Udf(0) };
    handle_exit(&mut cpu, e);
    // handle_exit came back: the fault did not end the process.
    std::process::exit(3);
}

/// A guest handler for SIGUSR1 (the guest's sigaction), that signal pending, and a stack pointer where no frame can be
/// written; then the guest runs, in the JIT's loop or the interpreter's.
fn a_signal_that_cannot_be_delivered(how: &str) {
    let action = [0x1000u64, 0x2000, 0];
    crate::signals::enter_thread();
    assert_eq!(crate::signals::sigaction(libc::SIGUSR1, action.as_ptr() as u64, 0), Ok(()), "the guest's sigaction");
    unsafe { libc::raise(libc::SIGUSR1) };
    let mut cpu = Cpu::new();
    cpu.x[31] = 0x8000;
    if how == "jit" { crate::jit::run(&mut cpu) } else { interp_loop(&mut cpu) }
}

/// The guest's fork, as a guest thread asks for it (an SVC); in the child, write what the child was given (its fd 2, its
/// SIGXFSZ action) to `mark` and end. Returns in the parent.
fn guest_fork_marking(mark_file: &std::path::Path) {
    let mut cpu = Cpu::new();
    cpu.x[16] = 2; // SYS_FORK
    crate::syscalls::handle_svc(&mut cpu);
    if cpu.x[1] != 1 {
        if cpu.cf == 0 {
            let mut st = 0;
            unsafe { libc::waitpid(cpu.x[0] as libc::pid_t, &mut st, 0) };
        }
        return;
    }
    let mark = unsafe {
        let (mut fd2, mut null): (libc::stat, libc::stat) = (std::mem::zeroed(), std::mem::zeroed());
        let devnull = libc::fstat(2, &mut fd2) == 0 && libc::stat(c"/dev/null".as_ptr(), &mut null) == 0 && fd2.st_rdev == null.st_rdev && (fd2.st_mode & libc::S_IFMT) == libc::S_IFCHR;
        let mut old: libc::sigaction = std::mem::zeroed();
        libc::sigaction(libc::SIGXFSZ, std::ptr::null(), &mut old);
        format!("fd2={} xfsz={}", if devnull { "devnull" } else { "other" }, if old.sa_sigaction == libc::SIG_IGN { "ign" } else { "dfl" })
    };
    let _ = std::fs::write(mark_file, mark);
    unsafe { libc::_exit(0) };
}

/// The guest's posix_spawn of /bin/sh, as a guest thread asks for it (an SVC): the shell writes whether its fd 2 is
/// /dev/null to `mark`. Returns once the shell has ended, or at once if the spawn failed.
fn guest_spawn_marking(mark_file: &std::path::Path) {
    let script = std::ffi::CString::new("if [ /dev/fd/2 -ef /dev/null ]; then echo fd2=devnull; else echo fd2=other; fi > \"$0\"").unwrap();
    let (sh, dash_c, mark) = (c"/bin/sh", c"-c", std::ffi::CString::new(mark_file.to_str().unwrap()).unwrap());
    let argv = [sh.as_ptr() as u64, dash_c.as_ptr() as u64, script.as_ptr() as u64, mark.as_ptr() as u64, 0];
    let envp = [0u64];
    let mut pid: libc::pid_t = 0;
    let mut cpu = Cpu::new();
    cpu.x[16] = 244; // SYS_POSIX_SPAWN
    cpu.x[0] = &mut pid as *mut libc::pid_t as u64;
    cpu.x[1] = sh.as_ptr() as u64;
    cpu.x[3] = argv.as_ptr() as u64;
    cpu.x[4] = envp.as_ptr() as u64;
    crate::syscalls::handle_svc(&mut cpu);
    if cpu.cf == 0 && pid > 0 {
        let mut st = 0;
        unsafe { libc::waitpid(pid, &mut st, 0) };
    }
}

/// Before the fault: two threads, one that forks and one that spawns, each once now (the control: a child started
/// before the crash gets this process's stderr and SIGXFSZ action), then the fault goes ahead, and each starts a child
/// again once the report file is there, while the crash path waits on its full stderr.
fn starts_a_child_during_the_crash() {
    static READY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let crash_dir = std::path::PathBuf::from(std::env::var_os("MACLATOR_CACHE").unwrap()).join("crash");
    let marks = std::path::PathBuf::from(std::env::var_os("MCL_CHILD_MARKS").unwrap());
    for how in ["fork", "spawn"] {
        let (crash_dir, marks) = (crash_dir.clone(), marks.clone());
        std::thread::spawn(move || {
            let start = |when: &str| {
                let mark = marks.join(format!("{how}-{when}"));
                if how == "fork" { guest_fork_marking(&mark) } else { guest_spawn_marking(&mark) }
            };
            start("before");
            READY.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
            let written = || std::fs::read_dir(&crash_dir).map(|r| r.flatten().any(|e| e.file_name().to_string_lossy().ends_with(".log"))).unwrap_or(false);
            while !written() && std::time::Instant::now() < end {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
            start("during");
            loop {
                std::thread::sleep(std::time::Duration::from_secs(60));
            }
        });
    }
    let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while READY.load(std::sync::atomic::Ordering::SeqCst) < 2 && std::time::Instant::now() < end {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// Before the fault: two threads begin a guest fork and a guest posix_spawn whose starts are held 300 ms
/// (TEST_CHILD_START_HOLD_MS), and the fault goes ahead once both are held (or after 20 s): the crash waits for the
/// children's starts, so each child gets this process's stderr (and the forked one its SIGXFSZ action). How many starts
/// were held goes to <MCL_CHILD_MARKS>/held.
fn a_child_start_is_held_as_the_crash_begins() {
    let marks = std::path::PathBuf::from(std::env::var_os("MCL_CHILD_MARKS").unwrap());
    super::TEST_CHILD_START_HOLD_MS.store(300, std::sync::atomic::Ordering::SeqCst);
    for how in ["fork", "spawn"] {
        let mark = marks.join(format!("{how}-held"));
        std::thread::spawn(move || {
            if how == "fork" { guest_fork_marking(&mark) } else { guest_spawn_marking(&mark) }
            loop {
                std::thread::sleep(std::time::Duration::from_secs(60));
            }
        });
    }
    let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while super::TEST_CHILD_STARTS_HELD.load(std::sync::atomic::Ordering::SeqCst) < 2 && std::time::Instant::now() < end {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let _ = std::fs::write(marks.join("held"), super::TEST_CHILD_STARTS_HELD.load(std::sync::atomic::Ordering::SeqCst).to_string());
}

/// Before the fault: a thread begins a guest fork, saves, passes park_if_crashing, and is held before its start is
/// counted until the crash has begun (TEST_HOLD_BEFORE_CHILD_START): what can stop it then is child_start's own check.
/// The fault goes ahead once it is held (or after 20 s). How many were held goes to <MCL_CHILD_MARKS>/held, and the
/// child, if it is forked, writes <MCL_CHILD_MARKS>/fork-recheck.
fn a_child_start_is_reached_as_the_crash_begins() {
    let marks = std::path::PathBuf::from(std::env::var_os("MCL_CHILD_MARKS").unwrap());
    super::TEST_HOLD_BEFORE_CHILD_START.store(true, std::sync::atomic::Ordering::SeqCst);
    let mark = marks.join("fork-recheck");
    std::thread::spawn(move || {
        guest_fork_marking(&mark);
        loop {
            std::thread::sleep(std::time::Duration::from_secs(60));
        }
    });
    let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while super::TEST_HELD_BEFORE_CHILD_START.load(std::sync::atomic::Ordering::SeqCst) < 1 && std::time::Instant::now() < end {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let _ = std::fs::write(marks.join("held"), super::TEST_HELD_BEFORE_CHILD_START.load(std::sync::atomic::Ordering::SeqCst).to_string());
}

/// An image whose profile a save writes (it has an entry point and no translation), in the store MACLATOR_CACHE names.
fn register_an_image_to_save() {
    crate::aot::register_main("/x/mcl-crash-saves", [0x5a; 16], 0x7e00_0040_0000, 0x7e00_0040_4000, vec![0x7e00_0040_0000]);
}

/// Before the fault: two threads that, once the report file is there (the crash path then waits on its full stderr),
/// ask for a guest fork and a guest execve (of a program that does not exist: it fails); each would save the profile
/// first. Each writes <MCL_CHILD_MARKS>/asking-<how> just before it asks, so a test can tell that it did.
fn a_child_start_comes_once_the_crash_is_under_way() {
    let crash_dir = std::path::PathBuf::from(std::env::var_os("MACLATOR_CACHE").unwrap()).join("crash");
    let marks = std::path::PathBuf::from(std::env::var_os("MCL_CHILD_MARKS").unwrap());
    for how in ["fork", "execve"] {
        let (crash_dir, mark, asking) = (crash_dir.clone(), marks.join("saves-during"), marks.join(format!("asking-{how}")));
        std::thread::spawn(move || {
            let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
            let written = || std::fs::read_dir(&crash_dir).map(|r| r.flatten().any(|e| e.file_name().to_string_lossy().ends_with(".log"))).unwrap_or(false);
            while !written() && std::time::Instant::now() < end {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
            let _ = std::fs::write(&asking, "");
            if how == "fork" {
                guest_fork_marking(&mark);
            } else {
                let missing = std::ffi::CString::new(crash_dir.join("no-such-program").to_str().unwrap()).unwrap();
                let (argv, envp) = ([missing.as_ptr() as u64, 0u64], [0u64]);
                let mut cpu = Cpu::new();
                cpu.x[16] = 59; // SYS_EXECVE
                cpu.x[0] = missing.as_ptr() as u64;
                cpu.x[1] = argv.as_ptr() as u64;
                cpu.x[2] = envp.as_ptr() as u64;
                crate::syscalls::handle_svc(&mut cpu);
            }
            loop {
                std::thread::sleep(std::time::Duration::from_secs(60));
            }
        });
    }
}

/// The message in this image's __DATA,__crash_info section, found as the crash reporter finds it (by the section's name, not by
/// the static): None without one.
fn crash_reporters_message() -> Option<String> {
    extern "C" {
        static _mh_execute_header: u8;
        fn getsectiondata(mh: *const u8, seg: *const libc::c_char, sect: *const libc::c_char, size: *mut libc::c_ulong) -> *const u64;
    }
    let mut size: libc::c_ulong = 0;
    unsafe {
        let at = getsectiondata(std::ptr::addr_of!(_mh_execute_header), c"__DATA".as_ptr(), c"__crash_info".as_ptr(), &mut size);
        assert!(!at.is_null() && size == 64 && at.read_volatile() == 5, "this image has one structure of version 5 there ({size} bytes)");
        let message = at.add(1).read_volatile() as *const libc::c_char;
        (!message.is_null()).then(|| std::ffi::CStr::from_ptr(message).to_string_lossy().into_owned())
    }
}

/// Before the fault: nothing is there yet; then a thread that writes what is there, once it is, to
/// <MCL_CHILD_MARKS>/told while the crash path waits on its full stderr.
fn what_the_crash_reporter_would_read() {
    let mark = std::path::PathBuf::from(std::env::var_os("MCL_CHILD_MARKS").unwrap()).join("told");
    assert_eq!(crash_reporters_message(), None, "control: nothing is said before a crash");
    std::thread::spawn(move || {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while std::time::Instant::now() < end {
            if let Some(m) = crash_reporters_message() {
                let _ = std::fs::write(&mark, m);
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
}

/// Before the fault: a thread that, once the report file is there (the crash path then waits on its full stderr), asks for
/// the guest's exit with status 0, having written <MCL_CHILD_MARKS>/asking-exit.
fn an_exit_comes_once_the_crash_is_under_way() {
    let crash_dir = std::path::PathBuf::from(std::env::var_os("MACLATOR_CACHE").unwrap()).join("crash");
    let asking = std::path::PathBuf::from(std::env::var_os("MCL_CHILD_MARKS").unwrap()).join("asking-exit");
    std::thread::spawn(move || {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
        let written = || std::fs::read_dir(&crash_dir).map(|r| r.flatten().any(|e| e.file_name().to_string_lossy().ends_with(".log"))).unwrap_or(false);
        while !written() && std::time::Instant::now() < end {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let _ = std::fs::write(&asking, "");
        let mut cpu = Cpu::new();
        cpu.x[16] = 1; // SYS_EXIT
        crate::syscalls::handle_svc(&mut cpu);
    });
}

struct Store(std::path::PathBuf);

impl Drop for Store {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(case: &str) -> (std::process::Output, Store) {
    let d = std::env::temp_dir().join(format!("mcl-crash-{case}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let store = d.join("cache");
    std::fs::create_dir_all(&store).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&store, std::fs::Permissions::from_mode(0o700)).unwrap();
    if case.ends_with("-sandboxed") {
        // The crash directory made already, as a sandboxed process would not make it: what keeps it from writing a
        // report is then its own choice, not a directory it could not create.
        std::fs::create_dir(store.join("crash")).unwrap();
        std::fs::set_permissions(store.join("crash"), std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", NAME, "--test-threads=1", "--nocapture"])
        .env("MCL_CRASH_CASE", case)
        .env("MACLATOR_CACHE", &store)
        .output()
        .unwrap();
    (out, Store(d))
}

fn reports(store: &Store) -> Vec<(String, String, u32)> {
    let dir = store.0.join("cache").join("crash");
    let Ok(rd) = std::fs::read_dir(&dir) else { return vec![] };
    let mut v: Vec<_> = rd
        .flatten()
        .map(|e| {
            use std::os::unix::fs::PermissionsExt;
            let mode = e.metadata().map(|m| m.permissions().mode() & 0o777).unwrap_or(0);
            (e.file_name().to_string_lossy().into_owned(), std::fs::read_to_string(e.path()).unwrap_or_default(), mode)
        })
        .collect();
    v.sort();
    v
}

#[test]
fn a_guest_fault_ends_the_process_by_its_signal() {
    if let Ok(case) = std::env::var("MCL_CRASH_CASE") {
        fault_in_child(&case);
        return;
    }
    for (case, sig, what) in [("brk", libc::SIGTRAP, "guest executed BRK #0x1 (trap)"), ("udf", libc::SIGILL, "guest executed undefined instruction 0x00000000")] {
        let (out, store) = run(case);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.signal(), Some(sig), "{case}: the child ended {}, not by signal {sig}: {stderr}", out.status);
        assert!(stderr.contains(&format!("maclator: {what}")), "{case}: stderr says what happened as before: {stderr}");
        let r = reports(&store);
        assert_eq!(r.len(), 1, "{case}: one report file: {r:?}");
        let (name, text, mode) = &r[0];
        assert!(name.starts_with("crash-") && name.ends_with(".log"), "{case}: {name}");
        assert_eq!(*mode, 0o600, "{case}: the report is the user's alone");
        assert!(text.starts_with("maclator crash report\n"), "{case}: {text}");
        assert!(text.contains(&format!("\nreason: {what}\n")) && text.contains(&format!("\nsignal: {} ({sig})\n", if sig == libc::SIGTRAP { "SIGTRAP" } else { "SIGILL" })), "{case}: {text}");
        assert!(text.contains(&format!("maclator: {what}")), "{case}: and the text stderr got: {text}");
    }
    // A signal that cannot be delivered: natively the process ends by SIGILL (xnu's sendsig), in either loop.
    for case in ["signal-jit", "signal-interp"] {
        let (out, store) = run(case);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.signal(), Some(libc::SIGILL), "{case}: the child ended {}: {stderr}", out.status);
        let r = reports(&store);
        assert_eq!(r.len(), 1, "{case}: one report file: {r:?}");
        assert!(r[0].1.contains(&format!("\nreason: guest signal delivery failed: errno {}\n", libc::EFAULT)), "{case}: {}", r[0].1);
    }
    // A process that may not grow a file writes no report and still ends by its signal, not by SIGXFSZ.
    let (out, store) = run("brk-fsize");
    assert_eq!(out.status.signal(), Some(libc::SIGTRAP), "no file may grow: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
    assert_eq!(reports(&store), vec![], "no report, nor an empty file left behind");
    // A process that ignores and blocks that signal ends by it all the same, not with an exit status.
    let (out, _store) = run("brk-signal-held-off");
    assert_eq!(out.status.signal(), Some(libc::SIGTRAP), "the signal ignored and blocked: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
    // A sandboxed process leaves the store alone, and still ends by its signal.
    let (out, store) = run("brk-sandboxed");
    assert_eq!(out.status.signal(), Some(libc::SIGTRAP), "sandboxed: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
    assert_eq!(reports(&store), vec![], "sandboxed: no report file");
}

const FULL: &str = "engine::crash_tests::a_guest_fault_ends_by_its_signal_though_stderr_is_full";

/// stderr a full pipe its reader does not read (a parent that reads only after waitpid): the report still goes to the
/// file, and the process still ends by its signal, not blocked in the write.
#[test]
fn a_guest_fault_ends_by_its_signal_though_stderr_is_full() {
    if let Ok(case) = std::env::var("MCL_CRASH_CASE") {
        fault_in_child(&case);
        return;
    }
    let d = std::env::temp_dir().join(format!("mcl-crash-full-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let store = d.join("cache");
    std::fs::create_dir_all(&store).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&store, std::fs::Permissions::from_mode(0o700)).unwrap();
    let guard = Store(d);
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", FULL, "--test-threads=1", "--nocapture"])
        .env("MCL_CRASH_CASE", "brk-stderr-full")
        .env("MACLATOR_CACHE", &store)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let end = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break Some(st);
        }
        if std::time::Instant::now() >= end {
            break None;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    if status.is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    assert_eq!(status.and_then(|s| s.signal()), Some(libc::SIGTRAP), "the child, its stderr full: {status:?} (None: still blocked after 30 s)");
    assert_eq!(reports(&guard).len(), 1, "and its report is in the file");
}

const DURING: &str = "engine::crash_tests::no_child_is_started_once_the_process_is_ending_for_a_crash";

/// Natively a fault ends the process at once, and no other thread of it starts a child afterwards. Here the end takes a
/// moment (a full stderr is waited for up to 2 s): a child another guest thread starts in it would get /dev/null as its
/// stderr and SIGXFSZ ignored. It is not started, and the process still ends by its signal.
#[test]
fn no_child_is_started_once_the_process_is_ending_for_a_crash() {
    if let Ok(case) = std::env::var("MCL_CRASH_CASE") {
        fault_in_child(&case);
        return;
    }
    let d = std::env::temp_dir().join(format!("mcl-crash-during-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let store = d.join("cache");
    let marks = d.join("marks");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::create_dir_all(&marks).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&store, std::fs::Permissions::from_mode(0o700)).unwrap();
    let _guard = Store(d);
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", DURING, "--test-threads=1", "--nocapture"])
        .env("MCL_CRASH_CASE", "brk-child-during-stderr-full")
        .env("MACLATOR_CACHE", &store)
        .env("MCL_CHILD_MARKS", &marks)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let end = std::time::Instant::now() + std::time::Duration::from_secs(40);
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break Some(st);
        }
        if std::time::Instant::now() >= end {
            break None;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    if status.is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    // A shell started during the crash outlives the process: give it a moment to write.
    std::thread::sleep(std::time::Duration::from_millis(500));
    let mark = |n: &str| std::fs::read_to_string(marks.join(n)).ok().map(|t| t.trim_end().to_string());
    assert_eq!(mark("fork-before").as_deref(), Some("fd2=other xfsz=dfl"), "control: a child forked before the crash, with this process's stderr and SIGXFSZ action");
    assert_eq!(mark("spawn-before").as_deref(), Some("fd2=other"), "control: a child spawned before the crash, with this process's stderr");
    assert_eq!(status.and_then(|s| s.signal()), Some(libc::SIGTRAP), "the process: {status:?} (None: still running after 40 s)");
    assert_eq!(mark("fork-during"), None, "a child was forked while the process was ending for a crash");
    assert_eq!(mark("spawn-during"), None, "a child was spawned while the process was ending for a crash");
}

const HELD: &str = "engine::crash_tests::a_child_whose_start_began_before_the_crash_gets_the_processs_stderr";

/// A child another guest thread had begun to start when the crash began is waited for (at most a second): it is started
/// with this process's stderr and SIGXFSZ action, not with what the crash then sets up for itself.
#[test]
fn a_child_whose_start_began_before_the_crash_gets_the_processs_stderr() {
    if let Ok(case) = std::env::var("MCL_CRASH_CASE") {
        fault_in_child(&case);
        return;
    }
    let d = std::env::temp_dir().join(format!("mcl-crash-held-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let store = d.join("cache");
    let marks = d.join("marks");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::create_dir_all(&marks).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&store, std::fs::Permissions::from_mode(0o700)).unwrap();
    let _guard = Store(d);
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", HELD, "--test-threads=1", "--nocapture"])
        .env("MCL_CRASH_CASE", "brk-child-held")
        .env("MACLATOR_CACHE", &store)
        .env("MCL_CHILD_MARKS", &marks)
        .output()
        .unwrap();
    // The spawned shell outlives the process: give it a moment to write.
    let end = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !marks.join("spawn-held").exists() && std::time::Instant::now() < end {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let mark = |n: &str| std::fs::read_to_string(marks.join(n)).ok().map(|t| t.trim_end().to_string());
    assert_eq!(out.status.signal(), Some(libc::SIGTRAP), "the process: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
    assert_eq!(mark("held").as_deref(), Some("2"), "starts held as the crash began (a fork and a spawn)");
    assert_eq!(mark("fork-held").as_deref(), Some("fd2=other xfsz=dfl"), "the forked child whose start began before the crash");
    assert_eq!(mark("spawn-held").as_deref(), Some("fd2=other"), "the spawned child whose start began before the crash");
}

const RECHECK: &str = "engine::crash_tests::a_crash_that_begins_after_a_childs_save_still_stops_its_start";

/// A thread that has saved for a child's start and passed park_if_crashing when a crash begins: child_start's own check
/// stops it, so the child is not started (it would get /dev/null as its stderr and SIGXFSZ ignored), and the process
/// ends by its signal.
#[test]
fn a_crash_that_begins_after_a_childs_save_still_stops_its_start() {
    if let Ok(case) = std::env::var("MCL_CRASH_CASE") {
        fault_in_child(&case);
        return;
    }
    let d = std::env::temp_dir().join(format!("mcl-crash-recheck-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let (store, marks) = (d.join("cache"), d.join("marks"));
    std::fs::create_dir_all(&store).unwrap();
    std::fs::create_dir_all(&marks).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&store, std::fs::Permissions::from_mode(0o700)).unwrap();
    let _guard = Store(d);
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", RECHECK, "--test-threads=1", "--nocapture"])
        .env("MCL_CRASH_CASE", "brk-child-recheck-stderr-full")
        .env("MACLATOR_CACHE", &store)
        .env("MCL_CHILD_MARKS", &marks)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let end = std::time::Instant::now() + std::time::Duration::from_secs(40);
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break Some(st);
        }
        if std::time::Instant::now() >= end {
            break None;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    if status.is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    // A child forked in the crash would outlive the process: give it a moment to write.
    std::thread::sleep(std::time::Duration::from_millis(500));
    let mark = |n: &str| std::fs::read_to_string(marks.join(n)).ok().map(|t| t.trim_end().to_string());
    assert_eq!(mark("held").as_deref(), Some("1"), "control: the start was held before it was counted as the crash began");
    assert_eq!(status.and_then(|s| s.signal()), Some(libc::SIGTRAP), "the process: {status:?} (None: still running after 40 s)");
    assert_eq!(mark("fork-recheck"), None, "a child was forked after its start was asked for as the crash began");
}

const SAVES: &str = "engine::crash_tests::a_child_start_once_the_crash_is_under_way_saves_nothing";

/// A guest fork or execve asked for once this process is already ending for a crash saves nothing (a process ended by its
/// fault natively runs nothing more): the profile their save writes is not written. Control: a fork with no crash
/// writes it.
#[test]
fn a_child_start_once_the_crash_is_under_way_saves_nothing() {
    if let Ok(case) = std::env::var("MCL_CRASH_CASE") {
        fault_in_child(&case);
        return;
    }
    let run = |case: &str| {
        let d = std::env::temp_dir().join(format!("mcl-crash-saves-{case}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let (store, marks) = (d.join("cache"), d.join("marks"));
        std::fs::create_dir_all(&store).unwrap();
        std::fs::create_dir_all(&marks).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&store, std::fs::Permissions::from_mode(0o700)).unwrap();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", SAVES, "--test-threads=1", "--nocapture"])
            .env("MCL_CRASH_CASE", case)
            .env("MACLATOR_CACHE", &store)
            .env("MCL_CHILD_MARKS", &marks)
            .env("MACLATOR_NO_AOT_BUILD", "1")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let end = std::time::Instant::now() + std::time::Duration::from_secs(40);
        let status = loop {
            if let Some(st) = child.try_wait().unwrap() {
                break Some(st);
            }
            if std::time::Instant::now() >= end {
                break None;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        };
        if status.is_none() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let profiles = std::fs::read_dir(&store).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".profile")).count();
        let mut marks_seen: Vec<String> = std::fs::read_dir(&marks).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        marks_seen.sort();
        (status, profiles, marks_seen, Store(d))
    };
    let (status, profiles, marks, _g) = run("control-saves");
    assert_eq!(status.and_then(|s| s.code()), Some(0), "control: {status:?}");
    assert_eq!((profiles, marks), (1, vec!["saves-control".to_string()]), "control: a guest fork with no crash saves the profile and forks");
    let (status, profiles, marks, _g) = run("brk-child-saves-stderr-full");
    assert_eq!(status.and_then(|s| s.signal()), Some(libc::SIGTRAP), "the process: {status:?} (None: still running after 40 s)");
    // Both asked (their marks; else the case passed without its threads reaching the arms), and neither saved nor forked.
    assert_eq!((profiles, marks), (0, vec!["asking-execve".to_string(), "asking-fork".to_string()]), "a fork or execve asked for during the crash saved a profile, or forked");
}

const TOSTOP: &str = "engine::crash_tests::a_guest_fault_in_a_background_job_reports_to_its_terminal_and_ends_by_its_signal";

/// _IO('t', 97): make the terminal the caller's session's own.
const TIOCSCTTY: libc::c_ulong = 0x2000_7461;

/// In the child, a session of its own on the terminal `tty` with tostop set: fault in a background job of that terminal
/// (a process group of its own, whose parent, this process, keeps the group from being orphaned), wait for it, and write
/// how it ended to `out`: "signal <n>", "stopped <n>" (then it is killed), "exit <n>" or "timeout".
fn background_job_in_child(tty: &str, out: &str) {
    let how = unsafe {
        assert!(libc::setsid() > 0, "a session of its own");
        let path = std::ffi::CString::new(tty).unwrap();
        let fd = libc::open(path.as_ptr(), libc::O_RDWR);
        assert!(fd >= 0, "the terminal opens");
        assert_eq!(libc::ioctl(fd, TIOCSCTTY, 0), 0, "the terminal is the session's");
        let mut t: libc::termios = std::mem::zeroed();
        assert_eq!(libc::tcgetattr(fd, &mut t), 0);
        t.c_lflag |= libc::TOSTOP;
        assert_eq!(libc::tcsetattr(fd, libc::TCSANOW, &t), 0, "tostop set");
        let pid = crate::forksafe::fork();
        if pid == 0 {
            libc::setpgid(0, 0);
            libc::dup2(fd, 2);
            // SIGTTOU at its default and unblocked, whatever the runner of this test left it at: what keeps the job from
            // being stopped must be the fix, not an inherited ignore or mask.
            libc::signal(libc::SIGTTOU, libc::SIG_DFL);
            let mut ttou: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut ttou);
            libc::sigaddset(&mut ttou, libc::SIGTTOU);
            libc::pthread_sigmask(libc::SIG_UNBLOCK, &ttou, std::ptr::null_mut());
            let mut cpu = Cpu::new();
            handle_exit(&mut cpu, Exit::Brk(1));
            libc::_exit(3);
        }
        assert!(pid > 0, "the job was forked");
        libc::setpgid(pid, pid);
        let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
        let mut st = 0;
        let how = loop {
            if libc::waitpid(pid, &mut st, libc::WNOHANG | libc::WUNTRACED) == pid {
                break if libc::WIFSTOPPED(st) {
                    format!("stopped {}", libc::WSTOPSIG(st))
                } else if libc::WIFSIGNALED(st) {
                    format!("signal {}", libc::WTERMSIG(st))
                } else {
                    format!("exit {}", libc::WEXITSTATUS(st))
                };
            }
            if std::time::Instant::now() >= end {
                break "timeout".to_string();
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        if how.starts_with("stopped") || how == "timeout" {
            libc::kill(pid, libc::SIGKILL);
            libc::waitpid(pid, &mut st, 0);
        }
        how
    };
    std::fs::write(out, how).unwrap();
    std::process::exit(0);
}

/// A background job whose terminal has `stty tostop` set is stopped by SIGTTOU when it writes there. The crash report's
/// write to stderr must not stop the faulting process (every thread, the deadline's included): the report reaches the
/// terminal and the process ends by its signal.
#[test]
fn a_guest_fault_in_a_background_job_reports_to_its_terminal_and_ends_by_its_signal() {
    if let (Ok(tty), Ok(out)) = (std::env::var("MCL_TOSTOP_TTY"), std::env::var("MCL_TOSTOP_OUT")) {
        background_job_in_child(&tty, &out);
        return;
    }
    let (m, tty) = unsafe {
        let m = libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY);
        assert!(m >= 0 && libc::grantpt(m) == 0 && libc::unlockpt(m) == 0, "a pseudo-terminal");
        (m, std::ffi::CStr::from_ptr(libc::ptsname(m)).to_string_lossy().into_owned())
    };
    let d = std::env::temp_dir().join(format!("mcl-crash-tostop-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let store = d.join("cache");
    std::fs::create_dir_all(&store).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&store, std::fs::Permissions::from_mode(0o700)).unwrap();
    let _guard = Store(d.clone());
    let out = d.join("how");
    // Read the terminal while the job runs: what it holds is dropped when the last of its users closes it.
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let seen = done.clone();
    let reader = std::thread::spawn(move || {
        let mut text = Vec::new();
        let mut b = [0u8; 4096];
        loop {
            let mut p = libc::pollfd { fd: m, events: libc::POLLIN, revents: 0 };
            if unsafe { libc::poll(&mut p, 1, 100) } > 0 {
                let k = unsafe { libc::read(m, b.as_mut_ptr() as *mut libc::c_void, b.len()) };
                if k <= 0 {
                    break;
                }
                text.extend_from_slice(&b[..k as usize]);
            } else if seen.load(std::sync::atomic::Ordering::SeqCst) {
                break;
            }
        }
        text
    });
    let st = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", TOSTOP, "--test-threads=1", "--nocapture"])
        .env("MCL_TOSTOP_TTY", &tty)
        .env("MCL_TOSTOP_OUT", &out)
        .env("MACLATOR_CACHE", &store)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .unwrap();
    done.store(true, std::sync::atomic::Ordering::SeqCst);
    let text = reader.join().unwrap();
    unsafe { libc::close(m) };
    let text = String::from_utf8_lossy(&text);
    let how = std::fs::read_to_string(&out).unwrap_or_default();
    assert!(st.success(), "the session's leader: {st}");
    assert_eq!(how, format!("signal {}", libc::SIGTRAP), "the background job (SIGTTOU is {}): what reached the terminal: {text:?}", libc::SIGTTOU);
    assert!(text.contains("maclator: guest executed BRK #0x1 (trap)"), "the report did not reach the terminal: {text:?}");
}

const EXITS: &str = "engine::crash_tests::an_exit_asked_for_during_a_crash_does_not_hide_it";

/// A guest exit(0) on another thread while this process is ending for a crash (its stderr full, so the end takes a moment):
/// natively the fault ends the process at once, so it still ends by the crash's signal, not with that status.
#[test]
fn an_exit_asked_for_during_a_crash_does_not_hide_it() {
    if let Ok(case) = std::env::var("MCL_CRASH_CASE") {
        fault_in_child(&case);
        return;
    }
    let d = std::env::temp_dir().join(format!("mcl-crash-exits-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let (store, marks) = (d.join("cache"), d.join("marks"));
    std::fs::create_dir_all(&store).unwrap();
    std::fs::create_dir_all(&marks).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&store, std::fs::Permissions::from_mode(0o700)).unwrap();
    let _guard = Store(d);
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", EXITS, "--test-threads=1", "--nocapture"])
        .env("MCL_CRASH_CASE", "brk-exit-during-stderr-full")
        .env("MACLATOR_CACHE", &store)
        .env("MCL_CHILD_MARKS", &marks)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let end = std::time::Instant::now() + std::time::Duration::from_secs(40);
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break Some(st);
        }
        if std::time::Instant::now() >= end {
            break None;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    if status.is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    assert!(marks.join("asking-exit").exists(), "control: the exit was asked for before the process ended: {status:?}");
    assert_eq!(status.and_then(|s| s.signal()), Some(libc::SIGTRAP), "the process: {status:?} (None: still running after 40 s)");
}

const TOLD: &str = "engine::crash_tests::a_sandboxed_programs_fault_is_told_to_the_crash_reporter";

/// A sandboxed program writes no report file, and a daemon's stderr is /dev/null: what stopped it, and where, is left where
/// macOS's own crash report takes it from.
#[test]
fn a_sandboxed_programs_fault_is_told_to_the_crash_reporter() {
    if let Ok(case) = std::env::var("MCL_CRASH_CASE") {
        fault_in_child(&case);
        return;
    }
    let d = std::env::temp_dir().join(format!("mcl-crash-told-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let (store, marks) = (d.join("cache"), d.join("marks"));
    std::fs::create_dir_all(&store).unwrap();
    std::fs::create_dir_all(&marks).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&store, std::fs::Permissions::from_mode(0o700)).unwrap();
    let guard = Store(d);
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", TOLD, "--test-threads=1", "--nocapture"])
        .env("MCL_CRASH_CASE", "brk-told-sandboxed-stderr-full")
        .env("MACLATOR_CACHE", &store)
        .env("MCL_CHILD_MARKS", &marks)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let end = std::time::Instant::now() + std::time::Duration::from_secs(40);
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break Some(st);
        }
        if std::time::Instant::now() >= end {
            break None;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    if status.is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    assert_eq!(status.and_then(|s| s.signal()), Some(libc::SIGTRAP), "the process: {status:?} (None: still running after 40 s)");
    assert_eq!(reports(&guard), vec![], "control: a sandboxed process writes no report file");
    let told = std::fs::read_to_string(marks.join("told")).unwrap_or_default();
    assert!(told.starts_with("maclator: guest executed BRK #0x1 (trap)\n  at pc 0x0 "), "what the crash reporter would read: {told:?}");
}
