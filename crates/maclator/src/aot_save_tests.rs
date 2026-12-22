//! What a save writes and when: each test runs its body in a process of its own (this test binary run again for the test
//! alone), since the store and the settings are read from the environment and a process has one record of what it saved.

use super::*;

const AT: u64 = 0x5_0000_0000;
/// The image's length: room for this many blocks of one instruction.
const BLOCKS: u64 = 1 << 14;
const ROLE: &str = "MCL_SAVE_ROLE";

/// Run `body` in the child this test starts of itself, in an empty store with builds off; the child's failed check fails the
/// test, and the child says it ran, as libtest exits 0 having run nothing if the name stops matching.
fn in_a_process_of_its_own(test: &str, body: impl FnOnce(&std::path::Path)) {
    if std::env::var_os(ROLE).is_some() {
        let store = std::path::PathBuf::from(std::env::var_os("MACLATOR_CACHE").unwrap());
        body(&store);
        std::fs::write(std::env::var_os(ROLE).unwrap(), b"ran").unwrap();
        return;
    }
    let d = std::env::temp_dir().join(format!("mcl-save-{}-{:x}", std::process::id(), std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos()));
    let (store, marker) = (d.join("store"), d.join("ran"));
    std::fs::create_dir_all(&store).unwrap();
    std::fs::set_permissions(&store, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
    let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
    for name in once_tests::TEST_SETTINGS {
        cmd.env_remove(name);
    }
    let out = cmd.args(["--exact", test, "--test-threads=1", "--nocapture"]).env(ROLE, &marker).env("MACLATOR_CACHE", &store).env("MACLATOR_NO_AOT_BUILD", "1").output().unwrap();
    let ran = std::fs::read(&marker).ok();
    std::fs::remove_dir_all(&d).ok();
    assert!(out.status.success(), "the child: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
    assert_eq!(ran.as_deref(), Some(&b"ran"[..]), "the child ran its checks");
}

/// Register the image; its profile's path.
fn image(store: &std::path::Path) -> std::path::PathBuf {
    register_main("/x/save", [0x5a; 16], AT, AT + 4 * BLOCKS, vec![]);
    store.join(format!("{}.profile", image_key("main", &[0x5a; 16], "/x/save", AT)))
}

/// Note the blocks `from..to` of the image.
fn ran(blocks: std::ops::Range<u64>) {
    blocks.for_each(|i| note_translated(AT + 4 * i));
}

#[test]
fn a_profile_is_replaced_whole_never_written_over() {
    in_a_process_of_its_own("aot::save_tests::a_profile_is_replaced_whole_never_written_over", |store| {
        let profile = image(store);
        ran(0..3);
        save_profile();
        // A reader that has the profile open as another save comes.
        let mut before = std::fs::File::open(&profile).unwrap();
        exec_failed();
        ran(3..5);
        save_profile();
        let mut read = Vec::new();
        before.read_to_end(&mut read).unwrap();
        assert_eq!(read.len(), 3 * 8, "the profile a reader had open was written over");
        assert_eq!(read_profile(&profile).len(), 5, "control: the second save was made");
        let left: Vec<_> = std::fs::read_dir(store).unwrap().flatten().map(|e| e.file_name()).filter(|n| n.to_string_lossy().ends_with(".tmp")).collect();
        assert!(left.is_empty(), "temporary files left in the store: {left:?}");
    });
}

#[test]
fn a_save_whose_write_failed_is_made_again() {
    in_a_process_of_its_own("aot::save_tests::a_save_whose_write_failed_is_made_again", |store| {
        let profile = image(store);
        // A directory in the place of its temporary file: the write fails, and the store is otherwise well.
        let blocked = profile.with_extension(format!("profile.{}.tmp", std::process::id()));
        std::fs::create_dir(&blocked).unwrap();
        ran(0..3);
        save_profile();
        assert!(blocked.is_dir() && !profile.exists(), "control: the write failed");
        std::fs::remove_dir(&blocked).unwrap();
        exec_failed();
        save_profile_and_go_on();
        assert!(!profile.exists(), "a program that goes on tried again with nothing new");
        exec_failed();
        save_profile();
        assert_eq!(read_profile(&profile).len(), 3, "with nothing new run since, the failed write was taken for a save");
        // Control: with it written and nothing new since, a save writes nothing.
        std::fs::remove_file(&profile).unwrap();
        exec_failed();
        save_profile();
        assert!(!profile.exists(), "control: a save with nothing new wrote again");
    });
}

#[test]
fn both_sides_of_a_fork_save_what_they_run_after_it() {
    in_a_process_of_its_own("aot::save_tests::both_sides_of_a_fork_save_what_they_run_after_it", |store| {
        let profile = image(store);
        let saved = || read_profile(&profile).len() as u64;
        // The guest's fork, its child saving after it ran `blocks`; how many blocks the profile then holds.
        let fork = |blocks: std::ops::Range<u64>| {
            let mut cpu = maclator_core::cpu::Cpu::new();
            cpu.x[16] = 2; // SYS_FORK
            crate::syscalls::handle_svc(&mut cpu);
            if cpu.x[1] == 1 {
                ran(blocks);
                save_profile();
                unsafe { libc::_exit(0) };
            }
            assert!(cpu.cf == 0, "the fork");
            let mut st = 0;
            assert_eq!(unsafe { libc::waitpid(cpu.x[0] as libc::pid_t, &mut st, 0) }, cpu.x[0] as libc::pid_t);
            assert_eq!(st, 0, "the child");
            saved()
        };
        let many = AFTER_FORK_MIN;
        ran(0..1);
        assert_eq!(fork(1..2), 1, "a child that ran a block or two saves nothing: it costs more than it spares");
        assert_eq!(fork(100..100 + many), 1 + many, "the child's blocks are saved at its end");
        ran(5000..5000 + many);
        save_profile();
        assert_eq!(saved(), 1 + 2 * many, "the parent's blocks since its fork are saved at its end, beside the child's");
        // A store that cannot be written: one save tries, and the forks after it, with little new, do not try again.
        std::fs::remove_file(&profile).unwrap();
        let blocked = profile.with_extension(format!("profile.{}.tmp", std::process::id()));
        std::fs::create_dir(&blocked).unwrap();
        exec_failed();
        ran(8000..8000 + many);
        save_profile();
        assert!(blocked.is_dir() && !profile.exists(), "control: the write failed");
        std::fs::remove_dir(&blocked).unwrap();
        assert_eq!(fork(8000 + many..8002 + many), 0, "a fork after a failed save tried again with nothing much new");
    });
}

#[test]
fn a_spawn_that_replaces_the_process_saves_first() {
    in_a_process_of_its_own("aot::save_tests::a_spawn_that_replaces_the_process_saves_first", |store| {
        let profile = image(store);
        ran(0..3);
        let spawn = |flags: libc::c_short| {
            let missing = std::ffi::CString::new(store.join("no-such-program").to_str().unwrap()).unwrap();
            let (argv, envp) = ([missing.as_ptr() as u64, 0], [0u64]);
            let mut attr: libc::posix_spawnattr_t = std::ptr::null_mut();
            unsafe {
                assert_eq!(libc::posix_spawnattr_init(&mut attr), 0);
                assert_eq!(libc::posix_spawnattr_setflags(&mut attr, flags), 0);
            }
            let mut adesc = [0u64; 32];
            (adesc[0], adesc[1]) = (256, attr as u64);
            let mut cpu = maclator_core::cpu::Cpu::new();
            cpu.x[16] = 244; // SYS_POSIX_SPAWN
            (cpu.x[1], cpu.x[2], cpu.x[3], cpu.x[4]) = (missing.as_ptr() as u64, adesc.as_ptr() as u64, argv.as_ptr() as u64, envp.as_ptr() as u64);
            crate::syscalls::handle_svc(&mut cpu);
            unsafe { libc::posix_spawnattr_destroy(&mut attr) };
            assert!(cpu.cf != 0, "the spawn failed");
        };
        spawn(0);
        assert!(!profile.exists(), "control: a spawn that starts a child saves nothing");
        spawn(0x40); // POSIX_SPAWN_SETEXEC
        assert_eq!(read_profile(&profile).len(), 3, "a spawn that sets exec saved nothing before it");
        // It failed, so the program runs on and saves again.
        ran(3..5);
        save_profile();
        assert_eq!(read_profile(&profile).len(), 5, "the program ran on and saved nothing more");
    });
}

#[test]
fn a_translation_made_by_hand_waits_for_the_builder() {
    in_a_process_of_its_own("aot::save_tests::a_translation_made_by_hand_waits_for_the_builder", |store| {
        let lock = std::ffi::CString::new(store.join("aot-builder.lock").to_str().unwrap()).unwrap();
        let (mut held, mut release) = ([0i32; 2], [0i32; 2]);
        assert!(unsafe { libc::pipe(held.as_mut_ptr()) == 0 && libc::pipe(release.as_mut_ptr()) == 0 }, "pipes");
        // Another process has the turn until it is told to end (a record lock is its process's). It makes system calls only.
        let mut l = whole_file_lock(libc::F_WRLCK as libc::c_short);
        let other = unsafe { libc::fork() };
        if other == 0 {
            unsafe {
                libc::alarm(60);
                let fd = libc::open(lock.as_ptr(), libc::O_RDWR | libc::O_CREAT, 0o600);
                let mut b = [(fd >= 0 && libc::fcntl(fd, libc::F_SETLK, &mut l) == 0) as u8];
                libc::write(held[1], b.as_ptr().cast(), 1);
                libc::read(release[0], b.as_mut_ptr().cast(), 1);
                libc::_exit(0);
            }
        }
        assert!(other > 0, "fork");
        // Its ends only, so that the read below ends if it dies.
        unsafe { libc::close(held[1]) };
        let mut b = [0u8];
        assert!(unsafe { libc::read(held[0], b.as_mut_ptr().cast(), 1) } == 1 && b[0] == 1, "control: the other process has the lock");
        let build = std::thread::spawn(|| build_standalone("/usr/bin/true"));
        std::thread::sleep(std::time::Duration::from_secs(3));
        let waited = !build.is_finished();
        let made = || std::fs::read_dir(store).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".aot")).count();
        let before = made();
        unsafe { libc::write(release[1], b.as_ptr().cast(), 1) };
        let blocks = build.join().unwrap().expect("the translation");
        let mut st = 0;
        unsafe { libc::waitpid(other, &mut st, 0) };
        assert!(waited && before == 0, "it did not wait for the builder ({before} translations made meanwhile)");
        assert!(blocks > 0 && made() == 1, "control: with the turn it is made ({blocks} blocks)");
    });
}

#[test]
fn a_profile_that_cannot_be_read_or_written_whole_is_left() {
    in_a_process_of_its_own("aot::save_tests::a_profile_that_cannot_be_read_or_written_whole_is_left", |store| {
        use std::os::unix::fs::PermissionsExt;
        let profile = image(store);
        ran(0..3);
        save_profile();
        // One that is there and cannot be read (by its mode, here).
        std::fs::set_permissions(&profile, std::fs::Permissions::from_mode(0o000)).unwrap();
        assert!(std::fs::read(&profile).is_err(), "control: this user cannot read it");
        exec_failed();
        ran(3..5);
        save_profile();
        std::fs::set_permissions(&profile, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(read_profile(&profile).len(), 3, "a profile that could not be read was replaced");
        // The program's limit on a file's size: past it a write ends the program, so it is not begun.
        let mut l: libc::rlimit = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_FSIZE, &mut l) }, 0);
        let whole = l.rlim_cur;
        l.rlim_cur = 32;
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_FSIZE, &l) }, 0);
        exec_failed();
        ran(5..6);
        save_profile();
        l.rlim_cur = whole;
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_FSIZE, &l) }, 0);
        assert_eq!(read_profile(&profile).len(), 3, "past the limit: the old profile stays");
        exec_failed();
        save_profile();
        assert_eq!(read_profile(&profile).len(), 6, "control: without the limit it is written");
    });
}
