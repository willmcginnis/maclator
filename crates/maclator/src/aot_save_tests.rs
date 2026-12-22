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
        // A directory in the profile's place: the write fails, and the store is otherwise well.
        std::fs::create_dir(&profile).unwrap();
        ran(0..3);
        save_profile();
        assert!(profile.is_dir(), "control: the write failed");
        std::fs::remove_dir(&profile).unwrap();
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
