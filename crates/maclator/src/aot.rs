//! Ahead-of-time translation cache.
//!
//! Images that Maclator maps at fixed addresses (the main executable and the
//! arm64 shared cache) get a persistent translation file in
//! `~/Library/Caches/Maclator/aot/`. Each file holds position-independent x86
//! code for a set of guest blocks plus an index.
//!
//! Where the blocks come from:
//!  * static discovery: `LC_FUNCTION_STARTS` + following direct branches
//!    (main executable only; the shared cache is too large to translate whole);
//!  * feedback: every block the JIT translated during a run is recorded in a
//!    profile, and the next AOT build includes it.
//!
//! On exit, an image with no translation the run could load is built by a forked child in the background, so the
//! next launch starts with warm translations: once per image and translation format, by one builder at a time (see
//! "One build per image" below). Blocks a later run sees beyond the translation go into the profile, and once the
//! profile has outgrown what the translation was built from (`BuildRecord::outgrown`) the image is built again from it.
//!
//! A loaded translation is copied into the JIT code cache, or, with `--aot-map` (or MACLATOR_AOT_MAP=1), mapped from its
//! file (see "Mapped translations" below), so that its pages are the file's and not the process's own memory.

use crate::jit::emit::{self, StubKind, Unit};
use iced_x86::BlockEncoderOptions;
use std::collections::{BTreeSet, HashSet};
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use crate::forksync::FMutex;

const MAGIC: &[u8; 8] = b"MCLAOT04";
/// Bump when the translator's output or the store's layout changes. 28: a translation's file name carries its format, so
/// a store of an earlier engine is not read (its translations are built again, under their new names, and its build
/// records, which name the format, are not found).
const TRANSLATOR_VERSION: u32 = 28;

#[derive(Clone)]
pub(crate) struct Image {
    name: String,
    key: String,
    start: u64,
    end: u64,
    /// Static entry points (function starts), if known.
    entries: Vec<u64>,
    loaded: bool,
    /// Whether a cache for this translator version was successfully loaded.
    cached: bool,
    /// Its code changed in this process (code mapped or made executable over it, or written and its instruction cache
    /// invalidated: jit::invalidate_range), so what this process holds there is no source for its build or its profile.
    changed: bool,
}

pub(crate) static IMAGES: FMutex<Vec<Image>> = FMutex::new(Vec::new());
/// Blocks translated by the JIT this run (per image index).
pub(crate) static SEEN: FMutex<Vec<HashSet<u64>>> = FMutex::new(Vec::new());
static ENABLED: AtomicBool = AtomicBool::new(true);
static SAVED: AtomicBool = AtomicBool::new(false);
/// How many images and blocks the last save that wrote them all had (`save_profile`), u64::MAX before the first.
static SAVED_COUNTS: AtomicU64 = AtomicU64::new(u64::MAX);
/// How many blocks there were when a save last tried, whether or not it could write, u64::MAX before the first: a program
/// that forks and cannot write its store must not try again at every fork (`forked`).
static TRIED_BLOCKS: AtomicU64 = AtomicU64::new(u64::MAX);

/// An execve came back: it failed, and the process runs on, so what it runs from here belongs in its profile at its
/// next save (the save before the exec spent the process's one save).
pub fn exec_failed() {
    AFTER_FORK.store(false, Ordering::SeqCst);
    SAVED.store(false, Ordering::SeqCst);
}

/// A guest's fork came back, in the parent and in the child: both run on, so what each runs from here belongs in the
/// profile at its next save too, which the save before the fork had spent. A program that forks may do so thousands of
/// times (a shell), and a save reads every image's profile, so such a save is made only when at least AFTER_FORK_MIN blocks
/// came since the last one tried: fewer are translated again in less time than the save takes.
pub fn forked() {
    AFTER_FORK.store(true, Ordering::SeqCst);
    SAVED.store(false, Ordering::SeqCst);
}

/// Whether the next save is one `forked` allowed.
static AFTER_FORK: AtomicBool = AtomicBool::new(false);
/// The blocks that make a save after a fork worth its reads: as many as an image must grow by to be built again.
const AFTER_FORK_MIN: u64 = AOT_GROWN_MIN as u64;

/// A save (save_profile) is under way on some thread of this process: one at a time. After a failed execve a thread
/// may ask to save while another thread's save, and the build it may make in this process (MACLATOR_AOT_SYNC), is
/// still under way, and an image's lock is this process's own (fcntl): it would not keep a second build of the image
/// out.
static SAVE_RUNNING: AtomicBool = AtomicBool::new(false);
/// The longest a save waits for another thread's to end before it leaves its request for the next save.
const SAVE_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// SAVE_WAIT, or in tests the wait MCL_TEST_SAVE_WAIT_MS gives, so a test controls how long a save waits.
fn save_wait() -> std::time::Duration {
    #[cfg(test)]
    if let Some(ms) = std::env::var("MCL_TEST_SAVE_WAIT_MS").ok().and_then(|v| v.parse::<u64>().ok()) {
        return std::time::Duration::from_millis(ms);
    }
    SAVE_WAIT
}
/// Tests: how many times a save has looked again for another thread's to end.
#[cfg(test)]
static TEST_SAVE_WAITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Ends a save: dropped on every way out of save_profile.
struct SaveRunning;

impl Drop for SaveRunning {
    fn drop(&mut self) {
        SAVE_RUNNING.store(false, Ordering::SeqCst);
    }
}

/// In a fork child (forksafe.rs): a save another thread of the parent was making is not under way here.
pub(crate) fn reset_in_child() {
    SAVE_RUNNING.store(false, Ordering::SeqCst);
}

pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::SeqCst);
}

/// Whether the AOT cache is in use. It is turned off when the JIT code cache is refused.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::SeqCst)
}

/// Whether loaded translations are mapped from their files: 0 not decided yet; 1 yes, 2 no, by the option; 3 yes, 4 no,
/// by the environment (or the default).
static MAP_MODE: AtomicU8 = AtomicU8::new(0);

/// `--aot-map` (true) or `--no-aot-map` (false): over MACLATOR_AOT_MAP.
pub fn set_map(on: bool) {
    MAP_MODE.store(if on { 1 } else { 2 }, Ordering::SeqCst);
}

/// Whether loaded translations are mapped from their files rather than copied: as the option set it, else
/// MACLATOR_AOT_MAP=1, else not (the default; see "Mapped translations").
pub fn map_wanted() -> bool {
    match MAP_MODE.load(Ordering::Relaxed) {
        1 | 3 => true,
        2 | 4 => false,
        _ => {
            let on = std::env::var_os("MACLATOR_AOT_MAP").is_some_and(|v| v == "1");
            MAP_MODE.store(if on { 3 } else { 4 }, Ordering::Relaxed);
            on
        }
    }
}

/// The option a re-launched child must be given so that it maps as this process does: `--aot-map` when mapping is on,
/// `--no-aot-map` when the option turned it off, none otherwise (the default, which the child has too).
pub fn map_option_for_child() -> Option<&'static str> {
    if map_wanted() {
        Some("--aot-map")
    } else if MAP_MODE.load(Ordering::Relaxed) == 2 {
        Some("--no-aot-map")
    } else {
        None
    }
}

pub(crate) fn cache_dir() -> std::path::PathBuf {
    if let Ok(d) = std::env::var("MACLATOR_CACHE") {
        return d.into();
    }
    match std::env::var("HOME") {
        Ok(home) => std::path::Path::new(&home).join("Library/Caches/Maclator/aot"),
        // No home (a daemon): a directory of our own uid, not a shared one under /tmp that anyone could make first.
        Err(_) => format!("/tmp/maclator-{}", unsafe { libc::geteuid() }).into(),
    }
}

/// Owned by `uid` and writable by no group or other: what the cache trusts. Only the mode bits are read; an
/// access control list granting another user write access is not seen here.
pub(crate) fn owned(md: &std::fs::Metadata, uid: u32) -> bool {
    use std::os::unix::fs::MetadataExt;
    md.uid() == uid && md.mode() & 0o022 == 0
}

/// `dir`, made first if missing (mode 0700, not in a sandboxed process), is a real directory (not a symlink) that is
/// `owned` by `uid`.
pub(crate) fn owned_dir(dir: &std::path::Path, uid: u32) -> bool {
    use std::os::unix::fs::DirBuilderExt;
    if !crate::sandboxcheck::sandboxed() {
        let _ = std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir);
    }
    std::fs::symlink_metadata(dir).is_ok_and(|md| md.is_dir() && owned(&md, uid))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// FNV-1a, enough to name cache files.
fn fnv(parts: &[&[u8]]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in parts {
        for &b in *p {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    format!("{h:016x}")
}

/// The AOT and profile identity of the main executable or dyld: its UUID, its path and the base it is actually
/// loaded at. Translated code embeds guest addresses (the block index's PCs, branch targets, ADR/ADRP results),
/// so a translation is valid only at the base it was made for; a library is keyed the same way
/// (`register_image_at`). An image that slid off its preferred base therefore gets a cache of its own.
fn image_key(kind: &str, uuid: &[u8; 16], path: &str, start: u64) -> String {
    format!("{kind}-{}-{}-{start:x}", hex(uuid), fnv(&[path.as_bytes()]))
}

/// How many entries of one image identity the store keeps. 1 means only the entry for the base in use.
///
/// The store is keyed by identity PLUS the base the image is loaded at (`image_key`, `cache_key`), because
/// translated code embeds absolute guest addresses and is valid only at the base it was made for. An image whose
/// preferred base is declined slides to a fresh base on nearly every exec, so nearly every slid load mints a new key. Nothing retired the
/// old ones, and the store grew without bound (about 1,000 files and 4 GiB in an hour of a busy system) until the volume
/// filled. Keeping the base in the key is what keeps a slid load from running another base's code;
/// retiring what that base left behind is what keeps the store finite.
const AOT_KEEP: usize = 1;

/// `key` without its trailing `-<base>`: the part that names the IMAGE rather than the run. Returns `None` when
/// the last field is not hex or what precedes it has no `-` left, and such a key is never retired.
///
/// Every keyed family ends in `-{start:x}` and the hex digits carry no `-`, so the last `-` is the split:
/// `main-<uuid>-<fnv>-<base>`, `dyld-<uuid>-<fnv>-<base>`, `dsc-<uuid>-<base>`, `lib-<uuid>-<base>`. Keys from
/// before the base was part of them are not told apart by this split. The shared cache's `dsc-<uuid>` has no `-`
/// left in its prefix and gets `None`. The main executable's `main-<uuid>-<fnv>` (and dyld's) ends in a hex fnv,
/// so it splits into `main-<uuid>`; no current key has that prefix, since theirs carry the fnv, so such a file is
/// never retired either.
fn identity_prefix(key: &str) -> Option<&str> {
    match key.rsplit_once('-') {
        Some((prefix, base))
            if !prefix.is_empty()
                && !base.is_empty()
                && base.bytes().all(|b| b.is_ascii_hexdigit())
                && prefix.contains('-') =>
        {
            Some(prefix)
        }
        _ => None,
    }
}

/// The key a file of the store's entries belongs to: `<key>.profile`, `<key>.<format>.aot` (a translation, one file per
/// format: `file_for`), or `<key>.aot` (a translation an engine wrote before the format was in its name). None for any
/// other file (a build record, a lock, a builder's temporary file). Keys carry no `.`.
fn entry_key(name: &str) -> Option<&str> {
    if let Some(key) = name.strip_suffix(".profile") {
        return Some(key);
    }
    let stem = name.strip_suffix(".aot")?;
    match stem.rsplit_once('.') {
        Some((key, format)) if is_format_tag(format) => Some(key),
        Some(_) => None,
        None => Some(stem),
    }
}

/// Whether the translation file `name` (`<key>.<format>.aot` or `<key>.aot`) is of an earlier TRANSLATOR_VERSION: a name
/// without a format is from before the format was in it. One of this version with other flags is another format's, still
/// read by its processes; one of a later version is a newer engine's, which may share the store.
fn is_an_earlier_versions(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".aot") else { return false };
    match stem.rsplit_once('.').filter(|(_, format)| is_format_tag(format)).and_then(|(_, format)| format[1..].split_once('-')) {
        Some((version, _)) => version.parse::<u32>().is_ok_and(|v| v < TRANSLATOR_VERSION),
        None => true,
    }
}

/// Whether `s` has the shape of a `format_tag`: `v<version>-<flags in hex>`.
fn is_format_tag(s: &str) -> bool {
    s.strip_prefix('v').and_then(|r| r.split_once('-')).is_some_and(|(v, f)| {
        !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) && !f.is_empty() && f.bytes().all(|b| b.is_ascii_hexdigit())
    })
}

/// Remove the translations (of every format) and the `.profile` of entries in `dir` that share `keep_key`'s identity
/// but name a different base, newest first, keeping `AOT_KEEP` entries in all (`keep_key` itself is always one of them and is never
/// removed). Returns how many keys were retired. `site` names the caller, and appears in the line below so a log
/// shows WHICH call site fired rather than only that retirement happened somewhere.
///
/// A `.aot.<pid>.tmp` (build()'s temporary file since upstream #7; `.aot.tmp` before) is a write in flight and is never considered. Unlinking a file another process has open is safe
/// on this platform: a translation `load_file` copied is the process's own, and one it mapped (`--aot-map`) keeps the
/// unlinked file alive under the mapping, so a retired entry cannot be pulled out from under a running process. (Its
/// disk space is held until the last process mapping it exits.)
fn retire_superseded(dir: &std::path::Path, keep_key: &str, site: &str) -> usize {
    let prefix = match identity_prefix(keep_key) {
        Some(p) => p,
        None => return 0,
    };
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(_) => return 0,
    };
    // Each key of the identity but keep_key: its newest file's time, and the names of its files.
    let mut others: Vec<(std::time::SystemTime, String, Vec<String>)> = Vec::new();
    let mut stale: Vec<String> = Vec::new();
    for ent in rd.flatten() {
        let name = ent.file_name();
        let name = match name.to_str() {
            Some(n) => n,
            None => continue,
        };
        let key = match entry_key(name) {
            Some(k) => k,
            None => continue,
        };
        if key == keep_key {
            // The kept key's translations of an earlier version (or from before the format was in the name) are never read
            // again by this engine, and nothing else retires them: the image keeps this base. A later version's are left
            // to the engine that reads them.
            if name.ends_with(".aot") && is_an_earlier_versions(name) {
                stale.push(name.to_string());
            }
            continue;
        }
        if identity_prefix(key) != Some(prefix) {
            continue;
        }
        let t = ent
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        match others.iter_mut().find(|(_, k, _)| k == key) {
            // One key, several files: rank it by the newest of them.
            Some(slot) => {
                if t > slot.0 {
                    slot.0 = t;
                }
                slot.2.push(name.to_string());
            }
            None => others.push((t, key.to_string(), vec![name.to_string()])),
        }
    }
    others.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut retired = 0;
    for (_, _, names) in others.into_iter().skip(AOT_KEEP.saturating_sub(1)) {
        // A key counts as retired when a file of it was removed and none is left; a file already gone is not an error.
        let (mut removed, mut left) = (false, false);
        for name in names {
            let p = dir.join(name);
            match std::fs::remove_file(&p) {
                Ok(()) => removed = true,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    left = true;
                    eprintln!("[maclator] aot: could not retire {}: {e}", p.display());
                }
            }
        }
        retired += (removed && !left) as usize;
    }
    let mut gone_stale = 0;
    for name in stale {
        let p = dir.join(name);
        match std::fs::remove_file(&p) {
            Ok(()) => gone_stale += 1,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => eprintln!("[maclator] aot: could not retire {}: {e}", p.display()),
        }
    }
    // Not in the program's own stderr unasked: every image of a store an earlier engine left has one such line.
    if gone_stale > 0 {
        trace_build(format_args!("retired {gone_stale} translation(s) of an earlier version at {site} for {keep_key}"));
    }
    // Say so, in the engine's own shape, and name the call site. Ungated, so a daemon emits it too -- but only
    // when something really went, so a run whose base did not move stays silent. One line per slid exec at most.
    if retired > 0 {
        eprintln!(
            "[maclator] aot: retired {retired} superseded {} at {site} for {prefix}, keeping {AOT_KEEP} ({keep_key})",
            if retired == 1 { "entry" } else { "entries" }
        );
    } else if std::env::var_os("MACLATOR_TRACE").is_some() || std::env::var_os("MACLATOR_STATS").is_some() {
        eprintln!("[maclator] aot: retired 0 superseded entries at {site} for {prefix} ({keep_key})");
    }
    retired
}

fn flags_word() -> u32 {
    crate::jit::commpage_checks() as u32 | ((crate::jit::emit::native_fma() as u32) << 1)
        | ((crate::jit::emit::direct_operands() as u32) << 2)
        | ((crate::jit::emit::loop_cache() as u32) << 3)
        | ((maclator_core::mem::native_pair_atomic() as u32) << 4)
        | ((crate::jit::emit::register_budget() as u32) << 5)
        | ((crate::jit::emit::cold_budget() as u32) << 7)
        | ((crate::jit::emit::csel_chain() as u32) << 8)
        | ((crate::jit::emit::packed_flags() as u32) << 11)
}

/// Register the main executable (mapped at a fixed address).
pub fn register_main(path: &str, uuid: [u8; 16], start: u64, end: u64, entries: Vec<u64>) {
    let key = image_key("main", &uuid, path, start);
    add_image(Image { name: path.rsplit('/').next().unwrap_or(path).to_string(), key, start, end, entries, loaded: false, cached: false, changed: false });
}

/// Register dyld (also mapped at a fixed address).
pub fn register_dyld(path: &str, uuid: [u8; 16], start: u64, end: u64) {
    let key = image_key("dyld", &uuid, path, start);
    add_image(Image { name: "dyld".into(), key, start, end, entries: vec![], loaded: false, cached: false, changed: false });
}

/// The AOT and profile identity of the shared cache: its UUID and the base it is mapped at. Like an image's
/// (`image_key`), a translation of cache code is valid only at the base it was made for, and the cache slides.
fn cache_key(uuid: &[u8; 16], start: u64) -> String {
    format!("dsc-{}-{start:x}", hex(uuid))
}

/// Register the shared cache once dyld has had us map it.
pub fn register_cache(uuid: [u8; 16], start: u64, end: u64) {
    let key = cache_key(&uuid, start);
    add_image(Image { name: "dyld_shared_cache".into(), key, start, end, entries: vec![], loaded: false, cached: false, changed: false });
    ensure_loaded();
}

/// Register the arm64 Mach-O whose header is mapped at `addr` (a dyld-loaded library or
/// helper image). Keyed by UUID and load address, so it only hits the cache when the
/// library loads at the same place again.
pub fn register_image_at(addr: u64) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let rd = |o: u64| unsafe { std::ptr::read_unaligned((addr + o) as *const u32) };
    // mach_header_64: magic, cputype, ..., ncmds at +16, sizeofcmds at +20
    if rd(0) != 0xfeed_facf || rd(4) != 0x0100_000c {
        if std::env::var_os("MACLATOR_STATS").is_some() {
            eprintln!("[maclator] aot: mmap exec at {addr:#x} not an arm64 mach-o ({:#x} {:#x})", rd(0), rd(4));
        }
        return;
    }
    let ncmds = rd(16);
    let mut off = 32u64;
    let mut uuid = [0u8; 16];
    let (mut text_vm, mut lo, mut hi) = (u64::MAX, u64::MAX, 0u64);
    for _ in 0..ncmds.min(512) {
        let cmd = rd(off);
        let size = rd(off + 4) as u64;
        if size < 8 || off + size > 0x4000 {
            return;
        }
        if cmd == 0x1b {
            for i in 0..16 {
                uuid[i] = unsafe { *((addr + off + 8 + i as u64) as *const u8) };
            }
        } else if cmd == 0x19 {
            let mut name = [0u8; 16];
            for i in 0..16 {
                name[i] = unsafe { *((addr + off + 8 + i as u64) as *const u8) };
            }
            let vmaddr = unsafe { std::ptr::read_unaligned((addr + off + 24) as *const u64) };
            let vmsize = unsafe { std::ptr::read_unaligned((addr + off + 32) as *const u64) };
            if name.starts_with(b"__PAGEZERO") {
                off += size;
                continue;
            }
            if name.starts_with(b"__TEXT\0") {
                text_vm = vmaddr;
            }
            lo = lo.min(vmaddr);
            hi = hi.max(vmaddr + vmsize);
        }
        off += size;
    }
    if text_vm == u64::MAX || uuid == [0u8; 16] || hi <= lo {
        return;
    }
    let slide = addr.wrapping_sub(text_vm);
    let (start, end) = (lo.wrapping_add(slide), hi.wrapping_add(slide));
    let key = format!("lib-{}-{:x}", hex(&uuid), start);
    if std::env::var_os("MACLATOR_STATS").is_some() {
        eprintln!("[maclator] aot: registered image {key} [{start:#x}, {end:#x})");
    }
    add_image(Image { name: format!("lib-{}", &hex(&uuid)[..8]), key, start, end, entries: vec![], loaded: false, cached: false, changed: false });
    ensure_loaded();
}

fn add_image(img: Image) {
    let mut v = IMAGES.lock().unwrap();
    if v.iter().any(|i| i.key == img.key) {
        return;
    }
    v.push(img);
    SEEN.lock().unwrap().push(HashSet::new());
}

thread_local! {
    /// (start, end, image index) of the image this thread last recorded a block in.
    static LAST_IMG: std::cell::Cell<(u64, u64, usize)> = const { std::cell::Cell::new((1, 0, 0)) };
    static PENDING: std::cell::RefCell<Vec<(usize, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Record that the guest block at `pc` executed (JIT-translated or cold-interpreted), so the
/// next AOT build covers it.
pub fn note_translated(pc: u64) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let (start, end, idx) = LAST_IMG.with(|l| l.get());
    let idx = if pc >= start && pc < end {
        idx
    } else {
        let imgs = IMAGES.lock().unwrap();
        match imgs.iter().position(|im| pc >= im.start && pc < im.end) {
            Some(i) => {
                LAST_IMG.with(|l| l.set((imgs[i].start, imgs[i].end, i)));
                i
            }
            None => return,
        }
    };
    // Batch inserts so the global lock is taken once per 256 blocks.
    let flush = PENDING.with(|p| {
        let mut p = p.borrow_mut();
        p.push((idx, pc));
        if p.len() >= 256 {
            Some(std::mem::take(&mut *p))
        } else {
            None
        }
    });
    if let Some(batch) = flush {
        let mut seen = SEEN.lock().unwrap();
        for (i, pc) in batch {
            seen[i].insert(pc);
        }
    }
}

/// Publish this thread's not-yet-flushed blocks (called before saving the profile).
pub fn flush_pending() {
    let batch = PENDING.with(|p| std::mem::take(&mut *p.borrow_mut()));
    let mut seen = SEEN.lock().unwrap();
    for (i, pc) in batch {
        seen[i].insert(pc);
    }
}

/// The file of `img`'s entry with extension `ext`. A translation's name carries its format (`format_tag`): two formats
/// sharing a store (a process whose commpage is redirected, say, beside one whose commpage is in place) each keep a
/// translation of the image, instead of each build making the other's file unloadable. The profile (guest addresses) is
/// one for all formats.
fn file_for(img: &Image, ext: &str) -> std::path::PathBuf {
    if ext == "aot" {
        return cache_dir().join(format!("{}.{}.aot", img.key, format_tag()));
    }
    cache_dir().join(format!("{}.{}", img.key, ext))
}

/// Load AOT code for any registered image not loaded yet.
pub fn ensure_loaded() {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let mut imgs = IMAGES.lock().unwrap();
    for img in imgs.iter_mut() {
        if img.loaded {
            continue;
        }
        img.loaded = true;
        // Marked changed before its load (take_translated_overlapping: an invalidation over its range, from another thread,
        // between its registration and this; IMAGES was let go in between): what is mapped there is not the file's code any
        // more, so its translation is not loaded. From here IMAGES is held to the end of the load, so a later invalidation
        // finds it loaded (`cached`) and drops its blocks.
        if img.changed {
            continue;
        }
        let begun = std::time::Instant::now();
        match load_file(&file_for(img, "aot"), img.start, img.end) {
            Ok((n, how)) if n > 0 => {
                img.cached = true;
                if std::env::var_os("MACLATOR_TRACE").is_some() || std::env::var_os("MACLATOR_STATS").is_some() {
                    // The file's name too, so a test can match a load to the file it read; and whether it was mapped.
                    eprintln!("[maclator] aot: loaded {n} blocks for {} (file {}.aot) in {:.1} ms, {how}", img.name, img.key, begun.elapsed().as_secs_f64() * 1000.0);
                }
            }
            // A translation that could not be read is said, not passed over in silence (a missing one is the usual case).
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                if std::env::var_os("MACLATOR_TRACE").is_some() || std::env::var_os("MACLATOR_STATS").is_some() {
                    eprintln!("[maclator] aot: could not load the translation for {} (file {}.aot): {e}", img.name, img.key);
                }
            }
            _ => {}
        }
    }
}

/// Whether the registered image `img` was copied from has been marked changed since (take_translated_overlapping).
fn changed_since(img: &Image) -> bool {
    IMAGES.lock().unwrap().iter().any(|i| i.key == img.key && i.start == img.start && i.changed)
}

/// New code was mapped over [addr, end), or code there changed (jit::invalidate_range). Every image that overlaps it is
/// marked `changed`: this process's copy of its code is not the image's any more, so its save neither builds it nor writes
/// its profile (a build reads the code from this process's memory, and would publish the changed code under the image's
/// key for every later run). Returned: the ranges of those whose translation was loaded, which are not this process's to
/// run any more (jit::invalidate_range drops their blocks); each is marked as running from no translation (`cached`), so
/// it is named once. Its translation is not loaded again in this process, even when the same image is mapped back at its
/// address (its key is registered already, and `loaded` stays set): another image may share the range by then, and a
/// reload could put the old code over it. That costs speed only.
pub(crate) fn take_translated_overlapping(addr: u64, end: u64) -> Vec<(u64, u64)> {
    let mut imgs = IMAGES.lock().unwrap();
    imgs.iter_mut()
        .filter(|i| i.start < end && addr < i.end)
        .filter_map(|i| {
            i.changed = true;
            std::mem::replace(&mut i.cached, false).then_some((i.start, i.end))
        })
        .collect()
}

const CODE_ALIGN: usize = 0x4000;

fn code_offset(n: usize) -> usize {
    (32 + n * 16 + CODE_ALIGN - 1) & !(CODE_ALIGN - 1)
}

// Bound disk-controlled sizes before allocating memory or publishing executable
// code. The current cache is normally a few MiB to tens of MiB per image.
const MAX_AOT_BLOCKS: usize = 4_000_000;
const MAX_AOT_CODE: usize = 512 << 20;

/// MAX_AOT_CODE, or in tests the bytes MCL_TEST_MAX_AOT_CODE gives, so a test builds a translation too large to load.
fn max_aot_code() -> usize {
    #[cfg(test)]
    if let Some(n) = std::env::var("MCL_TEST_MAX_AOT_CODE").ok().and_then(|v| v.parse::<usize>().ok()) {
        return n;
    }
    MAX_AOT_CODE
}

fn cache_layout(head: &[u8; 32], file_len: u64) -> Option<(usize, usize, usize)> {
    let rd32 = |o| u32::from_le_bytes(head[o..o + 4].try_into().unwrap());
    let rd64 = |o| u64::from_le_bytes(head[o..o + 8].try_into().unwrap());
    if &head[..8] != MAGIC || rd32(8) != TRANSLATOR_VERSION || rd32(12) != flags_word() {
        return None;
    }
    let n = usize::try_from(rd64(16)).ok()?;
    let code_len = usize::try_from(rd64(24)).ok()?;
    if n == 0 || n > MAX_AOT_BLOCKS || code_len == 0 || code_len > max_aot_code() {
        return None;
    }
    let code_off = code_offset(n);
    if (code_off + code_len) as u64 > file_len {
        return None;
    }
    Some((n, code_len, code_off))
}

/// A translation file at `path` that this engine would load for an image in [start, end): ours, in a directory of ours,
/// this format's header with sizes that fit the file, and an index every entry of which is in the image. The open file,
/// its index, and (blocks, code length, code offset). None: it would not be loaded.
/// `_own`: the descriptor opened here is in the table the guest shares, so it is opened only in the engine's section.
fn validated(_own: &crate::syscalls::OwnDescriptors, path: &std::path::Path, start: u64, end: u64) -> std::io::Result<Option<(std::fs::File, Vec<u8>, usize, usize, usize)>> {
    let mut f = std::fs::File::open(path)?;
    // The code is run as it is, so only a file of ours in a directory of ours, both writable by no one else.
    let uid = unsafe { libc::geteuid() };
    let dir_ok = path.parent().is_some_and(|d| std::fs::symlink_metadata(d).is_ok_and(|md| md.is_dir() && owned(&md, uid)));
    if !dir_ok || !f.metadata().is_ok_and(|md| md.is_file() && owned(&md, uid)) {
        return Ok(None);
    }
    let mut head = [0u8; 32];
    // Tests: MCL_TEST_AOT_READ_ERRNO=<n> makes the reads of a translation fail with errno n.
    #[cfg(test)]
    if let Some(n) = std::env::var("MCL_TEST_AOT_READ_ERRNO").ok().and_then(|v| v.parse::<i32>().ok()) {
        return Err(std::io::Error::from_raw_os_error(n));
    }
    match f.read_exact(&mut head) {
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        r => r?,
    }
    let rd64 = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let Some((n, code_len, code_off)) = cache_layout(&head, f.metadata()?.len()) else {
        return Ok(None);
    };
    let mut idx = vec![0u8; n * 16];
    f.read_exact(&mut idx)?;
    // Never let an invalid index publish arbitrary host addresses. Validate the
    // whole image before registering any entry; a partial load is not useful.
    for entry in idx.chunks_exact(16) {
        let pc = rd64(entry, 0);
        if pc < start || pc >= end || pc & 3 != 0 || rd64(entry, 8) >= code_len as u64 {
            return Ok(None);
        }
    }
    Ok(Some((f, idx, n, code_len, code_off)))
}

/// The number of blocks loaded from the translation at `path` for an image in [start, end) (0: none, the file is not one
/// this engine would load), and how its code was loaded.
fn load_file(path: &std::path::Path, start: u64, end: u64) -> std::io::Result<(usize, Loaded)> {
    // A sandboxed process reads the store only where its sandbox lets it, asked first so a refusal is never logged.
    if !crate::sandboxcheck::may_read(path) {
        crate::sandboxcheck::note_left_alone("not reading saved translations its sandbox does not let it read");
        return Ok((0, Loaded::Copied(NotMapped::Off)));
    }
    // The translation's descriptor is in the table the guest shares, from its open to its close: meanwhile the guest's own
    // close and dup2 wait (syscalls::own_descriptor_section), so no guest thread can put another file at its number between
    // the checks and the load, or have the file it put there closed by this load.
    let own = crate::syscalls::own_descriptor_section();
    // Every check below is made on the file as opened here, and the code is mapped from this same descriptor, so what is
    // mapped is the file that was checked.
    let Some((f, idx, n, code_len, code_off)) = validated(&own, path, start, end)? else { return Ok((0, Loaded::Copied(NotMapped::Off))) };
    #[cfg(test)]
    map_tests::after_checks(path);
    let rd64 = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let (base, how) = match why_not_map(&f, path).map_or_else(|| map_code(&f, code_off, code_len), Err) {
        Ok(base) => (base, Loaded::Mapped),
        Err(why) => {
            // Copy the code into the JIT code cache (with mapping off, and whenever it is not allowed or refused).
            (copy_code(&f, code_off, code_len)?, Loaded::Copied(why))
        }
    };
    drop(f);
    drop(own);
    crate::jit::register_blocks(idx.chunks_exact(16).map(|entry| (rd64(entry, 0), base + rd64(entry, 8))));
    Ok((n, how))
}

// ---- Mapped translations ----
//
// A translation copied into the JIT code cache is the process's own memory (anonymous pages it wrote), so it counts
// against the process's memory limit (phys_footprint, which jetsam reads) in every process that loads it: a daemon
// restarted every few seconds pays for its whole shared-cache translation each time. Mapped
// from its file, read and execute, private and never written, its pages are the file's: clean, not the process's own
// memory, shared by every process that maps the same file, and read only as they run. Rosetta 2 does the same with its
// own translations (its ahead-of-time files are mapped from disk; a translated process's translated code is clean).
//
// The code needs nothing done to it in place: a translation is built position-independent (`StubKind::Plain`: its exits
// go through `[r15 + JIT_EXIT]` and its helpers through r15, its own branches are relative, it reads and writes nothing
// of its own pages), and nothing writes into it: a JIT unit chained to one of its blocks keeps the block's absolute
// address in the unit's own slot (`chain_slot` patches only the slots of JIT units). Its guest addresses are those of the
// base the translation is keyed by, as for a copy.
//
// Mapping is off by default and turned on by `--aot-map` or MACLATOR_AOT_MAP=1. The code is copied as before when mapping
// is off or not allowed, and whenever the kernel refuses the mapping:
//  * this process's code-signing flags enforce code signing or library validation (CS_ENFORCEMENT, CS_REQUIRE_LV,
//    CS_FORCED_LV), or cannot be read: a translation is not signed, and an unsigned page run under enforcement is a
//    code-signing violation the process may be killed for, at the first page it runs, after the mapping has succeeded;
//  * the file carries a quarantine or provenance attribute, which can make macOS assess the file when it is mapped
//    executable (Gatekeeper's "could not verify" dialog), or whether it carries one cannot be read (its sandbox is asked
//    first, without a report, whether it may read them);
//  * the file's volume is not local, is removable, is mounted noexec or is quarantined: a mapping reads the file at every
//    page-in for the life of the process, so a volume that goes away or fails a read would kill a process a copy keeps;
//  * its sandbox does not allow `file-map-executable` on the file (asked without a report, as reads are; the sandbox
//    resolves the path itself, so /tmp and /private/tmp are one);
//  * the mapping is refused (any error from mmap). A refusal by policy (EPERM, EACCES) is not tried again in this process,
//    which then copies without asking anything.
// Every check of a copy is made first (validated: ownership, this format, sizes, the index), on the same descriptor the
// code is mapped from. A file replaced in the store after it was mapped (a new build is published by rename, an old one
// retired by unlink) leaves the mapping on the file as it was mapped; nothing writes into a published file.

/// How a translation's code was loaded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Loaded {
    Mapped,
    Copied(NotMapped),
}

/// Why a translation's code was copied rather than mapped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum NotMapped {
    /// Mapping is off (the default).
    Off,
    /// The process's code-signing flags (None: they could not be read).
    Signing(Option<u32>),
    /// A quarantine or provenance attribute on the file.
    Quarantined,
    /// Whether the file carries one could not be read (this errno).
    Attributes(i32),
    /// The process's sandbox, asked first, did not say it may read the file's attributes (a no, or no answer), so they
    /// were not read.
    AttributesForbidden,
    /// The file's volume (its statfs flags; None: they could not be read) is not local, is removable, noexec or quarantined.
    Volume(Option<u32>),
    /// The process's sandbox, asked first, did not say it may map the file executable (a no, or no answer).
    Sandbox,
    /// mmap failed with this errno.
    Refused(i32),
    /// An earlier mapping in this process was refused by policy.
    RefusedEarlier,
}

impl std::fmt::Display for Loaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Loaded::Mapped => write!(f, "mapped from the file"),
            Loaded::Copied(NotMapped::Off) => write!(f, "copied"),
            Loaded::Copied(NotMapped::Signing(Some(fl))) => write!(f, "copied: code signing is enforced here (flags {fl:#x})"),
            Loaded::Copied(NotMapped::Signing(None)) => write!(f, "copied: the code-signing flags could not be read"),
            Loaded::Copied(NotMapped::Quarantined) => write!(f, "copied: the file carries a quarantine or provenance attribute"),
            Loaded::Copied(NotMapped::Attributes(e)) => write!(f, "copied: its attributes could not be read (errno {e})"),
            Loaded::Copied(NotMapped::AttributesForbidden) => write!(f, "copied: the sandbox did not say it may read the file's attributes"),
            Loaded::Copied(NotMapped::Volume(Some(fl))) => write!(f, "copied: its volume is not local, or is removable, noexec or quarantined (flags {fl:#x})"),
            Loaded::Copied(NotMapped::Volume(None)) => write!(f, "copied: its volume could not be read"),
            Loaded::Copied(NotMapped::Sandbox) => write!(f, "copied: the sandbox did not say it may map it executable"),
            Loaded::Copied(NotMapped::Refused(e)) => write!(f, "copied: the mapping was refused (errno {e})"),
            Loaded::Copied(NotMapped::RefusedEarlier) => write!(f, "copied: an earlier mapping was refused"),
        }
    }
}

/// Set once the kernel refuses a mapping by policy: this process copies from then on, asking nothing more.
static MAP_REFUSED: AtomicBool = AtomicBool::new(false);

/// CS_ENFORCEMENT, CS_REQUIRE_LV, CS_FORCED_LV (osfmk/kern/cs_blobs.h).
const CS_ENFORCEMENT: u32 = 0x1000;
const CS_REQUIRE_LV: u32 = 0x2000;
const CS_FORCED_LV: u32 = 0x10;

extern "C" {
    fn csops(pid: libc::pid_t, ops: u32, useraddr: *mut libc::c_void, usersize: usize) -> libc::c_int;
}

/// Whether code-signing flags `flags` (None: not read) forbid running a translation from an unsigned file mapping: code
/// signing or library validation enforced, or no reading.
fn signing_forbids(flags: Option<u32>) -> bool {
    flags.is_none_or(|fl| fl & (CS_ENFORCEMENT | CS_REQUIRE_LV | CS_FORCED_LV) != 0)
}

/// This process's code-signing flags (CS_OPS_STATUS), None when they cannot be read.
fn own_signing_flags() -> Option<u32> {
    #[cfg(test)]
    if let Some(fl) = std::env::var("MCL_TEST_CS_FLAGS").ok().and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok()) {
        return Some(fl);
    }
    signing_flags_of(unsafe { libc::getpid() })
}

/// The code-signing flags of process `pid` (CS_OPS_STATUS, which any process may ask of any other), None when they
/// cannot be read.
fn signing_flags_of(pid: libc::pid_t) -> Option<u32> {
    let mut fl = 0u32;
    (unsafe { csops(pid, 0, &mut fl as *mut u32 as *mut libc::c_void, 4) } == 0).then_some(fl)
}

/// Whether the open file `fd` carries an attribute that can make macOS assess it when it is mapped executable;
/// Err(Attributes(errno)) when that cannot be read (an error other than "no such attribute").
fn quarantined(fd: libc::c_int) -> Result<bool, NotMapped> {
    #[cfg(test)]
    map_tests::note_xattr_read();
    for name in [c"com.apple.quarantine", c"com.apple.provenance"] {
        if (unsafe { libc::fgetxattr(fd, name.as_ptr(), std::ptr::null_mut(), 0, 0, 0) }) >= 0 {
            return Ok(true);
        }
        match std::io::Error::last_os_error().raw_os_error() {
            Some(libc::ENOATTR) => {}
            e => return Err(NotMapped::Attributes(e.unwrap_or(0))),
        }
    }
    Ok(false)
}

/// MNT_NOEXEC, MNT_REMOVABLE, MNT_QUARANTINE, MNT_LOCAL (sys/mount.h).
const MNT_NOEXEC: u32 = 0x4;
const MNT_REMOVABLE: u32 = 0x200;
const MNT_QUARANTINE: u32 = 0x400;
const MNT_LOCAL: u32 = 0x1000;

/// Whether a volume with statfs flags `flags` (None: not read) is no place to run a mapped translation from: not local,
/// removable, mounted noexec or quarantined, or no reading.
fn volume_forbids(flags: Option<u32>) -> bool {
    flags.is_none_or(|fl| fl & MNT_LOCAL == 0 || fl & (MNT_REMOVABLE | MNT_NOEXEC | MNT_QUARANTINE) != 0)
}

/// The statfs flags of the volume holding the open file `fd`, None when they cannot be read.
fn volume_flags(fd: libc::c_int) -> Option<u32> {
    #[cfg(test)]
    if let Some(fl) = std::env::var("MCL_TEST_VOLUME_FLAGS").ok().and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok()) {
        return Some(fl);
    }
    let mut st: libc::statfs = unsafe { std::mem::zeroed() };
    (unsafe { libc::fstatfs(fd, &mut st) } == 0).then_some(st.f_flags)
}

/// None: a translation may be mapped, given this process's code-signing flags, whether the file is quarantined (or why
/// that was not read), its volume's flags, and (asked last, only when everything else allows it) whether the sandbox
/// allows it; else why it is copied instead.
fn decide(flags: Option<u32>, quarantined: Result<bool, NotMapped>, volume: Option<u32>, sandbox_allows: impl FnOnce() -> bool) -> Option<NotMapped> {
    if signing_forbids(flags) {
        return Some(NotMapped::Signing(flags));
    }
    match quarantined {
        Ok(true) => return Some(NotMapped::Quarantined),
        Err(why) => return Some(why),
        Ok(false) => {}
    }
    if volume_forbids(volume) {
        return Some(NotMapped::Volume(volume));
    }
    if !sandbox_allows() {
        return Some(NotMapped::Sandbox);
    }
    None
}

/// None: the translation in `f` (opened at `path`) may be mapped; else why it is copied instead. Mapping off, or a refusal
/// by policy earlier in this process, answers before anything is asked.
fn why_not_map(f: &std::fs::File, path: &std::path::Path) -> Option<NotMapped> {
    use std::os::unix::io::AsRawFd;
    if !map_wanted() {
        return Some(NotMapped::Off);
    }
    if MAP_REFUSED.load(Ordering::Relaxed) {
        return Some(NotMapped::RefusedEarlier);
    }
    #[cfg(test)]
    let ask = std::env::var_os("MCL_TEST_NO_MAP_PRECHECK").is_none();
    #[cfg(not(test))]
    let ask = true;
    let fd = f.as_raw_fd();
    // Asked first, so that a sandbox that does not let the process read the attributes logs no refusal: copied, for that
    // reason.
    let attrs = if !ask || crate::sandboxcheck::may_read_xattr(path) { quarantined(fd) } else { Err(NotMapped::AttributesForbidden) };
    decide(own_signing_flags(), attrs, volume_flags(fd), || !ask || crate::sandboxcheck::may_map_executable(path))
}

/// Copy `len` bytes of `f` at `off` into the JIT code cache: their address there. They are read into a buffer and stored
/// from it, as the JIT stores the code it makes, never read(2) into the cache: under Rosetta 2, read(2) into a page of the
/// cache whose code has run fails with EFAULT, and the cache's space is handed out contiguously, so a copy may begin in
/// the page where code that has run ends.
fn copy_code(f: &std::fs::File, off: usize, len: usize) -> std::io::Result<u64> {
    use std::os::unix::fs::FileExt;
    const CHUNK: usize = 1 << 20;
    let base = crate::jit::code_cache().alloc(len as u64);
    let mut buf = vec![0u8; len.min(CHUNK)];
    let mut done = 0;
    while done < len {
        let k = (len - done).min(CHUNK);
        f.read_exact_at(&mut buf[..k], (off + done) as u64)?;
        unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), (base + done as u64) as *mut u8, k) };
        done += k;
    }
    Ok(base)
}

/// Map `len` bytes of `f` at `off` (a multiple of CODE_ALIGN) read and execute, private: the address, or why not.
fn map_code(f: &std::fs::File, off: usize, len: usize) -> Result<u64, NotMapped> {
    use std::os::unix::io::AsRawFd;
    #[cfg(test)]
    map_tests::note_map_attempt();
    let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_EXEC, libc::MAP_PRIVATE, f.as_raw_fd(), off as libc::off_t) };
    // The errno is taken at once, before anything else can run.
    let e = if p == libc::MAP_FAILED { std::io::Error::last_os_error().raw_os_error().unwrap_or(0) } else { 0 };
    #[cfg(test)]
    let (p, e) = map_tests::fail_mapping_for_tests(p, e, len);
    if p == libc::MAP_FAILED {
        if e == libc::EPERM || e == libc::EACCES {
            MAP_REFUSED.store(true, Ordering::Relaxed);
        }
        return Err(NotMapped::Refused(e));
    }
    Ok(p as u64)
}

fn read_profile(path: &std::path::Path) -> BTreeSet<u64> {
    try_read_profile(path).unwrap_or_default()
}

/// The profile at `path`, empty when there is none; an error when there is one that cannot be read just now.
fn try_read_profile(path: &std::path::Path) -> std::io::Result<BTreeSet<u64>> {
    match std::fs::read(path) {
        Ok(d) => Ok(d.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeSet::new()),
        Err(e) => Err(e),
    }
}

/// Write a profile through a temporary file of this process's own, renamed into place: a reader finds the old one or the
/// new one whole, and a process ended while it writes, or a write the volume has no room for, leaves the old one. One such
/// save at a time runs in a process (SAVE_RUNNING), so the name is its own. The temporary file of a process that was ended
/// there is swept with the builders' (`sweep_stale_tmps`). Not begun past the program's own limit on a file's size, where the
/// write would end the program by SIGXFSZ.
fn write_profile(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut limit: libc::rlimit = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrlimit(libc::RLIMIT_FSIZE, &mut limit) } == 0 && limit.rlim_cur < bytes.len() as libc::rlim_t {
        return Err(std::io::Error::from_raw_os_error(libc::EFBIG));
    }
    let tmp = path.with_extension(format!("profile.{}.tmp", std::process::id()));
    let r = create_private(&tmp).and_then(|mut f| f.write_all(bytes)).and_then(|()| std::fs::rename(&tmp, path));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

/// Save this run's profile; if an image has no translation that this run could load, and none has been made or tried
/// for it, or its profile has outgrown the one it has (see "One build per image" below), build it in a background
/// (forked) process. For a process that is ending: that builder is its child.
pub fn save_profile() {
    save(false);
}

/// `save_profile` for a process that goes on (a fork, an execve): its builder is no child of its, so the program neither
/// waits for a builder nor is told of one by a wait for any child.
pub fn save_profile_and_go_on() {
    save(true);
}

fn save(goes_on: bool) {
    if !ENABLED.load(Ordering::Relaxed) || SAVED.swap(true, Ordering::SeqCst) {
        return;
    }
    // What this thread ran is published first, for whichever thread's save writes it.
    flush_pending();
    // Another thread's save is under way: wait for it to end, then save what this thread ran (the execve or exit this
    // save comes before may be the process's last chance). After SAVE_WAIT (a build in this process, MACLATOR_AOT_SYNC,
    // can take longer) the request is left for the next save.
    let until = std::time::Instant::now() + save_wait();
    while SAVE_RUNNING.swap(true, Ordering::SeqCst) {
        if std::time::Instant::now() >= until {
            SAVED.store(false, Ordering::SeqCst);
            return;
        }
        #[cfg(test)]
        {
            TEST_SAVE_WAITS.fetch_add(1, Ordering::SeqCst);
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let _running = SaveRunning;
    // A sandboxed process writes nothing to the store, and so reads no profile and builds nothing, as Rosetta's
    // translations are made by a service of their own and never by the sandboxed program.
    if crate::sandboxcheck::sandboxed() {
        crate::sandboxcheck::note_left_alone("not saving translations");
        return;
    }
    // Images only join the list and blocks only join their sets: the same counts as at the last save mean nothing new
    // since (a save again after a failed execve, as in a PATH search), and nothing to write. Counted before anything is
    // copied.
    let n_imgs = IMAGES.lock().unwrap().len() as u64;
    let n_blocks = SEEN.lock().unwrap().iter().map(|s| s.len() as u64).sum::<u64>();
    let counts = (n_imgs << 40) | n_blocks.min((1 << 40) - 1);
    if SAVED_COUNTS.load(Ordering::SeqCst) == counts {
        return;
    }
    let tried = TRIED_BLOCKS.load(Ordering::SeqCst);
    if tried != u64::MAX && AFTER_FORK.load(Ordering::SeqCst) && n_blocks < tried + AFTER_FORK_MIN {
        return;
    }
    // Nor at every failed execve of a search of PATH: what could not be written is tried again at the exit.
    if goes_on && n_blocks == tried {
        return;
    }
    TRIED_BLOCKS.store(n_blocks, Ordering::SeqCst);
    let imgs = IMAGES.lock().unwrap().clone();
    let seen = SEEN.lock().unwrap().clone();
    // The store's files are open from here to the fork, in the table the guest shares: the guest's close and dup2 on a
    // number not open wait meanwhile (syscalls::own_descriptor_section), so none takes the number of a profile this save
    // reads or writes, or has its file there closed by the save.
    let own = crate::syscalls::own_descriptor_section();
    #[cfg(test)]
    once_tests::save_section_hook();
    let dir = cache_dir();
    if !owned_dir(&dir, unsafe { libc::geteuid() }) {
        return;
    }
    let mut rebuild = Vec::new();
    // A library unmapped (and perhaps replaced) since it was registered writes no profile and retires nothing: the
    // entries its key would retire may be a live copy's of the same library, loaded elsewhere (they share the
    // identity), and blocks recorded at its addresses since may be another library's. A library only unmapped loses
    // this run's blocks for its next build, a cost in speed only.
    let read = crate::jit::guest_reader();
    let mut written = true;
    for (i, img) in imgs.iter().enumerate() {
        if !still_there(img, &read) {
            continue;
        }
        // Its code changed in this process (take_translated_overlapping): what this process holds there is not the image.
        if img.changed {
            trace_build(format_args!("{}: not saving (its code changed in this process)", img.name));
            continue;
        }
        let path = file_for(img, "profile");
        // One that is there and cannot be read is left as it is: written again it would hold this run's blocks alone.
        let Ok(mut prof) = try_read_profile(&path) else {
            written = false;
            continue;
        };
        let before = prof.len();
        prof.extend(seen[i].iter().copied());
        // A file left by an older translator is present but unusable: such an image is built even when this run saw
        // no blocks beyond the existing profile. An image whose translation was loaded is built already: it is asked
        // about too, but is due only once its profile has outgrown that translation (`due`).
        let aot_missing = !img.cached;
        let wanted = aot_missing && (!prof.is_empty() || !img.entries.is_empty());
        if prof.len() != before || wanted {
            let mut buf = Vec::with_capacity(prof.len() * 8);
            for pc in &prof {
                buf.extend_from_slice(&pc.to_le_bytes());
            }
            // Retire what this image left at other bases only once its new profile is written: under disk pressure
            // the write can fail, and the old entry is then all there is.
            if write_profile(&path, &buf).is_ok() {
                retire_superseded(&dir, &img.key, "save_profile");
            } else {
                written = false;
            }
        }
        if wanted || img.cached {
            rebuild.push((img.clone(), prof));
        }
    }
    // Only what is in the store counts as saved: after a write that failed, the next save writes again.
    if written {
        SAVED_COUNTS.store(counts, Ordering::SeqCst);
    }
    if rebuild.is_empty() || std::env::var_os("MACLATOR_NO_AOT_BUILD").is_some() {
        return;
    }
    // Asked before forking, so an exit with nothing to build forks nothing. Nothing is locked or written here: the
    // builder decides again under the image's lock, and this answer only spares it the fork.
    let me = Asker::now();
    // A dead builder's temporary file may be what takes the room, and only a builder sweeps: sweep here too (it removes
    // only files older than any builder lives, AOT_TMP_STALE_S).
    if !has_room(&dir) && (sweep_stale_tmps(&dir) == 0 || !has_room(&dir)) {
        trace_build(format_args!("not building: under {} MiB free in the store", AOT_MIN_FREE >> 20));
        return;
    }
    // A library unmapped and replaced since it was registered is not this run's to build (nor to defer: the identity's
    // record is shared with a copy of it mapped elsewhere, which may be live). Asked again here, with a reader of its
    // own (a reader keeps the last page it found readable): the guest's other threads run on while this one saves.
    let read = crate::jit::guest_reader();
    rebuild.retain(|(img, _)| still_there(img, &read));
    rebuild.retain(|(img, prof)| wants_build(&own, &dir, img, prof.len(), &me));
    if rebuild.is_empty() {
        return;
    }
    if queue_full(&dir) {
        trace_build(format_args!("not building: a builder is running, {AOT_QUEUE} are waiting and {AOT_WAIT_PLACES} wait for a place"));
        return;
    }
    let sync = std::env::var_os("MACLATOR_AOT_SYNC").is_some();
    // Not held at the fork (forksafe::hold_all takes it); the builder takes it for its own reads of the store (claim).
    #[cfg(test)]
    once_tests::save_section_end_hook();
    drop(own);
    #[cfg(test)]
    once_tests::before_fork_hook();
    // Fork: the child still has the guest's memory mapped, so it can read
    // the code it needs to translate.
    let pid = if sync { 0 } else { crate::forksafe::fork() };
    if pid != 0 {
        if goes_on && pid > 0 {
            reap(pid);
        }
        return;
    }
    // Of a process that goes on, the builder is a child of this child, which ends at once and is reaped above.
    if goes_on && !sync && crate::forksafe::fork() != 0 {
        unsafe { libc::_exit(0) };
    }
    // An image marked changed after this save chose it (another thread changed its code meanwhile, and the invalidation
    // marked it) is not built: what this builder reads is the changed code. In a forked builder the record is the
    // parent's at the fork, as the memory is, so a change made but not yet marked when the fork came is not seen. The
    // in-process build (MACLATOR_AOT_SYNC, a test and development mode) checks only here and reads live memory, so an
    // image marked changed after this check is still built, from its code as the build reads it.
    rebuild.retain(|(img, _)| !changed_since(img));
    if rebuild.is_empty() {
        if !sync {
            unsafe { libc::_exit(0) };
        }
        return;
    }
    if !sync {
        #[cfg(test)]
        once_tests::fork_hook();
        unsafe {
            libc::setsid();
            // What the program had open goes first, so the builder has descriptors to open anything with, and keeps
            // none of the program's lock files or sockets.
            close_inherited(&crate::engine::dump_pipe());
            let null = libc::open(c"/dev/null".as_ptr(), libc::O_RDWR);
            libc::dup2(null, 0);
            libc::dup2(null, 1);
            libc::dup2(null, 2);
            if null > 2 {
                libc::close(null);
            }
            become_background_builder();
        }
    }
    // With MACLATOR_AOT_DONE_FILE set, the builder
    // says it finished, and how each image went, in that file (written whole, by rename) as its
    // last act: "aot-build pid=<pid> images=<n> ok=<k> skipped=<s> failed=<f>", where ok counts images whose
    // file was published and skipped those with no block to translate. A test can then tell a builder
    // that finished from one still running or killed, which a count of .aot files cannot. A builder that found
    // nothing left to build, or no room in the queue, writes no line.
    if let Some((images, ok, skipped, failed)) = build_queued(&dir, rebuild, &me, sync) {
        if let Some(done) = std::env::var_os("MACLATOR_AOT_DONE_FILE") {
            let pid = std::process::id();
            write_done(std::path::Path::new(&done), pid, &format!("aot-build pid={pid} images={images} ok={ok} skipped={skipped} failed={failed}\n"));
        }
    }
    if !sync {
        unsafe { libc::_exit(0) };
    }
}

/// Wait for this process's own child `pid`, which ends at once. ECHILD: another thread's wait for any child took it first,
/// or the program ignores SIGCHLD and the kernel took it. Asked again and again, never slept on in the kernel: when the
/// program ignores SIGCHLD the kernel takes the child without waking a wait for it, until the program's last child is gone.
fn reap(pid: libc::pid_t) {
    loop {
        match unsafe { libc::waitpid(pid, std::ptr::null_mut(), libc::WNOHANG) } {
            0 => std::thread::sleep(std::time::Duration::from_millis(1)),
            -1 if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) => {}
            _ => return,
        }
    }
}

// ---- One build per image, one builder at a time ----
//
// Every exit used to fork a builder when the image had no translation it could load or its run had seen a block the
// profile lacked. A daemon that dies and is started again every few seconds therefore kept many builders running at
// once, each translating the same image again, and they took half of a small machine's CPU. Now:
//  * an image is built at most once per AOT format: its identity (`identity_prefix`: kind, UUID, path) has a build
//    record, and an image whose record says it was built, or that its build failed with this engine, is not built
//    again (a failure is retried by another engine, a build deferred for want of space or another passing reason, a
//    translation found missing or unloadable and an image found at another base, each after an hour or in a later
//    boot). Nor is one whose profile grew a little since, as most runs' does: only one whose profile has outgrown its
//    translation (AOT_GROWN_TIMES the blocks it was built from, and AOT_GROWN_MIN more), after an hour or in a later
//    boot too. A translation made in the first seconds of a boot lacks most of what the boot runs, but each rebuild at
//    least doubles what the last one covered, so an image is rebuilt a few times in its life and not at every exit.
//    The old translation is used until the new one replaces it, and by the processes that mapped it for as long as they
//    run;
//  * one builder at a time builds, per store: it holds `aot-builder.lock`. Up to AOT_QUEUE more wait their turn,
//    each holding one `aot-queue-<n>.lock`; a builder that finds the queue full waits for a place (`wait_turn`), up to
//    AOT_WAIT_PLACES of them, each holding one `aot-wait-<n>.lock` (a program that runs once in a boot asks once); a
//    request that finds those taken too, or whose waits run out, is dropped (a later exit asks again). A waiting builder
//    keeps nothing of a volume that may be unmounted (volumes.rs);
//  * a builder holds a write lock on each image record it took, while it waits and while it builds, so a second
//    request for an image that is queued or being built is a no-op. The kernel drops a dead process's locks, so a
//    builder that dies leaves no image held: its record says "building" with its lock free, which the next request
//    reads as a builder that died, and builds again, at most AOT_MAX_ATTEMPTS times per engine and boot;
//  * the builder keeps nothing the program had open (a lock file, a socket), runs at background priority, and is
//    ended after AOT_BUILD_CPU_S of CPU (a build that loops) or AOT_BUILD_WALL_S of time (one that is stuck).
// The locks are fcntl record locks on files of ours (0600, in the store's 0700 directory, never followed through a
// symlink). Rosetta's oahd translates each binary once and keeps it; this keeps that rule in the store, which every
// engine sharing it reads. Each format has a translation file of its own (`file_for`), as it has a record, so two formats
// in one store (one process's commpage redirected, another's in place) do not replace each other's file. An engine that
// predates the format in the name reads neither (TRANSLATOR_VERSION).

/// Builders that may wait while one builds, per store.
const AOT_QUEUE: usize = 2;
/// Builders that may wait for a place in the queue when every place is taken, per store (`wait_turn`).
const AOT_WAIT_PLACES: usize = 8;
/// How long a waiting builder waits while one and the same builder has the turn, before it gives up (a later exit asks
/// again). The wait starts again when the turn passes to another builder: the queue then moves, and has no order, so a
/// builder that came later may get the turn first.
const AOT_QUEUE_WAIT: std::time::Duration = std::time::Duration::from_secs(20 * 60);
/// The longest a builder waits in all, however often the turn passes: room for the AOT_QUEUE + AOT_WAIT_PLACES builders
/// that can be ahead of it at some ten minutes each (a shared cache's build).
const AOT_WAIT_MAX: std::time::Duration = std::time::Duration::from_secs(2 * 60 * 60);

/// AOT_QUEUE_WAIT, or in tests the wait MCL_TEST_QUEUE_WAIT_MS gives, so a test sees a waiting builder give up.
fn queue_wait() -> std::time::Duration {
    #[cfg(test)]
    if let Some(ms) = std::env::var("MCL_TEST_QUEUE_WAIT_MS").ok().and_then(|v| v.parse::<u64>().ok()) {
        return std::time::Duration::from_millis(ms);
    }
    AOT_QUEUE_WAIT
}

/// AOT_WAIT_MAX, or in tests what MCL_TEST_WAIT_MAX_MS gives.
fn wait_max() -> std::time::Duration {
    #[cfg(test)]
    if let Some(ms) = std::env::var("MCL_TEST_WAIT_MAX_MS").ok().and_then(|v| v.parse::<u64>().ok()) {
        return std::time::Duration::from_millis(ms);
    }
    AOT_WAIT_MAX
}
/// A builder that has used this much CPU is ended (SIGXCPU: a build that loops), and its images count one attempt each.
/// CPU, not time: a builder at background priority on a busy machine may take long without being stuck.
const AOT_BUILD_CPU_S: u64 = 20 * 60;
/// A builder still building after this long is ended (SIGALRM: one blocked without using CPU), its images counting an
/// attempt each.
const AOT_BUILD_WALL_S: u32 = 3 * 60 * 60;
/// Builds of one image by one engine that may die before the image is left alone for that engine.
const AOT_MAX_ATTEMPTS: u32 = 2;
/// Below this much free space in the store nothing is built (nor forked): a translation runs to tens of MiB.
const AOT_MIN_FREE: u64 = 256 << 20;
/// A deferred build (no space, no descriptors or memory), a translation found missing or unloadable since it was built,
/// and another engine's failed or dead build are tried again after this long, or in a later boot.
const AOT_RETRY_S: u64 = 60 * 60;
/// How far an image's profile must have grown past the one its translation was built from for the image to be built again:
/// to this many times the blocks, and by at least AOT_GROWN_MIN blocks (a small program's profile doubles with a few
/// blocks, which are not worth a builder).
const AOT_GROWN_TIMES: usize = 2;
const AOT_GROWN_MIN: usize = 1024;
/// A builder's temporary file this old belongs to a builder that died: no builder lives longer (its queue wait and its
/// wall deadline), so one paused (a guest suspended) is not swept from under it.
const AOT_TMP_STALE_S: u64 = AOT_WAIT_MAX.as_secs() + AOT_BUILD_WALL_S as u64 + 60 * 60;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BuildState {
    Built,
    Failed,
    Building,
    /// Failed for a reason that passes: no space, no descriptors, no memory.
    Deferred,
    /// Claimed, then given up before it began, its turn not come (`wait_turn`): as no record, due at once.
    Dropped,
}

impl BuildState {
    fn word(self) -> &'static str {
        match self {
            BuildState::Built => "built",
            BuildState::Failed => "failed",
            BuildState::Building => "building",
            BuildState::Deferred => "deferred",
            BuildState::Dropped => "dropped",
        }
    }
    fn from_word(w: &str) -> Option<Self> {
        Some(match w {
            "built" => BuildState::Built,
            "failed" => BuildState::Failed,
            "building" => BuildState::Building,
            "deferred" => BuildState::Deferred,
            "dropped" => BuildState::Dropped,
            _ => return None,
        })
    }
}

/// One image identity's build record, one line in `<identity>.<format>.build`, ending in a checksum of the rest so a
/// torn write reads as no record (which costs one build at most).
#[derive(Clone, Debug, PartialEq, Eq)]
struct BuildRecord {
    state: BuildState,
    /// The engine that wrote it (`engine_id`).
    engine: String,
    /// The base the image was at (`Image::start`).
    base: u64,
    /// The boot it was written in (kern.bootsessionuuid; empty when unknown).
    boot: String,
    /// Builds of this image by this engine begun so far, the one in progress included.
    attempts: u32,
    /// Seconds since the epoch.
    time: u64,
    pid: u32,
    /// Blocks in the profile it was built from.
    blocks: usize,
    /// Why it was dropped (one word, spaces as dashes), or REBUILD for a build begun with a translation of the image
    /// already in the store; else empty and not written.
    why: String,
}

/// `BuildRecord::why` of a build that replaces a translation the store has: a translation found beside such a record may be
/// the old one, so it does not show that this build published.
const REBUILD: &str = "rebuild";

impl BuildRecord {
    fn line(&self) -> String {
        let body = format!(
            "state={} engine={} base={:x} boot={} attempts={} time={} pid={} blocks={}",
            self.state.word(),
            self.engine,
            self.base,
            self.boot,
            self.attempts,
            self.time,
            self.pid,
            self.blocks
        );
        let body = if self.why.is_empty() { body } else { format!("{body} why={}", self.why) };
        let sum = fnv(&[body.as_bytes()]);
        format!("{body} sum={sum}\n")
    }

    fn parse(bytes: &[u8]) -> Option<Self> {
        let line = std::str::from_utf8(bytes).ok()?.split_once('\n')?.0;
        let (body, sum) = line.rsplit_once(" sum=")?;
        if fnv(&[body.as_bytes()]) != sum {
            return None;
        }
        let mut fields = body.split(' ').map(|f| f.split_once('='));
        let mut next = |name: &str| match fields.next() {
            Some(Some((k, v))) if k == name => Some(v.to_string()),
            _ => None,
        };
        let state = BuildState::from_word(&next("state")?)?;
        let engine = next("engine")?;
        let base = u64::from_str_radix(&next("base")?, 16).ok()?;
        let boot = next("boot")?;
        let attempts = next("attempts")?.parse().ok()?;
        let time = next("time")?.parse().ok()?;
        let pid = next("pid")?.parse().ok()?;
        let blocks = next("blocks")?.parse().ok()?;
        let why = next("why").unwrap_or_default();
        Some(BuildRecord { state, engine, base, boot, attempts, time, pid, blocks, why })
    }

    /// Whether a translation built as this record says has been outgrown by a profile that now holds `blocks` blocks.
    fn outgrown(&self, blocks: usize) -> bool {
        blocks / AOT_GROWN_TIMES >= self.blocks && blocks - self.blocks >= AOT_GROWN_MIN
    }
}

/// Who is asking whether an image is due: this engine, in this boot, now.
#[derive(Clone, Debug)]
struct Asker {
    engine: String,
    boot: String,
    now: u64,
}

impl Asker {
    fn now() -> Self {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        #[cfg(test)]
        if let Ok(boot) = std::env::var("MCL_TEST_BOOT") {
            return Asker { engine: engine_id(), boot, now };
        }
        Asker { engine: engine_id(), boot: crate::cache::boot_session_uuid().unwrap_or_default(), now }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Due {
    /// Build it; `attempts` builds of it by this engine began before and died.
    Yes { attempts: u32 },
    No(&'static str),
}

/// Whether the image at `base` is due a build, from its record (read under its lock, or as a hint before forking)
/// and whether a translation of this format for this base is in the store that need not be made again (`due`).
fn build_due(rec: Option<&BuildRecord>, me: &Asker, base: u64, loadable: bool) -> Due {
    let Some(r) = rec else { return Due::Yes { attempts: 0 } };
    let later_boot = !me.boot.is_empty() && !r.boot.is_empty() && r.boot != me.boot;
    let retry_due = later_boot || me.now >= r.time.saturating_add(AOT_RETRY_S);
    match r.state {
        // Its file is gone or cannot be loaded: the store was cleared, a run of the image at another base retired it
        // (a profile written for that base retires the other bases' entries), or it was torn. Built again, but not at
        // once: an image that alternates between two bases would otherwise be built again after every run of the other.
        BuildState::Built if r.base == base => {
            if loadable {
                Due::No("built")
            } else if retry_due {
                Due::Yes { attempts: 0 }
            } else {
                Due::No("built, and its file gone, unloadable or outgrown since, within the hour")
            }
        }
        // It moved. In the same boot it is sliding from exec to exec, and a translation for this base would be
        // used by no later run; in a later boot this is where it lives now.
        // An hour later too: a record written when the boot could not be read must not keep a moved image unbuilt.
        BuildState::Built => {
            if retry_due {
                Due::Yes { attempts: 0 }
            } else {
                Due::No("built at another base within the hour")
            }
        }
        // Another engine tries a failure again, but not at once: two engines of one format taking turns in one store
        // would otherwise each build the failing image after every run of the other.
        BuildState::Failed => {
            if r.engine == me.engine {
                Due::No("its build failed with this engine")
            } else if retry_due {
                Due::Yes { attempts: 0 }
            } else {
                Due::No("its build failed with another engine within the hour")
            }
        }
        BuildState::Deferred => {
            if retry_due {
                Due::Yes { attempts: 0 }
            } else {
                Due::No("its build was deferred within the hour")
            }
        }
        // A builder claimed it and gave up waiting for its turn: as no record, asked again at once.
        BuildState::Dropped => Due::Yes { attempts: 0 },
        // Read with its lock free: the builder that wrote it is gone, killed or ended by its deadline, or by a reboot.
        // After AOT_MAX_ATTEMPTS in one boot it is left until a later boot or another engine: a builder that dies
        // because the machine is too busy may get through in another boot, and one that dies of the image itself
        // dies AOT_MAX_ATTEMPTS times a boot at most.
        BuildState::Building => {
            if loadable && r.base == base && r.why != REBUILD {
                // It published before it died, between the rename and the record.
                Due::No("built")
            } else if later_boot {
                Due::Yes { attempts: 0 }
            } else if r.engine != me.engine {
                if retry_due {
                    Due::Yes { attempts: 0 }
                } else {
                    Due::No("another engine's builder died within the hour")
                }
            } else if r.attempts >= AOT_MAX_ATTEMPTS {
                Due::No("its builder died every time")
            } else {
                Due::Yes { attempts: r.attempts }
            }
        }
    }
}

/// The translation format: what decides whether a file can be loaded (`cache_layout`).
fn format_tag() -> String {
    format!("v{TRANSLATOR_VERSION}-{:x}", flags_word())
}

/// The engine, for a build record: the format and this binary's LC_UUID, so a new build of the engine tries again
/// what an older one could not build.
fn engine_id() -> String {
    #[cfg(test)]
    if let Ok(id) = std::env::var("MCL_TEST_ENGINE_ID") {
        return id;
    }
    format!("{}-{}", format_tag(), own_uuid().map(|u| hex(&u)).unwrap_or_else(|| "nouuid".into()))
}

/// This binary's LC_UUID, read from its own Mach-O header in memory.
pub(crate) fn own_uuid() -> Option<[u8; 16]> {
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    if unsafe { libc::dladdr(own_uuid as *const libc::c_void, &mut info) } == 0 || info.dli_fbase.is_null() {
        return None;
    }
    let base = info.dli_fbase as u64;
    let rd = |o: u64| unsafe { std::ptr::read_unaligned((base + o) as *const u32) };
    // mach_header_64: magic, cputype, cpusubtype, filetype, ncmds at +16, sizeofcmds at +20; commands from +32.
    if rd(0) != 0xfeed_facf {
        return None;
    }
    let (ncmds, end) = (rd(16), 32 + rd(20) as u64);
    let mut off = 32u64;
    for _ in 0..ncmds.min(4096) {
        let (cmd, size) = (rd(off), rd(off + 4) as u64);
        if size < 8 || off + size > end {
            return None;
        }
        if cmd == 0x1b && size >= 24 {
            let mut uuid = [0u8; 16];
            uuid.copy_from_slice(unsafe { std::slice::from_raw_parts((base + off + 8) as *const u8, 16) });
            return Some(uuid);
        }
        off += size;
    }
    None
}

fn record_path(dir: &std::path::Path, img: &Image) -> std::path::PathBuf {
    let identity = identity_prefix(&img.key).unwrap_or(&img.key);
    dir.join(format!("{identity}.{}.build", format_tag()))
}

/// Open a file of the store's bookkeeping (a build record or a lock), made 0600 if `create`; refused unless it is a
/// regular file of ours that no one else can write, reached without a symlink.
fn open_store_file(path: &std::path::Path, create: bool) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(create)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)?;
    let md = f.metadata()?;
    if !(md.is_file() && owned(&md, unsafe { libc::geteuid() })) {
        return Err(std::io::Error::other("not a file of ours alone"));
    }
    Ok(f)
}

fn whole_file_lock(kind: libc::c_short) -> libc::flock {
    let mut l: libc::flock = unsafe { std::mem::zeroed() };
    l.l_type = kind;
    l.l_whence = libc::SEEK_SET as libc::c_short;
    l
}

/// Take the write lock on all of `f` if no other process holds a lock on it. Locks are this process's: closing any
/// descriptor of the file in this process drops them, so a file locked here is opened nowhere else in the process.
fn try_lock(f: &std::fs::File) -> bool {
    use std::os::unix::io::AsRawFd;
    let mut l = whole_file_lock(libc::F_WRLCK as libc::c_short);
    unsafe { libc::fcntl(f.as_raw_fd(), libc::F_SETLK, &mut l) == 0 }
}

/// Whether another process holds a lock on `f`. When the kernel cannot say, the answer is yes: the caller then leaves
/// the file alone, which costs at most a build this exit does not ask for.
fn locked_elsewhere(f: &std::fs::File) -> bool {
    lock_holder(f) != Ok(None)
}

/// The process that holds a lock on `f`, None when no other process does. Err: the kernel cannot say.
fn lock_holder(f: &std::fs::File) -> Result<Option<libc::pid_t>, ()> {
    use std::os::unix::io::AsRawFd;
    let mut l = whole_file_lock(libc::F_WRLCK as libc::c_short);
    match unsafe { libc::fcntl(f.as_raw_fd(), libc::F_GETLK, &mut l) } {
        0 => Ok((l.l_type != libc::F_UNLCK as libc::c_short).then_some(l.l_pid)),
        _ => Err(()),
    }
}

fn read_record(f: &std::fs::File) -> Option<BuildRecord> {
    use std::os::unix::fs::FileExt;
    let mut buf = [0u8; 512];
    let n = f.read_at(&mut buf, 0).ok()?;
    BuildRecord::parse(&buf[..n])
}

/// Replace the record in `f` (whose lock this process holds): one write of a line under 512 bytes, then the file cut
/// to it.
fn write_record(f: &std::fs::File, r: &BuildRecord) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let line = r.line();
    f.write_all_at(line.as_bytes(), 0)?;
    f.set_len(line.len() as u64)
}

/// Whether the store holds a translation this engine would load for `img`: every check `load_file` makes before it
/// copies the code (`validated`). Not a file of another engine's format, a torn or truncated one, one whose index is
/// damaged, or one not ours alone.
fn aot_loadable(own: &crate::syscalls::OwnDescriptors, img: &Image) -> bool {
    validated(own, &file_for(img, "aot"), img.start, img.end).is_ok_and(|v| v.is_some())
}

/// Whether the store has a translation of `img`: this run loaded it (its index is not read again), or it could.
fn has_translation(own: &crate::syscalls::OwnDescriptors, img: &Image) -> bool {
    img.cached || aot_loadable(own, img)
}

/// Whether `img` is due a build now that its profile holds `blocks` blocks: a translation the profile has outgrown is built
/// again as a missing one is, after the hour or in a later boot. An image this run ran from its translation, whose record is
/// of the image at another base, is not due: that says nothing of this translation. (One with no record at all is not asked
/// about, `wants_build`; one whose record cannot be read is built once more, as any is, and has a record then.)
fn due(rec: Option<&BuildRecord>, me: &Asker, img: &Image, blocks: usize, has_translation: bool) -> Due {
    if img.cached && rec.is_some_and(|r| r.base != img.start) {
        return Due::No("built");
    }
    // A first build whose builder published before it died is a finished one.
    let published = rec
        .filter(|r| has_translation && r.state == BuildState::Building && r.base == img.start && r.why != REBUILD)
        .map(|r| BuildRecord { state: BuildState::Built, ..r.clone() });
    let rec = published.as_ref().or(rec);
    build_due(rec, me, img.start, has_translation && !rec.is_some_and(|r| r.outgrown(blocks)))
}

/// Before forking: whether `img`, whose profile holds `blocks` blocks, is worth a builder (its record says it is due, and no
/// builder holds it).
fn wants_build(own: &crate::syscalls::OwnDescriptors, dir: &std::path::Path, img: &Image, blocks: usize, me: &Asker) -> bool {
    let why = match open_store_file(&record_path(dir, img), false) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return !img.cached,
        Err(_) => "its build record is not a file of ours",
        Ok(f) if locked_elsewhere(&f) => "a builder holds it",
        Ok(f) => match due(read_record(&f).as_ref(), me, img, blocks, has_translation(own, img)) {
            Due::Yes { .. } => return true,
            Due::No(why) => why,
        },
    };
    trace_build(format_args!("{}: not building ({why})", img.name));
    false
}

/// Before forking: whether a builder is building, every place in the queue is taken and every place waiting for one.
fn queue_full(dir: &std::path::Path) -> bool {
    let held = |name: &str| open_store_file(&dir.join(name), false).is_ok_and(|f| locked_elsewhere(&f));
    held("aot-builder.lock")
        && (0..AOT_QUEUE).all(|i| held(&format!("aot-queue-{i}.lock")))
        && (0..AOT_WAIT_PLACES).all(|i| held(&format!("aot-wait-{i}.lock")))
}

/// Whether the store's volume has AOT_MIN_FREE free. When it cannot be read, yes: the build then fails or not on
/// its own, and a failure for want of space is recorded as such.
fn has_room(dir: &std::path::Path) -> bool {
    #[cfg(test)]
    if let Some(free) = std::env::var("MCL_TEST_FREE_BYTES").ok().and_then(|v| v.parse::<u64>().ok()) {
        return free >= AOT_MIN_FREE;
    }
    // A test's store has no room while the file it names exists.
    #[cfg(test)]
    if let Some(p) = std::env::var_os("MCL_TEST_NO_ROOM_IF") {
        return !std::path::Path::new(&p).exists();
    }
    use std::os::unix::ffi::OsStrExt;
    let Ok(c) = std::ffi::CString::new(dir.as_os_str().as_bytes()) else { return true };
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut st) } != 0 {
        return true;
    }
    // ST_RDONLY (1): a store on a read-only volume has no room, so no exit forks a builder that can record nothing.
    st.f_flag & 1 == 0 && (st.f_bavail as u64).saturating_mul(st.f_frsize as u64) >= AOT_MIN_FREE
}

fn trace_build(what: std::fmt::Arguments) {
    if std::env::var_os("MACLATOR_TRACE").is_some() || std::env::var_os("MACLATOR_STATS").is_some() {
        eprintln!("[maclator] aot: {what}");
    }
}

/// The builder process, once forked: in its own session at background priority (CPU and I/O); every signal it can
/// take at its default action and unblocked, so it ends when it is told to (it runs no guest code, so the guest's
/// handlers, which the fork kept, would only swallow a SIGTERM or a deadline's signal), but SIGUSR1/SIGUSR2, which are
/// the translator's own dumps, and SIGXFSZ, ignored; no core file; the program's limit on a file's size raised; nothing the program had open but stdio and the dump pipe (a builder that
/// kept them would hold the program's lock files and sockets while it waits and builds, and a restarted program could
/// not take them back); and an alarm that ends it if it has not got its turn and finished by then.
unsafe fn become_background_builder() {
    for sig in 1..32 {
        if !matches!(sig, libc::SIGKILL | libc::SIGSTOP | libc::SIGUSR1 | libc::SIGUSR2) {
            libc::signal(sig, libc::SIG_DFL);
        }
    }
    let mut none: libc::sigset_t = std::mem::zeroed();
    libc::sigemptyset(&mut none);
    libc::sigprocmask(libc::SIG_SETMASK, &none, std::ptr::null_mut());
    libc::setpriority(libc::PRIO_DARWIN_PROCESS, 0, libc::PRIO_DARWIN_BG);
    let no_core = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    libc::setrlimit(libc::RLIMIT_CORE, &no_core);
    // Room for a descriptor per claimed image and the locks, whatever soft limit the program ran with.
    let mut files: libc::rlimit = std::mem::zeroed();
    if libc::getrlimit(libc::RLIMIT_NOFILE, &mut files) == 0 && files.rlim_cur < 1024 {
        files.rlim_cur = files.rlim_max.min(1024);
        libc::setrlimit(libc::RLIMIT_NOFILE, &files);
    }
    // Nor its limit on a file's size: a translation runs to tens of MiB. Where even the hard limit is too small, the write
    // fails (EFBIG) rather than ending the builder by SIGXFSZ.
    let mut size: libc::rlimit = std::mem::zeroed();
    if libc::getrlimit(libc::RLIMIT_FSIZE, &mut size) == 0 && size.rlim_cur < size.rlim_max {
        size.rlim_cur = size.rlim_max;
        libc::setrlimit(libc::RLIMIT_FSIZE, &size);
    }
    libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
    libc::alarm(AOT_WAIT_MAX.as_secs() as libc::c_uint + AOT_BUILD_WALL_S);
}

/// Close every descriptor above stdio but those in `keep`: those /dev/fd lists (the listing's own descriptor is closed
/// before the others are), or, when no descriptor is free to list them with, every number up to the soft limit.
fn close_inherited(keep: &[i32]) {
    let fds: Vec<i32> = match std::fs::read_dir("/dev/fd") {
        Ok(rd) => rd.flatten().filter_map(|e| e.file_name().to_str()?.parse().ok()).collect(),
        Err(_) => {
            let mut l: libc::rlimit = unsafe { std::mem::zeroed() };
            let top = if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut l) } == 0 { l.rlim_cur.min(1 << 16) as i32 } else { 1 << 16 };
            (3..top).collect()
        }
    };
    for fd in fds {
        if fd > 2 && !keep.contains(&fd) {
            unsafe { libc::close(fd) };
        }
    }
}

/// Once the builder has its turn: at most AOT_BUILD_CPU_S more of CPU (SIGXCPU, at its default action, ends it) and
/// AOT_BUILD_WALL_S of time (SIGALRM).
unsafe fn set_build_deadline() {
    let mut used: libc::rusage = std::mem::zeroed();
    libc::getrusage(libc::RUSAGE_SELF, &mut used);
    let spent = (used.ru_utime.tv_sec + used.ru_stime.tv_sec).max(0) as u64;
    let mut lim: libc::rlimit = std::mem::zeroed();
    libc::getrlimit(libc::RLIMIT_CPU, &mut lim);
    let want = spent.saturating_add(AOT_BUILD_CPU_S) as libc::rlim_t;
    lim.rlim_cur = want.min(lim.rlim_max);
    libc::setrlimit(libc::RLIMIT_CPU, &lim);
    libc::alarm(AOT_BUILD_WALL_S);
}

/// An image this builder holds: the open (and locked) record, the builds begun before, whether the record was empty
/// (made by this claim, or left empty by an earlier one), and whether the store has a translation of the image already.
struct Claim {
    file: std::fs::File,
    attempts: u32,
    empty: bool,
    rebuild: bool,
}

/// Take `img`'s record and decide under its lock (its profile holds `blocks` blocks). None: another builder holds it, or it
/// is not due.
fn claim(dir: &std::path::Path, img: &Image, blocks: usize, me: &Asker) -> Option<Claim> {
    let own = crate::syscalls::own_descriptor_section();
    let f = open_store_file(&record_path(dir, img), true).ok()?;
    if !try_lock(&f) {
        trace_build(format_args!("{}: not building (a builder holds it)", img.name));
        return None;
    }
    let rec = read_record(&f);
    let rebuild = has_translation(&own, img);
    match due(rec.as_ref(), me, img, blocks, rebuild) {
        Due::Yes { attempts } => Some(Claim { empty: f.metadata().is_ok_and(|m| m.len() == 0), file: f, attempts, rebuild }),
        Due::No(why) => {
            trace_build(format_args!("{}: not building ({why})", img.name));
            None
        }
    }
}

enum Turn {
    Mine(std::fs::File),
    Dropped(&'static str),
}

/// How often a builder that found every place in the queue taken looks for one again.
const AOT_PLACE_POLL: std::time::Duration = std::time::Duration::from_secs(1);

/// Take a free one of `<prefix>-0.lock` .. `<prefix>-<n-1>.lock` in `dir`, if any is free.
fn take_place(dir: &std::path::Path, prefix: &str, n: usize) -> Option<std::fs::File> {
    (0..n).find_map(|i| open_store_file(&dir.join(format!("{prefix}-{i}.lock")), true).ok().filter(try_lock))
}

/// How long a waiting builder goes on waiting: `each` while one builder has the turn, and never past `last`.
struct Patience {
    each: std::time::Duration,
    end: std::time::Instant,
    last: std::time::Instant,
    holder: Option<libc::pid_t>,
}

impl Patience {
    fn new(each: std::time::Duration, most: std::time::Duration) -> Self {
        let now = std::time::Instant::now();
        Patience { each, end: now + each, last: now + most, holder: None }
    }

    /// Whether the wait is over; it starts again when another builder has the turn (holds `lock`) than when last asked.
    fn over(&mut self, lock: &std::fs::File) -> bool {
        self.over_at(std::time::Instant::now(), lock_holder(lock))
    }

    fn over_at(&mut self, now: std::time::Instant, holder: Result<Option<libc::pid_t>, ()>) -> bool {
        if let Ok(Some(pid)) = holder {
            if self.holder.is_some_and(|h| h != pid) {
                self.end = now + self.each;
            }
            self.holder = Some(pid);
        }
        now >= self.end || now >= self.last
    }
}

/// Wait for this builder's turn: `aot-builder.lock`, at once, or from a place in the queue for at most `wait` while one
/// builder has it (`Patience`). When every place in the queue is taken, a forked builder (`overflow`) does not give up: it
/// takes one of AOT_WAIT_PLACES places waiting for a place in the queue (`aot-wait-<n>.lock`), waits there for one in the
/// same way, and then waits in the queue afresh; in all it waits at most AOT_WAIT_MAX. Its program's exit may have been the
/// image's only request this boot (a program that runs once), and a request dropped then was not built until a later boot;
/// Rosetta's oahd likewise keeps every request until its translation is made. The waiting places bound how many forked copies of exited programs wait at once, each
/// holding its program's memory; with every one taken the request is dropped (and the exiting program forks nothing:
/// queue_full). In-process builds (MACLATOR_AOT_SYNC) do not wait for a place, nor past `wait` in all: the exit would wait
/// with them. A builder that keeps a volume from being unmounted (`wait` None: volumes::let_go) does not wait at all: a later
/// exit asks again.
fn wait_turn(dir: &std::path::Path, wait: Option<std::time::Duration>, overflow: bool) -> Turn {
    let lock = match open_store_file(&dir.join("aot-builder.lock"), true) {
        Ok(lock) => lock,
        // Only open_store_file's own refusal says the file is not ours alone; any other failure (no descriptor free, say)
        // is the open's, and a dropped request's record says which.
        Err(e) if e.raw_os_error().is_none() => return Turn::Dropped("the builder lock is not a file of ours"),
        Err(_) => return Turn::Dropped("the builder lock could not be opened"),
    };
    if try_lock(&lock) {
        return Turn::Mine(lock);
    }
    let Some(wait) = wait else {
        return Turn::Dropped("a volume its program ran from could not be unmounted while it waits");
    };
    let mut patience = Patience::new(wait, if overflow { wait_max() } else { wait });
    let place = match take_place(dir, "aot-queue", AOT_QUEUE) {
        Some(p) => p,
        None if !overflow => return Turn::Dropped("the queue is full"),
        None => {
            let Some(waiting) = take_place(dir, "aot-wait", AOT_WAIT_PLACES) else {
                return Turn::Dropped("the queue and every place waiting for it are full");
            };
            loop {
                if let Some(p) = take_place(dir, "aot-queue", AOT_QUEUE) {
                    drop(waiting);
                    break p;
                }
                // The store removed (cleared) while this builder waited: nothing to build into.
                if patience.over(&lock) || !dir.is_dir() {
                    return Turn::Dropped("no place in the queue came");
                }
                std::thread::sleep(AOT_PLACE_POLL);
            }
        }
    };
    patience.end = std::time::Instant::now() + wait;
    while !patience.over(&lock) {
        std::thread::sleep(std::time::Duration::from_millis(200));
        if try_lock(&lock) {
            drop(place);
            return Turn::Mine(lock);
        }
    }
    Turn::Dropped("its turn did not come")
}

/// A builder's temporary file, `<key>.aot.<pid>.tmp` (or `<key>.aot.tmp` from before upstream #7), or a save's,
/// `<key>.profile.<pid>.tmp`.
fn is_store_tmp(name: &str) -> bool {
    let Some(s) = name.strip_suffix(".tmp") else { return false };
    if s.ends_with(".aot") {
        return true;
    }
    s.rsplit_once('.')
        .is_some_and(|(stem, pid)| (stem.ends_with(".aot") || stem.ends_with(".profile")) && !pid.is_empty() && pid.bytes().all(|b| b.is_ascii_digit()))
}

/// Remove the temporary files of builders and saves that died: older than AOT_TMP_STALE_S (no live builder's is that old,
/// and a save writes its own at once). How many went.
fn sweep_stale_tmps(dir: &std::path::Path) -> usize {
    let Ok(rd) = std::fs::read_dir(dir) else { return 0 };
    let now = std::time::SystemTime::now();
    let mut gone = 0;
    for ent in rd.flatten() {
        let name = ent.file_name();
        let Some(name) = name.to_str() else { continue };
        if !is_store_tmp(name) {
            continue;
        }
        let age = ent.metadata().and_then(|m| m.modified()).ok().and_then(|t| now.duration_since(t).ok());
        if age.is_some_and(|a| a.as_secs() >= AOT_TMP_STALE_S) && std::fs::remove_file(ent.path()).is_ok() {
            trace_build(format_args!("removed {name}, left by a process that died"));
            gone += 1;
        }
    }
    gone
}

/// A failure that passes: no space, no descriptors, no memory, interrupted, a file gone, a write the volume could not
/// complete, a program's own hard limit on a file's size (another program may have none). Such a build is deferred, not failed.
fn is_transient(e: &std::io::Error) -> bool {
    // ENOENT: the temporary file was removed before its rename (the store cleared under the builder). EIO: the volume could
    // not write the file back (a sync refused with it, say); a later run may find it well.
    matches!(
        e.raw_os_error(),
        Some(libc::ENOSPC | libc::EDQUOT | libc::EFBIG | libc::EMFILE | libc::ENFILE | libc::ENOMEM | libc::EAGAIN | libc::EINTR | libc::ENOENT | libc::EIO)
    )
}

/// Build the images this builder can claim, in its turn. None: it claimed none, or its turn did not come.
fn build_queued(dir: &std::path::Path, rebuild: Vec<(Image, BTreeSet<u64>)>, me: &Asker, sync: bool) -> Option<(usize, usize, usize, usize)> {
    // One claim per record: two images of one identity (at two bases) would lock one file twice, and closing either
    // descriptor would drop the lock both rely on.
    let mut seen = HashSet::new();
    let read = crate::jit::guest_reader();
    let claims: Vec<_> = rebuild
        .into_iter()
        // Before the de-duplication: a stale registration of a library must not stand in for a live copy of it.
        .filter(|(img, _)| still_there(img, &read))
        .filter(|(img, _)| seen.insert(record_path(dir, img)))
        .filter_map(|(img, prof)| claim(dir, &img, prof.len(), me).map(|c| (c, img, prof)))
        .collect();
    if claims.is_empty() {
        return None;
    }
    let wait = if sync || crate::volumes::let_go(&claims.iter().map(|(_, img, _)| (img.start, img.end)).collect::<Vec<_>>(), dir) {
        Some(queue_wait())
    } else {
        None
    };
    let lock = match wait_turn(dir, wait, !sync) {
        Turn::Mine(lock) => lock,
        Turn::Dropped(why) => {
            trace_build(format_args!("not building ({why})"));
            // A forked builder's empty record (this claim made it, or an earlier one left it) is not left empty: it says the
            // request was dropped and why, and reads as no record (asked again at the next exit). Any other is left as it
            // was: one that read as a record says what it said, and one this engine cannot read (torn, or a newer engine's)
            // is not ours to replace unbuilt. An in-process build (MACLATOR_AOT_SYNC, a test and development mode) writes
            // nothing here: its claims' descriptors are open in the table the guest shares, outside own_descriptor_section,
            // so a number may have been given another file while it waited.
            for (c, img, prof) in claims.iter().filter(|(c, ..)| c.empty && !sync) {
                let r = BuildRecord {
                    state: BuildState::Dropped,
                    engine: me.engine.clone(),
                    base: img.start,
                    boot: me.boot.clone(),
                    attempts: c.attempts,
                    time: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
                    pid: std::process::id(),
                    blocks: prof.len(),
                    why: why.replace(' ', "-"),
                };
                let _ = write_record(&c.file, &r);
            }
            return None;
        }
    };
    if !sync {
        unsafe { set_build_deadline() };
    }
    sweep_stale_tmps(dir);
    let (mut ok, mut skipped, mut failed) = (0usize, 0usize, 0usize);
    let images = claims.len();
    for (c, img, mut prof) in claims {
        // The profile as other runs have left it: this builder may have waited long for its turn.
        {
            let _own = crate::syscalls::own_descriptor_section();
            prof.extend(read_profile(&file_for(&img, "profile")));
        }
        let rec = |state| BuildRecord {
            state,
            engine: me.engine.clone(),
            base: img.start,
            boot: me.boot.clone(),
            attempts: c.attempts + 1,
            time: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
            pid: std::process::id(),
            blocks: prof.len(),
            why: if c.rebuild { REBUILD.into() } else { String::new() },
        };
        // Asked again for each image: the one before may have taken the room.
        if !has_room(dir) {
            let _ = write_record(&c.file, &rec(BuildState::Deferred));
            failed += 1;
            continue;
        }
        // A build it cannot record is not begun: a store that cannot take a line cannot take a translation, and
        // building without a record is building again at every exit.
        if write_record(&c.file, &rec(BuildState::Building)).is_err() {
            failed += 1;
            continue;
        }
        let state = match build(&img, &prof) {
            Ok(true) => {
                ok += 1;
                BuildState::Built
            }
            // Nothing could be read to translate, or the library is no longer mapped where it was registered: maybe
            // in another run, so deferred, not failed.
            Ok(false) => {
                skipped += 1;
                BuildState::Deferred
            }
            Err(e) => {
                failed += 1;
                if is_transient(&e) {
                    BuildState::Deferred
                } else {
                    BuildState::Failed
                }
            }
        };
        let _ = write_record(&c.file, &rec(state));
        trace_build(format_args!("{}: {}", img.name, state.word()));
        // Dropping the claim closes the record and frees the image.
    }
    drop(lock);
    Some((images, ok, skipped, failed))
}

/// The temporary file a builder writes its done line to, beside `done`. Builders inheriting one
/// MACLATOR_AOT_DONE_FILE each need their own, or one could rename another's half-written line into place.
fn done_tmp(done: &std::path::Path, pid: u32) -> std::path::PathBuf {
    let mut t = done.as_os_str().to_owned();
    t.push(format!(".{pid}.tmp"));
    t.into()
}

/// Write `line` to `done` whole: to this builder's temporary file, then by rename.
fn write_done(done: &std::path::Path, pid: u32, line: &str) {
    let tmp = done_tmp(done, pid);
    if std::fs::write(&tmp, line).is_err() || std::fs::rename(&tmp, done).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// Collect block starts reachable from `entries` via direct branches.
fn discover(entries: &[u64], start: u64, end: u64, read: &dyn Fn(u64) -> Option<u32>, limit: usize) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    let mut work: Vec<u64> = entries.to_vec();
    while let Some(pc) = work.pop() {
        if pc < start || pc >= end || pc & 3 != 0 || !out.insert(pc) || out.len() > limit {
            continue;
        }
        let mut cur = pc;
        for _ in 0..emit::MAX_BLOCK_INSNS {
            let Some(insn) = read(cur) else { break };
            if insn == 0 {
                break;
            }
            let next = cur + 4;
            let sext = |v: u64, n: u32| (((v << (64 - n)) as i64) >> (64 - n)) as u64;
            if insn & 0x7C00_0000 == 0x1400_0000 {
                let t = cur.wrapping_add(sext((insn & 0x03ff_ffff) as u64, 26) << 2);
                if insn & 0x8000_0000 != 0 {
                    work.push(next); // return point after BL
                } else {
                    work.push(t);
                }
                break;
            } else if insn & 0xFF00_0000 == 0x5400_0000 || insn & 0x7E00_0000 == 0x3400_0000 {
                work.push(cur.wrapping_add(sext(((insn >> 5) & 0x7ffff) as u64, 19) << 2));
                work.push(next);
                break;
            } else if insn & 0x7E00_0000 == 0x3600_0000 {
                work.push(cur.wrapping_add(sext(((insn >> 5) & 0x3fff) as u64, 14) << 2));
                work.push(next);
                break;
            } else if emit::is_terminator(insn) {
                if insn & 0xFE00_0000 == 0xD600_0000 && (insn >> 21) & 0xf == 1 {
                    work.push(next); // BLR returns here
                }
                if insn & 0xFFE0_001F == 0xD400_0001 {
                    work.push(next); // SVC continues
                }
                break;
            }
            cur = next;
        }
    }
    out
}

/// Open `p` for writing as a file only we can write, whatever the umask. `load_file` refuses an AOT file that
/// group or other can write, so one created 0664 under umask 0002 would be refused at every load and rebuilt at
/// every exit. A file left at `p` by an earlier process with our pid keeps its old mode, so the mode is set too.
fn create_private(p: &std::path::Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(p)?;
    f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    Ok(f)
}

/// Translate `img` and publish its AOT file. `Ok(false)`: no block could be read, so nothing was published.
fn build(img: &Image, profile: &BTreeSet<u64>) -> std::io::Result<bool> {
    #[cfg(test)]
    once_tests::build_hook(img, "start");
    let r = build_image(img, profile);
    #[cfg(test)]
    once_tests::build_hook(img, if r.is_ok() { "end" } else { "fail" });
    r
}

fn build_image(img: &Image, profile: &BTreeSet<u64>) -> std::io::Result<bool> {
    let read = crate::jit::guest_reader();
    if !still_there(img, &read) {
        return Ok(false);
    }
    let mut blocks: BTreeSet<u64> = profile.clone();
    if !img.entries.is_empty() {
        blocks.extend(discover(&img.entries, img.start, img.end, &read, 400_000));
    }
    // Profile-guided expansion: also follow direct branches from hot blocks.
    let hot: Vec<u64> = profile.iter().copied().collect();
    blocks.extend(discover(&hot, img.start, img.end, &read, profile.len() * 4 + 1000));
    // And what the translation this one replaces covers: the runs that loaded it noted none of that, so a profile that has
    // lost blocks (two exits writing it at once, a write cut off) lacks it for good. A new translation covers all of it or
    // is not made: not when the old one cannot be read just now, nor where the program has hidden a page of it (deferred).
    let own = crate::syscalls::own_descriptor_section();
    let old: Vec<u64> = match validated(&own, &file_for(img, "aot"), img.start, img.end) {
        Ok(Some((_, idx, ..))) => idx.chunks_exact(16).map(|entry| u64::from_le_bytes(entry[..8].try_into().unwrap())).collect(),
        Err(e) if e.kind() != std::io::ErrorKind::NotFound && is_transient(&e) => return Err(e),
        _ => Vec::new(),
    };
    drop(own);
    if old.iter().any(|&pc| read(pc).is_none()) {
        return Ok(false);
    }
    blocks.extend(&old);
    let blocks: Vec<u64> = blocks.into_iter().filter(|&pc| read(pc).is_some()).collect();
    if blocks.is_empty() {
        return Ok(false);
    }
    // Translate in chunks so a single assembler run stays manageable.
    let mut code: Vec<u8> = Vec::new();
    let mut index: Vec<(u64, u64)> = Vec::new();
    for chunk in blocks.chunks(4096) {
        let mut u = Unit::new(StubKind::Plain, crate::jit::commpage_checks());
        for &pc in chunk {
            let l = u.a.create_label();
            u.labels.insert(pc, l);
        }
        for &pc in chunk {
            emit::emit_block(&mut u, pc, &read);
        }
        u.finish();
        let base = code.len() as u64;
        let res = match u.a.assemble_options(base, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS) {
            Ok(r) => r,
            Err(_) => continue,
        };
        for &pc in chunk {
            if let Ok(ip) = res.label_ip(&u.labels[&pc]) {
                index.push((pc, ip));
            }
        }
        code.extend_from_slice(&res.inner.code_buffer);
        while code.len() % 16 != 0 {
            code.push(0xcc);
        }
    }
    if old.iter().any(|pc| index.binary_search_by_key(pc, |entry| entry.0).is_err()) {
        return Err(std::io::Error::other("the translation lacks blocks of the one it would replace"));
    }
    let path = file_for(img, "aot");
    // Several applications can finish simultaneously. Each builder writes its
    // own temporary file, then atomically replaces the complete cache.
    let tmp = path.with_extension(format!("aot.{}.tmp", std::process::id()));
    let mut hdr = Vec::new();
    hdr.extend_from_slice(MAGIC);
    hdr.extend_from_slice(&TRANSLATOR_VERSION.to_le_bytes());
    hdr.extend_from_slice(&flags_word().to_le_bytes());
    hdr.extend_from_slice(&(index.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(code.len() as u64).to_le_bytes());
    for (pc, off) in &index {
        hdr.extend_from_slice(&pc.to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
    }
    while hdr.len() < code_offset(index.len()) {
        hdr.push(0);
    }
    // One no run could load (larger than a load takes) is not published: it would replace a translation that runs load now,
    // and be found unloadable and built again every hour.
    if cache_layout(hdr[..32].try_into().unwrap(), (hdr.len() + code.len()) as u64).is_none() {
        return Err(std::io::Error::other("the translation is not one a run could load"));
    }
    let published = create_private(&tmp).and_then(|mut f| {
        f.write_all(&hdr)?;
        f.write_all(&code)?;
        // On the disk before it is published: renamed first, a crash of the system could leave a published file whose
        // code was never written, and a load checks a file's header and index, not its code.
        synced(&f, &tmp)?;
        drop(f);
        renamed_into_place(&tmp, &path)
    });
    // A file that was not published is removed: nothing else ever removes a temporary file (retirement leaves every
    // write in flight alone), so one left by a failed write or rename stayed in the store for good, and on a full
    // volume it was often a large part of a translation.
    if let Err(e) = published {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    // This image is now cached for the base it is loaded at; anything cached for a base it will never be at
    // again is dead weight. Without this the store grows by one entry per slid exec, for ever.
    retire_superseded(&cache_dir(), &img.key, "build");
    Ok(true)
}

/// Flush the temporary file `tmp`, open as `f`, to the disk: fcntl F_FULLFSYNC, the call fsync(2) names for data that must
/// reach permanent storage; where the file system does not take it (ENOTSUP: an SMB volume), fsync, as Go's os.File.Sync
/// does on Apple's systems. Any other error (EIO) is the file's, and it is not published. Interrupted calls are made again.
fn synced(f: &std::fs::File, tmp: &std::path::Path) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;
    let fd = f.as_raw_fd();
    let again = |call: &dyn Fn() -> i32| loop {
        if call() == 0 {
            return 0;
        }
        let e = std::io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO);
        if e != libc::EINTR {
            return e;
        }
    };
    // Tests: MCL_TEST_FULLFSYNC_ERRNO=<n> makes F_FULLFSYNC fail with errno n.
    #[cfg(test)]
    let forced = std::env::var("MCL_TEST_FULLFSYNC_ERRNO").ok().and_then(|v| v.parse::<i32>().ok());
    #[cfg(not(test))]
    let forced: Option<i32> = None;
    let full = forced.unwrap_or_else(|| again(&|| unsafe { libc::fcntl(fd, libc::F_FULLFSYNC) }));
    let how = match full {
        0 => "F_FULLFSYNC",
        libc::ENOTSUP => match again(&|| unsafe { libc::fsync(fd) }) {
            0 => "fsync",
            e => return Err(std::io::Error::from_raw_os_error(e)),
        },
        e => {
            #[cfg(test)]
            map_tests::publish_hook(&format!("sync-failed {e}"), tmp);
            return Err(std::io::Error::from_raw_os_error(e));
        }
    };
    #[cfg(test)]
    map_tests::publish_hook(&format!("synced {how}"), tmp);
    #[cfg(not(test))]
    let _ = (tmp, how);
    Ok(())
}

/// Publish the temporary file `tmp` at `path`, by rename.
fn renamed_into_place(tmp: &std::path::Path, path: &std::path::Path) -> std::io::Result<()> {
    std::fs::rename(tmp, path)?;
    #[cfg(test)]
    map_tests::publish_hook("published", tmp);
    Ok(())
}

/// Whether a library is still the one its key names. It was registered when dyld mapped it (`register_image_at`), and
/// it may have been unmapped since and another mapped at its addresses; its code must not be published under the other's
/// UUID. Read from the Mach-O header at its start, where dyld maps a library's __TEXT. Other kinds are not unmapped.
fn still_there(img: &Image, read: &dyn Fn(u64) -> Option<u32>) -> bool {
    let Some(uuid) = img.key.strip_prefix("lib-").and_then(|k| k.split('-').next()) else { return true };
    let at = img.start;
    if read(at) != Some(0xfeed_facf) || read(at + 4) != Some(0x0100_000c) {
        return false;
    }
    let Some(ncmds) = read(at + 16) else { return false };
    let mut off = 32u64;
    for _ in 0..ncmds.min(512) {
        let (Some(cmd), Some(size)) = (read(at + off), read(at + off + 4)) else { return false };
        let size = size as u64;
        if size < 8 || off + size > 0x4000 {
            return false;
        }
        if cmd == 0x1b && size >= 24 {
            let mut bytes = Vec::with_capacity(16);
            for i in 0..4 {
                let Some(w) = read(at + off + 8 + 4 * i) else { return false };
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            return hex(&bytes) == uuid;
        }
        off += size;
    }
    false
}

/// `maclator --aot <exe>`: translate the main executable ahead of time
/// without running it.
pub fn build_standalone(path: &str) -> std::io::Result<usize> {
    let m = crate::macho::MachO::open_arm64(path, false)?;
    let (lo, hi) = m.vm_range();
    let file = std::fs::File::open(path)?;
    use std::os::unix::io::AsRawFd;
    let slide = crate::loader::MAIN_BASE.wrapping_sub(lo);
    // Map __TEXT read-only at the runtime address.
    for seg in &m.segments {
        if seg.name != "__TEXT" {
            continue;
        }
        let addr = seg.vmaddr.wrapping_add(slide);
        let p = unsafe {
            libc::mmap(addr as *mut _, seg.filesize as usize, libc::PROT_READ, libc::MAP_PRIVATE | libc::MAP_FIXED, file.as_raw_fd(), (m.slice_offset + seg.fileoff) as i64)
        };
        if p as u64 != addr {
            return Err(std::io::Error::last_os_error());
        }
    }
    let entries = function_starts(path, &m, slide);
    let img_start = lo.wrapping_add(slide);
    let img_end = hi.wrapping_add(slide);
    let key = image_key("main", &m.uuid, path, img_start);
    let img = Image { name: path.to_string(), key, start: img_start, end: img_end, entries, loaded: false, cached: false, changed: false };
    if !owned_dir(&cache_dir(), unsafe { libc::geteuid() }) {
        return Err(std::io::Error::other("the cache directory is not ours alone"));
    }
    // In a builder's turn, like any other: one that published meanwhile would otherwise be replaced by a translation made
    // without what it covers.
    let _turn = builder_turn(&cache_dir())?;
    let prof = read_profile(&file_for(&img, "profile"));
    build(&img, &prof)?;
    let n = load_count(&file_for(&img, "aot"));
    Ok(n)
}

/// The builder lock, waited for however long the builder that has it takes (a command run by hand can be interrupted).
fn builder_turn(dir: &std::path::Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::io::AsRawFd;
    let lock = open_store_file(&dir.join("aot-builder.lock"), true)?;
    if !try_lock(&lock) {
        if lock_holder(&lock).is_ok_and(|h| h.is_some()) {
            eprintln!("maclator: waiting for another build in this cache to end");
        }
        let mut l = whole_file_lock(libc::F_WRLCK as libc::c_short);
        while unsafe { libc::fcntl(lock.as_raw_fd(), libc::F_SETLKW, &mut l) } != 0 {
            match std::io::Error::last_os_error() {
                e if e.raw_os_error() == Some(libc::EINTR) => {}
                // A volume without such locks: no builder can have the turn there either.
                e if e.raw_os_error() == Some(libc::ENOTSUP) => break,
                e => return Err(e),
            }
        }
    }
    Ok(lock)
}

fn load_count(p: &std::path::Path) -> usize {
    // This query only needs the header, not another read of the entire code.
    let Ok(mut f) = std::fs::File::open(p) else { return 0 };
    let mut head = [0u8; 32];
    if f.read_exact(&mut head).is_err() {
        return 0;
    }
    f.metadata().ok().and_then(|m| cache_layout(&head, m.len())).map(|(n, _, _)| n).unwrap_or(0)
}

/// Function entry points from LC_FUNCTION_STARTS (runtime addresses).
pub fn function_starts(path: &str, m: &crate::macho::MachO, slide: u64) -> Vec<u64> {
    let Some((off, size)) = m.function_starts else { return vec![] };
    let mut f = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return vec![],
    };
    use std::io::Seek;
    let mut buf = vec![0u8; size as usize];
    if f.seek(std::io::SeekFrom::Start(m.slice_offset + off as u64)).is_err() || f.read_exact(&mut buf).is_err() {
        return vec![];
    }
    crate::macho::decode_function_starts(&buf, m.text_vmaddr()).into_iter().map(|a| a.wrapping_add(slide)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(n: u64, code_len: u64) -> [u8; 32] {
        let mut h = [0u8; 32];
        h[..8].copy_from_slice(MAGIC);
        h[8..12].copy_from_slice(&TRANSLATOR_VERSION.to_le_bytes());
        h[12..16].copy_from_slice(&flags_word().to_le_bytes());
        h[16..24].copy_from_slice(&n.to_le_bytes());
        h[24..32].copy_from_slice(&code_len.to_le_bytes());
        h
    }

    #[test]
    fn cache_header_rejects_stale_truncated_and_oversized_files() {
        let h = header(20, 128);
        let expected_len = (code_offset(20) + 128) as u64;
        assert_eq!(cache_layout(&h, expected_len), Some((20, 128, code_offset(20))));
        assert_eq!(cache_layout(&h, expected_len - 1), None);
        assert_eq!(cache_layout(&header(u64::MAX, 128), u64::MAX), None);
        assert_eq!(cache_layout(&header(20, u64::MAX), u64::MAX), None);
        assert_eq!(cache_layout(&header(0, 128), expected_len), None);
        let mut stale = h;
        stale[8..12].copy_from_slice(&(TRANSLATOR_VERSION - 1).to_le_bytes());
        assert_eq!(cache_layout(&stale, expected_len), None);
        let mut different_features = h;
        different_features[12..16].copy_from_slice(&(flags_word() ^ 2).to_le_bytes());
        assert_eq!(cache_layout(&different_features, expected_len), None);
        different_features[12..16].copy_from_slice(&(flags_word() ^ 4).to_le_bytes());
        assert_eq!(cache_layout(&different_features, expected_len), None);
        different_features[12..16].copy_from_slice(&(flags_word() ^ 8).to_le_bytes());
        assert_eq!(cache_layout(&different_features, expected_len), None);
        different_features[12..16].copy_from_slice(&(flags_word() ^ 16).to_le_bytes());
        assert_eq!(cache_layout(&different_features, expected_len), None);
        different_features[12..16].copy_from_slice(&(flags_word() ^ (1 << 11)).to_le_bytes());
        assert_eq!(cache_layout(&different_features, expected_len), None);
    }

    /// An image with no block that can be read publishes nothing, and build says so.
    #[test]
    fn a_build_with_nothing_to_translate_reports_nothing_published() {
        // Low guest addresses are never mapped in this process, so no block there can be read.
        let img = Image { name: "x".into(), key: format!("skip-{}", std::process::id()), start: 0x1000, end: 0x2000, entries: vec![], loaded: false, cached: false, changed: false };
        assert_eq!(build(&img, &BTreeSet::from([0x1000u64])).unwrap(), false, "nothing could be read, so nothing was published");
        assert!(!file_for(&img, "aot").exists(), "and no file was written");
    }

    /// The done line counts an image whose file was published as ok and one with nothing to translate as skipped.
    /// Run in a child: save_profile saves once per process, and reads its settings from the environment.
    #[test]
    fn the_done_line_counts_published_images_ok_and_empty_ones_skipped() {
        if let Some(marker) = std::env::var_os("MCL_AOT_DONE") {
            let code = super::owner_tests::rets();
            let (start, end) = (code.as_ptr() as u64, code.as_ptr() as u64 + 4 * code.len() as u64);
            register_main("/bin/readable", [4u8; 16], start, end, vec![start]);
            // Low guest addresses are never mapped in this process, so no block there can be read.
            register_main("/bin/unreadable", [5u8; 16], 0x1000, 0x2000, vec![0x1000]);
            save_profile();
            let line = std::fs::read_to_string(std::env::var_os("MACLATOR_AOT_DONE_FILE").unwrap()).unwrap();
            assert_eq!(line, format!("aot-build pid={} images=2 ok=1 skipped=1 failed=0\n", std::process::id()));
            std::fs::write(&marker, b"ran").unwrap();
            return;
        }
        let d = std::env::temp_dir().join(format!("maclator-aot-done-line-{}", std::process::id()));
        let cache = d.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        std::fs::set_permissions(&cache, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
        let marker = d.join("ran");
        let st = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "aot::tests::the_done_line_counts_published_images_ok_and_empty_ones_skipped", "--test-threads=1"])
            .env("MCL_AOT_DONE", &marker)
            .env("MACLATOR_CACHE", &cache)
            .env("MACLATOR_AOT_SYNC", "1")
            .env_remove("MACLATOR_NO_AOT_BUILD")
            .env("MACLATOR_AOT_DONE_FILE", d.join("aot-build.done"))
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap();
        let ran = std::fs::read(&marker).ok();
        std::fs::remove_dir_all(&d).ok();
        assert!(st.success(), "the child: {st}");
        assert_eq!(ran.as_deref(), Some(&b"ran"[..]), "the child ran its checks");
    }

    /// Builders sharing one done file write it through temporary files of their own, beside it.
    #[test]
    fn each_builder_writes_its_done_line_through_its_own_temporary_file() {
        let d = std::env::temp_dir().join(format!("maclator-aot-done-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let done = d.join("aot-build.done");
        assert_ne!(done_tmp(&done, 1), done_tmp(&done, 2), "two builders, one temporary file");
        assert_eq!(done_tmp(&done, 1).parent(), Some(d.as_path()), "the temporary file is beside the done file");
        assert_ne!(done_tmp(&done, 1), done, "and is not the done file itself");
        write_done(&done, 7, "aot-build pid=7 images=1 ok=1 skipped=0 failed=0\n");
        assert_eq!(std::fs::read_to_string(&done).unwrap(), "aot-build pid=7 images=1 ok=1 skipped=0 failed=0\n");
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1, "the temporary file was renamed into place");
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn load_rejects_invalid_index_before_publishing_code() {
        let p = std::env::temp_dir().join(format!("maclator-invalid-aot-{}", std::process::id()));
        let mut bytes = header(1, 16).to_vec();
        bytes.extend_from_slice(&0x1000u64.to_le_bytes());
        bytes.extend_from_slice(&16u64.to_le_bytes()); // exactly past the code
        bytes.resize(code_offset(1) + 16, 0);
        std::fs::write(&p, bytes).unwrap();
        assert_eq!(load_file(&p, 0x1000, 0x2000).unwrap().0, 0);
        std::fs::remove_file(p).unwrap();
    }
}

#[cfg(test)]
mod owner_tests {
    use super::*;

    fn chmod(p: &std::path::Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    /// An AOT file of one block (16 bytes of int3) for guest pc `pc`, in `dir`.
    fn aot_file(dir: &std::path::Path, pc: u64) -> std::path::PathBuf {
        let mut b = Vec::new();
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&TRANSLATOR_VERSION.to_le_bytes());
        b.extend_from_slice(&flags_word().to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&16u64.to_le_bytes());
        b.extend_from_slice(&pc.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.resize(code_offset(1), 0);
        b.extend_from_slice(&[0xcc; 16]);
        let p = dir.join("t.aot");
        std::fs::write(&p, b).unwrap();
        p
    }

    /// A few arm64 `ret`s in this process's own memory: real guest code for build() to translate.
    pub(super) fn rets() -> Vec<u32> {
        vec![0xd65f_03c0; 16]
    }

    #[test]
    fn an_aot_file_built_under_umask_0002_is_loaded() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        if let Some(marker) = std::env::var_os("MCL_AOT_UMASK") {
            unsafe { libc::umask(0o002) };
            let d = cache_dir();
            let plain = d.join("plain");
            drop(std::fs::File::create(&plain).unwrap());
            assert_eq!(mode(&plain), 0o664, "control: the umask applies to a plain create");
            let code = rets();
            let (start, end) = (code.as_ptr() as u64, code.as_ptr() as u64 + 4 * code.len() as u64);
            let img = Image { name: "t".into(), key: "umask-test".into(), start, end, entries: vec![], loaded: false, cached: false, changed: false };
            assert!(build(&img, &BTreeSet::from([start])).unwrap(), "build published a file");
            let p = file_for(&img, "aot");
            assert_eq!(mode(&p), 0o600, "the published file is ours alone");
            assert!(load_file(&p, start, end).unwrap().0 >= 1, "and it is loaded");
            // A temporary file left by an earlier process with the same pid.
            let tmp = d.join("t.aot.1.tmp");
            std::fs::write(&tmp, b"old").unwrap();
            chmod(&tmp, 0o666);
            drop(create_private(&tmp).unwrap());
            assert_eq!(mode(&tmp), 0o600, "a reused temporary file is made ours alone");
            std::fs::write(&marker, b"ran").unwrap();
            return;
        }
        let d = std::env::temp_dir().join(format!("mcl-aot-umask-{}", std::process::id()));
        let cache = d.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        chmod(&cache, 0o700);
        let marker = d.join("ran");
        // The child says it ran its checks: libtest exits 0 having run nothing if the name stops matching.
        let st = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "aot::owner_tests::an_aot_file_built_under_umask_0002_is_loaded", "--test-threads=1"])
            .env("MCL_AOT_UMASK", &marker)
            .env("MACLATOR_CACHE", &cache)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap();
        let ran = std::fs::read(&marker).ok();
        std::fs::remove_dir_all(&d).ok();
        assert!(st.success(), "the child under umask 0002: {st}");
        assert_eq!(ran.as_deref(), Some(&b"ran"[..]), "the child ran its checks");
    }

    /// A build whose file cannot be published leaves no temporary file in the store. Run in a child, as the store is
    /// read from the environment.
    #[test]
    fn a_build_that_cannot_publish_leaves_no_temporary_file() {
        if let Some(marker) = std::env::var_os("MCL_AOT_TMP_LEFT") {
            let code = rets();
            let (start, end) = (code.as_ptr() as u64, code.as_ptr() as u64 + 4 * code.len() as u64);
            let img = Image { name: "t".into(), key: "tmp-left".into(), start, end, entries: vec![], loaded: false, cached: false, changed: false };
            let d = cache_dir();
            // The published file's name is taken by a directory, so the rename that would publish it fails.
            std::fs::create_dir_all(file_for(&img, "aot").join("x")).unwrap();
            assert!(build(&img, &BTreeSet::from([start])).is_err(), "the rename onto a directory fails");
            let left: Vec<String> = std::fs::read_dir(&d)
                .unwrap()
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.ends_with(".tmp"))
                .collect();
            assert!(left.is_empty(), "temporary files left in the store: {left:?}");
            std::fs::write(&marker, b"ran").unwrap();
            return;
        }
        let d = std::env::temp_dir().join(format!("mcl-aot-tmp-left-{}", std::process::id()));
        let cache = d.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        chmod(&cache, 0o700);
        let marker = d.join("ran");
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "aot::owner_tests::a_build_that_cannot_publish_leaves_no_temporary_file", "--test-threads=1", "--nocapture"])
            .env("MCL_AOT_TMP_LEFT", &marker)
            .env("MACLATOR_CACHE", &cache)
            .output()
            .unwrap();
        let ran = std::fs::read(&marker).ok();
        std::fs::remove_dir_all(&d).ok();
        assert!(out.status.success(), "the child: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
        assert_eq!(ran.as_deref(), Some(&b"ran"[..]), "the child ran its checks");
    }

    #[test]
    fn load_refuses_an_aot_file_or_directory_writable_by_others() {
        /// Removes the test's directory when the test ends, a panic included.
        struct Gone(std::path::PathBuf);
        impl Drop for Gone {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let d = std::env::temp_dir().join(format!("mcl-aot-owner-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&d);
        let _gone = Gone(d.clone());
        chmod(&d, 0o755);
        let p = aot_file(&d, 0x7d00_0000_0000);
        assert_eq!(load_file(&p, 0x7d00_0000_0000, 0x7d00_0000_1000).unwrap().0, 1, "control: ours");
        for (what, file, dir) in [("group-writable file", 0o664, 0o755), ("other-writable file", 0o646, 0o755), ("group-writable directory", 0o644, 0o775), ("other-writable directory", 0o644, 0o757)] {
            chmod(&p, file);
            chmod(&d, dir);
            assert_eq!(load_file(&p, 0x7d00_0000_0000, 0x7d00_0000_1000).unwrap().0, 0, "{what}");
        }
        chmod(&p, 0o644);
        chmod(&d, 0o755);
        assert_eq!(load_file(&p, 0x7d00_0000_0000, 0x7d00_0000_1000).unwrap().0, 1, "control: ours again");
        let link = d.join("l");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&d, &link).unwrap();
        assert_eq!(load_file(&link.join("t.aot"), 0x7d00_0000_0000, 0x7d00_0000_1000).unwrap().0, 0, "a directory reached through a symlink");
    }
}

#[cfg(test)]
mod image_key_tests {
    use super::*;

    /// A slid image must not share a cache with the same image at another base.
    #[test]
    fn the_key_names_the_base() {
        let u = [7u8; 16];
        let a = image_key("main", &u, "/bin/x", 0x5_0000_0000);
        let b = image_key("main", &u, "/bin/x", 0x5_0000_4000);
        assert_ne!(a, b, "two bases, one key: a slid image would run another base's translation");
        assert_eq!(a, image_key("main", &u, "/bin/x", 0x5_0000_0000), "one base, one key");
    }

    /// A slid shared cache must not share a cache with the same cache at another base.
    #[test]
    fn the_cache_key_names_the_base() {
        let u = [9u8; 16];
        assert_ne!(cache_key(&u, 0x6_0000_0000), cache_key(&u, 0x6_0000_4000), "two bases, one cache key");
        assert_eq!(cache_key(&u, 0x6_0000_0000), cache_key(&u, 0x6_0000_0000), "one base, one cache key");
    }

    /// The same run twice, each in a child: unsandboxed it writes the image's profile (the control); under a sandbox
    /// that allows everything it writes nothing, so what is tested is the translator's own choice, not a refusal.
    #[test]
    fn a_sandboxed_process_saves_no_translations() {
        // In a process of its own (the test binary run again for this test alone): save_profile saves once per process
        // and reads the store from the environment, which a fork child of the threaded test harness must not change
        // (a parent thread reading it as the fork came leaves its lock held in the child).
        if let Some(sbx) = std::env::var_os("MCL_AOT_SBX") {
            let d = std::path::PathBuf::from(std::env::var_os("MACLATOR_CACHE").unwrap());
            ENABLED.store(true, Ordering::SeqCst);
            SAVED.store(false, Ordering::SeqCst);
            if sbx == "1" && !crate::sandboxcheck::tests::apply("(version 2)(allow default)") {
                std::process::exit(20);
            }
            register_main("/x/mcl-sbx-save", [7; 16], 0x1_0000_0000, 0x1_0000_4000, vec![]);
            note_translated(0x1_0000_0000);
            save_profile();
            std::process::exit(std::fs::read_dir(&d).map(|r| r.count()).unwrap_or(0).min(19) as i32);
        }
        let run = |sandbox: bool| {
            // The store exists (0700, ours), so making it is not what keeps a sandboxed process out.
            let d = std::env::temp_dir().join(format!("mcl-sbx-save-{sandbox}-{}", std::process::id()));
            assert!(owned_dir(&d, unsafe { libc::geteuid() }), "control: the store is made");
            let st = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "aot::image_key_tests::a_sandboxed_process_saves_no_translations", "--test-threads=1"])
                .env("MCL_AOT_SBX", if sandbox { "1" } else { "0" })
                .env("MACLATOR_CACHE", &d)
                .env("MACLATOR_NO_AOT_BUILD", "1")
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .unwrap();
            let _ = std::fs::remove_dir_all(&d);
            st.code().unwrap_or(1000)
        };
        let control = run(false);
        assert!((1..20).contains(&control), "control: unsandboxed, the profile is written (got {control})");
        assert_eq!(run(true), 0, "sandboxed: nothing is written (20: the sandbox was not applied)");
    }
}

#[cfg(test)]
mod retire_tests {
    use super::*;

    /// A store of our own, so a test never touches the real one.
    fn tmpdir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "maclator-retire-{tag}-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::SystemTime::UNIX_EPOCH)
                .map(|x| x.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// The translation's file name of entry `stem`, in this engine's format.
    fn aot_of(stem: &str) -> String {
        format!("{stem}.{}.aot", format_tag())
    }

    fn put(dir: &std::path::Path, stem: &str, bytes: usize) {
        std::fs::write(dir.join(aot_of(stem)), vec![0u8; bytes]).unwrap();
        std::fs::write(dir.join(format!("{stem}.profile")), vec![0u8; 8]).unwrap();
    }

    fn count(dir: &std::path::Path) -> usize {
        std::fs::read_dir(dir).unwrap().flatten().count()
    }

    #[test]
    fn the_prefix_is_the_key_without_its_base() {
        let u = "0123456789abcdef0123456789abcdef";
        assert_eq!(
            identity_prefix(&format!("main-{u}-aabbccddeeff0011-500000000")),
            Some(format!("main-{u}-aabbccddeeff0011").as_str())
        );
        assert_eq!(
            identity_prefix(&format!("dsc-{u}-600000000")),
            Some(format!("dsc-{u}").as_str())
        );
        assert_eq!(
            identity_prefix(&format!("lib-{u}-106340000")),
            Some(format!("lib-{u}").as_str())
        );
        // Two fields only: an older build's cache key, which names no base and is never retired.
        assert_eq!(identity_prefix(&format!("dsc-{u}")), None);
        // An older build's main key splits on its fnv, into a prefix no current key has.
        let old_main = format!("main-{u}-aabbccddeeff0011");
        assert_eq!(identity_prefix(&old_main), Some(format!("main-{u}").as_str()));
        assert_ne!(identity_prefix(&old_main), identity_prefix(&format!("{old_main}-500000000")), "so a current key never retires it");
        // A trailing field that is not hex is not a base.
        assert_eq!(identity_prefix("main-aa-bb-zznothex"), None);
        assert_eq!(identity_prefix("nodashes"), None);
    }

    /// ⭐ The reading this patch exists for: repeated slid loads of ONE binary leave the store bounded.
    #[test]
    fn repeated_slid_loads_of_one_binary_stay_bounded() {
        let d = tmpdir("bounded");
        let ident = "main-0123456789abcdef0123456789abcdef-aabbccddeeff0011";
        let mut high = 0usize;
        for i in 0..200u64 {
            // A declined hint slides to a fresh base, so each exec mints a new key.
            let key = format!("{ident}-{:x}", 0x5_0000_0000u64 + i * 0x4000);
            put(&d, &key, 4096);
            // The peak is HERE, between the write and the retire that follows it. Reading it after the retire
            // would only ever see the bound, so the high-water assertion below could not fail.
            high = high.max(count(&d));
            retire_superseded(&d, &key, "test");
        }
        assert_eq!(
            count(&d),
            AOT_KEEP * 2,
            "after 200 slid loads the store holds {} files, not the {} the bound allows",
            count(&d),
            AOT_KEEP * 2
        );
        // The peak is one pair over the bound: the new entry's two files exist for the moment between the write
        // and the retire that follows it. Asserting the PEAK and not only the end state is what rules out a
        // store that balloons mid-loop and is tidied only at the end.
        assert_eq!(
            high,
            AOT_KEEP * 2 + 2,
            "high-water mark {high} files, want {} -- the bound plus the pair just written",
            AOT_KEEP * 2 + 2
        );
        std::fs::remove_dir_all(&d).ok();
    }

    /// The negative control: WITHOUT the retire call the same loop grows without bound, so the test above is
    /// capable of failing. A test that cannot see the defect proves nothing about the fix.
    #[test]
    fn without_retirement_the_same_loop_grows() {
        let d = tmpdir("control");
        let ident = "main-0123456789abcdef0123456789abcdef-aabbccddeeff0011";
        for i in 0..200u64 {
            put(&d, &format!("{ident}-{:x}", 0x5_0000_0000u64 + i * 0x4000), 4096);
        }
        assert_eq!(count(&d), 400, "the control must accumulate every entry");
        std::fs::remove_dir_all(&d).ok();
    }

    /// Another image is untouched: retirement is scoped to one identity.
    #[test]
    fn another_images_entries_survive() {
        let d = tmpdir("scope");
        let mine = "main-0123456789abcdef0123456789abcdef-aabbccddeeff0011";
        let theirs = "main-fedcba9876543210fedcba9876543210-1122334455667788";
        let cache = "dsc-0123456789abcdef0123456789abcdef";
        put(&d, &format!("{mine}-500000000"), 16);
        put(&d, &format!("{theirs}-500000000"), 16);
        put(&d, &format!("{theirs}-500004000"), 16);
        put(&d, &format!("{cache}-600000000"), 16);
        let keep = format!("{mine}-500008000");
        put(&d, &keep, 16);
        let gone = retire_superseded(&d, &keep, "test");
        assert_eq!(gone, 1, "exactly my own superseded entry should go");
        assert!(d.join(aot_of(&keep)).exists(), "the entry in use must stay");
        assert!(!d.join(aot_of(&format!("{mine}-500000000"))).exists(), "my superseded entry must go");
        assert!(d.join(aot_of(&format!("{theirs}-500000000"))).exists(), "another image must be untouched");
        assert!(d.join(aot_of(&format!("{theirs}-500004000"))).exists(), "including its own older base");
        assert!(d.join(aot_of(&format!("{cache}-600000000"))).exists(), "and so must the shared cache's");
        std::fs::remove_dir_all(&d).ok();
    }

    /// A write in flight (`.aot.<pid>.tmp`, or the older `.aot.tmp`) is never removed, and a key naming no base is never retired.
    #[test]
    fn a_write_in_flight_and_an_unkeyed_entry_are_left_alone() {
        let d = tmpdir("inflight");
        let ident = "main-0123456789abcdef0123456789abcdef-aabbccddeeff0011";
        put(&d, &format!("{ident}-500000000"), 16);
        std::fs::write(d.join(format!("{ident}-500004000.aot.tmp")), [0u8; 4]).unwrap();
        std::fs::write(d.join(format!("{ident}-500004000.aot.4242.tmp")), [0u8; 4]).unwrap();
        std::fs::write(d.join(format!("{ident}.aot")), [0u8; 4]).unwrap();
        let keep = format!("{ident}-500008000");
        put(&d, &keep, 16);
        retire_superseded(&d, &keep, "test");
        assert!(d.join(format!("{ident}-500004000.aot.tmp")).exists(), "a temp file is a write in flight");
        assert!(d.join(format!("{ident}-500004000.aot.4242.tmp")).exists(), "so is build()'s per-pid temp file");
        assert!(d.join(format!("{ident}.aot")).exists(), "a key with no base names no run and is not ours to retire");
        assert_eq!(retire_superseded(&d, ident, "test"), 0, "and such a key retires nothing");
        std::fs::remove_dir_all(&d).ok();
    }

    /// A translation's name carries its format: an entry at another base is retired with every format's translation of
    /// it and an older engine's unformatted one; the kept key keeps the translation of each format; a file whose name only
    /// looks like an entry's is not touched.
    #[test]
    fn every_formats_translation_goes_with_its_key_and_the_kept_key_keeps_each() {
        let d = tmpdir("formats");
        let ident = "dsc-0123456789abcdef0123456789abcdef";
        let (old, keep) = (format!("{ident}-500000000"), format!("{ident}-600000000"));
        let (v, earlier) = (format!("v{TRANSLATOR_VERSION}"), format!("v{}", TRANSLATOR_VERSION - 1));
        let (be, bf, was) = (format!("{v}-9be.aot"), format!("{v}-9bf.aot"), format!("{earlier}-9be.aot"));
        for k in [&old, &keep] {
            for f in [&be, &bf, &was] {
                std::fs::write(d.join(format!("{k}.{f}")), [0u8; 16]).unwrap();
            }
            std::fs::write(d.join(format!("{k}.aot")), [0u8; 16]).unwrap();
            std::fs::write(d.join(format!("{k}.profile")), [0u8; 8]).unwrap();
        }
        std::fs::write(d.join(format!("{old}.notaformat.aot")), [0u8; 16]).unwrap();
        std::fs::write(d.join(format!("{keep}.notaformat.aot")), [0u8; 16]).unwrap();
        // A newer engine's, for the base the image keeps, in a store both use.
        let later = format!("v{}-9be.aot", TRANSLATOR_VERSION + 1);
        std::fs::write(d.join(format!("{keep}.{later}")), [0u8; 16]).unwrap();
        std::fs::write(d.join(format!("{old}.{v}-9be.build")), b"x").unwrap();
        assert_eq!(retire_superseded(&d, &keep, "test"), 1, "one key retired");
        for f in [be.as_str(), bf.as_str(), was.as_str(), "aot", "profile"] {
            assert!(!d.join(format!("{old}.{f}")).exists(), "{old}.{f} was left");
        }
        for f in [be.as_str(), bf.as_str(), "profile"] {
            assert!(d.join(format!("{keep}.{f}")).exists(), "the kept key lost {keep}.{f}");
        }
        // The kept key's translations of an earlier version (and the one before the format was in the name) are retired; a
        // later version's is not.
        for f in [was.as_str(), "aot"] {
            assert!(!d.join(format!("{keep}.{f}")).exists(), "the kept key's {keep}.{f} of an earlier version was left");
        }
        assert!(d.join(format!("{keep}.{later}")).exists(), "a newer engine's translation was removed");
        assert!(d.join(format!("{old}.notaformat.aot")).exists(), "a name that is not an entry's was removed");
        assert!(d.join(format!("{keep}.notaformat.aot")).exists(), "a name of the kept key that is not a translation was removed");
        assert!(d.join(format!("{old}.{v}-9be.build")).exists(), "a build record was removed");
        std::fs::remove_dir_all(&d).ok();
    }

    /// Which entry a file name belongs to, in each layout, and what is no entry's.
    #[test]
    fn an_entrys_files_are_read_in_each_layout() {
        assert_eq!(entry_key("k-1.v28-9be.aot"), Some("k-1"));
        assert_eq!(entry_key("k-1.aot"), Some("k-1"));
        assert_eq!(entry_key("k-1.profile"), Some("k-1"));
        assert_eq!(entry_key("k-1.v28-.aot"), None);
        assert_eq!(entry_key("k-1.v-9be.aot"), None);
        assert_eq!(entry_key("k-1.w28-9be.aot"), None);
        assert_eq!(entry_key("k-1.v28-9bg.aot"), None);
        assert_eq!(entry_key("k-1.v2a-9be.aot"), None);
        assert_eq!(entry_key("k-1.v28-9be.aot.77.tmp"), None);
        assert_eq!(entry_key("k-1.v28-9be.build"), None);
    }

    /// Running it twice changes nothing the second time.
    #[test]
    fn retirement_is_idempotent() {
        let d = tmpdir("idem");
        let ident = "dyld-0123456789abcdef0123456789abcdef-aabbccddeeff0011";
        put(&d, &format!("{ident}-580000000"), 16);
        let keep = format!("{ident}-580004000");
        put(&d, &keep, 16);
        assert_eq!(retire_superseded(&d, &keep, "test"), 1);
        assert_eq!(retire_superseded(&d, &keep, "test"), 0, "the second run has nothing left to do");
        assert_eq!(count(&d), 2);
        std::fs::remove_dir_all(&d).ok();
    }

    /// A key whose files could not be removed is not counted as retired.
    #[test]
    fn only_entries_really_removed_are_counted() {
        use std::os::unix::fs::PermissionsExt;
        if unsafe { libc::geteuid() } == 0 {
            eprintln!("skipped: root may unlink in a read-only directory");
            return;
        }
        let d = tmpdir("unlink");
        let ident = "main-0123456789abcdef0123456789abcdef-aabbccddeeff0011";
        put(&d, &format!("{ident}-500000000"), 16);
        let keep = format!("{ident}-500004000");
        put(&d, &keep, 16);
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o555)).unwrap();
        let n = retire_superseded(&d, &keep, "test");
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(n, 0, "nothing could be removed, so nothing was retired");
        assert_eq!(count(&d), 4, "and every file is still there");
        assert_eq!(retire_superseded(&d, &keep, "test"), 1, "control: in a writable store it is retired");
        assert_eq!(count(&d), 2);
        // One of the pair already gone still retires the key: the other file was removed.
        put(&d, &format!("{ident}-500008000"), 16);
        std::fs::remove_file(d.join(format!("{ident}-500008000.profile"))).unwrap();
        assert_eq!(retire_superseded(&d, &keep, "test"), 1, "a key with one file left is retired by removing it");
        // One file removed and the other refused: the key is not retired, since its .aot is still there.
        let stuck = format!("{ident}-50000c000");
        std::fs::create_dir(d.join(format!("{stuck}.aot"))).unwrap();
        std::fs::write(d.join(format!("{stuck}.aot/x")), b"x").unwrap();
        std::fs::write(d.join(format!("{stuck}.profile")), [0u8; 8]).unwrap();
        assert_eq!(retire_superseded(&d, &keep, "test"), 0, "an .aot that could not be removed leaves the key unretired");
        assert!(d.join(format!("{stuck}.aot")).exists() && !d.join(format!("{stuck}.profile")).exists(), "control: only the profile went");
        std::fs::remove_dir_all(&d).ok();
    }

    /// When a new profile cannot be written, save_profile retires nothing, so with AOT building off the image's entry
    /// at its old base is kept. Run in a child, since save_profile saves once per process and reads the cache
    /// directory from the environment.
    #[test]
    fn a_profile_that_could_not_be_written_retires_nothing() {
        let ident_of = |start: u64| image_key("main", &[3u8; 16], "/bin/x", start);
        let (old, new) = (ident_of(0x5_0000_0000), ident_of(0x5_0000_4000));
        if std::env::var_os("MCL_AOT_PROFILE").is_some() {
            let d = std::path::PathBuf::from(std::env::var_os("MACLATOR_CACHE").unwrap());
            register_main("/bin/x", [3u8; 16], 0x5_0000_4000, 0x5_0000_8000, vec![0x5_0000_4000]);
            // Where the store has a file of this name, a directory takes the place of the profile's temporary file.
            if d.join("no-profile-write").exists() {
                std::fs::create_dir(d.join(format!("{new}.profile.{}.tmp", std::process::id()))).unwrap();
            }
            save_profile();
            assert!(d.join(aot_of(&old)).exists() && d.join(format!("{old}.profile")).exists(), "the old entry is kept");
            std::fs::write(std::env::var_os("MCL_AOT_PROFILE").unwrap(), b"ran").unwrap();
            return;
        }
        let run = |d: &std::path::Path| {
            let marker = d.join("ran");
            let st = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "aot::retire_tests::a_profile_that_could_not_be_written_retires_nothing", "--test-threads=1"])
                .env("MCL_AOT_PROFILE", &marker)
                .env("MACLATOR_CACHE", d)
                .env("MACLATOR_NO_AOT_BUILD", "1")
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .unwrap();
            (st.success(), std::fs::read(&marker).ok().as_deref() == Some(&b"ran"[..]))
        };
        use std::os::unix::fs::PermissionsExt;
        // The new profile's write fails while the store itself stays writable.
        let d = tmpdir("profile");
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o700)).unwrap();
        put(&d, &old, 16);
        std::fs::write(d.join("no-profile-write"), b"").unwrap();
        assert_eq!(run(&d), (true, true), "the child kept the old entry and ran its checks");
        assert!(!d.join(format!("{new}.profile")).exists(), "control: the new profile was not written");
        // Control: with the new profile writable, the same run retires the old entry.
        let c = tmpdir("profile-control");
        std::fs::set_permissions(&c, std::fs::Permissions::from_mode(0o700)).unwrap();
        put(&c, &old, 16);
        assert_eq!(run(&c).0, false, "control: a written profile retires the old entry, so the child's check fails");
        assert!(c.join(format!("{new}.profile")).exists() && !c.join(aot_of(&old)).exists(), "control: retired");
        std::fs::remove_dir_all(&d).ok();
        std::fs::remove_dir_all(&c).ok();
    }

    /// An empty or missing directory is not an error.
    #[test]
    fn a_missing_store_is_not_an_error() {
        let d = tmpdir("missing");
        let gone = d.join("no-such-dir");
        assert_eq!(retire_superseded(&gone, "main-aa-bb-500000000", "test"), 0);
        assert_eq!(retire_superseded(&d, "main-aa-bb-500000000", "test"), 0);
        std::fs::remove_dir_all(&d).ok();
    }
}

#[cfg(test)]
#[path = "aot_once_tests.rs"]
mod once_tests;

#[cfg(test)]
#[path = "aot_map_tests.rs"]
mod map_tests;

#[cfg(test)]
#[path = "aot_save_tests.rs"]
mod save_tests;

#[cfg(test)]
mod map_unit_tests {
    use super::*;
    use std::os::unix::io::AsRawFd;

    /// fstyp's code-signing flags as read for it running translated (VALID, RESTRICT, ENTITLEMENTS_VALIDATED, RUNTIME,
    /// NO_UNTRUSTED_HELPERS, PLATFORM_BINARY, SIGNED): no enforcement and no library validation.
    const FSTYP: u32 = 0x2601_4801;
    /// A local volume's flags with nothing else set that matters here (MNT_LOCAL | MNT_JOURNALED | MNT_DOVOLFS).
    const LOCAL: u32 = MNT_LOCAL | 0x80_0000 | 0x8000;

    #[test]
    fn code_signing_enforcement_or_library_validation_forbids_mapping() {
        assert!(!signing_forbids(Some(FSTYP)), "a translated daemon's measured flags allow it");
        assert!(!signing_forbids(Some(0)), "an unsigned process's allow it");
        assert!(signing_forbids(Some(FSTYP | CS_ENFORCEMENT)), "code signing enforced");
        assert!(signing_forbids(Some(FSTYP | CS_REQUIRE_LV)), "library validation required");
        assert!(signing_forbids(Some(FSTYP | CS_FORCED_LV)), "library validation forced");
        assert!(signing_forbids(None), "flags that cannot be read");
    }

    /// The reader itself, on a process whose flags are known: launchd is a valid platform binary; and it gives the value
    /// whole, as a plain call gets it, for launchd and for this process. A reader that read nothing, or the wrong thing,
    /// or kept only some bits, would fail (and the tests that give flags through MCL_TEST_CS_FLAGS never reach it).
    #[test]
    fn the_code_signing_flags_are_read_as_the_kernel_keeps_them() {
        const CS_VALID: u32 = 0x1;
        const CS_PLATFORM_BINARY: u32 = 0x400_0000;
        let fl = signing_flags_of(1);
        assert!(fl.is_some_and(|fl| fl & CS_VALID != 0 && fl & CS_PLATFORM_BINARY != 0), "launchd's flags: {fl:x?}");
        // The value whole, as the kernel gives it to a plain call: a reader that kept some bits and dropped others (the
        // enforcement ones, say) would differ.
        let raw = |pid: libc::pid_t| {
            let mut v = [0u32; 2];
            (unsafe { csops(pid, 0, v.as_mut_ptr() as *mut libc::c_void, 4) } == 0).then_some(v[0])
        };
        let me = unsafe { libc::getpid() };
        assert_eq!(fl, raw(1), "launchd's flags, whole");
        assert!(signing_flags_of(me).is_some(), "this process's own flags can be read");
        assert_eq!(signing_flags_of(me), raw(me), "this process's flags, whole");
        if std::env::var_os("MCL_TEST_CS_FLAGS").is_none() {
            assert_eq!(own_signing_flags(), signing_flags_of(me), "the engine's own reading is the reader's");
        }
    }

    #[test]
    fn only_a_local_fixed_volume_that_allows_execution_is_mapped_from() {
        assert!(!volume_forbids(Some(LOCAL)), "a local volume");
        assert!(volume_forbids(Some(LOCAL & !MNT_LOCAL)), "a network volume");
        assert!(volume_forbids(Some(LOCAL | MNT_REMOVABLE)), "removable media");
        assert!(volume_forbids(Some(LOCAL | MNT_NOEXEC)), "mounted noexec");
        assert!(volume_forbids(Some(LOCAL | MNT_QUARANTINE)), "a quarantined volume");
        assert!(volume_forbids(None), "no reading");
        // The control reads the test binary's own volume, and checks that the struct is read as the kernel wrote it: its
        // file system's name, further on in the same struct, must read as a name (a misread layout would also put some
        // other field where the flags are, and APFS's block size, 4096, happens to have MNT_LOCAL's bit set).
        let f = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
        let fl = volume_flags(f.as_raw_fd());
        let mut st: libc::statfs = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::fstatfs(f.as_raw_fd(), &mut st) }, 0, "fstatfs");
        let fs = unsafe { std::ffi::CStr::from_ptr(st.f_fstypename.as_ptr()) }.to_string_lossy().into_owned();
        assert!(
            !fs.is_empty() && fs.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()),
            "control: the test binary's volume has a file system name, not {fs:?}"
        );
        assert_eq!(fl, Some(st.f_flags), "volume_flags gives that struct's flags");
        assert!(fl.is_some_and(|fl| fl & MNT_LOCAL != 0 && fl & MNT_NOEXEC == 0), "control: the test binary's own volume reads as local, not noexec ({fl:?})");
    }

    #[test]
    fn each_reason_not_to_map_is_given_in_order_and_the_sandbox_is_asked_last() {
        let asked = std::cell::Cell::new(0);
        let yes = || {
            asked.set(asked.get() + 1);
            true
        };
        assert_eq!(decide(Some(FSTYP), Ok(false), Some(LOCAL), yes), None, "everything allows it");
        assert_eq!(asked.get(), 1, "the sandbox is asked when everything else allows it");
        let no = || {
            asked.set(asked.get() + 1);
            false
        };
        assert_eq!(decide(Some(FSTYP), Ok(false), Some(LOCAL), no), Some(NotMapped::Sandbox));
        asked.set(0);
        let count = || {
            asked.set(asked.get() + 1);
            true
        };
        assert_eq!(decide(Some(FSTYP | CS_ENFORCEMENT), Ok(false), Some(LOCAL), count), Some(NotMapped::Signing(Some(FSTYP | CS_ENFORCEMENT))));
        assert_eq!(decide(None, Ok(false), Some(LOCAL), count), Some(NotMapped::Signing(None)));
        assert_eq!(decide(Some(FSTYP), Ok(true), Some(LOCAL), count), Some(NotMapped::Quarantined));
        assert_eq!(decide(Some(FSTYP), Err(NotMapped::Attributes(libc::EPERM)), Some(LOCAL), count), Some(NotMapped::Attributes(libc::EPERM)));
        assert_eq!(decide(Some(FSTYP), Err(NotMapped::AttributesForbidden), Some(LOCAL), count), Some(NotMapped::AttributesForbidden));
        assert_eq!(decide(Some(FSTYP), Ok(false), Some(LOCAL | MNT_REMOVABLE), count), Some(NotMapped::Volume(Some(LOCAL | MNT_REMOVABLE))));
        assert_eq!(decide(Some(FSTYP), Ok(false), None, count), Some(NotMapped::Volume(None)));
        assert_eq!(asked.get(), 0, "the sandbox is not asked when something else already refuses");
    }

    /// Without mapping it: a file with a quarantine or a provenance attribute is found to carry it, and attributes that
    /// cannot be read give their errno; the control, the same file without, carries none.
    #[test]
    fn a_quarantine_or_provenance_attribute_is_found() {
        let d = std::env::temp_dir().join(format!("mcl-map-xattr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("t.aot");
        std::fs::write(&p, b"not a translation").unwrap();
        let f = std::fs::File::open(&p).unwrap();
        let c = std::ffi::CString::new(p.to_str().unwrap()).unwrap();
        assert_eq!(quarantined(f.as_raw_fd()), Ok(false), "control: no attribute");
        for name in [c"com.apple.quarantine", c"com.apple.provenance"] {
            let v = b"0081;00000000;mcl-test;";
            assert_eq!(unsafe { libc::setxattr(c.as_ptr(), name.as_ptr(), v.as_ptr() as *const libc::c_void, v.len(), 0, 0) }, 0, "set {name:?}");
            assert_eq!(quarantined(f.as_raw_fd()), Ok(true), "{name:?} is found");
            assert_eq!(unsafe { libc::removexattr(c.as_ptr(), name.as_ptr(), 0) }, 0, "remove {name:?}");
            assert_eq!(quarantined(f.as_raw_fd()), Ok(false), "control: {name:?} removed");
        }
        assert_eq!(quarantined(-1), Err(NotMapped::Attributes(libc::EBADF)), "attributes that cannot be read are a reason to copy, with their errno");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// why_not_map itself, in a child process (it reads the process-wide switch): with mapping on, a sound file, the same
    /// file on a removable volume (its flags given by the test hook), a quarantined file, and each after a refusal by
    /// policy. It maps nothing.
    #[test]
    fn why_not_map_reads_each_reason_from_the_file_and_the_process() {
        if let Ok(path) = std::env::var("MCL_MAP_WHY") {
            set_map(true);
            let p = std::path::Path::new(&path);
            let f = std::fs::File::open(p).unwrap();
            let mut r = format!("{:?}\n", why_not_map(&f, p));
            MAP_REFUSED.store(true, Ordering::Relaxed);
            r += &format!("{:?}\n", why_not_map(&f, p));
            std::fs::write(std::env::var("MCL_MAP_WHY_OUT").unwrap(), r).unwrap();
            return;
        }
        let d = std::env::temp_dir().join(format!("mcl-map-why-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("t.aot");
        std::fs::write(&p, b"not a translation").unwrap();
        let run = |what: &str, env: &[(&str, &str)]| {
            let out = d.join(format!("{what}.out"));
            let mut c = std::process::Command::new(std::env::current_exe().unwrap());
            c.args(["--exact", "aot::map_unit_tests::why_not_map_reads_each_reason_from_the_file_and_the_process", "--test-threads=1"])
                .env("MCL_MAP_WHY", &p)
                .env("MCL_MAP_WHY_OUT", &out)
                .env_remove("MACLATOR_AOT_MAP")
                .env_remove("MCL_TEST_CS_FLAGS")
                .env_remove("MCL_TEST_VOLUME_FLAGS")
                .env_remove("MCL_TEST_NO_MAP_PRECHECK")
                .stdout(std::process::Stdio::null());
            for (k, v) in env {
                c.env(k, v);
            }
            let st = c.status().unwrap();
            assert!(st.success(), "{what}: the child failed: {st}");
            std::fs::read_to_string(&out).unwrap()
        };
        assert_eq!(run("sound", &[]), "None\nSome(RefusedEarlier)\n", "a sound file may be mapped; after a refusal it may not");
        let removable = format!("{:x}", MNT_LOCAL | MNT_REMOVABLE);
        assert_eq!(
            run("removable", &[("MCL_TEST_VOLUME_FLAGS", &removable)]),
            format!("Some(Volume(Some({})))\nSome(RefusedEarlier)\n", MNT_LOCAL | MNT_REMOVABLE),
            "the volume's flags reach the decision"
        );
        let c = std::ffi::CString::new(p.to_str().unwrap()).unwrap();
        let v = b"0081;00000000;mcl-test;";
        assert_eq!(unsafe { libc::setxattr(c.as_ptr(), c"com.apple.quarantine".as_ptr(), v.as_ptr() as *const libc::c_void, v.len(), 0, 0) }, 0);
        assert_eq!(run("quarantined", &[]), "Some(Quarantined)\nSome(RefusedEarlier)\n", "the file's attribute reaches the decision");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// What a re-launched child is given, in a child process for each case (the switch is process-wide): the option on or
    /// off, the environment on, and neither (the default, which a child has without being told).
    #[test]
    fn the_switch_reaches_a_relaunched_child_as_an_option() {
        if let Ok(how) = std::env::var("MCL_MAP_OPT") {
            match how.as_str() {
                "on" => set_map(true),
                "off" => set_map(false),
                _ => {}
            }
            let r = format!("{:?} {}\n", map_option_for_child(), map_wanted());
            std::fs::write(std::env::var("MCL_MAP_OPT_OUT").unwrap(), r).unwrap();
            return;
        }
        let d = std::env::temp_dir().join(format!("mcl-map-opt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let run = |how: &str, env: Option<&str>| {
            let out = d.join(format!("{how}-{}.out", env.unwrap_or("none")));
            let mut c = std::process::Command::new(std::env::current_exe().unwrap());
            c.args(["--exact", "aot::map_unit_tests::the_switch_reaches_a_relaunched_child_as_an_option", "--test-threads=1"])
                .env("MCL_MAP_OPT", how)
                .env("MCL_MAP_OPT_OUT", &out)
                .env_remove("MACLATOR_AOT_MAP")
                .stdout(std::process::Stdio::null());
            if let Some(v) = env {
                c.env("MACLATOR_AOT_MAP", v);
            }
            assert!(c.status().unwrap().success(), "{how}: the child failed");
            std::fs::read_to_string(&out).unwrap()
        };
        assert_eq!(run("on", None), "Some(\"--aot-map\") true\n");
        assert_eq!(run("off", Some("1")), "Some(\"--no-aot-map\") false\n", "the option turned off over the environment");
        assert_eq!(run("none", Some("1")), "Some(\"--aot-map\") true\n", "the environment, passed on as the option");
        assert_eq!(run("none", None), "None false\n", "the default: nothing to pass");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_stats_line_says_how_a_translation_was_loaded() {
        assert_eq!(Loaded::Mapped.to_string(), "mapped from the file");
        assert_eq!(Loaded::Copied(NotMapped::Off).to_string(), "copied");
        assert!(Loaded::Copied(NotMapped::Refused(libc::EPERM)).to_string().contains("errno 1"));
    }
}

#[cfg(test)]
mod build_record_tests {
    use super::*;

    fn rec(state: BuildState) -> BuildRecord {
        BuildRecord { state, engine: "e1".into(), base: 0x5_0000_0000, boot: "B1".into(), attempts: 1, time: 1000, pid: 7, blocks: 3, why: String::new() }
    }

    fn me() -> Asker {
        Asker { engine: "e1".into(), boot: "B1".into(), now: 1000 }
    }

    #[test]
    fn a_record_reads_back_and_a_torn_one_reads_as_none() {
        let r = rec(BuildState::Building);
        let line = r.line();
        assert!(line.len() < 512 && line.ends_with('\n'), "one short line: {line:?}");
        assert_eq!(BuildRecord::parse(line.as_bytes()), Some(r.clone()));
        // Bytes of an older, longer record after the line (a write cut off before the file was) do not count.
        let mut longer = line.clone().into_bytes();
        longer.extend_from_slice(b"state=built engine=x");
        assert_eq!(BuildRecord::parse(&longer), Some(r.clone()), "what follows the line is not read");
        for cut in [0, 1, line.len() / 2, line.len() - 1] {
            assert_eq!(BuildRecord::parse(&line.as_bytes()[..cut]), None, "a record cut at {cut} bytes");
        }
        // One byte changed in the body: the checksum no longer matches.
        let mut flipped = line.clone().into_bytes();
        let at = line.find("attempts=").unwrap() + "attempts=".len();
        flipped[at] = b'2';
        assert_eq!(BuildRecord::parse(&flipped), None, "a changed byte");
        // An older record's tail under a newer, shorter head (state=built over state=building): the checksum says no.
        let mut mixed = rec(BuildState::Built).line().into_bytes();
        mixed.truncate(20);
        mixed.extend_from_slice(&line.as_bytes()[20..]);
        assert_eq!(BuildRecord::parse(&mixed), None, "a head and a tail of two records");
        assert_eq!(BuildRecord::parse(b"garbage\n"), None);
    }

    #[test]
    fn whether_an_image_is_due() {
        let m = me();
        let at = |r: BuildRecord, f: &dyn Fn(&mut BuildRecord)| {
            let mut r = r;
            f(&mut r);
            r
        };
        let base = 0x5_0000_0000;
        assert_eq!(build_due(None, &m, base, false), Due::Yes { attempts: 0 }, "no record");
        assert_eq!(build_due(Some(&rec(BuildState::Built)), &m, base, true), Due::No("built"));
        assert_eq!(build_due(Some(&rec(BuildState::Built)), &m, base, false), Due::No("built, and its file gone, unloadable or outgrown since, within the hour"));
        let hour = Asker { now: 1000 + AOT_RETRY_S, ..me() };
        assert_eq!(build_due(Some(&rec(BuildState::Built)), &hour, base, false), Due::Yes { attempts: 0 }, "built, and its file gone or unloadable an hour ago");
        let next = Asker { boot: "B2".into(), ..me() };
        assert_eq!(build_due(Some(&rec(BuildState::Built)), &next, base, false), Due::Yes { attempts: 0 }, "built, and its file gone in a later boot");
        let moved = rec(BuildState::Built);
        assert_eq!(build_due(Some(&moved), &m, base + 0x4000, false), Due::No("built at another base within the hour"));
        let earlier = at(rec(BuildState::Built), &|r| r.boot = "B0".into());
        assert_eq!(build_due(Some(&earlier), &m, base + 0x4000, false), Due::Yes { attempts: 0 }, "moved, in a later boot");
        let unknown = Asker { boot: String::new(), ..me() };
        assert_eq!(build_due(Some(&earlier), &unknown, base + 0x4000, false), Due::No("built at another base within the hour"), "boot unknown: not taken for a later one");
        let unknown_later = Asker { boot: String::new(), now: 1000 + AOT_RETRY_S, ..me() };
        let unrecorded = at(rec(BuildState::Built), &|r| r.boot = String::new());
        assert_eq!(build_due(Some(&unrecorded), &unknown_later, base + 0x4000, false), Due::Yes { attempts: 0 }, "moved, the boot unknown when it was built, an hour later");
        assert_eq!(build_due(Some(&rec(BuildState::Failed)), &m, base, false), Due::No("its build failed with this engine"));
        assert_eq!(build_due(Some(&rec(BuildState::Failed)), &m, base + 0x4000, false), Due::No("its build failed with this engine"), "a failure is the image's, wherever it is");
        let other = at(rec(BuildState::Failed), &|r| r.engine = "e0".into());
        assert_eq!(build_due(Some(&other), &m, base, false), Due::No("its build failed with another engine within the hour"));
        let later = Asker { now: 1000 + AOT_RETRY_S, ..me() };
        assert_eq!(build_due(Some(&other), &later, base, false), Due::Yes { attempts: 0 }, "failed with another engine an hour ago");
        let next_boot = Asker { boot: "B2".into(), ..me() };
        assert_eq!(build_due(Some(&other), &next_boot, base, false), Due::Yes { attempts: 0 }, "failed with another engine in an earlier boot");
        assert_eq!(build_due(Some(&rec(BuildState::Deferred)), &m, base, false), Due::No("its build was deferred within the hour"));
        let by_other_deferred = at(rec(BuildState::Deferred), &|r| r.engine = "e0".into());
        assert_eq!(build_due(Some(&by_other_deferred), &m, base, false), Due::No("its build was deferred within the hour"), "whichever engine deferred it");
        assert_eq!(build_due(Some(&rec(BuildState::Deferred)), &later, base, false), Due::Yes { attempts: 0 }, "deferred an hour ago");
        assert_eq!(build_due(Some(&rec(BuildState::Deferred)), &next_boot, base, false), Due::Yes { attempts: 0 }, "deferred in an earlier boot");
        assert_eq!(build_due(Some(&rec(BuildState::Building)), &m, base, false), Due::Yes { attempts: 1 }, "its builder died once");
        assert_eq!(build_due(Some(&rec(BuildState::Building)), &m, base, true), Due::No("built"), "its builder died after it published");
        let twice = at(rec(BuildState::Building), &|r| r.attempts = AOT_MAX_ATTEMPTS);
        assert_eq!(build_due(Some(&twice), &m, base, false), Due::No("its builder died every time"));
        assert_eq!(build_due(Some(&twice), &next_boot, base, false), Due::Yes { attempts: 0 }, "cut off by a reboot");
        let by_other = at(twice.clone(), &|r| r.engine = "e0".into());
        assert_eq!(build_due(Some(&by_other), &m, base, false), Due::No("another engine's builder died within the hour"));
        assert_eq!(build_due(Some(&by_other), &later, base, false), Due::Yes { attempts: 0 }, "another engine's builder died an hour ago");
        assert_eq!(build_due(Some(&by_other), &next_boot, base, false), Due::Yes { attempts: 0 }, "another engine's builder died in an earlier boot");
    }

    #[test]
    fn whether_an_outgrown_image_is_due() {
        let base = 0x5_0000_0000;
        let img = |start: u64, cached: bool| Image { name: "x".into(), key: format!("main-x-{start:x}"), start, end: start + 0x1000, entries: vec![], loaded: true, cached, changed: false };
        let built = BuildRecord { blocks: 5000, ..rec(BuildState::Built) };
        let hour = Asker { now: 1000 + AOT_RETRY_S, ..me() };
        let next = Asker { boot: "B2".into(), ..me() };
        let yes = Due::Yes { attempts: 0 };
        for cached in [true, false] {
            let i = img(base, cached);
            assert_eq!(due(Some(&built), &hour, &i, 10_000, true), yes, "twice the blocks, an hour on (loaded: {cached})");
            assert_eq!(due(Some(&built), &next, &i, 10_000, true), yes, "twice the blocks, in a later boot (loaded: {cached})");
            assert_eq!(due(Some(&built), &hour, &i, 9_999, true), Due::No("built"), "a block short of twice (loaded: {cached})");
            assert_eq!(due(Some(&built), &hour, &i, 3, true), Due::No("built"), "a profile that lost blocks (loaded: {cached})");
            let early = Asker { now: 999 + AOT_RETRY_S, ..me() };
            assert_eq!(due(Some(&built), &early, &i, 10_000, true), Due::No("built, and its file gone, unloadable or outgrown since, within the hour"), "loaded: {cached}");
            // A record of few or no blocks: the floor decides.
            for from in [0, 1, 500] {
                let small = BuildRecord { blocks: from, ..built.clone() };
                assert_eq!(due(Some(&small), &hour, &i, from + AOT_GROWN_MIN - 1, true), Due::No("built"), "from {from}, a block short of the floor");
                assert_eq!(due(Some(&small), &hour, &i, from + AOT_GROWN_MIN, true), yes, "from {from}, at the floor");
            }
        }
        // A count no build could have had does not overflow.
        assert_eq!(due(Some(&BuildRecord { blocks: usize::MAX, ..built.clone() }), &hour, &img(base, true), 10_000, true), Due::No("built"));
        // An image that ran from its translation: a record of it elsewhere says nothing of that translation.
        assert_eq!(due(Some(&built), &hour, &img(base + 0x4000, true), 10_000, true), Due::No("built"), "loaded, recorded at another base");
        // A record that cannot be read (torn): built once more, whichever run asks, and it has a record then.
        for cached in [true, false] {
            assert_eq!(due(None, &me(), &img(base, cached), 3, true), yes, "loaded: {cached}");
        }
        // A rebuild that did not end well, the old translation still loading.
        let died = BuildRecord { why: REBUILD.into(), blocks: 10_000, ..rec(BuildState::Building) };
        assert_eq!(BuildRecord::parse(died.line().as_bytes()), Some(died.clone()));
        assert_eq!(due(Some(&died), &me(), &img(base, true), 10_000, true), Due::Yes { attempts: 1 }, "its builder died once");
        let twice = BuildRecord { attempts: AOT_MAX_ATTEMPTS, ..died.clone() };
        assert_eq!(due(Some(&twice), &hour, &img(base, true), 10_000, true), Due::No("its builder died every time"));
        assert_eq!(due(Some(&twice), &next, &img(base, true), 10_000, true), yes, "in a later boot");
        let deferred = BuildRecord { state: BuildState::Deferred, ..died.clone() };
        assert_eq!(due(Some(&deferred), &me(), &img(base, true), 10_000, true), Due::No("its build was deferred within the hour"));
        assert_eq!(due(Some(&deferred), &hour, &img(base, true), 10_000, true), yes, "deferred an hour ago");
        // A first build whose builder died after it published is a finished one, whichever attempt it was: built again once
        // outgrown, and then no sooner than another.
        for attempts in [1, AOT_MAX_ATTEMPTS] {
            let published = BuildRecord { blocks: 5000, attempts, ..rec(BuildState::Building) };
            assert_eq!(due(Some(&published), &hour, &img(base, true), 9_999, true), Due::No("built"));
            assert_eq!(due(Some(&published), &me(), &img(base, true), 10_000, true), Due::No("built, and its file gone, unloadable or outgrown since, within the hour"));
            assert_eq!(due(Some(&published), &hour, &img(base, true), 10_000, true), yes);
        }
        let failed = BuildRecord { state: BuildState::Failed, ..died };
        assert_eq!(due(Some(&failed), &next, &img(base, true), 50_000, true), Due::No("its build failed with this engine"));
    }

    #[test]
    fn a_failure_that_passes_is_deferred_and_one_that_stays_is_failed() {
        for e in [libc::ENOSPC, libc::EDQUOT, libc::EMFILE, libc::ENFILE, libc::ENOMEM, libc::EAGAIN, libc::EINTR, libc::ENOENT, libc::EIO] {
            assert!(is_transient(&std::io::Error::from_raw_os_error(e)), "errno {e}");
        }
        for e in [libc::EISDIR, libc::EACCES, libc::EINVAL] {
            assert!(!is_transient(&std::io::Error::from_raw_os_error(e)), "errno {e}");
        }
        assert!(!is_transient(&std::io::Error::other("no errno")));
        assert_eq!(BuildRecord::parse(rec(BuildState::Deferred).line().as_bytes()).map(|r| r.state), Some(BuildState::Deferred));
    }

    /// A request dropped before its build began is recorded with why, reads back as written, and is due at once (as no
    /// record); every other state's line is as it was, with no reason in it.
    #[test]
    fn a_dropped_request_reads_back_with_its_reason_and_is_due_at_once() {
        let d = BuildRecord { attempts: 0, why: "its-turn-did-not-come".into(), ..rec(BuildState::Dropped) };
        let line = d.line();
        assert!(line.starts_with("state=dropped ") && line.contains(" why=its-turn-did-not-come sum="), "{line:?}");
        assert_eq!(BuildRecord::parse(line.as_bytes()), Some(d.clone()));
        for loadable in [false, true] {
            assert_eq!(build_due(Some(&d), &me(), d.base, loadable), Due::Yes { attempts: 0 }, "loadable {loadable}");
        }
        for s in [BuildState::Built, BuildState::Failed, BuildState::Building, BuildState::Deferred] {
            assert!(!rec(s).line().contains(" why="), "{:?}", rec(s).line());
        }
    }

    #[test]
    fn only_old_temporary_files_of_builders_and_saves_are_swept() {
        let d = std::env::temp_dir().join(format!("mcl-sweep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let new = ["k.aot.9.tmp", "k.profile.9.tmp"];
        let names = ["k.aot.123.tmp", "k.aot.tmp", "k.aot.9.tmp", "k.profile.123.tmp", "k.profile.9.tmp", "k.profile", "k.aot", "k.aot.x.tmp", "done.123.tmp", "k.aot.123.tmp.keep"];
        for n in names {
            std::fs::write(d.join(n), b"x").unwrap();
        }
        let old = std::time::SystemTime::now() - std::time::Duration::from_secs(AOT_TMP_STALE_S + 60);
        for n in names.iter().filter(|n| !new.contains(n)) {
            std::fs::File::options().write(true).open(d.join(n)).unwrap().set_modified(old).unwrap();
        }
        // One a few minutes short of that age may still be a live builder's.
        let nearly = std::time::SystemTime::now() - std::time::Duration::from_secs(AOT_TMP_STALE_S - 600);
        std::fs::write(d.join("k.aot.8.tmp"), b"x").unwrap();
        std::fs::File::options().write(true).open(d.join("k.aot.8.tmp")).unwrap().set_modified(nearly).unwrap();
        const { assert!(AOT_TMP_STALE_S > AOT_WAIT_MAX.as_secs() + AOT_BUILD_WALL_S as u64) };
        sweep_stale_tmps(&d);
        let mut left: Vec<String> = std::fs::read_dir(&d).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        assert_eq!(left, vec!["done.123.tmp", "k.aot", "k.aot.123.tmp.keep", "k.aot.8.tmp", "k.aot.9.tmp", "k.aot.x.tmp", "k.profile", "k.profile.9.tmp"], "an old builder's or save's temporary file goes; a new one and anything else stays");
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn this_binary_has_an_engine_id() {
        assert!(own_uuid().is_some(), "the test binary's own LC_UUID");
        let id = engine_id();
        assert!(id.starts_with(&format_tag()) && !id.contains(' ') && !id.ends_with("nouuid"), "{id}");
    }
}
