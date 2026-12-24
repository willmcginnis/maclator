//! What a builder (aot.rs) keeps of the volumes its program ran from, and lets go.
//!
//! A builder is a forked copy of a program that has ended, and may wait hours for its turn. The program's files stay mapped
//! in it, and its working directory stays its own; a volume that holds either cannot be unmounted. Natively nothing is
//! left of a program once it has ended, so the disk image it was run from can be ejected at once. So before it waits, a
//! builder takes copies of the code it is to translate and gives up every other mapping of a file on a volume that may go.
//!
//! One hold it cannot give up: the file the kernel started the process as (the program itself, where the kernel starts the
//! translator for it). A process keeps that until it ends or execs, so such a builder must not wait at all.

use std::ffi::CStr;

extern "C" {
    fn proc_pidinfo(pid: i32, flavor: i32, arg: u64, buffer: *mut libc::c_void, size: i32) -> i32;
    fn proc_pidpath(pid: i32, buffer: *mut libc::c_void, size: u32) -> i32;
}

/// proc_pidinfo's PROC_PIDREGIONPATHINFO2: the first region at or above an address that maps a file, with that file's path.
/// A struct proc_regioninfo (protection@0, address@80, size@88), then a struct vnode_info_path: its volume's id and its path last.
const REGION_OF_A_FILE: i32 = 22;
const VOLUME_AT: usize = 240;
const PATH_AT: usize = 248;
const REGION_SIZE: usize = PATH_AT + 1024;

/// A test's volume is a directory: what lies in it is on a volume of its own, and not on the one it really is on.
#[cfg(test)]
fn test_volume_of(path: &CStr) -> Option<Vec<u8>> {
    use std::os::unix::ffi::OsStrExt;
    let d = std::env::var_os("MCL_TEST_VOLUME_THAT_MAY_GO")?;
    path.to_bytes().starts_with(d.as_bytes()).then(|| d.as_bytes().to_vec())
}

/// The volume `path` is on, by where it is mounted. Of a file or directory removed since: that of the nearest directory above
/// it that is there. None when that cannot be read.
fn volume_of(path: &CStr) -> Option<Vec<u8>> {
    #[cfg(test)]
    if let Some(v) = test_volume_of(path) {
        return Some(v);
    }
    let mut st: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statfs(path.as_ptr(), &mut st) } == 0 {
        return Some(mounted_at(&st));
    }
    if !matches!(unsafe { *libc::__error() }, libc::ENOENT | libc::ENOTDIR) {
        return None;
    }
    let b = path.to_bytes();
    let above = b[..b.iter().rposition(|&c| c == b'/')?].to_vec();
    if above.is_empty() { Some(b"/".to_vec()) } else { volume_of(&std::ffi::CString::new(above).ok()?) }
}

fn mounted_at(st: &libc::statfs) -> Vec<u8> {
    unsafe { CStr::from_ptr(st.f_mntonname.as_ptr()) }.to_bytes().to_vec()
}

/// The volume with the id `id` (an fsid_t).
fn volume_with(id: [u8; 8]) -> Option<Vec<u8>> {
    const MNT_NOWAIT: i32 = 2;
    let n = unsafe { libc::getfsstat(std::ptr::null_mut(), 0, MNT_NOWAIT) };
    let mut all: Vec<libc::statfs> = Vec::with_capacity(usize::try_from(n).ok()? + 8);
    let n = unsafe { libc::getfsstat(all.as_mut_ptr(), (all.capacity() * size_of::<libc::statfs>()) as i32, MNT_NOWAIT) };
    unsafe { all.set_len(usize::try_from(n).ok()?.min(all.capacity())) };
    all.iter().find(|st| unsafe { std::ptr::read(std::ptr::addr_of!(st.f_fsid) as *const [u8; 8]) } == id).map(mounted_at)
}

/// Whether a volume mounted at `mount` stays as long as the machine runs (the system's own), or is one the translator itself
/// uses (`own`).
fn stays(mount: &[u8], own: &[Vec<u8>]) -> bool {
    mount == b"/" || mount.starts_with(b"/System/") || own.iter().any(|o| o == mount)
}

fn cstring(p: &std::path::Path) -> Option<std::ffi::CString> {
    use std::os::unix::ffi::OsStrExt;
    std::ffi::CString::new(p.as_os_str().as_bytes()).ok()
}

/// In a builder, with one thread and nothing of the program's open but `images` (the ranges it is to translate) to read:
/// keep nothing of a volume that may go. Whether that is so: if not, the builder must not wait.
pub(crate) fn let_go(images: &[(u64, u64)], store: &std::path::Path) -> bool {
    let Ok(exe) = std::env::current_exe() else { return false };
    let own = [Some(store.to_path_buf()), Some(exe), crate::paths::cache_dir().map(Into::into), crate::paths::overlay_root()];
    // One of them that cannot be read could be taken for a volume that goes.
    let Some(own) = own.into_iter().flatten().map(|p| volume_of(&cstring(&p)?)).collect::<Option<Vec<_>>>() else { return false };
    let may_go = |path: &CStr| volume_of(path).is_none_or(|m| !stays(&m, &own));
    // (No path: that file was removed since, and is kept all the same.)
    if started_as().is_none_or(|p| may_go(&p)) {
        return false;
    }
    // A directory that cannot be read (removed since) may be on one too. (A store, or a file the builder is to write, named
    // from it stays with it.)
    let leave = std::env::current_dir().ok().and_then(|d| cstring(&d)).is_none_or(|d| may_go(&d));
    let done_file = std::env::var_os("MACLATOR_AOT_DONE_FILE").is_some_and(|p| std::path::Path::new(&p).is_relative());
    if leave && (store.is_relative() || done_file || unsafe { libc::chdir(c"/".as_ptr()) } != 0) {
        return false;
    }
    let mut b = [0u8; REGION_SIZE];
    let mut at = 0u64;
    loop {
        let n = unsafe { proc_pidinfo(libc::getpid(), REGION_OF_A_FILE, at, b.as_mut_ptr() as *mut libc::c_void, REGION_SIZE as i32) };
        if n != REGION_SIZE as i32 {
            if unsafe { *libc::__error() } != libc::EINVAL {
                return false;
            }
            // No more regions of files, or the next one's file is gone (its volume unmounted by force, say). Then the next
            // region of any kind is passed over; when there is none either, that is all.
            match end_of_region(at) {
                Ok(Some(end)) if end > at => at = end,
                Ok(None) => return true,
                _ => return false,
            }
            continue;
        }
        let long = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let (start, size, readable) = (long(80), long(88), b[0] & libc::PROT_READ as u8 != 0);
        let Some(end) = start.checked_add(size).filter(|&e| e > at) else { return false };
        // By its volume's id, which it has whatever became of its path; by its path where the kernel did not say it.
        let path = CStr::from_bytes_until_nul(&b[PATH_AT..]).ok().filter(|p| !p.is_empty());
        let id: [u8; 8] = b[VOLUME_AT..PATH_AT].try_into().unwrap();
        let volume = if id == [0; 8] { path.and_then(volume_of) } else { volume_with(id) };
        #[cfg(test)]
        let volume = path.and_then(test_volume_of).or(volume);
        let Some(volume) = volume else { return false };
        let goes = !stays(&volume, &own);
        let wanted = readable && images.iter().any(|&(s, e)| s < end && start < e);
        if goes && !replace(start, size, wanted) {
            return false;
        }
        at = end;
    }
}

/// Where the first region of this process's memory at or above `at` ends, None when there is none; Err: the kernel does not say.
fn end_of_region(at: u64) -> Result<Option<u64>, i32> {
    extern "C" {
        fn mach_vm_region(task: u32, address: *mut u64, size: *mut u64, flavor: i32, info: *mut i32, count: *mut u32, object_name: *mut u32) -> i32;
    }
    const VM_REGION_BASIC_INFO_64: i32 = 9;
    let (mut at, mut size, mut info, mut count, mut object) = (at, 0u64, [0i32; 16], 9u32, 0u32);
    let kr = unsafe { mach_vm_region(crate::guestmem::task(), &mut at, &mut size, VM_REGION_BASIC_INFO_64, info.as_mut_ptr(), &mut count, &mut object) };
    match kr {
        0 => Ok(Some(at.saturating_add(size))),
        1 => Ok(None), // KERN_INVALID_ADDRESS
        kr => Err(kr),
    }
}

/// The file the kernel started this process as.
fn started_as() -> Option<std::ffi::CString> {
    #[cfg(test)]
    if let Some(p) = std::env::var_os("MCL_TEST_STARTED_AS") {
        // (Empty: a file that is gone.)
        return cstring(std::path::Path::new(&p)).filter(|p| !p.is_empty());
    }
    let mut b = [0u8; 4096];
    let n = unsafe { proc_pidpath(libc::getpid(), b.as_mut_ptr() as *mut libc::c_void, b.len() as u32) };
    std::ffi::CString::new(b.get(..usize::try_from(n).ok().filter(|&n| n > 0)?)?).ok()
}

/// Put memory of no file at [at, at + size): with a copy of what is there (`copy`; a page that cannot be read any more has no
/// access, so nothing is translated from it), or with no access.
fn replace(at: u64, size: u64, copy: bool) -> bool {
    const PIECE: usize = 1 << 20;
    const PAGE: usize = 0x1000;
    let anon = libc::MAP_ANON | libc::MAP_PRIVATE;
    let len = size as usize;
    let map = |at: u64, prot, flags| unsafe { libc::mmap(at as *mut libc::c_void, len, prot, flags, -1, 0) };
    if !copy {
        return map(at, libc::PROT_NONE, anon | libc::MAP_FIXED | libc::MAP_NORESERVE) as u64 == at;
    }
    let kept = map(0, libc::PROT_READ | libc::PROT_WRITE, anon);
    if kept == libc::MAP_FAILED {
        return false;
    }
    let bytes = unsafe { std::slice::from_raw_parts_mut(kept as *mut u8, len) };
    let mut unread = Vec::new();
    for (i, piece) in bytes.chunks_mut(PIECE).enumerate() {
        let from = at + (i * PIECE) as u64;
        if !crate::guestmem::read(from, piece) {
            let pages = piece.chunks_mut(PAGE).enumerate().map(|(k, page)| (from + (k * PAGE) as u64, page));
            unread.extend(pages.filter_map(|(from, page)| (!crate::guestmem::read(from, page)).then_some(from)));
        }
    }
    let mut there = map(at, libc::PROT_READ | libc::PROT_WRITE, anon | libc::MAP_FIXED) as u64 == at;
    if there {
        unsafe {
            std::ptr::copy_nonoverlapping(kept as *const u8, at as *mut u8, len);
            for page in unread {
                there &= libc::mprotect(page as *mut libc::c_void, PAGE, libc::PROT_NONE) == 0;
            }
            // Rather nothing there than zeros.
            if !there {
                libc::munmap(at as *mut libc::c_void, len);
            }
        }
    }
    unsafe { libc::munmap(kept, len) };
    there
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A copy has every page that can be read, and no access where one cannot be: not zeros, which would be taken for code.
    #[test]
    fn a_page_that_cannot_be_read_is_not_copied_as_zeros() {
        const LEN: usize = (1 << 20) + 0x3000;
        let anon = libc::MAP_ANON | libc::MAP_PRIVATE;
        let at = unsafe { libc::mmap(std::ptr::null_mut(), LEN, libc::PROT_READ | libc::PROT_WRITE, anon, -1, 0) } as u64;
        unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) }.fill(7);
        assert_eq!(unsafe { libc::mprotect((at + 0x2000) as *mut libc::c_void, 0x1000, libc::PROT_NONE) }, 0);
        assert!(replace(at, LEN as u64, true));
        let has = |o: u64| {
            let mut b = [0u8; 16];
            crate::guestmem::read(at + o, &mut b).then_some(b)
        };
        assert_eq!((has(0), has(0x1ff0), has(0x2000), has(0x3000), has(LEN as u64 - 16)), (Some([7; 16]), Some([7; 16]), None, Some([7; 16]), Some([7; 16])));
        assert!(replace(at, LEN as u64, false));
        assert_eq!(has(0), None, "given up");
        unsafe { libc::munmap(at as *mut libc::c_void, LEN) };
    }

    #[test]
    fn the_systems_volumes_and_the_translators_own_stay() {
        let own = [b"/Volumes/Tools".to_vec()];
        for m in ["/", "/System/Volumes/Data", "/System/Volumes/Preboot", "/Volumes/Tools"] {
            assert!(stays(m.as_bytes(), &own), "{m}");
        }
        for m in ["/Volumes/Installer", "/Volumes/Tools 1", "/private/tmp/image"] {
            assert!(!stays(m.as_bytes(), &own), "{m}");
        }
        assert_eq!(volume_of(c"/usr/bin/true").as_deref(), Some(&b"/"[..]), "control: a volume is read");
        // A file that is gone is on the volume of what is left above it; one whose path is gone too is known by its volume's id.
        assert_eq!(volume_of(c"/usr/bin/no-such/file"), volume_of(c"/usr/bin/true"));
        assert_eq!(volume_of(c"/no-such-file").as_deref(), Some(&b"/"[..]));
        let tmp = cstring(&std::env::temp_dir()).unwrap();
        let mut st: libc::statfs = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::statfs(tmp.as_ptr(), &mut st) }, 0);
        let id = unsafe { std::ptr::read(std::ptr::addr_of!(st.f_fsid) as *const [u8; 8]) };
        assert_eq!((volume_with(id), volume_with([0xff; 8])), (volume_of(&tmp), None));
    }
}
