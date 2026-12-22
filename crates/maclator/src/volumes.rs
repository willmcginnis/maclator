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
/// A struct proc_regioninfo (protection@0, address@80, size@88), then a struct vnode_info_path, its path last.
const REGION_OF_A_FILE: i32 = 22;
const PATH_AT: usize = 248;
const REGION_SIZE: usize = PATH_AT + 1024;

/// The volume `path` is on, by where it is mounted; None when that cannot be read (a file removed since, say).
fn volume_of(path: &CStr) -> Option<Vec<u8>> {
    // A test's volume is a directory: what lies in it is on a volume of its own, and not on the one it really is on.
    #[cfg(test)]
    if let Some(d) = std::env::var_os("MCL_TEST_VOLUME_THAT_MAY_GO") {
        use std::os::unix::ffi::OsStrExt;
        if path.to_bytes().starts_with(d.as_bytes()) {
            return Some(d.as_bytes().to_vec());
        }
    }
    let mut st: libc::statfs = unsafe { std::mem::zeroed() };
    (unsafe { libc::statfs(path.as_ptr(), &mut st) } == 0).then(|| unsafe { CStr::from_ptr(st.f_mntonname.as_ptr()) }.to_bytes().to_vec())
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
    let own: Vec<Vec<u8>> = [Some(store.to_path_buf()), std::env::current_exe().ok(), crate::paths::cache_dir().map(Into::into), crate::paths::overlay_root()]
        .into_iter()
        .flatten()
        .filter_map(|p| volume_of(&cstring(&p)?))
        .collect();
    let may_go = |path: &CStr| volume_of(path).is_some_and(|m| !stays(&m, &own));
    if started_as().is_some_and(|p| may_go(&p)) {
        return false;
    }
    if std::env::current_dir().ok().and_then(|d| cstring(&d)).is_some_and(|d| may_go(&d)) && unsafe { libc::chdir(c"/".as_ptr()) } != 0 {
        return false;
    }
    let mut b = [0u8; REGION_SIZE];
    let mut at = 0u64;
    loop {
        let n = unsafe { proc_pidinfo(libc::getpid(), REGION_OF_A_FILE, at, b.as_mut_ptr() as *mut libc::c_void, REGION_SIZE as i32) };
        if n < REGION_SIZE as i32 {
            // EINVAL: no more of them. Anything else: the answer is refused.
            return unsafe { *libc::__error() } == libc::EINVAL;
        }
        let long = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let (start, size, readable) = (long(80), long(88), b[0] & libc::PROT_READ as u8 != 0);
        let Some(end) = start.checked_add(size).filter(|&e| e > at) else { return false };
        let goes = CStr::from_bytes_until_nul(&b[PATH_AT..]).is_ok_and(|p| !p.is_empty() && may_go(p));
        let wanted = readable && images.iter().any(|&(s, e)| s < end && start < e);
        if goes && !replace(start, size, wanted) {
            return false;
        }
        at = end;
    }
}

/// The file the kernel started this process as.
fn started_as() -> Option<std::ffi::CString> {
    #[cfg(test)]
    if let Some(p) = std::env::var_os("MCL_TEST_STARTED_AS") {
        return cstring(std::path::Path::new(&p));
    }
    let mut b = [0u8; 4096];
    let n = unsafe { proc_pidpath(libc::getpid(), b.as_mut_ptr() as *mut libc::c_void, b.len() as u32) };
    std::ffi::CString::new(b.get(..usize::try_from(n).ok().filter(|&n| n > 0)?)?).ok()
}

/// Put memory of no file at [at, at + size): with a copy of what is there (`copy`; bytes that cannot be read any more are
/// zero, which is no code), or with no access.
fn replace(at: u64, size: u64, copy: bool) -> bool {
    const PIECE: usize = 1 << 20;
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
    for (i, piece) in bytes.chunks_mut(PIECE).enumerate() {
        crate::guestmem::read(at + (i * PIECE) as u64, piece);
    }
    let there = map(at, libc::PROT_READ | libc::PROT_WRITE, anon | libc::MAP_FIXED) as u64 == at;
    if there {
        unsafe {
            std::ptr::copy_nonoverlapping(kept as *const u8, at as *mut u8, len);
            libc::mprotect(at as *mut libc::c_void, len, libc::PROT_READ);
        }
    }
    unsafe { libc::munmap(kept, len) };
    there
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(volume_of(c"/no/such/file"), None);
    }
}
