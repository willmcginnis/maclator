//! Process image setup, doing what the XNU exec path does for an arm64
//! process: map the main executable and dyld, build the initial stack
//! (mach header, argc/argv/envp/apple strings) and point the CPU at dyld.

use crate::macho::MachO;
use maclator_core::cpu::Cpu;
use std::os::unix::io::AsRawFd;

/// Fixed load addresses keep AOT translations position-stable.
pub const MAIN_BASE: u64 = 0x5_0000_0000;
pub const DYLD_BASE: u64 = 0x5_8000_0000;
pub const STACK_SIZE: u64 = 8 << 20;

pub struct Image {
    pub path: String,
    pub macho: MachO,
    pub slide: u64,
    pub base: u64,
}

pub struct Loaded {
    pub main: Image,
    pub dyld: Image,
    pub entry: u64,
    pub sp: u64,
    pub stack_lo: u64,
    pub stack_hi: u64,
    /// Whether the guest got the kernel's code-signing strings, and if not why (none asked for, or the check refused).
    pub code_signing: Result<(), crate::apple_strings::Why>,
}

/// Map `macho`'s segments from `file`, the file it was read from (`path`, for what is said).
fn map_image(path: &str, file: &std::fs::File, macho: &MachO, want_base: u64) -> std::io::Result<Image> {
    let fd = file.as_raw_fd();
    let (lo, hi) = macho.vm_range();
    // Reserve the whole range first so segments land contiguously. The preferred base is a HINT, not a demand
    // (no MAP_FIXED): reserve_image places an image that may slide wherever the kernel offers when the base is taken.
    let reserved_base = unsafe { reserve_image(path, macho, want_base, hi - lo)? };
    let slide = reserved_base.wrapping_sub(lo);
    // On any failure below, give the whole reservation back: every segment is mapped MAP_FIXED inside it,
    // so one munmap releases the segments already mapped as well.
    let release = || unsafe {
        libc::munmap(reserved_base as *mut _, (hi - lo) as usize);
        crate::protections::mapped(reserved_base, hi - lo, false);
    };
    for seg in &macho.segments {
        if seg.name == "__PAGEZERO" || seg.vmsize == 0 {
            continue;
        }
        let addr = seg.vmaddr.wrapping_add(slide);
        // Guest code is never executed natively; map R/RW only.
        let prot = (seg.initprot & 3) as i32;
        unsafe {
            if seg.filesize > 0 {
                let p = libc::mmap(addr as *mut _, seg.filesize as usize, libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_FIXED, fd, (macho.slice_offset + seg.fileoff) as i64);
                if p as u64 != addr {
                    let e = std::io::Error::last_os_error();
                    release();
                    return Err(std::io::Error::other(format!("{path}: mapping {} failed: {e}", seg.name)));
                }
            }
            let file_end = (addr + seg.filesize + 0xfff) & !0xfff;
            let seg_end = addr + seg.vmsize;
            if seg_end > file_end {
                let p = libc::mmap(file_end as *mut _, (seg_end - file_end) as usize, libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_ANON | libc::MAP_PRIVATE | libc::MAP_FIXED, -1, 0);
                if p as u64 != file_end {
                    let e = std::io::Error::last_os_error();
                    release();
                    return Err(std::io::Error::other(format!("{path}: zerofill {} failed: {e}", seg.name)));
                }
            }
            if seg.filesize & 0xfff != 0 && seg.vmsize > seg.filesize {
                // zero the tail of the last file page
                let tail = addr + seg.filesize;
                let end = ((tail + 0xfff) & !0xfff).min(seg_end);
                std::ptr::write_bytes(tail as *mut u8, 0, (end - tail) as usize);
            }
            libc::mprotect(addr as *mut _, seg.vmsize as usize, if prot == 0 { libc::PROT_READ } else { prot });
        }
        crate::protections::segment(addr, seg.vmsize, seg.initprot, seg.maxprot);
    }
    let base = macho.text_vmaddr().wrapping_add(slide);
    Ok(Image { path: path.to_string(), macho: macho.clone(), slide, base })
}

/// Give back an image's whole mapped range: its reservation and every segment in it.
fn unmap_image(img: &Image) {
    let (lo, hi) = img.macho.vm_range();
    crate::protections::mapped(lo.wrapping_add(img.slide), hi - lo, false);
    unsafe { libc::munmap(lo.wrapping_add(img.slide) as *mut _, (hi - lo) as usize) };
}

/// arm64 macOS pages are 16 KiB; the host's are 4 KiB.
const PAGE16: u64 = 0x4000;
/// The arm64 shared region's size (SHARED_REGION_SIZE_ARM64, XNU osfmk/mach/shared_region.h). The shared cache is
/// mapped from crate::cache::CACHE_BASE when that is free, so an image kept out of this window leaves the cache its base.
const CACHE_WINDOW: u64 = 0x1_8000_0000;

fn in_cache_window(start: u64, size: u64) -> bool {
    let (cs, ce) = (crate::cache::CACHE_BASE, crate::cache::CACHE_BASE + CACHE_WINDOW);
    start < ce && start.saturating_add(size) > cs
}

/// Reserve [base, base + size), PROT_NONE, and return base. The preferred base is a hint. If the kernel declines it,
/// an image that may slide goes where the kernel offers instead, rounded up to a 16 KiB boundary by over-reserving one
/// page and trimming, as syscalls.rs::mmap_16k does, so its slide keeps the guest's page alignment. A range in the
/// shared-cache window is never returned: it is retried once above the window, and otherwise refused.
unsafe fn reserve_image(path: &str, macho: &MachO, want: u64, size: u64) -> std::io::Result<u64> {
    let anon = libc::MAP_ANON | libc::MAP_PRIVATE;
    let p = libc::mmap(want as *mut _, size as usize, libc::PROT_NONE, anon, -1, 0);
    if p == libc::MAP_FAILED {
        return Err(std::io::Error::other(format!(
            "{path}: reserving {size:#x} bytes for base {want:#x} failed: {}", std::io::Error::last_os_error())));
    }
    let got = p as u64;
    if got == want && !in_cache_window(got, size) {
        return Ok(got);
    }
    if got != want && std::env::var_os("MACLATOR_TRACE").is_some() {
        trace_declined_hint(path, want, size, got);
    }
    libc::munmap(p, size as usize);
    if !macho.may_slide() {
        return Err(std::io::Error::other(format!(
            "{path}: address {want:#x} unavailable and the image may not slide (not PIE, not dyld; got {got:#x})")));
    }
    let mut hint = want;
    for _ in 0..2 {
        let q = libc::mmap(hint as *mut _, (size + PAGE16) as usize, libc::PROT_NONE, anon, -1, 0);
        if q == libc::MAP_FAILED {
            return Err(std::io::Error::other(format!(
                "{path}: reserving {size:#x} bytes near {hint:#x} failed: {}", std::io::Error::last_os_error())));
        }
        let q = q as u64;
        let aligned = (q + PAGE16 - 1) & !(PAGE16 - 1);
        if aligned > q {
            libc::munmap(q as *mut _, (aligned - q) as usize);
        }
        let tail = q + size + PAGE16 - (aligned + size);
        if tail > 0 {
            libc::munmap((aligned + size) as *mut _, tail as usize);
        }
        if !in_cache_window(aligned, size) {
            eprintln!("[maclator] base {want:#x} unavailable, loading at {aligned:#x} instead");
            return Ok(aligned);
        }
        libc::munmap(aligned as *mut _, size as usize);
        hint = crate::cache::CACHE_BASE + CACHE_WINDOW;
    }
    Err(std::io::Error::other(format!(
        "{path}: no room for {size:#x} bytes outside the shared-cache window [{:#x}, {:#x})",
        crate::cache::CACHE_BASE, crate::cache::CACHE_BASE + CACHE_WINDOW)))
}

/// Under MACLATOR_TRACE, when the kernel declines a preferred base: what was wanted, what came back, and this
/// process's own mappings within 4 GiB of the wanted range (a mach_vm_region walk, with each region's protection and
/// user tag). The region the kernel just reserved for us is labelled as ours; any other region overlapping the wanted
/// range is a holder.
fn trace_declined_hint(path: &str, want: u64, size: u64, got: u64) {
    extern "C" {
        static mach_task_self_: u32;
        fn mach_vm_region(task: u32, address: *mut u64, size: *mut u64, flavor: i32, info: *mut u32, count: *mut u32, object_name: *mut u32) -> i32;
    }
    const VM_REGION_EXTENDED_INFO: i32 = 13;
    const WINDOW: u64 = 1 << 32;
    const MAX_REGIONS: usize = 64;
    let want_end = want.saturating_add(size);
    eprintln!("[maclator] trace: {path}: hint [{want:#x}, {want_end:#x}) declined; the kernel returned {got:#x}");
    let task = unsafe { mach_task_self_ };
    let mut addr = want.saturating_sub(WINDOW);
    let stop = want_end.saturating_add(WINDOW);
    let mut shown = 0;
    while shown < MAX_REGIONS {
        let (mut len, mut obj) = (0u64, 0u32);
        let mut info = [0u32; 16];
        let mut count = info.len() as u32;
        let kr = unsafe { mach_vm_region(task, &mut addr, &mut len, VM_REGION_EXTENDED_INFO, info.as_mut_ptr(), &mut count, &mut obj) };
        if kr != 0 {
            eprintln!("[maclator] trace:   no more regions (kr {kr}) at or above {addr:#x}");
            return;
        }
        if addr >= stop {
            return;
        }
        let end = addr.saturating_add(len);
        let what = if addr == got {
            "  <- Maclator's own reservation, where the kernel put it"
        } else if addr < want_end && end > want {
            "  <- holds part of the wanted range"
        } else {
            ""
        };
        eprintln!("[maclator] trace:   [{addr:#x}, {end:#x}) prot {} user_tag {}{what}", info[0], info[1]);
        addr = end;
        shown += 1;
    }
    eprintln!("[maclator] trace:   region walk stopped after {MAX_REGIONS} regions, below {addr:#x}");
}

/// The device and inode of an open file (0, 0 where a policy refuses to say).
fn file_ids(file: &std::fs::File) -> (u64, u64) {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    unsafe { libc::fstat(file.as_raw_fd(), &mut st) };
    (st.st_dev as u64, st.st_ino)
}

/// Load the program as main does: with the kernel's executable_cdhash= and executable_boothash= when this process's own
/// apple list `own` holds them handed on by the kernel's runtime and `kernel_started_it` (the kernel started this process
/// as `exe`): apple_strings::for_guest picks them, load gives them only to the image whose signature has that CDHash, and
/// what became of them is said on stderr under the trace, and without it when strings handed on were refused
/// (apple_strings::outcome).
pub fn load_program(exe: &str, dyld_path: &str, argv: &[String], envp: &[String], own: &[String], kernel_started_it: bool) -> std::io::Result<(Loaded, Box<Cpu>)> {
    let asked = crate::apple_strings::for_guest(own, kernel_started_it);
    let (loaded, cpu) = load(exe, dyld_path, argv, envp, asked.as_deref().unwrap_or(&[]))?;
    let (given, always) = crate::apple_strings::outcome(&asked, &loaded.code_signing);
    if always || crate::syscalls::TRACE.load(std::sync::atomic::Ordering::Relaxed) {
        eprintln!("[maclator] the kernel's code-signing strings for the guest: {given}");
    }
    Ok((loaded, cpu))
}

/// Map `exe` and `dyld_path` and build the guest's first stack: argv, envp and the apple[] strings. `code_signing` is
/// the kernel's executable_cdhash= and executable_boothash= for the program when the translator has them, or nothing;
/// they go where the kernel puts them, after dyld_file=, and only if the code signature of the main image as mapped has
/// that CDHash (apple_strings::for_this_image), so another slice of the file, or another file, gets neither
/// unless it carries that same CodeDirectory. The translator never makes a boot hash of its own: without the kernel's
/// values the guest gets neither string.
pub fn load(exe: &str, dyld_path: &str, argv: &[String], envp: &[String], code_signing: &[String]) -> std::io::Result<(Loaded, Box<Cpu>)> {
    let (main_m, main_f) = MachO::open_arm64_file(exe, false)?;
    if main_m.filetype != crate::macho::MH_EXECUTE {
        return Err(std::io::Error::other(format!("{exe}: not an executable")));
    }
    let main = map_image(exe, &main_f, &main_m, MAIN_BASE)?;
    let (edev, eino) = file_ids(&main_f);
    // Closed before dyld is opened: a program with one descriptor free starts.
    drop(main_f);
    let open_dyld = || {
        let (m, f) = MachO::open_arm64_file(dyld_path, true)?;
        if m.filetype != crate::macho::MH_DYLINKER {
            return Err(std::io::Error::other(format!("{dyld_path}: not dyld (filetype {}, want MH_DYLINKER)", m.filetype)));
        }
        Ok((map_image(dyld_path, &f, &m, DYLD_BASE)?, file_ids(&f), m))
    };
    let (dyld, (ddev, dino), dyld_m) = match open_dyld() {
        Ok(d) => d,
        Err(e) => {
            unmap_image(&main);
            return Err(e);
        }
    };
    let Some(entry) = dyld_m.thread_pc.map(|pc| pc.wrapping_add(dyld.slide)) else {
        unmap_image(&dyld);
        unmap_image(&main);
        return Err(std::io::Error::other("dyld has no LC_UNIXTHREAD"));
    };
    let checked = if code_signing.is_empty() {
        Err("none asked for")
    } else {
        crate::apple_strings::for_this_image(code_signing, mapped_code_signature(&main))
    };
    let code_signing: &[String] = if checked.is_ok() { code_signing } else { &[] };

    // Stack
    let stack_lo = unsafe {
        let p = libc::mmap(std::ptr::null_mut(), (STACK_SIZE + 0x10000) as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_ANON | libc::MAP_PRIVATE, -1, 0);
        assert!(p != libc::MAP_FAILED);
        libc::mprotect(p, 0x10000, libc::PROT_NONE); // guard
        p as u64 + 0x10000
    };
    let stack_hi = stack_lo + STACK_SIZE;

    // apple[] strings
    let mut rnd = [0u64; 4];
    for r in rnd.iter_mut() {
        let mut b = [0u8; 8];
        unsafe { libc::arc4random_buf(b.as_mut_ptr() as *mut _, 8) };
        *r = u64::from_le_bytes(b);
    }
    let mut apple: Vec<String> = vec![
        format!("executable_path={exe}"),
        format!("ptr_munge=0x{:x}", rnd[0]),
        format!("main_stack=0x{:x},0x{:x},0x{:x},0x{:x}", stack_hi, STACK_SIZE, stack_lo - 0x10000, 0x10000),
        format!("executable_file=0x{:x},0x{:x}", edev, eino),
        format!("dyld_file=0x{:x},0x{:x}", ddev, dino),
    ];
    // Where the kernel puts them: the two after dyld_file=, the security configuration after th_port=.
    let (security_config, code_signing): (Vec<&String>, Vec<&String>) = code_signing.iter().partition(|s| s.starts_with(crate::apple_strings::SECURITY_CONFIG));
    apple.extend(code_signing.into_iter().cloned());
    apple.extend([
        format!("stack_guard=0x{:x}", rnd[1] & !0xff),
        format!("malloc_entropy=0x{:x},0x{:x}", rnd[2], rnd[3]),
        format!("th_port=0x{:x}", unsafe { libc::mach_thread_self() }),
    ]);
    apple.extend(security_config.into_iter().cloned());

    // Build the string area at the top of the stack.
    let mut sp = stack_hi;
    let mut push_str = |s: &str| -> u64 {
        let bytes = s.as_bytes();
        sp -= bytes.len() as u64 + 1;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), sp as *mut u8, bytes.len());
            *((sp + bytes.len() as u64) as *mut u8) = 0;
        }
        sp
    };
    let exec_path_ptr = push_str(exe);
    let _ = exec_path_ptr;
    let argv_p: Vec<u64> = argv.iter().map(|s| push_str(s)).collect();
    let envp_p: Vec<u64> = envp.iter().map(|s| push_str(s)).collect();
    let apple_p: Vec<u64> = apple.iter().map(|s| push_str(s)).collect();
    sp &= !0xf;
    // pointer area: mh, argc, argv..., 0, envp..., 0, apple..., 0
    let nwords = 2 + argv_p.len() + 1 + envp_p.len() + 1 + apple_p.len() + 1;
    sp -= (nwords as u64) * 8;
    sp &= !0xf;
    let mut w = sp;
    let mut put = |v: u64| {
        unsafe { *(w as *mut u64) = v };
        w += 8;
    };
    put(main.base);
    put(argv_p.len() as u64);
    for p in &argv_p {
        put(*p);
    }
    put(0);
    for p in &envp_p {
        put(*p);
    }
    put(0);
    for p in &apple_p {
        put(*p);
    }
    put(0);

    let mut cpu = Cpu::new();
    cpu.pc = entry;
    cpu.x[31] = sp;
    Ok((Loaded { main, dyld, entry, sp, stack_lo, stack_hi, code_signing: checked }, cpu))
}

/// The code signature of a mapped image, as mapped: the bytes its LC_CODE_SIGNATURE names, read where its segment put
/// them (the file's own bytes at the time of the mapping, not the path's later contents). None if it has none, or it lies
/// outside every segment's file range.
fn mapped_code_signature(img: &Image) -> Option<&[u8]> {
    let (off, len) = crate::apple_strings::code_signature_range(&img.macho.header_bytes)?;
    let end = off.checked_add(len)?;
    // every mapped segment is readable (map_image maps a segment with no protection read-only)
    let seg = img.macho.segments.iter().find(|s| s.name != "__PAGEZERO" && s.fileoff <= off && end <= s.fileoff + s.filesize)?;
    let addr = seg.vmaddr.wrapping_add(img.slide).wrapping_add(off - seg.fileoff);
    Some(unsafe { std::slice::from_raw_parts(addr as *const u8, len as usize) })
}

#[cfg(test)]
mod slide_retry_tests {
    use super::*;

    /// Occupy MAIN_BASE, then load a PIE image that prefers it. Before the main image could slide, this returned
    /// "address 0x500000000 unavailable"; after it, the load succeeds at a slid address.
    ///
    /// The occupying mapping uses MAP_FIXED so the preferred base is genuinely taken, which is the
    /// condition the fix exists for. The NEGATIVE CONTROL is the same load with the base free: it must
    /// land exactly on MAIN_BASE, or the test would pass even if the preferred base were never honoured.
    #[test]
    fn pie_image_slides_when_preferred_base_is_taken() {
        let exe = match std::env::var("MACLATOR_TEST_ARM64_PIE") {
            Ok(p) => p,
            // No fixture, no reading: skip loudly rather than passing vacuously.
            Err(_) => {
                eprintln!("SKIP: set MACLATOR_TEST_ARM64_PIE to a thin arm64 PIE Mach-O");
                return;
            }
        };
        let (macho, file) = MachO::open_arm64_file(&exe, true).expect("parse the fixture");
        assert!(macho.is_pie(), "fixture must be PIE for this test to mean anything");

        // control first: with the base free, the load must take it
        let free = map_image(&exe, &file, &macho, MAIN_BASE).expect("load with the base free");
        assert_eq!(free.slide, MAIN_BASE.wrapping_sub(macho.vm_range().0),
                   "CONTROL FAILED: a free preferred base was not used, so the test below proves nothing");
        unmap_image(&free);

        // now occupy it and load again
        let (lo, hi) = macho.vm_range();
        let squatter = unsafe {
            libc::mmap(MAIN_BASE as *mut _, (hi - lo) as usize, libc::PROT_NONE,
                libc::MAP_ANON | libc::MAP_PRIVATE | libc::MAP_FIXED, -1, 0)
        };
        assert_ne!(squatter, libc::MAP_FAILED, "could not occupy MAIN_BASE");

        let slid = map_image(&exe, &file, &macho, MAIN_BASE).expect("a PIE image must load at a slid address");
        assert_ne!(slid.slide, free.slide, "it reported success but did not actually slide");
        unmap_image(&slid);
        unsafe { libc::munmap(squatter, (hi - lo) as usize) };
    }

    /// dyld is MH_DYLINKER and carries no MH_PIE, so a PIE-only rule refused it ("address 0x580000000 unavailable
    /// and the image is not PIE", amfid's second exit on 27). Occupy DYLD_BASE and load dyld: it must slide.
    /// The same NEGATIVE CONTROL first: with the base free it must land exactly on DYLD_BASE.
    #[test]
    fn dyld_slides_when_its_preferred_base_is_taken() {
        let path = std::env::var("MACLATOR_TEST_DYLD").unwrap_or_else(|_| "/usr/lib/dyld".into());
        let (macho, file) = MachO::open_arm64_file(&path, true).expect("parse dyld");
        assert_eq!(macho.filetype, crate::macho::MH_DYLINKER, "fixture must be dyld for this test to mean anything");
        assert!(!macho.is_pie(), "this dyld carries MH_PIE, so the test would not reach the dyld rule");

        let free = map_image(&path, &file, &macho, DYLD_BASE).expect("load dyld with its base free");
        assert_eq!(free.slide, DYLD_BASE.wrapping_sub(macho.vm_range().0),
                   "CONTROL FAILED: a free preferred base was not used, so the test below proves nothing");
        unmap_image(&free);

        let (lo, hi) = macho.vm_range();
        let squatter = unsafe {
            libc::mmap(DYLD_BASE as *mut _, (hi - lo) as usize, libc::PROT_NONE,
                libc::MAP_ANON | libc::MAP_PRIVATE | libc::MAP_FIXED, -1, 0)
        };
        assert_ne!(squatter, libc::MAP_FAILED, "could not occupy DYLD_BASE");
        let slid = map_image(&path, &file, &macho, DYLD_BASE).expect("dyld must load at a slid address");
        assert_ne!(slid.slide, free.slide, "it reported success but did not actually slide");
        unmap_image(&slid);
        unsafe { libc::munmap(squatter, (hi - lo) as usize) };
    }

    /// A 4 KiB squatter makes the kernel offer a base that is 4 KiB- but not 16 KiB-aligned; the slid image must still
    /// land on a 16 KiB boundary, since arm64 macOS pages are 16 KiB. The test first confirms the kernel really offers
    /// an unaligned address here, and fails loudly if not, because then it could not see the alignment at all.
    #[test]
    fn a_slid_image_is_16k_aligned_when_the_kernel_offers_4k() {
        let exe = match std::env::var("MACLATOR_TEST_ARM64_PIE") {
            Ok(p) => p,
            Err(_) => {
                eprintln!("SKIP: set MACLATOR_TEST_ARM64_PIE to a thin arm64 PIE Mach-O");
                return;
            }
        };
        let (macho, file) = MachO::open_arm64_file(&exe, true).expect("parse the fixture");
        let (lo, hi) = macho.vm_range();
        let want = MAIN_BASE + 0x0100_0000; // clear of the other tests' MAIN_BASE squatters
        let anon = libc::MAP_ANON | libc::MAP_PRIVATE;
        let squatter = unsafe { libc::mmap(want as *mut _, 0x1000, libc::PROT_NONE, anon | libc::MAP_FIXED, -1, 0) };
        assert_eq!(squatter as u64, want, "could not occupy the base");
        let probe = unsafe { libc::mmap(want as *mut _, (hi - lo) as usize, libc::PROT_NONE, anon, -1, 0) };
        assert_ne!(probe, libc::MAP_FAILED);
        unsafe { libc::munmap(probe, (hi - lo) as usize) };
        assert_ne!(probe as u64 % PAGE16, 0, "the kernel offered a 16 KiB-aligned address, so this test cannot see alignment");
        let slid = map_image(&exe, &file, &macho, want).expect("a PIE image must load at a slid address");
        let base = lo.wrapping_add(slid.slide);
        assert_ne!(base, want, "it did not slide");
        assert_eq!(base % PAGE16, 0, "slid to {base:#x}, which is not 16 KiB-aligned");
        unmap_image(&slid);
        unsafe { libc::munmap(squatter, 0x1000) };
    }

    /// The shared cache is mapped MAP_FIXED over the cache window, so an image must never be reserved inside it. A
    /// preferred base that would put the image across CACHE_BASE must end up outside the window, or be refused.
    #[test]
    fn an_image_is_never_reserved_in_the_shared_cache_window() {
        let exe = match std::env::var("MACLATOR_TEST_ARM64_PIE") {
            Ok(p) => p,
            Err(_) => {
                eprintln!("SKIP: set MACLATOR_TEST_ARM64_PIE to a thin arm64 PIE Mach-O");
                return;
            }
        };
        let (macho, file) = MachO::open_arm64_file(&exe, true).expect("parse the fixture");
        let (lo, hi) = macho.vm_range();
        // the window, computed here rather than by the code under test
        let (cs, ce) = (crate::cache::CACHE_BASE, crate::cache::CACHE_BASE + 0x1_8000_0000);
        let inside = |b: u64| b < ce && b + (hi - lo) > cs;
        let want = cs - PAGE16; // the image would straddle CACHE_BASE
        assert!(inside(want), "the fixture is too small to straddle CACHE_BASE");
        match map_image(&exe, &file, &macho, want) {
            Ok(img) => {
                let base = lo.wrapping_add(img.slide);
                assert!(!inside(base), "reserved [{base:#x}, {:#x}) inside the shared-cache window", base + (hi - lo));
                unmap_image(&img);
            }
            Err(e) => assert!(e.to_string().contains("shared-cache window"), "refused, but not for the window: {e}"),
        }
    }
}

#[cfg(test)]
mod one_file_tests {
    use super::*;

    /// A program replaced (by a rename, as an installer replaces one) after its header was read and before it is mapped: what
    /// is mapped is the file the header came from, not the other's bytes under this one's load commands.
    #[test]
    fn a_program_replaced_as_it_is_loaded_is_mapped_from_the_file_that_was_read() {
        let d = std::env::temp_dir().join(format!("mcl-one-file-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let (path, other) = (d.join("program"), d.join("other"));
        std::fs::copy("/usr/bin/true", &path).unwrap();
        std::fs::copy("/bin/ls", &other).unwrap();
        let p = path.to_str().unwrap();
        let (macho, file) = MachO::open_arm64_file(p, true).expect("read the program");
        std::fs::rename(&other, &path).unwrap();
        let now = MachO::open_arm64(p, true).expect("read the other");
        assert_ne!(now.header_bytes, macho.header_bytes, "control: the path names another program now");
        let img = map_image(p, &file, &macho, 0x7d00_0000_0000).expect("map the program");
        let mapped = unsafe { std::slice::from_raw_parts(img.base as *const u8, macho.header_bytes.len()) };
        let same = mapped == &macho.header_bytes[..];
        unmap_image(&img);
        std::fs::remove_dir_all(&d).ok();
        assert!(same, "the bytes mapped are another file's");
    }

    /// An image's segments are told to the guest with the protections its load commands give them, as the kernel maps them on
    /// a Mac: its code can be executed and never written.
    #[test]
    fn an_images_segments_have_the_protections_its_load_commands_give() {
        let (macho, file) = MachO::open_arm64_file("/usr/bin/true", true).expect("read the program");
        let img = map_image("/usr/bin/true", &file, &macho, 0x7c00_0000_0000).expect("map the program");
        let mut seen = Vec::new();
        for s in macho.segments.iter().filter(|s| s.name != "__PAGEZERO" && s.vmsize != 0) {
            let at = s.vmaddr.wrapping_add(img.slide);
            let (start, size, cur, max) = crate::syscalls::protection_tests::told(at);
            assert!(start <= at && start + size > at, "{}", s.name);
            assert_eq!((cur, max), (s.initprot, s.maxprot), "{}", s.name);
            seen.push(s.name.as_str());
        }
        unmap_image(&img);
        assert!(seen.contains(&"__TEXT") && seen.len() > 1, "control: {seen:?}");
    }
}

/// The guest's apple list carrying the kernel's code-signing strings, run end to end in a child of the test binary.
#[cfg(test)]
mod code_signing_tests {
    const CD: &str = "b16d6ca3e1f2a4b5c6d7e8f90a1b2c3d4e5f6071";
    const BH: &str = "0123456789abcdef0123456789abcdef01234567";

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    const RUN: &str = "loader::code_signing_tests::a_guest_named_as_security_critical_starts_with_supplied_signing_strings";

    /// The CDHash the kernel would record for the slice the loader runs of `path` (its arm64 slice as open_arm64 picks it).
    fn loaded_slice_cdhash(path: &str) -> String {
        let m = crate::macho::MachO::open_arm64(path, false).expect("parse the guest");
        let (off, len) = crate::apple_strings::code_signature_range(&m.header_bytes).expect("the guest is signed");
        let all = std::fs::read(path).unwrap();
        let start = (m.slice_offset + off) as usize;
        crate::apple_strings::kernel_cdhash(&all[start..start + len as usize]).expect("the guest's signature parses")
    }

    /// In a child of the test binary (MCL_APPLE_GUEST set): load the guest program as main does (load_program, as for a
    /// process the kernel started as the program), with this process's apple list as the kernel's runtime would hand it
    /// on: the two strings for the guest's own slice (MCL_APPLE_CASE "with"), none ("without"), or with a CDHash that is
    /// not its slice's ("wrongcd"); print the guest's apple[] names from the stack it starts on and what the loader
    /// decided, then run it to its end (the guest's exit ends this process); "wrongcd" exits 0 before running it.
    fn run_guest_in_child(guest: &str, case: &str) -> ! {
        crate::memlimit::init();
        crate::aot::set_enabled(false);
        let fwd = crate::apple_strings::FORWARDED;
        let own = match case {
            "with" => v(&["executable_path=/x/maclator", &format!("{fwd}executable_cdhash={}", loaded_slice_cdhash(guest)), &format!("{fwd}executable_boothash={BH}"), "security_config=0x1"]),
            "wrongcd" => v(&["executable_path=/x/maclator", &format!("{fwd}executable_cdhash={CD}"), &format!("{fwd}executable_boothash={BH}"), "security_config=0x1"]),
            _ => v(&["executable_path=/x/maclator"]),
        };
        let _cp = crate::commpage::CommPage::install();
        let argv = v(&[guest]);
        let envp: Vec<String> = Vec::new();
        let (loaded, mut cpu) = crate::loader::load_program(guest, "/usr/lib/dyld", &argv, &envp, &own, true).expect("load the guest");
        // The stack: mach header, argc, argv..., 0, envp..., 0, apple..., 0.
        let names: Vec<String> = unsafe {
            let mut p = loaded.sp as *const u64;
            let argc = *p.add(1) as usize;
            p = p.add(2 + argc + 1);
            while *p != 0 {
                p = p.add(1);
            }
            p = p.add(1);
            let mut out = Vec::new();
            while *p != 0 {
                let s = std::ffi::CStr::from_ptr(*p as *const libc::c_char).to_string_lossy().into_owned();
                out.push(s);
                p = p.add(1);
            }
            out
        };
        println!("MCL-APPLE {}", names.iter().map(|s| s.split('=').next().unwrap_or("")).collect::<Vec<_>>().join(" "));
        let full: Vec<&String> = names.iter().filter(|s| s.starts_with("executable_cdhash=") || s.starts_with("executable_boothash=") || s.starts_with("security_config=")).collect();
        println!("MCL-APPLE-VALUES {}", full.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" "));
        println!("MCL-APPLE-LOADER {:?}", loaded.code_signing);
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
        if case == "wrongcd" {
            std::process::exit(0);
        }
        crate::workq::prepare();
        crate::memlimit::guest_starts();
        crate::appsandbox::guest_starts();
        crate::engine::run_thread(&mut cpu);
        std::process::exit(3);
    }

    /// End to end, as far as a host without a foreign-architecture exec allows: the program the guest runs is a copy of
    /// /usr/bin/true under a name libmalloc counts as security critical (wifip2pd), and the translator's own apple list
    /// holds the strings the kernel's runtime would hand on, with the CDHash of the slice it runs, read as main reads them
    /// (load_program). With them the guest's libmalloc starts and true exits 0; with a CDHash that is not its slice's the
    /// loader gives it neither and says so on stderr without the trace; a copy under another name starts without them
    /// (the guest harness works), with the loader's own strings alone. That the strings are NEEDED (the critical name without them:
    /// libmalloc's trap, the process ending by SIGTRAP) is shown by the must-fail control, which runs only
    /// with MCL_APPLE_FAILING_CONTROL=1 since each run may leave a crash report on the host: this
    /// default run alone does not show it.
    #[test]
    fn a_guest_named_as_security_critical_starts_with_supplied_signing_strings() {
        if let (Ok(guest), Ok(case)) = (std::env::var("MCL_APPLE_GUEST"), std::env::var("MCL_APPLE_CASE")) {
            run_guest_in_child(&guest, &case);
        }
        let d = std::env::temp_dir().join(format!("mcl-apple-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("cache")).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(d.join("cache"), std::fs::Permissions::from_mode(0o700)).unwrap();
        for name in ["wifip2pd", "true-copy"] {
            std::fs::copy("/usr/bin/true", d.join(name)).expect("copy /usr/bin/true");
        }
        let run = |name: &str, case: &str| {
            std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", RUN, "--test-threads=1", "--nocapture"])
                .env("MCL_APPLE_GUEST", d.join(name))
                .env("MCL_APPLE_CASE", case)
                .env("MACLATOR_CACHE", d.join("cache"))
                .output()
                .unwrap()
        };
        // The harness prints "test <name> ... " before the child's own lines, on the same line.
        let line = |o: &std::process::Output, tag: &str| {
            String::from_utf8_lossy(&o.stdout).lines().find_map(|l| l.find(tag).map(|i| l[i + tag.len()..].to_string())).unwrap_or_default()
        };
        use std::os::unix::process::ExitStatusExt;
        let say = |o: &std::process::Output| format!("status {:?} signal {:?}; stderr {}", o.status.code(), o.status.signal(), String::from_utf8_lossy(&o.stderr).lines().filter(|l| l.contains("maclator") || l.contains("LIBMALLOC")).take(6).collect::<Vec<_>>().join(" | "));

        // the harness control: a name libmalloc does not single out starts without the strings
        let plain = run("true-copy", "without");
        assert_eq!(plain.status.code(), Some(0), "CONTROL: the guest harness did not run true to its end: {}", say(&plain));
        let plain_names = line(&plain, "MCL-APPLE ");
        assert!(plain_names.starts_with("executable_path "), "CONTROL: the child's apple[] line was not read: {plain_names:?}");
        assert!(!plain_names.contains("executable_boothash") && !plain_names.contains("executable_cdhash"), "a guest given nothing got a code-signing string: {plain_names}");
        const BEFORE: &str = "executable_path ptr_munge main_stack executable_file dyld_file stack_guard malloc_entropy th_port";
        assert_eq!(plain_names, BEFORE, "a guest given nothing has another apple list than the loader's own strings");
        let said = |o: &std::process::Output| String::from_utf8_lossy(&o.stderr).lines().filter(|l| l.contains("the kernel's code-signing strings for the guest")).map(str::to_string).collect::<Vec<_>>();
        assert!(said(&plain).is_empty(), "an ordinary none was said without the trace: {:?}", said(&plain));

        let with = run("wifip2pd", "with");
        let names = line(&with, "MCL-APPLE ");
        assert_eq!(with.status.code(), Some(0), "wifip2pd with the kernel's strings did not start and exit 0: {}", say(&with));
        let at = |n: &str| names.split(' ').position(|x| x == n);
        assert!(at("dyld_file").is_some() && at("executable_cdhash") == at("dyld_file").map(|i| i + 1) && at("executable_boothash") == at("dyld_file").map(|i| i + 2),
                "the strings are not where the kernel puts them (after dyld_file=): {names}");
        assert_eq!(line(&with, "MCL-APPLE-VALUES "), format!("executable_cdhash={} executable_boothash={BH} security_config=0x1", loaded_slice_cdhash(d.join("wifip2pd").to_str().unwrap())), "the values changed on the way");
        assert_eq!(line(&with, "MCL-APPLE-LOADER "), "Ok(())", "the loader's decision");
        assert_eq!(names, BEFORE.replace("dyld_file", "dyld_file executable_cdhash executable_boothash") + " security_config", "the apple list with the strings");
        // A name libmalloc does not single out, with the hardened heap its entitlements would ask for (security_config=0x1):
        // the heap it then gets starts, and true runs to its end.
        let hardened = run("true-copy", "with");
        assert!(hardened.status.code() == Some(0) && line(&hardened, "MCL-APPLE-VALUES ").ends_with(" security_config=0x1"), "a program with a hardened heap did not start and exit 0: {}", say(&hardened));
        assert!(said(&with).is_empty(), "strings handed on were said without the trace: {:?}", said(&with));

        let wrong = run("wifip2pd", "wrongcd");
        assert_eq!(wrong.status.code(), Some(0), "wifip2pd with another CDHash: {}", say(&wrong));
        let wrong_names = line(&wrong, "MCL-APPLE ");
        assert!(wrong_names.starts_with("executable_path ") && !wrong_names.contains("executable_cdhash") && !wrong_names.contains("executable_boothash"),
                "strings for another image reached the guest: {wrong_names:?}");
        assert!(line(&wrong, "MCL-APPLE-LOADER ").contains("not the one the kernel hashed"), "the loader's reason: {}", line(&wrong, "MCL-APPLE-LOADER "));
        assert_eq!(wrong_names, BEFORE, "a guest refused the strings has another apple list than the loader's own strings");
        let refused = said(&wrong);
        assert!(refused.len() == 1 && refused[0].contains("none (the image the guest runs is not the one the kernel hashed"),
                "a refusal of strings handed on was not said, once, without the trace: {refused:?}");

        if std::env::var("MCL_APPLE_FAILING_CONTROL").as_deref() == Ok("1") {
            let without = run("wifip2pd", "without");
            // the trap's message: in the report on stderr, or in the report file kept in the store
            let mut err = String::from_utf8_lossy(&without.stderr).into_owned();
            if let Ok(rd) = std::fs::read_dir(d.join("cache").join("crash")) {
                for e in rd.flatten() {
                    err.push_str(&std::fs::read_to_string(e.path()).unwrap_or_default());
                }
            }
            assert_eq!(without.status.signal(), Some(libc::SIGTRAP), "MUST-FAIL CONTROL: wifip2pd without the strings did not end by SIGTRAP: {}", say(&without));
            assert!(err.contains("couldn't find executable_boothash"), "MUST-FAIL CONTROL: not libmalloc's boothash trap: {}", say(&without));
            println!("MCL-APPLE-CONTROL wifip2pd without the strings: signal {:?}, libmalloc's message present", without.status.signal());
        }
        let _ = std::fs::remove_dir_all(&d);
    }
}
