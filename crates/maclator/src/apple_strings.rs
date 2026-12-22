//! The two apple[] strings a new program gets from the kernel's view of its code signature.
//!
//! The kernel gives every code-signed program `executable_cdhash=` (the CDHash of the slice it runs) and
//! `executable_boothash=` (a salted hash of that CDHash and the boot session, with a salt the kernel keeps), both or
//! neither (xnu, bsd/kern/kern_exec.c, exec_add_apple_strings). libmalloc's xzone allocator takes its bucketing keys
//! from the second and stops the process at start without it in the programs it counts as security critical
//! ("BUG IN LIBMALLOC: couldn't find executable_boothash": wifip2pd, searchpartyd, identityservicesd, imagent and
//! others, chosen by name); dyld keys its saved launch closures on both.
//!
//! The translator builds the guest's apple[] itself (loader.rs), and takes these two only from the kernel. When the
//! kernel started this process as the program (a foreign-architecture exec, as Rosetta 2's), it computed them for the
//! program, and the kernel's translator runtime hands them on to the translator under the names below (Maclator's convention), so that the
//! translator's own x86_64 dyld and libSystem never take them for the translator's. The guest gets them back under
//! their own names, unchanged, both or neither, and only when the file it runs is the one the kernel started. Anywhere
//! else (the translator started directly or re-launched) no pair was handed on for the program, and the guest gets
//! neither, as before.
//!
//! With the two goes a third, `security_config=`, which hardenings the program's entitlements ask for (exec_add_apple_strings
//! too); the kernel computes it for the program's task and the runtime leaves it as it is.

/// The prefix a translator runtime that works with Maclator puts before each of the two names (Maclator's own
/// convention, not an Apple interface).
pub(crate) const FORWARDED: &str = "maclator_guest_";

/// The two names, in the kernel's order.
const NAMES: [&str; 2] = ["executable_cdhash", "executable_boothash"];

/// Most argv or apple[] entries read (the kernel bounds argv by bytes, not entries; the runtime refuses more than 510).
const MAX_ENTRIES: usize = 4096;

/// Most environment entries walked past. The kernel bounds the exec area by bytes, not by entries: each entry costs its
/// string (at least its NUL) and an 8-byte pointer against that bound, so a real list stays near 116 thousand entries at
/// most and never comes near this; it only bounds a walk over memory that is not a list.
const MAX_ENV: usize = 1 << 20;

/// Most NULL words skipped between envp's NULL and apple[0] (exec_env.rs's walk does the same): libc's unsetenv shifts
/// the array it works on down in place, so each variable a start-up removed while the environment was still the stack's
/// array leaves one more NULL there.
const MAX_GAP: usize = 64;

/// How apple[0] begins: the kernel writes the path under this name, and the kernel's translator runtime writes the
/// translator's path under it in its place.
const APPLE0: &[u8] = b"executable_path=";

/// This process's own apple[] strings: the list after the environment's terminating NULL, on the stack the kernel (or
/// the kernel's translator runtime) built, past the NULLs an unsetenv leaves (MAX_GAP). Empty if it cannot be read, and
/// empty if apple[0] is not the path: then the walk stopped early, at a NULL a setenv whose allocation failed left in an
/// envp slot, and what follows is the rest of the environment. Read it before anything changes the environment (main
/// does so first): an unsetenv works on the very array the walk crosses.
pub(crate) fn own() -> Vec<String> {
    extern "C" {
        fn _NSGetArgc() -> *mut libc::c_int;
        fn _NSGetArgv() -> *mut *mut *mut libc::c_char;
    }
    unsafe {
        let (argc, argv) = (_NSGetArgc(), _NSGetArgv());
        if argc.is_null() || argv.is_null() || (*argv).is_null() || *argc < 0 {
            return Vec::new();
        }
        let argv = *argv;
        let argc = *argc as usize;
        if argc > MAX_ENTRIES || !(*argv.add(argc)).is_null() {
            return Vec::new();
        }
        // envp follows argv's NULL, and apple[] follows envp's.
        let mut p = argv.add(argc + 1);
        let mut n = 0;
        while !(*p).is_null() {
            n += 1;
            if n > MAX_ENV {
                return Vec::new();
            }
            p = p.add(1);
        }
        let mut p = p.add(1);
        for _ in 0..MAX_GAP {
            if !(*p).is_null() {
                break;
            }
            p = p.add(1);
        }
        if (*p).is_null() || !std::ffi::CStr::from_ptr(*p).to_bytes().starts_with(APPLE0) {
            return Vec::new();
        }
        let mut out = Vec::new();
        while !(*p).is_null() {
            if out.len() == MAX_ENTRIES {
                return Vec::new();
            }
            out.push(std::ffi::CStr::from_ptr(*p).to_string_lossy().into_owned());
            p = p.add(1);
        }
        out
    }
}

/// Why the guest gets neither string, for the trace.
pub(crate) type Why = &'static str;

/// The value the kernel writes for both: 20 bytes as 40 lowercase hex digits ("%02x" each).
fn kernel_form(v: &str) -> bool {
    v.len() == 40 && v.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The guest's strings from this process's apple[] list `own`: the two, and with them security_config=; both, in the kernel's order and with the kernel's
/// values, when `kernel_started_it` (the kernel started this process as the file the guest runs) and the runtime handed
/// on each exactly once in the kernel's form; otherwise none, and why. The translator's own `executable_cdhash=` and
/// `executable_boothash=` describe the translator's file, never the program, and are never taken. The loader then gives
/// them only to a slice whose code signature has that CDHash (`for_this_image`).
pub(crate) fn for_guest(own: &[String], kernel_started_it: bool) -> Result<Vec<String>, Why> {
    if !kernel_started_it {
        return Err("the kernel did not start this process as the file the guest runs");
    }
    let mut out = Vec::with_capacity(NAMES.len());
    for name in NAMES {
        let key = format!("{FORWARDED}{name}=");
        let mut found = own.iter().filter_map(|s| s.strip_prefix(key.as_str()));
        match (found.next(), found.next()) {
            (Some(v), None) if kernel_form(v) => out.push(format!("{name}={v}")),
            (None, _) => return Err("the kernel's runtime handed on not both (an older runtime, or an unsigned program)"),
            (Some(_), Some(_)) => return Err("a string handed on twice"),
            (Some(_), None) => return Err("a value not in the kernel's form"),
        }
    }
    // The kernel gives every program this one, unchanged by the runtime: here it is the program's own, as the kernel started
    // this process as the program. It goes with the other two only: without a boot hash a hardened heap does not start.
    let mut found = own.iter().filter(|s| s.starts_with(SECURITY_CONFIG));
    if let (Some(s), None) = (found.next(), found.next()) {
        if security_config_form(&s[SECURITY_CONFIG.len()..]) {
            out.push(s.clone());
        }
    }
    Ok(out)
}

/// The string that tells a program which hardenings its entitlements ask for: libmalloc takes its hardened heap from it.
pub(crate) const SECURITY_CONFIG: &str = "security_config=";

/// The form the kernel writes its value in: "0x%x" of 32 bits.
fn security_config_form(v: &str) -> bool {
    v.strip_prefix("0x").is_some_and(|h| (1..=8).contains(&h.len()) && h.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
}

/// What the trace says about the two strings (`asked`, for_guest's answer; `given`, the loader's check), and whether it
/// is said without the trace too: only when the runtime handed both on for a program the kernel started and the loader
/// still refused them for the image it mapped. That is never the ordinary "none", and without a line a program
/// libmalloc counts as security critical would show only libmalloc's trap.
pub(crate) fn outcome(asked: &Result<Vec<String>, Why>, given: &Result<(), Why>) -> (String, bool) {
    match (asked, given) {
        (Err(why), _) => (format!("none ({why})"), false),
        (Ok(_), Err(why)) => (format!("none ({why})"), true),
        (Ok(_), Ok(())) => ("handed on".to_string(), false),
    }
}

const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xfade_0cc0;
const CSMAGIC_CODEDIRECTORY: u32 = 0xfade_0c02;
const CSSLOT_CODEDIRECTORY: u32 = 0;
const CSSLOT_ALTERNATE_CODEDIRECTORIES: u32 = 0x1000;
const CSSLOT_ALTERNATE_CODEDIRECTORY_LIMIT: u32 = 0x1005;

/// The CDHash the kernel records for the code signature `sig` (the bytes a slice's LC_CODE_SIGNATURE names), as 40
/// lowercase hex digits; None where the kernel would refuse the signature or it cannot be read. As xnu's
/// cs_validate_csblob and ubc_cs_blob_add (bsd/kern/ubc_subr.c): of the CodeDirectories in the primary slot and the
/// alternate slots, the first of the best hash type (SHA-384, then SHA-256, then SHA-256 truncated, then SHA-1:
/// hashPriorities), and a later one of the same rank as the best so far refused; that CodeDirectory, its own length,
/// hashed with its own hash type; the first 20 bytes.
pub(crate) fn kernel_cdhash(sig: &[u8]) -> Option<String> {
    extern "C" {
        fn CC_SHA1(data: *const libc::c_void, len: u32, md: *mut u8) -> *mut u8;
        fn CC_SHA256(data: *const libc::c_void, len: u32, md: *mut u8) -> *mut u8;
        fn CC_SHA384(data: *const libc::c_void, len: u32, md: *mut u8) -> *mut u8;
    }
    let be = |o: usize| sig.get(o..o.checked_add(4)?).map(|b| u32::from_be_bytes(b.try_into().unwrap()));
    if be(0)? != CSMAGIC_EMBEDDED_SIGNATURE {
        return None;
    }
    let length = be(4)? as usize;
    let count = be(8)? as usize;
    if length > sig.len() || length < 12 || (length - 12) / 8 < count {
        return None;
    }
    // (rank, offset, length, hash type) of the best CodeDirectory so far
    let mut best: Option<(u32, usize, usize, u8)> = None;
    for n in 0..count {
        let (typ, off) = (be(12 + 8 * n)?, be(16 + 8 * n)? as usize);
        if typ != CSSLOT_CODEDIRECTORY && !(CSSLOT_ALTERNATE_CODEDIRECTORIES..CSSLOT_ALTERNATE_CODEDIRECTORY_LIMIT).contains(&typ) {
            continue;
        }
        let cdlen = be(off.checked_add(4)?)? as usize;
        if be(off)? != CSMAGIC_CODEDIRECTORY || cdlen < 44 || off.checked_add(cdlen)? > length {
            return None;
        }
        let hash_type = *sig.get(off + 37)?;
        let rank = match hash_type {
            1 => 1, // SHA-1
            3 => 2, // SHA-256 truncated
            2 => 3, // SHA-256
            4 => 4, // SHA-384
            _ => 0, // not supported
        };
        match best {
            None => best = Some((rank, off, cdlen, hash_type)),
            Some((r, ..)) if rank > r => best = Some((rank, off, cdlen, hash_type)),
            Some((r, ..)) if rank == r => return None, // the rank of the best so far again: the kernel refuses the signature
            _ => {}
        }
    }
    let (_, off, cdlen, hash_type) = best?;
    let cd = &sig[off..off + cdlen];
    let mut md = [0u8; 48];
    let len = u32::try_from(cd.len()).ok()?;
    unsafe {
        match hash_type {
            1 => CC_SHA1(cd.as_ptr() as *const libc::c_void, len, md.as_mut_ptr()),
            2 | 3 => CC_SHA256(cd.as_ptr() as *const libc::c_void, len, md.as_mut_ptr()),
            4 => CC_SHA384(cd.as_ptr() as *const libc::c_void, len, md.as_mut_ptr()),
            _ => return None,
        };
    }
    Some(md[..20].iter().map(|b| format!("{b:02x}")).collect())
}

/// LC_CODE_SIGNATURE's (dataoff, datasize), from the slice's start, in a 64-bit Mach-O's header and load commands
/// `h`; None if there is none, or the commands cannot be walked. At most 64 MiB, a bound of Maclator's own.
pub(crate) fn code_signature_range(h: &[u8]) -> Option<(u64, u64)> {
    const LC_CODE_SIGNATURE: u32 = 0x1d;
    let rd = |o: usize| h.get(o..o.checked_add(4)?).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let ncmds = rd(16)?;
    let mut p = 32usize;
    for _ in 0..ncmds {
        let (cmd, size) = (rd(p)?, rd(p + 4)? as usize);
        if size < 8 {
            return None;
        }
        if cmd == LC_CODE_SIGNATURE {
            let (off, len) = (rd(p + 8)? as u64, rd(p + 12)? as u64);
            return (len > 0 && len <= 64 << 20).then_some((off, len));
        }
        p = p.checked_add(size)?;
    }
    None
}

/// Whether the two strings `strings` (for_guest's) belong to the image whose code signature, as mapped, is `sig`: its
/// CDHash must be the kernel's executable_cdhash. So they reach only an image whose selected CodeDirectory is the one
/// the kernel hashed (not another slice of the same file, nor a file put in its place after the exec, unless it
/// carries that same CodeDirectory); the code pages themselves are not hashed here.
pub(crate) fn for_this_image(strings: &[String], sig: Option<&[u8]>) -> Result<(), Why> {
    let want = strings.iter().find_map(|s| s.strip_prefix("executable_cdhash=")).ok_or("no executable_cdhash= to check")?;
    let Some(sig) = sig else { return Err("the image the guest runs has no code signature") };
    match kernel_cdhash(sig) {
        Some(have) if have == want => Ok(()),
        Some(_) => Err("the image the guest runs is not the one the kernel hashed (another slice or another file)"),
        None => Err("the code signature of the image the guest runs cannot be read as the kernel reads it"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CD: &str = "b16d6ca3e1f2a4b5c6d7e8f90a1b2c3d4e5f6071";
    const BH: &str = "0123456789abcdef0123456789abcdef01234567";

    fn v(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn handed_on() -> Vec<String> {
        v(&[
            "executable_path=/usr/local/libexec/arm64e-translator/maclator",
            "stack_guard=0x1",
            &format!("maclator_guest_executable_cdhash={CD}"),
            &format!("maclator_guest_executable_boothash={BH}"),
            "security_config=0x18",
        ])
    }

    fn both() -> Vec<String> {
        v(&[&format!("executable_cdhash={CD}"), &format!("executable_boothash={BH}")])
    }

    /// What a program the kernel started is given of `handed_on`.
    fn given() -> Vec<String> {
        [both(), v(&["security_config=0x18"])].concat()
    }

    #[test]
    fn a_program_the_kernel_started_gets_its_strings_back_unchanged() {
        assert_eq!(for_guest(&handed_on(), true), Ok(given()));
    }

    /// The security configuration is given as the kernel wrote it, once, or not at all; the other two do not depend on it.
    #[test]
    fn the_security_configuration_is_the_kernels_or_none() {
        let with = |s: &[&str]| -> Vec<String> { handed_on().into_iter().filter(|x| !x.starts_with("security_config")).chain(v(s)).collect() };
        for good in ["security_config=0x0", "security_config=0x1", "security_config=0xffffffff"] {
            assert_eq!(for_guest(&with(&[good]), true), Ok([both(), v(&[good])].concat()), "{good}");
        }
        for bad in [&[][..], &["security_config="], &["security_config=1"], &["security_config=0x"], &["security_config=0x1G"], &["security_config=0x123456789"], &["security_config=0x1", "security_config=0x1"]] {
            assert_eq!(for_guest(&with(bad), true), Ok(both()), "{bad:?}");
        }
        assert!(for_guest(&with(&["security_config=0x1"]), false).is_err(), "of a program the kernel did not start");
    }

    #[test]
    fn a_program_the_kernel_did_not_start_gets_neither() {
        assert_eq!(for_guest(&handed_on(), false), Err("the kernel did not start this process as the file the guest runs"));
    }

    /// Started directly or re-launched, the translator's list holds the kernel's strings for the translator's own file:
    /// they must never reach the guest, whatever else is in the list.
    #[test]
    fn the_translators_own_strings_never_reach_the_guest() {
        // the translator's own values differ from the ones handed on, so taking them would show
        let own = v(&[&format!("executable_cdhash={}", CD.replace('b', "c")), &format!("executable_boothash={}", BH.replace('1', "9")), "stack_guard=0x1"]);
        assert!(for_guest(&own, true).is_err());
        assert!(for_guest(&own, false).is_err());
        let mut mixed = own.clone();
        mixed.extend(handed_on());
        assert_eq!(for_guest(&mixed, true), Ok(given()));
    }

    /// The kernel gives both or neither, so the guest does too.
    #[test]
    fn one_string_alone_gives_neither() {
        for gone in ["maclator_guest_executable_cdhash=", "maclator_guest_executable_boothash="] {
            let own: Vec<String> = handed_on().into_iter().filter(|s| !s.starts_with(gone)).collect();
            assert!(for_guest(&own, true).is_err(), "without {gone}");
        }
    }

    #[test]
    fn a_value_not_in_the_kernels_form_gives_neither() {
        for key in ["maclator_guest_executable_cdhash=", "maclator_guest_executable_boothash="] {
            for bad in [
                &BH[..39],                                           // short
                &format!("{BH}0")[..],                               // long
                "0123456789ABCDEF0123456789abcdef01234567",          // upper case: the kernel writes %02x
                "0123456789abcdef0123456789abcdef0123456g",          // not hex
                "",
            ] {
                let own: Vec<String> = handed_on().into_iter().map(|s| if s.starts_with(key) { format!("{key}{bad}") } else { s }).collect();
                assert_eq!(for_guest(&own, true), Err("a value not in the kernel's form"), "{key} value {bad:?}");
            }
        }
    }

    /// Only a refusal of strings the runtime handed on is said without the trace; the ordinary "none"s stay quiet.
    #[test]
    fn a_refusal_of_handed_on_strings_is_said_without_the_trace() {
        assert_eq!(outcome(&Ok(both()), &Ok(())), ("handed on".to_string(), false));
        assert_eq!(outcome(&Ok(both()), &Err("x")), ("none (x)".to_string(), true));
        assert_eq!(outcome(&Err("y"), &Err("none asked for")), ("none (y)".to_string(), false));
    }

    #[test]
    fn a_name_handed_on_twice_gives_neither() {
        let mut own = handed_on();
        own.push(format!("maclator_guest_executable_boothash={}", BH.replace('0', "1")));
        assert_eq!(for_guest(&own, true), Err("a string handed on twice"), "executable_boothash twice");
        let mut own = handed_on();
        own.push(format!("maclator_guest_executable_cdhash={}", CD.replace('b', "c")));
        assert_eq!(for_guest(&own, true), Err("a string handed on twice"), "executable_cdhash twice");
    }

    /// A thin or fat file's first slice of `cpu`: its offset in the file and its bytes.
    fn slice_of(path: &str, cpu: u32) -> Option<(u64, Vec<u8>)> {
        let mut f = std::fs::File::open(path).ok()?;
        let slices = crate::slices::read_slices(&mut f).ok()?;
        let s = slices.iter().find(|s| s.cpu == cpu)?;
        let all = std::fs::read(path).ok()?;
        Some((s.offset, all.get(s.offset as usize..(s.offset + s.size) as usize)?.to_vec()))
    }

    /// The signature bytes of a slice (its LC_CODE_SIGNATURE range, read from the file).
    fn signature_of(slice: &[u8]) -> Option<Vec<u8>> {
        let (off, len) = code_signature_range(slice)?;
        Some(slice.get(off as usize..(off + len) as usize)?.to_vec())
    }

    /// Every slice of a file, as (offset, bytes).
    fn all_slices(path: &str) -> Vec<(u64, Vec<u8>)> {
        let mut f = std::fs::File::open(path).unwrap();
        let all = std::fs::read(path).unwrap();
        crate::slices::read_slices(&mut f)
            .unwrap()
            .iter()
            .map(|s| (s.offset, all[s.offset as usize..(s.offset + s.size) as usize].to_vec()))
            .collect()
    }

    /// The kernel's own CDHash of a live process, csops(CS_OPS_CDHASH): the instrument the parse is checked against.
    fn csops_cdhash(pid: libc::pid_t) -> Option<String> {
        extern "C" {
            fn csops(pid: libc::pid_t, ops: u32, useraddr: *mut libc::c_void, usersize: libc::size_t) -> libc::c_int;
        }
        let mut h = [0u8; 20];
        let r = unsafe { csops(pid, 5, h.as_mut_ptr() as *mut libc::c_void, h.len()) };
        (r == 0).then(|| h.iter().map(|b| format!("{b:02x}")).collect())
    }

    /// codesign's output lines for one architecture of a file.
    fn codesign_lines(arch: &str, path: &str) -> Vec<String> {
        let out = std::process::Command::new("/usr/bin/codesign").args(["-dvvv", "-a", arch, path]).output().expect("run codesign");
        (String::from_utf8_lossy(&out.stderr).into_owned() + &String::from_utf8_lossy(&out.stdout)).lines().map(str::to_string).collect()
    }

    /// The parse gives the kernel's CDHash, checked against two instruments independent of it: the kernel's own answer
    /// for a live process (csops on /bin/sleep, started from this process: it must be the parse of one of the file's
    /// slices, the one the kernel chose; from a parent under Rosetta 2 that is the x86_64 slice), and codesign's CDHash=
    /// for /usr/bin/true's arm64e slice.
    #[test]
    fn the_cdhash_parse_gives_the_kernels() {
        let mut child = std::process::Command::new("/bin/sleep").arg("20").spawn().expect("start /bin/sleep");
        std::thread::sleep(std::time::Duration::from_millis(300));
        let kernel = csops_cdhash(child.id() as libc::pid_t);
        let _ = child.kill();
        let _ = child.wait();
        let kernel = kernel.expect("csops CS_OPS_CDHASH on a native /bin/sleep");
        let parsed: Vec<Option<String>> = all_slices("/bin/sleep").iter().map(|(_, b)| signature_of(b).and_then(|s| kernel_cdhash(&s))).collect();
        assert!(!parsed.is_empty() && parsed.iter().all(Option::is_some), "CONTROL: every slice of /bin/sleep parses: {parsed:?}");
        assert!(parsed.iter().any(|p| p.as_deref() == Some(kernel.as_str())), "the kernel's CDHash {kernel} is none of the parsed slices' {parsed:?}");

        let (_, slice) = slice_of("/usr/bin/true", crate::slices::CPU_TYPE_ARM64).expect("/usr/bin/true's arm64e slice");
        let ours = kernel_cdhash(&signature_of(&slice).expect("signed")).expect("parse /usr/bin/true's signature");
        let theirs = codesign_lines("arm64e", "/usr/bin/true").iter().find_map(|l| l.strip_prefix("CDHash=").map(str::to_string)).expect("codesign printed CDHash=");
        assert_eq!(ours, theirs.trim(), "the parse is not codesign's CDHash of /usr/bin/true (arm64e)");
    }

    /// A signature with two CodeDirectories (SHA-1 in the primary slot, SHA-256 in an alternate: codesign's
    /// --digest-algorithm=sha1,sha256 on a copy, which is never run): the kernel uses the SHA-256 one, as codesign's
    /// CDHash= says, not the SHA-1 candidate. And the signatures the kernel refuses give no CDHash.
    #[test]
    fn the_best_codedirectory_is_chosen_and_a_refused_signature_gives_none() {
        let d = std::env::temp_dir().join(format!("mcl-cdrank-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let copy = d.join("two-digests");
        std::fs::copy("/usr/bin/true", &copy).unwrap();
        let c = copy.to_str().unwrap();
        let st = std::process::Command::new("/usr/bin/codesign").args(["-f", "-s", "-", "--digest-algorithm=sha1,sha256", c]).output().expect("run codesign");
        assert!(st.status.success(), "codesign failed: {}", String::from_utf8_lossy(&st.stderr));
        let lines = codesign_lines("arm64e", c);
        let best = lines.iter().find_map(|l| l.strip_prefix("CDHash=").map(|v| v.trim().to_string())).expect("CDHash=");
        let sha1 = lines.iter().find_map(|l| l.strip_prefix("CandidateCDHash sha1=").map(|v| v.trim().to_string())).expect("CandidateCDHash sha1=");
        assert_ne!(best, sha1, "CONTROL: the two candidates differ");
        let (_, slice) = slice_of(c, crate::slices::CPU_TYPE_ARM64).expect("the copy's arm64e slice");
        let good = signature_of(&slice).expect("signed");
        assert_eq!(kernel_cdhash(&good).as_deref(), Some(best.as_str()), "not the SHA-256 CodeDirectory's CDHash");

        let mut bad = good.clone();
        bad[0] ^= 1; // not a SuperBlob
        assert!(kernel_cdhash(&bad).is_none(), "bad magic");
        assert!(kernel_cdhash(&good[..good.len().min(40)]).is_none(), "truncated");
        // both CodeDirectories given one hash type: two of one rank, which the kernel refuses
        let be = |b: &[u8], o: usize| u32::from_be_bytes(b[o..o + 4].try_into().unwrap());
        let count = be(&good, 8) as usize;
        let cds: Vec<usize> = (0..count)
            .filter(|&n| {
                let t = be(&good, 12 + 8 * n);
                t == 0 || (0x1000..0x1005).contains(&t)
            })
            .map(|n| be(&good, 16 + 8 * n) as usize)
            .collect();
        assert_eq!(cds.len(), 2, "CONTROL: the copy carries two CodeDirectories");
        let mut dup = good.clone();
        dup[cds[1] + 36] = dup[cds[0] + 36]; // the hash size goes with the type
        dup[cds[1] + 37] = dup[cds[0] + 37];
        assert!(kernel_cdhash(&dup).is_none(), "two CodeDirectories of one hash type");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_strings_reach_only_the_image_the_kernel_hashed() {
        let (_, slice) = slice_of("/usr/bin/true", crate::slices::CPU_TYPE_ARM64).expect("/usr/bin/true's arm64e slice");
        let sig = signature_of(&slice).expect("signed");
        let cd = kernel_cdhash(&sig).unwrap();
        let strings = v(&[&format!("executable_cdhash={cd}"), &format!("executable_boothash={BH}")]);
        assert_eq!(for_this_image(&strings, Some(&sig)), Ok(()));
        assert!(for_this_image(&both(), Some(&sig)).is_err(), "another file's CDHash was accepted");
        assert!(for_this_image(&strings, None).is_err(), "an unsigned image was accepted");
        let mut unreadable = sig.clone();
        unreadable[0] ^= 1; // not a SuperBlob
        assert_eq!(
            for_this_image(&strings, Some(&unreadable)),
            Err("the code signature of the image the guest runs cannot be read as the kernel reads it"),
            "a signature the parse cannot read was accepted"
        );
    }

    /// Each hash type the kernel ranks is hashed with its own function when it wins (checked against shasum, an
    /// instrument independent of the parse), and the ranks are the kernel's whichever slot each CodeDirectory is in:
    /// SHA-384 over SHA-256 over SHA-256 truncated over SHA-1. The CodeDirectories are /usr/bin/true's (arm64e, the one
    /// the kernel uses) with the hash-type byte and the hash size that goes with it set; they are only hashed, never run.
    #[test]
    fn every_hash_type_is_hashed_with_its_own_function_and_ranked_as_the_kernel_ranks_it() {
        let (_, slice) = slice_of("/usr/bin/true", crate::slices::CPU_TYPE_ARM64).expect("/usr/bin/true's arm64e slice");
        let sig = signature_of(&slice).expect("signed");
        let be = |b: &[u8], o: usize| u32::from_be_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let cd_offsets: Vec<usize> = (0..be(&sig, 8))
            .filter(|&n| {
                let t = be(&sig, 12 + 8 * n) as u32;
                t == CSSLOT_CODEDIRECTORY || (CSSLOT_ALTERNATE_CODEDIRECTORIES..CSSLOT_ALTERNATE_CODEDIRECTORY_LIMIT).contains(&t)
            })
            .map(|n| be(&sig, 16 + 8 * n))
            .collect();
        let at = *cd_offsets.iter().find(|&&o| sig[o + 37] == 2).expect("a SHA-256 CodeDirectory");
        let cd = sig[at..at + be(&sig, at + 4)].to_vec();
        let with_type = |t: u8| {
            let mut c = cd.clone();
            c[36] = match t {
                1 | 3 => 20, // SHA-1 and SHA-256 truncated: 20-byte page hashes
                2 => 32,
                _ => 48, // SHA-384
            };
            c[37] = t;
            c
        };
        // a SuperBlob of the given CodeDirectories: the first in the primary slot, the others in 0x1000, 0x1001, ...
        let blob = |cds: &[&Vec<u8>]| -> Vec<u8> {
            let head = 12 + 8 * cds.len();
            let total = head + cds.iter().map(|c| c.len()).sum::<usize>();
            let mut b = Vec::with_capacity(total);
            b.extend(CSMAGIC_EMBEDDED_SIGNATURE.to_be_bytes());
            b.extend((total as u32).to_be_bytes());
            b.extend((cds.len() as u32).to_be_bytes());
            let mut off = head;
            for (i, c) in cds.iter().enumerate() {
                let slot = if i == 0 { CSSLOT_CODEDIRECTORY } else { CSSLOT_ALTERNATE_CODEDIRECTORIES + i as u32 - 1 };
                b.extend(slot.to_be_bytes());
                b.extend((off as u32).to_be_bytes());
                off += c.len();
            }
            for c in cds {
                b.extend(c.iter());
            }
            b
        };
        let shasum = |bits: &str, data: &[u8]| -> String {
            let f = std::env::temp_dir().join(format!("mcl-cdtype-{}-{bits}", std::process::id()));
            std::fs::write(&f, data).unwrap();
            let out = std::process::Command::new("/usr/bin/shasum").args(["-a", bits, f.to_str().unwrap()]).output().expect("run shasum");
            let _ = std::fs::remove_file(&f);
            let text = String::from_utf8_lossy(&out.stdout).into_owned();
            assert!(out.status.success() && text.len() >= 40, "CONTROL: shasum -a {bits} answered {text:?}");
            text[..40].to_string()
        };
        assert_eq!(kernel_cdhash(&blob(&[&cd])), kernel_cdhash(&sig), "CONTROL: the SuperBlob rebuilt around the kernel's CodeDirectory");
        for (t, bits) in [(1u8, "1"), (2, "256"), (3, "256"), (4, "384")] {
            let c = with_type(t);
            assert_eq!(kernel_cdhash(&blob(&[&c])), Some(shasum(bits, &c)), "hash type {t} is not hashed with SHA-{bits}");
        }
        for (lo, hi) in [(1u8, 3u8), (3, 2), (2, 4), (1, 4)] {
            let (a, b) = (with_type(lo), with_type(hi));
            let want = kernel_cdhash(&blob(&[&b]));
            assert!(want.is_some() && want != kernel_cdhash(&blob(&[&a])), "CONTROL: types {lo} and {hi} hash apart");
            assert_eq!(kernel_cdhash(&blob(&[&a, &b])), want, "type {hi} must win over type {lo} (it is in an alternate slot)");
            assert_eq!(kernel_cdhash(&blob(&[&b, &a])), want, "type {hi} must win over type {lo} (it is in the primary slot)");
        }
    }

    /// own() reads the apple list past an environment longer than its first cap of 4096 entries: a child of the test
    /// binary, started with 5000 more environment entries, reads its own list from its first entry, executable_path=.
    #[test]
    fn own_reads_past_a_long_environment() {
        const NAME: &str = "apple_strings::tests::own_reads_past_a_long_environment";
        if std::env::var_os("MCL_OWN_CHILD").is_some() {
            let own = own();
            println!("MCL-OWN {} {} envp {}", own.len(), own.first().map(|s| s.split('=').next().unwrap_or("")).unwrap_or("-"), std::env::vars_os().count());
            use std::io::Write as _;
            let _ = std::io::stdout().flush();
            std::process::exit(0);
        }
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", NAME, "--test-threads=1", "--nocapture"]).env("MCL_OWN_CHILD", "1");
        for i in 0..5000 {
            cmd.env(format!("MCL_PAD_{i}"), "x");
        }
        let out = cmd.output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let line = text.lines().find_map(|l| l.find("MCL-OWN ").map(|i| l[i + 8..].to_string())).unwrap_or_default();
        let envp: usize = line.rsplit(' ').next().and_then(|n| n.parse().ok()).unwrap_or(0);
        assert!(envp > 5000, "CONTROL: the child did not start with more than 5000 environment entries: {line:?} (status {:?})", out.status);
        let mut words = line.split(' ');
        let (count, first) = (words.next().and_then(|n| n.parse::<usize>().ok()).unwrap_or(0), words.next().unwrap_or(""));
        assert!(count > 0 && first == "executable_path", "own() read past {envp} environment entries: {line:?}");
    }

    const ENVP: &str = "apple_strings::tests::own_reads_past_what_a_start_up_did_to_envp";

    /// What a start-up can leave in the stack's envp array before main, done in a child of the test binary before it
    /// reads its apple[] list: libc's unsetenv while the environment is still that array ("unset", of two variables: the
    /// array shifts down and leaves one more NULL before apple[] for each), and a setenv whose allocation failed ("null":
    /// NULL in the slot it was replacing, here the first, with variables after it). After the unsetenvs own() still reads
    /// the apple[] list; after the stray NULL it reads none, never the environment strings after it: two of them here are
    /// the very forwarded names, so a walk that took them for apple[] would offer the guest an environment's values as the
    /// kernel's. CONTROL: the environment was the stack's array, and after the unsetenvs that array ends in three NULLs
    /// (its own and the two the shifts left), so the change is where the walk looks.
    #[test]
    fn own_reads_past_what_a_start_up_did_to_envp() {
        if let Ok(mode) = std::env::var("MCL_ENVP_CHILD") {
            extern "C" {
                fn _NSGetArgc() -> *mut libc::c_int;
                fn _NSGetArgv() -> *mut *mut *mut libc::c_char;
                fn _NSGetEnviron() -> *mut *mut *mut libc::c_char;
            }
            unsafe {
                let envp = (*_NSGetArgv()).add(*_NSGetArgc() as usize + 1);
                println!("MCL-ENVP-STACK {}", *_NSGetEnviron() == envp);
                if mode == "unset" {
                    libc::unsetenv(c"MCL_GONE".as_ptr());
                    libc::unsetenv(c"MCL_GONE2".as_ptr());
                    let mut p = envp;
                    while !(*p).is_null() {
                        p = p.add(1);
                    }
                    let mut gap = 0;
                    while gap < 128 && (*p).is_null() {
                        gap += 1;
                        p = p.add(1);
                    }
                    println!("MCL-ENVP-GAP {gap}");
                } else {
                    *envp = std::ptr::null_mut();
                }
            }
            let own = own();
            let keys: Vec<&str> = own.iter().map(|s| s.split('=').next().unwrap_or("")).collect();
            println!("MCL-ENVP-OWN {}", keys.join(","));
            println!("MCL-ENVP-GUEST {}", match for_guest(&own, true) {
                Ok(v) => format!("ok {}", v.len()),
                Err(why) => format!("err {why}"),
            });
            println!("MCL-ENVP-LIVE {}", std::env::var_os("MCL_GONE").is_some() || std::env::var_os("MCL_GONE2").is_some());
            use std::io::Write as _;
            let _ = std::io::stdout().flush();
            std::process::exit(0);
        }
        let run = |mode: &str| {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", ENVP, "--test-threads=1", "--nocapture"])
                .env_clear()
                .env("A", "1")
                .env("MCL_GONE", "x")
                .env("MCL_GONE2", "y")
                .env("MCL_ENVP_CHILD", mode)
                .env(format!("{FORWARDED}executable_cdhash"), "ab".repeat(20))
                .env(format!("{FORWARDED}executable_boothash"), "cd".repeat(20))
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout).into_owned();
            let after = |tag: &str| text.lines().find_map(|l| l.find(tag).map(|i| l[i + tag.len()..].to_string()));
            assert_eq!(after("MCL-ENVP-STACK "), Some("true".into()), "CONTROL ({mode}): the environment was not the stack's array; status {:?}", out.status);
            assert!(out.status.success(), "the child ({mode}) did not run to its end: status {:?}", out.status);
            (after("MCL-ENVP-OWN "), after("MCL-ENVP-GUEST ").unwrap_or_default(), after("MCL-ENVP-LIVE "), after("MCL-ENVP-GAP "))
        };
        let (keys, guest, live, gap) = run("unset");
        assert_eq!(live, Some("false".into()), "CONTROL: the unsetenvs did not remove MCL_GONE and MCL_GONE2");
        assert_eq!(gap, Some("3".into()), "CONTROL: the unsetenvs did not leave their NULLs in the stack's array");
        let keys = keys.unwrap_or_default();
        let keys: Vec<&str> = keys.split(',').collect();
        assert!(keys.first() == Some(&"executable_path") && keys.contains(&"main_stack"), "after an unsetenv own() read {keys:?}, not the apple[] list");
        assert!(guest.starts_with("err "), "after an unsetenv the guest was given {guest}: the test's own apple[] list holds no forwarded names");
        let (keys, guest, _, _) = run("null");
        assert_eq!(keys, Some(String::new()), "after a stray NULL in envp own() read {keys:?}");
        assert!(guest.starts_with("err "), "after a stray NULL in envp the guest was given the environment's values as the kernel's: {guest}");
    }

    /// The list this process really started with (here the test binary's, as the kernel or Rosetta 2 built it): it
    /// must be the apple[] list, which on macOS always begins with executable_path= and holds main_stack= and th_port=.
    /// (libSystem empties stack_guard= and malloc_entropy= in place once it has read them, so by now they read as "".)
    #[test]
    fn own_reads_this_processs_apple_list() {
        let own = own();
        assert!(own.first().is_some_and(|s| s.starts_with("executable_path=")), "first entry {:?}", own.first());
        for key in ["main_stack=", "th_port="] {
            assert!(own.iter().any(|s| s.starts_with(key)), "no {key} in {} entries", own.len());
        }
        // and not the environment: no entry is one of this process's environment strings
        let env: Vec<String> = std::env::vars_os().map(|(k, v)| format!("{}={}", k.to_string_lossy(), v.to_string_lossy())).collect();
        assert!(!own.iter().any(|s| env.contains(s) && !s.starts_with("executable_path=")), "an environment string was read as apple[]");
    }
}
