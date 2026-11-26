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

/// The prefix a translator runtime that works with Maclator puts before each of the two names (Maclator's own
/// convention, not an Apple interface).
pub(crate) const FORWARDED: &str = "maclator_guest_";

/// The two names, in the kernel's order.
const NAMES: [&str; 2] = ["executable_cdhash", "executable_boothash"];

/// Most entries read from one list (the kernel bounds the exec area by bytes, not entries; the runtime refuses more
/// than 510 arguments).
const MAX_ENTRIES: usize = 4096;

/// This process's own apple[] strings: the list after the environment's terminating NULL, on the stack the kernel (or
/// the kernel's translator runtime) built. Empty if it cannot be read.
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
            if n > MAX_ENTRIES {
                return Vec::new();
            }
            p = p.add(1);
        }
        let mut p = p.add(1);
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

/// The value the kernel writes for both: 20 bytes as 40 lowercase hex digits ("%02x" each).
fn kernel_form(v: &str) -> bool {
    v.len() == 40 && v.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The guest's two strings from this process's apple[] list `own`: both, in the kernel's order and with the kernel's
/// values, when `kernel_started_it` (the kernel started this process as the program the guest runs) and the runtime
/// handed on both in the kernel's form; otherwise none. The translator's own `executable_cdhash=` and
/// `executable_boothash=` describe the translator's file, never the program, and are never taken.
pub(crate) fn for_guest(own: &[String], kernel_started_it: bool) -> Vec<String> {
    if !kernel_started_it {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(NAMES.len());
    for name in NAMES {
        let key = format!("{FORWARDED}{name}=");
        let mut found = own.iter().filter_map(|s| s.strip_prefix(key.as_str()));
        match (found.next(), found.next()) {
            (Some(v), None) if kernel_form(v) => out.push(format!("{name}={v}")),
            _ => return Vec::new(),
        }
    }
    out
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

    #[test]
    fn a_program_the_kernel_started_gets_both_strings_back_unchanged() {
        assert_eq!(for_guest(&handed_on(), true), v(&[&format!("executable_cdhash={CD}"), &format!("executable_boothash={BH}")]));
    }

    #[test]
    fn a_program_the_kernel_did_not_start_gets_neither() {
        assert!(for_guest(&handed_on(), false).is_empty());
    }

    /// Started directly or re-launched, the translator's list holds the kernel's strings for the translator's own file:
    /// they must never reach the guest, whatever else is in the list.
    #[test]
    fn the_translators_own_strings_never_reach_the_guest() {
        let own = v(&[&format!("executable_cdhash={CD}"), &format!("executable_boothash={BH}"), "stack_guard=0x1"]);
        assert!(for_guest(&own, true).is_empty());
        assert!(for_guest(&own, false).is_empty());
        let mut both = own.clone();
        both.extend(handed_on());
        assert_eq!(for_guest(&both, true), v(&[&format!("executable_cdhash={CD}"), &format!("executable_boothash={BH}")]));
    }

    /// The kernel gives both or neither, so the guest does too.
    #[test]
    fn one_string_alone_gives_neither() {
        for gone in ["maclator_guest_executable_cdhash=", "maclator_guest_executable_boothash="] {
            let own: Vec<String> = handed_on().into_iter().filter(|s| !s.starts_with(gone)).collect();
            assert!(for_guest(&own, true).is_empty(), "without {gone}");
        }
    }

    #[test]
    fn a_value_not_in_the_kernels_form_gives_neither() {
        for bad in [
            &BH[..39],                                           // short
            &format!("{BH}0")[..],                               // long
            "0123456789ABCDEF0123456789abcdef01234567",          // upper case: the kernel writes %02x
            "0123456789abcdef0123456789abcdef0123456g",          // not hex
            "",
        ] {
            let own: Vec<String> = handed_on()
                .into_iter()
                .map(|s| if s.starts_with("maclator_guest_executable_boothash=") { format!("maclator_guest_executable_boothash={bad}") } else { s })
                .collect();
            assert!(for_guest(&own, true).is_empty(), "value {bad:?}");
        }
    }

    #[test]
    fn a_name_handed_on_twice_gives_neither() {
        let mut own = handed_on();
        own.push(format!("maclator_guest_executable_boothash={}", BH.replace('0', "1")));
        assert!(for_guest(&own, true).is_empty());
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
