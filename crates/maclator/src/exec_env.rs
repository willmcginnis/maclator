//! The environment the kernel delivered to this process at exec, read back from the kernel.
//!
//! The translator's own x86_64 libSystem runs its initializers before the translator's main, and they may change the
//! environment. libxpc's does: it reads XPC_FLAGS, whose bit 0 says launchd manages the process, records that, and then
//! rewrites the variable to "0x%llx" of (flags & 0x82), clearing that bit. A native program has one libxpc, which reads
//! launchd's value; the guest's own libxpc runs second, and a guest given the translator's environment reads the
//! rewritten value and decides it is not managed.
//!
//! setenv on a variable the process was started with puts a new string in that environment slot and leaves the string
//! the kernel wrote where it was, so the kernel's string area still holds the environment as it was delivered. The
//! kernel hands that area back to the process (KERN_PROCARGS2: argc, then the area after the "executable_path=" key:
//! the path, padding to 8 bytes, the argument strings, the environment strings, padding to 8 bytes, the apple[]
//! strings; xnu bsd/kern/kern_exec.c exec_copyout_strings, and kern_sysctl.c sysctl_procargsx). The environment's end
//! is where the apple[] strings begin, which this process's apple[1] points at: nothing in the area marks it, and
//! libSystem empties some apple[] strings in place once it has read them.

/// Why the kernel's environment was not read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NotRead {
    /// The kernel would not give it, or not whole (a sysctl refused, a sandbox, an area larger than one read returns),
    /// or an entry the translator cannot pass on: said under the trace.
    Refused(&'static str),
    /// This process's area or arrays are not as the kernel lays them out: said without the trace too.
    Unexpected(&'static str),
}

/// The translator's own variables (MACLATOR_*) the guest still gets, taken from the environment as the translator left
/// it (it sets MACLATOR_DUMP_ON_FAULT itself, from --dump-on-fault); its other MACLATOR_* variables never reach the guest.
const PASSED: [&str; 5] = ["MACLATOR_DUMP_ON_FAULT", "MACLATOR_GPU_BRIDGE", "MACLATOR_JIT_THRESHOLD", "MACLATOR_STATS", "MACLATOR_FALLBACK_HIST"];

/// Most argv or envp slots walked: the kernel bounds the exec area by bytes, and each entry costs at least its NUL and an
/// 8-byte pointer against that bound, so a real list stays near 116 thousand entries; this only bounds a walk over
/// memory that is not a list.
const MAX_SLOTS: usize = 1 << 20;

/// The length of the key the kernel strips from the area's start ("executable_path=").
const KEY: usize = 16;

/// One envp slot of this process's stack array, as exec_time finds it: the offset of its string in the kernel's area, or,
/// for a slot this process's start-up gave a string of its own (setenv on a delivered variable), that string's name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Slot {
    At(usize),
    Moved(Vec<u8>),
}

/// The environment the kernel delivered to this process, in its order, read from the kernel's copy of the area and
/// checked against this process's stack arrays. Read it first in main, before anything changes the environment: an
/// unsetenv shifts the very array the walk crosses.
pub(crate) fn exec_time() -> Result<Vec<String>, NotRead> {
    let (env, apple0, apple1) = stack_slots().ok_or(NotRead::Unexpected("this process's stack arrays cannot be walked"))?;
    let area = area()?;
    let inside = |p: usize| p.checked_sub(area.base).filter(|&o| o < area.bytes.len());
    // A slot outside the area holds a string of this process's own (setenv's). Its name is read only where the
    // environment as it is now still holds that very string: a slot left behind when the environment moved to the heap
    // may hold a string freed since.
    let live = live_strings();
    let mut slots = Vec::with_capacity(env.len());
    for &p in &env {
        slots.push(match inside(p) {
            Some(o) => Slot::At(o),
            None if live.contains(&p) => Slot::Moved(unsafe { std::ffi::CStr::from_ptr(p as *const libc::c_char) }.to_bytes().split(|&b| b == b'=').next().unwrap_or(&[]).to_vec()),
            None => return Err(NotRead::Unexpected("an environment slot holds a string the process no longer has")),
        });
    }
    parse(&area.bytes, area.argc, &slots, apple0.and_then(inside), apple1.and_then(inside))
}

/// The addresses of the strings in the environment as it is now (*_NSGetEnviron(), which a setenv of a new name moves
/// to the heap), at most MAX_SLOTS.
fn live_strings() -> std::collections::HashSet<usize> {
    extern "C" {
        fn _NSGetEnviron() -> *mut *mut *mut libc::c_char;
    }
    let mut out = std::collections::HashSet::new();
    unsafe {
        let e = _NSGetEnviron();
        if e.is_null() || (*e).is_null() {
            return out;
        }
        let mut p = *e;
        while !(*p).is_null() && out.len() < MAX_SLOTS {
            out.insert(*p as usize);
            p = p.add(1);
        }
    }
    out
}

/// Most NULL words skipped between envp's NULL and apple[0]: libc's unsetenv shifts the array it works on down in place,
/// so each variable a start-up removed while the environment was still the stack's array leaves one more NULL there.
const MAX_GAP: usize = 64;

/// The address in every envp slot of this process's stack arrays as they are now, apple[0]'s (the path, which the kernel
/// writes before the arguments, and the kernel route's runtime replaces with its own) and apple[1]'s (the first string
/// the kernel writes after the environment). The walk is apple_strings::own's: argv, its NULL, envp, its NULL, apple[],
/// past the NULLs an unsetenv leaves (MAX_GAP). None if it cannot be walked.
fn stack_slots() -> Option<(Vec<usize>, Option<usize>, Option<usize>)> {
    extern "C" {
        fn _NSGetArgc() -> *mut libc::c_int;
        fn _NSGetArgv() -> *mut *mut *mut libc::c_char;
    }
    unsafe {
        let (argc, argv) = (_NSGetArgc(), _NSGetArgv());
        if argc.is_null() || argv.is_null() || (*argv).is_null() || *argc < 0 {
            return None;
        }
        let argv = *argv;
        let argc = *argc as usize;
        if argc > MAX_SLOTS || !(*argv.add(argc)).is_null() {
            return None;
        }
        let mut p = argv.add(argc + 1);
        let mut env = Vec::new();
        while !(*p).is_null() {
            if env.len() == MAX_SLOTS {
                return None;
            }
            env.push(*p as usize);
            p = p.add(1);
        }
        let mut apple = p.add(1);
        for _ in 0..MAX_GAP {
            if !(*apple).is_null() {
                break;
            }
            apple = apple.add(1);
        }
        let apple0 = (!(*apple).is_null()).then(|| *apple as usize);
        let apple1 = if (*apple).is_null() || (*apple.add(1)).is_null() { None } else { Some(*apple.add(1) as usize) };
        Some((env, apple0, apple1))
    }
}

/// The kernel's string area of this process, as KERN_PROCARGS2 gives it: the argc the kernel recorded, the area's bytes
/// from the exec path on, and the address of the first of them (the area ends at the stack's top, kern.usrstack64).
struct Area {
    argc: usize,
    bytes: Vec<u8>,
    base: usize,
}

fn area() -> Result<Area, NotRead> {
    use NotRead::{Refused, Unexpected};
    const CTL_KERN: libc::c_int = 1;
    const KERN_PROCARGS2: libc::c_int = 49;
    let mut mib = [CTL_KERN, KERN_PROCARGS2, unsafe { libc::getpid() }];
    let mut size: libc::size_t = 0;
    if unsafe { libc::sysctl(mib.as_mut_ptr(), 3, std::ptr::null_mut(), &mut size, std::ptr::null_mut(), 0) } != 0 {
        return Err(Refused("KERN_PROCARGS2 refused the area's size"));
    }
    let argmax = sysctl_named::<libc::c_int>(c"kern.argmax").ok_or(Refused("kern.argmax unread"))?;
    if size < 4 + 8 {
        return Err(Unexpected("the area is shorter than an argc and a path"));
    }
    // The kernel copies out at most kern.argmax bytes of the area, and of a longer one only its end; the area holds the
    // apple[] strings too, so an environment near the exec limit makes one.
    if size - 4 > argmax.max(0) as usize {
        return Err(Refused("the area is larger than the kernel gives back whole (kern.argmax)"));
    }
    let mut buf = vec![0u8; size];
    let mut got = size;
    if unsafe { libc::sysctl(mib.as_mut_ptr(), 3, buf.as_mut_ptr() as *mut libc::c_void, &mut got, std::ptr::null_mut(), 0) } != 0 {
        return Err(Refused("KERN_PROCARGS2 refused the area"));
    }
    if got != size {
        return Err(Unexpected("the area changed size between the kernel's two answers"));
    }
    let top = sysctl_named::<u64>(c"kern.usrstack64").ok_or(Refused("kern.usrstack64 unread"))?;
    let argc = i32::from_ne_bytes(buf[..4].try_into().unwrap());
    let bytes = buf.split_off(4);
    let base = (top as usize).checked_sub(bytes.len()).ok_or(Unexpected("the area is larger than the stack's top"))?;
    Ok(Area { argc: usize::try_from(argc).map_err(|_| Unexpected("a negative argc"))?, bytes, base })
}

/// A sysctl read by name into a T (an int or a 64-bit value); None if refused or not that size.
fn sysctl_named<T: Copy + Default>(name: &std::ffi::CStr) -> Option<T> {
    let mut v = T::default();
    let mut n = std::mem::size_of::<T>();
    let r = unsafe { libc::sysctlbyname(name.as_ptr(), &mut v as *mut T as *mut libc::c_void, &mut n, std::ptr::null_mut(), 0) };
    (r == 0 && n == std::mem::size_of::<T>()).then_some(v)
}

/// The environment in the kernel's area `d` (KERN_PROCARGS2's bytes after argc: the exec path, its padding, `argc`
/// argument strings, the environment, its padding, the apple[] strings), whose apple[1] is at `apple1`; `slots` are this
/// process's envp slots now. `apple0` is where apple[0] points if that is inside `d`, which it never is when the walk found
/// the real apple[]: the kernel's path string begins before `d`, the runtime's is its own; a walk that stopped early (a
/// NULL left in envp by a setenv whose allocation failed) takes two environment strings for apple[0] and apple[1]. (Not
/// caught: such a NULL followed by a string of the process's own, which lies outside `d`.) The environment is the strings from the end of the arguments to the padding before apple[1].
/// The kernel pads with NULs, so an empty string at the end of the environment is taken only where a slot points at it.
/// Every slot that still points into the area must point at one of these strings, in order, and a slot this process's
/// start-up gave a string of its own must name one of the strings between its neighbours: otherwise the area is not read
/// as the kernel laid it out, and nothing is returned. Strings the start-up removed from the array are returned: they are
/// what the kernel delivered.
pub(crate) fn parse(d: &[u8], argc: usize, slots: &[Slot], apple0: Option<usize>, apple1: Option<usize>) -> Result<Vec<String>, NotRead> {
    use NotRead::Unexpected;
    if apple0.is_some() {
        return Err(Unexpected("apple[0] points into the area's strings: the walk did not find apple[]"));
    }
    if d.len() % 8 != 0 {
        return Err(Unexpected("the area's length is not the kernel's (a multiple of 8)"));
    }
    let nul = |from: usize| d.get(from..).and_then(|s| s.iter().position(|&b| b == 0)).map(|z| from + z);
    let path_end = nul(0).ok_or(Unexpected("the exec path has no end"))?;
    // The path is padded to 8 bytes from the area's start, KEY bytes before d (exec_extract_strings), however the first
    // argument begins: an empty argument is one NUL, so the padding is counted, not skipped.
    let mut at = (KEY + path_end + 1).next_multiple_of(8) - KEY;
    if at > d.len() || d[path_end..at].iter().any(|&b| b != 0) {
        return Err(Unexpected("the exec path's padding is not the kernel's"));
    }
    for _ in 0..argc {
        at = nul(at).ok_or(Unexpected("an argument string has no end"))? + 1;
    }
    let e0 = at;
    let a0 = apple1.ok_or(Unexpected("apple[1] is not in the kernel's area"))?;
    if a0 < e0 || a0 >= d.len() || (KEY + a0) % 8 != 0 || d[a0 - 1] != 0 {
        return Err(Unexpected("apple[1] is not where the kernel's environment ends"));
    }
    let mut starts = Vec::new();
    let mut p = e0;
    while p < a0 {
        starts.push(p);
        p = nul(p).ok_or(Unexpected("an environment string has no end"))? + 1;
    }
    // The NULs after the last non-empty string are the kernel's padding, but for empty strings a slot points at.
    let mut keep = starts.iter().rposition(|&s| d[s] != 0).map_or(0, |i| i + 1);
    for s in slots {
        if let Slot::At(o) = s {
            if let Ok(i) = starts.binary_search(o) {
                keep = keep.max(i + 1);
            }
        }
    }
    let end = if keep == 0 { e0 } else { starts[keep - 1] + strlen(d, starts[keep - 1]) + 1 };
    if (KEY + end).next_multiple_of(8) - KEY != a0 {
        return Err(Unexpected("the environment's padding is not the kernel's"));
    }
    starts.truncate(keep);
    let name = |s: usize| {
        let b = &d[s..s + strlen(d, s)];
        b.split(|&c| c == b'=').next().unwrap_or(b)
    };
    // The names of moved slots since the last slot in the area must be found, in order, among the strings after it.
    let found_in = |lo: usize, hi: usize, pending: &[&[u8]]| {
        let mut names = (lo..hi).map(|i| name(starts[i]));
        pending.iter().all(|n| names.any(|m| m == *n))
    };
    let mut next = 0usize;
    let mut pending: Vec<&[u8]> = Vec::new();
    for s in slots {
        match s {
            Slot::At(o) => {
                let i = starts.binary_search(o).map_err(|_| Unexpected("an environment slot points into the area, not at one of its environment strings"))?;
                if i < next {
                    return Err(Unexpected("the environment slots are not in the area's order"));
                }
                if !found_in(next, i, &pending) {
                    return Err(Unexpected("a variable this process's start-up set is not among the kernel's strings"));
                }
                pending.clear();
                next = i + 1;
            }
            Slot::Moved(n) => pending.push(n),
        }
    }
    if !found_in(next, starts.len(), &pending) {
        return Err(Unexpected("a variable this process's start-up set is not among the kernel's strings"));
    }
    starts
        .iter()
        .map(|&s| String::from_utf8(d[s..s + strlen(d, s)].to_vec()).map_err(|_| NotRead::Refused("an entry is not UTF-8, which the translator cannot pass on")))
        .collect()
}

/// The length of the NUL-terminated string at `s` in `d` (the caller found its NUL).
fn strlen(d: &[u8], s: usize) -> usize {
    d[s..].iter().position(|&b| b == 0).unwrap_or(d.len() - s)
}

/// The guest's environment: the one the kernel delivered (`exec`, exec_time's), less the translator's own MACLATOR_*
/// variables but for the ones it passes on (PASSED), which come from the environment as the translator left it; and if
/// the kernel's could not be read, the translator's environment, as before. The guest's own start-up then does to it
/// what it does natively (its libxpc reads launchd's XPC_FLAGS and rewrites it itself). With it, the line to say, if one
/// is said (main says it once stderr is where it goes, after --trace-file has moved it): under the trace, how many entries
/// and the names of the variables the translator's own start-up changed (never values); why the kernel's was not read,
/// without the trace too where the area was not as the kernel lays it out. A variable the translator sets with set_var
/// reaches the guest only through PASSED.
pub(crate) fn guest_environment(exec: &Result<Vec<String>, NotRead>) -> (Vec<String>, Option<String>) {
    let trace = crate::syscalls::TRACE.load(std::sync::atomic::Ordering::Relaxed);
    match exec {
        Ok(list) => {
            let live: Vec<(String, String)> = std::env::vars_os().map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned())).collect();
            let out = with_passed(list, &live);
            let line = trace.then(|| format!("[env] guest environment from the exec: {} entries; the translator's own start-up changed: {}", out.len(), changed(list, &live)));
            (out, line)
        }
        Err(e) => {
            // An entry that is not UTF-8 (a reason the kernel's was refused) is passed with what is not replaced: std's vars()
            // would end the program at its start for one.
            let out = std::env::vars_os()
                .map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned()))
                .filter(|(k, _)| !k.starts_with("MACLATOR_") || PASSED.contains(&k.as_str()))
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            (out, said(e, trace))
        }
    }
}

/// The name of an environment entry: up to its first '=' (all of it if it has none).
fn name_of(e: &str) -> &str {
    e.split('=').next().unwrap_or(e)
}

/// `exec` in its order, less MACLATOR_* entries, with each PASSED variable the translator's environment `live` holds:
/// each entry of the kernel's list that assigns one takes the next entry of that name in `live` (so a variable given twice
/// is passed twice, as before; one cursor a name, so each entry of `live` is looked at once a name), and the ones the
/// kernel's list did not name (the translator set them itself) follow the rest. An entry with no '=' is no variable: the
/// translator's environment never lists one, so it takes nothing.
fn with_passed(exec: &[String], live: &[(String, String)]) -> Vec<String> {
    let mut out = Vec::with_capacity(exec.len() + PASSED.len());
    let mut taken = vec![false; live.len()];
    let mut cursor = [0usize; PASSED.len()];
    for e in exec {
        let n = name_of(e);
        if !n.starts_with("MACLATOR_") {
            out.push(e.clone());
        } else if let Some(p) = PASSED.iter().position(|&k| k == n).filter(|_| e.contains('=')) {
            if let Some(i) = (cursor[p]..live.len()).find(|&i| live[i].0 == n) {
                cursor[p] = i + 1;
                taken[i] = true;
                out.push(format!("{n}={}", live[i].1));
            } else {
                cursor[p] = live.len();
            }
        }
    }
    for (i, (k, v)) in live.iter().enumerate() {
        if !taken[i] && PASSED.contains(&k.as_str()) {
            out.push(format!("{k}={v}"));
        }
    }
    out
}

/// The names, sorted, of the variables whose first value differs between the kernel's list `exec` and the translator's
/// environment `live`, or that only one of them holds, less MACLATOR_*: what the translator's own start-up changed. Only a
/// name is ever printed: an entry whose name is empty or absent (no '=', or a leading '=') is only counted, and a key of the
/// translator's environment with '=' in it (Rust splits such an entry after its first byte) is not a name. Each list is
/// indexed once, in a hash map, and the changed names are collected in sorted order.
fn changed(exec: &[String], live: &[(String, String)]) -> String {
    use std::collections::{BTreeSet, HashMap};
    let mut kernel: HashMap<&str, &str> = HashMap::with_capacity(exec.len());
    let mut unnamed = 0usize;
    for e in exec {
        match e.split_once('=') {
            Some((k, v)) if !k.is_empty() => {
                kernel.entry(k).or_insert(v);
            }
            _ => unnamed += 1,
        }
    }
    let mut mine: HashMap<&str, &str> = HashMap::with_capacity(live.len());
    for (k, v) in live {
        if !k.is_empty() && !k.contains('=') {
            mine.entry(k.as_str()).or_insert(v.as_str());
        }
    }
    let names: BTreeSet<&str> = kernel.keys().chain(mine.keys()).copied().filter(|k| !k.starts_with("MACLATOR_") && kernel.get(k) != mine.get(k)).collect();
    let mut out = if names.is_empty() { "none".to_string() } else { names.into_iter().collect::<Vec<_>>().join(", ") };
    if unnamed > 0 {
        out.push_str(&format!(" (entries without a name: {unnamed})"));
    }
    out
}

/// The line that says why the kernel's environment was not read, if one is said: always where the area was not as the
/// kernel lays it out, under the trace for a refusal.
fn said(e: &NotRead, trace: bool) -> Option<String> {
    match e {
        NotRead::Unexpected(why) => Some(format!("[env] exec-time environment unreadable ({why}); using the translator's")),
        NotRead::Refused(why) if trace => Some(format!("[env] exec-time environment unreadable ({why}); using the translator's")),
        NotRead::Refused(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel's string area for an exec, as KERN_PROCARGS2 gives it (xnu exec_save_path, exec_extract_strings,
    /// exec_add_apple_strings): "executable_path=" and the path, NUL-padded to 8 bytes; the argument and environment
    /// strings, NUL-padded to 8; the apple[] strings after the path, NUL-padded to 8; less the 16-byte key. Returns the
    /// area, the offset of every environment string, and apple[1]'s.
    fn kernel_area(path: &str, argv: &[&[u8]], envp: &[&[u8]], apple: &[&str]) -> (Vec<u8>, Vec<usize>, usize) {
        let mut a: Vec<u8> = b"executable_path=".to_vec();
        a.extend(path.as_bytes());
        a.push(0);
        while a.len() % 8 != 0 {
            a.push(0);
        }
        for s in argv {
            a.extend(*s);
            a.push(0);
        }
        let mut env = Vec::new();
        for s in envp {
            env.push(a.len() - KEY);
            a.extend(*s);
            a.push(0);
        }
        while a.len() % 8 != 0 {
            a.push(0);
        }
        let apple1 = a.len() - KEY;
        for s in apple {
            a.extend(s.as_bytes());
            a.push(0);
        }
        while a.len() % 8 != 0 {
            a.push(0);
        }
        (a.split_off(KEY), env, apple1)
    }

    /// A start-up the guest never saw: the apple[] strings as the kernel writes them, the first (pfz=) not yet emptied.
    const APPLE: [&str; 4] = ["pfz=0x7ffffff00000", "stack_guard=0x1234", "ptr_munge=0x5678", "th_port=0x103"];

    fn strings(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn at_all(offs: &[usize]) -> Vec<Slot> {
        offs.iter().map(|&o| Slot::At(o)).collect()
    }

    #[test]
    fn the_environment_is_the_strings_between_the_arguments_and_apple() {
        let env: [&[u8]; 3] = [b"XPC_FLAGS=0x1", b"XPC_SERVICE_NAME=com.apple.airportd", b"PATH=/usr/bin:/bin"];
        let (d, offs, a1) = kernel_area("/usr/libexec/airportd", &[b"/usr/libexec/airportd", b"-x"], &env, &APPLE);
        assert_eq!(parse(&d, 2, &at_all(&offs), None, Some(a1)), Ok(strings(&["XPC_FLAGS=0x1", "XPC_SERVICE_NAME=com.apple.airportd", "PATH=/usr/bin:/bin"])));
        // none at all
        let (d, _, a1) = kernel_area("/bin/x", &[b"x"], &[], &APPLE);
        assert_eq!(parse(&d, 1, &[], None, Some(a1)), Ok(Vec::new()));
    }

    /// libxpc's start-up sets XPC_FLAGS again (a string of its own in the slot): the kernel's string is the one given.
    #[test]
    fn a_variable_the_start_up_set_again_reads_as_the_kernel_delivered_it() {
        let env: [&[u8]; 3] = [b"A=1", b"XPC_FLAGS=0x1", b"B=2"];
        let (d, offs, a1) = kernel_area("/p", &[b"/p"], &env, &APPLE);
        let slots = vec![Slot::At(offs[0]), Slot::Moved(b"XPC_FLAGS".to_vec()), Slot::At(offs[2])];
        assert_eq!(parse(&d, 1, &slots, None, Some(a1)), Ok(strings(&["A=1", "XPC_FLAGS=0x1", "B=2"])));
        // first and last slots moved too
        let slots = vec![Slot::Moved(b"A".to_vec()), Slot::At(offs[1]), Slot::Moved(b"B".to_vec())];
        assert_eq!(parse(&d, 1, &slots, None, Some(a1)), Ok(strings(&["A=1", "XPC_FLAGS=0x1", "B=2"])));
    }

    /// The apple[] strings follow the environment with nothing between but padding; the first is not emptied until
    /// libSystem reads it, and one variable can end exactly where the padding would start. None of them is an entry
    /// (reading up to the first empty string would take pfz= and more).
    #[test]
    fn apple_strings_never_join_the_environment() {
        // "A=123" ends at an 8-byte boundary from the key: no padding at all before pfz=
        let (_, offs, a1) = kernel_area("/bin/p", &[b"p"], &[b"A=123"], &APPLE);
        assert_eq!(a1, offs[0] + 6, "CONTROL: the first case has no padding before apple[1]");
        for env in [vec![&b"A=123"[..]], vec![&b"A=1"[..]], vec![&b"LONGER_NAME=value"[..], &b"Z=9"[..]]] {
            let (d, offs, a1) = kernel_area("/bin/p", &[b"p"], &env, &APPLE);
            let want: Vec<String> = env.iter().map(|s| String::from_utf8(s.to_vec()).unwrap()).collect();
            assert_eq!(parse(&d, 1, &at_all(&offs), None, Some(a1)), Ok(want), "env {env:?}");
        }
    }

    /// An empty first argument is one NUL right after the path's padding: counting the padding, not skipping NULs,
    /// keeps it an argument and not the first variable.
    #[test]
    fn an_empty_argument_is_not_taken_for_the_paths_padding() {
        let env: [&[u8]; 2] = [b"A=1", b"B=2"];
        // "executable_path=/bin/sh" and its NUL fill 24 bytes: no padding at all before the first argument
        let (d, _, _) = kernel_area("/bin/sh", &[b""], &env, &APPLE);
        assert_eq!((&d[..8], d[8]), (&b"/bin/sh\0"[..], 0), "CONTROL: an empty argument right after an unpadded path");
        for argv in [vec![&b""[..]], vec![&b""[..], &b""[..]], vec![&b"x"[..], &b""[..]]] {
            for path in ["/p", "/bin/sh", "/bin/seven", "/usr/bin/fifteen"] {
                let (d, offs, a1) = kernel_area(path, &argv, &env, &APPLE);
                assert_eq!(parse(&d, argv.len(), &at_all(&offs), None, Some(a1)), Ok(strings(&["A=1", "B=2"])), "path {path} argv {argv:?}");
            }
        }
    }

    /// The NULs before apple[1] are the kernel's padding, not empty variables; an empty variable a slot points at is
    /// kept, at the end or in the middle.
    #[test]
    fn the_padding_after_the_environment_is_not_an_entry() {
        let (d, offs, a1) = kernel_area("/p", &[b"p"], &[b"A=1"], &APPLE);
        assert_eq!(parse(&d, 1, &at_all(&offs), None, Some(a1)), Ok(strings(&["A=1"])));
        let env: [&[u8]; 4] = [b"A=1", b"", b"B=2", b""];
        let (d, offs, a1) = kernel_area("/p", &[b"p"], &env, &APPLE);
        assert_eq!(parse(&d, 1, &at_all(&offs), None, Some(a1)), Ok(strings(&["A=1", "", "B=2", ""])));
        // the middle one is a string between two others, so it is kept even without a slot
        assert_eq!(parse(&d, 1, &at_all(&offs[..1]), None, Some(a1)), Ok(strings(&["A=1", "", "B=2"])));
    }

    /// dyld removes DYLD_* from a restricted process's array, and an unsetenv removes a slot: the kernel delivered them,
    /// so the guest gets them (its own dyld and start-up then do what they do natively).
    #[test]
    fn entries_the_start_up_removed_are_still_given() {
        let env: [&[u8]; 4] = [b"A=1", b"DYLD_INSERT_LIBRARIES=/x.dylib", b"B=2", b"DYLD_PRINT_STATISTICS=1"];
        let (d, offs, a1) = kernel_area("/p", &[b"p"], &env, &APPLE);
        let slots = vec![Slot::At(offs[0]), Slot::At(offs[2])];
        assert_eq!(parse(&d, 1, &slots, None, Some(a1)), Ok(strings(&["A=1", "DYLD_INSERT_LIBRARIES=/x.dylib", "B=2", "DYLD_PRINT_STATISTICS=1"])));
    }

    /// Anything not laid out as the kernel lays it out gives nothing (the caller keeps the translator's environment).
    #[test]
    fn an_area_not_as_the_kernel_lays_it_out_gives_none() {
        let env: [&[u8]; 3] = [b"A=1", b"XPC_FLAGS=0x1", b"B=2"];
        let (d, offs, a1) = kernel_area("/p", &[b"p"], &env, &APPLE);
        let ok = at_all(&offs);
        let unexpected = |r: Result<Vec<String>, NotRead>| matches!(r, Err(NotRead::Unexpected(_)));
        assert_eq!(parse(&d, 1, &ok, None, Some(a1)), Ok(strings(&["A=1", "XPC_FLAGS=0x1", "B=2"])), "CONTROL: the area as the kernel lays it out");
        assert!(unexpected(parse(&d, 1, &ok, None, None)), "no apple[1]");
        assert!(unexpected(parse(&d, 1, &ok, None, Some(a1 + 8))), "apple[1] inside the first apple string, at an 8-byte boundary");
        assert!(unexpected(parse(&d, 1, &ok, None, Some(a1 - 8))), "apple[1] inside the environment");
        assert!(unexpected(parse(&d, 1, &ok, None, Some(a1 + 1))), "apple[1] off the 8-byte boundary");
        // a walk that stopped at a NULL a failed setenv left in envp's first slot takes the next two environment strings for
        // apple[0] and apple[1]; the area then reads as an environment of the strings before them, unless apple[0] is checked
        let env3: [&[u8]; 3] = [b"XPC_FLAGS=0x1", b"A=1", b"B=12345"];
        let (d3, offs3, _) = kernel_area("/p", &[b"m", b"/gp"], &env3, &APPLE);
        assert_eq!(parse(&d3, 2, &[], None, Some(offs3[2])), Ok(strings(&["XPC_FLAGS=0x1", "A=1"])), "CONTROL: without apple[0], the short walk passes every other check");
        assert!(unexpected(parse(&d3, 2, &[], Some(offs3[1]), Some(offs3[2]))), "apple[0] inside the area: the walk stopped early");
        assert!(unexpected(parse(&d[..a1], 1, &ok, None, Some(a1))), "the area ends where apple[1] begins");
        assert!(unexpected(parse(&d[..d.len() - 1], 1, &ok, None, Some(a1))), "not a multiple of 8");
        assert!(unexpected(parse(&d, 2, &ok, None, Some(a1))), "one argument too many");
        // eight NULs more before the apple strings than the kernel's padding: the environment does not end there
        let mut wide = d.clone();
        wide.splice(a1..a1, [0u8; 8]);
        assert!(unexpected(parse(&wide, 1, &ok, None, Some(a1 + 8))), "more NULs before apple[1] than the kernel pads");
        let mut mid = ok.clone();
        mid[1] = Slot::At(offs[1] + 2);
        assert!(unexpected(parse(&d, 1, &mid, None, Some(a1))), "a slot pointing into the middle of a string");
        let swapped = vec![Slot::At(offs[2]), Slot::At(offs[0])];
        assert!(unexpected(parse(&d, 1, &swapped, None, Some(a1))), "slots out of the area's order");
        let twice = vec![Slot::At(offs[0]), Slot::At(offs[0])];
        assert!(unexpected(parse(&d, 1, &twice, None, Some(a1))), "one string in two slots");
        let renamed = vec![Slot::At(offs[0]), Slot::Moved(b"OTHER".to_vec()), Slot::At(offs[2])];
        assert!(unexpected(parse(&d, 1, &renamed, None, Some(a1))), "a moved slot named as no string between its neighbours");
        let misplaced = vec![Slot::At(offs[1]), Slot::Moved(b"A".to_vec())];
        assert!(unexpected(parse(&d, 1, &misplaced, None, Some(a1))), "a moved slot whose string is before its left neighbour");
        let mut run_on = d.clone();
        run_on[offs[2] + 3] = b'x'; // "B=2" loses its NUL and runs on into apple[1]'s string
        assert!(unexpected(parse(&run_on, 1, &ok, None, Some(a1))), "the last string running into apple[1]");
    }

    #[test]
    fn an_entry_that_is_not_utf8_gives_none() {
        let (d, offs, a1) = kernel_area("/p", &[b"p"], &[b"A=\xff"], &APPLE);
        assert!(matches!(parse(&d, 1, &at_all(&offs), None, Some(a1)), Err(NotRead::Refused(_))));
    }

    const NOT_TEXT: &str = "exec_env::tests::a_program_with_an_entry_that_is_not_utf8_still_starts";

    /// A program started with one environment entry that is not UTF-8 gets an environment all the same: that entry with the
    /// bytes that are not text replaced, every other as it was given.
    #[test]
    fn a_program_with_an_entry_that_is_not_utf8_still_starts() {
        if std::env::var_os("MCL_NOT_TEXT_CHILD").is_some() {
            let exec = exec_time();
            println!("MCL-REFUSED {}", matches!(exec, Err(NotRead::Refused(_))));
            for e in guest_environment(&exec).0 {
                println!("MCL-GUEST-ENTRY {e}");
            }
            use std::io::Write as _;
            let _ = std::io::stdout().flush();
            std::process::exit(0);
        }
        use std::os::unix::ffi::OsStrExt;
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", NOT_TEXT, "--test-threads=1", "--nocapture"]).env_clear();
        cmd.env("MCL_NOT_TEXT_CHILD", "1").env("PLAIN", "caf\u{e9}").env("LATIN", std::ffi::OsStr::from_bytes(b"caf\xe9"));
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "the program did not start: {}: {}", out.status, String::from_utf8_lossy(&out.stderr));
        assert_eq!(line_after(&out, "MCL-REFUSED ").as_deref(), Some("true"), "control: the kernel's list was refused for that entry");
        let got = lines_after(&out, "MCL-GUEST-ENTRY ");
        for want in ["PLAIN=caf\u{e9}", "LATIN=caf\u{fffd}", "MCL_NOT_TEXT_CHILD=1"] {
            assert!(got.iter().any(|e| e == want), "no {want:?} in {got:?}");
        }
    }

    fn live(v: &[(&str, &str)]) -> Vec<(String, String)> {
        v.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    /// The translator's own MACLATOR_* variables stay its own but for PASSED, whose value is the translator's (it may
    /// have set it), in the kernel's order where the kernel had it and after the rest where it did not.
    #[test]
    fn the_translators_own_variables_stay_its_own() {
        let exec = strings(&["A=1", "MACLATOR_TRACE=1", "MACLATOR_STATS=1", "XPC_FLAGS=0x1", "MACLATOR_CACHE=/c"]);
        let l = live(&[("A", "1"), ("MACLATOR_TRACE", "1"), ("MACLATOR_STATS", "2"), ("XPC_FLAGS", "0x0"), ("MACLATOR_CACHE", "/c"), ("MACLATOR_DUMP_ON_FAULT", "1")]);
        assert_eq!(with_passed(&exec, &l), strings(&["A=1", "MACLATOR_STATS=2", "XPC_FLAGS=0x1", "MACLATOR_DUMP_ON_FAULT=1"]));
        // a PASSED variable the translator removed is not given; one given twice by the kernel is given once
        let exec = strings(&["MACLATOR_STATS=1", "B=2", "MACLATOR_STATS=3"]);
        assert_eq!(with_passed(&exec, &live(&[("B", "2")])), strings(&["B=2"]));
        assert_eq!(with_passed(&exec, &live(&[("MACLATOR_STATS", "1"), ("B", "2")])), strings(&["MACLATOR_STATS=1", "B=2"]));
        // given twice and still twice in the translator's environment: passed twice, in order, as the old environment did
        assert_eq!(with_passed(&exec, &live(&[("MACLATOR_STATS", "1"), ("B", "2"), ("MACLATOR_STATS", "3")])), strings(&["MACLATOR_STATS=1", "B=2", "MACLATOR_STATS=3"]));
        // an entry with no '=' is no variable: it takes no value, and the one assignment stays where the kernel put it
        let bare = strings(&["MACLATOR_STATS", "A=1", "MACLATOR_STATS=2"]);
        assert_eq!(with_passed(&bare, &live(&[("A", "1"), ("MACLATOR_STATS", "2")])), strings(&["A=1", "MACLATOR_STATS=2"]));
    }

    #[test]
    fn the_trace_names_what_the_start_up_changed() {
        let exec = strings(&["A=1", "XPC_FLAGS=0x1", "MACLATOR_TRACE=1", "GONE=x"]);
        let l = live(&[("A", "1"), ("XPC_FLAGS", "0x0"), ("MACLATOR_TRACE", "2"), ("ADDED", "y")]);
        assert_eq!(changed(&exec, &l), "ADDED, GONE, XPC_FLAGS");
        assert_eq!(changed(&strings(&["A=1"]), &live(&[("A", "1")])), "none");
        // an entry with no '=' (the translator's environment never lists one): counted, never printed
        assert_eq!(changed(&strings(&["A=1", "BARE_ENTRY_TEXT"]), &live(&[("A", "1")])), "none (entries without a name: 1)");
        // an entry with an empty name: Rust's environment reads "=TOKEN==" as the key "=TOKEN"; neither side prints it
        assert_eq!(changed(&strings(&["A=1", "=TOKEN_TEXT=="]), &live(&[("A", "1"), ("=TOKEN_TEXT", "=")])), "none (entries without a name: 1)");
        // a long list: the names are the same as from a short one (each list is indexed once)
        let mut long: Vec<String> = (0..20000).map(|i| format!("P{i}=x")).collect();
        let mut long_live: Vec<(String, String)> = (0..20000).map(|i| (format!("P{i}"), "x".to_string())).collect();
        long.push("XPC_FLAGS=0x1".into());
        long_live.push(("XPC_FLAGS".into(), "0x0".into()));
        assert_eq!(changed(&long, &long_live), "XPC_FLAGS");
    }

    /// An area not as the kernel lays it out is said without the trace (once per process, by main); a refusal only
    /// under it.
    #[test]
    fn an_unexpected_area_is_said_without_the_trace() {
        assert!(said(&NotRead::Unexpected("x"), false).is_some_and(|l| l.contains("unreadable (x)")));
        assert!(said(&NotRead::Refused("y"), false).is_none());
        assert!(said(&NotRead::Refused("y"), true).is_some_and(|l| l.contains("unreadable (y)")));
    }

    /// A line of a child's stdout after `tag` (the harness prints "test <name> ... " before the child's own lines).
    fn line_after(out: &std::process::Output, tag: &str) -> Option<String> {
        String::from_utf8_lossy(&out.stdout).lines().find_map(|l| l.find(tag).map(|i| l[i + tag.len()..].to_string()))
    }

    fn lines_after(out: &std::process::Output, tag: &str) -> Vec<String> {
        String::from_utf8_lossy(&out.stdout).lines().filter_map(|l| l.find(tag).map(|i| l[i + tag.len()..].to_string())).collect()
    }

    const T1: &str = "exec_env::tests::a_process_reads_back_the_environment_it_was_started_with";

    /// T1, in a real process: a child of the test binary, started with XPC_FLAGS=0x1 and 5000 more variables, reads its
    /// exec-time environment as main does, and it is exactly what the child was started with, in the order of its own
    /// array; the child's environment as its start-up left it holds XPC_FLAGS=0x0 (the CONTROL that this host's x86_64
    /// libxpc rewrites the variable before main: without it this test shows nothing).
    #[test]
    fn a_process_reads_back_the_environment_it_was_started_with() {
        if std::env::var_os("MCL_EXEC_CHILD").is_some() {
            let exec = exec_time();
            match &exec {
                Ok(list) => {
                    println!("MCL-EXEC ok {}", list.len());
                    for e in list {
                        println!("MCL-EXEC-ENTRY {e}");
                    }
                }
                Err(e) => println!("MCL-EXEC err {e:?}"),
            }
            for (k, v) in std::env::vars() {
                println!("MCL-LIVE-ENTRY {k}={v}");
            }
            use std::io::Write as _;
            let _ = std::io::stdout().flush();
            std::process::exit(0);
        }
        let mut given: Vec<String> = vec!["XPC_FLAGS=0x1".into(), "MCL_EXEC_CHILD=1".into(), "MCLX_EQ=a=b=c".into(), "MCLX_EMPTY=".into()];
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", T1, "--test-threads=1", "--nocapture"]).env_clear();
        for i in 0..5000 {
            given.push(format!("MCL_PAD_{i}=x{i}"));
        }
        for g in &given {
            let (k, v) = g.split_once('=').unwrap();
            cmd.env(k, v);
        }
        let out = cmd.output().unwrap();
        let live = lines_after(&out, "MCL-LIVE-ENTRY ");
        assert!(live.iter().any(|e| e == "XPC_FLAGS=0x0"), "CONTROL: this host's start-up did not rewrite XPC_FLAGS=0x1 to 0x0 before main (live has {:?}); status {:?}", live.iter().find(|e| e.starts_with("XPC_FLAGS")), out.status);
        assert_eq!(line_after(&out, "MCL-EXEC "), Some(format!("ok {}", given.len())), "stderr {}", String::from_utf8_lossy(&out.stderr));
        let exec = lines_after(&out, "MCL-EXEC-ENTRY ");
        let (mut a, mut b) = (exec.clone(), given.clone());
        a.sort();
        b.sort();
        assert!(a == b, "the exec-time list is not what the child was started with ({} and {} entries)", a.len(), b.len());
        // in the order of the child's own array: the same list but for the one variable the start-up rewrote
        assert_eq!(exec.len(), live.len(), "the child's array");
        let differ: Vec<(&String, &String)> = exec.iter().zip(live.iter()).filter(|(x, y)| x != y).collect();
        assert_eq!(differ, vec![(&"XPC_FLAGS=0x1".to_string(), &"XPC_FLAGS=0x0".to_string())]);
    }

    const GONE: &str = "exec_env::tests::variables_a_start_up_removed_from_the_array_are_read_back";

    /// What a start-up can do to the stack's envp array before main, done in a child of the test binary before it reads
    /// its exec-time environment: libc's unsetenv while the environment is still that array ("unset": the array shifts
    /// down and leaves one more NULL before apple[]), and dyld's pruning of DYLD_* in a restricted process ("pruned":
    /// dyld4's ProcessConfig::Security::pruneEnvVars, done here by hand: the array compacted, apple[] slid down, NULLs
    /// after). Both read back every variable the child was started with; the CONTROL is that the child's environment as
    /// left lacks the removed one, and, for "unset", that the environment was the stack's array.
    #[test]
    fn variables_a_start_up_removed_from_the_array_are_read_back() {
        if let Ok(mode) = std::env::var("MCL_GONE_CHILD") {
            extern "C" {
                fn _NSGetArgc() -> *mut libc::c_int;
                fn _NSGetArgv() -> *mut *mut *mut libc::c_char;
                fn _NSGetEnviron() -> *mut *mut *mut libc::c_char;
            }
            unsafe {
                let envp = (*_NSGetArgv()).add(*_NSGetArgc() as usize + 1);
                println!("MCL-GONE-STACK {}", *_NSGetEnviron() == envp);
                if mode == "unset" {
                    libc::unsetenv(c"MCL_GONE".as_ptr());
                } else {
                    let (mut s, mut d, mut removed) = (envp, envp, 0usize);
                    while !(*s).is_null() {
                        if std::ffi::CStr::from_ptr(*s).to_bytes().starts_with(b"DYLD_") {
                            removed += 1;
                        } else {
                            *d = *s;
                            d = d.add(1);
                        }
                        s = s.add(1);
                    }
                    *d = std::ptr::null_mut();
                    d = d.add(1);
                    if removed > 0 {
                        loop {
                            *d = *d.add(removed);
                            let was = *d;
                            d = d.add(1);
                            if was.is_null() {
                                break;
                            }
                        }
                        for _ in 0..removed {
                            *d = std::ptr::null_mut();
                            d = d.add(1);
                        }
                    }
                }
            }
            match exec_time() {
                Ok(list) => println!("MCL-GONE-READ ok {}", list.join("\u{1f}")),
                Err(e) => println!("MCL-GONE-READ err {e:?}"),
            }
            println!("MCL-GONE-LIVE {}", std::env::vars().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join("\u{1f}"));
            use std::io::Write as _;
            let _ = std::io::stdout().flush();
            std::process::exit(0);
        }
        for (mode, gone) in [("unset", "MCL_GONE=x"), ("pruned", "DYLD_FALLBACK_FRAMEWORK_PATH=/nonexistent-mcl")] {
            let given = ["A=1", gone, "MCL_GONE_CHILD", "Z=26"];
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", GONE, "--test-threads=1", "--nocapture"]).env_clear();
            for g in given {
                let (k, v) = g.split_once('=').unwrap_or((g, mode));
                cmd.env(k, v);
            }
            let want: Vec<String> = {
                let mut w: Vec<String> = given.iter().map(|g| if g.contains('=') { g.to_string() } else { format!("{g}={mode}") }).collect();
                w.sort();
                w
            };
            let out = cmd.output().unwrap();
            let live: Vec<String> = line_after(&out, "MCL-GONE-LIVE ").unwrap_or_default().split('\u{1f}').map(str::to_string).collect();
            assert!(!live.iter().any(|e| e == gone) && live.len() == 3, "CONTROL ({mode}): the child's environment as left still has {gone}: {live:?}; status {:?}", out.status);
            if mode == "unset" {
                assert_eq!(line_after(&out, "MCL-GONE-STACK "), Some("true".into()), "CONTROL: the unsetenv did not work on the stack's array");
            }
            let got = line_after(&out, "MCL-GONE-READ ").unwrap_or_default();
            let list = got.strip_prefix("ok ").unwrap_or_else(|| panic!("{mode}: the exec-time environment was not read: {got}"));
            let mut list: Vec<String> = list.split('\u{1f}').map(str::to_string).collect();
            list.sort();
            assert_eq!(list, want, "{mode}: the exec-time environment is not what the child was started with");
        }
    }

    const STALE: &str = "exec_env::tests::a_slot_left_behind_with_a_freed_string_gives_none";

    /// A start-up that sets a variable it was started with (its slot in the stack's array then holds a string of its own),
    /// then a new one (the environment moves to the heap, the stack's array stays as it was), then the first again with a
    /// longer value (libc reallocates the string through the new array, and frees the one the stack's slot still holds):
    /// the slot's string is no longer the process's, so it is not read, and the old environment is used. CONTROL: the
    /// environment did move and the stack's slot is not among its strings.
    #[test]
    fn a_slot_left_behind_with_a_freed_string_gives_none() {
        if std::env::var_os("MCL_STALE_CHILD").is_some() {
            extern "C" {
                fn _NSGetArgc() -> *mut libc::c_int;
                fn _NSGetArgv() -> *mut *mut *mut libc::c_char;
                fn _NSGetEnviron() -> *mut *mut *mut libc::c_char;
            }
            let long = std::ffi::CString::new("y".repeat(4096)).unwrap();
            unsafe {
                let envp = (*_NSGetArgv()).add(*_NSGetArgc() as usize + 1);
                libc::setenv(c"A".as_ptr(), c"2".as_ptr(), 1);
                libc::setenv(c"MCL_NEW".as_ptr(), c"1".as_ptr(), 1);
                libc::setenv(c"A".as_ptr(), long.as_ptr(), 1);
                let moved = *_NSGetEnviron() != envp;
                // A sorts before MCL_STALE_CHILD, so it is the first slot (its string is not read: it may be freed)
                let slot_a = *envp as usize;
                println!("MCL-STALE-CONTROL moved {moved} slot-live {}", live_strings().contains(&slot_a));
            }
            match exec_time() {
                Ok(list) => println!("MCL-STALE-READ ok {}", list.len()),
                Err(e) => println!("MCL-STALE-READ err {e:?}"),
            }
            use std::io::Write as _;
            let _ = std::io::stdout().flush();
            std::process::exit(0);
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", STALE, "--test-threads=1", "--nocapture"])
            .env_clear()
            .env("A", "1")
            .env("MCL_STALE_CHILD", "1")
            .output()
            .unwrap();
        assert_eq!(line_after(&out, "MCL-STALE-CONTROL "), Some("moved true slot-live false".into()), "CONTROL: the stack's slot was not left behind; status {:?}", out.status);
        assert_eq!(line_after(&out, "MCL-STALE-READ "), Some(r#"err Unexpected("an environment slot holds a string the process no longer has")"#.into()));
    }

    const SHORT: &str = "exec_env::tests::a_walk_stopped_by_a_null_in_envp_gives_none";

    /// What a setenv whose allocation failed leaves (libc stores the result in the slot before checking it): a NULL in envp's
    /// first slot, with the kernel's strings after it. exec_time must refuse, not read the two strings after the NULL as
    /// apple[0] and apple[1] and the area before them as a shorter environment. CONTROL: the environment was the stack's
    /// array, so the NULL is where the walk looks.
    #[test]
    fn a_walk_stopped_by_a_null_in_envp_gives_none() {
        if std::env::var_os("MCL_SHORT_CHILD").is_some() {
            extern "C" {
                fn _NSGetArgc() -> *mut libc::c_int;
                fn _NSGetArgv() -> *mut *mut *mut libc::c_char;
                fn _NSGetEnviron() -> *mut *mut *mut libc::c_char;
            }
            unsafe {
                let envp = (*_NSGetArgv()).add(*_NSGetArgc() as usize + 1);
                println!("MCL-SHORT-STACK {}", *_NSGetEnviron() == envp);
                *envp = std::ptr::null_mut();
            }
            match exec_time() {
                Ok(list) => println!("MCL-SHORT-READ ok {}", list.join("\u{1f}")),
                Err(e) => println!("MCL-SHORT-READ err {e:?}"),
            }
            use std::io::Write as _;
            let _ = std::io::stdout().flush();
            std::process::exit(0);
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", SHORT, "--test-threads=1", "--nocapture"])
            .env_clear()
            .env("A", "1")
            .env("B", "22")
            .env("C", "333")
            .env("MCL_SHORT_CHILD", "1")
            .output()
            .unwrap();
        assert_eq!(line_after(&out, "MCL-SHORT-STACK "), Some("true".into()), "CONTROL: the environment was not the stack's array; status {:?}", out.status);
        assert_eq!(line_after(&out, "MCL-SHORT-READ "), Some(r#"err Unexpected("apple[0] points into the area's strings: the walk did not find apple[]")"#.into()));
    }

    const LIMIT: &str = "exec_env::tests::an_area_larger_than_one_read_returns_gives_none";

    /// An environment near the exec limit makes an area larger than KERN_PROCARGS2 gives back whole (it gives only the
    /// area's end, kern.argmax bytes): that is a refusal, never a parse of the end; 4 KiB less is read whole.
    #[test]
    fn an_area_larger_than_one_read_returns_gives_none() {
        if let Ok(len) = std::env::var("MCL_LIMIT_CHILD") {
            let exec = exec_time();
            match &exec {
                Ok(list) => println!("MCL-LIMIT ok {} {}", list.len(), list.iter().find_map(|e| e.strip_prefix("MCL_BIG=")).map_or(0, |v| v.len())),
                Err(e) => println!("MCL-LIMIT err {e:?}"),
            }
            println!("MCL-LIMIT-ASKED {len}");
            use std::io::Write as _;
            let _ = std::io::stdout().flush();
            std::process::exit(0);
        }
        let argmax = sysctl_named::<libc::c_int>(c"kern.argmax").expect("kern.argmax") as usize;
        let run = |n: usize| {
            std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", LIMIT, "--test-threads=1", "--nocapture"])
                .env_clear()
                .env("MCL_LIMIT_CHILD", n.to_string())
                .env("MCL_BIG", "y".repeat(n))
                .output()
        };
        // the largest that still execs: from just past the limit down, one variable's worth at a time
        let mut n = argmax;
        let first = loop {
            match run(n) {
                Ok(o) => break o,
                Err(e) if e.raw_os_error() == Some(libc::E2BIG) && n > argmax - 4096 => n -= 8,
                Err(e) => panic!("CONTROL: no environment near kern.argmax {argmax} execs: {e} at {n}"),
            }
        };
        assert_eq!(line_after(&first, "MCL-LIMIT-ASKED "), Some(n.to_string()), "CONTROL: the child did not run: {:?}", first.status);
        assert_eq!(line_after(&first, "MCL-LIMIT "), Some(r#"err Refused("the area is larger than the kernel gives back whole (kern.argmax)")"#.to_string()), "{n} bytes");
        let smaller = run(n - 4096).unwrap();
        assert_eq!(line_after(&smaller, "MCL-LIMIT "), Some(format!("ok 2 {}", n - 4096)), "4 KiB less is read whole");
    }

    /// The guest program of the end-to-end test: whether its libxpc counts it as managed (vproc_swap_integer key 5, the
    /// byte libxpc's start-up sets from XPC_FLAGS bit 0, as airportd asks), XPC_FLAGS as its own start-up left it, the
    /// XPC_FLAGS string it received (every one among the strings its argv[] and apple[] lie between, where the exec
    /// places the environment, natively or under the translator), and its environment, one entry a line.
    const PROBE: &str = r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern char **environ;
extern void *vproc_swap_integer(void *vp, int key, int64_t *inval, int64_t *outval);
static void span(const char *s, uintptr_t *lo, uintptr_t *hi) {
    if ((uintptr_t)s < *lo) *lo = (uintptr_t)s;
    if ((uintptr_t)s + strlen(s) + 1 > *hi) *hi = (uintptr_t)s + strlen(s) + 1;
}
int main(int argc, char **argv, char **envp, char **apple) {
    (void)envp;
    int64_t out = (int64_t)0xAAAAAAAAAAAAAAAAULL;
    void *rc = vproc_swap_integer(NULL, 5, NULL, &out);
    const char *xf = getenv("XPC_FLAGS");
    uintptr_t lo = UINTPTR_MAX, hi = 0;
    for (int i = 0; i < argc; i++) span(argv[i], &lo, &hi);
    for (char **a = apple; *a; a++) span(*a, &lo, &hi);
    printf("XPROBE out=0x%llx rc=%s getenv=%s received=", (unsigned long long)out, rc ? "error" : "0", xf ? xf : "(unset)");
    int n = 0;
    for (const char *p = (const char *)lo; p < (const char *)hi; p += strlen(p) + 1)
        if (!strncmp(p, "XPC_FLAGS=", 10)) printf("%s%s", n++ ? "," : "", p + 10);
    printf("%s\n", n ? "" : "(none)");
    for (char **e = environ; *e; e++) printf("XENV %s\n", *e);
    return 0;
}
"#;

    const E2E: &str = "exec_env::tests::a_guest_gets_the_xpc_flags_supplied_at_exec";

    /// Whether this Mac's kernel runs an arm64 program itself (Apple silicon; also for a test under Rosetta 2).
    fn host_runs_arm64() -> bool {
        sysctl_named::<i32>(c"hw.optional.arm64") == Some(1)
    }

    /// In a child of the test binary (MCL_XPC_PROBE set), started with XPC_FLAGS in its environment: the guest's
    /// environment as main builds it (exec_time first, then guest_environment), or, for MCL_XPC_MODE=live, the
    /// translator's as before (the fallback path: the must-fail control); the guest runs to its end, which ends this
    /// process. guest_environment's line is said under the trace, which is then turned off again.
    fn run_guest_in_child(probe: &str, mode: &str) -> ! {
        let exec = exec_time();
        let exec = if mode == "live" { Err(NotRead::Refused("the control: the translator's environment, as before")) } else { exec };
        crate::syscalls::TRACE.store(true, std::sync::atomic::Ordering::Relaxed);
        let (envp, line) = guest_environment(&exec);
        crate::syscalls::TRACE.store(false, std::sync::atomic::Ordering::Relaxed);
        if let Some(l) = line {
            eprintln!("{l}");
        }
        crate::memlimit::init();
        crate::aot::set_enabled(false);
        let _cp = crate::commpage::CommPage::install();
        let argv = vec![probe.to_string()];
        let (_loaded, mut cpu) = crate::loader::load_program(probe, "/usr/lib/dyld", &argv, &envp, &[], false).expect("load the probe");
        crate::workq::prepare();
        crate::memlimit::guest_starts();
        crate::appsandbox::guest_starts();
        crate::engine::run_thread(&mut cpu);
        std::process::exit(3);
    }

    /// End to end, as far as a host without launchd jobs of our own allows (none is loaded: the variable is set by the
    /// test, as launchd sets it for a job): an arm64 program started with XPC_FLAGS=0x1 reads "managed" natively, and as
    /// the translator's guest it must read the same, receive the same XPC_FLAGS string and end with the same
    /// environment, less the test's own MCL_XPC_* variables. The MUST-FAIL CONTROL is the translator's environment as
    /// before (mode live): its guest received 0x0, which this host's own x86_64 libxpc left, and reads "not managed".
    /// Without XPC_FLAGS both read "not managed".
    #[test]
    fn a_guest_gets_the_xpc_flags_supplied_at_exec() {
        if let (Ok(probe), Ok(mode)) = (std::env::var("MCL_XPC_PROBE"), std::env::var("MCL_XPC_MODE")) {
            run_guest_in_child(&probe, &mode);
        }
        if !host_runs_arm64() {
            eprintln!("NO READING: this Mac's kernel does not run arm64 programs, so the native reference cannot run here");
            return;
        }
        /// The test's directory, removed when the test ends however it ends: the guests' store in it holds the slid
        /// shared cache, hundreds of MB.
        struct Dir(std::path::PathBuf);
        impl Drop for Dir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = Dir(std::env::temp_dir().join(format!("mcl-xpcflags-{}", std::process::id())));
        let d = &dir.0;
        let _ = std::fs::remove_dir_all(d);
        std::fs::create_dir_all(d.join("cache")).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(d.join("cache"), std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::write(d.join("probe.c"), PROBE).unwrap();
        let probe = d.join("xpcflags-probe");
        // through arch: a child of a process under Rosetta 2 takes a universal program's x86_64 slice
        let st = std::process::Command::new("/usr/bin/arch")
            .args(["-arm64", "/usr/bin/clang", "-arch", "arm64", "-O1", "-o"])
            .arg(&probe)
            .arg(d.join("probe.c"))
            .status()
            .expect("run clang");
        assert!(st.success(), "clang: {st}");
        let probe = probe.to_str().unwrap().to_string();
        let base = |xf: Option<&str>| {
            let mut v: Vec<(String, String)> = vec![("PATH".into(), "/usr/bin:/bin".into()), ("MCLX_KEEP".into(), "kept=as=is".into()), ("__XPC_MCLX_SVC".into(), "1".into())];
            if let Some(x) = xf {
                v.push(("XPC_FLAGS".into(), x.into()));
            }
            v
        };
        let native = |xf: Option<&str>| std::process::Command::new(&probe).env_clear().envs(base(xf)).output().unwrap();
        let guest = |xf: Option<&str>, mode: &str| {
            std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", E2E, "--test-threads=1", "--nocapture"])
                .env_clear()
                .envs(base(xf))
                .env("MCL_XPC_PROBE", &probe)
                .env("MCL_XPC_MODE", mode)
                .env("MACLATOR_CACHE", d.join("cache"))
                .output()
                .unwrap()
        };
        // the environment the program ends with, but the test's own harness variables (MCL_XPC_*), which only the
        // translator's runs carry
        let env_of = |o: &std::process::Output| lines_after(o, "XENV ").into_iter().filter(|e| !e.starts_with("MCL_XPC_")).collect::<Vec<_>>();
        let say = |o: &std::process::Output| format!("status {:?}; stderr {}", o.status, String::from_utf8_lossy(&o.stderr).lines().filter(|l| !l.starts_with('[') || l.starts_with("[env]")).take(8).collect::<Vec<_>>().join(" | "));
        let env_line = |o: &std::process::Output| String::from_utf8_lossy(&o.stderr).lines().filter(|l| l.starts_with("[env]")).map(str::to_string).collect::<Vec<_>>();

        let n1 = native(Some("0x1"));
        assert_eq!(n1.status.code(), Some(0), "CONTROL: the native reference did not run to its end: {}", say(&n1));
        assert_eq!(line_after(&n1, "XPROBE "), Some("out=0x1 rc=0 getenv=0x0 received=0x1".to_string()), "CONTROL: the native reference: {}", say(&n1));

        let g1 = guest(Some("0x1"), "exec");
        assert_eq!(g1.status.code(), Some(0), "the guest did not run to its end: {}", say(&g1));
        assert_eq!(line_after(&g1, "XPROBE "), line_after(&n1, "XPROBE "), "the guest given XPC_FLAGS=0x1 does not read as the native program: {}", say(&g1));
        assert_eq!(env_of(&g1), env_of(&n1), "the guest's environment at main is not the native program's");
        assert!(env_of(&n1).iter().any(|e| e == "MCLX_KEEP=kept=as=is"), "CONTROL: the environment lines were read: {:?}", env_of(&n1));
        assert_eq!(env_line(&g1), vec![format!("[env] guest environment from the exec: {} entries; the translator's own start-up changed: XPC_FLAGS", base(Some("0x1")).len() + 2)], "the trace line");

        let c1 = guest(Some("0x1"), "live");
        assert_eq!(c1.status.code(), Some(0), "MUST-FAIL CONTROL: the guest did not run to its end: {}", say(&c1));
        assert_eq!(line_after(&c1, "XPROBE "), Some("out=0x0 rc=0 getenv=0x0 received=0x0".to_string()), "MUST-FAIL CONTROL: the translator's environment as before: {}", say(&c1));
        assert_ne!(line_after(&c1, "XPROBE "), line_after(&n1, "XPROBE "), "MUST-FAIL CONTROL: the old environment reads as native, so this test cannot see the defect");
        assert_eq!(env_line(&c1), vec!["[env] exec-time environment unreadable (the control: the translator's environment, as before); using the translator's".to_string()], "the fallback's line");

        let n0 = native(None);
        let g0 = guest(None, "exec");
        assert_eq!(n0.status.code(), Some(0), "CONTROL: the native reference without XPC_FLAGS did not run to its end: {}", say(&n0));
        assert_eq!(g0.status.code(), Some(0), "the guest without XPC_FLAGS did not run to its end: {}", say(&g0));
        assert_eq!(line_after(&n0, "XPROBE "), Some("out=0x0 rc=0 getenv=(unset) received=(none)".to_string()), "CONTROL: the native reference without XPC_FLAGS: {}", say(&n0));
        assert_eq!(line_after(&g0, "XPROBE "), line_after(&n0, "XPROBE "), "without XPC_FLAGS: {}", say(&g0));
        assert_eq!(env_of(&g0), env_of(&n0), "without XPC_FLAGS, the environment at main");
        assert_eq!(env_line(&g0), vec![format!("[env] guest environment from the exec: {} entries; the translator's own start-up changed: none", base(None).len() + 2)], "the trace line without XPC_FLAGS");
    }
}
