//! Shared, bounded Mach-O slice discovery for loading and child-process routing.
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};

pub const CPU_TYPE_X86_64: u32 = 0x0100_0007;
pub const CPU_TYPE_ARM64: u32 = 0x0100_000c;
const MH_MAGIC_64: u32 = 0xfeed_facf;

#[derive(Clone, Copy, Debug)]
pub struct Slice {
    pub cpu: u32,
    pub subtype: u32,
    pub offset: u64,
    pub size: u64,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub fn read_slices(file: &mut File) -> io::Result<Vec<Slice>> {
    let len = file.metadata()?.len();
    parse(file, len)
}

fn parse<R: Read + Seek>(file: &mut R, len: u64) -> io::Result<Vec<Slice>> {
    file.seek(SeekFrom::Start(0))?;
    let mut head = [0u8; 8];
    file.read_exact(&mut head)?;
    let magic = u32::from_be_bytes(head[..4].try_into().unwrap());
    let (wide, be) = match magic {
        0xcafe_babe => (false, true),
        0xbeba_feca => (false, false),
        0xcafe_babf => (true, true),
        0xbfba_feca => (true, false),
        _ => {
            if u32::from_le_bytes(head[..4].try_into().unwrap()) != MH_MAGIC_64 || len < 32 {
                return Err(invalid("not a supported 64-bit Mach-O"));
            }
            let mut rest = [0u8; 24];
            file.read_exact(&mut rest)?;
            return Ok(vec![Slice {
                cpu: u32::from_le_bytes(head[4..8].try_into().unwrap()),
                subtype: u32::from_le_bytes(rest[..4].try_into().unwrap()),
                offset: 0, size: len,
            }]);
        }
    };
    let u32at = |b: &[u8], p: usize| {
        let a = b[p..p + 4].try_into().unwrap();
        if be { u32::from_be_bytes(a) } else { u32::from_le_bytes(a) }
    };
    let u64at = |b: &[u8], p: usize| {
        let a = b[p..p + 8].try_into().unwrap();
        if be { u64::from_be_bytes(a) } else { u64::from_le_bytes(a) }
    };
    let count = u32at(&head, 4) as usize;
    let stride = if wide { 32 } else { 20 };
    // This limit bounds allocation and work on corrupt files. Real fat files
    // have only a handful of architectures; the full legal table is scanned.
    if count == 0 || count > 65536 { return Err(invalid("invalid fat architecture count")); }
    let end = 8 + count as u64 * stride as u64;
    if end > len { return Err(invalid("truncated fat architecture table")); }
    let mut table = vec![0u8; count * stride];
    file.read_exact(&mut table)?;
    let mut slices = Vec::with_capacity(count);
    for entry in table.chunks_exact(stride) {
        let (offset, size, alignment) = if wide {
            (u64at(entry, 8), u64at(entry, 16), u32at(entry, 24))
        } else {
            (u32at(entry, 8) as u64, u32at(entry, 12) as u64, u32at(entry, 16))
        };
        if size < 4 || offset < end || alignment >= 64
            || offset & ((1u64 << alignment) - 1) != 0
            || offset.checked_add(size).filter(|&v| v <= len).is_none() {
            return Err(invalid("fat slice outside file or improperly aligned"));
        }
        slices.push(Slice { cpu: u32at(entry, 0), subtype: u32at(entry, 4), offset, size });
    }
    let mut ranges: Vec<_> = slices.iter().map(|s| (s.offset, s.offset + s.size)).collect();
    ranges.sort_unstable();
    if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
        return Err(invalid("overlapping fat slices"));
    }
    Ok(slices)
}

/// Open the file `path` names to read it as a program: only a regular file, as the kernel's exec takes only one. Anything
/// else (a FIFO, a directory, a socket, a device) is not opened, and is an error (EACCES, the kernel's answer to an exec of
/// it): an open of a FIFO waits for a writer, and a read of a terminal for its input, where the kernel answers the exec at
/// once; an open can also release a FIFO's waiting writer. The file is opened without waiting (it may have been replaced
/// since it was looked at) and kept only if it is still a regular file; it then reads as one File::open gives. The look
/// only refuses: a sandbox may allow reading a file and not a stat of its path, which the kernel's exec does not ask for,
/// and the open and its own check (of the open file, which a sandbox is not asked about) then decide.
pub fn open_program(path: &str) -> io::Result<File> {
    if std::fs::metadata(path).is_ok_and(|m| !m.is_file()) {
        return Err(not_regular());
    }
    open_if_regular(path)
}

fn not_regular() -> io::Error {
    io::Error::from_raw_os_error(libc::EACCES)
}

/// open_program's open, after its look: without waiting, and without taking a terminal as the controlling one (a file
/// replaced by a terminal since the look reaches this open, and an open of a terminal by a session leader that has none
/// would make it the process's); kept only if it is a regular file, then in blocking mode in a process that is not
/// sandboxed. A sandbox may refuse reading and changing a file's flags, and the kernel logs each refusal (sandboxd's own
/// profile, applied at its exec, refuses both, and the program it runs never asks): a sandboxed process keeps the file in
/// non-blocking mode, which reads a regular file as blocking mode does. A refusal is never an error.
fn open_if_regular(path: &str) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;
    let f = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY).open(path)?;
    if !f.metadata()?.is_file() {
        return Err(not_regular());
    }
    if !crate::sandboxcheck::sandboxed() {
        let flags = file_flags(&f);
        if flags >= 0 && flags & libc::O_NONBLOCK != 0 {
            let _ = unsafe { libc::fcntl(f.as_raw_fd(), libc::F_SETFL, flags & !libc::O_NONBLOCK) };
        }
    }
    Ok(f)
}

/// F_GETFL of `f`. Counted in tests: a sandboxed process must not ask (its sandbox may refuse, and the kernel logs it).
fn file_flags(f: &File) -> libc::c_int {
    use std::os::unix::io::AsRawFd;
    #[cfg(test)]
    tests::FLAG_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    unsafe { libc::fcntl(f.as_raw_fd(), libc::F_GETFL) }
}

pub fn arm64_only(path: &str) -> bool {
    let Ok(mut f) = open_program(path) else { return false };
    let Ok(s) = read_slices(&mut f) else { return false };
    s.iter().any(|a| a.cpu == CPU_TYPE_ARM64)
        && !s.iter().any(|a| a.cpu == CPU_TYPE_X86_64)
}

/// The path of the terminal at the other end of the pseudo-terminal `master` (ptsname_r: tests run on many threads).
#[cfg(test)]
pub(crate) fn pty_name(master: i32) -> String {
    extern "C" {
        fn ptsname_r(fd: libc::c_int, buf: *mut libc::c_char, buflen: libc::size_t) -> libc::c_int;
    }
    let mut buf = [0 as libc::c_char; 128];
    assert_eq!(unsafe { ptsname_r(master, buf.as_mut_ptr(), buf.len()) }, 0, "ptsname_r");
    unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// How many times open_if_regular read a file's flags (file_flags), in this process.
    pub(super) static FLAG_READS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn fat(wide: bool, be: bool, cpus: &[u32]) -> Vec<u8> {
        let stride = if wide { 32 } else { 20 };
        let mut b = vec![0; 8 + stride * cpus.len() + 32 * cpus.len()];
        let put32 = |b: &mut [u8], p, v: u32| b[p..p+4].copy_from_slice(
            &if be { v.to_be_bytes() } else { v.to_le_bytes() });
        put32(&mut b, 0, if wide { 0xcafe_babf } else { 0xcafe_babe });
        put32(&mut b, 4, cpus.len() as u32);
        for (i, &cpu) in cpus.iter().enumerate() {
            let p = 8 + i * stride;
            let offset = 8 + stride * cpus.len() + 32 * i;
            put32(&mut b, p, cpu);
            if wide {
                for (pos, v) in [(p+8, offset as u64), (p+16, 32u64)] {
                    b[pos..pos+8].copy_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
                }
            } else {
                put32(&mut b, p+8, offset as u32);
                put32(&mut b, p+12, 32);
            }
        }
        b
    }

    #[test]
    fn full_tables_both_widths_and_byte_orders() {
        let mut cpus = vec![CPU_TYPE_ARM64; 260];
        cpus.push(CPU_TYPE_X86_64);
        for wide in [false, true] { for be in [false, true] {
            let b = fat(wide, be, &cpus);
            let s = parse(&mut Cursor::new(&b), b.len() as u64).unwrap();
            assert_eq!(s.len(), cpus.len());
            assert_eq!(s.last().unwrap().cpu, CPU_TYPE_X86_64);
        }}
    }

    #[test]
    fn corrupt_tables_return_errors() {
        for wide in [false, true] { for be in [false, true] {
            let mut b = fat(wide, be, &[CPU_TYPE_ARM64]);
            let len = b.len() as u64;
            assert!(parse(&mut Cursor::new(&b), len-1).is_err());
            b[4..8].fill(0xff);
            assert!(parse(&mut Cursor::new(&b), len).is_err());
            for n in 0..8 { assert!(parse(&mut Cursor::new(&b[..n]), n as u64).is_err()); }
        }}
        let mut b = fat(true, true, &[CPU_TYPE_ARM64]);
        b[16..24].copy_from_slice(&u64::MAX.to_be_bytes());
        let len = b.len() as u64;
        assert!(parse(&mut Cursor::new(&b), len).is_err());
        let mut b = fat(false, true, &[CPU_TYPE_ARM64, CPU_TYPE_X86_64]);
        let first = b[16..20].to_vec();
        b[36..40].copy_from_slice(&first);
        let len = b.len() as u64;
        assert!(parse(&mut Cursor::new(&b), len).is_err());
    }

    /// open_program opens a regular file, which then reads as File::open's does (not in non-blocking mode), and refuses
    /// anything else with EACCES without opening it: a directory, a FIFO (with a writer waiting in its open, which is not
    /// let go: an open for reading would let it go), /dev/null. A missing path is stat's own error (ENOENT). Each
    /// answer within 10 s; a probe that has not answered by then is left on its thread, so the test fails, not hangs.
    #[test]
    fn a_program_is_opened_only_when_it_is_a_regular_file() {
        use std::io::Read;
        use std::os::unix::io::AsRawFd;
        use std::time::Duration;
        // On every way out, a failed assertion's included: a reader of the test's own lets a writer still waiting in its
        // open of the FIFO go, and the test's directory is removed.
        struct Cleanup(std::path::PathBuf, std::ffi::CString);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let r = unsafe { libc::open(self.1.as_ptr(), libc::O_RDONLY | libc::O_NONBLOCK) };
                if r >= 0 {
                    std::thread::sleep(Duration::from_millis(200));
                    unsafe { libc::close(r) };
                }
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let d = std::env::temp_dir().join(format!("mcl-slices-open-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("dir")).unwrap();
        let (file, fifo) = (d.join("file"), d.join("fifo"));
        std::fs::write(&file, b"\xcf\xfa\xed\xfe").unwrap();
        let fc = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(fc.as_ptr(), 0o755) }, 0, "mkfifo");
        let _cleanup = Cleanup(d.clone(), fc.clone());
        let f = open_program(file.to_str().unwrap()).expect("a regular file opens");
        let flags = unsafe { libc::fcntl(f.as_raw_fd(), libc::F_GETFL) };
        assert!(flags >= 0 && flags & libc::O_NONBLOCK == 0, "it reads as File::open's does, not in non-blocking mode: {flags:#x}");
        let mut head = [0u8; 4];
        assert!((&f).read_exact(&mut head).is_ok() && head == [0xcf, 0xfa, 0xed, 0xfe], "and reads its bytes");
        // A writer waiting in its open of the FIFO: an open of it for reading would let it go.
        let (wtx, wrx) = std::sync::mpsc::channel();
        let wc = fc.clone();
        std::thread::spawn(move || {
            let w = unsafe { libc::open(wc.as_ptr(), libc::O_WRONLY) };
            let _ = wtx.send(w);
        });
        std::thread::sleep(Duration::from_millis(300));
        assert!(wrx.try_recv().is_err(), "control: the writer waits in its open for a reader");
        let mut rows = Vec::new();
        for p in [d.join("dir"), fifo.clone(), std::path::PathBuf::from("/dev/null"), d.join("missing")] {
            let (tx, rx) = std::sync::mpsc::channel();
            let q = p.to_str().unwrap().to_string();
            std::thread::spawn(move || {
                let _ = tx.send(open_program(&q).map(|_| ()).map_err(|e| e.raw_os_error()));
            });
            rows.push((p, rx.recv_timeout(Duration::from_secs(10)).ok()));
        }
        let writer_waits = wrx.recv_timeout(Duration::from_millis(300)).is_err();
        // Let the writer go (a reader of the test's own), and close what it opened.
        let r = unsafe { libc::open(fc.as_ptr(), libc::O_RDONLY | libc::O_NONBLOCK) };
        if let Ok(w) = wrx.recv_timeout(Duration::from_secs(10)) {
            if w >= 0 {
                unsafe { libc::close(w) };
            }
        }
        if r >= 0 {
            unsafe { libc::close(r) };
        }
        let want = [Some(Err(Some(libc::EACCES))), Some(Err(Some(libc::EACCES))), Some(Err(Some(libc::EACCES))), Some(Err(Some(libc::ENOENT)))];
        let got: Vec<_> = rows.iter().map(|(_, g)| *g).collect();
        assert_eq!(got, want, "directory, FIFO, /dev/null, missing (None: no answer within 10 s): {rows:?}");
        assert!(writer_waits, "the FIFO's writer still waits: the probe did not open it");
    }

    /// Under a sandbox that refuses reading and changing a file's flags (F_GETFL and F_SETFL, as sandboxd's, applied at its
    /// exec, does), only changing them, or neither, a program is still opened: the open keeps the regular file, which reads
    /// all its bytes, in non-blocking mode (a sandboxed process does not ask to change the flags, so the kernel logs no
    /// refusal); the probe's open of an arm64 program and the loader's of dyld answer as they do unsandboxed. Each in a
    /// child of its own, as a sandbox cannot be taken away. The controls: in each child the profile is in force (a raw
    /// call of a refused command fails with EPERM, one allowed does not, and F_GETFD, which the engine also uses, is
    /// allowed); unsandboxed, the loader opens the same dyld (and the test above: the file is then in blocking mode).
    #[test]
    fn a_program_is_opened_under_a_sandbox_that_refuses_its_file_flags() {
        use crate::sandboxcheck::tests::{apply, in_child};
        use std::io::Read;
        use std::os::unix::io::AsRawFd;
        let d = std::env::temp_dir().join(format!("mcl-slices-sbx-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let (file, arm) = (d.join("file"), d.join("arm64"));
        // More than one read's worth, so the whole file is read in whatever mode the open left it.
        let body: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&file, &body).unwrap();
        std::fs::write(&arm, fat(false, true, &[CPU_TYPE_ARM64])).unwrap();
        let dyld = "/usr/lib/dyld";
        assert!(crate::macho::MachO::open_arm64(dyld, true).is_ok(), "control: unsandboxed, the loader opens {dyld}");
        let reads = FLAG_READS.load(std::sync::atomic::Ordering::Relaxed);
        drop(open_program(file.to_str().unwrap()).unwrap());
        assert!(FLAG_READS.load(std::sync::atomic::Ordering::Relaxed) > reads, "control: unsandboxed, the open reads the file's flags");
        let (file_s, arm_s) = (file.to_str().unwrap(), arm.to_str().unwrap());
        let mut codes = Vec::new();
        // (profile's refused commands, F_GETFL refused, F_SETFL refused); the last refuses nothing of fcntl (a sandbox that
        // denies only a file nobody opens).
        let cases = [("F_GETFL F_SETFL", true, true), ("F_SETFL", false, true), ("", false, false)];
        for (refused, getfl_refused, setfl_refused) in cases {
            let code = in_child(|| {
                let deny = if refused.is_empty() {
                    "(deny file-read-data (literal \"/nonexistent-mcl-slices\"))".to_string()
                } else {
                    format!("(deny system-fcntl (fcntl-command {refused}))")
                };
                if !apply(&format!("(version 1)(allow default){deny}")) {
                    return 20;
                }
                let Ok(raw) = std::fs::File::open(file_s) else { return 21 };
                let fd = raw.as_raw_fd();
                let eperm = |r: libc::c_int| r == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
                let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
                if eperm(flags) != getfl_refused || (!getfl_refused && flags < 0) {
                    return 22;
                }
                if eperm(unsafe { libc::fcntl(fd, libc::F_SETFL, 0) }) != setfl_refused {
                    return 23;
                }
                if unsafe { libc::fcntl(fd, libc::F_GETFD) } < 0 {
                    return 24;
                }
                let reads = FLAG_READS.load(std::sync::atomic::Ordering::Relaxed);
                let Ok(mut f) = open_program(file_s) else { return 3 };
                if FLAG_READS.load(std::sync::atomic::Ordering::Relaxed) != reads {
                    return 8;
                }
                // Where F_GETFL is allowed: the file was left in non-blocking mode (a sandboxed process does not ask to
                // change its flags, so no refusal is logged).
                let left = unsafe { libc::fcntl(f.as_raw_fd(), libc::F_GETFL) };
                if !getfl_refused && (left < 0 || left & libc::O_NONBLOCK == 0) {
                    return 7;
                }
                let mut all = Vec::new();
                if f.read_to_end(&mut all).is_err() || all != body {
                    return 4;
                }
                if !arm64_only(arm_s) {
                    return 5;
                }
                if crate::macho::MachO::open_arm64(dyld, true).is_err() {
                    return 6;
                }
                0
            });
            codes.push((refused, code));
        }
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!(
            codes,
            [("F_GETFL F_SETFL", 0), ("F_SETFL", 0), ("", 0)],
            "per profile (\"\": no fcntl command refused): 20 the sandbox was not applied, 21 the file did not open, 22 \
             F_GETFL was not refused, or not allowed, as the profile says, 23 F_SETFL likewise (EPERM), 24 F_GETFD was \
             refused (the profile is not the one meant), 3 open_program refused the regular file, 8 the sandboxed process \
             asked for the file's flags, 7 it changed them, 4 it did not read all its bytes, 5 the probe did not see the arm64 program, 6 the \
             loader could not open {dyld}"
        );
    }

    /// A sandbox that allows a file's data and refuses its metadata by path does not keep open_program from opening it: the
    /// program, the probes and the loader (its dyld) read it. A FIFO there is still refused, and without waiting.
    #[test]
    fn a_program_is_opened_under_a_sandbox_that_refuses_a_stat_of_it() {
        use crate::sandboxcheck::tests::{apply, in_child};
        use std::io::Read;
        let d = std::env::temp_dir().join(format!("mcl-slices-stat-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let d = d.canonicalize().unwrap();
        let (arm, fifo) = (d.join("arm64"), d.join("fifo"));
        let body = fat(false, true, &[CPU_TYPE_ARM64]);
        std::fs::write(&arm, &body).unwrap();
        assert_eq!(unsafe { libc::mkfifo(std::ffi::CString::new(fifo.to_str().unwrap()).unwrap().as_ptr(), 0o600) }, 0);
        let (arm, fifo, dyld) = (arm.to_str().unwrap(), fifo.to_str().unwrap(), "/usr/lib/dyld");
        let code = in_child(|| {
            let deny: String = [arm, fifo, dyld].iter().map(|p| format!("(literal \"{p}\")")).collect();
            if !apply(&format!("(version 1)(allow default)(deny file-read-metadata {deny})")) {
                return 20;
            }
            for p in [arm, fifo, dyld] {
                if !std::fs::metadata(p).is_err_and(|e| e.raw_os_error() == Some(libc::EPERM)) {
                    return 21;
                }
            }
            if std::fs::File::open(arm).is_err() {
                return 22;
            }
            let Ok(mut f) = open_program(arm) else { return 3 };
            let mut all = Vec::new();
            if f.read_to_end(&mut all).is_err() || all != body {
                return 4;
            }
            if !arm64_only(arm) {
                return 5;
            }
            if crate::macho::MachO::open_arm64(dyld, true).is_err() {
                return 6;
            }
            if !open_program(fifo).is_err_and(|e| e.raw_os_error() == Some(libc::EACCES)) {
                return 7;
            }
            0
        });
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!(
            code, 0,
            "20 the sandbox was not applied, 21 a stat of a path was not refused (EPERM), 22 the file did not open, 3 open_program \
             refused the regular file, 4 it did not read all its bytes, 5 the probe did not see the arm64 program, 6 the loader \
             could not open {dyld}, 7 a FIFO was not refused (EACCES)"
        );
    }

    /// A terminal that reaches open_program's open (a file replaced by one between the look and the open) does not
    /// become the controlling terminal of a session leader that has none, as an open without O_NOCTTY makes it; it is
    /// refused (EACCES: not a regular file). In a fresh process (this test binary again, made a session leader by
    /// setsid), as the controlling terminal is the process's. The control, in that process afterwards: an open of the
    /// same terminal without O_NOCTTY does make it the controlling terminal (after a refused open without O_NOCTTY it
    /// does not: that open took the terminal for the session, and its close let it go).
    #[test]
    fn a_terminal_reaching_the_open_does_not_become_the_controlling_terminal() {
        if let Ok(tty) = std::env::var("MCL_SLICES_NOCTTY") {
            std::process::exit(noctty_child(&tty));
        }
        let m = unsafe { libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY) };
        assert!(m >= 0 && unsafe { libc::grantpt(m) } == 0 && unsafe { libc::unlockpt(m) } == 0, "a pseudo-terminal");
        let tty = pty_name(m);
        let st = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "slices::tests::a_terminal_reaching_the_open_does_not_become_the_controlling_terminal", "--test-threads=1"])
            .env("MCL_SLICES_NOCTTY", &tty)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap();
        unsafe { libc::close(m) };
        assert_eq!(
            st.code(),
            Some(0),
            "{tty}: 1 setsid failed, 2 a controlling terminal already, 3 the open was not refused with EACCES, 4 the open left \
             it the controlling terminal, 5 a later open without O_NOCTTY did not make it one (as after a refused open that \
             took it and then closed it), 6 that open failed"
        );
    }

    /// The child of the test above: 0 as wanted, else the number of the step that went otherwise.
    fn noctty_child(tty: &str) -> i32 {
        let has_ctty = || {
            let t = unsafe { libc::open(c"/dev/tty".as_ptr(), libc::O_RDWR | libc::O_NOCTTY) };
            if t >= 0 {
                unsafe { libc::close(t) };
            }
            t >= 0
        };
        if unsafe { libc::setsid() } < 0 {
            return 1;
        }
        if has_ctty() {
            return 2;
        }
        if open_if_regular(tty).map(|_| ()).map_err(|e| e.raw_os_error()) != Err(Some(libc::EACCES)) {
            return 3;
        }
        if has_ctty() {
            return 4;
        }
        let c = std::ffi::CString::new(tty).unwrap();
        let t = unsafe { libc::open(c.as_ptr(), libc::O_RDWR | libc::O_NONBLOCK) };
        if t < 0 {
            return 6;
        }
        let made = has_ctty();
        unsafe { libc::close(t) };
        if made { 0 } else { 5 }
    }
}
