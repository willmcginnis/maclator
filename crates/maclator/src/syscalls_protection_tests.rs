//! What the guest is told of its memory's protection (protections.rs), asked through the system calls and Mach traps as a
//! guest's libSystem asks, of this process's own kernel.

use super::*;

fn task() -> u64 {
    crate::guestmem::task() as u64
}

/// A mach_msg2 send and receive of the request `id` with `words` (offset, 32 bits) and `longs` (offset, 64 bits) in its
/// body, of `size` bytes, with a port descriptor for `port` first where there is one. The reply.
fn call(id: u32, size: usize, port: Option<u32>, words: &[(usize, u32)], longs: &[(usize, u64)]) -> [u8; 256] {
    call_with(id, size, port, words, longs, 0, false)
}

/// As `call`, with receive options (`receive`: the trailer asked for), and with the answer received by a call of its own
/// (`apart`), as after an interrupted receive. For that the first call receives too, into a header's room with
/// MACH_RCV_LARGE, which leaves the answer in its queue: the kernel ends a process that sends such a request, with a
/// reply port, without receiving (EXC_GUARD, kGUARD_EXC_INVALID_OPTIONS).
fn call_with(id: u32, size: usize, port: Option<u32>, words: &[(usize, u32)], longs: &[(usize, u64)], receive: u64, apart: bool) -> [u8; 256] {
    extern "C" {
        fn mig_get_reply_port() -> u32;
    }
    #[repr(align(8))]
    struct Message([u8; 256]);
    let mut m = Message([0; 256]);
    let mut put = |o: usize, v: &[u8]| m.0[o..o + v.len()].copy_from_slice(v);
    if let Some(p) = port {
        put(24, &1u32.to_le_bytes());
        put(28, &p.to_le_bytes());
        put(36, &(19u32 << 16).to_le_bytes()); // MACH_MSG_TYPE_COPY_SEND, a port descriptor
    }
    put(if port.is_some() { 44 } else { 28 }, &1u32.to_le_bytes()); // the NDR record's integers: little-endian
    words.iter().for_each(|(o, v)| put(*o, &v.to_le_bytes()));
    longs.iter().for_each(|(o, v)| put(*o, &v.to_le_bytes()));
    let reply = unsafe { mig_get_reply_port() } as u64;
    let bits = 19 | 21 << 8 | if port.is_some() { 1 << 31 } else { 0 }; // COPY_SEND, MAKE_SEND_ONCE, MACH_MSGH_BITS_COMPLEX
    let mut cpu = Cpu::new();
    // MACH_SEND_MSG, MACH_RCV_MSG, MACH64_SEND_KOBJECT_CALL; MACH_RCV_LARGE and MACH_RCV_TOO_LARGE
    let (large, room, answer) = if apart { (4, 24, 0x1000_4004) } else { (receive, 256, 0) };
    let options = 1 | 2 | 1 << 33 | large;
    cpu.x[..8].copy_from_slice(&[m.0.as_mut_ptr() as u64, options, bits | (size as u64) << 32, task() | reply << 32, (id as u64) << 32, port.is_some() as u64 | reply << 32, room, 0]);
    mach_trap(&mut cpu, 47);
    assert_eq!(cpu.x[0], answer, "message {id}: the mach_msg2 itself");
    if apart {
        assert_eq!(word(&m.0, 20), 0, "control: message {id} has no answer yet");
        // MACH_RCV_MSG and MACH_RCV_TIMEOUT, 5 seconds: an answer the kernel did not keep is a failure here, not a wait.
        cpu.x[..8].copy_from_slice(&[m.0.as_mut_ptr() as u64, 2 | 0x100 | receive, 0, 0, 0, reply << 32, 256, 5000]);
        mach_trap(&mut cpu, 47);
        assert_eq!(cpu.x[0], 0, "message {id}: its receive");
    }
    assert_eq!(word(&m.0, 20), id + 100, "message {id}: its reply");
    m.0
}

fn word(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn long(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// The region at or above `at` as the guest is told it: start, size, current and maximum protection. By mach_vm_region
/// (VM_REGION_BASIC_INFO_64), after checking that mach_vm_region_recurse and proc_pidinfo say the same.
pub(crate) fn told(at: u64) -> (u64, u64, u32, u32) {
    let b = call(4816, 48, None, &[(40, 9), (44, 9)], &[(32, at)]);
    assert_ne!(word(&b, 0) & 1 << 31, 0, "mach_vm_region at {at:#x}: error {}", word(&b, 32));
    let r = (long(&b, 48), long(&b, 56), word(&b, 68), word(&b, 72));
    let b = call(4815, 48, None, &[(40, 0), (44, 19)], &[(32, at)]);
    assert_eq!(word(&b, 32), 0, "mach_vm_region_recurse at {at:#x}");
    assert_eq!((long(&b, 36), long(&b, 44), word(&b, 60), word(&b, 64)), r, "mach_vm_region_recurse at {at:#x}");
    let mut info = [0u64; 12];
    let mut cpu = Cpu::new();
    bsd(&mut cpu, 336, [2, unsafe { libc::getpid() } as u64, 7, at, info.as_mut_ptr() as u64, 96, 0, 0]);
    assert_eq!((cpu.cf, cpu.x[0]), (0, 96), "proc_pidinfo at {at:#x}");
    assert_eq!((info[10], info[11], info[0] as u32, (info[0] >> 32) as u32), r, "proc_pidinfo at {at:#x}");
    r
}

/// The host's own current protection at `at`.
fn hosts(at: u64) -> u32 {
    extern "C" {
        fn mach_vm_region(task: u32, address: *mut u64, size: *mut u64, flavor: i32, info: *mut i32, count: *mut u32, object_name: *mut u32) -> i32;
    }
    let (mut at, mut size, mut info, mut count, mut name) = (at, 0u64, [0i32; 16], 16u32, 0u32);
    assert_eq!(unsafe { mach_vm_region(task() as u32, &mut at, &mut size, 9, info.as_mut_ptr(), &mut count, &mut name) }, 0);
    info[0] as u32
}

fn ok(n: u64, args: [u64; 6]) -> u64 {
    let mut cpu = Cpu::new();
    bsd(&mut cpu, n, [args[0], args[1], args[2], args[3], args[4], args[5], 0, 0]);
    assert_eq!(cpu.cf, 0, "syscall {n}: errno {}", cpu.x[0]);
    cpu.x[0]
}

/// mmap of new memory, at `at` if that is not 0.
fn map(at: u64, len: u64, prot: u64) -> u64 {
    ok(197, [at, len, prot, 0x1002 | if at != 0 { 0x10 } else { 0 }, u64::MAX, 0])
}

/// mprotect.
fn give(at: u64, len: u64, prot: u64) {
    ok(74, [at, len, prot, 0, 0, 0]);
}

const R: u64 = 1;
const RW: u64 = 3;
const RX: u64 = 5;

/// Two guest pages with `prot`, between two with no access, so no other test's memory is a neighbour.
fn fenced(prot: u64) -> u64 {
    let at = map(0, 0x10000, 0) + 0x4000;
    map(at, 0x8000, prot)
}

/// The first of two executable guest pages, given back by `free` and mapped again, read only, past the engine: so only `free`
/// can have changed what is told of it.
fn freed_and_mapped_unseen(free: impl Fn(u64)) -> u64 {
    extern "C" {
        fn mach_vm_allocate(task: u32, addr: *mut u64, size: u64, flags: i32) -> i32;
    }
    for _ in 0..200 {
        let p = fenced(RX);
        free(p);
        // At that address, over nothing (flags 0): another test's thread may have been given it meanwhile.
        let mut at = p;
        if unsafe { mach_vm_allocate(task() as u32, &mut at, 0x4000, 0) } == 0 {
            assert_eq!(unsafe { libc::mprotect(at as *mut libc::c_void, 0x4000, libc::PROT_READ) }, 0);
            return p;
        }
    }
    panic!("no page given back could be mapped again");
}

fn trap(n: u64, args: [u64; 5]) -> u64 {
    let mut cpu = Cpu::new();
    cpu.x[..5].copy_from_slice(&args);
    mach_trap(&mut cpu, n);
    cpu.x[0]
}

#[test]
fn memory_the_guest_may_execute_is_told_as_executable() {
    let p = fenced(RX);
    assert_eq!(hosts(p) & 4, 0, "control: the host has it without execute");
    let (at, size, cur, max) = told(p);
    assert_eq!((at, size, cur, max & 5), (p, 0x8000, 5, 5));
    // Execute alone is read and execute, as xnu makes it.
    give(p, 0x8000, 4);
    assert_eq!(told(p).2, 5);
    // Part of it given another protection: two regions, though the host has them alike.
    give(p + 0x4000, 0x4000, R);
    assert_eq!((told(p).0, told(p).1, told(p).2), (p, 0x4000, 5));
    assert_eq!((told(p + 0x4000).0, told(p + 0x4000).1, told(p + 0x4000).2), (p + 0x4000, 0x4000, 1));
    // The same by mach_vm_protect: a trap.
    let protect = |at: u64, set_max: u64, prot: u64| trap(14, [task(), at, 0x4000, set_max, prot]);
    assert_eq!(protect(p + 0x4000, 0, RX), 0);
    assert_eq!((told(p + 0x4000).0, told(p + 0x4000).2), (p + 0x4000, 5));
    assert_eq!(protect(p, 0, R), 0);
    assert_eq!((told(p).1, told(p).2), (0x4000, 1));
    // Execute alone by the Mach calls: the translator can read it all the same.
    assert_eq!(protect(p, 0, 4), 0);
    let mut at = 0u64;
    let mut cpu = Cpu::new();
    cpu.x[..6].copy_from_slice(&[task(), &mut at as *mut u64 as u64, 0x4000, 0x3fff, 1, 4]);
    mach_trap(&mut cpu, 15);
    assert_eq!(cpu.x[0], 0, "mach_vm_map");
    for a in [p, at] {
        assert!(told(a).2 & 4 != 0 && crate::guestmem::read_u64(a).is_some(), "{a:#x}: {:?}", told(a));
    }
    // A lower maximum takes execute with it.
    give(p + 0x4000, 0x4000, RX);
    assert_eq!(protect(p + 0x4000, 1, R), 0);
    assert_eq!((told(p + 0x4000).2, told(p + 0x4000).3), (1, 1));
}

#[test]
fn memory_given_back_is_no_longer_told_as_executable() {
    let p = fenced(RX);
    // An munmap that fails takes nothing away.
    let mut cpu = Cpu::new();
    bsd(&mut cpu, 73, [p + 1, 0x4000, 0, 0, 0, 0, 0, 0]);
    assert_eq!((cpu.cf, cpu.x[0]), (1, libc::EINVAL as u64), "control: a range that is not on a page");
    assert_eq!(told(p).2, 5);
    let p = freed_and_mapped_unseen(|p| {
        ok(73, [p, 0x4000, 0, 0, 0, 0]);
    });
    assert_eq!((told(p).1, told(p).2, told(p + 0x4000).2), (0x4000, 1, 5), "munmap");
    // Mapped over, by mmap and by a vm_allocate at a fixed address (VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE).
    let r = fenced(RX);
    map(r, 0x4000, RW);
    assert_eq!((told(r).1, told(r).2, told(r + 0x4000).2), (0x4000, 3, 5), "mmap over it");
    let mut at = r + 0x4000;
    assert_eq!(trap(10, [task(), &mut at as *mut u64 as u64, 0x4000, 0x4000, 0]), 0);
    assert_eq!(told(at).2, 3, "vm_allocate over it");
    // mach_vm_deallocate, a trap.
    let d = freed_and_mapped_unseen(|d| assert_eq!(trap(12, [task(), d, 0x4000, 0, 0]), 0));
    assert_eq!((told(d).2, told(d + 0x4000).2), (1, 5), "vm_deallocate");
}

/// As libffi maps its trampolines: the answer's current protection must have execute.
#[test]
fn a_remap_of_executable_memory_is_told_as_executable() {
    let p = fenced(RX);
    // VM_FLAGS_ANYWHERE, a 16 KiB mask; the inheritance comes after the protections, which only remap_new is given.
    let remap = |id: u32, from: u64, prots: Option<u32>| {
        let (words, size) = match prots {
            None => (vec![(72, 1), (88, 1)], 92),
            Some(p) => (vec![(72, 1), (88, p), (92, p), (96, 1)], 100),
        };
        let b = call(id, size, Some(task() as u32), &words, &[(56, 0x4000), (64, 0x3fff), (76, from)]);
        (word(&b, 32), long(&b, 36), word(&b, 44), word(&b, 48))
    };
    for (id, prots) in [(4813, None), (4821, Some(5))] {
        let (ret, at, cur, max) = remap(id, p, prots);
        assert_eq!((ret, cur, max & 5), (0, 5, 5), "{id}");
        assert_eq!(told(at).2, 5, "{id}");
        ok(73, [at, 0x4000, 0, 0, 0, 0]);
    }
    let plain = fenced(R);
    let (ret, at, cur, _) = remap(4813, plain, None);
    assert_eq!((ret, cur, told(at).2), (0, 1, 1), "control: memory that cannot be executed");
    assert_ne!(remap(4821, plain, Some(5)).0, 0, "control: nor asked of it");
}

#[test]
fn a_memory_entry_of_executable_memory_can_be_made_and_mapped() {
    let entry = |from: u64| call(4817, 68, Some(0), &[(64, 5)], &[(48, 0x4000), (56, from)]);
    let b = entry(fenced(RX));
    assert_ne!(word(&b, 0) & 1 << 31, 0, "an entry: error {}", word(&b, 32));
    let name = word(&b, 28);
    assert!(crate::protections::notes_entry(name));
    let map_of_it = |cur| {
        let b = call(4811, 100, Some(name), &[(72, 1), (88, cur), (92, 5), (96, 1)], &[(56, 0x4000), (64, 0x3fff)]);
        assert_eq!(word(&b, 32), 0, "its map");
        long(&b, 36)
    };
    let at = map_of_it(5);
    assert_eq!((told(at).2, told(at).3), (5, 5));
    // Mapped to be read only, it can be given execute later.
    let at = map_of_it(1);
    assert_eq!((told(at).2, told(at).3), (1, 5));
    assert_eq!(trap(14, [task(), at, 0x4000, 0, RX]), 0, "mach_vm_protect");
    assert_eq!((told(at).2, told(at).3), (5, 5));
    // Given up (mach_port_deallocate), its name says nothing any more.
    assert_eq!(trap(18, [task(), name as u64, 0, 0, 0]), 0);
    assert!(!crate::protections::notes_entry(name), "a name that may come to be another port's");
    let b = entry(fenced(R));
    assert_eq!((word(&b, 0) & 1 << 31, word(&b, 32)), (0, 2), "control: KERN_PROTECTION_FAILURE for memory that cannot be executed");
}

/// An answer received by a call of its own, as after a receive that was interrupted, is put right like any other. And what
/// the kernel wrote after an answer (a trailer the guest asked for) stays as it is, though the engine changed the request there.
#[test]
fn an_answer_that_comes_later_or_with_a_trailer_is_right() {
    let p = fenced(RX);
    let ask = |apart| {
        let b = call_with(4816, 48, None, &[(40, 9), (44, 9)], &[(32, p)], 0, apart);
        (long(&b, 48), word(&b, 68))
    };
    assert_eq!((ask(false), ask(true)), ((p, 5), (p, 5)));
    let words = [(72, 1), (88, 5), (92, 5), (96, 1)];
    let audit = 3 << 24; // MACH_RCV_TRAILER_ELEMENTS(MACH_RCV_TRAILER_AUDIT): 52 bytes
    let b = call_with(4821, 100, Some(task() as u32), &words, &[(56, 0x4000), (64, 0x3fff), (76, p)], audit, false);
    assert_eq!((word(&b, 4), word(&b, 32), word(&b, 44)), (52, 0, 5), "the answer");
    assert_eq!(word(&b, 56), 52, "control: its trailer");
    assert!(word(&b, 88) != 5 && word(&b, 92) != 5, "the kernel's audit token, not the request");
}

/// The child of a fork has the parent's memory, and what is recorded of it.
#[test]
fn a_forks_child_is_told_the_same() {
    let p = fenced(RX);
    let pid = crate::forksafe::fork();
    assert!(pid >= 0, "fork");
    if pid == 0 {
        unsafe { libc::alarm(20) };
        let same = std::panic::catch_unwind(|| told(p).2 == 5).unwrap_or(false);
        unsafe { libc::_exit(if same { 0 } else { 3 }) };
    }
    let mut st = 0;
    assert_eq!(unsafe { libc::waitpid(pid, &mut st, 0) }, pid);
    assert_eq!(st, 0, "768: the child was told otherwise");
}
