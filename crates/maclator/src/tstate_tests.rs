//! The thread-state table and its readers. The cross-process reader is exercised on this process's own task port
//! (mach_vm_read_overwrite works the same on any task), and on a table mapped at TABLE_AT as another engine maps it.
//! On the engine as it was, there is no table and every thread_get_state is answered KERN_FAILURE; the end-to-end
//! check (tests/check_thread_state.py) is that comparison.

use super::*;
use std::sync::mpsc;

struct Table(Box<[u64]>);

impl Table {
    fn new(pid: u64) -> Table {
        let t = Table(vec![0u64; TABLE_BYTES / 8].into_boxed_slice());
        format(t.base(), pid);
        t
    }
    fn base(&self) -> u64 {
        self.0.as_ptr() as u64
    }
}

extern "C" {
    static mach_task_self_: u32;
    fn pthread_mach_thread_np(t: libc::pthread_t) -> u32;
}

fn me() -> Task {
    Task(unsafe { mach_task_self_ })
}

fn regs(seed: u64) -> Regs {
    let mut r = [0u64; NREGS];
    for (k, v) in r.iter_mut().enumerate() {
        *v = seed.wrapping_mul(0x1000_0000_0001).wrapping_add(0x111 * k as u64 + 1);
    }
    r
}

fn seq_word(b: u64, i: usize) -> &'static AtomicU64 {
    word(b, slot_at(i) + S_SEQ)
}

#[test]
fn a_thread_in_a_system_call_reads_back_whole_here_and_through_a_task_port() {
    let t = Table::new(4242);
    let b = t.base();
    let i = claim(b, 77).unwrap();
    let m = me();
    assert_eq!(find_slot(&Local, b, 77, None), Some(i));
    assert_eq!(find_slot(&m, b, 77, Some(4242)), Some(i));
    // Claimed and running: no state yet.
    assert!(read_state(&Local, b, i, 77).is_none(), "a running thread has no answer");
    assert!(read_state(&m, b, i, 77).is_none(), "a running thread has no answer (task port)");
    let r = regs(5);
    publish(b, i, &r);
    assert_eq!(read_state(&Local, b, i, 77), Some(r));
    assert_eq!(read_state(&m, b, i, 77), Some(r));
    // A second call publishes its own state.
    let r2 = regs(6);
    mark_running(b, i);
    publish(b, i, &r2);
    assert_eq!(read_state(&m, b, i, 77), Some(r2));
    // Back to guest code: nothing again.
    mark_running(b, i);
    assert!(read_state(&Local, b, i, 77).is_none());
    assert!(read_state(&m, b, i, 77).is_none());
}

#[test]
fn another_threads_slot_or_another_table_gives_nothing() {
    let t = Table::new(4242);
    let b = t.base();
    let i = claim(b, 77).unwrap();
    let j = claim(b, 78).unwrap();
    publish(b, i, &regs(1));
    publish(b, j, &regs(2));
    let m = me();
    // Control first: both answer for their own thread.
    assert_eq!(read_state(&m, b, i, 77), Some(regs(1)));
    assert_eq!(read_state(&m, b, j, 78), Some(regs(2)));
    assert!(read_state(&m, b, i, 78).is_none(), "slot of 77 read for 78");
    assert!(read_state(&Local, b, j, 77).is_none(), "slot of 78 read for 77");
    assert_eq!(find_slot(&m, b, 79, None), None, "a thread with no slot");
    assert_eq!(find_slot(&m, b, 0, None), None, "thread id 0");
    assert_eq!(find_slot(&m, b, 77, Some(4243)), None, "a table naming another pid");
    assert!(read_state(&m, b, NSLOTS, 77).is_none());
    release(b, i, 77);
    assert_eq!(find_slot(&m, b, 77, None), None, "a freed slot");
    assert!(read_state(&m, b, i, 77).is_none(), "a freed slot's state");
    // Not a table.
    let u = Table::new(4242);
    word(u.base(), H_MAGIC).store(0, Ordering::SeqCst);
    let k = claim(u.base(), 77).unwrap();
    publish(u.base(), k, &regs(1));
    assert_eq!(find_slot(&m, u.base(), 77, None), None, "no magic");
    word(u.base(), H_MAGIC).store(MAGIC, Ordering::SeqCst);
    assert_eq!(find_slot(&m, u.base(), 77, None), Some(k), "control: with its magic");
    word(u.base(), H_VERSION).store(VERSION + 1, Ordering::SeqCst);
    assert_eq!(find_slot(&m, u.base(), 77, None), None, "another version");
    // Nothing mapped there at all.
    let page = 0x4000usize;
    let hole = unsafe { libc::mmap(std::ptr::null_mut(), page, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
    assert_ne!(hole, libc::MAP_FAILED);
    unsafe { libc::munmap(hole, page) };
    assert_eq!(find_slot(&m, hole as u64, 77, None), None, "an unmapped address");
}

/// A reader whose `n`th read is preceded by `act`, as the slot's owner may write between any two of read_state's
/// three reads.
struct Racing<'a> {
    inner: &'a dyn Mem,
    n: Cell<u32>,
    at: u32,
    act: Box<dyn Fn() + 'a>,
}

impl Mem for Racing<'_> {
    fn read(&self, addr: u64, buf: &mut [u64]) -> bool {
        self.n.set(self.n.get() + 1);
        if self.n.get() == self.at {
            (self.act)();
        }
        self.inner.read(addr, buf)
    }
}

#[test]
fn a_slot_written_during_the_read_is_refused() {
    let m = me();
    for (at, what) in [(2u32, "published again before the slot was read"), (3, "published again before the re-check")] {
        let t = Table::new(1);
        let b = t.base();
        let i = claim(b, 77).unwrap();
        publish(b, i, &regs(1));
        let r = Racing { inner: &m, n: Cell::new(0), at, act: Box::new(move || {
            mark_running(b, i);
            publish(b, i, &regs(2));
        }) };
        assert!(read_state(&r, b, i, 77).is_none(), "{what}");
        assert_eq!(read_state(&m, b, i, 77), Some(regs(2)), "{what}: control, a quiet read after");
    }
    for at in [2u32, 3] {
        let t = Table::new(1);
        let b = t.base();
        let i = claim(b, 77).unwrap();
        publish(b, i, &regs(1));
        let r = Racing { inner: &m, n: Cell::new(0), at, act: Box::new(move || mark_running(b, i)) };
        assert!(read_state(&r, b, i, 77).is_none(), "the call returned during the read (read {at})");
    }
    {
        let t = Table::new(1);
        let b = t.base();
        let i = claim(b, 77).unwrap();
        publish(b, i, &regs(1));
        let r = Racing { inner: &m, n: Cell::new(0), at: 3, act: Box::new(move || {
            release(b, i, 77);
            let k = claim(b, 99).unwrap();
            assert_eq!(k, i);
            publish(b, k, &regs(3));
        }) };
        assert!(read_state(&r, b, i, 77).is_none(), "the slot changed owner during the read");
    }
    {
        // An odd sequence number: the owner is between its writes.
        let t = Table::new(1);
        let b = t.base();
        let i = claim(b, 77).unwrap();
        publish(b, i, &regs(1));
        let s = seq_word(b, i).load(Ordering::SeqCst);
        seq_word(b, i).store(s + 1, Ordering::SeqCst);
        assert!(read_state(&m, b, i, 77).is_none(), "odd sequence");
        seq_word(b, i).store(s, Ordering::SeqCst);
        assert_eq!(read_state(&m, b, i, 77), Some(regs(1)), "control: even again");
        // The control of the racing reader: nothing done between the reads.
        let r = Racing { inner: &m, n: Cell::new(0), at: 2, act: Box::new(|| {}) };
        assert_eq!(read_state(&r, b, i, 77), Some(regs(1)), "control: a racing reader with nothing done");
    }
}

#[test]
fn slots_are_claimed_once_and_given_back_by_their_owner_only() {
    let t = Table::new(1);
    let b = t.base();
    let a = claim(b, 10).unwrap();
    let c = claim(b, 11).unwrap();
    assert_ne!(a, c);
    assert_eq!(word(b, H_HIGH).load(Ordering::SeqCst), 2);
    release(b, a, 11);
    assert_eq!(find_slot(&Local, b, 10, None), Some(a), "a non-owner's release is ignored");
    release(b, a, 10);
    assert_eq!(find_slot(&Local, b, 10, None), None);
    assert_eq!(claim(b, 12), Some(a), "a freed slot is used again");
    for k in 0..NSLOTS as u64 - 2 {
        assert!(claim(b, 100 + k).is_some());
    }
    assert_eq!(claim(b, 99_999), None, "a full table");
    assert_eq!(word(b, H_HIGH).load(Ordering::SeqCst), NSLOTS as u64);
}

#[test]
fn a_fork_child_keeps_only_the_forking_threads_slot() {
    let t = Table::new(1);
    let b = t.base();
    let a = claim(b, 10).unwrap();
    let c = claim(b, 11).unwrap();
    let d = claim(b, 12).unwrap();
    publish(b, c, &regs(4));
    reset_table_in_child(b, Some(c), 500, 2);
    assert_eq!(find_slot(&Local, b, 10, Some(2)), None);
    assert_eq!(find_slot(&Local, b, 12, Some(2)), None);
    assert_eq!(find_slot(&Local, b, 11, Some(2)), None, "the parent's id no longer names it");
    assert_eq!(find_slot(&Local, b, 500, Some(2)), Some(c));
    assert_eq!(read_state(&Local, b, c, 500), Some(regs(4)), "the forking thread's last call");
    assert_eq!(find_slot(&Local, b, 500, Some(1)), None, "the parent's pid");
    assert_eq!(claim(b, 13), Some(a.min(d)), "the freed slots are free");
}

#[test]
fn a_thread_gives_its_slot_back_when_it_ends_unless_it_parked() {
    let t = Table::new(1);
    let b = t.base();
    // Ended: released by thread_left.
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        thread_running_in(b);
        tx.send(current_tid()).unwrap();
        thread_left(false);
    })
    .join()
    .unwrap();
    let tid = rx.recv().unwrap();
    assert_eq!(find_slot(&Local, b, tid, None), None, "ended");
    assert_eq!(word(b, H_HIGH).load(Ordering::SeqCst), 1, "control: it had a slot");
    // Parked: keeps its last call while its host thread lives; the thread's end gives it back.
    let (tx, rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let h = std::thread::spawn(move || {
        thread_running_in(b);
        let mut cpu = Cpu::default();
        cpu.x[0] = 0x55;
        cpu.x[29] = 0x7000_0000_1000;
        cpu.x[30] = 0x6_0000_1234;
        cpu.x[31] = 0x7000_0000_0ff0;
        cpu.pc = 0x6_0000_4568;
        cpu.set_nzcv(0b0110);
        enter_svc(&cpu);
        leave_svc(true);
        thread_left(true);
        tx.send((current_tid(), mine())).unwrap();
        go_rx.recv().unwrap();
    });
    let (tid, slot) = rx.recv().unwrap();
    let i = find_slot(&Local, b, tid, None).expect("a parked worker keeps its slot");
    let r = read_state(&Local, b, i, tid).expect("and shows the call it parked in");
    assert_eq!((r[0], r[29], r[30], r[31], r[32], r[33]), (0x55, 0x7000_0000_1000, 0x6_0000_1234, 0x7000_0000_0ff0, 0x6_0000_4568, 0x6000_0000));
    // Taken for a job (workq::take_worker, on another thread): its stack is about to be written, no state from now.
    invalidate(slot.expect("mine() names the slot"));
    assert!(read_state(&Local, b, i, tid).is_none(), "a taken worker shows no state");
    assert_eq!(find_slot(&Local, b, tid, None), Some(i), "but keeps its slot");
    go_tx.send(()).unwrap();
    h.join().unwrap();
    assert_eq!(find_slot(&Local, b, tid, None), None, "the host thread's end gave it back");
    // An ordinary return from a call: running again.
    let (tx, rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let h = std::thread::spawn(move || {
        thread_running_in(b);
        enter_svc(&Cpu::default());
        leave_svc(false);
        tx.send(current_tid()).unwrap();
        go_rx.recv().unwrap();
    });
    let tid = rx.recv().unwrap();
    let i = find_slot(&Local, b, tid, None).unwrap();
    assert!(read_state(&Local, b, i, tid).is_none(), "returned from its call");
    go_tx.send(()).unwrap();
    h.join().unwrap();
}

fn request(flavor: u32, count: u32) -> Vec<u32> {
    let mut m = vec![0xdead_beefu32; 1400];
    m[0] = 0x1513;
    m[1] = 40;
    m[2] = 0x1203; // the thread
    m[3] = 0x2303; // the reply port
    m[4] = 0;
    m[5] = 3603;
    m[6] = 0;
    m[7] = 1;
    m[8] = flavor;
    m[9] = count;
    m
}

/// MIG's receive buffer for thread_get_state: the reply union, sized for THREAD_STATE_MAX words, plus a trailer.
const MIG_RCV: u32 = 40 + 1296 * 4 + 68;

#[test]
fn the_reply_is_the_one_the_mig_client_checks() {
    let r = regs(7);
    let mut m = request(6, 68);
    unsafe {
        answer(m.as_mut_ptr(), 40, MIG_RCV, |t| {
            assert_eq!(t, 0x1203);
            Some(r)
        })
    };
    assert_eq!(&m[..10], &[0x1200, 312, 0, 0x2303, 0, 3703, 0, 1, 0, 68]);
    for k in 0..33 {
        assert_eq!(m[10 + 2 * k] as u64 | (m[11 + 2 * k] as u64) << 32, r[k], "word {k}");
    }
    assert_eq!(m[76], r[33] as u32, "cpsr");
    assert_eq!(m[77], 1, "flags: no pointer authentication");
    assert_eq!((m[78], m[79]), (0, 8), "the null trailer the kernel appends");
    assert_eq!(m[80], 0xdead_beef, "nothing written past the trailer");
    // A bigger count is answered with 68.
    let mut m = request(6, 1296);
    unsafe { answer(m.as_mut_ptr(), 40, MIG_RCV, |_| Some(r)) };
    assert_eq!((m[1], m[8], m[9]), (312, 0, 68));
    // The receive buffer must hold the reply and its trailer, 320 bytes; at 319 the old answer, KERN_FAILURE, and
    // nothing written past the error reply's 36 bytes.
    let mut m = request(6, 68);
    unsafe { answer(m.as_mut_ptr(), 40, 320, |_| Some(r)) };
    assert_eq!((m[1], m[8]), (312, 0), "control: 320 bytes hold it");
    let mut m = request(6, 68);
    unsafe { answer(m.as_mut_ptr(), 40, 319, |_| Some(r)) };
    assert_eq!(&m[..11], &[0x1200, 36, 0, 0x2303, 0, 3703, 0, 1, 5, 0, 8], "319 bytes: the error reply and its trailer");
    assert_eq!(m[11], 0xdead_beef, "nothing past the trailer");
    // An error reply whose trailer does not fit gets none (and nothing past its 36 bytes).
    let mut m = request(6, 68);
    unsafe { answer(m.as_mut_ptr(), 40, 43, |_| Some(r)) };
    assert_eq!(&m[..10], &[0x1200, 36, 0, 0x2303, 0, 3703, 0, 1, 5, 68], "43 bytes: no room for the trailer");
    // A request too short to hold a flavor and a count, by the trap's send size (the words past its 36 bytes look like
    // a valid one): the old answer, without using them.
    let mut m = request(6, 68);
    let asked = Cell::new(false);
    unsafe {
        answer(m.as_mut_ptr(), 36, MIG_RCV, |_| {
            asked.set(true);
            Some(r)
        })
    };
    assert_eq!(&m[..11], &[0x1200, 36, 0, 0x2303, 0, 3703, 0, 1, 5, 0, 8], "a 36-byte request");
    assert!(!asked.get(), "a short request asks for no state");
    // The header's msgh_size word is not what decides: a sender need not write it, so a buffer that held an error
    // reply before (36 there) carries a whole 40-byte request now.
    let mut m = request(6, 68);
    m[1] = 36;
    unsafe { answer(m.as_mut_ptr(), 40, MIG_RCV, |_| Some(r)) };
    assert_eq!((m[1], m[8], m[9]), (312, 0, 68), "a stale msgh_size word");
    let mut m = request(6, 67);
    m[1] = 36;
    unsafe { answer(m.as_mut_ptr(), 40, MIG_RCV, |_| Some(r)) };
    assert_eq!((m[1], m[8]), (36, 4), "a stale msgh_size word, count 67: KERN_INVALID_ARGUMENT");
    // count 67: KERN_INVALID_ARGUMENT, without asking for the state; another flavor and no state: KERN_FAILURE.
    for (flavor, count, have, kr) in [(6u32, 67u32, true, 4u32), (17, 132, true, 5), (7, 4, true, 5), (6, 68, false, 5)] {
        let mut m = request(flavor, count);
        let asked = Cell::new(false);
        unsafe {
            answer(m.as_mut_ptr(), 40, MIG_RCV, |_| {
                asked.set(true);
                have.then_some(r)
            })
        };
        assert_eq!(&m[..11], &[0x1200, 36, 0, 0x2303, 0, 3703, 0, 1, kr, 0, 8], "flavor {flavor} count {count}");
        assert_eq!(asked.get(), flavor == 6 && count >= 68, "flavor {flavor} count {count}: state asked");
    }
}

/// A task_threads reply as it is received, with `names` in its out-of-line array.
fn reply(names: &[u32]) -> Vec<u8> {
    let mut b = vec![0u8; 56];
    let w = |b: &mut Vec<u8>, o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    w(&mut b, 0, 0x8000_1200);
    w(&mut b, 4, 56);
    w(&mut b, 12, 0x2303);
    w(&mut b, 20, 3502);
    w(&mut b, 24, 1);
    b[28..36].copy_from_slice(&(names.as_ptr() as u64).to_le_bytes());
    b[36..40].copy_from_slice(&[1, 0, 17, 2]); // deallocate, copy, disposition MOVE_SEND (as received), OOL ports
    w(&mut b, 40, names.len() as u32);
    w(&mut b, 48, 1); // NDR int_rep
    w(&mut b, 52, names.len() as u32);
    b
}

#[test]
fn a_task_threads_reply_names_its_threads_and_nothing_else_does() {
    let names = [0x1103u32, 0x1203, 0x1303];
    let good = reply(&names);
    assert_eq!(unsafe { task_threads_names(good.as_ptr() as u64) }, Some(names.to_vec()));
    let bad = |what: &str, f: &dyn Fn(&mut Vec<u8>)| {
        let mut b = good.clone();
        f(&mut b);
        assert_eq!(unsafe { task_threads_names(b.as_ptr() as u64) }, None, "{what}");
    };
    bad("not complex", &|b| b[3] = 0);
    bad("another reply", &|b| b[20] = 0xaf);
    bad("an error reply's size", &|b| b[4] = 36);
    bad("no descriptor", &|b| b[24] = 0);
    bad("not an OOL ports descriptor", &|b| b[39] = 1);
    bad("counts disagree", &|b| b[52] = 2);
    bad("null array", &|b| b[28..36].fill(0));
    let none: [u32; 0] = [];
    assert_eq!(unsafe { task_threads_names(reply(&none).as_ptr() as u64) }, Some(vec![]), "a task with no threads");
    // Recorded under the task, in a map of the test's own (the process-wide one is the reader test's).
    let mut st = Inspect::default();
    note_into(&mut st, 0x7777_0003, &names);
    for n in names {
        assert_eq!(st.tasks.get(&n), Some(&0x7777_0003));
    }
    note_into(&mut st, 0x7777_0007, &names[..1]);
    assert_eq!(st.tasks.get(&names[0]), Some(&0x7777_0007), "a later task_threads wins");
}

/// The whole reader path of another engine process, on this process: a table at TABLE_AT (where every engine maps
/// it), a thread of this process in a "call", its port recorded as task_threads would, then state_with by thread port,
/// first as another process's thread, then as this process's own (refused).
#[test]
fn a_thread_port_from_task_threads_is_answered_from_that_tasks_table() {
    let p = unsafe {
        libc::mmap(TABLE_AT as *mut libc::c_void, TABLE_SIZE as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0)
    };
    assert_eq!(p as u64, TABLE_AT, "TABLE_AT is free in a fresh process");
    format(TABLE_AT, unsafe { libc::getpid() } as u64);
    let (tx, rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let h = std::thread::spawn(move || {
        thread_running_in(TABLE_AT);
        let mut cpu = Cpu::default();
        cpu.x[1] = 0x1234;
        cpu.pc = 0x6_0000_8888;
        enter_svc(&cpu);
        let port = unsafe { pthread_mach_thread_np(libc::pthread_self()) };
        tx.send(port).unwrap();
        go_rx.recv().unwrap();
        leave_svc(false);
        thread_left(false);
    });
    let port = rx.recv().unwrap();
    // This process read as if it were another: no table of its own, no pid to refuse.
    let other = |p| state_with(0, None, p);
    assert!(other(port).is_none(), "control: a port task_threads never returned");
    let names = [port];
    let msg = reply(&names);
    unsafe { note_task_threads(me().0, msg.as_ptr() as u64) };
    let r = other(port).expect("answered through the task port");
    assert_eq!((r[1], r[32]), (0x1234, 0x6_0000_8888));
    assert_eq!(other(port).map(|r| r[32]), Some(0x6_0000_8888), "again, through the remembered slot");
    // A name recorded as the task that is not a task port (here a thread port): no answer, and nothing is sent to it.
    {
        let mut g = TASKS.lock().unwrap();
        let st = g.get_or_insert_with(Inspect::default);
        let saved = st.tasks.insert(port, port);
        drop(g);
        assert!(other(port).is_none(), "a thread port recorded as the task");
        let mut g = TASKS.lock().unwrap();
        let st = g.get_or_insert_with(Inspect::default);
        st.tasks.insert(port, saved.unwrap());
    }
    assert!(other(port).is_some(), "control: answered again through its real task");
    // For a suspend it is this process's own, by the kernel's list of its threads.
    assert_eq!(own_thread(port), Some(true));
    // The same thread asked about as what it is, a thread of the asking process: not answered.
    let pid = unsafe { libc::getpid() } as u64;
    assert!(state_with(0, Some(pid), port).is_none(), "a thread of this process (by its task's pid)");
    assert!(state_with(TABLE_AT, None, port).is_none(), "a thread of this process (in its own table)");
    assert!(other(port).is_some(), "control: still answered as another process's");
    go_tx.send(()).unwrap();
    h.join().unwrap();
    assert!(other(port).is_none(), "the thread left its call and ended");
    unsafe { libc::munmap(TABLE_AT as *mut libc::c_void, TABLE_SIZE as usize) };
}

/// A suspend or a resume is answered here for a thread of this process only: for the calling thread and another, asked again
/// and again (a list's rights are given back, so the names stay as they are), and not for a port that names no thread of it.
#[test]
fn a_thread_is_this_processs_when_the_kernel_lists_it() {
    extern "C" {
        fn mach_port_allocate(task: u32, right: u32, name: *mut u32) -> i32;
        fn mach_port_destroy(task: u32, name: u32) -> i32;
        fn mach_port_get_refs(task: u32, name: u32, right: u32, refs: *mut u32) -> i32;
    }
    let mine = unsafe { pthread_mach_thread_np(libc::pthread_self()) };
    let (go, gone) = mpsc::channel::<()>();
    let (tx, rx) = mpsc::channel();
    let h = std::thread::spawn(move || {
        tx.send(unsafe { pthread_mach_thread_np(libc::pthread_self()) }).unwrap();
        let _ = gone.recv();
    });
    let other = rx.recv().unwrap();
    let refs = || {
        let mut n = 0u32;
        assert_eq!(unsafe { mach_port_get_refs(crate::guestmem::task(), other, 0, &mut n) }, 0, "mach_port_get_refs");
        n
    };
    let before = refs();
    for _ in 0..200 {
        assert_eq!((own_thread(mine), own_thread(other)), (Some(true), Some(true)));
    }
    assert!(refs() < before + 100, "rights to the thread are left behind: {before} then {}", refs());
    let mut port = 0u32;
    assert_eq!(unsafe { mach_port_allocate(crate::guestmem::task(), 1, &mut port) }, 0, "mach_port_allocate");
    assert_eq!(own_thread(port), Some(false), "a port that is no thread");
    unsafe { mach_port_destroy(crate::guestmem::task(), port) };
    drop(go);
    h.join().unwrap();
}
