//! IOKit shim for Apple Silicon-only services.
//!
//! The guest's IOKit MIG messages normally pass straight through to the host
//! kernel. Services that only exist on Apple Silicon (for example the
//! diagnostic data access driver MobileGestalt reads syscfg from) don't exist
//! on an Intel host, so Maclator answers for them: a lookup of such a service
//! returns a port we own, and messages sent to that port are answered here
//! without ever reaching the kernel.

use std::collections::HashMap;
use crate::forksync::FMutex;

const KERN_SUCCESS: u32 = 0;
const K_IO_RETURN_UNSUPPORTED: u32 = 0xe000_02c7;

const ID_GET_MATCHING_SERVICE: u32 = 2880;
const ID_ADD_NOTIFICATION: u32 = 2884;
const ID_ITERATOR_NEXT: u32 = 2802;
const K_IO_RETURN_NO_DEVICE: u32 = 0xe000_02c0;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind {
    Service,
    /// Notification iterator that yields one fake service, then ends.
    Iterator { delivered: bool },
}

/// Service classes that exist only on Apple Silicon.
const FAKE_CLASSES: &[&str] = &["AppleDiagnosticDataAccessReadOnly"];

pub(crate) static FAKE_PORTS: FMutex<Option<HashMap<u32, Kind>>> = FMutex::new(None);

extern "C" {
    static mach_task_self_: u32;
    fn mach_port_allocate(task: u32, right: u32, name: *mut u32) -> i32;
    fn mach_port_insert_right(task: u32, name: u32, poly: u32, poly_poly: u32) -> i32;
}

fn new_fake_port(kind: Kind) -> Option<u32> {
    unsafe {
        let mut name = 0u32;
        if mach_port_allocate(mach_task_self_, 1 /* RECEIVE */, &mut name) != 0 {
            return None;
        }
        // Also hold a send right under the same name so the guest can "send" to it.
        if mach_port_insert_right(mach_task_self_, name, name, 20 /* MAKE_SEND */) != 0 {
            return None;
        }
        FAKE_PORTS.lock().unwrap().get_or_insert_with(HashMap::new).insert(name, kind);
        Some(name)
    }
}

fn kind_of(port: u32) -> Option<Kind> {
    if port == 0 {
        return None;
    }
    FAKE_PORTS.lock().unwrap().as_ref().and_then(|m| m.get(&port).copied())
}

pub(crate) unsafe fn write_error_reply(msg: *mut u32, req_id: u32, reply_port: u32, kr: u32) {
    // mig_reply_error_t: header, NDR record, RetCode.
    *msg = 0x1200;
    *msg.add(1) = 36;
    *msg.add(2) = 0;
    *msg.add(3) = reply_port;
    *msg.add(4) = 0;
    *msg.add(5) = req_id + 100;
    *msg.add(6) = 0; // NDR record, as the kernel writes it
    *msg.add(7) = 1;
    *msg.add(8) = kr;
}

unsafe fn write_service_reply(msg: *mut u32, req_id: u32, reply_port: u32, port: u32) {
    // Reply { Head; msgh_body; mach_msg_port_descriptor_t service; }
    *msg = 0x8000_1200; // complex
    *msg.add(1) = 40;
    *msg.add(2) = 0;
    *msg.add(3) = reply_port;
    *msg.add(4) = 0;
    *msg.add(5) = req_id + 100;
    *msg.add(6) = 1; // descriptor count
    *msg.add(7) = port;
    *msg.add(8) = 0;
    *msg.add(9) = 0x11 << 16; // disposition MOVE_SEND, type PORT
}

const MACH_RCV_INVALID_DATA: u64 = 0x1000_4008;

/// Called for `mach_msg2` before it reaches the host, with the trap's arguments: the trap's answer when the message was
/// answered here (its reply written over it), None when it goes to the kernel. The header is taken from the registers, as
/// the kernel takes it, and the message is read and written fault-safely: one that cannot be read goes to the kernel, which
/// refuses it, and a reply that cannot be written is the kernel's MACH_RCV_INVALID_DATA.
pub fn intercept(args: &[u64; 8]) -> Option<u64> {
    const SEND_AND_RECEIVE: u64 = 3;
    const VECTOR: u64 = 1 << 32; // MACH64_MSG_VECTOR: x0 is then no message
    let (at, options) = (args[0], args[1]);
    if at == 0 || options & SEND_AND_RECEIVE != SEND_AND_RECEIVE || options & VECTOR != 0 {
        return None; // only combined send+receive RPCs
    }
    let (send_size, id) = ((args[2] >> 32) as u32, (args[4] >> 32) as u32);
    let (rport, lport) = (args[3] as u32, (args[3] >> 32) as u32);
    let mut m = [0u32; REPLY_WORDS];
    let reply = |m: &[u32], len: u32| {
        let bytes: Vec<u8> = m.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
        Some(if crate::guestmem::write(at, &bytes) { 0 } else { MACH_RCV_INVALID_DATA })
    };
    let error = |m: &mut [u32], kr: u32| {
        unsafe { write_error_reply(m.as_mut_ptr(), id, lport, kr) };
        reply(m, 36)
    };
    let service = |m: &mut [u32], port: u32| {
        unsafe { write_service_reply(m.as_mut_ptr(), id, lport, port) };
        reply(m, 40)
    };
    let kind = kind_of(rport);
    if kind == Some(Kind::Service) || matches!(kind, Some(Kind::Iterator { .. }) if id != ID_ITERATOR_NEXT) {
        return error(&mut m, K_IO_RETURN_UNSUPPORTED);
    }
    if let Some(Kind::Iterator { delivered }) = kind {
        if !delivered {
            if let Some(svc) = new_fake_port(Kind::Service) {
                FAKE_PORTS.lock().unwrap().as_mut().unwrap().insert(rport, Kind::Iterator { delivered: true });
                return service(&mut m, svc);
            }
        }
        return error(&mut m, K_IO_RETURN_NO_DEVICE);
    }
    if (id == ID_GET_MATCHING_SERVICE || id == ID_ADD_NOTIFICATION) && send_size <= 4096 {
        let mut body = vec![0u8; send_size as usize];
        if crate::guestmem::read_or_directly(at, &mut body) && FAKE_CLASSES.iter().any(|c| String::from_utf8_lossy(&body).contains(c)) {
            let k = if id == ID_ADD_NOTIFICATION { Kind::Iterator { delivered: false } } else { Kind::Service };
            if let Some(p) = new_fake_port(k) {
                return service(&mut m, p);
            }
        }
    }
    // Thread suspend/resume/get_state on guest threads (Chromium's stack-sampling profiler).
    // Host threads run guest code, so suspending one can deadlock the whole process and the
    // host register state is meaningless to the guest: make suspend/resume no-ops (but for a
    // thread of another process, which the kernel suspends and which cannot hold what this one
    // needs), and answer
    // get_state with the guest's own state where a whole one is published (tstate.rs: a thread
    // of another engine process, in a system call), a failure otherwise.
    match id {
        3605 | 3606 if is_the_kernels(id, crate::tstate::own_thread(rport)) => None,
        3605 | 3606 => error(&mut m, KERN_SUCCESS),
        3603 => {
            let mut b = [0u8; 40];
            if !crate::guestmem::read_or_directly(at, &mut b[..(send_size as usize).min(40)]) {
                return None;
            }
            for (w, c) in m.iter_mut().zip(b.chunks_exact(4)) {
                *w = u32::from_le_bytes(c.try_into().unwrap());
            }
            (m[2], m[3]) = (rport, lport);
            let len = unsafe { crate::tstate::answer_get_state(m.as_mut_ptr(), send_size, args[6] as u32) };
            reply(&m, len)
        }
        _ => None,
    }
}

/// Whether a thread_suspend (3605) or thread_resume (3606) goes to the kernel, `own` saying whether the thread is this process's
/// own. Where that cannot be told, a suspend is not made and a resume is: neither leaves a thread stopped.
fn is_the_kernels(id: u32, own: Option<bool>) -> bool {
    !own.unwrap_or(id == 3605)
}

#[test]
fn only_another_processs_thread_is_suspended_and_no_thread_is_left_stopped() {
    assert_eq!([Some(true), Some(false), None].map(|own| is_the_kernels(3605, own)), [false, true, false], "suspend");
    assert_eq!([Some(true), Some(false), None].map(|own| is_the_kernels(3606, own)), [false, true, true], "resume");
}

/// The longest reply written here, in words: thread_get_state's with its trailer (tstate.rs).
const REPLY_WORDS: usize = 80;
