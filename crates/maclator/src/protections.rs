//! What the guest's memory may be used for, where the host's kernel cannot say it.
//!
//! The host never runs guest code (it is read and translated), so the engine takes execute off what the guest maps with
//! mmap and mprotect, off its own images and off the shared cache, and it maps the images with a wider maximum protection
//! than a Mac's kernel gives them. A guest that asks for a range's protection would then be told what the host has. This is
//! the engine's record of what the guest was given, and the answers put right from it:
//!   - mach_vm_region and mach_vm_region_recurse (and the vm_ forms, which are the same messages), and proc_pidinfo's
//!     region flavors: the protections, and a region that ends where the record does (the host joins neighbours that
//!     differ for the guest only);
//!   - mach_vm_remap's and mach_vm_remap_new's protections, which are the source's, and what a remap_new or a
//!     mach_make_memory_entry may ask of memory the guest may run.
//!
//! libffi, for one, remaps a page of its trampolines for each new set of closures and makes none when the answer lacks
//! execute.
//!
//! Only what differs from the host is recorded: that a range may be executed, and a maximum protection of its own; and what
//! an allocation was given past what it asked for (Record::rests). The record is by the host's pages (4 KiB), as the host's
//! map is. Requests are looked at as MIG lays them out for a 64-bit process; offsets below are into the message, from its
//! header.

use crate::forksync::FMutex;
use std::collections::{BTreeMap, BTreeSet};

const READ: u32 = 1;
const WRITE: u32 = 2;
const EXECUTE: u32 = 4;
const ALL: u32 = 7;
const PAGE: u64 = 0x1000;

/// What is recorded of a range beyond what the host knows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Kept {
    /// The guest may execute it.
    exec: bool,
    max: Max,
}

/// A range's maximum protection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Max {
    /// The host's.
    #[default]
    Host,
    /// The host's and execute, which was taken off what the host was asked for.
    HostAndExecute,
    /// This.
    Is(u32),
}

impl Kept {
    /// The protections to tell the guest, given the host's.
    fn answer(self, cur: u32, max: u32) -> (u32, u32) {
        let cur = if self.exec { cur | EXECUTE } else { cur };
        let max = match self.max {
            Max::Host => max,
            Max::HostAndExecute => max | EXECUTE,
            Max::Is(m) => m,
        };
        (cur, max | cur)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Piece {
    at: u64,
    end: u64,
    kept: Kept,
}

/// Ranges by their start, none touching another that is the same, and none that keeps nothing.
struct Ranges(BTreeMap<u64, (u64, Kept)>);

impl Ranges {
    /// Take what is recorded of [at, end) out of the record.
    fn take(&mut self, at: u64, end: u64) -> Vec<Piece> {
        if at >= end {
            return Vec::new();
        }
        for cut in [at, end] {
            let across = self.0.range(..cut).next_back().map(|(&s, &(e, k))| (s, e, k));
            if let Some((s, e, k)) = across.filter(|&(_, e, _)| e > cut) {
                self.0.insert(s, (cut, k));
                self.0.insert(cut, (e, k));
            }
        }
        let starts: Vec<u64> = self.0.range(at..end).map(|(&s, _)| s).collect();
        starts.into_iter().filter_map(|s| self.0.remove(&s).map(|(e, kept)| Piece { at: s, end: e, kept })).collect()
    }

    /// Record `kept` for [at, end), in place of what was there.
    fn put(&mut self, mut at: u64, mut end: u64, kept: Kept) {
        self.take(at, end);
        if at >= end || kept == Kept::default() {
            return;
        }
        let before = self.0.range(..at).next_back().map(|(&s, &(e, k))| (s, e, k));
        if let Some((s, ..)) = before.filter(|&(_, e, k)| e == at && k == kept) {
            at = s;
        }
        if let Some(&(e, _)) = self.0.get(&end).filter(|&&(_, k)| k == kept) {
            self.0.remove(&end);
            end = e;
        }
        self.0.insert(at, (end, kept));
    }

    /// The whole of [at, end) in pieces, in order, those that keep nothing among them.
    fn pieces(&self, at: u64, end: u64) -> Vec<Piece> {
        let mut all = Vec::new();
        let mut from = at;
        let first = self.0.range(..=at).next_back().map_or(at, |(&s, _)| s);
        for (&s, &(e, kept)) in self.0.range(first..end.max(first)) {
            let (s, e) = (s.max(at), e.min(end));
            if s >= e {
                continue;
            }
            if s > from {
                all.push(Piece { at: from, end: s, kept: Kept::default() });
            }
            all.push(Piece { at: s, end: e, kept });
            from = e;
        }
        if from < end {
            all.push(Piece { at: from, end, kept: Kept::default() });
        }
        all
    }

    fn for_host(&self, at: u64, end: u64, prot: u32) -> u32 {
        let pieces = self.pieces(at, end);
        // (Where a part of it has no execute in its own maximum, the host refuses the whole, as a Mac does.)
        if prot & EXECUTE != 0 && taken_off(&pieces) {
            prot & !EXECUTE
        } else {
            prot
        }
    }

    fn change(&mut self, at: u64, end: u64, to: impl Fn(Kept) -> Kept) {
        for p in self.pieces(at, end) {
            self.put(p.at, p.end, to(p.kept));
        }
    }

    /// The part of the host's region [at, at + size) that is one region to the guest, around `asked` (or its start, for an
    /// address below it).
    fn within(&self, asked: u64, at: u64, size: u64) -> Piece {
        let end = at.saturating_add(size);
        let asked = asked.clamp(at, end.saturating_sub(1).max(at));
        let whole = Piece { at, end, kept: Kept::default() };
        self.pieces(at, end).into_iter().find(|p| (p.at..p.end).contains(&asked)).unwrap_or(whole)
    }
}

/// What is asked here of the kernel's own record of this process's memory (guestmem::Kernel; in tests a stand-in).
pub(crate) trait Host {
    /// The first region that ends after `at`: its start, its end, and how far into its object it starts.
    fn region(&self, at: u64) -> Option<(u64, u64, u64)>;
    /// Unmap [at, at + len). Whether it was done.
    fn free(&self, at: u64, len: u64) -> bool;
}

/// Whether the rest [from, to) is what the host has in this region, and not other memory: a message that gives away more than
/// was asked for takes the rest too, and outside the arena the kernel uses its address again. All of it must be there, and it
/// must not be where its object begins: the page asked for just before it is of the same one. (Other memory that is whole there
/// and begins sooner in its object is not told apart: Record::end_of_free, Record::give_back_late.)
fn is_rest(from: u64, to: u64, (start, end, offset): (u64, u64, u64)) -> bool {
    start <= from && end >= to && offset.saturating_add(from - start) != 0
}

/// What an allocation was given past the end of the last host page it asked for: where it ends, and whether it is in the arena
/// (syscalls::Arena), whose addresses are used once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rest {
    to: u64,
    arena: bool,
}

/// The record: the ranges, the names of the memory entries that carry execute for the guest and not for the host, and the
/// rests: what allocations and mappings were given past the end of the last host page they asked for, up to the end of the
/// guest page (16 KiB), each by its start.
pub(crate) struct Record {
    ranges: Ranges,
    entries: BTreeSet<u32>,
    rests: BTreeMap<u64, Rest>,
    /// The rest the allocation before this one brought (0: none), the one the turn has come to, and how many allocations came
    /// since the turn's last step (give_back_late).
    latest: u64,
    looked: u64,
    quiet: u32,
}

/// Of so many allocations that find no new rest, one takes a step of the turn (Record::give_back_late).
const QUIET: u32 = 8;

impl Record {
    const fn new() -> Record {
        Record { ranges: Ranges(BTreeMap::new()), entries: BTreeSet::new(), rests: BTreeMap::new(), latest: 0, looked: 0, quiet: 0 }
    }

    /// Where a free of the host pages [at, end) is to end: with the last page an allocation asked for goes its rest, which
    /// the guest did not ask for and so does not free. A free of any other part is of that part alone: the guest is told
    /// that a page is 4 KiB (commpage.rs) and may still use what lies beside it in the same 16 KiB.
    /// (Outside the arena, where a message took a rest too and one piece of other memory lies over both its ends now, a free of
    /// that up to exactly the rest takes 4 to 12 KiB more of it: what a message takes is not seen.)
    fn end_of_free(&self, at: u64, end: u64, host: &impl Host) -> u64 {
        match self.rests.range(..=end).next_back() {
            Some((&from, &Rest { to, .. })) if at < from && end < to && host.region(from).is_some_and(|r| is_rest(from, to, r)) => to,
            _ => end,
        }
    }

    /// New memory is at [at, given), in the arena or not, of which [at, asked) was asked for. Its rest is recorded, and older
    /// ones that were left behind are given back.
    fn give(&mut self, at: u64, asked: u64, given: u64, arena: bool, kept: Kept, host: &impl Host) {
        self.put(at, given, kept);
        self.give_back_late(host);
        if asked < given {
            self.rests.insert(asked, Rest { to: given, arena });
            self.latest = asked;
        }
    }

    /// Give back a rest whose allocation went some way that is not seen here: sent away in a message that deallocates it, for
    /// one. The rest alone would keep all of the allocation's pages in memory, as its object lives while anything maps a part of
    /// it. That it went is seen by the page before the rest: the guest asked for that one, and it is not there.
    ///
    /// To see that is a question to the kernel, a microsecond or so. If the allocation before this one brought a rest that is
    /// there still, three are asked: about that one, as what is sent is mostly sent soon after it was made, and about the next
    /// two in turn. Two, as a new one comes after all others: by one at a time the turn would never come round in a program that
    /// fills its next buffer before it sends the last. An allocation that finds no such new rest (what was made is mostly freed
    /// again, and its rest with it) asks nothing, but for one in QUIET, which takes one step: so what went last goes too.
    ///
    /// Outside the arena nothing is freed here, the rest is only forgotten: the kernel uses its address again, and what is there
    /// may be another's memory, whole and in use (is_rest). So what was mapped there and sent away stays.
    fn give_back_late(&mut self, host: &impl Host) {
        let latest = Some(std::mem::take(&mut self.latest)).filter(|l| self.rests.contains_key(l));
        self.quiet = if latest.is_some() { 0 } else { (self.quiet + 1) % QUIET };
        if self.quiet != 0 {
            return;
        }
        let after = |at: u64| self.rests.range(at.saturating_add(1)..).next().or_else(|| self.rests.iter().next()).map(|(&from, _)| from);
        let Some(next) = after(self.looked) else { return };
        let second = after(next).filter(|&s| s != next && latest.is_some());
        self.looked = second.unwrap_or(next);
        for from in [Some(next), second, latest.filter(|&l| l != next && Some(l) != second)].into_iter().flatten() {
            let Some(&Rest { to, arena }) = self.rests.get(&from) else { continue };
            // (Nothing there or after it: the rest is gone too.)
            let there = host.region(from - PAGE).unwrap_or((u64::MAX, u64::MAX, 0));
            if there.0 < from {
                continue;
            }
            if !arena {
                self.rests.remove(&from);
            } else if !is_rest(from, to, there) || host.free(from, to - from) {
                self.take(from, to);
            }
        }
    }

    /// What was in [at, end) is not there any more, or is something else: nothing of it is a rest. (One it only touches is
    /// forgotten whole: what is left of it then stays mapped.)
    fn forget_rests(&mut self, at: u64, end: u64) {
        // (No bytes are nothing of the rest around them.)
        while let Some(from) = self.rests.range(..end).next_back().filter(|&(_, r)| at < end && r.to > at).map(|(&from, _)| from) {
            self.rests.remove(&from);
        }
    }

    /// Something was mapped at [at, end), in place of what was there.
    fn put(&mut self, at: u64, end: u64, kept: Kept) {
        self.ranges.put(at, end, kept);
        self.forget_rests(at, end);
    }

    /// [at, end) was unmapped.
    fn take(&mut self, at: u64, end: u64) {
        self.ranges.take(at, end);
        self.forget_rests(at, end);
    }
}

/// A leaf among the translator's locks: no other is taken while it is held, and nothing is waited for but the kernel's own
/// change of this process's memory (protect, unmap), which can take a while only where the kernel itself has the memory
/// wired for a transfer still going on, and its answer about a region. A fork's child keeps what the parent recorded, as it
/// keeps the memory.
pub(crate) static RECORD: FMutex<Record> = FMutex::new(Record::new());

/// The host pages [at, at + len) touches: none for no bytes, wherever in a page.
fn span(at: u64, len: u64) -> (u64, u64) {
    if len == 0 {
        return (at, at);
    }
    (at & !(PAGE - 1), at.saturating_add(len).saturating_add(PAGE - 1) & !(PAGE - 1))
}

/// New memory was mapped for the guest at [at, at + len), to be executed or not; its maximum protection is the host's.
pub(crate) fn mapped(at: u64, len: u64, exec: bool) {
    let (at, end) = span(at, len);
    RECORD.lock().unwrap().put(at, end, Kept { exec, max: Max::Host });
}

/// The guest asked for `asked` bytes of new memory anywhere, to be executed or not, and was given `given`, whole guest pages,
/// at `at`: in the `arena`, or where the kernel chose.
pub(crate) fn allocated(at: u64, asked: u64, given: u64, arena: bool, exec: bool, host: &impl Host) {
    RECORD.lock().unwrap().give(at, span(at, asked).1, span(at, given).1, arena, Kept { exec, max: Max::Host }, host);
}

/// A segment of an image, or a mapping of the shared cache, was mapped with these initial and maximum protections.
pub(crate) fn segment(at: u64, len: u64, initial: u32, max: u32) {
    let (at, end) = span(at, len);
    RECORD.lock().unwrap().put(at, end, Kept { exec: initial & EXECUTE != 0, max: Max::Is(max & ALL) });
}

/// Change [at, at + len)'s protection by `change`, which is given what to ask the host for in place of `prot`, and record it
/// when that is `done`; `max`: the maximum protection, and with it the current one. The record is held across the change,
/// which the kernel makes at once: so a fork, or another thread's change of the same memory, comes before both or after both.
pub(crate) fn protect<R>(at: u64, len: u64, prot: u32, max: bool, change: impl FnOnce(u32) -> R, done: impl FnOnce(&R) -> bool) -> R {
    let (at, end) = span(at, len);
    let mut r = RECORD.lock().unwrap();
    let out = change(r.ranges.for_host(at, end, prot));
    if done(&out) {
        r.ranges.change(at, end, |k| if max { k.limited(prot) } else { k.given(prot) });
    }
    out
}

/// Unmap [at, at + len) by `unmap`, which is given the length to ask the host for in place of `len` (Record::end_of_free);
/// nothing is recorded of it any more when that is `done`. Held across it, as above: what another thread maps there the
/// moment it is free is recorded after.
pub(crate) fn unmap<R>(at: u64, len: u64, host: &impl Host, unmap: impl FnOnce(u64) -> R, done: impl FnOnce(&R) -> bool) -> R {
    let (from, asked) = span(at, len);
    let mut r = RECORD.lock().unwrap();
    let end = r.end_of_free(from, asked, host);
    let out = unmap(if end > asked { end - at } else { len });
    if done(&out) {
        r.take(from, end);
    }
    out
}

/// The guest gave up a right it had to the port `name`: a memory entry whose name is no more is forgotten, as the name may
/// come to be another port's.
pub(crate) fn right_given_up(name: u32) {
    extern "C" {
        fn mach_port_type(task: u32, name: u32, kind: *mut u32) -> i32;
    }
    // Held from the look to the removal: another thread's new entry of the same name comes after both, or before both.
    let mut r = RECORD.lock().unwrap();
    let mut kind = 0;
    if r.entries.contains(&name) && unsafe { mach_port_type(crate::guestmem::task(), name, &mut kind) } != 0 {
        r.entries.remove(&name);
    }
}

impl Kept {
    /// (Where the host allowed more than the recorded maximum, that is the maximum now. With VM_PROT_COPY the memory becomes
    /// a copy, whose maximum is what was asked, and write.)
    fn given(self, prot: u32) -> Kept {
        const VM_PROT_COPY: u32 = 0x10;
        let max = match self.max {
            Max::Is(_) if prot & VM_PROT_COPY != 0 => Max::Is(prot & ALL | WRITE),
            Max::Is(m) => Max::Is(m | prot & ALL),
            m => m,
        };
        Kept { exec: prot & EXECUTE != 0, max }
    }

    fn limited(self, max: u32) -> Kept {
        let to = match self.max {
            Max::Is(_) => Max::Is(max & ALL),
            Max::HostAndExecute if max & EXECUTE != 0 => Max::HostAndExecute,
            _ => Max::Host,
        };
        Kept { exec: self.exec && max & EXECUTE != 0, max: to }
    }
}

/// Whether `name` is noted as a memory entry that carries execute.
#[cfg(test)]
pub(crate) fn notes_entry(name: u32) -> bool {
    RECORD.lock().unwrap().entries.contains(&name)
}

/// In a fork's child: it does not have the memory entries' ports, so their names may come to name others.
pub(crate) fn reset_in_child() {
    RECORD.lock().unwrap().entries.clear();
}

/// proc_pidinfo's answer about the region at or above `asked`, `info`, a struct proc_regioninfo (or what begins with one), or
/// with `path` the start of a struct proc_regionpath, made the guest's. Whether it changed.
pub(crate) fn proc_region(asked: u64, info: &mut [u8], path: bool) -> bool {
    if path {
        // prpo_addr@0, prpo_regionlength@8.
        return region(&RECORD.lock().unwrap().ranges, asked, info, 0, 8, None, None, None);
    }
    // pri_protection@0, pri_max_protection@4, pri_offset@16, pri_address@80, pri_size@88.
    region(&RECORD.lock().unwrap().ranges, asked, info, 80, 88, Some(0), Some(4), Some(16))
}

fn u32_at(b: &[u8], o: usize) -> Option<u32> {
    b.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn u64_at(b: &[u8], o: usize) -> Option<u64> {
    Some(u64::from(u32_at(b, o)?) | u64::from(u32_at(b, o + 4)?) << 32)
}

fn set_u32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}

fn set_u64(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}

/// Make a description of a region the guest's: its address and size at `at` and `size`, its protections at `cur` and
/// `max`, its offset into its object at `offset`, each where the description has it.
#[allow(clippy::too_many_arguments)]
fn region(ranges: &Ranges, asked: u64, b: &mut [u8], at: usize, size: usize, cur: Option<usize>, max: Option<usize>, offset: Option<usize>) -> bool {
    let (Some(start), Some(len)) = (u64_at(b, at), u64_at(b, size)) else { return false };
    let p = ranges.within(asked, start, len);
    if p.kept == Kept::default() && (p.at, p.end) == (start, start.saturating_add(len)) {
        return false;
    }
    let was = b.to_vec();
    set_u64(b, at, p.at);
    set_u64(b, size, p.end - p.at);
    let host = |o: Option<usize>| o.and_then(|o| u32_at(&was, o)).unwrap_or(0);
    let (c, m) = p.kept.answer(host(cur), host(max));
    for (o, v) in [(cur, c), (max, m)] {
        if let Some(o) = o.filter(|&o| o + 4 <= was.len()) {
            set_u32(b, o, v);
        }
    }
    if let Some((o, v)) = offset.and_then(|o| u64_at(&was, o).map(|v| (o, v))) {
        set_u64(b, o, v.wrapping_add(p.at - start));
    }
    b != &was[..]
}

/// The messages looked at here, by id (the mach_vm subsystem's): allocate, deallocate, protect, map, remap, region_recurse,
/// region, make_memory_entry, remap_new. (A guest's libSystem sends the first three only for another task; so sent they are
/// not one step with their record, as they are as traps.)
pub(crate) const MESSAGES: [u32; 9] = [4800, 4801, 4802, 4811, 4813, 4815, 4816, 4817, 4821];
/// How much of a request, and of its reply, is needed.
pub(crate) const REQUEST: usize = 100;
pub(crate) const REPLY: usize = 128;

#[derive(Debug, PartialEq, Eq)]
enum Asks {
    /// About the region at or above an address; the flavor, or None for region_recurse.
    Region { at: u64, flavor: Option<u32> },
    Protect { at: u64, len: u64, max: bool, prot: u32 },
    Unmap { at: u64, len: u64 },
    Map { len: u64, kept: Kept },
    /// `source`: what is recorded of the source, from 0. `new`: the kept of the whole target, for remap_new.
    Remap { len: u64, source: Vec<Piece>, new: Option<Kept> },
    /// A memory entry over memory the guest may execute, with execute.
    Entry,
}

/// A request to this task's port, as the guest sent it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Request {
    id: u32,
    asks: Asks,
    /// Words of the message the host is to see otherwise: where, the guest's, the host's.
    pub(crate) edits: Vec<(usize, u32, u32)>,
}

const VM_FLAGS_RETURN_DATA_ADDR: u32 = 0x0010_0000;
const VM_FLAGS_RESILIENT_CODESIGN: u32 = 0x20;

/// Where a map or remap takes its data from, whole host pages: the first page, and how far from it. Without
/// VM_FLAGS_RETURN_DATA_ADDR the kernel rounds the start down and the size up, each by itself.
fn taken(from: u64, size: u64, flags: u32) -> (u64, u64) {
    if flags & VM_FLAGS_RETURN_DATA_ADDR != 0 {
        let (at, end) = span(from, size);
        (at, end - at)
    } else {
        (from & !(PAGE - 1), span(0, size).1)
    }
}

/// What the message `msg` asks, if it is one of MESSAGES and to `task` (`me`, this task's port, where a source task is
/// named in it).
pub(crate) fn request(id: u32, msg: &[u8], me: u32) -> Option<Request> {
    let r = RECORD.lock().unwrap();
    read_request(&r, id, msg, me)
}

fn read_request(r: &Record, id: u32, msg: &[u8], me: u32) -> Option<Request> {
    let (w, q) = (|o| u32_at(msg, o), |o| u64_at(msg, o));
    let mut edits = Vec::new();
    // Read stays or comes in execute's place: the translator must be able to read what the guest executes.
    let mut edit = |o: usize, asked: u32, host: u32| {
        if asked != host {
            edits.push((o, asked, host));
        }
    };
    let without_execute = |v: u32| if v & EXECUTE != 0 { v & !EXECUTE | READ } else { v };
    let readable = |v: u32| if v & EXECUTE != 0 { v | READ } else { v };
    let asks = match id {
        // NDR@24, address@32, nesting_depth@40, infoCnt@44.
        4815 => Asks::Region { at: q(32)?, flavor: None },
        // NDR@24, address@32, flavor@40, infoCnt@44.
        4816 => Asks::Region { at: q(32)?, flavor: Some(w(40)?) },
        // NDR@24, address@32, size@40, flags@48.
        4800 => Asks::Map { len: span(0, q(40)?).1, kept: Kept::default() },
        // NDR@24, address@32, size@40.
        4801 => Asks::Unmap { at: q(32)?, len: q(40)? },
        // NDR@24, address@32, size@40, set_maximum@48, new_protection@52.
        4802 => {
            let (at, len, prot) = (q(32)?, q(40)?, w(52)?);
            let (from, end) = span(at, len);
            let max = w(48)? != 0;
            let host = r.ranges.for_host(from, end, prot);
            edit(52, prot, host | readable(prot) & READ);
            Asks::Protect { at, len, max, prot }
        }
        // object@28, NDR@40, address@48, size@56, mask@64, flags@72, offset@76, copy@84, cur_protection@88,
        // max_protection@92, inheritance@96.
        4811 => {
            let (flags, cur, max) = (w(72)?, w(88)?, w(92)?);
            // Of an entry noted here, which has execute; of any other object the host is asked for what the guest asks, and
            // what it gives (less than asked, where the protections are masks) is in its own answers.
            let mut kept = Kept::default();
            // (With VM_FLAGS_RESILIENT_CODESIGN the kernel refuses execute.)
            let noted = r.entries.contains(&w(28)?);
            if noted && flags & VM_FLAGS_RESILIENT_CODESIGN == 0 {
                edit(88, cur, without_execute(cur));
                edit(92, max, without_execute(max));
                // (The kernel cuts the current protection down to the maximum.)
                kept = Kept { exec: cur & max & EXECUTE != 0, max: if max & EXECUTE != 0 { Max::HostAndExecute } else { Max::Host } };
            } else if !noted {
                edit(88, cur, readable(cur));
                edit(92, max, if cur & EXECUTE != 0 { max | READ } else { max });
            }
            Asks::Map { len: taken(q(76)?, q(56)?, flags).1, kept }
        }
        // src_task@28, NDR@40, target_address@48, size@56, mask@64, flags@72, src_address@76, copy@84, then remap_new's
        // cur_protection@88 and max_protection@92.
        4813 | 4821 => {
            // (The kernel gives every remap_new VM_FLAGS_RETURN_DATA_ADDR.)
            let flags = if id == 4821 { w(72)? | VM_FLAGS_RETURN_DATA_ADDR } else { w(72)? };
            let (from, len) = taken(q(76)?, q(56)?, flags);
            // (With VM_FLAGS_RESILIENT_CODESIGN the kernel makes the mapping, and its answer, read only.)
            let read_only = flags & VM_FLAGS_RESILIENT_CODESIGN != 0;
            let mut source = vec![Piece { at: 0, end: len, kept: Kept::default() }];
            if w(28)? == me {
                source = r.ranges.pieces(from, from.saturating_add(len));
                for p in &mut source {
                    (p.at, p.end) = (p.at - from, p.end - from);
                }
            }
            let mut new = if id == 4821 {
                let (cur, max) = (w(88)?, w(92)?);
                let mut kept = Kept { exec: cur & EXECUTE != 0, max: Max::Host };
                // (A request the host refuses as a Mac does goes to it as it is: write and execute at once, or more than the
                // maximum asked for.)
                if cur & WRITE == 0 && cur & !max == 0 && max & EXECUTE != 0 {
                    let taken_off = taken_off(&source);
                    // (Of memory that cannot be executed now a copy may be asked, of which nothing of the source's current
                    // protection is required, and nothing shared, which the host refuses as a Mac does.)
                    if cur & EXECUTE == 0 || all_exec(&source) || taken_off && w(84)? != 0 {
                        let host_max = if taken_off { max & !EXECUTE } else { max };
                        edit(88, cur, without_execute(cur));
                        edit(92, max, host_max | without_execute(cur) & READ);
                        if taken_off {
                            kept.max = Max::HostAndExecute;
                        }
                    }
                }
                Some(kept)
            } else {
                None
            };
            if read_only {
                (new, source) = (None, Vec::new());
            }
            Asks::Remap { len, source, new }
        }
        // parent_handle@28, NDR@40, size@48, offset@56, permission@64. Not a request for a new object
        // (MAP_MEM_NAMED_CREATE) or for a change of an entry's caching (MAP_MEM_ONLY), which take nothing from an address.
        4817 => {
            const MAP_MEM_ONLY: u32 = 0x0001_0000;
            const MAP_MEM_NAMED_CREATE: u32 = 0x0002_0000;
            let (parent, permission) = (w(28)?, w(64)?);
            let (from, end) = span(q(56)?, q(48)?);
            let runs = if parent == 0 { all_exec(&r.ranges.pieces(from, end)) } else { r.entries.contains(&parent) };
            if permission & EXECUTE == 0 || permission & (MAP_MEM_ONLY | MAP_MEM_NAMED_CREATE) != 0 || !runs {
                return None;
            }
            edit(64, permission, without_execute(permission));
            Asks::Entry
        }
        _ => return None,
    };
    Some(Request { id, asks, edits })
}

/// Whether execute was taken off the host's maximum of some of `pieces`, and no other is known to lack it for itself. (One
/// whose maximum is the host's to know counts as allowing execute, though it may not: a request for execute over both then
/// succeeds in part where a Mac refuses it.)
fn taken_off(pieces: &[Piece]) -> bool {
    pieces.iter().any(|p| p.kept.max == Max::HostAndExecute) && !pieces.iter().any(|p| matches!(p.kept.max, Max::Is(m) if m & EXECUTE == 0))
}

fn all_exec(pieces: &[Piece]) -> bool {
    !pieces.is_empty() && pieces.iter().all(|p| p.kept.exec)
}

impl Request {
    /// Whether the message `reply` is the answer to it.
    pub(crate) fn is_answered_by(&self, reply: &[u8]) -> bool {
        u32_at(reply, 20) == Some(self.id + 100)
    }
}

/// `reply` is the answer to `request`: record what that did, and make the answer the guest's. Whether it changed. (What a
/// request did is known by its answer alone: one never received is not recorded.)
pub(crate) fn settle(request: &Request, reply: &mut [u8]) -> bool {
    settle_in(&mut RECORD.lock().unwrap(), request, reply)
}

fn settle_in(r: &mut Record, request: &Request, b: &mut [u8]) -> bool {
    const COMPLEX: u32 = 0x8000_0000;
    let answered = request.is_answered_by(b);
    let complex = u32_at(b, 0).is_some_and(|w| w & COMPLEX != 0);
    // A simple reply's RetCode@32.
    let done = answered && !complex && u32_at(b, 32) == Some(0);
    // Where a map or remap put it: address@36.
    let placed = u64_at(b, 36).filter(|_| done).map(|a| a & !(PAGE - 1));
    match &request.asks {
        // address@36, size@44, nesting_depth@52, infoCnt@56, info@60: protection, max_protection, inheritance, offset.
        Asks::Region { at, flavor: None } => done && region(&r.ranges, *at, b, 36, 44, Some(60), Some(64), Some(72)),
        // object_name@28, NDR@40, address@48, size@56, infoCnt@64, info@68.
        Asks::Region { at, flavor: Some(flavor) } => {
            let (cur, max, offset) = match flavor {
                // VM_REGION_BASIC_INFO_64, and VM_REGION_BASIC_INFO, which the kernel answers as that: protection,
                // max_protection, inheritance, shared, reserved, offset.
                9 | 10 => (Some(68), Some(72), Some(88)),
                // VM_REGION_EXTENDED_INFO, and the older one: protection.
                11 | 13 => (Some(68), None, None),
                // VM_REGION_TOP_INFO: none.
                _ => (None, None, None),
            };
            answered && complex && region(&r.ranges, *at, b, 48, 56, cur, max, offset)
        }
        Asks::Protect { at, len, max, prot } => {
            if done {
                let (at, end) = span(*at, *len);
                r.ranges.change(at, end, |k| if *max { k.limited(*prot) } else { k.given(*prot) });
            }
            false
        }
        Asks::Unmap { at, len } => {
            if done {
                let (at, end) = span(*at, *len);
                r.take(at, end);
            }
            false
        }
        Asks::Map { len, kept } => {
            if let Some(at) = placed {
                r.put(at, at.saturating_add(*len), *kept);
            }
            false
        }
        // address@36, cur_protection@44, max_protection@48.
        Asks::Remap { len, source, new } => {
            let Some(at) = placed else { return false };
            r.put(at, at.saturating_add(*len), new.unwrap_or_default());
            if new.is_none() {
                for p in source {
                    r.ranges.put(at.saturating_add(p.at), at.saturating_add(p.end), p.kept);
                }
            }
            let (Some(cur), Some(max)) = (u32_at(b, 44).filter(|_| done), u32_at(b, 48)) else { return false };
            // What the whole of the range allows.
            let exec = new.map_or_else(|| all_exec(source), |k| k.exec);
            let of_source = || {
                let and = source.iter().fold(ALL, |m, p| if let Max::Is(own) = p.kept.max { m & own } else { m });
                // (Not where a part is the host's own to know: its maximum may be what lacks execute.)
                let known = taken_off(source) && source.iter().all(|p| p.kept.max != Max::Host);
                Max::Is(if known { max | EXECUTE } else { max } & and)
            };
            let now = Kept { exec, max: new.map_or_else(of_source, |k| k.max) }.answer(cur, max);
            set_u32(b, 44, now.0);
            set_u32(b, 48, now.1);
            now != (cur, max)
        }
        // object_handle@28.
        Asks::Entry => {
            if let Some(name) = u32_at(b, 28).filter(|_| answered && complex) {
                r.entries.insert(name);
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const X: Kept = Kept { exec: true, max: Max::Host };
    const NOTHING: Kept = Kept { exec: false, max: Max::Host };
    const ME: u32 = 0x203;

    fn record(ranges: &[(u64, u64, Kept)]) -> Record {
        let mut r = Record::new();
        for &(at, end, kept) in ranges {
            r.ranges.put(at, end, kept);
        }
        r
    }

    fn listed(r: &Record) -> Vec<(u64, u64, Kept)> {
        r.ranges.0.iter().map(|(&s, &(e, k))| (s, e, k)).collect()
    }

    /// Bytes with 32-bit words (`w`) and 64-bit ones (`q`) at the offsets named.
    fn bytes(len: usize, w: &[(usize, u32)], q: &[(usize, u64)]) -> Vec<u8> {
        let mut b = vec![0u8; len];
        w.iter().for_each(|&(o, v)| set_u32(&mut b, o, v));
        q.iter().for_each(|&(o, v)| set_u64(&mut b, o, v));
        b
    }

    /// The host's memory as it is told here: its regions (start, end, offset into the object), what was asked about and what was
    /// freed.
    #[derive(Default)]
    struct Memory {
        regions: std::cell::RefCell<Vec<(u64, u64, u64)>>,
        asked: std::cell::Cell<usize>,
        freed: std::cell::RefCell<Vec<(u64, u64)>>,
        refuses: bool,
    }

    impl Host for Memory {
        fn region(&self, at: u64) -> Option<(u64, u64, u64)> {
            self.asked.set(self.asked.get() + 1);
            self.regions.borrow().iter().find(|r| r.1 > at).copied()
        }

        fn free(&self, at: u64, len: u64) -> bool {
            self.freed.borrow_mut().push((at, len));
            self.regions.borrow_mut().retain(|r| self.refuses || (r.0, r.1) != (at, at + len));
            !self.refuses
        }
    }

    fn memory(regions: &[(u64, u64, u64)]) -> Memory {
        Memory { regions: regions.to_vec().into(), ..Memory::default() }
    }

    /// What of an allocation is left when the first `asked` bytes of it went unseen, and the allocation itself.
    fn gone(at: u64, asked: u64) -> (u64, u64, u64) {
        (at + asked, at + 0x4000, asked)
    }

    fn whole(at: u64) -> (u64, u64, u64) {
        (at, at + 0x4000, 0)
    }

    /// An allocation in the arena: `asked` bytes of a guest page.
    fn allocate(r: &mut Record, at: u64, asked: u64, m: &Memory) {
        r.give(at, at + asked, at + 0x4000, true, NOTHING, m);
    }

    /// Rests in the arena, by their start and end.
    fn rests(all: &[(u64, u64)]) -> BTreeMap<u64, Rest> {
        all.iter().map(|&(from, to)| (from, Rest { to, arena: true })).collect()
    }

    /// A rest whose allocation is gone is freed with the next allocation when it is the latest, and else in its turn; at each, no
    /// more than three are looked at, and by allocations that find no new rest one in QUIET. One whose allocation is there stays.
    #[test]
    fn a_rest_left_behind_is_given_back_with_a_later_allocation() {
        let mut r = Record::new();
        let m = memory(&[whole(0x10000), whole(0x20000)]);
        allocate(&mut r, 0x10000, 0x1000, &m);
        assert_eq!(m.asked.get(), 0, "nothing to look at");
        allocate(&mut r, 0x20000, 0x3000, &m);
        assert_eq!((m.asked.get(), m.freed.borrow().len()), (1, 0), "its allocation is there");
        // Six, and the turn at the first again: the third and fourth are next in turn, the last is the latest.
        let mut r = Record::new();
        let m = memory(&(1..=6).map(|i| whole(i << 16)).collect::<Vec<_>>());
        (1..=6).for_each(|i| allocate(&mut r, i << 16, 0x3000, &m));
        r.looked = 0x23000;
        *m.regions.borrow_mut() = (1..=6).map(|i| if i < 6 { whole(i << 16) } else { gone(i << 16, 0x3000) }).collect();
        allocate(&mut r, 0x70000, 0x4000, &m);
        assert_eq!(*m.freed.borrow(), [(0x63000, 0x1000)], "the latest, with the next allocation, out of its turn");
        assert_eq!((r.rests.len(), r.looked), (5, 0x43000), "and two in turn");

        // Twenty, of which all but the third are gone: none is the latest but the last.
        let mut r = Record::new();
        let at = |i: u64| 0x10_0000 + i * 0x4000;
        let m = memory(&(0..20).map(|i| whole(at(i))).collect::<Vec<_>>());
        (0..20).for_each(|i| allocate(&mut r, at(i), 0x2000, &m));
        *m.regions.borrow_mut() = (0..20).map(|i| if i == 2 { whole(at(i)) } else { gone(at(i), 0x2000) }).collect();
        let before = m.asked.get();
        for i in 20..20 + 20 * u64::from(QUIET) {
            let (asked, freed) = (m.asked.get(), m.freed.borrow().len());
            m.regions.borrow_mut().push(whole(at(i)));
            allocate(&mut r, at(i), 0x4000, &m);
            assert!(m.asked.get() - asked <= if i == 20 { 3 } else { 1 } && m.freed.borrow().len() - freed <= 3, "allocation {i}");
        }
        assert!(m.asked.get() - before <= 3 + 20, "{} questions by allocations that bring no rest", m.asked.get() - before);
        let mut freed = m.freed.borrow().clone();
        freed.sort();
        assert_eq!(freed, (0..20).filter(|&i| i != 2).map(|i| (at(i) + 0x2000, 0x2000)).collect::<Vec<_>>());
        assert_eq!(r.rests.keys().copied().collect::<Vec<_>>(), [at(2) + 0x2000], "the one whose allocation is there");
    }

    /// A program that fills its next buffer, or its next two, before it sends the last one keeps none of what it sent, whether
    /// others with a rest stay (as many of what was sent as of those may wait their turn) or not. By one step of the turn an
    /// allocation it kept every one: each new rest comes after all others, so the turn was always at the newest.
    #[test]
    fn what_is_sent_while_the_next_is_there_is_given_back_too() {
        for (in_flight, others, sends) in [(2, 0, 2000), (3, 0, 2000), (2, 1000, 5000), (3, 1000, 5000)] {
            let (mut r, m) = (Record::new(), memory(&[]));
            let at = |i: usize| 0x100_0000_0000 + i as u64 * 0x4000;
            let more = |r: &mut Record, i: usize| {
                let asked = m.asked.get();
                m.regions.borrow_mut().push(whole(at(i)));
                allocate(r, at(i), 0x1000, &m);
                assert!(m.asked.get() - asked <= 3, "{in_flight}, {others}: allocation {i}");
            };
            (0..others).for_each(|i| more(&mut r, i));
            for i in others..others + sends {
                more(&mut r, i);
                if i + 1 >= others + in_flight {
                    let sent = at(i + 1 - in_flight);
                    let mut now = m.regions.borrow_mut();
                    let of_it = now.iter_mut().rfind(|r| r.0 == sent).unwrap();
                    *of_it = gone(sent, 0x1000);
                }
                let left = r.rests.len() - others.min(i + 1);
                assert!(left <= others + 2 * in_flight, "{in_flight} in flight, {others} others there: {left} rests after {i} allocations");
            }
            assert!(m.freed.borrow().iter().all(|&(from, len)| from >= at(others) && len == 0x3000), "{in_flight}, {others}: nothing of the others");
        }
    }

    /// An allocation whose rest went with an ordinary free costs the ones after it nothing, but for one in QUIET, whether others
    /// are there or not; so do those of whole guest pages, though the last rest be of one that stays; and none asks anything where
    /// there is no rest.
    #[test]
    fn allocations_that_leave_no_rest_ask_little() {
        for (others, asked) in [(0, 0x1000), (100, 0x1000), (0, 0x4000), (100, 0x4000)] {
            let (mut r, m) = (Record::new(), memory(&[]));
            let at = |i: u64| 0x100_0000_0000 + i * 0x4000;
            for i in 0..others {
                m.regions.borrow_mut().push(whole(at(i)));
                allocate(&mut r, at(i), 0x1000, &m);
            }
            allocate(&mut r, at(others), 0x4000, &m);
            let before = m.asked.get();
            for i in others + 1..others + 1 + 10 * u64::from(QUIET) {
                allocate(&mut r, at(i), asked, &m);
                r.take(at(i), at(i) + 0x4000);
            }
            assert_eq!(m.asked.get() - before, if others == 0 { 0 } else { 10 }, "{others} others there, of {asked:#x}");
        }
    }

    /// Outside the arena nothing is freed with a later allocation: where the page before a rest is gone, other memory may be at
    /// the rest's place that begins exactly there, somewhere in its own object, and is another's, whole. The rest is forgotten,
    /// not what is recorded of the memory there. While its allocation is there, a free takes it as in the arena.
    #[test]
    fn outside_the_arena_a_rest_is_forgotten_and_nothing_is_freed_late() {
        const FROM: u64 = 0x11000;
        for (there, freed_in_the_arena) in [((FROM, 0x14000, 0x1000), 1), ((FROM, 0x14000, 0x6000), 1), ((FROM, 0x20000, 0x6000), 1), ((FROM, 0x14000, 0), 0), (whole(0x20000), 0)] {
            for arena in [true, false] {
                let (mut r, m) = (Record::new(), memory(&[whole(0x10000)]));
                r.give(0x10000, FROM, 0x14000, arena, X, &m);
                assert_eq!(r.end_of_free(0x10000, FROM, &m), 0x14000, "with its last page, arena {arena}");
                allocate(&mut r, 0x30000, 0x4000, &m);
                assert_eq!((r.rests.len(), m.freed.borrow().len()), (1, 0), "while its allocation is there, arena {arena}");
                *m.regions.borrow_mut() = vec![there];
                r.quiet = QUIET - 1; // (Its turn.)
                allocate(&mut r, 0x34000, 0x4000, &m);
                assert_eq!(m.freed.borrow().len(), if arena { freed_in_the_arena } else { 0 }, "{there:x?}, arena {arena}");
                assert_eq!(r.rests, BTreeMap::new(), "{there:x?}, arena {arena}");
                assert_eq!(r.ranges.pieces(FROM, 0x14000)[0].kept.exec, !arena, "what is recorded there, arena {arena}");
            }
        }
    }

    /// A rest that went itself, unseen, is forgotten and nothing freed for it; one the host does not free stays recorded.
    #[test]
    fn a_rest_is_freed_only_while_it_is_there_and_kept_until_it_is_freed() {
        for (regions, refuses, freed, kept) in [
            (vec![whole(0x20000)], false, 0, 0),
            (vec![], false, 0, 0),
            (vec![gone(0x10000, 0x1000)], true, 1, 1),
            (vec![gone(0x10000, 0x1000)], false, 1, 0),
        ] {
            let mut r = Record::new();
            allocate(&mut r, 0x10000, 0x1000, &memory(&[]));
            let m = Memory { refuses, ..memory(&regions) };
            allocate(&mut r, 0x20000, 0x4000, &m);
            assert_eq!((m.freed.borrow().len(), r.rests.len()), (freed, kept), "{regions:x?}");
        }
    }

    /// Memory that came to be where a rest was, unseen, is not freed for it, not late and not with the page before it: its
    /// object begins there, or it ends sooner; and where nothing is, none is asked for.
    #[test]
    fn other_memory_where_a_rest_was_is_left_alone() {
        const FROM: u64 = 0x11000;
        // What is at the rest's place: the one region of the allocation; the rest alone; other memory, that starts or ends there.
        let (one, alone, starts, ends) = ((0x10000, 0x14000, 0), (FROM, 0x14000, 0x1000), (FROM, 0x14000, 0), (0xf000, 0x13000, 0));
        for (what, end, late) in [(one, 0x14000, 0), (alone, 0x14000, 1), (starts, FROM, 0), (ends, FROM, 0), (whole(0x20000), FROM, 0)] {
            let mut r = Record::new();
            r.give(0x10000, FROM, 0x14000, true, X, &memory(&[]));
            let m = memory(&[what]);
            assert_eq!(r.end_of_free(0x10000, FROM, &m), end, "with the page before it: {what:x?}");
            allocate(&mut r, 0x20000, 0x4000, &m);
            assert_eq!(m.freed.borrow().len(), late, "late: {what:x?}");
            assert_eq!(r.rests.len(), usize::from(what == one || what == ends), "{what:x?}");
        }
    }

    /// A free of no bytes, wherever in a rest or beside it, forgets nothing.
    #[test]
    fn a_free_of_no_bytes_leaves_the_rest_around_it() {
        for at in [0x10000, 0x11000, 0x11800, 0x12000, 0x13fff, 0x14000] {
            let mut r = Record::new();
            allocate(&mut r, 0x10000, 0x1000, &memory(&[]));
            let (from, end) = span(at, 0);
            r.take(from, end);
            assert_eq!(r.end_of_free(0x10000, 0x11000, &memory(&[whole(0x10000)])), 0x14000, "{at:#x}");
        }
    }

    /// A free ends where it was asked to, but with the last page an allocation asked for goes the rest of its guest page, and
    /// that once: another mapping there later is not of it.
    #[test]
    fn a_free_takes_the_rest_of_a_guest_page_only_with_the_last_page_asked_for() {
        // Asked for two host pages of a guest page at 0x10000, five at 0x14000 (so two guest pages), a whole one at 0x1c000.
        let mut r = Record::new();
        let m = memory(&[(0x10000, 0x14000, 0), (0x14000, 0x1c000, 0)]);
        r.rests = rests(&[(0x12000, 0x14000), (0x19000, 0x1c000)]);
        for (at, end, to) in [
            (0x11000, 0x12000, 0x14000),
            (0x10000, 0x12000, 0x14000),
            (0x10000, 0x13000, 0x14000),
            (0x10000, 0x14000, 0x14000),
            (0x10000, 0x11000, 0x11000),
            (0x14000, 0x15000, 0x15000),
            (0x15000, 0x18000, 0x18000),
            (0x18000, 0x19000, 0x1c000),
            (0x10000, 0x19000, 0x1c000),
            (0x12000, 0x13000, 0x13000),
            (0x1c000, 0x1d000, 0x1d000),
            (0x20000, 0x21000, 0x21000),
        ] {
            assert_eq!(r.end_of_free(at, end, &m), to, "{at:#x} to {end:#x}");
        }
        r.take(0x11000, 0x14000);
        assert_eq!(r.rests, rests(&[(0x19000, 0x1c000)]), "freed");
        assert_eq!(r.end_of_free(0x11000, 0x12000, &m), 0x12000, "a second free of it");
        r.take(0x15000, 0x18000);
        assert_eq!(r.rests.len(), 1, "a part freed beside it");
        r.put(0x1a000, 0x1b000, X);
        assert_eq!(r.rests, BTreeMap::new(), "something else mapped in it");
        r.rests = rests(&[(0x12000, 0x14000), (0x16000, 0x18000), (0x19000, 0x1c000)]);
        r.take(0x13000, 0x17000);
        assert_eq!(r.rests, rests(&[(0x19000, 0x1c000)]), "both that a free touches");
    }

    /// The same through what the system calls use: the length the host is asked for, whole or as the guest said it, and what
    /// is recorded only once the host has done it.
    #[test]
    fn the_host_is_asked_to_free_what_was_given_with_what_was_asked_for() {
        // (Addresses no other test, and no memory of this process, has.)
        const AT: u64 = 0x5_5000_0000;
        let m = memory(&[(AT, AT + 0x4000, 0)]);
        let ask = |at: u64, len: u64, done: bool| {
            let mut asked = 0;
            unmap(at, len, &m, |l| asked = l, |()| done);
            asked
        };
        allocated(AT, 0x1800, 0x4000, true, false, &m);
        assert_eq!(ask(AT, 0x1000, true), 0x1000, "its first page");
        assert_eq!(ask(AT + 0x1000, 0x800, false), 0x3000, "its last one, refused");
        assert_eq!(ask(AT + 0x1000, 0x800, true), 0x3000, "its last one");
        assert_eq!(ask(AT + 0x1000, 0x800, true), 0x800, "again");
        allocated(AT, 0x4000, 0x4000, true, false, &m);
        assert_eq!(ask(AT, 0x3001, true), 0x3001, "all of it was asked for");
        for over in [|| mapped(AT + 0x2000, 0x1000, false), || segment(AT + 0x3000, 0x1000, READ, READ), || allocated(AT, 0x4000, 0x4000, true, false, &memory(&[]))] {
            allocated(AT, 1, 0x4000, true, false, &m);
            over();
            assert_eq!(ask(AT, 1, true), 1, "something else is there now");
        }
        for (id, request, reply) in [(4800, Asks::Map { len: 0x1000, kept: NOTHING }, AT + 0x1000), (4801, Asks::Unmap { at: AT + 0x1000, len: 0x3000 }, 0)] {
            allocated(AT, 1, 0x4000, true, false, &m);
            let b = &mut bytes(44, &[(20, id + 100)], &[(36, reply)]);
            settle(&Request { id, asks: request, edits: Vec::new() }, b);
            assert_eq!(ask(AT, 1, true), 1, "message {id}");
        }
    }

    #[test]
    fn a_range_put_over_others_replaces_what_it_covers_and_joins_its_like() {
        let ro = Kept { exec: false, max: Max::Is(1) };
        let mut r = record(&[(0x1000, 0x9000, X), (0x9000, 0xb000, ro)]);
        r.ranges.put(0x3000, 0x5000, NOTHING);
        assert_eq!(listed(&r), [(0x1000, 0x3000, X), (0x5000, 0x9000, X), (0x9000, 0xb000, ro)]);
        r.ranges.put(0x3000, 0x5000, X);
        assert_eq!(listed(&r), [(0x1000, 0x9000, X), (0x9000, 0xb000, ro)], "joined on both sides");
        r.ranges.put(0x8000, 0xa000, X);
        assert_eq!(listed(&r), [(0x1000, 0xa000, X), (0xa000, 0xb000, ro)]);
        let gone = r.ranges.take(0x2000, 0x10000);
        assert_eq!(gone, [Piece { at: 0x2000, end: 0xa000, kept: X }, Piece { at: 0xa000, end: 0xb000, kept: ro }]);
        assert_eq!(listed(&r), [(0x1000, 0x2000, X)]);
        for (at, end) in [(0x1800, 0x1800), (0x3000, 0x2000)] {
            r.ranges.put(at, end, X);
            assert_eq!(listed(&r), [(0x1000, 0x2000, X)], "an empty range is none");
        }
        let all = r.ranges.pieces(0, 0x3000);
        assert_eq!(all, [Piece { at: 0, end: 0x1000, kept: NOTHING }, Piece { at: 0x1000, end: 0x2000, kept: X }, Piece { at: 0x2000, end: 0x3000, kept: NOTHING }]);
        assert_eq!(r.ranges.pieces(0x1400, 0x1800), [Piece { at: 0x1400, end: 0x1800, kept: X }], "within one");
    }

    #[test]
    fn a_change_of_protection_keeps_each_parts_own_maximum() {
        let text = Kept { exec: true, max: Max::Is(5) };
        let mut r = record(&[(0x1000, 0x3000, text), (0x3000, 0x4000, X)]);
        r.ranges.change(0x2000, 0x6000, |k| k.given(READ));
        assert_eq!(listed(&r), [(0x1000, 0x2000, text), (0x2000, 0x3000, Kept { exec: false, max: Max::Is(5) })]);
        r.ranges.change(0x2000, 0x6000, |k| k.given(READ | EXECUTE));
        assert_eq!(listed(&r), [(0x1000, 0x3000, text), (0x3000, 0x6000, X)]);
        assert_eq!(text.given(READ | WRITE), Kept { exec: false, max: Max::Is(7) }, "the host let it: its maximum has it");
        assert_eq!((text.limited(READ), X.limited(READ), X.limited(5)), (Kept { exec: false, max: Max::Is(1) }, NOTHING, X));
        assert_eq!(text.given(READ | WRITE | 0x10), Kept { exec: false, max: Max::Is(3) }, "VM_PROT_COPY");
        // No bytes are no page, wherever they are.
        assert_eq!((span(0x1234, 0), span(0x1234, 1)), ((0x1234, 0x1234), (0x1000, 0x2000)));
    }

    /// A mach_vm_region or region_recurse reply about [at, at + size), with the protections and offset the host has.
    fn region_reply(id: u32, at: u64, size: u64, cur: u32, max: u32, offset: u64) -> Vec<u8> {
        if id == 4815 {
            bytes(136, &[(0, 0x1200), (4, 136), (20, 4915), (56, 19), (60, cur), (64, max)], &[(36, at), (44, size), (72, offset)])
        } else {
            bytes(104, &[(0, 0x8000_1200), (4, 104), (20, 4916), (24, 1), (64, 9), (68, cur), (72, max)], &[(48, at), (56, size), (88, offset)])
        }
    }

    fn ask_region(r: &mut Record, id: u32, asked: u64, flavor: u32, reply: &mut [u8]) -> bool {
        let request = read_request(r, id, &bytes(48, &[(20, id), (40, flavor)], &[(32, asked)]), ME).expect("a question");
        assert!(request.edits.is_empty());
        settle_in(r, &request, reply)
    }

    /// The host's one region 0x10000..0x20000 (read only) is three to a guest that may execute its middle.
    #[test]
    fn a_region_is_told_with_the_guests_protection_and_ends_where_that_does() {
        let mut r = record(&[(0x14000, 0x18000, Kept { exec: true, max: Max::Is(5) })]);
        for (id, flavor) in [(4815, 0), (4816, 9)] {
            let (at, size, cur, max, offset) = if id == 4815 { (36, 44, 60, 64, 72) } else { (48, 56, 68, 72, 88) };
            for (asked, want) in [(0x14000, (0x14000, 0x4000, 5, 5, 0x24000)), (0x17fff, (0x14000, 0x4000, 5, 5, 0x24000)), (0x10000, (0x10000, 0x4000, 1, 7, 0x20000)),
                (0x0, (0x10000, 0x4000, 1, 7, 0x20000)), (0x18000, (0x18000, 0x8000, 1, 7, 0x28000))] {
                let mut b = region_reply(id, 0x10000, 0x10000, 1, 7, 0x20000);
                assert!(ask_region(&mut r, id, asked, flavor, &mut b), "{id} {asked:#x}");
                let got = (u64_at(&b, at).unwrap(), u64_at(&b, size).unwrap(), u32_at(&b, cur).unwrap(), u32_at(&b, max).unwrap(), u64_at(&b, offset).unwrap());
                assert_eq!(got, want, "{id} {asked:#x}");
            }
            // Control: a region with nothing recorded is the host's, byte for byte.
            let host = region_reply(id, 0x40000, 0x4000, 3, 7, 0);
            let mut b = host.clone();
            assert!(!ask_region(&mut r, id, 0x40000, flavor, &mut b) && b == host, "{id}");
        }
        // The other flavors: the older name of the same, the protection alone, and none.
        for (flavor, cur, max, offset) in [(10, 5, 5, 0x24000), (13, 5, 7, 0x20000), (12, 1, 7, 0x20000)] {
            let mut b = region_reply(4816, 0x10000, 0x10000, 1, 7, 0x20000);
            assert!(ask_region(&mut r, 4816, 0x14000, flavor, &mut b));
            assert_eq!((u64_at(&b, 48), u64_at(&b, 56), u32_at(&b, 68), u32_at(&b, 72), u64_at(&b, 88)), (Some(0x14000), Some(0x4000), Some(cur), Some(max), Some(offset)), "{flavor}");
        }
        // An error, which is a simple reply, and a reply cut short by the guest's buffer.
        for id in [4815, 4816] {
            for host in [bytes(36, &[(4, 36), (20, id + 100), (32, 1)], &[]), region_reply(id, 0x10000, 0x10000, 1, 7, 0)[..50].to_vec()] {
                let mut b = host.clone();
                assert!(!ask_region(&mut r, id, 0x14000, 9, &mut b) && b == host, "{id}");
            }
        }
        let mut info = bytes(96, &[(0, 1), (4, 7)], &[(16, 0x20000), (80, 0x10000), (88, 0x10000)]);
        assert!(region(&r.ranges, 0x14000, &mut info, 80, 88, Some(0), Some(4), Some(16)));
        assert_eq!(info, bytes(96, &[(0, 5), (4, 5)], &[(16, 0x24000), (80, 0x14000), (88, 0x4000)]), "proc_regioninfo");
    }

    /// A remap (4813, or 4821 with the protections asked) of [from, from + size) in the task `task`.
    fn remap(id: u32, task: u32, from: u64, size: u64, flags: u32, at: u64, prots: (u32, u32)) -> Vec<u8> {
        bytes(100, &[(20, id), (28, task), (72, flags), (88, prots.0), (92, prots.1)], &[(48, at), (56, size), (76, from)])
    }

    fn remap_reply(id: u32, ret: u32, at: u64, cur: u32, max: u32) -> Vec<u8> {
        bytes(52, &[(4, 52), (20, id + 100), (32, ret), (44, cur), (48, max)], &[(36, at)])
    }

    #[test]
    fn a_remap_has_the_protection_of_its_source() {
        let text = Kept { exec: true, max: Max::Is(5) };
        let mut r = record(&[(0x10000, 0x18000, text)]);
        let go = |r: &mut Record, from, size, flags, reply: &mut [u8]| {
            let q = read_request(r, 4813, &remap(4813, ME, from, size, flags, 0x90000, (0, 0)), ME).unwrap();
            assert!(q.edits.is_empty());
            settle_in(r, &q, reply)
        };
        let mut b = remap_reply(4813, 0, 0x50000, 1, 7);
        assert!(go(&mut r, 0x10000, 0x8000, 1, &mut b));
        assert_eq!((u32_at(&b, 44), u32_at(&b, 48)), (Some(5), Some(5)), "as libffi's trampolines");
        assert_eq!(listed(&r), [(0x10000, 0x18000, text), (0x50000, 0x58000, text)]);
        // Part of the source cannot be executed: nor can the whole; but the part that can be is as its source.
        let mut b = remap_reply(4813, 0, 0x60000, 1, 7);
        assert!(go(&mut r, 0x14000, 0x8000, 1, &mut b));
        assert_eq!((u32_at(&b, 44), u32_at(&b, 48)), (Some(1), Some(5)));
        assert_eq!(r.ranges.pieces(0x60000, 0x68000), [Piece { at: 0x60000, end: 0x64000, kept: text }, Piece { at: 0x64000, end: 0x68000, kept: NOTHING }]);
        // From inside a page: the page's start and the size rounded, or every page touched with VM_FLAGS_RETURN_DATA_ADDR.
        for (flags, end) in [(1, 0x71000), (1 | 0x0010_0000, 0x72000)] {
            r.ranges.take(0x70000, 0x80000);
            assert!(go(&mut r, 0x10ff0, 0x20, flags, &mut remap_reply(4813, 0, 0x70ff0, 1, 7)));
            assert_eq!(r.ranges.pieces(0x70000, 0x80000)[0], Piece { at: 0x70000, end, kept: text }, "{flags:#x}");
        }
        // Over memory that could be executed, from memory that cannot be: it no longer can be.
        let mut b = remap_reply(4813, 0, 0x50000, 3, 7);
        assert!(!go(&mut r, 0x20000, 0x8000, 0x4000, &mut b));
        assert_eq!((u32_at(&b, 44), u32_at(&b, 48)), (Some(3), Some(7)), "control: the host's answer");
        assert_eq!(r.ranges.pieces(0x50000, 0x58000), [Piece { at: 0x50000, end: 0x58000, kept: NOTHING }]);
        // Refused, or answered by something else: nothing is recorded.
        let before = listed(&r);
        assert!(!go(&mut r, 0x10000, 0x8000, 0, &mut remap_reply(4813, 3, 0x90000, 1, 7)));
        assert!(!go(&mut r, 0x10000, 0x8000, 0, &mut remap_reply(4811, 0, 0x90000, 1, 7)));
        assert_eq!(listed(&r), before);
        // VM_FLAGS_RESILIENT_CODESIGN: read only, to the kernel and so to the guest.
        let mut b = remap_reply(4813, 0, 0xb0000, 1, 1);
        assert!(!go(&mut r, 0x10000, 0x8000, 0x21, &mut b));
        assert_eq!(r.ranges.pieces(0xb0000, 0xb8000), [Piece { at: 0xb0000, end: 0xb8000, kept: NOTHING }]);
        // Another task's memory is not this record's.
        let q = read_request(&r, 4813, &remap(4813, ME + 1, 0x10000, 0x8000, 1, 0, (0, 0)), ME).unwrap();
        assert!(!settle_in(&mut r, &q, &mut remap_reply(4813, 0, 0xa0000, 1, 7)));
    }

    #[test]
    fn a_remap_new_may_ask_execute_of_a_source_that_has_it() {
        let mut r = record(&[(0x10000, 0x18000, X)]);
        let ask = |r: &Record, from, cur| read_request(r, 4821, &remap(4821, ME, from, 0x8000, 1, 0, (cur, 5)), ME).unwrap();
        let q = ask(&r, 0x10000, 5);
        assert_eq!(q.edits, [(88, 5, 1)], "the host is asked for what it can give");
        let mut b = remap_reply(4821, 0, 0x50000, 1, 5);
        assert!(settle_in(&mut r, &q, &mut b));
        assert_eq!((u32_at(&b, 44), u32_at(&b, 48)), (Some(5), Some(5)));
        assert_eq!(listed(&r), [(0x10000, 0x18000, X), (0x50000, 0x58000, X)]);
        // Read only, of memory that can be executed: the target cannot be.
        let q = ask(&r, 0x10000, 1);
        assert!(q.edits.is_empty() && !settle_in(&mut r, &q, &mut remap_reply(4821, 0, 0x60000, 1, 5)));
        assert_eq!(listed(&r).len(), 2);
        // From inside a page: every page touched, whatever the flags say.
        let q = read_request(&r, 4821, &remap(4821, ME, 0x10ff0, 0x20, 1, 0, (5, 5)), ME).unwrap();
        settle_in(&mut r, &q, &mut remap_reply(4821, 0, 0x70ff0, 1, 5));
        assert_eq!(r.ranges.pieces(0x70000, 0x80000)[0], Piece { at: 0x70000, end: 0x72000, kept: X });
        assert!(read_request(&r, 4821, &remap(4821, ME, 0x17ff0, 0x20, 1, 0, (5, 5)), ME).unwrap().edits.is_empty(), "its second page cannot be executed");
        // Read only to the kernel (VM_FLAGS_RESILIENT_CODESIGN), of memory that has what is asked.
        let q = read_request(&r, 4821, &remap(4821, ME, 0x10000, 0x8000, 0x21, 0, (5, 5)), ME).unwrap();
        assert_eq!(q.edits, [(88, 5, 1)]);
        assert!(!settle_in(&mut r, &q, &mut remap_reply(4821, 0, 0xb0000, 1, 1)));
        assert_eq!(r.ranges.pieces(0xb0000, 0xb8000)[0].kept, NOTHING);
        // The host's to refuse: a source that cannot be executed, and write and execute at once.
        assert!(ask(&r, 0x14000, 5).edits.is_empty() && ask(&r, 0x10000, 7).edits.is_empty());
        // Execute alone: the host is asked for read, in the maximum too.
        let q = read_request(&r, 4821, &remap(4821, ME, 0x10000, 0x8000, 1, 0, (4, 4)), ME).unwrap();
        assert_eq!(q.edits, [(88, 4, 1), (92, 4, 5)]);
        // And more than the maximum asked for.
        assert!(read_request(&r, 4821, &remap(4821, ME, 0x10000, 0x8000, 1, 0, (5, 1)), ME).unwrap().edits.is_empty());
    }

    #[test]
    fn a_memory_entry_may_ask_execute_and_its_map_has_it() {
        let mut r = record(&[(0x10000, 0x18000, X)]);
        let entry = |r: &Record, parent, from, permission| read_request(r, 4817, &bytes(68, &[(20, 4817), (28, parent), (64, permission)], &[(48, 0x8000), (56, from)]), ME);
        let q = entry(&r, 0, 0x10000, 0x0040_0005).expect("one that needs help");
        assert_eq!(q.edits, [(64, 0x0040_0005, 0x0040_0001)]);
        let handle = |id: u32, name| bytes(56, &[(0, if id == 0 { 0x1200 } else { 0x8000_1200 }), (4, 56), (20, 4917), (24, 1), (28, name)], &[]);
        assert!(!settle_in(&mut r, &q, &mut handle(0, 0x99)), "an error: a simple reply");
        assert!(r.entries.is_empty());
        settle_in(&mut r, &q, &mut handle(1, 0x707));
        assert!(r.entries.contains(&0x707));
        assert!(entry(&r, 0x707, 0, 5).is_some_and(|q| q.edits == [(64, 5, 1)]), "an entry made from it");
        for (parent, from, permission) in [(0, 0x14000, 5), (0, 0x10000, 1), (0x808, 0x10000, 5), (0, 0x10000, 0x0002_0005), (0, 0x10000, 0x0001_0005)] {
            assert_eq!(entry(&r, parent, from, permission), None, "{parent:#x} {from:#x} {permission:#x}: the host's to answer");
        }
        // Mapped: from the entry noted, and from another, which the host is asked for as the guest asks.
        let taken_off = |exec| Kept { exec, max: Max::HostAndExecute };
        let map = |r: &Record, object, cur| read_request(r, 4811, &bytes(100, &[(20, 4811), (28, object), (72, 1), (88, cur), (92, 5)], &[(56, 0x8000)]), ME).unwrap();
        let q = map(&r, 0x707, 5);
        assert_eq!(q.edits, [(88, 5, 1), (92, 5, 1)]);
        settle_in(&mut r, &q, &mut remap_reply(4811, 0, 0x50000, 0, 0)[..44]);
        let q = map(&r, 0x808, 5);
        assert!(q.edits.is_empty());
        settle_in(&mut r, &q, &mut remap_reply(4811, 0, 0x60000, 0, 0)[..44]);
        assert_eq!(listed(&r)[1..], [(0x50000, 0x58000, taken_off(true))], "the host has what it gave of the other");
        // Mapped to be read only, it can be given execute later: the host, whose maximum lacks it, is not asked for it.
        let q = map(&r, 0x707, 1);
        assert_eq!(q.edits, [(92, 5, 1)]);
        settle_in(&mut r, &q, &mut remap_reply(4811, 0, 0x70000, 0, 0)[..44]);
        assert_eq!(r.ranges.pieces(0x70000, 0x78000)[0].kept, taken_off(false));
        assert_eq!(taken_off(false).answer(1, 1), (1, 5));
        assert_eq!((r.ranges.for_host(0x70000, 0x78000, 5), r.ranges.for_host(0x10000, 0x18000, 5)), (1, 5));
        let q = read_request(&r, 4802, &bytes(56, &[(20, 4802), (52, 5)], &[(32, 0x70000), (40, 0x8000)]), ME).unwrap();
        assert_eq!(q.edits, [(52, 5, 1)]);
        settle_in(&mut r, &q, &mut bytes(36, &[(4, 36), (20, 4902), (32, 0)], &[]));
        assert_eq!(r.ranges.pieces(0x70000, 0x78000)[0].kept, taken_off(true));
        // A copy of memory that is executable by its maximum only.
        let mut copy = remap(4821, ME, 0x74000, 0x4000, 1, 0, (5, 5));
        r.ranges.put(0x74000, 0x78000, taken_off(false));
        assert_eq!(read_request(&r, 4821, &copy, ME).unwrap().edits, [], "shared: the host's to refuse, as a Mac does");
        set_u32(&mut copy, 84, 1);
        assert_eq!(read_request(&r, 4821, &copy, ME).unwrap().edits, [(88, 5, 1), (92, 5, 1)]);
        r.ranges.put(0x74000, 0x78000, taken_off(true));
        // Execute alone, of the entry and of another object, and by a protect: memory that can be read.
        assert_eq!(map(&r, 0x707, 4).edits, [(88, 4, 1), (92, 5, 1)]);
        assert_eq!(map(&r, 0x808, 4).edits, [(88, 4, 5)]);
        // Read, with no maximum: the kernel's to answer.
        let q = read_request(&r, 4811, &bytes(100, &[(20, 4811), (28, 0x808), (72, 1), (88, 1), (92, 0)], &[(56, 0x8000)]), ME).unwrap();
        assert!(q.edits.is_empty(), "{:?}", q.edits);
        // Beside memory whose own maximum lacks execute, the whole is the host's to refuse.
        r.ranges.put(0x78000, 0x7c000, Kept { exec: false, max: Max::Is(1) });
        assert_eq!((r.ranges.for_host(0x70000, 0x7c000, 5), r.ranges.for_host(0x70000, 0x78000, 5)), (5, 1));
        r.ranges.take(0x78000, 0x7c000);
        assert!(entry(&r, 0, 0x10000, 4).is_some_and(|q| q.edits == [(64, 4, 1)]));
        for (at, max, want) in [(0x70000, 0, vec![(52, 4, 1)]), (0x10000, 0, vec![(52, 4, 5)]), (0x10000, 1, vec![(52, 4, 5)])] {
            let q = read_request(&r, 4802, &bytes(56, &[(20, 4802), (48, max), (52, 4)], &[(32, at), (40, 0x8000)]), ME).unwrap();
            assert_eq!(q.edits, want, "{at:#x} {max}");
        }
        // Read only to the kernel, which refuses execute with it.
        let q = read_request(&r, 4811, &bytes(100, &[(20, 4811), (28, 0x707), (72, 0x21), (88, 5), (92, 5)], &[(56, 0x8000)]), ME).unwrap();
        assert_eq!((q.edits, q.asks), (vec![], Asks::Map { len: 0x8000, kept: NOTHING }));
        // A maximum without execute takes it from the current protection.
        let q = read_request(&r, 4811, &bytes(100, &[(20, 4811), (28, 0x707), (72, 1), (88, 5), (92, 1)], &[(56, 0x8000)]), ME).unwrap();
        assert_eq!((q.edits, q.asks), (vec![(88, 5, 1)], Asks::Map { len: 0x8000, kept: NOTHING }));
        // And remapped, by either call.
        let q = read_request(&r, 4821, &remap(4821, ME, 0x70000, 0x8000, 1, 0, (5, 5)), ME).unwrap();
        assert_eq!(q.edits, [(88, 5, 1), (92, 5, 1)]);
        for (id, q) in [(4821, q), (4813, read_request(&r, 4813, &remap(4813, ME, 0x70000, 0x8000, 1, 0, (0, 0)), ME).unwrap())] {
            let mut b = remap_reply(id, 0, 0x90000, 1, 1);
            assert!(settle_in(&mut r, &q, &mut b));
            assert_eq!((u32_at(&b, 44), u32_at(&b, 48), r.ranges.pieces(0x90000, 0x98000)[0].kept), (Some(5), Some(5), taken_off(true)), "{id}");
        }
    }

    #[test]
    fn an_allocate_or_deallocate_sent_as_a_message_is_recorded() {
        let mut r = record(&[(0x10000, 0x1c000, X)]);
        for (id, words, want) in [(4800, vec![(48, 0x4000)], vec![(0x14000, 0x1c000, X)]), (4801, vec![], vec![(0x14000, 0x18000, X)])] {
            let at = if id == 4800 { 0x10000 } else { 0x18000 };
            let q = read_request(&r, id, &bytes(52, &words, &[(32, at), (40, 0x4000)]), ME).unwrap();
            for ret in [3, 0] {
                assert!(!settle_in(&mut r, &q, &mut bytes(44, &[(4, 44), (20, id + 100), (32, ret)], &[(36, at)])));
                assert_eq!(listed(&r) == want, ret == 0, "{id} {ret}: {:?}", listed(&r));
            }
        }
    }

    #[test]
    fn a_protect_sent_as_a_message_is_recorded() {
        let mut r = record(&[]);
        let mut go = |max, prot, ret| {
            let q = read_request(&r, 4802, &bytes(56, &[(20, 4802), (48, max), (52, prot)], &[(32, 0x10000), (40, 0x4000)]), ME).unwrap();
            settle_in(&mut r, &q, &mut bytes(36, &[(4, 36), (20, 4902), (32, ret)], &[]));
            listed(&r)
        };
        assert_eq!(go(0, 5, 2), [], "refused");
        assert_eq!(go(0, 5, 0), [(0x10000, 0x14000, X)]);
        assert_eq!(go(1, 5, 0), [(0x10000, 0x14000, X)]);
        assert_eq!(go(1, 1, 0), []);
    }
}
