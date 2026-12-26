# Architecture

How Maclator is put together. (Older notes call the Intel test machine "the test Mac"; it is simply the Intel Mac the project is developed against.)

## Architecture

Workspace: `crates/core` (CPU state, interpreter, softfloat, mem), `crates/maclator` (runtime),
`crates/difftest`.

- `core/interp/*` — reference AArch64 interpreter (dp, ldst, simd incl. FP16 `fp16.rs`, sys).
  It is the semantic ground truth; JIT falls back to it per instruction (`helper_interp`).
- `maclator/loader.rs, macho.rs` — loads the main Mach-O + arm64 dyld at fixed addresses;
  the *guest's own dyld* then maps the shared cache and dylibs.
- `maclator/cache.rs` — emulates `shared_region_*` syscalls; maps the cache at `0x6_0000_0000`.
- `maclator/paths.rs` — redirects `/System/**/dyld` cache paths to `--sysroot`; tracks dirfd
  virtual paths (dyld walks paths with `openat(dirfd,"rel")`); `discover_sysroot()`.
- `maclator/syscalls.rs` — BSD syscall + Mach trap emulation/pass-through (see "Emulation notes").
- `maclator/hostsys.rs` — raw x86-64 Darwin syscall/Mach-trap trampoline (8 args).
- `maclator/workq.rs` — libdispatch workqueue/workloop/kevent emulation (worker threads,
  single event-manager rule, QoS restore, wl monitors).
- `maclator/spawn.rs` — `posix_spawn/execve`: arm64-only Mach-Os are re-launched through
  maclator with forwarded flags (`--dyld --sysroot --interp --trace --dump-on-fault`).
- `maclator/iokit.rs` — `mach_msg2` shim: fake Apple-Silicon-only IOKit services
  (`AppleDiagnosticDataAccessReadOnly`), and thread suspend/resume/get_state (see the notes below).
- `maclator/jit/{mod,emit,selftest}.rs` — x86-64 JIT (iced-x86), tiering (interpret cold
  blocks, translate after `MACLATOR_JIT_THRESHOLD`, default 24), block chaining via patchable
  slots, per-thread IBTC (32768 entries), per-unit precise invalidation (`INDEX`). An invalidation takes the dropped
  blocks out of every thread's IBTC (as QEMU and FEX-Emu do) and moves a global epoch, and a thread leaves its block at an
  ISB once the epoch has moved, so another thread's change reaches it at its next indirect branch or ISB, not only when it
  next returns to the dispatcher.
- `maclator/aot.rs` — persistent translation cache (`MCLAOT04`); see below.
- `maclator/engine.rs` — run loop, fault/USR1/USR2 dump handlers. `signals.rs`, `threads.rs`.

### AOT cache
Images registered: main exe (fixed base), dyld, shared cache, and **every dyld-loaded arm64
library** (registered when dyld `mmap`s its executable `__TEXT` at file offset 0; key =
`lib-<uuid>-<base>`). Bases are deterministic because `mach_vm_allocate(ANYWHERE)` is served from
a 64 GB arena (`syscalls.rs`, candidate bases tried in order). Every block that executes
(cold-interpreted or JIT-translated) is recorded; on exit `save_profile()` forks a builder for an image
with no translation the run could load, which writes `<key>.<format>.aot` (position-independent x86 + index; one file
per translation format, so two formats in one store keep a translation each). Each image
(kind, UUID, path) is built once per translation format, and again once its profile has outgrown the translation, by one
builder at a time per store: its record
`<identity>.<format>.build` says built, failed (tried again by another engine), deferred (no space, descriptors
or memory), dropped (no turn came; asked for again by the next exit) or building (its builder died: built again,
twice a boot at most), and a builder holds a lock on it while
the image waits or builds (`aot-builder.lock`, `aot-queue-<n>.lock`; when every place is taken up to eight more builders
wait for one, `aot-wait-<n>.lock`, so fewer requests are dropped when the queue is busy). A later run's new blocks go
into the profile; when that holds at least twice the blocks the translation was built from, and at least 1,024 more, the image is
built again, after an hour or in a later boot. A translation found missing or unloadable, a deferred build and another
engine's failure are tried again after an hour or in a later boot, so to force a rebuild remove the image's `.build` record with its `.aot`. Loaded by
**copying into the JIT code cache** by default. With `--aot-map` (or `MACLATOR_AOT_MAP=1`) the code is instead
mapped from the file, read and execute, private and never written, so its pages are the file's: they are not the
process's own memory, cost its footprint far less than a copy does, and are shared by every process mapping the file, as Rosetta 2 maps its translations. A
file carrying a quarantine or provenance attribute is still copied (mapping such a file PROT_EXEC can make
Gatekeeper pop "Apple could not verify…" dialogs), as is a file whose attributes cannot be read, every file on a
volume that is not local or is removable, noexec or quarantined (a mapping reads the file for the life of the
process), and every file in a process whose code signing or library validation is enforced (an unsigned page it runs
is a violation), whose sandbox, asked first, does not say it may read the file's attributes or map it executable
(`file-map-executable`), or whose mapping was refused. Because a mapped
file is read for the life of the process, replace a store file only as the engine does (a new file renamed over it,
or unlink), never by writing into it in place. Bump `TRANSLATOR_VERSION` (currently **29**) whenever codegen
changes. Every
version bump invalidates the *whole* cache (files are shared between binaries: two builds with different versions on
the same machine each build their own file, and a save by the newer one removes the older one's, so A/B-test translators
with `--no-aot`).
Processes that are killed (`kill -9`) do not save profiles; quit gracefully (e.g. DevTools
`Browser.close`, see `wsonly.py`) to build the cache. Rebuilds can take several minutes.

### Emulation notes / important decisions
- **Page size 16 KiB**: `mmap` returns 16K-aligned, 16K-rounded regions (`mmap_16k`), sysctl
  `hw.pagesize` = 16384.
- **Top-byte-ignore**: guest addresses have bits 63:56 masked in `mem::host()` and in the
  JIT's `commpage_fix` (shl/shr 8) — libobjc/libmalloc use tagged pointers.
- **Code-signing fcntls** (`F_ADDFILESIGS*`, `F_CHECK_LV`) accepted (host rejects arm64 sigs).
- **fork** goes through libc `fork()` (raw syscall left the child with a stale `mach_task_self`,
  making the JIT's `mach_vm_read` of guest code fail → empty blocks → infinite loop).
- `bsdthread_ctl(SET_SELF)` accepted (host EINVALs some QoS combos; libdispatch aborts).
- `task_restartable_ranges_register` (mach_msg2 id 8000) reply patched to success.
- Thread suspend/resume MIG messages (ids 3605/3606) for the process's own threads are answered without doing anything
  (Chromium's stack-sampling profiler otherwise deadlocks the process); those for another process's thread go to the
  kernel. get_state (id 3603) is answered for a thread of another translated process while it waits in a system call, and
  fails otherwise (`tstate.rs`).
- Dispatch event manager: host kqueue drops the `qos` (event-manager flag) on fired events →
  Maclator records each knote's QoS at registration and restores it; only one manager thread at
  a time (libdispatch aborts otherwise).
- FP: a NaN result of a JIT-native FADD, FSUB, FMUL or FDIV (scalar and vector) or of the FMADD family is made again by
  the interpreter (ARM's default NaN has no sign, x86's has; ARM hands on a signalling NaN before a quiet one, x86 the
  first operand's). FPCR rounding/DN/FZ modes are obeyed by scalar FADD, FSUB, FMUL and the FMADD family in single and
  double precision, which go to the interpreter when FPCR is not 0; vector arithmetic, division, square roots and
  conversions assume the defaults. The QC (saturation) flag is kept by native saturating ops too.
- x86 baseline for JIT is SSE2 + selected SSE4.1/SSSE3 (pshufb, pmin/pmax, pmulld, pmovzx…);
  every x86-64 Mac macOS still runs on, and Rosetta 2, support these.
