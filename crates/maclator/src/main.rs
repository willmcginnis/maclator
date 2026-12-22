//! Maclator: run arm64 macOS programs on x86-64 Macs.

// The translator's own output goes out with plain write(2), not through
// std's stdout and stderr locks. A thread blocked writing to a full pipe would hold that lock for
// as long as the pipe stays full, and a fork waits for every translator lock. These shadow std's
// macros for every module below (textual scope comes before the prelude).
macro_rules! eprintln {
    () => { $crate::forksync::write_out(2, String::new(), true) };
    ($($a:tt)*) => { $crate::forksync::write_out(2, format!($($a)*), true) };
}
#[allow(unused_macros)]
macro_rules! eprint {
    ($($a:tt)*) => { $crate::forksync::write_out(2, format!($($a)*), false) };
}
#[allow(unused_macros)]
macro_rules! println {
    () => { $crate::forksync::write_out(1, String::new(), true) };
    ($($a:tt)*) => { $crate::forksync::write_out(1, format!($($a)*), true) };
}
#[allow(unused_macros)]
macro_rules! print {
    ($($a:tt)*) => { $crate::forksync::write_out(1, format!($($a)*), false) };
}

mod aot;
mod apple_strings;
mod appsandbox;
mod bundle;
mod cache;
mod commpage;
mod engine;
mod exec_env;
mod forksafe;
mod forksync;
mod gpu;
mod guestmem;
mod hostsys;
mod iokit;
mod jit;
mod loader;
mod macho;
mod memlimit;
mod paths;
mod protections;
mod sandboxcheck;
mod signals;
mod slices;
mod spawn;
mod symbols;
mod syscalls;
mod threads;
mod tstate;
mod volumes;
mod workq;

use std::sync::atomic::Ordering;

/// Counts the translator's own heap, which `memlimit` charges to the process's memory limit.
#[global_allocator]
static ALLOC: memlimit::Counting = memlimit::Counting::new(&memlimit::HEAP_LIVE, true);

fn usage() -> ! {
    eprintln!("usage: maclator [options] <arm64-program> [args...]");
    eprintln!("       maclator --aot <arm64-program>     translate ahead of time and exit");
    eprintln!("options:");
    eprintln!("  --interp        interpreter only (no JIT/AOT)");
    eprintln!("  --no-aot        JIT only: don't load or build AOT translations");
    eprintln!("  --aot-map       map saved translations from their files instead of copying them (also MACLATOR_AOT_MAP=1)");
    eprintln!("  --no-aot-map    copy saved translations into the code cache (the default)");
    eprintln!("  --dyld PATH     arm64 dyld to use (default /usr/lib/dyld)");
    eprintln!("  --sysroot DIR   directory with the arm64 dyld shared cache files");
    eprintln!("  --no-sysroot    use the host's own cache; ignore $MACLATOR_SYSROOT, ~/.maclator, ~/maclator-sysroot");
    eprintln!("  --overlay-root DIR  local Xcode component payloads (experimental)");
    eprintln!("  --trace         trace system calls");
    eprintln!("  --gpu           route the guest's Metal API to the host GPU");
    eprintln!("  --gpu-only SUBSTR  give the GPU only to guest processes whose arguments contain SUBSTR");
    eprintln!("  --gpu-process  same as --gpu --gpu-only --type=gpu-process");
    eprintln!("  --no-gpu        never load the GPU bridge (overrides automatic detection)");
    eprintln!("  --print-plan    print the resolved launch plan to stderr, then run");
    eprintln!("  --dry-run       print the resolved launch plan to stderr and exit");
    std::process::exit(2);
}

fn main() {
    // This process's own apple[] strings, read before anything else runs.
    let own_apple = apple_strings::own();
    // The environment the kernel delivered, read before anything here changes the environment (exec_env.rs).
    let exec_environment = exec_env::exec_time();
    memlimit::init();
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut dyld = std::env::var("MACLATOR_DYLD").unwrap_or_else(|_| "/usr/lib/dyld".to_string());
    let mut no_aot = false;
    let mut gpu_enabled: Option<bool> = None;
    let mut gpu_scope: Option<String> = None;
    let mut gpu_flag = false;
    let mut print_plan = false;
    let mut dry_run = false;
    let mut no_sysroot = false;
    let mut guest_cwd: Option<String> = None;
    while let Some(a) = args.first().cloned() {
        match a.as_str() {
            "--trace-file" => {
                // Trace to /tmp/maclator-trace-<pid>.log (helper processes have no usable stderr).
                syscalls::TRACE.store(true, Ordering::Relaxed);
                std::env::set_var("MACLATOR_TRACE_FILE", "1");
                args.remove(0);
            }
            "--dump-on-fault" => {
                std::env::set_var("MACLATOR_DUMP_ON_FAULT", "1");
                args.remove(0);
            }
            "--trace" => {
                syscalls::TRACE.store(true, Ordering::Relaxed);
                args.remove(0);
            }
            "--dyld" => {
                args.remove(0);
                if args.is_empty() {
                    usage();
                }
                dyld = args.remove(0);
            }
            "--gpu" => {
                // Route the guest's Metal API to the host GPU (see gpu.rs). Unchanged semantics:
                // every guest process gets the bridge unless --gpu-only narrows it.
                gpu_enabled = Some(true);
                gpu_flag = true;
                args.remove(0);
            }
            "--gpu-process" => {
                // Convenience for the common case: the bridge for the GPU process only.
                gpu_enabled = Some(true);
                gpu_scope = Some("--type=gpu-process".to_string());
                gpu_flag = true;
                args.remove(0);
            }
            "--no-gpu" => {
                // Explicitly off, including against automatic detection and any inherited
                // MACLATOR_GPU in the environment.
                gpu_enabled = Some(false);
                gpu_flag = true;
                args.remove(0);
            }
            "--print-plan" => {
                print_plan = true;
                args.remove(0);
            }
            "--dry-run" => {
                dry_run = true;
                args.remove(0);
            }
            "--gpu-only" => {
                // Only guest processes whose arguments contain SUBSTR get the GPU (e.g. --type=gpu-process);
                // others run untouched (saves the bridge start-up cost in every helper process).
                // As before, this narrows the bridge but does not enable it on its own.
                args.remove(0);
                if args.is_empty() {
                    usage();
                }
                gpu_scope = Some(args.remove(0));
                gpu_flag = true;
            }
            "--guest-cwd" => {
                // Set by a translated parent's exec (spawn.rs); taken after the sysroot is.
                // The guest path of the parent's working directory; the child keeps its prefix.
                args.remove(0);
                if args.is_empty() {
                    usage();
                }
                guest_cwd = Some(args.remove(0));
            }
            "--interp" => {
                jit::JIT_ENABLED.store(false, Ordering::Relaxed);
                aot::set_enabled(false);
                args.remove(0);
            }
            "--no-aot" => {
                aot::set_enabled(false);
                no_aot = true;
                args.remove(0);
            }
            "--aot-map" => {
                aot::set_map(true);
                args.remove(0);
            }
            "--no-aot-map" => {
                aot::set_map(false);
                args.remove(0);
            }
            "--sysroot" => {
                args.remove(0);
                if args.is_empty() {
                    usage();
                }
                let d = args.remove(0);
                if let Err(e) = paths::check_sysroot(&d) {
                    eprintln!("maclator: {e}");
                    std::process::exit(2);
                }
                paths::set_cache_dir(&d);
            }
            "--no-sysroot" => {
                no_sysroot = true;
                args.remove(0);
            }
            "--overlay-root" => {
                args.remove(0);
                if args.is_empty() {
                    usage();
                }
                if let Err(e) = paths::set_overlay_root(&args.remove(0)) {
                    eprintln!("maclator: overlay: {e}");
                    std::process::exit(1);
                }
            }
            "--aot" => {
                args.remove(0);
                if args.is_empty() {
                    usage();
                }
                let exe = match resolve_target(&args[0]) {
                    Ok(target) => target.executable().to_string(),
                    Err(e) => {
                        eprintln!("maclator: {e}");
                        std::process::exit(1);
                    }
                };
                match aot::build_standalone(&exe) {
                    Ok(n) => {
                        eprintln!("maclator: translated {n} blocks of {exe} ahead of time");
                        std::process::exit(0);
                    }
                    Err(e) => {
                        eprintln!("maclator: aot: {e}");
                        std::process::exit(1);
                    }
                }
            }
            "--jit-dump" => {
                aot::set_enabled(false);
                let words: Vec<u32> = args[1..].iter().filter_map(|w| u32::from_str_radix(w.trim_start_matches("0x"), 16).ok()).collect();
                jit::selftest::dump_block(&words);
                std::process::exit(0);
            }
            "--selftest-jit" => {
                let class = args.get(1).cloned().unwrap_or_else(|| "dpreg".into());
                let n = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(20000);
                aot::set_enabled(false);
                jit::selftest::run_selftest(&class, n);
                std::process::exit(0);
            }
            "-h" | "--help" => usage(),
            _ => break,
        }
    }
    if args.is_empty() {
        usage();
    }
    if no_sysroot && paths::cache_dir().is_some() {
        eprintln!("maclator: --sysroot and --no-sysroot together");
        std::process::exit(2);
    }
    if paths::discovery_needed(paths::cache_dir().is_some(), no_sysroot, paths::host_has_cache()) {
        if let Some(d) = paths::discover_sysroot().filter(|d| paths::check_sysroot(d).is_ok()) {
            paths::set_cache_dir(&d);
        }
    }
    if std::env::var_os("MACLATOR_TRACE").is_some() {
        syscalls::TRACE.store(true, Ordering::Relaxed);
    }
    if let Some(c) = guest_cwd {
        let taken = syscalls::cwd_adopt(&c);
        if syscalls::TRACE.load(Ordering::Relaxed) {
            eprintln!("[path] --guest-cwd {c}: {}", if taken { "taken" } else { "refused" });
        }
    }
    let target = match resolve_target(&args[0]) {
        Ok(target) => target,
        Err(e) => {
            eprintln!("maclator: {e}");
            std::process::exit(1);
        }
    };
    let exe = target.executable().to_string();
    // The program's path, for a crash report's header (engine.rs), as soon as it is known.
    engine::set_program_path(&exe, &args[0]);

    // Explicit flags win over anything inherited through the environment; the
    // environment only fills in what the command line left alone.
    let mut source = if gpu_flag { "explicit" } else { "auto" };
    if gpu_enabled.is_none() && std::env::var_os("MACLATOR_GPU").is_some() {
        gpu_enabled = Some(true);
        source = "explicit";
    }
    if gpu_scope.is_none() {
        if let Ok(scope) = std::env::var("MACLATOR_GPU_ONLY") {
            if !scope.is_empty() {
                gpu_scope = Some(scope);
            }
        }
    }

    let shim = gpu::shim_path();
    let mut reason = "explicit";
    if gpu_enabled.is_none() {
        // Automatic detection only applies to the new form (a bundle path); the historical
        // "path to the executable inside the bundle" keeps behaving exactly as before.
        match &target {
            Target::Executable(_) => reason = "not-in-bundle",
            Target::Bundle { root, .. } => {
                if !slices::arm64_only(&exe) {
                    reason = "not-arm64";
                } else if !bundle::is_chromium_family(root) {
                    reason = "not-chromium";
                } else if shim.is_none() {
                    reason = "bridge-missing";
                    eprintln!("maclator: chromium-family app, but the GPU bridge library was not found; continuing without it");
                } else {
                    gpu_enabled = Some(true);
                    if gpu_scope.is_none() {
                        gpu_scope = Some("--type=gpu-process".to_string());
                    }
                    source = "auto";
                    reason = "chromium-family";
                    eprintln!("maclator: chromium-family app; enabling Metal bridge (--no-gpu to disable)");
                }
            }
        }
    }

    // Normalise the environment so it describes exactly one state: children read it through
    // spawn's forwarding instead, but keeping it truthful avoids surprises for other readers.
    match gpu_enabled {
        Some(true) => {
            std::env::set_var("MACLATOR_GPU", "1");
            match &gpu_scope {
                Some(scope) => std::env::set_var("MACLATOR_GPU_ONLY", scope),
                None => {
                    std::env::remove_var("MACLATOR_GPU_ONLY");
                }
            }
        }
        Some(false) | None => {
            std::env::remove_var("MACLATOR_GPU");
            std::env::remove_var("MACLATOR_GPU_ONLY");
        }
    }
    let gpu_active = gpu_enabled == Some(true)
        && gpu_scope
            .as_ref()
            .map(|scope| args.iter().skip(1).any(|a| a.contains(scope.as_str())))
            .unwrap_or(true);

    {
        // Options that re-launched arm64 children must inherit. Built after the decision so the
        // decision itself reaches them.
        let mut fwd: Vec<String> = vec!["--dyld".into(), dyld.clone()];
        if let Some(d) = paths::cache_dir() {
            fwd.push("--sysroot".into());
            fwd.push(d);
        } else if no_sysroot {
            fwd.push("--no-sysroot".into());
        }
        if let Some(root) = paths::overlay_root() {
            fwd.push("--overlay-root".into());
            fwd.push(root.to_string_lossy().into_owned());
        }
        if !jit::JIT_ENABLED.load(Ordering::Relaxed) {
            fwd.push("--interp".into());
        }
        if no_aot {
            fwd.push("--no-aot".into());
        }
        // MACLATOR_AOT_MAP does not reach a re-launched child (it is not among the few MACLATOR_ settings the guest's
        // environment keeps, exec_env::PASSED), so the setting goes as the option.
        if let Some(opt) = aot::map_option_for_child() {
            fwd.push(opt.into());
        }
        match gpu_enabled {
            Some(true) => {
                fwd.push("--gpu".into());
                if let Some(scope) = &gpu_scope {
                    fwd.push("--gpu-only".into());
                    fwd.push(scope.clone());
                }
            }
            Some(false) => fwd.push("--no-gpu".into()),
            None => {}
        }
        if std::env::var_os("MACLATOR_TRACE_FILE").is_some() {
            fwd.push("--trace-file".into());
        } else if syscalls::TRACE.load(Ordering::Relaxed) {
            fwd.push("--trace".into());
        }
        if std::env::var_os("MACLATOR_DUMP_ON_FAULT").is_some() {
            fwd.push("--dump-on-fault".into());
        }
        spawn::configure(fwd);
    }
    // Before the program runs: whether the kernel started this process as the program, which decides how its children
    // are started (spawn.rs).
    let kernel_route = spawn::detect_route();

    if print_plan || dry_run {
        emit_plan(&Plan {
            target: &exe,
            gpu: gpu_label(gpu_enabled, gpu_scope.as_deref()),
            source,
            reason,
            shim: shim.as_deref(),
            argv: &args[1..],
        });
        if dry_run {
            std::process::exit(0);
        }
    }

    // The environment the kernel delivered, not the one this process's own x86_64 start-up left (its libxpc rewrites
    // XPC_FLAGS): exec_env.rs. A variable set above with set_var reaches the guest only if exec_env passes it on. What
    // it says is said below, once stderr is where it goes.
    let (mut envp, env_said) = exec_env::guest_environment(&exec_environment);

    if gpu_active && !gpu::inject(&mut envp) {
        eprintln!("maclator: GPU bridge: libmclmetal.dylib not found (looked next to maclator, in ./gpu, ~/.maclator/gpu, $MACLATOR_GPU_DIR)");
    }
    if std::env::var_os("MACLATOR_TRACE_FILE").is_some() {
        trace_to_file(unsafe { libc::getpid() });
    }
    if let Some(line) = env_said {
        eprintln!("{line}");
    }
    if syscalls::TRACE.load(Ordering::Relaxed) {
        eprintln!("[spawn] started by the kernel as the program: {}", if kernel_route { "yes" } else { "no" });
    }
    if gpu_active {
        // The host frameworks must be initialised before the guest runs: CoreFoundation's
        // initialiser disturbs the guest's LaunchServices/XPC state when run mid-flight.
        gpu::preload();
    }
    engine::install_debug_handler();
    tstate::init();
    let cp = commpage::CommPage::install();
    if syscalls::TRACE.load(Ordering::Relaxed) {
        eprintln!("[maclator] commpage {} at {:#x}", if cp.in_place { "in place" } else { "redirected" }, cp.base);
    }
    // The kernel's executable_cdhash= and executable_boothash= for the program, when the kernel started this process
    // as the file the guest runs and its runtime handed them on; the loader gives them only to the slice whose
    // signature has that CDHash, and says what became of them (loader::load_program, apple_strings.rs). Otherwise none.
    let (loaded, mut cpu) = match loader::load_program(&exe, &dyld, &args, &envp, &own_apple, spawn::kernel_started(kernel_route, &exe)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("maclator: {e}");
            std::process::exit(1);
        }
    };
    let (lo, hi) = loaded.main.macho.vm_range();
    symbols::add_image(lo.wrapping_add(loaded.main.slide), hi.wrapping_add(loaded.main.slide), exe.rsplit('/').next().unwrap_or(&exe));
    let (lo, hi) = loaded.dyld.macho.vm_range();
    symbols::add_image(lo.wrapping_add(loaded.dyld.slide), hi.wrapping_add(loaded.dyld.slide), "dyld");
    if syscalls::TRACE.load(Ordering::Relaxed) {
        eprintln!("[maclator] main at {:#x}, dyld entry {:#x}, sp {:#x}", loaded.main.base, loaded.entry, loaded.sp);
    }
    {
        let m = &loaded.main.macho;
        let (lo, hi) = m.vm_range();
        let entries = aot::function_starts(&exe, m, loaded.main.slide);
        aot::register_main(&exe, m.uuid, lo.wrapping_add(loaded.main.slide), hi.wrapping_add(loaded.main.slide), entries);
        let d = &loaded.dyld.macho;
        let (lo, hi) = d.vm_range();
        aot::register_dyld(&dyld, d.uuid, lo.wrapping_add(loaded.dyld.slide), hi.wrapping_add(loaded.dyld.slide));
    }
    workq::prepare();
    memlimit::guest_starts();
    appsandbox::guest_starts();
    engine::run_thread(&mut cpu);
    // The main thread ended (pthread_exit on main): wait for other threads.
    while threads::LIVE_THREADS.load(Ordering::SeqCst) > 1 {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    std::process::exit(0);
}

/// Send stderr to /tmp/maclator-trace-<pid>.log (helper processes have no usable stderr), or leave it where it is if
/// the file cannot be made (a process started in a sandbox that refuses it: tracing only, once per process). The
/// file's own descriptor is closed once stderr is it, so the guest is not left one it never opened.
fn trace_to_file(pid: i32) -> bool {
    let path = format!("/tmp/maclator-trace-{pid}.log\0");
    unsafe {
        let fd = libc::open(path.as_ptr() as *const libc::c_char, libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC, 0o644);
        if fd < 0 {
            return false;
        }
        let ok = libc::dup2(fd, 2) == 2;
        if fd != 2 {
            libc::close(fd);
        }
        ok
    }
}

fn resolve_path(p: &str) -> String {
    if let Some(physical) = paths::redirect(p) {
        return physical;
    }
    if p.contains('/') {
        return std::fs::canonicalize(p).map(|x| x.to_string_lossy().into_owned()).unwrap_or_else(|_| p.to_string());
    }
    if let Ok(path) = std::env::var("PATH") {
        for dir in path.split(':') {
            let cand = format!("{dir}/{p}");
            if std::path::Path::new(&cand).is_file() {
                return std::fs::canonicalize(&cand).map(|x| x.to_string_lossy().into_owned()).unwrap_or(cand);
            }
        }
    }
    p.to_string()
}

/// What the user pointed maclator at.
enum Target {
    /// A plain executable path (or a PATH lookup): historical behaviour, no automatic decisions.
    Executable(String),
    /// An application bundle: resolved to its main executable, eligible for automatic decisions.
    Bundle { root: std::path::PathBuf, exe: String },
}

impl Target {
    fn executable(&self) -> &str {
        match self {
            Target::Executable(path) => path,
            Target::Bundle { exe, .. } => exe,
        }
    }
}

/// A launch request as maclator resolved it, for `--print-plan` / `--dry-run`.
struct Plan<'a> {
    target: &'a str,
    gpu: &'a str,
    source: &'a str,
    reason: &'a str,
    shim: Option<&'a str>,
    argv: &'a [String],
}

fn gpu_label(enabled: Option<bool>, scope: Option<&str>) -> &'static str {
    match (enabled, scope) {
        (Some(true), Some(_)) => "scoped",
        (Some(true), None) => "all",
        (Some(false), _) => "off",
        (None, _) => "unset",
    }
}

fn emit_plan(p: &Plan<'_>) {
    eprintln!("target={}", p.target);
    eprintln!("gpu={}", p.gpu);
    eprintln!("source={}", p.source);
    eprintln!("reason={}", p.reason);
    eprintln!("shim={}", p.shim.unwrap_or("none"));
    eprintln!("argv={}", p.argv.join(" "));
}

/// Resolve the launch target: an application bundle becomes its main executable, anything else
/// goes through the usual path/PATH handling. `resolve_path` canonicalises first, so symlinked
/// and trailing-slash bundle paths behave like the physical path.
fn resolve_target(arg: &str) -> Result<Target, String> {
    let path = resolve_path(arg);
    let candidate = std::path::Path::new(&path);
    if candidate.is_dir() && bundle::is_bundle(candidate) {
        let exe = bundle::resolve_executable(candidate)?;
        return Ok(Target::Bundle {
            root: candidate.to_path_buf(),
            exe: exe.to_string_lossy().into_owned(),
        });
    }
    Ok(Target::Executable(path))
}

#[cfg(test)]
mod tests {
    use crate::sandboxcheck::tests::{apply, in_child};

    fn open_fds() -> usize {
        (0..1024).filter(|&fd| unsafe { libc::fcntl(fd, libc::F_GETFD) } != -1).count()
    }

    fn ino(fd: i32) -> (i32, u64) {
        let mut s: libc::stat = unsafe { std::mem::zeroed() };
        unsafe { libc::fstat(fd, &mut s) };
        (s.st_dev, s.st_ino)
    }

    #[test]
    fn the_trace_file_takes_stderr_and_leaves_no_descriptor_behind() {
        let code = in_child(|| {
            let pid = unsafe { libc::getpid() };
            let path = format!("/private/tmp/maclator-trace-{pid}.log");
            let before = open_fds();
            let ok = super::trace_to_file(pid);
            let after = open_fds();
            let same = std::fs::metadata(&path).is_ok_and(|m| {
                use std::os::unix::fs::MetadataExt;
                (m.dev() as i32, m.ino()) == ino(2)
            });
            let _ = std::fs::remove_file(&path);
            match (ok, same, after == before) {
                (true, true, true) => 0,
                (false, ..) => 3,
                (_, false, _) => 4,
                (.., false) => 5,
            }
        });
        assert_eq!(code, 0, "3 not opened, 4 stderr is not the file, 5 a descriptor left behind");
    }

    #[test]
    fn a_process_whose_sandbox_refuses_the_trace_file_keeps_stderr() {
        let code = in_child(|| {
            let pid = unsafe { libc::getpid() };
            // A file left by an earlier process of this pid would be opened, not made.
            let _ = std::fs::remove_file(format!("/private/tmp/maclator-trace-{pid}.log"));
            if !apply("(version 2)(allow default)(deny file-write-create (regex #\"^/private/tmp/maclator-trace-\"))") {
                return 20;
            }
            let before = ino(2);
            let ok = super::trace_to_file(pid);
            let made = std::path::Path::new(&format!("/private/tmp/maclator-trace-{pid}.log")).exists();
            match (ok, ino(2) == before, made) {
                (false, true, false) => 0,
                _ => 3,
            }
        });
        assert_eq!(code, 0, "20 the sandbox was not applied, 3 stderr moved or the file made");
    }
}
