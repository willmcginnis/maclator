"""Verify that a built Maclator starts a guest inside a sandbox that is already in force when the kernel starts it.

A program can have its sandbox applied at exec (macOS does this to sandboxd), so the translator's own start-up runs inside
it, and every operation that start-up makes can be refused. Here sandbox-exec stands in for the kernel: it applies a
profile and then execs the runtime. The guest must run with every refusal in REFUSALS at once, and with each alone.

Each profile is checked first: the refusal must be in force, and a plain x86_64 program must start under it. Where one does
not (Rosetta 2 cannot start under a profile that refuses generated code), the profile says nothing about Maclator on this
host and is reported as not tested.
"""
import argparse
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("runtime", type=Path)
parser.add_argument("--guest", type=Path, required=True, help="an arm64 build of tests/guest/hello.c")
parser.add_argument("--sysroot", type=Path)
args = parser.parse_args()
runtime = args.runtime.resolve()
library = runtime.parent / "libmaclator_appsandbox.dylib"
command = [str(runtime)]
if args.sysroot:
    command.extend(["--sysroot", str(args.sysroot.resolve())])
command.append(str(args.guest.resolve()))

# What sandboxd's built-in profile was seen to refuse the translator, and what JIT code needs: name -> (rule, and a Python
# expression that is true in a process where the rule is in force).
REFUSALS = {
    "file flags": (
        "(deny system-fcntl (fcntl-command F_GETFL F_SETFL))",
        "refused(lambda: fcntl.fcntl(0, fcntl.F_GETFL))",
    ),
    "memory limits": (
        "(deny system-memorystatus-control)",
        "denied(b'system-memorystatus-control', 0)",
    ),
    "the runtime's library": (
        f'(deny file-map-executable (literal "{library}"))',
        f"denied(b'file-map-executable', 1, {str(library).encode()!r})",
    ),
    "generated code": (
        "(deny dynamic-code-generation)",
        "denied(b'dynamic-code-generation', 0)",
    ),
}
IN_FORCE = """
import ctypes, fcntl, os, sys
def refused(call):
    try:
        call()
    except PermissionError:
        return True
    return False
def denied(operation, kind, *path):
    check = ctypes.CDLL("/usr/lib/libSystem.B.dylib").sandbox_check
    # Declared up to the variable arguments: arm64 passes those on the stack.
    check.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    return check(os.getpid(), operation, kind | 0x40000000, *map(ctypes.c_char_p, path)) == 1
sys.exit(0 if all([%s]) else 1)
"""


def run(names, program):
    profile = "(version 1)(allow default)" + "".join(REFUSALS[name][0] for name in names)
    return subprocess.run(
        ["/usr/bin/sandbox-exec", "-p", profile, *program],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
    )


def testable(names):
    probe = IN_FORCE % ", ".join(REFUSALS[name][1] for name in names)
    result = run(names, [sys.executable, "-c", probe])
    if result.returncode != 0:
        raise RuntimeError(f"the profile refusing {' and '.join(names)} is not in force: {result}")
    return run(names, ["/usr/bin/arch", "-x86_64", "/usr/bin/true"]).returncode == 0


assert library.is_file(), f"{library} is not beside the runtime"
plain = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
assert plain.returncode == 0 and plain.stdout, f"control: the guest does not run unsandboxed: {plain}"

usable = []
for name in REFUSALS:
    if testable([name]):
        usable.append(name)
    else:
        print(f"NOT TESTED: {name} (an x86_64 program does not start on this host with it refused)")
assert "file flags" in usable, "the file flags refusal cannot be tested here"

failed = 0
for names in [usable, *([name] for name in usable)]:
    result = run(names, command)
    good = result.returncode == 0 and result.stdout == plain.stdout
    failed += not good
    print(f"{'PASS' if good else 'FAIL'}: started with {', '.join(names)} refused")
    if not good:
        print(f"  exit={result.returncode} stdout={result.stdout[-300:]!r} stderr={result.stderr[-600:]!r}")
sys.exit(1 if failed else 0)
