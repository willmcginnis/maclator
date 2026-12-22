"""Verify guest child status and the propagation of translation options against a built Maclator."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import threading

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("runtime", type=Path)
parser.add_argument("--guest", type=Path, default=Path(__file__).resolve().parent / "guest" / "spawn_options")
parser.add_argument("--sysroot", type=Path)
args = parser.parse_args()
runtime = args.runtime.resolve()
guest = args.guest.resolve()


def check(option):
    """Run the guest under `option`; its child must have been started with it, and both must end well."""
    command = [str(runtime), option]
    if args.sysroot:
        command.extend(["--sysroot", str(args.sysroot.resolve())])
    command.append(str(guest))
    # MACLATOR_AOT_MAP=1: an option that turns mapping off must win over it, in the parent and so in the child.
    process = subprocess.Popen(
        command, env={**os.environ, "MACLATOR_AOT_MAP": "1"},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True,
    )

    def stop():
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    deadline = threading.Timer(15, stop)
    deadline.start()
    try:
        line = process.stdout.readline().strip()
        if not line.startswith("child="):
            raise RuntimeError(f"guest did not report its child: {line!r}")
        child = int(line.removeprefix("child="))
        command = subprocess.check_output(
            ["/bin/ps", "-ww", "-p", str(child), "-o", "command="], text=True,
        ).strip()
        print(command, flush=True)
        options = command.split()
        if option not in options:
            raise RuntimeError(f"guest child did not inherit {option}")
        if option == "--no-aot-map" and "--aot-map" in options:
            raise RuntimeError("guest child was told to map as well")
        stdout, stderr = process.communicate(timeout=8)
        print(stdout, end="")
        if process.returncode != 0:
            raise RuntimeError(f"guest exit={process.returncode}: {stderr}")
        print(f"PASS: child inherited {option}")
    finally:
        deadline.cancel()
        stop()
        process.wait()


for option in ("--no-aot", "--no-aot-map", "--aot-map"):
    check(option)
