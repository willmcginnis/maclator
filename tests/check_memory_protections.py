#!/usr/bin/env python3
"""A program is told the same of its memory's protection, keeps the same of memory it gives back in parts, and has as little left of
memory it gives back or away, under the engine as natively (Apple silicon only).

usage: check_memory_protections.py <maclator> [--sysroot DIR] [--no-aot] [--program NAME]
Builds tests/guest/NAME.c (memory_protections, partial_frees, or kept_memory), runs it natively and under the engine, and compares line by line.
Exit 0 the same, 1 not."""
import argparse
import pathlib
import subprocess
import sys
import tempfile

here = pathlib.Path(__file__).resolve().parent
a = argparse.ArgumentParser()
a.add_argument("engine")
a.add_argument("--sysroot")
a.add_argument("--no-aot", action="store_true")
a.add_argument("--program", choices=["memory_protections", "partial_frees", "kept_memory"], default="memory_protections")
o = a.parse_args()
with tempfile.TemporaryDirectory() as d:
    exe = f"{d}/{o.program}"
    subprocess.run(["clang", "-arch", "arm64", "-O1", "-Wall", str(here / f"guest/{o.program}.c"), "-o", exe], check=True)
    engine = [o.engine] + (["--no-aot"] if o.no_aot else []) + (["--sysroot", o.sysroot] if o.sysroot else [])
    runs = [subprocess.run(c, capture_output=True, text=True, timeout=300) for c in ([exe], engine + [exe])]
native, ours = (r.stdout.splitlines() for r in runs)
bad = [r.returncode for r in runs] != [0, 0] or native[-1:] != ["end"]
if bad:
    print(f"NO READING or a failed run: exit codes {[r.returncode for r in runs]}, {len(native)} native lines\n{runs[1].stderr[-2000:]}")
width = max(map(len, native), default=0)
for i in range(max(len(native), len(ours))):
    n, e = (x[i] if i < len(x) else "(none)" for x in (native, ours))
    if n != e:
        bad = True
    print(f"{'   ' if n == e else '!! '}{n}" + ("" if n == e else f"{' ' * (width - len(n))}   engine: {e.strip()}"))
print("DIFFERENT" if bad else f"SAME: {len(native)} lines")
sys.exit(1 if bad else 0)
