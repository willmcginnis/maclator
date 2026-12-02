#!/usr/bin/env python3
"""thread_get_state(ARM_THREAD_STATE64) about translated threads, as sampling tools ask it (guest/thread_state.c).

Cases: "self" (threads of the asking process, run as "self engine": the engine's stated answer for those is
KERN_FAILURE) and "inspect" (threads of a child, through its task port and task_threads). The guest must print exactly
the rows its case has (EXPECT: a guest of another version is refused), each PASS, and exit 0, within a deadline per
process group.
An engine without published thread state answers KERN_FAILURE to every request: the "count67" rows of both cases and
the "blocked", "readport" and "waiting" rows of "inspect" fail there. ("self engine"'s "blocked" and "selftask" rows pass
there too: a thread of the asking process is not answered while the engine's thread_suspend is a no-op, before and
after; they fail if the engine starts answering it.)
--mode picks the engine's tier: "jit" (--no-aot, the default), "interp" (as --interp), or saved translations, "aot"
(copied into the code cache, --no-aot-map) and "aot-map" (mapped from their files, --aot-map). A run in an AOT mode loads
what an earlier run left in the store under HOME (MACLATOR_CACHE is refused: it does not reach the inspect case's
re-launched child) and runs with MACLATOR_STATS=1: each engine process of a case (one in "self", two in "inspect", which
re-launches the guest) must then load the guest program's own translation (--min-loads 1, the default in those modes; 0
for the run that fills the store; an engine process loads an image once, so no more can be asked), mapped from its file
in "aot-map" and never mapped in "aot", or the case fails.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ALL = ["self", "inspect"]
ARGS = {"self": ["self", "engine"], "inspect": ["inspect"]}
EXPECT = {
    "self": {"ready": 1, "blocked": 1, "count67": 2, "selftask": 1, "selflist": 1, "running": 1, "ids": 1},
    "inspect": {"handoff": 1, "threads": 1, "ready": 1, "blocked": 1, "count67": 2, "running": 1, "waiting": 1,
                "readport": 1, "readlist": 1},
}
p = argparse.ArgumentParser()
p.add_argument("--runtime", required=True)
p.add_argument("--guest", required=True)
p.add_argument("--sysroot", required=True)
p.add_argument("--output", required=True)
p.add_argument("--cases", nargs="+", default=ALL)
p.add_argument("--interp", action="store_true")
p.add_argument("--mode", choices=["jit", "interp", "aot", "aot-map"])
p.add_argument("--min-loads", type=int)
p.add_argument("--deadline", type=float, default=30)
a = p.parse_args()
if a.interp and a.mode:
    p.error("--interp and --mode: give one")
if a.min_loads is not None and (a.min_loads not in (0, 1) or a.mode not in ("aot", "aot-map")):
    p.error("--min-loads takes 0 or 1 (an engine process loads an image once), in --mode aot or aot-map")
if a.mode in ("aot", "aot-map") and "MACLATOR_CACHE" in os.environ:
    p.error("MACLATOR_CACHE does not reach a re-launched child: name the store with HOME")
output = Path(a.output)
output.mkdir(parents=True, exist_ok=True)
guest = str(Path(a.guest).resolve())
results = []
mode = a.mode or ("interp" if a.interp else "jit")
TIER = {"jit": ["--no-aot"], "interp": ["--interp"], "aot": ["--no-aot-map"], "aot-map": ["--aot-map"]}
PROCESSES = {"self": 1, "inspect": 2}
aot_mode = mode in ("aot", "aot-map")
min_loads = a.min_loads if a.min_loads is not None else (1 if aot_mode else 0)
env = dict(os.environ, MACLATOR_STATS="1") if aot_mode else None
for case in a.cases:
    command = [a.runtime, *TIER[mode], "--sysroot", a.sysroot, guest, *ARGS[case]]
    started = time.monotonic()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    timed_out = False
    try:
        raw, _ = process.communicate(timeout=a.deadline)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGKILL)
        raw, _ = process.communicate(timeout=3)
    try:
        os.killpg(process.pid, signal.SIGKILL)  # the inspect case's child, if it outlived its parent
    except ProcessLookupError:
        pass
    text = raw.decode("utf-8", errors="replace")
    rows = [line for line in text.splitlines() if line.startswith(("PASS ", "FAIL "))]
    names = {}
    for r in rows:
        name = r.split()[1]
        names[name] = names.get(name, 0) + 1
    complete = names == EXPECT[case]
    own = f" for {Path(guest).name} (file "
    loads = [line for line in text.splitlines() if "aot: loaded" in line and own in line]
    mapped = [line for line in loads if "mapped from the file" in line]
    want = min_loads * PROCESSES[case]  # one load line per engine process at most: it loads the image once
    loaded_enough = (len(loads) >= want
                     and (mode != "aot-map" or len(mapped) >= want)
                     and (mode != "aot" or not mapped))
    success = (not timed_out and process.returncode == 0 and complete and loaded_enough
               and all(r.startswith("PASS ") for r in rows))
    result = dict(case=case, mode=mode, guest_loads=len(loads), guest_mapped=len(mapped), wanted_loads=want,
                  command=command, returncode=process.returncode, timeout=timed_out,
                  seconds=round(time.monotonic() - started, 2), rows=rows, rows_as_expected=complete, success=success)
    results.append(result)
    (output / f"{case}.txt").write_text(text)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if not success:
        print(text[-2000:], flush=True)
(output / "results.json").write_text(json.dumps(results, indent=2))
raise SystemExit(0 if all(result["success"] for result in results) else 1)
