"""Keep an FRI client's CPU core at full clock between its 5 ms cycles, without root.

A frequency-scaling governor drops an idle core to a low clock and deep sleep between FRI packets, so the work of
one cycle takes several times longer and wake-ups are sometimes several ms late; a late reply in COMMANDING_ACTIVE
makes the cabinet stop the app (ERROR_FRI_CMD_WRONG_STATE_ACTIVE). warm_core() pins the client to CLIENT_CPU and keeps
its hyperthread sibling busy (measured with fri_teach's per-cycle work: free-running median 1.9 ms, worst 9.8 ms;
pinned and warm: median 0.6 ms, worst 1.4 ms). The sibling comes from sysfs, so this works on any x86 robot PC.
"""
import atexit
import os
import subprocess

CLIENT_CPU = 2  # the FRI client's logical CPU (its sibling is kept busy)


def warm_core(cpu=CLIENT_CPU, seconds=4000):
    """Pin this process to `cpu` and spin a shell loop on its hyperthread sibling (ended at exit,
    or by `timeout` after `seconds` if this process is killed). Returns a line for the log."""
    os.sched_setaffinity(0, {cpu})
    with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
        others = [c for c in parse_cpus(f.read().strip()) if c != cpu]
    if not others:
        return f"pinned to CPU {cpu} (no hyperthread sibling to keep it busy)"
    spinner = subprocess.Popen(["taskset", "-c", str(others[0]), "timeout", str(int(seconds)),
                                "sh", "-c", "while :; do :; done"], stdin=subprocess.DEVNULL)
    atexit.register(spinner.terminate)  # SIGTERM: timeout passes it on to the loop
    return f"pinned to CPU {cpu}; CPU {others[0]} (same core) kept busy while this runs"


def parse_cpus(text):
    """'2-3' or '2,3' -> [2, 3]"""
    cpus = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        cpus.extend(range(int(lo), int(hi or lo) + 1))
    return cpus
