"""One-time transfer of a running first batch to the shared queue after its final publication."""

import os
import sys
import time

import psutil

from runtime import PROJ

rank = int(sys.argv[1])
pid = int(sys.argv[2])
p = psutil.Process(pid)
assert p.cmdline() == ["python", "-u", "cache_pear.py", "--ranks", "3", "--rank", str(rank)]
path = PROJ / f"logs/cache_pear{rank}.log"
while p.is_running() and "batch done" not in path.read_text():
    time.sleep(0.5)
if p.is_running():
    p.terminate()
    p.wait(30)
assert "batch done" in path.read_text(), path
print("handoff", pid, rank, "prior batch saved", flush=True)
os.execv(sys.executable, [sys.executable, "-u", "cache_queue.py", "--start", "30"])
