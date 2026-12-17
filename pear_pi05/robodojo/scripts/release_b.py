import concurrent.futures
import json
import shutil
import sys
from pathlib import Path

from audit import BASE, required
from run_suite import LOGDIR, alive, pick, retire
from runtime import LOCAL, atomic


def release(i):
    item = json.loads((BASE / "status.json").read_text())["running"][str(i)]
    case = item["key"]
    s = pick("sim", i)
    if s is not None and alive(s):
        required(s.pid == item["pid"], str(s.pid))
        retire(s)
    for kind in ("adapter", "policy"):
        p = pick(kind, i)
        if alive(p):
            retire(p)
    dest = LOGDIR / f"partial_{case}"
    dest.mkdir(exist_ok=True)
    for p in [Path(item["log"]), LOCAL / f"pol{i}.log", LOCAL / f"ad{i}.log"]:
        if p.exists():
            shutil.copyfile(p, dest / p.name)
    atomic(dest / "handoff.json", dict(reason="prioritize AsyncRL prefix D", case=item, complete=False))
    print("released", i, case, flush=True)


with concurrent.futures.ThreadPoolExecutor(8) as pool:
    list(pool.map(release, map(int, sys.argv[1:])))
