"""Move cold, private renderer cache files off tmpfs with byte-for-byte checks. No assets are edited."""

import argparse
import json
import os
import shutil
import stat
import time
from pathlib import Path
from runtime import PROJ, RAM, sha


def in_use(base):
    """Collect only paths to the temporary texture cache in active simulation clients."""
    used = set()
    for state in (PROJ / "results").glob("*/status.json"):
        for row in json.loads(state.read_text()).get("active", {}).values():
            if "pid" not in row:
                continue
            p = Path("/proc") / str(row["pid"])
            try:
                for desc in (p / "fd").iterdir():
                    try:
                        name = os.readlink(desc)
                    except OSError:
                        continue
                    if name.startswith(str(base) + "/"):
                        used.add(Path(name).name)
                for line in (p / "maps").read_text().splitlines():
                    if str(base) + "/" in line:
                        used.add(Path(line.split()[-1]).name)
            except (OSError, PermissionError):
                continue
    return used


def unchanged(old, new):
    return (old.st_ino, old.st_size, old.st_mtime_ns, old.st_ctime_ns) == (
        new.st_ino,
        new.st_size,
        new.st_mtime_ns,
        new.st_ctime_ns,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gb", type=float, required=True)
    p.add_argument("--hours", type=float, default=4)
    a = p.parse_args()
    root = RAM / "textures"
    assert root.resolve() == root and root.stat().st_uid == os.getuid() and root.is_relative_to("/dev/shm")
    assert a.hours >= 1 and 0 < a.gb <= 80
    stop = time.time() - a.hours * 3600
    candidates = []
    for src in root.glob("*.ovtex.*"):
        st = src.lstat()
        if (
            stat.S_ISREG(st.st_mode)
            and st.st_uid == os.getuid()
            and st.st_nlink == 1
            and max(st.st_atime, st.st_mtime) < stop
        ):
            candidates.append((st.st_size, src, st))
    archive = PROJ / "cache" / f"texture_copy_{time.time_ns()}"
    archive.mkdir(mode=0o700, exist_ok=False)
    assert archive.resolve().parent == (PROJ / "cache").resolve()
    released = 0
    n = 0
    with (archive / "links.jsonl").open("x") as record:
        active = in_use(root)
        refreshed = time.monotonic()
        for size, src, before in sorted(candidates, reverse=True):
            if size < 2**20 or released >= a.gb * 1e9:
                break
            if time.monotonic() - refreshed > 10:
                active = in_use(root)
                refreshed = time.monotonic()
            if src.name in active or not unchanged(before, src.lstat()):
                continue
            dst = archive / src.name
            shutil.copy2(src, dst)
            expected = sha(src)
            assert expected == sha(dst) and dst.stat().st_size == size
            if not unchanged(before, src.lstat()):
                continue
            tmp = src.with_name(f".to_disk_{os.getpid()}")
            tmp.symlink_to(dst)
            tmp.replace(src)
            assert src.is_symlink() and src.resolve() == dst and src.stat().st_size == size
            print(json.dumps(dict(name=src.name, bytes=size, sha256=expected)), file=record, flush=True)
            n += 1
            released += size
            if n <= 3 or n % 100 == 0:
                print(n, released, flush=True)
    print("PASS private copies", archive.name, n, released, flush=True)


if __name__ == "__main__":
    main()
