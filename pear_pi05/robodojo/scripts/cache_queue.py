"""Give fresh D anchors priority while continuing unfinished xhigh rounds without truncation."""

import argparse
import fcntl
import gc
import json
import os
import time

import torch

from cache_pause import pause_file
from cache_pear import (
    CACHE,
    compatible_meta,
    ROOT,
    Reasoner,
    planned,
    read_row,
    stream_batch,
    warm,
)
from runtime import LOCAL, PROJ

GIB = 1024**3


def complete(k):
    """Check that a matching round has reached a true terminal state."""
    path = CACHE / k / "index.json"
    if not path.exists():
        return False
    data = json.loads(path.read_text())
    last = data["snapshots"][-1]
    return compatible_meta(data) and (last["finished"] or last["truncated"])


def suspended(subset):
    return pause_file(subset).with_suffix(".json").exists()


def claim(spans, root, resume=False):
    for i, subset in list(spans.items()):
        if not all((ROOT / f"{k}.npz").exists() for k in subset):
            continue
        lock = (root / f"batch{i}").open("a+")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            continue
        if all(complete(k) for k in subset):
            del spans[i]
            lock.close()
            continue
        if suspended(subset) != resume:
            lock.close()
            continue
        return i, subset, lock
    return None


def release(job):
    i, gen, lock, progress = job
    assert progress is not None
    progress[3]()
    gen.close()
    lock.close()
    return i


def queue(start, per_task=12):
    keys = planned()
    root = LOCAL / "cache_claims"
    root.mkdir(exist_ok=True)
    spans = {i: keys[i : i + 10] for i in range(start, len(keys), 10)}
    assert 4 <= per_task <= 12
    prefix = set(keys)
    extra = [k for k in planned(per_task) if k not in prefix]
    first = ((len(keys) + 9) // 10) * 10
    spans.update({first + i: extra[i : i + 10] for i in range(0, len(extra), 10) if first + i >= start})
    r = None
    warmed = set()
    running = []
    last = 0
    signal = PROJ / "cache" / ("DRAIN_" + os.environ["CUDA_VISIBLE_DEVICES"])
    while spans:
        if signal.exists() or (PROJ / "cache/DRAIN").exists():
            while running:
                release(running.pop())
            print("drained", flush=True)
            return
        job = None
        if not running or time.monotonic() - last > 5:
            job = claim(spans, root)
            last = time.monotonic()
            if job is None and not running:
                job = claim(spans, root, resume=True)
        if job is not None:
            while running and (len(running) >= 4 or torch.cuda.memory_allocated() > 66 * GIB):
                release(running.pop(0))
                gc.collect()
                torch.cuda.empty_cache()
            i, subset, lock = job
            print("start", i, subset, time.time(), flush=True)
            if r is None:
                r = Reasoner()
            if len(subset) not in warmed:
                warm(r, [read_row(ROOT / f"{k}.npz") for k in subset])
                warmed.add(len(subset))
            running.insert(0, (i, stream_batch(r, subset, 7 + i), lock, None))
        if not running:
            if spans:
                time.sleep(15)
            continue
        i, gen, lock, _ = running.pop(0)
        try:
            progress = next(gen)
            print("progress", i, progress[:3], flush=True)
            running.append((i, gen, lock, progress))
            del progress, gen, _
            while len(running) > 1 and torch.cuda.memory_allocated() > 72 * GIB:
                release(running.pop(0))
                gc.collect()
                torch.cuda.empty_cache()
            if torch.cuda.memory_allocated() > 77 * GIB:
                release(running.pop())
                raise MemoryError("Decode paused before OOM. Resume this batch on a larger device.")
        except StopIteration:
            assert all(complete(k) for k in spans[i])
            del spans[i]
            lock.close()
            del gen, _
            gc.collect()
            torch.cuda.empty_cache()
            print("complete", i, time.time(), flush=True)
    print("all assigned anchors complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--per-task", type=int, default=12)
    args = p.parse_args()
    queue(args.start, args.per_task)
