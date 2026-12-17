"""Re-decode from the final verified files, check every training frame, and index the exact selected split."""

import argparse
import concurrent.futures as cf
import json
import time

import numpy as np

from dojo_data import ROOT, S, data_rows, extract, frame_path, video_frames
from pairing import group_episodes, targets
from runtime import PROJ, atomic, sha

RECEIPTS = PROJ / "data" / "verified"


def check_file(key):
    """Re-hash the entire source shard against the immutable upstream revision."""
    p = ROOT / key
    row = json.loads(p.with_suffix(p.suffix + ".json").read_text())
    assert row["revision"] == S["revision"] and p.stat().st_size == row["size"]
    assert len(row["expected"]) == 64 and sha(p) == row["expected"] == row["sha256"], key
    return row


def verify_demo(ep):
    """Re-derive [T,3,H,W,3], [T,14] and [T,50,14] at the unmodified native timestamps."""
    e = ep["episode"]
    ts = targets(ep)
    extract(e, ts)
    q, a = data_rows(ep)
    images = [video_frames(p, {i + t for t in ts}) for p, i in zip(ep["videos"], ep["starts"], strict=True)]
    obs = {}
    for t in ts:
        p = frame_path(e, t)
        with np.load(p, allow_pickle=False) as data:
            assert int(data["episode"]) == e and int(data["step"]) == t and str(data["split"]) == ep["split"]
            assert str(data["source_revision"]) == S["revision"] and int(data["task_index"]) == ep["task_index"]
            assert str(data["instruction"]) == ep["instruction"]
            assert np.array_equal(data["video_frames"], np.array(ep["starts"]) + t)
            assert np.array_equal(data["state"], q[t]) and np.array_equal(data["actions"], a[t : t + 50])
            raw = np.stack([view[i + t] for view, i in zip(images, ep["starts"], strict=True)])
            assert raw.shape == (3, 480, 640, 3) and np.array_equal(data["images"], raw), p
        obs[p.stem] = sha(p)
    record = dict(
        episode=e,
        split=ep["split"],
        task=ep["task_index"],
        checksums=obs,
        revision=S["revision"],
        shards=[ep["data"], *ep["videos"]],
        verified=time.time(),
    )
    atomic(RECEIPTS / f"ep{e:04d}.json", record)
    print("verified", e, ep["task_index"], ep["split"], len(obs), flush=True)
    return record


def verify_all(per_task, workers, wait):
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    episodes = group_episodes(35, per_task)
    files = {}
    records = {}
    pending = {ep["episode"]: ep for ep in episodes}
    with cf.ThreadPoolExecutor(workers) as pool:
        while pending:
            eligible = []
            for e, ep in pending.items():
                needed = [ep["data"], *ep["videos"]]
                if not all((ROOT / (k + ".json")).exists() and (ROOT / k).exists() for k in needed):
                    continue
                for k in needed:
                    if k not in files:
                        files[k] = check_file(k)
                eligible.append(ep)
            for rec in pool.map(verify_demo, eligible):
                e = rec["episode"]
                records[e] = rec
                del pending[e]
            if pending:
                if not wait:
                    raise FileNotFoundError("Incomplete source shards for " + str(sorted(pending)))
                if not eligible:
                    time.sleep(20)
    atomic(
        RECEIPTS / "dataset.json",
        dict(
            revision=S["revision"],
            episodes=sorted(records),
            files=files,
            counts=dict(demos=len(records), observations=sum(len(r["checksums"]) for r in records.values())),
        ),
    )
    print("PASS checked all selected videos, states and actions", len(files), len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--per-task", type=int, default=12)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    verify_all(args.per_task, args.workers, args.wait)
