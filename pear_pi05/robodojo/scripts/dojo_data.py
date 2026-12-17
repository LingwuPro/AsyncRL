"""LeRobot v3 raw aligned observation and demonstration windows for ARX X5."""

import argparse
import collections
import concurrent.futures as cf
import json
import os
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from av.error import FFmpegError

from runtime import PROJ

ROOT = PROJ / "data"
S = json.loads((ROOT / "selection.json").read_text())
OUT = PROJ / "cache" / "observations"
EP = {r["episode"]: r for r in S["episodes"]}
NAMES = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def frame_path(e, t):
    return OUT / f"ep{e:04d}_f{t:04d}.npz"


def data_rows(ep):
    tab = pq.read_table(ROOT / ep["data"], filters=[("episode_index", "=", ep["episode"])])
    T = ep["length"]
    assert len(tab) == T and np.array_equal(tab["index"].to_numpy(), np.arange(ep["first"], ep["end"]))
    assert np.array_equal(tab["frame_index"].to_numpy(), np.arange(T))
    assert np.allclose(tab["timestamp"].to_numpy(), np.arange(T) / 25.0, atol=0.001)
    assert np.all(tab["task_index"].to_numpy() == ep["task_index"])
    q, a = (np.array(tab[k].to_pylist(), np.float32) for k in ["observation.state", "action"])
    assert q.shape == a.shape == (T, 14) and np.isfinite(q).all() and np.isfinite(a).all()
    return q, a


def video_frames(video, wanted):
    p = ROOT / video
    if not p.exists():
        p = Path(str(p) + ".inprogress")
    ans = {}
    with av.open(str(p)) as f:
        s = f.streams.video[0]
        s.thread_count = 2
        assert s.average_rate == 25 and (s.width, s.height) == (640, 480)
        assert s.time_base is not None
        f.seek(int(min(wanted) / (25 * s.time_base)), stream=s, backward=True)
        for frame in f.decode(s):
            assert frame.pts is not None and frame.time_base is not None
            v = frame.pts * frame.time_base * 25
            assert v == int(v), v
            if int(v) in wanted:
                ans[int(v)] = frame.to_ndarray(format="rgb24")
            if int(v) >= max(wanted):
                break
    if len(ans) != len(wanted):
        raise EOFError((video, sorted(wanted - set(ans))))
    return ans


def extract(e, steps):
    ep = EP[e]
    need = sorted(set(t for t in steps if 0 <= t <= ep["length"] - 50 and not frame_path(e, t).exists()))
    if not need:
        return
    q, a = data_rows(ep)
    ims = [video_frames(p, {i + t for t in need}) for p, i in zip(ep["videos"], ep["starts"])]
    for t in need:
        path = frame_path(e, t)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                images=np.stack([view[i + t] for view, i in zip(ims, ep["starts"])]),
                state=q[t],
                actions=a[t : t + 50],
                instruction=ep["instruction"],
                episode=e,
                step=t,
                split=ep["split"],
                video_frames=np.array(ep["starts"]) + t,
                source_revision=S["revision"],
                task_index=ep["task_index"],
            )
        os.replace(tmp, path)
    print("OK", e, ep["task_index"], need, flush=True)


def targets(e):
    T = EP[e]["length"]
    last = T - 50
    return sorted(
        set(
            [0, last]
            + [i for i in range(50, last, 50)]
            + [i for i in (5, 10, 15, 20, 25, 30, 40, 75) if i < last]
        )
    )


def process(e, timeout=10800):
    t0 = time.time()
    i = 0
    while time.time() - t0 < timeout:
        try:
            extract(e, targets(e))
            return
        except (FileNotFoundError, EOFError, FFmpegError, OSError) as err:
            if i % 12 == 0:
                print("wait shard", e, str(err)[:160], flush=True)
            i += 1
            time.sleep(10)
    raise TimeoutError(e)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-task", type=int, default=4)
    parser.add_argument("--episodes", type=int, nargs="+")
    args = parser.parse_args()
    groups = collections.defaultdict(list)
    for r in EP.values():
        groups[r["task_index"]].append(r["episode"])
    todo = args.episodes or [e for g in groups.values() for e in g[: args.per_task]]
    with cf.ThreadPoolExecutor(5) as pool:
        list(pool.map(process, todo))
