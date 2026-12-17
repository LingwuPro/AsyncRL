"""Download verified, demonstration-only LeRobot v3 video shards for prefix conditioning."""

import collections
import concurrent.futures as cf
import hashlib
import os
import time

import pyarrow.parquet as pq
import requests

from runtime import PROJ, atomic

ROOT = PROJ / "data"
REV = "7289160159f99f9a65d3dc56921b053e14676326"
URL = f"https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/resolve/{REV}/data/RoboDojo_lerobot_v30_video/"
CAMS = ("high", "left_wrist", "right_wrist")


def download(key):
    p = ROOT / key
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and p.stat().st_size:
        return
    temp = p.with_suffix(p.suffix + ".inprogress")
    start = time.monotonic()
    for i in range(20):
        try:
            h = hashlib.sha256()
            size = temp.stat().st_size if temp.exists() else 0
            headers = {"Range": f"bytes={size}-"} if size else {}
            with requests.get(URL + key, headers=headers, timeout=(20, 120), stream=True) as r:
                r.raise_for_status()
                if r.status_code == 200:
                    size = 0
                elif r.status_code != 206 or not r.headers["Content-Range"].startswith(f"bytes {size}-"):
                    raise ValueError("unexpected offset")
                first = r.history[0] if r.history else r
                expected = first.headers.get("X-Linked-ETag", "").strip('"')
                length = int(
                    first.headers.get("X-Linked-Size", size + int(r.headers.get("content-length", "0")))
                )
                if size:
                    with temp.open("rb") as f:
                        for block in iter(lambda: f.read(2**20), b""):
                            h.update(block)
                with temp.open("ab" if size else "wb") as f:
                    for block in r.iter_content(2**20):
                        h.update(block)
                        f.write(block)
                actual = h.hexdigest()
                if length and temp.stat().st_size != length:
                    raise ValueError("length mismatch")
                if len(expected) == 64 and actual != expected:
                    temp.unlink()
                    raise ValueError("bad digest")
                os.replace(temp, p)
                atomic(
                    p.with_suffix(p.suffix + ".json"),
                    dict(sha256=actual, expected=expected, revision=REV, size=p.stat().st_size),
                )
                print("OK", key, p.stat().st_size, round(time.monotonic() - start, 2), flush=True)
                return
        except Exception as e:
            print(
                "RETRY",
                key,
                i,
                type(e).__name__,
                getattr(getattr(e, "response", None), "status_code", ""),
                flush=True,
            )
            time.sleep(min(25, 2**i))
    raise RuntimeError(key)


def prepare():
    for f in [
        "meta/info.json",
        "meta/tasks.parquet",
        "meta/stats.json",
        "meta/episodes/chunk-000/file-000.parquet",
    ]:
        download(f)
    feats = ["videos/observation.images.cam_" + k for k in CAMS]
    keys = ["tasks", "episode_index", "length", "data/file_index", "dataset_from_index", "dataset_to_index"]
    eps = pq.read_table(
        ROOT / "meta/episodes/chunk-000/file-000.parquet",
        columns=keys
        + [a + "/" + k for a in feats for k in ("file_index", "chunk_index", "from_timestamp", "to_timestamp")],
    ).to_pylist()
    assert len(eps) == 3500 and len({e["tasks"][0] for e in eps}) == 35
    plan = []
    files = []
    first = [0, 30, 29, 3, 13, 28, 25, 1]
    for t in first + [t for t in range(35) if t not in first]:
        candidates = eps[t * 100 : t * 100 + 100]
        assert len({e["tasks"][0] for e in candidates}) == 1
        groups = collections.defaultdict(list)
        for row in candidates:
            videos = tuple(
                f"{cam}/chunk-{row[cam + '/chunk_index']:03d}/file-{row[cam + '/file_index']:03d}.mp4"
                for cam in feats
            )
            groups[videos].append(row)
        # Choose by shard locality and episode index only. No actions or evaluation feedback.
        vids, group = max(groups.items(), key=lambda x: min(12, len(x[1])))
        assert len(group) > 2
        for j, row in enumerate(group[:12]):
            e: dict = dict(
                task_index=t,
                episode=row["episode_index"],
                split="val" if j == 0 else "train",
                instruction=row["tasks"][0],
                videos=vids,
                starts=[round(row[cam + "/from_timestamp"] * 25) for cam in feats],
                first=row["dataset_from_index"],
                end=row["dataset_to_index"],
                length=row["length"],
                data=f"data/chunk-000/file-{row['data/file_index']:03d}.parquet",
            )
            assert e["end"] - e["first"] == e["length"]
            plan.append(e)
            if e["data"] not in files:
                files.append(e["data"])
        files += list(vids)
    atomic(ROOT / "selection.json", dict(revision=REV, episodes=plan, files=list(dict.fromkeys(files))))
    print(
        "EPISODES",
        len(plan),
        collections.Counter(row["split"] for row in plan),
        "FILES",
        len(set(files)),
        flush=True,
    )
    return list(dict.fromkeys(files))


if __name__ == "__main__":
    files = prepare()
    with cf.ThreadPoolExecutor(int(os.environ.get("DOJO_DOWNLOAD_THREADS", 42))) as pool:
        list(pool.map(download, files))
