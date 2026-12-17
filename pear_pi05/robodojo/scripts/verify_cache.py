"""Recompute cache identities and pair eligibility, independent of any action-model checkpoint."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from pairing import S2, anchors, audit, build, demo_name, group_episodes
from runtime import PROJ, atomic, sha


def suspended(status, full_hash):
    """Check that each unfinished anchor occurs in exactly one resumable group."""
    records = []
    carried = set()
    sequences = status["anchors"]
    missing = {key for key, item in sequences.items() if not item["natural"] and not item["truncated"]}
    for p in sorted((PROJ / "cache/inflight").glob("*.json")):
        meta = json.loads(p.read_text())
        tensor = p.with_suffix(".pt")
        assert tensor.is_file() and tensor.stat().st_size == meta["bytes"]
        assert p.stem == meta["keys"][0] and meta["cache_keys"] == [
            sequences[s]["cache_key"] for s in meta["keys"]
        ]
        if full_hash:
            assert sha(tensor) == meta["sha256"]
        keys = set(meta["keys"]) & missing
        assert len(keys) == meta["active"] and not carried.intersection(keys)
        carried.update(keys)
        records.append(meta)
    assert carried == missing
    return dict(
        paused_groups=len(records),
        held_anchors=len(carried),
        state_bytes=sum(r["bytes"] for r in records),
        full_hash=full_hash,
    )


def contents(key):
    """Check monotone availability and the causal token IDs of every natural completion."""
    d = S2 / key
    idx = json.loads((d / "index.json").read_text())
    records = idx["snapshots"]
    assert records[0]["kind"] == "prefill" and records[0]["length"] == 0
    assert all(a["available_after"] <= b["available_after"] for a, b in zip(records, records[1:]))
    assert not any(r["finished"] or r["truncated"] for r in records[:-1])
    terminal = records[-1]
    assert not (terminal["finished"] and terminal["truncated"])
    if terminal["finished"] or terminal["truncated"]:
        tokens = idx["consumed_tokens"]
        positions = idx["reasoning_positions"]
        assert len(tokens) == len(positions) == terminal["length"]
        assert all(x < y for x, y in zip(positions, positions[1:]))
    else:
        tokens = None
    costs = Counter()
    for r in records:
        assert r["file"] == r["kind"] + ".npz"
        path = d / r["file"]
        costs[r["kind"]] += path.stat().st_size
        with np.load(path, allow_pickle=False) as f:
            h, m, w = f["hidden"], f["attention_mask"], f["token_ids"]
            assert h.shape == (32, 5120) and h.dtype == np.uint16
            assert m.shape == w.shape == (32,) and m.dtype == np.bool_
            assert int(m.sum()) == r["window_valid"] and np.array_equal(m, w >= 0)
            assert np.all(h[~m] == 0) and not np.any((h & 0x7F80) == 0x7F80)
            if r["kind"] == "prefill":
                assert m.all()
            else:
                k = r["length"]
                assert int(m.sum()) == min(32, k)
                if tokens is not None:
                    assert list(w[m]) == tokens[max(0, k - 32) : k]
    return costs


def run(full_hash, workers):
    """Reconstruct all samples from original hashes, epoch partitions and recorded clocks."""
    path = PROJ / "config/pairs.json"
    plan = json.loads(path.read_text())
    assert audit(plan)
    entries = group_episodes(35, 12)
    keys = [demo_name(ep, t) for ep in entries for t in anchors(ep)]
    status = json.loads((PROJ / "logs/cache_status.json").read_text())
    assert len(keys) == len(set(keys)) == status["ready"] == 728 and status["pending"] == 0
    assert set(keys) == set(status["anchors"])
    result: dict = suspended(status, full_hash)
    print("paused", result, flush=True)
    size = Counter()
    with ThreadPoolExecutor(workers) as pool:
        for record in pool.map(contents, keys):
            size.update(record)
    print("snapshot_bytes", sum(size.values()), flush=True)
    rebuilt = build(entries)
    assert rebuilt == plan
    assert len(plan["samples"]) == 6991 and plan["verified_shards"]
    summary = {}
    for split in ("train", "val"):
        rows = [r for r in plan["samples"] if r["split"] == split]
        times = Counter(plan["snapshots"][i]["k"] if i else 0 for r in rows for i in r["choices"])
        assert {r["task_index"] for r in rows} == set(range(35))
        summary[split] = dict(
            samples=len(rows), demos=len({r["episode"] for r in rows}), paired_lengths=times
        )
    result.update(
        snapshot_bytes=size,
        all_bytes=sum(size.values()),
        pairs_sha256=sha(path),
        prefixes=len(plan["snapshots"]) - 1,
        split=summary,
    )
    atomic(PROJ / "logs/cache_recheck.json", result)
    print("PASS exact pair list, checksums, timestamps and token IDs", summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--full-hash", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.full_hash, args.workers)
