"""Count native xhigh supervision available for the observed D latency distribution."""

import argparse
import json
from collections import Counter
from statistics import median

from pairing import S2, SELECT, TRACES, anchors, demo_name, group_episodes
from runtime import PROJ, atomic


def inventory():
    maximum = max(e["k"] for trace in json.loads(TRACES.read_text())["traces"] for e in trace)
    episodes = group_episodes(35, 12)
    keys = [demo_name(ep, t) for ep in episodes for t in anchors(ep)]
    assert len(keys) == len(set(keys)) == 728
    available = Counter()
    wanted = []
    complete = 0
    elapsed = {}
    endpoints = {}
    for key in keys:
        p = S2 / key / "index.json"
        if not p.is_file():
            wanted.append(key)
            continue
        meta = json.loads(p.read_text())
        assert meta["name"] == key and meta["dataset"] == SELECT["revision"]
        seq = meta["snapshots"]
        last = seq[-1]
        assert not (last["finished"] and last["truncated"])
        kinds = set()
        for snap in seq:
            kind = snap["kind"]
            kinds.add(kind)
            available[kind] += 1
            elapsed.setdefault(kind, []).append(snap["available_after"])
        if f"prefix_{maximum}" in kinds or last["finished"]:
            complete += 1
        else:
            wanted.append(key)
        endpoints[key] = dict(
            k=last["length"],
            kind=last["kind"],
            natural=last["finished"],
            truncated=last["truncated"],
            cache_key=meta["cache_key"],
        )
    assert len(wanted) + complete == len(keys)
    return dict(
        planned=len(keys),
        ready=complete,
        pending=len(wanted),
        first_missing=wanted[:3],
        measured_k_max=maximum,
        kinds=available,
        median_seconds={k: median(v) for k, v in elapsed.items()},
        stages="For D training only. An unfinished round is neither a natural EOS nor a truncated sequence.",
        anchors=endpoints,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    out = inventory()
    if args.save:
        assert out["pending"] == 0
        atomic(PROJ / "logs/cache_status.json", out)
    print(out["ready"], out["planned"], out["first_missing"], dict(out["kinds"]), flush=True)
