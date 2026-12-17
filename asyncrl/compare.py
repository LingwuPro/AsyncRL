"""Require identical episode IDs and initial observations before reporting paired deltas."""

import json
import sys
from pathlib import Path

from .metrics import summary


def load(path):
    config = json.loads((path / "config.json").read_text())
    stats = json.loads((path / "summary.json").read_text())
    if not stats["conditioning_gate"]:
        raise ValueError("no usable conditioning: " + str(path))
    rows = {}
    for line in (path / "episodes.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = tuple(r.get(k) for k in ["task", "task_name", "layout_set", "layout_id", "id", "trial"])
        if key in rows:
            raise ValueError(key)
        rows[key] = r
    if len(rows) != stats["n"]:
        raise ValueError("incomplete report")
    return config, rows


def compare(first, second):
    d, x = load(first)
    ref, y = load(second)
    if d["group"] != "D" or ref["group"] not in "AEBC":
        raise ValueError("pass D followed by control")
    if any(d[k] != ref[k] for k in ["actor", "backend", "seed", "bench"]):
        raise ValueError("config mismatch")
    if d["runtime"]["S1"] != ref["runtime"]["S1"]:
        raise ValueError("S1 mismatch")
    if ref["group"] == "E" and d["adapter_hash"] != ref["adapter_hash"]:
        raise ValueError("E must use D weights")
    if x.keys() != y.keys() or any(x[k]["initial"] != y[k]["initial"] for k in x):
        raise ValueError("unpaired resets")
    a, b = [summary(list(r.values()), d["bench"]) for r in (x, y)]
    metric = {"calvin": "avg_length", "libero_pro": "macro"}.get(d["bench"], "sr")
    if metric=="macro" and "macro" not in a:
        metric="sr"
    return dict(
        n=len(x),
        metric=metric,
        D=a[metric],
        control=b[metric],
        delta=a[metric] - b[metric],
    )


if __name__ == "__main__":
    print(json.dumps(compare(*map(Path, sys.argv[1:]))))
