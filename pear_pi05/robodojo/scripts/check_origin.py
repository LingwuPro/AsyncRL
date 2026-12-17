"""Reproduce the worst incremental-vs-cached discrepancy in its original decode batch."""

import json

import numpy as np
import torch

from check_replay import CACHE, OBS
from pear_batch import Reasoner, read_row
from runtime import PROJ, atomic, sha


@torch.inference_mode()
def validate():
    """Re-run generation on the exact ten anchors and compare every snapshot up to the flagged position."""
    reports = {k: json.loads((PROJ / f"logs/pear_windows_{k}.json").read_text()) for k in ("train", "val")}
    minimum, split, depth, row = min(
        (v["step_vs_cached"]["min_cos"], split, int(k), v["step_vs_cached"]["min_location"][0])
        for split, d in reports.items()
        for k, v in d["windows"].items()
    )
    key = reports[split]["keys"][row]
    original = json.loads((CACHE / key / "index.json").read_text())
    names = original["batch_keys"]
    assert names[original["row"]] == key
    r = Reasoner()
    b = r.prefill([read_row(OBS / (name + ".npz")) for name in names], original["seed"])
    assert b.prefill_size == original["prompt_tokens"]
    out = dict(
        target=key,
        different_batch_min=minimum,
        split=split,
        depth=depth,
        seed=original["seed"],
        keys=names,
        checked=[],
    )
    for pos in range(1, depth + 1):
        b.step()
        assert not any(b.done)
        if pos not in (16, 64, 256, 512, 1024):
            continue
        for lane, name in enumerate(names):
            path = CACHE / name / f"prefix_{pos}.npz"
            window = b.window(lane)
            with np.load(path, allow_pickle=False) as f:
                result = {field: np.array_equal(value, f[field]) for field, value in window.items()}
            out["checked"].append(dict(name=name, k=pos, sha256=sha(path), **result))
    out["complete_token_prefix_identical"] = b.tokens[original["row"]] == original["consumed_tokens"][:depth]
    out["exact"] = sum(
        1 for row in out["checked"] if row["hidden"] and row["attention_mask"] and row["token_ids"]
    )
    atomic(PROJ / "logs/pear_origin.json", out)
    print(
        "original batch",
        key,
        depth,
        out["exact"],
        "/",
        len(out["checked"]),
        out["complete_token_prefix_identical"],
        flush=True,
    )
    assert out["complete_token_prefix_identical"] and out["exact"] == len(out["checked"])


if __name__ == "__main__":
    validate()
