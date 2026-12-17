"""Lock D/E to one validated EMA after the entire training budget has been spent."""

import json
import math
from pathlib import Path

from control_groups import adapter_dir, config_file, training_method
from runtime import PROJ, atomic, sha

METHOD = training_method()
RULE = config_file("selection_rule", METHOD)
ROOT = adapter_dir(METHOD)


def lock_ema(root: Path = ROOT):
    """Pick the trained EMA with minimal held-out paired physical-channel flow error."""
    rule = json.loads(RULE.read_text())
    done = json.loads((root / "complete.json").read_text())
    assert done["method"] == rule["training_method"] == METHOD and done["global_batch"] == 256
    assert done["step"] == done["optimizer_steps"] == rule["optimizer_updates"] == 30000
    assert sha(RULE) == done["selection_sha256"] and done["microbatch"] == 8
    assert done["replicas"] * done["microbatch"] * done["microbatches_per_device"] == 256
    vals = [json.loads(s) for s in (root / "validation.jsonl").read_text().splitlines() if s.strip()]
    assert [r["step"] for r in vals] == list(range(0, 30001, 1000))
    assert vals[0]["velocity_change_rms"] == 0
    assert all(
        v["trace_count"] == done["timing_trajectories"] and v["n_conditioned"] == vals[0]["n_conditioned"] > 0
        for v in vals
    )
    assert all(
        abs(v["empty_mse"] - vals[0]["empty_mse"]) < 1e-7 and math.isfinite(v["conditioned_mse"]) for v in vals
    )
    assert all(v["condition_rms"] > 0 and v["velocity_change_rms"] > 0 for v in vals[1:])
    best = min(vals[1:], key=lambda v: (v["conditioned_mse"], -v["step"]))
    step = best["step"]
    path = root / f"ema_{step:06d}.npz"
    info = json.loads(path.with_suffix(".json").read_text())
    assert info["step"] == step and all(done[k] == v for k, v in info["recipe"].items())
    assert sha(path) == info["sha256"] and sha(root / done["ema_file"]) == done["sha256"]
    select = dict(
        method=METHOD,
        step=step,
        training_steps=done["step"],
        ema_file=path.name,
        sha256=info["sha256"],
        validation=best,
        rule_sha256=sha(RULE),
        validation_sha256=sha(root / "validation.jsonl"),
        completion_sha256=sha(root / "complete.json"),
        data_hash=done["data_hash"],
    )
    locked = root / "deployment.json"
    if locked.exists():
        assert json.loads(locked.read_text()) == select, "Deployment was already locked"
    else:
        atomic(locked, select)
    print("Locked EMA", step, info["sha256"], "paired flow errors", best["empty_mse"], best["conditioned_mse"])
    return select


if __name__ == "__main__":
    lock_ema()
