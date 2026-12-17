"""Audit paired validation interventions per demonstration task without reloading either model."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from runtime import PROJ, sha

NAMES = ("matched", "empty", "other_task", "age_with_zero_features", "prefill_into_D")


def contrasts(losses, seed=20261214, draws=10000):
    """[task, intervention] paired SSE -> weighted MSE reductions and task cluster intervals."""
    assert losses.ndim == 2 and losses.shape[1] == len(NAMES)
    assert np.isfinite(losses).all() and (losses > 0).all()
    n = len(losses)
    assert n >= 5
    indices = np.random.default_rng(seed).integers(n, size=(draws, n))
    total = losses.sum(0)
    replicates = losses[indices].sum(1)
    out = {}
    for j, name in enumerate(NAMES[1:], 1):
        effects = 100 * (1 - replicates[:, 0] / replicates[:, j])
        without = total - losses
        jack = 100 * (1 - without[:, 0] / without[:, j])
        out[name] = dict(
            lower_mse_tasks=int((losses[:, 0] < losses[:, j]).sum()),
            ties=int((losses[:, 0] == losses[:, j]).sum()),
            relative_reduction_pct=float(100 * (1 - total[0] / total[j])),
            task_cluster_interval_pct=np.quantile(effects, [0.025, 0.975]).tolist(),
            leave_one_task_out_pct=[float(jack.min()), float(jack.max())],
        )
    return dict(task_clusters=n, seed=seed, resamples=draws, vs=out)


def audit_probes(root: Path = PROJ):
    """Reconcile raw paired validation data with the deployment lock and published task list."""
    log = root / "logs"
    rec = json.loads((log / "validation_probes.json").read_text())
    lock = json.loads((root / "checkpoints/pi05_D/deployment.json").read_text())
    assert rec["checkpoint"] == lock["sha256"] and rec["step"] == lock["step"]
    raw = log / "validation_probes.csv"
    assert sha(raw) == rec["raw_sha256"]
    with raw.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == rec["pairs"] == lock["validation"]["n_conditioned"]
    task_episode = {r["task"]: r["episode"] for r in rows}
    keys = sorted(task_episode, key=int)
    assert set(keys) == set(rec["by_task"]) and len(set(task_episode.values())) == len(keys)
    assert len(keys) == rec["heldout_tasks"] == 35
    with (root / "config/exposure/demonstration_map.csv").open(encoding="utf-8-sig", newline="") as f:
        families = {r["index"]: r["benchmark_family"] for r in csv.DictReader(f)}
    train = json.loads((root / "config/exposure/pickup_align_all.json").read_text())
    exposed = {task for item in train["env"] for task in item["task_name"]}
    assert set(families) == set(keys) and exposed.isdisjoint(families.values())
    assert all(task_episode[r["task"]] == r["episode"] != r["donor_episode"] for r in rows)
    assert len({(r["episode"], r["t"], r["trace"]) for r in rows}) == len(rows)
    losses = []
    for k in keys:
        batch = np.array([[float(r[name]) for name in NAMES] for r in rows if r["task"] == k])
        stat = rec["by_task"][k]
        assert len(batch) == stat["pairs"]
        np.testing.assert_allclose(batch.mean(0), [stat["mse"][name] for name in NAMES], rtol=1e-10)
        losses.append(batch.sum(0))
    matrix = np.array(losses)
    np.testing.assert_allclose(matrix.sum(0) / len(rows), [rec["mse"][name] for name in NAMES], rtol=1e-10)
    return dict(
        interpretation="Post-selection, descriptive only. One held-out trajectory per task. Resample target tasks with all paired time and delay rows together, holding donor assignments fixed. Positive reductions favor matched D. No rollout or trained B comparison.",
        raw_sha256=rec["raw_sha256"],
        checkpoint=rec["checkpoint"],
        pairs=len(rows),
        listed_pear_tasks=[],
        demonstration_tasks_without_benchmark_id=[k for k in keys if not families[k]],
        **contrasts(matrix),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PROJ)
    print(json.dumps(audit_probes(parser.parse_args().root), indent=2))
