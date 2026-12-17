"""Optional held-out intervention on the already locked D adapter. Never used for selection or success rates."""

import hashlib
import json
from collections import defaultdict

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from audit import csvfile
from dojo_pi import DojoPolicy, DojoTransforms
from flow import B
from original_policy import model_lib
from pairing import S2, audit
from runtime import PROJ, atomic, sha
from select_ema import ROOT
from serve_pi05 import read_adapter
from training_data import prep

COLUMNS = ("matched", "empty", "other_task", "age_with_zero_features", "prefill_into_D")
PROBE_SEED = 20261214


def prepare(plan):
    """Return validation rows and a compact bank of matched, wrong-task and paired prefill features."""
    rows = [row for row in plan["samples"] if row["split"] == "val"]
    cond = sorted({i for row in rows for i in row["choices"] if i})
    n = len(cond) + 1
    raw = np.zeros((n, 32, 5120), np.uint16)
    prefill = np.zeros_like(raw)
    visible = np.zeros((n, 32), bool)
    remap = {0: 0}
    snaps = plan["snapshots"]
    by_length = defaultdict(list)
    for j, i in enumerate(cond, 1):
        remap[i] = j
        snap = snaps[i]
        by_length[snap["k"]].append(i)
        path = S2 / snap["path"]
        assert sha(path) == snap["sha256"]
        with np.load(path, allow_pickle=False) as f:
            raw[j], visible[j] = f["hidden"], f["attention_mask"]
        with np.load(path.with_name("prefill.npz"), allow_pickle=False) as f:
            assert f["attention_mask"].all()
            prefill[j] = f["hidden"]
    rng = np.random.default_rng(PROBE_SEED)
    swap = np.zeros(n, np.int32)
    tasks = {row["episode"]: row["task_index"] for row in rows}
    assert len(set(tasks.values())) == len(tasks) == 35
    for k, items in sorted(by_length.items()):
        shuffled = rng.permutation(items)
        for j, src in enumerate(shuffled):
            dst = next(
                int(shuffled[(j + r) % len(items)])
                for r in range(1, len(items))
                if tasks[snaps[shuffled[(j + r) % len(items)]]["episode"]] != tasks[snaps[src]["episode"]]
            )
            assert snaps[dst]["k"] == snaps[src]["k"] == k
            swap[remap[src]] = remap[dst]
    assert (swap[1:] > 0).all() and np.array_equal(visible, visible[swap])
    return rows, remap, swap, raw, visible, prefill


@nnx.jit
def predict(model, obs, z, raw, visible, prefill, swap, ix, ages, key):
    """Same RGB, time, age and noise for all five probes. Return [B,traces,5] 14-D flow losses."""
    obs = model_lib.preprocess_observation(None, obs, train=False)
    kv, pm = model.encode(obs)

    def one(args):
        idx, age, seed = args
        k1, k2 = jax.random.split(seed)
        eps = jax.random.normal(k1, z.shape)
        t = jax.random.beta(k2, 1.5, 1, (B,)) * 0.999 + 0.001
        x = t[:, None, None] * eps + (1 - t[:, None, None]) * z
        h, m = raw[idx], visible[idx]
        target = (eps - z)[:, :, :14]

        def condition(v, a):
            return model.adapter(v, a, age)

        conds = jnp.stack(
            [
                condition(h, m),
                condition(h, jnp.zeros_like(m)),
                condition(raw[swap[idx]], m),
                condition(jnp.zeros_like(h), m),
                condition(prefill[idx], jnp.ones_like(m)),
            ]
        )

        def mse(c):
            v = model.velocity(obs, kv, pm, x, t, c).astype(jnp.float32)
            return jnp.mean(jnp.square(v[:, :, :14] - target), axis=(1, 2))

        return jax.lax.map(mse, conds)

    seeds = jax.random.split(key, ix.shape[1])
    return jnp.transpose(jax.lax.map(one, (ix.T, ages.T, seeds)), (2, 0, 1))


def summary(rows):
    """Use descriptive averages over nonempty pairs and within-episode means only."""
    mean = {n: float(np.mean([r[n] for r in rows])) for n in COLUMNS}
    return dict(
        pairs=len(rows),
        mse=mean,
        relative_gain_pct_vs_empty=100 * (1 - mean["matched"] / mean["empty"]),
        relative_gain_pct_vs_other=100 * (1 - mean["matched"] / mean["other_task"]),
    )


def main():
    """Evaluate one deployment lock; diagnostics use a different, fixed noise stream from model selection."""
    lock = json.loads((ROOT / "deployment.json").read_text())
    plan = json.loads((PROJ / "config/pairs.json").read_text())
    assert (
        audit(plan)
        and lock["data_hash"] == hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    )
    rows, remap, swap, raw, mask, pf = prepare(plan)
    rev = {v: k for k, v in remap.items()}
    model = DojoPolicy(0)
    tf = DojoTransforms()
    assert read_adapter(model, ROOT / lock["ema_file"]) == lock["sha256"]
    h = jnp.asarray(raw).view(jnp.bfloat16)
    v = jnp.asarray(mask)
    p = jnp.asarray(pf).view(jnp.bfloat16)
    d = jnp.asarray(swap)
    allrows = []
    selected = plan["snapshots"]
    for i in range(0, len(rows), B):
        group = rows[i : i + B]
        chunk = group + [group[-1]] * (B - len(group))
        obs, targets = tf.stack([prep(tf, r) for r in chunk])
        idx = np.array([[remap[x] for x in r["choices"]] for r in chunk], np.int32)
        age = np.array([r["age_steps"] for r in chunk], np.float32) / 25
        z = np.asarray(
            predict(
                model, obs, targets, h, v, p, d, idx, age, jax.random.fold_in(jax.random.key(PROBE_SEED), i)
            )
        )
        assert z.shape == (B, len(plan["traces"]), len(COLUMNS)) and np.isfinite(z).all()
        for row, r in enumerate(group):
            for t, x in enumerate(r["choices"]):
                if not x:
                    continue
                donor = rev[swap[remap[x]]]
                target = selected[x]
                assert target["episode"] == r["episode"] != selected[donor]["episode"]
                allrows.append(
                    dict(
                        episode=r["episode"],
                        task=r["task_index"],
                        t=r["t"],
                        trace=t,
                        prefix_k=target["k"],
                        anchor=target["anchor"],
                        age_steps=r["age_steps"][t],
                        donor_episode=selected[donor]["episode"],
                        donor_anchor=selected[donor]["anchor"],
                        **dict(zip(COLUMNS, z[row, t].tolist(), strict=True)),
                    )
                )
        if i % 80 == 0:
            print("checked", min(i + B, len(rows)), "/", len(rows), flush=True)
    assert len(allrows) == lock["validation"]["n_conditioned"]
    by_task = {
        str(i): summary([r for r in allrows if r["task"] == i]) for i in sorted({x["task"] for x in allrows})
    }
    by_length = {
        str(i): summary([r for r in allrows if r["prefix_k"] == i])
        for i in sorted({x["prefix_k"] for x in allrows})
    }
    out = PROJ / "logs/validation_probes.csv"
    csvfile(out, allrows)
    result = dict(
        checkpoint=lock["sha256"],
        step=lock["step"],
        probe_seed=PROBE_SEED,
        heldout_tasks=len(by_task),
        note="Post-selection diagnostic on the same demonstration split. Prefill uses the D adapter. No separately trained B or rollout claim.",
        raw_sha256=sha(out),
        by_task=by_task,
        by_length=by_length,
        **summary(allrows),
    )
    atomic(out.with_suffix(".json"), result)
    print("PASS observational interventions", summary(allrows), flush=True)


if __name__ == "__main__":
    main()
