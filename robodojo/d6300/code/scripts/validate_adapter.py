"""Fixed 10-lane, 50-step action counterfactual on held-out demos. A diagnostic, never an evaluation trial."""

import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np

from dojo_pi import DojoPolicy, DojoTransforms
from pairing import OBS, S2, audit
from runtime import PROJ, atomic, sha
from select_ema import ROOT, lock_ema
from serve_pi05 import compile_policy, read_adapter


def heldout(plan):
    """Return ten independent causal [32,5120] BF16 windows on held-out trajectories only."""
    candidates = {}
    for r in plan["samples"]:
        if r["split"] != "val" or r["t"] == 0 or r["t"] % 50:
            continue
        if r["task_index"] in candidates:
            continue
        for j, id_ in enumerate(r["choices"]):
            if id_ > 0:
                snap = plan["snapshots"][id_]
                if snap["k"] < 16:
                    continue
                assert snap["episode"] == r["episode"] and r["t"] > snap["anchor"]
                candidates[r["task_index"]] = (r, j, snap)
                break
    assert len(candidates) >= 10
    return [candidates[k] for k in sorted(candidates)[:10]]


def validate():
    lock = lock_ema()
    plan = json.loads((PROJ / "config/pairs.json").read_text())
    assert audit(plan) and plan["verified_shards"]
    assert hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() == lock["data_hash"]
    sims = heldout(plan)
    h = np.zeros((10, 32, 5120), np.uint16)
    mask = np.zeros((10, 32), bool)
    age = np.zeros(10, np.float32)
    policy = DojoPolicy(0)
    tf = DojoTransforms()
    rows = []
    for i, (r, j, snap) in enumerate(sims):
        input_file = OBS / f"{r['name']}.npz"
        assert sha(input_file) == plan["observation_sha256"][r["name"]]
        with np.load(input_file, allow_pickle=False) as d:
            rows.append(tf.one(d["images"], d["state"], str(d["instruction"])))
        path = S2 / snap["path"]
        assert sha(path) == snap["sha256"]
        with np.load(path, allow_pickle=False) as d:
            h[i], mask[i] = d["hidden"], d["attention_mask"]
        age[i] = r["age_steps"][j] / 25
    obs, _ = tf.stack(rows)
    noise = jax.random.normal(jax.random.key(827), (10, 50, 32))
    predict = compile_policy()

    def action(raw, visible):
        normalized = predict(
            policy, obs, jnp.asarray(raw).view(jnp.bfloat16), jnp.asarray(visible), jnp.asarray(age), noise
        )
        native = tf.output(obs.state, np.asarray(normalized))
        assert native.shape == (10, 50, 14) and np.isfinite(native).all()
        return native

    no_mask = np.zeros_like(mask)
    zero = action(np.zeros_like(h), no_mask)
    loaded = read_adapter(policy, ROOT / lock["ema_file"])
    assert loaded == lock["sha256"]
    fallback = action(h, no_mask)
    actual = action(h, mask)
    other = action(np.roll(h, 1, axis=0), np.roll(mask, 1, axis=0))
    again = action(h, mask)
    assert np.array_equal(fallback, zero) and np.array_equal(actual, again)

    def change(a, b):
        delta = (a - b).astype(np.float64)
        return dict(
            rms=float(np.sqrt((delta**2).mean())),
            max_abs=float(abs(delta).max()),
            changed_lanes=int((abs(delta).max(axis=(1, 2)) > 0).sum()),
        )

    out = dict(
        checkpoint=loaded,
        training_steps=lock["training_steps"],
        selected_step=lock["step"],
        rows=[r["name"] for r, j, snap in sims],
        prefix_lengths=[s["k"] for r, j, s in sims],
        age_control_seconds=age.tolist(),
        fallback_vs_A=change(fallback, zero),
        D_vs_fallback=change(actual, fallback),
        D_vs_rotated_content=change(actual, other),
        identical_repeat=change(actual, again),
        flow_steps=10,
        native_shape=list(actual.shape),
        note="Functional sensitivity only. Fixed real images, state, language, age and noise. No success metric.",
    )
    assert out["D_vs_fallback"]["rms"] > 0 and out["D_vs_rotated_content"]["rms"] > 0
    atomic(PROJ / "logs/deployment_action_check.json", out)
    print("PASS conditioned action diagnostic", json.dumps(out))


if __name__ == "__main__":
    validate()
