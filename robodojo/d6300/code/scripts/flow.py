"""Exact gradient of native 50-step X5 demonstrator flow loss into the AsyncRL D adapter."""

import json
import time
from typing import Any

import optax

from dojo_pi import DojoPolicy, DojoTransforms
from original_policy import jax, jnp, model_lib, nnx, np
from runtime import PROJ

CFG = json.loads((PROJ / "config/dojo.json").read_text())
B = CFG["batch_size_per_device"]


def opt():
    c = CFG
    lr = optax.warmup_cosine_decay_schedule(
        init_value=c["learning_rate"] / (c["warmup_steps"] + 1),
        peak_value=c["learning_rate"],
        warmup_steps=c["warmup_steps"],
        decay_steps=c["decay_steps"],
        end_value=c["decay_learning_rate"],
    )
    tx = optax.chain(
        optax.clip_by_global_norm(c["gradient_clip"]),
        optax.adamw(lr, b1=c["adam_b1"], b2=c["adam_b2"], eps=c["adam_eps"], weight_decay=c["weight_decay"]),
    )
    return tx, lr


def encode(model, obs):
    # Cache the frozen vision/language stack, never an adapter output.
    obs = model_lib.preprocess_observation(None, obs, train=False)
    kv, pm = model.encode(obs)
    return jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), kv), pm


def adapter_filter(path, v):
    return "adapter" in path and nnx.filterlib.OfType(nnx.Param)(path, v)


def split_model(model) -> tuple[Any, Any, Any]:
    graph, adapter, frozen = nnx.split(model, adapter_filter, ...)
    return graph, adapter, frozen


def loss(graph, pars, frozen, rows, key):
    p = nnx.merge(graph, pars, frozen)
    kv = jax.tree.map(lambda v: jnp.swapaxes(v, 0, 1), rows["kv"])
    z = rows["actions"]
    h = rows["hidden"]
    m = rows["mask"]
    age = rows["age"]
    k1, k2, k3 = jax.random.split(key, 3)
    noise = jax.random.normal(k1, z.shape)
    time = jax.random.beta(k2, 1.5, 1, (z.shape[0],)) * 0.999 + 0.001
    gate = jax.random.uniform(k3, (z.shape[0],)) >= CFG["empty_condition_probability"]
    m = m & gate[:, None]
    cond = p.adapter(h, m, age)
    xt = time[:, None, None] * noise + (1 - time[:, None, None]) * z
    # Pi0.5 embeds state in the prefix. Suffix does not read an observation argument.
    v = p.velocity(
        model_lib.Observation(images={}, image_masks={}, state=rows["state"]), kv, rows["pm"], xt, time, cond
    )
    errors = jnp.mean(jnp.square(v - (noise - z)), (-1, -2))
    return errors.mean(), (m.any(-1).sum(), jnp.mean(cond**2))


def micro(graph, pars, frozen, rows, key):
    return jax.value_and_grad(lambda w: loss(graph, w, frozen, rows, key), has_aux=True)(pars)


def update(tx, pars, ema, opts, g):
    norm = optax.global_norm(g)
    delta, opts = tx.update(g, opts, pars)
    pars = optax.apply_updates(pars, delta)
    ema = jax.tree.map(lambda old, new: old * CFG["ema_decay"] + new * (1 - CFG["ema_decay"]), ema, pars)
    return pars, ema, opts, norm


def tiny_batch_for_numerics(tf):
    # One real microbatch, for cost and gradient instrumentation only. Never saved as a trained model.
    rows = []
    h = []
    m = []
    ages = []
    for i, (e, t) in enumerate(
        [(1, 250), (1, 300), (1, 350), (1, 400), (1, 450), (1, 500), (2, 300), (2, 350)]
    ):
        with np.load(PROJ / f"cache/observations/ep{e:04d}_f{t:04d}.npz") as d:
            rows.append(tf.one(d["images"], d["state"], d["instruction"], d["actions"]))
        path = PROJ / f"cache/pear/ep{e:04d}_f0000"
        idx = json.loads((path / "index.json").read_text())
        snap = [
            s for s in idx["snapshots"] if s["kind"].startswith("prefix_") and s["available_after"] <= t / 25
        ][-1]
        with np.load(path / snap["file"]) as a:
            h.append(a["hidden"])
            m.append(a["attention_mask"])
        ages.append(t / 25)
    return (
        tf.stack(rows),
        jnp.asarray(np.stack(h)).view(jnp.bfloat16),
        jnp.asarray(np.stack(m)),
        jnp.asarray(ages),
    )


def benchmark():
    tf = DojoTransforms()
    p = DojoPolicy(0)
    print("loaded", flush=True)
    (obs, actions), h, m, age = tiny_batch_for_numerics(tf)
    kv, pm = nnx.jit(encode)(p, obs)
    print("kv", [(v.shape, v.dtype) for v in kv], pm.shape, "action", actions.shape, flush=True)
    rows = dict(state=obs.state, kv=kv, pm=pm, actions=jnp.asarray(actions), hidden=h, mask=m, age=age)
    graph, a, f = split_model(p)
    print(
        "params", sum(v.size for v in jax.tree.leaves(a)), sum(v.size for v in jax.tree.leaves(f)), flush=True
    )
    step = jax.jit(lambda a, f, x, k: micro(graph, a, f, x, k))
    key = jax.random.key(0)
    result = step(a, f, rows, key)
    print("stats", jax.device_get(result[0]), "norm", float(optax.global_norm(result[1])), flush=True)
    assert 0 < float(optax.global_norm(result[1])) < 1e4
    t = time.monotonic()
    for j in range(CFG["gradient_accumulation"]):
        result = step(a, f, rows, jax.random.fold_in(key, j))
    jax.block_until_ready(result)
    elapsed = time.monotonic() - t
    print("gradient seconds per global batch on one device", elapsed, flush=True)
    print("memory", jax.devices()[0].memory_stats())


if __name__ == "__main__":
    benchmark()
