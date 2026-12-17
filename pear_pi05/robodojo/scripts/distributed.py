"""Data-parallel cached pi0.5 flow matching with the original global batch and schedule."""

import time

from dojo_pi import DojoPolicy, DojoTransforms
from flow import (
    CFG,
    B,
    encode,
    micro,
    opt,
    split_model,
    tiny_batch_for_numerics,
    update,
)
from original_policy import jax, jnp, nnx, np


def count(t):
    return int(sum(v.size for v in jax.tree.leaves(t)))


def pack_params(tree):
    out = {}

    def rec(path, x):
        if isinstance(x, dict):
            for k, v in x.items():
                rec(path + [str(k)], v)
        else:
            out["/".join(path)] = np.asarray(x)

    rec([], tree.to_pure_dict()["adapter"])
    return out


def select(bank, rows, index, c):
    r = jax.tree.map(lambda v: v[index], rows)
    i = r.pop("selection")[jnp.arange(B), c]
    if "age_steps" in r:
        r["age"] = r.pop("age_steps")[jnp.arange(B), c].astype(jnp.float32) / 25.0
    r["hidden"] = bank["h"][i]
    r["mask"] = bank["mask"][i]
    return r


def make_step(graph, tx, n_devices):
    # Exactly 32 microbatches of 8 across all participating replicas.
    assert CFG["gradient_accumulation"] % n_devices == 0
    acc = CFG["gradient_accumulation"] // n_devices
    assert acc * n_devices * B == 256

    def train_step(state, frozen, bank, rows, stepkey):
        a, ema, opts = state
        key = jax.random.fold_in(stepkey, jax.lax.axis_index("data"))

        def run(i, carry):
            grad, metrics = carry
            k1, k2, k3 = jax.random.split(jax.random.fold_in(key, i), 3)
            ix = jax.random.randint(
                k1, (B,), 0, jnp.sum(rows["valid"]) if "valid" in rows else rows["actions"].shape[0]
            )
            c = jax.random.randint(k2, (B,), 0, rows["selection"].shape[1])
            batch = select(bank, rows, ix, c)
            (value, (num, cond)), g = micro(graph, a, frozen, batch, k3)
            return jax.tree.map(jnp.add, grad, g), metrics + jnp.stack([value, num / B, cond])

        agg, metrics = jax.lax.fori_loop(0, acc, run, (jax.tree.map(jnp.zeros_like, a), jnp.zeros(3)))
        g, metrics = jax.lax.pmean((jax.tree.map(lambda x: x / acc, agg), metrics / acc), "data")
        a, ema, opts, norm = update(tx, a, ema, opts, g)
        return (a, ema, opts), jnp.concatenate([metrics, jnp.array([norm])])

    return jax.pmap(train_step, axis_name="data", in_axes=(0, 0, 0, 0, None), donate_argnums=(0,))


def replicate(state):
    return jax.device_put_replicated(state, jax.local_devices())


def cpu_copy(x):
    return jax.device_get(jax.tree.map(lambda a: a[0], x))


def shard(rows):
    devices = jax.local_devices()
    n = len(devices)
    batches = [jax.tree.map(lambda arr: np.array(arr[i::n]), rows) for i in range(n)]
    return jax.device_put_sharded(batches, devices)


def numerical_parallel():
    p = DojoPolicy(0)
    tf = DojoTransforms()
    (obs, actions), h, m, age = tiny_batch_for_numerics(tf)
    kv, pm = nnx.jit(encode)(p, obs)
    g, a, f = split_model(p)
    tx, _ = opt()
    train = make_step(g, tx, jax.local_device_count())
    s = replicate((a, a, tx.init(a)))
    tab = dict(kv=kv, pm=pm, state=obs.state, age=age, actions=actions, selection=jnp.arange(B)[:, None])
    data = replicate(tab)
    bank = dict(h=h, mask=m)
    # Compile/test one full global update and check replica agreement. No experimental weights saved.
    t = time.monotonic()
    s, metrics = train(s, replicate(f), replicate(bank), data, jax.random.key(0))
    v = np.asarray(metrics)
    print(
        "global batch",
        CFG["effective_batch_size_per_run"],
        "devices",
        jax.local_device_count(),
        "replicated metrics",
        v.tolist(),
        "seconds incl compile",
        time.monotonic() - t,
        flush=True,
    )
    assert (v[:, 3] > 0).all() and np.allclose(v, v[0]) and np.isfinite(v).all()
    d = pack_params(cpu_copy(s[0]))
    assert np.linalg.norm(d["output/kernel"]) > 0
    print(
        "trainable",
        count(a),
        "frozen",
        count(f),
        "peak",
        (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use"),
    )
    print("PASS distributed flow gradient and optimizer update")


if __name__ == "__main__":
    numerical_parallel()
