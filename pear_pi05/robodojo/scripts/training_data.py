"""Frozen visual-prefix caching, with complete 50-action targets and independent causal D snapshots."""

import time
from concurrent.futures import ThreadPoolExecutor

from distributed import replicate, select
from flow import B, encode
from original_policy import jax, jnp, model_lib, nnx, np
from pairing import OBS, S2, audit, sha


def to_bank(plan):
    keys = plan["snapshots"]
    h = np.zeros((len(keys), 32, 5120), np.uint16)
    m = np.zeros((len(keys), 32), bool)

    def read(i):
        s = keys[i]
        path = S2 / s["path"]
        assert sha(path) == s["sha256"]
        with np.load(path, allow_pickle=False) as arr:
            assert arr["hidden"].dtype == np.uint16
            h[i] = arr["hidden"]
            m[i] = arr["attention_mask"]
            assert m[i].sum() == (32 if s.get("kind") == "prefill" else min(32, s["k"])) and np.array_equal(arr["token_ids"] >= 0, m[i])
            assert (h[i, ~m[i]] == 0).all() and (h[i, m[i]] != 0).any()

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(read, range(1, len(keys))))
    assert not np.any((h & 0x7F80) == 0x7F80)
    return replicate(dict(h=h.view(jnp.bfloat16), mask=m))


def frozen_encoder(graph):
    return jax.pmap(lambda state, obs: encode(nnx.merge(graph, state), obs), in_axes=(0, 0))


def prep(tf, r):
    with np.load(OBS / (r["name"] + ".npz"), allow_pickle=False) as data:
        assert int(data["episode"]) == r["episode"] and int(data["step"]) == r["t"]
        assert str(data["split"]) == r["split"] and int(data["task_index"]) == r["task_index"]
        assert data["actions"].shape == (50, 14) and data["state"].shape == (14,)
        obs = tf.one(data["images"], data["state"], str(data["instruction"]), data["actions"])
    return obs


def encode_split(name, plan, tf, encode_fn, model_state, seed):
    allrows = [r for r in plan["samples"] if r["split"] == name]
    perm = np.random.default_rng(seed).permutation(len(allrows))
    rows = [allrows[i] for i in perm]
    n = len(rows)
    nd = jax.local_device_count()
    assert n >= nd
    t = time.monotonic()
    data = None
    # Deterministic, near-even shards. Padded terminal lanes are never sampled or scored.
    blocks = (n + nd * B - 1) // (nd * B)

    # Donate each shard when appending a block to avoid doubling peak KV memory during concatenation.
    def reserve(shard):
        return jax.tree.map(lambda v: jnp.zeros((blocks * B, *v.shape[1:]), v.dtype), shard)

    def insert(target, src, block):
        return jax.tree.map(
            lambda x, y: jax.lax.dynamic_update_slice_in_dim(x, y, block * B, axis=0), target, src
        )

    allocate = jax.pmap(reserve)
    write = jax.pmap(insert, in_axes=(0, 0, None), donate_argnums=(0,))

    def one_chunk(idx):
        ids = np.arange(idx * nd * B, (idx + 1) * nd * B)
        chunk = [rows[i % n] for i in ids]
        return ids, chunk

    def reshape(v):
        return v.reshape(B, nd, *v.shape[1:]).swapaxes(0, 1)

    with ThreadPoolExecutor(6) as pool:

        def submit(i):
            ids, chunk = one_chunk(i)
            return ids, chunk, [pool.submit(prep, tf, r) for r in chunk]

        nextdata = submit(0)
        for j in range(blocks):
            ids, chunk, jobs = nextdata
            if j + 1 < blocks:
                nextdata = submit(j + 1)
            obs, actions = tf.stack([f.result() for f in jobs])
            kv, pm = encode_fn(model_state, jax.tree.map(reshape, obs))
            other = dict(
                state=obs.state,
                actions=actions,
                valid=ids < n,
                selection=np.array([r["choices"] for r in chunk], np.int32),
                age_steps=np.array([r["age_steps"] for r in chunk], np.int32),
            )

            def device(x):
                arr = reshape(x)
                return jax.device_put_sharded(list(arr), jax.local_devices())

            chunk_arrays = jax.tree.map(device, other)
            block = dict(kv=kv, pm=pm, **chunk_arrays)
            if data is None:
                data = allocate(block)
            data = write(data, block, j)
            if j % 10 == 0 or j + 1 == blocks:
                jax.block_until_ready(kv)
                print(
                    "encode",
                    name,
                    j + 1,
                    "/",
                    blocks,
                    "rows",
                    n,
                    "elapsed",
                    round(time.monotonic() - t, 2),
                    flush=True,
                )
    assert data is not None
    jax.block_until_ready(data)
    assert int(np.asarray(data["valid"]).sum()) == n
    active = np.asarray(data["valid"])
    ids = np.arange(nd * blocks * B).reshape(-1, nd).T
    assert np.array_equal(active, ids < n)
    assert np.array_equal(
        np.asarray(data["selection"])[active], np.asarray([r["choices"] for r in rows])[ids[active]]
    )
    print("cache", name, n, "bytes", sum(x.size * x.dtype.itemsize for x in jax.tree.leaves(data)), flush=True)
    return data


def prepare(p, tf, plan, seed):
    assert audit(plan)
    bank = to_bank(plan)
    graph, state = nnx.split(p)
    fn = frozen_encoder(graph)
    rs = replicate(state)
    train = encode_split("train", plan, tf, fn, rs, seed)
    val = encode_split("val", plan, tf, fn, rs, seed + 1)
    return train, val, bank


def make_validation(graph):
    # Fixed paired flow residual with identical noise, timestep, images and proprio.
    def eval_replica(a, f, bank, rows, k, shift):
        p = nnx.merge(graph, a, f)
        k = jax.random.fold_in(k, jax.lax.axis_index("data"))

        def one(j, acc):
            ix = j * B + jnp.arange(B)
            trace = (ix + shift) % rows["selection"].shape[1]
            r = select(bank, rows, ix, trace)
            valid = r["valid"] & r["mask"].any(-1)
            k1, k2 = jax.random.split(jax.random.fold_in(k, j))
            z = r["actions"]
            noise = jax.random.normal(k1, z.shape)
            t = jax.random.beta(k2, 1.5, 1, (B,)) * 0.999 + 0.001
            x = t[:, None, None] * noise + (1 - t[:, None, None]) * z
            kv = jax.tree.map(lambda y: jnp.swapaxes(y, 0, 1), r["kv"])
            obs = model_lib.Observation(images={}, image_masks={}, state=r["state"])
            cond = p.adapter(r["hidden"], r["mask"], r["age"])

            def velocity(c):
                return p.velocity(obs, kv, r["pm"], x, t, c).astype(jnp.float32)[:, :, :14]

            base = velocity(jnp.zeros_like(cond))
            d = velocity(cond)
            target = (noise - z)[:, :, :14]

            def err(v):
                return (jnp.mean(v**2, (1, 2)) * valid).sum()

            return acc + jnp.stack(
                [
                    valid.sum(),
                    err(base - target),
                    err(d - target),
                    err(d - base),
                    (jnp.mean(cond**2, -1) * valid).sum(),
                ]
            )

        totals = jax.lax.fori_loop(0, rows["valid"].shape[0] // B, one, jnp.zeros(5))
        return jax.lax.psum(totals, "data")

    return jax.pmap(eval_replica, axis_name="data", in_axes=(0, 0, 0, 0, None, None))


def validation_report(eval_fn, states, frozen, bank, rows):
    n_traces = rows["selection"].shape[-1]
    metrics = [
        np.asarray(eval_fn(states, frozen, bank, rows, jax.random.key(8127 + i), i))[0] for i in range(n_traces)
    ]
    vals = np.sum(metrics, axis=0, dtype=np.float64)
    n = int(vals[0])
    assert n > 0 and np.isfinite(vals).all()
    return dict(
        n_conditioned=n,
        trace_count=n_traces,
        empty_mse=float(vals[1] / n),
        conditioned_mse=float(vals[2] / n),
        velocity_change_rms=float(np.sqrt(vals[3] / n)),
        condition_rms=float(np.sqrt(vals[4] / n)),
    )
