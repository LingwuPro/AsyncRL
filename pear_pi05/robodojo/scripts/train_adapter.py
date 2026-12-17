"""30,000-step AsyncRL-D training on the RoboDojo-native pi0.5 (seed 0)."""

import argparse
import hashlib
import json
import math
import os
import pickle
import tempfile
import time
from pathlib import Path

from control_groups import adapter_dir, config_file, training_method
from distributed import count, cpu_copy, make_step, pack_params, replicate
from dojo_ipc import log
from dojo_pi import DojoPolicy, DojoTransforms
from flow import CFG, B, opt, split_model
from original_policy import jax, jnp, np
from pairing import build, group_episodes, sha
from runtime import PROJ, RAM, atomic
from training_data import make_validation, prepare, validation_report

METHOD = training_method()
DEFAULT = adapter_dir(METHOD)


def save(path, step, state, recipe):
    a, ema, opts = cpu_copy(state)
    path.mkdir(parents=True, exist_ok=True)
    tmp = path / "resume.tmp"
    with tmp.open("wb") as f:
        pickle.dump(dict(step=step, recipe=recipe, state=(a, ema, opts)), f, protocol=5)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path / "resume.pkl")
    out = path / f"ema_{step:06d}.npz"
    with tmp.open("wb") as f:
        np.savez(f, **pack_params(ema))
    os.replace(tmp, out)
    atomic(out.with_suffix(".json"), dict(step=step, sha256=sha(out), recipe=recipe))
    return out


def restore(path, recipe, prototype):
    with (path / "resume.pkl").open("rb") as f:
        checkpoint = pickle.load(f)
    assert checkpoint["recipe"] == recipe and 0 < checkpoint["step"] <= CFG["optimizer_updates"]
    s = checkpoint["state"]
    assert jax.tree.structure(s) == jax.tree.structure(prototype)
    for v, w in zip(jax.tree.leaves(s), jax.tree.leaves(prototype), strict=True):
        assert v.shape == w.shape and v.dtype == w.dtype
    return int(checkpoint["step"]), replicate(jax.tree.map(jnp.asarray, s))


def run(plan, path, seed, resume, check=False):
    assert plan.get("method", "D") == METHOD
    if not check:
        assert plan["verified_shards"]
    tf = DojoTransforms()
    model = DojoPolicy(seed)
    graph, a, f = split_model(model)
    tx, schedule = opt()
    init = (a, a, tx.init(a))
    recipe = dict(
        method=METHOD,
        seed=seed,
        base="pi05jax_robodojo_59999",
        optimizer_steps=CFG["optimizer_updates"],
        schedule_sha256=sha(PROJ / "config/dojo.json"),
        pi05_sha_manifest=sha(RAM / "pi05/SHA256SUMS"),
        global_batch=256,
        microbatch=B,
        trainable=count(a),
        frozen_s1=count(f),
        horizon=50,
        data_hash=hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
        replicas=jax.local_device_count(),
        hardware=[str(i.device_kind) for i in jax.local_devices()],
        xla=os.environ.get("XLA_FLAGS"),
        fixed_images="pretrained_eval_preprocess",
        adapter="only",
        ema_decay=CFG["ema_decay"],
        microbatches_per_device=CFG["gradient_accumulation"] // jax.local_device_count(),
        selection_sha256=sha(config_file("selection_rule", METHOD)),
        timing_trajectories=len(plan["traces"]),
        train_demos=len({r["episode"] for r in plan["samples"] if r["split"] == "train"}),
        val_demos=len({r["episode"] for r in plan["samples"] if r["split"] == "val"}),
    )
    assert (
        count(a) == 3160576 and recipe["optimizer_steps"] == 30000 and CFG["gradient_accumulation"] * B == 256
    )
    print("recipe", json.dumps(recipe), flush=True)
    path.mkdir(parents=True, exist_ok=True)
    if resume:
        first, s = restore(path, recipe, init)
    else:
        assert not (path / "resume.pkl").exists()
        first = 0
        s = replicate(init)
    train, val, bank = prepare(model, tf, plan, seed)
    frozen = replicate(f)
    trainer = make_step(graph, tx, jax.local_device_count())
    val_fn = make_validation(graph)

    def validate(state):
        return validation_report(val_fn, state[1], frozen, bank, val)

    def advance(state, i):
        return trainer(state, frozen, bank, train, jax.random.fold_in(jax.random.key(seed), i))

    report = validate(s)
    print("begin validation", report, flush=True)
    if first == 0:
        assert report["velocity_change_rms"] == 0
    if check:
        # Numerical unit test: real batch, full native schedule, two branches of the same optimizer state.
        # This path never writes a deployable experiment, and never updates any formal counters.
        assert not resume
        x, m = advance(s, 0)
        assert float(m[0, 3]) > 0
        save(path, 1, x, recipe)
        step, restored = restore(path, recipe, init)
        assert step == 1
        x, m1 = advance(x, 1)
        t = time.monotonic()
        restored, m2 = advance(restored, 1)
        jax.block_until_ready(restored)
        assert np.array_equal(np.asarray(m1), np.asarray(m2))
        for v, w in zip(jax.tree.leaves(cpu_copy(x)), jax.tree.leaves(cpu_copy(restored)), strict=True):
            assert np.array_equal(v, w)
        print(
            "PASS resumed identical gradients, parameters, EMA and Adam moments",
            np.asarray(m1)[0].tolist(),
            "two updates wall",
            time.monotonic() - t,
        )
        return
    atomic(path / "recipe.json", recipe)
    metrics = path / "metrics.jsonl"
    validation = path / "validation.jsonl"
    if resume:
        for p in [metrics, validation]:
            if p.exists():
                entries = [
                    v for v in p.read_text().splitlines() if v.strip() and json.loads(v)["step"] <= first
                ]
                p.write_text("\n".join(entries) + "\n")
    else:
        log(validation, event="validation", step=0, **report)
    start = t0 = time.monotonic()
    recent = []
    prev = first
    for i in range(first, CFG["optimizer_updates"]):
        s, m = advance(s, i)
        step = i + 1
        recent.append(m)
        if step in (1, 2, 5, 10) or step % 25 == 0:
            nums = np.stack([np.asarray(a)[0] for a in recent])
            if not np.isfinite(nums).all():
                raise FloatingPointError(step)
            x, y, c, g = map(float, nums.mean(0))
            assert y > 0 and g > 0
            record = dict(
                step=step,
                from_step=prev,
                loss=x,
                conditioned_frac=y,
                grad_norm=g,
                condition_rms=math.sqrt(c),
                lr=float(schedule(i)),
                samples=step * 256,
                wall=time.time(),
                elapsed_since_resume=time.monotonic() - start,
                seconds_per_update=(time.monotonic() - t0) / (step - prev),
            )
            log(metrics, event="updates", **record)
            if step % 100 == 0 or step <= 10:
                print(json.dumps(record), flush=True)
            if step % CFG["save_interval"] == 0 or step == CFG["optimizer_updates"]:
                file = save(path, step, s, recipe)
                report = validate(s)
                log(validation, event="validation", step=step, **report)
                print("saved", file.name, report, flush=True)
                if step == CFG["optimizer_updates"]:
                    assert report["condition_rms"] > 0 and report["velocity_change_rms"] > 0
                    atomic(
                        path / "complete.json",
                        dict(**recipe, step=step, ema_file=file.name, sha256=sha(file), validation=report),
                    )
            t0 = time.monotonic()
            prev = step
            recent = []


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", type=Path, default=config_file("pairs", METHOD))
    p.add_argument("--output", type=Path, default=DEFAULT)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check-resume", action="store_true")
    args = p.parse_args()
    if args.check_resume:
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
            run(build(group_episodes(2), formal=False), Path(td), 0, False, True)
    else:
        run(json.loads(args.pairs.read_text()), args.output, 0, args.resume)
