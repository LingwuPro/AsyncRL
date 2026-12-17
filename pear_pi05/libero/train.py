"""Matched-budget action-expert training with causally available raw hidden caches."""

import argparse
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from data import read_sample
from flax import nnx
from policy import ConditionedPolicy, PolicyTransforms, load_policy, trainable
from protocol import read_snapshot, select_available

ROOT = Path(__file__).resolve().parent

# Policy and microbatch [B,...] -> scalar mean loss and unmodified raw gradients.
@nnx.jit
def gradients(model: ConditionedPolicy, rng: jax.Array, observation: Any, actions: jax.Array,
              action_mask: jax.Array, hidden: jax.Array, mask: jax.Array, age: jax.Array) -> tuple[Any, Any]:
    return nnx.value_and_grad(ConditionedPolicy.loss, argnums=nnx.DiffState(0, trainable))(
        model, rng, observation, actions, action_mask, hidden, mask, age,
    )


# Two gradient trees -> summed tree without updating Adam moments.
@jax.jit
def accumulate(left: Any, right: Any) -> Any:
    return jax.tree.map(jnp.add, left, right)


# Accumulated raw gradients -> one clipped Adam update and one EMA update.
@nnx.jit
def apply_update(optimizer: Any, summed: Any, count: int, decay: float) -> tuple[Any, Any, Any, Any]:
    mean = jax.tree.map(lambda value: value / count, summed)
    norm = optax.global_norm(mean)
    adapter_norm = optax.global_norm(mean.filter(lambda path, value: "adapter" in path))
    proprio_norm = optax.global_norm(mean.filter(lambda path, value: "proprio" in path))
    expert_norm = optax.global_norm(mean.filter(lambda path, value: "base" in path))
    optimizer.update(mean)
    ema = nnx.state(optimizer.ema_parameters)
    values = jax.tree.map(
        lambda old, new: decay * old + (1 - decay) * new,
        ema.to_pure_dict(), nnx.state(optimizer.model, trainable).to_pure_dict(),
    )
    ema.replace_by_pure_dict(values)
    nnx.update(optimizer.ema_parameters, ema)
    return norm, adapter_norm, proprio_norm, expert_norm


# Optimizer and deterministic RNG states -> atomic resumable checkpoint, excluding frozen base weights.
def save_checkpoint(path: Path, optimizer: Any, step: int, rng_state: dict[str, Any], config: dict[str, Any]) -> None:
    payload = {
        "step": step, "config": config, "rng_state": rng_state,
        "parameters": jax.device_get(nnx.state(optimizer.model, trainable).to_pure_dict()),
        "opt_state": jax.device_get(optimizer.opt_state),
        "optimizer_step": jax.device_get(optimizer.step.value),
        "ema_parameters": jax.device_get(nnx.state(optimizer.ema_parameters).to_pure_dict()),
    }
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(payload, stream, protocol=5)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    immutable = path.with_name(f"checkpoint-{step:06d}.pkl")
    if step == config["runtime_acceptance_updates"] and not immutable.exists():
        os.link(path, immutable)


# Trusted local checkpoint -> restored trainable parameters, Adam state and sampling generator.
def restore_checkpoint(path: Path, optimizer: Any, rng: np.random.Generator, config: dict[str, Any]) -> int:
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    assert payload["config"] == config, "Resume configuration differs"
    state = nnx.state(optimizer.model, trainable)
    state.replace_by_pure_dict(jax.tree.map(jnp.asarray, payload["parameters"]))
    nnx.update(optimizer.model, state)
    assert jax.tree.structure(optimizer.opt_state) == jax.tree.structure(payload["opt_state"])
    for variable, value in zip(jax.tree.leaves(optimizer.opt_state), jax.tree.leaves(payload["opt_state"]), strict=True):
        variable.value = jnp.asarray(value)
    optimizer.step.value = jnp.asarray(payload["optimizer_step"])
    ema = nnx.state(optimizer.ema_parameters)
    ema.replace_by_pure_dict(jax.tree.map(jnp.asarray, payload["ema_parameters"]))
    nnx.update(optimizer.ema_parameters, ema)
    rng.bit_generator.state = payload["rng_state"]
    return payload["step"]


# Raw cache directories -> validated observation manifests and ordered prefix snapshots.
def load_caches(root: Path, config: dict[str, Any]) -> list[dict[str, Any]]:
    records = []
    for path in sorted(root.glob("*/index.json")):
        index = json.loads(path.read_text())
        assert index["configuration"]["pear_revision"] == config["pear_revision"]
        assert index["configuration"]["dataset_revision"] == config["dataset_revision"]
        assert index["configuration"]["prompt_version"] == config["prompt_version"]
        assert index["observation"]["source_demo"] < 40
        records.append({**index["observation"], "snapshots": [read_snapshot(path.parent / row["path"]) for row in index["snapshots"]]})
    if not records:
        raise ValueError(f"No completed raw hidden caches in {root}")
    return records


# Policy and normal reference configuration -> Adam/EMA state and the unchanged LR schedule.
def make_optimizer(model: Any, config: dict[str, Any]) -> tuple[Any, Any]:
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=config["learning_rate"] / (config["warmup_steps"] + 1),
        peak_value=config["learning_rate"], warmup_steps=config["warmup_steps"],
        decay_steps=config["decay_steps"], end_value=config["decay_learning_rate"],
    )
    optimizer = nnx.Optimizer(model, optax.chain(
        optax.clip_by_global_norm(config["gradient_clip"]),
        optax.adamw(schedule, b1=config["adam_b1"], b2=config["adam_b2"],
                    eps=config["adam_eps"], weight_decay=config["weight_decay"]),
    ), wrt=trainable)
    optimizer.ema_parameters = nnx.Dict(jax.tree.map(nnx.Variable, nnx.state(model, trainable).to_pure_dict()))
    return optimizer, schedule


# Normal reference recipe -> resumable updates with unchanged global batch and total budget.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=("A", "B", "C", "D"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cache", type=Path, default=Path("work_dirs/cache"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path(os.environ.get("ASYNC_BASE_CHECKPOINT", "../../../mr-starvla/work_dirs/astra_deploy/models/checkpoints/pi05_libero")))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--checkpoint-boundary", type=int)
    args = parser.parse_args()
    for name in ("cache", "output", "checkpoint", "resume"):
        value = getattr(args, name)
        if value is not None and not value.is_absolute():
            setattr(args, name, (ROOT / value).resolve())
    config = json.loads((ROOT / "configs/pilot.json").read_text())
    config.update(condition=args.condition, seed=args.seed, base_checkpoint=str(args.checkpoint.resolve()))
    assert config["batch_size_per_device"] * config["gradient_accumulation"] == config["effective_batch_size_per_run"]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    caches = [] if args.condition == "A" else load_caches(args.cache, config)
    cache_lookup = {(row["source_file"], row["source_demo"]): row for row in caches}
    episodes = [row for row in json.loads((ROOT / "work_dirs/data_manifest.json").read_text())["episodes"] if row["split"] == "train"]
    assert len(episodes) == 400
    transforms = PolicyTransforms(args.checkpoint)
    model = load_policy(args.checkpoint, args.seed, args.condition)
    optimizer, schedule = make_optimizer(model, config)
    rng = np.random.default_rng(args.seed)
    first_step = restore_checkpoint(args.resume, optimizer, rng, config) if args.resume else 0
    metrics_path = args.output / "metrics.jsonl"
    if metrics_path.exists():
        if args.resume is None:
            raise FileExistsError("Existing metrics require an explicit resume checkpoint")
        previous = metrics_path.read_text()
        metrics_path.with_name(f"metrics_before_resume_{time.time_ns()}.jsonl").write_text(previous)
        retained = [line for line in previous.splitlines() if json.loads(line)["optimizer_step"] <= first_step]
        metrics_path.write_text("\n".join(retained) + ("\n" if retained else ""))
    parameter_count = sum(value.size for value in jax.tree.leaves(nnx.state(model, trainable)))
    print(json.dumps({"event": "training_start", "condition": args.condition, "seed": args.seed,
                      "trainable_parameters": parameter_count, "resume_step": first_step}), flush=True)
    boundary = args.checkpoint_boundary if args.checkpoint_boundary is not None else config["optimizer_updates"]
    assert first_step <= boundary <= config["optimizer_updates"]
    with metrics_path.open("a") as log:
        for step in range(first_step, boundary):
            start = time.monotonic()
            summed = None
            losses = []
            sample_records = []
            for micro in range(config["gradient_accumulation"]):
                observations, actions_batch, masks, hidden_batch, token_masks, ages = [], [], [], [], [], []
                for _ in range(config["batch_size_per_device"]):
                    episode = episodes[int(rng.integers(len(episodes)))]
                    source = Path(episode["file"])
                    target_step = int(rng.integers(1, episode["length"]))
                    sample = read_sample(source, episode["demo"], target_step)
                    anchor = cache_lookup.get((str(source), episode["demo"]))
                    available = anchor is not None and target_step >= anchor["step"]
                    elapsed = (target_step - anchor["step"]) * config["control_period_seconds"] if available else 0.0
                    snapshot = select_available(anchor["snapshots"], elapsed, args.condition) if available else None
                    empty = rng.random() < config["empty_condition_probability"]
                    hidden = np.zeros((32, 5120), dtype=np.float32)
                    mask = np.zeros(32, dtype=bool)
                    if snapshot is not None and not empty:
                        hidden, mask = snapshot.hidden, snapshot.attention_mask
                    observation, actions = transforms.prepare(sample)
                    observations.append(observation)
                    actions_batch.append(actions)
                    masks.append(sample["action_mask"])
                    hidden_batch.append(hidden)
                    token_masks.append(mask)
                    ages.append(elapsed)
                    sample_records.append({"source_file": str(source), "source_demo": episode["demo"],
                        "target_step": target_step, "condition_available": bool(mask.any()),
                        "observation_age_seconds": elapsed,
                        "prefix_length": snapshot.prefix_length if snapshot is not None and not empty else 0})
                observation = jax.tree.map(lambda *values: jnp.concatenate(values, axis=0), *observations)
                loss, gradient = gradients(
                    model, jax.random.fold_in(jax.random.key(args.seed), step * config["gradient_accumulation"] + micro),
                    observation, jnp.asarray(np.concatenate(actions_batch, axis=0)), jnp.asarray(np.stack(masks)),
                    jnp.asarray(np.stack(hidden_batch)), jnp.asarray(np.stack(token_masks)), jnp.asarray(ages),
                )
                summed = gradient if summed is None else accumulate(summed, gradient)
                losses.append(float(loss))
                if step == first_step and (micro + 1) % 8 == 0:
                    print(json.dumps({"event": "accumulation", "optimizer_step_pending": step + 1,
                                      "microbatches": micro + 1, "samples": len(sample_records)}), flush=True)
            grad_norm, adapter_norm, proprio_norm, expert_norm = apply_update(
                optimizer, summed, config["gradient_accumulation"], config["ema_decay"],
            )
            loss_value, norm_value = float(np.mean(losses)), float(grad_norm)
            if not np.isfinite(loss_value) or not np.isfinite(norm_value):
                raise FloatingPointError(f"Nonfinite optimizer update at {step + 1}")
            conditioned = sum(item["condition_available"] for item in sample_records)
            record = {"optimizer_step": step + 1, "loss": loss_value, "gradient_norm": norm_value,
                      "condition": args.condition, "seed": args.seed, "condition_available": conditioned > 0,
                      "conditioned_samples": conditioned, "samples": len(sample_records),
                      "effective_batch_size": config["effective_batch_size_per_run"],
                      "learning_rate": float(schedule(step)), "ema_decay": config["ema_decay"],
                      "adapter_gradient_norm": float(adapter_norm), "proprio_gradient_norm": float(proprio_norm),
                      "expert_gradient_norm": float(expert_norm),
                      "sample_provenance": sample_records, "update_seconds": time.monotonic() - start}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps({key: value for key, value in record.items() if key != "sample_provenance"}), flush=True)
            if (step + 1) % config["save_interval"] == 0 or step + 1 in (boundary, config["runtime_acceptance_updates"]):
                save_checkpoint(args.output / "checkpoint.pkl", optimizer, step + 1, rng.bit_generator.state, config)
                print(json.dumps({"event": "checkpoint_saved", "optimizer_step": step + 1}), flush=True)
    result = {"optimizer_updates": boundary, "planned_optimizer_updates": config["optimizer_updates"],
              "checkpoint": str(args.output / "checkpoint.pkl"), "checkpoint_step": boundary,
              "training_complete": boundary == config["optimizer_updates"], "evaluation_status": "not_run",
              "condition": args.condition, "seed": args.seed}
    (args.output / "training_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
