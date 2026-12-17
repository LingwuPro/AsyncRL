"""Independent System 1 process reading current observations without waiting for System 2."""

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
from flax import nnx
from policy import ConditionedPolicy, PolicyTransforms, load_policy, trainable
from protocol import SnapshotReader, atomic_npz, read_npz

ROOT = Path(__file__).resolve().parent

# Dynamic policy state and batched observations -> action chunk [B,10,32].
@nnx.jit
def sample_actions(model: ConditionedPolicy, rng: jax.Array, observation: Any,
                   hidden: jax.Array, mask: jax.Array, age: jax.Array) -> jax.Array:
    return model.sample(rng, observation, hidden, mask, age)


# Atomic observation file -> current images/state and scalar metadata.
def read_observation(path: Path) -> dict[str, Any]:
    value = read_npz(path)
    return {**json.loads(str(value["metadata"])), "image": value["image"],
            "wrist_image": value["wrist_image"], "state": value["state"]}


# Owned IPC directory and checkpoint -> asynchronous action results with consumed-snapshot provenance.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ipc", type=Path, required=True)
    parser.add_argument("--condition", choices=("A", "B", "C", "D", "E"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--base", type=Path, default=Path(os.environ.get(
        "ASYNC_BASE_CHECKPOINT", "../../../mr-starvla/work_dirs/astra_deploy/models/checkpoints/pi05_libero")))
    args = parser.parse_args()
    for name in ("ipc", "checkpoint", "base"):
        value = getattr(args, name)
        if value is not None and not value.is_absolute():
            setattr(args, name, (ROOT / value).resolve())
    model = load_policy(args.base, args.seed, args.condition)
    if args.checkpoint is not None:
        with args.checkpoint.open("rb") as stream:
            saved = pickle.load(stream)
        expected = "D" if args.condition == "E" else args.condition
        assert saved["config"]["condition"] == expected
        print(json.dumps({"event": "checkpoint_loaded", "path": str(args.checkpoint.resolve()),
                          "optimizer_step": saved["step"], "parameters": "ema"}), flush=True)
        state = nnx.state(model, trainable)
        state.replace_by_pure_dict(jax.tree.map(jnp.asarray, saved["ema_parameters"]))
        nnx.update(model, state)
    transforms = PolicyTransforms(args.base)
    reader = SnapshotReader(args.ipc / "system2/latest.npz")
    observation_path = args.ipc / "observation.npz"
    last_key = ("", -1)
    prediction = 0
    episode_prediction = 0
    with (args.ipc / "actor_events.jsonl").open("a") as log:
        while not (args.ipc / "stop").exists():
            if not observation_path.exists():
                time.sleep(0.005)
                continue
            request = read_observation(observation_path)
            key = (request["episode_id"], request["step"])
            if key == last_key:
                time.sleep(0.005)
                continue
            if key[0] != last_key[0]:
                reader.reset(key[0])
                episode_prediction = 0
            started = time.monotonic()
            reasoner_failed = (args.ipc / "system2/failed.json").exists()
            snapshot = None if args.condition == "A" or reasoner_failed else reader.poll(started)
            if snapshot is not None and snapshot.observation_sim_time > request["sim_time"]:
                snapshot = None
            hidden = np.zeros((1, 32, 5120), np.float32)
            mask = np.zeros((1, 32), bool)
            age = 0.0
            if snapshot is not None:
                hidden[0], mask[0] = snapshot.hidden, snapshot.attention_mask
                age = request["sim_time"] - snapshot.observation_sim_time
            observation, _ = transforms.prepare({
                "observation/image": request["image"], "observation/wrist_image": request["wrist_image"],
                "observation/state": request["state"], "prompt": request["instruction"],
            })
            rng = jax.random.fold_in(jax.random.key(args.seed), episode_prediction)
            actions = transforms.output(np.asarray(sample_actions(
                model, rng, observation, jnp.asarray(hidden), jnp.asarray(mask), jnp.array([age]),
            ))[0])
            if prediction == 0:
                actions = transforms.output(np.asarray(sample_actions(
                    model, rng, observation, jnp.asarray(hidden), jnp.asarray(mask), jnp.array([age]),
                ))[0])
            if not np.isfinite(actions).all():
                raise FloatingPointError("Nonfinite action expert output")
            finished = time.monotonic()
            event = {"episode_id": key[0], "observation_step": key[1], "prediction_id": prediction,
                     "observation_wall_time": request["wall_time"], "start_wall_time": started,
                     "finish_wall_time": finished, "inference_seconds": finished - started,
                     "snapshot": None if snapshot is None else snapshot.metadata(),
                     "snapshot_sim_age_seconds": age, "condition_available": bool(mask.any()),
                     "reasoner_failed": reasoner_failed,
                     "snapshot_discarded": reader.discarded}
            atomic_npz(args.ipc / "actions.npz", metadata=json.dumps(event), actions=actions)
            log.write(json.dumps(event) + "\n")
            log.flush()
            print(json.dumps(event), flush=True)
            (args.ipc / "actor_ready").touch()
            last_key = key
            prediction += 1
            episode_prediction += 1


if __name__ == "__main__":
    main()
