"""Original LIBERO demonstrations; native actions and trajectory-level splits."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


# HDF5 file and demo/frame indices -> current images/state and native action chunk.
def read_sample(path: Path, demo: int, step: int, horizon: int = 10) -> dict[str, Any]:
    with h5py.File(path, "r") as file:
        episode = file[f"data/demo_{demo}"]
        obs = episode["obs"]
        length = len(episode["actions"])
        assert 1 <= step < length
        end = min(step + horizon, length)
        actions = episode["actions"][step:end].astype(np.float32)
        mask = np.arange(horizon) < end - step
        actions = np.pad(actions, ((0, horizon - len(actions)), (0, 0)), mode="edge")
        observation_index = step - 1
        state = np.concatenate((obs["ee_pos"][observation_index], obs["ee_ori"][observation_index], obs["gripper_states"][observation_index]))
        instruction = json.loads(file["data"].attrs["problem_info"])["language_instruction"]
        return {
            "observation/image": np.ascontiguousarray(obs["agentview_rgb"][observation_index][::-1, ::-1]),
            "observation/wrist_image": np.ascontiguousarray(obs["eye_in_hand_rgb"][observation_index][::-1, ::-1]),
            "observation/state": state.astype(np.float32),
            "prompt": instruction,
            "actions": actions,
            "action_mask": mask,
            "step": step,
            "length": length,
        }


# Dataset directory -> metadata-only episode manifest with fixed train/validation split.
def manifest(directory: Path) -> dict[str, Any]:
    episodes = []
    for path in sorted(directory.glob("*.hdf5")):
        with h5py.File(path, "r") as file:
            group = file["data"]
            env = json.loads(group.attrs["env_args"])["env_kwargs"]
            assert env["control_freq"] == 20
            assert env["controller_configs"]["control_delta"]
            assert len(group) == 50
            for demo in range(50):
                episode = group[f"demo_{demo}"]
                length = len(episode["actions"])
                assert episode["actions"].shape == (length, 7)
                assert all(len(value) == length for value in episode["obs"].values())
                episodes.append({
                    "file": str(path.resolve()), "demo": demo, "length": length,
                    "task": path.stem.removesuffix("_demo"),
                    "split": "train" if demo < 40 else "validation",
                    "controller": env["controller_configs"],
                })
    return {"episodes": episodes, "tasks": len({row["task"] for row in episodes}), "fps": 20,
            "alignment": "stored obs[j] follows action[j]; control step t uses obs[t-1] and actions[t:]"}


# Manifest -> deterministic sparse anchors; no future frames or action labels enter System 2.
def anchors(index: dict[str, Any], per_task: int = 10) -> list[dict[str, Any]]:
    result = []
    for row in index["episodes"]:
        if row["split"] == "train" and row["demo"] < per_task:
            step = min(10, row["length"] - 1)
            key = hashlib.sha256(f"{row['task']}:{row['demo']}:{step}".encode()).hexdigest()[:20]
            result.append({**row, "step": step, "anchor_id": key})
    return result


# CLI paths -> persisted data provenance and anchor list.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=Path("assets/libero/libero_spatial"))
    parser.add_argument("--output", type=Path, default=Path("work_dirs/data_manifest.json"))
    args = parser.parse_args()
    index = manifest(args.directory)
    index["anchors"] = anchors(index)
    index["dataset_revision"] = json.loads(Path("configs/pilot.json").read_text())["dataset_revision"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(index, indent=2) + "\n")
    print(json.dumps({"tasks": index["tasks"], "episodes": len(index["episodes"]), "anchors": len(index["anchors"])}))


if __name__ == "__main__":
    main()
