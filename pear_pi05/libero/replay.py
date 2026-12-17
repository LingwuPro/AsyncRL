"""Replay original demonstrations and export observation-only PEAR inputs."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from assets.prompts.libero_controller import MotionController
from data import read_sample
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image
from protocol import atomic_npz


# Native observation dict and demo sample -> image/proprio alignment measurements.
def alignment(observation: dict[str, Any], sample: dict[str, Any]) -> dict[str, float]:
    image = np.asarray(observation["agentview_image"])[::-1, ::-1]
    return {
        "position_max_abs_error": float(np.abs(observation["robot0_eef_pos"] - sample["observation/state"][:3]).max()),
        "gripper_max_abs_error": float(np.abs(observation["robot0_gripper_qpos"] - sample["observation/state"][6:8]).max()),
        "image_mean_absolute_error": float(np.abs(image.astype(float) - sample["observation/image"].astype(float)).mean()),
        "render_std": float(image.std()),
    }


# HDF5 trajectory -> actual replay evidence and one current-observation NPZ.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--demo", type=int, default=0)
    parser.add_argument("--anchor-step", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.file, "r") as file:
        group = file["data"]
        trajectory = group[f"demo_{args.demo}"]
        states = trajectory["states"][:]
        actions = trajectory["actions"][:]
        bddl = Path(str(group.attrs["bddl_file_name"]))
    env = OffScreenRenderEnv(
        bddl_file_name=str(Path(get_libero_path("bddl_files")) / bddl.parent.name / bddl.name),
        camera_heights=128, camera_widths=128,
    )
    env.seed(0)
    env.reset()
    obs = env.set_init_state(states[1])
    sample0 = read_sample(args.file, args.demo, 1)
    metrics = alignment(obs, sample0)
    print(json.dumps({"event": "initial_alignment", **metrics}), flush=True)
    assert metrics["render_std"] > 1, "Invalid black/constant render"
    assert metrics["position_max_abs_error"] < 0.002, "State/action index or environment mismatch"
    Image.fromarray(sample0["observation/image"]).save(args.output / "demonstration.png")
    Image.fromarray(obs["agentview_image"][::-1, ::-1]).save(args.output / "render.png")
    successes = []
    env.set_init_state(states[0])
    for step, action in enumerate(actions):
        obs, _, done, _ = env.step(action.tolist())
        successes.append(bool(done))
        if step % 20 == 0:
            print(json.dumps({"event": "replay", "step": step + 1, "success": bool(done)}), flush=True)
    sample = read_sample(args.file, args.demo, args.anchor_step)
    obs = env.set_init_state(states[args.anchor_step])
    anchor_alignment = alignment(obs, sample)
    print(json.dumps({"event": "anchor_alignment", **anchor_alignment}), flush=True)
    assert anchor_alignment["position_max_abs_error"] < 0.002
    metadata = {
        "instruction": sample["prompt"], "pear_state": MotionController.state(env, obs),
        "episode_id": f"{args.file.stem}-demo{args.demo}", "round_id": 0,
        "step": args.anchor_step, "sim_time": args.anchor_step / 20, "wall_time": time.monotonic(),
        "source_file": str(args.file.resolve()), "source_demo": args.demo,
    }
    atomic_npz(args.output / "observation.npz", metadata=json.dumps(metadata),
               image=sample["observation/image"], wrist_image=sample["observation/wrist_image"])
    result = {"file": str(args.file.resolve()), "demo": args.demo, "control_steps": len(actions),
              "official_success": any(successes), "initial_alignment": metrics,
              "anchor_alignment": anchor_alignment, "action_labels": "original_demonstration_only"}
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    env.close()


if __name__ == "__main__":
    main()
