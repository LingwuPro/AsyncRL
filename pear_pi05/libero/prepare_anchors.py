"""Export sparse current observations and official PEAR robot-state prompts."""

import json
import time
from pathlib import Path

import h5py
import numpy as np
from assets.prompts.libero_controller import MotionController
from data import anchors, manifest, read_sample
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from protocol import atomic_npz
from replay import alignment
from scipy.spatial.transform import Rotation


# Ten task files -> 100 observation-only anchors, fixed splits, and measured alignment metadata.
def main() -> None:
    root = Path("work_dirs/anchors")
    root.mkdir(parents=True, exist_ok=True)
    index = manifest(Path("assets/libero/libero_spatial"))
    assert index["tasks"] == 10 and len(index["episodes"]) == 500
    selected = anchors(index)
    records = []
    for source in sorted({row["file"] for row in selected}):
        path = Path(source)
        with h5py.File(path, "r") as file:
            bddl = Path(str(file["data"].attrs["bddl_file_name"]))
        env = OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path("bddl_files")) / bddl.parent.name / bddl.name),
                                 camera_heights=128, camera_widths=128)
        env.seed(0)
        env.reset()
        for row in selected:
            if row["file"] != source:
                continue
            with h5py.File(path, "r") as file:
                raw_state = file[f"data/demo_{row['demo']}/states"][row["step"]]
            obs = env.set_init_state(raw_state)
            sample = read_sample(path, row["demo"], row["step"])
            measured = alignment(obs, sample)
            state = sample["observation/state"]
            obs["robot0_eef_pos"] = state[:3]
            obs["robot0_eef_quat"] = Rotation.from_rotvec(state[3:6]).as_quat()
            obs["robot0_gripper_qpos"] = state[6:8]
            metadata = {
                "instruction": sample["prompt"], "pear_state": MotionController.state(env, obs),
                "episode_id": f"{path.stem}-demo{row['demo']}", "round_id": 0,
                "step": row["step"], "sim_time": row["step"] / 20, "wall_time": time.monotonic(),
                "source_file": source, "source_demo": row["demo"], "anchor_id": row["anchor_id"],
                "alignment_measurements": measured,
                "prompt_state_source": "recorded_current_proprio_in_robot_base_frame",
                "sampling_seed": int(row["anchor_id"][:8], 16),
                "image_source": "current_demonstration_sim_state_render_512",
            }
            target = root / f"{row['anchor_id']}.npz"
            image = np.ascontiguousarray(env.sim.render(camera_name="agentview", width=512, height=512)[::-1, ::-1])
            wrist = np.ascontiguousarray(env.sim.render(camera_name="robot0_eye_in_hand", width=512, height=512)[::-1, ::-1])
            atomic_npz(target, metadata=json.dumps(metadata), image=image, wrist_image=wrist)
            records.append({**row, "observation_path": str(target), "alignment_measurements": measured})
            print(json.dumps({"anchor": len(records), "task": row["task"], "demo": row["demo"], **measured}), flush=True)
        env.close()
    (root / "index.json").write_text(json.dumps(records, indent=2) + "\n")
    index["anchors"] = records
    index["dataset_revision"] = json.loads(Path("configs/pilot.json").read_text())["dataset_revision"]
    Path("work_dirs/data_manifest.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    main()
