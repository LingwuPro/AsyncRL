"""Convert train-only HDF5 trajectories to aligned S1 labels and causal anchors."""

import argparse
import json
import re
import os
from pathlib import Path

import numpy as np
from .envs.common import dual
from scipy.spatial.transform import Rotation
from .samples import save_sample


def libero(g, i, task, opts):
    from examples.eval.eval_libero import LIBERO_ENV_PROMPT
    from examples.eval.eval_libero import LiberoMotionController as C
    if not opts.spar:
        import importlib
        mod = importlib.import_module("fast_rua.envs."+os.environ["EXPERIMENT_BENCH"]+".controller")
        C = mod.MotionController
        LIBERO_ENV_PROMPT = Path(mod.__file__).with_name("environment_prompt.md").read_text()

    x = g["obs"]

    def state(j):
        xyz = x["ee_pos"][j]
        rot = Rotation.from_rotvec(x["ee_ori"][j])
        q = x["gripper_states"][j]
        return C.state(
            opts.scene,
            dict(robot0_eef_pos=xyz, robot0_eef_quat=rot.as_quat(), robot0_gripper_qpos=q),
        )

    obs = state(i)
    images = [np.ascontiguousarray(x[k][i][::-1, ::-1]) for k in ["agentview_rgb", "eye_in_hand_rgb"]]
    pi = {
        "observation/image": images[0],
        "observation/wrist_image": images[1],
        "observation/state": np.r_[x["ee_pos"][i], x["ee_ori"][i], x["gripper_states"][i]].astype(np.float32),
        "prompt": task,
    }
    instr = re.sub(r"\b(left|right)\b", lambda m: "right" if m[0] == "left" else "left", task)
    data = dict(
        pi=pi,
        frames=list(zip(["agentview", "wrist"], images)),
        instruction=instr,
        environment=LIBERO_ENV_PROMPT,
        schema=C.SCHEMA,
        state=obs,
    )
    if opts.actor == "pi05":
        label = g["actions"][i + 1 : i + 1 + opts.horizon].astype(np.float32)
    else:
        future = state(i + opts.horizon)
        label = {k: {u: float(future[k][u] - v) for u, v in part.items()} for k, part in obs.items()}
        for k in ["roll", "pitch", "yaw"]:
            label["arm"][k] = float((label["arm"][k] + np.pi) % (2 * np.pi) - np.pi)
    return data, label


def rm(g, i, task, opts):
    import io

    from PIL import Image

    def rgb(k):
        arr = g["observation"][k]["rgb"][i]
        return arr if arr.ndim == 3 else np.asarray(Image.open(io.BytesIO(bytes(arr))).convert("RGB"))

    images = [rgb(k) for k in ["head_camera", "left_camera", "right_camera"]]
    q = np.concatenate(
        [
            g["joint_action"][key][i : i + 1 + opts.horizon].reshape(opts.horizon + 1, -1)
            for key in ("left_arm", "left_gripper", "right_arm", "right_gripper")
        ],
        axis=-1,
    ).astype(np.float32)
    return dual(images, q[0], task), q[1:]


def write(g, n, task, uid, opts, convert, f):
    anchor = None
    start = 0
    for i in range(0, n - opts.horizon, opts.stride):
        data, label = convert(g, i, task, opts)
        name = f"{uid}_{i}.npz"
        save_sample(opts.out / name, data, label)
        if anchor is None or i - start >= opts.interval:
            anchor, start = name, i
            continue
        print(
            json.dumps(dict(split="train", sample=name, anchor=anchor, age=(i - start) / opts.hz)),
            file=f,
        )


def prepare(bench,actor,horizon,hz):
    import h5py

    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.set_defaults(bench=bench,actor=actor)

    p.add_argument("--horizon", type=int, default=horizon)
    p.add_argument("--hz", type=float, default=hz)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--interval", type=int, default=100)
    p.add_argument("--demos", type=int, default=40)
    a = p.parse_args()
    a.spar = os.environ["EXPERIMENT_BACKEND"] == "spar"
    if a.bench == "rmbench" and a.actor != "pi05":
        p.error("RMBench uses pi05")
    a.out.mkdir(parents=True)
    with (a.out / "train.jsonl").open("x") as f:
        if a.bench == "libero":
            from libero.libero import get_libero_path
            from libero.libero.envs import OffScreenRenderEnv

            files = sorted(a.source.glob("*.hdf5")) or sorted(a.source.glob("libero_*/*.hdf5"))
            for j, path in enumerate(files):
                with h5py.File(path) as h:
                    data = h["data"]
                    task = json.loads(data.attrs["problem_info"])["language_instruction"]
                    bddl = (
                        Path(get_libero_path("bddl_files"))
                        / path.parent.name
                        / (path.stem.removesuffix("_demo") + ".bddl")
                    )
                    a.scene = OffScreenRenderEnv(bddl_file_name=str(bddl))
                    try:
                        a.scene.reset()
                        for d in range(min(a.demos, 40, len(data))):
                            g = data[f"demo_{d}"]
                            write(g, len(g["actions"]), task, f"{j}_{d}", a, libero, f)
                    finally:
                        a.scene.close()
        elif a.bench == "rmbench":
            for path in sorted((a.source / "data").glob("episode*.hdf5"))[: a.demos]:
                task = json.loads((a.source / "instructions" / (path.stem + ".json")).read_text())["seen"][0]
                with h5py.File(path) as g:
                    write(g, len(g["joint_action/left_arm"]), task, path.stem, a, rm, f)
        else:
            from .demos import sample
            for path in sorted(a.source.glob("*.npz"))[:a.demos]:
                with np.load(path,allow_pickle=False) as archive:
                    g = dict(archive)
                if str(g["split"])!="train":
                    raise ValueError(f"Expected a training demonstration in {path}")
                if a.spar and a.bench in ("robodojo","robodojo2","dojo432","dojo2100","robotwin") and "pose" not in g:
                    raise ValueError("SPAR requires per-frame pose for dual-arm demos")
                write(g,len(g["state"]),str(g["instruction"]),path.stem,a,sample,f)
        if not f.tell():
            raise ValueError("no training pairs")

if __name__=="__main__":
    import sys
    kind,actor,horizon,hz=sys.argv[1:5]
    del sys.argv[1:5]
    prepare(kind,actor,int(horizon),float(hz))
