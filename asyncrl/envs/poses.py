"""Setpoint conversions for cross-embodiment pilot runs."""

import numpy as np

from scipy.spatial.transform import Rotation

XYZ = ("x", "y", "z", "roll", "pitch", "yaw")


def pose(xyz, rpy, g):
    return {
        "arm": dict(zip(XYZ, map(float, np.r_[np.array(xyz) * 100, rpy]))),
        "gripper": {"width": float(g) * 8.5},
    }


def delta(a):
    return np.array([a["arm"][k] for k in XYZ]) / np.array([100, 100, 100, 1, 1, 1])


def single(inp, xyz, rpy, g):
    inp.update(
        state=pose(xyz, rpy, g),
        schema={"arm": XYZ, "gripper": ("width",)},
        environment="Single arm. Position in scene coordinates, gripper gap in cm. Positive width change opens.",
    )
    return inp


def bimanual(inp, obs):
    state = {}
    for side in ("left", "right"):
        x = obs["endpose"][side + "_endpose"]
        p = pose(
            x[:3],
            Rotation.from_quat(np.roll(x[3:7], -1)).as_euler("xyz"),
            obs["endpose"][side + "_gripper"],
        )
        state.update({side + "_" + k: v for k, v in p.items()})
    inp.update(
        state=state,
        schema={k: tuple(v) for k, v in state.items()},
        environment="Two arms. XYZ in scene coordinates. Positive width change opens.",
    )


def twin_action(inp, a):
    out = []
    for side in ("left", "right"):
        arm, grip = side + "_arm", side + "_gripper"
        x = np.array([inp["state"][arm][k] + a[arm][k] for k in XYZ])
        q = np.roll(Rotation.from_euler("xyz", x[3:]).as_quat(), 1)
        out.extend(
            [
                *list(x[:3] / 100),
                *list(q),
                np.clip((inp["state"][grip]["width"] + a[grip]["width"]) / 8.5, 0, 1),
            ]
        )
    return np.asarray(out)
