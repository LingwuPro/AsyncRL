"""P0 for RoboDojo, computed entirely from the standard policy observation."""

import json
import xml.etree.ElementTree as ET
from importlib import util

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from runtime import PROJ, R

P0 = PROJ / "config/pear"
spec = util.spec_from_file_location("controller", P0 / "controller.py")
assert spec is not None and spec.loader is not None
controller = util.module_from_spec(spec)
spec.loader.exec_module(controller)
C = controller.MotionController
SYSTEM = (
    (P0 / "system_prompt.md")
    .read_text()
    .replace("{environment}", (P0 / "environment_prompt.md").read_text() + "\n")
)


def joints():
    root = ET.parse(str(R / "Assets/Robots/x5/X5A.urdf"))
    for j in range(1, 7):
        node = root.find(f".//joint[@name='joint{j}']")

        def xyz(child, k):
            assert child is not None
            return np.fromstring(child.attrib[k], sep=" ")

        assert node is not None
        o = node.find("origin")
        yield xyz(o, "xyz"), Rotation.from_euler("xyz", xyz(o, "rpy")), xyz(node.find("axis"), "xyz")


JOINTS = list(joints())


def p0_state(q):
    assert len(q) == 14 and np.all(np.isfinite(q))
    poses = {}
    fingers = {}
    for index, arm in enumerate(C.ARMS):
        armq = q[7 * index : 7 * (index + 1)]
        p = np.array([-0.30 if index == 0 else 0.30, -0.45, 0.765])
        rot = Rotation.from_euler("z", np.pi / 2)
        for angle, (xyz, orel, axis) in zip(armq[:6], JOINTS):
            p = p + rot.apply(xyz)
            rot = rot * orel * Rotation.from_rotvec(axis * angle)
        poses[arm] = C.tool_pose_of_link([*p, *np.roll(rot.as_quat(), 1)])
        # The observed scalar is the previous target, sign +1, range [-0.01, 0.044] m.
        # It cannot resolve individual physical fingers under contact; report the implied nonnegative gap.
        fingers[arm] = [max(0.0, float(armq[6]) * 0.054 - 0.010)] * 2
    return C.state_of_quantities(C.quantities(poses, fingers))


def conversation(rgb, state, instruction):
    assert rgb.shape == (3, 480, 640, 3) and rgb.dtype == np.uint8
    user: list[dict] = [dict(type="text", text=json.dumps(p0_state(state)))]
    for k, im in zip(("head", "left_wrist", "right_wrist"), rgb):
        user.extend([dict(type="text", text=k + ":"), dict(type="image", image=Image.fromarray(im))])
    return [
        dict(
            role="system", content=[dict(type="text", text=SYSTEM.replace("{instruction}", str(instruction)))]
        ),
        dict(role="user", content=user),
    ]


if __name__ == "__main__":
    print(p0_state([0] * 6 + [1] + [0] * 6 + [1]))
    print(SYSTEM[:180])
