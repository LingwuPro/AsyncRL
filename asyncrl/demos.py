"""One aligned training trajectory per NPZ, with native commands or measured poses."""
import json
import numpy as np

from .envs.common import dual
from .envs.poses import single

DOJO = {"robodojo", "robodojo2", "dojo432", "dojo2100"}


def pose_change(now, future):
    result = {}
    for part, coords in now.items():
        changes = {}
        for k, old in coords.items():
            change = future[part][k] - old
            if k in ("roll", "pitch", "yaw"):
                change = (change + np.pi) % (2*np.pi) - np.pi
            changes[k] = float(change)
        result[part] = changes
    return result


def state_at(g, index):
    return json.loads(str(g["pose"][index]))


def sample(g, i, instruction, opts):
    q = g["state"][i].astype(np.float32)
    bench = opts.bench
    if bench in DOJO or bench == "robotwin":
        images = [g[name][i] for name in ("head","left_wrist","right_wrist")]
        obs = dual(images,q,instruction)
        if "pose" in g:
            state = state_at(g,i)
            if bench in DOJO:
                from examples.eval.eval_robodojo import ROBODOJO_ENV_PROMPT
                environment=ROBODOJO_ENV_PROMPT
                if not opts.spar:
                    from pathlib import Path
                    environment=(Path(__file__).resolve().parents[1]/"third_party/fast_rua/src/fast_rua/envs/robodojo/environment_prompt.md").read_text()
            else:
                environment="Two arms. XYZ in scene coordinates. Positive width change opens."
            obs.update(state=state,environment=environment,schema={k:tuple(v) for k,v in state.items()})
    elif bench == "robolab":
        frames = [(name,g[name][i]) for name in ("over_shoulder","wrist")]
        pi = {"observation/exterior_image_1_left":frames[0][1],"observation/wrist_image_left":frames[1][1],
              "observation/joint_position":q[:7],"observation/gripper_position":q[7:8],"prompt":instruction}
        obs = dict(pi=pi,frames=frames,state=q.tolist(),instruction=instruction)
    elif bench == "robosuite":
        from examples.eval.eval_robosuite import ROBOSUITE_ENV_PROMPT
        frames = [(name,g[name][i]) for name in ("agentview","wrist")]
        pi = {"observation/image":frames[0][1],"observation/wrist_image":frames[1][1],
              "observation/state":q,"prompt":instruction}
        state = state_at(g,i)
        obs = dict(pi=pi,frames=frames,instruction=instruction,state=state,
                   schema={k:tuple(v) for k,v in state.items()},environment=ROBOSUITE_ENV_PROMPT)
    else:
        names = ("rgb_static","rgb_gripper") if bench=="calvin" else ("agentview_left","agentview_right","eye_in_hand")
        frames = [(name,g[name][i]) for name in names]
        pi = dict(state=q,images=dict(frames),prompt=instruction)
        obs = dict(pi=pi,frames=frames,instruction=instruction,state=q.tolist())
        if bench=="calvin":
            single(obs,q[:3],q[3:6],q[6]/0.085)
        elif opts.spar:
            from scipy.spatial.transform import Rotation
            single(obs,q[:3],Rotation.from_quat(q[3:7]).as_euler("xyz"),np.abs(q[7:9]).sum()/0.085)
    if opts.actor=="pi05":
        label = g["actions"][i:i+opts.horizon].astype(np.float32)
    elif "json_action" in g:
        label = json.loads(str(g["json_action"][i]))
    else:
        label = pose_change(obs["state"],sample_state(g,i+opts.horizon,opts))
    return obs,label


def sample_state(g,i,opts):
    if "pose" in g:
        return state_at(g,i)
    from .envs.poses import pose
    q = g["state"][i]
    if opts.bench=="calvin":
        return pose(q[:3],q[3:6],q[6]/0.085)
    if opts.bench=="robocasa":
        from scipy.spatial.transform import Rotation
        return pose(q[:3],Rotation.from_quat(q[3:7]).as_euler("xyz"),np.abs(q[7:9]).sum()/0.085)
    raise ValueError("SPAR requires measured pose in cm/rad for this embodiment")
