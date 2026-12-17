import numpy as np
from .common import fingerprint

def robolab(args, policy, record):
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
    try:
        import torch
        from rua_harness.benches.robolab.backend import Backend

        b = Backend(policy.out)
        facts = b.open(args.task, args.scene_seed)["facts"]
        policy.reset()
        c = b.controller
        term = b.env.unwrapped.action_manager.get_term(c.ARM_ACTION)
        ids = b.home_joint_ids
        prev = vars(term).get("apply_actions")
        try:
            while not b.status()["over"]:
                ims = b.observe()["obs"]["images"]
                pos = c.robot.data.joint_pos[:, ids].clone()
                q = b.array(pos[0])
                grip = np.array([c.grip_command], np.float32)
                pi = {
                    "observation/exterior_image_1_left": ims["over_shoulder"],
                    "observation/wrist_image_left": ims["wrist"],
                    "observation/joint_position": q,
                    "observation/gripper_position": grip,
                    "prompt": facts["instruction"],
                }
                inp = dict(
                    pi=pi,
                    frames=list(ims.items()),
                    state=np.r_[q, grip].tolist(),
                    instruction=facts["instruction"],
                )
                if not policy.turn:
                    initial = fingerprint(inp)
                for a in policy.act(inp)[:5]:
                    if a.shape != (8,):
                        raise ValueError(a.shape)
                    target = pos + torch.as_tensor(a[:7], device=pos.device, dtype=pos.dtype) * b.env.step_dt
                    term.apply_actions = lambda target=target: c.robot.set_joint_position_target(target, joint_ids=ids)
                    c.grip_command = float(a[-1] >= 0.5)
                    if not c._step():
                        raise RuntimeError("RoboLab physics divergence")
                    if b.status()["over"]:
                        break
                    pos = c.robot.data.joint_pos[:, ids].clone()
            status = b.finalize()["status"]
            if not status["infrastructure_valid"]:
                raise RuntimeError(status)
            record(
                task=args.task,
                trial=args.scene_seed,
                initial=initial,
                steps=b.step,
                success=status["success"],
            )
        finally:
            if prev is None:
                vars(term).pop("apply_actions", None)
            else:
                term.apply_actions = prev
            b.env.close()
    finally:
        app.close()
