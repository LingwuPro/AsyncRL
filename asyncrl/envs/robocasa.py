import os

import numpy as np
from scipy.spatial.transform import Rotation
from .common import fingerprint
from .poses import single, delta

def casa(args, policy, record):
    from robocasa.utils.env_utils import create_env

    env = create_env(env_name=args.task, robots="PandaOmron", seed=args.seed)
    try:
        for trial in range(args.trials or 50):
            obs = env.reset()
            policy.reset()
            instruction = env.get_ep_meta()["lang"]
            for step in range(args.options["horizons"].get(args.task, args.options["step_limit"])):
                if args.actor == "fast" or step % 5 == 0:
                    frames = [
                        (
                            cam,
                            np.ascontiguousarray(obs["robot0_" + cam + "_image"][::-1]),
                        )
                        for cam in ("agentview_left", "agentview_right", "eye_in_hand")
                    ]
                    state = np.concatenate(
                        [
                            obs[k]
                            for k in os.getenv(
                                "STATE_KEYS",
                                "robot0_eef_pos robot0_eef_quat robot0_gripper_qpos",
                            ).split()
                        ]
                    )
                    pi = dict(state=state, images=dict(frames), prompt=instruction)
                    inp = dict(
                        instruction=instruction,
                        state=state.tolist(),
                        frames=frames,
                        pi=pi,
                    )
                    if args.backend == "spar":

                        single(
                            inp,
                            obs["robot0_eef_pos"],
                            Rotation.from_quat(obs["robot0_eef_quat"]).as_euler("xyz"),
                            np.abs(obs["robot0_gripper_qpos"]).sum() / 0.085,
                        )
                    if not step:
                        initial = fingerprint(inp)
                    actions = policy.act(inp)
                if args.actor == "fast":
                    a = np.zeros(env.action_dim)
                    a[:6] = np.clip(delta(actions) / [0.05, 0.05, 0.05, 0.5, 0.5, 0.5], -1, 1)
                    a[6] = -np.sign(actions["gripper"]["width"])
                else:
                    a = actions[step % 5]
                if len(a) != env.action_dim:
                    raise ValueError("RoboCasa action layout mismatch")
                obs, _, done, _ = env.step(a)
                success = bool(env._check_success())
                if done or success:
                    break
            record(
                task=args.task,
                trial=trial,
                steps=step + 1,
                initial=initial,
                success=success,
            )
    finally:
        env.close()
