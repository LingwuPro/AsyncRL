import numpy as np
from .poses import delta, single
from .common import fingerprint

def calvin(args, policy, record):
    import os
    from pathlib import Path

    import hydra
    from calvin_agent import __file__ as module
    from calvin_agent.evaluation.multistep_sequences import get_sequences
    from calvin_agent.evaluation.utils import get_env_state_for_initial_condition
    from calvin_env.envs.play_table_env import get_env
    from omegaconf import OmegaConf

    root = Path(module).resolve().parents[1] / "conf"
    oracle = hydra.utils.instantiate(OmegaConf.load(root / "callbacks/rollout/tasks/new_playtable_tasks.yaml"))
    annotations = OmegaConf.load(root / "annotations/new_playtable_validation.yaml")
    env = get_env(Path(os.environ["BENCH_ROOT"]) / "validation", show_gui=False)
    try:
        for idx, (initial, chain) in enumerate(get_sequences(args.trials or 1000)):
            robot, scene = get_env_state_for_initial_condition(initial)
            env.reset(robot_obs=robot, scene_obs=scene)
            count = 0
            for task in chain:
                policy.reset()
                info = env.get_info()
                instr = annotations[task][0]
                obs = env.get_obs()
                for i in range(360):
                    q = obs["robot_obs"]
                    ims = obs["rgb_obs"]
                    pi = dict(state=q, images=ims, prompt=instr)
                    inp = single(
                        dict(pi=pi, frames=list(ims.items()), instruction=instr),
                        q[:3],
                        q[3:6],
                        q[6] / 0.085,
                    )
                    if count == 0 and i == 0:
                        first = fingerprint(inp)
                    if args.actor == "fast":
                        a = policy.act(inp)
                        move = np.clip(delta(a) / [0.02, 0.02, 0.02, 0.05, 0.05, 0.05], -1, 1)
                        g = a["gripper"]["width"]
                        cmd = np.r_[move, np.sign(g) if g else q[-1]]
                    else:
                        if i % 5 == 0:
                            chunk = policy.act(inp)
                        cmd = chunk[i % 5]
                    obs, _, _, after = env.step(cmd)
                    if oracle.get_task_info_for_set(info, after, {task}):
                        count += 1
                        break
                else:
                    break
            record(
                trial=idx,
                chain=list(chain),
                length=count,
                initial=first,
                success=count == 5,
            )
    finally:
        env.close()
