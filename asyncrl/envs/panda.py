import importlib
import json
import os
import random
import re
from pathlib import Path

import numpy as np
from .common import fingerprint

# Suite, task index -> instruction in the original camera frame.
def instruction(suite,name,index,bench):
    entry=suite.get_task(index)
    if bench=="libero_pro" and name.rsplit("_",1)[1] in ("lan","task"):
        from libero.libero.envs.bddl_utils import get_problem_info
        return str(get_problem_info(suite.get_task_bddl_file_path(index))["language_instruction"])
    if bench=="libero_plus" and "_language_" not in entry.name:
        base=re.sub(r"(_view_.*|_(table|tb|light|add)_\d+|(_moved)?_level\d+_sample\d+)$","",entry.name)
        return re.sub(r"^.*SCENE\d+_","",base).replace("_"," ")
    return str(entry.language)

def panda_obs(sim, obs, controller, environment, task):
    from scipy.spatial.transform import Rotation

    x = sim.observation
    q = np.concatenate(
        (
            x["robot0_eef_pos"],
            Rotation.from_quat(x["robot0_eef_quat"]).as_rotvec(),
            x["robot0_gripper_qpos"],
        )
    )
    frames = obs["frames"]
    pi = {
        "observation/image": frames[0][1],
        "observation/wrist_image": frames[1][1],
        "observation/state": q.astype(np.float32),
        "prompt": task,
    }
    return dict(
        frames=frames,
        state=obs["state"],
        instruction=obs["instruction"],
        pi=pi,
        schema=controller.SCHEMA,
        environment=environment,
    )


def panda(args, policy, record):
    suite_mode = args.options["sim"] == "robosuite"
    if suite_mode:
        from examples.eval.eval_robosuite import (
            DEFAULT_TASK_INSTRUCTIONS,
            LocalRoboSuiteSim,
        )
        from examples.eval.eval_robosuite import (
            ROBOSUITE_ENV_PROMPT as env,
        )
        from examples.eval.eval_robosuite import (
            RoboSuiteMotionController as Controller,
        )

        sim = LocalRoboSuiteSim()
        tasks = ((t, 0, i, 400) for t in DEFAULT_TASK_INSTRUCTIONS for i in range(args.trials or 10))
    else:
        from examples.eval.eval_libero import (
            LIBERO_ENV_PROMPT as env,
        )
        from examples.eval.eval_libero import (
            LiberoMotionController as Controller,
        )
        from examples.eval.eval_libero import (
            LocalLiberoSim,
        )

        repo = Path(os.environ["BENCH_ROOT"]).resolve()

        sim = LocalLiberoSim(str(repo))
        if args.backend=="rua":
            family=importlib.import_module("fast_rua.envs."+args.bench+".controller")
            Controller=family.MotionController
            env=Path(family.__file__).with_name("environment_prompt.md").read_text()
        suffixes = args.options["shifts"]
        suites = {s + ("_" + p if p else ""): limit for p in suffixes for s, limit in args.options["suites"].items()}
        trials = args.trials or (1 if args.bench == "libero_plus" else 50)

        def trial_ids(s, t):
            if args.bench == "libero_pro":
                with sim._permissive_load():
                    total = len(sim.benchmarks[s].get_task_init_states(t))
                return range(min(args.trials or total, total))
            return range(trials)

        tasks = (
            (s, t, i, limit)
            for s, limit in suites.items()
            if not args.task or args.task == s
            for t in range(sim.num_tasks(s))
            for i in trial_ids(s, t)
        )
    categories = {}
    if args.bench=="libero_plus":
        ranges = Path(__file__).resolve().parents[2]/"third_party/fast_rua/src/fast_rua/envs/libero_plus/configs/all.json"
        for row in json.loads(ranges.read_text())["env"]:
            lo, hi = map(int,row["task_id"].split("-"))
            for task_id in range(lo,hi+1):
                categories[(row["suite"][0],task_id)] = row["category"][0]
    if args.episodes:
        rows = json.loads(args.episodes.read_text())
        tasks = [(s, t, i, suites[s]) for s, t, i in rows]
        if len(tasks) != len(set(tasks)):
            raise ValueError("duplicate episode")
    try:
        for s, t, i, limit in tasks:
            if args.task and args.task != s:
                continue
            random.seed(args.seed + i)
            np.random.seed(args.seed + i)
            if suite_mode:
                obs = sim.open_episode(s, args.seed * 10000 + i)
                task = obs["instruction"]
            else:
                if args.episodes:
                    if not 0 <= t < sim.num_tasks(s):
                        raise ValueError((s, t))
                    with sim._permissive_load():
                        if not 0 <= i < len(sim.benchmarks[s].get_task_init_states(t)):
                            raise ValueError((s, t, i))
                obs = sim.open_episode(s, t, i)
                sim.max_step_n = limit
                task = instruction(sim.benchmarks[s],s,t,args.bench)
                obs["instruction"] = re.sub(r"\b(left|right)\b",lambda m:"right" if m[0]=="left" else "left", task)
            instr = obs["instruction"]
            policy.reset()
            steps = 0
            while steps < limit and (args.actor != "fast" or policy.turn < 60):
                obs["instruction"] = instr
                inp = panda_obs(sim, obs, Controller, env, task)
                if not steps:
                    initial = fingerprint(inp)
                action = policy.act(inp)
                if args.actor == "fast":
                    obs = sim.step(action)
                    steps += obs["executed"]
                    success = obs["success"]
                    if obs["done"]:
                        break
                    if not obs["executed"]:
                        raise RuntimeError("No progress")
                else:
                    for a in action[: min(args.options["replan"], limit - steps)]:
                        sim.observation, reward, done, _ = sim.scene.step(a.tolist())
                        steps += 1
                        success = bool(sim.scene._check_success() if suite_mode else done and reward > 0)
                        if done or success:
                            break
                    if done or success:
                        break
                    obs = dict(
                        frames=sim._extract_frames(sim.observation),
                        state=Controller.state(sim.scene, sim.observation),
                    )
            record(
                task=s,
                category=categories.get((s,t)),
                id=t,
                trial=i,
                steps=steps,
                initial=initial,
                success=bool(success),
            )
    finally:
        sim.close()
