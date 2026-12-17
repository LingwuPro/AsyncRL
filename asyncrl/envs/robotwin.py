import importlib
import os
import random
import sys
from pathlib import Path

import numpy as np
from .common import dual, fingerprint
from .poses import bimanual, twin_action

def twin(args, policy, record):
    import types

    root = Path(os.environ["BENCH_ROOT"]).resolve()
    job = args.out / "native"
    job.mkdir()
    for name in ("script","envs","description","task_config","assets","policy","configs","data"):
        if (root/name).exists():
            (job/name).symlink_to(root/name,target_is_directory=True)
    os.chdir(job)
    os.environ["ROBOTWIN_SAVE_ROOT"] = str(job)
    sys.path[:0] = [str(root), str(root / "script")]
    native = importlib.import_module("eval_policy")
    plugin = types.ModuleType("prefix_policy")
    sys.modules[plugin.__name__] = plugin
    plugin.get_model = lambda cfg: policy
    plugin.reset_model = lambda p: p.reset()

    def act(env, p, o):
        images = [o["observation"][k]["rgb"] for k in ["head_camera", "left_camera", "right_camera"]]
        inp = dual(images, o["joint_action"]["vector"], env.get_instruction())
        if args.backend == "spar":

            bimanual(inp, o)
        if not p.turn:
            p.initial = fingerprint(inp)
        pred = p.act(inp)
        fast = args.actor == "fast"
        for a in [twin_action(inp, pred)] if fast else pred[:50]:
            env.take_action(a, action_type="ee" if fast else "qpos")
            if env.eval_success or env.take_action_cnt >= env.step_lim:
                record(
                    task=args.task,
                    trial=int(env.test_num),
                    initial=p.initial,
                    success=bool(env.eval_success),
                    steps=int(env.take_action_cnt),
                    max_reward=float(getattr(env,"max_reward",int(env.eval_success))),
                )
                break

    plugin.eval = act
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.bench=="rmbench" and args.trials and args.trials != 100:
        original = native.eval_policy
        def selected_trials(*pos, **kw):
            kw["test_num"] = args.trials
            return original(*pos, **kw)
        # Also use the selected count for native instruction generation.
        native.eval_policy = selected_trials
    native.main(
        dict(
            policy_name=plugin.__name__,
            policy_ckpt_path=os.environ["S1"],
            test_num=args.trials or 100,
            task_name=args.task,
            seed=args.seed,
            task_config=args.options["task_config"],
            instruction_type=args.options["instruction_type"],
            ckpt_setting=f"{args.backend}_{args.actor}_{args.group}_{args.seed}",
        )
    )
