import os
import json
from pathlib import Path

import numpy as np
from .common import dual, fingerprint
from fast_rua.envs.robodojo.controller import MotionController

ROOT=Path(__file__).resolve().parent / 'layouts'

def dojo(args, policy, record):
    from examples.eval.eval_robodojo import ROBODOJO_ENV_PROMPT
    from isaacsim import SimulationApp

    prompt = ROBODOJO_ENV_PROMPT
    if args.backend=="rua":
        prompt=(ROOT.parents[2]/"third_party/fast_rua/src/fast_rua/envs/robodojo/environment_prompt.md").read_text()
    app = SimulationApp({"headless": True, "enable_cameras": True})
    try:
        from XPolicyLab.utils.process_data import (
            get_robot_action_dim_info,
            pack_robot_state,
            unpack_robot_state,
        )

        dims = get_robot_action_dim_info("arx_x5")
        for spec in layouts(args.options["layout"]):
            if args.task and spec["task_name"] != args.task:
                continue
            env = make_dojo(spec, app)
            try:
                env.reset(seed=[spec["layout_id"]])
                env.run_reward()
                if hasattr(env, "get_score"):
                    env.get_score()
                if getattr(env, "interact", False) and hasattr(env, "query_support_arm_traj"):
                    env.query_support_arm_traj(env_idx=0)
                policy.reset()
                control = MotionController(env, env.get_obs())
                while not env.is_episode_end() and 0 not in env.unstable_envs:
                    o = env.get_obs()
                    images = []
                    for name in ["cam_head", "cam_left_wrist", "cam_right_wrist"]:
                        x = o["vision"][name]
                        if isinstance(x, dict):
                            x = x.get("color", x.get("rgb"))
                        x = np.asarray(x)[..., :3]
                        if x.dtype.kind == "f":
                            x = (x.clip(0, 1) * 255).astype(np.uint8)
                        images.append(np.ascontiguousarray(x))
                    q = pack_robot_state(o, "joint", dims, source_type="obs")
                    inp = dual(
                        images,
                        q,
                        o["instruction"],
                        control.state(),
                        prompt,
                        control.SCHEMA,
                    )
                    if not policy.turn:
                        initial = fingerprint(inp)
                    action = policy.act(inp)
                    if args.actor == "fast":
                        control.move(action)
                    else:
                        for a in action[:50]:
                            env.take_action(unpack_robot_state(a, "joint", dims, source_type="obs"))
                            if env.is_episode_end():
                                break
                if env.unstable_envs or not policy.turn:
                    raise RuntimeError(f"Unstable layout {spec}")
                record(
                    **spec,
                    initial=initial,
                    success=bool(env.success[0]),
                    steps=int(env.take_action_cnt[0]),
                )
            finally:
                env.close()
    finally:
        app.close()


def make_dojo(spec, app):
    import types

    from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
    from omegaconf import OmegaConf
    from src.eval_client import eval_env
    from task.RoboDojo import task_registry
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    eval_env.WsModelClient = lambda **kw: types.SimpleNamespace(call=lambda **kw: None)
    name = spec["task_name"]
    root = Path(ENV_CONFIG_PATH)
    cfg = load_yaml(str(root / (spec["config_name"] + ".yml")))
    cfg.update(
        task_name=name,
        num_envs=1,
        device_id=0,
        eval_batch=False,
        policy_name="external",
        seed=spec["layout_set"],
        physx_monitor_enabled=True,
        eval_num=1,
        additional_info="prefix",
    )
    tree = {k: load_yaml(str(root / k / (cfg["config"][k] + ".yml"))) for k in ("sim", "scene", "camera", "robot")}
    tree["task_env"] = load_yaml(
        task_registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"), name)
    )
    tree.update(
        eval_cfg=cfg,
        deploy_cfg=dict(
            policy_name="external",
            port=0,
            host="127.0.0.1",
            protocol="ws",
            action_type="joint",
        ),
    )
    oc = OmegaConf.create(tree)
    oc.sim.scene.num_envs = 1
    oc, _ = process_config(process_randomization(oc), task_name=name)
    OmegaConf.update(
        oc,
        "camera.default_frequency",
        oc.eval_cfg.observation.collect_freq,
        force_add=True,
    )
    oc.sim.seed = [spec["random_seed"]]
    env = eval_env.create_eval_env(oc, app)
    env._stream_vision = lambda *a, **kw: None
    return env


def layouts(bench):
    if bench == "robodojo2":
        for row in json.loads((ROOT / "pickup_align.json").read_text())["env"]:
            for layout in row["layout_set"]:
                for span in row["layout_id"].split(","):
                    lo, hi = map(int, span.split("-"))
                    for i in range(lo, hi + 1):
                        yield dict(
                            layout_id=i,
                            layout_set=layout,
                            task_name=row["task_name"][0],
                            config_name="arx_x5",
                            random_seed=0,
                        )
    else:
        for row in json.loads((ROOT / "dojo.json").read_text()):
            if bench == "dojo432" and (row["layout_set"] or row["layout_id"] >= 8):
                continue
            if bench == "dojo2100" and row["layout_set"]:
                continue
            yield row
