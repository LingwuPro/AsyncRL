"""RoboDojo-native 50-step pi0.5 control. All standard renders, scoring and termination run in TestEnv."""

import os
import time
import uuid
from pathlib import Path

from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state

from dojo_ipc import Inbox, log
from fastpipe import install

DIMS = get_robot_action_dim_info("arx_x5")


def pose(obs):
    return pack_robot_state(obs, "joint", DIMS, source_type="obs").astype("float32")


def eval_one_episode_batch(TASK_ENV, model_client):
    install()
    model_client.call(func_name="reset")
    box = Inbox(os.environ["ASYNC_BOX"], writer=True)
    epoch = uuid.uuid4().hex
    path = Path(os.environ["ASYNC_LOG"]) / "control.jsonl"
    case = os.environ["ASYNC_CASE"]
    start = time.monotonic()
    step = 0
    finished = False
    # Layout IDs remain in evaluation-only logs. Neither model receives this mapping.
    layout_ids = {int(i): int(lid) for i, lid in TASK_ENV.current_env_seed_map.items()}
    log(path, event="start", case=case, epoch=epoch, wall=start, layout_ids=layout_ids)
    try:
        while not TASK_ENV.is_episode_end():
            idxs = [int(x) for x in TASK_ENV.get_running_env_idx_list()]
            t = time.monotonic()
            obs = TASK_ENV.get_obs_batch(idxs)
            msg = box.send(epoch, step, idxs, obs, time.monotonic(), case, pose)
            if step == 0:
                log(
                    path,
                    event="init",
                    epoch=epoch,
                    step=step,
                    wall=msg["wall"],
                    state=msg["state"][0],
                    imgs=list(obs[0]["vision"]),
                    instruction=msg["instruction"][0],
                    ids=idxs,
                )
            actions = model_client.call(
                func_name="get_action_batch", obs=dict(epoch=epoch, seq=msg["seq"], ids=idxs)
            )
            recv = time.monotonic()
            assert len(actions) == len(idxs) and all(len(chunk) == 50 for chunk in actions)
            begin = step
            counts = {i: 0 for i in idxs}
            action_times = []
            for j in range(50):
                TASK_ENV.take_action_batch([a[j] for a in actions], idxs)
                action_times.append(time.monotonic())
                if j == 0:
                    first = action_times[-1]
                for i in idxs:
                    counts[i] += 1
                step += 1
                if TASK_ENV.is_episode_end() or j == 49:
                    break
                running = set(TASK_ENV.get_running_env_idx_list())
                keep = [k for k, i in enumerate(idxs) if i in running]
                idxs = [idxs[k] for k in keep]
                actions = [actions[k] for k in keep]
                obs = TASK_ENV.get_obs_batch(idxs)
                box.send(epoch, step, idxs, obs, time.monotonic(), case, pose)
            log(
                path,
                event="committed",
                epoch=epoch,
                step=begin,
                executed=counts,
                wall=time.monotonic(),
                begin=t,
                observation_wall=msg["wall"],
                server_return=recv,
                first_action_end=first,
                action_times=action_times,
            )
        finished = True
    finally:
        box.set_idle()
        log(path, event="end", epoch=epoch, wall=time.monotonic(), steps=step, finished=finished)
