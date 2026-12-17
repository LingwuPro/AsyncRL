"""Fixed-period LIBERO loop with independent action and reasoning processes."""

import argparse
import hashlib
import json
import os
import subprocess
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from assets.prompts.libero_controller import MotionController
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image
from protocol import atomic_npz, read_npz
from remote_reasoner import request as remote_request
from scipy.spatial.transform import Rotation


# Task specification, resolution and reset seed -> isolated environment with fresh model/render state.
def create_environment(task: Any, resolution: int, seed: int) -> Any:
    np.random.seed(seed)
    env = OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
                            camera_heights=resolution, camera_widths=resolution)
    env.seed(seed)
    env.reset()
    return env


# Current simulator observation -> shared observation mailbox; no hidden scene/object state is exported.
def publish_observation(path: Path, env: Any, obs: dict[str, Any], instruction: str,
                        episode_id: str, step: int, period: float, sampling_seed: int, publication: str) -> None:
    metadata = {"episode_id": episode_id, "round_id": 0, "step": step, "sim_time": step * period,
                "wall_time": time.monotonic(), "instruction": instruction, "sampling_seed": sampling_seed, "publication_condition": publication,
                "pear_state": MotionController.state(env, obs)}
    state = np.concatenate((obs["robot0_eef_pos"], Rotation.from_quat(obs["robot0_eef_quat"]).as_rotvec(),
                            obs["robot0_gripper_qpos"]))
    values = dict(metadata=json.dumps(metadata), state=state.astype(np.float32),
               image=np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
               wrist_image=np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
               pear_image=np.ascontiguousarray(env.sim.render(camera_name="agentview", width=512, height=512)[::-1, ::-1]),
               pear_wrist_image=np.ascontiguousarray(env.sim.render(camera_name="robot0_eye_in_hand", width=512, height=512)[::-1, ::-1]))
    if step == 0:
        atomic_npz(path.with_name("episode_initial.npz"), **values)
    atomic_npz(path, **values)


# Owned services -> stop on action failure, but record reasoning failure and keep control advancing.
def check_services(processes: list[subprocess.Popen], ipc: Path) -> None:
    for index, process in enumerate(processes):
        code = process.poll()
        if code is not None:
            if index == 0:
                raise RuntimeError(f"Action worker PID {process.pid} exited with status {code}")
            marker = ipc / "system2/failed.json"
            if not marker.exists():
                marker.parent.mkdir(parents=True, exist_ok=True)
                event = {"event": "reasoner_failed", "pid": process.pid, "exit_code": code,
                         "wall_time": time.monotonic()}
                marker.write_text(json.dumps(event) + "\n")
                print(json.dumps(event), flush=True)


# Checkpoint and publication policy -> real control-step logs, latencies and official task results.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=("A", "B", "C", "D", "E"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--acceptance-steps", type=int, default=200)
    parser.add_argument("--synchronous", action="store_true")
    parser.add_argument("--paired-publication", action="store_true")
    parser.add_argument("--remote-reasoner-url")
    parser.add_argument("--remote-reasoner-slot")
    parser.add_argument("--remote-token-file", type=Path)
    args = parser.parse_args()
    assert args.checkpoint is not None or (args.native and args.condition == "A")
    assert not args.paired_publication or args.condition == "D"
    publications = ["D", "E"] if args.paired_publication else [args.condition]
    args.output.mkdir(parents=True, exist_ok=False)
    ipc = args.output / "ipc"
    ipc.mkdir()
    config = json.loads(Path("configs/pilot.json").read_text())
    period, replan = config["control_period_seconds"], config["replan_steps"]
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task_ids = config["evaluation_tasks"] if args.task is None else [args.task]
    task_id = task_ids[0]
    task = suite.get_task(task_id)
    env = create_environment(task, config["policy_render_resolution"], config["evaluation_seed"])
    states = suite.get_task_init_states(task_id)
    obs = env.set_init_state(states[0])
    publish_observation(ipc / "observation.npz", env, obs, task.language, "warmup", 0, period, config["generation_seed"], args.condition)
    root = Path(__file__).resolve().parent
    actor_command = [str(root / ".venv/bin/python"), "-u", str(root / "actor.py"), "--ipc", str(ipc),
                     "--condition", args.condition, "--seed", str(args.seed)]
    if args.checkpoint is not None:
        actor_command += ["--checkpoint", str(args.checkpoint)]
    processes: list[subprocess.Popen] = []
    streams = []
    episodes = []
    total_steps = 0
    policy_steps = 0
    publication_steps = {name: 0 for name in publications}
    latencies = []
    lateness = []
    fallbacks = 0
    prefix_actions = 0
    stale_predictions = 0
    paired_state = None
    run_id = uuid.uuid4().hex
    paired_initial = None
    try:
        actor_log = (args.output / "actor.log").open("w")
        streams.append(actor_log)
        worker_directory = Path(os.environ["TMPDIR"]).resolve()
        actor_environment = os.environ.copy()
        if "ASYNC_POLICY_CUDA_DEVICE" in actor_environment:
            actor_environment["CUDA_VISIBLE_DEVICES"] = actor_environment["ASYNC_POLICY_CUDA_DEVICE"]
            actor_environment.pop("MUJOCO_EGL_DEVICE_ID", None)
        processes.append(subprocess.Popen(actor_command, cwd=worker_directory, env=actor_environment,
                                          stdout=actor_log, stderr=subprocess.STDOUT))
        if args.condition != "A":
            s2_log = (args.output / "system2.log").open("w")
            streams.append(s2_log)
            if args.remote_reasoner_url is not None:
                assert args.remote_reasoner_slot is not None and args.remote_token_file is not None
                command = [str(root / ".venv/bin/python"), "-u", str(root / "remote_reasoner.py"), "client",
                           "--ipc", str(ipc.resolve()), "--url", args.remote_reasoner_url,
                           "--slot", args.remote_reasoner_slot, "--token-file", str(args.remote_token_file.resolve())]
            else:
                command = [str(root / ".venv-s2/bin/python"), "-u", str(root / "system2.py"), "--serve", "--publish", args.condition,
                           "--observation", str(ipc / "observation.npz"), "--output", str(ipc / "system2")]
            processes.append(subprocess.Popen(command, cwd=worker_directory, stdout=s2_log, stderr=subprocess.STDOUT))
        ready = [ipc / "actor_ready"] + ([] if args.condition == "A" else [ipc / "system2/ready"])
        last_report = time.monotonic()
        while not (ready[0].exists() and (len(ready) == 1 or ready[1].exists() or (ipc / "system2/failed.json").exists())):
            check_services(processes, ipc)
            if time.monotonic() - last_report >= 30:
                print(json.dumps({"event": "worker_warmup", "ready": [path.exists() for path in ready]}), flush=True)
                last_report = time.monotonic()
            time.sleep(0.1)
        with (args.output / "control.jsonl").open("w") as control:
            while len(episodes) < len(task_ids) * config["evaluation_episodes_per_task"] * len(publications):
                episode_index = len(episodes)
                trial_index = episode_index // len(publications)
                publication = publications[episode_index % len(publications)]
                next_task_id = task_ids[trial_index // config["evaluation_episodes_per_task"]]
                local_episode = trial_index % config["evaluation_episodes_per_task"]
                if next_task_id != task_id:
                    task_id = next_task_id
                    task = suite.get_task(task_id)
                    states = suite.get_task_init_states(task_id)
                sampling_seed = config["generation_seed"] + task_id * config["evaluation_episodes_per_task"] + local_episode
                reset_seed = config["evaluation_seed"] + task_id * config["evaluation_episodes_per_task"] + local_episode
                episode_id = f"{run_id}-{episode_index}"
                env.close()
                env = create_environment(task, config["policy_render_resolution"], reset_seed)
                obs = env.set_init_state(states[local_episode % len(states)])
                for _ in range(config["settle_steps"]):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                if args.paired_publication:
                    if publication == "D":
                        paired_state = env.get_sim_state().copy()
                    assert paired_state is not None
                    obs = env.set_init_state(paired_state)
                initial = {"reset_seed": reset_seed, "sampling_seed": sampling_seed,
                           "sim_state_sha256": hashlib.sha256(env.get_sim_state().tobytes()).hexdigest(),
                           "image_sha256": hashlib.sha256(obs["agentview_image"].tobytes()).hexdigest(),
                           "wrist_sha256": hashlib.sha256(obs["robot0_eye_in_hand_image"].tobytes()).hexdigest()}
                if args.paired_publication:
                    if publication == "D":
                        paired_initial = initial
                    else:
                        assert initial == paired_initial, "D/E initial observations or simulator state differ"
                queue: deque = deque()
                last_prediction = -1
                last_gripper = -1.0
                publish_observation(ipc / "observation.npz", env, obs, task.language, episode_id, 0, period, sampling_seed, publication)
                Image.fromarray(obs["agentview_image"][::-1, ::-1]).save(args.output / f"episode-{episode_index}-initial.png")
                started = time.monotonic()
                success = False
                for step in range(config["evaluation_max_control_steps"]):
                    check_services(processes, ipc)
                    deadline = started + step * period
                    time.sleep(max(0, deadline - time.monotonic()))
                    late = max(0, time.monotonic() - deadline)
                    lateness.append(late)
                    while not queue and (ipc / "actions.npz").exists():
                        value = read_npz(ipc / "actions.npz")
                        event = json.loads(str(value["metadata"]))
                        actions = value["actions"]
                        if event["episode_id"] == episode_id and event["prediction_id"] > last_prediction:
                            assert event["observation_step"] <= step
                            last_prediction = event["prediction_id"]
                            offset = step - event["observation_step"]
                            if offset < len(actions):
                                event["execution_offset"] = offset
                                queue.extend((action, event) for action in actions[offset:offset + replan])
                            else:
                                stale_predictions += 1
                        if queue or not args.synchronous:
                            break
                        check_services(processes, ipc)
                        time.sleep(0.005)
                    event = None
                    if queue:
                        action, event = queue.popleft()
                        policy_steps += 1
                        publication_steps[publication] += 1
                        last_gripper = float(action[-1])
                        latencies.append(time.monotonic() - event["observation_wall_time"])
                        snapshot = event["snapshot"]
                        if snapshot is not None and not snapshot["reasoning_finished"] and snapshot["prefix_length"] > 0:
                            prefix_actions += 1
                    else:
                        action = np.array([0.0] * 6 + [last_gripper])
                        fallbacks += 1
                    executed = time.monotonic()
                    obs, _, done, _ = env.step(action.tolist())
                    total_steps += 1
                    record = {"episode_id": episode_id, "publication_condition": publication, "task": task_id, "step": step + 1, "total_steps": total_steps,
                              "sim_time": (step + 1) * period, "execute_wall_time": executed,
                              "deadline_lateness_seconds": late, "action": action.tolist(),
                              "fallback": event is None, "prediction": event, "official_success": bool(done)}
                    control.write(json.dumps(record) + "\n")
                    control.flush()
                    publish_observation(ipc / "observation.npz", env, obs, task.language, episode_id, step + 1, period, sampling_seed, publication)
                    if step % 20 == 0:
                        print(json.dumps({"event": "control", "step": step + 1, "total_steps": total_steps,
                                          "fallbacks": fallbacks, "success": bool(done), "lateness": late}), flush=True)
                    if all(count >= args.acceptance_steps for count in publication_steps.values()) and not (args.output / "runtime_acceptance.json").exists():
                        acceptance = {"condition": args.condition, "seed": args.seed,
                            "policy_control_steps": policy_steps, "publication_control_steps": publication_steps, "control_steps": total_steps,
                            "training_checkpoint": str(args.checkpoint), "evaluation_complete": False,
                            "planned_episodes": len(task_ids) * config["evaluation_episodes_per_task"] * len(publications),
                            "configuration": config, "paired_publication": args.paired_publication}
                        acceptance["device_assignment"] = {"policy_cuda_device": actor_environment.get("CUDA_VISIBLE_DEVICES"),
                                                           "renderer_egl_device": os.environ.get("MUJOCO_EGL_DEVICE_ID")}
                        acceptance["reasoner_failed"] = (ipc / "system2/failed.json").exists()
                        (args.output / "runtime_acceptance.json").write_text(json.dumps(acceptance, indent=2) + "\n")
                    if done:
                        success = True
                        break
                episodes.append({"episode_id": episode_id, "publication_condition": publication, "task": task_id, "success": success, "steps": step + 1,
                                 "initial": initial,
                                 "sim_seconds": (step + 1) * period, "wall_seconds": time.monotonic() - started})
                Image.fromarray(obs["agentview_image"][::-1, ::-1]).save(args.output / f"episode-{episode_index}-final.png")
                (args.output / "progress.json").write_text(json.dumps({"episodes": episodes,
                    "policy_control_steps": policy_steps, "publication_control_steps": publication_steps, "control_steps": total_steps,
                    "evaluation_complete": False}, indent=2) + "\n")
        result = {"condition": args.condition, "seed": args.seed, "tasks": task_ids, "evaluation_complete": True,
                  "native_pretrained": args.native, "checkpoint": str(args.checkpoint), "control_steps": total_steps,
                  "paired_publication": args.paired_publication,
                  "policy_control_steps": policy_steps, "publication_control_steps": publication_steps,
                  "publication_results": {name: {"episodes": sum(row["publication_condition"] == name for row in episodes),
                      "official_successes": sum(row["success"] for row in episodes if row["publication_condition"] == name)} for name in publications},
                  "stale_predictions_dropped": stale_predictions,
                  "episodes": episodes, "fallback_steps": fallbacks, "prefix_conditioned_steps": prefix_actions,
                  "combined_latency_p50_p95_seconds": np.percentile(latencies, [50, 95]).tolist() if latencies else None,
                  "lateness_p50_p95_seconds": np.percentile(lateness, [50, 95]).tolist(),
                  "realtime_deadlines_met": bool(max(lateness) < period),
                  "timing_mode": "synchronous_debug" if args.synchronous else "measured_wall_clock_control_attempt",
                  "clock": "single_host_monotonic", "reasoner_failed": (ipc / "system2/failed.json").exists()}
        result["clock"] = "rtx_monotonic_snapshot_receipt_with_bounded_remote_event_mapping" if args.remote_reasoner_url else "single_host_monotonic"
        result["reset_protocol"] = "canonical_post_settle_state_for_pairs" if args.paired_publication else "fresh_environment_per_episode_seeded_before_construction"
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    finally:
        (ipc / "stop").touch()
        if (ipc / "system2").exists():
            (ipc / "system2/stop").touch()
        for process in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for stream in streams:
            stream.close()
        if args.remote_reasoner_url is not None and args.condition != "A":
            remote_request(args.remote_reasoner_url.rstrip("/") + "/" + args.remote_reasoner_slot + "/stop",
                           args.remote_token_file.read_text().strip(), b"")
        env.close()


if __name__ == "__main__":
    main()
