"""Eight independent GPU experiments with owned-process monitoring and explicit stage failures."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any


# GPU-tagged commands -> monitored concurrent processes; failures never count as completed runs.
def launch(jobs: list[dict[str, Any]]) -> None:
    processes = []
    streams = []
    try:
        for job in jobs:
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = str(job["gpu"])
            log = Path(job["log"])
            log.parent.mkdir(parents=True, exist_ok=True)
            stream = log.open("w")
            streams.append(stream)
            directory = Path(os.environ["TMPDIR"]).resolve() if "train.py" in job["command"] else Path.cwd()
            command = [str((Path.cwd() / item).resolve()) if item == "train.py" else item for item in job["command"]]
            process = subprocess.Popen(command, env=environment, cwd=directory, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            processes.append((job, process))
            print(json.dumps({"event": "started", "gpu": job["gpu"], "pid": process.pid,
                              "command": job["command"], "log": str(log)}), flush=True)
        while True:
            complete = True
            for job, process in processes:
                code = process.poll()
                complete = complete and code is not None
                if code is not None and code != 0:
                    raise RuntimeError(f"GPU {job['gpu']} failed with code {code}; see {job['log']}")
            if complete:
                break
            for job, process in processes:
                lines = Path(job["log"]).read_text(errors="replace").splitlines()
                print(json.dumps({"event": "monitor", "gpu": job["gpu"], "pid": process.pid,
                                  "exit_code": process.poll(), "last_output": lines[-1] if lines else "starting"}), flush=True)
            for _ in range(60):
                if all(process.poll() is not None for _, process in processes):
                    break
                time.sleep(1)
    finally:
        for _, process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        for stream in streams:
            stream.close()


# Phase argument -> frozen caching, eight matched training jobs, and paired D/E evaluation jobs.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("cache", "train", "evaluate", "resume", "pilot", "all"), required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    config = json.loads((root / "configs/pilot.json").read_text())
    experiments = [(gpu, condition, seed) for gpu, (seed, condition) in enumerate(
        (seed, condition) for seed in config["seeds"] for condition in config["conditions"])]
    if args.phase in ("cache", "all"):
        for name in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
            assert (root / "assets/pear" / f"{name}.verified.json").exists(), f"Unverified model shard {name}"
        assert len(json.loads(Path("work_dirs/anchors/index.json").read_text())) == 100
        launch([{"gpu": gpu, "command": [str(root / ".venv-s2/bin/python"), "-u", "cache.py", "--shard", str(gpu), "--shards", "8"],
                 "log": f"work_dirs/logs/cache_gpu{gpu}.log"} for gpu in range(8)])
    if args.phase in ("train", "pilot", "all"):
        assert len(list(Path("work_dirs/cache").glob("*/index.json"))) == 100
        jobs = []
        for gpu, condition, seed in experiments:
            output = f"work_dirs/runs/{condition}_seed{seed}"
            if Path(output, "metrics.jsonl").exists():
                raise FileExistsError(f"Existing training metrics in {output}; inspect before resuming/restarting")
            command = [str(root / ".venv/bin/python"), "-u", "train.py", "--condition", condition,
                       "--seed", str(seed), "--output", output]
            if args.phase in ("pilot", "all"):
                command += ["--checkpoint-boundary", str(config["runtime_acceptance_updates"])]
            jobs.append({"gpu": gpu, "command": command, "log": f"work_dirs/logs/train_gpu{gpu}.log"})
        launch(jobs)
    if args.phase in ("evaluate", "pilot", "all"):
        jobs = []
        for gpu, condition, seed in experiments:
            filename = f"checkpoint-{config['runtime_acceptance_updates']:06d}.pkl" if args.phase in ("pilot", "all") else "checkpoint.pkl"
            checkpoint = Path(f"work_dirs/runs/{condition}_seed{seed}") / filename
            assert checkpoint.exists()
            command = [str(root / ".venv/bin/python"), "-u", "evaluate.py", "--condition", condition,
                       "--seed", str(seed), "--checkpoint", str(checkpoint), "--output", f"work_dirs/evaluation/{condition}_seed{seed}"]
            if condition == "D":
                command += ["--paired-publication"]
            jobs.append({"gpu": gpu, "command": command, "log": f"work_dirs/logs/evaluate_gpu{gpu}.log"})
        launch(jobs)
    if args.phase in ("resume", "pilot", "all"):
        jobs = []
        for gpu, condition, seed in experiments:
            output = f"work_dirs/runs/{condition}_seed{seed}"
            command = [str(root / ".venv/bin/python"), "-u", "train.py", "--condition", condition,
                       "--seed", str(seed), "--output", output, "--resume", f"{output}/checkpoint.pkl"]
            jobs.append({"gpu": gpu, "command": command, "log": f"work_dirs/logs/resume_gpu{gpu}.log"})
        launch(jobs)
    print(json.dumps({"event": "phase_processes_finished", "phase": args.phase, "goal_complete": False}), flush=True)


if __name__ == "__main__":
    main()
