"""Build a process command with the unmodified evaluation, training and render settings."""

import json
import os
import re
import sys

from runtime import CKPT, INFO, LABEL, LOCAL, PROJ, PY, R, atomic, cases, env, link


def launch(kind, slot, gpu, task="stack_bowls", seed=0, seq=0, trial=1, path=None):
    is_sim = kind == "sim"
    marker = LOCAL / "instances" / slot / "seed.json"
    use = slot + "_" + kind
    envs = env(use, gpu, is_sim)
    envs["DOJO_SEED_FILE"] = str(marker)
    idx = int(re.sub("[^0-9]", "", slot))
    port = 23800 + idx * 2
    adapter_port = port + 1
    worker = LOCAL / "instances" / slot
    worker.mkdir(exist_ok=True, parents=True)
    cmd = [str(PY), "-u"]
    if kind == "policy":
        if not marker.exists():
            atomic(marker, dict(case="initial", seed=0))
        cmd += [
            str(LOCAL / "serve_b22.py"),
            "--ckpt_path",
            str(CKPT),
            "--port",
            str(port),
            "--use_bf16",
            "--checkpoint-metadata",
            "--idle_timeout",
            "-1",
        ]
        cwd = R
    elif kind == "adapter":
        cmd += [
            "-m",
            "examples.RoboDojo.eval_files.serve_adapter",
            "--checkpoint",
            str(CKPT),
            "--host",
            "127.0.0.1",
            "--port",
            str(adapter_port),
            "--policy-port",
            str(port),
            "--env-cfg",
            "arx_x5",
        ]
        cwd = R
    elif kind == "sim":
        if not any(c["task"] == task and c["seed"] == seed for c in cases()):
            raise ValueError("unknown case")
        key = f"s{seed}_{task}"
        run_id = f"dojo_{LABEL}_{key}"
        if path is None:
            path = PROJ / "results" / LABEL / key
        cwd = path / "runtime"
        cwd.mkdir(exist_ok=True, parents=True)
        for n in ("Assets", "env", "env_cfg", "XPolicyLab", "utils", "task", "src", "third_party", "scripts"):
            link(R / n, cwd / n)
        (cwd / "eval_result").mkdir(exist_ok=True)
        kitlog = path / f"kit_{trial}.log"
        # Kit reports the cards in PCI order. Verify the active UUID in every run. cuda:0 is the only visible CUDA device.
        vk = json.loads((LOCAL / "gpu.json").read_text())[str(gpu)]["kit"]
        kit = (
            " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
            f" --/renderer/multiGpu/enabled=false --/renderer/activeGpu={vk}"
            f" --/log/file={kitlog} --/plugins/carb.tasking.plugin/threadCount=4 --/plugins/omni.tbb.globalcontrol/maxThreadCount=4"
            " --/plugins/carb.tasking.plugin/fiberCount=512"
        )
        envs["ROBODOJO_RUN_ID"] = run_id
        atomic(marker, dict(case=key, attempt=trial, seed=int(seed)))
        cmd += [
            str(R / "src/eval_client/main.py"),
            "--task_name",
            task,
            "--env_cfg_type",
            "arx_x5",
            "--num_envs",
            "10",
            "--enable_cameras",
            "--kit_args",
            kit,
            "--device_id",
            "0",
            "--policy_name",
            "starVLA",
            "--port",
            str(adapter_port),
            "--protocol",
            "ws",
            "--host",
            "127.0.0.1",
            "--policy_server_url",
            f"ws://127.0.0.1:{adapter_port}",
            "--additional_info",
            INFO,
            "--seed",
            str(seed),
            "--headless",
        ]
    else:
        raise ValueError("unknown process")
    return cmd, envs, cwd


if __name__ == "__main__":
    kind, slot, gpu, *extra = sys.argv[1:]
    cmd, e, cwd = launch(kind, slot, gpu, *([extra[0], int(extra[1])] if extra else []))
    print("Launching", kind, cmd, cwd, flush=True)
    os.chdir(cwd)
    os.execve(cmd[0], cmd, e)
