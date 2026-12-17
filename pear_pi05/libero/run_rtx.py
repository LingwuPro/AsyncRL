"""Run normal-policy evaluations on selected RTX GPUs with independent failure reporting."""

import argparse
import ctypes
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from mujoco.egl import egl_ext as EGL


# Driver EGL devices -> CUDA ordinals; their enumeration orders need not match.
def egl_device_mapping() -> dict[int, int]:
    signature = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t))
    query = ctypes.cast(EGL.eglGetProcAddress(b"eglQueryDeviceAttribEXT"), signature)
    mapping = {}
    for index, device in enumerate(EGL.eglQueryDevicesEXT()):
        value = ctypes.c_ssize_t(-1)
        assert query(device, 0x323A, ctypes.byref(value)), "EGL_NV_device_cuda mapping unavailable"
        mapping[value.value] = index
    return mapping

# Selected GPU indices -> fixed 200-update EMA evaluations and per-process health logs.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, nargs="+", choices=range(8), default=list(range(8)))
    parser.add_argument("--reasoner-url", required=True)
    parser.add_argument("--token-file", type=Path, default=Path("work_dirs/reasoner.token"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    assert "--xla_gpu_enable_triton_gemm=false" in os.environ.get("XLA_FLAGS", "").split(), "Source env.rtx.sh: RTX numerical parity requires the validated backend setting"
    devices = egl_device_mapping()
    (root / "work_dirs/egl_device_map.json").write_text(json.dumps(devices, indent=2) + "\n")
    config = json.loads((root / "configs/pilot.json").read_text())
    experiments = [(condition, seed) for seed in config["seeds"] for condition in config["conditions"]]
    processes = []
    streams = []
    status_path = root / ("work_dirs/rtx_processes_" + "_".join(map(str, args.gpus)) + ".json")
    try:
        for gpu in args.gpus:
            condition, seed = experiments[gpu]
            name = f"{condition}_seed{seed}"
            output = root / "work_dirs/evaluation" / name
            assert not output.exists(), f"Existing evaluation {output}; preserve it before restarting"
            command = [str(root / ".venv/bin/python"), "-u", str(root / "evaluate.py"), "--condition", condition,
                       "--seed", str(seed), "--checkpoint", str(root / f"assets/checkpoints/{name}-200-ema.pkl"),
                       "--output", str(output)]
            if condition != "A":
                command += ["--remote-reasoner-url", args.reasoner_url, "--remote-reasoner-slot", name,
                            "--remote-token-file", str(args.token_file.resolve())]
            if condition == "D":
                command += ["--paired-publication"]
            environment = os.environ.copy()
            environment.pop("CUDA_VISIBLE_DEVICES", None)
            environment["ASYNC_POLICY_CUDA_DEVICE"] = str(gpu)
            environment["MUJOCO_EGL_DEVICE_ID"] = str(devices[gpu])
            log_path = root / f"work_dirs/evaluation_gpu{gpu}.log"
            stream = log_path.open("w")
            streams.append(stream)
            process = subprocess.Popen(command, cwd=root, env=environment, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            processes.append((gpu, name, process, log_path))
            print(json.dumps({"event": "started", "gpu": gpu, "egl_device": devices[gpu], "name": name,
                              "pid": process.pid, "command": command, "xla_flags": environment["XLA_FLAGS"]}), flush=True)
        while True:
            states = []
            for gpu, name, process, path in processes:
                lines = path.read_text(errors="replace").splitlines()
                state = {"gpu": gpu, "name": name, "pid": process.pid, "exit_code": process.poll(),
                         "last_output": lines[-1] if lines else "starting"}
                states.append(state)
                print(json.dumps({"event": "monitor", **state}), flush=True)
            temporary = status_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(states, indent=2) + "\n")
            os.replace(temporary, status_path)
            if all(process.poll() is not None for _, _, process, _ in processes):
                break
            for _ in range(60):
                if all(process.poll() is not None for _, _, process, _ in processes):
                    break
                time.sleep(1)
    finally:
        for _, _, process, _ in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=30)
        for stream in streams:
            stream.close()
    raise SystemExit(0 if all(process.returncode == 0 for _, _, process, _ in processes) else 1)


if __name__ == "__main__":
    main()
