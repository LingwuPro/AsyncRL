"""Public RoboDojo local evaluation entries for matched pi0.5-A and AsyncRL-D/E."""

import json
import os
import shutil
import subprocess
import sys
import time

import entry
from dojo_ipc import Inbox, atomic_json
from runtime import LOCAL, PROJ, RAM, R, atomic, link


def method_name(mode):
    return {"A": "pi05_A_60k", "D": "asyncrl_D_30k", "E": "asyncrl_E_30k", "B": "asyncrl_B_30k", "C": "asyncrl_C_30k"}[mode]


def inbox(slot):
    return RAM / f"box{slot}"


def port(slot):
    return 25100 + slot


def sim(slot, gpu, mode, task, seed=0, trial=1, batch_offset=0):
    label = method_name(mode)
    key = f"s{seed}_{task}"
    info = f"ckpt_name={label},action_type=joint"
    root = PROJ / "results" / label / key
    cmd, e, cwd = entry.launch("sim", f"w{slot}", gpu, task, seed, trial=trial, path=root)

    def replace(flag, s):
        cmd[cmd.index(flag) + 1] = s

    replace("--policy_name", "AsyncRL")
    replace("--port", str(port(slot)))
    replace("--policy_server_url", f"ws://127.0.0.1:{port(slot)}")
    replace("--additional_info", info)
    work = LOCAL / "logs" / label / key / f"trial{trial}"
    work.mkdir(exist_ok=True, parents=True)
    old = cmd[cmd.index("--kit_args") + 1]
    if "conveyor" in task:
        old += " --enable isaacsim.asset.gen.conveyor"
    replace("--kit_args", old.replace(str(root / f"kit_{trial}.log"), str(work / "kit.log")))
    e["PYTHONPATH"] += ":" + str(LOCAL)
    e.update(
        ROBODOJO_RUN_ID=f"dojo_{label}_{key}", ASYNC_BOX=str(inbox(slot)), ASYNC_LOG=str(work), ASYNC_CASE=key
    )
    box = Inbox(inbox(slot))
    box.set_idle()
    atomic_json(
        box.root / "run.json",
        dict(case=key, seed=seed, trial=trial, log=str(work), batch_offset=batch_offset, nonce=time.time_ns()),
    )
    atomic(
        work / "launch.json",
        dict(
            mode=mode,
            slot=slot,
            gpu=gpu,
            cmd=cmd,
            start=time.time(),
            pid=os.getpid(),
            cuda=e["CUDA_VISIBLE_DEVICES"],
            run_id=e["ROBODOJO_RUN_ID"],
            batch_offset=batch_offset,
        ),
    )
    # Keep library lookup local. Only official artifacts are written through to shared storage.
    sandbox = work / "cwd"
    sandbox.mkdir(parents=True, exist_ok=True)
    for name in ("Assets", "env", "env_cfg", "XPolicyLab", "utils", "task", "src", "third_party", "scripts"):
        link(R / name, sandbox / name)
    link(cwd / "eval_result", sandbox / "eval_result")
    return cmd, e, sandbox, work


def policy(slot, gpu, mode, checkpoint=None):
    args = ["--mode", mode, "--box", str(inbox(slot)), "--port", str(port(slot))]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    cuda = json.loads((LOCAL / "gpu.json").read_text())[str(gpu)]["uuid"]
    cmd = [
        "bash",
        "-c",
        'source env_pi.sh; export CUDA_VISIBLE_DEVICES="$1"; shift; exec ./py -u serve_pi05.py "$@"',
        "policy",
        cuda,
    ] + args
    return cmd


def copy_logs(work):
    dst = PROJ / "logs" / work.relative_to(LOCAL / "logs")
    dst.mkdir(exist_ok=True, parents=True)
    for f in work.glob("*"):
        if f.is_file():
            shutil.copy2(f, dst / f.name)


if __name__ == "__main__":
    mode, slot, gpu, task, seed = sys.argv[1:6]
    cmd, e, cwd, work = sim(
        int(slot), int(gpu), mode, task, int(seed), int(sys.argv[6]) if len(sys.argv) > 6 else 1
    )
    with (work / "sim.log").open("wb") as f:
        p = subprocess.Popen(cmd, env=e, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
        print("Spawn", p.pid, mode, slot, task, seed, work, flush=True)
        rc = p.wait()
    copy_logs(work)
    sys.exit(rc)
