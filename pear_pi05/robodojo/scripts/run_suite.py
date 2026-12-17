"""Run a fixed RoboDojo public simulation suite with exclusive same-GPU slots."""

import argparse
import collections
import fcntl
import json
import math
import re
import shutil
import signal
import subprocess
import threading
import time
import traceback

import psutil

from audit import BASE, aggregate, audit_case, outputs, required, runid
from entry import launch
from runtime import CKPT, LABEL, LOCAL, PROJ, PY, R, atomic, cases, sha

START = [
    "stack_bowls",
    "build_tower",
    "cover_blocks",
    "classify_objects",
    "general_pickup",
    "stack_blocks",
    "insert_tubes",
    "stack_bowls_random",
]
META = json.loads((PROJ / "config/manifest.json").read_text())
LOCK = threading.RLock()
HALT = threading.Event()
LOGDIR = PROJ / "logs" / LABEL
LOGDIR.mkdir(exist_ok=True, parents=True)
SERVICES = {}
ACTIVE = {}
DONE = {}
FAILED = {}
queue = collections.deque()


def say(*x):
    with LOCK:
        print(time.strftime("%F %T", time.gmtime()), *x, flush=True)


def note():
    with LOCK:
        atomic(
            BASE / "status.json",
            dict(
                utc=time.strftime("%FT%TZ", time.gmtime()),
                queued=len(queue),
                running=ACTIVE,
                completed=len(DONE),
                episodes=sum(a["episodes"] for a in DONE.values()),
                failed=FAILED,
                stop_requested=HALT.is_set(),
            ),
        )


def should_stop():
    if (BASE / "STOP").exists():
        HALT.set()
    return HALT.is_set()


def tail(log, size=16384):
    if not log.exists():
        return ""
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - size))
        return f.read().decode(errors="replace")


def processes():
    return [p for p in psutil.process_iter(["cmdline", "pid"]) if p.cmdline()[:2] == [str(PY), "-u"]]


def meta_process(proc):
    return dict(pid=proc.pid, created=proc.create_time(), cmd=proc.cmdline(), cwd=proc.cwd())


def pick(kind, i):
    token = str(23800 + 2 * i + (kind == "adapter"))
    for p in processes():
        args = p.cmdline()
        name = {
            "policy": str(LOCAL / "serve_b22.py"),
            "adapter": "examples.RoboDojo.eval_files.serve_adapter",
            "sim": str(R / "src/eval_client/main.py"),
        }[kind]
        if (
            name in args
            and "--port" in args
            and args[args.index("--port") + 1] == (str(23801 + i * 2) if kind == "sim" else token)
        ):
            return p
    return None


def alive(proc):
    try:
        return proc is not None and proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def retire(proc):
    if not alive(proc):
        return
    try:
        children = proc.children(recursive=True)
        proc.terminate()
        _, left = psutil.wait_procs([proc], timeout=10)
        for p in left + children:
            try:
                if alive(p):
                    p.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(left, timeout=3)
    except psutil.NoSuchProcess:
        pass


def spawn(spec, log):
    cmd, e, cwd = spec
    with log.open("wb") as f:
        return psutil.Popen(cmd, cwd=cwd, env=e, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


def wait_for(p, log, needle, seconds):
    end = time.monotonic() + seconds
    while alive(p) and not should_stop() and time.monotonic() < end:
        if needle in tail(log):
            return
        HALT.wait(2)
    raise RuntimeError(f"failed to start {log}: {tail(log, 500)}")


def new_services(i, gpu, adopt=False):
    ps = {}
    now = int(time.time())
    try:
        for kind, short, needle in [
            ("policy", "pol", "server listening on"),
            ("adapter", "ad", "listening on ws://"),
        ]:
            file = LOCAL / f"{short}{i}.log" if adopt else LOGDIR / f"w{i}_{kind}_{now}.log"
            p = pick(kind, i)
            if adopt:
                required(alive(p), f"no {kind} for slot {i}")
                assert p is not None
            else:
                required(p is None, f"port in use by {kind} for slot {i}")
                p = spawn(launch(kind, f"w{i}", gpu), file)
            ps[kind] = (p, file)
            wait_for(p, file, needle, 480)
            if kind == "policy":
                data = json.loads(
                    next(
                        x.split("READY_METADATA ", 1)[1]
                        for x in file.read_text().splitlines()
                        if x.startswith("READY_METADATA ")
                    )
                )
                required(
                    data["checkpoint_path"] == str(CKPT)
                    and data["framework"] == "QwenMoTExpert"
                    and data["num_inference_timesteps"] == 10
                    and data["inference_dtype"] == "bf16",
                    "policy mismatch",
                )
            required(
                p.environ().get("CUDA_VISIBLE_DEVICES") == META["hardware"][str(gpu)]["uuid"],
                "service on wrong card",
            )
        atomic(
            LOGDIR / f"w{i}_identity_{now}.json",
            dict(identity=data, slot=i, gpu=gpu, servers={k: meta_process(v[0]) for k, v in ps.items()}),
        )
        SERVICES[i] = ps
        return ps
    except BaseException:
        if not adopt:
            for p, f in ps.values():
                retire(p)
        raise


def close_services(i):
    ps = SERVICES.pop(i, {})
    for kind in ("adapter", "policy"):
        if kind in ps:
            p, log = ps[kind]
            retire(p)
            if log.parent == LOCAL:
                shutil.copyfile(log, LOGDIR / f"adopted_{log.name}")


def current_path(c):
    return BASE / c["key"]


def finish(c, rc, seconds, gpu, slot, log, trial):
    p = current_path(c)
    required(rc == 0, f"simulator return code {rc}")
    text = log.read_text(errors="replace")
    active = re.search(
        r"\|\s*(\d+)\s*\|\s*NVIDIA [^|\n]+\|\s*Yes:\s*0\s*\|[^\n]*\n[^\n]*\|\s*([0-9a-f]{8})\.\.", text, re.I
    )
    required(
        active
        and int(active.group(1)) == int(gpu)
        and META["hardware"][str(gpu)]["uuid"].lower().startswith("gpu-" + active.group(2).lower()),
        "unable to verify active render GPU",
    )
    for error in [
        "GPU Foundation is not initialized",
        "[Eval] unhandled exception",
        "No space left on device",
        "Failed to finalize video",
        "CUDA out of memory",
        "device-side assert",
        "[FATAL]",
        "activeGpu 0 is not compatible",
        "Traceback (most recent call last)",
    ]:
        required(error not in text, f"failed simulator check: {error}")
    records, part = audit_case(c, META)
    extras = part["layout_gaps"]
    if extras:
        required("unstable" in text.lower() or "abandon" in text.lower(), f"irregular layouts {extras}")
    signal_log = SERVICES[slot]["policy"][1]
    counter = signal_log.read_text(errors="replace")
    required(('"case": "' + c["key"] + '"') in counter, "no per-case policy inference detected")
    details = dict(
        **part,
        task=c["task"],
        seed=c["seed"],
        gpu=gpu,
        slot=slot,
        trial=trial,
        returncode=rc,
        wall_s=round(seconds, 3),
        checkpoint_sha256=META["checkpoint_sha256"],
        simulator_log=log.name,
        simulator_sha256=sha(log),
        checked_utc=time.strftime("%FT%TZ", time.gmtime()),
    )
    atomic(p / "verified.json", details)
    with LOCK:
        DONE[c["key"]] = details
    say(
        "PASS",
        c["key"],
        f"gpu={gpu} n={len(records)} successes={part['successes']} stage_sum={part['score_sum']:.4f} wall={seconds:.1f}",
    )


def run_one(c, gpu, i, trial, adopt=False):
    key = c["key"]
    path = current_path(c)
    path.mkdir(exist_ok=True, parents=True)
    log = path / f"client_{trial}.log"
    if adopt:
        log = LOCAL / f"sim{i}.log"
        proc = pick("sim", i)
        assert proc is not None
        required(
            alive(proc)
            and proc.cmdline()[proc.cmdline().index("--task_name") + 1] == c["task"]
            and proc.cwd() == str(path / "runtime"),
            "initial process mismatch",
        )
        required(proc.environ().get("ROBODOJO_RUN_ID") == runid(c), "run id mismatch")
    else:
        required(pick("sim", i) is None, "simulator slot busy")
        proc = spawn(launch("sim", f"w{i}", gpu, c["task"], c["seed"], trial=trial), log)
    start = proc.create_time()
    receipt = dict(
        **meta_process(proc),
        case=c,
        slot=i,
        physical=gpu,
        trial=trial,
        adopted=adopt,
        log=str(log),
        start=start,
    )
    atomic(path / f"launch_{trial}.json", receipt)
    with LOCK:
        ACTIVE[i] = dict(key=key, gpu=gpu, trial=trial, pid=proc.pid, started=start, log=str(log))
    say("ADOPT" if adopt else "START", key, "gpu", gpu, "slot", i, "trial", trial)
    last = time.monotonic()
    sz = None
    bad = None
    try:
        while alive(proc):
            if should_stop():
                raise InterruptedError("stop requested")
            if not all(alive(v[0]) for v in SERVICES[i].values()):
                raise RuntimeError("policy service failed")
            size = log.stat().st_size
            if size != sz:
                sz = size
                last = time.monotonic()
            info = tail(log, 6000)
            if any(
                bad in info
                for bad in (
                    "[Eval] unhandled exception",
                    "CUDA out of memory",
                    "No space left on device",
                    "GPU Foundation is not initialized",
                    "Failed to finalize video",
                    "device-side assert",
                )
            ):
                bad = "runtime fault: " + info[-400:]
                break
            if time.monotonic() - last > 900:
                bad = "no simulator output for 900 seconds"
                break
            HALT.wait(5)
        if bad:
            raise RuntimeError(bad)
        if adopt:
            fp = LOCAL / f"sim{i}.rc"
            for _ in range(20):
                if fp.exists() and fp.read_text().strip():
                    break
                HALT.wait(0.5)
            rc = int(fp.read_text().strip())
            dest = path / f"client_{trial}.log"
            shutil.copyfile(log, dest)
            log = dest
        else:
            rc = proc.wait(timeout=5)
        elapsed = time.time() - start
        atomic(path / f"exit_{trial}.json", dict(returncode=rc, elapsed=elapsed))
        finish(c, rc, elapsed, gpu, i, log, trial)
    finally:
        retire(proc)
        with LOCK:
            ACTIVE.pop(i, None)


def archive_unfinished(c, why):
    path = current_path(c)
    if not path.exists():
        return
    if (path / "verified.json").exists():
        raise ValueError("unexpected verified result")
    prev = BASE / "incomplete" / f"{c['key']}_{time.time_ns()}"
    prev.parent.mkdir(exist_ok=True)
    atomic(path / "failure.json", {"why": why})
    path.rename(prev)


def worker(i, gpu, adopt, c=None):
    try:
        new_services(i, gpu, adopt=adopt)
        while not should_stop():
            if c is None:
                with LOCK:
                    if not queue:
                        break
                    c = queue.popleft()
            for trial in range(1, 4):
                try:
                    if not adopt:
                        archive_unfinished(c, "prior incomplete group; fresh restart from layout zero")
                    run_one(c, gpu, i, trial, adopt=adopt)
                    break
                except InterruptedError:
                    return
                except Exception as exc:
                    log = LOGDIR / f"{c['key']}_issue_{time.time_ns()}.log"
                    log.write_text(traceback.format_exc())
                    say("ISSUE", c["key"], str(exc)[-400:])
                    if trial == 3:
                        with LOCK:
                            FAILED[c["key"]] = str(exc)
                        break
                    if adopt and alive(pick("sim", i)):
                        raise
                    if not all(alive(v[0]) for v in SERVICES[i].values()):
                        close_services(i)
                        new_services(i, gpu)
                    if HALT.wait(5):
                        return
                finally:
                    adopt = False
            note()
            c = None
    except Exception:
        say("WORKER ERROR", i, traceback.format_exc())
        if c:
            with LOCK:
                FAILED[c["key"]] = "worker stopped"
    finally:
        if not should_stop() and pick("sim", i) is None:
            close_services(i)


def priority(c):
    path = R / "task/RoboDojo/tasks" / (c["task"] + ".py")
    match = re.search(r"step_lim\s*=\s*(\d+)", path.read_text())
    assert match is not None, path
    limit = int(match[1])
    groups = math.ceil(c["episodes"] / (5 if c["task"].endswith("_random") else 10))
    return (c["seed"], -groups * limit, c["task"])


def main():
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    ap = argparse.ArgumentParser()
    ap.add_argument("--adopt-first-eight", action="store_true")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    args = ap.parse_args()
    BASE.mkdir(exist_ok=True, parents=True)
    mutex = (BASE / "run.lock").open("a")
    fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
    required(not (BASE / "STOP").exists(), "STOP present")
    devices = [int(x) for x in args.gpus.split(",")]
    required(not args.adopt_first_eight or devices[:8] == list(range(8)), "unexpected adoption order")
    bykey = {c["key"]: c for c in cases()}
    adoption = {i: bykey["s0_" + t] for i, t in enumerate(START)} if args.adopt_first_eight else {}
    for c in sorted(cases(), key=priority):
        done = current_path(c) / "verified.json"
        if done.exists():
            d = json.loads(done.read_text())
            required(
                d["checkpoint_sha256"] == META["checkpoint_sha256"]
                and d["result_sha256"] == sha(outputs(c)[0])
                and d["episodes"] == c["episodes"],
                "previous result mismatch",
            )
            DONE[c["key"]] = d
        elif c not in adoption.values():
            queue.append(c)
    required(META["cases"] == cases() and sha(CKPT) == META["checkpoint_sha256"], "model/plan changed")
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *x: HALT.set())
    threads = []
    for i, gpu in enumerate(devices):
        t = threading.Thread(target=worker, args=(i, gpu, i in adoption, adoption.get(i)))
        threads.append(t)
        t.start()
        if i not in adoption:
            HALT.wait(2)
    last = 0
    known = -1
    while any(t.is_alive() for t in threads):
        note()
        if len(DONE) != known or time.time() - last > 180:
            known = len(DONE)
            last = time.time()
            say("STATUS", known, "of 162, active", len(ACTIVE), "queued", len(queue), "failed", len(FAILED))
            try:
                aggregate()
            except Exception:
                say("progress refresh", traceback.format_exc()[-500:])
        for t in threads:
            t.join(1)
    note()
    report = aggregate(fresh=True)
    if not report["complete"] or report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    import math

    main()
