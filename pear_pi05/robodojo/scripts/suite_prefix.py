"""Run full native RoboDojo groups, in parallel on a single host. No policy-server calls to PEAR."""

import argparse
import collections
import fcntl
import json
import math
import os
import re
import signal
import socket
import subprocess
import time
import traceback
from pathlib import Path

import psutil

from audit_prefix import FATAL_GPU, BASE_INFO, folder, gather, load_native, outputs, verify_case, verify_log
from control_groups import config_file, deployed_dir
from committed_batches import CRASH, retain_checkpoint
from dojo_ipc import Inbox, log
from entry_prefix import copy_logs, inbox, method_name, policy, port, sim
from runtime import LOCAL, PROJ, RAM, R, atomic, cases, sha


def priority(c):
    path = R / "task/RoboDojo/tasks" / (c["task"] + ".py")
    match = re.search(r"step_lim\s*=\s*(\d+)", path.read_text())
    assert match is not None, path
    limit = int(match[1])
    groups = math.ceil(c["episodes"] / (5 if c["task"].endswith("_random") else 10))
    return (0 if c["seed"] == 0 else 1, -groups * limit, c["task"], c["seed"])


def process(cmd, env, cwd, out):
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("wb") as f:
        p = subprocess.Popen(
            cmd, cwd=cwd, env=env, start_new_session=True, stdout=f, stderr=subprocess.STDOUT
        )
    return p


def stop(p):
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        p.wait(timeout=12)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(timeout=15)


def tail(path, n=3000):
    if not path.is_file():
        return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - n))
        return f.read().decode(errors="replace")


def used_ram():
    text = Path("/sys/fs/cgroup/memory/memory.stat").read_text()
    return sum(int(line.split()[1]) for line in text.splitlines() if line.startswith(("rss ", "shmem ")))


def status_steps(work):
    out = tail(work / "sim.log", 2048)
    hits = re.findall(r"step: \x1b\[\d+m(\d+) / (\d+)", out)
    return "/".join(hits[-1]) if hits else "initialization/reset"


def ensure_free(slots):
    ports = {str(port(i)) for i in slots}
    for p in psutil.process_iter():
        try:
            argv = p.cmdline()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if "--port" in argv and argv[argv.index("--port") + 1] in ports:
            raise RuntimeError(f"Port already assigned to pid {p.pid}. Refusing to duplicate the slot.")


def checkpoint_for(mode):
    if mode == "A":
        return None, "base"
    method = "D" if mode == "E" else mode
    folder = deployed_dir(method)
    data = json.loads((folder / "complete.json").read_text())
    path = folder / data["ema_file"]
    assert data["method"] == method and data["step"] == data["optimizer_steps"] == 30000
    assert sha(path) == data["sha256"] and data["global_batch"] == 256
    selected = json.loads((folder / "deployment.json").read_text())
    assert selected["method"] == method
    assert selected["completion_sha256"] == sha(folder / "complete.json")
    assert selected["rule_sha256"] == sha(config_file("selection_rule", method))
    assert selected["validation_sha256"] == sha(folder / "validation.jsonl")
    assert selected["training_steps"] == 30000 and selected["data_hash"] == data["data_hash"]
    path = folder / selected["ema_file"]
    assert sha(path) == selected["sha256"]
    return path, selected["sha256"]


def placement(args):
    """Physical GPU lists and a port offset -> policy slots and round-robin reasoner groups."""
    cards = list(map(int, args.gpus.split(",")))
    reasoners = [] if args.mode == "A" else list(map(int, args.pear.split(",")))
    assert len(reasoners) == len(set(reasoners)) and not set(cards).intersection(reasoners)
    assert all(0 <= i < 8 for i in cards + reasoners) and all(cards.count(v) <= 2 for v in cards)
    assert 0 <= args.slot_start <= 100 and args.startup_concurrency >= 1
    slots = list(range(args.slot_start, args.slot_start + len(cards)))
    groups = {g: slots[j :: len(reasoners)] for j, g in enumerate(reasoners) if j < len(slots)}
    if args.mode != "A":
        assert sorted(slot for group in groups.values() for slot in group) == slots
    return slots, dict(zip(slots, cards, strict=True)), groups


class Evaluation:
    def __init__(self, args):
        self.mode = args.mode
        self.args = args
        self.label = method_name(self.mode)
        self.base = PROJ / "results" / self.label
        self.base.mkdir(exist_ok=True, parents=True)
        self.mutex = (self.base / "suite.lock").open("a")
        fcntl.flock(self.mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.start = time.time()
        self.logdir = PROJ / "logs" / self.label / f"run-{int(self.start)}"
        self.logdir.mkdir(exist_ok=True, parents=True)
        self.slots, self.s1, self.groups = placement(args)
        self.active = {}
        self.services = {}
        self.failed = {}
        self.done = {}
        self.attempted = collections.Counter()
        self.checkpoint, self.digest = checkpoint_for(self.mode)
        self.stopping = False
        allcases = cases()
        assert len(allcases) == 162 and sum(c["episodes"] for c in allcases) == 6300
        assert allcases == BASE_INFO["cases"]
        plan_path = PROJ / "config/evaluation_plan.json"
        planned = json.loads(plan_path.read_text())
        assert [c["key"] for c in allcases] == planned["primary_keys"]
        assert planned["sha256_protocol"] == sha(PROJ / "config/exposure/protocol.json")
        self.tiers = {k: j for j, group in enumerate(planned["E_tiers"]) for k in group}
        assert set(self.tiers) == {c["key"] for c in allcases if c["seed"] == 0}
        if self.mode == "E" and not args.keys:
            allcases = [c for c in allcases if c["key"] in self.tiers]
        if args.keys:
            wanted = set(args.keys)
            allcases = [c for c in allcases if c["key"] in wanted]
            assert len(allcases) == len(wanted)
        self.queue = []

        def dispatch_rank(c):
            """Use the locked E tiers; avoid leaving both costly liquid simulation seeds until the end."""
            rank = priority(c)
            if self.mode == "E":
                return (self.tiers.get(c["key"], 3), *rank)
            if self.mode == "D" and c["task"] == "pour_by_language" and c["seed"] > 0:
                return (rank[0], -12000, *rank[2:])
            return rank

        for c in sorted(allcases, key=dispatch_rank):
            done = folder(self.mode, c) / "verified.json"
            if done.exists():
                d = json.loads(done.read_text())
                assert d["checkpoint"] == self.digest and d["sha256"] == sha(outputs(self.mode, c)[0])
                self.done[c["key"]] = d
            else:
                self.queue.append(c)
        code = {p.name: sha(p) for p in sorted(LOCAL.glob("*.py"))}
        atomic(
            self.logdir / "manifest.json",
            dict(
                mode=self.mode,
                tasks=allcases,
                gpus=self.s1,
                allocation="slot_id -> physical device",
                resume_physx=args.resume_physx,
                early_long_liquid=args.early_long_liquid,
                attempts_per_group=args.attempts,
                evaluation_plan=sha(plan_path),
                exposure_manifest=sha(PROJ / "config/exposure/protocol.json"),
                training_config=sha(PROJ / "config/dojo.json"),
                observation_history="single current anchor; no hidden environment state",
                reasoner_slots=self.groups,
                host=socket.gethostname(),
                hardware=BASE_INFO["hardware"],
                start=self.start,
                benchmark=BASE_INFO["source_revisions"],
                asset_revision=BASE_INFO["asset_revision"],
                layout=BASE_INFO["layout"],
                code=code,
                checkpoint=self.digest,
                checkpoint_path=str(self.checkpoint),
                base_sha_manifest=sha(RAM / "pi05/SHA256SUMS"),
                denoise_steps=10,
                horizon=50,
                execute=50,
                action="ARX X5 joint targets in [L6,g,R6,g] order",
                s2_frozen=True,
                reasoner="mit-han-lab/Qwen3.8-27B-PEAR",
                revision="65176e435e5fa80a059ebfafaf8215e6ad00a83e",
                max_reasoning_tokens=256000,
                temperature=1.0,
                top_p=0.95,
                interval=16,
                prompt="P0 xhigh target_gap_v2",
                observations="current RGBx3, 14d, instruction",
                timing="one host, monotonic, continuous simulator throughput",
                control_sim_s=0.04,
                batch=10,
                official_random_cap=5,
                layout_seeds=[0, 1, 2],
            ),
        )

    def note(self, event, **kw):
        print(time.strftime("%F %T", time.gmtime()), event, json.dumps(kw), flush=True)
        log(self.logdir / "dispatch.jsonl", event=event, wall=time.time(), **kw)

    def service(self, name, i):
        env = os.environ.copy()
        for key in list(env):
            if key.lower().endswith("_proxy"):
                del env[key]
        if name == "policy":
            cmd = policy(i, self.s1[i], self.mode, self.checkpoint)
            Inbox(inbox(i)).set_idle()
        else:
            env["CUDA_VISIBLE_DEVICES"] = BASE_INFO["hardware"][str(i)]["uuid"]
            env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
            cmd = [
                "bash",
                "-c",
                'source env_pear.sh; exec python -u serve_pear.py "$@"',
                "reasoner",
                "--mode",
                self.mode,
                "--slots",
                *map(str, self.groups[i]),
            ]
        stamp = int(time.time())
        path = self.logdir / f"{name}_{i}_{stamp}.log"
        p = process(cmd, env, LOCAL, path)
        self.services[(name, i)] = (p, path, stamp)
        self.note("service", name=name, i=i, pid=p.pid, log=path.name)

    def launch_services(self):
        ensure_free(self.slots)
        for i in self.slots:
            Inbox(inbox(i)).set_idle()
        for i in self.groups:
            self.service("reasoner", i)
        n = self.args.startup_concurrency
        for first in range(0, len(self.slots), n):
            for i in self.slots[first : first + n]:
                self.service("policy", i)
                time.sleep(1)
            self.wait_services()
        self.note("all_services_ready")

    def wait_services(self):
        """Throttle simultaneous checkpoint loads without reducing the evaluation batch."""
        pending = set(self.services)
        while pending:
            for key in list(pending):
                p, path, start = self.services[key]
                if p.poll() is not None:
                    raise RuntimeError(f"{key} failed at startup: {tail(path, 800)}")
                if "READY " + key[0] in tail(path):
                    pending.remove(key)
                elif time.time() - start > 600:
                    raise TimeoutError(f"{key} took too long: {tail(path, 500)}")
            if pending:
                time.sleep(2)

    def refresh(self):
        for key, (p, path, stamp) in list(self.services.items()):
            if p.poll() is not None:
                self.note("service_exit", key=key, returncode=p.returncode, reason=tail(path, 550))
                affected = self.groups[key[1]] if key[0] == "reasoner" else [key[1]]
                for slot in affected:
                    if key[0] == "reasoner":
                        Inbox(inbox(slot)).discard_hidden()
                    if slot in self.active:
                        work = self.active[slot]["work"]
                        log(
                            work / "service_failure.jsonl",
                            event="service_exit",
                            key=key,
                            slot=slot,
                            wall=time.monotonic(),
                            returncode=p.returncode,
                        )
                if time.time() - stamp < 70:
                    raise RuntimeError("service crashed repeatedly or during initialization")
                self.service(*key)

    def choose(self, i):
        if not self.queue:
            return None
        # Prefer the unshared GPUs for scene randomization and high shader/geometry loads.
        single = list(self.s1.values()).count(self.s1[i]) == 1
        current_seed = self.queue[0]["seed"]
        pool = [c for c in self.queue if c["seed"] == current_seed] if current_seed == 0 else self.queue
        if self.mode == "E":
            stage = min(self.tiers.get(c["key"], 3) for c in pool)
            pool = [c for c in pool if self.tiers.get(c["key"], 3) == stage]
            if self.args.early_long_liquid and stage == 2:
                # D timing showed this liquid simulation can outlast the rest of the tier.
                pool = [c for c in pool if c["task"] == "pour_by_language"] or pool
        reserve = {v["case"]["task"] for v in self.active.values()}

        def heavy(c):
            return c["task"].endswith("_random") or c["task"] in (
                "fold_clothes",
                "pour_liquid_into_cup",
                "pour_by_language",
                "play_stacking_toy",
            )

        matches = [c for c in pool if heavy(c) == single and c["task"] not in reserve]
        c = (matches or [c for c in pool if c["task"] not in reserve] or pool)[0]
        self.queue.remove(c)
        return c

    def start_case(self, i, c):
        key = c["key"]
        label = self.label
        folderlog = PROJ / "logs" / label / key
        earlier = sorted((folderlog.glob("trial*")), key=lambda p: int(p.name[5:]))
        trial = 1 if not earlier else int(earlier[-1].name[5:]) + 1
        out, resume = outputs(self.mode, c)
        previous = []
        if out.exists():
            recs, _ = load_native(self.mode, c, False, True)
            if len(recs) == c["episodes"]:
                previous = [w for w in earlier if (w / "keep.json").exists()]
                if not previous:
                    previous = [earlier[-1]]
                v = verify_case(self.mode, c, previous, self.digest)
                self.done[key] = v
                return
            if not resume.is_file():
                raise ValueError("partial result has no resume metadata")
            previous = [w for w in earlier if (w / "keep.json").exists()]
            if not previous:
                previous = earlier[-1:]
        offset = sum(
            sum(
                1 for row in (w / "control.jsonl").read_text().splitlines() if json.loads(row).get("finished")
            )
            for w in previous
            if (w / "control.jsonl").exists()
        )
        cmd, e, cwd, work = sim(i, self.s1[i], self.mode, c["task"], c["seed"], trial, offset)
        proc = process(cmd, e, cwd, work / "sim.log")
        self.active[i] = dict(case=c, previous=previous, trial=trial, work=work, proc=proc, began=time.time())
        self.attempted[key] += 1
        self.note("start", key=key, slot=i, gpu=self.s1[i], trial=trial, pid=proc.pid, offset=offset)

    def finish(self, i):
        item = self.active.pop(i)
        work = item["work"]
        c = item["case"]
        key = c["key"]
        proc = item["proc"]
        rc = proc.poll()
        assert rc is not None
        Inbox(inbox(i)).set_idle()
        try:
            required_ok = rc == 0
            if not required_ok:
                raise RuntimeError(f"process returned {rc}")
            evidence = [*item["previous"], work]
            v = verify_case(self.mode, c, evidence, self.digest)
            self.done[key] = v
            self.note(
                "pass",
                key=key,
                n=v["n"],
                strata=v["pear_strata"],
                elapsed=round(time.time() - item["began"], 1),
                gpu=self.s1[i],
            )
        except Exception as exc:
            why = f"{type(exc).__name__} {exc}"
            self.note(
                "verification_error", key=key, error=why, log=str(work), trace=traceback.format_exc()[-720:]
            )
            out, res = outputs(self.mode, c)
            atomic(work / "failure.json", dict(error=why, returncode=rc))
            # Only resume clean, officially committed partial batches. Never convert a crash to a failure.
            keep = False
            add_log = False
            if (
                out.is_file()
                and res.is_file()
                and (rc != 0 or self.args.resume_physx)
                and not (work / "service_failure.jsonl").exists()
            ):
                try:
                    recs, _ = load_native(self.mode, c, False, True)
                    text = (work / "sim.log").read_text(errors="replace")
                    if self.args.resume_physx and CRASH.search(text):
                        # Kit can exit with status 0 during a CUDA failure. Only a strict, partial pre-crash manifest can be resumed.
                        assert 0 < len(recs) < c["episodes"]
                        assert rc in (0, 99, -6, -11, -9, -15, 134, 139)
                        count = retain_checkpoint(work, out, res, item["previous"])
                        if count:
                            result = verify_log(work, self.mode, self.digest)
                            assert result["usage"]["episodes_attempted"] > 0
                        add_log = bool(count)
                        keep = bool(count or item["previous"])
                        self.note("checkpoint", key=key, batches=count, official_rows=len(recs))
                    elif rc != 0:
                        keep = bool(
                            recs
                            and len(recs) < c["episodes"]
                            and not any(phrase in text for phrase in FATAL_GPU)
                            and "Traceback" not in text
                            and "[Eval] unhandled exception" not in text
                            and "Could not find node type interface" not in text
                        )
                        add_log = (work / "action.jsonl").exists()
                except Exception as restart_error:
                    self.note("checkpoint_rejected", key=key, reason=repr(restart_error)[:250])
                    keep = False
            if keep:
                if add_log:
                    atomic(work / "keep.json", dict(keep=True))
            else:
                src = folder(self.mode, c)
                dst = self.base / "excluded" / f"{key}_{item['trial']:02d}_{int(time.time())}"
                dst.parent.mkdir(exist_ok=True, parents=True)
                src.rename(dst)
                for prior in item["previous"]:
                    (prior / "keep.json").unlink(missing_ok=True)
            if self.attempted[key] < self.args.attempts:
                self.queue.insert(0, c)
            else:
                self.failed[key] = why
        finally:
            copy_logs(work)

    def snapshot(self):
        active = {
            str(i): dict(
                gpu=self.s1[i],
                slot=i,
                key=v["case"]["key"],
                trial=v["trial"],
                pid=v["proc"].pid,
                step=status_steps(v["work"]),
                work=str(v["work"]),
                elapsed=round(time.time() - v["began"]),
            )
            for i, v in self.active.items()
        }
        n = sum(v["n"] for v in self.done.values())
        status = dict(
            label=self.label,
            updated=time.time(),
            started=self.start,
            completed_groups=len(self.done),
            verified_episodes=n,
            active=active,
            pending=len(self.queue),
            failed=self.failed,
            log=str(self.logdir),
            memory=used_ram(),
            stopping=self.stopping,
        )
        atomic(self.base / "status.json", status)
        self.note(
            "status",
            done=n,
            pending=len(self.queue),
            failed=len(self.failed),
            active={str(i): str(v["key"]) + " " + str(v["step"]) for i, v in active.items()},
        )

    def abort(self, *_):
        self.stopping = True

    def run(self):
        if not self.queue:
            return
        signal.signal(signal.SIGTERM, self.abort)
        signal.signal(signal.SIGINT, self.abort)
        try:
            self.launch_services()
            last = 0
            last_report = 0
            while self.queue or self.active:
                if (self.base / "PAUSE").exists():
                    self.stopping = True
                self.refresh()
                for i, entry in list(self.active.items()):
                    p = entry["proc"]
                    work = entry["work"]
                    if p.poll() is not None:
                        self.finish(i)
                        continue
                    recent = tail(work / "sim.log", 16384)
                    fatal = next((phrase for phrase in FATAL_GPU if phrase in recent), None)
                    if not fatal and any(work.glob("*.nv-gpudmp")):
                        kit = work / "kit.log"
                        if kit.is_file() and "A GPU crash occurred" in kit.read_text(errors="replace"):
                            fatal = "Vulkan GPU crash with dump"
                    if fatal:
                        self.note("gpu_failure", slot=i, work=str(work), reason=fatal)
                        stop(p)
                        continue
                    newest = max(
                        [entry["began"]] + [f.stat().st_mtime for f in work.glob("*") if f.is_file()]
                    )
                    if time.time() - newest > 1800:
                        self.note("stalled", slot=i, work=str(work))
                        stop(p)
                if self.stopping and not self.active:
                    break
                if not self.stopping and self.queue:
                    for i in self.slots:
                        if i in self.active or not self.queue:
                            continue
                        if used_ram() > 345_000_000_000 and self.active:
                            break
                        if "READY policy" not in self.services["policy", i][1].read_text(errors="replace"):
                            continue
                        c = self.choose(i)
                        self.start_case(i, c)
                        time.sleep(0.5)
                if time.time() - last >= 60:
                    self.snapshot()
                    last = time.time()
                if time.time() - last_report >= 300:
                    gather(self.mode)
                    last_report = time.time()
                time.sleep(2)
            self.snapshot()
            report = gather(self.mode)
            self.note(
                "closed",
                complete=report["complete"],
                failures=self.failed,
                counts={g: r["episode_weighted"] for g, r in report["strata"].items()},
            )
            if self.failed:
                raise RuntimeError(self.failed)
        finally:
            for i, x in list(self.active.items()):
                stop(x["proc"])
                Inbox(inbox(i)).set_idle()
                copy_logs(x["work"])
            for p, _, _ in self.services.values():
                stop(p)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("D", "A", "B", "C", "E"), default="D")
    p.add_argument("--gpus", default="0,1,2,3,3,2,7,7,0")
    p.add_argument("--pear", default="4,5,6")
    p.add_argument("--keys", nargs="+")
    p.add_argument("--slot-start", type=int, default=0)
    p.add_argument("--startup-concurrency", type=int, default=3)
    p.add_argument("--attempts", type=int, default=2)
    p.add_argument(
        "--resume-physx",
        action="store_true",
        help="Validate and resume only complete official batches preceding a PhysX 700 abort.",
    )
    p.add_argument(
        "--early-long-liquid",
        action="store_true",
        help="Dispatch pour_by_language first within E tier 3. No change to any within-episode schedule.",
    )
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    if args.plan:
        print("slots, policy devices, PEAR slots", placement(args))
        data = sorted(cases(), key=priority)
        if args.mode == "E" and not args.keys:
            data = [c for c in data if c["seed"] == 0]
        if args.keys:
            data = [c for c in data if c["key"] in args.keys]
            assert len(data) == len(set(args.keys))
        print(
            "groups",
            len(data),
            "episodes",
            sum(r["episodes"] for r in data),
            "upper batch steps",
            sum(-priority(r)[1] for r in data),
        )
    else:
        Evaluation(args).run()
