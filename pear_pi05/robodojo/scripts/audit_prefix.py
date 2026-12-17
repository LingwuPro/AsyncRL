"""RoboDojo native result + provenance + action proof. Missing groups never count as failures."""

import argparse
import collections
import json
import math
import re
import time

import numpy as np

from audit import check_videos, csvfile, metrics, required, rows
from committed_batches import check_prefix, verified_log_text
from entry_prefix import method_name
from exposure import GROUPS, annotate, keyed, separate
from runtime import PROJ, atomic, cases, sha

FATAL_GPU = (
    "PhysX Internal CUDA error. Simulation cannot continue! Error code 700!",
    "CUDA error 700: cudaErrorIllegalAddress",
    "Cuda context manager error, simulation will be stopped",
    "Synchronizing GPU Narrowphase failed! 700",
    "Fetching GPU Narrowphase failed! 700",
    "CUDA error: an illegal memory access was encountered",
    "CUDA_ERROR_ILLEGAL_ADDRESS",
)
CONFIG = json.loads((PROJ / "config/dojo.json").read_text())
BASE_INFO = json.loads((PROJ / "config/benchmark.json").read_text())


def folder(mode, c):
    return PROJ / "results" / method_name(mode) / c["key"]


def outputs(mode, c):
    label = method_name(mode)
    stem = f"dojo_{label}_{c['key']}"
    path = (
        folder(mode, c)
        / "runtime/eval_result/RoboDojo"
        / c["task"]
        / "AsyncRL/arx_x5"
        / f"{c['seed']}_ckpt_name={label},action_type=joint"
    )
    return path / stem / "_result.json", path / f"_resume_{stem}.json"


def load_native(mode, c, final=False, videos=True) -> tuple[list, dict]:
    p, resume = outputs(mode, c)
    d = json.loads(p.read_text())
    records = rows(c, d, BASE_INFO["layout"][c["key"]]["available"], final=final)
    if final and resume.exists():
        o = json.loads(resume.read_text())
        required(
            o["task_name"] == c["task"] and o["eval_seed"] == c["seed"] and o["run_id"] == p.parent.name,
            "unmatched resume",
        )
        required(o["details"] == d["details"], "resume disagrees with native results")
    size = check_videos(p, records, complete=final) if videos else None
    return records, dict(
        n=len(records), video_bytes=size, sha256=sha(p), layout_ids=[r["layout_id"] for r in records]
    )


def lines(p):
    if not p.exists():
        return []
    with p.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def performance(work, mode, checkpoint, save=True):
    controls = lines(work / "control.jsonl")
    policy = lines(work / "action.jsonl")
    action = {(r["epoch"], r["step"]): r for r in policy if r["event"] == "sample"}
    complete = {r["epoch"] for r in controls if r["event"] == "end" and r["finished"]}
    all_resets = [r for r in policy if r["event"] == "policy_reset"]
    launch = json.loads((work / "launch.json").read_text())
    seed = int(launch["cmd"][launch["cmd"].index("--seed") + 1])
    offset = launch.get("batch_offset", 0)
    required(
        all((r["seed"], r["batch"]) == (seed, offset + j) for j, r in enumerate(all_resets)),
        "seed or resumed policy batch sequence mismatch",
    )
    resets = [r for r in all_resets if r["epoch"] in complete]
    required(len(complete) == len(resets) > 0, "no matched policy/episode records")
    required(
        all(r["mode"] == mode and r["checkpoint"] == checkpoint for r in resets),
        "checkpoint, mode or seed mismatch",
    )
    clocks = collections.defaultdict(list)
    for r in controls:
        if r["event"] == "committed" and r["epoch"] in complete:
            clocks[r["epoch"]].append(r)
    required(set(clocks) == complete, "missing committed actions")
    last_evidence = {}
    first_seen = {}
    proof = set()
    prefill = []
    counters = collections.Counter()
    reasoner_file = work / "reasoner.jsonl"
    if mode != "A":
        required(reasoner_file.exists(), "missing reasoner events")
        seeds = {r["epoch"]: r["seed"] for r in resets}
        anchors = {}
        with reasoner_file.open() as f:
            for line in f:
                r = json.loads(line)
                if r["epoch"] not in complete:
                    continue
                required(r["method"] == mode, "mismatched publication policy")
                required(
                    r["model_id"] == CONFIG["pear_repo"]
                    and r["revision"] == CONFIG["pear_revision"]
                    and r["prompt"] == CONFIG["prompt_version"]
                    and r["layer"] == -1,
                    "model or prompt drift",
                )
                meta = (r["observation_step"], r["observation_wall"], r["sampling_seed"])
                if r["event"] == "begin":
                    expected = (
                        CONFIG["generation_seed"]
                        + seeds[r["epoch"]] * 1000003
                        + r["round_id"] * 1009
                        + min(r["ids"])
                    )
                    required(
                        expected == r["sampling_seed"] and r["observation_wall"] <= r["wall"],
                        "wrong generation seed or anchor time",
                    )
                    for lane in r["ids"]:
                        slot = (r["epoch"], lane, r["round_id"])
                        required(slot not in anchors, "duplicate round")
                        anchors[slot] = meta
                if r["event"] == "prefill":
                    prefill.append(r["prefill"])
                if r["event"] != "snapshot":
                    continue
                k = (r["epoch"], r["env_idx"], r["round_id"])
                required(anchors.get(k) == meta, "snapshot anchor mismatch")
                required(not (r["finished"] and r["truncated"]), "natural stop marked as truncated")
                required(
                    r["finished"] or r["truncated"] or r["prefix_length"] % CONFIG["publish_interval"] == 0,
                    "irregular publication position",
                )
                if mode == "B":
                    required(r["kind"] == "prefill", "B requires prefill")
                if mode in ("C", "E"):
                    required(not r["published"] or r["finished"], f"{mode} published an unfinished prefix")
                if r["finished"]:
                    counters["natural"] += 1
                if r["truncated"]:
                    counters["truncated"] += 1
                if not r["published"]:
                    continue
                if not r["finished"] and not r["truncated"]:
                    last_evidence[k] = r["wall"]
                first_seen.setdefault(k, r["wall_age"])
                required(len(r["payload_sha256"]) == 64, "missing payload evidence")
                proof.add(
                    k
                    + (
                        r["snapshot_id"],
                        r["prefix_length"],
                        r["observation_step"],
                        r["payload_sha256"],
                        r["finished"],
                        r["truncated"],
                    )
                )
                counters["publications"] += 1
    samples = []
    episode_counts = collections.Counter()
    used_lanes = set()
    times = []
    latencies = []
    ages = []
    klist = []
    sim_age = []
    for epoch, commits in clocks.items():
        prev = {}
        expected = 0
        for r in commits:
            step = r["step"]
            required(step == expected, "overwritten/missing action chunk")
            a = action[(epoch, step)]
            n = max(r["executed"].values())
            expected += n
            required(1 <= n <= 50 and (n == 50 or r is commits[-1]), "short interior chunk")
            required(
                r["observation_wall"]
                == a["observation_wall"]
                <= a["start"]
                <= a["wall"]
                <= r["server_return"]
                <= r["first_action_end"]
                <= r["wall"],
                "noncausal action time",
            )
            required({str(row["env_idx"]) for row in a["used"]} == set(r["executed"]), "lane mismatch")
            duration = r["wall"] - r["observation_wall"]
            times.append(duration)
            latencies.append(r["first_action_end"] - r["observation_wall"])
            counters["committed_chunks"] += 1
            counters["batch_steps"] += n
            at = r.get("action_times", [])
            if at:
                required(
                    len(at) == n and all(x <= y for x, y in zip(at, at[1:])), "action time sequence mismatch"
                )
            for cond in a["used"]:
                i = cond["env_idx"]
                ex = r["executed"][str(i)]
                required(1 <= ex <= n, "empty action queue")
                episode_counts[(epoch, i)] += ex
                counters["actions"] += ex
                counters["lane_replans"] += 1
                if cond["empty"]:
                    counters["empty_replans"] += 1
                    reason = cond.get("reason", "baseline" if mode == "A" else "unknown")
                    counters["empty_" + reason] += 1
                    required(reason != "invalid_payload", "corrupt snapshot rejected by policy")
                    continue
                required(mode != "A" and cond["epoch"] == epoch and cond["method"] == mode, "foreign hidden")
                rid = cond["round_id"]
                sid = cond["snapshot_id"]
                k = cond["prefix_length"]
                s = cond["observation_step"]
                required((rid, sid) >= prev.get(i, (-1, -1)), "out-of-order hidden")
                prev[i] = (rid, sid)
                required(
                    s <= step and math.isclose(cond["age"], (step - s) / 25, abs_tol=1e-4),
                    "future or wrong-age hidden",
                )
                required(
                    cond["observation_wall"] <= cond["publish"] <= cond["taken"] <= a["wall"],
                    "late publication",
                )
                required(mode not in ("C", "E") or cond["finished"], f"{mode} used unfinished reasoning")
                required(mode != "B" or cond["kind"] == "prefill", "B used generated reasoning")
                tag = (epoch, i, rid)
                required(
                    tag + (sid, k, s, cond["payload_sha256"], cond["finished"], cond["truncated"]) in proof,
                    "snapshot absent from publisher log",
                )
                used_lanes.add((epoch, i))
                counters["conditioned_replans"] += 1
                ages.append(cond["taken"] - cond["observation_wall"])
                sim_age.append(cond["age"])
                klist.append(k)
                unfinished = not cond["finished"] and not cond["truncated"] and mode == "D"
                confirmed = 0
                if unfinished:
                    counters["prefix_replans"] += 1
                    counters["prefix_conditioned_actions"] += ex
                    # Conservative evidence: a later unfinished token was still being published after this action.
                    until = last_evidence.get(tag, -1.0)
                    if at:
                        confirmed = sum(end < until for end in at[:ex])
                    elif r["wall"] < until:
                        confirmed = ex
                    counters["confirmed_before_finish_actions"] += confirmed
                samples.append(
                    dict(
                        epoch=epoch,
                        env_idx=i,
                        step=step,
                        round_id=rid,
                        snapshot_id=sid,
                        k=k,
                        active_actions=ex,
                        confirmed_before_finish=confirmed,
                        observation_step=s,
                        age_sim=cond["age"],
                        age_wall=ages[-1],
                        finished=cond["finished"],
                        truncated=cond["truncated"],
                    )
                )
    counters["episodes_attempted"] = len(episode_counts)
    counters["episodes_conditioned"] = len(used_lanes)
    if mode == "A":
        required(not used_lanes, "A is not a clean baseline")
    if mode == "D":
        required(counters["publications"] > 0, "no successful prefix service for this case")

    def pct(x):
        if not x:
            return None
        return dict(
            n=len(x), p50=float(np.median(x)), p95=float(np.quantile(x, 0.95)), mean=float(np.mean(x))
        )

    out = dict(
        **counters,
        latency_s=pct(latencies),
        age_wall_s=pct(ages),
        age_sim_s=pct(sim_age),
        prefix_tokens=pct(klist),
        first_snapshot_s=pct(list(first_seen.values())),
        prefill_s=pct(prefill),
        active_batch_hz=counters["batch_steps"] / sum(times),
        active_wall=sum(times),
    )
    if save:
        atomic(work / "usage.json", out)
        if samples:
            csvfile(work / "snapshot_usage.csv", samples)
    return out


def count_property_warnings(text):
    """Recognize only the known headless Kit inspector traceback and record its frequency."""
    count = text.count("Traceback (most recent call last)")
    if not count:
        return 0
    ends = re.findall(r"(?m)\b\w+Error: [^\n]+", text)
    frames = re.findall(r'(?m)File "([^"]+\.py)"', text)
    window = [f for f in frames if f.endswith("/omni/kit/window/property/window.py")]
    widgets = [f for f in frames if f.endswith("/omni/kit/property/usd/widgets.py")]
    expected = "AttributeError: 'NoneType' object has no attribute 'scroll_y_max'"
    required(
        len(ends) == count and all(msg.strip() == expected for msg in ends),
        "unclassified simulator traceback",
    )
    required(
        len(window) == count and len(widgets) >= count and len(frames) == len(window) + len(widgets),
        "traceback outside the Kit property inspector",
    )
    required("self.notify_property_window(save_scroll_pos=True)" in text, "unrecognized Kit inspector stack")
    return count


def diagnostics(text):
    """Record plugin errors separately from fatal failures and native success flags."""
    events = re.findall(r"\[Error\] \[([^\]]+)\] ([^\r\n]*)", text)
    physics = [msg for name, msg in events if "physx" in name.lower() or "physicsschema" in name.lower()]
    return dict(
        plugins=dict(collections.Counter(name for name, _ in events)),
        physics=len(physics),
        xform=sum("missing xformstack reset" in msg for msg in physics),
        particle=sum("Non-GPU-compatible convex mesh" in msg for msg in physics),
    )


def verify_log(work, mode, checkpoint):
    required(not (work / "service_failure.jsonl").exists(), "policy or reasoner interrupted")
    p = work / "sim.log"
    text, proof = verified_log_text(work, p.read_text(errors="replace"))
    launch = json.loads((work / "launch.json").read_text())
    gpu = launch["gpu"]
    active = re.search(
        r"\|\s*(\d+)\s*\|\s*NVIDIA [^|\n]+\|\s*Yes:\s*0\s*\|[^\n]*\n[^\n]*\|\s*([0-9a-f]{8})\.\.", text, re.I
    )
    required(
        active
        and int(active.group(1)) == gpu
        and BASE_INFO["hardware"][str(gpu)]["uuid"].lower().startswith("gpu-" + active.group(2).lower()),
        "render GPU mismatch",
    )
    for msg in (
        *FATAL_GPU,
        "GPU Foundation is not initialized",
        "[Eval] unhandled exception",
        "No space left on device",
        "Failed to finalize video",
        "CUDA out of memory",
        "device-side assert",
        "[FATAL]",
        "Could not find node type interface for 'isaacsim.asset.gen.conveyor.IsaacConveyor'",
        "ServerRestartedError",
    ):
        required(msg not in text, "simulator log failure " + msg)
    return dict(
        gpu=gpu,
        log_sha256=sha(p),
        simulator_diagnostics=diagnostics(text),
        property_window_warnings=count_property_warnings(text),
        usage=performance(work, mode, checkpoint),
        **({"resumed_batches": proof} if proof else {}),
    )


def verify_case(mode, c, workdirs, checkpoint):
    records, details = load_native(mode, c, True)
    required(len(workdirs) > 0, "missing trial logs")
    evidence = [verify_log(w, mode, checkpoint) for w in workdirs]
    retained = batches = 0
    for w in workdirs:
        launch = json.loads((w / "launch.json").read_text())
        required(int(launch["cmd"][launch["cmd"].index("--seed") + 1]) == c["seed"], "different native seed")
        required(launch.get("batch_offset", 0) == batches, "incorrect batch offset")
        batches += sum(r["event"] == "end" and r["finished"] for r in lines(w / "control.jsonl"))
        if not (w / "restart_proof.json").is_file():
            continue
        proof = json.loads((w / "restart_proof.json").read_text())
        assert w != workdirs[-1] and proof["offset"] == retained
        check_prefix(proof, json.loads(outputs(mode, c)[0].read_text())["details"])
        for name, digest in proof.get("initial_videos", {}).items():
            video = outputs(mode, c)[0].parent / name
            required(
                video.name == name and name.endswith(".mp4") and sha(video) == digest,
                "resumed video mismatch",
            )
        retained = proof["count"]
    layouts = details["layout_ids"]
    if set(layouts) != set(range(len(records))):
        required(
            any(
                re.search(
                    r"Unstable envs: \[|Unstable nums: [1-9]|abandon seeds=|broken envs=",
                    (w / "sim.log").read_text(),
                    re.I,
                )
                for w in workdirs
            ),
            "unexpected missing layouts",
        )
    required(
        sum(x["usage"]["episodes_attempted"] for x in evidence) >= len(records), "missing control records"
    )
    receipt: dict = dict(
        **c, **details, trials=evidence, method=method_name(mode), checkpoint=checkpoint, verified=time.time()
    )
    receipt["pear_strata"] = {
        k: metrics(v) for k, v in keyed([annotate(r) for r in records], "pear_group").items()
    }
    atomic(folder(mode, c) / "verified.json", receipt)
    return receipt


def gather(mode, save=True):
    label = method_name(mode)
    base = PROJ / "results" / label
    successful = []
    validated = []
    partial = []
    errors = {}
    for c in cases():
        key = c["key"]
        root = folder(mode, c)
        if not root.is_dir():
            continue
        p, _ = outputs(mode, c)
        if not p.exists():
            continue
        try:
            records, part = load_native(mode, c, False, False)
            if (root / "verified.json").exists():
                v = json.loads((root / "verified.json").read_text())
                required(
                    v["sha256"] == part["sha256"] and v["n"] == len(records) == c["episodes"],
                    "result changed",
                )
                required(v["method"] == label and v["key"] == key, "wrong receipt")
                successful.extend(records)
                validated.append(v)
            else:
                partial.append(dict(**c, n=part["n"], layout_ids=part["layout_ids"]))
        except (ValueError, KeyError, AssertionError, OSError) as exc:
            errors[key] = str(exc)
    classified, summary = separate(successful, validated)
    summary.update(method=label, partial=partial, errors=errors, updated=time.time())
    if save:
        atomic(base / "summary.json", summary)
        atomic(base / "validated.json", validated)
        csvfile(base / "episodes.csv", classified)
        for name in GROUPS:
            rows_for_group = [r for r in classified if r["pear_group"] == name]
            csvfile(base / (name + ".csv"), rows_for_group)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="D")
    p.add_argument("--verify", nargs="*", default=[])
    p.add_argument("--checkpoint", default="base")
    args = p.parse_args()
    for k in args.verify:
        c = next(c for c in cases() if c["key"] == k)
        work = PROJ / "logs" / method_name(args.mode) / k / "trial1"
        info = verify_case(args.mode, c, [work], args.checkpoint)
        print("OK", k, info["n"], info["pear_strata"])
    summary = gather(args.mode)
    print(
        summary["validated_groups"],
        {g: r["episode_weighted"] for g, r in summary["strata"].items()},
        "partial",
        sum(r["n"] for r in summary["partial"]),
        "errors",
        summary["errors"],
    )
