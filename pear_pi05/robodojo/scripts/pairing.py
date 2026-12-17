"""Build deterministic training/validation pairs using the public demos and measured publication traces."""

import argparse
import hashlib
import os
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from control_groups import available, config_file, control_event, training_method
from runtime import LOCAL, PROJ, RAM, atomic, sha

CFG = json.loads((PROJ / "config/dojo.json").read_text())
SELECT = json.loads((PROJ / "data/selection.json").read_text())
DEMO_ROOT = Path(os.environ.get("PEAR_DEMO_ROOT", PROJ))
OBS = DEMO_ROOT / "cache/observations"
S2 = DEMO_ROOT / "cache/pear"
TRACES = PROJ / "config/timing_traces.json"
LENGTHS = (16, 64, 256, 512, 1024, 2048, 4096)


def derive_traces(out=TRACES):
    groups = defaultdict(dict)
    for p in sorted((LOCAL / "logs/pi05_A_60k").glob("*/trial*/shadow.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if not (
                r["event"] == "snapshot"
                and r["published"]
                and r.get("age_steps") is not None
                and r["prefix_length"] in LENGTHS
                and not r["finished"]
                and not r["truncated"]
            ):
                continue
            key = (r["slot"], r["epoch"], r["round_id"])
            # Only integer age / latency pairs are used. No held-out test content, actions, scores, or hidden.
            s = dict(k=r["prefix_length"], age_steps=int(r["age_steps"]), wall_seconds=r["wall_age"])
            groups[key].setdefault(r["prefix_length"], s)
    traces = []
    for tag, row in sorted(groups.items()):
        seq = sorted(row.values(), key=lambda t: t["k"])
        if not seq or seq[0]["k"] != 16 or len(seq) < 2:
            continue
        assert all(
            a["wall_seconds"] <= b["wall_seconds"] and a["age_steps"] <= b["age_steps"]
            for a, b in zip(seq, seq[1:])
        )
        traces.append(seq)
    assert len(traces) >= 3
    result = dict(
        mode="concurrent_simulator_throughput",
        nominal_hz=25,
        shared_workers=3,
        source="shadow PEAR on unconditioned X5 public runs, only step/time metadata retained",
        traces=traces,
    )
    atomic(out, result)
    print("traces", len(traces), "lengths", Counter(t["k"] for tr in traces for t in tr))


def group_episodes(tasks=35, per_task=4):
    bytask = defaultdict(list)
    for row in SELECT["episodes"]:
        bytask[row["task_index"]].append(row)
    return [ep for group in list(bytask.values())[:tasks] for ep in group[:per_task]]


def demo_name(ep, t):
    return f"ep{ep['episode']:04d}_f{t:04d}"


def anchors(ep):
    T = ep["length"] - 50
    return [0] + [t for t in [50 * (T // 100)] if t >= 100 and T - t >= 75]


def targets(ep):
    last = ep["length"] - 50
    return sorted(
        set([0, last] + list(range(50, last, 50)) + [i for i in (5, 10, 15, 20, 25, 30, 40, 75) if i < last])
    )


@lru_cache
def accepted_x5():
    code = sha(LOCAL / "pear_x5.py")
    mapping = json.loads((PROJ / "config/x5_equivalence.json").read_text())
    known = {mapping["original"], mapping["candidate"]}
    # A changed prompt implementation must create new keys, even if it has the same P0 label.
    if code in known and len(mapping["instructions_and_rgb"]) == 128:
        return known
    return {code}


def validate_inputs(idx, name):
    # Reconstruct the key from the exact visible input and metadata. Never hash future actions into it.
    meta = {
        k: v
        for k, v in idx.items()
        if k
        not in (
            "consumed_tokens",
            "reasoning_positions",
            "snapshots",
            "cache_key",
            "prompt_tokens",
            "peak_bytes",
        )
    }
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    with np.load(OBS / (name + ".npz"), allow_pickle=False) as data:
        for key in ("images", "state", "instruction"):
            digest.update(data[key].tobytes())
    assert digest.hexdigest() == idx["cache_key"], name
    assert all(sha(PROJ / "config/pear" / k) == v for k, v in idx["prompt_sha256"].items())
    assert idx["processor"] == sha(RAM / "pear/processor_config.json")


def verified_observations(ep):
    record = json.loads((DEMO_ROOT / "data/verified" / f"ep{ep['episode']:04d}.json").read_text())
    assert record["revision"] == SELECT["revision"] and record["episode"] == ep["episode"]
    assert record["task"] == ep["task_index"] and record["split"] == ep["split"]
    expected = {demo_name(ep, t) for t in targets(ep)}
    assert set(record["checksums"]) == expected
    for name, h in record["checksums"].items():
        assert sha(OBS / (name + ".npz")) == h, name
    return record["checksums"]


def prefix_candidates(idx, path, ep, t):
    assert idx["revision"] == CFG["pear_revision"] and idx["dataset"] == SELECT["revision"]
    assert idx["step"] == t and idx["episode"] == ep["episode"] and idx["split"] == ep["split"]
    assert idx["prompt"] == "P0_pear_X5_xhigh_target_gap_v2" and idx["layer"] == -1
    assert idx["max_tokens"] == 256000 and idx["dim"] == 5120 and idx["hidden_window"] == 32
    assert idx["x5"] in accepted_x5()
    assert idx["temperature"] == CFG["generation_temperature"] and idx["top_p"] == CFG["generation_top_p"]
    assert idx["model"] == CFG["pear_repo"] and idx["stream"] == CFG["reasoning_effort"]
    assert idx["prec"] == "bfloat16_bits" and idx["render"] == "RGB_3x480x640_HF_processor"
    assert idx["additional_online_interval"] == CFG["publish_interval"]
    validate_inputs(idx, path.name)
    assert idx["lengths"] == list(LENGTHS)
    choices = {}
    for item in idx["snapshots"]:
        if not item["kind"].startswith("prefix_"):
            continue
        k = item["length"]
        assert k in LENGTHS and k not in choices and not item["truncated"] and not item["finished"]
        name = item["file"]
        assert name == f"prefix_{k}.npz"
        assert item["window_valid"] == min(32, k)
        choices[k] = dict(
            k=k,
            path=str((path / name).relative_to(S2)),
            elapsed=item["available_after"],
            key=idx["cache_key"],
            sha256=sha(path / name),
        )
    return choices


def check_shards(episodes):
    keys = sorted({f for ep in episodes for f in [ep["data"], *ep["videos"]]})
    for f in keys:
        path = DEMO_ROOT / "data" / f
        idx = json.loads(path.with_suffix(path.suffix + ".json").read_text())
        assert (
            idx["sha256"] == idx["expected"]
            and len(idx["sha256"]) == 64
            and idx["size"] == path.stat().st_size
        )
        assert idx["revision"] == SELECT["revision"]
    return keys


def choose(choices, trace, gap):
    # Strictly earlier than t. The selected prefix must exist and have been extracted by this wall age.
    avail = [
        e
        for e in trace
        if e["k"] in choices and e["age_steps"] < gap and choices[e["k"]]["elapsed"] <= e["wall_seconds"]
    ]
    if not avail:
        return None
    return choices[avail[-1]["k"]]


def build(episodes, formal=True):
    method = training_method()
    traces = json.loads(TRACES.read_text())["traces"]
    samples = []
    snapshots: list[dict | None] = [None]
    ids = {}
    hist = Counter()
    splitsets = defaultdict(set)
    if formal:
        check_shards(episodes)
    observation_hashes = {}
    for ep in episodes:
        if formal:
            observation_hashes.update(verified_observations(ep))
        matches = {}
        for t in anchors(ep):
            path = S2 / demo_name(ep, t)
            idx = json.loads((path / "index.json").read_text())
            opts = prefix_candidates(idx, path, ep, t)
            if method == "D":
                assert (1024 if formal else 256) in opts or idx["snapshots"][-1]["finished"]
                matches[t] = opts
            else:
                matches[t] = control_event(idx, path, S2, method)
        for t in targets(ep):
            name = demo_name(ep, t)
            assert (OBS / f"{name}.npz").is_file() and t + 50 <= ep["length"]
            splitsets[ep["split"]].add(ep["episode"])
            selected = []
            ages = []
            for trace in traces:
                # Retain the preceding round until the newer anchor has actually emitted its first usable prefix.
                c = None
                anchor = 0
                for a, opts in sorted(matches.items(), reverse=True):
                    if a >= t:
                        continue
                    if method == "D":
                        c = choose(opts, trace, t - a)
                    elif available(opts, trace, t - a):
                        c = opts
                    if c is not None:
                        anchor = a
                        break
                if c is None:
                    selected.append(0)
                    ages.append(0)
                    hist[0] += 1
                    continue
                if c["path"] not in ids:
                    ids[c["path"]] = len(snapshots)
                    snapshots.append(dict(**c, anchor=anchor, episode=ep["episode"]))
                selected.append(ids[c["path"]])
                ages.append(t - anchor)
                hist[c["k"]] += 1
            samples.append(
                dict(
                    name=name,
                    episode=ep["episode"],
                    task_index=ep["task_index"],
                    split=ep["split"],
                    t=t,
                    choices=selected,
                    age_steps=ages,
                )
            )
    assert splitsets["train"].isdisjoint(splitsets["val"]) and splitsets["val"] and splitsets["train"]
    print("pairing", len(samples), {k: len(v) for k, v in splitsets.items()}, dict(hist), flush=True)
    return dict(
        **({"method": method} if method != "D" else {}),
        version=2,
        verified_shards=formal,
        observation_sha256=observation_hashes,
        dataset=SELECT["revision"],
        traces=traces,
        nominal_hz=25,
        history="current_anchor_only",
        measurement="throughput",
        samples=samples,
        snapshots=snapshots,
    )


def audit(plan):
    held = {r["episode"] for r in plan["samples"] if r["split"] == "val"}
    assert all(r["episode"] not in held for r in plan["samples"] if r["split"] == "train")
    for row in plan["samples"]:
        for trace, i, ds in zip(plan["traces"], row["choices"], row["age_steps"], strict=True):
            if i == 0:
                assert ds == 0
                continue
            snap = plan["snapshots"][i]
            assert snap["episode"] == row["episode"] and row["t"] - snap["anchor"] == ds > 0
            if plan.get("method") in ("B", "C"):
                assert snap["kind"] == {"B": "prefill", "C": "natural"}[plan["method"]]
                assert available(snap, trace, ds)
                continue
            measured = next(z for z in trace if z["k"] == snap["k"])
            assert measured["age_steps"] < ds and measured["wall_seconds"] >= snap["elapsed"]
    if plan.get("method") in ("B", "C"):
        for split in ("train", "val"):
            if not any(any(r["choices"]) for r in plan["samples"] if r["split"] == split):
                raise ValueError(f"No causal {plan['method']} snapshots in {split}. Keep this group pending.")
    assert any(any(r["choices"]) for r in plan["samples"] if r["split"] == "train")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--traces", action="store_true")
    p.add_argument("--num-tasks", type=int, default=35)
    p.add_argument("--per-task", type=int, default=12)
    p.add_argument("--inspect-only", action="store_true")
    p.add_argument("--out", type=Path, default=config_file("pairs", training_method()))
    args = p.parse_args()
    if args.traces:
        derive_traces()
    else:
        plan = build(group_episodes(args.num_tasks, args.per_task), not args.inspect_only)
        audit(plan)
        if not args.inspect_only:
            atomic(args.out, plan)
