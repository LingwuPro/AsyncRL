"""Reconcile accepted public layouts with per-lane controller, reasoner and camera evidence."""

import argparse
import base64
import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import av
import numpy as np

from audit import csvfile
from audit_prefix import diagnostics, folder, lines, load_native, outputs
from entry_prefix import method_name
from exposure import GROUPS, annotate
from recheck import trials
from runtime import NATIVE_CAMS, PROJ, atomic, cases, sha


def streams(directory, record):
    """Look up the three official videos by result order, independent of layout order."""
    tag = "success" if record["success"] else "fail"
    return [directory / f"episode_{record['index']:07d}_cam_{cam}_{tag}.mp4" for cam in NATIVE_CAMS]


def inspect_camera(path):
    """Read the native index and decode the pre-action frame. Preserve small, rounded RGB block averages."""
    with av.open(str(path)) as movie:
        s = movie.streams.video[0]
        codec = s.codec_context
        assert (codec.width, codec.height, s.average_rate, codec.name) == (640, 480, 25, "h264"), path
        assert s.frames > 0 and s.duration is not None and s.time_base is not None
        assert abs(float(s.duration * s.time_base) - s.frames / 25) < 0.001
        codec.thread_count = 1
        first = next(movie.decode(video=0))
        assert first.pts == 0
        rgb = first.to_ndarray(format="rgb24")
        assert rgb.shape == (480, 640, 3)
        sums = rgb.reshape(15, 32, 20, 32, 3).sum(axis=(1, 3), dtype=np.uint32)
        cells = ((sums + 512) // 1024).astype(np.uint8)
        return s.frames, hashlib.sha256(rgb.tobytes()).digest(), cells.tobytes()


def read_events(work):
    """Index only committed batches and their actions. Keep reset/partial attempts separate."""
    controls = lines(work / "control.jsonl")
    policy = lines(work / "action.jsonl")
    complete = {r["epoch"] for r in controls if r["event"] == "end" and r["finished"]}
    starts = {r["epoch"]: r for r in controls if r["event"] == "start"}
    resets = {r["epoch"]: r for r in policy if r["event"] == "policy_reset"}
    queries = {(r["epoch"], r["step"]): r for r in policy if r["event"] == "sample"}
    s2 = defaultdict(list)
    for r in lines(work / "reasoner.jsonl"):
        if r["epoch"] not in complete:
            continue
        if r["event"] == "snapshot":
            s2[r["epoch"], r["env_idx"]].append(r)
        elif r["event"] in ("prefill", "begin"):
            for i in r["ids"]:
                s2[r["epoch"], i].append(r)
    lanes = defaultdict(list)
    for a in controls:
        epoch = a["epoch"]
        if a["event"] != "committed" or epoch not in complete:
            continue
        query = queries[epoch, a["step"]]
        for cond in query["used"]:
            i = cond["env_idx"]
            lanes[epoch, i].append((a, query, cond))
    for (epoch, i), chunks in lanes.items():
        start = starts[epoch]
        layout = start.get("layout_ids", {}).get(str(i))
        yield i, layout, chunks, resets[epoch], s2[epoch, i]


def lane_metrics(i, chunks, reset, events):
    """Reconstruct each active lane's clock and the prefixes used for its executed action chunks."""
    assert chunks[0][0]["step"] == 0
    start = chunks[0][0]["observation_wall"]
    batch_end = chunks[-1][0]
    steps = 0
    counts = defaultdict(int)
    empty_reasons = defaultdict(int)
    traces = defaultdict(list)
    last = {}
    begins = []
    first_computed = {}
    first_condition = None
    for event in events:
        if event["event"] == "begin":
            begins.append(event)
            traces["queue_s"].append(event["queue_seconds"])
        elif event["event"] == "prefill":
            traces["prefill_s"].append(event["prefill"])
        elif event["event"] == "snapshot":
            first_computed.setdefault(event["round_id"], event)
            if event["finished"]:
                traces["natural_s"].append(event["wall_age"])
            if event["published"]:
                if not event["finished"] and not event["truncated"]:
                    last[event["round_id"]] = event["wall"]
                if event["round_id"] not in (x[0] for x in traces["first_pub"]):
                    traces["first_pub"].append((event["round_id"], event["wall_age"]))
            if event["truncated"]:
                counts["truncations"] += 1
    traces["publish_s"] = [x[1] for x in traces.pop("first_pub", [])]
    traces["first_computed_s"] = [e["wall_age"] for e in first_computed.values()]
    for action, query, cond in chunks:
        n = action["executed"][str(i)]
        assert action["step"] == steps
        steps += n
        traces["action_latency_s"].append(action["first_action_end"] - action["observation_wall"])
        traces["service_latency_s"].append(action["server_return"] - action["observation_wall"])
        if cond["empty"]:
            counts["empty_chunks"] += 1
            empty_reasons[cond.get("reason", "baseline" if reset["mode"] == "A" else "unspecified")] += 1
            continue
        if first_condition is None:
            first_condition = action["step"]
            traces["first_condition_s"].append(action["first_action_end"] - start)
        traces["age_sim_s"].append(cond["age"])
        traces["age_wall_s"].append(cond["taken"] - cond["observation_wall"])
        traces["tokens"].append(cond["prefix_length"])
        counts["conditioned_actions"] += n
        if reset["mode"] == "D" and not cond["finished"] and not cond["truncated"]:
            counts["prefix_chunks"] += 1
            counts["prefix_actions"] += n
            until = last.get(cond["round_id"], -1)
            counts["confirmed_actions"] += sum(t < until for t in action["action_times"][:n])
    at = batch_end.get("action_times")
    length = batch_end["executed"][str(i)]
    end = at[length - 1] if at else None
    assert counts["confirmed_actions"] <= counts["prefix_actions"] <= counts["conditioned_actions"] <= steps
    initial = chunks[0][1]
    first_slot = [cond["env_idx"] for cond in initial["used"]].index(i)
    first = initial["first"] if first_slot == 0 else None
    assert first is None or (len(first) == 14 and np.isfinite(first).all())
    return dict(
        first_target=first,
        first_slot=first_slot,
        batch=reset["batch"],
        lane=i,
        epoch=reset["epoch"],
        method=reset["mode"],
        steps=steps,
        sim_time_s=steps / 25,
        wall_time_s=end - start if end else None,
        chunks=len(chunks),
        empty_chunks=counts["empty_chunks"],
        empty_reasons=dict(empty_reasons),
        prefix_chunks=counts["prefix_chunks"],
        prefix_actions=counts["prefix_actions"],
        conditioned_actions=counts["conditioned_actions"],
        confirmed_actions=counts["confirmed_actions"],
        truncations=counts["truncations"],
        rounds=len(begins),
        natural_count=len(traces["natural_s"]),
        first_anchor_step=begins[0]["observation_step"] if begins else None,
        first_sampling_seed=begins[0]["sampling_seed"] if begins else None,
        first_computed_hash=next(iter(first_computed.values()))["payload_sha256"] if first_computed else None,
        first_condition_step=first_condition,
        first_action_sha=chunks[0][1]["digest"],
        noise_key=chunks[0][1].get("noise_key"),
        timing=dict(traces),
    )


def build_case(mode, c, receipt, pool) -> dict:
    """Join native rows to executed lanes; never infer hidden availability from a task result."""
    native, meta = load_native(mode, c, True, False)
    assert meta["sha256"] == receipt["sha256"]
    path = outputs(mode, c)[0].parent
    evidence = []
    sources = {}
    sim_messages = []
    mapping = "actual"
    for work in trials(mode, c, receipt):
        sim_messages.append(diagnostics((work / "sim.log").read_text(errors="replace")))
        for f in ("control.jsonl", "action.jsonl", "reasoner.jsonl"):
            if (work / f).is_file():
                sources[f"{work.name}/{f}"] = sha(work / f)
        for i, lid, commands, reset, events in read_events(work):
            assert (
                reset["mode"] == mode
                and reset["checkpoint"] == receipt["checkpoint"]
                and reset["seed"] == c["seed"]
            )
            if lid is None:
                # Early A traces only: recover the native seed for the first lane of each fresh batch.
                # Reject broken/retried batches. Match active simulator lanes, not result ordinal.
                assert mode == "A" and len(receipt["trials"]) == 1
                mapping = "batch_seed_lane_and_frames"
                if "seeds" not in sources:
                    text = (work / "sim.log").read_text(errors="replace")
                    assert "[PhysX] broken envs=" not in text
                    seeds = list(map(int, re.findall(r"Environment seed +: (\d+)", text)))
                    width = 5 if c["task"].endswith("_random") else 10
                    assert seeds == [j * width for j in range(len(seeds))]
                    sources["seeds"] = seeds
                lid = sources["seeds"][reset["batch"]] + i
            evidence.append((lid, lane_metrics(i, commands, reset, events)))
    if mapping != "actual":
        assert [lid for lid, _ in evidence] == [r["layout_id"] for r in native]
    observed = {key: m for key, m in evidence}
    assert len(observed) == len(evidence)
    cameras = [video for row in native for video in streams(path, row)]
    frames = list(pool.map(inspect_camera, cameras))
    out = []
    for i, item in enumerate(native):
        m = observed.pop(item["layout_id"])
        triple = frames[i * 3 : i * 3 + 3]
        counts = [x[0] for x in triple]
        cells = b"".join(x[2] for x in triple)
        assert counts == [m["steps"] + 1] * 3, (c["key"], item["layout_id"], m["steps"], counts)
        out.append(
            dict(
                **annotate(item),
                **m,
                frames_per_camera=counts[0],
                frame0_sha256=hashlib.sha256(b"".join(x[1] for x in triple)).hexdigest(),
                frame0_cells=base64.b64encode(cells).decode("ascii"),
                layout_mapping=mapping,
                physics_message=any(x["physics"] > 0 for x in sim_messages),
                xform_message=any(x["xform"] > 0 for x in sim_messages),
                particle_message=any(x["particle"] > 0 for x in sim_messages),
            )
        )
    return dict(
        result_sha256=meta["sha256"],
        checkpoint=receipt["checkpoint"],
        logs=sources,
        schema=5,
        cameras=len(frames),
        discarded_lanes=sorted(observed),
        simulator_diagnostics=sim_messages,
        records=out,
    )


def gather_evidence(mode, refresh=False, workers=4):
    """Store per-layout telemetry without crossing exposure strata."""
    label = method_name(mode)
    root = PROJ / "results" / label
    allrows = []
    records = {}
    with ThreadPoolExecutor(workers) as pool:
        for c in cases():
            p = folder(mode, c) / "verified.json"
            if not p.is_file():
                continue
            v = json.loads(p.read_text())
            name = c["key"]
            out = root / "evidence" / (name + ".json")
            q = json.loads(out.read_text()) if out.exists() and not refresh else {}
            if q.get("schema") != 5:
                q = build_case(mode, c, v, pool)
                atomic(out, q)
                print("PASS", mode, name, len(q["records"]), q["cameras"], "streams", flush=True)
            assert q["result_sha256"] == v["sha256"] and q["checkpoint"] == v["checkpoint"]
            assert [r["layout_id"] for r in q["records"]] == v["layout_ids"]
            assert all(r["method"] == mode and r["key"] == name for r in q["records"])
            assert q["cameras"] == 3 * len(q["records"])
            allrows.extend(q["records"])
            records[name] = dict(sha256=sha(out), n=len(q["records"]), cameras=q["cameras"])
    for group in GROUPS:
        rows = [
            {k: v for k, v in r.items() if k not in ("frame0_cells", "timing")}
            for r in allrows
            if r["pear_group"] == group
        ]
        if rows:
            csvfile(root / "evidence" / (group + ".csv"), rows)
    if records:
        atomic(
            root / "evidence/manifest.json",
            dict(mode=mode, groups=records, episodes=len(allrows), cameras=len(allrows) * 3),
        )
    print(mode, "verified episodes", len(allrows), "streams with first frame", len(allrows) * 3)
    return allrows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("A", "D", "E", "B", "C"), required=True)
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    gather_evidence(a.mode, a.refresh, a.workers)
