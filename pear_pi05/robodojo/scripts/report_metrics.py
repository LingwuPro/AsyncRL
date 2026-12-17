"""Performance is never pooled across PEAR strata. Join interventions on actual X5 layouts only."""

import argparse
import base64
import json
from collections import defaultdict
from statistics import mean, stdev

import numpy as np

from audit import csvfile, metrics, rows as native_rows
from entry_prefix import method_name
from exposure import GROUPS, annotate, keyed, planned
from runtime import PROJ, atomic, sha

DEST = PROJ / "reports" / "robodojo"
METRICS = (
    "action_latency_s",
    "service_latency_s",
    "age_wall_s",
    "age_sim_s",
    "tokens",
    "queue_s",
    "prefill_s",
    "publish_s",
    "first_computed_s",
    "first_condition_s",
    "natural_s",
)
FAMILIES = ("standard_demo_task", "randomized_demo_family", "no_public_demo_match")


def identity(r):
    """Stable native episode identity in a single method."""
    return (r["config_name"], r["task"], r["seed"], r["layout_id"], r["layout_sha256"])


def separate_index(rows):
    """Reject cross-exposure aggregates and duplicate sample IDs."""
    assert len({r["pear_group"] for r in rows}) <= 1
    out = {identity(r): r for r in rows}
    assert len(out) == len(rows)
    return out


def observed(mode, recorded=False):
    """Re-validate report inputs against receipts, raw result digests and the layout catalog."""
    root = PROJ / ("recorded" if recorded else "results") / method_name(mode)
    f = root / "evidence/manifest.json"
    if not f.exists():
        return []
    manifest = json.loads(f.read_text())
    assert manifest["mode"] == mode
    result = []
    protocol = json.loads((PROJ / "config/benchmark.json").read_text())
    cfg = {v["key"]: v for v in protocol["cases"]}
    for k, v in manifest["groups"].items():
        path = f.parent / f"{k}.json"
        assert sha(path) == v["sha256"]
        o = json.loads(path.read_text())
        receipt = json.loads((root / k / "verified.json").read_text())
        assert o["result_sha256"] == receipt["sha256"] and o["checkpoint"] == receipt["checkpoint"]
        assert v["cameras"] == 3 * v["n"] == 3 * len(o["records"])
        if recorded:
            raw = root / k / "native.json"
            assert sha(raw) == receipt["sha256"]
            native = native_rows(
                cfg[k], json.loads(raw.read_text()), protocol["layout"][k]["available"], final=True
            )
            for original, trace in zip(native, o["records"], strict=True):
                assert all(trace[field] == value for field, value in original.items())
        for r in o["records"]:
            assert r == annotate(r) and r["method"] == mode and r["key"] == k
            assert r["steps"] + 1 == r["frames_per_camera"]
            result.append(r)
    assert len(result) == manifest["episodes"]
    return result


def quantiles(v):
    """An empty distribution is missing, never a zero observation."""
    x = [t for t in v if t is not None]
    if not x:
        return None
    assert np.isfinite(x).all()
    q = np.quantile(x, [0.5, 0.95])
    return dict(n=len(x), p50=float(q[0]), p95=float(q[1]), mean=float(np.mean(x)))


def training_support():
    """Describe measured trace choices on training observations, before randomized condition dropout."""
    plan = json.loads((PROJ / "config/pairs.json").read_text())
    assert plan["nominal_hz"] == 25
    snapshots = plan["snapshots"]
    rows = [r for r in plan["samples"] if r["split"] == "train"]
    ages = []
    length = []
    for r in rows:
        for i, age in zip(r["choices"], r["age_steps"], strict=True):
            if not i:
                continue
            v = snapshots[i]
            assert v["episode"] == r["episode"] and r["t"] - v["anchor"] == age > 0
            ages.append(age / 25)
            length.append(v["k"])
    n = len(rows) * len(plan["traces"])
    assert n == sum(len(r["choices"]) for r in rows) and length
    prob = json.loads((PROJ / "config/dojo.json").read_text())["empty_condition_probability"]
    return dict(
        candidates=n,
        nonempty=len(length),
        before_dropout_empty_pct=100 * (1 - len(length) / n),
        expected_empty_pct=100 * (1 - (1 - prob) * len(length) / n),
        tokens=quantiles(length),
        lengths={str(k): length.count(k) for k in sorted(set(length))},
        age_sim_s=quantiles(ages),
        min_age_s=min(ages),
        max_age_s=max(ages),
        max_k=max(length),
    )


def online_support(rows, training):
    """Measure observed age and consumed-token range exceedances, per exposure and policy."""
    pairs = [
        (k, t)
        for r in rows
        for k, t in zip(r["timing"].get("tokens", []), r["timing"].get("age_sim_s", []), strict=True)
    ]
    assert len(pairs) == sum(r["chunks"] - r["empty_chunks"] for r in rows)
    long = [k > training["max_k"] for k, _ in pairs]
    old = [t > training["max_age_s"] + 1e-4 for _, t in pairs]
    early = [t < training["min_age_s"] - 1e-4 for _, t in pairs]
    return dict(
        n=len(pairs),
        longer=sum(long),
        older=sum(old),
        younger=sum(early),
        either=sum(a or b or c for a, b, c in zip(long, old, early, strict=True)),
        choices_by_upper_k={
            str(k): sum(t <= k for t, _ in pairs) for k in sorted(map(int, training["lengths"]))
        },
    )


def entry(rows):
    """Summarize a single stratum, variant, task or dimension, without weighting by action duration."""
    separate_index(rows)
    successful = [r for r in rows if r["success"]]
    result: dict = dict(
        **metrics(rows), tasks=len({r["base"] for r in rows}), groups=len({r["key"] for r in rows})
    )
    if not rows:
        return result
    result["steps"] = sum(r["steps"] for r in rows)
    result["replans"] = sum(r["chunks"] for r in rows)
    for field in [
        "empty_chunks",
        "prefix_chunks",
        "conditioned_actions",
        "prefix_actions",
        "confirmed_actions",
        "truncations",
        "rounds",
        "natural_count",
    ]:
        result[field] = sum(r[field] for r in rows)
    empty = defaultdict(int)
    for row in rows:
        for reason, count in row["empty_reasons"].items():
            empty[reason] += count
    assert sum(empty.values()) == result["empty_chunks"]
    result["empty_reasons"] = dict(empty)
    for field in ["prefix_actions", "confirmed_actions", "conditioned_actions"]:
        result[field + "_episodes"] = sum(r[field] > 0 for r in rows)
        result[field + "_successes"] = sum(r[field] > 0 for r in successful)
    for field in ("sim_time_s", "wall_time_s"):
        result[field] = quantiles(r[field] for r in rows)
        result["success_" + field] = quantiles(r[field] for r in successful)
    result["timing"] = {k: quantiles(x for r in rows for x in r["timing"].get(k, ())) for k in METRICS}
    return result


def breakdown(rows):
    """Group only after stratification. Variants and their parent tasks remain separately visible."""
    result: dict = entry(rows)
    for field in ("base", "task", "dim", "public_demo_match", "seed"):
        result["by_" + field] = {str(k): entry(v) for k, v in sorted(keyed(rows, field).items())}
    if len(result["by_seed"]) == 3:
        per_seed = list(result["by_seed"].values())
        if all(v["n"] == 2000 and v["tasks"] == 40 for v in per_seed):
            result["layout_seed_sd"] = {k: stdev(x[k] for x in per_seed) for k in ("score", "sr_pct")}
            result["five_dimensions"] = {
                k: mean(x[k] for x in result["by_dim"].values()) for k in ("score", "sr_pct")
            }
    return result


def effect_interval(pairs):
    """Deterministic descriptive bootstrap, resampling whole task families with replacement."""
    by_task = defaultdict(lambda: np.zeros(3))
    for d, b in pairs:
        by_task[d["base"]] += np.array([int(d["success"]) - int(b["success"]), d["score"] - b["score"], 1])
    # Avoid presenting an interval based on one or two exposed tasks.
    if len(by_task) < 5:
        return None
    counts = np.stack([by_task[k] for k in sorted(by_task)])
    samples = np.random.default_rng(20261214).integers(len(counts), size=(10000, len(counts)))
    sums = counts[samples].sum(1)
    q = np.quantile(100 * sums[:, :2] / sums[:, 2:], [0.025, 0.975], axis=0)
    return dict(sr_pp=q[:, 0].tolist(), score=q[:, 1].tolist(), task_clusters=len(counts), resamples=10000)


def schedule_comparison(pairs):
    """Describe the realized reasoning schedule for two policies with the same trigger and seed rules."""
    common = [(x, y) for x, y in pairs if x["rounds"] and y["rounds"]]
    present = [(x, y) for x, y in common if x["first_computed_hash"] and y["first_computed_hash"]]

    def timing(rows):
        """Compare only eligible matched active lanes and record censoring by early resets."""
        steps = sum(x["steps"] for x in rows)
        turns = sum(x["rounds"] for x in rows)
        return dict(
            n=len(rows),
            rounds=turns,
            rounds_per_1000_steps=1000 * turns / steps,
            first_anchor_step=quantiles(x["first_anchor_step"] for x in rows),
            first_condition_step=quantiles(x["first_condition_step"] for x in rows),
            natural_count=sum(x["natural_count"] for x in rows),
            conditioned_count=sum(x["conditioned_actions"] > 0 for x in rows),
            confirmed_actions=sum(x["confirmed_actions"] for x in rows),
            first_realization_s=quantiles(z for x in rows for z in x["timing"]["first_computed_s"]),
            first_execution_s=quantiles(z for x in rows for z in x["timing"].get("first_condition_s", [])),
            queue_s=quantiles(z for x in rows for z in x["timing"].get("queue_s", [])),
        )

    return dict(
        D=timing([x for x, _ in pairs]),
        E=timing([y for _, y in pairs]),
        both_started=len(common),
        both_computed=len(present),
        same_first_anchor_step=sum(x["first_anchor_step"] == y["first_anchor_step"] for x, y in common),
        same_first_sampling_seed=sum(x["first_sampling_seed"] == y["first_sampling_seed"] for x, y in common),
        same_first_computed_payload=sum(
            x["first_computed_hash"] == y["first_computed_hash"] for x, y in present
        ),
    )


def thumbnail(r):
    """Three H.264 opening frames averaged over 32x32 pixel blocks, in head/left/right order."""
    rgb = np.frombuffer(base64.b64decode(r["frame0_cells"], validate=True), dtype=np.uint8)
    return rgb.reshape(3, 15, 20, 3).astype(np.int16)


def pre_intervention(d, ref, same_noise):
    """Measure starting conditions independently of any success, failure or later prefix age."""
    same_image = d["frame0_sha256"] == ref["frame0_sha256"]
    rgb = float(np.mean(np.abs(thumbnail(d) - thumbnail(ref))))
    if same_image:
        assert rgb == 0
    both_empty = d["first_condition_step"] != 0 and ref["first_condition_step"] != 0
    eligible = bool(same_noise and both_empty)
    joints = grips = None
    if eligible and d["first_slot"] == 0:
        assert ref["first_slot"] == 0
        delta = np.array(d["first_target"]) - np.array(ref["first_target"])
        assert delta.shape == (14,) and np.isfinite(delta).all()
        joints = float(np.sqrt(np.mean(np.square(delta.reshape(2, 7)[:, :6]))))
        grips = float(np.sqrt(np.mean(np.square(delta[[6, 13]]))))
    return dict(
        same_decoded_opening=same_image,
        opening_block_mae=rgb,
        verified_empty_start=eligible,
        first_joint_rms=joints,
        first_gripper_rms=grips,
    )


def opening_stats(rows):
    """Only slot 0 has a full first command in the historical policy logs."""
    controlled = [r for r in rows if r["verified_empty_start"]]
    logged = [r for r in controlled if r["first_joint_rms"] is not None]
    return dict(
        n=len(controlled),
        same_decoded_opening=sum(v["same_decoded_opening"] for v in controlled),
        block_mae=quantiles(v["opening_block_mae"] for v in controlled),
        logged=len(logged),
        same_command=sum(v["first_joint_rms"] == v["first_gripper_rms"] == 0 for v in logged),
        joint_rms=quantiles(v["first_joint_rms"] for v in logged),
        gripper_rms=quantiles(v["first_gripper_rms"] for v in logged),
    )


def paired(rows, ref) -> tuple[dict | None, list[dict]]:
    """Same task, same eval seed and accepted layout file. No mean across method-specific marginal sets."""
    x = separate_index(rows)
    y = separate_index(ref)
    shared = sorted(x.keys() & y.keys())
    pairs = [(x[k], y[k]) for k in shared]
    if not pairs:
        return None, []
    output = []
    for d, r in pairs:
        assert d["pear_group"] == r["pear_group"] and d["public_demo_match"] == r["public_demo_match"]
        same_noise = (
            None
            if r["noise_key"] is None or d["noise_key"] is None
            else d["noise_key"] == r["noise_key"]
            and d["lane"] == r["lane"]
            and d["first_slot"] == r["first_slot"]
        )
        output.append(
            dict(
                pear_group=d["pear_group"],
                base=d["base"],
                task=d["task"],
                seed=d["seed"],
                layout_id=d["layout_id"],
                layout_sha256=d["layout_sha256"],
                ref=r["method"],
                D_success=int(d["success"]),
                ref_success=int(r["success"]),
                D_score=100 * d["score"],
                ref_score=100 * r["score"],
                D_confirmed_actions=d["confirmed_actions"],
                ref_confirmed_actions=r["confirmed_actions"],
                same_batch_lane=(d["batch"], d["lane"]) == (r["batch"], r["lane"]),
                same_first_noise_key_lane=same_noise,
                **pre_intervention(d, r, same_noise),
                same_first_action_batch=(d["first_action_sha"] == r["first_action_sha"]),
            )
        )
    scores = [v["D_score"] - v["ref_score"] for v in output]
    wins = sum(v["D_success"] > v["ref_success"] for v in output)
    losses = sum(v["D_success"] < v["ref_success"] for v in output)
    both = sum(v["D_success"] * v["ref_success"] for v in output)
    n = len(output)
    report: dict = dict(
        n=n,
        tasks=len({v["base"] for v in output}),
        wins=wins,
        losses=losses,
        both_success=both,
        both_fail=n - wins - losses - both,
        D_successes=wins + both,
        ref_successes=losses + both,
        D_sr=100 * (wins + both) / n,
        ref_sr=100 * (losses + both) / n,
        delta_pp=100 * (wins - losses) / n,
        delta_score=mean(scores),
        interval=effect_interval(pairs),
        same_batch_lane=sum(v["same_batch_lane"] for v in output),
        opening=opening_stats(output),
        noise_recorded=sum(v["same_first_noise_key_lane"] is not None for v in output),
        same_first_noise=sum(v["same_first_noise_key_lane"] is True for v in output),
        same_first_action_batch=sum(v["same_first_action_batch"] for v in output),
    )
    if pairs[0][1]["method"] == "E":
        report["schedule"] = schedule_comparison(pairs)
    return report, output


def compact_layout(r):
    """Publish only non-sensitive episode keys for layout replacement checks."""
    return {k: r[k] for k in ("config_name", "task", "seed", "layout_id", "pear_group", "layout_sha256")}


def calculate(target=DEST, recorded=False) -> dict:
    """Generate three independent result sections and matched counterfactual tables."""
    target.mkdir(exist_ok=True, parents=True)
    plans = planned()
    support = training_support()
    data = {mode: observed(mode, recorded) for mode in ("D", "A", "E")}
    for extra in ("B", "C"):
        control = observed(extra, recorded)
        if control:
            data[extra] = control
    coverage = {}
    for mode, rows in data.items():
        actual = {identity(r): r for r in rows}
        keys = {r["key"] for r in rows}
        initial = {identity(r): r for r in plans if r["key"] in keys}
        assert len(actual) == len(initial) == len(rows)
        coverage[mode] = dict(
            episodes=len(rows),
            groups=len(keys),
            tasks=len({r["base"] for r in rows}),
            cameras=len(rows) * 3,
            removed=[compact_layout(initial[k]) for k in sorted(initial.keys() - actual.keys())],
            added=[compact_layout(actual[k]) for k in sorted(actual.keys() - initial.keys())],
        )
    report: dict = dict(
        coverage=coverage,
        training_support=support,
        strata={},
        recipe=sha(PROJ / "config/exposure/pickup_align_all.json"),
        identity=["robot", "task", "eval_seed", "layout_id", "layout_sha256"],
        training_seed=0,
        confidence="Descriptive percentile interval across resampled task families. Single training seed.",
    )
    for name in GROUPS:
        members = {mode: [r for r in rows if r["pear_group"] == name] for mode, rows in data.items()}
        expected = [r for r in plans if r["pear_group"] == name]
        flagged = sorted({r["base"] for rows in members.values() for r in rows if r["physics_message"]})
        filtered = {m: [r for r in rows if r["base"] not in flagged] for m, rows in members.items()}
        section: dict = dict(
            scheduled=len(expected),
            online_support={m: online_support(members[m], support) for m in ("D", "E")},
            physics_tasks=flagged,
            sensitivity={m: entry(rows) for m, rows in filtered.items()},
            paired_sensitivity={},
            scheduled_bases=sorted({r["base"] for r in expected}),
            methods={method: breakdown(v) for method, v in members.items()},
            paired={},
        )
        for mode in (m for m in data if m != "D"):
            section["paired_sensitivity"][mode] = paired(filtered["D"], filtered[mode])[0]
            match, table = paired(members["D"], members[mode])
            if match is None:
                continue
            match["by_task"] = {}
            for base, rows in keyed(members["D"], "base").items():
                matched, _ = paired(rows, [r for r in members[mode] if r["base"] == base])
                if matched:
                    match["by_task"][base] = matched
            match["by_seed"] = {}
            for seed, subset in keyed(members["D"], "seed").items():
                part, _ = paired(subset, [r for r in members[mode] if r["seed"] == seed])
                if part:
                    match["by_seed"][str(seed)] = part
            assert sum(x["n"] for x in match["by_seed"].values()) == match["n"]
            match["by_public_demo_match"] = {}
            for kind in FAMILIES:
                matched, _ = paired(
                    [r for r in members["D"] if r["public_demo_match"] == kind],
                    [r for r in members[mode] if r["public_demo_match"] == kind],
                )
                if matched:
                    match["by_public_demo_match"][kind] = matched
            assert sum(m["n"] for m in match["by_public_demo_match"].values()) == match["n"]
            if name == "task_outside_recipe" and mode == "A":
                plan = json.loads((PROJ / "config/evaluation_plan.json").read_text())
                focus = {key[3:] for tier in plan["E_tiers"][:2] for key in tier}
                checks = {}
                for seed in (0, 1, 2, None):
                    aligned, _ = paired(
                        *[
                            [
                                r
                                for r in members[m]
                                if r["task"] in focus and (seed is None or r["seed"] == seed)
                            ]
                            for m in ("D", "A")
                        ]
                    )
                    if aligned:
                        checks[str(seed) if seed is not None else "all"] = aligned
                if len(checks) == 4 and all(checks[str(i)]["n"] == 600 for i in range(3)):
                    match["focus_seeds"] = checks
            section["paired"][mode] = match
            csvfile(target / (name + "_D_vs_" + mode + ".csv"), table)
        report["strata"][name] = section
        print(name, [(m, v["successes"], v["n"]) for m, v in section["methods"].items()])
    atomic(target / "results.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-D", action="store_true")
    parser.add_argument(
        "--recorded",
        action="store_true",
        help="Use the offline bundle's native results and verified telemetry.",
    )
    args = parser.parse_args()
    if args.recorded:
        report = calculate(PROJ / "reports" / "recount", True)
        assert report == json.loads((DEST / "results.json").read_text()), "Recorded aggregate mismatch"
        print("PASS native results and independent aggregate replay")
    else:
        report = calculate()
    if args.require_D:
        c = report["coverage"]["D"]
        assert c["episodes"] == 6300 and c["tasks"] == 42 and c["groups"] == 162
