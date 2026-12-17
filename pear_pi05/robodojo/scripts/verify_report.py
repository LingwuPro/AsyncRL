"""Offline independent audit of an exported RoboDojo report. Python 3.11+, standard library."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

GROUPS = ("listed_layout", "listed_task_other_layout", "task_outside_recipe")
MODES = ("D", "A", "E")


def check(ok, msg):
    """Fail even if Python is running in optimized mode."""
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def truth(r, field="success"):
    check(r[field] in ("True", "False"), field)
    return r[field] == "True"


def identity(r):
    return (r["task"], int(r["seed"]), int(r["layout_id"]), r["layout_sha256"])


def exposure(raw):
    """Recreate the layout index directly from the pinned public list."""
    src = raw / "pickup_align_all.json"
    check(digest(src) == "efe64048b87977313e4792a30e74c4e1244fb80e00c4d08b3062f3a34db87ce4", "recipe")
    layout = raw / "public_layout_sha256.json"
    check(
        digest(layout) == json.loads((raw / "protocol.json").read_text())["indexed_layouts_sha256"],
        "layout map",
    )
    known = set()
    for e in json.loads(src.read_text())["env"]:
        check(e["config_name"] == ["arx_x5"], "robot")
        for span in e["layout_id"].split(","):
            ends = [int(n) for n in span.split("-")]
            known.update(itertools.product(e["task_name"], e["layout_set"], range(ends[0], ends[-1] + 1)))
    check(len(known) == 328, "PEAR layout count")
    files = json.loads(layout.read_text())
    check(len(files) == 8070, "public layout count")
    return known, files


def numbers(rows, report):
    """The complete task flag and partial credit are independent quantities."""
    check(len(rows) == report["n"], "denominator")
    success = sum(truth(r) for r in rows)
    check(success == report["successes"], "success numerator")
    if rows:
        check(math.isclose(100 * success / len(rows), report["sr_pct"]), "rate")
        check(math.isclose(100 * mean(float(r["score"]) for r in rows), report["score"]), "stage score")
    else:
        check(report["sr_pct"] is None and report["score"] is None, "missing values")


def compare(left, right, stats):
    """Use only identical accepted task, set, ID and layout file in the same exposure category."""
    pairs = left.keys() & right.keys()
    if not pairs:
        check(not stats, "unmatched group")
        return pairs
    ww = ll = ss = ff = 0
    difference = []
    for key in pairs:
        x, y = left[key], right[key]
        a, b = truth(x), truth(y)
        ww += a and not b
        ll += not a and b
        ss += a and b
        ff += not a and not b
        difference.append(100 * (float(x["score"]) - float(y["score"])))
    check(
        [stats[k] for k in ("wins", "losses", "both_success", "both_fail", "n")]
        == [ww, ll, ss, ff, len(pairs)],
        "paired outcomes",
    )
    check(math.isclose(stats["delta_pp"], 100 * (ww - ll) / len(pairs), abs_tol=1e-10), "paired success")
    check(math.isclose(stats["delta_score"], mean(difference), abs_tol=1e-10), "paired credit")
    return pairs


def check_opening(left, right, stats, table):
    """Verify matching before intervention, separately from the paired outcome calculation."""
    same_rgb = joints = identical = count = 0
    cell_mae = []
    errors = [[], []]
    matches = defaultdict(list)
    for z in table:
        key = identity(z)
        x, y = left[key], right[key]
        label = x["public_demo_match"]
        check(y["public_demo_match"] == label, "demonstration family")
        matches[label].append(key)
        shared = bool(
            x["noise_key"]
            and x["noise_key"] == y["noise_key"]
            and x["first_slot"] == y["first_slot"]
            and x["lane"] == y["lane"]
        )
        empty = all(r["first_condition_step"] != "0" for r in (x, y))
        check(truth(z, "verified_empty_start") == (shared and empty), "initial noise/slot")
        check(truth(z, "same_decoded_opening") == (x["frame0_sha256"] == y["frame0_sha256"]), "first frame")
        if not shared or not empty:
            check(not z["first_joint_rms"] and not z["first_gripper_rms"], "unmatched command")
            continue
        count += 1
        same_rgb += truth(z, "same_decoded_opening")
        mae = float(z["opening_block_mae"])
        check(0 <= mae <= 255 and (not truth(z, "same_decoded_opening") or mae == 0), "opening MAE")
        cell_mae.append(mae)
        if int(x["first_slot"]) != 0:
            check(not z["first_joint_rms"] and not z["first_gripper_rms"], "unrecorded command")
            continue
        aa, bb = [json.loads(r["first_target"]) for r in (x, y)]
        check(len(aa) == len(bb) == 14, "first target")
        joints += 1
        identical += aa == bb
        for j, field in enumerate(("first_joint_rms", "first_gripper_rms")):
            rms = math.sqrt(
                mean((a - b) ** 2 for idx, (a, b) in enumerate(zip(aa, bb)) if (idx in (6, 13)) == bool(j))
            )
            check(math.isclose(rms, float(z[field]), abs_tol=1e-12), field)
            errors[j].append(rms)
    op = stats["opening"]
    check(
        (count, same_rgb, joints, identical)
        == (op["n"], op["same_decoded_opening"], op["logged"], op["same_command"]),
        "opening coverage",
    )
    for field, values in zip(("block_mae", "joint_rms", "gripper_rms"), (cell_mae, *errors), strict=True):
        check(
            op[field] is None
            if not values
            else math.isclose(op[field]["p50"], median(values), abs_tol=1e-12),
            "opening " + field,
        )
    check(matches.keys() == stats["by_public_demo_match"].keys(), "demonstration group keys")
    seeds = {k[1] for k in left.keys() & right.keys()}
    check(set(stats["by_seed"]) == set(map(str, seeds)), "matched layout seeds")
    for seed in seeds:
        compare(
            {k: v for k, v in left.items() if k[1] == seed},
            {k: v for k, v in right.items() if k[1] == seed},
            stats["by_seed"][str(seed)],
        )
    for label, keys in matches.items():
        compare({k: left[k] for k in keys}, {k: right[k] for k in keys}, stats["by_public_demo_match"][label])


def audit(site, complete):
    raw = site / "raw"
    check(not site.joinpath("index.html").is_symlink(), "entry point")
    files = {
        f.relative_to(site).as_posix() for f in site.rglob("*") if f.is_file() and f.name != "SHA256SUMS"
    }
    sums = {}
    for line in (site / "SHA256SUMS").read_text().splitlines():
        h, p = line.split("  ", 1)
        check(p in files and p not in sums, "file name")
        check(not (site / p).is_symlink() and digest(site / p) == h, p)
        sums[p] = h
    check(set(sums) == files, "incomplete digest list")
    payload = (site / "data.js").read_text(encoding="utf-8").strip()
    head = "window.ASYNC_RESULTS="
    check(payload.startswith(head) and payload.endswith(";"), "site data")
    ui = json.loads(payload[len(head) : -1])
    doc = json.loads((raw / "results.json").read_text(encoding="utf-8"))
    check(ui["results"] == doc and set(doc["strata"]) == set(GROUPS), "report mirror")
    known, layouts = exposure(raw)
    tasks = {x[0] for x in known}
    all_rows = {mode: {} for mode in MODES}
    uirows = {(r["pear_group"], r["key"]): r for r in ui["table"]}
    check(len(uirows) == len(ui["table"]), "dashboard keys")
    for group in GROUPS:
        s = doc["strata"][group]
        observed = {}
        flagged = set()
        for mode in MODES:
            path = raw / f"{mode}_{group}.csv"
            rr = records(path) if path.exists() else []
            idx = observed[mode] = {}
            sections = defaultdict(list)
            for r in rr:
                key = identity(r)
                task, seed, num, h = key
                f = f"{seed}/{task}_{num}.json"
                check(r["layout_file"] == f and layouts[f] == h, f)
                check(key not in all_rows[mode], "repeated observation")
                g = GROUPS[0] if key[:3] in known else GROUPS[1] if task in tasks else GROUPS[2]
                check(
                    g == group == r["pear_group"] and r["config_name"] == "arx_x5" and r["method"] == mode, f
                )
                check(int(r["frames_per_camera"]) == 1 + int(r["steps"]), "camera frames")
                check(
                    0
                    <= int(r["confirmed_actions"])
                    <= int(r["prefix_actions"])
                    <= int(r["conditioned_actions"])
                    <= int(r["steps"]),
                    "action counters",
                )
                if mode != "D":
                    check(int(r["prefix_actions"]) == 0, "premature prefix")
                if mode == "A":
                    check(int(r["conditioned_actions"]) == 0, "conditioned baseline")
                if truth(r, "physics_message"):
                    flagged.add(r["base"])
                all_rows[mode][key] = idx[key] = r
                sections[r["key"]].append(r)
            numbers(rr, s["methods"][mode])
            for k, rows in sections.items():
                cell = uirows[group, k][mode]
                check(
                    cell["n"] == len(rows) and cell["successes"] == sum(truth(r) for r in rows),
                    "task display",
                )
                check(math.isclose(cell["score"], 100 * mean(float(r["score"]) for r in rows)), "task score")
            print(group, mode, len(rr), "verified")
        check(flagged == set(s["physics_tasks"]), "physics flags")
        clean = {m: {k: t for k, t in v.items() if t["base"] not in flagged} for m, v in observed.items()}
        for mode in MODES:
            numbers(list(clean[mode].values()), s["sensitivity"][mode])
        for mode in ["A", "E"]:
            pairs = compare(observed["D"], observed[mode], s["paired"].get(mode))
            compare(clean["D"], clean[mode], s["paired_sensitivity"].get(mode))
            if pairs:
                tab = records(raw / f"{group}_D_vs_{mode}.csv")
                check(len(tab) == len(pairs) and {identity(z) for z in tab} == pairs, "paired file")
                check_opening(observed["D"], observed[mode], s["paired"][mode], tab)
                focus = s["paired"][mode].get("focus_seeds")
                if focus:
                    check(group == "task_outside_recipe" and mode == "A", "focus population")
                    plan = json.loads((raw / "evaluation_plan.json").read_text(encoding="utf-8"))
                    tasks = {k[3:] for tier in plan["E_tiers"][:2] for k in tier}
                    for seed in ("0", "1", "2", "all"):
                        selected = [
                            {
                                k: r
                                for k, r in observed[m].items()
                                if k[0] in tasks and (seed == "all" or str(k[1]) == seed)
                            }
                            for m in ("D", "A")
                        ]
                        compare(selected[0], selected[1], focus[seed])
                        check(focus[seed]["n"] == (1800 if seed == "all" else 600), "focus size")
                for z in tab:
                    for m, col in [("D", "D"), (mode, "ref")]:
                        rec = observed[m][identity(z)]
                        check(int(z[col + "_success"]) == truth(rec), "paired CSV label")
                        check(
                            math.isclose(float(z[col + "_score"]), 100 * float(rec["score"])),
                            "paired CSV score",
                        )
    for mode in MODES:
        expected = doc["coverage"][mode]
        check(
            expected["episodes"] == len(all_rows[mode])
            and expected["groups"] == len({q["key"] for q in all_rows[mode].values()}),
            "coverage totals",
        )
    if complete:
        check(doc["coverage"]["D"]["groups"] == 162 and len(all_rows["D"]) == 6300, "D incomplete")
        for k in range(3):
            check(sum(int(q["seed"]) == k for q in all_rows["D"].values()) == 2100, "D seed coverage")
    if ui["video"]:
        check(
            ui["video"] == json.loads((raw / "video_manifest.json").read_text(encoding="utf-8")),
            "clip manifest",
        )
    for v in ui["video"]:
        rec = all_rows[v["method"]][identity(v)]
        check(
            v["pear_group"] == rec["pear_group"]
            and v["success"] == truth(rec)
            and v["score"] == float(rec["score"]),
            "clip label",
        )
        i = n = prefix = 0
        for seg in v["segments"]:
            check(seg["step"] == i and seg["n"] == min(50, v["steps"] - i), "clip clock")
            i += seg["n"]
            if seg["tokens"] is not None:
                check(0 <= seg["obs"] <= seg["step"], "causal clip")
                n += seg["n"]
                if not seg["end"] and not seg["trunc"]:
                    prefix += seg["n"]
        check(
            i == int(rec["steps"])
            and n == int(rec["conditioned_actions"])
            and prefix == int(rec["prefix_actions"]),
            "clip actions",
        )
        for cam in ("head", "left_wrist", "right_wrist"):
            check(sums[v["folder"] + "/" + cam + ".mp4"] == v["mp4_sha256"][cam], "video")
    print("PASS", len(files), "files and", len(ui["video"]), "clips")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    p.add_argument("--require-D", action="store_true", dest="complete")
    a = p.parse_args()
    audit(a.directory, a.complete)
