"""Audit RoboDojo-native results; never replace missing tasks by zeros."""

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from runtime import INFO, LABEL, NATIVE_CAMS, PROJ, PROTOCOL, atomic, cases, sha

BASE = PROJ / "results" / LABEL


def runid(c):
    return f"dojo_{LABEL}_{c['key']}"


def outputs(c, base=None):
    base = BASE if base is None else Path(base)
    parent = (
        base / c["key"] / "runtime/eval_result/RoboDojo" / c["task"] / "starVLA/arx_x5" / f"{c['seed']}_{INFO}"
    )
    return parent / runid(c) / "_result.json", parent / f"_resume_{runid(c)}.json"


def required(cond, msg):
    if not cond:
        raise ValueError(msg)


def rows(c, d, available, final=False):
    det = d["details"]
    n = len(det)
    required(isinstance(det, dict) and set(det) == {str(i) for i in range(n)}, "nonsequential episode keys")
    required(d["eval_time"] == n <= c["episodes"] and (not final or c["episodes"] == n), "invalid quota")
    ids = set()
    records = []
    for i in range(n):
        row = det[str(i)]
        k = row["layout_id"]
        ok = row["success"]
        score = row["score"]
        required(type(k) is int and 0 <= k < available and k not in ids, f"invalid or duplicate layout {k}")
        required(
            type(ok) is bool and type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1,
            "invalid score/flag",
        )
        required(not ok or score == 1, "unsaturated successful score")
        ids.add(k)
        records.append(dict(**c, index=i, layout_id=k, success=ok, score=score))
    if n:
        required(
            math.isclose(d["success_rate"], sum(v["success"] for v in records) / n, abs_tol=1e-6),
            "native SR does not match flags",
        )
        required(
            math.isclose(d["score"], 100 * mean(v["score"] for v in records), abs_tol=1e-5),
            "native score does not match episode scores",
        )
    return records


def check_videos(path, records, complete=True):
    files = {ent.name: ent for ent in os.scandir(path.parent) if ent.name.endswith(".mp4")}
    required(not complete or len(files) == 3 * len(records), "unexpected video count")
    bytes_ = 0
    for row in records:
        tag = "success" if row["success"] else "fail"
        for cam in NATIVE_CAMS:
            name = f"episode_{row['index']:07d}_cam_{cam}_{tag}.mp4"
            required(name in files, f"missing video {name}")
            size = files[name].stat().st_size
            required(size > 1024, f"empty video {name}")
            bytes_ += size
    return bytes_


def audit_case(c, meta, base=None, final=True, video=True) -> tuple[list, dict]:
    result, resume = outputs(c, base)
    recs = rows(c, json.loads(result.read_text()), meta["layout"][c["key"]]["available"], final)
    if final and resume.exists():
        data = json.loads(resume.read_text())
        required(
            data["run_id"] == runid(c) and data["task_name"] == c["task"] and data["eval_seed"] == c["seed"],
            "unmatched resume",
        )
        required(not data.get("abandoned_layout_ids"), "abandoned layouts require review")
        required(
            data["details"] == json.loads(result.read_text())["details"], "native resume differs from results"
        )
    size = check_videos(result, recs, final) if video else None
    gaps = sorted(set(range(len(recs))) - {r["layout_id"] for r in recs})
    return recs, dict(
        episodes=len(recs),
        successes=sum(r["success"] for r in recs),
        score_sum=sum(r["score"] for r in recs),
        result_sha256=sha(result),
        video_bytes=size,
        layout_gaps=gaps,
        layout_ids=[r["layout_id"] for r in recs],
    )


def metrics(recs):
    if not recs:
        return {"n": 0, "successes": 0, "sr_pct": None, "score": None}
    return dict(
        n=len(recs),
        successes=sum(r["success"] for r in recs),
        sr_pct=100 * mean(int(r["success"]) for r in recs),
        score=100 * mean(r["score"] for r in recs),
    )


def avg(vals):
    return {k: mean(v[k] for v in vals) for k in ("sr_pct", "score")}


def summarize(recs, completed):
    report: dict = dict(
        complete=False,
        planned_groups=162,
        planned_episodes=6300,
        validated_groups=len(completed),
        pooled=metrics(recs),
        seed={},
        tasks={},
        dimensions={},
        method=LABEL,
    )
    by_seed = defaultdict(list)
    for r in recs:
        by_seed[r["seed"]].append(r)
    for s in range(3):
        rr = by_seed[s]
        per_seed: dict = dict(pooled=metrics(rr), tasks={}, dimensions={})
        for d, tasks in PROTOCOL["dimensions"].items():
            for t in tasks:
                records = [x for x in rr if x["base"] == t]
                per_seed["tasks"][t] = metrics(records)
            if all(per_seed["tasks"][t]["n"] == 50 for t in tasks):
                per_seed["dimensions"][d] = avg([per_seed["tasks"][t] for t in tasks])
        if len(per_seed["dimensions"]) == 5:
            per_seed["macro"] = avg(list(per_seed["dimensions"].values()))
        report["seed"][s] = per_seed
    for d, tasks in PROTOCOL["dimensions"].items():
        for t in tasks:
            report["tasks"][t] = metrics([r for r in recs if r["base"] == t])
        if all(d in row["dimensions"] for row in report["seed"].values()):
            report["dimensions"][d] = avg([row["dimensions"][d] for row in report["seed"].values()])
    if len(completed) == 162 and len(recs) == 6300:
        ss = [row["macro"] for row in report["seed"].values()]
        report.update(
            complete=True,
            macro_mean=avg(ss),
            macro_sample_sd={k: stdev(row[k] for row in ss) for k in ("sr_pct", "score")},
            macro_population_sd={k: stdev(row[k] for row in ss) * (2 / 3) ** 0.5 for k in ("sr_pct", "score")},
        )
    return report


def csvfile(path, records):
    if not records:
        return
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, path)


def aggregate(fresh=False):
    meta = json.loads((PROJ / "config/manifest.json").read_text())
    recs = []
    complete = []
    pending = []
    errors = {}
    parts = {}
    for c in cases():
        key = c["key"]
        done = BASE / key / "verified.json"
        result, _ = outputs(c)
        if not done.exists():
            if result.exists():
                try:
                    partial = rows(c, json.loads(result.read_text()), meta["layout"][key]["available"])
                    pending.append(dict(key=key, **metrics(partial)))
                except Exception as e:
                    errors[key] = "running: " + str(e)
            continue
        try:
            check = json.loads(done.read_text())
            required(check["returncode"] == 0, "nonzero exit")
            records, part = audit_case(c, meta, video=fresh)
            required(part["result_sha256"] == check["result_sha256"], "raw result modified")
            required(check["checkpoint_sha256"] == meta["checkpoint_sha256"], "checkpoint mismatch")
            parts[key] = dict(
                **c,
                **metrics(records),
                video_bytes=check["video_bytes"],
                gaps=len(part["layout_gaps"]),
                wall_s=check.get("wall_s"),
                gpu=check.get("gpu"),
            )
            recs += records
            complete.append(key)
        except Exception as e:
            errors[key] = str(e)
    rep = summarize(recs, complete)
    rep.update(errors=errors, partial_groups=pending, parts=parts)
    out = PROJ / "reports" / LABEL
    out.mkdir(exist_ok=True, parents=True)
    atomic(out / "summary.json", rep)
    csvfile(out / "episodes.csv", recs)
    csvfile(out / "groups.csv", list(parts.values()))
    task_rows = [
        dict(task=name, dimension=dim, **rep["tasks"][name])
        for dim, names in PROTOCOL["dimensions"].items()
        for name in names
    ]
    csvfile(out / "tasks.csv", task_rows)
    print(
        json.dumps(
            {
                k: v
                for k, v in rep.items()
                if k not in ("seed", "tasks", "dimensions", "parts", "partial_groups")
            },
            ensure_ascii=False,
        )
    )
    print(
        "Native results awaiting group completion:", sum(r["n"] for r in pending), "in", len(pending), "groups."
    )
    return rep


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--require-complete", action="store_true")
    a = p.parse_args()
    report = aggregate(a.fresh)
    if report["errors"] or (a.require_complete and not report["complete"]):
        raise SystemExit(1)
