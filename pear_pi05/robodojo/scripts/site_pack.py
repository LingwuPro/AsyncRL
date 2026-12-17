"""Build a self-contained local RoboDojo dashboard. Never fetch metrics while viewing index.html."""

import argparse
import datetime as dt
import json
import shutil
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path

from audit_prefix import folder, lines, outputs
from entry_prefix import method_name
from episode_trace import inspect_camera, streams
from exposure import GROUPS, planned
from probe_sensitivity import audit_probes
from recheck import trials
from report_metrics import calculate, entry, identity, observed
from run_history import capture
from runtime import LOCAL, NATIVE_CAMS, PROJ, atomic, sha

WEB = PROJ / "scripts/web"
ROOT = PROJ / "checkpoints/pi05_D"
REPORT = PROJ / "reports/robodojo"
DEFAULT = LOCAL / "work_dirs/frontend/site"
CACHE = LOCAL / "work_dirs/frontend/movies"


def load(path):
    """Read the exact saved object or leave an explicitly missing result."""
    return json.loads(path.read_text()) if path.is_file() else None


def pick_cases(rows):
    """Select deterministic illustrative outcome pairs after aggregation, never for fitting or scoring."""
    index = {m: {identity(r): r for r in v} for m, v in rows.items()}
    primary = "D" if rows["D"] else "A"
    other = index["A"] if primary == "D" else {}
    groups = defaultdict(list)
    for row in rows[primary]:
        groups[row["pear_group"]].append(row)
    selections = []
    for group in reversed(GROUPS):
        options = groups[group]
        chosen = []

        def prefer(rule):
            available = [r for r in options if rule(r) and identity(r) not in chosen]
            if not available:
                return
            tasks = {index[primary][x]["task"] for x in chosen}
            best = min(
                available,
                key=lambda r: (
                    r["task"] in tasks,
                    r["physics_message"],
                    not r["confirmed_actions"],
                    identity(r) not in other,
                    identity(r) not in index["E"],
                    r["steps"] > 800,
                    r["steps"] < 125,
                    r["seed"],
                    r["task"],
                    r["layout_id"],
                ),
            )
            chosen.append(identity(best))

        prefer(lambda r: r["success"] and identity(r) in other and not other[identity(r)]["success"])
        if not chosen:
            prefer(lambda r: r["success"])
        prefer(lambda r: not r["success"] and identity(r) in other and other[identity(r)]["success"])
        if not any(not index[primary][key]["success"] for key in chosen):
            prefer(lambda r: not r["success"])
        if group == GROUPS[2]:
            prefer(lambda r: r["success"] and r["confirmed_actions"] > 0)
            if len(chosen) < 3:
                prefer(lambda r: r["success"])
        if group == GROUPS[0] and not any(index[primary][x]["base"] == "align_blocks" for x in chosen):
            prefer(lambda r: r["base"] == "align_blocks")
        for key in chosen:
            for method in ("D", "A", "E"):
                if key in index[method]:
                    selections.append(index[method][key])
    return selections


def timeline(r):
    """Use the logged epoch and lane; no interpolation of missing publications."""
    method = r["method"]
    d = folder(method, r)
    verified = json.loads((d / "verified.json").read_text())
    seg = []
    for work in trials(method, r, verified):
        samples = lines(work / "action.jsonl")
        for sample in samples:
            if sample["epoch"] != r["epoch"] or sample["event"] != "sample":
                continue
            if sample["step"] >= r["steps"]:
                continue
            cond = next(x for x in sample["used"] if x["env_idx"] == r["lane"])
            seg.append(
                dict(
                    step=sample["step"],
                    n=min(50, r["steps"] - sample["step"]),
                    tokens=cond.get("prefix_length"),
                    age=cond.get("age"),
                    end=cond.get("finished", False),
                    obs=cond.get("observation_step"),
                    rid=cond.get("round_id"),
                    trunc=cond.get("truncated", False),
                )
            )
    assert sum(v["n"] for v in seg) == r["steps"]
    return seg


def export_camera(path, dest, frames):
    """Copy the native H.264 bitstream and offer WebM on browsers without an H.264 decoder."""
    h = sha(path)
    folder = CACHE / h
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "camera.mp4"
    if not source.exists() or sha(source) != h:
        shutil.copyfile(path, source)
    inspected = inspect_camera(source)
    assert sha(source) == h and inspected is not None and inspected[0] == frames
    for filename, args in [
        ("camera.jpg", ["-frames:v", "1", "-q:v", "3"]),
        (
            "camera.webm",
            [
                "-an",
                "-c:v",
                "libvpx-vp9",
                "-threads",
                "2",
                "-row-mt",
                "1",
                "-deadline",
                "good",
                "-cpu-used",
                "5",
                "-b:v",
                "0",
                "-crf",
                "34",
            ],
        ),
    ]:
        out = folder / filename
        if not out.exists():
            temp = folder / ("tmp_" + filename)
            subprocess.run(
                [
                    "/usr/bin/ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-y",
                    "-threads",
                    "2",
                    "-i",
                    str(source),
                    *args,
                    str(temp),
                ],
                check=True,
                cwd=folder,
            )
            temp.replace(out)
    for ext in ("mp4", "webm", "jpg"):
        f = folder / ("camera." + ext)
        shutil.copyfile(f, dest.with_suffix("." + ext))
    return h


def clips(rows, site):
    """Export complete three-view clips, native labels and the associated controller trace."""
    out = []
    for i, r in enumerate(pick_cases(rows)):
        d = site / "movies" / f"{i:02d}"
        d.mkdir(parents=True, exist_ok=True)
        video_paths = streams(outputs(r["method"], r)[0].parent, r)
        data = {k: v for k, v in r.items() if k not in ("timing", "noise_key", "epoch", "first_action_sha")}
        data["segments"] = timeline(r)
        hashes = {}
        for camera, path in zip(NATIVE_CAMS, video_paths, strict=True):
            hashes[camera] = export_camera(path, d / camera, r["frames_per_camera"])
        out.append(dict(**data, folder=str(d.relative_to(site)), mp4_sha256=hashes))
        print("clip", i, r["method"], r["key"], r["layout_id"], r["steps"], flush=True)
    return out


def table_data(rows):
    """Place each layout in exactly one stratum before any averaging, including per-seed filters."""
    fields = ("key", "task", "base", "dim", "seed", "public_demo_match", "pear_group")
    split = defaultdict(list)
    board = {}
    for r in planned():
        key = (r["pear_group"], r["key"])
        if key not in board:
            board[key] = {f: r[f] for f in fields} | {"scheduled": 0}
        board[key]["scheduled"] += 1
    for mode, records in rows.items():
        for r in records:
            key = (r["pear_group"], r["key"])
            if key not in board:
                board[key] = {f: r[f] for f in fields} | {"scheduled": 0}
            split[mode, *key].append(r)
    for (mode, g, k), records in split.items():
        val = entry(records)
        board[g, k][mode] = {
            i: val[i]
            for i in (
                "n",
                "successes",
                "score",
                "steps",
                "confirmed_actions",
                "conditioned_actions",
                "empty_chunks",
                "replans",
            )
        }
        board[g, k][mode]["flagged"] = any(r["physics_message"] for r in records)
    return list(board.values())


def data_files(site, results):
    """Export public result values. Private service addresses, hostnames and original log paths are excluded."""
    folder = site / "raw"
    folder.mkdir(exist_ok=True, parents=True)
    entries = []
    for src in [
        PROJ / "config" / "dojo.json",
        PROJ / "config" / "models.json",
        PROJ / "config" / "selection_rule.json",
        PROJ / "config" / "evaluation_plan.json",
        PROJ / "config" / "source_protocol.json",
        PROJ / "config" / "sensitivity.json",
        PROJ / "config/exposure" / "protocol.json",
        PROJ / "config/exposure" / "pickup_align_all.json",
        PROJ / "config/exposure" / "demonstration_map.csv",
        PROJ / "config/exposure" / "public_layout_sha256.json",
        PROJ / "logs/cache_recheck.json",
        PROJ / "logs/pear_alignment.json",
        PROJ / "logs/pear_windows_train.json",
        PROJ / "logs/pear_windows_val.json",
        PROJ / "logs/pear_origin.json",
        PROJ / "logs/validation_probes.csv",
        PROJ / "logs/validation_probes.json",
        PROJ / "logs/deployment_action_check.json",
        ROOT / "deployment.json",
        ROOT / "metrics.jsonl",
        ROOT / "validation.jsonl",
        REPORT / "results.json",
    ]:
        if src.is_file():
            shutil.copyfile(src, folder / src.name)
            entries.append(src.name)
    for name, s in results["strata"].items():
        for mode, v in s["methods"].items():
            if v["n"]:
                source = PROJ / "results" / method_name(mode) / "evidence" / (name + ".csv")
                t = folder / (mode + "_" + source.name)
                shutil.copyfile(source, t)
                entries.append(t.name)
        for ref in s["paired"]:
            source = REPORT / f"{name}_D_vs_{ref}.csv"
            shutil.copyfile(source, folder / source.name)
            entries.append(source.name)
    return entries


def make_site(site, media, only_clips=False):
    """A local folder with embedded data, three independent exposure sections and relative media paths."""
    results = calculate()
    allrows = {m: observed(m) for m in ("A", "D", "E")}
    if media:
        video = clips(allrows, site)
        atomic(site / "raw/video_manifest.json", video)
    else:
        video = load(site / "raw/video_manifest.json") or []
    if only_clips:
        return
    copied = data_files(site, results)
    history = capture()
    atomic(site / "raw" / "run_history.json", history)
    copied.append("run_history.json")
    diagnostic = None
    if "validation_probes.json" in copied:
        diagnostic = audit_probes()
        atomic(site / "raw/validation_probe_intervals.json", diagnostic)
        copied.append("validation_probe_intervals.json")
    for m in allrows:
        assert len(allrows[m]) == results["coverage"][m]["episodes"], "Evidence changed during capture"
    metrics = lines(ROOT / "metrics.jsonl")
    vals = lines(ROOT / "validation.jsonl")
    obj = dict(
        results=results,
        table=table_data(allrows),
        video=video,
        origin=load(PROJ / "logs/pear_origin.json"),
        replay={role: load(PROJ / f"logs/pear_windows_{role}.json") for role in ("train", "val")},
        training=dict(
            history=vals,
            latest=metrics[-1] if metrics else None,
            deployment=load(ROOT / "deployment.json"),
            action_check=load(PROJ / "logs/deployment_action_check.json"),
            probe_intervals=diagnostic,
            probes=load(PROJ / "logs/validation_probes.json"),
        ),
        files=copied,
        cache=load(PROJ / "logs/cache_recheck.json"),
        protocol=load(PROJ / "config/exposure/protocol.json"),
        model=load(PROJ / "config/models.json"),
        timestamp=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (site / "data.js").write_text("window.ASYNC_RESULTS=" + payload + ";\n")
    for name in ("index.html", "style.css", "app.js", "NotoSansSC.woff2", "OFL.txt"):
        if (WEB / name).is_file():
            shutil.copyfile(WEB / name, site / name)
    shutil.copyfile(WEB.parent / "verify_report.py", site / "verify_report.py")
    sums = "".join(
        f"{sha(p)}  {p.relative_to(site).as_posix()}\n"
        for p in sorted(site.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"
    )
    (site / "SHA256SUMS").write_text(sums, encoding="utf-8")
    print("BUILT", site, len(payload), len(video), flush=True)


def archive(site, path):
    """Verify the archive after writing and expose only relative, offline files."""
    assert (site / "index.html").exists()
    subprocess.run(["python", str(site / "verify_report.py")], check=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".building")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(site.rglob("*")):
            if p.is_file():
                kind = (
                    zipfile.ZIP_STORED
                    if p.suffix in (".mp4", ".woff2", ".webm", ".jpg")
                    else zipfile.ZIP_DEFLATED
                )
                z.write(p, p.relative_to(site), compress_type=kind)
    with zipfile.ZipFile(tmp) as z:
        assert "index.html" in z.namelist() and z.testzip() is None
    tmp.replace(path)
    print("PACKED", path.name, path.stat().st_size, sha(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--site", type=Path, default=DEFAULT)
    p.add_argument("--media", action="store_true")
    p.add_argument("--only-clips", action="store_true")
    p.add_argument("--zip", type=Path)
    args = p.parse_args()
    args.site.mkdir(exist_ok=True, parents=True)
    make_site(args.site, args.media, args.only_clips)
    if args.zip:
        archive(args.site, args.zip)
