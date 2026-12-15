"""Portable AsyncRL-RoboDojo sources, locked deployment and public result rows. No host credentials or base model weights."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from audit_prefix import outputs
from entry_prefix import method_name
from report_metrics import calculate
from run_history import capture
from runtime import PROJ, atomic, cases, sha

CFG = PROJ / "config"
RUN = PROJ / "checkpoints/pi05_D"


def put(target, relative, src=None):
    """Copy a portable file only, rejecting local paths, addresses and model cache references."""
    path = src if src is not None else PROJ / relative
    assert path.is_file() and not path.is_symlink(), path
    buf = path.read_bytes()
    if path.suffix not in (".npz", ".woff2"):
        pattern = rb"/mnt/[a-z]+|/home/[a-z]+|(?:https?|ws)://(?!127\.0\.0\.1)\d+\.\d+\.\d+\.\d+|GPU-[a-f0-9]{8}-|Authorization:\s*Bearer|BEGIN\s+OPENSSH"
        assert not re.search(pattern, buf), path.name
    dst = target / relative
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(buf)
    dst.chmod(0o755 if path.stat().st_mode & 0o111 else 0o644)


def source_tree(target):
    """Gather the evaluated code, dependency specs and experiment seeds without UUIDs."""
    for p in (PROJ / "scripts").rglob("*"):
        if (
            p.is_file()
            and "__pycache__" not in p.parts
            and (
                p.suffix in (".py", ".sh", ".yml", ".txt", ".woff2", ".js", ".html", ".css")
                or p.name == "ffmpeg"
            )
        ):
            put(target, p.relative_to(PROJ))
    for name in ("README.md", "STATUS.md", "data/selection.json"):
        put(target, name)
    for name in (
        "dojo.json",
        "evaluation_plan.json",
        "extensions.json",
        "localized_pkgs.json",
        "models.json",
        "pairs.json",
        "pear_sources.json",
        "reqisaac.txt",
        "reqsim.txt",
        "reqcuda.txt",
        "selection_rule.json",
        "sensitivity.json",
        "source_protocol.json",
        "timing_traces.json",
        "x5_equivalence.json",
        "host_deps.txt",
    ):
        put(target, "config/" + name)
    for name in (
        "demonstration_map.csv",
        "pickup_align_all.json",
        "planned_layouts.csv",
        "protocol.json",
        "public_layout_sha256.json",
    ):
        put(target, "config/exposure/" + name)
    info = json.loads((CFG / "benchmark.json").read_text())
    info["hardware"] = {}
    atomic(target / "config/benchmark.json", info)
    for name in (
        "check_resume_physx.log",
        "check_resume_physx_v2.log",
        "temporary_restoration_test.log",
        "weight_restore_test.log",
        "texture_storage.log",
        "texture_storage_2.log",
        "cache_recheck.json",
        "pear_alignment.json",
        "pear_windows_train.json",
        "pear_windows_val.json",
        "pear_origin.json",
        "clean_actor.log",
        "ipc_verify.log",
        "D_launch.json",
        "queue0_replay.json",
        "cache_status.json",
    ):
        put(target, "logs/" + name)


def deployment(target):
    """Audit the lock and include both the selected and final adapters for checkpoint verification."""
    lock = json.loads((RUN / "deployment.json").read_text())
    done = json.loads((RUN / "complete.json").read_text())
    check = [lock, dict(ema_file=done["ema_file"], sha256=done["sha256"])]
    for rec in check:
        assert sha(RUN / rec["ema_file"]) == rec["sha256"]
        for f in [RUN / rec["ema_file"], (RUN / rec["ema_file"]).with_suffix(".json")]:
            put(target, f.relative_to(PROJ))
    for name in ("complete.json", "deployment.json", "recipe.json", "metrics.jsonl", "validation.jsonl"):
        put(target, "checkpoints/pi05_D/" + name)
    for name in ("deployment_action_check.json", "validation_probes.csv", "validation_probes.json"):
        put(target, "logs/" + name)
    return lock["sha256"]


def recorded(target, report, digest):
    """Store accepted raw native outputs, audit receipts and per-lane traces outside the live results tree."""
    lookup = {c["key"]: c for c in cases()}
    for m in ("A", "D", "E"):
        stat = report["coverage"][m]
        if stat["groups"] == 0:
            continue
        label = method_name(m)
        root = PROJ / "results" / label
        out = Path("recorded") / label
        evidence = root / "evidence"
        manifest = json.loads((evidence / "manifest.json").read_text())
        assert manifest["episodes"] == stat["episodes"] and len(manifest["groups"]) == stat["groups"]
        put(target, out / "evidence/manifest.json", evidence / "manifest.json")
        for name, meta in manifest["groups"].items():
            path = evidence / (name + ".json")
            assert sha(path) == meta["sha256"]
            receipt = root / name / "verified.json"
            result = outputs(m, lookup[name])[0]
            verified = json.loads(receipt.read_text())
            assert verified["checkpoint"] == ("base" if m == "A" else digest)
            assert verified["sha256"] == sha(result)
            put(target, out / "evidence" / path.name, path)
            put(target, out / name / "native.json", result)
            put(target, out / name / "verified.json", receipt)
        for g in report["strata"]:
            if report["strata"][g]["methods"][m]["n"]:
                put(target, out / "evidence" / (g + ".csv"), evidence / (g + ".csv"))
    for name, section in report["strata"].items():
        for ref in section["paired"]:
            put(target, f"reports/robodojo/{name}_D_vs_{ref}.csv")
    put(target, "reports/robodojo/results.json")
    atomic(target / "reports/robodojo/run_history.json", capture())


def package(out, preview):
    """Round-trip the report in a clean working copy before archiving the relative file tree."""
    report = calculate()
    if not preview:
        assert report["coverage"]["D"]["episodes"] == 6300
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        source_tree(target)
        digest = deployment(target) if not preview or (RUN / "deployment.json").exists() else ""
        recorded(target, report, digest)
        env = os.environ.copy()
        env.update(ASYNC_DOJO_PROJECT=str(target), PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [sys.executable, "scripts/report_metrics.py", "--recorded"], cwd=target, env=env, check=True
        )
        subprocess.run(
            [sys.executable, "scripts/run_history.py", "--recorded"], cwd=target, env=env, check=True
        )
        if digest:
            subprocess.run([sys.executable, "scripts/select_ema.py"], cwd=target, env=env, check=True)

        def names():
            return sorted(p for p in target.rglob("*") if p.is_file() and "recount" not in p.parts)

        (target / "SHA256SUMS").write_text(
            "".join(f"{sha(p)}  {p.relative_to(target).as_posix()}\n" for p in names())
        )
        temp = out.with_suffix(".building")
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
            for p in names():
                z.write(p, p.relative_to(target))
        with zipfile.ZipFile(temp) as z:
            assert z.testzip() is None and "README.md" in z.namelist()
        temp.replace(out)
    print("PASS portable bundle", out.name, out.stat().st_size, sha(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    package(a.output, a.preview)
