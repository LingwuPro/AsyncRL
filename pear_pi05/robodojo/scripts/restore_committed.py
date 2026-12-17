"""Inspect or stage complete native batches from the first attempt of a failed RoboDojo group."""

import argparse
import fcntl
import json
import shutil
import tempfile
from pathlib import Path

from audit import check_videos, rows
from audit_prefix import BASE_INFO, folder, outputs, verify_log
from committed_batches import retain_checkpoint
from entry_prefix import method_name
from runtime import PROJ, atomic, cases, sha
from suite_prefix import checkpoint_for


def copy_identical(src, dst):
    """Keep the isolated native files intact and assert byte identity of the new inputs."""
    assert src.is_file() and not src.is_symlink() and not dst.exists()
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    digest = sha(src)
    assert digest == sha(dst)
    return digest


def prepare(mode, c, install):
    """Only trial 1 is eligible. Never join two failed attempts or substitute an episode by outcome."""
    key = c["key"]
    destination = folder(mode, c)
    assert not destination.exists() and not destination.is_symlink(), key
    (original,) = (destination.parent / "excluded").glob(key + "_01_*")
    group = PROJ / "logs" / method_name(mode) / key
    source = group / "trial1"
    assert (source / "failure.json").is_file() and not (source / "service_failure.jsonl").exists()
    assert not list(group.glob("trial*/keep.json"))
    future, other = outputs(mode, c)
    native = original / future.relative_to(destination)
    manifest = original / other.relative_to(destination)
    raw = json.loads(native.read_text())
    recs = rows(c, raw, BASE_INFO["layout"][key]["available"])
    assert 0 < len(recs) < c["episodes"]
    n = check_videos(native, recs, complete=True)
    persisted = json.loads(manifest.read_text())
    assert persisted["save_dir"] == future.parent.relative_to(destination / "runtime").as_posix()
    assert persisted["task_name"] == c["task"] and persisted["eval_seed"] == c["seed"]
    assert not persisted["abandoned_layout_ids"] and not persisted["unstable_nums"]
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        for name in ("sim.log", "launch.json", "action.jsonl", "control.jsonl", "reasoner.jsonl"):
            if (source / name).exists():
                copy_identical(source / name, tmp / name)
        count = retain_checkpoint(tmp, native, manifest, [])
        checkpoint = checkpoint_for(mode)[1]
        evidence = verify_log(tmp, mode, checkpoint)
        assert evidence["resumed_batches"]["count"] == len(recs) and evidence["usage"][
            "episodes_attempted"
        ] == len(recs)
        proof = json.loads((tmp / "restart_proof.json").read_text())
        proof["restored_from_trial"] = 1
        if install:
            assert not (source / "restart_proof.json").exists()
            with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".prepare_") as stage:
                root = Path(stage) / key
                staged = root / future.relative_to(destination)
                assert copy_identical(native, staged) == proof["native_sha256"]
                assert (
                    copy_identical(manifest, root / other.relative_to(destination)) == proof["resume_sha256"]
                )
                proof["initial_videos"] = {
                    v.name: copy_identical(v, staged.parent / v.name)
                    for v in sorted(native.parent.glob("*.mp4"))
                }
                assert check_videos(staged, recs, complete=True) == n
                assert not destination.exists()
                atomic(source / "restart_proof.json", proof)
                atomic(source / "keep.json", dict(keep=True, first_attempt_only=True))
                root.rename(destination)
        print(
            "STAGED" if install else "ELIGIBLE",
            mode,
            key,
            count,
            "batches",
            len(recs),
            "rows",
            n,
            "video bytes",
            proof["digest"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["D", "A", "E", "B", "C"], required=True)
    parser.add_argument(
        "--install", action="store_true", help="Stage the verified native checkpoint with an idle suite."
    )
    parser.add_argument("--keys", nargs="+", required=True)
    a = parser.parse_args()
    all_tasks = {c["key"]: c for c in cases()}
    assert len(set(a.keys)) == len(a.keys) and set(a.keys) <= all_tasks.keys()
    with (PROJ / "results" / method_name(a.mode) / "suite.lock").open("a") as lock:
        if a.install:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for key in a.keys:
            prepare(a.mode, all_tasks[key], a.install)
