"""Validate official RoboDojo batch checkpoints before a fresh process resumes after a PhysX crash."""

import hashlib
import json
import re

from runtime import atomic, sha

CRASH = re.compile(
    r"PhysX Internal CUDA error|Error code 700|fail to launch kernel|failed! 700|failed with error 700|cudaErrorIllegalAddress|Cuda context manager error",
    re.I,
)
PHYSX_700 = re.compile(
    r"\[omni\.physx\.plugin\]\s+PhysX error:[^\r\n]*(?:[ !:]700\b|cudaErrorIllegalAddress)", re.I
)
BATCH = re.compile(r"Success nums:\s*(\d+), Fail nums:\s*(\d+), Unstable nums:\s*(\d+)")


def digest_details(details):
    """Return the canonical hash of contiguous native result rows without rounding scores."""
    return hashlib.sha256(
        json.dumps(details, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def committed_window(work, text, manifest, start):
    """Match complete action epochs to the simulator's persisted rows strictly before the crash."""
    crash = CRASH.search(text)
    assert crash is not None, "No PhysX crash signature"
    reports = list(BATCH.finditer(text))
    assert reports and reports[-1].end() < crash.start(), "No clean batch checkpoint"
    assert PHYSX_700.search(text[reports[-1].end() :]) and not (work / "service_failure.jsonl").exists()
    with (work / "control.jsonl").open() as src:
        events = [json.loads(line) for line in src if line.strip()]
    layout = {e["epoch"]: set(e["layout_ids"].values()) for e in events if e["event"] == "start"}
    completed = [e["epoch"] for e in events if e["event"] == "end" and e["finished"]]
    assert len(completed) == len(set(completed)) == len(reports)
    rows = manifest["details"]
    n = len(rows)
    assert n == manifest["success_nums"] + manifest["fail_nums"] > start
    ids = [rows[str(i)]["layout_id"] for i in range(n)]
    assert sorted(set(ids)) == manifest["completed_layout_ids"] and len(set(ids)) == n
    assert not set(ids).intersection(manifest["abandoned_layout_ids"])
    prev = start
    for ep, report in zip(completed, reports, strict=True):
        successes, failures, unstable = map(int, report.groups())
        end = successes + failures
        assert prev < end <= n and set(ids[prev:end]) <= layout[ep]
        assert end - prev + unstable == len(layout[ep])
        assert sum(rows[str(i)]["success"] for i in range(end)) == successes
        prev = end
    assert prev == n
    return text[: reports[-1].end()], completed


def retain_checkpoint(work, native_path, resume_path, prior):
    """Return the number of new, intact batches in an official resume manifest. Never edit that manifest."""
    native = json.loads(native_path.read_text())
    manifest = json.loads(resume_path.read_text())
    launch = json.loads((work / "launch.json").read_text())
    assert (
        manifest["details"] == native["details"]
        and manifest["run_id"] == launch["run_id"] == native_path.parent.name
    )
    assert manifest["save_dir"].endswith("/" + manifest["run_id"])
    assert manifest["config_name"] == "arx_x5" and manifest["policy_name"] == "AsyncRL"
    cmd = launch["cmd"]
    for field, flag in (
        ("task_name", "--task_name"),
        ("config_name", "--env_cfg_type"),
        ("additional_info", "--additional_info"),
        ("eval_seed", "--seed"),
    ):
        assert str(manifest[field]) == cmd[cmd.index(flag) + 1], field
    assert launch["batch_offset"] == sum(
        len(json.loads((w / "restart_proof.json").read_text())["epochs"]) for w in prior
    )
    assert PHYSX_700.search((work / "sim.log").read_text(errors="replace"))
    start = 0
    if prior:
        previous = json.loads((prior[-1] / "restart_proof.json").read_text())
        start = previous["count"]
        check_prefix(previous, native["details"])
        if len(native["details"]) == start:
            for field in (
                "completed_layout_ids",
                "abandoned_layout_ids",
                "success_nums",
                "fail_nums",
                "total_score",
            ):
                assert manifest[field] == previous["saved_manifest"][field], field
            return 0
    text = (work / "sim.log").read_text(errors="replace")
    _, completed = committed_window(work, text, manifest, start)
    atomic(
        work / "restart_proof.json",
        dict(
            saved_manifest=manifest,
            offset=start,
            count=len(native["details"]),
            digest=digest_details(native["details"]),
            epochs=completed,
            native_sha256=sha(native_path),
            resume_sha256=sha(resume_path),
            log_sha256=sha(work / "sim.log"),
        ),
    )
    return len(completed)


def check_prefix(proof, details):
    """Check equality of the preserved native prefix before accepting any additional rows."""
    n = proof["count"]
    assert n <= len(details)
    prefix = {str(i): details[str(i)] for i in range(n)}
    assert prefix == proof["saved_manifest"]["details"] and digest_details(prefix) == proof["digest"]


def verified_log_text(work, text):
    """Use the complete simulator log for normal runs and the authenticated committed interval for retries."""
    path = work / "restart_proof.json"
    if not path.exists():
        return text, None
    proof = json.loads(path.read_text())
    assert proof["log_sha256"] == sha(work / "sim.log")
    manifest = proof["saved_manifest"]
    assert proof["count"] == len(manifest["details"])
    prefix, epochs = committed_window(work, text, manifest, proof["offset"])
    assert proof["epochs"] == epochs
    return prefix, {k: v for k, v in proof.items() if k != "saved_manifest"}
