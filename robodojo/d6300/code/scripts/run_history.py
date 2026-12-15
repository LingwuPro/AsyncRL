"""Produce a redacted simulator trial ledger tied to accepted result receipts."""

import argparse
import json
import re
from collections import Counter

from entry_prefix import method_name
from runtime import PROJ, atomic, sha

OUTPUT = PROJ / "reports/robodojo/run_history.json"
CODES = (
    "suite_prefix.py",
    "deploy.py",
    "serve_pear.py",
    "serve_pi05.py",
    "dojo_ipc.py",
    "dojo_pi.py",
    "pear_batch.py",
    "pear_x5.py",
)
FIELDS = (
    "mode",
    "gpus",
    "reasoner_slots",
    "start",
    "checkpoint",
    "base_sha_manifest",
    "denoise_steps",
    "horizon",
    "execute",
    "s2_frozen",
    "revision",
    "max_reasoning_tokens",
    "temperature",
    "top_p",
    "interval",
    "prompt",
    "timing",
    "control_sim_s",
    "batch",
    "official_random_cap",
)


def read(path):
    """One JSON file -> dictionary, or no rows if the method has not started."""
    return json.loads(path.read_text()) if path.is_file() else {}


def signal(text, service):
    """Classify observable log signatures without inferring the root cause."""
    if re.search(r"(?:error code |failed! |error |kernel!! )700\b|cudaErrorIllegalAddress", text, re.I):
        return "CUDA_700"
    if service:
        return "service_interruption"
    if "Could not find node type interface for 'isaacsim.asset.gen.conveyor.IsaacConveyor'" in text:
        return "conveyor_node_missing"
    if "Operation not permitted" in text:
        return "operation_not_permitted"
    if "[Eval] unhandled exception" in text:
        return "evaluation_exception"
    if "fail to launch kernel" in text:
        return "kernel_failure"
    if "No more seeds to run, exiting." in text:
        return "layout_inventory_exhausted"
    return None


def live_method(mode):
    """Collect persisted attempts and map their log hashes to the scored groups only."""
    label = method_name(mode)
    base = PROJ / "results" / label
    logs = PROJ / "logs" / label
    keys = read(base / "evidence/manifest.json").get("groups", {})
    runs = {}
    dispatch = {}
    for path in sorted(logs.glob("run-*/manifest.json")):
        meta = read(path)
        assert meta["mode"] == mode
        run = path.parent.name
        runs[run] = {field: meta[field] for field in FIELDS}
        runs[run]["resume_physx"] = meta.get("resume_physx", False)
        runs[run]["early_long_liquid"] = meta.get("early_long_liquid", False)
        runs[run]["attempts_per_group"] = meta.get("attempts_per_group", 2)
        runs[run]["code_sha256"] = {key: meta["code"][key] for key in CODES}
        for line in (path.parent / "dispatch.jsonl").read_text().splitlines():
            if not line.endswith("}"):
                continue
            event = json.loads(line)
            if event["event"] == "start":
                dispatch[event["key"], event["trial"]] = run
    rows = []
    for log in sorted(logs.glob("s[0-9]*_*/trial*/sim.log")):
        work = log.parent
        name = work.parent.name
        number = int(work.name[5:])
        launched = read(work / "launch.json")
        failed = read(work / "failure.json")
        if not launched or (name not in keys and not failed):
            continue
        assert launched["mode"] == mode
        expected = read(base / name / "verified.json")["trials"] if name in keys else []
        digest = sha(log)
        accepted = any(digest == ref["log_sha256"] for ref in expected)
        run = dispatch.get((name, number))
        if run:
            assert runs[run]["gpus"][str(launched["slot"])] == launched["gpu"]
        rows.append(
            dict(
                key=name,
                trial=number,
                run=run,
                slot=launched["slot"],
                gpu=launched["gpu"],
                offset=launched.get("batch_offset", 0),
                started=launched["start"],
                sim_sha256=digest,
                accepted_log=accepted,
                retained_before_abort=bool(accepted and (work / "restart_proof.json").is_file()),
                initial_trial_restored=bool(
                    accepted and read(work / "restart_proof.json").get("restored_from_trial") == 1
                ),
                returncode=failed.get("returncode"),
                signal=signal(log.read_text(errors="replace"), (work / "service_failure.jsonl").exists()),
                result_group_included=name in keys,
            )
        )
    return dict(runs=runs, attempts=rows)


def verify(data, recorded=False):
    """Match every accepted digest with its official receipt, independently of the ledger labels."""
    for mode in ("D", "A", "E"):
        label = method_name(mode)
        base = PROJ / ("recorded" if recorded else "results") / label
        rows = data[mode]["attempts"]
        refs = read(base / "evidence/manifest.json").get("groups", {})
        assert len({(r["key"], r["trial"]) for r in rows}) == len(rows)
        for r in rows:
            assert r["result_group_included"] == (r["key"] in refs)
        in_report = Counter((r["key"], r["sim_sha256"]) for r in rows if r["accepted_log"])
        expected = Counter(
            (key, t["log_sha256"]) for key in refs for t in read(base / key / "verified.json")["trials"]
        )
        assert in_report == expected
        excluded = [r for r in rows if not r["accepted_log"]]
        print(
            mode,
            len(refs),
            "groups",
            len(in_report),
            "accepted logs",
            len(excluded),
            "unscored logs",
            dict(Counter(r["signal"] or "undetermined" for r in excluded)),
        )


def capture():
    """Return a ledger with no raw command lines, host addresses or device UUIDs."""
    data: dict = {m: live_method(m) for m in ("D", "A", "E")}
    data["notes"] = (
        "One row per persisted attempt for an included group, plus known failed attempts. Only accepted_log digests contribute committed batches. A signal is a log signature, not a diagnosis. Interrupted batches, uncommitted layouts and excluded logs receive no score. Missing run ID denotes a standalone baseline."
    )
    verify(data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recorded", action="store_true")
    if parser.parse_args().recorded:
        verify(read(OUTPUT), True)
    else:
        atomic(OUTPUT, capture())
