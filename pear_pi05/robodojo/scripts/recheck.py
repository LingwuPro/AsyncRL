"""Cross-check all signed-off results against the original logs and layout-level PEAR recipe."""

import argparse
import json

from audit_prefix import folder, gather, outputs, verify_case
from entry_prefix import method_name
from runtime import PROJ, cases, sha
from suite_prefix import checkpoint_for


def trials(mode, c, receipt):
    """Match the recorded simulator hashes to the original sequence of trial directories."""
    logdir = PROJ / "logs" / method_name(mode) / c["key"]
    matches = {sha(p): p.parent for p in logdir.glob("trial*/sim.log")}
    return [matches[t["log_sha256"]] for t in receipt["trials"]]


def recheck(mode, require_complete):
    """Read complete native rows and verify all saved control/PEAR evidence per case."""
    _, digest = checkpoint_for(mode)
    count = 0
    for c in cases():
        p = folder(mode, c) / "verified.json"
        if not p.exists():
            continue
        old = json.loads(p.read_text())
        assert old["checkpoint"] == digest and old["method"] == method_name(mode) and old["key"] == c["key"]
        assert sha(outputs(mode, c)[0]) == old["sha256"]
        checked = verify_case(mode, c, trials(mode, c, old), digest)
        assert checked["n"] == old["n"] and checked["layout_ids"] == old["layout_ids"]
        assert set(checked).isdisjoint(("successes", "sr_pct", "score"))
        if "pear_strata" in old:
            assert checked["pear_strata"] == old["pear_strata"]
        count += 1
        print("verified", count, c["key"], checked["n"], flush=True)
    s = gather(mode)
    assert count == s["validated_groups"] and not s["errors"], s["errors"]
    if require_complete:
        assert s["complete"] and not s["partial"]
    for name, entry in s["strata"].items():
        print(name, entry["episode_weighted"])
    print("Rechecked", mode, count, s["validated_episodes"], "complete", s["complete"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("A", "D", "E", "B", "C"), required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    recheck(args.mode, args.require_complete)
