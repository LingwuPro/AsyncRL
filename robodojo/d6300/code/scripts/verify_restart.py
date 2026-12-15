"""Exercise real isolated RoboDojo crash evidence on temporary copies, without modifying evaluation results."""

import json
import shutil
import tempfile
from pathlib import Path

from audit_prefix import verify_log
from committed_batches import PHYSX_700, check_prefix, committed_window, retain_checkpoint
from entry_prefix import method_name
from runtime import PROJ, atomic, sha
from suite_prefix import checkpoint_for


def reject(operation):
    """Prove that a specific corrupted record is rejected by the production verifier."""
    try:
        operation()
    except (AssertionError, ValueError, RuntimeError):
        return
    raise AssertionError("Bad recovery state accepted")


def check(mode, key):
    """Use pre-existing, excluded attempts as regression inputs only."""
    label = method_name(mode)
    source = PROJ / "logs" / label / key / "trial1"
    excluded = list((PROJ / "results" / label / "excluded").glob(key + "_01_*"))
    assert len(excluded) == 1
    manifest = next(excluded[0].glob("runtime/eval_result/*/*/*/*/*/_resume_*.json"))
    data = json.loads(manifest.read_text())
    native = manifest.parent / data["run_id"] / "_result.json"
    hashes = [sha(p) for p in (native, manifest, source / "sim.log")]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for f in ("control.jsonl", "sim.log", "action.jsonl", "reasoner.jsonl", "launch.json"):
            if (source / f).is_file():
                shutil.copy2(source / f, work / f)
        k = retain_checkpoint(work, native, manifest, [])
        proof = json.loads((work / "restart_proof.json").read_text())
        assert len(proof["epochs"]) == k > 0
        result = verify_log(work, mode, checkpoint_for(mode)[1])
        assert result["resumed_batches"]["count"] == len(data["details"])
        check_prefix(proof, data["details"])
        edited = json.loads(manifest.read_text())
        edited["details"]["0"]["layout_id"] = -1
        reject(lambda: check_prefix(proof, edited["details"]))
        text = (work / "sim.log").read_text(errors="replace")
        reject(lambda: committed_window(work, "PhysX Internal CUDA error\n" + text, data, 0))
        reject(lambda: committed_window(work, PHYSX_700.sub("Simulation stopped on step 700", text), data, 0))
        edited = json.loads(manifest.read_text())
        edited["eval_seed"] += 1
        atomic(work / "other_seed.json", edited)
        reject(lambda: retain_checkpoint(work, native, work / "other_seed.json", []))
        launch = json.loads((work / "launch.json").read_text())
        launch["batch_offset"] = k
        atomic(work / "launch.json", launch)
        reject(lambda: retain_checkpoint(work, native, manifest, []))
        reject(lambda: verify_log(work, mode, checkpoint_for(mode)[1]))
        print(
            "PASS",
            mode,
            key,
            k,
            "committed batches",
            len(data["details"]),
            "rows. Rejected mismatched layouts, crash order, spurious 700, seed and offset.",
        )
    assert hashes == [sha(p) for p in (native, manifest, source / "sim.log")]


if __name__ == "__main__":
    check("D", "s0_make_toast_random")
    check("D", "s0_store_laptop_and_headphones")
    check("A", "s0_store_laptop_and_headphones")
