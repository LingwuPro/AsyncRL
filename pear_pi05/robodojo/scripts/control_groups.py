"""Additional PEAR controls. Keep the original D traces and checkpoints independent."""
import os
from pathlib import Path

from runtime import PROJ, sha


# One trained condition maps to its native pair file, selection rule and output folder.
def training_method():
    method = os.environ.get("PEAR_TRAIN_GROUP", "D")
    if method not in ("B", "C", "D"):
        raise ValueError(method)
    return method


def config_file(name, method):
    suffix = "" if method == "D" else "_" + method
    return PROJ / "config" / f"{name}{suffix}.json"


def adapter_dir(method):
    return PROJ / "checkpoints" / f"pi05_{method}"


# New training and legacy evaluation never share writable checkpoint folders.
def deployed_dir(method):
    here = adapter_dir(method)
    if method == "D" and not here.exists() and os.environ.get("PEAR_DOJO_D"):
        return Path(os.environ["PEAR_DOJO_D"])
    return here


# A terminal cache event is usable only after a recorded wall-clock observation.
def control_event(index, directory, cache, method):
    kind = {"B": "prefill", "C": "natural"}[method]
    for event in index["snapshots"]:
        if event["kind"] != kind or event["truncated"]:
            continue
        if method == "C" and (not event["finished"] or event["length"] == 0):
            continue
        path = directory / event["file"]
        return dict(kind=kind, k=event["length"], window_valid=event["window_valid"],
                    path=str(path.relative_to(cache)), elapsed=event["available_after"],
                    key=index["cache_key"], sha256=sha(path))
    return None


# Use the last measured time strictly before the action. Never extrapolate a completion.
def available(event, trace, gap):
    return event is not None and any(
        point["age_steps"] < gap and point["wall_seconds"] >= event["elapsed"] for point in trace
    )
