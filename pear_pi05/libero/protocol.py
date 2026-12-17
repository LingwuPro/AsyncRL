"""Atomic local IPC with episode isolation and monotonic availability timestamps."""

import fcntl
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Snapshot:
    episode_id: str
    round_id: int
    snapshot_id: int
    model_id: str
    model_revision: str
    prompt_version: str
    observation_step: int
    observation_sim_time: float
    observation_wall_time: float
    publish_wall_time: float
    prefix_length: int
    layer_id: int
    reasoning_finished: bool
    truncated: bool
    kind: str
    hidden: np.ndarray
    attention_mask: np.ndarray
    token_ids: np.ndarray

    # Snapshot [W,D] -> metadata scalars, excluding tensor payloads.
    def metadata(self) -> dict[str, Any]:
        values = asdict(self)
        for key in ("hidden", "attention_mask", "token_ids"):
            del values[key]
        return values


# Path and named arrays -> one atomically replaced NPZ; readers never see partial writes.
def atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    with path.with_suffix(path.suffix + ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        os.replace(temporary, path)


# NPZ path -> owned arrays; read lock prevents unlink of open files on BeeGFS/FUSE.
def read_npz(path: Path) -> dict[str, np.ndarray]:
    with path.with_suffix(path.suffix + ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        with np.load(path, allow_pickle=False) as data:
            return {name: data[name].copy() for name in data.files}


# Snapshot [W,D] -> lossless float32 storage of the original BF16 values.
def write_snapshot(path: Path, snapshot: Snapshot) -> None:
    atomic_npz(
        path,
        metadata=json.dumps(snapshot.metadata()),
        hidden=snapshot.hidden,
        attention_mask=snapshot.attention_mask,
        token_ids=snapshot.token_ids,
    )


# NPZ path -> immutable snapshot metadata and owned arrays [W,D], [W], [W].
def read_snapshot(path: Path) -> Snapshot:
    data = read_npz(path)
    return Snapshot(
        **json.loads(str(data["metadata"])), hidden=data["hidden"],
        attention_mask=data["attention_mask"], token_ids=data["token_ids"],
    )


class SnapshotReader:
    # Latest snapshot file -> per-episode monotonic reader state.
    def __init__(self, path: Path):
        self.path = path
        self.episode_id = ""
        self.latest: Snapshot | None = None
        self.discarded = 0

    # Episode scalar -> clear retained snapshots and ordering state.
    def reset(self, episode_id: str) -> None:
        self.episode_id = episode_id
        self.latest = None
        self.discarded = 0

    # Current monotonic time -> latest valid snapshot, retaining the previous round if needed.
    def poll(self, now: float | None = None) -> Snapshot | None:
        now = time.monotonic() if now is None else now
        try:
            candidate = read_snapshot(self.path)
        except FileNotFoundError:
            return self.latest
        previous_key = (-1, -1) if self.latest is None else (self.latest.round_id, self.latest.snapshot_id)
        candidate_key = (candidate.round_id, candidate.snapshot_id)
        if (
            candidate.episode_id != self.episode_id
            or candidate.publish_wall_time > now
            or candidate.observation_wall_time > candidate.publish_wall_time
            or candidate_key < previous_key
        ):
            self.discarded += 1
            return self.latest
        self.latest = candidate
        return candidate


# Published snapshots and target time -> newest causally available prefix, or empty condition.
def select_available(snapshots: list[Snapshot], elapsed: float, condition: str) -> Snapshot | None:
    if condition == "A":
        return None
    valid = [
        item for item in snapshots
        if item.publish_wall_time - item.observation_wall_time <= elapsed
        and (
            (condition == "B" and item.kind == "prefill")
            or (condition in ("C", "E") and item.reasoning_finished and not item.truncated)
            or (condition == "D" and item.kind == "reasoning")
        )
    ]
    return max(valid, key=lambda item: item.publish_wall_time) if valid else None
