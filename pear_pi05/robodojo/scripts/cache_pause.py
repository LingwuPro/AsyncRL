"""Suspend an in-flight, causal decode with all hybrid states and its CUDA RNG."""

import json
import os

import torch

from pear_batch import Batch
from runtime import PROJ, atomic, sha

PAUSED = PROJ / "cache" / "inflight"
FORMAT = 1


def pause_file(keys):
    return PAUSED / (keys[0] + ".pt")


def write_pause(keys, state, indices, meta, elapsed):
    """Save non-model GPU tensors, positions, dim maps and the exact per-batch RNG state."""
    path = pause_file(keys)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    values = {k: v for k, v in vars(state).items() if k not in ("r", "gen")}
    payload = dict(
        format=FORMAT,
        live=indices,
        meta=meta,
        batch=values,
        duration=elapsed,
        rng=state.gen.get_state(),
        keys=keys,
    )
    torch.save(payload, temporary)
    record = dict(
        keys=keys,
        step=len(state.raw),
        bytes=temporary.stat().st_size,
        active=len(indices),
        sha256=sha(temporary),
        cache_keys=[s["cache_key"] for s in meta],
    )
    os.replace(temporary, path)
    atomic(path.with_suffix(".json"), record)
    print("suspended", keys[0], record["step"], record["active"], record["bytes"], flush=True)
    return path


def read_pause(keys, expected, r):
    """Reload only locally produced states for the exact selected source images and revisions."""
    path = pause_file(keys)
    record = json.loads(path.with_suffix(".json").read_text())
    assert record["keys"] == keys and record["cache_keys"] == [m["cache_key"] for m in expected]
    assert path.stat().st_size == record["bytes"] and sha(path) == record["sha256"]
    with torch.inference_mode():
        payload = torch.load(path, weights_only=False)
        assert payload["format"] == FORMAT and payload["keys"] == keys
        state = Batch.__new__(Batch)
        vars(state).update(payload["batch"])
        state.r = r
        state.gen = torch.Generator(device="cuda")
        state.gen.set_state(payload["rng"])
        assert len(state.raw) == record["step"] and state.n == record["active"]
        assert len(payload["live"]) == state.n
        assert state.kw["past_key_values"].get_seq_length() == state.ids.shape[1]
    print("resumed", keys[0], record["step"], state.n, flush=True)
    return state, payload["live"], payload["meta"], payload["duration"]


def clear_pause(keys):
    path = pause_file(keys)
    path.with_suffix(".json").unlink(missing_ok=True)
    path.unlink(missing_ok=True)
