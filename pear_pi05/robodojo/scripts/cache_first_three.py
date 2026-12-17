"""Measured, revision-bound D snapshots on training/held-out demonstration anchors."""

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from pear_batch import CFG, Reasoner, W, read_row
from runtime import PROJ, RAM, atomic, sha

ROOT = PROJ / "cache/observations"
CACHE = PROJ / "cache/pear"
PLAN = json.loads((PROJ / "data/selection.json").read_text())
META = dict(
    model=CFG["pear_repo"],
    revision=CFG["pear_revision"],
    dataset=PLAN["revision"],
    prompt="P0_pear_X5_xhigh_target_gap_v2",
    hidden_window=W,
    dim=5120,
    layer=-1,
    prec="bfloat16_bits",
    render="RGB_3x480x640_HF_processor",
    prompt_sha256={
        k: sha(PROJ / "config/pear" / k) for k in ("controller.py", "system_prompt.md", "environment_prompt.md")
    },
    processor=sha(RAM / "pear/processor_config.json"),
    x5=sha(Path(__file__).parent / "pear_x5.py"),
    lengths=[16, 64, 256, 512, 1024, 2048, 4096],
    additional_online_interval=CFG["publish_interval"],
    max_tokens=CFG["max_reasoning_tokens"],
    temperature=CFG["generation_temperature"],
    top_p=CFG["generation_top_p"],
)


def anchor_steps(ep):
    n = ep["length"] - 50
    return [0] + [s for s in [50 * (n // 100)] if s >= 100 and n - s >= 75]


def planned(per_task=4):
    groups = defaultdict(list)
    for ep in PLAN["episodes"]:
        groups[ep["task_index"]].append(ep)
    return [
        f"ep{ep['episode']:04d}_f{t:04d}"
        for g in groups.values()
        for ep in g[:per_task]
        for t in anchor_steps(ep)
    ]


def available():
    files = set(p.stem for p in ROOT.glob("*.npz"))
    return [k for k in planned() if k in files]


def warm(r, rows):
    s = r.prefill(rows, 7)
    for j in range(2):
        s.step()
    torch.cuda.synchronize()
    print("warm", len(rows), s.prefill_size, s.prefill_seconds, torch.cuda.max_memory_allocated(), flush=True)


def save_arrays(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def batch(r, keys, seed):
    rows = [read_row(ROOT / f"{k}.npz") for k in keys]
    for row in rows:
        assert str(row["source_revision"]) == META["dataset"]
    meta = []
    for i, (k, row) in enumerate(zip(keys, rows)):
        (CACHE / k).mkdir(parents=True, exist_ok=True)
        o = dict(
            name=k,
            split=str(row["split"]),
            episode=int(row["episode"]),
            step=int(row["step"]),
            seed=seed,
            batch_keys=keys,
            row=i,
            stream="xhigh",
            **META,
        )
        dig = hashlib.sha256(json.dumps(o, sort_keys=True).encode())
        for key in ("images", "state", "instruction"):
            dig.update(row[key].tobytes())
        meta.append(dict(**o, cache_key=dig.hexdigest(), snapshots=[]))
    t = time.monotonic()
    s = r.prefill(rows, seed)
    available_after = time.monotonic() - t

    def publish(i, kind, done, when):
        now = time.monotonic()
        k = keys[i]
        if kind == "prefill":
            arr = dict(
                hidden=s.prefill_hidden[i].view(torch.uint16).cpu().numpy(),
                token_ids=s.ids[i, -W:].cpu().numpy(),
                attention_mask=np.ones(W, bool),
            )
        else:
            arr = s.window(i)
        ready = when + time.monotonic() - now
        f = kind + ".npz"
        save_arrays(CACHE / k / f, **arr)
        obj = meta[i]
        obj["prompt_tokens"] = s.prefill_size
        obj["snapshots"].append(
            dict(
                file=f,
                available_after=ready,
                kind=kind,
                length=len(s.tokens[i]),
                finished=done,
                truncated=kind == "truncated",
                window_valid=int(arr["attention_mask"].sum()),
            )
        )
        if done or kind == "truncated":
            obj["consumed_tokens"] = s.tokens[i]
            obj["reasoning_positions"] = s.positions[i]
            obj["peak_bytes"] = torch.cuda.max_memory_allocated()
        atomic(CACHE / k / "index.json", obj)

    for i in range(len(rows)):
        publish(i, "prefill", False, available_after)
    print("prefill", keys, s.prefill_size, available_after, torch.cuda.max_memory_allocated(), flush=True)
    # Subtract logging I/O between snapshots, including the raw prefill dump.
    previous = time.monotonic()
    for j in range(CFG["max_reasoning_tokens"]):
        ended = s.step()
        cand = [
            i
            for i in range(len(keys))
            if not s.done[i]
            and len(s.tokens[i]) in (16, 64, 256, 512, 1024, 2048, 4096)
            and s.positions[i][-1] == j
        ]
        if ended or cand or (j + 1) % 512 == 0:
            torch.cuda.synchronize()
            available_after += time.monotonic() - previous
            for i in cand:
                publish(i, f"prefix_{len(s.tokens[i])}", False, available_after)
            for i in ended:
                publish(i, "natural", True, available_after)
            print(
                "step",
                j + 1,
                round(available_after, 3),
                len(cand),
                "natural",
                [(keys[i], len(s.tokens[i])) for i in ended],
                flush=True,
            )
            previous = time.monotonic()
        if all(s.done):
            break
    else:
        torch.cuda.synchronize()
        for i in range(len(keys)):
            if not s.done[i]:
                publish(i, "truncated", False, available_after + time.monotonic() - previous)
    print("batch done", keys, "seconds", time.monotonic() - t, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument("--ready", action="store_true")
    p.add_argument("--per-task", type=int, default=4)
    args = p.parse_args()
    keys = planned(args.per_task)
    starts = [i for i in range(0, len(keys), args.batch) if i // args.batch % args.ranks == args.rank]
    r = None
    warmed = set()
    for i in starts:
        subset = keys[i : i + args.batch]

        def complete(k):
            idx = CACHE / k / "index.json"
            if not idx.exists():
                return False
            o = json.loads(idx.read_text())
            return all(o.get(k) == v for k, v in META.items()) and o["snapshots"][-1]["finished"]

        if all(complete(k) for k in subset):
            continue
        while not all((ROOT / f"{k}.npz").exists() for k in subset):
            if args.ready:
                break
            time.sleep(10)
        else:
            if r is None:
                r = Reasoner()
            if len(subset) not in warmed:
                warm(r, [read_row(ROOT / f"{k}.npz") for k in subset])
                warmed.add(len(subset))
            batch(r, subset, 7 + i)
