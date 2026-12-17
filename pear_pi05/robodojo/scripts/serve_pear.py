"""Continuous independent PEAR inference on a set of active RoboDojo environment batches."""

import argparse
import json
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from dojo_ipc import Inbox, fingerprint, log
from entry_prefix import inbox
from pear_batch import CFG, Batch, Reasoner, W


@dataclass
class Group:
    batch: Batch
    indices: list
    meta: dict
    path: Path
    turns: int = 0

    @torch.inference_mode()
    def keep(self, keep):
        b = self.batch
        if len(keep) == b.n:
            return
        assert keep
        idx = torch.tensor(keep, device="cuda")
        b.kw["past_key_values"].reorder_cache(idx)
        for key, x in list(b.kw.items()):
            if not isinstance(x, torch.Tensor):
                continue
            if key == "image_grid_thw":
                b.kw[key] = x.reshape(b.n, -1, x.shape[-1])[idx].reshape(-1, x.shape[-1])
                continue
            axis = 1 if key == "position_ids" and x.ndim == 3 else 0
            assert x.shape[axis] == b.n, (key, x.shape, b.n)
            b.kw[key] = x.index_select(axis, idx)
        if b.rope is not None:
            b.rope = b.rope.index_select(0, idx)
        for key in ("ids", "logits", "prefill_hidden"):
            setattr(b, key, getattr(b, key).index_select(0, idx))
        for key in ("tokens", "hidden", "positions", "done"):
            setattr(b, key, [getattr(b, key)[k] for k in keep])
        self.indices = [self.indices[k] for k in keep]
        b.n = len(keep)
        b.r.model.base_model.rope_deltas = None


class Stream:
    def __init__(self, r, slot, mode, shadow):
        self.r = r
        self.box = Inbox(inbox(slot))
        self.slot = slot
        self.mode = mode
        self.epoch = None
        self.groups = []
        self.rounds = defaultdict(int)
        self.shadow = shadow

    def log_event(self, path, event, **kwargs):
        log(path, event=event, slot=self.slot, wall=time.monotonic(), **kwargs)

    def refresh(self):
        m = self.box.peek()
        if self.epoch != m.get("epoch"):
            for g in self.groups:
                self.log_event(g.path, "reset_drop", **g.meta, remaining=g.indices)
            self.epoch = m.get("epoch")
            self.groups = []
            self.rounds.clear()
        if not self.epoch:
            return None
        for g in self.groups.copy():
            keep = [j for j, i in enumerate(g.indices) if i in m["ids"]]
            if not keep:
                self.groups.remove(g)
            elif len(keep) != len(g.indices):
                g.keep(keep)
        return m

    def prefill(self, m, new):
        rows = self.box.read(m)
        if rows is None:
            return
        setup = json.loads((self.box.root / "run.json").read_text())
        if setup["case"] != m["case"]:
            return
        path = Path(setup["log"]) / ("shadow.jsonl" if self.shadow else "reasoner.jsonl")
        eligible = [k for k, i in enumerate(m["ids"]) if i in new]
        ids = [m["ids"][k] for k in eligible]
        if not ids:
            return
        rounds = max(self.rounds[i] for i in ids)
        seed = CFG["generation_seed"] + setup["seed"] * 1000003 + rounds * 1009 + min(ids)
        meta = dict(
            epoch=m["epoch"],
            method=self.mode,
            round_id=rounds,
            sampling_seed=seed,
            observation_step=m["step"],
            observation_wall=m["wall"],
            observation_sim_time=m["step"] / 25.0,
            model_id=CFG["pear_repo"],
            revision=CFG["pear_revision"],
            prompt="P0_pear_X5_xhigh_target_gap_v2",
            layer=-1,
        )
        self.log_event(path, "begin", **meta, ids=ids, queue_seconds=time.monotonic() - m["wall"])
        b = self.r.prefill([rows[j] for j in eligible], seed)
        group = Group(b, ids, meta, path)
        self.log_event(
            path, "prefill", **meta, ids=ids, prefill=b.prefill_seconds, prompt_length=b.prefill_size
        )
        self.groups.append(group)
        for i in ids:
            self.rounds[i] = rounds + 1
        if self.mode == "B":
            for j in range(b.n):
                self.publish(group, j, False, False, True)
            self.groups.remove(group)

    def publish(self, g, j, finished, truncated, prefill=False):
        b = g.batch
        i = g.indices[j]
        n = len(b.tokens[j])
        if prefill:
            arr = dict(
                hidden=b.prefill_hidden[j].view(torch.uint16).cpu().numpy(),
                token_ids=b.ids[j, -W:].cpu().numpy(),
                attention_mask=np.ones(W, bool),
            )
        else:
            arr = b.window(j)
        seq = 2 * (n // CFG["publish_interval"]) + int(finished or truncated)
        meta = dict(
            **g.meta,
            env_idx=i,
            snapshot_id=seq,
            payload_sha256=fingerprint(arr["hidden"], arr["attention_mask"], arr["token_ids"]),
            prefix_length=n,
            finished=finished,
            truncated=truncated,
            kind="prefill" if prefill else "reasoning",
        )
        now = self.box.peek()
        age = now.get("step", -1) - meta["observation_step"] if now.get("epoch") == meta["epoch"] else None
        eligible = (prefill or n > 0) and (self.mode not in ("C", "E") or finished)
        published = False
        if eligible:
            published = self.box.publish(meta, arr["hidden"], arr["attention_mask"], arr["token_ids"])
        self.log_event(
            g.path,
            "snapshot",
            **meta,
            published=published,
            age_steps=age,
            wall_age=time.monotonic() - meta["observation_wall"],
        )

    def decode(self, g):
        b = g.batch
        for offset in range(CFG["publish_interval"]):
            ended = b.step()
            if (
                not ended
                and offset + 1 < CFG["publish_interval"]
                and not any(len(x) % CFG["publish_interval"] == 0 for x in b.tokens)
            ):
                continue
            now = self.box.peek()
            if now.get("epoch") != g.meta["epoch"]:
                return
            live = []
            for j, i in enumerate(g.indices):
                if i not in now["ids"]:
                    continue
                trunc = not b.done[j] and len(b.raw) >= CFG["max_reasoning_tokens"]
                if (
                    b.done[j]
                    or trunc
                    or (
                        len(b.tokens[j]) > 0
                        and len(b.tokens[j]) % CFG["publish_interval"] == 0
                        and b.positions[j][-1] == len(b.raw) - 1
                    )
                ):
                    self.publish(g, j, b.done[j], trunc)
                if not b.done[j] and not trunc:
                    live.append(j)
            if not live:
                self.groups.remove(g)
                return
            if len(live) < b.n:
                g.keep(live)
        g.turns += 1

    def tick(self):
        m = self.refresh()
        if not m:
            return False
        busy = {i for g in self.groups for i in g.indices}
        new = set(m["ids"]) - busy
        if new:
            self.prefill(m, new)
            if self.mode == "B":
                return True
        if not self.groups:
            return True
        # Round-robin among partial completions. Each group uses its own hybrid cache and RoPE state.
        g = self.groups[0]
        self.decode(g)
        if self.groups and self.groups[0] is g:
            self.groups.append(self.groups.pop(0))
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slots", type=int, nargs="+", required=True)
    p.add_argument("--mode", choices=["D", "E", "B", "C"], default="D")
    p.add_argument("--shadow", action="store_true")
    args = p.parse_args()
    r = Reasoner()
    streams = [Stream(r, i, args.mode, args.shadow) for i in args.slots]
    last = time.monotonic()
    print("READY reasoner", args.slots, args.mode, "shadow", args.shadow, flush=True)
    while True:
        active = False
        for s in streams:
            try:
                active = s.tick() or active
            except torch.cuda.OutOfMemoryError:
                # No smaller budget, quantization, or fabricated completion. Fail loudly for reshard/retry.
                print("OOM", s.slot, torch.cuda.memory_summary(), flush=True)
                raise
            except Exception:
                print("Error in slot", s.slot, flush=True)
                traceback.print_exc()
                raise
        if not active:
            time.sleep(0.05)
        if time.monotonic() - last >= 60:
            print(
                "heartbeat",
                time.time(),
                torch.cuda.memory_allocated(),
                [(s.slot, len(s.groups), sum(g.batch.n for g in s.groups)) for s in streams],
                flush=True,
            )
            last = time.monotonic()


if __name__ == "__main__":
    main()
