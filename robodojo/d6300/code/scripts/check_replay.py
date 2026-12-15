"""Compare cached PEAR windows to causal teacher-forced consumption of the exact generated IDs."""

import argparse
import json

import numpy as np
import torch

from pear_batch import CFG, W, Reasoner, read_row
from runtime import PROJ, atomic, sha

CACHE = PROJ / "cache/pear"
OBS = PROJ / "cache/observations"
LAST = 1024
N = LAST + 32


def score(x, y):
    """Two float tensors [anchors,positions,hidden] -> per-token cosine and global relative error."""
    similarity = torch.nn.functional.cosine_similarity(x, y, dim=-1)
    return dict(
        count=similarity.numel(),
        min_location=[int(x) for x in np.unravel_index(int(similarity.argmin()), tuple(similarity.shape))],
        below_095=int((similarity < 0.95).sum()),
        p01=float(similarity.quantile(0.01)),
        mean_cos=float(similarity.mean()),
        min_cos=float(similarity.min()),
        relative_l2=float(torch.linalg.norm(x - y) / torch.linalg.norm(x)),
    )


def select(split):
    """Take the first ten completed anchors with a complete contiguous 1,056-token record for each split."""
    status = json.loads((PROJ / "logs/cache_status.json").read_text())["anchors"]
    chosen = []
    for key, r in status.items():
        if not r["natural"] or r["k"] < N:
            continue
        item = json.loads((CACHE / key / "index.json").read_text())
        assert item["revision"] == CFG["pear_revision"] and item["cache_key"] == r["cache_key"]
        if item["split"] != split:
            continue
        assert item["reasoning_positions"][:N] == list(range(N))
        chosen.append((key, item["consumed_tokens"][:N]))
        if len(chosen) == 10:
            break
    assert chosen
    return chosen


@torch.inference_mode()
def validate(split):
    """Replay the same observations and generated IDs with extra and substituted future tokens."""
    chosen = select(split)
    rows = [read_row(OBS / (key + ".npz")) for key, _ in chosen]
    tokens = np.array([t for _, t in chosen], np.int64)
    policy = Reasoner()
    assert not policy.model.training and not any(p.requires_grad for p in policy.model.parameters())
    full = policy.replay(rows, tokens)
    shortened = policy.replay(rows, tokens[:, :LAST])
    future = tokens.copy()
    future[:, 256:] = np.roll(future[:, 256:], 1, axis=0)
    assert np.any(future[:, 256:] != tokens[:, 256:])
    changed = policy.replay(rows, future)
    assert full.shape == (len(chosen), N, 5120)
    out = dict(
        revision=CFG["pear_revision"],
        split=split,
        keys=[k for k, _ in chosen],
        subset="naturally completed anchors with at least 1056 contiguous consumed IDs",
        windows={},
        append_future=score(shortened, full[:, :LAST]),
        swap_future=score(full[:, :256], changed[:, :256]),
    )
    forced = torch.as_tensor(tokens, device="cuda")
    incremental = policy.prefill(rows, 7)

    # Reconsume the recorded IDs with the deployment hybrid cache. Bypass sampling in this diagnostic only.
    def next_token():
        j = len(incremental.raw)
        return forced[:, j : j + 1]

    setattr(incremental, "select", next_token)
    for k in (16, 64, 256, 512, LAST):
        while len(incremental.raw) < k:
            incremental.step()
            assert not any(incremental.done)
        assert np.array_equal(np.array(incremental.tokens), tokens[:, :k])
        n = min(W, k)
        bank = []
        inputs = []
        for j, (key, _) in enumerate(chosen):
            source = CACHE / key / f"prefix_{k}.npz"
            inputs.append(sha(source))
            with np.load(source, allow_pickle=False) as a:
                mask = a["attention_mask"]
                assert mask.sum() == n and np.array_equal(a["token_ids"][mask], tokens[j, k - n : k])
                assert np.all(a["hidden"][~mask] == 0)
                bank.append(a["hidden"][mask])
        recorded = torch.from_numpy(np.stack(bank)).view(torch.bfloat16).to("cuda").float()
        assert recorded.shape == (len(chosen), n, 5120)
        sequential = torch.stack([torch.stack(list(h)) for h in incremental.hidden]).float()
        assert sequential.shape == recorded.shape
        correct = score(full[:, k - n : k], recorded)
        before = score(full[:, k - n : k - 1], recorded[:, 1:])
        after = score(full[:, k - n + 2 : k + 1], recorded[:, 1:])
        same_span = score(full[:, k - n + 1 : k], recorded[:, 1:])
        out["windows"][str(k)] = dict(
            valid=n,
            correct=correct,
            step_vs_cached=score(sequential, recorded),
            step_vs_replay=score(sequential, full[:, k - n : k]),
            minus_one=before,
            plus_one=after,
            aligned_common=same_span,
            snapshot_sha256=inputs,
        )
        print(
            "k",
            k,
            "cos",
            correct["mean_cos"],
            "min",
            correct["min_cos"],
            "step-v-cache min",
            out["windows"][str(k)]["step_vs_cached"]["min_cos"],
            "shifted",
            before["mean_cos"],
            after["mean_cos"],
            flush=True,
        )
    out["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    out["passed"] = all(
        x["correct"]["mean_cos"] > 0.99
        and x["step_vs_cached"]["mean_cos"] > 0.99
        and x["aligned_common"]["mean_cos"] > max(x["minus_one"]["mean_cos"], x["plus_one"]["mean_cos"])
        for x in out["windows"].values()
    ) and all(out[k]["min_cos"] > 0.995 for k in ("append_future", "swap_future"))
    atomic(PROJ / f"logs/pear_windows_{split}.json", out)
    print("future", out["append_future"], out["swap_future"], flush=True)
    assert out["passed"]
    print("PASS", split, len(chosen), "anchors, five prefix lengths each")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("train", "val"), required=True)
    validate(p.parse_args().split)
