"""Frozen, BF16, X5 observation-only PEAR. Last hidden AFTER consuming each reasoning token."""

import json
import time
from collections import deque

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available

from pear_x5 import conversation
from runtime import PROJ, RAM

CFG = json.loads((PROJ / "config/dojo.json").read_text())
W = CFG["hidden_window"]


class Reasoner:
    def __init__(self):
        assert is_fast_path_available
        t = time.monotonic()
        modeldir = RAM / "pear"
        self.proc = AutoProcessor.from_pretrained(modeldir, local_files_only=True)
        self.proc.tokenizer.padding_side = "left"
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                modeldir,
                dtype=torch.bfloat16,
                device_map="cuda:0",
                local_files_only=True,
                attn_implementation="sdpa",
            )
            .eval()
            .requires_grad_(False)
        )
        assert not any(p.requires_grad for p in self.model.parameters())
        self.stop = set(self.model.generation_config.eos_token_id) | {
            self.proc.tokenizer.convert_tokens_to_ids("</think>")
        }
        self.start = self.proc.tokenizer.convert_tokens_to_ids("<think>")
        self.pad = int(self.proc.tokenizer.pad_token_id)
        self.dim = self.model.config.text_config.hidden_size
        assert self.dim == CFG["hidden_size"] == 5120
        print("Loaded", self.model.__class__.__name__, time.monotonic() - t, "seconds", self.dim, flush=True)

    def prepare(self, rows):
        # Do not pass demonstration actions or future observations to the reasoner.
        msgs = [conversation(o["images"], o["state"], o["instruction"]) for o in rows]
        inputs = self.proc.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")
        return dict(inputs)

    @torch.inference_mode()
    def prefill(self, rows, seed):
        t0 = time.monotonic()
        kw = self.prepare(rows)
        model = self.model
        model.base_model.rope_deltas = None
        ids = kw.pop("input_ids")
        kw["use_cache"] = True
        kw["position_ids"] = model._prepare_position_ids_for_generation(ids, kw)
        out = model.base_model(input_ids=ids, **kw, return_dict=True)
        last = out.last_hidden_state[:, -W:].contiguous().clone()
        logits = model.lm_head(last[:, -1])
        kw = model._update_model_kwargs_for_generation(out, kw, is_encoder_decoder=False)
        kw.pop("pixel_values", None)
        state = Batch(self, ids, kw, logits, model.base_model.rope_deltas, seed)
        torch.cuda.synchronize()
        state.prefill_seconds = time.monotonic() - t0
        state.prefill_hidden = last
        return state

    @torch.inference_mode()
    def replay(self, rows, extra):
        model = self.model
        model.base_model.rope_deltas = None
        kw = self.prepare(rows)
        ids = kw.pop("input_ids")
        more = torch.as_tensor(extra, device="cuda")
        ids = torch.cat([ids, more], 1)
        for key in ["attention_mask", "mm_token_type_ids", "token_type_ids"]:
            if key in kw:
                kw[key] = torch.cat((kw[key], torch.full_like(more, 1 if key == "attention_mask" else 0)), 1)
        kw["position_ids"] = model._prepare_position_ids_for_generation(ids, kw)
        out = model.base_model(input_ids=ids, use_cache=False, return_dict=True, **kw)
        return out.last_hidden_state[:, -more.shape[1] :].float().contiguous()


class Batch:
    prefill_seconds: float
    prefill_hidden: torch.Tensor

    def __init__(self, reasoner, ids, kw, logits, rope, seed):
        self.r = reasoner
        self.ids = ids
        self.kw = kw
        self.logits = logits
        self.rope = rope
        self.gen = torch.Generator(device="cuda").manual_seed(int(seed))
        self.n = len(ids)
        self.hidden = [deque(maxlen=W) for _ in range(self.n)]
        self.tokens = [[] for _ in range(self.n)]
        self.raw = []
        self.done = [False] * self.n
        self.positions = [[] for _ in range(self.n)]
        self.prefill_size = ids.shape[1]

    def select(self):
        z, ix = torch.sort(self.logits.float() / CFG["generation_temperature"], descending=True)
        rem = z.softmax(-1).cumsum(-1) > CFG["generation_top_p"]
        rem[:, 1:] = rem[:, :-1].clone()
        rem[:, 0] = False
        prob = z.masked_fill(rem, -torch.inf).softmax(-1)
        return ix.gather(-1, torch.multinomial(prob, 1, generator=self.gen))

    @torch.inference_mode()
    def step(self):
        nxt = self.select()
        vals = nxt[:, 0].tolist()
        ended = []
        for i, tok in enumerate(vals):
            if tok in self.r.stop and not self.done[i]:
                ended.append(i)
                self.done[i] = True
            if self.done[i]:
                vals[i] = self.r.pad
        if all(self.done):
            return ended
        if any(self.done):
            nxt = torch.tensor(vals, device="cuda", dtype=torch.long)[:, None]
        self.ids = torch.cat((self.ids, nxt), 1)
        model = self.r.model
        model.base_model.rope_deltas = self.rope
        inputs = model.prepare_inputs_for_generation(self.ids, next_sequence_length=1, **self.kw)
        assert inputs["input_ids"].shape == (self.n, 1)
        out = model.base_model(**inputs, return_dict=True)
        self.kw = model._update_model_kwargs_for_generation(out, self.kw, is_encoder_decoder=False)
        last = out.last_hidden_state[:, -1]
        self.logits = model.lm_head(last)
        for i, tok in enumerate(vals):
            if self.done[i] or tok == self.r.start:
                continue
            self.hidden[i].append(last[i])
            self.tokens[i].append(tok)
            self.positions[i].append(len(self.raw))
        self.raw.append(vals)
        return ended

    @torch.inference_mode()
    def window(self, i):
        ids = np.full(W, -1, np.int64)
        n = len(self.hidden[i])
        h = torch.zeros((W, self.r.dim), device="cuda", dtype=torch.bfloat16)
        if n:
            h[:n] = torch.stack(list(self.hidden[i]))
            ids[:n] = self.tokens[i][-n:]
        return dict(hidden=h.view(torch.uint16).cpu().numpy(), token_ids=ids, attention_mask=ids >= 0)


def read_row(path):
    with np.load(path, allow_pickle=False) as d:
        return {
            k: d[k] for k in ("images", "state", "instruction", "episode", "step", "split", "source_revision")
        }


def verify():
    r = Reasoner()
    root = PROJ / "cache/observations"
    rows = [read_row(root / f"ep{ep:04d}_f0000.npz") for ep in (1, 3001)]
    s = r.prefill(rows, 7)
    print(
        "prompt tokens",
        s.prefill_size,
        "prefill",
        s.prefill_seconds,
        "alloc",
        torch.cuda.memory_allocated(),
        flush=True,
    )
    t = time.monotonic()
    while len(s.raw) < 20 and not any(s.done):
        s.step()
    assert all(len(tokens) >= 16 for tokens in s.tokens)
    torch.cuda.synchronize()
    print("decode", len(s.raw), time.monotonic() - t, "alloc", torch.cuda.memory_allocated(), flush=True)
    x = torch.stack([torch.stack(list(h)[:16]) for h in s.hidden]).float()
    p = [v[:16] for v in s.positions]
    assert all(v == list(range(16)) for v in p)
    ref = r.replay(rows, np.array(s.raw[:16]).T)
    ext = r.replay(rows, np.array(s.raw[:20]).T)[:, :16]
    metrics = {}
    for name, u, v in [("replay", ref, x), ("future", ref, ext)]:
        cos = torch.nn.functional.cosine_similarity(u, v, dim=-1)
        metrics[name] = dict(
            mean_cos=float(cos.mean()),
            min_cos=float(cos.min()),
            relative_l2=float(torch.linalg.norm(u - v) / torch.linalg.norm(u)),
        )
        print(name, metrics[name], flush=True)
    metrics.update(
        peak_bytes=torch.cuda.max_memory_allocated(),
        frozen=True,
        consumed=16,
        batch=len(rows),
        prefill=s.prefill_size,
        model=CFG["pear_repo"],
        revision=CFG["pear_revision"],
    )
    (PROJ / "logs/pear_alignment.json").write_text(json.dumps(metrics, indent=2))
    assert metrics["replay"]["min_cos"] > 0.95 and metrics["future"]["min_cos"] > 0.995
    print("PASS causal and alignment checks")


if __name__ == "__main__":
    verify()
