"""Training-only replay. Cache observations before joining action labels."""

import copy
import json
import os
import random
import time

from .samples import read, rows
import torch
from .models.policy import identity, make_actor
from .models.reasoner import Adapter, field, load_vlm, stream


@torch.inference_mode()
def cache(args):
    proc, model = load_vlm(os.environ["S2"], os.getenv("S2_DEVICE", "cuda:1"))
    seen = set()
    for r in rows(args.data):
        if r["anchor"] in seen:
            continue
        seen.add(r["anchor"])
        events = []
        obs, _ = read(args.data.parent / r["anchor"])
        obs.pop("pi")
        t = time.monotonic()

        def collect(e):
            kind, n, h = e
            events.append((time.monotonic() - t, kind, n, torch.from_numpy(h)))

        stream(proc, model, obs, args.backend == "rua", args.group, collect, lambda: False)
        path = args.cache / (r["anchor"] + ".pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                events=events,
                schedule=(os.environ["INTERVAL"], os.environ["TOKEN_BUDGET"]),
                backend=args.backend,
                group=args.group,
                s2=os.path.realpath(os.environ["S2"]),
            ),
            path,
        )


def choose(events, group, age):
    return next(
        (
            h
            for delay, k, _, h in reversed(events)
            if delay <= age and (k == field(group) or (group == "D" and k == "final"))
        ),
        None,
    )


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    actor = make_actor(args.actor)
    pairs = []
    previous = None
    for r in rows(args.data):
        if previous != r["anchor"]:
            data = torch.load(args.cache / (r["anchor"] + ".pt"), weights_only=True)
            previous = r["anchor"]
        if data["schedule"] != (os.environ["INTERVAL"], os.environ["TOKEN_BUDGET"]):
            raise ValueError("regenerate cache after changing publication interval or budget")
        if (data["backend"], data["group"], data["s2"]) != (
            args.backend,
            args.group,
            identity(args)[-1],
        ):
            raise ValueError("cache mismatch")
        h = choose(data["events"], args.group, r["age"])
        if h is not None:
            pairs.append((r, h))
    if not pairs:
        raise RuntimeError("No causal supervision available. Do not report this condition.")
    width = pairs[0][1].shape[-1]
    adapter = Adapter(width, actor.width).to(actor.device)
    ema = copy.deepcopy(adapter).requires_grad_(False)
    opt = torch.optim.AdamW(adapter.parameters(), lr=5e-5, betas=(0.9,0.95), weight_decay=1e-10)
    for step in range(1, args.updates + 1):
        opt.zero_grad()
        opt.param_groups[0]["lr"] = 5e-5 * min(1, step / 10000)
        loss = 0.0
        for r, h in random.choices(pairs, k=args.batch):
            obs, label = read(args.data.parent / r["sample"])
            if (args.actor == "fast") != isinstance(label, dict) or label is None:
                raise ValueError("wrong action label")
            actor.delta = adapter(h.to(actor.device), r["age"])
            value = actor.loss(obs, label) / args.batch
            value.backward()
            loss += float(value.detach())
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for a, b in zip(ema.parameters(), adapter.parameters()):
                a.lerp_(b, 0.001)
        if step % 100 == 0:
            print(step, loss, flush=True)
        if step % 1000 == 0 or step == args.updates:
            args.weights.parent.mkdir(parents=True, exist_ok=True)
            temp = args.weights.with_suffix(".tmp")
            torch.save(
                dict(
                    identity=identity(args),
                    width=width,
                    adapter=ema.state_dict(),
                    updates=step,
                    causal_pairs=len(pairs),
                ),
                temp,
            )
            temp.replace(args.weights)
