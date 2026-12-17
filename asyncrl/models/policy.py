import os
import json
import time
import torch
from .reasoner import Live,Adapter,field

def make_actor(kind):
    if kind == "pi05":
        from .pi05 import Pi as Actor
    else:
        from .fast import Fast as Actor
    return Actor(os.environ["S1"],os.getenv("S1_DEVICE","cuda:0"))


def identity(args):
    return (
        args.backend,
        args.actor,
        "D" if args.group == "E" else args.group,
        args.seed,
        os.environ["EXPERIMENT_BENCH"],
        os.environ.get("EXPERIMENT_TASK","all"),
        os.environ["INTERVAL"],
        os.environ["TOKEN_BUDGET"],
        os.path.realpath(os.environ["S1"]),
        os.path.realpath(os.environ["S2"]),
    )


class Policy:
    def __init__(self, args, out):
        self.args = args
        self.out = out
        self.actor = make_actor(args.actor)
        self.live = None
        if args.group != "A":
            saved = torch.load(args.weights, map_location="cpu", weights_only=True)
            if tuple(saved["identity"]) != identity(args):
                raise ValueError("adapter mismatch")
            self.adapter = Adapter(saved["width"], self.actor.width)
            self.adapter.load_state_dict(saved["adapter"])
            self.adapter.to(self.actor.device).eval()
            self.live = Live(args.backend, args.group)
            if self.live.width != saved["width"]:
                raise ValueError("S2 width mismatch")
        self.episode = -1

    def reset(self):
        self.episode += 1
        self.turn = 0
        if self.live:
            self.live.reset()
        torch.manual_seed(self.args.seed + self.episode)

    @torch.no_grad()
    def act(self, obs):
        start = time.monotonic()
        meta, h = self.live.read({k: v for k, v in obs.items() if k != "pi"}) if self.live else ({}, None)
        self.actor.delta = None
        if h is not None:
            if meta["kind"] != field(self.args.group) and not (self.args.group == "D" and meta["kind"] == "final"):
                raise RuntimeError(meta)
            self.actor.delta = self.adapter(torch.from_numpy(h).to(self.actor.device), meta["age"])
        action = self.actor.act(obs)
        with (self.out / "trace.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        ep=self.episode,
                        turn=self.turn,
                        seconds=time.monotonic() - start,
                        **meta,
                    )
                ),
                file=f,
            )
        self.turn += 1
        return action

    def close(self):
        if self.live:
            self.live.close()
