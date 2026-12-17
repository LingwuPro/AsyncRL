"""Single-lane asynchronous inference. One S2 process per actor."""

import json
import os
import socket
import subprocess
import sys
import time
from asyncrl.wire import Channel
from pathlib import Path
from threading import Condition, Thread

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]


def field(group):
    return dict(A=None, B="prefill", C="final", D="prefix", E="final")[group]


class Adapter(nn.Module):
    def __init__(self, width, out):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 512))
        self.query = nn.Parameter(torch.randn(4, 512) * 0.02)
        self.age = nn.Linear(1, 512)
        self.out = nn.Linear(512, out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h, age):
        x = self.project(h.float())
        weights = (self.query @ x.T / 512**0.5).softmax(-1)
        return self.out(weights @ x + self.age(x.new_tensor([[np.log1p(age)]])))


def prompt(obs, think, rua=False):
    from PIL import Image

    if rua:
        template = (ROOT/"third_party/fast_rua/src/fast_rua/envs/system_prompt.md").read_text()
        environment = obs.get("environment","")
        if not environment:
            environment = "The images show the current robot scene. State values are raw robot proprioception."
        system = template.replace("{environment}","## ENVIRONMENT\n\n"+environment+"\n\n").replace("{instruction}",obs["instruction"])
        state = json.dumps(obs["state"])
    else:
        from spar.inference.edge_engine import (
            DEFAULT_TURN_REMINDER,
            format_robot_system_prompt,
            round_display_state,
        )

        system = format_robot_system_prompt(obs["environment"], obs["instruction"])
        state = json.dumps(round_display_state(obs["state"])) + "\n\n" + DEFAULT_TURN_REMINDER
    content = [dict(type="text", text=state)]
    for name, img in obs["frames"]:
        content.extend(
            [
                dict(type="text", text=f"[{name}]"),
                dict(type="image", image=Image.fromarray(img)),
            ]
        )
    return [
        dict(role="system", content=[dict(type="text", text=system)]),
        dict(role="user", content=content),
    ]


def load_vlm(path, device):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not Path(path).is_dir():
        raise FileNotFoundError(path)
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16).to(device)
    return proc, model.eval().requires_grad_(False)


def encode(proc, obs, device, think, rua=False):
    return proc.apply_chat_template(
        prompt(obs, think, rua),
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=think,
    ).to(device)


def stream(proc, model, obs, rua, group, send, cancel):
    from transformers import StoppingCriteria, StoppingCriteriaList

    inputs = encode(proc, obs, model.device, True, rua)
    tok = proc.tokenizer
    end = tok.encode("</think>", add_special_tokens=False)
    if len(end) != 1:
        raise ValueError("Expected a single </think> token")
    # Without an open reasoning span there is no safe boundary before action JSON.
    if group != "B":
        text = tok.decode(inputs["input_ids"][0, -20:], skip_special_tokens=False)
        if "<think>" not in text or "</think>" in text.rsplit("<think>", 1)[-1]:
            raise ValueError("S2 template did not start a thinking span")
    step = int(os.getenv("INTERVAL", "16" if rua else "4"))
    budget = int(os.getenv("TOKEN_BUDGET", "4096" if rua else "512"))
    n = 0
    window = []

    def emit(kind):
        if window:
            send((kind, n, torch.cat(window)[-32:].float().cpu().numpy()))

    def collect(module, args, y):
        nonlocal n, window
        if not window and n == 0 and y.shape[1] > 1:
            if group == "B":
                send(("prefill", 0, y[0, -32:].float().cpu().numpy()))
            return
        n += 1
        window = (window + [y[0, -1:]])[-32:]
        if group == "D" and n % step == 0:
            emit("prefix")

    class Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kw):
            if cancel() or group == "B":
                return True
            if input_ids[0, -1].item() == end[0]:
                emit("final")
                return True
            return False

    norm = model.model.language_model.norm
    hook = norm.register_forward_hook(collect)
    try:
        model.generate(
            **inputs,
            max_new_tokens=budget,
            do_sample=False,
            use_cache=True,
            stopping_criteria=StoppingCriteriaList([Stop()]),
        )
    finally:
        hook.remove()


@torch.inference_mode()
def worker(fd, backend, group):
    conn = Channel(fd)
    proc, model = load_vlm(os.environ["S2"], os.getenv("S2_DEVICE", "cuda:1"))
    conn.send(model.config.text_config.hidden_size)
    while True:
        obs = conn.recv()
        if obs is None:
            continue
        stream(proc, model, obs, backend == "rua", group, conn.send, conn.poll)
        conn.send(None)


class Live:
    def __init__(self, backend, group):
        a, b = socket.socketpair()
        self.proc = subprocess.Popen(
            [
                os.getenv("S2_PYTHON", sys.executable),
                "-m", "asyncrl.models.reasoner",
                str(b.fileno()),
                backend,
                group,
            ],
            pass_fds=(b.fileno(),),env=dict(os.environ,PYTHONPATH=os.environ["VLM_PATH"]),
        )
        b.close()
        self.conn = Channel(a.detach())
        self.width = self.conn.recv()
        self.lock = Condition()
        self.epoch = 0
        self.latest = self.pending = self.error = None
        Thread(target=self.run, daemon=True).start()

    def reset(self):
        with self.lock:
            self.epoch += 1
            self.latest = self.pending = None
            self.conn.send(None)

    def run(self):
        try:
            while True:
                with self.lock:
                    self.lock.wait_for(lambda: self.pending is not None)
                    epoch, t, obs = self.pending
                    self.pending = None
                    if epoch is None:
                        return
                    self.conn.send(obs)
                while (event := self.conn.recv()) is not None:
                    with self.lock:
                        if epoch == self.epoch:
                            self.latest = (t, time.monotonic(), event)
        except Exception as exc:
            self.error = exc

    def read(self, obs):
        with self.lock:
            if self.error:
                raise self.error
            now = time.monotonic()
            self.pending = (self.epoch, now, obs)
            self.lock.notify()
            if self.latest:
                t, ready, (kind, n, h) = self.latest
                return dict(age=now - t, delay=ready - t, kind=kind, tokens=n), h
            return {}, None

    def close(self):
        with self.lock:
            self.pending = (None, None, None)
            self.lock.notify()
        self.proc.terminate()
        self.proc.wait()
        self.conn.close()


if __name__ == "__main__":
    worker(int(sys.argv[1]), *sys.argv[2:])
