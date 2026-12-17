"""XPolicyLab WebSocket endpoint. One independent JAX expert per slot; System 2 never blocks this path."""

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from XPolicyLab.utils.process_data import get_robot_action_dim_info, unpack_robot_state

from dojo_ipc import Inbox, log
from dojo_pi import DojoPolicy, DojoTransforms
from original_policy import jax, jnp, nnx, np

DIMS = get_robot_action_dim_info("arx_x5")


def read_adapter(model, checkpoint):
    with np.load(checkpoint, allow_pickle=False) as data:
        flat = nnx.state(model.adapter, nnx.Param)
        state = flat.to_pure_dict()

        def rec(path, tree):
            if isinstance(tree, dict):
                return {k: rec(path + [str(k)], v) for k, v in tree.items()}
            a = data["/".join(path)]
            assert a.shape == tree.shape and np.isfinite(a).all()
            return jnp.asarray(a, tree.dtype)

        flat.replace_by_pure_dict(rec([], state))
        nnx.update(model.adapter, flat)
    return hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()


def compile_policy():
    return nnx.jit(lambda model, *a: model.sample_from_noise(*a))


class Engine:
    def __init__(self, box, mode, checkpoint):
        self.box = Inbox(box)
        self.mode = mode
        self.policy = DojoPolicy(0)
        self.tf = DojoTransforms()
        self.sha = "base"
        if mode != "A":
            assert checkpoint is not None
            self.sha = read_adapter(self.policy, checkpoint)
        self.predict = compile_policy()
        self.reset()
        self.marker = None
        self.counter = -1
        self.warm()

    def warm(self):
        # Compile the native 10-lane input signature without reading demonstration frames or labels.
        frame = np.zeros((3, 480, 640, 3), np.uint8)
        state = np.zeros((14,), np.float32)
        obs, _ = self.tf.stack([self.tf.one(frame, state, "Stack the bowls.")] * 10)
        x = jax.random.normal(jax.random.key(0), (10, 50, 32))
        h = jnp.zeros((10, 32, 5120), jnp.bfloat16)
        m = jnp.zeros((10, 32), bool)
        y = np.array(self.predict(self.policy, obs, h, m, jnp.zeros(10), x))
        assert np.isfinite(y).all() and np.std(y) > 0
        print("READY policy", self.mode, self.sha, time.monotonic(), flush=True)

    def reset(self):
        self.last = {}
        self.epoch = None

    def get_action_batch(self, request):
        tic = time.monotonic()
        msg = self.box.peek()
        assert (request["epoch"], request["seq"], request["ids"]) == (msg["epoch"], msg["seq"], msg["ids"])
        if self.epoch != msg["epoch"]:
            assert msg["step"] == 0
            setup = json.loads((self.box.root / "run.json").read_text())
            if self.marker != setup:
                self.marker = setup
                self.counter = -1
            self.counter += 1
            self.epoch = msg["epoch"]
            self.last = {}
            self.key = jax.random.fold_in(
                jax.random.key(setup["seed"]), setup.get("batch_offset", 0) + self.counter
            )
            self.path = Path(setup["log"]) / "action.jsonl"
            self.next = 0
            log(
                self.path,
                event="policy_reset",
                epoch=self.epoch,
                mode=self.mode,
                checkpoint=self.sha,
                wall=tic,
                seed=setup["seed"],
                batch=self.counter + setup.get("batch_offset", 0),
            )
        assert self.next == msg["step"]
        rows = self.box.read(msg)
        assert rows is not None
        native = [self.tf.one(**row) for row in rows]
        # Keep JIT batch shape fixed when earlier lanes have already terminated. Discard padding.
        b = len(native)
        obs, _ = self.tf.stack(native + [native[-1]] * (10 - b))
        h = np.zeros((10, 32, 5120), dtype=np.uint16)
        m = np.zeros((10, 32), dtype=bool)
        age = np.zeros(10, np.float32)
        used = []
        for j, i in enumerate(msg["ids"]):
            got = self.box.receive(msg, i, self.last.get(i)) if self.mode != "A" else None
            if got is None:
                used.append(
                    dict(env_idx=i, empty=True, reason="baseline" if self.mode == "A" else self.box.miss)
                )
                continue
            meta, h[j], m[j] = got
            assert meta["method"] == self.mode and meta["epoch"] == self.epoch
            assert meta["observation_step"] <= msg["step"] and meta["observation_wall"] <= meta["publish"]
            assert self.mode not in ("C", "E") or meta["finished"]
            assert self.mode != "B" or meta["kind"] == "prefill"
            self.last[i] = (meta["round_id"], meta["snapshot_id"])
            age[j] = (msg["step"] - meta["observation_step"]) / 25.0
            used.append(dict(**meta, empty=False, age=float(age[j]), taken=time.monotonic()))
        key = jax.random.fold_in(self.key, self.next // 50)
        x = jax.random.normal(key, (10, 50, 32))
        y = self.predict(
            self.policy, obs, jnp.asarray(h).view(jnp.bfloat16), jnp.asarray(m), jnp.asarray(age), x
        )
        q = self.tf.output(obs.state, np.asarray(y))[:b]
        assert q.shape == (b, 50, 14) and np.isfinite(q).all()
        self.next += 50
        log(
            self.path,
            event="sample",
            epoch=self.epoch,
            step=msg["step"],
            observation_wall=msg["wall"],
            start=tic,
            wall=time.monotonic(),
            used=used,
            first=q[0, 0].tolist(),
            digest=hashlib.sha256(q.tobytes()).hexdigest(),
            noise_key=np.asarray(jax.random.key_data(key)).tolist(),
        )
        return [unpack_robot_state(target, "joint", DIMS, source_type="obs") for target in q]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["A", "D", "E", "B", "C"], required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--box", type=Path, required=True)
    args = p.parse_args()
    engine = Engine(args.box, args.mode, args.checkpoint)
    asyncio.run(PolicyServer(engine, PolicyServerConfig(host="127.0.0.1", port=args.port)).serve_forever())
