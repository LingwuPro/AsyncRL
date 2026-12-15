"""Confirm compile-only warmup, native action parity and strict empty gating on ten demonstration frames."""

import tempfile
from pathlib import Path

from original_policy import jax, jnp, nnx, np
from runtime import PROJ
from serve_pi05 import Engine


def compare():
    """Warm a fresh 10-lane engine, then compare its empty branch with the unmodified OpenPI sampler."""
    with tempfile.TemporaryDirectory() as root:
        engine = Engine(Path(root), "A", None)
        assert engine.epoch is None and engine.counter == -1 and engine.last == {}
        rows = []
        for i in (0, 5, 10, 15, 20, 25, 30, 40, 50, 75):
            with np.load(PROJ / f"cache/observations/ep0001_f{i:04d}.npz", allow_pickle=False) as d:
                rows.append(engine.tf.one(d["images"], d["state"], d["instruction"]))
        obs, _ = engine.tf.stack(rows)
        x = jax.random.normal(jax.random.key(123), (10, 50, 32))
        h = jnp.ones((10, 32, 5120), jnp.bfloat16)
        mask = jnp.zeros((10, 32), bool)
        actual = np.asarray(engine.predict(engine.policy, obs, h, mask, jnp.ones(10), x))
        native = nnx.jit(lambda model, o, z: model.base.sample_actions(jax.random.key(123), o, noise=z))
        expected = np.asarray(native(engine.policy, obs, x))
        assert actual.shape == expected.shape == (10, 50, 32) and np.isfinite(expected).all()
        print("maximum absolute difference", np.max(abs(actual - expected)))
        assert np.array_equal(actual, expected)
        print("PASS clean startup and exact native empty-condition actions", flush=True)


if __name__ == "__main__":
    compare()
