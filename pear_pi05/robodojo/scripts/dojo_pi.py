"""Transfer AsyncRL's learned-query, additive AdaRMS condition to RoboDojo pi0.5."""

import time

from openpi.policies.aloha_policy import AlohaInputs, AlohaOutputs

from original_policy import (
    ConditionedPolicy,
    HiddenAdapter,
    PaligemmaTokenizer,
    Pi0Config,
    jax,
    jnp,
    load_norm_stats,
    model_lib,
    nnx,
    np,
    transforms,
)
from runtime import PROJ, RAM

CHECKPOINT = RAM / "pi05"
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


class DojoPolicy(ConditionedPolicy):
    def __init__(self, seed):
        self.base = Pi0Config(pi05=True).load(
            model_lib.restore_params(CHECKPOINT / "params", dtype=jnp.bfloat16)
        )
        self.adapter = HiddenAdapter(5120, nnx.Rngs(seed))
        self.use_hidden = True

    def condition(self, observation, hidden, mask, age):
        # The robot-specific model already embeds all 14 joints in discrete state tokens.
        return self.adapter(hidden, mask, age)

    def sample_from_noise(self, observation, hidden, mask, age, noise):
        obs = model_lib.preprocess_observation(None, observation, train=False)
        cache, pm = self.encode(obs)
        cond = self.condition(obs, hidden, mask, age)
        dt = -1.0 / 10

        def step(carry):
            x, t = carry
            return x + dt * self.velocity(obs, cache, pm, x, jnp.broadcast_to(t, x.shape[0]), cond), t + dt

        return jax.lax.while_loop(lambda carry: carry[1] >= -dt / 2, step, (noise, 1.0))[0]


class DojoTransforms:
    def __init__(self):
        self.stats = load_norm_stats(CHECKPOINT / "assets/arx_x5_sim")
        delta = transforms.make_bool_mask(6, -1, 6, -1)
        self.inputs = transforms.compose(
            [
                AlohaInputs(adapt_to_pi=False),
                transforms.DeltaActions(delta),
                transforms.Normalize(self.stats, use_quantiles=True),
                transforms.ResizeImages(224, 224),
                transforms.TokenizePrompt(PaligemmaTokenizer(200), discrete_state_input=True),
                transforms.PadStatesAndActions(32),
            ]
        )
        self.outputs = transforms.compose(
            [
                transforms.Unnormalize(self.stats, use_quantiles=True),
                transforms.AbsoluteActions(delta),
                AlohaOutputs(adapt_to_pi=False),
            ]
        )

    def one(self, images, state, instruction, actions=None):
        data = dict(
            images={k: im.transpose(2, 0, 1) for k, im in zip(CAMERAS, images)},
            state=np.asarray(state, np.float32),
            prompt=str(instruction),
        )
        if actions is not None:
            data["actions"] = np.array(actions, np.float32, copy=True)
        return self.inputs(data)

    def stack(self, rows):
        batch = jax.tree.map(lambda *x: np.stack(x), *rows)
        return model_lib.Observation.from_dict(batch), batch.get("actions")

    def output(self, state, actions):
        return np.asarray(
            self.outputs(dict(state=np.array(state), actions=np.array(actions)))["actions"], np.float32
        )


def check():
    start = time.monotonic()
    p = DojoPolicy(0)
    print("Loaded", time.monotonic() - start, flush=True)
    tf = DojoTransforms()
    B = 10
    rows = []
    for step in [0, 5, 10, 15, 20, 25, 30, 40, 50, 75]:
        d = np.load(PROJ / f"cache/observations/ep0001_f{step:04d}.npz")
        rows.append(tf.one(d["images"], d["state"], d["instruction"], d["actions"]))
    obs, act = tf.stack(rows)
    err = np.max(np.abs(tf.output(obs.state, act)[-1] - d["actions"]))
    print("Roundtrip", err, "obs", obs.state.shape, act.shape, flush=True)
    assert err < 0.0001
    h = jnp.zeros((B, 32, 5120), jnp.bfloat16)
    m = jnp.zeros((B, 32), bool)
    age = jnp.zeros(B)
    x = jax.random.normal(jax.random.key(42), act.shape)
    predict = nnx.jit(lambda model, *a: model.sample_from_noise(*a))
    ref = nnx.jit(lambda model, o, z: model.base.sample_actions(jax.random.key(42), o, noise=z))
    for i in range(4):
        t = time.monotonic()
        y = np.asarray(predict(p, obs, h, m, age, x))
        print("Pi inference", i, time.monotonic() - t, np.std(y), tf.output(obs.state, y)[0, 0], flush=True)
        assert np.isfinite(y).all() and np.std(y) > 0
    ref_y = np.asarray(ref(p, obs, x))
    print("official max diff", abs(y - ref_y).max(), "mean", abs(y - ref_y).mean())
    assert np.allclose(y, ref_y, atol=1e-4)
    print("PASS matched native unconditioned checkpoint")


if __name__ == "__main__":
    check()
