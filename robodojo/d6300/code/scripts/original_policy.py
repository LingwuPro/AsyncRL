"""Pretrained pi0.5 action expert with trainable prefix-hidden conditioning."""

from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from openpi import transforms
from openpi.models import model as model_lib
from openpi.models.pi0 import Pi0, make_attn_mask
from openpi.models.pi0_config import Pi0Config
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.policies.libero_policy import LiberoInputs
from openpi.shared.normalize import load as load_norm_stats


class HiddenAdapter(nnx.Module):
    # Hidden dimension and RNG -> 512-wide learned-query adapter with zero initial output.
    def __init__(self, hidden_size: int, rngs: nnx.Rngs):
        self.norm = nnx.LayerNorm(hidden_size, rngs=rngs)
        self.project = nnx.Linear(hidden_size, 512, rngs=rngs)
        self.queries = nnx.Param(jax.random.normal(rngs.params(), (4, 512)) * 0.02)
        self.age = nnx.Linear(1, 512, rngs=rngs)
        self.output = nnx.Linear(512, 1024, kernel_init=jax.nn.initializers.zeros, rngs=rngs)

    # Hidden [B,32,D], mask [B,32], age [B] -> action-expert conditioning [B,1024].
    def __call__(self, hidden: jax.Array, mask: jax.Array, age: jax.Array) -> jax.Array:
        values = self.project(self.norm(hidden))
        scores = jnp.einsum("qd,bwd->bqw", self.queries.value, values) / jnp.sqrt(512.0)
        scores = jnp.where(mask[:, None, :], scores, -1e9)
        weights = jax.nn.softmax(scores, axis=-1) * mask[:, None, :]
        pooled = jnp.einsum("bqw,bwd->bqd", weights, values).mean(axis=1)
        pooled = pooled + self.age(jnp.log1p(jnp.maximum(age, 0))[:, None])
        return self.output(pooled) * mask.any(axis=-1)[:, None]


class ConditionedPolicy(nnx.Module):
    # Pretrained pi0.5 -> same action expert plus hidden and proprio conditioning.
    def __init__(self, base: Pi0, seed: int, use_hidden: bool):
        self.base = base
        self.use_hidden = use_hidden
        rngs = nnx.Rngs(seed)
        self.adapter = HiddenAdapter(5120, rngs)
        self.proprio = nnx.Linear(8, 1024, kernel_init=jax.nn.initializers.zeros, rngs=rngs)

    # Current observation [B,...] -> frozen visual/language prefix KV and its token mask.
    def encode(self, observation: Any) -> tuple[Any, jax.Array]:
        tokens, mask, ar_mask = self.base.embed_prefix(observation)
        mask = cast(jax.Array, mask)
        _, cache = self.base.PaliGemma.llm(
            [tokens, None],
            mask=make_attn_mask(mask, ar_mask),
            positions=jnp.cumsum(mask, axis=1) - 1,
        )
        return cache, mask

    # Current state [B,32], hidden [B,32,5120] and age [B] -> additive conditioning [B,1024].
    def condition(self, observation: Any, hidden: jax.Array, mask: jax.Array, age: jax.Array) -> jax.Array:
        value = self.proprio(observation.state[:, :8])
        if self.use_hidden:
            value = value + self.adapter(hidden, mask, age)
        return value

    # Cached prefix and noisy actions [B,10,32] -> flow velocity [B,10,32].
    def velocity(
        self,
        observation: Any,
        cache: Any,
        prefix_mask: jax.Array,
        noisy: jax.Array,
        time: jax.Array,
        condition: jax.Array,
    ) -> jax.Array:
        suffix, mask, ar_mask, time_condition = self.base.embed_suffix(observation, noisy, time)
        mask = cast(jax.Array, mask)
        prefix_attention = jnp.broadcast_to(
            prefix_mask[:, None, :], (mask.shape[0], mask.shape[1], prefix_mask.shape[1])
        )
        full_mask = jnp.concatenate((prefix_attention, make_attn_mask(mask, ar_mask)), axis=-1)
        positions = prefix_mask.sum(axis=-1)[:, None] + jnp.cumsum(mask, axis=-1) - 1
        (_, output), _ = self.base.PaliGemma.llm(
            [None, suffix],
            mask=full_mask,
            positions=positions,
            kv_cache=cache,
            adarms_cond=[None, time_condition + condition],
        )
        return self.base.action_out_proj(output[:, -self.base.action_horizon :])

    # Batch of original demonstration chunks -> masked flow-matching scalar loss.
    def loss(
        self,
        rng: jax.Array,
        observation: Any,
        actions: jax.Array,
        action_mask: jax.Array,
        hidden: jax.Array,
        mask: jax.Array,
        age: jax.Array,
    ) -> jax.Array:
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = model_lib.preprocess_observation(preprocess_rng, observation, train=True)
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, (actions.shape[0],)) * 0.999 + 0.001
        noisy = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
        cache, prefix_mask = self.encode(observation)
        condition = self.condition(observation, hidden, mask, age)
        velocity = self.velocity(observation, cache, prefix_mask, noisy, time, condition)
        error = jnp.mean(jnp.square(velocity - (noise - actions)), axis=-1)
        return ((error * action_mask).sum(axis=-1) / jnp.maximum(action_mask.sum(axis=-1), 1)).mean()

    # Current observations and available hidden -> denoised native action chunk [B,10,32].
    def sample(
        self,
        rng: jax.Array,
        observation: Any,
        hidden: jax.Array,
        mask: jax.Array,
        age: jax.Array,
        num_steps: int = 10,
    ) -> jax.Array:
        observation = model_lib.preprocess_observation(None, observation, train=False)
        cache, prefix_mask = self.encode(observation)
        condition = self.condition(observation, hidden, mask, age)
        noise = jax.random.normal(
            rng, (observation.state.shape[0], self.base.action_horizon, self.base.action_dim)
        )

        # Step index and current noisy [B,10,32] -> next integration state [B,10,32].
        def step(index: int, action: jax.Array) -> jax.Array:
            time = jnp.full((action.shape[0],), 1 - index / num_steps)
            return action - self.velocity(observation, cache, prefix_mask, action, time, condition) / num_steps

        return jax.lax.fori_loop(0, num_steps, step, noise)


# NNX parameter path -> train adapter, proprio, and action expert; freeze image/language encoder.
def trainable(path: tuple, value: Any) -> bool:
    names = tuple(str(part) for part in path)
    return nnx.filterlib.OfType(nnx.Param)(path, value) and (
        "adapter" in names
        or "proprio" in names
        or ("base" in names and "PaliGemma" not in names)
        or ("llm" in names and any("_1" in name for name in names))
    )


# Original checkpoint directory -> BF16 base with fresh adapter and proprio parameters.
def load_policy(checkpoint: Path, seed: int, condition: str) -> ConditionedPolicy:
    config = Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False)
    base = config.load(model_lib.restore_params(checkpoint / "params", dtype=jnp.bfloat16))
    policy = ConditionedPolicy(cast(Pi0, base), seed, use_hidden=condition != "A")
    parameters = nnx.state(policy, trainable)
    nnx.update(policy, jax.tree.map(lambda value: value.astype(jnp.float32), parameters))
    return policy


class PolicyTransforms:
    # Checkpoint directory -> exact pretrained normalization and tokenizer transforms.
    def __init__(self, checkpoint: Path):
        self.stats = load_norm_stats(checkpoint / "assets/physical-intelligence/libero")
        self.inputs = transforms.compose(
            [
                LiberoInputs(model_type=model_lib.ModelType.PI05),
                transforms.Normalize(self.stats, use_quantiles=True),
                transforms.ResizeImages(224, 224),
                transforms.TokenizePrompt(PaligemmaTokenizer(200), discrete_state_input=False),
                transforms.PadStatesAndActions(32),
            ]
        )
        self.unnormalize = transforms.Unnormalize({"actions": self.stats["actions"]}, use_quantiles=True)

    # Native sample dictionary -> batched model Observation plus optional normalized actions.
    def prepare(self, sample: dict[str, Any]) -> tuple[Any, Any]:
        transformed = self.inputs(dict(sample))
        batched = jax.tree.map(lambda x: np.asarray(x)[None], transformed)
        observation = model_lib.Observation.from_dict(batched)
        actions = batched["actions"] if "actions" in batched else None
        return observation, actions

    # Predicted normalized [10,32] -> LIBERO native [10,7] controller commands.
    def output(self, actions: np.ndarray) -> np.ndarray:
        result = self.unnormalize({"actions": actions})["actions"][:, :7]
        return np.clip(result, -1.0, 1.0).astype(np.float32)
