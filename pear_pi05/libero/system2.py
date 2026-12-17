"""Frozen PEAR autoregression with consumed-token hidden snapshots."""

import argparse
import hashlib
import json
import time
from collections import deque
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from protocol import Snapshot, read_npz, write_snapshot
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available


class FrozenReasoner:
    # Model path and pilot configuration -> frozen BF16 model on one visible GPU.
    def __init__(self, path: Path, config: dict[str, Any]):
        self.config = config
        assert is_fast_path_available, "Normal runs require the installed FLA and causal-conv1d fast path"
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=torch.bfloat16, device_map="cuda:0",
            local_files_only=True, attn_implementation="sdpa",
        ).eval().requires_grad_(False)
        assert not any(parameter.requires_grad for parameter in self.model.parameters())
        self.tokenizer = self.processor.tokenizer
        self.close_think = self.tokenizer.convert_tokens_to_ids("</think>")
        self.open_think = self.tokenizer.convert_tokens_to_ids("<think>")
        self.eos_ids = set(self.model.generation_config.eos_token_id)
        self.prompts = Path(__file__).parent / "assets/prompts"
        self.generated_ids: list[int] = []
        self.reasoning_positions: list[int] = []

    # Two RGB images [H,W,3] and current state/text -> multimodal causal prefill inputs.
    def inputs(self, observation: dict[str, Any]) -> Any:
        system = (self.prompts / "system_prompt.md").read_text()
        system = system.replace("{environment}", (self.prompts / "libero_environment_prompt.md").read_text() + "\n")
        system = system.replace("{instruction}", observation["instruction"])
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [
                {"type": "text", "text": json.dumps(observation["pear_state"])},
                {"type": "text", "text": "agentview:"},
                {"type": "image", "image": Image.fromarray(observation["image"])},
                {"type": "text", "text": "wrist:"},
                {"type": "image", "image": Image.fromarray(observation["wrist_image"])},
            ]},
        ]
        return self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=True,
            return_dict=True, return_tensors="pt",
        ).to("cuda:0")

    # Consumed hidden [N,D], token IDs [N] -> padded raw hidden [32,D] and metadata.
    def snapshot(
        self, observation: dict[str, Any], hidden: torch.Tensor, tokens: list[int],
        number: int, length: int, finished: bool, truncated: bool, kind: str,
    ) -> Snapshot:
        width = self.config["hidden_window"]
        take = min(len(tokens), width)
        values = np.zeros((width, self.config["hidden_size"]), dtype=np.float32)
        mask = np.zeros(width, dtype=bool)
        ids = np.full(width, -1, dtype=np.int64)
        if take:
            values[:take] = hidden[-take:].float().cpu().numpy()
            mask[:take] = True
            ids[:take] = tokens[-take:]
        torch.cuda.synchronize()
        return Snapshot(
            episode_id=observation["episode_id"], round_id=observation["round_id"], snapshot_id=number,
            model_id=self.config["pear_repo"], model_revision=self.config["pear_revision"],
            prompt_version=self.config["prompt_version"], observation_step=observation["step"],
            observation_sim_time=observation["sim_time"], observation_wall_time=observation["wall_time"],
            publish_wall_time=time.monotonic(), prefix_length=length, layer_id=-1,
            reasoning_finished=finished, truncated=truncated, kind=kind,
            hidden=values, attention_mask=mask, token_ids=ids,
        )

    # Current observation only -> snapshots after completed forwards; never action JSON hidden.
    @torch.inference_mode()
    def generate(self, observation: dict[str, Any]) -> Generator[Snapshot, None, None]:
        self.model.base_model.rope_deltas = None
        inputs = self.inputs(observation)
        input_ids = inputs.pop("input_ids")
        model_kwargs = dict(inputs)
        model_kwargs["use_cache"] = True
        model_kwargs["position_ids"] = self.model._prepare_position_ids_for_generation(input_ids, model_kwargs)
        outputs = self.model(input_ids=input_ids, **model_kwargs, output_hidden_states=True, return_dict=True, logits_to_keep=1)
        input_tokens = input_ids[0].tolist()
        yield self.snapshot(observation, outputs.hidden_states[-1][0], input_tokens, 0, 0, False, False, "prefill")
        hidden_rows: deque[torch.Tensor] = deque(maxlen=self.config["hidden_window"])
        token_ids: list[int] = []
        self.generated_ids = []
        self.reasoning_positions = []
        interval = self.config["publish_interval"]
        snapshot_id = 1
        generator = torch.Generator(device="cuda:0").manual_seed(observation["sampling_seed"] + observation["round_id"])
        for _ in range(self.config["max_reasoning_tokens"]):
            logits = outputs.logits[:, -1].float() / self.config["generation_temperature"]
            sorted_logits, indices = torch.sort(logits, descending=True)
            remove = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1) > self.config["generation_top_p"]
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            probabilities = torch.softmax(sorted_logits.masked_fill(remove, -torch.inf), dim=-1)
            selected = torch.multinomial(probabilities, 1, generator=generator)
            next_token = indices.gather(-1, selected)
            token_id = int(next_token.item())
            if token_id in self.eos_ids or token_id == self.close_think:
                hidden = torch.stack(list(hidden_rows)) if hidden_rows else outputs.hidden_states[-1][0, :0]
                yield self.snapshot(observation, hidden, token_ids, snapshot_id, len(token_ids), True, False, "reasoning")
                return
            model_kwargs = self.model._update_model_kwargs_for_generation(outputs, model_kwargs, is_encoder_decoder=False)
            input_ids = torch.cat((input_ids, next_token), dim=1)
            model_inputs = self.model.prepare_inputs_for_generation(input_ids, next_sequence_length=1, **model_kwargs)
            assert model_inputs["input_ids"].shape[1] == 1, "Decode must consume only the new token"
            outputs = self.model(**model_inputs, output_hidden_states=True, return_dict=True, logits_to_keep=1)
            self.generated_ids.append(token_id)
            if token_id == self.open_think:
                continue
            token_ids.append(token_id)
            self.reasoning_positions.append(len(self.generated_ids) - 1)
            hidden_rows.append(outputs.hidden_states[-1][0, -1].clone())
            if len(token_ids) % interval == 0:
                yield self.snapshot(observation, torch.stack(list(hidden_rows)), token_ids, snapshot_id,
                                    len(token_ids), False, False, "reasoning")
                snapshot_id += 1
        hidden = torch.stack(list(hidden_rows)) if hidden_rows else outputs.hidden_states[-1][0, :0]
        yield self.snapshot(observation, hidden, token_ids, snapshot_id, len(token_ids), False, True, "reasoning")

    # Current observation and consumed prefix -> selected causal replay activations [W,D].
    @torch.inference_mode()
    def replay_hidden(self, observation: dict[str, Any], consumed: list[int], positions: list[int]) -> np.ndarray:
        inputs = self.inputs(observation)
        prefill_length = inputs["input_ids"].shape[1]
        suffix = torch.tensor([consumed], device="cuda:0", dtype=torch.long)
        inputs["input_ids"] = torch.cat((inputs["input_ids"], suffix), dim=1)
        inputs["attention_mask"] = torch.cat((inputs["attention_mask"], torch.ones_like(suffix)), dim=1)
        if "mm_token_type_ids" in inputs:
            inputs["mm_token_type_ids"] = torch.cat((inputs["mm_token_type_ids"], torch.zeros_like(suffix)), dim=1)
        self.model.base_model.rope_deltas = None
        output = self.model(**inputs, use_cache=False, output_hidden_states=True, return_dict=True, logits_to_keep=1)
        indices = torch.tensor(positions, device="cuda:0") + prefill_length
        return output.hidden_states[-1][0, indices].float().cpu().numpy()

    # Recorded generated prefix [W,D] -> replay consistency and future-token invariance evidence.
    def verify(self, observation: dict[str, Any], snapshot: Snapshot) -> dict[str, Any]:
        length = snapshot.prefix_length
        positions = self.reasoning_positions[max(0, length - 32):length]
        consumed_length = positions[-1] + 1
        prefix = self.generated_ids[:consumed_length]
        replay = self.replay_hidden(observation, prefix, positions)
        expected = snapshot.hidden[snapshot.attention_mask]
        relative_rmse = float(np.sqrt(np.mean((expected - replay) ** 2)) / (np.sqrt(np.mean(expected ** 2)) + 1e-9))
        extended = self.generated_ids[:consumed_length + 4]
        if len(extended) == consumed_length:
            extended = prefix + [self.close_think]
        future = self.replay_hidden(observation, extended, positions)
        future_relative_rmse = float(np.sqrt(np.mean((replay - future) ** 2)) / (np.sqrt(np.mean(replay ** 2)) + 1e-9))
        report = {"prefix_length": length, "consumed_positions": positions,
                  "incremental_replay_relative_rmse": relative_rmse,
                  "future_invariance_relative_rmse": future_relative_rmse,
                  "relative_rmse_limit": 0.05,
                  "passed": relative_rmse < 0.05 and future_relative_rmse < 0.05}
        if not report["passed"]:
            raise AssertionError(json.dumps(report))
        return report

    # Current observation -> startup compilation only; no warmup snapshot is published or cached.
    def warmup(self, observation: dict[str, Any]) -> None:
        started = time.monotonic()
        iterator = self.generate(observation)
        for snapshot in iterator:
            if snapshot.prefix_length >= self.config["publish_interval"] or snapshot.reasoning_finished:
                break
        iterator.close()
        print(json.dumps({"event": "startup_warmup", "seconds": time.monotonic() - started}), flush=True)


# Serialized current-observation NPZ -> owned arrays and metadata, without trajectory labels.
def load_observation(path: Path) -> dict[str, Any]:
    data = read_npz(path)
    image_key = "pear_image" if "pear_image" in data else "image"
    wrist_key = "pear_wrist_image" if "pear_wrist_image" in data else "wrist_image"
    return {**json.loads(str(data["metadata"])), "image": data[image_key], "wrist_image": data[wrist_key]}


# Observation content and extraction configuration -> deterministic cache identity.
def cache_key(observation: dict[str, Any], config: dict[str, Any]) -> str:
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for name in ("image", "wrist_image"):
        digest.update(observation[name].tobytes())
    digest.update(json.dumps({key: observation[key] for key in ("instruction", "pear_state", "episode_id", "step")}, sort_keys=True).encode())
    digest.update(str(observation["sampling_seed"]).encode())
    digest.update(b"render512_rgb_180deg;processor_native;layer=-1;window=32;consumed_token_v2;official_nucleus_sampling")
    return digest.hexdigest()


# Observation mailbox -> independent continuous reasoning rounds and atomic latest snapshot.
def serve(reasoner: FrozenReasoner, observation_path: Path, output: Path, publish: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    episode_id = ""
    round_id = 0
    while not observation_path.exists():
        time.sleep(0.01)
    reasoner.warmup(load_observation(observation_path))
    (output / "ready").touch()
    with (output / "events.jsonl").open("a") as events:
        while not (output / "stop").exists():
            if not observation_path.exists():
                time.sleep(0.01)
                continue
            observation = load_observation(observation_path)
            if observation["episode_id"] != episode_id:
                initial = load_observation(observation_path.with_name("episode_initial.npz"))
                if initial["episode_id"] != observation["episode_id"]:
                    continue
                observation = initial
                assert observation["step"] == 0
                episode_id = observation["episode_id"]
                round_id = 0
            observation["round_id"] = round_id
            publication = observation["publication_condition"] if "publication_condition" in observation else publish
            events.write(json.dumps({"event": "round_start", "episode_id": episode_id, "round_id": round_id,
                                     "observation_step": observation["step"], "publication_condition": publication,
                                     "sampling_seed": observation["sampling_seed"],
                                     "observation_image_sha256": hashlib.sha256(observation["image"].tobytes()).hexdigest(),
                                     "observation_wrist_sha256": hashlib.sha256(observation["wrist_image"].tobytes()).hexdigest(),
                                     "wall_time": time.monotonic()}) + "\n")
            events.flush()
            for snapshot in reasoner.generate(observation):
                current = load_observation(observation_path)
                if current["episode_id"] != episode_id or (output / "stop").exists():
                    events.write(json.dumps({"event": "discard_reset", "episode_id": episode_id, "round_id": round_id,
                                             "wall_time": time.monotonic()}) + "\n")
                    events.flush()
                    break
                selected = (
                    (publication == "B" and snapshot.kind == "prefill")
                    or (publication == "D" and snapshot.kind == "reasoning")
                    or (publication in ("C", "E") and snapshot.reasoning_finished)
                )
                archive = output / "archive" / episode_id / f"round-{round_id:05d}-{snapshot.snapshot_id:05d}.npz"
                write_snapshot(archive, snapshot)
                if selected:
                    write_snapshot(output / "latest.npz", snapshot)
                event = {"event": "snapshot", **snapshot.metadata(), "published": selected,
                         "publication_condition": publication}
                events.write(json.dumps(event) + "\n")
                events.flush()
                print(json.dumps(event), flush=True)
                if publication == "B":
                    break
            round_id += 1


# One observation path -> raw prefix cache, measured availability, and extraction provenance.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("assets/pear"))
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--publish", choices=("B", "C", "D", "E"), default="D")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    for name in ("observation", "output", "model"):
        value = getattr(args, name)
        if not value.is_absolute():
            setattr(args, name, (root / value).resolve())
    config = json.loads((root / "configs/pilot.json").read_text())
    reasoner = FrozenReasoner(args.model, config)
    if args.serve:
        serve(reasoner, args.observation, args.output, args.publish)
        return
    observation = load_observation(args.observation)
    observation["wall_time"] = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    verification_snapshot = None
    for snapshot in reasoner.generate(observation):
        name = f"snapshot-{snapshot.snapshot_id:05d}.npz"
        write_snapshot(args.output / name, snapshot)
        record = {**snapshot.metadata(), "path": name,
                  "available_after_seconds": snapshot.publish_wall_time - snapshot.observation_wall_time}
        records.append(record)
        if verification_snapshot is None and snapshot.kind == "reasoning" and snapshot.prefix_length > 0:
            verification_snapshot = snapshot
        print(json.dumps(record), flush=True)
    verification = None
    if args.verify:
        assert verification_snapshot is not None, "No reasoning token available for verification"
        verification = reasoner.verify(observation, verification_snapshot)
    (args.output / "index.json").write_text(json.dumps({
        "cache_key": cache_key(observation, config), "snapshots": records,
        "observation": {key: value for key, value in observation.items() if key not in ("image", "wrist_image")},
        "hidden_storage": "lossless_float32_expansion_of_bfloat16", "configuration": config,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "generated_token_ids": reasoner.generated_ids, "reasoning_positions": reasoner.reasoning_positions,
        "verification": verification,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
