"""One frozen model per GPU, sparse causal caches with immutable completion indices."""

import argparse
import ast
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from protocol import write_snapshot
from system2 import FrozenReasoner, cache_key, load_observation


# Module source -> extraction-only AST, excluding online service and CLI scheduling.
def extraction_definition(source: str) -> str:
    tree = ast.parse(source)
    entrypoint = ast.dump(ast.parse("__name__ == '__main__'", mode="eval").body)
    tree.body = [node for node in tree.body if not (
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in ("serve", "main")
    ) and not (isinstance(node, ast.If) and ast.dump(node.test) == entrypoint)]
    return ast.dump(tree, include_attributes=False)


# Anchor manifest partition -> raw prefix cache and measured availability on one GPU.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, default=Path("work_dirs/cache"))
    args = parser.parse_args()
    config = json.loads(Path("configs/pilot.json").read_text())
    anchors = json.loads(Path("work_dirs/anchors/index.json").read_text())[args.shard::args.shards]
    if args.limit is not None:
        anchors = anchors[:args.limit]
    source = Path("system2.py").read_text()
    source_hash = hashlib.sha256(source.encode()).hexdigest()
    sources = Path("work_dirs/extractor_sources")
    sources.mkdir(parents=True, exist_ok=True)
    (sources / f"{source_hash}.py").write_text(source)
    compatible = {path.stem for path in sources.glob("*.py")
                  if extraction_definition(path.read_text()) == extraction_definition(source)}
    reasoner = FrozenReasoner(Path("assets/pear"), config)
    reasoner.warmup(load_observation(Path(anchors[0]["observation_path"])))
    for number, anchor in enumerate(anchors):
        observation = load_observation(Path(anchor["observation_path"]))
        identity = cache_key(observation, config)
        output = args.output / anchor["anchor_id"]
        if (output / "index.json").exists():
            existing = json.loads((output / "index.json").read_text())
            if existing["cache_key"] == identity and existing["extractor_sha256"] in compatible:
                print(json.dumps({"event": "reuse_verified_identity", "anchor": anchor["anchor_id"]}), flush=True)
                continue
            raise ValueError(f"Cache identity mismatch: {output}")
        output.mkdir(parents=True, exist_ok=True)
        observation["wall_time"] = time.monotonic()
        records = []
        verify_snapshot = None
        torch.cuda.reset_peak_memory_stats()
        for snapshot in reasoner.generate(observation):
            if (snapshot.kind != "prefill" and snapshot.prefix_length not in config["prefix_lengths"]
                    and not snapshot.reasoning_finished and not snapshot.truncated):
                if snapshot.prefix_length % 256 == 0:
                    print(json.dumps({"event": "decode_progress", "anchor": anchor["anchor_id"],
                                      "prefix": snapshot.prefix_length}), flush=True)
                continue
            name = f"snapshot-{snapshot.snapshot_id:05d}.npz"
            write_snapshot(output / name, snapshot)
            records.append({**snapshot.metadata(), "path": name,
                            "available_after_seconds": snapshot.publish_wall_time - snapshot.observation_wall_time})
            if verify_snapshot is None and snapshot.kind == "reasoning" and snapshot.prefix_length:
                verify_snapshot = snapshot
            print(json.dumps({"event": "prefix", "anchor": anchor["anchor_id"], "prefix": snapshot.prefix_length,
                              "finished": snapshot.reasoning_finished, "truncated": snapshot.truncated,
                              "seconds": snapshot.publish_wall_time - snapshot.observation_wall_time}), flush=True)
        verification = None
        if number == 0:
            assert verify_snapshot is not None
            verification = reasoner.verify(observation, verify_snapshot)
        index = {
            "cache_key": identity, "extractor_sha256": source_hash, "configuration": config,
            "observation": {key: value for key, value in observation.items() if key not in ("image", "wrist_image")},
            "snapshots": records, "verification": verification,
            "generated_token_ids": reasoner.generated_ids, "reasoning_positions": reasoner.reasoning_positions,
            "prefix_availability": {str(length): any(row["prefix_length"] == length for row in records) for length in (16, 64, 256)},
            "natural_end_available": any(row["reasoning_finished"] for row in records),
            "hidden_storage": "lossless_float32_expansion_of_bfloat16",
            "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        }
        temporary = output / "index.tmp"
        temporary.write_text(json.dumps(index, indent=2) + "\n")
        os.replace(temporary, output / "index.json")
        print(json.dumps({"event": "anchor_complete", "anchor": anchor["anchor_id"], "shard": args.shard,
                          "ordinal": number + 1, "total": len(anchors), "verification": verification}), flush=True)


if __name__ == "__main__":
    main()
