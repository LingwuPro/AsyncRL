"""Download only the fixed PEAR checkpoint and LIBERO-Spatial demonstrations."""

import argparse
import json
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download


# CLI scalars -> fixed-revision artifacts and provenance JSON.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("model", "model-metadata", "data", "prompts"), required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    config = json.loads((root / "configs/pilot.json").read_text())
    if args.kind == "prompts":
        target = root / "assets/prompts"
        target.mkdir(parents=True, exist_ok=True)
        revision = config["pear_code_revision"]
        for name in ("system_prompt.md", "libero/environment_prompt.md", "libero/env.py", "libero/controller.py"):
            url = f"https://raw.githubusercontent.com/mit-han-lab/pear/{revision}/pear/envs/{name}"
            with urllib.request.urlopen(url, timeout=60) as response:
                (target / name.replace("/", "_")).write_bytes(response.read())
        print(json.dumps({"downloaded": "prompts", "revision": revision}), flush=True)
        return
    is_model = args.kind in ("model", "model-metadata")
    patterns = ["*.json", "*.jinja"] if args.kind == "model-metadata" else (None if is_model else ["libero_spatial/*.hdf5"])
    destination = root / ("assets/pear" if is_model else "assets/libero")
    result = snapshot_download(
        repo_id=config["pear_repo" if is_model else "dataset_repo"],
        revision=config["pear_revision" if is_model else "dataset_revision"],
        repo_type="model" if is_model else "dataset",
        local_dir=destination,
        allow_patterns=patterns,
        max_workers=2,
    )
    print(json.dumps({"downloaded": args.kind, "path": result}), flush=True)


if __name__ == "__main__":
    main()
