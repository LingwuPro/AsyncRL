"""Resolve PEAR's pinned controller, prompts, and exposure sources for a fresh reproduction tree."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "config"


def fetch(config, target, source):
    """Materialize missing files only and verify every source against its recorded content."""
    lock = json.loads((config / "pear_sources.json").read_text())
    rev = lock["revision"]
    assert rev == json.loads((config / "dojo.json").read_text())["pear_code_revision"]
    base = f"https://raw.githubusercontent.com/mit-han-lab/pear/{rev}/"
    staged = {}
    for filename, spec in lock["files"].items():
        dst = target / filename
        key = spec["source"]
        if dst.exists():
            data = dst.read_bytes()
        elif key in staged:
            data = staged[key]
        elif source is not None:
            data = (source / key).read_bytes()
        else:
            data = subprocess.check_output(["curl", "-fsSL", "--max-time", "120", "--retry", "3", base + key])
        h = hashlib.sha256(data).hexdigest()
        if h != spec["sha256"]:
            raise ValueError(f"Digest mismatch for {filename} from {key}")
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as f:
                f.write(data)
            os.replace(f.name, dst)
        staged[key] = data
        print("PASS", filename, h[:12], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--out", type=Path)
    p.add_argument("--source", type=Path, help="Optional checkout of the pinned PEAR repository")
    args = p.parse_args()
    fetch(args.config, args.out or args.config, args.source)
