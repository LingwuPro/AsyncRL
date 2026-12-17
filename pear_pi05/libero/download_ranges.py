"""Resumable bounded-concurrency HF LFS download with exact ranges and SHA256 verification."""

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


# URL and byte interval -> verified byte range written at its exact sparse-file offset.
def fetch_chunk(url: str, descriptor: int, start: int, end: int, size: int, receipt: Path) -> int:
    if receipt.exists():
        return 0
    for attempt in range(5):
        try:
            request = urllib.request.Request(f"{url}?download=true&chunk_start={start}", headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=120) as response:
                expected = f"bytes {start}-{end}/{size}"
                if response.status != 206 or response.headers["Content-Range"] != expected:
                    raise ValueError(f"Server did not honor requested range {expected}")
                position = start
                digest = hashlib.sha256()
                while position <= end:
                    block = response.read(min(1024 * 1024, end - position + 1))
                    if not block:
                        raise EOFError(f"Short response at {position}")
                    count = os.pwrite(descriptor, block, position)
                    if count != len(block):
                        raise OSError("Short local write")
                    digest.update(block)
                    position += count
            receipt.write_text(json.dumps({"start": start, "end": end, "sha256": digest.hexdigest()}) + "\n")
            return end - start + 1
        except (urllib.error.URLError, TimeoutError, EOFError, ConnectionError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Unreachable retry exhaustion")


# Pinned file metadata -> complete file accepted only after matching its LFS SHA256.
def download_file(repo: str, revision: str, item: dict[str, Any], output: Path, workers: int) -> None:
    name = item["path"]
    destination = output / name
    size = item["size"]
    checksum = item["lfs"]["oid"]
    staging = Path("work_dirs/range_download") / name
    staging.parent.mkdir(parents=True, exist_ok=True)
    receipts = staging.with_suffix(".receipts")
    receipts.mkdir(exist_ok=True)
    descriptor = os.open(staging, os.O_CREAT | os.O_RDWR, 0o644)
    os.ftruncate(descriptor, size)
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    chunk_size = 16 * 1024 * 1024
    started = time.monotonic()
    downloaded = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fetch_chunk, url, descriptor, start, min(start + chunk_size, size) - 1,
                                   size, receipts / f"{start}.json") for start in range(0, size, chunk_size)]
            for future in as_completed(futures):
                downloaded += future.result()
                print(json.dumps({"file": name, "new_bytes": downloaded, "elapsed_seconds": time.monotonic() - started}), flush=True)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    digest = hashlib.sha256()
    with staging.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    if digest.hexdigest() != checksum:
        raise ValueError(f"SHA256 mismatch for {name}; keep staging for diagnosis")
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, destination)
    destination.with_suffix(destination.suffix + ".verified.json").write_text(json.dumps({"sha256": checksum, "size": size, "revision": revision}) + "\n")
    print(json.dumps({"event": "verified", "file": str(destination), "sha256": checksum}), flush=True)


# CLI worker count -> fixed-revision model shards downloaded with integrity verification.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    config = json.loads(Path("configs/pilot.json").read_text())
    repo, revision = config["pear_repo"], config["pear_revision"]
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/{revision}", timeout=60) as response:
        items = json.load(response)
    for item in sorted(items, key=lambda row: row["size"]):
        if item["path"].endswith(".safetensors"):
            destination = Path("assets/pear") / item["path"]
            if destination.with_suffix(destination.suffix + ".verified.json").exists():
                continue
            download_file(repo, revision, item, Path("assets/pear"), args.workers)


if __name__ == "__main__":
    main()
