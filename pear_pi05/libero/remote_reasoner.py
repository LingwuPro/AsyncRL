"""Nonblocking observation/hidden transport between RTX controllers and H100 reasoners."""

import argparse
import base64
import dataclasses
import hmac
import io
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlparse
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from protocol import Snapshot, atomic_npz, read_npz, write_snapshot

ROOT = Path(__file__).resolve().parent


# Owned NPZ arrays -> binary payload without pickle or lossy image conversion.
def encode(arrays: dict[str, Any]) -> bytes:
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    return stream.getvalue()


# Binary NPZ payload -> owned arrays; object arrays are prohibited.
def decode(payload: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
        return {name: arrays[name].copy() for name in arrays.files}


class ReasoningServer(ThreadingHTTPServer):
    # Dedicated GPU slots -> independently running frozen reasoners and one transport server.
    def __init__(self, address: tuple[str, int], directory: Path, slots: dict[str, Any], token: str):
        self.directory, self.slots, self.token = directory, slots, token
        self.processes: dict[str, subprocess.Popen] = {}
        self.streams = []
        self.finished = threading.Event()
        directory.mkdir(parents=True, exist_ok=False)
        super().__init__(address, Handler)
        for name, config in slots.items():
            folder = directory / name
            folder.mkdir()
            (folder / "system2").mkdir()
            stream = (folder / "system2.log").open("w")
            self.streams.append(stream)
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = str(config["gpu"])
            command = [str(ROOT / ".venv-s2/bin/python"), "-u", str(ROOT / "system2.py"), "--serve",
                       "--publish", config["condition"], "--observation", str(folder / "observation.npz"),
                       "--output", str(folder / "system2")]
            process = subprocess.Popen(command, cwd=Path(os.environ["TMPDIR"]).resolve(), env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            self.processes[name] = process
            print(json.dumps({"event": "reasoner_started", "slot": name, "gpu": config["gpu"], "pid": process.pid}), flush=True)
        threading.Thread(target=self.monitor, daemon=True).start()

    # Live owned processes -> periodic health evidence, independent of HTTP requests.
    def monitor(self) -> None:
        while not self.finished.wait(60):
            print(json.dumps({"event": "monitor", "slots": {name: {"pid": process.pid, "exit_code": process.poll()}
                  for name, process in self.processes.items()}}), flush=True)

    # Server shutdown -> terminate only the reasoners owned by this server.
    def close_workers(self) -> None:
        self.finished.set()
        for process in self.processes.values():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for stream in self.streams:
            stream.close()
        self.server_close()


class Handler(BaseHTTPRequestHandler):
    # Structured response -> HTTP JSON with the server's own monotonic timestamp.
    def respond(self, value: dict[str, Any], status: int = 200) -> None:
        payload = json.dumps({**value, "server_monotonic": time.monotonic()}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    # Authenticated route -> server, slot name, endpoint and query, or a rejected request.
    def route(self) -> tuple[ReasoningServer, str, str, dict[str, list[str]]] | None:
        server = cast(ReasoningServer, self.server)
        if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + server.token):
            self.respond({"error": "unauthorized"}, 401)
            return None
        parsed = urlparse(self.path)
        parts = parsed.path.strip("/").split("/")
        if len(parts) != 2 or parts[0] not in server.slots:
            self.respond({"error": "unknown slot"}, 404)
            return None
        return server, parts[0], parts[1], parse_qs(parsed.query)

    # Current observation or first anchor -> atomic mailbox on the reasoner's machine.
    def do_POST(self) -> None:
        route = self.route()
        if route is None:
            return
        server, name, endpoint, _ = route
        directory = server.directory / name
        if endpoint == "stop":
            (directory / "system2/stop").touch()
            self.respond({"stopping": True})
            return
        if endpoint not in ("initial", "observation"):
            self.respond({"error": "unknown endpoint"}, 404)
            return
        size = int(self.headers["Content-Length"])
        if not 0 < size <= 8 * 1024 * 1024:
            self.respond({"error": "invalid observation size"}, 413)
            return
        arrays = decode(self.rfile.read(size))
        metadata = json.loads(str(arrays["metadata"]))
        if endpoint == "initial" and metadata["step"] != 0:
            self.respond({"error": "initial anchor must be step zero"}, 400)
            return
        filename = "episode_initial.npz" if endpoint == "initial" else "observation.npz"
        atomic_npz(directory / filename, **arrays)
        self.respond({"accepted": True, "episode_id": metadata["episode_id"], "step": metadata["step"]})

    # Client cursors -> new reasoning events, latest changed snapshot and worker health.
    def do_GET(self) -> None:
        route = self.route()
        if route is None:
            return
        server, name, endpoint, query = route
        if endpoint != "poll":
            self.respond({"error": "unknown endpoint"}, 404)
            return
        directory = server.directory / name / "system2"
        cursor = int(query["cursor"][0])
        version = int(query["version"][0])
        events = []
        path = directory / "events.jsonl"
        if path.exists():
            with path.open("rb") as stream:
                stream.seek(cursor)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    events.append(json.loads(line))
                    cursor += len(line)
        snapshot = None
        path = directory / "latest.npz"
        try:
            current = path.stat().st_mtime_ns
            if current != version:
                snapshot = base64.b64encode(encode(read_npz(path))).decode()
                version = current
        except FileNotFoundError:
            pass
        self.respond({"events": events, "cursor": cursor, "version": version, "snapshot": snapshot,
                      "ready": (directory / "ready").exists(), "exit_code": server.processes[name].poll()})

    # HTTP diagnostics -> suppress per-poll noise; lifecycle and failures are recorded separately.
    def log_message(self, format: str, *args: Any) -> None:
        return


# One HTTP transaction -> response and a same-client-clock round-trip interval.
def request(url: str, token: str, payload: bytes | None = None) -> tuple[dict[str, Any], float, float]:
    started = time.monotonic()
    message = Request(url, data=payload, headers={"Authorization": "Bearer " + token})
    with build_opener(ProxyHandler({})).open(message, timeout=10) as response:
        result = json.loads(response.read())
    return result, started, time.monotonic()


# Remote clock event and round-trip offset bound -> client-clock event with explicit uncertainty.
def map_event(event: dict[str, Any], offset: float, uncertainty: float, received: float) -> dict[str, Any]:
    mapped = dict(event)
    original = {}
    for key in ("wall_time", "publish_wall_time"):
        if key in mapped:
            original[key] = mapped[key]
            mapped[key] -= offset
    mapped.update(remote_timestamps=original, clock_uncertainty_seconds=uncertainty,
                  clock_source="request_round_trip_bound", received_wall_time=received)
    return mapped


# RTX observation mailbox -> remote updates and locally timestamped snapshot availability.
def client(ipc: Path, url: str, slot: str, token: str) -> None:
    output = ipc / "system2"
    output.mkdir(parents=True, exist_ok=True)
    cursor, version = 0, 0
    last = ("", -1)
    endpoint = url.rstrip("/") + "/" + slot
    try:
        with (output / "events.jsonl").open("a") as log:
            while not (ipc / "stop").exists():
                path = ipc / "observation.npz"
                if not path.exists():
                    time.sleep(0.02)
                    continue
                observation = read_npz(path)
                metadata = json.loads(str(observation["metadata"]))
                key = (metadata["episode_id"], metadata["step"])
                if key != last:
                    if key[0] != last[0]:
                        initial = read_npz(ipc / "episode_initial.npz")
                        if json.loads(str(initial["metadata"]))["episode_id"] != key[0]:
                            continue
                        request(endpoint + "/initial", token, encode(initial))
                    request(endpoint + "/observation", token, encode(observation))
                    last = key
                result, sent, received = request(endpoint + f"/poll?cursor={cursor}&version={version}", token)
                if result["exit_code"] is not None:
                    raise RuntimeError(f"Remote reasoner exited: {result['exit_code']}")
                offset = result["server_monotonic"] - (sent + received) / 2
                uncertainty = (received - sent) / 2
                for event in result["events"]:
                    log.write(json.dumps(map_event(event, offset, uncertainty, received)) + "\n")
                cursor, version = result["cursor"], result["version"]
                if result["snapshot"] is not None:
                    arrays = decode(base64.b64decode(result["snapshot"]))
                    snapshot = Snapshot(**json.loads(str(arrays["metadata"])), hidden=arrays["hidden"],
                                        attention_mask=arrays["attention_mask"], token_ids=arrays["token_ids"])
                    remote_publish = snapshot.publish_wall_time
                    snapshot = dataclasses.replace(snapshot, publish_wall_time=received)
                    write_snapshot(output / "latest.npz", snapshot)
                    log.write(json.dumps({"event": "snapshot_received", "episode_id": snapshot.episode_id,
                        "round_id": snapshot.round_id, "snapshot_id": snapshot.snapshot_id,
                        "receive_wall_time": received, "remote_publish_wall_time": remote_publish,
                        "clock_offset_seconds": offset, "clock_uncertainty_seconds": uncertainty}) + "\n")
                log.flush()
                if result["ready"]:
                    (output / "ready").touch()
                time.sleep(0.02)
    finally:
        request(endpoint + "/stop", token, b"")


# Server/client CLI -> dedicated reasoners or a nonblocking local transport worker.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("server", "client"))
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--slots", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--ipc", type=Path)
    parser.add_argument("--url")
    parser.add_argument("--slot")
    args = parser.parse_args()
    token = args.token_file.read_text().strip()
    if args.mode == "server":
        server = ReasoningServer((args.host, args.port), args.directory.resolve(), json.loads(args.slots.read_text()), token)
        try:
            server.serve_forever()
        finally:
            server.close_workers()
    else:
        client(args.ipc.resolve(), args.url, args.slot, token)


if __name__ == "__main__":
    main()
