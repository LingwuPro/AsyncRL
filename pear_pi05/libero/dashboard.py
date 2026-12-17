"""Serve a read-only dashboard from local training and remote evaluation logs."""

import argparse
import json
import math
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "work_dirs/dashboard"
REMOTE_CODE = r'''
import json, pathlib, subprocess, time
from datetime import datetime, timezone
root = pathlib.Path.cwd().parent / 'AsyncRL'
# A changing JSON file -> last complete document, with bounded retries during writes.
def read_json(path):
 for attempt in range(4):
  try:
   return json.loads(path.read_text())
  except json.JSONDecodeError:
   if attempt == 3:
    raise
   time.sleep(.05)
# Append-only JSONL -> a bounded window of complete control records.
def tail_events(path):
 if not path.exists():
  return []
 with path.open('rb') as stream:
  offset=max(0,path.stat().st_size-1500000)
  stream.seek(offset)
  data=stream.read()
 lines=data.split(b'\n')
 if offset:
  lines=lines[1:]
 return [json.loads(line) for line in lines[:-1][-500:] if line]
# Numeric observations -> exact percentile within the displayed recent window.
def quantile(values,p):
 if not values:
  return None
 values=sorted(values)
 k=(len(values)-1)*p
 lower=int(k)
 upper=min(lower+1,len(values)-1)
 return values[lower]+(values[upper]-values[lower])*(k-lower)
directory_name=EVALUATION_DIRECTORY
if directory_name=='evaluation_rtx_triton_invalid':
 process_paths=[root/'work_dirs'/directory_name/'rtx_processes_0_1_2_3_4_5_6_7.json']
else:
 process_paths=[root/'work_dirs/rtx_processes_0.json',root/'work_dirs/rtx_processes_1_2_3_4_5_6_7.json']
processes=[row for path in process_paths if path.exists() for row in read_json(path)]
runs=[]
pairs=[]
for process in processes:
 name=process['name']
 directory=root/'work_dirs'/directory_name/name
 proc=pathlib.Path('/proc')/str(process['pid'])/'cmdline'
 alive=proc.exists() and b'evaluate.py' in proc.read_bytes()
 result_path=directory/'result.json'
 progress_path=directory/'progress.json'
 if not progress_path.exists() and not result_path.exists():
  continue
 data=read_json(result_path if result_path.exists() else progress_path)
 episodes=data['episodes']
 events=tail_events(directory/'control.jsonl')
 failed=(directory/'ipc/system2/failed.json').exists()
 loaded=None
 with (directory/'actor.log').open() as stream:
  for line in stream:
   if line.startswith('{"event": "checkpoint_loaded"'):
    loaded=json.loads(line)['optimizer_step']
    break
 for condition in ('D','E') if name.startswith('D') else (name[0],):
  completed=[row for row in episodes if row['publication_condition']==condition]
  window=[row for row in events if row['publication_condition']==condition]
  policy=[row for row in window if row['prediction'] is not None]
  latencies=[row['execute_wall_time']-row['prediction']['observation_wall_time'] for row in policy]
  lateness=[row['deadline_lateness_seconds'] for row in window]
  prefix=sum(row['prediction']['snapshot'] is not None and row['prediction']['snapshot']['prefix_length']>0 and not row['prediction']['snapshot']['reasoning_finished'] for row in policy)
  tasks=[{'task':task,'episodes':sum(row['task']==task for row in completed),'successes':sum(row['task']==task and row['success'] for row in completed)} for task in range(10)]
  runs.append({'name':condition+name[1:],'worker':name,'condition':condition,'seed':int(name[-1]),'gpu':process['gpu'],
   'alive':alive,'status':'completed' if result_path.exists() else ('running' if alive else 'stopped'),
   'checkpoint_step':loaded,'reasoner_failed':failed,'completed_episodes':len(completed),'planned_episodes':500,
   'successes':sum(row['success'] for row in completed),'policy_steps':data['publication_control_steps'].get(condition,0),
   'tasks':tasks,'window':{'steps':len(window),'policy_steps':len(policy),'prefix_steps':prefix,'fallback_steps':len(window)-len(policy),
    'latency_p50':quantile(latencies,.5),'latency_p95':quantile(latencies,.95),'lateness_p95':quantile(lateness,.95),'misses_50ms':sum(value>=.05 for value in lateness)},
   'source_modified_utc':datetime.fromtimestamp(progress_path.stat().st_mtime,timezone.utc).isoformat()})
 if name.startswith('D'):
  paired=list(zip(episodes[::2],episodes[1::2]))
  pairs.append({'seed':int(name[-1]),'pairs':len(paired),'initial_equal':bool(paired) and all(a['publication_condition']=='D' and b['publication_condition']=='E' and a['task']==b['task'] and a['initial']==b['initial'] for a,b in paired),
   'both_success':sum(a['success'] and b['success'] for a,b in paired),'d_only':sum(a['success'] and not b['success'] for a,b in paired),
   'e_only':sum(b['success'] and not a['success'] for a,b in paired),'both_fail':sum(not a['success'] and not b['success'] for a,b in paired)})
gpu=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True)
print(json.dumps({'updated_utc':datetime.now(timezone.utc).isoformat(),'runs':runs,'pairs':pairs,'gpu':[list(map(int,line.split(','))) for line in gpu.stdout.splitlines()]}))
'''


# UTC clock -> serializable timestamp.
def now() -> str:
    return datetime.now(timezone.utc).isoformat()


# Authorized fixed remote reader -> aggregate metrics without credentials or arbitrary browser commands.
def remote_results(directory: str = "evaluation_rtx_triton_invalid") -> dict[str, Any]:
    payload = json.dumps({"code": REMOTE_CODE.replace("EVALUATION_DIRECTORY", repr(directory)), "timeout": 40})
    request = Request(os.environ["PEAR_DASHBOARD_URL"], data=json.dumps({"payload_json": payload}).encode(),
                      headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=50) as response:
        result = json.loads(response.read())
    if result["returncode"] != 0:
        raise RuntimeError(result["stderr"][-1000:])
    return json.loads(result["stdout"])


class Dashboard:
    # Project files -> incremental training cache and last complete dashboard snapshot.
    def __init__(self) -> None:
        self.offsets: dict[str, int] = {}
        self.curves: dict[str, list[dict[str, Any]]] = {}
        self.data: dict[str, Any] = {}
        self.lock = threading.Lock()

    # Historical H100 episode logs -> partial results kept separate from failed RTX deployment.
    def history(self) -> dict[str, Any]:
        runs = []
        for seed in (0, 1):
            for condition in "ABCD":
                directory = ROOT / "work_dirs/evaluation" / f"{condition}_seed{seed}"
                path = directory / "progress.json"
                if not path.exists():
                    continue
                data = json.loads(path.read_text())
                for publication in ("D", "E") if condition == "D" else (condition,):
                    episodes = [row for row in data["episodes"] if row["publication_condition"] == publication]
                    runs.append({"name": f"{publication}_seed{seed}", "worker": f"{condition}_seed{seed}",
                        "condition": publication, "seed": seed, "gpu": 4 * seed + "ABCD".index(condition),
                        "alive": False, "status": "stopped", "checkpoint_step": 200,
                        "reasoner_failed": (directory / "ipc/system2/failed.json").exists(),
                        "completed_episodes": len(episodes), "planned_episodes": 500,
                        "successes": sum(row["success"] for row in episodes),
                        "policy_steps": data["publication_control_steps"].get(publication, 0),
                        "tasks": [{"task": task, "episodes": sum(row["task"] == task for row in episodes),
                                   "successes": sum(row["task"] == task and row["success"] for row in episodes)} for task in range(10)],
                        "window": {"steps": 0, "policy_steps": 0, "prefix_steps": 0, "fallback_steps": 0,
                                   "latency_p50": None, "latency_p95": None, "lateness_p95": None, "misses_50ms": 0}})
        return {"runs": runs, "pairs": [], "gpu": [], "updated_utc": now()}

    # Eight metrics streams -> compact loss curves, real process state and optimizer counters.
    def training(self) -> list[dict[str, Any]]:
        commands = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, check=True).stdout.splitlines()
        rows = []
        for seed in (0, 1):
            for condition in "ABCD":
                name = f"{condition}_seed{seed}"
                path = ROOT / "work_dirs/runs" / name / "metrics.jsonl"
                curve = self.curves.setdefault(name, [])
                if path.stat().st_size < self.offsets.get(name, 0):
                    curve.clear()
                    self.offsets[name] = 0
                with path.open() as stream:
                    stream.seek(self.offsets.get(name, 0))
                    while True:
                        position = stream.tell()
                        line = stream.readline()
                        if not line or not line.endswith("\n"):
                            self.offsets[name] = position
                            break
                        event = json.loads(line)
                        curve.append({key: event[key] for key in ("optimizer_step", "loss", "gradient_norm", "conditioned_samples", "samples")})
                active = any("train.py" in command and f"--condition {condition} " in command and f"--seed {seed} " in command for command in commands)
                latest = curve[-1] if curve else {}
                stride = max(1, len(curve) // 400)
                points = curve[::stride]
                if curve and points[-1] != curve[-1]:
                    points = [*points, curve[-1]]
                rows.append({"name": name, "condition": condition, "seed": seed, "active": active, "latest": latest,
                             "curve": points, "conditioned_samples": sum(row["conditioned_samples"] for row in curve),
                             "samples": sum(row["samples"] for row in curve)})
        return rows

    # Existing logs -> atomic JSON and portable HTML; collection errors retain last-good remote evidence.
    def collect(self) -> None:
        start = time.monotonic()
        errors = []
        with self.lock:
            previous = self.data
        remote = previous.get("evaluation")
        try:
            if os.environ.get("PEAR_DASHBOARD_URL"):
                remote = remote_results()
        except (OSError, RuntimeError, ValueError) as error:
            errors.append(f"RTX 数据刷新失败：{type(error).__name__}；保留上次成功快照。")
        repaired = previous.get("repaired")
        try:
            if os.environ.get("PEAR_DASHBOARD_URL"):
                repaired = remote_results("evaluation")
        except (OSError, RuntimeError, ValueError):
            errors.append("修复后 RTX 数据暂不可用，保留上次快照。")
        data = {"updated_utc": now(), "evaluation": remote, "repaired": repaired, "training": self.training(),
                "h100": self.history(), "project_status": json.loads((ROOT / "work_dirs/progress.json").read_text()) if (ROOT / "work_dirs/progress.json").is_file() else {},
                "config": json.loads((ROOT / "configs/pilot.json").read_text()),
                "models": json.loads((ROOT / "configs/models.json").read_text()), "errors": errors,
                "collection_seconds": time.monotonic() - start}
        serialized = json.dumps(data, ensure_ascii=False, allow_nan=False)
        template = (ROOT / "dashboard.html").read_text()
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for filename, content in (("data.json", serialized), ("index.html", template.replace("/*SNAPSHOT*/null", serialized.replace("<", "\\u003c")))):
            temporary = OUTPUT / (filename + ".tmp")
            temporary.write_text(content)
            os.replace(temporary, OUTPUT / filename)
        with self.lock:
            self.data = data
        print(json.dumps({"event": "dashboard_refresh", "updated_utc": data["updated_utc"], "seconds": data["collection_seconds"],
                          "errors": errors, "completed_episodes": sum(row["completed_episodes"] for row in remote["runs"]) if remote else None}), flush=True)

    # Refresh interval -> persistent read-only collection with explicit failure records.
    def monitor(self, interval: float) -> None:
        while True:
            time.sleep(interval)
            try:
                self.collect()
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                with self.lock:
                    self.data = {**self.data, "errors": [f"采集失败：{type(error).__name__}；正在显示旧数据。"]}
                print(json.dumps({"event": "dashboard_collection_failed", "error": str(error)}), flush=True)


class Handler(BaseHTTPRequestHandler):
    dashboard: Dashboard

    # Read-only HTTP path -> dashboard HTML, aggregate JSON or a strict 404.
    def do_GET(self) -> None:
        if self.path.split("?")[0] == "/api/results":
            with self.dashboard.lock:
                content = json.dumps(self.dashboard.data, ensure_ascii=False, allow_nan=False).encode()
            mime = "application/json; charset=utf-8"
        elif self.path.split("?")[0] in ("/", "/index.html"):
            content = (OUTPUT / "index.html").read_bytes()
            mime = "text/html; charset=utf-8"
        elif self.path.split("?")[0].startswith("/media/") and Path(self.path.split("?")[0]).name in {p.name for p in (OUTPUT / "media").glob("*") if p.suffix in (".mp4", ".jpg", ".png")} :
            path = OUTPUT / "media" / Path(self.path.split("?")[0]).name
            content = path.read_bytes()
            mime = {".mp4": "video/mp4", ".jpg": "image/jpeg", ".png": "image/png"}[path.suffix]
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


# CLI arguments -> one exported snapshot or continuously refreshed read-only HTTP dashboard.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18083)
    parser.add_argument("--interval", type=float, default=60)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    assert math.isfinite(args.interval) and args.interval >= 30
    dashboard = Dashboard()
    dashboard.collect()
    if args.once:
        return
    Handler.dashboard = dashboard
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    threading.Thread(target=dashboard.monitor, args=(args.interval,), daemon=True).start()
    print(f"Dashboard: http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
