"""Each worker runs one simulator, one task selection, one group and one seed."""
import argparse
import hashlib
from itertools import product
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from .runtime import Experiment
from .metrics import summary


def evaluate(exp, options, driver):
    import numpy as np
    from .remote import RemotePolicy

    group,seed,task=options.groups,options.seeds[0],options.task
    args=SimpleNamespace(backend=exp.model["backend"],actor=exp.model["actor"],bench=exp.name,
                         group=group,seed=seed,task=task,options=exp.config,
                         trials=options.trials or exp.config.get("trials"),episodes=options.episodes,
                         out=options.out,weights=options.weights,scene_seed=options.scene_seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.weights:
        args.adapter_hash = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    args.out.mkdir(parents=True,exist_ok=False)
    runtime={k:os.getenv(k) for k in ["S1","S2","S1_DEVICE","S2_DEVICE","PI_CONFIG","ASSET_ID","BENCH_ROOT","INTERVAL","TOKEN_BUDGET"]}
    (args.out/"config.json").write_text(json.dumps(dict(vars(args),runtime=runtime),default=str,indent=2))
    records=[]
    def record(**row):
        with (args.out/"episodes.jsonl").open("a") as f:
            print(json.dumps(row),file=f)
        records.append(row)
    policy=RemotePolicy(args)
    try:
        driver(args,policy,record)
    finally:
        policy.close()
    stats=summary(records,args.bench)
    calls=hits=prefix=0
    with (args.out/"trace.jsonl").open() as f:
        for line in f:
            event=json.loads(line)
            calls+=1
            hits+=int("kind" in event)
            prefix+=int(event.get("kind")=="prefix")
    stats.update(calls=calls,conditioned=hits,prefix_calls=prefix,
                 conditioning_gate=prefix>0 if group=="D" else group=="A" or hits>0)
    tmp=args.out/"summary.tmp"
    tmp.write_text(json.dumps(stats,indent=2))
    tmp.replace(args.out/"summary.json")
    print(json.dumps(stats),flush=True)


# An entry point binds one concrete driver; the CLI never selects another benchmark.
def launch(entry, driver):
    exp=Experiment(entry)
    parser=argparse.ArgumentParser(description=f"{exp.pair} / {exp.name}")
    parser.add_argument("--group","--groups",dest="groups",default="DA")
    parser.add_argument("--seed","--seeds",dest="seeds",type=int,nargs="+",default=exp.config["seeds"])
    parser.add_argument("--task")
    parser.add_argument("--scene-seed", type=int)
    parser.add_argument("--tasks",nargs="+")
    parser.add_argument("--trials",type=int)
    parser.add_argument("--episodes",type=Path)
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    o=parser.parse_args()
    if o.worker:
        return evaluate(exp,o,driver)
    if not o.groups or set(o.groups)-set("ABCDE"):
        parser.error("use D, A, B, C, E or a combination such as DA or DABCE")
    if o.episodes and not exp.name.startswith("libero"):
        parser.error("--episodes applies to LIBERO")
    tasks=o.tasks or ([o.task] if o.task else exp.config.get("tasks") or [None])
    if exp.config.get("task_required") and not tasks[0]:
        parser.error("provide --tasks or edit config.json")
    if o.weights and len(set(o.groups.replace("E","D"))-{"A"})>1:
        parser.error("B, C and D require separate adapters")
    if o.weights and (len(o.seeds)>1 or len(tasks)>1):
        parser.error("--weights selects one seed and task. Use ADAPTER_DIR for multiple.")
    scenes=exp.config.get("scene_seeds",[None])
    if o.scene_seed is not None:
        if "scene_seeds" not in exp.config:
            parser.error("--scene-seed applies to RoboLab")
        scenes=[o.scene_seed]
    failed=[]
    for group in "DABCE":
        if group not in o.groups:continue
        for seed in o.seeds:
            for task,scene in product(tasks,scenes):
                env=exp.environment(task)
                target=exp.output(task,group,seed)
                if o.out:
                    target=o.out.resolve()/(task or "all")/f"s{seed}"/group
                label=f"{exp.pair}/{exp.name} {task or 'all'} s{seed} {group}"
                if scene is not None:
                    target=target/f"scene-{scene}"
                    label+=f" scene-{scene}"
                if (target/"summary.json").is_file():
                    print("Already recorded",label,target,flush=True)
                    continue
                if target.exists():
                    print("Incomplete result retained; select a new --out directory",target,flush=True)
                    failed.append(label)
                    continue
                cmd=[env["SIM_PYTHON"],str(Path(entry).resolve()),"--worker","--group",group,"--seed",str(seed),"--out",str(target)]
                if scene is not None:cmd+=["--scene-seed",str(scene)]
                if task:cmd+=["--task",task]
                if o.trials:cmd+=["--trials",str(o.trials)]
                if o.episodes:cmd+=["--episodes",str(o.episodes.resolve())]
                if group!="A":
                    weights=o.weights.resolve() if o.weights else exp.weights(task,group,seed)
                    if not weights.exists():
                        print("Missing trained adapter",label,weights,flush=True)
                        failed.append(label)
                        continue
                    cmd+=["--weights",str(weights)]
                print("Running",label,target,flush=True)
                if subprocess.run(cmd,env=env).returncode:
                    failed.append(label)
    if failed:
        raise SystemExit("Unfinished: "+", ".join(failed))
