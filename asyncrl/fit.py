"""A training job is scoped to the benchmark containing its train.py."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from .runtime import Experiment


def launch(entry):
    exp=Experiment(entry)
    p=argparse.ArgumentParser(description=f"{exp.pair} / {exp.name}")
    p.add_argument("stage",choices=("cache","fit","both"),nargs="?",default="both")
    p.add_argument("--group",choices=list("DBC"),default="D")
    p.add_argument("--seed","--seeds",type=int,dest="seeds",nargs="+",default=exp.config["seeds"])
    p.add_argument("--task")
    p.add_argument("--data",type=Path)
    p.add_argument("--cache",type=Path)
    p.add_argument("--weights",type=Path)
    p.add_argument("--batch",type=int,default=exp.config["batch"])
    p.add_argument("--updates",type=int,default=exp.config["updates"])
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args()
    a.actor=exp.model["actor"]
    a.backend=exp.model["backend"]
    a.seed=a.seeds[0]
    if a.worker:
        from .training import cache,train
        return (cache if a.stage=="cache" else train)(a)
    tasks=[a.task] if a.task else exp.config.get("tasks") or [None]
    if a.weights and (len(a.seeds)!=1 or len(tasks)!=1):p.error("--weights requires a single task and seed")
    for task in tasks:
        env=exp.environment(task)
        root=exp.task_dir(task)
        data=(a.data or root/"data/train.jsonl").resolve()
        folder=(a.cache or root/"cache"/a.group).resolve()
        base=["--worker","--group",a.group,"--data",str(data),"--cache",str(folder)]
        if a.stage!="fit":
            subprocess.run([env["S2_PYTHON"],entry,"cache",*base],env=dict(env,PYTHONPATH=env["VLM_PATH"]),check=True)
        if a.stage!="cache":
            for seed in a.seeds:
                weights=a.weights or exp.weights(task,a.group,seed)
                cmd=[env["S1_PYTHON"],entry,"fit",*base,"--seed",str(seed),"--weights",str(weights),
                     "--updates",str(a.updates),"--batch",str(a.batch)]
                subprocess.run(cmd,env=dict(env,PYTHONPATH=env["ACTOR_PATH"]),check=True)


def prepare(entry,source_kind):
    exp=Experiment(entry)
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("--task")
    p.add_argument("--out",type=Path)
    a,extra=p.parse_known_args()
    if exp.config.get("task_required") and not a.task:p.error("--task is required")
    env=exp.environment(a.task,prepare=True)
    env.update(EXPERIMENT_BACKEND=exp.model["backend"],EXPERIMENT_BENCH=exp.name)
    out=a.out or exp.task_dir(a.task)/"data"
    python = env["SIM_PYTHON"] if source_kind in ("libero","rmbench") else env["S2_PYTHON"]
    cmd=[python,"-m","asyncrl.prepare",source_kind,exp.model["actor"],
         str(exp.config["horizon"]),str(exp.config["hz"]),str(a.source),str(out),*extra]
    os.execve(cmd[0],cmd,env)
