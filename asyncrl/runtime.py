"""Resolve a single benchmark's data, model and simulator paths."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party"
WORK = ROOT / "work_dirs"


def path(value):
    return (ROOT / Path(os.path.expandvars(str(value))).expanduser()).absolute()


def joined(paths):
    return os.pathsep.join(str(p) for p in paths)


# The Python executable must preserve its venv symlink.
def interpreter(key, candidates):
    if key in os.environ:
        return str(path(os.environ[key]))
    return str(next((path(p) for p in candidates if p and path(p).is_file()), sys.executable))


class Experiment:
    def __init__(self, entry):
        self.directory = Path(entry).resolve().parent
        self.name = self.directory.name
        self.pair = self.directory.parent.name
        self.model = json.loads((self.directory.parent / "backbone.json").read_text())
        self.config = json.loads((self.directory / "config.json").read_text())
        self.paths = json.loads((ROOT / "paths.json").read_text())
        self.base = WORK / self.pair / self.name

    def task_dir(self, task):
        return self.base / (task or "all")

    def output(self, task, group, seed):
        return self.directory / "results" / (task or "all") / ("s"+str(seed)) / group

    def weights(self, task, group, seed):
        if not self.config.get("task_required"):task=None
        folder = os.getenv("ADAPTER_DIR")
        dest = path(folder.replace("{task}",task or "all")) if folder else self.task_dir(task)/"adapters"
        return dest / f"{'D' if group == 'E' else group}{seed}.pt"

    def environment(self, task, prepare=False):
        env=os.environ.copy()
        cfg=self.config
        env["EXPERIMENT_BENCH"]=self.name
        env["EXPERIMENT_TASK"]=(task or "all") if cfg.get("task_required") else "all"
        pi=self.model["actor"]=="pi05"
        sim="libero" if prepare and self.name.startswith("libero") else cfg["sim"]
        ckpts=self.paths["checkpoints"]
        for key,ref in (("S1",cfg["checkpoint"]),("S2",self.model["reasoner"])):
            value=env.get(key,ckpts[ref]).replace("{task}",task or "all")
            env[key]=str(path(value))
        for key in ("ASSET_ID","PI_CONFIG"):
            if key in env:env[key]=env[key].replace("{task}",task or "all")
        env.setdefault("PI_CONFIG",cfg["pi_config"] or "")
        env["ACTION_DIM"]=str(cfg["action_dim"])
        env["ACTION_HORIZON"]=str(cfg["horizon"])
        env.setdefault("INTERVAL",str(self.model["interval"]))
        env.setdefault("TOKEN_BUDGET",str(self.model["budget"]))
        env.setdefault("OPENPI_DATA_HOME",str(path(self.paths["openpi_cache"])))
        env.setdefault("CONVERTED_DIR",str(WORK/"converted"))
        env.setdefault("TOKENIZERS_PARALLELISM","false")
        env.setdefault("HF_HUB_OFFLINE","1")
        env.setdefault("TORCHDYNAMO_DISABLE","1")
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE","false")
        env.setdefault("OMP_NUM_THREADS","2")
        env["PYTHONDONTWRITEBYTECODE"]="1"
        env["PYTHONNOUSERSITE"]="1"
        env.setdefault("MUJOCO_GL","egl")
        env.setdefault("S1_DEVICE","cuda:0")
        env.setdefault("S2_DEVICE","cuda:1")
        interpreters=self.paths["python"]
        vlm=interpreter("S2_PYTHON",interpreters["vlm"])
        actor=interpreter("S1_PYTHON",interpreters["pi05"] if pi else [vlm])
        simulator=interpreter("SIM_PYTHON",interpreters[sim])
        env.update(S1_PYTHON=actor,S2_PYTHON=vlm,SIM_PYTHON=simulator)
        common=[ROOT,VENDOR/"spar",VENDOR/"fast_rua/src",VENDOR/"fast_rua/harness/src"]
        op=VENDOR/"openpi"
        env["VLM_PATH"]=joined(common)
        env["ACTOR_PATH"]=joined(common+[op/"src",op/"packages/openpi-client/src",op/"examples"]) if pi else joined(common)
        override="TRAIN_BENCH_ROOT" if prepare and self.name.startswith("libero") else "BENCH_ROOT"
        installed=WORK/"simulators"/sim
        repo=path(env.get(override,installed if installed.is_dir() else self.paths["simulators"][sim]))
        env["BENCH_ROOT"]=str(repo)
        extra=[]
        if sim=="robodojo": extra=[repo/"XPolicyLab",VENDOR/"robodojo"]
        if sim=="calvin": extra=[VENDOR/"calvin/calvin_models"]
        if sim.startswith("libero"):
            folder=WORK/"libero_config"/sim
            folder.mkdir(parents=True,exist_ok=True)
            assets=repo/"libero/libero"
            targets=dict(benchmark_root=assets,bddl_files=assets/"bddl_files",init_states=assets/"init_files",
                         datasets=repo/"datasets",assets=assets/"assets")
            tmp=folder/f"{os.getpid()}.tmp"
            tmp.write_text(json.dumps(targets,default=str))
            tmp.replace(folder/"config.yaml")
            env["LIBERO_CONFIG_PATH"]=str(folder)
            env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"]="1"
        sim_paths=[repo,*common,*extra] if sim not in ("calvin","robosuite") else common+extra
        if env.get("SIM_EXTRA_PATH"):sim_paths.append(env["SIM_EXTRA_PATH"])
        env["PYTHONPATH"]=joined(sim_paths)
        return env
