"""Isolated same-card RoboDojo simulator and policy process environments."""

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

LOCAL = Path(os.environ.get("DOJO_TMP", "/tmp/asyncrl_dojo"))
RAM = Path(os.environ.get("DOJO_RAM", "/dev/shm/asyncrl_dojo"))
PROJ = Path(
    os.environ.get(
        "ASYNC_DOJO_PROJECT",
        Path(__file__).resolve().parents[1]
        if Path(__file__).parent.name == "scripts"
        else (LOCAL / "project").resolve(),
    )
)
WORKSPACE = Path(os.environ.get("PROJECT_ROOT", PROJ.parent))
R = LOCAL / "RoboDojo"
SV = LOCAL / "starvla"
PY = LOCAL / "py"
CKPT = RAM / "model/checkpoints/steps_150000_pytorch_model.pt"
CKPT_SHA = "4491ad58f560a1a355777227a9f0ceeffb8d2cf66a0cad927617eba9787ea8cc"
PROTOCOL = json.loads((PROJ / "config/source_protocol.json").read_text())
PROXY = os.environ.get("ROBODOJO_ASSET_PROXY", "")
IDCD = "/usr/share/vulkan/icd.d/nvidia_icd.json"
NATIVE_CAMS = ("head", "left_wrist", "right_wrist")
LABEL = "b22_150k"
INFO = f"ckpt_name={LABEL},action_type=joint"


def atomic(p, data):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    f = p.with_name(p.name + f".tmp.{os.getpid()}.{time.time_ns()}")
    f.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(f, p)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def link(src, dst):
    if not dst.is_symlink() and not dst.exists():
        dst.symlink_to(src)
    if dst.resolve() != src.resolve():
        raise ValueError(f"Unexpected link {dst}")


def gpu_map():
    os.environ["VK_ICD_FILENAMES"] = IDCD
    os.environ["XDG_RUNTIME_DIR"] = str(LOCAL)
    raw = subprocess.check_output(["vulkaninfo", "--summary"], text=True, stderr=subprocess.DEVNULL)
    devices = re.findall(r"deviceUUID\s*=\s*([\da-f-]+)", raw, re.I)
    physical = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,memory.total,name", "--format=csv,noheader,nounits"],
        text=True,
    )
    mapped = {}
    for row in physical.strip().splitlines():
        i, uid, pci, mem, name = [x.strip() for x in row.split(",")]
        ident = uid.removeprefix("GPU-")
        if devices.count(ident) != 1:
            raise ValueError(f"GPU {uid} not uniquely mapped in {devices}")
        mapped[i] = dict(
            cuda=i, uuid=uid, vulkan=devices.index(ident), kit=int(i), pci=pci, mib=int(mem), name=name
        )
    return mapped


def setup():
    link(RAM / "Assets", R / "Assets")
    if (LOCAL / "pyshared").is_dir() and (LOCAL / "cudalib/nvidia").exists():
        link(LOCAL / "cudalib/nvidia", LOCAL / "pyshared/nvidia")
    for filename in ("config.yaml", "config.full.yaml"):
        p = RAM / "model" / filename
        original = (WORKSPACE / "work_dirs/robodojo_b22/model" / filename).read_text()
        template, count = re.subn(
            r"(?m)^(\s*base_vlm:\s*).*$", lambda m: m.group(1) + str(RAM / "Qwen3.5-4B-Action"), original
        )
        if count != 1:
            raise ValueError(f"unexpected number of base_vlm entries {count} in {filename}")
        p.write_text(template)
    # The absolute path in these generated robot configurations is local to the source host.
    for path in (RAM / "Assets/Robots").glob("*/curobo.yml"):
        path.write_text(path.read_text().replace(str(WORKSPACE / "RoboDojo"), str(R)))
    g = gpu_map()
    atomic(LOCAL / "gpu.json", g)
    atomic(PROJ / "config/gpu.json", g)
    print("NVIDIA -> Vulkan", {k: v["vulkan"] for k, v in g.items()})


def env(name, gpu, sim=False):
    # Report the actual physical mapping in the per-process manifest.
    e = {
        k: v
        for k, v in os.environ.items()
        if not k.lower().endswith("_proxy")
        and k
        not in (
            "LD_PRELOAD",
            "EVAL_NUM",
            "ROBODOJO_LAYOUT_START",
            "DEBUG_MODE",
            "ROBODOJO_RUN_ID",
            "PYTHONHOME",
            "VIRTUAL_ENV",
            "CONDA_PREFIX",
            "DISPLAY",
            "CUDA_VISIBLE_DEVICES",
            "VK_DRIVER_FILES",
        )
    }
    base = LOCAL / "instances" / name
    home = base / "home"
    tmp = base / "tmp"
    xdg = base / "run"
    for path in (home / ".cache/ov", tmp, xdg, base / "cwd", base / "cuda", base / "triton", base / "shader"):
        path.mkdir(exist_ok=True, parents=True)
    os.chmod(xdg, 0o700)
    if sim:
        link(RAM / "textures", home / ".cache/ov/texturecache")
    loaded = json.loads((LOCAL / "gpu.json").read_text())[str(gpu)]
    e.update(
        HOME=str(home),
        TMPDIR=str(tmp),
        XDG_RUNTIME_DIR=str(xdg),
        XDG_CACHE_HOME=str(home / ".cache"),
        VK_ICD_FILENAMES=IDCD,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=loaded["uuid"],
        CUDA_CACHE_PATH=str(base / "cuda"),
        TRITON_CACHE_DIR=str(base / "triton"),
        __GL_SHADER_DISK_CACHE_PATH=str(base / "shader"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        TOKENIZERS_PARALLELISM="false",
        TORCHINDUCTOR_COMPILE_THREADS="1",
        PYTHONHASHSEED="0",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HOME=str(LOCAL / "hf"),
        TORCH_HOME=str(LOCAL / "torch"),
        NO_ALBUMENTATIONS_UPDATE="1",
        OMNI_KIT_ACCEPT_EULA="YES",
        NO_PROXY="127.0.0.1,localhost,::1",
        no_proxy="127.0.0.1,localhost,::1",
        PATH=f"{LOCAL}/tools:{LOCAL}/uv-python/cpython-3.11-linux-x86_64-gnu/bin:{e.get('PATH', '')}",
    )
    cuda = LOCAL / "cudalib"
    torch = LOCAL / "pyshared"
    site = LOCAL / "simlib_b"
    lib = (
        [str(LOCAL / "libdeps/usr/lib/x86_64-linux-gnu")]
        + [str(path) for path in sorted((cuda / "nvidia").glob("*/lib"))]
        + [str(cuda / "cusparselt/lib"), str(torch / "torch/lib"), str(site / "cmeel.prefix/lib"), "/usr/lib64"]
    )
    e["LD_LIBRARY_PATH"] = ":".join(lib + [e.get("LD_LIBRARY_PATH", "")])
    paths = [R, R / "XPolicyLab", torch, cuda]
    if sim:
        if PROXY:
            e.update(HTTP_PROXY=PROXY, HTTPS_PROXY=PROXY, http_proxy=PROXY, https_proxy=PROXY)
        lab = R / "third_party/IsaacLab/source"
        paths += [
            site,
            site / "cmeel.prefix/lib/python3.11/site-packages",
            lab / "isaaclab",
            lab / "isaaclab_assets",
            R / "third_party/curobo",
            LOCAL / "isaac",
        ]
    else:
        paths = [SV, LOCAL / "policy"] + paths + [site]
    e["PYTHONPATH"] = ":".join(map(str, paths))
    return e


def cases():
    out = []
    for seed in range(3):
        for dim, tasks in PROTOCOL["dimensions"].items():
            for name in tasks:
                pair = dim == "Generalization"
                for task in [name, name + "_random"] if pair else [name]:
                    out.append(
                        dict(
                            seed=seed,
                            dim=dim,
                            base=name,
                            task=task,
                            episodes=25 if pair else 50,
                            key=f"s{seed}_{task}",
                        )
                    )
    if (
        len(out),
        len({c["key"] for c in out}),
        sum(c["episodes"] for c in out),
        len({c["base"] for c in out}),
    ) != (162, 162, 6300, 42):
        raise ValueError("protocol mismatch")
    return out


def manifest():
    files = {}
    for c in cases():
        layout = RAM / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(c["seed"])
        t = c["task"]
        ids = sorted(
            int(f.stem.rsplit("_", 1)[1])
            for f in layout.glob(t + "_*.json")
            if re.fullmatch(re.escape(t) + r"_\d+\.json", f.name)
        )
        if len(ids) < c["episodes"]:
            raise ValueError(f"missing layouts {c} count={len(ids)}")
        digest = hashlib.sha256()
        for i in ids[: c["episodes"]]:
            digest.update((layout / f"{t}_{i}.json").read_bytes())
        files[c["key"]] = dict(
            layout_indices=ids[: c["episodes"]], available=len(ids), sha256=digest.hexdigest()
        )
    digest = sha(CKPT)
    if digest != CKPT_SHA:
        raise ValueError("wrong checkpoint")
    data = dict(
        cases=cases(),
        layout=files,
        checkpoint_sha256=digest,
        base_sha256=sha(RAM / "Qwen3.5-4B-Action/model.safetensors"),
        dataset_statistics_sha256=sha(RAM / "model/dataset_statistics.json"),
        model_config_sha256=sha(RAM / "model/config.full.yaml"),
        source_hashes={
            str(p.relative_to(LOCAL)): sha(p)
            for d in (R, SV)
            for p in sorted(d.rglob("*"))
            if p.suffix in {".py", ".json", ".yaml", ".yml", ".kit"} and p.is_file()
        },
        source_revisions={
            n: subprocess.check_output(
                ["git", "-C", str(WORKSPACE / n), "rev-parse", "HEAD"], text=True
            ).strip()
            if (WORKSPACE / n / ".git").exists()
            else "snapshot-by-sha256"
            for n in ("RoboDojo", "RoboDojo/XPolicyLab", "starvla")
        },
        hardware=json.loads((LOCAL / "gpu.json").read_text()),
        asset_revision="35efbc7dedfdbeeb6e95fb749bd885d73d483e41",
        n_envs=10,
        random_cap=5,
        action_type="14 absolute interleaved ARX X5 joint targets, q99",
        horizon=50,
        execute=16,
        dtype="bf16",
        denoising_steps=10,
        seed_ids=[0, 1, 2],
    )
    atomic(PROJ / "config/manifest.json", data)
    print(
        "protocol verified",
        len(files),
        "cases",
        sum(c["episodes"] for c in data["cases"]),
        "episodes",
        data["source_revisions"],
    )


if __name__ == "__main__":
    setup()
    if "--manifest" in sys.argv:
        manifest()
