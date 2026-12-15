"""Stage read-only sources, checkpoints and assets to local storage without modifying upstream."""

import concurrent.futures as cf
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
TMP = Path(os.environ.get("DOJO_TMP", "/tmp/asyncrl_dojo"))
RAM = Path(os.environ.get("DOJO_RAM", "/dev/shm/asyncrl_dojo"))
rd = ROOT / "RoboDojo"
sv = ROOT / "starvla"
b22 = ROOT / "work_dirs" / "robodojo_b22"


def stage(src, dst, n=12, dirs=None, ignore=()):
    start = time.monotonic()
    dst.mkdir(parents=True, exist_ok=True)
    files = 0
    size = 0

    def work(pair):
        src, dst = pair
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            return [
                (src / x, dst / x)
                for x in os.listdir(src)
                if x not in {".git", "__pycache__", ".pytest_cache", ".venv", "node_modules", ".ruff_cache"}
                and x not in ignore
            ]
        dst.parent.mkdir(parents=True, exist_ok=True)
        st = src.stat()
        if not dst.exists() or st.st_size != dst.stat().st_size or dst.stat().st_mtime_ns != st.st_mtime_ns:
            temp = dst.with_name(dst.name + ".copying")
            shutil.copy2(src, temp)
            os.replace(temp, dst)
        return st.st_size

    todo = [(src / x, dst / x) for x in dirs] if dirs else [(src, dst)]
    with cf.ThreadPoolExecutor(n) as pool:
        while todo:
            batch = todo
            todo = []
            for item in pool.map(work, batch):
                if isinstance(item, list):
                    todo += item
                else:
                    files += 1
                    size += item
            print(
                src,
                "files",
                files,
                "bytes",
                size,
                "sec",
                round(time.monotonic() - start, 1),
                "next",
                len(todo),
                flush=True,
            )


def main(what):
    if what == "sources":
        stage(
            rd,
            TMP / "RoboDojo",
            dirs=[
                "src",
                "env",
                "env_cfg",
                "utils",
                "task",
                "scripts",
                "XPolicyLab/__init__.py",
                "XPolicyLab/model_template.py",
                "XPolicyLab/policy/__init__.py",
                "XPolicyLab/policy/starVLA/deploy.py",
                "XPolicyLab/policy/starVLA/__init__.py",
                "XPolicyLab/policy/Pi_05/deploy.py",
                "XPolicyLab/policy/Pi_05/__init__.py",
                "XPolicyLab/client_server",
                "XPolicyLab/utils",
                "XPolicyLab/policy/starVLA/deploy.yml",
                "XPolicyLab/policy/Pi_05/deploy.yml",
                "third_party/IsaacLab/apps",
                "third_party/IsaacLab/source",
                "third_party/IsaacLab/VERSION",
                "third_party/curobo/curobo",
            ],
            ignore={"test", "tests", "test_data", "docs"},
        )
    elif what == "assets":
        stage(rd / "Assets", RAM / "Assets", n=14)
    elif what == "textures":
        stage(ROOT / "robodojo_cache" / "ov" / "texturecache", RAM / "textures", n=6)
    elif what == "star":
        stage(
            sv,
            TMP / "starvla",
            dirs=[
                "starVLA",
                "examples/Robotwin/eval_files",
                "examples/RoboDojo/train_files",
                "examples/RoboDojo/eval_files",
                "deployment",
            ],
            ignore={".cache", "__pycache__"},
        )
    elif what == "policy":
        src = b22 / "starvla_qwen35_v2_sm120/lib/python3.11/site-packages"
        dirs = [
            "transformers",
            "diffusers",
            "fla",
            "qwen_vl_utils",
            "flash_attn",
            "flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so",
            "safetensors",
            "accelerate",
            "einops",
            "websockets",
            "huggingface_hub",
            "omegaconf",
            "PIL",
            "packaging",
            "tokenizers",
            "peft",
            "timm",
            "msgpack",
            "msgpack_numpy.py",
            "h5py",
            "h5py.libs",
            "numpy",
            "numpy.libs",
            "pydantic",
            "pydantic_core",
            "yaml",
            "pillow.libs",
            "scipy",
            "scipy.libs",
            "regex",
            "typing_extensions.py",
            "tqdm",
            "cv2",
            "opencv_python.libs",
            "opencv_python_headless.libs",
            "requests",
            "charset_normalizer",
            "idna",
            "urllib3",
            "certifi",
            "setuptools",
            "aiohttp",
            "rich",
            "attrs",
            "pyarrow",
            "importlib_metadata",
            "pygments",
            "sklearn",
            "scikit_learn.libs",
            "torchcodec",
            "decord",
            "av",
            "av.libs",
            "filelock",
        ]
        dirs = [x for x in dirs if (src / x).exists()]
        stage(src, TMP / "policy", dirs=dirs, n=16, ignore={"tests"})
        for item in src.iterdir():
            target = TMP / "policy" / item.name
            if (
                not target.exists()
                and not target.is_symlink()
                and not (item.is_symlink() and str(os.readlink(item)).startswith("/opt/"))
            ):
                target.symlink_to(item)
    elif what == "checkpoints":
        stage(
            b22,
            RAM,
            dirs=[
                "Qwen3.5-4B-Action",
                "model/checkpoints",
                "model/config.yaml",
                "model/config.full.yaml",
                "model/dataset_statistics.json",
            ],
        )
    else:
        raise ValueError(what)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        main(key)
