"""Build or verify the X5 runtime from a read-only workspace. Never edit the upstream repos."""

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from runtime import LOCAL, PROJ, RAM, R, atomic, cases, gpu_map, link, sha
from stage import ROOT, stage
from stage import main as stage_group

CONFIG = PROJ / "config"
MODELS = json.loads((CONFIG / "models.json").read_text())
PI_SOURCE = PROJ.parent / "work_dirs/robodojo_pi05"
OP_SOURCE = PROJ.parent / "RoboDojo/XPolicyLab/policy/Pi_05/openpi"
ASYNC_SOURCE = PROJ.parent / "AsyncRL"
PEAR_SOURCE = ASYNC_SOURCE / "assets/pear"


def prepare():
    """Read-only workspace sources -> disposable working tree, CUDA dependencies and staged models."""
    assert ROOT.resolve() == PROJ.parent.resolve(), (
        "set PROJECT_ROOT to the directory containing RoboDojo and AsyncRL"
    )
    LOCAL.mkdir(parents=True, exist_ok=True)
    RAM.mkdir(parents=True, exist_ok=True)
    for src, dst in [(PROJ, "project"), (PI_SOURCE, "pi05"), (OP_SOURCE, "op"), (ASYNC_SOURCE, "source")]:
        link(src, LOCAL / dst)
    for p in (PROJ / "scripts").glob("*.py"):
        if p.resolve() != (LOCAL / p.name).resolve():
            shutil.copy2(p, LOCAL / p.name)
    for k in ("env_pear.sh", "env_pi.sh", "train_env.sh"):
        shutil.copy2(PROJ / "scripts" / k, LOCAL / k)
    (LOCAL / "tools").mkdir(exist_ok=True)
    shutil.copy2(PROJ / "scripts/ffmpeg", LOCAL / "tools/ffmpeg")
    (LOCAL / "tools/ffmpeg").chmod(0o750)
    for what in ("sources", "assets", "textures"):
        stage_group(what)
    link(RAM / "Assets", R / "Assets")
    link(LOCAL / "cudalib/nvidia", LOCAL / "pyshared/nvidia")
    for p in (RAM / "Assets/Robots").glob("*/curobo.yml"):
        assert not p.is_symlink()
        p.write_text(p.read_text().replace(str(PROJ.parent / "RoboDojo"), str(R)))
    d = R / "XPolicyLab/policy/AsyncRL"
    d.mkdir(exist_ok=True, parents=True)
    (d / "__init__.py").touch()
    for k in ("deploy.py", "deploy.yml"):
        shutil.copy2(PROJ / "scripts" / k, d / k)
    for k in json.loads((CONFIG / "extensions.json").read_text()):
        ext = LOCAL / "extensions" / k
        assert ext.is_dir(), ext
        link(ext, LOCAL / "isaac/isaacsim/extscache" / ext.name)
    stage(OP_SOURCE, LOCAL / "openpi", dirs=["src", "packages/openpi-client/src"])
    sites = json.loads((CONFIG / "localized_pkgs.json").read_text())
    packages = OP_SOURCE / ".venv/lib/python3.11/site-packages"
    stage(packages, LOCAL / "openpi_deps", dirs=sites["openpi_deps"], ignore={"tests"})
    for file in packages.iterdir():
        dst = LOCAL / "openpi_deps" / file.name
        if file.exists() and not dst.exists() and not dst.is_symlink():
            dst.symlink_to(file)
    stage(ASYNC_SOURCE / ".venv-s2/lib/python3.12/site-packages", LOCAL / "pear_lib", dirs=sites["pear_lib"])
    stage(
        PI_SOURCE / "pi05_jax_60k",
        RAM / "pi05",
        dirs=["params", "assets", "SHA256SUMS", "README.md", "openpi.json"],
    )
    stage(PEAR_SOURCE, RAM / "pear", dirs=list(MODELS["pear_files_sha256"]))
    current = gpu_map()
    benchmark = CONFIG / "benchmark.json"
    record = json.loads(benchmark.read_text())
    if not record["hardware"]:
        # The portable bundle omits machine-specific UUIDs. Bind them once on a new staged copy.
        assert not any((PROJ / "results").glob("*/s*/verified.json"))
        record["hardware"] = current
        atomic(benchmark, record)
    assert current == record["hardware"], "GPU identity changed; use a fresh export for a new host"
    atomic(LOCAL / "gpu.json", current)


def check_weights():
    """Return verified file hashes, including the source for optional read-only shared weight mapping."""
    records = []
    for role in ("pi05", "pear"):
        for key, h in MODELS[role + "_files_sha256"].items():
            records.append((RAM / role / key, h))
            if role == "pear" and key.endswith(".safetensors"):
                records.append((PEAR_SOURCE / key, h))
    records.append((PI_SOURCE / "openpi_cache/big_vision/paligemma_tokenizer.model", MODELS["tokenizer"]))

    def check(rec):
        path, expected = rec
        before = path.stat()
        actual = sha(path)
        assert actual == expected and before.st_mtime_ns == path.stat().st_mtime_ns, path
        print("verified", path.name, actual, flush=True)
        return str(path), dict(sha256=actual, size=before.st_size, mtime=before.st_mtime_ns)

    with ThreadPoolExecutor(3) as pool:
        return dict(pool.map(check, records))


def verify_runtime():
    """Re-check GPU identity, official layout counts and model manifests. No simulator is launched."""
    assert cases() == json.loads((CONFIG / "benchmark.json").read_text())["cases"]
    current = gpu_map()
    assert current == json.loads((LOCAL / "gpu.json").read_text())
    assert len(current) == 8
    for d in [
        "isaac/isaacsim",
        "cudalib/nvidia",
        "simlib_b",
        "pyshared/torch",
        "openpi_deps",
        "pear_lib/transformers",
        "RoboDojo/XPolicyLab/policy/AsyncRL",
        "openpi/src/openpi",
        "demosdeps/av",
        "libdeps/usr/lib/x86_64-linux-gnu",
    ]:
        assert (LOCAL / d).is_dir(), d
    manifest = check_weights()
    atomic(LOCAL / "checked_weights.json", manifest)
    atomic(PROJ / "logs/weights_checked.json", manifest)
    print("PASS staged models and hardware", len(manifest), len(current), flush=True)


def cache_shard(src, dst, source_info, dest_info, expected):
    """Replace a read-only weight link atomically after verifying a private local copy."""
    assert src.is_file() and dst.is_symlink() and dst.resolve() == src.resolve()
    before = src.stat()
    assert source_info["sha256"] == dest_info["sha256"] == expected
    assert (
        before.st_size == source_info["size"] == dest_info["size"]
        and before.st_mtime_ns == source_info["mtime"]
    )
    t = time.monotonic()
    block = 16 * 1024**2
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".loading_") as root:
        tmp = Path(root) / dst.name
        with src.open("rb") as reader, tmp.open("xb") as writer:

            def transfer(offset):
                """Read a disjoint region, allowing for short reads on shared storage."""
                end = min(offset + block, before.st_size)
                while offset < end:
                    data = os.pread(reader.fileno(), end - offset, offset)
                    if not data or os.pwrite(writer.fileno(), data, offset) != len(data):
                        raise OSError("Short weight shard transfer")
                    offset += len(data)

            with ThreadPoolExecutor(4) as pool:
                for _ in pool.map(transfer, range(0, before.st_size, block)):
                    pass
        assert tmp.stat().st_size == before.st_size and sha(tmp) == expected
        after = src.stat()
        assert after.st_size == before.st_size and after.st_mtime_ns == before.st_mtime_ns
        assert dst.is_symlink() and dst.resolve() == src.resolve()
        # Preserve the verified local timestamp used for the reverse transition.
        os.utime(tmp, ns=(time.time_ns(), dest_info["mtime"]))
        assert tmp.stat().st_mtime_ns == dest_info["mtime"]
        os.replace(tmp, dst)
    print("cached", dst.name, before.st_size, expected, round(time.monotonic() - t, 2), "s", flush=True)


def cache_weights():
    """Warm the two PEAR shards when the previous wave drains. No running policy or simulator is reconfigured."""
    checked = json.loads((LOCAL / "checked_weights.json").read_text())
    for name, h in MODELS["pear_files_sha256"].items():
        if not name.endswith(".safetensors"):
            continue
        src, dst = PEAR_SOURCE / name, RAM / "pear" / name
        if not dst.is_symlink():
            assert sha(dst) == h
            continue
        stats = Path("/sys/fs/cgroup/memory/memory.stat")
        if stats.exists():
            used = sum(
                int(line.split()[1])
                for line in stats.read_text().splitlines()
                if line.startswith(("rss ", "shmem "))
            )
            limit = int(stats.with_name("memory.limit_in_bytes").read_text())
            if used + src.stat().st_size + 46_000_000_000 > limit:
                print("defer weight staging", name, "resident", used, "limit", limit, flush=True)
                return
        cache_shard(src, dst, checked[str(src)], checked[str(dst)], h)
    print("PASS all PEAR weight shards local", flush=True)


def share_weights():
    """Replace only disposable copies with symlinks to byte-identical original weights after model loading."""
    checked = json.loads((LOCAL / "checked_weights.json").read_text())
    for k in MODELS["pear_files_sha256"]:
        if not k.endswith(".safetensors"):
            continue
        src = PEAR_SOURCE / k
        dst = RAM / "pear" / k
        if dst.is_symlink():
            assert dst.resolve() == src.resolve()
            continue
        for p in (src, dst):
            stamp = checked[str(p)]
            info = p.stat()
            assert stamp["sha256"] == MODELS["pear_files_sha256"][k]
            assert info.st_size == stamp["size"] and info.st_mtime_ns == stamp["mtime"]
        assert dst.is_file() and dst.parent.resolve() == (RAM / "pear").resolve()
        tmp = dst.with_suffix(".shared")
        tmp.symlink_to(src)
        os.replace(tmp, dst)
        print("shared read-only weights", k, src.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", action="store_true")
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--share-weights", action="store_true")
    storage.add_argument("--cache-weights", action="store_true")
    args = parser.parse_args()
    if args.stage:
        prepare()
    if args.share_weights:
        share_weights()
    elif args.cache_weights:
        cache_weights()
    else:
        verify_runtime()
