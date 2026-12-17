"""Materialize a pinned LIBERO simulator in work_dirs, without any policy weights."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party"
INSTALL = VENDOR / "fast_rua/scripts/install"
VERSIONS = dict(line.split("=",1) for line in (INSTALL/"versions.env").read_text().splitlines()
                if line.startswith(("LIBERO_PRO_", "LIBERO_PLUS_")))


def materialize(sim, local):
    source = json.loads((VENDOR/"sources.json").read_text())[sim]
    base = ROOT/"work_dirs/simulators"
    base.mkdir(parents=True,exist_ok=True)
    dest = base/sim
    if dest.exists():
        raise FileExistsError(f"Existing simulator retained at {dest}")
    with TemporaryDirectory(dir=base) as scratch:
        repo = Path(scratch)/sim
        repo.mkdir()
        def git(*args):
            subprocess.run(["git", *args],cwd=repo,check=True)
        git("init","-q")
        git("remote","add","origin",source["url"])
        git("fetch","--depth=1","origin",source["commit"])
        git("checkout","--detach","FETCH_HEAD")
        package = repo/"libero/libero"
        if sim!="libero":
            pro = sim=="libero_pro"
            if local is None:
                from huggingface_hub import snapshot_download
                prefix = "LIBERO_PRO_TASKS" if pro else "LIBERO_PLUS_ASSETS"
                local = Path(snapshot_download(repo_id=VERSIONS[prefix+"_REPO"],repo_type="dataset",
                        revision=VERSIONS[prefix+"_REVISION"],
                        allow_patterns=["bddl_files/*","init_files/*"] if pro else ["assets.zip"]))
            tool = INSTALL/"sim"/sim
            if pro:
                args = [tool/"place_tasks.py","--download",local,"--checksums",tool/"tasks.sha256","--destination",package]
            else:
                args = [tool/"unpack_assets.py","--archive",local/"assets.zip","--destination",package/"assets"]
            subprocess.run([sys.executable,*args],check=True)
        repo.rename(dest)
        print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim",choices=["libero","libero_pro","libero_plus"])
    parser.add_argument("--local",type=Path,help="Already downloaded dataset directory")
    args = parser.parse_args()
    materialize(args.sim,args.local)
