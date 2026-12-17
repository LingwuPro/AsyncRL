#!/usr/bin/env bash
# Recreate the disposable runtime using the same workspace sibling snapshots as the recorded run.
set -euo pipefail
project=$(realpath "$(dirname "$0")/..")
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$project/../../.." && pwd)}"
export ASYNC_DOJO_PROJECT="$project"
export DOJO_TMP="${DOJO_TMP:-/tmp/asyncrl_dojo}"
export DOJO_RAM="${DOJO_RAM:-/dev/shm/asyncrl_dojo}"
mkdir -p "$DOJO_TMP" "$DOJO_RAM"
cd "$DOJO_TMP"
python "$project/scripts/fetch_pear_protocol.py"
if [[ -e project && $(realpath project) != "$project" ]]; then
    echo 'DOJO_TMP already belongs to a different project.' >&2
    exit 1
fi
if [[ ! -x helpers/bin/uv ]]; then
    python -m pip install --disable-pip-version-check --target helpers 'uv==0.13.15'
fi
uv="$DOJO_TMP/helpers/bin/uv"
export UV_HTTP_TIMEOUT=600 UV_LINK_MODE=copy
export UV_CACHE_DIR="$DOJO_TMP/work_dirs/uv-cache"
export UV_CONCURRENT_DOWNLOADS=6
mkdir -p "$UV_CACHE_DIR"
if [[ ! -x py ]]; then
    "$uv" python install 3.11.15 --install-dir "$PWD/uv-python"
    ln -s "$PWD/uv-python/cpython-3.11-linux-x86_64-gnu/bin/python3.11" py
fi
install_packages() {
    destination="$1"
    index="$2"
    shift 2
    "$uv" pip install --no-cache --target "$destination" --no-deps --python "$(realpath py)" --index-url "$index" "$@"
}
install_packages simlib_b https://pypi.org/simple -r "$project/config/reqsim.txt"
install_packages cudalib https://pypi.org/simple -r "$project/config/reqcuda.txt"
install_packages isaac https://pypi.nvidia.com -r "$project/config/reqisaac.txt"
install_packages pyshared https://download.pytorch.org/whl/cu128 'torch==2.7.0+cu128' 'torchvision==0.22.0+cu128' 'torchaudio==2.7.0+cu128'
"$uv" pip install --no-cache --target demosdeps --no-deps --python "$(command -v python)" 'av==19.1.0'
if [[ ! -f libdeps/usr/lib/x86_64-linux-gnu/libGLU.so.1 ]]; then
    curl -fsSL --retry 3 'https://archive.ubuntu.com/ubuntu/pool/main/libg/libglu/libglu1-mesa_9.0.2-1_amd64.deb' -o work_dirs/libglu.deb
    dpkg-deb -x work_dirs/libglu.deb libdeps
fi
archive="$PROJECT_ROOT/work_dirs/robodojo_ttg_h100_20261019/isaac_extensions_92.tar.gz"
mkdir -p extensions
python - "$project/config/extensions.json" "$archive" <<'PY'
import json,sys,tarfile
from pathlib import Path
names=json.loads(Path(sys.argv[1]).read_text())
with tarfile.open(sys.argv[2],'r:gz') as t:
    t.extractall('extensions',members=[f for f in t if any(f.name==k or f.name.startswith(k+'/') for k in names)],filter='data')
PY
python "$project/scripts/prepare_local.py" --stage

