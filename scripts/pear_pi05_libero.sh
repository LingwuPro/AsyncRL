#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export ASYNC_WORKSPACE="${ASYNC_WORKSPACE:-$(dirname "$ROOT")}"
cd "$ROOT/pear_pi05/libero"
original="${PEAR_LIBERO_SOURCE:-$ASYNC_WORKSPACE/AsyncRL}"
stage=eval
if [[ $# -gt 0 && $1 != -* ]]; then stage=$1; shift; fi

# Keep the original worker layout and leave existing installations untouched.
link_resource() {
    if [[ ! -e $2 && ! -L $2 && -e $1 ]]; then ln -s "$1" "$2"; fi
}
mkdir -p work_dirs assets results
link_resource "${PEAR_POLICY_ENV:-$original/.venv}" .venv
link_resource "${PEAR_REASONER_ENV:-$original/.venv-s2}" .venv-s2
link_resource "${PEAR_MODEL:-$original/assets/pear}" assets/pear
link_resource "${PEAR_LIBERO_DATA:-$original/assets/libero}" assets/libero

if [[ $stage == rtx ]]; then
    source env.rtx.sh
    exec python -u run_rtx.py "$@"
fi
source env.sh
export ASYNC_BASE_CHECKPOINT="${ASYNC_BASE_CHECKPOINT:-$ASYNC_WORKSPACE/mr-starvla/work_dirs/astra_deploy/models/checkpoints/pi05_libero}"
export XLA_FLAGS="$XLA_FLAGS --xla_gpu_enable_triton_gemm=false"
export JAX_COMPILATION_CACHE_DIR="$PWD/work_dirs/jax_cache_no_triton"
case "$stage" in
    prepare) exec python -u prepare_anchors.py "$@" ;;
    cache) exec .venv-s2/bin/python -u cache.py "$@" ;;
    reuse)
        # Copy the manifest only. Training consumes the old frozen cache read-only.
        cp -n "$original/work_dirs/data_manifest.json" work_dirs/data_manifest.json
        exit 0 ;;
    pilots) exec python -u run_pilots.py "$@" ;;
    summarize) exec python -u summarize.py "$@" ;;
    server) exec python -u remote_reasoner.py server --slots configs/slots.json --directory "work_dirs/server_$(date +%Y%m%d_%H%M%S)" "$@" ;;
    dashboard) exec python -u dashboard.py "$@" ;;
    train|eval) ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
groups=DA
if [[ $stage == train ]]; then groups=D; fi
seed=0
step=200
native=0
checkpoint=
out=
extra=()
while (( $# )); do
    case "$1" in
        --group|--groups|--condition) groups=$2; shift 2 ;;
        --seed) seed=$2; shift 2 ;;
        --step) step=$2; shift 2 ;;
        --checkpoint) checkpoint=$2; shift 2 ;;
        --out|--output) out=$2; shift 2 ;;
        --native) native=1; shift ;;
        *) extra+=("$1"); shift ;;
    esac
done
if [[ ! $groups =~ ^[DABCE]+$ ]]; then echo 'Expected D, A, B, C or E' >&2; exit 2; fi
if [[ $stage == train ]]; then
    if [[ ! $groups =~ ^[ABCD]$ || $native == 1 ]]; then echo 'Train one of A/B/C/D. E shares D.' >&2; exit 2; fi
    run="${out:-$PWD/work_dirs/runs/${groups}_seed$seed}"
    if [[ ! -d work_dirs/cache && -d $original/work_dirs/cache && ${PEAR_REUSE_CACHE:-0} == 1 ]]; then
        extra+=(--cache "$original/work_dirs/cache")
    fi
    cd "$(realpath "$TMPDIR")"
    exec "$ASYNC_ROOT/.venv/bin/python" -u "$ASYNC_ROOT/train.py" --condition "$groups" --seed "$seed" --output "$run" \
        --checkpoint "${checkpoint:-$ASYNC_BASE_CHECKPOINT}" "${extra[@]}"
fi
if [[ $native == 1 && ( $groups != A || -n $checkpoint ) ]]; then echo 'Use --group A --native without a checkpoint' >&2; exit 2; fi
if [[ -n $checkpoint && ${#groups} -gt 1 && $groups != DE ]]; then echo 'Specify one checkpoint per trained group' >&2; exit 2; fi
batch="${out:-$PWD/results/$(date +%Y%m%d_%H%M%S)_$$}"
for group in D A B C E; do
    [[ $groups == *"$group"* ]] || continue
    [[ $group == E && $groups == *D* ]] && continue
    name="${group}_seed$seed"
    options=()
    if [[ $native == 1 ]]; then
        options+=(--native)
        name="native_$name"
    else
        trained="${group/E/D}_seed$seed"
        file=checkpoint.pkl
        if [[ $step != latest ]]; then printf -v file 'checkpoint-%06d.pkl' "$step"; fi
        default="$PWD/work_dirs/runs/$trained/$file"
        if [[ ! -f $default && $step == 200 ]]; then default="$original/work_dirs/runs/$trained/$file"; fi
        options+=(--checkpoint "${checkpoint:-$default}")
    fi
    if [[ $group == D && $groups == *E* ]]; then options+=(--paired-publication); fi
    dest="$batch/$name"
    if [[ -n $out && ${#groups} == 1 ]]; then dest=$out; fi
    python -u evaluate.py --condition "$group" --seed "$seed" --output "$dest" "${options[@]}" "${extra[@]}"
done
