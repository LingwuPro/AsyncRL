#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT="${PROJECT_ROOT:-$(dirname "$ROOT")}"
export ASYNC_DOJO_PROJECT="$ROOT/pear_pi05/robodojo"
export DOJO_TMP="${DOJO_TMP:-/tmp/asyncrl_pear_dojo_$UID}"
export DOJO_RAM="${DOJO_RAM:-/dev/shm/asyncrl_pear_dojo_$UID}"
export PEAR_DOJO_D="${PEAR_DOJO_D:-$PROJECT_ROOT/AsyncRL-RoboDojo/checkpoints/pi05_D}"
export PYTHONDONTWRITEBYTECODE=1 DEBUG_MODE=1
stage=eval
if [[ $# -gt 0 && $1 != -* ]]; then stage=$1; shift; fi
cd "$ASYNC_DOJO_PROJECT"
mkdir -p logs cache results
if [[ $stage == bootstrap ]]; then
    exec bash scripts/bootstrap_runtime.sh
fi
if [[ $stage == report ]]; then
    exec python -u scripts/report_metrics.py "$@"
fi
if [[ ! -L $DOJO_TMP/project || $(realpath "$DOJO_TMP/project") != "$ASYNC_DOJO_PROJECT" ]]; then
    echo "Initialize this project's Isaac runtime with bash scripts/pear_pi05_robodojo.sh bootstrap" >&2
    exit 2
fi
cd "$DOJO_TMP"
groups=DA
if [[ $stage != eval ]]; then groups=D; fi
args=()
while (( $# )); do
    case "$1" in
        --group|--groups|--mode) groups=$2; shift 2 ;;
        *) args+=("$1"); shift ;;
    esac
done
if [[ ! $groups =~ ^[DABCE]+$ ]]; then echo 'Expected D, A, B, C or E' >&2; exit 2; fi
case "$stage" in
    fetch) exec python -u fetch_data.py "${args[@]}" ;;
    prepare)
        export PYTHONPATH="$PWD/demosdeps"
        python -u dojo_data.py --per-task 12
        exec python -u audit_data.py --per-task 12 "${args[@]}" ;;
    evidence)
        export PYTHONPATH="$PWD/demosdeps"
        exec python -u episode_trace.py --mode "$groups" "${args[@]}" ;;
    cache)
        source env_pear.sh
        export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
        exec python -u cache_queue.py --per-task 12 "${args[@]}" ;;
    drain) touch project/cache/DRAIN; exit 0 ;;
    pair|train|select)
        if [[ ! $groups =~ ^[DBC]$ ]]; then echo 'One training group required. E uses D.' >&2; exit 2; fi
        export PEAR_TRAIN_GROUP=$groups
        case "$stage" in
            pair) exec python -u pairing.py --per-task 12 "${args[@]}" ;;
            train) source train_env.sh; exec ./py -u train_adapter.py "${args[@]}" ;;
            select) exec python -u select_ema.py ;;
        esac ;;
    eval)
        for group in D A B C E; do
            [[ $groups == *"$group"* ]] || continue
            if [[ $group == A ]]; then
                placement=(--gpus 2 --slot-start 25)
            else
                placement=(--gpus 0,1,2,3,2,7,1,7,0 --pear 4,5,6 --slot-start 10)
            fi
            python -u suite_prefix.py --mode "$group" "${placement[@]}" "${args[@]}"
        done ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
