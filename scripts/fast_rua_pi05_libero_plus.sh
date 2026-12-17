#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
EXP="$ROOT/fast_rua_pi05/libero_plus"
case "${1:-eval}" in
    train) shift; exec "${PYTHON:-python3}" "$EXP/train.py" "$@" ;;
    prepare) shift; exec "${PYTHON:-python3}" "$EXP/prepare.py" "$@" ;;
    eval) if (( $# )); then shift; fi ;;
esac
exec "${PYTHON:-python3}" "$EXP/eval.py" "$@"
