#!/usr/bin/env bash
# Usage: scripts/acc_run.sh NAME [train_cert args...]  -> runs/acc/NAME, log runs/acc/logs/NAME.log (GPU 0)
cd "$(dirname "$0")/.."
name=$1; shift
CUDA_VISIBLE_DEVICES=0 uv run python -W ignore -m certltl.train_cert --domain clean-up --out-dir runs/acc \
    --run-name "$name" "$@" > runs/acc/logs/$name.log 2>&1
tail -3 runs/acc/logs/$name.log
