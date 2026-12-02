#!/bin/bash
# usage: scripts/pdt_launch.sh RUN_NAME [train_pdt.py args...]  -> background run, log in runs/vehicle/pdt/RUN_NAME.log
cd "$(dirname "$0")/.."
name=$1; shift
CUDA_VISIBLE_DEVICES=1 nohup uv run python scripts/train_pdt.py --run-name "$name" "$@" > runs/vehicle/pdt/$name.log 2>&1 &
echo "started $name pid $!"
