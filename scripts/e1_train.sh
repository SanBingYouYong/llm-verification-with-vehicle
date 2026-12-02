#!/usr/bin/env bash
# Vanilla models: tiny MiniT5 (2+2 layers, d=128, no-variance norm) and fine-tuned T5-small, one per domain,
# trained on the seeds + the whole golden train split. -> runs/tiny/<domain>_novar, runs/t5/t5_<domain>_f1.0
set -euo pipefail
cd "$(dirname "$0")/.."
for d in clean-up drone-planning pick-and-place; do
  uv run python -W ignore -m certltl.train_tiny --domain $d --golden-frac 1.0 --norm novar --steps 4000 \
      --out-dir runs/tiny --run-name ${d}_novar
  uv run python -W ignore -m certltl.train_t5 --domain $d --split --golden-frac 1.0 \
      --steps 2000 --batch-size 32 --save-model --out-dir runs/t5 --run-name t5_${d}_f1.0
done
