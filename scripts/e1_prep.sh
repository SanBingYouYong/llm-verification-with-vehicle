#!/usr/bin/env bash
# Verification problems (50 correctly translated test sentences per domain, sample seed 0) for scripts/e1_bounds.sh,
# and 8 for T5-small on clean-up. -> runs/e1/problems/*.pt
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/e1/problems
for d in clean-up drone-planning pick-and-place; do
  uv run python -W ignore -m certltl.prep --kind mini --model runs/tiny/${d}_novar/model.pt --domain $d --n 50 \
      --out runs/e1/problems/novar_$d.pt
done
uv run python -W ignore -m certltl.prep --kind t5 --model runs/t5/t5_clean-up_f1.0/model --domain clean-up --n 8 \
    --out runs/e1/problems/t5_clean-up.pt
