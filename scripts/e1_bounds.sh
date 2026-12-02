#!/usr/bin/env bash
# Largest CROWN-certified eps and smallest PGD eps per sentence, vanilla tiny models (figure gap).
# Usage: scripts/e1_bounds.sh [LIMIT]   (problems from scripts/e1_prep.sh)
set -e
cd "$(dirname "$0")/.."
LIMIT=${1:-50}
mkdir -p runs/e1/bounds
for d in clean-up drone-planning pick-and-place; do
  uv run python scripts/e1_bounds.py runs/e1/problems/novar_$d.pt \
      --out runs/e1/bounds/novar_${d}_crown.json --limit $LIMIT 2>&1 | grep -v "it/s\|Batched CROWN\|warn\|sparse_C"
done
# T5-small, 8 sentences: ~14 h on one 24 GB GPU. Our run tried a fixed eps grid in increasing order
# (--eps-grid) with batched CROWN (--crown-batch, which needs AUTOLIRPA_USE_FULL_C=1). The grid and batch size
# below are suggestions: the exact values were not logged (the certified eps were 1e-4 and 2e-4).
AUTOLIRPA_USE_FULL_C=1 uv run python scripts/e1_bounds.py runs/e1/problems/t5_clean-up.pt \
    --out runs/e1/bounds/t5_clean-up_crown.json --eps-grid 0.0001,0.0002,0.0005,0.001 --crown-batch 4096
