#!/bin/bash
# Trusted verification of a PDT model on 20 sampled correctly-translated test sentences (synonym box),
# exactly as for runs/cert/*: prep (n 20, sample seed 0) + e1_bounds portfolio CROWN+complex / IBP+lse.
#   scripts/pdt_verify.sh runs/vehicle/pdt/RUN
set -e
cd "$(dirname "$0")/.."
d=$1
export CUDA_VISIBLE_DEVICES=1
uv run python -m certltl.prep --kind mini --model $d/model.pt --domain clean-up --n 20 --out $d/problems.pt
uv run python scripts/e1_bounds.py $d/problems.pt --out $d/portfolio_semantic.json --region semantic \
    --configs complex:CROWN,lse:IBP --limit 20 > $d/portfolio_semantic.log 2>&1
uv run python - "$d" <<'PY'
import json, sys
d = json.load(open(sys.argv[1] + "/portfolio_semantic.json"))
a = [r["certified_eps"] or 0.0 for r in d["results"]]
print(f"{sys.argv[1]}: whole synonym box certified on {sum(x >= 1.0 for x in a)}/{len(a)}, mean alpha {sum(a)/len(a):.3f}, {d['time_s']:.0f}s")
PY
