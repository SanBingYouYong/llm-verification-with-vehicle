#!/usr/bin/env bash
# Synonym data-augmentation baseline (same recipe as runs/tiny/clean-up_novar, + --augment-synonyms), 3 seeds,
# then: accuracy / IBP-certified / PGD-robust (pdt_eval), discrete robust accuracy over all 550 test sentences
# (acc_discrete_all, also for the adversarial PDT models), trusted portfolio on 20 sampled sentences (seed 42).
set -e
cd "$(dirname "$0")/../.."
export PYTHONWARNINGS=ignore
for s in 42 1 2; do
  CUDA_VISIBLE_DEVICES=0 uv run python -m certltl.train_tiny --domain clean-up --golden-frac 1.0 --norm novar \
      --steps 4000 --seed $s --out-dir runs/aug --run-name aug_s$s --augment-synonyms 2>&1 | grep -v INFO
  CUDA_VISIBLE_DEVICES=0 uv run python scripts/pdt_eval.py runs/aug/aug_s$s/model.pt runs/aug/aug_s$s/eval.json 2>&1 | grep -v INFO | tail -1
done
CUDA_VISIBLE_DEVICES=0 uv run python scripts/acc_discrete_all.py runs/tiny/clean-up_novar/model.pt \
    runs/aug/aug_s42/model.pt runs/aug/aug_s1/model.pt runs/aug/aug_s2/model.pt \
    runs/vehicle/pdt/scratch_default3_dl2_lam1/model.pt runs/vehicle/pdt/scratch_default10_dl2_lam1/model.pt \
    runs/vehicle/pdt/ft_default_dl2_lam1/model.pt --out runs/aug/discrete_all.json 2>&1 | grep -v INFO
d=runs/aug/aug_s42
CUDA_VISIBLE_DEVICES=0 uv run python -m certltl.prep --kind mini --model $d/model.pt --domain clean-up --n 20 \
    --out $d/problems.pt 2>&1 | grep -v INFO
CUDA_VISIBLE_DEVICES=0 uv run python scripts/e1_bounds.py $d/problems.pt --out $d/portfolio_semantic.json \
    --region semantic --configs complex:CROWN,lse:IBP --limit 20 > $d/portfolio_semantic.log 2>&1
echo ALL DONE
