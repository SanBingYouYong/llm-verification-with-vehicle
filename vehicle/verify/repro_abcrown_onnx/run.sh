#!/usr/bin/env bash
# Reproduce: both networks error in alpha-beta-CROWN's PGD attack (batch of restarts).
cd "$(dirname "$0")"
ABCROWN_ROOT=${ABCROWN_ROOT:-../../../../alpha-beta-CROWN}
VNNLIB_ABCROWN=${VNNLIB_ABCROWN:-../../../../vnnlib-abcrown/bin/vnnlib-abcrown}
$ABCROWN_ROOT/.venv/bin/python make.py 2>/dev/null
export VNNLIB_ABCROWN_INPUT_SPLIT_MAX=0  # default config (PGD, alpha-CROWN), not input splitting
for n in reshape add; do
  echo "=== $n.onnx"
  ABCROWN_ROOT=$ABCROWN_ROOT $VNNLIB_ABCROWN verify query.vnnlib --network f=$n.onnx --timeout 60 2>&1 | grep -E "RuntimeError|^(sat|unsat|unknown|timed-out)" | head -3
done
