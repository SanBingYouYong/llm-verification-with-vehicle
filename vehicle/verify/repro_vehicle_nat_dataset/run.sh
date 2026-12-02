#!/usr/bin/env bash
# Minimal reproduction: vehicle compile queries crashes on a Nat dataset in a comparison.
cd "$(dirname "$0")"
vehicle compile queries -f VNNLibQueries -s spec.vcl -n f:tiny.onnx -d flag:flag.idx -o /tmp/repro_nat_q
echo "--- with Index 2:"
sed 's/flag : Vector Nat 2/flag : Vector (Index 2) 2/' spec.vcl > /tmp/repro_nat_index.vcl
vehicle compile queries -f VNNLibQueries -s /tmp/repro_nat_index.vcl -n f:tiny.onnx -d flag:flag.idx -o /tmp/repro_nat_q2 && ls /tmp/repro_nat_q2
