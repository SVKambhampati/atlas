#!/usr/bin/env bash
# Native ablations on the real 100K vectors: one optimization off at a time, pure C++ (no Python).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/ablation
for cfg in "on on on" "on on off" "off on on" "on off on"; do
  set -- $cfg
  build/atlas_bench --base artifacts/full/products.f32 --queries artifacts/full/queries_test.f32 --dim 384 \
    --M 16 --efc 100 --ef 32,64,128 --threads 1,8 --simd $1 --reuse $2 --batched $3 \
    --out results/ablation/simd-$1_reuse-$2_batched-$3.json > /dev/null
  echo "done simd=$1 reuse=$2 batched=$3"
done
