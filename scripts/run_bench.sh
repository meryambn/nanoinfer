#!/bin/sh
# Speed grid: prompt processing (512 tokens) and generation (128 tokens), best of 3, per plan and thread count.
# usage: run_bench.sh BUILD_DIR MODEL OUT
set -e
B=$1; M=$2; OUT=$3
for t in 1 4 8; do
  for p in f32 q8:g32 q8:g32,a8 q4:g32 q4:g32,a8 q4a:g32,a8; do
    "$B/ni_bench" --model "$M" --plan "$p" --threads "$t" --reps 3 --out "$OUT"
  done
done
