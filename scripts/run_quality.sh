#!/bin/sh
# Usage (inside the build environment): scripts/run_quality.sh MODEL TEXT OUT [WORKER NWORKERS] [CHUNKS] [THREADS]
# Runs every plan in scripts/quality_plans.txt (lines WORKER, WORKER+N, ...) against the f32 reference.
MODEL=$1; TEXT=$2; OUT=$3; W=${4:-0}; N=${5:-1}; CHUNKS=${6:-128}; TH=${7:-8}
i=0
grep -v '^#' scripts/quality_plans.txt | while IFS= read -r line; do
  [ -z "$line" ] && continue
  if [ $((i % N)) -eq "$W" ]; then
    group=${line%%,*}; plan=${line#*,}
    ./build-linux/ni_ppl --model "$MODEL" --text "$TEXT" --plan "$plan" --ref f32 --chunks "$CHUNKS" --threads "$TH" \
      --out "$OUT.w$W.tmp" 2>/dev/null | sed "s/^/[$group] /"
    sed "s/^{/{\"group\":\"$group\",/" "$OUT.w$W.tmp" >> "$OUT" && rm -f "$OUT.w$W.tmp"
  fi
  i=$((i + 1))
done
