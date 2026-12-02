#!/usr/bin/env bash
# Alternating cold runs of the complete pilot: baseline, candidate, baseline, candidate...
# (perf branch; not product code). Each stage is a fresh process, each run a fresh output
# directory (no application cache). The baseline runs from a worktree at its commit, the
# candidate from this checkout; both read the same workspace (configs, data, .env).
#
#   tools/bench_alternate.sh <baseline worktree> <rounds> <tag> [--set key=value ...]
#   tools/bench_alternate.sh ../bfcv-baseline-a970d04 3 seek --set runtime.video_reader=seek
#
# Writes outputs/bench/alt_<tag>_<i>_{base,cand}/bench.json, then each run's warm report
# (a second report run over its own after-kick cache) as report_warm in the same card.
set -euo pipefail
baseline="$(cd "$1" && pwd)"; rounds="$2"; tag="$3"; shift 3
workspace="$(pwd)"
for i in $(seq 1 "$rounds"); do
  for arm in base cand; do
    run="$workspace/outputs/bench/alt_${tag}_${i}_${arm}"
    if [ "$arm" = base ]; then
      (cd "$baseline" && BFCV_WORKSPACE="$workspace" uv run --group rfdetr \
        python tools/bench_pilot.py full "$run")
    else
      uv run --group rfdetr python tools/bench_pilot.py full "$run" "$@"
    fi
  done
done
for i in $(seq 1 "$rounds"); do
  for arm in base cand; do
    run="$workspace/outputs/bench/alt_${tag}_${i}_${arm}"
    if [ "$arm" = base ]; then
      (cd "$baseline" && BFCV_WORKSPACE="$workspace" uv run --group rfdetr \
        python tools/bench_pilot.py stage "$run" report_warm)
    else
      uv run --group rfdetr python tools/bench_pilot.py stage "$run" report_warm
    fi
  done
done
