#!/usr/bin/env bash
# Reproduces every GPU measurement in results/ for one GPU.
#
#   CUDA_VISIBLE_DEVICES=0 tools/run_gpu_suites.sh sm120 [ragged_budget_gb]
#   STEPS="main skew" tools/run_gpu_suites.sh sm86 12     # subset of steps
#
# Steps: peak oracle schedule autotune main skew stages quant boundary e8
# (default: all but e8; the E=8 sweep was run with STEPS="e8").  Two further
# steps were run by hand after the sweeps: profiling/ncu_pipeline_evidence.sh
# (Nsight Compute; needs counter permission) and tools/probe_mosaic_gpu.py.
# Writes results/*_<tag>.json|txt; logs go to logs/ (not versioned).
#
# The sweep suites run with XLA's dot-merger pass disabled: the timing harness
# puts P independent calls into one executable, and dot-merger would otherwise
# merge the per-expert baseline's dots that share a weight matrix *across*
# calls (weights read once per P calls), which a real single call never sees.
# The pass has nothing to merge in the Pallas kernels, ragged_dot or dense_dot.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=$1
BUDGET=${2:-4}
STEPS=${STEPS:-"peak oracle schedule autotune main skew stages quant boundary"}
export XLA_PYTHON_CLIENT_PREALLOCATE=false TF_CPP_MIN_LOG_LEVEL=3
# Foreign compute processes that always sit idle on this GPU (e.g. notebooks
# holding memory).  Every timed measurement waits until no *other* process is
# present and is retried (up to 3x) if one shows up during it (1 Hz monitor).
export MPL_BASELINE_PROCS=${MPL_BASELINE_PROCS:-0}
NOMERGE="--xla_disable_hlo_passes=dot-merger"
mkdir -p results logs
has() { [[ " $STEPS " == *" $1 "* ]]; }

if has peak; then
  for r in 1 2 3; do
    python profiling/peak_bench.py --out results/peak_${TAG}_r${r}.json
  done
fi
if has oracle; then
  python -m pytest profiling/oracle_test.py --backends=triton -q \
    -p no:cacheprovider -p no:warnings -rs 2>&1 | tee results/oracle_${TAG}.txt
fi
if has schedule; then
  python profiling/schedule_overhead.py --out results/schedule_overhead_${TAG}.json
fi
if has autotune; then
  python profiling/sweep_roofline.py --suite autotune --tokens 1 8 64 512 4096 \
    --reps 15 --out results/autotune_${TAG}.json
fi
for suite in main skew stages quant; do
  if has $suite; then
    XLA_FLAGS="$NOMERGE" python profiling/sweep_roofline.py --suite $suite \
      --ragged-budget-gb "$BUDGET" --out results/sweep_${suite}_${TAG}.json
  fi
done
if has boundary; then
  integration/check_xla_boundary.sh --time --out results/boundary_${TAG}.json \
    | tee results/boundary_${TAG}.txt
fi
if has e8; then   # few large experts (Mixtral-like up-projection, top-2)
  XLA_FLAGS="$NOMERGE" python profiling/sweep_roofline.py --suite main \
    --experts 8 --top-k 2 --k 4096 --n 14336 --tokens 1 4 16 64 256 1024 4096 \
    --variants v1 v3 ragged_dot per_expert_dot dense_dot \
    --ragged-budget-gb "$BUDGET" --out results/sweep_e8_${TAG}.json
fi
echo "done: ${TAG} (${STEPS})"
