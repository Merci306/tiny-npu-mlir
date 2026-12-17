#!/usr/bin/env bash
# Hardware-counter evidence for the v2 -> v3 step (Triton multi-buffering).
#
#   NCU=/path/to/ncu profiling/ncu_pipeline_evidence.sh sm120
#
# For each (tokens, num_stages) it profiles the second launch of the
# scheduled kernel and records: duration, LDGSTS (cp.async) instructions,
# plain global loads, DRAM bytes read, achieved occupancy, registers/thread.
# Note: ncu serializes kernels and fixes clocks, so its durations are not the
# numbers used in the sweeps.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=$1
NCU=${NCU:-ncu}
OUT=results/ncu_pipeline_${TAG}.txt
METRICS=gpu__time_duration.sum,smsp__inst_executed_op_ldgsts.sum,smsp__inst_executed_op_global_ld.sum,dram__bytes_read.sum,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem
export XLA_PYTHON_CLIENT_PREALLOCATE=false TF_CPP_MIN_LOG_LEVEL=3
{
  echo "# ncu $($NCU --version | tail -1)"
  echo "# command: NCU=<ncu> profiling/ncu_pipeline_evidence.sh ${TAG}"
  for cfg in "1 1" "1 3" "512 1" "512 3" "4096 1" "4096 3" "4096 1 128 128 32 8" "4096 3 128 128 32 8"; do
    echo "## tokens num_stages [tm tn tk warps] = ${cfg}"
    $NCU --target-processes all -k regex:gmm --launch-skip 1 --launch-count 1 \
      --metrics ${METRICS} python profiling/ncu_workload.py ${cfg} 2>&1 \
      | grep -E "gmm_sched|tiling|duration|ldgsts|global_ld|dram__bytes|warps_active|registers|occupancy_limit" \
      | sed -E 's/^ +//'
  done
} | tee "$OUT"
