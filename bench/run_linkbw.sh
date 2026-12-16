#!/usr/bin/env bash
# Link-bandwidth sweep used for results/linkbw/*.json.
# Usage: bash bench/run_linkbw.sh [outdir] [all|1d|mesh]
#   1d   : 1D meshes over GPU pairs {0,1} (same PCIe switch), {0,2} (across
#          host bridges) and all four GPUs, plus an NCCL_DEBUG=INFO run.
#   mesh : collectives along each axis of a 2x2 (dp x tp) mesh with both
#          groups active at the same time -- the traffic pattern of the 2x2
#          MoE runs.
# Records GPU occupancy (other processes) before and after every run, because
# the multi-GPU box is shared and contention changes the numbers.
set -u
OUT=${1:-results/linkbw}
PHASE=${2:-all}
mkdir -p "$OUT"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

occupancy() {
  echo "# $(date -u +%FT%TZ) compute apps on GPUs:" >> "$OUT/occupancy.log"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader >> "$OUT/occupancy.log" 2>&1
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader >> "$OUT/occupancy.log" 2>&1
}

if [ "$PHASE" = all ] || [ "$PHASE" = 1d ]; then
  # transport/protocol information as reported by NCCL itself (tiny run)
  occupancy
  CUDA_VISIBLE_DEVICES=0,1,2,3 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH \
    python bench/collective_bw.py --ops all_to_all --sizes 64K --reps 2 \
    --out "$OUT/nccl_info_4gpu.json" > "$OUT/nccl_info_4gpu.log" 2>&1
  for vis in 0,1 0,2 0,1,2,3; do
    tag=$(echo "$vis" | tr -d ,)
    occupancy
    echo "== CUDA_VISIBLE_DEVICES=$vis" >> "$OUT/occupancy.log"
    CUDA_VISIBLE_DEVICES=$vis python bench/collective_bw.py \
      --out "$OUT/linkbw_gpus${tag}.json" > "$OUT/linkbw_gpus${tag}.log" 2>&1
    occupancy
  done
fi

if [ "$PHASE" = all ] || [ "$PHASE" = mesh ]; then
  for ax in dp tp; do
    occupancy
    echo "== mesh 2x2 axis $ax" >> "$OUT/occupancy.log"
    CUDA_VISIBLE_DEVICES=0,1,2,3 python bench/collective_bw.py --mesh 2x2 --axis "$ax" \
      --out "$OUT/linkbw_mesh2x2_${ax}.json" > "$OUT/linkbw_mesh2x2_${ax}.log" 2>&1
    occupancy
  done
fi
echo done > "$OUT/DONE_$PHASE"
