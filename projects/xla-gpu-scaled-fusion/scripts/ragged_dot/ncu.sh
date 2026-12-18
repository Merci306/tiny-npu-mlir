#!/bin/bash
# Round 1 ncu, kept because it shows a pitfall: under ncu's kernel replay the
# autotuner measures different timings and picks a different config (fusion_1
# became grid 1536 x 64 threads instead of 768 x 128), so these counters do not
# describe the kernel that runs without ncu. round2.sh pins the autotune cache.
# (dram__bytes_read.sum does not exist on GB202 and comes back empty; round2.sh
# uses dram__bytes_op_read.sum.)
set -x
cd "${WORK:-.}"
R=${RUN_HLO_MODULE:-$HOME/xla/bazel-bin/xla/tools/run_hlo_module}
TR="--xla_gpu_experimental_triton_ragged_dot=true"
NCU=${NCU:-/usr/local/cuda-13.2/bin/ncu}
COMMON="--platform=CUDA --reference_platform= --input_format=hlo --iterations=1"
MET="gpu__time_duration.sum,dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,launch__registers_per_thread,launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem,sm__warps_active.avg.pct_of_peak_sustained_active,launch__grid_size,launch__waves_per_multiprocessor,smsp__average_warp_latency_issue_stalled_long_scoreboard,smsp__average_warp_latency_issue_stalled_barrier,smsp__average_warp_latency_issue_stalled_math_pipe_throttle"
for c in aligned shift16 uniform_rand; do
  XLA_FLAGS="$TR" $NCU --metrics $MET -k regex:^fusion --csv --page raw \
    $R $COMMON rd_$c.hlo > ncu_rd_$c.csv 2> ncu_rd_$c.err
done
XLA_FLAGS="$TR" $NCU --metrics $MET -k regex:"^fusion_[12]$" --csv --page raw \
  $R $COMMON full.hlo > ncu_full.csv 2> ncu_full.err
echo NCUDONE
