#!/bin/bash
# Round 2: routing of run_hlo_module's fake inputs; per case, autotune once
# without a profiler, then nsys and ncu with that autotune cache pinned; the
# cuDNN and cuBLASLt grouped-GEMM flags on this XLA revision.
# Run in a work directory holding full.hlo, gen.py and gen2.py.
set -x
cd "${WORK:-.}"
python3 gen2.py
R=${RUN_HLO_MODULE:-$HOME/xla/bazel-bin/xla/tools/run_hlo_module}
TR="--xla_gpu_experimental_triton_ragged_dot=true"
NCU=${NCU:-/usr/local/cuda-13.2/bin/ncu}
NSYS=${NSYS:-/usr/local/cuda-13.2/bin/nsys}
COMMON="--platform=CUDA --reference_platform= --input_format=hlo"

# 0. Group sizes that run_hlo_module's fake inputs route to.
$R $COMMON --print_literals gs.hlo > gs.txt 2>&1

MET="gpu__time_duration.sum,dram__bytes_op_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum,launch__registers_per_thread,launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem,sm__warps_active.avg.pct_of_peak_sustained_active,launch__waves_per_multiprocessor,smsp__average_warp_latency_issue_stalled_long_scoreboard,smsp__average_warp_latency_issue_stalled_barrier,smsp__average_warp_latency_issue_stalled_math_pipe_throttle,smsp__average_warp_latency_issue_stalled_mio_throttle,smsp__average_warp_latency_issue_stalled_short_scoreboard,smsp__average_warp_latency_per_inst_issued"

rm -f n2_*_cuda_gpu_trace.csv
for c in full rd_aligned rd_shift16 rd_uniform_rand rd_zipf rd_down_aligned rd_down_uniform_rand; do
  # a) autotune without a profiler attached; keep the result and the PTX
  XLA_FLAGS="$TR --xla_dump_autotune_cache_to=at_$c.textproto --xla_dump_to=d2_$c --xla_dump_hlo_as_text --xla_dump_emitter_re=ptx" \
    $R $COMMON --iterations=1 $c.hlo > at_$c.log 2>&1
  # b) nsys, 6 iterations, autotune result loaded
  XLA_FLAGS="$TR --xla_load_autotune_cache_from=at_$c.textproto --xla_fail_on_autotune_cache_miss=true" \
    $NSYS profile -t cuda -o n2_$c --force-overwrite true $R $COMMON --iterations=6 $c.hlo > n2_$c.log 2>&1
  $NSYS stats --report cuda_gpu_trace --format csv --output n2_$c --force-export=true n2_$c.nsys-rep > /dev/null 2>&1
  # c) ncu with the same autotune result (ncu replay would otherwise change the choice)
  XLA_FLAGS="$TR --xla_load_autotune_cache_from=at_$c.textproto --xla_fail_on_autotune_cache_miss=true" \
    $NCU --metrics $MET -k regex:"^fusion(_[12])?$" --csv --page raw $R $COMMON --iterations=1 $c.hlo > c2_$c.csv 2> c2_$c.err
done

# The cuDNN and cuBLASLt grouped-GEMM ragged-dot flags.
XLA_FLAGS="--xla_gpu_experimental_use_ragged_dot_fusion=true --xla_dump_to=d2_cudnn --xla_dump_hlo_as_text" \
  $NSYS profile -t cuda -o n2_cudnn --force-overwrite true $R $COMMON --iterations=3 full.hlo > cudnn.log 2>&1
XLA_FLAGS="--xla_gpu_experimental_use_ragged_dot_grouped_gemm=true --xla_dump_to=d2_gg --xla_dump_hlo_as_text" \
  $NSYS profile -t cuda -o n2_gg --force-overwrite true $R $COMMON --iterations=3 full.hlo > gg.log 2>&1
for f in n2_cudnn n2_gg; do $NSYS stats --report cuda_gpu_trace --format csv --output $f --force-export=true $f.nsys-rep > /dev/null 2>&1; done
echo R2DONE
