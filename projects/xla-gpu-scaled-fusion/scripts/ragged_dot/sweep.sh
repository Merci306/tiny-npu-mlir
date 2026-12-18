#!/bin/bash
# Force Triton configs by editing the autotune cache (at_<case>.textproto from
# round2.sh) and time the standalone ragged dots: balanced group sizes (what
# the autotuner sees) vs uniform random routing. Median of 3 calls.
cd "${WORK:-.}"
R=${RUN_HLO_MODULE:-$HOME/xla/bazel-bin/xla/tools/run_hlo_module}
NSYS=${NSYS:-/usr/local/cuda-13.2/bin/nsys}
COMMON="--platform=CUDA --reference_platform= --input_format=hlo --iterations=3"
CFGS="32,256,32,2,4 16,256,32,2,4 16,128,64,3,4 64,256,32,2,8 64,128,64,3,4 64,128,32,3,4 128,128,32,3,8 128,256,32,2,8 32,128,64,3,4 32,256,64,2,8"
echo "case bm bn bk st wp t_us" > sweep.txt
for c in rd_aligned rd_uniform_rand rd_down_aligned rd_down_uniform_rand; do
  for cfg in $CFGS; do
    IFS=, read bm bn bk st wp <<< "$cfg"
    sed -e "s/block_m: [0-9]*/block_m: $bm/" -e "s/block_n: [0-9]*/block_n: $bn/" -e "s/block_k: [0-9]*/block_k: $bk/" \
        -e "s/num_stages: [0-9]*/num_stages: $st/" -e "s/num_warps: [0-9]*/num_warps: $wp/" at_$c.textproto > sw.textproto
    XLA_FLAGS="--xla_gpu_experimental_triton_ragged_dot=true --xla_load_autotune_cache_from=sw.textproto --xla_fail_on_autotune_cache_miss=true" \
      $NSYS profile -t cuda -o sw --force-overwrite true $R $COMMON $c.hlo > sw.log 2>&1
    rm -f sw_cuda_gpu_trace.csv sw.sqlite; $NSYS stats --report cuda_gpu_trace --format csv --output sw --force-export=true sw.nsys-rep > /dev/null 2>&1
    t=$(python3 -c "
import csv
R=[r for r in csv.DictReader(open('sw_cuda_gpu_trace.csv')) if r['Name']=='fusion']; v=[float(r['Duration (ns)'])/1e3 for r in R]
print(round(sorted(v)[len(v)//2],1), 'grid', R[-1]['GrdX'], 'blk', R[-1]['BlkX']) if v else print('FAIL')" 2>/dev/null)
    echo "$c $bm $bn $bk $st $wp ${t:-FAIL}" | tee -a sweep.txt
  done
done
echo SWEEPDONE
