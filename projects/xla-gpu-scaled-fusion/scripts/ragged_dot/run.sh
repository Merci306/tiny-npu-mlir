#!/bin/bash
# Round 1: correctness, aligned vs misaligned group_sizes, full module (Triton vs dense).
# Run in a work directory holding full.hlo and the output of gen.py.
set -x
cd "${WORK:-.}"
R=${RUN_HLO_MODULE:-$HOME/xla/bazel-bin/xla/tools/run_hlo_module}
TR="--xla_gpu_experimental_triton_ragged_dot=true"
NSYS=${NSYS:-/usr/local/cuda-13.2/bin/nsys}
COMMON="--platform=CUDA --reference_platform= --input_format=hlo"

# 1. Correctness: same in-graph philox inputs, Triton ragged dot vs the default
#    path (RaggedDotRewriter's dense expansion on cuBLAS).
XLA_FLAGS="$TR" $R $COMMON --print_literals corr.hlo > corr_triton.txt 2> corr_triton.err
XLA_FLAGS=""    $R $COMMON --print_literals corr.hlo > corr_dense.txt  2> corr_dense.err

# 2. The gate/up ragged dot alone, constant group_sizes.
for c in aligned shift16 uniform_rand zipf; do
  XLA_FLAGS="$TR --xla_dump_to=dump_rd_$c --xla_dump_hlo_as_text" \
    $NSYS profile -t cuda -o nsys_rd_$c --force-overwrite true \
    $R $COMMON --iterations=6 rd_$c.hlo > rd_$c.log 2>&1
done

# 3. Full module: Triton vs the default dense path, both as nsys kernel sums.
M=full.hlo
XLA_FLAGS="$TR" $NSYS profile -t cuda -o nsys_full_triton --force-overwrite true \
  $R $COMMON --iterations=6 $M > full_triton.log 2>&1
XLA_FLAGS="--xla_dump_to=dump_full_dense --xla_dump_hlo_as_text" $NSYS profile -t cuda -o nsys_full_dense --force-overwrite true \
  $R $COMMON --iterations=6 $M > full_dense.log 2>&1

# nsys stats does not overwrite an existing CSV: remove old ones first.
rm -f nsys_*_cuda_gpu_trace.csv
for f in nsys_*.nsys-rep; do
  $NSYS stats --report cuda_gpu_trace --format csv --output ${f%.nsys-rep} --force-export=true $f > /dev/null 2>&1
done
echo ALLDONE
