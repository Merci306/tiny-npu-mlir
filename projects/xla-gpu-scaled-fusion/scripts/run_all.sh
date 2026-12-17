#!/usr/bin/env bash
# Run every measurement in this repo on the current JAX device and write the
# results to results/<tag>/ (tag = cpu, cuda_sm86, cuda_sm120, ...).
#
#   PYTHON=/path/to/venv/bin/python scripts/run_all.sh [--no-bench]
#
# GPU selection is up to the caller (CUDA_VISIBLE_DEVICES). For CPU-only runs
# use JAX_PLATFORMS=cpu.
set -uo pipefail  # keep going: a failing oracle row is a result, not a crash
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
BENCH=1
[[ "${1:-}" == "--no-bench" ]] && BENCH=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false

TAG=$("$PYTHON" -c "import sys; sys.path.insert(0, '.'); from sfusion import device; print(device.tag())" 2>/dev/null)
OUT=results/$TAG
mkdir -p "$OUT"
echo "device tag: $TAG"

# pytest: keep the per-test outcome lines and the summary.
"$PYTHON" -m pytest tests -q -rA -p no:cacheprovider -W ignore 2>&1 \
  | grep -E "^(PASSED|FAILED|XFAIL|XPASS|SKIPPED|ERROR)|passed|failed" > "$OUT/pytest.txt" || true
tail -1 "$OUT/pytest.txt"

"$PYTHON" scripts/oracle_verify.py --out "$OUT/oracle.json" | tail -1
"$PYTHON" scripts/gemv_precision.py --out "$OUT/gemv_precision.json" | tail -1
"$PYTHON" scripts/fusion_report.py --out "$OUT/fusion_default.json" | tail -1
if [[ "$TAG" == cuda_* ]]; then
  # Which GEMM backend is responsible for an error-bound violation: Triton
  # only (no cuBLAS fallback in autotuning) vs. cuBLAS only (no Triton GEMM).
  DOTS=bf16_dot,mxe4m3_dot,mxe5m2_dot,mxe2m1_dot
  XLA_FLAGS=--xla_gpu_cublas_fallback=false \
    "$PYTHON" scripts/oracle_verify.py --only $DOTS --out "$OUT/oracle_triton_only.json" | tail -1
  XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
    "$PYTHON" scripts/oracle_verify.py --only $DOTS --out "$OUT/oracle_triton_gemm_off.json" | tail -1
  "$PYTHON" scripts/fusion_report.py --label triton_gemm_off \
    --xla-flags=--xla_gpu_enable_triton_gemm=false --out "$OUT/fusion_triton_gemm_off.json" | tail -1
  "$PYTHON" scripts/fusion_report.py --label subchannel_on --only mxe4m3_dot,mxe2m1_dot \
    --xla-flags=--xla_gpu_experimental_enable_subchannel_dequantisation_fusion=true \
    --out "$OUT/fusion_subchannel_on.json" | tail -1
  # Stage-by-stage IR for three kernels; full dumps go to $TMPDIR, summaries to results.
  mkdir -p "$OUT/dumps"
  for spec in "mxe4m3_dot scaled_dot 64,4096,4096" "mxe2m1_dot scaled_dot 1,4096,4096" \
              "bf16_dot dot 1,1024,4096"; do
    set -- $spec
    d=${TMPDIR:-/tmp}/sfusion_dump_$1_$2
    EXTRA_XLA_FLAGS=--xla_gpu_cublas_fallback=false PYTHON=$PYTHON \
      scripts/dump_pipeline.sh "$1" "$2" "$3" "$d" > /dev/null && cp "$d/SUMMARY.md" "$OUT/dumps/$1.$2.${3//,/x}.md"
  done
  if [[ $BENCH == 1 ]]; then
    for suite in dot rms attn dot_subchannel dot_e5m2 dot_no_triton_scaled_dot dot_triton_only; do
      "$PYTHON" scripts/bench_shapes.py --suite "$suite" --out "$OUT/bench_$suite.json" | tail -1
    done
  fi
fi
"$PYTHON" scripts/sanitize_results.py "$OUT"
