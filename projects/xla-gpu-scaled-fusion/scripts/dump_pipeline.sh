#!/usr/bin/env bash
# Dump every compiler stage for one case and summarize it:
#   HLO before/after each pass -> Triton fusion (xtile/TTIR) -> each MLIR pass
#   of the Triton pipeline (TTGIR, LLVM dialect) -> LLVM IR -> PTX -> SASS.
#
#   scripts/dump_pipeline.sh <case> <variant> <shape> [out_dir]
#   scripts/dump_pipeline.sh mxe4m3_dot scaled_dot 64,4096,4096
#
# Environment:
#   PYTHON           interpreter with jax installed (default: python3)
#   PASS_RE          --xla_dump_hlo_pass_re (default: .*)
#   EMITTER_RE       --xla_dump_emitter_re (default: .*)
#   EXTRA_XLA_FLAGS  appended to XLA_FLAGS (e.g. --xla_gpu_enable_triton_gemm=false)
#   PTXAS            default: the ptxas shipped in the nvidia-cuda-nvcc wheel,
#                    i.e. the one XLA itself uses under JAX
#   CUOBJDUMP        default: $CUDA_HOME/bin/cuobjdump, then PATH
# On CPU/TPU only the HLO stages are produced.
set -euo pipefail

if [[ $# -lt 3 ]]; then
  sed -n '2,20p' "$0"; exit 2
fi
CASE=$1; VARIANT=$2; SHAPE=$3
OUT=${4:-dumps/${CASE}.${VARIANT}.${SHAPE//,/x}}
PYTHON=${PYTHON:-python3}
HERE=$(cd "$(dirname "$0")/.." && pwd)

rm -rf "$OUT"
mkdir -p "$OUT/xla"
OUT=$(cd "$OUT" && pwd)
export XLA_FLAGS="--xla_dump_to=$OUT/xla --xla_dump_hlo_as_text \
--xla_dump_hlo_pass_re=${PASS_RE:-.*} --xla_dump_emitter_re=${EMITTER_RE:-.*} \
--xla_gpu_dump_llvmir=true ${EXTRA_XLA_FLAGS:-}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
(cd "$HERE" && "$PYTHON" -m sfusion.run_case "$CASE" "$VARIANT" "$SHAPE") > "$OUT/run.txt"

# PTX -> cubin -> SASS with the same ptxas XLA uses.
if [[ -z "${PTXAS:-}" ]]; then
  PTXAS=$("$PYTHON" - <<'EOF' 2>/dev/null || true
import os
try:
    import nvidia.cuda_nvcc as m
    print(os.path.join(list(m.__path__)[0], "bin", "ptxas"))
except Exception:
    pass
EOF
)
fi
[[ -x "${PTXAS:-}" ]] || PTXAS=$(command -v ptxas || true)
if [[ -z "${CUOBJDUMP:-}" ]]; then
  if [[ -n "${CUDA_HOME:-}" && -x "$CUDA_HOME/bin/cuobjdump" ]]; then
    CUOBJDUMP="$CUDA_HOME/bin/cuobjdump"
  else
    CUOBJDUMP=$(command -v cuobjdump || true)
  fi
fi

shopt -s nullglob
for ptx in "$OUT"/xla/*.ptx; do
  arch=$(grep -m1 '^\.target' "$ptx" | awk '{print $2}' | tr -d ',')
  base=${ptx%.ptx}
  if [[ -n "${PTXAS:-}" && -x "$PTXAS" ]]; then
    "$PTXAS" -v -arch="$arch" "$ptx" -o "$base.cubin" > "$base.ptxas.txt" 2>&1 || true
    if [[ -f "$base.cubin" && -n "${CUOBJDUMP:-}" ]]; then
      "$CUOBJDUMP" -sass "$base.cubin" > "$base.sass" 2>&1 || true
    fi
  fi
done
{
  echo "ptxas: ${PTXAS:-none} ($("${PTXAS:-false}" --version 2>/dev/null | tail -1 || true))"
  echo "cuobjdump: ${CUOBJDUMP:-none}"
} > "$OUT/tools.txt"

(cd "$HERE" && "$PYTHON" scripts/summarize_dump.py "$OUT" "jit_${CASE}__${VARIANT}") > "$OUT/SUMMARY.md"
echo "wrote $OUT/SUMMARY.md"
