#!/usr/bin/env bash
# Checks against an XLA built from source (see scripts/build_xla.sh):
#   1. the unit and device tests this project touches (bazel test),
#   2. run_hlo_module on every hlo_cases/*.hlo: CUDA result vs. the HLO
#      interpreter (XLA's reference evaluator).
#
#   XLA_SRC=... BAZEL=... OUT=results/xla_source/<label> scripts/xla_source_checks.sh
#
# Optional: DISK_CACHE, SKIP_RE (regex of case names to skip; the 2048-token
# attention case takes too long in the interpreter).
set -uo pipefail
XLA_SRC=${XLA_SRC:?set XLA_SRC}
BAZEL=${BAZEL:-bazel}
OUT=${OUT:?set OUT}
SKIP_RE=${SKIP_RE:-^04b_}
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

TARGETS="
  //xla/backends/gpu/hlo/transforms:dot_strength_reduction_test
  //xla/backends/gpu/hlo/transforms/fusion:gemm_fusion_test
  //xla/backends/gpu/hlo/transforms:scaled_dot_rewriter_test
  //xla/backends/gpu/hlo/transforms:block_scaling_rewriter_test
  //xla/backends/gpu/codegen/triton/tests:scaled_dot_device_test_a100
  //xla/backends/gpu/codegen/triton/tests:fusion_emitter_device_test_a100
  //xla/tools:run_hlo_module
"

cd "$XLA_SRC"
git log -1 --format='%H %s' > "$OUT/xla_commit.txt"
# shellcheck disable=SC2086
"$BAZEL" test ${DISK_CACHE:+--disk_cache="$DISK_CACHE"} --jobs=20 --keep_going \
  --local_test_jobs=1 --test_output=errors --test_summary=detailed \
  --test_timeout=3600 $TARGETS > "$OUT/bazel_test.log" 2>&1
grep -a -E "^//xla|^Executed|test cases: finished|^    FAILED" "$OUT/bazel_test.log" \
  > "$OUT/bazel_test_summary.txt"

: > "$OUT/run_hlo_module_summary.txt"
for f in "$HERE"/hlo_cases/*.hlo; do
  n=$(basename "$f" .hlo)
  if [[ "$n" =~ $SKIP_RE ]]; then
    echo "$n: skipped (SKIP_RE)" >> "$OUT/run_hlo_module_summary.txt"
    continue
  fi
  timeout 1800 bazel-bin/xla/tools/run_hlo_module --input_format=hlo --platform=CUDA \
    --reference_platform=interpreter "$f" 2>&1 \
    | grep -a -v -E "^[IW][0-9]{4} " > "$OUT/run_hlo_module.$n.txt"
  echo "$n: $(grep -a -E 'close enough|^Mismatch count|runs failed' "$OUT/run_hlo_module.$n.txt" | head -2 | tr '\n' ' ')" \
    >> "$OUT/run_hlo_module_summary.txt"
done
cat "$OUT/bazel_test_summary.txt" "$OUT/run_hlo_module_summary.txt"
