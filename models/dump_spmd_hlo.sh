#!/usr/bin/env bash
# Dump the MoE step's HLO before/after Shardy partitioning and before/after
# scheduling, plus XLA's own latency-hiding-scheduler estimate.
#
# Usage: bash models/dump_spmd_hlo.sh OUT_DIR [moe_2d_shardy.py args...]
#   bash models/dump_spmd_hlo.sh results/hlo/cpu_2x4 --platform cpu --mesh 2x4 --preset small
#   CUDA_VISIBLE_DEVICES=0,1,2,3 EXTRA_XLA_FLAGS=--xla_gpu_enable_latency_hiding_scheduler=true \
#       bash models/dump_spmd_hlo.sh results/hlo/gpu_4x1_lhs --mesh 4x1 --preset gpu
#
# Output (see analyzer/hlo_stage_report.py): input.stablehlo.mlir (StableHLO
# with sdy shardings), 01..06_*.hlo, xla_lhs_schedule_stats.json, stages_report.txt.
set -euo pipefail
OUT=$1
shift
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RAW=$(mktemp -d)
trap 'rm -rf "$RAW"' EXIT
PASS_RE='shardy-xla|spmd-partitioning|legalize-scheduling-annotations|latency-hiding-scheduler'
export XLA_FLAGS="${XLA_FLAGS:-} ${EXTRA_XLA_FLAGS:-} --xla_dump_to=$RAW --xla_dump_hlo_as_text \
--xla_dump_hlo_module_re=train_step|forward_step --xla_dump_hlo_pass_re=$PASS_RE \
--xla_dump_disable_metadata=true --xla_syntax_sugar_async_ops=false \
--xla_dump_latency_hiding_schedule=true"
mkdir -p "$OUT"
python "$REPO/models/moe_2d_shardy.py" "$@" --compile-only --dump-dir "$OUT" --out "$OUT/compile_summary.json"
python "$REPO/analyzer/hlo_stage_report.py" collect "$RAW" "$OUT"
