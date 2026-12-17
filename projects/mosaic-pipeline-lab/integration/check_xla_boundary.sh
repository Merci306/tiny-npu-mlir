#!/usr/bin/env bash
# Compiles every variant of integration/transformer_block.py, scans the
# optimized HLO around each Pallas custom call and fails (exit 1) if a clean
# variant has a redundant copy/transpose/pad/slice at the kernel boundary, or
# if a deliberately broken variant is NOT flagged.
#
#   integration/check_xla_boundary.sh [--time] [--out results/boundary_<gpu>.json]
set -euo pipefail
cd "$(dirname "$0")/.."
exec python integration/check_xla_boundary.py "$@"
