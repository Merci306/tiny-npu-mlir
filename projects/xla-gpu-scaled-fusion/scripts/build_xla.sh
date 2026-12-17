#!/usr/bin/env bash
# Configure and build the OpenXLA targets used by this project.
#
# Required:
#   XLA_SRC   path to an openxla/xla checkout
# Optional:
#   BAZEL          bazel binary (default: bazel on PATH; .bazelversion pins 8.8.2)
#   PYTHON         python used to run configure.py (default: python3)
#   CUDA_CAPS      comma-separated list for HERMETIC_CUDA_COMPUTE_CAPABILITIES
#                  (default: sm_86,sm_120 -> RTX 3090 and RTX 5090)
#   CUDA_VERSION   hermetic CUDA toolkit (default 13.4.1, XLA's own default).
#                  12.9.1 does NOT build at the pinned XLA commit: its nvcc
#                  front end rejects the hermetic LLVM 22 libc++ headers
#                  ("__builtin_common_type is not a template") in every .cu.cc.
#                  CUDA 13 binaries need an R580+ driver.
#   CUDNN_VERSION  hermetic cuDNN (default 9.12.0, XLA's default for CUDA 13)
#   JOBS           bazel --jobs (default 20)
#   DISK_CACHE     bazel --disk_cache directory (optional)
#   TARGETS        space-separated bazel labels (default: see below)
#
# Extra arguments are passed to `bazel build` unchanged.
set -euo pipefail

XLA_SRC=${XLA_SRC:?set XLA_SRC to an openxla/xla checkout}
BAZEL=${BAZEL:-bazel}
PYTHON=${PYTHON:-python3}
CUDA_CAPS=${CUDA_CAPS:-sm_86,sm_120}
CUDA_VERSION=${CUDA_VERSION:-13.4.1}
CUDNN_VERSION=${CUDNN_VERSION:-9.12.0}
JOBS=${JOBS:-20}

DEFAULT_TARGETS="
  //xla/tools:run_hlo_module
  //xla/backends/gpu/codegen/triton/tests:fusion_emitter_device_test_a100
  //xla/backends/gpu/codegen/triton/tests:scaled_dot_device_test_a100
  //xla/backends/gpu/hlo/transforms/fusion:gemm_fusion_test
  //xla/backends/gpu/hlo/transforms:scaled_dot_rewriter_test
  //xla/backends/gpu/hlo/transforms:block_scaling_rewriter_test
"
TARGETS=${TARGETS:-$DEFAULT_TARGETS}

cd "$XLA_SRC"

# configure.py writes xla_configure.bazelrc (try-imported by .bazelrc).
# The host compiler is XLA's hermetic clang; nvcc compiles the .cu.cc files.
"$PYTHON" configure.py \
  --backend=CUDA \
  --host_compiler=clang \
  --cuda_compiler=nvcc \
  --cuda_compute_capabilities="$CUDA_CAPS" \
  --cuda_version="$CUDA_VERSION" \
  --cudnn_version="$CUDNN_VERSION"

# Settings configure.py does not expose. The hermetic Python must be one that
# has a requirements lock file. For CUDA 12, NVSHMEM 3.2.5 is the version XLA's
# own pjrt_cuda12 config (tensorflow.bazelrc) pairs with 12.9.1.
echo "build --repo_env HERMETIC_PYTHON_VERSION=3.12" >> xla_configure.bazelrc
case "$CUDA_VERSION" in
  12.*) echo "build:cuda --repo_env HERMETIC_NVSHMEM_VERSION=3.2.5" >> xla_configure.bazelrc ;;
esac

echo "=== xla_configure.bazelrc ==="
cat xla_configure.bazelrc
echo "=== bazel version ==="
"$BAZEL" version | head -1
echo "=== git HEAD ==="
git log -1 --format='%H %cd'

# shellcheck disable=SC2086
"$BAZEL" build \
  --jobs="$JOBS" \
  --keep_going \
  ${DISK_CACHE:+--disk_cache="$DISK_CACHE"} \
  "$@" \
  -- $TARGETS
