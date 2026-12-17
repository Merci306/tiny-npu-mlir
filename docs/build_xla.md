# Building OpenXLA from source for sm_86 + sm_120

Host: Ubuntu 20.04, 24 cores, 251 GB RAM, RTX 5090 with driver 580.65.06
(CUDA 13.0). XLA at openxla/xla@`88251cf` (2026-12-16), shallow clone.

## Toolchain

* XLA pins Bazel 8.8.2 (`.bazelversion`). Taken from conda-forge:
  `mamba create -p <env> -c conda-forge bazel=8.8.2`. The conda-forge build
  has no embedded JDK ("Could not find system javabase"), so the env also
  needs `openjdk=21` and `JAVA_HOME=<env>/lib/jvm`.
* C++ compiler: XLA's hermetic toolchain (`USE_HERMETIC_CC_TOOLCHAIN=1` in
  `.bazelrc`), which downloads LLVM 22 with libc++ and a glibc 2.27 sysroot
  (`common:linux` in `tensorflow.bazelrc`). The host's gcc 9 is not used.
* `scripts/build_xla.sh` runs `configure.py --backend=CUDA --host_compiler=clang
  --cuda_compiler=nvcc --cuda_compute_capabilities=sm_86,sm_120` and builds:
  `//xla/tools:run_hlo_module`, the Triton fusion emitter device tests
  (`fusion_emitter_device_test_a100`, `scaled_dot_device_test_a100`) and the
  unit tests of the passes studied here.

## Attempt 1: hermetic CUDA 12.9.1 (failed)

CUDA 12.9 would have produced binaries that also run on the RTX 3090 host
(driver 570, CUDA 12.8). It does not build at `88251cf`: every file compiled
by nvcc (78 targets: CUB sort/scan kernels, RMM, top-k, ...) fails in the
hermetic libc++ headers, e.g.

```
external/rules_ml_toolchain++toolchain_ext+llvm22_linux_x86_64/include/c++/v1/__type_traits/common_type.h(37): error: __builtin_common_type is not a template
```

i.e. nvcc 12.9's front end does not understand clang 22 builtins used by
libc++ 22. 3 of 6 targets (the CPU-only unit tests) built; 3076 s.
Excerpt: `results/xla_source/build_attempt1_cuda12.9.1.txt`.
Not tried: an older hermetic LLVM (`--repo_env=LLVM_VERSION=...`) or clang
as the CUDA compiler (`--config=cuda_clang`).

## Attempt 2: hermetic CUDA 13.4.1 + cuDNN 9.12.0 (XLA's defaults)

Builds cleanly: 3364 s for 21,597 actions with the disk cache of attempt 1,
`results/xla_source/build_attempt2_cuda13.4.1.txt`. The binaries carry sm_86
and sm_120 code but need a CUDA 13 runtime, i.e. driver R580 or newer, so they
ran only on the RTX 5090 host. **Nothing built from source was run on the
RTX 3090** (driver R570).

Incremental rebuild after editing `dot_strength_reduction.cc` (one file plus
relinking the test): seconds; relinking `run_hlo_module` and the device tests:
a few minutes.

## Tests on the RTX 5090 (sm_120)

`scripts/xla_source_checks.sh`, run on the unmodified tree and on the patch
branch; outputs in `results/xla_source/baseline/` and `results/xla_source/patched/`.

| target | baseline `88251cf` | with `patches/0001` |
|---|---|---|
| `dot_strength_reduction_test` | 54 / 54 | 55 / 55 (3 tests changed, 1 added) |
| `gemm_fusion_test`, `scaled_dot_rewriter_test`, `block_scaling_rewriter_test` | pass | pass |
| `scaled_dot_device_test_a100` | pass | pass |
| `fusion_emitter_device_test_a100` | 2 failures | the same 2 failures |

The two failures, `TritonEmitterTest.TwoCtaClusterBf16GemmSplitAlong{M,N}ExecutesCorrectly`,
use a hard-coded 256x64 tile with `num_ctas=2` that needs 147,480 bytes of
shared memory per block; the RTX 5090 offers 101,376 (`RESOURCE_EXHAUSTED:
Shared memory size limit exceeded`). The test targets are named after A100
but nothing stops them from running on any GPU; these two assume
datacenter-class shared memory.

`run_hlo_module --platform=CUDA --reference_platform=interpreter` on
`hlo_cases/*.hlo`, with its default tolerance (an element fails if it is off
by more than 1e-3 both absolutely and relatively; one bf16 ulp near 10 is
0.0625), from `results/xla_source/*/run_hlo_module_summary.txt`:

| case | baseline `88251cf` | with `patches/0001` |
|---|---|---|
| `01_baseline_dot_bf16` (64x4096x4096) | 35 of 262,144 elements off by 1 bf16 ulp | same |
| `02_scaled_dot_mxfp8` (composite) | close enough | close enough |
| `02b_scaled_dot_mxfp4` | close enough | close enough |
| `02c_scaled_dot_mxfp8_kscaleddot` (hand-written `scaled-dot`) | close enough | close enough |
| `03_rmsnorm_quant_dot` | 29 of 262,144 off by 1 ulp | same |
| `04_gqa_decode` | close enough | close enough |
| `05_gemv_bf16_strength_reduced` (1x1024x4096) | **16 of 1,024 (1.56 %) off by 1 ulp** | **close enough** |
| `04b_gqa_prefill` | skipped (too slow in the interpreter) | skipped |

The only case whose result changes is the one the patch is about.
