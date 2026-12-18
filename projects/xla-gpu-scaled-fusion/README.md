# xla-gpu-scaled-fusion

What XLA's GPU compiler does with block-scaled (OCP MX) matmuls and the LLM
sub-graphs around them, measured on an RTX 3090 (sm_86) and an RTX 5090
(sm_120), traced to source lines in openxla/xla, plus one fix to XLA found on
the way (`patches/0001`).

Everything below is measured; every number comes from a file in `results/`,
and each table or paragraph names the file and the command that produced it.
Nothing was measured on a TPU.

## Findings

**1. On sm_120 a `jax.lax.scaled_dot` becomes one Triton kernel on native
block-scaled tensor cores.** `xla.scaled_dot` composite -> `kScaledDot`
(`composite-rewriter`) -> `__triton_nested_gemm_fusion` -> `tt.dot_scaled` ->
`mma.sync ... kind::mxf8f6f4.block_scale` (MXFP8) or `kind::mxf4nvf4.block_scale`
(MXFP4) -> SASS `QMMA.SF.16832` / `OMMA.SF.16864`
([fusion_default.md](results/cuda_sm120/fusion_default.md),
[IR walk-through](docs/ir_descent_notes.md)).

GPU time per call, N = K = 4096, median of 30 calls
([bench_dot.md](results/cuda_sm120/bench_dot.md), [bench_dot.md](results/cuda_sm86/bench_dot.md);
`python scripts/bench_shapes.py --suite dot --out results/<tag>/bench_dot.json`):

| | RTX 5090 M=1 | RTX 5090 M=4096 | RTX 3090 M=1 | RTX 3090 M=4096 |
|---|---|---|---|---|
| bf16 (XLA's choice) | 21.4 us | 678.0 us | 40.0 us | 2043.9 us |
| MXFP8 `scaled_dot` (XLA's choice) | 19.2 us | 390.6 us | 104.8 us | 2164.5 us |
| MXFP4 `scaled_dot` (XLA's choice) | 14.4 us | 255.9 us | 115.9 us | 2162.3 us |
| MXFP8 dequantize + cuBLAS (`--xla_gpu_enable_triton_gemm=false`) | 29.5 us | 799.3 us | 109.3 us | 2156.2 us |

**2. The fused kernel is held back by a fixed autotuning search space.**
`GetSupportedConfigsForScaledDot` offers `block_m >= 128`, `num_stages = 1`,
`num_warps = 4` only (`xla/backends/gpu/core/autotuner/triton.cc:524-575`,
"TODO: fine tune the search space"). Forcing configs outside it
(`--xla_gpu_override_triton_configs_file`, `python scripts/scaled_dot_config_sweep.py`):
MXFP8 decode on the 5090 12.9 vs 19.4 us (1.50x), MXFP4 prefill 169.5 vs
255.9 us (1.51x), MXFP4 decode on the 3090 25.6 vs 121.0 us (4.7x, and then
faster than bf16's 40.0 us)
([sweep sm_120](results/cuda_sm120/scaled_dot_config_sweep.md),
[sweep sm_86](results/cuda_sm86/scaled_dot_config_sweep.md),
[analysis](docs/scaled_dot_support.md#6-gaps-found-ranked-by-measured-cost)).

**3. On sm_86 MXFP8-E4M3 has no fused path.** `IsTritonSupportedScaledDot`
rejects F8E4M3FN before Ada (`xla/backends/gpu/codegen/triton/support.cc:828-838`);
`ScaledDotRewriter` decomposes the op and GEMM fusion will not take the
dequantizing multiply (`gemm_fusion.cc:215-227`, flag default off), so two
loop fusions write bf16 copies to HBM: 104.8 us vs 40.0 us for plain bf16.
E5M2 and E2M1 do get a Triton kernel, which upcasts in registers (for E2M1:
`ttg.fp4_to_fp` + bf16 `HMMA`, 197 registers,
[dump](results/cuda_sm86/dumps/mxe2m1_dot.scaled_dot.1x4096x4096.md)); with
the default search space it is still slower than bf16 (MXFP4 M=1: 121.0 vs
40.5 us, [bench_dot_triton_only.md](results/cuda_sm86/bench_dot_triton_only.md)).
[Details](docs/scaled_dot_support.md).

**4. Attention and quantization stay unfused.** GQA prefill at 4096 tokens on
the 5090: cuDNN 835.3 us in 1 kernel vs `jax.nn.dot_product_attention(
implementation="xla")` 4153.7 us in 4 kernels vs einsum 6742.4 us in 7
([bench_attn.md](results/cuda_sm120/bench_attn.md); `--suite attn`).
RMSNorm -> MXFP8 quantize -> scaled dot is 4 to 5 kernels; still 1.71x
faster than the bf16 path at M=4096 (427.0 vs 730.2 us,
[bench_rms.md](results/cuda_sm120/bench_rms.md); `--suite rms`).

**5. Small bf16 GEMVs lose precision on sm_90+, and a fix.**
`DotStrengthReduction` turns vector x matrix dots with (M+N)K < 1e7 into
multiply + reduce and multiplies in the output type
(`dot_strength_reduction.cc:648-649`); on sm_120 that is `HMUL2.BF16` in SASS,
on sm_86 FloatNormalization turns it into `FMUL`. On the 5090 such GEMVs
exceed the error bound of exact products + f32 accumulation by 1.75x to
18.9x; with products in f32 they stay within it at no measurable cost
([gemv_precision.md](results/cuda_sm120/gemv_precision.md);
`python scripts/gemv_precision.py`). `patches/0001` forms the products in the
accumulator type; unit tests go from 4 failing to 55/55 passing, and
`run_hlo_module` on the GEMV goes from 16/1024 outputs off by one ulp to none
([write-up](docs/gemv_strength_reduction.md), [patch](patches/README.md)).

**6. Numerics of the other paths.** Every Triton-emitted GEMM, scaled or not,
satisfies the a-priori bound on both GPUs (`--xla_gpu_cublas_fallback=false`:
35/35 rows on each). cuBLAS bf16 GEMMs exceed it by up to 7.3x on both GPUs
(with `--xla_gpu_enable_triton_gemm=false`: 28 of 35 rows on sm_86, 21 of 35
on sm_120); with default autotuning this shows up wherever cuBLAS is picked
(8 of 49 rows on the 3090, none on the 5090). Cause not investigated.
([oracle_triton_only](results/cuda_sm86/oracle_triton_only.md),
[oracle_triton_gemm_off](results/cuda_sm86/oracle_triton_gemm_off.md),
[sm_120](results/cuda_sm120/oracle_triton_gemm_off.md); `python scripts/oracle_verify.py`.)
Also: the smallest E8M0 scale, 2^-127, is an f32 subnormal that the GPU
flushes to zero; a JAX quantizer that builds the scale in f32 turns all-zero
blocks into NaN on GPU but not on CPU (`sfusion/mx.py`, `tests/test_mx.py`).

**7. MoE ragged dot: the autotuner tunes on balanced group sizes.** One
Qwen3-30B-A3B MoE prefill layer (512 tokens, 128 experts, top-8) through
`jax.lax.ragged_dot`, run with openxla/xla@`94671f0` and
`--xla_gpu_experimental_triton_ragged_dot=true` on the 5090: 1.37 to 1.48 ms
of kernels vs 24.9 ms for the default dense expansion, same outputs. The
Triton kernel runs a K loop per (32-row tile, expert) pair, so an expert that
straddles two tiles has its weights read from DRAM twice (ncu: 1.31 GB for
805 MB of gate/up weights). The autotuner times candidates with group sizes
M/G = 32 each (`gpu_profiler.cc:265-311`), which never straddle a 32-row tile,
and its choice is among the slowest on uneven routing. Forcing 16-row tiles
via the autotune cache: 0.95 to 1.00 ms for the layer, DRAM reads 1.15x and
1.0x the weights, same outputs
([write-up](docs/ragged_dot_moe.md), [results](results/cuda_sm120/ragged_dot/)).

## Support matrix

| | CPU | RTX 3090 (sm_86) | RTX 5090 (sm_120) | TPU |
|---|---|---|---|---|
| pytest suite (`tests/`, 70 tests) | measured: 66 passed, 3 skipped, 1 xfail | measured: 68 passed, 1 skipped, 1 xfail | measured: 67 passed, 1 skipped, 2 xfail | lowering only (no device) |
| numerical oracle (`scripts/oracle_verify.py`) | measured: 46/46 + 3 n/a (cuDNN) | measured: 41/49 (8 cuBLAS rows outside the bound) | measured: 49/49 | not verified |
| MXFP8 / MXFP4 `scaled_dot` | measured (bf16 decomposition) | measured (decomposed / emulated) | measured (native MMA) | lowering only |
| kernel timing, fusion and PTX/SASS reports | n/a | measured | measured | not verified |
| XLA built from source (`scripts/build_xla.sh`) | unit tests run on the host CPU | compiled only (sm_86 code is in the binaries; driver R570 cannot load CUDA 13) | built and tested | not built |
| `patches/0001` | unit test 55/55 (hardware-independent) | not run | measured (`run_hlo_module`) | not verified |

pytest output per device is in `results/<tag>/pytest.txt`
(`python -m pytest tests -q -rA`). Expected failures are marked `xfail(strict=True)`:
the hand-written `scaled-dot` HLO cannot go through jaxlib's HLO-to-StableHLO
translation (all devices), and the small bf16 GEMV exceeds its error bound on
sm_90+ until `patches/0001` lands (sm_120 only). Skips are the cuDNN
attention tests on CPU and the lowering-drift check for the hand-written case.
"Lowering only":
`tests/test_tpu_lowering.py` exports every case for `platforms=("tpu",)` with
`jax.export` and checks that the scaled dot stays an `xla.scaled_dot`
composite; nothing ran on TPU hardware.

## Repository layout

```
hlo_cases/   HLO modules exactly as JAX hands them to XLA (+ one hand-written kScaledDot;
             ragged_dot/: the Qwen3 MoE layer and the modules generated from it)
sfusion/     the cases (bf16 dot, MXFP8/MXFP4 scaled dot, RMSNorm->quant->dot, GQA),
             MX quantizer, float64 oracle, CUPTI kernel timing, HLO/PTX/SASS parsers
scripts/     dump_pipeline.sh  HLO -> xtile -> TTIR -> TTGIR -> LLVM -> PTX -> SASS for one case
             oracle_verify.py  every case vs float64, error-bound check
             bench_shapes.py   decode M=1..64 / prefill M=512..4096 over compiler configurations
             fusion_report.py  kernels, Triton tile configs and PTX MMA ops per case
             gemv_precision.py, scaled_dot_config_sweep.py, run_all.sh
             build_xla.sh, xla_source_checks.sh  (OpenXLA from source)
             ragged_dot/  MoE ragged-dot experiments (finding 7, run with run_hlo_module)
tests/       pytest: quantizer bit-exactness, numerics, hlo_cases, TPU lowering
patches/     git format-patch against openxla/xla
docs/        scaled_dot_support.md  source map with line numbers + gaps
             ir_descent_notes.md    one scaled dot through every IR
             gemv_strength_reduction.md, build_xla.md, methodology.md
             ragged_dot_moe.md      finding 7
results/     cpu/, cuda_sm86/, cuda_sm120/, xla_source/ (all measured data)
```

## Reproduce

Environment used: jax/jaxlib 0.12.1 with the `cuda12` plugin (its XLA is
openxla/xla@`97b8433`), Python 3.12/3.13. RTX 3090: driver 570 (CUDA 12.8);
RTX 5090: driver 580 (CUDA 13.0), shared with other users (see
[methodology](docs/methodology.md) for how contention was excluded).

```sh
pip install "jax[cuda12]==0.12.1" pytest
python -m pytest tests                      # any backend; JAX_PLATFORMS=cpu for CPU
CUDA_HOME=/usr/local/cuda PYTHON=python scripts/run_all.sh   # everything in results/<tag>/
python scripts/scaled_dot_config_sweep.py --out results/<tag>/scaled_dot_config_sweep.json
scripts/dump_pipeline.sh mxe4m3_dot scaled_dot 64,4096,4096 /tmp/dump
```

OpenXLA from source (two bazel runs of 51 and 56 minutes on 24 cores, the
second with the first one's disk cache; see [build notes](docs/build_xla.md)):

```sh
XLA_SRC=~/xla BAZEL=bazel scripts/build_xla.sh
XLA_SRC=~/xla BAZEL=bazel OUT=results/xla_source/baseline scripts/xla_source_checks.sh
```

## What is not here

* No TPU measurements: no TPU was available.
* The source-built XLA (CUDA 13.4.1) was not run on the RTX 3090; a CUDA 12.9
  build fails at this XLA revision (nvcc 12.9 vs the hermetic libc++ 22,
  [build notes](docs/build_xla.md)).
* `patches/0001` is not submitted upstream yet. The search-space finding
  (finding 2) is measured with forced configs but not turned into a patch.
* No Nsight Compute profiles for findings 1 to 6: HBM traffic there is
  inferred from minimum bytes and time, not read from counters. Finding 7 uses
  ncu counters.
* Finding 7 has no autotuner patch; the better configs are forced through the
  autotune cache.
