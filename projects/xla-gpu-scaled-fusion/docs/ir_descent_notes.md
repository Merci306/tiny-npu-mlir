# One scaled dot, stage by stage

Reproduce with

```sh
CUDA_HOME=/usr/local/cuda-13.2 PYTHON=... EXTRA_XLA_FLAGS=--xla_gpu_cublas_fallback=false \
  scripts/dump_pipeline.sh mxe4m3_dot scaled_dot 64,4096,4096 /tmp/dump
```

which sets `--xla_dump_to --xla_dump_hlo_as_text --xla_dump_hlo_pass_re=.*
--xla_dump_emitter_re=.* --xla_gpu_dump_llvmir=true`, runs the case once,
compiles the dumped PTX with the `ptxas` that XLA itself uses under JAX
(`nvidia-cuda-nvcc` 12.9 wheel) and disassembles it with `cuobjdump -sass`.
`scripts/summarize_dump.py` condenses the few thousand files; the summaries
quoted here are in `results/cuda_sm120/dumps/` and `results/cuda_sm86/dumps/`.
(`--xla_gpu_cublas_fallback=false` only keeps the autotuner from replacing the
Triton kernel by "decompose + cuBLAS" so that there is a kernel to look at.)

## MXFP8 (E4M3), x[64,4096] . w[4096,4096]^T, RTX 5090

**JAX to HLO.** `jax.lax.scaled_dot` lowers to a `stablehlo.composite
"xla.scaled_dot"`; the HLO handed to XLA is `hlo_cases/02_scaled_dot_mxfp8.hlo`
(a `call` with `is_composite=true` to a bf16 decomposition).

**HLO passes that change the op mix** (`mxe4m3_dot.scaled_dot.64x4096x4096.md`):

| pass (dump index) | dot | scaled-dot | fusion |
|---|---|---|---|
| start | 2 | 0 | 0 |
| `composite-rewriter` (3) | 2 | 1 | 0 |
| `dce` (7): decomposition removed | 0 | 1 | 0 |
| `triton-gemm-rewriter` (22) = `GemmFusion` | 0 | 1 | 1 |

The fusion kind is `__triton_nested_gemm_fusion`; the autotuner (pass
`config-assigner`) writes `block_level_fusion_config {output_tiles: [[128,16]],
num_warps: 4, num_stages: 1, num_ctas: 1}`; the K tile (256) shows up in the
tile shapes below.

**xtile** (`*.before_validation.ttir.txt`), the tile program XLA emits:

```
xtile.dot_scaled %5 scale %14, %8 scale %16 <lhs_elem_type = f8E4M3FN, rhs_elem_type = f8E4M3FN, ...>
  : tensor<128x256xf8E4M3FN>, tensor<128x8xi8> * tensor<16x256xf8E4M3FN>, tensor<8x16xi8> -> tensor<128x16xf32>
```

The 128x16 output tile and K tile 256 are the config above; 8 scales per row
are 256 / 32. The operand is 64 rows, so half of the 128-row tile is padding
(at M=1, 127 of 128 rows).

**Triton IR** (`*.ttir.txt`): `tt.dot_scaled %4 scale %8, %10 scale %9, %arg7
lhs = e4m3 rhs = e4m3 {fastMath = true}`.

**Where the block-level config becomes pass options** (headers of the
Triton pass dump, `*.triton-to-llvm.txt`, built by
`xtile_compiler.cc:548-555`):

```
convert-triton-to-tritongpu{enable-source-remat=false num-ctas=1 num-warps=4 target=cuda:120 threads-per-warp=32}
tritongpu-pipeline{dump-intermediate-steps=false num-stages=1}
tritongpu-assign-latencies{num-stages=1}
triton-xla-extract-insert-to-triton{allow_tdm=false allow_tma=false num_stages=1}
```

**TTGIR.** `TritonGPUAccelerateMatmul` keeps `tt.dot_scaled` and gives it an
`#ttg.nvidia_mma` layout (no upcast ops). With `num-stages=1` the pipeliner
adds no asynchronous copies: the IR before `ConvertTritonGPUToLLVM` has 2
`ttg.local_load` and no `ttg.async_copy_global_to_local`.

**PTX** (`.target sm_120a`): 32 x
`mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0`.

**SASS**: 32 x `QMMA.SF.16832.F32.E4M3.E4M3.E8`, 24 `LDSM.16.M88.4`, 8
`LDG.E.128`, no `LDGSTS` (no cp.async); ptxas: 152 registers, 0 spill bytes.

## MXFP4 (E2M1), M=1: RTX 5090 vs RTX 3090

| stage | sm_120 | sm_86 |
|---|---|---|
| fusion config | 128x16, 4 warps, 1 stage | 128x32, 4 warps, 1 stage |
| after `TritonGPUAccelerateMatmul` | `tt.dot_scaled` kept, `#ttg.nvidia_mma` | rewritten: 2 x `ttg.fp4_to_fp` (operand upcast) + `tt.dot` |
| PTX MMA | 16 x `mma.sync...m16n8k64...kind::mxf4nvf4.block_scale.scale_vec::2X...e2m1.e2m1.f32.ue8m0` | 64 x `mma.sync...m16n8k16.row.col.f32.bf16.bf16.f32` |
| SASS | 16 x `OMMA.SF.16864.F32.E2M1.E2M1.E8` | 64 x `HMMA.16816.F32.BF16` + 128 x `HFMA2.BF16_V2` (scale applied in bf16) |
| registers / spills | 96 / 0 | 197 / 0 |

On sm_86 every MX element is upcast in registers and the 128-row tile is
padded from 1 row, which is why the fused kernel is slower than a bf16 GEMV
there (121.0 vs 40.5 us, `results/cuda_sm86/bench_dot_triton_only.md`).

## MXFP8 (E4M3) on the RTX 3090: no Triton kernel

`scaled-dot-rewriter` (dump index 11) removes the scaled dot before fusion
(`support.cc:828-838`), and priority fusion produces 4 kernels: two loop
fusions computing `convert(q) * broadcast(scale)` in f32 (`FMUL`) and storing
bf16, a split-K Triton GEMM (tile 1x64x64, `num-stages=3`, so here the
pipeliner does emit cp.async: 12 `LDGSTS.E.BYPASS.LTC128B.128`, 6
`LDGDEPBAR`, 16 `HMMA.16816.F32.BF16`) and the split-K reduction.

## The strength-reduced bf16 GEMV (x[1,4096] . w[1024,4096]^T)

`dot-strength-reduction` (dump index 9) replaces the dot; priority fusion
makes one `kInput` reduction fusion. The multiply in SASS:

* sm_120: 4 x `HMUL2.BF16_V2` + 4 x `HFMA2.BF16_V2`, then `FADD`: products
  rounded to bf16.
* sm_86: 16 x `FMUL`, then `FADD`: products in f32.

See `docs/gemv_strength_reduction.md`.
