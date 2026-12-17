# Block-scaled dot in XLA:GPU: where it fuses and where it falls apart

This note follows a block-scaled (MX) matmul from JAX down to the GPU kernel,
with source locations for every decision, and then lists what was observed on
an RTX 3090 (sm_86) and an RTX 5090 (sm_120).

Two XLA revisions matter:

* **jaxlib 0.12.1** (the measured behaviour) is built from
  openxla/xla@`97b8433` (2026-11-17), pinned in JAX's `MODULE.bazel` at JAX
  commit `f89b64d` (`jaxlib/version.py: _git_hash`).
* **openxla/xla@`88251cf`** (2026-12-16) is the tree built from source here
  and the base of the patch in `patches/`.

The logic below is the same in both; files moved between them
(`xla/service/gpu/*` and `xla/backends/gpu/transforms/*` became
`xla/backends/gpu/*` and `xla/backends/gpu/hlo/transforms/*`). Line numbers
are for `88251cf` unless marked `[97b8433]`.

## 1. From JAX to `kScaledDot`

| step | where | what happens |
|---|---|---|
| `jax.lax.scaled_dot(lhs, rhs, lhs_scale=, rhs_scale=)` | jax 0.12.1 `jax/_src/lax/scaled_dot.py:186` | `@partial(lax.composite, name="xla.scaled_dot")`: emits a `stablehlo.composite "xla.scaled_dot"` whose decomposition is broadcast scales, convert to bf16, multiply, `dot_general` |
| `jax.nn.scaled_matmul` | `jax/_src/cudnn/scaled_matmul_stablehlo.py:44,99,189` | on CUDA a different route: custom call `__op$block_scaled_dot` (ROCm and oneAPI use `lax.scaled_dot` instead) |
| composite to HLO op | `xla/backends/gpu/hlo/gpu_pipeline.cc:42` (and `:148` after SPMD) | pass `composite-rewriter` |
| | `xla/backends/gpu/hlo/transforms/composite_rewriter.cc:103-125` | matches `composite.name == "xla.scaled_dot"` |
| | `composite_rewriter.cc:127-142, 184-187` | only one contracting dimension and at most one batch dimension; anything else is logged (`LOG(ERROR)`) and left as the composite call, i.e. its bf16 decomposition |
| | `composite_rewriter.cc:144-158` | `HloInstruction::CreateScaledDot` |
| `__op$block_scaled_dot` | `xla/backends/gpu/nvptx_compiler.cc:297-301` | `BlockScalingRewriter`, with a cuDNN version only on Blackwell (`IsAtLeastBlackwell`); otherwise expanded to dequantize + dot |

The hand-written `hlo_cases/02c_scaled_dot_mxfp8_kscaleddot.hlo` uses
`scaled-dot` directly. jaxlib's HLO-to-StableHLO translation has no mapping
for it (it becomes `mhlo.unknown`, `tests/test_hlo_cases.py`), so from JAX the
composite is the only way in; `run_hlo_module` runs the file fine.

## 2. Keep it, or decompose it?

`kScaledDot` is decomposed twice in the pipeline, once before fusion with a
filter and once after GEMM fusion without one.

| where | decision |
|---|---|
| `xla/backends/gpu/gpu_compiler.cc:835-843` | `ScaledDotRewriter` with filter `IsScaledDotSupportedByBackend` (`:782-807`): decompose unless a backend can take it |
| `gpu_compiler.cc:792-794` | Triton GEMM disabled (`--xla_gpu_enable_triton_gemm=false`): always decompose |
| `gpu_compiler.cc:730-748` | Triton: needs `--xla_gpu_experimental_scaled_dot_with_triton` (default **true**, `xla/debug_options_flags.cc:584`; `[97b8433] :577`), the TRITON autotuning backend, and `IsTritonSupportedInstruction` |
| `gpu_compiler.cc:750-780` | otherwise cuDNN: needs the CUDNN_FISSION autotuning backend, `CudnnScaledDotHelper::IsAvailable`, supported types/shapes |
| `xla/backends/gpu/codegen/triton/support.cc:800-868` | `IsTritonSupportedScaledDot` (`[97b8433] :825`) |
| `support.cc:803-808` | CUDA before Ampere: no |
| `support.cc:816-825` | operand types: F8E4M3FN, F4E2M1FN, F8E5M2, BF16 |
| **`support.cc:828-838`** | **F8E4M3FN operands or scales before Ada (sm_89): no** (the comment: lowering `tt.dot_scaled` "needs F8E4M3FN conversions, which Triton only supports from Ada onwards"; `[97b8433] :862`). This is why MXFP8-E4M3 has no Triton path on an RTX 3090 |
| `support.cc:839-862` | scale types: F8E4M3FN, F8E5M2, F8E8M0FNU, S8 |
| `support.cc:777-798, 863-866` | Blackwell (`IsAtLeastBlackwell`, which includes sm_120): block size 16 only for NVFP4 (E2M1 with E4M3 scales) |
| `gpu_compiler.cc:2180-2186` | `GemmFusion` (pass name `triton-gemm-rewriter`, `gemm_fusion.h:38`) wraps each surviving `kScaledDot` into a `__triton_nested_gemm_fusion` for the autotuner |
| `gpu_compiler.cc:2188-2190` | unfiltered `ScaledDotRewriter`: decomposes whatever GEMM fusion did not take |
| `xla/backends/gpu/hlo/transforms/scaled_dot_rewriter.cc:179-214` | the decomposition: `convert` both sides to a common type (`GetTargetType`, `:52-70`: both narrower than 16 bits gives BF16), `BroadcastAndReshape` the scales (`:115-154`: broadcast to `[.., K/32, 32]`, reshape to `[.., K]`), multiply, `dot` |

The autotuner can still replace a Triton scaled-dot fusion by "decompose +
cuBLAS" (fission). On sm_86 it did so for MXFP4 at M=64 and M=4096 and for
E5M2 at M=4096 (`results/cuda_sm86/fusion_default.md`), and the choice can
differ between runs of the same program: in the timing run, MXFP4 at M=1 also
went to fission (`results/cuda_sm86/bench_dot.md`, 3 kernels).

## 3. What a decomposed scaled dot becomes

After decomposition the dot's operands are `multiply(convert(q),
reshape(broadcast(convert(scale))))`. GEMM fusion does not pull that multiply
into the Triton GEMM:

| where | rule |
|---|---|
| `xla/backends/gpu/hlo/transforms/fusion/gemm_fusion.cc:1103-1140` | `ShouldFuseOperand`: allow if `IsBinaryElementwiseOfBroadcastParamOrConst` or `IsInputWorthFusing`, else "Not obviously profitable to fuse as input." (`:1139`) |
| `gemm_fusion.cc:936-948` | `IsBinaryElementwiseOfBroadcastParamOrConst`: needs a direct `broadcast(parameter or constant)` operand. The scale reaches the multiply through `convert`, `broadcast`, `reshape`, so this does not match |
| `gemm_fusion.cc:215-227` | `IsInputWorthFusing`, `kMultiply` case: only with `--xla_gpu_experimental_enable_subchannel_dequantisation_fusion`, default **false** (`debug_options_flags.cc:411`) |

So the dequantized bf16 operands are written to HBM by separate loop fusions
and read back by the GEMM. In jaxlib 0.12.1 the flag is read in
`xla/service/gpu/triton_tiling_propagation.cc:856,1109` `[97b8433]`. Turned
on (`results/cuda_sm86/fusion_subchannel_on.md`), GEMM fusion on sm_86 does
take the multiply and the scale broadcast into the Triton GEMM, but the
E4M3-to-bf16 and E8M0-to-bf16 converts stay outside as four loop fusions:
Triton cannot convert F8E4M3FN before Ada (the reason given at
`support.cc:828-829`). The bf16 copies still round-trip through HBM, and
decode gets slower: 114.3 vs 104.8 us at M=1, 208.3 vs 115.6 us at M=64
(`results/cuda_sm86/bench_dot_subchannel.md` vs `bench_dot.md`). The
`jnp.repeat`-based `dequant_dot` variant is not affected by the flag on
either GPU.

## 4. Inside the Triton fusion

`xla/backends/gpu/codegen/triton/xtile_compiler.cc:423-450` tiles the fusion
into the `xtile` dialect (`xtile.dot_scaled`), lowers it to Triton IR
(`tt.dot_scaled`) and dumps both (`*.before_validation.ttir.txt`,
`*.ttir.txt`). `:548-555` builds the pass pipeline with `num_warps`,
`num_ctas` and `num_stages` from the fusion's `block_level_fusion_config`.
What happens to `tt.dot_scaled` is decided by Triton's
`TritonGPUAccelerateMatmul` pass (see `docs/ir_descent_notes.md`):

* **sm_120**: native block-scaled MMA.
  MXFP8: `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0`;
  MXFP4: `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0`
  (`results/cuda_sm120/fusion_default.md`).
* **sm_86**: decomposed in registers: `ttg.fp4_to_fp` (E2M1) upcast, then a
  bf16 `tt.dot`; PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`,
  SASS `HMMA.16816.F32.BF16`, 197 registers, no spills
  (`results/cuda_sm86/dumps/mxe2m1_dot.scaled_dot.1x4096x4096.md`).

## 5. Observed, per device (jaxlib 0.12.1, N = K = 4096)

Kernels per call and GPU time from `results/*/bench_dot.md`
(`python scripts/bench_shapes.py --suite dot`), fusion structure from
`results/*/fusion_default.md`.

| | sm_120 (RTX 5090) | sm_86 (RTX 3090) |
|---|---|---|
| MXFP8 E4M3 `scaled_dot` | 1 Triton kernel, native `mxf8f6f4.block_scale` MMA | decomposed (`support.cc:828-838`): 2 dequant loop fusions + bf16 GEMM |
| MXFP8 E5M2 | 1 Triton kernel, native MMA | Triton with in-register upcast (M <= 64); decompose + cuBLAS at M=4096 |
| MXFP4 E2M1 | 1 Triton kernel, native `mxf4nvf4.block_scale` MMA | Triton with in-register upcast or decompose + cuBLAS, autotuner-dependent |
| decode M=1: bf16 / MXFP8 / MXFP4 (us) | 21.4 / 19.2 / 14.4 | 40.0 / 104.8 / 115.9 |
| prefill M=4096: bf16 / MXFP8 / MXFP4 (us) | 678.0 / 390.6 / 255.9 | 2043.9 / 2164.5 / 2162.3 |

On the 3090 every MX path is slower than not quantizing at all; on the 5090
the fused kernel wins clearly for prefill but barely for decode (section 6).

## 6. Gaps found, ranked by measured cost

1. **The scaled-dot autotuning search space is fixed and excludes every good
   decode config.** `TritonBackend::GetSupportedConfigsForScaledDot`
   (`xla/backends/gpu/core/autotuner/triton.cc:524-575`;
   `[97b8433] xla/backends/gpu/autotuner/triton.cc:204-260`) offers only
   `block_m` in {128, 256}, `block_n` in {16..256}, `block_k` in {128, 256},
   always `num_stages=1`, `num_warps=4`, with `TODO(b/436988479): fine tune the
   search space`. At M=1 that is a 128-row tile with 127 rows of padding and
   no software pipelining. Forcing other configs through
   `--xla_gpu_override_triton_configs_file` (`scripts/scaled_dot_config_sweep.py`,
   `results/*/scaled_dot_config_sweep.md`), GPU time per call, median:

   | | autotuner's space | best forced config | |
   |---|---|---|---|
   | sm_120 MXFP8, M=1 | 19.4 us (128,16,256, 1 stage) | 12.9 us (16,64,256, 3 stages) | 1.50x |
   | sm_120 MXFP8, M=64 | 25.6 us | 14.2 us (32,64,256, 3 stages) | 1.80x |
   | sm_120 MXFP4, M=1 | 13.2 us | 8.2 us (16,64,256, 3 stages) | 1.61x |
   | sm_120 MXFP4, M=4096 | 255.9 us (autotuned, `bench_dot_triton_only.md`) | 169.5 us (128,128,256, 3 stages, 8 warps) | 1.51x |
   | sm_120 MXFP8, M=4096 | 389.4 us (autotuned, `bench_dot_triton_only.md`) | 366.8 us (64,64,256, 2 stages) | 1.06x |
   | sm_86 MXFP4, M=1 | 121.0 us (autotuned, `bench_dot_triton_only.md`) | 25.6 us (16,64,256, 3 stages) | 4.7x |

   (bm, bn, bk) = block_m, block_n, block_k; all p10-p90 intervals of the
   compared pairs are disjoint. With the better config MXFP4 decode on the
   RTX 3090 beats the bf16 GEMV (25.6 vs 40.0 us) instead of losing 3x. Some
   forced configs are rejected by XLA itself: for MXFP8 (128,64,256, 1 stage)
   the Triton compile reports `RESOURCE_EXHAUSTED: Discarding compilation due to
   register spilling`.
2. **sm_86 E4M3 fallback** (`support.cc:828-838` + section 3): MXFP8 decode is
   2.6x slower than bf16 (104.8 vs 40.0 us at M=1); no config can help since
   no Triton kernel is formed.
3. **Attention is never one kernel**: XLA emits 4 to 8 kernels for GQA
   (`dot`, softmax pieces, `dot`); cuDNN's fused attention is 1 to 2. Prefill
   at 4096 tokens: 835.3 us (cuDNN) vs 4153.7 us (`jax.nn.dot_product_attention`
   with `implementation="xla"`) vs 6742.4 us (einsum) on sm_120
   (`results/cuda_sm120/bench_attn.md`).
4. **Activation quantization is not fused into the GEMM**: RMSNorm, the
   per-block amax reduction and the quantizing convert are 3 to 4 kernels in
   front of the scaled dot (`results/cuda_sm120/fusion_default.md`); the
   reduction cannot be a GEMM prologue.
5. **Small bf16 GEMVs lose precision on sm_90+**: see
   `docs/gemv_strength_reduction.md` and `patches/`.
