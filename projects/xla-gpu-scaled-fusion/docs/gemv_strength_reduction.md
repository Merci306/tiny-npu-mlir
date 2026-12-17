# Small bf16 GEMVs lose precision on sm_90+ (and a fix)

## Symptom

`tests/test_numerics.py` checks every dot against an a-priori bound: with the
products formed exactly, f32 accumulation and one final rounding to bf16,

    |y - y_ref| <= 2^-8 |y_ref| + K * 2^-24 * (|x| @ |w|^T)    (element-wise)

On the RTX 5090 one case broke it: a bf16 dot with M=1, N=256, K=512, by 8x.
`scripts/gemv_precision.py` measures it across Llama-3-8B decode GEMVs
(batch 1), three seeds each, `bound_ratio` = worst |error| / bound:

| x[1,K] . w[N,K]^T, bf16 out | (M+N)K < 1e7 | sm_120: bf16 out | sm_120: products in f32 | sm_86 (both) | CPU (both) |
|---|---|---|---|---|---|
| N=256, K=512 | yes | **18.90** | 0.92 | 0.92 | 0.92 |
| N=1024, K=4096 (k/v_proj) | yes | **1.75** | 0.70 | 0.70 | 0.70 |
| N=2048, K=4096 | yes | **2.32** | 0.70 | 0.70 | 0.70 |
| N=4096, K=2048 | yes | **5.51** | 0.88 | 0.88 | 0.88 |
| N=4096, K=4096 (q/o_proj) | no | 0.79 | 0.79 | 0.79 | 0.79 |
| N=14336, K=4096 (gate/up) | no | 0.79 | 0.79 | 0.79 | 0.79 |

Sources: `results/cuda_sm120/gemv_precision.md`,
`results/cuda_sm86/gemv_precision.md`, `results/cpu/gemv_precision.md`
(command: `python scripts/gemv_precision.py --out results/<tag>/gemv_precision.json`).
"Products in f32" is `dot_general(..., preferred_element_type=f32)` followed by
a cast to bf16. The column `(M+N)K < 1e7` is the GPU rule below; the CPU
backend does not apply it.

## Cause

`DotStrengthReduction` (`xla/backends/gpu/hlo/transforms/dot_strength_reduction.cc`,
openxla/xla@`88251cf`) turns a vector x matrix dot into an elementwise
multiply and a reduction when `(M + N) * K < 10,000,000` (`:733-735`, via
`IsMatrixMultiplicationTooSmallForRewriting`, `hlo/utils/dot_utils.cc:44-78`).
Before the multiply it converts both operands to the dot's *output* type:

```cpp
// dot_strength_reduction.cc:648-649
    // Convert operands to the dot resulting type.
    operands[i] = ConvertTo(operands[i], dot->shape().element_type(), metadata);
```

For a bf16-output dot that is a bf16 multiply: every product is rounded to 8
significant bits before `ReduceDimensions` converts to the f32 accumulator.
A GEMM (Triton or cuBLAS) forms the same products exactly.

Why only sm_90 and newer: `GpuFloatSupport` reports bf16 `add`/`multiply` as
supported only on Hopper and later (`hlo/utils/gpu_float_support.cc:196-204`).
On Ampere, FloatNormalization moves the multiply to f32 and the products
happen to stay exact; the sm_86 column above shows bf16 and f32 products
giving identical results. The existing unit tests encode the bf16 multiply
(`UpcastInReduction`, `MaintainsMetadata`, `UpcastInReductionF8E4M3FN` in
`dot_strength_reduction_test.cc:78-174`), the f8 case even multiplies in
`f8e4m3fn`.

The same code is in jaxlib 0.12.1's XLA (`97b8433`,
`xla/backends/gpu/transforms/dot_strength_reduction.cc:631-632`), which is what
the measurements above ran.

## Fix

`patches/0001-XLA-GPU-DotStrengthReduction-multiply-in-the-accumul.patch`
(against `88251cf`):

```cpp
    // Multiply in the accumulator type, as a GEMM does: the product of two
    // narrower floats is exact there, so e.g. a bf16 dot does not round every
    // product to bf16 before the reduction.
    operands[i] = ConvertTo(operands[i], GetGemmAccumulatorType(dot), metadata);
```

`GetGemmAccumulatorType` (`dot_utils.cc:119-135`) returns the algorithm's
accumulator if one is set, f32 for floating outputs up to 32 bits, and the
output type otherwise, so integer, f64 and complex dots are unchanged, and so
are f32 dots.

Tests (`dot_strength_reduction_test.cc`): the three tests above now expect the
convert before the multiply; a new test evaluates the rewritten module with
`HloEvaluator` on `dot([a, c], [a, -1])`, `a = 1 + 2^-7`, `c = 1 + 2^-6`.
Both are exact in bf16 and `bf16(a*a) == c`, so bf16 products cancel to 0
while the exact answer is `2^-14`.

Red/green on the RTX 5090 host (`bazel test
//xla/backends/gpu/hlo/transforms:dot_strength_reduction_test`,
`results/xla_source/patch_red_green.txt`):

| tree | result |
|---|---|
| tests changed, fix not applied | 4 failed (the 3 updated tests + the new one), 51 passed |
| tests + fix | 55 / 55 passed |

End to end with the source-built XLA on the RTX 5090,
`run_hlo_module --platform=CUDA --reference_platform=interpreter
hlo_cases/05_gemv_bf16_strength_reduced.hlo` (x[1,4096] . w[1024,4096]^T):
16 of 1,024 outputs differ from the interpreter by one bf16 ulp without the
patch, none with it; the other `hlo_cases` give identical results with and
without (`results/xla_source/{baseline,patched}/run_hlo_module_summary.txt`).

## Cost

The reduction fusion is memory bound and converts to f32 for the reduce
anyway. Measured GPU time per call of the two variants on sm_120 overlaps
within the p10-p90 spread for every strength-reduced shape (e.g. N=2048,
K=4096: 11.84 [11.68, 12.10] vs 11.54 [11.33, 11.84] us); no significant
difference.

## Workaround without patching XLA

Ask for an f32 result and cast: `jax.lax.dot_general(x, w, dims,
preferred_element_type=jnp.float32).astype(jnp.bfloat16)`.
