# Patches against openxla/xla

## 0001: DotStrengthReduction multiplies in the accumulator type

`0001-XLA-GPU-DotStrengthReduction-multiply-in-the-accumul.patch`, made with
`git format-patch` on top of openxla/xla@`88251cf` (2026-12-16).
Not submitted upstream yet.

* What: small bf16 (and fp8, f16) vector x matrix dots that XLA:GPU rewrites
  into multiply + reduce rounded every product to the output type; on sm_90+
  that loses precision (the bf16 multiply survives FloatNormalization there).
  The patch forms the products in `GetGemmAccumulatorType(dot)`.
* Size: 1 line of logic in `xla/backends/gpu/hlo/transforms/dot_strength_reduction.cc`,
  3 updated and 1 new test in `dot_strength_reduction_test.cc`, 1 BUILD dep.
* Evidence: `docs/gemv_strength_reduction.md`; tests red without the fix
  (4 failures) and green with it (55/55), `results/xla_source/patch_red_green.txt`.

Apply and test:

```sh
cd /path/to/xla && git checkout 88251cf
git am /path/to/patches/0001-XLA-GPU-DotStrengthReduction-multiply-in-the-accumul.patch
bazel test //xla/backends/gpu/hlo/transforms:dot_strength_reduction_test
```
