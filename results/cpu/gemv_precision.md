Command: `python scripts/gemv_precision.py --out results/cpu/gemv_precision.json`

Device: {'platform': 'cpu', 'device_kind': 'cpu', 'jax': '0.12.1', 'python': '3.12.13', 'jaxlib': '0.12.1'}

bound_ratio = max over elements of |err| / (2^-8 |y| + K 2^-24 (|x| @ |w|^T)); <= 1 means consistent with exact products + f32 accumulation + one final bf16 rounding.

| shape | variant | (M+N)K < 1e7 | kernels | bound_ratio (max) | rel_rms (mean) | GPU us median [p10,p90] |
|---|---|---|---|---|---|---|
| M1_N256_K512 | bf16_out | True | kLoop[convert], kLoop[convert], dot, kLoop[convert] | 0.92 | 1.59e-03 | - |
| M1_N256_K512 | f32_out_cast | True | kLoop[], kCustom[dot], kLoop[convert] | 0.92 | 1.59e-03 | - |
| M1_N1024_K4096 | bf16_out | True | kLoop[], kCustom[dot], kLoop[] | 0.70 | 1.75e-03 | - |
| M1_N1024_K4096 | f32_out_cast | True | kLoop[], kCustom[dot], kLoop[convert] | 0.70 | 1.75e-03 | - |
| M1_N2048_K4096 | bf16_out | True | kLoop[], kCustom[dot], kLoop[] | 0.70 | 1.82e-03 | - |
| M1_N2048_K4096 | f32_out_cast | True | kLoop[], kCustom[dot], kLoop[convert] | 0.70 | 1.82e-03 | - |
| M1_N4096_K2048 | bf16_out | True | kLoop[convert], kLoop[convert], dot, kLoop[convert] | 0.88 | 1.59e-03 | - |
| M1_N4096_K2048 | f32_out_cast | True | kLoop[], kCustom[dot], kLoop[convert] | 0.88 | 1.59e-03 | - |
| M1_N4096_K4096 | bf16_out | False | kLoop[], kCustom[dot], kLoop[] | 0.79 | 1.64e-03 | - |
| M1_N4096_K4096 | f32_out_cast | False | kLoop[], kCustom[dot], kLoop[convert] | 0.79 | 1.64e-03 | - |
| M1_N14336_K4096 | bf16_out | False | kLoop[convert], kLoop[convert], dot, kLoop[convert] | 0.79 | 1.70e-03 | - |
| M1_N14336_K4096 | f32_out_cast | False | kLoop[], kCustom[dot], kLoop[convert] | 0.79 | 1.70e-03 | - |
