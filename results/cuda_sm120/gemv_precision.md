Command: `python scripts/gemv_precision.py --out results/cuda_sm120/gemv_precision.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 5090', 'jax': '0.12.1', 'python': '3.13.13', 'compute_capability': '12.0', 'jaxlib': '0.12.1'}

bound_ratio = max over elements of |err| / (2^-8 |y| + K 2^-24 (|x| @ |w|^T)); <= 1 means consistent with exact products + f32 accumulation + one final bf16 rounding.

| shape | variant | (M+N)K < 1e7 | kernels | bound_ratio (max) | rel_rms (mean) | GPU us median [p10,p90] |
|---|---|---|---|---|---|---|
| M1_N256_K512 | bf16_out | True | __triton[broadcast,convert,multiply,reduce] tile=4 warps=4 stages=1 | 18.90 | 3.30e-03 | 1.34 [1.18, 1.60] |
| M1_N256_K512 | f32_out_cast | True | __triton[broadcast,convert,multiply,reduce] tile=4 warps=4 stages=1 | 0.92 | 1.59e-03 | 1.38 [1.18, 1.47] |
| M1_N1024_K4096 | bf16_out | True | __triton[broadcast,convert,multiply,reduce] tile=4 warps=8 stages=1 | 1.75 | 2.36e-03 | 6.53 [3.46, 7.07] |
| M1_N1024_K4096 | f32_out_cast | True | kInput[broadcast,convert,multiply,reduce] | 0.70 | 1.75e-03 | 6.62 [2.98, 7.01] |
| M1_N2048_K4096 | bf16_out | True | __triton[broadcast,convert,multiply,reduce] tile=4 warps=8 stages=1 | 2.32 | 2.31e-03 | 11.84 [11.68, 12.10] |
| M1_N2048_K4096 | f32_out_cast | True | kInput[broadcast,convert,multiply,reduce] | 0.70 | 1.82e-03 | 11.54 [11.33, 11.84] |
| M1_N4096_K2048 | bf16_out | True | __triton[broadcast,convert,multiply,reduce] tile=8 warps=8 stages=1 | 5.51 | 2.23e-03 | 12.50 [12.29, 12.77] |
| M1_N4096_K2048 | f32_out_cast | True | __triton[broadcast,convert,multiply,reduce] tile=8 warps=8 stages=1 | 0.88 | 1.59e-03 | 12.32 [12.19, 12.61] |
| M1_N4096_K4096 | bf16_out | False | __triton_nested_gemm_fusion[dot] tile=32 warps=2 stages=4 | 0.79 | 1.64e-03 | 21.39 [21.22, 21.70] |
| M1_N4096_K4096 | f32_out_cast | False | __triton_nested_gemm_fusion[convert,dot] tile=32 warps=2 stages=1 | 0.79 | 1.64e-03 | 21.65 [21.47, 22.24] |
| M1_N14336_K4096 | bf16_out | False | __triton_nested_gemm_fusion[dot] tile=16 warps=2 stages=3 | 0.79 | 1.70e-03 | 70.74 [70.47, 70.91] |
| M1_N14336_K4096 | f32_out_cast | False | __triton_nested_gemm_fusion[convert,dot] tile=32 warps=2 stages=1 | 0.79 | 1.70e-03 | 70.94 [70.59, 71.33] |
