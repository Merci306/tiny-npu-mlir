Command: `python scripts/gemv_precision.py --out results/cuda_sm86/gemv_precision.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 3090', 'jax': '0.12.1', 'python': '3.12.13', 'compute_capability': '8.6', 'jaxlib': '0.12.1'}

bound_ratio = max over elements of |err| / (2^-8 |y| + K 2^-24 (|x| @ |w|^T)); <= 1 means consistent with exact products + f32 accumulation + one final bf16 rounding.

| shape | variant | (M+N)K < 1e7 | kernels | bound_ratio (max) | rel_rms (mean) | GPU us median [p10,p90] |
|---|---|---|---|---|---|---|
| M1_N256_K512 | bf16_out | True | kInput[broadcast,convert,multiply,reduce] | 0.92 | 1.59e-03 | 2.02 [1.86, 2.08] |
| M1_N256_K512 | f32_out_cast | True | kInput[broadcast,convert,multiply,reduce] | 0.92 | 1.59e-03 | 2.02 [1.89, 2.21] |
| M1_N1024_K4096 | bf16_out | True | kInput[broadcast,convert,multiply,reduce] | 0.70 | 1.75e-03 | 11.38 [11.30, 11.68] |
| M1_N1024_K4096 | f32_out_cast | True | kInput[broadcast,convert,multiply,reduce] | 0.70 | 1.75e-03 | 11.36 [11.27, 11.71] |
| M1_N2048_K4096 | bf16_out | True | kInput[broadcast,convert,multiply,reduce] | 0.70 | 1.82e-03 | 20.51 [20.45, 20.83] |
| M1_N2048_K4096 | f32_out_cast | True | kInput[broadcast,convert,multiply,reduce] | 0.70 | 1.82e-03 | 20.51 [20.48, 20.61] |
| M1_N4096_K2048 | bf16_out | True | kInput[broadcast,convert,multiply,reduce] | 0.88 | 1.59e-03 | 20.54 [20.45, 20.99] |
| M1_N4096_K2048 | f32_out_cast | True | kInput[broadcast,convert,multiply,reduce] | 0.88 | 1.59e-03 | 20.54 [20.48, 20.61] |
| M1_N4096_K4096 | bf16_out | False | __triton_nested_gemm_fusion[dot] tile=16 warps=2 stages=1 | 0.79 | 1.64e-03 | 40.40 [39.87, 41.02] |
| M1_N4096_K4096 | f32_out_cast | False | __triton_nested_gemm_fusion[convert,dot] tile=16 warps=2 stages=3 | 0.79 | 1.64e-03 | 40.10 [39.78, 40.51] |
| M1_N14336_K4096 | bf16_out | False | __triton_nested_gemm_fusion[dot] tile=64 warps=4 stages=1 | 0.79 | 1.70e-03 | 131.70 [131.11, 132.35] |
| M1_N14336_K4096 | f32_out_cast | False | __triton_nested_gemm_fusion[convert,dot] tile=16 warps=2 stages=1 | 0.79 | 1.70e-03 | 131.57 [131.24, 131.78] |
