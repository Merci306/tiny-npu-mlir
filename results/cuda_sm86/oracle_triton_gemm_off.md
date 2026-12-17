Command: `python scripts/oracle_verify.py --only bf16_dot,mxe4m3_dot,mxe5m2_dot,mxe2m1_dot --out results/cuda_sm86/oracle_triton_gemm_off.json`

XLA_FLAGS: `--xla_gpu_enable_triton_gemm=false`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 3090', 'jax': '0.12.1', 'python': '3.12.13', 'compute_capability': '8.6', 'jaxlib': '0.12.1'}

| case | variant | shape | pass | cosine | rel_max | bound_ratio | quant_cosine | scale/elem bits equal |
|---|---|---|---|---|---|---|---|---|
| bf16_dot | dot | M1_N4096_K4096 | False | 0.9999968 | 3.73e-03 | 1.974 | - | - |
| bf16_dot | dot | M16_N4096_K4096 | True | 0.9999985 | 2.60e-03 | 0.824 | - | - |
| bf16_dot | dot | M64_N4096_K4096 | False | 0.9999980 | 2.86e-03 | 2.084 | - | - |
| bf16_dot | dot | M512_N4096_K4096 | False | 0.9999955 | 1.59e-03 | 4.773 | - | - |
| bf16_dot | dot | M333_N1000_K2048 | False | 0.9999974 | 1.87e-03 | 7.310 | - | - |
| mxe4m3_dot | scaled_dot | M1_N4096_K4096 | False | 0.9999975 | 2.65e-03 | 2.165 | 0.99941 | - |
| mxe4m3_dot | dequant_dot | M1_N4096_K4096 | False | 0.9999975 | 2.65e-03 | 2.165 | 0.99941 | - |
| mxe4m3_dot | scaled_dot | M16_N4096_K4096 | True | 0.9999988 | 2.03e-03 | 0.842 | 0.99904 | - |
| mxe4m3_dot | dequant_dot | M16_N4096_K4096 | True | 0.9999988 | 2.03e-03 | 0.842 | 0.99904 | - |
| mxe4m3_dot | scaled_dot | M64_N4096_K4096 | False | 0.9999982 | 1.59e-03 | 1.976 | 0.99920 | - |
| mxe4m3_dot | dequant_dot | M64_N4096_K4096 | False | 0.9999982 | 1.59e-03 | 1.976 | 0.99920 | - |
| mxe4m3_dot | scaled_dot | M512_N4096_K4096 | False | 0.9999955 | 1.66e-03 | 5.658 | 0.99916 | - |
| mxe4m3_dot | dequant_dot | M512_N4096_K4096 | False | 0.9999955 | 1.66e-03 | 5.658 | 0.99916 | - |
| mxe4m3_dot | scaled_dot | M333_N1000_K2048 | False | 0.9999974 | 2.01e-03 | 6.051 | 0.99925 | - |
| mxe4m3_dot | dequant_dot | M333_N1000_K2048 | False | 0.9999974 | 2.01e-03 | 6.051 | 0.99925 | - |
| mxe5m2_dot | scaled_dot | M1_N4096_K4096 | False | 0.9999966 | 3.93e-03 | 2.075 | 0.99755 | - |
| mxe5m2_dot | dequant_dot | M1_N4096_K4096 | False | 0.9999966 | 3.93e-03 | 2.075 | 0.99755 | - |
| mxe5m2_dot | scaled_dot | M16_N4096_K4096 | True | 0.9999989 | 1.73e-03 | 0.832 | 0.99696 | - |
| mxe5m2_dot | dequant_dot | M16_N4096_K4096 | True | 0.9999989 | 1.73e-03 | 0.832 | 0.99696 | - |
| mxe5m2_dot | scaled_dot | M64_N4096_K4096 | False | 0.9999979 | 2.80e-03 | 1.784 | 0.99724 | - |
| mxe5m2_dot | dequant_dot | M64_N4096_K4096 | False | 0.9999979 | 2.80e-03 | 1.784 | 0.99724 | - |
| mxe5m2_dot | scaled_dot | M512_N4096_K4096 | False | 0.9999954 | 1.66e-03 | 5.623 | 0.99706 | - |
| mxe5m2_dot | dequant_dot | M512_N4096_K4096 | False | 0.9999954 | 1.66e-03 | 5.623 | 0.99706 | - |
| mxe5m2_dot | scaled_dot | M333_N1000_K2048 | False | 0.9999975 | 1.90e-03 | 6.598 | 0.99702 | - |
| mxe5m2_dot | dequant_dot | M333_N1000_K2048 | False | 0.9999975 | 1.90e-03 | 6.598 | 0.99702 | - |
| mxe2m1_dot | scaled_dot | M1_N4096_K4096 | False | 0.9999977 | 2.67e-03 | 2.651 | 0.98807 | - |
| mxe2m1_dot | dequant_dot | M1_N4096_K4096 | False | 0.9999977 | 2.67e-03 | 2.651 | 0.98807 | - |
| mxe2m1_dot | scaled_dot | M16_N4096_K4096 | True | 0.9999987 | 1.54e-03 | 0.820 | 0.98462 | - |
| mxe2m1_dot | dequant_dot | M16_N4096_K4096 | True | 0.9999987 | 1.54e-03 | 0.820 | 0.98462 | - |
| mxe2m1_dot | scaled_dot | M64_N4096_K4096 | False | 0.9999981 | 1.60e-03 | 1.703 | 0.98833 | - |
| mxe2m1_dot | dequant_dot | M64_N4096_K4096 | False | 0.9999981 | 1.60e-03 | 1.703 | 0.98833 | - |
| mxe2m1_dot | scaled_dot | M512_N4096_K4096 | False | 0.9999957 | 2.07e-03 | 4.545 | 0.98671 | - |
| mxe2m1_dot | dequant_dot | M512_N4096_K4096 | False | 0.9999957 | 2.07e-03 | 4.545 | 0.98671 | - |
| mxe2m1_dot | scaled_dot | M333_N1000_K2048 | False | 0.9999977 | 1.87e-03 | 6.606 | 0.98759 | - |
| mxe2m1_dot | dequant_dot | M333_N1000_K2048 | False | 0.9999977 | 1.87e-03 | 6.606 | 0.98759 | - |

pass=7 fail=28 unsupported=0
