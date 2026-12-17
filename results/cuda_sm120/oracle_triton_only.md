Command: `python scripts/oracle_verify.py --only bf16_dot,mxe4m3_dot,mxe5m2_dot,mxe2m1_dot --out results/cuda_sm120/oracle_triton_only.json`

XLA_FLAGS: `--xla_gpu_cublas_fallback=false`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 5090', 'jax': '0.12.1', 'python': '3.13.13', 'compute_capability': '12.0', 'jaxlib': '0.12.1'}

| case | variant | shape | pass | cosine | rel_max | bound_ratio | quant_cosine | scale/elem bits equal |
|---|---|---|---|---|---|---|---|---|
| bf16_dot | dot | M1_N4096_K4096 | True | 0.9999987 | 1.92e-03 | 0.752 | - | - |
| bf16_dot | dot | M16_N4096_K4096 | True | 0.9999985 | 2.60e-03 | 0.824 | - | - |
| bf16_dot | dot | M64_N4096_K4096 | True | 0.9999986 | 2.86e-03 | 0.860 | - | - |
| bf16_dot | dot | M512_N4096_K4096 | True | 0.9999987 | 1.23e-03 | 0.875 | - | - |
| bf16_dot | dot | M333_N1000_K2048 | True | 0.9999987 | 1.75e-03 | 0.911 | - | - |
| mxe4m3_dot | scaled_dot | M1_N4096_K4096 | True | 0.9999984 | 2.02e-03 | 0.763 | 0.99940 | - |
| mxe4m3_dot | dequant_dot | M1_N4096_K4096 | True | 0.9999984 | 2.02e-03 | 0.763 | 0.99940 | - |
| mxe4m3_dot | scaled_dot | M16_N4096_K4096 | True | 0.9999988 | 2.03e-03 | 0.842 | 0.99904 | - |
| mxe4m3_dot | dequant_dot | M16_N4096_K4096 | True | 0.9999988 | 2.03e-03 | 0.842 | 0.99904 | - |
| mxe4m3_dot | scaled_dot | M64_N4096_K4096 | True | 0.9999987 | 1.59e-03 | 0.847 | 0.99920 | - |
| mxe4m3_dot | dequant_dot | M64_N4096_K4096 | True | 0.9999987 | 1.59e-03 | 0.847 | 0.99920 | - |
| mxe4m3_dot | scaled_dot | M512_N4096_K4096 | True | 0.9999987 | 1.02e-03 | 0.864 | 0.99916 | - |
| mxe4m3_dot | dequant_dot | M512_N4096_K4096 | True | 0.9999987 | 1.02e-03 | 0.864 | 0.99916 | - |
| mxe4m3_dot | scaled_dot | M333_N1000_K2048 | True | 0.9999986 | 2.01e-03 | 0.905 | 0.99925 | - |
| mxe4m3_dot | dequant_dot | M333_N1000_K2048 | True | 0.9999986 | 2.01e-03 | 0.905 | 0.99925 | - |
| mxe5m2_dot | scaled_dot | M1_N4096_K4096 | True | 0.9999987 | 1.72e-03 | 0.768 | 0.99755 | - |
| mxe5m2_dot | dequant_dot | M1_N4096_K4096 | True | 0.9999987 | 1.72e-03 | 0.768 | 0.99755 | - |
| mxe5m2_dot | scaled_dot | M16_N4096_K4096 | True | 0.9999989 | 1.73e-03 | 0.832 | 0.99696 | - |
| mxe5m2_dot | dequant_dot | M16_N4096_K4096 | True | 0.9999989 | 1.73e-03 | 0.832 | 0.99696 | - |
| mxe5m2_dot | scaled_dot | M64_N4096_K4096 | True | 0.9999985 | 2.80e-03 | 0.861 | 0.99724 | - |
| mxe5m2_dot | dequant_dot | M64_N4096_K4096 | True | 0.9999985 | 2.80e-03 | 0.861 | 0.99724 | - |
| mxe5m2_dot | scaled_dot | M512_N4096_K4096 | True | 0.9999987 | 1.11e-03 | 0.876 | 0.99706 | - |
| mxe5m2_dot | dequant_dot | M512_N4096_K4096 | True | 0.9999987 | 1.11e-03 | 0.876 | 0.99706 | - |
| mxe5m2_dot | scaled_dot | M333_N1000_K2048 | True | 0.9999986 | 1.90e-03 | 0.926 | 0.99702 | - |
| mxe5m2_dot | dequant_dot | M333_N1000_K2048 | True | 0.9999986 | 1.90e-03 | 0.926 | 0.99702 | - |
| mxe2m1_dot | scaled_dot | M1_N4096_K4096 | True | 0.9999990 | 1.40e-03 | 0.720 | 0.98802 | - |
| mxe2m1_dot | dequant_dot | M1_N4096_K4096 | True | 0.9999990 | 1.40e-03 | 0.720 | 0.98802 | - |
| mxe2m1_dot | scaled_dot | M16_N4096_K4096 | True | 0.9999987 | 1.54e-03 | 0.820 | 0.98462 | - |
| mxe2m1_dot | dequant_dot | M16_N4096_K4096 | True | 0.9999987 | 1.54e-03 | 0.820 | 0.98462 | - |
| mxe2m1_dot | scaled_dot | M64_N4096_K4096 | True | 0.9999986 | 1.60e-03 | 0.837 | 0.98833 | - |
| mxe2m1_dot | dequant_dot | M64_N4096_K4096 | True | 0.9999986 | 1.60e-03 | 0.837 | 0.98833 | - |
| mxe2m1_dot | scaled_dot | M512_N4096_K4096 | True | 0.9999987 | 2.07e-03 | 0.871 | 0.98670 | - |
| mxe2m1_dot | dequant_dot | M512_N4096_K4096 | True | 0.9999987 | 2.07e-03 | 0.871 | 0.98670 | - |
| mxe2m1_dot | scaled_dot | M333_N1000_K2048 | True | 0.9999987 | 1.28e-03 | 0.922 | 0.98759 | - |
| mxe2m1_dot | dequant_dot | M333_N1000_K2048 | True | 0.9999987 | 1.28e-03 | 0.922 | 0.98759 | - |

pass=35 fail=0 unsupported=0
