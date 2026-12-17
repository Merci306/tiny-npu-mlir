Command: `python scripts/oracle_verify.py --only bf16_dot,mxe4m3_dot,mxe5m2_dot,mxe2m1_dot --out results/cuda_sm120/oracle_triton_gemm_off.json`

XLA_FLAGS: `--xla_gpu_enable_triton_gemm=false`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 5090', 'jax': '0.12.1', 'python': '3.13.13', 'compute_capability': '12.0', 'jaxlib': '0.12.1'}

| case | variant | shape | pass | cosine | rel_max | bound_ratio | quant_cosine | scale/elem bits equal |
|---|---|---|---|---|---|---|---|---|
| bf16_dot | dot | M1_N4096_K4096 | True | 0.9999987 | 1.92e-03 | 0.752 | - | - |
| bf16_dot | dot | M16_N4096_K4096 | False | 0.9999971 | 2.95e-03 | 2.475 | - | - |
| bf16_dot | dot | M64_N4096_K4096 | False | 0.9999975 | 2.86e-03 | 3.133 | - | - |
| bf16_dot | dot | M512_N4096_K4096 | True | 0.9999987 | 1.23e-03 | 0.875 | - | - |
| bf16_dot | dot | M333_N1000_K2048 | False | 0.9999974 | 1.87e-03 | 7.310 | - | - |
| mxe4m3_dot | scaled_dot | M1_N4096_K4096 | True | 0.9999984 | 2.02e-03 | 0.763 | 0.99940 | - |
| mxe4m3_dot | dequant_dot | M1_N4096_K4096 | True | 0.9999984 | 2.02e-03 | 0.763 | 0.99940 | - |
| mxe4m3_dot | scaled_dot | M16_N4096_K4096 | False | 0.9999968 | 4.82e-03 | 2.219 | 0.99903 | - |
| mxe4m3_dot | dequant_dot | M16_N4096_K4096 | False | 0.9999968 | 4.82e-03 | 2.219 | 0.99903 | - |
| mxe4m3_dot | scaled_dot | M64_N4096_K4096 | False | 0.9999974 | 2.56e-03 | 3.689 | 0.99921 | - |
| mxe4m3_dot | dequant_dot | M64_N4096_K4096 | False | 0.9999974 | 2.56e-03 | 3.689 | 0.99921 | - |
| mxe4m3_dot | scaled_dot | M512_N4096_K4096 | True | 0.9999987 | 1.02e-03 | 0.864 | 0.99916 | - |
| mxe4m3_dot | dequant_dot | M512_N4096_K4096 | True | 0.9999987 | 1.02e-03 | 0.864 | 0.99916 | - |
| mxe4m3_dot | scaled_dot | M333_N1000_K2048 | False | 0.9999974 | 2.01e-03 | 6.051 | 0.99925 | - |
| mxe4m3_dot | dequant_dot | M333_N1000_K2048 | False | 0.9999974 | 2.01e-03 | 6.051 | 0.99925 | - |
| mxe5m2_dot | scaled_dot | M1_N4096_K4096 | True | 0.9999987 | 1.72e-03 | 0.768 | 0.99755 | - |
| mxe5m2_dot | dequant_dot | M1_N4096_K4096 | True | 0.9999987 | 1.72e-03 | 0.768 | 0.99755 | - |
| mxe5m2_dot | scaled_dot | M16_N4096_K4096 | False | 0.9999968 | 3.99e-03 | 2.686 | 0.99695 | - |
| mxe5m2_dot | dequant_dot | M16_N4096_K4096 | False | 0.9999968 | 3.99e-03 | 2.686 | 0.99695 | - |
| mxe5m2_dot | scaled_dot | M64_N4096_K4096 | False | 0.9999974 | 2.80e-03 | 2.799 | 0.99724 | - |
| mxe5m2_dot | dequant_dot | M64_N4096_K4096 | False | 0.9999974 | 2.80e-03 | 2.799 | 0.99724 | - |
| mxe5m2_dot | scaled_dot | M512_N4096_K4096 | True | 0.9999987 | 1.11e-03 | 0.876 | 0.99706 | - |
| mxe5m2_dot | dequant_dot | M512_N4096_K4096 | True | 0.9999987 | 1.11e-03 | 0.876 | 0.99706 | - |
| mxe5m2_dot | scaled_dot | M333_N1000_K2048 | False | 0.9999975 | 1.90e-03 | 6.598 | 0.99702 | - |
| mxe5m2_dot | dequant_dot | M333_N1000_K2048 | False | 0.9999975 | 1.90e-03 | 6.598 | 0.99702 | - |
| mxe2m1_dot | scaled_dot | M1_N4096_K4096 | True | 0.9999990 | 1.40e-03 | 0.720 | 0.98802 | - |
| mxe2m1_dot | dequant_dot | M1_N4096_K4096 | True | 0.9999990 | 1.40e-03 | 0.720 | 0.98802 | - |
| mxe2m1_dot | scaled_dot | M16_N4096_K4096 | False | 0.9999975 | 1.58e-03 | 2.766 | 0.98462 | - |
| mxe2m1_dot | dequant_dot | M16_N4096_K4096 | False | 0.9999975 | 1.58e-03 | 2.766 | 0.98462 | - |
| mxe2m1_dot | scaled_dot | M64_N4096_K4096 | False | 0.9999975 | 1.73e-03 | 2.637 | 0.98831 | - |
| mxe2m1_dot | dequant_dot | M64_N4096_K4096 | False | 0.9999975 | 1.73e-03 | 2.637 | 0.98831 | - |
| mxe2m1_dot | scaled_dot | M512_N4096_K4096 | True | 0.9999987 | 2.07e-03 | 0.871 | 0.98670 | - |
| mxe2m1_dot | dequant_dot | M512_N4096_K4096 | True | 0.9999987 | 2.07e-03 | 0.871 | 0.98670 | - |
| mxe2m1_dot | scaled_dot | M333_N1000_K2048 | False | 0.9999977 | 1.87e-03 | 6.606 | 0.98759 | - |
| mxe2m1_dot | dequant_dot | M333_N1000_K2048 | False | 0.9999977 | 1.87e-03 | 6.606 | 0.98759 | - |

pass=14 fail=21 unsupported=0
