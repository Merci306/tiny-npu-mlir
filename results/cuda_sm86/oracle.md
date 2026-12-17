Command: `python scripts/oracle_verify.py --out results/cuda_sm86/oracle.json`

XLA_FLAGS: ``

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 3090', 'jax': '0.12.1', 'python': '3.12.13', 'compute_capability': '8.6', 'jaxlib': '0.12.1'}

| case | variant | shape | pass | cosine | rel_max | bound_ratio | quant_cosine | scale/elem bits equal |
|---|---|---|---|---|---|---|---|---|
| bf16_dot | dot | M1_N4096_K4096 | True | 0.9999987 | 1.92e-03 | 0.752 | - | - |
| bf16_dot | dot | M16_N4096_K4096 | True | 0.9999985 | 2.60e-03 | 0.824 | - | - |
| bf16_dot | dot | M64_N4096_K4096 | True | 0.9999986 | 2.86e-03 | 0.860 | - | - |
| bf16_dot | dot | M512_N4096_K4096 | False | 0.9999955 | 1.59e-03 | 4.773 | - | - |
| bf16_dot | dot | M333_N1000_K2048 | True | 0.9999987 | 1.75e-03 | 0.911 | - | - |
| mxe4m3_dot | scaled_dot | M1_N4096_K4096 | True | 0.9999984 | 2.02e-03 | 0.763 | 0.99940 | - |
| mxe4m3_dot | dequant_dot | M1_N4096_K4096 | True | 0.9999984 | 2.02e-03 | 0.763 | 0.99940 | - |
| mxe4m3_dot | scaled_dot | M16_N4096_K4096 | True | 0.9999988 | 2.03e-03 | 0.842 | 0.99904 | - |
| mxe4m3_dot | dequant_dot | M16_N4096_K4096 | True | 0.9999988 | 2.03e-03 | 0.842 | 0.99904 | - |
| mxe4m3_dot | scaled_dot | M64_N4096_K4096 | True | 0.9999987 | 1.59e-03 | 0.847 | 0.99920 | - |
| mxe4m3_dot | dequant_dot | M64_N4096_K4096 | True | 0.9999987 | 1.59e-03 | 0.847 | 0.99920 | - |
| mxe4m3_dot | scaled_dot | M512_N4096_K4096 | False | 0.9999955 | 1.66e-03 | 5.658 | 0.99916 | - |
| mxe4m3_dot | dequant_dot | M512_N4096_K4096 | False | 0.9999955 | 1.66e-03 | 5.658 | 0.99916 | - |
| mxe4m3_dot | scaled_dot | M333_N1000_K2048 | True | 0.9999986 | 2.01e-03 | 0.905 | 0.99925 | - |
| mxe4m3_dot | dequant_dot | M333_N1000_K2048 | True | 0.9999986 | 2.01e-03 | 0.905 | 0.99925 | - |
| mxe5m2_dot | scaled_dot | M1_N4096_K4096 | True | 0.9999987 | 1.72e-03 | 0.768 | 0.99755 | - |
| mxe5m2_dot | dequant_dot | M1_N4096_K4096 | True | 0.9999987 | 1.72e-03 | 0.768 | 0.99755 | - |
| mxe5m2_dot | scaled_dot | M16_N4096_K4096 | True | 0.9999989 | 1.73e-03 | 0.832 | 0.99696 | - |
| mxe5m2_dot | dequant_dot | M16_N4096_K4096 | True | 0.9999989 | 1.73e-03 | 0.832 | 0.99696 | - |
| mxe5m2_dot | scaled_dot | M64_N4096_K4096 | True | 0.9999985 | 2.80e-03 | 0.861 | 0.99724 | - |
| mxe5m2_dot | dequant_dot | M64_N4096_K4096 | True | 0.9999985 | 2.80e-03 | 0.861 | 0.99724 | - |
| mxe5m2_dot | scaled_dot | M512_N4096_K4096 | False | 0.9999954 | 1.66e-03 | 5.623 | 0.99706 | - |
| mxe5m2_dot | dequant_dot | M512_N4096_K4096 | False | 0.9999954 | 1.66e-03 | 5.623 | 0.99706 | - |
| mxe5m2_dot | scaled_dot | M333_N1000_K2048 | True | 0.9999986 | 1.90e-03 | 0.927 | 0.99702 | - |
| mxe5m2_dot | dequant_dot | M333_N1000_K2048 | True | 0.9999986 | 1.90e-03 | 0.926 | 0.99702 | - |
| mxe2m1_dot | scaled_dot | M1_N4096_K4096 | True | 0.9999990 | 1.40e-03 | 0.720 | 0.98802 | - |
| mxe2m1_dot | dequant_dot | M1_N4096_K4096 | True | 0.9999990 | 1.40e-03 | 0.720 | 0.98802 | - |
| mxe2m1_dot | scaled_dot | M16_N4096_K4096 | True | 0.9999987 | 1.54e-03 | 0.820 | 0.98462 | - |
| mxe2m1_dot | dequant_dot | M16_N4096_K4096 | True | 0.9999987 | 1.54e-03 | 0.820 | 0.98462 | - |
| mxe2m1_dot | scaled_dot | M64_N4096_K4096 | False | 0.9999981 | 1.60e-03 | 1.703 | 0.98833 | - |
| mxe2m1_dot | dequant_dot | M64_N4096_K4096 | True | 0.9999986 | 1.60e-03 | 0.837 | 0.98833 | - |
| mxe2m1_dot | scaled_dot | M512_N4096_K4096 | False | 0.9999957 | 2.07e-03 | 4.545 | 0.98671 | - |
| mxe2m1_dot | dequant_dot | M512_N4096_K4096 | False | 0.9999957 | 2.07e-03 | 4.545 | 0.98671 | - |
| mxe2m1_dot | scaled_dot | M333_N1000_K2048 | True | 0.9999987 | 1.28e-03 | 0.922 | 0.98759 | - |
| mxe2m1_dot | dequant_dot | M333_N1000_K2048 | True | 0.9999987 | 1.28e-03 | 0.922 | 0.98759 | - |
| rmsnorm_mxe4m3_dot | scaled_dot | M1_N4096_K4096 | True | 0.9999989 | 1.30e-03 | - | - | 1.0000 / 1.0000 |
| rmsnorm_mxe4m3_dot | scaled_dot | M16_N4096_K4096 | True | 0.9999988 | 7.08e-04 | - | - | 1.0000 / 1.0000 |
| rmsnorm_mxe4m3_dot | scaled_dot | M64_N4096_K4096 | True | 0.9999986 | 1.32e-03 | - | - | 1.0000 / 1.0000 |
| rmsnorm_mxe4m3_dot | scaled_dot | M512_N4096_K4096 | True | 0.9999952 | 1.78e-03 | - | - | 1.0000 / 1.0000 |
| rmsnorm_mxe4m3_dot | scaled_dot | M333_N1000_K2048 | True | 0.9999986 | 2.69e-03 | - | - | 1.0000 / 1.0000 |
| gqa | einsum | B4_Sq1_Skv1024_Hq32_Hkv8_D128 | True | 0.9999972 | 3.00e-03 | - | - | - |
| gqa | sdpa_xla | B4_Sq1_Skv1024_Hq32_Hkv8_D128 | True | 0.9999972 | 3.00e-03 | - | - | - |
| gqa | sdpa_cudnn | B4_Sq1_Skv1024_Hq32_Hkv8_D128 | True | 0.9999976 | 2.59e-03 | - | - | - |
| gqa | einsum | B1_Sq512_Skv512_Hq32_Hkv8_D128 | True | 0.9999975 | 3.24e-03 | - | - | - |
| gqa | sdpa_xla | B1_Sq512_Skv512_Hq32_Hkv8_D128 | True | 0.9999975 | 3.24e-03 | - | - | - |
| gqa | sdpa_cudnn | B1_Sq512_Skv512_Hq32_Hkv8_D128 | True | 0.9999981 | 2.35e-03 | - | - | - |
| gqa | einsum | B1_Sq333_Skv333_Hq32_Hkv8_D128 | True | 0.9999975 | 3.96e-03 | - | - | - |
| gqa | sdpa_xla | B1_Sq333_Skv333_Hq32_Hkv8_D128 | True | 0.9999975 | 3.96e-03 | - | - | - |
| gqa | sdpa_cudnn | B1_Sq333_Skv333_Hq32_Hkv8_D128 | True | 0.9999981 | 2.57e-03 | - | - | - |

pass=41 fail=8 unsupported=0
