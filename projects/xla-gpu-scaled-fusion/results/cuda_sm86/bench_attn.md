Command: `python scripts/bench_shapes.py --suite attn --out results/cuda_sm86/bench_attn.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 3090', 'jax': '0.12.1', 'python': '3.12.13', 'compute_capability': '8.6', 'jaxlib': '0.12.1'}

GPU time per call = sum of kernel durations, median [p10, p90] over calls (us). Inputs rotate through copies totalling >= 512 MiB so weights are not L2-resident.

| mode | shape | kernels | GPU us | wall us | GB/s (min bytes) | TFLOP/s | GPU state |
|---|---|---|---|---|---|---|---|
| gqa.xla_einsum | B1_Sq1_Skv4096_Hq32_Hkv8_D128 | 8 | 35.5 [35.2, 35.8] | 64.7 [55.0, 65.1] | 473 | 1.9 | idle |
| gqa.xla_einsum | B8_Sq1_Skv4096_Hq32_Hkv8_D128 | 5 | 176.4 [176.2, 176.7] | 184.0 [182.7, 184.6] | 762 | 3.0 | idle |
| gqa.xla_einsum | B32_Sq1_Skv4096_Hq32_Hkv8_D128 | 5 | 697.5 [696.9, 698.1] | 709.8 [707.1, 710.7] | 770 | 3.1 | idle |
| gqa.xla_einsum | B64_Sq1_Skv4096_Hq32_Hkv8_D128 | 5 | 1387.2 [1386.4, 1387.8] | 1400.6 [1399.3, 1401.1] | 775 | 3.1 | idle |
| gqa.xla_einsum | B1_Sq512_Skv512_Hq32_Hkv8_D128 | 7 | 247.8 [247.0, 248.7] | 255.7 [253.1, 256.7] | 42 | 8.7 | idle |
| gqa.xla_einsum | B1_Sq1024_Skv1024_Hq32_Hkv8_D128 | 7 | 888.6 [886.3, 889.9] | 917.8 [903.6, 920.7] | 24 | 9.7 | idle |
| gqa.xla_einsum | B1_Sq2048_Skv2048_Hq32_Hkv8_D128 | 7 | 3489.7 [3485.8, 3494.1] | 3507.0 [3502.1, 3524.1] | 12 | 9.8 | idle |
| gqa.xla_einsum | B1_Sq4096_Skv4096_Hq32_Hkv8_D128 | 7 | 14104.8 [14001.9, 14115.3] | 14168.1 [14108.9, 14186.5] | 6 | 9.7 | idle |
| gqa.cublas_einsum | B1_Sq1_Skv4096_Hq32_Hkv8_D128 | 7 | 75.4 [75.0, 75.8] | 87.6 [82.1, 88.1] | 223 | 0.9 | idle |
| gqa.cublas_einsum | B8_Sq1_Skv4096_Hq32_Hkv8_D128 | 8 | 509.9 [509.1, 510.8] | 518.9 [516.9, 519.9] | 263 | 1.1 | idle |
| gqa.cublas_einsum | B32_Sq1_Skv4096_Hq32_Hkv8_D128 | 8 | 1971.8 [1969.6, 1973.0] | 1983.6 [1981.0, 1985.1] | 273 | 1.1 | idle |
| gqa.cublas_einsum | B64_Sq1_Skv4096_Hq32_Hkv8_D128 | 8 | 3889.6 [3886.6, 3891.8] | 3901.4 [3899.0, 3901.4] | 276 | 1.1 | idle |
| gqa.cublas_einsum | B1_Sq512_Skv512_Hq32_Hkv8_D128 | 7 | 260.1 [259.0, 260.8] | 273.7 [267.4, 273.9] | 40 | 8.3 | idle |
| gqa.cublas_einsum | B1_Sq1024_Skv1024_Hq32_Hkv8_D128 | 7 | 915.2 [912.9, 934.1] | 962.1 [936.2, 965.9] | 23 | 9.4 | idle |
| gqa.cublas_einsum | B1_Sq2048_Skv2048_Hq32_Hkv8_D128 | 7 | 3708.8 [3693.9, 3731.1] | 3704.8 [3688.6, 3730.7] | 11 | 9.3 | idle |
| gqa.cublas_einsum | B1_Sq4096_Skv4096_Hq32_Hkv8_D128 | 7 | 14244.6 [14194.5, 14260.3] | 14309.5 [14243.1, 14327.1] | 6 | 9.6 | idle |
| gqa.sdpa_xla | B1_Sq1_Skv4096_Hq32_Hkv8_D128 | 5 | 29.4 [29.2, 29.9] | 74.2 [70.2, 77.9] | 570 | 2.3 | idle |
| gqa.sdpa_xla | B8_Sq1_Skv4096_Hq32_Hkv8_D128 | 3 | 171.0 [170.7, 171.2] | 184.7 [179.1, 184.8] | 786 | 3.1 | idle |
| gqa.sdpa_xla | B32_Sq1_Skv4096_Hq32_Hkv8_D128 | 3 | 661.0 [660.4, 661.6] | 674.5 [672.5, 675.8] | 813 | 3.2 | idle |
| gqa.sdpa_xla | B64_Sq1_Skv4096_Hq32_Hkv8_D128 | 3 | 1312.7 [1311.9, 1313.4] | 1326.9 [1325.5, 1328.3] | 819 | 3.3 | idle |
| gqa.sdpa_xla | B1_Sq512_Skv512_Hq32_Hkv8_D128 | 4 | 178.6 [177.3, 179.4] | 188.9 [185.7, 189.8] | 59 | 12.0 | idle |
| gqa.sdpa_xla | B1_Sq1024_Skv1024_Hq32_Hkv8_D128 | 4 | 616.0 [614.8, 617.8] | 678.8 [636.3, 685.5] | 34 | 13.9 | idle |
| gqa.sdpa_xla | B1_Sq2048_Skv2048_Hq32_Hkv8_D128 | 4 | 2424.0 [2405.5, 2456.3] | 2479.3 [2469.1, 2482.1] | 17 | 14.2 | idle |
| gqa.sdpa_xla | B1_Sq4096_Skv4096_Hq32_Hkv8_D128 | 4 | 8552.1 [8443.4, 8629.6] | 8656.0 [8578.5, 8721.9] | 10 | 16.1 | idle |
| gqa.sdpa_cudnn | B1_Sq1_Skv4096_Hq32_Hkv8_D128 | 2 | 28.5 [28.0, 28.9] | 109.8 [103.4, 114.4] | 589 | 2.4 | idle |
| gqa.sdpa_cudnn | B8_Sq1_Skv4096_Hq32_Hkv8_D128 | 1 | 152.9 [152.5, 153.3] | 163.4 [161.0, 168.5] | 878 | 3.5 | idle |
| gqa.sdpa_cudnn | B32_Sq1_Skv4096_Hq32_Hkv8_D128 | 1 | 612.3 [611.1, 613.5] | 628.3 [625.9, 633.3] | 878 | 3.5 | idle |
| gqa.sdpa_cudnn | B64_Sq1_Skv4096_Hq32_Hkv8_D128 | 1 | 1203.5 [1201.8, 1205.0] | 1221.7 [1218.7, 1225.5] | 893 | 3.6 | idle |
| gqa.sdpa_cudnn | B1_Sq512_Skv512_Hq32_Hkv8_D128 | 1 | 81.5 [81.2, 81.7] | 93.7 [92.8, 99.0] | 129 | 26.4 | idle |
| gqa.sdpa_cudnn | B1_Sq1024_Skv1024_Hq32_Hkv8_D128 | 1 | 223.4 [222.9, 224.1] | 243.3 [240.6, 244.1] | 94 | 38.5 | idle |
| gqa.sdpa_cudnn | B1_Sq2048_Skv2048_Hq32_Hkv8_D128 | 1 | 704.0 [703.5, 704.5] | 693.5 [682.8, 737.4] | 60 | 48.8 | idle |
| gqa.sdpa_cudnn | B1_Sq4096_Skv4096_Hq32_Hkv8_D128 | 1 | 2449.5 [2448.9, 2460.5] | 2340.5 [2334.9, 2341.8] | 34 | 56.1 | idle |
