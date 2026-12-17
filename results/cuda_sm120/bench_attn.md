Command: `python scripts/bench_shapes.py --suite attn --out results/cuda_sm120/bench_attn.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 5090', 'jax': '0.12.1', 'python': '3.13.13', 'compute_capability': '12.0', 'jaxlib': '0.12.1'}

GPU time per call = sum of kernel durations, median [p10, p90] over calls (us). Inputs rotate through copies totalling >= 512 MiB so weights are not L2-resident.

| mode | shape | kernels | GPU us | wall us | GB/s (min bytes) | TFLOP/s | GPU state |
|---|---|---|---|---|---|---|---|
| gqa.xla_einsum | B1_Sq1_Skv4096_Hq32_Hkv8_D128 | 8 | 20.1 [19.8, 20.4] | 49.3 [31.1, 65.1] | 835 | 3.3 | idle |
| gqa.xla_einsum | B8_Sq1_Skv4096_Hq32_Hkv8_D128 | 8 | 124.7 [123.5, 125.9] | 131.7 [128.8, 134.9] | 1078 | 4.3 | idle |
| gqa.xla_einsum | B32_Sq1_Skv4096_Hq32_Hkv8_D128 | 5 | 345.8 [345.2, 346.7] | 358.8 [353.6, 359.4] | 1554 | 6.2 | idle |
| gqa.xla_einsum | B64_Sq1_Skv4096_Hq32_Hkv8_D128 | 5 | 692.2 [691.5, 693.6] | 704.7 [702.0, 705.4] | 1553 | 6.2 | idle |
| gqa.xla_einsum | B1_Sq512_Skv512_Hq32_Hkv8_D128 | 7 | 71.9 [70.0, 73.7] | 71.4 [71.1, 71.5] | 146 | 29.9 | idle |
| gqa.xla_einsum | B1_Sq1024_Skv1024_Hq32_Hkv8_D128 | 7 | 384.5 [380.6, 389.2] | 389.0 [384.8, 390.6] | 55 | 22.3 | idle |
| gqa.xla_einsum | B1_Sq2048_Skv2048_Hq32_Hkv8_D128 | 7 | 1693.7 [1686.6, 1700.8] | 1701.0 [1696.8, 1703.3] | 25 | 20.3 | idle |
| gqa.xla_einsum | B1_Sq4096_Skv4096_Hq32_Hkv8_D128 | 7 | 6742.4 [6733.7, 6747.9] | 6744.1 [6743.0, 6745.3] | 12 | 20.4 | idle |
| gqa.cublas_einsum | B1_Sq1_Skv4096_Hq32_Hkv8_D128 | 7 | 45.4 [44.8, 46.3] | 53.8 [49.4, 54.1] | 370 | 1.5 | idle |
| gqa.cublas_einsum | B8_Sq1_Skv4096_Hq32_Hkv8_D128 | 8 | 183.7 [182.0, 185.5] | 190.5 [187.4, 191.0] | 731 | 2.9 | idle |
| gqa.cublas_einsum | B32_Sq1_Skv4096_Hq32_Hkv8_D128 | 8 | 1016.8 [1014.4, 1020.4] | 1028.9 [1026.1, 1029.4] | 529 | 2.1 | idle |
| gqa.cublas_einsum | B64_Sq1_Skv4096_Hq32_Hkv8_D128 | 8 | 2117.6 [2111.1, 2126.0] | 2132.3 [2124.9, 2133.2] | 508 | 2.0 | idle |
| gqa.cublas_einsum | B1_Sq512_Skv512_Hq32_Hkv8_D128 | 7 | 71.3 [69.8, 72.3] | 75.2 [74.4, 77.8] | 147 | 30.1 | idle |
| gqa.cublas_einsum | B1_Sq1024_Skv1024_Hq32_Hkv8_D128 | 7 | 393.3 [390.4, 396.4] | 405.7 [398.6, 406.9] | 53 | 21.8 | idle |
| gqa.cublas_einsum | B1_Sq2048_Skv2048_Hq32_Hkv8_D128 | 7 | 1796.7 [1786.0, 1800.1] | 1773.8 [1760.4, 1807.5] | 23 | 19.1 | idle |
| gqa.cublas_einsum | B1_Sq4096_Skv4096_Hq32_Hkv8_D128 | 7 | 7160.4 [7151.7, 7189.8] | 7046.8 [7042.2, 7051.9] | 12 | 19.2 | idle |
| gqa.sdpa_xla | B1_Sq1_Skv4096_Hq32_Hkv8_D128 | 5 | 16.0 [15.6, 16.5] | 20.9 [19.2, 21.1] | 1053 | 4.2 | idle |
| gqa.sdpa_xla | B8_Sq1_Skv4096_Hq32_Hkv8_D128 | 6 | 119.8 [118.5, 121.2] | 127.5 [125.7, 129.0] | 1121 | 4.5 | idle |
| gqa.sdpa_xla | B32_Sq1_Skv4096_Hq32_Hkv8_D128 | 3 | 339.4 [338.6, 340.5] | 346.1 [343.3, 347.8] | 1583 | 6.3 | idle |
| gqa.sdpa_xla | B64_Sq1_Skv4096_Hq32_Hkv8_D128 | 3 | 680.0 [678.9, 680.7] | 691.4 [687.4, 693.0] | 1581 | 6.3 | idle |
| gqa.sdpa_xla | B1_Sq512_Skv512_Hq32_Hkv8_D128 | 4 | 53.7 [52.8, 54.5] | 60.3 [57.3, 61.4] | 195 | 40.0 | idle |
| gqa.sdpa_xla | B1_Sq1024_Skv1024_Hq32_Hkv8_D128 | 4 | 264.8 [263.1, 266.9] | 267.7 [267.3, 267.9] | 79 | 32.4 | idle |
| gqa.sdpa_xla | B1_Sq2048_Skv2048_Hq32_Hkv8_D128 | 4 | 1071.4 [1068.2, 1075.5] | 1077.3 [1073.1, 1078.3] | 39 | 32.1 | idle |
| gqa.sdpa_xla | B1_Sq4096_Skv4096_Hq32_Hkv8_D128 | 4 | 4153.7 [4141.0, 4162.4] | 4137.7 [4136.2, 4140.1] | 20 | 33.1 | idle |
| gqa.sdpa_cudnn | B1_Sq1_Skv4096_Hq32_Hkv8_D128 | 2 | 16.6 [16.2, 17.4] | 44.2 [42.0, 47.3] | 1011 | 4.0 | idle |
| gqa.sdpa_cudnn | B8_Sq1_Skv4096_Hq32_Hkv8_D128 | 2 | 84.2 [83.9, 84.5] | 97.7 [97.2, 98.1] | 1596 | 6.4 | idle |
| gqa.sdpa_cudnn | B32_Sq1_Skv4096_Hq32_Hkv8_D128 | 1 | 319.6 [318.8, 320.4] | 327.2 [326.2, 328.4] | 1681 | 6.7 | idle |
| gqa.sdpa_cudnn | B64_Sq1_Skv4096_Hq32_Hkv8_D128 | 1 | 647.3 [645.9, 648.3] | 655.0 [653.8, 655.6] | 1661 | 6.6 | idle |
| gqa.sdpa_cudnn | B1_Sq512_Skv512_Hq32_Hkv8_D128 | 1 | 34.3 [32.4, 34.8] | 46.6 [45.8, 46.8] | 306 | 62.7 | idle |
| gqa.sdpa_cudnn | B1_Sq1024_Skv1024_Hq32_Hkv8_D128 | 1 | 96.1 [95.4, 97.0] | 105.0 [104.6, 105.4] | 218 | 89.4 | idle |
| gqa.sdpa_cudnn | B1_Sq2048_Skv2048_Hq32_Hkv8_D128 | 1 | 264.2 [262.2, 265.7] | 282.4 [280.0, 282.9] | 159 | 130.1 | idle |
| gqa.sdpa_cudnn | B1_Sq4096_Skv4096_Hq32_Hkv8_D128 | 1 | 835.3 [828.7, 844.6] | 853.8 [803.9, 855.2] | 100 | 164.5 | idle |
