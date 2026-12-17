Command: `python scripts/bench_shapes.py --suite dot_e5m2 --out results/cuda_sm120/bench_dot_e5m2.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 5090', 'jax': '0.12.1', 'python': '3.13.13', 'compute_capability': '12.0', 'jaxlib': '0.12.1'}

GPU time per call = sum of kernel durations, median [p10, p90] over calls (us). Inputs rotate through copies totalling >= 512 MiB so weights are not L2-resident.

| mode | shape | kernels | GPU us | wall us | GB/s (min bytes) | TFLOP/s | GPU state |
|---|---|---|---|---|---|---|---|
| mxfp8e5m2.xla_scaled_dot | M1_N4096_K4096 | 1 | 19.2 [18.8, 19.6] | 23.3 [23.1, 23.3] | 902 | 1.7 | idle |
| mxfp8e5m2.xla_scaled_dot | M2_N4096_K4096 | 1 | 22.8 [22.5, 23.1] | 27.0 [26.4, 27.2] | 759 | 2.9 | idle |
| mxfp8e5m2.xla_scaled_dot | M4_N4096_K4096 | 1 | 19.4 [19.0, 19.9] | 39.8 [23.2, 41.7] | 894 | 6.9 | idle |
| mxfp8e5m2.xla_scaled_dot | M8_N4096_K4096 | 1 | 19.3 [18.9, 19.6] | 23.3 [23.2, 42.4] | 902 | 13.9 | idle |
| mxfp8e5m2.xla_scaled_dot | M16_N4096_K4096 | 1 | 19.3 [18.8, 19.6] | 23.5 [23.4, 24.6] | 908 | 27.9 | idle |
| mxfp8e5m2.xla_scaled_dot | M32_N4096_K4096 | 1 | 20.4 [19.8, 21.5] | 24.5 [24.2, 24.6] | 870 | 52.8 | idle |
| mxfp8e5m2.xla_scaled_dot | M64_N4096_K4096 | 1 | 25.5 [25.1, 26.1] | 29.7 [29.6, 29.7] | 709 | 84.1 | idle |
| mxfp8e5m2.xla_scaled_dot | M512_N4096_K4096 | 1 | 66.0 [64.4, 67.5] | 70.4 [70.1, 70.5] | 359 | 260.4 | idle |
| mxfp8e5m2.xla_scaled_dot | M1024_N4096_K4096 | 1 | 124.9 [121.6, 129.2] | 130.2 [127.0, 130.8] | 240 | 275.1 | idle |
| mxfp8e5m2.xla_scaled_dot | M2048_N4096_K4096 | 1 | 222.4 [220.7, 225.6] | 228.2 [224.8, 231.8] | 192 | 309.1 | idle |
| mxfp8e5m2.xla_scaled_dot | M4096_N4096_K4096 | 1 | 386.8 [384.3, 392.0] | 393.5 [392.5, 397.5] | 176 | 355.3 | idle |
| mxfp8e5m2.xla_dequant_dot | M1_N4096_K4096 | 3 | 25.2 [25.0, 25.5] | 32.6 [29.6, 32.8] | 687 | 1.3 | idle |
| mxfp8e5m2.xla_dequant_dot | M2_N4096_K4096 | 4 | 24.8 [24.5, 25.2] | 34.2 [31.2, 34.5] | 699 | 2.7 | idle |
| mxfp8e5m2.xla_dequant_dot | M4_N4096_K4096 | 4 | 25.0 [24.7, 25.4] | 31.6 [30.2, 34.5] | 695 | 5.4 | idle |
| mxfp8e5m2.xla_dequant_dot | M8_N4096_K4096 | 4 | 26.6 [26.3, 27.0] | 34.0 [32.0, 34.3] | 654 | 10.1 | idle |
| mxfp8e5m2.xla_dequant_dot | M16_N4096_K4096 | 4 | 26.4 [26.3, 26.7] | 35.8 [32.9, 36.9] | 662 | 20.3 | idle |
| mxfp8e5m2.xla_dequant_dot | M32_N4096_K4096 | 4 | 30.5 [29.8, 30.9] | 39.4 [38.7, 39.6] | 580 | 35.2 | idle |
| mxfp8e5m2.xla_dequant_dot | M64_N4096_K4096 | 4 | 39.6 [39.0, 40.3] | 46.7 [42.6, 48.0] | 457 | 54.2 | idle |
| mxfp8e5m2.xla_dequant_dot | M512_N4096_K4096 | 3 | 129.2 [127.1, 134.6] | 135.8 [133.0, 137.4] | 183 | 133.0 | idle |
| mxfp8e5m2.xla_dequant_dot | M1024_N4096_K4096 | 3 | 218.6 [217.3, 221.8] | 223.6 [223.4, 225.5] | 137 | 157.2 | idle |
| mxfp8e5m2.xla_dequant_dot | M2048_N4096_K4096 | 3 | 382.2 [380.9, 386.9] | 387.6 [384.4, 388.0] | 112 | 179.8 | idle |
| mxfp8e5m2.xla_dequant_dot | M4096_N4096_K4096 | 3 | 710.6 [707.4, 714.5] | 720.5 [718.1, 723.1] | 96 | 193.4 | idle |
| mxfp8e5m2.cublas_unfused | M1_N4096_K4096 | 4 | 29.7 [29.4, 29.9] | 36.6 [36.4, 36.7] | 582 | 1.1 | idle |
| mxfp8e5m2.cublas_unfused | M2_N4096_K4096 | 4 | 30.7 [30.4, 31.2] | 39.4 [39.2, 42.3] | 565 | 2.2 | idle |
| mxfp8e5m2.cublas_unfused | M4_N4096_K4096 | 4 | 30.5 [30.3, 31.0] | 39.4 [39.0, 39.9] | 569 | 4.4 | idle |
| mxfp8e5m2.cublas_unfused | M8_N4096_K4096 | 4 | 30.6 [30.4, 31.0] | 39.9 [37.2, 44.8] | 569 | 8.8 | idle |
| mxfp8e5m2.cublas_unfused | M16_N4096_K4096 | 4 | 31.9 [31.6, 32.1] | 41.1 [39.0, 42.9] | 548 | 16.8 | idle |
| mxfp8e5m2.cublas_unfused | M32_N4096_K4096 | 4 | 35.2 [34.6, 35.7] | 43.4 [41.2, 43.8] | 503 | 30.5 | idle |
| mxfp8e5m2.cublas_unfused | M64_N4096_K4096 | 4 | 35.2 [34.7, 35.7] | 42.7 [42.1, 42.8] | 513 | 60.9 | idle |
| mxfp8e5m2.cublas_unfused | M512_N4096_K4096 | 3 | 130.0 [127.5, 131.5] | 134.9 [133.0, 136.2] | 182 | 132.2 | idle |
| mxfp8e5m2.cublas_unfused | M1024_N4096_K4096 | 3 | 240.0 [238.0, 243.3] | 249.3 [247.1, 249.9] | 125 | 143.2 | idle |
| mxfp8e5m2.cublas_unfused | M2048_N4096_K4096 | 3 | 452.3 [450.1, 461.8] | 463.0 [460.3, 464.3] | 94 | 151.9 | idle |
| mxfp8e5m2.cublas_unfused | M4096_N4096_K4096 | 3 | 797.7 [793.8, 804.5] | 808.8 [772.6, 809.6] | 85 | 172.3 | idle |
