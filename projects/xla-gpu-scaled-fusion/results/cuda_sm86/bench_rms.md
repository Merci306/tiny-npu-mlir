Command: `python scripts/bench_shapes.py --suite rms --out results/cuda_sm86/bench_rms.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 3090', 'jax': '0.12.1', 'python': '3.12.13', 'compute_capability': '8.6', 'jaxlib': '0.12.1'}

GPU time per call = sum of kernel durations, median [p10, p90] over calls (us). Inputs rotate through copies totalling >= 512 MiB so weights are not L2-resident.

| mode | shape | kernels | GPU us | wall us | GB/s (min bytes) | TFLOP/s | GPU state |
|---|---|---|---|---|---|---|---|
| rms_mxfp8.xla_scaled_dot | M1_N4096_K4096 | 5 | 106.8 [106.4, 107.4] | 149.9 [112.6, 153.9] | 162 | 0.3 | idle |
| rms_mxfp8.xla_scaled_dot | M2_N4096_K4096 | 6 | 108.1 [107.8, 108.5] | 114.7 [113.6, 115.1] | 160 | 0.6 | idle |
| rms_mxfp8.xla_scaled_dot | M4_N4096_K4096 | 6 | 108.3 [108.0, 109.0] | 113.6 [112.9, 143.2] | 160 | 1.2 | idle |
| rms_mxfp8.xla_scaled_dot | M8_N4096_K4096 | 6 | 109.2 [108.9, 109.8] | 116.2 [114.4, 123.1] | 160 | 2.5 | idle |
| rms_mxfp8.xla_scaled_dot | M16_N4096_K4096 | 6 | 110.9 [110.6, 111.1] | 115.0 [114.9, 115.4] | 158 | 4.8 | idle |
| rms_mxfp8.xla_scaled_dot | M32_N4096_K4096 | 7 | 114.4 [114.1, 114.7] | 120.5 [118.9, 121.2] | 156 | 9.4 | idle |
| rms_mxfp8.xla_scaled_dot | M64_N4096_K4096 | 7 | 122.3 [121.8, 123.0] | 129.2 [127.6, 129.6] | 150 | 17.6 | idle |
| rms_mxfp8.xla_scaled_dot | M512_N4096_K4096 | 6 | 381.4 [380.3, 382.7] | 405.0 [386.6, 408.4] | 67 | 45.0 | idle |
| rms_mxfp8.xla_scaled_dot | M1024_N4096_K4096 | 6 | 659.9 [658.2, 661.5] | 678.4 [670.7, 699.9] | 52 | 52.1 | idle |
| rms_mxfp8.xla_scaled_dot | M2048_N4096_K4096 | 6 | 1266.3 [1264.5, 1267.4] | 1238.7 [1236.3, 1242.5] | 40 | 54.3 | idle |
| rms_mxfp8.xla_scaled_dot | M4096_N4096_K4096 | 6 | 2437.3 [2436.2, 2453.1] | 2352.0 [2349.6, 2352.8] | 35 | 56.4 | idle |
| rms_mxfp8.cublas_unfused | M1_N4096_K4096 | 5 | 114.2 [113.5, 115.1] | 121.1 [120.0, 124.9] | 152 | 0.3 | idle |
| rms_mxfp8.cublas_unfused | M2_N4096_K4096 | 5 | 112.2 [111.9, 112.8] | 119.3 [119.0, 123.1] | 155 | 0.6 | idle |
| rms_mxfp8.cublas_unfused | M4_N4096_K4096 | 5 | 112.4 [111.7, 112.8] | 119.5 [118.8, 137.6] | 155 | 1.2 | idle |
| rms_mxfp8.cublas_unfused | M8_N4096_K4096 | 5 | 112.9 [112.3, 113.3] | 123.2 [118.5, 146.5] | 154 | 2.4 | idle |
| rms_mxfp8.cublas_unfused | M16_N4096_K4096 | 5 | 113.8 [113.3, 114.2] | 118.8 [118.7, 119.1] | 154 | 4.7 | idle |
| rms_mxfp8.cublas_unfused | M32_N4096_K4096 | 6 | 116.0 [115.5, 116.6] | 127.3 [122.4, 129.9] | 154 | 9.3 | idle |
| rms_mxfp8.cublas_unfused | M64_N4096_K4096 | 6 | 122.8 [122.0, 123.2] | 133.9 [129.6, 137.3] | 150 | 17.5 | idle |
| rms_mxfp8.cublas_unfused | M512_N4096_K4096 | 6 | 381.3 [380.6, 382.2] | 414.6 [391.6, 417.3] | 67 | 45.1 | idle |
| rms_mxfp8.cublas_unfused | M1024_N4096_K4096 | 6 | 779.7 [777.3, 782.8] | 788.9 [724.6, 791.3] | 44 | 44.1 | idle |
| rms_mxfp8.cublas_unfused | M2048_N4096_K4096 | 6 | 1277.0 [1265.8, 1278.7] | 1253.6 [1246.6, 1271.6] | 40 | 53.8 | idle |
| rms_mxfp8.cublas_unfused | M4096_N4096_K4096 | 6 | 2440.7 [2438.5, 2441.6] | 2376.8 [2361.6, 2377.6] | 35 | 56.3 | idle |
| rms_bf16.xla | M1_N4096_K4096 | 4 | 106.6 [106.2, 106.9] | 120.6 [112.6, 130.0] | 162 | 0.3 | idle |
| rms_bf16.xla | M2_N4096_K4096 | 4 | 107.0 [106.7, 107.4] | 116.9 [113.8, 118.3] | 162 | 0.6 | idle |
| rms_bf16.xla | M4_N4096_K4096 | 4 | 107.1 [106.6, 107.6] | 115.1 [113.1, 118.0] | 162 | 1.3 | idle |
| rms_bf16.xla | M8_N4096_K4096 | 4 | 107.7 [107.3, 108.5] | 115.5 [114.1, 139.9] | 162 | 2.5 | idle |
| rms_bf16.xla | M16_N4096_K4096 | 4 | 108.6 [108.2, 109.3] | 116.1 [115.8, 129.5] | 162 | 4.9 | idle |
| rms_bf16.xla | M32_N4096_K4096 | 4 | 111.5 [110.9, 111.9] | 121.6 [119.3, 121.9] | 160 | 9.6 | idle |
| rms_bf16.xla | M64_N4096_K4096 | 4 | 116.6 [116.0, 117.1] | 127.0 [123.9, 127.6] | 157 | 18.4 | idle |
| rms_bf16.xla | M512_N4096_K4096 | 3 | 343.6 [342.6, 344.9] | 379.4 [353.5, 379.7] | 75 | 50.0 | idle |
| rms_bf16.xla | M1024_N4096_K4096 | 3 | 594.3 [593.7, 595.4] | 642.7 [622.2, 653.0] | 57 | 57.8 | idle |
| rms_bf16.xla | M2048_N4096_K4096 | 3 | 1126.2 [1117.2, 1127.9] | 1127.1 [1119.9, 1132.7] | 45 | 61.0 | idle |
| rms_bf16.xla | M4096_N4096_K4096 | 3 | 2173.3 [2170.8, 2174.8] | 2134.7 [2132.3, 2137.9] | 39 | 63.2 | idle |
