Command: `python scripts/bench_shapes.py --suite dot_e5m2 --out results/cuda_sm86/bench_dot_e5m2.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 3090', 'jax': '0.12.1', 'python': '3.12.13', 'compute_capability': '8.6', 'jaxlib': '0.12.1'}

GPU time per call = sum of kernel durations, median [p10, p90] over calls (us). Inputs rotate through copies totalling >= 512 MiB so weights are not L2-resident.

| mode | shape | kernels | GPU us | wall us | GB/s (min bytes) | TFLOP/s | GPU state |
|---|---|---|---|---|---|---|---|
| mxfp8e5m2.xla_scaled_dot | M1_N4096_K4096 | 1 | 103.5 [103.2, 103.7] | 109.1 [108.3, 111.8] | 167 | 0.3 | idle |
| mxfp8e5m2.xla_scaled_dot | M2_N4096_K4096 | 1 | 103.4 [103.1, 103.9] | 109.9 [108.1, 119.5] | 168 | 0.6 | idle |
| mxfp8e5m2.xla_scaled_dot | M4_N4096_K4096 | 1 | 103.3 [103.0, 103.7] | 110.7 [108.5, 111.6] | 168 | 1.3 | idle |
| mxfp8e5m2.xla_scaled_dot | M8_N4096_K4096 | 1 | 103.5 [103.2, 103.7] | 112.2 [110.5, 112.6] | 168 | 2.6 | idle |
| mxfp8e5m2.xla_scaled_dot | M16_N4096_K4096 | 1 | 103.7 [103.5, 104.0] | 109.0 [108.5, 117.4] | 169 | 5.2 | idle |
| mxfp8e5m2.xla_scaled_dot | M32_N4096_K4096 | 1 | 104.5 [104.2, 105.2] | 110.6 [109.0, 129.0] | 169 | 10.3 | idle |
| mxfp8e5m2.xla_scaled_dot | M64_N4096_K4096 | 1 | 107.4 [107.0, 107.9] | 112.7 [112.1, 116.8] | 169 | 20.0 | idle |
| mxfp8e5m2.xla_scaled_dot | M512_N4096_K4096 | 3 | 350.9 [350.5, 351.8] | 379.0 [357.6, 387.9] | 67 | 49.0 | idle |
| mxfp8e5m2.xla_scaled_dot | M1024_N4096_K4096 | 1 | 649.6 [648.2, 650.9] | 658.5 [655.8, 662.6] | 46 | 52.9 | idle |
| mxfp8e5m2.xla_scaled_dot | M2048_N4096_K4096 | 3 | 1136.6 [1136.2, 1137.3] | 1140.9 [1113.4, 1142.2] | 38 | 60.5 | idle |
| mxfp8e5m2.xla_scaled_dot | M4096_N4096_K4096 | 3 | 2187.6 [2186.6, 2191.7] | 2090.7 [2089.5, 2091.0] | 31 | 62.8 | idle |
| mxfp8e5m2.xla_dequant_dot | M1_N4096_K4096 | 3 | 106.9 [106.4, 107.5] | 115.7 [111.1, 138.1] | 162 | 0.3 | idle |
| mxfp8e5m2.xla_dequant_dot | M2_N4096_K4096 | 4 | 108.0 [107.6, 108.4] | 113.5 [113.2, 119.3] | 160 | 0.6 | idle |
| mxfp8e5m2.xla_dequant_dot | M4_N4096_K4096 | 4 | 108.6 [108.1, 109.2] | 117.4 [115.1, 122.3] | 160 | 1.2 | idle |
| mxfp8e5m2.xla_dequant_dot | M8_N4096_K4096 | 4 | 108.6 [108.2, 109.0] | 119.4 [113.6, 146.8] | 160 | 2.5 | idle |
| mxfp8e5m2.xla_dequant_dot | M16_N4096_K4096 | 4 | 109.6 [109.2, 110.1] | 118.8 [115.5, 144.4] | 160 | 4.9 | idle |
| mxfp8e5m2.xla_dequant_dot | M32_N4096_K4096 | 4 | 112.7 [112.3, 113.2] | 118.9 [118.3, 125.6] | 157 | 9.5 | idle |
| mxfp8e5m2.xla_dequant_dot | M64_N4096_K4096 | 4 | 117.0 [116.4, 117.8] | 126.1 [123.1, 127.2] | 155 | 18.4 | idle |
| mxfp8e5m2.xla_dequant_dot | M512_N4096_K4096 | 3 | 343.8 [342.8, 344.7] | 377.7 [353.7, 379.7] | 69 | 50.0 | idle |
| mxfp8e5m2.xla_dequant_dot | M1024_N4096_K4096 | 3 | 595.3 [594.5, 595.8] | 632.2 [603.1, 640.1] | 50 | 57.7 | idle |
| mxfp8e5m2.xla_dequant_dot | M2048_N4096_K4096 | 3 | 1080.9 [1071.5, 1200.0] | 1159.5 [1123.1, 1160.7] | 40 | 63.6 | idle |
| mxfp8e5m2.xla_dequant_dot | M4096_N4096_K4096 | 3 | 2175.2 [2093.3, 2230.3] | 2127.1 [2123.1, 2144.8] | 31 | 63.2 | idle |
| mxfp8e5m2.cublas_unfused | M1_N4096_K4096 | 4 | 110.9 [110.4, 111.3] | 118.9 [117.4, 122.0] | 156 | 0.3 | idle |
| mxfp8e5m2.cublas_unfused | M2_N4096_K4096 | 3 | 112.3 [111.6, 112.8] | 128.0 [120.6, 145.9] | 154 | 0.6 | idle |
| mxfp8e5m2.cublas_unfused | M4_N4096_K4096 | 3 | 112.3 [111.4, 112.9] | 119.3 [119.2, 119.5] | 155 | 1.2 | idle |
| mxfp8e5m2.cublas_unfused | M8_N4096_K4096 | 3 | 112.1 [111.6, 112.7] | 118.2 [117.6, 164.3] | 155 | 2.4 | idle |
| mxfp8e5m2.cublas_unfused | M16_N4096_K4096 | 3 | 112.3 [111.7, 113.2] | 120.6 [117.5, 120.8] | 156 | 4.8 | idle |
| mxfp8e5m2.cublas_unfused | M32_N4096_K4096 | 3 | 112.4 [112.0, 113.1] | 117.3 [116.9, 123.8] | 157 | 9.6 | idle |
| mxfp8e5m2.cublas_unfused | M64_N4096_K4096 | 3 | 118.2 [117.4, 118.6] | 133.7 [124.3, 145.1] | 153 | 18.2 | idle |
| mxfp8e5m2.cublas_unfused | M512_N4096_K4096 | 3 | 343.6 [342.6, 344.8] | 369.5 [352.5, 373.0] | 69 | 50.0 | idle |
| mxfp8e5m2.cublas_unfused | M1024_N4096_K4096 | 3 | 716.5 [716.0, 716.8] | 673.5 [663.9, 723.7] | 42 | 48.0 | idle |
| mxfp8e5m2.cublas_unfused | M2048_N4096_K4096 | 3 | 1132.2 [1131.5, 1152.4] | 1107.3 [1103.8, 1108.7] | 38 | 60.7 | idle |
| mxfp8e5m2.cublas_unfused | M4096_N4096_K4096 | 3 | 2159.3 [2155.7, 2176.2] | 2096.2 [2073.8, 2099.9] | 32 | 63.6 | idle |
