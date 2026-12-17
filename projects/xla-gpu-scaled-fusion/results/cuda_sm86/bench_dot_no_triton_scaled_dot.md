Command: `python scripts/bench_shapes.py --suite dot_no_triton_scaled_dot --out results/cuda_sm86/bench_dot_no_triton_scaled_dot.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 3090', 'jax': '0.12.1', 'python': '3.12.13', 'compute_capability': '8.6', 'jaxlib': '0.12.1'}

GPU time per call = sum of kernel durations, median [p10, p90] over calls (us). Inputs rotate through copies totalling >= 512 MiB so weights are not L2-resident.

| mode | shape | kernels | GPU us | wall us | GB/s (min bytes) | TFLOP/s | GPU state |
|---|---|---|---|---|---|---|---|
| mxfp8.no_triton_scaled_dot | M1_N4096_K4096 | 3 | 105.4 [105.0, 105.7] | 114.2 [111.1, 115.4] | 164 | 0.3 | idle |
| mxfp8.no_triton_scaled_dot | M2_N4096_K4096 | 4 | 106.1 [105.9, 106.5] | 129.7 [113.8, 166.6] | 163 | 0.6 | idle |
| mxfp8.no_triton_scaled_dot | M4_N4096_K4096 | 4 | 106.6 [106.1, 107.2] | 117.2 [114.2, 122.8] | 163 | 1.3 | idle |
| mxfp8.no_triton_scaled_dot | M8_N4096_K4096 | 4 | 107.1 [106.8, 107.4] | 116.1 [115.7, 120.8] | 162 | 2.5 | idle |
| mxfp8.no_triton_scaled_dot | M16_N4096_K4096 | 4 | 108.4 [108.2, 108.9] | 116.5 [115.9, 135.3] | 161 | 5.0 | idle |
| mxfp8.no_triton_scaled_dot | M32_N4096_K4096 | 4 | 111.0 [110.5, 111.4] | 118.2 [117.9, 123.3] | 159 | 9.7 | idle |
| mxfp8.no_triton_scaled_dot | M64_N4096_K4096 | 4 | 115.4 [114.8, 116.1] | 140.2 [122.7, 161.5] | 157 | 18.6 | idle |
| mxfp8.no_triton_scaled_dot | M512_N4096_K4096 | 3 | 342.6 [341.6, 343.5] | 374.5 [351.7, 377.8] | 69 | 50.1 | idle |
| mxfp8.no_triton_scaled_dot | M1024_N4096_K4096 | 3 | 595.7 [595.4, 596.2] | 633.5 [613.4, 642.2] | 50 | 57.7 | idle |
| mxfp8.no_triton_scaled_dot | M2048_N4096_K4096 | 3 | 1084.0 [1083.3, 1109.5] | 1169.7 [1136.1, 1173.0] | 39 | 63.4 | idle |
| mxfp8.no_triton_scaled_dot | M4096_N4096_K4096 | 3 | 2191.9 [2173.7, 2194.3] | 2119.3 [2111.8, 2119.9] | 31 | 62.7 | idle |
| mxfp4.no_triton_scaled_dot | M1_N4096_K4096 | 3 | 99.9 [99.6, 100.3] | 107.0 [103.6, 117.6] | 89 | 0.3 | idle |
| mxfp4.no_triton_scaled_dot | M2_N4096_K4096 | 4 | 101.7 [101.3, 102.0] | 109.1 [107.2, 109.3] | 88 | 0.7 | idle |
| mxfp4.no_triton_scaled_dot | M4_N4096_K4096 | 4 | 101.8 [101.5, 102.1] | 107.7 [106.6, 109.9] | 88 | 1.3 | idle |
| mxfp4.no_triton_scaled_dot | M8_N4096_K4096 | 4 | 102.4 [102.1, 102.8] | 106.7 [106.3, 113.4] | 88 | 2.6 | idle |
| mxfp4.no_triton_scaled_dot | M16_N4096_K4096 | 4 | 103.5 [103.1, 104.2] | 111.4 [109.5, 111.6] | 88 | 5.2 | idle |
| mxfp4.no_triton_scaled_dot | M32_N4096_K4096 | 4 | 104.8 [104.5, 105.4] | 110.1 [109.9, 115.0] | 88 | 10.2 | idle |
| mxfp4.no_triton_scaled_dot | M64_N4096_K4096 | 4 | 112.1 [111.1, 112.9] | 120.7 [117.5, 121.6] | 85 | 19.2 | idle |
| mxfp4.no_triton_scaled_dot | M512_N4096_K4096 | 3 | 333.8 [332.8, 334.8] | 361.0 [342.2, 362.9] | 43 | 51.5 | idle |
| mxfp4.no_triton_scaled_dot | M1024_N4096_K4096 | 3 | 620.7 [588.0, 621.5] | 612.5 [592.1, 625.5] | 31 | 55.4 | idle |
| mxfp4.no_triton_scaled_dot | M2048_N4096_K4096 | 3 | 1073.6 [1073.1, 1074.4] | 1145.5 [1117.1, 1146.5] | 28 | 64.0 | idle |
| mxfp4.no_triton_scaled_dot | M4096_N4096_K4096 | 3 | 2139.6 [2138.8, 2149.0] | 2046.6 [2044.5, 2049.1] | 24 | 64.2 | idle |
