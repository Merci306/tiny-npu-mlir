Command: `python scripts/bench_shapes.py --suite dot_no_triton_scaled_dot --out results/cuda_sm120/bench_dot_no_triton_scaled_dot.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 5090', 'jax': '0.12.1', 'python': '3.13.13', 'compute_capability': '12.0', 'jaxlib': '0.12.1'}

GPU time per call = sum of kernel durations, median [p10, p90] over calls (us). Inputs rotate through copies totalling >= 512 MiB so weights are not L2-resident.

| mode | shape | kernels | GPU us | wall us | GB/s (min bytes) | TFLOP/s | GPU state |
|---|---|---|---|---|---|---|---|
| mxfp8.no_triton_scaled_dot | M1_N4096_K4096 | 3 | 29.7 [29.4, 30.0] | 35.1 [34.0, 35.9] | 583 | 1.1 | idle |
| mxfp8.no_triton_scaled_dot | M2_N4096_K4096 | 4 | 26.6 [26.4, 26.8] | 31.0 [30.6, 33.7] | 651 | 2.5 | idle |
| mxfp8.no_triton_scaled_dot | M4_N4096_K4096 | 4 | 25.2 [24.7, 25.5] | 29.3 [29.1, 30.8] | 689 | 5.3 | idle |
| mxfp8.no_triton_scaled_dot | M8_N4096_K4096 | 4 | 26.5 [26.1, 27.0] | 30.5 [30.4, 33.0] | 656 | 10.1 | idle |
| mxfp8.no_triton_scaled_dot | M16_N4096_K4096 | 4 | 26.3 [26.0, 26.6] | 30.4 [30.0, 33.8] | 666 | 20.4 | idle |
| mxfp8.no_triton_scaled_dot | M32_N4096_K4096 | 4 | 29.6 [29.1, 30.1] | 36.2 [34.3, 36.3] | 599 | 36.3 | idle |
| mxfp8.no_triton_scaled_dot | M64_N4096_K4096 | 4 | 38.0 [37.4, 38.6] | 41.0 [41.0, 41.1] | 476 | 56.4 | idle |
| mxfp8.no_triton_scaled_dot | M512_N4096_K4096 | 3 | 130.1 [127.0, 134.0] | 135.8 [134.4, 137.0] | 182 | 132.0 | idle |
| mxfp8.no_triton_scaled_dot | M1024_N4096_K4096 | 3 | 220.3 [218.4, 221.8] | 226.1 [224.2, 226.3] | 136 | 156.0 | idle |
| mxfp8.no_triton_scaled_dot | M2048_N4096_K4096 | 3 | 386.7 [384.4, 390.8] | 392.1 [388.5, 393.8] | 111 | 177.7 | idle |
| mxfp8.no_triton_scaled_dot | M4096_N4096_K4096 | 3 | 710.1 [708.0, 714.1] | 719.3 [708.8, 721.5] | 96 | 193.5 | idle |
| mxfp4.no_triton_scaled_dot | M1_N4096_K4096 | 3 | 25.0 [24.9, 25.3] | 29.9 [29.8, 30.0] | 356 | 1.3 | idle |
| mxfp4.no_triton_scaled_dot | M2_N4096_K4096 | 4 | 24.7 [24.5, 25.0] | 28.9 [28.8, 29.0] | 361 | 2.7 | idle |
| mxfp4.no_triton_scaled_dot | M4_N4096_K4096 | 4 | 25.1 [24.9, 25.3] | 41.2 [39.5, 41.5] | 357 | 5.3 | idle |
| mxfp4.no_triton_scaled_dot | M8_N4096_K4096 | 4 | 25.2 [25.1, 25.5] | 40.0 [39.8, 40.4] | 356 | 10.6 | idle |
| mxfp4.no_triton_scaled_dot | M16_N4096_K4096 | 4 | 26.6 [26.4, 27.0] | 33.1 [32.2, 33.6] | 341 | 20.2 | idle |
| mxfp4.no_triton_scaled_dot | M32_N4096_K4096 | 4 | 30.4 [29.8, 30.8] | 47.9 [45.8, 50.1] | 304 | 35.4 | idle |
| mxfp4.no_triton_scaled_dot | M64_N4096_K4096 | 4 | 37.8 [37.4, 38.3] | 43.9 [42.5, 44.4] | 253 | 56.8 | idle |
| mxfp4.no_triton_scaled_dot | M512_N4096_K4096 | 3 | 127.9 [126.2, 130.3] | 134.6 [132.5, 134.9] | 111 | 134.3 | idle |
| mxfp4.no_triton_scaled_dot | M1024_N4096_K4096 | 3 | 216.1 [214.7, 220.1] | 224.3 [223.7, 225.3] | 90 | 159.0 | idle |
| mxfp4.no_triton_scaled_dot | M2048_N4096_K4096 | 3 | 377.0 [374.8, 382.2] | 386.0 [380.3, 388.3] | 80 | 182.3 | idle |
| mxfp4.no_triton_scaled_dot | M4096_N4096_K4096 | 3 | 698.4 [695.2, 704.4] | 707.4 [698.7, 707.8] | 74 | 196.8 | idle |
