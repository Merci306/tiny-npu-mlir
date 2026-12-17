Command: `python scripts/bench_shapes.py --suite rms --out results/cuda_sm120/bench_rms.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 5090', 'jax': '0.12.1', 'python': '3.13.13', 'compute_capability': '12.0', 'jaxlib': '0.12.1'}

GPU time per call = sum of kernel durations, median [p10, p90] over calls (us). Inputs rotate through copies totalling >= 512 MiB so weights are not L2-resident.

| mode | shape | kernels | GPU us | wall us | GB/s (min bytes) | TFLOP/s | GPU state |
|---|---|---|---|---|---|---|---|
| rms_mxfp8.xla_scaled_dot | M1_N4096_K4096 | 5 | 22.7 [22.4, 23.4] | 46.1 [30.1, 275.4] | 763 | 1.5 | idle |
| rms_mxfp8.xla_scaled_dot | M2_N4096_K4096 | 5 | 23.7 [23.2, 24.4] | 27.5 [27.3, 279.7] | 730 | 2.8 | idle |
| rms_mxfp8.xla_scaled_dot | M4_N4096_K4096 | 5 | 22.8 [22.0, 24.6] | 92.4 [50.7, 173.9] | 763 | 5.9 | idle |
| rms_mxfp8.xla_scaled_dot | M8_N4096_K4096 | 4 | 22.9 [22.5, 23.2] | 60.2 [26.9, 220.0] | 762 | 11.7 | idle |
| rms_mxfp8.xla_scaled_dot | M16_N4096_K4096 | 4 | 23.7 [23.2, 24.1] | 160.1 [38.3, 220.0] | 742 | 22.7 | idle |
| rms_mxfp8.xla_scaled_dot | M32_N4096_K4096 | 4 | 28.0 [27.6, 31.1] | 35.2 [34.4, 35.5] | 636 | 38.3 | idle |
| rms_mxfp8.xla_scaled_dot | M64_N4096_K4096 | 4 | 30.0 [29.2, 31.1] | 36.2 [35.1, 37.5] | 613 | 71.7 | idle |
| rms_mxfp8.xla_scaled_dot | M512_N4096_K4096 | 4 | 71.1 [69.6, 75.2] | 82.0 [77.5, 87.7] | 361 | 241.6 | idle |
| rms_mxfp8.xla_scaled_dot | M1024_N4096_K4096 | 4 | 136.1 [133.2, 144.6] | 163.1 [156.5, 266.5] | 250 | 252.5 | idle |
| rms_mxfp8.xla_scaled_dot | M2048_N4096_K4096 | 4 | 246.5 [243.6, 251.2] | 275.6 [256.7, 317.5] | 206 | 278.8 | idle |
| rms_mxfp8.xla_scaled_dot | M4096_N4096_K4096 | 4 | 427.0 [423.8, 684.7] | 483.1 [445.7, 484.2] | 198 | 321.9 | idle |
| rms_mxfp8.cublas_unfused | M1_N4096_K4096 | 6 | 31.0 [30.5, 31.4] | 40.4 [38.1, 50.3] | 558 | 1.1 | idle |
| rms_mxfp8.cublas_unfused | M2_N4096_K4096 | 6 | 31.9 [31.5, 32.3] | 140.0 [97.7, 158.3] | 543 | 2.1 | idle |
| rms_mxfp8.cublas_unfused | M4_N4096_K4096 | 6 | 31.8 [31.4, 32.5] | 67.5 [37.2, 230.4] | 547 | 4.2 | idle |
| rms_mxfp8.cublas_unfused | M8_N4096_K4096 | 6 | 32.3 [31.9, 32.9] | 38.0 [37.2, 203.7] | 540 | 8.3 | idle |
| rms_mxfp8.cublas_unfused | M16_N4096_K4096 | 6 | 34.9 [34.5, 39.6] | 42.3 [41.5, 44.1] | 504 | 15.4 | idle |
| rms_mxfp8.cublas_unfused | M32_N4096_K4096 | 6 | 37.3 [36.7, 37.8] | 45.0 [44.1, 93.2] | 479 | 28.8 | idle |
| rms_mxfp8.cublas_unfused | M64_N4096_K4096 | 6 | 37.5 [36.5, 38.0] | 41.7 [41.2, 124.3] | 490 | 57.3 | idle |
| rms_mxfp8.cublas_unfused | M512_N4096_K4096 | 5 | 134.4 [132.0, 143.1] | 157.3 [142.7, 370.8] | 191 | 127.8 | idle |
| rms_mxfp8.cublas_unfused | M1024_N4096_K4096 | 5 | 248.6 [247.2, 257.3] | 258.5 [256.8, 267.8] | 137 | 138.2 | idle |
| rms_mxfp8.cublas_unfused | M2048_N4096_K4096 | 5 | 469.5 [466.2, 488.6] | 509.2 [498.8, 523.9] | 108 | 146.4 | idle |
| rms_mxfp8.cublas_unfused | M4096_N4096_K4096 | 5 | 820.5 [817.4, 1083.2] | 871.4 [844.5, 885.4] | 103 | 167.5 | idle |
| rms_bf16.xla | M1_N4096_K4096 | 4 | 26.6 [26.4, 27.0] | 71.9 [58.3, 75.9] | 651 | 1.3 | idle |
| rms_bf16.xla | M2_N4096_K4096 | 4 | 27.2 [26.9, 27.5] | 111.6 [51.8, 113.8] | 638 | 2.5 | idle |
| rms_bf16.xla | M4_N4096_K4096 | 4 | 25.6 [25.4, 25.9] | 31.4 [30.6, 32.1] | 678 | 5.2 | idle |
| rms_bf16.xla | M8_N4096_K4096 | 4 | 27.4 [27.1, 27.6] | 68.5 [50.4, 114.4] | 636 | 9.8 | idle |
| rms_bf16.xla | M16_N4096_K4096 | 4 | 27.8 [27.5, 28.2] | 41.2 [34.0, 134.4] | 631 | 19.3 | idle |
| rms_bf16.xla | M32_N4096_K4096 | 4 | 30.3 [29.9, 30.8] | 47.6 [40.9, 135.9] | 588 | 35.4 | idle |
| rms_bf16.xla | M64_N4096_K4096 | 4 | 40.3 [39.6, 41.3] | 58.3 [43.2, 307.2] | 456 | 53.3 | idle |
| rms_bf16.xla | M512_N4096_K4096 | 3 | 130.6 [128.0, 133.1] | 143.6 [138.6, 148.2] | 197 | 131.6 | idle |
| rms_bf16.xla | M1024_N4096_K4096 | 3 | 226.2 [224.5, 246.4] | 263.2 [254.9, 265.5] | 151 | 151.9 | idle |
| rms_bf16.xla | M2048_N4096_K4096 | 3 | 391.6 [388.9, 396.0] | 396.7 [391.6, 397.5] | 130 | 175.5 | idle |
| rms_bf16.xla | M4096_N4096_K4096 | 3 | 730.2 [726.1, 736.2] | 879.0 [734.3, 1533.4] | 116 | 188.2 | idle |
