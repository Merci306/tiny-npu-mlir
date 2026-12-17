Command: `python scripts/bench_shapes.py --suite dot_subchannel --out results/cuda_sm120/bench_dot_subchannel.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 5090', 'jax': '0.12.1', 'python': '3.13.13', 'compute_capability': '12.0', 'jaxlib': '0.12.1'}

GPU time per call = sum of kernel durations, median [p10, p90] over calls (us). Inputs rotate through copies totalling >= 512 MiB so weights are not L2-resident.

| mode | shape | kernels | GPU us | wall us | GB/s (min bytes) | TFLOP/s | GPU state |
|---|---|---|---|---|---|---|---|
| mxfp8.subchannel_fusion | M1_N4096_K4096 | 1 | 19.2 [18.7, 19.6] | 22.9 [22.6, 24.6] | 903 | 1.7 | idle |
| mxfp8.subchannel_fusion | M2_N4096_K4096 | 1 | 19.1 [18.9, 19.7] | 27.4 [25.0, 27.9] | 905 | 3.5 | idle |
| mxfp8.subchannel_fusion | M4_N4096_K4096 | 1 | 18.8 [18.4, 19.2] | 26.7 [25.1, 27.6] | 923 | 7.1 | idle |
| mxfp8.subchannel_fusion | M8_N4096_K4096 | 1 | 19.0 [18.4, 19.4] | 26.4 [25.6, 26.8] | 914 | 14.1 | idle |
| mxfp8.subchannel_fusion | M16_N4096_K4096 | 1 | 19.3 [19.0, 19.8] | 29.5 [27.1, 30.2] | 905 | 27.8 | idle |
| mxfp8.subchannel_fusion | M32_N4096_K4096 | 1 | 20.5 [20.1, 20.9] | 38.0 [37.1, 40.0] | 864 | 52.4 | idle |
| mxfp8.subchannel_fusion | M64_N4096_K4096 | 1 | 25.4 [24.8, 25.8] | 32.6 [29.8, 34.9] | 712 | 84.5 | idle |
| mxfp8.subchannel_fusion | M512_N4096_K4096 | 1 | 65.7 [64.8, 68.1] | 70.5 [70.2, 71.0] | 360 | 261.3 | idle |
| mxfp8.subchannel_fusion | M1024_N4096_K4096 | 1 | 125.5 [122.8, 130.0] | 135.7 [134.1, 136.7] | 239 | 273.8 | idle |
| mxfp8.subchannel_fusion | M2048_N4096_K4096 | 1 | 224.7 [222.6, 227.7] | 235.6 [233.4, 236.1] | 190 | 305.8 | idle |
| mxfp8.subchannel_fusion | M4096_N4096_K4096 | 1 | 390.2 [385.7, 394.3] | 396.6 [391.6, 398.9] | 175 | 352.2 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M1_N4096_K4096 | 3 | 25.2 [25.0, 25.5] | 31.1 [29.8, 32.8] | 687 | 1.3 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M2_N4096_K4096 | 4 | 24.8 [24.5, 25.1] | 33.1 [30.2, 34.3] | 699 | 2.7 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M4_N4096_K4096 | 4 | 26.3 [26.0, 26.6] | 32.0 [30.9, 34.9] | 661 | 5.1 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M8_N4096_K4096 | 4 | 26.3 [25.9, 26.7] | 30.4 [30.2, 32.0] | 662 | 10.2 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M16_N4096_K4096 | 4 | 27.7 [27.5, 28.0] | 33.9 [33.1, 34.3] | 632 | 19.4 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M32_N4096_K4096 | 4 | 31.7 [31.4, 32.1] | 39.1 [38.4, 39.3] | 558 | 33.9 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M64_N4096_K4096 | 4 | 40.0 [39.4, 40.5] | 44.3 [43.9, 44.6] | 452 | 53.7 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M512_N4096_K4096 | 3 | 129.8 [127.0, 134.6] | 135.7 [134.6, 135.8] | 182 | 132.4 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M1024_N4096_K4096 | 3 | 219.6 [218.0, 224.8] | 224.0 [220.2, 225.0] | 137 | 156.5 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M2048_N4096_K4096 | 3 | 384.1 [382.2, 386.5] | 387.2 [385.4, 389.0] | 111 | 178.9 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M4096_N4096_K4096 | 3 | 717.9 [715.0, 723.7] | 717.1 [693.9, 718.7] | 95 | 191.4 | idle |
| mxfp4.subchannel_fusion | M1_N4096_K4096 | 1 | 13.3 [12.9, 14.1] | 29.0 [21.0, 30.6] | 669 | 2.5 | idle |
| mxfp4.subchannel_fusion | M2_N4096_K4096 | 1 | 13.4 [13.0, 14.6] | 40.0 [25.9, 41.1] | 668 | 5.0 | idle |
| mxfp4.subchannel_fusion | M4_N4096_K4096 | 1 | 13.4 [12.9, 14.2] | 27.9 [27.1, 31.5] | 670 | 10.0 | idle |
| mxfp4.subchannel_fusion | M8_N4096_K4096 | 1 | 13.3 [12.9, 14.6] | 25.9 [24.1, 27.1] | 675 | 20.1 | idle |
| mxfp4.subchannel_fusion | M16_N4096_K4096 | 1 | 13.6 [13.0, 14.3] | 26.0 [24.3, 26.5] | 669 | 39.6 | idle |
| mxfp4.subchannel_fusion | M32_N4096_K4096 | 1 | 14.2 [13.7, 14.9] | 30.6 [25.3, 31.8] | 650 | 75.5 | idle |
| mxfp4.subchannel_fusion | M64_N4096_K4096 | 1 | 15.5 [15.0, 16.4] | 26.2 [24.4, 27.7] | 616 | 138.2 | idle |
| mxfp4.subchannel_fusion | M512_N4096_K4096 | 1 | 43.5 [42.3, 44.5] | 48.8 [48.7, 49.2] | 327 | 395.3 | idle |
| mxfp4.subchannel_fusion | M1024_N4096_K4096 | 1 | 83.3 [81.7, 84.2] | 90.8 [88.8, 91.0] | 234 | 412.3 | idle |
| mxfp4.subchannel_fusion | M2048_N4096_K4096 | 1 | 137.8 [136.4, 139.0] | 143.7 [143.1, 144.0] | 219 | 498.8 | idle |
| mxfp4.subchannel_fusion | M4096_N4096_K4096 | 1 | 257.0 [254.7, 259.5] | 261.6 [261.1, 262.1] | 200 | 534.9 | idle |
