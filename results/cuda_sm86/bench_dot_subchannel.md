Command: `python scripts/bench_shapes.py --suite dot_subchannel --out results/cuda_sm86/bench_dot_subchannel.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 3090', 'jax': '0.12.1', 'python': '3.12.13', 'compute_capability': '8.6', 'jaxlib': '0.12.1'}

GPU time per call = sum of kernel durations, median [p10, p90] over calls (us). Inputs rotate through copies totalling >= 512 MiB so weights are not L2-resident.

| mode | shape | kernels | GPU us | wall us | GB/s (min bytes) | TFLOP/s | GPU state |
|---|---|---|---|---|---|---|---|
| mxfp8.subchannel_fusion | M1_N4096_K4096 | 5 | 114.3 [114.0, 114.8] | 118.1 [117.7, 132.9] | 151 | 0.3 | idle |
| mxfp8.subchannel_fusion | M2_N4096_K4096 | 6 | 190.4 [189.4, 191.5] | 199.4 [194.4, 200.3] | 91 | 0.4 | idle |
| mxfp8.subchannel_fusion | M4_N4096_K4096 | 6 | 191.1 [189.8, 191.6] | 201.7 [196.7, 202.0] | 91 | 0.7 | idle |
| mxfp8.subchannel_fusion | M8_N4096_K4096 | 6 | 191.6 [190.9, 192.4] | 197.6 [196.7, 199.1] | 91 | 1.4 | idle |
| mxfp8.subchannel_fusion | M16_N4096_K4096 | 6 | 193.2 [192.5, 194.2] | 204.1 [199.8, 204.2] | 91 | 2.8 | idle |
| mxfp8.subchannel_fusion | M32_N4096_K4096 | 6 | 197.4 [196.8, 198.3] | 206.5 [203.0, 207.3] | 90 | 5.4 | idle |
| mxfp8.subchannel_fusion | M64_N4096_K4096 | 6 | 208.3 [207.4, 209.0] | 214.5 [213.7, 214.9] | 87 | 10.3 | idle |
| mxfp8.subchannel_fusion | M512_N4096_K4096 | 7 | 438.4 [436.5, 439.1] | 460.8 [443.8, 461.4] | 54 | 39.2 | idle |
| mxfp8.subchannel_fusion | M1024_N4096_K4096 | 5 | 798.9 [797.7, 800.8] | 793.9 [791.8, 813.7] | 38 | 43.0 | idle |
| mxfp8.subchannel_fusion | M2048_N4096_K4096 | 7 | 1247.8 [1247.2, 1248.6] | 1235.4 [1232.8, 1238.6] | 34 | 55.1 | idle |
| mxfp8.subchannel_fusion | M4096_N4096_K4096 | 7 | 2324.2 [2323.3, 2325.4] | 2260.3 [2249.3, 2264.8] | 29 | 59.1 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M1_N4096_K4096 | 3 | 105.0 [104.5, 105.5] | 111.6 [110.9, 122.8] | 165 | 0.3 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M2_N4096_K4096 | 4 | 106.2 [105.7, 106.5] | 117.0 [113.3, 164.9] | 163 | 0.6 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M4_N4096_K4096 | 4 | 106.6 [106.2, 107.0] | 116.1 [113.8, 122.1] | 163 | 1.3 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M8_N4096_K4096 | 4 | 107.3 [106.9, 107.8] | 114.5 [113.6, 156.7] | 162 | 2.5 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M16_N4096_K4096 | 4 | 108.3 [107.9, 108.7] | 125.7 [118.8, 142.3] | 162 | 5.0 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M32_N4096_K4096 | 4 | 109.5 [109.0, 109.9] | 121.0 [116.6, 127.4] | 162 | 9.8 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M64_N4096_K4096 | 4 | 115.4 [114.7, 116.0] | 126.1 [123.4, 132.2] | 157 | 18.6 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M512_N4096_K4096 | 3 | 339.8 [339.2, 341.1] | 370.7 [349.5, 376.5] | 70 | 50.6 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M1024_N4096_K4096 | 3 | 595.7 [595.2, 596.3] | 630.7 [601.7, 633.8] | 50 | 57.7 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M2048_N4096_K4096 | 3 | 1110.3 [1109.2, 1111.2] | 1107.6 [1105.6, 1118.2] | 38 | 61.9 | idle |
| mxfp8.dequant_dot_subchannel_fusion | M4096_N4096_K4096 | 3 | 2165.8 [2154.0, 2166.9] | 2079.1 [2073.5, 2079.5] | 31 | 63.5 | idle |
| mxfp4.subchannel_fusion | M1_N4096_K4096 | 3 | 115.8 [115.4, 116.5] | 123.2 [119.1, 128.5] | 77 | 0.3 | idle |
| mxfp4.subchannel_fusion | M2_N4096_K4096 | 3 | 115.8 [115.4, 116.3] | 122.9 [120.4, 123.9] | 77 | 0.6 | idle |
| mxfp4.subchannel_fusion | M4_N4096_K4096 | 3 | 115.9 [115.5, 116.3] | 122.6 [121.6, 195.1] | 77 | 1.2 | idle |
| mxfp4.subchannel_fusion | M8_N4096_K4096 | 3 | 116.0 [115.7, 116.9] | 122.5 [120.0, 128.9] | 78 | 2.3 | idle |
| mxfp4.subchannel_fusion | M16_N4096_K4096 | 3 | 116.3 [115.9, 116.6] | 123.7 [119.9, 127.7] | 78 | 4.6 | idle |
| mxfp4.subchannel_fusion | M32_N4096_K4096 | 3 | 116.3 [116.0, 116.7] | 123.3 [122.8, 124.1] | 79 | 9.2 | idle |
| mxfp4.subchannel_fusion | M64_N4096_K4096 | 3 | 119.3 [118.5, 119.8] | 123.9 [123.7, 127.7] | 80 | 18.0 | idle |
| mxfp4.subchannel_fusion | M512_N4096_K4096 | 3 | 348.2 [347.3, 349.4] | 373.3 [354.1, 377.3] | 41 | 49.3 | idle |
| mxfp4.subchannel_fusion | M1024_N4096_K4096 | 1 | 713.3 [711.9, 715.2] | 697.4 [690.8, 719.9] | 27 | 48.2 | idle |
| mxfp4.subchannel_fusion | M2048_N4096_K4096 | 3 | 1133.8 [1129.1, 1138.0] | 1098.9 [1098.0, 1130.4] | 27 | 60.6 | idle |
| mxfp4.subchannel_fusion | M4096_N4096_K4096 | 3 | 2162.6 [2161.5, 2180.9] | 2066.3 [2065.5, 2066.8] | 24 | 63.6 | idle |
