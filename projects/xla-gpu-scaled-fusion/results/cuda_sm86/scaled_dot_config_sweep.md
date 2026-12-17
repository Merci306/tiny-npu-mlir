Command: `python scripts/scaled_dot_config_sweep.py --out results/cuda_sm86/scaled_dot_config_sweep.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 3090', 'jax': '0.12.1', 'python': '3.12.13', 'compute_capability': '8.6', 'jaxlib': '0.12.1'}

GPU time per call (us), median [p10, p90]; one forced config per row (`--xla_gpu_override_triton_configs_file`, `--xla_gpu_cublas_fallback=false`).

| case | config (bm,bn,bk,stages,warps) | M=1 | M=16 | M=64 | M=4096 |
|---|---|---|---|---|---|
| mxe4m3_dot | (128, 16, 256, 1, 4) | 113.1 [112.4, 113.9] | 113.5 [113.0, 114.0] | 219.1 [218.1, 220.4] | 5584.5 [5493.2, 6022.6] |
| mxe2m1_dot | (128, 16, 256, 1, 4) | 128.4 [128.1, 128.8] | 129.7 [129.3, 130.0] | 132.8 [132.5, 133.4] | 3197.5 [3195.1, 3199.1] |
| mxe4m3_dot | (128, 64, 256, 1, 4) | 113.2 [112.3, 113.6] | 140.7 [139.8, 141.3] | 183.3 [182.9, 183.9] | 3106.4 [3102.0, 3121.6] |
| mxe2m1_dot | (128, 64, 256, 1, 4) | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError |
| mxe4m3_dot | (128, 16, 256, 3, 4) | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError |
| mxe2m1_dot | (128, 16, 256, 3, 4) | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError |
| mxe4m3_dot | (16, 64, 256, 3, 4) | 105.2 [104.7, 105.7] | 126.9 [126.6, 127.3] | 179.1 [176.1, 183.8] | 9701.4 [9695.7, 9706.7] |
| mxe2m1_dot | (16, 64, 256, 3, 4) | 25.6 [25.5, 25.8] | 24.7 [24.7, 24.9] | 74.1 [73.8, 74.3] | 3788.7 [3763.1, 3890.6] |
| mxe4m3_dot | (16, 128, 256, 3, 4) | 105.3 [104.8, 105.9] | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError |
| mxe2m1_dot | (16, 128, 256, 3, 4) | 41.7 [41.6, 41.8] | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError |
| mxe4m3_dot | (32, 64, 256, 3, 4) | 104.9 [104.5, 105.2] | 120.8 [120.3, 121.2] | 141.8 [140.5, 143.4] | 4967.6 [4956.4, 4973.0] |
| mxe2m1_dot | (32, 64, 256, 3, 4) | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError |
| mxe4m3_dot | (16, 64, 128, 4, 4) | 107.0 [106.8, 107.2] | 127.5 [126.9, 127.7] | 171.2 [169.9, 173.0] | 9683.8 [9662.3, 9693.5] |
| mxe2m1_dot | (16, 64, 128, 4, 4) | 28.2 [27.8, 28.5] | 34.0 [33.8, 34.2] | 75.7 [75.0, 76.1] | 3970.1 [3575.9, 4003.2] |
| mxe4m3_dot | (64, 64, 256, 2, 4) | 104.5 [104.1, 104.8] | 129.0 [128.6, 129.8] | 140.7 [139.4, 141.5] | 3523.7 [3498.7, 3536.3] |
| mxe2m1_dot | (64, 64, 256, 2, 4) | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError |
| mxe4m3_dot | (128, 128, 256, 3, 8) | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError |
| mxe2m1_dot | (128, 128, 256, 3, 8) | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError | fail: JaxRuntimeError |
