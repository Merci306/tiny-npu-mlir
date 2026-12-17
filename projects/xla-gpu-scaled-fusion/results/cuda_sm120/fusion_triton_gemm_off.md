Command: `python scripts/fusion_report.py --label triton_gemm_off --xla-flags=--xla_gpu_enable_triton_gemm=false --out results/cuda_sm120/fusion_triton_gemm_off.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 5090', 'jax': '0.12.1', 'python': '3.13.13', 'compute_capability': '12.0', 'jaxlib': '0.12.1'}

| case | variant | shape | kernels (optimized HLO, entry computation) | PTX tensor-core ops |
|---|---|---|---|---|
| bf16_dot | dot | M1_N4096_K4096 | custom-call[__cublas$lt$matmul] | - |
| bf16_dot | dot | M64_N4096_K4096 | custom-call[__cublas$lt$matmul] | - |
| bf16_dot | dot | M4096_N4096_K4096 | custom-call[__cublas$lt$matmul] | - |
| mxe4m3_dot | scaled_dot | M1_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| mxe4m3_dot | scaled_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| mxe4m3_dot | scaled_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| mxe4m3_dot | dequant_dot | M1_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| mxe4m3_dot | dequant_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| mxe4m3_dot | dequant_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| mxe5m2_dot | scaled_dot | M1_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| mxe5m2_dot | scaled_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| mxe5m2_dot | scaled_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| mxe2m1_dot | scaled_dot | M1_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| mxe2m1_dot | scaled_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| mxe2m1_dot | scaled_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| mxe2m1_dot | dequant_dot | M1_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| mxe2m1_dot | dequant_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| mxe2m1_dot | dequant_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| rmsnorm_mxe4m3_dot | scaled_dot | M1_N4096_K4096 | kInput[convert,multiply,reduce]<br>kInput[abs,add,broadcast,convert,multiply,reduce,rsqrt]<br>kLoop[add,and,broadcast,clamp,compare,convert,multiply,negate,or,rsqrt,select,shift-left,shift-right-logical]<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| rmsnorm_mxe4m3_dot | scaled_dot | M64_N4096_K4096 | __triton[abs,add,broadcast,convert,multiply,reduce,rsqrt] tile=1x128 warps=4 stages=1<br>kLoop[add,and,broadcast,clamp,compare,convert,negate,or,select,shift-left,shift-right-logical]<br>__triton[add,broadcast,clamp,convert,multiply,reduce,rsqrt] tile=1x128x32 warps=4 stages=1<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| rmsnorm_mxe4m3_dot | scaled_dot | M4096_N4096_K4096 | __triton[abs,add,broadcast,convert,multiply,reduce,rsqrt] tile=4x128 warps=8 stages=1<br>kLoop[add,and,broadcast,clamp,compare,convert,negate,or,select,shift-left,shift-right-logical]<br>__triton[add,broadcast,clamp,convert,multiply,reduce,rsqrt] tile=4x128x32 warps=8 stages=1<br>kLoop[broadcast,convert,multiply]<br>custom-call[__cublas$lt$matmul] | - |
| gqa | einsum | B8_Sq1_Skv4096_Hq32_Hkv8_D128 | kLoop[transpose]<br>custom-call[__cublas$lt$matmul]<br>__triton[reduce] tile=1x1x4 warps=8 stages=1<br>__triton[broadcast,exponential,reduce,subtract] tile=1x1x4 warps=8 stages=1<br>kLoop[broadcast,convert,divide,exponential,subtract]<br>kLoop[transpose]<br>custom-call[__cublas$lt$matmul]<br>__triton[convert,transpose] tile=1x1x1x4x32 warps=1 stages=1 | - |
| gqa | einsum | B1_Sq2048_Skv2048_Hq32_Hkv8_D128 | kLoop[transpose]<br>custom-call[__cublas$lt$matmul]<br>kInput[broadcast,compare,iota,reduce,select]<br>kInput[broadcast,compare,exponential,iota,reduce,select,subtract]<br>kInput[broadcast,compare,convert,divide,exponential,iota,select,subtract,transpose]<br>custom-call[__cublas$lt$matmul]<br>kInput[convert,transpose] | - |
| gqa | sdpa_xla | B8_Sq1_Skv4096_Hq32_Hkv8_D128 | kLoop[transpose]<br>custom-call[__cublas$lt$matmul]<br>__triton[broadcast,convert,divide,exponential,reduce,subtract] tile=1x1x1x1x4096 warps=4 stages=1<br>kLoop[transpose]<br>custom-call[__cublas$lt$matmul]<br>__triton[transpose] tile=1x1x1x4x32 warps=1 stages=1 | - |
| gqa | sdpa_xla | B1_Sq2048_Skv2048_Hq32_Hkv8_D128 | kLoop[transpose]<br>custom-call[__cublas$lt$matmul]<br>__triton[broadcast,compare,convert,divide,exponential,iota,reduce,select,subtract,transpose] tile=1x2x4x1x2048 warps=8 stages=1<br>custom-call[__cublas$lt$matmul]<br>kInput[transpose] | - |
| gqa | sdpa_cudnn | B8_Sq1_Skv4096_Hq32_Hkv8_D128 | custom-call[__cudnn$fmhaSoftmax] | - |
| gqa | sdpa_cudnn | B1_Sq2048_Skv2048_Hq32_Hkv8_D128 | custom-call[__cudnn$fmhaSoftmax] | - |
