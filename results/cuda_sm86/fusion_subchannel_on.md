Command: `python scripts/fusion_report.py --label subchannel_on --only mxe4m3_dot,mxe2m1_dot --xla-flags=--xla_gpu_experimental_enable_subchannel_dequantisation_fusion=true --out results/cuda_sm86/fusion_subchannel_on.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 3090', 'jax': '0.12.1', 'python': '3.12.13', 'compute_capability': '8.6', 'jaxlib': '0.12.1'}

| case | variant | shape | kernels (optimized HLO, entry computation) | PTX tensor-core ops |
|---|---|---|---|---|
| mxe4m3_dot | scaled_dot | M1_N4096_K4096 | kLoop[convert]<br>kLoop[convert]<br>kLoop[convert]<br>kLoop[convert]<br>__triton_nested_gemm_fusion[broadcast,convert,dot,multiply] tile=64 warps=4 stages=1 | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x8 |
| mxe4m3_dot | scaled_dot | M64_N4096_K4096 | kLoop[convert]<br>kLoop[broadcast,convert]<br>kLoop[convert]<br>kLoop[broadcast,convert]<br>__triton_nested_gemm_fusion[convert,dot,multiply] tile=1x64x128 warps=8 stages=3<br>kLoop[convert,reduce] | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x32 |
| mxe4m3_dot | scaled_dot | M4096_N4096_K4096 | kLoop[convert]<br>kLoop[convert]<br>kLoop[convert]<br>kLoop[convert]<br>__triton_nested_gemm_fusion[broadcast,convert,dot,multiply] tile=128x128 warps=4 stages=4 | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x64 |
| mxe4m3_dot | dequant_dot | M1_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>__triton_nested_gemm_fusion[dot] tile=16 warps=2 stages=3 | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x4 |
| mxe4m3_dot | dequant_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>__triton_nested_gemm_fusion[dot] tile=1x64x64 warps=4 stages=3<br>kLoop[convert,reduce] | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x16 |
| mxe4m3_dot | dequant_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>__triton_nested_gemm_fusion[dot] tile=128x128 warps=8 stages=4 | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x32 |
| mxe2m1_dot | scaled_dot | M1_N4096_K4096 | __triton_nested_gemm_fusion[scaled-dot] tile=128x32 warps=4 stages=1 | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x64 |
| mxe2m1_dot | scaled_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply,reshape]<br>kLoop[broadcast,convert,multiply,reshape]<br>custom-call[__cublas$lt$matmul] | - |
| mxe2m1_dot | scaled_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply,reshape]<br>kLoop[broadcast,convert,multiply,reshape]<br>custom-call[__cublas$lt$matmul] | - |
| mxe2m1_dot | dequant_dot | M1_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>__triton_nested_gemm_fusion[dot] tile=16 warps=2 stages=3 | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x4 |
| mxe2m1_dot | dequant_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>__triton_nested_gemm_fusion[dot] tile=1x64x64 warps=4 stages=3<br>kLoop[convert,reduce] | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x16 |
| mxe2m1_dot | dequant_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>__triton_nested_gemm_fusion[dot] tile=128x128 warps=8 stages=4 | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x32 |
