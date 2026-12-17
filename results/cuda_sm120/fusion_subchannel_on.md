Command: `python scripts/fusion_report.py --label subchannel_on --only mxe4m3_dot,mxe2m1_dot --xla-flags=--xla_gpu_experimental_enable_subchannel_dequantisation_fusion=true --out results/cuda_sm120/fusion_subchannel_on.json`

Device: {'platform': 'gpu', 'device_kind': 'NVIDIA GeForce RTX 5090', 'jax': '0.12.1', 'python': '3.13.13', 'compute_capability': '12.0', 'jaxlib': '0.12.1'}

| case | variant | shape | kernels (optimized HLO, entry computation) | PTX tensor-core ops |
|---|---|---|---|---|
| mxe4m3_dot | scaled_dot | M1_N4096_K4096 | __triton_nested_gemm_fusion[scaled-dot] tile=128x16 warps=4 stages=1 | mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 x32 |
| mxe4m3_dot | scaled_dot | M64_N4096_K4096 | __triton_nested_gemm_fusion[scaled-dot] tile=128x16 warps=4 stages=1 | mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 x32 |
| mxe4m3_dot | scaled_dot | M4096_N4096_K4096 | __triton_nested_gemm_fusion[scaled-dot] tile=128x64 warps=4 stages=1 | mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 x64 |
| mxe4m3_dot | dequant_dot | M1_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>__triton_nested_gemm_fusion[dot] tile=32 warps=2 stages=1 | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x16 |
| mxe4m3_dot | dequant_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>__triton_nested_gemm_fusion[dot] tile=1x64x64 warps=4 stages=2<br>kLoop[convert,reduce] | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x32 |
| mxe4m3_dot | dequant_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>__triton_nested_gemm_fusion[dot] tile=64x64 warps=4 stages=3 | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x32 |
| mxe2m1_dot | scaled_dot | M1_N4096_K4096 | __triton_nested_gemm_fusion[scaled-dot] tile=128x16 warps=4 stages=1 | mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 x16 |
| mxe2m1_dot | scaled_dot | M64_N4096_K4096 | __triton_nested_gemm_fusion[scaled-dot] tile=128x16 warps=4 stages=1 | mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 x16 |
| mxe2m1_dot | scaled_dot | M4096_N4096_K4096 | __triton_nested_gemm_fusion[scaled-dot] tile=128x64 warps=4 stages=1 | mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 x32 |
| mxe2m1_dot | dequant_dot | M1_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>__triton_nested_gemm_fusion[dot] tile=32 warps=2 stages=1 | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x16 |
| mxe2m1_dot | dequant_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>__triton_nested_gemm_fusion[dot] tile=1x64x64 warps=4 stages=2<br>kLoop[convert,reduce] | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x32 |
| mxe2m1_dot | dequant_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>__triton_nested_gemm_fusion[dot] tile=64x64 warps=4 stages=3 | mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 x32 |
