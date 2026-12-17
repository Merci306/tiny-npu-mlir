Command: `python scripts/fusion_report.py --out results/cpu/fusion_default.json`

Device: {'platform': 'cpu', 'device_kind': 'cpu', 'jax': '0.12.1', 'python': '3.12.13', 'jaxlib': '0.12.1'}

| case | variant | shape | kernels (optimized HLO, entry computation) | PTX tensor-core ops |
|---|---|---|---|---|
| bf16_dot | dot | M1_N4096_K4096 | kLoop[]<br>kCustom[dot]<br>kLoop[] | - |
| bf16_dot | dot | M64_N4096_K4096 | kCustom[dot] | - |
| bf16_dot | dot | M4096_N4096_K4096 | kCustom[dot] | - |
| mxe4m3_dot | scaled_dot | M1_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot]<br>kLoop[] | - |
| mxe4m3_dot | scaled_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot] | - |
| mxe4m3_dot | scaled_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot] | - |
| mxe4m3_dot | dequant_dot | M1_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot]<br>kLoop[] | - |
| mxe4m3_dot | dequant_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot] | - |
| mxe4m3_dot | dequant_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot] | - |
| mxe5m2_dot | scaled_dot | M1_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot]<br>kLoop[] | - |
| mxe5m2_dot | scaled_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot] | - |
| mxe5m2_dot | scaled_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot] | - |
| mxe2m1_dot | scaled_dot | M1_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot]<br>kLoop[] | - |
| mxe2m1_dot | scaled_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot] | - |
| mxe2m1_dot | scaled_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot] | - |
| mxe2m1_dot | dequant_dot | M1_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot]<br>kLoop[] | - |
| mxe2m1_dot | dequant_dot | M64_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot] | - |
| mxe2m1_dot | dequant_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kLoop[broadcast,convert,multiply]<br>kCustom[dot] | - |
| rmsnorm_mxe4m3_dot | scaled_dot | M1_N4096_K4096 | kLoop[convert]<br>kLoop[broadcast,convert,multiply]<br>kCustom[multiply,reduce]<br>kLoop[add,multiply,rsqrt]<br>kLoop[broadcast,convert,multiply]<br>kCustom[abs,reduce]<br>kLoop[add,and,bitcast-convert,broadcast,clamp,compare,convert,multiply,negate,or,select,shift-left,shift-right-logical]<br>kCustom[dot]<br>kLoop[] | - |
| rmsnorm_mxe4m3_dot | scaled_dot | M64_N4096_K4096 | kLoop[convert]<br>kLoop[broadcast,convert,multiply]<br>kCustom[multiply,reduce]<br>kLoop[add,broadcast,multiply,rsqrt]<br>kLoop[broadcast,convert,multiply]<br>kCustom[abs,reduce]<br>kLoop[add,and,bitcast-convert,broadcast,clamp,compare,convert,copy,multiply,negate,or,select,shift-left,shift-right-logical]<br>kCustom[dot] | - |
| rmsnorm_mxe4m3_dot | scaled_dot | M4096_N4096_K4096 | kLoop[broadcast,convert,multiply]<br>kCustom[add,broadcast,convert,multiply,reduce,rsqrt]<br>kCustom[abs,reduce]<br>kLoop[add,and,bitcast-convert,broadcast,clamp,compare,convert,copy,multiply,negate,or,select,shift-left,shift-right-logical]<br>kCustom[dot] | - |
| gqa | einsum | B8_Sq1_Skv4096_Hq32_Hkv8_D128 | kLoop[copy,transpose]<br>kLoop[copy,transpose]<br>kLoop[copy,transpose]<br>kCustom[dot]<br>kLoop[broadcast,copy,multiply,transpose]<br>kCustom[broadcast,convert,divide,exponential,reduce,reduce-window,subtract]<br>kLoop[copy,transpose]<br>kCustom[dot]<br>kLoop[convert,copy,transpose] | - |
| gqa | einsum | B1_Sq2048_Skv2048_Hq32_Hkv8_D128 | kLoop[copy,transpose]<br>kLoop[copy,transpose]<br>kLoop[copy,transpose]<br>kCustom[dot]<br>kLoop[broadcast,compare,copy,iota,multiply,select,transpose]<br>kCustom[broadcast,convert,divide,exponential,reduce,subtract]<br>kLoop[copy,transpose]<br>kCustom[dot]<br>kLoop[convert,copy,transpose] | - |
| gqa | sdpa_xla | B8_Sq1_Skv4096_Hq32_Hkv8_D128 | kLoop[copy,transpose]<br>kLoop[copy,transpose]<br>kCustom[dot]<br>kLoop[broadcast,multiply]<br>kLoop[broadcast,copy,multiply,transpose]<br>kCustom[copy,reduce]<br>kLoop[copy,transpose]<br>kCustom[broadcast,convert,divide,exponential,reduce,reduce-window,subtract]<br>kLoop[copy,transpose]<br>kCustom[dot]<br>kLoop[copy,transpose] | - |
| gqa | sdpa_xla | B1_Sq2048_Skv2048_Hq32_Hkv8_D128 | kLoop[copy,transpose]<br>kLoop[copy,transpose]<br>kLoop[copy,transpose]<br>kCustom[dot]<br>kLoop[broadcast,compare,copy,iota,multiply,select,transpose]<br>kCustom[broadcast,convert,divide,exponential,reduce,subtract]<br>kLoop[copy,transpose]<br>kCustom[dot]<br>kLoop[copy,transpose] | - |
| gqa | sdpa_cudnn | B8_Sq1_Skv4096_Hq32_Hkv8_D128 | ERROR: NotImplementedError: MLIR translation rule for primitive 'dot_product_attention_fwd' not found for platform cpu | |
| gqa | sdpa_cudnn | B1_Sq2048_Skv2048_Hq32_Hkv8_D128 | ERROR: NotImplementedError: MLIR translation rule for primitive 'dot_product_attention_fwd' not found for platform cpu | |
