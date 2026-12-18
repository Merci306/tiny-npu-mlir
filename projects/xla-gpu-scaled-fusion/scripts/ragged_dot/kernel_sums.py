"""Per-iteration GPU kernel time (memcpy excluded), GPU span and largest gaps
for the full Qwen3 MoE module, from `nsys stats --report cuda_gpu_trace` CSVs.

  python3 kernel_sums.py nsys_full_triton_cuda_gpu_trace.csv nsys_full_dense_cuda_gpu_trace.csv
"""
import csv
import sys

for fn in sys.argv[1:]:
    rows = [(r["Name"], float(r["Start (ns)"]), float(r["Duration (ns)"]))
            for r in csv.DictReader(open(fn)) if r.get("Duration (ns)")]
    ends = [i for i, x in enumerate(rows) if x[0].startswith("loop_reduce_fusion")]
    print(f"== {fn}: {len(ends)} iterations found, last 5 shown")
    for j in range(len(ends) - 5, len(ends)):
        seg = rows[ends[j - 1] + 1:ends[j] + 1]
        kern = [x for x in seg if not x[0].startswith("[CUDA")]
        first = next(i for i, x in enumerate(seg) if x[0].startswith("gemm_fusion_dot"))
        win = seg[first:]
        span = (win[-1][1] + win[-1][2] - win[0][1]) / 1e3
        gaps = sorted(((win[i + 1][1] - win[i][1] - win[i][2]) / 1e3, win[i][0][:24], win[i + 1][0][:24])
                      for i in range(len(win) - 1))[::-1][:2]
        print(f" iter {j}: kernels={len(kern)} kernel_sum={sum(x[2] for x in kern) / 1e3:.1f} us "
              f"span(router gemm -> final reduce)={span:.1f} us largest gaps={[(round(g, 1), a, b) for g, a, b in gaps]}")
    print(" kernels of the last iteration:")
    for n, _, d in kern:
        print(f"   {d / 1e3:9.1f} us  {n[:70]}")
