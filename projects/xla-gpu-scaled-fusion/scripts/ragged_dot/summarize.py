"""Summary of round 2 (output: results/cuda_sm120/ragged_dot/summary.txt).
Reads the work-directory files written by round2.sh: gs.txt, n2_*_cuda_gpu_trace.csv
and c2_*.csv (the latter are results/cuda_sm120/ragged_dot/ncu_*.csv).
Note: the dram%, L2 hit and similar columns are printed as ncu wrote them
(decimal comma)."""
import csv, glob, io, os, re
from gen import visits, padded_tiles

gs = [int(x) for x in re.search(r"s32\[128\] \{([^}]*)\}", open("gs.txt").read()).group(1).split(",")]
print("fake-data gs: sum", sum(gs), "visits", visits(gs), "padded", padded_tiles(gs), "max", max(gs), "zeros", gs.count(0),
      "experts>=1", sum(1 for g in gs if g))

def trace(fn):
    return [(r["Name"], float(r["Duration (ns)"]) / 1e3, r.get("GrdX"), r.get("BlkX")) for r in csv.DictReader(open(fn)) if r.get("Duration (ns)") and not r["Name"].startswith("[CUDA")]

print("\n== nsys (autotune cache loaded, 6 iterations)")
for c in ["rd_aligned", "rd_shift16", "rd_uniform_rand", "rd_zipf", "rd_down_aligned", "rd_down_uniform_rand"]:
    t = [x for x in trace(f"n2_{c}_cuda_gpu_trace.csv") if re.match(r"^fusion$", x[0])]
    us = [round(x[1], 1) for x in t]
    print(f" {c:24s} n={len(us)} us={us} grid={t[-1][2]} blk={t[-1][3]}")
t = trace("n2_full_cuda_gpu_trace.csv")
for k in ["fusion_1", "fusion_2"]:
    print(" full", k, [round(x[1], 1) for x in t if x[0] == k], t[[x[0] for x in t].index(k)][2:])
ends = [i for i, x in enumerate(t) if x[0].startswith("loop_reduce_fusion")]
print(" full per-iter kernel sum", [round(sum(u for _, u, *_ in t[ends[j-1]+1:ends[j]+1]), 1) for j in range(1, len(ends))])

KEYS = ["gpu__time_duration.sum", "dram__bytes_op_read.sum", "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "lts__t_bytes.sum", "lts__t_sector_hit_rate.pct", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
        "l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum", "l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum",
        "launch__registers_per_thread", "launch__occupancy_limit_registers", "launch__occupancy_limit_shared_mem",
        "sm__warps_active.avg.pct_of_peak_sustained_active", "launch__waves_per_multiprocessor",
        "smsp__average_warp_latency_issue_stalled_long_scoreboard", "smsp__average_warp_latency_issue_stalled_barrier",
        "smsp__average_warp_latency_issue_stalled_math_pipe_throttle", "smsp__average_warp_latency_issue_stalled_mio_throttle",
        "smsp__average_warp_latency_issue_stalled_short_scoreboard", "smsp__average_warp_latency_per_inst_issued"]
print("\n== ncu")
for c in ["rd_aligned", "rd_shift16", "rd_uniform_rand", "rd_zipf", "rd_down_aligned", "rd_down_uniform_rand", "full"]:
    txt = open(f"c2_{c}.csv").read(); i = txt.find('"ID"')
    rows = list(csv.DictReader(io.StringIO(txt[i:])))
    units, rows = rows[0], rows[1:]
    for r in rows:
        v = {k: r.get(k) for k in KEYS}
        def num(k):
            # The shipped CSVs were written under a locale with '.' as the thousands
            # separator and ',' as the decimal mark; set NCU_C_LOCALE=1 for CSVs
            # written with LC_ALL=C.
            s = v[k] or "nan"
            return float(s.replace(",", "")) if os.environ.get("NCU_C_LOCALE") else float(s.replace(".", "").replace(",", "."))
        t_us = num("gpu__time_duration.sum") / 1e3 if units["gpu__time_duration.sum"] == "ns" else num("gpu__time_duration.sum")
        dr = num("dram__bytes_op_read.sum")
        print(f" {c:22s} {r['Kernel Name']:9s} grid={r['Grid Size']} blk={r['Block Size']} t={t_us:.1f}us "
              f"dram_rd={dr/1e6 if units['dram__bytes_op_read.sum']=='byte' else dr:.0f}{'MB' if units['dram__bytes_op_read.sum']=='byte' else units['dram__bytes_op_read.sum']} "
              f"dram%={v[KEYS[2]]} L2B={v[KEYS[3]]}{units[KEYS[3]]} L2hit={v[KEYS[4]]} sm%={v[KEYS[5]]} tensor%={v[KEYS[6]]} "
              f"lmem_ld/st={v[KEYS[7]]}/{v[KEYS[8]]} regs={v[KEYS[9]]} occ_lim(reg/smem)={v[KEYS[10]]}/{v[KEYS[11]]} warps_act%={v[KEYS[12]]} waves={v[KEYS[13]]}")
        print(f"     stall(long_sb/barrier/math/mio/short_sb)={v[KEYS[14]]}/{v[KEYS[15]]}/{v[KEYS[16]]}/{v[KEYS[17]]}/{v[KEYS[18]]} cyc_per_inst={v[KEYS[19]]}")

print("\n== cuDNN / grouped_gemm flags (this XLA revision)")
for c in ["n2_cudnn", "n2_gg"]:
    t = trace(f"{c}_cuda_gpu_trace.csv")
    big = sorted(set((x[0][:60]) for x in t if x[1] > 100))
    print(c, "n_kernels", len(t), "big kernels:", big)
