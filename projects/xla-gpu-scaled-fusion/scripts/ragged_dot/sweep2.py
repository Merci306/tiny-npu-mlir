"""Force Triton configs on fusion_1 (gate/up) and fusion_2 (down) of the full
module, one at a time, by editing the autotune cache written by round2.sh;
median of 6 iterations.  Run in the work directory: python3 sweep2.py

Entry 2 of at_full.textproto is fusion_1 (its fingerprint equals the one of
rd_uniform_rand's fusion), entry 4 is fusion_2; the other 9 entries belong to
other fusions of the module and are left alone.
"""
import csv, os, re, statistics, subprocess

R = os.environ.get("RUN_HLO_MODULE", os.path.expanduser("~/xla/bazel-bin/xla/tools/run_hlo_module"))
NSYS = os.environ.get("NSYS", "/usr/local/cuda-13.2/bin/nsys")
base = open("at_full.textproto").read()
entries = re.split(r"(?=^entries \{)", base, flags=re.M)
entries = [e for e in entries if e.strip()]
assert len(entries) == 11, len(entries)  # 2 = gate_up (fusion_1), 4 = down (fusion_2)


def setcfg(e, cfg):
    bm, bn, bk, st, wp = cfg
    for k, v in [("block_m", bm), ("block_n", bn), ("block_k", bk), ("num_stages", st), ("num_warps", wp)]:
        e = re.sub(rf"{k}: \d+", f"{k}: {v}", e)
    return e


def run(tag, txt):
    open("sw2.textproto", "w").write(txt)
    env = dict(os.environ, XLA_FLAGS="--xla_gpu_experimental_triton_ragged_dot=true "
               "--xla_load_autotune_cache_from=sw2.textproto --xla_fail_on_autotune_cache_miss=true")
    subprocess.run([NSYS, "profile", "-t", "cuda", "-o", "sw2", "--force-overwrite", "true", R,
                    "--platform=CUDA", "--reference_platform=", "--input_format=hlo", "--iterations=6", "full.hlo"],
                   env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for f in ["sw2_cuda_gpu_trace.csv", "sw2.sqlite"]:
        if os.path.exists(f):
            os.remove(f)
    subprocess.run([NSYS, "stats", "--report", "cuda_gpu_trace", "--format", "csv", "--output", "sw2",
                    "--force-export=true", "sw2.nsys-rep"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rows = [r for r in csv.DictReader(open("sw2_cuda_gpu_trace.csv")) if r.get("Duration (ns)")]
    out = {}
    for k in ["fusion_1", "fusion_2"]:
        v = [float(r["Duration (ns)"]) / 1e3 for r in rows if r["Name"] == k]
        g = [r["GrdX"] for r in rows if r["Name"] == k]
        out[k] = (round(statistics.median(v), 1) if v else None, g[-1] if g else None, len(v))
    ends = [i for i, r in enumerate(rows) if r["Name"].startswith("loop_reduce_fusion")]
    sums = [sum(float(r["Duration (ns)"]) for r in rows[ends[j - 1] + 1:ends[j] + 1]
                if not r["Name"].startswith("[CUDA")) / 1e3 for j in range(1, len(ends))]
    print(tag, out, "iter kernel sums", [round(s, 1) for s in sums], flush=True)


# (block_m, block_n, block_k, num_stages, num_warps)
cfgs = [(32, 256, 32, 2, 4), (64, 128, 64, 3, 4), (16, 128, 64, 3, 4), (32, 128, 64, 3, 4), (16, 64, 64, 4, 4),
        (32, 64, 64, 4, 4), (64, 64, 64, 4, 4), (16, 128, 128, 3, 4), (64, 128, 32, 4, 4)]
run("autotuned", base)
for idx in [2, 4]:
    for c in cfgs:
        e = list(entries)
        e[idx] = setcfg(e[idx], c)
        run(f"entry{idx}={c}", "".join(e))
print("SW2DONE")
