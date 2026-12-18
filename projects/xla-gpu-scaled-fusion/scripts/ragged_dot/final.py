"""Best forced configs on the full module: timing (6 iterations) and correctness
(corr.hlo with the same configs, compared with the dense path's corr_dense.txt from run.sh)."""
import os, re, subprocess, csv, statistics, math

R = os.environ.get("RUN_HLO_MODULE", os.path.expanduser("~/xla/bazel-bin/xla/tools/run_hlo_module"))
NSYS = os.environ.get("NSYS", "/usr/local/cuda-13.2/bin/nsys")
GU, DN = (16, 128, 128, 3, 4), (16, 128, 64, 3, 4)


def setcfg(e, cfg):
    for k, v in zip(["block_m", "block_n", "block_k", "num_stages", "num_warps"], cfg):
        e = re.sub(rf"{k}: \d+", f"{k}: {v}", e)
    return e


def patch(src, dst):
    es = [e for e in re.split(r"(?=^entries \{)", open(src).read(), flags=re.M) if e.strip()]
    out = []
    for e in es:
        if "TRITON" in e and "block_n: 256" in e and "block_m: 32" in e:
            # gate/up vs down: the gate/up fusion has the same fingerprint as rd_uniform_rand's
            fp = re.search(r'hlo_fingerprint: "(\w+)"', e).group(1)
            e = setcfg(e, GU if fp == GU_FP else DN)
        out.append(e)
    open(dst, "w").write("".join(out))


GU_FP = re.search(r'hlo_fingerprint: "(\w+)"', open("at_rd_uniform_rand.textproto").read()).group(1)
patch("at_full.textproto", "best_full.textproto")
print(open("best_full.textproto").read().count("block_m: 16"), "entries patched")

flags = ("--xla_gpu_experimental_triton_ragged_dot=true --xla_load_autotune_cache_from=best_full.textproto "
         "--xla_fail_on_autotune_cache_miss=true")
env = dict(os.environ, XLA_FLAGS=flags)
subprocess.run([NSYS, "profile", "-t", "cuda", "-o", "best", "--force-overwrite", "true", R, "--platform=CUDA",
                "--reference_platform=", "--input_format=hlo", "--iterations=6", "full.hlo"],
               env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for f in ["best_cuda_gpu_trace.csv", "best.sqlite"]:
    if os.path.exists(f):
        os.remove(f)
subprocess.run([NSYS, "stats", "--report", "cuda_gpu_trace", "--format", "csv", "--output", "best",
                "--force-export=true", "best.nsys-rep"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
rows = [r for r in csv.DictReader(open("best_cuda_gpu_trace.csv")) if r.get("Duration (ns)")]
for k in ["fusion_1", "fusion_2"]:
    v = [float(r["Duration (ns)"]) / 1e3 for r in rows if r["Name"] == k]
    print(k, [round(x, 1) for x in v], "grid", [r["GrdX"] for r in rows if r["Name"] == k][-1])
ends = [i for i, r in enumerate(rows) if r["Name"].startswith("loop_reduce_fusion")]
print("iter kernel sums", [round(sum(float(r["Duration (ns)"]) for r in rows[ends[j-1]+1:ends[j]+1]
                                     if not r["Name"].startswith("[CUDA")) / 1e3, 1) for j in range(1, len(ends))])

# Correctness: autotune corr.hlo, force the same configs in its cache, compare with the dense output
env2 = dict(os.environ, XLA_FLAGS="--xla_gpu_experimental_triton_ragged_dot=true --xla_dump_autotune_cache_to=at_corr.textproto")
subprocess.run([R, "--platform=CUDA", "--reference_platform=", "--input_format=hlo", "corr.hlo"], env=env2,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
patch("at_corr.textproto", "best_corr.textproto")
print(open("best_corr.textproto").read().count("block_m: 16"), "corr entries patched")
env3 = dict(os.environ, XLA_FLAGS="--xla_gpu_experimental_triton_ragged_dot=true --xla_load_autotune_cache_from=best_corr.textproto --xla_fail_on_autotune_cache_miss=true")
with open("corr_best.txt", "w") as fo:
    subprocess.run([R, "--platform=CUDA", "--reference_platform=", "--input_format=hlo", "--print_literals", "corr.hlo"],
                   env=env3, stdout=fo, stderr=subprocess.DEVNULL)


def lit(fn):
    txt = open(fn).read()
    i = txt.find("bf16[512,2048]")
    return [float(v) for v in re.findall(r"-?\d+\.?\d*(?:e[-+]?\d+)?", txt[txt.find("{", i):])]


a, b = lit("corr_best.txt"), lit("corr_dense.txt")
d = [abs(x - y) for x, y in zip(a, b)]
cos = sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
print("best-config vs dense: n", len(a), "max_abs", max(d), "cos", round(cos, 8))
