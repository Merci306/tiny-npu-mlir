"""Compare the bf16[512,2048] outputs that run.sh printed for corr.hlo with the
Triton ragged dot (corr_triton.txt) and with the default dense path
(corr_dense.txt).  Output: results/cuda_sm120/ragged_dot/correctness_triton_vs_dense.txt
"""
import math, re, sys


def lit(fn):
    txt = open(fn).read()
    i = txt.find("bf16[512,2048]")
    vals = re.findall(r"-?\d+\.?\d*(?:e[-+]?\d+)?|-?inf|nan", txt[txt.find("{", i):])
    return [float(v) for v in vals]


fa, fb = (sys.argv[1:3] if len(sys.argv) > 2 else ("corr_triton.txt", "corr_dense.txt"))
a, b = lit(fa), lit(fb)
print("n", len(a), len(b))
d = [abs(x - y) for x, y in zip(a, b)]
dot = sum(x * y for x, y in zip(a, b)); na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(y * y for y in b))
ref = max(abs(y) for y in b)
print(f"max_abs={max(d):.6g} mean_abs={sum(d)/len(d):.3g} ref_absmax={ref:.4g} cos={dot/na/nb:.8f} exact_eq={sum(1 for x in d if x==0)/len(d):.4f}")
print("nan/inf:", sum(1 for x in a if x != x or abs(x) == float('inf')))
