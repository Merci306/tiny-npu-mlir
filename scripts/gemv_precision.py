#!/usr/bin/env python3
"""Precision of small bf16 GEMVs that XLA strength-reduces to multiply+reduce.

XLA's GPU pipeline rewrites a vector x matrix dot whose
(M + N) * K < 10,000,000 into an elementwise multiply and a reduction
(DotStrengthReduction, xla/backends/gpu/hlo/transforms/dot_strength_reduction.cc).
The operands are converted to the dot's *output* type before the multiply, so a
bf16 x bf16 -> bf16 GEMV rounds every product to bf16 before the f32
reduction. A bf16-output dot that goes through cuBLAS/Triton instead forms the
products exactly and accumulates in f32.

This script measures, per shape:
  bf16_out      dot_general(..., preferred_element_type=bf16)   (as XLA lowers it)
  f32_out_cast  dot_general(..., preferred_element_type=f32).astype(bf16)
                (products formed in f32: what the GEMM path, and the patch in
                patches/, compute)
against a float64 oracle, plus whether the optimized HLO was strength-reduced,
and the GPU time of both (to show the f32 products cost nothing measurable).

  python scripts/gemv_precision.py --out results/<tag>/gemv_precision.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (M, N, K): Llama-3-8B decode GEMVs at batch 1. (N + 1) * K < 1e7 for the
# first four, so they are strength-reduced; the last two are not.
SHAPES = [(1, 256, 512), (1, 1024, 4096), (1, 2048, 4096), (1, 4096, 2048),
          (1, 4096, 4096), (1, 14336, 4096)]


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--out", required=True)
  p.add_argument("--seeds", type=int, default=3)
  args = p.parse_args()
  os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
  sys.path.insert(0, ROOT)
  import jax
  import jax.numpy as jnp
  from sfusion import cases, device, hlo_tools, metrics, profiling

  def bf16_out(x, w):
    return jax.lax.dot_general(x, w, cases.DOT_DIMS, preferred_element_type=jnp.bfloat16)

  def f32_out_cast(x, w):
    return jax.lax.dot_general(x, w, cases.DOT_DIMS,
                               preferred_element_type=jnp.float32).astype(jnp.bfloat16)

  info = device.describe()
  rows = []
  for m, n, k in SHAPES:
    shape = cases.DotShape(m, n, k)
    for name, f in (("bf16_out", bf16_out), ("f32_out_cast", f32_out_cast)):
      row = {"shape": str(shape), "variant": name, "strength_reduced_by_rule": (m + n) * k < 10_000_000}
      jf = jax.jit(f)
      errs = []
      for seed in range(args.seeds):
        inp = cases.bf16_dot_inputs(shape, seed=seed)
        x64 = np.asarray(inp["x"], np.float64)
        w64 = np.asarray(inp["w"], np.float64)
        out = np.asarray(jf(inp["x"], inp["w"]))
        errs.append(metrics.compare(out, x64 @ w64.T, metrics.abs_dot_products(x64, w64), k))
      row["bound_ratio_max"] = max(e["bound_ratio"] for e in errs)
      row["rel_rms_mean"] = float(np.mean([e["rel_rms"] for e in errs]))
      row["rel_max_max"] = max(e["rel_max"] for e in errs)
      compiled = jf.lower(inp["x"], inp["w"]).compile()
      ops = hlo_tools.kernel_ops(compiled.as_text())
      row["kernels"] = [hlo_tools.describe(o) for o in ops]
      if info["platform"] == "gpu":
        sets = profiling.rotating_copies((inp["x"], inp["w"]))  # weights not L2-resident
        jax.block_until_ready(sets)
        row["idle_wait"] = device.wait_for_idle()
        kp = profiling.kernel_profile(compiled, sets, iters=50)
        if kp and "busy_us" in kp:
          row["gpu_busy_us"] = kp["busy_us"]
          row["input_copies"] = len(sets)
      rows.append(row)
      print(json.dumps(row), flush=True)

  meta = {"device": info, "command": "python scripts/gemv_precision.py " + " ".join(sys.argv[1:]),
          "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  with open(args.out, "w") as f:
    json.dump({"meta": meta, "rows": rows}, f, indent=1)
  md = [f"Command: `{meta['command']}`", "", f"Device: {info}", "",
        "bound_ratio = max over elements of |err| / (2^-8 |y| + K 2^-24 (|x| @ |w|^T)); <= 1 means "
        "consistent with exact products + f32 accumulation + one final bf16 rounding.", "",
        "| shape | variant | (M+N)K < 1e7 | kernels | bound_ratio (max) | rel_rms (mean) | GPU us median [p10,p90] |",
        "|---|---|---|---|---|---|---|"]
  for r in rows:
    t = r.get("gpu_busy_us")
    ts = f"{t['median']:.2f} [{t['p10']:.2f}, {t['p90']:.2f}]" if t else "-"
    md.append(f"| {r['shape']} | {r['variant']} | {r['strength_reduced_by_rule']} | {', '.join(r['kernels'])} | "
              f"{r['bound_ratio_max']:.2f} | {r['rel_rms_mean']:.2e} | {ts} |")
  with open(os.path.splitext(args.out)[0] + ".md", "w") as f:
    f.write("\n".join(md) + "\n")
  print("wrote", args.out)


if __name__ == "__main__":
  main()
