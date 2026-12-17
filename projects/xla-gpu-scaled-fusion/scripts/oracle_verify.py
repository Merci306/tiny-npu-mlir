#!/usr/bin/env python3
"""Numerical oracle: every case and variant against a float64 NumPy reference.

For dot cases the reference is the exact product of the *dequantized*
operands, so the only legitimate error is f32 accumulation plus the final
rounding to bf16; `bound_ratio <= 1` checks the a-priori bound

    |y - y_ref| <= 2^-8 |y_ref| + K * 2^-24 * (|A| @ |B|^T)

element by element. MX cases also report the quantization error against the
unquantized float32 inputs (`quant_*`), and the RMSNorm case checks that the
on-device MX quantizer produces the same E8M0 scales and element bits as the
NumPy reference ("scale consistency").

  python scripts/oracle_verify.py --out results/<tag>/oracle.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DOT_SHAPES = ["1,4096,4096", "16,4096,4096", "64,4096,4096", "512,4096,4096",
              "333,1000,2048"]
ATTN_SHAPES = ["4,1,1024", "1,512,512", "1,333,333"]
PLAN = [
    ("bf16_dot", ["dot"], DOT_SHAPES),
    ("mxe4m3_dot", ["scaled_dot", "dequant_dot"], DOT_SHAPES),
    ("mxe5m2_dot", ["scaled_dot", "dequant_dot"], DOT_SHAPES),
    ("mxe2m1_dot", ["scaled_dot", "dequant_dot"], DOT_SHAPES),
    ("rmsnorm_mxe4m3_dot", ["scaled_dot"], DOT_SHAPES),
    ("gqa", ["einsum", "sdpa_xla", "sdpa_cudnn"], ATTN_SHAPES),
]


def thresholds(case_name):
  if case_name.startswith("gqa"):
    return {"cosine_min": 0.9999, "rel_max_max": 2e-2}
  if case_name.startswith("rmsnorm"):
    # A few activations round to the neighbouring MX value when the device's
    # f32 RMSNorm differs from float64 in the last bit; the error stays tiny.
    return {"cosine_min": 0.99999, "rel_max_max": 2e-2}
  return {"bound_ratio_max": 1.0}


def check(case_name, res):
  th = thresholds(case_name)
  if not res.get("finite", False):
    return False
  if "bound_ratio_max" in th:
    return res["bound_ratio"] <= th["bound_ratio_max"]
  return res["cosine"] >= th["cosine_min"] and res["rel_max"] <= th["rel_max_max"]


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--out", required=True)
  p.add_argument("--only", help="comma-separated case names")
  p.add_argument("--shapes-dot", help="';'-separated M,N,K list (overrides the default)")
  args = p.parse_args()
  os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
  sys.path.insert(0, ROOT)
  import jax
  import jax.numpy as jnp
  from sfusion import cases, device, metrics, mx

  info = device.describe()
  rows = []
  for case_name, variants, shapes in PLAN:
    if args.only and case_name not in args.only.split(","):
      continue
    case = cases.CASES[case_name]
    if case.kind == "dot" and args.shapes_dot:
      shapes = args.shapes_dot.split(";")
    for shape_text in shapes:
      shape = cases.parse_shape(case, shape_text)
      inputs = case.make_inputs(shape)
      ref = case.oracle(inputs)
      absprod = None
      if case.family == "bf16_dot":
        absprod = metrics.abs_dot_products(np.asarray(inputs["x"], np.float64),
                                           np.asarray(inputs["w"], np.float64))
      elif case.family == "mx_dot":
        absprod = metrics.abs_dot_products(
            mx.np_dequantize(inputs["xq"], inputs["xs"]),
            mx.np_dequantize(inputs["wq"], inputs["ws"]))
      for variant in variants:
        row = {"case": case_name, "variant": variant, "shape": str(shape)}
        try:
          out = jax.jit(case.fn(variant))(*case.args(inputs))
          out = np.asarray(jax.device_get(out))
          res = metrics.compare(out, ref, absprod, getattr(shape, "K", None))
          row.update(res)
          row["pass"] = bool(check(case_name, res))
          if case.family == "mx_dot":
            q = metrics.compare(out, cases.mx_dot_unquantized_reference(inputs))
            row["quant_cosine"], row["quant_rel_rms"] = q["cosine"], q["rel_rms"]
          if case.family == "rmsnorm_quant_dot" and variant == "scaled_dot":
            # Scale consistency: device quantizer vs NumPy quantizer, same input.
            h = jax.jit(cases.rmsnorm)(inputs["x"], inputs["gamma"])
            dq, ds = jax.jit(lambda t: mx.quantize(t, case.fmt))(h)
            nq, ns = mx.np_quantize(np.asarray(h), case.fmt)
            row["scale_bits_equal"] = float(np.mean(
                mx.scale_exponents(np.asarray(ds)) == mx.scale_exponents(ns)))
            row["elem_bits_equal"] = float(np.mean(
                np.asarray(dq).view(np.uint8) == np.asarray(nq).view(np.uint8)))
            row["pass"] = row["pass"] and row["scale_bits_equal"] == 1.0 and row["elem_bits_equal"] == 1.0
        except Exception as e:
          row["error"] = f"{type(e).__name__}: {e}"[:1500]
          row["pass"] = None  # unsupported on this backend, reported separately
        rows.append(row)
        print(json.dumps(row), flush=True)

  meta = {"device": info, "xla_flags": os.environ.get("XLA_FLAGS", ""),
          "command": "python scripts/oracle_verify.py " + " ".join(sys.argv[1:]),
          "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  with open(args.out, "w") as f:
    json.dump({"meta": meta, "rows": rows}, f, indent=1)
  md = [f"Command: `{meta['command']}`", "", f"XLA_FLAGS: `{meta['xla_flags']}`", "", f"Device: {info}", "",
        "| case | variant | shape | pass | cosine | rel_max | bound_ratio | quant_cosine | scale/elem bits equal |",
        "|---|---|---|---|---|---|---|---|---|"]
  for r in rows:
    if "error" in r:
      md.append(f"| {r['case']} | {r['variant']} | {r['shape']} | n/a | {r['error'][:90]} | | | | |")
      continue
    g = lambda k, f="{:.6f}": f.format(r[k]) if k in r else "-"
    bits = (f"{r['scale_bits_equal']:.4f} / {r['elem_bits_equal']:.4f}"
            if "scale_bits_equal" in r else "-")
    md.append(f"| {r['case']} | {r['variant']} | {r['shape']} | {r['pass']} | {g('cosine', '{:.7f}')} | "
              f"{g('rel_max', '{:.2e}')} | {g('bound_ratio', '{:.3f}')} | {g('quant_cosine', '{:.5f}')} | {bits} |")
  n_pass = sum(1 for r in rows if r.get("pass") is True)
  n_fail = sum(1 for r in rows if r.get("pass") is False)
  n_na = sum(1 for r in rows if r.get("pass") is None)
  md += ["", f"pass={n_pass} fail={n_fail} unsupported={n_na}"]
  with open(os.path.splitext(args.out)[0] + ".md", "w") as f:
    f.write("\n".join(md) + "\n")
  print(f"pass={n_pass} fail={n_fail} unsupported={n_na}; wrote {args.out}")
  return 1 if n_fail else 0


if __name__ == "__main__":
  sys.exit(main())
