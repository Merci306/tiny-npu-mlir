#!/usr/bin/env python3
"""What XLA turns each case into on the current device.

For every (case, variant, shape) this compiles the jitted function and records
the kernel-launching ops of the optimized HLO (fusion kind, Triton tile config,
what each fusion contains, custom-call targets) and, on CUDA, the tensor-core
and low-precision convert instructions of the generated PTX.

  python scripts/fusion_report.py --out results/<tag>/fusion_default.json
  python scripts/fusion_report.py --label triton_gemm_off \
      --xla-flags=--xla_gpu_enable_triton_gemm=false --out ...
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DOT_SHAPES = ["1,4096,4096", "64,4096,4096", "4096,4096,4096"]
ATTN_SHAPES = ["8,1,4096", "1,2048,2048"]
PLAN = [
    ("bf16_dot", "dot", DOT_SHAPES),
    ("mxe4m3_dot", "scaled_dot", DOT_SHAPES),
    ("mxe4m3_dot", "dequant_dot", DOT_SHAPES),
    ("mxe5m2_dot", "scaled_dot", DOT_SHAPES),
    ("mxe2m1_dot", "scaled_dot", DOT_SHAPES),
    ("mxe2m1_dot", "dequant_dot", DOT_SHAPES),
    ("rmsnorm_mxe4m3_dot", "scaled_dot", DOT_SHAPES),
    ("gqa", "einsum", ATTN_SHAPES),
    ("gqa", "sdpa_xla", ATTN_SHAPES),
    ("gqa", "sdpa_cudnn", ATTN_SHAPES),
]


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--out", required=True)
  p.add_argument("--label", default="default")
  p.add_argument("--xla-flags", default="")
  p.add_argument("--only", help="comma-separated case names")
  args = p.parse_args()

  dump_dir = tempfile.mkdtemp(prefix="sfusion_dump_")
  os.environ["XLA_FLAGS"] = " ".join(
      [os.environ.get("XLA_FLAGS", ""), args.xla_flags,
       # PTX is written only if --xla_dump_emitter_re matches "ptx"
       # (gpu_compiler.cc, DumpingEnabledForEmitter(asm_extension, ...)).
       f"--xla_dump_to={dump_dir}", "--xla_dump_hlo_as_text", "--xla_dump_emitter_re=ptx"]).strip()
  os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
  sys.path.insert(0, ROOT)
  import jax
  from sfusion import cases, device, hlo_tools, ptx_tools

  info = device.describe()
  rows = []
  for case_name, variant, shapes in PLAN:
    if args.only and case_name not in args.only.split(","):
      continue
    case = cases.CASES[case_name]
    fn = jax.jit(case.fn(variant))
    for shape_text in shapes:
      shape = cases.parse_shape(case, shape_text)
      row = {"case": case_name, "variant": variant, "shape": str(shape)}
      before = set(glob.glob(os.path.join(dump_dir, "*.ptx")))
      try:
        a = case.args(case.make_inputs(shape))
        compiled = fn.lower(*a).compile()
        jax.block_until_ready(compiled(*a))
        hlo = compiled.as_text()
        row["kernel_ops"] = hlo_tools.kernel_ops(hlo)
        row["kernels"] = [hlo_tools.describe(o) for o in row["kernel_ops"]]
        row["scaled_dot_in_optimized_hlo"] = hlo_tools.has_opcode_anywhere(hlo, "scaled-dot")
        new_ptx = sorted(set(glob.glob(os.path.join(dump_dir, "*.ptx"))) - before)
        if new_ptx:
          ptx = "\n".join(open(f).read() for f in new_ptx)
          row["ptx_target"] = ptx_tools.ptx_target(ptx)
          row["ptx_mma"] = ptx_tools.mma_histogram(ptx)
          row["ptx_lowp_cvt"] = ptx_tools.lowp_cvt_histogram(ptx)
      except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"[:1500]
      rows.append(row)
      print(json.dumps({k: row.get(k) for k in ("case", "variant", "shape", "kernels", "ptx_mma", "error")}),
            flush=True)

  meta = {"device": info, "label": args.label, "xla_flags_extra": args.xla_flags,
          "command": "python scripts/fusion_report.py " + " ".join(sys.argv[1:]),
          "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  with open(args.out, "w") as f:
    json.dump({"meta": meta, "rows": rows}, f, indent=1)
  md = [f"Command: `{meta['command']}`", "", f"Device: {info}", "",
        "| case | variant | shape | kernels (optimized HLO, entry computation) | PTX tensor-core ops |",
        "|---|---|---|---|---|"]
  for r in rows:
    if "error" in r:
      md.append(f"| {r['case']} | {r['variant']} | {r['shape']} | ERROR: {r['error'][:120]} | |")
      continue
    mma = ", ".join(f"{k} x{v}" for k, v in sorted(r.get("ptx_mma", {}).items())) or "-"
    md.append(f"| {r['case']} | {r['variant']} | {r['shape']} | {'<br>'.join(r['kernels'])} | {mma} |")
  with open(os.path.splitext(args.out)[0] + ".md", "w") as f:
    f.write("\n".join(md) + "\n")
  shutil.rmtree(dump_dir, ignore_errors=True)
  print("wrote", args.out)


if __name__ == "__main__":
  main()
