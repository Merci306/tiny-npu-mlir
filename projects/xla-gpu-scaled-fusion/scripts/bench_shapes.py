#!/usr/bin/env python3
"""Sweep decode/prefill shapes over several compiler configurations ("modes").

Each mode is (case, variant, extra XLA flags) and runs in its own process
(sfusion.bench_worker) because XLA_FLAGS is read once per process.

  python scripts/bench_shapes.py --suite dot --out results/<tag>/bench_dot.json

GPU time is the per-call sum of kernel durations from a CUPTI trace (median
and p10/p90 over --iters calls); wall time includes dispatch.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRITON_OFF = "--xla_gpu_enable_triton_gemm=false"
TRITON_SCALED_DOT_OFF = "--xla_gpu_experimental_scaled_dot_with_triton=false"
SUBCHANNEL_ON = "--xla_gpu_experimental_enable_subchannel_dequantisation_fusion=true"
CUBLAS_FALLBACK_OFF = "--xla_gpu_cublas_fallback=false"

DEVICE_INFO: dict = {}

DECODE_M = [1, 2, 4, 8, 16, 32, 64]
PREFILL_M = [512, 1024, 2048, 4096]

SUITES = {
    # mode name: (case, variant, extra XLA flags)
    "dot": {
        "bf16.xla": ("bf16_dot", "dot", ""),
        "bf16.cublas": ("bf16_dot", "dot", TRITON_OFF),
        "mxfp8.xla_scaled_dot": ("mxe4m3_dot", "scaled_dot", ""),
        "mxfp8.xla_dequant_dot": ("mxe4m3_dot", "dequant_dot", ""),
        "mxfp8.cublas_unfused": ("mxe4m3_dot", "scaled_dot", TRITON_OFF),
        "mxfp4.xla_scaled_dot": ("mxe2m1_dot", "scaled_dot", ""),
        "mxfp4.xla_dequant_dot": ("mxe2m1_dot", "dequant_dot", ""),
        "mxfp4.cublas_unfused": ("mxe2m1_dot", "scaled_dot", TRITON_OFF),
    },
    "dot_e5m2": {
        "mxfp8e5m2.xla_scaled_dot": ("mxe5m2_dot", "scaled_dot", ""),
        "mxfp8e5m2.xla_dequant_dot": ("mxe5m2_dot", "dequant_dot", ""),
        "mxfp8e5m2.cublas_unfused": ("mxe5m2_dot", "scaled_dot", TRITON_OFF),
    },
    # gemm_fusion.cc only fuses a dequantizing multiply into the GEMM operand
    # when this experimental flag is on (IsInputWorthFusing, kMultiply case).
    "dot_subchannel": {
        "mxfp8.subchannel_fusion": ("mxe4m3_dot", "scaled_dot", SUBCHANNEL_ON),
        "mxfp8.dequant_dot_subchannel_fusion": ("mxe4m3_dot", "dequant_dot", SUBCHANNEL_ON),
        "mxfp4.subchannel_fusion": ("mxe2m1_dot", "scaled_dot", SUBCHANNEL_ON),
    },
    # The autotuner may replace a Triton scaled-dot fusion by "decompose +
    # cuBLAS" (fission); this forces the Triton kernel to measure it alone.
    "dot_triton_only": {
        "mxfp8.triton_only": ("mxe4m3_dot", "scaled_dot", CUBLAS_FALLBACK_OFF),
        "mxfp8e5m2.triton_only": ("mxe5m2_dot", "scaled_dot", CUBLAS_FALLBACK_OFF),
        "mxfp4.triton_only": ("mxe2m1_dot", "scaled_dot", CUBLAS_FALLBACK_OFF),
        "bf16.triton_only": ("bf16_dot", "dot", CUBLAS_FALLBACK_OFF),
    },
    "dot_no_triton_scaled_dot": {
        "mxfp8.no_triton_scaled_dot": ("mxe4m3_dot", "scaled_dot", TRITON_SCALED_DOT_OFF),
        "mxfp4.no_triton_scaled_dot": ("mxe2m1_dot", "scaled_dot", TRITON_SCALED_DOT_OFF),
    },
    "rms": {
        "rms_mxfp8.xla_scaled_dot": ("rmsnorm_mxe4m3_dot", "scaled_dot", ""),
        "rms_mxfp8.cublas_unfused": ("rmsnorm_mxe4m3_dot", "scaled_dot", TRITON_OFF),
        "rms_bf16.xla": ("rmsnorm_mxe4m3_dot", "bf16_dot", ""),
    },
    "attn": {
        "gqa.xla_einsum": ("gqa", "einsum", ""),
        "gqa.cublas_einsum": ("gqa", "einsum", TRITON_OFF),
        "gqa.sdpa_xla": ("gqa", "sdpa_xla", ""),
        "gqa.sdpa_cudnn": ("gqa", "sdpa_cudnn", ""),
    },
}


def default_shapes(suite, n, k, quick):
  if suite == "attn":
    decode = [(b, 1, 4096) for b in ([1, 8] if quick else [1, 8, 32, 64])]
    prefill = [(1, s, s) for s in ([512, 2048] if quick else [512, 1024, 2048, 4096])]
    return [",".join(map(str, t)) for t in decode + prefill]
  ms = [1, 16, 64, 512, 4096] if quick else DECODE_M + PREFILL_M
  return [f"{m},{n},{k}" for m in ms]


def run_mode(mode, case, variant, flags, shapes, args):
  env = dict(os.environ)
  env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " " + flags).strip()
  env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
  cmd = [sys.executable, "-m", "sfusion.bench_worker", "--case", case, "--variant", variant,
         "--shapes", ";".join(shapes), "--iters", str(args.iters),
         "--wall-iters", str(args.wall_iters), "--repeats", str(args.repeats)]
  t0 = time.time()
  proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
  recs = []
  for line in proc.stdout.splitlines():
    if line.startswith("DEVICE "):
      DEVICE_INFO.update(json.loads(line[len("DEVICE "):]))
    if line.startswith("RESULT "):
      r = json.loads(line[len("RESULT "):])
      r["mode"], r["xla_flags_extra"] = mode, flags
      recs.append(r)
  if proc.returncode != 0 or not recs:
    recs.append({"mode": mode, "case": case, "variant": variant, "xla_flags_extra": flags,
                 "error": f"worker exit {proc.returncode}", "stderr": proc.stderr[-4000:]})
  print(f"[{mode}] {len(recs)} records in {time.time() - t0:.0f}s", flush=True)
  return recs


def fmt_us(stat):
  return f"{stat['median']:.1f} [{stat['p10']:.1f}, {stat['p90']:.1f}]"


def gpu_state(r):
  """'idle' if the GPU was idle before the run and no new process appeared."""
  w = r.get("idle_wait")
  if not w:
    return "n/a"
  if w.get("idle") is False:
    return f"BUSY ({w.get('last_util_pct')}%)"
  before = {p.split(",")[0] for p in (r.get("contention_before") or {}).get("other_compute_processes", [])}
  after = {p.split(",")[0] for p in (r.get("contention_after") or {}).get("other_compute_processes", [])}
  if after - before:
    return "new process during run"
  return "idle"


def markdown(records, device_info):
  lines = [f"Device: {device_info}", "",
           "GPU time per call = sum of kernel durations, median [p10, p90] over calls (us). "
           "Inputs rotate through copies totalling >= 512 MiB so weights are not L2-resident.", "",
           "| mode | shape | kernels | GPU us | wall us | GB/s (min bytes) | TFLOP/s | GPU state |",
           "|---|---|---|---|---|---|---|---|"]
  for r in records:
    if "error" in r:
      lines.append(f"| {r['mode']} | {r.get('shape', '-')} | error | {r['error'][:80]} | | | | |")
      continue
    if "busy_us" not in r:
      lines.append(f"| {r['mode']} | {r['shape']} | - | - | {fmt_us(r['wall_us'])} | | | {gpu_state(r)} |")
      continue
    t = r["busy_us"]["median"] * 1e-6
    gbs = r["min_bytes"] / t / 1e9
    tfs = r["flops"] / t / 1e12
    lines.append(f"| {r['mode']} | {r['shape']} | {r['kernels_per_call']} | "
                 f"{fmt_us(r['busy_us'])} | {fmt_us(r['wall_us'])} | {gbs:.0f} | {tfs:.1f} | {gpu_state(r)} |")
  return "\n".join(lines) + "\n"


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--suite", choices=sorted(SUITES), required=True)
  p.add_argument("--modes", help="comma-separated subset of the suite's modes")
  p.add_argument("--shapes", help="';'-separated shapes (M,N,K or B,Sq,Skv)")
  p.add_argument("--N", type=int, default=4096)
  p.add_argument("--K", type=int, default=4096)
  p.add_argument("--quick", action="store_true", help="fewer shapes, for smoke tests")
  p.add_argument("--iters", type=int, default=30)
  p.add_argument("--wall-iters", type=int, default=50)
  p.add_argument("--repeats", type=int, default=7)
  p.add_argument("--out", required=True)
  args = p.parse_args()

  modes = SUITES[args.suite]
  if args.modes:
    modes = {m: modes[m] for m in args.modes.split(",")}
  shapes = args.shapes.split(";") if args.shapes else default_shapes(args.suite, args.N, args.K, args.quick)

  records = []
  for mode, (case, variant, flags) in modes.items():
    records += run_mode(mode, case, variant, flags, shapes, args)

  info = dict(DEVICE_INFO)
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  meta = {"device": info, "suite": args.suite, "argv": sys.argv[1:],
          "command": "python scripts/bench_shapes.py " + " ".join(sys.argv[1:]),
          "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
  with open(args.out, "w") as f:
    json.dump({"meta": meta, "records": records}, f, indent=1)
  with open(os.path.splitext(args.out)[0] + ".md", "w") as f:
    f.write(f"Command: `{meta['command']}`\n\n" + markdown(records, info))
  print("wrote", args.out)


if __name__ == "__main__":
  main()
