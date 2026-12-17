#!/usr/bin/env python3
"""Time the Triton scaled-dot fusion under configs outside XLA's search space.

XLA's autotuner offers a scaled dot only block_m in {128, 256},
block_n in {16..256}, block_k in {128, 256}, num_stages = 1, num_warps = 4
(GetSupportedConfigsForScaledDot, xla/backends/gpu/core/autotuner/triton.cc
at openxla/xla@88251cf; the same code is in jaxlib 0.12.1). This script forces
one config at a time with --xla_gpu_override_triton_configs_file (and no
cuBLAS fallback) and records the GPU time, so the cost of the fixed search
space can be measured without patching XLA.

  python scripts/scaled_dot_config_sweep.py --out results/<tag>/scaled_dot_config_sweep.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (block_m, block_n, block_k, num_stages, num_warps). The first two are what
# the autotuner picked on sm_120 for M=1..64 and M=4096 (fusion_default.md).
CONFIGS = [
    (128, 16, 256, 1, 4),
    (128, 64, 256, 1, 4),
    (128, 16, 256, 3, 4),
    (16, 64, 256, 3, 4),
    (16, 128, 256, 3, 4),
    (32, 64, 256, 3, 4),
    (16, 64, 128, 4, 4),
    (64, 64, 256, 2, 4),
    (128, 128, 256, 3, 8),
]
CASES = ["mxe4m3_dot", "mxe2m1_dot"]
SHAPES = ["1,4096,4096", "16,4096,4096", "64,4096,4096", "4096,4096,4096"]


def config_text(c):
  bm, bn, bk, stages, warps = c
  return (f"config {{ block_m: {bm} block_n: {bn} block_k: {bk} "
          f"num_stages: {stages} num_warps: {warps} num_ctas: 1 }}\n")


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--out", required=True)
  p.add_argument("--iters", type=int, default=30)
  args = p.parse_args()

  records, device_info = [], {}
  with tempfile.TemporaryDirectory() as d:
    for c in CONFIGS:
      path = os.path.join(d, "cfg_{}x{}x{}_s{}_w{}.txtpb".format(*c))
      with open(path, "w") as f:
        f.write(config_text(c))
      flags = f"--xla_gpu_override_triton_configs_file={path} --xla_gpu_cublas_fallback=false"
      for case in CASES:
        env = dict(os.environ)
        env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " " + flags).strip()
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        cmd = [sys.executable, "-m", "sfusion.bench_worker", "--case", case,
               "--variant", "scaled_dot", "--shapes", ";".join(SHAPES),
               "--iters", str(args.iters), "--repeats", "3"]
        proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        got = 0
        for line in proc.stdout.splitlines():
          if line.startswith("DEVICE "):
            device_info = json.loads(line[7:])
          if line.startswith("RESULT "):
            r = json.loads(line[7:])
            r["config"] = dict(zip(("block_m", "block_n", "block_k", "num_stages", "num_warps"), c))
            records.append(r)
            got += 1
        if not got:
          records.append({"case": case, "config": dict(zip(("block_m", "block_n", "block_k",
                                                              "num_stages", "num_warps"), c)),
                          "error": f"worker exit {proc.returncode}", "stderr": proc.stderr[-3000:]})
        print(f"{c} {case}: {got} records", flush=True)

  meta = {"device": device_info, "command": "python scripts/scaled_dot_config_sweep.py " + " ".join(sys.argv[1:]),
          "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  with open(args.out, "w") as f:
    json.dump({"meta": meta, "records": records}, f, indent=1)

  md = [f"Command: `{meta['command']}`", "", f"Device: {device_info}", "",
        "GPU time per call (us), median [p10, p90]; one forced config per row "
        "(`--xla_gpu_override_triton_configs_file`, `--xla_gpu_cublas_fallback=false`).", "",
        "| case | config (bm,bn,bk,stages,warps) | " + " | ".join(f"M={s.split(',')[0]}" for s in SHAPES) + " |",
        "|---|---|" + "---|" * len(SHAPES)]
  for c in CONFIGS:
    for case in CASES:
      cells = []
      for s in SHAPES:
        r = next((r for r in records if r.get("case") == case and r.get("shape_tuple") == s
                  and tuple(r.get("config", {}).values()) == c), None)
        if r is None or "busy_us" not in r:
          err = (r or {}).get("error", "missing")
          cells.append("fail: " + err.split(":")[0][:30])
        else:
          b = r["busy_us"]
          cells.append(f"{b['median']:.1f} [{b['p10']:.1f}, {b['p90']:.1f}]"
                       + ("" if (r.get("idle_wait") or {}).get("idle", True) else " BUSY"))
      md.append(f"| {case} | {c} | " + " | ".join(cells) + " |")
  with open(os.path.splitext(args.out)[0] + ".md", "w") as f:
    f.write("\n".join(md) + "\n")
  print("wrote", args.out)


if __name__ == "__main__":
  main()
