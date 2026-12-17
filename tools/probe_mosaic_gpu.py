"""Probe: do JAX's own Pallas Mosaic GPU (``plgpu``) kernels run on this GPU?

Mosaic GPU kernels are written against Hopper/Blackwell-datacenter features
(TMA, wgmma on sm_90a, tcgen05 on sm_100a).  Instead of trusting a spec
sheet, this script runs the two reference matmuls that ship with JAX
(``jax.experimental.pallas.ops.gpu.hopper_matmul_mgpu`` and
``blackwell_matmul_mgpu``) on the current GPU, each in its own subprocess
(a ptxas failure aborts the process), and records the first compiler errors.

Those example modules import ``jax._src.test_util``, which needs ``absl-py``;
it is not a dependency of this repo, so install it anywhere on PYTHONPATH
(e.g. ``pip install --target /some/dir absl-py``).

    PYTHONPATH=/some/dir python tools/probe_mosaic_gpu.py \
        --out results/mosaic_gpu_probe_sm120.json
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

PROBES = {
    "hopper_matmul_mgpu (wgmma, sm_90a)": "hopper",
    "blackwell_matmul_mgpu (tcgen05, sm_100a)": "blackwell",
}
M = N = K = 512


def run_one(which: str) -> None:
  import jax
  import jax.numpy as jnp
  a = jax.random.uniform(jax.random.key(0), (M, K), jnp.float16)
  b = jax.random.uniform(jax.random.key(1), (K, N), jnp.float16)
  if which == "hopper":
    from jax.experimental.pallas.ops.gpu import hopper_matmul_mgpu as h
    cfg = h.TuningConfig(tile_m=128, tile_n=64, tile_k=64,
                         max_concurrent_steps=2)
    out = h.matmul(a, b, None, cfg)
  else:
    from jax.experimental.pallas.ops.gpu import blackwell_matmul_mgpu as bw
    cfg = bw.TuningConfig(tile_m=128, tile_n=128, tile_k=64,
                          max_concurrent_steps=2, collective=False)
    out = bw.matmul_kernel(a, b, cfg)
  ref = a.astype(jnp.float32) @ b.astype(jnp.float32)
  err = float(jnp.max(jnp.abs(out.astype(jnp.float32) - ref)))
  print(f"PROBE_OK max_abs_err={err}")


_KEEP = re.compile(r"error|Error|not supported|cannot be compiled|PROBE_OK")


def _sanitize(line: str) -> str:
  line = re.sub(r"/tmp/\S+", "<tmpfile>", line)
  line = re.sub(r'loc\("[^"]*"', 'loc("<file>"', line)
  line = re.sub(r"/(home|data)/[^\s\"']*", "<path>", line)
  return line.strip()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out")
  ap.add_argument("--one", choices=sorted(set(PROBES.values())))
  args = ap.parse_args()
  if args.one:
    run_one(args.one)
    return
  from profiling import bench_util
  res = {"env": bench_util.environment(), "probes": {}}
  for name, which in PROBES.items():
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--one",
                        which], capture_output=True, text=True, timeout=900)
    lines = [_sanitize(l) for l in (p.stdout + p.stderr).splitlines()
             if _KEEP.search(l) and "Warning" not in l]
    uniq = list(dict.fromkeys(lines))
    ok = p.returncode == 0 and any("PROBE_OK" in l for l in lines)
    res["probes"][name] = {"ran": ok, "returncode": p.returncode,
                           "first_errors": uniq[:12]}
    print(f"{name}: {'ran' if ok else 'FAILED'}")
    for l in uniq[:4]:
      print("   ", l[:240])
  bench_util.write_json(args.out, res)


if __name__ == "__main__":
  main()
