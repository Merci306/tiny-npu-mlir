"""Measured hardware ceilings (the denominators of every "% of peak").

* Compute: dense bf16 GEMM (f32 accumulation) through XLA -> cuBLAS(Lt) on a
  few large square-ish shapes; the best median TFLOP/s is the ceiling.
* Memory: a streaming elementwise op (``x + 1``: read + write) and a full
  reduction (``sum(x)``: read only) over 1 GiB buffers; the best median GB/s
  is the ceiling.

Spec-sheet numbers are deliberately not used.  Usage::

    python profiling/peak_bench.py --out results/peak_sm120.json
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from profiling import bench_util  # noqa: E402

GEMM_SIZES = [(4096, 4096, 4096), (8192, 8192, 8192), (16384, 8192, 8192),
              (8192, 8192, 16384)]


def gemm_peak(reps):
  rows = []
  for (m, n, k) in GEMM_SIZES:
    keys = jax.random.split(jax.random.PRNGKey(m + n + k), 4)
    pool = [(jax.random.normal(keys[2 * i], (m, k), jnp.bfloat16),
             jax.random.normal(keys[2 * i + 1], (k, n), jnp.bfloat16))
            for i in range(2)]
    step = jax.jit(lambda pool: [jnp.dot(a, b) for a, b in pool])
    st = bench_util.measure_quiet(step, pool, reps=reps)
    st.update(m=m, n=n, k=k, tflops=2.0 * m * n * k / st["median_s"] / 1e12)
    print(f"gemm {m}x{n}x{k}: {st['tflops']:.1f} TFLOP/s "
          f"(spread {st['spread']:.3f})", flush=True)
    rows.append(st)
    del pool
  return rows


def _pallas_stream_read(x, *, block=8192, per_program=64, warps=8, stages=4):
  """Read-only streaming kernel (Pallas Triton): each program sums a chunk."""
  from jax import lax
  from jax import pallas as pl
  from jax.experimental.pallas import triton as plt
  n = x.shape[0]
  chunk = block * per_program
  assert n % chunk == 0

  def kernel(x_ref, o_ref):
    base = pl.program_id(0) * chunk

    def body(i, acc):
      off = pl.multiple_of(base + i * block, block)
      return acc + plt.load(x_ref.at[pl.ds(off, block)]).astype(jnp.float32)

    acc = lax.fori_loop(0, per_program, body, jnp.zeros((block,), jnp.float32))
    o_ref[pl.program_id(0)] = jnp.sum(acc)

  return pl.pallas_call(
      kernel, out_shape=jax.ShapeDtypeStruct((n // chunk,), jnp.float32),
      grid=(n // chunk,),
      compiler_params=plt.CompilerParams(num_warps=warps, num_stages=stages),
  )(x)


def _pallas_stream_copy(x, *, block=8192, warps=8):
  from jax import pallas as pl
  from jax.experimental.pallas import triton as plt
  n = x.shape[0]

  def kernel(x_ref, o_ref):
    o_ref[...] = x_ref[...] + jnp.bfloat16(1)

  return pl.pallas_call(
      kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      grid=(n // block,),
      in_specs=[pl.BlockSpec((block,), lambda i: (i,))],
      out_specs=pl.BlockSpec((block,), lambda i: (i,)),
      compiler_params=plt.CompilerParams(num_warps=warps, num_stages=1),
  )(x)


def bandwidth_peak(reps, gib=1.0):
  n = int(gib * 2**30) // 2
  pool = [jnp.full((n,), i + 1, jnp.bfloat16) for i in range(2)]
  rows = []
  for name, fn, bytes_per in [
      ("xla_copy_x_plus_1", lambda x: x + jnp.bfloat16(1), 2 * 2 * n),
      ("xla_reduce_sum", lambda x: jnp.sum(x, dtype=jnp.float32), 2 * n),
      ("pallas_stream_read", _pallas_stream_read, 2 * n),
      ("pallas_stream_copy", _pallas_stream_copy, 2 * 2 * n),
  ]:
    step = jax.jit(lambda pool, fn=fn: [fn(x) for x in pool])
    st = bench_util.measure_quiet(step, pool, reps=reps)
    st.update(op=name, bytes=bytes_per,
              gbps=bytes_per / st["median_s"] / 1e9)
    print(f"{name}: {st['gbps']:.0f} GB/s (spread {st['spread']:.3f})",
          flush=True)
    rows.append(st)
  return rows


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", required=True)
  ap.add_argument("--reps", type=int, default=20)
  args = ap.parse_args()
  before = bench_util.gpu_snapshot()
  bench_util.gpu_warmup()
  gemm = gemm_peak(args.reps)
  bw = bandwidth_peak(args.reps)
  after = bench_util.gpu_snapshot()
  peak_tflops = max(r["tflops"] for r in gemm)
  peak_gbps = max(r["gbps"] for r in bw)
  bench_util.write_json(args.out, {
      "env": bench_util.environment(),
      "gpu_before": before, "gpu_after": after,
      "gemm": gemm, "bandwidth": bw,
      "peak_bf16_tflops": peak_tflops, "peak_gbps": peak_gbps,
  })
  print(f"PEAK: {peak_tflops:.1f} TFLOP/s bf16, {peak_gbps:.0f} GB/s")


if __name__ == "__main__":
  main()
