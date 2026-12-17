"""Cost of building the visit schedule on the device (decode-size problems).

Compares the shipped ``make_schedule`` (compare+reduce) against the same
function using ``jnp.searchsorted``'s default ``method="scan"``, which XLA
lowers to a while loop.  Also counts kernels (fusions/thunks) in the
optimized HLO.

    python profiling/schedule_overhead.py --out results/schedule_overhead_sm120.json
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from kernels import common  # noqa: E402
from profiling import bench_util  # noqa: E402


def schedule_scan(group_sizes, m, tm):
  """make_schedule with jnp.searchsorted(method="scan") (the old version)."""
  e = group_sizes.shape[0]
  offsets = common.make_offsets(group_sizes, m)
  starts, ends = offsets[:-1], offsets[1:]
  sizes = ends - starts
  first = starts // tm
  last = jnp.maximum(ends - 1, 0) // tm
  counts = jnp.where(sizes > 0, last - first + 1, 0).astype(jnp.int32)
  csum = jnp.cumsum(counts)
  n_visits = csum[-1]
  v = jnp.arange(common.max_visits(m, tm, e), dtype=jnp.int32)
  gid = jnp.searchsorted(csum, v, side="right").astype(jnp.int32)
  gid_c = jnp.minimum(gid, e)
  mt = first[gid_c] + (v - (csum[gid_c] - counts[gid_c]))
  valid = v < n_visits
  return (offsets, jnp.where(valid, gid_c, e + 1),
          jnp.where(valid, mt, mt[jnp.maximum(n_visits - 1, 0)]),
          n_visits.reshape((1,)))


def count_ops(text):
  ops = {}
  for line in text.splitlines():
    s = line.strip()
    for op in ("fusion(", "while(", "custom-call(", "sort("):
      if " " + op in s and "ENTRY" not in s:
        ops[op[:-1]] = ops.get(op[:-1], 0) + 1
  return ops


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", required=True)
  args = ap.parse_args()
  rows = []
  for m, tm, e in [(8, 16, 64), (64, 16, 64), (512, 16, 64), (32768, 32, 64)]:
    pool = [(jnp.asarray(common.make_group_sizes(m, e, "uniform", seed=i)),)
            for i in range(16)]
    for name, fn in [("compare_reduce", common.make_schedule),
                     ("searchsorted_scan", schedule_scan)]:
      step = jax.jit(lambda pool, fn=fn: [fn(g, m, tm) for (g,) in pool])
      st = bench_util.measure_quiet(step, pool, reps=30)
      one = jax.jit(fn, static_argnums=(1, 2)).lower(pool[0][0], m, tm)
      st.update(variant=name, M=m, tm=tm, E=e,
                hlo_ops=count_ops(one.compile().as_text()))
      rows.append(st)
      print(f"M={m:6d} {name:18s} {st['median_s'] * 1e6:8.1f} us/call "
            f"(spread {st['spread']:.3f}) ops={st['hlo_ops']}", flush=True)
  bench_util.write_json(args.out, {"env": bench_util.environment(),
                                   "gpu": bench_util.gpu_snapshot(),
                                   "rows": rows})


if __name__ == "__main__":
  main()
