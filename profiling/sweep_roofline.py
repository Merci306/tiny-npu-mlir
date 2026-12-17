"""Decode -> prefill sweep of every GMM version and the XLA baselines.

Problem (default): OLMoE-like expert MLP up-projection, E=64 experts,
K=2048, N=2048, bf16 in / bf16 out, f32 accumulation; ``M = top_k * tokens``
routed rows (top_k = 8), tokens = 1 .. 4096.

Suites (``--suite``):

* ``main``     M sweep, uniform routing: v1, v2, v3, v3 (kernel only, schedule
               precomputed), v4 (fused bias+SiLU) vs v3 + XLA epilogue, and the
               baselines ``ragged_dot`` / ``per_expert_dot`` / ``dense_dot``.
* ``skew``     routing skew (balanced, uniform, zipf 0.8/1.2/2.0, sparse,
               one-hot) at a decode-ish and a prefill-ish M.
* ``stages``   v3 pipeline depth ablation (num_stages 1..4, same tiles).
* ``quant``    v4 fused int8 1x128 quantization vs v3 + XLA quantization.
* ``autotune`` small v3 tile search used to pick ``kernels/tiling.py``.

Baselines:
* ``ragged_dot``: ``jax.lax.ragged_dot`` (XLA's own lowering).  XLA:GPU
  expands it into a dense masked GEMM over all E experts; configurations
  whose expanded operand would exceed ``--ragged-budget-gb`` are skipped
  and recorded as such.
* ``per_expert_dot``: one ``jnp.dot`` per non-empty expert with the group
  sizes baked in at trace time (static routing, recompiled per routing).
* ``dense_dot``: a single [M, K] x [K, N] GEMM (same FLOPs, one weight
  matrix) -- the cuBLAS reference for the compute-bound end.

Usage::

    python profiling/sweep_roofline.py --suite main --out results/sweep_sm120.json
"""
from __future__ import annotations

import argparse
import functools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from kernels import common, gmm_v1, gmm_v2, gmm_v3, gmm_v4  # noqa: E402
from kernels import tiling as tiling_lib  # noqa: E402
from kernels.v4_fused_epilogue import unfused_epilogue  # noqa: E402
from kernels.v2_vectorized_tile import triton_scheduled_gmm  # noqa: E402
from profiling import bench_util  # noqa: E402

TOKENS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
TOP_K = 8


def pool_size(m):
  return 8 if m <= 2048 else 4 if m <= 8192 else 2


def make_pool(m, k, e, dist, p, seed, zipf_s=1.2):
  pool = []
  for i in range(p):
    key = jax.random.PRNGKey(seed * 1000 + i)
    lhs = jax.random.normal(key, (m, k), jnp.bfloat16)
    gs = common.make_group_sizes(m, e, dist, seed=seed * 1000 + i,
                                 zipf_s=zipf_s)
    pool.append((lhs, jnp.asarray(gs)))
  return pool


def problem_cost(m, k, n, e, pool, out_bytes=2):
  """FLOPs and compulsory bytes of the grouped GEMM (mean over the pool)."""
  flops, nbytes, active = [], [], []
  for _, gs in pool:
    gs = np.asarray(gs)
    routed = int(min(gs.sum(), m))
    act = int((gs > 0).sum())
    flops.append(2.0 * routed * k * n)
    nbytes.append(2.0 * routed * k + 2.0 * act * k * n + out_bytes * m * n)
    active.append(act)
  return float(np.mean(flops)), float(np.mean(nbytes)), float(np.mean(active))


# ---------------------------------------------------------------------------
# Variants: each returns (step, pool, extra_args, meta)
# ---------------------------------------------------------------------------
def _gmm_step(fn):
  return jax.jit(lambda pool, rhs: [fn(l, rhs, g) for (l, g) in pool])


def variant(name, *, m, k, n, e, pool, rhs, bias, ragged_budget):
  meta = {}
  if name in ("v1", "v2", "v3"):
    fn = {"v1": gmm_v1, "v2": gmm_v2, "v3": gmm_v3}[name]
    if name != "v1":
      t = tiling_lib.gpu_tiling(m, k, n, e)
      meta["tiling"] = t.__dict__ | ({"num_stages": 1} if name == "v2" else {})
    return _gmm_step(fn), pool, (rhs,), meta
  if name == "v3_kernel_only":
    t = tiling_lib.gpu_tiling(m, k, n, e)
    meta["tiling"] = t.__dict__
    sched_pool = [(l, g, jax.block_until_ready(
        jax.jit(common.make_schedule, static_argnums=(1, 2))(g, m, t.tm)))
        for (l, g) in pool]
    step = jax.jit(lambda pool, rhs: [gmm_v3(l, rhs, g, schedule=s)
                                      for (l, g, s) in pool])
    return step, sched_pool, (rhs,), meta
  if name == "v4_fused_bias_silu":
    step = jax.jit(lambda pool, rhs, b: [
        gmm_v4(l, rhs, g, bias=b, activation="silu") for (l, g) in pool])
    return step, pool, (rhs, bias), meta
  if name == "v3_xla_bias_silu":
    step = jax.jit(lambda pool, rhs, b: [
        unfused_epilogue(gmm_v3(l, rhs, g), g, bias=b, activation="silu")
        for (l, g) in pool])
    return step, pool, (rhs, bias), meta
  if name == "v4_fused_int8":
    step = jax.jit(lambda pool, rhs, b: [
        gmm_v4(l, rhs, g, bias=b, activation="silu", quant="int8_row128")
        for (l, g) in pool])
    return step, pool, (rhs, bias), meta
  if name == "v3_xla_int8":
    step = jax.jit(lambda pool, rhs, b: [
        unfused_epilogue(gmm_v3(l, rhs, g), g, bias=b, activation="silu",
                         quant="int8_row128") for (l, g) in pool])
    return step, pool, (rhs, bias), meta
  if name == "ragged_dot":
    expanded = 2.0 * m * e * k
    meta["xla_expanded_lhs_bytes"] = expanded
    if expanded > ragged_budget:
      return None, None, None, meta | {"skipped": (
          f"XLA:GPU expands ragged_dot to a dense [M, E*K] operand "
          f"({expanded / 2**30:.1f} GiB) > budget")}
    step = jax.jit(lambda pool, rhs: [jax.lax.ragged_dot(l, rhs, g)
                                      for (l, g) in pool])
    return step, pool, (rhs,), meta
  if name == "per_expert_dot":
    pool = pool[:2]
    sizes = [np.asarray(g).tolist() for (_, g) in pool]

    def one(l, rhs, gs):
      outs, off = [], 0
      for ex, s in enumerate(gs):
        s = int(min(s, m - off))
        if s > 0:
          outs.append(jnp.dot(l[off:off + s], rhs[ex]))
        off += s
      if off < m:
        outs.append(jnp.zeros((m - off, n), l.dtype))
      return jnp.concatenate(outs, axis=0)

    step = jax.jit(lambda pool, rhs: [one(l, rhs, gs) for (l, _), gs
                                      in zip(pool, sizes)])
    return step, pool, (rhs,), meta
  if name == "dense_dot":
    step = jax.jit(lambda pool, rhs: [jnp.dot(l, rhs[i % e])
                                      for i, (l, _) in enumerate(pool)])
    return step, pool, (rhs,), meta
  raise ValueError(name)


def measure(name, *, m, k, n, e, dist, pool, rhs, bias, args, extra=None):
  row = {"variant": name, "M": m, "K": k, "N": n, "E": e, "dist": dist,
         "tokens": m // TOP_K}
  flops, nbytes, active = problem_cost(m, k, n, e, pool)
  row.update(flops=flops, bytes_min=nbytes, active_experts=active)
  if extra:
    row.update(extra)
  try:
    step, vpool, vargs, meta = variant(
        name, m=m, k=k, n=n, e=e, pool=pool, rhs=rhs, bias=bias,
        ragged_budget=args.ragged_budget_gb * 2**30)
    row.update(meta)
    if step is None:
      print(f"  {name:22s} M={m:6d} skipped: {meta.get('skipped')}",
            flush=True)
      return row
    row["gpu_before"] = bench_util.gpu_snapshot()
    st = bench_util.measure_quiet(step, vpool, reps=args.reps,
                              extra_args=vargs)
    row["gpu_after"] = bench_util.gpu_snapshot()
    row.update(st)
    row["tflops"] = flops / st["median_s"] / 1e12
    row["gbps_min"] = nbytes / st["median_s"] / 1e9
    print(f"  {name:22s} M={m:6d} {dist:9s} {st['median_s'] * 1e6:10.1f} us "
          f"(spread {st['spread']:.3f})  {row['tflops']:7.2f} TF/s  "
          f"{row['gbps_min']:7.1f} GB/s", flush=True)
  except Exception as ex:  # noqa: BLE001 - record and continue the sweep
    row["error"] = f"{type(ex).__name__}: {str(ex)[:500]}"
    print(f"  {name:22s} M={m:6d} ERROR {row['error'][:200]}", flush=True)
  return row


MAIN_VARIANTS = ["v1", "v2", "v3", "v3_kernel_only", "v4_fused_bias_silu",
                 "v3_xla_bias_silu", "ragged_dot", "per_expert_dot",
                 "dense_dot"]


def suite_main(args, k, n, e, rhs, bias):
  rows = []
  for t in args.tokens:
    m = t * TOP_K
    pool = make_pool(m, k, e, "uniform", pool_size(m), seed=t)
    for name in args.variants or MAIN_VARIANTS:
      rows.append(measure(name, m=m, k=k, n=n, e=e, dist="uniform",
                          pool=pool, rhs=rhs, bias=bias, args=args))
    del pool
  return rows


SKEWS = [("balanced", None), ("uniform", None), ("zipf", 0.8), ("zipf", 1.2),
         ("zipf", 2.0), ("sparse", None), ("one_hot", None)]


def suite_skew(args, k, n, e, rhs, bias):
  rows = []
  for t in (64, 1024):
    m = t * TOP_K
    for dist, s in SKEWS:
      pool = make_pool(m, k, e, dist, pool_size(m), seed=7 + t,
                       zipf_s=s or 1.2)
      label = f"zipf{s}" if dist == "zipf" else dist
      for name in args.variants or ["v2", "v3", "ragged_dot",
                                    "per_expert_dot", "dense_dot"]:
        rows.append(measure(name, m=m, k=k, n=n, e=e, dist=label, pool=pool,
                            rhs=rhs, bias=bias, args=args))
  return rows


def suite_quant(args, k, n, e, rhs, bias):
  rows = []
  for t in (32, 512, 4096):
    m = t * TOP_K
    pool = make_pool(m, k, e, "uniform", pool_size(m), seed=11 + t)
    for name in ["v3", "v4_fused_int8", "v3_xla_int8"]:
      rows.append(measure(name, m=m, k=k, n=n, e=e, dist="uniform",
                          pool=pool, rhs=rhs, bias=bias, args=args))
  return rows


def _fixed_tiling_rows(args, k, n, e, rhs, bias, configs, tokens, tag):
  rows = []
  for t in tokens:
    m = t * TOP_K
    pool = make_pool(m, k, e, "uniform", pool_size(m), seed=13 + t)
    flops, nbytes, active = problem_cost(m, k, n, e, pool)
    for cfg in configs(m):
      row = {"variant": tag, "M": m, "K": k, "N": n, "E": e,
             "dist": "uniform", "tokens": t, "tiling": cfg.__dict__,
             "flops": flops, "bytes_min": nbytes, "active_experts": active}
      try:
        fn = functools.partial(triton_scheduled_gmm, tiling=cfg,
                               out_dtype=jnp.bfloat16, interpret=False)
        step = _gmm_step(fn)
        row["gpu_before"] = bench_util.gpu_snapshot()
        st = bench_util.measure_quiet(step, pool, reps=args.reps,
                                  extra_args=(rhs,))
        row["gpu_after"] = bench_util.gpu_snapshot()
        row.update(st)
        row["tflops"] = flops / st["median_s"] / 1e12
        row["gbps_min"] = nbytes / st["median_s"] / 1e9
        print(f"  {tag} M={m:6d} {cfg.tm:3d}x{cfg.tn:3d}x{cfg.tk:3d} "
              f"w{cfg.num_warps} s{cfg.num_stages}: "
              f"{st['median_s'] * 1e6:9.1f} us (spread {st['spread']:.3f})",
              flush=True)
      except Exception as ex:  # noqa: BLE001
        row["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
        print(f"  {tag} {cfg} ERROR {row['error'][:150]}", flush=True)
      rows.append(row)
  return rows


def suite_stages(args, k, n, e, rhs, bias):
  def configs(m):
    base = tiling_lib.gpu_tiling(m, k, n, e)
    big = common.Tiling(tm=128, tn=128, tk=32, num_warps=8)  # low occupancy
    return ([base.replace(num_stages=s) for s in (1, 2, 3, 4)]
            + [big.replace(num_stages=s) for s in (1, 2, 3, 4)])
  return _fixed_tiling_rows(args, k, n, e, rhs, bias, configs,
                            (1, 64, 512, 4096), "v3_stages")


AUTOTUNE_DECODE = [  # (tm, tn, tk, warps, stages) for <= 8 rows per expert
    (16, 32, 128, 2, 1), (16, 32, 128, 2, 2), (16, 32, 128, 2, 3),
    (16, 32, 128, 2, 4), (16, 32, 256, 4, 1), (16, 32, 256, 4, 3),
    (16, 64, 128, 4, 1), (16, 64, 128, 4, 2), (16, 64, 128, 4, 3),
    (16, 64, 128, 4, 4), (16, 64, 64, 4, 1), (16, 64, 64, 4, 3),
    (16, 128, 64, 4, 1), (16, 128, 64, 4, 3), (32, 64, 128, 4, 1),
    (32, 64, 128, 4, 3), (32, 32, 128, 2, 3),
]
AUTOTUNE_PREFILL = [  # for >= 16 rows per expert
    (128, 128, 32, 8, 1), (128, 128, 32, 8, 2), (128, 128, 32, 8, 3),
    (128, 128, 32, 8, 4), (128, 128, 64, 8, 1), (128, 128, 64, 8, 2),
    (128, 128, 64, 8, 3), (128, 128, 64, 4, 1), (128, 128, 64, 4, 3),
    (128, 256, 32, 8, 1), (128, 256, 32, 8, 3), (128, 64, 64, 4, 1),
    (128, 64, 64, 4, 3), (64, 128, 64, 4, 1), (64, 128, 64, 4, 3),
    (64, 128, 32, 4, 4), (32, 128, 64, 4, 3),
]


def suite_autotune(args, k, n, e, rhs, bias):
  def configs(m):
    shapes = AUTOTUNE_DECODE if m / e <= 8 else AUTOTUNE_PREFILL
    return [common.Tiling(tm=a, tn=b, tk=c, num_warps=w, num_stages=s)
            for a, b, c, w, s in shapes]
  return _fixed_tiling_rows(args, k, n, e, rhs, bias, configs,
                            tuple(args.tokens), "v3_autotune")


SUITES = {"main": suite_main, "skew": suite_skew, "quant": suite_quant,
          "stages": suite_stages, "autotune": suite_autotune}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--suite", choices=sorted(SUITES), default="main")
  ap.add_argument("--out", required=True)
  ap.add_argument("--experts", type=int, default=64)
  ap.add_argument("--k", type=int, default=2048)
  ap.add_argument("--n", type=int, default=2048)
  ap.add_argument("--tokens", type=int, nargs="*", default=TOKENS)
  ap.add_argument("--variants", nargs="*", default=None)
  ap.add_argument("--reps", type=int, default=20)
  ap.add_argument("--ragged-budget-gb", type=float, default=4.0)
  ap.add_argument("--top-k", type=int, default=TOP_K,
                  help="routed rows per token (M = top_k * tokens)")
  args = ap.parse_args()
  globals()["TOP_K"] = args.top_k
  e, k, n = args.experts, args.k, args.n
  key = jax.random.PRNGKey(0)
  rhs = (jax.random.normal(key, (e, k, n), jnp.float32) / np.sqrt(k)
         ).astype(jnp.bfloat16)
  bias = jax.random.normal(jax.random.PRNGKey(1), (e, n), jnp.float32) * 0.1
  t0 = time.time()
  start = bench_util.gpu_snapshot()
  warm = bench_util.gpu_warmup()   # first rows must not see idle clocks
  rows = SUITES[args.suite](args, k, n, e, rhs, bias)
  bench_util.write_json(args.out, {
      "suite": args.suite, "env": bench_util.environment(),
      "gpu_start": start, "gpu_end": bench_util.gpu_snapshot(),
      "gpu_warmup": warm,
      "config": {"E": e, "K": k, "N": n, "top_k": TOP_K,
                 "dtype": "bf16 in/out, f32 accumulation"},
      "wall_s": time.time() - t0, "rows": rows,
  })


if __name__ == "__main__":
  main()
