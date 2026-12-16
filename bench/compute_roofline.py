#!/usr/bin/env python3
"""Measure achievable single-device ceilings for the analyser's roofline model.

* matmul TFLOP/s for bf16 and f32 (XLA default precision) on square GEMMs,
* streaming bandwidth of an elementwise kernel (read + write),
* per-kernel launch overhead (chain of tiny kernels separated by
  optimization barriers so XLA cannot fuse them).

All numbers use differential timing of straight-line chains of K1 and K2
kernels, t = (T(K2) - T(K1)) / (K2 - K1), so jit dispatch cost cancels.

Example:
    CUDA_VISIBLE_DEVICES=0 python bench/compute_roofline.py --name rtx3090 \
        --out results/roofline/rtx3090.json --model-out analyzer/models/device_rtx3090.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-out", default=None, help="also write an analyzer device model")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--sizes", default="256,512,1024,2048,4096,8192")
    args = ap.parse_args(argv)

    import jax
    import jax.numpy as jnp
    from jax import lax

    dev = jax.devices()[0]

    def timed(fn, x, reps):
        c = jax.jit(fn).lower(x).compile()
        for _ in range(2):
            c(x).block_until_ready()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            c(x).block_until_ready()
            ts.append(time.perf_counter() - t0)
        return ts

    def diff(make, x, k1, k2):
        t1 = timed(make(k1), x, args.reps)
        t2 = timed(make(k2), x, args.reps)
        m1, m2 = statistics.median(t1), statistics.median(t2)
        return (m2 - m1) / (k2 - k1), (max(t2) - min(t2)) / m2

    out = dict(meta=dict(device_kind=dev.device_kind, platform=dev.platform,
                         jax_version=jax.__version__, python=platform.python_version(),
                         command="python " + " ".join([os.path.relpath(sys.argv[0])] + sys.argv[1:])),
               matmul=[], stream=None, launch=None)

    # ---- matmul -----------------------------------------------------------
    for dtype in ("bfloat16", "float32"):
        for n in (int(s) for s in args.sizes.split(",")):
            w = (jax.random.normal(jax.random.PRNGKey(0), (n, n), jnp.float32) / n ** 0.5).astype(dtype)

            def make(k, w=w):
                def f(x):
                    for _ in range(k):
                        x = x @ w
                    return x
                return f

            x = jax.random.normal(jax.random.PRNGKey(1), (n, n), jnp.float32).astype(dtype)
            k1, k2 = (4, 40) if n <= 512 else ((2, 10) if n <= 4096 else (1, 4))
            t, spread = diff(make, x, k1, k2)
            tflops = 2 * n ** 3 / t / 1e12
            out["matmul"].append(dict(dtype=dtype, n=n, t_us=t * 1e6, tflops=tflops, spread=spread))
            print(f"matmul {dtype:8s} n={n:5d}: {t*1e6:9.1f} us  {tflops:7.2f} TFLOP/s  spread {spread*100:.1f}%",
                  flush=True)

    # ---- streaming bandwidth ----------------------------------------------
    elems = 64 * 1024 * 1024  # 256 MiB of f32

    def make_stream(k):
        def f(x):
            for _ in range(k):
                x = lax.optimization_barrier(x * 1.0001 + 1.0)
            return x
        return f

    x = jnp.zeros((elems,), jnp.float32)
    t, spread = diff(make_stream, x, 2, 10)
    gbps = 2 * elems * 4 / t / 1e9
    out["stream"] = dict(bytes_per_op=2 * elems * 4, t_us=t * 1e6, GBps=gbps, spread=spread)
    print(f"stream: {t*1e6:.1f} us per 512 MiB r+w -> {gbps:.1f} GB/s  spread {spread*100:.1f}%")

    # ---- launch overhead ----------------------------------------------------
    x = jnp.zeros((256,), jnp.float32)
    t, spread = diff(make_stream, x, 10, 60)
    out["launch"] = dict(t_us=t * 1e6, spread=spread)
    print(f"tiny kernel: {t*1e6:.2f} us per kernel  spread {spread*100:.1f}%")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    if args.model_out:
        best = {}
        for r in out["matmul"]:
            key = {"bfloat16": "bf16", "float32": "f32"}[r["dtype"]]
            best[key] = max(best.get(key, 0.0), r["tflops"])
        best["f16"] = best["bf16"]
        curve = {}
        for r in out["matmul"]:
            key = {"bfloat16": "bf16", "float32": "f32"}[r["dtype"]]
            curve.setdefault(key, []).append([2.0 * r["n"] ** 3, round(r["tflops"], 3)])
        curve["f16"] = curve.get("bf16", [])
        model = dict(name=args.name, matmul_tflops={k: round(v, 2) for k, v in best.items()},
                     matmul_curve=curve,
                     mem_GBps=round(gbps, 1), launch_us=round(out["launch"]["t_us"], 2),
                     source=os.path.relpath(args.out).replace(os.sep, "/"),
                     note="achievable ceilings measured by bench/compute_roofline.py "
                          "(max over square GEMM sizes; streaming r+w bandwidth)")
        os.makedirs(os.path.dirname(os.path.abspath(args.model_out)), exist_ok=True)
        with open(args.model_out, "w") as f:
            json.dump(model, f, indent=1)
        print("wrote", args.model_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
