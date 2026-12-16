#!/usr/bin/env python3
"""Collective bandwidth micro-benchmark through JAX/XLA (the same path XLA uses).

For every (collective, message size) it compiles two straight-line programs
with K1 and K2 chained collectives (each one depends on the previous one, so
they cannot be combined or overlapped) and reports the differential time

    t_op = (T(K2) - T(K1)) / (K2 - K1)

which cancels the fixed dispatch / synchronisation cost of a jit call.

Size convention follows nccl-tests: ``size`` is the per-rank buffer in bytes
(the gathered output for all-gather, the input for reduce-scatter, the send
buffer for all-to-all / all-reduce / collective-permute).

    algbw = size / t_op
    busbw = algbw * factor,  factor = (n-1)/n  (all-gather, reduce-scatter, all-to-all)
                                      2(n-1)/n (all-reduce)
                                      1        (collective-permute)

Example:
    CUDA_VISIBLE_DEVICES=0,1 python bench/collective_bw.py --out results/linkbw_2gpu.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time

OPS = ("all_gather", "all_to_all", "reduce_scatter", "all_reduce", "ppermute")
BUSBW_FACTOR = {
    "all_gather": lambda n: (n - 1) / n,
    "reduce_scatter": lambda n: (n - 1) / n,
    "all_to_all": lambda n: (n - 1) / n,
    "all_reduce": lambda n: 2 * (n - 1) / n,
    "ppermute": lambda n: 1.0,
}


def parse_size(s: str) -> int:
    s = s.strip().upper()
    mult = 1
    for suf, m in (("K", 1 << 10), ("M", 1 << 20), ("G", 1 << 30)):
        if s.endswith(suf):
            mult, s = m, s[:-1]
            break
    return int(float(s) * mult)


def chain_counts(size: int) -> tuple[int, int]:
    """Number of chained collectives for the two programs (K1 < K2)."""
    if size <= (1 << 20):
        return 4, 24
    if size <= (16 << 20):
        return 2, 10
    return 1, 4


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ops", default=",".join(OPS))
    ap.add_argument("--sizes", default="4K,16K,64K,256K,1M,4M,16M,64M,256M")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--reps", type=int, default=7, help="timed repetitions per program")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--mesh", default=None,
                    help="DPxTP; run the collective along --axis of this 2D mesh with all "
                         "groups active concurrently (default: 1D mesh over all devices)")
    ap.add_argument("--axis", default="dp", choices=["dp", "tp"])
    ap.add_argument("--out", required=True, help="output JSON path")
    args = ap.parse_args(argv)

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax import lax
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    devices = jax.devices()
    if len(devices) < 2:
        print("need >= 2 devices", file=sys.stderr)
        return 2
    if args.mesh:
        dp, tp = (int(v) for v in args.mesh.lower().split("x"))
        mesh = Mesh(np.array(devices[: dp * tp]).reshape(dp, tp), ("dp", "tp"),
                    axis_types=(AxisType.Auto, AxisType.Auto))
        axis = args.axis
        n = mesh.shape[axis]
        stride = tp if axis == "dp" else 1  # logical device-id distance inside a group
        flat = P(("dp", "tp"))
        n_total = dp * tp
    else:
        mesh = Mesh(np.array(devices), ("x",), axis_types=(AxisType.Auto,))
        axis, n, stride, flat, n_total = "x", len(devices), 1, P("x"), len(devices)
    dtype = jnp.dtype(args.dtype)
    itemsize = dtype.itemsize

    def make_fn(op: str, k: int, elems: int):
        def body(x):
            for _ in range(k):
                if op == "all_gather":
                    y = lax.all_gather(x, axis, axis=0, tiled=True)
                    x = y[: x.shape[0]]
                elif op == "all_to_all":
                    x = lax.all_to_all(x, axis, 0, 0, tiled=True)
                elif op == "reduce_scatter":
                    y = lax.psum_scatter(x, axis, scatter_dimension=0, tiled=True)
                    x = jnp.tile(y, n)
                elif op == "all_reduce":
                    x = lax.psum(x, axis)
                elif op == "ppermute":
                    x = lax.ppermute(x, axis, perm=[(i, (i + 1) % n) for i in range(n)])
                else:
                    raise ValueError(op)
            return x

        f = jax.shard_map(body, mesh=mesh, in_specs=flat, out_specs=flat)
        return jax.jit(f)

    results = []
    for op in args.ops.split(","):
        for size_s in args.sizes.split(","):
            size = parse_size(size_s)
            # local (per-rank) input element count
            if op == "all_gather":
                local = size // itemsize // n
            else:
                local = size // itemsize
            local -= local % n  # all_to_all / reduce_scatter need divisibility
            if local <= 0:
                continue
            x = jax.device_put(jnp.zeros((n_total * local,), dtype), NamedSharding(mesh, flat))
            k1, k2 = chain_counts(size)
            per_k = {}
            for k in (k1, k2):
                fn = make_fn(op, k, local)
                compiled = fn.lower(x).compile()
                for _ in range(args.warmup):
                    compiled(x).block_until_ready()
                ts = []
                for _ in range(args.reps):
                    t0 = time.perf_counter()
                    compiled(x).block_until_ready()
                    ts.append(time.perf_counter() - t0)
                per_k[k] = ts
            m1 = statistics.median(per_k[k1])
            m2 = statistics.median(per_k[k2])
            t_op = max((m2 - m1) / (k2 - k1), 1e-9)
            # spread of the long program, per op, as a noise indicator
            spread = (max(per_k[k2]) - min(per_k[k2])) / m2
            algbw = size / t_op / 1e9
            busbw = algbw * BUSBW_FACTOR[op](n)
            rec = dict(op=op, n=n, stride=stride, size_bytes=size, k1=k1, k2=k2,
                       t_op_us=t_op * 1e6, algbw_GBps=algbw, busbw_GBps=busbw,
                       t_k1_ms=[t * 1e3 for t in per_k[k1]],
                       t_k2_ms=[t * 1e3 for t in per_k[k2]],
                       spread_k2=spread)
            results.append(rec)
            print(f"{op:15s} n={n} size={size:>11d}B  t={t_op*1e6:10.1f}us  "
                  f"algbw={algbw:7.2f}GB/s busbw={busbw:7.2f}GB/s spread={spread*100:5.1f}%",
                  flush=True)

    meta = dict(
        jax_version=jax.__version__,
        devices=[str(d.device_kind) for d in devices],
        n_devices=n_total,
        group_size=n,
        group_stride=stride,
        mesh=args.mesh,
        axis=axis,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        xla_flags=os.environ.get("XLA_FLAGS", ""),
        dtype=args.dtype,
        reps=args.reps,
        python=platform.python_version(),
        command="python " + " ".join([os.path.relpath(sys.argv[0])] + sys.argv[1:]),
        method="differential timing of straight-line chains of K1 and K2 collectives",
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(meta=meta, results=results), f, indent=1)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
