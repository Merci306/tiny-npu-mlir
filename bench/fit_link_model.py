#!/usr/bin/env python3
"""Build a link model (analyzer/models/link_<name>.json) from collective_bw.py output.

The table keeps every measured point (the analyser interpolates in log-log
space, like XLA's CollectiveInterpolator does with its perf tables) and a
weighted least-squares alpha-beta fit

    t(size) = alpha + wire_bytes(size) / busbw

(relative-error weighting) used for extrapolation and for group sizes that
were not measured. Table keys are "<n>@s<stride>"; later input files override
earlier ones for the same key.

Example:
    python bench/fit_link_model.py --name rtx3090_4gpu \
        results/linkbw/linkbw_gpus0123.json results/linkbw/linkbw_mesh2x2_dp.json \
        results/linkbw/linkbw_mesh2x2_tp.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from analyzer.cost_model import wire_bytes  # noqa: E402

OPNAME = {"all_gather": "all-gather", "all_to_all": "all-to-all",
          "reduce_scatter": "reduce-scatter", "all_reduce": "all-reduce",
          "ppermute": "collective-permute"}


def fit_alpha_beta(kind, n, sizes, ts):
    """min sum(((a + w*c) - t)/t)^2 over a, c  (closed form, 2x2 normal equations)."""
    s00 = s01 = s11 = r0 = r1 = 0.0
    for size, t in zip(sizes, ts):
        w = wire_bytes(kind, size, n)
        wt = 1.0 / (t * t)
        s00 += wt
        s01 += wt * w
        s11 += wt * w * w
        r0 += wt * t
        r1 += wt * w * t
    det = s00 * s11 - s01 * s01
    if det == 0:
        return ts[0], 1.0
    a = (r0 * s11 - r1 * s01) / det
    c = (s00 * r1 - s01 * r0) / det
    a = max(a, 0.0)
    c = max(c, 1e-12)
    return a, 1.0 / c / 1e3  # c in us/byte -> busbw in GB/s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(HERE), "analyzer", "models"))
    args = ap.parse_args(argv)
    table = {}
    sources = []
    for path in args.inputs:
        with open(path) as f:
            d = json.load(f)
        meta = d["meta"]
        n_meta = meta.get("group_size", meta.get("n_devices"))
        stride = meta.get("group_stride", 1)
        sources.append(os.path.relpath(path, os.path.dirname(HERE)).replace(os.sep, "/"))
        by_op = {}
        for r in d["results"]:
            by_op.setdefault(r["op"], []).append(r)
        for op, rs in by_op.items():
            kind = OPNAME[op]
            rs.sort(key=lambda r: r["size_bytes"])
            n = rs[0].get("n", n_meta)
            sizes = [r["size_bytes"] for r in rs]
            ts = [r["t_op_us"] for r in rs]
            a, b = fit_alpha_beta(kind, n, sizes, ts)
            pred = [a + wire_bytes(kind, s, n) / (b * 1e3) for s in sizes]
            err = max(abs(p - t) / t for p, t in zip(pred, ts))
            table.setdefault(kind, {})[f"{n}@s{stride}"] = dict(
                size=sizes, t_us=[round(t, 3) for t in ts], alpha_us=round(a, 3),
                busbw_GBps=round(b, 4), fit_max_rel_err=round(err, 4),
                source=sources[-1])
            print(f"{kind:20s} n={n} stride={stride}: alpha={a:7.2f} us  busbw={b:6.3f} GB/s  "
                  f"(alpha-beta max rel err {err*100:5.1f}% over {len(sizes)} sizes)")
    out = dict(name=args.name, table=table, source=sources,
               note="t_us are differential per-collective times measured through JAX/XLA "
                    "(bench/collective_bw.py); sizes use the nccl-tests convention")
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"link_{args.name}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.relpath(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
