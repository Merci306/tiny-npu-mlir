#!/usr/bin/env python3
"""Differential bisector: find the first op where the compiled NPU program
goes wrong, and say whether it is a *compiler* bug or a *numerics* problem.

For every op the simulator dumps its output (npu.probe). Three comparisons:

  local   NPU output vs the reference op evaluated on the NPU's own inputs.
          Same integer / float semantics, so it must match (bit-exact for
          integer ops). The first local failure is the root cause of a
          compiler / hardware-model bug: it cannot be blamed on upstream ops.
  global  NPU output vs the reference chain (same semantics end to end).
  fp      NPU output, converted to real units, vs a float64 model without
          quantization (cosine). A collapse here with all local checks green
          is a numerics problem (e.g. an int8 scale that overflows).

The reference runs in JAX on --backend cpu / gpu / tpu.

  python bisect/diff_bisector.py --dtype int8 --fault drop-wait
  python bisect/diff_bisector.py --dtype int8 --no-clamp --act-scale-gain 0.25
  python bisect/diff_bisector.py --mode bisect --fault tile-bound
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from tiny_npu import model as M  # noqa: E402
from tiny_npu import run as R  # noqa: E402

COS_GLOBAL = 0.9999
COS_FP = 0.99


def ulp_f32(a: np.ndarray, b: np.ndarray) -> int:
    def ordered(x):
        i = x.astype(np.float32).view(np.int32).astype(np.int64)
        return np.where(i < 0, -(i & 0x7FFFFFFF), i)
    return int(np.abs(ordered(a) - ordered(b)).max()) if a.size else 0


def cos(a, b) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0 if na == nb else 0.0
    return float(a @ b / (na * nb))


def compare(npu: np.ndarray, ref: np.ndarray, exact: bool, dtype: str) -> dict:
    d = {"shape_ok": npu.shape == ref.shape}
    if not d["shape_ok"]:
        d.update(ok=False, why=f"shape {npu.shape} vs {ref.shape}")
        return d
    diff = np.abs(npu.astype(np.float64) - ref.astype(np.float64))
    d["max_abs"] = float(np.nanmax(diff)) if diff.size else 0.0
    d["nan"] = int((~np.isfinite(npu.astype(np.float64))).sum())
    if exact:
        mism = int((npu != ref).sum())
        d["mismatch"] = mism
        # Quantize ops: an f32 division that is 1 ulp off may flip a tie.
        d["ok"] = d["nan"] == 0 and (mism == 0 or (mism <= 1e-4 * npu.size and d["max_abs"] <= 1))
    else:
        scale = float(np.abs(ref).max()) or 1.0
        d["rel"] = d["max_abs"] / scale
        if dtype == "f32":
            d["max_ulp"] = ulp_f32(npu, ref)
        tol = 1e-5 if dtype == "f32" else 2e-3
        d["ok"] = d["nan"] == 0 and d["rel"] <= tol
    return d


def build(args):
    r = np.random.default_rng(args.seed)
    if args.weights == "random":
        w = M.random_weights(args.d, args.f, args.seed)
    else:
        w = M.qwen_weights(args.weights, args.layer)
    d = w.wg.shape[0]
    x = r.standard_normal((args.tokens, d)).astype(np.float32)
    # A few large activations, as in real LLM residual streams.
    x[:, : max(1, d // 128)] *= 8
    g, acc = M.build_mlp(x, w, args.dtype, clamp=not args.no_clamp,
                         act_scale_gain=args.act_scale_gain)
    return g, acc, M.mlp_float(x, w)


def run_linear(g, acc, fp, args, c):
    t0 = time.time()
    sim = R.simulate(g, c, hw=args.hw)
    t_sim = time.time() - t0
    ref = g.reference(args.backend)
    local = g.reference(args.backend, inputs=sim.probes)
    regions = R.op_regions(c.lowered)
    ops = {op.name: op for op in g.ops}
    rows, root, fp_root = [], None, None
    for name in sim.order:
        op = ops[name]
        dt = op.out.dtype
        loc = compare(sim.probes[name], local[name], op.exact, dt)
        glob = cos(sim.probes[name], ref[name])
        fpname, to_real = acc.get(name, (None, None))
        fpc = cos(to_real(sim.probes[name]), fp[fpname]) if fpname else float("nan")
        rows.append({"op": name, "kind": op.kind, "dtype": dt, "local": loc,
                     "global_cos": glob, "fp_cos": fpc})
        if root is None and not loc["ok"]:
            root = name
        if fp_root is None and fpname and not (fpc >= COS_FP):
            fp_root = name
    return {"rows": rows, "root": root, "fp_root": fp_root, "regions": regions,
            "stats": sim.stats, "sim_runs": 1, "sim_seconds": t_sim}


def run_bisect(g, acc, fp, args, c):
    """Binary search on the global check with one probe per simulator run."""
    names = [op.name for op in g.ops]
    ref = g.reference(args.backend)
    ops = {op.name: op for op in g.ops}
    runs = 0

    def bad(i):
        nonlocal runs
        runs += 1
        s = R.simulate(g, c, hw=args.hw, probe_only=names[i])
        v = s.probes[names[i]]
        return not (cos(v, ref[names[i]]) >= COS_GLOBAL)

    lo, hi = 0, len(names) - 1
    if not bad(hi):
        return {"root": None, "sim_runs": runs, "rows": [], "regions": R.op_regions(c.lowered),
                "stats": {}, "fp_root": None}
    while lo < hi:
        mid = (lo + hi) // 2
        if bad(mid):
            hi = mid
        else:
            lo = mid + 1
    # Confirm it is local to that op: one run with all probes would do, but to
    # keep to the spirit of bisection only the op's inputs are fetched.
    root = names[lo]
    op = ops[root]
    inputs = {}
    for t in op.ins:
        if t.name in ops:
            runs += 1
            inputs[t.name] = R.simulate(g, c, hw=args.hw, probe_only=t.name).probes[t.name]
    runs += 1
    s = R.simulate(g, c, hw=args.hw, probe_only=root)
    local = g.reference(args.backend, inputs=inputs)
    loc = compare(s.probes[root], local[root], op.exact, op.out.dtype)
    return {"root": root if not loc["ok"] else None, "first_global": root,
            "local": loc, "sim_runs": runs, "rows": [], "regions": R.op_regions(c.lowered),
            "stats": s.stats, "fp_root": None}


def races_in(stats, lines):
    out = []
    for r in stats.get("races", []):
        m = re.search(r'at loc\("[^"]*":(\d+):', r)
        if m and lines[0] <= int(m.group(1)) <= lines[1]:
            out.append(r)
    return out


def report(res, args) -> str:
    L = []
    if res["rows"]:
        L.append(f"{'#':>2} {'op':<10} {'kind':<6} {'dtype':<4} {'local':<6} "
                 f"{'max_abs':>10} {'mismatch/rel':>13} {'global_cos':>11} {'fp_cos':>9}")
        for i, r in enumerate(res["rows"]):
            lc = r["local"]
            m = lc.get("mismatch", lc.get("rel", float("nan")))
            L.append(f"{i:>2} {r['op']:<10} {r['kind']:<6} {r['dtype']:<4} "
                     f"{'ok' if lc['ok'] else 'FAIL':<6} {lc.get('max_abs', float('nan')):>10.4g} "
                     f"{m:>13.4g} {r['global_cos']:>11.6f} {r['fp_cos']:>9.5f}")
    L.append(f"simulator runs: {res['sim_runs']}")
    st = res.get("stats") or {}
    if st:
        L.append(f"cycles: {st['cycles']:.0f}  races: {st['race_count']} "
                 f"(stale reads: {st['stale_reads']})  DRAM bytes: {st['dram_bytes']}")
    root = res["root"]
    if root:
        reg = res["regions"].get(root, {})
        L.append(f"ROOT CAUSE (compiler/hardware-model bug): op '{root}' is wrong even "
                 f"on correct inputs")
        if "lines" in reg:
            L.append(f"  lowered IR lines {reg['lines'][0]}-{reg['lines'][1]}")
            for off, ty in reg.get("sram", []):
                L.append(f"  SRAM view @ {off}: memref<{ty}>")
            for r in races_in(st, reg["lines"]):
                L.append(f"  race: {r}")
        if "local" in res:
            L.append(f"  local check: {res['local']}")
    elif res.get("fp_root"):
        L.append(f"NUMERICS: compiled program is correct (all local checks pass), but "
                 f"accuracy vs the float model collapses at op '{res['fp_root']}'")
    else:
        L.append("no divergence found")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dtype", default="int8", choices=["int8", "f16", "f32"])
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--f", type=int, default=512)
    p.add_argument("--weights", default="random", help="'random' or a HF model directory")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fault", default="", choices=["", "drop-wait", "tile-bound"])
    p.add_argument("--no-clamp", action="store_true")
    p.add_argument("--act-scale-gain", type=float, default=1.0)
    p.add_argument("--backend", default="cpu", help="JAX backend for the reference")
    p.add_argument("--sram", type=int, default=1 << 20)
    p.add_argument("--tile", type=int, nargs=3, default=[64, 64, 64])
    p.add_argument("--mode", default="linear", choices=["linear", "bisect"])
    p.add_argument("--json", help="write the full result here")
    args = p.parse_args(argv)
    args.hw = {"sramBytes": args.sram}

    g, acc, fp = build(args)
    c = R.compile_graph(g, sram_bytes=args.sram, tile=tuple(args.tile), fault=args.fault)
    t0 = time.time()
    res = (run_linear if args.mode == "linear" else run_bisect)(g, acc, fp, args, c)
    res["seconds"] = time.time() - t0
    print(report(res, args))
    print(f"bisector wall time: {res['seconds']:.2f} s")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1, default=lambda o: o if not isinstance(o, float) or math.isfinite(o) else str(o))
    return res


if __name__ == "__main__":
    main()
