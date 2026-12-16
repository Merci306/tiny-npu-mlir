#!/usr/bin/env python3
"""HW/SW design-space sweep: SRAM size x operand precision x token count on
one SwiGLU MLP block, compiled and simulated end to end.

For each point the compiler picks the largest square tiles that fit 90% of
the SRAM (double-buffered A/B + accumulator); the simulator reports cycles,
DRAM traffic and energy. SRAM access energy scales with sqrt(capacity),
anchored at 2.5 pJ/B for 32 KB (this sqrt law reproduces all three SRAM
points of Horowitz, ISSCC 2014: 8 KB / 32 KB / 1 MB). Leakage is not
modelled, so the energy column under-states the cost of big SRAMs.

  python benchmarks/run_dse_sweep.py --weights $QWEN_DIR --out results/dse
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from tiny_npu import model as M  # noqa: E402
from tiny_npu import run as R  # noqa: E402

IN_BYTES = {"int8": 1, "f16": 2, "f32": 4}


def pick_tiles(sram, tokens, dtype):
    b = IN_BYTES[dtype]
    for t in (512, 256, 128, 64, 32, 16, 8):
        tm = min(tokens, t)
        need = tm * t * 4 + 2 * (tm * t + t * t) * b
        if need <= 0.9 * sram:
            return (tm, t, t), need
    raise ValueError(f"no tile fits {sram} bytes")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="random")
    p.add_argument("--d", type=int, default=1024)
    p.add_argument("--f", type=int, default=3072)
    p.add_argument("--sram-kb", type=int, nargs="+", default=[64, 128, 256, 512, 1024, 2048, 4096])
    p.add_argument("--dtypes", nargs="+", default=["int8", "f16", "f32"])
    p.add_argument("--tokens", type=int, nargs="+", default=[16, 128])
    p.add_argument("--out", default="results/dse")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    w = M.random_weights(args.d, args.f, 0) if args.weights == "random" else M.qwen_weights(args.weights, 0)
    rows = []
    for T in args.tokens:
        x = np.random.default_rng(T).standard_normal((T, w.wg.shape[0])).astype(np.float32)
        for dtype in args.dtypes:
            g, _ = M.build_mlp(x, w, dtype)
            for kb in args.sram_kb:
                sram = kb * 1024
                tile, need = pick_tiles(sram, T, dtype)
                t0 = time.time()
                try:
                    c = R.compile_graph(g, sram_bytes=sram, tile=tile)
                except RuntimeError as e:
                    print(f"T={T} {dtype} {kb}KB: compile failed: {str(e).splitlines()[-1]}")
                    continue
                hw = {"sramBytes": sram, "pjSramByte": 2.5 * math.sqrt(sram / 32768)}
                s = R.simulate(g, c, hw=hw, probes=False)
                st = s.stats
                ref = g.reference("cpu")["y"]
                err = float(np.abs(s.output - ref).max() / (np.abs(ref).max() or 1))
                peak = int(c.lowered.split("npu.sram_peak = ")[1].split(" ")[0])
                row = dict(tokens=T, dtype=dtype, sram_kb=kb, tile="x".join(map(str, tile)),
                           sram_peak=peak, cycles=st["cycles"], time_us=st["time_us"],
                           dram_bytes=st["dram_bytes"], macs=st["macs"],
                           util_mac=st["util"]["mac"], util_dma=st["util"]["dma"],
                           e_total_uj=st["energy_pj"]["total"] / 1e6,
                           e_dram_uj=st["energy_pj"]["dram"] / 1e6,
                           e_sram_uj=st["energy_pj"]["sram"] / 1e6,
                           e_mac_uj=st["energy_pj"]["mac"] / 1e6,
                           races=st["race_count"], max_rel_err_vs_ref=err,
                           sim_seconds=round(time.time() - t0, 2))
                rows.append(row)
                print(json.dumps(row))
    with open(os.path.join(args.out, "dse.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    plot(rows, args.out)


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    toks = sorted({r["tokens"] for r in rows})
    fig, axes = plt.subplots(len(toks), 3, figsize=(15, 4.2 * len(toks)), squeeze=False)
    for i, T in enumerate(toks):
        for dtype in sorted({r["dtype"] for r in rows}):
            rs = sorted([r for r in rows if r["tokens"] == T and r["dtype"] == dtype], key=lambda r: r["sram_kb"])
            if not rs:
                continue
            kb = [r["sram_kb"] for r in rs]
            axes[i][0].plot(kb, [r["time_us"] for r in rs], marker="o", label=dtype)
            axes[i][1].plot(kb, [r["dram_bytes"] / 2**20 for r in rs], marker="o", label=dtype)
            axes[i][2].plot(kb, [r["e_total_uj"] for r in rs], marker="o", label=dtype)
        for j, (t, u) in enumerate([("latency", "us"), ("DRAM traffic", "MiB"), ("energy", "uJ")]):
            ax = axes[i][j]
            ax.set_xscale("log", base=2)
            ax.set_xlabel("SRAM (KiB)")
            ax.set_ylabel(u)
            ax.set_title(f"{t}, {T} tokens")
            ax.grid(alpha=0.3)
            ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dse.png"), dpi=120)


if __name__ == "__main__":
    main()
