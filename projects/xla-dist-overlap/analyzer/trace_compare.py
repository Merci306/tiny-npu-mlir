#!/usr/bin/env python3
"""Measured vs. estimated communication exposure.

Reads a GPU kernel trace, either
  * the Chrome/Perfetto JSON written by ``jax.profiler.trace(...,
    create_perfetto_trace=True)`` (``perfetto_trace.json.gz``), or
  * the CSV of ``nsys stats --report cuda_gpu_trace --format csv``,
and computes per device:
  comm busy    union of NCCL kernel intervals
  compute busy union of all other kernels (incl. memcpy/memset)
  exposed comm time during which a NCCL kernel runs and no other kernel does
  overlap      1 - exposed / comm busy
Note that a NCCL kernel's duration includes the time it waits for its peers
(skew), exactly as the compute stream experiences it.

With ``--hlo`` (the scheduled module that produced the trace) it also runs the
static analysis and prints, per collective, predicted vs. measured time, and
per kernel the roofline prediction vs. the measured duration.

Example:
    python analyzer/trace_compare.py --trace prof/.../perfetto_trace.json.gz \
        --steps 3 --hlo compiled.hlo --device rtx3090 --link rtx3090_gpus0123 --json cmp.json
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class Kernel:
    device: str
    stream: str
    ts: float   # us
    dur: float  # us
    name: str
    hlo_op: str = ""

    @property
    def end(self) -> float:
        return self.ts + self.dur


def is_comm(k: Kernel) -> bool:
    return k.name.lower().startswith("nccl")


# --------------------------------------------------------------------------
# loaders
# --------------------------------------------------------------------------
def load_chrome_trace(path: str) -> list:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        d = json.load(f)
    evs = d["traceEvents"] if isinstance(d, dict) else d
    pname, tname = {}, {}
    for e in evs:
        if e.get("ph") != "M":
            continue
        if e.get("name") == "process_name":
            pname[e["pid"]] = e["args"]["name"]
        elif e.get("name") == "thread_name":
            tname[(e["pid"], e["tid"])] = e["args"]["name"]
    out = []
    for e in evs:
        if e.get("ph") != "X":
            continue
        p = pname.get(e.get("pid"), "")
        if "GPU" not in p and "gpu" not in p:
            continue
        args = e.get("args", {}) or {}
        out.append(Kernel(device=p, stream=tname.get((e["pid"], e["tid"]), str(e["tid"])),
                          ts=float(e["ts"]), dur=float(e.get("dur", 0.0)), name=e.get("name", ""),
                          hlo_op=args.get("hlo_op", "")))
    return out


def load_nsys_csv(path: str) -> list:
    out = []
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    # nsys prints a few informational lines before the header
    hdr_i = next(i for i, r in enumerate(rows) if any(c.startswith("Start") for c in r))
    hdr = rows[hdr_i]
    col = {c.split(" (")[0].strip(): i for i, c in enumerate(hdr)}
    for r in rows[hdr_i + 1:]:
        if len(r) < len(hdr):
            continue
        try:
            start = float(r[col["Start"]]) / 1e3
            dur = float(r[col["Duration"]]) / 1e3
        except (KeyError, ValueError):
            continue
        dev = r[col["Device"]] if "Device" in col else "GPU"
        strm = r[col["Strm"]] if "Strm" in col else r[col.get("Stream", 0)]
        out.append(Kernel(device=dev, stream=strm, ts=start, dur=dur, name=r[col["Name"]]))
    return out


def load_trace(path: str) -> list:
    if path.endswith(".csv"):
        return load_nsys_csv(path)
    return load_chrome_trace(path)


# --------------------------------------------------------------------------
# interval arithmetic
# --------------------------------------------------------------------------
def union(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(iv) -> float:
    return sum(e - s for s, e in iv)


def subtract(a, b):
    """a \\ b for sorted, disjoint interval lists."""
    out, j = [], 0
    for s, e in a:
        cur = s
        while j < len(b) and b[j][1] <= cur:
            j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            if b[k][0] > cur:
                out.append([cur, b[k][0]])
            cur = max(cur, b[k][1])
            k += 1
        if cur < e:
            out.append([cur, e])
    return out


# --------------------------------------------------------------------------
def measure(kernels: list, steps: int) -> dict:
    by_dev = defaultdict(list)
    for k in kernels:
        by_dev[k.device].append(k)
    per_dev = {}
    per_coll = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0]))  # op -> dev -> [dur, exposed, n]
    for dev, ks in sorted(by_dev.items()):
        comm = union([(k.ts, k.end) for k in ks if is_comm(k)])
        comp = union([(k.ts, k.end) for k in ks if not is_comm(k)])
        exposed = subtract(comm, comp)
        window = (min(k.ts for k in ks), max(k.end for k in ks))
        per_dev[dev] = dict(
            comm_busy_us=length(comm) / steps,
            compute_busy_us=length(comp) / steps,
            exposed_comm_us=length(exposed) / steps,
            overlap_ratio=(1 - length(exposed) / length(comm)) if comm else 1.0,
            window_us=(window[1] - window[0]) / steps,
            n_comm_kernels=sum(1 for k in ks if is_comm(k)),
            n_kernels=len(ks),
        )
        for k in ks:
            if not is_comm(k):
                continue
            ex = length(subtract([[k.ts, k.end]], comp))
            rec = per_coll[k.hlo_op or k.name][dev]
            rec[0] += k.dur / steps
            rec[1] += ex / steps
            rec[2] += 1
    devs = list(per_dev.values())
    agg = {key: statistics.mean(d[key] for d in devs) for key in
           ("comm_busy_us", "compute_busy_us", "exposed_comm_us", "window_us")}
    agg["overlap_ratio"] = (1 - agg["exposed_comm_us"] / agg["comm_busy_us"]) if agg["comm_busy_us"] else 1.0
    colls = {}
    for op, d in per_coll.items():
        durs = [v[0] for v in d.values()]
        exps = [v[1] for v in d.values()]
        colls[op] = dict(dur_us_min=min(durs), dur_us_median=statistics.median(durs),
                         dur_us_max=max(durs), exposed_us_mean=statistics.mean(exps),
                         kernels_per_step=statistics.mean(v[2] for v in d.values()) / steps)
    return dict(devices=per_dev, mean=agg, collectives=colls)


def _kernel_to_hlo(name: str) -> str:
    return re.sub(r"_(\d+)$", r".\1", name)


def compute_kernel_check(kernels, steps, static_ops) -> dict:
    """Roofline prediction vs. measured duration for non-NCCL kernels."""
    meas = defaultdict(float)
    for k in kernels:
        if is_comm(k):
            continue
        key = k.hlo_op if k.hlo_op in static_ops else _kernel_to_hlo(k.name)
        if key in static_ops:
            meas[key] += k.dur / steps
    ndev = len({k.device for k in kernels}) or 1
    pairs = [(static_ops[k], v / ndev) for k, v in meas.items()]
    if not pairs:
        return {}
    pred = sum(p for p, _ in pairs)
    got = sum(m for _, m in pairs)
    ratios = sorted(p / m for p, m in pairs if m > 0)
    return dict(matched_ops=len(pairs), predicted_us=pred, measured_us=got,
                ratio_total=pred / got if got else float("nan"),
                ratio_median=ratios[len(ratios) // 2] if ratios else float("nan"),
                ratio_p10=ratios[int(0.1 * (len(ratios) - 1))] if ratios else float("nan"),
                ratio_p90=ratios[int(0.9 * (len(ratios) - 1))] if ratios else float("nan"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True, help="perfetto_trace.json(.gz) or nsys cuda_gpu_trace csv")
    ap.add_argument("--steps", type=int, default=1, help="number of steps in the trace")
    ap.add_argument("--hlo", default=None, help="scheduled HLO that produced the trace")
    ap.add_argument("--device", default=None)
    ap.add_argument("--link", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args(argv)

    kernels = load_trace(args.trace)
    m = measure(kernels, args.steps)
    out = dict(trace=os.path.basename(args.trace), steps=args.steps, measured=m)
    a = m["mean"]
    print(f"measured (mean over {len(m['devices'])} devices, per step): "
          f"comm busy {a['comm_busy_us']:.1f} us, compute busy {a['compute_busy_us']:.1f} us, "
          f"exposed comm {a['exposed_comm_us']:.1f} us, overlap {a['overlap_ratio']*100:.1f}%")
    if args.hlo:
        from analyzer.cost_model import DeviceModel, LinkModel
        from analyzer.hlo_parser import parse_module
        from analyzer.parse_hlo_overlap import Analyzer, kernel_bytes, instr_flops, dominant_dtype

        with open(args.hlo) as f:
            mod = parse_module(f.read())
        device = DeviceModel.load(args.device) if args.device else DeviceModel()
        link = LinkModel.load(args.link) if args.link else LinkModel()
        an = Analyzer(mod, device, link)
        st = an.run()
        tshirt = Analyzer(mod, device, link, xla_approx=True).run()
        s = st["summary"]
        out["static"] = s
        out["static_xla_tshirt"] = tshirt["summary"]
        print(f"static  (calibrated):              comm {s['comm_us']:.1f} us, exposed "
              f"{s['exposed_comm_us']:.1f} us, overlap {s['overlap_ratio']*100:.1f}%, "
              f"compute {s['compute_us']:.1f} us, makespan {s['makespan_us']:.1f} us")
        t = tshirt["summary"]
        print(f"static  (XLA T-shirt, units=us):   comm {t['comm_us']:.1f}, exposed "
              f"{t['exposed_comm_us']:.1f}, overlap {t['overlap_ratio']*100:.1f}%, "
              f"compute {t['compute_us']:.1f}")
        # per collective
        rows = []
        for c in st["collectives"]:
            mm = None
            for key in (c["name"], c.get("wrapped_name", ""), c.get("done_name", "")):
                if key and key in m["collectives"]:
                    mm = m["collectives"][key]
                    break
            if mm is None:
                continue
            rows.append(dict(name=c["name"], kind=c["kind"], mode=c["mode"], bytes=c["payload_bytes"],
                             pred_us=c["comm_us"], meas_min_us=mm["dur_us_min"],
                             meas_med_us=mm["dur_us_median"], pred_exposed_us=c["exposed_us"],
                             meas_exposed_us=mm["exposed_us_mean"]))
        out["per_collective"] = rows
        if rows:
            pred = sum(r["pred_us"] for r in rows)
            got = sum(r["meas_min_us"] for r in rows)
            out["collective_time_ratio_pred_over_meas_min"] = pred / got if got else None
            print(f"matched {len(rows)} collectives: predicted {pred:.1f} us vs measured (min over devices)"
                  f" {got:.1f} us  ->  ratio {pred/got:.2f}")
            print(f"  {'collective':28s} {'kind':15s} {'mode':5s} {'MiB':>7s} {'pred':>8s} {'meas min':>9s}"
                  f" {'meas med':>9s} {'pred exp':>9s} {'meas exp':>9s}")
            for r in sorted(rows, key=lambda r: -r["meas_exposed_us"])[: args.top]:
                print(f"  {r['name'][:28]:28s} {r['kind']:15s} {r['mode']:5s} {r['bytes']/2**20:7.2f} "
                      f"{r['pred_us']:8.1f} {r['meas_min_us']:9.1f} {r['meas_med_us']:9.1f} "
                      f"{r['pred_exposed_us']:9.1f} {r['meas_exposed_us']:9.1f}")
        # per kernel compute check
        comp = mod.entry_computation()
        static_ops = {}
        for ins in comp.instrs:
            if ins.opcode in ("fusion", "custom-call", "copy", "sort", "scatter", "gather",
                              "dot", "convolution", "reduce", "transpose"):
                static_ops[ins.name] = device.op_time_us(
                    instr_flops(ins, comp, mod), kernel_bytes(ins, comp), dominant_dtype(ins, comp))
        kc = compute_kernel_check(kernels, args.steps, static_ops)
        out["compute_kernel_check"] = kc
        if kc:
            print(f"compute kernels: {kc['matched_ops']} matched; roofline predicted {kc['predicted_us']:.1f} us"
                  f" vs measured {kc['measured_us']:.1f} us (ratio {kc['ratio_total']:.2f}; per-op median "
                  f"{kc['ratio_median']:.2f}, p10 {kc['ratio_p10']:.2f}, p90 {kc['ratio_p90']:.2f})")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
