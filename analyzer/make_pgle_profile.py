#!/usr/bin/env python3
"""Write a PGLE profile (text ``ProfiledInstructionsProto``) from a cost model
or from a measured trace, to drive XLA's latency hiding scheduler.

XLA:GPU reads ``--xla_gpu_pgle_profile_file_or_directory_path=<file>.pbtxt``
and wraps its default estimator in ``ProfileGuidedLatencyEstimator``: an
instruction found in the profile by name gets ``cost_us``; for an async pair
the entry of the ``*-start`` (or of the wrapped collective) is used as the
start->done latency. Entries without a module-fingerprint prefix apply to any
module, so a hand-made profile works without running the program first.

Sources
  --model     calibrated roofline (compute) + measured link table (collectives)
  --trace     measured kernel durations (what JAX's auto-PGLE would collect)

The input HLO must be the module *before* scheduling
(``04_before_scheduling.hlo`` from models/dump_spmd_hlo.sh), so instruction
names match what the scheduler sees.

Example:
    python analyzer/make_pgle_profile.py 04_before_scheduling.hlo --model \
        --device rtx3090 --link rtx3090_gpus0123 -o calibrated.pbtxt
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from collections import defaultdict

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analyzer.cost_model import DeviceModel, LinkModel  # noqa: E402
from analyzer.hlo_parser import parse_module  # noqa: E402
from analyzer.parse_hlo_overlap import (NOP_OPS, collective_instr, collective_payload,  # noqa: E402
                                        collective_role,
                                        dominant_dtype, instr_flops, kernel_bytes,
                                        parse_groups, wrapped_name)


def model_costs(mod, device: DeviceModel, link: LinkModel) -> dict:
    costs = {}
    skip = set()
    for comp in mod.computations.values():
        for ins in comp.instrs:
            if ins.opcode in ("async-start", "async-update", "async-done", "fusion", "call",
                              "while", "conditional", "reduce", "sort", "scatter", "map",
                              "reduce-window", "select-and-scatter", "all-reduce"):
                skip.update(ins.called())
    for comp in mod.computations.values():
        if comp.name in skip and not comp.is_entry:
            continue
        for ins in comp.instrs:
            if ins.opcode in NOP_OPS:
                continue
            kind, role = collective_role(ins, mod, comp)
            if kind is not None:
                if role not in ("start", "sync"):
                    continue
                n, stride = parse_groups(collective_instr(ins, mod), mod)
                t = link.time_us(kind, collective_payload(kind, ins, comp, n), n, stride)
                costs[ins.name] = t
                w = wrapped_name(ins, mod)
                if w != ins.name:
                    costs[w] = t
                continue
            if ins.opcode.endswith("-done") or ins.opcode.endswith("-update"):
                continue
            costs[ins.name] = device.op_time_us(instr_flops(ins, comp, mod), kernel_bytes(ins, comp),
                                                dominant_dtype(ins, comp))
    return costs


def trace_costs(mod, trace: str, steps: int) -> dict:
    from analyzer.trace_compare import _kernel_to_hlo, is_comm, load_trace

    names = set()
    for comp in mod.computations.values():
        for ins in comp.instrs:
            names.add(ins.name)
    per = defaultdict(lambda: defaultdict(float))  # name -> device -> us per step
    for k in load_trace(trace):
        key = k.hlo_op if k.hlo_op in names else _kernel_to_hlo(k.name)
        if key not in names:
            continue
        per[key][k.device] += k.dur / steps
    costs = {}
    for name, d in per.items():
        vals = list(d.values())
        # collectives: the fastest device approximates transfer time without peer skew
        costs[name] = min(vals) if is_comm_name(name) else statistics.median(vals)
    # async starts are looked up by their own name first
    for comp in mod.computations.values():
        for ins in comp.instrs:
            if ins.opcode == "async-start":
                w = wrapped_name(ins, mod)
                if w in costs and ins.name not in costs:
                    costs[ins.name] = costs[w]
    return costs


def is_comm_name(name: str) -> bool:
    return any(t in name for t in ("all-gather", "all_gather", "all-to-all", "all_to_all",
                                   "all-reduce", "reduce-scatter", "collective-permute"))


def write_pbtxt(costs: dict, path: str, comment: str = "") -> None:
    with open(path, "w") as f:
        if comment:
            for line in comment.splitlines():
                f.write(f"# {line}\n")
        for name in sorted(costs):
            f.write(f'costs {{ name: "{name}" cost_us: {costs[name]:.3f} }}\n')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hlo", help="module before scheduling (04_before_scheduling.hlo)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", action="store_true")
    src.add_argument("--trace", default=None)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--device", default="rtx3090")
    ap.add_argument("--link", default="rtx3090_gpus0123")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args(argv)
    with open(args.hlo) as f:
        mod = parse_module(f.read())
    if args.model:
        costs = model_costs(mod, DeviceModel.load(args.device), LinkModel.load(args.link))
        comment = f"calibrated cost model: device={args.device} link={args.link}"
    else:
        costs = trace_costs(mod, args.trace, args.steps)
        comment = f"measured kernel durations from {os.path.basename(args.trace)} ({args.steps} steps)"
    write_pbtxt(costs, args.out, comment)
    coll = sum(1 for n in costs if is_comm_name(n))
    print(f"wrote {len(costs)} costs ({coll} collective entries) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
