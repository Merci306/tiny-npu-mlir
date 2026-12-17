#!/usr/bin/env python3
"""Collect the HLO stage dumps of one compile and report what changed.

    python analyzer/hlo_stage_report.py collect RAW_XLA_DUMP_DIR OUT_DIR
    python analyzer/hlo_stage_report.py report OUT_DIR

``collect`` copies (sanitised: no metadata / source paths) the stages

    01_before_optimizations.hlo     input to XLA, sharding annotations only
    02_after_shardy_propagation.hlo shardings propagated by Shardy, unpartitioned
    03_after_spmd_partitioning.hlo  per-device program with collectives
    04_before_scheduling.hlo        right before the scheduler (GPU)
    05_after_lhs.hlo                right after the latency hiding scheduler (GPU, if run)
    06_after_optimizations.hlo      final scheduled module (input of parse_hlo_overlap.py)

plus ``xla_lhs_schedule_stats.json`` from the LHS schedule dump, and writes
``stages_report.txt``: per stage collective/copy counts, and in the partitioned
module the redundancy candidates (duplicate collectives, gather-then-slice,
all-reduce-then-slice, copies feeding collectives).
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analyzer.hlo_parser import parse_module, sanitize_hlo_text  # noqa: E402
from analyzer.parse_hlo_overlap import (collective_instr, collective_payload,  # noqa: E402
                                         collective_role, parse_groups)
from analyzer.xla_schedule import main_entry_stats  # noqa: E402

STAGES = [
    ("01_before_optimizations.hlo", [r"\.before_optimizations\.txt$"]),
    ("02_after_shardy_propagation.hlo", [r"after_shardy-xla\.before_"]),
    ("03_after_spmd_partitioning.hlo", [r"\.after_spmd_partitioner\.txt$", r"after_spmd-partitioning\.before_"]),
    ("04_before_scheduling.hlo", [r"before_latency-hiding-scheduler\.txt$",
                                  r"latency-hiding-scheduler\.after_pipeline-start\.",
                                  r"pre-scheduling-passes\..*before_pipeline-end"]),
    ("05_after_lhs.hlo", [r"after_latency-hiding-scheduler\.before_"]),
    ("06_after_optimizations.hlo", [r"after_optimizations\.txt$"]),
]


def _pick(files, patterns):
    for pat in patterns:
        hits = sorted(f for f in files if re.search(pat, os.path.basename(f)))
        if hits:
            return hits[-1] if "pre-scheduling" in pat else hits[0]
    return None


def collect(raw: str, out: str, module_re: str = r"train_step|forward_step") -> list:
    files = [f for f in glob.glob(os.path.join(raw, "*")) if re.search(module_re, os.path.basename(f))]
    files = [f for f in files if f.endswith(".txt") and "buffer-assignment" not in f
             and "memory-usage" not in f and "live-range" not in f and "thunk" not in f]
    os.makedirs(out, exist_ok=True)
    written = []
    for name, pats in STAGES:
        src = _pick(files, pats)
        if src is None:
            continue
        with open(src) as f:
            txt = sanitize_hlo_text(f.read())
        with open(os.path.join(out, name), "w") as f:
            f.write(txt)
        written.append(name)
    sched = [f for f in glob.glob(os.path.join(raw, "*schedule.txt"))
             if re.search(module_re, os.path.basename(f))]
    if sched:
        with open(sched[0]) as f:
            stats = main_entry_stats(f.read())
        with open(os.path.join(out, "xla_lhs_schedule_stats.json"), "w") as f:
            json.dump(stats, f, indent=1)
        written.append("xla_lhs_schedule_stats.json")
    return written


def _async_wrapped_computations(mod) -> set:
    wrapped = set()
    for comp in mod.computations.values():
        for ins in comp.instrs:
            if ins.opcode in ("async-start", "async-update", "async-done"):
                wrapped.update(ins.called())
    return wrapped


def stage_counts(text: str) -> dict:
    mod = parse_module(text)
    kinds = Counter()
    payload = Counter()
    copies, copy_bytes, instrs = 0, 0, 0
    skip = _async_wrapped_computations(mod)
    for comp in mod.computations.values():
        if comp.name in skip:
            continue  # the collective inside is counted at its async-start
        for ins in comp.instrs:
            instrs += 1
            k, role = collective_role(ins, mod, comp)
            if k is not None and role in ("sync", "start"):
                tag = k + (" (async)" if role == "start" else "")
                kinds[tag] += 1
                n, _ = parse_groups(collective_instr(ins, mod), mod)
                payload[k] += collective_payload(k, ins, comp, n)
            if ins.opcode == "copy":
                copies += 1
                copy_bytes += ins.shape.bytes()
    return dict(instructions=instrs, collectives=dict(kinds), payload_bytes=dict(payload),
                copies=copies, copy_bytes=copy_bytes)


def redundancy(text: str) -> list:
    """Redundancy candidates in a partitioned (unscheduled) module."""
    mod = parse_module(text)
    notes = []
    for comp in mod.computations.values():
        users = defaultdict(list)
        for ins in comp.instrs:
            for o in ins.operands:
                users[o].append(ins)
        seen = {}
        for ins in comp.instrs:
            k, role = collective_role(ins, mod, comp)
            if k is None or role not in ("sync", "start"):
                continue
            key = (ins.opcode, tuple(ins.operands), ins.attrs.get("replica_groups"),
                   ins.attrs.get("dimensions"))
            if key in seen:
                notes.append(f"duplicate {k}: {ins.name} == {seen[key]} (same operands/groups)")
            else:
                seen[key] = ins.name
            us = users.get(ins.name, [])
            if k == "all-gather" and us and all(u.opcode in ("dynamic-slice", "slice") for u in us):
                notes.append(f"all-gather {ins.name} is only sliced afterwards "
                             f"({', '.join(u.name for u in us)}): gathers data that is dropped")
            if k == "all-reduce" and us and all(u.opcode in ("dynamic-slice", "slice") for u in us):
                notes.append(f"all-reduce {ins.name} is only sliced afterwards: reduce-scatter candidate")
            for o in ins.operands:
                src = comp.by_name.get(o)
                if src is not None and src.opcode in ("copy", "transpose"):
                    notes.append(f"{k} {ins.name} consumes {src.opcode} {src.name} "
                                 f"({src.shape.bytes()/2**20:.2f} MiB) -- layout change before the collective")
    return notes


def report(out: str) -> str:
    lines = []
    for name, _ in STAGES:
        p = os.path.join(out, name)
        if not os.path.exists(p):
            continue
        with open(p) as f:
            c = stage_counts(f.read())
        coll = ", ".join(f"{k}={v}" for k, v in sorted(c["collectives"].items())) or "none"
        pay = sum(c["payload_bytes"].values()) / 2**20
        lines.append(f"{name:34s} instrs={c['instructions']:5d}  copies={c['copies']:3d} "
                     f"({c['copy_bytes']/2**20:.1f} MiB)  collective payload={pay:.1f} MiB  [{coll}]")
    p = os.path.join(out, "03_after_spmd_partitioning.hlo")
    if os.path.exists(p):
        with open(p) as f:
            notes = redundancy(f.read())
        lines.append("")
        lines.append(f"redundancy candidates in 03_after_spmd_partitioning.hlo: {len(notes)}")
        lines += ["  - " + n for n in notes[:60]]
    p = os.path.join(out, "xla_lhs_schedule_stats.json")
    if os.path.exists(p):
        with open(p) as f:
            s = json.load(f)
        lines.append("")
        lines.append("XLA latency-hiding-scheduler estimate (its own cost model): "
                     f"total {s.get('total_us', 0):.0f} us, wasted (exposed) {s.get('wasted_us', 0):.0f} us, "
                     f"memory_pressure_peak {s.get('memory_pressure_peak', 0)/2**20:.1f} MiB, "
                     f"cycles_per_us={s.get('cycles_per_microsecond')}")
        for k, v in sorted(s.items()):
            if k.endswith("_wasted_cycles") and v and k != "total_wasted_cycles":
                lines.append(f"  {k}: {v:.0f}")
    txt = "\n".join(lines) + "\n"
    with open(os.path.join(out, "stages_report.txt"), "w") as f:
        f.write(txt)
    return txt


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) >= 3 and argv[0] == "collect":
        written = collect(argv[1], argv[2])
        print("collected:", ", ".join(written))
        print(report(argv[2]))
        return 0
    if len(argv) >= 2 and argv[0] == "report":
        print(report(argv[1]))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
