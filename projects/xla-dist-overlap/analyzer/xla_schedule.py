"""Read XLA's own latency-hiding-scheduler estimate.

``--xla_dump_latency_hiding_schedule=true`` (with ``--xla_dump_hlo_as_text``)
writes ``<module>.schedule.txt``, a text ``xla.ScheduleProto``. Each
``ComputationScheduleProto`` carries ``scheduler_statistics`` (wasted cycles per
collective kind = the exposed time *as the scheduler's latency estimator sees
it*) and ``cycles_per_microsecond`` of that estimator.
"""
from __future__ import annotations

import re

_FIELD = re.compile(r"^\s*([a-z_]+):\s*([-0-9.eE+]+)\s*$")


def parse_schedule_stats(text: str) -> list:
    """Returns one dict per computation schedule (statistics + cycles_per_us)."""
    out = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "scheduler_statistics {":
            stats = {}
            i += 1
            while i < len(lines) and lines[i].strip() != "}":
                m = _FIELD.match(lines[i])
                if m:
                    stats[m.group(1)] = float(m.group(2))
                i += 1
            # cycles_per_microsecond follows the statistics block
            j = i + 1
            while j < len(lines) and j < i + 5:
                m = _FIELD.match(lines[j])
                if m and m.group(1) == "cycles_per_microsecond":
                    stats["cycles_per_microsecond"] = float(m.group(2))
                    break
                j += 1
            out.append(stats)
        i += 1
    return out


def main_entry_stats(text: str) -> dict:
    """Statistics of the largest scheduled computation (the entry, in practice)."""
    stats = parse_schedule_stats(text)
    if not stats:
        return {}
    best = max(stats, key=lambda s: s.get("total_cycles", 0.0))
    cpu = best.get("cycles_per_microsecond", 1.0) or 1.0
    res = dict(best)
    res["total_us"] = best.get("total_cycles", 0.0) / cpu
    res["wasted_us"] = best.get("total_wasted_cycles", 0.0) / cpu
    res["n_computations"] = len(stats)
    return res
