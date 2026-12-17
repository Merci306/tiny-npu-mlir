#!/usr/bin/env python3
"""Recompute the static estimates of stored runs with the current analyzer.

    python experiments/reanalyze.py results/sweep/2gpu_2x1 results/sweep/2gpu_2x1_repeats

For every <dir>/<config>/hlo/06_after_optimizations.hlo it rewrites
static.json and the "static" / "static_xla_tshirt" fields of result.json
(measurements are untouched). The link model is read from result.json's
command (--link), defaulting to the 4-GPU table.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from analyzer.cost_model import DeviceModel, LinkModel  # noqa: E402
from analyzer.hlo_parser import parse_module  # noqa: E402
from analyzer.parse_hlo_overlap import Analyzer  # noqa: E402


def main(argv=None) -> int:
    roots = (argv if argv is not None else sys.argv[1:])
    n = 0
    for root in roots:
        for res_path in sorted(glob.glob(os.path.join(root, "*", "result.json"))):
            d = os.path.dirname(res_path)
            hlo = os.path.join(d, "hlo", "06_after_optimizations.hlo")
            if not os.path.exists(hlo):
                continue
            with open(res_path) as f:
                res = json.load(f)
            m = re.search(r"--link[= ](\S+)", res.get("command", ""))
            link = LinkModel.load(m.group(1) if m else "rtx3090_gpus0123")
            m = re.search(r"--device[= ](\S+)", res.get("command", ""))
            device = DeviceModel.load(m.group(1) if m else "rtx3090")
            flags = " ".join(res.get("flags", []))
            m = re.search(r"parallel_collective_overlap_limit=(\d+)", flags)
            streams = int(m.group(1)) if m else 1
            with open(hlo) as f:
                mod = parse_module(f.read())
            static = Analyzer(mod, device, link, comm_streams=streams).run()
            tshirt = Analyzer(mod, device, link, comm_streams=streams, xla_approx=True).run()
            with open(os.path.join(d, "static.json"), "w") as f:
                json.dump(static, f, indent=1)
            s = static["summary"]
            res["static"] = dict(comm_us=s["comm_us"], exposed_us=s["exposed_comm_us"],
                                 overlap=s["overlap_ratio"], upper_bound=s["overlap_upper_bound"],
                                 compute_us=s["compute_us"], makespan_us=s["makespan_us"],
                                 collectives=s["collectives"], async_collectives=s["async_collectives"],
                                 payload_bytes=s["payload_bytes"])
            res["static_xla_tshirt"] = dict(exposed_us=tshirt["summary"]["exposed_comm_us"],
                                            overlap=tshirt["summary"]["overlap_ratio"])
            with open(res_path, "w") as f:
                json.dump(res, f, indent=1)
            # refresh the per-collective predictions stored next to the
            # measurement, if the raw trace is still on this machine
            traces = glob.glob(os.path.join(d, "prof", "plugins", "profile", "*", "perfetto_trace.json.gz"))
            if traces:
                from analyzer.trace_compare import main as trace_compare_main
                steps = re.search(r"--profile-steps[= ](\d+)", res.get("command", ""))
                trace_compare_main(["--trace", traces[0], "--steps", steps.group(1) if steps else "3",
                                    "--hlo", hlo, "--device", device.name, "--link", link.name,
                                    "--json", os.path.join(d, "measured.json")])
            n += 1
    print(f"re-analysed {n} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
