#!/usr/bin/env python3
"""Interleaved repeats (ABCD ABCD ...) of selected configurations.

A single process per configuration is noisy on a shared machine: drift between
processes (clocks, other jobs, autotuning picking different kernels) moved the
same configuration by 5-6 % in the first sweep. Interleaving rounds spreads
that drift evenly over the configurations; the summary reports the median and
the min-max range across rounds.

Example:
    python experiments/repeat_interleaved.py --gpus 0,1 --mesh 2x1 --link rtx3090_gpus01 \
        --profiles results/sweep/2gpu_2x1/lhs --rounds 3 --out-root results/sweep/2gpu_2x1_repeats
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LHS = "--xla_gpu_enable_latency_hiding_scheduler=true"


def configs(profiles: str) -> list:
    pm = os.path.abspath(os.path.join(profiles, "pgle_model.pbtxt"))
    pt = os.path.abspath(os.path.join(profiles, "pgle_trace.pbtxt"))
    return [
        ("sync", "--xla_gpu_disable_async_collectives=ALLCOLLECTIVES"),
        ("default", ""),
        ("lhs", LHS),
        ("lhs_pgle_model", f"{LHS} --xla_gpu_pgle_profile_file_or_directory_path={pm}"),
        ("lhs_pgle_trace", f"{LHS} --xla_gpu_pgle_profile_file_or_directory_path={pt}"),
        ("lhs_slop15", f"{LHS} --xla_gpu_memory_limit_slop_factor=15"),
        ("lhs_slop20", f"{LHS} --xla_gpu_memory_limit_slop_factor=20"),
    ]


def summarize(out_root: str) -> list:
    by = {}
    for p in sorted(glob.glob(os.path.join(out_root, "*__r*", "result.json"))):
        with open(p) as f:
            r = json.load(f)
        name = r["name"].split("__r")[0]
        by.setdefault(name, []).append(r)
    rows = []
    for name, rs in by.items():
        steps = [r["step_ms"]["median"] for r in rs]
        exp = [r["measured"]["exposed_comm_us"] / 1e3 for r in rs if r.get("measured")]
        peak = [r["peak_bytes_in_use"] / 2 ** 20 for r in rs if r.get("peak_bytes_in_use")]
        st = [r["static"]["exposed_us"] / 1e3 for r in rs]
        others = sorted({x for r in rs for x in r.get("processes_on_other_gpus_before", []) +
                         r.get("processes_on_other_gpus_after", [])})
        rows.append(dict(config=name, rounds=len(rs),
                         step_ms_median=statistics.median(steps), step_ms_min=min(steps),
                         step_ms_max=max(steps),
                         exposed_ms_median=statistics.median(exp) if exp else None,
                         exposed_ms_min=min(exp) if exp else None, exposed_ms_max=max(exp) if exp else None,
                         static_exposed_ms_median=statistics.median(st),
                         peak_mib_median=statistics.median(peak) if peak else None,
                         peak_mib_min=min(peak) if peak else None, peak_mib_max=max(peak) if peak else None,
                         processes_on_other_gpus=others))
    with open(os.path.join(out_root, "summary.json"), "w") as f:
        json.dump(rows, f, indent=1)
    lines = ["| config | rounds | step ms median [min-max] | measured exposed ms median [min-max] | "
             "static exposed ms | peak MiB median [min-max] | jobs on other GPUs |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['config']} | {r['rounds']} | {r['step_ms_median']:.1f} [{r['step_ms_min']:.1f}-{r['step_ms_max']:.1f}] | "
            f"{r['exposed_ms_median']:.1f} [{r['exposed_ms_min']:.1f}-{r['exposed_ms_max']:.1f}] | "
            f"{r['static_exposed_ms_median']:.1f} | {r['peak_mib_median']:.0f} [{r['peak_mib_min']:.0f}-{r['peak_mib_max']:.0f}] | "
            f"{len(r['processes_on_other_gpus'])} observed |")
    with open(os.path.join(out_root, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--link", required=True)
    ap.add_argument("--profiles", required=True, help="dir with pgle_model.pbtxt / pgle_trace.pbtxt")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.summarize_only:
        for k in range(1, args.rounds + 1):
            for name, flags in configs(args.profiles):
                subprocess.run([sys.executable, os.path.join(REPO, "experiments", "run_config.py"),
                                "--name", f"{name}__r{k}", "--gpus", args.gpus, "--mesh", args.mesh,
                                f"--flags={flags}", "--out-root", args.out_root, "--link", args.link,
                                f"--note=interleaved round {k}"])
    summarize(args.out_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
