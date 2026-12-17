#!/usr/bin/env python3
"""Sweep latency-hiding-scheduler related XLA:GPU flags for one topology.

Each configuration runs in a fresh process through experiments/run_config.py.
After the plain LHS run, two PGLE profiles are generated from its
pre-scheduling HLO and fed back to the scheduler:
  pgle_model : calibrated roofline + measured link table (no profiling run needed)
  pgle_trace : measured kernel durations of the LHS run (what auto-PGLE collects)

Example (2 GPUs on one PCIe switch, EP=2):
    python experiments/sweep_lhs.py --gpus 0,1 --mesh 2x1 --link rtx3090_gpus01 \
        --out-root results/sweep/2gpu_2x1
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LHS = "--xla_gpu_enable_latency_hiding_scheduler=true"


def configs(out_root: str) -> list:
    lhs_dir = os.path.join(out_root, "lhs")
    pm = os.path.abspath(os.path.join(lhs_dir, "pgle_model.pbtxt"))
    pt = os.path.abspath(os.path.join(lhs_dir, "pgle_trace.pbtxt"))
    c = [
        ("sync", "--xla_gpu_disable_async_collectives=ALLCOLLECTIVES", "all collectives synchronous"),
        ("default", "", "JAX/XLA defaults (LHS off on sm_86)"),
        ("lhs", LHS, "LHS, T-shirt estimator, slop 95"),
    ]
    for s in (1, 2, 5, 10, 15, 20, 30):
        c.append((f"lhs_slop{s}", f"{LHS} --xla_gpu_memory_limit_slop_factor={s}",
                  f"LHS, memory limit = {s}% of (0.8*HBM - I/O)"))
    c += [
        ("lhs_overlap2", f"{LHS} --xla_gpu_experimental_parallel_collective_overlap_limit=2",
         "LHS, 2 collectives in flight"),
        ("lhs_analytical", f"{LHS} --xla_gpu_enable_analytical_latency_estimator=true",
         "LHS, XLA analytical latency estimator"),
        ("lhs_pgle_model", f"{LHS} --xla_gpu_pgle_profile_file_or_directory_path={pm}",
         "LHS + PGLE profile from the calibrated model"),
        ("lhs_pgle_trace", f"{LHS} --xla_gpu_pgle_profile_file_or_directory_path={pt}",
         "LHS + PGLE profile from measured kernel times"),
    ]
    for s in (5, 10):
        c.append((f"lhs_pgle_model_slop{s}",
                  f"{LHS} --xla_gpu_pgle_profile_file_or_directory_path={pm} "
                  f"--xla_gpu_memory_limit_slop_factor={s}",
                  f"LHS + calibrated PGLE, slop {s}"))
    # repeats to measure run-to-run drift between processes
    c += [("default_r2", "", "repeat"), ("lhs_r2", LHS, "repeat"),
          ("lhs_pgle_model_r2", f"{LHS} --xla_gpu_pgle_profile_file_or_directory_path={pm}", "repeat")]
    return c


def make_profiles(out_root: str, link: str, device: str, steps: int) -> None:
    lhs_dir = os.path.join(out_root, "lhs")
    hlo = os.path.join(lhs_dir, "hlo", "04_before_scheduling.hlo")
    py = sys.executable
    subprocess.run([py, os.path.join(REPO, "analyzer", "make_pgle_profile.py"), hlo, "--model",
                    "--device", device, "--link", link, "-o", os.path.join(lhs_dir, "pgle_model.pbtxt")],
                   check=True)
    traces = glob.glob(os.path.join(lhs_dir, "prof", "plugins", "profile", "*", "perfetto_trace.json.gz"))
    if traces:
        subprocess.run([py, os.path.join(REPO, "analyzer", "make_pgle_profile.py"), hlo, "--trace",
                        traces[0], "--steps", str(steps), "-o", os.path.join(lhs_dir, "pgle_trace.pbtxt")],
                       check=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--link", required=True)
    ap.add_argument("--device", default="rtx3090")
    ap.add_argument("--preset", default="gpu")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--only", default=None, help="comma separated subset of config names")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--profile-steps", type=int, default=3)
    args = ap.parse_args(argv)
    only = set(args.only.split(",")) if args.only else None
    os.makedirs(args.out_root, exist_ok=True)
    failed = []
    for name, flags, note in configs(args.out_root):
        if only and name not in only:
            continue
        if "pgle" in name and not os.path.exists(os.path.join(args.out_root, "lhs", "pgle_model.pbtxt")):
            make_profiles(args.out_root, args.link, args.device, args.profile_steps)
        cmd = [sys.executable, os.path.join(REPO, "experiments", "run_config.py"), "--name", name,
               "--gpus", args.gpus, "--mesh", args.mesh, "--preset", args.preset,
               f"--flags={flags}", "--out-root", args.out_root, "--steps", str(args.steps),
               "--profile-steps", str(args.profile_steps), "--device", args.device,
               "--link", args.link, f"--note={note}"]
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            failed.append(name)
        if name == "lhs":
            make_profiles(args.out_root, args.link, args.device, args.profile_steps)
    print("failed:", failed or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
