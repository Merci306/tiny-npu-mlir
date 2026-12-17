#!/usr/bin/env python3
"""Run one (mesh, XLA flags) configuration of the MoE train step end to end.

1. compile + run in a fresh process (XLA flags are process global) with the
   HLO dump and a jax.profiler trace of --profile-steps steps,
2. keep the scheduled HLO (and the module before scheduling, for PGLE),
3. static analysis with the calibrated models and with XLA's T-shirt sizes,
4. measured exposure from the trace (analyzer/trace_compare.py),
5. write <out>/result.json with step time, memory, measured/static overlap and
   XLA's own LHS statistics, plus GPU occupancy by other processes.

Example:
    python experiments/run_config.py --name lhs --gpus 0,1,2,3 --mesh 4x1 \
        --flags "--xla_gpu_enable_latency_hiding_scheduler=true" --out-root results/sweep/4gpu_4x1
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from analyzer.cost_model import DeviceModel, LinkModel  # noqa: E402
from analyzer.hlo_parser import parse_module  # noqa: E402
from analyzer.hlo_stage_report import collect  # noqa: E402
from analyzer.parse_hlo_overlap import Analyzer  # noqa: E402
from analyzer.trace_compare import main as trace_compare_main  # noqa: E402

DUMP_FLAGS = ("--xla_dump_hlo_as_text --xla_dump_hlo_module_re=train_step|forward_step "
              "--xla_dump_hlo_pass_re=legalize-scheduling-annotations|latency-hiding-scheduler "
              "--xla_dump_disable_metadata=true --xla_syntax_sugar_async_ops=false "
              "--xla_dump_latency_hiding_schedule=true")


def gpu_occupancy(gpus: str, ours_only: bool = True) -> list:
    """Compute processes of other users/jobs on our GPUs (or on any GPU)."""
    try:
        uuids = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=30).stdout
        idx2uuid = dict(line.split(", ") for line in uuids.strip().splitlines())
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError, ValueError):
        return ["nvidia-smi unavailable"]
    ours = {idx2uuid.get(g.strip()) for g in gpus.split(",")}
    busy = []
    for line in apps.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if parts and (parts[0] in ours or not ours_only):
            gi = next((i for i, u in idx2uuid.items() if u == parts[0]), "?")
            busy.append(f"gpu{gi} pid={parts[1]} mem={parts[2]}")
    return busy


def scrub(flags: str) -> list:
    return re.sub(r"=(/|\.)[^\s]*", "=<path>", flags).split()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--gpus", required=True, help="CUDA_VISIBLE_DEVICES")
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--preset", default="gpu")
    ap.add_argument("--mode", default="train")
    ap.add_argument("--flags", default="", help="XLA flags under test")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--profile-steps", type=int, default=3)
    ap.add_argument("--device", default="rtx3090")
    ap.add_argument("--link", default="rtx3090_gpus0123")
    ap.add_argument("--note", default="")
    args = ap.parse_args(argv)

    out = os.path.join(args.out_root, args.name)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    raw = tempfile.mkdtemp(prefix="xdo_dump_")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = args.gpus
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["XLA_FLAGS"] = f"{args.flags} --xla_dump_to={raw} {DUMP_FLAGS}".strip()
    before = gpu_occupancy(args.gpus)
    elsewhere_before = [b for b in gpu_occupancy(args.gpus, ours_only=False) if b not in before]
    cmd = [sys.executable, os.path.join(REPO, "models", "moe_2d_shardy.py"), "--mesh", args.mesh,
           "--preset", args.preset, "--mode", args.mode, "--steps", str(args.steps),
           "--warmup", str(args.warmup), "--profile-dir", os.path.join(out, "prof"),
           "--profile-steps", str(args.profile_steps), "--out", os.path.join(out, "run_summary.json")]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    after = gpu_occupancy(args.gpus)
    elsewhere_after = [b for b in gpu_occupancy(args.gpus, ours_only=False) if b not in after]
    log = (proc.stdout + proc.stderr).replace(REPO, ".")
    with open(os.path.join(out, "run.log"), "w") as f:
        f.write(log)
    if proc.returncode != 0:
        print(log[-3000:])
        print(f"[{args.name}] FAILED rc={proc.returncode}")
        shutil.rmtree(raw, ignore_errors=True)
        return proc.returncode

    hlo_dir = os.path.join(out, "hlo")
    collect(raw, hlo_dir)
    shutil.rmtree(raw, ignore_errors=True)
    for f in glob.glob(os.path.join(hlo_dir, "0[1235]_*.hlo")):
        os.remove(f)  # keep 04 (before scheduling, for PGLE) and 06 (scheduled)

    with open(os.path.join(out, "run_summary.json")) as f:
        run = json.load(f)
    device = DeviceModel.load(args.device)
    link = LinkModel.load(args.link)
    with open(os.path.join(hlo_dir, "06_after_optimizations.hlo")) as f:
        mod = parse_module(f.read())
    m_ol = re.search(r"parallel_collective_overlap_limit=(\d+)", args.flags)
    streams = int(m_ol.group(1)) if m_ol else 1  # collectives XLA may keep in flight
    static = Analyzer(mod, device, link, comm_streams=streams).run()
    tshirt = Analyzer(mod, device, link, comm_streams=streams, xla_approx=True).run()
    with open(os.path.join(out, "static.json"), "w") as f:
        json.dump(static, f, indent=1)

    traces = glob.glob(os.path.join(out, "prof", "plugins", "profile", "*", "perfetto_trace.json.gz"))
    measured = None
    if traces:
        mj = os.path.join(out, "measured.json")
        trace_compare_main(["--trace", traces[0], "--steps", str(args.profile_steps),
                            "--hlo", os.path.join(hlo_dir, "06_after_optimizations.hlo"),
                            "--device", args.device, "--link", args.link, "--json", mj])
        with open(mj) as f:
            measured = json.load(f)
    lhs_stats = {}
    sp = os.path.join(hlo_dir, "xla_lhs_schedule_stats.json")
    if os.path.exists(sp):
        with open(sp) as f:
            lhs_stats = json.load(f)

    s = static["summary"]
    res = dict(
        name=args.name, note=args.note, gpus=args.gpus, mesh=args.mesh, preset=args.preset,
        mode=args.mode, flags=scrub(args.flags),
        command=re.sub(r"(=|\s)(/)[^\s]*", r"\1<path>", " ".join(
            ["python", "experiments/run_config.py"] + list(argv or sys.argv[1:]))),
        other_gpu_processes_before=before, other_gpu_processes_after=after,
        processes_on_other_gpus_before=elsewhere_before,
        processes_on_other_gpus_after=elsewhere_after,
        step_ms=run.get("step_ms"), tokens_per_s=run.get("tokens_per_s"),
        peak_bytes_in_use=(run.get("peak_bytes_in_use") or {}).get("max"),
        compiled_temp_bytes=run["compiled_memory"].get("temp_size_in_bytes"),
        static=dict(comm_us=s["comm_us"], exposed_us=s["exposed_comm_us"],
                    overlap=s["overlap_ratio"], upper_bound=s["overlap_upper_bound"],
                    compute_us=s["compute_us"], makespan_us=s["makespan_us"],
                    collectives=s["collectives"], async_collectives=s["async_collectives"],
                    payload_bytes=s["payload_bytes"]),
        static_xla_tshirt=dict(exposed_us=tshirt["summary"]["exposed_comm_us"],
                               overlap=tshirt["summary"]["overlap_ratio"]),
        xla_lhs=lhs_stats,
        measured=(measured or {}).get("measured", {}).get("mean"),
        compute_kernel_check=(measured or {}).get("compute_kernel_check"),
    )
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    m = res["measured"] or {}
    print(f"[{args.name}] step {res['step_ms']['median']:.2f} ms (spread {res['step_ms']['spread_pct']:.1f}%), "
          f"peak {res['peak_bytes_in_use']/2**20 if res['peak_bytes_in_use'] else float('nan'):.0f} MiB, "
          f"measured exposed {m.get('exposed_comm_us', float('nan'))/1e3:.2f} ms "
          f"overlap {m.get('overlap_ratio', float('nan'))*100:.1f}%, static overlap {s['overlap_ratio']*100:.1f}%, "
          f"other procs: {before or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
