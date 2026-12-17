#!/usr/bin/env python3
"""Tables and figures from results/ (link sweeps and LHS flag sweeps).

    python experiments/report.py              # all topologies under results/sweep
Writes results/sweep/<topo>/summary.{csv,md} and results/figures/*.png.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(REPO, "results", "figures")

# reference palette (light mode), categorical slots in fixed order
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _style(ax):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def load_sweep(topo_dir: str) -> list:
    rows = []
    for p in sorted(glob.glob(os.path.join(topo_dir, "*", "result.json"))):
        with open(p) as f:
            r = json.load(f)
        m = r.get("measured") or {}
        st = r["static"]
        lhs = r.get("xla_lhs") or {}
        rows.append(dict(
            name=r["name"], note=r.get("note", ""),
            step_ms=r["step_ms"]["median"], step_p10=r["step_ms"]["p10"], step_p90=r["step_ms"]["p90"],
            step_spread_pct=r["step_ms"]["spread_pct"],
            peak_mib=(r["peak_bytes_in_use"] or 0) / 2 ** 20,
            temp_mib=(r["compiled_temp_bytes"] or 0) / 2 ** 20,
            meas_comm_ms=m.get("comm_busy_us", float("nan")) / 1e3,
            meas_exposed_ms=m.get("exposed_comm_us", float("nan")) / 1e3,
            meas_overlap=m.get("overlap_ratio", float("nan")),
            static_comm_ms=st["comm_us"] / 1e3, static_exposed_ms=st["exposed_us"] / 1e3,
            static_overlap=st["overlap"], static_makespan_ms=st["makespan_us"] / 1e3,
            tshirt_exposed_ms=r["static_xla_tshirt"]["exposed_us"] / 1e3,
            xla_lhs_wasted_ms=(lhs.get("wasted_us", float("nan")) / 1e3) if lhs else float("nan"),
            xla_lhs_mem_peak_mib=(lhs.get("memory_pressure_peak", float("nan")) / 2 ** 20) if lhs else float("nan"),
            async_collectives=st["async_collectives"], collectives=st["collectives"],
            other_procs="; ".join(r.get("other_gpu_processes_before", []) +
                                  r.get("other_gpu_processes_after", [])) or "none",
        ))
    return rows


def write_tables(topo_dir: str, rows: list) -> None:
    if not rows:
        return
    keys = list(rows[0])
    with open(os.path.join(topo_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    cols = [("name", "config", "{}"), ("step_ms", "step ms (median)", "{:.1f}"),
            ("step_spread_pct", "spread %", "{:.1f}"), ("peak_mib", "peak MiB", "{:.0f}"),
            ("meas_exposed_ms", "measured exposed ms", "{:.1f}"),
            ("meas_overlap", "measured overlap", "{:.0%}"),
            ("static_exposed_ms", "static exposed ms", "{:.1f}"),
            ("tshirt_exposed_ms", "XLA T-shirt exposed", "{:.1f}"),
            ("xla_lhs_wasted_ms", "XLA LHS wasted", "{:.1f}"),
            ("async_collectives", "async/total", "{}"), ("other_procs", "other GPU procs", "{}")]
    lines = ["| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        vals = []
        for k, _, fmt in cols:
            v = r[k]
            if k == "async_collectives":
                v = f"{r['async_collectives']}/{r['collectives']}"
                vals.append(v)
                continue
            try:
                vals.append(fmt.format(v) if v == v else "n/a")
            except (ValueError, TypeError):
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    with open(os.path.join(topo_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def pareto(points):
    """Indices of non-dominated points (minimise both coordinates)."""
    keep = []
    for i, (x, y) in enumerate(points):
        if not any((x2 <= x and y2 <= y) and (x2 < x or y2 < y) for j, (x2, y2) in enumerate(points)
                   if j != i):
            keep.append(i)
    return sorted(keep, key=lambda i: points[i][0])


def group_of(name: str) -> int:
    if name.startswith(("sync", "default")):
        return 0
    if "slop" in name:
        return 1
    return 2


GROUPS = ["no LHS (sync / default)", "LHS, memory limit swept (slop %)",
          "LHS, estimator / overlap variants"]


def plot_pareto(topo: str, rows: list) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in rows if r["peak_mib"] > 0 and r["meas_exposed_ms"] == r["meas_exposed_ms"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    fig.patch.set_facecolor("white")
    for ax, key, ylabel in ((axes[0], "meas_exposed_ms", "measured exposed communication per step (ms)"),
                            (axes[1], "step_ms", "step time, median of 20 (ms)")):
        _style(ax)
        pts = [(r["peak_mib"], r[key]) for r in rows]
        front = pareto(pts)
        fx = [pts[i][0] for i in front]
        fy = [pts[i][1] for i in front]
        ax.plot(fx, fy, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1,
                label="Pareto front")
        for g in range(3):
            sel = [r for r in rows if group_of(r["name"]) == g]
            if not sel:
                continue
            ax.scatter([r["peak_mib"] for r in sel], [r[key] for r in sel], s=46, color=SLOTS[g],
                       edgecolors="white", linewidths=2, zorder=3, label=GROUPS[g])
            if key == "step_ms":
                for r in sel:
                    ax.plot([r["peak_mib"]] * 2, [r["step_p10"], r["step_p90"]], color=SLOTS[g],
                            linewidth=2, zorder=2, solid_capstyle="round")
        labelled = set(front) | {i for i, r in enumerate(rows) if r["name"] in ("default", "lhs")}
        placed = []
        for i in sorted(labelled, key=lambda i: rows[i][key]):
            r = rows[i]
            dy = 4
            # nudge labels that would sit on top of an earlier one
            for (px, py) in placed:
                if abs(px - r["peak_mib"]) < 120 and abs(py - r[key]) < 0.04 * (ax.get_ylim()[1] or 1):
                    dy -= 11
            placed.append((r["peak_mib"], r[key]))
            ax.annotate(r["name"], (r["peak_mib"], r[key]), textcoords="offset points", xytext=(6, dy),
                        fontsize=7, color=INK)
        ax.set_xlabel("peak device memory in use, max over GPUs (MiB)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=8, labelcolor=INK)
    fig.text(0.01, 0.01, f"{topo}: each point is one XLA flag configuration (results/sweep/{topo}). "
             "Bars in the right panel span p10-p90 of 20 steps.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, f"pareto_{topo}.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def plot_model_accuracy(all_rows: dict) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=150)
    fig.patch.set_facecolor("white")
    _style(ax)
    xs, ys, ts = [], [], []
    for rows in all_rows.values():
        for r in rows:
            if r["meas_exposed_ms"] == r["meas_exposed_ms"]:
                xs.append(r["meas_exposed_ms"])
                ys.append(r["static_exposed_ms"])
                ts.append(r["tshirt_exposed_ms"])
    for d in glob.glob(os.path.join(REPO, "results", "sweep", "*_repeats")):
        for p in sorted(glob.glob(os.path.join(d, "*__r*", "result.json"))):
            with open(p) as f:
                r = json.load(f)
            if r.get("measured"):
                xs.append(r["measured"]["exposed_comm_us"] / 1e3)
                ys.append(r["static"]["exposed_us"] / 1e3)
                ts.append(r["static_xla_tshirt"]["exposed_us"] / 1e3)
    mae = lambda pred: sum(abs(a - b) for a, b in zip(pred, xs)) / max(1, len(xs))  # noqa: E731
    hi = max(xs + ys + ts) * 1.05 if xs else 1
    ax.plot([0, hi], [0, hi], color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1, label="y = x")
    ax.scatter(xs, ys, s=46, color=SLOTS[0], edgecolors="white", linewidths=2, zorder=3,
               label=f"calibrated model (this repo), MAE {mae(ys):.1f} ms")
    ax.scatter(xs, ts, s=46, color=SLOTS[1], edgecolors="white", linewidths=2, zorder=3,
               label=f"XLA T-shirt estimator (1 unit = 1 us), MAE {mae(ts):.1f} ms")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("measured exposed communication per step (ms)")
    ax.set_ylabel("predicted exposed communication per step (ms)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.text(0.01, 0.01, f"Same scheduled HLO, two cost models; {len(xs)} runs on 2x RTX 3090 "
             "(sweep + interleaved repeats).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, "model_vs_measured_exposed.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def plot_linkbw() -> str | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = [("linkbw_gpus01.json", "GPUs 0,1 (same PCIe switch)"),
              ("linkbw_gpus02.json", "GPUs 0,2 (different host bridges)"),
              ("linkbw_mesh2x2_dp.json", "2x2 mesh, dp axis (pairs 0-2 and 1-3 at once)"),
              ("linkbw_gpus0123.json", "GPUs 0-3, one group of 4")]
    data = []
    for fn, label in series:
        p = os.path.join(REPO, "results", "linkbw", fn)
        if os.path.exists(p):
            with open(p) as f:
                data.append((label, json.load(f)["results"]))
    if not data:
        return None
    ops = [("all_gather", "all-gather"), ("all_to_all", "all-to-all"), ("all_reduce", "all-reduce")]
    top = max(r["busbw_GBps"] for _, res in data for r in res if r["op"] in dict(ops)) * 1.08
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), dpi=150, sharey=True)
    fig.patch.set_facecolor("white")
    for ax, (op, title) in zip(axes, ops):
        _style(ax)
        for k, (label, res) in enumerate(data):
            pts = sorted((r["size_bytes"], r["busbw_GBps"]) for r in res if r["op"] == op)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SLOTS[k], linewidth=2,
                    solid_joinstyle="round", solid_capstyle="round", label=label)
            ax.scatter([pts[-1][0]], [pts[-1][1]], s=30, color=SLOTS[k], edgecolors="white",
                       linewidths=2, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("per-rank buffer (bytes, nccl-tests convention)")
        ax.set_ylim(0, top)
    axes[0].set_ylabel("bus bandwidth (GB/s)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=8, labelcolor=INK)
    fig.text(0.01, 0.01, "4x RTX 3090, PCIe gen3 x16, P2P disabled by the driver: NCCL uses SHM through "
             "host memory. Measured through JAX/XLA (bench/collective_bw.py).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, "link_busbw.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def model_accuracy(all_rows: dict, repeat_dirs: list) -> dict:
    """Error of the static estimates against the measured exposed time."""
    pts = []
    for rows in all_rows.values():
        for r in rows:
            if r["meas_exposed_ms"] == r["meas_exposed_ms"]:
                pts.append((r["name"], r["meas_exposed_ms"], r["static_exposed_ms"], r["tshirt_exposed_ms"],
                            r["xla_lhs_wasted_ms"]))
    for d in repeat_dirs:
        for p in sorted(glob.glob(os.path.join(d, "*__r*", "result.json"))):
            with open(p) as f:
                r = json.load(f)
            if r.get("measured"):
                lhs = r.get("xla_lhs") or {}
                pts.append((r["name"], r["measured"]["exposed_comm_us"] / 1e3, r["static"]["exposed_us"] / 1e3,
                            r["static_xla_tshirt"]["exposed_us"] / 1e3,
                            lhs.get("wasted_us", float("nan")) / 1e3 if lhs else float("nan")))

    def stats(i):
        errs = [abs(p[i] - p[1]) for p in pts if p[i] == p[i]]
        return dict(n=len(errs), mae_ms=sum(errs) / len(errs) if errs else None,
                    max_abs_err_ms=max(errs) if errs else None)

    out = dict(runs=len(pts), calibrated=stats(2), xla_tshirt_emulated=stats(3),
               xla_lhs_reported_wasted=stats(4),
               note="absolute error of predicted vs measured exposed communication per step (ms); "
                    "XLA's reported 'wasted' exists only for runs where the LHS ran")
    with open(os.path.join(REPO, "results", "sweep", "model_accuracy.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def main() -> int:
    all_rows = {}
    repeat_dirs = []
    for topo_dir in sorted(glob.glob(os.path.join(REPO, "results", "sweep", "*"))):
        if not os.path.isdir(topo_dir):
            continue
        topo = os.path.basename(topo_dir)
        if topo.endswith("_repeats"):
            repeat_dirs.append(topo_dir)
            continue
        rows = load_sweep(topo_dir)
        if not rows:
            continue
        write_tables(topo_dir, rows)
        all_rows[topo] = rows
        print("wrote", plot_pareto(topo, rows))
    if all_rows:
        print("wrote", plot_model_accuracy(all_rows))
        print("model accuracy:", json.dumps(model_accuracy(all_rows, repeat_dirs)))
    print("wrote", plot_linkbw())
    return 0


if __name__ == "__main__":
    sys.exit(main())
