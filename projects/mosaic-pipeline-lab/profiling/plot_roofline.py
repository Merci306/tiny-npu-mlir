"""Figures + markdown tables from the measurements in results/.

    python profiling/plot_roofline.py --tag sm120 --tag sm86

For every tag it reads ``results/peak_<tag>_r*.json`` (ceiling = best round),
``results/sweep_{main,skew,stages,quant}_<tag>.json`` and
``results/boundary_<tag>.json`` and writes

* ``results/figures/climb_<tag>.png``     % of roofline vs tokens per version
* ``results/figures/roofline_<tag>.png``  arithmetic intensity vs TFLOP/s
* ``results/figures/skew_<tag>.png``      routing skew
* ``results/figures/stages_<tag>.png``    pipeline-depth ablation
* ``results/summary_<tag>.md``            the tables quoted in README/RFC

"% of roofline" = max(FLOPs / peak_flops, bytes_min / peak_bw) / time, with
both peaks measured by profiling/peak_bench.py.  A ratio between two
variants is called significant only if it differs from 1 by more than the
larger of the two spreads ((p90 - p10) / median).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

# Categorical slots in fixed order (validated default palette); colour
# follows the entity in every figure.
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
        "#6a4ce2", "#ec4647"]
COLOR = {"v1": SLOT[0], "v2": SLOT[1], "v3": SLOT[2],
         "v4_fused_bias_silu": SLOT[3], "ragged_dot": SLOT[4],
         "per_expert_dot": SLOT[5], "dense_dot": SLOT[6],
         "v3_xla_bias_silu": SLOT[7]}
MARKER = {"v1": "o", "v2": "s", "v3": "D", "v4_fused_bias_silu": "^",
          "ragged_dot": "v", "per_expert_dot": "P", "dense_dot": "X",
          "v3_xla_bias_silu": "<"}
LABEL = {"v1": "v1 naive", "v2": "v2 schedule+tiles", "v3": "v3 pipelined",
         "v3_kernel_only": "v3 (schedule precomputed)",
         "v4_fused_bias_silu": "v4 fused bias+SiLU",
         "v3_xla_bias_silu": "v3 + XLA bias+SiLU", "ragged_dot": "lax.ragged_dot",
         "per_expert_dot": "per-expert jnp.dot", "dense_dot": "dense jnp.dot"}
ORDINAL = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GPU_NAME = {"sm86": "RTX 3090 (sm_86)", "sm120": "RTX 5090 (sm_120)"}


def _load(path):
  with open(path) as f:
    return json.load(f)


def load_peak(tag):
  rounds = [_load(p) for p in sorted(glob.glob(
      os.path.join(RES, f"peak_{tag}_r*.json")))]
  if not rounds:
    raise FileNotFoundError(f"no results/peak_{tag}_r*.json")
  return {"tflops": max(r["peak_bf16_tflops"] for r in rounds),
          "gbps": max(r["peak_gbps"] for r in rounds), "rounds": rounds}


def roof_time(flops, nbytes, peak):
  return max(flops / (peak["tflops"] * 1e12), nbytes / (peak["gbps"] * 1e9))


def pct_roof(row, peak, own_bytes=None):
  b = own_bytes if own_bytes is not None else row["bytes_min"]
  return 100.0 * roof_time(row["flops"], b, peak) / row["median_s"]


def dense_bytes(row):
  m, k, n = row["M"], row["K"], row["N"]
  return 2.0 * (m * k + k * n + m * n)


def ok(row):
  return "median_s" in row


def contended(row, baseline):
  if "contended" in row:            # 1 Hz monitor during the measurement
    return bool(row["contended"])
  for key in ("gpu_before", "gpu_after"):
    snap = row.get(key) or {}
    if snap.get("other_compute_procs", 0) > baseline:
      return True
  return False


def _style(ax):
  ax.set_facecolor("white")
  for s in ("top", "right"):
    ax.spines[s].set_visible(False)
  for s in ("left", "bottom"):
    ax.spines[s].set_color(AXIS)
  ax.tick_params(colors=INK2, labelsize=8)
  ax.grid(True, color=GRID, linewidth=0.6, linestyle="-")
  ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
def fig_climb(tag, main, peak):
  rows = [r for r in main["rows"] if ok(r)]
  fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
  panels = [("Pallas versions", ["v1", "v2", "v3", "v4_fused_bias_silu"]),
            ("v3 vs XLA baselines", ["v3", "v3_xla_bias_silu", "ragged_dot",
                                     "per_expert_dot"])]
  for ax, (title, names) in zip(axes, panels):
    _style(ax)
    for name in names:
      pts = sorted((r["tokens"], pct_roof(r, peak)) for r in rows
                   if r["variant"] == name)
      if not pts:
        continue
      x, y = zip(*pts)
      ax.plot(x, y, color=COLOR[name], linewidth=2, marker=MARKER[name],
              markersize=5, label=LABEL[name])
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64, 256, 1024, 4096])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.set_xlabel("tokens (M = 8 x tokens routed rows)", color=INK2, fontsize=8)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
  axes[0].set_ylabel("% of measured roofline", color=INK2, fontsize=8)
  fig.suptitle(f"{GPU_NAME.get(tag, tag)}: MoE grouped GEMM E=64 K=2048 "
               f"N=2048 bf16, roof = {peak['tflops']:.0f} TFLOP/s, "
               f"{peak['gbps']:.0f} GB/s (measured)", fontsize=10, color=INK)
  fig.tight_layout()
  out = os.path.join(RES, "figures", f"climb_{tag}.png")
  fig.savefig(out, dpi=150)
  plt.close(fig)
  return out


def fig_roofline(tag, main, peak):
  rows = [r for r in main["rows"] if ok(r)]
  fig, ax = plt.subplots(figsize=(7, 4.6))
  _style(ax)
  ai = np.logspace(-0.5, 3.5, 200)
  roof = np.minimum(peak["tflops"], ai * peak["gbps"] / 1e3)
  ax.plot(ai, roof, color=INK2, linewidth=1.2)
  ax.annotate(f"{peak['tflops']:.0f} TFLOP/s (cuBLAS bf16)", (ai[-1], roof[-1]),
              xytext=(-4, 4), textcoords="offset points", ha="right",
              fontsize=7, color=INK2)
  ax.annotate(f"{peak['gbps']:.0f} GB/s", (0.35, 0.35 * peak["gbps"] / 1e3),
              xytext=(-2, 10), textcoords="offset points", fontsize=7,
              color=INK2)
  for name in ["v1", "v3", "ragged_dot", "per_expert_dot", "dense_dot"]:
    pts = []
    for r in rows:
      if r["variant"] != name:
        continue
      b = dense_bytes(r) if name == "dense_dot" else r["bytes_min"]
      pts.append((r["flops"] / b, r["flops"] / r["median_s"] / 1e12))
    if not pts:
      continue
    x, y = zip(*sorted(pts))
    ax.plot(x, y, color=COLOR[name], linewidth=2, marker=MARKER[name],
            markersize=5, label=LABEL[name])
  ax.set_xscale("log")
  ax.set_yscale("log")
  ax.set_xlabel("arithmetic intensity (FLOP / compulsory byte)", color=INK2,
                fontsize=8)
  ax.set_ylabel("achieved TFLOP/s", color=INK2, fontsize=8)
  ax.set_title(f"{GPU_NAME.get(tag, tag)}: roofline, tokens 1..4096",
               color=INK, fontsize=10, loc="left")
  ax.legend(fontsize=7, frameon=False, loc="lower right")
  fig.tight_layout()
  out = os.path.join(RES, "figures", f"roofline_{tag}.png")
  fig.savefig(out, dpi=150)
  plt.close(fig)
  return out


def fig_skew(tag, skew, peak):
  rows = [r for r in skew["rows"] if ok(r)]
  dists = []
  for r in skew["rows"]:
    if r["dist"] not in dists:
      dists.append(r["dist"])
  names = ["v3", "per_expert_dot", "ragged_dot"]
  ms = sorted({r["M"] for r in skew["rows"]})
  fig, axes = plt.subplots(1, len(ms), figsize=(11, 3.8), sharey=True)
  for ax, m in zip(np.atleast_1d(axes), ms):
    _style(ax)
    width = 0.8 / len(names)
    for i, name in enumerate(names):
      xs, ys = [], []
      for j, d in enumerate(dists):
        rr = [r for r in rows if r["M"] == m and r["dist"] == d
              and r["variant"] == name]
        if rr:
          xs.append(j + (i - (len(names) - 1) / 2) * width)
          ys.append(pct_roof(rr[0], peak))
      ax.bar(xs, ys, width=width * 0.92, color=COLOR[name], label=LABEL[name])
    ax.set_xticks(range(len(dists)))
    ax.set_xticklabels(dists, fontsize=7, rotation=20)
    ax.set_title(f"M = {m} ({m // 8} tokens)", color=INK, fontsize=9,
                 loc="left")
    ax.legend(fontsize=7, frameon=False)
  np.atleast_1d(axes)[0].set_ylabel("% of measured roofline", color=INK2,
                                    fontsize=8)
  fig.suptitle(f"{GPU_NAME.get(tag, tag)}: routing skew (E=64, K=N=2048)",
               fontsize=10, color=INK)
  fig.tight_layout()
  out = os.path.join(RES, "figures", f"skew_{tag}.png")
  fig.savefig(out, dpi=150)
  plt.close(fig)
  return out


def _tile_key(t):
  return (t["tm"], t["tn"], t["tk"], t["num_warps"])


def fig_stages(tag, stages):
  rows = [r for r in stages["rows"] if ok(r)]
  big = (128, 128, 32, 8)
  fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
  for ax, (title, pick) in zip(axes, [
      ("tuned tile (kernels/tiling.py)", lambda t: _tile_key(t) != big),
      ("128x128x32, 8 warps", lambda t: _tile_key(t) == big)]):
    _style(ax)
    for i, m in enumerate(sorted({r["M"] for r in rows})):
      sel = [r for r in rows if r["M"] == m and pick(r["tiling"])]
      base = [r for r in sel if r["tiling"]["num_stages"] == 1]
      if not base:
        continue
      pts = sorted((r["tiling"]["num_stages"], base[0]["median_s"] / r["median_s"])
                   for r in sel)
      x, y = zip(*pts)
      ax.plot(x, y, color=ORDINAL[i % 4], linewidth=2, marker="o",
              markersize=5, label=f"M={m}")
    ax.axhline(1.0, color=AXIS, linewidth=1)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("num_stages (cp.async ring depth)", color=INK2, fontsize=8)
    ax.set_title(title, color=INK, fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
  axes[0].set_ylabel("speedup vs num_stages=1", color=INK2, fontsize=8)
  fig.suptitle(f"{GPU_NAME.get(tag, tag)}: v2 -> v3 pipelining ablation",
               fontsize=10, color=INK)
  fig.tight_layout()
  out = os.path.join(RES, "figures", f"stages_{tag}.png")
  fig.savefig(out, dpi=150)
  plt.close(fig)
  return out


# ---------------------------------------------------------------------------
def _fmt_t(r):
  if not r:
    return "-"
  if "skipped" in r:
    return "skipped"
  if "error" in r and not ok(r):
    return "error"
  return f"{r['median_s'] * 1e6:.1f} ({r['spread']:.2f})"


def _sig(ra, rb):
  """'faster'/'slower'/'n.s.' for a vs b."""
  ratio = rb["median_s"] / ra["median_s"]
  noise = max(ra["spread"], rb["spread"])
  if abs(ratio - 1) <= noise:
    return f"{ratio:.2f}x n.s."
  return f"{ratio:.2f}x"


def _sweep_tables(sweep, peak, baseline, variants, title):
  """Time table + % of roofline table for a main-suite sweep."""
  rows = sweep["rows"]
  variants = [v for v in variants if any(r["variant"] == v for r in rows)]
  ms = sorted({r["M"] for r in rows})
  tok = {r["M"]: r["tokens"] for r in rows}
  get = lambda m, v: next((r for r in rows if r["M"] == m and r["variant"] == v), None)
  out = [f"## {title}: time per call (us)", "",
         "| tokens | M | " + " | ".join(LABEL.get(v, v) for v in variants) + " |",
         "|" + "---|" * (len(variants) + 2)]
  for m in ms:
    out.append(f"| {tok[m]} | {m} | " + " | ".join(
        _fmt_t(get(m, v)) for v in variants) + " |")
  out += ["", f"## {title}: % of measured roofline (dense_dot uses its own "
          "compulsory bytes: one weight matrix)", "",
          "| tokens | " + " | ".join(LABEL.get(v, v) for v in variants) + " |",
          "|" + "---|" * (len(variants) + 1)]
  flagged = 0
  for m in ms:
    cells = []
    for v in variants:
      r = get(m, v)
      if r is None or not ok(r):
        cells.append("-")
      else:
        own = dense_bytes(r) if v == "dense_dot" else None
        star = contended(r, baseline)
        flagged += star
        cells.append(f"{pct_roof(r, peak, own):.0f}%" + (" *" if star else ""))
    out.append(f"| {tok[m]} | " + " | ".join(cells) + " |")
  out += ["", f"Rows measured while another compute process was on the GPU "
          f"(marked `*`): {flagged}.", ""]
  return out


def summary_md(tag, peak, main, skew, stages, quant, boundary, baseline,
               e8=None):
  out = [f"# Measured summary: {GPU_NAME.get(tag, tag)}", ""]
  out.append("Generated by `python profiling/plot_roofline.py --tag "
             f"{tag}` from the JSON files in `results/`. Times are medians "
             "per call in microseconds with the (p90-p10)/median spread in "
             "parentheses. Ratios marked `n.s.` are within the spread (not "
             "significant).")
  out += ["", "## Ceilings (profiling/peak_bench.py, 3 rounds; best round used)",
          "", "| round | bf16 GEMM TFLOP/s (best shape) | GB/s (best op) |",
          "|---|---|---|"]
  for i, r in enumerate(peak["rounds"], 1):
    out.append(f"| r{i} | {r['peak_bf16_tflops']:.1f} | {r['peak_gbps']:.0f} |")
  out.append(f"| **used** | **{peak['tflops']:.1f}** | **{peak['gbps']:.0f}** |")
  env = main.get("env", {})
  out += ["", f"JAX {env.get('jax')}, driver {env.get('driver')}, "
          f"device {env.get('devices')}.", ""]

  rows = main["rows"]
  ms = sorted({r["M"] for r in rows})
  variants = ["v1", "v2", "v3", "v3_kernel_only", "v4_fused_bias_silu",
              "v3_xla_bias_silu", "ragged_dot", "per_expert_dot", "dense_dot"]
  get = lambda m, v: next((r for r in rows if r["M"] == m and r["variant"] == v), None)
  tok = {r["M"]: r["tokens"] for r in rows}
  out += _sweep_tables(main, peak, baseline, variants,
                       "Main sweep (`sweep_main`): E=64, K=N=2048, top-8, "
                       "uniform routing")

  out += ["## Version-to-version speedups (time ratio, >1 = faster)", "",
          "| tokens | v2/v1 | v3/v2 | v4 fused vs v3+XLA epilogue | v3 vs ragged_dot | v3 vs per-expert dot | v3 vs v3 schedule-precomputed |",
          "|---|---|---|---|---|---|---|"]
  for m in ms:
    def rat(a, b):
      ra, rb = get(m, a), get(m, b)
      if ra is None or rb is None or not ok(ra) or not ok(rb):
        return "-"
      return _sig(ra, rb)
    out.append(f"| {tok[m]} | {rat('v2', 'v1')} | {rat('v3', 'v2')} | "
               f"{rat('v4_fused_bias_silu', 'v3_xla_bias_silu')} | "
               f"{rat('v3', 'ragged_dot')} | {rat('v3', 'per_expert_dot')} | "
               f"{rat('v3_kernel_only', 'v3')} |")
  skipped = [r for r in rows if "skipped" in r]
  if skipped:
    out += ["", "ragged_dot skipped (XLA:GPU dense expansion over budget): "
            + ", ".join(f"M={r['M']} ({r['xla_expanded_lhs_bytes'] / 2**30:.1f} GiB)"
                        for r in skipped)]

  if e8:
    cfg = e8.get("config", {})
    out += [""] + _sweep_tables(
        e8, peak, baseline, ["v1", "v3", "ragged_dot", "per_expert_dot",
                             "dense_dot"],
        f"Few experts (`sweep_e8`): E={cfg.get('E')}, K={cfg.get('K')}, "
        f"N={cfg.get('N')}, top-{cfg.get('top_k')}, uniform routing")
    erows = e8["rows"]
    out += ["| tokens | v3 vs ragged_dot | v3 vs per-expert dot | v3 vs v1 |",
            "|---|---|---|---|"]
    for m in sorted({r["M"] for r in erows}):
      g = lambda v: next((r for r in erows if r["M"] == m and r["variant"] == v), None)
      def rat(a, b):
        ra, rb = g(a), g(b)
        return _sig(ra, rb) if ra and rb and ok(ra) and ok(rb) else "-"
      t = next(r["tokens"] for r in erows if r["M"] == m)
      out.append(f"| {t} | {rat('v3', 'ragged_dot')} | "
                 f"{rat('v3', 'per_expert_dot')} | {rat('v3', 'v1')} |")

  if skew:
    out += ["", "## Routing skew (`sweep_skew`): time per call", "",
            "| M | routing | active experts | v2 | v3 | per-expert dot | ragged_dot | dense dot | v3 % roofline |",
            "|---|---|---|---|---|---|---|---|---|"]
    srows = skew["rows"]
    dists = []
    for r in srows:
      if r["dist"] not in dists:
        dists.append(r["dist"])
    for m in sorted({r["M"] for r in srows}):
      for d in dists:
        g = lambda v: next((r for r in srows if r["M"] == m and r["dist"] == d
                            and r["variant"] == v), None)
        v3 = g("v3")
        pr = f"{pct_roof(v3, peak):.0f}%" if v3 and ok(v3) else "-"
        act = f"{v3['active_experts']:.1f}" if v3 else "-"
        out.append(f"| {m} | {d} | {act} | {_fmt_t(g('v2'))} | {_fmt_t(v3)} | "
                   f"{_fmt_t(g('per_expert_dot'))} | {_fmt_t(g('ragged_dot'))} | "
                   f"{_fmt_t(g('dense_dot'))} | {pr} |")

  if stages:
    out += ["", "## Pipeline depth (`sweep_stages`): time per call", "",
            "| M | tile (tm x tn x tk, warps) | s=1 | s=2 | s=3 | s=4 | best vs s=1 |",
            "|---|---|---|---|---|---|---|"]
    srows = [r for r in stages["rows"] if ok(r)]
    keys = []
    for r in srows:
      k = (r["M"], _tile_key(r["tiling"]))
      if k not in keys:
        keys.append(k)
    for m, tk in keys:
      sel = {r["tiling"]["num_stages"]: r for r in srows
             if r["M"] == m and _tile_key(r["tiling"]) == tk}
      cells = [_fmt_t(sel.get(s)) for s in (1, 2, 3, 4)]
      best = min((s for s in sel if s > 1), key=lambda s: sel[s]["median_s"],
                 default=None)
      cmp_ = _sig(sel[best], sel[1]) + f" (s={best})" if best and 1 in sel else "-"
      out.append(f"| {m} | {tk[0]}x{tk[1]}x{tk[2]}, {tk[3]}w | "
                 + " | ".join(cells) + f" | {cmp_} |")

  if quant:
    out += ["", "## Fused int8 epilogue (`sweep_quant`): time per call", "",
            "| M | v3 (bf16 out, no epilogue) | v4 fused bias+SiLU+int8 | v3 + XLA bias+SiLU+int8 | fused vs unfused |",
            "|---|---|---|---|---|"]
    qrows = quant["rows"]
    for m in sorted({r["M"] for r in qrows}):
      g = lambda v: next((r for r in qrows if r["M"] == m and r["variant"] == v), None)
      a, b = g("v4_fused_int8"), g("v3_xla_int8")
      cmp_ = _sig(a, b) if a and b and ok(a) and ok(b) else "-"
      out.append(f"| {m} | {_fmt_t(g('v3'))} | {_fmt_t(a)} | {_fmt_t(b)} | {cmp_} |")

  if boundary:
    out += ["", "## XLA boundary check (`integration/check_xla_boundary.sh "
            "--time`)", "",
            f"MoE block: {boundary['config']}", "",
            "| variant | Pallas kernels | ALARM | WARN | redundant bytes/call | block time (ms) | max abs err vs ragged_dot reference | as expected |",
            "|---|---|---|---|---|---|---|---|"]
    for v, r in boundary["variants"].items():
      t = r.get("timing", {})
      tt = f"{t['median_s'] * 1e3:.3f} ({t['spread']:.2f})" if t else "-"
      out.append(f"| {v} | {len(r['kernels'])} | {r['alarms']} | "
                 f"{r['warnings']} | {r['alarm_bytes'] / 2**20:.0f} MiB | {tt} | "
                 f"{r['max_abs_err_vs_ragged_dot_ref']:.3g} (ref max "
                 f"{r['ref_max_abs']:.3g}) | {r['as_expected']} |")
  return "\n".join(out) + "\n"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--tag", action="append", required=True)
  ap.add_argument("--baseline-procs", type=int, action="append",
                  help="other compute processes always present on the GPU "
                       "(idle neighbours); one per --tag")
  args = ap.parse_args()
  os.makedirs(os.path.join(RES, "figures"), exist_ok=True)
  for i, tag in enumerate(args.tag):
    base = (args.baseline_procs or [0] * len(args.tag))[i]
    peak = load_peak(tag)
    p = lambda s: os.path.join(RES, f"{s}_{tag}.json")
    main_ = _load(p("sweep_main"))
    skew = _load(p("sweep_skew")) if os.path.exists(p("sweep_skew")) else None
    stages = _load(p("sweep_stages")) if os.path.exists(p("sweep_stages")) else None
    quant = _load(p("sweep_quant")) if os.path.exists(p("sweep_quant")) else None
    bnd = _load(p("boundary")) if os.path.exists(p("boundary")) else None
    e8 = _load(p("sweep_e8")) if os.path.exists(p("sweep_e8")) else None
    print(fig_climb(tag, main_, peak))
    print(fig_roofline(tag, main_, peak))
    if skew:
      print(fig_skew(tag, skew, peak))
    if stages:
      print(fig_stages(tag, stages))
    md = summary_md(tag, peak, main_, skew, stages, quant, bnd, base, e8)
    path = os.path.join(RES, f"summary_{tag}.md")
    with open(path, "w") as f:
      f.write(md)
    print(path)


if __name__ == "__main__":
  main()
