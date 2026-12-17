#!/usr/bin/env python3
"""Summarize a scripts/dump_pipeline.sh directory as Markdown.

Follows the dot through the pipeline: which HLO passes changed the module and
how many dot / scaled-dot / fusion ops existed after each, the Triton ops
before and after TritonGPUAccelerateMatmul, the PTX tensor-core instructions,
and the SASS opcode histogram with register/spill counts from ptxas -v.
"""

from __future__ import annotations

import collections
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sfusion import hlo_tools, ptx_tools  # noqa: E402

_PASS_FILE = re.compile(r"module_(\d+)\.(.+?)\.(\d{4})\.(.+?)\.after_(.+?)\.before_(.+?)\.txt$")
_MLIR_OP = re.compile(r"\b((?:tt|ttg|ttng|nvws|xtile|triton_xla|stablehlo)\.[a-z_0-9.]+)\b")


def count_ops(text):
  return collections.Counter(re.findall(r"\s(dot|scaled-dot|fusion|custom-call|convert|multiply)\(", text))


def main(d, module_name):
  xla = os.path.join(d, "xla")
  out = [f"# Pipeline summary: {os.path.basename(os.path.abspath(d))}", ""]
  run = os.path.join(d, "run.txt")
  if os.path.exists(run):
    out += ["## Run", "```", open(run).read().strip()[:3000], "```", ""]

  # The dump also holds small helper modules (input conversion etc.); pick the case's own.
  finals = sorted(glob.glob(os.path.join(xla, f"module_*.{module_name}.*after_optimizations.txt")))
  if not finals:
    out.append(f"No optimized HLO found for {module_name}.")
    print("\n".join(out))
    return
  final = finals[-1]
  module_id = os.path.basename(final).split(".")[0] + "." + module_name
  out += ["## HLO passes that changed the module", "",
          "Counts are top-level ops in the dumped module text after the pass.", "",
          "| # | pipeline | pass | dot | scaled-dot | fusion | custom-call |", "|---|---|---|---|---|---|---|"]
  rows = []
  for f in glob.glob(os.path.join(xla, f"{module_id}.*.txt")):
    m = _PASS_FILE.search(os.path.basename(f))
    if m:
      rows.append((int(m.group(3)), m.group(4), m.group(5), f))
  prev = None
  for idx, pipeline, pass_name, f in sorted(rows):
    c = count_ops(open(f).read())
    key = (c["dot"], c["scaled-dot"], c["fusion"], c["custom-call"])
    if key != prev:  # only show passes where the op mix changed
      out.append(f"| {idx} | {pipeline} | {pass_name} | {c['dot']} | {c['scaled-dot']} | "
                 f"{c['fusion']} | {c['custom-call']} |")
      prev = key
  out.append("")

  hlo = open(final).read()
  out += ["## Kernels in the optimized module", ""]
  for op in hlo_tools.kernel_ops(hlo):
    desc = {k: v for k, v in op.items() if k != "name"}
    out.append(f"- `{op['name']}`: {desc}")
  out.append("")

  for f in sorted(glob.glob(os.path.join(xla, f"{module_id}.*.ttir.txt"))):
    text = open(f).read()
    dots = [l.strip() for l in text.splitlines() if "dot" in l and ("tt." in l or "xtile" in l)]
    out += [f"## {os.path.basename(f)}", "", "```", *dots[:6], "```", ""]

  for f in sorted(glob.glob(os.path.join(xla, f"{module_name}.*.triton-to-llvm.txt"))):
    text = open(f).read()
    sections = re.split(r"// -----// IR Dump (?:Before|After) ", text)
    out += [f"## Triton pipeline: {os.path.basename(f)}", ""]
    # Where the fusion's block-level config shows up as pass options.
    for opt in ("convert-triton-to-tritongpu{", "tritongpu-pipeline{",
                "tritongpu-assign-latencies{", "triton-xla-extract-insert-to-triton{"):
      m = re.search(r"IR Dump Before \w+: (" + re.escape(opt) + r"[^}]*\})", text)
      if m:
        out.append(f"- pass options: `{m.group(1)}`")
    for marker in ("TritonGPUAccelerateMatmul", "TritonGPUPipeline", "ConvertTritonGPUToLLVM"):
      for i, s in enumerate(sections):
        if s.startswith(marker):
          ops = collections.Counter(_MLIR_OP.findall(s))
          interesting = {k: v for k, v in ops.items()
                         if any(t in k for t in ("dot", "mma", "scale", "upcast", "fp4", "fp_to_fp",
                                                 "async", "local_load", "tmem"))}
          out.append(f"- before `{marker}`: {interesting}")
          break
    out.append("")

  for ptx in sorted(glob.glob(os.path.join(xla, f"{module_id}.*.ptx"))):
    text = open(ptx).read()
    out += [f"## {os.path.basename(ptx)}", "",
            f"- target: `{ptx_tools.ptx_target(text)}`",
            f"- tensor-core instructions: {ptx_tools.mma_histogram(text)}",
            f"- low-precision converts: {ptx_tools.lowp_cvt_histogram(text)}", ""]
    base = ptx[:-4]
    if os.path.exists(base + ".ptxas.txt"):
      info = [l.strip() for l in open(base + ".ptxas.txt") if "registers" in l or "spill" in l]
      out += ["ptxas -v:", "```", *info[:12], "```", ""]
    if os.path.exists(base + ".sass"):
      out.append(f"- SASS opcode histogram: {ptx_tools.sass_histogram(open(base + '.sass').read())}")
      out.append("")
  tools = os.path.join(d, "tools.txt")
  if os.path.exists(tools):
    out += ["## Tools", "```", open(tools).read().strip(), "```"]
  print("\n".join(out))


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2])
