"""Drive npu-opt + npu-sim on a Graph and read the results back."""
from __future__ import annotations

import dataclasses
import json
import os
import re
import subprocess
import tempfile
from typing import Optional

import numpy as np

from .model import NP, Graph

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def tool(name: str) -> str:
    """Binaries come from $NPU_BIN, else build/bin, else build-assert/bin."""
    for d in [os.environ.get("NPU_BIN"), os.path.join(REPO, "build", "bin"),
              os.path.join(REPO, "build-assert", "bin")]:
        if d and os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    raise FileNotFoundError(f"{name} not found; build the project or set NPU_BIN")


@dataclasses.dataclass
class Compiled:
    mlir: str     # input linalg
    lowered: str  # after -npu-lower-linalg -npu-plan-sram
    workdir: str


def compile_graph(g: Graph, sram_bytes: int = 1 << 20, tile=(64, 64, 64),
                  ewise_budget: Optional[int] = None, double_buffer: bool = True,
                  fault: str = "", workdir: Optional[str] = None) -> Compiled:
    workdir = workdir or tempfile.mkdtemp(prefix="npu_")
    os.makedirs(workdir, exist_ok=True)
    src = os.path.join(workdir, "model.mlir")
    out = os.path.join(workdir, "lowered.mlir")
    text = g.to_mlir()
    with open(src, "w") as f:
        f.write(text)
    budget = ewise_budget or int(sram_bytes * 0.9)
    lower = (f"-npu-lower-linalg=tile-m={tile[0]} tile-n={tile[1]} tile-k={tile[2]} "
             f"ewise-budget={budget} double-buffer={'true' if double_buffer else 'false'}"
             + (f" fault={fault}" if fault else ""))
    cmd = [tool("npu-opt"), src, lower, f"-npu-plan-sram=sram-size={sram_bytes}",
           "-canonicalize", "-o", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"npu-opt failed:\n{' '.join(cmd)}\n{r.stderr}")
    with open(out) as f:
        lowered = f.read()
    return Compiled(text, lowered, workdir)


@dataclasses.dataclass
class SimResult:
    output: np.ndarray
    probes: dict   # tag -> array (execution order kept in `order`)
    order: list
    stats: dict
    stderr: str


def simulate(g: Graph, c: Compiled, hw: Optional[dict] = None,
             probe_only: Optional[str] = None, probes: bool = True) -> SimResult:
    w = c.workdir
    ind, outd, pd = (os.path.join(w, n) for n in ("in", "out", "probes"))
    for d in (ind, outd, pd):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
    for i, t in enumerate(g.args):
        t.data.tofile(os.path.join(ind, f"arg{i}.bin"))
    out_t = g.output
    np.zeros(out_t.shape, NP[out_t.dtype]).tofile(os.path.join(ind, f"arg{len(g.args)}.bin"))
    lowered = os.path.join(w, "lowered.mlir")
    stats_path = os.path.join(w, "stats.json")
    cmd = [tool("npu-sim"), lowered, f"--inputs={ind}", f"--outputs={outd}",
           f"--stats-file={stats_path}"]
    if probes:
        cmd.append(f"--probes={pd}")
    if probe_only:
        cmd.append(f"--probe-only={probe_only}")
    if hw:
        hw_path = os.path.join(w, "hw.json")
        with open(hw_path, "w") as f:
            json.dump(hw, f)
        cmd.append(f"--config={hw_path}")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode not in (0, 2):
        raise RuntimeError(f"npu-sim failed:\n{' '.join(cmd)}\n{r.stderr}")
    with open(stats_path) as f:
        stats = json.load(f)
    output = np.fromfile(os.path.join(outd, f"arg{len(g.args)}.bin"),
                         NP[out_t.dtype]).reshape(out_t.shape)
    pr, order = {}, []
    idx = os.path.join(pd, "probes.json")
    if probes and os.path.exists(idx):
        with open(idx) as f:
            for e in json.load(f):
                dt = {"f32": np.float32, "f16": np.float16, "i8": np.int8,
                      "i32": np.int32}[e["dtype"]]
                pr[e["name"]] = np.fromfile(os.path.join(pd, e["name"] + ".bin"), dt).reshape(e["shape"])
                order.append(e["name"])
    return SimResult(output, pr, order, stats, r.stderr)


def op_regions(lowered: str) -> dict:
    """For each probe tag: the (first, last) line numbers of its code and the
    SRAM views it uses, from the lowered IR text."""
    lines = lowered.splitlines()
    regions, start = {}, 0
    views = re.compile(r"npu\.sram_view \[(\d+)\] : memref<([^>]*)>")
    for i, l in enumerate(lines, 1):
        m = re.search(r'npu\.probe "([^"]+)"', l)
        if m:
            seg = lines[start:i]
            regions[m.group(1)] = {
                "lines": (start + 1, i),
                "sram": [(int(v.group(1)), v.group(2)) for s in seg for v in [views.search(s)] if v],
            }
            start = i
    return regions
