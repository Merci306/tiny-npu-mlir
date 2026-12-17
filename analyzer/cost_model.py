"""Latency models used by the static analysis.

* ``DeviceModel``: roofline per kernel, ``t = max(flops/F, bytes/B) + launch``
  with *achievable* (measured) F and B, not datasheet peaks.
* ``LinkModel``: collective time as a function of (kind, payload bytes, group
  size). Built from a measured table (``bench/collective_bw.py``) and
  interpolated in log-log space, falling back to a fitted alpha-beta model
  outside the measured range or for group sizes that were not measured.
* ``XlaApproxModel``: re-implementation of XLA's T-shirt-size estimator
  (``ApproximateLatencyEstimator`` + ``GpuLatencyEstimator``) so the analyser
  can show what the latency hiding scheduler *believes* on GPUs where the
  analytical SoL model is not enabled (pre-Hopper).
"""
from __future__ import annotations

import bisect
import json
import math
import os
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")

# per-device wire bytes for ring-style algorithms (nccl-tests busbw factors)
WIRE_FACTOR = {
    "all-gather": lambda n: (n - 1) / n,
    "reduce-scatter": lambda n: (n - 1) / n,
    "all-to-all": lambda n: (n - 1) / n,
    "ragged-all-to-all": lambda n: (n - 1) / n,
    "all-reduce": lambda n: 2 * (n - 1) / n,
    "collective-permute": lambda n: 1.0,
    "collective-broadcast": lambda n: 1.0,
    "send": lambda n: 1.0,
    "recv": lambda n: 1.0,
}
# kinds that were not measured fall back to the closest measured one
KIND_FALLBACK = {
    "ragged-all-to-all": "all-to-all",
    "collective-broadcast": "all-gather",
    "collective-reduce": "all-reduce",
    "send": "collective-permute",
    "recv": "collective-permute",
}


def wire_bytes(kind: str, payload: int, n: int) -> float:
    if n <= 1:
        return 0.0
    return payload * WIRE_FACTOR.get(kind, lambda n: 1.0)(n)


# --------------------------------------------------------------------------
@dataclass
class DeviceModel:
    name: str = "generic-gpu"
    matmul_tflops: dict = field(default_factory=lambda: {"bf16": 50.0, "f16": 50.0, "f32": 15.0})
    mem_GBps: float = 700.0
    launch_us: float = 3.0
    source: str = "builtin generic defaults (not measured)"
    # dtype -> [[flops, achieved TFLOP/s], ...] measured on square GEMMs
    matmul_curve: dict = field(default_factory=dict)

    def matmul_rate(self, dtype: str, flops: float = 0.0) -> float:
        key = dtype if dtype in self.matmul_tflops else "f32"
        curve = sorted(p for p in self.matmul_curve.get(key, []) if p[0] > 0 and p[1] > 0)
        if curve and flops > 0:
            xs = [c[0] for c in curve]
            ys = [c[1] for c in curve]
            if flops <= xs[0]:
                return ys[0]
            if flops >= xs[-1]:
                return ys[-1]
            return _loglog_interp(xs, ys, flops)
        return self.matmul_tflops.get(key, 10.0)

    def op_time_us(self, flops: float, nbytes: float, dtype: str = "bf16") -> float:
        t_c = flops / (self.matmul_rate(dtype, flops) * 1e12) * 1e6 if flops else 0.0
        t_m = nbytes / (self.mem_GBps * 1e9) * 1e6 if nbytes else 0.0
        return max(t_c, t_m) + self.launch_us

    @classmethod
    def load(cls, spec: str) -> "DeviceModel":
        path = _resolve(spec, "device")
        with open(path) as f:
            d = json.load(f)
        return cls(name=d["name"], matmul_tflops=d["matmul_tflops"], mem_GBps=d["mem_GBps"],
                   launch_us=d.get("launch_us", 3.0), source=d.get("source", path),
                   matmul_curve=d.get("matmul_curve", {}))


# --------------------------------------------------------------------------
@dataclass
class LinkModel:
    name: str = "generic"
    # kind -> str(n) -> {"size": [...], "t_us": [...], "alpha_us": a, "busbw_GBps": b}
    table: dict = field(default_factory=dict)
    alpha_us: float = 20.0
    busbw_GBps: float = 10.0
    source: str = "builtin generic defaults (not measured)"

    def _entry(self, kind: str, n: int, stride: int = 1):
        """Table keys are "<n>@s<stride>" (group size, device-id stride) or "<n>"."""
        k = kind if kind in self.table else KIND_FALLBACK.get(kind, kind)
        per_n = self.table.get(k)
        if not per_n:
            return None, False
        for key in (f"{n}@s{stride}", str(n)):
            if key in per_n:
                return per_n[key], True
        same_n = [key for key in per_n if key.split("@")[0] == str(n)]
        if same_n:
            return per_n[same_n[0]], True
        # nearest measured group size; only its alpha/beta is reused
        best = min(per_n, key=lambda s: abs(int(s.split("@")[0]) - n))
        return per_n[best], False

    def time_us(self, kind: str, payload: int, n: int, stride: int = 1) -> float:
        if n <= 1 or payload <= 0:
            return 0.0
        e, exact = self._entry(kind, n, stride)
        if e is None:
            return self.alpha_us + wire_bytes(kind, payload, n) / (self.busbw_GBps * 1e3)
        sizes, ts = e.get("size"), e.get("t_us")
        if exact and sizes and sizes[0] <= payload <= sizes[-1]:
            return _loglog_interp(sizes, ts, payload)
        a = e["alpha_us"]
        b = e["busbw_GBps"]
        t = a + wire_bytes(kind, payload, n) / (b * 1e3)
        if exact and sizes and payload < sizes[0]:
            return max(ts[0] * 0.5, min(t, ts[0]))
        return t

    @classmethod
    def load(cls, spec: str) -> "LinkModel":
        path = _resolve(spec, "link")
        with open(path) as f:
            d = json.load(f)
        return cls(name=d["name"], table=d["table"], alpha_us=d.get("alpha_us", 20.0),
                   busbw_GBps=d.get("busbw_GBps", 10.0), source=d.get("source", path))


def _loglog_interp(xs, ys, x):
    i = bisect.bisect_left(xs, x)
    if i < len(xs) and xs[i] == x:
        return ys[i]
    i = min(max(i, 1), len(xs) - 1)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    lx0, lx1, ly0, ly1 = math.log(x0), math.log(x1), math.log(y0), math.log(y1)
    return math.exp(ly0 + (ly1 - ly0) * (math.log(x) - lx0) / (lx1 - lx0))


def _resolve(spec: str, kind: str) -> str:
    if os.path.exists(spec):
        return spec
    cand = os.path.join(MODEL_DIR, f"{kind}_{spec}.json")
    if os.path.exists(cand):
        return cand
    raise FileNotFoundError(f"no {kind} model {spec!r} (looked for {cand})")


# --------------------------------------------------------------------------
class XlaApproxModel:
    """XLA's T-shirt sizes (CyclesPerMicrosecond() == 1, so units are 'us').

    ApproximateLatencyEstimator::NodeCost: loop fusion -> kMediumCost (1000),
    output fusion / convolution -> kHighCost (5000), anything else -> kLowCost (1).
    GpuLatencyEstimator::NodeCost: custom-call -> kMediumCost; nop -> 0.
    GetLatencyBetween(async start, done) -> kHighLatency (5000).
    """
    LOW, MEDIUM, HIGH, HIGH_LATENCY = 1.0, 1000.0, 5000.0, 5000.0
    name = "xla-tshirt"

    def node_cost(self, ins) -> float:
        if ins.opcode in ("parameter", "constant", "get-tuple-element", "tuple", "bitcast",
                          "after-all", "opt-barrier", "partition-id", "replica-id"):
            return 0.0
        if ins.opcode == "custom-call":
            return self.MEDIUM
        if ins.opcode == "fusion":
            kind = ins.attrs.get("kind", "")
            if kind == "kLoop":
                return self.MEDIUM
            if kind == "kOutput":
                return self.HIGH
            return self.LOW
        if ins.opcode == "convolution":
            return self.HIGH
        return self.LOW

    def collective_us(self, kind, payload, n) -> float:
        return self.HIGH_LATENCY
