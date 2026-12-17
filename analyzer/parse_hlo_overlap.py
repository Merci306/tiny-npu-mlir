#!/usr/bin/env python3
"""Static communication/computation overlap analysis of a *scheduled* HLO module.

Input: HLO text with ``is_scheduled=true`` (e.g. ``compiled.as_text()`` or the
``*.after_optimizations.txt`` file of ``--xla_dump_to``). The printed
instruction order of a scheduled module is the schedule.

For every collective it reports
  * payload bytes (nccl-tests size convention) and ring wire bytes,
  * for async ``*-start`` / ``*-done`` pairs: the instructions scheduled in
    between, their matmul FLOPs and estimated time,
  * the time the compute stream waits at the ``*-done`` (exposed time) in a
    two-stream timeline simulation (one compute stream, ``--comm-streams``
    FIFO communication streams),
  * how much *independent* compute exists in the dependency graph, i.e. the
    best any schedule could hide (separates "dependency-locked" from
    "scheduler placed it badly").

Totals: communication bytes, estimated communication time, exposed time,
theoretical overlap ratio = 1 - exposed / total, and the Top-N unhidden
collectives.

Example:
    python analyzer/parse_hlo_overlap.py compiled.hlo \
        --device rtx3090 --link rtx3090_gpus0123 --top 5 --json out.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analyzer.cost_model import DeviceModel, LinkModel, XlaApproxModel, wire_bytes  # noqa: E402
from analyzer.hlo_parser import (Computation, Instr, Module, base_name,  # noqa: E402
                                 parse_module, split_top_level)

COLLECTIVES = {"all-gather", "all-reduce", "reduce-scatter", "all-to-all",
               "ragged-all-to-all", "collective-permute", "collective-broadcast",
               "collective-reduce", "send", "recv"}
NOP_OPS = {"parameter", "constant", "get-tuple-element", "tuple", "bitcast", "after-all",
           "opt-barrier", "partition-id", "replica-id", "add-dependency", "domain"}
CONTROL_FLOW = {"while", "conditional", "call"}
GEMM_TARGETS = ("__cublas$gemm", "__cublas$lt$matmul", "__cublas$lt$matmul$f8",
                "__cudnn$matmul", "__onednn$matmul")


# --------------------------------------------------------------------------
# classification helpers
# --------------------------------------------------------------------------
def _async_called(ins: Instr, comp: Computation | None) -> list:
    """async-update/-done carry no calls= in the generic (unsugared) form:
    follow the operand chain back to the async-start."""
    called = ins.called()
    seen = 0
    src = ins
    while not called and comp is not None and src.operands and seen < 64:
        src = comp.lookup(src.operands[0])
        if src is None:
            break
        called = src.called()
        seen += 1
    return called


def collective_role(ins: Instr, mod: Module, comp: Computation | None = None):
    """Returns (kind, role) with role in {sync,start,update,done} or (None, None).

    ``comp`` (the computation holding ``ins``) is needed to classify generic
    ``async-update``/``async-done`` instructions."""
    op = ins.opcode
    if op in ("send", "recv"):
        return op, "start"
    if op in COLLECTIVES:
        return op, "sync"
    for suf, role in (("-start", "start"), ("-update", "update"), ("-done", "done")):
        if op.endswith(suf):
            base = op[: -len(suf)]
            if base == "async":
                called = _async_called(ins, comp)
                comp_w = mod.computations.get(called[0]) if called else None
                root = comp_w.root if comp_w else None
                base = root.opcode if root is not None else "async"
                if base == "fusion" and root is not None:
                    # collective fusions: look inside for the collective
                    for c in root.called():
                        cc = mod.computations.get(c)
                        if cc and any(i.opcode in COLLECTIVES for i in cc.instrs):
                            base = next(i.opcode for i in cc.instrs if i.opcode in COLLECTIVES)
            if base in COLLECTIVES:
                return base, role
            return None, None
    return None, None


def collective_instr(ins: Instr, mod: Module) -> Instr:
    """The instruction that carries the collective's attributes (replica
    groups, dimensions): the wrapped collective of a generic async-start
    printed without syntax sugar, the instruction itself otherwise."""
    if ins.opcode == "async-start" and "replica_groups" not in ins.attrs:
        called = ins.called()
        comp = mod.computations.get(called[0]) if called else None
        if comp is not None and comp.root is not None:
            return comp.root
    return ins


def wrapped_name(ins: Instr, mod: Module) -> str:
    """Name of the collective wrapped by a generic async-start (the name GPU
    profilers report as ``hlo_op``); the instruction's own name otherwise."""
    if ins.opcode == "async-start":
        called = ins.called()
        comp = mod.computations.get(called[0]) if called else None
        if comp is not None and comp.root is not None:
            return comp.root.name
    return ins.name


def is_sync_annotated(ins: Instr) -> bool:
    bc = ins.backend_config()
    cbc = bc.get("collective_backend_config", {}) if isinstance(bc, dict) else {}
    return bool(cbc.get("is_sync", False))


def _iota_first_group(v: str):
    """``[G,S]<=[d0,d1,..]T(p0,p1,..)`` -> first group's device ids."""
    head, _, tail = v.partition("<=")
    gs = [int(x) for x in re.findall(r"\d+", head)]
    m = re.match(r"\s*\[([^\]]*)\](?:T\(([^)]*)\))?", tail)
    if not gs or not m:
        return None
    dims = [int(x) for x in m.group(1).split(",") if x.strip()]
    perm = [int(x) for x in m.group(2).split(",")] if m.group(2) else list(range(len(dims)))
    total = math.prod(dims)
    # index arithmetic for arange(total).reshape(dims).transpose(perm).flatten()
    tdims = [dims[p] for p in perm]
    strides = [math.prod(dims[i + 1:]) for i in range(len(dims))]
    tstrides = [strides[p] for p in perm]
    flat = []
    for lin in range(total):
        idx, rem = [], lin
        for d in reversed(tdims):
            idx.append(rem % d)
            rem //= d
        idx.reverse()
        flat.append(sum(i * s for i, s in zip(idx, tstrides)))
    size = gs[-1] if len(gs) > 1 else gs[0]
    return flat[:size]


def parse_groups(ins: Instr, mod: Module) -> tuple:
    """Returns (group size n, device-id stride inside a group)."""
    v = ins.attrs.get("replica_groups")
    total = max(1, mod.num_partitions * mod.replica_count)
    if v is None:
        stp = ins.attrs.get("source_target_pairs")
        if stp:
            pairs = re.findall(r"\{\s*(\d+)\s*,\s*(\d+)\s*\}", stp)
            devs = {int(a) for a, _ in pairs} | {int(b) for _, b in pairs}
            if pairs:
                a, b = (int(x) for x in pairs[0])
                return max(2, len(devs)), max(1, abs(b - a))
            return 2, 1
        return (2, 1) if ins.opcode.startswith(("send", "recv")) else (total, 1)
    v = v.strip()
    if v.startswith("mesh["):
        close = v.index("]")
        axes = [(k, int(s)) for k, s in re.findall(r"'([^']+)'\s*=\s*(\d+)", v[:close])]
        sizes = dict(axes)
        names = [k for k, _ in axes]
        astride = {k: math.prod(s for _, s in axes[i + 1:]) for i, (k, _) in enumerate(axes)}
        sel = v[close + 1:].strip()
        if not sel.startswith("{"):
            return total, 1
        n, strides = 1, []
        for tok in split_top_level(sel.strip()[1:-1]):
            m = re.match(r"'([^']+)'(?::\((\d+)\)(\d+))?", tok.strip())
            if not m or m.group(1) not in sizes:
                continue
            name = m.group(1)
            if m.group(3):  # sub-axis (pre)size
                pre, sz = int(m.group(2)), int(m.group(3))
                n *= sz
                strides.append(astride[name] * (sizes[name] // (pre * sz)))
            else:
                n *= sizes[name]
                strides.append(astride[name])
        del names
        return max(1, n), (min(strides) if strides else 1)
    if v.startswith("["):
        grp = _iota_first_group(v)
        if grp:
            return len(grp), (grp[1] - grp[0]) if len(grp) > 1 else 1
        return total, 1
    if v.startswith("{"):
        inner = v[1:-1].strip()
        if not inner:
            return total, 1
        groups = re.findall(r"\{([^{}]*)\}", inner)
        if groups:
            ids = [int(x) for x in groups[0].split(",") if x.strip()]
            return max(1, len(ids)), (ids[1] - ids[0]) if len(ids) > 1 else 1
    return total, 1


def parse_group_size(ins: Instr, mod: Module) -> int:
    return parse_groups(ins, mod)[0]


def operand_bytes(ins: Instr, comp: Computation) -> int:
    tot = 0
    for o in ins.operands:
        sh = comp.operand_shape(o)
        if sh is not None:
            tot += sh.bytes()
    return tot


def collective_payload(kind: str, ins: Instr, comp: Computation, n: int) -> int:
    """Per-device payload, nccl-tests convention (all-gather: output bytes)."""
    if kind == "recv":
        leaves = ins.shape.leaves()
        return leaves[0].bytes() if leaves else 0
    b = operand_bytes(ins, comp)
    if kind == "all-gather":
        return b * n
    return b


def _dims_list(v: str | None) -> list:
    if not v:
        return []
    return [int(x) for x in v.strip("{} ").split(",") if x.strip()]


def dot_flops(ins: Instr, comp: Computation) -> float:
    lhs = comp.operand_shape(ins.operands[0]) if ins.operands else None
    if lhs is None or lhs.is_tuple:
        return 0.0
    k = 1
    for d in _dims_list(ins.attrs.get("lhs_contracting_dims")):
        if d < len(lhs.dims):
            k *= lhs.dims[d]
    out = ins.shape.leaves()[0]
    return 2.0 * out.elements() * k


def gemm_custom_call_flops(ins: Instr, comp: Computation) -> float:
    bc = ins.backend_config()
    gbc = bc.get("gemm_backend_config", bc) if isinstance(bc, dict) else {}
    dnums = gbc.get("dot_dimension_numbers", {})
    lhs = comp.operand_shape(ins.operands[0]) if ins.operands else None
    if lhs is None or lhs.is_tuple:
        return 0.0
    k = 1
    for d in dnums.get("lhs_contracting_dimensions", []):
        d = int(d)
        if d < len(lhs.dims):
            k *= lhs.dims[d]
    out = ins.shape.leaves()[0]
    return 2.0 * out.elements() * k


def conv_flops(ins: Instr, comp: Computation) -> float:
    rhs = comp.operand_shape(ins.operands[1]) if len(ins.operands) > 1 else None
    if rhs is None or rhs.is_tuple:
        return 0.0
    out = ins.shape.leaves()[0]
    kernel = rhs.elements()
    labels = ins.attrs.get("dim_labels", "")
    out_feat = 1
    if "_" in labels and "->" in labels:
        klab = labels.split("_")[1].split("->")[0]
        if "o" in klab and klab.index("o") < len(rhs.dims):
            out_feat = rhs.dims[klab.index("o")]
    return 2.0 * out.elements() * kernel / max(1, out_feat)


def computation_flops(comp: Computation, mod: Module, _memo=None) -> float:
    """Matmul/conv FLOPs inside a (fused) computation, recursively."""
    _memo = {} if _memo is None else _memo
    if comp.name in _memo:
        return _memo[comp.name]
    tot = 0.0
    for ins in comp.instrs:
        tot += instr_flops(ins, comp, mod, _memo)
    _memo[comp.name] = tot
    return tot


def instr_flops(ins: Instr, comp: Computation, mod: Module, _memo=None) -> float:
    if ins.opcode == "dot":
        return dot_flops(ins, comp)
    if ins.opcode == "convolution":
        return conv_flops(ins, comp)
    if ins.opcode == "custom-call":
        tgt = ins.attrs.get("custom_call_target", "").strip('"')
        if tgt in GEMM_TARGETS or "gemm" in tgt or "matmul" in tgt:
            return gemm_custom_call_flops(ins, comp)
        return 0.0
    if ins.opcode == "fusion":
        tot = 0.0
        for c in ins.called():
            cc = mod.computations.get(c)
            if cc is not None:
                tot += computation_flops(cc, mod, _memo)
        return tot
    return 0.0


def dominant_dtype(ins: Instr, comp: Computation) -> str:
    for o in ins.operands:
        sh = comp.operand_shape(o)
        if sh is not None and not sh.is_tuple and sh.dtype in ("bf16", "f16", "f32", "f64", "s8"):
            return sh.dtype
    leaves = ins.shape.leaves()
    return leaves[0].dtype if leaves else "f32"


def kernel_bytes(ins: Instr, comp: Computation) -> int:
    out = ins.shape.bytes()
    if ins.opcode == "custom-call" and ins.shape.is_tuple:
        out = ins.shape.leaves()[0].bytes()  # skip cuBLAS workspace
    return operand_bytes(ins, comp) + out


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
@dataclass
class CollRecord:
    name: str
    kind: str
    computation: str
    mode: str  # async | sync
    n: int
    stride: int
    wrapped_name: str
    payload_bytes: int
    wire_bytes: float
    comm_us: float
    start_index: int
    done_index: int
    done_name: str = ""
    window_ops: int = 0
    window_flops: float = 0.0
    window_compute_us: float = 0.0
    window_op_names: list = field(default_factory=list)
    naive_hidden_frac: float = 0.0
    exposed_us: float = 0.0
    queued_us: float = 0.0
    independent_compute_us: float = 0.0
    multiplier: int = 1
    reason: str = ""


@dataclass
class CompResult:
    name: str
    multiplier: int
    makespan_us: float
    compute_us: float
    records: list


class Analyzer:
    def __init__(self, mod: Module, device: DeviceModel, link: LinkModel | XlaApproxModel,
                 comm_streams: int = 1, xla_approx: bool = False, dependency_analysis: bool = True):
        self.mod = mod
        self.device = device
        self.link = link
        self.comm_streams = max(1, comm_streams)
        self.xla_approx = xla_approx
        self.tshirt = XlaApproxModel() if xla_approx else None
        self.dep = dependency_analysis
        self._flops_memo = {}
        self.results: list[CompResult] = []
        self._seen = set()

    # -- per-op cost --------------------------------------------------------
    def op_cost(self, ins: Instr, comp: Computation, mult: int) -> float:
        if ins.opcode in NOP_OPS:
            return 0.0
        if ins.opcode in CONTROL_FLOW:
            return self._control_flow_cost(ins, mult)
        if self.tshirt is not None:
            return self.tshirt.node_cost(ins)
        flops = instr_flops(ins, comp, self.mod, self._flops_memo)
        return self.device.op_time_us(flops, kernel_bytes(ins, comp), dominant_dtype(ins, comp))

    def comm_cost(self, kind: str, payload: int, n: int, stride: int = 1) -> float:
        if self.tshirt is not None:
            return self.tshirt.collective_us(kind, payload, n)
        return self.link.time_us(kind, payload, n, stride)

    def _control_flow_cost(self, ins: Instr, mult: int) -> float:
        called = [self.mod.computations[c] for c in ins.called() if c in self.mod.computations]
        if ins.opcode == "while":
            trip = 1
            bc = ins.backend_config()
            try:
                trip = int(bc.get("known_trip_count", {}).get("n", 1))
            except (AttributeError, ValueError, TypeError):
                trip = 1
            body = self.mod.computations.get(ins.attrs.get("body", "").lstrip("%"))
            cond = self.mod.computations.get(ins.attrs.get("condition", "").lstrip("%"))
            t = 0.0
            if body is not None:
                t += trip * self.analyze_computation(body, mult * trip).makespan_us
            if cond is not None:
                t += (trip + 1) * self.analyze_computation(cond, mult * (trip + 1)).makespan_us
            return t
        if ins.opcode == "conditional":
            return max((self.analyze_computation(c, mult).makespan_us for c in called), default=0.0)
        return sum(self.analyze_computation(c, mult).makespan_us for c in called)

    # -- dependency analysis -----------------------------------------------
    @staticmethod
    def _graph(comp: Computation):
        users = defaultdict(list)
        preds = defaultdict(list)
        for ins in comp.instrs:
            ops = list(ins.operands)
            cp = ins.attrs.get("control-predecessors")
            if cp:
                ops += [x.strip().lstrip("%") for x in cp.strip("{}").split(",") if x.strip()]
            for o in ops:
                o = base_name(o)
                if o in comp.by_name:
                    users[o].append(ins.name)
                    preds[ins.name].append(o)
        return users, preds

    @staticmethod
    def _reach(start: str, adj) -> set:
        seen, stack = set(), [start]
        while stack:
            x = stack.pop()
            for y in adj.get(x, ()):
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        return seen

    # -- main pass ----------------------------------------------------------
    def analyze_computation(self, comp: Computation, mult: int = 1) -> CompResult:
        key = (comp.name, mult)
        for r in self.results:
            if (r.name, r.multiplier) == key:
                return r
        tc = 0.0
        compute_total = 0.0
        streams = [0.0] * self.comm_streams
        inflight: dict[str, tuple] = {}
        start_of: dict[str, str] = {}
        records: list[CollRecord] = []
        costs: dict[str, float] = {}
        for ins in comp.instrs:
            kind, role = collective_role(ins, self.mod, comp)
            if kind is None:
                c = self.op_cost(ins, comp, mult)
                costs[ins.name] = c
                tc += c
                compute_total += c
                continue
            if role in ("update", "done"):
                src = base_name(ins.operands[0]) if ins.operands else ""
                src = start_of.get(src, src)
                start_of[ins.name] = src
                if role == "update":
                    continue
                if src not in inflight:
                    continue  # done of a pair executed synchronously
                rec, end = inflight.pop(src)
                rec.done_index = ins.index
                rec.done_name = ins.name
                wait = max(0.0, end - tc)
                rec.exposed_us += wait
                tc = max(tc, end)
                continue
            # start or sync
            n, stride = parse_groups(collective_instr(ins, self.mod), self.mod)
            payload = collective_payload(kind, ins, comp, n)
            t = self.comm_cost(kind, payload, n, stride)
            sync = role == "sync" or is_sync_annotated(ins)
            rec = CollRecord(name=ins.name, kind=kind, computation=comp.name,
                             mode="sync" if sync else "async", n=n, stride=stride,
                             wrapped_name=wrapped_name(ins, self.mod),
                             payload_bytes=payload,
                             wire_bytes=wire_bytes(kind, payload, n), comm_us=t,
                             start_index=ins.index, done_index=ins.index, multiplier=mult)
            records.append(rec)
            if sync:
                # One network: a synchronous collective cannot run while async
                # ones are still transferring (the NCCL kernels serialize).
                # The compute stream first drains them; that wait is their
                # exposure, then the synchronous collective is exposed in full.
                # (XLA's own T-shirt accounting does not do this; the
                # --xla-tshirt emulation keeps XLA's view so its numbers match
                # the scheduler's "wasted cycles" statistics.)
                if not self.xla_approx:
                    for other, end_o in sorted(inflight.values(), key=lambda v: v[1]):
                        if end_o > tc:
                            other.exposed_us += end_o - tc
                            tc = end_o
                rec.exposed_us = t
                tc += t
                if not self.xla_approx:
                    streams = [max(s_, tc) for s_ in streams]
                start_of[ins.name] = ins.name
            else:
                s = min(range(self.comm_streams), key=lambda i: streams[i])
                begin = max(tc, streams[s])
                rec.queued_us = begin - tc
                end = begin + t
                streams[s] = end
                inflight[ins.name] = (rec, end)
                start_of[ins.name] = ins.name
        # unmatched starts (should not happen): count as exposed at the end
        for name, (rec, end) in inflight.items():
            rec.exposed_us += max(0.0, end - tc)
            tc = max(tc, end)

        # windows between start and done
        for rec in records:
            if rec.mode != "async":
                continue
            for ins in comp.instrs[rec.start_index + 1: rec.done_index]:
                k, _ = collective_role(ins, self.mod, comp)
                if k is not None or ins.opcode in NOP_OPS:
                    continue
                rec.window_ops += 1
                rec.window_flops += instr_flops(ins, comp, self.mod, self._flops_memo)
                rec.window_compute_us += costs.get(ins.name, 0.0)
                if len(rec.window_op_names) < 12:
                    rec.window_op_names.append(ins.name)
            rec.naive_hidden_frac = min(1.0, rec.window_compute_us / rec.comm_us) if rec.comm_us else 1.0

        # independent compute (upper bound on hideable time for each collective)
        if self.dep and records:
            users, preds = self._graph(comp)
            for rec in records:
                start = comp.instrs[rec.start_index].name
                done = comp.instrs[rec.done_index].name
                anc = self._reach(start, preds)
                desc = self._reach(done, users)
                excl = anc | desc | {start, done}
                indep = 0.0
                for ins in comp.instrs:
                    if ins.name in excl:
                        continue
                    if collective_role(ins, self.mod, comp)[0] is not None:
                        continue
                    indep += costs.get(ins.name, 0.0)
                rec.independent_compute_us = indep

        for rec in records:
            rec.reason = self._reason(rec)
        res = CompResult(name=comp.name, multiplier=mult, makespan_us=tc,
                         compute_us=compute_total, records=records)
        self.results.append(res)
        return res

    @staticmethod
    def _reason(rec: CollRecord) -> str:
        if rec.exposed_us <= 0.01 * max(rec.comm_us, 1e-9):
            return "hidden"
        dep_locked = rec.independent_compute_us < 0.05 * rec.comm_us
        if rec.mode == "sync":
            return ("sync; dependency-locked (no independent compute)" if dep_locked
                    else f"sync, although {rec.independent_compute_us:.0f} us of independent compute exists")
        if dep_locked:
            return "dependency-locked (no independent compute)"
        if rec.window_ops == 0:
            return f"empty window; {rec.independent_compute_us:.0f} us independent compute was not placed"
        if rec.queued_us > 0.25 * rec.comm_us:
            return f"queued {rec.queued_us:.0f} us behind earlier collectives"
        return (f"window too small ({rec.window_compute_us:.0f} us compute vs {rec.comm_us:.0f} us comm;"
                f" {rec.independent_compute_us:.0f} us independent)")

    def run(self) -> dict:
        entry = self.mod.entry_computation()
        top = self.analyze_computation(entry, 1)
        recs = [r for res in self.results for r in res.records]
        by_kind = defaultdict(lambda: dict(count=0, async_count=0, payload_bytes=0, wire_bytes=0.0,
                                           comm_us=0.0, exposed_us=0.0))
        for r in recs:
            k = by_kind[r.kind]
            k["count"] += r.multiplier
            k["async_count"] += r.multiplier if r.mode == "async" else 0
            k["payload_bytes"] += r.payload_bytes * r.multiplier
            k["wire_bytes"] += r.wire_bytes * r.multiplier
            k["comm_us"] += r.comm_us * r.multiplier
            k["exposed_us"] += r.exposed_us * r.multiplier
        total_comm = sum(v["comm_us"] for v in by_kind.values())
        exposed = sum(v["exposed_us"] for v in by_kind.values())
        indep_bound = sum(min(r.comm_us, r.independent_compute_us) * r.multiplier for r in recs)
        summary = dict(
            module=self.mod.name,
            is_scheduled=self.mod.is_scheduled,
            num_partitions=self.mod.num_partitions,
            estimator=("xla-tshirt" if self.xla_approx else
                       f"roofline:{self.device.name} + link:{self.link.name}"),
            collectives=sum(v["count"] for v in by_kind.values()),
            async_collectives=sum(v["async_count"] for v in by_kind.values()),
            payload_bytes=sum(v["payload_bytes"] for v in by_kind.values()),
            wire_bytes=sum(v["wire_bytes"] for v in by_kind.values()),
            comm_us=total_comm,
            exposed_comm_us=exposed,
            overlap_ratio=(1.0 - exposed / total_comm) if total_comm else 1.0,
            overlap_upper_bound=(indep_bound / total_comm) if total_comm else 1.0,
            compute_us=top.compute_us,
            makespan_us=top.makespan_us,
            by_kind={k: dict(v) for k, v in sorted(by_kind.items())},
        )
        return dict(summary=summary, collectives=[asdict(r) for r in recs])


def analyze_text(text: str, device: DeviceModel | None = None, link: LinkModel | None = None,
                 comm_streams: int = 1, xla_approx: bool = False) -> dict:
    mod = parse_module(text)
    return Analyzer(mod, device or DeviceModel(), link or LinkModel(),
                    comm_streams=comm_streams, xla_approx=xla_approx).run()


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _fmt_bytes(b: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(b) < 1024 or unit == "GiB":
            return f"{b:.1f} {unit}" if unit != "B" else f"{int(b)} B"
        b /= 1024
    return f"{b:.1f} GiB"


def format_report(res: dict, top: int = 5) -> str:
    s = res["summary"]
    lines = [
        f"module {s['module']}  (scheduled={s['is_scheduled']}, partitions={s['num_partitions']})",
        f"estimator: {s['estimator']}",
        f"collectives: {s['collectives']} ({s['async_collectives']} async)",
        f"payload bytes: {_fmt_bytes(s['payload_bytes'])}   ring wire bytes/device: {_fmt_bytes(s['wire_bytes'])}",
        f"estimated comm time: {s['comm_us']:.1f} us   exposed: {s['exposed_comm_us']:.1f} us",
        f"theoretical overlap ratio: {s['overlap_ratio']*100:.1f}%   "
        f"(dependency upper bound {s['overlap_upper_bound']*100:.1f}%)",
        f"estimated compute: {s['compute_us']:.1f} us   makespan: {s['makespan_us']:.1f} us",
        "",
        f"{'kind':20s} {'count':>5s} {'async':>5s} {'payload':>12s} {'comm us':>10s} {'exposed us':>10s}",
    ]
    for k, v in s["by_kind"].items():
        lines.append(f"{k:20s} {v['count']:5d} {v['async_count']:5d} {_fmt_bytes(v['payload_bytes']):>12s} "
                     f"{v['comm_us']:10.1f} {v['exposed_us']:10.1f}")
    pairs = [c for c in res["collectives"] if c["mode"] == "async"]
    if pairs:
        lines += ["", "async pairs (schedule order):",
                  f"  {'start':34s} {'kind':16s} {'bytes':>10s} {'ops':>4s} {'GFLOP':>8s} "
                  f"{'win us':>8s} {'comm us':>8s} {'exposed':>8s}"]
        for c in pairs:
            lines.append(f"  {c['name'][:34]:34s} {c['kind']:16s} {_fmt_bytes(c['payload_bytes']):>10s} "
                         f"{c['window_ops']:4d} {c['window_flops']/1e9:8.3f} {c['window_compute_us']:8.1f} "
                         f"{c['comm_us']:8.1f} {c['exposed_us']:8.1f}")
    worst = sorted(res["collectives"], key=lambda c: -c["exposed_us"] * c["multiplier"])[:top]
    lines += ["", f"top-{top} unhidden collectives:"]
    for i, c in enumerate(worst, 1):
        lines.append(f"  {i}. {c['name']} [{c['kind']}, {c['mode']}, n={c['n']}, "
                     f"{_fmt_bytes(c['payload_bytes'])}] exposed {c['exposed_us']:.1f} us"
                     f" of {c['comm_us']:.1f} us -- {c['reason']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hlo", help="scheduled HLO text file")
    ap.add_argument("--device", default=None,
                    help="device model: name in analyzer/models (device_<name>.json) or a JSON path")
    ap.add_argument("--link", default=None,
                    help="link model: name in analyzer/models (link_<name>.json) or a JSON path")
    ap.add_argument("--xla-tshirt", action="store_true",
                    help="use XLA's approximate (T-shirt) costs instead of the calibrated model")
    ap.add_argument("--comm-streams", type=int, default=1)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--json", default=None, help="write the full result as JSON")
    args = ap.parse_args(argv)
    with open(args.hlo) as f:
        text = f.read()
    device = DeviceModel.load(args.device) if args.device else DeviceModel()
    link = LinkModel.load(args.link) if args.link else LinkModel()
    res = analyze_text(text, device, link, args.comm_streams, args.xla_tshirt)
    res["summary"]["input"] = os.path.basename(args.hlo)
    print(format_report(res, args.top))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
