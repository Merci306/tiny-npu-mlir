"""Static check of the XLA <-> Pallas custom-call boundary in optimized HLO.

For every Pallas kernel in the *optimized* HLO (custom-call target
``__gpu$xla.gpu.triton`` on GPU, ``tpu_custom_call`` on TPU):

* each operand is traced back through ``bitcast`` / ``get-tuple-element`` to
  its producer, each result forward to its users;
* ALARM  - the producer/user is a pure data-movement pass: a ``copy``,
  ``transpose``, ``pad``, ``slice`` or ``concatenate`` instruction, or a
  fusion made only of such ops (plus parameters/bitcasts/broadcasts/
  constants).  That is a full extra HBM round trip of the tensor; its size is
  reported;
* WARN   - a fusion that does real compute but also contains a transpose/pad/
  copy (the relayout is absorbed into work that had to happen anyway).

Integer operands (the visit schedule) and tensors < 64 KiB are ignored.

    python integration/check_xla_boundary.py --out results/boundary_sm120.json

checks every variant of ``integration/transformer_block.py``: the "clean"
variants must have 0 alarms and the intentionally broken ones must raise at
least one (so the checker itself is tested).  Exit code 1 otherwise.
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

KERNEL_TARGETS = ("__gpu$xla.gpu.triton", "tpu_custom_call")
MOVEMENT_OPS = {"copy", "transpose", "pad", "slice", "concatenate"}
NEUTRAL_OPS = {"parameter", "bitcast", "broadcast", "constant", "reshape",
               "get-tuple-element", "tuple"}
PASS_THROUGH = {"bitcast", "get-tuple-element"}
MIN_BYTES = 64 * 1024

_DTYPE_BYTES = {"pred": 1, "s4": 0.5, "u4": 0.5, "s8": 1, "u8": 1, "f8e4m3fn": 1,
                "f8e5m2": 1, "bf16": 2, "f16": 2, "s16": 2, "u16": 2, "f32": 4,
                "s32": 4, "u32": 4, "f64": 8, "s64": 8, "u64": 8}
_INSTR = re.compile(
    r"^\s*(?:ROOT\s+)?%?(?P<name>[^\s=]+)\s*=\s*(?P<shape>.+?)\s"
    r"(?P<op>[a-z][a-z0-9\-]*)\((?P<rest>.*)$")
_COMP = re.compile(r"^(?:ENTRY\s+)?%?(?P<name>[^\s(]+)\s*\(.*\{\s*$")


@dataclasses.dataclass
class Instr:
  name: str
  shape: str
  op: str
  operands: list
  attrs: str
  comp: str

  @property
  def nbytes(self) -> float:
    total = 0.0
    for dt, dims in re.findall(r"([a-z0-9]+)\[([0-9,]*)\]", self.shape):
      if dt not in _DTYPE_BYTES:
        continue
      n = 1
      for d in filter(None, dims.split(",")):
        n *= int(d)
      total += n * _DTYPE_BYTES[dt]
    return total

  @property
  def is_float(self) -> bool:
    return bool(re.search(r"\b(bf16|f16|f32|f64|f8\w*)\[", self.shape))

  @property
  def target(self) -> str:
    m = re.search(r'custom_call_target="([^"]+)"', self.attrs)
    return m.group(1) if m else ""

  @property
  def calls(self) -> str | None:
    m = re.search(r"calls=%?([^\s,}]+)", self.attrs)
    return m.group(1) if m else None


def _split_operands(rest: str):
  depth, i = 1, 0
  while i < len(rest) and depth:
    if rest[i] == "(":
      depth += 1
    elif rest[i] == ")":
      depth -= 1
    i += 1
  inside, attrs = rest[: i - 1], rest[i:]
  return re.findall(r"%([^\s,)]+)", inside), attrs


def parse_hlo(text: str):
  comps: dict[str, list[Instr]] = {}
  entry = None
  cur = None
  for line in text.splitlines():
    s = line.strip()
    if not s or s.startswith(("HloModule", "//")):
      continue
    if s == "}":
      cur = None
      continue
    m = _COMP.match(s)
    if m and cur is None and "=" not in s.split("(")[0]:
      cur = m.group("name")
      comps[cur] = []
      if s.startswith("ENTRY"):
        entry = cur
      continue
    if cur is None:
      continue
    m = _INSTR.match(line)
    if not m:
      continue
    ops, attrs = _split_operands(m.group("rest"))
    comps[cur].append(Instr(m.group("name"), m.group("shape"), m.group("op"),
                            ops, attrs, cur))
  return comps, entry


def _fusion_kind(comps, instr: Instr) -> str:
  """'movement', 'compute_with_relayout', or 'compute'."""
  body = comps.get(instr.calls or "", [])
  ops = {i.op for i in body}
  if ops and ops <= (MOVEMENT_OPS | NEUTRAL_OPS) and ops & MOVEMENT_OPS:
    return "movement"
  if ops & {"transpose", "pad", "copy"}:
    return "compute_with_relayout"
  return "compute"


def _classify(comps, instr: Instr) -> str | None:
  if instr.op in MOVEMENT_OPS:
    return "ALARM"
  if instr.op == "fusion":
    kind = _fusion_kind(comps, instr)
    return {"movement": "ALARM", "compute_with_relayout": "WARN"}.get(kind)
  return None


def check_hlo(text: str):
  comps, entry = parse_hlo(text)
  findings, kernels = [], []
  for comp_name, instrs in comps.items():
    by_name = {i.name: i for i in instrs}
    users: dict[str, list[Instr]] = {}
    for i in instrs:
      for o in i.operands:
        users.setdefault(o, []).append(i)
    for cc in instrs:
      if cc.op != "custom-call" or not any(t in cc.target
                                           for t in KERNEL_TARGETS):
        continue
      kernels.append(cc.name)
      for o in cc.operands:                       # producers
        p = by_name.get(o)
        while p is not None and p.op in PASS_THROUGH and p.operands:
          p = by_name.get(p.operands[0])
        if p is None or not p.is_float or p.nbytes < MIN_BYTES:
          continue
        sev = _classify(comps, p)
        if sev:
          findings.append({"severity": sev, "kernel": cc.name,
                           "side": "operand", "instr": p.name, "op": p.op,
                           "shape": p.shape, "bytes": p.nbytes,
                           "fusion_body_ops": sorted({i.op for i in comps.get(
                               p.calls or "", [])})})
      frontier = list(users.get(cc.name, []))     # consumers
      seen = set()
      while frontier:
        u = frontier.pop()
        if u.name in seen:
          continue
        seen.add(u.name)
        if u.op in PASS_THROUGH:
          frontier += users.get(u.name, [])
          continue
        if not u.is_float or u.nbytes < MIN_BYTES:
          continue
        sev = _classify(comps, u)
        if sev:
          findings.append({"severity": sev, "kernel": cc.name,
                           "side": "result", "instr": u.name, "op": u.op,
                           "shape": u.shape, "bytes": u.nbytes,
                           "fusion_body_ops": sorted({i.op for i in comps.get(
                               u.calls or "", [])})})
  return {"kernels": kernels, "findings": findings,
          "alarms": sum(f["severity"] == "ALARM" for f in findings),
          "warnings": sum(f["severity"] == "WARN" for f in findings),
          "alarm_bytes": sum(f["bytes"] for f in findings
                             if f["severity"] == "ALARM")}


def main():
  import jax
  import jax.numpy as jnp
  import numpy as np
  from integration import transformer_block as tb
  from profiling import bench_util

  ap = argparse.ArgumentParser()
  ap.add_argument("--out", default=None)
  ap.add_argument("--variants", nargs="*", default=list(tb.VARIANTS))
  ap.add_argument("--tokens", type=int, default=512)
  ap.add_argument("--time", action="store_true",
                  help="also time each variant (GPU)")
  ap.add_argument("--dump-dir", default=None,
                  help="write the optimized HLO of each variant here")
  args = ap.parse_args()
  cfg = tb.MoEConfig(tokens=args.tokens)
  report = {"config": dataclasses.asdict(cfg), "variants": {}}
  ok = True
  for variant in args.variants:
    params, x = tb.make_inputs(cfg, variant)
    fn = tb.jitted_block(cfg, variant)
    compiled = fn.lower(params, x).compile()
    text = compiled.as_text()
    if args.dump_dir:
      os.makedirs(args.dump_dir, exist_ok=True)
      with open(os.path.join(args.dump_dir, f"{variant}.hlo.txt"), "w") as f:
        f.write(text)
    res = check_hlo(text)
    out = compiled(params, x)
    ref = jax.jit(lambda p, x, v=variant: tb.reference_block(
        p, x, cfg=cfg, gelu=v == "clean_gelu_v4",
        torch_layout=v.startswith("torch")))(params, x)
    o = np.asarray(out, np.float64)
    r = np.asarray(ref, np.float64)
    res["max_abs_err_vs_ragged_dot_ref"] = float(np.abs(o - r).max())
    res["ref_max_abs"] = float(np.abs(r).max())
    res["expect_clean"] = tb.EXPECT_CLEAN[variant]
    res["as_expected"] = (res["alarms"] == 0) == tb.EXPECT_CLEAN[variant]
    ok &= res["as_expected"]
    if args.time:
      pool = [(jax.random.normal(jax.random.PRNGKey(i), x.shape, x.dtype),)
              for i in range(4)]
      step = jax.jit(lambda pool, p: [tb.moe_block(p, xx, cfg=cfg,
                                                   variant=variant)
                                      for (xx,) in pool])
      res["timing"] = bench_util.measure_quiet(step, pool, reps=20,
                                           extra_args=(params,))
      res["gpu_after"] = bench_util.gpu_snapshot()
    report["variants"][variant] = res
    t = res.get("timing", {}).get("median_s")
    print(f"{variant:15s} kernels={len(res['kernels'])} "
          f"ALARM={res['alarms']} WARN={res['warnings']} "
          f"extra={res['alarm_bytes'] / 2**20:8.1f} MiB  "
          f"err={res['max_abs_err_vs_ragged_dot_ref']:.3e}"
          + (f"  t={t * 1e3:.3f} ms" if t else "")
          + ("" if res["as_expected"] else "   <-- UNEXPECTED"), flush=True)
    for f in res["findings"]:
      print(f"    {f['severity']:5s} {f['side']:7s} {f['op']:12s} "
            f"{f['shape']:40s} {f['bytes'] / 2**20:8.1f} MiB "
            f"body={f['fusion_body_ops']}")
    del params, x
  report["env"] = bench_util.environment()
  report["all_as_expected"] = ok
  if args.out:
    bench_util.write_json(args.out, report)
  sys.exit(0 if ok else 1)


if __name__ == "__main__":
  main()
