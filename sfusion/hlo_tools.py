"""Small parsers for XLA's optimized HLO text.

Only what the reports need: the top-level ops of the entry computation, which
of them launch kernels, what each fusion contains, and the Triton block-level
config XLA attached to it.
"""

from __future__ import annotations

import json
import re

_COMP_HEADER = re.compile(r"^(ENTRY\s+)?%?([\w.\-]+)\s+\(.*\)\s+->\s+.*\{\s*$")
_INSTR = re.compile(r"^\s*(ROOT\s+)?%?([\w.\-]+)\s+=\s+(.*)$")

# Opcodes that never launch a kernel by themselves.
_NO_KERNEL = {
    "parameter", "constant", "get-tuple-element", "tuple", "bitcast",
    "after-all", "partition-id", "replica-id", "opt-barrier",
}


def split_computations(hlo_text: str) -> dict[str, list[str]]:
  comps, cur, name = {}, None, None
  for line in hlo_text.splitlines():
    m = _COMP_HEADER.match(line)
    if m:
      name = ("ENTRY:" if m.group(1) else "") + m.group(2)
      cur = comps.setdefault(name, [])
      continue
    if line.strip() == "}":
      cur = None
      continue
    if cur is not None and line.strip():
      cur.append(line)
  return comps


def _type_and_rest(rhs: str):
  if rhs.startswith("("):
    depth = 0
    for i, ch in enumerate(rhs):
      depth += ch == "("
      depth -= ch == ")"
      if depth == 0:
        return rhs[: i + 1], rhs[i + 1:].strip()
  typ, _, rest = rhs.partition(" ")
  return typ, rest


def parse_instr(line: str) -> dict | None:
  m = _INSTR.match(line)
  if not m:
    return None
  typ, rest = _type_and_rest(m.group(3))
  opcode = rest.split("(", 1)[0].strip()
  d = {"name": m.group(2), "type": typ, "opcode": opcode, "root": bool(m.group(1))}
  calls = re.search(r"calls=%?([\w.\-]+)", rest)
  if calls:
    d["calls"] = calls.group(1)
  kind = re.search(r"kind=(k\w+)", rest)
  if kind:
    d["fusion_kind"] = kind.group(1)
  target = re.search(r'custom_call_target="([^"]+)"', rest)
  if target:
    d["custom_call_target"] = target.group(1)
  pos = rest.find("backend_config={")
  if pos >= 0:
    try:
      d["backend_config"], _ = json.JSONDecoder().raw_decode(rest, pos + len("backend_config="))
    except json.JSONDecodeError:
      pass
  return d


def entry_ops(hlo_text: str) -> list[dict]:
  comps = split_computations(hlo_text)
  entry = next(v for k, v in comps.items() if k.startswith("ENTRY:"))
  return [d for d in (parse_instr(l) for l in entry) if d]


def computation_opcodes(hlo_text: str, comp_name: str) -> list[str]:
  comps = split_computations(hlo_text)
  body = comps.get(comp_name) or comps.get("ENTRY:" + comp_name) or []
  return [d["opcode"] for d in (parse_instr(l) for l in body) if d]


def kernel_ops(hlo_text: str) -> list[dict]:
  """Entry ops that launch work, with a compact description of each."""
  out = []
  for d in entry_ops(hlo_text):
    if d["opcode"] in _NO_KERNEL:
      continue
    item = {"name": d["name"], "opcode": d["opcode"]}
    if d["opcode"] == "fusion":
      item["fusion_kind"] = d.get("fusion_kind")
      fbc = d.get("backend_config", {}).get("fusion_backend_config", {})
      if fbc.get("kind"):
        item["backend_kind"] = fbc["kind"]
      blc = fbc.get("block_level_fusion_config")
      if blc:
        item["triton_config"] = {
            "output_tiles": [t.get("sizes") for t in blc.get("output_tiles", [])],
            "num_warps": blc.get("num_warps"),
            "num_stages": blc.get("num_stages"),
            "num_ctas": blc.get("num_ctas"),
        }
      if fbc.get("custom_fusion_config"):
        item["custom_fusion"] = fbc["custom_fusion_config"].get("name")
      if "calls" in d:
        ops = computation_opcodes(hlo_text, d["calls"])
        item["contains"] = sorted(set(ops) - _NO_KERNEL)
    if d["opcode"] == "custom-call":
      item["custom_call_target"] = d.get("custom_call_target")
    out.append(item)
  return out


def describe(op: dict) -> str:
  """One-line description of a kernel_ops() entry."""
  if op["opcode"] == "fusion":
    kind = op.get("backend_kind") or op.get("fusion_kind")
    s = f"{kind}[{','.join(op.get('contains', []))}]"
    tc = op.get("triton_config")
    if tc:
      tiles = "x".join(tc["output_tiles"][0]) if tc["output_tiles"] else "?"
      s += f" tile={tiles} warps={tc['num_warps']} stages={tc['num_stages']}"
    return s
  if op["opcode"] == "custom-call":
    return f"custom-call[{op.get('custom_call_target')}]"
  return op["opcode"]


def has_opcode_anywhere(hlo_text: str, opcode: str) -> bool:
  return re.search(rf"\s{re.escape(opcode)}\(", hlo_text) is not None
