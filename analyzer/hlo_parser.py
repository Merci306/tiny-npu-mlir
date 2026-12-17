"""Dependency-free parser for XLA HLO text (``HloModule::ToString`` output).

Only what the overlap analysis needs is modelled: computations, instructions
(name, shape, opcode, operands, attributes) in printed order, which for a
module with ``is_scheduled=true`` is the schedule order.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Optional

DTYPE_BYTES = {
    "pred": 1, "s1": 0.125, "u1": 0.125, "s2": 0.25, "u2": 0.25, "s4": 0.5, "u4": 0.5,
    "s8": 1, "u8": 1, "s16": 2, "u16": 2, "s32": 4, "u32": 4, "s64": 8, "u64": 8,
    "f16": 2, "bf16": 2, "f32": 4, "f64": 8, "c64": 8, "c128": 16,
    "f8e4m3fn": 1, "f8e5m2": 1, "f8e4m3": 1, "f8e3m4": 1, "f8e4m3b11fnuz": 1,
    "f8e4m3fnuz": 1, "f8e5m2fnuz": 1, "f8e8m0fnu": 1, "f4e2m1fn": 0.5,
    "tf32": 4, "token": 0, "opaque": 0,
}


# --------------------------------------------------------------------------
# shapes
# --------------------------------------------------------------------------
@dataclass
class Shape:
    dtype: Optional[str] = None           # None for tuples
    dims: tuple = ()
    tuple_shapes: Optional[list] = None   # list[Shape] for tuples

    @property
    def is_tuple(self) -> bool:
        return self.tuple_shapes is not None

    def elements(self) -> int:
        if self.is_tuple:
            return sum(s.elements() for s in self.tuple_shapes)
        return int(math.prod(self.dims)) if self.dims else 1

    def bytes(self) -> int:
        if self.is_tuple:
            return sum(s.bytes() for s in self.tuple_shapes)
        return int(math.ceil(self.elements() * DTYPE_BYTES.get(self.dtype, 4)))

    def leaves(self) -> list:
        if self.is_tuple:
            out = []
            for s in self.tuple_shapes:
                out.extend(s.leaves())
            return out
        return [self]

    def __str__(self) -> str:
        if self.is_tuple:
            return "(" + ", ".join(str(s) for s in self.tuple_shapes) + ")"
        return f"{self.dtype}[{','.join(str(d) for d in self.dims)}]"


_ARRAY_RE = re.compile(r"([a-z][a-z0-9]*)\[([^\]]*)\]")


def _skip_ws_comments(s: str, i: int) -> int:
    n = len(s)
    while i < n:
        if s[i] in " \t":
            i += 1
        elif s.startswith("/*", i):
            j = s.find("*/", i + 2)
            i = n if j < 0 else j + 2
        else:
            break
    return i


def parse_shape_at(s: str, i: int = 0):
    """Parse a shape starting at s[i]; returns (Shape, index after shape)."""
    i = _skip_ws_comments(s, i)
    if i < len(s) and s[i] == "(":
        i += 1
        elems = []
        while True:
            i = _skip_ws_comments(s, i)
            if i < len(s) and s[i] == ")":
                i += 1
                break
            sh, i = parse_shape_at(s, i)
            elems.append(sh)
            i = _skip_ws_comments(s, i)
            if i < len(s) and s[i] == ",":
                i += 1
        return Shape(tuple_shapes=elems), i
    m = _ARRAY_RE.match(s, i)
    if not m:
        raise ValueError(f"cannot parse shape at: {s[i:i+60]!r}")
    dtype, dims_s = m.group(1), m.group(2)
    dims = []
    for d in dims_s.split(","):
        d = d.strip()
        if not d:
            continue
        d = d.lstrip("<=")
        try:
            dims.append(int(d))
        except ValueError:
            dims.append(1)
    i = m.end()
    if i < len(s) and s[i] == "{":  # layout
        i = _match_close(s, i)
    return Shape(dtype=dtype, dims=tuple(dims)), i


def parse_shape(s: str) -> Shape:
    return parse_shape_at(s, 0)[0]


def _match_close(s: str, i: int) -> int:
    """s[i] is an opening bracket; return index after the matching close."""
    pairs = {"(": ")", "{": "}", "[": "]"}
    stack = []
    n = len(s)
    in_str = False
    while i < n:
        c = s[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in pairs:
            stack.append(pairs[c])
        elif stack and c == stack[-1]:
            stack.pop()
            if not stack:
                return i + 1
        i += 1
    return n


def split_top_level(s: str, sep: str = ",") -> list:
    """Split on ``sep`` outside brackets and string literals."""
    out, depth, cur, in_str, i = [], 0, [], False, 0
    while i < len(s):
        c = s[i]
        if in_str:
            cur.append(c)
            if c == "\\" and i + 1 < len(s):
                cur.append(s[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            cur.append(c)
        elif c in "({[":
            depth += 1
            cur.append(c)
        elif c in ")}]":
            depth -= 1
            cur.append(c)
        elif c == sep and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


# --------------------------------------------------------------------------
# instructions / computations / module
# --------------------------------------------------------------------------
@dataclass
class Instr:
    name: str
    shape: Shape
    opcode: str
    operands: list
    attrs: dict
    computation: str
    index: int
    is_root: bool = False
    raw_operands: str = ""

    def attr(self, key, default=None):
        return self.attrs.get(key, default)

    def called(self) -> list:
        """Names of computations referenced through calls=/to_apply=/body=..."""
        out = []
        for k in ("calls", "to_apply", "body", "condition", "branch_computations",
                  "true_computation", "false_computation"):
            v = self.attrs.get(k)
            if not v:
                continue
            v = v.strip()
            if v.startswith("{"):
                v = v[1:-1]
            for part in v.split(","):
                part = part.strip().lstrip("%")
                if part:
                    out.append(part)
        return out

    def backend_config(self) -> dict:
        v = self.attrs.get("backend_config")
        if not v:
            return {}
        v = v.strip()
        if v.startswith('"'):
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                return {}
        try:
            return json.loads(v)
        except (json.JSONDecodeError, TypeError):
            return {}


@dataclass
class Computation:
    name: str
    is_entry: bool
    instrs: list = field(default_factory=list)
    by_name: dict = field(default_factory=dict)
    trailer: str = ""

    @property
    def root(self) -> Optional[Instr]:
        for ins in self.instrs:
            if ins.is_root:
                return ins
        return self.instrs[-1] if self.instrs else None

    def lookup(self, operand: str) -> Optional[Instr]:
        """Instruction behind an operand reference (``name`` or ``name#k``)."""
        return self.by_name.get(base_name(operand))

    def operand_shape(self, operand: str) -> Optional[Shape]:
        """Shape of an operand; ``name#k`` selects element k of a tuple output."""
        ins = self.lookup(operand)
        if ins is None:
            return None
        if "#" in operand and ins.shape.is_tuple:
            try:
                return ins.shape.tuple_shapes[int(operand.rsplit("#", 1)[1])]
            except (ValueError, IndexError):
                return ins.shape
        return ins.shape


def base_name(operand: str) -> str:
    return operand.split("#", 1)[0]


@dataclass
class Module:
    name: str
    header_attrs: dict
    computations: dict
    entry: Optional[str]

    @property
    def is_scheduled(self) -> bool:
        return self.header_attrs.get("is_scheduled", "false") == "true"

    @property
    def num_partitions(self) -> int:
        return int(self.header_attrs.get("num_partitions", "1"))

    @property
    def replica_count(self) -> int:
        return int(self.header_attrs.get("replica_count", "1"))

    def entry_computation(self) -> Computation:
        return self.computations[self.entry]

    def shape_of(self, comp: Computation, name: str) -> Optional[Shape]:
        ins = comp.by_name.get(name)
        return ins.shape if ins is not None else None


_NAME_RE = re.compile(r"\s*(ROOT\s+)?%?([A-Za-z0-9_.\-]+)\s*=\s*")
_OPCODE_RE = re.compile(r"\s*([a-z][a-z0-9\-]*)\(")
_COMP_RE = re.compile(r"^(ENTRY\s+)?%?([A-Za-z0-9_.\-]+)\s*(\(.*)?\{\s*$")


def parse_instruction(line: str, comp_name: str = "", index: int = 0) -> Optional[Instr]:
    m = _NAME_RE.match(line)
    if not m:
        return None
    is_root = bool(m.group(1))
    name = m.group(2)
    i = m.end()
    try:
        shape, i = parse_shape_at(line, i)
    except ValueError:
        return None
    m2 = _OPCODE_RE.match(line, i)
    if not m2:
        return None
    opcode = m2.group(1)
    op_start = m2.end() - 1
    op_end = _match_close(line, op_start)
    raw_ops = line[op_start + 1: op_end - 1]
    operands = []
    for tok in split_top_level(raw_ops):
        tok = tok.strip()
        if not tok:
            continue
        # long form "f32[8]{0} %x" or short form "%x"
        name_tok = tok.split()[-1]
        if name_tok.startswith("%"):
            operands.append(name_tok[1:])
        elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.\-]*(#\d+)?", name_tok) and opcode != "constant":
            operands.append(name_tok)
    attrs = {}
    rest = line[op_end:].strip()
    if rest.startswith(","):
        rest = rest[1:]
    for a in split_top_level(rest):
        if "=" in a:
            k, v = a.split("=", 1)
            attrs[k.strip()] = v.strip()
        elif a:
            attrs[a.strip()] = ""
    return Instr(name=name, shape=shape, opcode=opcode, operands=operands, attrs=attrs,
                 computation=comp_name, index=index, is_root=is_root, raw_operands=raw_ops)


_SECTION_HEADERS = ("FileNames", "FunctionNames", "FileLocations", "StackFrames")


def parse_module(text: str) -> Module:
    lines = text.splitlines()
    name, header_attrs = "", {}
    comps = {}
    entry = None
    cur: Optional[Computation] = None
    in_section = False
    for line in lines:
        s = line.strip()
        if not s:
            in_section = False
            continue
        if s.startswith("HloModule "):
            head = s[len("HloModule "):]
            parts = split_top_level(head)
            name = parts[0]
            for p in parts[1:]:
                if "=" in p:
                    k, v = p.split("=", 1)
                    header_attrs[k.strip()] = v.strip()
            continue
        if cur is None and s in _SECTION_HEADERS:
            in_section = True
            continue
        if in_section:
            continue
        if cur is None:
            m = _COMP_RE.match(s)
            if m and "=" not in s.split("(")[0]:
                cname = m.group(2)
                cur = Computation(name=cname, is_entry=bool(m.group(1)))
                if cur.is_entry:
                    entry = cname
            continue
        if s.startswith("}"):
            cur.trailer = s[1:].strip(" ,")
            comps[cur.name] = cur
            cur = None
            continue
        ins = parse_instruction(s, cur.name, len(cur.instrs))
        if ins is not None:
            cur.instrs.append(ins)
            cur.by_name[ins.name] = ins
    if entry is None and comps:
        entry = list(comps)[-1]
    return Module(name=name, header_attrs=header_attrs, computations=comps, entry=entry)


# --------------------------------------------------------------------------
# sanitising (no absolute paths / user names in committed artefacts)
# --------------------------------------------------------------------------
_METADATA_RE = re.compile(r",?\s*metadata=\{")
_STACK_RE = re.compile(r",?\s*stack_frame_id=\d+")
_LOC_RE = re.compile(r'loc\("[^"]*"(?::\d+(?::\d+)?)?\)')
_LOC_FUSED_RE = re.compile(r"#loc\d*\s*=\s*loc\(.*\)\s*$")


def _strip_braced_attr(text: str, regex: re.Pattern) -> str:
    out, i = [], 0
    while True:
        m = regex.search(text, i)
        if not m:
            out.append(text[i:])
            break
        out.append(text[i:m.start()])
        j = _match_close(text, m.end() - 1)
        i = j
    return "".join(out)


def sanitize_hlo_text(text: str) -> str:
    """Remove source locations (file paths), metadata and stack-frame tables.

    Works for HLO text and for StableHLO/MLIR text (``loc(...)`` locations).
    """
    lines = text.splitlines()
    kept, in_section = [], False
    for line in lines:
        s = line.strip()
        if s in _SECTION_HEADERS:
            in_section = True
            continue
        if in_section:
            if not s:
                in_section = False
            continue
        if _LOC_FUSED_RE.match(s):
            continue
        kept.append(line)
    text = "\n".join(kept) + "\n"
    text = _strip_braced_attr(text, _METADATA_RE)
    text = _STACK_RE.sub("", text)
    text = _LOC_RE.sub('loc(unknown)', text)
    text = re.sub(r"\s+loc\(#loc\d*\)", "", text)
    text = re.sub(r'source_file="[^"]*"', "", text)
    return text
