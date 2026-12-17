"""Instruction histograms for PTX and SASS dumps."""

from __future__ import annotations

import collections
import re

_MMA = re.compile(r"\b((?:mma\.sync|wgmma\.mma_async|tcgen05\.mma)[\w.:]*)")
_CVT_LOWP = re.compile(r"\b(cvt\.[\w.]*(?:e4m3|e5m2|e2m1|e3m2|e2m3|ue8m0|ue4m3)[\w.]*)")
_TARGET = re.compile(r"^\.target\s+(\S+)", re.M)
_SASS_OP = re.compile(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)*)")


def ptx_target(ptx: str) -> str | None:
  m = _TARGET.search(ptx)
  return m.group(1).rstrip(",") if m else None


def mma_histogram(ptx: str) -> dict[str, int]:
  return dict(collections.Counter(_MMA.findall(ptx)))


def lowp_cvt_histogram(ptx: str) -> dict[str, int]:
  return dict(collections.Counter(_CVT_LOWP.findall(ptx)))


def sass_histogram(sass: str, prefixes=("HMMA", "QMMA", "OMMA", "IMMA", "UTC", "F2FP", "LDGSTS",
                                         "LDSM", "LDG", "STG", "BAR", "HMUL2", "HFMA2", "FMUL",
                                         "FFMA", "FADD")) -> dict[str, int]:
  counts = collections.Counter()
  for op in _SASS_OP.findall(sass):
    if op.startswith(prefixes):
      counts[op] += 1
  return dict(counts)
