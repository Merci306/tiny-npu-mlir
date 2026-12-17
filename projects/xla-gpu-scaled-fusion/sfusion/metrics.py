"""Numerical comparison against a float64 oracle."""

from __future__ import annotations

import numpy as np

BF16_UNIT_ROUNDOFF = 2.0 ** -8   # half an ulp of bf16, relative
F32_UNIT_ROUNDOFF = 2.0 ** -24


def compare(out, ref, abs_products=None, k=None) -> dict:
  """Error statistics of `out` against the float64 reference `ref`.

  If `abs_products` (= |A| @ |B|^T for a dot) and the contraction length `k`
  are given, also reports `bound_ratio`: the largest ratio between the observed
  error and the a-priori bound of a bf16-output dot with f32 accumulation,

      |y - y_ref| <= u_bf16 * |y_ref| + k * u_f32 * (|A| @ |B|^T).

  `bound_ratio <= 1` means every element is within the bound.
  """
  o = np.asarray(out).astype(np.float64)
  r = np.asarray(ref, dtype=np.float64)
  if o.shape != r.shape:
    raise ValueError(f"shape mismatch {o.shape} vs {r.shape}")
  if not np.all(np.isfinite(o)):
    return {"finite": False}
  err = np.abs(o - r)
  of, rf = o.ravel(), r.ravel()
  denom = np.linalg.norm(of) * np.linalg.norm(rf)
  res = {
      "finite": True,
      "cosine": float(of @ rf / denom) if denom > 0 else float("nan"),
      "max_abs": float(err.max()),
      "rel_max": float(err.max() / np.abs(r).max()),
      "rel_rms": float(np.linalg.norm(err) / np.linalg.norm(r)),
  }
  if abs_products is not None:
    budget = BF16_UNIT_ROUNDOFF * np.abs(r) + k * F32_UNIT_ROUNDOFF * abs_products
    res["bound_ratio"] = float((err / budget).max())
  return res


def abs_dot_products(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """|A| @ |B|^T in float64 for A[M, K], B[N, K]."""
  return np.abs(a) @ np.abs(b).T
