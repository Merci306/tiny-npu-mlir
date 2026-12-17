"""Shared definitions for the MoE grouped-GEMM (GMM) kernels.

Problem
-------
``out[m, :] = lhs[m, :] @ rhs[g(m)]`` where the rows of ``lhs`` are sorted by
group (expert) and group ``g`` owns rows ``[offsets[g], offsets[g + 1])``.
Rows past ``sum(group_sizes)`` belong to no group and produce zeros.  This is
exactly the contract of ``jax.lax.ragged_dot(lhs, rhs, group_sizes)``.

Everything that is backend independent lives here:

* ``make_schedule``: turns the dynamic ``group_sizes`` into a compact list of
  (group, m-tile) "visits" so that kernels only touch tiles that contain rows
  of the group they compute (empty experts are skipped entirely).
* ``Epilogue`` / ``apply_activation`` / ``quantize_block``: the fused
  post-processing used by v4 (bias, activation, int8 1x128 block quantization).
* ``reference_gmm``: float64 NumPy oracle used by the tests.
"""
from __future__ import annotations

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

QUANT_BLOCK = 128  # columns per int8 scale ("1 x 128" block scaling)
ACTIVATIONS = ("none", "relu", "silu", "gelu_tanh")
QUANT_MODES = (None, "int8_row128")


def cdiv(a: int, b: int) -> int:
  return -(-a // b)


def round_up(a: int, b: int) -> int:
  return cdiv(a, b) * b


@dataclasses.dataclass(frozen=True)
class Tiling:
  """Tile sizes (+ Triton launch knobs, ignored by the TPU kernels)."""

  tm: int
  tn: int
  tk: int
  num_warps: int = 4
  num_stages: int = 1
  group_m: int = 8  # L2 rasterization group (GPU scheduled kernels only)

  def replace(self, **kw) -> "Tiling":
    return dataclasses.replace(self, **kw)


@dataclasses.dataclass(frozen=True)
class Epilogue:
  """Post-processing fused into the kernel's store path (v4)."""

  bias: bool = False
  activation: str = "none"
  quant: str | None = None

  def __post_init__(self):
    if self.activation not in ACTIVATIONS:
      raise ValueError(f"activation must be one of {ACTIVATIONS}")
    if self.quant not in QUANT_MODES:
      raise ValueError(f"quant must be one of {QUANT_MODES}")

  @property
  def is_identity(self) -> bool:
    return not self.bias and self.activation == "none" and self.quant is None


def apply_activation(y, activation: str):
  """Elementwise activation on an f32 array (jnp or in-kernel values)."""
  if activation == "none":
    return y
  if activation == "relu":
    return jnp.maximum(y, 0.0)
  if activation == "silu":
    return y / (1.0 + jnp.exp(-y))
  if activation == "gelu_tanh":
    c = 0.7978845608028654  # sqrt(2 / pi)
    return 0.5 * y * (1.0 + jnp.tanh(c * (y + 0.044715 * y * y * y)))
  raise ValueError(activation)


def quantize_block(y, keepdims: bool = True):
  """int8 quantization of a [rows, 128] f32 block with one scale per row.

  Rounding is ``floor(x + 0.5)`` (half-up) because ``round`` has no Pallas
  Triton lowering; the reference uses the same formula.
  Returns (q as f32 with integral values, scale [rows, 1] or [rows]).
  """
  amax = jnp.max(jnp.abs(y), axis=1)
  inv = jnp.where(amax > 0, 127.0 / amax, 0.0)
  q = jnp.clip(jnp.floor(y * inv[:, None] + 0.5), -127.0, 127.0)
  scale = amax * (1.0 / 127.0)
  return q, (scale[:, None] if keepdims else scale)


class Schedule(NamedTuple):
  """Compact visit list produced by :func:`make_schedule` (all int32)."""

  offsets: jax.Array      # [E + 2] row offsets of the E + 1 extended groups
  group_ids: jax.Array    # [max_visits]; E = tail group, E + 1 = padding
  m_tile_ids: jax.Array   # [max_visits]; padding repeats the last real tile
  num_visits: jax.Array   # [1]


def max_visits(m: int, tm: int, num_groups: int) -> int:
  # Every group boundary that falls inside a tile adds at most one visit:
  # (E + 1 extended groups) -> at most E extra visits over cdiv(m, tm).
  return cdiv(m, tm) + num_groups


def make_offsets(group_sizes: jax.Array, m: int,
                 m_pad: int | None = None) -> jax.Array:
  """[E + 2] offsets of the experts plus the synthetic tail group E.

  Expert rows are clamped to ``m``; the tail group runs to ``m_pad`` (>= m),
  which lets the TPU wrappers pad M to a tile multiple without routing any
  real expert into the padding rows.
  """
  m_pad = m if m_pad is None else m_pad
  gs = jnp.maximum(group_sizes.astype(jnp.int32), 0)
  ends = jnp.minimum(jnp.cumsum(gs), m).astype(jnp.int32)
  return jnp.concatenate([jnp.zeros((1,), jnp.int32), ends,
                          jnp.full((1,), m_pad, jnp.int32)])


def make_schedule(group_sizes: jax.Array, m: int, tm: int,
                  m_pad: int | None = None) -> Schedule:
  """Builds the (group, m-tile) visit list for a grouped GEMM.

  The E experts are extended with a tail group E that owns rows
  ``[sum(group_sizes), m)`` so that every output row is written exactly once
  (unrouted rows become zeros without a separate memset).  Visits are ordered
  by group and then by m-tile, therefore all visits of one m-tile are
  consecutive, which the TPU kernels rely on (output block revisiting).
  Empty groups get no visit at all.
  """
  num_groups = group_sizes.shape[0]
  m_pad = m if m_pad is None else m_pad
  offsets = make_offsets(group_sizes, m, m_pad)
  starts, ends = offsets[:-1], offsets[1:]              # [E + 1]
  sizes = ends - starts
  first = starts // tm
  last = jnp.maximum(ends - 1, 0) // tm
  counts = jnp.where(sizes > 0, last - first + 1, 0).astype(jnp.int32)
  csum = jnp.cumsum(counts)
  n_visits = csum[-1]
  mv = max_visits(m_pad, tm, num_groups)
  v = jnp.arange(mv, dtype=jnp.int32)
  # searchsorted(csum, v, side="right") as one compare+reduce fusion.  The
  # default jnp.searchsorted (method="scan") lowers to an XLA while loop; on
  # the RTX 5090 that made schedule building 64-93 us per call instead of
  # 15-17 us (results/schedule_overhead_sm120.json).
  gid = jnp.sum((csum[None, :] <= v[:, None]).astype(jnp.int32), axis=1)
  gid_c = jnp.minimum(gid, num_groups)
  mt = first[gid_c] + (v - (csum[gid_c] - counts[gid_c]))
  valid = v < n_visits
  last_mt = mt[jnp.maximum(n_visits - 1, 0)]
  gid = jnp.where(valid, gid_c, num_groups + 1).astype(jnp.int32)
  mt = jnp.where(valid, mt, last_mt).astype(jnp.int32)
  return Schedule(offsets, gid, mt, n_visits.reshape((1,)).astype(jnp.int32))


def schedule_numpy(group_sizes, m: int, tm: int, m_pad: int | None = None):
  """Pure NumPy version of :func:`make_schedule` (used by the tests)."""
  m_pad = m if m_pad is None else m_pad
  gs = np.maximum(np.asarray(group_sizes, np.int64), 0)
  ends = np.minimum(np.cumsum(gs), m)
  offs = np.concatenate([[0], ends, [m_pad]])
  gids, mts = [], []
  for g in range(len(gs) + 1):
    s, e = offs[g], offs[g + 1]
    if e > s:
      for t in range(s // tm, (e - 1) // tm + 1):
        gids.append(g)
        mts.append(t)
  return offs.astype(np.int32), np.array(gids, np.int32), np.array(mts, np.int32)


def out_dtype_of(lhs_dtype, out_dtype):
  return jnp.dtype(lhs_dtype if out_dtype is None else out_dtype)


# --------------------------------------------------------------------------
# Oracle
# --------------------------------------------------------------------------
def reference_gmm(lhs, rhs, group_sizes, *, bias=None, epilogue=Epilogue(),
                  transpose_rhs=False):
  """float64 NumPy reference.  Returns ``{"out": ...}`` or, with
  ``epilogue.quant``, ``{"q": int, "scale": [M, cdiv(N,128)], "y": f64}``."""
  lhs64 = np.asarray(jnp.asarray(lhs, jnp.float32), np.float64)
  rhs64 = np.asarray(jnp.asarray(rhs, jnp.float32), np.float64)
  if transpose_rhs:
    rhs64 = np.swapaxes(rhs64, 1, 2)
  gs = np.maximum(np.asarray(group_sizes, np.int64), 0)
  m = lhs64.shape[0]
  n = rhs64.shape[2]
  y = np.zeros((m, n), np.float64)
  routed = np.zeros((m,), bool)
  off = 0
  for g, s in enumerate(gs):
    s = int(min(s, m - off))
    if s > 0:
      blk = lhs64[off:off + s] @ rhs64[g]
      if epilogue.bias:
        blk = blk + np.asarray(jnp.asarray(bias, jnp.float32), np.float64)[g][None, :]
      y[off:off + s] = blk
      routed[off:off + s] = True
    off += s
  y = np.where(routed[:, None], _np_activation(y, epilogue.activation), 0.0)
  if epilogue.quant is None:
    return {"out": y}
  nb = cdiv(n, QUANT_BLOCK)
  yp = np.zeros((m, nb * QUANT_BLOCK))
  yp[:, :n] = y
  blocks = yp.reshape(m, nb, QUANT_BLOCK)
  amax = np.abs(blocks).max(axis=2)
  inv = np.where(amax > 0, 127.0 / np.where(amax > 0, amax, 1.0), 0.0)
  q = np.clip(np.floor(blocks * inv[:, :, None] + 0.5), -127, 127)
  q = q.reshape(m, nb * QUANT_BLOCK)[:, :n]
  return {"q": q, "scale": amax / 127.0, "y": y}


def _np_activation(y, activation):
  if activation == "none":
    return y
  if activation == "relu":
    return np.maximum(y, 0.0)
  if activation == "silu":
    return y / (1.0 + np.exp(-y))
  if activation == "gelu_tanh":
    c = 0.7978845608028654
    return 0.5 * y * (1.0 + np.tanh(c * (y + 0.044715 * y ** 3)))
  raise ValueError(activation)


def dequantize(q, scale, n):
  q = np.asarray(q, np.float64)
  s = np.repeat(np.asarray(scale, np.float64), QUANT_BLOCK, axis=1)[:, :n]
  return q * s


# --------------------------------------------------------------------------
# Group-size generators (shared by tests and sweeps)
# --------------------------------------------------------------------------
def make_group_sizes(m_routed: int, num_groups: int, dist: str = "uniform",
                     seed: int = 0, zipf_s: float = 1.2) -> np.ndarray:
  """Group sizes summing to ``m_routed``.

  dist: "uniform" (multinomial, equal probabilities), "balanced" (exact),
  "zipf" (p_e ~ rank^-s with a random expert permutation), "one_hot" (all
  rows on one random expert), "sparse" (only ~1/8 of the experts non-empty).
  """
  rng = np.random.default_rng(seed)
  e = num_groups
  if dist == "balanced":
    base = np.full(e, m_routed // e)
    base[: m_routed % e] += 1
    return base.astype(np.int32)
  if dist == "uniform":
    p = np.full(e, 1.0 / e)
  elif dist == "zipf":
    ranks = np.arange(1, e + 1, dtype=np.float64)
    p = ranks ** (-zipf_s)
    p = p[rng.permutation(e)]
    p /= p.sum()
  elif dist == "one_hot":
    p = np.zeros(e)
    p[rng.integers(e)] = 1.0
  elif dist == "sparse":
    k = max(1, e // 8)
    p = np.zeros(e)
    p[rng.choice(e, size=k, replace=False)] = 1.0 / k
  else:
    raise ValueError(dist)
  return rng.multinomial(m_routed, p).astype(np.int32)
