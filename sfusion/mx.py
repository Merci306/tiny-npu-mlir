"""OCP Microscaling (MX) block quantization.

Two implementations of the same algorithm:

* `quantize` / `dequantize` are written with jax.numpy, so they can be traced
  into a jitted graph (online activation quantization) and run on any backend.
* `np_quantize` / `np_dequantize` are a NumPy + ml_dtypes reference used as the
  oracle. Tests check that the two agree bit for bit.

Algorithm (OCP MX spec v1.0, section 6.3): for every block of `block` elements
along the contracting axis,

    shared_exp = floor(log2(max|v|)) - emax_elem      (clamped to [-127, 127])
    scale      = 2 ** shared_exp                       (stored as E8M0)
    q          = saturate(v / scale)                   (round to nearest even)

Dividing by a power of two is exact, so the only rounding happens in the final
cast to the element format.

Pitfall handled here: the smallest E8M0 scale, 2**-127, is a float32
*subnormal*. XLA's GPU backend flushes f32 subnormals to zero, so computing
`scale = ldexp(1, shared_exp)` in f32 and casting it to E8M0 turns every
all-zero block into scale 0xFF (NaN) and its elements into 0/0 = NaN. The JAX
path therefore builds the E8M0 bits from the integer exponent and multiplies by
2**-shared_exp, which is a normal f32 for every reachable exponent.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np


@dataclasses.dataclass(frozen=True)
class ElemFormat:
  name: str
  jnp_dtype: object
  np_dtype: object
  emax: int  # exponent of the largest normal value
  max_normal: float


FORMATS = {
    "e4m3": ElemFormat("e4m3", jnp.float8_e4m3fn, ml_dtypes.float8_e4m3fn, 8, 448.0),
    "e5m2": ElemFormat("e5m2", jnp.float8_e5m2, ml_dtypes.float8_e5m2, 15, 57344.0),
    "e2m1": ElemFormat("e2m1", jnp.float4_e2m1fn, ml_dtypes.float4_e2m1fn, 2, 6.0),
}

SCALE_JNP_DTYPE = jnp.float8_e8m0fnu
SCALE_NP_DTYPE = ml_dtypes.float8_e8m0fnu
MIN_SHARED_EXP = -127
MAX_SHARED_EXP = 127


def _check(shape, axis, block):
  if shape[axis] % block:
    raise ValueError(f"axis {axis} of size {shape[axis]} is not a multiple of block {block}")


# --------------------------------------------------------------------------
# JAX implementation (traceable)
# --------------------------------------------------------------------------
def quantize(x, fmt: str = "e4m3", block: int = 32, axis: int = -1):
  """Returns (q, scale): q has x's shape, scale has shape[axis] // block."""
  spec = FORMATS[fmt]
  axis = axis % x.ndim
  _check(x.shape, axis, block)
  xm = jnp.moveaxis(x.astype(jnp.float32), axis, -1)
  lead, k = xm.shape[:-1], xm.shape[-1]
  xb = xm.reshape(*lead, k // block, block)
  amax = jnp.max(jnp.abs(xb), axis=-1, keepdims=True)
  # floor(log2(amax)) without transcendental rounding: amax = m * 2**e with
  # m in [0.5, 1), so floor(log2(amax)) == e - 1.
  _, e = jnp.frexp(amax)
  shared = jnp.where(amax > 0, e - 1 - spec.emax, MIN_SHARED_EXP)
  shared = jnp.clip(shared, MIN_SHARED_EXP, MAX_SHARED_EXP).astype(jnp.int32)
  q = jnp.clip(xb * _pow2(-shared), -spec.max_normal, spec.max_normal).astype(spec.jnp_dtype)
  q = jnp.moveaxis(q.reshape(*lead, k), -1, axis)
  bits = (shared[..., 0] + 127).astype(jnp.uint8)
  scale = jax.lax.bitcast_convert_type(bits, SCALE_JNP_DTYPE)
  return q, jnp.moveaxis(scale, -1, axis)


def _pow2(n):
  """Exact 2**n as a normal float32 for n in [-126, 127], built from bits."""
  n = jnp.clip(n, -126, 127)
  return jax.lax.bitcast_convert_type((n + 127) << 23, jnp.float32)


def expand_scale(scale, block: int, axis: int = -1):
  """Repeats every scale `block` times along `axis`."""
  return jnp.repeat(scale, block, axis=axis)


def dequantize(q, scale, block: int = 32, axis: int = -1, dtype=jnp.float32):
  s = expand_scale(scale.astype(jnp.float32), block, axis)
  return (q.astype(jnp.float32) * s).astype(dtype)


# --------------------------------------------------------------------------
# NumPy reference
# --------------------------------------------------------------------------
def np_quantize(x: np.ndarray, fmt: str = "e4m3", block: int = 32, axis: int = -1):
  spec = FORMATS[fmt]
  axis = axis % x.ndim
  _check(x.shape, axis, block)
  xm = np.moveaxis(np.asarray(x, np.float32), axis, -1)
  lead, k = xm.shape[:-1], xm.shape[-1]
  xb = xm.reshape(*lead, k // block, block)
  amax = np.max(np.abs(xb), axis=-1, keepdims=True)
  _, e = np.frexp(amax)
  shared = np.where(amax > 0, e - 1 - spec.emax, MIN_SHARED_EXP)
  shared = np.clip(shared, MIN_SHARED_EXP, MAX_SHARED_EXP).astype(np.int32)
  inv_scale = np.ldexp(np.float32(1.0), np.clip(-shared, -126, 127)).astype(np.float32)
  q = np.clip(xb * inv_scale, -spec.max_normal, spec.max_normal).astype(spec.np_dtype)
  q = np.moveaxis(q.reshape(*lead, k), -1, axis)
  scale = (shared[..., 0] + 127).astype(np.uint8).view(SCALE_NP_DTYPE)
  return q, np.moveaxis(scale, -1, axis)


def np_dequantize(q, scale, block: int = 32, axis: int = -1) -> np.ndarray:
  """Exact dequantization in float64."""
  q64 = np.asarray(q).astype(np.float64)
  s64 = np.repeat(np.asarray(scale).astype(np.float64), block, axis=axis)
  return q64 * s64


def scale_exponents(scale) -> np.ndarray:
  """Raw E8M0 exponents (biased by 127) as uint8."""
  return np.asarray(scale).view(np.uint8)
