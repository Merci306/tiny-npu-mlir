"""The four LLM sub-graphs studied in this repo, written in JAX.

Every case provides
  * `inputs(shape, seed)`  -> dict of device arrays (plus host copies used by
                              the oracle),
  * `fn(variant)`          -> a function of those arrays (to be jitted),
  * `oracle(inputs)`       -> float64 NumPy reference of the same math,
  * `cost(shape)`          -> (flops, minimal HBM bytes) for roofline numbers.

Weights use the nn.Linear layout w[N, K] (K contiguous) and activations
x[M, K]; the matmul contracts K on both sides.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from . import mx

DOT_DIMS = (((1,), (1,)), ((), ()))
MX_BLOCK = 32
RMS_EPS = 1e-6


@dataclasses.dataclass(frozen=True)
class DotShape:
  M: int
  N: int
  K: int

  def __str__(self):
    return f"M{self.M}_N{self.N}_K{self.K}"


@dataclasses.dataclass(frozen=True)
class AttnShape:
  B: int
  Sq: int
  Skv: int
  Hq: int = 32
  Hkv: int = 8
  D: int = 128

  def __str__(self):
    return f"B{self.B}_Sq{self.Sq}_Skv{self.Skv}_Hq{self.Hq}_Hkv{self.Hkv}_D{self.D}"

  @property
  def causal(self):
    return self.Sq > 1


def _activations(rng, rows, k):
  """Gaussian values whose magnitude varies per 32-element block.

  With uniform magnitudes every block would get the same E8M0 scale and a
  kernel that ignores the scales would still pass the oracle.
  """
  x = rng.standard_normal((rows, k), dtype=np.float32)
  mag = np.exp(rng.normal(0.0, 1.5, size=(rows, k // MX_BLOCK, 1))).astype(np.float32)
  return (x.reshape(rows, k // MX_BLOCK, MX_BLOCK) * mag).reshape(rows, k)


# --------------------------------------------------------------------------
# Case 01: bf16 dot (baseline)
# --------------------------------------------------------------------------
def bf16_dot_inputs(shape: DotShape, seed: int = 0):
  rng = np.random.default_rng(seed)
  x = _activations(rng, shape.M, shape.K)
  w = _activations(rng, shape.N, shape.K)
  return {"x": jnp.asarray(x, jnp.bfloat16), "w": jnp.asarray(w, jnp.bfloat16)}


def bf16_dot(x, w):
  return jax.lax.dot_general(x, w, DOT_DIMS, preferred_element_type=jnp.bfloat16)


def bf16_dot_oracle(inp):
  x = np.asarray(inp["x"]).astype(np.float64)
  w = np.asarray(inp["w"]).astype(np.float64)
  return x @ w.T


# --------------------------------------------------------------------------
# Case 02: block-scaled (MX) dot, operands quantized ahead of time
# --------------------------------------------------------------------------
def mx_dot_inputs(shape: DotShape, fmt: str = "e4m3", seed: int = 0):
  rng = np.random.default_rng(seed)
  x = _activations(rng, shape.M, shape.K)
  w = _activations(rng, shape.N, shape.K)
  xq, xs = mx.np_quantize(x, fmt, MX_BLOCK)
  wq, ws = mx.np_quantize(w, fmt, MX_BLOCK)
  return {
      "xq": jnp.asarray(xq), "xs": jnp.asarray(xs),
      "wq": jnp.asarray(wq), "ws": jnp.asarray(ws),
      "_x_f32": x, "_w_f32": w,
  }


def mx_scaled_dot(xq, xs, wq, ws):
  """jax.lax.scaled_dot lowers to the `xla.scaled_dot` StableHLO composite."""
  return jax.lax.scaled_dot(
      xq, wq, lhs_scale=xs, rhs_scale=ws, dimension_numbers=DOT_DIMS,
      preferred_element_type=jnp.bfloat16)


def mx_dequant_dot(xq, xs, wq, ws):
  """The same math written out: dequantize to bf16, then a plain dot."""
  x = mx.dequantize(xq, xs, MX_BLOCK, dtype=jnp.bfloat16)
  w = mx.dequantize(wq, ws, MX_BLOCK, dtype=jnp.bfloat16)
  return jax.lax.dot_general(x, w, DOT_DIMS, preferred_element_type=jnp.bfloat16)


def mx_dot_oracle(inp):
  x = mx.np_dequantize(inp["xq"], inp["xs"], MX_BLOCK)
  w = mx.np_dequantize(inp["wq"], inp["ws"], MX_BLOCK)
  return x @ w.T


def mx_dot_unquantized_reference(inp):
  return inp["_x_f32"].astype(np.float64) @ inp["_w_f32"].astype(np.float64).T


# --------------------------------------------------------------------------
# Case 03: RMSNorm -> online MXFP8 quantization -> scaled dot
# --------------------------------------------------------------------------
def rmsnorm_quant_dot_inputs(shape: DotShape, fmt: str = "e4m3", seed: int = 0):
  rng = np.random.default_rng(seed)
  x = _activations(rng, shape.M, shape.K)
  gamma = (1.0 + 0.1 * rng.standard_normal(shape.K)).astype(np.float32)
  w = _activations(rng, shape.N, shape.K)
  wq, ws = mx.np_quantize(w, fmt, MX_BLOCK)
  return {
      "x": jnp.asarray(x, jnp.bfloat16), "gamma": jnp.asarray(gamma, jnp.bfloat16),
      "wq": jnp.asarray(wq), "ws": jnp.asarray(ws), "_fmt": fmt,
  }


def rmsnorm(x, gamma):
  xf = x.astype(jnp.float32)
  inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + RMS_EPS)
  return xf * inv * gamma.astype(jnp.float32)


def rmsnorm_quant_scaled_dot(x, gamma, wq, ws, fmt="e4m3"):
  xq, xs = mx.quantize(rmsnorm(x, gamma), fmt, MX_BLOCK)
  return mx_scaled_dot(xq, xs, wq, ws)


def rmsnorm_bf16_dot(x, gamma, wq, ws):
  """No activation quantization: RMSNorm in f32, bf16 dot with dequantized w."""
  h = rmsnorm(x, gamma).astype(jnp.bfloat16)
  w = mx.dequantize(wq, ws, MX_BLOCK, dtype=jnp.bfloat16)
  return jax.lax.dot_general(h, w, DOT_DIMS, preferred_element_type=jnp.bfloat16)


def np_rmsnorm(x, gamma):
  x = np.asarray(x).astype(np.float64)
  inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + RMS_EPS)
  return x * inv * np.asarray(gamma).astype(np.float64)


def rmsnorm_quant_dot_oracle(inp):
  """float64 RMSNorm, NumPy MX quantization, exact dequantized product."""
  h = np_rmsnorm(inp["x"], inp["gamma"]).astype(np.float32)
  hq, hs = mx.np_quantize(h, inp["_fmt"], MX_BLOCK)
  a = mx.np_dequantize(hq, hs, MX_BLOCK)
  w = mx.np_dequantize(inp["wq"], inp["ws"], MX_BLOCK)
  return a @ w.T


# --------------------------------------------------------------------------
# Case 04: grouped-query attention (prefill: causal Sq == Skv; decode: Sq == 1)
# --------------------------------------------------------------------------
def gqa_inputs(shape: AttnShape, seed: int = 0):
  rng = np.random.default_rng(seed)
  q = rng.standard_normal((shape.B, shape.Sq, shape.Hq, shape.D), dtype=np.float32)
  k = rng.standard_normal((shape.B, shape.Skv, shape.Hkv, shape.D), dtype=np.float32)
  v = rng.standard_normal((shape.B, shape.Skv, shape.Hkv, shape.D), dtype=np.float32)
  return {"q": jnp.asarray(q, jnp.bfloat16), "k": jnp.asarray(k, jnp.bfloat16),
          "v": jnp.asarray(v, jnp.bfloat16)}


def _causal_mask(sq, skv):
  # Query i sits at absolute position skv - sq + i.
  qpos = jnp.arange(sq)[:, None] + (skv - sq)
  return jnp.arange(skv)[None, :] <= qpos


def gqa_einsum(q, k, v):
  b, sq, hq, d = q.shape
  skv, hkv = k.shape[1], k.shape[2]
  g = hq // hkv
  qg = q.reshape(b, sq, hkv, g, d)
  s = jnp.einsum("bqhgd,bkhd->bhgqk", qg, k, preferred_element_type=jnp.float32)
  s = s * (d ** -0.5)
  if sq > 1:
    s = jnp.where(_causal_mask(sq, skv), s, -jnp.inf)
  p = jax.nn.softmax(s, axis=-1)
  o = jnp.einsum("bhgqk,bkhd->bqhgd", p.astype(v.dtype), v,
                 preferred_element_type=jnp.float32)
  return o.reshape(b, sq, hq, d).astype(q.dtype)


def gqa_sdpa(q, k, v, implementation=None):
  return jax.nn.dot_product_attention(
      q, k, v, is_causal=q.shape[1] > 1, implementation=implementation)


def gqa_oracle(inp):
  q = np.asarray(inp["q"]).astype(np.float64)
  k = np.asarray(inp["k"]).astype(np.float64)
  v = np.asarray(inp["v"]).astype(np.float64)
  b, sq, hq, d = q.shape
  skv, hkv = k.shape[1], k.shape[2]
  g = hq // hkv
  qg = q.reshape(b, sq, hkv, g, d)
  s = np.einsum("bqhgd,bkhd->bhgqk", qg, k) * d ** -0.5
  if sq > 1:
    qpos = np.arange(sq)[:, None] + (skv - sq)
    s = np.where(np.arange(skv)[None, :] <= qpos, s, -np.inf)
  s = s - s.max(axis=-1, keepdims=True)
  p = np.exp(s)
  p /= p.sum(axis=-1, keepdims=True)
  o = np.einsum("bhgqk,bkhd->bqhgd", p, v)
  return o.reshape(b, sq, hq, d)


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Case:
  name: str
  kind: str  # "dot" or "attn"
  make_inputs: Callable
  variants: dict  # variant name -> callable(**inputs)
  oracle: Callable
  fmt: str | None = None

  def fn(self, variant: str):
    f = self.variants[variant]
    names = self.arg_names

    def wrapped(*args):
      return f(**dict(zip(names, args)))

    wrapped.__name__ = f"{self.name}__{variant}"
    return wrapped

  @property
  def arg_names(self):
    return {
        "bf16_dot": ("x", "w"),
        "mx_dot": ("xq", "xs", "wq", "ws"),
        "rmsnorm_quant_dot": ("x", "gamma", "wq", "ws"),
        "gqa": ("q", "k", "v"),
    }[self.family]

  @property
  def family(self):
    if self.name.startswith("mx"):
      return "mx_dot"
    if self.name.startswith("rmsnorm"):
      return "rmsnorm_quant_dot"
    if self.name.startswith("gqa"):
      return "gqa"
    return "bf16_dot"

  def args(self, inputs):
    return tuple(inputs[n] for n in self.arg_names)


def _mx_case(fmt):
  return Case(
      name=f"mx{fmt}_dot", kind="dot", fmt=fmt,
      make_inputs=functools.partial(mx_dot_inputs, fmt=fmt),
      variants={"scaled_dot": mx_scaled_dot, "dequant_dot": mx_dequant_dot},
      oracle=mx_dot_oracle)


def _rms_case(fmt):
  return Case(
      name=f"rmsnorm_mx{fmt}_dot", kind="dot", fmt=fmt,
      make_inputs=functools.partial(rmsnorm_quant_dot_inputs, fmt=fmt),
      variants={
          "scaled_dot": functools.partial(rmsnorm_quant_scaled_dot, fmt=fmt),
          "bf16_dot": rmsnorm_bf16_dot,
      },
      oracle=rmsnorm_quant_dot_oracle)


CASES = {
    "bf16_dot": Case("bf16_dot", "dot", bf16_dot_inputs, {"dot": bf16_dot}, bf16_dot_oracle),
    "mxe4m3_dot": _mx_case("e4m3"),
    "mxe5m2_dot": _mx_case("e5m2"),
    "mxe2m1_dot": _mx_case("e2m1"),
    "rmsnorm_mxe4m3_dot": _rms_case("e4m3"),
    "gqa": Case("gqa", "attn", gqa_inputs,
                {"einsum": gqa_einsum,
                 "sdpa_xla": functools.partial(gqa_sdpa, implementation="xla"),
                 "sdpa_cudnn": functools.partial(gqa_sdpa, implementation="cudnn")},
                gqa_oracle),
}

DEFAULT_VARIANT = {
    "bf16_dot": "dot", "mxe4m3_dot": "scaled_dot", "mxe5m2_dot": "scaled_dot",
    "mxe2m1_dot": "scaled_dot", "rmsnorm_mxe4m3_dot": "scaled_dot", "gqa": "einsum",
}


def cost(case: Case, shape) -> tuple[float, float]:
  """(flops, minimum HBM bytes): each input read once, output written once."""
  if case.kind == "dot":
    m, n, k = shape.M, shape.N, shape.K
    flops = 2.0 * m * n * k
    if case.family == "bf16_dot":
      in_bytes = 2 * (m * k + n * k)
    elif case.family == "mx_dot":
      eb = 0.5 if case.fmt == "e2m1" else 1.0
      in_bytes = eb * (m * k + n * k) + (m + n) * k / MX_BLOCK
    else:  # rmsnorm: bf16 activations in, quantized weights
      eb = 0.5 if case.fmt == "e2m1" else 1.0
      in_bytes = 2 * m * k + 2 * k + eb * n * k + n * k / MX_BLOCK
    return flops, in_bytes + 2 * m * n
  s = shape
  flops = 4.0 * s.B * s.Hq * s.Sq * s.Skv * s.D
  if s.causal:
    flops /= 2
  nbytes = 2 * s.B * (2 * s.Sq * s.Hq * s.D + 2 * s.Skv * s.Hkv * s.D)
  return flops, nbytes


def parse_shape(case: Case, text: str):
  """'M,N,K' for dot cases, 'B,Sq,Skv' for attention."""
  vals = [int(v) for v in text.split(",")]
  return DotShape(*vals) if case.kind == "dot" else AttnShape(*vals)
