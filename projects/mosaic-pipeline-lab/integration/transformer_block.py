"""An MoE FFN block with the Pallas grouped GEMM embedded in a full JAX graph.

    x -> RMSNorm -> router -> top-k -> sort rows by expert -> gather
      -> GMM(w1: gate|up) -> SwiGLU -> GMM(w2: down)
      -> un-sort (weighted scatter-add) -> + residual

The two GMMs share one visit schedule (same routing, same ``tm``).

``variant`` selects how the weights / shapes meet the kernel boundary; the
"bad" variants reproduce common integration mistakes so that
``check_xla_boundary.py`` can be validated against them:

* ``clean``          weights stored kernel-native ([E, K, N] row-major).
* ``clean_gelu_v4``  GELU MLP with bias; bias + GELU fused into GMM-1 (v4).
* ``torch_native``   weights stored torch-style [E, N, K]; the kernel reads
                     them in place (``transpose_rhs=True``).
* ``torch_swapaxes`` the same torch-style weights, but ``jnp.swapaxes`` in
                     the wrapper -> XLA materializes a transposed copy of the
                     weights on every call.
* ``pad_k256``       the down projection is fed through a wrapper that pads
                     K = d_ff = 1408 to a multiple of 256 (what a kernel with
                     a K-alignment requirement forces) -> a padded copy of
                     the weights (and activations) on every call.

Default shapes follow DeepSeek-V2-Lite's MoE layer (E=64, d_model=2048,
d_ff=1408, top-6).
"""
from __future__ import annotations

import dataclasses
import functools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from kernels import common, gmm_v3, gmm_v4  # noqa: E402
from kernels import tiling as tiling_lib  # noqa: E402

VARIANTS = ("clean", "clean_gelu_v4", "torch_native", "torch_swapaxes",
            "pad_k256")
EXPECT_CLEAN = {"clean": True, "clean_gelu_v4": True, "torch_native": True,
                "torch_swapaxes": False, "pad_k256": False}


@dataclasses.dataclass(frozen=True)
class MoEConfig:
  d_model: int = 2048
  d_ff: int = 1408
  experts: int = 64
  top_k: int = 6
  tokens: int = 512


def init_params(cfg: MoEConfig, *, torch_layout: bool, gelu: bool = False,
                seed: int = 0):
  k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(seed), 4)
  d, f, e = cfg.d_model, cfg.d_ff, cfg.experts
  f1 = f if gelu else 2 * f        # GELU MLP: up only; SwiGLU: gate|up
  w1 = jax.random.normal(k1, (e, d, f1), jnp.float32) / np.sqrt(d)
  w2 = jax.random.normal(k2, (e, f, d), jnp.float32) / np.sqrt(f)
  if torch_layout:                 # nn.Linear stores [out_features, in_features]
    w1, w2 = jnp.swapaxes(w1, 1, 2), jnp.swapaxes(w2, 1, 2)
  return {
      "norm": jnp.ones((d,), jnp.float32),
      "router": (jax.random.normal(k3, (d, e), jnp.float32) / np.sqrt(d)
                 ).astype(jnp.bfloat16),
      "w1": w1.astype(jnp.bfloat16),
      "w2": w2.astype(jnp.bfloat16),
      "b1": jax.random.normal(k4, (e, f1), jnp.float32) * 0.02,
  }


def rmsnorm(x, w, eps=1e-6):
  xf = x.astype(jnp.float32)
  y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
  return (y * w).astype(x.dtype)


def route(h, router, top_k):
  logits = jnp.dot(h, router, preferred_element_type=jnp.float32)
  probs = jax.nn.softmax(logits, axis=-1)
  topv, topi = jax.lax.top_k(probs, top_k)
  topv = topv / jnp.sum(topv, axis=-1, keepdims=True)
  flat_e = topi.reshape(-1).astype(jnp.int32)
  order = jnp.argsort(flat_e, stable=True)
  group_sizes = jnp.bincount(flat_e, length=router.shape[1]).astype(jnp.int32)
  return order, group_sizes, topv.reshape(-1)


def moe_block(params, x, *, cfg: MoEConfig, variant: str = "clean",
              backend: str = "triton"):
  if variant not in VARIANTS:
    raise ValueError(variant)
  t, d = x.shape
  e, f, k = cfg.experts, cfg.d_ff, cfg.top_k
  h = rmsnorm(x, params["norm"])
  order, gs, weights = route(h, params["router"], k)
  tok = order // k
  xs = h[tok]                                     # [T*k, D] rows by expert
  m = t * k
  gelu = variant == "clean_gelu_v4"
  n1 = f if gelu else 2 * f
  tm = tiling_lib.gpu_tiling(m, d, n1, e).tm
  sched = common.make_schedule(gs, m, tm)        # shared by both GMMs
  w1, w2 = params["w1"], params["w2"]
  kw = dict(backend=backend, schedule=sched)

  if variant == "torch_native":
    y1 = gmm_v3(xs, w1, gs, transpose_rhs=True, **kw)
  elif variant == "torch_swapaxes":
    y1 = gmm_v3(xs, jnp.swapaxes(w1, 1, 2), gs, **kw)
  elif gelu:
    y1 = gmm_v4(xs, w1, gs, bias=params["b1"], activation="gelu_tanh", **kw)
  else:
    y1 = gmm_v3(xs, w1, gs, **kw)

  if gelu:
    act = y1
  else:
    g, u = y1[:, :f].astype(jnp.float32), y1[:, f:].astype(jnp.float32)
    act = (g * jax.nn.sigmoid(g) * u).astype(xs.dtype)

  if variant == "torch_native":
    y2 = gmm_v3(act, w2, gs, transpose_rhs=True, **kw)
  elif variant == "torch_swapaxes":
    y2 = gmm_v3(act, jnp.swapaxes(w2, 1, 2), gs, **kw)
  elif variant == "pad_k256":
    kp = common.round_up(f, 256)
    y2 = gmm_v3(jnp.pad(act, ((0, 0), (0, kp - f))),
                jnp.pad(w2, ((0, 0), (0, kp - f), (0, 0))), gs, **kw)
  else:
    y2 = gmm_v3(act, w2, gs, **kw)

  contrib = y2.astype(jnp.float32) * weights[order][:, None]
  out = jnp.zeros((t, d), jnp.float32).at[tok].add(contrib)
  return x + out.astype(x.dtype)


def reference_block(params, x, *, cfg: MoEConfig, gelu: bool = False,
                    torch_layout: bool = False):
  """Same math with jax.lax.ragged_dot (XLA) instead of the Pallas kernels."""
  t, d = x.shape
  k, f = cfg.top_k, cfg.d_ff
  h = rmsnorm(x, params["norm"])
  order, gs, weights = route(h, params["router"], k)
  tok = order // k
  xs = h[tok]
  w1, w2 = params["w1"], params["w2"]
  if torch_layout:
    w1, w2 = jnp.swapaxes(w1, 1, 2), jnp.swapaxes(w2, 1, 2)
  y1 = jax.lax.ragged_dot(xs, w1, gs, preferred_element_type=jnp.float32)
  if gelu:
    rows = jnp.arange(xs.shape[0])
    gid = jnp.searchsorted(jnp.cumsum(gs), rows, side="right",
                           method="compare_all")
    act = common.apply_activation(
        y1 + params["b1"][jnp.minimum(gid, cfg.experts - 1)], "gelu_tanh"
    ).astype(xs.dtype)
  else:
    g, u = y1[:, :f], y1[:, f:]
    act = (g * jax.nn.sigmoid(g) * u).astype(xs.dtype)
  y2 = jax.lax.ragged_dot(act, w2, gs, preferred_element_type=jnp.float32)
  out = jnp.zeros((t, d), jnp.float32).at[tok].add(y2 * weights[order][:, None])
  return x + out.astype(x.dtype)


def make_inputs(cfg: MoEConfig, variant: str, seed: int = 0):
  params = init_params(cfg, torch_layout=variant.startswith("torch"),
                       gelu=variant == "clean_gelu_v4", seed=seed)
  x = jax.random.normal(jax.random.PRNGKey(seed + 100),
                        (cfg.tokens, cfg.d_model), jnp.bfloat16)
  return params, x


def jitted_block(cfg: MoEConfig, variant: str, backend: str = "triton"):
  return jax.jit(functools.partial(moe_block, cfg=cfg, variant=variant,
                                   backend=backend))
