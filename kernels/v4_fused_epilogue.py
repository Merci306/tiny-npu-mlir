"""v4: fused epilogue (bias + activation + int8 block quantization).

Without fusion an MoE expert MLP does ``gmm -> (+bias) -> act -> quantize`` as
separate XLA ops; even when XLA fuses the elementwise tail into one loop
fusion, the [M, N] GEMM result still makes a round trip through HBM (write
bf16, read bf16, write int8 + scales).  v4 applies the epilogue to the f32
accumulator while the tile is still in registers (GPU) / VMEM (TPU), so only
the final tensor is written.

Quantization format ("int8_row128"): one f32 scale per row per 128 columns
(1x128 block scaling), ``q = clip(floor(y / scale + 0.5), -127, 127)``,
``scale = max|y_block| / 127``.  Outputs: ``q`` int8 [M, N] and
``scale`` f32 [M, cdiv(N, 128)].

The mainloop is the v3 pipelined loop on both backends.
"""
from __future__ import annotations

import jax.numpy as jnp

from kernels import common
from kernels import runtime
from kernels import tiling as tiling_lib
from kernels.common import Epilogue, Tiling, QUANT_BLOCK
from kernels.v2_vectorized_tile import triton_scheduled_gmm
from kernels.v3_pipelined_prefetch import tpu_scheduled_gmm


def gmm_v4(lhs, rhs, group_sizes, *, bias=None, activation: str = "none",
           quant: str | None = None, backend: str = "triton",
           tiling: Tiling | None = None, out_dtype=None,
           transpose_rhs: bool = False, schedule=None, buffers: int = 2):
  """Grouped GEMM with a fused epilogue.

  Returns ``out`` [M, N] (``out_dtype``), or ``(q, scale)`` when ``quant``.
  """
  runtime.check_backend(backend)
  epilogue = Epilogue(bias=bias is not None, activation=activation,
                      quant=quant)
  out_dtype = common.out_dtype_of(lhs.dtype, out_dtype)
  m, k = lhs.shape
  e = rhs.shape[0]
  n = rhs.shape[1] if transpose_rhs else rhs.shape[2]
  if backend in runtime.TRITON_BACKENDS:
    t = tiling or tiling_lib.gpu_tiling(m, k, n, e)
    if quant:
      t = t.replace(tn=QUANT_BLOCK)
    return triton_scheduled_gmm(lhs, rhs, group_sizes, tiling=t,
                                out_dtype=out_dtype,
                                interpret=backend == "triton_interpret",
                                epilogue=epilogue, bias=bias,
                                transpose_rhs=transpose_rhs,
                                schedule=schedule, name="gmm_v4")
  if transpose_rhs:
    raise NotImplementedError("transpose_rhs is GPU-only in this repo")
  return tpu_scheduled_gmm(lhs, rhs, group_sizes,
                           tiling=tiling or tiling_lib.tpu_tiling(m, k, n, e),
                           out_dtype=out_dtype,
                           interpret=backend == "tpu_interpret",
                           buffers=buffers, epilogue=epilogue, bias=bias,
                           name="gmm_v4_tpu")


def unfused_epilogue(y, group_sizes, *, bias=None, activation="none",
                     quant=None):
  """The same epilogue as separate XLA ops (the baseline v4 is compared to).

  ``y`` is the [M, N] GEMM output (any float dtype).  Rows past
  ``sum(group_sizes)`` stay zero.
  """
  m, n = y.shape
  yf = y.astype(jnp.float32)
  offsets = common.make_offsets(group_sizes, m)
  rows = jnp.arange(m, dtype=jnp.int32)
  if bias is not None:
    gid = jnp.searchsorted(offsets[1:-1], rows, side="right",
                           method="compare_all")
    yf = yf + bias.astype(jnp.float32)[jnp.minimum(gid, bias.shape[0] - 1)]
  yf = common.apply_activation(yf, activation)
  routed = (rows < offsets[-2])[:, None]
  yf = jnp.where(routed, yf, 0.0)
  if quant is None:
    return yf.astype(y.dtype)
  nb = common.cdiv(n, QUANT_BLOCK)
  yp = jnp.pad(yf, ((0, 0), (0, nb * QUANT_BLOCK - n))).reshape(m, nb,
                                                               QUANT_BLOCK)
  amax = jnp.max(jnp.abs(yp), axis=2)
  inv = jnp.where(amax > 0, 127.0 / amax, 0.0)
  q = jnp.clip(jnp.floor(yp * inv[:, :, None] + 0.5), -127, 127)
  q = q.reshape(m, nb * QUANT_BLOCK)[:, :n].astype(jnp.int8)
  return q, amax / 127.0
