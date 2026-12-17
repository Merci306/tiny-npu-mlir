"""v1: naive blocking -- the functional baseline and performance floor.

What makes it naive (deliberately):

* Expert-major dense grid ``(E + 1, cdiv(M, tm), cdiv(N, tn))``: every expert
  gets ``cdiv(M, tm)`` m-tiles because the group size is only known at run
  time.  Programs whose tile lies outside the expert's rows exit immediately,
  but they are still launched (GPU) or stepped through (TPU).
* Small fixed tiles that ignore the matrix-unit shape (GPU 32x32x32,
  TPU 16x128 with the whole K in VMEM).
* No software pipelining: ``num_stages=1`` on GPU, synchronous DMAs on TPU
  (copy in -> compute -> copy out, nothing overlaps).
* GPU tiles start at the group's first row, so every lhs load is an unaligned
  dynamic slice.  The TPU variant must use tile-aligned windows (DMA layout
  rules) and therefore does a read-modify-write of output tiles shared by two
  groups.

The extra "expert" E is the tail group (rows past sum(group_sizes)) that
writes zeros, matching ``jax.lax.ragged_dot``.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax import pallas as pl
from jax.experimental.pallas import triton as plt
from jax.pallas import tpu as pltpu

from kernels import common
from kernels import runtime
from kernels.common import Tiling, cdiv, round_up

V1_TILING = Tiling(tm=32, tn=32, tk=32, num_warps=4, num_stages=1)
V1_TPU_TILING = Tiling(tm=16, tn=128, tk=0)  # tk unused: whole K in VMEM


# ----------------------------------------------------------------------------
# GPU (Pallas -> Triton)
# ----------------------------------------------------------------------------
def _v1_triton_kernel(offs_ref, lhs_ref, rhs_ref, out_ref, *, E, K, N, tm, tn,
                      tk):
  e = pl.program_id(0)
  i = pl.program_id(1)
  j = pl.program_id(2)
  start = offs_ref[e]
  end = offs_ref[e + 1]
  row0 = start + i * tm          # group-relative tiling: unaligned row starts

  @pl.when(row0 < end)
  def _():
    rows = row0 + jnp.arange(tm, dtype=jnp.int32)
    rmask = rows < end
    smask = rmask[:, None]
    if N % tn:
      cols = j * tn + jnp.arange(tn, dtype=jnp.int32)
      smask = smask & (cols < N)[None, :]
    dst = out_ref.at[pl.ds(row0, tm), pl.ds(j * tn, tn)]

    @pl.when(e == E)
    def _():
      plt.store(dst, jnp.zeros((tm, tn), out_ref.dtype), mask=smask)

    @pl.when(e < E)
    def _():
      def body(kk, acc):
        k0 = kk * tk
        a_mask = rmask[:, None]
        b_mask = None
        if K % tk:
          ks = k0 + jnp.arange(tk, dtype=jnp.int32)
          a_mask = a_mask & (ks < K)[None, :]
          b_mask = (ks < K)[:, None]
        if N % tn:
          cols = j * tn + jnp.arange(tn, dtype=jnp.int32)
          cm = (cols < N)[None, :]
          b_mask = cm if b_mask is None else b_mask & cm
        a = plt.load(lhs_ref.at[pl.ds(row0, tm), pl.ds(k0, tk)],
                     mask=a_mask, other=0.0)
        b_src = rhs_ref.at[e, pl.ds(k0, tk), pl.ds(j * tn, tn)]
        b = (plt.load(b_src) if b_mask is None
             else plt.load(b_src, mask=b_mask, other=0.0))
        return acc + jnp.dot(a, b, preferred_element_type=jnp.float32)

      acc = lax.fori_loop(0, cdiv(K, tk), body,
                          jnp.zeros((tm, tn), jnp.float32))
      plt.store(dst, acc.astype(out_ref.dtype), mask=smask)


def _gmm_v1_triton(lhs, rhs, group_sizes, *, tiling, out_dtype, interpret):
  m, k = lhs.shape
  e, _, n = rhs.shape
  tm, tn, tk = tiling.tm, tiling.tn, tiling.tk
  offsets = common.make_offsets(group_sizes, m)
  kernel = functools.partial(_v1_triton_kernel, E=e, K=k, N=n, tm=tm, tn=tn,
                             tk=tk)
  return pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct((m, n), out_dtype),
      grid=(e + 1, cdiv(m, tm), cdiv(n, tn)),
      compiler_params=plt.CompilerParams(num_warps=tiling.num_warps,
                                         num_stages=1),
      interpret=interpret,
      name="gmm_v1",
  )(offsets, lhs, rhs)


# ----------------------------------------------------------------------------
# TPU (Pallas -> Mosaic)
# ----------------------------------------------------------------------------
def _v1_tpu_kernel(offs_ref, lhs_hbm, rhs_hbm, out_hbm, lhs_v, rhs_v, out_v, *,
                   E, tm, tn):
  e = pl.program_id(0)
  i = pl.program_id(1)
  j = pl.program_id(2)
  start = offs_ref[e]
  end = offs_ref[e + 1]
  row0 = i * tm
  hit = (row0 < end) & (row0 + tm > start)

  @pl.when(hit)
  def _():
    dst = out_hbm.at[pl.ds(row0, tm), pl.ds(j * tn, tn)]
    # The tile may also hold rows of the neighbouring group: read-modify-write.
    pltpu.sync_copy(dst, out_v)
    rows = row0 + lax.broadcasted_iota(jnp.int32, (tm, tn), 0)
    mask = (rows >= start) & (rows < end)

    @pl.when(e < E)
    def _():
      pltpu.sync_copy(lhs_hbm.at[pl.ds(row0, tm)], lhs_v)
      pltpu.sync_copy(rhs_hbm.at[e, :, pl.ds(j * tn, tn)], rhs_v)
      acc = jnp.dot(lhs_v[...], rhs_v[...], preferred_element_type=jnp.float32)
      out_v[...] = jnp.where(mask, acc,
                             out_v[...].astype(jnp.float32)).astype(out_v.dtype)

    @pl.when(e == E)
    def _():
      out_v[...] = jnp.where(mask, jnp.zeros_like(out_v), out_v[...])

    pltpu.sync_copy(out_v, dst)


def _gmm_v1_tpu(lhs, rhs, group_sizes, *, tiling, out_dtype, interpret):
  m, k = lhs.shape
  e, _, n = rhs.shape
  tm, tn = tiling.tm, tiling.tn
  mp, kp, np_ = round_up(m, tm), round_up(k, 128), round_up(n, tn)
  if (mp, kp) != (m, k):
    lhs = jnp.pad(lhs, ((0, mp - m), (0, kp - k)))
  if (kp, np_) != (k, n):
    rhs = jnp.pad(rhs, ((0, 0), (0, kp - k), (0, np_ - n)))
  offsets = common.make_offsets(group_sizes, m, mp)
  kernel = functools.partial(_v1_tpu_kernel, E=e, tm=tm, tn=tn)
  out = pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct((mp, np_), out_dtype),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          grid=(e + 1, mp // tm, np_ // tn),
          in_specs=[pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pl.ANY)],
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
          scratch_shapes=[pltpu.VMEM((tm, kp), lhs.dtype),
                          pltpu.VMEM((kp, tn), rhs.dtype),
                          pltpu.VMEM((tm, tn), out_dtype)],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary", "arbitrary", "arbitrary")),
      interpret=runtime.tpu_interpret_params() if interpret else False,
      name="gmm_v1_tpu",
  )(offsets, lhs, rhs)
  return out[:m, :n]


# ----------------------------------------------------------------------------
def gmm_v1(lhs, rhs, group_sizes, *, backend: str = "triton",
           tiling: Tiling | None = None, out_dtype=None):
  """Naive grouped GEMM.  See module docstring."""
  runtime.check_backend(backend)
  out_dtype = common.out_dtype_of(lhs.dtype, out_dtype)
  if backend in runtime.TRITON_BACKENDS:
    return _gmm_v1_triton(lhs, rhs, group_sizes, tiling=tiling or V1_TILING,
                          out_dtype=out_dtype,
                          interpret=backend == "triton_interpret")
  return _gmm_v1_tpu(lhs, rhs, group_sizes, tiling=tiling or V1_TPU_TILING,
                     out_dtype=out_dtype, interpret=backend == "tpu_interpret")
