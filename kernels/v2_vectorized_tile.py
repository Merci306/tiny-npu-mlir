"""v2: compact visit schedule + tiles aligned to the matrix units.

Changes relative to v1:

* The dynamic ``group_sizes`` are turned into a compact (group, m-tile) visit
  list (``common.make_schedule``, same idea as megablox's group metadata).
  The grid is ``max_visits x n_tiles`` with ``max_visits = cdiv(M, tm) + E``;
  empty experts get no visit, and visits past ``num_visits`` exit at once.
* m-tiles are aligned to the global ``tm`` grid (``pl.multiple_of`` hints, so
  loads vectorize); a tile shared by two experts is visited once per expert
  and each visit stores only its own rows (disjoint masked stores, no RMW).
* Tile sizes follow the tensor-core/MXU granularity (``kernels/tiling.py``)
  and an L2-friendly rasterization groups ``group_m`` visits together.
* Still NO software pipelining: GPU ``num_stages=1``; TPU copies are
  synchronous ``pltpu.sync_copy`` calls inside the K loop.

The GPU kernel below is the template that v3 (pipelining) and v4 (fused
epilogue) reuse with different knobs.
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
from kernels import tiling as tiling_lib
from kernels.common import Epilogue, Tiling, cdiv, round_up


# ----------------------------------------------------------------------------
# GPU (Pallas -> Triton): scheduled kernel template
# ----------------------------------------------------------------------------
def _swizzle(pid, num_rows: int, num_cols: int, group: int):
  """Maps a 1-D program id to (visit, n-tile) in groups of ``group`` visits."""
  if group <= 1:
    return pid // num_cols, pid % num_cols
  width = group * num_cols
  first = (pid // width) * group
  size = jnp.minimum(num_rows - first, group)
  local = pid % width
  return first + local % size, local // size


def _make_triton_kernel(*, E, M, K, N, tm, tn, tk, mv, n_tiles, group_m,
                        transpose_rhs, epilogue: Epilogue):
  nk = cdiv(K, tk)

  def kernel(offs_ref, gid_ref, mt_ref, nv_ref, lhs_ref, rhs_ref, *rest):
    rest = list(rest)
    bias_ref = rest.pop(0) if epilogue.bias else None
    out_ref = rest.pop(0)
    scale_ref = rest.pop(0) if epilogue.quant else None

    v, j = _swizzle(pl.program_id(0), mv, n_tiles, group_m)

    @pl.when(v < nv_ref[0])
    def _():
      g = gid_ref[v]
      mt = mt_ref[v]
      start = offs_ref[g]
      end = offs_ref[g + 1]
      row0 = pl.multiple_of(mt * tm, tm)
      col0 = pl.multiple_of(j * tn, tn)
      rows = row0 + jnp.arange(tm, dtype=jnp.int32)
      cols = col0 + jnp.arange(tn, dtype=jnp.int32)
      rsel = (rows >= start) & (rows < end)
      smask = rsel[:, None]
      if N % tn:
        smask = smask & (cols < N)[None, :]
      out_dst = out_ref.at[pl.ds(row0, tm), pl.ds(col0, tn)]

      def store(y, scale):
        plt.store(out_dst, y.astype(out_ref.dtype), mask=smask)
        if scale_ref is not None:
          plt.store(scale_ref.at[pl.ds(row0, tm), j], scale, mask=rsel)

      @pl.when(g >= E)          # tail group: rows that no expert owns
      def _():
        store(jnp.zeros((tm, tn), jnp.float32),
              jnp.zeros((tm,), jnp.float32) if scale_ref is not None else None)

      @pl.when(g < E)
      def _():
        a_mask = (rows < M)[:, None] if M % tm else None

        def body(kk, acc):
          k0 = pl.multiple_of(kk * tk, tk)
          am, bm = a_mask, None
          if K % tk:
            kin = (k0 + jnp.arange(tk, dtype=jnp.int32)) < K
            am = kin[None, :] if am is None else am & kin[None, :]
            bm = kin[None, :] if transpose_rhs else kin[:, None]
          if N % tn:
            cin = cols < N
            cm = cin[:, None] if transpose_rhs else cin[None, :]
            bm = cm if bm is None else bm & cm
          a_src = lhs_ref.at[pl.ds(row0, tm), pl.ds(k0, tk)]
          a = plt.load(a_src) if am is None else plt.load(a_src, mask=am,
                                                          other=0.0)
          if transpose_rhs:   # rhs is [E, N, K] (e.g. torch Linear layout)
            b_src = rhs_ref.at[g, pl.ds(col0, tn), pl.ds(k0, tk)]
          else:
            b_src = rhs_ref.at[g, pl.ds(k0, tk), pl.ds(col0, tn)]
          b = plt.load(b_src) if bm is None else plt.load(b_src, mask=bm,
                                                          other=0.0)
          if transpose_rhs:
            return acc + lax.dot_general(
                a, b, (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32)
          return acc + jnp.dot(a, b, preferred_element_type=jnp.float32)

        acc = lax.fori_loop(0, nk, body, jnp.zeros((tm, tn), jnp.float32))
        y = acc
        if bias_ref is not None:
          b_src = bias_ref.at[g, pl.ds(col0, tn)]
          bias = (plt.load(b_src, mask=cols < N, other=0.0) if N % tn
                  else plt.load(b_src))
          y = y + bias.astype(jnp.float32)[None, :]
        y = common.apply_activation(y, epilogue.activation)
        if epilogue.quant:
          q, scale = common.quantize_block(y, keepdims=False)
          store(q, scale)
        else:
          store(y, None)

  return kernel


def triton_scheduled_gmm(lhs, rhs, group_sizes, *, tiling: Tiling,
                         out_dtype, interpret: bool,
                         epilogue: Epilogue = Epilogue(), bias=None,
                         transpose_rhs: bool = False,
                         schedule: common.Schedule | None = None,
                         name: str = "gmm_sched"):
  m, k = lhs.shape
  if transpose_rhs:
    e, n, _ = rhs.shape
  else:
    e, _, n = rhs.shape
  tm, tn, tk = tiling.tm, tiling.tn, tiling.tk
  if epilogue.quant and tn != common.QUANT_BLOCK:
    raise ValueError("int8_row128 quantization needs tn == 128 on GPU")
  if epilogue.bias and bias is None:
    raise ValueError("epilogue.bias=True needs a bias array [E, N]")
  mv = common.max_visits(m, tm, e)
  if schedule is None:
    schedule = common.make_schedule(group_sizes, m, tm)
  elif schedule.group_ids.shape[0] != mv:
    raise ValueError("schedule was built for a different (M, tm, E)")
  n_tiles = cdiv(n, tn)
  kernel = _make_triton_kernel(
      E=e, M=m, K=k, N=n, tm=tm, tn=tn, tk=tk, mv=mv, n_tiles=n_tiles,
      group_m=tiling.group_m, transpose_rhs=transpose_rhs, epilogue=epilogue)
  if epilogue.quant:
    out_shape = (jax.ShapeDtypeStruct((m, n), jnp.int8),
                 jax.ShapeDtypeStruct((m, n_tiles), jnp.float32))
  else:
    out_shape = jax.ShapeDtypeStruct((m, n), out_dtype)
  args = [*schedule, lhs, rhs] + ([bias] if epilogue.bias else [])
  return pl.pallas_call(
      kernel,
      out_shape=out_shape,
      grid=(mv * n_tiles,),
      compiler_params=plt.CompilerParams(num_warps=tiling.num_warps,
                                         num_stages=tiling.num_stages),
      interpret=interpret,
      name=name,
  )(*args)


# ----------------------------------------------------------------------------
# TPU (Pallas -> Mosaic): synchronous DMA, K-tiled, compact schedule
# ----------------------------------------------------------------------------
def _v2_tpu_kernel(offs_ref, gid_ref, mt_ref, nv_ref, lhs_hbm, rhs_hbm,
                   out_hbm, lhs_v, rhs_v, acc_v, out_v, *, E, tm, tn, tk, nk,
                   mv):
  j = pl.program_id(0)
  v = pl.program_id(1)
  nv = nv_ref[0]

  @pl.when(v < nv)
  def _():
    g = gid_ref[v]
    mt = mt_ref[v]
    start = offs_ref[g]
    end = offs_ref[g + 1]
    row0 = pl.multiple_of(mt * tm, tm)
    acc_v[...] = jnp.zeros_like(acc_v)

    @pl.when(g < E)
    def _():
      @pl.loop(0, nk)
      def _(kk):
        k0 = pl.multiple_of(kk * tk, tk)
        # Blocking copies: the MXU idles while each DMA is in flight.
        pltpu.sync_copy(lhs_hbm.at[pl.ds(row0, tm), pl.ds(k0, tk)], lhs_v)
        pltpu.sync_copy(rhs_hbm.at[g, pl.ds(k0, tk), pl.ds(j * tn, tn)], rhs_v)
        acc_v[...] += jnp.dot(lhs_v[...], rhs_v[...],
                              preferred_element_type=jnp.float32)

    rows = row0 + lax.broadcasted_iota(jnp.int32, (tm, tn), 0)
    mask = (rows >= start) & (rows < end)
    # out_v persists across the consecutive visits of one m-tile; every row of
    # the tile is owned by exactly one (extended) group, so after the last
    # visit the tile is complete and is written back once.
    out_v[...] = jnp.where(mask, acc_v[...],
                           out_v[...].astype(jnp.float32)).astype(out_v.dtype)
    nxt = jnp.minimum(v + 1, mv - 1)
    is_last = (v + 1 >= nv) | (mt_ref[nxt] != mt)

    @pl.when(is_last)
    def _():
      pltpu.sync_copy(out_v, out_hbm.at[pl.ds(row0, tm), pl.ds(j * tn, tn)])


def pad_for_tpu(lhs, rhs, tm, tk, tn):
  """Zero-pads M/K/N to tile multiples (an extra HBM pass when unaligned)."""
  m, k = lhs.shape
  _, _, n = rhs.shape
  mp, kp, np_ = round_up(m, tm), round_up(k, tk), round_up(n, tn)
  if (mp, kp) != (m, k):
    lhs = jnp.pad(lhs, ((0, mp - m), (0, kp - k)))
  if (kp, np_) != (k, n):
    rhs = jnp.pad(rhs, ((0, 0), (0, kp - k), (0, np_ - n)))
  return lhs, rhs, (mp, kp, np_)


def _gmm_v2_tpu(lhs, rhs, group_sizes, *, tiling, out_dtype, interpret):
  m, _ = lhs.shape
  e, _, n = rhs.shape
  tm, tn, tk = tiling.tm, tiling.tn, tiling.tk
  lhs, rhs, (mp, kp, np_) = pad_for_tpu(lhs, rhs, tm, tk, tn)
  sched = common.make_schedule(group_sizes, m, tm, m_pad=mp)
  mv = common.max_visits(mp, tm, e)
  kernel = functools.partial(_v2_tpu_kernel, E=e, tm=tm, tn=tn, tk=tk,
                             nk=kp // tk, mv=mv)
  out = pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct((mp, np_), out_dtype),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=4,
          grid=(np_ // tn, mv),
          in_specs=[pl.BlockSpec(memory_space=pl.ANY),
                    pl.BlockSpec(memory_space=pl.ANY)],
          out_specs=pl.BlockSpec(memory_space=pl.ANY),
          scratch_shapes=[pltpu.VMEM((tm, tk), lhs.dtype),
                          pltpu.VMEM((tk, tn), rhs.dtype),
                          pltpu.VMEM((tm, tn), jnp.float32),
                          pltpu.VMEM((tm, tn), out_dtype)],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary")),
      interpret=runtime.tpu_interpret_params() if interpret else False,
      name="gmm_v2_tpu",
  )(*sched, lhs, rhs)
  return out[:m, :n]


# ----------------------------------------------------------------------------
def gmm_v2(lhs, rhs, group_sizes, *, backend: str = "triton",
           tiling: Tiling | None = None, out_dtype=None,
           transpose_rhs: bool = False, schedule=None):
  """Scheduled grouped GEMM without software pipelining."""
  runtime.check_backend(backend)
  out_dtype = common.out_dtype_of(lhs.dtype, out_dtype)
  m, k = lhs.shape
  e = rhs.shape[0]
  n = rhs.shape[1] if transpose_rhs else rhs.shape[2]
  if backend in runtime.TRITON_BACKENDS:
    t = tiling or tiling_lib.gpu_tiling(m, k, n, e)
    t = t.replace(num_stages=1)      # v2 = no software pipelining
    return triton_scheduled_gmm(lhs, rhs, group_sizes, tiling=t,
                                out_dtype=out_dtype,
                                interpret=backend == "triton_interpret",
                                transpose_rhs=transpose_rhs,
                                schedule=schedule, name="gmm_v2")
  if transpose_rhs:
    raise NotImplementedError("transpose_rhs is GPU-only in this repo")
  return _gmm_v2_tpu(lhs, rhs, group_sizes,
                     tiling=tiling or tiling_lib.tpu_tiling(m, k, n, e),
                     out_dtype=out_dtype, interpret=backend == "tpu_interpret")
