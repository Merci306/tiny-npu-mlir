"""v3: software pipelining / multi-buffering of the K loop.

GPU (Pallas -> Triton): the Triton backend of Pallas does not expose async
copies, so pipelining is requested from Triton's loop pipeliner through
``CompilerParams(num_stages=S)``: the K loop of the v2 kernel is rewritten
into an S-deep ring of shared-memory buffers filled by ``cp.async``
(LDGSTS on sm_80+) while the tensor cores work on an earlier stage.  The
kernel body is identical to v2; only the pipeline depth changes, which makes
v2 -> v3 a clean ablation (``results/sweep_stages_*.json``; the LDGSTS
instruction counts from Nsight Compute are in ``results/ncu_pipeline_*.txt``,
produced by ``profiling/ncu_pipeline_evidence.sh``).  Mosaic GPU (``plgpu``,
explicit TMA + barriers) targets sm_90a/sm_100a; ``tools/probe_mosaic_gpu.py``
records what happens on sm_86/sm_120.

TPU (Pallas -> Mosaic): the K loop is an explicit ``pltpu.emit_pipeline``
over HBM refs: while the MXU consumes block k, the DMA engine is already
fetching block k+1 (``pl.Buffered(2)``, double buffering) or k+1..k+2
(``pl.Buffered(3)``).  The output tile goes through the outer pallas_call
BlockSpec, so its write-back is asynchronous too and consecutive visits of the
same m-tile keep it resident in VMEM.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax import pallas as pl
from jax.pallas import tpu as pltpu

from kernels import common
from kernels import runtime
from kernels import tiling as tiling_lib
from kernels.common import Epilogue, Tiling, QUANT_BLOCK
from kernels.v2_vectorized_tile import pad_for_tpu, triton_scheduled_gmm


# ----------------------------------------------------------------------------
# TPU kernel template (also used by v4 with a non-trivial epilogue)
# ----------------------------------------------------------------------------
def _make_tpu_kernel(*, E, tm, tn, tk, nk, buffers: int, epilogue: Epilogue):

  def kernel(offs_ref, gid_ref, mt_ref, nv_ref, lhs_hbm, rhs_hbm, *rest):
    rest = list(rest)
    bias_ref = rest.pop(0) if epilogue.bias else None
    out_ref = rest.pop(0)
    scale_ref = rest.pop(0) if epilogue.quant else None
    (acc_ref,) = rest
    j = pl.program_id(0)
    v = pl.program_id(1)

    @pl.when(v < nv_ref[0])
    def _():
      g = gid_ref[v]
      mt = mt_ref[v]
      start = offs_ref[g]
      end = offs_ref[g + 1]
      acc_ref[...] = jnp.zeros_like(acc_ref)

      @pl.when(g < E)
      def _():
        def inner(a_ref, b_ref):
          acc_ref[...] += jnp.dot(a_ref[...], b_ref[...],
                                  preferred_element_type=jnp.float32)

        mode = pl.Buffered(buffers)
        pltpu.emit_pipeline(
            inner,
            grid=(nk,),
            in_specs=[
                pl.BlockSpec((tm, tk), lambda k: (mt, k), pipeline_mode=mode),
                pl.BlockSpec((None, tk, tn), lambda k: (g, k, j),
                             pipeline_mode=mode),
            ],
        )(lhs_hbm, rhs_hbm)

      rows = mt * tm + lax.broadcasted_iota(jnp.int32, (tm, tn), 0)
      mask = (rows >= start) & (rows < end)
      routed = g < E
      y = acc_ref[...]
      if bias_ref is not None:
        y = y + bias_ref[...].astype(jnp.float32)          # (1, tn) broadcast
      y = common.apply_activation(y, epilogue.activation)
      y = jnp.where(routed, y, 0.0)    # tail rows stay exactly zero
      if epilogue.quant is None:
        out_ref[...] = jnp.where(mask, y, out_ref[...].astype(jnp.float32)
                                 ).astype(out_ref.dtype)
      else:
        rmask = mask[:, :1]
        for b in range(tn // QUANT_BLOCK):                    # static unroll
          sl = slice(b * QUANT_BLOCK, (b + 1) * QUANT_BLOCK)
          q, scale = common.quantize_block(y[:, sl], keepdims=True)
          out_ref[:, sl] = jnp.where(mask[:, sl], q.astype(jnp.int8),
                                     out_ref[:, sl])
          scale_ref[:, b:b + 1] = jnp.where(rmask, scale,
                                            scale_ref[:, b:b + 1])

  return kernel


def tpu_scheduled_gmm(lhs, rhs, group_sizes, *, tiling: Tiling, out_dtype,
                      interpret: bool, buffers: int = 2,
                      epilogue: Epilogue = Epilogue(), bias=None,
                      name: str = "gmm_tpu"):
  m, _ = lhs.shape
  e, _, n = rhs.shape
  tm, tn, tk = tiling.tm, tiling.tn, tiling.tk
  if epilogue.quant:
    # Scales are [M, N/128]; a legal Mosaic block needs its last dim to be a
    # multiple of 128 or the full extent, so quantized outputs use tn = N.
    tn = common.round_up(n, QUANT_BLOCK)
    tm = max(tm, 32)                    # int8 native tile is (32, 128)
  lhs, rhs, (mp, kp, np_) = pad_for_tpu(lhs, rhs, tm, tk, tn)
  sched = common.make_schedule(group_sizes, m, tm, m_pad=mp)
  mv = common.max_visits(mp, tm, e)
  kernel = _make_tpu_kernel(E=e, tm=tm, tn=tn, tk=tk, nk=kp // tk,
                            buffers=buffers, epilogue=epilogue)

  def out_map(j, v, offs, gid, mt, nv):
    return mt[v], j

  in_specs = [pl.BlockSpec(memory_space=pl.ANY),
              pl.BlockSpec(memory_space=pl.ANY)]
  args = [*sched, lhs, rhs]
  if epilogue.bias:
    if bias is None:
      raise ValueError("epilogue.bias=True needs a bias array [E, N]")
    bias3 = jnp.pad(bias.astype(jnp.float32), ((0, 0), (0, np_ - n)))[:, None, :]

    def bias_map(j, v, offs, gid, mt, nv):
      return jnp.minimum(gid[v], e - 1), 0, j

    in_specs.append(pl.BlockSpec((None, 1, tn), bias_map))
    args.append(bias3)
  if epilogue.quant:
    nb = np_ // QUANT_BLOCK
    out_shape = (jax.ShapeDtypeStruct((mp, np_), jnp.int8),
                 jax.ShapeDtypeStruct((mp, nb), jnp.float32))
    out_specs = (pl.BlockSpec((tm, tn), out_map),
                 pl.BlockSpec((tm, nb), out_map))
  else:
    out_shape = jax.ShapeDtypeStruct((mp, np_), out_dtype)
    out_specs = pl.BlockSpec((tm, tn), out_map)
  out = pl.pallas_call(
      kernel,
      out_shape=out_shape,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=4,
          grid=(np_ // tn, mv),
          in_specs=in_specs,
          out_specs=out_specs,
          scratch_shapes=[pltpu.VMEM((tm, tn), jnp.float32)],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary")),
      interpret=runtime.tpu_interpret_params() if interpret else False,
      name=name,
  )(*args)
  if epilogue.quant:
    q, s = out
    return q[:m, :n], s[:m, : common.cdiv(n, QUANT_BLOCK)]
  return out[:m, :n]


# ----------------------------------------------------------------------------
def gmm_v3(lhs, rhs, group_sizes, *, backend: str = "triton",
           tiling: Tiling | None = None, out_dtype=None,
           transpose_rhs: bool = False, schedule=None, buffers: int = 2):
  """Scheduled grouped GEMM with a software-pipelined K loop."""
  runtime.check_backend(backend)
  out_dtype = common.out_dtype_of(lhs.dtype, out_dtype)
  m, k = lhs.shape
  e = rhs.shape[0]
  n = rhs.shape[1] if transpose_rhs else rhs.shape[2]
  if backend in runtime.TRITON_BACKENDS:
    t = tiling or tiling_lib.gpu_tiling(m, k, n, e)
    return triton_scheduled_gmm(lhs, rhs, group_sizes, tiling=t,
                                out_dtype=out_dtype,
                                interpret=backend == "triton_interpret",
                                transpose_rhs=transpose_rhs,
                                schedule=schedule, name="gmm_v3")
  if transpose_rhs:
    raise NotImplementedError("transpose_rhs is GPU-only in this repo")
  return tpu_scheduled_gmm(lhs, rhs, group_sizes,
                           tiling=tiling or tiling_lib.tpu_tiling(m, k, n, e),
                           out_dtype=out_dtype,
                           interpret=backend == "tpu_interpret",
                           buffers=buffers, name="gmm_v3_tpu")
