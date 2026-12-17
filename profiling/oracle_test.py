"""Numerical oracle for every kernel version on every backend.

Each kernel output is compared with a float64 NumPy reference computed from
the same bf16 inputs (``kernels.common.reference_gmm``):

* cosine similarity >= 0.99999 and an element-wise bound
  ``|out - ref| <= 2^-8 |ref| + 2^-12 max|ref|`` (one bf16 rounding of the
  output plus f32 accumulation noise);
* rows not routed to any expert must be exactly zero;
* int8 epilogue: ``|q - q_ref| <= 1`` (rounding-boundary ties between f32 and
  f64), scales within 1e-6 relative, dequantized cosine >= 0.9999.

Shapes cover tile-aligned and non-aligned M/K/N, empty experts (including the
first and the last one), Zipf-skewed and one-hot routing, unrouted tail rows,
M smaller than a tile, and all-empty routing.

Run: ``pytest profiling/oracle_test.py [--backends=...]`` (see conftest.py).
"""
from __future__ import annotations

import functools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from kernels import (VERSIONS, export_for_tpu, gmm_v4,  # noqa: E402
                     run_tpu_interpret)
from kernels import common  # noqa: E402

# (name, M, K, N, E, routing) -- small enough for the interpret modes.
CASES = [
    ("aligned", 256, 256, 256, 4, "balanced"),
    ("unaligned_mkn", 300, 200, 160, 5, [100, 0, 50, 120, 10]),
    ("empty_first_last", 192, 128, 128, 8, [0, 40, 0, 0, 100, 0, 52, 0]),
    ("zipf_skew", 512, 128, 256, 16, "zipf"),
    ("one_hot", 200, 96, 128, 8, [0, 0, 0, 200, 0, 0, 0, 0]),
    ("tail_rows", 256, 128, 128, 4, [70, 30, 0, 70]),
    ("decode_tiny", 8, 256, 256, 8, "uniform"),
    ("m_smaller_than_tile", 5, 64, 48, 3, [2, 0, 3]),
    ("all_empty", 64, 64, 128, 4, [0, 0, 0, 0]),
]
# Larger problems, compiled GPU only.
GPU_CASES = [
    ("moe_uniform_e64", 2048, 2048, 1536, 64, "uniform"),
    ("zipf_e32", 4096, 1024, 1024, 32, "zipf"),
    ("unaligned_large", 3001, 1000, 1100, 7, "uniform"),
    ("sparse_e128", 1024, 512, 768, 128, "sparse"),
]


def _group_sizes(m, e, routing, seed=0):
  if isinstance(routing, list):
    return np.asarray(routing, np.int32)
  return common.make_group_sizes(m, e, routing, seed=seed)


def _inputs(m, k, n, e, routing, seed=0, transpose_rhs=False):
  rng = np.random.default_rng(seed)
  lhs = jnp.asarray(rng.standard_normal((m, k)), jnp.bfloat16)
  w = rng.standard_normal((e, k, n)) / np.sqrt(k)
  if transpose_rhs:
    w = np.swapaxes(w, 1, 2)
  rhs = jnp.asarray(w, jnp.bfloat16)
  bias = jnp.asarray(rng.standard_normal((e, n)) * 0.5, jnp.float32)
  gs = _group_sizes(m, e, routing, seed)
  return lhs, rhs, gs, bias


def _run(fn, backend, *args):
  if backend == "tpu_interpret":
    return run_tpu_interpret(fn, *args)
  if backend == "triton":
    return jax.jit(fn)(*args)
  # triton_interpret: run on the CPU device even if a GPU is present.
  cpu = jax.devices("cpu")[0]
  with jax.default_device(cpu):
    return jax.jit(fn)(*jax.device_put(args, cpu))


def _kernel_backend(backend):
  return {"triton": "triton", "triton_interpret": "triton_interpret",
          "tpu_interpret": "tpu_interpret", "tpu_export": "tpu"}[backend]


def _check_dense(out, ref, gs, *, rtol=2.0 ** -8, atol_frac=2.0 ** -12):
  out = np.asarray(jnp.asarray(out, jnp.float32), np.float64)
  assert out.shape == ref.shape
  assert np.isfinite(out).all(), "non-finite output"
  scale = np.abs(ref).max()
  err = np.abs(out - ref)
  bound = rtol * np.abs(ref) + atol_frac * max(scale, 1e-30)
  assert (err <= bound).all(), (
      f"max err {err.max():.3e} (bound at argmax {bound.flat[err.argmax()]:.3e})")
  routed = int(min(np.sum(gs), ref.shape[0]))
  assert np.all(out[routed:] == 0.0), "unrouted rows must be exactly zero"
  if scale > 0:
    cos = (out * ref).sum() / (np.linalg.norm(out) * np.linalg.norm(ref))
    assert cos >= 0.99999, f"cosine {cos}"
  return float(err.max())


@pytest.mark.backends(("triton", "triton_interpret", "tpu_interpret"))
@pytest.mark.parametrize("version", ["v1", "v2", "v3", "v4"])
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_gmm_matches_fp64_reference(backend, version, case):
  _, m, k, n, e, routing = case
  lhs, rhs, gs, _ = _inputs(m, k, n, e, routing)
  fn = functools.partial(VERSIONS[version], backend=_kernel_backend(backend))
  out = _run(fn, backend, lhs, rhs, jnp.asarray(gs))
  ref = common.reference_gmm(lhs, rhs, gs)["out"]
  _check_dense(out, ref, gs)


@pytest.mark.backends(("triton",))
@pytest.mark.parametrize("version", ["v1", "v2", "v3", "v4"])
@pytest.mark.parametrize("case", GPU_CASES, ids=[c[0] for c in GPU_CASES])
def test_gmm_large_gpu(backend, version, case):
  _, m, k, n, e, routing = case
  lhs, rhs, gs, _ = _inputs(m, k, n, e, routing, seed=1)
  fn = functools.partial(VERSIONS[version], backend="triton")
  out = _run(fn, backend, lhs, rhs, jnp.asarray(gs))
  ref = common.reference_gmm(lhs, rhs, gs)["out"]
  _check_dense(out, ref, gs)


@pytest.mark.backends(("triton", "triton_interpret", "tpu_interpret"))
@pytest.mark.parametrize("version", ["v2", "v3"])
def test_f32_output(backend, version):
  lhs, rhs, gs, _ = _inputs(300, 200, 160, 5, [100, 0, 50, 120, 10])
  fn = functools.partial(VERSIONS[version], backend=_kernel_backend(backend),
                         out_dtype=jnp.float32)
  out = _run(fn, backend, lhs, rhs, jnp.asarray(gs))
  ref = common.reference_gmm(lhs, rhs, gs)["out"]
  _check_dense(out, ref, gs, rtol=1e-5, atol_frac=1e-6)


EPILOGUES = [
    ("bias_silu", True, "silu"),
    ("bias_gelu", True, "gelu_tanh"),
    ("relu_nobias", False, "relu"),
]
EPI_CASES = [CASES[1], CASES[3], CASES[5]]


@pytest.mark.backends(("triton", "triton_interpret", "tpu_interpret"))
@pytest.mark.parametrize("epi", EPILOGUES, ids=[e[0] for e in EPILOGUES])
@pytest.mark.parametrize("case", EPI_CASES, ids=[c[0] for c in EPI_CASES])
def test_v4_fused_bias_activation(backend, epi, case):
  _, has_bias, act = epi
  _, m, k, n, e, routing = case
  lhs, rhs, gs, bias = _inputs(m, k, n, e, routing, seed=2)
  kb = _kernel_backend(backend)
  if has_bias:
    fn = lambda a, b, g, bb: gmm_v4(a, b, g, bias=bb, activation=act,
                                    backend=kb)
    out = _run(fn, backend, lhs, rhs, jnp.asarray(gs), bias)
  else:
    fn = lambda a, b, g: gmm_v4(a, b, g, activation=act, backend=kb)
    out = _run(fn, backend, lhs, rhs, jnp.asarray(gs))
  ref = common.reference_gmm(
      lhs, rhs, gs, bias=bias,
      epilogue=common.Epilogue(bias=has_bias, activation=act))["out"]
  _check_dense(out, ref, gs)


@pytest.mark.backends(("triton", "triton_interpret", "tpu_interpret"))
@pytest.mark.parametrize("case", EPI_CASES + [CASES[2]],
                         ids=[c[0] for c in EPI_CASES + [CASES[2]]])
def test_v4_fused_int8_quant(backend, case):
  _, m, k, n, e, routing = case
  lhs, rhs, gs, bias = _inputs(m, k, n, e, routing, seed=3)
  kb = _kernel_backend(backend)
  fn = lambda a, b, g, bb: gmm_v4(a, b, g, bias=bb, activation="silu",
                                  quant="int8_row128", backend=kb)
  q, s = _run(fn, backend, lhs, rhs, jnp.asarray(gs), bias)
  ref = common.reference_gmm(
      lhs, rhs, gs, bias=bias,
      epilogue=common.Epilogue(bias=True, activation="silu",
                               quant="int8_row128"))
  q = np.asarray(q, np.float64)
  s = np.asarray(s, np.float64)
  assert q.shape == ref["q"].shape and s.shape == ref["scale"].shape
  dq = np.abs(q - ref["q"])
  assert dq.max() <= 1, f"max |dq| = {dq.max()}"
  assert (dq > 0).mean() < 0.01, f"{(dq > 0).mean():.4f} of q off by one"
  ds = np.abs(s - ref["scale"])
  assert (ds <= 1e-6 * np.abs(ref["scale"]) + 1e-12).all(), ds.max()
  y = ref["y"]
  if np.abs(y).max() > 0:
    deq = common.dequantize(q, s, y.shape[1])
    cos = (deq * y).sum() / (np.linalg.norm(deq) * np.linalg.norm(y))
    assert cos >= 0.9999, cos
  routed = int(min(np.sum(gs), m))
  assert np.all(q[routed:] == 0) and np.all(s[routed:] == 0)


@pytest.mark.backends(("triton", "triton_interpret"))
@pytest.mark.parametrize("version", ["v2", "v3", "v4"])
@pytest.mark.parametrize("case", [CASES[1], CASES[3]],
                         ids=[CASES[1][0], CASES[3][0]])
def test_transpose_rhs(backend, version, case):
  """rhs stored as [E, N, K] (torch Linear layout) without an XLA transpose."""
  _, m, k, n, e, routing = case
  lhs, rhs_t, gs, _ = _inputs(m, k, n, e, routing, transpose_rhs=True)
  fn = functools.partial(VERSIONS[version], backend=_kernel_backend(backend),
                         transpose_rhs=True)
  out = _run(fn, backend, lhs, rhs_t, jnp.asarray(gs))
  ref = common.reference_gmm(lhs, rhs_t, gs, transpose_rhs=True)["out"]
  _check_dense(out, ref, gs)


@pytest.mark.backends(("tpu_export",))
@pytest.mark.parametrize("variant", ["v1", "v2", "v3", "v4_bias_gelu",
                                     "v4_int8", "v3_triple_buffer"])
def test_tpu_mosaic_lowering(backend, variant):
  """The TPU kernels lower to a Mosaic tpu_custom_call (no TPU needed).

  This checks Pallas-level legality (block shapes, scalar prefetch, DMA and
  semaphore ops); Mosaic's own compiler passes run in libtpu and are NOT
  exercised here.
  """
  lhs, rhs, gs, bias = _inputs(256, 256, 256, 4, "zipf")
  g = jnp.asarray(gs)
  if variant == "v4_bias_gelu":
    fn = lambda a, b, c, d: gmm_v4(a, b, c, bias=d, activation="gelu_tanh",
                                   backend="tpu")
    txt = export_for_tpu(fn, lhs, rhs, g, bias)
  elif variant == "v4_int8":
    fn = lambda a, b, c, d: gmm_v4(a, b, c, bias=d, activation="silu",
                                   quant="int8_row128", backend="tpu")
    txt = export_for_tpu(fn, lhs, rhs, g, bias)
  elif variant == "v3_triple_buffer":
    fn = functools.partial(VERSIONS["v3"], backend="tpu", buffers=3)
    txt = export_for_tpu(fn, lhs, rhs, g)
  else:
    fn = functools.partial(VERSIONS[variant], backend="tpu")
    txt = export_for_tpu(fn, lhs, rhs, g)
  assert "tpu_custom_call" in txt


@pytest.mark.backends(("tpu_interpret",))
def test_v3_triple_buffering_tpu_interpret(backend):
  lhs, rhs, gs, _ = _inputs(512, 512, 256, 16, "zipf")
  fn = functools.partial(VERSIONS["v3"], backend="tpu_interpret", buffers=3)
  out = _run(fn, backend, lhs, rhs, jnp.asarray(gs))
  _check_dense(out, common.reference_gmm(lhs, rhs, gs)["out"], gs)


# ---------------------------------------------------------------------------
# Backend independent checks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(6))
def test_schedule_matches_numpy(seed):
  rng = np.random.default_rng(seed)
  e = int(rng.integers(1, 40))
  m = int(rng.integers(1, 3000))
  tm = int(rng.choice([16, 32, 64, 128]))
  dist = ["uniform", "zipf", "one_hot", "sparse"][seed % 4]
  routed = int(rng.integers(0, m + 1))
  gs = common.make_group_sizes(routed, e, dist, seed=seed)
  offs, gid, mt, nv = (np.asarray(x) for x in
                       jax.jit(common.make_schedule, static_argnums=(1, 2))(
                           jnp.asarray(gs), m, tm))
  r_offs, r_gid, r_mt = common.schedule_numpy(gs, m, tm)
  assert nv[0] == len(r_gid) <= common.max_visits(m, tm, e)
  np.testing.assert_array_equal(offs, r_offs)
  np.testing.assert_array_equal(gid[: nv[0]], r_gid)
  np.testing.assert_array_equal(mt[: nv[0]], r_mt)
  assert np.all(gid[nv[0]:] == e + 1)
  # visits of one m-tile are consecutive (TPU output revisiting relies on it)
  assert np.all(np.diff(mt) >= 0)


def test_ragged_dot_has_the_same_contract():
  lhs, rhs, gs, _ = _inputs(300, 200, 160, 5, [100, 0, 50, 120, 10])
  out = jax.jit(lambda a, b, g: jax.lax.ragged_dot(
      a, b, g, preferred_element_type=jnp.float32))(lhs, rhs, jnp.asarray(gs))
  ref = common.reference_gmm(lhs, rhs, gs)["out"]
  _check_dense(out, ref, gs, rtol=1e-5, atol_frac=1e-6)
