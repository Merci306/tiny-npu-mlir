"""Every case and variant against the float64 oracle on the test backend."""

import jax
import numpy as np
import pytest

from sfusion import cases, metrics, mx

from .conftest import CC, ON_GPU

DOT_SHAPES = [cases.DotShape(16, 64, 128), cases.DotShape(3, 40, 96), cases.DotShape(1, 256, 512)]
ATTN_SHAPES = [cases.AttnShape(2, 1, 64, Hq=8, Hkv=2, D=64), cases.AttnShape(1, 33, 33, Hq=8, Hkv=2, D=64)]


# XLA's GPU DotStrengthReduction rewrites small vector x matrix dots
# ((M + N) * K < 1e7) into multiply + reduce and converts the operands to the
# dot's output type first (dot_strength_reduction.cc:649 at openxla/xla
# 88251cf), so a bf16-output GEMV multiplies in bf16. Before Hopper, bf16
# multiply is not "supported" (gpu_float_support.cc:196-204), FloatNormalization
# moves it to f32 and the products stay exact; from sm_90 on (incl. sm_120) the
# products are rounded to bf16. patches/0001-* fixes it; strict=True turns this
# into a failure once a fixed XLA is used.
GEMV_XFAIL = pytest.mark.xfail(
    ON_GPU and CC is not None and CC >= (9, 0), strict=True,
    reason="bf16 products in XLA GPU DotStrengthReduction on sm_90+ (see patches/0001)")


def _dot_params():
  for name in ["bf16_dot", "mxe4m3_dot", "mxe5m2_dot", "mxe2m1_dot"]:
    for variant in cases.CASES[name].variants:
      for shape in DOT_SHAPES:
        marks = [GEMV_XFAIL] if (name == "bf16_dot" and shape.M == 1) else []
        yield pytest.param(name, variant, shape, id=f"{name}-{variant}-{shape}", marks=marks)


@pytest.mark.parametrize("name,variant,shape", list(_dot_params()))
def test_dot_within_error_bound(name, variant, shape):
  case = cases.CASES[name]
  inputs = case.make_inputs(shape, seed=7)
  out = np.asarray(jax.jit(case.fn(variant))(*case.args(inputs)))
  if case.family == "mx_dot":
    a = mx.np_dequantize(inputs["xq"], inputs["xs"])
    b = mx.np_dequantize(inputs["wq"], inputs["ws"])
  else:
    a = np.asarray(inputs["x"], np.float64)
    b = np.asarray(inputs["w"], np.float64)
  res = metrics.compare(out, case.oracle(inputs), metrics.abs_dot_products(a, b), shape.K)
  assert res["finite"]
  assert res["bound_ratio"] <= 1.0, res


@pytest.mark.parametrize("shape", DOT_SHAPES, ids=str)
def test_rmsnorm_quant_dot(shape):
  case = cases.CASES["rmsnorm_mxe4m3_dot"]
  inputs = case.make_inputs(shape, seed=3)
  out = np.asarray(jax.jit(case.fn("scaled_dot"))(*case.args(inputs)))
  res = metrics.compare(out, case.oracle(inputs))
  assert res["cosine"] > 0.9999 and res["rel_max"] < 2e-2, res


@pytest.mark.parametrize("variant", ["einsum", "sdpa_xla", "sdpa_cudnn"])
@pytest.mark.parametrize("shape", ATTN_SHAPES, ids=str)
def test_gqa(variant, shape):
  if variant == "sdpa_cudnn" and not ON_GPU:
    pytest.skip("cuDNN attention needs a CUDA GPU")
  case = cases.CASES["gqa"]
  inputs = case.make_inputs(shape, seed=5)
  out = np.asarray(jax.jit(case.fn(variant))(*case.args(inputs)))
  res = metrics.compare(out, case.oracle(inputs))
  assert res["cosine"] > 0.9999 and res["rel_max"] < 2e-2, res


def test_scaled_dot_and_dequant_dot_agree_within_one_bf16_ulp():
  """Both paths see the same exactly-dequantized operands, so they may differ
  only by accumulation order, i.e. by at most about one bf16 ulp."""
  case = cases.CASES["mxe4m3_dot"]
  inputs = case.make_inputs(cases.DotShape(8, 16, 32), seed=11)
  a = np.asarray(jax.jit(case.fn("scaled_dot"))(*case.args(inputs)), np.float32)
  b = np.asarray(jax.jit(case.fn("dequant_dot"))(*case.args(inputs)), np.float32)
  ref = case.oracle(inputs).astype(np.float32)
  np.testing.assert_allclose(a, b, rtol=2 ** -7, atol=0)
  np.testing.assert_allclose(a, ref, rtol=2 ** -7, atol=0)
