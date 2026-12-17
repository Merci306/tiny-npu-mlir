"""MX quantizer: JAX (on the test backend) must match the NumPy reference bit for bit."""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from sfusion import mx


def _bits(a):
  return np.asarray(a).view(np.uint8)


@pytest.mark.parametrize("fmt", ["e4m3", "e5m2", "e2m1"])
def test_jax_matches_numpy_bitwise(fmt):
  rng = np.random.default_rng(1)
  x = rng.standard_normal((48, 256), dtype=np.float32)
  x *= np.exp(rng.normal(0, 3, size=(48, 8, 1))).repeat(32, axis=2).reshape(48, 256)
  x[0, :32] = 0.0                      # all-zero block
  x[1, :32] = 1e-30                    # tiny block
  x[2, :32] = 3e30                     # huge block
  x[3, :32] = -x[3, :32]               # sign handling
  jq, js = jax.jit(lambda t: mx.quantize(t, fmt))(x)
  nq, ns = mx.np_quantize(x, fmt)
  np.testing.assert_array_equal(_bits(js), _bits(ns))
  np.testing.assert_array_equal(_bits(jq), _bits(nq))


@pytest.mark.parametrize("fmt", ["e4m3", "e5m2", "e2m1"])
def test_scale_is_floor_log2_amax_minus_emax(fmt):
  rng = np.random.default_rng(2)
  x = rng.standard_normal((4, 128)).astype(np.float32) * 37.0
  _, s = mx.np_quantize(x, fmt)
  amax = np.abs(x.reshape(4, 4, 32)).max(-1)
  expected = np.floor(np.log2(amax)).astype(int) - mx.FORMATS[fmt].emax
  np.testing.assert_array_equal(mx.scale_exponents(s).astype(int) - 127, expected)


def test_zero_block_gets_smallest_scale():
  q, s = mx.np_quantize(np.zeros((1, 32), np.float32), "e4m3")
  assert mx.scale_exponents(s)[0, 0] == 0  # 2**-127
  assert np.all(np.asarray(q, np.float32) == 0)


def test_e2m1_rounds_ties_to_even():
  # amax = 4 -> shared exponent 2 - 2 = 0 -> scale 1, so values map directly
  # onto the E2M1 grid {0, .5, 1, 1.5, 2, 3, 4, 6}.
  x = np.zeros((1, 32), np.float32)
  x[0, :6] = [4.0, 2.5, 5.0, 0.25, 0.75, 1.25]
  for q, s in (mx.np_quantize(x, "e2m1"), jax.jit(lambda t: mx.quantize(t, "e2m1"))(x)):
    assert mx.scale_exponents(s)[0, 0] == 127
    got = np.asarray(q).astype(np.float32)[0, :6]
    np.testing.assert_array_equal(got, [4.0, 2.0, 4.0, 0.0, 1.0, 1.0])


def test_e4m3_saturates_instead_of_overflowing():
  # amax = 511 -> scale 2**0, 511 > 448 must clamp to the max normal, not NaN.
  x = np.zeros((1, 32), np.float32)
  x[0, 0] = 511.0
  q, s = mx.np_quantize(x, "e4m3")
  assert float(np.asarray(q, np.float32)[0, 0]) == 448.0
  jq, _ = jax.jit(lambda t: mx.quantize(t, "e4m3"))(x)
  assert float(np.asarray(jq, np.float32)[0, 0]) == 448.0


@pytest.mark.parametrize("fmt", ["e4m3", "e5m2", "e2m1"])
def test_dequantize_matches_numpy(fmt):
  rng = np.random.default_rng(3)
  x = rng.standard_normal((8, 64)).astype(np.float32)
  q, s = mx.np_quantize(x, fmt)
  jd = jax.jit(lambda a, b: mx.dequantize(a, b))(jnp.asarray(q), jnp.asarray(s))
  np.testing.assert_array_equal(np.asarray(jd, np.float64), mx.np_dequantize(q, s))


def test_axis_argument():
  rng = np.random.default_rng(4)
  x = rng.standard_normal((64, 6)).astype(np.float32)
  q0, s0 = mx.np_quantize(x, "e4m3", axis=0)
  q1, s1 = mx.np_quantize(x.T, "e4m3", axis=1)
  np.testing.assert_array_equal(_bits(q0), _bits(q1).T)
  np.testing.assert_array_equal(_bits(s0), _bits(s1).T)
  assert s0.dtype == ml_dtypes.float8_e8m0fnu
