"""hlo_cases/*.hlo parse, match what JAX lowers today, and run on the backend."""

import glob
import os
import re

import jax
import numpy as np
import pytest

from sfusion import cases, hlo_runner, metrics

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob(os.path.join(HERE, "hlo_cases", "*.hlo")))


def _header_fields(text):
  m = re.search(r"case=(\S+) variant=(\S+) shape=(\S+) jax=(\S+)", text)
  return m.groups() if m else None


def test_there_are_cases():
  assert len(FILES) >= 7


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_parses(path):
  text = open(path).read()
  assert "source_file" not in text
  hlo_runner.parse(text)


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_matches_current_lowering(path):
  import importlib.util
  text = open(path).read()
  fields = _header_fields(text)
  if fields is None:
    pytest.skip("hand-written case")
  case_name, variant, shape_text, jax_version = fields
  if jax_version != jax.__version__:
    pytest.skip(f"exported with jax {jax_version}")
  spec = importlib.util.spec_from_file_location(
      "export_hlo_cases", os.path.join(HERE, "scripts", "export_hlo_cases.py"))
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  body = text.split("\n\n", 1)[1]
  assert body == mod.lowered_hlo(case_name, variant, shape_text)


def _mx_args(inputs):
  return [inputs["xq"], inputs["xs"], inputs["wq"], inputs["ws"]]


def test_composite_case_runs_and_matches_oracle():
  """02_*: the `xla.scaled_dot` composite, compiled from HLO text by jaxlib."""
  path = os.path.join(HERE, "hlo_cases", "02_scaled_dot_mxfp8.hlo")
  inputs = cases.mx_dot_inputs(cases.DotShape(64, 4096, 4096), "e4m3", seed=0)
  (out,) = hlo_runner.run_hlo_text(open(path).read(), _mx_args(inputs))
  res = metrics.compare(out, cases.mx_dot_oracle(inputs))
  assert res["cosine"] > 0.99999 and res["rel_max"] < 1e-2, res


@pytest.mark.xfail(strict=True, reason="hlo_to_stablehlo has no kScaledDot mapping (mhlo.unknown)")
def test_kscaleddot_case_runs_through_jaxlib():
  """02c: kScaledDot written directly. Only run_hlo_module can run it; the
  HLO -> StableHLO translation that jaxlib exposes turns it into mhlo.unknown,
  so JAX can only reach kScaledDot through the composite."""
  path = os.path.join(HERE, "hlo_cases", "02c_scaled_dot_mxfp8_kscaleddot.hlo")
  inputs = cases.mx_dot_inputs(cases.DotShape(64, 4096, 4096), "e4m3", seed=0)
  hlo_runner.run_hlo_text(open(path).read(), _mx_args(inputs))
