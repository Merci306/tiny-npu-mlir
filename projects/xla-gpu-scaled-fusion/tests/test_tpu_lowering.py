"""Cross-platform lowering for TPU (no TPU needed).

jax.export lowers a function for a platform that is not present. This checks
that every case produces TPU StableHLO without error, and that the scaled dot
stays the `xla.scaled_dot` composite (which XLA:TPU may lower natively or
decompose). It says nothing about TPU numerics or performance: those are
not verified on hardware.
"""

import jax
import pytest
from jax import export

from sfusion import cases

PLAN = [
    ("bf16_dot", "dot", "16,64,128"),
    ("mxe4m3_dot", "scaled_dot", "16,64,128"),
    ("mxe2m1_dot", "scaled_dot", "16,64,128"),
    ("mxe4m3_dot", "dequant_dot", "16,64,128"),
    ("rmsnorm_mxe4m3_dot", "scaled_dot", "16,64,128"),
    ("gqa", "einsum", "2,1,64"),
    ("gqa", "sdpa_xla", "1,33,33"),
]


@pytest.mark.parametrize("case_name,variant,shape_text", PLAN)
def test_lowers_for_tpu(case_name, variant, shape_text):
  case = cases.CASES[case_name]
  shape = cases.parse_shape(case, shape_text)
  args = case.args(case.make_inputs(shape))
  exp = export.export(jax.jit(case.fn(variant)), platforms=("tpu",))(*args)
  text = exp.mlir_module()
  assert exp.platforms == ("tpu",)
  if variant == "scaled_dot":
    assert 'stablehlo.composite "xla.scaled_dot"' in text
