"""Compile and run one case once (used by scripts/dump_pipeline.sh).

  python -m sfusion.run_case mxe4m3_dot scaled_dot 64,4096,4096
"""

from __future__ import annotations

import json
import sys


def main(argv=None):
  argv = sys.argv[1:] if argv is None else argv
  case_name, variant, shape_text = argv[:3]
  import jax
  import numpy as np
  from . import cases, device, hlo_tools, metrics

  case = cases.CASES[case_name]
  shape = cases.parse_shape(case, shape_text)
  inputs = case.make_inputs(shape)
  a = case.args(inputs)
  compiled = jax.jit(case.fn(variant)).lower(*a).compile()
  out = np.asarray(jax.device_get(compiled(*a)))
  res = metrics.compare(out, case.oracle(inputs))
  print(json.dumps({"device": device.describe(), "case": case_name, "variant": variant,
                    "shape": str(shape), "oracle": res}, indent=1))
  for op in hlo_tools.kernel_ops(compiled.as_text()):
    print(json.dumps(op))


if __name__ == "__main__":
  main()
