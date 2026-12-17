"""Benchmark one (case, variant) over a list of shapes in this process.

XLA reads XLA_FLAGS once per process, so every compiler configuration ("mode")
runs in its own worker process; scripts/bench_shapes.py spawns the workers.

Writes one JSON object per shape to stdout, prefixed with 'RESULT '.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback


def main(argv=None):
  p = argparse.ArgumentParser()
  p.add_argument("--case", required=True)
  p.add_argument("--variant", required=True)
  p.add_argument("--shapes", required=True, help="';'-separated, e.g. '1,4096,4096;64,4096,4096'")
  p.add_argument("--iters", type=int, default=30)
  p.add_argument("--wall-iters", type=int, default=50)
  p.add_argument("--repeats", type=int, default=7)
  args = p.parse_args(argv)

  import jax
  from . import cases, device, hlo_tools, profiling

  print("DEVICE " + json.dumps(device.describe()), flush=True)
  case = cases.CASES[args.case]
  fn = jax.jit(case.fn(args.variant))
  for shape_text in args.shapes.split(";"):
    shape = cases.parse_shape(case, shape_text)
    rec = {"case": args.case, "variant": args.variant, "shape": str(shape),
           "shape_tuple": shape_text}
    try:
      inputs = case.make_inputs(shape)
      a = case.args(inputs)
      t0 = time.perf_counter()
      compiled = fn.lower(*a).compile()
      rec["compile_s"] = time.perf_counter() - t0
      rec["kernel_ops"] = hlo_tools.kernel_ops(compiled.as_text())
      sets = profiling.rotating_copies(a)  # defeat L2 residency across calls
      jax.block_until_ready(sets)
      rec["idle_wait"] = device.wait_for_idle()
      rec["contention_before"] = device.gpu_contention()
      kp = profiling.kernel_profile(compiled, sets, iters=args.iters)
      if kp is not None:
        rec.update(kp)
      rec.update(profiling.wall_profile(compiled, sets, iters=args.wall_iters,
                                        repeats=args.repeats))
      del sets
      rec["contention_after"] = device.gpu_contention()
      flops, nbytes = cases.cost(case, shape)
      rec["flops"], rec["min_bytes"] = flops, nbytes
    except Exception as e:  # recorded, not fatal: some modes are unsupported
      rec["error"] = f"{type(e).__name__}: {e}"[:2000]
      rec["traceback"] = traceback.format_exc()[-4000:]
    print("RESULT " + json.dumps(rec), flush=True)


if __name__ == "__main__":
  sys.exit(main())
