"""Shows the timing-harness artifact that ``--xla_disable_hlo_passes=dot-merger``
removes.

The sweeps run P independent calls inside one jitted step.  For the
per-expert baseline every call does ``jnp.dot(rows_of_expert_e, W[e])`` for
each expert, so the P calls share the same 64 weight matrices and XLA's
dot-merger pass merges the dots *across calls* (each weight is then read once
per P calls -- a single real call never gets that).  This script compiles the
pooled step and counts the dot ops; run it with and without the flag:

    python tools/check_dot_merger.py
    XLA_FLAGS=--xla_disable_hlo_passes=dot-merger python tools/check_dot_merger.py
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from profiling import sweep_roofline as sr  # noqa: E402

M, K, N, E = 256, 2048, 2048, 64
pool = sr.make_pool(M, K, E, "uniform", 8, seed=32)
rhs = jnp.zeros((E, K, N), jnp.bfloat16)
bias = jnp.zeros((E, N), jnp.float32)
print("XLA_FLAGS =", os.environ.get("XLA_FLAGS", "") or "(none)")
for name in ["per_expert_dot", "ragged_dot", "dense_dot", "v3"]:
  step, vpool, vargs, _ = sr.variant(name, m=M, k=K, n=N, e=E, pool=pool,
                                     rhs=rhs, bias=bias,
                                     ragged_budget=8 * 2**30)
  txt = step.lower(vpool, *vargs).compile().as_text()
  # GEMMs appear either as dot ops inside Triton gemm fusions or as cuBLAS
  # custom calls after XLA's gemm rewriting; count both.
  dots = (len(re.findall(r" dot\(", txt))
          + len(re.findall(r'custom_call_target="__cublas\$', txt)))
  kernels = len(re.findall(r'custom_call_target="__gpu\$xla\.gpu\.triton"', txt))
  if name == "per_expert_dot":
    active = sum(int((np.asarray(g) > 0).sum()) for _, g in vpool)
    print(f"{name:15s} calls={len(vpool)} non-empty (call, expert) pairs="
          f"{active} -> GEMMs in optimized HLO = {dots}")
  else:
    print(f"{name:15s} calls={len(vpool)} GEMMs={dots} pallas kernels={kernels}")
