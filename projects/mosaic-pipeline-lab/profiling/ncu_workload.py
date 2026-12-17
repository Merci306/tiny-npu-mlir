"""Single-kernel workload for Nsight Compute (see ncu_pipeline_evidence.sh).

    python profiling/ncu_workload.py <tokens> <num_stages> [tm tn tk warps]

Runs the scheduled Triton kernel (v2 == num_stages 1, v3 == num_stages > 1)
twice on E=64, K=N=2048, uniform routing; profile the second launch.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import functools  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from kernels import common  # noqa: E402
from kernels import tiling as tiling_lib  # noqa: E402
from kernels.v2_vectorized_tile import triton_scheduled_gmm  # noqa: E402

tokens, stages = int(sys.argv[1]), int(sys.argv[2])
m, k, n, e = 8 * tokens, 2048, 2048, 64
t = tiling_lib.gpu_tiling(m, k, n, e)
if len(sys.argv) > 3:
  tm, tn, tk, w = map(int, sys.argv[3:7])
  t = common.Tiling(tm=tm, tn=tn, tk=tk, num_warps=w)
t = t.replace(num_stages=stages)
lhs = jax.random.normal(jax.random.PRNGKey(0), (m, k), jnp.bfloat16)
rhs = jax.random.normal(jax.random.PRNGKey(1), (e, k, n), jnp.bfloat16)
gs = jnp.asarray(common.make_group_sizes(m, e, "uniform"))
f = jax.jit(functools.partial(triton_scheduled_gmm, tiling=t,
                              out_dtype=jnp.bfloat16, interpret=False))
for _ in range(2):
  jax.block_until_ready(f(lhs, rhs, gs))
print("tiling", t)
