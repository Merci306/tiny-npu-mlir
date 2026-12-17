"""How does XLA:GPU lower jax.lax.ragged_dot on this GPU?

Compiles ragged_dot for the sweep problem (E=64, K=N=2048) at a decode and a
prefill M and summarizes the optimized HLO: GEMM ops with their shapes, and
loops/conditionals.

    python tools/ragged_dot_hlo.py > results/ragged_dot_hlo_<tag>.txt
"""
import os
import re
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

E, K, N = 64, 2048, 2048
print("device:", jax.devices()[0].device_kind)
for m in (8, 4096):
  lhs = jax.ShapeDtypeStruct((m, K), jnp.bfloat16)
  rhs = jax.ShapeDtypeStruct((E, K, N), jnp.bfloat16)
  gs = jax.ShapeDtypeStruct((E,), jnp.int32)
  txt = jax.jit(jax.lax.ragged_dot).lower(lhs, rhs, gs).compile().as_text()
  print(f"\n== M={m}: optimized HLO summary ==")
  ops = {}
  for line in txt.splitlines():
    mm = re.search(r"= (\S+) ([a-z][a-z0-9\-]*)\(", line)
    if mm:
      ops[mm.group(2)] = ops.get(mm.group(2), 0) + 1
  print("opcode counts:", dict(sorted(ops.items())))
  for line in txt.splitlines():
    s = line.strip()
    if re.search(r" (dot|ragged-dot|while|conditional)\(", s) or "__cublas" in s:
      s = re.sub(r", metadata=\{.*", "", s)
      s = re.sub(r"backend_config=.*", "", s)
      print("  ", s[:220])
