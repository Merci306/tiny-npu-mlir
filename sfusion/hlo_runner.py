"""Compile and run an HLO text module through jaxlib (no XLA source build).

HLO text -> HloModule (jaxlib's HLO parser) -> StableHLO bytecode
(hlo_to_stablehlo) -> PJRT compile on the default JAX device. This lets the
files in hlo_cases/ run on CPU and GPU with the pip-installed XLA; the bazel
built `run_hlo_module` does the same with an XLA built from source.
"""

from __future__ import annotations

import jax
import numpy as np


def parse(text: str):
  from jax._src.lib import xla_client as xc
  return xc.hlo.hlo_module_from_text(text)


def compile_hlo_text(text: str):
  from jax._src import compiler
  from jax._src.interpreters import mlir as jmlir
  from jax._src.lib import xla_client as xc

  module = parse(text)
  bytecode = xc._xla.mlir.hlo_to_stablehlo(module.as_serialized_hlo_module_proto())
  with jmlir.make_ir_context() as ctx:
    from jax._src.lib.mlir import ir
    ir_module = ir.Module.parse(bytecode)
    backend = jax.devices()[0].client
    devices = xc.DeviceList(tuple(jax.devices()[:1]))
    options = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    return compiler.backend_compile_and_load(backend, ir_module, devices, options, [])


def run_hlo_text(text: str, args):
  exe = compile_hlo_text(text)
  dev = jax.devices()[0]
  bufs = [jax.device_put(np.asarray(a), dev) for a in args]
  outs = exe.execute_sharded(bufs)
  return [np.asarray(o[0]) for o in outs.disassemble_into_single_device_arrays()]
