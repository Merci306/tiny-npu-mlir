"""Backend plumbing shared by all kernel versions.

Backends (the ``backend=`` argument of every ``gmm_v*`` function):

* ``"triton"``            Pallas -> Triton on an NVIDIA GPU (compiled).
* ``"triton_interpret"``  the same kernel in generic Pallas interpret mode
                          (runs anywhere, used as the CPU path).
* ``"tpu"``               Pallas -> Mosaic TPU (needs a real TPU; NOT verified
                          in this repo, see README support matrix).
* ``"tpu_interpret"``     the Mosaic TPU kernel in TPU interpret mode on CPU
                          (simulates HBM/VMEM/SMEM, DMAs and semaphores).

TPU interpret mode needs to know which TPU it simulates (tiling rules are
generation dependent), so :func:`run_tpu_interpret` traces the function under
an abstract TPU mesh and then lowers/compiles it for the CPU.
"""
from __future__ import annotations

import jax
from jax.sharding import AbstractDevice, AbstractMesh, AxisType

TRITON_BACKENDS = ("triton", "triton_interpret")
TPU_BACKENDS = ("tpu", "tpu_interpret")
ALL_BACKENDS = TRITON_BACKENDS + TPU_BACKENDS

DEFAULT_TPU_KIND = "TPU v5 lite"   # v5e


def check_backend(backend: str) -> None:
  if backend not in ALL_BACKENDS:
    raise ValueError(f"backend must be one of {ALL_BACKENDS}, got {backend!r}")


def tpu_interpret_params(detect_races: bool = True):
  from jax.pallas import tpu as pltpu
  # on_wait: a DMA only lands when its semaphore is waited on, so a missing or
  # misplaced wait shows up as stale data / NaN instead of passing by luck.
  return pltpu.InterpretParams(
      detect_races=detect_races,
      dma_execution_mode="on_wait",
      uninitialized_memory="nan",
      out_of_bounds_reads="raise",
  )


def abstract_tpu_mesh(device_kind: str = DEFAULT_TPU_KIND) -> AbstractMesh:
  dev = AbstractDevice(device_kind=device_kind, num_cores=1, platform="tpu")
  return AbstractMesh((1,), ("x",), (AxisType.Explicit,), abstract_device=dev)


def run_tpu_interpret(fn, *args, device_kind: str = DEFAULT_TPU_KIND):
  """Runs ``fn(*args)`` (which calls kernels with backend="tpu_interpret")."""
  cpu = jax.devices("cpu")[0]
  args = jax.device_put(args, cpu)
  with jax.sharding.use_abstract_mesh(abstract_tpu_mesh(device_kind)):
    traced = jax.jit(fn).trace(*args)
  compiled = traced.lower(lowering_platforms=("cpu",)).compile(
      device_assignment=(cpu,))
  return compiled(*args)


def export_for_tpu(fn, *args, device_kind: str = DEFAULT_TPU_KIND) -> str:
  """Lowers ``fn`` (calling kernels with backend="tpu") for the TPU platform.

  This runs the whole Pallas -> Mosaic lowering in Python (block-shape
  legality, supported primitives, scalar prefetch, DMA/semaphore ops) without a
  TPU.  It does NOT run the Mosaic compiler passes that live in libtpu, so a
  successful export is necessary but not sufficient for a real TPU compile.
  Returns the StableHLO text containing the ``tpu_custom_call``.
  """
  with jax.sharding.use_abstract_mesh(abstract_tpu_mesh(device_kind)):
    exp = jax.export.export(jax.jit(fn), platforms=["tpu"])(*args)
  return exp.mlir_module()
