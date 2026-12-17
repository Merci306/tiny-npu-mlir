"""MoE grouped GEMM in Pallas: v1 (naive) -> v4 (fused epilogue).

``gmm(lhs, rhs, group_sizes, version=..., backend=...)`` dispatches to the
per-version implementations; see the module docstrings of ``v1_naive_gmm``,
``v2_vectorized_tile``, ``v3_pipelined_prefetch`` and ``v4_fused_epilogue``.
"""
from kernels.common import Epilogue, Schedule, Tiling, make_schedule
from kernels.runtime import export_for_tpu, run_tpu_interpret
from kernels.v1_naive_gmm import gmm_v1
from kernels.v2_vectorized_tile import gmm_v2
from kernels.v3_pipelined_prefetch import gmm_v3
from kernels.v4_fused_epilogue import gmm_v4, unfused_epilogue

VERSIONS = {"v1": gmm_v1, "v2": gmm_v2, "v3": gmm_v3, "v4": gmm_v4}


def gmm(lhs, rhs, group_sizes, *, version: str = "v3", **kwargs):
  return VERSIONS[version](lhs, rhs, group_sizes, **kwargs)


__all__ = [
    "Epilogue", "Schedule", "Tiling", "VERSIONS", "export_for_tpu", "gmm",
    "gmm_v1", "gmm_v2", "gmm_v3", "gmm_v4", "make_schedule",
    "run_tpu_interpret", "unfused_epilogue",
]
