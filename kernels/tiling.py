"""Static tile selection for the scheduled kernels (v2/v3/v4).

Group sizes are only known at run time, so the tile choice can only use the
static shape: the expected rows per expert under uniform routing (M / E)
selects a bucket.  The table comes from ``--suite autotune`` in
``profiling/sweep_roofline.py`` (E=64, K=N=2048, uniform routing) and was
frozen before the sweeps in ``results/`` were measured.  How it compares with
the recorded autotune runs (``results/autotune_sm86.json``,
``results/autotune_sm120.json``):

* decode (<= 8 rows/expert): weight streaming with 1-8 rows per expert, so
  tm = 16 (the smallest tt.dot tile) and a narrow tn = 64 for more CTAs.
  sm_86: within 4-5 % of the best candidate at M = 8, 64 and 512.  sm_120:
  within noise at M = 8 (spreads up to 0.4), 10 % behind the best candidate
  at M = 64 and 3 % at M = 512.
* mid (<= 64 rows/expert): the best candidate on both GPUs.
* prefill (> 64 rows/expert): the best candidate on sm_86.  On sm_120 the
  entry came from an earlier autotune that overlapped another GPU process;
  the final, monitored autotune ranks it 8 % behind 64x128x64 / 4 warps /
  1 stage at M = 32768, so the sm_120 prefill numbers of v2-v4 in results/
  are about that much below what a re-tuned table would give.
* The 8-warp 128x128x32 tile without pipelining was 1.23-1.48x slower than
  itself with 3-4 stages on sm_86 (results/sweep_stages_sm86.json) and still
  slower than the 4-warp tiles, which is why the table uses 4 warps.

v2 uses the same tiles as v3 with ``num_stages=1`` so that v2 -> v3 isolates
software pipelining.
"""
from __future__ import annotations

from kernels.common import Tiling

# (tm, tn, tk, num_warps, num_stages) per bucket.
_GPU_TABLE = {
    "sm_120": {"decode": (16, 64, 128, 4, 3), "mid": (32, 128, 64, 4, 3),
               "prefill": (32, 128, 64, 4, 3)},
    "sm_86": {"decode": (16, 64, 128, 4, 3), "mid": (32, 128, 64, 4, 3),
              "prefill": (64, 128, 32, 4, 4)},
}
_DEFAULT_ARCH = "sm_86"


def _gpu_arch() -> str:
  try:
    import jax
    cc = getattr(jax.devices()[0], "compute_capability", None)
    if cc:
      return "sm_" + str(cc).replace(".", "")
  except Exception:  # noqa: BLE001
    pass
  return _DEFAULT_ARCH


def bucket(m: int, num_groups: int) -> str:
  rows = m / max(num_groups, 1)
  if rows <= 8:
    return "decode"
  if rows <= 64:
    return "mid"
  return "prefill"


def gpu_tiling(m: int, k: int, n: int, num_groups: int, *,
               arch: str | None = None) -> Tiling:
  table = _GPU_TABLE.get(arch or _gpu_arch(), _GPU_TABLE[_DEFAULT_ARCH])
  tm, tn, tk, warps, stages = table[bucket(m, num_groups)]
  if n < tn:   # tiny N: shrink to the next power of two (>= 16 for tt.dot)
    tn = max(16, 1 << (max(n, 1) - 1).bit_length())
  return Tiling(tm=tm, tn=tn, tk=tk, num_warps=warps, num_stages=stages)


def tpu_tiling(m: int, k: int, n: int, num_groups: int) -> Tiling:
  """MXU-aligned default (128x128 MXU on v5e; v6e would prefer 256).

  Not tuned: there is no TPU in this project (interpret mode only).
  """
  rows = m / max(num_groups, 1)
  tm = 128 if rows > 64 else 64 if rows > 32 else 32
  return Tiling(tm=tm, tn=128, tk=128)
