"""Device identification and a GPU contention probe."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time

import jax


def describe() -> dict:
  d = jax.devices()[0]
  info = {
      "platform": d.platform,
      "device_kind": d.device_kind,
      "jax": jax.__version__,
      "python": platform.python_version(),
  }
  cc = getattr(d, "compute_capability", None)
  if cc:
    info["compute_capability"] = str(cc)
  try:
    from jax._src.lib import version_str as jaxlib_version
    info["jaxlib"] = jaxlib_version
  except ImportError:
    pass
  return info


def tag() -> str:
  """Short label used for result directories, e.g. 'cuda_sm120' or 'cpu'."""
  info = describe()
  if info["platform"] == "gpu" and "compute_capability" in info:
    return "cuda_sm" + info["compute_capability"].replace(".", "")
  return info["platform"]


def cuda_cc() -> tuple[int, int] | None:
  cc = getattr(jax.devices()[0], "compute_capability", None)
  if not cc:
    return None
  major, minor = str(cc).split(".")
  return int(major), int(minor)


def _nvsmi_index() -> str:
  if "SFUSION_NVSMI_INDEX" in os.environ:
    return os.environ["SFUSION_NVSMI_INDEX"]
  visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  return visible.split(",")[0] if visible else "0"


def wait_for_idle(threshold_pct: int = 10, samples: int = 6, interval_s: float = 0.5,
                  max_wait_s: float | None = None) -> dict | None:
  """Blocks until GPU utilization stays below threshold for `samples` reads.

  The GPU may be shared with other users; measuring while someone else's
  kernels run inflates every number. Call this while the current process is
  idle, right before a measurement. Returns what was observed (None when
  nvidia-smi is unavailable); `idle` is False if max_wait_s ran out.
  """
  smi = shutil.which("nvidia-smi")
  if smi is None:
    return None
  if max_wait_s is None:
    max_wait_s = float(os.environ.get("SFUSION_IDLE_MAX_WAIT_S", "1800"))
  idx = _nvsmi_index()
  t0 = time.time()
  streak, last = 0, None
  while True:
    out = subprocess.run([smi, "-i", idx, "--query-gpu=utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    try:
      last = int(out.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
      return {"idle": None, "waited_s": time.time() - t0}
    streak = streak + 1 if last < threshold_pct else 0
    if streak >= samples:
      return {"idle": True, "waited_s": round(time.time() - t0, 1), "last_util_pct": last}
    if time.time() - t0 > max_wait_s:
      return {"idle": False, "waited_s": round(time.time() - t0, 1), "last_util_pct": last}
    time.sleep(interval_s if streak else 5.0)


def gpu_contention() -> dict | None:
  """Utilization and the other compute processes on the GPU we run on.

  nvidia-smi ignores CUDA_VISIBLE_DEVICES, so the index is taken from it (or
  from SFUSION_NVSMI_INDEX). Returns None when nvidia-smi is unavailable.
  """
  smi = shutil.which("nvidia-smi")
  if smi is None:
    return None
  idx = _nvsmi_index()

  def q(args):
    out = subprocess.run([smi, "-i", idx] + args, capture_output=True, text=True, timeout=30)
    return out.stdout.strip()

  util = q(["--query-gpu=utilization.gpu,memory.used,memory.total,clocks.sm,clocks.max.sm",
            "--format=csv,noheader,nounits"])
  apps = q(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
  own = str(os.getpid())
  others = [a for a in apps.splitlines() if a and a.split(",")[0].strip() != own]
  fields = [f.strip() for f in util.split(",")]
  return {
      "nvidia_smi_index": idx,
      "utilization_gpu_pct": fields[0] if fields else None,
      "memory_used_mib": fields[1] if len(fields) > 1 else None,
      "sm_clock_mhz": fields[3] if len(fields) > 3 else None,
      "other_compute_processes": others,
  }
