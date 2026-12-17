"""Timing, environment capture and GPU-contention checks for the benchmarks.

Timing model
------------
One jitted "step" runs the operator on a *pool* of P distinct inputs (P kernel
launches in one XLA executable), so the host dispatch cost is paid once per P
calls and consecutive calls do not hit the same activations in L2.  The
reported time per call is ``step_time / P``.  Each configuration is compiled,
warmed up for >= 0.3 s and then timed for >= 20 repetitions and >= 1 s.  We
report the median and the p10/p90 spread; ``spread = (p90 - p10) / median``.
When two medians differ by less than the larger spread we call the difference
not significant.  Every timed measurement also waits for, and is checked
against, foreign compute processes on the GPU (``measure_quiet``).
"""
from __future__ import annotations

import datetime
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np


def _smi(args):
  try:
    out = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True,
                         timeout=30)
    return out.stdout.strip()
  except Exception:  # noqa: BLE001
    return ""


def visible_gpu_index() -> int:
  cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  try:
    return int(cvd.split(",")[0]) if cvd else 0
  except ValueError:
    return 0


def gpu_snapshot() -> dict:
  """Load on *our* GPU from other processes (counts only; no names/PIDs)."""
  idx = visible_gpu_index()
  rows = [r.split(", ") for r in _smi(
      ["--query-gpu=index,uuid,name,utilization.gpu,memory.used,clocks.sm,"
       "temperature.gpu,power.draw", "--format=csv,noheader,nounits"]).splitlines()]
  info = next((r for r in rows if r and r[0] == str(idx)), None)
  snap = {"time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
  if info is None:
    return snap
  uuid = info[1]
  apps = [r.split(", ") for r in _smi(
      ["--query-compute-apps=gpu_uuid,pid,used_memory",
       "--format=csv,noheader,nounits"]).splitlines() if r.strip()]
  me = os.getpid()
  others = [a for a in apps if a[0] == uuid and a[1] != str(me)]
  snap.update({
      "gpu_util_pct": float(info[3]),
      "mem_used_mib": float(info[4]),
      "sm_clock_mhz": float(info[5]),
      "temp_c": float(info[6]),
      "power_w": float(info[7]) if info[7] not in ("[N/A]", "N/A") else None,
      "other_compute_procs": len(others),
      "other_compute_mem_mib": sum(float(a[2]) for a in others),
  })
  return snap


def _other_procs_on_our_gpu() -> int:
  idx = str(visible_gpu_index())
  uuid = None
  for line in _smi(["--query-gpu=index,uuid",
                    "--format=csv,noheader"]).splitlines():
    parts = line.split(", ")
    if parts and parts[0] == idx:
      uuid = parts[1]
  me = str(os.getpid())
  n = 0
  for line in _smi(["--query-compute-apps=gpu_uuid,pid",
                    "--format=csv,noheader"]).splitlines():
    parts = line.split(", ")
    if len(parts) == 2 and parts[0] == uuid and parts[1] != me:
      n += 1
  return n


class ContentionMonitor:
  """Samples the number of foreign compute processes on our GPU (1 Hz)."""

  def __init__(self, period_s: float = 1.0):
    import threading
    self.period_s = period_s
    self.max_other = 0
    self.samples = 0
    self._stop = threading.Event()
    self._thread = threading.Thread(target=self._run, daemon=True)

  def _run(self):
    while not self._stop.is_set():
      self.max_other = max(self.max_other, _other_procs_on_our_gpu())
      self.samples += 1
      self._stop.wait(self.period_s)

  def __enter__(self):
    self._thread.start()
    return self

  def __exit__(self, *exc):
    self._stop.set()
    self._thread.join()
    self.max_other = max(self.max_other, _other_procs_on_our_gpu())


def wait_for_quiet(baseline: int, max_wait_s: float = 1200.0,
                   poll_s: float = 5.0) -> float:
  """Blocks until at most ``baseline`` foreign processes use our GPU."""
  t0 = time.time()
  while _other_procs_on_our_gpu() > baseline:
    if time.time() - t0 > max_wait_s:
      break
    time.sleep(poll_s)
  return time.time() - t0


def measure_quiet(step, pool, *, baseline: int | None = None, attempts: int = 3,
                  **kw):
  """time_step() that waits for a quiet GPU and retries on contention.

  Returns the stats plus ``contention_max_other_procs`` (foreign compute
  processes seen at any 1 Hz sample during the accepted attempt),
  ``attempts`` and ``waited_s``.
  """
  if baseline is None:   # idle neighbours that always hold the GPU
    baseline = int(os.environ.get("MPL_BASELINE_PROCS", "0"))
  waited = 0.0
  for attempt in range(1, attempts + 1):
    waited += wait_for_quiet(baseline)
    with ContentionMonitor() as mon:
      st = time_step(step, pool, **kw)
    st.update(contention_max_other_procs=mon.max_other, attempts=attempt,
              waited_s=waited, contention_baseline=baseline,
              contended=mon.max_other > baseline)
    if mon.max_other <= baseline:
      break
  return st


def environment() -> dict:
  import jax
  import jaxlib
  env = {
      "jax": jax.__version__,
      "jaxlib": jaxlib.__version__,
      "python": platform.python_version(),
      "devices": [str(d.device_kind) for d in jax.devices()],
      "backend": jax.default_backend(),
  }
  try:
    d = jax.devices()[0]
    env["compute_capability"] = getattr(d, "compute_capability", None)
    env["core_count"] = getattr(d, "core_count", None)
  except Exception:  # noqa: BLE001
    pass
  drv = _smi(["--query-gpu=index,driver_version", "--format=csv,noheader"])
  idx = str(visible_gpu_index())
  for line in drv.splitlines():
    parts = line.split(", ")
    if parts and parts[0] == idx:
      env["driver"] = parts[1]
  env["xla_flags"] = os.environ.get("XLA_FLAGS", "")
  return env


def time_step(step, pool, *, reps: int = 20, warmup: int = 3,
              max_seconds: float = 20.0, extra_args: tuple = (),
              warmup_seconds: float = 0.3, min_timed_seconds: float = 1.0,
              max_reps: int = 400) -> dict:
  """Times ``step(pool, *extra_args)``; returns per-call stats.

  ``pool`` is a list with one input tuple per call (P entries); large shared
  operands (weights) go in ``extra_args`` so they are jit arguments rather
  than closed-over constants.

  Warm-up and timing are duration based: after compilation the step runs for
  at least ``warmup_seconds`` (so the GPU is back at its boost clock after the
  compile pause), then at least ``reps`` and at least ``min_timed_seconds``
  worth of timed steps are collected (bounded by ``max_seconds``/``max_reps``).
  Decode-size steps last well under a millisecond, so a fixed small number of
  repetitions would otherwise be timed while the clocks are still ramping.
  """
  import jax
  p = len(pool)
  t0 = time.perf_counter()
  jax.block_until_ready(step(pool, *extra_args))   # compile + first run
  compile_s = time.perf_counter() - t0
  t1 = time.perf_counter()
  jax.block_until_ready(step(pool, *extra_args))
  one = max(time.perf_counter() - t1, 1e-9)
  # Keep very slow configurations (e.g. v1 at prefill sizes) bounded.
  target = max(reps, min_timed_seconds / one)
  reps = int(max(5, min(target, max_seconds / one, max_reps)))
  n_warm = 0
  tw = time.perf_counter()
  while n_warm < warmup or time.perf_counter() - tw < warmup_seconds:
    jax.block_until_ready(step(pool, *extra_args))
    n_warm += 1
  ts = []
  for _ in range(reps):
    t = time.perf_counter()
    jax.block_until_ready(step(pool, *extra_args))
    ts.append((time.perf_counter() - t) / p)
  ts = np.asarray(ts)
  med = float(np.median(ts))
  p10, p90 = (float(x) for x in np.percentile(ts, [10, 90]))
  return {"median_s": med, "p10_s": p10, "p90_s": p90,
          "min_s": float(ts.min()), "spread": (p90 - p10) / med if med else 0.0,
          "reps": reps, "pool": p, "compile_s": compile_s}


def gpu_warmup(seconds: float = 5.0) -> dict:
  """Runs dense GEMMs for a few seconds so the first measured row does not
  pay for the GPU ramping up from an idle clock state."""
  import jax
  import jax.numpy as jnp
  a = jnp.ones((4096, 4096), jnp.bfloat16)
  f = jax.jit(lambda x: x @ x)
  jax.block_until_ready(f(a))
  t0 = time.perf_counter()
  n = 0
  while time.perf_counter() - t0 < seconds:
    jax.block_until_ready(f(a))
    n += 1
  return {"warmup_s": seconds, "warmup_gemms": n,
          "after": gpu_snapshot()}


def write_json(path: str, payload: dict) -> None:
  payload = dict(payload)
  payload.setdefault("command", "python " + " ".join(
      [os.path.relpath(sys.argv[0])] + sys.argv[1:]))
  os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
  with open(path, "w") as f:
    json.dump(payload, f, indent=1, default=_json_default)
  print(f"wrote {path}")


def _json_default(o):
  if isinstance(o, (np.integer,)):
    return int(o)
  if isinstance(o, (np.floating,)):
    return float(o)
  if isinstance(o, np.ndarray):
    return o.tolist()
  return str(o)


def gpu_tag() -> str:
  import jax
  d = jax.devices()[0]
  cc = getattr(d, "compute_capability", None)
  if cc:
    return "sm" + str(cc).replace(".", "")
  return d.platform
