"""GPU kernel timing through the JAX profiler (CUPTI), no Nsight required.

`kernel_profile` runs `iters` back-to-back calls under `jax.profiler.trace`,
reads the XSpace with `jax.profiler.ProfileData`, and splits the kernel events
(single stream, in launch order) into per-call groups. For every call it
reports the sum of kernel durations (GPU busy time) and the span from the
first kernel start to the last kernel end (busy time plus launch gaps).

Calls cycle through several copies of the inputs (`rotating_copies`) so that
the working set exceeds the L2 cache: an RTX 5090 keeps a 32 MiB weight matrix
in its L2 across back-to-back calls, which makes a decode GEMV look faster
than HBM allows.
"""

from __future__ import annotations

import glob
import os
import statistics
import tempfile
import time

import jax

_NON_KERNEL_PREFIXES = ("memcpy", "memset", "Memcpy", "Memset")


def _gpu_kernel_events(xspace_path):
  from jax.profiler import ProfileData

  pd = ProfileData.from_file(xspace_path)
  events = []
  for plane in pd.planes:
    if not (plane.name.startswith("/device:GPU") or plane.name.startswith("/device:TPU")):
      continue
    for line in plane.lines:
      for e in line.events:
        if e.name.startswith(_NON_KERNEL_PREFIXES):
          continue
        events.append((e.start_ns, e.duration_ns, e.name))
  events.sort()
  return events


def summarize(values):
  vals = sorted(values)
  n = len(vals)
  med = statistics.median(vals)
  return {
      "median": med,
      "min": vals[0],
      "max": vals[-1],
      "p10": vals[int(0.1 * (n - 1))],
      "p90": vals[int(0.9 * (n - 1))],
      "n": n,
      # Robust relative spread used to decide whether two modes differ.
      "rel_spread_p10_p90": (vals[int(0.9 * (n - 1))] - vals[int(0.1 * (n - 1))]) / med if med else None,
  }


ROTATION_BYTES = 512 * 2**20  # > 5x the largest L2 we run on (RTX 5090, 96 MiB)


def rotating_copies(args, budget_bytes: int = ROTATION_BYTES, max_copies: int = 64):
  """Distinct device copies of `args` whose total size is >= budget_bytes."""
  import numpy as np

  nbytes = sum(a.size * a.dtype.itemsize for a in args)
  n = int(min(max_copies, max(1, -(-budget_bytes // max(nbytes, 1)))))
  sets = [tuple(args)]
  for _ in range(n - 1):
    sets.append(tuple(jax.device_put(np.asarray(a)) for a in args))
  return sets


def _as_sets(args):
  return args if isinstance(args, list) else [tuple(args)]


def kernel_profile(fn, args, iters: int = 30, warmup: int = 10) -> dict | None:
  """Per-call GPU kernel statistics; None if the trace has no device events.

  `args` is one argument tuple or a list of them (used round-robin).
  """
  sets = _as_sets(args)
  out = None
  for i in range(warmup):
    out = fn(*sets[i % len(sets)])
  jax.block_until_ready(out)
  with tempfile.TemporaryDirectory() as d:
    with jax.profiler.trace(d):
      for i in range(iters):
        out = fn(*sets[i % len(sets)])
      jax.block_until_ready(out)
    files = glob.glob(os.path.join(d, "**", "*.xplane.pb"), recursive=True)
    if not files:
      return None
    events = _gpu_kernel_events(files[0])
  if not events:
    return None
  if len(events) % iters:
    return {"error": f"{len(events)} kernel events not divisible by {iters} calls",
            "kernel_names": sorted({e[2] for e in events})}
  k = len(events) // iters
  busy, span = [], []
  for i in range(iters):
    group = events[i * k:(i + 1) * k]
    busy.append(sum(e[1] for e in group) / 1e3)
    span.append((group[-1][0] + group[-1][1] - group[0][0]) / 1e3)
  first = events[:k]
  # Per-kernel medians across calls, keyed by position in the call.
  per_kernel = []
  for j in range(k):
    durs = [events[i * k + j][1] / 1e3 for i in range(iters)]
    per_kernel.append({"name": first[j][2], "median_us": statistics.median(durs)})
  return {
      "kernels_per_call": k,
      "kernels": per_kernel,
      "busy_us": summarize(busy),
      "span_us": summarize(span),
  }


def wall_profile(fn, args, iters: int = 50, repeats: int = 7, warmup: int = 10) -> dict:
  """Wall-clock time per call (dispatch included), `repeats` batches of `iters`."""
  sets = _as_sets(args)
  out = None
  for i in range(warmup):
    out = fn(*sets[i % len(sets)])
  jax.block_until_ready(out)
  per_call = []
  for _ in range(repeats):
    t0 = time.perf_counter()
    for i in range(iters):
      out = fn(*sets[i % len(sets)])
    jax.block_until_ready(out)
    per_call.append((time.perf_counter() - t0) / iters * 1e6)
  return {"wall_us": summarize(per_call), "input_copies": len(sets)}
