# How the numbers were produced

## Timing

* **GPU time** is the per-call sum of kernel durations from a CUPTI trace
  (`jax.profiler.trace` + `jax.profiler.ProfileData`, `sfusion/profiling.py`).
  Calls run back to back on one stream, so the kernel events are split into
  per-call groups in launch order. Tables report the median over 30 calls with
  the 10th and 90th percentiles. Wall time (dispatch included) is reported
  next to it but not used for conclusions: on the 5090 host part of it was
  taken while a bazel build was using 20 of 24 cores.
* **Warm-up**: every configuration is compiled (including XLA's autotuning)
  and called 10 times before measuring.
* **L2 cache**: the RTX 5090 keeps a 32 MiB weight matrix in its L2 between
  back-to-back calls (a first measurement of a 4096x4096 bf16 GEMV came out at
  4.1 TB/s, above the card's DRAM bandwidth). Every benchmark therefore cycles
  through enough copies of the inputs to cover at least 512 MiB
  (`profiling.rotating_copies`).
* **Shared GPUs**: the 5090 is shared with other users. Before each shape the
  worker waits until `nvidia-smi` reports < 10 % utilization for 6
  consecutive samples (`device.wait_for_idle`) and records the state; the
  `GPU state` column says `idle`, `BUSY` (gave up waiting) or
  `new process during run`. A first 5090 run that overlapped with someone
  else's job was discarded. All rows in `results/*/bench_*.md` are `idle`.
* **Significance**: two configurations are called different only if their
  p10-p90 intervals do not overlap; otherwise the text says "no significant
  difference".
* Each compiler configuration runs in its own process, because XLA reads
  `XLA_FLAGS` once per process (`scripts/bench_shapes.py` spawns
  `sfusion.bench_worker`).

## Byte and FLOP accounting

`GB/s (min bytes)` divides the smallest possible HBM traffic (each input read
once, output written once, `cases.cost`) by the GPU time. It is a lower bound
on the traffic a kernel actually moves; for unfused variants the real traffic
is larger. Reference bandwidths: RTX 3090 936 GB/s, RTX 5090 1792 GB/s
(vendor figures, not measured here).

## Numerics

* The oracle is float64 NumPy on the same quantized operands
  (`sfusion/cases.py`), so for dots the only legitimate error is accumulation
  and output rounding. The per-element bound
  `|y - y_ref| <= 2^-8 |y_ref| + K 2^-24 (|A| @ |B|^T)` is the standard bound
  for exact products, f32 accumulation in any order and one rounding to bf16;
  `bound_ratio <= 1` means every element satisfies it.
* Attention and RMSNorm cases use cosine similarity and max relative error
  with fixed thresholds (`scripts/oracle_verify.py`).
* MX quantization is checked bit for bit against a NumPy + ml_dtypes reference
  (`tests/test_mx.py`, and the scale/element bit comparison in the oracle).

## Inputs

Activations and weights are Gaussian with a log-normal magnitude per
32-element block (`cases._activations`), so the E8M0 scales differ between
blocks; with uniform magnitudes a kernel that ignored the scales would still
pass.
