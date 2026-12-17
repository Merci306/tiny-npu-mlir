# xla-dist-overlap

Communication/computation overlap in XLA SPMD programs, measured and modelled.

* `models/` - a 2D-parallel (TP x EP/DP) MoE transformer in JAX 0.12.1. Attention and
  the shared expert are partitioned by **Shardy** propagation (the default partitioner
  in JAX 0.12.1); the routed experts use `jax.shard_map` with explicit all-to-all,
  all-gather and reduce-scatter. `dump_spmd_hlo.sh` writes the HLO before and after
  Shardy partitioning and before and after the latency hiding scheduler (LHS).
* `analyzer/` - a dependency-free HLO text parser and a static overlap analyzer
  (payload bytes, `*-start`/`*-done` windows and their FLOPs, a two-stream timeline
  simulation, a dependency upper bound, the top-N exposed collectives), a
  link-calibrated cost model, a re-implementation of XLA's T-shirt-size estimator, a
  trace comparator for `jax.profiler` and Nsight Systems traces, and a PGLE profile
  writer that feeds the calibrated model back into XLA without rebuilding it.
* `bench/` - collective bandwidth through JAX/XLA (1D groups and per mesh axis),
  compute roofline calibration, alpha-beta / table fit of the link model.
* `experiments/` - LHS flag sweeps, interleaved repeats, tables and figures.
* `patches/` - `CalibratedLatencyEstimator` for openxla/xla with unit tests and a new
  `latency_hiding_scheduler_test` case, built and passing at XLA `88251cf`.

All numbers below come from files under `results/`; each section names the file and
the command that produced it. Hardware: 4x RTX 3090 (sm_86, PCIe gen3 x16, GeForce
P2P disabled by the driver, so NCCL stages every transfer through host memory) and one
RTX 5090 (sm_120). No TPU was available.

## Results

### 1. The interconnect: host-staged PCIe, 3-8 GB/s bus bandwidth

NCCL 2.32.7 reports `P2P is disabled between connected GPUs` and routes every channel
`via SHM/direct` (`results/linkbw/nccl_transport_summary.txt`). Bus bandwidth at a
256 MiB per-rank buffer, differential timing of chained collectives through XLA
(`bash bench/run_linkbw.sh results/linkbw`; `results/linkbw/*.json`):

| collective | GPUs 0,1 (same PCIe switch) | GPUs 0,2 (different host bridges) | 2x2 mesh, dp axis (0-2 and 1-3 at once) | GPUs 0-3 |
|---|---|---|---|---|
| all-gather | 3.23 GB/s | 6.17 GB/s | 3.85 GB/s | 4.45 GB/s |
| all-to-all | 4.25 GB/s | 6.91 GB/s | 4.23 GB/s | 4.55 GB/s |
| reduce-scatter | 3.21 GB/s | 6.09 GB/s | 3.48 GB/s | 4.27 GB/s |
| all-reduce | 3.96 GB/s | 7.73 GB/s | 4.10 GB/s | 4.77 GB/s |

The pair behind one PCIe switch is about half as fast as a pair across host bridges:
with P2P off, both GPUs of a switch push their traffic through the same upstream link
to host memory. Running both dp pairs of a 2x2 mesh at once brings the cross-bridge
pairs down to the same level, so a calibration must use the traffic pattern of the
real mesh (keys `n@s<stride>` in `analyzer/models/link_rtx3090_gpus0123.json`).
Messages up to 64 KiB cost 20-45 us. Figure: `results/figures/link_busbw.png`.

### 2. LHS off by default on sm_86, and turning it on saves 17 %

On this XLA, `IsLHSEnabled` turns the LHS on only when the flag is set, a PGLE profile
is given, or the SoL estimator supports the GPU (Hopper/Blackwell); see
`docs/lhs_root_causes.md`. On 2x RTX 3090 (EP=2, mesh 2x1, `--preset gpu`, bf16,
training step), three interleaved rounds per configuration
(`results/sweep/2gpu_2x1_repeats/summary.md`, command in
`experiments/repeat_interleaved.py`):

| configuration | step time, median [min-max] of 3 rounds | measured exposed communication | peak memory |
|---|---|---|---|
| default flags (LHS off) | 183.1 [169.3-183.1] ms | 65.2 [58.4-65.2] ms | 4877 MiB |
| all collectives synchronous | 183.5 [167.7-184.4] ms | 62.7 [60.3-62.8] ms | 4877 MiB |
| `--xla_gpu_enable_latency_hiding_scheduler=true` | 151.5 [139.4-152.7] ms | 22.7 [20.7-22.9] ms | 5037 MiB |
| LHS + PGLE profile from the calibrated model | 153.0 [141.5-156.1] ms | 24.6 [20.2-29.8] ms | 5454 MiB |
| LHS + PGLE profile from measured kernel times | 153.5 [149.3-154.8] ms | 25.6 [22.5-30.4] ms | 5125 MiB |

LHS beats the default in every round (by 17.7 %, 17.3 % and 16.6 %). The default
schedule hides nothing: it is as slow as fully synchronous collectives. A single
GPU doing the same per-device work (mesh 1x1, batch 4) needs 113.4 ms
(`results/single/rtx3090_1x1_b4/`), so with LHS communication still adds about 38 ms
per step. Feeding XLA accurate costs through PGLE did not beat the T-shirt sizes on
this model: the differences are inside the round-to-round range.

### 3. A calibrated static model predicts the exposed time; XLA's own estimate does not

Over 40 measured runs (19 sweep configurations + 21 repeat runs), the static analyzer
with the measured link table and roofline predicts the exposed communication with a
mean absolute error of **2.3 ms** (max 6.4 ms); XLA's T-shirt estimator (re-implemented
in `analyzer/cost_model.py`; it reproduces the LHS's own "wasted cycles" statistic
exactly in 18 of 19 T-shirt runs and within 1.0 ms in the last) is off by 9.3 ms on
average, and the scheduler's reported wasted
time by 10.8 ms (max 47.7 ms) (`results/sweep/model_accuracy.json`,
`results/figures/model_vs_measured_exposed.png`). Nsight Systems as a second profiler
gives the same picture: 22.3 ms exposed (64.7 % overlap) for an LHS run whose
scheduled module the analyzer puts at 23.4 ms (62.1 %), and step time 137.9 ms
against a predicted makespan of 135.8 ms (`results/nsys/`).

With the default flags on four GPUs (mesh 4x1, all GPUs idle, one run) the step takes
111.2 ms, 55.3 ms of communication is exposed (2.2 % overlap) and the analyzer
predicts 54.7 ms (`results/single/4gpu_4x1_default/`).

### 4. Memory vs. overlap: the memory limit of the LHS

`--xla_gpu_memory_limit_slop_factor` scales the scheduler's memory limit,
(0.8 x device memory - inputs/outputs) x slop/100. Lowering it from 95 to 15 lowers the
peak from 4990 to 3581 MiB (-28 %) and raises the exposed communication from 22.1 to
45.9 ms; 20 and 30 sit in between. Limits far below what the program can reach (1-5 %)
save less memory than 10-15 % do (peak 4141-4798 MiB vs 3581-3693 MiB) and keep only
2 of 13 collectives asynchronous. Single-run sweep:
`results/sweep/2gpu_2x1/summary.md`, figure `results/figures/pareto_2gpu_2x1.png`,
analysis in `docs/pareto_memory_overlap.md`.

### 5. C++: CalibratedLatencyEstimator for openxla/xla

`patches/0001-calibrated-latency-estimator.patch` adds a `LatencyEstimator` whose
async-collective latency is alpha + wire bytes / bus bandwidth per (collective kind,
group size), parsed from `"kind:n:alpha_us:busbw_GBps;..."`, delegating node costs to
a fallback estimator. Built on the RTX 5090 host against XLA `88251cf`:
`calibrated_latency_estimator_test` 7/7 and `latency_hiding_scheduler_test` 120/120
(119 existing + 1 new) pass (`results/cpp_tests/`). The new scheduler test shows the
T-shirt problem directly: with T-shirt sizes a 32-byte all-gather gets 5 convolutions
of overlap and a 4-MiB one gets 1; with the calibrated estimator the 4-MiB gather gets 3
(`results/cpp_tests/first_run_window_counts.txt`). See `docs/calibrated_estimator.md`.

## Support matrix

| platform | model + Shardy dump | static analyzer | measured overlap | pytest |
|---|---|---|---|---|
| CPU, 8 virtual devices (`--xla_force_host_platform_device_count=8`) | passed (mesh 2x4) | passed | not applicable: XLA:CPU collectives are synchronous | 26 passed, 3 GPU tests skipped (`results/tests/pytest_cpu_only.txt`) |
| 4x RTX 3090, sm_86 | passed (2x1 and 4x1 runs, 2x2 compile) | passed | passed on 2 GPUs (sweep + repeats, nsys); 4 GPUs: link sweep and one default-flags run only | 29 passed on GPUs 0,1 (`results/tests/pytest_3090_gpus01.txt`) |
| RTX 5090, sm_120, single GPU | passed (mesh 1x1) | passed | single-device baseline only | 26 passed, 3 skipped (need 2 GPUs) (`results/tests/pytest_5090_single_gpu.txt`) |
| TPU | not verified | not verified | not verified | not verified |

The model and the analyzer take any mesh shape; nothing is GPU specific except the
calibration files. They have not been run on a TPU.

## Repository layout

```
models/moe_2d_shardy.py       TP x EP/DP MoE (Shardy + shard_map), train/fwd step, timing, profiling
models/dump_spmd_hlo.sh       HLO before/after Shardy partitioning and before/after LHS
analyzer/hlo_parser.py        HLO text parser, sanitizer (no paths/metadata in committed dumps)
analyzer/parse_hlo_overlap.py static overlap analysis (CLI)
analyzer/cost_model.py        roofline device model, link table model, XLA T-shirt model
analyzer/trace_compare.py     measured exposure from jax.profiler / nsys traces vs static
analyzer/hlo_stage_report.py  per-stage collective/copy counts, redundancy candidates
analyzer/make_pgle_profile.py PGLE profile from the calibrated model or from a trace
analyzer/xla_schedule.py      XLA's own LHS statistics (--xla_dump_latency_hiding_schedule)
analyzer/models/              calibrated device and link models (generated by bench/)
bench/                        collective bandwidth, compute roofline, link-model fit
experiments/                  run_config, sweep_lhs, repeat_interleaved, reanalyze, report
patches/                      C++ patch, its sources, apply script
docs/                         walkthroughs and analyses
results/                      every number quoted in this README
tests/                        pytest (CPU, and GPU tests that need >= 2 GPUs)
```

## Usage

```bash
pip install -r requirements.txt   # jax[cuda12]==0.12.1 for GPUs

# 8 virtual CPU devices: run, dump the stages, analyse
python models/moe_2d_shardy.py --platform cpu --cpu-devices 8 --mesh 2x4 --preset small --steps 3
bash models/dump_spmd_hlo.sh /tmp/hlo --platform cpu --mesh 2x4 --preset small
python analyzer/parse_hlo_overlap.py /tmp/hlo/06_after_optimizations.hlo --top 5

# two GPUs with the latency hiding scheduler
CUDA_VISIBLE_DEVICES=0,1 EXTRA_XLA_FLAGS=--xla_gpu_enable_latency_hiding_scheduler=true \
  bash models/dump_spmd_hlo.sh /tmp/hlo2 --mesh 2x1 --preset gpu
python analyzer/parse_hlo_overlap.py /tmp/hlo2/06_after_optimizations.hlo \
  --device rtx3090 --link rtx3090_gpus01 --json /tmp/hlo2/static.json

# calibrate for another machine
python bench/collective_bw.py --out results/linkbw/my.json
python bench/fit_link_model.py --name my_link results/linkbw/my.json
python bench/compute_roofline.py --name my_gpu --out results/roofline/my_gpu.json \
  --model-out analyzer/models/device_my_gpu.json

# one configuration end to end (run, profile, static vs measured)
python experiments/run_config.py --name lhs --gpus 0,1 --mesh 2x1 \
  --flags=--xla_gpu_enable_latency_hiding_scheduler=true --link rtx3090_gpus01 \
  --out-root results/sweep/2gpu_2x1

python -m pytest tests/ -q
```

The commands that produced each result directory are recorded in its JSON files
(`command`, `meta.command`) and in `docs/methodology.md`.

## Not done / limitations

* **No four-GPU flag sweep.** The 4x1/2x2 sweep (`experiments/sweep_lhs.py --gpus 0,1,2,3`)
  was not run: GPUs 2 and 3 are shared with other benchmark jobs and the run was not
  permitted in this session. Four-GPU data here: the link sweeps and one default-flags
  run, both taken while `nvidia-smi` showed no other process on any GPU.
* **TPU not verified.**
* The C++ estimator is exercised by XLA's unit tests only. It is not wired into
  `gpu_hlo_schedule.cc` behind a flag and jaxlib was not rebuilt with it; the
  end-to-end effect of calibrated costs was measured through PGLE profiles instead
  (no significant change on this model). The planned second patch (memory-pressure
  tuning for MoE all-to-all) was not written.
* Per-kernel compute predictions are rough (median predicted/measured ratio about 1,
  p10-p90 roughly 0.5-1.7); the exposed-time accuracy above relies on totals.
* Run-to-run drift between processes reached 9 %, partly because autotuning picks
  different kernels per process and the T-shirt schedule depends on whether a GEMM is
  a cuBLAS call (cost 1000) or a Triton fusion (cost 1). Differences smaller than the
  repeat ranges in `results/sweep/2gpu_2x1_repeats/summary.md` are not meaningful.
* RTX 5090 small-GEMM timings were too noisy (spread up to 68 %) and are excluded from
  its device model; it is used for a single-device baseline (46.5 ms vs 113.4 ms on a
  3090 for the same work) and a what-if projection only.

## License

Apache License 2.0, see `LICENSE`. The files under `patches/src/` carry the OpenXLA
license header because they are written for openxla/xla.
