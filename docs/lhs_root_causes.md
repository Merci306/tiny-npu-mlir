# Why collectives stay exposed: four root causes, with the source and the numbers

Workload: the MoE training step on 2x RTX 3090, mesh 2x1 (EP=2), `--preset gpu`
(per device: 4 sequences x 2048 tokens, 8 experts of d_ff 8192 split 4/4, bf16). Each
of the 8 all-to-alls moves a 40 MiB dispatch/combine buffer `[E=8, C=2560, d=1024]`,
about 5.0 ms on this link. Run directories: `results/sweep/2gpu_2x1/<config>/`
(`static.json` = analyzer, `measured.json` = profiler trace, `hlo/` = scheduled module,
`xla_lhs_schedule_stats.json` = the scheduler's own estimate).

Source references are to openxla/xla at `88251cf` (2026-12-16); JAX 0.12.1 ships its own
XLA build, so the behaviour below was checked on the produced HLO, not only read.

| stage | file (openxla/xla) | functions |
|---|---|---|
| async conversion | `xla/backends/gpu/hlo/transforms/hlo_scheduling/gpu_hlo_schedule.cc` | `RunAsyncCollectivesConversionPasses` (`AsyncCollectiveCreator`, `use_generic_async_start_done = true`) |
| LHS on/off | same file | `IsLHSEnabled`, `ScheduleGpuModule` |
| estimator choice | same file | `GetLatencyEstimator` (PGLE > analytical > SoL > T-shirt) |
| SoL support | `xla/backends/gpu/hlo/analysis/cost_model/sol_latency_estimator.cc` | `SolLatencyEstimator::IsSupportedForModule` |
| T-shirt sizes | `xla/hlo/transforms/hlo_scheduling/approximate_latency_estimator.{h,cc}`, `gpu_latency_hiding_scheduler.cc` | `ApproximateLatencyEstimator::NodeCost`, `GpuLatencyEstimator::NodeCost/GetLatencyBetween` |
| memory limit | `gpu_hlo_schedule.cc` | `GetSchedulerMemoryLimit` |
| memory policy | `xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.cc` | `ReadySetLt::MemoryPressurePolicy`, `MemoryPressureTracker` |
| sync conversion | `gpu-convert-async-collectives-to-sync` pass | pairs with nothing in between become synchronous |

## 1. The scheduler is off: `all-to-all-start.4` in the default configuration

`IsLHSEnabled` returns the flag if it is set; otherwise it enables the LHS only when the
optimization-effort option asks for it, when `SolLatencyEstimator::IsSupportedForModule`
is true, or when a PGLE profile is present. `IsSupportedForModule` requires
`IsHopper() || IsBlackwell()` (or MI300). On sm_86 none of this holds, so the module keeps
the memory-minimizing schedule plus `PostprocessorToScheduleAsEarlyOrLateAsPossible`.

`default/static.json`, `all-to-all-start.4` (wraps `all_to_all.121.1`, 40 MiB):
5 instructions between start and done (`loop_convert_fusion.13`, `input_reduce_fusion.9`,
`loop_add_fusion.1`, `gemm_fusion_dot.72`, `loop_reduce_fusion.4`), 89 us of estimated
compute against 5049 us of communication, while 20250 us of compute in the same
computation is independent of it. Measured (`default/measured.json`): the NCCL kernel ran
4916 us on the faster GPU and 4951 us median, and all of it was exposed (4951 us). Over the
whole step 60.4 ms are exposed (61.7 ms predicted); overlap 0 %, the same as with
`--xla_gpu_disable_async_collectives=ALLCOLLECTIVES`.

The first version of the analyzer predicted only 0.7 ms of exposure for this collective,
because a synchronous all-reduce is scheduled before its done and the simulation let the
two run at once. The trace shows the NCCL kernels serialize (both fully exposed), so the
analyzer now drains in-flight async collectives before a synchronous one
(`Analyzer.analyze_computation`); with that, the default run is predicted within 1.3 ms.

Fix: `--xla_gpu_enable_latency_hiding_scheduler=true`: exposed 22.7 ms, step 151.5 ms vs
183.1 ms (median of 3 interleaved rounds, `results/sweep/2gpu_2x1_repeats/summary.md`).

## 2. The cost model is wrong: `all-to-all-start` in the LHS configuration

With the LHS on, XLA:GPU on sm_86 uses `GpuLatencyEstimator` (T-shirt sizes, 1 unit =
1 us since `CyclesPerMicrosecond()` returns 1):

| instruction | T-shirt cost | rule |
|---|---|---|
| async collective, start to done | 5000 | `kHighLatency`, independent of size |
| loop fusion (`kLoop`) | 1000 | `kMediumCost` |
| cuBLAS custom call | 1000 | `kMediumCost` |
| Triton GEMM fusion (`kCustom`) | 1 | falls to `kLowCost` |
| output fusion / convolution | 5000 | `kHighCost` |

The layer-0 dispatch all-to-all, `all-to-all-start` (wraps `all_to_all.105.1`, 40 MiB), got
exactly four instructions in its window: `loop_convert_fusion.30`, `.29`, `.28`, `.27`.
To the scheduler that is 4 x 1000 = 4000 units, nearly the 5000 it believes the
collective takes. They are dtype converts of a few microseconds each: the analyzer puts
the window at 11.8 us, the profiler shows them at 1-3 us each. Measured: 4812 us of the
4821 us (median) kernel exposed (`lhs/measured.json`); predicted 5037 us. Meanwhile 4570 us of
compute was independent of this collective and could have been placed there, and the
expert GEMMs elsewhere in the step (e.g. `gemm_fusion_dot.48`, about 1.9 ms each in the
trace) are Triton fusions that the T-shirt model costs at 1 unit.

The scheduler's own accounting agrees with this reading: its "wasted cycles" statistic
for the LHS run is 12.0 ms, and the analyzer's re-implementation of the T-shirt model
gives the same 12.0 ms on the same module, while the measured exposure is 22.1 ms. Over
40 runs the T-shirt view is off by 9.3 ms on average and the calibrated model by 2.3 ms
(`results/sweep/model_accuracy.json`).

What calibrated costs change, and what they do not: feeding XLA the calibrated costs
through a PGLE profile (`analyzer/make_pgle_profile.py`) gave 24.6 ms exposed / 153.0 ms
per step against 22.7 ms / 151.5 ms with T-shirt sizes, within the round-to-round range.
Why the scheduler did not turn the better costs into more overlap was not analysed in
depth. One visible limit is the dependency structure: the layer-0 dispatch all-to-all
has only 4.6 ms of independent compute for a 5.0 ms transfer, and the same candidates
are wanted by other windows. The C++ test in `patches/` shows the size-blindness in
isolation: T-shirt sizes give a 32-byte all-gather 5 convolutions of overlap and a
4-MiB all-gather 1.

## 3. The memory limit wins: the slop-factor sweep

`GetSchedulerMemoryLimit` = (0.8 x device memory - parameter and output bytes) x
`xla_gpu_memory_limit_slop_factor` / 100. With 24576 MiB of device memory (the
`nvidia-smi` total; XLA reads the driver's figure) and 368 MiB of non-aliased inputs and
outputs, the limit is about 193 MiB at slop 1, 965 MiB at 5, 1929 MiB
at 10, 2894 MiB at 15, 3859 MiB at 20, 5788 MiB at 30 and 18328 MiB at the default 95.
In `ReadySetLt::operator()` the memory rules run before the overlap rules as soon as the
tracked usage exceeds half the limit: `MemoryPressurePolicy` prefers, over the limit, the
candidate that increases memory the least ("kDecreaseMemoryOverLimit") and in any case
one that does not push the peak past the limit ("kMemoryPeakOverLimit"). Starting a
collective early keeps its buffers live longer, so under a tight limit the windows
collapse:

| slop | limit (MiB) | async collectives kept | compiled temp (MiB) | peak in use (MiB) | measured exposed (ms) |
|---|---|---|---|---|---|
| 95 (default) | 18328 | 12 of 13 | 4622 | 4990 | 22.1 |
| 30 | 5788 | 12 | 4566 | 4934 | 23.0 |
| 20 | 3859 | 8 | 3422 | 3790 | 39.7 |
| 15 | 2894 | 7 | 3213 | 3581 | 45.9 |
| 10 | 1929 | 4 | 3325 | 3693 | 64.4 |
| 5 | 965 | 2 | 3773 | 4141 | 60.9 |
| 1 | 193 | 2 | 4253 | 4622 | 66.7 |

(single runs, `results/sweep/2gpu_2x1/summary.md` and the `result.json` files). At 15 %
and below the limit is lower than any schedule we observed (the compiled temp never went
under 3213 MiB), so the scheduler stays in its over-the-limit mode. At 1-5 % that ends up
using more memory than at 10-15 % (3773-4253 vs 3213-3325 MiB of temp) without hiding
more communication. See `docs/pareto_memory_overlap.md`.

## 4. The estimator itself breaks: `--xla_gpu_enable_analytical_latency_estimator=true`

`GetLatencyEstimator` returns the `AnalyticalLatencyEstimator` when this flag is set. On
this machine its schedule is worse than the T-shirt one: 47.7 ms exposed, 174.0 ms per
step (single run, `lhs_analytical/`). The scheduler's own statistics show why: it reports
0 wasted cycles, i.e. it believes every collective is hidden, and a total of
1.19e13 cycles at 1 cycle/us for a step that takes 0.17 s
(`lhs_analytical/hlo/xla_lhs_schedule_stats.json`). The analytical model has no
calibration for a GeForce box whose collectives are staged through host memory.

## Summary of the root causes

| collective | configuration | root cause | evidence |
|---|---|---|---|
| `all-to-all-start.4` | default | LHS disabled on sm_86 (`IsLHSEnabled`, `IsSupportedForModule`) | 89 us window, 20250 us independent compute, 4951 us exposed |
| `all-to-all-start` | LHS | size-blind T-shirt costs: 4 loop fusions "cover" 5000 units | 11.8 us window, 4812 us exposed, scheduler's wasted 12.0 ms vs 22.1 ms measured |
| all collectives | LHS, slop 1-15 | memory limit below reachable peak, `MemoryPressurePolicy` | 2-7 of 13 async, 45.9-66.7 ms exposed |
| all collectives | analytical estimator | estimator not calibrated for host-staged PCIe | reports 0 wasted, 47.7 ms measured |
