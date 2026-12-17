# Calibrated latency estimates for XLA's latency hiding scheduler

Two ways of giving the LHS measured link costs instead of T-shirt sizes.

## A. Without rebuilding XLA: PGLE profile injection

`ProfileGuidedLatencyEstimator` reads `--xla_gpu_pgle_profile_file_or_directory_path`.
Entries are looked up by instruction name (for an async pair: the `*-start`, then the
wrapped collective); entries without a module-fingerprint prefix apply to any module
(`FilterWithFingerprint` in `gpu_hlo_schedule.cc`). `analyzer/make_pgle_profile.py`
writes such a profile from the module right before scheduling
(`04_before_scheduling.hlo`):

* `--model`: collectives from the measured link table, every other instruction from the
  roofline device model (`results/sweep/2gpu_2x1/lhs/pgle_model.pbtxt`, 232 entries);
* `--trace`: measured kernel durations of a previous run, i.e. what JAX's auto-PGLE would
  collect (`pgle_trace.pbtxt`, 122 entries).

The flag is process wide, so XLA's PGLE accuracy checker also warns about the small
helper modules of the script (RNG initialisation), which are not in the profile.

Result on 2x RTX 3090, EP=2, three interleaved rounds
(`results/sweep/2gpu_2x1_repeats/summary.md`):

| LHS cost source | step ms, median [min-max] | exposed ms, median [min-max] |
|---|---|---|
| T-shirt sizes (default) | 151.5 [139.4-152.7] | 22.7 [20.7-22.9] |
| PGLE, calibrated model | 153.0 [141.5-156.1] | 24.6 [20.2-29.8] |
| PGLE, measured kernels | 153.5 [149.3-154.8] | 25.6 [22.5-30.4] |

No significant difference on this model. The scheduled module also changed from round
to round with the same flags (the analyzer's prediction for `lhs_pgle_model` ranged
over 56.7-67.5 % overlap), because autotuning picks kernels per process and the
instruction mix (cuBLAS custom call vs Triton fusion) changes the schedule.

## B. In XLA: `CalibratedLatencyEstimator` (C++)

`patches/0001-calibrated-latency-estimator.patch` (sources in `patches/src/`, applied by
`patches/apply_to_xla.py`) adds to `xla/hlo/transforms/hlo_scheduling/`:

```cpp
class CalibratedLatencyEstimator : public LatencyEstimator {
 public:
  struct LinkParams { double alpha_us; double bus_bandwidth_gb_per_s; };
  using KindTable = absl::flat_hash_map<int64_t, LinkParams>;   // group size (0 = any)
  using LinkTable = absl::flat_hash_map<HloOpcode, KindTable>;
  CalibratedLatencyEstimator(LinkTable table, std::unique_ptr<LatencyEstimator> fallback,
                             ShapeSizeFunction shape_size, ...);
  static absl::StatusOr<LinkTable> ParseLinkTable(absl::string_view spec);
  std::optional<double> CollectiveLatencyUs(const HloInstruction& start) const;
  TimeCost GetLatencyBetween(const HloGraphNode& from, const HloGraphNode& target) const override;
  TimeCost NodeCost(const HloInstruction* instr) const override;   // fallback
  int CyclesPerMicrosecond() const override;                       // fallback
};
```

* latency of an async pair = alpha + payload x wire factor / bus bandwidth, with the
  nccl-tests factors ((n-1)/n for all-gather, reduce-scatter and all-to-all,
  2(n-1)/n for all-reduce, 1 for permutes) and the payload convention of the analyzer
  (gathered output for all-gather, operand bytes otherwise);
* group size from the collective's replica groups (all participants if empty), 2 for
  collective-permute; for a generic `async-start` the wrapped collective is used;
* table text format `"all-to-all:2:25.3:3.93;all-gather:0:32.5:3.18"` (kind is the HLO
  opcode name; group size 0 matches any); the values of `analyzer/models/link_*.json`
  (`alpha_us`, `busbw_GBps`) can be pasted in;
* latencies are returned in the fallback's cycles, so node costs and latencies stay in
  one unit.

Tests (`calibrated_latency_estimator_test.cc`, 7 cases): parsing and rejection of bad
entries, wire factors, all-gather latency proportional to bytes (729.05 us and
1428.10 us for 4 MiB and 8 MiB gathered at 3 GB/s + 30 us), all-reduce wire factor,
fallback for uncalibrated kinds and group sizes, delegation of node costs. New case in
`latency_hiding_scheduler_test.cc`, `CalibratedEstimatorSizesWindowsByBytes`: two async
all-gathers (32 B and 4 MiB gathered) and six independent convolutions (5000 units each
under the approximate estimator). Window contents, small/big gather:

| estimator | convolutions inside the 32-byte gather's window | inside the 4-MiB gather's window |
|---|---|---|
| `ApproximateLatencyEstimator` (T-shirt) | 5 | 1 |
| `CalibratedLatencyEstimator` (`all-gather:2:10:0.2`, 10.5 ms for the 4-MiB gather) | 3 | 3 |

(counts from the first run, whose stricter assertion `small == 0` failed:
`results/cpp_tests/first_run_window_counts.txt`). The final test asserts the T-shirt
inversion (big < small), that the calibrated big window holds at least the 2
convolutions that cover its 10.5 ms, and that it grew.

Build and test, from a separate clone so that an existing XLA build tree is not touched:

```bash
git clone --shared /path/to/xla xla-calibrated && cd xla-calibrated   # same commit, 88251cf
python /path/to/xla-dist-overlap/patches/apply_to_xla.py .             # or: git am 0001-*.patch
cp /path/to/xla/xla_configure.bazelrc .                               # output of configure.py
bazel --output_base=$HOME/xla-calibrated-ob test \
  --disk_cache=<cache> --repository_cache=<repo cache> --test_output=errors \
  //xla/hlo/transforms/hlo_scheduling:calibrated_latency_estimator_test \
  //xla/hlo/transforms/hlo_scheduling:latency_hiding_scheduler_test
```

Result (`results/cpp_tests/bazel_summary.txt`): both targets pass, 7/7 and 120/120.
The incremental build took 22 s on top of a 231 s build of the unmodified test target
(Bazel 8.8.1, 16 jobs, RTX 5090 host).

## What is not done

* The estimator is not selectable from XLA:GPU yet: `GetLatencyEstimator` in
  `gpu_hlo_schedule.cc` would need a flag (for example
  `--xla_gpu_calibrated_latency_estimator_table=<spec>`) that wraps the chosen estimator.
  jaxlib was not rebuilt, so there is no end-to-end measurement of the C++ path; the
  PGLE experiment above is the closest measured equivalent.
* Node costs stay with the fallback. A roofline node cost (the analyzer's
  `DeviceModel`) would be the next step; with T-shirt node costs and calibrated latencies
  the units only line up because both are "microseconds".
* Not verified on TPU, where the latency estimators are different.
