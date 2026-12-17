# Peak memory vs. exposed communication (2x RTX 3090, EP=2)

Workload: MoE training step, mesh 2x1, `--preset gpu`, bf16, GPUs 0,1 (same PCIe switch,
host-staged NCCL). One process per configuration, 5 warm-up + 20 timed steps, then 3
profiled steps (`experiments/sweep_lhs.py --gpus 0,1 --mesh 2x1 --link rtx3090_gpus01
--out-root results/sweep/2gpu_2x1`). Peak memory is `peak_bytes_in_use` of the JAX device
(max over the two GPUs); exposed communication is the time per step during which a NCCL
kernel runs and no other kernel does (`analyzer/trace_compare.py`).

![Pareto](../results/figures/pareto_2gpu_2x1.png)

Single runs (`results/sweep/2gpu_2x1/summary.md`):

| configuration | flags | peak MiB | exposed ms | step ms (spread %) |
|---|---|---|---|---|
| sync | `--xla_gpu_disable_async_collectives=ALLCOLLECTIVES` | 4877 | 60.3 | 169.5 (1.3) |
| default | none (LHS off on sm_86) | 4877 | 60.4 | 171.2 (1.7) |
| lhs | `--xla_gpu_enable_latency_hiding_scheduler=true` | 4990 | 22.1 | 142.2 (1.5) |
| lhs_slop30 | + `--xla_gpu_memory_limit_slop_factor=30` | 4934 | 23.0 | 147.2 (6.8) |
| lhs_slop20 | + slop 20 | 3790 | 39.7 | 166.4 (6.6) |
| lhs_slop15 | + slop 15 | 3581 | 45.9 | 194.6 (7.4) |
| lhs_slop10 | + slop 10 | 3693 | 64.4 | 191.1 (8.8) |
| lhs_slop5 | + slop 5 | 4141 | 60.9 | 180.4 (1.1) |
| lhs_slop2 | + slop 2 | 4798 | 60.5 | 188.1 (4.4) |
| lhs_slop1 | + slop 1 | 4622 | 66.7 | 190.5 (10.5) |
| lhs_overlap2 | + `--xla_gpu_experimental_parallel_collective_overlap_limit=2` | 5165 | 27.5 | 155.7 (7.4) |
| lhs_analytical | + `--xla_gpu_enable_analytical_latency_estimator=true` | 5222 | 47.7 | 174.0 (4.8) |
| lhs_pgle_model | + PGLE profile from the calibrated model | 5454 | 28.7 | 159.4 (9.6) |
| lhs_pgle_trace | + PGLE profile from measured kernel times | 5046 | 29.1 | 152.4 (6.6) |
| lhs_pgle_model_slop10 | calibrated PGLE + slop 10 | 3581 | 54.1 | 192.1 (11.4) |
| lhs_pgle_model_slop5 | calibrated PGLE + slop 5 | 4093 | 61.8 | 193.3 (9.5) |

Spread is (max - min) / median over the 20 timed steps. Halfway through the sweep the
spreads grew from about 1.5 % to 5-11 % (the repeats of `default`, `lhs` and
`lhs_pgle_model` at the end moved by up to 6 %), so step-time differences below about
10 % between single runs are not meaningful; the exposed-time column, measured from
kernel intervals, is less sensitive. Interleaved repeats of the key points are in
`results/sweep/2gpu_2x1_repeats/summary.md` (3 rounds):

| configuration | peak MiB median [min-max] | exposed ms median [min-max] | step ms median [min-max] |
|---|---|---|---|
| default | 4877 [4877-4877] | 65.2 [58.4-65.2] | 183.1 [169.3-183.1] |
| lhs | 5037 [5037-5158] | 22.7 [20.7-22.9] | 151.5 [139.4-152.7] |
| lhs_slop20 | 3822 [3798-3822] | 41.4 [37.4-47.0] | 168.0 [164.2-170.5] |
| lhs_slop15 | 3917 [3581-3949] | 47.8 [47.5-53.1] | 188.9 [179.2-191.0] |

## Reading the front

* **Non-dominated points** (lowest exposed time for a given peak): `lhs_slop15` (3581 MiB,
  45.9 ms), `lhs_slop20` (3790 MiB, 39.7 ms), `lhs_slop30`/`lhs` (4934-4990 MiB,
  22-23 ms). Everything else is dominated.
* **The trade.** Going from the default limit to slop 15 saves 1409 MiB of peak (28 %) and
  costs 23.8 ms of exposed communication per step: roughly 17 ms per GiB saved. Slop 20
  is the middle point: 1200 MiB saved (24 %) for 17.6 ms. In the repeats slop 15 kept
  about the same peak (3917 MiB median) and exposure (47.8 ms), slop 20 likewise.
* **Too tight a limit is not a memory tool.** Slop 1-5 sets the limit (193-965 MiB) far
  below what any schedule reaches (temp >= 3213 MiB). The scheduler then stays in its
  over-the-limit mode, keeps only 2 collectives asynchronous and ends at 4141-4798 MiB:
  more than slop 10-15, with no more overlap (`docs/lhs_root_causes.md`, section 3).
* **Turning the LHS on costs little memory.** `lhs` peaks 113 MiB (2.3 %) above `default`
  in the single runs and 160 MiB (3.3 %) in the repeat medians, for 42.5 ms less exposure
  per step (65.2 -> 22.7 ms, repeats).
* **Accurate costs did not move the front.** PGLE with calibrated or measured costs lands
  next to `lhs` (exposed within the repeat range) and uses 56-464 MiB more peak memory.
* **Allowing two collectives in flight** (`overlap_limit=2`) did not help on this link: the
  exposed time (27.5 ms) is inside the range of the `lhs` runs (20.7-29.2 ms), plausibly
  because concurrent collectives share the same host-memory path.

## Caveats

Two GPUs only (the four-GPU sweep was not run, see README). The peak is the runtime
allocator peak, which includes the parameters and the XLA temp buffer; the compiled
`temp_size_in_bytes` is recorded next to it in every `result.json`.
