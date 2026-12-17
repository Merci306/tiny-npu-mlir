# From Shardy annotations to a scheduled module

What happens to the MoE step between `jax.jit` and the scheduled HLO, and which
collectives and copies the partitioner leaves behind. Stage dumps are committed under
`results/hlo/<config>/` (gzipped, metadata and source paths stripped).

```bash
# 8 virtual CPU devices, mesh dp=2 x tp=4, small preset
bash models/dump_spmd_hlo.sh results/hlo/cpu_2x4_small --platform cpu --mesh 2x4 --preset small
# GPUs 0,1, mesh dp=2 x tp=1 (EP=2), gpu preset, LHS on
CUDA_VISIBLE_DEVICES=0,1 EXTRA_XLA_FLAGS=--xla_gpu_enable_latency_hiding_scheduler=true \
  bash models/dump_spmd_hlo.sh results/hlo/gpu_2x1_gpu_lhs --mesh 2x1 --preset gpu
```

`dump_spmd_hlo.sh` sets `--xla_dump_to`, `--xla_dump_hlo_pass_re=shardy-xla|spmd-partitioning|
legalize-scheduling-annotations|latency-hiding-scheduler`, `--xla_dump_disable_metadata`,
`--xla_syntax_sugar_async_ops=false` (so the collective wrapped by a generic `async-start`
keeps its own name, the one GPU profilers report as `hlo_op`) and
`--xla_dump_latency_hiding_schedule`, then `analyzer/hlo_stage_report.py collect` picks:

| file | XLA dump it comes from | content |
|---|---|---|
| `input.stablehlo.mlir` | `jax.jit(...).lower().as_text()` | StableHLO with `sdy.mesh`, `sdy.sharding` and `sdy.manual_computation` (the `shard_map` region) |
| `01_before_optimizations.hlo` | `*.before_optimizations.txt` | input HLO: only the manual (shard_map) collectives exist |
| `02_after_shardy_propagation.hlo` | `after_shardy-xla.before_*` | shardings propagated by Shardy, still unpartitioned |
| `03_after_spmd_partitioning.hlo` | `*.after_spmd_partitioner.txt` | per-device program with the partitioner's collectives |
| `04_before_scheduling.hlo` | `after_legalize-scheduling-annotations.before_latency-hiding-scheduler` | input of the LHS; PGLE profiles are keyed by its names |
| `05_after_lhs.hlo` | `after_latency-hiding-scheduler.before_*` | LHS output |
| `06_after_optimizations.hlo` | `*gpu_after_optimizations.txt` / `*cpu_after_optimizations.txt` | final scheduled module: input of `parse_hlo_overlap.py` |

Shardy is the partitioner in JAX 0.12.1 without any flag: `jax.config.jax_use_shardy_partitioner`
is `True` (recorded as `"shardy": true` in every `run_summary.json`) and the XLA pipeline runs
`shardy-xla` before `spmd-partitioning`.

## Stage counts

`results/hlo/cpu_2x4_small/stages_report.txt`:

| stage | instructions | copies | collective payload | collectives |
|---|---|---|---|---|
| 01 before optimizations | 1404 | 0 | 12.5 MiB | all-gather 4, all-reduce 2, all-to-all 8, reduce-scatter 4 |
| 02 after Shardy propagation | 1541 | 120 (137.7 MiB) | 12.5 MiB | same |
| 03 after SPMD partitioning | 1576 | 214 (48.5 MiB) | 26.5 MiB | all-gather 16, all-reduce 28, all-to-all 12, reduce-scatter 4 |
| 06 after optimizations | 3290 | 134 (58.1 MiB) | 48.8 MiB | all-gather 16, all-reduce 11, all-to-all 12, reduce-scatter 4 |

`results/hlo/gpu_2x1_gpu_lhs/stages_report.txt`:

| stage | instructions | copies | collective payload | collectives |
|---|---|---|---|---|
| 01 before optimizations | 1405 | 0 | 640.0 MiB | all-gather 4, all-reduce 2, all-to-all 8, reduce-scatter 4 |
| 03 after SPMD partitioning | 1264 | 214 | 720.0 MiB | all-gather 4, all-reduce 15, all-to-all 8, reduce-scatter 4 |
| 04 before scheduling | 2224 | 9 (310.2 MiB) | 400.0 MiB | all-reduce 5 (async), all-to-all 8 (async) |
| 05 after LHS | 2224 | 9 | 400.0 MiB | same |
| 06 after optimizations | 2215 | 1 (0.2 MiB) | 400.0 MiB | all-reduce 5 async, all-to-all 7 async + 1 sync |

Payload is per device in the nccl-tests convention (gathered output for all-gather). Copy
bytes in 02 are global (unpartitioned) shapes.

## What the partitioner leaves behind

1. **All-reduce + dynamic-slice instead of reduce-scatter (CPU).** The row-parallel outputs
   (attention `wo`, shared-expert `ws2`) are constrained back to sequence sharding with
   `with_sharding_constraint`. Shardy's partitioner emits an all-reduce over `tp` whose only
   users are dynamic-slices: 8 such pairs in `03` (flagged as "reduce-scatter candidates" by
   `hlo_stage_report.py`). XLA:CPU keeps them as all-reduces (06 has 11 combined all-reduces
   and still only the 4 reduce-scatters written in `shard_map`), so each one moves the full
   tensor instead of a 1/tp slice. On GPU the pipeline rewrites them: in the 2x2 dump
   (`results/hlo/gpu_2x2_gpu_lhs`, compile only) the reduce-scatter count goes from 4 in `03`
   to 8 in `06`.
2. **bf16 collectives upcast on CPU.** The payload grows from 26.5 MiB (`03`) to 48.8 MiB
   (`06`) on CPU because XLA:CPU performs the bf16 all-reduces in f32 (combined
   `all-reduce.26`..`.33` are `f32[4,256,256]`, their `03` counterparts `bf16[4,256,256]`).
3. **Layout copies in front of all-gathers.** Four all-gathers consume a `copy` created for a
   sharding constraint (`sharding_constraint.40/.42/.44/.46`), 0.12 MiB each on CPU-small.
   Most constraint copies disappear later (214 in `03` vs 9 in `04` on GPU).
4. **Degenerate groups.** With tp=1 the `shard_map` all-gather/reduce-scatter over `tp` have
   one-device groups. They survive partitioning (4 + 4 in `03` of the 2x1 dump) and are
   removed before scheduling (none in `04`).
5. **Combining.** The data-parallel gradient all-reduces of replicated weights (15 in `03`
   on 2x1) are combined into 5 before scheduling.
6. **Async to sync after scheduling.** `04`/`05` hold every collective as an async pair; after
   the LHS, pairs with nothing scheduled in between are converted back to synchronous
   collectives (`gpu-convert-async-collectives-to-sync`): one all-to-all in the 2x1 run.

No duplicate collective (same operands, groups and dimensions) was found in either `03`.

## Reading the scheduled module

```bash
python analyzer/parse_hlo_overlap.py <(zcat results/hlo/gpu_2x1_gpu_lhs/06_after_optimizations.hlo.gz) \
  --device rtx3090 --link rtx3090_gpus01 --top 5
```

prints the per-kind payload, every async pair with the instructions and FLOPs between
`*-start` and `*-done`, the predicted exposed time and the top-5 exposed collectives
with a reason (synchronous, empty window, window too small, dependency-locked). Formats
handled: dedicated `*-start/*-done` ops, generic `async-start/async-done` with or without
syntax sugar, `name#k` operand references, replica groups as lists, iota
(`[G,S]<=[...]T(...)`) and mesh axes (`mesh['dp'=2,'tp'=4] {'dp'}`).
