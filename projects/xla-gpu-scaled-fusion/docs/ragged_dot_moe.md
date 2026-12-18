# Ragged dot for a Qwen3 MoE layer on sm_120: tuned on balanced group sizes

One Qwen3-30B-A3B MoE layer in prefill (T = 512 tokens, H = 2048, I = 768,
E = 128 experts, top-8, so M = 4096 routed rows, bf16) goes through
`jax.lax.ragged_dot` twice: gate/up `[4096, 2048] x [128, 2048, 1536]` and down
`[4096, 768] x [128, 768, 2048]`. This note measures what XLA:GPU does with it
on the RTX 5090 and finds one problem: the Triton ragged-dot autotuner tunes on
perfectly balanced group sizes, so it never sees the cost of experts that
straddle a row tile, and on uneven routing its choice is about 1.5x slower
than the best config tried.

Every number below comes from a file in
[`results/cuda_sm120/ragged_dot/`](../results/cuda_sm120/ragged_dot/); scripts
are in [`scripts/ragged_dot/`](../scripts/ragged_dot/), modules in
[`hlo_cases/ragged_dot/`](../hlo_cases/ragged_dot/).

## Setup

* `full.hlo` is the module JAX hands to XLA for the layer
  (`scripts/ragged_dot/qwen3_moe_prefill_torchax.py`: torch 2.8.0+cpu,
  torchax 0.0.13, jax/jaxlib 0.10.2 + cuda13 plugin; dumped with
  `--xla_dump_to`). It contains router, top-k, argsort, gather, both ragged
  dots, SwiGLU and the weighted reduction.
* It is compiled and run by `run_hlo_module` from openxla/xla@`94671f0`, built
  from source (hermetic CUDA 13.4, cuDNN 9.12.0; recipe in
  [build notes](build_xla.md)), with
  `--xla_gpu_experimental_triton_ragged_dot=true` (the flag does not exist in
  jaxlib 0.10.2). `run_hlo_module` feeds fake inputs and draws new ones every
  iteration, so the routing changes between iterations.
* RTX 5090, driver 580.65.06. Times are nsys GPU kernel durations; ncu runs
  load the autotune cache of a run without a profiler (see "Measurement notes").

## Findings

**1. The Triton path replaces a dense expansion and is correct.** Per forward
pass, 21 kernels add up to 1370 to 1478 us (5 iterations). The default path
(`RaggedDotRewriter` expands both dots to all 128 experts and runs them on
cuBLAS) adds up to 24,926 to 24,952 us, 17x more
([kernel_sums.txt](../results/cuda_sm120/ragged_dot/kernel_sums.txt)). With the
module's parameters replaced by in-graph philox draws (`corr.hlo`), the Triton
output matches the dense path's to max |diff| 4.9e-4 (output max 0.118),
cosine 0.99999972
([correctness_triton_vs_dense.txt](../results/cuda_sm120/ragged_dot/correctness_triton_vs_dense.txt)).
The GPU span from router GEMM to final reduce is 1465 to 1554 us in 4 of 5
iterations and 2548 us in one; the largest gap is always before the RAFT
top-k kernel (29 to 199 us).

**2. Both ragged dots read their weights from DRAM 1.6 times.** The two
Triton fusions take 94% of the kernel time. ncu reads 1.31 GB from DRAM for
gate/up (weights alone: 805 MB) and 634 MB for down (403 MB), at 78% of the
DRAM peak; 158 and 156 registers per thread, no local-memory traffic
([ncu_full_autotuned_vs_forced.txt](../results/cuda_sm120/ragged_dot/ncu_full_autotuned_vs_forced.txt)).
The emitted kernel tiles the M = 4096 routed rows into fixed 32-row tiles
(grid = 128 M-tiles x 6 N-tiles, M-tile index fastest), and each tile runs one
full K loop for every expert that overlaps it
([fusion_1.ttir.txt](../results/cuda_sm120/ragged_dot/fusion_1.ttir.txt):
`scf.for` over all 128 groups, `scf.if` on overlap, inner K loop; dumped by an
earlier run of the same binary on the same module). With 32 rows per expert on
average, most experts straddle two tiles, so their weights are streamed twice.

The ragged dot alone with constant group sizes isolates this
([summary.txt](../results/cuda_sm120/ragged_dot/summary.txt), 6 calls each;
"visits" = (tile, expert) pairs = K loops per N-tile, from `gen.py`):

| group sizes (gate/up shape) | visits | time | DRAM read | L2 hit |
|---|---|---|---|---|
| all 32 (aligned with the tiles) | 128 | 507 to 509 us | 839 MB | 7% |
| 16, 32 x 126, 48 (every boundary mid-tile) | 255 | 1004 to 1010 us | 1674 MB | 7% |
| uniform random top-8 routing | 252 | 1019 to 1023 us | 1623 MB | 9% |
| Zipf-skewed routing | 253 | 890 to 897 us | 1334 MB | 25% |
| down shape, all 32 | 128 | 262 to 264 us | 415 MB | 8% |
| down shape, uniform random | 252 | 499 to 503 us | 795 MB | 11% |

Time follows visits, and the second read of a shared expert mostly misses L2.
The fake inputs of `run_hlo_module` route unevenly (largest group 200 rows, one
empty expert; 252 visits,
[group_sizes_fake_data.txt](../results/cuda_sm120/ragged_dot/group_sizes_fake_data.txt)),
which is why the full module re-reads 1.6x and not 2x.

**3. The autotuner only ever sees the aligned case.** Before timing a
ragged-dot fusion, the autotuner fills its group-sizes buffer with
`M / G` per group, here 4096 / 128 = 32
(`xla/backends/gpu/core/autotuner/gpu_profiler.cc:265-311`; the comment says
this is so the kernel "computes correct start_m and m_loop_count instead of
using random data"). With block_m = 32 every group then fills exactly one tile.
The config that wins on that input is among the slowest on random routing:
of the ten configs forced by editing the autotune cache, only two are slower
for gate/up and one for down
([sweep_standalone.txt](../results/cuda_sm120/ragged_dot/sweep_standalone.txt),
median of 3 calls, us; excerpt):

| block_m x block_n x block_k, stages, warps | gate/up aligned | gate/up random | down aligned | down random |
|---|---|---|---|---|
| 32x256x32, 2, 4 (autotuner's choice for both) | **508** | 1023 | 260 | 501 |
| 16x128x64, 3, 4 | 529 | 928 | 254 | **287** |
| 64x128x64, 3, 4 | 559 | **835** | 291 | 343 |
| 128x256x32, 2, 8 | 1055 | 1312 | 393 | 527 |

On the full module (fake-input routing, median of 6,
[sweep_full_module.txt](../results/cuda_sm120/ragged_dot/sweep_full_module.txt))
the best configs tried are 16x128x128 / 3 stages for gate/up (611 vs 927 us)
and 16x128x64 / 3 stages for down (294 vs 430 us).

**4. With those two configs the layer takes 0.95 to 1.00 ms instead of 1.37
to 1.48 ms.** fusion_1 600 to 638 us, fusion_2 269 to 284 us, same outputs as
the dense path (max |diff| 4.9e-4, cosine 0.99999972)
([forced_best.txt](../results/cuda_sm120/ragged_dot/forced_best.txt), cache:
[autotune_cache_forced.textproto](../results/cuda_sm120/ragged_dot/autotune_cache_forced.textproto)).
DRAM reads drop to 925 MB and 409 MB, i.e. 1.15x and 1.0x the weights, and the
L2 hit rate goes from 27-29% to 65-69%
([ncu_full_autotuned_vs_forced.txt](../results/cuda_sm120/ragged_dot/ncu_full_autotuned_vs_forced.txt)).
An explanation that fits but was not measured directly: a tile that ends
inside an expert streams that expert after finishing the previous one, a full
K loop after the neighbouring tile that starts with it; with 32x256 tiles each
CTA streams 1 MiB of weights per K loop and about 510 CTAs are resident (3 per
SM, register-limited), far more than the 96 MB L2 holds in between. Smaller
tiles shorten that distance.

Not done: a change to the autotuner (e.g. tune on group sizes that do not
align with block_m, or on recorded routing), and an emitter that schedules
tiles per expert.

**5. The cuDNN and cuBLASLt grouped-GEMM flags fall back without an error at
this revision.** With `--xla_gpu_experimental_use_ragged_dot_fusion=true` or
`--xla_gpu_experimental_use_ragged_dot_grouped_gemm=true` the module runs the
dense expansion (nvjet and transpose kernels, no cuDNN or grouped-GEMM kernel,
[summary.txt](../results/cuda_sm120/ragged_dot/summary.txt)). For cuDNN,
`IsRaggedDotSupportedByCuDnn` builds the fusion on a scratch module and forbids
the cuDNN path when cuDNN reports no plans
(`xla/backends/gpu/hlo/transforms/ragged_dot_cudnn_support.cc:44-118`), so the
autotuner never sees a cuDNN fusion it cannot compile. (With jaxlib 0.10.2's
older XLA the cuDNN flag was reported to fail at compile time with "No
supported configs found"; not re-run here.)

## Measurement notes

* ncu replays each kernel, which changes the timings the autotuner sees: without
  a pinned autotune cache, ncu profiled a different gate/up kernel (grid 1536 x
  64 threads instead of 768 x 128,
  [ncu_full_without_cache_pinning.csv](../results/cuda_sm120/ragged_dot/ncu_full_without_cache_pinning.csv)).
  All other ncu numbers come from runs with `--xla_load_autotune_cache_from` of
  an unprofiled run and `--xla_fail_on_autotune_cache_miss=true`.
* The `ncu_*.csv` files were written under a locale with `.` as the thousands
  separator and `,` as the decimal mark (`549.344` ns = 549 us).
* `nsys stats --output` does not overwrite an existing CSV; the scripts delete
  it first.
* In the full module, fusion_1 ranges from 876 to 949 us over 6 iterations
  because `run_hlo_module` draws new fake inputs, and therefore new routing,
  every iteration; the constant-group-size modules vary by less than 1%.

## Reproduce

```sh
WORK=$(mktemp -d)
cp hlo_cases/ragged_dot/full.hlo scripts/ragged_dot/* "$WORK"; cd "$WORK"
export RUN_HLO_MODULE=~/xla/bazel-bin/xla/tools/run_hlo_module   # run it in place (runfiles)
python3 gen.py                     # corr.hlo, rd_*.hlo (+ visits per case)
./run.sh                           # correctness, standalone timing, full module Triton vs dense
python3 compare_outputs.py         # -> correctness_triton_vs_dense.txt
python3 kernel_sums.py nsys_full_triton_cuda_gpu_trace.csv nsys_full_dense_cuda_gpu_trace.csv
./round2.sh                        # gen2.py, autotune caches, nsys + ncu with pinned caches, cuDNN/grouped-GEMM flags
python3 summarize.py               # -> summary.txt
./sweep.sh                         # -> sweep.txt
python3 sweep2.py                  # full module, one fusion at a time
python3 final.py                   # best pair: timing + correctness
```

`ncu.sh` is the first, unpinned ncu run, kept for the measurement note above.
The rd_*.hlo, corr.hlo and gs.hlo in `hlo_cases/ragged_dot/` are the files the
scripts generated for this run.
