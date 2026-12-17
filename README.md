# mosaic-pipeline-lab

A Mixture-of-Experts **grouped GEMM** written in JAX Pallas, taken step by
step from a naive kernel (v1) to a software-pipelined kernel with a fused
epilogue (v4). The same kernel family has a GPU path (Pallas -> Triton) and a
TPU path (Pallas -> Mosaic, `pltpu.emit_pipeline` with DMA double/triple
buffering). It is measured against XLA's own options (`jax.lax.ragged_dot`,
one `jnp.dot` per expert, one dense GEMM) on an RTX 3090 (sm_86) and an RTX
5090 (sm_120), embedded in a full MoE block whose XLA/Pallas boundary is
checked automatically, and summarized in an RFC with decision boundaries.

Every number in this README comes from a file in [`results/`](results/); the
command that produced a file is stored in it (`"command"`) or listed below.
**No TPU was available: the TPU kernels are verified in TPU interpret mode
and by lowering only, and no TPU performance number exists in this repo.**

## Support matrix

| | CPU | RTX 3090 (sm_86) | RTX 5090 (sm_120) | TPU (interpret) | TPU (hardware) |
|---|---|---|---|---|---|
| v1 naive | interpret only | measured pass | measured pass | interpret only | not verified |
| v2 schedule + aligned tiles | interpret only | measured pass | measured pass | interpret only | not verified |
| v3 pipelined | interpret only | measured pass | measured pass | interpret only | not verified |
| v4 fused bias/act/int8 | interpret only | measured pass | measured pass | interpret only | not verified |
| MoE block + boundary check | not verified | measured pass | measured pass | not verified | not verified |

* **measured pass**: compiled and run on that GPU; the numerical oracle passes
  (`results/oracle_sm86.txt`, `results/oracle_sm120.txt`: 80 passed each) and
  the performance numbers below were measured there.
* **interpret only**: CPU = the GPU kernels under Pallas' generic interpreter
  (`interpret=True`); TPU (interpret) = the Mosaic TPU kernels under TPU
  interpret mode (`pltpu.InterpretParams`), which simulates HBM/VMEM/SMEM,
  DMAs and semaphores on the CPU, with the race detector on and DMAs that
  only land when waited on. `results/oracle_cpu.txt`: 122 passed (both
  interpret paths plus a Mosaic lowering test: the TPU kernels are exported
  for the TPU platform, i.e. Pallas -> Mosaic lowering runs, but libtpu's
  Mosaic compiler passes do not).
* **Mosaic GPU (`plgpu`) is not usable on either GPU**, measured with JAX's
  own example kernels (`tools/probe_mosaic_gpu.py`): on sm_120 ptxas rejects
  `wgmma.*` ("not supported on .target 'sm_120a'") and LLVM cannot select the
  `tcgen05` intrinsics; on sm_86 the TMA copy path refuses to lower
  (`results/mosaic_gpu_probe_sm*.json`). The GPU path therefore uses the Pallas
  **Triton** backend, which JAX 0.12.1 marks as deprecated.
* The skipped tests in the oracle outputs are backend combinations that do
  not exist (e.g. TPU-only tests in a GPU run); `-rs` lists them.

## Results at a glance

Problem: OLMoE-like expert up-projection, E = 64, K = N = 2048, bf16 in/out,
f32 accumulation, top-8 uniform routing (M = 8 x tokens). Percent of the
roofline built from the ceilings measured on the same GPU (RTX 3090: 73.9
TFLOP/s, 776 GB/s; RTX 5090: 222.7 TFLOP/s, 1470 GB/s). Full tables:
[`results/summary_sm86.md`](results/summary_sm86.md),
[`results/summary_sm120.md`](results/summary_sm120.md).

| tokens (M) | GPU | v1 | v2 | v3 | v4 (fused bias+SiLU) | `ragged_dot` | per-expert `jnp.dot` |
|---|---|---|---|---|---|---|---|
| 1 (8) | 3090 | 49% | 48% | 47% | 48% | 12% | 42% |
| 16 (128) | 3090 | 59% | 95% | 95% | 96% | 43% | 61% |
| 512 (4096) | 3090 | 17% | 58% | 63% | 63% | 2% | 41% |
| 4096 (32768) | 3090 | 12% | 70% | 74% | 73% | 2% | 61% |
| 1 (8) | 5090 | 82% | 78% | 36% | 34% | 11% | 49% |
| 16 (128) | 5090 | 80% | 99% | 90% | 99% | 63% | 75% |
| 512 (4096) | 5090 | 65% | 95% | 89% | 86% | 3% | 40% |
| 4096 (32768) | 5090 | 16% | 63% | 66% | 64% | skipped (8 GiB operand) | 45% |

The 1-token rows on the 5090 are not interpretable as version differences:
their spreads are 0.2-0.4 and Nsight Compute times the v2 and v3 kernels
identically there (42.4 vs 42.3 us, `results/ncu_pipeline_sm120.txt`).
Values slightly above 100% mean the kernel streamed weights a little faster
than the best bandwidth probe; the probes are not a hard upper bound.

![climb sm86](results/figures/climb_sm86.png)
![climb sm120](results/figures/climb_sm120.png)

Roofline plots: [`roofline_sm86.png`](results/figures/roofline_sm86.png),
[`roofline_sm120.png`](results/figures/roofline_sm120.png); routing skew:
[`skew_sm86.png`](results/figures/skew_sm86.png),
[`skew_sm120.png`](results/figures/skew_sm120.png); pipelining ablation:
[`stages_sm86.png`](results/figures/stages_sm86.png),
[`stages_sm120.png`](results/figures/stages_sm120.png).

What the measurements say (ratios are time ratios from the same run; "n.s."
= within the measurement spread):

1. **v1 -> v2 is the large step.** The compact schedule plus tensor-core
   sized tiles: 3.4-5.6x at 512-4096 tokens on the 3090 and 1.5-3.9x on the
   5090; no significant difference at 1 token, where every version just
   streams the active experts' weights.
2. **v2 -> v3 (software pipelining) is small once tiles are tuned.**
   1.05-1.12x at >= 256 tokens on the 3090, mostly n.s. on the 5090. Nsight
   Compute shows the mechanism: `num_stages=3` turns the loads into LDGSTS
   (`cp.async`, 0 -> 4.03M instructions at 512 tokens) but halves achieved
   occupancy (31-33% -> 16-17% warps active), so latency hiding moves from
   warp parallelism to the async ring. Pipelining pays off for
   low-occupancy tiles: 8-warp 128x128x32 gains 1.23-1.48x on the 3090
   (`results/sweep_stages_sm86.json`) and is still slower than the tuned tile.
3. **v4 fusion saves the epilogue's HBM round trip, which is small next to
   the weight traffic here.** bias+SiLU: 1.05x (5090, significant) / 1.05x
   (3090, n.s.) at 4096 tokens; bias+SiLU+int8 quantization: 1.11x / 1.05x
   at 4096 tokens; n.s. at decode sizes.
4. **`jax.lax.ragged_dot` on XLA:GPU is a dense masked computation over all
   experts** (`tools/ragged_dot_hlo.py`): it streams all 64 experts' weights
   at decode and does E times the FLOPs at prefill. v3 is 1.4-4.3x faster at
   <= 16 tokens and 26-47x at >= 512 tokens; at 4096 tokens XLA would
   materialize an 8 GiB `[M, E*K]` operand.
5. **Per-expert `jnp.dot` with static sizes** (one cuBLAS GEMM per expert,
   recompiled per routing): v3 is 1.2-1.9x faster on the 3090 from 4 tokens
   up and 1.2-2.2x on the 5090 from 16 tokens up. With **few large experts**
   (E = 8, K = 4096, N = 14336, top-2) the picture flips at prefill:
   per-expert cuBLAS is 1.18x (3090) / 1.11x (5090) faster than v3 at 4096
   tokens, and `ragged_dot` ties v3 at 16 tokens (all 8 experts active, both
   stream the same weights) while still losing 5.3-5.5x at 4096 tokens.
6. **XLA boundary.** In the MoE block the clean variants have no redundant
   copy/transpose/pad around the two Pallas calls. Storing weights in torch
   layout and `swapaxes`-ing them costs 1056 MiB of extra HBM traffic per
   call (+26% block time on the 3090, +31% on the 5090); padding
   d_ff = 1408 to a multiple of 256 costs 384 MiB (+9% / +11%). Reading the
   torch-layout weights in place (`transpose_rhs=True`) is not significantly
   slower than the clean layout.

Other measured facts that shaped the code: building the visit schedule with
`jnp.searchsorted` (an XLA while loop) cost 64-93 us per call on the 5090
and 107-112 us on the 3090, versus 15-17 / 31-34 us for the compare-and-count
version that ships (`results/schedule_overhead_*.json`); and static tiles
chosen from M/E are a poor fit when one expert receives all rows of a
decode-size batch (one-hot routing at M = 512: 22% of roofline on both GPUs,
`results/sweep_skew_*.json`).

## What each version changes

| version | GPU (Pallas -> Triton) | TPU (Pallas -> Mosaic) |
|---|---|---|
| [v1](kernels/v1_naive_gmm.py) | expert-major dense grid `(E+1, cdiv(M,tm), cdiv(N,tn))`, programs outside the expert's rows exit; tiles start at the group's first row; 32x32x32 tiles, `num_stages=1` | same grid; synchronous `pltpu.sync_copy` of a `16 x K` row block and a `K x 128` weight block; read-modify-write of output tiles shared by two experts |
| [v2](kernels/v2_vectorized_tile.py) | compact (group, m-tile) visit list built on device ([`make_schedule`](kernels/common.py)); empty experts get no visit; tiles aligned to the global m grid; tile table from autotuning ([`tiling.py`](kernels/tiling.py)); L2 rasterization; still `num_stages=1` | same schedule via scalar prefetch (SMEM); K-tiled synchronous DMAs; output tile kept in VMEM across the visits of one m-tile and written once |
| [v3](kernels/v3_pipelined_prefetch.py) | identical kernel body, `num_stages > 1`: Triton's pipeliner turns the K loop into an S-deep `cp.async` ring (LDGSTS 0 -> 4.03M instructions at 512 tokens, Nsight Compute on sm_120, `results/ncu_pipeline_sm120.txt`) | `pltpu.emit_pipeline` over the K loop with `pl.Buffered(2)` (double) or `pl.Buffered(3)` (triple buffering); asynchronous output write-back through the outer BlockSpec |
| [v4](kernels/v4_fused_epilogue.py) | bias + activation (ReLU/SiLU/GELU-tanh) + optional int8 1x128 block quantization applied to the f32 accumulator before the store | same epilogue in VMEM; int8 mode uses a full-width N tile so the `[M, N/128]` scale block is a legal Mosaic block |

All versions support non-aligned M/K/N (masked loads/stores on GPU,
zero-padding in the TPU wrapper), empty experts, unrouted tail rows (exact
zeros, same contract as `ragged_dot`) and, on GPU, weights stored
`[E, N, K]` (`transpose_rhs=True`, no XLA transpose).

## Reproducing

```bash
pip install -r requirements.txt

# numerical oracle (picks the GPU automatically if present)
pytest profiling/oracle_test.py
pytest profiling/oracle_test.py --backends=triton_interpret,tpu_interpret,tpu_export   # CPU only

# all GPU measurements for one GPU (ceilings, sweeps, boundary check);
# MPL_BASELINE_PROCS = number of idle foreign processes that always sit on the GPU
CUDA_VISIBLE_DEVICES=0 MPL_BASELINE_PROCS=0 tools/run_gpu_suites.sh sm86 12
python profiling/plot_roofline.py --tag sm86 --baseline-procs 0     # figures + results/summary_sm86.md

# extras
NCU=/path/to/ncu profiling/ncu_pipeline_evidence.sh sm120          # LDGSTS evidence for v2 -> v3
python tools/check_dot_merger.py                                    # harness artifact (see RFC section 2)
python tools/ragged_dot_hlo.py                                      # how XLA lowers ragged_dot here
PYTHONPATH=<dir containing absl-py> python tools/probe_mosaic_gpu.py --out results/mosaic_gpu_probe_sm86.json
```

The TPU interpret runs need no flags: `kernels.run_tpu_interpret` traces the
kernel under an abstract TPU mesh (`TPU v5 lite`, needed for Mosaic's tiling
rules) and runs it on the CPU.

## Layout

```
kernels/          common.py (schedule, epilogue math, fp64 oracle), tiling.py,
                  runtime.py (backends, TPU interpret/export), v1..v4
integration/      transformer_block.py (MoE block + 5 boundary variants),
                  check_xla_boundary.py/.sh (optimized-HLO checker)
profiling/        oracle_test.py, peak_bench.py, sweep_roofline.py,
                  plot_roofline.py, schedule_overhead.py, bench_util.py,
                  ncu_pipeline_evidence.sh + ncu_workload.py
tools/            run_gpu_suites.sh, probe_mosaic_gpu.py, check_dot_merger.py,
                  ragged_dot_hlo.py
results/          raw JSON per suite and GPU, summary_<gpu>.md, figures/
docs/             rfc_mosaic_pipeline.md
```

## Measurement method (short version; details in the RFC, section 2)

* Ceilings are measured on the same GPU: best median of dense bf16 GEMMs
  through XLA/cuBLAS and best of four streaming kernels, three rounds each.
* "% of roofline" = `max(FLOPs / peak_flops, compulsory_bytes / peak_bw) / t`,
  compulsory bytes = routed lhs rows + weights of the *active* experts + output.
* One jitted step times P independent calls (no dispatch overhead, no L2-hot
  activations); >= 0.3 s warm-up and >= 1 s of timed repetitions per row;
  median and spread = (p90 - p10) / median; ratios inside the spread are
  reported as not significant ("n.s.").
* A 1 Hz monitor records foreign compute processes on the GPU during every
  row; rows are retried until clean. The RTX 5090 is shared with other
  workloads, and a first set of 5090 measurements taken while another
  benchmark ran was discarded.
* The sweeps disable XLA's dot-merger pass, which otherwise merges the
  per-expert and ragged-dot baselines *across* the pooled calls and made them
  look faster than one real call can be (`results/dot_merger_check_sm86.txt`).

## Limitations

* No TPU: TPU kernels are correct in interpret mode and lower to Mosaic, but
  they have never been compiled by libtpu or timed. TPU tile sizes are
  untuned defaults.
* GPU path = deprecated Pallas Triton backend; Mosaic GPU needs sm_90a/sm_100a.
* Tile sizes are chosen statically from M/E. Under extreme routing skew at
  decode sizes (one expert gets all rows) that choice is poor; see the RFC.
  The tile table was frozen before the final sweeps; the final monitored
  autotune on the 5090 ranks its prefill entry 8% behind the best candidate
  (`kernels/tiling.py` docstring), so 5090 prefill numbers are slightly
  pessimistic for v2-v4.
* Nsight Compute counters were only available on the RTX 5090 (the 3090
  host restricts profiling to admins: `ERR_NVGPUCTRPERM`).
