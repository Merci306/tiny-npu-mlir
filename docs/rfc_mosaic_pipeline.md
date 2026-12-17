# RFC: MoE grouped GEMM in Pallas, from naive blocking to a fused, pipelined kernel

| | |
|---|---|
| Status | Implemented and measured on RTX 3090 (sm_86) and RTX 5090 (sm_120); TPU path verified in TPU interpret mode and by Mosaic lowering only |
| Scope | `kernels/` v1-v4, `integration/`, `profiling/` in this repository |
| Data | every number below comes from a file in `results/`; the command that produced it is stored inside the file (`"command"`) or listed in the appendix |

## 1. Problem

An MoE expert layer multiplies the routed token rows (sorted by expert) by
that expert's weights:

`out[m, :] = lhs[m, :] @ W[g(m)]`, `lhs: [M, K]`, `W: [E, K, N]`,
`group_sizes: [E]` (dynamic), rows past `sum(group_sizes)` produce zeros.

This is the contract of `jax.lax.ragged_dot`. The workload studied here is
an OLMoE-like up-projection: E = 64 experts, K = N = 2048, bf16 inputs and
outputs, f32 accumulation, top-8 routing, so `M = 8 x tokens`, from one
token (decode, M = 8) to 4096 tokens (prefill, M = 32768).

Two properties make this operator hard for a compiler:

1. **Dynamic shapes per group.** The group sizes are data. A static tiling
   either over-provisions (pads every expert to a capacity) or must be
   driven by run-time metadata.
2. **The regime flips with M.** At decode every active expert's weights are
   read for a handful of rows: arithmetic intensity is ~M / E_active FLOP per
   weight byte and the operator is a weight stream. At prefill each expert
   gets hundreds of rows and it is a compute-bound GEMM.

## 2. Measuring "% of peak"

* **Ceilings are measured, not taken from a spec sheet**
  (`profiling/peak_bench.py`, three rounds per GPU, best round used):
  compute = best median of dense bf16 GEMMs through XLA -> cuBLAS
  (4096^3 ... 16384x8192x8192); bandwidth = best median of four streaming
  kernels (XLA `x+1`, XLA `sum`, Pallas streaming read, Pallas streaming
  copy) over 1 GiB buffers.
* **Compulsory traffic** of one call: routed lhs rows + the weights of every
  *active* expert + the output, all read/written once.
* **% of roofline** = `max(FLOPs / peak_flops, bytes / peak_bw) / time`.
  Near the ridge point this is optimistic for the kernel (it assumes compute
  and memory overlap perfectly), so mid-range percentages read low.
* **Timing** (`profiling/bench_util.py`): one jitted step runs the operator on
  P distinct inputs (P = 8 / 4 / 2 by size), so dispatch is amortized and
  activations are not L2-hot; >= 0.3 s of warm-up after compilation, then
  >= 20 repetitions and >= 1 s of timed steps; median and spread =
  (p90 - p10) / median are reported. A ratio is called significant only if it differs from 1 by more than the larger spread.
* **Contention.** Every timed row waits until no foreign compute process is
  on the GPU and runs under a 1 Hz `nvidia-smi` monitor; a row that saw one
  is retried (`bench_util.measure_quiet`). The RTX 5090 is shared (two idle
  notebook processes hold memory and are the declared baseline; another
  agent's benchmark ran on it during a first attempt, whose rows were all
  discarded). In the final data no row on either GPU saw a foreign process.
* **Harness artifact found and removed.** With P calls in one executable,
  XLA's dot-merger pass merged the per-expert baseline's dots that share a
  weight matrix *across* calls (63 dots instead of 119 for P = 2,
  `tools/check_dot_merger.py`), which made that baseline look faster than its
  own compulsory traffic allows. All sweeps run with
  `--xla_disable_hlo_passes=dot-merger`. The same pass had also merged the
  pooled calls of `ragged_dot` at decode sizes (where XLA lowers it to a
  batched dot that shares the weight operand): with the pass disabled, one
  `ragged_dot` call at M = 8 costs 703 us on the RTX 3090 (final sweep)
  instead of the 107 us an earlier, merged run had reported.
* **Short measurements.** Decode-size steps last well under a millisecond,
  so a fixed 20 repetitions is only tens of milliseconds of GPU time right
  after a compile pause; the harness therefore warms up for >= 0.3 s and
  times >= 1 s per row. That did not remove the variation at decode sizes:
  those rows are still the noisiest (spreads up to ~0.9 on the RTX 5090, whose
  clocks and co-tenants are not under our control), absolute decode
  latencies moved by up to ~40 % between runs on the same GPU, and on the
  5090 even same-run ratios at 1-4 tokens moved between runs (v3/v2 at 1
  token: 0.99x n.s. in one run, 0.47x in the final one) while Nsight Compute
  times both kernels equally. Decode-size ratios on the 5090 are therefore
  not claimed; elsewhere only ratios outside the spread are claimed.
* **Thermals.** GPU 3 of the 3090 host reaches ~87 C under sustained load
  (SM clock ~1875 MHz of 2100). The three ceiling rounds differ by up to
  20 %; the best round is used as the ceiling, which makes "% of roofline"
  conservative for rows measured while the card was hotter.

## 3. Design

### 3.1 The schedule (v2+)

`make_schedule(group_sizes, M, tm)` (`kernels/common.py`) runs on device
inside the jitted op and produces, for a grid of
`max_visits = cdiv(M, tm) + E` steps:

* `offsets[E + 2]`: row offsets of the E experts plus a synthetic **tail
  group** that owns the unrouted rows `[sum(group_sizes), M)`, so every output
  row is written exactly once and unrouted rows become exact zeros without a
  separate memset;
* `group_ids[v]`, `m_tile_ids[v]`: the (group, m-tile) pair of visit `v`,
  ordered by group then m-tile; empty groups get no visit; visits past
  `num_visits` are padding and exit immediately.

A tile shared by two experts is visited once per expert; each visit stores
only its own rows (masked stores on GPU; a VMEM-resident output tile merged
across consecutive visits on TPU). The visits of one m-tile are consecutive,
which is what lets the TPU kernels keep the output block in VMEM between
them (Pallas output revisiting).

The first implementation used `jnp.searchsorted`, whose default method is an
XLA while loop: building the schedule cost 64-93 us per call on the RTX 5090
and 107-112 us on the RTX 3090, against 15-17 / 31-34 us for a
compare-and-count fusion (`results/schedule_overhead_*.json`) -- comparable
to a whole decode-size GEMM. The shipped version is the compare-and-count
one; with it, precomputing the schedule outside the op is no longer
significantly faster in the main sweep (column "v3 (schedule precomputed)").

### 3.2 GPU kernel (Pallas -> Triton)

One program per (visit, n-tile), 1-D grid with grouped rasterization
(`group_m = 8` visits per raster group) for L2 reuse; the K loop is a
static-trip-count `fori_loop` (lowered to `scf.for`, which is what Triton's
pipeliner can rewrite). Loads are masked only where the static shape needs
it (M, K or N not a tile multiple), so aligned problems carry no mask cost.
Two Pallas-Triton specifics shaped the kernel: scalar prefetch is not
implemented in the Triton backend (the schedule is passed as ordinary int32
operands and read with scalar loads), and a `fori_loop` with a dynamic trip
count failed to verify in Triton (`scf.for` with mixed bound types), so empty
work is skipped with `pl.when` instead.

v3 changes only `num_stages`. Nsight Compute on the RTX 5090 confirms what
the knob does to the generated code (`results/ncu_pipeline_sm120.txt`): with
`num_stages = 1` the kernel issues plain global loads and no LDGSTS, with
`num_stages >= 2` the loads become LDGSTS (`cp.async`) into a multi-stage
shared-memory ring.

### 3.3 TPU kernel (Pallas -> Mosaic)

The outer `pallas_call` iterates `(n-tile, visit)` with the schedule in SMEM
(`PrefetchScalarGridSpec`); lhs/rhs stay in HBM (`memory_space=pl.ANY`).

* v1/v2 copy blocks with `pltpu.sync_copy` (DMA start + wait): the MXU idles
  during every copy.
* v3/v4 run the K loop as `pltpu.emit_pipeline` with BlockSpecs whose index
  maps close over the visit's m-tile and expert id, `pl.Buffered(2)` or
  `pl.Buffered(3)`; the f32 accumulator is VMEM scratch; the output block is
  an outer BlockSpec indexed by the schedule, written back asynchronously
  when the m-tile changes.

Correctness was checked in TPU interpret mode with the race detector on,
`dma_execution_mode="on_wait"` (a DMA only lands when its semaphore is
waited on, so a misplaced wait shows up as stale data) and NaN-initialized
scratch. All four versions also export for the TPU platform (Pallas -> Mosaic
lowering succeeds); nothing beyond that was verified.

### 3.4 Fused epilogue (v4)

`y = act(acc + bias[g])`, then either a cast to the output dtype or int8
1x128 block quantization (`scale = max|y| / 127` per row and 128 columns,
`q = clip(floor(y / scale + 0.5))`; `round` has no Pallas-Triton lowering, so
the reference uses the same half-up rounding). The epilogue works on the f32
accumulator, so it skips the intermediate bf16 rounding of the unfused XLA
path, which rounds the GEMM output to bf16 before the epilogue.

### 3.5 Boundary contract

The Pallas-Triton custom call demands dense row-major operands. Anything
else XLA must materialize before the call. The kernels therefore accept the
layouts models actually store: non-aligned M/K/N (no wrapper padding),
`[E, N, K]` weights (`transpose_rhs`), a precomputed schedule shared by the
two GMMs of an MoE MLP. `integration/check_xla_boundary.py` scans the
optimized HLO around every Pallas custom call and fails if a pure
data-movement op (copy/transpose/pad/slice/concatenate, or a fusion made only
of them) produces an operand or consumes a result.

## 4. Evolution log: what each step bought, and where the bottleneck went

Ceilings: RTX 3090 73.9 TFLOP/s / 776 GB/s, RTX 5090 222.7 TFLOP/s /
1470 GB/s (ridge points at ~95 and ~151 FLOP/byte). Tables:
`results/summary_sm86.md`, `results/summary_sm120.md`.

| step | decode (1-16 tokens) | ridge (256-1024 tokens) | prefill (4096 tokens) |
|---|---|---|---|
| v1 | 49-64% (3090), 73-93% (5090): tiny 32-wide tiles give many CTAs, enough to stream weights | 12-31% (3090): every expert walks all `cdiv(M, 32)` m-tiles; 32x32x32 tiles re-read operands | 12% / 16%: launch + re-read bound |
| v2 | = v1 at 1 token; up to 95-99% at 16 tokens | 2.5-4.1x over v1 (3090), 1.3-1.6x (5090) | 5.6x (3090), 3.9x (5090) over v1 |
| v3 | n.s. vs v2 on the 3090; erratic on the 5090 (0.47-1.61x, while ncu times the two kernels equally) | 1.06-1.12x over v2 on the 3090, n.s. on the 5090 | 1.06x (3090), 1.04x (5090) over v2 |
| v4 | n.s. vs v3 + XLA epilogue | n.s. to 1.10x | bias+SiLU 1.05x (n.s. on the 3090), + int8 1.05-1.11x |

* **v1 -> v2.** The visit schedule removes the expert-major grid (most of
  v1's `(E + 1) x cdiv(M, tm) x n_tiles` programs exit immediately, and the
  useful ones use 32x32x32 tiles). After v2 the kernel is weight-bandwidth
  bound at decode (90-99% of the measured bandwidth at 8-32 tokens) and
  reaches 70-74% (3090) / 63-66% (5090) of the cuBLAS ceiling at prefill.
* **The ridge.** Near the ridge point (512-1024 tokens on the 3090,
  1024-2048 on the 5090) all versions dip to ~50-65% of roofline
  because compulsory weight streaming and MMA work are of similar size and
  `max(compute, memory)` assumes they overlap perfectly; a kernel whose
  CTAs alternate between the two phases lands near 50% exactly at the ridge.
  This is the regime where a better schedule (weight-stationary
  rasterization, so that a CTA's weight tile is reused across more m-tiles
  while other CTAs compute) would pay off; v2-v4 do not address it.
* **v2 -> v3.** Nsight Compute (`results/ncu_pipeline_sm120.txt`) shows
  `num_stages = 3` replaces the plain global loads by LDGSTS and halves
  achieved occupancy (shared memory now limits residency to 2 CTAs/SM
  instead of 4). The tuned tiles already hide latency through occupancy, so
  the kernel time moves by at most 3% (ncu, fixed clocks); for 8-warp
  128x128 tiles, whose register use limits residency to 1-2 CTAs per SM
  (ncu, sm_120), pipelining is worth 1.23-1.48x on the 3090. On the 5090 the pipelining ablation is noisy in both directions
  (`results/sweep_stages_sm120.json`); no consistent effect.
* **v3 -> v4.** The fused epilogue removes one write + read (+ int8 write)
  of the `[M, N]` output. Here the weights dominate the traffic (512 MiB vs
  M x 2048 x 2 bytes), so the saving is at most ~10% and only visible at
  prefill. The same fusion matters more when N is large relative to E x K.

## 5. The baselines, and why they lose here

**`jax.lax.ragged_dot`.** XLA:GPU lowers it to a dense masked computation over
all experts (`results/ragged_dot_hlo_*.txt`): at M = 8 a batched dot over the
expert dimension, at M = 4096 one `[M, E*K] x [E*K, N]` GEMM. Consequences,
both measured: at decode it streams the weights of all 64 experts even when 8
are active (flat ~390 us on the 5090 up to 8 tokens and ~705 us on the
3090 up to 4 tokens), and at prefill it does 64x the FLOPs at nearly the cuBLAS ceiling
(3090, 4096 tokens: 235 ms, i.e. ~75 TFLOP/s of mostly zeros). Its masked
operand is `M x E x K x 2` bytes: 8 GiB at 4096 tokens, skipped on the
5090. v3 is 1.4-4.3x faster at <= 16 tokens and 26-47x at >= 512 tokens.
With E = 8 (`sweep_e8`) the penalty shrinks to what E/E_active and E predict:
a near-tie at 16 tokens (1.01-1.08x: all experts active, same bytes),
5.3-5.5x at 4096 tokens.

**Per-expert `jnp.dot` (static routing).** One cuBLAS GEMM per non-empty
expert, specialized to the group sizes at trace time; it is a lower bound
for "what XLA does with perfect routing knowledge" except that real routing
is dynamic (this needs a recompile per routing pattern or padding to a
capacity). With 64 small experts it pays one launch and one partial tile per
expert: v3 is 1.2-1.9x (3090) / 1.2-2.2x (5090) faster. With 8 large experts
it wins at prefill (1.18x / 1.11x faster than v3 at 4096 tokens), and under
one-hot decode-size routing (M = 512 rows on one expert) it is 1.4-1.5x faster
than v3, whose `tm = 16` decode tile is wrong for that distribution.

**Dense GEMM with the same FLOPs** (one weight matrix) reaches 86-89% of
the ceiling at 4096 tokens; v3 reaches 66-74%. That gap is the Triton
kernel versus cuBLAS on the same GPU, not the grouping.

## 6. Decision boundaries (measured for bf16, K = N = 2048 unless stated)

| situation | choose | evidence |
|---|---|---|
| dynamic routing, many experts (E = 64), any batch | hand-written Pallas grouped GEMM (v3/v4) | 1.2-2.2x over per-expert dots, 1.4-47x over `ragged_dot` |
| `ragged_dot` | only if E is small and nearly all experts are active at decode, or for correctness reference | ties v3 at E = 8 / 16 tokens; 26-47x slower at prefill with E = 64 and memory `M*E*K*2` bytes |
| few large experts (E = 8), prefill, routing known/padded | per-expert cuBLAS GEMMs | 1.11-1.18x faster than v3 at 4096 tokens |
| bias / activation / quantization after the GEMM | fuse into the kernel epilogue when output bytes are a non-trivial share of traffic (prefill, large N); otherwise let XLA fuse the elementwise tail | n.s. at decode, up to 1.10x near the ridge, 1.05-1.11x at 4096 tokens |
| software pipelining depth | 2-4 stages only for low-occupancy tiles (8 warps, large tiles); tuned 4-warp tiles do not need it | 1.23-1.48x vs n.s. (`sweep_stages_*`) |
| extreme skew at decode sizes | dispatch on the run-time max group size (e.g. `lax.cond` between a decode and a prefill tile config), or a per-expert path | one-hot M = 512: v3 at 22% of roofline, per-expert 1.4-1.5x faster |
| integrating the kernel | keep weights in the layout the kernel reads (`transpose_rhs` for torch layout), never pad in the wrapper, share the schedule between the two GMMs; gate with `check_xla_boundary.sh` | swapaxes: +1056 MiB/call, +26-31% block time; pad: +384 MiB/call, +9-11% |

Thresholds outside the measured shapes (other K/N, fp8, other GPUs) are not
claimed.

## 7. Risks, gaps and next steps

* **No TPU measurement.** The TPU kernels are interpret-mode correct (with
  the race detector) and lower to Mosaic; Mosaic's own passes and the real
  DMA/MXU overlap were never exercised. First step on a TPU: run
  `profiling/oracle_test.py` with a `tpu` backend, then time v2 vs v3 there;
  `emit_pipeline` is where TPU pipelining is explicit, unlike Triton.
* **Deprecated GPU backend.** Pallas Triton is deprecated in JAX 0.12.1;
  Mosaic GPU needs sm_90a/sm_100a (probe results above). A Hopper/Blackwell
  datacenter port would replace v3's implicit `num_stages` with explicit TMA +
  mbarrier pipelining.
* **Decode-size noise.** Op-level timings at 1-4 tokens have spreads of
  0.1-0.9 and moved by up to ~40% between runs; ncu kernel times are the
  reliable signal there.
* **Tile table.** It was frozen before the final sweeps; the final monitored
  autotune on the 5090 ranks its prefill entry 8% behind 64x128x64 / 4 warps
  / 1 stage, so 5090 prefill results for v2-v4 are slightly pessimistic.
* **Static tiling under skew**, the **ridge-point dip**, and an **in-kernel
  schedule** (computing the visit list inside the kernel from `group_sizes`,
  removing the 15-34 us of metadata kernels per call at decode) are the
  three next optimizations, in that order of expected value.

## Appendix: files and commands

| file | produced by |
|---|---|
| `results/peak_<gpu>_r{1,2,3}.json` | `python profiling/peak_bench.py --out ...` (x3) |
| `results/oracle_{cpu,sm86,sm120}.txt` | `pytest profiling/oracle_test.py --backends=...` (see `tools/run_gpu_suites.sh`) |
| `results/sweep_{main,skew,stages,quant}_<gpu>.json` | `XLA_FLAGS=--xla_disable_hlo_passes=dot-merger python profiling/sweep_roofline.py --suite ...` |
| `results/sweep_e8_<gpu>.json` | `STEPS=e8 tools/run_gpu_suites.sh <gpu>` |
| `results/autotune_<gpu>.json` | `python profiling/sweep_roofline.py --suite autotune ...` (sm86 run before the contention monitor existed; its rows were checked by before/after snapshots only) |
| `results/schedule_overhead_<gpu>.json` | `python profiling/schedule_overhead.py --out ...` |
| `results/boundary_<gpu>.{json,txt}` | `integration/check_xla_boundary.sh --time --out ...` |
| `results/ncu_pipeline_<gpu>.txt` | `NCU=... profiling/ncu_pipeline_evidence.sh <gpu>` (sm86: no counter permission) |
| `results/mosaic_gpu_probe_<gpu>.json` | `python tools/probe_mosaic_gpu.py --out ...` |
| `results/dot_merger_check_sm86.txt` | `tools/check_dot_merger.py` with and without the flag |
| `results/ragged_dot_hlo_<gpu>.txt` | `python tools/ragged_dot_hlo.py` |
| `results/summary_<gpu>.md`, `results/figures/*` | `python profiling/plot_roofline.py --tag sm120 --baseline-procs 2 --tag sm86 --baseline-procs 0` |
