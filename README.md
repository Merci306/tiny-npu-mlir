# tiny-npu-mlir

An end-to-end MLIR compiler (C++, upstream MLIR) for a small accelerator whose
defining constraint is a tiny on-chip SRAM in front of DRAM, with a
functional + cycle + energy simulator and a differential bisector that tells a
compiler bug from a numerics problem.

```
DRAM (memref space 0) --async DMA--> SRAM (memref space 1) --> MAC array (npu.matmul)
                                                          \--> vector unit (npu.ewise)
```

```
linalg on DRAM memrefs ──-npu-lower-linalg──> tiled npu ops (DMA + matmul + ewise)
                       ──-npu-plan-sram────> every SRAM byte placed statically
                       ──npu-sim───────────> outputs, per-op probes, cycles, energy, races
                       ──diff_bisector.py──> first wrong op, vs a JAX reference (CPU/GPU/TPU)
```

## Status

| Piece | State |
|---|---|
| `npu` dialect (ODS): `dma_start`/`wait`/`matmul`/`ewise`/`sram_view`/`probe`, `!npu.token` | done, verifier tests |
| `-npu-lower-linalg`: matmul -> M/N/K tiles, ping/pong double-buffered K loop, on-chip zero init; all-parallel `linalg.generic`/`fill` -> row-tiled `npu.ewise`, loop-invariant operands hoisted | done |
| `-npu-plan-sram`: live ranges (loops, async DMA tokens through `scf.for` iter_args, ping/pong `select`) + greedy-by-size best-fit | done, mutation-checked tests |
| `npu-sim`: real data (APFloat element types), DMA/MAC/vector timing, energy, deferred DMA completion, byte-exact race detector | done |
| `bisect/diff_bisector.py`: local / global / float-model comparison per op, linear and bisection modes, fault injection | done |
| `benchmarks/run_dse_sweep.py`: SRAM size x precision x tokens on a real Qwen3 MLP block | done (see results) |
| StableHLO front end, rematerialization, column tiling of wide elementwise ops, leakage in the energy model | not done |

## Where it runs

The compiler and simulator are host C++; the reference used by the bisector
is JAX and runs on whatever backend JAX has.

| | builds | lit | pytest (JAX reference backends) |
|---|---|---|---|
| x86 + RTX 5090 (sm_120), LLVM `80017ba18d8c` with assertions | yes (ninja) | 9/9 | 21/21 (cpu + gpu, incl. a real Qwen3-0.6B layer) |
| x86 + RTX 3090 (sm_86), LLVM 24 release build | yes (make) | 9/9 | 20/20 + 1 skipped (no Qwen weights cached; cpu + gpu) |
| TPU | - | - | not verified: the reference only uses `jax.devices(backend)`, but no TPU was available |

## The SRAM planner (`-npu-plan-sram`)

Every `memref.alloc` in memory space 1 becomes `npu.sram_view [offset]`.

* **Live range** = alloc .. last use. A use inside a nested region counts as
  a use of the enclosing op in the alloc's block (a buffer used in a loop is
  live for the whole loop). Buffers are followed through every op that hands
  back a memref (views, `arith.select` of ping/pong buffers). A buffer given
  to `npu.dma_start` is live until every user of the DMA token, followed
  through `scf.for` iter_args and results (the wait in the next iteration or
  after the loop).
* **Placement**: greedy by size, best fit into holes, 64 B alignment.
* **Reports**: `npu.sram_peak` and `npu.sram_live_max` (a lower bound for
  any placement).
* **Errors**: over capacity (lists what is live at the worst point); a DMA
  token escaping the loop iteration that owns its buffer.

## The simulator (`npu-sim`)

* Interprets the planned IR (scf, arith, math, memref views, npu ops) on real
  bytes; floats of any MLIR float type go through `APFloat`.
* Timing: in-order issue; one DMA engine (bandwidth + latency) running
  asynchronously; the MAC array and vector unit block. Energy counters per
  MAC / vector op / SRAM byte / DRAM byte (defaults from Horowitz, ISSCC 2014,
  45 nm; all parameters in a JSON config).
* **A DMA's data lands at its completion time, not at issue.** A compute op
  that runs before an un-waited DMA finished reads stale bytes, as on real
  hardware, so a missing barrier produces wrong numbers, not just a warning.
* **Race detector**: any access overlapping a DMA that the program has not
  waited on is reported with exact byte ranges (strided views are compared
  row by row, not by bounding box), whether or not the timing happened to be
  benign.

## The differential bisector

For every op the simulator dumps the op's output (`npu.probe`):

* **local**: the NPU output vs the reference op evaluated on the NPU's own
  inputs (same integer / float semantics; integer ops must match bit for
  bit). The first local failure is a compiler bug in that op.
* **global**: vs the reference chain.
* **fp**: vs a float64 model without quantization (cosine). A collapse here
  while every local check passes is a numerics problem, not a compiler bug.

Measured on layer 0 of Qwen3-0.6B (D=1024, F=3072, 16 tokens), reference on
the RTX 5090 (`results/bisect/*.txt`, ~3.5 s each):

| scenario | verdict |
|---|---|
| int8 W8A8, correct compiler | all ops correct; output cosine vs float model 0.99675 |
| f16, correct compiler | all ops correct; cosine 1.00000 |
| `fault=drop-wait` (pipelined K loop skips its wait) | root cause `gate_acc`; 10,896 stale SRAM reads reported |
| `fault=tile-bound` (M loop stops one tile early) | root cause `gate_acc` |
| int8 without clamp, activation scales calibrated 4x too small | compiler correct (all local checks pass); accuracy collapses at `qx` (cosine 0.732) |
| `--mode bisect`, drop-wait | same root cause in 7 simulator runs (one probe each) |

The differential check also found a bug in the simulator itself while this
was being built: `env[result] = env[source]` on an `llvm::DenseMap` can read a
dangling reference when inserting `result` rehashes the map (C++17 evaluates
the right side first). It showed up as one DMA copying 1 byte instead of
1024, only for IR with a particular number of SSA values. The simulator now
also refuses DMAs whose source and destination shapes differ.

## Design-space sweep

`benchmarks/run_dse_sweep.py` compiles and simulates the Qwen3-0.6B MLP block
for every SRAM size x precision x token count; results in `results/dse/`
(see [docs/dse.md](docs/dse.md) for the numbers and what they do and do not
say).

## Companion projects (`projects/`)

Each one is self-contained (its own README, tests, results and history,
merged with `git subtree`) and does not affect this project's build.

| project | what it is | headline (measured, see its README) |
|---|---|---|
| [`projects/xla-gpu-scaled-fusion`](projects/xla-gpu-scaled-fusion) | Block-scaled (MXFP8 / MXFP4) `scaled_dot` in XLA:GPU on sm_86 and sm_120: HLO cases, full IR dumps down to SASS, an fp64 oracle with a-priori error bounds, CUPTI-timed sweeps, an OpenXLA source build, and a C++ patch to `DotStrengthReduction` with a red/green unit test | on the RTX 5090 scaled_dot becomes one Triton kernel using hardware block-scaled MMA (`QMMA.SF` / `OMMA.SF` in SASS); on the RTX 3090 E4M3 has no Triton path and MXFP8 is 2.6x slower than bf16; XLA's scaled-dot autotuning space is hard-coded, and forcing other tile configs gives 1.5x (5090) and 4.7x (3090 MXFP4 decode) |
| [`projects/mosaic-pipeline-lab`](projects/mosaic-pipeline-lab) | MoE grouped GEMM in JAX Pallas, v1 naive -> v2 group-aware tiling -> v3 software pipelining -> v4 fused epilogue, each with a GPU (Pallas Triton) and a TPU (`pltpu.emit_pipeline`) path, oracle tests, roofline sweeps and an RFC | v1 -> v2 is the big step (3.4-5.6x on the RTX 3090 at 512-4096 tokens); pipelining adds only 1.05-1.12x on the 3090 and nothing significant on the 5090 (ncu shows occupancy halving); vs XLA's `ragged_dot`, which XLA:GPU expands into a masked dense compute over all experts, v3 is 26-47x faster at >= 512 tokens. TPU path verified in interpret mode only; Mosaic GPU does not run on sm_86/sm_120 |
| [`projects/xla-dist-overlap`](projects/xla-dist-overlap) | Shardy TP x EP MoE layer in JAX, a static HLO communication-overlap analyzer, link calibration, and a calibrated `LatencyEstimator` patch for XLA's latency hiding scheduler | on 2x RTX 3090 (no P2P), enabling LHS cuts the step from 183.1 to 151.5 ms (median of 3 interleaved runs) and exposed communication from 65.2 to 22.7 ms; the calibrated model predicts exposed time with 2.3 ms mean error vs 9.3 ms for XLA's built-in estimate |

## Build and test

```sh
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DMLIR_DIR=$LLVM_BUILD/lib/cmake/mlir -DLLVM_EXTERNAL_LIT=$LLVM_BUILD/bin/llvm-lit
ninja -C build check-npu                       # lit: dialect, planner, lowering, simulator
pip install "jax[cuda12]" numpy pytest safetensors ml_dtypes matplotlib
NPU_BIN=build/bin python -m pytest python/tests # end to end, every JAX backend found
QWEN_DIR=/path/to/Qwen3-0.6B NPU_BIN=build/bin python -m pytest python/tests  # + real weights
python bisect/diff_bisector.py --dtype int8 --fault drop-wait
```

## Layout

```
include/npu/        NpuOps.td (dialect, types, ops), Passes.td, Sim/Simulator.h
lib/                NpuDialect.cpp (verifiers), PlanSram.cpp, LowerLinalg.cpp, Sim/
tools/npu-opt       mlir-opt style driver
tools/npu-sim       simulator CLI
python/tiny_npu     model generator (linalg MLIR + JAX reference), pipeline driver
bisect/             differential bisector
benchmarks/         design-space sweep
test/               lit + FileCheck (Dialect, PlanSram, Lower, Sim)
python/tests        pytest end to end
results/            measured outputs referenced above
```
