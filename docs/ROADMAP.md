# Roadmap

Each milestone ends with something runnable and a number that was measured,
not assumed.

## M1 - dialect and SRAM planner (done)

* `npu` dialect in ODS with verifiers; `npu-opt` driver; lit/FileCheck suite.
* `-npu-plan-sram`: live ranges over structured control flow and async DMA,
  greedy-by-size best-fit placement, peak vs. live-max report, capacity and
  DMA-race diagnostics. Tests are mutation-checked.

## M2 - Linalg to npu (done)

* `linalg.matmul` -> M/N/K tiles, ping/pong double-buffered K loop,
  on-chip zero init when C is zero-filled.
* All-parallel `linalg.generic` / `linalg.fill` -> row-tiled `npu.ewise`,
  loop-invariant operands (per-channel scales) hoisted out of the loop.
* Not done: column tiling of wide elementwise ops; tile-size choice inside
  the compiler (the sweep script picks tiles today).

## M3 - simulator (done)

* `npu-sim` executes the planned IR directly (no separate ISA dump), with
  real data, DMA/MAC/vector timing, energy counters, deferred DMA completion
  and a byte-exact race detector.
* Not done: a flat instruction-stream format for a hardware team; multiple
  DMA engines; SRAM port contention.

## M4 - bisection (done), front end and rematerialization (not done)

* Differential bisector with local / global / float-model checks, linear and
  bisection modes, fault injection in the compiler. Validated on a real
  Qwen3-0.6B layer; it also caught a real bug in the simulator.
* Not done: StableHLO -> Linalg front end (JAX/PyTorch export);
  rematerialization or spilling when the plan exceeds SRAM.

## M5 - design-space exploration (first pass done)

* SRAM size x precision x tokens on the Qwen3-0.6B MLP: see docs/dse.md.
* Not done: leakage, hot-weight residency across tokens, MoE blocks, FP4.
