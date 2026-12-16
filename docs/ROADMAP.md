# Roadmap

Each milestone ends with something runnable and a number that was measured,
not assumed.

## M1 - dialect and SRAM planner (done)

* `npu` dialect in ODS with verifiers; `npu-opt` driver; lit/FileCheck suite.
* `-npu-plan-sram`: live ranges over structured control flow and async DMA,
  greedy-by-size best-fit placement, peak vs. live-max report, capacity and
  DMA-race diagnostics.
* Tests are mutation-checked: dropping the DMA-token rule, the loop rule, the
  alignment or the hole search each makes at least one test fail.

## M2 - Linalg to npu

* `linalg.matmul` on tensors -> tile with `TilingInterface` (tile sizes from
  SRAM capacity) -> one-shot bufferize -> `npu.dma_start` / `npu.matmul` on
  SRAM buffers.
* Double buffering: software-pipeline the K loop so the DMA for tile k+1
  overlaps the matmul on tile k; the planner must then see both buffers live.
* Elementwise / requant ops on the vector unit (`npu.ewise`), fused epilogue.

## M3 - instruction stream and simulator

* `npu-translate --emit-isa`: fully static program (loops unrolled, offsets
  resolved) as a flat instruction list.
* `npu-sim` (C++): executes the stream with real data (int8 / fp8 / nvfp4
  semantics), counts cycles (DMA bandwidth + latency, MAC array occupancy,
  overlap through tokens) and energy (pJ per MAC, per SRAM byte, per DRAM
  byte).
* Byte-exact check against a reference for integer paths; ULP / max-abs /
  cosine for float paths.

## M4 - front end, rematerialization, bisection

* StableHLO -> Linalg front end (JAX/PyTorch export) for real model blocks.
* When the plan exceeds SRAM: rematerialize cheap producers or spill to DRAM,
  chosen by a cost model (DMA bytes vs. recompute cycles).
* Differential bisection: run reference and compiled program op by op, find
  the first op whose output diverges, and classify the cause (scale overflow,
  tile edge, DMA race).

## M5 - design-space exploration

* Sweep SRAM size x weight bit width x MAC array size on Llama / Qwen / MoE
  blocks; report latency, DRAM traffic and energy per token.
* Write-up in the style of an architecture trade-off report.
