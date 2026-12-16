# tiny-npu-mlir

An end-to-end MLIR compiler (C++, upstream MLIR) for a small accelerator whose
defining constraint is a tiny on-chip SRAM in front of DRAM:

```
DRAM (memref space 0) <--async DMA--> SRAM (memref space 1) --> MAC array / vector unit
```

Goal: take real model blocks (Llama / Qwen / MoE sub-blocks) from
StableHLO/Linalg down to an instruction stream, plan every byte of SRAM
statically, run the result on a cycle + energy simulator, check it numerically
against an FP32 reference, and use that loop for HW/SW design-space
exploration (SRAM size x bit width x energy).

## Status

| Piece | State |
|---|---|
| `npu` dialect (ODS): `dma_start` / `wait` / `matmul` / `sram_view`, `!npu.token` | done, verifiers tested |
| `-npu-plan-sram`: live ranges + greedy-by-size best-fit placement | done, tested (incl. mutation checks) |
| Linalg -> tiled `npu` ops with double-buffered DMA | next |
| Instruction-stream emission + C++ cycle/energy simulator | planned |
| StableHLO front end, rematerialization under SRAM pressure | planned |
| Per-op differential bisection against an FP32 reference | planned |
| Design-space exploration report | planned |

See [docs/ROADMAP.md](docs/ROADMAP.md) for the plan and milestones.

## The SRAM planner

`-npu-plan-sram` turns every `memref.alloc` in SRAM into `npu.sram_view [offset]`.

* **Live range** = alloc .. last use. A use inside a nested region counts as a
  use of the enclosing op in the alloc's block, so a buffer used in a loop is
  live for the whole loop (the next iteration reads it again). A buffer given
  to `npu.dma_start` is live until every user of the DMA token (the `wait`),
  not just until the DMA is issued.
* **Placement**: greedy by size, best-fit into holes between already placed
  buffers whose live ranges overlap; offsets aligned (default 64 B).
* **Reports** on the function: `npu.sram_peak` (bytes the placement uses) and
  `npu.sram_live_max` (max live bytes at any program point, a lower bound for
  any placement).
* **Errors**: over capacity (lists what is live at the worst point); a DMA
  token that escapes the loop iteration owning its buffer (a use-after-reuse
  race that would otherwise be silent).

```mlir
// before
%big  = memref.alloc() : memref<4096xi8, 1>
...
// after -npu-plan-sram
func.func @f(...) attributes {npu.sram_live_max = 5120 : i64, npu.sram_peak = 5120 : i64} {
  %0 = npu.sram_view [0] : memref<4096xi8, 1>
```

## Build

Needs an LLVM/MLIR build tree (tested against upstream `80017ba18d8c`, Oct 2026).

```sh
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DMLIR_DIR=$LLVM_BUILD/lib/cmake/mlir \
  -DLLVM_EXTERNAL_LIT=$LLVM_BUILD/bin/llvm-lit
ninja -C build check-npu
```

## Layout

```
include/npu/   NpuOps.td (dialect, types, ops), Passes.td
lib/           NpuDialect.cpp (verifiers), PlanSram.cpp
tools/npu-opt  mlir-opt style driver
test/          lit + FileCheck tests (Dialect/, PlanSram/)
```
