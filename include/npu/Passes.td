//===- Passes.td - tiny NPU passes -------------------------*- tablegen -*-===//
#ifndef NPU_PASSES
#define NPU_PASSES

include "mlir/Pass/PassBase.td"

def NpuPlanSram : Pass<"npu-plan-sram", "::mlir::func::FuncOp"> {
  let summary = "Statically place SRAM buffers using live-range analysis";
  let description = [{
    Every `memref.alloc` in SRAM (memory space 1) gets a fixed byte offset and
    is rewritten into `npu.sram_view`; `memref.dealloc` of those buffers is
    dropped.

    Live range of a buffer = from its alloc to the last use, where a use inside
    a nested region counts as a use by the enclosing op in the alloc's block
    (so a buffer used in a loop stays live for the whole loop), and a buffer
    handed to `npu.dma_start` stays live until every user of the DMA token.

    Placement is greedy-by-size best-fit (as in the TFLite arena planner).
    The function gets two attributes:
      * `npu.sram_peak`     bytes actually used by the placement
      * `npu.sram_live_max` max over program points of the live bytes, a lower
                            bound for any placement (peak / live_max is the
                            fragmentation overhead)
    The pass fails if the peak exceeds `sram-size`, listing what is live at
    the worst program point. It also rejects a DMA token that escapes the
    iteration of a buffer allocated inside a loop body (a use-after-free race).
  }];
  let options = [
    Option<"sramSize", "sram-size", "int64_t", /*default=*/"2097152",
           "SRAM capacity in bytes">,
    Option<"alignment", "alignment", "int64_t", /*default=*/"64",
           "Byte alignment of every buffer offset">,
  ];
  let dependentDialects = ["::mlir::npu::NpuDialect"];
}

def NpuLowerLinalg : Pass<"npu-lower-linalg", "::mlir::func::FuncOp"> {
  let summary = "Tile bufferized linalg ops into DMA + MAC/vector-unit code";
  let description = [{
    Input: linalg ops on DRAM memrefs with static shapes (e.g. after
    one-shot bufferization).

    * `linalg.matmul` -> M/N/K tile loops; A/B tiles are DMA'd into SRAM
      (ping/pong double buffered by default: the DMA for K-tile k+1 is in
      flight while the MAC array works on tile k), C is accumulated in SRAM
      and DMA'd back once per (m, n) tile. A `linalg.fill` of zero directly
      before the matmul becomes an on-chip zero-init instead of a C load.
    * all-parallel `linalg.generic` / `linalg.fill` -> row-tiled
      `npu.ewise`; operands whose map does not depend on the tiled dim (e.g.
      a per-channel scale vector) are loaded once, outside the loop.

    Tile sizes are the largest divisors of each dim not above the requested
    size. Every source op is followed by `npu.probe` on the buffer it wrote,
    named after its `npu.name` attribute if present.

    `fault` injects a known compiler bug for testing the bisector:
      * `drop-wait`  : the steady-state matmul loop skips its DMA wait
      * `tile-bound` : the matmul M loop stops one tile early
  }];
  let options = [
    Option<"tileM", "tile-m", "int64_t", /*default=*/"64", "Matmul tile size in M">,
    Option<"tileN", "tile-n", "int64_t", /*default=*/"64", "Matmul tile size in N">,
    Option<"tileK", "tile-k", "int64_t", /*default=*/"64", "Matmul tile size in K">,
    Option<"ewiseBudget", "ewise-budget", "int64_t", /*default=*/"65536",
           "Max SRAM bytes for all operand tiles of one elementwise op">,
    Option<"doubleBuffer", "double-buffer", "bool", /*default=*/"true",
           "Ping/pong buffer the matmul K loop">,
    Option<"fault", "fault", "std::string", /*default=*/"\"\"",
           "Inject a compiler bug: drop-wait | tile-bound">,
  ];
  let dependentDialects = [
    "::mlir::npu::NpuDialect", "::mlir::scf::SCFDialect",
    "::mlir::arith::ArithDialect", "::mlir::memref::MemRefDialect"
  ];
}

#endif // NPU_PASSES
