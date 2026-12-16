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

#endif // NPU_PASSES
