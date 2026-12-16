// RUN: npu-opt %s -npu-lower-linalg -npu-plan-sram | FileCheck %s
// RUN: npu-opt %s -npu-lower-linalg="double-buffer=false" | FileCheck %s --check-prefix=SINGLE

// 128x256 @ 256x64 int8 with 64^3 tiles: 2 M tiles, 1 N tile, 4 K tiles.
// The zero fill becomes an on-chip zero of the accumulator, the K loop is
// ping/pong buffered (3 steady-state iterations + epilogue on buffer 1).
// CHECK-LABEL: func.func @mm
// CHECK-SAME: npu.sram_peak = 32768
// CHECK-NOT: linalg.
// CHECK-DAG: %[[ACC:.*]] = npu.sram_view [0] : memref<64x64xi32, 1>
// CHECK-DAG: %[[A0:.*]] = npu.sram_view [16384] : memref<64x64xi8, 1>
// CHECK-DAG: %[[B0:.*]] = npu.sram_view [20480] : memref<64x64xi8, 1>
// CHECK-DAG: %[[A1:.*]] = npu.sram_view [24576] : memref<64x64xi8, 1>
// CHECK-DAG: %[[B1:.*]] = npu.sram_view [28672] : memref<64x64xi8, 1>
// CHECK: scf.for
// CHECK: npu.ewise outs(%[[ACC]]
// CHECK: npu.dma_start %{{.*}}, %[[A0]]
// CHECK: npu.dma_start %{{.*}}, %[[B0]]
// CHECK: scf.for {{.*}} iter_args
// CHECK:   npu.dma_start
// CHECK:   npu.dma_start
// CHECK:   npu.wait
// CHECK:   npu.matmul {{.*}} accumulate
// CHECK:   scf.yield
// CHECK: npu.wait
// CHECK: npu.matmul %[[A1]], %[[B1]], %[[ACC]] accumulate
// CHECK: npu.dma_start %[[ACC]]
// CHECK: npu.probe "mm0"

// SINGLE-LABEL: func.func @mm
// SINGLE-COUNT-3: memref.alloc() : memref<64x64x{{i32|i8}}, 1>
// SINGLE-NOT: memref.alloc() : memref<64x64xi8, 1>
// SINGLE-NOT: arith.select
func.func @mm(%A: memref<128x256xi8>, %B: memref<256x64xi8>, %C: memref<128x64xi32>) {
  %c0 = arith.constant 0 : i32
  linalg.fill ins(%c0 : i32) outs(%C : memref<128x64xi32>)
  linalg.matmul {npu.name = "mm0"} ins(%A, %B : memref<128x256xi8>, memref<256x64xi8>) outs(%C : memref<128x64xi32>)
  return
}
