// End-to-end through the simulator (inputs are zero-filled; only timing and
// the race detector are checked here, numerics are covered by the Python
// tests). The correct program has no races; dropping the DMA wait in the
// pipelined K loop is caught as stale SRAM reads.
// RUN: npu-opt %s -npu-lower-linalg -npu-plan-sram | npu-sim --fail-on-race | FileCheck %s
// RUN: npu-opt %s -npu-lower-linalg="fault=drop-wait" -npu-plan-sram | not npu-sim --fail-on-race 2>&1 | FileCheck %s --check-prefix=RACE

// CHECK: "dma_count": 18
// CHECK: "macs": 2097152
// CHECK: "race_count": 0
// RACE: DMA race(s) detected
// RACE: npu.matmul reads {{.*}} (data had not arrived: stale read)
func.func @mm(%A: memref<128x256xi8>, %B: memref<256x64xi8>, %C: memref<128x64xi32>) {
  %c0 = arith.constant 0 : i32
  linalg.fill ins(%c0 : i32) outs(%C : memref<128x64xi32>)
  linalg.matmul ins(%A, %B : memref<128x256xi8>, memref<256x64xi8>) outs(%C : memref<128x64xi32>)
  return
}
