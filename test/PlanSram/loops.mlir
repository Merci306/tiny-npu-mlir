// RUN: npu-opt %s -npu-plan-sram -split-input-file | FileCheck %s

// K-tiled GEMM with ping/pong tile buffers allocated outside the loop.
// Every buffer used inside the loop is live for the whole loop, so the four
// tiles and the accumulator all get distinct bytes.
// CHECK-LABEL: func.func @double_buffer
// CHECK-SAME: npu.sram_live_max = 32768 : i64, npu.sram_peak = 32768 : i64
// CHECK: npu.sram_view [0] : memref<64x64xi32, 1>
// CHECK: npu.sram_view [16384] : memref<64x64xi8, 1>
// CHECK: npu.sram_view [20480] : memref<64x64xi8, 1>
// CHECK: npu.sram_view [24576] : memref<64x64xi8, 1>
// CHECK: npu.sram_view [28672] : memref<64x64xi8, 1>
#strA = strided<[512, 1], offset: ?>
#strB = strided<[64, 1], offset: ?>
func.func @double_buffer(%A: memref<64x512xi8>, %B: memref<512x64xi8>, %C: memref<64x64xi32>) {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c512 = arith.constant 512 : index
  %acc = memref.alloc() : memref<64x64xi32, 1>
  %a0 = memref.alloc() : memref<64x64xi8, 1>
  %a1 = memref.alloc() : memref<64x64xi8, 1>
  %b0 = memref.alloc() : memref<64x64xi8, 1>
  %b1 = memref.alloc() : memref<64x64xi8, 1>
  scf.for %k = %c0 to %c512 step %c128 {
    %k1 = arith.addi %k, %c64 : index
    %as0 = memref.subview %A[0, %k] [64, 64] [1, 1] : memref<64x512xi8> to memref<64x64xi8, #strA>
    %bs0 = memref.subview %B[%k, 0] [64, 64] [1, 1] : memref<512x64xi8> to memref<64x64xi8, #strB>
    %as1 = memref.subview %A[0, %k1] [64, 64] [1, 1] : memref<64x512xi8> to memref<64x64xi8, #strA>
    %bs1 = memref.subview %B[%k1, 0] [64, 64] [1, 1] : memref<512x64xi8> to memref<64x64xi8, #strB>
    %t0 = npu.dma_start %as0, %a0 : memref<64x64xi8, #strA>, memref<64x64xi8, 1>
    %t1 = npu.dma_start %bs0, %b0 : memref<64x64xi8, #strB>, memref<64x64xi8, 1>
    %t2 = npu.dma_start %as1, %a1 : memref<64x64xi8, #strA>, memref<64x64xi8, 1>
    %t3 = npu.dma_start %bs1, %b1 : memref<64x64xi8, #strB>, memref<64x64xi8, 1>
    npu.wait %t0, %t1
    npu.matmul %a0, %b0, %acc accumulate : memref<64x64xi8, 1>, memref<64x64xi8, 1>, memref<64x64xi32, 1>
    npu.wait %t2, %t3
    npu.matmul %a1, %b1, %acc accumulate : memref<64x64xi8, 1>, memref<64x64xi8, 1>, memref<64x64xi32, 1>
  }
  %t = npu.dma_start %acc, %C : memref<64x64xi32, 1>, memref<64x64xi32>
  npu.wait %t
  return
}

// -----

// %keep is allocated before the loop and used after it, so it is live across
// the whole loop. %x and %y are allocated inside the body and are dead by the
// end of the iteration; their lifetimes do not overlap each other, so they
// share bytes (but not with %keep).
// CHECK-LABEL: func.func @per_iteration
// CHECK-SAME: npu.sram_live_max = 8192 : i64, npu.sram_peak = 8192 : i64
// CHECK: npu.sram_view [0] : memref<64x64xi8, 1>
// CHECK: scf.for
// CHECK: npu.sram_view [4096] : memref<64x64xi8, 1>
// CHECK: npu.sram_view [4096] : memref<64x64xi8, 1>
func.func @per_iteration(%A: memref<64x64xi8>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %keep = memref.alloc() : memref<64x64xi8, 1>
  %t = npu.dma_start %A, %keep : memref<64x64xi8>, memref<64x64xi8, 1>
  npu.wait %t
  scf.for %i = %c0 to %n step %c1 {
    %x = memref.alloc() : memref<64x64xi8, 1>
    %tx = npu.dma_start %A, %x : memref<64x64xi8>, memref<64x64xi8, 1>
    npu.wait %tx
    %y = memref.alloc() : memref<64x64xi8, 1>
    %ty = npu.dma_start %A, %y : memref<64x64xi8>, memref<64x64xi8, 1>
    npu.wait %ty
  }
  %t2 = npu.dma_start %keep, %A : memref<64x64xi8, 1>, memref<64x64xi8>
  npu.wait %t2
  return
}

// -----

// Loop-carried liveness: %w is last used early in the body, but the next
// iteration reads it again, so it is live for the whole loop. %tmp, allocated
// later in the body, must not take its bytes (that would overwrite the
// weights after the first iteration).
// CHECK-LABEL: func.func @loop_carried
// CHECK-SAME: npu.sram_peak = 28672 : i64
// CHECK: npu.sram_view [0] : memref<64x64xi32, 1>
// CHECK: scf.for
// CHECK: npu.sram_view [24576] : memref<64x64xi8, 1>
func.func @loop_carried(%W: memref<64x64xi8>, %X: memref<64x64xi8>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %w = memref.alloc() : memref<64x64xi8, 1>
  %x = memref.alloc() : memref<64x64xi8, 1>
  %acc = memref.alloc() : memref<64x64xi32, 1>
  %tw = npu.dma_start %W, %w : memref<64x64xi8>, memref<64x64xi8, 1>
  %tx = npu.dma_start %X, %x : memref<64x64xi8>, memref<64x64xi8, 1>
  npu.wait %tw, %tx
  scf.for %i = %c0 to %n step %c1 {
    npu.matmul %x, %w, %acc accumulate : memref<64x64xi8, 1>, memref<64x64xi8, 1>, memref<64x64xi32, 1>
    %tmp = memref.alloc() : memref<64x64xi8, 1>
    %t = npu.dma_start %X, %tmp : memref<64x64xi8>, memref<64x64xi8, 1>
    npu.wait %t
  }
  return
}
