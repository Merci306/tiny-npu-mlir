// RUN: npu-opt %s | npu-opt | FileCheck %s

// CHECK-LABEL: func.func @roundtrip
func.func @roundtrip(%a: memref<64x128xi8>, %b: memref<128x64xi8>, %c: memref<64x64xi32>) {
  %sa = memref.alloc() : memref<64x128xi8, 1>
  %sb = memref.alloc() : memref<128x64xi8, 1>
  // CHECK: npu.sram_view [0] : memref<64x64xi32, 1>
  %sc = npu.sram_view [0] : memref<64x64xi32, 1>
  // CHECK: %[[T0:.*]] = npu.dma_start %{{.*}}, %{{.*}} : memref<64x128xi8>, memref<64x128xi8, 1>
  %t0 = npu.dma_start %a, %sa : memref<64x128xi8>, memref<64x128xi8, 1>
  %t1 = npu.dma_start %b, %sb : memref<128x64xi8>, memref<128x64xi8, 1>
  // CHECK: npu.wait %[[T0]], %{{.*}}
  npu.wait %t0, %t1
  // CHECK: npu.matmul %{{.*}}, %{{.*}}, %{{.*}} accumulate :
  npu.matmul %sa, %sb, %sc accumulate : memref<64x128xi8, 1>, memref<128x64xi8, 1>, memref<64x64xi32, 1>
  %t2 = npu.dma_start %sc, %c : memref<64x64xi32, 1>, memref<64x64xi32>
  npu.wait %t2
  return
}

// Strided SRAM views (e.g. a subview of a larger tile) are valid DMA targets.
// CHECK-LABEL: func.func @strided
func.func @strided(%a: memref<64x256xi8>) {
  %s = memref.alloc() : memref<64x64xi8, 1>
  %c64 = arith.constant 64 : index
  %src = memref.subview %a[0, %c64] [64, 64] [1, 1] : memref<64x256xi8> to memref<64x64xi8, strided<[256, 1], offset: ?>>
  %t = npu.dma_start %src, %s : memref<64x64xi8, strided<[256, 1], offset: ?>>, memref<64x64xi8, 1>
  npu.wait %t
  return
}
