// RUN: npu-opt %s -npu-plan-sram -split-input-file | FileCheck %s

// Two buffers whose live ranges do not overlap share offset 0.
// CHECK-LABEL: func.func @reuse
// CHECK-SAME: npu.sram_live_max = 4096 : i64, npu.sram_peak = 4096 : i64
// CHECK: npu.sram_view [0] : memref<64x64xi8, 1>
// CHECK: npu.sram_view [0] : memref<64x64xi8, 1>
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.dealloc
func.func @reuse(%a: memref<64x64xi8>, %b: memref<64x64xi8>) {
  %s0 = memref.alloc() : memref<64x64xi8, 1>
  %t0 = npu.dma_start %a, %s0 : memref<64x64xi8>, memref<64x64xi8, 1>
  npu.wait %t0
  %t1 = npu.dma_start %s0, %b : memref<64x64xi8, 1>, memref<64x64xi8>
  npu.wait %t1
  memref.dealloc %s0 : memref<64x64xi8, 1>
  %s1 = memref.alloc() : memref<64x64xi8, 1>
  %t2 = npu.dma_start %b, %s1 : memref<64x64xi8>, memref<64x64xi8, 1>
  npu.wait %t2
  %t3 = npu.dma_start %s1, %a : memref<64x64xi8, 1>, memref<64x64xi8>
  npu.wait %t3
  memref.dealloc %s1 : memref<64x64xi8, 1>
  return
}

// -----

// A buffer stays live until the wait on its DMA token, not just the
// dma_start: %s0 is still being written when %s1 is allocated.
// CHECK-LABEL: func.func @async_extends
// CHECK-SAME: npu.sram_peak = 8192 : i64
// CHECK: npu.sram_view [0]
// CHECK: npu.sram_view [4096]
func.func @async_extends(%a: memref<64x64xi8>, %b: memref<64x64xi8>) {
  %s0 = memref.alloc() : memref<64x64xi8, 1>
  %t0 = npu.dma_start %a, %s0 : memref<64x64xi8>, memref<64x64xi8, 1>
  %s1 = memref.alloc() : memref<64x64xi8, 1>
  %t1 = npu.dma_start %b, %s1 : memref<64x64xi8>, memref<64x64xi8, 1>
  npu.wait %t0
  npu.wait %t1
  return
}

// -----

// %small starts after %big is dead and takes its bytes at 0;
// %long overlaps both and is pushed above %big.
// CHECK-LABEL: func.func @dead_reuse
// CHECK-SAME: npu.sram_live_max = 5120 : i64, npu.sram_peak = 5120 : i64
// CHECK: npu.sram_view [0] : memref<4096xi8, 1>
// CHECK: npu.sram_view [4096] : memref<1024xi8, 1>
// CHECK: npu.sram_view [0] : memref<2048xi8, 1>
func.func @dead_reuse(%d4k: memref<4096xi8>, %d1k: memref<1024xi8>, %d2k: memref<2048xi8>) {
  %big = memref.alloc() : memref<4096xi8, 1>
  %long = memref.alloc() : memref<1024xi8, 1>
  %t0 = npu.dma_start %d4k, %big : memref<4096xi8>, memref<4096xi8, 1>
  %t1 = npu.dma_start %d1k, %long : memref<1024xi8>, memref<1024xi8, 1>
  npu.wait %t0, %t1
  %small = memref.alloc() : memref<2048xi8, 1>
  %t2 = npu.dma_start %d2k, %small : memref<2048xi8>, memref<2048xi8, 1>
  npu.wait %t2
  %t3 = npu.dma_start %long, %d1k : memref<1024xi8, 1>, memref<1024xi8>
  npu.wait %t3
  return
}

// -----

// Hole reuse: %c overlaps only %b, which sits at 8192 above the (now dead) %a,
// so %c goes into the hole at 0 instead of on top of %b.
// CHECK-LABEL: func.func @hole
// CHECK-SAME: npu.sram_live_max = 12288 : i64, npu.sram_peak = 12288 : i64
// CHECK: npu.sram_view [0] : memref<8192xi8, 1>
// CHECK: npu.sram_view [8192] : memref<4096xi8, 1>
// CHECK: npu.sram_view [0] : memref<2048xi8, 1>
func.func @hole(%d8: memref<8192xi8>, %d4: memref<4096xi8>, %d2: memref<2048xi8>) {
  %a = memref.alloc() : memref<8192xi8, 1>
  %ta = npu.dma_start %d8, %a : memref<8192xi8>, memref<8192xi8, 1>
  %b = memref.alloc() : memref<4096xi8, 1>
  %tb = npu.dma_start %d4, %b : memref<4096xi8>, memref<4096xi8, 1>
  npu.wait %ta, %tb
  %c = memref.alloc() : memref<2048xi8, 1>
  %tc = npu.dma_start %d2, %c : memref<2048xi8>, memref<2048xi8, 1>
  npu.wait %tc
  %tb2 = npu.dma_start %b, %d4 : memref<4096xi8, 1>, memref<4096xi8>
  npu.wait %tb2
  return
}

// -----

// Offsets are aligned (default 64 bytes): a 100-byte buffer pushes the next
// one to 128.
// CHECK-LABEL: func.func @alignment
// CHECK-SAME: npu.sram_live_max = 200 : i64, npu.sram_peak = 228 : i64
// CHECK: npu.sram_view [0] : memref<100xi8, 1>
// CHECK: npu.sram_view [128] : memref<100xi8, 1>
func.func @alignment(%d: memref<100xi8>) {
  %x = memref.alloc() : memref<100xi8, 1>
  %y = memref.alloc() : memref<100xi8, 1>
  %t0 = npu.dma_start %d, %x : memref<100xi8>, memref<100xi8, 1>
  %t1 = npu.dma_start %d, %y : memref<100xi8>, memref<100xi8, 1>
  npu.wait %t0, %t1
  return
}

// -----

// Sub-byte element types are sized in bits and rounded up to whole bytes.
// CHECK-LABEL: func.func @subbyte
// CHECK-SAME: npu.sram_peak = 2048 : i64
func.func @subbyte(%d: memref<64x64xi4>) {
  %x = memref.alloc() : memref<64x64xi4, 1>
  %t = npu.dma_start %d, %x : memref<64x64xi4>, memref<64x64xi4, 1>
  npu.wait %t
  return
}

// -----

// DRAM allocs are left alone.
// CHECK-LABEL: func.func @dram_untouched
// CHECK: memref.alloc() : memref<64xi8>
func.func @dram_untouched() {
  %x = memref.alloc() : memref<64xi8>
  memref.dealloc %x : memref<64xi8>
  return
}
