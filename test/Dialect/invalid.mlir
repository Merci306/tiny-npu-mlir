// RUN: npu-opt %s -split-input-file -verify-diagnostics

func.func @dma_dram_to_dram(%a: memref<16xi8>, %b: memref<16xi8>) {
  // expected-error @+1 {{exactly one of source and destination must be in SRAM}}
  %t = npu.dma_start %a, %b : memref<16xi8>, memref<16xi8>
  return
}

// -----

func.func @dma_shape(%a: memref<16xi8>, %b: memref<32xi8, 1>) {
  // expected-error @+1 {{dimension 0 differs: 16 vs 32}}
  %t = npu.dma_start %a, %b : memref<16xi8>, memref<32xi8, 1>
  return
}

// -----

func.func @dma_elem(%a: memref<16xi8>, %b: memref<16xi32, 1>) {
  // expected-error @+1 {{element types differ}}
  %t = npu.dma_start %a, %b : memref<16xi8>, memref<16xi32, 1>
  return
}

// -----

func.func @matmul_not_sram(%a: memref<8x8xi8>, %b: memref<8x8xi8, 1>, %c: memref<8x8xi32, 1>) {
  // expected-error @+1 {{must be 2-D memref in NPU SRAM}}
  npu.matmul %a, %b, %c : memref<8x8xi8>, memref<8x8xi8, 1>, memref<8x8xi32, 1>
  return
}

// -----

func.func @matmul_k(%a: memref<8x16xi8, 1>, %b: memref<8x8xi8, 1>, %c: memref<8x8xi32, 1>) {
  // expected-error @+1 {{contraction dims differ: lhs K=16, rhs K=8}}
  npu.matmul %a, %b, %c : memref<8x16xi8, 1>, memref<8x8xi8, 1>, memref<8x8xi32, 1>
  return
}

// -----

func.func @matmul_acc(%a: memref<8x16xi8, 1>, %b: memref<16x4xi8, 1>, %c: memref<8x8xi32, 1>) {
  // expected-error @+1 {{acc shape must be [M, N] = [8, 4], got [8, 8]}}
  npu.matmul %a, %b, %c : memref<8x16xi8, 1>, memref<16x4xi8, 1>, memref<8x8xi32, 1>
  return
}

// -----

func.func @view_layout() {
  // expected-error @+1 {{statically shaped, identity-layout}}
  %v = npu.sram_view [0] : memref<8x8xi8, strided<[16, 1]>, 1>
  return
}
