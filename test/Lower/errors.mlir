// RUN: npu-opt %s -npu-lower-linalg -split-input-file -verify-diagnostics

func.func @reduction(%a: memref<8x8xf32>, %b: memref<8xf32>) {
  // expected-error @+1 {{only all-parallel linalg.generic}}
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]}
      ins(%a : memref<8x8xf32>) outs(%b : memref<8xf32>) {
  ^bb0(%x: f32, %acc: f32):
    %s = arith.addf %x, %acc : f32
    linalg.yield %s : f32
  }
  return
}

// -----

func.func @too_wide(%a: memref<4x100000xf32>, %b: memref<4x100000xf32>) {
  // expected-error @+1 {{one row of this elementwise op needs 800000 bytes of SRAM}}
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
      ins(%a : memref<4x100000xf32>) outs(%b : memref<4x100000xf32>) {
  ^bb0(%x: f32, %o: f32):
    linalg.yield %x : f32
  }
  return
}

