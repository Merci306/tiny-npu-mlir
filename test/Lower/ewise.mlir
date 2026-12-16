// RUN: npu-opt %s -npu-lower-linalg="ewise-budget=8192" -npu-plan-sram | FileCheck %s

// Dequantize: y[i, j] = float(acc[i, j]) * scale[j]. With an 8 KiB budget
// the 256x64 op is cut into 16-row tiles (16*64*4 * 2 + 64*4 = 8448 > 8192,
// so 8 rows: 8*64*4*2 + 256 = 4352). The per-column scale does not depend on
// the row, so it is loaded once before the loop.
#row = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>
// CHECK-LABEL: func.func @dequant
// CHECK: %[[S:.*]] = npu.sram_view {{.*}} : memref<64xf32, 1>
// CHECK: %[[T:.*]] = npu.dma_start %{{.*}}, %[[S]]
// CHECK-NEXT: npu.wait %[[T]]
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %c8
// CHECK: npu.dma_start {{.*}} memref<8x64xi32, 1>
// CHECK-NOT: npu.dma_start {{.*}} memref<8x64xf32, 1>
// CHECK: npu.ewise ins({{.*}} : memref<8x64xi32, 1>, memref<64xf32, 1>) outs({{.*}} : memref<8x64xf32, 1>)
// CHECK: arith.sitofp
// CHECK: arith.mulf
// CHECK: npu.yield
// CHECK: npu.dma_start {{.*}} : memref<8x64xf32, 1>, memref<8x64xf32, strided<[64, 1], offset: ?>>
// CHECK: npu.probe "dq"
func.func @dequant(%acc: memref<256x64xi32>, %scale: memref<64xf32>, %y: memref<256x64xf32>) {
  linalg.generic {indexing_maps = [#row, #col, #row], iterator_types = ["parallel", "parallel"]}
      ins(%acc, %scale : memref<256x64xi32>, memref<64xf32>) outs(%y : memref<256x64xf32>)
      attrs = {npu.name = "dq"} {
  ^bb0(%a: i32, %s: f32, %o: f32):
    %f = arith.sitofp %a : i32 to f32
    %r = arith.mulf %f, %s : f32
    linalg.yield %r : f32
  }
  return
}
