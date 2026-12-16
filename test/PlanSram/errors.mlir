// RUN: npu-opt %s -npu-plan-sram="sram-size=8192" -split-input-file -verify-diagnostics

// Three 4 KiB buffers live at once do not fit an 8 KiB SRAM.
// expected-error @+1 {{SRAM placement needs 12288 bytes but the SRAM has 8192 (live bytes at the worst point: 12288)}}
func.func @overflow(%d: memref<4096xi8>) {
  %x = memref.alloc() : memref<4096xi8, 1>  // expected-note {{live at the worst point: 4096 bytes}}
  %y = memref.alloc() : memref<4096xi8, 1>  // expected-note {{live at the worst point: 4096 bytes}}
  %z = memref.alloc() : memref<4096xi8, 1>  // expected-note {{live at the worst point: 4096 bytes}}
  %t0 = npu.dma_start %d, %x : memref<4096xi8>, memref<4096xi8, 1>
  %t1 = npu.dma_start %d, %y : memref<4096xi8>, memref<4096xi8, 1>
  %t2 = npu.dma_start %d, %z : memref<4096xi8>, memref<4096xi8, 1>
  npu.wait %t0, %t1, %t2
  return
}

// -----

// Prefetch bug: the DMA into a per-iteration buffer is waited on in the next
// iteration, after the buffer's bytes have been handed out again.
func.func @token_escapes_iteration(%d: memref<64xi8>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %s = memref.alloc() : memref<64xi8, 1>
  %t0 = npu.dma_start %d, %s : memref<64xi8>, memref<64xi8, 1>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %t0) -> (!npu.token) {
    npu.wait %t
    %buf = memref.alloc() : memref<64xi8, 1>  // expected-note {{buffer allocated here}}
    %tn = npu.dma_start %d, %buf : memref<64xi8>, memref<64xi8, 1>  // expected-note {{DMA started here}}
    // expected-error @+1 {{DMA token escapes the loop iteration that owns its SRAM buffer}}
    scf.yield %tn : !npu.token
  }
  npu.wait %r
  return
}

// -----

func.func @dynamic(%n: index) {
  // expected-error @+1 {{SRAM buffers must have a static shape and identity layout}}
  %x = memref.alloc(%n) : memref<?xi8, 1>
  return
}
