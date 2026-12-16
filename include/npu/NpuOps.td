//===- NpuOps.td - tiny NPU dialect ------------------------*- tablegen -*-===//
//
// The `npu` dialect models a small accelerator with
//   * off-chip DRAM            -> memref memory space 0 (default)
//   * a small on-chip SRAM     -> memref memory space 1
//   * an async DMA engine      -> npu.dma_start / npu.wait
//   * a MAC array              -> npu.matmul (operands must live in SRAM)
//
// SRAM buffers start life as `memref.alloc ... : memref<..., 1>` and are given
// static byte offsets by `-npu-plan-sram`, which rewrites them to
// `npu.sram_view`.
//
//===----------------------------------------------------------------------===//

#ifndef NPU_OPS
#define NPU_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Dialect
//===----------------------------------------------------------------------===//

def Npu_Dialect : Dialect {
  let name = "npu";
  let summary = "A tiny SRAM-constrained NPU";
  let cppNamespace = "::mlir::npu";
  let useDefaultTypePrinterParser = 1;
}

class Npu_Op<string mnemonic, list<Trait> traits = []>
    : Op<Npu_Dialect, mnemonic, traits>;

//===----------------------------------------------------------------------===//
// Types and type constraints
//===----------------------------------------------------------------------===//

def Npu_TokenType : TypeDef<Npu_Dialect, "Token"> {
  let mnemonic = "token";
  let summary = "Completion token of an asynchronous DMA";
}

def Npu_SramMemRef : Type<
    And<[AnyMemRef.predicate,
         CPred<"::mlir::npu::isSram(::llvm::cast<::mlir::MemRefType>($_self))">]>,
    "memref in NPU SRAM (memory space 1)", "::mlir::MemRefType">;

def Npu_SramMemRef2D : Type<
    And<[Npu_SramMemRef.predicate,
         CPred<"::llvm::cast<::mlir::MemRefType>($_self).getRank() == 2">]>,
    "2-D memref in NPU SRAM", "::mlir::MemRefType">;

//===----------------------------------------------------------------------===//
// Ops
//===----------------------------------------------------------------------===//

def Npu_DmaStartOp : Npu_Op<"dma_start"> {
  let summary = "Start an asynchronous copy between DRAM and SRAM";
  let description = [{
    Copies `src` into `dst`. Exactly one of the two must be in SRAM; the
    direction follows from that. The copy is only guaranteed to be complete
    after an `npu.wait` on the returned token, so both buffers stay live until
    that wait (this is what `-npu-plan-sram` uses for liveness).

    ```mlir
    %t = npu.dma_start %a_dram, %a_sram : memref<64x64xi8, strided<[256, 1], offset: ?>>, memref<64x64xi8, 1>
    npu.wait %t
    ```
  }];
  let arguments = (ins Arg<AnyMemRef, "source", [MemRead]>:$src,
                       Arg<AnyMemRef, "destination", [MemWrite]>:$dst);
  let results = (outs Npu_TokenType:$token);
  let assemblyFormat = "$src `,` $dst attr-dict `:` type($src) `,` type($dst)";
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    /// True if this DMA moves data from DRAM into SRAM.
    bool isLoad() { return ::mlir::npu::isSram(getDst().getType()); }
  }];
}

def Npu_WaitOp : Npu_Op<"wait"> {
  let summary = "Block until the given DMAs have completed";
  let arguments = (ins Variadic<Npu_TokenType>:$tokens);
  let assemblyFormat = "$tokens attr-dict";
}

def Npu_MatmulOp : Npu_Op<"matmul"> {
  let summary = "MAC-array matmul on SRAM operands: C (+)= A x B";
  let description = [{
    `acc` = `lhs` [M x K] * `rhs` [K x N]. Without the `accumulate` unit
    attribute `acc` is overwritten, with it the product is added to `acc`.
    All operands must be 2-D SRAM memrefs.
  }];
  let arguments = (ins Arg<Npu_SramMemRef2D, "lhs", [MemRead]>:$lhs,
                       Arg<Npu_SramMemRef2D, "rhs", [MemRead]>:$rhs,
                       Arg<Npu_SramMemRef2D, "acc", [MemRead, MemWrite]>:$acc,
                       UnitAttr:$accumulate);
  let assemblyFormat = [{
    $lhs `,` $rhs `,` $acc (`accumulate` $accumulate^)? attr-dict
    `:` type($lhs) `,` type($rhs) `,` type($acc)
  }];
  let hasVerifier = 1;
}

def Npu_SramViewOp : Npu_Op<"sram_view", [Pure]> {
  let summary = "A buffer placed at a fixed byte offset of the SRAM";
  let description = [{
    Produced by `-npu-plan-sram`; replaces `memref.alloc` in memory space 1.
    Two views may share bytes only if their live ranges do not overlap.
  }];
  let arguments = (ins I64Attr:$offset);
  let results = (outs Npu_SramMemRef:$result);
  let assemblyFormat = "` ` `[` $offset `]` attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def Npu_EwiseOp : Npu_Op<"ewise", [AttrSizedOperandSegments]> {
  let summary = "Vector-unit elementwise op on SRAM tiles";
  let description = [{
    Runs `body` once per point of the output iteration space, like an
    all-parallel `linalg.generic`. Output maps must be identities; input maps
    are projected permutations (so a per-channel scale vector can be
    broadcast). The body gets one scalar per input and per output (the output
    scalar is the current value, as in linalg) and yields one per output.

    ```mlir
    npu.ewise ins(%x : memref<8x64xf32, 1>) outs(%y : memref<8x64xf32, 1>)
        maps [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>] {
    ^bb0(%a: f32, %o: f32):
      %r = arith.mulf %a, %a : f32
      npu.yield %r : f32
    }
    ```
  }];
  let arguments = (ins Arg<Variadic<Npu_SramMemRef>, "inputs", [MemRead]>:$inputs,
                       Arg<Variadic<Npu_SramMemRef>, "outputs", [MemRead, MemWrite]>:$outputs,
                       AffineMapArrayAttr:$indexing_maps);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = [{
    (`ins` `(` $inputs^ `:` type($inputs) `)`)?
    `outs` `(` $outputs `:` type($outputs) `)`
    `maps` $indexing_maps attr-dict-with-keyword $body
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    ::llvm::SmallVector<::mlir::AffineMap> getIndexingMapsArray() {
      return ::llvm::to_vector(
          getIndexingMaps().getAsValueRange<::mlir::AffineMapAttr>());
    }
  }];
}

def Npu_YieldOp : Npu_Op<"yield", [Pure, Terminator, HasParent<"EwiseOp">]> {
  let summary = "Yield the output scalars of an npu.ewise body";
  let arguments = (ins Variadic<AnyType>:$values);
  let assemblyFormat = "attr-dict ($values^ `:` type($values))?";
}

def Npu_ProbeOp : Npu_Op<"probe", [MemoryEffects<[MemWrite]>]> {
  let summary = "Debug tap: the simulator dumps `buffer` under `tag` here";
  let description = [{
    Emitted by the lowering after the code of each source op, on the DRAM
    buffer the op wrote. It does not change program state (it is marked as writing memory only
    so that DCE keeps it); `npu-sim --probes` writes the buffer contents at this point so that a
    differential bisector can compare every op against a reference.
  }];
  let arguments = (ins StrAttr:$tag, Arg<AnyMemRef, "buffer", [MemRead]>:$buffer);
  let assemblyFormat = "$tag `,` $buffer attr-dict `:` type($buffer)";
}

#endif // NPU_OPS
