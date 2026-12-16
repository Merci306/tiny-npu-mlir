//===- NpuDialect.cpp - tiny NPU dialect ------------------------*- C++ -*-===//
#include "npu/NpuOps.h"

#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::npu;

#include "npu/NpuOpsDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "npu/NpuOpsTypes.cpp.inc"

#define GET_OP_CLASSES
#include "npu/NpuOps.cpp.inc"

void NpuDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "npu/NpuOpsTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "npu/NpuOps.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

bool mlir::npu::isSram(MemRefType type) {
  auto space = llvm::dyn_cast_or_null<IntegerAttr>(type.getMemorySpace());
  return space && space.getInt() == kSramMemorySpace;
}

std::optional<int64_t> mlir::npu::getStaticByteSize(MemRefType type) {
  if (!type.hasStaticShape())
    return std::nullopt;
  unsigned bits = type.getElementTypeBitWidth();
  return (type.getNumElements() * static_cast<int64_t>(bits) + 7) / 8;
}

//===----------------------------------------------------------------------===//
// Verifiers
//===----------------------------------------------------------------------===//

LogicalResult DmaStartOp::verify() {
  auto src = llvm::cast<MemRefType>(getSrc().getType());
  auto dst = llvm::cast<MemRefType>(getDst().getType());
  if (isSram(src) == isSram(dst))
    return emitOpError("exactly one of source and destination must be in SRAM "
                       "(memory space ")
           << kSramMemorySpace << ")";
  if (src.getElementType() != dst.getElementType())
    return emitOpError("element types differ: ")
           << src.getElementType() << " vs " << dst.getElementType();
  if (src.getRank() != dst.getRank())
    return emitOpError("rank mismatch: ")
           << src.getRank() << " vs " << dst.getRank();
  for (auto [i, s, d] : llvm::enumerate(src.getShape(), dst.getShape()))
    if (!ShapedType::isDynamic(s) && !ShapedType::isDynamic(d) && s != d)
      return emitOpError("dimension ") << i << " differs: " << s << " vs " << d;
  return success();
}

LogicalResult MatmulOp::verify() {
  auto a = getLhs().getType().getShape();
  auto b = getRhs().getType().getShape();
  auto c = getAcc().getType().getShape();
  auto mismatch = [](int64_t x, int64_t y) {
    return !ShapedType::isDynamic(x) && !ShapedType::isDynamic(y) && x != y;
  };
  if (mismatch(a[1], b[0]))
    return emitOpError("contraction dims differ: lhs K=") << a[1] << ", rhs K=" << b[0];
  if (mismatch(a[0], c[0]) || mismatch(b[1], c[1]))
    return emitOpError("acc shape must be [M, N] = [")
           << a[0] << ", " << b[1] << "], got [" << c[0] << ", " << c[1] << "]";
  return success();
}

LogicalResult EwiseOp::verify() {
  auto maps = getIndexingMapsArray();
  size_t nIn = getInputs().size(), nOut = getOutputs().size();
  if (nOut == 0)
    return emitOpError("needs at least one output");
  if (maps.size() != nIn + nOut)
    return emitOpError("expected ") << nIn + nOut << " indexing maps, got "
                                    << maps.size();
  auto outType = llvm::cast<MemRefType>(getOutputs()[0].getType());
  unsigned rank = outType.getRank();
  for (Value out : getOutputs())
    if (llvm::cast<MemRefType>(out.getType()).getShape() != outType.getShape())
      return emitOpError("all outputs must have the same shape");

  for (auto [i, map] : llvm::enumerate(maps)) {
    if (map.getNumDims() != rank || map.getNumSymbols() != 0)
      return emitOpError("map #") << i << " must have " << rank
                                  << " dims and no symbols";
    Value operand = i < nIn ? getInputs()[i] : getOutputs()[i - nIn];
    auto type = llvm::cast<MemRefType>(operand.getType());
    if (i >= nIn && !map.isIdentity())
      return emitOpError("output map #") << i << " must be the identity";
    if (!map.isProjectedPermutation())
      return emitOpError("map #") << i << " must be a projected permutation";
    if (map.getNumResults() != type.getRank())
      return emitOpError("map #") << i << " has " << map.getNumResults()
                                  << " results for an operand of rank "
                                  << type.getRank();
    for (auto [r, expr] : llvm::enumerate(map.getResults())) {
      unsigned d = llvm::cast<AffineDimExpr>(expr).getPosition();
      int64_t want = outType.getDimSize(d), have = type.getDimSize(r);
      if (!ShapedType::isDynamic(want) && !ShapedType::isDynamic(have) &&
          want != have)
        return emitOpError("operand #")
               << i << " dim " << r << " is " << have << " but the iteration "
               << "space has " << want;
    }
  }

  Block &body = getBody().front();
  if (body.getNumArguments() != nIn + nOut)
    return emitOpError("body must take ") << nIn + nOut << " scalars";
  for (auto [i, arg] : llvm::enumerate(body.getArguments())) {
    Value operand = i < nIn ? getInputs()[i] : getOutputs()[i - nIn];
    Type elem = llvm::cast<MemRefType>(operand.getType()).getElementType();
    if (arg.getType() != elem)
      return emitOpError("body argument #") << i << " has type " << arg.getType()
                                            << ", expected " << elem;
  }
  auto yield = llvm::dyn_cast<YieldOp>(body.getTerminator());
  if (!yield || yield.getValues().size() != nOut)
    return emitOpError("body must end in npu.yield of ") << nOut << " values";
  for (auto [i, v] : llvm::enumerate(yield.getValues())) {
    Type elem = llvm::cast<MemRefType>(getOutputs()[i].getType()).getElementType();
    if (v.getType() != elem)
      return emitOpError("yielded value #") << i << " has type " << v.getType()
                                            << ", expected " << elem;
  }
  return success();
}

LogicalResult SramViewOp::verify() {
  if (getOffsetAttr().getInt() < 0)
    return emitOpError("offset must be non-negative");
  auto type = getResult().getType();
  if (!type.hasStaticShape() || !type.getLayout().isIdentity())
    return emitOpError("result must be a statically shaped, identity-layout memref");
  return success();
}
