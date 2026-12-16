//===- NpuDialect.h - tiny NPU dialect --------------------------*- C++ -*-===//
#ifndef NPU_NPUDIALECT_H
#define NPU_NPUDIALECT_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"

#include <optional>

namespace mlir::npu {

/// Memory space number of the on-chip SRAM.
constexpr unsigned kSramMemorySpace = 1;

/// True if `type` lives in the NPU SRAM.
bool isSram(MemRefType type);

/// Size in bytes of a statically shaped memref (sub-byte types rounded up).
/// Returns std::nullopt for dynamic shapes.
std::optional<int64_t> getStaticByteSize(MemRefType type);

} // namespace mlir::npu

#include "npu/NpuOpsDialect.h.inc"

#endif // NPU_NPUDIALECT_H
