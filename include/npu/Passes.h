//===- Passes.h - tiny NPU passes -------------------------------*- C++ -*-===//
#ifndef NPU_PASSES_H
#define NPU_PASSES_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"

#include "npu/NpuDialect.h"

namespace mlir::npu {

#define GEN_PASS_DECL
#include "npu/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "npu/Passes.h.inc"

} // namespace mlir::npu

#endif // NPU_PASSES_H
