//===- NpuOps.h - tiny NPU ops ----------------------------------*- C++ -*-===//
#ifndef NPU_NPUOPS_H
#define NPU_NPUOPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "npu/NpuDialect.h"

#define GET_TYPEDEF_CLASSES
#include "npu/NpuOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "npu/NpuOps.h.inc"

#endif // NPU_NPUOPS_H
