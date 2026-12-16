//===- npu-opt.cpp - tiny NPU optimizer driver ------------------*- C++ -*-===//
#include "mlir/IR/DialectRegistry.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

#include "npu/NpuDialect.h"
#include "npu/Passes.h"

int main(int argc, char **argv) {
  mlir::registerAllPasses();
  mlir::npu::registerNpuPasses();

  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  mlir::registerAllExtensions(registry);
  registry.insert<mlir::npu::NpuDialect>();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "tiny NPU optimizer driver\n", registry));
}
