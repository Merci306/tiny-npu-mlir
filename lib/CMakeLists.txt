add_mlir_dialect_library(MLIRNpu
  NpuDialect.cpp
  PlanSram.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/npu

  DEPENDS
  MLIRNpuOpsIncGen
  MLIRNpuPassesIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRFuncDialect
  MLIRMemRefDialect
  MLIRLoopLikeInterface
  MLIRSideEffectInterfaces
  MLIRViewLikeInterface
  MLIRPass
)
