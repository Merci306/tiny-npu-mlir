add_mlir_dialect_library(MLIRNpu
  NpuDialect.cpp
  PlanSram.cpp
  LowerLinalg.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/npu

  DEPENDS
  MLIRNpuOpsIncGen
  MLIRNpuPassesIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRLoopLikeInterface
  MLIRSideEffectInterfaces
  MLIRViewLikeInterface
  MLIRPass
)

add_subdirectory(Sim)
