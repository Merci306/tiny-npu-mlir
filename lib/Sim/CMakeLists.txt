add_mlir_library(MLIRNpuSim
  Simulator.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/npu/Sim

  DEPENDS
  MLIRNpuOpsIncGen

  LINK_LIBS PUBLIC
  MLIRNpu
  MLIRArithDialect
  MLIRFuncDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRIR
  MLIRSupport
)
