set(LLVM_LINK_COMPONENTS Support)
add_llvm_executable(npu-sim npu-sim.cpp)
llvm_update_compile_flags(npu-sim)
target_link_libraries(npu-sim PRIVATE
  MLIRNpuSim
  MLIRNpu
  MLIRParser
  MLIRArithDialect
  MLIRFuncDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRSCFDialect
)
mlir_check_all_link_libraries(npu-sim)
