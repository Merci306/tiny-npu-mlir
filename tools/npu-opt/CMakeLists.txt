set(LIBS
  MLIROptLib
  MLIRRegisterAllDialects
  MLIRRegisterAllExtensions
  MLIRRegisterAllPasses
  MLIRNpu
)
add_llvm_executable(npu-opt npu-opt.cpp)
llvm_update_compile_flags(npu-opt)
target_link_libraries(npu-opt PRIVATE ${LIBS})
mlir_check_all_link_libraries(npu-opt)
