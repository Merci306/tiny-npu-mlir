add_mlir_dialect(NpuOps npu)
add_mlir_doc(NpuOps NpuOps npu/ -gen-op-doc)

set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc --gen-pass-decls -name Npu)
add_public_tablegen_target(MLIRNpuPassesIncGen)
add_mlir_doc(Passes NpuPasses npu/ -gen-pass-doc)
