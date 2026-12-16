configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

set(NPU_TEST_DEPENDS FileCheck count not npu-opt npu-sim)

add_lit_testsuite(check-npu "Running the tiny-npu-mlir regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${NPU_TEST_DEPENDS}
)
