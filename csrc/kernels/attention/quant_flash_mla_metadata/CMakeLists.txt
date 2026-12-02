# Author-owned options for the quant_flash_mla_metadata AICPU scheduling op.
# Migrated from gqa-c4a4-kernel2 @ mla-c4a16 (mode=2 s2Base=128 load balancing).
# AICPU kernel compile is recipe-driven (csrc/cmake/operator/aicpu); host hook below.
function(flashinfer_configure_host target)
  target_compile_options(${target} PRIVATE -Wno-deprecated-declarations)
  target_include_directories(${target} PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}
    ${CMAKE_CURRENT_LIST_DIR}/../common
    ${CMAKE_CURRENT_LIST_DIR}/../common/include)
endfunction()