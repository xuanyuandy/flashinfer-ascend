# Author-owned options for the MLA C4A16 quant_flash_mla op package.
# Migrated from gqa-c4a4-kernel2 @ mla-c4a16 (quant_mode=2 A16C4 + FP8 mode=1).
# Source provenance: op_host/op_kernel sub-CMakeLists retained for the standalone
# ops-transformer build; the flashinfer recipe build uses the hooks below.
#
# Capture the operator directory at include time: inside the hook functions
# CMAKE_CURRENT_LIST_DIR would resolve to the *caller's* directory.
set(QFMLA_DIR "${CMAKE_CURRENT_LIST_DIR}")

function(flashinfer_configure_host target)
  target_compile_options(${target} PRIVATE -Wno-deprecated-declarations)
  target_include_directories(${target} PRIVATE
    ${QFMLA_DIR}
    ${QFMLA_DIR}/../common
    ${QFMLA_DIR}/../common/include
    ${QFMLA_DIR}/../common/include/op_kernel
    ${QFMLA_DIR}/torch_extension/common
    ${ASCEND_CANN_PACKAGE_PATH}/include/op_common
    ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include)
  # Host checkers/tiling reference Ops::Base::ToString (op_common/log/log.h),
  # defined in CANN libops_base.so. npu_op_library's TILING/GRAPH link set does
  # not include it, and a bare -lops_base link option is dropped by --as-needed,
  # so link the full path here (correct order, after the objects).
  target_link_libraries(${target} PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libops_base.so)
endfunction()

function(flashinfer_configure_kernel target)
  # CANN kernel libraries are logical handles; all options (including -I)
  # must go through the deferred flashinfer_kernel_compile_options mechanism.
  flashinfer_kernel_compile_options(${target}
    -DENABLE_CV_COMM_VIA_SSBUF=true
    -Wno-macro-redefined
    -Wno-ignored-attributes
    -Wno-unused-value
    -I${QFMLA_DIR}
    -I${QFMLA_DIR}/../common
    -I${QFMLA_DIR}/../common/include
    -I${QFMLA_DIR}/../common/include/op_kernel)
endfunction()