# CPack runs this after staging the vendor tree and before creating the installer.
list(APPEND CPACK_PRE_BUILD_SCRIPTS "${CMAKE_CURRENT_LIST_DIR}/torch_runtime_package.cmake")

function(flashinfer_configure_kernel target)
    flashinfer_kernel_compile_options(${target}
            -O3
            -g
            -std=c++17
            --cce-auto-sync=off
            --cce-simd-vf-fusion=true
            -Xclang -fcce-vf-vl=256
            -DENABLE_MOVVP
            -DPERF_API_NORM
            -mllvm -cce-aicore-function-stack-size=0x4000
            -mllvm -cce-aicore-addr-transform=true
            -mllvm -cce-aicore-or-combine=false
            -mllvm -instcombine-code-sinking=false
            -mllvm -cce-aicore-jump-expand=true
            -mllvm -cce-aicore-mask-opt=false
            -mllvm -cce-aicore-dcci-before-kernel-end=false
            -mllvm -cce-aicore-dcci-insert-for-scalar=false
            -mllvm -api-deps-filter
            -Wno-deprecated-declarations
            -Werror)
endfunction()
# Use the checked L2 entry point for both the standalone package and FlashInfer.
# The generated submission adapter still provides the Torch tensor/stream bridge.
set(mixed_quant_api_dir "${CMAKE_CURRENT_LIST_DIR}/op_api")
function(flashinfer_configure_host target)
    if(target STREQUAL "cust_opapi")
        get_target_property(api_sources ${target} SOURCES)
        list(FILTER api_sources INCLUDE REGEX "/aclnn_mixed_quant_group_matmul_activation_quant_down[.]cpp$")
        list(LENGTH api_sources generated_count)
        if(NOT generated_count EQUAL 1)
            message(FATAL_ERROR "Expected one generated ACLNN size implementation")
        endif()
        set_property(SOURCE ${api_sources} APPEND PROPERTY COMPILE_DEFINITIONS
            "aclnnMixedQuantGroupMatmulActivationQuantDownGetWorkspaceSize=MixedQuantGeneratedGetWorkspaceSize")
        target_sources(${target} PRIVATE
            "${mixed_quant_api_dir}/aclnn_mixed_quant_group_matmul_activation_quant_down.cpp")
        target_include_directories(${target} PRIVATE
            "${mixed_quant_api_dir}" "$ENV{ASCEND_HOME_PATH}/include/aclnn"
            "$ENV{ASCEND_HOME_PATH}/include/aclnnop" "$ENV{ASCEND_HOME_PATH}/include/op_common")
        target_link_libraries(${target} PRIVATE nnopbase)
    endif()
endfunction()
