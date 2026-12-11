# The Torch adapter loads the runtime library privately. The gray release does
# not install a C development header into the vendor SDK.
if(NOT IS_DIRECTORY "${CPACK_TEMPORARY_DIRECTORY}")
    message(FATAL_ERROR "Missing CPack staging directory")
endif()
file(GLOB_RECURSE staged_headers
    "${CPACK_TEMPORARY_DIRECTORY}/aclnn_mixed_quant_group_matmul_activation_quant_down.h")
foreach(header IN LISTS staged_headers)
    if(header MATCHES "/op_api/include/")
        file(REMOVE "${header}")
    endif()
endforeach()
