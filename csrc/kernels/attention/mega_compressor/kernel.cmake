# MegaCompressor arch22 build options.
function(flashinfer_configure_host target)
  if(TARGET ${target})
    target_compile_options(${target} PRIVATE -Wno-deprecated-declarations)
  endif()
endfunction()

function(flashinfer_configure_kernel target)
  flashinfer_kernel_compile_options(${target}
    --cce-auto-sync=off -Wno-deprecated-declarations
    -mllvm -cce-aicore-hoist-movemask=false)
endfunction()
