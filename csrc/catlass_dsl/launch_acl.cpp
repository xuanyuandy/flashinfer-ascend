#include <cstddef>
#include <cstdint>

#include <acl/acl_rt.h>

// TorchNPU ships a different revision of the ACL headers. Compile the CANN
// launch call separately from the translation unit that uses TorchNPU types.
int launch_catlass_dsl(std::uintptr_t function, std::uint32_t blocks, void* stream,
                       void* payload, std::size_t payload_size) {
    return aclrtLaunchKernelWithHostArgs(reinterpret_cast<aclrtFuncHandle>(function),
                                        blocks, stream, nullptr, payload, payload_size,
                                        nullptr, 0);
}
