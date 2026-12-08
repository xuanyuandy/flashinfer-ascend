"""Reviewed FP16/BF16 arch22 capability for FiNpuScatterAdd."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec
from tests.inventory import ReviewedKernel

DTYPES = ("float16", "bfloat16")
SIGNATURES = tuple(
    (d, d, scale, "int32", "int32", count, d)
    for d in DTYPES for scale in (d, "none") for count in ("int32", "none")
)

KERNELS = tuple(
    ReviewedKernel("ascendc/fused_moe/npu_scatter_add/native/" + soc,
                   CapabilitySpec(op="fused_moe.npu_scatter_add", soc_models=(soc,),
                                  cases=(CapabilityCase(name="npu_scatter_add", dtype_signatures=SIGNATURES,
                                                        compute_dtypes=DTYPES),)),
                   backend="ascendc", native_recipe=("npu_scatter_add", "native"))
    for soc in ("Ascend910B", "Ascend910C")
)
