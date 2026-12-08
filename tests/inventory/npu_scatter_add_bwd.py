"""Reviewed FP16/BF16 arch22 capability for FiNpuScatterAddBwd."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec
from tests.inventory import ReviewedKernel

DTYPES = ("float16", "bfloat16")
SIGNATURES = tuple((d, d, d, "int32", d, d) for d in DTYPES)

KERNELS = tuple(
    ReviewedKernel("ascendc/fused_moe/npu_scatter_add_bwd/native/" + soc,
                   CapabilitySpec(op="fused_moe.npu_scatter_add_bwd", soc_models=(soc,), physical_layouts=("ND",),
                                  cases=(CapabilityCase(name="npu_scatter_add_bwd", dtype_signatures=SIGNATURES,
                                                        compute_dtypes=DTYPES),)),
                   backend="ascendc", native_recipe=("npu_scatter_add_bwd", "native"))
    for soc in ("Ascend910B", "Ascend910C")
)
