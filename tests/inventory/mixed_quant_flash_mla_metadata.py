"""Reviewed scope of the MLA C4A16 AICPU schedule operator."""

from flashinfer.runtime import CapabilitySpec, InputSignature
from tests.inventory import ReviewedKernel

OP = "attention.mixed_quant_flash_mla_metadata"
KERNELS = (
    ReviewedKernel(
        "ascendc/attention/mixed_quant_flash_mla_metadata/native/Ascend950",
        CapabilitySpec(OP, soc_models=("Ascend950",), dtypes=("int32", "none")),
        backend="ascendc",
        native_recipe=("mixed_quant_flash_mla_metadata", "native"),
        smoke_signature=InputSignature(
            OP, dtypes=("int32", "int32", "none", "int32"),
            shapes=((1,), (2,), (), (2, 4096)),
            physical_layouts=("ND", "ND", "", "ND"),
        ),
    ),
)