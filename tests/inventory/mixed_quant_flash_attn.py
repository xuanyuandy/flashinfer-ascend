"""Ascend950 package inventory for the mixed quantized flash attention operator."""

from flashinfer.runtime import CapabilitySpec, InputSignature
from tests.inventory import ReviewedKernel

OP = "attention.mixed_quant_flash_attn"
FP4 = "float4_e2m1fn_x2"
DTYPES = (FP4, "float8_e8m0fnu", "bfloat16", "int32", "int8", "float32", "none")
KERNELS = (
    ReviewedKernel(
        "ascendc/attention/mixed_quant_flash_attn/native/Ascend950",
        CapabilitySpec(OP, soc_models=("Ascend950",), dtypes=DTYPES),
        backend="ascendc",
        native_recipe=("mixed_quant_flash_attn", "native"),
        smoke_signature=InputSignature(
            OP,
            dtypes=("bfloat16", FP4, FP4, "bfloat16", "bfloat16", "int32", "int32",
                    "int32", "none", "none", "int32", "bfloat16", "float32"),
            shapes=((3, 4, 128), (1, 2, 128, 64), (1, 2, 128, 64),
                    (1, 2, 128, 4), (1, 2, 128, 4), (1, 1), (2,), (1,), (), (),
                    (1, 8192), (3, 4, 128), (4, 3)),
            physical_layouts=("ND",) * 13,
            specializations=(("attribute.return_softmax_lse", "True"),),
        ),
    ),
)
