"""Reviewed A5 mixed_quant_flash_mla (C4A16) capabilities and wheel target."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec
from tests.inventory import ReviewedKernel


KERNELS = (
    ReviewedKernel(
        "ascendc/attention/mixed_quant_flash_mla/native/Ascend950",
        CapabilitySpec(
            op="attention.mixed_quant_flash_mla",
            soc_models=("Ascend950",),
            dtypes=("bfloat16", "uint8", "float32", "int32", "int8", "none"),
            cases=tuple(CapabilityCase(
                name="a5_mla_c4a16" + ("_lse" if lse else "_no_lse"),
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",), attention_variants=("mla",),
                kv_cache_types=("paged",), causal_values=(False, True),
                auxiliary_outputs=("softmax_lse",) if lse else (),
            ) for lse in (False, True)),
        ),
        backend="ascendc", native_recipe=("mixed_quant_flash_mla", "native"),
    ),
)