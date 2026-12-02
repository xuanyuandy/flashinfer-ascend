"""Reviewed A5 quant_flash_mla (C4A16 + C8A8) capabilities and wheel target."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec
from tests.inventory import ReviewedKernel


KERNELS = tuple(
    ReviewedKernel(
        "ascendc/attention/quant_flash_mla/native/Ascend950",
        CapabilitySpec(
            op="attention.quant_flash_mla",
            soc_models=("Ascend950",),
            dtypes=("bfloat16", "uint8", "float8_e4m3fn", "float32", "int32", "int8", "none"),
            cases=tuple(CapabilityCase(
                name=("a5_mla_c4a16" if mode == 2 else "a5_mla_c8a8") + ("_lse" if lse else "_no_lse"),
                compute_dtypes=("bfloat16",) if mode == 2 else ("float8_e4m3fn",),
                accumulator_dtypes=("float32",), attention_variants=("mla",),
                kv_cache_types=("paged",), causal_values=(False, True),
                auxiliary_outputs=("softmax_lse",) if lse else (),
            ) for mode in (2, 1) for lse in (False, True)),
        ),
        backend="ascendc", native_recipe=("quant_flash_mla", "native"),
    ),
)