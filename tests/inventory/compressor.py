"""Reviewed A2/A3 Compressor capability and wheel targets."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec
from tests.inventory import ReviewedKernel


KERNELS = tuple(
    ReviewedKernel(
        "ascendc/attention/compressor/native/" + soc,
        CapabilitySpec(
            op="attention.compressor",
            soc_models=(soc,),
            dtypes=("bfloat16", "float16", "float32", "int32", "none"),
            physical_layouts=("ND",),
            specializations=(("tensor_contract", ("supported",)),),
            cases=(CapabilityCase(
                name="arch22_kv_compression",
                compute_dtypes=("bfloat16", "float16"),
                accumulator_dtypes=("float32",),
            ),)
        ),
        backend="ascendc",
        native_recipe=("compressor", "native"),
    )
    for soc in ("Ascend910B", "Ascend910C")
)
