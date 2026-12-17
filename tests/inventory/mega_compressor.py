"""A2/A3 single-kernel MegaCompressor capability and wheel targets."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec
from tests.inventory import ReviewedKernel


KERNELS = tuple(
    ReviewedKernel(
        "ascendc/attention/mega_compressor/native/" + soc,
        CapabilitySpec(
            op="attention.mega_compressor",
            soc_models=(soc,),
            dtypes=("bfloat16", "float16", "float32", "int32", "int8", "none"),
            cases=(CapabilityCase(
                name="ring_bf16",
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",),
            ),),
        ),
        backend="ascendc",
        native_recipe=("mega_compressor", "native"),
    )
    for soc in ("Ascend910B", "Ascend910C")
)
