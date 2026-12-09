"""Reviewed arch22 (Ascend910B/Ascend910C) mHC fusion capability and wheel target."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec
from tests.inventory import ReviewedKernel


KERNELS = tuple(
    ReviewedKernel(
        "ascendc/norm/mega_mhc/native/" + soc,
        CapabilitySpec(
            op="norm.mega_mhc",
            soc_models=(soc,),
            dtypes=("bfloat16", "float32"),
            cases=(
                CapabilityCase(
                    name="a2_mega_mhc",
                    compute_dtypes=("bfloat16",),
                    accumulator_dtypes=("float32",),
                ),
            ),
        ),
        backend="ascendc",
        native_recipe=("mega_mhc", "native"),
    )
    for soc in ("Ascend910B", "Ascend910C")
)
