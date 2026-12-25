"""Reviewed Ascend950 target for the packed QKV Conv1d update and beta extraction."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec
from tests.inventory import ReviewedKernel

DTYPES = ("bfloat16", "int32", "none")

KERNELS = (
    ReviewedKernel(
        "ascendc/attention/causal_conv1d_update_split_beta/native/Ascend950",
        CapabilitySpec(
            op="attention.causal_conv1d_update_split_beta",
            soc_models=("Ascend950",),
            dtypes=DTYPES,
            physical_layouts=("ND",),
            cases=(
                CapabilityCase(
                    name="causal_conv1d_update_split_beta",
                    dtype_signatures=tuple(
                        ("bfloat16", "bfloat16", "bfloat16", "int32", indices, accepted,
                         "bfloat16", "bfloat16")
                        for indices in ("int32", "none") for accepted in ("int32", "none")
                    ),
                    compute_dtypes=("bfloat16",),
                ),
            ),
        ),
        backend="ascendc",
        native_recipe=("causal_conv1d_update_split_beta", "native"),
    ),
)
