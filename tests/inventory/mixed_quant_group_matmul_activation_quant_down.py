"""Reviewed BF16 output contract for the Ascend 950 mixed-quantization GMM."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec
from tests.inventory import ReviewedKernel, shape_ranges

NAME = "mixed_quant_group_matmul_activation_quant_down"
AXES = (
    ("M", "K"),
    ("GW",),
    ("GA",),
    ("GR", "N"),
    ("DW",),
    ("DA",),
    ("DR", "D"),
    ("M", "KG", "PAIR"),
    ("E",),
    ("WORDS",),
    ("WORDS",),
    ("M", "D"),
)
BOUNDS = {name: (1, 2**63 - 1) for axes in AXES for name in axes}
BOUNDS["PAIR"] = (2, 2)
SIGNATURE = (
    "float8_e4m3fn",
    "uint8",
    "uint8",
    "uint8",
    "uint8",
    "uint8",
    "uint8",
    "float8_e8m0fnu",
    "int64",
    "uint32",
    "uint32",
    "bfloat16",
)
KERNELS = (
    ReviewedKernel(
        f"ascendc/gemm/{NAME}/native/Ascend950",
        CapabilitySpec(
            op="gemm." + NAME,
            soc_models=("Ascend950",),
            shape_ranges=tuple(
                r for r in shape_ranges(AXES, BOUNDS) if r.name not in ("GA", "DA")
            ),
            cases=(
                CapabilityCase(
                    name="mixed_w2_w4",
                    dtype_signatures=tuple(
                        tuple(
                            "none" if i in absent else d
                            for i, d in enumerate(SIGNATURE)
                        )
                        for absent in ((), (5,), (2, 5))
                    ),
                    compute_dtypes=("float8_e4m3fn",),
                    accumulator_dtypes=("float32",),
                ),
            ),
        ),
        backend="ascendc",
        native_recipe=(NAME, "native"),
    ),
)
