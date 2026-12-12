"""Explicit Ascend950 admission for the imported Kimi implementation."""
from flashinfer.operators.attention.kimi_quant_sparse_flash_attention.operator import OPERATOR
from flashinfer.operators.author_api import CatlassDslImplementation, DimRange, PythonKernel, Support
from flashinfer.runtime import KernelConstraints
from .runner import KimiQSFARunner

IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/attention/kimi_quant_sparse_flash_attention/Ascend950",
    target_soc="Ascend950",
    support=Support(
        dimensions={"T": DimRange(32, 128), "H": DimRange(6, 96), "Q": DimRange(576, 576),
                    "S": DimRange(128, 128), "N": DimRange(1, 1), "D": DimRange(656, 656),
                    "K": DimRange(2048, 2048), "B": DimRange(1, 64), "W": DimRange(8, 8192),
                    "C": DimRange(2, 65), "P": DimRange(1, 524288)},
        dtypes=("bfloat16", "uint8", "int32"), soc_models=("Ascend950",), physical_layouts=("ND",),
        specializations=(("tensor_contract", ("supported",)),), contiguous=True,
    ),
    constraints=KernelConstraints(dtype_signatures=(("bfloat16", "uint8") + ("int32",) * 5,)),
    source=PythonKernel(file="kernels/qsfa_kimi.py", language="catlass_dsl"), runner_factory=KimiQSFARunner,
)
