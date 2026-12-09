"""Ascend950 CATLASS DSL implementation of dense LightningIndexer."""

from flashinfer.operators.attention.lightning_indexer.operator import OPERATOR
from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.runtime import CapabilityCase, KernelConstraints

from .runner import run


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR, kernel_id="catlass_dsl/attention/lightning_indexer/Ascend950",
    target_soc="Ascend950", source=PythonKernel(language="catlass_dsl"), runner=run,
    support=Support(
        dtypes=("float16", "bfloat16", "int32"), soc_models=("Ascend950",),
        physical_layouts=("ND",), contiguous=True,
        cases=(CapabilityCase(name="dense_causal_topk", compute_dtypes=("float16", "bfloat16"),
                              accumulator_dtypes=("float32",), causal_values=(True,),
                              specializations=(("device_sku", ("Ascend950DT",)),
                                               ("li_sequence_window", ("supported",)))),),
        specializations=(("tensor_contract", ("supported",)),),
    ),
    constraints=KernelConstraints(
        dtype_signatures=tuple((dtype, dtype, dtype, "int32") for dtype in ("float16", "bfloat16"))
    ),
)
