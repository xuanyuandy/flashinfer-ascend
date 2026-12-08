"""Ascend910B CSA backed by native CANN sparse flash attention."""

from flashinfer.operators.attention.smla_csa.operator import DTYPE_SIGNATURES, OPERATOR
from flashinfer.operators.author_api import CANNImplementation, Support
from flashinfer.runtime import CapabilityCase, KernelConstraints

from .runner import run


IMPLEMENTATION = CANNImplementation(
    operator=OPERATOR,
    kernel_id="cann/attention/smla_csa/Ascend910B",
    support=Support(
        dtypes=("bfloat16", "int32", "float32", "none"),
        soc_models=("Ascend910B",),
        specializations=(("tensor_contract", ("supported",)),),
        cases=tuple(CapabilityCase(
            name="bf16_causal_lse" if lse else "bf16_causal",
            compute_dtypes=("bfloat16",),
            accumulator_dtypes=("float32",),
            causal_values=(True,),
            auxiliary_outputs=("softmax_lse",) if lse else (),
        ) for lse in (False, True)),
        contiguous=True,
    ),
    constraints=KernelConstraints(dtype_signatures=DTYPE_SIGNATURES),
    allocates_outputs=True,
    runner=run,
)
