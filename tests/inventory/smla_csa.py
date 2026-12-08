"""Reviewed limits for CSA on Ascend910B and Ascend950."""

from dataclasses import replace

from flashinfer.runtime import CapabilityCase, CapabilitySpec, InferenceSpec, InputSignature
from tests.inventory import ReviewedKernel


SHAPES = (
    ("B", "S", "H", "D"), ("B", "S", "G", "D"), ("B", "S", "G", "D"),
    ("B", "S", "G", "K"), ("B", "S", "G"), ("B", "S", "H", "R"),
    ("B", "S", "G", "R"), ("B", "S", "G", "R"), ("B", "S", "H", "D"),
)
DIMS = dict(B=1, S=16384, H=64, G=1, D=512, K=2048, R=64)
KERNELS = (
    ReviewedKernel(
        "catlass_dsl/attention/smla_csa/Ascend950",
        CapabilitySpec(
            op="attention.smla_csa",
            dtypes=("bfloat16", "int32", "float32", "none"),
            soc_models=("Ascend950",),
            specializations=(("tensor_contract", ("supported",)),),
            cases=tuple(CapabilityCase(
                name="bf16_causal_lse" if lse else "bf16_causal", compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",), causal_values=(True,),
                auxiliary_outputs=("softmax_lse",) if lse else (),
            ) for lse in (False, True)),
        ),
        backend="catlass_dsl",
        source=("catlass_dsl", "Ascend950"),
        smoke_signature=InputSignature(
            "attention.smla_csa",
            dtypes=("bfloat16",) * 3 + ("int32",) * 2 + ("bfloat16",) * 3 + ("none", "bfloat16", "float32"),
            shapes=tuple(tuple(DIMS[dim] for dim in dims) for dims in SHAPES[:8])
                   + ((), (1, 16384, 64, 512), (0,)),
            specializations=(("tensor_contract", "supported"),),
            inference=InferenceSpec(compute_dtype="bfloat16", accumulator_dtype="float32", causal=True),
        ),
    ),
)

KERNELS += (
    replace(
        KERNELS[0],
        kernel_id="cann/attention/smla_csa/Ascend910B",
        capability=replace(KERNELS[0].capability, soc_models=("Ascend910B",)),
        backend="cann",
        source=None,
    ),
)
