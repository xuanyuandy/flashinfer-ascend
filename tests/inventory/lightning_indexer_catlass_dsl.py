"""Reviewed Ascend950 LightningIndexer dispatch contract."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec, InferenceSpec, InputSignature
from tests.inventory import ReviewedKernel


KERNELS = (
    ReviewedKernel(
        "catlass_dsl/attention/lightning_indexer/Ascend950",
        CapabilitySpec(
            op="attention.lightning_indexer", dtypes=("float16", "bfloat16", "int32"),
            soc_models=("Ascend950",), physical_layouts=("ND",),
            cases=(CapabilityCase(name="dense_causal_topk", compute_dtypes=("float16", "bfloat16"),
                                  accumulator_dtypes=("float32",), causal_values=(True,),
                                  specializations=(("device_sku", ("Ascend950DT",)),
                                                   ("li_sequence_window", ("supported",)))),),
            specializations=(("tensor_contract", ("supported",)),),
        ),
        backend="catlass_dsl", source=("catlass_dsl", "Ascend950"),
        smoke_signature=InputSignature(
            "attention.lightning_indexer", dtypes=("float16",) * 3 + ("int32",),
            inference=InferenceSpec(compute_dtype="float16", accumulator_dtype="float32", causal=True),
            shapes=((8192, 32, 128), (32768, 1, 128), (8192, 32), (8192, 1, 2048)),
            physical_layouts=("ND",) * 4,
            specializations=(("device_sku", "Ascend950DT"), ("li_sequence_window", "supported"),
                             ("tensor_contract", "supported")),
        ),
    ),
)
