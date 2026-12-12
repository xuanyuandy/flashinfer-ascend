"""Reviewed metadata envelope; device execution of this package is not yet validated."""
from flashinfer.runtime import CapabilitySpec, InputSignature
from tests.inventory import ReviewedKernel, shape_ranges

AXES = (("T", "H", "Q"), ("P", "S", "N", "D"), ("T", "K"), ("B", "W"), ("B",), ("C",), ("T",))
BOUNDS = {"T": (32,128), "H": (6,96), "Q": (576,576), "P": (1,524288), "S": (128,128),
          "N": (1,1), "D": (656,656), "K": (2048,2048), "B": (1,64), "W": (8,8192), "C": (2,65)}
KERNELS = (ReviewedKernel(
    "catlass_dsl/attention/kimi_quant_sparse_flash_attention/Ascend950",
    CapabilitySpec(op="catlass_dsl.kimi_quant_sparse_flash_attention", dtypes=("bfloat16", "uint8", "int32"),
        soc_models=("Ascend950",), physical_layouts=("ND",),
        specializations=(("tensor_contract", ("supported",)),), shape_ranges=shape_ranges(AXES, BOUNDS)),
    backend="catlass_dsl", source=("catlass_dsl", "Ascend950"),
    smoke_signature=InputSignature("catlass_dsl.kimi_quant_sparse_flash_attention",
        dtypes=("bfloat16", "uint8") + ("int32",)*5,
        shapes=((32,6,576),(32,128,1,656),(32,2048),(1,32),(1,),(2,),(32,)),
        physical_layouts=("ND",)*7, specializations=(("tensor_contract","supported"),)),
),)
