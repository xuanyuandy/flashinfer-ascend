"""Registration and metadata tests for Compressor without device launch."""

from pathlib import Path
from types import SimpleNamespace

from flashinfer.ascendc.attention.compressor.implementation import IMPLEMENTATIONS
from flashinfer.operators.attention.compressor.operator import OPERATOR
from flashinfer.runtime import HardwareSignature, InferenceSpec, InputSignature, dispatch

ROOT = Path(__file__).resolve().parents[2]


def test_native_identity_and_recipe():
    assert tuple(item.native.kernel_id for item in IMPLEMENTATIONS) == (
        "ascendc/attention/compressor/native/Ascend910B",
        "ascendc/attention/compressor/native/Ascend910C",
    )
    prepared = IMPLEMENTATIONS[0].prepare_outputs(ROOT)
    recipe = prepared["recipe"]
    assert recipe.package_op_type == "Compressor"
    assert recipe.device_entry == "compressor"
    assert recipe.host_entry == "aclnnCompressor"
    assert recipe.tiling_host_entry == "TilingCompressor"
    assert recipe.alias_pairs


def test_public_contract_has_three_public_outputs_and_mutation():
    assert OPERATOR.output_names == ("cmp_kv", "softmax_score", "kv")
    declarations = OPERATOR.torch_declarations()
    assert declarations[0].mutates_args == ("state_cache",)
    assert "Tensor(a!) state_cache" in declarations[0].schema


def test_ape_none_dispatch_keeps_absent_slot_out_of_nd_checks():
    def tensor(dtype, shape):
        return SimpleNamespace(dtype=dtype, shape=shape)

    tensors = (
        tensor("bfloat16", (6, 5120)),
        tensor("bfloat16", (512, 5120)),
        tensor("bfloat16", (512, 5120)),
        tensor("float32", (4, 32, 1024)),
        tensor("bfloat16", (512,)),
        None,
        tensor("int32", (1,)),
        tensor("int32", (2,)),
        tensor("int32", (1,)),
        tensor("int32", (1,)),
        tensor("bfloat16", (6, 512)),
        tensor("float32", (4, 32, 1024)),
        tensor("float32", (4, 2, 512)),
        tensor("float32", (4, 2, 512)),
    )
    signature = InputSignature(
        OPERATOR.op,
        dtypes=tuple("none" if value is None else value.dtype for value in tensors),
        shapes=tuple(() if value is None else tuple(value.shape) for value in tensors),
        layouts=("",) * len(tensors),
        physical_layouts=("ND", "ND", "ND", "ND", "ND", "", "ND", "ND", "ND", "ND", "ND", "ND", "ND", "ND"),
        specializations=(("cmp_ratio", "2"), ("coff", "1"), ("cache_mode", "2"), ("grad_enabled", "False"), ("tensor_contract", "supported")),
        inference=InferenceSpec(compute_dtype="bfloat16", accumulator_dtype="float32"),
    )
    decision = dispatch(signature, HardwareSignature("Ascend910B", 24))
    assert decision.kernel_id == "ascendc/attention/compressor/native/Ascend910B"
