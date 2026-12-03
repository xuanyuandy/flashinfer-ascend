"""Shared A2/A3 (arch22) Ascend C declaration for attention.mixed_quant_sparse_flash_mla."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.attention.mixed_quant_sparse_flash_mla.operator import (
    CMP_TOPK,
    DEFAULT_SCALE,
    KV_BLOCK_SIZE,
    KV_DTYPES,
    KV_RECORD_BYTES,
    MAX_TABLE_WIDTH,
    METADATA_SIZE,
    NUM_HEADS_Q,
    OPERATOR,
    QK_HEAD_DIM,
    ROPE_HEAD_DIM,
    V_HEAD_DIM,
)
from flashinfer.operators.author_api import Support
from flashinfer.runtime import CapabilityCase
from flashinfer.runtime.targets import ARCH22_SOCS
from .runner import admission, make_runner


def _tensor(name, role, dtype, shape, alternate=(), optional=False):
    return TensorParameter(
        name=name,
        role=role,
        dtype=dtype,
        shape=shape,
        shape_alternatives=alternate,
        optional=optional,
    )


TENSORS = (
    _tensor("q", "input", "bfloat16", ("Tq", NUM_HEADS_Q, QK_HEAD_DIM), (("B", "Sq", NUM_HEADS_Q, QK_HEAD_DIM),)),
    _tensor("ori_kv", "input", "uint8", ("P_ori", KV_BLOCK_SIZE, 1, KV_RECORD_BYTES)),
    _tensor("cmp_kv", "input", "uint8", ("P_cmp", KV_BLOCK_SIZE, 1, KV_RECORD_BYTES)),
    _tensor("ori_block_table", "input", "int32", ("B", "W_ori")),
    _tensor("cmp_block_table", "input", "int32", ("B", "W_cmp")),
    _tensor("cmp_sparse_indices", "input", "int32", ("Tq", 1, CMP_TOPK), (("B", "Sq", 1, CMP_TOPK),)),
    _tensor("seqused_ori_kv", "input", "int32", ("B",)),
    _tensor("seqused_cmp_kv", "input", "int32", ("B",)),
    _tensor("cu_seqlens_q", "input", "int32", ("B1",), optional=True),
    _tensor("seqused_q", "input", "int32", ("B",), optional=True),
    _tensor("sinks", "input", "float32", (NUM_HEADS_Q,), optional=True),
    _tensor("metadata", "input", "int32", (METADATA_SIZE,), optional=True),
    _tensor("attn_out", "output", "bfloat16", ("Tq", NUM_HEADS_Q, V_HEAD_DIM), (("B", "Sq", NUM_HEADS_Q, V_HEAD_DIM),)),
    _tensor("softmax_lse", "output", "float32", (1,), ((1, "Tq", NUM_HEADS_Q), ("B", 1, "Sq", NUM_HEADS_Q))),
)

DTYPE_SIGNATURES = tuple(
    (
        "bfloat16", kv_dtype, kv_dtype, "int32", "int32", "int32", "int32", "int32",
        "int32", "int32", "float32", "int32", "bfloat16", "float32",
    )
    for kv_dtype in KV_DTYPES
)

ATTRIBUTES = (
    AttributeParameter("quant_mode", "int64", 2, 2, 2),
    AttributeParameter("rope_head_dim", "int64", ROPE_HEAD_DIM, ROPE_HEAD_DIM, ROPE_HEAD_DIM),
    AttributeParameter("softmax_scale", "float64", DEFAULT_SCALE, 1e-12, 3.4028234663852886e38),
    AttributeParameter("cmp_ratio", "int64", 1, 1, 1),
    AttributeParameter("ori_mask_mode", "int64", 4, 4, 4),
    AttributeParameter("cmp_mask_mode", "int64", 3, 0, 3),
    AttributeParameter("ori_win_left", "int64", 127, 127, 127),
    AttributeParameter("ori_win_right", "int64", 0, 0, 0),
    AttributeParameter("layout_q", "string", "TND"),
    AttributeParameter("layout_kv", "string", "PA_BBND"),
    AttributeParameter("topk_value_mode", "int64", 1, 1, 1),
    AttributeParameter("return_softmax_lse", "bool", False),
)

DIMENSIONS = (
    ShapeConstraint("Tq", 1, 1048576),
    ShapeConstraint("B", 1, 4096),
    ShapeConstraint("B1", 2, 4097),
    ShapeConstraint("Sq", 1, 1048576),
    ShapeConstraint("P_ori", 1, 1048576),
    ShapeConstraint("P_cmp", 1, 1048576),
    ShapeConstraint("W_ori", 1, MAX_TABLE_WIDTH),
    ShapeConstraint("W_cmp", 1, MAX_TABLE_WIDTH),
)

CAPABILITY_CASES = tuple(
    CapabilityCase(
        name="arch22_qm2_lse" if lse else "arch22_qm2_no_lse",
        compute_dtypes=("bfloat16",),
        accumulator_dtypes=("float32",),
        attention_variants=("mla",),
        kv_cache_types=("paged",),
        causal_values=(False, True),
        sparse_formats=("block_sparse",),
        auxiliary_outputs=("softmax_lse",) if lse else (),
    )
    for lse in (False, True)
)

IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend910B",
    support=Support(
        soc_models=ARCH22_SOCS,
        dtypes=("bfloat16", "uint8", "float8_e4m3fn", "int32", "float32", "none"),
        cases=CAPABILITY_CASES,
    ),
    build=BuildConfig(
        device="op_kernel/mixed_quant_sparse_flash_mla.cpp",
        host=("op_host/mixed_quant_sparse_flash_mla_def.cpp",),
        op_type="FiMixedQuantSparseFlashMla",
        tiling="TilingMixedQuantSparseFlashMla",
        device_entry="fi_mixed_quant_sparse_flash_mla",
        cmake="CMakeLists.txt",
    ),
    binding=NativeBinding(
        tensors=TENSORS,
        dimensions=DIMENSIONS,
        dtype_signatures=DTYPE_SIGNATURES,
        attributes=ATTRIBUTES,
    ),
    runner_factory=make_runner,
    admission=admission,
    workspace_bound=2700 * 1024 * 1024,
)

IMPLEMENTATION = IMPLEMENTATIONS[0]
NATIVE = IMPLEMENTATION.native
