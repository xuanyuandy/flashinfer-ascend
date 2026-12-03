"""Reviewed arch22 mixed-quant sparse MLA CSA capabilities and wheel targets."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec, InferenceSpec, InputSignature
from tests.inventory import ReviewedKernel

OP = "attention.mixed_quant_sparse_flash_mla"
DTYPES = ("bfloat16", "uint8", "float8_e4m3fn", "int32", "float32", "none")

CASES = tuple(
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

SMOKE_SIGNATURE = InputSignature(
    OP,
    dtypes=(
        "bfloat16", "uint8", "uint8", "int32", "int32", "int32", "int32", "int32",
        "int32", "none", "none", "none", "bfloat16", "float32",
    ),
    shapes=(
        (6, 64, 576), (2, 128, 1, 648), (2, 128, 1, 648), (1, 2), (1, 2),
        (6, 1, 2048), (1,), (1,), (2,), (), (), (), (6, 64, 512), (1, 6, 64),
    ),
    physical_layouts=("ND",) * 14,
    specializations=(
        ("attribute.quant_mode", "2"),
        ("attribute.rope_head_dim", "64"),
        ("attribute.softmax_scale", "0.041666666666666664"),
        ("attribute.cmp_ratio", "1"),
        ("attribute.ori_mask_mode", "4"),
        ("attribute.cmp_mask_mode", "0"),
        ("attribute.ori_win_left", "127"),
        ("attribute.ori_win_right", "0"),
        ("attribute.layout_q", "TND"),
        ("attribute.layout_kv", "PA_BBND"),
        ("attribute.topk_value_mode", "1"),
        ("attribute.return_softmax_lse", "True"),
    ),
    inference=InferenceSpec(
        compute_dtype="bfloat16",
        accumulator_dtype="float32",
        attention_variant="mla",
        sparse_format="block_sparse",
        causal=False,
        kv_cache_type="paged",
        auxiliary_outputs=("softmax_lse",),
    ),
)

KERNELS = tuple(
    ReviewedKernel(
        "ascendc/attention/mixed_quant_sparse_flash_mla/native/" + soc,
        CapabilitySpec(op=OP, soc_models=(soc,), dtypes=DTYPES, cases=CASES),
        backend="ascendc",
        native_recipe=("mixed_quant_sparse_flash_mla", "native"),
        smoke_signature=SMOKE_SIGNATURE,
    )
    for soc in ("Ascend910B", "Ascend910C")
) + (
    ReviewedKernel(
        "reference/attention/mixed_quant_sparse_flash_mla_v1",
        CapabilitySpec(op=OP, cases=CASES),
        backend="reference",
        smoke_signature=SMOKE_SIGNATURE,
    ),
)
