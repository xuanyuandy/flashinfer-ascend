"""Public contract for arch22 MixedQuantSparseFlashMla QM2 (512+64) CSA.

Single-call fused CSA combining an ORI sliding window (SWA 128) and a CMP
sparse TopK (2048) path over planar PA_BBND 648B/token KV pages:
  - First 128 * 640B: nope (512 x FP8 E4M3FN) + rope (64 x BF16)
  - Last  128 * 8B:   scale (8 x FP8 E8M0, groupSize=64, pad=0)
"""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "attention.mixed_quant_sparse_flash_mla"
NUM_HEADS_Q = 64
QK_HEAD_DIM = 576
V_HEAD_DIM = 512
ROPE_HEAD_DIM = 64
KV_BLOCK_SIZE = 128
KV_RECORD_BYTES = 648
CMP_TOPK = 2048
MAX_TABLE_WIDTH = 8192
METADATA_SIZE = 2048
DEFAULT_SCALE = 1.0 / math.sqrt(QK_HEAD_DIM)
KV_DTYPES = ("uint8", "float8_e4m3fn")

INPUT_NAMES = (
    "q", "ori_kv", "cmp_kv", "ori_block_table", "cmp_block_table",
    "cmp_sparse_indices", "seqused_ori_kv", "seqused_cmp_kv",
    "cu_seqlens_q", "seqused_q", "sinks", "metadata",
)
ATTRIBUTE_NAMES = (
    "quant_mode", "rope_head_dim", "softmax_scale", "cmp_ratio",
    "ori_mask_mode", "cmp_mask_mode", "ori_win_left", "ori_win_right",
    "layout_q", "layout_kv", "topk_value_mode", "return_softmax_lse",
)


def _dtype_name(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def infer(arguments, layouts):
    (q, ori_kv, cmp_kv, ori_table, cmp_table, cmp_idx,
     used_ori, used_cmp, cu_q, used_q, sinks, metadata) = (
        arguments[name] for name in INPUT_NAMES
    )
    attrs = {name: arguments[name] for name in ATTRIBUTE_NAMES}

    if attrs["quant_mode"] != 2:
        raise ValueError("quant_mode must be 2 for arch22 FP8 planar CSA")
    if attrs["rope_head_dim"] != ROPE_HEAD_DIM:
        raise ValueError("rope_head_dim must be 64")
    if attrs["cmp_ratio"] != 1:
        raise ValueError("cmp_ratio must be 1")
    if attrs["ori_mask_mode"] != 4 or attrs["ori_win_left"] != 127 or attrs["ori_win_right"] != 0:
        raise ValueError("ORI sliding window requires ori_mask_mode=4, ori_win_left=127, ori_win_right=0")
    if attrs["cmp_mask_mode"] not in (0, 3):
        raise ValueError("cmp_mask_mode must be 0 (decode) or 3 (prefill causal)")
    if attrs["topk_value_mode"] != 1:
        raise ValueError("topk_value_mode must be 1")
    if attrs["layout_q"] not in ("TND", "BSND"):
        raise ValueError("layout_q must be TND or BSND")
    if attrs["layout_kv"] != "PA_BBND":
        raise ValueError("layout_kv must be PA_BBND")
    if type(attrs["return_softmax_lse"]) is not bool:
        raise ValueError("return_softmax_lse must be bool")
    scale = attrs["softmax_scale"]
    if type(scale) not in (float, int) or not math.isfinite(scale) or not 0.0 < scale <= 3.4028234663852886e38:
        raise ValueError("softmax_scale must be positive, finite and representable as float32")

    is_tnd = attrs["layout_q"] == "TND"
    if _dtype_name(q) != "bfloat16":
        raise ValueError("q must have dtype bfloat16")
    if len(q.shape) != (3 if is_tnd else 4) or any(int(d) <= 0 for d in q.shape):
        raise ValueError("q rank or positive extent does not match layout_q")
    if int(q.shape[-2]) != NUM_HEADS_Q or int(q.shape[-1]) != QK_HEAD_DIM:
        raise ValueError("q requires N1=64 and D_q=576 (512 nope + 64 rope)")

    ori_dtype, cmp_dtype = _dtype_name(ori_kv), _dtype_name(cmp_kv)
    if ori_dtype not in KV_DTYPES or cmp_dtype != ori_dtype:
        raise ValueError("ori_kv and cmp_kv must share uint8 or float8_e4m3fn view dtype")
    for name, kv in (("ori_kv", ori_kv), ("cmp_kv", cmp_kv)):
        if (len(kv.shape) != 4 or int(kv.shape[0]) <= 0 or int(kv.shape[1]) != KV_BLOCK_SIZE
                or int(kv.shape[2]) != 1 or int(kv.shape[3]) != KV_RECORD_BYTES):
            raise ValueError(f"{name} requires PA_BBND shape [num_blocks, 128, 1, 648]")

    if is_tnd:
        if cu_q is None or len(cu_q.shape) != 1 or int(cu_q.shape[0]) < 2 or _dtype_name(cu_q) != "int32":
            raise ValueError("TND layout requires int32 cu_seqlens_q [batch + 1]")
        batch = int(cu_q.shape[0]) - 1
        expected_idx_shape = (int(q.shape[0]), 1, CMP_TOPK)
    else:
        if cu_q is not None:
            raise ValueError("BSND layout does not accept cu_seqlens_q")
        batch = int(q.shape[0])
        expected_idx_shape = (int(q.shape[0]), int(q.shape[1]), 1, CMP_TOPK)

    if tuple(cmp_idx.shape) != expected_idx_shape or _dtype_name(cmp_idx) != "int32":
        raise ValueError(f"cmp_sparse_indices must be int32 with shape {expected_idx_shape}")

    for name, table in (("ori_block_table", ori_table), ("cmp_block_table", cmp_table)):
        if (len(table.shape) != 2 or int(table.shape[0]) != batch
                or not 1 <= int(table.shape[1]) <= MAX_TABLE_WIDTH or _dtype_name(table) != "int32"):
            raise ValueError(f"{name} must be int32 [batch, 1..8192]")

    for name, vec in (("seqused_ori_kv", used_ori), ("seqused_cmp_kv", used_cmp)):
        if tuple(vec.shape) != (batch,) or _dtype_name(vec) != "int32":
            raise ValueError(f"{name} must be int32 [batch]")

    if used_q is not None and (tuple(used_q.shape) != (batch,) or _dtype_name(used_q) != "int32"):
        raise ValueError("seqused_q must be int32 [batch]")
    if sinks is not None and (tuple(sinks.shape) != (NUM_HEADS_Q,) or _dtype_name(sinks) != "float32"):
        raise ValueError("sinks must be float32 [64]")
    if metadata is not None and (tuple(metadata.shape) != (METADATA_SIZE,) or _dtype_name(metadata) != "int32"):
        raise ValueError("metadata must be int32 [2048]")

    tensors = tuple(arguments[name] for name in INPUT_NAMES)
    if layouts is not None:
        if any(value != "ND" for value in layouts.values()):
            raise ValueError("MixedQuantSparseFlashMla requires physical ND tensors")
        if any(t is not None and not t.is_contiguous() for t in tensors):
            raise ValueError("MixedQuantSparseFlashMla requires contiguous inputs")

    out_shape = tuple(q.shape[:-1]) + (V_HEAD_DIM,)
    if attrs["return_softmax_lse"]:
        lse_shape = (1, int(q.shape[0]), NUM_HEADS_Q) if is_tnd else (batch, 1, int(q.shape[1]), NUM_HEADS_Q)
    else:
        lse_shape = (0,)

    return Invocation(
        tensors,
        (OutputSpec(out_shape, "bfloat16", q.device), OutputSpec(lse_shape, "float32", q.device)),
        attrs,
        InferenceSpec(
            compute_dtype="bfloat16",
            accumulator_dtype="float32",
            attention_variant="mla",
            sparse_format="block_sparse",
            causal=attrs["cmp_mask_mode"] == 3,
            kv_cache_type="paged",
            auxiliary_outputs=("softmax_lse",) if attrs["return_softmax_lse"] else (),
        ),
    )


OPERATOR = OperatorDefinition(
    name="mixed_quant_sparse_flash_mla",
    domain="attention",
    op=OP,
    schema=(
        "(Tensor q, Tensor ori_kv, Tensor cmp_kv, Tensor ori_block_table, Tensor cmp_block_table, "
        "Tensor cmp_sparse_indices, Tensor seqused_ori_kv, Tensor seqused_cmp_kv, *, "
        "Tensor? cu_seqlens_q=None, Tensor? seqused_q=None, Tensor? sinks=None, Tensor? metadata=None, "
        "int quant_mode=2, int rope_head_dim=64, float softmax_scale=0.041666666666666664, "
        "int cmp_ratio=1, int ori_mask_mode=4, int cmp_mask_mode=3, "
        "int ori_win_left=127, int ori_win_right=0, str layout_q='TND', str layout_kv='PA_BBND', "
        "int topk_value_mode=1, bool return_softmax_lse=False) -> (Tensor, Tensor)"
    ),
    output_names=("attn_out", "softmax_lse"),
    infer=infer,
    description=(
        "Ascend arch22 (910B/910C) mixed-quant sparse MLA CSA (quant_mode=2, D_qk=576, D_v=512). "
        "Fuses ORI SWA-128 and CMP TopK-2048 over planar PA_BBND 648B/token FP8+BF16+E8M0 KV blocks. "
        "Returns (attn_out, softmax_lse); softmax_lse has shape (0,) unless return_softmax_lse=True."
    ),
)
