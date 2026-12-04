"""Generate the V6 schedule for arch22 paged INT8 QFA."""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.operators.attention.quant_flash_attn_int8.operator import (
    MAX_BATCH, MAX_LENGTH, METADATA_SHAPE, check_options, check_storage, check_tensor,
)

ATTRIBUTES = ("num_heads_q", "num_heads_kv", "head_dim", "layout_kv", "mask_mode", "max_seqlen_q", "max_seqlen_kv")


def infer(args, layouts):
    check_options(args)
    heads, kv_heads, dim = (args[name] for name in ATTRIBUTES[:3])
    if not 0 < kv_heads <= heads <= MAX_LENGTH or heads % kv_heads or not 0 < dim <= 256:
        raise ValueError("invalid INT8 QFA head dimension or GQA group")
    cu_q, used_q, used_kv = (args[name] for name in ("cu_seqlens_q", "seqused_q", "seqused_kv"))
    if cu_q.ndim != 1 or not 2 <= cu_q.shape[0] <= MAX_BATCH + 1:
        raise ValueError("cu_seqlens_q requires shape [B+1] with B in [1, 256]")
    batch = cu_q.shape[0] - 1
    check_tensor(cu_q, "cu_seqlens_q", "int32", (batch + 1,))
    check_tensor(used_kv, "seqused_kv", "int32", (batch,))
    if used_q is not None:
        check_tensor(used_q, "seqused_q", "int32", (batch,))
    tensors = (cu_q, used_q, used_kv)
    check_storage(layouts, tensors)
    return Invocation(tensors, (OutputSpec(METADATA_SHAPE, "int32", cu_q.device),),
                      {name: args[name] for name in ATTRIBUTES}, inference=None)


OPERATOR = OperatorDefinition(
    name="quant_flash_attn_int8_metadata", domain="attention", op="attention.quant_flash_attn_int8_metadata",
    schema=(
        "(int num_heads_q, int num_heads_kv, int head_dim, Tensor cu_seqlens_q, Tensor seqused_kv, "
        "*, Tensor? seqused_q=None, str layout_kv='PA_NZ', int mask_mode=0, "
        "int max_seqlen_q=-1, int max_seqlen_kv=-1) -> Tensor"
    ),
    output_names=("metadata",),
    infer=infer,
    description="Generate a V6 AICPU schedule for paged arch22 INT8 QFA.",
)
