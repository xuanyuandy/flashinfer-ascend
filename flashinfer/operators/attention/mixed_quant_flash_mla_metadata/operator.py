"""Public contract for the MLA C4A16 FA/FD schedule producer (AICPU).

The schedule is a flat int32 record stream: header(16) followed by
``sectionNum * (aicCoreNum + aivCoreNum)`` records of 16 elements each. MLA shares
one latent KV head (``num_heads_kv == 1``), so sections are bounded by the batch.
"""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec

# Ascend950 exposes up to 36 Cube + 72 Vector cores; the AICPU writes records for
# the effective counts into this device-independent capacity.
MAX_ASCEND950_CORES = 108
METADATA_STRIDE = 16
HEAD_METADATA_SIZE = 16
METADATA_ALIGNMENT = 4096
HEAD_NUM_Q = (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
HEAD_DIM_QK = 576
HEAD_DIM_V = 512


def _check_tensor(tensor, name, shape):
    if str(tensor.dtype).removeprefix("torch.") != "int32":
        raise ValueError(f"{name} must be int32")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}")


def infer(arguments, layouts):
    cache_seqlens = arguments["cache_seqlens"]
    cu_seqlens_q = arguments["cu_seqlens_q"]
    seqused_q = arguments["seqused_q"]
    num_heads_q = arguments["num_heads_q"]
    num_heads_kv = arguments["num_heads_kv"]
    quant_mode = arguments["quant_mode"]
    max_seqlen_q = arguments["max_seqlen_q"]
    max_seqlen_kv = arguments["max_seqlen_kv"]
    mask_mode = arguments["mask_mode"]
    layout_q = arguments["layout_q"]

    if quant_mode != 2:
        raise ValueError("quant_mode must be 2 (C4A16)")
    if num_heads_kv != 1:
        raise ValueError("num_heads_kv must be 1 in the MLA scenario")
    if num_heads_q not in HEAD_NUM_Q:
        raise ValueError(f"num_heads_q must be one of {HEAD_NUM_Q}")
    if arguments["head_dim_qk"] != HEAD_DIM_QK or arguments["head_dim_v"] != HEAD_DIM_V:
        raise ValueError("MLA requires head_dim_qk=576 and head_dim_v=512")
    if max_seqlen_q != -1 and not 1 <= max_seqlen_q <= 16:
        raise ValueError("max_seqlen_q must be -1 or in [1, 16]")
    if max_seqlen_kv != -1 and max_seqlen_kv < 1:
        raise ValueError("max_seqlen_kv must be -1 or positive")
    if mask_mode not in (0, 3):
        raise ValueError("mask_mode must be 0 (NO_MASK) or 3 (CAUSAL)")
    if layout_q != "TND":
        raise ValueError("layout_q only supports TND")

    if cache_seqlens.ndim != 1 or cache_seqlens.shape[0] < 1:
        raise ValueError("cache_seqlens must be a non-empty 1D Tensor")
    batch = cache_seqlens.shape[0]
    _check_tensor(cache_seqlens, "cache_seqlens", (batch,))
    if cu_seqlens_q is None:
        raise ValueError("layout_q=TND requires cu_seqlens_q")
    _check_tensor(cu_seqlens_q, "cu_seqlens_q", (batch + 1,))
    if seqused_q is not None:
        _check_tensor(seqused_q, "seqused_q", (batch,))
    elif max_seqlen_q <= 0:
        raise ValueError("layout_q=TND requires seqused_q or a positive max_seqlen_q")
    if layouts is not None and (any(layout != "ND" for layout in layouts.values()) or any(
            not tensor.is_contiguous()
            for tensor in (cache_seqlens, cu_seqlens_q, seqused_q) if tensor is not None)):
        raise ValueError("metadata lengths must be contiguous ND on one device")

    elements = HEAD_METADATA_SIZE + batch * MAX_ASCEND950_CORES * METADATA_STRIDE
    row_size = (elements + METADATA_ALIGNMENT - 1) // METADATA_ALIGNMENT * METADATA_ALIGNMENT
    if row_size > 2**31 - 1:
        raise ValueError("metadata schedule exceeds int32 capacity")

    return Invocation(
        inputs=(cache_seqlens, cu_seqlens_q, seqused_q),
        outputs=(OutputSpec((2, row_size), "int32", cache_seqlens.device),),
        attributes=dict(
            num_heads_q=num_heads_q, num_heads_kv=num_heads_kv, quant_mode=quant_mode,
            max_seqlen_q=max_seqlen_q, max_seqlen_kv=max_seqlen_kv,
            head_dim_qk=arguments["head_dim_qk"], head_dim_v=arguments["head_dim_v"],
            mask_mode=mask_mode, layout_q=layout_q,
        ),
        inference=None,
    )


OPERATOR = OperatorDefinition(
    name="mixed_quant_flash_mla_metadata", domain="attention", op="attention.mixed_quant_flash_mla_metadata",
    schema=(
        "(Tensor cache_seqlens, int num_heads_q, Tensor cu_seqlens_q, Tensor? seqused_q=None, "
        "int num_heads_kv=1, int quant_mode=2, int max_seqlen_q=-1, int max_seqlen_kv=-1, "
        "int head_dim_qk=576, int head_dim_v=512, int mask_mode=0, str layout_q='TND') -> Tensor"
    ),
    output_names=("metadata",),
    infer=infer,
    description="Generate an Ascend950 MLA C4A16 FA/FD schedule with the AICPU.",
)