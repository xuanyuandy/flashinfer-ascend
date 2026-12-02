"""MLA full-quant KV-cache attention (quant_flash_mla) public semantics.

Two quantization modes share one kernel family:
  * quant_compute_mode=1 (C8A8): Q per-token-head FP8 E4M3, KV per-tensor FP8,
    q_descale/k_descale required.
  * quant_compute_mode=2 (C4A16): Q BF16 passthrough, KV MXFP4 E2M1/E8M0
    per-block32 stored as UINT8 PA_COMBINE_C4 400B rows; descales must be empty
    (scales inline in the COMBINE row).
KV is shared (no independent v_cache); attn_out is BF16, softmax_lse FP32.
"""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "attention.quant_flash_mla"
INPUT_NAMES = (
    "q", "k_cache", "q_descale", "k_descale", "block_table", "cache_seqlens",
    "cu_seqlens_q", "seqused_q", "attn_mask", "metadata",
)
ATTRIBUTE_NAMES = (
    "quant_compute_mode", "softmax_scale", "mask_mode", "max_seqlen_q",
    "max_seqlen_kv", "head_dim_v", "layout_q", "layout_kv", "layout_out",
    "return_softmax_lse",
)


def _dt(t):
    return str(t.dtype).removeprefix("torch.")


def infer(arguments, layouts):
    a = {name: arguments[name] for name in INPUT_NAMES}
    attrs = {name: arguments[name] for name in ATTRIBUTE_NAMES}
    q, k = a["q"], a["k_cache"]
    mode = attrs["quant_compute_mode"]
    if type(mode) is not int or mode not in (1, 2):
        raise ValueError("quant_compute_mode must be 1 (C8A8) or 2 (C4A16)")
    lq, lk, lo = attrs["layout_q"], attrs["layout_kv"], attrs["layout_out"]
    if lq not in ("BSND", "BNSD", "TND") or lo not in ("BSND", "BNSD", "TND", "NTD"):
        raise ValueError("unsupported layout_q/layout_out")
    if mode == 2:
        if lk != "PA_COMBINE_C4":
            raise ValueError("C4A16 requires layout_kv=PA_COMBINE_C4")
        if _dt(q) != "bfloat16" or _dt(k) != "uint8":
            raise ValueError("C4A16 requires BF16 q and UINT8 k_cache")
        if a["q_descale"] is not None or a["k_descale"] is not None:
            raise ValueError("C4A16 descales must be empty (scales inline in COMBINE row)")
        if k.shape[-1] != 400:
            raise ValueError("C4A16 COMBINE row width must be 400 bytes")
    else:
        if lk not in ("PA_BBND", "PA_BNBD", "PA_NZ"):
            raise ValueError("C8A8 requires PA_BBND/PA_BNBD/PA_NZ")
        if _dt(q) not in ("float8_e4m3fn", "hifloat8") or _dt(k) != _dt(q):
            raise ValueError("C8A8 q/k_cache must share FP8 dtype")
        if a["q_descale"] is None or a["k_descale"] is None:
            raise ValueError("C8A8 requires q_descale and k_descale")
    if q.shape[-1] != 576:
        raise ValueError("MLA qk head dim must be 576")
    if attrs["head_dim_v"] != 512:
        raise ValueError("head_dim_v must be 512")
    batch = q.shape[0] if lq != "TND" else a["cache_seqlens"].shape[0]
    if tuple(a["cache_seqlens"].shape) != (batch,) or _dt(a["cache_seqlens"]) != "int32":
        raise ValueError("cache_seqlens requires int32 [batch]")
    if tuple(a["block_table"].shape) != (batch, a["block_table"].shape[1]) or _dt(a["block_table"]) != "int32":
        raise ValueError("block_table requires int32 [batch,max_blocks]")
    if a["attn_mask"] is not None and _dt(a["attn_mask"]) != "int8":
        raise ValueError("attn_mask requires int8")
    if type(attrs["return_softmax_lse"]) is not bool:
        raise ValueError("return_softmax_lse must be bool")
    scale = attrs["softmax_scale"]
    if type(scale) not in (float, int) or not math.isfinite(scale):
        raise ValueError("softmax_scale must be finite")
    if layouts is not None and any(v != "ND" for v in layouts.values()):
        raise ValueError("quant_flash_mla requires contiguous ND tensors")
    out_shape = tuple(q.shape[:-1]) + (512,)
    if lq == "TND":
        heads, tokens = q.shape[1], q.shape[0]
    elif lq == "BSND":
        heads, tokens = q.shape[2], q.shape[0] * q.shape[1]
    else:
        heads, tokens = q.shape[1], q.shape[0] * q.shape[2]
    lse_shape = (0,) if not attrs["return_softmax_lse"] else (heads, tokens)
    return Invocation(
        tuple(a[name] for name in INPUT_NAMES),
        (OutputSpec(out_shape, "bfloat16", q.device),
         OutputSpec(lse_shape, "float32", q.device)),
        attrs,
        InferenceSpec(compute_dtype=_dt(q), accumulator_dtype="float32",
                      attention_variant="mla",
                      causal=attrs["mask_mode"] == 3,
                      kv_cache_type="paged",
                      auxiliary_outputs=("softmax_lse",) if attrs["return_softmax_lse"] else ()),
    )


def validate_values(arguments):
    if arguments["block_table"] is not None:
        table = arguments["block_table"].cpu()
        nblocks = arguments["k_cache"].shape[0]
        if bool(((table < -1) | (table >= nblocks)).any()):
            raise ValueError("block_table contains an out-of-range physical KV block")


OPERATOR = OperatorDefinition(
    name="quant_flash_mla", domain="attention", op=OP,
    schema="(Tensor q, Tensor k_cache, Tensor block_table, Tensor cache_seqlens, *, Tensor? q_descale=None, Tensor? k_descale=None, Tensor? cu_seqlens_q=None, Tensor? seqused_q=None, Tensor? attn_mask=None, Tensor? metadata=None, int quant_compute_mode=2, float softmax_scale=-1.0, int mask_mode=0, int max_seqlen_q=-1, int max_seqlen_kv=-1, int head_dim_v=512, str layout_q='TND', str layout_kv='PA_COMBINE_C4', str layout_out='TND', bool return_softmax_lse=False) -> (Tensor, Tensor)",
    output_names=("attn_out", "softmax_lse"),
    infer=infer, validate_values=validate_values,
    description="MLA full-quant KV-cache attention. mode=2 C4A16 (BF16 Q + MXFP4 KV) or mode=1 C8A8 (FP8). Returns attn_out (BF16) and softmax_lse (FP32, empty unless enabled). Not graph capturable.",
)