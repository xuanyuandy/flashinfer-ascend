"""Compressor logical operator for the A2/A3 arch22 implementation."""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "attention.compressor"
INPUT_NAMES = (
    "x", "wkv", "wgate", "state_cache", "norm_weight", "ape", "state_block_table",
    "cu_seqlens", "seqused", "start_pos",
)
OUTPUT_NAMES = ("cmp_kv", "softmax_score", "kv")


def _shape(tensor):
    return tuple(int(dim) for dim in tensor.shape)


def infer(arguments, layouts):
    x = arguments["x"]
    wkv = arguments["wkv"]
    cu_seqlens = arguments["cu_seqlens"]
    cmp_ratio = arguments["cmp_ratio"]
    coff = arguments.get("coff", 1)
    if len(_shape(x)) not in (2, 3):
        raise ValueError("x must have shape [B,S,H] or [T,H]")
    if len(_shape(wkv)) != 2:
        raise ValueError("wkv must be rank-2 [coff*D,H]")
    if not 2 <= cmp_ratio <= 128:
        raise ValueError("cmp_ratio must be in [2, 128]")
    if coff not in (1, 2):
        raise ValueError("coff must be 1 or 2")
    d = int(wkv.shape[0]) // coff
    if _shape(arguments["norm_weight"]) != (d,):
        raise ValueError("norm_weight must have shape [D]")
    if len(_shape(x)) == 3:
        b, s, _ = _shape(x)
        compressed = (s + cmp_ratio - 1) // cmp_ratio
        cmp_shape = (b, compressed, d)
        aux_shape = (b, compressed, coff * cmp_ratio, d)
    else:
        if cu_seqlens is None:
            raise ValueError("cu_seqlens is required for x=[T,H]")
        t = int(x.shape[0])
        b = int(cu_seqlens.shape[0]) - 1
        compressed = t // cmp_ratio + b
        token_aligned = (cmp_ratio == 2 and coff == 1 and
                         arguments.get("cache_mode", 1) == 2 and
                         not arguments.get("grad_enabled", False))
        cmp_shape = (t if token_aligned else compressed, d)
        aux_shape = (compressed, coff * cmp_ratio, d)
    return Invocation(
        tuple(arguments[name] for name in INPUT_NAMES),
        (
            OutputSpec(cmp_shape, str(x.dtype).removeprefix("torch."), x.device),
            OutputSpec(aux_shape, "float32", x.device),
            OutputSpec(aux_shape, "float32", x.device),
        ),
        {
            "cmp_ratio": cmp_ratio,
            "coff": coff,
            "cache_mode": arguments.get("cache_mode", 1),
            "state_cache_stride_dim0": arguments.get("state_cache_stride_dim0", 0),
            "grad_enabled": arguments.get("grad_enabled", False),
        },
        InferenceSpec(compute_dtype=str(x.dtype).removeprefix("torch."), accumulator_dtype="float32"),
    )


def validate_values(arguments):
    import torch
    for name in ("cu_seqlens", "seqused", "start_pos"):
        value = arguments.get(name)
        if value is not None and getattr(value.device, "type", None) == "cpu":
            if value.numel() and bool((value < 0).any()):
                raise ValueError(name + " must be nonnegative")
    value = arguments.get("cu_seqlens")
    if value is not None and getattr(value.device, "type", None) == "cpu" and value.numel():
        prefix = value.tolist()
        if prefix[0] != 0 or any(a > b for a, b in zip(prefix, prefix[1:])):
            raise ValueError("cu_seqlens must be a nondecreasing prefix starting at 0")
    state_cache = arguments["state_cache"]
    if not state_cache.is_contiguous() and tuple(state_cache.stride()[1:]) != (1,):
        raise ValueError("state_cache may only be non-contiguous on axis 0")


def torch_declarations():
    from flashinfer.operators.attention import compressor as facade
    return facade.torch_declarations()


OPERATOR = OperatorDefinition(
    name="compressor",
    domain="attention",
    op=OP,
    public_entry="flashinfer.operators.attention.compressor:compressor",
    torch_declarations=torch_declarations,
    output_names=OUTPUT_NAMES,
    infer=infer,
    validate_values=validate_values,
    description=(
        "A2/A3 Compressor migrated from ops-transformer attention/compressor. "
        "Compresses KV and gate states into cmp_kv, applies fused weighted RMSNorm across "
        "the complete compressed head dimension, updates state_cache in place, and returns "
        "float32 softmax_score and kv intermediates. For TH ring-buffer "
        "inference with cmp_ratio=2, coff=1, cache_mode=2 and grad_enabled=false, "
        "cmp_kv uses token-aligned [T,D] output; invalid rows are zeroed."
    ),
)
