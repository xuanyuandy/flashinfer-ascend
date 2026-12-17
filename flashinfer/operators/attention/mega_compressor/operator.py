"""Single-kernel fusion of QW, Compressor and Index-K/long-KV."""

from flashinfer.operators import OperatorDefinition


OP = "attention.mega_compressor"
OUTPUT_NAMES = ("q", "q_descale", "weights")
MUTATES_ARGS = (
    "state_cache", "index_kv_cache", "index_kv_descale_cache", "long_kv_cache",
)
TORCH_SCHEMA = (
    "(Tensor x, Tensor qr, Tensor wq_b_nz, Tensor wq_b_scale, Tensor w_w, "
    "Tensor rope_sin, Tensor rope_cos, Tensor wkv, Tensor wgate, "
    "Tensor(a!) state_cache, Tensor norm_weight, Tensor w_k, Tensor norm_weight_k, "
    "Tensor cache_index, Tensor(b!) index_kv_cache, "
    "Tensor(c!) index_kv_descale_cache, Tensor(d!) long_kv_cache, "
    "Tensor state_block_table, Tensor? cu_seqlens=None, Tensor? seqused=None, "
    "Tensor? start_pos=None, Tensor? ape=None, int cmp_ratio=2, int coff=1, "
    "int cache_mode=2, bool grad_enabled=False, float softmax_scale=0.08838834764831845, "
    "float norm_eps=1e-06) -> (Tensor, Tensor, Tensor)"
)


def _output_shapes(x, wq_b_nz, w_w):
    import torch

    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("mega_compressor currently requires x=[T,H]")
    heads = int(w_w.shape[0])
    q_width = int(wq_b_nz.shape[1])
    if heads <= 0 or q_width <= 0 or q_width % heads:
        raise ValueError("wq_b_nz output width must divide evenly across w_w rows")
    return (
        (int(x.shape[0]), heads, q_width // heads),
        (int(x.shape[0]), heads),
        (int(x.shape[0]), heads),
    )


def _preflight(
    x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos, wkv, wgate,
    state_cache, norm_weight, w_k, norm_weight_k, cache_index, index_kv_cache,
    index_kv_descale_cache, long_kv_cache, state_block_table, cu_seqlens,
    seqused, start_pos, ape, cmp_ratio, coff, cache_mode, grad_enabled,
    softmax_scale, norm_eps, *, check_device,
):
    import torch

    if x.ndim != 2:
        raise ValueError("mega_compressor currently requires x=[T,H]")
    tokens = int(x.shape[0])
    if tokens == 0:
        return None

    from flashinfer.operators.attention.compressor.operator import (
        infer as infer_compressor,
        validate_values as validate_compressor_values,
    )
    from flashinfer.operators.attention.indexer_prologue_qw.operator import (
        infer as infer_qw,
    )
    from flashinfer.attention.indexer_prologue import (
        validate_indexer_prologue_k_call,
        validate_indexer_prologue_k_static,
    )

    compressor_arguments = dict(
        x=x, wkv=wkv, wgate=wgate, state_cache=state_cache,
        norm_weight=norm_weight, ape=ape, state_block_table=state_block_table,
        cu_seqlens=cu_seqlens, seqused=seqused, start_pos=start_pos,
        cmp_ratio=cmp_ratio, coff=coff, cache_mode=cache_mode,
        state_cache_stride_dim0=int(state_cache.stride(0)),
        grad_enabled=grad_enabled,
    )
    latent_spec = infer_compressor(compressor_arguments, None).outputs[0]
    expected_latent_shape = (tokens, int(wkv.shape[0]) // int(coff))
    if tuple(latent_spec.shape) != expected_latent_shape:
        raise ValueError(
            "Compressor settings must produce one latent row per input token"
        )
    validate_compressor_values(compressor_arguments)
    qw_layouts = None
    if check_device:
        backend = torch._C._get_privateuse1_backend_name()
        qw_layouts = {
            name: "ND" for name in ("x", "qr", "wq_b_scale", "w_w", "rope_sin", "rope_cos")
        }
        if wq_b_nz.device.type == backend:
            import torch_npu

            qw_layouts["wq_b_nz"] = (
                "NZ" if torch_npu.get_npu_format(wq_b_nz) == 29 else "ND"
            )
        else:
            qw_layouts["wq_b_nz"] = "ND"
    infer_qw(dict(
        x=x, qr=qr, wq_b_nz=wq_b_nz, wq_b_scale=wq_b_scale,
        w_w=w_w, rope_sin=rope_sin, rope_cos=rope_cos,
        softmax_scale=softmax_scale,
    ), qw_layouts)
    latent_meta = torch.empty(
        expected_latent_shape, dtype=torch.bfloat16, device=x.device)
    rope_sin_4d = rope_sin.view(tokens, 1, 1, -1)
    rope_cos_4d = rope_cos.view(tokens, 1, 1, -1)
    validate = (
        validate_indexer_prologue_k_call if check_device
        else validate_indexer_prologue_k_static
    )
    validate(
        latent_meta, w_k, norm_weight_k, rope_sin_4d, rope_cos_4d,
        cache_index, index_kv_cache, index_kv_descale_cache, long_kv_cache,
        norm_eps, **({"check_device": False} if not check_device else {}),
    )
    return latent_spec


def _mega_compressor_impl(
    x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos, wkv, wgate,
    state_cache, norm_weight, w_k, norm_weight_k, cache_index, index_kv_cache,
    index_kv_descale_cache, long_kv_cache, state_block_table, cu_seqlens=None,
    seqused=None, start_pos=None, ape=None, cmp_ratio=2, coff=1, cache_mode=2,
    grad_enabled=False, softmax_scale=128 ** -0.5, norm_eps=1.0e-6,
):
    import torch

    output_shapes = _output_shapes(x, wq_b_nz, w_w)
    if int(x.shape[0]) == 0:
        return (
            torch.empty(output_shapes[0], dtype=torch.int8, device=x.device),
            torch.empty(output_shapes[1], dtype=torch.float16, device=x.device),
            torch.empty(output_shapes[2], dtype=torch.float32, device=x.device),
        )

    _preflight(
        x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos, wkv, wgate,
        state_cache, norm_weight, w_k, norm_weight_k, cache_index,
        index_kv_cache, index_kv_descale_cache, long_kv_cache,
        state_block_table, cu_seqlens, seqused, start_pos, ape, cmp_ratio,
        coff, cache_mode, grad_enabled, softmax_scale, norm_eps,
        check_device=True,
    )
    return _submit_fused(
        x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos, wkv, wgate,
        state_cache, norm_weight, w_k, norm_weight_k, cache_index, index_kv_cache,
        index_kv_descale_cache, long_kv_cache, state_block_table, cu_seqlens,
        seqused, start_pos, ape, cmp_ratio=cmp_ratio, coff=coff, cache_mode=cache_mode,
        grad_enabled=grad_enabled, softmax_scale=softmax_scale, norm_eps=norm_eps,
    )


def _submit_fused(*inputs, **attributes):
    from dataclasses import replace
    import torch
    from flashinfer.runtime import InferenceSpec, build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import run_selected

    from flashinfer.attention.indexer_prologue import _ensure_nd

    caches = tuple(_ensure_nd(tensor, name)
                   for tensor, name in zip(inputs[14:17], MUTATES_ARGS[1:]))
    inputs = inputs[:14] + caches + inputs[17:]
    shapes = _output_shapes(inputs[0], inputs[2], inputs[4])
    outputs = tuple(inputs[0].new_empty(shape, dtype=dtype)
                    for shape, dtype in zip(shapes, (torch.int8, torch.float16, torch.float32)))
    tensors = inputs + outputs + (inputs[9], inputs[14], inputs[15], inputs[16])
    request = build_signature(
        OP, tensors, inference=InferenceSpec(compute_dtype="bfloat16", accumulator_dtype="float32"),
        specializations=attributes)
    request = replace(request, dtypes=tuple(
        "none" if t is None else dtype for t, dtype in zip(tensors, request.dtypes)))
    decision = dispatch(request, current_hardware(), backend="ascendc")
    run_selected(decision.kernel_id, *tensors, **attributes)
    return outputs


def _meta(
    x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos, wkv, wgate,
    state_cache, norm_weight, w_k, norm_weight_k, cache_index, index_kv_cache,
    index_kv_descale_cache, long_kv_cache, state_block_table, cu_seqlens=None,
    seqused=None, start_pos=None, ape=None, cmp_ratio=2, coff=1, cache_mode=2,
    grad_enabled=False, softmax_scale=128 ** -0.5, norm_eps=1.0e-6,
):
    import torch

    _output_shapes(x, wq_b_nz, w_w)
    if int(x.shape[0]) > 0:
        _preflight(
            x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos, wkv, wgate,
            state_cache, norm_weight, w_k, norm_weight_k, cache_index,
            index_kv_cache, index_kv_descale_cache, long_kv_cache,
            state_block_table, cu_seqlens, seqused, start_pos, ape, cmp_ratio,
            coff, cache_mode, grad_enabled, softmax_scale, norm_eps,
            check_device=False,
        )
    shapes = _output_shapes(x, wq_b_nz, w_w)
    return (
        torch.empty(shapes[0], dtype=torch.int8, device=x.device),
        torch.empty(shapes[1], dtype=torch.float16, device=x.device),
        torch.empty(shapes[2], dtype=torch.float32, device=x.device),
    )


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    return (
        AscendCOp(
            "flashinfer::mega_compressor",
            TORCH_SCHEMA,
            _mega_compressor_impl,
            _meta,
            MUTATES_ARGS,
        ),
    )


def mega_compressor(
    x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos, wkv, wgate,
    state_cache, norm_weight, w_k, norm_weight_k, cache_index, index_kv_cache,
    index_kv_descale_cache, long_kv_cache, state_block_table, cu_seqlens=None,
    seqused=None, start_pos=None, ape=None, cmp_ratio=2, coff=1,
    cache_mode=2, grad_enabled=False, softmax_scale=128 ** -0.5,
    norm_eps=1.0e-6,
):
    """Call the fused MegaCompressor kernel."""
    import torch

    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    return torch.ops.flashinfer.mega_compressor(
        x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos, wkv, wgate,
        state_cache, norm_weight, w_k, norm_weight_k, cache_index,
        index_kv_cache, index_kv_descale_cache, long_kv_cache,
        state_block_table, cu_seqlens, seqused, start_pos, ape, cmp_ratio,
        coff, cache_mode, grad_enabled, softmax_scale, norm_eps,
    )


OPERATOR = OperatorDefinition(
    name="mega_compressor",
    domain="attention",
    op=OP,
    public_entry="flashinfer.operators.attention.mega_compressor.operator:mega_compressor",
    torch_declarations=torch_declarations,
    output_names=OUTPUT_NAMES,
    description=(
        "Single-kernel fusion of caller-prequantized IndexPrologueQW, "
        "Compressor and Index-K/long-KV. Returns q, q_descale and FP32 weights; "
        "mutates state_cache and the three caller-owned KV caches."
    ),
)
