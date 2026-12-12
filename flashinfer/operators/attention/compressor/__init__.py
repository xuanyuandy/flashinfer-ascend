"""Explicit Torch declarations for Compressor; state_cache is mutated."""

from dataclasses import replace

from flashinfer.jit.torch_library import AscendCOp


def _compressor(
    x, wkv, wgate, state_cache, norm_weight, ape, cmp_ratio, state_block_table=None,
    cu_seqlens=None, seqused=None, start_pos=None, coff=1, cache_mode=1,
    grad_enabled=False, backend=None, kernel_id=None,
):
    from flashinfer.operators.attention.compressor.operator import infer
    from flashinfer.operators.runtime import allocate_output
    from flashinfer.runtime import build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import run_selected

    arguments = dict(
        x=x, wkv=wkv, wgate=wgate, state_cache=state_cache, norm_weight=norm_weight, ape=ape,
        cmp_ratio=cmp_ratio, state_block_table=state_block_table,
        cu_seqlens=cu_seqlens, seqused=seqused, start_pos=start_pos, coff=coff,
        cache_mode=cache_mode,
        state_cache_stride_dim0=int(state_cache.stride(0)),
        grad_enabled=grad_enabled, backend=backend, kernel_id=kernel_id,
    )
    invocation = infer(arguments, None)
    outputs = tuple(allocate_output(spec) for spec in invocation.outputs)
    # The ACLNN interface exposes state_cache as an input reference and also
    # declares it in the OpDef output metadata. Pass the same exact view as the
    # fourth native output while returning only the three fresh public outputs.
    native_outputs = (outputs[0], state_cache, outputs[1], outputs[2])
    tensors = invocation.inputs + native_outputs
    request = build_signature(
        "attention.compressor", tensors, inference=invocation.inference,
        specializations=dict(invocation.attributes, tensor_contract="supported"))
    request = replace(request, dtypes=tuple(
        "none" if tensor is None else dtype
        for tensor, dtype in zip(tensors, request.dtypes)
    ))
    decision = dispatch(
        request, current_hardware(), backend=backend, kernel_id=kernel_id)
    run_selected(decision.kernel_id, *tensors, **invocation.attributes)
    return outputs


def _compressor_meta(
    x, wkv, wgate, state_cache, norm_weight, ape, cmp_ratio, state_block_table=None,
    cu_seqlens=None, seqused=None, start_pos=None, coff=1, cache_mode=1,
    grad_enabled=False, backend=None, kernel_id=None,
):
    from flashinfer.operators.attention.compressor.operator import infer
    from flashinfer.operators.runtime import allocate_output

    invocation = infer(dict(
        x=x, wkv=wkv, wgate=wgate, state_cache=state_cache, norm_weight=norm_weight, ape=ape,
        cmp_ratio=cmp_ratio, state_block_table=state_block_table,
        cu_seqlens=cu_seqlens, seqused=seqused, start_pos=start_pos, coff=coff,
        cache_mode=cache_mode,
        state_cache_stride_dim0=int(state_cache.stride(0)),
        grad_enabled=grad_enabled, backend=backend, kernel_id=kernel_id,
    ), None)
    return tuple(allocate_output(spec) for spec in invocation.outputs)


def compressor(
    x, wkv, wgate, state_cache, norm_weight, cmp_ratio, *, ape=None,
    state_block_table=None, cu_seqlens=None, seqused=None, start_pos=None,
    coff=1, cache_mode=1, grad_enabled=False, backend=None, kernel_id=None,
):
    if not isinstance(cmp_ratio, int) or isinstance(cmp_ratio, bool):
        raise ValueError("cmp_ratio must be an integer")
    if coff not in (1, 2):
        raise ValueError("coff must be 1 or 2")
    if cache_mode not in (1, 2):
        raise ValueError("cache_mode must be 1 or 2")
    return _compressor(
        x, wkv, wgate, state_cache, norm_weight, ape, cmp_ratio, state_block_table,
        cu_seqlens, seqused, start_pos, coff, cache_mode, grad_enabled,
        backend, kernel_id,
    )


def torch_declarations():
    inputs = (
        "Tensor x, Tensor wkv, Tensor wgate, Tensor(a!) state_cache, Tensor norm_weight, "
        "Tensor? ape, int cmp_ratio, Tensor? state_block_table, "
        "Tensor? cu_seqlens, Tensor? seqused, Tensor? start_pos"
    )
    options = ("*, int coff=1, int cache_mode=1, bool grad_enabled=False, "
               "str? backend=None, str? kernel_id=None")
    return (
        AscendCOp(
            "flashinfer::compressor",
            "(%s, %s) -> (Tensor, Tensor, Tensor)" % (inputs, options),
            _compressor,
            _compressor_meta,
            ("state_cache",),
        ),
    )
