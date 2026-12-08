"""MoE scatter-add with an explicitly mutable destination."""

from flashinfer.operators import OperatorDefinition
from flashinfer.operators.fused_moe._scatter_add import check_indices, check_inputs


def _check(x, y, indices, sort_idx, s, valid_token_num):
    import torch

    check_inputs(x, y, indices, s, max_hidden=10224)
    if sort_idx.shape != indices.shape or sort_idx.dtype != torch.int32 or sort_idx.device != x.device:
        raise ValueError("sort_idx must match indices shape, dtype and device")
    if valid_token_num is not None and (
        valid_token_num.shape != (1,) or valid_token_num.dtype != torch.int32 or valid_token_num.device != x.device
    ):
        raise ValueError("valid_token_num must be an int32 [1] tensor on the input device")


def _meta(x, y, indices, sort_idx, s=None, valid_token_num=None, *, use_high_precision=False,
          backend=None, kernel_id=None):
    _check(x, y, indices, sort_idx, s, valid_token_num)


def _check_order(indices, sort_idx, valid_token_num, destination_rows):
    import torch

    n = indices.numel()
    k = n if valid_token_num is None else valid_token_num.item()
    if not 0 <= k <= n:
        raise ValueError("valid_token_num must be in [0, number of source rows]")
    order = sort_idx.cpu().long()
    if not torch.equal(order.sort().values, torch.arange(n)):
        raise ValueError("sort_idx must be a permutation of source rows")
    active = indices.cpu()[order[:k]]
    check_indices(active, destination_rows)
    if (active[1:] < active[:-1]).any():
        raise ValueError("sort_idx must order the active destination indices")


def _run(x, y, indices, sort_idx, s=None, valid_token_num=None, *, use_high_precision=False,
         backend=None, kernel_id=None):
    import torch_npu
    from dataclasses import replace
    from flashinfer.runtime import InferenceSpec, build_signature, current_hardware, dispatch
    from flashinfer.runtime.runner import run_selected

    _check(x, y, indices, sort_idx, s, valid_token_num)
    if torch_npu.npu.is_current_stream_capturing():
        raise RuntimeError("npu_scatter_add does not support graph capture")
    _check_order(indices, sort_idx, valid_token_num, y.shape[0])
    tensors = (x, y, s, indices, sort_idx, valid_token_num, y)
    contiguity = "".join("x" if t is None else str(int(t.is_contiguous())) for t in tensors)
    request = build_signature(OPERATOR.op, tensors,
                              inference=InferenceSpec(compute_dtype=str(x.dtype).removeprefix("torch.")),
                              specializations={"tensor_contract": "supported",
                                               "tensor_contiguity": contiguity})
    request = replace(request, dtypes=tuple("none" if t is None else d for t, d in zip(tensors, request.dtypes)))
    selected = dispatch(request, current_hardware(), backend=backend, kernel_id=kernel_id)
    run_selected(selected.kernel_id, *tensors, use_high_precision=use_high_precision)


def npu_scatter_add(x, y, indices, sort_idx, s=None, valid_token_num=None, *, use_high_precision=False,
                    backend=None, kernel_id=None):
    """Accumulate selected source rows into y and return that same tensor."""
    import torch
    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    torch.ops.flashinfer.npu_scatter_add(x, y, indices, sort_idx, s, valid_token_num,
                                        use_high_precision=use_high_precision,
                                        backend=getattr(backend, "value", backend), kernel_id=kernel_id)
    return y


def torch_declarations():
    from flashinfer.jit.torch_library import AscendCOp

    return (AscendCOp("flashinfer::npu_scatter_add",
                      "(Tensor x, Tensor(a!) y, Tensor indices, Tensor sort_idx, Tensor? s=None, "
                      "Tensor? valid_token_num=None, *, bool use_high_precision=False, "
                      "str? backend=None, str? kernel_id=None) -> ()", _run, _meta, ("y",)),)


OPERATOR = OperatorDefinition(
    name="npu_scatter_add", domain="fused_moe", op="fused_moe.npu_scatter_add",
    public_entry=__name__ + ":npu_scatter_add", torch_declarations=torch_declarations,
    description=npu_scatter_add.__doc__,
)
