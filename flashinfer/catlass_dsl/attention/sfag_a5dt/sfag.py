"""Public CATLASS DSL implementation of sparse flash attention backward."""
import catlass.tla as tla
import torch

from .._sparse_grad_common._attention_device import attention_device
from .._sparse_grad_common._attention_grad_boundary import (
    _boundary_grad, _full_sparse_rows, _prepare_causal_prefix_grad,
)
from .._sparse_grad_common._attention_grad_pipeline import _convert, _gemm, _stage
from .._sparse_grad_common._attention_grad_rope import _sfag_cvc
from .kernels import (
    _KV_WRITEBACK_ROWS, _convert_kv_pair, _gather_sfag, _row_dot,
    _score_gradient_tiles, _sfag_grad_scatter_tiles,
)


_PRECISE_PREFIX_ROWS = 128


def sparse_flash_attention_grad(
    query, key, value, sparse_indices, d_out, out, softmax_max, softmax_sum, sinks,
    scale_value, sparse_block_size, query_rope, key_rope, actual_seq_qlen,
    actual_seq_kvlen, layout, sparse_mode, win_left, win_right, attention_mode,
):
    """Flash Lab-compatible SFAG for the model-specialized BSND BF16 path."""
    if (layout != "BSND" or sparse_mode != 3 or sparse_block_size != 1 or sinks is not None
            or value is None or query_rope is None or key_rope is None
            or win_left != (1 << 63) - 1 or win_right != (1 << 63) - 1
            or attention_mode != 0):
        raise ValueError("CATLASS SFAG expects full-window BSND SCFA-style token selection without sinks")
    if torch.are_deterministic_algorithms_enabled():
        raise ValueError("CATLASS SFAG uses nondeterministic indexed gradient accumulation")

    batch, rows, heads, dim = query.shape
    kv_rows, topk = key.shape[1], sparse_indices.shape[-1]
    rope_dim = query_rope.shape[-1]
    if (batch, heads, dim, rope_dim, topk) != (1, 64, 512, 64, 2048):
        raise ValueError("CATLASS SFAG supports B=1, N1=64, D=512, Drope=64, TopK=2048")
    if key.shape != (1, kv_rows, 1, 512) or value.shape != key.shape:
        raise ValueError("CATLASS SFAG expects one KV head and matching K/V shapes")
    if out.shape == (batch * rows, heads, dim):
        out = out.view_as(query)
    expected_stats = (1, 1, rows, heads)
    if (d_out.shape != query.shape or out.shape != query.shape or
            query_rope.shape != (1, rows, heads, rope_dim) or
            key_rope.shape != (1, kv_rows, 1, rope_dim) or
            sparse_indices.shape != (1, rows, 1, topk) or
            softmax_max.shape != expected_stats or softmax_sum.shape != expected_stats):
        raise ValueError("inconsistent SFAG tensor shapes")
    types = (
        (torch.bfloat16, (query, key, value, d_out, out, query_rope, key_rope)),
        (torch.float32, (softmax_max, softmax_sum)), (torch.int32, (sparse_indices,)),
    )
    if query.device.type != "npu" or any(
        t.dtype != dtype or t.device != query.device or not t.is_contiguous()
        for dtype, tensors in types for t in tensors
    ):
        raise ValueError("CATLASS SFAG requires contiguous tensors of the expected dtype on one NPU")

    shared_kv = value.data_ptr() == key.data_ptr()
    complete = shared_kv and kv_rows % 16 == 0 and rows > 0 and kv_rows - rows + 1 >= topk
    fused_prefix = (
        not complete and shared_kv and rows > _PRECISE_PREFIX_ROWS and kv_rows % 16 == 0
        and kv_rows >= max(rows, topk)
    )
    if not (complete or fused_prefix) and not _full_sparse_rows(
        sparse_indices.view(rows, topk), kv_rows - rows + 1, 1
    ):
        return _boundary_grad(query, d_out, out, softmax_max, softmax_sum, key, value,
                              sparse_indices, scale_value, qr=query_rope, kr=key_rope,
                              used_q=rows, used_kv=kv_rows)

    q, dy, saved_out = (t.view(-1, dim) for t in (query, d_out, out))
    k, v = (t.view(-1, dim) for t in (key, value))
    qr, kr = query_rope.view(-1, rope_dim), key_rope.view(-1, rope_dim)
    indices = sparse_indices.view(rows, topk)
    dq, dk, dv, dqr, dkr = (
        torch.empty_like(tensor) for tensor in (query, key, value, query_rope, key_rope)
    )
    device = query.device
    capabilities = attention_device(device)
    resident_blocks = min(32, capabilities.mixed_blocks)

    def scratch(shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device=device)

    if complete or fused_prefix:
        dkv_acc = scratch((kv_rows, 2 * dim))
        dkr_acc = scratch((kv_rows, rope_dim))
        prefix_rows = _PRECISE_PREFIX_ROWS if fused_prefix else 0
        if fused_prefix:
            dkv_acc.zero_()
            dkr_acc.zero_()
            _prepare_causal_prefix_grad(
                query[0], d_out[0], softmax_max.view(rows, heads), softmax_sum.view(rows, heads),
                k, indices, scale_value, query_rope[0], kr, dq[0], dqr[0], dkv_acc, dkr_acc, prefix_rows,
                saved_out=out[0],
            )
        status = scratch((rows, 2), torch.int32)
        with torch.npu.device(device):
            _stage(_sfag_cvc, (
                q, qr, dy, k, kr, indices, dq.view(-1, dim), dqr.view(-1, rope_dim), dkv_acc, dkr_acc,
                softmax_max.flatten(), softmax_sum.flatten(), saved_out,
                dk.view(-1, dim), dv.view(-1, dim), dkr.view(-1, rope_dim), status,
            ), (tla.Float32(scale_value),),
               constants=(False, True, capabilities.l2_bytes, resident_blocks, prefix_rows),
               blocks=min(rows, resident_blocks))
        checked = status[prefix_rows:]
        if checked.cpu().amin().item() < 0:
            if fused_prefix:
                raise ValueError("active sparse index is outside its query's visible KV range")
            del dkv_acc, dkr_acc, dq, dk, dv, dqr, dkr
            return _boundary_grad(query, d_out, out, softmax_max, softmax_sum, key, value,
                                  sparse_indices, scale_value, qr=query_rope, kr=key_rope,
                                  used_q=rows, used_kv=kv_rows)
        return dq, dk, dv, dqr, dkr, scratch((0,))
    dkr_acc = torch.zeros_like(kr, dtype=torch.float32)
    if shared_kv:
        dkv_acc = torch.zeros((kv_rows, 2 * dim), dtype=torch.float32, device=device)
    else:
        dk_acc = torch.zeros_like(k, dtype=torch.float32)
        dv_acc = torch.zeros_like(v, dtype=torch.float32)
    query_chunk = 4096 if shared_kv else 128
    with torch.npu.device(device):
        for start in range(0, rows, query_chunk):
            count = min(query_chunk, rows - start)
            qslice = slice(start * heads, (start + count) * heads)
            if shared_kv:
                _stage(_sfag_cvc, (
                    q[qslice], qr[qslice], dy[qslice], k, kr, indices[start:start + count],
                    dq.view(-1, dim)[qslice], dqr.view(-1, rope_dim)[qslice], dkv_acc, dkr_acc,
                    softmax_max.flatten()[qslice], softmax_sum.flatten()[qslice], saved_out[qslice], k, v, kr, indices,
                ), (tla.Float32(scale_value),),
                   constants=(False, False, capabilities.l2_bytes, resident_blocks, 0),
                   blocks=min(count, resident_blocks))
                continue
            idx = indices[start:start + count].flatten()
            selected_k = scratch((count * topk, dim), torch.bfloat16)
            selected_kr = scratch((count * topk, rope_dim), torch.bfloat16)
            _stage(_gather_sfag, (k, idx, selected_k))
            _stage(_gather_sfag, (kr, idx, selected_kr))
            selected_v = scratch((count * topk, dim), torch.bfloat16)
            _stage(_gather_sfag, (v, idx, selected_v))

            score_shape = (count * heads, topk)
            p, ds = (scratch(score_shape, torch.bfloat16) for _ in range(2))
            dot = scratch((count * heads,))
            _stage(_row_dot, (dy[qslice], saved_out[qslice], dot))
            _stage(_score_gradient_tiles, (
                q[qslice], selected_k, qr[qslice], selected_kr, dy[qslice], selected_v,
                softmax_max.flatten()[qslice], softmax_sum.flatten()[qslice], dot, p, ds, dot,
            ), (tla.Float32(scale_value),), (False,), blocks=min(count, capabilities.mixed_blocks))

            dq_tmp, dqr_tmp = scratch((count * heads, dim)), scratch((count * heads, rope_dim))
            _gemm(ds, selected_k, dq_tmp, (count, heads, dim, topk))
            _gemm(ds, selected_kr, dqr_tmp, (count, heads, rope_dim, topk))
            _convert(dq_tmp, dq.view(-1, dim)[qslice], scale_value)
            _convert(dqr_tmp, dqr.view(-1, rope_dim)[qslice], scale_value)

            idx_rows = indices[start:start + count]
            _stage(_sfag_grad_scatter_tiles, (ds, p, q[qslice], dy[qslice], idx_rows, dk_acc, dv_acc),
                   constants=(True,), blocks=min(count, capabilities.mixed_blocks))
            _stage(_sfag_grad_scatter_tiles, (ds, p, qr[qslice], qr[qslice], idx_rows, dkr_acc, dkr_acc),
                   constants=(False,), blocks=min(count, capabilities.mixed_blocks))

        if shared_kv:
            keys, values = dk.view(-1, dim), dv.view(-1, dim)
            tail = kv_rows % _KV_WRITEBACK_ROWS
            if tail:
                start = kv_rows - tail
                torch.mul(dkv_acc[start:, :dim], scale_value, out=keys[start:])
                values[start:].copy_(dkv_acc[start:, dim:])
                dkv_acc, keys, values = dkv_acc[:start], keys[:start], values[:start]
            if dkv_acc.numel():
                _stage(_convert_kv_pair, (dkv_acc, keys, values), (tla.Float32(scale_value),))
        else:
            _convert(dk_acc, dk, scale_value)
            _convert(dv_acc, dv, 1.0)
        _convert(dkr_acc, dkr, scale_value)
    return dq, dk, dv, dqr, dkr, scratch((0,))


def run_sfag(query, key, indices, d_out, out, softmax_max, softmax_sum, query_rope, key_rope, scale):
    """Run the model path with its five nonempty gradient outputs."""
    unbounded = (1 << 63) - 1
    return sparse_flash_attention_grad(
        query, key, key, indices, d_out, out, softmax_max, softmax_sum, None,
        scale, 1, query_rope, key_rope, None, None, "BSND", 3, unbounded, unbounded, 0,
    )[:5]
