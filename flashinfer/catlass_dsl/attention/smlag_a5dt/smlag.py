"""Public CATLASS DSL implementation of sparse flash MLA backward."""
import catlass.tla as tla
import torch

from .._sparse_grad_common._attention_device import attention_device
from .._sparse_grad_common._attention_grad_boundary import (
    _boundary_grad, _prepare_causal_prefix_grad, _sequence_value,
)
from .._sparse_grad_common._attention_grad_pipeline import _prepare_causal_indices, _stage
from .._sparse_grad_common._attention_grad_rope import _smlag_rope_cvc
from .kernels import _smlag_cvc


_PRECISE_PREFIX_ROWS = 128


def sparse_flash_mla_grad(
    query, d_out, out, lse, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
    cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv,
    seqused_cmp_kv, cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks,
    metadata, softmax_scale, cmp_ratio, ori_mask_mode, cmp_mask_mode,
    ori_win_left, ori_win_right, layout_q, layout_kv,
    *, query_rope=None, ori_key_rope=None, cmp_key_rope=None,
):
    """Run model-specialized BSND SMLA backward with dense or sparse KV banks.

    Supply all three RoPE tensors and the out/LSE from the corresponding forward.
    RoPE mode appends the query, original-key and compressed-key RoPE gradients.
    """
    rotary = (query_rope, ori_key_rope, cmp_key_rope)
    fixed_model_shape = (
        query.ndim == 4 and query.shape[0] == 1 and query.shape[2:] == (64, 512)
        and query.dtype == torch.bfloat16
        and ori_kv is not None and cmp_kv is not None
        and ori_kv.ndim == cmp_kv.ndim == 4 and min(ori_kv.shape[1], cmp_kv.shape[1]) > 0
        and cmp_sparse_indices is not None
        and cmp_sparse_indices.shape == (1, query.shape[1], 1, 2048)
    )
    if (not fixed_model_shape or torch.are_deterministic_algorithms_enabled()
            or cmp_ratio not in (1, 4)
            or (layout_q, layout_kv, ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right)
            != ("BSND", "BSND", 4, 3, 127, 0)
            or any(t is not None for t in (ori_sparse_indices, cu_seqlens_q,
                                           cu_seqlens_ori_kv, cu_seqlens_cmp_kv, sinks))):
        raise ValueError(
            "CATLASS SMLAG supports only BSND BF16 with B=1, N1=64, D=512, "
            "TopK=2048, cmp_ratio=1 or 4, SWA=128 and two KV banks"
        )

    cmp_ratio = int(cmp_ratio)
    _, rows, heads, dim = query.shape
    original_rows, compressed_rows = ori_kv.shape[1], cmp_kv.shape[1]
    topk = cmp_sparse_indices.shape[-1]
    if (ori_kv.shape != (1, original_rows, 1, dim) or cmp_kv.shape != (1, compressed_rows, 1, dim)
            or original_rows == 0 or compressed_rows == 0
            or d_out.shape != query.shape or out.shape != query.shape
            or lse.shape != (1, 1, rows, heads)
            or cmp_sparse_indices.shape != (1, rows, 1, topk)):
        raise ValueError("inconsistent SMLAG tensor shapes")
    types = ((torch.bfloat16, (query, d_out, out, ori_kv, cmp_kv)),
             (torch.float32, (lse,)), (torch.int32, (cmp_sparse_indices,)))
    rope_inputs = (query_rope, ori_key_rope, cmp_key_rope)
    use_rope = any(t is not None for t in rope_inputs)
    if use_rope:
        for name, rope, base in zip(("query_rope", "ori_key_rope", "cmp_key_rope"),
                                    rope_inputs, (query, ori_kv, cmp_kv)):
            if rope is None or rope.shape != (*base.shape[:-1], 64):
                raise ValueError(f"{name} must have shape {(*base.shape[:-1], 64)} in RoPE mode")
        types += ((torch.bfloat16, rope_inputs),)
    if query.device.type != "npu" or any(
        t.dtype != dtype or t.device != query.device or not t.is_contiguous()
        for dtype, tensors in types for t in tensors
    ):
        raise ValueError("CATLASS SMLAG requires contiguous tensors of the expected dtype on one NPU")
    device = query.device
    capabilities = attention_device(device)
    used_q = _sequence_value(seqused_q, rows, rows, device, "seqused_q")
    used_ori = _sequence_value(seqused_ori_kv, original_rows, original_rows, device, "seqused_ori_kv")
    used_cmp = _sequence_value(seqused_cmp_kv, compressed_rows, compressed_rows, device, "seqused_cmp_kv")
    if cmp_ratio == 4 and cmp_residual_kv is None:
        raise ValueError("cmp_residual_kv is required for compressed causal attention with ratio 4")
    residual = _sequence_value(cmp_residual_kv, cmp_ratio - 1, 0, device, "cmp_residual_kv")
    counts = []
    for lengths, maximum in ((ori_topk_length, 128), (cmp_topk_length, topk)):
        if lengths is not None:
            if (lengths.shape != (1, rows, 1) or lengths.device != device
                    or lengths.dtype != torch.int32 or (lengths < 0).any().item()):
                raise ValueError("topk lengths must be nonnegative int32 [B,S1,N2] on the query device")
            lengths = lengths.view(rows).clamp(max=maximum)
        counts.append(lengths)
    first_visible = used_cmp * cmp_ratio + residual - rows + 1
    fused_uncompressed = (
        cmp_ratio == 1 and used_q == rows and rows > _PRECISE_PREFIX_ROWS
        and used_ori == original_rows and used_ori >= rows
        and used_cmp == compressed_rows and used_cmp >= max(rows, topk)
        and all(length is None for length in counts)
    )
    if fused_uncompressed and use_rope:
        return _smlag_rope_full(
            query, d_out, out, lse, ori_kv, cmp_kv, cmp_sparse_indices, softmax_scale,
            query_rope, ori_key_rope, cmp_key_rope, first_visible, used_cmp, residual,
            fused_prefix=True,
        )
    if not fused_uncompressed and (cmp_ratio == 1 or used_q != rows or rows == 0 or first_visible // cmp_ratio < topk
            or used_ori != original_rows or used_ori - rows < 127
            or any(length is not None for length in counts)):
        return _boundary_grad(query, d_out, out, lse, None, cmp_kv, cmp_kv,
                              cmp_sparse_indices, softmax_scale, original=ori_kv,
                              qr=query_rope, kr=cmp_key_rope, original_rope=ori_key_rope,
                              used_q=used_q, used_kv=used_cmp, used_original=used_ori,
                              residual=residual, ori_counts=counts[0], cmp_counts=counts[1],
                              cmp_ratio=cmp_ratio)

    if use_rope:
        return _smlag_rope_full(query, d_out, out, lse, ori_kv, cmp_kv, cmp_sparse_indices,
                                softmax_scale, query_rope, ori_key_rope, cmp_key_rope,
                                first_visible, used_cmp, residual)

    q, dy, saved_out = (t.view(-1, dim) for t in (query, d_out, out))
    window_pad = max(0, rows + 127 - original_rows)
    padded_ori = torch.nn.functional.pad(ori_kv, (0, 0, 0, 0, window_pad, 0)) if window_pad else ori_kv
    ori, cmp = padded_ori.view(-1, dim), cmp_kv.view(-1, dim)
    indices = cmp_sparse_indices.view(rows, topk)
    dq = torch.empty_like(query)
    dori, dcmp = torch.empty_like(padded_ori), torch.empty_like(cmp_kv)
    norms = torch.empty_like(cmp_sparse_indices, dtype=torch.float32)

    def scratch(shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device=device)

    swa_rows = rows + 127
    accum = scratch((swa_rows + compressed_rows, dim))
    status = torch.empty((rows, 2), dtype=torch.int32, device=device)
    partial = scratch((2, rows, topk))
    with torch.npu.device(device):
        prefix_counts = status
        if fused_uncompressed:
            prefix_counts = indices.new_empty(rows)
            status = indices.new_empty(rows)
            safe = torch.empty_like(indices)
            _stage(_prepare_causal_indices, (indices, safe, prefix_counts, status),
                   (tla.Int32(first_visible),))
            indices = safe
        _stage(_smlag_cvc, (
            q, dy, ori, cmp, indices, dq.view(-1, dim), accum, lse.flatten(), saved_out,
            partial.flatten(), dori.view(-1, dim), dcmp.view(-1, dim), norms.view(rows, topk), status, prefix_counts,
        ), (tla.Int32(first_visible), tla.Float32(softmax_scale), tla.Int32(0), tla.Int32(rows)),
           constants=(capabilities.l2_bytes, fused_uncompressed, window_pad),
           blocks=min(rows, 32, capabilities.mixed_blocks))
    if status.cpu().amin().item() < 0:
        if fused_uncompressed:
            raise ValueError("active sparse index is outside its query's visible KV range")
        del accum, partial, dq, dori, dcmp, norms
        return _boundary_grad(query, d_out, out, lse, None, cmp_kv, cmp_kv, cmp_sparse_indices,
                              softmax_scale, original=ori_kv, used_q=used_q, used_kv=used_cmp,
                              used_original=used_ori, residual=residual)
    return dq, dori[:, window_pad:], dcmp, scratch((0,)), scratch((0,)), norms


def _smlag_rope_full(query, dy, out, lse, original, compressed, indices, scale,
                     qr, original_rope, compressed_rope, first_visible, used_cmp, residual, *, fused_prefix=False):
    """Accumulate SWA and compressed gradients in FP32 and write all nine public outputs."""
    _, rows, heads, dim = query.shape
    capabilities = attention_device(query.device)
    resident_blocks = min(32, capabilities.mixed_blocks)
    rope_dim = qr.shape[-1]
    swa_rows = rows + 127
    window_pad = max(0, swa_rows - original.shape[1])
    if window_pad:
        padding = (0, 0, 0, 0, window_pad, 0)
        original = torch.nn.functional.pad(original, padding)
        original_rope = torch.nn.functional.pad(original_rope, padding)
    token_rows = swa_rows + compressed.shape[1]
    topk = indices.shape[-1]
    dq, dqr, dori, dcmp, dori_rope, dcmp_rope = (
        torch.empty_like(tensor) for tensor in (query, qr, original, compressed, original_rope, compressed_rope)
    )
    kv_grad = query.new_empty((token_rows, dim), dtype=torch.float32)
    rope_grad = query.new_empty((token_rows, rope_dim), dtype=torch.float32)
    norms = lse.new_empty(indices.shape)
    prefix_rows = _PRECISE_PREFIX_ROWS if fused_prefix else 0
    if fused_prefix:
        kv_grad.zero_()
        rope_grad.zero_()
        norms.zero_()
        _prepare_causal_prefix_grad(
            query[0], dy[0], lse.view(rows, heads), None, compressed[0, :, 0],
            indices.view(rows, topk), scale, qr[0], compressed_rope[0, :, 0], dq[0], dqr[0],
            kv_grad, rope_grad, prefix_rows, window=original[0, -swa_rows:, 0],
            window_rope=original_rope[0, -swa_rows:, 0], window_pad=window_pad,
            norms=norms.view(rows, topk),
        )
    status = indices.new_empty((rows, 2))
    with torch.npu.device(query.device):
        _stage(_smlag_rope_cvc, (
            query.view(-1, dim), qr.view(-1, rope_dim), dy.view(-1, dim),
            original[0, -swa_rows:, 0], compressed.view(-1, dim),
            original_rope[0, -swa_rows:, 0], compressed_rope.view(-1, rope_dim), indices.view(rows, topk),
            dq.view(-1, dim), dqr.view(-1, rope_dim), kv_grad, rope_grad, lse.flatten(),
            out.view(-1, dim), dori.view(-1, dim), dcmp.view(-1, dim), dori_rope.view(-1, rope_dim),
            dcmp_rope.view(-1, rope_dim), norms.view(rows, topk), status,
        ), (tla.Int32(first_visible), tla.Float32(scale)),
           constants=(capabilities.l2_bytes, resident_blocks, prefix_rows, window_pad),
           blocks=min(rows - prefix_rows, resident_blocks))
    if status[prefix_rows:].cpu().amin().item() < 0:
        if fused_prefix:
            raise ValueError("active sparse index is outside its query's visible KV range")
        del kv_grad, rope_grad, dq, dqr, dori, dcmp, dori_rope, dcmp_rope, norms
        return _boundary_grad(query, dy, out, lse, None, compressed, compressed, indices, scale,
                              original=original, qr=qr, kr=compressed_rope, original_rope=original_rope,
                              used_q=rows, used_kv=used_cmp, used_original=original.shape[1], residual=residual)
    empty = lse.new_empty(0)
    return (dq, dori[:, window_pad:], dcmp, empty, empty, norms, dqr,
            dori_rope[:, window_pad:], dcmp_rope)


def run_smlag(query, d_out, out, lse, ori_kv, cmp_kv, cmp_indices, scale,
              query_rope=None, ori_key_rope=None, cmp_key_rope=None, *, cmp_ratio=4,
              cmp_residual_kv=None):
    """Run the model-specialized SMLAG path with compression ratio 1 or 4."""
    if cmp_ratio != 1 and cmp_residual_kv is None:
        cmp_residual_kv = query.new_zeros(1, dtype=torch.int32)
    cmp_mask = 0 if cmp_kv is None else 3
    return sparse_flash_mla_grad(
        query, d_out, out, lse, ori_kv, cmp_kv, None, cmp_indices, None, None, None,
        None, None, None, cmp_residual_kv,
        None, None, None, None, scale, cmp_ratio, 4, cmp_mask, 127, 0, "BSND", "BSND",
        query_rope=query_rope, ori_key_rope=ori_key_rope, cmp_key_rope=cmp_key_rope,
    )
