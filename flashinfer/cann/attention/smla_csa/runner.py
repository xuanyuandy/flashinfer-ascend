"""Execute Mode 3 CSA with the Ascend910B native sparse attention operator."""

from flashinfer.operators.attention.smla_csa.operator import SEQ_LEN, TOKEN_SHAPES


_CMP_CAPACITY = TOKEN_SHAPES[3][-1]
_ORI_WINDOW = 128
_EDGE = _ORI_WINDOW - 1
_MAX_BATCH_WITH_OUTPUT_BUFFER = 8
_MAX_BATCH_WITH_NATIVE_OUTPUT = 12


def _index_geometry(device):
    import torch

    rows = torch.arange(SEQ_LEN, device=device, dtype=torch.int32).view(-1, 1)
    columns = torch.arange(_CMP_CAPACITY, device=device, dtype=torch.int32)
    window = torch.arange(_ORI_WINDOW, device=device, dtype=torch.int32)
    ori = (rows - _EDGE).clamp_min(0) + window
    positions = torch.arange(_ORI_WINDOW + _CMP_CAPACITY, device=device, dtype=torch.int32)
    early_columns = positions - (rows[:_EDGE] + 1)
    early_gather = early_columns.clamp(0, _CMP_CAPACITY - 1).long()
    return rows, columns, ori, positions, early_columns, early_gather


def _sfa_indices(indices, lengths, geometry):
    import torch

    rows, columns, ori, positions, early_columns, early_gather = geometry
    # The native operator stops at the first -1, so the CMP prefix must
    # immediately follow the visible ORI tokens on the first 127 queries.
    group = indices.shape[0]
    count = torch.minimum(lengths, rows + 1)
    cmp = torch.where(columns < count, indices + SEQ_LEN, -1)
    combined = torch.cat((ori.expand(group, -1, -1), cmp), dim=-1)

    selected = indices[:, :_EDGE].gather(2, early_gather.expand(group, -1, -1))
    early = torch.where(
        early_columns < 0,
        positions,
        torch.where(early_columns < count[:, :_EDGE], selected + SEQ_LEN, -1),
    )
    combined[:, :_EDGE].copy_(early)
    return combined.view(group, SEQ_LEN, 1, -1)


def run(q, ori_kv, cmp_kv, cmp_sparse_indices, cmp_topk_length,
        q_rope, ori_kv_rope, cmp_kv_rope, sinks, out, lse, *, softmax_scale, return_softmax_lse):
    import torch
    import torch_npu

    with torch.npu.device(q.device):
        inputs = (q, ori_kv, cmp_kv, cmp_sparse_indices, cmp_topk_length,
                  q_rope, ori_kv_rope, cmp_kv_rope)
        query, ori, cmp, indices, lengths, query_rope, ori_rope, cmp_rope = (
            tensor.view(-1, SEQ_LEN, *shape) for tensor, shape in zip(inputs, TOKEN_SHAPES)
        )
        batch = query.shape[0]
        # Limit the size of a single native output allocation. The configured
        # limit is lower when the caller's output buffer is already allocated.
        max_batch = _MAX_BATCH_WITH_NATIVE_OUTPUT if out is None else _MAX_BATCH_WITH_OUTPUT_BUFFER
        group = batch if batch <= max_batch and sinks is None else 1
        if group < batch and out is None:
            out = torch_npu.npu_format_cast(torch.empty(q.shape, dtype=q.dtype, device=q.device), 2)
        output = out.view_as(query) if out is not None else None
        heads = q.shape[-2]
        stats = None
        if return_softmax_lse:
            lse_shape = (batch, 1, SEQ_LEN, heads) if q.ndim == 4 else (1, q.shape[0], heads)
            if group < batch and lse is None:
                lse = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
            if lse is not None:
                stats = lse.view(batch, SEQ_LEN, heads)
        geometry = _index_geometry(q.device)
        need_stats = sinks is not None or return_softmax_lse
        for start in range(0, batch, group):
            sequence = slice(start, start + group)
            ids = _sfa_indices(indices[sequence, :, 0], lengths[sequence], geometry)
            kv = torch.cat((ori[sequence], cmp[sequence]), dim=1)
            kv_rope = torch.cat((ori_rope[sequence], cmp_rope[sequence]), dim=1)
            result, maximum, total = torch_npu.npu_sparse_flash_attention(
                query[sequence], kv, kv, ids, softmax_scale,
                query_rope=query_rope[sequence], key_rope=kv_rope,
                layout_query="BSND", layout_kv="BSND", sparse_block_size=1,
                sparse_mode=0, attention_mode=2, return_softmax_lse=need_stats,
            )
            if need_stats:
                attention_lse = total.log_().add_(maximum).view(group, SEQ_LEN, heads)
            destination = result if output is None else output[sequence]
            if sinks is not None:
                weight = torch.sigmoid(attention_lse - sinks).to(result.dtype)
                torch.mul(result, weight.unsqueeze(-1), out=destination)
            elif output is not None:
                destination.copy_(result)
            if return_softmax_lse:
                if sinks is not None:
                    attention_lse = torch.logaddexp(attention_lse, sinks)
                if stats is None:
                    lse = torch_npu.npu_format_cast(attention_lse.view(lse_shape), 2)
                else:
                    stats[sequence].copy_(attention_lse)
        if out is None:
            out = torch_npu.npu_format_cast(result.view_as(q), 2)
        if lse is None:
            lse = torch.empty((0,), dtype=torch.float32, device=q.device)
        return out, lse
