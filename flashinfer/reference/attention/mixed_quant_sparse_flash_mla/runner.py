"""Plain-PyTorch CPU float64 reference runner for attention.mixed_quant_sparse_flash_mla."""

from __future__ import annotations

from flashinfer.operators.attention.mixed_quant_sparse_flash_mla.cases import golden
from flashinfer.reference._shared import _require_torch


def run(
    q, ori_kv, cmp_kv, ori_block_table, cmp_block_table,
    cmp_sparse_indices, seqused_ori_kv, seqused_cmp_kv,
    cu_seqlens_q, seqused_q, sinks, metadata,
    attn_out, softmax_lse, **attributes,
):
    torch = _require_torch()
    device = q.device
    out_ref, lse_ref = golden(
        torch, q, ori_kv, cmp_kv, ori_block_table, cmp_block_table,
        cmp_sparse_indices, seqused_ori_kv, seqused_cmp_kv,
        cu_seqlens_q=cu_seqlens_q, seqused_q=seqused_q, sinks=sinks, metadata=metadata,
        softmax_scale=attributes["softmax_scale"],
        cmp_mask_mode=attributes["cmp_mask_mode"],
        layout_q=attributes["layout_q"],
        return_softmax_lse=attributes["return_softmax_lse"],
    )
    attn_out.copy_(out_ref.to(device))
    if attributes["return_softmax_lse"]:
        softmax_lse.copy_(lse_ref.to(device))
    return attn_out, softmax_lse
