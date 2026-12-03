"""Independent CPU FP64 oracle and deterministic arch22 QM2 acceptance cases."""

import math
import struct

from .operator import (
    CMP_TOPK,
    DEFAULT_SCALE,
    KV_BLOCK_SIZE,
    KV_RECORD_BYTES,
    NUM_HEADS_Q,
    QK_HEAD_DIM,
    ROPE_HEAD_DIM,
    V_HEAD_DIM,
)

GROUP_SIZE = 64
NUM_GROUPS = V_HEAD_DIM // GROUP_SIZE  # 8
FEAT_BYTES = V_HEAD_DIM + ROPE_HEAD_DIM * 2  # 640
PAGE_FEAT_BYTES = KV_BLOCK_SIZE * FEAT_BYTES  # 81920
PAGE_BYTES = KV_BLOCK_SIZE * KV_RECORD_BYTES  # 82944
SWA_WIN = 128

_E4M3FN_LUT = None
_E8M0_LUT = None


def _build_luts(torch):
    global _E4M3FN_LUT, _E8M0_LUT
    if _E4M3FN_LUT is not None:
        return _E4M3FN_LUT, _E8M0_LUT
    e4m3 = []
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0x0F and mant == 0x07:
            e4m3.append(float("nan"))
        elif exp == 0:
            e4m3.append(sign * (mant / 8.0) * (2.0 ** -6))
        else:
            e4m3.append(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
    e8m0 = [0.0 if c == 0 else (float("nan") if c == 255 else 2.0 ** (c - 127)) for c in range(256)]
    _E4M3FN_LUT = torch.tensor(e4m3, dtype=torch.float64)
    _E8M0_LUT = torch.tensor(e8m0, dtype=torch.float64)
    return _E4M3FN_LUT, _E8M0_LUT


def pack_planar_kv_blocks(torch, kv_nope_f32, kv_rope_bf16, *, view_dtype="uint8"):
    """Quantize [P, 128, 512] float32 nope + [P, 128, 64] bf16 rope to [P, 128, 1, 648] planar PA_BBND."""
    num_blocks = int(kv_nope_f32.shape[0])
    e4m3_lut, _ = _build_luts(torch)
    # Valid finite FP8 E4M3FN codes (skip 0x7F and 0xFF NaNs)
    valid_codes = [c for c in range(256) if not math.isnan(float(e4m3_lut[c]))]
    valid_vals = e4m3_lut[valid_codes].float()  # [254]
    valid_codes_t = torch.tensor(valid_codes, dtype=torch.uint8)

    nope = kv_nope_f32.float().reshape(num_blocks, KV_BLOCK_SIZE, NUM_GROUPS, GROUP_SIZE)
    amax = nope.abs().amax(dim=-1)  # [P, 128, 8]
    # Choose E8M0 power-of-two scale s = 2^(exp - 127) so amax / s <= 448.0
    scale_exp = torch.where(
        amax > 0,
        torch.ceil(torch.log2((amax / 240.0).clamp(min=2.0 ** -126))).clamp(-126, 126).to(torch.int32) + 127,
        torch.full_like(amax, 127, dtype=torch.int32),
    ).to(torch.uint8)
    scale_f32 = torch.pow(2.0, scale_exp.to(torch.float32) - 127.0)
    scaled = (nope / scale_f32.unsqueeze(-1)).clamp(-448.0, 448.0)

    # Quantize to nearest FP8 E4M3FN byte using torch.float8_e4m3fn if available, else LUT nearest
    if hasattr(torch, "float8_e4m3fn"):
        nope_u8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8).reshape(num_blocks, KV_BLOCK_SIZE, V_HEAD_DIM)
    else:
        flat = scaled.reshape(-1, 1)
        idx = (flat - valid_vals.unsqueeze(0)).abs().argmin(dim=-1)
        nope_u8 = valid_codes_t[idx].reshape(num_blocks, KV_BLOCK_SIZE, V_HEAD_DIM)

    rope_u8 = kv_rope_bf16.contiguous().view(torch.uint8).reshape(num_blocks, KV_BLOCK_SIZE, ROPE_HEAD_DIM * 2)
    feat = torch.cat([nope_u8, rope_u8], dim=-1).reshape(num_blocks, PAGE_FEAT_BYTES)
    scales = scale_exp.reshape(num_blocks, KV_BLOCK_SIZE * NUM_GROUPS)
    raw = torch.cat([feat, scales], dim=-1).reshape(num_blocks, KV_BLOCK_SIZE, 1, KV_RECORD_BYTES).contiguous()
    if view_dtype == "float8_e4m3fn":
        return raw.view(torch.float8_e4m3fn)
    return raw


def unpack_planar_kv_blocks(torch, kv_blocks):
    """Unpack [P, 128, 1, 648] planar PA_BBND into float64 nope [P, 128, 512] and rope [P, 128, 64]."""
    e4m3_lut, e8m0_lut = _build_luts(torch)
    raw = kv_blocks.detach().cpu().contiguous().view(torch.uint8)
    num_blocks = int(raw.shape[0])
    flat = raw.reshape(num_blocks, PAGE_BYTES)
    feat = flat[:, :PAGE_FEAT_BYTES].reshape(num_blocks, KV_BLOCK_SIZE, FEAT_BYTES)
    scale_u8 = flat[:, PAGE_FEAT_BYTES:].reshape(num_blocks, KV_BLOCK_SIZE, NUM_GROUPS).long()

    nope_u8 = feat[:, :, :V_HEAD_DIM].long()
    rope_u8 = feat[:, :, V_HEAD_DIM:].contiguous()
    nope_f64 = e4m3_lut[nope_u8].reshape(num_blocks, KV_BLOCK_SIZE, NUM_GROUPS, GROUP_SIZE)
    scales_f64 = e8m0_lut[scale_u8].unsqueeze(-1)
    nope_deq = (nope_f64 * scales_f64).reshape(num_blocks, KV_BLOCK_SIZE, V_HEAD_DIM)
    rope_f64 = rope_u8.view(torch.bfloat16).reshape(num_blocks, KV_BLOCK_SIZE, ROPE_HEAD_DIM).double()
    return nope_deq, rope_f64


def golden(
    torch, q, ori_kv, cmp_kv, ori_block_table, cmp_block_table,
    cmp_sparse_indices, seqused_ori_kv, seqused_cmp_kv, *,
    cu_seqlens_q=None, seqused_q=None, sinks=None, metadata=None,
    softmax_scale=DEFAULT_SCALE, cmp_mask_mode=3, layout_q="TND",
    return_softmax_lse=False, **_unused,
):
    """Exact CPU float64 oracle for arch22 QM2 (512+64) CSA."""
    is_tnd = layout_q == "TND"
    q_cpu = q.detach().cpu().double()
    ori_bt = ori_block_table.detach().cpu().long()
    cmp_bt = cmp_block_table.detach().cpu().long()
    cmp_idx = cmp_sparse_indices.detach().cpu().long()
    used_ori = seqused_ori_kv.detach().cpu().tolist()
    used_cmp = seqused_cmp_kv.detach().cpu().tolist()
    sinks_f64 = None if sinks is None else sinks.detach().cpu().double()

    ori_nope_blk, ori_rope_blk = unpack_planar_kv_blocks(torch, ori_kv)
    if cmp_kv is ori_kv:
        cmp_nope_blk, cmp_rope_blk = ori_nope_blk, ori_rope_blk
    else:
        cmp_nope_blk, cmp_rope_blk = unpack_planar_kv_blocks(torch, cmp_kv)

    batch = len(used_ori)
    if is_tnd:
        cu_list = cu_seqlens_q.detach().cpu().tolist()
        storage_q = [cu_list[b + 1] - cu_list[b] for b in range(batch)]
        out = torch.zeros((q_cpu.shape[0], NUM_HEADS_Q, V_HEAD_DIM), dtype=torch.bfloat16)
        lse_out = torch.zeros((1, q_cpu.shape[0], NUM_HEADS_Q), dtype=torch.float32)
    else:
        sq = int(q_cpu.shape[1])
        cu_list = [b * sq for b in range(batch + 1)]
        storage_q = [sq] * batch
        out = torch.zeros((batch, sq, NUM_HEADS_Q, V_HEAD_DIM), dtype=torch.bfloat16)
        lse_out = torch.zeros((batch, 1, sq, NUM_HEADS_Q), dtype=torch.float32)

    active_q = (
        [min(int(v), s) for v, s in zip(seqused_q.detach().cpu().tolist(), storage_q)]
        if seqused_q is not None else list(storage_q)
    )

    for b in range(batch):
        q_start = cu_list[b]
        q_used = active_q[b]
        ori_len = max(0, int(used_ori[b]))
        cmp_len = max(0, int(used_cmp[b]))

        for pos in range(storage_q[b]):
            if pos >= q_used:
                # Inactive trailing row (seqused_q < storage): output zeros, lse = sinks or -inf
                if return_softmax_lse:
                    lse_val = sinks_f64.float() if sinks_f64 is not None else torch.full((NUM_HEADS_Q,), float("-inf"))
                    if is_tnd:
                        lse_out[0, q_start + pos] = lse_val
                    else:
                        lse_out[b, 0, pos] = lse_val
                continue

            q_row = q_cpu[q_start + pos] if is_tnd else q_cpu[b, pos]  # [64, 576]
            q_nope, q_rope = q_row[:, :V_HEAD_DIM], q_row[:, V_HEAD_DIM:]
            idx_row = (cmp_idx[q_start + pos, 0] if is_tnd else cmp_idx[b, pos, 0]).tolist()

            # ORI sliding window (ori_mask_mode=4, win_left=127, win_right=0 -> SWA 128)
            anchor = ori_len - q_used + pos
            ori_end = min(ori_len, max(0, anchor + 1))
            ori_begin = max(0, ori_end - SWA_WIN)
            ori_toks = list(range(ori_begin, ori_end))

            # CMP sparse path (cmp_ratio=1, cmp_mask_mode=0 decode / 3 causal prefill)
            cmp_limit = cmp_len if cmp_mask_mode == 0 else min(cmp_len, max(0, cmp_len - q_used + pos + 1))
            cmp_toks = [t for t in idx_row if 0 <= t < cmp_limit]

            k_nope_parts, k_rope_parts = [], []
            if ori_toks:
                t_idx = torch.tensor(ori_toks, dtype=torch.long)
                phys = ori_bt[b, t_idx >> 7]
                off = t_idx & 127
                k_nope_parts.append(ori_nope_blk[phys, off])
                k_rope_parts.append(ori_rope_blk[phys, off])
            if cmp_toks:
                t_idx = torch.tensor(cmp_toks, dtype=torch.long)
                phys = cmp_bt[b, t_idx >> 7]
                off = t_idx & 127
                k_nope_parts.append(cmp_nope_blk[phys, off])
                k_rope_parts.append(cmp_rope_blk[phys, off])

            if not k_nope_parts:
                val = torch.zeros((NUM_HEADS_Q, V_HEAD_DIM), dtype=torch.bfloat16)
                lse_val = sinks_f64.float() if sinks_f64 is not None else torch.full((NUM_HEADS_Q,), float("-inf"))
            else:
                kn = torch.cat(k_nope_parts, dim=0)
                kr = torch.cat(k_rope_parts, dim=0)
                scores = (q_nope @ kn.T + q_rope @ kr.T) * float(softmax_scale)  # [64, N]
                row_max = scores.amax(dim=-1)
                if sinks_f64 is not None:
                    row_max = torch.maximum(row_max, sinks_f64)
                exp_s = torch.exp(scores - row_max.unsqueeze(-1))
                denom = exp_s.sum(dim=-1)
                if sinks_f64 is not None:
                    denom = denom + torch.exp(sinks_f64 - row_max)
                probs = exp_s / denom.unsqueeze(-1)
                val = (probs @ kn).to(torch.bfloat16)
                lse_val = (row_max + torch.log(denom)).float()

            if is_tnd:
                out[q_start + pos] = val
                if return_softmax_lse:
                    lse_out[0, q_start + pos] = lse_val
            else:
                out[b, pos] = val
                if return_softmax_lse:
                    lse_out[b, 0, pos] = lse_val

    if not return_softmax_lse:
        lse_out = torch.empty(0, dtype=torch.float32)
    return out, lse_out


def sample(
    torch, torch_npu, *,
    layout_q="TND", batch=2, q_lens=None, kv_lens=None, cmp_mask_mode=0,
    shared_kv=True, view_dtype="uint8", use_sinks=False, return_softmax_lse=False,
    use_seqused_q=False, seed=20261202,
):
    rng = torch.Generator().manual_seed(seed)
    if q_lens is None:
        q_lens = [6, 6] if batch == 2 else [6] * batch
    if kv_lens is None:
        kv_lens = [256, 300] if batch == 2 else [256] * batch
    batch = len(q_lens)

    def to_npu(t):
        return torch_npu.npu_format_cast(t.npu(), 2) if t.ndim == 4 else t.npu()

    is_tnd = layout_q == "TND"
    if is_tnd:
        total_q = sum(q_lens)
        q = (torch.randn((total_q, NUM_HEADS_Q, QK_HEAD_DIM), generator=rng) * 0.25).to(torch.bfloat16)
        cu_q = torch.tensor([0] + [sum(q_lens[:i + 1]) for i in range(batch)], dtype=torch.int32)
        idx_shape = (total_q, 1, CMP_TOPK)
    else:
        sq = max(q_lens)
        q = (torch.randn((batch, sq, NUM_HEADS_Q, QK_HEAD_DIM), generator=rng) * 0.25).to(torch.bfloat16)
        cu_q = None
        idx_shape = (batch, sq, 1, CMP_TOPK)

    max_blocks = max(1, max((k + KV_BLOCK_SIZE - 1) // KV_BLOCK_SIZE for k in kv_lens))
    num_phys = batch * max_blocks
    ori_nope = torch.randn((num_phys, KV_BLOCK_SIZE, V_HEAD_DIM), generator=rng) * 0.3
    ori_rope = (torch.randn((num_phys, KV_BLOCK_SIZE, ROPE_HEAD_DIM), generator=rng) * 0.2).to(torch.bfloat16)
    ori_kv = pack_planar_kv_blocks(torch, ori_nope, ori_rope, view_dtype=view_dtype)
    if shared_kv:
        cmp_kv = ori_kv
    else:
        cmp_nope = torch.randn((num_phys, KV_BLOCK_SIZE, V_HEAD_DIM), generator=rng) * 0.3
        cmp_rope = (torch.randn((num_phys, KV_BLOCK_SIZE, ROPE_HEAD_DIM), generator=rng) * 0.2).to(torch.bfloat16)
        cmp_kv = pack_planar_kv_blocks(torch, cmp_nope, cmp_rope, view_dtype=view_dtype)

    ori_bt = torch.arange(num_phys - 1, -1, -1, dtype=torch.int32).reshape(batch, max_blocks).contiguous()
    cmp_bt = ori_bt.clone() if shared_kv else torch.arange(num_phys, dtype=torch.int32).reshape(batch, max_blocks).contiguous()

    cmp_idx = torch.full(idx_shape, -1, dtype=torch.int32)
    q_off = 0
    for b in range(batch):
        klen = kv_lens[b]
        ql = q_lens[b]
        for pos in range(ql):
            lim = klen if cmp_mask_mode == 0 else min(klen, max(0, klen - ql + pos + 1))
            if lim > 0:
                valid_n = min(lim, 256 if lim <= 512 else CMP_TOPK)
                chosen = torch.randint(0, lim, (valid_n,), generator=rng, dtype=torch.int32)
                if is_tnd:
                    cmp_idx[q_off + pos, 0, :valid_n] = chosen
                else:
                    cmp_idx[b, pos, 0, :valid_n] = chosen
        q_off += ql

    seq_ori = torch.tensor(kv_lens, dtype=torch.int32)
    seq_cmp = seq_ori.clone()
    seq_q = torch.tensor([max(1, ql - 1) for ql in q_lens], dtype=torch.int32) if use_seqused_q else None
    sinks = (torch.randn((NUM_HEADS_Q,), generator=rng) * 0.5).float() if use_sinks else None

    expected = golden(
        torch, q, ori_kv, cmp_kv, ori_bt, cmp_bt, cmp_idx, seq_ori, seq_cmp,
        cu_seqlens_q=cu_q, seqused_q=seq_q, sinks=sinks,
        softmax_scale=DEFAULT_SCALE, cmp_mask_mode=cmp_mask_mode,
        layout_q=layout_q, return_softmax_lse=return_softmax_lse,
    )

    options = dict(
        cu_seqlens_q=None if cu_q is None else to_npu(cu_q),
        seqused_q=None if seq_q is None else to_npu(seq_q),
        sinks=None if sinks is None else to_npu(sinks),
        metadata=None,
        quant_mode=2,
        rope_head_dim=ROPE_HEAD_DIM,
        softmax_scale=DEFAULT_SCALE,
        cmp_ratio=1,
        ori_mask_mode=4,
        cmp_mask_mode=cmp_mask_mode,
        ori_win_left=127,
        ori_win_right=0,
        layout_q=layout_q,
        layout_kv="PA_BBND",
        topk_value_mode=1,
        return_softmax_lse=return_softmax_lse,
        backend="ascendc",
    )
    ori_dev = to_npu(ori_kv)
    cmp_dev = ori_dev if shared_kv else to_npu(cmp_kv)
    args = (to_npu(q), ori_dev, cmp_dev, to_npu(ori_bt), to_npu(cmp_bt),
            to_npu(cmp_idx), to_npu(seq_ori), to_npu(seq_cmp))
    return args, options, expected


CASE_PARAMETERS = (
    dict(layout_q="TND", q_lens=[6, 6], kv_lens=[256, 300], cmp_mask_mode=0, return_softmax_lse=True, seed=101),
    dict(layout_q="TND", q_lens=[6, 4], kv_lens=[1200, 1500], cmp_mask_mode=0, use_sinks=True, return_softmax_lse=True, seed=102),
    dict(layout_q="TND", q_lens=[6, 6], kv_lens=[256, 300], cmp_mask_mode=0, view_dtype="float8_e4m3fn", seed=103),
    dict(layout_q="TND", q_lens=[6, 6], kv_lens=[300, 400], cmp_mask_mode=0, shared_kv=False, use_sinks=True, seed=104),
    dict(layout_q="BSND", q_lens=[6, 6], kv_lens=[300, 300], cmp_mask_mode=0, return_softmax_lse=True, seed=105),
    dict(layout_q="BSND", q_lens=[6, 6], kv_lens=[300, 250], cmp_mask_mode=0, use_seqused_q=True, use_sinks=True, return_softmax_lse=True, seed=106),
    dict(layout_q="TND", q_lens=[32, 24], kv_lens=[512, 600], cmp_mask_mode=3, return_softmax_lse=True, seed=107),
    dict(layout_q="TND", q_lens=[64], kv_lens=[1400], cmp_mask_mode=3, use_sinks=True, seed=108),
    dict(layout_q="TND", q_lens=[32], kv_lens=[16], cmp_mask_mode=3, return_softmax_lse=True, seed=109),  # S2 < S1 empty prefix
    dict(layout_q="TND", q_lens=[6], kv_lens=[0], cmp_mask_mode=0, use_sinks=True, return_softmax_lse=True, seed=110),  # S2 = 0
)

# BF16 attention output & FP32 LSE tolerances (matches CANN BF16 quantization + FP32 accumulation).
TOLERANCES = ((0.02, 0.02), (0.01, 0.01))
