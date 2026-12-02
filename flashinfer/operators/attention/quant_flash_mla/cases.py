"""Independent CPU oracle and deterministic acceptance inputs for quant_flash_mla.

C4A16 (mode=2) golden decodes the PA_COMBINE_C4 400B row (ckv MXFP4 256B +
krope BF16 128B + e8m0 16B) and runs fp64 attention; C8A8 (mode=1) decodes FP8.
The oracle is global (whole-row) semantics; sectioned kernel alignment is covered
by the csrc C4A16 precision suite, not this capability oracle.
"""

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _decode_combine(torch, k_cache, block_table, seqlens, block_size):
    """UINT8 (Bn, Bs, 1, 400) -> list of per-batch BF16 K (len, 576)."""
    out = []
    for b, klen in enumerate(seqlens):
        rows = []
        for i in range(klen):
            row = k_cache[block_table[b, i // block_size], i % block_size, 0].to(torch.int32)
            fp4 = row[:256]
            lo, hi = fp4 & 0xF, (fp4 >> 4) & 0xF
            nib = torch.stack([lo, hi], dim=-1).reshape(-1)
            lut = torch.tensor(_E2M1, dtype=torch.float64)
            ckv = lut[nib]
            e8 = row[384:400].to(torch.int32)
            scale = torch.where(e8 == 0xFF, torch.zeros_like(e8, dtype=torch.float64),
                                torch.pow(2.0, (e8 - 127).double()))
            ckv = ckv.reshape(16, 32) * scale[:, None]
            ckv = ckv.reshape(512)
            krope = row[256:384].to(torch.uint8).view(torch.bfloat16).double()
            rows.append(torch.cat([ckv, krope]))
        out.append(torch.stack(rows).to(torch.bfloat16) if rows else torch.zeros(0, 576, dtype=torch.bfloat16))
    return out


def golden(torch, q, k_cache, *, block_table, cache_seqlens, quant_compute_mode=2,
           softmax_scale=None, mask_mode=0, return_softmax_lse=False,
           q_descale=None, k_descale=None, block_size=128, layout_q="TND"):
    scale = softmax_scale if softmax_scale and softmax_scale > 0 else 1 / 576 ** 0.5
    seqlens = cache_seqlens.cpu().tolist()
    if quant_compute_mode == 2:
        kv = _decode_combine(torch, k_cache.cpu(), block_table.cpu(), seqlens, block_size)
    else:
        kv = []
        kc = k_cache.cpu()
        for b, klen in enumerate(seqlens):
            rows = []
            for i in range(klen):
                row = kc[block_table[b, i // block_size], 0, i % block_size]
                rows.append(row.to(torch.float32).double() * float(k_descale.reshape(-1)[0]))
            kv.append(torch.stack(rows).to(torch.bfloat16) if rows else torch.zeros(0, 576, dtype=torch.bfloat16))
    q = q.cpu()
    if quant_compute_mode == 1 and q_descale is not None:
        q = q.double() * q_descale.cpu().double().unsqueeze(-1)
    heads = q.shape[-2]
    outputs, lses = [], []
    offset = 0
    for b, klen in enumerate(seqlens):
        qlen = q.shape[0] - offset if layout_q == "TND" and b == len(seqlens) - 1 else 1
        qb = q[offset:offset + qlen].double()
        k = kv[b].double()
        v = k[:, :512]
        s = qb @ k.T * scale
        if mask_mode == 3:
            delta = klen - qlen
            ii = torch.arange(qlen)[:, None]
            jj = torch.arange(klen)[None, :]
            s = s.masked_fill(jj > ii + delta, float("-inf"))
        m = s.amax(dim=-1, keepdim=True)
        e = (s - m).exp()
        denom = e.sum(dim=-1, keepdim=True)
        o = (e @ v) / denom
        outputs.append(o.to(torch.bfloat16))
        lses.append((m.squeeze(-1) + denom.squeeze(-1).log()))
        offset += qlen
    out = torch.cat(outputs, dim=0)
    if not return_softmax_lse:
        return out, torch.empty(0)
    lse = torch.cat([x.reshape(-1, heads) for x in lses], dim=0).T.reshape(heads, -1)
    return out, lse.float()


def _quant_mxfp4(torch, ckv):
    """BF16 (B,S,512) -> (fp4 packed uint8 (B,S,256), e8m0 uint8 (B,S,16))."""
    x = ckv.double().reshape(*ckv.shape[:-1], 16, 32)
    amax = x.abs().amax(dim=-1, keepdim=True)
    e8 = torch.clamp(torch.ceil(torch.log2(amax.clamp_min(1e-30))) + 127, 0, 254)
    e8 = torch.where(amax == 0, torch.zeros_like(e8), e8)
    scale = torch.pow(2.0, e8 - 127)
    xn = x / scale
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    mag = xn.abs().clamp_max(6.0)
    idx = torch.bucketize(mag, torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]))
    sign = (xn < 0).to(torch.int32) << 3
    code = (idx.to(torch.int32) | sign).reshape(*ckv.shape[:-1], 512)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    return packed, e8.to(torch.uint8).squeeze(-1)


def make_metadata(torch, klen, mode, heads, aic_num, aiv_num):
    """单 section 单核全覆盖、无 split-K 的调度 metadata（batch=1, KV_N=1, arch35）。

    kernel 按扁平 uint32 读: header(16) + FA[aic][16] + FD[aiv][16]，全部落在第 0 行。
    core0 的 bnEnd=B*KV_N=1、mEnd=s2End=0 表示独占整个迭代空间（bn 进位到 1 即停），
    无 head/tail split -> 结果直写 attn_out，不经 workspace/FD 规约，数学语义与全局
    attention 一致。header[2]/[3] 为 mBase/s2Base（arch35: C4=64/128, FP8=64/256）。
    """
    stride = 16
    row = stride + 1 * 1 * (aic_num + aiv_num) * stride  # = checker requiredRowSize (B=1,KV_N=1)
    meta = torch.zeros(2, row, dtype=torch.int32)
    h = meta[0]
    h[0] = 1                          # sectionNum
    h[1] = 0                          # isFD=0: 无 FlashDecode
    h[2] = 64                         # mBaseSize
    h[3] = 128 if mode == 2 else 256  # s2BaseSize: C4=128, FP8=256
    h[4] = aic_num
    h[5] = aiv_num
    h[15] = 0                         # needInitOutput
    fa = h[stride:stride + aic_num * stride].view(aic_num, stride)
    # core0: [bnStart,mStart,s2Start, bnEnd,mEnd,s2End, wsIdx]
    fa[0, 0:7] = torch.tensor([0, 0, 0, 1, 0, 0, 0], dtype=torch.int32)
    return meta


def sample(torch, torch_npu, *, heads=16, qlen=1, klen=129, mode=2, causal=True, lse=True,
           block_size=128):
    rng = torch.Generator().manual_seed(20261201 + heads + klen)
    batch = 1
    q = (torch.randn(sum([qlen]) * batch, heads, 576, generator=rng) * 0.2).to(torch.bfloat16)
    ckv = (torch.randn(batch, klen, 512, generator=rng) * 0.5).to(torch.bfloat16)
    krope = (torch.randn(batch, klen, 64, generator=rng) * 0.2).to(torch.bfloat16)
    nblocks = (klen + block_size - 1) // block_size + 1
    table = torch.arange(nblocks - 1, -1, -1, dtype=torch.int32).reshape(batch, nblocks)
    if mode == 2:
        fp4, e8 = _quant_mxfp4(torch, ckv)
        cache = torch.zeros(nblocks, block_size, 1, 400, dtype=torch.uint8)
        for i in range(klen):
            b, off = i // block_size, i % block_size
            cache[table[0, b], off, 0, :256] = fp4[0, i]
            cache[table[0, b], off, 0, 256:384] = krope[0, i].view(torch.uint8)
            cache[table[0, b], off, 0, 384:400] = e8[0, i]
        k_cache = cache
        qd = kd = None
    else:
        kfull = torch.cat([ckv, krope], dim=-1)
        kmax = kfull.abs().max().clamp_min(1e-8)
        ks = 448.0 / kmax
        kq = (kfull.float() * ks).clamp(-448, 448).to(torch.float8_e4m3fn)
        cache = torch.zeros(nblocks, 1, block_size, 576, dtype=torch.float8_e4m3fn)
        for i in range(klen):
            cache[table[0, i // block_size], 0, i % block_size] = kq[0, i]
        k_cache = cache
        qmax = q.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        qs = 448.0 / qmax
        q = (q.float() * qs).clamp(-448, 448).to(torch.float8_e4m3fn)
        qd = (1.0 / qs).reshape(q.shape[0], heads).float()
        kd = (1.0 / ks).reshape(1).float()
    scale = 1 / 576 ** 0.5
    seqlens = torch.tensor([klen], dtype=torch.int32)
    # TND (packed) 契约: 必须提供 cu_seqlens_q (B+1,) 累积偏移, 且 seqused_q 与
    # max_seqlen_q 至少一个。batch=1, qlen 个 query token -> [0, qlen], max_seqlen_q=qlen。
    cu_seqlens_q = torch.tensor([0, qlen], dtype=torch.int32)
    # mask_mode=3 (CAUSAL) requires the 2048x2048 int8 mask (1=masked);
    # mask_mode=0 forbids attn_mask (host checker contract).
    mask = torch.triu(torch.ones(2048, 2048, dtype=torch.bool), diagonal=1).to(torch.int8) if causal else None
    def dev(t):
        return None if t is None else torch_npu.npu_format_cast(t.npu(), 2)
    props = torch_npu.npu.get_device_properties()
    metadata = make_metadata(torch, klen, mode, heads, props.cube_core_num, props.vector_core_num)
    options = dict(quant_compute_mode=mode, softmax_scale=scale,
                   mask_mode=3 if causal else 0, return_softmax_lse=lse,
                   layout_q="TND", layout_kv="PA_COMBINE_C4" if mode == 2 else "PA_BNBD",
                   layout_out="TND", backend="ascendc",
                   cu_seqlens_q=dev(cu_seqlens_q), max_seqlen_q=qlen,
                   metadata=dev(metadata),
                   q_descale=dev(qd), k_descale=dev(kd), attn_mask=dev(mask))
    expected = golden(torch, q, k_cache, block_table=table, cache_seqlens=seqlens,
                      quant_compute_mode=mode, softmax_scale=scale,
                      mask_mode=options["mask_mode"], return_softmax_lse=lse,
                      q_descale=qd, k_descale=kd, block_size=block_size)
    args = (dev(q), dev(k_cache), dev(table), dev(seqlens))
    return args, options, expected


CASE_PARAMETERS = (
    dict(),
    dict(heads=64, klen=1024, causal=False),
    dict(heads=128, lse=False),
    dict(klen=127, heads=16),
    dict(mode=1, heads=16, klen=129),
    dict(mode=1, heads=64, klen=1024, lse=False),
)
# (atol, rtol) per output: attn BF16, lse FP32. C4A16 FP4 grid loss is format-inherent.
TOLERANCES = ((0.0078125, 1e-4), (0.005, 2.5e-5))