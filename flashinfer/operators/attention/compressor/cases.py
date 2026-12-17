"""Minimal independent CPU oracle and model-derived Compressor cases."""

import torch


RMS_NORM_EPSILON = 1.0e-6

CASE_PARAMETERS = (
    dict(name="decode_6x5120", t=6, h=5120, d=512, cmp_ratio=2, coff=1,
         seqused=(6,), start_pos=(0,), cache_mode=2),
    dict(name="decode_8x5120", t=8, h=5120, d=512, cmp_ratio=2, coff=1,
         seqused=(8,), start_pos=(0,), cache_mode=2),
    dict(name="decode_32x5120", t=32, h=5120, d=512, cmp_ratio=2, coff=1,
         seqused=(32,), start_pos=(0,), cache_mode=2),
    dict(name="mixed_2req", t=10, h=5120, d=512, cmp_ratio=2, coff=1,
         seqused=(6, 4), start_pos=(3, 9), cache_mode=2),
    dict(name="bsh_6x4", b=6, s=4, h=5120, d=512, cmp_ratio=4, coff=2,
         seqused=(4,) * 6, start_pos=(0,) * 6, cache_mode=1),
)


# Only the compressed output is materialized during inference.
TOLERANCES = ((0.015625, 0.008), (0.0, 0.0), (0.0, 0.0))


def comparison_mask(output_index, reference):
    if output_index:
        return torch.zeros_like(reference, dtype=torch.bool)
    return None


def rms_norm(values, weight, epsilon=RMS_NORM_EPSILON):
    """Accumulate in FP32 after rounding the pooled row to the model dtype."""
    if weight.shape != (values.shape[-1],):
        raise ValueError("RMSNorm weight must match the compressed dimension")
    source = values.bfloat16().float() if weight.dtype == torch.bfloat16 else values.float()
    rms = source.square().mean(dim=-1, keepdim=True)
    return source * torch.rsqrt(rms + epsilon) * weight.float()


def golden_with_ratio(x, wkv, wgate, norm_weight, cmp_ratio, ape=None):
    """Reference for complete groups, using gate logits for the softmax."""
    xf = x.float().reshape(-1, x.shape[-1])
    rows = xf.shape[0] // cmp_ratio * cmp_ratio
    shape = (rows // cmp_ratio, cmp_ratio, wkv.shape[0])
    groups = (xf[:rows] @ wkv.float().T).reshape(shape)
    scores = (xf[:rows] @ wgate.float().T).reshape(shape)
    if ape is not None:
        scores = scores + ape.float()
    weights = torch.softmax(scores, dim=1)
    pooled = (groups * weights).sum(dim=1)
    return rms_norm(pooled, norm_weight), weights, groups


def sample(torch_module, torch_npu, **configuration):
    """Build the declared ring and single-group BSH cases with empty initial state."""
    h, d = configuration["h"], configuration["d"]
    coff, ratio = configuration["coff"], configuration["cmp_ratio"]
    lengths, starts = configuration["seqused"], configuration["start_pos"]
    batch = len(lengths)
    ring = configuration["cache_mode"] == 2
    generator = torch.Generator().manual_seed(20261214)

    def rand(shape, scale=1.0):
        return (torch.randn(shape, generator=generator) * scale).bfloat16()

    shape = (configuration["t"], h) if ring else (batch, configuration["s"], h)
    x = rand(shape)
    wkv, wgate = (rand((coff * d, h), 0.01) for _ in range(2))
    gamma = (torch.rand(d, generator=generator) * 0.5 + 0.75).bfloat16()
    state = torch.zeros((batch * 2, 128, 2 * coff * d))
    table = torch.arange(1, batch + 1, dtype=torch.int32)
    cu = torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32) if ring else None
    if ring:
        expected = torch.zeros((shape[0], d), dtype=x.dtype)
        for base, length, start in zip(cu.tolist(), lengths, starts):
            segment = x[base:base + length]
            # The initial prefix in the ring has zero KV and zero gate logits.
            prefix = start % ratio
            padded = torch.cat((x.new_zeros((prefix, h)), segment))
            result = golden_with_ratio(padded, wkv, wgate, gamma, ratio)[0]
            expected[base + ratio - prefix - 1:base + length:ratio] = result.bfloat16()
        aux_shape = (shape[0] // ratio + batch, coff * ratio, d)
    else:
        table = torch.arange(batch * 2, dtype=torch.int32).reshape(batch, 2)
        # The first group has no preceding group in the overlap branch.
        result = golden_with_ratio(x, wkv[-d:], wgate[-d:], gamma, ratio)[0]
        expected = result.reshape(batch, 1, d).bfloat16()
        aux_shape = (batch, 1, coff * ratio, d)
    args = tuple(t.npu() for t in (x, wkv, wgate, state, gamma))
    options = dict(
        ape=torch.zeros((ratio, coff * d)).npu(), state_block_table=table.npu(),
        cu_seqlens=cu.npu() if ring else None, seqused=torch.tensor(lengths, dtype=torch.int32).npu(),
        start_pos=torch.tensor(starts, dtype=torch.int32).npu(), cmp_ratio=ratio, coff=coff,
        cache_mode=configuration["cache_mode"],
    )
    return args, options, (expected, torch.empty(aux_shape), torch.empty(aux_shape))
