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


def _compress_grouped(values, ratio):
    rows = values.shape[0] // ratio * ratio
    if rows == 0:
        return values.new_empty((0, values.shape[-1]))
    groups = values[:rows].reshape(-1, ratio, values.shape[-1])
    weights = torch.softmax(groups, dim=1)
    return (groups * weights).sum(dim=1), weights, groups


def rms_norm(values, weight, epsilon=RMS_NORM_EPSILON):
    """Apply weighted RMSNorm over every complete row."""
    if weight.shape != (values.shape[-1],):
        raise ValueError("RMSNorm weight must match the compressed dimension")
    source = values.float()
    rms = source.square().mean(dim=-1, keepdim=True)
    return source * torch.rsqrt(rms + epsilon) * weight.float()


def golden_with_ratio(x, wkv, wgate, norm_weight, cmp_ratio, ape=None):
    """Return fused weighted RMSNorm compressed KV, softmax weights, and raw grouped KV."""
    xf = x.float().reshape(-1, x.shape[-1])
    kv = xf @ wkv.float().T
    score = xf @ wgate.float().T
    if ape is not None:
        score = score + ape.float().repeat(
            (score.shape[0] // cmp_ratio, 1))[:score.shape[0]]
    compressed, weights, groups = _compress_grouped(kv, cmp_ratio)
    score_groups = score[:score.shape[0] // cmp_ratio * cmp_ratio].reshape(
        -1, cmp_ratio, score.shape[-1])
    return rms_norm(compressed, norm_weight), weights, groups


def sample(torch_module, torch_npu, **configuration):
    torch = torch_module
    h = configuration["h"]
    d = configuration["d"]
    coff = configuration["coff"]
    cmp_ratio = configuration["cmp_ratio"]
    if "t" in configuration:
        t = configuration["t"]
        x = torch.randn((t, h), dtype=torch.float32)
        cu = torch.tensor([0, t], dtype=torch.int32)
    else:
        b, s = configuration["b"], configuration["s"]
        x = torch.randn((b, s, h), dtype=torch.float32)
        cu = None
    wkv = torch.randn((coff * d, h), dtype=torch.float32) * 0.01
    wgate = torch.randn((coff * d, h), dtype=torch.float32) * 0.01
    norm_weight = torch.rand((coff * d,), dtype=torch.float32) * 0.5 + 0.75
    state = torch.zeros((8, 128, 2 * coff * d), dtype=torch.float32)
    table_shape = (1,) if configuration["cache_mode"] == 2 else (1, 2)
    table = torch.zeros(table_shape, dtype=torch.int32)
    seqused = torch.tensor(configuration["seqused"], dtype=torch.int32)
    start_pos = torch.tensor(configuration["start_pos"], dtype=torch.int32)
    ape = torch.zeros((cmp_ratio, coff * d), dtype=torch.float32)
    expected = golden_with_ratio(x, wkv, wgate, norm_weight, cmp_ratio, ape)
    npu = lambda value: None if value is None else value.npu()
    args = (npu(x), npu(wkv), npu(wgate), npu(state), npu(norm_weight), cmp_ratio)
    options = dict(
        ape=npu(ape), state_block_table=npu(table), cu_seqlens=npu(cu),
        seqused=npu(seqused), start_pos=npu(start_pos), coff=coff,
        cache_mode=configuration["cache_mode"],
    )
    return args, options, expected
