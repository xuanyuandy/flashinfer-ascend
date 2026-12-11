"""Check the schedule exchanged by the two MLA AOT packages (C4A16)."""

import pytest

import flashinfer
from flashinfer.aclnn._ops import ensure_registered
from flashinfer.operators.attention.mixed_quant_flash_mla.cases import TOLERANCES, sample


def test_metadata_fake_uses_fixed_capacity_and_accepts_out():
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        cache_seqlens = torch.tensor([127], dtype=torch.int32)
        cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32)
        options = dict(quant_mode=2, max_seqlen_q=1, max_seqlen_kv=127)
        metadata = flashinfer.mixed_quant_flash_mla_metadata(cache_seqlens, 16, cu_seqlens_q, **options)
        assert metadata.shape == (2, 4096) and metadata.dtype == torch.int32
        out = torch.empty((2, 4096), dtype=torch.int32)
        assert flashinfer.mixed_quant_flash_mla_metadata(
            cache_seqlens, 16, cu_seqlens_q, out=out, **options) is out
        bad = torch.empty((2, 8), dtype=torch.int32)
        with pytest.raises(Exception):
            flashinfer.mixed_quant_flash_mla_metadata(
                cache_seqlens, 16, cu_seqlens_q, out=bad, **options)


@pytest.mark.parametrize("klen,heads", [(129, 16)])
@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_split_packages_exchange_mla_metadata(npu_runtime, aot_runtime, klen, heads):
    torch, torch_npu = npu_runtime
    ensure_registered()
    args, options, expected = sample(torch, torch_npu, heads=heads, klen=klen)
    device = args[0].device
    schedule = flashinfer.mixed_quant_flash_mla_metadata(
        args[3], heads, options["cu_seqlens_q"],
        seqused_q=torch.tensor([1], dtype=torch.int32, device=device),
        quant_mode=2, max_seqlen_q=1, max_seqlen_kv=klen,
        mask_mode=options["mask_mode"], backend="ascendc",
    )
    assert schedule.shape[0] == 2 and int(schedule[0, 0]) > 0
    out, lse = flashinfer.mixed_quant_flash_mla(*args, **{**options, "metadata": schedule})
    torch.npu.synchronize()
    for actual, reference, (atol, rtol) in zip((out, lse), expected, TOLERANCES):
        torch.testing.assert_close(actual.cpu(), reference, atol=atol, rtol=rtol)