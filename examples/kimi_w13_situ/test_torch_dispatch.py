"""Check the installed Kimi W13 Torch operator on an Ascend 950DT."""

import pytest
import torch
import torch_npu

from vllm_ascend.ops import kimi_catlass_situ_decode, kimi_catlass_situ_prefill
from vllm_ascend.ops.kimi_catlass_situ_adapter import PreparedGroupedMatmulSituQuant


@pytest.fixture(scope="module")
def prepared():
    weight = torch.randint(0, 256, (28, 6144, 1792), device="npu", dtype=torch.uint8)
    scale = torch.randint(122, 126, (28, 6144, 56, 2), device="npu", dtype=torch.uint8)
    return PreparedGroupedMatmulSituQuant.from_model(weight.view(torch.float4_e2m1fn_x2), scale)


@pytest.mark.parametrize("m", [4, 2688, 2689, 4192])
@pytest.mark.parametrize("group_list_type", [0, 1])
def test_dispatch_matches_direct_dsl(prepared, m, group_list_type):
    x, scale = torch_npu.npu_dynamic_mx_quant(
        torch.randn(m, 3584, dtype=torch.bfloat16, device="npu"), dst_type=torch.float8_e4m3fn
    )
    counts = torch.tensor([m // 28 + (i < m % 28) for i in range(28)], device="npu", dtype=torch.int64)
    groups = counts if group_list_type else counts.cumsum(0)
    dw, ds = prepared.decode_weight, prepared.decode_scale
    pw, ps = prepared.prefill_weight, prepared.prefill_scale
    if m in kimi_catlass_situ_decode.DECODE_ROWS:
        kernel, w, ws = kimi_catlass_situ_decode, dw, ds
    else:
        kernel, w, ws = kimi_catlass_situ_prefill, pw, ps
    reference = kernel.run(x, scale.view(torch.float8_e8m0fnu), w, ws, groups, group_list_type)
    op = torch.ops._C_ascend.grouped_matmul_situ_quant_catlass.default
    args = (x, scale.view(torch.uint8), groups, dw, ds, pw, ps)
    actual = op(*args, group_list_type=group_list_type)
    meta = op(*(t.to("meta") for t in args), group_list_type=group_list_type)
    for expected, result, inferred in zip(reference, actual, meta):
        assert result.dtype == inferred.dtype == expected.dtype
        assert result.shape == inferred.shape == expected.shape
        assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))
