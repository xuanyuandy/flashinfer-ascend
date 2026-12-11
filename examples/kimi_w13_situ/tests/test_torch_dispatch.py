"""Check the installed Kimi W13 Torch operator on an Ascend 950DT."""

import pytest
import torch
import torch_npu

from vllm_ascend.ops import kimi_catlass_situ_decode, kimi_catlass_situ_prefill
from vllm_ascend.ops.kimi_catlass_situ_adapter import PreparedGroupedMatmulSituQuant


@pytest.fixture(scope="module", params=[14, 28])
def prepared(request):
    experts = request.param
    weight = torch.randint(0, 256, (experts, 6144, 1792), device="npu", dtype=torch.uint8)
    scale = torch.randint(122, 126, (experts, 6144, 56, 2), device="npu", dtype=torch.uint8)
    return PreparedGroupedMatmulSituQuant.from_model(weight.view(torch.float4_e2m1fn_x2), scale)


@pytest.mark.parametrize(
    "m",
    [
        1,
        4,
        7,
        8,
        13,
        14,
        28,
        56,
        112,
        224,
        225,
        256,
        448,
        449,
        512,
        640,
        672,
        673,
        768,
        896,
        897,
        926,
        1024,
        1028,
        1120,
        1121,
        1200,
        1344,
        1345,
        2048,
        2688,
        2689,
        3136,
        3584,
        3585,
        4096,
    ],
)
@pytest.mark.parametrize("group_list_type", [0, 1])
def test_dispatch_matches_direct_dsl(prepared, m, group_list_type):
    x, scale = torch_npu.npu_dynamic_mx_quant(
        torch.randn(m, 3584, dtype=torch.bfloat16, device="npu"), dst_type=torch.float8_e4m3fn
    )
    experts = prepared.decode_weight.shape[0]
    counts = torch.tensor([m // experts + (i < m % experts) for i in range(experts)], device="npu", dtype=torch.int64)
    groups = counts if group_list_type else counts.cumsum(0)
    dw, ds = prepared.decode_weight, prepared.decode_scale
    pw, ps = prepared.prefill_weight, prepared.prefill_scale
    if m <= experts * 96:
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


@pytest.mark.parametrize("pattern", ["single_expert", "half_zero", "skewed"])
@pytest.mark.parametrize("group_list_type", [0, 1])
def test_nonuniform_routing_matches_direct_dsl(prepared, pattern, group_list_type):
    experts = prepared.decode_weight.shape[0]
    if pattern == "single_expert":
        counts_list = [0] * experts
        counts_list[experts // 2] = 256
    elif pattern == "half_zero":
        counts_list = [64 if i % 2 == 0 else 0 for i in range(experts)]
    else:
        counts_list = [1 + (i * 11) % 73 for i in range(experts)]
    m = sum(counts_list)
    x, scale = torch_npu.npu_dynamic_mx_quant(
        torch.randn(m, 3584, dtype=torch.bfloat16, device="npu"), dst_type=torch.float8_e4m3fn
    )
    counts = torch.tensor(counts_list, device="npu", dtype=torch.int64)
    groups = counts if group_list_type else counts.cumsum(0)
    dw, ds = prepared.decode_weight, prepared.decode_scale
    reference = kimi_catlass_situ_decode.run(x, scale.view(torch.float8_e8m0fnu), dw, ds, groups, group_list_type)
    actual = prepared(x, scale.view(torch.uint8), groups, group_list_type, 4.0, 25.0)
    for expected, result in zip(reference, actual):
        assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))
