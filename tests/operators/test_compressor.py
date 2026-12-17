"""CPU contract tests for the migrated Compressor wrapper and oracle."""

import pytest
import torch

from flashinfer.operators.attention.compressor import cases
from flashinfer.operators.attention.compressor.operator import OPERATOR, infer
from flashinfer.ascendc.attention.compressor.implementation import IMPLEMENTATION
from flashinfer._resources import source_root


def _metadata_case(shape=(6, 5120), cmp_ratio=2, cache_mode=2, grad_enabled=False):
    x = torch.empty(shape, dtype=torch.bfloat16)
    wkv = torch.empty((512, 5120), dtype=torch.bfloat16)
    return dict(
        x=x, wkv=wkv, wgate=wkv.clone(), state_cache=torch.empty((4, 128, 1024)),
        norm_weight=torch.ones((512,), dtype=torch.bfloat16),
        ape=None, state_block_table=torch.empty((1,), dtype=torch.int32),
        cu_seqlens=torch.tensor([0, 6], dtype=torch.int32),
        seqused=torch.tensor([6], dtype=torch.int32),
        start_pos=torch.tensor([0], dtype=torch.int32), cmp_ratio=cmp_ratio,
        coff=1, cache_mode=cache_mode, state_cache_stride_dim0=131072,
        grad_enabled=grad_enabled,
    )


def test_token_aligned_metadata_only_for_a2_ring_decode():
    invocation = infer(_metadata_case(), None)
    assert tuple(invocation.outputs[0].shape) == (6, 512)
    assert tuple(invocation.outputs[1].shape) == (4, 2, 512)
    ordinary = infer(_metadata_case(cache_mode=1), None)
    assert tuple(ordinary.outputs[0].shape) == (4, 512)
    grads = infer(_metadata_case(grad_enabled=True), None)
    assert tuple(grads.outputs[0].shape) == (4, 512)


def test_bsh_and_th_metadata():
    args = _metadata_case(shape=(6, 4, 5120), cmp_ratio=4)
    args["cu_seqlens"] = None
    args["state_block_table"] = torch.empty((6, 2), dtype=torch.int32)
    invocation = infer(args, None)
    assert tuple(invocation.outputs[0].shape) == (6, 1, 512)
    assert tuple(invocation.outputs[1].shape) == (6, 1, 4, 512)


def test_aot_recipe_accepts_bsh_full_load_metadata():
    recipe = IMPLEMENTATION.prepare_outputs(source_root())["recipe"]
    shapes = {
        "x": (1, 4, 5120),
        "wkv": (512, 5120),
        "wgate": (512, 5120),
        "state_cache": (2, 128, 1024),
        "norm_weight": (512,),
        "ape": None,
        "state_block_table": (1, 2),
        "cu_seqlens": None,
        "seqused": (1,),
        "start_pos": (1,),
        "cmp_kv": (1, 1, 512),
        "state_cache_out": (2, 128, 1024),
        "softmax_score": (1, 1, 4, 512),
        "kv": (1, 1, 4, 512),
    }
    dtypes = {
        "x": "bfloat16",
        "wkv": "bfloat16",
        "wgate": "bfloat16",
        "state_cache": "float32",
        "norm_weight": "bfloat16",
        "ape": None,
        "state_block_table": "int32",
        "cu_seqlens": None,
        "seqused": "int32",
        "start_pos": "int32",
        "cmp_kv": "bfloat16",
        "state_cache_out": "float32",
        "softmax_score": "float32",
        "kv": "float32",
    }
    assert recipe.validate_tensor_metadata(shapes=shapes, dtypes=dtypes)["S"] == 4
    shapes["x"] = (1, 4, 1, 5120)
    with pytest.raises(ValueError, match="rank"):
        recipe.validate_tensor_metadata(shapes=shapes, dtypes=dtypes)


def test_cpu_oracle_shapes_and_softmax():
    configuration = cases.CASE_PARAMETERS[0]
    expected = cases.golden_with_ratio(
        torch.randn((6, 5120)), torch.randn((512, 5120)) * 0.01,
        torch.randn((512, 5120)) * 0.01, torch.ones((512,)), configuration["cmp_ratio"])
    assert tuple(expected[0].shape) == (3, 512)
    assert tuple(expected[1].shape) == (3, 2, 512)
    torch.testing.assert_close(expected[1].sum(1), torch.ones((3, 512)))


def test_bf16_pooling_rounds_before_rms_norm():
    pooled = torch.linspace(-1.3, 2.7, 512).reshape(1, 512)
    weight = torch.ones(512, dtype=torch.bfloat16)
    rounded = pooled.bfloat16().float()
    expected = rounded * torch.rsqrt(rounded.square().mean(-1, keepdim=True) + 1e-6)
    direct = pooled * torch.rsqrt(pooled.square().mean(-1, keepdim=True) + 1e-6)
    assert not torch.equal(expected.bfloat16(), direct.bfloat16())
    torch.testing.assert_close(cases.rms_norm(pooled, weight), expected)


def test_cpu_oracle_rms_norm_uses_full_compressed_row():
    segments = torch.stack((
        torch.ones((2, 128)) * 1.0,
        torch.ones((2, 128)) * 2.0,
        torch.ones((2, 128)) * 4.0,
        torch.ones((2, 128)) * 8.0,
    ), dim=1)
    values = segments.reshape(2, 512)
    weight = torch.rand((512,)) * 0.5 + 0.75
    normalized = cases.rms_norm(values, weight)
    row_rms = values.square().mean(-1, keepdim=True)
    expected = values * torch.rsqrt(row_rms + 1.0e-6) * weight
    torch.testing.assert_close(normalized, expected, atol=2e-6, rtol=2e-6)
    per_128 = values.reshape(2, 4, 128)
    wrong = per_128 * torch.rsqrt(per_128.square().mean(-1, keepdim=True) + 1.0e-6)
    wrong = (wrong * weight.reshape(4, 128)).reshape_as(values)
    assert not torch.allclose(normalized, wrong, atol=2e-2, rtol=2e-2)
