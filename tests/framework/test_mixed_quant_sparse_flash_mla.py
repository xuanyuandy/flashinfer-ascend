"""Public contract, routing, FakeTensor, runner and CPU reference checks for arch22 QM2 CSA."""

import inspect

import pytest
import torch

from flashinfer.ascendc.attention.mixed_quant_sparse_flash_mla.runner import MixedQuantSparseFlashMlaRunner
from flashinfer.operators.attention.mixed_quant_sparse_flash_mla.cases import golden, pack_planar_kv_blocks
from flashinfer.operators.attention.mixed_quant_sparse_flash_mla.operator import (
    CMP_TOPK,
    DEFAULT_SCALE,
    KV_BLOCK_SIZE,
    KV_RECORD_BYTES,
    NUM_HEADS_Q,
    OPERATOR,
    QK_HEAD_DIM,
    ROPE_HEAD_DIM,
    V_HEAD_DIM,
)
from flashinfer.operators.runtime import fake, signature
from flashinfer.runtime import HardwareSignature, dispatch

KERNEL_910B = "ascendc/attention/mixed_quant_sparse_flash_mla/native/Ascend910B"
KERNEL_910C = "ascendc/attention/mixed_quant_sparse_flash_mla/native/Ascend910C"
KERNEL_REF = "reference/attention/mixed_quant_sparse_flash_mla_v1"


def make_arguments(*, layout_q="TND", lse=True, view_dtype="uint8", cmp_mask_mode=0,
                   use_sinks=False, use_seqused_q=False, use_metadata=False):
    is_tnd = layout_q == "TND"
    q_shape = (12, NUM_HEADS_Q, QK_HEAD_DIM) if is_tnd else (2, 6, NUM_HEADS_Q, QK_HEAD_DIM)
    idx_shape = (12, 1, CMP_TOPK) if is_tnd else (2, 6, 1, CMP_TOPK)
    kv_dt = getattr(torch, view_dtype)
    q = torch.zeros(q_shape, dtype=torch.bfloat16)
    kv = torch.zeros((4, KV_BLOCK_SIZE, 1, KV_RECORD_BYTES), dtype=torch.uint8).view(kv_dt)
    bt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    idx = torch.full(idx_shape, -1, dtype=torch.int32)
    seq_kv = torch.tensor([200, 220], dtype=torch.int32)
    options = dict(
        layout_q=layout_q,
        cmp_mask_mode=cmp_mask_mode,
        return_softmax_lse=lse,
        cu_seqlens_q=torch.tensor([0, 6, 12], dtype=torch.int32) if is_tnd else None,
        seqused_q=torch.tensor([5, 6], dtype=torch.int32) if use_seqused_q else None,
        sinks=torch.zeros(NUM_HEADS_Q, dtype=torch.float32) if use_sinks else None,
        metadata=torch.zeros(2048, dtype=torch.int32) if use_metadata else None,
    )
    return OPERATOR.bind(q, kv, kv, bt, bt, idx, seq_kv, seq_kv, **options)


def test_public_exports_and_schema():
    import flashinfer
    import flashinfer.attention
    assert flashinfer.mixed_quant_sparse_flash_mla is flashinfer.attention.mixed_quant_sparse_flash_mla
    assert inspect.signature(flashinfer.mixed_quant_sparse_flash_mla) == OPERATOR.public_signature
    assert OPERATOR.torch_schema()[0].endswith("-> (Tensor, Tensor)")
    assert "Tensor(a!) attn_out" in OPERATOR.torch_schema(out=True)[0]


@pytest.mark.parametrize("layout_q", ["TND", "BSND"])
@pytest.mark.parametrize("lse", [False, True])
@pytest.mark.parametrize("view_dtype", ["uint8", "float8_e4m3fn"])
@pytest.mark.parametrize("cmp_mask_mode", [0, 3])
def test_fake_shapes_and_dispatch(layout_q, lse, view_dtype, cmp_mask_mode):
    args = make_arguments(layout_q=layout_q, lse=lse, view_dtype=view_dtype, cmp_mask_mode=cmp_mask_mode)
    out, lse_t = fake(OPERATOR.op, args)
    expected_out = (12, NUM_HEADS_Q, V_HEAD_DIM) if layout_q == "TND" else (2, 6, NUM_HEADS_Q, V_HEAD_DIM)
    expected_lse = ((1, 12, NUM_HEADS_Q) if layout_q == "TND" else (2, 1, 6, NUM_HEADS_Q)) if lse else (0,)
    assert tuple(out.shape) == expected_out and out.dtype == torch.bfloat16
    assert tuple(lse_t.shape) == expected_lse and lse_t.dtype == torch.float32

    request, _, _ = signature(OPERATOR.op, args)
    assert dispatch(request, HardwareSignature("Ascend910B", 20)).kernel_id == KERNEL_910B
    assert dispatch(request, HardwareSignature("Ascend910C", 20)).kernel_id == KERNEL_910C
    assert dispatch(request, HardwareSignature("Ascend910B", 20), backend="reference").kernel_id == KERNEL_REF
    with pytest.raises(RuntimeError):
        dispatch(request, HardwareSignature("Ascend950", 32), kernel_id=KERNEL_910B)


@pytest.mark.parametrize("change,match", [
    ({"quant_mode": 1}, "quant_mode"),
    ({"rope_head_dim": 32}, "rope_head_dim"),
    ({"cmp_ratio": 4}, "cmp_ratio"),
    ({"ori_mask_mode": 0}, "ori_mask_mode"),
    ({"ori_win_left": 63}, "ori_win_left"),
    ({"ori_win_right": 1}, "ori_win_right"),
    ({"cmp_mask_mode": 1}, "cmp_mask_mode"),
    ({"topk_value_mode": 2}, "topk_value_mode"),
    ({"layout_q": "BSH"}, "layout_q"),
    ({"layout_kv": "TND"}, "layout_kv"),
    ({"softmax_scale": 0.0}, "softmax_scale"),
    ({"softmax_scale": float("nan")}, "softmax_scale"),
])
def test_invalid_attributes_rejected(change, match):
    args = dict(make_arguments(), **change)
    with pytest.raises(ValueError, match=match):
        fake(OPERATOR.op, args)


def test_invalid_shapes_dtypes_and_out_alias_rejected():
    args = make_arguments()
    bad_inputs = (
        ("q", torch.zeros(12, NUM_HEADS_Q, 512, dtype=torch.bfloat16)),
        ("q", torch.zeros(12, NUM_HEADS_Q, QK_HEAD_DIM, dtype=torch.float16)),
        ("ori_kv", torch.zeros(4, KV_BLOCK_SIZE, 1, 608, dtype=torch.uint8)),
        ("cmp_kv", torch.zeros(4, KV_BLOCK_SIZE, 1, KV_RECORD_BYTES, dtype=torch.float8_e4m3fn)),
        ("ori_block_table", torch.zeros(2, 8193, dtype=torch.int32)),
        ("cmp_sparse_indices", torch.zeros(12, 1, 1024, dtype=torch.int32)),
        ("sinks", torch.zeros(32, dtype=torch.float32)),
        ("metadata", torch.zeros(1024, dtype=torch.int32)),
    )
    for key, bad in bad_inputs:
        with pytest.raises(ValueError):
            fake(OPERATOR.op, dict(args, **{key: bad}))
    out, lse_t = fake(OPERATOR.op, args)
    with pytest.raises(ValueError, match="out shape/dtype"):
        fake(OPERATOR.op, dict(args, out=(out, torch.zeros(0, dtype=torch.float32))))


def test_runner_disabled_lse_preserves_empty_public_out_and_shared_kv():
    args = make_arguments(lse=False)
    invocation = OPERATOR.infer(args, None)
    out, lse_t = fake(OPERATOR.op, args)
    observed = []
    runner = MixedQuantSparseFlashMlaRunner(lambda *tensors, **attrs: observed.append((tensors, attrs)))
    runner(*invocation.inputs, out, lse_t, **invocation.attributes)
    tensors, attrs = observed[0]
    assert tensors[1] is tensors[2] is args["ori_kv"]
    assert tensors[12] is out
    assert lse_t.shape == (0,)
    assert tensors[13].shape == (1,) and tensors[13].dtype == torch.float32
    assert attrs["return_softmax_lse"] is False


def test_reference_backend_matches_golden_and_rope_only_in_qk():
    from flashinfer.operators.runtime import execute
    rng = torch.Generator().manual_seed(42)
    q = (torch.randn((4, NUM_HEADS_Q, QK_HEAD_DIM), generator=rng) * 0.25).to(torch.bfloat16)
    q[:, :, V_HEAD_DIM:] = 0  # zero q_rope: perturbing k_rope must leave attn_out bit-identical
    nope = torch.randn((2, KV_BLOCK_SIZE, V_HEAD_DIM), generator=rng) * 0.3
    rope_a = (torch.randn((2, KV_BLOCK_SIZE, ROPE_HEAD_DIM), generator=rng) * 0.2).to(torch.bfloat16)
    rope_b = (torch.randn((2, KV_BLOCK_SIZE, ROPE_HEAD_DIM), generator=rng) * 2.0).to(torch.bfloat16)
    kv_a = pack_planar_kv_blocks(torch, nope, rope_a, view_dtype="uint8")
    kv_b = pack_planar_kv_blocks(torch, nope, rope_b, view_dtype="float8_e4m3fn")
    bt = torch.tensor([[0, 1]], dtype=torch.int32)
    idx = torch.full((4, 1, CMP_TOPK), -1, dtype=torch.int32)
    idx[:, 0, :32] = torch.arange(32, dtype=torch.int32)
    seq_kv = torch.tensor([160], dtype=torch.int32)
    cu_q = torch.tensor([0, 4], dtype=torch.int32)
    sinks = torch.linspace(-0.5, 0.5, NUM_HEADS_Q, dtype=torch.float32)

    args_a = OPERATOR.bind(
        q, kv_a, kv_a, bt, bt, idx, seq_kv, seq_kv,
        cu_seqlens_q=cu_q, sinks=sinks, cmp_mask_mode=0, return_softmax_lse=True,
    )
    args_b = OPERATOR.bind(
        q, kv_b, kv_b, bt, bt, idx, seq_kv, seq_kv,
        cu_seqlens_q=cu_q, sinks=sinks, cmp_mask_mode=0, return_softmax_lse=True,
    )
    out_a, lse_a = execute(OPERATOR.op, dict(args_a, backend="reference"))
    out_b, lse_b = execute(OPERATOR.op, dict(args_b, backend="reference"))
    exp_out, exp_lse = golden(
        torch, q, kv_a, kv_a, bt, bt, idx, seq_kv, seq_kv,
        cu_seqlens_q=cu_q, sinks=sinks, cmp_mask_mode=0, return_softmax_lse=True,
    )
    assert torch.equal(out_a, exp_out) and torch.equal(lse_a, exp_lse)
    assert torch.equal(out_a, out_b) and torch.equal(lse_a, lse_b)


def test_torch_functional_fake_registration():
    import flashinfer
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        q = torch.empty(6, NUM_HEADS_Q, QK_HEAD_DIM, dtype=torch.bfloat16)
        kv = torch.empty(2, KV_BLOCK_SIZE, 1, KV_RECORD_BYTES, dtype=torch.uint8)
        bt = torch.empty(1, 2, dtype=torch.int32)
        idx = torch.empty(6, 1, CMP_TOPK, dtype=torch.int32)
        seq = torch.empty(1, dtype=torch.int32)
        cu = torch.empty(2, dtype=torch.int32)
        out, lse = flashinfer.mixed_quant_sparse_flash_mla(
            q, kv, kv, bt, bt, idx, seq, seq, cu_seqlens_q=cu,
        )
        assert tuple(out.shape) == (6, NUM_HEADS_Q, V_HEAD_DIM) and tuple(lse.shape) == (0,)
