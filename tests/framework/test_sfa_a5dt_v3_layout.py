"""Exercise the model-facing Ascend950DT specializations and fallback routes."""
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flashinfer.catlass_dsl.attention.sfa_a5dt_v3 import layout


def tensor(*shape, dtype=torch.bfloat16):
    t = Mock(spec=torch.Tensor)
    t.shape, t.ndim, t.dtype = torch.Size(shape), len(shape), dtype
    t.device = SimpleNamespace(type="npu")
    t.numel.return_value = t.shape.numel()
    return t


@pytest.mark.parametrize(("case", "paged"), [
    ("model_paged", True), ("model_dense", False), ("tnd", False),
    ("explicit_q_lengths", False), ("separate_value", False), ("stats", False),
])
def test_flash_lab_layout_dispatch(monkeypatch, case, paged):
    v3 = Mock()
    monkeypatch.setitem(sys.modules, layout.__package__ + ".sfa64_v3", SimpleNamespace(run=v3))
    original = Mock()
    flash_lab = ModuleType("flash_lab_dsl.operators")
    flash_lab.attention_forward_dsl = SimpleNamespace(sparse_flash_attention=original)
    monkeypatch.setitem(sys.modules, "flash_lab_dsl.operators", flash_lab)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda device: "Ascend950DT"), raising=False)
    q, key = tensor(1, 16, 64, 512), tensor(4, 128, 1, 512)
    value = tensor(*key.shape) if case == "separate_value" else key
    ids = tensor(1, 16, 1, 2048, dtype=torch.int32)
    table, lengths = tensor(1, 4, dtype=torch.int32), tensor(1, dtype=torch.int32)
    qr, kr = tensor(1, 16, 64, 64), tensor(4, 128, 1, 64)
    dense = case == "model_dense"
    result = layout.sparse_flash_attention(
        q, key, value, ids, None if dense else table,
        lengths if case == "explicit_q_lengths" else None, lengths, qr, kr,
        scale_value=0.125, attention_mode=2, return_softmax_lse=case == "stats",
        layout_query="TND" if case == "tnd" else "BSND", layout_kv="BSND" if dense else "PA_BSND",
    )
    if paged:
        v3.assert_called_once_with(q, key, value, ids, block_table=table, query_rope=qr,
                                   key_rope=kr, seqused_kv=lengths, scale_value=0.125)
        original.assert_not_called()
        assert result is v3.return_value
    else:
        original.assert_called_once()
        assert original.call_args.args[:4] == (q, key, value, ids)
        assert original.call_args.args[-1] == (case == "stats")
        v3.assert_not_called()
        assert result is original.return_value


@pytest.mark.parametrize(("length", "stats", "expected"), [
    (16384, True, True), (16384, False, False), (8192, True, False),
])
def test_bsnd_training_route(monkeypatch, length, stats, expected):
    train, original = Mock(), Mock()
    monkeypatch.setitem(sys.modules, layout.__package__ + ".sfa64_v3",
                        SimpleNamespace(run_bsnd_training=train))
    flash_lab = ModuleType("flash_lab_dsl.operators")
    flash_lab.attention_forward_dsl = SimpleNamespace(sparse_flash_attention=original)
    monkeypatch.setitem(sys.modules, "flash_lab_dsl.operators", flash_lab)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=lambda device: "Ascend950DT"), raising=False)
    q, k = tensor(1, length, 64, 512), tensor(1, length, 1, 512)
    qr, kr = tensor(1, length, 64, 64), tensor(1, length, 1, 64)
    ids = tensor(1, length, 1, 2048, dtype=torch.int32)
    result = layout.sparse_flash_attention(q, k, k, ids, query_rope=qr, key_rope=kr,
        return_softmax_lse=stats, attention_mode=2, scale_value=.0625)
    if expected:
        train.assert_called_once_with(q, k, ids, qr, kr, .0625)
        original.assert_not_called()
        assert result is train.return_value
    else:
        original.assert_called_once()
        train.assert_not_called()
        assert result is original.return_value
