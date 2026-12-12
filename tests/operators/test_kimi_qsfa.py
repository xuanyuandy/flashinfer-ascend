"""Kimi import/dispatch contracts and independent packed-record oracle tests."""
from dataclasses import replace
import pytest
import torch
from flashinfer.attention.kimi_qsfa import _validate
from flashinfer.operators.attention.kimi_quant_sparse_flash_attention.cases import golden

def arguments():
    return (torch.empty((32,6,576),dtype=torch.bfloat16), torch.empty((8,128,1,656),dtype=torch.uint8),
            torch.empty((32,2048),dtype=torch.int32), torch.empty((64,8),dtype=torch.int32),
            torch.empty(64,dtype=torch.int32), torch.empty(65,dtype=torch.int32), torch.empty(32,dtype=torch.int32))

def test_t_is_total_queries_and_b_can_exceed_t():
    _validate(*arguments(), 576 ** -.5, True)
    args = list(arguments())
    args[5] = torch.empty(33, dtype=torch.int32)
    with pytest.raises(ValueError, match="offsets"):
        _validate(*args, 576 ** -.5, True)

def test_validate_accepts_t36_h96():
    q = torch.empty((36, 96, 576), dtype=torch.bfloat16)
    kv = torch.empty((16, 128, 1, 656), dtype=torch.uint8)
    indices = torch.empty((36, 2048), dtype=torch.int32)
    table = torch.empty((9, 8), dtype=torch.int32)
    lengths = torch.empty(9, dtype=torch.int32)
    offsets = torch.empty(10, dtype=torch.int32)
    counts = torch.empty(36, dtype=torch.int32)
    _validate(q, kv, indices, table, lengths, offsets, counts, 576 ** -.5, True)

@pytest.mark.parametrize("heads", [6,12,96])
def test_golden_empty_and_repeated_equal_values(heads):
    records = torch.zeros((3,656), dtype=torch.uint8)
    records[:,:512] = torch.ones((3,512),dtype=torch.float8_e4m3fn).view(torch.uint8)
    records[:,640:] = torch.ones((3,4),dtype=torch.float32).view(torch.uint8)
    q = torch.zeros((3,heads,576),dtype=torch.bfloat16)
    y, maximum, total = golden(q, [records[:0], records[:1], records])
    assert torch.equal(y[0], torch.zeros_like(y[0]))
    assert torch.equal(maximum[:,0], torch.full_like(maximum[:,0],-2e38))
    assert torch.equal(total[:,0], torch.ones_like(total[:,0]))
    assert torch.equal(y[1:], torch.ones_like(y[1:]))
    assert torch.equal(maximum[:,1:], torch.zeros_like(maximum[:,1:]))
    assert torch.equal(total[:,1], torch.ones_like(total[:,1]))
    assert torch.equal(total[:,2], torch.full_like(total[:,2],3))

def test_explicit_950_dispatch_is_eager_only(monkeypatch):
    from flashinfer.runtime import HardwareSignature, dispatch, get_global_registry, GraphCapability, DispatchError
    from tests.inventory.kimi_qsfa import KERNELS
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    signature = KERNELS[0].smoke_signature
    choice = dispatch(signature, HardwareSignature("Ascend950",32), backend="catlass_dsl")
    assert choice.kernel_id == KERNELS[0].kernel_id
    assert get_global_registry().get(choice.kernel_id).graph_capability == GraphCapability.NOT_CAPTURABLE
    with pytest.raises(DispatchError):
        dispatch(signature, HardwareSignature("Ascend910B",32), backend="catlass_dsl")
    with pytest.raises(DispatchError):
        dispatch(replace(signature, dtypes=("float16",)+signature.dtypes[1:]), HardwareSignature("Ascend950",32), backend="catlass_dsl")
