"""Public metadata, sorted-prefix semantics, and address checks for MoE scatter."""

import pytest
import torch

import flashinfer
from flashinfer.operators.fused_moe.npu_scatter_add import cases, operator
from flashinfer.operators.fused_moe.npu_scatter_add_bwd import cases as backward_cases
from flashinfer.operators.fused_moe.npu_scatter_add_bwd.operator import validate_values


def inputs(device):
    x = torch.ones(4, 16, dtype=torch.float16, device=device)
    y = torch.ones(3, 16, dtype=x.dtype, device=device)
    ids = torch.tensor([2, 0, 2, 0], dtype=torch.int32, device=device)
    order = torch.tensor([1, 3, 0, 2], dtype=torch.int32, device=device)
    return x, y, ids, order


@pytest.mark.parametrize("scaled", [False, True])
def test_public_fake_tensors(scaled):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x, y, ids, order = inputs("cpu")
        s = x[:, 0].contiguous()
        assert flashinfer.npu_scatter_add(x, y, ids, order, s if scaled else None) is y
        dx, ds = flashinfer.npu_scatter_add_bwd(y, x, s, ids)
        assert (dx.shape, ds.shape) == (x.shape, s.shape)
        assert dx.dtype == ds.dtype == x.dtype


@pytest.mark.parametrize("argument,bad,match", [
    ("x", torch.ones(4, 16), "dtype"),
    ("y", torch.ones(3, 15), "hidden"),
    ("indices", torch.ones(4, dtype=torch.int64), "indices"),
    ("sort_idx", torch.ones(3, dtype=torch.int32), "sort_idx"),
    ("s", torch.ones(3, dtype=torch.float16), "scale"),
    ("valid_token_num", torch.tensor(3, dtype=torch.int32), "valid_token_num"),
])
def test_forward_invalid_metadata(argument, bad, match):
    args = dict(zip(("x", "y", "indices", "sort_idx"), inputs("cpu")), s=None, valid_token_num=None)
    args[argument] = bad
    with pytest.raises(ValueError, match=match):
        operator._meta(**args)


def test_sorted_prefix_and_backward_oracles():
    x, y, ids, order = inputs("cpu")
    x = x * torch.tensor([1, 2, 3, 4])[:, None]
    s = torch.tensor([1, 2, 3, 4], dtype=x.dtype)
    actual = cases.golden(x, y, ids, order, s, 2)
    assert actual[:, 0].tolist() == [21, 1, 1]
    dy = y * torch.tensor([2, 3, 4])[:, None]
    dx, ds = backward_cases.golden(dy, x, s, ids)
    assert dx[:, 0].tolist() == [4, 4, 12, 8]
    assert ds.tolist() == [64, 64, 192, 128]


def test_backward_rejects_invalid_target():
    x, y, ids, _ = inputs("cpu")
    with pytest.raises(ValueError, match="out of bounds"):
        validate_values(dict(y_grad=y, x=x, s=x[:, 0], indices=ids + 3))


@pytest.mark.parametrize("count,order,match", [
    (5, [1, 3, 0, 2], "valid_token_num"),
    (-1, [1, 3, 0, 2], "valid_token_num"),
    (4, [1, 3, 0, 0], "permutation"),
    (4, [0, 1, 2, 3], "order the active"),
])
def test_forward_rejects_invalid_address_inputs(count, order, match):
    _, _, ids, _ = inputs("cpu")
    with pytest.raises(ValueError, match=match):
        operator._check_order(ids, torch.tensor(order), torch.tensor([count]), 3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scaled,counted", [(False, False), (True, False), (False, True), (True, True)])
def test_forward_arch22_routing(dtype, scaled, counted):
    from flashinfer.runtime import HardwareSignature, InferenceSpec, InputSignature, dispatch

    d = str(dtype).removeprefix("torch.")
    dtypes = (d, d, d if scaled else "none", "int32", "int32", "int32" if counted else "none", d)
    shapes = ((9, 33), (4, 33), (9,) if scaled else (), (9,), (9,), (1,) if counted else (), (4, 33))
    sig = InputSignature(op="fused_moe.npu_scatter_add", dtypes=dtypes, shapes=shapes,
                         physical_layouts=tuple("" if t == "none" else "ND" for t in dtypes),
                         inference=InferenceSpec(compute_dtype=d))
    for soc in ("Ascend910B", "Ascend910C"):
        kernel_id = "ascendc/fused_moe/npu_scatter_add/native/" + soc
        selected = dispatch(sig, HardwareSignature(soc_model=soc), kernel_id=kernel_id)
        assert selected.kernel_id == kernel_id

@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("high", [False, True])
def test_device_fractional_scales(npu_runtime, aot_runtime, dtype, high):
    torch, torch_npu = npu_runtime
    gen = torch.Generator().manual_seed(11227)
    dt = getattr(torch, dtype)
    x, y, s, dy = (torch.randn(shape, generator=gen).to(dt)
                   for shape in ((97, 127), (65, 127), (97,), (65, 127)))
    ids = (torch.randperm(97, generator=gen) % 64).int()
    order = ids.argsort(stable=True).int()
    fwd = cases.golden(x, y, ids, order, s, 97)
    dx, ds = backward_cases.golden(dy, x, s, ids)
    a, dest, idx, sort, scale, grad = (torch_npu.npu_format_cast(t.npu(), 2)
                                       for t in (x, y, ids, order, s, dy))
    assert flashinfer.npu_scatter_add(a, dest, idx, sort, scale, use_high_precision=high) is dest
    x_grad, s_grad = flashinfer.npu_scatter_add_bwd(grad, a, scale, idx)
    eps = torch.finfo(dt).eps
    torch.testing.assert_close(dest.cpu(), fwd, atol=4 * eps, rtol=4 * eps)
    torch.testing.assert_close(dest[-1].cpu(), y[-1], atol=0, rtol=0)
    torch.testing.assert_close(x_grad.cpu(), dx, atol=0, rtol=0)
    torch.testing.assert_close(s_grad.cpu(), ds, atol=eps, rtol=eps)
