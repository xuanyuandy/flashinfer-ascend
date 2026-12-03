"""Real Ascend910B/910C AOT numerics, out reuse, fp8 view equivalence, and reference parity."""

import pytest

import flashinfer
from flashinfer.operators.attention.mixed_quant_sparse_flash_mla import cases

pytestmark = [
    pytest.mark.real_compile,
    pytest.mark.requires_soc("Ascend910B", "Ascend910C"),
    pytest.mark.usefixtures("aot_runtime"),
]


@pytest.mark.parametrize("configuration", cases.CASE_PARAMETERS)
def test_accuracy(device_runtime, configuration):
    torch, torch_npu = device_runtime
    args, options, (exp_out, exp_lse) = cases.sample(torch, torch_npu, **configuration)
    act_out, act_lse = flashinfer.mixed_quant_sparse_flash_mla(*args, **options)
    torch.npu.synchronize()
    assert tuple(act_out.shape) == tuple(exp_out.shape)
    assert tuple(act_lse.shape) == tuple(exp_lse.shape)
    (out_atol, out_rtol), (lse_atol, lse_rtol) = cases.TOLERANCES
    torch.testing.assert_close(act_out.cpu().float(), exp_out.float(), atol=out_atol, rtol=out_rtol)
    if options["return_softmax_lse"]:
        torch.testing.assert_close(act_lse.cpu().float(), exp_lse.float(), atol=lse_atol, rtol=lse_rtol)


def test_uint8_and_fp8_view_byte_identical_on_npu(device_runtime):
    torch, torch_npu = device_runtime
    args_u8, opts_u8, _ = cases.sample(torch, torch_npu, view_dtype="uint8", return_softmax_lse=True, seed=201)
    args_fp8, opts_fp8, _ = cases.sample(torch, torch_npu, view_dtype="float8_e4m3fn", return_softmax_lse=True, seed=201)
    out_u8, lse_u8 = flashinfer.mixed_quant_sparse_flash_mla(*args_u8, **opts_u8)
    out_fp8, lse_fp8 = flashinfer.mixed_quant_sparse_flash_mla(*args_fp8, **opts_fp8)
    torch.npu.synchronize()
    assert torch.equal(out_u8.cpu(), out_fp8.cpu())
    assert torch.equal(lse_u8.cpu(), lse_fp8.cpu())


def test_out_buffers_reused_and_disabled_lse_kept_empty(device_runtime):
    torch, torch_npu = device_runtime
    args, options, (exp_out, exp_lse) = cases.sample(torch, torch_npu, return_softmax_lse=False, seed=202)
    out_buf = torch.empty_like(exp_out).npu()
    lse_buf = torch.empty(0, dtype=torch.float32, device=out_buf.device)
    ret_out, ret_lse = flashinfer.mixed_quant_sparse_flash_mla(*args, out=(out_buf, lse_buf), **options)
    torch.npu.synchronize()
    assert ret_out.data_ptr() == out_buf.data_ptr()
    assert ret_lse is lse_buf and tuple(ret_lse.shape) == (0,)
    (out_atol, out_rtol), _ = cases.TOLERANCES
    torch.testing.assert_close(ret_out.cpu().float(), exp_out.float(), atol=out_atol, rtol=out_rtol)


def test_reference_backend_matches_ascendc_on_npu(device_runtime):
    torch, torch_npu = device_runtime
    args, options, _ = cases.sample(torch, torch_npu, use_sinks=True, return_softmax_lse=True, seed=203)
    act_out, act_lse = flashinfer.mixed_quant_sparse_flash_mla(*args, **options)
    ref_opts = dict(options, backend="reference")
    ref_out, ref_lse = flashinfer.mixed_quant_sparse_flash_mla(*args, **ref_opts)
    torch.npu.synchronize()
    (out_atol, out_rtol), (lse_atol, lse_rtol) = cases.TOLERANCES
    torch.testing.assert_close(act_out.cpu().float(), ref_out.cpu().float(), atol=out_atol, rtol=out_rtol)
    torch.testing.assert_close(act_lse.cpu().float(), ref_lse.cpu().float(), atol=lse_atol, rtol=lse_rtol)
