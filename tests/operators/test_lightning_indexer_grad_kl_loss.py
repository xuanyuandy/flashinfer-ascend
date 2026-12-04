"""Compare the native gradient and loss against an independent CPU reference."""

import pytest

import flashinfer
from flashinfer.operators.attention.lightning_indexer_grad_kl_loss import cases

pytestmark = [
    pytest.mark.real_compile,
    pytest.mark.requires_soc("Ascend910B", "Ascend910C"),
    pytest.mark.usefixtures("aot_runtime"),
]


@pytest.mark.parametrize("configuration", cases.CASE_PARAMETERS)
def test_accuracy(npu_runtime, configuration):
    torch, torch_npu = npu_runtime
    args, options, expected = cases.sample(torch, torch_npu, **configuration)
    actual = flashinfer.lightning_indexer_grad_kl_loss(*args, **options)
    assert len(actual) == len(expected) == len(cases.TOLERANCES)
    for output, reference, (atol, rtol) in zip(actual, expected, cases.TOLERANCES):
        torch.testing.assert_close(output.cpu(), reference, atol=atol, rtol=rtol)
    if configuration["masked"]:
        for output in (actual[0], actual[2]):
            assert torch.count_nonzero(output[[1, 3]]).item() == 0
