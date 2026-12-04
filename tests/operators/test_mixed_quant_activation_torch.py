import pytest

from flashinfer.aclnn._ops import ensure_registered
from flashinfer.operators.gemm.mixed_quant_group_matmul_activation_quant_down import (
    cases,
)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_mixed_quant_torch_activation(npu_runtime, aot_runtime):
    torch, torch_npu = npu_runtime
    ensure_registered()
    op = torch.ops.flashinfer.mixed_quant_group_matmul_activation_quant_down
    for configuration in cases.CASE_PARAMETERS:
        args, options, expected = cases.sample(torch, torch_npu, **configuration)
        result = op(*args, **options)
        torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)

    with pytest.raises(ValueError, match="activation_type"):
        op(*args, **dict(options, activation_type="gelu_tanh"))
