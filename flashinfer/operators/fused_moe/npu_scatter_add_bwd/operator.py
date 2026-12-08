"""Explicit source and scale gradients for MoE scatter-add."""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.operators.fused_moe._scatter_add import check_indices, check_inputs
from flashinfer.runtime import InferenceSpec


def infer(arguments, layouts):
    dy, x, s, indices = (arguments[k] for k in ("y_grad", "x", "s", "indices"))
    check_inputs(x, dy, indices, s, max_hidden=7664)
    dtype = str(x.dtype).removeprefix("torch.")
    return Invocation((dy, x, s, indices),
                      (OutputSpec(x.shape, dtype, x.device), OutputSpec(s.shape, dtype, s.device)),
                      {}, InferenceSpec(compute_dtype=dtype))


def validate_values(arguments):
    check_indices(arguments["indices"], arguments["y_grad"].shape[0])


OPERATOR = OperatorDefinition(
    name="npu_scatter_add_bwd", domain="fused_moe", op="fused_moe.npu_scatter_add_bwd",
    schema="(Tensor y_grad, Tensor x, Tensor s, Tensor indices) -> (Tensor, Tensor)",
    output_names=("x_grad", "s_grad"), infer=infer, validate_values=validate_values,
    description="Return source-row and per-row scale gradients for scaled MoE scatter-add.",
)
