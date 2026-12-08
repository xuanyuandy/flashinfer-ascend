"""Arch22 typed ACLNN binding for FiNpuScatterAdd."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.fused_moe.npu_scatter_add.operator import OPERATOR
from flashinfer.runtime import CapabilityCase
from flashinfer.runtime.targets import ARCH22_SOCS

DTYPES = ("float16", "bfloat16")
SIGNATURES = tuple((d, d, d, "int32", "int32", "int32", d) for d in DTYPES)
ACCEPTED = tuple(
    (d, d, scale, "int32", "int32", count, d)
    for d in DTYPES for scale in (d, "none") for count in ("int32", "none")
)
TENSORS = (
    TensorParameter("x", "input", "float16", ("N", "H")),
    TensorParameter("y", "input", "float16", ("D", "H")),
    TensorParameter("s", "input", "float16", ("N",), optional=True),
    TensorParameter("indices", "input", "int32", ("N",)),
    TensorParameter("sort_idx", "input", "int32", ("N",)),
    TensorParameter("valid_token_num", "input", "int32", (1,), optional=True),
    TensorParameter("y_out", "output", "float16", ("D", "H"), alias_of="y"),
)

IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR, source_dir="csrc/kernels/moe/npu_scatter_add", default_target="Ascend910B",
    # Optional operands have no physical layout. NativeBinding checks ND for every present tensor.
    support=Support(soc=ARCH22_SOCS, contiguous=True,
                    cases=(CapabilityCase(name="npu_scatter_add", dtype_signatures=ACCEPTED, compute_dtypes=DTYPES),)),
    build=BuildConfig(device="op_kernel/npu_scatter_add.cpp", host=("op_host/npu_scatter_add_def.cpp",),
                      op_type="FiNpuScatterAdd", tiling="Tiling4NpuScatterAdd", task_type="aiv_hard_sync",
                      sync_policy="cross_core_flags"),
    binding=NativeBinding(tensors=TENSORS, dtype_signatures=SIGNATURES,
                          dimensions=(ShapeConstraint("N", 1, 2**31 - 1), ShapeConstraint("D", 1, 2**31 - 1),
                                      ShapeConstraint("H", 1, 10224)),
                          attributes=(AttributeParameter("use_high_precision", "bool", False),)),
    workspace_bound=16 * 1024 * 1024 + 64 * (10224 * 2 + 4),
)
