"""Arch22 typed ACLNN binding for FiNpuScatterAddBwd."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.fused_moe.npu_scatter_add_bwd.operator import OPERATOR
from flashinfer.runtime import CapabilityCase
from flashinfer.runtime.targets import ARCH22_SOCS

DTYPES = ("float16", "bfloat16")
SIGNATURES = tuple((d, d, d, "int32", d, d) for d in DTYPES)
TENSORS = (
    TensorParameter("y_grad", "input", "float16", ("D", "H")),
    TensorParameter("x", "input", "float16", ("N", "H")),
    TensorParameter("s", "input", "float16", ("N",)),
    TensorParameter("indices", "input", "int32", ("N",)),
    TensorParameter("x_grad", "output", "float16", ("N", "H")),
    TensorParameter("s_grad", "output", "float16", ("N",)),
)

IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR, source_dir="csrc/kernels/moe/npu_scatter_add_bwd", default_target="Ascend910B",
    support=Support(soc=ARCH22_SOCS, layout="ND", contiguous=True,
                    cases=(CapabilityCase(name="npu_scatter_add_bwd", dtype_signatures=SIGNATURES, compute_dtypes=DTYPES),)),
    build=BuildConfig(device="op_kernel/npu_scatter_add_bwd.cpp", host=("op_host/npu_scatter_add_bwd_def.cpp",),
                      op_type="FiNpuScatterAddBwd", tiling="Tiling4NpuScatterAddBwd", task_type="aiv_only",
                      sync_policy="compiler_default"),
    binding=NativeBinding(tensors=TENSORS, dtype_signatures=SIGNATURES,
                          dimensions=(ShapeConstraint("N", 1, 2**31 - 1), ShapeConstraint("D", 1, 2**31 - 1),
                                      ShapeConstraint("H", 1, 7664))),
    workspace_bound=16 * 1024 * 1024,
)
