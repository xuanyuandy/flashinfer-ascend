"""Ascend950 AOT implementation of the MLA C4A16 AICPU metadata operator."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.attention.mixed_quant_flash_mla_metadata.operator import OPERATOR
from flashinfer.operators.author_api import Support

KERNEL_ID = "ascendc/attention/mixed_quant_flash_mla_metadata/native/Ascend950"
SHARED_HEADER_DIR = "csrc/kernels/attention/common/op_kernel"

IMPLEMENTATION = AscendCImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    support=Support(soc_models=("Ascend950",), dtypes=("int32", "none")),
    binding=NativeBinding(
        tensors=(
            TensorParameter("cache_seqlens", "input", "int32", ("Batch",)),
            TensorParameter("cu_seqlens_q", "input", "int32", ("BatchPlusOne",), optional=True),
            TensorParameter("seqused_q", "input", "int32", ("Batch",), optional=True),
            TensorParameter("metadata", "output", "int32", (2, "Schedule")),
        ),
        attributes=(
            AttributeParameter("num_heads_q", "int64", 16, 1, 128),
            AttributeParameter("num_heads_kv", "int64", 1, 1, 1),
            AttributeParameter("quant_mode", "int64", 2, 2, 2),
            AttributeParameter("max_seqlen_q", "int64", -1, -1, 16),
            AttributeParameter("max_seqlen_kv", "int64", -1, -1),
            AttributeParameter("head_dim_qk", "int64", 576, 576, 576),
            AttributeParameter("head_dim_v", "int64", 512, 512, 512),
            AttributeParameter("mask_mode", "int64", 0, 0, 3),
            AttributeParameter("layout_q", "string", "TND"),
        ),
        dimensions=tuple(ShapeConstraint(name, 1, 2**31 - 1)
                         for name in ("Batch", "BatchPlusOne", "Schedule")),
    ),
    build=BuildConfig(
        device="op_kernel_aicpu/mixed_quant_flash_mla_metadata_aicpu.cpp",
        host=("op_host/op_api/aclnn_mixed_quant_flash_mla_metadata.cpp",
              "op_host/op_api/l0_mixed_quant_flash_mla_metadata.cpp"),
        op_type="FiMixedQuantFlashMlaMetadata", tiling=None, tiling_mode="none",
        device_entry="RunCpuKernel", task_type="aicpu", sync_policy="compiler_default",
        includes=("op_kernel_aicpu", "op_host"), cmake="CMakeLists.txt",
        shared_header_dirs=(f"{SHARED_HEADER_DIR}/load_balance",),
        shared_headers=(f"{SHARED_HEADER_DIR}/aicpu_common.h",),
    ),
    workspace_bound=256 * 1024 * 1024,
)

NATIVE = IMPLEMENTATION.native