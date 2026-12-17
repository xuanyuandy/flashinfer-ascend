"""Arch22 single-launch MegaCompressor."""
from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.ascendc._runtime import native_admission
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.jit.tensor_adapter import package_tensor_runner
from flashinfer.operators.attention.mega_compressor.operator import OPERATOR
from flashinfer.operators.author_api import Support
from flashinfer.runtime import CapabilityCase
from flashinfer.runtime.targets import ARCH22_SOCS


def make_runner(module, spec, recipe):
    return package_tensor_runner(module, recipe, spec=spec)


IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend910B",
    support=Support(
        soc_models=ARCH22_SOCS,
        dtypes=("bfloat16", "float16", "float32", "int32", "int8", "none"),
        cases=(CapabilityCase(name="ring_bf16", compute_dtypes=("bfloat16",),
                              accumulator_dtypes=("float32",)),),
    ),
    build=BuildConfig(
        device="op_kernel/mega_compressor.cpp",
        host=("op_host/mega_compressor_def.cpp",),
        op_type="FiMegaCompressor",
        tiling="TilingMegaCompressor",
        includes=("op_kernel", "op_host"),
        shared_header_dirs=("csrc/kernels/attention/compressor/op_kernel/arch22",
                            "csrc/kernels/attention/indexer_prologue_qw/op_kernel"),
        cmake="kernel.cmake",
        definitions=("NOT_DYNAMIC_COMPILE", "INDEXER_PROLOGUE_QW_PREQUANTIZED=1"),
        device_entry="fi_mega_compressor",
        host_entry="aclnnFiMegaCompressor",
        launch_abi="aclnn.mega_compressor.v1",
        package_vendor="flashinfer_mega_compressor",
        recipe_id="mega_compressor",
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter("x", "input", "bfloat16", ('T', 5120)),
            TensorParameter("qr", "input", "bfloat16", ('T', 1280)),
            TensorParameter("wq_b_nz", "input", "int8", (1280, 4096), physical_layouts=("NZ",)),
            TensorParameter("wq_b_scale", "input", "float32", (4096,)),
            TensorParameter("w_w", "input", "bfloat16", (32, 5120)),
            TensorParameter("rope_sin", "input", "float32", ('T', 64)),
            TensorParameter("rope_cos", "input", "float32", ('T', 64)),
            TensorParameter("wkv", "input", "bfloat16", (512, 5120)),
            TensorParameter("wgate", "input", "bfloat16", (512, 5120)),
            TensorParameter("state_cache", "input", "float32", ('N', 'R', 1024), allow_strided=True),
            TensorParameter("norm_weight", "input", "bfloat16", (512,)),
            TensorParameter("w_k", "input", "bfloat16", (128, 512)),
            TensorParameter("norm_weight_k", "input", "bfloat16", (128,)),
            TensorParameter("cache_index", "input", "int32", ('T', 2)),
            TensorParameter("index_kv_cache", "input", "int8", ('P', 'S', 128), allow_strided=True, shape_alternatives=(('P', 'S', 1, 128),)),
            TensorParameter("index_kv_descale_cache", "input", "float16", ('P', 'S', 1), allow_strided=True, shape_alternatives=(('P', 'S', 1, 1),)),
            TensorParameter("long_kv_cache", "input", "bfloat16", ('P', 'S', 512), allow_strided=True, shape_alternatives=(('P', 'S', 1, 512),)),
            TensorParameter("state_block_table", "input", "int32", ('B',)),
            TensorParameter("cu_seqlens", "input", "int32", ('BP1',)),
            TensorParameter("seqused", "input", "int32", ('B',), optional=True),
            TensorParameter("start_pos", "input", "int32", ('B',), optional=True),
            TensorParameter("ape", "input", "float32", (2, 512), optional=True),
            TensorParameter("q", "output", "int8", ('T', 32, 128)),
            TensorParameter("q_descale", "output", "float16", ('T', 32)),
            TensorParameter("weights", "output", "float32", ('T', 32)),
            TensorParameter("state_cache_out", "output", "float32", ('N', 'R', 1024), allow_strided=True, alias_of="state_cache"),
            TensorParameter("index_kv_cache_out", "output", "int8", ('P', 'S', 128), allow_strided=True, shape_alternatives=(('P', 'S', 1, 128),), alias_of="index_kv_cache"),
            TensorParameter("index_kv_descale_cache_out", "output", "float16", ('P', 'S', 1), allow_strided=True, shape_alternatives=(('P', 'S', 1, 1),), alias_of="index_kv_descale_cache"),
            TensorParameter("long_kv_cache_out", "output", "bfloat16", ('P', 'S', 512), allow_strided=True, shape_alternatives=(('P', 'S', 1, 512),), alias_of="long_kv_cache"),
        ),
        dimensions=tuple(ShapeConstraint(name, 1, limit) for name, limit in (
            ("T", 1048576), ("N", 1048576), ("R", 1024), ("B", 4096),
            ("BP1", 4097), ("P", 1048576), ("S", 1048576))),
        dtype_signatures=(
            ('bfloat16', 'bfloat16', 'int8', 'float32', 'bfloat16', 'float32', 'float32', 'bfloat16', 'bfloat16', 'float32', 'bfloat16', 'bfloat16', 'bfloat16', 'int32', 'int8', 'float16', 'bfloat16', 'int32', 'int32', 'int32', 'int32', 'float32', 'int8', 'float16', 'float32', 'float32', 'int8', 'float16', 'bfloat16'),
            ('bfloat16', 'bfloat16', 'int8', 'float32', 'bfloat16', 'float32', 'float32', 'bfloat16', 'bfloat16', 'float32', 'bfloat16', 'bfloat16', 'float32', 'int32', 'int8', 'float16', 'bfloat16', 'int32', 'int32', 'int32', 'int32', 'float32', 'int8', 'float16', 'float32', 'float32', 'int8', 'float16', 'bfloat16'),
        ),
        attributes=(
            AttributeParameter("cmp_ratio", "int64", 2, 2, 128),
            AttributeParameter("coff", "int64", 1, 1, 2),
            AttributeParameter("cache_mode", "int64", 2, 1, 2),
            AttributeParameter("grad_enabled", "bool", False),
            AttributeParameter("softmax_scale", "float64", 128 ** -0.5, -3.4028234663852886e38, 3.4028234663852886e38),
            AttributeParameter("norm_eps", "float64", 1e-6, 1.401298464324817e-45, 3.4028234663852886e38),
        ),
    ),
    runner_factory=make_runner,
    admission=native_admission,
    workspace_bound=12 * 1024 ** 3,
    allow_jit_fallback=False,
)
IMPLEMENTATION = IMPLEMENTATIONS[0]
NATIVE = IMPLEMENTATION.native
