"""Ascend C native declaration for quant_flash_mla (C4A16 + C8A8), A5/arch35."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.attention.quant_flash_mla.operator import OPERATOR
from flashinfer.runtime import CapabilityCase
from .runner import admission, make_runner


def _tensor(name, role, dtype, shape, alternate=(), optional=False):
    return TensorParameter(name=name, role=role, dtype=dtype, shape=shape,
                           shape_alternatives=alternate, optional=optional)


IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend950",
    support=Support(
        soc_models=("Ascend950",),
        dtype=("bfloat16", "uint8", "float8_e4m3fn", "float32", "int32", "int8", "none"),
        cases=tuple(CapabilityCase(
            name=("a5_mla_c4a16" if mode == 2 else "a5_mla_c8a8") + ("_lse" if lse else "_no_lse"),
            compute_dtypes=("bfloat16",) if mode == 2 else ("float8_e4m3fn",),
            accumulator_dtypes=("float32",), attention_variants=("mla",),
            kv_cache_types=("paged",), causal_values=(False, True),
            auxiliary_outputs=("softmax_lse",) if lse else (),
        ) for mode in (2, 1) for lse in (False, True)),
    ),
    build=BuildConfig(
        device="op_kernel/quant_flash_mla.cpp",
        host=("op_host/quant_flash_mla_def.cpp",),
        op_type="FiQuantFlashMla", tiling="TilingQuantFlashMla",
        cmake="CMakeLists.txt", device_entry="fi_quant_flash_mla",
        shared_header_dirs=("csrc/kernels/attention/common",),
        # Host checkers/tiling call Ops::Base helpers (e.g. ToString) declared in
        # op_common/log/log.h and defined in CANN libops_base.so; the unity host
        # unit must link it or op_build's dlopen fails with an undefined symbol.
        link_options=("-lops_base",),
    ),
    binding=NativeBinding(
        tensors=(
            _tensor("q", "input", "bfloat16", ("T", "H", 576), (("B", "S", "H", 576),)),
            _tensor("k_cache", "input", "uint8", ("Bn", "Bs", "N", "D")),
            _tensor("q_descale", "input", "float32", ("T", "H"), (("B", "S", "H"),), True),
            _tensor("k_descale", "input", "float32", (1,), optional=True),
            _tensor("block_table", "input", "int32", ("B", "NB")),
            _tensor("cache_seqlens", "input", "int32", ("B",)),
            _tensor("cu_seqlens_q", "input", "int32", ("CU",), optional=True),
            _tensor("seqused_q", "input", "int32", ("B",), optional=True),
            _tensor("attn_mask", "input", "int8", ("MS", "MS"), optional=True),
            _tensor("metadata", "input", "int32", (2, "M"), optional=True),
            _tensor("attn_out", "output", "bfloat16", ("T", "H", 512), (("B", "S", "H", 512),)),
            # Disabled softmax_lse uses an internal one-element buffer; the
            # public interface still exposes the upstream (0,) output.
            _tensor("softmax_lse", "output", "float32", (1,), (("H", "T"),)),
        ),
        dimensions=tuple(ShapeConstraint(name, 1, maximum) for name, maximum in (
            ("T", 1048576), ("H", 128), ("B", 4096), ("S", 1048576),
            ("Bn", 1048576), ("Bs", 1024), ("N", 1024), ("D", 576),
            ("NB", 65536), ("CU", 4097), ("MS", 2048), ("M", 1048576),
        )),
        dtype_signatures=(
            ("bfloat16", "uint8", "float32", "float32", "int32", "int32", "int32", "int32", "int8", "int32", "bfloat16", "float32"),
            ("float8_e4m3fn", "float8_e4m3fn", "float32", "float32", "int32", "int32", "int32", "int32", "int8", "int32", "bfloat16", "float32"),
        ),
        attributes=(
            AttributeParameter("quant_compute_mode", "int64", 2, 1, 2),
            AttributeParameter("softmax_scale", "float64", -1.0, -3.4028234663852886e38, 3.4028234663852886e38),
            AttributeParameter("mask_mode", "int64", 0, 0, 3),
            AttributeParameter("max_seqlen_q", "int64", -1, -1, 1048576),
            AttributeParameter("max_seqlen_kv", "int64", -1, -1, 1048576),
            AttributeParameter("head_dim_v", "int64", 512, 512, 512),
            AttributeParameter("layout_q", "string", "TND"),
            AttributeParameter("layout_kv", "string", "PA_COMBINE_C4"),
            AttributeParameter("layout_out", "string", "TND"),
            AttributeParameter("return_softmax_lse", "bool", False),
        ),
    ),
    runner_factory=make_runner, admission=admission,
    workspace_bound=128 * 1024 * 1024,
)

IMPLEMENTATION = IMPLEMENTATIONS[0]
NATIVE = IMPLEMENTATION.native