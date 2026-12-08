"""Ascend950 declaration for the shared GLM-Image-2 prolog contract."""

from flashinfer.operators.attention.glm_image2_mla_prolog.operator import (
    DTYPE_SIGNATURES,
    MAX_TOKENS,
    OPERATOR,
    nd_admission,
)
from flashinfer.operators.author_api import CatlassDslImplementation, PythonKernel, Support
from flashinfer.runtime import ShapeRange

from .runner import GlmImage2MlaPrologRunner


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/attention/glm_image2_mla_prolog/Ascend950",
    target_soc="Ascend950",
    support=Support(
        soc_models=("Ascend950",),
        dtypes=("bfloat16", "float32", "none"),
        dtype_signatures=DTYPE_SIGNATURES,
        specializations=(("tensor_contract", ("supported",)),),
        shape_ranges=tuple(ShapeRange("T", index, 0, 1, MAX_TOKENS) for index in (0, 6, 7, 12)),
    ),
    source=PythonKernel(language="catlass_dsl"),
    admission=nd_admission,
    runner_factory=GlmImage2MlaPrologRunner,
)
