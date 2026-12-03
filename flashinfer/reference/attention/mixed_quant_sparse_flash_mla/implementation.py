"""Reference backend declaration for attention.mixed_quant_sparse_flash_mla."""

from flashinfer.ascendc.attention.mixed_quant_sparse_flash_mla.implementation import CAPABILITY_CASES
from flashinfer.operators.attention.mixed_quant_sparse_flash_mla.operator import OPERATOR
from flashinfer.operators.author_api import ReferenceImplementation, Support
from .runner import run

IMPLEMENTATION = ReferenceImplementation(
    operator=OPERATOR,
    kernel_id="reference/attention/mixed_quant_sparse_flash_mla_v1",
    support=Support(cases=CAPABILITY_CASES),
    runner=run,
)

descriptor = IMPLEMENTATION.bind
