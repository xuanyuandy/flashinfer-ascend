"""Ascend950 CATLASS DSL declaration for the Kimi-K3.1 indexer prologue."""

from threading import Lock

from flashinfer.operators.attention.indexer_prolog.operator import OPERATOR
from flashinfer.operators.author_api import (
    CatlassDslImplementation,
    DimRange,
    PythonKernel,
    Support,
)
from flashinfer.runtime import KernelConstraints

KERNEL_ID = "catlass_dsl/attention/indexer_prolog/Ascend950"
DTYPE_SIGNATURE = (
    "bfloat16",
    "bfloat16",
    "uint8",
    "uint8",
    "uint8",
    "uint8",
    "float32",
    "float32",
    "bfloat16",
    "uint8",
    "float32",
    "int32",
    "uint8",
    "float32",
    "bfloat16",
    "bfloat16",
)
LAYOUT_SIGNATURE = ("ND",) * len(DTYPE_SIGNATURE)


class _LazyIndexerPrologRunner:
    """Load the CATLASS runtime only when the selected kernel is invoked."""

    def __init__(self, descriptor):
        self._descriptor = descriptor
        self._runner = None
        self._lock = Lock()

    def __call__(self, *arguments):
        runner = self._runner
        if runner is None:
            with self._lock:
                runner = self._runner
                if runner is None:
                    from .runner import CatlassDslIndexerPrologRunner

                    runner = CatlassDslIndexerPrologRunner(self._descriptor)
                    self._runner = runner
        return runner(*arguments)


def _runner_factory(descriptor):
    return _LazyIndexerPrologRunner(descriptor)


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id=KERNEL_ID,
    target_soc="Ascend950",
    support=Support(
        dimensions={"T": DimRange(1, 256, 1)},
        dtypes=("bfloat16", "uint8", "float32", "int32"),
        soc_models=("Ascend950",),
        physical_layouts=("ND",),
        specializations=(("tensor_contract", ("supported",)),),
        contiguous=False,
    ),
    constraints=KernelConstraints(
        supported_socs=("Ascend950",),
        dtype_signatures=(DTYPE_SIGNATURE,),
        layout_signatures=(LAYOUT_SIGNATURE,),
    ),
    source=PythonKernel(language="catlass_dsl"),
    runner_factory=_runner_factory,
)


__all__ = ["IMPLEMENTATION", "KERNEL_ID"]
