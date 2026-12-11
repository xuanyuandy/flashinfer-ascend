"""Host adapter for the optimized CATLASS indexer prologue."""

from __future__ import annotations

from .kernels import run


class CatlassDslIndexerPrologRunner:
    """Run the R369 CATLASS implementation and publish its fresh outputs."""

    def __init__(self, _descriptor):
        self._descriptor = _descriptor

    def __call__(
        self,
        hidden,
        wk_w,
        q_c,
        q_c_scale,
        wq_b,
        wq_b_scale,
        ln_w,
        ln_b,
        had,
        k_cache,
        k_scale_cache,
        slots,
        q_fp8,
        q_scale,
        k_bf16,
        indexer_weights,
    ):
        result = run(
            hidden,
            wk_w,
            q_c,
            q_c_scale,
            wq_b,
            wq_b_scale,
            ln_w,
            ln_b,
            had,
            k_cache,
            k_scale_cache,
            slots,
        )
        for output, value in zip(
            (q_fp8, q_scale, k_bf16, indexer_weights), result
        ):
            output.copy_(value)
