"""Public facade for the Kimi-K3.1 indexer prologue."""

from flashinfer.operators.attention.indexer_prolog.operator import _functional


def indexer_prolog(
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
    *,
    backend=None,
    kernel_id=None,
):
    """Run the fused indexer prologue and mutate both K cache inputs in place."""
    return _functional(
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
        backend=backend,
        kernel_id=kernel_id,
    )


__all__ = ["indexer_prolog"]
