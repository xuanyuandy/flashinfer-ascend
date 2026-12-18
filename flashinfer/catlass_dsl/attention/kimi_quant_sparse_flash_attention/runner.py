"""Run the original complete host entry without adding output copies."""
class KimiQSFARunner:
    def __init__(self, _descriptor):
        pass

    def __call__(self, q, kv, indices, table, lengths, offsets, counts, scale, causal):
        from flashinfer import config
        if config.jit_disabled():
            raise RuntimeError("Kimi QSFA requires CATLASS DSL JIT")
        from .kernels.qsfa_kimi import run, run_model
        return run_model(q, kv, indices, table, lengths, offsets, counts, scale, causal, run)
