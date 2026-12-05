"""Allocate scratch on the caller's device and write the framework-owned output."""

from flashinfer import config


def run(query, key, weights, indices, actual_seq_lengths_query=None, actual_seq_lengths_key=None):
    import torch

    if config.jit_disabled():
        raise RuntimeError("LightningIndexer requires CATLASS DSL JIT")
    try:
        from .kernels import run as kernel
    except ModuleNotFoundError as exc:
        if exc.name != "catlass":
            raise
        raise RuntimeError("Install the catlass-dsl extra to run LightningIndexer") from exc
    with torch.npu.device(query.device):
        # Direct output avoids a second full index tensor on the asynchronous path.
        # Keep the temporary when a caller supplies storage shared with an input.
        storage = indices.untyped_storage().data_ptr()
        direct = None if any(t.untyped_storage().data_ptr() == storage
                             for t in (query, key, weights)) else indices
        if query.ndim == 3:
            q_ends = (query.shape[0],) if actual_seq_lengths_query is None else actual_seq_lengths_query
            k_ends = (key.shape[0],) if actual_seq_lengths_key is None else actual_seq_lengths_key
            result, _ = kernel(query, key, weights, q_ends, k_ends, layout=1, _out_indices=direct)
        else:
            result, _ = kernel(query, key, weights, _out_indices=direct)
        if result.data_ptr() != indices.data_ptr():
            indices.copy_(result)
