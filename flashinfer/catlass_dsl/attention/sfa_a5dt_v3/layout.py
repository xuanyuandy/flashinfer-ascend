"""Flash Lab SFA entry for Ascend950DT paged and 16K BSND training paths."""

_INT64_MAX = (1 << 63) - 1


def sparse_flash_attention(
    query, key, value, sparse_indices, block_table=None,
    actual_seq_lengths_query=None, actual_seq_lengths_kv=None,
    query_rope=None, key_rope=None, sinks=None, scale_value=1.0,
    sparse_block_size=1, layout_query="BSND", layout_kv="BSND", sparse_mode=3,
    pre_tokens=_INT64_MAX, next_tokens=_INT64_MAX, attention_mode=0,
    return_softmax_lse=False,
):
    """Return attention, softmax max and softmax sum in Flash Lab argument order."""
    import torch

    if (
        layout_query == layout_kv == "BSND" and return_softmax_lse
        and attention_mode == 2 and sparse_mode == 3 and sparse_block_size == 1
        and pre_tokens == next_tokens == _INT64_MAX and sinks is None
        and block_table is None and actual_seq_lengths_query is None and actual_seq_lengths_kv is None
        and query.device.type == "npu" and query.shape == (1, 16384, 64, 512)
        and key.shape == (1, 16384, 1, 512) and isinstance(value, torch.Tensor)
        and value.shape == key.shape and value.stride() == key.stride()
        and value.data_ptr() == key.data_ptr() and value.device == key.device and value.dtype == key.dtype
        and query_rope is not None and query_rope.shape == (1, 16384, 64, 64)
        and key_rope is not None and key_rope.shape == (1, 16384, 1, 64)
        and sparse_indices.shape == (1, 16384, 1, 2048) and sparse_indices.dtype == torch.int32
        and all(t.dtype == torch.bfloat16 for t in (query, key, query_rope, key_rope))
        and all(t.device == query.device and t.is_contiguous()
                for t in (query, key, sparse_indices, query_rope, key_rope))
        and torch.npu.get_device_name(query.device).startswith("Ascend950DT")
    ):
        from .sfa64_v3 import run_bsnd_training
        return run_bsnd_training(query, key, sparse_indices, query_rope, key_rope, scale_value)

    if (
        layout_kv == "PA_BSND" and layout_query == "BSND"
        and attention_mode == 2 and sparse_mode == 3 and sparse_block_size == 1
        and pre_tokens == next_tokens == _INT64_MAX and not return_softmax_lse
        and sinks is None and actual_seq_lengths_query is None and actual_seq_lengths_kv is not None
        and query_rope is not None and key_rope is not None and block_table is not None
        and query.device.type == "npu" and query.ndim == 4
        and query.dtype == torch.bfloat16 and query.shape[2:] == (64, 512)
        and key.ndim == 4 and key.shape[1:] == (128, 1, 512) and key.shape[0] > 0
        and isinstance(value, torch.Tensor) and value.data_ptr() == key.data_ptr()
        and value.stride() == key.stride() and value.shape == key.shape
        and sparse_indices.shape == (query.shape[0], query.shape[1], 1, 2048)
        and block_table.ndim == 2 and block_table.shape[0] == query.shape[0] and block_table.shape[1] > 0
        and actual_seq_lengths_kv.shape == (query.shape[0],)
        and max(key.shape[0] * 128, block_table.shape[1] * 128,
                block_table.numel(), sparse_indices.numel()) <= 2**31 - 1
        and torch.npu.get_device_name(query.device).startswith("Ascend950DT")
    ):
        # run validates the remaining tensor dtypes, devices, shapes and strides.
        # Rebind each call, including when the model has replaced the KV allocation.
        from .sfa64_v3 import run
        return run(query, key, value, sparse_indices, block_table=block_table,
                   query_rope=query_rope, key_rope=key_rope, seqused_kv=actual_seq_lengths_kv,
                   scale_value=scale_value)

    from flash_lab_dsl.operators import attention_forward_dsl as flash_lab
    # The integration wheel keeps the original entry under a private name.
    original = getattr(flash_lab, "_sparse_flash_attention_028", flash_lab.sparse_flash_attention)
    return original(
        query, key, value, sparse_indices, block_table, actual_seq_lengths_query, actual_seq_lengths_kv,
        query_rope, key_rope, sinks, scale_value, sparse_block_size, layout_query, layout_kv,
        sparse_mode, pre_tokens, next_tokens, attention_mode, return_softmax_lse,
    )
