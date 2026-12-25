"""Public entry for the packed QKV causal Conv1d update and beta extraction."""


def causal_conv1d_update_split_beta(
    packed_qkv, conv_state, weight, query_start_loc, y, beta,
    conv_state_indices=None, num_accepted_tokens=None, *,
    num_tokens, max_chunk_len=8, use_silu=True, null_block_id=-1,
    backend="auto", kernel_id=None,
) -> None:
    """Convolve packed Q/K/V, update the state in place, and extract beta.

    Each rank supplies [Q | K | V | beta]. The 4-tap causal depthwise
    convolution and optional SiLU apply only to Q/K/V. The same kernel
    copies each rank's beta columns unchanged into the token-major output.

    ``packed_qkv[tp, capacity, 3 * rank_width + rank_heads]`` and
    ``conv_state[blocks, state_slots, dim]`` are BF16; ``weight[4, dim]`` is
    BF16; ``query_start_loc[B + 1]``, ``conv_state_indices[B]`` and
    ``num_accepted_tokens[B]`` are INT32. ``y[num_tokens, dim]`` and
    ``beta[num_tokens, tp * rank_heads]`` are caller-allocated BF16 outputs.
    For MTP, pass the previous round's accepted count for each sequence and
    reserve at least ``2 + chunk_len`` state rows for its candidate window.
    The count selects the history read offset; the new window starts at row 0.
    Pass ``None`` for ordinary decoding.

    The kernel writes ``y`` and ``beta`` and updates ``conv_state`` in place;
    all three buffers are mutated. Every ``query_start_loc`` difference must
    be at most ``max_chunk_len``. ``conv_state_indices`` selects a paged state
    block per sequence. A matching nonnegative ``null_block_id`` skips the
    convolution and state update; beta is still copied. This eager AOT operator
    does not support graph capture.
    """
    import torch

    from flashinfer.aclnn._ops import ensure_registered

    ensure_registered()
    torch.ops.flashinfer.causal_conv1d_update_split_beta(
        packed_qkv, conv_state, weight, query_start_loc, y, beta,
        conv_state_indices, num_accepted_tokens,
        num_tokens=num_tokens, max_chunk_len=max_chunk_len, use_silu=use_silu,
        null_block_id=null_block_id,
        backend=getattr(backend, "value", backend), kernel_id=kernel_id,
    )
