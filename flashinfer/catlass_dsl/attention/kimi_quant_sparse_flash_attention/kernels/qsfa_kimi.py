"""Single-device Kimi MLA with per-query sparse prefixes and V2 max/sum outputs."""

from functools import lru_cache
import struct

import catlass.tla as tla
from .qsfa_kimi_empty import store_empty
import torch
from torch.nn.functional import pad

from .qsfa_addr64 import (
    KV_BLOCK, NPU_ARCH, _MODE2_MAX_PAGES_PER_SEQ, _MODE2_PAGE_SIZE, static_range,
    _clamp_row_count, _cube_cores, _mode2_fetch_query, _mode2_install_query,
    _mode2_load_table, _mode2_query_prefix, _mode2_resolve_query, _signal_pipe, _vector_tensor,
)
from .qsfa_online_pipeline import _online_tiles, _pipeline_buffers
from .qsfa_submit import launch_args

_EXECUTORS = {}
HEAD_TILE = 16  # Each AIV consumes its own half of the PV output columns.


@tla.jit
def _kimi_query_bounds(task, cu_q, lengths, batch, span, width, causal: tla.Constexpr[bool], tokens):
    seq = tla.Int32(0)
    end = tla.Int32(0)
    if span > 0:
        seq = task // span
        end = (seq + 1) * span
    else:
        # TND permits empty sequences and arbitrary monotone offsets. Validate
        # the balanced-span estimate against this invocation's offsets.
        short = tokens // batch
        extra = tokens - short * batch
        boundary = extra * (short + 1)
        seq = tla.Int32(0)
        if task < boundary:
            seq = task // (short + 1)
        elif short > 0:
            seq = extra + (task - boundary) // short
        end = cu_q[seq + 1]
        if task < cu_q[seq] or task >= end:
            seq = tla.Int32(0)
            if batch <= 64:
                for step in static_range(6):
                    probe = seq + (32 >> step)
                    if probe < batch:
                        if cu_q[probe] <= task:
                            seq = probe
            else:
                for pos in tla.range(1, batch):
                    if cu_q[pos] <= task:
                        seq = pos
            end = cu_q[seq + 1]
    visible = lengths[seq]
    if causal:
        visible = visible - (end - task - 1)
    return seq, _clamp_row_count(visible, width * _MODE2_PAGE_SIZE)


@tla.kernel
def kimi_attention_kernel(
    q: tla.Tensor, kv: tla.Tensor, ids: tla.Tensor, table: tla.Tensor,
    offsets: tla.Tensor, lengths: tla.Tensor, caps: tla.Tensor,
    out: tla.Tensor, stats: tla.Tensor, scale: tla.Float32,
    tokens: tla.Int32, batch: tla.Int32, span: tla.Int32, pages: tla.Int32,
    table_width: tla.Constexpr[int], index_width: tla.Constexpr[int],
    has_caps: tla.Constexpr[bool], causal: tla.Constexpr[bool], live_heads: tla.Constexpr[int], q_window: tla.Constexpr[bool],
    compact_ranks: tla.Constexpr[bool] = False,
):
    sync, bufs, page_map, resolved, weights, q_l1, prob_free, _ = _pipeline_buffers(HEAD_TILE)
    resolved_read_done = tla.flag("kimi_resolved_read_done", tla.arch.SCALAR, tla.arch.MTE2, id=6)
    for token in tla.range(tla.arch.block_idx(), tokens, tla.arch.block_num()):
        count = _clamp_row_count(caps[token], index_width) if has_caps else tla.as_numeric(index_width)
        if count == 0:
            store_empty(sync, bufs, out, stats, token, tokens, HEAD_TILE, live_heads)
        else:
            tiles = (count + KV_BLOCK - 1) // KV_BLOCK
            tiles = tiles if tiles > 0 else tla.as_numeric(1)
            if tla.const_expr(compact_ranks):
                with tla.vector():
                    # Scalar consumes resolved across every raw gather. Close
                    # those reads before the next query overwrites this buffer.
                    _signal_pipe(resolved_read_done)
                    _signal_pipe(sync.bc_v2m)
                    dst = tla.recast_ptr(resolved, dtype=tla.Int32)
                    tla.copy(_vector_tensor(dst, index_width, 1),
                             _vector_tensor(ids.ptr + token * index_width, index_width, 1))
                    _signal_pipe(sync.phy_m2v)
                    _signal_pipe(sync.phy_vs)
            else:
                seq, visible = _kimi_query_bounds(token, offsets, lengths, batch, span, table_width, causal, tokens)
                raw = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
                lookup = page_map
                if tla.const_expr(table_width > _MODE2_MAX_PAGES_PER_SEQ):
                    with tla.vector():
                        _signal_pipe(sync.bc_v2m)
                    lookup = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.Int32)
                _mode2_load_table(lookup, table, seq, table_width)
                _mode2_resolve_query(sync, (raw,), ids, lookup, resolved, token * index_width,
                                     count if has_caps else None, tiles, visible, pages, False, compact=True)
            cache = tla.Int32(4 if table_width >= 16 else 0)
            if tla.const_expr(q_window):
                first = token * live_heads
                tail = first + HEAD_TILE > tokens * live_heads
                # Tail windows end at this token. All input addresses still belong to Q.
                first = first + live_heads - HEAD_TILE if tail else first
            else:
                first = token * HEAD_TILE
                tail = tla.Bool(False)
            prefix = _mode2_query_prefix(bufs, 2, False, HEAD_TILE)
            _mode2_fetch_query(sync, q_l1, prefix, q, 0, HEAD_TILE, first)
            _mode2_install_query(sync, bufs, prefix)
            _online_tiles(sync, bufs, q_l1, kv, resolved, weights, out, stats, stats, scale, 0,
                          tiles, cache, prob_free, False, False, False, False,
                          stats_stride=tokens * live_heads, m=HEAD_TILE, head_base=token * live_heads, live_heads=live_heads, tail_query=tail)
            with tla.cube():
                tla.set_flag(sync.q_l0a_free)



@lru_cache(maxsize=64)
def _launch_scalars(scale_bits, tokens, batch, span, pages):
    scale, = struct.unpack("<d", scale_bits)
    return (tla.Float32(scale), tla.Int32(tokens), tla.Int32(batch),
            tla.Int32(span), tla.Int32(pages))


def run(q, kv, ids, table, lengths, offsets, caps, scale, causal):
    from .kimi_ranked import compact_cache, use_ranked_cache
    from .qsfa_kimi_96 import kimi_attention_kernel as kernel_96

    tokens, heads, _ = q.shape
    ranked = use_ranked_cache(q, kv)
    if tokens == 32 and heads == 6 and table.shape[1] == 2048:
        ranked = False
    compact_ranks = ranked and heads != 96
    if compact_ranks:
        from .kimi_physical_keys import physical_keys
        from .kimi_sorted_dma import gather_ranks
        keys = physical_keys(kv, ids, table, lengths, offsets, caps, causal, compact_slots=True)
        ordered, order = torch.sort(keys, dim=-1)
        kv, inverse, _, _ = gather_ranks(kv, ordered.flatten(), order, keys.shape[-1], emit_metadata=False)
        ids = inverse.view_as(keys)
    elif ranked:
        # The compact pool uses one sequence. Page validity and causal visibility
        # have already been applied to each slot in the original TND sequence.
        kv, ids, table, lengths = compact_cache(kv, ids, table, lengths, offsets, caps, causal)
        offsets = None
        causal = False
    batch, width = table.shape
    padded = heads if heads == 96 else HEAD_TILE
    q_window = tokens * heads >= 2 * HEAD_TILE
    query = q if heads == padded or q_window else pad(q, (0, 0, 0, padded - heads))
    out = q.new_empty((tokens, heads, 512))
    stats = q.new_empty((2, tokens, heads), dtype=torch.float32)
    span = tokens // batch if offsets is None else 0
    tensors = (query, kv.view(torch.uint8), ids, table, lengths if offsets is None else offsets,
               lengths, lengths if caps is None else caps, out, stats)
    if heads == 96:
        tensors = tensors + (out, stats)
    scalars = _launch_scalars(struct.pack("<d", scale), tokens, batch, span, kv.shape[0])
    constants = (width, ids.shape[-1], caps is not None, causal)
    if heads != 96:
        constants += (heads, q_window, compact_ranks)
    kernel = kernel_96 if heads == 96 else kimi_attention_kernel
    executor, args = launch_args(
        _EXECUTORS, (str(q.device), heads, constants), kernel, tensors, scalars, constants,
        NPU_ARCH, 64,
    )
    executor(*args, block_num=min(_cube_cores(q.device), tokens))
    return out, stats[:1], stats[1:]


def run_model(q, kv, ids, table, lengths, offsets, caps, scale, causal, fallback):
    from .kimi_host_entry import run as native_host

    result = native_host(q, kv, ids, table, lengths, offsets, caps, scale, causal)
    if result is not None:
        return result
    return fallback(q, kv, ids, table, lengths, offsets, caps, scale, causal)
