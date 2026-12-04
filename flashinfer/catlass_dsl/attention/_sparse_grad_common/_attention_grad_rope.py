"""Fused SFAG and SMLAG RoPE backward with shared Cube/Vector handoffs."""
import catlass.tla as tla

from ._attention_grad_pipeline import (
    _causal_tile_count, _grad_copy_kv_packets, _grad_copy_pair, _grad_gather_pairs,
    _grad_mmad_column, _grad_pack_kv, _grad_pack_rows, _grad_probability_stage, _grad_query_column,
    _grad_row_dot, _grad_row_offset, _grad_check_indices, _grad_causal_indices, _grad_store_rows, _grad_store_kv_pair, _grad_zero,
)


@tla.jit
def _grad_gather_table(table, original, dest, indices, layout, rows: tla.Constexpr[int],
                       width: tla.Constexpr[int], is_window, mla: tla.Constexpr[bool]):
    """Read the contiguous SWA interval or gather individual compressed/SFA tokens."""
    if tla.const_expr(mla):
        if is_window:
            positions = tla.make_tensor(indices, layout)
            tile = tla.make_layout(tla.make_shape(rows, width), tla.make_stride(width, 1))
            first = tla.Int64(positions[0]) * tla.Int64(width)
            tla.copy(tla.make_tensor(dest.ptr, tile), tla.make_tensor(original.ptr + first, tile))
        else:
            _grad_gather_pairs(table, dest, indices, layout, rows, width)
    else:
        _grad_gather_pairs(table, dest, indices, layout, rows, width)


@tla.jit
def _grad_refill_key(key, original, is_window, prefetched, packed_ptr, next_key, indices, index_layout,
                     sub, has_future, packet_ready, mla: tla.Constexpr[bool]):
    """Release each 16-row raw packet to MTE2 while MTE3 transfers the packed key."""
    rows, dim = 16, 512
    shape = tla.make_shape(rows, dim)
    layout = tla.make_layout(shape, tla.make_stride(dim, 1))
    even = tla.flag("key_even_stored", tla.pipes.MTE3, tla.pipes.VECTOR)
    odd = tla.flag("key_odd_stored", tla.pipes.MTE3, tla.pipes.VECTOR)
    released = tla.flag("key_raw_released", tla.pipes.VECTOR, tla.pipes.MTE2)
    for packet in tla.range_constexpr(4):
        stored = (even, odd)[packet % 2]
        if tla.const_expr(packet >= 2):
            tla.wait_flag(stored)
        raw = tla.make_tensor(prefetched.ptr + packet * rows * dim, layout)
        scratch = packed_ptr + (packet % 2) * (rows + 1) * dim
        packed = _grad_pack_rows(raw, scratch, rows, 1)
        tla.set_flag(packet_ready)
        tla.wait_flag(packet_ready)
        tla.copy(tla.tile_view(next_key, shape, tla.make_coord(4 * sub + packet, 0)), packed)
        if tla.const_expr(packet < 2):
            tla.set_flag(stored)
        if has_future:
            tla.set_flag(released)
            tla.wait_flag(released)
            _grad_gather_table(key, original, raw, indices + packet * rows, index_layout, rows, dim, is_window, mla)


@tla.jit
def _grad_scatter_pairs(index_ptr, index_layout, rows: tla.Constexpr[int], dim: tla.Constexpr[int],
                       rope_dim: tla.Constexpr[int], dkv, dkr, pair_ub, dkr_ub):
    positions = tla.make_tensor(index_ptr, index_layout)
    for pair in tla.range(rows // 2):
        row = pair * 2
        first = positions[row]
        second = positions[row + 1]
        _grad_copy_pair(dkv, pair_ub, row, first, second, dim, True)
        _grad_copy_pair(dkr, dkr_ub, row, first, second, rope_dim, True)


@tla.jit
def _grad_scatter_key_first(index_ptr, index_layout, rows: tla.Constexpr[int], pitch: tla.Constexpr[int],
                            rope_dim: tla.Constexpr[int], dkv, dkr, pair_ub, dkr_ub, key_ready, ready):
    """Start the dK atomics while Cube computes dV and the positional gradient."""
    width = pitch // 2
    positions = tla.make_tensor(index_ptr, index_layout)
    gm_layout = tla.make_layout(tla.make_shape(dkv.origin_shape[0], width), tla.make_stride(pitch, 1))
    ub_layout = tla.make_layout(tla.make_shape(rows, width), tla.make_stride(pitch, 1))
    for part in tla.range_constexpr(2):
        tla.cross_core_wait_flag((key_ready, ready)[part], tla.pipes.MTE3)
        dest = tla.make_tensor(dkv.ptr + part * width, gm_layout)
        source = tla.make_tensor(pair_ub.ptr + part * width, ub_layout)
        for pair in tla.range(rows // 2):
            row = 2 * pair
            first = positions[row]
            second = positions[row + 1]
            _grad_copy_pair(dest, source, row, first, second, width, True, pitch)
            if tla.const_expr(part == 1):
                _grad_copy_pair(dkr, dkr_ub, row, first, second, rope_dim, True)


@tla.jit
def _grad_scatter_half(index_ptr, index_layout, rows: tla.Constexpr[int], dim: tla.Constexpr[int],
                       rope_dim: tla.Constexpr[int], dkv, dkr, pair_ub, dkr_ub, ready,
                       mla: tla.Constexpr[bool], is_window, swa_rows: tla.Constexpr[int],
                       early_key: tla.Constexpr[bool], key_ready):
    if tla.const_expr(not early_key):
        tla.cross_core_wait_flag(ready, tla.pipes.MTE3)
    if tla.const_expr(mla):
        if is_window:
            first = tla.make_tensor(index_ptr, index_layout)[0]
            for feature in tla.range_constexpr(2):
                width = (dim, rope_dim)[feature]
                layout = tla.make_layout(tla.make_shape(rows, width), tla.make_stride(width, 1))
                dest = (dkv, dkr)[feature].ptr + tla.Int64(first) * tla.Int64(width)
                data = (pair_ub, dkr_ub)[feature].ptr
                tla.copy(tla.make_tensor(dest, layout), tla.make_tensor(data, layout),
                         tla.params.CopyUbToGmParams(atomic_mode=tla.params.AtomicMode.ADD))
        else:
            tokens = dkv.origin_shape[0] - swa_rows
            kv_layout = tla.make_layout(tla.make_shape(tokens, dim), tla.make_stride(dim, 1))
            kr_layout = tla.make_layout(tla.make_shape(tokens, rope_dim), tla.make_stride(rope_dim, 1))
            kv_dest = tla.make_tensor(dkv.ptr + swa_rows * dim, kv_layout)
            kr_dest = tla.make_tensor(dkr.ptr + swa_rows * rope_dim, kr_layout)
            _grad_scatter_pairs(index_ptr, index_layout, rows, dim, rope_dim, kv_dest, kr_dest, pair_ub, dkr_ub)
    elif tla.const_expr(early_key):
        _grad_scatter_key_first(index_ptr, index_layout, rows, dim, rope_dim, dkv, dkr, pair_ub, dkr_ub, key_ready, ready)
    else:
        _grad_scatter_pairs(index_ptr, index_layout, rows, dim, rope_dim, dkv, dkr, pair_ub, dkr_ub)


@tla.jit
def _grad_query_with_rope(
    pds_ready, a0_lock, b0_lock, rhs_pong, dq_a, ds_l1, l1_kv, kr_l1,
    b0_ptr, dq_ptr, dq_ref, dqr_acc, ni, nt, wait_for_ds: tla.Constexpr[bool],
):
    """Overlap the first two RHS transfers with Vector, then reuse dS for dQ and dQ-RoPE."""
    bm, bn = 64, 128
    # Preload the positional and first plain RHS while Vector prepares dS.
    first = tla.tile_view(l1_kv, tla.make_shape(bn, 128), tla.make_coord(0, 0))
    first_l0 = tla.make_tensor_like(b0_ptr, first, tla.arch.nZ)
    rope_l0 = tla.make_tensor_like(b0_ptr + bn * 128, kr_l1, tla.arch.nZ)
    b0_lock.lock(pipe=tla.arch.MTE1)
    tla.copy(first_l0, first)
    b0_lock.unlock(pipe=tla.arch.MTE1)
    rhs_pong.lock(pipe=tla.arch.MTE1)
    tla.copy(rope_l0, kr_l1)
    rhs_pong.unlock(pipe=tla.arch.MTE1)
    if tla.const_expr(wait_for_ds):
        tla.cross_core_wait_flag(pds_ready, tla.pipes.MTE1)
    a0_lock.lock(pipe=tla.arch.MTE1)
    tla.copy(dq_a, ds_l1)
    a0_lock.unlock(pipe=tla.arch.MTE1)
    a0_lock.lock(pipe=tla.arch.CUBE)
    rhs_pong.lock(pipe=tla.arch.CUBE)
    tla.mmad(dqr_acc, dq_a, rope_l0, init_c=ni == 0, unit_flag=3 if ni == nt - 1 else 2)
    rhs_pong.unlock(pipe=tla.arch.CUBE)
    column_ref = tla.tile_view(dq_ref, tla.make_shape(bm, 128), tla.make_coord(0, 0))
    acc = tla.make_tensor_like(dq_ptr, column_ref, tla.arch.L0Clayout)
    b0_lock.lock(pipe=tla.arch.CUBE)
    tla.mmad(acc, dq_a, first_l0, init_c=ni == 0, unit_flag=3 if ni == nt - 1 else 2)
    b0_lock.unlock(pipe=tla.arch.CUBE)
    for col in tla.range_constexpr(1, 4):
        bank = col % 2
        _grad_query_column(dq_a, l1_kv, b0_ptr + bank * bn * 128, (b0_lock, rhs_pong)[bank],
                           dq_ptr, column_ref, col, ni, nt, 128)
    a0_lock.unlock(pipe=tla.arch.CUBE)


@tla.jit
def _grad_store_mla_tables(acc, original, compressed, work, window_rows: tla.Constexpr[int],
                           width: tla.Constexpr[int], worker, workers):
    # The shared UB holds both the FP32 source and the BF16 destination.
    group = 16384 // width
    count = compressed.origin_shape[0]
    for kind in tla.range_constexpr(2):
        rows = (window_rows, count)[kind]
        src = (acc.ptr, acc.ptr + window_rows * width)[kind]
        dst = (original.ptr + (original.origin_shape[0] - window_rows) * width, compressed.ptr)[kind]
        _grad_store_rows(src, dst, work.ptr, rows, width, width, group, worker, workers, 1.0)
        if tla.const_expr(rows % group):
            offset = rows // group * group * width
            _grad_store_rows(src + offset, dst + offset, work.ptr, rows % group, width, width, 1, worker, workers, 1.0)


@tla.jit
def _grad_zero_prefix_slice(gm, zeros, size: tla.Constexpr[int], worker, workers: tla.Constexpr[int],
                            tile_index, tiles_per_query: tla.Constexpr[int]):
    """Assign disjoint prefix tiles to each query, Vector sub-core and sparse tile."""
    width = zeros.origin_shape[0]
    layout = tla.make_layout(tla.make_shape(width), tla.make_stride(1))
    for block in tla.range(worker + tile_index * workers, size // width, tiles_per_query * workers):
        dest = tla.make_tensor(gm + tla.Int64(block) * tla.Int64(width), layout)
        tla.copy(dest, zeros)
    if tla.const_expr(size % width):
        tail_layout = tla.make_layout(tla.make_shape(64), tla.make_stride(1))
        if tile_index == 0:
            for tail in tla.range(worker, (size % width) // 64, workers):
                tail_dest = tla.make_tensor(gm + (size // width) * width + tail * 64, tail_layout)
                tla.copy(tail_dest, tla.make_tensor(zeros.ptr, tail_layout))


@tla.jit
def _rope_grad_pipeline(
    q: tla.Tensor, qr: tla.Tensor, dy: tla.Tensor, key: tla.Tensor, kr: tla.Tensor,
    indices: tla.Tensor, dq: tla.Tensor, dqr: tla.Tensor, dkv: tla.Tensor,
    dkr: tla.Tensor, row_max: tla.Tensor, row_sum: tla.Tensor, saved_out: tla.Tensor,
    tables, status: tla.Tensor, visible: tla.Int32, scale: tla.Float32,
    mla: tla.Constexpr[bool], complete: tla.Constexpr[bool],
    l2_bytes: tla.Constexpr[int], resident_blocks: tla.Constexpr[int],
    prefix_rows: tla.Constexpr[int], window_pad: tla.Constexpr[int],
):
    prefix = prefix_rows > 0
    if tla.const_expr(mla):
        window_kv, window_rope, ori_out, cmp_out, ori_rope_out, cmp_rope_out = tables
        norm_out = row_sum
    else:
        dk_out, dv_out, dr_out = tables
        window_kv, window_rope = key, kr
    bm, bn, bk, half = 64, 128, 128, 32
    dim, rope_dim = 512, 64
    half_kv = bn // 2
    n = indices.origin_shape[1] + (bn if mla else 0)
    batches = indices.origin_shape[0]
    first_visible = visible + bn if mla else key.origin_shape[0] - batches + 1
    max_tiles = n // bn
    tile_lag = 1 if mla else 0
    spread_tiles = key.origin_shape[0] > max_tiles * resident_blocks * bn * 4
    # BF16 table reads and FP32 gradient writes share L2.
    table_fits_cache = key.origin_shape[0] * (dim + rope_dim) * 6 <= l2_bytes
    # For a resident MLA table, release the next score tile before waiting for the first scatter.
    query_between_slabs = mla and table_fits_cache
    publish_first = mla and table_fits_cache
    refill_packets = mla and not table_fits_cache
    stream_prefix = complete and mla and not table_fits_cache and not prefix
    exchange = tla.cross_flag("gather_score_exchange")
    pds_ready = tla.cross_flag("pds_l1_ready")
    kvgrad_ready = tla.cross_flag("kv_outputs_ready")
    early_key = not mla and not spread_tiles
    key_ready = tla.cross_flag("key_half_ready") if early_key else kvgrad_ready
    # MLA FIX may reuse the second dKV buffer as soon as Vector publishes its P and dS.
    probability_stored = tla.cross_flag("new_probability_stored") if mla else pds_ready
    kvgrad_free = tla.cross_flag("kv_outputs_free")
    # Short SFAG stripes deliver positional keys before the four plain-key packets.
    sf_early_rope = not mla and not spread_tiles
    rope_ready = tla.cross_flag("positional_input_ready") if sf_early_rope else kvgrad_ready
    gather_ready = tla.cross_flag("gather_l1_ready")
    a_tile_shape = tla.make_shape(bm, bk)
    b_tile_shape = tla.make_shape(bk, bn)
    c_tile_shape = tla.make_shape(bm, bn)
    b1_ptr = tla.allocate(2 * dim * bn, tla.BFloat16, tla.AddressSpace.l1, 512)
    a0_ptr = tla.allocate(4 * bm * bk, tla.BFloat16, tla.AddressSpace.l0a, 512)
    b0_ptr = tla.allocate(bm * dim, tla.BFloat16, tla.AddressSpace.l0b, 512)
    c0_ptr = tla.allocate(bm * dim, tla.Float32, tla.AddressSpace.l0c, 1024)
    a0_lock = tla.mutex("a0", id=2)
    b0_lock = tla.mutex("b0", id=3)
    rhs_lock = tla.mutex("rhs", id=1)
    q_ptr = tla.allocate(bm * dim, tla.BFloat16, tla.AddressSpace.l1, 512)
    dy_ptr = tla.allocate(bm * dim, tla.BFloat16, tla.AddressSpace.l1, 512)
    dq_ptr = tla.allocate(bm * dim, tla.Float32, tla.AddressSpace.l0c, 1024)
    dq_lock = tla.mutex("dq", id=5)
    p1_ptr = tla.allocate((1 + tile_lag) * bm * bn, tla.BFloat16, tla.AddressSpace.l1, 512)
    ds1_ptr = tla.allocate((1 + tile_lag) * bm * bn, tla.BFloat16, tla.AddressSpace.l1, 512)
    c0_lock = tla.mutex("c0", id=4)

    # Split-M gives each Vector sub-core half the Cube rows in its own UB.
    fp_shape = tla.make_shape(half, bn)
    ub_layout = tla.make_layout(fp_shape, tla.make_stride(bn, 1))
    # Both exchanged tiles are released after P/dS has been transferred to L1.
    # The packet packer reuses this buffer with one extra BF16 row of padding.
    padding = dim if refill_packets or sf_early_rope else dim // 2
    exchange_ptr = tla.allocate(2 * half * bn + padding, tla.Float32, tla.AddressSpace.ub, 256)
    score_ub = tla.make_tensor(exchange_ptr, ub_layout)
    dp_ub = tla.make_tensor(exchange_ptr + half * bn, ub_layout)
    stats_layout = tla.make_layout(tla.make_shape(half), tla.make_stride(1))
    max_ub = tla.make_tensor(tla.allocate(half, tla.Float32, tla.AddressSpace.ub, 256), stats_layout)
    sum_ub = tla.make_tensor(tla.allocate(half, tla.Float32, tla.AddressSpace.ub, 256), stats_layout)
    dot_ub = tla.make_tensor(tla.allocate(half, tla.Float32, tla.AddressSpace.ub, 256), stats_layout)
    if tla.const_expr(mla):
        norm_layout = tla.make_layout(tla.make_shape(bn), tla.make_stride(1))
        norm_ub = tla.make_tensor(tla.allocate(bn, tla.Float32, tla.AddressSpace.ub, 256), norm_layout)
    else:
        norm_ub = dot_ub
    kv_shape = tla.make_shape(half_kv, dim)
    kv_layout = tla.make_layout(kv_shape, tla.make_stride(dim, 1))
    kv_ptr = tla.allocate(2 * half_kv * dim, tla.BFloat16, tla.AddressSpace.ub, 256)
    kv_ub = tla.make_tensor(kv_ptr, kv_layout)
    key_prefetch = tla.make_tensor(
        tla.allocate((half_kv + 1) * dim, tla.BFloat16, tla.AddressSpace.ub, 256), kv_layout,
    )
    packed_reference = tla.make_tensor(key_prefetch.ptr, ub_layout)
    kv_packed = tla.make_tensor_like(kv_ptr + half_kv * dim, kv_ub, tla.arch.zNUnAlign)
    index_shape = tla.make_shape(half_kv)
    index_layout = tla.make_layout(index_shape, tla.make_stride(1))
    l1_view = tla.make_tensor(q.ptr, tla.make_layout(
        tla.make_shape(bn, dim), tla.make_stride(dim, 1), layoutTag=tla.arch.RowMajor,
    ))
    l1_transpose = tla.make_tensor(q.ptr, tla.make_layout(
        tla.make_shape(dim, bn), tla.make_stride(1, dim), layoutTag=tla.arch.ColumnMajor,
    ))
    target = tla.make_tensor(dq.ptr, tla.make_layout(c_tile_shape, tla.make_stride(bn, 1)))

    pds_layout = tla.make_layout(tla.make_shape(bm, bn), tla.make_stride(bn, 1))
    pds_view = tla.make_tensor(q.ptr, pds_layout)
    ds_l1 = tla.make_tensor_like(ds1_ptr, pds_view, tla.arch.zN)
    pds_t_view = tla.make_tensor(q.ptr, tla.make_layout(
        tla.make_shape(bn, bm), tla.make_stride(1, bn), layoutTag=tla.arch.ColumnMajor,
    ))
    p_packed = tla.make_tensor_like(kv_packed.ptr, packed_reference, tla.arch.zNUnAlign)
    ds_packed = tla.make_tensor_like(kv_packed.ptr + half * bn, packed_reference, tla.arch.zNUnAlign)

    grad_shape = tla.make_shape(bm, dim)
    grad_full_layout = tla.make_layout(grad_shape, tla.make_stride(dim, 1))
    # Write both KV gradients for each selected token with one atomic DMA.
    pair_ptr = tla.recast_ptr(kv_ptr, dtype=tla.Float32)
    scatter_width = dim if mla else 2 * dim
    pair_shape = tla.make_shape(half, scatter_width)
    pair_layout = tla.make_layout(pair_shape, tla.make_stride(scatter_width, 1))
    pair_ub = tla.make_tensor(pair_ptr, pair_layout)
    # MLA has one dKV table. Its two output slabs fit in the space SFAG uses for dK and dV.
    if tla.const_expr(mla):
        second_pair = tla.make_tensor(pair_ptr + half * dim, pair_layout)
    else:
        second_pair = pair_ub
    qr_ptr = tla.allocate(bm * rope_dim, tla.BFloat16, tla.AddressSpace.l1, 512)
    kr_ptr = tla.allocate(2 * bn * rope_dim, tla.BFloat16, tla.AddressSpace.l1, 512)
    qr_layout = tla.make_layout(tla.make_shape(bm, rope_dim), tla.make_stride(rope_dim, 1))
    qr_ref = tla.make_tensor(qr.ptr, qr_layout)
    qr_l1 = tla.make_tensor_like(qr_ptr, qr_ref, tla.arch.zN)
    kr_ref = tla.make_tensor(kr.ptr, tla.make_layout(
        tla.make_shape(bn, rope_dim), tla.make_stride(rope_dim, 1), layoutTag=tla.arch.RowMajor,
    ))
    kr_t_ref = tla.make_tensor(kr.ptr, tla.make_layout(
        tla.make_shape(rope_dim, bn), tla.make_stride(1, rope_dim), layoutTag=tla.arch.ColumnMajor,
    ))
    kr_ub_shape = tla.make_shape(half_kv, rope_dim)
    kr_ub_layout = tla.make_layout(kr_ub_shape, tla.make_stride(rope_dim, 1))
    kr_ub = tla.make_tensor(kv_ub.ptr, kr_ub_layout)
    kr_ub_packed = tla.make_tensor_like(kv_packed.ptr, kr_ub, tla.arch.zNUnAlign)
    dkr_layout = tla.make_layout(tla.make_shape(half, rope_dim), tla.make_stride(rope_dim, 1))
    dkr_ub = tla.make_tensor(tla.allocate(half * rope_dim, tla.Float32, tla.AddressSpace.ub, 256), dkr_layout)
    if tla.const_expr(mla):
        # A dedicated accumulator lets the next QK start while FIX copies the positional key gradient.
        c0_rope = tla.make_tensor_like(c0_ptr + bm * (dim - rope_dim), qr_ref, tla.arch.L0Clayout)
        rope_lock = tla.mutex("positional_key_output", id=0)
    else:
        c0_rope = tla.make_tensor_like(c0_ptr, qr_ref, tla.arch.L0Clayout)
        rope_lock = c0_lock
    # Keep the query RoPE gradient above the 256- and 128-column dKV banks.
    dqr_acc = tla.make_tensor_like(c0_ptr + bm * 384, qr_ref, tla.arch.L0Clayout)
    dq_shape = tla.make_shape(bm, dim // 2)
    dq_layout = tla.make_layout(dq_shape, tla.make_stride(dim, 1))
    dq_a = tla.make_tensor_like(a0_ptr, ds_l1, tla.arch.zN)
    q_ref = tla.make_tensor(q.ptr, grad_full_layout)
    q_l1 = tla.make_tensor_like(q_ptr, q_ref, tla.arch.zN)
    dy_l1 = tla.make_tensor_like(dy_ptr, q_ref, tla.arch.zN)
    dq_ref = tla.make_tensor(dq.ptr, dq_layout)
    dkv_copy = tla.params.CopyL0C2DstParams(unit_flag=3, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
    dq_copy = tla.params.CopyL0C2DstParams(
        unit_flag=3, quant_mode=tla.params.QuantMode.PER_TENSOR, quant_scale=scale,
    )

    if tla.const_expr(mla):
        # MLA folds scale into dS before the BF16 cast.
        dq_copy = tla.params.CopyL0C2DstParams(unit_flag=3)

    score_ping = tla.mutex("score_ping", id=6)
    score_pong = tla.mutex("score_pong", id=7)
    # The FIX/CUBE event is independent of the score MTE1/CUBE event.
    grad_pong = tla.mutex("grad_pong", id=7)
    with tla.cube():
        for batch in tla.range(prefix_rows + tla.arch.block_idx(), batches, tla.arch.block_num()):
            nt = max_tiles
            if tla.const_expr(prefix):
                nt = _causal_tile_count(first_visible + batch, max_tiles)
            rhs_lock.lock(pipe=tla.arch.MTE2)
            q_row_tile = tla.make_tensor(q.ptr + _grad_row_offset(batch * bm, dim, batches * bm), grad_full_layout)
            dy_row_tile = tla.make_tensor(dy.ptr + _grad_row_offset(batch * bm, dim, batches * bm), grad_full_layout)
            tla.copy(q_l1, q_row_tile)
            tla.copy(dy_l1, dy_row_tile)
            tla.copy(qr_l1, tla.make_tensor(qr.ptr + _grad_row_offset(batch * bm, rope_dim, batches * bm), qr_layout))
            rhs_lock.unlock(pipe=tla.arch.MTE2)
            rhs_lock.lock(pipe=tla.arch.MTE1)
            dq_lock.lock(pipe=tla.arch.CUBE)
            # Score the current tile while MLA retires dKV from the previous one.
            # The final iteration drains the pending MLA gradient.
            for ni in tla.range(nt + tile_lag):
                slot = ni % 2
                key_l1_ptr = b1_ptr + slot * bn * dim
                rope_l1_ptr = kr_ptr + slot * bn * rope_dim
                phase_key = tla.make_tensor_like(key_l1_ptr, l1_view, tla.arch.zN)
                phase_rope = tla.make_tensor_like(rope_l1_ptr, kr_ref, tla.arch.zN)
                ds_slot = slot if mla else 0
                phase_ds = tla.make_tensor_like(ds1_ptr + ds_slot * bm * bn, pds_view, tla.arch.zN)
                if not mla or ni < nt:
                    l1_rhs = tla.make_tensor_like(key_l1_ptr, l1_transpose, tla.arch.nZ)
                    kr_t_l1 = tla.make_tensor_like(rope_l1_ptr, kr_t_ref, tla.arch.nZ)
                    if tla.const_expr(not sf_early_rope):
                        tla.cross_core_wait_flag(gather_ready, tla.pipes.MTE1)
                    qk_acc = tla.make_tensor_like(c0_ptr, target)
                    dp_acc = tla.make_tensor_like(c0_ptr + bm * bn, target)
                    c0_lock.lock(pipe=tla.arch.CUBE)
                    a0_lock.lock(pipe=tla.arch.MTE1)
                    b0_lock.lock(pipe=tla.arch.MTE1)
                    qrope0 = tla.make_tensor_like(a0_ptr, qr_l1)
                    k_rope0 = tla.make_tensor_like(b0_ptr, kr_t_l1)
                    if tla.const_expr(mla or sf_early_rope):
                        # Start QK with RoPE in the lower bank while the first K panel uses the upper bank.
                        score_ping.lock(pipe=tla.arch.MTE1)
                        tla.copy(qrope0, qr_l1)
                        if tla.const_expr(sf_early_rope):
                            tla.cross_core_wait_flag(rope_ready, tla.pipes.MTE1)
                        tla.copy(k_rope0, kr_t_l1)
                        score_ping.unlock(pipe=tla.arch.MTE1)
                        score_ping.lock(pipe=tla.arch.CUBE)
                        tla.mmad(qk_acc, qrope0, k_rope0, init_c=True, unit_flag=2)
                        score_ping.unlock(pipe=tla.arch.CUBE)
                    if tla.const_expr(sf_early_rope):
                        tla.cross_core_wait_flag(gather_ready, tla.pipes.MTE1)
                    for issue in tla.range_constexpr(dim // bk):
                        # RoPE and the gradient products use the lower L0A bank.
                        # Reuse the upper Q/dY panel at the start of the next score.
                        ki = (1 + ni % 2, 0, 2 - ni % 2, 3)[issue]
                        panel_bank = 1 - issue % 2
                        score_lock = (score_ping, score_pong)[panel_bank]
                        score_a_ptr = a0_ptr + panel_bank * 2 * bm * bk
                        score_b_ptr = b0_ptr + panel_bank * bn * bk
                        q1 = tla.tile_view(q_l1, a_tile_shape, tla.make_coord(0, ki))
                        dy1 = tla.tile_view(dy_l1, a_tile_shape, tla.make_coord(0, ki))
                        b1 = tla.tile_view(l1_rhs, b_tile_shape, tla.make_coord(ki, 0))
                        q0 = tla.make_tensor_like(score_a_ptr, q1)
                        dy0 = tla.make_tensor_like(score_a_ptr + bm * bk, dy1)
                        b0 = tla.make_tensor_like(score_b_ptr, b1)
                        score_lock.lock(pipe=tla.arch.MTE1)
                        if tla.const_expr(issue == 0):
                            if ni == 0:
                                tla.copy(q0, q1)
                                tla.copy(dy0, dy1)
                        else:
                            tla.copy(q0, q1)
                            tla.copy(dy0, dy1)
                        tla.copy(b0, b1)
                        score_lock.unlock(pipe=tla.arch.MTE1)
                        score_lock.lock(pipe=tla.arch.CUBE)
                        last_k = 3 if issue == dim // bk - 1 else 2
                        tla.mmad(qk_acc, q0, b0, init_c=issue == 0 and not (mla or sf_early_rope), unit_flag=last_k if (mla or sf_early_rope) else 2)
                        tla.mmad(dp_acc, dy0, b0, init_c=issue == 0, unit_flag=last_k)
                        score_lock.unlock(pipe=tla.arch.CUBE)
                    a0_lock.unlock(pipe=tla.arch.MTE1)
                    b0_lock.unlock(pipe=tla.arch.MTE1)
                    a0_lock.lock(pipe=tla.arch.CUBE)
                    b0_lock.lock(pipe=tla.arch.CUBE)
                    b0_lock.unlock(pipe=tla.arch.CUBE)
                    a0_lock.unlock(pipe=tla.arch.CUBE)
                    if tla.const_expr(not (mla or sf_early_rope)):
                        a0_lock.lock(pipe=tla.arch.MTE1)
                        b0_lock.lock(pipe=tla.arch.MTE1)
                        tla.copy(qrope0, qr_l1)
                        tla.copy(k_rope0, kr_t_l1)
                        a0_lock.unlock(pipe=tla.arch.MTE1)
                        b0_lock.unlock(pipe=tla.arch.MTE1)
                        a0_lock.lock(pipe=tla.arch.CUBE)
                        b0_lock.lock(pipe=tla.arch.CUBE)
                        tla.mmad(qk_acc, qrope0, k_rope0, init_c=False, unit_flag=3)
                        b0_lock.unlock(pipe=tla.arch.CUBE)
                        a0_lock.unlock(pipe=tla.arch.CUBE)
                    c0_lock.unlock(pipe=tla.arch.CUBE)
                    c0_lock.lock(pipe=tla.arch.FIX)
                    fix_layout = tla.make_layout(c_tile_shape, tla.make_stride(bn, 1))
                    score_copy = tla.params.CopyL0C2DstParams(unit_flag=3, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
                    tla.copy(tla.make_tensor(score_ub.ptr, fix_layout), qk_acc, score_copy)
                    tla.copy(tla.make_tensor(dp_ub.ptr, fix_layout), dp_acc, score_copy)
                    c0_lock.unlock(pipe=tla.arch.FIX)
                    tla.cross_core_set_flag(exchange, tla.pipes.FIX)

                if ni >= tile_lag:
                    prior = (ni - 1) % 2 if mla else 0
                    prior_ds_t = tla.make_tensor_like(ds1_ptr + prior * bm * bn, pds_t_view, tla.arch.nZ)
                    prior_p_t = tla.make_tensor_like(p1_ptr + prior * bm * bn, pds_t_view, tla.arch.nZ)
                    if tla.const_expr(not mla):
                        tla.cross_core_wait_flag(pds_ready, tla.pipes.MTE1)
                    for step in tla.range(2):
                        if tla.const_expr(mla):
                            # Shared MLA values contribute to the same gradient as keys.
                            # Keep dS and P resident and accumulate both products before FIX.
                            left_shape = tla.make_shape(bm, bm)
                            a0_lock.lock(pipe=tla.arch.MTE1)
                            for grad in tla.range_constexpr(2):
                                left = tla.tile_view((prior_ds_t, prior_p_t)[grad], left_shape, tla.make_coord(step, 0))
                                left_l0 = tla.make_tensor_like(a0_ptr + grad * bm * bm, left, tla.arch.zN)
                                tla.copy(left_l0, left)
                            a0_lock.unlock(pipe=tla.arch.MTE1)
                            a0_lock.lock(pipe=tla.arch.CUBE)
                            for col in tla.range_constexpr(4):
                                width = 128
                                # Reverse the column order for the second resident-table slab.
                                feature = (col if step == 0 else 3 - col) if table_fits_cache else col
                                offset = feature * width
                                shape = tla.make_shape(bm, width)
                                layout = tla.make_layout(shape, tla.make_stride(dim, 1))
                                out = tla.make_tensor(pair_ptr + step * half * dim + offset, layout)
                                bank = col % 2
                                acc_lock = (c0_lock, grad_pong)[bank]
                                grad_acc = tla.make_tensor_like(c0_ptr + bank * bm * 256, out, tla.arch.L0Clayout)
                                acc_lock.lock(pipe=tla.arch.CUBE)
                                for grad in tla.range_constexpr(2):
                                    right = tla.tile_view((q_l1, dy_l1)[grad], shape, tla.make_coord(0, offset // width))
                                    panel_offset = (feature % 2) * bm * width if table_fits_cache else 0
                                    right_l0 = tla.make_tensor_like(b0_ptr + grad * bm * 256 + panel_offset,
                                                                    right, tla.arch.nZ)
                                    right_lock = (b0_lock, score_ping)[grad]
                                    right_lock.lock(pipe=tla.arch.MTE1)
                                    # dQ uses both right-operand banks between the two resident-table slabs.
                                    tla.copy(right_l0, right)
                                    right_lock.unlock(pipe=tla.arch.MTE1)
                                    right_lock.lock(pipe=tla.arch.CUBE)
                                    left_l0 = tla.make_tensor_like(a0_ptr + grad * bm * bm, left, tla.arch.zN)
                                    tla.mmad(grad_acc, left_l0, right_l0, init_c=grad == 0, unit_flag=2 + grad)
                                    right_lock.unlock(pipe=tla.arch.CUBE)
                                acc_lock.unlock(pipe=tla.arch.CUBE)
                                acc_lock.lock(pipe=tla.arch.FIX)
                                if tla.const_expr(col == 0):
                                    if step == 0:
                                        tla.cross_core_wait_flag(kvgrad_free, tla.pipes.FIX)
                                    else:
                                        tla.cross_core_wait_flag(probability_stored, tla.pipes.FIX)
                                tla.copy(out, grad_acc, dkv_copy)
                                acc_lock.unlock(pipe=tla.arch.FIX)
                        else:
                            # Keep each 64-token left tile resident while the two column banks alternate.
                            for grad in tla.range_constexpr(2):
                                left = tla.tile_view((prior_ds_t, prior_p_t)[grad], tla.make_shape(bm, bm), tla.make_coord(step, 0))
                                left_l0 = tla.make_tensor_like(a0_ptr, left, tla.arch.zN)
                                a0_lock.lock(pipe=tla.arch.MTE1)
                                tla.copy(left_l0, left)
                                a0_lock.unlock(pipe=tla.arch.MTE1)
                                a0_lock.lock(pipe=tla.arch.CUBE)
                                for col in tla.range_constexpr(4):
                                    bank = col % 2
                                    width = 128
                                    offset = col * width
                                    right_lock = (b0_lock, score_ping)[bank]
                                    acc_lock = (c0_lock, grad_pong)[bank]
                                    shape = tla.make_shape(bm, width)
                                    layout = tla.make_layout(shape, tla.make_stride(2 * dim, 1))
                                    right = tla.tile_view((q_l1, dy_l1)[grad], shape, tla.make_coord(0, offset // width))
                                    right_l0 = tla.make_tensor_like(b0_ptr + bank * bm * 256, right, tla.arch.nZ)
                                    out = tla.make_tensor(pair_ptr + grad * dim + offset, layout)
                                    grad_acc = tla.make_tensor_like(c0_ptr + bank * bm * 256, out, tla.arch.L0Clayout)
                                    _grad_mmad_column(left_l0, right, right_l0, grad_acc, right_lock, acc_lock)
                                    acc_lock.lock(pipe=tla.arch.FIX)
                                    if tla.const_expr(grad == 0 and col == 0):
                                        tla.cross_core_wait_flag(kvgrad_free, tla.pipes.FIX)
                                    tla.copy(out, grad_acc, dkv_copy)
                                    acc_lock.unlock(pipe=tla.arch.FIX)
                                    if tla.const_expr(early_key and grad == 0 and col == 3):
                                        tla.cross_core_set_flag(key_ready, tla.pipes.FIX)
                                a0_lock.unlock(pipe=tla.arch.CUBE)
                        left = tla.tile_view(prior_ds_t, tla.make_shape(bm, bm), tla.make_coord(step, 0))
                        right_l1 = qr_l1
                        grad_acc = c0_rope
                        left_l0 = tla.make_tensor_like(a0_ptr, left, tla.arch.zN)
                        right_l0 = tla.make_tensor_like(b0_ptr, right_l1, tla.arch.nZ)
                        # MLA keeps dS in L0A through both the KV and positional gradient products.
                        if tla.const_expr(not mla):
                            a0_lock.lock(pipe=tla.arch.MTE1)
                        b0_lock.lock(pipe=tla.arch.MTE1)
                        if tla.const_expr(not mla):
                            tla.copy(left_l0, left)
                        tla.copy(right_l0, right_l1)
                        b0_lock.unlock(pipe=tla.arch.MTE1)
                        if tla.const_expr(not mla):
                            a0_lock.unlock(pipe=tla.arch.MTE1)
                            a0_lock.lock(pipe=tla.arch.CUBE)
                        b0_lock.lock(pipe=tla.arch.CUBE)
                        rope_lock.lock(pipe=tla.arch.CUBE)
                        tla.mmad(grad_acc, left_l0, right_l0, init_c=True, unit_flag=3)
                        rope_lock.unlock(pipe=tla.arch.CUBE)
                        b0_lock.unlock(pipe=tla.arch.CUBE)
                        a0_lock.unlock(pipe=tla.arch.CUBE)
                        rope_lock.lock(pipe=tla.arch.FIX)
                        if tla.const_expr(mla):
                            if step == 1:
                                tla.cross_core_wait_flag(kvgrad_free, tla.pipes.FIX)
                        dkv_ub = tla.make_tensor(dkr_ub.ptr, qr_layout)
                        tla.copy(dkv_ub, grad_acc, dkv_copy)
                        rope_lock.unlock(pipe=tla.arch.FIX)
                        tla.cross_core_set_flag(kvgrad_ready, tla.pipes.FIX)
                        if tla.const_expr(not mla or query_between_slabs):
                            if step == 0 and (not mla or ni < nt):
                                _grad_query_with_rope(
                                    pds_ready, a0_lock, b0_lock, score_ping, dq_a, phase_ds, phase_key, phase_rope,
                                    b0_ptr, dq_ptr, dq_ref, dqr_acc, ni, nt, mla,
                                )
                if mla and ni < nt and (not query_between_slabs or ni == 0):
                    _grad_query_with_rope(
                        pds_ready, a0_lock, b0_lock, score_ping, dq_a, phase_ds, phase_key, phase_rope,
                        b0_ptr, dq_ptr, dq_ref, dqr_acc, ni, nt, True,
                    )
            dq_lock.unlock(pipe=tla.arch.CUBE)
            rhs_lock.unlock(pipe=tla.arch.MTE1)
            dq_lock.lock(pipe=tla.arch.FIX)
            for output_col in tla.range(2):
                q_result = tla.make_tensor_like(dq_ptr + output_col * bm * (dim // 2), dq_ref, tla.arch.L0Clayout)
                if tla.const_expr(batches * bm * dim > 1 << 31):
                    q_offset = _grad_row_offset(batch * bm, dim, batches * bm)
                    target_q = tla.make_tensor(dq.ptr + q_offset + output_col * (dim // 2), dq_layout)
                else:
                    target_q = tla.make_tensor(dq.ptr + (batch * bm * dim + output_col * (dim // 2)), dq_layout)
                tla.copy(target_q, q_result, dq_copy)
            tla.copy(tla.make_tensor(dqr.ptr + _grad_row_offset(batch * bm, rope_dim, batches * bm), qr_layout), dqr_acc, dq_copy)
            dq_lock.unlock(pipe=tla.arch.FIX)

    if tla.const_expr(complete):
        phase = tla.cross_flag("all_vector_workers", mode=0)
    scatter_retired = tla.flag("scatter_retired", tla.pipes.MTE3, tla.pipes.VECTOR)
    rope_loaded = tla.flag("rope_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    rope_stored = tla.flag("rope_stored", tla.pipes.MTE3, tla.pipes.VECTOR)
    packet_ready = tla.flag("sf_packet_ready", tla.pipes.VECTOR, tla.pipes.MTE3)
    with tla.vector():
        sub = tla.arch.sub_block_idx()
        index_half = tla.make_layout(tla.make_shape(half), tla.make_stride(1))
        first_key = tla.make_tensor_like(b1_ptr, l1_view, tla.arch.zN)
        first_rope = tla.make_tensor_like(kr_ptr, kr_ref, tla.arch.zN)
        # After P/dS, reuse the score and dP exchange buffer for RoPE and 32-row K packets.
        pack_buffer = tla.recast_ptr(exchange_ptr, dtype=tla.BFloat16)
        rope_prefetch = tla.make_tensor(pack_buffer, kr_ub_layout)
        rope_prepack = tla.make_tensor_like(
            pack_buffer + half_kv * rope_dim, rope_prefetch, tla.arch.zNUnAlign,
        )
        initial_rope = kr_ub if spread_tiles else rope_prefetch
        initial_rope_packed = kr_ub_packed if spread_tiles else rope_prepack
        startup_consumed = tla.flag("first_inputs_consumed", tla.pipes.VECTOR, tla.pipes.MTE2)
        packet_rows = 32
        dot_input_shape = tla.make_shape(half, dim)
        dot_input_layout = tla.make_layout(dot_input_shape, tla.make_stride(dim, 1))
        dy_for_dot = tla.make_tensor(kv_ub.ptr, dot_input_layout)
        output_for_dot = tla.make_tensor(kv_ub.ptr + half * dim, dot_input_layout)
        index_count = n
        swa_rows = window_kv.origin_shape[0] if mla else 0
        all_index_shape = tla.make_shape(index_count)
        all_index_layout = tla.make_layout(all_index_shape, tla.make_stride(1))
        all_indices = tla.make_tensor(tla.allocate(index_count, tla.Int32, tla.AddressSpace.ub, 256), all_index_layout)
        if tla.const_expr(stream_prefix):
            # Each sub-core keeps 2 KiB of zeros independent of the Cube/Vector exchange buffers.
            zero_tile = 1024
            zero_layout = tla.make_layout(tla.make_shape(zero_tile), tla.make_stride(1))
            zero_ptr = tla.allocate(zero_tile, tla.BFloat16, tla.AddressSpace.ub, 256)
            prefix_zeros = tla.make_tensor(zero_ptr, zero_layout)
            with tla.vec.func(mode="simd"):
                lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
                for chunk in tla.range(zero_tile // 128):
                    dest = tla.tile_view(prefix_zeros, tla.make_shape(128), tla.make_coord(chunk))
                    dest.store(tla.full(0, tla.BFloat16), mask=lanes)
            tla.pipe_barrier(tla.pipes.ALL)
        if tla.const_expr(complete):
            worker = 2 * tla.arch.block_idx() + sub
            workers = 2 * tla.arch.block_num()
            if tla.const_expr(mla):
                compressed_rows = key.origin_shape[0]
                original_rows = ori_out.origin_shape[0]
                kv_rows = swa_rows + compressed_rows
                if tla.const_expr(not prefix):
                    _grad_zero(norm_out.ptr, kv_ub.ptr, batches * (n - bn), worker, workers)
                    _grad_zero(dkv.ptr, kv_ub.ptr, kv_rows * dim, worker, workers)
                    _grad_zero(dkr.ptr, kv_ub.ptr, kv_rows * rope_dim, worker, workers)
                if tla.const_expr(not stream_prefix):
                    _grad_zero(ori_out.ptr, kv_ub.ptr, (original_rows - swa_rows) * dim, worker, workers)
                    _grad_zero(ori_rope_out.ptr, kv_ub.ptr, (original_rows - swa_rows) * rope_dim, worker, workers)
            else:
                kv_rows = key.origin_shape[0]
                if tla.const_expr(not prefix):
                    _grad_zero(dkv.ptr, kv_ub.ptr, kv_rows * 2 * dim, worker, workers)
                    _grad_zero(dkr.ptr, kv_ub.ptr, kv_rows * rope_dim, worker, workers)
            tla.cross_core_set_flag(phase, tla.pipes.MTE3)
            tla.cross_core_wait_flag(phase, tla.pipes.MTE3)
        for batch in tla.range(prefix_rows + tla.arch.block_idx(), batches, tla.arch.block_num()):
            nt = max_tiles
            if tla.const_expr(prefix):
                nt = _causal_tile_count(first_visible + batch, max_tiles)
            valid_count = tla.as_numeric(n)
            window_start = tla.as_numeric(0)
            if tla.const_expr(mla):
                compressed_layout = tla.make_layout(tla.make_shape(n - bn), tla.make_stride(1))
                selected = tla.make_tensor(all_indices.ptr + bn, compressed_layout)
                tla.copy(selected, tla.make_tensor(indices.ptr + _grad_row_offset(batch, n - bn, batches), compressed_layout))
                # Window DMA reads only the first index of each aligned 16-token packet.
                for packet_id in tla.range_constexpr(8):
                    all_indices[packet_id * 16] = batch + packet_id * 16
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(prefix):
                    valid_count = _grad_causal_indices(selected.ptr, status.ptr + 2 * batch + sub,
                                                       kv_ub.ptr, n - bn, visible + batch, True)
                    if batch < window_pad:
                        window_start = window_pad - batch
                else:
                    _grad_check_indices(selected.ptr, status.ptr + 2 * batch + sub, kv_ub.ptr,
                                        n - bn, (visible + batch) // 4)
            else:
                tla.copy(all_indices, tla.make_tensor(indices.ptr + batch * index_count, all_index_layout))
                tla.pipe_barrier(tla.pipes.ALL)
                if tla.const_expr(prefix):
                    valid_count = _grad_causal_indices(all_indices.ptr, status.ptr + 2 * batch + sub,
                                                       kv_ub.ptr, index_count, kv_rows - batches + batch + 1, False)
                elif tla.const_expr(complete):
                    _grad_check_indices(all_indices.ptr, status.ptr + 2 * batch + sub, kv_ub.ptr,
                                        index_count, kv_rows - batches + batch + 1)
            row0 = batch * bm + sub * half
            tla.copy(max_ub, tla.make_tensor(row_max.ptr + row0, stats_layout))
            if tla.const_expr(not mla):
                tla.copy(sum_ub, tla.make_tensor(row_sum.ptr + row0, stats_layout))
            # Stagger the token tiles across cores when a sparse stripe spans more than
            # four waves of tokens. Keep nearby rows together for smaller KV tables.
            tile_step = 1
            tile_start = 0
            if tla.const_expr(spread_tiles):
                # Neighboring cores begin a quarter stripe apart. The next group advances one tile.
                tile_start = (batch // 4 + (batch % 4) * (nt // 4)) % nt
            else:
                # The next 32-query wave starts in the KV stripe the last wave just used.
                reverse = (batch // 32) % 2
                tile_start = reverse * (nt - 1)
                tile_step = 1 + reverse * (nt - 2)
            slot0 = tile_start * bn + sub * half_kv
            kr_row = tla.make_shape(1, rope_dim)
            if tla.const_expr(spread_tiles):
                if tla.const_expr(mla):
                    _grad_gather_table(key, window_kv, kv_ub, all_indices.ptr + slot0, index_layout, half_kv, dim, slot0 < bn, True)
                    tla.pipe_barrier(tla.pipes.ALL)
                    _grad_pack_kv(kv_ub, kv_packed.ptr, tla.tile_view(first_key, kv_shape, tla.make_coord(sub, 0)), half_kv, 0)
                    tla.pipe_barrier(tla.pipes.ALL)
                    _grad_gather_table(kr, window_rope, kr_ub, all_indices.ptr + slot0, index_layout, half_kv, rope_dim, slot0 < bn, True)
                    tla.pipe_barrier(tla.pipes.ALL)
                else:
                    first_ids = tla.make_tensor(all_indices.ptr + slot0, index_layout)
                    key_row = tla.make_shape(1, dim)
                    for key_lane in tla.range(half_kv):
                        key_src = tla.tile_view(key, key_row, tla.make_coord(first_ids[key_lane], 0))
                        tla.copy(tla.tile_view(kv_ub, key_row, tla.make_coord(key_lane, 0)), key_src)
                    tla.pipe_barrier(tla.pipes.ALL)
                    _grad_pack_kv(kv_ub, kv_packed.ptr, tla.tile_view(first_key, kv_shape, tla.make_coord(sub, 0)), half_kv, 0)
                    tla.pipe_barrier(tla.pipes.ALL)
                    for rope_lane in tla.range(half_kv):
                        kr_src = tla.tile_view(kr, kr_row, tla.make_coord(first_ids[rope_lane], 0))
                        tla.copy(tla.tile_view(kr_ub, kr_row, tla.make_coord(rope_lane, 0)), kr_src)
                    tla.pipe_barrier(tla.pipes.ALL)
            else:
                # Gather RoPE into the exchange buffer while Vector packs the first key tile.
                _grad_gather_table(key, window_kv, kv_ub, all_indices.ptr + slot0,
                                       index_layout, half_kv, dim, slot0 < bn, mla)
                tla.set_flag(rope_loaded)
                _grad_gather_table(kr, window_rope, rope_prefetch, all_indices.ptr + slot0,
                                       index_layout, half_kv, rope_dim, slot0 < bn, mla)
                tla.wait_flag(rope_loaded)
                packed_key = _grad_pack_rows(kv_ub, kv_packed.ptr, half_kv, 0)
                tla.set_flag(packet_ready)
                tla.wait_flag(packet_ready)
                tla.copy(tla.tile_view(first_key, kv_shape, tla.make_coord(sub, 0)), packed_key)
                tla.set_flag(rope_loaded)
                tla.wait_flag(rope_loaded)
            with tla.vec.func(mode="simd"):
                stride = initial_rope_packed.stride[1][1] // initial_rope_packed.shape[1][0]
                rope_lanes, _ = tla.update_mask(rope_dim, dtype=tla.BFloat16)
                for pack_lane in tla.range(half_kv):
                    rope_coord = tla.make_coord(pack_lane, 0)
                    rope_value = tla.tile_view(initial_rope, kr_row, rope_coord).load()
                    tla.tile_view(initial_rope_packed, kr_row, rope_coord).store(
                        rope_value, params=tla.params.BlockStoreParams(block_stride=stride), mask=rope_lanes,
                    )
            if tla.const_expr(spread_tiles):
                tla.pipe_barrier(tla.pipes.ALL)
            else:
                tla.set_flag(packet_ready)
                tla.wait_flag(packet_ready)
            tla.copy(tla.tile_view(first_rope, kr_ub_shape, tla.make_coord(sub, 0)), initial_rope_packed)
            if tla.const_expr(sf_early_rope):
                tla.cross_core_set_flag(rope_ready, tla.pipes.MTE3)
            tla.cross_core_set_flag(gather_ready, tla.pipes.MTE3)
            if nt > 1:
                first_prefetch = ((tile_start + tile_step) % nt) * bn + sub * half_kv
                _grad_gather_table(key, window_kv, key_prefetch, all_indices.ptr + first_prefetch,
                                       index_layout, half_kv, dim, first_prefetch < bn, mla)
            if tla.const_expr(not spread_tiles):
                tla.set_flag(startup_consumed)
                tla.wait_flag(startup_consumed)
            _grad_row_dot(dy, saved_out, row0, dy_for_dot, output_for_dot, dot_ub)
            for ni in tla.range(nt + tile_lag):
                if not mla or ni < nt:
                    if ni > tile_lag:
                        tla.wait_flag(scatter_retired)
                    token_tile = (tile_start + tile_step * ni) % nt
                    start, end = tla.as_numeric(0), valid_count
                    if tla.const_expr(prefix and mla):
                        if token_tile == 0:
                            start, end = window_start, tla.as_numeric(bn)
                        else:
                            end = bn + valid_count
                    _grad_probability_stage(
                        score_ub, dp_ub, dot_ub, max_ub, sum_ub, norm_ub,
                        p_packed, ds_packed, scale, exchange, mla, token_tile, start, end, prefix,
                    )
                    if tla.const_expr(mla):
                        consumed = tla.flag("mla_scores_consumed", tla.pipes.VECTOR, tla.pipes.MTE2)
                        tla.set_flag(consumed)
                        tla.wait_flag(consumed)
                    pds_slot = ni % 2 if mla else 0
                    phase_p = tla.make_tensor_like(p1_ptr + pds_slot * bm * bn, pds_view, tla.arch.zN)
                    phase_ds = tla.make_tensor_like(ds1_ptr + pds_slot * bm * bn, pds_view, tla.arch.zN)
                    tla.copy(tla.tile_view(phase_p, fp_shape, tla.make_coord(sub, 0)), p_packed)
                    tla.copy(tla.tile_view(phase_ds, fp_shape, tla.make_coord(sub, 0)), ds_packed)
                    tla.cross_core_set_flag(pds_ready, tla.pipes.MTE3)
                    if mla and ni > 0:
                        tla.cross_core_set_flag(probability_stored, tla.pipes.MTE3)
                    if not mla or ni == 0:
                        tla.cross_core_set_flag(kvgrad_free, tla.pipes.MTE3)
                    if tla.const_expr(mla):
                        # Both Vector sub-cores contribute 32 heads to each compressed token.
                        if token_tile > 0:
                            norm_row = _grad_row_offset(batch, n - bn, batches)
                            norm_ptr = norm_out.ptr + norm_row + (token_tile - 1) * bn
                            tla.copy(tla.make_tensor(norm_ptr, norm_layout), norm_ub,
                                     tla.params.CopyUbToGmParams(atomic_mode=tla.params.AtomicMode.ADD))
                    if tla.const_expr(stream_prefix):
                        # The original KV gradient is live only in the SWA suffix. Clear the
                        # disjoint prefix while Cube consumes P and dS for this sparse tile.
                        logical_worker = 2 * batch + sub
                        untouched_rows = original_rows - swa_rows
                        _grad_zero_prefix_slice(ori_out.ptr, prefix_zeros, untouched_rows * dim,
                                                logical_worker, 2 * batches, ni, nt)
                        _grad_zero_prefix_slice(ori_rope_out.ptr, prefix_zeros, untouched_rows * rope_dim,
                                                logical_worker, 2 * batches, ni, nt)
                    # Prepare the next L1 slot while Cube consumes the current one.
                    if ni + 1 < nt:
                        rope_offset = ((tile_start + tile_step * (ni + 1)) % nt) * bn + sub * half_kv
                        _grad_gather_table(kr, window_rope, rope_prefetch, all_indices.ptr + rope_offset,
                                           index_layout, half_kv, rope_dim, rope_offset < bn, mla)
                if mla and ni == nt:
                    tla.cross_core_set_flag(probability_stored, tla.pipes.MTE3)
                # Scatter the first slab before preparing K, then retire the second slab.
                if ni >= tile_lag:
                    first_tile = (tile_start + tile_step * (ni - tile_lag)) % nt
                    _grad_scatter_half(
                        all_indices.ptr + (first_tile * bn + sub * half),
                        index_half, half, scatter_width, rope_dim, dkv, dkr, pair_ub, dkr_ub, kvgrad_ready, mla, first_tile == 0, swa_rows, early_key, key_ready,
                    )
                    tla.cross_core_set_flag(kvgrad_free, tla.pipes.MTE3)
                if ni + 1 < nt:
                    tla.set_flag(rope_loaded)
                    tla.wait_flag(rope_loaded)
                    with tla.vec.func(mode="simd"):
                        r_stride = rope_prepack.stride[1][1] // rope_prepack.shape[1][0]
                        r_lanes, _ = tla.update_mask(rope_dim, dtype=tla.BFloat16)
                        for prepack_lane in tla.range(half_kv):
                            r_coord = tla.make_coord(prepack_lane, 0)
                            r_value = tla.tile_view(rope_prefetch, kr_row, r_coord).load()
                            tla.tile_view(rope_prepack, kr_row, r_coord).store(
                                r_value, params=tla.params.BlockStoreParams(block_stride=r_stride),
                                mask=r_lanes,
                            )
                    tla.set_flag(packet_ready)
                    tla.wait_flag(packet_ready)
                    next_slot = (ni + 1) % 2
                    next_rope = tla.make_tensor_like(kr_ptr + next_slot * bn * rope_dim, kr_ref, tla.arch.zN)
                    tla.copy(tla.tile_view(next_rope, kr_ub_shape, tla.make_coord(sub, 0)), rope_prepack)
                    if tla.const_expr(sf_early_rope):
                        tla.cross_core_set_flag(rope_ready, tla.pipes.MTE3)
                    tla.set_flag(rope_stored)
                    tla.wait_flag(rope_stored)
                    next_key = tla.make_tensor_like(b1_ptr + next_slot * bn * dim, l1_view, tla.arch.zN)
                    if tla.const_expr(refill_packets or sf_early_rope):
                        future = ((tile_start + tile_step * (ni + 2)) % nt) * bn + sub * half_kv
                        _grad_refill_key(
                            key, window_kv, future < bn, key_prefetch, pack_buffer, next_key,
                            all_indices.ptr + future, index_layout, sub, ni + 2 < nt, packet_ready, mla,
                        )
                    else:
                        _grad_copy_kv_packets(key_prefetch, pack_buffer, next_key, sub, packet_rows, packet_ready)
                    tla.cross_core_set_flag(gather_ready, tla.pipes.MTE3)
                    if tla.const_expr(not mla and not sf_early_rope):
                        if ni + 2 < nt:
                            sf_offset = ((tile_start + tile_step * (ni + 2)) % nt) * bn + sub * half_kv
                            _grad_gather_table(key, window_kv, key_prefetch, all_indices.ptr + sf_offset,
                                               index_layout, half_kv, dim, sf_offset < bn, False)
                    if tla.const_expr(publish_first):
                        if ni + 2 < nt:
                            early_offset = ((tile_start + tile_step * (ni + 2)) % nt) * bn + sub * half_kv
                            _grad_gather_table(key, window_kv, key_prefetch, all_indices.ptr + early_offset,
                                           index_layout, half_kv, dim, early_offset < bn, mla)
                if ni >= tile_lag:
                    old_tile = (tile_start + tile_step * (ni - tile_lag)) % nt
                    _grad_scatter_half(
                        all_indices.ptr + (old_tile * bn + bm + sub * half),
                        index_half, half, scatter_width, rope_dim,
                        dkv, dkr, second_pair, dkr_ub, kvgrad_ready, mla, old_tile == 0, swa_rows, early_key, key_ready,
                    )
                    if mla and ni < nt:
                        tla.cross_core_set_flag(kvgrad_free, tla.pipes.MTE3)
                    if ni + 1 < nt:
                        tla.set_flag(scatter_retired)
            tla.pipe_barrier(tla.pipes.ALL)
        if tla.const_expr(complete):
            tla.cross_core_set_flag(phase, tla.pipes.MTE3)
            tla.cross_core_wait_flag(phase, tla.pipes.MTE2)
            if tla.const_expr(mla):
                _grad_store_mla_tables(dkv, ori_out, cmp_out, kv_ub, swa_rows, dim, worker, workers)
                _grad_store_mla_tables(dkr, ori_rope_out, cmp_rope_out, kv_ub, swa_rows, rope_dim, worker, workers)
            else:
                group = 32 if kv_rows % 32 == 0 else 16
                _grad_store_kv_pair(dkv.ptr, dk_out.ptr, dv_out.ptr, scale,
                                    tla.recast_ptr(kv_ub.ptr, dtype=tla.Float32), key_prefetch.ptr,
                                    worker, workers, kv_rows, group)
                rope_group = 128 if kv_rows % 128 == 0 else 16
                _grad_store_rows(dkr.ptr, dr_out.ptr, kv_ub.ptr, kv_rows, rope_dim, rope_dim,
                                 rope_group, worker, workers, scale)


@tla.kernel
def _sfag_cvc(
    q: tla.Tensor, qr: tla.Tensor, dy: tla.Tensor, key: tla.Tensor, kr: tla.Tensor,
    indices: tla.Tensor, dq: tla.Tensor, dqr: tla.Tensor, dkv: tla.Tensor,
    dkr: tla.Tensor, row_max: tla.Tensor, row_sum: tla.Tensor, saved_out: tla.Tensor,
    dk_out: tla.Tensor, dv_out: tla.Tensor, dr_out: tla.Tensor, status: tla.Tensor,
    scale: tla.Float32, mla: tla.Constexpr[bool], complete: tla.Constexpr[bool],
    l2_bytes: tla.Constexpr[int], resident_blocks: tla.Constexpr[int],
    prefix_rows: tla.Constexpr[int],
):
    _rope_grad_pipeline(q, qr, dy, key, kr, indices, dq, dqr, dkv, dkr, row_max, row_sum, saved_out,
                        (dk_out, dv_out, dr_out), status, tla.Int32(0), scale, mla, complete, l2_bytes, resident_blocks, prefix_rows, 0)


@tla.kernel
def _smlag_rope_cvc(
    q: tla.Tensor, qr: tla.Tensor, dy: tla.Tensor, original: tla.Tensor, compressed: tla.Tensor,
    original_rope: tla.Tensor, compressed_rope: tla.Tensor, indices: tla.Tensor,
    dq: tla.Tensor, dqr: tla.Tensor, dkv: tla.Tensor, dkr: tla.Tensor, lse: tla.Tensor,
    saved_out: tla.Tensor, ori_out: tla.Tensor, cmp_out: tla.Tensor,
    ori_rope_out: tla.Tensor, cmp_rope_out: tla.Tensor, norms: tla.Tensor, status: tla.Tensor,
    first_visible: tla.Int32, scale: tla.Float32,
    l2_bytes: tla.Constexpr[int], resident_blocks: tla.Constexpr[int],
    prefix_rows: tla.Constexpr[int], window_pad: tla.Constexpr[int],
):
    tables = (original, original_rope, ori_out, cmp_out, ori_rope_out, cmp_rope_out)
    _rope_grad_pipeline(q, qr, dy, compressed, compressed_rope, indices, dq, dqr, dkv, dkr, lse,
                        norms, saved_out, tables, status, first_visible, scale, True, True, l2_bytes, resident_blocks,
                        prefix_rows, window_pad)
