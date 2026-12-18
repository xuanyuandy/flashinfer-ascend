"""Three-slot, L0A-double-buffered, compact zero-bubble interleaved Pack+PV pipeline with 2-row interleaved Softmax, fast 32-bit gather, cross-token Q/resolve/tile-0 prefetch, head-split-balanced & pre-resolved-sorted Kimi attention for 96 heads on Ascend 950DT."""

from dataclasses import dataclass
import catlass.tla as tla
from .qsfa_kimi_empty import store_empty
from .qsfa_addr64 import (
    _clamp_row_count,
    _dm,
    _matrix_tensor,
    _matrix_tile,
    _matrix_view,
    _max,
    _mode2_copy_records,
    _mode2_copy_singles,
    _mode2_finish_values,
    _mode2_guard_empty_rows,
    _mode2_load_table,
    _mode2_query_bounds,
    _mode2_resolve_records,
    _mode2_tile_weights,
    _set_both_aiv,
    _signal_pipe,
    _sum,
    _vector_layout,
    _vector_tensor,
    _vector_view,
    _wait_both_aiv,
    declare_sync,
    init_sync,
    static_range,
    vec_init_from_sinks,
)
from .qsfa_phys64 import (
    HEAD_DIM,
    KV_BLOCK,
    ROPE_DIM,
    VL,
    _MODE2_FP8_GROUP,
    _MODE2_GATHER_ROWS,
    _MODE2_INVALID_ROW,
    _MODE2_QUERY_DIM,
    _MODE2_RECORD_BYTES,
    _MODE2_SCALE_OFFSET,
    _MODE2_TOPK,
    _MODE2_UB_RECORD_BYTES,
    _k_slot_ptr,
    _mode2_pack_records,
    _single_query_insert_nz,
    _ub_p,
    l1_p_tensor,
)
from .qsfa_online_pipeline import _read32


@dataclass
class Head96Buffers:
    l1_k: object
    l1_rope: object
    l1_p: object
    ub_kv0: object
    ub_kv1: object
    ub_o16: object
    ub_otmp_full: object
    ub_o: object
    ub_p: object
    ub_s: object
    ub_sum: object
    ub_max: object
    ub_dm: object
    ub_sink: object
    ub_pv_stats: object


@tla.jit
def _allocate_buffers():
    u = tla.AddressSpace.ub
    l = tla.AddressSpace.l1
    b = tla.BFloat16
    f = tla.Float32
    return Head96Buffers(
        tla.allocate(3 * 128 * 512, b, l, 512),
        tla.allocate(2 * 128 * 64, b, l, 512),
        tla.allocate(96 * 128, b, l, 512),
        tla.allocate(32 * 672, tla.UInt8, u, 256),
        tla.allocate(17 * 576, b, u, 256),
        tla.allocate(17 * 576, b, u, 256),
        tla.allocate(6144 + 32 * 672 // 4, f, u, 256),
        tla.allocate(48 * 512, f, u, 256),
        tla.allocate(48 * 128, b, u, 256),
        tla.allocate(48 * 128, f, u, 256),
        tla.allocate(128, f, u, 256),
        tla.allocate(128, f, u, 256),
        tla.allocate(96, f, u, 256),
        tla.allocate(48, f, u, 256),
        tla.allocate(128, f, u, 256),
    )


@tla.jit
def _copy_kv_rec(dst, src, count, stride, disable_cache: tla.Constexpr[bool]):
    if tla.const_expr(disable_cache):
        _mode2_copy_records(dst, src, count, stride, tla.params.CachePolicy.DISABLE)
    else:
        _mode2_copy_records(dst, src, count, stride, tla.params.CachePolicy.NORMAL)


@tla.jit
def _gather32_no_holes(dst, src, resolved, disable_cache: tla.Constexpr[bool], is_sorted: tla.Constexpr[bool]):
    """Compact branch-free 32-bit scalar gather for no-holes tiles."""
    ids = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), 32, 1)
    max_diff = tla.Int32(3273549)
    for row in tla.range(0, 32, 2):
        a = ids[row]
        b = ids[row + 1]
        output = dst + row * _MODE2_UB_RECORD_BYTES
        if tla.const_expr(is_sorted):
            lo = a
            hi = b
        else:
            lo = a if a < b else b
            hi = b if a < b else a
        diff = hi - lo
        offset_lo = lo.to(tla.Int64) * tla.Int64(_MODE2_RECORD_BYTES)
        if diff > 0 and diff < max_diff:
            _copy_kv_rec(output, src + offset_lo, 2, diff * _MODE2_RECORD_BYTES, disable_cache)
        else:
            offset_hi = hi.to(tla.Int64) * tla.Int64(_MODE2_RECORD_BYTES)
            _copy_kv_rec(output, src + offset_lo, 1, _MODE2_RECORD_BYTES, disable_cache)
            _copy_kv_rec(output + _MODE2_UB_RECORD_BYTES, src + offset_hi, 1, _MODE2_RECORD_BYTES, disable_cache)


@tla.jit
def _gather32_safe(dst, src, resolved, disable_cache: tla.Constexpr[bool]):
    """Ultra-compact hole-safe scalar gather (skips invalid < 0 rows)."""
    ids = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), 32, 1)
    for row in tla.range(32):
        idx = ids[row]
        if idx >= 0:
            off = idx.to(tla.Int64) * tla.Int64(_MODE2_RECORD_BYTES)
            _copy_kv_rec(dst + row * _MODE2_UB_RECORD_BYTES, src + off, 1, _MODE2_RECORD_BYTES, disable_cache)


@tla.jit
def _tile_has_holes(desc_ptr, is_sorted: tla.Constexpr[bool]):
    """Check if a 128-row tile contains any invalid (-1) row: sorted has -1 at [0], compacted/tail has -1 at [127]."""
    v = _vector_tensor(tla.recast_ptr(desc_ptr, dtype=tla.Int32), 128, 1)
    return tla.Int32(1) if v[0 if tla.const_expr(is_sorted) else 127] < 0 else tla.Int32(0)


@tla.jit
def _read32_fast(
    kv, desc, raw, lock, disable_cache: tla.Constexpr[bool], has_holes, is_sorted: tla.Constexpr[bool],
    known_no_holes: tla.Constexpr[bool] = False,
):
    lock.lock(pipe=tla.arch.MTE2)
    if tla.const_expr(known_no_holes):
        _gather32_no_holes(raw, kv.ptr, desc, disable_cache, is_sorted)
    else:
        if has_holes != 0:
            _gather32_safe(raw, kv.ptr, desc, disable_cache)
        else:
            _gather32_no_holes(raw, kv.ptr, desc, disable_cache, is_sorted)
    lock.unlock(pipe=tla.arch.MTE2)


@tla.jit
def _store_empty_partial(sync, bufs, partial_o, partial_stats, slot, slots, tail_k_splits: tla.Constexpr[int]):
    with tla.vector():
        rows = 48
        row = slot * 96 + tla.arch.sub_block_idx() * rows
        chunk_elems = 24 * 128
        tail_idx_s = slot // tail_k_splits
        split_idx_s = slot % tail_k_splits
        h0_s = tla.arch.sub_block_idx() * 2
        h1_s = h0_s + 1
        z_ub = _matrix_tensor(bufs.ub_otmp_full, 24, 128, 128, 1, tla.arch.RowMajor)
        max_ub = _vector_tensor(bufs.ub_max, rows, 1)
        sum_ub = _vector_tensor(bufs.ub_sum, rows, 1)
        sync.m_o16.lock(pipe=tla.arch.VECTOR)
        with tla.vec.func(mode="simd"):
            active, _ = tla.update_mask(rows, dtype=tla.Float32)
            zv = tla.full(0.0, dtype=tla.Float32)
            max_ub.store(tla.full(-2.0e38, dtype=tla.Float32), mask=active)
            sum_ub.store(zv, mask=active)
            for rz in tla.range(24):
                _matrix_tile(z_ub, rz, 0, 1, VL).store(zv)
                _matrix_tile(z_ub, rz, VL, 1, VL).store(zv)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        sync.m_o16.unlock(pipe=tla.arch.VECTOR)
        sync.m_o16.lock(pipe=tla.arch.MTE3)
        z_vec = _vector_tensor(bufs.ub_otmp_full, chunk_elems, 1)
        for seg in tla.range(4):
            off0 = (((tail_idx_s * 4 + seg) * 4 + h0_s) * tail_k_splits + split_idx_s).to(tla.Int64) * tla.Int64(chunk_elems)
            off1 = (((tail_idx_s * 4 + seg) * 4 + h1_s) * tail_k_splits + split_idx_s).to(tla.Int64) * tla.Int64(chunk_elems)
            tla.copy(_vector_tensor(partial_o.ptr + off0, chunk_elems, 1), z_vec)
            tla.copy(_vector_tensor(partial_o.ptr + off1, chunk_elems, 1), z_vec)
        ld = _vector_layout(rows, 1)
        tla.copy(tla.make_tensor(partial_stats.ptr + row, ld), max_ub)
        tla.copy(tla.make_tensor(partial_stats.ptr + slots * 96 + row, ld), sum_ub)
        _signal_pipe(sync.phy_m3v)
        sync.m_o16.unlock(pipe=tla.arch.MTE3)


@tla.jit
def _compact_resolved(resolved, start_idx, width):
    physical = _vector_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), width, 1)
    write = start_idx
    for read in tla.range(start_idx, width):
        entry = physical[read]
        if entry != _MODE2_INVALID_ROW:
            physical[write] = entry
            write = write + 1
    for tail in tla.range(write, width):
        physical[tail] = tla.Int32(_MODE2_INVALID_ROW)


@tla.jit
def _resolve_and_prefetch_tile0(
    sync, bufs, kv, ids, table, lookup, resolved, seq, first, count, tiles, visible, pages,
    tile_shift, disable_cache: tla.Constexpr[bool],
    table_width: tla.Constexpr[int], has_caps: tla.Constexpr[bool], pre_resolved: tla.Constexpr[bool],
):
    raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
    raw_b = tla.recast_ptr(bufs.ub_otmp_full + 6144, dtype=tla.UInt8)
    if tla.const_expr(pre_resolved):
        with tla.vector():
            width = tiles * KV_BLOCK
            layout = _vector_layout(width, 1)
            _signal_pipe(sync.bc_v2m)
            tla.copy(
                tla.make_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), layout),
                tla.make_tensor(ids.ptr + first, layout),
            )
            _signal_pipe(sync.phy_m2v)
            _signal_pipe(sync.phy_vs)
            h_flag = _tile_has_holes(resolved + tile_shift * 128, True)
            start = tla.arch.sub_block_idx() * 64
            _read32_fast(kv, resolved + tile_shift * 128 + start, raw_a, sync.m_dq_rec0, disable_cache, h_flag, True)
            _read32_fast(kv, resolved + tile_shift * 128 + start + 32, raw_b, sync.m_dq_rec1, disable_cache, h_flag, True)
    elif tla.const_expr(table_width <= 4096):
        with tla.vector():
            _signal_pipe(sync.bc_v2m)
        _mode2_load_table(lookup, table, seq, table_width)
        with tla.vector():
            width = tiles * KV_BLOCK
            layout = _vector_layout(width, 1)
            ids_ub = tla.recast_ptr(bufs.ub_kv1, dtype=tla.Int32)
            hole_flag0 = ids_ub + _MODE2_TOPK
            hole_flag1 = ids_ub + _MODE2_TOPK + VL
            tla.copy(tla.make_tensor(ids_ub, layout), tla.make_tensor(ids.ptr + first, layout))
            _signal_pipe(sync.phy_m2v)
            t0_count = (count if count < 128 else tla.Int32(128)) if tla.const_expr(has_caps) else None
            _mode2_resolve_records(ids_ub, lookup, resolved, None, t0_count, visible, pages, 128, False, hole_flag0)
            _signal_pipe(sync.phy_vs)
            status0 = _vector_tensor(hole_flag0, VL, 1)
            t0_ok = (status0[0] == 0) and (count >= 128 if tla.const_expr(has_caps) else True)
            start = tla.arch.sub_block_idx() * 64
            if t0_ok:
                _read32_fast(kv, resolved + start, raw_a, sync.m_dq_rec0, disable_cache, tla.Int32(0), False, True)
                _read32_fast(kv, resolved + start + 32, raw_b, sync.m_dq_rec1, disable_cache, tla.Int32(0), False, True)
                if width > 128:
                    rem_count = (count - 128 if count > 128 else tla.Int32(0)) if tla.const_expr(has_caps) else None
                    _mode2_resolve_records(
                        ids_ub + 128, lookup, resolved + 128, None, rem_count, visible, pages, width - 128, False, hole_flag1
                    )
                    _signal_pipe(sync.phy_vs)
                    status1 = _vector_tensor(hole_flag1, VL, 1)
                    if status1[0] != 0:
                        _compact_resolved(resolved, tla.Int32(128), width)
                _signal_pipe(sync.phy_s2v)
            else:
                if width > 128:
                    rem_count = (count - 128 if count > 128 else tla.Int32(0)) if tla.const_expr(has_caps) else None
                    _mode2_resolve_records(
                        ids_ub + 128, lookup, resolved + 128, None, rem_count, visible, pages, width - 128, False, hole_flag1
                    )
                    _signal_pipe(sync.phy_vs)
                _compact_resolved(resolved, tla.Int32(0), width)
                _signal_pipe(sync.phy_s2v)
                _read32_fast(kv, resolved + start, raw_a, sync.m_dq_rec0, disable_cache, tla.Int32(1), False)
                _read32_fast(kv, resolved + start + 32, raw_b, sync.m_dq_rec1, disable_cache, tla.Int32(1), False)
    else:
        with tla.vector():
            _signal_pipe(sync.bc_v2m)
        _mode2_load_table(lookup, table, seq, table_width)
        with tla.vector():
            record_lock = sync.m_dq_rec0
            width = tiles * KV_BLOCK
            layout = _vector_layout(width, 1)
            raw_i32 = tla.recast_ptr(raw_a, dtype=tla.Int32)
            record_lock.lock(pipe=tla.arch.MTE2)
            tla.copy(tla.make_tensor(raw_i32, layout), tla.make_tensor(ids.ptr + first, layout))
            record_lock.unlock(pipe=tla.arch.MTE2)
            record_lock.lock(pipe=tla.arch.VECTOR)
            hole_flag = raw_i32 + _MODE2_TOPK
            _mode2_resolve_records(
                raw_i32, lookup, resolved, None, count if tla.const_expr(has_caps) else None,
                visible, pages, width, False, hole_flag,
            )
            _signal_pipe(sync.phy_vs)
            status = _vector_tensor(hole_flag, VL, 1)
            if status[0] != 0:
                _compact_resolved(resolved, tla.Int32(0), width)
                _signal_pipe(sync.phy_s2v)
            record_lock.unlock(pipe=tla.arch.VECTOR)
            _signal_pipe(sync.phy_vs)
            start = tla.arch.sub_block_idx() * 64
            _signal_pipe(sync.bc_v2m)
            _read32_fast(kv, resolved + start, raw_a, sync.m_dq_rec0, disable_cache, tla.Int32(1), False)
            _read32_fast(kv, resolved + start + 32, raw_b, sync.m_dq_rec1, disable_cache, tla.Int32(1), False)


# ---------------------------------------------------------------------------
# Fast 2-group interleaved no-holes FP32-scale KV dequantizer & packer
# ---------------------------------------------------------------------------
@tla.jit
def _pack_records_no_holes(raw, out):
    rows = _MODE2_GATHER_ROWS
    pitch = rows + 1
    tag = tla.arch.RowMajor
    fp8 = _matrix_tensor(tla.recast_ptr(raw, dtype=tla.UInt16), rows, HEAD_DIM // 2, _MODE2_UB_RECORD_BYTES // 2, 1, tag)
    scales = _matrix_tensor(tla.recast_ptr(raw + _MODE2_SCALE_OFFSET, dtype=tla.Float32), rows, 4, _MODE2_UB_RECORD_BYTES // 4, 1, tag)
    rope = _matrix_tensor(tla.recast_ptr(raw + HEAD_DIM, dtype=tla.BFloat16), rows, ROPE_DIM, _MODE2_UB_RECORD_BYTES // 2, 1, tag)
    out_tile = _matrix_tensor(tla.recast_ptr(out, dtype=tla.BFloat16), rows, _MODE2_QUERY_DIM * pitch, 16, 1, tag)
    with tla.vec.func(mode="simd"):
        fp8_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float8E4M3FN)
        bf16_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.BFloat16)
        f32_mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        rope_mask, _ = tla.update_mask(ROPE_DIM, dtype=tla.BFloat16)
        brc32 = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
        block_store = tla.params.BlockStoreParams(block_stride=pitch)
        expand0 = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.UNKNOWN, round_mode=tla.params.RoundMode.CAST_NONE,
        )
        expand1 = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ONE, sat_mode=tla.params.SatMode.UNKNOWN, round_mode=tla.params.RoundMode.CAST_NONE,
        )
        narrow0 = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.NOSAT, round_mode=tla.params.RoundMode.CAST_RINT,
        )
        narrow1 = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ONE, sat_mode=tla.params.SatMode.NOSAT, round_mode=tla.params.RoundMode.CAST_RINT,
        )
        for row in tla.range(rows):
            for gp in static_range(2):
                g0 = gp * 2
                g1 = g0 + 1
                s0 = _matrix_tile(scales, row, g0, 1, 1).load(params=brc32)
                s1 = _matrix_tile(scales, row, g1, 1, 1).load(params=brc32)
                v0 = _matrix_tile(fp8, row, (g0 * _MODE2_FP8_GROUP) // 2, 1, 64).load(params=unpack).bitcast(tla.Float8E4M3FN)
                v1 = _matrix_tile(fp8, row, (g1 * _MODE2_FP8_GROUP) // 2, 1, 64).load(params=unpack).bitcast(tla.Float8E4M3FN)
                lo0 = v0.to(tla.Float32, expand0, mask=fp8_mask)
                hi0 = v0.to(tla.Float32, expand1, mask=fp8_mask)
                lo1 = v1.to(tla.Float32, expand0, mask=fp8_mask)
                hi1 = v1.to(tla.Float32, expand1, mask=fp8_mask)
                e0 = tla.mul(lo0, s0).to(tla.BFloat16, narrow0, mask=f32_mask)
                o0 = tla.mul(hi0, s0).to(tla.BFloat16, narrow1, mask=f32_mask)
                e1 = tla.mul(lo1, s1).to(tla.BFloat16, narrow0, mask=f32_mask)
                o1 = tla.mul(hi1, s1).to(tla.BFloat16, narrow1, mask=f32_mask)
                p0 = tla.bitwise_or(e0.bitcast(tla.UInt16), o0.bitcast(tla.UInt16)).bitcast(tla.BFloat16)
                p1 = tla.bitwise_or(e1.bitcast(tla.UInt16), o1.bitcast(tla.UInt16)).bitcast(tla.BFloat16)
                _matrix_tile(out_tile, row, g0 * _MODE2_FP8_GROUP * pitch, 1, _MODE2_FP8_GROUP).store(p0, params=block_store, mask=bf16_mask)
                _matrix_tile(out_tile, row, g1 * _MODE2_FP8_GROUP * pitch, 1, _MODE2_FP8_GROUP).store(p1, params=block_store, mask=bf16_mask)
            rope_data = _matrix_tile(rope, row, 0, 1, ROPE_DIM).load()
            out_rope = _matrix_tile(out_tile, row, HEAD_DIM * pitch, 1, ROPE_DIM)
            out_rope.store(rope_data, params=block_store, mask=rope_mask)


@tla.jit
def _vec_init_fast(bufs, rows: tla.Constexpr[int]):
    """2-instruction vector init of slot-1 running max/sum (replaces 48-iter scalar loop; leaves ub_sink intact)."""
    with tla.vector():
        ub_max = _max(bufs, rows, 1)
        ub_sum = _sum(bufs, rows, 1)
        with tla.vec.func(mode="simd"):
            active, _ = tla.update_mask(rows, dtype=tla.Float32)
            ub_max.store(tla.full(-3.40282347e38, dtype=tla.Float32), mask=active)
            ub_sum.store(tla.full(0.0, dtype=tla.Float32), mask=active)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _pack_chunk_fast_no_holes(
    sync, bufs, kv, next_desc, dst, rope, next_holes, start,
    another, disable_cache: tla.Constexpr[bool], rope_free, is_sorted: tla.Constexpr[bool], chunk: tla.Constexpr[int],
):
    """Zero-holes Pack chunk (interleaved hot path, supports next_holes=0 or 1 so tile 14 never drops out of interleaving!)."""
    rows = _MODE2_GATHER_ROWS
    raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
    raw_b = tla.recast_ptr(bufs.ub_otmp_full + 6144, dtype=tla.UInt8)
    lock = sync.m_dq_rec0 if chunk < 2 else sync.m_dq_rec1
    raw_bank = raw_a if chunk < 2 else raw_b
    raw = raw_bank + (chunk % 2) * rows * _MODE2_UB_RECORD_BYTES
    pack_lock = sync.m_dq_out0 if chunk % 2 == 0 else sync.m_o16
    packed = tla.recast_ptr(bufs.ub_kv1 if chunk % 2 == 0 else bufs.ub_o16, dtype=tla.UInt16)
    row = start + chunk * rows
    lock.lock(pipe=tla.arch.VECTOR)
    pack_lock.lock(pipe=tla.arch.VECTOR)
    _pack_records_no_holes(raw, packed)
    pack_lock.unlock(pipe=tla.arch.VECTOR)
    lock.unlock(pipe=tla.arch.VECTOR)
    if tla.const_expr(chunk % 2 == 1):
        if another:
            _read32_fast(kv, next_desc + start + (chunk // 2) * 32, raw_bank, lock, disable_cache, next_holes, is_sorted)
    pack_lock.lock(pipe=tla.arch.MTE3)
    if tla.const_expr(chunk == 0):
        _wait_both_aiv(sync.kv_l1_free, tla.arch.MTE3)
        _wait_both_aiv(rope_free, tla.arch.MTE3)
    _single_query_insert_nz(dst + row * 16, packed, rows, 128, 17, 512)
    _single_query_insert_nz(rope + row * 16, packed + 512 * 17, rows, 128, 17, 64)
    pack_lock.unlock(pipe=tla.arch.MTE3)


@tla.jit
def _pack_chunk_holes(
    sync, bufs, kv, next_desc, weights, dst, rope, next_holes, start,
    another, disable_cache: tla.Constexpr[bool], rope_free, is_sorted: tla.Constexpr[bool], chunk: tla.Constexpr[int],
):
    """Holes-present Pack chunk (no dead no-holes code)."""
    rows = _MODE2_GATHER_ROWS
    raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
    raw_b = tla.recast_ptr(bufs.ub_otmp_full + 6144, dtype=tla.UInt8)
    lock = sync.m_dq_rec0 if chunk < 2 else sync.m_dq_rec1
    raw_bank = raw_a if chunk < 2 else raw_b
    raw = raw_bank + (chunk % 2) * rows * _MODE2_UB_RECORD_BYTES
    pack_lock = sync.m_dq_out0 if chunk % 2 == 0 else sync.m_o16
    packed = tla.recast_ptr(bufs.ub_kv1 if chunk % 2 == 0 else bufs.ub_o16, dtype=tla.UInt16)
    row = start + chunk * rows
    lock.lock(pipe=tla.arch.VECTOR)
    pack_lock.lock(pipe=tla.arch.VECTOR)
    _mode2_pack_records(raw, packed, weights + row, True, descriptor_mask=False)
    pack_lock.unlock(pipe=tla.arch.VECTOR)
    lock.unlock(pipe=tla.arch.VECTOR)
    if tla.const_expr(chunk % 2 == 1):
        if another:
            lock.lock(pipe=tla.arch.MTE2)
            _gather32_safe(raw_bank, kv.ptr, next_desc + start + (chunk // 2) * 32, disable_cache)
            lock.unlock(pipe=tla.arch.MTE2)
    pack_lock.lock(pipe=tla.arch.MTE3)
    if tla.const_expr(chunk == 0):
        _wait_both_aiv(sync.kv_l1_free, tla.arch.MTE3)
        _wait_both_aiv(rope_free, tla.arch.MTE3)
    _single_query_insert_nz(dst + row * 16, packed, rows, 128, 17, 512)
    _single_query_insert_nz(rope + row * 16, packed + 512 * 17, rows, 128, 17, 64)
    pack_lock.unlock(pipe=tla.arch.MTE3)


@tla.jit
def _pack_tile_full_vec(
    sync, bufs, kv, cur_desc, next_desc, weights, slot, another, disable_cache: tla.Constexpr[bool], rope_ptr, rope_free,
    is_sorted: tla.Constexpr[bool], can_prefetch: tla.Constexpr[bool] = True,
):
    rows = _MODE2_GATHER_ROWS
    cur_holes = _tile_has_holes(cur_desc, is_sorted)
    next_holes = _tile_has_holes(next_desc, is_sorted) if another else tla.Int32(0)
    if cur_holes != 0:
        _mode2_tile_weights(cur_desc, weights)
    start = tla.arch.sub_block_idx() * 64
    dst = tla.recast_ptr(_k_slot_ptr(bufs, slot, 512), dtype=tla.UInt16)
    rope = tla.recast_ptr(rope_ptr, dtype=tla.UInt16)
    raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
    raw_b = tla.recast_ptr(bufs.ub_otmp_full + 6144, dtype=tla.UInt8)
    packed0 = tla.recast_ptr(bufs.ub_kv1, dtype=tla.UInt16)
    packed1 = tla.recast_ptr(bufs.ub_o16, dtype=tla.UInt16)
    m_rec0 = sync.m_dq_rec0
    m_rec1 = sync.m_dq_rec1
    m_out0 = sync.m_dq_out0
    m_out1 = sync.m_o16
    kv_l1_free = sync.kv_l1_free
    for half in tla.range(2):
        # Compact 2-iteration loop keeps full ub_kv1/ub_o16 double buffering while halving .text size!
        is_first = half == 0
        raw_bank = raw_a if is_first else raw_b
        row0 = start + half * 32
        row1 = row0 + 16
        if is_first:
            m_rec0.lock(pipe=tla.arch.VECTOR)
        else:
            m_rec1.lock(pipe=tla.arch.VECTOR)
        m_out0.lock(pipe=tla.arch.VECTOR)
        if cur_holes != 0:
            _mode2_pack_records(raw_bank, packed0, weights + row0, True, descriptor_mask=False)
        else:
            _pack_records_no_holes(raw_bank, packed0)
        m_out0.unlock(pipe=tla.arch.VECTOR)
        if is_first:
            m_rec0.unlock(pipe=tla.arch.VECTOR)
        else:
            m_rec1.unlock(pipe=tla.arch.VECTOR)
        m_out0.lock(pipe=tla.arch.MTE3)
        if is_first:
            _wait_both_aiv(kv_l1_free, tla.arch.MTE3)
            _wait_both_aiv(rope_free, tla.arch.MTE3)
        _single_query_insert_nz(dst + row0 * 16, packed0, rows, 128, 17, 512)
        _single_query_insert_nz(rope + row0 * 16, packed0 + 512 * 17, rows, 128, 17, 64)
        m_out0.unlock(pipe=tla.arch.MTE3)

        if is_first:
            m_rec0.lock(pipe=tla.arch.VECTOR)
        else:
            m_rec1.lock(pipe=tla.arch.VECTOR)
        m_out1.lock(pipe=tla.arch.VECTOR)
        if cur_holes != 0:
            _mode2_pack_records(raw_bank + rows * _MODE2_UB_RECORD_BYTES, packed1, weights + row1, True, descriptor_mask=False)
        else:
            _pack_records_no_holes(raw_bank + rows * _MODE2_UB_RECORD_BYTES, packed1)
        m_out1.unlock(pipe=tla.arch.VECTOR)
        if is_first:
            m_rec0.unlock(pipe=tla.arch.VECTOR)
            if tla.const_expr(can_prefetch):
                if another:
                    _read32_fast(kv, next_desc + start, raw_a, m_rec0, disable_cache, next_holes, is_sorted)
        else:
            m_rec1.unlock(pipe=tla.arch.VECTOR)
            if tla.const_expr(can_prefetch):
                if another:
                    _read32_fast(kv, next_desc + start + 32, raw_b, m_rec1, disable_cache, next_holes, is_sorted)
        m_out1.lock(pipe=tla.arch.MTE3)
        _single_query_insert_nz(dst + row1 * 16, packed1, rows, 128, 17, 512)
        _single_query_insert_nz(rope + row1 * 16, packed1 + 512 * 17, rows, 128, 17, 64)
        m_out1.unlock(pipe=tla.arch.MTE3)
    _set_both_aiv(sync.kv_stage_ready, tla.arch.MTE3)


@tla.jit
def _pack_tile_full(
    sync, bufs, kv, cur_desc, next_desc, weights, slot, another, disable_cache: tla.Constexpr[bool], rope_ptr, rope_free,
    is_sorted: tla.Constexpr[bool],
):
    with tla.vector():
        _pack_tile_full_vec(
            sync, bufs, kv, cur_desc, next_desc, weights, slot, another, disable_cache, rope_ptr, rope_free, is_sorted
        )


# ---------------------------------------------------------------------------
# Zero-Spill 1-Row In-Vector Single-Pass Online Softmax with Batched Vector Decay
# ---------------------------------------------------------------------------
@tla.jit
def _single_pass_softmax_impl(
    scores_ptr, probs_ptr, max_read_ptr, sum_read_ptr, max_write_ptr, sum_write_ptr, decay_ptr,
    weights_ptr, scale, rows: tla.Constexpr[int], has_holes: tla.Constexpr[bool],
):
    scores = _matrix_tensor(scores_ptr, rows, KV_BLOCK, KV_BLOCK, 1, tla.arch.RowMajor)
    packed = _matrix_tensor(probs_ptr, rows, rows * KV_BLOCK, 16, 1, tla.arch.RowMajor)
    max_read = _vector_tensor(max_read_ptr, rows, 1)
    sum_read = _vector_tensor(sum_read_ptr, rows, 1)
    max_write = _vector_tensor(max_write_ptr, rows, 1)
    sum_write = _vector_tensor(sum_write_ptr, rows, 1)
    decay = _vector_tensor(decay_ptr, rows, 1)
    if tla.const_expr(has_holes):
        weights = _vector_tensor(weights_ptr, KV_BLOCK, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        if tla.const_expr(has_holes):
            weight0 = _vector_view(weights, 0, VL).load()
            weight1 = _vector_view(weights, 1, VL).load()
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        bf16_cast = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.SAT, round_mode=tla.params.RoundMode.CAST_RINT,
        )
        block_store = tla.params.BlockStoreParams(block_stride=rows)
        stat_store = tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE)
        max_out = _vector_view(max_write, 0, 1)
        sum_out = _vector_view(sum_write, 0, 1)
        for row in tla.range(rows):
            prev_m = _vector_view(max_read, row, 1).load(params=brc)
            if tla.const_expr(has_holes):
                l0 = tla.add(tla.mul(_matrix_tile(scores, row, 0, 1, VL).load(), scale), weight0)
                l1 = tla.add(tla.mul(_matrix_tile(scores, row, VL, 1, VL).load(), scale), weight1)
            else:
                l0 = tla.mul(_matrix_tile(scores, row, 0, 1, VL).load(), scale)
                l1 = tla.mul(_matrix_tile(scores, row, VL, 1, VL).load(), scale)
            row_max = tla.max(l0, l1).reduce(tla.ReductionOp.MAX, mask=full)
            max_out = max_out.store(row_max, params=stat_store)
            m_brc = tla.full(row_max, dtype=tla.Float32)
            peak = tla.max(prev_m, m_brc)
            a = tla.exp(tla.sub(l0, peak))
            b = tla.exp(tla.sub(l1, peak))
            total = (a + b).reduce(tla.ReductionOp.ADD, mask=full)
            sum_out = sum_out.store(total, params=stat_store)
            lo = a.to(tla.BFloat16, bf16_cast, mask=full)
            hi = b.to(tla.BFloat16, bf16_cast, mask=full)
            probabilities, _ = tla.deinterleave(lo, hi)
            _matrix_tile(packed, row, 0, 1, KV_BLOCK).store(probabilities, params=block_store)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        previous = max_read.load()
        peak_v = tla.max(max_write.load(), previous, mask=active)
        ratio = tla.exp(tla.sub(previous, peak_v, mask=active), mask=active)
        max_write.store(peak_v, mask=active)
        decay.store(ratio, mask=active)
        sum_write.store(tla.add(sum_write.load(), tla.mul(sum_read.load(), ratio, mask=active), mask=active), mask=active)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _publish_prob_fast(
    sync, bufs, desc_ptr, weights_sm, scale, slot, last: tla.Constexpr[bool],
    is_sorted: tla.Constexpr[bool], m: tla.Constexpr[int],
    is_tail=0, has_tail_split_k: tla.Constexpr[bool] = False,
):
    rows = m // 2
    with tla.vector():
        has_holes = _tile_has_holes(desc_ptr, is_sorted)
        peak = _max(bufs, rows, slot).ptr
        total = _sum(bufs, rows, slot).ptr
        prob = _ub_p(bufs, rows)
        _wait_both_aiv(sync.s_ready, tla.arch.VECTOR)
        sync.m_p.lock(pipe=tla.arch.VECTOR)
        if has_holes != 0:
            _mode2_tile_weights(desc_ptr, weights_sm)
            _single_pass_softmax_impl(
                bufs.ub_s, prob.ptr, _max(bufs, rows, 1 - slot).ptr, _sum(bufs, rows, 1 - slot).ptr,
                peak, total, _dm(bufs, rows, slot).ptr, weights_sm, scale, rows, True,
            )
        else:
            _single_pass_softmax_impl(
                bufs.ub_s, prob.ptr, _max(bufs, rows, 1 - slot).ptr, _sum(bufs, rows, 1 - slot).ptr,
                peak, total, _dm(bufs, rows, slot).ptr, weights_sm, scale, rows, False,
            )
        if tla.const_expr(last):
            if tla.const_expr(has_tail_split_k):
                if is_tail == 0:
                    _mode2_guard_empty_rows(total, peak, True, rows)
            else:
                _mode2_guard_empty_rows(total, peak, True, rows)
        _set_both_aiv(sync.s_free, tla.arch.VECTOR)
        sync.m_p.unlock(pipe=tla.arch.VECTOR)
        sync.m_p.lock(pipe=tla.arch.MTE3)
        _wait_both_aiv(sync.p_free, tla.arch.MTE3)
        p_l1 = l1_p_tensor(bufs.l1_p, tla.BFloat16, m)
        tla.copy(_matrix_view(p_l1, tla.arch.sub_block_idx(), 0, rows, KV_BLOCK), prob)
        sync.m_p.unlock(pipe=tla.arch.MTE3)
        _set_both_aiv(sync.p_ready, tla.arch.MTE3)


@tla.jit
def _pv_accum_seg_rt(previous, current, decay, segment, rows: tla.Constexpr[int]):
    """Compact 1-row FP32 accumulation writing in-place to contiguous pv_scratch (stride 128)."""
    column = segment * 128
    tag = tla.arch.RowMajor
    prev_tile = _matrix_tensor(previous + column, rows, 128, HEAD_DIM, 1, tag)
    curr_tile = _matrix_tensor(current, rows, 128, 128, 1, tag)
    decay_tile = _vector_tensor(decay, rows, 1)
    with tla.vec.func(mode="simd"):
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        for r in tla.range(rows):
            f0 = _vector_view(decay_tile, r, 1).load(params=brc)
            c0 = _matrix_tile(curr_tile, r, 0, 1, VL).load()
            c1 = _matrix_tile(curr_tile, r, VL, 1, VL).load()
            p0 = _matrix_tile(prev_tile, r, 0, 1, VL).load()
            p1 = _matrix_tile(prev_tile, r, VL, 1, VL).load()
            _matrix_tile(curr_tile, r, 0, 1, VL).store(tla.add(c0, tla.mul(p0, f0)))
            _matrix_tile(curr_tile, r, VL, 1, VL).store(tla.add(c1, tla.mul(p1, f0)))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _pv_accum_fast(previous, current, decay, segment: tla.Constexpr[int], rows: tla.Constexpr[int]):
    column = segment * 128
    tag = tla.arch.RowMajor
    prev_tile = _matrix_tensor(previous + column, rows, 128, HEAD_DIM, 1, tag)
    curr_tile = _matrix_tensor(current, rows, 128, 128, 1, tag)
    decay_tile = _vector_tensor(decay, rows, 1)
    with tla.vec.func(mode="simd"):
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        for pair in tla.range(rows // 2):
            r0 = pair * 2
            r1 = r0 + 1
            f0 = _vector_view(decay_tile, r0, 1).load(params=brc)
            f1 = _vector_view(decay_tile, r1, 1).load(params=brc)
            c00 = _matrix_tile(curr_tile, r0, 0, 1, VL).load()
            c01 = _matrix_tile(curr_tile, r0, VL, 1, VL).load()
            p00 = _matrix_tile(prev_tile, r0, 0, 1, VL).load()
            p01 = _matrix_tile(prev_tile, r0, VL, 1, VL).load()
            c10 = _matrix_tile(curr_tile, r1, 0, 1, VL).load()
            c11 = _matrix_tile(curr_tile, r1, VL, 1, VL).load()
            p10 = _matrix_tile(prev_tile, r1, 0, 1, VL).load()
            p11 = _matrix_tile(prev_tile, r1, VL, 1, VL).load()
            m00 = tla.mul(p00, f0)
            m01 = tla.mul(p01, f0)
            m10 = tla.mul(p10, f1)
            m11 = tla.mul(p11, f1)
            _matrix_tile(prev_tile, r0, 0, 1, VL).store(tla.add(c00, m00))
            _matrix_tile(prev_tile, r0, VL, 1, VL).store(tla.add(c01, m01))
            _matrix_tile(prev_tile, r1, 0, 1, VL).store(tla.add(c10, m10))
            _matrix_tile(prev_tile, r1, VL, 1, VL).store(tla.add(c11, m11))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _accum_one_seg(sync, bufs, stats_slot, first, seg: tla.Constexpr[int], rows: tla.Constexpr[int]):
    even = seg % 2 == 0
    pv_scratch = bufs.ub_otmp_full if tla.const_expr(even) else bufs.ub_s
    _wait_both_aiv(sync.o_ready, tla.arch.VECTOR)
    if not first:
        _pv_accum_fast(bufs.ub_o, pv_scratch, _dm(bufs, rows, stats_slot).ptr, seg, rows)
        if tla.const_expr(even):
            _set_both_aiv(sync.o_free, tla.arch.VECTOR)
        else:
            _set_both_aiv(sync.s_free, tla.arch.VECTOR)


# ---------------------------------------------------------------------------
# Cube stages (parameterized by m = 96 or 48)
# ---------------------------------------------------------------------------
@tla.jit
def _load_probabilities_inline(sync, bufs, prob, prob_free, q_tmp_free1, m: tla.Constexpr[int]):
    tla.wait_flag(prob_free)
    tla.wait_flag(q_tmp_free1)
    _wait_both_aiv(sync.p_ready, tla.arch.MTE1)
    p = tla.make_tensor(bufs.l1_p, tla.make_layout_with_tag((m, 128), tla.BFloat16, tla.arch.zN))
    tla.copy(prob, p)
    _set_both_aiv(sync.p_free, tla.arch.MTE1)


@tla.jit
def _load_probabilities(sync, bufs, prob, prob_free, q_tmp_free1, m: tla.Constexpr[int]):
    with tla.cube():
        _load_probabilities_inline(sync, bufs, prob, prob_free, q_tmp_free1, m)


@tla.jit
def _query_key(
    sync, bufs, query, first_q, rope_q, tmp_q0, tmp_q1, prob,
    slot, rope_slot, l0b_even, l0b_odd, score,
    prob_free, q_tmp_free1, rope_free, preload_prob, m: tla.Constexpr[int],
):
    with tla.cube():
        dt = tla.BFloat16
        tla.wait_flag(sync.s_fix_done)
        k0 = tla.make_tensor(bufs.l1_k + (slot * 512) * 128, tla.make_layout_with_tag((128, 128), dt, tla.arch.nZ))
        key0 = tla.make_tensor_like(l0b_even, k0)
        tla.wait_flag(sync.ab_free0)
        _wait_both_aiv(sync.kv_stage_ready, tla.arch.MTE1)
        tla.copy(key0, k0)
        _signal_pipe(sync.ab_ready0)
        tla.mmad(score, first_q, key0, init_c=True)
        tla.set_flag(sync.ab_free0)

        for sub in static_range(6):
            offset = 128 + sub * 64
            use_slot0 = sub % 2 == 0
            b_free = sync.ab_free1 if use_slot0 else sync.ab_free0
            b_ready = sync.ab_ready1 if use_slot0 else sync.ab_ready0
            l0b_ptr = l0b_odd if use_slot0 else l0b_even
            a_free = prob_free if use_slot0 else q_tmp_free1
            a_ptr = tmp_q0 if use_slot0 else tmp_q1
            k = tla.make_tensor(
                bufs.l1_k + (slot * 512 + offset) * 128, tla.make_layout_with_tag((64, 128), dt, tla.arch.nZ)
            )
            key = tla.make_tensor_like(l0b_ptr, k)
            a = tla.make_tensor(a_ptr, tla.make_layout_with_tag((m, 64), dt, tla.arch.zN))
            tla.wait_flag(b_free)
            tla.copy(key, k)
            tla.wait_flag(a_free)
            tla.copy(a, _matrix_tile(query, 0, offset - 128, m, 64))
            _signal_pipe(b_ready)
            tla.mmad(score, a, key, init_c=False)
            tla.set_flag(b_free)
            tla.set_flag(a_free)

        kr = tla.make_tensor(bufs.l1_rope + rope_slot * 64 * 128, tla.make_layout_with_tag((64, 128), dt, tla.arch.nZ))
        keyr = tla.make_tensor_like(l0b_odd, kr)
        tla.wait_flag(sync.ab_free1)
        tla.copy(keyr, kr)
        _set_both_aiv(rope_free, tla.arch.MTE1)
        _signal_pipe(sync.ab_ready1)
        tla.mmad(score, rope_q, keyr, init_c=False)
        tla.set_flag(sync.ab_free1)
        if preload_prob:
            _load_probabilities_inline(sync, bufs, prob, prob_free, q_tmp_free1, m)

        _signal_pipe(sync.s_mm_ready)
        _wait_both_aiv(sync.s_free, tla.arch.FIX)
        dst = _matrix_tensor(bufs.ub_s, m, 128, 128, 1, tla.arch.RowMajor)
        tla.copy(dst, score, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
        tla.set_flag(sync.s_fix_done)
        _set_both_aiv(sync.s_ready, tla.arch.FIX)


@tla.jit
def _pv_mid_cube(
    sync, bufs, pv_slot, prob, l0b_even, l0b_odd, output, first, prob_free, q_tmp_free1, m: tla.Constexpr[int],
):
    with tla.cube():
        tla.wait_flag(sync.o_fix_done0)
        for segment in static_range(4):
            even = segment % 2 == 0
            pv_scratch = bufs.ub_otmp_full if tla.const_expr(even) else bufs.ub_s
            free = sync.ab_free0 if even else sync.ab_free1
            ready = sync.ab_ready0 if even else sync.ab_ready1
            v = tla.make_tensor(
                bufs.l1_k + (pv_slot * 512 + segment * 128) * 128,
                tla.make_layout_with_tag((128, 128), tla.BFloat16, tla.arch.zN),
            )
            value = tla.make_tensor_like(l0b_even if even else l0b_odd, v)
            acc = tla.make_tensor(
                output + segment * m * 128, tla.make_layout_with_tag((m, 128), tla.Float32, tla.arch.L0Clayout)
            )
            tla.wait_flag(free)
            tla.copy(value, v)
            if tla.const_expr(segment == 3):
                _set_both_aiv(sync.kv_l1_free, tla.arch.MTE1)
            _signal_pipe(ready)
            tla.mmad(acc, prob, value, init_c=True)
            tla.set_flag(free)
            if tla.const_expr(segment == 3):
                tla.set_flag(prob_free)
                tla.set_flag(q_tmp_free1)
            _signal_pipe(sync.o_mm_ready0)
            params = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
            if first:
                tla.copy(_matrix_tensor(bufs.ub_o + segment * 128, m, 128, 512, 1, tla.arch.RowMajor), acc, params)
            else:
                if tla.const_expr(even):
                    _wait_both_aiv(sync.o_free, tla.arch.FIX)
                else:
                    _wait_both_aiv(sync.s_free, tla.arch.FIX)
                tla.copy(_matrix_tensor(pv_scratch, m, 128, 128, 1, tla.arch.RowMajor), acc, params)
            if tla.const_expr(segment == 3):
                tla.set_flag(sync.o_fix_done0)
            _set_both_aiv(sync.o_ready, tla.arch.FIX)


@tla.jit
def _interleaved_pack_and_accum_vec(
    sync, bufs, kv, cur_pack_desc, next_pack_desc, weights,
    pack_slot, stats_slot, first, do_pack, another_after_pack, disable_cache: tla.Constexpr[bool], rope_ptr, rope_free,
    is_sorted: tla.Constexpr[bool], m: tla.Constexpr[int],
):
    rows = m // 2
    with tla.vector():
        if do_pack:
            cur_holes = _tile_has_holes(cur_pack_desc, is_sorted)
            next_holes = _tile_has_holes(next_pack_desc, is_sorted) if another_after_pack else tla.Int32(0)
            start = tla.arch.sub_block_idx() * 64
            dst = tla.recast_ptr(_k_slot_ptr(bufs, pack_slot, 512), dtype=tla.UInt16)
            rope = tla.recast_ptr(rope_ptr, dtype=tla.UInt16)
            if cur_holes == 0:
                _pack_chunk_fast_no_holes(sync, bufs, kv, next_pack_desc, dst, rope, next_holes, start, another_after_pack, disable_cache, rope_free, is_sorted, 0)
                _accum_one_seg(sync, bufs, stats_slot, first, 0, rows)
                _accum_one_seg(sync, bufs, stats_slot, first, 1, rows)
                _pack_chunk_fast_no_holes(sync, bufs, kv, next_pack_desc, dst, rope, next_holes, start, another_after_pack, disable_cache, rope_free, is_sorted, 1)
                _accum_one_seg(sync, bufs, stats_slot, first, 2, rows)
                _pack_chunk_fast_no_holes(sync, bufs, kv, next_pack_desc, dst, rope, next_holes, start, another_after_pack, disable_cache, rope_free, is_sorted, 2)
                _accum_one_seg(sync, bufs, stats_slot, first, 3, rows)
                _pack_chunk_fast_no_holes(sync, bufs, kv, next_pack_desc, dst, rope, next_holes, start, another_after_pack, disable_cache, rope_free, is_sorted, 3)
                _set_both_aiv(sync.kv_stage_ready, tla.arch.MTE3)
            else:
                _mode2_tile_weights(cur_pack_desc, weights)
                _pack_chunk_holes(sync, bufs, kv, next_pack_desc, weights, dst, rope, next_holes, start, another_after_pack, disable_cache, rope_free, is_sorted, 0)
                _accum_one_seg(sync, bufs, stats_slot, first, 0, rows)
                _accum_one_seg(sync, bufs, stats_slot, first, 1, rows)
                _pack_chunk_holes(sync, bufs, kv, next_pack_desc, weights, dst, rope, next_holes, start, another_after_pack, disable_cache, rope_free, is_sorted, 1)
                _accum_one_seg(sync, bufs, stats_slot, first, 2, rows)
                _pack_chunk_holes(sync, bufs, kv, next_pack_desc, weights, dst, rope, next_holes, start, another_after_pack, disable_cache, rope_free, is_sorted, 2)
                _accum_one_seg(sync, bufs, stats_slot, first, 3, rows)
                _pack_chunk_holes(sync, bufs, kv, next_pack_desc, weights, dst, rope, next_holes, start, another_after_pack, disable_cache, rope_free, is_sorted, 3)
                _set_both_aiv(sync.kv_stage_ready, tla.arch.MTE3)
        else:
            for seg in static_range(4):
                _accum_one_seg(sync, bufs, stats_slot, first, seg, rows)


@tla.jit
def _epilogue_accum_and_prefetch_next_vec(
    sync, bufs, kv, ids, table, offsets, lengths, caps, resolved,
    stats_slot, first, do_prefetch_next, next_token, next_start_tile, next_tiles_in, next_lcnt_in, next_is_tail,
    batch, span, pages, disable_cache: tla.Constexpr[bool],
    table_width: tla.Constexpr[int], index_width: tla.Constexpr[int],
    has_caps: tla.Constexpr[bool], causal: tla.Constexpr[bool],
    pre_resolved: tla.Constexpr[bool], m: tla.Constexpr[int],
):
    rows = m // 2
    with tla.vector():
        if tla.const_expr(pre_resolved or table_width <= 4096):
            if do_prefetch_next:
                raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
                raw_b = tla.recast_ptr(bufs.ub_otmp_full + 6144, dtype=tla.UInt8)
                start = tla.arch.sub_block_idx() * 64
                next_first = next_token * index_width + next_start_tile * 128
                next_tiles = next_tiles_in
                next_width = next_tiles * KV_BLOCK
                next_layout = _vector_layout(next_width, 1)
                if tla.const_expr(pre_resolved):
                    next_shift = (next_token % next_tiles) if next_is_tail == 0 else tla.Int32(0)

                    _accum_one_seg(sync, bufs, stats_slot, first, 0, rows)
                    _signal_pipe(sync.phy_s2v)
                    _signal_pipe(sync.bc_v2m)
                    tla.copy(
                        tla.make_tensor(tla.recast_ptr(resolved, dtype=tla.Int32), next_layout),
                        tla.make_tensor(ids.ptr + next_first, next_layout),
                    )
                    _accum_one_seg(sync, bufs, stats_slot, first, 1, rows)
                    _signal_pipe(sync.phy_m2v)
                    _signal_pipe(sync.phy_vs)
                    h_flag = _tile_has_holes(resolved + next_shift * 128, True)
                    _read32_fast(kv, resolved + next_shift * 128 + start, raw_a, sync.m_dq_rec0, disable_cache, h_flag, True)
                    _read32_fast(kv, resolved + next_shift * 128 + start + 32, raw_b, sync.m_dq_rec1, disable_cache, h_flag, True)
                    _accum_one_seg(sync, bufs, stats_slot, first, 2, rows)
                    _accum_one_seg(sync, bufs, stats_slot, first, 3, rows)
                else:
                    next_count = next_lcnt_in
                    next_seq, next_visible = _mode2_query_bounds(
                        next_token, offsets, lengths, batch, span, table_width, causal, True
                    )
                    tbl_layout = _vector_layout(table_width, 1)
                    lookup_next = tla.recast_ptr(bufs.ub_kv1, dtype=tla.Int32)
                    if tla.const_expr(table_width <= 2048):
                        ids_next = lookup_next + 2048
                        hole_flag0 = lookup_next + 4096
                        hole_flag1 = lookup_next + 4096 + VL
                    else:
                        ids_next = tla.recast_ptr(bufs.ub_o16, dtype=tla.Int32)
                        hole_flag0 = ids_next + 2048
                        hole_flag1 = ids_next + 2048 + VL

                    _accum_one_seg(sync, bufs, stats_slot, first, 0, rows)
                    _signal_pipe(sync.bc_m3m2)
                    _signal_pipe(sync.bc_v2m)
                    tla.copy(
                        tla.make_tensor(lookup_next, tbl_layout),
                        tla.make_tensor(table.ptr + next_seq * table_width, tbl_layout),
                    )
                    tla.copy(
                        tla.make_tensor(ids_next, next_layout),
                        tla.make_tensor(ids.ptr + next_first, next_layout),
                    )
                    _accum_one_seg(sync, bufs, stats_slot, first, 1, rows)
                    _signal_pipe(sync.phy_m2v)
                    t0_count = (next_count if next_count < 128 else tla.Int32(128)) if tla.const_expr(has_caps) else None
                    _mode2_resolve_records(
                        ids_next, lookup_next, resolved, None, t0_count, next_visible, pages, 128, False, hole_flag0
                    )
                    _signal_pipe(sync.phy_vs)
                    status0 = _vector_tensor(hole_flag0, VL, 1)
                    t0_ok = (status0[0] == 0) and (next_count >= 128 if tla.const_expr(has_caps) else True)
                    if t0_ok:
                        _read32_fast(kv, resolved + start, raw_a, sync.m_dq_rec0, disable_cache, tla.Int32(0), False, True)
                        _read32_fast(kv, resolved + start + 32, raw_b, sync.m_dq_rec1, disable_cache, tla.Int32(0), False, True)
                    _accum_one_seg(sync, bufs, stats_slot, first, 2, rows)
                    if next_width > 128:
                        rem_count = (next_count - 128 if next_count > 128 else tla.Int32(0)) if tla.const_expr(has_caps) else None
                        _mode2_resolve_records(
                            ids_next + 128, lookup_next, resolved + 128, None,
                            rem_count, next_visible, pages, next_width - 128, False, hole_flag1,
                        )
                        _signal_pipe(sync.phy_vs)
                    if t0_ok:
                        if next_width > 128:
                            status1 = _vector_tensor(hole_flag1, VL, 1)
                            if status1[0] != 0:
                                _compact_resolved(resolved, tla.Int32(128), next_width)
                        _signal_pipe(sync.phy_s2v)
                    else:
                        _compact_resolved(resolved, tla.Int32(0), next_width)
                        _signal_pipe(sync.phy_s2v)
                        _read32_fast(kv, resolved + start, raw_a, sync.m_dq_rec0, disable_cache, tla.Int32(1), False)
                        _read32_fast(kv, resolved + start + 32, raw_b, sync.m_dq_rec1, disable_cache, tla.Int32(1), False)
                    _accum_one_seg(sync, bufs, stats_slot, first, 3, rows)
            else:
                for seg in static_range(4):
                    _accum_one_seg(sync, bufs, stats_slot, first, seg, rows)
        else:
            for seg in static_range(4):
                _accum_one_seg(sync, bufs, stats_slot, first, seg, rows)


@tla.jit
def _finish_values_fast(
    previous, current, output, decay, sums, scratch, segment,
    add_previous: tla.Constexpr[bool], rows: tla.Constexpr[int],
):
    """Fast 256B-wide final PV normalize+cast (1 compact copy for runtime tla.range(4))."""
    column = segment * 128
    tag = tla.arch.RowMajor
    prev_tile = _matrix_tensor(previous + column, rows, 128, HEAD_DIM, 1, tag)
    if tla.const_expr(add_previous):
        val_tile = _matrix_tensor(current, rows, 128, 128, 1, tag)
    else:
        val_tile = _matrix_tensor(current + column, rows, 128, HEAD_DIM, 1, tag)
    out_tile = _matrix_tensor(output, rows, 128, 128, 1, tag)
    decay_tile = _vector_tensor(decay, rows, 1)
    sum_tile = _vector_tensor(sums, rows, 1)
    inv_tile = _vector_tensor(scratch, rows, 1)
    sdec_tile = _vector_tensor(scratch + VL, rows, 1)
    with tla.vec.func(mode="simd"):
        full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        active, _ = tla.update_mask(rows, dtype=tla.Float32)
        brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        bf16_cast = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.SAT, round_mode=tla.params.RoundMode.CAST_RINT,
        )
        if segment == 0:
            inv_v = tla.div(tla.full(1.0, dtype=tla.Float32), sum_tile.load(), mask=active)
            inv_tile.store(inv_v, mask=active)
            if tla.const_expr(add_previous):
                sdec_tile.store(tla.mul(decay_tile.load(), inv_v, mask=active), mask=active)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
        for row in tla.range(rows):
            inv = _vector_view(inv_tile, row, 1).load(params=brc)
            v0 = _matrix_tile(val_tile, row, 0, 1, VL).load()
            v1 = _matrix_tile(val_tile, row, VL, 1, VL).load()
            if tla.const_expr(add_previous):
                sdec = _vector_view(sdec_tile, row, 1).load(params=brc)
                p0 = _matrix_tile(prev_tile, row, 0, 1, VL).load()
                p1 = _matrix_tile(prev_tile, row, VL, 1, VL).load()
                r0 = tla.add(tla.mul(v0, inv), tla.mul(p0, sdec))
                r1 = tla.add(tla.mul(v1, inv), tla.mul(p1, sdec))
            else:
                r0 = tla.mul(v0, inv)
                r1 = tla.mul(v1, inv)
            lo = r0.to(tla.BFloat16, bf16_cast, mask=full)
            hi = r1.to(tla.BFloat16, bf16_cast, mask=full)
            packed, _ = tla.deinterleave(lo, hi)
            _matrix_tile(out_tile, row, 0, 1, 128).store(packed)
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _pv_last_finish_96(
    sync, bufs, pv_slot, next_slot0, next_rope0, stats_slot, prob, l0b_even, l0b_odd, output, out, stats,
    partial_o, partial_stats, token, tokens, is_tail, slot, slots,
    prob_free, q_tmp_free1, kv, resolved, next_token, next_tiles_in, next_is_tail, rope_free,
    do_pack_next0, disable_cache: tla.Constexpr[bool], first: tla.Constexpr[bool],
    pre_resolved: tla.Constexpr[bool], can_pack_next0: tla.Constexpr[bool],
    tail_k_splits: tla.Constexpr[int],
):
    """Zero-stall 3-slot continuous cross-token PV(tiles-1) + Pack(next,0), supporting normal & contiguous Split-K partial store."""
    has_tail_split_k = tail_k_splits > 1
    rows = 48
    with tla.cube():
        tla.wait_flag(sync.o_fix_done0)
        for segment in static_range(4):
            even = segment % 2 == 0
            pv_scratch = bufs.ub_otmp_full if tla.const_expr(even) else bufs.ub_s
            free = sync.ab_free0 if even else sync.ab_free1
            ready = sync.ab_ready0 if even else sync.ab_ready1
            v = tla.make_tensor(
                bufs.l1_k + (pv_slot * 512 + segment * 128) * 128,
                tla.make_layout_with_tag((128, 128), tla.BFloat16, tla.arch.zN),
            )
            value = tla.make_tensor_like(l0b_even if even else l0b_odd, v)
            acc = tla.make_tensor(
                output + segment * 96 * 128, tla.make_layout_with_tag((96, 128), tla.Float32, tla.arch.L0Clayout)
            )
            tla.wait_flag(free)
            tla.copy(value, v)
            if tla.const_expr(segment == 3):
                _set_both_aiv(sync.kv_l1_free, tla.arch.MTE1)
            _signal_pipe(ready)
            tla.mmad(acc, prob, value, init_c=True)
            tla.set_flag(free)
            if tla.const_expr(segment == 3):
                tla.set_flag(prob_free)
                tla.set_flag(q_tmp_free1)
            _signal_pipe(sync.o_mm_ready0)
            if tla.const_expr(even):
                _wait_both_aiv(sync.o_free, tla.arch.FIX)
            else:
                _wait_both_aiv(sync.s_free, tla.arch.FIX)
            params = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M)
            if tla.const_expr(first):
                tla.copy(_matrix_tensor(bufs.ub_o + segment * 128, 96, 128, 512, 1, tla.arch.RowMajor), acc, params)
            else:
                tla.copy(_matrix_tensor(pv_scratch, 96, 128, 128, 1, tla.arch.RowMajor), acc, params)
            if tla.const_expr(segment == 3):
                tla.set_flag(sync.o_fix_done0)
            _set_both_aiv(sync.o_ready, tla.arch.FIX)

    with tla.vector():
        m_o16 = sync.m_o16
        phy_m3v = sync.phy_m3v
        o_ready = sync.o_ready
        o_free = sync.o_free
        s_free = sync.s_free
        ub_o = bufs.ub_o
        ub_o16 = bufs.ub_o16
        ub_otmp = bufs.ub_otmp_full
        ub_s = bufs.ub_s
        ub_pv_stats = bufs.ub_pv_stats
        row_base = token * 96 + tla.arch.sub_block_idx() * rows
        p_row_base = slot * 96 + tla.arch.sub_block_idx() * rows
        dm_ptr = _dm(bufs, rows, stats_slot).ptr
        sum_ptr = _sum(bufs, rows, stats_slot).ptr
        max_t = _max(bufs, rows, stats_slot)
        sum_t = _sum(bufs, rows, stats_slot)
        m_rec0 = sync.m_dq_rec0
        m_rec1 = sync.m_dq_rec1
        m_out0 = sync.m_dq_out0
        kv_l1_free = sync.kv_l1_free
        kv_stage_ready = sync.kv_stage_ready
        start_n = tla.arch.sub_block_idx() * 64
        raw_a = tla.recast_ptr(bufs.ub_kv0, dtype=tla.UInt8)
        raw_b = tla.recast_ptr(bufs.ub_otmp_full + 6144, dtype=tla.UInt8)
        packed_kv1 = tla.recast_ptr(bufs.ub_kv1, dtype=tla.UInt16)
        dst_next = tla.recast_ptr(_k_slot_ptr(bufs, next_slot0, 512), dtype=tla.UInt16)
        rope_next = tla.recast_ptr(bufs.l1_rope + next_rope0 * 64 * 128, dtype=tla.UInt16)
        packed_flag = _vector_tensor(tla.recast_ptr(bufs.ub_sink, dtype=tla.Int32), 1, 1)
        next_has_t1 = tla.Int32(0)
        nt1 = tla.Int32(0)
        fast_pack0 = tla.Int32(0)
        if tla.const_expr(can_pack_next0):
            if do_pack_next0:
                next_tiles = next_tiles_in
                if tla.const_expr(pre_resolved):
                    nt0 = (next_token % next_tiles) if next_is_tail == 0 else tla.Int32(0)
                    nt1 = (nt0 + 1) % next_tiles
                else:
                    nt0 = tla.Int32(0)
                    nt1 = tla.Int32(1)
                next_has_t1 = tla.Int32(1) if next_tiles > 1 else tla.Int32(0)
                nt0_holes = _tile_has_holes(resolved + nt0 * 128, pre_resolved)
                nt1_holes = _tile_has_holes(resolved + nt1 * 128, pre_resolved) if next_has_t1 != 0 else tla.Int32(0)
                if nt0_holes == 0:
                    if nt1_holes == 0:
                        fast_pack0 = tla.Int32(1)
        for segment in tla.range(4):
            if tla.const_expr(can_pack_next0):
                if fast_pack0 != 0:
                    is_lo = segment < 2
                    is_odd = (segment % 2) == 1
                    raw_bank = raw_a if is_lo else raw_b
                    raw_cur = raw_bank + (segment % 2) * _MODE2_GATHER_ROWS * _MODE2_UB_RECORD_BYTES
                    row_n = start_n + segment * _MODE2_GATHER_ROWS
                    if is_lo:
                        m_rec0.lock(pipe=tla.arch.VECTOR)
                    else:
                        m_rec1.lock(pipe=tla.arch.VECTOR)
                    m_out0.lock(pipe=tla.arch.VECTOR)
                    _pack_records_no_holes(raw_cur, packed_kv1)
                    m_out0.unlock(pipe=tla.arch.VECTOR)
                    if is_lo:
                        m_rec0.unlock(pipe=tla.arch.VECTOR)
                        if is_odd:
                            if next_has_t1 != 0:
                                _read32_fast(kv, resolved + nt1 * 128 + start_n, raw_a, m_rec0, disable_cache, tla.Int32(0), pre_resolved, True)
                    else:
                        m_rec1.unlock(pipe=tla.arch.VECTOR)
                        if is_odd:
                            if next_has_t1 != 0:
                                _read32_fast(kv, resolved + nt1 * 128 + start_n + 32, raw_b, m_rec1, disable_cache, tla.Int32(0), pre_resolved, True)
                    m_out0.lock(pipe=tla.arch.MTE3)
                    if segment == 0:
                        _wait_both_aiv(kv_l1_free, tla.arch.MTE3)
                        _wait_both_aiv(rope_free, tla.arch.MTE3)
                    _single_query_insert_nz(dst_next + row_n * 16, packed_kv1, _MODE2_GATHER_ROWS, 128, 17, 512)
                    _single_query_insert_nz(rope_next + row_n * 16, packed_kv1 + 512 * 17, _MODE2_GATHER_ROWS, 128, 17, 64)
                    m_out0.unlock(pipe=tla.arch.MTE3)
                    if segment == 3:
                        _set_both_aiv(kv_stage_ready, tla.arch.MTE3)
                        packed_flag[0] = tla.Int32(1)
            even_seg = (segment % 2) == 0
            pv_scratch = ub_otmp if even_seg else ub_s
            _wait_both_aiv(o_ready, tla.arch.VECTOR)
            if tla.const_expr(has_tail_split_k):
                if is_tail != 0:
                    tail_idx_s = slot // tail_k_splits
                    split_idx_s = slot % tail_k_splits
                    sb_s = tla.arch.sub_block_idx()
                    h0_s = sb_s * 2
                    h1_s = h0_s + 1
                    chunk_elems = 24 * 128
                    off0 = (((tail_idx_s * 4 + segment) * 4 + h0_s) * tail_k_splits + split_idx_s).to(tla.Int64) * tla.Int64(chunk_elems)
                    off1 = (((tail_idx_s * 4 + segment) * 4 + h1_s) * tail_k_splits + split_idx_s).to(tla.Int64) * tla.Int64(chunk_elems)
                    if tla.const_expr(first):
                        m_o16.lock(pipe=tla.arch.VECTOR)
                        m_o16.unlock(pipe=tla.arch.VECTOR)
                        m_o16.lock(pipe=tla.arch.MTE3)
                        tla.copy(
                            _matrix_tensor(partial_o.ptr + off0, 24, 128, 128, 1, tla.arch.RowMajor),
                            _matrix_tensor(ub_o + segment * 128, 24, 128, 512, 1, tla.arch.RowMajor),
                        )
                        tla.copy(
                            _matrix_tensor(partial_o.ptr + off1, 24, 128, 128, 1, tla.arch.RowMajor),
                            _matrix_tensor(ub_o + 24 * 512 + segment * 128, 24, 128, 512, 1, tla.arch.RowMajor),
                        )
                        if segment == 3:
                            ld = _vector_layout(rows, 1)
                            tla.copy(tla.make_tensor(partial_stats.ptr + p_row_base, ld), max_t)
                            tla.copy(tla.make_tensor(partial_stats.ptr + slots * 96 + p_row_base, ld), sum_t)
                            _signal_pipe(phy_m3v)
                        if even_seg:
                            _set_both_aiv(o_free, tla.arch.MTE3)
                        else:
                            _set_both_aiv(s_free, tla.arch.MTE3)
                        m_o16.unlock(pipe=tla.arch.MTE3)
                    else:
                        if even_seg:
                            m_o16.lock(pipe=tla.arch.VECTOR)
                        else:
                            m_out0.lock(pipe=tla.arch.VECTOR)
                        _pv_accum_seg_rt(ub_o, pv_scratch, dm_ptr, segment, rows)
                        if even_seg:
                            m_o16.unlock(pipe=tla.arch.VECTOR)
                            m_o16.lock(pipe=tla.arch.MTE3)
                        else:
                            m_out0.unlock(pipe=tla.arch.VECTOR)
                            m_out0.lock(pipe=tla.arch.MTE3)
                        tla.copy(_vector_tensor(partial_o.ptr + off0, chunk_elems, 1), _vector_tensor(pv_scratch, chunk_elems, 1))
                        tla.copy(_vector_tensor(partial_o.ptr + off1, chunk_elems, 1), _vector_tensor(pv_scratch + chunk_elems, chunk_elems, 1))
                        if segment == 3:
                            ld = _vector_layout(rows, 1)
                            tla.copy(tla.make_tensor(partial_stats.ptr + p_row_base, ld), max_t)
                            tla.copy(tla.make_tensor(partial_stats.ptr + slots * 96 + p_row_base, ld), sum_t)
                            _signal_pipe(phy_m3v)
                        if even_seg:
                            _set_both_aiv(o_free, tla.arch.MTE3)
                            m_o16.unlock(pipe=tla.arch.MTE3)
                        else:
                            _set_both_aiv(s_free, tla.arch.MTE3)
                            m_out0.unlock(pipe=tla.arch.MTE3)
                else:
                    m_o16.lock(pipe=tla.arch.VECTOR)
                    if tla.const_expr(first):
                        _finish_values_fast(ub_o, ub_o, ub_o16, dm_ptr, sum_ptr, ub_pv_stats, segment, False, rows)
                    else:
                        _finish_values_fast(ub_o, pv_scratch, ub_o16, dm_ptr, sum_ptr, ub_pv_stats, segment, True, rows)
                    m_o16.unlock(pipe=tla.arch.VECTOR)
                    m_o16.lock(pipe=tla.arch.MTE3)
                    gm = _matrix_tensor(
                        out.ptr + row_base.to(tla.Int64) * tla.Int64(512) + segment * 128,
                        rows, 128, 512, 1, tla.arch.RowMajor,
                    )
                    tla.copy(gm, _matrix_tensor(ub_o16, rows, 128, 128, 1, tla.arch.RowMajor))
                    if segment == 3:
                        ld = _vector_layout(rows, 1)
                        tla.copy(tla.make_tensor(stats.ptr + row_base, ld), max_t)
                        tla.copy(tla.make_tensor(stats.ptr + tokens * 96 + row_base, ld), sum_t)
                        _signal_pipe(phy_m3v)
                    m_o16.unlock(pipe=tla.arch.MTE3)
                    if even_seg:
                        _set_both_aiv(o_free, tla.arch.VECTOR)
                    else:
                        _set_both_aiv(s_free, tla.arch.VECTOR)
            else:
                m_o16.lock(pipe=tla.arch.VECTOR)
                if tla.const_expr(first):
                    _finish_values_fast(ub_o, ub_o, ub_o16, dm_ptr, sum_ptr, ub_pv_stats, segment, False, rows)
                else:
                    _finish_values_fast(ub_o, pv_scratch, ub_o16, dm_ptr, sum_ptr, ub_pv_stats, segment, True, rows)
                m_o16.unlock(pipe=tla.arch.VECTOR)
                m_o16.lock(pipe=tla.arch.MTE3)
                gm = _matrix_tensor(
                    out.ptr + row_base.to(tla.Int64) * tla.Int64(512) + segment * 128,
                    rows, 128, 512, 1, tla.arch.RowMajor,
                )
                tla.copy(gm, _matrix_tensor(ub_o16, rows, 128, 128, 1, tla.arch.RowMajor))
                if segment == 3:
                    ld = _vector_layout(rows, 1)
                    tla.copy(tla.make_tensor(stats.ptr + row_base, ld), max_t)
                    tla.copy(tla.make_tensor(stats.ptr + tokens * 96 + row_base, ld), sum_t)
                    _signal_pipe(phy_m3v)
                m_o16.unlock(pipe=tla.arch.MTE3)
                if even_seg:
                    _set_both_aiv(o_free, tla.arch.VECTOR)
                else:
                    _set_both_aiv(s_free, tla.arch.VECTOR)
        if tla.const_expr(can_pack_next0):
            if do_pack_next0:
                if fast_pack0 == 0:
                    packed_flag[0] = tla.Int32(0)


@tla.jit
def _run_token_heads(
    sync, bufs, q_l1_ptr, first_q_ptr, rope_q_ptr, tmp_q_ptr, l0b_even, l0b_odd, score_ptr, output_ptr,
    q, kv, ids, table, offsets, lengths, caps, resolved, weights, out, stats, partial_o, partial_stats, scale,
    token, tokens, batch, span, pages, start_tile, tiles_in, local_count_in, is_tail, slot, slots,
    rope_free, prob_free, q_tmp_free1,
    base_slot, base_rope, prev_prefetched, can_prefetch_next,
    next_token, next_start_tile, next_tiles_in, next_lcnt_in, next_is_tail,
    table_width: tla.Constexpr[int], index_width: tla.Constexpr[int],
    has_caps: tla.Constexpr[bool], causal: tla.Constexpr[bool],
    pre_resolved: tla.Constexpr[bool], disable_cache: tla.Constexpr[bool],
    tail_k_splits: tla.Constexpr[int],
):
    has_tail_split_k = tail_k_splits > 1
    m = 96
    dt = tla.BFloat16
    rows = 48
    next_base_slot = base_slot
    next_base_rope = base_rope
    did_prefetch = tla.Int32(0)
    tiles = tiles_in
    if tiles == 0:
        if tla.const_expr(has_tail_split_k):
            if is_tail != 0:
                _store_empty_partial(sync, bufs, partial_o, partial_stats, slot, slots, tail_k_splits)
            else:
                store_empty(sync, bufs, out, stats, token, tokens, 96)
        else:
            store_empty(sync, bufs, out, stats, token, tokens, 96)
    else:
        if tla.const_expr(pre_resolved):
            seq = tla.Int32(0)
            visible = tla.Int32(0)
            if tla.const_expr(has_tail_split_k):
                tile_shift = (token % tiles) if is_tail == 0 else tla.Int32(0)
            else:
                tile_shift = token % tiles
        else:
            seq, visible = _mode2_query_bounds(token, offsets, lengths, batch, span, table_width, causal, True)
            tile_shift = tla.Int32(0)

        q_l1 = tla.make_tensor(q_l1_ptr, tla.make_layout_with_tag((m, 384), dt, tla.arch.zN))
        first_layout = tla.make_layout_with_tag((m, 128), dt, tla.arch.zN)
        second_layout = tla.make_layout_with_tag((m, 64), dt, tla.arch.zN)
        first_q = tla.make_tensor(first_q_ptr, first_layout)
        rope_q = tla.make_tensor(rope_q_ptr, second_layout)
        tmp_q0 = tmp_q_ptr
        tmp_q1 = tmp_q_ptr + m * 64
        prob = tla.make_tensor(tmp_q_ptr, first_layout)
        score = tla.make_tensor(score_ptr, tla.make_layout_with_tag((m, 128), tla.Float32, tla.arch.L0Clayout))
        staging = q_l1.ptr
        a_stage = tla.make_tensor(staging, first_layout)
        b_stage = tla.make_tensor(staging + m * 128, second_layout)

        if not prev_prefetched:
            gm_query = _matrix_tensor(
                q.ptr + (token.to(tla.Int64) * tla.Int64(96)) * tla.Int64(576),
                m, 576, 576, 1, tla.arch.RowMajor,
            )
            with tla.cube():
                tla.wait_flag(sync.q_l0a_free)
                tla.wait_flag(prob_free)
                tla.wait_flag(q_tmp_free1)
                tla.set_flag(prob_free)
                tla.set_flag(q_tmp_free1)
                tla.copy(a_stage, _matrix_tile(gm_query, 0, 0, m, 128))
                tla.copy(b_stage, _matrix_tile(gm_query, 0, 512, m, 64))
                _signal_pipe(sync.q_l1_ready)
                tla.copy(first_q, a_stage)
                tla.copy(rope_q, b_stage)
                _signal_pipe(sync.q_l0a_free)
                tla.copy(q_l1, _matrix_tile(gm_query, 0, 128, m, 384))
                _signal_pipe(sync.q_l1_ready)

            lookup = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.Int32)
            _resolve_and_prefetch_tile0(
                sync, bufs, kv, ids, table, lookup, resolved,
                seq, token * index_width + start_tile * 128, local_count_in if has_caps else None, tiles, visible, pages,
                tile_shift, disable_cache, table_width, has_caps, pre_resolved,
            )

        _vec_init_fast(bufs, rows)

        enable_prefetch = pre_resolved or (table_width <= 4096)
        do_pref_i = tla.Int32(0)
        if can_prefetch_next:
            if tiles >= 2:
                do_pref_i = tla.Int32(1)
        do_prefetch_next = do_pref_i != 0
        if tla.const_expr(enable_prefetch):
            if do_prefetch_next:
                did_prefetch = tla.Int32(1)
        t0 = tile_shift if tla.const_expr(pre_resolved) else tla.Int32(0)
        is_single_tile = (tiles == 1) if tla.const_expr(has_caps or has_tail_split_k) else False
        if is_single_tile:
            with tla.vector():
                need_t0 = True
                if prev_prefetched:
                    sink_flag = _vector_tensor(tla.recast_ptr(bufs.ub_sink, dtype=tla.Int32), 1, 1)
                    if sink_flag[0] != 0:
                        need_t0 = False
                if need_t0:
                    _pack_tile_full_vec(
                        sync, bufs, kv, resolved + t0 * 128, resolved + t0 * 128, weights,
                        base_slot, False, disable_cache, bufs.l1_rope + base_rope * 64 * 128, rope_free, pre_resolved, False,
                    )
            _query_key(
                sync, bufs, q_l1, first_q, rope_q, tmp_q0, tmp_q1, prob,
                base_slot, base_rope, l0b_even, l0b_odd, score, prob_free, q_tmp_free1, rope_free, False, m,
            )
            _publish_prob_fast(
                sync, bufs, resolved + t0 * 128, weights + 128, scale, 0, True, pre_resolved, m, is_tail, has_tail_split_k
            )
            _load_probabilities(sync, bufs, prob, prob_free, q_tmp_free1, m)
            _pv_last_finish_96(
                sync, bufs, base_slot, (base_slot + 1) % 3, (base_rope + 1) % 2, 0, prob, l0b_even, l0b_odd,
                output_ptr, out, stats, partial_o, partial_stats, token, tokens, is_tail, slot, slots,
                prob_free, q_tmp_free1, kv, resolved, next_token, next_tiles_in, next_is_tail, rope_free,
                False, disable_cache, True, pre_resolved, False, tail_k_splits,
            )
            with tla.cube():
                tla.set_flag(sync.q_l0a_free)
        else:
            p_end = tla.Int32(3) if tiles > 2 else tla.Int32(2)
            for pstep in tla.range(p_end):
                pt = (tile_shift + pstep) % tiles if tla.const_expr(pre_resolved) else pstep
                pnt = (tile_shift + pstep + 1) % tiles if tla.const_expr(pre_resolved) else (pstep + 1)
                with tla.vector():
                    need_p = True
                    if pstep == 0:
                        if prev_prefetched:
                            sink_flag = _vector_tensor(tla.recast_ptr(bufs.ub_sink, dtype=tla.Int32), 1, 1)
                            if sink_flag[0] != 0:
                                need_p = False
                    if need_p:
                        _pack_tile_full_vec(
                            sync, bufs, kv, resolved + pt * 128, resolved + pnt * 128, weights,
                            (base_slot + pstep) % 3, (pstep + 1) < tiles, disable_cache,
                            bufs.l1_rope + ((base_rope + pstep) % 2) * 64 * 128, rope_free, pre_resolved,
                        )
                if pstep < 2:
                    _query_key(
                        sync, bufs, q_l1, first_q, rope_q, tmp_q0, tmp_q1, prob,
                        (base_slot + pstep) % 3, (base_rope + pstep) % 2,
                        l0b_even, l0b_odd, score, prob_free, q_tmp_free1, rope_free, pstep == 1, m,
                    )
                if pstep == 1:
                    _publish_prob_fast(
                        sync, bufs, resolved + t0 * 128, weights + 128, scale, 0, False, pre_resolved, m
                    )

            for step in tla.range(2, tiles):
                t_prev = (tile_shift + step - 1) % tiles if tla.const_expr(pre_resolved) else (step - 1)
                t_next = (tile_shift + step + 1) % tiles if tla.const_expr(pre_resolved) else (step + 1)
                t_next2 = (tile_shift + step + 2) % tiles if tla.const_expr(pre_resolved) else (step + 2)

                _pv_mid_cube(
                    sync, bufs, (base_slot + step - 2) % 3, prob, l0b_even, l0b_odd, output_ptr,
                    step == 2, prob_free, q_tmp_free1, m,
                )
                _query_key(
                    sync, bufs, q_l1, first_q, rope_q, tmp_q0, tmp_q1, prob,
                    (base_slot + step) % 3, (base_rope + step) % 2,
                    l0b_even, l0b_odd, score, prob_free, q_tmp_free1, rope_free, True, m,
                )
                _publish_prob_fast(
                    sync, bufs, resolved + t_prev * 128, weights + 128, scale, (step - 1) % 2, False, pre_resolved, m
                )
                _interleaved_pack_and_accum_vec(
                    sync, bufs, kv, resolved + t_next * 128, resolved + t_next2 * 128, weights,
                    (base_slot + step + 1) % 3, (step - 2) % 2, step == 2, step + 1 < tiles, step + 2 < tiles, disable_cache,
                    bufs.l1_rope + ((base_rope + step + 1) % 2) * 64 * 128, rope_free, pre_resolved, m,
                )

            t_last = (tile_shift + tiles - 1) % tiles if tla.const_expr(pre_resolved) else (tiles - 1)
            if tla.const_expr(enable_prefetch):
                if do_prefetch_next:
                    next_gm_query = _matrix_tensor(
                        q.ptr + (next_token.to(tla.Int64) * tla.Int64(96)) * tla.Int64(576),
                        m, 576, 576, 1, tla.arch.RowMajor,
                    )
                    with tla.cube():
                        _signal_pipe(sync.q_l0a_free)
                        tla.copy(a_stage, _matrix_tile(next_gm_query, 0, 0, m, 128))
                        tla.copy(b_stage, _matrix_tile(next_gm_query, 0, 512, m, 64))
                        _signal_pipe(sync.q_l1_ready)

            _pv_mid_cube(
                sync, bufs, (base_slot + tiles - 2) % 3, prob, l0b_even, l0b_odd, output_ptr,
                tiles == 2, prob_free, q_tmp_free1, m,
            )
            _publish_prob_fast(
                sync, bufs, resolved + t_last * 128, weights + 128, scale, (tiles - 1) % 2, True, pre_resolved, m,
                is_tail, has_tail_split_k,
            )
            _epilogue_accum_and_prefetch_next_vec(
                sync, bufs, kv, ids, table, offsets, lengths, caps, resolved,
                (tiles - 2) % 2, tiles == 2, do_prefetch_next, next_token, next_start_tile, next_tiles_in, next_lcnt_in,
                next_is_tail, batch, span, pages, disable_cache,
                table_width, index_width, has_caps, causal, pre_resolved, m,
            )

            _load_probabilities(sync, bufs, prob, prob_free, q_tmp_free1, m)
            if tla.const_expr(enable_prefetch):
                if do_prefetch_next:
                    next_gm_query2 = _matrix_tensor(
                        q.ptr + (next_token.to(tla.Int64) * tla.Int64(96)) * tla.Int64(576),
                        m, 576, 576, 1, tla.arch.RowMajor,
                    )
                    with tla.cube():
                        tla.copy(first_q, a_stage)
                        tla.copy(rope_q, b_stage)
                        _signal_pipe(sync.q_l0a_free)
                        tla.copy(q_l1, _matrix_tile(next_gm_query2, 0, 128, m, 384))
                        _signal_pipe(sync.q_l1_ready)

            _pv_last_finish_96(
                sync, bufs, (base_slot + tiles - 1) % 3, (base_slot + tiles) % 3, (base_rope + tiles) % 2,
                (tiles - 1) % 2, prob, l0b_even, l0b_odd, output_ptr, out, stats, partial_o, partial_stats,
                token, tokens, is_tail, slot, slots, prob_free, q_tmp_free1,
                kv, resolved, next_token, next_tiles_in, next_is_tail, rope_free,
                do_prefetch_next, disable_cache, False, pre_resolved, enable_prefetch, tail_k_splits,
            )
            if tla.const_expr(enable_prefetch):
                if not do_prefetch_next:
                    with tla.cube():
                        tla.set_flag(sync.q_l0a_free)
            else:
                with tla.cube():
                    tla.set_flag(sync.q_l0a_free)
        next_base_slot = (base_slot + tiles) % 3
        next_base_rope = (base_rope + tiles) % 2
    return next_base_slot, next_base_rope, did_prefetch


@tla.jit
def _full_tok_info(
    caps, token, index_width: tla.Constexpr[int], has_caps: tla.Constexpr[bool], pre_resolved: tla.Constexpr[bool],
):
    cnt = _clamp_row_count(caps[token], index_width) if tla.const_expr(has_caps) else tla.Int32(index_width)
    res_t = tla.Int32(0)
    if cnt > 0:
        if tla.const_expr(pre_resolved):
            res_t = tla.Int32(index_width // 128)
        else:
            t = (cnt + 127) // 128
            res_t = t if t > 0 else tla.Int32(1)
    return res_t, cnt


@tla.jit
def _fused_splitk_reduce_vec(
    sync, bufs, all_aiv_done, partial_o, partial_stats, out, stats,
    tokens, full_tokens, rem, slots, tail_k_splits: tla.Constexpr[int],
):
    """Zero-launch-overhead in-register fused 64-AIV Split-K reduction using FFTS mode=0 barrier."""
    with tla.vector():
        m_o16 = sync.m_o16
        m_out0 = sync.m_dq_out0
        m_rec0 = sync.m_dq_rec0
        m_rec1 = sync.m_dq_rec1
        phy_s2v = sync.phy_s2v
        phy_m3v = sync.phy_m3v
        bc_v2m = sync.bc_v2m
        tla.cross_core_set_flag(all_aiv_done, tla.arch.MTE3)
        tla.cross_core_wait_flag(all_aiv_done, tla.arch.SCALAR)
        m_o16.lock(pipe=tla.arch.VECTOR)
        m_o16.unlock(pipe=tla.arch.VECTOR)
        m_out0.lock(pipe=tla.arch.VECTOR)
        m_out0.unlock(pipe=tla.arch.VECTOR)
        _signal_pipe(phy_s2v)
        _signal_pipe(bc_v2m)

        chunk_elems = 24 * 128
        f = tla.Float32
        tag = tla.arch.RowMajor
        o_all = bufs.ub_o
        out_ub = tla.recast_ptr(bufs.ub_otmp_full, dtype=tla.BFloat16)
        m_ub = bufs.ub_otmp_full + chunk_elems // 2
        l_ub = m_ub + tail_k_splits * VL
        w_ub = l_ub + tail_k_splits * VL
        final_m_ub = w_ub + tail_k_splits * VL
        final_l_ub = final_m_ub + VL

        out_t = _matrix_tensor(out_ub, 24, 128, 128, 1, tag)
        m_mat = _matrix_tensor(m_ub, tail_k_splits, VL, VL, 1, tag)
        l_mat = _matrix_tensor(l_ub, tail_k_splits, VL, VL, 1, tag)
        w_mat = _matrix_tensor(w_ub, tail_k_splits, VL, VL, 1, tag)
        final_m_t = _vector_tensor(final_m_ub, VL, 1)
        final_l_t = _vector_tensor(final_l_ub, VL, 1)
        o_all_vec = _vector_tensor(o_all, tail_k_splits * chunk_elems, 1)
        o_all_mat = _matrix_tensor(o_all, tail_k_splits * 24, 128, 128, 1, tag)

        aiv_idx = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
        aiv_num = tla.arch.block_num() * 2
        total_tasks = rem * 16
        for task in tla.range(aiv_idx, total_tasks, aiv_num):
            tail_idx = task // 16
            rem16 = task % 16
            h_chunk = rem16 // 4
            d_chunk = rem16 % 4
            h_off = h_chunk * 24
            d_off = d_chunk * 128
            token = full_tokens + tail_idx
            slot_base = tail_idx * tail_k_splits
            po_base = (((tail_idx * 4 + d_chunk) * 4 + h_chunk) * tail_k_splits).to(tla.Int64) * tla.Int64(chunk_elems)

            m_rec0.lock(pipe=tla.arch.MTE2)
            tla.copy(
                _matrix_tensor(m_ub, tail_k_splits, 24, VL, 1, tag),
                _matrix_tensor(partial_stats.ptr + slot_base * 96 + h_off, tail_k_splits, 24, 96, 1, tag),
            )
            tla.copy(
                _matrix_tensor(l_ub, tail_k_splits, 24, VL, 1, tag),
                _matrix_tensor(partial_stats.ptr + (slots + slot_base) * 96 + h_off, tail_k_splits, 24, 96, 1, tag),
            )
            m_rec0.unlock(pipe=tla.arch.MTE2)

            m_rec1.lock(pipe=tla.arch.MTE2)
            tla.copy(o_all_vec, _vector_tensor(partial_o.ptr + po_base, tail_k_splits * chunk_elems, 1))
            m_rec1.unlock(pipe=tla.arch.MTE2)

            m_rec0.lock(pipe=tla.arch.VECTOR)
            m_o16.lock(pipe=tla.arch.VECTOR)
            with tla.vec.func(mode="simd"):
                active, _ = tla.update_mask(24, dtype=f)
                neg_inf = tla.full(-2.0e38, dtype=f)
                zero_v = tla.full(0.0, dtype=f)
                one_v = tla.full(1.0, dtype=f)
                m_peak = neg_inf
                for s0 in tla.range(tail_k_splits):
                    ms0 = _matrix_tile(m_mat, s0, 0, 1, VL).load()
                    ls0 = _matrix_tile(l_mat, s0, 0, 1, VL).load()
                    ne0 = tla.cmp(ls0, 0.0, mode="gt", mask=active)
                    m_peak = tla.max(m_peak, tla.where(ne0, ms0, neg_inf), mask=active)
                l_tot = zero_v
                for s1 in tla.range(tail_k_splits):
                    ms1 = _matrix_tile(m_mat, s1, 0, 1, VL).load()
                    ls1 = _matrix_tile(l_mat, s1, 0, 1, VL).load()
                    ne1 = tla.cmp(ls1, 0.0, mode="gt", mask=active)
                    ws1 = tla.where(ne1, tla.exp(tla.sub(ms1, m_peak, mask=active), mask=active), zero_v)
                    _matrix_tile(w_mat, s1, 0, 1, VL).store(ws1, mask=active)
                    l_tot = tla.add(l_tot, tla.mul(ws1, ls1, mask=active), mask=active)
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
                ne_all = tla.cmp(l_tot, 0.0, mode="gt", mask=active)
                l_safe = tla.where(ne_all, l_tot, one_v)
                m_safe = tla.where(ne_all, m_peak, neg_inf)
                inv_l = tla.where(ne_all, tla.div(one_v, l_safe, mask=active), zero_v)
                for s2 in tla.range(tail_k_splits):
                    wt = _matrix_tile(w_mat, s2, 0, 1, VL)
                    wt.store(tla.mul(wt.load(), inv_l, mask=active), mask=active)
                final_m_t.store(m_safe, mask=active)
                final_l_t.store(l_safe, mask=active)
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            m_rec0.unlock(pipe=tla.arch.VECTOR)

            m_rec1.lock(pipe=tla.arch.VECTOR)
            with tla.vec.func(mode="simd"):
                full = tla.create_mask(pattern=tla.mask.ALL, dtype=f)
                brc = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
                bf16_cast = tla.params.CastParams(
                    reg_slot=tla.params.RegSlot.ZERO, sat_mode=tla.params.SatMode.SAT, round_mode=tla.params.RoundMode.CAST_RINT,
                )
                zv = tla.full(0.0, dtype=f)
                for r1 in tla.range(24):
                    p0 = zv
                    p1 = zv
                    for s3 in tla.range(tail_k_splits):
                        a = _matrix_tile(w_mat, s3, r1, 1, 1).load(params=brc)
                        v0 = _matrix_tile(o_all_mat, s3 * 24 + r1, 0, 1, VL).load()
                        v1 = _matrix_tile(o_all_mat, s3 * 24 + r1, VL, 1, VL).load()
                        p0 = tla.add(p0, tla.mul(v0, a))
                        p1 = tla.add(p1, tla.mul(v1, a))
                    lo = p0.to(tla.BFloat16, bf16_cast, mask=full)
                    hi = p1.to(tla.BFloat16, bf16_cast, mask=full)
                    packed, _ = tla.deinterleave(lo, hi)
                    _matrix_tile(out_t, r1, 0, 1, 128).store(packed)
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            m_rec1.unlock(pipe=tla.arch.VECTOR)
            m_o16.unlock(pipe=tla.arch.VECTOR)

            m_o16.lock(pipe=tla.arch.MTE3)
            gm_out = _matrix_tensor(
                out.ptr + (token.to(tla.Int64) * tla.Int64(96) + h_off.to(tla.Int64)) * tla.Int64(512) + d_off,
                24, 128, 512, 1, tag,
            )
            tla.copy(gm_out, out_t)
            if d_chunk == 0:
                ld = _vector_layout(24, 1)
                tla.copy(tla.make_tensor(stats.ptr + token * 96 + h_off, ld), tla.make_tensor(final_m_ub, ld))
                tla.copy(tla.make_tensor(stats.ptr + (tokens + token) * 96 + h_off, ld), tla.make_tensor(final_l_ub, ld))
                _signal_pipe(phy_m3v)
            m_o16.unlock(pipe=tla.arch.MTE3)


@tla.kernel
def kimi_attention_kernel(
    q: tla.Tensor,
    kv: tla.Tensor,
    ids: tla.Tensor,
    table: tla.Tensor,
    offsets: tla.Tensor,
    lengths: tla.Tensor,
    caps: tla.Tensor,
    out: tla.Tensor,
    stats: tla.Tensor,
    partial_o: tla.Tensor,
    partial_stats: tla.Tensor,
    scale: tla.Float32,
    tokens: tla.Int32,
    batch: tla.Int32,
    span: tla.Int32,
    pages: tla.Int32,
    table_width: tla.Constexpr[int],
    index_width: tla.Constexpr[int],
    has_caps: tla.Constexpr[bool],
    causal: tla.Constexpr[bool],
    pre_resolved: tla.Constexpr[bool] = False,
    tail_k_splits: tla.Constexpr[int] = 1,
    disable_cache: tla.Constexpr[bool] = False,
):
    bufs = _allocate_buffers()
    sync = declare_sync(need_fused_dequant=True, direct_kv=True)
    init_sync(sync)
    dt = tla.BFloat16
    q_l1_ptr = tla.allocate(96 * 384, dt, tla.AddressSpace.l1, 512)
    first_q_ptr = tla.allocate(96 * 128, dt, tla.AddressSpace.l0a, 512)
    rope_q_ptr = tla.allocate(96 * 64, dt, tla.AddressSpace.l0a, 512)
    tmp_q_ptr = tla.allocate(96 * 128, dt, tla.AddressSpace.l0a, 512)
    rope_free = tla.cross_flag("kimi_rope_free", mode=4)
    all_aiv_done = tla.cross_flag("kimi_splitk_aiv_done", mode=0) if tla.const_expr(tail_k_splits > 1) else None
    l0b_even = tla.allocate(128 * 128, dt, tla.AddressSpace.l0b, 512)
    l0b_odd = tla.allocate(128 * 128, dt, tla.AddressSpace.l0b, 512)
    score_ptr = tla.allocate(96 * 128, tla.Float32, tla.AddressSpace.l0c, 1024)
    output_ptr = tla.allocate(96 * 512, tla.Float32, tla.AddressSpace.l0c, 1024)
    resolved = tla.allocate(index_width, tla.UInt32, tla.AddressSpace.ub, 256)
    weights = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
    prob_free = tla.flag("whole_prob_free", tla.arch.CUBE, tla.arch.MTE1, id=6)
    q_tmp_free1 = tla.flag("q_tmp_free1", tla.arch.CUBE, tla.arch.MTE1, id=7)
    with tla.cube():
        tla.set_flag(prob_free)
        tla.set_flag(q_tmp_free1)
        _set_both_aiv(sync.p_free, tla.arch.MTE1)
        for _ in static_range(2):
            _set_both_aiv(rope_free, tla.arch.MTE1)
        for _ in static_range(3):
            _set_both_aiv(sync.kv_l1_free, tla.arch.MTE1)

    blk = tla.arch.block_idx()
    bnum = tla.arch.block_num()
    has_tail_split_k = tail_k_splits > 1
    if tla.const_expr(has_tail_split_k):
        rem = tokens % bnum
        full_tokens = tokens - rem
        slots = rem * tail_k_splits
        n_full = ((full_tokens - blk + bnum - 1) // bnum) if blk < full_tokens else tla.Int32(0)
        has_my_tail = blk < slots
        n_iters = n_full + (tla.Int32(1) if has_my_tail else tla.Int32(0))
        tail_tok = full_tokens + (blk // tail_k_splits)
        tail_split = blk % tail_k_splits
        tail_start = tla.Int32(0)
        tail_tiles = tla.Int32(0)
        tail_lcnt = tla.Int32(0)
        if has_my_tail:
            t_tot_tiles, t_cnt = _full_tok_info(caps, tail_tok, index_width, has_caps, pre_resolved)
            if t_tot_tiles > 0:
                bt = t_tot_tiles // tail_k_splits
                et = t_tot_tiles % tail_k_splits
                tail_tiles = bt + (tla.Int32(1) if tail_split < et else tla.Int32(0))
                tail_start = tail_split * bt + (tail_split if tail_split < et else et)
                rc = t_cnt - tail_start * 128
                mx = tail_tiles * 128
                tail_lcnt = (rc if rc < mx else mx) if rc > 0 else tla.Int32(0)
    else:
        rem = tla.Int32(0)
        full_tokens = tokens
        slots = tla.Int32(0)
        n_full = ((tokens - blk + bnum - 1) // bnum) if blk < tokens else tla.Int32(0)
        n_iters = n_full
        tail_tok = tla.Int32(0)
        tail_start = tla.Int32(0)
        tail_tiles = tla.Int32(0)
        tail_lcnt = tla.Int32(0)

    base_slot = tla.Int32(0)
    base_rope = tla.Int32(0)
    prev_pref = tla.Int32(0)
    for it in tla.range(n_iters):
        cur_tok = tla.Int32(0)
        cur_start = tla.Int32(0)
        cur_tiles = tla.Int32(0)
        cur_lcnt = tla.Int32(0)
        if tla.const_expr(has_tail_split_k):
            cur_is_tail = tla.Int32(1) if it == n_full else tla.Int32(0)
            if cur_is_tail != 0:
                cur_tok = tail_tok
                cur_start = tail_start
                cur_tiles = tail_tiles
                cur_lcnt = tail_lcnt
            else:
                cur_tok = blk + it * bnum
                cur_tiles, cur_lcnt = _full_tok_info(caps, cur_tok, index_width, has_caps, pre_resolved)
        else:
            cur_is_tail = tla.Int32(0)
            cur_tok = blk + it * bnum
            cur_tiles, cur_lcnt = _full_tok_info(caps, cur_tok, index_width, has_caps, pre_resolved)

        next_it = it + 1
        next_is_tail = tla.Int32(0)
        next_tok = tla.Int32(0)
        next_start = tla.Int32(0)
        next_tiles = tla.Int32(0)
        next_lcnt = tla.Int32(0)
        can_pref_i = tla.Int32(0)
        if next_it < n_iters:
            if tla.const_expr(has_tail_split_k):
                if next_it == n_full:
                    next_is_tail = tla.Int32(1)
                    next_tok = tail_tok
                    next_start = tail_start
                    next_tiles = tail_tiles
                    next_lcnt = tail_lcnt
                else:
                    next_tok = blk + next_it * bnum
                    next_tiles, next_lcnt = _full_tok_info(caps, next_tok, index_width, has_caps, pre_resolved)
            else:
                next_tok = blk + next_it * bnum
                next_tiles, next_lcnt = _full_tok_info(caps, next_tok, index_width, has_caps, pre_resolved)
            if next_tiles > 0:
                can_pref_i = tla.Int32(1)

        base_slot, base_rope, prev_pref = _run_token_heads(
            sync, bufs, q_l1_ptr, first_q_ptr, rope_q_ptr, tmp_q_ptr, l0b_even, l0b_odd, score_ptr, output_ptr,
            q, kv, ids, table, offsets, lengths, caps, resolved, weights, out, stats, partial_o, partial_stats, scale,
            cur_tok, tokens, batch, span, pages, cur_start, cur_tiles, cur_lcnt, cur_is_tail, blk, slots,
            rope_free, prob_free, q_tmp_free1,
            base_slot, base_rope, prev_pref != 0, can_pref_i != 0,
            next_tok, next_start, next_tiles, next_lcnt, next_is_tail,
            table_width, index_width, has_caps, causal, pre_resolved, disable_cache, tail_k_splits,
        )
    if tla.const_expr(has_tail_split_k):
        _fused_splitk_reduce_vec(
            sync, bufs, all_aiv_done, partial_o, partial_stats, out, stats,
            tokens, full_tokens, rem, slots, tail_k_splits,
        )
