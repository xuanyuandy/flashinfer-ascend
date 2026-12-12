"""Resolve, sort and gather full sparse rows without changing attention's inverse order."""
import catlass.tla as tla

from .qsfa_addr64 import (
    _clamp_row_count, _matrix_tensor, _mode2_query_bounds, _mode2_resolve_records,
    _vector_layout, _vector_tensor, _vector_view, static_range,
)
from .qsfa_phys64 import _mode2_gather


@tla.jit
def _rank_stage(physical, permutation, k: tla.Constexpr[int], j: tla.Constexpr[int]):
    ids = _vector_tensor(physical, 2048, 1)
    order = _vector_tensor(permutation, 2048, 1)
    with tla.vec.func(mode="simd"):
        lanes = tla.arange(dtype=tla.Int32)
        zero = tla.full(0, dtype=tla.Int32)
        if tla.const_expr(j < 64):
            peers = tla.bitwise_xor(lanes, tla.full(j, dtype=tla.Int32))
            lower = tla.cmp(tla.bitwise_and(lanes, tla.full(j, dtype=tla.Int32)), zero, mode="eq")
            for chunk in tla.range(32):
                v = _vector_view(ids, chunk, 64)
                p = _vector_view(order, chunk, 64)
                a, pa = v.load(), p.load()
                b, pb = tla.gather(a, peers), tla.gather(pa, peers)
                less, equal = tla.cmp(a, b, mode="lt"), tla.cmp(a, b, mode="eq")
                lo, hi = tla.min(a, b), tla.max(a, b)
                lp = tla.where(equal, tla.min(pa, pb), tla.where(less, pa, pb))
                hp = tla.where(equal, tla.max(pa, pb), tla.where(less, pb, pa))
                positions = lanes + tla.full(chunk * 64, dtype=tla.Int32)
                asc = tla.cmp(tla.bitwise_and(positions, tla.full(k, dtype=tla.Int32)), zero, mode="eq")
                v.store(tla.where(asc, tla.where(lower, lo, hi), tla.where(lower, hi, lo)))
                p.store(tla.where(asc, tla.where(lower, lp, hp), tla.where(lower, hp, lp)))
        else:
            for pair in tla.range(16):
                left = (pair // (j // 64)) * (2 * (j // 64)) + pair % (j // 64)
                right = left + j // 64
                va, vb = _vector_view(ids, left, 64), _vector_view(ids, right, 64)
                ia, ib = _vector_view(order, left, 64), _vector_view(order, right, 64)
                a, b, pa, pb = va.load(), vb.load(), ia.load(), ib.load()
                less, equal = tla.cmp(a, b, mode="lt"), tla.cmp(a, b, mode="eq")
                lo, hi = tla.min(a, b), tla.max(a, b)
                lp = tla.where(equal, tla.min(pa, pb), tla.where(less, pa, pb))
                hp = tla.where(equal, tla.max(pa, pb), tla.where(less, pb, pa))
                positions = lanes + tla.full(left * 64, dtype=tla.Int32)
                asc = tla.cmp(tla.bitwise_and(positions, tla.full(k, dtype=tla.Int32)), zero, mode="eq")
                va.store(tla.where(asc, lo, hi))
                vb.store(tla.where(asc, hi, lo))
                ia.store(tla.where(asc, lp, hp))
                ib.store(tla.where(asc, hp, lp))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)


@tla.jit
def _rank_sort2048(physical, permutation):
    order = _vector_tensor(permutation, 2048, 1)
    with tla.vec.func(mode="simd"):
        lanes = tla.arange(dtype=tla.Int32)
        for chunk in tla.range(32):
            _vector_view(order, chunk, 64).store(lanes + tla.full(chunk * 64, dtype=tla.Int32))
        tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
    for level in static_range(1, 12):
        for depth in static_range(level):
            _rank_stage(physical, permutation, 1 << level, 1 << (level - 1 - depth))


@tla.kernel
def kimi_fused_ranked_kernel(
    kv: tla.Tensor, indices: tla.Tensor, table: tla.Tensor, offsets: tla.Tensor,
    lengths: tla.Tensor, caps: tla.Tensor, records: tla.Tensor, inverse: tla.Tensor,
    pages_out: tla.Tensor, length_out: tla.Tensor,
    tokens: tla.Int32, batch: tla.Int32, span: tla.Int32, pages: tla.Int32,
    table_width: tla.Constexpr[int], width: tla.Constexpr[int],
    has_caps: tla.Constexpr[bool], causal: tla.Constexpr[bool],
    compact_slots: tla.Constexpr[bool], workers_per_query: tla.Constexpr[int],
):
    with tla.vector():
        u = tla.AddressSpace.ub
        source_ids = tla.allocate(2048, tla.Int32, u, 256)
        lookup = tla.allocate(table_width, tla.Int32, u, 256)
        physical = tla.allocate(2048, tla.Int32, u, 256)
        permutation = tla.allocate(2048, tla.Int32, u, 256)
        holes = tla.allocate(64, tla.Int32, u, 256)
        banks = tla.allocate(2 * 32 * 672, tla.UInt8, u, 256)
        input_ready = tla.flag("fused_input_ready", tla.arch.MTE2, tla.arch.VECTOR, id=0)
        input_free = tla.flag("fused_input_free", tla.arch.VECTOR, tla.arch.MTE2, id=0)
        checked = tla.flag("fused_checked", tla.arch.VECTOR, tla.arch.SCALAR, id=0)
        moved = tla.flag("fused_moved", tla.arch.SCALAR, tla.arch.VECTOR, id=0)
        sorted_ready = tla.flag("fused_sorted_ready", tla.arch.VECTOR, tla.arch.SCALAR, id=1)
        ready0 = tla.flag("fused_dma_ready0", tla.arch.MTE2, tla.arch.MTE3, id=0)
        ready1 = tla.flag("fused_dma_ready1", tla.arch.MTE2, tla.arch.MTE3, id=1)
        free0 = tla.flag("fused_dma_free0", tla.arch.MTE3, tla.arch.MTE2, id=4)
        free1 = tla.flag("fused_dma_free1", tla.arch.MTE3, tla.arch.MTE2, id=5)
        tla.set_flag(input_free)
        tla.set_flag(free0)
        tla.set_flag(free1)
        layout = _vector_layout(2048, 1)
        page_layout = _vector_layout(table_width, 1)
        phys = _vector_tensor(physical, 2048, 1)
        perm = _vector_tensor(permutation, 2048, 1)
        output_length = _vector_tensor(length_out.ptr, 1, 1)
        # Host dispatch guarantees one independent task per launched worker.
        task = tla.arch.block_idx()
        if task < tokens * workers_per_query:
            row, part = task // workers_per_query, task % workers_per_query
            ranks = _vector_tensor(inverse.ptr + row * width, 2048, 1)
            output_pages = _vector_tensor(pages_out.ptr + row * 16, 16, 1)
            seq, visible = _mode2_query_bounds(row, offsets, lengths, batch, span, table_width, causal, True)
            count = _clamp_row_count(caps[row], width) if has_caps else None
            tla.wait_flag(input_free)
            tla.copy(tla.make_tensor(source_ids, layout), tla.make_tensor(indices.ptr + row * width, layout))
            tla.copy(tla.make_tensor(lookup, page_layout), tla.make_tensor(table.ptr + seq * table_width, page_layout))
            tla.set_flag(input_ready)
            tla.wait_flag(input_ready)
            _mode2_resolve_records(source_ids, lookup, physical, None, count, visible, pages, width, False, holes)
            tla.set_flag(input_free)
            if tla.const_expr(compact_slots):
                tla.set_flag(checked)
                tla.wait_flag(checked)
                if _vector_tensor(holes, 64, 1)[0] != 0:
                    write = tla.Int32(0)
                    for read in tla.range(width):
                        entry = phys[read]
                        if entry != -1:
                            phys[write] = entry
                            write = write + 1
                    for tail in tla.range(write, width):
                        phys[tail] = tla.Int32(-1)
                    tla.set_flag(moved)
                    tla.wait_flag(moved)
            _rank_sort2048(physical, permutation)
            for map_tile in tla.range(part * (16 // workers_per_query), (part + 1) * (16 // workers_per_query)):
                with tla.vec.func(mode="simt", thread_block_dim=128):
                    lane, _, _ = tla.arch.thread_idx()
                    local_rank = map_tile * 128 + lane
                    global_rank = row * width + local_rank
                    ranks[perm[local_rank]] = global_rank if phys[local_rank] >= 0 else tla.Int32(-1)
                    if tla.const_expr(not compact_slots):
                        if lane == 0:
                            output_pages[map_tile] = row * 16 + map_tile
                            if row == 0 and map_tile == 0:
                                output_length[0] = tokens * width
            # Match the existing gather's padded-row read and pair order.
            with tla.vec.func(mode="simd"):
                zero = tla.full(0, dtype=tla.Int32)
                for chunk in tla.range(32):
                    segment = _vector_view(phys, chunk, 64)
                    segment.store(tla.max(segment.load(), zero))
                tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_LOAD)
            tla.set_flag(sorted_ready)
            tla.wait_flag(sorted_ready)
            for dma_step in tla.range(16 // workers_per_query):
                tile = part * (16 // workers_per_query) + (dma_step + row) % (16 // workers_per_query)
                for stage in static_range(5):
                    if tla.const_expr(stage < 4):
                        even = stage % 2 == 0
                        read_bank = banks + (stage % 2) * 32 * 672
                        tla.wait_flag(free0 if even else free1)
                        _mode2_gather(read_bank, kv.ptr, physical + tile * 128 + stage * 32,
                                      tla.Int32(32), False, tla.params.CachePolicy.DISABLE)
                        tla.set_flag(ready0 if even else ready1)
                    if tla.const_expr(stage > 0):
                        prev = stage - 1
                        even_prev = prev % 2 == 0
                        write_bank = banks + (prev % 2) * 32 * 672
                        tla.wait_flag(ready0 if even_prev else ready1)
                        src = _matrix_tensor(tla.recast_ptr(write_bank, dtype=tla.UInt32),
                                             32, 164, 168, 1, tla.arch.RowMajor)
                        dst = _matrix_tensor(tla.recast_ptr(records.ptr, dtype=tla.UInt32)
                                             + (row * width + tile * 128 + prev * 32) * 164,
                                             32, 164, 164, 1, tla.arch.RowMajor)
                        tla.copy(dst, src)
                        tla.set_flag(free0 if even_prev else free1)
        tla.wait_flag(input_free)
        tla.wait_flag(free0)
        tla.wait_flag(free1)
