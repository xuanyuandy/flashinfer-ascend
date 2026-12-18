"""Write all three Kimi outputs for an empty effective prefix."""

import catlass.tla as tla
from .qsfa_addr64 import _signal_pipe, _vector_tensor, _vector_view, _vector_layout, static_range


@tla.jit
def store_empty(sync, bufs, out, stats, token, tokens, heads: tla.Constexpr[int], live_heads: tla.Constexpr[int] = 0):
    # Both AIVs own disjoint head rows and preserve the existing pipeline credits.
    rows = heads if heads == 16 and live_heads else heads // 2
    with tla.vector():
        lock = sync.m_o16
        lock.lock(pipe=tla.arch.VECTOR)
        zeros = _vector_tensor(bufs.ub_o16, 8 * 512, 1)
        maximum = _vector_tensor(bufs.ub_pv_stats, rows, 1)
        total = _vector_tensor(bufs.ub_pv_stats + 64, rows, 1)
        with tla.vec.func(mode='simd'):
            zero = tla.full(0.0, dtype=tla.BFloat16)
            for chunk in tla.range(32):
                _vector_view(zeros, chunk, 128).store(zero)
            active, _ = tla.update_mask(rows, dtype=tla.Float32)
            maximum.store(tla.full(-2e38, dtype=tla.Float32), mask=active)
            total.store(tla.full(1.0, dtype=tla.Float32), mask=active)
        lock.unlock(pipe=tla.arch.VECTOR)
        lock.lock(pipe=tla.arch.MTE3)
        if tla.const_expr(live_heads):
            if tla.arch.sub_block_idx() == 0:
                row = token * live_heads
                for chunk in static_range((live_heads + 7) // 8):
                    length = 8 if (chunk + 1) * 8 <= live_heads else live_heads - chunk * 8
                    ld = _vector_layout(length * 512, 1)
                    tla.copy(tla.make_tensor(out.ptr + (row + chunk * 8).to(tla.Int64) * tla.Int64(512), ld),
                             tla.make_tensor(bufs.ub_o16, ld))
                ld = _vector_layout(live_heads, 1)
                tla.copy(tla.make_tensor(stats.ptr + row, ld), tla.make_tensor(bufs.ub_pv_stats, ld))
                tla.copy(tla.make_tensor(stats.ptr + tokens * live_heads + row, ld), tla.make_tensor(bufs.ub_pv_stats + 64, ld))
        else:
            row = token * heads + tla.arch.sub_block_idx() * rows
            for chunk in static_range(rows // 8):
                tla.copy(_vector_tensor(out.ptr + (row + chunk * 8).to(tla.Int64) * tla.Int64(512), 8 * 512, 1), zeros)
            tla.copy(tla.make_tensor(stats.ptr + row, _vector_layout(rows, 1)), maximum)
            tla.copy(tla.make_tensor(stats.ptr + tokens * heads + row, _vector_layout(rows, 1)), total)
        _signal_pipe(sync.phy_m3v)
        lock.unlock(pipe=tla.arch.MTE3)
