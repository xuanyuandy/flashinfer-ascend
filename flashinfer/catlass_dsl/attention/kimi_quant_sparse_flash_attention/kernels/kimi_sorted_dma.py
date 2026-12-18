"""Gather a sorted list of 656-byte rows using paired read and write DMA banks."""
import catlass.tla as tla
import torch
from .qsfa_addr64 import NPU_ARCH, _matrix_tensor, _vector_layout, _vector_tensor, _vector_view, static_range
from .qsfa_phys64 import _mode2_gather
from .qsfa_launch import launch_args

_EXECUTORS = {}


@tla.kernel
def kimi_ranked_dma_kernel(kv: tla.Tensor, addresses: tla.Tensor, order: tla.Tensor, records: tla.Tensor,
                           inverse: tla.Tensor, pages: tla.Tensor, length: tla.Tensor,
                           slots: tla.Constexpr[int], width: tla.Constexpr[int], emit_metadata: tla.Constexpr[bool] = True):
    with tla.vector():
        ids = tla.allocate(128, tla.Int32, tla.AddressSpace.ub, 256)
        banks = tla.allocate(2 * 32 * 672, tla.UInt8, tla.AddressSpace.ub, 256)
        ids_free = tla.flag("sorted_ids_free", tla.arch.SCALAR, tla.arch.MTE2, id=2)
        ready0 = tla.flag("gather_ready0", tla.arch.MTE2, tla.arch.MTE3, id=0)
        ready1 = tla.flag("gather_ready1", tla.arch.MTE2, tla.arch.MTE3, id=1)
        free0 = tla.flag("gather_free0", tla.arch.MTE3, tla.arch.MTE2, id=4)
        free1 = tla.flag("gather_free1", tla.arch.MTE3, tla.arch.MTE2, id=5)
        tla.set_flag(ids_free)
        tla.set_flag(free0)
        tla.set_flag(free1)
        layout = _vector_layout(128, 1)
        ids_v = _vector_tensor(ids, 128, 1)
        physical = _vector_tensor(addresses.ptr, slots, 1)
        perm = _vector_tensor(order.ptr, slots * 2, 1)
        ranks = _vector_tensor(inverse.ptr, slots, 1)
        table = _vector_tensor(pages.ptr, slots // 128, 1)
        total = _vector_tensor(length.ptr, 1, 1)
        ids_vready = tla.flag("rank_ids_vready", tla.arch.MTE2, tla.arch.VECTOR, id=1)
        ids_sready = tla.flag("rank_ids_sready", tla.arch.VECTOR, tla.arch.SCALAR, id=1)
        for tile in tla.range(tla.arch.block_idx(), slots // 128, tla.arch.block_num()):
            row = tile * 128
            tla.wait_flag(ids_free)
            tla.copy(tla.make_tensor(ids, layout), tla.make_tensor(addresses.ptr + row, layout))
            with tla.vec.func(mode="simt", thread_block_dim=128):
                lane, _, _ = tla.arch.thread_idx()
                rank = row + lane
                original = (rank // width) * width + perm[rank * 2]
                ranks[original] = rank if physical[rank] >= 0 else tla.Int32(-1)
                if tla.const_expr(emit_metadata):
                    if lane == 0:
                        table[tile] = tile
                        if tile == 0:
                            total[0] = tla.Int32(slots)
            tla.set_flag(ids_vready)
            tla.wait_flag(ids_vready)
            with tla.vec.func(mode="simd"):
                zero = tla.full(0, dtype=tla.Int32)
                for chunk in static_range(2):
                    segment = _vector_view(ids_v, chunk, 64)
                    segment.store(tla.max(segment.load(), zero))
            tla.set_flag(ids_sready)
            tla.wait_flag(ids_sready)
            for stage in static_range(5):
                if tla.const_expr(stage < 4):
                    even = stage % 2 == 0
                    read_bank = banks + (stage % 2) * 32 * 672
                    tla.wait_flag(free0 if even else free1)
                    _mode2_gather(read_bank, kv.ptr, ids + stage * 32, tla.Int32(32), False, tla.params.CachePolicy.DISABLE)
                    tla.set_flag(ready0 if even else ready1)
                if tla.const_expr(stage > 0):
                    prev = stage - 1
                    even_prev = prev % 2 == 0
                    write_bank = banks + (prev % 2) * 32 * 672
                    tla.wait_flag(ready0 if even_prev else ready1)
                    src = _matrix_tensor(tla.recast_ptr(write_bank, dtype=tla.UInt32), 32, 164, 168, 1, tla.arch.RowMajor)
                    dst = _matrix_tensor(tla.recast_ptr(records.ptr, dtype=tla.UInt32) + (row + prev * 32) * 164,
                                         32, 164, 164, 1, tla.arch.RowMajor)
                    tla.copy(dst, src)
                    tla.set_flag(free0 if even_prev else free1)
            tla.set_flag(ids_free)
        tla.wait_flag(ids_free)
        tla.wait_flag(free0)
        tla.wait_flag(free1)


def gather_ranks(kv, ordered, order, width, emit_metadata=True):
    slots = ordered.numel()
    output = torch.empty((slots, 656), device=kv.device, dtype=torch.uint8)
    inverse = torch.empty_like(ordered)
    table = ordered.new_empty((1, slots // 128)) if emit_metadata else ordered
    length = ordered.new_empty((1,)) if emit_metadata else ordered
    if order.dtype != torch.int64 or slots > 2**31 - 1:
        raise ValueError("Unexpected sparse sort permutation")
    args = (kv.view(torch.uint8), ordered, order.view(torch.int32), output, inverse, table, length)
    launch, bindings = launch_args(_EXECUTORS, (str(kv.device), slots, width, emit_metadata), kimi_ranked_dma_kernel,
                                  args, (), (slots, width, emit_metadata), NPU_ARCH)
    launch(*bindings, block_num=min(64, slots // 128))
    return output.view(-1, 128, 1, 656), inverse, table, length
