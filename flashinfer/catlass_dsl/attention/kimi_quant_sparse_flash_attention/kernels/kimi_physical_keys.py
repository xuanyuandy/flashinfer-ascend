"""Resolve each original sparse slot once for the large physical-pool gather."""

import catlass.tla as tla
import torch

from .qsfa_addr64 import (
    NPU_ARCH, _clamp_row_count, _mode2_query_bounds, _mode2_resolve_records, _vector_layout, _vector_tensor,
)
from .qsfa_launch import launch_args

_EXECUTORS = {}


@tla.kernel
def kimi_physical_keys_kernel(
    indices: tla.Tensor, table: tla.Tensor, offsets: tla.Tensor, lengths: tla.Tensor,
    caps: tla.Tensor, keys: tla.Tensor, tokens: tla.Int32, batch: tla.Int32, span: tla.Int32,
    pages: tla.Int32, table_width: tla.Constexpr[int], width: tla.Constexpr[int],
    has_caps: tla.Constexpr[bool], causal: tla.Constexpr[bool], compact_slots: tla.Constexpr[bool] = False,
):
    with tla.vector():
        u = tla.AddressSpace.ub
        ids = tla.allocate(width, tla.Int32, u, 256)
        lookup = tla.allocate(table_width, tla.Int32, u, 256)
        result = tla.allocate(width, tla.UInt32, u, 256)
        holes = tla.allocate(64, tla.Int32, u, 256)
        load = tla.flag('keys_input_ready', tla.arch.MTE2, tla.arch.VECTOR, id=0)
        input_free = tla.flag('keys_input_free', tla.arch.VECTOR, tla.arch.MTE2, id=0)
        store = tla.flag('keys_output_ready', tla.arch.VECTOR, tla.arch.MTE3, id=0)
        output_free = tla.flag('keys_output_free', tla.arch.MTE3, tla.arch.VECTOR, id=0)
        if tla.const_expr(compact_slots):
            checked = tla.flag('keys_checked', tla.arch.VECTOR, tla.arch.SCALAR, id=0)
            moved = tla.flag('keys_moved', tla.arch.SCALAR, tla.arch.VECTOR, id=0)
        tla.set_flag(input_free)
        tla.set_flag(output_free)
        slots = _vector_layout(width, 1)
        page_layout = _vector_layout(table_width, 1)
        for row in tla.range(tla.arch.block_idx(), tokens, tla.arch.block_num()):
            seq, visible = _mode2_query_bounds(row, offsets, lengths, batch, span, table_width, causal, True)
            count = _clamp_row_count(caps[row], width) if has_caps else None
            tla.wait_flag(input_free)
            tla.copy(tla.make_tensor(ids, slots), tla.make_tensor(indices.ptr + row * width, slots))
            tla.copy(tla.make_tensor(lookup, page_layout), tla.make_tensor(table.ptr + seq * table_width, page_layout))
            tla.set_flag(load)
            tla.wait_flag(load)
            tla.wait_flag(output_free)
            _mode2_resolve_records(ids, lookup, result, None, count, visible, pages, width, False, holes)
            tla.set_flag(input_free)
            if tla.const_expr(compact_slots):
                tla.set_flag(checked)
                tla.wait_flag(checked)
                if _vector_tensor(holes, 64, 1)[0] != 0:
                    physical = _vector_tensor(tla.recast_ptr(result, dtype=tla.Int32), width, 1)
                    write = tla.Int32(0)
                    for read in tla.range(width):
                        entry = physical[read]
                        if entry != -1:
                            physical[write] = entry
                            write = write + 1
                    for tail in tla.range(write, width):
                        physical[tail] = tla.Int32(-1)
                    tla.set_flag(moved)
                    tla.wait_flag(moved)
            tla.set_flag(store)
            tla.wait_flag(store)
            signed = tla.recast_ptr(result, dtype=tla.Int32)
            tla.copy(tla.make_tensor(keys.ptr + row * width, slots), tla.make_tensor(signed, slots))
            tla.set_flag(output_free)
        tla.wait_flag(input_free)
        tla.wait_flag(output_free)


def physical_keys(kv, indices, table, lengths, offsets, caps, causal, compact_slots=False):
    tokens, width = indices.shape[0], indices.shape[-1]
    batch, table_width = table.shape
    keys = torch.empty((tokens, width), device=indices.device, dtype=torch.int32)
    tensors = (indices, table, lengths if offsets is None else offsets, lengths,
               lengths if caps is None else caps, keys)
    scalars = (tla.Int32(tokens), tla.Int32(batch), tla.Int32(tokens // batch if offsets is None else 0),
               tla.Int32(kv.shape[0]))
    constants = (table_width, width, caps is not None, causal, compact_slots)
    executor, args = launch_args(_EXECUTORS, (str(indices.device), constants), kimi_physical_keys_kernel,
                                 tensors, scalars, constants, NPU_ARCH, 32)
    executor(*args, block_num=min(tokens, 64))
    return keys
