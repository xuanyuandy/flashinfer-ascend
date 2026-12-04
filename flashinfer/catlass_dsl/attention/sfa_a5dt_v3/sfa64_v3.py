"""Model-specialized, prepared Ascend 950DT SFA."""

import torch
import catlass.tla as tla
from .sfa64 import (
    DIM_QK, PIPELINE_SLOT_COUNT, TILE_S2, _SparseFlashAttentionKernel,
    _calculate_core_partition, _tla_tensor,
)
from .sfa64_v2 import _cached_compile
from .sfa64_v2 import _PagedOrPhysicalSFA, PreparedSFA as _V2Prepared
from .sfa_row_order import order_sfa_rows
from .map_compact import map_sfa_rows_compact
from .bucket_v3 import bucket_rows

if not hasattr(tla.arch, "warp_reduce_sync"):
    from .order_220 import map_rows_220 as map_sfa_rows_compact, bucket_rows_220 as bucket_rows


@tla.kernel
def sfa64_model_v3(
    output: tla.Tensor,
    query: tla.Tensor,
    key: tla.Tensor,
    indices: tla.Tensor,
    qr: tla.Tensor,
    kr: tla.Tensor,
    workspace: tla.Tensor,
    table: tla.Tensor,
    used: tla.Tensor,
    unused_f32: tla.Tensor,
    scale: tla.Float32,
    group_queries: tla.Constexpr[int],
    batch: tla.Constexpr[int],
    seq: tla.Constexpr[int],
    pages: tla.Constexpr[int],
    physical: tla.Constexpr[bool],
    stride: tla.Constexpr[int],
    tick_limit: tla.Constexpr[int],
):
    layout = "PHYSICAL" if physical else "PA_BSND"
    kernel = _PagedOrPhysicalSFA(
        64,
        2048,
        1,
        group_queries,
        tla.BFloat16,
        False,
        False,
        64,
        batch * seq,
        batch,
        "BSND",
        layout,
        3,
        True,
        seq,
        128,
        pages,
        pages * 128,
        False,
        True,
        stride,
        tick_limit,
    )
    kernel(
        output,
        query,
        key,
        indices,
        qr,
        kr,
        unused_f32,
        unused_f32,
        unused_f32,
        workspace,
        table,
        used,
        used,
        used,
        used,
        scale,
    )


def _query_schedule(batch, seq, capacity, group_queries):
    groups = (batch * seq + group_queries - 1) // group_queries
    stride = groups if capacity < seq + 2048 else 1
    ticks = 0
    if stride > 1 and seq % stride == 0:
        # The last lane has the most visible tokens in each query stripe.
        for end in range(stride, seq + 1, stride):
            visible = min(2048, max(0, capacity - seq + end))
            ticks += max(1, (visible + TILE_S2 - 1) // TILE_S2)
        ticks *= batch
    return stride, ticks


@tla.kernel
def sfa64_bsnd_training_v3(
    output: tla.Tensor, query: tla.Tensor, key: tla.Tensor, indices: tla.Tensor,
    qr: tla.Tensor, kr: tla.Tensor, maxima: tla.Tensor, sums: tla.Tensor,
    workspace: tla.Tensor, scale: tla.Float32, group_queries: tla.Constexpr[int],
    batch: tla.Constexpr[int], seq: tla.Constexpr[int], kv_seq: tla.Constexpr[int],
    stride: tla.Constexpr[int], ticks: tla.Constexpr[int],
):
    kernel = _SparseFlashAttentionKernel(
        64, 2048, 1, group_queries, tla.BFloat16, False, True, 64, batch * seq,
        batch, "BSND", "BSND", 3, True, seq, kv_seq, 1, kv_seq, False, False,
        stride, ticks,
    )
    # No sinks, page table, prefix lengths or used lengths in this specialization.
    # Their compile-time guards remove all accesses to these arguments.
    kernel(output, query, key, indices, qr, kr, maxima, maxima, sums, workspace,
           indices, indices, indices, indices, indices, scale)


def run_bsnd_training(query, key, indices, query_rope, key_rope, scale_value):
    batch, seq, heads, _ = query.shape
    with torch.npu.device(query.device):
        stream = torch.npu.current_stream(query.device)
        for tensor in (query, key, indices, query_rope, key_rope):
            tensor.record_stream(stream)
        cores = torch.npu.get_device_properties(query.device).cube_core_num
        output = torch.empty_like(query)
        # Each AIV writes its own 32 heads; expose BSND statistics as [B,1,S,64].
        maxima = torch.empty((batch * seq * 2, 32), dtype=torch.float32, device=query.device)
        sums = torch.empty_like(maxima)
        prefix = _launch_full_suffix(query, key, indices, query_rope, key_rope,
                                     output, maxima, sums, scale_value, cores)
        # Equal-length causal attention: rows in the prefix see only prefix KV.
        _, group_queries, blocks = _calculate_core_partition(prefix, heads, cores)
        stride, ticks = _query_schedule(batch, prefix, prefix, group_queries)
        workspace = query.new_empty((blocks * PIPELINE_SLOT_COUNT * TILE_S2, DIM_QK))
        args = tuple(_tla_tensor(x) for x in
                     (output[:, :prefix], query[:, :prefix], key[:, :prefix], indices[:, :prefix],
                      query_rope[:, :prefix], key_rope[:, :prefix], maxima[:2*prefix],
                      sums[:2*prefix], workspace))
        args += (tla.Float32(float(scale_value)),)
        constants = (group_queries, batch, prefix, prefix, stride, ticks)
        executor = _cached_compile(("bsnd_training_v3", query.device, constants),
                                   sfa64_bsnd_training_v3, args, constants)
        executor(*args, block_num=blocks)
        return output, maxima.view(batch, 1, seq, heads), sums.view(batch, 1, seq, heads)


def _launch_full_suffix(query, key, indices, query_rope, key_rope, output, maxima, sums, scale, cores):
    """Write eligible full top-k rows directly into the shared output buffers."""
    seq = query.shape[1]
    width = indices.shape[-1]
    suffix = ((seq - (width - 1)) // cores) * cores
    start = seq - suffix
    if scale <= 0 or start <= 0 or suffix < width:
        return seq

    # Flash Lab is optional for the source checkout. Its full-tile executor is
    # already included when the model uses the integration wheel.
    try:
        from flash_lab_dsl.operators._sparse_forward._full_kv_launch import launch_full, whole_sparse_rows
        from flash_lab_dsl.operators._sparse_forward._smla_launch import _i32_cached
    except ModuleNotFoundError as error:
        if error.name != "flash_lab_dsl":
            raise
        return seq
    rows = indices.view(seq, width)[start:]
    if not whole_sparse_rows(rows, start + 1, 1, seq):
        return seq

    content = key.view(seq, 512)
    rotary = key_rope.view(seq, 64)
    packed = torch.cat((content, rotary), dim=-1)
    launch_full(
        query[:, start:].view(-1, 512), content, packed, rows,
        _i32_cached([0, suffix], query.device), _i32_cached([0, seq], query.device),
        maxima.flatten(), output[:, start:].view(-1, 512), maxima[2*start:].flatten(),
        scale, 0, True, False,
        rotary=(query_rope[:, start:].view(-1, 64), rotary, rotary),
        sums=sums[2*start:].flatten(),
    )
    return start


class PreparedSFA(_V2Prepared):
    def _attention_constants(self, group_queries, batch, seq, pages):
        base = super()._attention_constants(group_queries, batch, seq, pages)
        return (*base, *_query_schedule(batch, seq, pages * 128, group_queries))

    attention_kernel = staticmethod(sfa64_model_v3)

    def _auto_mode(self, batch, seq, pages):
        if self.preprocess != "catlass":
            return super()._auto_mode(batch, seq, pages)
        capacity = pages * 128
        if capacity <= 1024:
            return "input"
        if capacity < 1048576 or self.tensors[1].shape[0] * 128 <= 1048576:
            return "mapped"
        if self.tensors[1].shape[0] * 128 > (1 << 24):
            return "physical"
        return "bucketed"

    @property
    def order_kernel(self):
        if self.mode == "mapped":
            return map_sfa_rows_compact
        if self.mode == "bucketed":
            return bucket_rows
        return order_sfa_rows


def prepare(*args, **kwargs):
    return PreparedSFA(*args, **kwargs)


def run(*args, **kwargs):
    return prepare(*args, **kwargs).run()
