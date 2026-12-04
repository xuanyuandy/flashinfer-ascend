"""Prepared and one-shot CATLASS SFA on Ascend 950DT. See V2.md."""

from collections import OrderedDict
from threading import Lock

import torch
import catlass.tla as tla
from catlass.tla.runtime import from_dlpack
from .sfa_row_order import order_sfa_rows
from .sfa64 import (
    _SparseFlashAttentionKernel,
    _calculate_core_partition,
    _placeholder,
    _tla_tensor,
    DIM_QK,
    PIPELINE_SLOT_COUNT,
    TILE_S2,
    NPU_ARCH,
)


class _PagedOrPhysicalSFA(_SparseFlashAttentionKernel):
    @tla.jit
    def _kv_address(self, key, table, cu, batch, kv_idx):
        token = kv_idx
        if tla.const_expr(self.layout_kv == "PA_BSND"):
            page = tla.as_numeric(table[batch, kv_idx // self.kv_seq])
            token = page * self.kv_seq + kv_idx % self.kv_seq
        return token


@tla.kernel
def sfa64_model_v2(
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


_EXECUTORS = OrderedDict()
_COMPILE_LOCK = Lock()


def _cached_compile(key, kernel, arguments, constants):
    with _COMPILE_LOCK:
        executor = _EXECUTORS.get(key)
        if executor is None:
            executor = tla.compile(kernel, *arguments, *constants, options=NPU_ARCH)
            _EXECUTORS[key] = executor
            if len(_EXECUTORS) > 64:
                _EXECUTORS.popitem(last=False)
        _EXECUTORS.move_to_end(key)
        return executor


def _validate(q, k, v, ids, table, qr, kr, used):
    if (
        q.ndim != 4
        or q.shape[-2:] != (64, 512)
        or q.dtype != torch.bfloat16
        or q.device.type != "npu"
    ):
        raise ValueError("expected BF16 [B,S1,64,512] query on NPU")
    b, seq = q.shape[:2]
    if not b or not seq or k.ndim != 4 or k.shape[1:] != (128, 1, 512) or not k.shape[0]:
        raise ValueError("expected a nonempty batch and page-128 KV pool")
    if (
        qr.shape != (*q.shape[:-1], 64)
        or kr.shape != (*k.shape[:-1], 64)
        or any(t.dtype != q.dtype for t in (k, qr, kr))
    ):
        raise ValueError("expected BF16 KV and separate 64-dimensional Q/K RoPE")
    if v is not None and (
        v.data_ptr() != k.data_ptr()
        or v.shape != k.shape
        or v.stride() != k.stride()
        or v.dtype != k.dtype
        or v.device != k.device
    ):
        raise ValueError("value must be None or alias key with identical layout")
    if (
        ids.shape != (b, seq, 1, 2048)
        or table.ndim != 2
        or table.shape[0] != b
        or table.shape[1] < 1
        or used.shape != (b,)
    ):
        raise ValueError("invalid sparse index, page-table, or KV-length shape")
    if any(t.dtype != torch.int32 for t in (ids, table, used)):
        raise ValueError("indices, page table and used KV lengths must be int32")
    if any(t.device != q.device or not t.is_contiguous() for t in (q, k, qr, kr, table, used, ids)):
        raise ValueError("inputs must be contiguous and on one device")


def _signature(t):
    return (t.data_ptr(), t.shape, t.stride(), t.dtype, t.device)


def _sorted_rows(ids, table, used, batch_offsets, query_offsets, pool_rows):
    # Only valid, visible logical tokens enter the sorted prefix. Clamp padding
    # before reading the page map, including fully masked right-down causal rows.
    logical = ids.clamp(0, table.shape[1] * 128 - 1)
    flat_pages = (logical // 128 + batch_offsets).flatten()
    page = table.flatten().index_select(0, flat_pages).view_as(ids)
    rows = page * 128 + logical % 128
    visible = used.view(-1, 1, 1, 1) + query_offsets
    padding = (ids < 0) | (ids >= visible) | (rows < 0)
    # In the model range every row id and the padding sentinel are exact in FP32.
    # Sort values directly. The attention kernel consumes physical row ids and
    # thus needs neither the permutation nor a second per-token page lookup.
    sentinel = pool_rows
    keys = rows.masked_fill(padding, sentinel)
    if pool_rows <= 2**24:
        sorted_rows = torch.sort(keys.float(), dim=-1).values.int()
    else:
        sorted_rows = torch.sort(keys, dim=-1).values
    return sorted_rows.masked_fill_(sorted_rows == sentinel, -1)


class PreparedSFA:
    """Fixed storage, fresh output per call. Rebuild the plan on storage or stream change."""

    attention_kernel = staticmethod(sfa64_model_v2)
    order_kernel = staticmethod(order_sfa_rows)

    def _attention_constants(self, group_queries, batch, seq, pages):
        return (group_queries, batch, seq, pages, self.mode != "input")

    def _auto_mode(self, batch, seq, pages):
        return "physical" if pages * 128 >= 1048576 else "input"

    def __init__(
        self,
        query,
        key,
        value,
        sparse_indices,
        *,
        block_table,
        query_rope,
        key_rope,
        seqused_kv,
        scale_value,
        order="auto",
        preprocess="catlass"
    ):
        _validate(query, key, value, sparse_indices, block_table, query_rope, key_rope, seqused_kv)
        if order not in ("auto", "input", "physical", "physical_rows"):
            raise ValueError("order must be auto, input, physical or physical_rows")
        if preprocess not in ("catlass", "cann"):
            raise ValueError("preprocess must be catlass or cann")
        self.query = query
        self.indices, self.table, self.used = sparse_indices, block_table, seqused_kv
        self.tensors = (query, key, sparse_indices, block_table, query_rope, key_rope, seqused_kv)
        self.signatures = tuple(_signature(t) for t in self.tensors)
        self.mode = order
        self.preprocess = preprocess
        pages = block_table.shape[1]
        if order == "auto":
            self.mode = self._auto_mode(query.shape[0], query.shape[1], pages)
        self.pool_rows = key.shape[0] * 128
        if self.pool_rows > 2147483647 or block_table.numel() > 2147483647:
            raise ValueError("physical row ids and page-table offsets must fit in int32")
        self.device = query.device
        self.stream = torch.npu.current_stream(self.device)
        self.lock = Lock()
        batch, seq = query.shape[:2]
        _, group_queries, self.blocks = _calculate_core_partition(
            batch * seq, 64, torch.npu.get_device_properties(self.device).cube_core_num
        )
        with torch.npu.device(self.device):
            for t in self.tensors:
                t.record_stream(self.stream)
            input_rows = sparse_indices.view(-1, 2048)
            attention_rows = input_rows
            if self.mode in ("physical", "mapped", "bucketed") and preprocess == "catlass":
                self.ordered_rows = torch.empty_like(input_rows)
                attention_rows = self.ordered_rows
                views = (self.ordered_rows, input_rows, block_table, seqused_kv.view(-1, 1))
                self.order_args = tuple(
                    from_dlpack(x, layout_tag=tla.arch.RowMajor, origin_shape=tuple(x.shape))
                    for x in views
                )
                self.order_blocks = min(
                    batch * seq, 2 * torch.npu.get_device_properties(self.device).cube_core_num
                )
                order_constants = (batch, seq, pages)
                self.order_executor = _cached_compile(
                    (type(self), self.mode, "order", self.device, order_constants),
                    self.order_kernel,
                    self.order_args,
                    order_constants,
                )
            elif self.mode == "physical":
                self.batch_offsets = (
                    torch.arange(batch, dtype=torch.int32, device=self.device).view(-1, 1, 1, 1)
                    * pages
                )
                self.query_offsets = (
                    torch.arange(seq, dtype=torch.int32, device=self.device) + 1 - seq
                ).view(1, -1, 1, 1)
            workspace = torch.empty(
                (self.blocks * PIPELINE_SLOT_COUNT * TILE_S2, DIM_QK),
                device=self.device,
                dtype=query.dtype,
            )
            self.workspace = workspace
            self.qk = tuple(_tla_tensor(t) for t in (query, key))
            self.bound_indices = _tla_tensor(attention_rows)
            self.tail = tuple(
                _tla_tensor(t)
                for t in (
                    query_rope,
                    key_rope,
                    workspace,
                    block_table,
                    seqused_kv,
                    _placeholder(self.device, torch.float32),
                )
            ) + (tla.Float32(float(scale_value)),)
            constants = self._attention_constants(group_queries, batch, seq, pages)
            cache_key = (type(self), "attention", self.device, key.shape[0], constants)
            # The output has the same ABI as Q. Compilation reads its metadata only.
            self.executor = _cached_compile(
                cache_key,
                self.attention_kernel,
                (self.qk[0], *self.qk, self.bound_indices, *self.tail),
                constants,
            )

    def run(self):
        """Read current buffer contents and enqueue attention on the preparation stream."""
        if torch.npu.current_stream(self.device) != self.stream:
            raise RuntimeError("prepare a separate SFA plan on the calling stream")
        if any(_signature(t) != s for t, s in zip(self.tensors, self.signatures)):
            raise ValueError("prepared input storage or layout changed; prepare it again")
        with self.lock, torch.npu.device(self.device):
            index_arg = self.bound_indices
            if self.mode in ("physical", "mapped", "bucketed") and self.preprocess == "catlass":
                self.order_executor(*self.order_args, block_num=self.order_blocks)
            elif self.mode == "physical":
                rows = _sorted_rows(
                    self.indices,
                    self.table,
                    self.used,
                    self.batch_offsets,
                    self.query_offsets,
                    self.pool_rows,
                )
                index_arg = _tla_tensor(rows.view(-1, 2048))
            output = torch.empty_like(self.query)
            self.executor(
                _tla_tensor(output), *self.qk, index_arg, *self.tail, block_num=self.blocks
            )
            empty = torch.empty(0, device=self.device, dtype=torch.float32)
            return output, empty, empty


def prepare(*args, **kwargs):
    return PreparedSFA(*args, **kwargs)


def run(*args, **kwargs):
    """One-shot API, accepting the same model inputs as prepare()."""
    return prepare(*args, **kwargs).run()
