"""Explicit eager Kimi packed-KV sparse attention; T is total queries across B sequences."""
import math

def _validate(q, kv, indices, table, lengths, offsets, counts, scale, causal):
    import torch
    if q.ndim != 3 or not 1 <= q.shape[0] <= 256 or q.shape[1] not in (6, 12, 96) or q.shape[2] != 576:
        raise ValueError("expected q[T,6|12|96,576], 1 <= T <= 256")
    t = q.shape[0]
    if q.dtype != torch.bfloat16 or kv.dtype != torch.uint8 or kv.ndim != 4 or tuple(kv.shape[1:]) != (128, 1, 656):
        raise ValueError("expected BF16 Q and uint8 KV[P,128,1,656]")
    if not 1 <= kv.shape[0] <= 524288 or table.ndim != 2 or not 1 <= table.shape[0] <= 64 or not 8 <= table.shape[1] <= 8192:
        raise ValueError("invalid physical pool or page table")
    b = table.shape[0]
    if tuple(indices.shape) != (t, 2048) or tuple(lengths.shape) != (b,) or tuple(offsets.shape) != (b + 1,) or tuple(counts.shape) != (t,):
        raise ValueError("expected indices[T,2048], lengths[B], offsets[B+1], counts[T]")
    metadata = indices, table, lengths, offsets, counts
    if any(x.dtype != torch.int32 for x in metadata):
        raise ValueError("sparse metadata must be int32")
    if any(x.device != q.device or not x.is_contiguous() for x in (q, kv, *metadata)):
        raise ValueError("all tensors must be contiguous and on the same device")
    if q.device.type in ("npu", "privateuseone"):
        import torch_npu
        if any(int(torch_npu.get_npu_format(x)) not in (0, 2) for x in (q, kv, *metadata)):
            raise ValueError("all NPU tensors must use flat ND/NCHW storage format")
    if type(causal) is not bool or type(scale) not in (float, int) or not math.isfinite(scale) or abs(scale) > 3.4028234663852886e38:
        raise ValueError("expected bool causal and finite FP32 scale")

def kimi_quant_sparse_flash_attention(q, kv, indices, table, lengths, offsets, counts, scale=576 ** -0.5,
                                      *, causal=True, backend="catlass_dsl", kernel_id=None):
    """Return BF16 attention[T,H,512] and FP32 max/sum[1,T,H].

    KV records contain FP8[512], BF16 RoPE[64], FP32 scales[4]. Offsets are
    nondecreasing cumulative TND query lengths, including zero-query sequences.
    counts specifies each query's valid sparse prefix, with trailing -1 padding.
    Valid indices must be unique and below that query's causal visible length;
    page table entries and KV lengths must address the supplied physical pool.
    Metadata values are caller preconditions and are not copied to CPU here.
    Empty queries return attention=0, max=-2e38, sum=1. No cross-rank merge is performed.
    Capture/replay and migrated-package performance are unverified.
    """
    from flashinfer.runtime.runner import run_operator
    from flashinfer.operators.attention.kimi_quant_sparse_flash_attention.operator import OP
    _validate(q, kv, indices, table, lengths, offsets, counts, scale, causal)
    tensors = q, kv, indices, table, lengths, offsets, counts
    return run_operator(OP, tensors, (*tensors, float(scale), causal), backend=backend, kernel_id=kernel_id,
                        specializations={"tensor_contract": "supported"})
