"""Shape and address checks shared by the two arch22 MoE scatter operators."""


def check_inputs(x, destination, indices, s, *, max_hidden):
    import torch

    if x.ndim != 2 or destination.ndim != 2 or x.shape[1] != destination.shape[1]:
        raise ValueError("x and destination must be matrices with the same hidden width")
    n, h = x.shape
    if not 1 <= h <= max_hidden or n < 1 or destination.shape[0] < 1:
        raise ValueError(f"positive row counts and hidden width in [1, {max_hidden}] are required")
    if max(x.numel(), destination.numel()) > 2**31 - 1:
        raise ValueError("scatter tensor offsets must fit in int32")
    if x.dtype not in (torch.float16, torch.bfloat16) or destination.dtype != x.dtype:
        raise ValueError("x and destination must share float16 or bfloat16 dtype")
    if indices.shape != (n,) or indices.dtype != torch.int32:
        raise ValueError("indices must be int32 with one entry per source row")
    if s is not None and (s.shape != (n,) or s.dtype != x.dtype):
        raise ValueError("s must have one scale per source row and match x dtype")
    if any(t.device != x.device for t in (destination, indices, s) if t is not None):
        raise ValueError("scatter tensors must share one device")


def check_indices(indices, rows):
    if ((indices < 0) | (indices >= rows)).any().item():
        raise ValueError("destination index out of bounds")
