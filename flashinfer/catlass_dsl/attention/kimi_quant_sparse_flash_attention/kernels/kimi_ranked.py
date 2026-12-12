"""Compact large pools after resolving the model's sparse slots on the vector cores."""
import torch


def use_ranked_cache(q, kv):
    threshold = 8 if q.shape[1] == 96 else 9
    return q.shape[1] in (6, 12, 96) and q.shape[0] <= 128 and kv.numel() >= threshold * 1024**3


def compact_records(kv, keys):
    """Restore sparse slots using integer ranks while keeping 656-byte records in read order."""
    ordered, order = torch.sort(keys, dim=-1)
    width = keys.shape[-1]
    ordered = ordered.flatten()
    if keys.device.type == 'npu':
        from .kimi_sorted_dma import gather_ranks

        records, inverse, new_table, new_length = gather_ranks(kv, ordered, order, width)
        return records, inverse.view_as(keys), new_table, new_length
    else:
        addresses = ordered.clamp_min(0)
        opts = dict(device=keys.device, dtype=torch.int32)
        ranks = torch.arange(ordered.numel(), **opts)
        inverse = torch.empty_like(ranks)
        inverse.view_as(keys).scatter_(-1, order, torch.where(ordered >= 0, ranks, -1).view_as(keys))
        new_table = torch.arange(ordered.numel() // 128, **opts).view(1, -1)
        new_length = torch.full((1,), ordered.numel(), **opts)
    records = kv.view(torch.uint8).view(-1, 656).index_select(0, addresses)
    return records.view(-1, 128, 1, 656), inverse.view_as(keys), new_table, new_length


def compact_cache(kv, indices, table, lengths, offsets, caps, causal):
    from .kimi_physical_keys import physical_keys

    return compact_records(kv, physical_keys(kv, indices, table, lengths, offsets, caps, causal))
