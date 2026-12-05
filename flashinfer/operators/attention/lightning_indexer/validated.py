"""Device model detection for LightningIndexer dispatch."""

from functools import lru_cache


@lru_cache(maxsize=64)
def device_sku(device):
    import torch

    if torch.device(device).type != "npu":
        return ""
    return torch.npu.get_device_name(device).partition("_")[0]
