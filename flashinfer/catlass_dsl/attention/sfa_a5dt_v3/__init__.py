"""Prepared and one-shot CATLASS DSL SFA for Ascend 950DT."""
from .layout import sparse_flash_attention

__all__ = ["PreparedSFA", "prepare", "run", "sparse_flash_attention"]


def __getattr__(name):
    if name in ("PreparedSFA", "prepare", "run"):
        from . import sfa64_v3
        return getattr(sfa64_v3, name)
    raise AttributeError(name)
