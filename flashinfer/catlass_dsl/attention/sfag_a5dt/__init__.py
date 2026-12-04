"""Model-specialized CATLASS DSL SFAG for Ascend 950DT."""

__all__ = ["sparse_flash_attention_grad", "run_sfag"]


def __getattr__(name):
    if name in __all__:
        from . import sfag
        return getattr(sfag, name)
    raise AttributeError(name)
