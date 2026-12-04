"""Model-specialized CATLASS DSL SMLAG for Ascend 950DT."""

__all__ = ["sparse_flash_mla_grad", "run_smlag"]


def __getattr__(name):
    if name in __all__:
        from . import smlag
        return getattr(smlag, name)
    raise AttributeError(name)
