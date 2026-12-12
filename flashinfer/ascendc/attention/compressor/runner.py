"""Compressor ACLNN admission and typed package runner."""

from flashinfer.ascendc._runtime import native_admission
from flashinfer.jit.tensor_adapter import package_tensor_runner


def admission(recipe, signature):
    reasons = list(native_admission(recipe, signature))
    if reasons:
        return tuple(reasons)
    options = dict(signature.specializations)
    try:
        cmp_ratio = int(options["cmp_ratio"])
        coff = int(options["coff"])
        cache_mode = int(options["cache_mode"])
        grad_enabled = options["grad_enabled"].strip().lower() == "true"
    except (KeyError, TypeError, ValueError):
        return ("compressor requires cmp_ratio, coff, cache_mode and grad_enabled",)
    if coff not in (1, 2):
        return ("coff must be 1 or 2",)
    if cache_mode not in (1, 2):
        return ("cache_mode must be 1 or 2",)
    if cache_mode == 2 and coff != 1:
        return ("cache_mode=2 requires coff=1",)
    if cmp_ratio not in (2, 4, 8, 16, 32, 64, 128):
        return ("cmp_ratio must be one of 2, 4, 8, 16, 32, 64, 128",)
    if grad_enabled and cache_mode == 2:
        return ("grad_enabled=true is unsupported with cache_mode=2",)
    return ()


def make_runner(module, spec, recipe):
    return package_tensor_runner(module, recipe, spec=spec)
