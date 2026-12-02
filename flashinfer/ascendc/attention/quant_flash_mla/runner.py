"""Adapt public quant_flash_mla arguments to the native two-mode ABI."""

from dataclasses import dataclass, replace

from flashinfer.jit.tensor_adapter import package_tensor_runner


def admission(recipe, signature):
    from flashinfer.ascendc._runtime import native_admission
    attrs = dict(signature.specializations)
    mode = int(attrs.get("attribute.quant_compute_mode", "2"))
    enabled = attrs.get("attribute.return_softmax_lse") == "True"
    if not enabled and signature.shapes[-1] != (0,):
        return ("disabled softmax_lse must have shape (0,)",)
    if not enabled:
        signature = replace(signature, shapes=signature.shapes[:-1] + ((1,),))
    reasons = native_admission(recipe, signature)
    if reasons:
        return reasons
    try:
        values = {}
        for parameter in recipe.attributes:
            value = attrs["attribute." + parameter.name]
            values[parameter.name] = (
                value == "True" if parameter.dtype == "bool" else
                int(value) if parameter.dtype == "int64" else
                float(value) if parameter.dtype == "float64" else value
            )
        recipe.validate_attributes(values)
    except (KeyError, ValueError, TypeError) as error:
        return (str(error),)
    return ()


@dataclass(frozen=True)
class QuantFlashMlaRunner:
    native: object

    def __call__(self, q, k_cache, q_descale, k_descale, block_table, cache_seqlens,
                 cu_seqlens_q, seqused_q, attn_mask, metadata, attn_out, softmax_lse,
                 **attributes):
        if not attributes["return_softmax_lse"]:
            softmax_lse = softmax_lse.new_empty((1,))
        return self.native(q, k_cache, q_descale, k_descale, block_table, cache_seqlens,
                           cu_seqlens_q, seqused_q, attn_mask, metadata, attn_out,
                           softmax_lse, **attributes)


def make_runner(module, spec, recipe):
    return QuantFlashMlaRunner(package_tensor_runner(module, recipe, spec=spec))