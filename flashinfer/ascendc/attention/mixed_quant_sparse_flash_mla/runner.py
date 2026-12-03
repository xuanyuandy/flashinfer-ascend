"""Bind arch22 QM2 CSA execution and map disabled LSE to a 1-element dummy buffer."""

from dataclasses import dataclass, replace

from flashinfer.ascendc._runtime import native_admission
from flashinfer.jit.tensor_adapter import package_tensor_runner


def admission(recipe, signature):
    attrs = dict(signature.specializations)
    enabled = attrs.get("attribute.return_softmax_lse") == "True"
    if not enabled:
        if signature.shapes[-1:] != ((0,),):
            return ("disabled softmax_lse output must have shape (0,)",)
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
class MixedQuantSparseFlashMlaRunner:
    native: object

    def __call__(self, *tensors, **attributes):
        if not attributes["return_softmax_lse"]:
            # Native kernel ignores lse when return_softmax_lse=False; preserve empty public out tensor.
            tensors = tensors[:-1] + (tensors[-1].new_empty((1,)),)
        return self.native(*tensors, **attributes)


def make_runner(module, spec, recipe):
    return MixedQuantSparseFlashMlaRunner(package_tensor_runner(module, recipe, spec=spec))
