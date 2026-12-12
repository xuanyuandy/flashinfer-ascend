"""Warm, flat GM bindings for the Catlass DSL 2.2.1 launch ABI."""
from importlib.metadata import version
import catlass.tla as tla
from catlass.tla.runtime import from_dlpack
import torch
import torch_npu
_SUPPORTED = version('ascend-catlass-dsl') == '2.2.1'


def typed_binding(tensor):
    return from_dlpack(
        tensor, layout_tag=tla.arch.RowMajor, origin_shape=(tensor.numel(),)
    ).mark_layout_dynamic()


class FlatBinding:
    __slots__ = ('tensor',)

    def __init__(self, tensor):
        self.tensor = tensor

    def build_memref_launch_fields(self):
        # data_ptr() already includes the current view's storage offset.
        tensor = self.tensor
        ptr, n = tensor.data_ptr(), tensor.numel()
        return (ptr, ptr, 0, n, 1, 1, 1, 1, 1, 1, 1, n, 1)


def warm_binding(tensor):
    # Preserve the DLPack export checks for subclasses, non-base NPU formats,
    # autograd/views and layouts outside the measured inference path.
    if (type(tensor) is torch.Tensor and tensor.device.type == 'npu'
            and tensor.layout is torch.strided and tensor.is_contiguous()
            and not tensor.requires_grad and not tensor.is_conj() and not tensor.is_neg()
            and torch_npu.get_npu_format(tensor) in (0, 2)):
        return FlatBinding(tensor)
    return typed_binding(tensor)


from copy import copy
from dataclasses import replace
from functools import lru_cache
import hashlib
import os
from pathlib import Path
from struct import Struct

_POINTERS = Struct('<QQ')
_INTEGER = Struct('<i')
_FLOAT = Struct('<f')
_PREPARED_PLANS = {}


class _PayloadArgument:
    @staticmethod
    def generate_launch_payload(args):
        return args[0]


def _scalar_key(scalars):
    values = []
    for value in scalars:
        if type(value) is tla.Int32:
            values.append((0, _INTEGER.pack(value.value)))
        elif type(value) is tla.Float32:
            values.append((1, _FLOAT.pack(value.value)))
        else:
            return None
    return tuple(values)


class _LaunchPlan:
    def __init__(self, compiled, count):
        self.binder = compiled.execution_args
        runs = self.binder.abi_packer.memref_runs
        if (len(runs) != count or {r.logical_index for r in runs} != set(range(count))
                or any(r.value_indices is not None and tuple(r.value_indices[:2]) != (0, 1) for r in runs)):
            raise ValueError('Unsupported flat launch ABI')
        self.offsets = tuple(r.start for r in sorted(runs, key=lambda r: r.logical_index))
        self.shapes = {}
        self.metadata = _batch_operator()
        self.executor = copy(compiled._get_executor())
        self.executor.jit_module = replace(self.executor.jit_module, execution_args=_PayloadArgument())

    def prepare_tensors(self, tensors, scalars):
        if not all(type(tensor) is torch.Tensor for tensor in tensors):
            return None
        scalar_key = _scalar_key(scalars)
        if scalar_key is None:
            return None
        fields = self.metadata(tensors)
        if len(fields) != 2 * len(tensors):
            return None
        key = (scalar_key, tuple(fields[1::2]))
        template = self.shapes.get(key)
        if template is None:
            bindings = tuple(FlatBinding(tensor) for tensor in tensors)
            reference = self.binder.generate_launch_payload(bindings + scalars)
            template = bytearray(reference)
            for offset, pointer in zip(self.offsets, fields[::2]):
                if _POINTERS.unpack_from(reference, offset) != (pointer, pointer):
                    return None
                _POINTERS.pack_into(template, offset, 0, 0)
            if len(self.shapes) >= 16:
                self.shapes.clear()
            self.shapes[key] = bytes(template)
            return self.executor, (reference,)
        payload = bytearray(template)
        for offset, pointer in zip(self.offsets, fields[::2]):
            _POINTERS.pack_into(payload, offset, pointer, pointer)
        return self.executor, (bytes(payload),)


_META_SOURCE = r"""/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <ATen/ATen.h>
#include <torch/library.h>
#include <cstdint>
#include <vector>
#include "torch_npu/csrc/core/npu/NPUFormat.h"

namespace
{
std::vector<int64_t> flat_metadata(at::TensorList tensors)
{
    std::vector<int64_t> result;
    result.reserve(2 * tensors.size());
    for (const auto &tensor : tensors)
    {
        if (tensor.device().type() != c10::DeviceType::PrivateUse1 || tensor.layout() != c10::kStrided ||
            !tensor.is_contiguous() || tensor.requires_grad() || tensor.is_conj() || tensor.is_neg())
        {
            return {};
        }
        const int64_t format = at_npu::native::get_npu_format(tensor);
        if (format != 0 && format != 2)
        {
            return {};
        }
        result.push_back(static_cast<int64_t>(reinterpret_cast<uintptr_t>(tensor.data_ptr())));
        result.push_back(tensor.numel());
    }
    return result;
}
} // namespace

TORCH_LIBRARY(QSFA_META_NS, m) { m.def("flat(Tensor[] tensors) -> int[]"); }

TORCH_LIBRARY_IMPL(QSFA_META_NS, CompositeExplicitAutograd, m) { m.impl("flat", &flat_metadata); }
"""

@lru_cache(maxsize=1)
def _batch_operator():
    # This helper only reads host Tensor metadata. Device submission remains in
    # Catlass; every invocation validates all current formats and pointers anew.
    from torch.utils.cpp_extension import load

    signature = hashlib.sha256((_META_SOURCE + torch.__version__ + torch_npu.__version__).encode()).hexdigest()[:12]
    namespace = 'qsfa_launch_meta_' + signature
    npu = Path(torch_npu.__file__).resolve().parent
    directory = Path(os.environ.get('TORCH_EXTENSIONS_DIR', Path.home() / '.cache/torch_extensions')) / namespace
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / 'metadata.cpp'
    content = _META_SOURCE.replace('QSFA_META_NS', namespace)
    if not source.exists() or source.read_text(encoding='utf-8') != content:
        source.write_text(content, encoding='utf-8', newline='\n')
    includes = [str(npu / 'include'), str(npu.parent)]
    cann = os.environ.get('ASCEND_HOME_PATH')
    if cann:
        includes.append(str(Path(cann) / 'include'))
    load(name=namespace, sources=[str(source)], extra_include_paths=includes,
         extra_cflags=['-O3', '-std=c++20'],
         extra_ldflags=['-L' + str(npu / 'lib'), '-ltorch_npu', '-Wl,-rpath,' + str(npu / 'lib')],
         build_directory=str(directory), is_python_module=False, verbose=False)
    return getattr(torch.ops, namespace).flat.default


def launch_args(cache, key, kernel, tensors, scalars, constants, arch, limit=None):
    cached = cache.get(key)
    if cached is not None:
        executor, bind = cached
        if _SUPPORTED and bind is warm_binding:
            if executor not in _PREPARED_PLANS:
                if len(_PREPARED_PLANS) >= 16:
                    _PREPARED_PLANS.clear()
                try:
                    plan = _LaunchPlan(executor, len(tensors))
                except (AttributeError, TypeError, ValueError):
                    plan = None
                _PREPARED_PLANS[executor] = plan
            plan = _PREPARED_PLANS[executor]
            if plan is not None:
                prepared = plan.prepare_tensors(tensors, scalars)
                if prepared is not None:
                    return prepared
        return executor, tuple(map(bind, tensors)) + scalars

    typed = tuple(map(typed_binding, tensors))
    args = typed + scalars
    executor = tla.compile(kernel, *args, *constants, options=arch)
    # Check the installed layout at every new specialization before enabling it.
    fast = _SUPPORTED and all(
        callable(getattr(binding, 'build_memref_launch_fields', None)) and
        binding.build_memref_launch_fields() == FlatBinding(tensor).build_memref_launch_fields()
        for tensor, binding in zip(tensors, typed)
    )
    if limit is not None and len(cache) >= limit:
        cache.clear()
    cache[key] = (executor, warm_binding if fast else typed_binding)
    return executor, args
