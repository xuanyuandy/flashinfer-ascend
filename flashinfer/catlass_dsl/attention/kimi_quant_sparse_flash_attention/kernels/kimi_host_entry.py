"""Complete native Kimi host orchestration; all device launches remain Catlass-owned."""
from copy import copy
from dataclasses import replace
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import struct

import catlass.tla as tla
import torch
import torch_npu

from .qsfa_addr64 import NPU_ARCH, _cube_cores
from .qsfa_launch import FlatBinding, _SUPPORTED, typed_binding
from .qsfa_submit import _PayloadArgument


class _Probe:
    def __init__(self, tensor, value):
        self.tensor, self.value = tensor, value

    def build_memref_launch_fields(self):
        fields = list(FlatBinding(self.tensor).build_memref_launch_fields())
        fields[3] = fields[11] = self.value
        return tuple(fields)


def _patch_slots(reference, changed, marker):
    positions = []
    start = 0
    while True:
        start = changed.find(marker, start)
        if start == -1:
            break
        if reference[start:start + len(marker)] != marker:
            positions.append(start)
        start += len(marker)
    restored = bytearray(changed)
    for position in positions:
        restored[position:position + len(marker)] = reference[position:position + len(marker)]
    if bytes(restored) != reference:
        raise ValueError("Unsupported flat ABI: nonlocal descriptor change")
    return positions


def _build(stage, tensors, values, constants):
    from .kimi_physical_keys import kimi_physical_keys_kernel
    from .kimi_sorted_dma import kimi_ranked_dma_kernel
    from .kimi_fused_ranked import kimi_fused_ranked_kernel
    from .qsfa_kimi import kimi_attention_kernel
    from .qsfa_kimi_96 import kimi_attention_kernel as kernel96

    kernels = dict(keys=kimi_physical_keys_kernel, gather=kimi_ranked_dma_kernel, fused=kimi_fused_ranked_kernel,
                   attention=kimi_attention_kernel, attention96=kernel96)
    bool_indices = dict(keys=(2, 3, 4), gather=(2,), fused=(2, 3, 4), attention=(2, 3, 5, 6), attention96=(2, 3, 4, 6))
    constants = tuple(bool(value) if index in bool_indices[stage] else int(value)
                      for index, value in enumerate(constants))
    scalars = tuple(tla.Float32(value) if stage.startswith("attention") and index == 0
                    else tla.Int32(int(value)) for index, value in enumerate(values))
    typed = tuple(map(typed_binding, tensors))
    bindings = tuple(map(FlatBinding, tensors))
    if not _SUPPORTED or any(t.build_memref_launch_fields() != b.build_memref_launch_fields()
                             for t, b in zip(typed, bindings, strict=True)):
        raise ValueError("Native complete entry requires checked Catlass 2.2.1 flat bindings")
    compiled = tla.compile(kernels[stage], *(typed + scalars + constants), options=NPU_ARCH)
    binder = compiled.execution_args
    reference = binder.generate_launch_payload(bindings + scalars)
    runs = sorted(binder.abi_packer.memref_runs, key=lambda run: run.logical_index)
    if (len(runs) != len(tensors) or [r.logical_index for r in runs] != list(range(len(tensors)))
            or any(r.value_indices is not None and tuple(r.value_indices[:2]) != (0, 1) for r in runs)):
        raise ValueError("Unsupported native flat pointer ABI")
    pointers, sizes, scalar_slots = [], [], []
    template = bytearray(reference)
    for index, (run, tensor) in enumerate(zip(runs, tensors, strict=True)):
        pointer = tensor.data_ptr()
        if struct.unpack_from("<QQ", reference, run.start) != (pointer, pointer):
            raise ValueError("Flat pointer provenance differs from public serializer")
        pointers.append(run.start)
        struct.pack_into("<QQ", template, run.start, 0, 0)
        probe_value = 0x1546372810293140 + index
        changed = list(bindings + scalars)
        changed[index] = _Probe(tensor, probe_value)
        payload = binder.generate_launch_payload(tuple(changed))
        slots = _patch_slots(reference, payload, struct.pack("<Q", probe_value))
        sizes.append(slots)
        for slot in slots:
            struct.pack_into("<Q", template, slot, 0)
    for index, scalar in enumerate(scalars):
        floating = type(scalar) is tla.Float32
        value = 123.125 if floating else 0x31527340 + index
        changed = list(bindings + scalars)
        changed[len(tensors) + index] = tla.Float32(value) if floating else tla.Int32(value)
        payload = binder.generate_launch_payload(tuple(changed))
        slots = _patch_slots(reference, payload, struct.pack("<f" if floating else "<i", value))
        scalar_slots.append(slots)
        for slot in slots:
            template[slot:slot + 4] = bytes(4)
    # Prove reconstruction before this plan can submit a single device task.
    rebuilt = bytearray(template)
    for tensor, pointer, slots in zip(tensors, pointers, sizes, strict=True):
        struct.pack_into("<QQ", rebuilt, pointer, tensor.data_ptr(), tensor.data_ptr())
        for slot in slots:
            struct.pack_into("<Q", rebuilt, slot, tensor.numel())
    for scalar, slots in zip(scalars, scalar_slots, strict=True):
        for slot in slots:
            struct.pack_into("<f" if type(scalar) is tla.Float32 else "<i", rebuilt, slot, scalar.value)
    if bytes(rebuilt) != reference:
        raise ValueError("Native plan differs from original public launch serialization")
    executor = copy(compiled._get_executor())
    executor.jit_module = replace(executor.jit_module, execution_args=_PayloadArgument())
    return executor, bytes(template), sizes, pointers, scalar_slots, _cube_cores(tensors[0].device)


_SOURCE = r"""/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace py = pybind11;

namespace
{
using Tensors = std::vector<at::Tensor>;

bool flat(const at::Tensor &tensor)
{
    if (tensor.device().type() != c10::DeviceType::PrivateUse1 || tensor.layout() != c10::kStrided ||
        !tensor.is_contiguous() || tensor.requires_grad() || tensor.is_conj() || tensor.is_neg())
    {
        return false;
    }
    const auto format = at_npu::native::get_npu_format(tensor);
    return format == 0 || format == 2;
}

struct Plan
{
    py::object executor;
    std::string bytes;
    std::vector<std::vector<size_t>> sizes;
    std::vector<size_t> pointers;
    std::vector<std::vector<size_t>> scalars;
    int64_t cores;

    explicit Plan(const py::tuple &value)
        : executor(value[0]), bytes(value[1].cast<std::string>()),
          sizes(value[2].cast<std::vector<std::vector<size_t>>>()), pointers(value[3].cast<std::vector<size_t>>()),
          scalars(value[4].cast<std::vector<std::vector<size_t>>>()), cores(value[5].cast<int64_t>())
    {
        for (auto offset : pointers)
        {
            if (offset + 16 > bytes.size())
            {
                throw py::value_error("Invalid pointer patch offset");
            }
        }
        for (const auto &offsets : sizes)
        {
            for (auto offset : offsets)
            {
                if (offset + 8 > bytes.size())
                {
                    throw py::value_error("Invalid size patch offset");
                }
            }
        }
        for (const auto &offsets : scalars)
        {
            for (auto offset : offsets)
            {
                if (offset + 4 > bytes.size())
                {
                    throw py::value_error("Invalid scalar patch offset");
                }
            }
        }
    }
};

class Runner
{
  public:
    explicit Runner(py::object build) : build_(std::move(build)) {}

    py::object run(const at::Tensor &q, const at::Tensor &original_kv, const at::Tensor &original_ids,
                   const at::Tensor &original_table, const at::Tensor &original_lengths,
                   const std::optional<at::Tensor> &offsets, const std::optional<at::Tensor> &caps, double scale,
                   bool causal)
    {
        // A rejected fast-path descriptor reaches the original Python validator.
        // No device allocation or submission has occurred at this point.
        if (q.dim() != 3 || q.scalar_type() != at::kBFloat16 || q.size(2) != 576 ||
            (q.size(1) != 6 && q.size(1) != 12 && q.size(1) != 96) || original_kv.dim() != 4 ||
            original_kv.size(1) != 128 || original_kv.size(2) != 1 || original_kv.size(3) != 656 ||
            (original_kv.scalar_type() != at::kByte && original_kv.scalar_type() != at::kFloat8_e4m3fn) ||
            original_table.dim() != 2 || original_table.size(0) < 1 || original_table.size(0) > 64 ||
            original_table.size(1) < 1 || original_table.size(1) > 8192)
        {
            return py::none();
        }
        const int64_t tokens = q.size(0), heads = q.size(1), batch = original_table.size(0);
        if (tokens < 1 || (!offsets && tokens % batch) || original_lengths.dim() != 1 ||
            original_lengths.size(0) != batch || (offsets && (offsets->dim() != 1 || offsets->size(0) != batch + 1)) ||
            (caps && !((caps->dim() == 1 && caps->size(0) == tokens) ||
                       (caps->dim() == 2 && caps->size(0) == tokens && caps->size(1) == 1))) ||
            (original_ids.dim() != 2 && original_ids.dim() != 3) || original_ids.size(0) != tokens ||
            (original_ids.dim() == 3 && original_ids.size(1) != 1))
        {
            return py::none();
        }
        const auto width = original_ids.size(-1);
        if (width == 0 || original_kv.size(0) == 0 || (width != 512 && width != 1024 && width != 1536 && width != 2048))
        {
            return py::none();
        }
        Tensors metadata{original_ids, original_table, original_lengths};
        if (offsets)
        {
            metadata.push_back(*offsets);
        }
        if (caps)
        {
            metadata.push_back(*caps);
        }
        if (!flat(q) || !flat(original_kv) || q.device() != original_kv.device())
        {
            return py::none();
        }
        for (const auto &tensor : metadata)
        {
            if (tensor.scalar_type() != at::kInt || tensor.device() != q.device() || !flat(tensor))
            {
                return py::none();
            }
        }

        // Tensor handles are local to this invocation. No input, workspace or
        // output is retained by the immutable launch-plan cache.
        auto kv = original_kv.view(at::kByte);
        auto ids = original_ids;
        auto table = original_table;
        auto lengths = original_lengths;
        auto query_offsets = offsets;
        bool ranked = tokens <= 128 && original_kv.numel() >= (heads == 96 ? 8LL : 9LL) * 1024 * 1024 * 1024;
        if (tokens == 32 && heads == 6 && table.size(1) == 2048)
        {
            ranked = false;
        }
        const bool compact_ranks = ranked && heads != 96;
        bool pre_resolved_96 = false;
        if (ranked && heads == 96)
        {
            auto keys = at::empty({tokens, width}, original_ids.options());
            launch("keys",
                   {ids, table, query_offsets ? *query_offsets : lengths, lengths, caps ? *caps : lengths, keys},
                   {double(tokens), double(batch), double(query_offsets ? 0 : tokens / batch), double(kv.size(0))},
                   {table.size(1), width, bool(caps), causal, false}, std::min<int64_t>(tokens, 64));
            auto sorted = at::sort(keys, -1, false);
            ids = std::get<0>(sorted);
            pre_resolved_96 = true;
        }
        else if (ranked && width == 2048 && tokens <= 64)
        {
            const int64_t slots = tokens * width;
            const int64_t workers = tokens <= 32 ? 2 : 1;
            auto records = at::empty({slots, 656}, kv.options());
            auto inverse = at::empty({tokens, width}, original_ids.options());
            auto new_table = compact_ranks ? inverse : at::empty({1, slots / 128}, original_ids.options());
            auto new_length = compact_ranks ? inverse : at::empty({1}, original_ids.options());
            launch("fused",
                   {kv, ids, table, query_offsets ? *query_offsets : lengths, lengths, caps ? *caps : lengths, records,
                    inverse, new_table, new_length},
                   {double(tokens), double(batch), double(query_offsets ? 0 : tokens / batch), double(kv.size(0))},
                   {table.size(1), width, bool(caps), causal, compact_ranks, workers},
                   std::min<int64_t>(64, tokens * workers));
            kv = records.view({slots / 128, 128, 1, 656});
            ids = inverse;
            if (!compact_ranks)
            {
                table = new_table;
                lengths = new_length;
                query_offsets.reset();
                causal = false;
            }
        }
        else if (ranked)
        {
            auto keys = at::empty({tokens, width}, original_ids.options());
            launch("keys",
                   {ids, table, query_offsets ? *query_offsets : lengths, lengths, caps ? *caps : lengths, keys},
                   {double(tokens), double(batch), double(query_offsets ? 0 : tokens / batch), double(kv.size(0))},
                   {table.size(1), width, bool(caps), causal, compact_ranks}, std::min<int64_t>(tokens, 64));
            auto sorted = at::sort(keys, -1, false);
            auto ordered = std::get<0>(sorted).flatten();
            auto order = std::get<1>(sorted).view(at::kInt);
            const int64_t slots = ordered.numel();
            auto records = at::empty({slots, 656}, kv.options());
            auto inverse = at::empty_like(ordered);
            auto new_table = compact_ranks ? ordered : at::empty({1, slots / 128}, ordered.options());
            auto new_length = compact_ranks ? ordered : at::empty({1}, ordered.options());
            launch("gather", {kv, ordered, order, records, inverse, new_table, new_length}, {},
                   {slots, width, !compact_ranks}, std::min<int64_t>(64, slots / 128));
            kv = records.view({slots / 128, 128, 1, 656});
            ids = inverse.view({tokens, width});
            if (!compact_ranks)
            {
                table = new_table;
                lengths = new_length;
                query_offsets.reset();
                causal = false;
            }
        }
        const bool q_window = tokens * heads >= 32;
        auto query = (heads == 96 || q_window) ? q : at::constant_pad_nd(q, {0, 0, 0, 16 - heads}, 0);
        auto output = at::empty({tokens, heads, 512}, q.options());
        auto stats = at::empty({2, tokens, heads}, q.options().dtype(at::kFloat));
        const auto new_batch = table.size(0);
        std::vector<int64_t> constants{table.size(1), width, bool(caps), causal};
        if (heads != 96)
        {
            constants.insert(constants.end(), {heads, q_window, compact_ranks});
            launch("attention",
                   {query, kv, ids, table, query_offsets ? *query_offsets : lengths, lengths, caps ? *caps : lengths,
                    output, stats},
                   {scale, double(tokens), double(new_batch), double(query_offsets ? 0 : tokens / new_batch),
                    double(kv.size(0))},
                   constants, tokens);
        }
        else
        {
            const int64_t rem96 = tokens % 32;
            const int64_t max_tiles96 = std::max<int64_t>(1, width / 128);
            const int64_t k_splits_96 = (rem96 > 0 && rem96 <= 16) ? std::min<int64_t>({32 / rem96, max_tiles96, int64_t(8)}) : 1;
            const int64_t slots_96 = (k_splits_96 > 1) ? (rem96 * k_splits_96) : 0;
            const int64_t pages96 = kv.size(0);
            const bool reuse_l2_96 = (table.size(1) >= 16) && (pages96 <= 768) && (tokens * width >= pages96 * 512);
            const bool disable_cache_96 = pre_resolved_96 || ((table.size(1) >= 16) && !reuse_l2_96);
            constants.push_back(pre_resolved_96);
            constants.push_back(k_splits_96);
            constants.push_back(disable_cache_96);
            auto partial_o = (k_splits_96 > 1) ? at::empty({slots_96, 96, 512}, q.options().dtype(at::kFloat)) : output;
            auto partial_stats = (k_splits_96 > 1) ? at::empty({2, slots_96, 96}, q.options().dtype(at::kFloat)) : stats;
            const int64_t blocks96 = (k_splits_96 > 1) ? std::max<int64_t>(tokens, slots_96) : tokens;
            launch("attention96",
                   {query, kv, ids, table, query_offsets ? *query_offsets : lengths, lengths, caps ? *caps : lengths,
                    output, stats, partial_o, partial_stats},
                   {scale, double(tokens), double(new_batch), double(query_offsets ? 0 : tokens / new_batch),
                    double(kv.size(0))},
                   constants, blocks96);

        }
        ++calls_;
        return py::make_tuple(output, stats.slice(0, 0, 1), stats.slice(0, 1, 2));
    }

    py::dict stats() const
    {
        py::dict result;
        result["calls"] = calls_;
        result["launches"] = launches_;
        result["plans"] = plans_.size();
        return result;
    }

  private:
    void launch(const std::string &stage, const Tensors &tensors, const std::vector<double> &scalars,
                const std::vector<int64_t> &constants, int64_t blocks)
    {
        // The GIL protects this bounded cache. Never retain a map iterator
        // across the compile callback, which may release the GIL.
        std::string key = stage + ":" + std::to_string(tensors[0].device().index());
        for (auto value : constants)
        {
            key += ":" + std::to_string(value);
        }
        for (const auto &tensor : tensors)
        {
            key += ":" + std::to_string(tensor.numel()) + ":" + std::to_string(int(tensor.scalar_type()));
        }
        std::shared_ptr<Plan> plan;
        auto found = plans_.find(key);
        if (found != plans_.end())
        {
            plan = found->second;
        }
        else
        {
            auto value = build_(stage, tensors, scalars, constants).cast<py::tuple>();
            plan = std::make_shared<Plan>(value);
            if (plans_.size() >= 64)
            {
                plans_.clear();
            }
            plans_[key] = plan;
        }
        if (plan->pointers.size() != tensors.size() || plan->sizes.size() != tensors.size() ||
            plan->scalars.size() != scalars.size())
        {
            throw py::value_error("Launch-plan descriptor count changed");
        }
        auto payload = plan->bytes;
        for (size_t i = 0; i < tensors.size(); ++i)
        {
            const uint64_t pointer = reinterpret_cast<uintptr_t>(tensors[i].data_ptr());
            const int64_t size = tensors[i].numel();
            const auto offset = plan->pointers[i];
            std::memcpy(payload.data() + offset, &pointer, 8);
            std::memcpy(payload.data() + offset + 8, &pointer, 8);
            for (auto slot : plan->sizes[i])
            {
                std::memcpy(payload.data() + slot, &size, 8);
            }
        }
        for (size_t i = 0; i < scalars.size(); ++i)
        {
            if ((stage == "attention" || stage == "attention96") && i == 0)
            {
                const float value = static_cast<float>(scalars[i]);
                for (auto slot : plan->scalars[i])
                {
                    std::memcpy(payload.data() + slot, &value, 4);
                }
            }
            else
            {
                const int32_t value = static_cast<int32_t>(scalars[i]);
                for (auto slot : plan->scalars[i])
                {
                    std::memcpy(payload.data() + slot, &value, 4);
                }
            }
        }
        // Keep the public executor's per-invocation device, current-stream,
        // debug and submission path. No runtime handle is cached or bypassed.
        // Query after any queued Torch producers and on every launch. The
        // public executor keeps its device/debug/launch path and consumes
        // this explicit current stream through its public as_stream API.
        const auto stream = c10_npu::getCurrentNPUStream(tensors.front().get_device()).stream();
        plan->executor(py::bytes(payload), py::arg("stream") = reinterpret_cast<uintptr_t>(stream),
                       py::arg("block_num") =
                           ((stage == "attention" || stage == "attention96") ? std::min(blocks, plan->cores) : blocks));
        ++launches_;
    }

    py::object build_;
    std::unordered_map<std::string, std::shared_ptr<Plan>> plans_;
    int64_t calls_ = 0;
    int64_t launches_ = 0;
};
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    py::class_<Runner>(module, "Runner")
        .def(py::init<py::object>())
        .def("run", &Runner::run)
        .def("stats", &Runner::stats);
}
"""


@lru_cache(maxsize=1)
def _runner():
    from torch.utils.cpp_extension import load

    signature = hashlib.sha256((_SOURCE + torch.__version__ + torch_npu.__version__).encode()).hexdigest()[:12]
    name = "qsfa_kimi_host_" + signature
    directory = Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache/torch_extensions")) / name
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "host.cpp"
    if not source.exists() or source.read_text(encoding="utf-8") != _SOURCE:
        source.write_text(_SOURCE, encoding="utf-8", newline="\n")
    npu = Path(torch_npu.__file__).resolve().parent
    includes = [str(npu / "include"), str(npu.parent)]
    if os.environ.get("ASCEND_HOME_PATH"):
        includes.append(str(Path(os.environ["ASCEND_HOME_PATH"]) / "include"))
    module = load(name=name, sources=[str(source)], extra_include_paths=includes,
        extra_cflags=["-O3", "-std=c++20"],
        extra_ldflags=["-L" + str(npu / "lib"), "-ltorch_npu", "-Wl,-rpath," + str(npu / "lib")],
        build_directory=str(directory), verbose=False)
    return module.Runner(_build)


def run(q, kv, ids, table, lengths, offsets, caps, scale, causal):
    if _SUPPORTED and all(type(value) is torch.Tensor for value in
                          (q, kv, ids, table, lengths, *(v for v in (offsets, caps) if v is not None))):
        return _runner().run(q, kv, ids, table, lengths, offsets, caps, scale, causal)
    return None
