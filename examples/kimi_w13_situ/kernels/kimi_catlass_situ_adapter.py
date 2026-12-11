#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

from dataclasses import dataclass

import torch

from vllm_ascend.ops import kimi_catlass_situ_decode, kimi_catlass_situ_prefill


def _grouped_matmul_situ_quant_catlass(
    x,
    x_scale,
    group_list,
    decode_weight,
    decode_scale,
    prefill_weight,
    prefill_scale,
    *,
    group_list_type=1,
    beta=4.0,
    linear_beta=25.0,
):
    if x_scale.dtype == torch.uint8:
        x_scale = x_scale.view(torch.float8_e8m0fnu)
    if x.size(0) > group_list.numel() * 96:
        kernel, weight, scale = kimi_catlass_situ_prefill, prefill_weight, prefill_scale
    else:
        kernel, weight, scale = kimi_catlass_situ_decode, decode_weight, decode_scale
    return kernel.run(x, x_scale, weight, scale, group_list, group_list_type, beta, linear_beta)


def _grouped_matmul_situ_quant_catlass_meta(
    x,
    x_scale,
    group_list,
    decode_weight,
    decode_scale,
    prefill_weight,
    prefill_scale,
    *,
    group_list_type=1,
    beta=4.0,
    linear_beta=25.0,
):
    torch._check(x.ndim == 2)
    m, k = x.shape
    torch._check(m >= 1)
    torch._check(m <= (4192 if group_list.shape == (28,) else 4096))
    torch._check(k == 3584)
    torch._check(x.dtype == torch.float8_e4m3fn)
    torch._check(x_scale.shape == (m, 56, 2))
    torch._check(x_scale.dtype in (torch.float8_e8m0fnu, torch.uint8))
    torch._check(group_list.shape in ((14,), (28,)) and group_list.dtype == torch.int64)
    torch._check(group_list_type in (0, 1))
    return x.new_empty((m, 3072)), x.new_empty((m, 48, 2), dtype=torch.float8_e8m0fnu)


# Extend the vLLM-Ascend namespace without taking ownership of its C++ registrations.
_LIB = torch.library.Library("_C_ascend", "FRAGMENT")
_LIB.define(
    "grouped_matmul_situ_quant_catlass(Tensor x, Tensor x_scale, Tensor group_list, "
    "Tensor decode_weight, Tensor decode_scale, Tensor prefill_weight, Tensor prefill_scale, "
    "*, int group_list_type=1, float beta=4.0, float linear_beta=25.0) -> (Tensor output, Tensor output_scale)"
)
_LIB.impl("grouped_matmul_situ_quant_catlass", _grouped_matmul_situ_quant_catlass, "PrivateUse1")
_LIB.impl("grouped_matmul_situ_quant_catlass", _grouped_matmul_situ_quant_catlass_meta, "Meta")


@dataclass(frozen=True)
class PreparedGroupedMatmulSituQuant:
    """Static weights for the balanced W13 shapes validated on Ascend 950DT."""

    decode_weight: torch.Tensor
    decode_scale: torch.Tensor
    prefill_weight: torch.Tensor
    prefill_scale: torch.Tensor

    @classmethod
    def from_model(cls, weight: torch.Tensor, scale: torch.Tensor):
        if scale.dtype == torch.uint8:
            scale = scale.view(torch.float8_e8m0fnu)
        decode_weight = kimi_catlass_situ_decode.prepare_weight(weight)
        decode_scale = kimi_catlass_situ_decode.prepare_weight_scale(scale)
        prefill_scale = kimi_catlass_situ_prefill.prepare_weight_scale(scale)
        prefill_weight = kimi_catlass_situ_prefill.join_panels(
            kimi_catlass_situ_prefill.prepare_weight(weight), prefill_scale
        )
        return cls(decode_weight, decode_scale, prefill_weight, prefill_scale)

    def supports(self, x, x_scale, group_list, beta, linear_beta):
        return (
            (1 <= x.shape[0] <= (4192 if group_list.shape == (28,) else 4096))
            and x.shape == (x.shape[0], 3584)
            and x.dtype == torch.float8_e4m3fn
            and x_scale is not None
            and x_scale.shape == (x.shape[0], 56, 2)
            and x_scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
            and group_list.shape in ((14,), (28,))
            and self.decode_weight.shape[0] == group_list.numel()
            and group_list.dtype == torch.int64
            and x.device == x_scale.device == group_list.device == self.decode_weight.device
            and x.is_contiguous()
            and x_scale.is_contiguous()
            and group_list.is_contiguous()
            and beta == 4.0
            and linear_beta == 25.0
        )

    def __call__(self, x, x_scale, group_list, group_list_type, beta, linear_beta):
        return torch.ops._C_ascend.grouped_matmul_situ_quant_catlass(
            x,
            x_scale,
            group_list,
            self.decode_weight,
            self.decode_scale,
            self.prefill_weight,
            self.prefill_scale,
            group_list_type=group_list_type,
            beta=beta,
            linear_beta=linear_beta,
        )
