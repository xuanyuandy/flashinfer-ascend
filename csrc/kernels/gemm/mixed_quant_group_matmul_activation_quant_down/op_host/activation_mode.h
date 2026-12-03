/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>
#include <cstring>

namespace mixed_quant {
enum class ActivationMode : int64_t {
    Invalid = -1,
    SwiGLU = 0,
    ClampedSwiGLU = 1,
    SiTUGLU = 2
};

inline ActivationMode ResolveActivationMode(const char* type)
{
    if (type != nullptr) {
        if (std::strcmp(type, "swiglu") == 0) {
            return ActivationMode::SwiGLU;
        }
        if (std::strcmp(type, "swiglu_clamped") == 0) {
            return ActivationMode::ClampedSwiGLU;
        }
        if (std::strcmp(type, "situ_glu") == 0) {
            return ActivationMode::SiTUGLU;
        }
    }
    return ActivationMode::Invalid;
}
} // namespace mixed_quant
