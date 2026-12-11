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
#include <stdexcept>
#include <vector>

struct PackedExpertParameters {
    std::vector<uint8_t> table;
    std::vector<uint8_t> scale;
};

// Keep the upstream PR's input files and NumPy oracle unchanged. Repack their
// per-expert auxiliary/scale segments once before creating the new ACL tensors.
inline PackedExpertParameters PackPrExpertParameters(const std::vector<uint8_t>& aux, const std::vector<uint8_t>& norm,
                                                     const std::vector<uint8_t>& bitmap, uint64_t experts,
                                                     uint64_t channels)
{
    if (experts == 0 || aux.size() % experts != 0 || norm.size() % experts != 0 ||
        norm.size() / experts % sizeof(uint64_t) != 0 || norm.size() / experts / sizeof(uint64_t) != channels ||
        bitmap.size() != sizeof(uint32_t) * ((experts + 31) / 32)) {
        throw std::invalid_argument("invalid PR expert parameter buffers");
    }
    PackedExpertParameters result;
    const uint64_t auxBytes = aux.size() / experts;
    const uint64_t normBytes = norm.size() / experts;
    for (uint64_t i = 0; i < experts; ++i) {
        uint32_t word;
        std::memcpy(&word, bitmap.data() + sizeof(word) * (i / 32), sizeof(word));
        auto begin = aux.begin() + i * auxBytes;
        if ((word >> (i % 32)) & 1U) {
            result.scale.insert(result.scale.end(), begin, begin + auxBytes);
        } else {
            result.table.insert(result.table.end(), begin, begin + auxBytes);
            auto scale = norm.begin() + i * normBytes;
            result.scale.insert(result.scale.end(), scale, scale + normBytes);
        }
    }
    return result;
}
