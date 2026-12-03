/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_mixed_quant_group_matmul_activation_quant_down.h"

#include "../op_host/activation_mode.h"
#include "../op_host/weight_layout.h"
#include <cstdint>
#include <initializer_list>
#include <limits>

#include "gmm_tensor_storage_check.h"
#include <cstring>
#include "aclnn_kernels/common/op_error_check.h"
#include "mixed_quant_group_matmul_activation_quant_down.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace {
constexpr char API_NAME[] = "aclnnMixedQuantGroupMatmulActivationQuantDownGetWorkspaceSize";
constexpr char EXECUTE_API_NAME[] = "aclnnMixedQuantGroupMatmulActivationQuantDown";
constexpr int64_t MX_GROUP_SIZE = 32;

#define MIXED_W2_W4_CHECK(cond, code, ...) \
    do { \
        if (!(cond)) { \
            OP_LOGE(code, __VA_ARGS__); \
            return code; \
        } \
    } while (0)

bool CheckedProduct(std::initializer_list<uint64_t> factors, uint64_t& result)
{
    result = 1;
    for (uint64_t factor : factors) {
        if (factor != 0 && result > std::numeric_limits<uint64_t>::max() / factor) {
            return false;
        }
        result *= factor;
    }
    return true;
}

bool IsNd(const aclTensor* tensor)
{
    return ge::GetPrimaryFormat(tensor->GetStorageFormat()) == op::Format::FORMAT_ND;
}

bool IsViewContiguous(const aclTensor* tensor)
{
    const auto& shape = tensor->GetViewShape();
    const auto strides = tensor->GetViewStrides();
    if (shape.GetDimNum() != strides.size()) {
        return false;
    }
    int64_t expectedStride = 1;
    for (int64_t index = static_cast<int64_t>(shape.GetDimNum()) - 1; index >= 0; --index) {
        const int64_t dim = shape.GetDim(static_cast<size_t>(index));
        if (dim < 0 || (dim > 1 && strides[static_cast<size_t>(index)] != expectedStride)) {
            return false;
        }
        if (dim > 0 && expectedStride > std::numeric_limits<int64_t>::max() / dim) {
            return false;
        }
        expectedStride *= dim;
    }
    return true;
}

aclnnStatus CheckRequiredInputs(const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightTable,
                                const aclTensor* gateUpWeightScale, const aclTensor* downWeight,
                                const aclTensor* downWeightTable, const aclTensor* downWeightScale,
                                const aclTensor* xScale, const aclTensor* groupList, const aclTensor* isGateUpWeightW4,
                                const aclTensor* isDownWeightW4, const aclTensor* y)
{
    const aclTensor* tensors[] = {x,          gateUpWeight,     gateUpWeightTable, gateUpWeightScale,
                                  downWeight, downWeightTable,  downWeightScale,   xScale,
                                  groupList,  isGateUpWeightW4, isDownWeightW4,    y};
    const char* names[] = {"x",          "gateUpWeight",     "gateUpWeightTable", "gateUpWeightScale",
                           "downWeight", "downWeightTable",  "downWeightScale",   "xScale",
                           "groupList",  "isGateUpWeightW4", "isDownWeightW4",    "y"};
    for (size_t index = 0; index < sizeof(tensors) / sizeof(tensors[0]); ++index) {
        if (tensors[index] == nullptr && (index == 2 || index == 5)) {
            continue;
        }
        MIXED_W2_W4_CHECK(tensors[index] != nullptr, ACLNN_ERR_PARAM_NULLPTR, "%s: %s must not be nullptr", API_NAME,
                          names[index]);
        MIXED_W2_W4_CHECK(gmm::CheckTensorStorageBounds(tensors[index], API_NAME, names[index]),
                          ACLNN_ERR_PARAM_INVALID, "%s: %s has an invalid view/storage layout", API_NAME, names[index]);
        MIXED_W2_W4_CHECK(IsNd(tensors[index]), ACLNN_ERR_PARAM_INVALID, "%s: %s must use ND format", API_NAME,
                          names[index]);
        MIXED_W2_W4_CHECK(IsViewContiguous(tensors[index]), ACLNN_ERR_PARAM_INVALID, "%s: %s must be contiguous",
                          API_NAME, names[index]);
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckDtypes(const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightTable,
                        const aclTensor* gateUpWeightScale, const aclTensor* downWeight,
                        const aclTensor* downWeightTable, const aclTensor* downWeightScale, const aclTensor* xScale,
                        const aclTensor* groupList, const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4,
                        const aclTensor* y)
{
    MIXED_W2_W4_CHECK(x->GetDataType() == DataType::DT_FLOAT8_E4M3FN, ACLNN_ERR_PARAM_INVALID,
                      "%s: x must be FLOAT8_E4M3FN", API_NAME);
    MIXED_W2_W4_CHECK(gateUpWeight->GetDataType() == DataType::DT_UINT8 &&
                          (gateUpWeightTable == nullptr || gateUpWeightTable->GetDataType() == DataType::DT_UINT8) &&
                          downWeight->GetDataType() == DataType::DT_UINT8 &&
                          (downWeightTable == nullptr || downWeightTable->GetDataType() == DataType::DT_UINT8),
                      ACLNN_ERR_PARAM_INVALID, "%s: packed weights and auxiliaries must be UINT8", API_NAME);
    MIXED_W2_W4_CHECK(
        gateUpWeightScale->GetDataType() == DataType::DT_UINT8 && downWeightScale->GetDataType() == DataType::DT_UINT8,
        ACLNN_ERR_PARAM_INVALID, "%s: packed weight scales must be UINT8", API_NAME);
    MIXED_W2_W4_CHECK(xScale->GetDataType() == DataType::DT_FLOAT8_E8M0, ACLNN_ERR_PARAM_INVALID,
                      "%s: xScale must be FLOAT8_E8M0", API_NAME);
    MIXED_W2_W4_CHECK(groupList->GetDataType() == DataType::DT_INT64, ACLNN_ERR_PARAM_INVALID,
                      "%s: groupList must be INT64", API_NAME);
    MIXED_W2_W4_CHECK(
        isGateUpWeightW4->GetDataType() == DataType::DT_UINT32 && isDownWeightW4->GetDataType() == DataType::DT_UINT32,
        ACLNN_ERR_PARAM_INVALID, "%s: W4 route bitmaps must be UINT32", API_NAME);
    MIXED_W2_W4_CHECK(y->GetDataType() == DataType::DT_BF16, ACLNN_ERR_PARAM_INVALID, "%s: y must be BFLOAT16",
                      API_NAME);
    return ACLNN_SUCCESS;
}

aclnnStatus CheckRanks(const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightTable,
                       const aclTensor* gateUpWeightScale, const aclTensor* downWeight,
                       const aclTensor* downWeightTable, const aclTensor* downWeightScale, const aclTensor* xScale,
                       const aclTensor* groupList, const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4,
                       const aclTensor* y)
{
    MIXED_W2_W4_CHECK(x->GetViewShape().GetDimNum() == 2 && gateUpWeightScale->GetViewShape().GetDimNum() == 2 &&
                          downWeightScale->GetViewShape().GetDimNum() == 2 && y->GetViewShape().GetDimNum() == 2,
                      ACLNN_ERR_PARAM_INVALID, "%s: x, norm scales and y must be two-dimensional", API_NAME);
    MIXED_W2_W4_CHECK(xScale->GetViewShape().GetDimNum() == 3, ACLNN_ERR_PARAM_INVALID,
                      "%s: xScale must be three-dimensional", API_NAME);
    MIXED_W2_W4_CHECK(
        gateUpWeight->GetViewShape().GetDimNum() == 1 &&
            (gateUpWeightTable == nullptr || gateUpWeightTable->GetViewShape().GetDimNum() == 1) &&
            downWeight->GetViewShape().GetDimNum() == 1 &&
            (downWeightTable == nullptr || downWeightTable->GetViewShape().GetDimNum() == 1) &&
            groupList->GetViewShape().GetDimNum() == 1 && isGateUpWeightW4->GetViewShape().GetDimNum() == 1 &&
            isDownWeightW4->GetViewShape().GetDimNum() == 1,
        ACLNN_ERR_PARAM_INVALID, "%s: packed buffers, groupList and bitmaps must be one-dimensional", API_NAME);
    return ACLNN_SUCCESS;
}

aclnnStatus CheckShapes(const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightTable,
                        const aclTensor* gateUpWeightScale, const aclTensor* downWeight,
                        const aclTensor* downWeightTable, const aclTensor* downWeightScale, const aclTensor* xScale,
                        const aclTensor* groupList, const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4,
                        const aclTensor* y)
{
    const auto& xShape = x->GetViewShape();
    const auto& gateScaleShape = gateUpWeightScale->GetViewShape();
    const auto& downScaleShape = downWeightScale->GetViewShape();
    const int64_t m = xShape.GetDim(0);
    const int64_t k = xShape.GetDim(1);
    const int64_t expertCount = groupList->GetViewShape().GetDim(0);
    const int64_t n = gateScaleShape.GetDim(1);
    const int64_t d = downScaleShape.GetDim(1);
    MIXED_W2_W4_CHECK(m > 0 && k > 0 && k % 64 == 0, ACLNN_ERR_PARAM_INVALID,
                      "%s: M must be positive and K must be a positive multiple of 64", API_NAME);
    MIXED_W2_W4_CHECK(expertCount >= 1, ACLNN_ERR_PARAM_INVALID, "%s: expert count must be positive", API_NAME);
    MIXED_W2_W4_CHECK(n > 0 && n % 128 == 0 && d > 0 && d % 32 == 0, ACLNN_ERR_PARAM_INVALID,
                      "%s: N must be a positive multiple of 128 and D a positive multiple of 32", API_NAME);
    const auto& xScaleShape = xScale->GetViewShape();
    MIXED_W2_W4_CHECK(xScaleShape.GetDim(0) == m && xScaleShape.GetDim(1) == k / 64 && xScaleShape.GetDim(2) == 2,
                      ACLNN_ERR_PARAM_INVALID, "%s: xScale shape must be [M, K/64, 2]", API_NAME);
    const int64_t bitmapWords = (expertCount + 31) / 32;
    MIXED_W2_W4_CHECK(isGateUpWeightW4->GetViewShape().GetDim(0) == bitmapWords &&
                          isDownWeightW4->GetViewShape().GetDim(0) == bitmapWords,
                      ACLNN_ERR_PARAM_INVALID, "%s: both bitmaps must have ceil(E/32) words", API_NAME);
    MIXED_W2_W4_CHECK(y->GetViewShape().GetDim(0) == m && y->GetViewShape().GetDim(1) == d, ACLNN_ERR_PARAM_INVALID,
                      "%s: y shape must be [M, D]", API_NAME);

    const auto checkStage = [&](const aclTensor* weight, const aclTensor* table, const aclTensor* scales, int64_t inner,
                                int64_t channels) {
        mixed_quant::WeightLayout layout{};
        return mixed_quant::GetWeightLayout(expertCount, inner, channels, weight->GetViewShape().GetDim(0), layout) &&
               scales->GetViewShape().GetDim(0) == layout.scaleRows &&
               (table == nullptr ? layout.tableBytes == 0 : table->GetViewShape().GetDim(0) == layout.tableBytes);
    };
    MIXED_W2_W4_CHECK(checkStage(gateUpWeight, gateUpWeightTable, gateUpWeightScale, k, n), ACLNN_ERR_PARAM_INVALID,
                      "%s: invalid Gate/Up packed weight, W2 table length or scale rows", API_NAME);
    MIXED_W2_W4_CHECK(checkStage(downWeight, downWeightTable, downWeightScale, n / 2, d), ACLNN_ERR_PARAM_INVALID,
                      "%s: invalid Down packed weight, W2 table length or scale rows", API_NAME);
    return ACLNN_SUCCESS;
}

aclnnStatus CheckHostGroupList(const aclTensor* x, const aclTensor* groupList)
{
    if (!gert::TensorPlacementUtils::IsOnHost(groupList->GetPlacement()) || groupList->GetData() == nullptr) {
        return ACLNN_SUCCESS;
    }
    const auto* values = static_cast<const int64_t*>(groupList->GetData());
    const int64_t expertCount = groupList->GetViewShape().GetDim(0);
    const int64_t m = x->GetViewShape().GetDim(0);
    int64_t sum = 0;
    for (int64_t index = 0; index < expertCount; ++index) {
        MIXED_W2_W4_CHECK(values[index] >= 0 && values[index] <= m - sum, ACLNN_ERR_PARAM_INVALID,
                          "%s: groupList values must be nonnegative and their sum must not exceed M", API_NAME);
        sum += values[index];
    }
    MIXED_W2_W4_CHECK(sum == m, ACLNN_ERR_PARAM_INVALID, "%s: sum(groupList) must equal M", API_NAME);
    return ACLNN_SUCCESS;
}

aclnnStatus CheckHostBitmaps(const aclTensor* gateUpWeight, const aclTensor* downWeight,
                             const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4, int64_t expertCount,
                             uint64_t gateBase, uint64_t downBase)
{
    if (!gert::TensorPlacementUtils::IsOnHost(isGateUpWeightW4->GetPlacement()) ||
        !gert::TensorPlacementUtils::IsOnHost(isDownWeightW4->GetPlacement()) ||
        isGateUpWeightW4->GetData() == nullptr || isDownWeightW4->GetData() == nullptr) {
        return ACLNN_SUCCESS;
    }
    const auto* gateBitmap = static_cast<const uint32_t*>(isGateUpWeightW4->GetData());
    const auto* downBitmap = static_cast<const uint32_t*>(isDownWeightW4->GetData());
    const int64_t bitmapWords = (expertCount + 31) / 32;
    if ((expertCount & 31) != 0) {
        const uint32_t validMask = (uint32_t{1} << (expertCount & 31)) - 1U;
        MIXED_W2_W4_CHECK(
            (gateBitmap[bitmapWords - 1] & ~validMask) == 0 && (downBitmap[bitmapWords - 1] & ~validMask) == 0,
            ACLNN_ERR_PARAM_INVALID, "%s: unused high bits in route bitmaps must be zero", API_NAME);
    }
    uint64_t gateW4Count = 0;
    uint64_t downW4Count = 0;
    for (int64_t expert = 0; expert < expertCount; ++expert) {
        const bool gateW4 = ((gateBitmap[expert >> 5] >> (expert & 31)) & 1U) != 0;
        const bool downW4 = ((downBitmap[expert >> 5] >> (expert & 31)) & 1U) != 0;
        MIXED_W2_W4_CHECK(!gateW4 || downW4, ACLNN_ERR_PARAM_INVALID, "%s: W4 Gate/Up plus W2 Down is not supported",
                          API_NAME);
        gateW4Count += gateW4;
        downW4Count += downW4;
    }
    uint64_t expectedGateBytes = 0;
    uint64_t expectedDownBytes = 0;
    MIXED_W2_W4_CHECK(
        CheckedProduct({gateBase, static_cast<uint64_t>(expertCount) + gateW4Count}, expectedGateBytes) &&
            CheckedProduct({downBase, static_cast<uint64_t>(expertCount) + downW4Count}, expectedDownBytes),
        ACLNN_ERR_PARAM_INVALID, "%s: host bitmap weight size calculation overflow", API_NAME);
    MIXED_W2_W4_CHECK(static_cast<uint64_t>(gateUpWeight->GetViewShape().GetDim(0)) == expectedGateBytes &&
                          static_cast<uint64_t>(downWeight->GetViewShape().GetDim(0)) == expectedDownBytes,
                      ACLNN_ERR_PARAM_INVALID, "%s: weight byte lengths do not match host route bitmaps", API_NAME);
    return ACLNN_SUCCESS;
}

aclnnStatus CheckHostE8m0(const aclTensor* tensor, const char* name)
{
    if (!gert::TensorPlacementUtils::IsOnHost(tensor->GetPlacement()) || tensor->GetData() == nullptr) {
        return ACLNN_SUCCESS;
    }
    const auto* data = static_cast<const uint8_t*>(tensor->GetData());
    uint64_t elements = 1;
    const auto& shape = tensor->GetViewShape();
    for (size_t index = 0; index < shape.GetDimNum(); ++index) {
        const uint64_t dim = static_cast<uint64_t>(shape.GetDim(index));
        MIXED_W2_W4_CHECK(dim == 0 || elements <= std::numeric_limits<uint64_t>::max() / dim, ACLNN_ERR_PARAM_INVALID,
                          "%s: %s element count overflows uint64_t", API_NAME, name);
        elements *= dim;
    }
    for (uint64_t index = 0; index < elements; ++index) {
        MIXED_W2_W4_CHECK(data[index] != 0xFFU, ACLNN_ERR_PARAM_INVALID, "%s: %s contains invalid E8M0 code 0xFF",
                          API_NAME, name);
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckHostWeightScale(const aclTensor* tensor, const aclTensor* bitmap, int64_t experts, uint64_t inner,
                                 uint64_t channels, const char* name)
{
    if (!gert::TensorPlacementUtils::IsOnHost(tensor->GetPlacement()) ||
        !gert::TensorPlacementUtils::IsOnHost(bitmap->GetPlacement()) || !tensor->GetData() || !bitmap->GetData()) {
        return ACLNN_SUCCESS;
    }
    const auto* data = static_cast<const uint8_t*>(tensor->GetData());
    const auto* words = static_cast<const uint32_t*>(bitmap->GetData());
    const uint64_t size = static_cast<uint64_t>(tensor->GetViewShape().GetDim(0)) * channels;
    uint64_t offset = 0;
    for (int64_t expert = 0; expert < experts; ++expert) {
        const bool w4 = (words[expert / 32] >> (expert % 32)) & 1U;
        const uint64_t bytes = (w4 ? inner / 32 : sizeof(uint64_t)) * channels;
        MIXED_W2_W4_CHECK(bytes <= size - offset, ACLNN_ERR_PARAM_INVALID, "%s: %s bitmap exceeds buffer", API_NAME,
                          name);
        if (w4) {
            for (uint64_t i = 0; i < bytes; ++i) {
                MIXED_W2_W4_CHECK(data[offset + i] != 0xff, ACLNN_ERR_PARAM_INVALID,
                                  "%s: %s contains invalid W4 E8M0 scale", API_NAME, name);
            }
        } else {
            for (uint64_t i = 0; i < bytes; i += sizeof(uint64_t)) {
                uint64_t value;
                std::memcpy(&value, data + offset + i, sizeof(value));
                MIXED_W2_W4_CHECK((value >> 32) == 0 && (value & 0x1fff) == 0 && (value & 0x7f800000) != 0x7f800000,
                                  ACLNN_ERR_PARAM_INVALID, "%s: %s contains invalid W2 channel scale", API_NAME, name);
            }
        }
        offset += bytes;
    }
    MIXED_W2_W4_CHECK(offset == size, ACLNN_ERR_PARAM_INVALID, "%s: %s bitmap disagrees with buffer", API_NAME, name);
    return ACLNN_SUCCESS;
}

aclnnStatus CheckParams(const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightTable,
                        const aclTensor* gateUpWeightScale, const aclTensor* downWeight,
                        const aclTensor* downWeightTable, const aclTensor* downWeightScale, const aclTensor* xScale,
                        const aclTensor* groupList, const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4,
                        const aclTensor* y)
{
    CHECK_RET(CheckDtypes(x, gateUpWeight, gateUpWeightTable, gateUpWeightScale, downWeight, downWeightTable,
                          downWeightScale, xScale, groupList, isGateUpWeightW4, isDownWeightW4, y) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckRanks(x, gateUpWeight, gateUpWeightTable, gateUpWeightScale, downWeight, downWeightTable,
                         downWeightScale, xScale, groupList, isGateUpWeightW4, isDownWeightW4, y) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapes(x, gateUpWeight, gateUpWeightTable, gateUpWeightScale, downWeight, downWeightTable,
                          downWeightScale, xScale, groupList, isGateUpWeightW4, isDownWeightW4, y) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    MIXED_W2_W4_CHECK(op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510, ACLNN_ERR_PARAM_INVALID,
                      "%s: only Ascend 950 is supported", API_NAME);
    CHECK_RET(CheckHostGroupList(x, groupList) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);

    const uint64_t k = static_cast<uint64_t>(x->GetViewShape().GetDim(1));
    const uint64_t n = static_cast<uint64_t>(gateUpWeightScale->GetViewShape().GetDim(1));
    const uint64_t d = static_cast<uint64_t>(downWeightScale->GetViewShape().GetDim(1));
    uint64_t gateBase = 0;
    uint64_t downBase = 0;
    MIXED_W2_W4_CHECK(CheckedProduct({k, n}, gateBase) && CheckedProduct({n / 2, d}, downBase), ACLNN_ERR_PARAM_INVALID,
                      "%s: host bitmap weight size calculation overflow", API_NAME);
    gateBase /= 4;
    downBase /= 4;
    CHECK_RET(CheckHostBitmaps(gateUpWeight, downWeight, isGateUpWeightW4, isDownWeightW4,
                               groupList->GetViewShape().GetDim(0), gateBase, downBase) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckHostE8m0(xScale, "xScale") == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    const int64_t experts = groupList->GetViewShape().GetDim(0);
    CHECK_RET(
        CheckHostWeightScale(gateUpWeightScale, isGateUpWeightW4, experts, k, n, "gateUpWeightScale") == ACLNN_SUCCESS,
        ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(
        CheckHostWeightScale(downWeightScale, isDownWeightW4, experts, n / 2, d, "downWeightScale") == ACLNN_SUCCESS,
        ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

#ifdef FI_OP_PACKAGE
// The CANN package generator owns executor construction and stream submission.
// Retain the same public L2 validation before calling its private size entry.
decltype(aclnnMixedQuantGroupMatmulActivationQuantDownGetWorkspaceSize) MixedQuantGeneratedGetWorkspaceSize;
#endif

aclnnStatus aclnnMixedQuantGroupMatmulActivationQuantDownGetWorkspaceSize(
    const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightTable,
    const aclTensor* gateUpWeightScale, const aclTensor* downWeight, const aclTensor* downWeightTable,
    const aclTensor* downWeightScale, const aclTensor* xScale, const aclTensor* groupList,
    const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4, const char* activationType,
    int64_t groupListType, aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    aclnnStatus status =
        CheckRequiredInputs(x, gateUpWeight, gateUpWeightTable, gateUpWeightScale, downWeight, downWeightTable,
                            downWeightScale, xScale, groupList, isGateUpWeightW4, isDownWeightW4, y);
    if (status != ACLNN_SUCCESS) {
        return status;
    }

    MIXED_W2_W4_CHECK(activationType != nullptr, ACLNN_ERR_PARAM_NULLPTR, "%s: activationType is required", API_NAME);
    MIXED_W2_W4_CHECK(mixed_quant::ResolveActivationMode(activationType) != mixed_quant::ActivationMode::Invalid,
                      ACLNN_ERR_PARAM_INVALID, "%s: unsupported activation type %s", API_NAME, activationType);
    MIXED_W2_W4_CHECK(groupListType == 1, ACLNN_ERR_PARAM_INVALID, "%s: groupListType must be 1 (count)", API_NAME);
    L2_DFX_PHASE_1(
        aclnnMixedQuantGroupMatmulActivationQuantDown,
        DFX_IN(x, gateUpWeight, gateUpWeightTable, gateUpWeightScale, downWeight, downWeightTable, downWeightScale,
               xScale, groupList, isGateUpWeightW4, isDownWeightW4, activationType, groupListType),
        DFX_OUT(y));

    CHECK_RET(CheckParams(x, gateUpWeight, gateUpWeightTable, gateUpWeightScale, downWeight, downWeightTable,
                          downWeightScale, xScale, groupList, isGateUpWeightW4, isDownWeightW4, y) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);

#ifdef FI_OP_PACKAGE
    return MixedQuantGeneratedGetWorkspaceSize(
        x, gateUpWeight, gateUpWeightTable, gateUpWeightScale, downWeight, downWeightTable, downWeightScale, xScale,
        groupList, isGateUpWeightW4, isDownWeightW4, activationType, groupListType, y, workspaceSize, executor);
#else
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    aclTensor* result = l0op::MixedQuantGroupMatmulActivationQuantDown(
        x, gateUpWeight, gateUpWeightTable, gateUpWeightScale, downWeight, downWeightTable, downWeightScale, xScale,
        groupList, isGateUpWeightW4, isDownWeightW4, activationType, groupListType, y, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
#endif
}

#ifndef FI_OP_PACKAGE
aclnnStatus aclnnMixedQuantGroupMatmulActivationQuantDown(void* workspace, uint64_t workspaceSize,
                                                          aclOpExecutor* executor, aclrtStream stream)
{
    MIXED_W2_W4_CHECK(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR, "%s: executor must not be nullptr",
                      EXECUTE_API_NAME);
    MIXED_W2_W4_CHECK(workspaceSize == 0 || workspace != nullptr, ACLNN_ERR_PARAM_NULLPTR,
                      "%s: workspace must not be nullptr when workspaceSize is nonzero", EXECUTE_API_NAME);
    L2_DFX_PHASE_2(aclnnMixedQuantGroupMatmulActivationQuantDown);
    CHECK_COND(CommonOpExecutorRun(workspace, workspaceSize, executor, stream) == ACLNN_SUCCESS, ACLNN_ERR_INNER,
               "failed to launch MixedQuantGroupMatmulActivationQuantDown");
    return ACLNN_SUCCESS;
}

#endif

#ifdef __cplusplus
}
#endif

#undef MIXED_W2_W4_CHECK
