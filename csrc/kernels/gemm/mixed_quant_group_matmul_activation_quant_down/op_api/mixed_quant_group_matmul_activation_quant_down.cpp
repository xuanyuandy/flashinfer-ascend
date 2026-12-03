/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mixed_quant_group_matmul_activation_quant_down.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(MixedQuantGroupMatmulActivationQuantDown);

aclTensor* MixedQuantGroupMatmulActivationQuantDown(const aclTensor* x, const aclTensor* gateUpWeight,
                                                    const aclTensor* gateUpWeightTable,
                                                    const aclTensor* gateUpWeightScale, const aclTensor* downWeight,
                                                    const aclTensor* downWeightTable, const aclTensor* downWeightScale,
                                                    const aclTensor* xScale, const aclTensor* groupList,
                                                    const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4,
                                                    const char* activationType, int64_t groupListType, aclTensor* y,
                                                    aclOpExecutor* executor)
{
    L0_DFX(MixedQuantGroupMatmulActivationQuantDown, x, gateUpWeight, gateUpWeightTable, gateUpWeightScale, downWeight,
           downWeightTable, downWeightScale, xScale, groupList, isGateUpWeightW4, isDownWeightW4, activationType,
           groupListType, y);
    if (executor == nullptr || y == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "executor and y must not be nullptr");
        return nullptr;
    }

    auto ret = INFER_SHAPE(MixedQuantGroupMatmulActivationQuantDown,
                           OP_INPUT(x, gateUpWeight, gateUpWeightTable, gateUpWeightScale, downWeight, downWeightTable,
                                    downWeightScale, xScale, groupList, isGateUpWeightW4, isDownWeightW4),
                           OP_OUTPUT(y), OP_ATTR(activationType, groupListType));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "InferShape failed for MixedQuantGroupMatmulActivationQuantDown");
        return nullptr;
    }

    ret = ADD_TO_LAUNCHER_LIST_AICORE(
        MixedQuantGroupMatmulActivationQuantDown,
        OP_INPUT(x, gateUpWeight, gateUpWeightTable, gateUpWeightScale, downWeight, downWeightTable, downWeightScale,
                 xScale, groupList, isGateUpWeightW4, isDownWeightW4),
        OP_OUTPUT(y), OP_ATTR(activationType, groupListType));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER, "failed to add MixedQuantGroupMatmulActivationQuantDown to launcher list");
        return nullptr;
    }
    return y;
}
} // namespace l0op
