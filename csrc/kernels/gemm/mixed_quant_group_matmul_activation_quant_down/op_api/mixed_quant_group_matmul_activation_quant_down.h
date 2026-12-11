/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_MIXED_QUANT_GROUP_MATMUL_ACTIVATION_QUANT_DOWN_H
#define OP_API_MIXED_QUANT_GROUP_MATMUL_ACTIVATION_QUANT_DOWN_H

#include "opdev/op_executor.h"

namespace l0op {
aclTensor* MixedQuantGroupMatmulActivationQuantDown(const aclTensor* x, const aclTensor* gateUpWeight,
                                                    const aclTensor* gateUpWeightTable,
                                                    const aclTensor* gateUpWeightScale, const aclTensor* downWeight,
                                                    const aclTensor* downWeightTable, const aclTensor* downWeightScale,
                                                    const aclTensor* xScale, const aclTensor* groupList,
                                                    const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4,
                                                    const char* activationType, int64_t groupListType, aclTensor* y,
                                                    aclOpExecutor* executor);
} // namespace l0op

#endif
