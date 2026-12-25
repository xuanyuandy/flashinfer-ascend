/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "flashinfer_ascend/causal_conv1d_update_split_beta_tiling.h"
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "arch35/causal_conv1d_update_split_beta.h"
#else
#error "causal_conv1d_update_split_beta currently requires arch35 (__CCE_AICORE__ == 310)"
#endif

extern "C" __global__ __aicore__ void causal_conv1d_update_split_beta(
    GM_ADDR packed_qkv, GM_ADDR conv_state, GM_ADDR weight, GM_ADDR query_start_loc,
    GM_ADDR conv_state_indices, GM_ADDR num_accepted_tokens, GM_ADDR y, GM_ADDR beta,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(FiCausalConv1dUpdateSplitBetaTilingData);
    GET_TILING_DATA(data, tiling);
    (void)workspace;
    if (TILING_KEY_IS(1)) {
        ProcessCausalConv1dUpdateSplitBeta<4>(
            packed_qkv, conv_state, weight, query_start_loc, conv_state_indices,
            num_accepted_tokens, y, beta, data);
    } else if (TILING_KEY_IS(2)) {
        ProcessCausalConv1dUpdateSplitBeta<8>(
            packed_qkv, conv_state, weight, query_start_loc, conv_state_indices,
            num_accepted_tokens, y, beta, data);
    } else if (TILING_KEY_IS(3)) {
        ProcessCausalConv1dUpdateSplitBeta<0>(
            packed_qkv, conv_state, weight, query_start_loc, conv_state_indices,
            num_accepted_tokens, y, beta, data);
    }
}
