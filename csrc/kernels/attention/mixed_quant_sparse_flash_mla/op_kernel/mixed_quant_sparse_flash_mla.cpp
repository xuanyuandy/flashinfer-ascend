/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mixed_quant_sparse_flash_mla.cpp
 * \brief Standalone arch22 device entry for MixedQuantSparseFlashMla QM2 (512+64) CSA.
 */

#if (__CCE_AICORE__ != 220)
#error "FiMixedQuantSparseFlashMla requires arch22 (Ascend910B / Ascend910C)"
#else

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "arch22/mixed_quant_sparse_flash_mla_template_tiling_key_arch22.h"
#include "arch22/mixed_quant_sparse_flash_mla_tiling_data_arch22.h"
#include "arch22/mixed_quant_sparse_flash_mla_qm2_kernel.h"

using namespace AscendC;

template <int LAYOUT_T>
__global__ __aicore__ void fi_mixed_quant_sparse_flash_mla(
    __gm__ uint8_t* q, __gm__ uint8_t* ori_kv, __gm__ uint8_t* cmp_kv,
    __gm__ uint8_t* ori_block_table, __gm__ uint8_t* cmp_block_table,
    __gm__ uint8_t* cmp_sparse_indices, __gm__ uint8_t* seqused_ori_kv,
    __gm__ uint8_t* seqused_cmp_kv, __gm__ uint8_t* cu_seqlens_q,
    __gm__ uint8_t* seqused_q, __gm__ uint8_t* sinks, __gm__ uint8_t* metadata,
    __gm__ uint8_t* attn_out, __gm__ uint8_t* softmax_lse,
    __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    REGISTER_TILING_DEFAULT(optiling::MixedQuantSparseFlashMlaQm2TilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    TPipe tPipe;
    __gm__ uint8_t* user = GetUserWorkspace(workspace);
    GET_TILING_DATA_WITH_STRUCT(optiling::MixedQuantSparseFlashMlaQm2TilingData, qm2TilingData, tiling);
    MqsmlaQm2::Kernel<LAYOUT_T == MQSMLA_QM2_LAYOUT_TND> op;
    op.Init(tPipe, qm2TilingData, q, ori_kv, cmp_kv, ori_block_table, cmp_block_table,
            cmp_sparse_indices, cu_seqlens_q, seqused_q, seqused_ori_kv, seqused_cmp_kv,
            sinks, metadata, attn_out, softmax_lse, user);
    op.Process();
}

#endif // arch22
