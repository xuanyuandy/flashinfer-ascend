/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mixed_quant_flash_mla.cpp
 * \brief MixedQuantFlashMla kernel入口（MLA A16C4 伪量化 KV-cache 推理）
 */

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "util.h"
#include "../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "../../common/op_kernel/vector_common.h"

#include "arch35/mixed_quant_flash_mla_common_def.h"
#include "arch35/mixed_quant_flash_mla_template_tiling_key.h"
#include "arch35/mixed_quant_flash_mla_tiling_data.h"
#include "arch35/mixed_quant_flash_mla_kernel_a16c4.h"

using namespace AscendC;
using namespace optiling;

// ─────────────────────────────────────────────────────────
// MLA A16C4伪量化(quant_mode=2): Q BF16不量化 @ KV COMBINE_C4(MXFP4 per-block32)
// rope方案A: Q/K的D维576(nope 512+rope 64)拼接, bmm1单次matmul; MLA无独立v_cache, V=K_nope
// AIV dequant到BF16后走bf16 cube, softmax FP32, P BF16
// ─────────────────────────────────────────────────────────
template <typename OUT_T, uint8_t inOutLayoutType, uint8_t KvLayoutType, bool hasAttenMask, uint16_t config, bool isFd>
inline __aicore__ void mixed_quant_flash_mla_a16c4(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* qDescale,
                                             __gm__ uint8_t* kDescale, __gm__ uint8_t* blockTable,
                                             __gm__ uint8_t* cacheSeqLens, __gm__ uint8_t* cuSeqLensQ,
                                             __gm__ uint8_t* sequsedQ, __gm__ uint8_t* attnMask, __gm__ uint8_t* metadata,
                                             __gm__ uint8_t* attnOut, __gm__ uint8_t* softmaxLse,
                                             __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    fa_base_matmul::ResetIdCounter();
    constexpr LayOutTypeEnum inputLayoutType = static_cast<LayOutTypeEnum>(InOutLayoutTypeValue[inOutLayoutType][0]);
    constexpr LayOutTypeEnum outputLayoutType = static_cast<LayOutTypeEnum>(InOutLayoutTypeValue[inOutLayoutType][1]);
    constexpr S1TemplateType s1TemplateType = static_cast<S1TemplateType>(ConfigValue[config].s1);
    constexpr S2TemplateType s2TemplateType = static_cast<S2TemplateType>(ConfigValue[config].s2);
    constexpr DTemplateType dTemplateType = static_cast<DTemplateType>(ConfigValue[config].d);
    constexpr DTemplateType dVTemplateType = static_cast<DTemplateType>(ConfigValue[config].dv);

    using CubeBlock = BaseApi::MixedQuantFlashMlaBlockCubeA16C4<float, inputLayoutType, s1TemplateType, s2TemplateType,
                                                         dTemplateType, dVTemplateType, KvLayoutType>;
    using VecFaBlock = BaseApi::MixedQuantFlashMlaBlockVecA16C4<float, OUT_T, inputLayoutType, outputLayoutType,
                                                         s1TemplateType, s2TemplateType, dTemplateType, dVTemplateType,
                                                         hasAttenMask, KvLayoutType, isFd>;
    // FD合并fp32语义不变, 复用既有FD block(与INPUT_T无关)
    using VecFdBlock =
        BaseApi::MixedQuantFlashMlaBlockVecFlashDecode<bfloat16_t, float, OUT_T, inputLayoutType, outputLayoutType,
                                                     s1TemplateType, s2TemplateType, dTemplateType, dVTemplateType>;
    using CubeBlockDummy = BaseApi::MixedQuantFlashMlaBlockCubeA16C4Dummy<float, inputLayoutType, s1TemplateType,
                                                                    s2TemplateType, dTemplateType, dVTemplateType,
                                                                    KvLayoutType>;
    using VecFaBlockDummy =
        BaseApi::MixedQuantFlashMlaBlockVecA16C4Dummy<float, OUT_T, inputLayoutType, outputLayoutType, s1TemplateType,
                                                 s2TemplateType, dTemplateType, dVTemplateType, hasAttenMask,
                                                 KvLayoutType, isFd>;
    using VecFdBlockDummy =
        BaseApi::MixedQuantFlashMlaBlockVecFlashDecodeDummy<bfloat16_t, float, OUT_T, inputLayoutType, outputLayoutType,
                                                          s1TemplateType, s2TemplateType, dTemplateType,
                                                          dVTemplateType>;
#ifdef __DAV_C310_CUBE__
    using Kernel = BaseApi::MixedQuantFlashMlaKernelA16C4<CubeBlock, VecFaBlockDummy, VecFdBlockDummy>;
#else
    using Kernel = BaseApi::MixedQuantFlashMlaKernelA16C4<CubeBlockDummy, VecFaBlock, VecFdBlock>;
#endif
    GET_TILING_DATA(tilingData, tiling);
    TPipe tPipe;
    Kernel op;
    op.Init(query, key, qDescale, kDescale, blockTable, cacheSeqLens, cuSeqLensQ, sequsedQ, attnMask, metadata, attnOut,
            softmaxLse, workspace, tilingData);
    op.Process();
}

template <uint8_t inOutLayoutType, uint16_t config, uint8_t quantMode, bool hasAttenMask, uint8_t KvLayoutType,
          bool isFd>
__global__ __aicore__ void fi_mixed_quant_flash_mla(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* qDescale,
                                           __gm__ uint8_t* kDescale, __gm__ uint8_t* blockTable,
                                           __gm__ uint8_t* cacheSeqLens, __gm__ uint8_t* cuSeqLensQ,
                                           __gm__ uint8_t* sequsedQ, __gm__ uint8_t* attnMask, __gm__ uint8_t* metadata,
                                           __gm__ uint8_t* attnOut, __gm__ uint8_t* softmaxLse,
                                           __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    REGISTER_TILING_DEFAULT(MixedQuantFlashMlaTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if (ORIG_DTYPE_Q == DT_BF16)
    if constexpr (quantMode == QFMLA_MLA_A16C4_MXFP4_PERBLOCK32) {
        mixed_quant_flash_mla_a16c4<bfloat16_t, inOutLayoutType, KvLayoutType, hasAttenMask, config, isFd>(
            query, key, qDescale, kDescale, blockTable, cacheSeqLens, cuSeqLensQ, sequsedQ, attnMask, metadata, attnOut,
            softmaxLse, workspace, tiling);
    }
#endif
}
