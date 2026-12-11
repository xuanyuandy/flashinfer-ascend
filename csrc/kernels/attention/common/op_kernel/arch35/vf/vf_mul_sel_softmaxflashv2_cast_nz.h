/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file vf_mul_sel_softmaxflashv2_cast_nz.h
 * \brief SoftmaxFlashV2 的 expSum/expMax 更新通路（本算子仅使用 UpdateExpSumAndExpMax）
 */
#ifndef MY_MUL_SEL_SOFTMAX_FLASH_V2_CAST_NZ_INTERFACE_H
#define MY_MUL_SEL_SOFTMAX_FLASH_V2_CAST_NZ_INTERFACE_H

#include "kernel_tensor.h"
#include "vf_basic_block_utils.h"
using namespace regbaseutil;

namespace FaVectorApi {
using AscendC::LocalTensor;

template <typename T, bool useNz = false>
__simd_vf__ inline void UpdateExpSumAndExpMaxImplVF(__ubuf__ T* maxUb, __ubuf__ T* inMaxUb, __ubuf__ T* expMaxUb,
                                                    __ubuf__ T* expSumUb, __ubuf__ T* inExpSumUb,
                                                    __ubuf__ T* tmpExpSumUb, __ubuf__ T* tmpMaxUb, const uint32_t m)
{
    if constexpr (useNz) {
        RegTensor<half> vreg_max;
        RegTensor<half> vreg_in_max;
        RegTensor<float> vreg_exp_sum;
        RegTensor<float> vreg_in_exp_sum;
        RegTensor<float> vreg_exp_max_even_fp32;
        RegTensor<float> vreg_exp_max_odd_fp32;
        RegTensor<half> vreg_exp_max_even;
        RegTensor<half> vreg_exp_max_odd;
        RegTensor<float> vreg_exp_max;
        RegTensor<float> vreg_exp_max_tmp;

        RegTensor<float> vreg_exp_sum_brc;
        RegTensor<float> vreg_exp_sum_update;
        MaskReg preg_all = CreateMask<half, MaskPattern::ALL>();
        // 注意：当m大于64的时候需要开启循环
        uint16_t cnt = CeilDivision(m, 64);
        for (int i = 0; i < cnt; i++) {
            LoadAlign(vreg_max, tmpMaxUb + i * 64);
            LoadAlign(vreg_in_max, inMaxUb + i * 64);
            ExpSub<float, half, RegLayout::ZERO>(vreg_exp_max_even_fp32, vreg_in_max, vreg_max, preg_all);
            ExpSub<float, half, RegLayout::ONE>(vreg_exp_max_odd_fp32, vreg_in_max, vreg_max, preg_all);
            Interleave(vreg_exp_max, vreg_exp_max_tmp, vreg_exp_max_even_fp32, vreg_exp_max_odd_fp32);
            StoreAlign<float, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ float*&)expMaxUb + i * 64, vreg_exp_max,
                                                             preg_all);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>((__ubuf__ T*&)maxUb + i * 64, vreg_max, preg_all);

            // x_sum = exp_max * insum + x_sum
            LoadAlign(vreg_in_exp_sum, (__ubuf__ float*&)inExpSumUb + i * 64);
            LoadAlign(vreg_exp_sum_brc, (__ubuf__ float*&)tmpExpSumUb + i * 64);
            Mul(vreg_exp_sum_update, vreg_exp_max, vreg_in_exp_sum, preg_all);
            Add(vreg_exp_sum_update, vreg_exp_sum_update, vreg_exp_sum_brc, preg_all);
            StoreAlign<float, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ float*&)expSumUb + i * 64, vreg_exp_sum_update,
                                                             preg_all);
        }
    } else {
        RegTensor<float> vreg_max;
        RegTensor<float> vreg_in_max;
        RegTensor<float> vreg_exp_sum;
        RegTensor<float> vreg_in_exp_sum;
        RegTensor<float> vreg_exp_max;
        RegTensor<float> vreg_exp_sum_brc;
        RegTensor<float> vreg_exp_sum_update;
        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
        // 注意：当m大于64的时候需要开启循环
        uint16_t cnt = CeilDivision(m, 64);
        for (int i = 0; i < cnt; i++) {
            LoadAlign(vreg_max, tmpMaxUb + i * 64);
            LoadAlign(vreg_in_max, inMaxUb + i * 64);
            ExpSub(vreg_exp_max, vreg_in_max, vreg_max, preg_all);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)expMaxUb + i * 64, vreg_exp_max, preg_all);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)maxUb + i * 64, vreg_max, preg_all);

            // x_sum = exp_max * insum + x_sum
            LoadAlign(vreg_in_exp_sum, inExpSumUb + i * 64);
            LoadAlign(vreg_exp_sum_brc, tmpExpSumUb + i * 64);
            Mul(vreg_exp_sum_update, vreg_exp_max, vreg_in_exp_sum, preg_all);
            Add(vreg_exp_sum_update, vreg_exp_sum_update, vreg_exp_sum_brc, preg_all);
            StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>((__ubuf__ T*&)expSumUb + i * 64, vreg_exp_sum_update,
                                                         preg_all);
        }
    }
}

template <typename T, bool useNz = false>
__aicore__ inline void UpdateExpSumAndExpMaxImpl(const LocalTensor<T>& expSumTensor, const LocalTensor<T>& maxTensor,
                                                 const LocalTensor<T>& expMaxTensor,
                                                 const LocalTensor<T>& inExpSumTensor,
                                                 const LocalTensor<T>& inMaxTensor,
                                                 const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t m)
{
    __ubuf__ T* maxUb = (__ubuf__ T*)maxTensor.GetPhyAddr();
    __ubuf__ T* inMaxUb = (__ubuf__ T*)inMaxTensor.GetPhyAddr();

    __ubuf__ T* expMaxUb = (__ubuf__ T*)expMaxTensor.GetPhyAddr();
    __ubuf__ T* expSumUb = (__ubuf__ T*)expSumTensor.GetPhyAddr();
    __ubuf__ T* inExpSumUb = (__ubuf__ T*)inExpSumTensor.GetPhyAddr();

    __ubuf__ T* tmpExpSumUb = (__ubuf__ T*)sharedTmpBuffer.GetPhyAddr();
    uint32_t repSize = floatRepSize;
    if constexpr (useNz) {
        repSize = halfRepSize;
    }
    __ubuf__ T* tmpMaxUb = (__ubuf__ T*)sharedTmpBuffer.GetPhyAddr() + repSize;
    UpdateExpSumAndExpMaxImplVF<T, useNz>(maxUb, inMaxUb, expMaxUb, expSumUb, inExpSumUb, tmpExpSumUb, tmpMaxUb, m);
}

template <typename T, bool useNz = false>
__aicore__ inline void UpdateExpSumAndExpMax(const LocalTensor<T>& expSumTensor, const LocalTensor<T>& maxTensor,
                                             const LocalTensor<T>& expMaxTensor, const LocalTensor<T>& inExpSumTensor,
                                             const LocalTensor<T>& inMaxTensor,
                                             const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t m)
{
    UpdateExpSumAndExpMaxImpl<T, useNz>(expSumTensor, maxTensor, expMaxTensor, inExpSumTensor, inMaxTensor,
                                        sharedTmpBuffer, m);
}

} // namespace FaVectorApi
#endif // MY_MUL_SEL_SOFTMAX_FLASH_V2_CAST_NZ_INTERFACE_H