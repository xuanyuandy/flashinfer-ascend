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
 * \file mega_mhc_tiling_data.h
 * \brief mega_mhc TilingData 设备侧 POD 定义（Host/Kernel 共享布局）
 *
 * CANN 的 op-package 内核构建不会从 op_host 的 BEGIN_TILING_DATA_DEF 自动生成
 * 设备侧结构体（include 到的是 toolkit 自带的通用
 * highlevel_api/kernel_tiling/kernel_tiling.h，只有 TCubeTiling 等公共类型）。
 * 因此与 histgram / merge_chunk2 / mla_epilogue 等算子一致，这里显式给出 POD；
 * Host 侧仍用 BEGIN_TILING_DATA_DEF + FI_REGISTER_TILING 生成写入缓冲。
 *
 * 字段顺序、类型必须与 op_host/arch22/mega_mhc_tiling.h 中
 * BEGIN_TILING_DATA_DEF(MegaMhcTilingData) 逐项一致：
 *   9 x uint32 + int64(t+4 对齐填充) + 2 x float + uint32 + 12 x uint32
 *   + 7 x uint32 + 5 x uint64，共 176 B（自然对齐布局与宏生成的字节布局相同）。
 */

#ifndef _MEGA_MHC_TILING_DATA_H_
#define _MEGA_MHC_TILING_DATA_H_

#include "kernel_tiling/kernel_tiling.h"

struct MegaMhcTilingData {
    // 基础标量
    uint32_t bs;
    uint32_t d;
    uint32_t hcMult;
    uint32_t hcMultAlign;
    uint32_t k;
    uint32_t mixHc;
    uint32_t mixHcAlign;
    uint32_t isEmpty;
    uint32_t stageABf16;
    int64_t iterTimes;
    float hcEps;
    float normEps;
    uint32_t reserved1;
    // Cube 分核（阶段 B）
    uint32_t cubeBlockDimM;
    uint32_t cubeBlockDimK;
    uint32_t kDimNum;
    uint32_t multCoreSplitMSize;
    uint32_t splitKSize;
    uint32_t mL1Size;
    uint32_t kL1Size;
    uint32_t kChunkSize;
    uint32_t kStagingPitch;
    uint32_t dSegMax;
    uint32_t aivProdBlocks;
    uint32_t gramStride;
    // 阶段 C 分核
    uint32_t cRowsPerCore;
    uint32_t cBlockNum;
    uint32_t cRowTail;
    uint32_t activeRowFactor;
    uint32_t dFactor;
    uint32_t dChunkLoop;
    uint32_t stageCStream;
    // workspace（用户区字节数，均已 512 B 对齐）
    uint64_t wsHq;
    uint64_t wsMix;
    uint64_t wsSquareSum;
    uint64_t wsTotalBytes;
    uint64_t wsFn;
};

// Host 侧宏定义为 176 B；设备侧自然对齐布局必须一致，否则 tiling 字段错位。
static_assert(sizeof(MegaMhcTilingData) == 176, "MegaMhcTilingData layout must match host");

#endif // _MEGA_MHC_TILING_DATA_H_
