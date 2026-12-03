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
 * \file mixed_quant_sparse_flash_mla_tiling_data_arch22.h
 * \brief Standalone QM2 (FP8 planar 512+64) CSA tiling data and metadata indices.
 */

#ifndef MIXED_QUANT_SPARSE_FLASH_MLA_TILING_DATA_ARCH22_H
#define MIXED_QUANT_SPARSE_FLASH_MLA_TILING_DATA_ARCH22_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

namespace optiling {

// Compatible FA metadata slot layout (optional metadata tensor; 2048 int32 elements).
constexpr uint32_t FA_METADATA_SIZE = 9U;
constexpr uint32_t FA_CORE_ENABLE_INDEX = 0U;
constexpr uint32_t FA_BN2_START_INDEX = 1U;
constexpr uint32_t FA_M_START_INDEX = 2U;
constexpr uint32_t FA_BN2_END_INDEX = 4U;
constexpr uint32_t FA_M_END_INDEX = 5U;
constexpr int64_t MQSMLA_ARCH22_QM2_METADATA_SIZE = 2048;

inline uint32_t GetSmlaBlockNum(uint32_t cubes, uint32_t vectors, uint32_t vectorsPerBlock)
{
    const uint32_t vectorBlocks = vectors < vectorsPerBlock ? vectors : vectors / vectorsPerBlock;
    return cubes < vectorBlocks ? cubes : vectorBlocks;
}

// MIX core i starts at GetUserWorkspace(workspace) + i * coreBytes.
// Every region is 1 KiB aligned so per-core strides stay friendly to AIC fixpipe.
struct MixedQuantSparseFlashMlaQm2Workspace {
    uint32_t kvMergeOffset;
    uint32_t mm1ResOffset;
    uint32_t vec1ResOffset;
    uint32_t mm2ResOffset;
    uint32_t vec2ResOffset;
    uint32_t cmpPlanOffset;
    uint32_t kvSlotElems;
    uint32_t mm1SlotElems;
    uint32_t vec1SlotElems;
    uint32_t mm2SlotElems;
    uint32_t vec2SlotElems;
    uint32_t cmpPlanBytes;
    uint32_t coreBytes;
};

struct MixedQuantSparseFlashMlaQm2TilingData {
    uint64_t queryTokens;
    uint64_t oriPhysicalBlocks;
    uint64_t cmpPhysicalBlocks;
    uint32_t batchSize;
    uint32_t qSeqSize; // BSND batch stride. TND uses cu_seqlens_q.
    uint32_t qkHeadDim;
    uint32_t vHeadDim;
    uint32_t ropeHeadDim;
    uint32_t kvBlockSize;
    uint32_t kvBlockBytes;
    uint32_t kvFeatBytes;
    uint32_t kvScaleBytes;
    uint32_t oriTableWidth;
    uint32_t cmpTableWidth;
    uint32_t cmpTopk;
    uint32_t cmpMaskMode;
    uint32_t hasSinks;
    uint32_t hasSeqUsedQ;
    uint32_t returnSoftmaxLse;
    uint32_t splitHeads;
    uint32_t blockDim;
    uint32_t mTile;
    uint32_t kvTile;
    float softmaxScale;
    MixedQuantSparseFlashMlaQm2Workspace workspace;
    uint32_t enablePreDequant;
    uint32_t preDequantPageTokens;
    uint64_t preDequantOriNopeOffset;
    uint64_t preDequantOriRopeOffset;
    uint64_t preDequantCmpNopeOffset;
    uint64_t preDequantCmpRopeOffset;
    uint64_t preDequantBytes;
    uint32_t splitK;
    uint32_t splitRowBegin;
    uint32_t splitSlotBytes;
    uint64_t splitKvOffset;
    // V5 Track A: when the logical CMP index array is saturated (maxCmpS2 <
    // cmpTopk) a raw slot-range cut is very unbalanced. With this flag each
    // split instead builds the full compacted plan once and keeps its exact
    // rank range [s*cnt/K, (s+1)*cnt/K), giving perfectly even KV work.
    uint32_t splitRankSlice;
    uint32_t hasMetadata;
};

} // namespace optiling

#endif // MIXED_QUANT_SPARSE_FLASH_MLA_TILING_DATA_ARCH22_H
