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
 * \file mixed_quant_sparse_flash_mla_tiling.cpp
 * \brief Standalone arch22 host tiling for MixedQuantSparseFlashMla QM2 (512+64) CSA.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "exe_graph/runtime/tiling_context.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../fi_host_checks.h"
#include "../../op_kernel/arch22/mixed_quant_sparse_flash_mla_template_tiling_key_arch22.h"
#include "../../op_kernel/arch22/mixed_quant_sparse_flash_mla_tiling_data_arch22.h"

namespace optiling {
namespace {
constexpr uint32_t IN_Q = 0;
constexpr uint32_t IN_ORI_KV = 1;
constexpr uint32_t IN_CMP_KV = 2;
constexpr uint32_t IN_ORI_TABLE = 3;
constexpr uint32_t IN_CMP_TABLE = 4;
constexpr uint32_t IN_CMP_INDICES = 5;
constexpr uint32_t IN_SEQUSED_ORI = 6;
constexpr uint32_t IN_SEQUSED_CMP = 7;
constexpr uint32_t IN_CU_SEQLENS_Q = 8;
constexpr uint32_t IN_SEQUSED_Q = 9;
constexpr uint32_t IN_SINKS = 10;
constexpr uint32_t IN_METADATA = 11;

constexpr uint32_t ATTR_QUANT_MODE = 0;
constexpr uint32_t ATTR_ROPE_HEAD_DIM = 1;
constexpr uint32_t ATTR_SOFTMAX_SCALE = 2;
constexpr uint32_t ATTR_CMP_RATIO = 3;
constexpr uint32_t ATTR_ORI_MASK_MODE = 4;
constexpr uint32_t ATTR_CMP_MASK_MODE = 5;
constexpr uint32_t ATTR_ORI_WIN_LEFT = 6;
constexpr uint32_t ATTR_ORI_WIN_RIGHT = 7;
constexpr uint32_t ATTR_LAYOUT_Q = 8;
constexpr uint32_t ATTR_LAYOUT_KV = 9;
constexpr uint32_t ATTR_TOPK_VALUE_MODE = 10;
constexpr uint32_t ATTR_RETURN_LSE = 11;

constexpr int64_t QM2_NUM_HEADS_Q = 64;
constexpr int64_t QM2_QK_HEAD_DIM = 576;
constexpr int64_t QM2_ROPE_DIM = 64;
constexpr int64_t QM2_V_HEAD_DIM = 512;
constexpr int64_t QM2_BLOCK_SIZE = 128;
constexpr int64_t QM2_KV_RECORD_BYTES = 648;
constexpr int64_t QM2_GROUP_SIZE = 64;
constexpr int64_t QM2_TOPK = 2048;
constexpr int64_t QM2_MAX_TABLE_WIDTH = 8192;

const gert::Shape* StorageShape(gert::TilingContext* context, uint32_t idx)
{
    const auto* ss = context->GetInputShape(idx);
    return ss == nullptr ? nullptr : &ss->GetStorageShape();
}

const gert::Shape* OptionalStorageShape(gert::TilingContext* context, uint32_t idx)
{
    const auto* ss = context->GetOptionalInputShape(idx);
    return ss == nullptr ? nullptr : &ss->GetStorageShape();
}
} // namespace

ge::graphStatus TilingMixedQuantSparseFlashMla(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("FiMixedQuantSparseFlashMla", "tiling context is nullptr\n"),
                return ge::GRAPH_FAILED);
    const auto* attrs = context->GetAttrs();
    auto* platformInfo = context->GetPlatformInfo();
    auto* data = context->GetTilingData<MixedQuantSparseFlashMlaQm2TilingData>();
    auto* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);

    const auto* quantModePtr = attrs->GetAttrPointer<int64_t>(ATTR_QUANT_MODE);
    const auto* ropeDimPtr = attrs->GetAttrPointer<int64_t>(ATTR_ROPE_HEAD_DIM);
    const auto* scalePtr = attrs->GetAttrPointer<float>(ATTR_SOFTMAX_SCALE);
    const auto* cmpRatioPtr = attrs->GetAttrPointer<int64_t>(ATTR_CMP_RATIO);
    const auto* oriMaskPtr = attrs->GetAttrPointer<int64_t>(ATTR_ORI_MASK_MODE);
    const auto* cmpMaskPtr = attrs->GetAttrPointer<int64_t>(ATTR_CMP_MASK_MODE);
    const auto* winLeftPtr = attrs->GetAttrPointer<int64_t>(ATTR_ORI_WIN_LEFT);
    const auto* winRightPtr = attrs->GetAttrPointer<int64_t>(ATTR_ORI_WIN_RIGHT);
    const char* layoutQPtr = attrs->GetAttrPointer<char>(ATTR_LAYOUT_Q);
    const char* layoutKvPtr = attrs->GetAttrPointer<char>(ATTR_LAYOUT_KV);
    const auto* topkModePtr = attrs->GetAttrPointer<int64_t>(ATTR_TOPK_VALUE_MODE);
    const auto* returnLsePtr = attrs->GetAttrPointer<bool>(ATTR_RETURN_LSE);

    const int64_t quantMode = quantModePtr != nullptr ? *quantModePtr : 2;
    const int64_t ropeDim = ropeDimPtr != nullptr ? *ropeDimPtr : QM2_ROPE_DIM;
    const float softmaxScale = scalePtr != nullptr ? *scalePtr : (1.0F / std::sqrt(static_cast<float>(QM2_QK_HEAD_DIM)));
    const int64_t cmpRatio = cmpRatioPtr != nullptr ? *cmpRatioPtr : 1;
    const int64_t oriMaskMode = oriMaskPtr != nullptr ? *oriMaskPtr : 4;
    const int64_t cmpMaskMode = cmpMaskPtr != nullptr ? *cmpMaskPtr : 3;
    const int64_t winLeft = winLeftPtr != nullptr ? *winLeftPtr : 127;
    const int64_t winRight = winRightPtr != nullptr ? *winRightPtr : 0;
    const std::string layoutQ = layoutQPtr != nullptr ? std::string(layoutQPtr) : std::string("TND");
    const std::string layoutKv = layoutKvPtr != nullptr ? std::string(layoutKvPtr) : std::string("PA_BBND");
    const int64_t topkValueMode = topkModePtr != nullptr ? *topkModePtr : 1;
    const bool returnLse = returnLsePtr != nullptr && *returnLsePtr;

    OP_CHECK_IF(quantMode != 2 || ropeDim != QM2_ROPE_DIM || cmpRatio != 1 || oriMaskMode != 4 ||
                    (cmpMaskMode != 0 && cmpMaskMode != 3) || winLeft != 127 || winRight != 0 ||
                    topkValueMode != 1 || (layoutQ != "TND" && layoutQ != "BSND") || layoutKv != "PA_BBND" ||
                    !std::isfinite(softmaxScale) || softmaxScale <= 0.0F,
                OP_LOGE("FiMixedQuantSparseFlashMla", "invalid QM2 arch22 CSA attributes\n"),
                return ge::GRAPH_FAILED);

    const bool isTnd = (layoutQ == "TND");
    const gert::Shape* qShape = StorageShape(context, IN_Q);
    const gert::Shape* oriKvShape = StorageShape(context, IN_ORI_KV);
    const gert::Shape* cmpKvShape = StorageShape(context, IN_CMP_KV);
    const gert::Shape* oriTableShape = StorageShape(context, IN_ORI_TABLE);
    const gert::Shape* cmpTableShape = StorageShape(context, IN_CMP_TABLE);
    const gert::Shape* cmpIdxShape = StorageShape(context, IN_CMP_INDICES);
    const gert::Shape* seqOriShape = StorageShape(context, IN_SEQUSED_ORI);
    const gert::Shape* seqCmpShape = StorageShape(context, IN_SEQUSED_CMP);
    const gert::Shape* cuQShape = OptionalStorageShape(context, IN_CU_SEQLENS_Q);
    const gert::Shape* seqQShape = OptionalStorageShape(context, IN_SEQUSED_Q);
    const gert::Shape* sinksShape = OptionalStorageShape(context, IN_SINKS);
    const gert::Shape* metaShape = OptionalStorageShape(context, IN_METADATA);
    OP_CHECK_NULL_WITH_CONTEXT(context, qShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, oriKvShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, cmpKvShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, oriTableShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, cmpTableShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, cmpIdxShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, seqOriShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, seqCmpShape);

    auto validKv = [](const gert::Shape* s) {
        return s != nullptr && s->GetDimNum() == 4U && s->GetDim(0) > 0 && s->GetDim(1) == QM2_BLOCK_SIZE &&
               s->GetDim(2) == 1 && s->GetDim(3) == QM2_KV_RECORD_BYTES;
    };
    OP_CHECK_IF(!validKv(oriKvShape) || !validKv(cmpKvShape),
                OP_LOGE("FiMixedQuantSparseFlashMla", "ori_kv/cmp_kv must have shape [blocks, 128, 1, 648]\n"),
                return ge::GRAPH_FAILED);

    uint32_t batchSize = 0U;
    uint32_t qSeqSize = 0U;
    uint64_t queryTokens = 0ULL;
    if (isTnd) {
        OP_CHECK_IF(qShape->GetDimNum() != 3U || qShape->GetDim(0) <= 0 || qShape->GetDim(1) != QM2_NUM_HEADS_Q ||
                        qShape->GetDim(2) != QM2_QK_HEAD_DIM,
                    OP_LOGE("FiMixedQuantSparseFlashMla", "TND q must have shape [Tq, 64, 576]\n"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(cuQShape == nullptr || cuQShape->GetDimNum() != 1U || cuQShape->GetDim(0) < 2,
                    OP_LOGE("FiMixedQuantSparseFlashMla", "TND requires cu_seqlens_q [B + 1]\n"),
                    return ge::GRAPH_FAILED);
        batchSize = static_cast<uint32_t>(cuQShape->GetDim(0) - 1);
        queryTokens = static_cast<uint64_t>(qShape->GetDim(0));
        OP_CHECK_IF(cmpIdxShape->GetDimNum() != 3U || cmpIdxShape->GetDim(0) != qShape->GetDim(0) ||
                        cmpIdxShape->GetDim(1) != 1 || cmpIdxShape->GetDim(2) != QM2_TOPK,
                    OP_LOGE("FiMixedQuantSparseFlashMla", "TND cmp_sparse_indices must be [Tq, 1, 2048]\n"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(qShape->GetDimNum() != 4U || qShape->GetDim(0) <= 0 || qShape->GetDim(1) <= 0 ||
                        qShape->GetDim(2) != QM2_NUM_HEADS_Q || qShape->GetDim(3) != QM2_QK_HEAD_DIM,
                    OP_LOGE("FiMixedQuantSparseFlashMla", "BSND q must have shape [B, Sq, 64, 576]\n"),
                    return ge::GRAPH_FAILED);
        batchSize = static_cast<uint32_t>(qShape->GetDim(0));
        qSeqSize = static_cast<uint32_t>(qShape->GetDim(1));
        queryTokens = static_cast<uint64_t>(batchSize) * static_cast<uint64_t>(qSeqSize);
        OP_CHECK_IF(cmpIdxShape->GetDimNum() != 4U || cmpIdxShape->GetDim(0) != qShape->GetDim(0) ||
                        cmpIdxShape->GetDim(1) != qShape->GetDim(1) || cmpIdxShape->GetDim(2) != 1 ||
                        cmpIdxShape->GetDim(3) != QM2_TOPK,
                    OP_LOGE("FiMixedQuantSparseFlashMla", "BSND cmp_sparse_indices must be [B, Sq, 1, 2048]\n"),
                    return ge::GRAPH_FAILED);
    }

    OP_CHECK_IF(oriTableShape->GetDimNum() != 2U || cmpTableShape->GetDimNum() != 2U ||
                    oriTableShape->GetDim(0) != static_cast<int64_t>(batchSize) ||
                    cmpTableShape->GetDim(0) != static_cast<int64_t>(batchSize) ||
                    oriTableShape->GetDim(1) <= 0 || oriTableShape->GetDim(1) > QM2_MAX_TABLE_WIDTH ||
                    cmpTableShape->GetDim(1) <= 0 || cmpTableShape->GetDim(1) > QM2_MAX_TABLE_WIDTH,
                OP_LOGE("FiMixedQuantSparseFlashMla", "page tables must be [B, 1..8192]\n"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(seqOriShape->GetDimNum() != 1U || seqOriShape->GetDim(0) != static_cast<int64_t>(batchSize) ||
                    seqCmpShape->GetDimNum() != 1U || seqCmpShape->GetDim(0) != static_cast<int64_t>(batchSize),
                OP_LOGE("FiMixedQuantSparseFlashMla", "seqused_ori_kv/seqused_cmp_kv must be [B]\n"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(seqQShape != nullptr &&
                    (seqQShape->GetDimNum() != 1U || seqQShape->GetDim(0) != static_cast<int64_t>(batchSize)),
                OP_LOGE("FiMixedQuantSparseFlashMla", "seqused_q must be [B]\n"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(sinksShape != nullptr &&
                    (sinksShape->GetDimNum() != 1U || sinksShape->GetDim(0) != QM2_NUM_HEADS_Q),
                OP_LOGE("FiMixedQuantSparseFlashMla", "sinks must be [64]\n"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(metaShape != nullptr &&
                    (metaShape->GetDimNum() != 1U || metaShape->GetDim(0) != MQSMLA_ARCH22_QM2_METADATA_SIZE),
                OP_LOGE("FiMixedQuantSparseFlashMla", "metadata must be [2048]\n"),
                return ge::GRAPH_FAILED);

    constexpr uint32_t VECTORS_PER_BLOCK = 2U;
    constexpr uint32_t KV_TILE_DECODE = 512U;
    constexpr uint32_t KV_TILE_PREDEQ = 512U;
    constexpr uint32_t KV_RING_ALLOC_DECODE = 4U;
    constexpr uint32_t KV_RING_ALLOC_PREDEQ = 3U;
    constexpr uint32_t PRELOAD_NUM = 2U;
    constexpr uint32_t BF16_BYTES = 2U;
    constexpr uint32_t FP32_BYTES = 4U;
    constexpr uint32_t CMP_PLAN_BYTES = 16U * 1024U;
    auto align1k = [](uint32_t value) { return (value + 1023U) & ~1023U; };

    platform_ascendc::PlatformAscendC platform(platformInfo);
    const uint32_t mixCores = GetSmlaBlockNum(platform.GetCoreNumAic(), platform.GetCoreNumAiv(), VECTORS_PER_BLOCK);
    OP_CHECK_IF(mixCores == 0U, OP_LOGE("FiMixedQuantSparseFlashMla", "insufficient cores for one MIX block\n"),
                return ge::GRAPH_FAILED);

    const uint32_t oriTableWidth = static_cast<uint32_t>(oriTableShape->GetDim(1));
    const uint32_t cmpTableWidth = static_cast<uint32_t>(cmpTableShape->GetDim(1));
    const uint64_t maxOriS2 = static_cast<uint64_t>(oriTableWidth) * static_cast<uint64_t>(QM2_BLOCK_SIZE);
    const uint64_t maxCmpS2 = static_cast<uint64_t>(cmpTableWidth) * static_cast<uint64_t>(QM2_BLOCK_SIZE);

    *data = {};
    data->batchSize = batchSize;
    data->qSeqSize = qSeqSize;
    data->queryTokens = queryTokens;
    data->oriPhysicalBlocks = static_cast<uint64_t>(oriKvShape->GetDim(0));
    data->cmpPhysicalBlocks = static_cast<uint64_t>(cmpKvShape->GetDim(0));
    data->qkHeadDim = static_cast<uint32_t>(QM2_QK_HEAD_DIM);
    data->ropeHeadDim = static_cast<uint32_t>(QM2_ROPE_DIM);
    data->vHeadDim = static_cast<uint32_t>(QM2_V_HEAD_DIM);
    data->kvBlockSize = static_cast<uint32_t>(QM2_BLOCK_SIZE);
    data->kvFeatBytes = data->vHeadDim + data->ropeHeadDim * BF16_BYTES;
    data->kvScaleBytes = data->vHeadDim / static_cast<uint32_t>(QM2_GROUP_SIZE);
    data->kvBlockBytes = data->kvBlockSize * (data->kvFeatBytes + data->kvScaleBytes);
    data->oriTableWidth = oriTableWidth;
    data->cmpTableWidth = cmpTableWidth;
    data->cmpTopk = static_cast<uint32_t>(QM2_TOPK);
    data->cmpMaskMode = static_cast<uint32_t>(cmpMaskMode);
    data->hasSinks = sinksShape != nullptr ? 1U : 0U;
    data->hasSeqUsedQ = seqQShape != nullptr ? 1U : 0U;
    data->hasMetadata = metaShape != nullptr ? 1U : 0U;
    data->returnSoftmaxLse = returnLse ? 1U : 0U;
    data->softmaxScale = softmaxScale;
    data->kvTile = KV_TILE_DECODE;

    // V4 two-phase pre-dequant eligibility (2560 MiB cap for q >= 2048).
    constexpr uint64_t PRE_DEQUANT_PAGE_BYTES = 128ULL * 576ULL * 2ULL; // 144 KiB
    constexpr uint64_t PRE_DEQUANT_WS_CAP_SMALL = 1024ULL << 20;
    constexpr uint64_t PRE_DEQUANT_WS_CAP_LARGE = 2560ULL << 20;
    data->enablePreDequant = 0U;
    data->preDequantPageTokens = 128U;
    {
        const uint64_t oriPages = data->oriPhysicalBlocks;
        const uint64_t cmpPages = data->cmpPhysicalBlocks;
        const uint64_t wsKv = (oriPages + cmpPages) * PRE_DEQUANT_PAGE_BYTES;
        const uint64_t cap = (data->queryTokens >= 2048ULL) ? PRE_DEQUANT_WS_CAP_LARGE : PRE_DEQUANT_WS_CAP_SMALL;
        const uint64_t cmpTopk = static_cast<uint64_t>(data->cmpTopk);
        const uint64_t effTokPerQ = (maxOriS2 < 128ULL ? maxOriS2 : 128ULL) +
                                    (maxCmpS2 < cmpTopk ? maxCmpS2 : cmpTopk);
        const uint64_t reuseDenom = (oriPages > 0ULL ? oriPages : 1ULL) * 128ULL;
        const double reuseRatio =
            static_cast<double>(data->queryTokens) * static_cast<double>(effTokPerQ) /
            static_cast<double>(reuseDenom);
        const double minRatio = (wsKv <= (96ULL << 20)) ? 4.0 : 6.0;
        if (data->queryTokens >= static_cast<uint64_t>(mixCores) && wsKv <= cap && reuseRatio >= minRatio) {
            data->enablePreDequant = 1U;
        }
    }

    // Small-B Decode Split-KV & Split-Heads selection (exact V4 policy).
    data->splitHeads = 1U;
    data->splitK = 1U;
    data->splitRowBegin = static_cast<uint32_t>(data->queryTokens);
    data->splitSlotBytes = 0U;
    data->splitKvOffset = 0ULL;
    data->splitRankSlice = 0U;
    uint32_t blockDim = mixCores;
    if (data->enablePreDequant == 0U && (data->cmpMaskMode == 0U || data->cmpMaskMode == 3U) &&
        data->queryTokens > 0ULL && data->cmpTopk >= 512U && maxOriS2 >= 1024ULL && maxCmpS2 >= 1024ULL) {
        auto maxTokForSplit = [](uint32_t s, uint32_t topk) -> uint32_t {
            const uint32_t oriBias = (topk >= 512U) ? 128U : 0U;
            const uint32_t effTotal = topk + oriBias;
            const uint32_t align = (topk >= 1024U) ? 256U : 64U;
            uint32_t prev = 0U;
            uint32_t worst = 0U;
            for (uint32_t k = 0U; k < s; ++k) {
                uint32_t end = topk;
                if (k + 1U < s) {
                    const uint32_t pos = ((k + 1U) * effTotal + s / 2U) / s;
                    const uint32_t raw = (pos > oriBias) ? (pos - oriBias) : 0U;
                    end = ((raw + align / 2U) / align) * align;
                    if (end > topk) {
                        end = topk;
                    }
                    if (end < prev) {
                        end = prev;
                    }
                }
                const uint32_t tok = (end - prev) + (k == 0U ? oriBias : 0U);
                if (tok > worst) {
                    worst = tok;
                }
                prev = end;
            }
            return worst;
        };
        const uint64_t q = data->queryTokens;
        // Saturated logical index array (maxCmpS2 <= topk): only maxCmpS2 slots
        // can ever be valid, so score the split by the real token count and
        // slice the compacted plan by rank at runtime (splitRankSlice) instead
        // of by raw slot range.
        const bool saturated = maxCmpS2 < static_cast<uint64_t>(data->cmpTopk);
        const uint32_t effTopk =
            saturated ? static_cast<uint32_t>(maxCmpS2) : data->cmpTopk;
        if (q <= mixCores) {
            uint32_t bestS = 1U;
            uint64_t bestScore = static_cast<uint64_t>(effTopk) + 128ULL;
            for (uint32_t s = 2U; s <= 5U; ++s) {
                const uint64_t waves = (q * s + mixCores - 1ULL) / mixCores;
                const uint64_t score = waves * static_cast<uint64_t>(maxTokForSplit(s, effTopk));
                if (score * 100ULL < bestScore * 85ULL) {
                    bestScore = score;
                    bestS = s;
                }
            }
            if (bestS > 1U) {
                // Never split below one kvTile of real tokens per task: extra
                // splits then add no pipeline overlap but do add a softmax
                // partial (and a merge rescale) per row.
                const uint32_t minSForOneTile =
                    (effTopk + KV_TILE_DECODE - 1U) / KV_TILE_DECODE;
                if (bestS > minSForOneTile && minSForOneTile >= 2U) {
                    bestS = minSForOneTile;
                }
                data->splitK = bestS;
                data->splitRowBegin = 0U;
                blockDim = mixCores;
            }
        } else if (q <= 4ULL * mixCores) {
            const uint32_t rem = static_cast<uint32_t>(q % mixCores);
            if (rem > 0U && rem <= mixCores / 2U) {
                const uint32_t tailS = std::min<uint32_t>(5U, mixCores / rem);
                if (tailS >= 2U) {
                    data->splitK = tailS;
                    data->splitRowBegin = static_cast<uint32_t>(q - rem);
                    blockDim = mixCores;
                }
            }
        }
    }
    if (data->splitK > 1U && maxCmpS2 < static_cast<uint64_t>(data->cmpTopk)) {
        data->splitRankSlice = 1U;
    }
    if (data->enablePreDequant == 0U && data->splitK == 1U &&
        data->queryTokens > 0ULL && data->queryTokens < 2ULL * mixCores) {
        auto ceilWaves = [mixCores](uint64_t tasks) -> uint64_t {
            return (tasks + mixCores - 1ULL) / mixCores;
        };
        const uint64_t baseWaves = ceilWaves(data->queryTokens);
        uint32_t bestSplit = 1U;
        for (uint32_t s : {2U, 4U}) {
            if (ceilWaves(data->queryTokens * s) == baseWaves) {
                bestSplit = s;
            }
        }
        data->splitHeads = bestSplit;
        blockDim = static_cast<uint32_t>(std::min<uint64_t>(mixCores, data->queryTokens * data->splitHeads));
    }
    if (data->enablePreDequant != 0U) {
        data->splitHeads = 1U;
        data->splitK = 1U;
        data->splitRowBegin = static_cast<uint32_t>(data->queryTokens);
        blockDim = mixCores;
    }
    data->mTile = static_cast<uint32_t>(QM2_NUM_HEADS_Q) / data->splitHeads;
    data->blockDim = blockDim;

    const bool preDequantL1 = (data->enablePreDequant != 0U);
    // V5 Track A: rank-sliced (saturated, maxCmpS2 < cmpTopk) Decode slices
    // are <= 1k real tokens per task. A 256-token tile both balances them into
    // <= 2 tiles and keeps 50% of each tile resident in l1Hold_; it also cuts
    // the per-split softmax renormalisation error enough to stay inside the
    // CANN same-precision comparator at S2=1k. Raw-slot sliced large-S2 Decode
    // is faster at 512 and keeps the V4 tile geometry bit-for-bit.
    constexpr uint32_t KV_TILE_RANK_SLICE = 256U;
    const uint32_t kvTile = preDequantL1 ? KV_TILE_PREDEQ
                                         : ((data->splitK > 1U && data->splitRankSlice != 0U)
                                                ? KV_TILE_RANK_SLICE
                                                : KV_TILE_DECODE);
    const uint32_t kvRingAlloc = preDequantL1 ? KV_RING_ALLOC_PREDEQ : KV_RING_ALLOC_DECODE;
    data->kvTile = kvTile;

    auto& gm = data->workspace;
    const uint32_t kvSlotElems = kvTile * data->qkHeadDim;
    const uint32_t scoreSlotElems = data->mTile * kvTile;
    const uint32_t mm2SlotElems = data->mTile * data->vHeadDim;
    const uint32_t vec2SlotElems = preDequantL1 ? 0U : (data->mTile * data->vHeadDim);
    gm.kvSlotElems = kvSlotElems;
    gm.mm1SlotElems = scoreSlotElems;
    gm.vec1SlotElems = scoreSlotElems;
    gm.mm2SlotElems = mm2SlotElems;
    gm.vec2SlotElems = vec2SlotElems;
    gm.cmpPlanBytes = CMP_PLAN_BYTES;
    uint32_t cursor = 0U;
    gm.kvMergeOffset = cursor;
    cursor += align1k(kvRingAlloc * kvSlotElems * BF16_BYTES);
    gm.mm1ResOffset = cursor;
    cursor += align1k(PRELOAD_NUM * scoreSlotElems * FP32_BYTES);
    gm.vec1ResOffset = cursor;
    cursor += align1k(PRELOAD_NUM * scoreSlotElems * BF16_BYTES);
    gm.mm2ResOffset = cursor;
    cursor += align1k(PRELOAD_NUM * mm2SlotElems * FP32_BYTES);
    gm.vec2ResOffset = cursor;
    cursor += align1k(PRELOAD_NUM * vec2SlotElems * FP32_BYTES);
    gm.cmpPlanOffset = cursor;
    cursor += align1k(CMP_PLAN_BYTES);
    gm.coreBytes = cursor;

    uint64_t wsBytes = static_cast<uint64_t>(blockDim) * gm.coreBytes;
    if (data->enablePreDequant != 0U) {
        const uint64_t oriKvBytes = data->oriPhysicalBlocks * 128ULL * 576ULL * BF16_BYTES;
        const uint64_t cmpKvBytes = data->cmpPhysicalBlocks * 128ULL * 576ULL * BF16_BYTES;
        const uint64_t zeroSentinelBytes = align1k(16U * 576U * BF16_BYTES);
        data->preDequantOriNopeOffset = wsBytes;
        wsBytes += oriKvBytes;
        data->preDequantCmpNopeOffset = wsBytes;
        wsBytes += cmpKvBytes;
        data->preDequantOriRopeOffset = wsBytes;
        wsBytes += zeroSentinelBytes;
        data->preDequantCmpRopeOffset = 0ULL;
        data->preDequantBytes = wsBytes - static_cast<uint64_t>(blockDim) * gm.coreBytes;
    }
    if (data->splitK > 1U) {
        const uint32_t oBytes = 2U * data->mTile * 256U * FP32_BYTES;
        const uint32_t msBytes = 2U * data->mTile * FP32_BYTES;
        data->splitSlotBytes = align1k(oBytes + msBytes);
        data->splitKvOffset = wsBytes;
        const uint64_t numSplitRows = data->queryTokens - data->splitRowBegin;
        wsBytes += numSplitRows * static_cast<uint64_t>(data->splitK) * data->splitSlotBytes;
    }
    workspaces[0] = platform.GetLibApiWorkSpaceSize() + static_cast<size_t>(wsBytes);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(
        GET_TPL_TILING_KEY(static_cast<uint64_t>(isTnd ? MQSMLA_QM2_LAYOUT_TND : MQSMLA_QM2_LAYOUT_BSND)));
    context->SetScheduleMode((data->enablePreDequant != 0U || data->splitK > 1U) ? 1 : 0);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

IMPL_OP_OPTILING(FiMixedQuantSparseFlashMla).Tiling(optiling::TilingMixedQuantSparseFlashMla);
