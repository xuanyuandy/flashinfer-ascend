/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under
 * the terms of CANN Open Software License Agreement Version 2.0 (the "License").
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file mixed_quant_sparse_flash_mla_qm2_kernel.h
 * \brief QM2 (FP8 planar 512+64) CSA kernel: 512-token tiles with a 3-stage
 *        asynchronous preload pipeline.
 *
 * One pipeline iteration drives
 *     Vec0(t) // Mm1(t) // Vec1(t-1) // Mm2(t-1) // Vec2(t-2)
 * across three RunInfo descriptors and three GM KV ring slots. Tile
 * enumeration is fully deterministic on both cores from the row's ORI window
 * and the per-row CMP plan count, so no per-tile mailbox traffic is needed.
 */

#ifndef MIXED_QUANT_SPARSE_FLASH_MLA_QM2_KERNEL_H
#define MIXED_QUANT_SPARSE_FLASH_MLA_QM2_KERNEL_H

#include "mixed_quant_sparse_flash_mla_qm2_cache.h"
#include "mixed_quant_sparse_flash_mla_qm2_cube.h"
#include "mixed_quant_sparse_flash_mla_qm2_softmax.h"
#include "mixed_quant_sparse_flash_mla_tiling_data_arch22.h"

namespace MqsmlaQm2 {
using namespace AscendC;

template <bool IsTnd>
class Kernel {
public:
    __aicore__ inline void Init(TPipe &pipe, const optiling::MixedQuantSparseFlashMlaQm2TilingData &data,
                                GM_ADDR q, GM_ADDR ori, GM_ADDR cmp, GM_ADDR oriTable, GM_ADDR cmpTable,
                                GM_ADDR cmpIndices, GM_ADDR cuQ, GM_ADDR usedQ, GM_ADDR usedOri, GM_ADDR usedCmp,
                                GM_ADDR sinks, GM_ADDR metadata, GM_ADDR out, GM_ADDR lse, GM_ADDR workspace)
    {
        data_ = data;
        kvTile_ = data.kvTile > 0U ? data.kvTile : KVTILE;
        q_ = reinterpret_cast<__gm__ bfloat16_t *>(q);
        out_ = reinterpret_cast<__gm__ bfloat16_t *>(out);
        lse_ = data.returnSoftmaxLse ? reinterpret_cast<__gm__ float *>(lse) : nullptr;
        sinks_ = data.hasSinks ? reinterpret_cast<__gm__ float *>(sinks) : nullptr;
        if constexpr (IsTnd) {
            cuQ_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(cuQ));
        }
        if (data.hasSeqUsedQ) {
            usedQ_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(usedQ));
        }
        usedOri_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(usedOri));
        usedCmp_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(usedCmp));
        oriTable_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(oriTable));
        if (data.hasMetadata != 0U && metadata != nullptr) {
            metadata_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(metadata));
        }

        auto core = workspace + static_cast<uint64_t>(mixCore()) * data.workspace.coreBytes;
        for (uint32_t i = 0U; i < KV_RING; ++i) {
            kvRing_[i] = reinterpret_cast<__gm__ bfloat16_t *>(core + data.workspace.kvMergeOffset) +
                         static_cast<uint64_t>(i) * data.workspace.kvSlotElems;
        }
        oriRing_ = reinterpret_cast<__gm__ bfloat16_t *>(core + data.workspace.kvMergeOffset) +
                   static_cast<uint64_t>(KV_RING) * data.workspace.kvSlotElems;
        for (uint32_t i = 0U; i < 2U; ++i) {
            mm1Slot_[i] = core + data.workspace.mm1ResOffset + i * data.workspace.mm1SlotElems * sizeof(float);
            vec1Slot_[i] = core + data.workspace.vec1ResOffset + i * data.workspace.vec1SlotElems * sizeof(bfloat16_t);
            mm2Slot_[i] = core + data.workspace.mm2ResOffset + i * data.workspace.mm2SlotElems * sizeof(float);
            vec2Slot_[i] = core + data.workspace.vec2ResOffset + i * data.workspace.vec2SlotElems * sizeof(float);
        }
        planGm_ = reinterpret_cast<__gm__ int32_t *>(core + data.workspace.cmpPlanOffset);
        cmpIdxRaw_ = reinterpret_cast<__gm__ int32_t *>(cmpIndices);

        // V3 Part B: Phase-1 planar BF16 arrays live after every per-core arena.
        // ori_kv and cmp_kv being the same tensor (cmp_ratio == 1) lets the CMP
        // arrays alias the ORI ones, halving both Phase-1 work and footprint.
        sharedKv_ = (ori == cmp);
        if (data.enablePreDequant != 0U) {
            preOriNope_ = reinterpret_cast<__gm__ bfloat16_t *>(workspace + data.preDequantOriNopeOffset);
            zeroSentinel_ = reinterpret_cast<__gm__ bfloat16_t *>(workspace + data.preDequantOriRopeOffset);
            preOriRope_ = nullptr;
            preCmpNope_ = reinterpret_cast<__gm__ bfloat16_t *>(
                workspace + (sharedKv_ ? data.preDequantOriNopeOffset : data.preDequantCmpNopeOffset));
            preCmpRope_ = nullptr;
        }
        if (data.splitK > 1U) {
            splitBase_ = reinterpret_cast<__gm__ float *>(workspace + data.splitKvOffset);
        }

        if ASCEND_IS_AIV {
            lane_ = GetSubBlockIdx();
            pipe.InitBuffer(arenaBuf_, Qm2Ub::ARENA_BYTES);
            auto arena = arenaBuf_.Get<uint8_t>();
            cache_.Init(pipe, arena, data, ori, cmp, reinterpret_cast<__gm__ int32_t *>(oriTable),
                        reinterpret_cast<__gm__ int32_t *>(cmpTable), reinterpret_cast<__gm__ int32_t *>(cmpIndices),
                        lane_);
            if (data.enablePreDequant != 0U) {
                cache_.EnablePreDequant(preOriNope_, preOriRope_, preCmpNope_, preCmpRope_);
            }
            vector_.Init(pipe, arena, data.mTile, data.softmaxScale, data.hasSinks, sinks_, lane_,
                         data.enablePreDequant != 0U);
        } else {
            planSToMte2Event_ = pipe.AllocEventID<HardEvent::S_MTE2>();
            cube_.Init(pipe, data.mTile, kvTile_);
        }
    }

    __aicore__ inline void Process()
    {
        // Phase 1 has to run before any core_enable early return and before the
        // AIC pre-credits KV_FREE / PLAN_FREE: SyncAll<false>() is a rendezvous
        // that every AIC and AIV must reach, and its flag ids 11..13 are
        // disjoint from the QM2 cross-core ids 1..7.
        if (data_.enablePreDequant != 0U) {
            PreDequantPhase();
        }
        if ASCEND_IS_AIC {
            // Pre-credit every ring slot so a core with 0..2 tiles still has a
            // 1:1 KV_FREE / PLAN_FREE balance with the AIV.
            for (uint32_t i = 0U; i < KV_RING; ++i) {
                CrossCoreSetFlag<MIX_SYNC, PIPE_MTE2>(KV_FREE);
            }
            for (uint32_t i = 0U; i < PLAN_SLOTS; ++i) {
                CrossCoreSetFlag<MIX_SYNC, PIPE_MTE2>(PLAN_FREE);
            }
        }
        if (data_.splitK > 1U) {
            ProcessSplitKv();
        } else if (data_.splitHeads > 1U) {
            ProcessSplitHeads();
        } else {
            ProcessMetadataRange();
        }
        FlushPipeline();
        if ASCEND_IS_AIV {
            // Fixed-size drain: the AIC pre-credited KV_RING / PLAN_SLOTS, so
            // exactly that many credits remain outstanding on every core.
            for (uint32_t i = 0U; i < KV_RING; ++i) {
                CrossCoreWaitFlag(KV_FREE);
            }
            for (uint32_t i = 0U; i < PLAN_SLOTS; ++i) {
                CrossCoreWaitFlag(PLAN_FREE);
            }
            if (data_.splitK > 1U) {
                PipeBarrier<PIPE_ALL>();
                AscendC::SyncAll<true>();
                MergeSplitKvPhase();
            }
            cache_.FreeEvents();
            vector_.FreeEvents();
        } else {
            cube_.FreeEvents();
        }
    }

private:
    static constexpr uint32_t MIX_SYNC = 2;
    static constexpr uint16_t KV_READY = 1;
    static constexpr uint16_t SCORE_READY = 2;
    static constexpr uint16_t PROB_READY = 3;
    static constexpr uint16_t PARTIAL_READY = 4;
    static constexpr uint16_t KV_FREE = 5;
    static constexpr uint16_t PLAN_READY = 6;
    static constexpr uint16_t PLAN_FREE = 7;
    static constexpr uint32_t PLAN_SLOTS = 8U;
    static constexpr uint32_t KV_RING = 3U;
    static constexpr uint32_t PRELOAD = 3U;
    static constexpr uint32_t HEADS = 64U;
    static constexpr uint32_t KVTILE = 512U;

    struct TileInfo {
        bool valid = false;
        bool oriKind = false;
        bool directOri = false;
        bool l1Ori = false;
        bool useOriRing = false;
        bool isFirstTile = false;
        bool isLastTile = false;
        uint64_t rowId = 0U;
        uint32_t batch = 0U;
        uint32_t oriBegin = 0U;
        uint32_t headOffset = 0U;
        uint32_t firstHead = 0U;
        uint32_t cmpStart = 0U;
        uint32_t nActual = 0U;
        uint32_t nAlign = 0U;
        uint32_t slot = 0U;
        uint32_t ring = 0U;
        // V5 TrackC C1 lookahead: row-invariant tile enumeration so the next
        // CMP tile's gather can be prefetched one iteration ahead.
        uint32_t tileIdx = 0U;
        uint32_t rowOriCount = 0U;
        uint32_t rowCmpTotal = 0U;
        __gm__ bfloat16_t *kv = nullptr;
        __gm__ uint8_t *score = nullptr;
        __gm__ uint8_t *prob = nullptr;
        __gm__ uint8_t *partial = nullptr;
        __gm__ uint8_t *acc = nullptr;
        __gm__ uint8_t *prevAcc = nullptr;
        __gm__ uint8_t *out = nullptr;
        __gm__ float *lse = nullptr;
        __gm__ float *splitSlot = nullptr;
        __gm__ uint8_t *query = nullptr;
        __gm__ uint8_t *qBf16 = nullptr;
    };

    __aicore__ inline uint32_t mixCore() const
    {
        if ASCEND_IS_AIV {
            return GetBlockIdx() >> 1U;
        }
        return GetBlockIdx();
    }

    // Phase 1: 40-AIV contiguous pre-dequant of every physical page, followed
    // by an explicit AIV-only rendezvous. The AIC parks on the matching
    // SyncAll<false>() so its first KV_READY wait cannot start early.
    __aicore__ inline void PreDequantPhase()
    {
        if ASCEND_IS_AIV {
            const uint32_t aivId = GetBlockIdx();
            const uint32_t aivCount = 2U * data_.blockDim;
            cache_.PreDequantAll(aivId, aivCount, preOriNope_, preOriRope_, data_.oriPhysicalBlocks, false);
            if (!sharedKv_) {
                cache_.PreDequantAll(aivId, aivCount, preCmpNope_, preCmpRope_, data_.cmpPhysicalBlocks, true);
            }
            if (aivId == 0U) {
                cache_.ZeroSentinel(zeroSentinel_);
            }
            // Drain every Phase-1 MTE3 store before the rendezvous publishes
            // the arrays to the other cores.
            PipeBarrier<PIPE_ALL>();
        }
        AscendC::SyncAll<false>();
    }

    __aicore__ inline uint32_t ReadOriPhys(uint32_t batch, uint32_t page) const
    {
        if (page >= data_.oriTableWidth) {
            return 0xffffffffU;
        }
        const int32_t p = oriTable_.GetValue(static_cast<uint64_t>(batch) * data_.oriTableWidth + page);
        if (p < 0 || static_cast<uint64_t>(p) >= data_.oriPhysicalBlocks) {
            return 0xffffffffU;
        }
        return static_cast<uint32_t>(p);
    }

    __aicore__ inline void ResolveOriSegs(uint32_t batch, uint32_t oriBegin, uint32_t nActual, uint32_t &p0,
                                          uint32_t &off0, uint32_t &len0, uint32_t &p1, uint32_t &len1) const
    {
        const uint32_t page0 = oriBegin >> 7U;
        off0 = oriBegin & 127U;
        const uint32_t rem0 = 128U - off0;
        len0 = rem0 < nActual ? rem0 : nActual;
        len1 = nActual - len0;
        p0 = ReadOriPhys(batch, page0);
        p1 = len1 > 0U ? ReadOriPhys(batch, page0 + 1U) : 0xffffffffU;
    }

    __aicore__ inline static uint32_t Nonnegative(int32_t value)
    {
        return value > 0 ? static_cast<uint32_t>(value) : 0U;
    }

    __aicore__ inline static uint32_t AlignUp16(uint32_t v)
    {
        return (v + 15U) & ~15U;
    }

    __aicore__ inline static uint32_t SplitCut(uint32_t b, uint32_t splitK, uint32_t topk, uint32_t oriBias,
                                               uint32_t effTotal, uint32_t align)
    {
        if (b == 0U) {
            return 0U;
        }
        if (b >= splitK) {
            return topk;
        }
        const uint32_t cutPos = (b * effTotal + splitK / 2U) / splitK;
        const uint32_t raw = (cutPos > oriBias) ? (cutPos - oriBias) : 0U;
        uint32_t c = ((raw + align / 2U) / align) * align;
        return c > topk ? topk : c;
    }

    struct BatchRows {
        uint64_t first;
        uint32_t storage;
        uint32_t used;
    };

    __aicore__ inline BatchRows GetBatchRows(uint32_t batch)
    {
        BatchRows rows;
        if constexpr (IsTnd) {
            const uint64_t begin = static_cast<uint64_t>(Nonnegative(cuQ_.GetValue(batch)));
            const uint64_t last = static_cast<uint64_t>(Nonnegative(cuQ_.GetValue(batch + 1U)));
            rows.first = begin < data_.queryTokens ? begin : data_.queryTokens;
            const uint64_t end = last < data_.queryTokens ? last : data_.queryTokens;
            rows.storage = end > rows.first ? static_cast<uint32_t>(end - rows.first) : 0U;
        } else {
            rows.first = static_cast<uint64_t>(batch) * data_.qSeqSize;
            rows.storage = data_.qSeqSize;
        }
        if (data_.hasSeqUsedQ) {
            const uint32_t used = Nonnegative(usedQ_.GetValue(batch));
            rows.used = used < rows.storage ? used : rows.storage;
        } else {
            rows.used = rows.storage;
        }
        return rows;
    }

    __aicore__ inline uint32_t FindBatchForRow(uint64_t row)
    {
        if constexpr (IsTnd) {
            uint32_t lo = 0U;
            uint32_t hi = data_.batchSize;
            while (lo + 1U < hi) {
                const uint32_t mid = (lo + hi) >> 1U;
                if (row < static_cast<uint64_t>(Nonnegative(cuQ_.GetValue(mid)))) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return lo;
        }
        return data_.qSeqSize > 0U ? static_cast<uint32_t>(row / data_.qSeqSize) : 0U;
    }

    __aicore__ inline void ProcessSplitKv()
    {
        const uint32_t mixBlocks = data_.blockDim;
        for (uint64_t row = mixCore(); row < data_.splitRowBegin; row += mixBlocks) {
            const uint32_t batch = FindBatchForRow(row);
            if (batch < data_.batchSize) {
                const BatchRows rows = GetBatchRows(batch);
                if (row >= rows.first && row - rows.first < rows.storage) {
                    ProcessRow(batch, rows, static_cast<uint32_t>(row - rows.first), 0U, 0U, 1U, nullptr);
                }
            }
        }
        const uint64_t numSplitRows =
            data_.queryTokens > data_.splitRowBegin ? (data_.queryTokens - data_.splitRowBegin) : 0ULL;
        const uint64_t splitTasks = numSplitRows * data_.splitK;
        const uint32_t splitSlotFloats = data_.splitSlotBytes / static_cast<uint32_t>(sizeof(float));
        for (uint64_t task = mixCore(); task < splitTasks; task += mixBlocks) {
            const uint64_t splitRowIdx = task / data_.splitK;
            const uint32_t splitIdx = static_cast<uint32_t>(task % data_.splitK);
            const uint64_t row = static_cast<uint64_t>(data_.splitRowBegin) + splitRowIdx;
            const uint32_t batch = FindBatchForRow(row);
            if (batch < data_.batchSize) {
                const BatchRows rows = GetBatchRows(batch);
                if (row >= rows.first && row - rows.first < rows.storage) {
                    __gm__ float *slotGm =
                        splitBase_ + static_cast<uint64_t>(splitRowIdx * data_.splitK + splitIdx) * splitSlotFloats;
                    ProcessRow(batch, rows, static_cast<uint32_t>(row - rows.first), 0U, splitIdx, data_.splitK,
                               slotGm);
                }
            }
        }
    }

    __aicore__ inline void MergeSplitKvPhase()
    {
        const uint32_t aivId = GetBlockIdx();
        const uint32_t aivCount = 2U * data_.blockDim;
        const uint64_t numSplitRows =
            data_.queryTokens > data_.splitRowBegin ? (data_.queryTokens - data_.splitRowBegin) : 0ULL;
        constexpr uint32_t HEAD_BLOCKS = HEADS / 8U;
        const uint64_t mergeTasks = numSplitRows * HEAD_BLOCKS;
        const uint32_t splitSlotFloats = data_.splitSlotBytes / static_cast<uint32_t>(sizeof(float));
        for (uint64_t t = aivId; t < mergeTasks; t += aivCount) {
            const uint64_t splitRowIdx = t / HEAD_BLOCKS;
            const uint32_t headStart = static_cast<uint32_t>(t % HEAD_BLOCKS) * 8U;
            const uint64_t row = static_cast<uint64_t>(data_.splitRowBegin) + splitRowIdx;
            __gm__ float *rowSplitsBase =
                splitBase_ + static_cast<uint64_t>(splitRowIdx * data_.splitK) * splitSlotFloats;
            __gm__ uint8_t *outPtr =
                reinterpret_cast<__gm__ uint8_t *>(out_ + row * static_cast<uint64_t>(HEADS) * data_.vHeadDim);
            __gm__ float *lsePtr = lse_ == nullptr ? nullptr : (lse_ + row * static_cast<uint64_t>(HEADS));
            vector_.MergeSplitHeads8(data_.splitK, splitSlotFloats, rowSplitsBase, outPtr, lsePtr, headStart);
        }
    }

    __aicore__ inline void ProcessSplitHeads()
    {
        const uint32_t mixBlocks = data_.blockDim;
        const uint64_t taskCount = data_.queryTokens * data_.splitHeads;
        for (uint64_t task = mixCore(); task < taskCount; task += mixBlocks) {
            const uint64_t row = task / data_.splitHeads;
            const uint32_t firstHead = static_cast<uint32_t>(task % data_.splitHeads) * data_.mTile;
            const uint32_t batch = FindBatchForRow(row);
            if (batch < data_.batchSize) {
                const BatchRows rows = GetBatchRows(batch);
                if (row >= rows.first && row - rows.first < rows.storage) {
                    ProcessRow(batch, rows, static_cast<uint32_t>(row - rows.first), firstHead, 0U, 1U, nullptr);
                }
            }
        }
    }

    __aicore__ inline void ProcessMetadataRange()
    {
        if (data_.hasMetadata == 0U) {
            const uint64_t total = data_.queryTokens;
            const uint64_t core = static_cast<uint64_t>(mixCore());
            const uint64_t blocks = static_cast<uint64_t>(data_.blockDim);
            const uint64_t rowBegin = (total * core) / blocks;
            const uint64_t rowEnd = (total * (core + 1U)) / blocks;
            for (uint64_t row = rowBegin; row < rowEnd; ++row) {
                const uint32_t batch = FindBatchForRow(row);
                if (batch < data_.batchSize) {
                    const BatchRows rows = GetBatchRows(batch);
                    if (row >= rows.first && row - rows.first < rows.storage) {
                        ProcessRow(batch, rows, static_cast<uint32_t>(row - rows.first), 0U, 0U, 1U, nullptr);
                    }
                }
            }
            return;
        }
        const uint64_t record = static_cast<uint64_t>(mixCore()) * optiling::FA_METADATA_SIZE;
        if (metadata_.GetValue(record + optiling::FA_CORE_ENABLE_INDEX) == 0U) {
            return;
        }
        const uint32_t firstBatch = metadata_.GetValue(record + optiling::FA_BN2_START_INDEX);
        const uint32_t firstQuery = metadata_.GetValue(record + optiling::FA_M_START_INDEX);
        const uint32_t lastBatch = metadata_.GetValue(record + optiling::FA_BN2_END_INDEX);
        const uint32_t lastQuery = metadata_.GetValue(record + optiling::FA_M_END_INDEX);
        const uint32_t batchExtent = lastBatch + static_cast<uint32_t>(lastQuery != 0U);
        const uint32_t batchEnd = batchExtent < data_.batchSize ? batchExtent : data_.batchSize;
        for (uint32_t batch = firstBatch; batch < batchEnd; ++batch) {
            const BatchRows rows = GetBatchRows(batch);
            const uint32_t queryBegin = batch == firstBatch ? firstQuery : 0U;
            uint32_t queryEnd = rows.storage;
            if (batch == lastBatch && lastQuery < rows.storage) {
                queryEnd = lastQuery;
            }
            for (uint32_t pos = queryBegin; pos < queryEnd; ++pos) {
                ProcessRow(batch, rows, pos, 0U, 0U, 1U, nullptr);
            }
        }
    }

    __aicore__ inline void ProcessRow(uint32_t batch, const BatchRows &rows, uint32_t pos, uint32_t firstHead,
                                      uint32_t splitIdx, uint32_t splitK, __gm__ float *splitSlotGm)
    {
        const uint64_t row = rows.first + pos;
        const uint32_t headOffset = static_cast<uint32_t>(row) * HEADS + firstHead;
        const bool active = pos < rows.used;
        if (!active) {
            if (splitSlotGm != nullptr) {
                if ASCEND_IS_AIV {
                    vector_.EmitEmptySplit(splitSlotGm);
                }
            } else {
                EmitEmptyRow(headOffset, firstHead);
            }
            return;
        }

        const uint32_t oriLen = Nonnegative(usedOri_.GetValue(batch));
        const uint32_t cmpLen = Nonnegative(usedCmp_.GetValue(batch));
        uint32_t oriBegin = 0U;
        uint32_t oriEnd = 0U;
        Cache::OriWindow(rows.used, pos, oriLen, oriBegin, oriEnd);
        uint32_t oriCount = oriEnd - oriBegin;

        uint32_t rawBegin = 0U;
        uint32_t rawLen = data_.cmpTopk;
        uint32_t rankSplitIdx = 0U;
        uint32_t rankSplitK = 1U;
        if (splitK > 1U) {
            if (data_.splitRankSlice != 0U) {
                // Saturated logical index array: every split builds the full
                // compacted plan and keeps only its exact rank range.
                rankSplitIdx = splitIdx;
                rankSplitK = splitK;
            } else {
                const uint32_t topk = data_.cmpTopk;
                const uint32_t oriBias = (oriCount > 0U && topk >= 512U) ? 128U : 0U;
                const uint32_t effTotal = topk + oriBias;
                const uint32_t align = (topk >= 1024U) ? 256U : 64U;
                rawBegin = SplitCut(splitIdx, splitK, topk, oriBias, effTotal, align);
                uint32_t rawEnd = SplitCut(splitIdx + 1U, splitK, topk, oriBias, effTotal, align);
                if (rawEnd < rawBegin) {
                    rawEnd = rawBegin;
                }
                rawLen = rawEnd - rawBegin;
            }
            if (splitIdx > 0U) {
                oriCount = 0U;
            }
        }

        const uint32_t planSlot = rowSeq_ & (PLAN_SLOTS - 1U);
        uint32_t cmpTotal = 0U;
        if ASCEND_IS_AIV {
            CrossCoreWaitFlag(PLAN_FREE);
            cache_.StartRow(batch, row, rows.used, pos, oriLen, cmpLen, planGm_, planSlot, rawBegin, rawLen,
                            rankSplitIdx, rankSplitK);
            cmpTotal = cache_.CmpTotal();
            CrossCoreSetFlag<MIX_SYNC, PIPE_MTE3>(PLAN_READY);
        } else {
            CrossCoreWaitFlag(PLAN_READY);
            ReadPlanHeader(planSlot, cmpTotal);
            SetFlag<HardEvent::S_MTE2>(planSToMte2Event_);
            WaitFlag<HardEvent::S_MTE2>(planSToMte2Event_);
            CrossCoreSetFlag<MIX_SYNC, PIPE_MTE2>(PLAN_FREE);
        }
        ++rowSeq_;

        const uint32_t cmpTiles = (cmpTotal + kvTile_ - 1U) / kvTile_;
        const uint32_t totalTiles = (oriCount > 0U ? 1U : 0U) + cmpTiles;
        if (totalTiles == 0U) {
            if (splitSlotGm != nullptr) {
                if ASCEND_IS_AIV {
                    vector_.EmitEmptySplit(splitSlotGm);
                }
            } else {
                EmitEmptyRow(headOffset, firstHead);
            }
            return;
        }
        for (uint32_t tile = 0U; tile < totalTiles; ++tile) {
            TileInfo info{};
            MakeTile(info, tile, batch, oriBegin, oriCount, cmpTotal, row, headOffset, firstHead, splitSlotGm);
            PreloadPipeline(info);
            ++loop_;
        }
    }

    __aicore__ inline void EmitEmptyRow(uint32_t headOffset, uint32_t firstHead)
    {
        if ASCEND_IS_AIV {
            // ProcessEmptyRow applies laneRow_ itself, so pass the base block.
            __gm__ bfloat16_t *outPtr = out_ + static_cast<uint64_t>(headOffset) * data_.vHeadDim;
            __gm__ float *lsePtr = lse_ == nullptr ? nullptr : lse_ + static_cast<uint64_t>(headOffset);
            vector_.ProcessEmptyRow(reinterpret_cast<__gm__ uint8_t *>(outPtr), lsePtr, firstHead);
        }
    }

    __aicore__ inline void MakeTile(TileInfo &info, uint32_t tile, uint32_t batch, uint32_t oriBegin,
                                    uint32_t oriCount, uint32_t cmpTotal, uint64_t row, uint32_t headOffset,
                                    uint32_t firstHead, __gm__ float *splitSlotGm)
    {
        info.valid = true;
        info.rowId = row;
        info.batch = batch;
        info.oriBegin = oriBegin;
        info.headOffset = headOffset;
        info.firstHead = firstHead;
        const uint32_t totalTiles = (oriCount > 0U ? 1U : 0U) + (cmpTotal + kvTile_ - 1U) / kvTile_;
        info.isFirstTile = (tile == 0U);
        info.isLastTile = (tile + 1U == totalTiles);
        if (oriCount > 0U && tile == 0U) {
            info.oriKind = true;
            info.directOri = (data_.enablePreDequant != 0U);
            info.l1Ori = (info.directOri && cmpTotal > 0U);
            info.cmpStart = 0U;
            info.nActual = oriCount;
        } else {
            const uint32_t c = tile - (oriCount > 0U ? 1U : 0U);
            info.oriKind = false;
            info.directOri = false;
            info.l1Ori = false;
            info.cmpStart = c * kvTile_;
            const uint32_t remain = cmpTotal - info.cmpStart;
            info.nActual = remain < kvTile_ ? remain : kvTile_;
        }
        info.nAlign = AlignUp16(info.nActual);
        info.tileIdx = tile;
        info.rowOriCount = oriCount;
        info.rowCmpTotal = cmpTotal;
        info.slot = loop_ & 1U;
        if (info.directOri) {
            info.ring = 0U;
            info.kv = nullptr;
            info.useOriRing = false;
            ++sinceOriRing_;
        } else if (info.oriKind && sinceOriRing_ >= 2U) {
            // Dedicated circular ORI slot: at least 2 tiles have elapsed since
            // the last oriRing_ tile, so its Mm2 already retired via PARTIAL_READY.
            info.ring = KV_RING;
            info.kv = oriRing_;
            info.useOriRing = true;
            sinceOriRing_ = 0U;
        } else {
            info.ring = kvRingSeq_ % KV_RING;
            info.kv = kvRing_[info.ring];
            info.useOriRing = false;
            ++kvRingSeq_;
            ++sinceOriRing_;
        }
        info.score = mm1Slot_[info.slot];
        info.prob = vec1Slot_[info.slot];
        info.partial = mm2Slot_[info.slot];
        info.acc = vec2Slot_[info.slot];
        info.prevAcc = vec2Slot_[info.slot ^ 1U];
        info.out = reinterpret_cast<__gm__ uint8_t *>(out_ +
                                                     static_cast<uint64_t>(headOffset) * data_.vHeadDim);
        info.lse = lse_ == nullptr ? nullptr : lse_ + headOffset;
        info.splitSlot = splitSlotGm;
        info.qBf16 = reinterpret_cast<__gm__ uint8_t *>(q_ + static_cast<uint64_t>(headOffset) * data_.qkHeadDim);
        info.query = info.qBf16;
    }

    __aicore__ inline void PreloadPipeline(TileInfo &cur)
    {
        TileInfo &stage0 = extra_[loop_ % PRELOAD];
        TileInfo &stage2 = extra_[(loop_ + 2U) % PRELOAD]; // pushed at loop - 1
        TileInfo &stage1 = extra_[(loop_ + 1U) % PRELOAD]; // pushed at loop - 2
        stage0 = cur;

        // V5 TrackC C1 (+ small-B gate): enablePreDequant == 0, splitK == 1,
        // and q >= 2*blockDim selects the Decode cross-stage split pipeline.
        // The next tile's first two gather batches are issued between
        // ProcessVec1's score load and its PIPE_V softmax, so their HBM MTE2
        // scatter overlaps ProcessVec1Compute and ProcessVec2. Small-B /
        // Split-K and Prefill (!= 0) keep the monolithic path (zero overhead).
        const bool splitPipe =
            (data_.enablePreDequant == 0U && data_.splitK == 1U && data_.queryTokens >= 2U * data_.blockDim);
        const bool thisPrefetched = upcomingPrefetched_;
        upcomingPrefetched_ = false;

        if (cur.valid) {
            if ASCEND_IS_AIV {
                if (!cur.directOri) {
                    CrossCoreWaitFlag(KV_FREE);
                    if (cur.useOriRing) {
                        cache_.DecodeOriTile(cur.kv, cur.nActual, cur.nAlign, true);
                    } else if (splitPipe && thisPrefetched && !cur.oriKind) {
                        cache_.DecodeTileWithPrefetch(cur.kv, cur.oriKind, cur.cmpStart, cur.nActual, cur.nAlign);
                    } else {
                        cache_.DecodeTile(cur.kv, cur.oriKind, cur.cmpStart, cur.nActual, cur.nAlign);
                    }
                    CrossCoreSetFlag<MIX_SYNC, PIPE_MTE3>(KV_READY);
                }
            } else {
                Cube::MmTask task{};
                task.query = cur.query;
                task.kvTile = reinterpret_cast<__gm__ uint8_t *>(cur.kv);
                task.score = cur.score;
                task.nActual = cur.nActual;
                task.nAlign = cur.nAlign;
                task.kvSlot = cur.ring;
                task.holdSlot = cur.slot;
                task.rowId = static_cast<uint32_t>(cur.rowId);
                if (cur.directOri) {
                    uint32_t p0 = 0xffffffffU, off0 = 0U, len0 = 0U, p1 = 0xffffffffU, len1 = 0U;
                    ResolveOriSegs(cur.batch, cur.oriBegin, cur.nActual, p0, off0, len0, p1, len1);
                    cube_.Mm1OriDirectL1Kv(task, preOriNope_, zeroSentinel_, p0, off0, len0, p1, len1);
                } else {
                    CrossCoreWaitFlag(KV_READY);
                    task.query = cur.qBf16;
                    cube_.Mm1<bfloat16_t>(task);
                }
                CrossCoreSetFlag<MIX_SYNC, PIPE_FIX>(SCORE_READY);
            }
        }

        if (stage2.valid) {
            if ASCEND_IS_AIV {
                CrossCoreWaitFlag(SCORE_READY);
                Vector::Vec1Task v1{};
                v1.scoreGm = stage2.score;
                v1.probGm = stage2.prob;
                v1.nActual = stage2.nActual;
                v1.nAlign = stage2.nAlign;
                v1.slot = stage2.slot;
                v1.firstHead = stage2.firstHead;
                v1.isFirstTile = stage2.isFirstTile;
                v1.ignoreSinks = (stage2.splitSlot != nullptr);
                if (splitPipe) {
                    vector_.ProcessVec1Load(v1);
                } else {
                    vector_.ProcessVec1(v1);
                    CrossCoreSetFlag<MIX_SYNC, PIPE_MTE3>(PROB_READY);
                }
            } else {
                CrossCoreWaitFlag(PROB_READY);
                Cube::MmTask task{};
                task.query = stage2.query;
                task.kvTile = reinterpret_cast<__gm__ uint8_t *>(stage2.kv);
                task.score = stage2.score;
                task.nActual = stage2.nActual;
                task.nAlign = stage2.nAlign;
                task.kvSlot = stage2.ring;
                task.holdSlot = stage2.slot;
                task.rowId = static_cast<uint32_t>(stage2.rowId);
                if (stage2.directOri) {
                    cube_.Mm2OriDirectL1Kv(task, stage2.prob, stage2.partial);
                    CrossCoreSetFlag<MIX_SYNC, PIPE_FIX>(PARTIAL_READY);
                } else {
                    task.query = stage2.qBf16;
                    cube_.Mm2<bfloat16_t>(task, stage2.prob, stage2.partial);
                    CrossCoreSetFlag<MIX_SYNC, PIPE_FIX>(PARTIAL_READY);
                    CrossCoreSetFlag<MIX_SYNC, PIPE_MTE2>(KV_FREE);
                }
            }
        }

        if (splitPipe) {
            if ASCEND_IS_AIV {
                // Issue the NEXT tile's first two gather batches now. Tile 0 of
                // a row is the ORI tile and is never prefetched; every later
                // tile is a CMP tile whose gather source is deterministic from
                // (rowCmpTotal, kvTile). Skipped across row boundaries.
                if (cur.valid && !cur.directOri) {
                    const uint32_t totalTiles =
                        (cur.rowOriCount > 0U ? 1U : 0U) + (cur.rowCmpTotal + kvTile_ - 1U) / kvTile_;
                    const uint32_t nt = cur.tileIdx + 1U;
                    if (nt < totalTiles) {
                        const uint32_t c = nt - (cur.rowOriCount > 0U ? 1U : 0U);
                        const uint32_t cs = c * kvTile_;
                        const uint32_t remain = cur.rowCmpTotal > cs ? (cur.rowCmpTotal - cs) : 0U;
                        const uint32_t na = remain < kvTile_ ? remain : kvTile_;
                        if (na > 0U) {
                            cache_.DecodeTilePrefetchNext(false, cs, na);
                            upcomingPrefetched_ = true;
                        }
                    }
                }
                if (stage2.valid) {
                    Vector::Vec1Task v1{};
                    v1.scoreGm = stage2.score;
                    v1.probGm = stage2.prob;
                    v1.nActual = stage2.nActual;
                    v1.nAlign = stage2.nAlign;
                    v1.slot = stage2.slot;
                    v1.firstHead = stage2.firstHead;
                    v1.isFirstTile = stage2.isFirstTile;
                    v1.ignoreSinks = (stage2.splitSlot != nullptr);
                    vector_.ProcessVec1Compute(v1);
                    CrossCoreSetFlag<MIX_SYNC, PIPE_MTE3>(PROB_READY);
                }
            }
        }

        if (stage1.valid) {
            if ASCEND_IS_AIV {
                CrossCoreWaitFlag(PARTIAL_READY);
                Vector::Vec2Task v2{};
                v2.partialGm = stage1.partial;
                v2.accGm = stage1.acc;
                v2.prevAccGm = stage1.prevAcc;
                v2.outGm = stage1.out;
                v2.lseGm = stage1.lse;
                v2.splitSlotGm = stage1.splitSlot;
                v2.slot = stage1.slot;
                v2.isFirstTile = stage1.isFirstTile;
                v2.isLastTile = stage1.isLastTile;
                vector_.ProcessVec2(v2);
            }
            stage1.valid = false;
        }
    }

    __aicore__ inline void FlushPipeline()
    {
        for (uint32_t i = 0U; i < PRELOAD - 1U; ++i) {
            TileInfo empty{};
            PreloadPipeline(empty);
            ++loop_;
        }
    }

    // Both cores read the exact same published token count so tile enumeration
    // can never diverge.
    __aicore__ inline void ReadPlanHeader(uint32_t planSlot, uint32_t &cmpTotal)
    {
        GlobalTensor<int32_t> plan;
        plan.SetGlobalBuffer(planGm_ + static_cast<uint64_t>(planSlot) * PLAN_SLOTS);
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(plan);
        cmpTotal = static_cast<uint32_t>(plan.GetValue(0));
    }

    optiling::MixedQuantSparseFlashMlaQm2TilingData data_{};
    TBuf<TPosition::VECCALC> arenaBuf_;
    Cache cache_;
    Cube cube_;
    Vector vector_;
    GlobalTensor<int32_t> cuQ_, usedQ_, usedOri_, usedCmp_, oriTable_;
    GlobalTensor<uint32_t> metadata_;
    __gm__ bfloat16_t *q_ = nullptr;
    __gm__ bfloat16_t *out_ = nullptr;
    __gm__ float *lse_ = nullptr;
    __gm__ float *sinks_ = nullptr;
    __gm__ int32_t *planGm_ = nullptr;
    __gm__ int32_t *cmpIdxRaw_ = nullptr;
    bool sharedKv_ = true;
    __gm__ bfloat16_t *preOriNope_ = nullptr;
    __gm__ bfloat16_t *preOriRope_ = nullptr;
    __gm__ bfloat16_t *preCmpNope_ = nullptr;
    __gm__ bfloat16_t *preCmpRope_ = nullptr;
    __gm__ bfloat16_t *zeroSentinel_ = nullptr;
    __gm__ float *splitBase_ = nullptr;
    __gm__ bfloat16_t *kvRing_[3] = {nullptr, nullptr, nullptr};
    __gm__ bfloat16_t *oriRing_ = nullptr;
    __gm__ uint8_t *mm1Slot_[2] = {nullptr, nullptr};
    __gm__ uint8_t *vec1Slot_[2] = {nullptr, nullptr};
    __gm__ uint8_t *mm2Slot_[2] = {nullptr, nullptr};
    __gm__ uint8_t *vec2Slot_[2] = {nullptr, nullptr};
    TileInfo extra_[PRELOAD]{};
    bool upcomingPrefetched_ = false;
    uint32_t loop_ = 0U;
    uint32_t kvTile_ = KVTILE;
    uint32_t kvRingSeq_ = 0U;
    uint32_t sinceOriRing_ = 3U;
    uint32_t rowSeq_ = 0U;
    uint32_t lane_ = 0U;
    TEventID planSToMte2Event_ = 0;
};
} // namespace MqsmlaQm2

#endif // MIXED_QUANT_SPARSE_FLASH_MLA_QM2_KERNEL_H
