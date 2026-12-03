/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under
 * the terms of CANN Open Software License Agreement Version 2.0 (the "License").
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file mixed_quant_sparse_flash_mla_qm2_cache.h
 * \brief Vec0: PA_BBND 648B planar KV decode for the QM2 CSA kernel.
 *
 * Each physical page is [128 x 640B feature][128 x 8B E8M0 scale]. The decoder
 * writes a densely packed BF16 [nActual, 576] tile (512 nope + 64 raw RoPE)
 * into the 3-slot GM ring.
 *
 * The E4M3FN -> FP16 magnitude is built with five integer ops instead of the
 * former gather / sign-extract sequence: for a byte u the FP16 bit pattern
 * ((u & 0x80) << 8) | ((u & 0x7F) << 7) equals the true value divided by 256,
 * and the x256 factor is folded into the E8M0 lookup table, so the whole
 * dequantisation is Cast -> 5 int ops -> Cast -> 8 group muls -> Cast.
 *
 * Tokens are resolved once per 16-row batch and coalesced into contiguous
 * physical runs, so a dense original-KV window costs ceil(rows/16) DMA
 * descriptors instead of one per token.
 */

#ifndef MIXED_QUANT_SPARSE_FLASH_MLA_QM2_CACHE_H
#define MIXED_QUANT_SPARSE_FLASH_MLA_QM2_CACHE_H

#include "kernel_operator.h"
#include "mixed_quant_sparse_flash_mla_tiling_data_arch22.h"

namespace MqsmlaQm2 {
using namespace AscendC;

// Shared UB arena layout (bytes). Vec0 / Vec1 / Vec2 run sequentially on the
// AIV so their scratch aliases; the plan, the online softmax state, the E8M0
// table and the block-table window are persistent.
namespace Qm2Ub {
constexpr uint32_t RAW_A = 0U;
constexpr uint32_t RAW_B = 34816U;
constexpr uint32_t WORK = 69632U;
constexpr uint32_t OUT_A = 102400U;
constexpr uint32_t OUT_B = 118784U;
constexpr uint32_t STATE = 143360U;
constexpr uint32_t LUT = 147968U;
constexpr uint32_t PLAN = 148992U;
constexpr uint32_t TABLE = 157216U;
// Dedicated, persistent Gather-offset & sign-mask slots OUTSIDE Vec0/Vec1/Vec2 scratch.
constexpr uint32_t SCALE_OFFS_A = 190208U; // 64 x uint32 (32 rows), 256 B aligned
constexpr uint32_t SCALE_OFFS_B = 190464U; // 128 x uint16 (0x4000 mask), 256 B aligned
constexpr uint32_t ARENA_BYTES = 190720U;  // <= 196608 B (192 KiB UB, 5.8 KiB margin)

// Decoupled Vec0 scratch inside [0 .. STATE=139264):
//   [0 .. 45056)    = 32-row MTE2 double buffer (featRaw[2] + scaleRaw[2])
//   [45568 .. 82432) = 16-row MTE3 ping-pong (outNope[2] + outRope[2])
//   [82432 .. 139008)= PIPE_V vector / fallback / guard buffers (< 139264)
constexpr uint32_t FEAT_A = 0U;          // 32 x 640 B = 20480 B
constexpr uint32_t FEAT_B = 20480U;      // 32 x 640 B = 20480 B
constexpr uint32_t SCALE_RAW_A = 40960U; // 2048 B
constexpr uint32_t SCALE_RAW_B = 43008U; // 2048 B
constexpr uint32_t OUT_NOPE_A = 45568U;  // 16 x 512 x 2 B = 16384 B
constexpr uint32_t OUT_NOPE_B = 61952U;  // 16 x 512 x 2 B = 16384 B
constexpr uint32_t OUT_ROPE_A = 78336U;  // 16 x 64 x 2 B = 2048 B
constexpr uint32_t OUT_ROPE_B = 80384U;  // 16 x 64 x 2 B = 2048 B
constexpr uint32_t CODES = 82432U;       // 16 x 512 x 2 B = 16384 B (also WORK[0..16K))
constexpr uint32_t TMP_SIGN = 98816U;    // 16 x 512 x 2 B = 16384 B (also WORK[16K..32K))
constexpr uint32_t SCALE_BRCB_H = 115200U; // 16 x 512 x 2 B = 16384 B (BF16 path: scaleF/scaleI/bcst)
constexpr uint32_t SCALE_F_FB = 115200U;   // 16 x 8 x 4 B = 512 B
constexpr uint32_t SCALE_I_FB = 115712U;   // 16 x 8 x 4 B = 512 B
constexpr uint32_t BRCB_FB = 116224U;      // 16 x 64 x 4 B = 4096 B
constexpr uint32_t ROPE_F32 = 131584U;     // 16 x 64 x 4 B = 4096 B
constexpr uint32_t COMPACT = 135680U;      // 32 x 8 B = 256 B
constexpr uint32_t SCALE_H = 135936U;      // 16 x 8 x 2 B = 256 B (+pad to 512 B)
constexpr uint32_t GUARD_E8_MIN = 136448U; // 16 slots x 32 B = 512 B
constexpr uint32_t GUARD_E8_MAX = 136960U; // 16 slots x 32 B = 512 B
constexpr uint32_t GUARD_ROPE_MAX = 137472U; // 16 slots x 32 B = 512 B
constexpr uint32_t GUARD_WORK = 137984U;     // 1024 B (ends 139008 <= 139264)
constexpr uint32_t SCALE_RAW_BYTES = 2048U;

constexpr uint32_t PLAN_HEADER_INTS = 8U;
constexpr uint32_t PLAN_MAX_INTS = 2048U;
constexpr uint32_t TABLE_MAX_INTS = 8192U;
} // namespace Qm2Ub

class Cache {
public:
    static constexpr uint32_t BATCH_ROWS = 32U;
    static constexpr uint32_t SUB_ROWS = 16U;
    static constexpr uint32_t PRE_BATCH_ROWS = 32U;
    static constexpr uint32_t PAGE_TOKENS = 128U;
    static constexpr uint32_t NOPE_DIM = 512U;
    static constexpr uint32_t HALF_DIM = 256U;
    static constexpr uint32_t ROPE_DIM = 64U;
    static constexpr uint32_t OUT_DIM = 576U;
    static constexpr uint32_t PRE_ROW_BYTES = OUT_DIM * static_cast<uint32_t>(sizeof(bfloat16_t));
    static constexpr uint32_t FEAT_BYTES = 640U;
    static constexpr uint32_t SCALE_BYTES = 8U;
    static constexpr uint32_t BYTE_BLOCK = 32U;
    static constexpr uint32_t GROUP_SIZE = 64U;
    static constexpr uint32_t SYNC_LANE_FLAG = 8U;
    static constexpr uint32_t KV_TILE_ROWS = 512U;
    static constexpr bool kPreGatherEnabled = true;

    __aicore__ inline void FreeEvents()
    {
    }

    __aicore__ inline void Init(TPipe &pipe, LocalTensor<uint8_t> arena,
                                const optiling::MixedQuantSparseFlashMlaQm2TilingData &data, __gm__ uint8_t *oriKV,
                                __gm__ uint8_t *cmpKV, __gm__ int32_t *oriTable, __gm__ int32_t *cmpTable,
                                __gm__ int32_t *cmpIndices, uint32_t lane)
    {
        data_ = data;
        lane_ = lane & 1U;
        blockSize_ = data.kvBlockSize > 0U ? data.kvBlockSize : PAGE_TOKENS;
        kvTileRows_ = data.kvTile > 0U ? data.kvTile : KV_TILE_ROWS;
        arenaBase_ = arena;
        oriKV_.SetGlobalBuffer(oriKV);
        cmpKV_.SetGlobalBuffer(cmpKV);
        oriTable_.SetGlobalBuffer(oriTable);
        cmpTable_.SetGlobalBuffer(cmpTable);
        cmpIndices_.SetGlobalBuffer(cmpIndices);
        cmpIdxRaw_ = cmpIndices;
        cmpTableRaw_ = cmpTable;

        featRaw_[0] = arena[Qm2Ub::FEAT_A];
        featRaw_[1] = arena[Qm2Ub::FEAT_B];
        scaleRaw_[0] = arena[Qm2Ub::SCALE_RAW_A];
        scaleRaw_[1] = arena[Qm2Ub::SCALE_RAW_B];
        codes_ = arena[Qm2Ub::CODES].ReinterpretCast<int16_t>();
        tmpSign_ = arena[Qm2Ub::TMP_SIGN].ReinterpretCast<uint16_t>();
        compact_ = arena[Qm2Ub::COMPACT];
        scaleH_ = arena[Qm2Ub::SCALE_H].ReinterpretCast<half>();
        scaleF_ = arena[Qm2Ub::SCALE_F_FB].ReinterpretCast<float>();
        scaleI_ = arena[Qm2Ub::SCALE_I_FB].ReinterpretCast<int32_t>();
        bcst_ = arena[Qm2Ub::BRCB_FB].ReinterpretCast<float>();
        out_[0] = arena[Qm2Ub::OUT_NOPE_A].ReinterpretCast<bfloat16_t>();
        out_[1] = arena[Qm2Ub::OUT_NOPE_B].ReinterpretCast<bfloat16_t>();
        work_ = arena[Qm2Ub::CODES].ReinterpretCast<float>();
        planUb_ = arena[Qm2Ub::PLAN].ReinterpretCast<int32_t>();
        tableUb_ = arena[Qm2Ub::TABLE].ReinterpretCast<int32_t>();
        e8Lut_ = arena[Qm2Ub::LUT].ReinterpretCast<float>();
        scaleOffs_[0] = arena[Qm2Ub::SCALE_OFFS_A].ReinterpretCast<uint32_t>();
        mask4000_ = arena[Qm2Ub::SCALE_OFFS_B].ReinterpretCast<uint16_t>();
        // Double-buffered 32-row interleaved [32, 576] BF16 staging inside [0 .. 73728) (< OUT_A=102400).
        preKv_[0] = arena[0U];
        preKv_[1] = arena[PRE_BATCH_ROWS * PRE_ROW_BYTES];

        mte2ToSEvent_ = pipe.AllocEventID<HardEvent::MTE2_S>();
        mte2ToVEvent_[0] = pipe.AllocEventID<HardEvent::MTE2_V>();
        mte2ToVEvent_[1] = pipe.AllocEventID<HardEvent::MTE2_V>();
        vToMte2Event_[0] = pipe.AllocEventID<HardEvent::V_MTE2>();
        vToMte2Event_[1] = pipe.AllocEventID<HardEvent::V_MTE2>();
        vToMte3Event_[0] = pipe.AllocEventID<HardEvent::V_MTE3>();
        vToMte3Event_[1] = pipe.AllocEventID<HardEvent::V_MTE3>();
        mte3ToMte2Event_[0] = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
        mte3ToMte2Event_[1] = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
        mte3ToVEvent_[0] = pipe.AllocEventID<HardEvent::MTE3_V>();
        mte3ToVEvent_[1] = pipe.AllocEventID<HardEvent::MTE3_V>();
        vToSEvent_[0] = pipe.AllocEventID<HardEvent::V_S>();
        vToSEvent_[1] = pipe.AllocEventID<HardEvent::V_S>();
        sToVEvent_[0] = pipe.AllocEventID<HardEvent::S_V>();
        sToVEvent_[1] = pipe.AllocEventID<HardEvent::S_V>();
        sToMte3Event_ = pipe.AllocEventID<HardEvent::S_MTE3>();
        mte3ToSEvent_ = pipe.AllocEventID<HardEvent::MTE3_S>();

        InitTables();
        cachedBatch_ = 0xffffffffU;
    }

    // SW window: logical [oriBegin, oriEnd) for (queryPos, oriLen, qLen).
    __aicore__ inline static void OriWindow(uint32_t queryLen, uint32_t queryPos, uint32_t oriLen, uint32_t &begin,
                                            uint32_t &end)
    {
        const int64_t e = static_cast<int64_t>(oriLen) - static_cast<int64_t>(queryLen) +
                          static_cast<int64_t>(queryPos) + 1;
        int64_t b = e - static_cast<int64_t>(PAGE_TOKENS);
        if (b < 0) {
            b = 0;
        }
        int64_t en = e;
        if (en < 0) {
            en = 0;
        }
        if (en > static_cast<int64_t>(oriLen)) {
            en = static_cast<int64_t>(oriLen);
        }
        if (en < b) {
            en = b;
        }
        begin = static_cast<uint32_t>(b);
        end = static_cast<uint32_t>(en);
    }

    // Builds (lane 0 and lane 1) the per-row CMP token plan and publishes the count.
    __aicore__ inline void StartRow(uint32_t batch, uint64_t row, uint32_t queryLen, uint32_t queryPos, uint32_t oriLen,
                                    uint32_t cmpLen, __gm__ int32_t *planBaseGm, uint32_t planSlot,
                                    uint32_t cmpSliceBegin = 0U, uint32_t cmpSliceLen = 0xffffffffU,
                                    uint32_t rankSplitIdx = 0U, uint32_t rankSplitK = 1U)
    {
        batch_ = batch;
        row_ = row;
        planBaseGm_ = planBaseGm;
        planGm_ = planBaseGm + static_cast<uint64_t>(planSlot) * Qm2Ub::PLAN_HEADER_INTS;
        OriWindow(queryLen, queryPos, oriLen, oriBegin_, oriEnd_);
        cmpVisible_ = cmpLen;
        if (data_.cmpMaskMode == 3U) {
            const int64_t causal = static_cast<int64_t>(cmpLen) - static_cast<int64_t>(queryLen) +
                                   static_cast<int64_t>(queryPos) + 1;
            int64_t v = causal < 0 ? 0 : causal;
            if (v > static_cast<int64_t>(cmpLen)) {
                v = static_cast<int64_t>(cmpLen);
            }
            cmpVisible_ = static_cast<uint32_t>(v);
        }
        oriCount_ = oriEnd_ - oriBegin_;
        lastOriPage_ = 0xffffffffU;
        lastOriPhys_ = 0xffffffffU;

        const uint32_t fullLen = (cmpSliceLen == 0xffffffffU) ? data_.cmpTopk : cmpSliceLen;
        BuildPlan(cmpSliceBegin, fullLen);
        if (rankSplitK > 1U) {
            RankSlicePlan(rankSplitIdx, rankSplitK);
        }
        if (lane_ == 0U) {
            planUb_.SetValue(0, static_cast<int32_t>(cmpTotal_));
            for (uint32_t i = 1U; i < Qm2Ub::PLAN_HEADER_INTS; ++i) {
                planUb_.SetValue(i, 0);
            }
            SetFlag<HardEvent::S_MTE3>(sToMte3Event_);
            WaitFlag<HardEvent::S_MTE3>(sToMte3Event_);
            GlobalTensor<int32_t> dst;
            dst.SetGlobalBuffer(planGm_);
            DataCopy(dst, planUb_, Qm2Ub::PLAN_HEADER_INTS);
            SetFlag<HardEvent::MTE3_S>(mte3ToSEvent_);
            WaitFlag<HardEvent::MTE3_S>(mte3ToSEvent_);
        }
    }

    __aicore__ inline uint32_t OriCount() const
    {
        return oriCount_;
    }

    __aicore__ inline uint32_t CmpTotal() const
    {
        return cmpTotal_;
    }

    // ---- V3 Part B: pre-dequant once --------------------------------------
    // Enables the Phase-2 pure BF16 gather. `sharedKv` means ori_kv and cmp_kv
    // are the same tensor, so the CMP arrays alias the ORI ones.
    __aicore__ inline void EnablePreDequant(__gm__ bfloat16_t *oriNope, __gm__ bfloat16_t *oriRope,
                                            __gm__ bfloat16_t *cmpNope, __gm__ bfloat16_t *cmpRope)
    {
        preDequant_ = true;
        preOriNope_ = oriNope;
        preOriRope_ = oriRope;
        preCmpNope_ = cmpNope;
        preCmpRope_ = cmpRope;
    }

    // Phase 1 (AIV only): double-buffered 32-row pipelined pre-dequant of every
    // physical page into interleaved [P, 128, 576] BF16 workspace. Overlaps
    // MTE2(next 32 rows) with V(sub0) // MTE3(sub0) // V(sub1) // MTE3(sub1)!
    __aicore__ inline void PreDequantAll(uint32_t aivId, uint32_t aivCount, __gm__ bfloat16_t *nopeGm,
                                         __gm__ bfloat16_t *ropeGm, uint32_t pages, bool fromCmp)
    {
        if (pages == 0U || aivCount == 0U) {
            return;
        }
        (void)ropeGm;
        constexpr uint64_t STD_BLK_BYTES = 82944ULL;
        constexpr uint64_t STD_SCALE_OFF = 81920ULL;
        const bool stdBlock = (blockSize_ == PAGE_TOKENS && data_.kvBlockBytes == STD_BLK_BYTES);
        const uint64_t blkBytes = stdBlock ? STD_BLK_BYTES : static_cast<uint64_t>(data_.kvBlockBytes);
        const uint64_t scaleBlockOff = stdBlock ? STD_SCALE_OFF : static_cast<uint64_t>(blockSize_) * FEAT_BYTES;
        GlobalTensor<uint8_t> &src = fromCmp ? cmpKV_ : oriKV_;
        GlobalTensor<bfloat16_t> kvT;
        kvT.SetGlobalBuffer(nopeGm);
        const DataCopyPadExtParams<uint8_t> scalePad{true, 0U, 24U, 0U};
        const DataCopyExtParams sp32{static_cast<uint16_t>(BATCH_ROWS), SCALE_BYTES, 0U, 0U, 0U};
        const DataCopyParams nopeOut16{static_cast<uint16_t>(SUB_ROWS), 32U, 0U, 4U};
        const DataCopyParams ropeOut16{static_cast<uint16_t>(SUB_ROWS), 4U, 16U, 32U};

        const uint32_t totalBatches = pages * (PAGE_TOKENS / BATCH_ROWS);
        if (aivId >= totalBatches) {
            return;
        }
        const uint32_t myBatches = (totalBatches - 1U - aivId) / aivCount + 1U;
        auto compactU32 = compact_.ReinterpretCast<uint32_t>();

        // Prime first 32-row batch into slot 0.
        {
            const uint32_t bi0 = aivId;
            const uint32_t phys = bi0 >> 2U;
            const uint32_t off = (bi0 & 3U) * BATCH_ROWS;
            const uint64_t pBase = static_cast<uint64_t>(phys) * blkBytes;
            DataCopy(featRaw_[0], src[pBase + static_cast<uint64_t>(off) * FEAT_BYTES], BATCH_ROWS * FEAT_BYTES);
            DataCopyPad(scaleRaw_[0], src[pBase + scaleBlockOff + static_cast<uint64_t>(off) * SCALE_BYTES], sp32,
                        scalePad);
            SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_[0]);
        }

        bool out0Busy = false;
        bool out1Busy = false;
        for (uint32_t k = 0U; k < myBatches; ++k) {
            const uint32_t slot = k & 1U;
            const uint32_t next = slot ^ 1U;
            if (k + 1U < myBatches) {
                if (k >= 1U) {
                    WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[next]);
                    WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[next]);
                }
                const uint32_t biNext = aivId + (k + 1U) * aivCount;
                const uint32_t phys = biNext >> 2U;
                const uint32_t off = (biNext & 3U) * BATCH_ROWS;
                const uint64_t pBase = static_cast<uint64_t>(phys) * blkBytes;
                DataCopy(featRaw_[next], src[pBase + static_cast<uint64_t>(off) * FEAT_BYTES],
                         BATCH_ROWS * FEAT_BYTES);
                DataCopyPad(scaleRaw_[next], src[pBase + scaleBlockOff + static_cast<uint64_t>(off) * SCALE_BYTES],
                            sp32, scalePad);
                SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_[next]);
            }

            WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_[slot]);
            Gather(compactU32, scaleRaw_[slot].ReinterpretCast<uint32_t>(), scaleOffs_[0], 0U, BATCH_ROWS * 2U);
            PipeBarrier<PIPE_V>();

            const uint64_t t0 = static_cast<uint64_t>(aivId + k * aivCount) * BATCH_ROWS;
            if (out0Busy) {
                WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
            }
            DequantBf16Sub(slot, 0U, 0U, SUB_ROWS);
            SetFlag<HardEvent::V_MTE3>(vToMte3Event_[0]);
            WaitFlag<HardEvent::V_MTE3>(vToMte3Event_[0]);
            DataCopy(kvT[t0 * OUT_DIM], out_[0], nopeOut16);
            DataCopy(kvT[t0 * OUT_DIM + NOPE_DIM], featRaw_[slot][NOPE_DIM].ReinterpretCast<bfloat16_t>(), ropeOut16);
            SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
            out0Busy = true;

            if (out1Busy) {
                WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[1]);
            }
            DequantBf16Sub(slot, SUB_ROWS, 1U, SUB_ROWS);
            SetFlag<HardEvent::V_MTE3>(vToMte3Event_[1]);
            WaitFlag<HardEvent::V_MTE3>(vToMte3Event_[1]);
            DataCopy(kvT[(t0 + SUB_ROWS) * OUT_DIM], out_[1], nopeOut16);
            DataCopy(kvT[(t0 + SUB_ROWS) * OUT_DIM + NOPE_DIM],
                     featRaw_[slot][SUB_ROWS * FEAT_BYTES + NOPE_DIM].ReinterpretCast<bfloat16_t>(), ropeOut16);
            SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_[1]);
            out1Busy = true;

            SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[slot]);
            SetFlag<HardEvent::V_MTE2>(vToMte2Event_[slot]);
        }

        if (out0Busy) {
            WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
        }
        if (out1Busy) {
            WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[1]);
        }
        const uint32_t drain = myBatches < 2U ? myBatches : 2U;
        for (uint32_t d = 0U; d < drain; ++d) {
            WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[d]);
            WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[d]);
        }
    }

    // Write 16 zero [576] BF16 rows into zeroSentinelGm for NaN-safe direct-AIC ORI tails.
    __aicore__ inline void ZeroSentinel(__gm__ bfloat16_t *zeroSentinelGm)
    {
        if (zeroSentinelGm == nullptr) {
            return;
        }
        LocalTensor<bfloat16_t> zBuf = preKv_[0].ReinterpretCast<bfloat16_t>();
        Duplicate(zBuf, static_cast<bfloat16_t>(0.0f), SUB_ROWS * OUT_DIM);
        SetFlag<HardEvent::V_MTE3>(vToMte3Event_[0]);
        WaitFlag<HardEvent::V_MTE3>(vToMte3Event_[0]);
        GlobalTensor<bfloat16_t> dst;
        dst.SetGlobalBuffer(zeroSentinelGm);
        DataCopy(dst, zBuf, SUB_ROWS * OUT_DIM);
        SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
        WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[0]);
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[0]);
    }


    // Circular ORI decode into dedicated oriRing_: on consecutive Decode draft
    // tokens (same batch, oriCount == 128, oriBegin == prev + 1, prev had >= 2
    // CMP tiles so prev ORI Mm2 already retired via PARTIAL_READY), decode ONLY
    // the 1 single entering token into the evicted slot ((oriEnd-1 - oriBase) & 127).
    __aicore__ inline void DecodeOriTile(__gm__ bfloat16_t *dst, uint32_t nActual, uint32_t nAlign, bool canReuse)
    {
        if (canReuse && oriCacheValid_ && batch_ == oriCacheBatch_ && nActual == PAGE_TOKENS &&
            oriBegin_ == oriCacheBegin_ + 1U && oriEnd_ == oriCacheEnd_ + 1U) {
            const uint32_t ringRow = ((oriEnd_ - 1U) - oriCacheBase_) & 127U;
            if (lane_ == 0U) {
                dstGm_.SetGlobalBuffer(dst);
                dstNopeL_.SetGlobalBuffer(dst);
                dstNopeR_.SetGlobalBuffer(dst + static_cast<uint64_t>(kvTileRows_) * HALF_DIM);
                dstRope_.SetGlobalBuffer(dst + static_cast<uint64_t>(kvTileRows_) * NOPE_DIM);
                IssueBatch(true, PAGE_TOKENS - 1U, 0U, 1U);
                WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_[0]);
                DequantBf16(0U, 0U, 1U);
                SetFlag<HardEvent::V_MTE3>(vToMte3Event_[0]);
                WaitFlag<HardEvent::V_MTE3>(vToMte3Event_[0]);
                DataCopy(dstNopeL_[static_cast<uint64_t>(ringRow) * HALF_DIM], out_[0], HALF_DIM);
                DataCopy(dstNopeR_[static_cast<uint64_t>(ringRow) * HALF_DIM], out_[0][HALF_DIM], HALF_DIM);
                DataCopyParams ropeParams{1U, 4U, 16U, 0U};
                DataCopy(dstRope_[static_cast<uint64_t>(ringRow) * ROPE_DIM],
                         featRaw_[0][NOPE_DIM].ReinterpretCast<bfloat16_t>(), ropeParams);
                SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
                WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
                SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[0]);
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[0]);
                SetFlag<HardEvent::V_MTE2>(vToMte2Event_[0]);
                WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[0]);
            }
            oriCacheBegin_ = oriBegin_;
            oriCacheEnd_ = oriEnd_;
            return;
        }
        DecodeTile(dst, true, 0U, nActual, nAlign);
        if (nActual == PAGE_TOKENS) {
            oriCacheValid_ = true;
            oriCacheBatch_ = batch_;
            oriCacheBase_ = oriBegin_;
            oriCacheBegin_ = oriBegin_;
            oriCacheEnd_ = oriEnd_;
        } else {
            oriCacheValid_ = false;
        }
    }

    // Decode [0, nActual) of the tile into dst and zero pad [nActual, nAlign).
    __aicore__ inline void DecodeTile(__gm__ bfloat16_t *dst, bool oriKind, uint32_t cmpStart, uint32_t nActual,
                                      uint32_t nAlign)
    {
        dstGm_.SetGlobalBuffer(dst);
        dstNopeL_.SetGlobalBuffer(dst);
        dstNopeR_.SetGlobalBuffer(dst + static_cast<uint64_t>(kvTileRows_) * HALF_DIM);
        dstRope_.SetGlobalBuffer(dst + static_cast<uint64_t>(kvTileRows_) * NOPE_DIM);
        // V3 Part B: when Phase 1 already dequantised every physical page, the
        // per-tile Vec0 dequant degenerates into a pure BF16 gather.
        if (preDequant_ && kPreGatherEnabled) {
            DecodeTilePre(oriKind, cmpStart, nActual, nAlign);
            return;
        }
        DecodeTileBf16(dst, oriKind, cmpStart, nActual, nAlign);
    }

    __aicore__ inline void DecodeTileBf16(__gm__ bfloat16_t *dst, bool oriKind, uint32_t cmpStart, uint32_t nActual,
                                          uint32_t nAlign)
    {
        (void)dst;
        const uint32_t half = nActual / 2U;
        const uint32_t first = lane_ == 0U ? 0U : half;
        const uint32_t end = lane_ == 0U ? half : nActual;
        const uint32_t myCount = end - first;
        const uint32_t nBatches = (myCount + BATCH_ROWS - 1U) / BATCH_ROWS;

        if (nBatches > 0U) {
            const uint32_t firstTok = myCount < BATCH_ROWS ? myCount : BATCH_ROWS;
            IssueBatch(oriKind, cmpStart + first, 0U, firstTok);
            bool out0Busy = false;
            bool out1Busy = false;
            auto compactU32 = compact_.ReinterpretCast<uint32_t>();
            for (uint32_t b = 0U; b < nBatches; ++b) {
                const uint32_t slot = b & 1U;
                const uint32_t next = slot ^ 1U;
                const uint32_t base = b * BATCH_ROWS;
                const uint32_t nTok = (myCount - base < BATCH_ROWS) ? (myCount - base) : BATCH_ROWS;
                if (b + 1U < nBatches) {
                    if (b >= 1U) {
                        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[next]);
                        WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[next]);
                    }
                    const uint32_t nb = (b + 1U) * BATCH_ROWS;
                    const uint32_t nTokNext = (myCount - nb < BATCH_ROWS) ? (myCount - nb) : BATCH_ROWS;
                    IssueBatch(oriKind, cmpStart + first + nb, next, nTokNext);
                }
                WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_[slot]);
                // Static constant Gather offsets: every token i's 8B scale sits at i * 32B.
                Gather(compactU32, scaleRaw_[slot].ReinterpretCast<uint32_t>(), scaleOffs_[0], 0U, nTok * 2U);
                PipeBarrier<PIPE_V>();

                const uint32_t n0 = nTok < SUB_ROWS ? nTok : SUB_ROWS;
                if (out0Busy) {
                    WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
                }
                DequantBf16Sub(slot, 0U, 0U, n0);
                SetFlag<HardEvent::V_MTE3>(vToMte3Event_[0]);
                WaitFlag<HardEvent::V_MTE3>(vToMte3Event_[0]);
                const uint64_t rowBase = static_cast<uint64_t>(first + base);
                DataCopyParams nopeHalf0{static_cast<uint16_t>(n0), 16U, 16U, 0U};
                DataCopy(dstNopeL_[rowBase * HALF_DIM], out_[0], nopeHalf0);
                DataCopy(dstNopeR_[rowBase * HALF_DIM], out_[0][HALF_DIM], nopeHalf0);
                DataCopyParams rope0{static_cast<uint16_t>(n0), 4U, 16U, 0U};
                DataCopy(dstRope_[rowBase * ROPE_DIM],
                         featRaw_[slot][NOPE_DIM].ReinterpretCast<bfloat16_t>(), rope0);
                SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
                out0Busy = true;

                if (nTok > SUB_ROWS) {
                    const uint32_t n1 = nTok - SUB_ROWS;
                    if (out1Busy) {
                        WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[1]);
                    }
                    DequantBf16Sub(slot, SUB_ROWS, 1U, n1);
                    SetFlag<HardEvent::V_MTE3>(vToMte3Event_[1]);
                    WaitFlag<HardEvent::V_MTE3>(vToMte3Event_[1]);
                    DataCopyParams nopeHalf1{static_cast<uint16_t>(n1), 16U, 16U, 0U};
                    DataCopy(dstNopeL_[(rowBase + SUB_ROWS) * HALF_DIM], out_[1], nopeHalf1);
                    DataCopy(dstNopeR_[(rowBase + SUB_ROWS) * HALF_DIM], out_[1][HALF_DIM], nopeHalf1);
                    DataCopyParams rope1{static_cast<uint16_t>(n1), 4U, 16U, 0U};
                    DataCopy(dstRope_[(rowBase + SUB_ROWS) * ROPE_DIM],
                             featRaw_[slot][SUB_ROWS * FEAT_BYTES + NOPE_DIM].ReinterpretCast<bfloat16_t>(), rope1);
                    SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_[1]);
                    out1Busy = true;
                }

                SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[slot]);
                SetFlag<HardEvent::V_MTE2>(vToMte2Event_[slot]);
            }
            if (out0Busy) {
                WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
            }
            if (out1Busy) {
                WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[1]);
            }
            const uint32_t drain = nBatches < 2U ? nBatches : 2U;
            for (uint32_t d = 0U; d < drain; ++d) {
                WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[d]);
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[d]);
            }
        }

        if (lane_ == 0U && nActual < nAlign) {
            ZeroPad(nActual, nAlign);
        }
    }

    // ---- V5 TrackC C1: cross-stage HBM-gather prefetch (Decode only) ------
    // During iteration L we issue the first two 32-token gather batches of the
    // NEXT tile into featRaw_[0/1] right after ProcessVec1's score load. They
    // stream through MTE2 while ProcessVec1Compute/ProcessVec2 PIPE_V work runs,
    // so the next DecodeTile starts with two batches already resident and its
    // cold-start HBM stall is hidden. Only the !preDequant (Decode) path uses
    // this; Prefill and ORI-ring reuse keep the monolithic DecodeTileBf16.
    __aicore__ inline void DecodeTilePrefetchNext(bool oriKind, uint32_t cmpStart, uint32_t nActual)
    {
        const uint32_t half = nActual / 2U;
        const uint32_t first = lane_ == 0U ? 0U : half;
        const uint32_t end = lane_ == 0U ? half : nActual;
        const uint32_t myCount = end - first;
        const uint32_t nB = (myCount + BATCH_ROWS - 1U) / BATCH_ROWS;
        if (nB == 0U) {
            return;
        }
        const uint32_t n0 = myCount < BATCH_ROWS ? myCount : BATCH_ROWS;
        IssueBatch(oriKind, cmpStart + first, 0U, n0);
        if (nB > 1U) {
            const uint32_t n1 = (myCount - BATCH_ROWS < BATCH_ROWS) ? (myCount - BATCH_ROWS) : BATCH_ROWS;
            IssueBatch(oriKind, cmpStart + first + BATCH_ROWS, 1U, n1);
        }
    }

    // Consume the two pre-issued batches for THIS tile and gather the rest.
    // Mirrors DecodeTileBf16's per-batch pipeline with a 2-slot pre-fill.
    __aicore__ inline void DecodeTileWithPrefetch(__gm__ bfloat16_t *dst, bool oriKind, uint32_t cmpStart,
                                                  uint32_t nActual, uint32_t nAlign)
    {
        dstGm_.SetGlobalBuffer(dst);
        dstNopeL_.SetGlobalBuffer(dst);
        dstNopeR_.SetGlobalBuffer(dst + static_cast<uint64_t>(kvTileRows_) * HALF_DIM);
        dstRope_.SetGlobalBuffer(dst + static_cast<uint64_t>(kvTileRows_) * NOPE_DIM);
        const uint32_t half = nActual / 2U;
        const uint32_t first = lane_ == 0U ? 0U : half;
        const uint32_t end = lane_ == 0U ? half : nActual;
        const uint32_t myCount = end - first;
        const uint32_t nBatches = (myCount + BATCH_ROWS - 1U) / BATCH_ROWS;
        if (nBatches == 0U) {
            if (lane_ == 0U && nActual < nAlign) {
                ZeroPad(nActual, nAlign);
            }
            return;
        }
        bool out0Busy = false;
        bool out1Busy = false;
        auto compactU32 = compact_.ReinterpretCast<uint32_t>();
        for (uint32_t b = 0U; b < nBatches; ++b) {
            const uint32_t slot = b & 1U;
            const uint32_t base = b * BATCH_ROWS;
            const uint32_t nTok = (myCount - base < BATCH_ROWS) ? (myCount - base) : BATCH_ROWS;
            WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_[slot]);
            Gather(compactU32, scaleRaw_[slot].ReinterpretCast<uint32_t>(), scaleOffs_[0], 0U, nTok * 2U);
            PipeBarrier<PIPE_V>();

            const uint32_t n0 = nTok < SUB_ROWS ? nTok : SUB_ROWS;
            if (out0Busy) {
                WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
            }
            DequantBf16Sub(slot, 0U, 0U, n0);
            SetFlag<HardEvent::V_MTE3>(vToMte3Event_[0]);
            WaitFlag<HardEvent::V_MTE3>(vToMte3Event_[0]);
            const uint64_t rowBase = static_cast<uint64_t>(first + base);
            DataCopyParams nopeHalf0{static_cast<uint16_t>(n0), 16U, 16U, 0U};
            DataCopy(dstNopeL_[rowBase * HALF_DIM], out_[0], nopeHalf0);
            DataCopy(dstNopeR_[rowBase * HALF_DIM], out_[0][HALF_DIM], nopeHalf0);
            DataCopyParams rope0{static_cast<uint16_t>(n0), 4U, 16U, 0U};
            DataCopy(dstRope_[rowBase * ROPE_DIM], featRaw_[slot][NOPE_DIM].ReinterpretCast<bfloat16_t>(), rope0);
            SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
            out0Busy = true;

            if (nTok > SUB_ROWS) {
                const uint32_t n1 = nTok - SUB_ROWS;
                if (out1Busy) {
                    WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[1]);
                }
                DequantBf16Sub(slot, SUB_ROWS, 1U, n1);
                SetFlag<HardEvent::V_MTE3>(vToMte3Event_[1]);
                WaitFlag<HardEvent::V_MTE3>(vToMte3Event_[1]);
                DataCopyParams nopeHalf1{static_cast<uint16_t>(n1), 16U, 16U, 0U};
                DataCopy(dstNopeL_[(rowBase + SUB_ROWS) * HALF_DIM], out_[1], nopeHalf1);
                DataCopy(dstNopeR_[(rowBase + SUB_ROWS) * HALF_DIM], out_[1][HALF_DIM], nopeHalf1);
                DataCopyParams rope1{static_cast<uint16_t>(n1), 4U, 16U, 0U};
                DataCopy(dstRope_[(rowBase + SUB_ROWS) * ROPE_DIM],
                         featRaw_[slot][SUB_ROWS * FEAT_BYTES + NOPE_DIM].ReinterpretCast<bfloat16_t>(), rope1);
                SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_[1]);
                out1Busy = true;
            }

            SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[slot]);
            SetFlag<HardEvent::V_MTE2>(vToMte2Event_[slot]);
            // Both ring slots were pre-filled; refill this slot only after its
            // consumer retired, keeping 2 batches in flight.
            if (b + 2U < nBatches) {
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[slot]);
                WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[slot]);
                const uint32_t nb = (b + 2U) * BATCH_ROWS;
                const uint32_t nTokIss = (myCount - nb < BATCH_ROWS) ? (myCount - nb) : BATCH_ROWS;
                IssueBatch(oriKind, cmpStart + first + nb, slot, nTokIss);
            }
        }
        if (out0Busy) {
            WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
        }
        if (out1Busy) {
            WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[1]);
        }
        const uint32_t drain = nBatches < 2U ? nBatches : 2U;
        for (uint32_t d = 0U; d < drain; ++d) {
            WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[d]);
            WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[d]);
        }
        if (lane_ == 0U && nActual < nAlign) {
            ZeroPad(nActual, nAlign);
        }
    }

private:
    __aicore__ inline static float BitsToFloat(uint32_t bits)
    {
        union Bits {
            uint32_t u;
            float f;
        } v;
        v.u = bits;
        return v.f;
    }

    __aicore__ inline void InitTables()
    {
        // E8M0 -> FP32 with the x256 nope factor folded in:
        //   e == 0        -> 2^-127 * 256 = 2^-119
        //   e in [1,246]  -> (e + 8) << 23
        //   e >= 247      -> +inf (the true value overflows FP32)
        //   e == 255      -> NaN
        for (uint32_t i = 0U; i < 256U; ++i) {
            uint32_t bits;
            if (i == 255U) {
                bits = 0x7fc00000U;
            } else if (i == 0U) {
                bits = 0x04000000U;
            } else if (i >= 247U) {
                bits = 0x7f800000U;
            } else {
                bits = (i + 8U) << 23U;
            }
            e8Lut_.SetValue(i, BitsToFloat(bits));
        }
        // Static constant scale Gather offsets for 32 rows packed at 32B stride.
        auto scaleOffs64 = scaleOffs_[0].ReinterpretCast<uint64_t>();
        for (uint32_t i = 0U; i < BATCH_ROWS; ++i) {
            const uint32_t bo = i * BYTE_BLOCK;
            scaleOffs64.SetValue(i, (static_cast<uint64_t>(bo + 4U) << 32U) | static_cast<uint64_t>(bo));
        }
        // Static constant 0x4000 bitmask (256 B = 128 x uint16) for 2-op E4M3FN sign fix.
        auto mask64 = mask4000_.ReinterpretCast<uint64_t>();
        for (uint32_t i = 0U; i < 32U; ++i) {
            mask64.SetValue(i, 0x4000400040004000ULL);
        }
        SetFlag<HardEvent::S_V>(sToVEvent_[0]);
        WaitFlag<HardEvent::S_V>(sToVEvent_[0]);
    }

    __aicore__ inline uint32_t ResolveOriPage(uint32_t page)
    {
        if (page == lastOriPage_) {
            return lastOriPhys_;
        }
        uint32_t phys = 0xffffffffU;
        if (page < data_.oriTableWidth) {
            const int32_t p = oriTable_.GetValue(static_cast<uint64_t>(batch_) * data_.oriTableWidth + page);
            if (p >= 0 && static_cast<uint64_t>(p) < data_.oriPhysicalBlocks) {
                phys = static_cast<uint32_t>(p);
            }
        }
        lastOriPage_ = page;
        lastOriPhys_ = phys;
        return phys;
    }

    // ---- plan construction --------------------------------------------------
    __aicore__ inline bool ValidIndex(int32_t v) const
    {
        return v >= 0 && static_cast<uint32_t>(v) < cmpVisible_;
    }

    __aicore__ inline void BuildPlan(uint32_t sliceBegin, uint32_t sliceLen)
    {
        cmpTotal_ = 0U;
        planUb_.SetValue(0, 0);
        if (cmpVisible_ == 0U || sliceLen == 0U || data_.cmpTopk == 0U || data_.cmpTableWidth == 0U) {
            return;
        }
        const uint32_t maxRemain = sliceBegin < data_.cmpTopk ? (data_.cmpTopk - sliceBegin) : 0U;
        const uint32_t clampedLen = sliceLen < maxRemain ? sliceLen : maxRemain;
        const uint32_t topk = clampedLen < Qm2Ub::PLAN_MAX_INTS ? clampedLen : Qm2Ub::PLAN_MAX_INTS;
        if (topk == 0U) {
            return;
        }
        // Keep ALL BuildPlan scratch strictly inside [0 .. 57,856) so persistent
        // accUb_ at [73,728 .. 139,264) on Pre-Dequant Prefill is never touched.
        auto idxChunk = arenaBase_[0U].ReinterpretCast<int32_t>();
        GlobalTensor<int32_t> idxGm;
        idxGm.SetGlobalBuffer(cmpIdxRaw_ + row_ * static_cast<uint64_t>(data_.cmpTopk) + sliceBegin);
        if ((topk & 7U) == 0U) {
            DataCopy(idxChunk, idxGm, topk);
        } else {
            DataCopyExtParams idxParams{1U, topk * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
            DataCopyPadExtParams<int32_t> idxPad{false, 0U, 0U, 0U};
            DataCopyPad(idxChunk, idxGm, idxParams, idxPad);
        }
        SetFlag<HardEvent::MTE2_S>(mte2ToSEvent_);
        WaitFlag<HardEvent::MTE2_S>(mte2ToSEvent_);
        SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_[0]);
        WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_[0]);

        // V4 Unified Vectorised BuildPlan (CompareScalar + And + GatherMask):
        // handles BOTH full-valid Decode AND causal-masked / -1-padded Prefill
        // & S2=1k in ONE ~3 us PIPE_V pass with zero BuildPlanScalar fallback!
        if (topk < 64U || (topk & 63U) != 0U || blockSize_ != PAGE_TOKENS ||
            data_.cmpTableWidth > Qm2Ub::TABLE_MAX_INTS) {
            cmpTotal_ = BuildPlanScalar(topk, idxChunk);
            if (cmpTotal_ > 1U && data_.cmpPhysicalBlocks > 24000U) {
                BucketPlan32();
            }
            return;
        }
        const uint32_t maxTok = data_.cmpTableWidth * blockSize_;
        const uint32_t safeVis = cmpVisible_ < maxTok ? cmpVisible_ : maxTok;
        if (safeVis == 0U) {
            return;
        }
        LoadTable();

        // All scratch stays inside [0 .. 57,856) < OFF_ACC_UB_0 (73,728).
        LocalTensor<float> fIdx = arenaBase_[8192U].ReinterpretCast<float>();
        auto safeIdx = arenaBase_[16384U].ReinterpretCast<int32_t>();
        auto page = arenaBase_[24576U].ReinterpretCast<int32_t>();
        auto phys = arenaBase_[32768U].ReinterpretCast<int32_t>();
        auto packed = arenaBase_[40960U].ReinterpretCast<int32_t>();
        auto byteOff = arenaBase_[49152U].ReinterpretCast<uint32_t>();
        LocalTensor<uint8_t> maskValid = arenaBase_[57344U];
        LocalTensor<uint8_t> maskTmp = arenaBase_[57600U];
        const uint32_t maskU16Cnt = topk >> 4U;

        const float visF = static_cast<float>(static_cast<int32_t>(safeVis));
        const float maxValidF = static_cast<float>(static_cast<int32_t>(safeVis - 1U));
        const float physMaxF = static_cast<float>(static_cast<int32_t>(data_.cmpPhysicalBlocks));

        Cast(fIdx, idxChunk, RoundMode::CAST_RINT, topk);
        PipeBarrier<PIPE_V>();
        CompareScalar(maskValid, fIdx, 0.0f, CMPMODE::GE, topk);
        CompareScalar(maskTmp, fIdx, visF, CMPMODE::LT, topk);
        PipeBarrier<PIPE_V>();
        And(maskValid.ReinterpretCast<uint16_t>(), maskValid.ReinterpretCast<uint16_t>(),
            maskTmp.ReinterpretCast<uint16_t>(), maskU16Cnt);
        // Clamp fIdx into [0, safeVis - 1] so Gather never indexes out of tableUb_.
        Maxs(fIdx, fIdx, 0.0f, topk);
        PipeBarrier<PIPE_V>();
        Mins(fIdx, fIdx, maxValidF, topk);
        PipeBarrier<PIPE_V>();
        Cast(safeIdx, fIdx, RoundMode::CAST_TRUNC, topk);
        PipeBarrier<PIPE_V>();

        ShiftRight(page, safeIdx, static_cast<int32_t>(7), topk);
        PipeBarrier<PIPE_V>();
        ShiftLeft(byteOff, page.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(2), topk);
        PipeBarrier<PIPE_V>();
        Gather(phys, tableUb_, byteOff, 0U, topk);
        PipeBarrier<PIPE_V>();

        // Filter invalid physical page entries (phys < 0 || phys >= cmpPhysicalBlocks).
        Cast(fIdx, phys, RoundMode::CAST_RINT, topk);
        PipeBarrier<PIPE_V>();
        CompareScalar(maskTmp, fIdx, 0.0f, CMPMODE::GE, topk);
        PipeBarrier<PIPE_V>();
        And(maskValid.ReinterpretCast<uint16_t>(), maskValid.ReinterpretCast<uint16_t>(),
            maskTmp.ReinterpretCast<uint16_t>(), maskU16Cnt);
        PipeBarrier<PIPE_V>();
        CompareScalar(maskTmp, fIdx, physMaxF, CMPMODE::LT, topk);
        PipeBarrier<PIPE_V>();
        And(maskValid.ReinterpretCast<uint16_t>(), maskValid.ReinterpretCast<uint16_t>(),
            maskTmp.ReinterpretCast<uint16_t>(), maskU16Cnt);

        // Pack (phys << 7) | (safeIdx & 127) and stream-compact valid slots.
        ShiftLeft(page, page, static_cast<int32_t>(7), topk);
        PipeBarrier<PIPE_V>();
        Sub(page, safeIdx, page, topk);
        PipeBarrier<PIPE_V>();
        ShiftLeft(packed, phys, static_cast<int32_t>(7), topk);
        PipeBarrier<PIPE_V>();
        Add(packed, packed, page, topk);
        PipeBarrier<PIPE_V>();

        uint64_t rsvdCnt = 0ULL;
        GatherMaskParams gmParams;
        gmParams.repeatTimes = 1U;
        gmParams.src0BlockStride = 1U;
        gmParams.src0RepeatStride = 8U;
        gmParams.src1RepeatStride = 1U;
        GatherMask(planUb_[Qm2Ub::PLAN_HEADER_INTS], packed, maskValid.ReinterpretCast<uint32_t>(), true, topk,
                   gmParams, rsvdCnt);
        // The plan is consumed by scalar reads on PIPE_S; GatherMask runs on PIPE_V.
        SetFlag<HardEvent::V_S>(vToSEvent_[0]);
        WaitFlag<HardEvent::V_S>(vToSEvent_[0]);
        cmpTotal_ = static_cast<uint32_t>(rsvdCnt);
        if (cmpTotal_ > 1U && data_.cmpPhysicalBlocks > 24000U) {
            BucketPlan32();
        }
    }

    // V5 Track A (Split-KV rank slicing): keep only the compacted-plan rank
    // range [s*cnt/K, (s+1)*cnt/K). Every split builds the identical full plan
    // first, so the partition is deterministic across cores. A saturated
    // logical index array (cmpS2Size < cmpTopk) is otherwise split very
    // unevenly by a raw slot-range cut.
    __aicore__ inline void RankSlicePlan(uint32_t splitIdx, uint32_t splitK)
    {
        if (cmpTotal_ == 0U || splitK <= 1U) {
            return;
        }
        const uint32_t rankBegin =
            static_cast<uint32_t>((static_cast<uint64_t>(splitIdx) * cmpTotal_) / splitK);
        const uint32_t rankEnd =
            static_cast<uint32_t>((static_cast<uint64_t>(splitIdx + 1U) * cmpTotal_) / splitK);
        const uint32_t rankLen = rankEnd - rankBegin;
        if (rankBegin == 0U && rankEnd == cmpTotal_) {
            return;
        }
        if (rankLen == 0U) {
            cmpTotal_ = 0U;
            return;
        }
        if (rankBegin > 0U) {
            // In-place forward shift in UB (dst < src, non-overlapping): exact
            // for every cmpTotal_ (1..2048, including <64 / unaligned) and
            // avoids CompareScalar's 64-element alignment constraint.
            for (uint32_t i = 0U; i < rankLen; ++i) {
                planUb_.SetValue(Qm2Ub::PLAN_HEADER_INTS + i,
                                 planUb_.GetValue(Qm2Ub::PLAN_HEADER_INTS + rankBegin + i));
            }
            if ((rankLen & 1U) != 0U) {
                planUb_.SetValue(Qm2Ub::PLAN_HEADER_INTS + rankLen, 0);
            }
            SetFlag<HardEvent::S_V>(sToVEvent_[0]);
            WaitFlag<HardEvent::S_V>(sToVEvent_[0]);
        }
        cmpTotal_ = rankLen;
    }

    // Exact compaction. Returns the number of packed entries so the AIC and
    // the AIV always agree on the tile count.
    __aicore__ inline uint32_t BuildPlanScalar(uint32_t topk, const LocalTensor<int32_t> &idxChunk)
    {
        const bool ubTable = (batch_ == cachedBatch_) && (data_.cmpTableWidth <= Qm2Ub::TABLE_MAX_INTS);
        const bool pow2Block = (blockSize_ == PAGE_TOKENS);
        uint32_t count = 0U;
        uint32_t lastPage = 0xffffffffU;
        int32_t lastPhys = -1;
        for (uint32_t i = 0U; i < topk; ++i) {
            const int32_t selected = idxChunk.GetValue(i);
            if (!ValidIndex(selected)) {
                continue;
            }
            const uint32_t tok = static_cast<uint32_t>(selected);
            const uint32_t page = pow2Block ? (tok >> 7U) : (tok / blockSize_);
            if (page >= data_.cmpTableWidth) {
                continue;
            }
            int32_t p = lastPhys;
            if (page != lastPage) {
                p = ubTable ? tableUb_.GetValue(page)
                            : cmpTableRaw_[static_cast<uint64_t>(batch_) * data_.cmpTableWidth + page];
                lastPage = page;
                lastPhys = p;
            }
            if (p < 0 || static_cast<uint64_t>(p) >= data_.cmpPhysicalBlocks) {
                continue;
            }
            planUb_.SetValue(Qm2Ub::PLAN_HEADER_INTS + count,
                             static_cast<int32_t>((static_cast<uint32_t>(p) << 7U) | (tok & 127U)));
            ++count;
        }
        SetFlag<HardEvent::S_V>(sToVEvent_[0]);
        WaitFlag<HardEvent::S_V>(sToVEvent_[0]);
        SetFlag<HardEvent::V_MTE2>(vToMte2Event_[0]);
        WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[0]);
        return count;
    }

    __aicore__ inline void LoadTable()
    {
        if (batch_ == cachedBatch_) {
            return;
        }
        GlobalTensor<int32_t> tbl;
        tbl.SetGlobalBuffer(cmpTableRaw_ + static_cast<uint64_t>(batch_) * data_.cmpTableWidth);
        if ((data_.cmpTableWidth & 7U) == 0U) {
            DataCopy(tableUb_, tbl, data_.cmpTableWidth);
        } else {
            DataCopyExtParams tblParams{1U, data_.cmpTableWidth * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U,
                                        0U};
            DataCopyPadExtParams<int32_t> tblPad{false, 0U, 0U, 0U};
            DataCopyPad(tableUb_, tbl, tblParams, tblPad);
        }
        SetFlag<HardEvent::MTE2_S>(mte2ToSEvent_);
        WaitFlag<HardEvent::MTE2_S>(mte2ToSEvent_);
        SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_[0]);
        WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_[0]);
        cachedBatch_ = batch_;
    }



    // ---- DMA + dequant ------------------------------------------------------
    __aicore__ inline void Locate(bool oriKind, uint32_t slotIdx, uint32_t &phys, uint32_t &off)
    {
        if (oriKind) {
            const uint32_t tok = oriBegin_ + slotIdx;
            // The locked spec fixes block_size = 128; keep a shift fast path so
            // the hot scalar loop never pays for a variable integer division.
            const uint32_t page = (blockSize_ == PAGE_TOKENS) ? (tok >> 7U) : (tok / blockSize_);
            phys = ResolveOriPage(page);
            off = tok - page * blockSize_;
        } else {
            const uint32_t entry = static_cast<uint32_t>(planUb_.GetValue(Qm2Ub::PLAN_HEADER_INTS + slotIdx));
            phys = entry >> 7U;
            off = entry & 127U;
        }
    }

    // V4 Single-Pass IssueBatch: issues feature AND 32B-strided scale DMAs in
    // one scalar pass with static Gather offsets (zero Pass 2, zero scaleOffs
    // writes, zero S_V / V_S syncs, compile-time block stride constants).
    __aicore__ inline void IssueBatch(bool oriKind, uint32_t slotStart, uint32_t ubSlot, uint32_t nTok)
    {
        constexpr uint64_t STD_BLK_BYTES = 82944ULL;
        constexpr uint64_t STD_SCALE_OFF = 81920ULL;
        const bool stdBlock = (blockSize_ == PAGE_TOKENS && data_.kvBlockBytes == STD_BLK_BYTES);
        const uint64_t blkBytes = stdBlock ? STD_BLK_BYTES : static_cast<uint64_t>(data_.kvBlockBytes);
        const uint64_t scaleBlockOff = stdBlock ? STD_SCALE_OFF : static_cast<uint64_t>(blockSize_) * FEAT_BYTES;
        GlobalTensor<uint8_t> &src = (oriKind && !preSrcCmp_) ? oriKV_ : cmpKV_;
        const DataCopyPadExtParams<uint8_t> featPad{false, 0U, 0U, 0U};
        const DataCopyPadExtParams<uint8_t> scalePad{true, 0U, 24U, 0U};

        if (oriKind) {
            const uint32_t firstTok = oriBegin_ + slotStart;
            uint32_t k = 0U;
            while (k < nTok) {
                const uint32_t tok = firstTok + k;
                const uint32_t page = (blockSize_ == PAGE_TOKENS) ? (tok >> 7U) : (tok / blockSize_);
                const uint32_t phys = ResolveOriPage(page);
                const uint32_t off = tok - page * blockSize_;
                const uint32_t remPage = blockSize_ - off;
                const uint32_t r = (nTok - k < remPage) ? (nTok - k) : remPage;
                const uint64_t pBase = static_cast<uint64_t>(phys) * blkBytes;
                DataCopy(featRaw_[ubSlot][k * FEAT_BYTES], src[pBase + static_cast<uint64_t>(off) * FEAT_BYTES],
                         r * FEAT_BYTES);
                DataCopyExtParams sp{static_cast<uint16_t>(r), SCALE_BYTES, 0U, 0U, 0U};
                DataCopyPad(scaleRaw_[ubSlot][k * BYTE_BLOCK],
                            src[pBase + scaleBlockOff + static_cast<uint64_t>(off) * SCALE_BYTES], sp, scalePad);
                k += r;
            }
            SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_[ubSlot]);
            return;
        }

        // Sparse CMP fast path: when first two entries are not consecutive
        // (99.9% of random sparse S2 >= 10k), run a zero-stack-array fixed
        // 16-pair register loop reading plan64 directly; otherwise use the
        // exact run-coalescing loop (coalesces dense S2=1k/2k into 1 DMA).
        if (((slotStart | nTok) & 1U) == 0U && nTok >= 2U) {
            auto plan64 = planUb_.ReinterpretCast<uint64_t>();
            const uint32_t base64 = (Qm2Ub::PLAN_HEADER_INTS + slotStart) >> 1U;
            const uint32_t pairs = nTok >> 1U;
            const uint64_t pFirst = plan64.GetValue(base64);
            const uint32_t first0 = static_cast<uint32_t>(pFirst & 0xffffffffULL);
            const uint32_t first1 = static_cast<uint32_t>(pFirst >> 32U);
            if (first1 != first0 + 1U) {
                for (uint32_t i = 0U; i < pairs; ++i) {
                    const uint64_t packed = (i == 0U) ? pFirst : plan64.GetValue(base64 + i);
                    const uint32_t e0 = static_cast<uint32_t>(packed & 0xffffffffULL);
                    const uint32_t e1 = static_cast<uint32_t>(packed >> 32U);
                    const uint32_t k = i << 1U;
                    const uint32_t off0 = e0 & 127U;
                    if (e1 == e0 + 1U && off0 < 127U) {
                        const uint64_t pBase = static_cast<uint64_t>(e0 >> 7U) * blkBytes;
                        DataCopy(featRaw_[ubSlot][k * FEAT_BYTES],
                                 src[pBase + static_cast<uint64_t>(off0) * FEAT_BYTES], 2U * FEAT_BYTES);
                        DataCopyExtParams sp{2U, SCALE_BYTES, 0U, 0U, 0U};
                        DataCopyPad(scaleRaw_[ubSlot][k * BYTE_BLOCK],
                                    src[pBase + scaleBlockOff + static_cast<uint64_t>(off0) * SCALE_BYTES], sp,
                                    scalePad);
                        continue;
                    }
                    if (e0 != e1) {
                        const uint32_t lo = e0 < e1 ? e0 : e1;
                        const uint32_t hi = e0 < e1 ? e1 : e0;
                        const uint64_t loBase = static_cast<uint64_t>(lo >> 7U) * blkBytes;
                        const uint64_t hiBase = static_cast<uint64_t>(hi >> 7U) * blkBytes;
                        const uint32_t loOff = lo & 127U;
                        const uint32_t hiOff = hi & 127U;
                        const uint64_t loFeat = loBase + static_cast<uint64_t>(loOff) * FEAT_BYTES;
                        const uint64_t hiFeat = hiBase + static_cast<uint64_t>(hiOff) * FEAT_BYTES;
                        const uint64_t featGap = hiFeat - loFeat - FEAT_BYTES;
                        if (featGap < 0x7FFE0000ULL) {
                            const uint64_t loScale =
                                loBase + scaleBlockOff + static_cast<uint64_t>(loOff) * SCALE_BYTES;
                            const uint64_t hiScale =
                                hiBase + scaleBlockOff + static_cast<uint64_t>(hiOff) * SCALE_BYTES;
                            const uint32_t scaleGap = static_cast<uint32_t>(hiScale - loScale - SCALE_BYTES);
                            DataCopyExtParams fp{2U, FEAT_BYTES, static_cast<uint32_t>(featGap), 0U, 0U};
                            DataCopyPad(featRaw_[ubSlot][k * FEAT_BYTES], src[loFeat], fp, featPad);
                            DataCopyExtParams sp{2U, SCALE_BYTES, scaleGap, 0U, 0U};
                            DataCopyPad(scaleRaw_[ubSlot][k * BYTE_BLOCK], src[loScale], sp, scalePad);
                            continue;
                        }
                    }
                    const uint64_t b0 = static_cast<uint64_t>(e0 >> 7U) * blkBytes;
                    DataCopy(featRaw_[ubSlot][k * FEAT_BYTES], src[b0 + static_cast<uint64_t>(off0) * FEAT_BYTES],
                             FEAT_BYTES);
                    DataCopyExtParams sp0{1U, SCALE_BYTES, 0U, 0U, 0U};
                    DataCopyPad(scaleRaw_[ubSlot][k * BYTE_BLOCK],
                                src[b0 + scaleBlockOff + static_cast<uint64_t>(off0) * SCALE_BYTES], sp0, scalePad);
                    const uint64_t b1 = static_cast<uint64_t>(e1 >> 7U) * blkBytes;
                    const uint32_t off1 = e1 & 127U;
                    DataCopy(featRaw_[ubSlot][(k + 1U) * FEAT_BYTES],
                             src[b1 + static_cast<uint64_t>(off1) * FEAT_BYTES], FEAT_BYTES);
                    DataCopyPad(scaleRaw_[ubSlot][(k + 1U) * BYTE_BLOCK],
                                src[b1 + scaleBlockOff + static_cast<uint64_t>(off1) * SCALE_BYTES], sp0, scalePad);
                }
                SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_[ubSlot]);
                return;
            }
        }

        // Clustered / odd-tail CMP fallback with full run coalescing.
        uint32_t entries[BATCH_ROWS];
        if (((slotStart | nTok) & 1U) == 0U) {
            auto plan64 = planUb_.ReinterpretCast<uint64_t>();
            const uint32_t base64 = (Qm2Ub::PLAN_HEADER_INTS + slotStart) >> 1U;
            const uint32_t pairs = nTok >> 1U;
            for (uint32_t i = 0U; i < pairs; ++i) {
                const uint64_t packed = plan64.GetValue(base64 + i);
                entries[2U * i] = static_cast<uint32_t>(packed & 0xffffffffULL);
                entries[2U * i + 1U] = static_cast<uint32_t>(packed >> 32U);
            }
        } else {
            for (uint32_t i = 0U; i < nTok; ++i) {
                entries[i] = static_cast<uint32_t>(planUb_.GetValue(Qm2Ub::PLAN_HEADER_INTS + slotStart + i));
            }
        }

        uint32_t k = 0U;
        while (k < nTok) {
            const uint32_t e0 = entries[k];
            const uint32_t off0 = e0 & 127U;
            // Contiguous in-page run fast path.
            if (k + 1U < nTok && entries[k + 1U] == e0 + 1U && off0 < 127U) {
                uint32_t r = 2U;
                while (k + r < nTok && entries[k + r] == e0 + r && off0 + r < 128U) {
                    ++r;
                }
                const uint64_t pBase = static_cast<uint64_t>(e0 >> 7U) * blkBytes;
                DataCopy(featRaw_[ubSlot][k * FEAT_BYTES], src[pBase + static_cast<uint64_t>(off0) * FEAT_BYTES],
                         r * FEAT_BYTES);
                DataCopyExtParams sp{static_cast<uint16_t>(r), SCALE_BYTES, 0U, 0U, 0U};
                DataCopyPad(scaleRaw_[ubSlot][k * BYTE_BLOCK],
                            src[pBase + scaleBlockOff + static_cast<uint64_t>(off0) * SCALE_BYTES], sp, scalePad);
                k += r;
                continue;
            }
            // Isolated token: pair (e0, e1) in ascending address order so BOTH
            // feature and scale DataCopyPad use a 2-block burst in the same order.
            if (k + 1U < nTok) {
                const uint32_t e1 = entries[k + 1U];
                const bool nextRun = (k + 2U < nTok) && (entries[k + 2U] == e1 + 1U) && ((e1 & 127U) < 127U);
                if (!nextRun && e0 != e1) {
                    const uint32_t lo = e0 < e1 ? e0 : e1;
                    const uint32_t hi = e0 < e1 ? e1 : e0;
                    const uint64_t loBase = static_cast<uint64_t>(lo >> 7U) * blkBytes;
                    const uint64_t hiBase = static_cast<uint64_t>(hi >> 7U) * blkBytes;
                    const uint32_t loOff = lo & 127U;
                    const uint32_t hiOff = hi & 127U;
                    const uint64_t loFeat = loBase + static_cast<uint64_t>(loOff) * FEAT_BYTES;
                    const uint64_t hiFeat = hiBase + static_cast<uint64_t>(hiOff) * FEAT_BYTES;
                    const uint64_t featGap = hiFeat - loFeat - FEAT_BYTES;
                    if (featGap < 0x7FFE0000ULL) {
                        const uint64_t loScale = loBase + scaleBlockOff + static_cast<uint64_t>(loOff) * SCALE_BYTES;
                        const uint64_t hiScale = hiBase + scaleBlockOff + static_cast<uint64_t>(hiOff) * SCALE_BYTES;
                        const uint32_t scaleGap = static_cast<uint32_t>(hiScale - loScale - SCALE_BYTES);
                        DataCopyExtParams fp{2U, FEAT_BYTES, static_cast<uint32_t>(featGap), 0U, 0U};
                        DataCopyPad(featRaw_[ubSlot][k * FEAT_BYTES], src[loFeat], fp, featPad);
                        DataCopyExtParams sp{2U, SCALE_BYTES, scaleGap, 0U, 0U};
                        DataCopyPad(scaleRaw_[ubSlot][k * BYTE_BLOCK], src[loScale], sp, scalePad);
                        k += 2U;
                        continue;
                    }
                }
            }
            const uint64_t pBase = static_cast<uint64_t>(e0 >> 7U) * blkBytes;
            DataCopy(featRaw_[ubSlot][k * FEAT_BYTES], src[pBase + static_cast<uint64_t>(off0) * FEAT_BYTES],
                     FEAT_BYTES);
            DataCopyExtParams sp{1U, SCALE_BYTES, 0U, 0U, 0U};
            DataCopyPad(scaleRaw_[ubSlot][k * BYTE_BLOCK],
                        src[pBase + scaleBlockOff + static_cast<uint64_t>(off0) * SCALE_BYTES], sp, scalePad);
            k += 1U;
        }
        SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_[ubSlot]);
    }

    __aicore__ inline void BucketPlan32()
    {
        LocalTensor<int32_t> tmp = arenaBase_[0U].ReinterpretCast<int32_t>();
        const uint32_t alignedN = (cmpTotal_ + 7U) & ~7U;
        DataCopy(tmp, planUb_[Qm2Ub::PLAN_HEADER_INTS], alignedN);
        SetFlag<HardEvent::V_S>(vToSEvent_[0]);
        WaitFlag<HardEvent::V_S>(vToSEvent_[0]);
        uint16_t cnt[32];
        for (uint32_t b = 0U; b < 32U; ++b) {
            cnt[b] = 0U;
        }
        for (uint32_t i = 0U; i < cmpTotal_; ++i) {
            const uint32_t e = static_cast<uint32_t>(tmp.GetValue(i));
            ++cnt[(e >> 20U) & 31U];
        }
        uint16_t pos[32];
        uint16_t acc = 0U;
        for (uint32_t b = 0U; b < 32U; ++b) {
            pos[b] = acc;
            acc = static_cast<uint16_t>(acc + cnt[b]);
        }
        for (uint32_t i = 0U; i < cmpTotal_; ++i) {
            const int32_t raw = tmp.GetValue(i);
            const uint32_t b = (static_cast<uint32_t>(raw) >> 20U) & 31U;
            planUb_.SetValue(Qm2Ub::PLAN_HEADER_INTS + pos[b], raw);
            ++pos[b];
        }
        SetFlag<HardEvent::S_V>(sToVEvent_[0]);
        WaitFlag<HardEvent::S_V>(sToVEvent_[0]);
    }

    __aicore__ inline void DequantBf16(uint32_t mte2Slot, uint32_t outSlot, uint32_t nTok)
    {
        auto compact = compact_.ReinterpretCast<uint32_t>();
        auto scaleRawU32 = scaleRaw_[mte2Slot].ReinterpretCast<uint32_t>();
        Gather(compact, scaleRawU32, scaleOffs_[0], 0U, nTok * 2U);
        PipeBarrier<PIPE_V>();
        DequantBf16Sub(mte2Slot, 0U, outSlot, nTok);
    }

    __aicore__ inline void DequantBf16Sub(uint32_t mte2Slot, uint32_t rowStart, uint32_t outSlot, uint32_t nTok)
    {
        const uint32_t totalElem = nTok * NOPE_DIM;
        const uint32_t totalScales = nTok * SCALE_BYTES;
        UnaryRepeatParams codeParams;
        codeParams.dstBlkStride = 1;
        codeParams.srcBlkStride = 1;
        codeParams.dstRepStride = static_cast<uint8_t>(NOPE_DIM * sizeof(half) / BYTE_BLOCK);
        codeParams.srcRepStride = static_cast<uint8_t>(FEAT_BYTES / BYTE_BLOCK);

        auto halfOut = out_[outSlot].ReinterpretCast<half>();
        auto fp16Bits = out_[outSlot].ReinterpretCast<int16_t>();
        auto codesU = codes_.ReinterpretCast<uint16_t>();
        auto signU = tmpSign_.ReinterpretCast<uint16_t>();
        auto bitsU = fp16Bits.ReinterpretCast<uint16_t>();

        // W1: raw bytes -> FP16 from already-gathered compact_ scales.
        for (uint32_t part = 0U; part < 4U; ++part) {
            Cast(halfOut[part * 128U], featRaw_[mte2Slot][rowStart * FEAT_BYTES + part * 128U], RoundMode::CAST_NONE,
                 128U, static_cast<uint8_t>(nTok), codeParams);
        }
        Cast(scaleH_, compact_[rowStart * SCALE_BYTES], RoundMode::CAST_NONE, totalScales);
        PipeBarrier<PIPE_V>();

        Cast(codes_, halfOut, RoundMode::CAST_RINT, totalElem);
        Muls(scaleH_, scaleH_, static_cast<half>(4.0f), totalScales);
        PipeBarrier<PIPE_V>();

        ShiftLeft(bitsU, codesU, static_cast<uint16_t>(7), totalElem);
        Cast(scaleI_, scaleH_, RoundMode::CAST_TRUNC, totalScales);
        PipeBarrier<PIPE_V>();

        // For u >= 128, (u << 7) has bit 14 set (0x4000); adding (bitsU & 0x4000)
        // wraps bit 14 -> bit 15 with no carry out of bit 13, producing exact
        // ((u & 0x80) << 8) | ((u & 0x7F) << 7) = E4M3FN value / 256 in 1 fewer pass!
        And(signU, bitsU, mask4000_, 128U, static_cast<uint8_t>(totalElem >> 7U), {1, 1, 1, 8, 8, 0});
        Gather(scaleF_, e8Lut_, scaleI_.ReinterpretCast<uint32_t>(), 0U, totalScales);
        PipeBarrier<PIPE_V>();

        Add(fp16Bits, fp16Bits, tmpSign_.ReinterpretCast<int16_t>(), totalElem);
        Brcb(bcst_, scaleF_, static_cast<uint8_t>(nTok), {1, 8});
        PipeBarrier<PIPE_V>();

        Cast(work_, fp16Bits.ReinterpretCast<half>(), RoundMode::CAST_NONE, totalElem);
        PipeBarrier<PIPE_V>();

#pragma unroll
        for (uint32_t g = 0U; g < SCALE_BYTES; ++g) {
            Mul(work_[g * GROUP_SIZE], work_[g * GROUP_SIZE], bcst_[g * 8U], GROUP_SIZE,
                static_cast<uint8_t>(nTok), {1, 1, 0, 64, 64, 8});
        }
        PipeBarrier<PIPE_V>();
        Cast(out_[outSlot], work_, RoundMode::CAST_RINT, totalElem);
    }

    // Issue one 32-token interleaved [32, 576] BF16 gather batch into preKv_[slot].
    // Coalesces contiguous runs into single DataCopy bursts AND pairs isolated
    // CMP tokens into 2-block DataCopyPad bursts (4x fewer MTE2 calls vs separate
    // nope+rope!). Attention is permutation-invariant across KV tokens, so
    // ascending-address pairing needs zero post-swap.
    __aicore__ inline void IssuePreBatch(bool oriKind, uint32_t slotStart, const GlobalTensor<uint8_t> &kvGm,
                                         uint32_t slot, uint32_t nTok)
    {
        uint32_t tokPre[PRE_BATCH_ROWS];
        if (oriKind) {
            const uint32_t firstTok = oriBegin_ + slotStart;
            for (uint32_t i = 0U; i < nTok; ++i) {
                const uint32_t tok = firstTok + i;
                const uint32_t page = (blockSize_ == PAGE_TOKENS) ? (tok >> 7U) : (tok / blockSize_);
                const uint32_t phys = ResolveOriPage(page);
                const uint32_t off = tok - page * blockSize_;
                tokPre[i] = (phys << 7U) | off;
            }
        } else {
            if (((slotStart | nTok) & 1U) == 0U) {
                auto plan64 = planUb_.ReinterpretCast<uint64_t>();
                const uint32_t base64 = (Qm2Ub::PLAN_HEADER_INTS + slotStart) >> 1U;
                const uint32_t pairs = nTok >> 1U;
                for (uint32_t i = 0U; i < pairs; ++i) {
                    const uint64_t packed = plan64.GetValue(base64 + i);
                    tokPre[2U * i] = static_cast<uint32_t>(packed & 0xffffffffULL);
                    tokPre[2U * i + 1U] = static_cast<uint32_t>(packed >> 32U);
                }
            } else {
                for (uint32_t i = 0U; i < nTok; ++i) {
                    tokPre[i] = static_cast<uint32_t>(planUb_.GetValue(Qm2Ub::PLAN_HEADER_INTS + slotStart + i));
                }
            }
        }
        uint32_t k = 0U;
        while (k < nTok) {
            const uint32_t baseIdx = tokPre[k];
            uint32_t r = 1U;
            while (k + r < nTok && tokPre[k + r] == baseIdx + r) {
                ++r;
            }
            if (r >= 2U || oriKind) {
                DataCopy(preKv_[slot][k * PRE_ROW_BYTES], kvGm[static_cast<uint64_t>(baseIdx) * PRE_ROW_BYTES],
                         r * PRE_ROW_BYTES);
                k += r;
                continue;
            }
            const bool nextStartsRun = (k + 2U < nTok) && (tokPre[k + 2U] == tokPre[k + 1U] + 1U);
            if (k + 1U < nTok && !nextStartsRun) {
                const uint32_t t0 = baseIdx;
                const uint32_t t1 = tokPre[k + 1U];
                if (t0 != t1) {
                    const uint32_t dIdx = t0 < t1 ? (t1 - t0) : (t0 - t1);
                    if (dIdx <= (0x7FFFFFFFU / PRE_ROW_BYTES)) {
                        const uint32_t gap = (dIdx - 1U) * PRE_ROW_BYTES;
                        const uint32_t loIdx = t0 < t1 ? t0 : t1;
                        DataCopyExtParams fp{2U, PRE_ROW_BYTES, gap, 0U, 0U};
                        DataCopyPadExtParams<uint8_t> pad{false, 0U, 0U, 0U};
                        DataCopyPad(preKv_[slot][k * PRE_ROW_BYTES],
                                    kvGm[static_cast<uint64_t>(loIdx) * PRE_ROW_BYTES], fp, pad);
                        k += 2U;
                        continue;
                    }
                }
            }
            DataCopy(preKv_[slot][k * PRE_ROW_BYTES], kvGm[static_cast<uint64_t>(baseIdx) * PRE_ROW_BYTES],
                     PRE_ROW_BYTES);
            k += 1U;
        }
        SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_[slot]);
    }

    // Phase 2 gather: 32-token double-buffered interleaved BF16 DataCopy out of
    // Phase-1 [P, 128, 576] workspace, writing planar dstNope_/dstRope_ via two
    // strided MTE3 bursts per 32 tokens.
    __aicore__ inline void DecodeTilePre(bool oriKind, uint32_t cmpStart, uint32_t nActual, uint32_t nAlign)
    {
        const uint32_t half = nActual / 2U;
        const uint32_t first = lane_ == 0U ? 0U : half;
        const uint32_t end = lane_ == 0U ? half : nActual;
        const uint32_t myCount = end > first ? end - first : 0U;
        __gm__ bfloat16_t *srcKv = oriKind ? preOriNope_ : preCmpNope_;
        const uint32_t nBatches = (myCount + PRE_BATCH_ROWS - 1U) / PRE_BATCH_ROWS;
        if (nBatches > 0U && srcKv != nullptr) {
            GlobalTensor<uint8_t> kvGm;
            kvGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(srcKv));
            const uint32_t firstTok = myCount < PRE_BATCH_ROWS ? myCount : PRE_BATCH_ROWS;
            IssuePreBatch(oriKind, cmpStart + first, kvGm, 0U, firstTok);
            for (uint32_t b = 0U; b < nBatches; ++b) {
                const uint32_t slot = b & 1U;
                const uint32_t next = slot ^ 1U;
                const uint32_t base = b * PRE_BATCH_ROWS;
                const uint32_t nTok = (myCount - base < PRE_BATCH_ROWS) ? (myCount - base) : PRE_BATCH_ROWS;
                if (b + 1U < nBatches) {
                    if (b >= 1U) {
                        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[next]);
                    }
                    const uint32_t nb = (b + 1U) * PRE_BATCH_ROWS;
                    const uint32_t nTokNext = (myCount - nb < PRE_BATCH_ROWS) ? (myCount - nb) : PRE_BATCH_ROWS;
                    IssuePreBatch(oriKind, cmpStart + first + nb, kvGm, next, nTokNext);
                }
                WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_[slot]);
                SetFlag<HardEvent::V_MTE3>(vToMte3Event_[slot]);
                WaitFlag<HardEvent::V_MTE3>(vToMte3Event_[slot]);
                const uint64_t rowBase = static_cast<uint64_t>(first + base);
                DataCopyParams nopeHalf{static_cast<uint16_t>(nTok), 16U, 20U, 0U};
                DataCopy(dstNopeL_[rowBase * HALF_DIM], preKv_[slot].ReinterpretCast<bfloat16_t>(), nopeHalf);
                DataCopy(dstNopeR_[rowBase * HALF_DIM],
                         preKv_[slot][HALF_DIM * sizeof(bfloat16_t)].ReinterpretCast<bfloat16_t>(), nopeHalf);
                DataCopyParams ropeOut{static_cast<uint16_t>(nTok), 4U, 32U, 0U};
                DataCopy(dstRope_[rowBase * ROPE_DIM],
                         preKv_[slot][NOPE_DIM * sizeof(bfloat16_t)].ReinterpretCast<bfloat16_t>(), ropeOut);
                SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[slot]);
            }
            const uint32_t drain = nBatches < 2U ? nBatches : 2U;
            for (uint32_t d = 0U; d < drain; ++d) {
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[d]);
            }
            SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
            WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
        }
        if (lane_ == 0U && nActual < nAlign) {
            ZeroPad(nActual, nAlign);
        }
    }

    __aicore__ inline void ZeroPad(uint32_t from, uint32_t to)
    {
        LocalTensor<bfloat16_t> zBuf = preDequant_ ? preKv_[0].ReinterpretCast<bfloat16_t>() : out_[0];
        Duplicate(zBuf, static_cast<bfloat16_t>(0.0f), SUB_ROWS * NOPE_DIM);
        SetFlag<HardEvent::V_MTE3>(vToMte3Event_[0]);
        WaitFlag<HardEvent::V_MTE3>(vToMte3Event_[0]);
        uint32_t cur = from;
        while (cur < to) {
            const uint32_t n = (to - cur < SUB_ROWS) ? (to - cur) : SUB_ROWS;
            DataCopy(dstNopeL_[static_cast<uint64_t>(cur) * HALF_DIM], zBuf, n * HALF_DIM);
            DataCopy(dstNopeR_[static_cast<uint64_t>(cur) * HALF_DIM], zBuf, n * HALF_DIM);
            DataCopy(dstRope_[static_cast<uint64_t>(cur) * ROPE_DIM], zBuf, n * ROPE_DIM);
            cur += n;
        }
        SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
        WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[0]);
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[0]);
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2Event_[0]);
    }

    optiling::MixedQuantSparseFlashMlaQm2TilingData data_{};
    uint32_t lane_ = 0U;
    uint32_t blockSize_ = PAGE_TOKENS;
    uint32_t kvTileRows_ = KV_TILE_ROWS;
    LocalTensor<uint8_t> arenaBase_;
    uint32_t batch_ = 0U;
    uint64_t row_ = 0U;
    uint32_t oriBegin_ = 0U, oriEnd_ = 0U, oriCount_ = 0U;
    uint32_t cmpVisible_ = 0U, cmpTotal_ = 0U;
    uint32_t cachedBatch_ = 0xffffffffU;
    uint32_t lastOriPage_ = 0xffffffffU, lastOriPhys_ = 0xffffffffU;
    __gm__ int32_t *planGm_ = nullptr;
    __gm__ int32_t *planBaseGm_ = nullptr;
    __gm__ int32_t *cmpIdxRaw_ = nullptr;
    __gm__ int32_t *cmpTableRaw_ = nullptr;

    // V3 Part B state.
    bool preDequant_ = false;
    bool preSrcCmp_ = false;
    bool oriCacheValid_ = false;
    uint32_t oriCacheBatch_ = 0xffffffffU;
    uint32_t oriCacheBase_ = 0U, oriCacheBegin_ = 0U, oriCacheEnd_ = 0U;
    __gm__ bfloat16_t *preOriNope_ = nullptr;
    __gm__ bfloat16_t *preOriRope_ = nullptr;
    __gm__ bfloat16_t *preCmpNope_ = nullptr;
    __gm__ bfloat16_t *preCmpRope_ = nullptr;

    GlobalTensor<uint8_t> oriKV_, cmpKV_;
    GlobalTensor<int32_t> oriTable_, cmpTable_, cmpIndices_;
    GlobalTensor<bfloat16_t> dstGm_, dstNopeL_, dstNopeR_, dstRope_;

    LocalTensor<uint8_t> featRaw_[2], scaleRaw_[2], compact_;
    LocalTensor<int16_t> codes_;
    LocalTensor<uint16_t> tmpSign_;
    LocalTensor<half> scaleH_;
    LocalTensor<float> scaleF_, bcst_;
    LocalTensor<int32_t> scaleI_;
    LocalTensor<bfloat16_t> out_[2];
    LocalTensor<uint8_t> preKv_[2];
    LocalTensor<float> work_;
    LocalTensor<int32_t> planUb_, tableUb_;
    LocalTensor<float> e8Lut_;
    LocalTensor<uint32_t> scaleOffs_[2];
    LocalTensor<uint16_t> mask4000_;

    TEventID mte2ToSEvent_ = 0;
    TEventID mte2ToVEvent_[2] = {0, 0};
    TEventID vToMte2Event_[2] = {0, 0};
    TEventID vToMte3Event_[2] = {0, 0};
    TEventID mte3ToMte2Event_[2] = {0, 0};
    TEventID mte3ToVEvent_[2] = {0, 0};
    TEventID vToSEvent_[2] = {0, 0};
    TEventID sToVEvent_[2] = {0, 0};
    TEventID sToMte3Event_ = 0;
    TEventID mte3ToSEvent_ = 0;
};

} // namespace MqsmlaQm2

#endif // MIXED_QUANT_SPARSE_FLASH_MLA_QM2_CACHE_H
