/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mega_mhc_hc_pre_vector.h
 * \brief mega_mhc 阶段 C：hc_pre Vector（AIV，DESIGN.md §3.5.5 / §3.5.6）
 *
 * 跨 token 批处理实现（P1 性能迭代，源自穿刺 mmstagec2 的门控原型并修正尾块 stride）：
 *   每个 AIV 块负责 cRowsPerCore 个 token，按 activeRowFactor 行一批循环：
 *     1) 行平方和：逐 d 分块、逐 hc 路重读 BF16 h，h^2 后按 64 lane 累加到 sPart[t][64]；
 *     2) rstd = 1/sqrt(sum/k + normEps)，并展开为 32 B block 广播表；
 *     3) wsMix 升序合并（K 块部分和），u/v/g 分别落到 [t][8] / [t][i][8]；
 *     4) rstd 缩放 + postOut / pre / comb 门控；
 *     5) 跨 token 批量 Sinkhorn（WholeReduce 的 repeat 覆盖 4*R 行）；
 *     6) 写出 postOut / combOut；
 *     7) y 归约：重读 BF16 h，按 64 元素粒度跨 token 乘加。
 *
 * UB 预算（字节）：perRdf*R*Df + 1008*R + 512*ceil(R/8) + 256*ceil(R/2) + 1280，
 *   perRdf：快路 18（hIn 4 路 BF16 = 8、h32 4、y32 4、yOut BF16 = 2），
 *           兼容路径 16（hIn FP32 4、h32 4、y32 4、yOut 4），
 * 与 op_host 的 StageCBytes() 逐项一致。
 */

#ifndef __MEGA_MHC_HC_PRE_VECTOR_H__
#define __MEGA_MHC_HC_PRE_VECTOR_H__

#include "mega_mhc_common.h"
#include "mega_mhc_tiling_data.h"

namespace MegaMhc {

template <typename T>
class MegaMhcHcPreVector {
public:
    __aicore__ inline MegaMhcHcPreVector() {}

    __aicore__ inline void Init(GM_ADDR h, GM_ADDR y, GM_ADDR postOut, GM_ADDR combOut, GM_ADDR hcScale,
        GM_ADDR hcBase, const MegaMhcTilingData* tiling, TPipe* pipe)
    {
        tiling_ = tiling;
        hGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(h));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        postOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(postOut));
        combOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(combOut));

        const uint32_t r = tiling->activeRowFactor;
        const uint32_t df = (tiling->dFactor < ROW_ALIGN) ? ROW_ALIGN : tiling->dFactor;
        r_ = r;
        df_ = df;
        k_ = tiling->k;
        // Brcb 以 8 个 32 B block 为一组批量写：sRed/rstd 需容纳 64*ceil(R/8) 个 float，
        // b4r 需容纳 64*ceil(4R/8)，否则奇数 R 会越过 buffer 末尾踩到后续 buffer
        const uint32_t rstdFloats = CeilDivU(r, FLOAT_C0_SIZE) * FLOAT_C0_SIZE * FLOAT_C0_SIZE;
        const uint32_t b4rFloats = CeilDivU(HC_MULT * r, FLOAT_C0_SIZE) * FLOAT_C0_SIZE * FLOAT_C0_SIZE;
        // P2：快路把 YPass 一个 d 分块的 4 路 hc 行一次发齐（4 个异步 DataCopyPad + 一次等齐），
        // hIn 因此按 4 倍行数分配；兼容路径保持单路行缓冲。UB 口径见 op_host StageCBytes。
        // 实测（perf_20261118_110*）：yOut 再双缓冲会把快路抬到 20 B/(R*Df)，把 mid 的 Df 从
        // 512 压到 256（dc 迭代 4->8、单次块长减半），净损约 8.5us，故 yOut 维持单缓冲。
        fastH_ = (sizeof(T) == 2U);
        const uint32_t hInRows = fastH_ ? HC_MULT : 1U;
        // P37：分配改成表驱动（次序与原来的调用次序相同，UB 布局不变；见 mega_mhc_hc_post_fast.h 的 Init）。
        // P34（Sinkhorn 的 64-lane 窗口）：行归一化的 Div 与列和的三条 Add 以 8 个行块为一个窗口发射，
        // g_ 至少要有 8*ceil(R/2) 个块（奇数 R 时比 4R 多 4 块），末窗口的列和加法还要越过末端读 3 个块；
        // 列和按窗口落位，col_ 同样取 8*ceil(R/2) 个块。host 的 StageCBytes 含同一增量。
        const uint32_t winBlocks = FLOAT_C0_SIZE * CeilDivU(r, 2U);
        // Brcb 每次迭代固定读 8 个 float，scal 的 src 长度须 >= 8*repeatTime（ceil(4R/8)*8）
        const uint32_t scalFloats = CeilDivU(r * HC_MULT, FLOAT_C0_SIZE) * FLOAT_C0_SIZE;
        // P7：hcBase 的 6 个 4-float 门控（betaU/betaV/betaC×4）合并为一次 6 行 16 B 搬运，
        // 行距按 UB 的 32 B block 自然展开（与 MergeMix 的 u/v 多行搬运同模式），
        // 省去 5 次小 DMA 的固定延迟。布局：[0]=betaU、[1]=betaV、[2..5]=betaC[0..3]。
        TBuf<TPosition::VECCALC>* const bufs[] = {
            &hInBuf_, &h32Buf_, &y32Buf_, &yOutBuf_, &sPartBuf_, &sRedBuf_, &rstdBuf_, &uBuf_, &vBuf_, &gBuf_,
            &uvStgBuf_, &vStgBuf_, &gStgBuf_, &preBuf_, &poBuf_, &bPreBuf_, &colBuf_, &scalBuf_, &b4rBuf_, &onesBuf_,
            &hcScaleBuf_, &betaCBuf_};
        const uint32_t lens[] = {
            hInRows * r * df * static_cast<uint32_t>(sizeof(T)), r * df * static_cast<uint32_t>(sizeof(float)), r * df * static_cast<uint32_t>(sizeof(float)), r * df * static_cast<uint32_t>(sizeof(T)), r * 64U * static_cast<uint32_t>(sizeof(float)),
            rstdFloats * static_cast<uint32_t>(sizeof(float)), rstdFloats * static_cast<uint32_t>(sizeof(float)), r * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)), r * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)),
            (winBlocks + 3U) * BLOCK_BYTES, r * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)), r * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)),
            r * HC_MULT * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)), r * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)), r * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)),
            r * HC_MULT * 2U * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)), winBlocks * BLOCK_BYTES, scalFloats * static_cast<uint32_t>(sizeof(float)), b4rFloats * static_cast<uint32_t>(sizeof(float)),
            FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)), HC_MULT_ALIGN * static_cast<uint32_t>(sizeof(float)), (2U + HC_MULT) * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float))};
#pragma nounroll
        for (uint32_t i = 0U; i < sizeof(bufs) / sizeof(bufs[0U]); ++i) {
            pipe->InitBuffer(*bufs[i], lens[i]);
        }

        // P0：Gram 平方和路径的缓冲（仅流式快路）。A 的行是 token（每行 k=4d），
        // 所以 Gram 对角线就是该 token 的平方和：每 token 一行 16 float，GatherMask
        // 直接输出 R 个标量到 sRed_；循环掩码需要 (R+15) 个相位模式。
        gramMode_ = (tiling->reserved1 != 0U);
        if (gramMode_) {
            // P0-v9：对角抽取的行块 scratch（rCur x mAligned floats）。
            // P7：行宽按 CeilAlign(mL1,16) 参数化（原实现写死 48，即原门控 mL1<=48 的上限）。
            // 必须与 host 侧 StageCBytes 的 gramRowFloats 同源，否则 UB 预算与实际分配不一致。
            pipe->InitBuffer(gramRowsBuf_,
                r * CeilAlignU(tiling->mL1Size, BLOCK_CUBE) * static_cast<uint32_t>(sizeof(float)));
        }

        // P18（K-split 的归并暂存，仅快路且 cubeBlockDimK > 1）：全部 K 块的部分和先一次性搬入
        // [kb][t][6 个 32 B 块]（块布局与 u_/v_/g_ 的行相同），只等一次 MTE2/V 同步，再用
        // 「每个 K 块一条整行 Add + 3 条拷贝」完成累加与落位。
        // 暂存不额外占 UB：归并在阶段 C 开头，而 hIn_（仅 YPass 读 h 时使用，Sinkhorn 之后才写入）
        // 此时是空闲的，直接复用。需要的字节数 kDim x r x 192 <= r x Df x 8 即 Df >= 24 x kDim
        //（d=4096 的 kDim=16 在 Df=512/1024 下成立）；放不下的形状（很大的 k 配小 Df）退回逐块的
        // MergeMix。host 的 UB 模型因此不变。
        mixK_ = ((sizeof(T) == 2U) && (tiling->cubeBlockDimK > 1U)) ? tiling->cubeBlockDimK : 0U;
        if ((mixK_ > 1U) && (mixK_ * MIX_STG_ROW_FLOATS * static_cast<uint32_t>(sizeof(float)) >
            df * hInRows * static_cast<uint32_t>(sizeof(T)))) {
            mixK_ = 0U;
        }

        hIn_ = hInBuf_.Get<T>();
        if (gramMode_) {
            gramRows_ = gramRowsBuf_.Get<float>();
        }
        h32_ = h32Buf_.Get<float>();
        y32_ = y32Buf_.Get<float>();
        yOut_ = yOutBuf_.Get<T>();
        sPart_ = sPartBuf_.Get<float>();
        sRed_ = sRedBuf_.Get<float>();
        rstd_ = rstdBuf_.Get<float>();
        u_ = uBuf_.Get<float>();
        v_ = vBuf_.Get<float>();
        g_ = gBuf_.Get<float>();
        uvStg_ = uvStgBuf_.Get<float>();
        vStg_ = vStgBuf_.Get<float>();
        gStg_ = gStgBuf_.Get<float>();
        pre_ = preBuf_.Get<float>();
        po_ = poBuf_.Get<float>();
        bPre_ = bPreBuf_.Get<float>();
        col_ = colBuf_.Get<float>();
        scal_ = scalBuf_.Get<float>();
        b4r_ = b4rBuf_.Get<float>();
        ones_ = onesBuf_.Get<float>();
        hcScale_ = hcScaleBuf_.Get<float>();
        betaC_ = betaCBuf_.Get<float>();
        betaU_ = betaC_;
        betaV_ = betaC_[FLOAT_C0_SIZE];
        if (mixK_ > 1U) {
            mixStg_ = hInBuf_.Get<float>(); // 复用 hIn_（见上方说明）
        }

        GlobalTensor<float> scaleGm;
        scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hcScale));
        GlobalTensor<float> baseGm;
        baseGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hcBase));
        DataCopyPad(hcScale_, scaleGm, DataCopyExtParams{1U, 3U * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        // 一次搬入 6 行 × 4 float（hcBase 连续 24 float）：srcStride=0、dstGap=0，
        // UB 目的行距 = RoundUp32(16 B) = 32 B = FLOAT_C0_SIZE 个 float。
        DataCopyPad(betaC_, baseGm,
            DataCopyExtParams{static_cast<uint16_t>(2U + HC_MULT),
                HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        // P7：先发 Duplicate（V 流水）再等小 DMA（MTE2），把两次门控小 DMA 的延迟
        // 藏到清零指令之后，再统一做 MTE2_V / V_S 同步。
        Duplicate(ones_, 1.0F, static_cast<int32_t>(FLOAT_C0_SIZE));
        // MergeMix 的 DataCopyPad 每行只写前 4 个 float（16 B），但 UB 行距为 8 个 float；
        // 后续 Add/Exp 按整行读取，故把行内剩余 lane 与 staging 缓冲全部清零，避免传播
        // 未初始化值（RED-5）。g_/gStg_ 同时兼作全域 Exp 的输入，必须为有限值。
        Duplicate(u_, 0.0F, static_cast<int32_t>(r * FLOAT_C0_SIZE));
        Duplicate(v_, 0.0F, static_cast<int32_t>(r * FLOAT_C0_SIZE));
        Duplicate(g_, 0.0F, static_cast<int32_t>(r * HC_MULT * FLOAT_C0_SIZE));
        Duplicate(uvStg_, 0.0F, static_cast<int32_t>(r * FLOAT_C0_SIZE));
        Duplicate(vStg_, 0.0F, static_cast<int32_t>(r * FLOAT_C0_SIZE));
        Duplicate(gStg_, 0.0F, static_cast<int32_t>(r * HC_MULT * FLOAT_C0_SIZE));
        // RED-5 复核：以下缓冲的尾段/填充 lane 会被更宽范围的读消费（Brcb 固定读 8 元素、
        // Div/Cast 按 8/64 对齐批量读），统一清零，避免奇数 R、dLen 非 8/64 整数倍时读到未初始化值。
        Duplicate(pre_, 0.0F, static_cast<int32_t>(r * FLOAT_C0_SIZE));
        Duplicate(sPart_, 0.0F, static_cast<int32_t>(r * 64U));
        Duplicate(sRed_, 0.0F, static_cast<int32_t>(rstdFloats));
        Duplicate(scal_, 0.0F, static_cast<int32_t>(scalFloats));
        Duplicate(y32_, 0.0F, static_cast<int32_t>(r * df));
        // P7：不在此排空 V 流水——清零与随后 SplitFn/阶段 A 的 V 指令在 V 流水内按序执行，
        // 且各缓冲在阶段 C 首次使用前都有 V_MTE2/V 序保护；让 SplitFn 的 MTE2 搬入与清零重叠。
        // hcScale_ 由 MTE2 写入，只需 MTE2_V 即可安全地做标量读取（V_S 于此无依赖）。
        MegaSyncNow<HardEvent::MTE2_V>(EV_INIT_DMA);
        scaleU_ = hcScale_.GetValue(0);
        scaleV_ = hcScale_.GetValue(1);
        scaleG_ = hcScale_.GetValue(2);
    }

    // wsMix 基址（[kBlk][bs][mixPitch_] FP32），由编排层按 kBlk 分区传入；
    // wsSquareSum 紧随其后（workspace 布局：wsHq | wsMix | wsSq）
    __aicore__ inline void SetWs(GM_ADDR wsMixDev)
    {
        mixGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsMixDev));
        mixPitch_ = tiling_->mixHcAlign; // P23：128，K-split 为 32
        mixStride_ = tiling_->bs * mixPitch_;
        sqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsMixDev) +
            tiling_->wsMix / static_cast<uint64_t>(sizeof(float)));
        if (gramMode_) {
            // P0-v2：本 AIV 配对 AIC（blk/2）的 Gram ring 基址 = wsMix + wsSquareSum 之后
            //（⚠ 基址必须同时跳过 wsMix 与 wsSquareSum 两段；漏掉 wsMix 会读到 mix 数据——
            // v3 曾因此把 ring row0 读成了 mix 行）。
            // 每 AIC：GRAM_SLOTS 槽 x (ceil(mL1,16))^2 float 的 ND Gram 平铺。
            const uint32_t mAligned = RoundUp16(tiling_->mL1Size);
            const uint64_t ringOff = ((tiling_->wsMix + tiling_->wsSquareSum) /
                static_cast<uint64_t>(sizeof(float))) +
                static_cast<uint64_t>(GetBlockIdx() / 2U) * GRAM_SLOTS * mAligned * mAligned;
            gramGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsMixDev) + ringOff);

        }
    }

    __aicore__ inline void Process(uint32_t blk)
    {
        const uint32_t t0 = blk * tiling_->cRowsPerCore;
        const uint32_t rBlk = (blk + 1U == tiling_->cBlockNum) ? tiling_->cRowTail : tiling_->cRowsPerCore;
        ProcessBatches(t0, rBlk);
    }

    // P4-2 流式路径入口：处理任意连续 token 行区间 [t0, t0+rBlk)。
    // 调用方保证 rBlk <= activeRowFactor（或由内部 batch 循环拆分），且该区间的:
    //   1) h 与 wsSquareSum 已由本 AIV 的 phase A 写出；
    //   2) wsMix 已由配对 AIC 写出（8/9 号 CrossCore 信用）。
    // 流式路径取消了全局 SyncAll<false>()，故此处必须补一次本核局部 MTE3->MTE2 同步：
    // 保证本核此前所有 MTE3 写（h、平方和标量）完成后，阶段 C 的 MTE2 读才开始。
    // 该 event 为 Set+Wait 紧邻配对，与本类 WriteOutputs 末尾的同 ID 同步互不残留信用。
    __aicore__ inline void ProcessRows(uint32_t t0, uint32_t rBlk, uint32_t gramSlot = 0U,
        uint32_t gramRowLo = 0U)
    {
        if (rBlk == 0U) {
            return;
        }
        if (!preAicDone_) {
            MegaSyncNow<HardEvent::MTE3_MTE2>(EV_MTE3_MTE2);
        }
        const bool skipPre = preAicDone_;
        preAicDone_ = false;
        ProcessBatches(t0, rBlk, skipPre, gramSlot, gramRowLo);
    }

    // P7：流式单 tile（small-like）在等待配对 AIC 的 9 号信用之前，先完成只依赖本核阶段 A
    // 输出的平方和搬运与 rstd 计算；等待 AIC（B 预取 + Cube）的停顿因此被这段计算填充。
    // wsMix 仍必须等 9 号信用后读取。调用方保证 rBlk <= activeRowFactor（单批）。
    __aicore__ inline void ProcessRowsPreAic(uint32_t t0, uint32_t rBlk, uint32_t gramSlot = 0U,
        uint32_t gramRowLo = 0U)
    {
        if ((rBlk == 0U) || (tiling_->stageABf16 == 0U)) {
            return;
        }
        MegaSyncNow<HardEvent::MTE3_MTE2>(EV_MTE3_MTE2);
        const uint32_t rCur = MinU(r_, rBlk);
        if (gramMode_) {
            LoadGramSq(t0, rCur, gramSlot, gramRowLo);
        } else {
            LoadSqScalars(t0, rCur);
        }
        RstdPass(rCur);
        preAicDone_ = true;
    }

private:
    __aicore__ inline void ProcessBatches(uint32_t t0, uint32_t rBlk, bool skipPre = false,
        uint32_t gramSlot = 0U, uint32_t gramRowLo = 0U)
    {
        const int64_t iters = tiling_->iterTimes;
        for (uint32_t b = 0U; b * r_ < rBlk; ++b) {
            const uint32_t rCur = MinU(r_, rBlk - b * r_);
            const uint32_t tStart = t0 + b * r_;
            const uint32_t gramRowCur = gramRowLo + b * r_;
            const bool isFirstBatch = (b == 0U);
            const bool isLastBatch = ((b + 1U) * r_ >= rBlk);
            if (skipPre && (b == 0U)) {
                // P7：sq/rstd 已在 AIC 信用等待前完成（ProcessRowsPreAic），此处只搬 mix。
                if ((tiling_->stageABf16 != 0U) && (tiling_->cubeBlockDimK == 1U)) {
                    LoadMixFast(tStart, rCur);
                } else {
                    MergeMix(tStart, rCur);
                }
            } else if ((tiling_->stageABf16 != 0U) && (tiling_->cubeBlockDimK == 1U)) {
                // 快路且单一 K 块：sq 与 mix 的 5 个小 DMA 一次发齐、一次等齐，
                // 用随后的 RstdPass 计算覆盖 DMA 延迟（P7）。
                if (gramMode_) {
                    LoadGramAndMixFast(tStart, rCur, true, gramSlot, gramRowCur);
                } else {
                    LoadSqAndMixFast(tStart, rCur, true);
                }
                RstdPass(rCur);
            } else {
                if (tiling_->stageABf16 != 0U) {
                    // 快路：平方和已由阶段 A 写入 wsSquareSum[t]（每 token 1 个 float，紧凑排列），
                    // 本阶段不再二次读 h（P1：阶段 C 单遍化）
                    LoadSqScalars(tStart, rCur);
                } else {
                    SquareSumPass(tStart, rCur);
                }
                RstdPass(rCur);
                if constexpr (sizeof(T) == 2U) {
                    // P18：快路的 K 块归并用批量版（全部搬运只等一次；每 K 块一条整行 Add）；
                    // 暂存放不进 hIn_ 的形状（mixK_ == 0）仍用逐块的 MergeMix
                    if (mixK_ > 1U) {
                        MergeMixBatched(tStart, rCur);
                    } else {
                        MergeMix(tStart, rCur);
                    }
                } else {
                    MergeMix(tStart, rCur);
                }
            }
            GatePass(rCur);
            // P7：快路下把 YPass 的 h 搬入提前到 Sinkhorn 前发射，用依赖链掩盖 MTE2 延迟。
            if (fastH_) {
                PrefetchYRows(tStart, rCur, isFirstBatch);
            }
            Sinkhorn(rCur, iters);
            WriteOutputs(tStart, rCur, isLastBatch);
            YPass(tStart, rCur, fastH_, isFirstBatch);
        }
    }

    static constexpr int32_t EV_MTE2_V = 0;
    static constexpr int32_t EV_V_MTE3 = 1;
    static constexpr int32_t EV_MTE3_V = 2;
    static constexpr int32_t EV_INIT_DMA = 3;
    static constexpr int32_t EV_V_MTE2 = 5;
    static constexpr int32_t EV_MTE3_MTE2 = 6;
    static constexpr int32_t EV_GRAM_V_S = 4; // P0: 对角标量抽取（4/7 在阶段 C 未占用）
    // P25：YPass 的 h 搬入按行平面（i=0..3）各用一个 MTE2_V 事件（信用制：搬入后 Set、Cast 前 Wait）。
    // MTE2_V 的 0 号被其它处的紧邻 Set+Wait 复用、3 号是 EV_INIT_DMA，故取 1/4/5/6。
    static constexpr int32_t EV_MTE2_V_PLANE0 = 1;
    static constexpr int32_t EV_MTE2_V_PLANE1 = 4;
    static constexpr int32_t EV_MTE2_V_PLANE2 = 5;
    static constexpr int32_t EV_MTE2_V_PLANE3 = 6;
    static constexpr int32_t EV_GRAM_S_V = 7;

    // ---------------------------------------------------------------
    // h 行拷贝：rCur 个 token 的同一 hc 路、同一 d 分块（源行距 = HC_MULT*d 元素）
    //
    // UB 侧每 block 的地址步进 = RoundUp32(blockLen) + dstStride，故 dstStride = 0 时
    // 行距恰为 RoundUp32(dLen*sizeof(T)) = RoundUp16(dLen)*sizeof(T) = inPitch*sizeof(T)，
    // 与后续 Cast 的 rCur*inPitch 口径一致（dLen 非 16 倍数同样成立）。
    // ---------------------------------------------------------------
    __aicore__ inline void CopyHRows(uint32_t tStart, uint32_t rCur, uint32_t i, uint32_t dLo, uint32_t dLen,
        uint32_t dstOff = 0U)
    {
        const uint32_t d = tiling_->d;
        const uint32_t dLenBytes = dLen * static_cast<uint32_t>(sizeof(T));
        const uint32_t srcGapBytes = (HC_MULT * d - dLen) * static_cast<uint32_t>(sizeof(T));
        const int64_t base = static_cast<int64_t>(tStart) * HC_MULT * d + static_cast<int64_t>(i) * d +
            static_cast<int64_t>(dLo);
        DataCopyPad(hIn_[static_cast<int64_t>(dstOff)], hGm_[base],
            DataCopyExtParams{static_cast<uint16_t>(rCur), dLenBytes, srcGapBytes, 0U, 0U},
            DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0.0F)});
    }

    // P0-v9：ring 槽是 Gram 的 ND 平铺（mAligned x mAligned floats，行距 mAligned）。
    // ⚠ 不能用「每行 1 float」的 2D DataCopyPad 直接抽对角：GM->UB 的每个 block 在 UB
    // 侧按 32B 对齐落位（dstStride 单位是 block），4B 块会落到 8-float 步距上，
    // sRed_[1..] 读到陈旧值（实证：token ≡1 mod 3 全错）。改为整块 2D 读入
    // gramRows_（rCur 行连续），再以标量取对角值写入 sRed_。
    __aicore__ inline void GramDiagReduce(uint32_t rCur, uint32_t gramRowLo)
    {
        const uint32_t mAligned = RoundUp16(tiling_->mL1Size);
        // GramRingOffset 已含行首 gramRowLo*mAligned，对角线再加列号 gramRowLo。
        const int64_t base = GramRingOffset(gramSlot_, gramRowLo) + static_cast<int64_t>(gramRowLo);
        DataCopyPad(gramRows_, gramGm_[base],
            DataCopyExtParams{static_cast<uint16_t>(rCur), mAligned * static_cast<uint32_t>(sizeof(float)),
                0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
        MegaSyncNow<HardEvent::V_S>(EV_GRAM_V_S);
        for (uint32_t t = 0U; t < rCur; ++t) {
            sRed_.SetValue(t, gramRows_.GetValue(static_cast<int64_t>(t) * (mAligned + 1U)));
        }
        MegaSyncNow<HardEvent::S_V>(EV_GRAM_S_V);
    }

    __aicore__ inline int64_t GramRingOffset(uint32_t gramSlot, uint32_t gramRowLo) const
    {
        const uint32_t mAligned = RoundUp16(tiling_->mL1Size);
        return static_cast<int64_t>(gramSlot) * mAligned * mAligned +
            static_cast<int64_t>(gramRowLo) * mAligned;
    }

    __aicore__ inline void LoadGramSq(uint32_t tStart, uint32_t rCur, uint32_t gramSlot, uint32_t gramRowLo)
    {
        (void)tStart;
        gramSlot_ = gramSlot;
        GramDiagReduce(rCur, gramRowLo);
    }

    __aicore__ inline void LoadGramAndMixFast(uint32_t tStart, uint32_t rCur, bool needWar,
        uint32_t gramSlot, uint32_t gramRowLo)
    {
        if (needWar) {
            MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
        }
        gramSlot_ = gramSlot;
        GlobalTensor<float> src = mixGm_[static_cast<int64_t>(tStart) * mixPitch_];
        const uint32_t srcGapUv = (mixPitch_ - HC_MULT) * static_cast<uint32_t>(sizeof(float));
        DataCopyPad(u_, src, DataCopyExtParams{static_cast<uint16_t>(rCur),
            HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        DataCopyPad(v_, src[static_cast<int64_t>(HC_MULT)], DataCopyExtParams{static_cast<uint16_t>(rCur),
            HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        for (uint32_t rr = 0U; rr < rCur; ++rr) {
            DataCopyPad(g_[rr * HC_MULT * FLOAT_C0_SIZE],
                src[static_cast<int64_t>(rr) * mixPitch_ + 2 * HC_MULT],
                DataCopyExtParams{HC_MULT, HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        }
        MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
        GramDiagReduce(rCur, gramRowLo);
    }

    // ---------------------------------------------------------------
    // 1. 行平方和
    // ---------------------------------------------------------------
    __aicore__ inline void SquareSumPass(uint32_t tStart, uint32_t rCur)
    {
        const uint32_t d = tiling_->d;
        Duplicate(sPart_, 0.0F, static_cast<int32_t>(r_ * 64U));
        PipeBarrier<PIPE_V>();
        for (uint32_t dc = 0U; dc < tiling_->dChunkLoop; ++dc) {
            const uint32_t dLo = dc * df_;
            const uint32_t dLen = MinU(df_, d - dLo);
            const uint32_t inPitch = RoundUp16(dLen);
            const uint32_t srcRepBlk = inPitch / FLOAT_C0_SIZE;
            for (uint32_t i = 0U; i < HC_MULT; ++i) {
                MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
                CopyHRows(tStart, rCur, i, dLo, dLen);
                MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
                Cast(h32_, hIn_, RoundMode::CAST_NONE, static_cast<int32_t>(rCur * inPitch));
                PipeBarrier<PIPE_V>();
                Mul(h32_, h32_, h32_, static_cast<int32_t>(rCur * inPitch));
                PipeBarrier<PIPE_V>();
                for (uint32_t off = 0U; off < dLen; off += 64U) {
                    const uint32_t cnt = MinU(64U, dLen - off);
                    Add(sPart_, h32_[off], sPart_, static_cast<uint64_t>(cnt), static_cast<uint8_t>(rCur),
                        BinaryRepeatParams{1U, 1U, 1U, 8U, static_cast<uint16_t>(srcRepBlk), 8U});
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    // ---------------------------------------------------------------
    // 1'. 快路：直接搬入阶段 A 已算好的每 token 平方和
    //     布局：wsSquareSum 按 token 平铺（token t -> float 下标 t），容量公式见花路 tiling；
    //     一次连续搬运得到与兼容路径 sRed_ 完全一致的紧凑布局（lane 0 = s_t）
    // ---------------------------------------------------------------
    __aicore__ inline void LoadSqScalars(uint32_t tStart, uint32_t rCur, bool needWar = true)
    {
        if (needWar) {
            MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
        }
        DataCopyPad(sRed_, sqGm_[static_cast<int64_t>(tStart)],
            DataCopyExtParams{1U, rCur * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
    }

    // P7 快路（numK == 1）：一次发齐 sq + u/v/g 共 5 个小 DMA，单次 MTE2_V 等齐；
    // 目的布局与 MergeMix 的 kb=0 分支完全相同（u/v 多行 16 B、g 逐行 64 B）。
    // 调用方随后立即执行 RstdPass，使 DMA 延迟与 Rstd 计算部分重叠。
    // P7：只搬 mix（u/v/g）的快路版本，用于 sq/rstd 已提前完成的批次。
    __aicore__ inline void LoadMixFast(uint32_t tStart, uint32_t rCur)
    {
        MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
        GlobalTensor<float> src = mixGm_[static_cast<int64_t>(tStart) * mixPitch_];
        const uint32_t srcGapUv = (mixPitch_ - HC_MULT) * static_cast<uint32_t>(sizeof(float));
        DataCopyPad(u_, src, DataCopyExtParams{static_cast<uint16_t>(rCur),
            HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        DataCopyPad(v_, src[static_cast<int64_t>(HC_MULT)], DataCopyExtParams{static_cast<uint16_t>(rCur),
            HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        for (uint32_t rr = 0U; rr < rCur; ++rr) {
            DataCopyPad(g_[rr * HC_MULT * FLOAT_C0_SIZE],
                src[static_cast<int64_t>(rr) * mixPitch_ + 2 * HC_MULT],
                DataCopyExtParams{HC_MULT, HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        }
        MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
    }

    __aicore__ inline void LoadSqAndMixFast(uint32_t tStart, uint32_t rCur, bool needWar)
    {
        if (needWar) {
            MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
        }
        DataCopyPad(sRed_, sqGm_[static_cast<int64_t>(tStart)],
            DataCopyExtParams{1U, rCur * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        GlobalTensor<float> src = mixGm_[static_cast<int64_t>(tStart) * mixPitch_];
        const uint32_t srcGapUv = (mixPitch_ - HC_MULT) * static_cast<uint32_t>(sizeof(float));
        DataCopyPad(u_, src, DataCopyExtParams{static_cast<uint16_t>(rCur),
            HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        DataCopyPad(v_, src[static_cast<int64_t>(HC_MULT)], DataCopyExtParams{static_cast<uint16_t>(rCur),
            HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        for (uint32_t rr = 0U; rr < rCur; ++rr) {
            DataCopyPad(g_[rr * HC_MULT * FLOAT_C0_SIZE],
                src[static_cast<int64_t>(rr) * mixPitch_ + 2 * HC_MULT],
                DataCopyExtParams{HC_MULT, HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        }
        MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
    }

    // ---------------------------------------------------------------
    // 2. s -> rstd = 1/sqrt(s/k + normEps) -> 32 B block 广播表
    //    快路的 s 已由 LoadSqScalars 紧凑搬入 sRed_，无需再做 64 路归约
    // ---------------------------------------------------------------
    __aicore__ inline void RstdPass(uint32_t rCur)
    {
        if (tiling_->stageABf16 == 0U) {
            WholeReduceSum(sRed_, sPart_, 64, static_cast<int32_t>(rCur), 1, 1, 8);
            PipeBarrier<PIPE_V>();
        }
        Muls(sRed_, sRed_, 1.0F / static_cast<float>(static_cast<int32_t>(k_)), static_cast<int32_t>(rCur));
        Adds(sRed_, sRed_, tiling_->normEps, static_cast<int32_t>(rCur));
        Sqrt(sRed_, sRed_, static_cast<int32_t>(rCur));
        Div(sRed_, ones_, sRed_, static_cast<uint64_t>(FLOAT_C0_SIZE), static_cast<uint8_t>(CeilDivU(rCur, FLOAT_C0_SIZE)),
            BinaryRepeatParams{1U, 0U, 1U, 1U, 0U, 1U});
        Brcb(rstd_, sRed_, static_cast<uint8_t>(CeilDivU(rCur, FLOAT_C0_SIZE)), BrcbRepeatParams{1U, 8U});
    }

    // ---------------------------------------------------------------
    // 3. wsMix 升序合并
    // ---------------------------------------------------------------
    __aicore__ inline void MergeMix(uint32_t tStart, uint32_t rCur)
    {
        const uint32_t numK = tiling_->cubeBlockDimK;
        for (uint32_t kb = 0U; kb < numK; ++kb) {
            LocalTensor<float> uDst = (kb == 0U) ? u_ : uvStg_;
            LocalTensor<float> vDst = (kb == 0U) ? v_ : vStg_;
            LocalTensor<float> gDst = (kb == 0U) ? g_ : gStg_;
            GlobalTensor<float> src = mixGm_[static_cast<int64_t>(kb) * static_cast<int64_t>(mixStride_) +
                static_cast<int64_t>(tStart) * mixPitch_];
            MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
            const uint32_t srcGapUv = (mixPitch_ - HC_MULT) * static_cast<uint32_t>(sizeof(float));
            // 4 元素 = 16 B block 的批量搬运：UB 侧每 block 步进 RoundUp32(16) = 32 B，
            // 恰为 u_/v_ 的 [t][8] 行距（门控原型已实测）
            DataCopyPad(uDst, src, DataCopyExtParams{static_cast<uint16_t>(rCur),
                HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
            DataCopyPad(vDst, src[static_cast<int64_t>(HC_MULT)], DataCopyExtParams{static_cast<uint16_t>(rCur),
                HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
            // 注（P5 实测）：改为一次多行搬运（blockLen 64 B + dstStride 2 block）会让
            // combOut 出现 bad=3157/8192（mid）——本平台 UB 侧带 dstGap 的多行 DataCopyPad
            // 在该布局下不可靠，故保留逐行搬运（rCur 次小搬运由同一 MTE2_V 等待覆盖，
            // 实测不是瓶颈）。
            for (uint32_t rr = 0U; rr < rCur; ++rr) {
                DataCopyPad(gDst[rr * HC_MULT * FLOAT_C0_SIZE],
                    src[static_cast<int64_t>(rr) * mixPitch_ + 2 * HC_MULT],
                    DataCopyExtParams{HC_MULT, HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
            }
            MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
            if (kb > 0U) {
                Add(u_, u_, uvStg_, static_cast<int32_t>(rCur * FLOAT_C0_SIZE));
                Add(v_, v_, vStg_, static_cast<int32_t>(rCur * FLOAT_C0_SIZE));
                Add(g_, g_, gStg_, static_cast<int32_t>(HC_MULT * rCur * FLOAT_C0_SIZE));
            }
        }
    }

    // ---------------------------------------------------------------
    // 3'. 快路 K-split 归并的批量版（P18；兼容路径仍用上面的 MergeMix）
    //
    // 与 MergeMix 的搬运、累加次序完全相同（K 块升序、逐块 Add），结果逐位不变；改的是同步粒度
    // 和指令条数。减法实验实测 MergeMix 占 kernel 的 8%~10%（S=64 / 256 / 384 为 5.0 / 11.2 / 12.6 us），
    // 逐核数据表明成本主要来自向量指令的固定延迟：它每个 K 块发 3 条 Add（共 45 条，每条约
    // 0.1~0.23 us，与 repeat 数近似线性），还夹着 32 次跨流水等待。本实现：
    //   ① 全部 K 块的搬运一次性发出、只等一次（搬运条数不变：MTE2 行数实测不是瓶颈）；
    //   ② 累加在暂存里按整行进行——u / v / g 的 4 个行块在同一行内连续（6 个 32 B 块），一条
    //      整行 Add 同时累加三个字段，15 条代替 45 条；
    //   ③ 最后 3 条跨步拷贝把 K 块 0 的行落到 u_ / v_ / g_（源行距 6 个 block）。
    // 暂存复用 YPass 的 hIn_（见 Init），所以函数末尾排空 V 流水后才允许 h 预取覆盖它。
    // ---------------------------------------------------------------
    __aicore__ inline void MergeMixBatched(uint32_t tStart, uint32_t rCur)
    {
        const uint32_t numK = tiling_->cubeBlockDimK;
        const uint32_t srcGapUv = (mixPitch_ - HC_MULT) * static_cast<uint32_t>(sizeof(float));
        MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
        for (uint32_t kb = 0U; kb < numK; ++kb) {
            LocalTensor<float> row = mixStg_[static_cast<int64_t>(kb) * r_ * MIX_STG_ROW_FLOATS];
            GlobalTensor<float> src = mixGm_[static_cast<int64_t>(kb) * static_cast<int64_t>(mixStride_) +
                static_cast<int64_t>(tStart) * mixPitch_];
            // u / v：每 token 一个 16 B block，UB 侧行距 192 B（RoundUp32(16) + dstStride 5 block），
            // v 相对 u 偏 1 个 block
            DataCopyPad(row, src, DataCopyExtParams{static_cast<uint16_t>(rCur),
                HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, MIX_STG_ROW_BLOCKS - 1U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
            DataCopyPad(row[FLOAT_C0_SIZE], src[static_cast<int64_t>(HC_MULT)],
                DataCopyExtParams{static_cast<uint16_t>(rCur), HC_MULT * static_cast<uint32_t>(sizeof(float)),
                    srcGapUv, MIX_STG_ROW_BLOCKS - 1U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
            // g：逐 token 的 HC_MULT 个 16 B block（UB 行距 32 B），同 MergeMix
            for (uint32_t rr = 0U; rr < rCur; ++rr) {
                DataCopyPad(row[rr * MIX_STG_ROW_FLOATS + 2U * FLOAT_C0_SIZE],
                    src[static_cast<int64_t>(rr) * mixPitch_ + 2 * HC_MULT],
                    DataCopyExtParams{HC_MULT, HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
            }
        }
        MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
        const uint8_t rep = static_cast<uint8_t>(rCur);
        // 整行累加：一条指令同时加 u、v、g 的全部 6 个块（每块 8 个 lane；每块只有低 4 个 lane 是
        // 有效数据，高 4 个 lane 是搬运留下的无关值，落位时按 lane 数只取低 4 个，不会被读）。
        // 注意：本重载的 mask 是「每轮连续参与的 lane 个数」（计数模式），不是位掩码。
        for (uint32_t kb = 1U; kb < numK; ++kb) {
            Add(mixStg_, mixStg_, mixStg_[static_cast<int64_t>(kb) * r_ * MIX_STG_ROW_FLOATS],
                static_cast<uint64_t>(MIX_STG_ROW_FLOATS), rep,
                BinaryRepeatParams{1U, 1U, 1U, MIX_STG_ROW_BLOCKS, MIX_STG_ROW_BLOCKS, MIX_STG_ROW_BLOCKS});
        }
        // 落位：K 块 0 的行（已是全部 K 块之和）拷到 u_ / v_ / g_（u、v 取每块的低 4 lane，g 取 4 个整块）
        const LocalTensor<float> s0 = mixStg_;
        Adds(u_, s0, 0.0F, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, MIX_STG_ROW_BLOCKS});
        Adds(v_, s0[FLOAT_C0_SIZE], 0.0F, static_cast<uint64_t>(HC_MULT), rep,
            UnaryRepeatParams{1U, 1U, 1U, MIX_STG_ROW_BLOCKS});
        Adds(g_, s0[2U * FLOAT_C0_SIZE], 0.0F, static_cast<uint64_t>(HC_MULT * FLOAT_C0_SIZE), rep,
            UnaryRepeatParams{1U, 1U, HC_MULT, MIX_STG_ROW_BLOCKS});
        // 暂存与 hIn_ 是同一块 UB：YPass 的 h 预取（PrefetchYRows）在首批会跳过 V->MTE2 的 WAR 同步，
        // 故这里必须先排空本核 V 流水，保证上面的 3 条拷贝读完暂存后，MTE2 才能往 hIn_ 写 h。
        MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
    }


    // ---------------------------------------------------------------
    // 4. rstd 缩放 + postOut / pre / comb 门控
    // ---------------------------------------------------------------
    __aicore__ inline void GatePass(uint32_t rCur)
    {
        const uint8_t rep = static_cast<uint8_t>(rCur);
        Mul(u_, u_, rstd_, static_cast<uint64_t>(HC_MULT), rep, BinaryRepeatParams{1U, 1U, 1U, 1U, 1U, 1U});
        Mul(v_, v_, rstd_, static_cast<uint64_t>(HC_MULT), rep, BinaryRepeatParams{1U, 1U, 1U, 1U, 1U, 1U});
        for (uint32_t i = 0U; i < HC_MULT; ++i) {
            Mul(g_[i * FLOAT_C0_SIZE], g_[i * FLOAT_C0_SIZE], rstd_, static_cast<uint64_t>(HC_MULT), rep,
                BinaryRepeatParams{1U, 1U, 1U, HC_MULT, HC_MULT, 1U});
        }

        // postOut = 2 * sigmoid(v * hcScale[1] + hcBase[4:8])，不加 hcEps
        Muls(po_, v_, scaleV_, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Add(po_, po_, betaV_, static_cast<uint64_t>(HC_MULT), rep, BinaryRepeatParams{1U, 1U, 1U, 1U, 1U, 0U});
        Muls(po_, po_, -1.0F, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Exp(po_, po_, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Adds(po_, po_, 1.0F, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Div(po_, ones_, po_, static_cast<uint64_t>(HC_MULT), rep, BinaryRepeatParams{1U, 0U, 0U, 1U, 0U, 1U});
        Muls(po_, po_, 2.0F, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});

        // pre = sigmoid(u * hcScale[0] + hcBase[0:4]) + hcEps
        Muls(pre_, u_, scaleU_, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Add(pre_, pre_, betaU_, static_cast<uint64_t>(HC_MULT), rep, BinaryRepeatParams{1U, 1U, 1U, 1U, 1U, 0U});
        Muls(pre_, pre_, -1.0F, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Exp(pre_, pre_, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Adds(pre_, pre_, 1.0F, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Div(pre_, ones_, pre_, static_cast<uint64_t>(HC_MULT), rep, BinaryRepeatParams{1U, 0U, 0U, 1U, 0U, 1U});
        Adds(pre_, pre_, tiling_->hcEps, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});

        // C = g * hcScale[2] + betaC
        for (uint32_t i = 0U; i < HC_MULT; ++i) {
            Muls(g_[i * FLOAT_C0_SIZE], g_[i * FLOAT_C0_SIZE], scaleG_, static_cast<uint64_t>(HC_MULT), rep,
                UnaryRepeatParams{1U, 1U, HC_MULT, HC_MULT});
            Add(g_[i * FLOAT_C0_SIZE], g_[i * FLOAT_C0_SIZE], betaC_[(2U + i) * FLOAT_C0_SIZE], static_cast<uint64_t>(HC_MULT),
                rep, BinaryRepeatParams{1U, 1U, 1U, HC_MULT, HC_MULT, 0U});
        }

        // y 的标量广播表：bPre[t*64 + i*8] 为 pre[t][i] 的 8 lane 广播块
        for (uint32_t rr = 0U; rr < rCur; ++rr) {
            Brcb(bPre_[rr * HC_MULT * FLOAT_C0_SIZE * 2U], pre_[rr * FLOAT_C0_SIZE], 1U, BrcbRepeatParams{1U, 8U});
        }
    }

    // ---------------------------------------------------------------
    // 5. 跨 token 批量 Sinkhorn
    // ---------------------------------------------------------------
    __aicore__ inline void Sinkhorn(uint32_t rCur, int64_t iters)
    {
        const uint8_t rep4 = static_cast<uint8_t>(HC_MULT * rCur);
        const uint32_t cnt4 = HC_MULT * rCur;

        // P7：链内均为 PIPE_V 上的直接数据依赖（同流水按序执行），显式 PipeBarrier 冗余；
        // 编译器 --cce-auto-sync 会按数据依赖插入所需 V-V 同步。去掉逐 op 屏障以缩短
        // 20 次迭代的依赖链。
        WholeReduceMax(scal_, g_, static_cast<int32_t>(HC_MULT), static_cast<int32_t>(cnt4), 1, 1, 1,
            ReduceOrder::ORDER_ONLY_VALUE);
        Brcb(b4r_, scal_, static_cast<uint8_t>(CeilDivU(cnt4, FLOAT_C0_SIZE)), BrcbRepeatParams{1U, 8U});
        Sub(g_, g_, b4r_, static_cast<uint64_t>(HC_MULT), rep4, BinaryRepeatParams{1U, 1U, 1U, 1U, 1U, 1U});
        Exp(g_, g_, static_cast<int32_t>(HC_MULT * rCur * FLOAT_C0_SIZE));
        RowNormalize(rCur, false);
        Adds(g_, g_, tiling_->hcEps, static_cast<uint64_t>(HC_MULT), rep4, UnaryRepeatParams{1U, 1U, 1U, 1U});
        if ((rCur >= kTiledMinRows) && TiledFits(rCur)) {
            SinkhornTiled(rCur, iters);
            return;
        }
        ColNormalize(rCur);
        for (int64_t it = 0; it < iters - 1; ++it) {
            RowNormalize(rCur, true);
            ColNormalize(rCur);
        }
    }

    __aicore__ inline void RowNormalize(uint32_t rCur, bool addEps)
    {
        const uint8_t rep4 = static_cast<uint8_t>(HC_MULT * rCur);
        const uint32_t cnt4 = HC_MULT * rCur;
        WholeReduceSum(scal_, g_, static_cast<int32_t>(HC_MULT), static_cast<int32_t>(cnt4), 1, 1, 1);
        if (addEps) {
            Adds(scal_, scal_, tiling_->hcEps, static_cast<int32_t>(cnt4));
        }
        Brcb(b4r_, scal_, static_cast<uint8_t>(CeilDivU(cnt4, FLOAT_C0_SIZE)), BrcbRepeatParams{1U, 8U});
        // P34：g_ 的行块 (t,i) 是一个 32 B 块，只用 lane 0..3。原来一个 repeat 只处理一个行块（4r 个 repeat，
        // 每个 repeat 的 64 个 lane 里只有 4 个有效）。本平台的向量指令按 repeat 计费（每条约 15 ns 加每个
        // repeat 的增量，实测见 a3_compare REPORT §10.29），改成 8 个行块一个窗口后只要 ceil(4r/8) 个 repeat。
        // 有效 lane 上的运算与次序不变；lane 4..7 是无用值（Exp 之后本来就不是有效数据），读取时都按 lane 掩码。
        Div(g_, g_, b4r_, static_cast<uint64_t>(FLOAT_C0_SIZE * FLOAT_C0_SIZE),
            static_cast<uint8_t>(CeilDivU(cnt4, FLOAT_C0_SIZE)),
            BinaryRepeatParams{1U, 1U, 1U, FLOAT_C0_SIZE, FLOAT_C0_SIZE, FLOAT_C0_SIZE});
    }

    __aicore__ inline void ColNormalize(uint32_t rCur)
    {
        const uint8_t rep = static_cast<uint8_t>(rCur);
        // P7：列和改为两两归并（a=g0+g1, b=g2+g3, col=a+b)，把关键路径由 4 级降到 2 级；
        // b4r_ 在本阶段空闲（上一轮 Div 已消费、下一轮 RowNormalize 的 Brcb 才重写）故作临时。
        // P34：三条加法同样改成 8 个行块一个窗口（各 ceil(4r/8) 个 repeat）。逐块算出的是 g[k]+g[k+1]、
        // g[k+2]+g[k+3] 与二者之和；只有每个 token 的第 0 行块（块 4t）正好是它四个行块的和，其余块是无用值。
        // 所以真列和落在 col_ 的块 4t：下面的 eps 与四个 Div 按 4 个块的 repeat 步长取数。
        const uint8_t repW = static_cast<uint8_t>(CeilDivU(HC_MULT * rCur, FLOAT_C0_SIZE));
        Add(b4r_, g_, g_[FLOAT_C0_SIZE], static_cast<uint64_t>(FLOAT_C0_SIZE * FLOAT_C0_SIZE), repW,
            BinaryRepeatParams{1U, 1U, 1U, FLOAT_C0_SIZE, FLOAT_C0_SIZE, FLOAT_C0_SIZE});
        Add(col_, g_[2 * FLOAT_C0_SIZE], g_[3 * FLOAT_C0_SIZE], static_cast<uint64_t>(FLOAT_C0_SIZE * FLOAT_C0_SIZE),
            repW, BinaryRepeatParams{1U, 1U, 1U, FLOAT_C0_SIZE, FLOAT_C0_SIZE, FLOAT_C0_SIZE});
        Add(col_, col_, b4r_, static_cast<uint64_t>(FLOAT_C0_SIZE * FLOAT_C0_SIZE), repW,
            BinaryRepeatParams{1U, 1U, 1U, FLOAT_C0_SIZE, FLOAT_C0_SIZE, FLOAT_C0_SIZE});
        Adds(col_, col_, tiling_->hcEps, static_cast<uint64_t>(HC_MULT), rep,
            UnaryRepeatParams{1U, 1U, HC_MULT, HC_MULT});
        if (rCur < 5U) {
            for (uint32_t i = 0U; i < HC_MULT; ++i) {
                Div(g_[i * FLOAT_C0_SIZE], g_[i * FLOAT_C0_SIZE], col_, static_cast<uint64_t>(HC_MULT), rep,
                    BinaryRepeatParams{1U, 1U, 1U, HC_MULT, HC_MULT, HC_MULT});
            }
        } else {
            // P34：行数较多时，把块 4t 的列和（已加 eps）原地复制到同一 token 的另外三个行块
            //（块 4t+i，与源块 4t 不重叠），再用一条 64-lane 窗口的 Div 一次除完四个行块：
            // 四条 Div 的 4r 个 repeat 换成三条廉价拷贝的 3r 个 repeat 加 ceil(4r/8) 个 Div repeat。
            for (uint32_t i = 1U; i < HC_MULT; ++i) {
                Adds(col_[i * FLOAT_C0_SIZE], col_, 0.0F, static_cast<uint64_t>(HC_MULT), rep,
                    UnaryRepeatParams{1U, 1U, HC_MULT, HC_MULT});
            }
            Div(g_, g_, col_, static_cast<uint64_t>(FLOAT_C0_SIZE * FLOAT_C0_SIZE), repW,
                BinaryRepeatParams{1U, 1U, 1U, FLOAT_C0_SIZE, FLOAT_C0_SIZE, FLOAT_C0_SIZE});
        }
    }

    // ---------------------------------------------------------------
    // 5'. Sinkhorn 的迭代在 token-in-lane 布局里做
    //
    // 进入时 g_ 已完成行最大值、Exp、首次行归一化与 eps（token-major，与原来相同）。这里用 32 位的
    // NCHW-conv 转置指令（scatter_vnchwconv_b32）把 g_ 转成 GT：32 B 行 (i, s, j) = 8i + 4s + j，行内第 t 个
    // lane 是 g[token 8s + t][i][j]（16 个 token 一组，s 是组内半组）。于是行和（对 j）与列和（对 i）都是
    // 跨行的 lane-wise 加法，每次迭代 10 条指令、repeat 数只与组数有关。原来 token-major 布局里行和要用
    // WholeReduceSum，每个行块一个 repeat（4 x rCur 个），是 Sinkhorn 在行数多时的主要开销。
    // 转置指令的语义（实测）：16 个源行各取 8 个 float（32 B），输出 16 行各 8 个 float，输出行 2c + s 的内容是
    // [源行 8s + k][c]（k = 0..7）。转入时源行是 token 的行块 (t, i)（4 拍，i = 0..3），c 是值下标 j；
    // 转出时源行 4i + j' 是 GT 的行 (i, s0, j')，c 是 token 在半组内的序号，所以输出行 2c 是该 token
    // (i = 0, 1) 的 8 个值、2c + 1 是 (i = 2, 3) 的 8 个值，直接落成紧凑的 [token][16 float]（每 token 64 B），
    // WriteOutputs 从这里写 combOut。
    // 数值：行和 (x2 + x3) + (x0 + x1) 与 WholeReduceSum 的结果逐位相同，列和 (g0 + g1) + (g2 + g3) 与原来的
    // 窗口加法逐位相同，eps 都在求和之后单独加：四个输出逐位不变（a3_compare REPORT §10.31）。
    // 暂存区在 y32_（YPass 之前空闲，YPass 的第一条 Mul 会整体改写），UB 模型不变；TiledFits 保证放得下。
    // 按 32 B 行（ns = 组数，每行 8 个 lane）：GT 32 x ns，RS 32 x ns，Tb 32 x ns，CS 8 x ns，CS4 32 x ns，
    // OUT 32 x ns，共 168 x ns 行（ns = 1 时 1344 个 float）。转入的 32 个无效输出行落到 RS 区（第一次
    // 行归一化之前空闲；整组模式下每拍 8 行、4 拍互不重叠），转出的无效行（至多 2 x (16 x ns - rCur) 行）
    // 落到 Tb 区（循环结束后空闲）。
    // ---------------------------------------------------------------
    __aicore__ inline void BuildTiledLists(uint32_t rCur)
    {
        const uint32_t ns = CeilDiv(rCur, 16U);
        LocalTensor<float> GT = y32_[0];
        LocalTensor<float> out = y32_[8U * 136U * ns];
        // 无效输出行落到循环前后都空闲的暂存区（RS 在第一次行归一化前、Tb 在循环结束后空闲），不另占空间
        LocalTensor<float> junkIn = y32_[8U * 32U * ns];
        LocalTensor<float> junkOut = y32_[8U * 64U * ns];
        for (uint32_t k = 0U; k < ns; ++k) {
            // 转入：16 个源行 = (token 16k + t, 行块 i = 0)，第 r 拍是同一 token 的行块 i = r。
            // 输出行 2j + s（j = 源 lane 即值下标，s = token 半组）落到 GT 的行 8i + 4s + j；
            // 源 lane 4..7 是无用值，输出行 8..15 指到无效区（每拍 8 行，互不重叠）。
            for (uint32_t t = 0U; t < 16U; ++t) {
                const uint32_t tok = 16U * k + t;
                trInSrc_[k][t] = (__ubuf__ float*) g_[(tok < rCur ? tok : 0U) * HC_MULT * FLOAT_C0_SIZE].GetPhyAddr();
            }
            for (uint32_t j = 0U; j < HC_MULT; ++j) {
                trInDst_[k][2U * j] = (__ubuf__ float*) GT[(32U * k + j) * FLOAT_C0_SIZE].GetPhyAddr();
                trInDst_[k][2U * j + 1U] = (__ubuf__ float*) GT[(32U * k + 4U + j) * FLOAT_C0_SIZE].GetPhyAddr();
            }
            for (uint32_t m = 0U; m < 8U; ++m) {
                trInDst_[k][8U + m] = (__ubuf__ float*) junkIn[(8U * m) * FLOAT_C0_SIZE].GetPhyAddr();
            }
            // 转出（每个 token 半组一次调用）：源行 4i + j' 是 GT 的行 (i, s0, j') = 8i + 4s0 + j'；
            // 输出行 2c = [源行 0..7][token c] = (i = 0, 1) 的 8 个值，2c + 1 = (i = 2, 3) 的 8 个值，
            // 依次是紧凑行 out[token 16k + 8s0 + c] 的前后 32 B。超出本批行数的 token 落到无效区。
            for (uint32_t h = 0U; h < 2U; ++h) {
                for (uint32_t i = 0U; i < HC_MULT; ++i) {
                    for (uint32_t j = 0U; j < HC_MULT; ++j) {
                        trOutSrc_[k][h][i * HC_MULT + j] =
                            (__ubuf__ float*) GT[(32U * k + 8U * i + 4U * h + j) * FLOAT_C0_SIZE].GetPhyAddr();
                    }
                }
                for (uint32_t c = 0U; c < 8U; ++c) {
                    const uint32_t tok = 16U * k + 8U * h + c;
                    if (tok < rCur) {
                        trOutDst_[k][h][2U * c] = (__ubuf__ float*) out[tok * 16U].GetPhyAddr();
                        trOutDst_[k][h][2U * c + 1U] = (__ubuf__ float*) out[tok * 16U + 8U].GetPhyAddr();
                    } else {
                        trOutDst_[k][h][2U * c] =
                            (__ubuf__ float*) junkOut[((2U * k + h) * 16U + 2U * c) * FLOAT_C0_SIZE].GetPhyAddr();
                        trOutDst_[k][h][2U * c + 1U] =
                            (__ubuf__ float*) junkOut[((2U * k + h) * 16U + 2U * c + 1U) * FLOAT_C0_SIZE].GetPhyAddr();
                    }
                }
            }
        }
        tiledRows_ = rCur;
    }

    // 行归一化（整组）：q = 2i + s（每组 8 个），GT 行 4q + j
    __aicore__ inline void RowNormalizeT(LocalTensor<float>& GT, LocalTensor<float>& RS, LocalTensor<float>& Tb,
        uint32_t repQ)
    {
        const uint64_t m8 = 8U;
        const uint64_t m32 = 32U;
        const uint8_t rep = static_cast<uint8_t>(repQ);
        Add(Tb, GT, GT[8], m8, rep, BinaryRepeatParams{1U, 1U, 1U, 4U, 4U, 4U});
        Add(RS, GT[16], GT[24], m8, rep, BinaryRepeatParams{1U, 1U, 1U, 4U, 4U, 4U});
        Add(RS, RS, Tb, m8, rep, BinaryRepeatParams{1U, 1U, 1U, 4U, 4U, 4U});
        Adds(RS, RS, tiling_->hcEps, m8, rep, UnaryRepeatParams{1U, 1U, 4U, 4U});
        // 每 q 的 4 行（j = 0..3，共 32 个 lane）除以 RS 的第 q 行（块内步长 0：4 个块读同一行）
        Div(GT, GT, RS, m32, rep, BinaryRepeatParams{1U, 1U, 0U, 4U, 4U, 4U});
    }

    // 行归一化（只用前半组，批行数不超过 8 时）：q = i，GT 行 8i + j
    __aicore__ inline void RowNormalizeH(LocalTensor<float>& GT, LocalTensor<float>& RS, LocalTensor<float>& Tb)
    {
        const uint64_t m8 = 8U;
        const uint64_t m32 = 32U;
        const BinaryRepeatParams st{1U, 1U, 1U, 8U, 8U, 8U};
        Add(Tb, GT, GT[8], m8, 4U, st);
        Add(RS, GT[16], GT[24], m8, 4U, st);
        Add(RS, RS, Tb, m8, 4U, st);
        Adds(RS, RS, tiling_->hcEps, m8, 4U, UnaryRepeatParams{1U, 1U, 8U, 8U});
        Div(GT, GT, RS, m32, 4U, BinaryRepeatParams{1U, 1U, 0U, 8U, 8U, 8U});
    }

    // 列归一化（整组）：p = 4s + j（每组 8 行），GT 行 8i + p；CS4 的行 8i + p 直接是「(g0 + g1) + (g2 + g3)」
    __aicore__ inline void ColNormalizeT(LocalTensor<float>& GT, LocalTensor<float>& CS, LocalTensor<float>& Tb,
        LocalTensor<float>& CS4, uint32_t ns)
    {
        const uint64_t m64 = 64U;
        const uint64_t m32 = 32U;
        const uint8_t repS = static_cast<uint8_t>(ns);
        Add(CS, GT, GT[64], m64, repS, BinaryRepeatParams{1U, 1U, 1U, 8U, 32U, 32U});
        Add(Tb, GT[128], GT[192], m64, repS, BinaryRepeatParams{1U, 1U, 1U, 8U, 32U, 32U});
        // 两组部分和相加，并写到 CS4 的 4 个 i 位置（每组一次调用，4 拍）
        for (uint32_t k = 0U; k < ns; ++k) {
            Add(CS4[256U * k], CS[64U * k], Tb[64U * k], m64, 4U, BinaryRepeatParams{1U, 1U, 1U, 8U, 0U, 0U});
        }
        Adds(CS4, CS4, tiling_->hcEps, m64, static_cast<uint8_t>(4U * ns), UnaryRepeatParams{1U, 1U, 8U, 8U});
        Div(GT, GT, CS4, m32, static_cast<uint8_t>(8U * ns), BinaryRepeatParams{1U, 1U, 1U, 4U, 4U, 4U});
    }

    // 列归一化（只用前半组）：p = j（4 行），GT 行 8i + j；CS4 的行 8i + j 是全部 4 个 i 的和
    __aicore__ inline void ColNormalizeH(LocalTensor<float>& GT, LocalTensor<float>& CS, LocalTensor<float>& Tb,
        LocalTensor<float>& CS4)
    {
        const uint64_t m32 = 32U;
        Add(CS, GT, GT[64], m32, 2U, BinaryRepeatParams{1U, 1U, 1U, 4U, 16U, 16U});
        Add(Tb, GT[128], GT[192], m32, 1U, BinaryRepeatParams{1U, 1U, 1U, 4U, 16U, 16U});
        Add(CS4, CS, Tb, m32, 4U, BinaryRepeatParams{1U, 1U, 1U, 8U, 0U, 0U});
        Adds(CS4, CS4, tiling_->hcEps, m32, 4U, UnaryRepeatParams{1U, 1U, 8U, 8U});
        Div(GT, GT, CS4, m32, 4U, BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 8U});
    }

    __aicore__ inline void SinkhornTiled(uint32_t rCur, int64_t iters)
    {
        if (tiledRows_ != rCur) {
            BuildTiledLists(rCur);
        }
        const uint32_t ns = CeilDiv(rCur, 16U);
        const bool half = rCur <= 8U; // 只有一个半组有数据
        LocalTensor<float> GT = y32_[0];
        LocalTensor<float> RS = y32_[8U * 32U * ns];
        LocalTensor<float> Tb = y32_[8U * 64U * ns];
        LocalTensor<float> CS = y32_[8U * 96U * ns];
        LocalTensor<float> CS4 = y32_[8U * 104U * ns];
        TransDataTo5HDParams pIn;
        pIn.repeatTimes = 4U;
        pIn.dstRepStride = 8U;
        pIn.srcRepStride = 1U;
        for (uint32_t k = 0U; k < ns; ++k) {
            TransDataTo5HDImpl<float>(trInDst_[k], trInSrc_[k], pIn);
        }
        if (half) {
            ColNormalizeH(GT, CS, Tb, CS4);
            for (int64_t it = 1; it < iters; ++it) {
                RowNormalizeH(GT, RS, Tb);
                ColNormalizeH(GT, CS, Tb, CS4);
            }
        } else {
            ColNormalizeT(GT, CS, Tb, CS4, ns);
            for (int64_t it = 1; it < iters; ++it) {
                RowNormalizeT(GT, RS, Tb, 8U * ns);
                ColNormalizeT(GT, CS, Tb, CS4, ns);
            }
        }
        TransDataTo5HDParams pOut;
        pOut.repeatTimes = 1U;
        pOut.dstRepStride = 0U;
        pOut.srcRepStride = 0U;
        for (uint32_t k = 0U; k < ns; ++k) {
            for (uint32_t h = 0U; h < 2U; ++h) {
                if (16U * k + 8U * h < rCur) {
                    TransDataTo5HDImpl<float>(trOutDst_[k][h], trOutSrc_[k][h], pOut);
                }
            }
        }
        tiledOut_ = y32_[8U * 136U * ns]; // 紧凑的 [token][16 float]
        tiled_ = true;
    }

    // ---------------------------------------------------------------
    // 6. postOut / combOut 写出
    // ---------------------------------------------------------------
    __aicore__ inline void WriteOutputs(uint32_t tStart, uint32_t rCur, bool isLastBatch)
    {
        MegaSyncNow<HardEvent::V_MTE3>(EV_V_MTE3);
        DataCopyPad(postOutGm_[static_cast<int64_t>(tStart) * HC_MULT], po_,
            DataCopyExtParams{static_cast<uint16_t>(rCur), HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});
        const bool fromTiled = tiled_;
        if (fromTiled) {
            // token-in-lane Sinkhorn：结果在紧凑的 [token][16 float] 缓冲里（每行 64 B）。这块缓冲在 y32_ 里，
            // 而随后的 YPass 第一条指令就整体改写 y32_：最后一批也必须等这次搬出读完（见函数末尾）。
            DataCopyPad(combOutGm_[static_cast<int64_t>(tStart) * HC_MULT * HC_MULT], tiledOut_,
                DataCopyExtParams{static_cast<uint16_t>(rCur),
                    HC_MULT * HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});
            tiled_ = false;
        } else {
            DataCopyPad(combOutGm_[static_cast<int64_t>(tStart) * HC_MULT * HC_MULT], g_,
                DataCopyExtParams{static_cast<uint16_t>(HC_MULT * rCur),
                    HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});
        }
        // MTE3_V 的 Set+Wait 已保证两次出搬完成；下一 batch 的 MTE2 写 u_/v_/g_ 在其后
        // 发射即可，无需再补 MTE3_MTE2（P7 去掉冗余同步）。
        // 本批是最后一批时，之后没有任何 V 计算会覆盖 po_/g_，无需在此等待 MTE3 完成；
        // 内核退出由硬件排空 MTE3（标准写回模式）。combOut 取自 y32_（token-in-lane Sinkhorn）时除外：
        // 紧接着的 YPass 会整体改写 y32_。
        if ((!isLastBatch) || fromTiled) {
            MegaSyncNow<HardEvent::MTE3_V>(EV_MTE3_V);
        }
    }

    // ---------------------------------------------------------------
    // 7. y[t,d] = sum_i pre[t,i] * h[t,i,d]
    //
    // UB->GM 的 UB 侧步进 = RoundUp32(blockLen) + srcStride，故 srcStride 必须取
    // df_*sizeof(T) - RoundUp32(dLen*sizeof(T))（dLen = df_ 时为 0）。
    // P2（仅快路）：① 一个 dc 分块的 4 路 hc 行改为 4 次异步搬入 + 一次等齐，
    //   把每 dc 的阻塞式 DMA 同步从 4 组（V_MTE2/MTE2_V 各 4 次）降到 1 组；
    // ② y 出搬改双缓冲（yOut 奇偶两份 + 独立事件号），不再在每次出搬前等待上一次完成。
    // ---------------------------------------------------------------
    // y 的单个 64 列切片累加（i=0 直接写入 y32，i>0 用 MulAddDst 单次舍入累加）
    //
    // P3：i>0 由「Mul(h*pre) → Add(y+=temp)」两条（两次舍入 + 中间 V 屏障）改为一条
    // MulAddDst（一次舍入）。每 4 行切片的向量指令数由 7 条降到 4 条，且不再改写 h32_
    // （原实现把 h32_ 当临时缓冲，迫使每条 Mul/Add 之间插 PipeBarrier 防 WAR）。
    // 数值差异：y 的 FP32 累加少一次舍入（≤1 ulp），CAST_RINT 到 BF16 后绝大多数元素
    // 位级不变；由 3.1 ST 全量与边界 float64 golden 复核。
    __aicore__ inline void AccumYSlice(uint32_t off, uint32_t cnt, uint32_t i, uint32_t rCur,
        uint32_t srcRepY, uint32_t srcRepH)
    {
        if (i == 0U) {
            Mul(y32_[off], h32_[off], bPre_[static_cast<int64_t>(i) * FLOAT_C0_SIZE], static_cast<uint64_t>(cnt),
                static_cast<uint8_t>(rCur),
                BinaryRepeatParams{1U, 1U, 0U, static_cast<uint8_t>(srcRepY),
                    static_cast<uint8_t>(srcRepH), 8U});
        } else {
            MulAddDst(y32_[off], h32_[off], bPre_[static_cast<int64_t>(i) * FLOAT_C0_SIZE],
                static_cast<uint64_t>(cnt), static_cast<uint8_t>(rCur),
                BinaryRepeatParams{1U, 1U, 0U, static_cast<uint8_t>(srcRepY),
                    static_cast<uint8_t>(srcRepH), 8U});
        }
    }

    // P35：第 rr 行、第 i 路在整个列块上的累加——一条指令带 dLen/64 个 repeat（每个 repeat 8 个 32 B 块）。
    // AccumYSlice 是每个 64 列切片一条指令、带 rCur 个 repeat；行数少而列块宽时（K-split 形状 R=2~8、
    // Df=512~1024）每条指令的固定开销占大头，改为每行一条。寻址与逐切片版本逐元素相同：
    // y 的行距 df、h 的行距 inPitch、bPre 的行距 HC_MULT*2 个块。
    __aicore__ inline void AccumYRow(uint32_t rr, uint32_t slices, uint32_t i, uint32_t inPitch)
    {
        LocalTensor<float> yRow = y32_[static_cast<int64_t>(rr) * df_];
        LocalTensor<float> hRow = h32_[static_cast<int64_t>(rr) * inPitch];
        LocalTensor<float> bp = bPre_[static_cast<int64_t>(rr) * HC_MULT * FLOAT_C0_SIZE * 2U + i * FLOAT_C0_SIZE];
        const uint8_t repU8 = static_cast<uint8_t>(slices);
        if (i == 0U) {
            Mul(yRow, hRow, bp, static_cast<uint64_t>(64U), repU8, BinaryRepeatParams{1U, 1U, 0U, 8U, 8U, 0U});
        } else {
            MulAddDst(yRow, hRow, bp, static_cast<uint64_t>(64U), repU8,
                BinaryRepeatParams{1U, 1U, 0U, 8U, 8U, 0U});
        }
    }

    // y 行写出（UB->GM）
    // ⚠ UB->GM 的批量搬运在 blockLen < 32 B（行内不足一个 block）时不可靠：实测只有首个 row
    //   落到 GM，其余 row 被丢弃（L1_367/L1_417：d=33/65 且 s>=49 时 y 的最后一个 d 元素
    //   从第 2 行起为脏值）。此时退回逐行搬运（迭代一已验证路径）。
    __aicore__ inline void WriteYRows(uint32_t tStart, uint32_t rCur, uint32_t dLo, uint32_t dLen,
        uint32_t dLenBytes, LocalTensor<T> yOutP)
    {
        const uint32_t d = tiling_->d;
        if (dLenBytes >= BLOCK_BYTES) {
            // 注（更正上游“按字节解释”的结论，A3/DAV_2201 实测）：UB->GM 的 srcStride 单位是 32 B block，
            // 即与官方文档一致；UB 侧相邻行的起点 = RoundUp32(blockLen) + srcStride * 32 B。原实现把
            // df_*sizeof(T) - RoundUp32(dLenBytes) 这个**字节**差值直接传入，硬件按 block 解释。
            // 此前的边界用例无法区分两种单位：d=1536（尾块 512 元素、gap=1024 B）时 1024 B 恰为 32 个
            // block，rCur=1 时又根本不用到步长。实测 d=1000/Df=512（尾块 488 元素、gap=32 B）时
            // y_out[1,512+j] == y_out[1,496+j]（第 2 行的源地址偏了 32*32 B = 1024 B，先读到 yOut_ 行尾
            // 的 16 个陈旧元素，随后越界），d=2600 时越界读 UB 触发 aicore exception。按 block 传后行距
            // 恒为 df_*sizeof(T)；dLen == df_（步长 0）、rCur == 1、gap == 1024 B 三种情形与原实现等价。
            DataCopyPad(yGm_[static_cast<int64_t>(tStart) * d + static_cast<int64_t>(dLo)], yOutP,
                DataCopyExtParams{static_cast<uint16_t>(rCur), dLenBytes,
                    static_cast<uint32_t>(df_ * sizeof(T) - RoundUp32Of(dLenBytes)) / BLOCK_BYTES,
                    (d - dLen) * static_cast<uint32_t>(sizeof(T)), 0U});
        } else {
            for (uint32_t rr = 0U; rr < rCur; ++rr) {
                DataCopyPad(yGm_[static_cast<int64_t>(tStart + rr) * d + static_cast<int64_t>(dLo)],
                    yOutP[rr * df_], DataCopyExtParams{1U, dLenBytes, 0U, 0U, 0U});
            }
        }
    }

    // P7：把 dc=0 的 4 路 h 搬入提前到 Sinkhorn 之前发射（hIn_ 仅 YPass 使用，与 Sinkhorn 的
    // 缓冲无交集），Sinkhorn 的依赖链用于掩盖这组 MTE2 的延迟；YPass 内 dc=0 只做一次等齐。
    __aicore__ inline void PrefetchYRows(uint32_t tStart, uint32_t rCur, bool isFirstBatch)
    {
        const uint32_t d = tiling_->d;
        const uint32_t dLen = MinU(df_, d);
        const uint32_t inPitch = RoundUp16(dLen);
        // 首批时 hIn_ 在本 kernel 内尚无 V 读者，跳过 V_MTE2 的 WAR 同步。
        if (!isFirstBatch) {
            MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
        }
        for (uint32_t i = 0U; i < HC_MULT; ++i) {
            CopyHRows(tStart, rCur, i, 0U, dLen, i * rCur * inPitch);
            SetFlag<HardEvent::MTE2_V>(PlaneEvent(i)); // P25：各平面单独置信用，YPass 逐平面等齐
        }
    }

    // P25
    __aicore__ inline static int32_t PlaneEvent(uint32_t i)
    {
        return (i == 0U) ? EV_MTE2_V_PLANE0 : ((i == 1U) ? EV_MTE2_V_PLANE1 :
            ((i == 2U) ? EV_MTE2_V_PLANE2 : EV_MTE2_V_PLANE3));
    }

    __aicore__ inline void YPass(uint32_t tStart, uint32_t rCur, bool yPrefetched, bool isFirstBatch)
    {
        const uint32_t d = tiling_->d;
        const uint32_t srcRepY = df_ / FLOAT_C0_SIZE;
        const uint32_t dcNum = tiling_->dChunkLoop;
        for (uint32_t dc = 0U; dc < dcNum; ++dc) {
            const uint32_t dLo = dc * df_;
            const uint32_t dLen = MinU(df_, d - dLo);
            const uint32_t inPitch = RoundUp16(dLen);
            const uint32_t srcRepH = inPitch / FLOAT_C0_SIZE;
            // P35：列块是 64 的整数倍、且切片数多于行数时，累加改成每行一条指令（见 AccumYRow）；
            // 行数不少于切片数的形状指令条数不会变少，保持逐切片发射。
            const bool rowMajor = ((dLen % 64U) == 0U) && ((dLen / 64U) > rCur);
            const uint32_t dLenBytes = dLen * static_cast<uint32_t>(sizeof(T));
            if (fastH_) {
                // hIn 内 4 段紧凑区 [i][t][inPitch]（P2）；dc=0 的 4 路搬入已由 PrefetchYRows 提前发出（P7）。
                // P25：下一 dc 分块的各平面搬入提前到「本分块该平面 Cast 之后」发射（hIn_ 第 i 平面自此空闲），
                // MTE2 延迟被后续平面的 Cast/累加覆盖；dc=0 的搬入已由 PrefetchYRows 发出。
                const uint32_t nextDLen = (dc + 1U < dcNum) ? MinU(df_, d - (dc + 1U) * df_) : 0U;
                const uint32_t nextPitch = RoundUp16(nextDLen);
                if ((dc == 0U) && (!yPrefetched)) {
                    // 快路下调用方恒为已预取；保留原路径以防被其它调用点复用
                    MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
                    for (uint32_t i = 0U; i < HC_MULT; ++i) {
                        CopyHRows(tStart, rCur, i, dLo, dLen, i * rCur * inPitch);
                        SetFlag<HardEvent::MTE2_V>(PlaneEvent(i));
                    }
                }
                for (uint32_t i = 0U; i < HC_MULT; ++i) {
                    WaitFlag<HardEvent::MTE2_V>(PlaneEvent(i));
                    Cast(h32_, hIn_[static_cast<int64_t>(i * rCur * inPitch)], RoundMode::CAST_NONE,
                        static_cast<int32_t>(rCur * inPitch));
                    if (nextDLen > 0U) {
                        MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
                        CopyHRows(tStart, rCur, i, dLo + df_, nextDLen, i * rCur * nextPitch);
                        SetFlag<HardEvent::MTE2_V>(PlaneEvent(i));
                    }
                    if (rowMajor) {
                        for (uint32_t rr = 0U; rr < rCur; ++rr) {
                            AccumYRow(rr, dLen / 64U, i, inPitch);
                        }
                    } else {
                        for (uint32_t off = 0U; off < dLen; off += 64U) {
                            AccumYSlice(off, MinU(64U, dLen - off), i, rCur, srcRepY, srcRepH);
                        }
                    }
                }
            } else {
                for (uint32_t i = 0U; i < HC_MULT; ++i) {
                    MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
                    CopyHRows(tStart, rCur, i, dLo, dLen);
                    MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
                    Cast(h32_, hIn_, RoundMode::CAST_NONE, static_cast<int32_t>(rCur * inPitch));
                    for (uint32_t off = 0U; off < dLen; off += 64U) {
                        AccumYSlice(off, MinU(64U, dLen - off), i, rCur, srcRepY, srcRepH);
                    }
                }
            }
            // y 出搬：单缓冲逐 dc 阻塞（两条路径一致）。双缓冲需多占 2 B/(R*Df) 的 UB，
            // 实测会把 mid 的 Df 从 512 压到 256，出搬块长减半的损失大于省下的等待，故不采用。
            // 首批 dc=0 时 yOut_ 尚无 MTE3 读者（上一批次的读已在上一批结束前完成），
            // 跳过这次 MTE3_V 的 WAR 同步；其余情况保持。
            if (!(isFirstBatch && (dc == 0U))) {
                MegaSyncNow<HardEvent::MTE3_V>(EV_MTE3_V);
            }
            Cast(yOut_, y32_, RoundMode::CAST_RINT, static_cast<int32_t>(rCur * df_));
            MegaSyncNow<HardEvent::V_MTE3>(EV_V_MTE3);
            WriteYRows(tStart, rCur, dLo, dLen, dLenBytes, yOut_);
        }
    }

    __aicore__ inline uint32_t RoundUp32Of(uint32_t value)
    {
        return CeilAlignU(value, BLOCK_BYTES);
    }

    const MegaMhcTilingData* tiling_ = nullptr;
    uint32_t r_ = 1U;
    uint32_t df_ = ROW_ALIGN;
    uint32_t k_ = 0U;
    bool fastH_ = false; // T 为 16 bit（BF16 快路）：hIn 按 4 路 hc 行合并缓冲
    bool preAicDone_ = false; // P7：本批 sq/rstd 已在 AIC 信用等待前完成
    uint32_t mixPitch_ = MIX_HC_ALIGN; // P23：wsMix 行 pitch（float），来自 tiling->mixHcAlign
    uint32_t mixStride_ = 0U;
    float scaleU_ = 0.0F;
    float scaleV_ = 0.0F;
    float scaleG_ = 0.0F;

    GlobalTensor<T> hGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> postOutGm_;
    GlobalTensor<float> combOutGm_;
    GlobalTensor<float> mixGm_;
    GlobalTensor<float> gramGm_; // P0: 本 AIV 配对 AIC 的 Gram ring
    bool gramMode_ = false;
    uint32_t gramSlot_ = 0U; // P0: 本批消费的 ring 槽号
    GlobalTensor<float> sqGm_; // 快路每 token 平方和（wsSquareSum 段，紧凑布局）

    TBuf<TPosition::VECCALC> hInBuf_;
    TBuf<TPosition::VECCALC> h32Buf_;
    TBuf<TPosition::VECCALC> y32Buf_;
    TBuf<TPosition::VECCALC> yOutBuf_;
    TBuf<TPosition::VECCALC> sPartBuf_;
    TBuf<TPosition::VECCALC> sRedBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;
    TBuf<TPosition::VECCALC> uBuf_;
    TBuf<TPosition::VECCALC> vBuf_;
    TBuf<TPosition::VECCALC> gBuf_;
    TBuf<TPosition::VECCALC> uvStgBuf_;
    TBuf<TPosition::VECCALC> vStgBuf_;
    TBuf<TPosition::VECCALC> gStgBuf_;
    TBuf<TPosition::VECCALC> preBuf_;
    TBuf<TPosition::VECCALC> poBuf_;
    TBuf<TPosition::VECCALC> bPreBuf_;
    TBuf<TPosition::VECCALC> colBuf_;
    TBuf<TPosition::VECCALC> scalBuf_;
    TBuf<TPosition::VECCALC> b4rBuf_;
    TBuf<TPosition::VECCALC> onesBuf_;
    TBuf<TPosition::VECCALC> hcScaleBuf_;
    TBuf<TPosition::VECCALC> betaCBuf_;
    TBuf<TPosition::VECCALC> gramRowsBuf_; // P0: 对角抽取 scratch

    LocalTensor<T> hIn_;
    LocalTensor<float> h32_;
    LocalTensor<float> y32_;
    LocalTensor<T> yOut_;
    LocalTensor<float> sPart_;
    LocalTensor<float> sRed_;
    LocalTensor<float> rstd_;
    LocalTensor<float> u_;
    LocalTensor<float> v_;
    LocalTensor<float> g_;
    LocalTensor<float> uvStg_;
    LocalTensor<float> vStg_;
    LocalTensor<float> gStg_;
    LocalTensor<float> pre_;
    LocalTensor<float> po_;
    LocalTensor<float> bPre_;
    LocalTensor<float> col_;
    LocalTensor<float> scal_;
    LocalTensor<float> b4r_;
    LocalTensor<float> ones_;
    LocalTensor<float> hcScale_;
    LocalTensor<float> gramRows_; // P0: 对角抽取 scratch
    LocalTensor<float> betaU_;
    LocalTensor<float> betaV_;
    LocalTensor<float> betaC_;
    // P18：K-split 归并的暂存 [kb][t][48 float] = 每 token 6 个 32 B 块（u、v、g 的 4 行）。
    // mixK_ > 1：使用批量版归并，暂存复用 hIn_（不另分配）；mixK_ == 0：该形状放不下，退回 MergeMix。
    static constexpr uint32_t kTiledMinRows = 2U; // token-in-lane Sinkhorn 的最小批行数
    static constexpr uint32_t MIX_STG_ROW_FLOATS = 6U * FLOAT_C0_SIZE;
    static constexpr uint32_t MIX_STG_ROW_BLOCKS = MIX_STG_ROW_FLOATS / FLOAT_C0_SIZE; // 6：行距（32 B block）
    uint32_t mixK_ = 0U;
    // token-in-lane Sinkhorn 的转置地址表（UB 指针；按批行数建一次，行数变化时重建）
    __ubuf__ float* trInSrc_[2][16];
    __ubuf__ float* trInDst_[2][16];
    __ubuf__ float* trOutSrc_[2][2][16];
    __ubuf__ float* trOutDst_[2][2][16];
    uint32_t tiledRows_ = 0U;
    bool tiled_ = false; // 本批的 Sinkhorn 走了 token-in-lane 路径
    LocalTensor<float> tiledOut_;

public:
    // token-in-lane Sinkhorn 的暂存区（见 SinkhornTiled）要放进 y32_（r x Df 个 float，8 个一行）：
    // ns 组共 168 x ns 行。
    __aicore__ inline bool TiledFits(uint32_t rCur) const
    {
        const uint32_t ns = CeilDiv(rCur, 16U);
        return (rCur <= 32U) && ((r_ * df_) >= (168U * ns) * FLOAT_C0_SIZE);
    }

private:
    LocalTensor<float> mixStg_;
};

} // namespace MegaMhc

#endif // __MEGA_MHC_HC_PRE_VECTOR_H__
