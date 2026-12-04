/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* MixedQuantFlashMla host tiling translation unit.
 * Parser, checkers, arch35 implementation and public tiling entry are kept
 * together to match the operator's single host compilation unit.
 */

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
 * \file qfmla_tiling_info_parser.cpp
 * \brief MixedQuantFlashMla tiling info parser 实现
 */

#include <map>
#include <string>

// ---- inlined from log/log.h ----
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: CANN-Open-Software-License-2.0
 *
 * flashinfer op_package codegen does not add CANN include/op_common to the
 * host preprocessor path; forward to the canonical CANN log header.
 */
#include "op_common/log/log.h"
// ---- inlined from log/error_code.h ----
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: CANN-Open-Software-License-2.0
 *
 * Forward to the canonical CANN error-code header (see log/log.h shim).
 */
#include "op_common/log/error_code.h"
// ---- inlined from err/ops_err.h ----
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: CANN-Open-Software-License-2.0
 *
 * Forward to the attention-common ops error shim (codegen include path only
 * covers op_kernel/op_host, not ../common/include).
 */
#include "../../common/include/err/ops_err.h"
// ---- inlined from qfmla_tiling_info_parser.h ----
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
 * \file qfmla_tiling_info_parser.h
 * \brief MixedQuantFlashMla tiling info parser
 */


#include <map>
#include <string>
#include "tiling/tiling_api.h"

// ---- inlined from qfmla_tiling_info.h ----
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
 * \file qfmla_tiling_info.h
 * \brief MixedQuantFlashMla tiling info 结构定义
 */

#ifndef QFMLA_TILING_INFO_H
#define QFMLA_TILING_INFO_H

#include <string>
#include "tiling/tiling_api.h"
#include "../../common/op_host/fia_tiling_base.h"

namespace optiling {
namespace mixed_quant_flash_mla {

// MLA 约束常量
constexpr int64_t QFMLA_HEAD_DIM_QK = 576; // nope 512 + rope 64
constexpr int64_t QFMLA_HEAD_DIM_V = 512;
constexpr int64_t QFMLA_KV_N = 1;
constexpr int64_t QFMLA_MASK_MODE_NO_MASK = 0;
constexpr int64_t QFMLA_MASK_MODE_CAUSAL = 3;

// A16C4 (quant_mode=2) COMBINE_C4 行布局常量（字节口径, k_cache 为 UINT8 字节载体）
// 行布局: [ckv FP4 打包 256B | krope BF16 128B | E8M0 scale 16B] = 400B/token
constexpr int64_t QFMLA_COMBINE_C4_DTILE = 400;        // 行字节宽度
constexpr int64_t QFMLA_COMBINE_C4_KROPE_OFFSET = 256; // krope 段行内字节偏移
constexpr int64_t QFMLA_COMBINE_C4_SCALE_OFFSET = 384; // E8M0 scale 段行内字节偏移
constexpr int64_t QFMLA_MXFP4_BLOCK_SIZE = 32;         // 沿 head_dim 量化分组大小

// 输入layout（q）
enum class QfmlaLayout : int64_t {
    TND = 2,
};

// 输出layout（attn_out）
enum class QfmlaOutLayout : int64_t {
    TND = 2,
};

// KV cache layout
enum class QfmlaKvLayout : int64_t {
    PA_COMBINE_C4 = 3, // A16C4: UINT8 字节载体, (Bn, Bs, 1, 400), 行内 [ckv_fp4|krope_bf16|e8m0]
};

// MLA量化模式
enum class QfmlaQuantMode : int64_t {
    MLA_A16C4_MXFP4_PERBLOCK32 = 2, // Q BF16 + KV COMBINE_C4(MXFP4 per-block32 沿 head_dim), softmax FP32, P BF16
};

struct QfmlaTensorInfo {
    const gert::Tensor* tensor = nullptr;
    const gert::CompileTimeTensorDesc* desc = nullptr;
    const gert::StorageShape* shape = nullptr;
};

struct QfmlaParaInfo {
    // 必选输入
    QfmlaTensorInfo query;
    QfmlaTensorInfo kCache;
    QfmlaTensorInfo qDescale;
    QfmlaTensorInfo kDescale;
    QfmlaTensorInfo blockTable;
    QfmlaTensorInfo cacheSeqlens;
    // 可选输入
    QfmlaTensorInfo cuSeqlensQ; // cu_seq: Q累积序列长度(B+1), layout_q为TND时必传
    QfmlaTensorInfo sequsedQ;   // seq_used: 每batch实际使用的Q长度(B)
    QfmlaTensorInfo attnMask;
    QfmlaTensorInfo metadata;
    // 输出
    QfmlaTensorInfo attnOut;
    QfmlaTensorInfo softmaxLse;
    // 属性
    const int64_t* quantMode = nullptr;
    const float* softmaxScale = nullptr;
    const int64_t* maskMode = nullptr;
    const int64_t* maxSeqlenQ = nullptr;
    const int64_t* maxSeqlenKv = nullptr;
    const int64_t* headDimV = nullptr;
    const char* layoutQ = nullptr;
    const char* layoutKv = nullptr;
    const char* layoutOut = nullptr;
    const bool* returnSoftmaxLse = nullptr;
};

struct QfmlaTilingInfo : public TilingInfo {
    const char* opName = nullptr;
    QfmlaParaInfo opParamInfo; // 输入/输出tensor与属性原始信息

    // 轴信息
    int64_t bSize = 0;
    int64_t n1Size = 0; // Q_N
    int64_t n2Size = 1; // KV_N, MLA固定为1
    int64_t gSize = 1;
    int64_t s1Size = 0;
    int64_t s2Size = 0;
    int64_t headDimQk = 576;
    int64_t headDimV = 512;
    int64_t qTSize = 0; // Q_T, layout_q为TND时有效
    int64_t t2Size = 0; // KV total

    // SeqLengths（act_seq分裂：cu_seq与seq_used）
    bool cuSeqLenQFlag = false; // cu_seqlens_q 已传入
    bool seqUsedQFlag = false;  // seqused_q 已传入
    int64_t maxSeqQ = -1;
    int64_t maxSeqKv = -1;

    // Paged Attention
    int64_t blockSize = 0;
    int64_t maxBlockNumPerBatch = 0;
    int64_t totalBlockNum = 0;
    int64_t kvDtile = 0; // PA_COMBINE_C4 行字节宽度(400), 其余布局为0

    // Device core counts used to validate the metadata row capacity.
    uint32_t aicNum = 0;
    uint32_t aivNum = 0;

    // Mask
    int64_t maskMode = 0;
    bool attnMaskFlag = false;
    int64_t attenMaskS1Size = 0;
    int64_t attenMaskS2Size = 0;

    // Quant
    QfmlaQuantMode quantMode = QfmlaQuantMode::MLA_A16C4_MXFP4_PERBLOCK32;
    float softmaxScale = -1.0f;

    // Layout
    QfmlaLayout layoutQ = QfmlaLayout::TND;
    QfmlaOutLayout layoutOut = QfmlaOutLayout::TND;
    QfmlaKvLayout layoutKv = QfmlaKvLayout::PA_COMBINE_C4;

    // Strides (for non-contiguous k_cache check)
    const gert::Stride* keyStrides = nullptr;
    bool hasStride = false;

    // SoftmaxLse
    bool returnSoftmaxLse = false;

    // Metadata
    bool metadataFlag = false;

    // 空tensor
    bool emptyTensorFlag = false;

    // dtype
    ge::DataType qType = ge::DT_BF16;
    ge::DataType kvType = ge::DT_UINT8;
    ge::DataType outType = ge::DT_BF16;
};

} // namespace mixed_quant_flash_mla
} // namespace optiling

#endif // QFMLA_TILING_INFO_H

namespace optiling {
namespace mixed_quant_flash_mla {

// 输入索引
constexpr size_t QUERY_INDEX = 0;
constexpr size_t K_CACHE_INDEX = 1;
constexpr size_t Q_DESCALE_INDEX = 2;
constexpr size_t K_DESCALE_INDEX = 3;
constexpr size_t BLOCK_TABLE_INDEX = 4;
constexpr size_t CACHE_SEQLENS_INDEX = 5;
constexpr size_t CU_SEQLENS_Q_INDEX = 6;
constexpr size_t SEQUSED_Q_INDEX = 7;
constexpr size_t ATTN_MASK_INDEX = 8;
constexpr size_t METADATA_INDEX = 9;

// 输出索引
constexpr size_t ATTN_OUT_INDEX = 0;
constexpr size_t SOFTMAX_LSE_INDEX = 1;

// 属性索引
constexpr size_t ATTR_QUANT_MODE_INDEX = 0;
constexpr size_t ATTR_SOFTMAX_SCALE_INDEX = 1;
constexpr size_t ATTR_MASK_MODE_INDEX = 2;
constexpr size_t ATTR_MAX_SEQLEN_Q_INDEX = 3;
constexpr size_t ATTR_MAX_SEQLEN_KV_INDEX = 4;
constexpr size_t ATTR_HEAD_DIM_V_INDEX = 5;
constexpr size_t ATTR_LAYOUT_Q_INDEX = 6;
constexpr size_t ATTR_LAYOUT_KV_INDEX = 7;
constexpr size_t ATTR_LAYOUT_OUT_INDEX = 8;
constexpr size_t ATTR_RETURN_SOFTMAX_LSE_INDEX = 9;

// 参数名
constexpr const char* QUERY_NAME = "q";
constexpr const char* K_CACHE_NAME = "k_cache";
constexpr const char* Q_DESCALE_NAME = "q_descale";
constexpr const char* K_DESCALE_NAME = "k_descale";
constexpr const char* BLOCK_TABLE_NAME = "block_table";
constexpr const char* CACHE_SEQLENS_NAME = "cache_seqlens";
constexpr const char* CU_SEQLENS_Q_NAME = "cu_seqlens_q";
constexpr const char* SEQUSED_Q_NAME = "seqused_q";
constexpr const char* ATTN_MASK_NAME = "attn_mask";
constexpr const char* METADATA_NAME = "metadata";
constexpr const char* ATTN_OUT_NAME = "attn_out";
constexpr const char* SOFTMAX_LSE_NAME = "softmax_lse";

class QfmlaInfoParser {
public:
    explicit QfmlaInfoParser(const gert::TilingContext* context)
        : context_(context)
    {}
    ~QfmlaInfoParser() = default;

    ge::graphStatus Parse(QfmlaTilingInfo& qfmlaInfo);

private:
    ge::graphStatus GetOpName();
    ge::graphStatus GetNpuInfo();
    ge::graphStatus GetOpParaInfo();
    ge::graphStatus GetEmptyTensorFlag();
    ge::graphStatus CheckRequiredParaExistence() const;
    ge::graphStatus GetInAndOutLayout();
    ge::graphStatus GetQuantMode();
    ge::graphStatus ParseAxisInfo();
    ge::graphStatus ParseFeatureInfo();
    void GenerateInfo(QfmlaTilingInfo& qfmlaInfo);

    // 轴解析
    ge::graphStatus GetQShapeInfo();       // bSize/n1Size/s1Size/qTSize/headDimQk
    ge::graphStatus GetKvCacheShapeInfo(); // blockSize/blockNum/n2Size校验
    ge::graphStatus GetS2Size();

    const gert::TilingContext* context_ = nullptr;
    const char* opName_ = nullptr;
    QfmlaParaInfo opParamInfo_;

    uint32_t aicNum_ = 0;
    uint32_t aivNum_ = 0;
    // NPU
    NpuArch npuArch_ = NpuArch::DAV_3510;

    // 轴
    int64_t bSize_ = 0;
    int64_t n1Size_ = 0;
    int64_t n2Size_ = 1;
    int64_t gSize_ = 1;
    int64_t s1Size_ = 0;
    int64_t s2Size_ = 0;
    int64_t headDimQk_ = 576;
    int64_t headDimV_ = 512;
    int64_t qTSize_ = 0;
    int64_t t2Size_ = 0;

    // PA
    int64_t blockSize_ = 0;
    int64_t blockNum_ = 0;
    int64_t maxBlockNumPerBatch_ = 0;
    int64_t kvDtile_ = 0; // PA_COMBINE_C4 行字节宽度

    // seq
    bool cuSeqLenQFlag_ = false;
    bool seqUsedQFlag_ = false;
    int64_t maxSeqQ_ = -1;
    int64_t maxSeqKv_ = -1;

    // mask
    int64_t maskMode_ = 0;
    bool attnMaskFlag_ = false;
    int64_t attenMaskS1Size_ = 0;
    int64_t attenMaskS2Size_ = 0;

    // quant
    QfmlaQuantMode quantMode_ = QfmlaQuantMode::MLA_A16C4_MXFP4_PERBLOCK32;
    float softmaxScale_ = -1.0f;

    // layout
    QfmlaLayout layoutQ_ = QfmlaLayout::TND;
    QfmlaOutLayout layoutOut_ = QfmlaOutLayout::TND;
    QfmlaKvLayout layoutKv_ = QfmlaKvLayout::PA_COMBINE_C4;

    // strides (for non-contiguous k_cache check)
    const gert::Stride* keyStrides_ = nullptr;
    bool hasStride_ = false;

    // 特性
    bool returnSoftmaxLse_ = false;
    bool metadataFlag_ = false;
    bool emptyTensorFlag_ = false;

    // dtype
    ge::DataType qType_ = ge::DT_BF16;
    ge::DataType kvType_ = ge::DT_UINT8;
    ge::DataType outType_ = ge::DT_BF16;
};

} // namespace mixed_quant_flash_mla
} // namespace optiling

using std::map;
using std::string;
using namespace ge;
using namespace Ops::Base;

namespace optiling {
namespace mixed_quant_flash_mla {

static const std::map<std::string, QfmlaLayout> QFMLA_LAYOUT_Q_MAP = {
    {"TND", QfmlaLayout::TND},
};

static const std::map<std::string, QfmlaOutLayout> QFMLA_LAYOUT_OUT_MAP = {
    {"TND", QfmlaOutLayout::TND},
};

static const std::map<std::string, QfmlaKvLayout> QFMLA_LAYOUT_KV_MAP = {
    {"PA_COMBINE_C4", QfmlaKvLayout::PA_COMBINE_C4},
};

ge::graphStatus QfmlaInfoParser::GetOpName()
{
    if (context_->GetNodeName() == nullptr) {
        OP_LOGE("MixedQuantFlashMla", "opName got from TilingContext is nullptr");
        return ge::GRAPH_FAILED;
    }
    opName_ = context_->GetNodeName();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaInfoParser::GetNpuInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(opName_, "GetPlatformInfo is nullptr."), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    aivNum_ = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(aicNum_ == 0 || aivNum_ == 0, OP_LOGE(opName_, "num of core obtained is 0."), return ge::GRAPH_FAILED);
    npuArch_ = ascendcPlatform.GetCurNpuArch();
    if (npuArch_ != NpuArch::DAV_3510) {
        OP_LOGE(opName_, "NpuArch[%d] is not support.", static_cast<int32_t>(npuArch_));
        return GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaInfoParser::CheckRequiredParaExistence() const
{
    auto checkTensor = [this](const QfmlaTensorInfo& t, const char* name) -> bool {
        if (t.shape == nullptr) {
            OP_LOGE_WITH_INVALID_INPUT(opName_, (std::string("Shape of ") + name).c_str());
            return false;
        }
        if (t.desc == nullptr) {
            OP_LOGE_WITH_INVALID_INPUT(opName_, (std::string("Desc of ") + name).c_str());
            return false;
        }
        return true;
    };
    if (!checkTensor(opParamInfo_.query, QUERY_NAME) || !checkTensor(opParamInfo_.kCache, K_CACHE_NAME) ||
        !checkTensor(opParamInfo_.blockTable, BLOCK_TABLE_NAME) ||
        !checkTensor(opParamInfo_.cacheSeqlens, CACHE_SEQLENS_NAME) ||
        !checkTensor(opParamInfo_.attnOut, ATTN_OUT_NAME)) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(opParamInfo_.quantMode == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, "quant_mode"),
                return ge::GRAPH_FAILED);
    // A16C4: q_descale/k_descale 不允许传入(scale 内联于 COMBINE 行), 由 QuantChecker 校验必须为空。
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaInfoParser::GetEmptyTensorFlag()
{
    auto checkEmptyTensor = [this](const gert::StorageShape* shape, const std::string& name) -> bool {
        if (shape == nullptr) {
            return false;
        }
        for (size_t i = 0; i < shape->GetStorageShape().GetDimNum(); i++) {
            if (shape->GetStorageShape().GetDim(i) == 0) {
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, ToString(shape->GetStorageShape()).c_str(), name.c_str(),
                                                      ("Tensor " + name + " has empty dimension at axis " +
                                                       std::to_string(i) + ", size is 0, which is not supported")
                                                          .c_str());
                return true;
            }
        }
        return false;
    };
    if (checkEmptyTensor(opParamInfo_.query.shape, QUERY_NAME) ||
        checkEmptyTensor(opParamInfo_.kCache.shape, K_CACHE_NAME) ||
        checkEmptyTensor(opParamInfo_.qDescale.shape, Q_DESCALE_NAME) ||
        checkEmptyTensor(opParamInfo_.kDescale.shape, K_DESCALE_NAME) ||
        checkEmptyTensor(opParamInfo_.blockTable.shape, BLOCK_TABLE_NAME) ||
        checkEmptyTensor(opParamInfo_.cacheSeqlens.shape, CACHE_SEQLENS_NAME) ||
        checkEmptyTensor(opParamInfo_.attnOut.shape, ATTN_OUT_NAME)) {
        emptyTensorFlag_ = true;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaInfoParser::GetOpParaInfo()
{
    auto fillTensorInfo = [this](QfmlaTensorInfo& t, size_t idx, bool optional) {
        if (optional) {
            t.tensor = context_->GetOptionalInputTensor(idx);
            t.desc = context_->GetOptionalInputDesc(idx);
            t.shape = context_->GetOptionalInputShape(idx);
        } else {
            t.tensor = context_->GetInputTensor(idx);
            t.desc = context_->GetInputDesc(idx);
            t.shape = context_->GetInputShape(idx);
        }
    };

    fillTensorInfo(opParamInfo_.query, QUERY_INDEX, false);
    fillTensorInfo(opParamInfo_.kCache, K_CACHE_INDEX, false);
    fillTensorInfo(opParamInfo_.qDescale, Q_DESCALE_INDEX, false);
    fillTensorInfo(opParamInfo_.kDescale, K_DESCALE_INDEX, false);
    fillTensorInfo(opParamInfo_.blockTable, BLOCK_TABLE_INDEX, false);
    fillTensorInfo(opParamInfo_.cacheSeqlens, CACHE_SEQLENS_INDEX, false);
    fillTensorInfo(opParamInfo_.cuSeqlensQ, CU_SEQLENS_Q_INDEX, true);
    fillTensorInfo(opParamInfo_.sequsedQ, SEQUSED_Q_INDEX, true);
    fillTensorInfo(opParamInfo_.attnMask, ATTN_MASK_INDEX, true);
    fillTensorInfo(opParamInfo_.metadata, METADATA_INDEX, true);

    // k_cache为view输入时提取stride, 用于非连续Tensor校验与kernel侧offset计算
    if (context_->InputIsView(K_CACHE_INDEX)) {
        keyStrides_ = context_->GetInputStride(K_CACHE_INDEX);
        hasStride_ = keyStrides_ != nullptr;
    }

    opParamInfo_.attnOut.desc = context_->GetOutputDesc(ATTN_OUT_INDEX);
    opParamInfo_.attnOut.shape = context_->GetOutputShape(ATTN_OUT_INDEX);
    opParamInfo_.softmaxLse.desc = context_->GetOutputDesc(SOFTMAX_LSE_INDEX);
    opParamInfo_.softmaxLse.shape = context_->GetOutputShape(SOFTMAX_LSE_INDEX);

    auto attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(opName_, "attrs got from ge is nullptr"), return ge::GRAPH_FAILED);
    opParamInfo_.quantMode = attrs->GetAttrPointer<int64_t>(ATTR_QUANT_MODE_INDEX);
    opParamInfo_.softmaxScale = attrs->GetAttrPointer<float>(ATTR_SOFTMAX_SCALE_INDEX);
    opParamInfo_.maskMode = attrs->GetAttrPointer<int64_t>(ATTR_MASK_MODE_INDEX);
    opParamInfo_.maxSeqlenQ = attrs->GetAttrPointer<int64_t>(ATTR_MAX_SEQLEN_Q_INDEX);
    opParamInfo_.maxSeqlenKv = attrs->GetAttrPointer<int64_t>(ATTR_MAX_SEQLEN_KV_INDEX);
    opParamInfo_.headDimV = attrs->GetAttrPointer<int64_t>(ATTR_HEAD_DIM_V_INDEX);
    opParamInfo_.layoutQ = attrs->GetStr(ATTR_LAYOUT_Q_INDEX);
    opParamInfo_.layoutKv = attrs->GetStr(ATTR_LAYOUT_KV_INDEX);
    opParamInfo_.layoutOut = attrs->GetStr(ATTR_LAYOUT_OUT_INDEX);
    opParamInfo_.returnSoftmaxLse = attrs->GetAttrPointer<bool>(ATTR_RETURN_SOFTMAX_LSE_INDEX);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaInfoParser::GetInAndOutLayout()
{
    OP_CHECK_IF(opParamInfo_.layoutQ == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, "layout_q"),
                return ge::GRAPH_FAILED);
    auto itQ = QFMLA_LAYOUT_Q_MAP.find(opParamInfo_.layoutQ);
    if (itQ == QFMLA_LAYOUT_Q_MAP.end()) {
        string reason = "layout_q: " + string(opParamInfo_.layoutQ) + " is not supported.";
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "layout_q", opParamInfo_.layoutQ, reason.c_str());
        return ge::GRAPH_FAILED;
    }
    layoutQ_ = itQ->second;

    OP_CHECK_IF(opParamInfo_.layoutKv == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, "layout_kv"),
                return ge::GRAPH_FAILED);
    auto itKv = QFMLA_LAYOUT_KV_MAP.find(opParamInfo_.layoutKv);
    if (itKv == QFMLA_LAYOUT_KV_MAP.end()) {
        string reason = "layout_kv: " + string(opParamInfo_.layoutKv) +
                        " is not supported, only PA_COMBINE_C4 is supported.";
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "layout_kv", opParamInfo_.layoutKv, reason.c_str());
        return ge::GRAPH_FAILED;
    }
    layoutKv_ = itKv->second;

    OP_CHECK_IF(opParamInfo_.layoutOut == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, "layout_out"),
                return ge::GRAPH_FAILED);
    auto itOut = QFMLA_LAYOUT_OUT_MAP.find(opParamInfo_.layoutOut);
    if (itOut == QFMLA_LAYOUT_OUT_MAP.end()) {
        string reason = "layout_out: " + string(opParamInfo_.layoutOut) + " is not supported.";
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "layout_out", opParamInfo_.layoutOut, reason.c_str());
        return ge::GRAPH_FAILED;
    }
    layoutOut_ = itOut->second;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaInfoParser::GetQuantMode()
{
    OP_CHECK_IF(opParamInfo_.quantMode == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName_, "quant_mode"),
                return ge::GRAPH_FAILED);
    int64_t quantModeVal = *opParamInfo_.quantMode;
    if (quantModeVal != static_cast<int64_t>(QfmlaQuantMode::MLA_A16C4_MXFP4_PERBLOCK32)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName_, "quant_mode", std::to_string(quantModeVal).c_str(),
            "quant_mode must be 2 (MLA_A16C4_MXFP4_PERBLOCK32: Q BF16, KV MXFP4 per-block32 along head_dim)");
        return ge::GRAPH_FAILED;
    }
    quantMode_ = static_cast<QfmlaQuantMode>(quantModeVal);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaInfoParser::GetQShapeInfo()
{
    const auto& qShape = opParamInfo_.query.shape->GetStorageShape();
    if (qShape.GetDimNum() != 3) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName_, QUERY_NAME,
                                                 (std::to_string(qShape.GetDimNum()) + "D").c_str(),
                                                 "The shape dim of q must be 3D when layout_q is TND");
        return ge::GRAPH_FAILED;
    }
    qTSize_ = qShape.GetDim(0);
    n1Size_ = qShape.GetDim(1);
    headDimQk_ = qShape.GetDim(2);
    OP_CHECK_IF(opParamInfo_.cuSeqlensQ.tensor == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, CU_SEQLENS_Q_NAME, "provided",
                                                      "When layout_q is TND, cu_seqlens_q must be provided"),
                return ge::GRAPH_FAILED);
    // Use required cache_seqlens as B so an invalid cu_seqlens_q shape reaches its own checker.
    bSize_ = opParamInfo_.cacheSeqlens.tensor->GetShapeSize();
    s1Size_ = (opParamInfo_.maxSeqlenQ != nullptr && *opParamInfo_.maxSeqlenQ > 0) ? *opParamInfo_.maxSeqlenQ : -1;
    gSize_ = 1;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaInfoParser::GetKvCacheShapeInfo()
{
    const auto& kvShape = opParamInfo_.kCache.shape->GetStorageShape();
    size_t kvDimNum = kvShape.GetDimNum();
    // PA_COMBINE_C4: (blockNum, blockSize, KV_N, Dtile=400字节), UINT8 字节载体
    if (kvDimNum != 4) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            opName_, K_CACHE_NAME, (std::to_string(kvDimNum) + "D").c_str(),
            "The shape dim of k_cache must be 4D when layout_kv is PA_COMBINE_C4");
        return ge::GRAPH_FAILED;
    }
    blockNum_ = kvShape.GetDim(0);
    blockSize_ = kvShape.GetDim(1);
    n2Size_ = kvShape.GetDim(2);
    kvDtile_ = kvShape.GetDim(3);
    t2Size_ = blockNum_ * blockSize_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaInfoParser::GetS2Size()
{
    const gert::Tensor* blockTable = opParamInfo_.blockTable.tensor;
    OP_CHECK_IF(blockTable == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, BLOCK_TABLE_NAME, "provided",
                                                      "block_table must be provided in paged attention scenario"),
                return ge::GRAPH_FAILED);
    if (blockTable->GetStorageShape().GetDimNum() != 2) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            opName_, BLOCK_TABLE_NAME, (std::to_string(blockTable->GetStorageShape().GetDimNum()) + "D").c_str(),
            "The shape dim of block_table must be 2D (B, maxBlockNumPerBatch)");
        return ge::GRAPH_FAILED;
    }
    maxBlockNumPerBatch_ = blockTable->GetStorageShape().GetDim(1);
    s2Size_ = maxBlockNumPerBatch_ * blockSize_;
    maxSeqKv_ = (opParamInfo_.maxSeqlenKv != nullptr) ? *opParamInfo_.maxSeqlenKv : -1;
    if (maxSeqKv_ > 0 && maxSeqKv_ < s2Size_) {
        s2Size_ = maxSeqKv_;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaInfoParser::ParseAxisInfo()
{
    if (GetQShapeInfo() != ge::GRAPH_SUCCESS || GetKvCacheShapeInfo() != ge::GRAPH_SUCCESS ||
        GetS2Size() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // 仅在属性真正缺失时使用默认值。显式传入 0/负数必须保留给 checker 抦截。
    headDimV_ = (opParamInfo_.headDimV != nullptr) ? *opParamInfo_.headDimV : 512;

    maxSeqQ_ = (opParamInfo_.maxSeqlenQ != nullptr) ? *opParamInfo_.maxSeqlenQ : -1;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaInfoParser::ParseFeatureInfo()
{
    maskMode_ = (opParamInfo_.maskMode == nullptr) ? 0 : *opParamInfo_.maskMode;
    attnMaskFlag_ = (opParamInfo_.attnMask.tensor != nullptr);
    if (attnMaskFlag_) {
        const auto& maskShape = opParamInfo_.attnMask.shape->GetStorageShape();
        if (maskShape.GetDimNum() == 2) {
            attenMaskS1Size_ = maskShape.GetDim(0);
            attenMaskS2Size_ = maskShape.GetDim(1);
        }
    }

    cuSeqLenQFlag_ = (opParamInfo_.cuSeqlensQ.tensor != nullptr);
    seqUsedQFlag_ = (opParamInfo_.sequsedQ.tensor != nullptr);

    returnSoftmaxLse_ = (opParamInfo_.returnSoftmaxLse == nullptr) ? false : *opParamInfo_.returnSoftmaxLse;
    softmaxScale_ = (opParamInfo_.softmaxScale == nullptr) ? -1.0f : *opParamInfo_.softmaxScale;
    metadataFlag_ = (opParamInfo_.metadata.tensor != nullptr);
    return ge::GRAPH_SUCCESS;
}

void QfmlaInfoParser::GenerateInfo(QfmlaTilingInfo& qfmlaInfo)
{
    qfmlaInfo.opName = opName_;
    qfmlaInfo.opParamInfo = opParamInfo_;
    qfmlaInfo.aicNum = aicNum_;
    qfmlaInfo.aivNum = aivNum_;

    qfmlaInfo.bSize = bSize_;
    qfmlaInfo.n1Size = n1Size_;
    qfmlaInfo.n2Size = n2Size_;
    qfmlaInfo.gSize = gSize_;
    qfmlaInfo.s1Size = s1Size_;
    qfmlaInfo.s2Size = s2Size_;
    qfmlaInfo.headDimQk = headDimQk_;
    qfmlaInfo.headDimV = headDimV_;
    qfmlaInfo.qTSize = qTSize_;
    qfmlaInfo.t2Size = t2Size_;

    qfmlaInfo.cuSeqLenQFlag = cuSeqLenQFlag_;
    qfmlaInfo.seqUsedQFlag = seqUsedQFlag_;
    qfmlaInfo.maxSeqQ = maxSeqQ_;
    qfmlaInfo.maxSeqKv = maxSeqKv_;

    qfmlaInfo.blockSize = blockSize_;
    qfmlaInfo.maxBlockNumPerBatch = maxBlockNumPerBatch_;
    qfmlaInfo.totalBlockNum = blockNum_;
    qfmlaInfo.kvDtile = kvDtile_;

    qfmlaInfo.maskMode = maskMode_;
    qfmlaInfo.attnMaskFlag = attnMaskFlag_;
    qfmlaInfo.attenMaskS1Size = attenMaskS1Size_;
    qfmlaInfo.attenMaskS2Size = attenMaskS2Size_;

    qfmlaInfo.quantMode = quantMode_;
    qfmlaInfo.softmaxScale = softmaxScale_;

    qfmlaInfo.layoutQ = layoutQ_;
    qfmlaInfo.layoutOut = layoutOut_;
    qfmlaInfo.layoutKv = layoutKv_;

    qfmlaInfo.keyStrides = keyStrides_;
    qfmlaInfo.hasStride = hasStride_;

    qfmlaInfo.returnSoftmaxLse = returnSoftmaxLse_;
    qfmlaInfo.metadataFlag = metadataFlag_;
    qfmlaInfo.emptyTensorFlag = emptyTensorFlag_;

    qfmlaInfo.qType = qType_;
    qfmlaInfo.kvType = kvType_;
    qfmlaInfo.outType = outType_;
}

ge::graphStatus QfmlaInfoParser::Parse(QfmlaTilingInfo& qfmlaInfo)
{
    if (context_ == nullptr) {
        OP_LOGE("MixedQuantFlashMla", "tiling context is nullptr!");
        return ge::GRAPH_FAILED;
    }
    if (GetOpName() != ge::GRAPH_SUCCESS || GetNpuInfo() != ge::GRAPH_SUCCESS || GetOpParaInfo() != ge::GRAPH_SUCCESS ||
        CheckRequiredParaExistence() != ge::GRAPH_SUCCESS || GetEmptyTensorFlag() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (emptyTensorFlag_) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, "input tensor", "",
                                              "Empty tensor (containing a dimension of size 0) is not supported");
        return ge::GRAPH_FAILED;
    }
    if (GetInAndOutLayout() != ge::GRAPH_SUCCESS || GetQuantMode() != ge::GRAPH_SUCCESS ||
        ParseAxisInfo() != ge::GRAPH_SUCCESS || ParseFeatureInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    qType_ = opParamInfo_.query.desc->GetDataType();
    kvType_ = opParamInfo_.kCache.desc->GetDataType();
    outType_ = opParamInfo_.attnOut.desc->GetDataType();

    GenerateInfo(qfmlaInfo);
    return ge::GRAPH_SUCCESS;
}

} // namespace mixed_quant_flash_mla
} // namespace optiling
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
 * \file qfmla_base_checker.cpp
 * \brief Base checker implementation for mixed_quant_flash_mla parameters
 */


// ---- inlined from checkers/qfmla_base_checker.h ----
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
 * \file qfmla_base_checker.h
 * \brief Base checker class for mixed_quant_flash_mla parameters
 */

#ifndef QFMLA_BASE_CHECKER_H
#define QFMLA_BASE_CHECKER_H

#include <algorithm>
#include <vector>
#include <set>
#include <string>
#include "tiling/tiling_api.h"

namespace optiling {
namespace mixed_quant_flash_mla {

class QfmlaBaseChecker {
public:
    QfmlaBaseChecker() = default;
    virtual ~QfmlaBaseChecker() = default;

    virtual ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
    {
        (void)qfmlaInfo;
        return ge::GRAPH_SUCCESS;
    }
    virtual ge::graphStatus CheckParaExistence(const QfmlaTilingInfo& qfmlaInfo)
    {
        (void)qfmlaInfo;
        return ge::GRAPH_SUCCESS;
    }
    virtual ge::graphStatus CheckFeature(const QfmlaTilingInfo& qfmlaInfo)
    {
        (void)qfmlaInfo;
        return ge::GRAPH_SUCCESS;
    }
    virtual ge::graphStatus CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo)
    {
        (void)qfmlaInfo;
        return ge::GRAPH_SUCCESS;
    }

    // 校验 tensor 是否连续：根据 shape 从最后一维向前累乘推算期望 stride，与实际 stride 比对。
    // 返回 GRAPH_SUCCESS 表示连续；GRAPH_FAILED 表示不连续，index 输出第一个不连续维度的下标。
    ge::graphStatus CheckTensorContiguous(const gert::Shape& inputShape, const gert::Stride* strides,
                                          int32_t& index) const;

    ge::graphStatus CheckFormatSupport(const gert::CompileTimeTensorDesc* desc, const char* name) const;

    template <typename T>
    ge::graphStatus CheckValueSupport(const T value, const std::vector<T>& expectValList) const
    {
        if (std::find(expectValList.begin(), expectValList.end(), value) == expectValList.end()) {
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }
};

} // namespace mixed_quant_flash_mla
} // namespace optiling
#endif // QFMLA_BASE_CHECKER_H
#include <graph/utils/type_utils.h>

namespace optiling {
namespace mixed_quant_flash_mla {

ge::graphStatus QfmlaBaseChecker::CheckTensorContiguous(const gert::Shape& inputShape, const gert::Stride* strides,
                                                        int32_t& index) const
{
    if (strides == nullptr || strides->GetDimNum() == 0) {
        return ge::GRAPH_SUCCESS;
    }
    const int32_t tensorDimNum = static_cast<int32_t>(inputShape.GetDimNum());
    if (tensorDimNum == 0 || tensorDimNum == 1) {
        return ge::GRAPH_SUCCESS;
    }
    uint64_t preStride = 1;
    for (index = tensorDimNum - 1; index >= 0; index--) {
        if (inputShape.GetDim(index) == 1) {
            continue;
        }
        if (preStride != strides->GetStride(index)) {
            return ge::GRAPH_FAILED;
        }
        preStride *= inputShape.GetDim(index);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaBaseChecker::CheckFormatSupport(const gert::CompileTimeTensorDesc* desc, const char* name) const
{
    if (desc != nullptr) {
        auto format = desc->GetOriginFormat();
        OP_CHECK_IF(format != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT("MixedQuantFlashMla", name,
                                               ge::TypeUtils::FormatToSerialString(format).c_str(), "ND"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace mixed_quant_flash_mla
} // namespace optiling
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
 * \file qfmla_checker.cpp
 * \brief QfmlaChecker implementation using Composite Pattern
 */


// ---- inlined from checkers/qfmla_checker.h ----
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
 * \file qfmla_checker.h
 * \brief QfmlaChecker using Composite Pattern - manages all checkers uniformly
 */

#ifndef QFMLA_CHECKER_H
#define QFMLA_CHECKER_H

#include <memory>
#include <vector>
#include <functional>
#include "tiling/tiling_api.h"


// ---- inlined from checkers/qfmla_common_checker.h ----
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
 * \file qfmla_common_checker.h
 * \brief Common checker for layout, dtype, shape, axis parameters ( 公共参数组)
 */

#ifndef QFMLA_COMMON_CHECKER_H
#define QFMLA_COMMON_CHECKER_H


namespace optiling {
namespace mixed_quant_flash_mla {

class CommonChecker : public QfmlaBaseChecker {
public:
    CommonChecker() = default;
    ~CommonChecker() override = default;

    ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckParaExistence(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckFeature(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo) override;

private:
    // --- SinglePara: layout 校验 ---
    ge::graphStatus CheckSingleParaLayout(const QfmlaTilingInfo& qfmlaInfo);
    // --- SinglePara: dtype 校验 ---
    ge::graphStatus CheckSingleParaDtype(const QfmlaTilingInfo& qfmlaInfo);
    // --- SinglePara: shape dim 校验 ---
    ge::graphStatus CheckSingleParaShapeDim(const QfmlaTilingInfo& qfmlaInfo);
    // --- SinglePara: softmax_scale 校验 ---
    ge::graphStatus CheckSingleParaSoftmaxScale(const QfmlaTilingInfo& qfmlaInfo);

    // --- Feature: 轴校验 (head_dim_qk, head_dim_v, KV_N, Q_N, S, B, Q_T) ---
    ge::graphStatus CheckAxis(const QfmlaTilingInfo& qfmlaInfo);
    // --- Feature: q shape 维度值校验 ---
    ge::graphStatus CheckQueryShape(const QfmlaTilingInfo& qfmlaInfo);
    // --- Feature: attn_out shape 维度值校验 ---
    ge::graphStatus CheckAttnOutShape(const QfmlaTilingInfo& qfmlaInfo);
};

} // namespace mixed_quant_flash_mla
} // namespace optiling
#endif // QFMLA_COMMON_CHECKER_H

// ---- inlined from checkers/qfmla_quant_checker.h ----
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
 * \file qfmla_quant_checker.h
 * \brief Checker for quant_mode, q_descale, k_descale ( 全量化参数组)
 */

#ifndef QFMLA_QUANT_CHECKER_H
#define QFMLA_QUANT_CHECKER_H


namespace optiling {
namespace mixed_quant_flash_mla {

class QuantChecker : public QfmlaBaseChecker {
public:
    QuantChecker() = default;
    ~QuantChecker() override = default;

    ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckParaExistence(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckFeature(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo) override;

private:
    // --- SinglePara ---
    ge::graphStatus CheckSingleParaQuantMode(const QfmlaTilingInfo& qfmlaInfo);
};

} // namespace mixed_quant_flash_mla
} // namespace optiling
#endif // QFMLA_QUANT_CHECKER_H

// ---- inlined from checkers/qfmla_mask_checker.h ----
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
 * \file qfmla_mask_checker.h
 * \brief Checker for mask_mode, attn_mask ( Mask参数组)
 */

#ifndef QFMLA_MASK_CHECKER_H
#define QFMLA_MASK_CHECKER_H


namespace optiling {
namespace mixed_quant_flash_mla {

class MaskChecker : public QfmlaBaseChecker {
public:
    MaskChecker() = default;
    ~MaskChecker() override = default;

    ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo) override;

private:
    ge::graphStatus CheckSingleParaMaskMode(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckSingleParaAttnMask(const QfmlaTilingInfo& qfmlaInfo);

    // --- MultiPara: mask_mode 与 attn_mask 存在性关系 ---
    ge::graphStatus CheckMaskModeAttnMaskConsistency(const QfmlaTilingInfo& qfmlaInfo);
};

} // namespace mixed_quant_flash_mla
} // namespace optiling
#endif // QFMLA_MASK_CHECKER_H

// ---- inlined from checkers/qfmla_seq_len_checker.h ----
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
 * \file qfmla_seq_len_checker.h
 * \brief Checker for cu_seqlens_q, seqused_q, max_seqlen_q/kv ( SeqLengths参数组)
 */

#ifndef QFMLA_SEQ_LEN_CHECKER_H
#define QFMLA_SEQ_LEN_CHECKER_H


namespace optiling {
namespace mixed_quant_flash_mla {

class SeqLenChecker : public QfmlaBaseChecker {
public:
    SeqLenChecker() = default;
    ~SeqLenChecker() override = default;

    ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckFeature(const QfmlaTilingInfo& qfmlaInfo) override;

private:
    ge::graphStatus CheckSingleParaSequsedQ(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckSingleParaCuSeqlensQ(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckSingleParaMaxSeqlenQ(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckSingleParaMaxSeqlenKv(const QfmlaTilingInfo& qfmlaInfo);

    // --- Feature: cu_seqlens_q 与 layout 关系 ---
    ge::graphStatus CheckCuSeqlensLayoutConsistency(const QfmlaTilingInfo& qfmlaInfo);
    // --- Feature: TND 时 seqused_q 与 max_seqlen_q 至少传1个 ---
    ge::graphStatus CheckSequsedMaxSeqlenAtLeastOne(const QfmlaTilingInfo& qfmlaInfo);
};

} // namespace mixed_quant_flash_mla
} // namespace optiling
#endif // QFMLA_SEQ_LEN_CHECKER_H

// ---- inlined from checkers/qfmla_paged_attention_checker.h ----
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
 * \file qfmla_paged_attention_checker.h
 * \brief Checker for block_table, cache_seqlens, k_cache non-contiguous ( Paged Attention参数组)
 */

#ifndef QFMLA_PAGED_ATTENTION_CHECKER_H
#define QFMLA_PAGED_ATTENTION_CHECKER_H


namespace optiling {
namespace mixed_quant_flash_mla {

class PagedAttentionChecker : public QfmlaBaseChecker {
public:
    PagedAttentionChecker() = default;
    ~PagedAttentionChecker() override = default;

    ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckFeature(const QfmlaTilingInfo& qfmlaInfo) override;

private:
    ge::graphStatus CheckSingleParaBlockTable(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckSingleParaCacheSeqlens(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckBlockSize(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckMaxSeqlenKvCapacity(const QfmlaTilingInfo& qfmlaInfo);
    // --- Feature: k_cache 非连续 Tensor 支持校验 ---
    ge::graphStatus CheckNonContiguousSupport(const QfmlaTilingInfo& qfmlaInfo);
};

} // namespace mixed_quant_flash_mla
} // namespace optiling
#endif // QFMLA_PAGED_ATTENTION_CHECKER_H

// ---- inlined from checkers/qfmla_softmax_lse_checker.h ----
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
 * \file qfmla_softmax_lse_checker.h
 * \brief Checker for return_softmax_lse, softmax_lse ( SoftmaxLSE参数组)
 */

#ifndef QFMLA_SOFTMAX_LSE_CHECKER_H
#define QFMLA_SOFTMAX_LSE_CHECKER_H


namespace optiling {
namespace mixed_quant_flash_mla {

class SoftmaxLSEChecker : public QfmlaBaseChecker {
public:
    SoftmaxLSEChecker() = default;
    ~SoftmaxLSEChecker() override = default;

    ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo) override;
};

} // namespace mixed_quant_flash_mla
} // namespace optiling
#endif // QFMLA_SOFTMAX_LSE_CHECKER_H

// ---- inlined from checkers/qfmla_metadata_checker.h ----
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
 * \file qfmla_metadata_checker.h
 * \brief Checker for metadata parameter ( 公共参数组 - metadata)
 */

#ifndef QFMLA_METADATA_CHECKER_H
#define QFMLA_METADATA_CHECKER_H


namespace optiling {
namespace mixed_quant_flash_mla {

class MetadataChecker : public QfmlaBaseChecker {
public:
    MetadataChecker() = default;
    ~MetadataChecker() = default;

    ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckParaExistence(const QfmlaTilingInfo& qfmlaInfo) override;
};

} // namespace mixed_quant_flash_mla
} // namespace optiling
#endif // QFMLA_METADATA_CHECKER_H

namespace optiling {
namespace mixed_quant_flash_mla {

class QfmlaChecker {
public:
    QfmlaChecker() = default;
    ~QfmlaChecker() = default;

    ge::graphStatus Init(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus Process(const QfmlaTilingInfo& qfmlaInfo);

private:
    using CheckMethod = std::function<ge::graphStatus(QfmlaBaseChecker*, const QfmlaTilingInfo&)>;

    ge::graphStatus RunCheck(const CheckMethod& method, const QfmlaTilingInfo& qfmlaInfo);
    void RegisterCheckers();

    std::vector<std::unique_ptr<QfmlaBaseChecker>> checkers_;
};

} // namespace mixed_quant_flash_mla
} // namespace optiling
#endif // QFMLA_CHECKER_H

namespace optiling {
namespace mixed_quant_flash_mla {

// RegisterCheckers - 注册所有 checker
// 新增 checker 时在此方法中添加: checkers_.push_back(std::unique_ptr<XxxChecker>(new XxxChecker()));
// flashinfer op_package codegen 以 C++11 编译 host 单元, 不使用 std::make_unique。
void QfmlaChecker::RegisterCheckers()
{
    checkers_.push_back(std::unique_ptr<CommonChecker>(new CommonChecker()));
    checkers_.push_back(std::unique_ptr<QuantChecker>(new QuantChecker()));
    checkers_.push_back(std::unique_ptr<MaskChecker>(new MaskChecker()));
    checkers_.push_back(std::unique_ptr<SeqLenChecker>(new SeqLenChecker()));
    checkers_.push_back(std::unique_ptr<PagedAttentionChecker>(new PagedAttentionChecker()));
    checkers_.push_back(std::unique_ptr<SoftmaxLSEChecker>(new SoftmaxLSEChecker()));
    checkers_.push_back(std::unique_ptr<MetadataChecker>(new MetadataChecker()));
}

ge::graphStatus QfmlaChecker::Init(const QfmlaTilingInfo& qfmlaInfo)
{
    (void)qfmlaInfo;
    RegisterCheckers();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaChecker::RunCheck(const CheckMethod& method, const QfmlaTilingInfo& qfmlaInfo)
{
    for (const auto& checker : checkers_) {
        if (ge::GRAPH_SUCCESS != method(checker.get(), qfmlaInfo)) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QfmlaChecker::Process(const QfmlaTilingInfo& qfmlaInfo)
{
    // 按文档参数组校验顺序执行:
    //   1. CheckSinglePara — 每个参数的 dtype/format/shape/dim 单参数校验
    //   2. CheckParaExistence — 必选/可选参数存在性校验
    //   3. CheckFeature — 特性交叉校验 (轴校验, layout关系, 非连续等)
    //   4. CheckMultiPara — 一致性校验 (dtype一致, shape匹配等)
    if (ge::GRAPH_SUCCESS !=
        RunCheck([](QfmlaBaseChecker* c, const QfmlaTilingInfo& info) { return c->CheckSinglePara(info); },
                 qfmlaInfo)) {
        return ge::GRAPH_FAILED;
    }
    if (ge::GRAPH_SUCCESS !=
        RunCheck([](QfmlaBaseChecker* c, const QfmlaTilingInfo& info) { return c->CheckParaExistence(info); },
                 qfmlaInfo)) {
        return ge::GRAPH_FAILED;
    }
    if (ge::GRAPH_SUCCESS !=
        RunCheck([](QfmlaBaseChecker* c, const QfmlaTilingInfo& info) { return c->CheckFeature(info); }, qfmlaInfo)) {
        return ge::GRAPH_FAILED;
    }
    if (ge::GRAPH_SUCCESS !=
        RunCheck([](QfmlaBaseChecker* c, const QfmlaTilingInfo& info) { return c->CheckMultiPara(info); }, qfmlaInfo)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace mixed_quant_flash_mla
} // namespace optiling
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
 * \file qfmla_common_checker.cpp
 * \brief Common checker for layout, dtype, shape, axis parameters ( 公共参数组)
 */

#include <graph/utils/type_utils.h>

namespace optiling {
namespace mixed_quant_flash_mla {

using std::string;
using namespace ge;
using namespace Ops::Base;

// MLA 支持的 Q_N 取值
static const std::vector<int64_t> MLA_SUPPORT_N1 = {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128};

// ============================================================================
// SinglePara — Layout
// ============================================================================

ge::graphStatus CommonChecker::CheckSingleParaLayout(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // layout_q: 当前仅支持 TND（不支持 BSND/BNSD/TND_NTD）
    OP_CHECK_IF(qfmlaInfo.layoutQ != QfmlaLayout::TND,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    opName, "layout_q", "BSND/BNSD/TND_NTD",
                    "Currently only layout_q=TND is supported, BSND/BNSD/TND_NTD are not supported"),
                return ge::GRAPH_FAILED);

    // layout_kv: A16C4 仅 PA_COMBINE_C4
    OP_CHECK_IF(qfmlaInfo.layoutKv != QfmlaKvLayout::PA_COMBINE_C4,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "layout_kv", "invalid",
                                                      "layout_kv must be PA_COMBINE_C4 (A16C4)"),
                return ge::GRAPH_FAILED);

    // 当前 MLA 只支持 TND 输入和 TND 输出。枚举解析与能力校验分层，避免非法字符串与
    // “枚举合法但当前不支持”混成同一类报错。
    OP_CHECK_IF(qfmlaInfo.layoutOut != QfmlaOutLayout::TND,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "layout_out", "BSND/BNSD/NTD",
                                                      "Currently only layout_out=TND is supported"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// SinglePara — Dtype
// ============================================================================

ge::graphStatus CommonChecker::CheckSingleParaDtype(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // A16C4: q 必须 BF16, k_cache 必须 UINT8(COMBINE 字节载体)
    OP_CHECK_IF(qfmlaInfo.qType != ge::DT_BF16,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    opName, "q", ge::TypeUtils::DataTypeToSerialString(qfmlaInfo.qType).c_str(),
                    "In A16C4 scenario, dtype of q must be bfloat16"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(qfmlaInfo.kvType != ge::DT_UINT8,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    opName, K_CACHE_NAME, ge::TypeUtils::DataTypeToSerialString(qfmlaInfo.kvType).c_str(),
                    "In A16C4 scenario, dtype of k_cache must be uint8 "
                    "(COMBINE_C4 byte carrier: ckv_fp4 + krope_bf16 + e8m0 scale)"),
                return ge::GRAPH_FAILED);
    // attn_out: 仅支持 bfloat16
    OP_CHECK_IF(qfmlaInfo.outType != ge::DT_BF16,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName, ATTN_OUT_NAME,
                                                      ge::TypeUtils::DataTypeToSerialString(qfmlaInfo.outType).c_str(),
                                                      "The dtype of attn_out must be bfloat16"),
                return ge::GRAPH_FAILED);
    // format: ND
    if (CheckFormatSupport(qfmlaInfo.opParamInfo.query.desc, QUERY_NAME) != ge::GRAPH_SUCCESS ||
        CheckFormatSupport(qfmlaInfo.opParamInfo.kCache.desc, K_CACHE_NAME) != ge::GRAPH_SUCCESS ||
        CheckFormatSupport(qfmlaInfo.opParamInfo.attnOut.desc, ATTN_OUT_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// SinglePara — ShapeDim
// ============================================================================

ge::graphStatus CommonChecker::CheckSingleParaShapeDim(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // q: layout_q=TND 时 shape dim 必须为 3D
    const auto& qShape = qfmlaInfo.opParamInfo.query.shape->GetStorageShape();
    OP_CHECK_IF(
        qShape.GetDimNum() != 3,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, QUERY_NAME, (std::to_string(qShape.GetDimNum()) + "D").c_str(),
                                                 "The shape dim of q must be 3D when layout_q is TND"),
        return ge::GRAPH_FAILED);

    // k_cache: PA_COMBINE_C4 为 4D
    const auto& kCacheShape = qfmlaInfo.opParamInfo.kCache.shape->GetStorageShape();
    uint32_t kCacheDimNum = kCacheShape.GetDimNum();
    OP_CHECK_IF(kCacheDimNum != 4,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    opName, K_CACHE_NAME, (std::to_string(kCacheDimNum) + "D").c_str(),
                    "The shape dim of k_cache must be 4D when layout_kv is PA_COMBINE_C4"),
                return ge::GRAPH_FAILED);

    // attn_out: layout_q=TND 时为 3D
    const auto& attnOutShape = qfmlaInfo.opParamInfo.attnOut.shape->GetStorageShape();
    OP_CHECK_IF(attnOutShape.GetDimNum() != 3,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, ATTN_OUT_NAME,
                                                         (std::to_string(attnOutShape.GetDimNum()) + "D").c_str(),
                                                         "The shape dim of attn_out must be 3D when layout_q is TND"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// SinglePara — softmax_scale
// ============================================================================

ge::graphStatus CommonChecker::CheckSingleParaSoftmaxScale(const QfmlaTilingInfo& qfmlaInfo)
{
    // softmax_scale 可选传入，未传入时默认 -1.0f (算子内部取 1/sqrt(headdim))
    // 传入时必须 > 0
    OP_CHECK_IF(qfmlaInfo.softmaxScale != -1.0f && qfmlaInfo.softmaxScale <= 0.0f,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(qfmlaInfo.opName, "softmax_scale",
                                                      std::to_string(qfmlaInfo.softmaxScale).c_str(),
                                                      "softmax_scale must be greater than 0 when provided"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CommonChecker::CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckSingleParaLayout(qfmlaInfo) != ge::GRAPH_SUCCESS || CheckSingleParaDtype(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSingleParaShapeDim(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSingleParaSoftmaxScale(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// ParaExistence
// ============================================================================

ge::graphStatus CommonChecker::CheckParaExistence(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // q/k_cache/attn_out 必选参数, desc 和 shape 均不能为空 (parser 已检查，此处补检查)
    OP_CHECK_IF(qfmlaInfo.opParamInfo.query.desc == nullptr || qfmlaInfo.opParamInfo.query.shape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(opName, QUERY_NAME), return ge::GRAPH_FAILED);
    OP_CHECK_IF(qfmlaInfo.opParamInfo.kCache.desc == nullptr || qfmlaInfo.opParamInfo.kCache.shape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(opName, K_CACHE_NAME), return ge::GRAPH_FAILED);
    OP_CHECK_IF(qfmlaInfo.opParamInfo.attnOut.desc == nullptr || qfmlaInfo.opParamInfo.attnOut.shape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(opName, ATTN_OUT_NAME), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Feature — 轴校验
// ============================================================================

ge::graphStatus CommonChecker::CheckAxis(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // head_dim_qk = 576 (nope 512 + rope 64)
    OP_CHECK_IF(qfmlaInfo.headDimQk != QFMLA_HEAD_DIM_QK,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "q", std::to_string(qfmlaInfo.headDimQk).c_str(),
                                                      "In MLA scenario, head_dim_qk must be 576 (nope 512 + rope 64)"),
                return ge::GRAPH_FAILED);
    // head_dim_v = 512
    OP_CHECK_IF(qfmlaInfo.headDimV != QFMLA_HEAD_DIM_V,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "head_dim_v", std::to_string(qfmlaInfo.headDimV).c_str(),
                                                      "In MLA scenario, head_dim_v must be 512"),
                return ge::GRAPH_FAILED);
    // KV_N = 1
    OP_CHECK_IF(qfmlaInfo.n2Size != QFMLA_KV_N,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, K_CACHE_NAME, std::to_string(qfmlaInfo.n2Size).c_str(),
                                                      "In MLA scenario, KV_N of k_cache must be 1"),
                return ge::GRAPH_FAILED);
    // Q_N 取值约束
    if (std::find(MLA_SUPPORT_N1.begin(), MLA_SUPPORT_N1.end(), qfmlaInfo.n1Size) == MLA_SUPPORT_N1.end()) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "q", std::to_string(qfmlaInfo.n1Size).c_str(),
            "In MLA scenario, Q_N must be one of {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128}");
        return ge::GRAPH_FAILED;
    }
    // S1 约束: TND 时 s1Size=-1 表示未传 max_seqlen_q (哨兵值), 跳过范围校验;
    //          传入 max_seqlen_q (s1Size > 0) 时校验 [1, 16]
    OP_CHECK_IF(qfmlaInfo.s1Size != -1 && (qfmlaInfo.s1Size < 1 || qfmlaInfo.s1Size > 16),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    opName, "q", std::to_string(qfmlaInfo.s1Size).c_str(),
                    "In MLA scenario, Q_S must be in range [1, 16] when max_seqlen_q is provided"),
                return ge::GRAPH_FAILED);
    // S2 约束: >= 1
    OP_CHECK_IF(
        qfmlaInfo.s2Size < 1,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, CACHE_SEQLENS_NAME, std::to_string(qfmlaInfo.s2Size).c_str(),
                                              "In MLA scenario, KV seq len must be >= 1"),
        return ge::GRAPH_FAILED);
    // B 约束: >= 1
    OP_CHECK_IF(qfmlaInfo.bSize < 1,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "q", std::to_string(qfmlaInfo.bSize).c_str(),
                                                      "Batch size must be >= 1"),
                return ge::GRAPH_FAILED);
    // Q_T 约束: >= 0
    OP_CHECK_IF(qfmlaInfo.qTSize < 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "q", std::to_string(qfmlaInfo.qTSize).c_str(),
                                                      "Q_T must be >= 0"),
                return ge::GRAPH_FAILED);
    // k_cache 最后一维: COMBINE 行字节宽度=400
    OP_CHECK_IF(qfmlaInfo.kvDtile != QFMLA_COMBINE_C4_DTILE,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    opName, K_CACHE_NAME, std::to_string(qfmlaInfo.kvDtile).c_str(),
                    "When layout_kv is PA_COMBINE_C4, the last axis (row byte width) must be 400 "
                    "(ckv_fp4 256B + krope_bf16 128B + e8m0 scale 16B)"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Feature — q shape 维度值校验
// ============================================================================

ge::graphStatus CommonChecker::CheckQueryShape(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // TND: q shape 应为 (Q_T, Q_N, head_dim_qk=576)
    const auto& qShape = qfmlaInfo.opParamInfo.query.shape->GetStorageShape();
    OP_CHECK_IF(static_cast<int64_t>(qShape.GetDim(0)) != qfmlaInfo.qTSize,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, QUERY_NAME, ToString(qShape).c_str(),
                                                      "The dim0 of q shape must be Q_T"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(static_cast<int64_t>(qShape.GetDim(1)) != qfmlaInfo.n1Size,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, QUERY_NAME, ToString(qShape).c_str(),
                                                      "The dim1 of q shape must be Q_N"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(static_cast<int64_t>(qShape.GetDim(2)) != QFMLA_HEAD_DIM_QK,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, QUERY_NAME, ToString(qShape).c_str(),
                                                      "The dim2 of q shape must be head_dim_qk(576)"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Feature — attn_out shape 维度值校验
// ============================================================================

ge::graphStatus CommonChecker::CheckAttnOutShape(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    const auto& attnOutShape = qfmlaInfo.opParamInfo.attnOut.shape->GetStorageShape();
    OP_CHECK_IF(static_cast<int64_t>(attnOutShape.GetDim(0)) != qfmlaInfo.qTSize ||
                    static_cast<int64_t>(attnOutShape.GetDim(1)) != qfmlaInfo.n1Size ||
                    static_cast<int64_t>(attnOutShape.GetDim(2)) != QFMLA_HEAD_DIM_V,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, ATTN_OUT_NAME, ToString(attnOutShape).c_str(),
                                                      "When layout_out is TND, attn_out shape must be (Q_T, Q_N, 512)"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CommonChecker::CheckFeature(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckAxis(qfmlaInfo) != ge::GRAPH_SUCCESS || CheckQueryShape(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckAttnOutShape(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// MultiPara
// ============================================================================

ge::graphStatus CommonChecker::CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo)
{
    // A16C4: q=BF16 与 k_cache=UINT8 为异构组合, 不适用同 dtype 约束
    (void)qfmlaInfo;
    return ge::GRAPH_SUCCESS;
}

} // namespace mixed_quant_flash_mla
} // namespace optiling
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
 * \file qfmla_mask_checker.cpp
 * \brief Checker for mask_mode, attn_mask ( Mask参数组)
 */

#include <graph/utils/type_utils.h>

namespace optiling {
namespace mixed_quant_flash_mla {

using std::string;
using namespace ge;
using namespace Ops::Base;

// ============================================================================
// SinglePara
// ============================================================================

ge::graphStatus MaskChecker::CheckSingleParaMaskMode(const QfmlaTilingInfo& qfmlaInfo)
{
    // mask_mode: 仅支持 0 (NO_MASK) / 3 (CAUSAL)
    OP_CHECK_IF(
        qfmlaInfo.maskMode != QFMLA_MASK_MODE_NO_MASK && qfmlaInfo.maskMode != QFMLA_MASK_MODE_CAUSAL,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(qfmlaInfo.opName, "mask_mode", std::to_string(qfmlaInfo.maskMode).c_str(),
                                              "mask_mode must be 0 (NO_MASK) or 3 (CAUSAL)"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskChecker::CheckSingleParaAttnMask(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // attn_mask 为可选输入，未传入时跳过
    if (!qfmlaInfo.attnMaskFlag) {
        return ge::GRAPH_SUCCESS;
    }
    // dtype: int8
    OP_CHECK_IF(qfmlaInfo.opParamInfo.attnMask.desc->GetDataType() != ge::DT_INT8,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    opName, ATTN_MASK_NAME,
                    ge::TypeUtils::DataTypeToSerialString(qfmlaInfo.opParamInfo.attnMask.desc->GetDataType()).c_str(),
                    "The dtype of attn_mask must be int8"),
                return ge::GRAPH_FAILED);
    // format: ND
    if (CheckFormatSupport(qfmlaInfo.opParamInfo.attnMask.desc, ATTN_MASK_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // shape: (2048, 2048)
    OP_CHECK_IF(
        qfmlaInfo.attenMaskS1Size != 2048 || qfmlaInfo.attenMaskS2Size != 2048,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            opName, ATTN_MASK_NAME,
            (std::to_string(qfmlaInfo.attenMaskS1Size) + "x" + std::to_string(qfmlaInfo.attenMaskS2Size)).c_str(),
            "The shape of attn_mask must be (2048, 2048)"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskChecker::CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckSingleParaMaskMode(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSingleParaAttnMask(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// MultiPara — mask_mode 与 attn_mask 存在性关系
// ============================================================================

ge::graphStatus MaskChecker::CheckMaskModeAttnMaskConsistency(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // mask_mode=0 (NO_MASK): 不支持传入 attn_mask
    // mask_mode=3 (CAUSAL): 必须传入 attn_mask
    if (qfmlaInfo.maskMode == QFMLA_MASK_MODE_NO_MASK) {
        OP_CHECK_IF(qfmlaInfo.attnMaskFlag,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, ATTN_MASK_NAME, "provided",
                                                          "When mask_mode is 0 (NO_MASK), attn_mask is not supported"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(!qfmlaInfo.attnMaskFlag,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, ATTN_MASK_NAME, "provided",
                                                          "When mask_mode is 3 (CAUSAL), attn_mask must be provided"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskChecker::CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckMaskModeAttnMaskConsistency(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace mixed_quant_flash_mla
} // namespace optiling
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
 * \file qfmla_metadata_checker.cpp
 * \brief Checker for metadata parameter ( 公共参数组 - metadata)
 */

#include <graph/utils/type_utils.h>

namespace optiling {
namespace mixed_quant_flash_mla {

using namespace ge;

// ============================================================================
// SinglePara — metadata dtype/format/shape 校验
// ============================================================================

ge::graphStatus MetadataChecker::CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // metadata 传入时校验 dtype=int32
    if (qfmlaInfo.opParamInfo.metadata.desc != nullptr) {
        OP_CHECK_IF(
            qfmlaInfo.opParamInfo.metadata.desc->GetDataType() != ge::DT_INT32,
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                opName, METADATA_NAME,
                ge::TypeUtils::DataTypeToSerialString(qfmlaInfo.opParamInfo.metadata.desc->GetDataType()).c_str(),
                "The dtype of metadata must be int32"),
            return ge::GRAPH_FAILED);

        // format: ND
        if (CheckFormatSupport(qfmlaInfo.opParamInfo.metadata.desc, METADATA_NAME) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }

        // metadata 必须为 2D: (2, max_schedule_size)
        // dim0=2: 第一维存 AICore 调度数据, 第二维存 AIVCore 调度数据
        // dim1=max_schedule_size: 由 mixed_quant_flash_mla_metadata 动态计算, 必须 > 0
        const auto& metaShape = qfmlaInfo.opParamInfo.metadata.shape->GetStorageShape();
        OP_CHECK_IF(metaShape.GetDimNum() != 2,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        opName, METADATA_NAME, (std::to_string(metaShape.GetDimNum()) + "D").c_str(),
                        "The shape dim of metadata must be 2D (2, max_schedule_size)"),
                    return ge::GRAPH_FAILED);

        // dim0 必须为 2 (AICore + AIVCore)
        OP_CHECK_IF(metaShape.GetDim(0) != 2,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, METADATA_NAME, ("[" + std::to_string(metaShape.GetDim(0)) + ", ...]").c_str(),
                        "The dim0 of metadata must be 2 (AICore + AIVCore)"),
                    return ge::GRAPH_FAILED);

        // dim1 (max_schedule_size) 必须 > 0
        OP_CHECK_IF(metaShape.GetDim(1) <= 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, METADATA_NAME, ("[..., " + std::to_string(metaShape.GetDim(1)) + "]").c_str(),
                        "The dim1 (max_schedule_size) of metadata must be greater than 0"),
                    return ge::GRAPH_FAILED);

        constexpr int64_t metadataStride = 16;
        const int64_t sectionUpperBound = qfmlaInfo.bSize * qfmlaInfo.n2Size;
        const int64_t requiredRowSize =
            metadataStride + sectionUpperBound *
                                 (static_cast<int64_t>(qfmlaInfo.aicNum) + static_cast<int64_t>(qfmlaInfo.aivNum)) *
                                 metadataStride;
        OP_CHECK_IF(
            metaShape.GetDim(1) < requiredRowSize,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, METADATA_NAME, ("[..., " + std::to_string(metaShape.GetDim(1)) + "]").c_str(),
                ("The metadata row is too small: expected at least " + std::to_string(requiredRowSize) +
                 " elements for B=" + std::to_string(qfmlaInfo.bSize) + ", KV_N=" + std::to_string(qfmlaInfo.n2Size) +
                 ", AIC=" + std::to_string(qfmlaInfo.aicNum) + ", AIV=" + std::to_string(qfmlaInfo.aivNum))
                    .c_str()),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// ParaExistence — metadata 必须传入
// ============================================================================

ge::graphStatus MetadataChecker::CheckParaExistence(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    OP_CHECK_IF(!qfmlaInfo.metadataFlag,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, METADATA_NAME, "provided",
                                                      "metadata must be provided, it is required for scheduling"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

} // namespace mixed_quant_flash_mla
} // namespace optiling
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
 * \file qfmla_paged_attention_checker.cpp
 * \brief Checker for block_table, cache_seqlens, k_cache non-contiguous ( Paged Attention参数组)
 */

#include <graph/utils/type_utils.h>

namespace optiling {
namespace mixed_quant_flash_mla {

using std::string;
using namespace ge;
using namespace Ops::Base;

// ============================================================================
// SinglePara
// ============================================================================

ge::graphStatus PagedAttentionChecker::CheckSingleParaBlockTable(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // dtype: int32
    OP_CHECK_IF(qfmlaInfo.opParamInfo.blockTable.desc->GetDataType() != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    opName, BLOCK_TABLE_NAME,
                    ge::TypeUtils::DataTypeToSerialString(qfmlaInfo.opParamInfo.blockTable.desc->GetDataType()).c_str(),
                    "The dtype of block_table must be int32"),
                return ge::GRAPH_FAILED);
    // format: ND
    if (CheckFormatSupport(qfmlaInfo.opParamInfo.blockTable.desc, BLOCK_TABLE_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // shape: (B, Bn)
    const auto& shape = qfmlaInfo.opParamInfo.blockTable.shape->GetStorageShape();
    OP_CHECK_IF(
        shape.GetDimNum() != 2 || static_cast<int64_t>(shape.GetDim(0)) != qfmlaInfo.bSize,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, BLOCK_TABLE_NAME, ToString(shape).c_str(),
                                              "The shape of block_table must be (B, Bn), B must match q batch size"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(shape.GetDim(1) <= 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, BLOCK_TABLE_NAME, ToString(shape).c_str(),
                                                      "The dim1 of block_table must be greater than 0"),
                return ge::GRAPH_FAILED);
    // dim1 (Bn) must match maxBlockNumPerBatch
    OP_CHECK_IF(static_cast<int64_t>(shape.GetDim(1)) != qfmlaInfo.maxBlockNumPerBatch,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName, BLOCK_TABLE_NAME, ToString(shape).c_str(),
                    ("The dim1 of block_table must be " + std::to_string(qfmlaInfo.maxBlockNumPerBatch) +
                     " (Bn, maxBlockNumPerBatch)")
                        .c_str()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PagedAttentionChecker::CheckSingleParaCacheSeqlens(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // dtype: int32
    OP_CHECK_IF(
        qfmlaInfo.opParamInfo.cacheSeqlens.desc->GetDataType() != ge::DT_INT32,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            opName, CACHE_SEQLENS_NAME,
            ge::TypeUtils::DataTypeToSerialString(qfmlaInfo.opParamInfo.cacheSeqlens.desc->GetDataType()).c_str(),
            "The dtype of cache_seqlens must be int32"),
        return ge::GRAPH_FAILED);
    // format: ND
    if (CheckFormatSupport(qfmlaInfo.opParamInfo.cacheSeqlens.desc, CACHE_SEQLENS_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // shape: (B,)
    const auto& shape = qfmlaInfo.opParamInfo.cacheSeqlens.shape->GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != 1 || static_cast<int64_t>(shape.GetDim(0)) != qfmlaInfo.bSize,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, CACHE_SEQLENS_NAME, ToString(shape).c_str(),
                                                      "The shape of cache_seqlens must be (B,)"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PagedAttentionChecker::CheckBlockSize(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    constexpr int64_t MLA_BLOCK_SIZE = 128;
    OP_CHECK_IF(
        qfmlaInfo.blockSize != MLA_BLOCK_SIZE,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, K_CACHE_NAME, std::to_string(qfmlaInfo.blockSize).c_str(),
            "The block_size (derived from k_cache shape) must be 128, but got " + std::to_string(qfmlaInfo.blockSize)),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PagedAttentionChecker::CheckMaxSeqlenKvCapacity(const QfmlaTilingInfo& qfmlaInfo)
{
    if (qfmlaInfo.maxSeqKv <= 0) {
        return ge::GRAPH_SUCCESS;
    }
    const int64_t capacity = qfmlaInfo.maxBlockNumPerBatch * qfmlaInfo.blockSize;
    OP_CHECK_IF(qfmlaInfo.maxSeqKv > capacity,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    qfmlaInfo.opName, "max_seqlen_kv", std::to_string(qfmlaInfo.maxSeqKv).c_str(),
                    ("max_seqlen_kv must not exceed block_table capacity " + std::to_string(capacity)).c_str()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PagedAttentionChecker::CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckSingleParaBlockTable(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSingleParaCacheSeqlens(qfmlaInfo) != ge::GRAPH_SUCCESS || CheckBlockSize(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckMaxSeqlenKvCapacity(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Feature — k_cache 非连续 Tensor 支持校验
// 规则: PA_COMBINE_C4 仅 0 轴可非连续
// ============================================================================

ge::graphStatus PagedAttentionChecker::CheckNonContiguousSupport(const QfmlaTilingInfo& qfmlaInfo)
{
    if (!qfmlaInfo.hasStride) {
        return ge::GRAPH_SUCCESS;
    }
    const char* opName = qfmlaInfo.opName;
    const gert::StorageShape* kCacheShape = qfmlaInfo.opParamInfo.kCache.shape;
    OP_CHECK_IF(kCacheShape == nullptr, OP_LOGE(opName, "k_cache shape is nullptr"), return ge::GRAPH_FAILED);
    int32_t dimIndex = -1;
    if (CheckTensorContiguous(kCacheShape->GetStorageShape(), qfmlaInfo.keyStrides, dimIndex) == ge::GRAPH_SUCCESS) {
        return ge::GRAPH_SUCCESS;
    }
    // PA_COMBINE_C4 仅 0 轴可非连续
    if (dimIndex > 0) {
        const std::string reason = "k_cache layout is PA_COMBINE_C4, only axis 0 can be non-contiguous, but axis " +
                                   std::to_string(dimIndex) + " is non-contiguous";
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, K_CACHE_NAME, std::to_string(dimIndex).c_str(), reason.c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PagedAttentionChecker::CheckFeature(const QfmlaTilingInfo& qfmlaInfo)
{
    // PA 场景: block_table 必须不为空 (parser 已检查必选参数存在性)
    // k_cache 非连续校验
    if (CheckNonContiguousSupport(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace mixed_quant_flash_mla
} // namespace optiling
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
 * \file qfmla_quant_checker.cpp
 * \brief Checker for quant_mode, q_descale, k_descale ( 全量化参数组)
 */

#include <graph/utils/type_utils.h>

namespace optiling {
namespace mixed_quant_flash_mla {

using std::string;
using namespace ge;
using namespace Ops::Base;

// ============================================================================
// SinglePara
// ============================================================================

ge::graphStatus QuantChecker::CheckSingleParaQuantMode(const QfmlaTilingInfo& qfmlaInfo)
{
    // quant_mode: 仅支持 2 (MLA_A16C4_MXFP4_PERBLOCK32)
    OP_CHECK_IF(qfmlaInfo.quantMode != QfmlaQuantMode::MLA_A16C4_MXFP4_PERBLOCK32,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    qfmlaInfo.opName, "quant_mode", std::to_string(static_cast<int64_t>(qfmlaInfo.quantMode)).c_str(),
                    "quant_mode must be 2 (MLA_A16C4_MXFP4_PERBLOCK32)"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantChecker::CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
{
    // A16C4: Q 为 BF16 不量化, KV scale 内联 COMBINE 行, 无 descale 输入,
    // 故 descale 的 dtype/format/shape 无需校验, 存在性由 CheckParaExistence 判空。
    return CheckSingleParaQuantMode(qfmlaInfo);
}

// ============================================================================
// ParaExistence
// ============================================================================

ge::graphStatus QuantChecker::CheckParaExistence(const QfmlaTilingInfo& qfmlaInfo)
{
    // q_descale/k_descale 必须为空（Q 不量化, K scale 内联 COMBINE 行）。
    // 框架对未传入的 OPTIONAL 输入生成空 placeholder（desc 非空但 shape 为空），须按 shape 判空。
    auto isAbsent = [](const QfmlaTensorInfo& t) {
        return t.desc == nullptr || t.shape == nullptr ||
               t.shape->GetStorageShape().GetDimNum() == 0 || t.shape->GetStorageShape().GetShapeSize() == 0;
    };
    OP_CHECK_IF(!isAbsent(qfmlaInfo.opParamInfo.qDescale),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(qfmlaInfo.opName, Q_DESCALE_NAME, "provided",
                                                      "q_descale must not be provided "
                                                      "(A16C4: Q is BF16, no quantization)"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!isAbsent(qfmlaInfo.opParamInfo.kDescale),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(qfmlaInfo.opName, K_DESCALE_NAME, "provided",
                                                      "k_descale must not be provided "
                                                      "(A16C4: E8M0 scale is inline in COMBINE_C4 cache row)"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Feature — q/k dtype 与 quant_mode 精确匹配
// ============================================================================

ge::graphStatus QuantChecker::CheckFeature(const QfmlaTilingInfo& qfmlaInfo)
{
    // q/k_cache dtype 校验已在 CommonChecker::CheckSingleParaDtype 中完成, 此处不重复
    (void)qfmlaInfo;
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// MultiPara
// ============================================================================

ge::graphStatus QuantChecker::CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo)
{
    // A16C4 无 descale 输入, 无跨参数 shape 一致性约束
    (void)qfmlaInfo;
    return ge::GRAPH_SUCCESS;
}

} // namespace mixed_quant_flash_mla
} // namespace optiling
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
 * \file qfmla_seq_len_checker.cpp
 * \brief Checker for cu_seqlens_q, seqused_q, max_seqlen_q/kv ( SeqLengths参数组)
 */

#include <graph/utils/type_utils.h>

namespace optiling {
namespace mixed_quant_flash_mla {

using std::string;
using namespace ge;
using namespace Ops::Base;

// ============================================================================
// SinglePara
// ============================================================================

ge::graphStatus SeqLenChecker::CheckSingleParaSequsedQ(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    if (!qfmlaInfo.seqUsedQFlag) {
        return ge::GRAPH_SUCCESS; // 可选参数，存在性由 CheckFeature 负责
    }
    // dtype: int32
    OP_CHECK_IF(qfmlaInfo.opParamInfo.sequsedQ.desc->GetDataType() != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    opName, SEQUSED_Q_NAME,
                    ge::TypeUtils::DataTypeToSerialString(qfmlaInfo.opParamInfo.sequsedQ.desc->GetDataType()).c_str(),
                    "The dtype of seqused_q must be int32"),
                return ge::GRAPH_FAILED);
    // format: ND
    if (CheckFormatSupport(qfmlaInfo.opParamInfo.sequsedQ.desc, SEQUSED_Q_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // shape: (B,)
    const auto& shape = qfmlaInfo.opParamInfo.sequsedQ.shape->GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != 1 || static_cast<int64_t>(shape.GetDim(0)) != qfmlaInfo.bSize,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, SEQUSED_Q_NAME, ToString(shape).c_str(),
                                                      "The shape of seqused_q must be (B,)"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SeqLenChecker::CheckSingleParaCuSeqlensQ(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    if (!qfmlaInfo.cuSeqLenQFlag) {
        return ge::GRAPH_SUCCESS;
    }
    // dtype: int32
    OP_CHECK_IF(qfmlaInfo.opParamInfo.cuSeqlensQ.desc->GetDataType() != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    opName, CU_SEQLENS_Q_NAME,
                    ge::TypeUtils::DataTypeToSerialString(qfmlaInfo.opParamInfo.cuSeqlensQ.desc->GetDataType()).c_str(),
                    "The dtype of cu_seqlens_q must be int32"),
                return ge::GRAPH_FAILED);
    // format: ND
    if (CheckFormatSupport(qfmlaInfo.opParamInfo.cuSeqlensQ.desc, CU_SEQLENS_Q_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // shape: (B+1,)
    const auto& shape = qfmlaInfo.opParamInfo.cuSeqlensQ.shape->GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != 1 || static_cast<int64_t>(shape.GetDim(0)) != qfmlaInfo.bSize + 1,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, CU_SEQLENS_Q_NAME, ToString(shape).c_str(),
                                                      "The shape of cu_seqlens_q must be (B+1,)"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SeqLenChecker::CheckSingleParaMaxSeqlenQ(const QfmlaTilingInfo& qfmlaInfo)
{
    // MLA 当前单 batch Q 长度最大为 16；-1 表示未传入。
    OP_CHECK_IF(qfmlaInfo.maxSeqQ < -1 || qfmlaInfo.maxSeqQ == 0 || qfmlaInfo.maxSeqQ > 16,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(qfmlaInfo.opName, "max_seqlen_q",
                                                      std::to_string(qfmlaInfo.maxSeqQ).c_str(),
                                                      "max_seqlen_q must be -1 (not provided) or in [1, 16]"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SeqLenChecker::CheckSingleParaMaxSeqlenKv(const QfmlaTilingInfo& qfmlaInfo)
{
    // max_seqlen_kv: -1 (未传入) 或 >= 1；0 无意义需拦截。
    OP_CHECK_IF(qfmlaInfo.maxSeqKv < -1 || qfmlaInfo.maxSeqKv == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(qfmlaInfo.opName, "max_seqlen_kv",
                                                      std::to_string(qfmlaInfo.maxSeqKv).c_str(),
                                                      "max_seqlen_kv must be -1 (not provided) or >= 1"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SeqLenChecker::CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckSingleParaSequsedQ(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSingleParaCuSeqlensQ(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSingleParaMaxSeqlenQ(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSingleParaMaxSeqlenKv(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Feature — cu_seqlens_q 与 layout 关系
// ============================================================================

ge::graphStatus SeqLenChecker::CheckCuSeqlensLayoutConsistency(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // layout_q=TND 时, cu_seqlens_q 必须传入; 非 TND 时不支持传入
    if (qfmlaInfo.layoutQ == QfmlaLayout::TND) {
        OP_CHECK_IF(!qfmlaInfo.cuSeqLenQFlag,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, CU_SEQLENS_Q_NAME, "provided",
                                                          "When layout_q is TND, cu_seqlens_q must be provided"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(qfmlaInfo.cuSeqLenQFlag,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, CU_SEQLENS_Q_NAME, "not provided",
                                                          "When layout_q is not TND, cu_seqlens_q is not supported"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Feature — TND 时 seqused_q 与 max_seqlen_q 至少传1个
// ============================================================================

ge::graphStatus SeqLenChecker::CheckSequsedMaxSeqlenAtLeastOne(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    // layout_q=TND 时, seqused_q 与 max_seqlen_q 至少传入其中一个
    if (qfmlaInfo.layoutQ == QfmlaLayout::TND) {
        OP_CHECK_IF(!qfmlaInfo.seqUsedQFlag && qfmlaInfo.maxSeqQ <= 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        opName, "seqused_q", "provided",
                        "When layout_q is TND, seqused_q and max_seqlen_q must be provided at least one of them"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SeqLenChecker::CheckFeature(const QfmlaTilingInfo& qfmlaInfo)
{
    if (CheckCuSeqlensLayoutConsistency(qfmlaInfo) != ge::GRAPH_SUCCESS ||
        CheckSequsedMaxSeqlenAtLeastOne(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace mixed_quant_flash_mla
} // namespace optiling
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
 * \file qfmla_softmax_lse_checker.cpp
 * \brief Checker for return_softmax_lse, softmax_lse ( SoftmaxLSE参数组)
 */

#include <graph/utils/type_utils.h>

namespace optiling {
namespace mixed_quant_flash_mla {

using std::string;
using namespace ge;
using namespace Ops::Base;

// ============================================================================
// SinglePara
// ============================================================================

ge::graphStatus SoftmaxLSEChecker::CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
{
    // softmax_lse dtype: float32 (传入时校验)
    if (qfmlaInfo.opParamInfo.softmaxLse.desc != nullptr) {
        OP_CHECK_IF(
            qfmlaInfo.opParamInfo.softmaxLse.desc->GetDataType() != ge::DT_FLOAT,
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                qfmlaInfo.opName, SOFTMAX_LSE_NAME,
                ge::TypeUtils::DataTypeToSerialString(qfmlaInfo.opParamInfo.softmaxLse.desc->GetDataType()).c_str(),
                "The dtype of softmax_lse must be float32"),
            return ge::GRAPH_FAILED);
        // format: ND
        if (CheckFormatSupport(qfmlaInfo.opParamInfo.softmaxLse.desc, SOFTMAX_LSE_NAME) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// MultiPara — return_softmax_lse 与 softmax_lse 一致性
// ============================================================================

ge::graphStatus SoftmaxLSEChecker::CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo)
{
    const char* opName = qfmlaInfo.opName;
    if (qfmlaInfo.returnSoftmaxLse) {
        // return_softmax_lse=True 时, softmax_lse 必须非空
        OP_CHECK_IF(
            qfmlaInfo.opParamInfo.softmaxLse.shape == nullptr ||
                qfmlaInfo.opParamInfo.softmaxLse.shape->GetStorageShape().GetShapeSize() == 0,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, SOFTMAX_LSE_NAME, "not empty",
                                                  "When return_softmax_lse is True, softmax_lse must not be empty"),
            return ge::GRAPH_FAILED);
        const auto& lseShape = qfmlaInfo.opParamInfo.softmaxLse.shape->GetStorageShape();
        OP_CHECK_IF(lseShape.GetDimNum() != 2 || static_cast<int64_t>(lseShape.GetDim(0)) != qfmlaInfo.n1Size ||
                        static_cast<int64_t>(lseShape.GetDim(1)) != qfmlaInfo.qTSize,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, SOFTMAX_LSE_NAME, ToString(lseShape).c_str(),
                        "When return_softmax_lse is True and layout_q is TND, softmax_lse shape must be (Q_N, Q_T)"),
                    return ge::GRAPH_FAILED);
    } else if (qfmlaInfo.opParamInfo.softmaxLse.shape != nullptr) {
        const auto& lseShape = qfmlaInfo.opParamInfo.softmaxLse.shape->GetStorageShape();
        // disabled 时接受空张量(原始约定)或框架 1 元素 dummy 缓冲(flashinfer 集成约定)
        OP_CHECK_IF(
            lseShape.GetShapeSize() > 1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, SOFTMAX_LSE_NAME, ToString(lseShape).c_str(),
                                                  "When return_softmax_lse is False, softmax_lse must be empty or a one-element dummy"),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace mixed_quant_flash_mla
} // namespace optiling
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mixed_quant_flash_mla_tiling_a16c4_arch35.cpp
 * \brief MixedQuantFlashMla arch35 tiling implementation (MLA_A16C4_MXFP4_PERBLOCK32)
 *        与 FP8 路径的差别: S2Inner=128(BF16 KV L1 预算), QuantMode=2, KvLayout=COMBINE_C4,
 *        无 q/k descale, combineC4Params 下发行布局。workspace/FD 预留公式与 FP8 一致。
 */


// ---- inlined from arch35/mixed_quant_flash_mla_tiling_a16c4_arch35.h ----
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mixed_quant_flash_mla_tiling_a16c4_arch35.h
 * \brief MixedQuantFlashMla arch35 tiling implementation (MLA_A16C4_MXFP4_PERBLOCK32)
 *        Q BF16 + KV COMBINE_C4(MXFP4 per-block32), dequant-to-BF16, S2Inner=128。
 */
#ifndef MIXED_QUANT_FLASH_MLA_TILING_IMPL_A16C4_H_
#define MIXED_QUANT_FLASH_MLA_TILING_IMPL_A16C4_H_

#include "register/tilingdata_base.h"
#include "exe_graph/runtime/tiling_context.h"

// ---- inlined from mixed_quant_flash_mla_tiling_common.h ----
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
 * \file mixed_quant_flash_mla_tiling_common.h
 * \brief MixedQuantFlashMla编译期信息结构体，由TilingParse阶段填充并缓存
 */


#include <cstdint>
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace mixed_quant_flash_mla {
struct MixedQuantFlashMlaCompileInfo {
    uint32_t aivNum;
    uint32_t aicNum;
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l0cSize;
    uint64_t l2CacheSize;
    platform_ascendc::SocVersion socVersion;
    NpuArch npuArch;
};

struct QfmlaTilingKeyInfo {
    uint64_t inputLayout = 0;
    uint64_t config = 0;
    uint64_t quantMode = 0;
    bool hasAttenMask = false;
    uint64_t kvLayoutType = 0;
    bool isFd = false;
};

struct QfmlaPlatFormInfo {
    uint64_t ubSize = 0;
    uint64_t l2Size = 0;
    uint64_t l1Size = 0;
    uint64_t l0cSize = 0;
    uint64_t l0bSize = 0;
    uint64_t l0aSize = 0;
    uint32_t coreNum = 0;
    uint32_t aicNum = 0;
    uint32_t aivNum = 0;
    uint32_t cvRatio = 0;
    uint64_t defaultSysWorkspaceSize = 0;
};
} // namespace mixed_quant_flash_mla
} // namespace optiling
#include "tiling/tiling_api.h"
#include "../op_kernel/arch35/mixed_quant_flash_mla_tiling_data.h"
#include "../op_kernel/arch35/mixed_quant_flash_mla_template_tiling_key.h"

namespace optiling {
namespace mixed_quant_flash_mla {

class MixedQuantFlashMlaTilingA16C4Impl : public FiaTilingBase {
public:
    explicit MixedQuantFlashMlaTilingA16C4Impl(gert::TilingContext* context)
        : FiaTilingBase(context)
    {}
    ~MixedQuantFlashMlaTilingA16C4Impl() override = default;

    void InitTilingInfo(TilingInfo* tilingInfo) override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;

private:
    ge::graphStatus SetPlatMemoryInfo();
    void ComputeTilingData();
    void GenTilingKey();
    void CalcWorkspaceSize();
    void UpdateTilingKeyInfo();
    void SetQfmlaTilingData();
    void InitImplParam();
    void PrintAllTilingData();
    void CalcScheduleMode();
    void CalcNumBlocks(uint32_t aicNum);
    void FillTiling();
    ge::graphStatus SetTilingData(MixedQuantFlashMlaTilingData& tilingData);
    bool CheckNeedInitOutput() const;

    MixedQuantFlashMlaTilingData tilingData_;
    QfmlaTilingKeyInfo tilingKeyInfo_;
    QfmlaPlatFormInfo platformInfo_;
    uint32_t sOuterFactor_ = 0;
    uint32_t sInnerFactor_ = 0;
    bool cuSeqLenQFlag_ = false;
    bool seqUsedQFlag_ = false;
    uint64_t tilingKey_ = 0;
    uint64_t workspaceSize_ = 0;
    ScheduleMode scheduleMode_ = ScheduleMode::BATCH_MODE;
    uint32_t numBlocks_ = 0;

    QfmlaTilingInfo* qfmlaInfo_ = nullptr;
};

} // namespace mixed_quant_flash_mla
} // namespace optiling
#endif // MIXED_QUANT_FLASH_MLA_TILING_IMPL_A16C4_H_#include <vector>
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "../../common/op_host/fia_tiling_templates_registry.h"

using namespace ge;
using namespace AscendC;
namespace optiling {
namespace mixed_quant_flash_mla {

// A16C4 固定切分: SOUTER=32(M=64 cube视角), SINNER=128(BF16 KV tile 576*128*2B=144KB, 3缓冲432KB)
constexpr uint32_t MLA_A16C4_SOUTER_32 = 32;
constexpr uint32_t MLA_A16C4_SINNER_128 = 128;
constexpr uint64_t MLA_A16C4_PRE_LOAD_NUM = 3;
constexpr uint32_t MLA_A16C4_WS_WRITE_NUM_PER_CORE = 2;
constexpr uint64_t MLA_A16C4_CACHELINE_ALIGN_SIZE = 64;
constexpr uint64_t MLA_A16C4_RES_LSE_NUM = 2;

void MixedQuantFlashMlaTilingA16C4Impl::InitTilingInfo(TilingInfo* tilingInfo)
{
    qfmlaInfo_ = static_cast<QfmlaTilingInfo*>(tilingInfo);
}

bool MixedQuantFlashMlaTilingA16C4Impl::IsCapable()
{
    if (qfmlaInfo_ == nullptr) {
        return false;
    }
    if (qfmlaInfo_->quantMode != QfmlaQuantMode::MLA_A16C4_MXFP4_PERBLOCK32) {
        return false;
    }
    if (qfmlaInfo_->qType != ge::DT_BF16 || qfmlaInfo_->kvType != ge::DT_UINT8) {
        return false;
    }
    return true;
}

void MixedQuantFlashMlaTilingA16C4Impl::CalcScheduleMode()
{
    scheduleMode_ = ScheduleMode::BATCH_MODE;
    OP_LOGI(qfmlaInfo_->opName, "MixedQuantFlashMla(MLA A16C4 MXFP4) schedule mode: %u.",
            static_cast<uint32_t>(scheduleMode_));
}

ge::graphStatus MixedQuantFlashMlaTilingA16C4Impl::DoOpTiling()
{
    OP_CHECK_IF(SetPlatMemoryInfo() != ge::GRAPH_SUCCESS, OP_LOGE(qfmlaInfo_->opName, "Set plat memory info fail."),
                return ge::GRAPH_FAILED);

    InitImplParam();
    FillTiling();
    CalcScheduleMode();
    CalcWorkspaceSize();
    GenTilingKey();

    if ((SetNumBlocks(numBlocks_) != ge::GRAPH_SUCCESS) || (SetTilingKey(tilingKey_) != ge::GRAPH_SUCCESS) ||
        (SetWorkspaceSize(workspaceSize_) != ge::GRAPH_SUCCESS) || (SetTilingData(tilingData_) != ge::GRAPH_SUCCESS) ||
        (SetScheduleMode(scheduleMode_) != ge::GRAPH_SUCCESS)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MixedQuantFlashMlaTilingA16C4Impl::SetPlatMemoryInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(qfmlaInfo_->opName, "The platformInfoPtr is null!"),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    platformInfo_.aivNum = ascendcPlatform.GetCoreNumAiv();
    platformInfo_.aicNum = ascendcPlatform.GetCoreNumAic();
    platformInfo_.cvRatio = platformInfo_.aivNum / platformInfo_.aicNum;
    platformInfo_.coreNum = platformInfo_.aivNum;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, platformInfo_.ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, platformInfo_.l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, platformInfo_.l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, platformInfo_.l0aSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, platformInfo_.l0bSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, platformInfo_.l2Size);

    platformInfo_.defaultSysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    OP_LOGI(qfmlaInfo_->opName, "MLA A16C4 AIV:%u AIC:%u L0A:%lu L0B:%lu L0C:%lu UB:%lu L1:%lu L2:%lu",
            platformInfo_.aivNum, platformInfo_.aicNum, platformInfo_.l0aSize, platformInfo_.l0bSize,
            platformInfo_.l0cSize, platformInfo_.ubSize, platformInfo_.l1Size, platformInfo_.l2Size);

    return ge::GRAPH_SUCCESS;
}

void MixedQuantFlashMlaTilingA16C4Impl::InitImplParam()
{
    const auto* cuSeqLenQShape = qfmlaInfo_->opParamInfo.cuSeqlensQ.shape;
    cuSeqLenQFlag_ = cuSeqLenQShape != nullptr && cuSeqLenQShape->GetStorageShape().GetShapeSize() > 0;
    const auto* seqUsedQShape = qfmlaInfo_->opParamInfo.sequsedQ.shape;
    seqUsedQFlag_ = seqUsedQShape != nullptr && seqUsedQShape->GetStorageShape().GetShapeSize() > 0;

    sOuterFactor_ = MLA_A16C4_SOUTER_32;
    sInnerFactor_ = MLA_A16C4_SINNER_128;
    OP_LOGI(qfmlaInfo_->opName, "MLA A16C4 Souter:%u SInner:%u", sOuterFactor_, sInnerFactor_);

    CalcNumBlocks(platformInfo_.aicNum);
}

void MixedQuantFlashMlaTilingA16C4Impl::CalcNumBlocks(uint32_t aicNum)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    auto aivNum = aicNum * platformInfo_.cvRatio;

    numBlocks_ = ascendcPlatform.CalcTschBlockDim(aivNum, aicNum, aivNum);
    OP_LOGI(qfmlaInfo_->opName, "MLA A16C4 block dim: %u aiv Num: %u aic Num: %u.", numBlocks_, aivNum, aicNum);
}

void MixedQuantFlashMlaTilingA16C4Impl::UpdateTilingKeyInfo()
{
    // A16C4 首期仅 TND 输入/TND 输出
    tilingKeyInfo_.inputLayout = InOutLayoutType_TND_TND;
    tilingKeyInfo_.config = Config_S1Aligned64_S2Aligned128_DAligned576_DVAligned512;
    tilingKeyInfo_.quantMode = QFMLA_MLA_A16C4_MXFP4_PERBLOCK32;
    tilingKeyInfo_.hasAttenMask = qfmlaInfo_->attnMaskFlag;
    tilingKeyInfo_.kvLayoutType = KvLayoutType_PA_COMBINE_C4;
    // FD 调度由 kernel 运行时读取 metadata 决定, tiling key 固定 true（与 FP8 路径一致）
    tilingKeyInfo_.isFd = true;
}

void MixedQuantFlashMlaTilingA16C4Impl::GenTilingKey()
{
    UpdateTilingKeyInfo();
    tilingKey_ = GET_TPL_TILING_KEY(tilingKeyInfo_.inputLayout, tilingKeyInfo_.config, tilingKeyInfo_.quantMode,
                                    tilingKeyInfo_.hasAttenMask, tilingKeyInfo_.kvLayoutType, tilingKeyInfo_.isFd);

    OP_LOGI(qfmlaInfo_->opName, "MLA A16C4 The tilingkey is %llu.", tilingKey_);
    OP_LOGI(qfmlaInfo_->opName,
            "MLA A16C4 tilingkey param inOutLayoutType: %llu, config: %llu, quantMode: %llu, "
            "hasAttenMask: %u, kvLayoutType: %llu, isFd: %u.",
            tilingKeyInfo_.inputLayout, tilingKeyInfo_.config, tilingKeyInfo_.quantMode, tilingKeyInfo_.hasAttenMask,
            tilingKeyInfo_.kvLayoutType, tilingKeyInfo_.isFd);
}

void MixedQuantFlashMlaTilingA16C4Impl::CalcWorkspaceSize()
{
    size_t sysWorkspaceSize = platformInfo_.defaultSysWorkspaceSize;
    workspaceSize_ = sysWorkspaceSize;

    // preload workspace: mSize * dVSize * fp32, 每核 PRE_LOAD_NUM 次（与 FP8 一致, M=64/DV=512）
    constexpr uint32_t mSize = MLA_A16C4_SOUTER_32 * 2;
    constexpr uint32_t dVSize = 512;
    workspaceSize_ += platformInfo_.coreNum * MLA_A16C4_PRE_LOAD_NUM * (mSize * dVSize) * sizeof(float);

    workspaceSize_ += static_cast<uint64_t>(platformInfo_.coreNum) * 2 * 2 * MLA_A16C4_CACHELINE_ALIGN_SIZE;

    // FD workspace（按最大情况预留, 与 FP8 一致）
    uint32_t faTmpAttenGmSize = numBlocks_ * MLA_A16C4_WS_WRITE_NUM_PER_CORE * mSize * dVSize;
    uint32_t faTmpResLseGmSize = numBlocks_ * MLA_A16C4_WS_WRITE_NUM_PER_CORE * mSize * 8;
    workspaceSize_ += (faTmpAttenGmSize + MLA_A16C4_RES_LSE_NUM * faTmpResLseGmSize) * sizeof(float);
    tilingData_.workspaceParams.accumOutSize = faTmpAttenGmSize;
    tilingData_.workspaceParams.logSumExpSize = faTmpResLseGmSize;

    OP_LOGI(qfmlaInfo_->opName, "MLA A16C4 Workspaces: %lu", workspaceSize_);
}

void MixedQuantFlashMlaTilingA16C4Impl::FillTiling()
{
    ComputeTilingData();
    SetQfmlaTilingData();
    PrintAllTilingData();
}

void MixedQuantFlashMlaTilingA16C4Impl::ComputeTilingData()
{
    tilingData_.attenMaskParams.maskMode = static_cast<uint8_t>(qfmlaInfo_->maskMode);

    if (qfmlaInfo_->attnMaskFlag) {
        tilingData_.attenMaskParams.attenMaskS1Size = static_cast<uint32_t>(qfmlaInfo_->attenMaskS1Size);
        tilingData_.attenMaskParams.attenMaskS2Size = static_cast<uint32_t>(qfmlaInfo_->attenMaskS2Size);
    } else {
        tilingData_.attenMaskParams.attenMaskS1Size = 0;
        tilingData_.attenMaskParams.attenMaskS2Size = 0;
    }

    // COMBINE 行布局参数（字节口径）
    tilingData_.combineC4Params.dTile = static_cast<uint32_t>(QFMLA_COMBINE_C4_DTILE);
    tilingData_.combineC4Params.kropeOffset = static_cast<uint32_t>(QFMLA_COMBINE_C4_KROPE_OFFSET);
    tilingData_.combineC4Params.scaleOffset = static_cast<uint32_t>(QFMLA_COMBINE_C4_SCALE_OFFSET);
    tilingData_.combineC4Params.quantGroupSize = static_cast<uint32_t>(QFMLA_MXFP4_BLOCK_SIZE);
}

void MixedQuantFlashMlaTilingA16C4Impl::SetQfmlaTilingData()
{
    tilingData_.baseParams.bSize = static_cast<uint32_t>(qfmlaInfo_->bSize);
    tilingData_.baseParams.t1Size = static_cast<uint32_t>(qfmlaInfo_->qTSize);
    tilingData_.baseParams.t2Size = static_cast<uint32_t>(qfmlaInfo_->t2Size);
    tilingData_.baseParams.n1Size = static_cast<uint32_t>(qfmlaInfo_->n1Size);
    tilingData_.baseParams.n2Size = static_cast<uint32_t>(qfmlaInfo_->n2Size);
    tilingData_.baseParams.gSize = static_cast<uint32_t>(qfmlaInfo_->gSize);
    tilingData_.baseParams.s1Size = static_cast<uint32_t>(qfmlaInfo_->s1Size);
    tilingData_.baseParams.s2Size = static_cast<uint32_t>(qfmlaInfo_->s2Size);
    tilingData_.baseParams.dSize = static_cast<uint32_t>(qfmlaInfo_->headDimQk);
    tilingData_.baseParams.dSizeV = static_cast<uint32_t>(qfmlaInfo_->headDimV);
    tilingData_.baseParams.scaleValue = qfmlaInfo_->softmaxScale;
    tilingData_.baseParams.cuSeqLensQSize = cuSeqLenQFlag_ ? static_cast<uint32_t>(qfmlaInfo_->bSize + 1) : 0;
    tilingData_.baseParams.seqUsedQSize = seqUsedQFlag_ ? static_cast<uint32_t>(qfmlaInfo_->bSize) : 0;
    tilingData_.baseParams.isSoftMaxLseEnable = qfmlaInfo_->returnSoftmaxLse;
    tilingData_.baseParams.isMetadataEnable = qfmlaInfo_->metadataFlag;
    tilingData_.baseParams.coreNum = numBlocks_;

    // k_cache非连续stride: COMBINE 行布局仅 0 轴可非连续; V=K_nope复用
    tilingData_.baseParams.keyStrides.bnStride =
        qfmlaInfo_->hasStride ? static_cast<uint64_t>(qfmlaInfo_->keyStrides->GetStride(0)) : 0ULL;
    tilingData_.baseParams.keyStrides.n2Stride =
        qfmlaInfo_->hasStride ? static_cast<uint64_t>(qfmlaInfo_->keyStrides->GetStride(1)) : 0ULL;

    tilingData_.pageAttentionParams.blockSize = static_cast<uint32_t>(qfmlaInfo_->blockSize);
    tilingData_.pageAttentionParams.maxBlockNumPerBatch = static_cast<uint32_t>(qfmlaInfo_->maxBlockNumPerBatch);

    int64_t outSize = qfmlaInfo_->opParamInfo.attnOut.shape->GetStorageShape().GetShapeSize();
    int64_t lseSize =
        qfmlaInfo_->returnSoftmaxLse ? qfmlaInfo_->opParamInfo.softmaxLse.shape->GetStorageShape().GetShapeSize() : 0;
    uint32_t singleCoreSize = (outSize + platformInfo_.aivNum - 1) / (platformInfo_.aivNum);
    tilingData_.emptyTensorParams.singleCoreSize = singleCoreSize;
    tilingData_.emptyTensorParams.totalOutputSize = static_cast<uint64_t>(std::max(outSize, static_cast<int64_t>(0)));
    tilingData_.emptyTensorParams.totalSoftMaxLseOutputSize =
        static_cast<uint64_t>(std::max(lseSize, static_cast<int64_t>(0)));
    tilingData_.emptyTensorParams.needInit = CheckNeedInitOutput();
}

bool MixedQuantFlashMlaTilingA16C4Impl::CheckNeedInitOutput() const
{
    if (seqUsedQFlag_) {
        return true;
    }
    if (qfmlaInfo_->maskMode == QFMLA_MASK_MODE_NO_MASK) {
        return false;
    }
    if (qfmlaInfo_->maskMode == QFMLA_MASK_MODE_CAUSAL) {
        return qfmlaInfo_->s1Size > qfmlaInfo_->s2Size;
    }
    return false;
}

ge::graphStatus MixedQuantFlashMlaTilingA16C4Impl::SetTilingData(MixedQuantFlashMlaTilingData& tilingData)
{
    MixedQuantFlashMlaTilingData* tiling = context_->GetTilingData<MixedQuantFlashMlaTilingData>();
    OP_CHECK_IF(tiling == nullptr, OP_LOGE(qfmlaInfo_->opName, "The tiling data is nullptr"), return ge::GRAPH_FAILED);
    *tiling = tilingData;
    return ge::GRAPH_SUCCESS;
}

void MixedQuantFlashMlaTilingA16C4Impl::PrintAllTilingData()
{
    MixedQuantFlashMlaBaseParams& params = tilingData_.baseParams;
    MixedQuantFlashMlaPageAttentionParams& paParams = tilingData_.pageAttentionParams;
    MixedQuantFlashMlaCombineC4Params& c4Params = tilingData_.combineC4Params;

    OP_LOGD(qfmlaInfo_->opName, "MLA A16C4 bSize:%d t1Size:%d t2Size:%d n1Size:%d n2Size:%d", params.bSize, params.t1Size,
            params.t2Size, params.n1Size, params.n2Size);
    OP_LOGD(qfmlaInfo_->opName, "MLA A16C4 s1Size:%d s2Size:%d dSize:%d dSizeV:%d scaleValue:%f", params.s1Size,
            params.s2Size, params.dSize, params.dSizeV, params.scaleValue);
    OP_LOGD(qfmlaInfo_->opName, "MLA A16C4 blockSize:%d maxBlockNumPerBatch:%d",
            paParams.blockSize, paParams.maxBlockNumPerBatch);
    OP_LOGD(qfmlaInfo_->opName, "MLA A16C4 combine dTile:%u kropeOffset:%u scaleOffset:%u groupSize:%u", c4Params.dTile,
            c4Params.kropeOffset, c4Params.scaleOffset, c4Params.quantGroupSize);
    OP_LOGD(qfmlaInfo_->opName, "MLA A16C4 tilingKey:%llu", tilingKey_);
}

} // namespace mixed_quant_flash_mla

using mixed_quant_flash_mla::MixedQuantFlashMlaTilingA16C4Impl;

REGISTER_TILING_TEMPLATE_FIA(FiMixedQuantFlashMla, MixedQuantFlashMlaTilingA16C4Impl,
                             std::vector<int32_t>({static_cast<int32_t>(NpuArch::DAV_3510)}), 202);
} // namespace optiling
// ---- public tiling entry ----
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
 * \file mixed_quant_flash_mla_tiling.cpp
 * \brief MixedQuantFlashMla Tiling主入口
 */

#include <cmath>
#include <register/op_impl_registry.h>

// ---- inlined from op_host/tiling_templates_registry.h ----
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: CANN-Open-Software-License-2.0
 *
 * Forward to the attention-common tiling templates registry (codegen include
 * path only covers op_kernel/op_host, not ../common/include).
 */
#include "../../common/include/op_host/tiling_templates_registry.h"
// ---- inlined from mixed_quant_flash_mla_tiling.h ----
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
 * \file mixed_quant_flash_mla_tiling.h
 * \brief MixedQuantFlashMla Tiling
 */

#ifndef MIXED_QUANT_FLASH_MLA_TILING_H_
#define MIXED_QUANT_FLASH_MLA_TILING_H_

#include <cstdint>
#include <register/op_impl_registry.h>
#include "../op_kernel/arch35/mixed_quant_flash_mla_tiling_data.h"

namespace optiling {

ASCENDC_EXTERN_C ge::graphStatus TilingMixedQuantFlashMla(gert::TilingContext* context);
ASCENDC_EXTERN_C ge::graphStatus TilingPrepareForMixedQuantFlashMla(gert::TilingParseContext* context);

} // namespace optiling

#endif // MIXED_QUANT_FLASH_MLA_TILING_H_
#include "../../common/op_host/fia_tiling_templates_registry.h"

using namespace ge;
using namespace AscendC;

namespace optiling {
using namespace mixed_quant_flash_mla;

ASCENDC_EXTERN_C ge::graphStatus TilingMixedQuantFlashMla(gert::TilingContext* context)
{
    OP_LOGI(context, "MixedQuantFlashMla TilingMixedQuantFlashMla start.");

    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(context, "platformInfoPtr is null"), return ge::GRAPH_FAILED);

    QfmlaTilingInfo qfmlaInfo;
    QfmlaInfoParser qfmlaInfoParser(context);
    if (qfmlaInfoParser.Parse(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    QfmlaChecker qfmlaChecker;
    qfmlaChecker.Init(qfmlaInfo);
    if (qfmlaChecker.Process(qfmlaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return FiaTilingRegistry::GetInstance().DoTilingImpl(context, &qfmlaInfo);
}

ASCENDC_EXTERN_C ge::graphStatus TilingPrepareForMixedQuantFlashMla(gert::TilingParseContext* context)
{
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(context, "platformInfoPtr is null"), return ge::GRAPH_FAILED);
    auto compileInfoPtr = context->GetCompiledInfo<MixedQuantFlashMlaCompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context, "compileInfoPtr is null"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->socVersion = ascendcPlatform.GetSocVersion();
    compileInfoPtr->npuArch = ascendcPlatform.GetCurNpuArch();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfoPtr->l2CacheSize);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FiMixedQuantFlashMla)
    .Tiling(TilingMixedQuantFlashMla)
    .TilingParse<MixedQuantFlashMlaCompileInfo>(TilingPrepareForMixedQuantFlashMla);

} // namespace optiling
