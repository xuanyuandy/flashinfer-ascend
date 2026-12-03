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
 * \file mixed_quant_sparse_flash_mla_infershape.cpp
 * \brief Shape and dtype inference for arch22 MixedQuantSparseFlashMla QM2 (512+64).
 */

#include <string>
#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "fi_host_checks.h"

namespace ops {
namespace {
constexpr size_t QM2_IN_Q = 0;
constexpr size_t QM2_IN_ORI_KV = 1;
constexpr size_t QM2_OUT_ATTN = 0;
constexpr size_t QM2_OUT_LSE = 1;
constexpr size_t QM2_ATTR_LAYOUT_Q = 8;
constexpr size_t QM2_ATTR_RETURN_LSE = 11;
constexpr int64_t QM2_V_HEAD_DIM = 512;
} // namespace

ge::graphStatus InferShapeMixedQuantSparseFlashMla(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("FiMixedQuantSparseFlashMla", "InferShapeContext is nullptr\n"),
                return ge::GRAPH_FAILED);
    const gert::Shape* qShape = context->GetInputShape(QM2_IN_Q);
    const gert::Shape* kvShape = context->GetInputShape(QM2_IN_ORI_KV);
    gert::Shape* outShape = context->GetOutputShape(QM2_OUT_ATTN);
    gert::Shape* lseShape = context->GetOutputShape(QM2_OUT_LSE);
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, qShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, kvShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, lseShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const char* layoutQPtr = attrs->GetAttrPointer<char>(QM2_ATTR_LAYOUT_Q);
    const bool* returnLsePtr = attrs->GetAttrPointer<bool>(QM2_ATTR_RETURN_LSE);
    const bool isTnd = (layoutQPtr == nullptr) || (std::string(layoutQPtr) == "TND");
    const bool returnLse = (returnLsePtr != nullptr) && (*returnLsePtr);

    const size_t qDims = qShape->GetDimNum();
    OP_CHECK_IF(isTnd ? (qDims != 3U) : (qDims != 4U),
                OP_LOGE("FiMixedQuantSparseFlashMla", "q rank does not match layout_q\n"),
                return ge::GRAPH_FAILED);
    *outShape = *qShape;
    outShape->SetDim(qDims - 1U, QM2_V_HEAD_DIM);

    const int64_t kvHeads = (kvShape->GetDimNum() == 4U && kvShape->GetDim(2) > 0) ? kvShape->GetDim(2) : 1;
    if (!returnLse) {
        lseShape->SetDimNum(1);
        lseShape->SetDim(0, 0);
    } else if (isTnd) {
        lseShape->SetDimNum(3);
        lseShape->SetDim(0, kvHeads);
        lseShape->SetDim(1, qShape->GetDim(0));
        lseShape->SetDim(2, qShape->GetDim(1) / kvHeads);
    } else {
        lseShape->SetDimNum(4);
        lseShape->SetDim(0, qShape->GetDim(0));
        lseShape->SetDim(1, kvHeads);
        lseShape->SetDim(2, qShape->GetDim(1));
        lseShape->SetDim(3, qShape->GetDim(2) / kvHeads);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeMixedQuantSparseFlashMla(gert::InferDataTypeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("FiMixedQuantSparseFlashMla", "InferDataTypeContext is nullptr\n"),
                return ge::GRAPH_FAILED);
    context->SetOutputDataType(QM2_OUT_ATTN, context->GetInputDataType(QM2_IN_Q));
    context->SetOutputDataType(QM2_OUT_LSE, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops
