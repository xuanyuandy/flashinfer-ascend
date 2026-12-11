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
 * \file mixed_quant_flash_mla_common_def.h
 * \brief MixedQuantFlashMla 公共枚举与常量定义（tiling key取值等, 供tiling/kernel/autogen共用）
 *        注意: 常量须位于全局作用域, template_tiling_key的ASCENDC_TPL宏在全局作用域展开
 */

#ifndef MIXED_QUANT_FLASH_MLA_COMMON_DEF_H_
#define MIXED_QUANT_FLASH_MLA_COMMON_DEF_H_

// ASCENDC_TPL位宽宏（CANN头文件仅提供1/2/4/8, 与QFA一致在此补充）
#ifndef ASCENDC_TPL_5_BW
#define ASCENDC_TPL_5_BW 5
#endif
#ifndef ASCENDC_TPL_10_BW
#define ASCENDC_TPL_10_BW 10
#endif

// QuantMode（quant_mode属性/tiling key取值）
// 2: A16C4伪量化, Q BF16不量化, KV COMBINE_C4(MXFP4 E2M1+E8M0, 沿head_dim per-block32),
//    kernel内dequant到BF16后走bf16 cube, softmax FP32, P BF16
#define QFMLA_MLA_A16C4_MXFP4_PERBLOCK32 2

// InOutLayoutType: 输入/输出layout均固定TND
#define InOutLayoutType_TND_TND 0

// Config: A16C4分块对齐（M=64（cube视角, SOuter=32*cvRatio）, D=576, DV=512）
// BF16操作数字节翻倍, S2Inner取128以适配L1预算; 与metadata分核mBaseSize=32*cvRatio=64保持一致
#define Config_S1Aligned64_S2Aligned128_DAligned576_DVAligned512 0

// KvLayoutType
#define KvLayoutType_PA_COMBINE_C4 0 // A16C4 COMBINE字节载体行布局

// 与QFA一致: 编译工具链解析ASCENDC_TPL_BOOL_DECL时通过extract_num提取数字,
// 需将false/true宏替换为0/1, 否则模板tiling参数解析报"values is empty"
#define false 0
#define true 1

// 与kernel侧LayOutTypeEnum（util.h）取值一致, kernel入口通过static_cast转换
enum class QfmlaInferLayOutType {
    LAYOUT_TND = 4
};

// inOutLayoutType → (输入layout, 输出layout)
static constexpr QfmlaInferLayOutType InOutLayoutTypeValue[1][2] = {
    {QfmlaInferLayOutType::LAYOUT_TND, QfmlaInferLayOutType::LAYOUT_TND},  // InOutLayoutType_TND_TND
};

// 与kernel侧S1TemplateType/S2TemplateType/DTemplateType（util_regbase.h）取值一致
enum class QfmlaS1TemplateType {
    Aligned64 = 64,
};

enum class QfmlaS2TemplateType {
    Aligned128 = 128,
};

enum class QfmlaDTemplateType {
    Aligned512 = 512,
    Aligned576 = 576,
};

struct QfmlaConfigParams {
    QfmlaS1TemplateType s1;
    QfmlaS2TemplateType s2;
    QfmlaDTemplateType d;
    QfmlaDTemplateType dv;
};

// config → 分块模板参数
static constexpr QfmlaConfigParams ConfigValue[] = {
    {QfmlaS1TemplateType::Aligned64, QfmlaS2TemplateType::Aligned128, QfmlaDTemplateType::Aligned576,
     QfmlaDTemplateType::Aligned512},
};

#endif // MIXED_QUANT_FLASH_MLA_COMMON_DEF_H_
