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
 * \file mixed_quant_sparse_flash_mla_template_tiling_key_arch22.h
 * \brief Template tiling key declaration for arch22 QM2 CSA (BSND and TND).
 */

#ifndef MIXED_QUANT_SPARSE_FLASH_MLA_TEMPLATE_TILING_KEY_ARCH22_H
#define MIXED_QUANT_SPARSE_FLASH_MLA_TEMPLATE_TILING_KEY_ARCH22_H

#include "ascendc/host_api/tiling/template_argument.h"

#define MQSMLA_QM2_LAYOUT_BSND 0
#define MQSMLA_QM2_LAYOUT_TND 1
#define MQSMLA_QM2_TPL_4_BW 4

ASCENDC_TPL_ARGS_DECL(FiMixedQuantSparseFlashMla,
    ASCENDC_TPL_UINT_DECL(LAYOUT_T, MQSMLA_QM2_TPL_4_BW, ASCENDC_TPL_UI_LIST,
                          MQSMLA_QM2_LAYOUT_BSND, MQSMLA_QM2_LAYOUT_TND),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(LAYOUT_T, ASCENDC_TPL_UI_LIST, MQSMLA_QM2_LAYOUT_BSND),
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(LAYOUT_T, ASCENDC_TPL_UI_LIST, MQSMLA_QM2_LAYOUT_TND),
    ),
);

#endif // MIXED_QUANT_SPARSE_FLASH_MLA_TEMPLATE_TILING_KEY_ARCH22_H
