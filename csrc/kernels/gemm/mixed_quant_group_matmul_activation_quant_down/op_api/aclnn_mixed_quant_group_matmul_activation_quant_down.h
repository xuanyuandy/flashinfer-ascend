/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLNN_MIXED_QUANT_GROUP_MATMUL_ACTIVATION_QUANT_DOWN_H
#define ACLNN_MIXED_QUANT_GROUP_MATMUL_ACTIVATION_QUANT_DOWN_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnMixedQuantGroupMatmulActivationQuantDown 的第一段接口，用于校验参数、
 * 计算 Device 侧 workspace 大小并构造算子执行器。
 * @domain aclnn_ops_infer
 * @details 算子融合 Gate/Up GroupedMatmul、SwiGLU、MXFP8 动态量化和 Down GroupedMatmul。
 * E 为专家数，M 为 token 总数，K 为输入宽度，N 为 Gate/Up 的总输出宽度，
 * H = N / 2 为 SwiGLU 输出宽度，D 为 Down 输出宽度。张量均采用连续 ND 格式。每阶段的 W2 码表可选。
 *
 * @param [in] x
 * 输入激活，类型为 FLOAT8_E4M3FN，形状为 [M, K]。M 大于 0，K 为 64 的正整数倍。
 * 同一专家的 token 连续存放。
 * @param [in] gateUpWeight
 * 按专家编号拼接的 Gate/Up 预打包 zN 权重，为一维 UINT8 字节张量。
 * 专家段内按 Gate32、Up32 交错排列。每个 W2 专家占 K * N / 4 字节，每个 W4 专家占 K * N / 2 字节。
 * @param [in] gateUpWeightTable
 * 可选的一维 UINT8，只拼接本阶段 W2 专家的 FP8 pair LUT。字节数为 E2 * K * N / 32，全 W4 可传 nullptr。
 * @param [in] gateUpWeightScale
 * 连续 UINT8，形状为 [8 * E2 + E4 * (K / 32), N]。按专家顺序拼接。
 * W2 每通道以小端 UINT64 编码有限 FP32，高 32 位和低 13 位为零。W4 每通道连续保存 K/32 个 E8M0 字节。
 * @param [in] downWeight
 * 按专家编号拼接的 Down 预打包 zN 权重，为一维 UINT8 字节张量。
 * 每个 W2 专家占 H * D / 4 字节，每个 W4 专家占 H * D / 2 字节。
 * @param [in] downWeightTable
 * 可选的一维 UINT8，只拼接本阶段 W2 专家的 FP8 pair LUT。字节数为 E2 * H * D / 32，全 W4 可传 nullptr。
 * @param [in] downWeightScale
 * 连续 UINT8，形状为 [8 * E2 + E4 * (H / 32), D]。按专家顺序拼接。
 * W2 每通道以小端 UINT64 编码有限 FP32，高 32 位和低 13 位为零。W4 每通道连续保存 H/32 个 E8M0 字节。
 * @param [in] xScale
 * 输入激活的 MXFP8 分组缩放因子，类型为 FLOAT8_E8M0，形状为 [M, K / 64, 2]。
 * 沿 K 维每 32 个元素共享一个 scale，每 64 个元素对应两个连续 scale。0xFF 为无效编码。
 * @param [in] groupList
 * 按专家编号排列的 token 数量，类型为 INT64，形状为 [E]。E 必须为正数。
 * 每个元素须为非负数，所有元素之和须等于 M。
 * @param [in] isGateUpWeightW4
 * Gate/Up 权重的专家位图，类型为 UINT32，形状为 [ceil(E / 32)]。
 * 从 0 开始编号，专家 e 对应第 floor(e / 32) 个元素的第 e % 32 位。
 * 0 表示 W2，1 表示 W4，末尾未用位须为 0。
 * @param [in] isDownWeightW4
 * Down 权重的专家位图，类型为 UINT32，形状及位编码与 isGateUpWeightW4 相同。
 * Gate/Up 使用 W4 的专家，其 Down 也须使用 W4。
 * @param [in] activationType 支持 "swiglu"、"swiglu_clamped" 和 "situ_glu"。
 * @param [in] groupListType Group encoding: ACLNN accepts 1 (counts).
 * @param [out] y
 * Down GroupedMatmul 的最终输出，由调用方创建并传入。类型为 BFLOAT16，形状为 [M, D]，
 * D 为 32 的正整数倍。
 * @param [out] workspaceSize 返回 Device 侧所需的 workspace 大小，单位为字节。
 * @param [out] executor 返回算子执行器，供第二段接口使用。
 * @return aclnnStatus 状态码。
 */
ACLNN_API aclnnStatus aclnnMixedQuantGroupMatmulActivationQuantDownGetWorkspaceSize(
    const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightTable,
    const aclTensor* gateUpWeightScale, const aclTensor* downWeight, const aclTensor* downWeightTable,
    const aclTensor* downWeightScale, const aclTensor* xScale, const aclTensor* groupList,
    const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4, const char* activationType,
    int64_t groupListType, aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnMixedQuantGroupMatmulActivationQuantDown 的第二段接口，用于在指定的 ACL stream 上执行计算。
 *
 * @param [in] workspace Device 侧 workspace 的起始地址。workspaceSize 为 0 时可传 nullptr。
 * @param [in] workspaceSize 第一段接口返回的 workspace 大小，单位为字节。
 * @param [in] executor 第一段接口返回的算子执行器。
 * @param [in] stream 执行算子计算的 ACL stream。
 * @return aclnnStatus 状态码。
 */
ACLNN_API aclnnStatus aclnnMixedQuantGroupMatmulActivationQuantDown(void* workspace, uint64_t workspaceSize,
                                                                    aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
