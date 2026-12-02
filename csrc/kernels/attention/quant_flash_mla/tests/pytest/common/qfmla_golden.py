#!/usr/bin/python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""C4A16 golden 参考实现：MXFP4(E2M1+E8M0) 原语、COMBINE_C4 行布局、
quant_flash_mla A16C4 分段 golden 与 mla_prolog C4 量化 golden。

合并自 mxfp4_primitives + combine_layout + qfmla_a16c4_golden + prolog_c4_golden。
"""
import logging
import math

import numpy as np
import torch

logger = logging.getLogger(__name__)

# ====================================================================================================
# common/C4A16-mxfp4_primitives.py
# ====================================================================================================
# MXFP4(E2M1 + E8M0) 量化/反量化/打包原语（numpy 实现，ml_dtypes 可选加速路径）。
# 
# 移植来源（复制改造，不就地修改仓内原件）：
#   - attention/indexer_quant_cache/tests/assets/golden.py:267-306 `_encode_mxfp4_row`
#     （BF16 共享指数逐位语义：element-first 指数字段 max → e8m0=max(E-2,0) →
#       inv=2^(127-e8m0) → BF16 域乘（2 的幂，精确）→ CAST_RINT E2M1 饱和 ±6）
#   - attention/quant_flash_attn/tests/pytest/qfa_mxfp4_test/common/quant_flash_attn_golden.py:23-45
#     （unpack_fp4 / E2M1 LUT / E8M0 解码）
# 
# 特殊块约定（与 indexer_quant_cache_mx_fp4_base.h vfComputeScaleMXFP4 一致）：
#   - 块内含 NaN/Inf（BF16 指数字段 0xFF）：e8m0=0xFF，整块码字强制 +0(0x0)；
#   - 全零/denormal 块（指数字段全 0）：e8m0=0，inv=0 → 码字 ±0（保留符号位）；
#   - 归一化后 |y|>6：饱和到 ±6（E2M1 无 Inf/NaN 编码）。
# 
# 无 ml_dtypes 时使用纯 numpy LUT 回退实现 RNE+饱和，与 ml_dtypes 路径逐位一致
# （由 tests/selftest_primitives.py 对拍保证）。
# 
# 本模块只依赖 numpy，可在无 torch/NPU 环境运行（gen/cpu/compare 阶段的量化部分）。
# -*- coding: utf-8 -*-

# ---------------- 常量 ----------------
MX_FP4_BLOCK = 32          # 每 32 通道共享一个 E8M0 scale
E8M0_BIAS = 127
F4_EMAX_EXP = 2            # E2M1 f4Emax_exp=2（6.0 = 1.5×2^2）
BF16_EXP_INF_NAN = 0xFF    # BF16 指数字段 0xFF → Inf/NaN
FP8_E8M0_NAN_VAL = 0xFF    # e8m0 NaN 码

# E2M1 码值 0..7 → +{0,.5,1,1.5,2,3,4,6}；8..15 → 负值（bit3 为符号）
E2M1_LEVELS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
# 相邻格点的中点（RNE 边界）：0.25/0.75/1.25/1.75/2.5/3.5/5.0
_E2M1_BOUNDARIES = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)

# ml_dtypes 可选：有则用其 bfloat16/float4_e2m1fn cast；无则纯 numpy 位操作回退
try:
    import ml_dtypes as _ml_dtypes
    _BF16_DT = _ml_dtypes.bfloat16
    _FP4_DT = getattr(_ml_dtypes, "float4_e2m1fn", None)
except ImportError:
    _ml_dtypes = None
    _BF16_DT = None
    _FP4_DT = None

HAS_ML_DTYPES = _FP4_DT is not None


# ---------------- BF16 位级工具 ----------------
def bf16_round(x):
    """float32 → BF16(RNE) → float32。返回值域精确落在 BF16 格点上。

    回退路径用经典位操作 RNE：bits + 0x7FFF + lsb 后截断低 16 位；NaN 保持 NaN。
    """
    x = np.asarray(x, dtype=np.float32)
    if _BF16_DT is not None:
        return x.astype(_BF16_DT).astype(np.float32)
    bits = x.view(np.uint32)
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    out = rounded.view(np.float32)
    return np.where(is_nan, np.float32(np.nan), out)


def bf16_bits(x):
    """float32（先 RNE 到 BF16）→ BF16 位模式 uint16。"""
    x = np.asarray(x, dtype=np.float32)
    if _BF16_DT is not None:
        return x.astype(_BF16_DT).view(np.uint16)
    return (bf16_round(x).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def bits_to_bf16_f32(bits):
    """BF16 位模式 uint16 → float32（精确，无舍入）。"""
    bits = np.asarray(bits, dtype=np.uint16)
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


# ---------------- E2M1 cast（纯 numpy 回退） ----------------
def _cast_e2m1_rne_sat(y):
    """float32 → E2M1 码字（RNE + 饱和 ±6），与 ml_dtypes.float4_e2m1fn cast 逐位一致。

    - 格点中点恰好相等时取偶数码（RNE）：0.25→0, 0.75→2, 1.25→2, 1.75→4,
      2.5→4, 3.5→6, 5.0→6；
    - |y|>6 饱和到码 7（±6）；
    - ±0 保留符号位（-0 → 0x8）；
    - NaN → +0（设备 CAST_RINT 语义；ml_dtypes 原生给 -0，由 NaN 块强制归零覆盖）。
    """
    y = np.asarray(y, dtype=np.float32)
    a = np.abs(y)
    code = np.searchsorted(_E2M1_BOUNDARIES, a, side="left").astype(np.uint8)
    # 恰好落在中点：RNE 取偶数码（边界 j 两侧码为 j / j+1，取其中偶数）
    for j, bnd in enumerate(_E2M1_BOUNDARIES):
        tie = a == bnd
        if tie.any():
            code[tie] = np.uint8(j + (j & 1))
    nibble = code | (np.signbit(y).astype(np.uint8) << np.uint8(3))
    nibble[np.isnan(y)] = 0
    return nibble


# ---------------- 量化 ----------------
def quantize_mxfp4_block32(x, block_size=MX_FP4_BLOCK, use_ml_dtypes=None):
    """BF16 共享指数 MXFP4 量化（逐位对齐 indexer `_encode_mxfp4_row`）。

    参数:
      x: float32 数组 (..., D)，D 为 block_size 整倍数；输入先 RNE 到 BF16。
      use_ml_dtypes: None=自动（有 ml_dtypes 则用）；False=强制纯 numpy 回退。
    返回:
      nibble: uint8 (..., D)，每元素低 4bit 为 E2M1 码字；
      e8m0:   uint8 (..., D//block_size)，共享指数（bias=127）。
    """
    x = np.asarray(x, dtype=np.float32)
    d = x.shape[-1]
    if d % block_size != 0:
        raise ValueError(f"最后一维 {d} 必须是 block_size={block_size} 的整倍数")
    lead = x.shape[:-1]
    n_scale = d // block_size
    use_ml = HAS_ML_DTYPES if use_ml_dtypes is None else bool(use_ml_dtypes)
    if use_ml and not HAS_ML_DTYPES:
        raise RuntimeError("use_ml_dtypes=True 但 ml_dtypes 不可用")

    # 1. BF16 域（与 indexer y_bf16 = x.astype(BF16) 对齐）
    y_bf16 = bf16_round(x)
    bits = bf16_bits(y_bf16)
    # 2. element-first 指数字段 max（不是 log2(max|x|) 浮点近似）
    e_field = ((bits >> np.uint16(7)) & np.uint16(0xFF)).astype(np.int32)
    e_block = e_field.reshape(-1, n_scale, block_size).max(axis=-1)
    # 3. e8m0 = max(E_block - 2, 0)
    e8m0 = np.maximum(e_block - F4_EMAX_EXP, 0).astype(np.uint8)
    # 4. inv = 2^(127 - e8m0)，精确 2 的幂
    inv = np.exp2(np.float32(127.0) - e8m0.astype(np.float32))
    # 5. 特殊块修正：NaN/Inf 块 e8m0=0xFF + inv=NaN；全零/denormal 块 inv=0
    is_zero = e_block == 0
    is_inf_nan = e_block == BF16_EXP_INF_NAN
    e8m0 = np.where(is_inf_nan, np.uint8(FP8_E8M0_NAN_VAL), e8m0)
    inv = np.where(is_zero, np.float32(0.0), inv)
    inv = np.where(is_inf_nan, np.float32(np.nan), inv)
    # 6. BF16 域乘（2 的幂 → 精确；NaN 块传播 NaN）
    y = y_bf16.reshape(-1, n_scale, block_size) * inv[..., None]
    y_scaled = bf16_round(y)
    # 7. CAST_RINT E2M1（RNE + 饱和 ±6）
    if use_ml:
        nibble = y_scaled.astype(_BF16_DT).astype(np.float32).astype(_FP4_DT).view(np.uint8)
        nibble = nibble.reshape(-1, n_scale, block_size)
    else:
        nibble = _cast_e2m1_rne_sat(y_scaled)
    # 8. NaN/Inf 块整块码字强制 +0（设备 CAST_RINT NaN→+0 约定）
    nibble[is_inf_nan] = 0
    return nibble.reshape(*lead, d), e8m0.reshape(*lead, n_scale)


# ---------------- 反量化 ----------------
def dequantize_mxfp4(nibble, e8m0, block_size=MX_FP4_BLOCK):
    """E2M1_LUT[nibble&7] × sign × 2^(e8m0-127)，repeat_interleave(block_size)。

    返回值域精确落在 BF16 格点（E2M1 最多 1 位尾数 × 2 的幂 → BF16 精确）。
    e8m0=0xFF（NaN/Inf 块）→ scale 取 0 → 输出 0：量化器已将该块码字强制 +0，
    FIA kernel dequant 对 0xFF 显式置 scale=0（避免 0×Inf=NaN），与 QFA 生态
    反量化结果（0×2^128=0）一致。
    注意：e8m0=0 且码字非 0 的组合仅可能来自随机码点注入（真实量化器不产生），
    kernel 侧为 BF16 subnormal(2^-127) 乘法，设备行为需标定；常规用例不覆盖。
    """
    nibble = np.asarray(nibble, dtype=np.uint8)
    e8m0 = np.asarray(e8m0, dtype=np.uint8)
    if nibble.shape[-1] != e8m0.shape[-1] * block_size:
        raise ValueError("nibble 与 e8m0 形状不匹配")
    mag = E2M1_LEVELS[(nibble & np.uint8(7)).astype(np.intp)]
    val = np.where((nibble & np.uint8(8)) != 0, -mag, mag)
    # 2^(e8m0-127)；0xFF 先钳制避免 exp2 溢出告警，再置 0（kernel dequant 语义）
    e_f = np.minimum(e8m0.astype(np.float32), np.float32(254.0))
    scale = np.exp2(e_f - np.float32(127.0))
    scale = np.where(e8m0 == FP8_E8M0_NAN_VAL, np.float32(0.0), scale)
    out = val.reshape(*e8m0.shape, block_size) * scale[..., None]
    return out.reshape(nibble.shape).astype(np.float32)


# ---------------- 打包/解包 ----------------
def pack_fp4(nibble):
    """低 nibble 为第 0 个元素、高 nibble 为第 1 个元素（与 QFA/indexer 一致）。"""
    nibble = np.asarray(nibble, dtype=np.uint8)
    if nibble.shape[-1] % 2 != 0:
        raise ValueError("nibble 最后一维必须为偶数")
    return (nibble[..., 0::2] | (nibble[..., 1::2] << np.uint8(4))).astype(np.uint8)


def unpack_fp4(payload):
    """uint8 打包字节 → nibble（低 4bit 在前）。"""
    payload = np.asarray(payload, dtype=np.uint8)
    return np.stack((payload & np.uint8(15), payload >> np.uint8(4)), axis=-1).reshape(
        payload.shape[:-1] + (payload.shape[-1] * 2,)
    )


def quantize_pack_row(x, block_size=MX_FP4_BLOCK, use_ml_dtypes=None):
    """便捷入口：(..., D) BF16 值 → (fp4 打包字节 (..., D/2), e8m0 (..., D/block))。"""
    nibble, e8m0 = quantize_mxfp4_block32(x, block_size, use_ml_dtypes)
    return pack_fp4(nibble), e8m0


# ====================================================================================================
# common/C4A16-combine_layout.py
# ====================================================================================================
# COMBINE 400B 行布局组装/拆解 + PA 分页工具（numpy 实现，无 torch/NPU 依赖）。
# 
# 行布局（开发说明书 §3.4，kv_cache UINT8 字节载体 (Bn, Bs, 1, 400)）：
#     偏移 [0, 256)   ckv FP4 打包码字   256B（512 元素 × 0.5B）
#     偏移 [256, 384) krope BF16        128B（64 元素 × 2B，小端）
#     偏移 [384, 400) ckv E8M0 scale    16B（16 组 × 1B）
# 
# 分页工具改造自 attention/quant_flash_mla/tests/pytest/common/qfmla_golden.py 的
# create_block_table / bnsd_to_k_cache（字节载体版），不就地修改仓内原件。
# 毒化约定：未用页/页尾填 0xFF（FP4 码 0xF=-6、e8m0=0xFF→NaN、krope 0xFFFF=NaN BF16），
# 越界读取必然触发比对失败。
# -*- coding: utf-8 -*-



# ---------------- 布局常量 ----------------
CKV_DIM = 512
KROPE_DIM = 64
CKV_BYTES = 256
KROPE_BYTES = 128
SCALE_BYTES = 16
ROW_BYTES = 400
KROPE_OFFSET = 256
SCALE_OFFSET = 384
DEFAULT_BLOCK_SIZE = 128
SEED_BLOCK_TABLE = 1234


# ---------------- BF16 字节载体 ----------------
def bf16_to_bytes(x):
    """float32（BF16 值域）→ 小端字节 (..., 2*n)。"""
    bits = bf16_bits(x)
    return bits.view(np.uint8).reshape(bits.shape[:-1] + (bits.shape[-1] * 2,))


def bytes_to_bf16(raw):
    """小端字节 (..., 2*n) → float32（BF16 精确值）。"""
    raw = np.asarray(raw, dtype=np.uint8)
    bits = raw.reshape(raw.shape[:-1] + (raw.shape[-1] // 2, 2)).view(np.uint16)[..., 0]
    return bits_to_bf16_f32(bits)


# ---------------- 行组装/拆解 ----------------
def assemble_combine_rows(ckv_fp4, krope_bf16, e8m0):
    """(..., 256) FP4 字节 + (..., 64) BF16 krope + (..., 16) E8M0 → (..., 400) 行。"""
    ckv_fp4 = np.asarray(ckv_fp4, dtype=np.uint8)
    e8m0 = np.asarray(e8m0, dtype=np.uint8)
    krope_bytes = bf16_to_bytes(krope_bf16)
    if ckv_fp4.shape[-1] != CKV_BYTES or krope_bytes.shape[-1] != KROPE_BYTES or e8m0.shape[-1] != SCALE_BYTES:
        raise ValueError("COMBINE 行字段长度必须为 256/128/16 字节")
    return np.concatenate([ckv_fp4, krope_bytes, e8m0], axis=-1).astype(np.uint8)


def split_combine_rows(rows):
    """(..., 400) 行 → (ckv_fp4 (...,256), krope_bits uint16 (...,64), e8m0 (...,16))。"""
    rows = np.asarray(rows, dtype=np.uint8)
    if rows.shape[-1] != ROW_BYTES:
        raise ValueError(f"COMBINE 行长度必须为 {ROW_BYTES} 字节, got {rows.shape[-1]}")
    ckv_fp4 = rows[..., :KROPE_OFFSET]
    krope_bits = rows[..., KROPE_OFFSET:SCALE_OFFSET].reshape(
        rows.shape[:-1] + (KROPE_DIM, 2)
    ).view(np.uint16)[..., 0]
    e8m0 = rows[..., SCALE_OFFSET:ROW_BYTES]
    return ckv_fp4, krope_bits, e8m0


def decode_combine_rows(rows):
    """(..., 400) 行 → (ckv_hat float32 (...,512), krope float32 (...,64))，反量化精确。"""
    ckv_fp4, krope_bits, e8m0 = split_combine_rows(rows)
    ckv_hat = dequantize_mxfp4(unpack_fp4(ckv_fp4), e8m0)
    krope = bits_to_bf16_f32(krope_bits)
    return ckv_hat, krope


# ---------------- 分页工具 ----------------
def create_block_table(cache_seqlens, block_size=DEFAULT_BLOCK_SIZE, seed=SEED_BLOCK_TABLE, num_blocks=0):
    """创建 block table（移植 QFMLA create_block_table 语义）。

    num_blocks < 逻辑块数：物理块复用（随机重复）；
    num_blocks > 逻辑块数：随机打乱 + 额外未用页；
    num_blocks == 0：恰好逻辑块数，随机打乱。
    返回 int32 (B, max_blocks)，未用槽位 -1。
    """
    block_num_per_batch = [math.ceil(int(s) / block_size) for s in cache_seqlens]
    total_blocks = sum(block_num_per_batch)
    max_blocks = max(block_num_per_batch) if block_num_per_batch else 0
    rng = np.random.default_rng(seed)
    if num_blocks != 0 and num_blocks < total_blocks:
        block_idx_list = rng.integers(0, num_blocks, size=total_blocks, dtype=np.int32)
    elif num_blocks != 0 and num_blocks > total_blocks:
        block_idx_list = rng.permutation(np.arange(num_blocks, dtype=np.int32))
    else:
        block_idx_list = rng.permutation(np.arange(total_blocks, dtype=np.int32))
    block_table = np.full((len(cache_seqlens), max_blocks), -1, dtype=np.int32)
    idx = 0
    for b, cnt in enumerate(block_num_per_batch):
        block_table[b, :cnt] = block_idx_list[idx:idx + cnt]
        idx += cnt
    return block_table


def poison_cache(num_blocks, block_size=DEFAULT_BLOCK_SIZE):
    """全 0xFF 毒化 cache (Bn, Bs, 1, 400)：未用页/页尾保持毒化值。"""
    return np.full((num_blocks, block_size, 1, ROW_BYTES), 0xFF, dtype=np.uint8)


def token_slots(cache_seqlens, block_table, block_size=DEFAULT_BLOCK_SIZE):
    """每 batch 有效 token 的物理槽位列表：slot = block_id * block_size + 页内偏移。"""
    slots = []
    for b, length in enumerate(cache_seqlens):
        length = int(length)
        cnt = math.ceil(length / block_size)
        ids = [int(block_table[b, j]) for j in range(cnt)]
        slots.append([ids[t // block_size] * block_size + t % block_size for t in range(length)])
    return slots


def scatter_rows(cache, rows, slots):
    """按物理槽位写入行（原地）。rows (T, 400)，slots 长度 T。"""
    flat = cache.reshape(-1, ROW_BYTES)
    flat[np.asarray(slots, dtype=np.intp)] = rows
    return cache


def build_combine_cache_from_payload(
    ckv_fp4, krope_bf16, e8m0, cache_seqlens, block_table,
    block_size=DEFAULT_BLOCK_SIZE, num_blocks=0,
):
    """策略 A 入口：逻辑 token 的 (B, S_max, ...) payload → 毒化 + scatter 的 COMBINE cache。

    ckv_fp4 (B, S_max, 256) uint8；krope_bf16 (B, S_max, 64)；e8m0 (B, S_max, 16)。
    仅写入各 batch 前 cache_seqlens[b] 个 token，其余页/页尾保持 0xFF 毒化。
    """
    logical_blocks = sum(math.ceil(int(s) / block_size) for s in cache_seqlens)
    pool = int(num_blocks) if num_blocks else logical_blocks
    cache = poison_cache(pool, block_size)
    slots_all = token_slots(cache_seqlens, block_table, block_size)
    for b, length in enumerate(cache_seqlens):
        length = int(length)
        if length <= 0:
            continue
        rows = assemble_combine_rows(
            ckv_fp4[b, :length], krope_bf16[b, :length], e8m0[b, :length]
        )
        scatter_rows(cache, rows, slots_all[b])
    return cache


def build_combine_cache_from_bf16(
    ckv_bf16, krope_bf16, cache_seqlens, block_table,
    block_size=DEFAULT_BLOCK_SIZE, num_blocks=0, use_ml_dtypes=None,
):
    """策略 B 入口：BF16 ckv (B, S_max, 512) → quantize_mxfp4_block32 → COMBINE cache。"""
    ckv_bf16 = np.asarray(ckv_bf16, dtype=np.float32)
    payload, e8m0 = quantize_pack_row(ckv_bf16, use_ml_dtypes=use_ml_dtypes)
    return build_combine_cache_from_payload(
        payload, krope_bf16, e8m0, cache_seqlens, block_table, block_size, num_blocks
    )


def gather_kv_rows(cache, block_table, cache_seqlens, block_size=DEFAULT_BLOCK_SIZE):
    """按 block_table 收集各 batch 有效 token 的原始 400B 行，返回 list[(len_b, 400)]。"""
    flat = cache.reshape(-1, ROW_BYTES)
    return [flat[np.asarray(s, dtype=np.intp)].copy() if s else np.zeros((0, ROW_BYTES), np.uint8)
            for s in token_slots(cache_seqlens, block_table, block_size)]


def gather_kv(cache, block_table, cache_seqlens, block_size=DEFAULT_BLOCK_SIZE):
    """收集并反量化：返回 list[(ckv_hat (len_b,512), krope (len_b,64))]。"""
    out = []
    for rows in gather_kv_rows(cache, block_table, cache_seqlens, block_size):
        if rows.shape[0] == 0:
            out.append((np.zeros((0, CKV_DIM), np.float32), np.zeros((0, KROPE_DIM), np.float32)))
        else:
            out.append(decode_combine_rows(rows))
    return out


# ====================================================================================================
# common/C4A16-qfmla_a16c4_golden.py
# ====================================================================================================
# MLA A16C4 (quant_mode=2) FIA golden：global 整行 + sectioned 分段两档。
# 
# 改造自 attention/quant_flash_mla/tests/pytest/common/qfmla_golden.py
# （_fp8_fullquant_mla_golden_sectioned / get_qfmla_section_info / generate_data，
# 复制改造，不就地修改仓内原件）。
# 
# 与 FP8 版的关键差异（测试方案 §4.3 / 开发说明书 §7.3）：
#   - Q BF16 直通，q_descale/k_descale=None，S=Q@K^T 后仅乘 softmax_scale；
#   - KV 从 COMBINE 400B 行反量化（E2M1_LUT×2^(e8m0-127)，BF16 精确）；
#   - P = bf16(exp(S-max))（RNE，无 448/FP8 量化）；acc/sum fp32；
#   - O = bf16(acc/sum)；LSE = m + ln(sum)（fp32）；空行 O=0 / LSE=+inf；
#   - 分段由真实 metadata 算子解码（SInner=128, M=64），FD 段间合并保留整数指数差
#     （直接 exp(m_old-m_new)，不做 exp2/log2 往返）；
#   - NPU/metadata 不可用时降级 global 整行 golden 并告警。
# 
# NPU 依赖（torch_npu / cann_ops_transformer）全部延迟导入，CPU 阶段可离线运行。
# -*- coding: utf-8 -*-




# ---------------- 契约常量 ----------------
D = 576
D_V = 512
N_KV = 1
QUANT_MODE = 2                 # MLA_A16C4_MXFP4_PERBLOCK32
BLOCK_SIZE = 128
M_BASE_DEFAULT = 64            # kernel Q_BLOCK
S2_BASE_DEFAULT = 128          # kernel SInner
LAYOUT_KV = "PA_COMBINE_C4"
EPSILON = 1e-20
MIN_VALUE = -3.402823466e38

# 独立种子（沿用 QFMLA 约定 + QFA 致敬种子）
SEED_Q = 54
SEED_K = 3
SEED_FP4 = 421


def get_softmax_scale(p):
    s = p.get("softmax_scale")
    return float(s) if s is not None else 1.0 / math.sqrt(D)


# ---------------- NPU 延迟导入 ----------------
def _import_npu_ops():
    """返回 (quant_flash_mla, quant_flash_mla_metadata)，不可用返回 (None, None)。"""
    try:
        import torch_npu  # noqa: F401  pylint: disable=unused-import
    except ImportError:
        return None, None
    try:
        from cann_ops_transformer.ops import quant_flash_mla, quant_flash_mla_metadata
        return quant_flash_mla, quant_flash_mla_metadata
    except ImportError:
        try:
            from cann_ops_transformer_qfmla.ops.attention.quant_flash_mla import (
                quant_flash_mla, quant_flash_mla_metadata,
            )
            return quant_flash_mla, quant_flash_mla_metadata
        except ImportError:
            return None, None


def npu_available():
    try:
        import torch_npu  # noqa: F401
        return bool(torch.npu.is_available())
    except Exception:  # pylint: disable=broad-except
        return False


# ---------------- 数据生成（策略 A/B，独立 Generator） ----------------
def _gen_bf16_amp(gen, shape, amp_shape, lo, hi):
    """base×per-token 幅度结构（沿用 QFMLA generate_data 模式），输出 BF16。"""
    amp_hi = max(abs(lo), abs(hi))
    amp_lo = max(amp_hi * 0.01, 1e-8)
    log_amps = torch.empty(amp_shape, dtype=torch.float32).uniform_(
        math.log10(amp_lo), math.log10(amp_hi), generator=gen
    )
    token_amps = torch.pow(10.0, log_amps)
    base = torch.empty(shape, dtype=torch.float32).uniform_(-1.0, 1.0, generator=gen)
    raw = base * token_amps
    normed = (raw + amp_hi) / (2.0 * amp_hi)
    return (lo + normed * (hi - lo)).to(torch.bfloat16)


def _inject_special(ckv_bf16, kind):
    """L5 特殊数值块注入：改写每 batch 第 0 个 token 的前若干 32 通道块。"""
    x = ckv_bf16.float().numpy().copy()
    rng = np.random.default_rng(7)
    for b in range(x.shape[0]):
        if x.shape[1] == 0:
            continue
        row = x[b, 0]
        if kind == "zero":
            row[:64] = 0.0
            row[32:64] = -0.0
        elif kind == "denormal":
            bits = rng.integers(1, 0x80, size=64, dtype=np.uint16)
            row[:64] = bits_to_bf16_f32(bits)
        elif kind == "clip":
            row[:32] = bf16_round(rng.uniform(6.1, 7.9, size=32).astype(np.float32))
            row[0] = 7.5
        elif kind == "midpoint":
            ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], np.float32)
            row[:32] = np.resize(ties, 32)
            row[32:64] = -np.resize(ties, 32)
        elif kind == "nan_inf":
            row[0] = np.nan
            row[1] = np.inf
            row[32] = -np.inf
        else:
            raise ValueError(f"未知特殊块类型: {kind}")
        x[b, 0] = row
    return torch.from_numpy(x).to(torch.bfloat16)


def generate_data(p):
    """生成 A16C4 输入（CPU torch 张量，NPU 阶段再搬运）。

    策略 A：ckv payload randint(0,256) 全码点覆盖 + e8m0 randint(122,128) +
            krope/Q uniform(-1,1) BF16；
    策略 B：Q/ckv/krope base×幅度真实分布 BF16 → quantize_mxfp4_block32。
    分页：block_table 随机 shuffle + 额外 3 个毒化页 + 页尾 0xFF 毒化。
    """
    seed = int(p.get("seed", 0))
    gen_q = torch.Generator().manual_seed(seed + SEED_Q)
    gen_k = torch.Generator().manual_seed(seed + SEED_K)
    gen_fp4 = torch.Generator().manual_seed(seed + SEED_FP4)
    B, N = int(p["B"]), int(p["N_q"])
    seqlens = [int(s) for s in p["cache_seqlens"]]
    store_lens = [int(s) for s in p.get("q_store_lens", p["seqused_q"])]
    T = sum(store_lens)
    S_max = max(seqlens) if seqlens and max(seqlens) > 0 else 1
    bs = int(p.get("block_size", BLOCK_SIZE))
    strategy = p.get("strategy", "A")
    special = p.get("special")

    # Q：BF16 (T, N, 576) TND
    if strategy == "A":
        q = torch.empty((T, N, D), dtype=torch.float32).uniform_(-1.0, 1.0, generator=gen_q).to(torch.bfloat16)
    else:
        q = _gen_bf16_amp(gen_q, (T, N, D), (T, N, 1), -1.0, 1.0)

    ckv_bf16 = krope_bf16 = None
    if strategy == "A" and special is None:
        ckv_fp4 = torch.randint(0, 256, (B, S_max, CKV_BYTES), dtype=torch.uint8, generator=gen_fp4).numpy()
        e8m0 = torch.randint(122, 129, (B, S_max, SCALE_BYTES), dtype=torch.uint8, generator=gen_fp4).numpy()
        krope = torch.empty((B, S_max, KROPE_DIM), dtype=torch.float32).uniform_(
            -1.0, 1.0, generator=gen_k).to(torch.bfloat16)
        krope_np = krope.float().numpy()
    else:
        # 策略 B（或特殊块注入）：真实分布 BF16 → 量化
        ckv = _gen_bf16_amp(gen_k, (B, S_max, CKV_DIM), (B, S_max, 1), -5.0, 5.0)
        krope = _gen_bf16_amp(gen_k, (B, S_max, KROPE_DIM), (B, S_max, 1), -1.0, 1.0)
        if special is not None:
            ckv = _inject_special(ckv, special)
        ckv_bf16, krope_bf16 = ckv, krope
        ckv_fp4, e8m0 = quantize_pack_row(ckv.float().numpy())
        krope_np = krope.float().numpy()

    # 分页：默认额外 3 个毒化页
    logical_blocks = sum(math.ceil(s / bs) for s in seqlens)
    num_blocks = int(p.get("num_blocks", 0)) or (logical_blocks + 3)
    bt = create_block_table(seqlens, bs, seed=seed + SEED_BLOCK_TABLE, num_blocks=num_blocks)
    cache = build_combine_cache_from_payload(ckv_fp4, krope_np, e8m0, seqlens, bt, bs, num_blocks)

    cu_q = np.concatenate([[0], np.cumsum(store_lens)]).astype(np.int32)
    valid = [int(s) for s in p["seqused_q"]]
    has_padding = any(a != b for a, b in zip(store_lens, valid))
    data = {
        "q": q.contiguous(),
        "k_cache": torch.from_numpy(np.ascontiguousarray(cache)),
        "block_table": torch.from_numpy(bt),
        "cache_seqlens": torch.tensor(seqlens, dtype=torch.int32),
        "cu_seqlens_q": torch.from_numpy(cu_q),
        "seqused_q": torch.tensor(valid, dtype=torch.int32) if has_padding else None,
        "params": dict(p),
    }
    if ckv_bf16 is not None:
        # 策略 B 保留量化前 BF16 原始数据，供 L4 诊断基线
        data["ckv_bf16"] = ckv_bf16
        data["krope_bf16"] = krope_bf16
    return data


# ---------------- 输入解码 ----------------
def decode_inputs(data, p):
    """COMBINE cache → 每 batch K (len_b, 576) BF16（ckv 反量化精确 + krope 直通）。"""
    cache = data["k_cache"].numpy()
    bt = data["block_table"].numpy()
    seqlens = data["cache_seqlens"].tolist()
    bs = int(p.get("block_size", BLOCK_SIZE))
    kv_list = []
    for ckv_hat, krope in gather_kv(cache, bt, seqlens, bs):
        k = np.concatenate([ckv_hat, krope], axis=-1)
        kv_list.append(torch.from_numpy(np.ascontiguousarray(k)).to(torch.bfloat16))
    return kv_list


# ---------------- metadata 分段解码（移植 QFMLA） ----------------
_SECTION_CACHE = {}


def get_section_info(p):
    """调用真实 metadata 算子解码 (m_base, s2_base, segments)；失败降级 None（global）。"""
    key = (tuple(int(s) for s in p["seqused_q"]), tuple(int(s) for s in p["cache_seqlens"]),
           int(p["N_q"]), int(p.get("mask_mode", 0)), tuple(int(s) for s in p.get("q_store_lens", p["seqused_q"])))
    if key in _SECTION_CACHE:
        return _SECTION_CACHE[key]
    info = _build_section_info(p)
    _SECTION_CACHE[key] = info
    return info


def _build_section_info(p):
    _, meta_op = _import_npu_ops()
    if meta_op is None or not npu_available():
        logger.warning("[Section] metadata 算子/NPU 不可用, golden 降级为 global 整行语义")
        return None
    try:
        device_id = int(p.get("device_id", 0))
        torch.npu.set_device(device_id)
        seqlens = [int(s) for s in p["cache_seqlens"]]
        valid = [int(s) for s in p["seqused_q"]]
        store = [int(s) for s in p.get("q_store_lens", p["seqused_q"])]
        cu = np.concatenate([[0], np.cumsum(store)]).astype(np.int32)
        meta = meta_op(
            cache_seqlens=torch.tensor(seqlens, dtype=torch.int32, device="npu"),
            num_heads_q=int(p["N_q"]),
            num_heads_kv=N_KV,
            quant_mode=QUANT_MODE,
            cu_seqlens_q=torch.from_numpy(cu).to("npu"),
            seqused_q=torch.tensor(valid, dtype=torch.int32, device="npu"),
            max_seqlen_q=max(store),
            max_seqlen_kv=max(seqlens) if max(seqlens) > 0 else 1,
            head_dim_qk=D,
            head_dim_v=D_V,
            mask_mode=int(p.get("mask_mode", 0)),
            layout_q="TND",
        )
        torch.npu.synchronize()
        return _decode_sections(meta.contiguous().cpu().view(-1).tolist(), valid, seqlens, int(p["N_q"]))
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("[Section] metadata 调用/解码失败(%s), golden 降级为 global 整行语义", exc)
        return None


def _decode_sections(meta_flat, seqused_q, cache_seqlens, n_q):
    """解码 metadata: header[16] + FA区[section][aicNum][16]（N_kv=1, TND S1G 序）。"""
    META_SIZE = HEAD_SIZE = 16
    section_num = int(meta_flat[0])
    m_base = int(meta_flat[2])
    s2_base = int(meta_flat[3])
    aic_core_num = int(meta_flat[4])
    if section_num <= 0 or m_base <= 0 or s2_base <= 0:
        raise ValueError(f"invalid metadata header: section={section_num}, mBase={m_base}, s2Base={s2_base}")
    batch = len(cache_seqlens)
    group = n_q // N_KV
    m_blocks = [(int(seqused_q[b]) * group + m_base - 1) // m_base for b in range(batch)]
    s2_blocks = [(int(cache_seqlens[b]) + s2_base - 1) // s2_base for b in range(batch)]
    segments = [[[] for _ in range(m_blocks[b])] for b in range(batch)]
    for sec in range(section_num):
        for core in range(aic_core_num):
            base_idx = HEAD_SIZE + (sec * aic_core_num + core) * META_SIZE
            bn_s, m_s, s2_s, bn_e, m_e, s2_e = (int(v) for v in meta_flat[base_idx:base_idx + 6])
            if bn_s == bn_e and m_s == m_e and s2_s == s2_e:
                continue
            bn, mi, s2 = bn_s, m_s, s2_s
            steps = 0
            while (bn, mi, s2) != (bn_e, m_e, s2_e):
                steps += 1
                if steps > 100000000 or bn >= batch:
                    raise ValueError("metadata chunk walk 越界")
                row_end = s2_blocks[bn]
                m_end = m_blocks[bn]
                if mi >= m_end or row_end == 0:
                    mi += 1
                    s2 = 0
                    if mi >= m_end:
                        mi = 0
                        bn += 1
                    continue
                seg_end = min(s2_e, row_end) if (bn == bn_e and mi == m_e) else row_end
                if seg_end > s2:
                    segments[bn][mi].append((s2, seg_end))
                if seg_end >= row_end:
                    mi += 1
                    s2 = 0
                    if mi >= m_end:
                        mi = 0
                        bn += 1
                else:
                    s2 = seg_end
    for bn in range(batch):
        for mi in range(m_blocks[bn]):
            cover = sum(bb - aa for aa, bb in segments[bn][mi])
            if cover != s2_blocks[bn]:
                raise ValueError(f"bn={bn} m={mi} 分段覆盖 {cover} != {s2_blocks[bn]}")
    return m_base, s2_base, segments


def _global_section_info(p):
    """global 档：每 (b, m-block) 单段覆盖全部 KV（单核 online softmax 语义）。"""
    seqlens = [int(s) for s in p["cache_seqlens"]]
    valid = [int(s) for s in p["seqused_q"]]
    group = int(p["N_q"])
    m_base, s2_base = M_BASE_DEFAULT, S2_BASE_DEFAULT
    segments = []
    for b, kv_len in enumerate(seqlens):
        m_blocks = (valid[b] * group + m_base - 1) // m_base
        s2_blocks = (kv_len + s2_base - 1) // s2_base
        seg = [(0, s2_blocks)] if s2_blocks > 0 else []
        segments.append([list(seg) for _ in range(m_blocks)])
    return m_base, s2_base, segments


# ---------------- 分段 golden（门限层） ----------------
def a16c4_golden_sectioned(q, kv_list, p, section_info):
    """按 kernel 分段调度模拟 online softmax（fp32）+ P BF16 cast + FD 合并。

    q: BF16 (T, N, 576) TND；kv_list[b]: BF16 (len_b, 576)。
    返回 (O BF16 (T,N,512), LSE fp32 (N,T))。
    """
    m_base, s2_base, segments = section_info
    B, N = int(p["B"]), int(p["N_q"])
    valid = [int(s) for s in p["seqused_q"]]
    seqlens = [int(s) for s in p["cache_seqlens"]]
    store = [int(s) for s in p.get("q_store_lens", p["seqused_q"])]
    cu = np.concatenate([[0], np.cumsum(store)]).astype(np.int64)
    mask_mode = int(p.get("mask_mode", 0))
    scale = get_softmax_scale(p)
    group = N // N_KV

    T = int(q.shape[0])
    result = torch.zeros((T, N, D_V), dtype=torch.float32)
    lse = torch.full((N, T), float("inf"), dtype=torch.float32)

    for b in range(B):
        q_len, kv_len = valid[b], seqlens[b]
        if q_len == 0:
            continue
        k_bn = kv_list[b].float()
        v_bn = k_bn[:, :D_V]
        for mi, segs in enumerate(segments[b]):
            r0 = mi * m_base
            r1 = min((mi + 1) * m_base, q_len * group)
            if r1 <= r0:
                continue
            rows = torch.arange(r0, r1)
            # TND m 轴 S1G 序: row = s1*group + g（N_kv=1 → head=g）
            s1_idx = rows // group
            head_idx = rows % group
            q_sel = q[cu[b] + s1_idx, head_idx, :].float()

            o_g = torch.zeros((r1 - r0, D_V), dtype=torch.float32)
            s_g = torch.zeros((r1 - r0, 1), dtype=torch.float32)
            m_g = torch.full((r1 - r0, 1), MIN_VALUE, dtype=torch.float32)

            for blk_a, blk_b in segs:
                o = torch.zeros_like(o_g)
                s = torch.zeros_like(s_g)
                mx = torch.full_like(m_g, MIN_VALUE)
                for j in range(blk_a, blk_b):
                    lo = j * s2_base
                    kj = k_bn[lo:lo + s2_base]
                    vj = v_bn[lo:lo + s2_base]
                    n_col = kj.shape[0]
                    if n_col == 0:
                        continue
                    # bmm1: BF16×BF16 → fp32 累加（输入值域 BF16 精确）
                    sij = torch.matmul(q_sel, kj.transpose(0, 1))
                    sij = sij * scale  # 仅此一个因子（无 q/k descale）
                    cols = torch.arange(lo, lo + n_col)
                    col_mask = cols >= kv_len
                    if mask_mode == 3:
                        causal = cols[None, :] > (s1_idx[:, None] + kv_len - q_len)
                        col_mask = col_mask[None, :] | causal
                    sij = sij.masked_fill(col_mask, float("-inf"))

                    m_block, _ = torch.max(sij, dim=-1, keepdims=True)
                    mx_old = mx.clone()
                    mx_new = torch.maximum(m_block, mx)
                    upd = torch.exp(mx_old - mx_new)
                    upd = torch.where(mx_old <= MIN_VALUE, torch.zeros_like(upd), upd)
                    pij = torch.exp(sij - mx_new)
                    pij = torch.where(sij == float("-inf"), torch.zeros_like(pij), pij)
                    # softmax sum 在 fp32 exp 域累加（cast 前，与 kernel 向量域一致）
                    s_blk = torch.sum(pij, dim=-1, keepdims=True)
                    # ★ P cast BF16（RNE），替代 FP8×448；bmm2 fp32 累加
                    pij_bf16 = pij.to(torch.bfloat16).float()
                    o = o * upd + torch.matmul(pij_bf16, vj)
                    s = s * upd + s_blk
                    mx = mx_new
                # FD 段间合并：直接 exp(m_old-m_new) 保留整数指数差，无 exp2/log2 往返
                mg_new = torch.maximum(m_g, mx)
                sc_g = torch.exp(m_g - mg_new)
                sc_g = torch.where(m_g <= MIN_VALUE, torch.zeros_like(sc_g), sc_g)
                sc_s = torch.exp(mx - mg_new)
                sc_s = torch.where(mx <= MIN_VALUE, torch.zeros_like(sc_s), sc_s)
                o_g = o_g * sc_g + o * sc_s
                s_g = s_g * sc_g + s * sc_s
                m_g = mg_new

            all_masked = (m_g <= MIN_VALUE).squeeze(-1)
            denom = s_g + EPSILON
            res_rows = o_g / denom
            res_rows = torch.where(all_masked[:, None], torch.zeros_like(res_rows), res_rows)
            g_rows = cu[b] + s1_idx
            result[g_rows, head_idx, :] = res_rows
            lse_rows = torch.where(
                all_masked,
                torch.full_like(all_masked, float("inf"), dtype=torch.float32),
                (m_g + torch.log(denom)).squeeze(-1),
            )
            lse[head_idx, g_rows] = lse_rows
    return result.to(torch.bfloat16).contiguous(), lse.contiguous()


def a16c4_golden(data, p, section_info=None):
    """门限 golden 入口：section_info=None 时降级 global 整行档。"""
    kv_list = decode_inputs(data, p)
    if section_info is None:
        section_info = _global_section_info(p)
    return a16c4_golden_sectioned(data["q"], kv_list, p, section_info)


# ---------------- L4 诊断参考 ----------------
def fp64_reference(data, p):
    """fp64 普通 attention（不量化 P、不分段），仅诊断，不作放行门限。"""
    kv_list = decode_inputs(data, p)
    q = data["q"]
    B, N = int(p["B"]), int(p["N_q"])
    valid = [int(s) for s in p["seqused_q"]]
    seqlens = [int(s) for s in p["cache_seqlens"]]
    store = [int(s) for s in p.get("q_store_lens", p["seqused_q"])]
    cu = np.concatenate([[0], np.cumsum(store)]).astype(np.int64)
    mask_mode = int(p.get("mask_mode", 0))
    scale = get_softmax_scale(p)
    T = int(q.shape[0])
    out = torch.zeros((T, N, D_V), dtype=torch.float64)
    lse = torch.full((N, T), float("inf"), dtype=torch.float64)
    for b in range(B):
        q_len, kv_len = valid[b], seqlens[b]
        if q_len == 0 or kv_len == 0:
            continue
        k = kv_list[b].double()
        for h in range(N):
            qs = q[cu[b]:cu[b] + q_len, h, :].double()
            sij = qs @ k.transpose(0, 1) * scale
            if mask_mode == 3:
                cols = torch.arange(kv_len)
                rows = torch.arange(q_len)
                sij = sij.masked_fill(cols[None, :] > (rows[:, None] + kv_len - q_len), float("-inf"))
            m = sij.max(dim=-1, keepdims=True).values
            fully = m.squeeze(-1) == float("-inf")
            pmat = torch.exp(sij - m)
            pmat = torch.where(torch.isinf(sij) & (sij < 0), torch.zeros_like(pmat), pmat)
            denom = pmat.sum(dim=-1, keepdims=True)
            o = (pmat @ k[:, :D_V]) / denom.clamp_min(1e-300)
            o = torch.where(fully[:, None], torch.zeros_like(o), o)
            out[cu[b]:cu[b] + q_len, h, :] = o
            lse[h, cu[b]:cu[b] + q_len] = torch.where(
                fully, torch.full_like(fully, float("inf"), dtype=torch.float64),
                (m + torch.log(denom.clamp_min(1e-300))).squeeze(-1))
    return out, lse


def bf16_baseline(data, p):
    """量化前 BF16 原始数据基线（策略 B），走 global 档同一 attention 语义。"""
    if "ckv_bf16" not in data:
        raise ValueError("bf16_baseline 需要策略 B 数据（保留量化前 ckv/krope）")
    seqlens = [int(s) for s in p["cache_seqlens"]]
    kv_list = []
    for b, length in enumerate(seqlens):
        k = torch.cat([data["ckv_bf16"][b, :length], data["krope_bf16"][b, :length]], dim=-1)
        kv_list.append(k.contiguous())
    return a16c4_golden_sectioned(data["q"], kv_list, p, _global_section_info(p))


# ---------------- NPU 调用 ----------------
def call_npu(data, p, device_id=0):
    """quant_mode=2 / layout_kv=PA_COMBINE_C4 / descale=None 的 NPU 调用。"""
    fa_op, meta_op = _import_npu_ops()
    if fa_op is None:
        raise RuntimeError("cann_ops_transformer 不可用，无法执行 NPU 阶段")
    torch.npu.set_device(int(device_id))
    dev = torch.device("npu", int(device_id))
    q = data["q"].to(dev)
    k_cache = data["k_cache"].to(dev)
    bt = data["block_table"].to(dev)
    seqlens_t = data["cache_seqlens"].to(dev)
    cu_t = data["cu_seqlens_q"].to(dev)
    store = [int(s) for s in p.get("q_store_lens", p["seqused_q"])]
    # pybind 绑定要求 seqused_q 为 Tensor；缺省时传存储长度全有效张量（语义等价于无 padding）
    sq_t = data["seqused_q"].to(dev) if data["seqused_q"] is not None else torch.tensor(
        store, dtype=torch.int32, device=dev)
    seqlens = [int(s) for s in p["cache_seqlens"]]
    metadata = None
    if meta_op is not None:
        metadata = meta_op(
            cache_seqlens=seqlens_t, num_heads_q=int(p["N_q"]), num_heads_kv=N_KV,
            quant_mode=QUANT_MODE, cu_seqlens_q=cu_t, seqused_q=sq_t,
            max_seqlen_q=max(store), max_seqlen_kv=max(seqlens) if max(seqlens) > 0 else 1,
            head_dim_qk=D, head_dim_v=D_V, mask_mode=int(p.get("mask_mode", 0)), layout_q="TND",
        )
    # mask_mode=3 须传真实 causal mask 张量（约定同原始 QFMLA：triu(ones,1) int8，1=掩码）
    mask_t = None
    if int(p.get("mask_mode", 0)) == 3:
        mask_t = torch.triu(torch.ones(2048, 2048, dtype=torch.bool), diagonal=1).to(torch.int8).to(dev)

    def _invoke():
        return fa_op(
            q, k_cache, None, None, bt, seqlens_t, QUANT_MODE,
            cu_seqlens_q=cu_t, seqused_q=sq_t, attn_mask=mask_t, metadata=metadata,
            head_dim_v=D_V, softmax_scale=get_softmax_scale(p),
            mask_mode=int(p.get("mask_mode", 0)),
            max_seqlen_q=max(store), max_seqlen_kv=max(seqlens) if max(seqlens) > 0 else 1,
            layout_q="TND", layout_kv=LAYOUT_KV, layout_out="TND",
            return_softmax_lse=bool(p.get("return_softmax_lse", True)),
        )

    if int(p.get("graph_path", 0)) == 7:
        # aclgraph 路径：warmup 后捕获整图，replay 取静态输出（沿用 QFMLA graph_path 语义）
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            for _ in range(2):
                _invoke()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            out, lse = _invoke()
        graph.replay()
    else:
        out, lse = _invoke()
    torch.npu.synchronize()
    return out.cpu(), lse.cpu()


# ====================================================================================================
# common/C4A16-prolog_c4_golden.py
# ====================================================================================================
# MlaPrologV3 C4 量化 golden（L1 逐 bit 层）。
# 
# 量化部分逐 bit：quantize_mxfp4_block32(ckv_bf16) 的 nibble/e8m0 与设备 scatter 后
# cache 行解码完全相等；krope BF16 逐 bit；COMBINE 偏移 256/384；scatter 位置按
# cacheIndex（slot = block_id*block_size + 页内偏移）；未写页保持毒化值。
# 
# 两档（测试方案 §4.2）：
#   (a) 直接注入 ckv（绕过 matmul/RmsNorm）→ 逐 bit 放行门限；
#   (b) 全链路（matmul→RmsNormCkv→RoPE→量化）→ 宽松档：e8m0 相等且码字差 ≤1 格
#       占比 ≥99.9%（仅参考，RmsNorm bf16 末位差可致码字差 1 格）。
# 
# prolog 设备接口：cann_ops_transformer mla_prolog（kv_cache_quant_mode=4,
# tile_size=32, ckvkr_repo_mode=1, quant_scale_repo_mode=1, cache_mode="PA_BSND"）。
# NPU 依赖延迟导入。
# -*- coding: utf-8 -*-




KV_QUANT_MODE_C4 = 4
TILE_SIZE_C4 = 32
SEED_CKV = 3
SEED_KROPE = 54
SEED_INDEX = 1234


# ---------------- 数据生成 ----------------
def make_ckv(kind, shape, gen):
    """按数据类型生成 BF16 ckv（float32 值域 BF16 精确）。"""
    rng = np.random.default_rng(int(gen.initial_seed()) % (2**32))
    if kind == "normal":
        amp = torch.pow(10.0, torch.empty(shape[:-1] + (1,)).uniform_(-2.0, 0.7, generator=gen))
        x = torch.empty(shape).normal_(generator=gen) * amp
    elif kind == "uniform":
        x = torch.empty(shape).uniform_(-1.0, 1.0, generator=gen)
    elif kind == "zero":
        x = torch.zeros(shape)
        x[..., 0::2] = -0.0
    elif kind == "denormal":
        bits = rng.integers(0, 0x80, size=shape, dtype=np.uint16)
        bits |= (rng.integers(0, 2, size=shape, dtype=np.uint16) << 15)
        x = torch.from_numpy(bits_to_bf16_f32(bits).copy())
    elif kind == "clip":
        x = torch.empty(shape).uniform_(-7.9, 7.9, generator=gen)
        x[..., 0] = 7.5  # 保证每块 max 归一化后落 (6,8)
    elif kind == "midpoint":
        ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
        x = ties.repeat(math.ceil(shape[-1] / 7))[..., :shape[-1]].expand(shape).clone()
        x[..., 1::2] *= -1
    elif kind == "nan_inf":
        x = torch.empty(shape).uniform_(-1.0, 1.0, generator=gen)
        x[..., 0] = float("nan")
        x[..., 1] = float("inf")
        x[..., 32] = float("-inf")
    else:
        raise ValueError(f"未知 ckv 数据类型: {kind}")
    return x.to(torch.bfloat16)


def generate_prolog_data(p):
    """L1 注入档数据：ckv/krope BF16 + cacheIndex 槽位 + 毒化 cache 池。"""
    T = int(p["T"])
    bs = int(p.get("block_size", 128))
    gen_ckv = torch.Generator().manual_seed(int(p.get("seed", 0)) + SEED_CKV)
    gen_kr = torch.Generator().manual_seed(int(p.get("seed", 0)) + SEED_KROPE)
    ckv = make_ckv(p.get("data_kind", "normal"), (T, CKV_DIM), gen_ckv)
    krope = torch.empty((T, KROPE_DIM)).uniform_(-1.0, 1.0, generator=gen_kr).to(torch.bfloat16)
    logical_blocks = math.ceil(T / bs)
    num_blocks = int(p.get("num_blocks", 0)) or (logical_blocks + 3)
    gen_idx = torch.Generator().manual_seed(int(p.get("seed", 0)) + SEED_INDEX)
    if p.get("index_kind", "seq") == "shuffle":
        slots = torch.randperm(T, generator=gen_idx).to(torch.int32)
    else:
        slots = torch.arange(T, dtype=torch.int32)
    return {
        "ckv_bf16": ckv,
        "krope_bf16": krope,
        "cache_index": slots,          # 每 token 物理槽位（block_id*bs+off）
        "num_blocks": num_blocks,
        "block_size": bs,
        "params": dict(p),
    }


# ---------------- (a) 注入档 golden：量化 + scatter ----------------
def prolog_quant_golden(data):
    """ckv/krope → quantize_mxfp4_block32 → COMBINE 行 → 按 cacheIndex scatter。"""
    p = data["params"]
    ckv = data["ckv_bf16"].float().numpy()
    krope = data["krope_bf16"].float().numpy()
    fp4, e8m0 = quantize_pack_row(ckv)
    rows = assemble_combine_rows(fp4, krope, e8m0)
    cache = poison_cache(int(data["num_blocks"]), int(data["block_size"]))
    scatter_rows(cache, rows, data["cache_index"].numpy())
    return cache, rows


# ---------------- (b) 全链路 CPU 复现（宽松档） ----------------
def prolog_ckv_krope_cpu(token_x, weight_dkv_kr, gamma_ckv, eps=1e-5,
                         rope_sin=None, rope_cos=None):
    """token_x @ W_dkv_kr → split ckv/kr → RmsNormCkv → RoPE(kr)，BF16 容差复现。

    非量化部分允许 bf16 末位差（与 NPU 实现逐点舍入位置可能不同），
    量化比对走 compare_loose 宽松判据。
    """
    x = token_x.float() @ weight_dkv_kr.float()
    dkv = x.to(torch.bfloat16).float()
    ckv_raw, kr = dkv[:, :CKV_DIM], dkv[:, CKV_DIM:CKV_DIM + KROPE_DIM]
    var = ckv_raw.pow(2).mean(dim=-1, keepdim=True)
    ckv = (ckv_raw * torch.rsqrt(var + eps) * gamma_ckv.float()).to(torch.bfloat16)
    if rope_sin is not None and rope_cos is not None:
        half = KROPE_DIM // 2
        rot = torch.cat([-kr[:, half:], kr[:, :half]], dim=-1)
        kr = (kr * rope_cos.float() + rot * rope_sin.float()).to(torch.bfloat16)
    else:
        kr = kr.to(torch.bfloat16)
    return ckv, kr


# ---------------- 逐 bit / 宽松比对 ----------------
def compare_bitexact(dev_cache, golden_cache, written_slots=None):
    """L1 放行判据：整 cache 逐字节相等；失败时按字段给出差异统计。"""
    dev = np.asarray(dev_cache, dtype=np.uint8)
    ref = np.asarray(golden_cache, dtype=np.uint8)
    report = {"pass": False, "nibble_mismatch": 0, "e8m0_mismatch": 0,
              "krope_mismatch": 0, "poison_violation": 0}
    if dev.shape != ref.shape:
        report["error"] = f"shape mismatch {dev.shape} vs {ref.shape}"
        return report
    if np.array_equal(dev, ref):
        report["pass"] = True
        return report
    d_fp4, d_kr, d_e8 = split_combine_rows(dev.reshape(-1, ROW_BYTES))
    r_fp4, r_kr, r_e8 = split_combine_rows(ref.reshape(-1, ROW_BYTES))
    report["nibble_mismatch"] = int((unpack_fp4(d_fp4) != unpack_fp4(r_fp4)).sum())
    report["e8m0_mismatch"] = int((d_e8 != r_e8).sum())
    report["krope_mismatch"] = int((d_kr != r_kr).sum())
    if written_slots is not None:
        # 未写槽位必须保持 0xFF 毒化
        mask = np.ones(dev.reshape(-1, ROW_BYTES).shape[0], dtype=bool)
        mask[np.asarray(written_slots, dtype=np.intp)] = False
        report["poison_violation"] = int((dev.reshape(-1, ROW_BYTES)[mask] != 0xFF).sum())
    return report


def compare_loose(dev_cache, golden_cache, written_slots):
    """全链路宽松档：e8m0 相等且码字差 ≤1 格占比 ≥99.9%（仅参考）。"""
    dev = np.asarray(dev_cache, dtype=np.uint8).reshape(-1, ROW_BYTES)
    ref = np.asarray(golden_cache, dtype=np.uint8).reshape(-1, ROW_BYTES)
    slots = np.asarray(written_slots, dtype=np.intp)
    d_fp4, _, d_e8 = split_combine_rows(dev[slots])
    r_fp4, _, r_e8 = split_combine_rows(ref[slots])
    dn = unpack_fp4(d_fp4).astype(np.int32)
    rn = unpack_fp4(r_fp4).astype(np.int32)
    e8_ok = d_e8 == r_e8
    # 码字格点距离：符号码幅值索引差 ≤1（±0 视为同格）
    d_mag, r_mag = dn & 7, rn & 7
    d_sign, r_sign = (dn & 8) != 0, (rn & 8) != 0
    sign_ok = (d_sign == r_sign) | ((d_mag == 0) & (r_mag == 0))
    grid_ok = (np.abs(d_mag - r_mag) <= 1) & sign_ok
    total = dn.size
    rate = float((e8_ok.repeat(32, axis=-1) & grid_ok).sum()) / max(total, 1)
    return {"pass": rate >= 0.999, "rate": rate,
            "e8m0_equal_rate": float(e8_ok.sum()) / max(e8_ok.size, 1)}


# ---------------- NPU 调用（延迟导入） ----------------
def call_prolog_npu(data, p, device_id=0):
    """kv_cache_quant_mode=4 / tile_size=32 / COMBINE 的 prolog NPU 调用。

    注入档通过构造 token_x/权重使 RmsNorm 输出可控难度较大，设备侧放行门限
    以 UT/tikicpulib 注入为主；此处提供全链路调用入口（宽松档）。
    返回 scatter 后的 kv_cache（CPU numpy uint8）。
    """
    try:
        import torch_npu  # noqa: F401
        from cann_ops_transformer.ops import mla_prolog
    except ImportError as exc:
        raise RuntimeError(f"prolog NPU 依赖不可用: {exc}") from exc
    torch.npu.set_device(int(device_id))
    dev = torch.device("npu", int(device_id))
    T = int(p["T"])
    he = int(p.get("He", 7168))
    hckv = CKV_DIM
    dr = KROPE_DIM
    gen = torch.Generator().manual_seed(int(p.get("seed", 0)) + 1)
    token_x = torch.empty((T, he)).uniform_(-1, 1, generator=gen).to(torch.bfloat16).to(dev)
    w_dq = torch.empty((he, int(p.get("Hcq", 1536)))).uniform_(-0.02, 0.02, generator=gen).to(torch.bfloat16).to(dev)
    # weight_uq_qr 契约 (Hcq, N*(qk_nope_rank128+Dr64))；nope 秩由 w_uk 吸收至 512
    w_uq = torch.empty((int(p.get("Hcq", 1536)), int(p["N_q"]) * (128 + dr))).uniform_(
        -0.02, 0.02, generator=gen).to(torch.bfloat16).to(dev)
    # weight_uk 契约 (Nq, qk_nope_rank∈{128,192}, Hckv)；query nope 输出 = size(2)=512
    w_uk = torch.empty((int(p["N_q"]), 128, hckv)).uniform_(-0.02, 0.02, generator=gen).to(torch.bfloat16).to(dev)
    w_dkv = torch.empty((he, hckv + dr)).uniform_(-0.02, 0.02, generator=gen).to(torch.bfloat16).to(dev)
    gamma_cq = torch.ones(int(p.get("Hcq", 1536)), dtype=torch.bfloat16, device=dev)
    gamma_ckv = torch.ones(hckv, dtype=torch.bfloat16, device=dev)
    cache = torch.from_numpy(poison_cache(int(data["num_blocks"]), int(data["block_size"]))).to(dev)
    kr_cache = torch.empty(0, dtype=torch.bfloat16, device=dev)  # COMBINE: kr_cache 传空
    w_dq_nz = torch_npu.npu_format_cast(w_dq, 29)
    w_uq_nz = torch_npu.npu_format_cast(w_uq, 29)
    w_dkv_nz = torch_npu.npu_format_cast(w_dkv, 29)
    mla_prolog(
        token_x, w_dq_nz, w_uq_nz, w_uk, w_dkv_nz, gamma_cq, gamma_ckv,
        cache, kr_cache,
        cache_index=data["cache_index"].to(torch.int64).to(dev),
        cache_mode=p.get("cache_mode", "PA_BSND"),
        kv_cache_quant_mode=KV_QUANT_MODE_C4,
        ckvkr_repo_mode=1, quant_scale_repo_mode=1, tile_size=TILE_SIZE_C4,
    )
    torch.npu.synchronize()
    # 全链路档：CPU 侧用相同输入复现 ckv/krope 后量化
    ckv_cpu, krope_cpu = prolog_ckv_krope_cpu(
        token_x.cpu(), w_dkv.cpu(), gamma_ckv.cpu(),
        eps=float(p.get("rmsnorm_epsilon_ckv", 1e-5)),
    )
    ref_data = dict(data)
    ref_data["ckv_bf16"] = ckv_cpu
    ref_data["krope_bf16"] = krope_cpu
    golden_cache, _ = prolog_quant_golden(ref_data)
    return cache.cpu().numpy(), golden_cache
