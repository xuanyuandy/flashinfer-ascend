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
"""quant_flash_mla C4A16 精度用例集：L1 prolog / L2 主功能 / L3 长链 / L5 边界。

合并自 paramset_common + l1_prolog + l2_main + l3_chain + l5_edge。
"""
import itertools
import math
import os

# ====================================================================================================
# C4A16-paramset_common.py
# ====================================================================================================
# 参数集公共件：字段默认值 / 归一化 / 笛卡尔展开 / 命名（沿用 QFMLA PARAM_NAMES 风格）。
# -*- coding: utf-8 -*-

# 用例字段与默认值（A16C4 契约固定项不允许覆盖）
DEFAULTS = {
    "B": 1,
    "N_q": 16,
    "seqused_q": None,          # 有效 Q 长度 list[B]
    "q_store_lens": None,       # 存储 Q 长度 list[B]（默认=seqused_q）
    "cache_seqlens": None,      # KV 长度 list[B]
    "max_seqlen_q": 1,
    "max_seqlen_kv": 1024,
    "mask_mode": 0,
    "return_softmax_lse": True,
    "block_size": 128,
    "num_blocks": 0,            # 0=逻辑块数+3 毒化页
    "strategy": "A",
    "special": None,
    "seed": 0,
    "softmax_scale": None,      # None → 1/sqrt(576)
    "graph_path": 0,            # 0=eager, 7=aclgraph
    "D": 576,
    "D_V": 512,
    "quant_mode": 2,
    "input_layout": "TND",
    "kv_cache_layout": "PA_COMBINE_C4",
}


def normalize(p, idx=0):
    """填充默认值并推导 seqused_q/cache_seqlens/q_store_lens。"""
    q = dict(DEFAULTS)
    q.update({k: v for k, v in p.items() if v is not None or k in ("special", "softmax_scale")})
    B = int(q["B"])
    if q["seqused_q"] is None:
        q["seqused_q"] = [int(q["max_seqlen_q"])] * B
    if q["cache_seqlens"] is None:
        q["cache_seqlens"] = [int(q["max_seqlen_kv"])] * B
    if q["q_store_lens"] is None:
        q["q_store_lens"] = list(q["seqused_q"])
    q["seqused_q"] = [int(s) for s in q["seqused_q"]]
    q["cache_seqlens"] = [int(s) for s in q["cache_seqlens"]]
    q["q_store_lens"] = [int(s) for s in q["q_store_lens"]]
    if "name" not in q:
        q["name"] = make_name(q, idx)
    return q


def make_name(p, idx=0):
    """QFMLA 风格命名：Decode_A16C4_MXFP4_BF16_MLA_L0_<B>_<N>_<Sq>_<Skv>_..._TND_PA_COMBINE_lSE_<id>"""
    mode = "Decode" if max(p["q_store_lens"]) == 1 else "MTP"
    sq = max(p["q_store_lens"])
    skv = max(p["cache_seqlens"])
    mixed = "MIX" if len(set(p["cache_seqlens"])) > 1 else str(skv)
    pad = "_QPAD" if p["q_store_lens"] != p["seqused_q"] else ""
    lse = "lSE" if p.get("return_softmax_lse", True) else "noLSE"
    graph = "_GRAPH" if int(p.get("graph_path", 0)) else ""
    sp = f"_{p['special'].upper()}" if p.get("special") else ""
    return (f"{mode}_A16C4_MXFP4_BF16_MLA_L0_B{p['B']}_N{p['N_q']}_Sq{sq}_Skv{mixed}"
            f"_M{p.get('mask_mode', 0)}_{p.get('strategy', 'A')}{pad}{sp}{graph}_TND_PA_COMBINE_{lse}_{idx:04d}")


def expand(dims):
    """笛卡尔展开：dims 为 {字段: 取值列表}，返回 dict 生成器。"""
    keys = list(dims)
    for combo in itertools.product(*(dims[k] for k in keys)):
        yield dict(zip(keys, combo))


def logical_blocks(cache_seqlens, block_size=128):
    return sum(math.ceil(int(s) / block_size) for s in cache_seqlens)


# ====================================================================================================
# C4A16-paramset_l1_prolog.py
# ====================================================================================================
# L1 prolog 用例矩阵（测试方案 §7.2）。
# 
# T ∈ {1,7,128,512,2048}；cache_mode=PA_BSND（首期）；block_size=128；
# ckv 数据 ∈ {normal,uniform,zero,denormal,clip,nan_inf,midpoint}；
# cacheIndex ∈ {seq,shuffle}；stage ∈ {inject（逐bit门限，设备侧走UT）, fullchain（宽松档）}。
# 既有模式对照（kv_cache_quant_mode=0/1/3）由 L6 仓内原框架回归，此处仅占位标记。
# -*- coding: utf-8 -*-
TOKENS = [1, 7, 128, 512, 2048]
DATA_KINDS = ["normal", "uniform", "zero", "denormal", "clip", "nan_inf", "midpoint"]


def build_prolog_cases(scope="small", strategy=None, seed=0):
    cases = []
    for T in TOKENS:
        for kind in DATA_KINDS:
            for idx_kind in ("seq", "shuffle"):
                cases.append({
                    "name": f"Prolog_C4_MXFP4_T{T}_{kind}_{idx_kind}_PA_BSND_bs128_{len(cases):04d}",
                    "T": T, "data_kind": kind, "index_kind": idx_kind,
                    "cache_mode": "PA_BSND", "block_size": 128,
                    "stage": "inject", "seed": seed, "N_q": 16,
                })
    # 全链路宽松档（含 matmul/RmsNorm，允许 bf16 末位差）
    for T in (128, 512):
        for kind in ("normal", "uniform"):
            cases.append({
                "name": f"Prolog_C4_FULLCHAIN_T{T}_{kind}_PA_BSND_bs128_{len(cases):04d}",
                "T": T, "data_kind": kind, "index_kind": "seq",
                "cache_mode": "PA_BSND", "block_size": 128,
                "stage": "fullchain", "seed": seed, "N_q": 16,
            })
    if scope == "full":
        return cases
    # small 子集（≥10 例）：每类数据 × T 边界 + 乱序 + 全链路
    return [c for c in cases
            if (c["T"] in (1, 128, 2048) and c["index_kind"] == "seq")
            or (c["T"] == 7 and c["data_kind"] in ("normal", "midpoint"))
            or c["stage"] == "fullchain"]


# ====================================================================================================
# C4A16-paramset_l2_main.py
# ====================================================================================================
# L2 主矩阵参数集（测试方案 §7.1，策略 A，quant_mode=2，D=576/DV=512，block=128）。
# 
# 维度笛卡尔积后按约束裁剪（~600-900 项）：
#   Q_N ∈ {1,8,16,64,128}；max_seqlen_q ∈ {1,4,8,16}；batch ∈ {1,4,16,36}；
#   KV ∈ {1,3,127,128,129,256,513,1024,4096,32771,65536}；mask ∈ {0,3}；
#   lse ∈ {False,True}；执行路径 eager/aclgraph；变长 + seqused_q + Q padding。
# 裁剪规则（控制规模同时保留边界覆盖）：
#   - 短 KV{1,3,127,128,129}：B∈{1,4} 全 N/Sq；B=16 仅 KV≥127；B=36 仅 KV∈{127,128,129} 且 Sq=1；
#   - 中 KV{256,513,1024}：B∈{1,4}，N∈{1,16,128}，Sq∈{1,8}；
#   - 长 KV{4096,32771,65536}：B=1，Sq=1，mask=0，N∈{16,64,128}；
#   - mask=3 仅 Sq>1（Sq=1 causal 无掩码效果）；mask/lse 组合 (0,F)/(0,T)/(3,T)。
# -*- coding: utf-8 -*-

SHORT_KV = [1, 3, 127, 128, 129]
MID_KV = [256, 513, 1024]
LONG_KV = [4096, 32771, 65536]
HEADS = [1, 8, 16, 64, 128]
SQS = [1, 4, 8, 16]


def _combos(sq):
    # (mask_mode, return_softmax_lse)
    return [(0, False), (0, True)] if sq == 1 else [(0, True), (3, True)]


def _mk(B, N, sq, kv, mask, lse, strategy, seed, **kw):
    p = {"B": B, "N_q": N, "max_seqlen_q": sq, "max_seqlen_kv": kv,
         "mask_mode": mask, "return_softmax_lse": lse, "strategy": strategy, "seed": seed}
    p.update(kw)
    return p


def build_l2_cases(scope="small", strategy=None, seed=0):
    cases = []
    st = strategy or "A"
    # 短 KV
    for kv in SHORT_KV:
        for N in HEADS:
            for sq in SQS:
                for mask, lse in _combos(sq):
                    for B in (1, 4):
                        cases.append(_mk(B, N, sq, kv, mask, lse, st, seed))
                    if kv >= 127:
                        cases.append(_mk(16, N, sq, kv, mask, lse, st, seed))
                    if kv >= 127 and sq == 1:
                        cases.append(_mk(36, N, sq, kv, mask, lse, st, seed))
    # 中 KV
    for kv in MID_KV:
        for N in (1, 16, 128):
            for sq in (1, 8):
                for mask, lse in _combos(sq):
                    for B in (1, 4):
                        cases.append(_mk(B, N, sq, kv, mask, lse, st, seed))
    # 长 KV
    for kv in LONG_KV:
        for N in (16, 64, 128):
            for lse in (False, True):
                cases.append(_mk(1, N, 1, kv, 0, lse, st, seed))
    # 变长混合 batch + Q padding（存储长度 > 有效长度）
    varlen = [
        {"cache_seqlens": [1, 129, 513, 1024], "seqused_q": [1, 3, 0, 4], "q_store_lens": [2, 4, 1, 4]},
        {"cache_seqlens": [127, 128, 129, 0], "seqused_q": [1, 1, 1, 1], "q_store_lens": [1, 1, 1, 1]},
        {"cache_seqlens": [3, 513, 1024, 4096], "seqused_q": [4, 8, 0, 16], "q_store_lens": [4, 8, 2, 16]},
        {"cache_seqlens": [0, 0, 256, 256], "seqused_q": [1, 0, 8, 8], "q_store_lens": [1, 1, 8, 8]},
    ]
    for vl in varlen:
        for N in (16, 64):
            for mask in (0, 3):
                p = _mk(4, N, max(vl["q_store_lens"]), max(vl["cache_seqlens"]), mask, True, st, seed)
                p.update(vl)
                cases.append(p)
    # aclgraph 执行路径子集（decode 典型 shape）
    for N in (16, 64, 128):
        for kv in (1024, 4096):
            cases.append(_mk(4, N, 1, kv, 0, True, st, seed, graph_path=7))

    full = [normalize(p, i) for i, p in enumerate(cases)]
    if scope == "full":
        return full
    # small 子集（≥20 例）：N=16/B=1 边界 KV 全扫 + 变长 + B36 + 长 KV + graph
    small = [c for c in full
             if (c["N_q"] == 16 and c["B"] == 1 and max(c["cache_seqlens"]) in (1, 3, 127, 128, 129, 513, 1024, 4096)
                 and c["q_store_lens"] == c["seqused_q"] and max(c["q_store_lens"]) in (1, 8)
                 and not c.get("graph_path"))
             or (c["B"] == 36 and c["N_q"] == 16)
             or (c["q_store_lens"] != c["seqused_q"] and c["N_q"] == 16)
             or (c.get("graph_path") and c["N_q"] == 64)]
    return small


# ====================================================================================================
# C4A16-paramset_l3_chain.py
# ====================================================================================================
# L3 链路用例（测试方案 §7.3，策略 B：真实分布 → 量化 → 反量化 → 分段 attention）。
# 
# CPU 侧量化走 mxfp4_primitives（与 prolog 设备量化逐位对齐，T0 已标定）；
# 设备侧 prolog(quant_mode=4)→FIA(quant_mode=2) 真实链路在 NPU 环境由
# test_qfmla_a16c4 的策略 B 用例覆盖 FIA 段，prolog 段逐 bit 由 L1 保证。
# 每用例同时输出 L4 诊断指标（vs 量化前 BF16 基线，见 test_runner）。
# -*- coding: utf-8 -*-


def build_l3_cases(scope="small", strategy=None, seed=0):
    st = strategy or "B"
    cases = []
    # decode：B{1,4,16} × N{16,64,128} × KV{1024,4096,32771}
    for B in (1, 4, 16):
        for N in (16, 64, 128):
            for kv in (1024, 4096, 32771):
                if kv == 32771 and B > 4:
                    continue
                cases.append({"B": B, "N_q": N, "max_seqlen_q": 1, "max_seqlen_kv": kv,
                              "return_softmax_lse": True, "strategy": st, "seed": seed})
    # MTP：Q=4/8 × KV{32771,65536} × B{1,4}
    for sq in (4, 8):
        for kv in (32771, 65536):
            for B in (1, 4):
                cases.append({"B": B, "N_q": 64, "max_seqlen_q": sq, "max_seqlen_kv": kv,
                              "return_softmax_lse": True, "strategy": st, "seed": seed})
    # 混合 batch 不等长 + causal + LSE
    cases.append({"B": 4, "N_q": 64, "seqused_q": [1, 4, 8, 2],
                  "q_store_lens": [1, 4, 8, 4], "cache_seqlens": [129, 1024, 4096, 3],
                  "mask_mode": 3, "return_softmax_lse": True, "strategy": st, "seed": seed})
    full = [normalize(p, i) for i, p in enumerate(cases)]
    if scope == "full":
        return full
    return [c for c in full if c["B"] == 1 and c["N_q"] == 64] + full[-1:]


# ====================================================================================================
# C4A16-paramset_l5_edge.py
# ====================================================================================================
# L5 异常与边界专项（测试方案 §7.4）。
# -*- coding: utf-8 -*-


def build_l5_cases(scope="small", strategy=None, seed=0):
    st = strategy  # None → 用例自带策略
    raw = [
        # empty_kv：某 batch cache_seqlens=0 → O=0 / LSE=+inf 位置精确
        {"B": 2, "N_q": 16, "seqused_q": [1, 1], "cache_seqlens": [0, 256],
         "return_softmax_lse": True, "strategy": "A", "tag": "empty_kv"},
        # q_padding：存储 [5,2,3] 有效 [3,0,3]
        {"B": 3, "N_q": 16, "seqused_q": [3, 0, 3], "q_store_lens": [5, 2, 3],
         "cache_seqlens": [256, 256, 256], "return_softmax_lse": True, "strategy": "A", "tag": "q_padding"},
        # page_tail：KV=129/513 页尾毒化不被读取
        {"B": 1, "N_q": 16, "seqused_q": [1], "cache_seqlens": [129],
         "return_softmax_lse": True, "strategy": "A", "tag": "page_tail_129"},
        {"B": 1, "N_q": 16, "seqused_q": [1], "cache_seqlens": [513],
         "return_softmax_lse": True, "strategy": "A", "tag": "page_tail_513"},
        # full_mask_row：causal 下 Q>KV 的全掩码行
        {"B": 1, "N_q": 16, "seqused_q": [16], "cache_seqlens": [4], "mask_mode": 3,
         "return_softmax_lse": True, "strategy": "A", "tag": "full_mask_row"},
        # kv1：单 token 数值精确
        {"B": 1, "N_q": 128, "seqused_q": [1], "cache_seqlens": [1],
         "return_softmax_lse": True, "strategy": "A", "tag": "kv1"},
        # 毒化页：额外未用页（默认 +3）不影响输出（显式 num_blocks 复用场景）
        {"B": 2, "N_q": 16, "seqused_q": [1, 1], "cache_seqlens": [128, 128],
         "num_blocks": 8, "return_softmax_lse": True, "strategy": "A", "tag": "poison_pages"},
    ]
    # 特殊数值块专项（策略 B：真实 BF16 → 量化，注入首 token）
    for kind in ("zero", "denormal", "clip", "midpoint", "nan_inf"):
        raw.append({"B": 1, "N_q": 16, "seqused_q": [1], "cache_seqlens": [128],
                    "return_softmax_lse": True, "strategy": "B", "special": kind,
                    "tag": f"special_{kind}"})
    cases = []
    for i, p in enumerate(raw):
        if st is not None:
            p["strategy"] = st
        q = normalize(p, i)
        q["name"] = f"Edge_A16C4_{p['tag']}_{i:04d}"
        cases.append(q)
    return cases  # L5 全部为边界必测项，small/full 相同


# ====================================================================================================
# 用例集入口：环境变量选择规模/种子/单用例过滤（见 tests/README.md）
# ====================================================================================================
SCOPE = os.environ.get("C4A16_SCOPE", "full")
SEED = int(os.environ.get("C4A16_SEED", "0"))
CASE_ID = os.environ.get("C4A16_CASE_ID")


def _filter(cases):
    if CASE_ID:
        cases = [c for c in cases if CASE_ID in c["name"]]
    return cases


CASES_A16C4 = _filter(
    build_l2_cases(SCOPE, None, SEED)
    + build_l3_cases(SCOPE, None, SEED)
    + build_l5_cases(SCOPE, None, SEED)
)
CASES_PROLOG = _filter(build_prolog_cases(SCOPE, None, SEED))
