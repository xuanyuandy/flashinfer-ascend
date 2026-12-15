# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#

from dataclasses import dataclass

import catlass.tla as tla
import torch
import torch_npu
from catlass.tla.runtime import from_dlpack


@dataclass(frozen=True)
class GmmTilingParams:
    tm: tla.Constexpr[int] = 128
    experts: tla.Constexpr[int] = 28
    use_bf16: tla.Constexpr[bool] = False
    trim_tail: tla.Constexpr[bool] = False
    core_count: tla.Constexpr[int] = 32
    tn: tla.Constexpr[int] = 128
    tk: tla.Constexpr[int] = 128


@tla.kernel
def grouped_situ_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_sa: tla.Tensor,
    gm_sb: tla.Tensor,
    group_list: tla.Tensor,
    gm_y: tla.Tensor,
    gm_sy: tla.Tensor,
    _tiling: tla.Constexpr[GmmTilingParams],
    cumulative: tla.Constexpr[bool],
    beta: tla.Constexpr[float],
    linear_beta: tla.Constexpr[float],
) -> None:
    dtype_a = gm_a.ptr.dtype
    dtype_b = tla.Float8E4M3FN
    out_dtype = tla.Float8E4M3FN
    c0 = 0
    c1 = 1
    tm = _tiling.tm
    pinned = 18 if tm == 128 else 8
    streamed = 2 if tm == 128 else 4
    half = tm // 2
    sk = 128 // 32
    k_dim = gm_sa.origin_shape[1] * 32
    n_out = gm_y.origin_shape[1] * 4
    n_dim = n_out * 2
    group_cnt = group_list.origin_shape[0]
    k_groups = (k_dim + 32 - 1) // 32
    kg_half = (k_groups + 1) // 2
    kg_ru = kg_half * 2
    grid_n = (n_out + 128 - 1) // 128
    emax = 8
    clamp_value = 448.0
    l1panel = tla.allocate(4 * 33792, tla.Int8, tla.AddressSpace.l1, 512)
    l1a = tla.allocate((pinned + 2 * streamed) * tm * 128, dtype_a, tla.AddressSpace.l1, 512)
    l1sa = tla.allocate(28 * tm * sk, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a0 = tla.allocate(tm * 128, dtype_a, tla.AddressSpace.l0a, 1024)
    l0a1 = tla.allocate(tm * 128, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b_act0 = tla.allocate(128 * 256, dtype_b, tla.AddressSpace.l0b, 1024)
    l0b_act1 = tla.allocate(128 * 256, dtype_b, tla.AddressSpace.l0b, 1024)
    l0c_act = tla.allocate(3 * tm * 128, tla.Float32, tla.AddressSpace.l0c, 1024)
    ub_act = tla.allocate(2 * half * 256, tla.Float32, tla.AddressSpace.ub, 256)
    ub_y = tla.allocate(half * 128 // 4, tla.Int32, tla.AddressSpace.ub, 256)
    ub_sy = tla.allocate(half * 8, tla.Int32, tla.AddressSpace.ub, 256)
    tail_buffer = tla.allocate(768, tla.Int32, tla.AddressSpace.ub, 256)
    c_layout = tla.make_layout_with_tag((tm, 128), tla.Float32, tla.arch.L0Clayout)
    l0_ready = tla.flag("l0_top_ready", tla.pipes.MTE1, tla.pipes.CUBE)
    l0_ready_b = tla.flag("l0_bottom_ready", tla.pipes.MTE1, tla.pipes.CUBE)
    l0_free_p0 = tla.flag("l0_free_p0", tla.pipes.CUBE, tla.pipes.MTE1)
    l0_free_p1 = tla.flag("l0_free_p1", tla.pipes.CUBE, tla.pipes.MTE1)
    cf0 = tla.flag("acc_free0", tla.pipes.FIX, tla.pipes.CUBE)
    cf1 = tla.flag("acc_free1", tla.pipes.FIX, tla.pipes.CUBE)
    cf2 = tla.flag("acc_free2", tla.pipes.FIX, tla.pipes.CUBE)
    cr0 = tla.flag("acc_ready0", tla.pipes.CUBE, tla.pipes.FIX)
    cr1 = tla.flag("acc_ready1", tla.pipes.CUBE, tla.pipes.FIX)
    pf_free0 = tla.flag("pf_free0", tla.pipes.MTE1, tla.pipes.MTE2)
    pf_ready0 = tla.flag("pf_ready0", tla.pipes.MTE2, tla.pipes.MTE1)
    pf_free1 = tla.flag("pf_free1", tla.pipes.MTE1, tla.pipes.MTE2)
    pf_ready1 = tla.flag("pf_ready1", tla.pipes.MTE2, tla.pipes.MTE1)
    pf_free2 = tla.flag("pf_free2", tla.pipes.MTE1, tla.pipes.MTE2)
    pf_ready2 = tla.flag("pf_ready2", tla.pipes.MTE2, tla.pipes.MTE1)
    pf_free3 = tla.flag("pf_free3", tla.pipes.MTE1, tla.pipes.MTE2)
    pf_ready3 = tla.flag("pf_ready3", tla.pipes.MTE2, tla.pipes.MTE1)
    scale_free = tla.flag("activation_scale_free", tla.pipes.MTE1, tla.pipes.MTE2)
    pin_free = tla.flag("pin_free", tla.pipes.MTE1, tla.pipes.MTE2)
    a_slot0 = tla.flag("a_slot0", tla.pipes.MTE1, tla.pipes.MTE2)
    a_slot1 = tla.flag("a_slot1", tla.pipes.MTE1, tla.pipes.MTE2)
    ub_ready = tla.cross_flag("ub_ready")
    ub_free = tla.cross_flag("ub_free")
    mtx_ub_out = tla.mutex(resource="ub_out", id=0)
    with tla.cube():
        core_num = tla.arch.block_num()
        core_idx = tla.arch.block_idx()
        start_core_idx = c0
        m_start = c0
        saved_row = c0 - 1
        produced = c0
        tla.set_flag(cf0)
        tla.set_flag(cf1)
        tla.set_flag(cf2)

        tla.set_flag(scale_free)
        tla.set_flag(pin_free)
        tla.set_flag(a_slot0)
        tla.set_flag(a_slot1)
        tla.set_flag(pf_free0)
        tla.set_flag(pf_free1)
        tla.set_flag(pf_free2)
        tla.set_flag(pf_free3)
        tla.set_flag(l0_free_p0)
        tla.set_flag(l0_free_p1)
        for g in tla.range(c0, group_cnt, c1):
            current_m = group_list[g].to(tla.Int32)
            if tla.const_expr(cumulative):
                current_m = current_m - m_start
            if current_m > 0:
                zero = current_m - current_m
                grid_m = (current_m + tm - 1) // tm
                mn_blocks = grid_m * grid_n
                gm_a_g = tla.make_tensor(
                    gm_a.ptr + m_start * gm_a.stride[0],
                    tla.make_layout(
                        tla.make_shape(current_m, k_dim),
                        tla.make_stride(gm_a.stride[0], gm_a.stride[1]),
                        origin_shape=tla.make_shape(current_m, k_dim),
                        layoutTag=tla.arch.RowMajor,
                    ),
                )
                tla.make_tensor(
                    gm_sa.ptr + m_start * k_groups,
                    tla.make_layout(
                        tla.make_shape((1, current_m), (2, kg_half)),
                        tla.make_stride((zero, kg_ru), (1, 2)),
                        origin_shape=tla.make_shape(current_m, k_groups),
                        layoutTag=tla.arch.RowMajorMxScaleA,
                    ),
                )
                tla.make_tensor(
                    gm_b.ptr + g * n_dim * gm_b.stride[0],
                    tla.make_layout(
                        tla.make_shape(k_dim, n_dim),
                        tla.make_stride(1, k_dim),
                        origin_shape=tla.make_shape(k_dim, n_dim),
                        layoutTag=tla.arch.ColumnMajor,
                    ),
                )
                tla.make_tensor(
                    gm_sb.ptr + g * n_dim * k_groups,
                    tla.make_layout(
                        tla.make_shape((2, kg_half), (1, n_dim)),
                        tla.make_stride((1, 2), (zero, kg_ru)),
                        origin_shape=tla.make_shape(k_groups, n_dim),
                        layoutTag=tla.arch.ColMajorMxScaleB,
                    ),
                )
                base = start_core_idx
                limit = base + mn_blocks
                period = core_num * 21
                local_base = base % period - core_idx * 21
                if local_base < 0:
                    local_base = c0
                local_base = min(local_base, 21)
                local_limit = limit % period - core_idx * 21
                if local_limit < 0:
                    local_limit = c0
                local_limit = min(local_limit, 21)
                first = base // period * 21 + local_base
                last = limit // period * 21 + local_limit
                prefetched = False
                for owned in tla.range(first, last):
                    loop_idx = owned // 21 * period + core_idx * 21 + owned % 21 - base
                    block_row = loop_idx // grid_n
                    block_col = loop_idx % grid_n
                    gm_a_t = tla.tile_view(gm_a_g, tla.make_shape(tm, k_dim), tla.make_coord(block_row, c0))
                    k_tiles = (gm_a_t.origin_shape[1] + 128 - 1) // 128
                    sid0 = (produced * 2) % 3
                    sid1 = (produced * 2 + 1) % 3
                    ca = tla.make_tensor(l0c_act + sid0 * tm * 128, c_layout)
                    cb = tla.make_tensor(l0c_act + sid1 * tm * 128, c_layout)
                    fetch_next = owned + 1 < last and owned % 21 < 20 and block_col + 1 < grid_n
                    begin = c0
                    if prefetched:
                        begin = 1
                    for step in tla.range(begin, k_tiles + 1, c1):
                        if step < k_tiles or fetch_next:
                            kk = step
                            source_col = block_col
                            if step >= k_tiles:
                                kk = step - k_tiles
                                source_col = block_col + 1
                            local_rows = current_m - block_row * tm
                            local_rows = min(local_rows, tm)
                            if kk % 4 == 0:
                                tla.wait_flag(pf_free0)
                            elif kk % 4 == 1:
                                tla.wait_flag(pf_free1)
                            elif kk % 4 == 2:
                                tla.wait_flag(pf_free2)
                            elif kk % 4 == 3:
                                tla.wait_flag(pf_free3)
                            pl = tla.make_layout(
                                tla.make_shape(33792), tla.make_stride(1), layoutTag=tla.arch.VectorLayout
                            )
                            tile_id = g * 24 + source_col
                            physical = (
                                (
                                    ((tile_id // (21 * core_num) * 21 + tile_id % 21) * 4 + kk // 7) * core_num
                                    + tile_id // 21 % core_num
                                )
                                * 7
                                + kk % 7
                            ) * 33792
                            if tla.const_expr(_tiling.experts == 14):
                                physical = (tile_id * 28 + kk) * 33792
                            src = tla.make_tensor(gm_b.ptr + physical, pl)
                            dst = tla.make_tensor(l1panel + (kk % 4) * 33792, pl)
                            tla.copy(dst, src, cache_policy=tla.params.CachePolicy.DISABLE)
                            first_row = m_start + block_row * tm
                            if kk == 0 and step < k_tiles:
                                tla.wait_flag(pin_free)
                                tla.wait_flag(scale_free)
                                if first_row != saved_row:
                                    ga = tla.make_tensor(
                                        gm_a.ptr + first_row * k_dim + kk * 128,
                                        tla.make_layout(
                                            tla.make_shape(local_rows, pinned * 128),
                                            tla.make_stride(k_dim, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        ),
                                    )
                                    pa = tla.make_tensor(
                                        l1a + (0) * tm * 128,
                                        tla.make_layout_with_tag((tm, pinned * 128), dtype_a, tla.arch.zN),
                                    )
                                    tla.copy(
                                        tla.tile_view(
                                            pa, tla.make_shape(local_rows, pinned * 128), tla.make_coord(0, 0)
                                        ),
                                        ga,
                                    )
                                    scale_gm = tla.make_tensor(
                                        gm_sa.ptr + first_row * k_groups,
                                        tla.make_layout(
                                            tla.make_shape((1, local_rows), (2, 56)),
                                            tla.make_stride((zero, k_groups), (1, 2)),
                                            origin_shape=tla.make_shape(local_rows, 112),
                                            layoutTag=tla.arch.RowMajorMxScaleA,
                                        ),
                                    )
                                    scale_cache = tla.make_tensor(
                                        l1sa, tla.make_layout_with_tag((tm, 112), tla.Float8E8M0, tla.arch.zZMxScale)
                                    )
                                    tla.copy(
                                        tla.tile_view(
                                            scale_cache, tla.make_shape(local_rows, 112), tla.make_coord(0, 0)
                                        ),
                                        scale_gm,
                                    )
                                    saved_row = first_row
                            elif kk >= pinned and (kk - pinned) % streamed == 0:
                                stream_slot = ((kk - pinned) // streamed) % 2
                                if stream_slot == 0:
                                    tla.wait_flag(a_slot0)
                                else:
                                    tla.wait_flag(a_slot1)
                                ga = tla.make_tensor(
                                    gm_a.ptr + first_row * k_dim + kk * 128,
                                    tla.make_layout(
                                        tla.make_shape(local_rows, streamed * 128),
                                        tla.make_stride(k_dim, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                pa = tla.make_tensor(
                                    l1a + (pinned + stream_slot * streamed) * tm * 128,
                                    tla.make_layout_with_tag((tm, streamed * 128), dtype_a, tla.arch.zN),
                                )
                                tla.copy(
                                    tla.tile_view(pa, tla.make_shape(local_rows, streamed * 128), tla.make_coord(0, 0)),
                                    ga,
                                )
                            if kk % 4 == 0:
                                tla.set_flag(pf_ready0)
                            elif kk % 4 == 1:
                                tla.set_flag(pf_ready1)
                            elif kk % 4 == 2:
                                tla.set_flag(pf_ready2)
                            elif kk % 4 == 3:
                                tla.set_flag(pf_ready3)
                        if step >= 1:
                            consumer_kk = step - 1
                            consumer_a_tag = tla.arch.zN
                            consumer_b_l1_tag = tla.arch.nZ
                            consumer_b_l1_shape = (128, 256)
                            apos = consumer_kk
                            if consumer_kk >= pinned:
                                apos = pinned + (consumer_kk - pinned) % (2 * streamed)
                            consumer_l1a_buf = l1a + apos * tm * 128
                            consumer_l1b_act_buf = tla.recast_ptr(
                                l1panel + (consumer_kk % 4) * 33792 + 0, dtype=dtype_b
                            )
                            consumer_l1sb_act_buf = tla.recast_ptr(
                                l1panel + (consumer_kk % 4) * 33792 + 32768, dtype=tla.Float8E8M0
                            )
                            consumer_t_l1a = tla.make_tensor(
                                consumer_l1a_buf, tla.make_layout_with_tag((tm, 128), dtype_a, consumer_a_tag)
                            )
                            consumer_t_l1b_act = tla.make_tensor(
                                consumer_l1b_act_buf,
                                tla.make_layout_with_tag(consumer_b_l1_shape, dtype_b, consumer_b_l1_tag),
                            )
                            consumer_t_l1sb_act = tla.make_tensor(
                                consumer_l1sb_act_buf,
                                tla.make_layout_with_tag((sk, 256), tla.Float8E8M0, tla.arch.nNMxScale),
                            )
                            if consumer_kk % 4 == 0:
                                tla.wait_flag(pf_ready0)
                            elif consumer_kk % 4 == 1:
                                tla.wait_flag(pf_ready1)
                            elif consumer_kk % 4 == 2:
                                tla.wait_flag(pf_ready2)
                            elif consumer_kk % 4 == 3:
                                tla.wait_flag(pf_ready3)
                            l0a_buf = l0a0
                            l0b_act_buf = l0b_act0
                            if consumer_kk % 2 == 1:
                                l0a_buf = l0a1
                                l0b_act_buf = l0b_act1
                            if consumer_kk % 2 == 0:
                                tla.wait_flag(l0_free_p0)
                            else:
                                tla.wait_flag(l0_free_p1)
                            t_l0a = tla.make_tensor_like(l0a_buf, consumer_t_l1a, tla.arch.zN)
                            ba = tla.make_tensor(
                                l0b_act_buf, tla.make_layout_with_tag((128, 128), dtype_b, tla.arch.nZ)
                            )
                            bb = tla.make_tensor(
                                l0b_act_buf + 16384, tla.make_layout_with_tag((128, 128), dtype_b, tla.arch.nZ)
                            )
                            scale_panel = tla.make_tensor(
                                l1sa, tla.make_layout_with_tag((tm, 112), tla.Float8E8M0, tla.arch.zZMxScale)
                            )
                            consumer_t_l1sa = tla.tile_view(
                                scale_panel, tla.make_shape(tm, 4), tla.make_coord(0, consumer_kk)
                            )
                            tla.copy(t_l0a, consumer_t_l1a, scale=consumer_t_l1sa)
                            if consumer_kk == 27 and not fetch_next:
                                tla.set_flag(scale_free)
                            tla.copy(
                                ba,
                                tla.tile_view(consumer_t_l1b_act, tla.make_shape(128, 128), tla.make_coord(0, 0)),
                                scale=tla.tile_view(consumer_t_l1sb_act, tla.make_shape(4, 128), tla.make_coord(0, 0)),
                            )
                            tla.set_flag(l0_ready)
                            tla.copy(
                                bb,
                                tla.tile_view(consumer_t_l1b_act, tla.make_shape(128, 128), tla.make_coord(0, 1)),
                                scale=tla.tile_view(consumer_t_l1sb_act, tla.make_shape(4, 128), tla.make_coord(0, 1)),
                            )
                            if consumer_kk == pinned - 1 and not fetch_next:
                                tla.set_flag(pin_free)
                            elif consumer_kk >= pinned and (consumer_kk - pinned) % streamed == streamed - 1:
                                if ((consumer_kk - pinned) // streamed) % 2 == 0:
                                    tla.set_flag(a_slot0)
                                else:
                                    tla.set_flag(a_slot1)
                            if consumer_kk % 4 == 0:
                                tla.set_flag(pf_free0)
                            elif consumer_kk % 4 == 1:
                                tla.set_flag(pf_free1)
                            elif consumer_kk % 4 == 2:
                                tla.set_flag(pf_free2)
                            elif consumer_kk % 4 == 3:
                                tla.set_flag(pf_free3)
                            tla.set_flag(l0_ready_b)
                            tla.wait_flag(l0_ready)
                            if consumer_kk == 0:
                                if sid0 == 0:
                                    tla.wait_flag(cf0)
                                elif sid0 == 1:
                                    tla.wait_flag(cf1)
                                elif sid0 == 2:
                                    tla.wait_flag(cf2)
                            tla.mmad_mx(ca, t_l0a, ba, init_c=(consumer_kk == 0))
                            if consumer_kk == 27:
                                tla.set_flag(cr0)
                            tla.wait_flag(l0_ready_b)
                            if consumer_kk == 0:
                                if sid1 == 0:
                                    tla.wait_flag(cf0)
                                elif sid1 == 1:
                                    tla.wait_flag(cf1)
                                elif sid1 == 2:
                                    tla.wait_flag(cf2)
                            tla.mmad_mx(cb, t_l0a, bb, init_c=(consumer_kk == 0))
                            if consumer_kk == 27:
                                tla.set_flag(cr1)
                            if consumer_kk % 2 == 0:
                                tla.set_flag(l0_free_p0)
                            else:
                                tla.set_flag(l0_free_p1)
                    if produced >= 2:
                        tla.cross_core_wait_flag(ub_free, tla.pipes.FIX)
                    dst_shape = tla.make_layout(
                        tla.make_shape(tm, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                    )
                    dst0 = tla.make_tensor(ub_act + ((produced % 2) * 2 + 0) * half * 128, dst_shape)
                    tla.wait_flag(cr0)
                    tla.copy(dst0, ca, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
                    if sid0 == 0:
                        tla.set_flag(cf0)
                    elif sid0 == 1:
                        tla.set_flag(cf1)
                    elif sid0 == 2:
                        tla.set_flag(cf2)
                    dst1 = tla.make_tensor(ub_act + ((produced % 2) * 2 + 1) * half * 128, dst_shape)
                    tla.wait_flag(cr1)
                    tla.copy(dst1, cb, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
                    if sid1 == 0:
                        tla.set_flag(cf0)
                    elif sid1 == 1:
                        tla.set_flag(cf1)
                    elif sid1 == 2:
                        tla.set_flag(cf2)
                    tla.cross_core_set_flag(ub_ready, tla.pipes.FIX)
                    produced = produced + 1
                    prefetched = fetch_next
                start_core_idx = start_core_idx + mn_blocks
            m_start = m_start + current_m
        tla.wait_flag(pf_free0)
        tla.wait_flag(pf_free1)
        tla.wait_flag(pf_free2)
        tla.wait_flag(pf_free3)
        tla.wait_flag(scale_free)
        tla.wait_flag(pin_free)
        tla.wait_flag(a_slot0)
        tla.wait_flag(a_slot1)
        if produced > 0:
            tla.cross_core_wait_flag(ub_free, tla.pipes.FIX)
        if produced > 1:
            tla.cross_core_wait_flag(ub_free, tla.pipes.FIX)
        tla.wait_flag(cf0)
        tla.wait_flag(cf1)
        tla.wait_flag(cf2)
    with tla.vector():
        tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
        core_num = tla.arch.block_num()
        core_idx = tla.arch.block_idx()
        sub_idx = tla.arch.sub_block_idx()
        start_core_idx = c0
        m_start = c0
        # Index the reciprocal by the largest BF16 exponent in each 32-value group.
        # E8M0 zero and NaN retain their production bit patterns in the lookup table.
        rp = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
        inverse_lut = tla.make_tensor(
            rp, tla.make_layout(tla.make_shape(256), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        )
        with tla.vec.func(mode="simd"):
            lane = tla.arange(0, dtype=tla.Int32)
            for j in tla.range_constexpr(4):
                exponent = tla.add(lane, 64 * j)
                bounded = tla.max(exponent, tla.full(emax, tla.Int32))
                bits = tla.shift_left(tla.sub(tla.full(262, tla.Int32), bounded), 23)
                bits = tla.where(tla.cmp(exponent, 0, "eq"), tla.full(0, tla.Int32), bits)
                bits = tla.where(tla.cmp(exponent, 255, "eq"), tla.full(0x7F810000, tla.Int32), bits)
                tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(j)).store(bits.bitcast(tla.Float32))
        tla.pipe_barrier(tla.pipes.ALL)
        prev_valid = False
        consumed = c0
        prev_out_row = c0
        prev_rows = c0
        prev_cols_valid = c0
        prev_blk_col = c0
        sy_ref = tla.make_tensor(
            gm_sy.ptr, tla.make_layout(tla.make_shape(half, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor)
        )
        y_ref = tla.make_tensor(
            gm_y.ptr,
            tla.make_layout(tla.make_shape(half, 128 // 4), tla.make_stride(128 // 4, 1), layoutTag=tla.arch.RowMajor),
        )
        ub_y_half = tla.make_tensor_like(ub_y, y_ref, tla.arch.RowMajor)
        ub_y_f8 = tla.make_tensor(
            tla.recast_ptr(ub_y, dtype=out_dtype),
            tla.make_layout(tla.make_shape(half, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor),
        )
        ub_sy_half = tla.make_tensor_like(ub_sy, sy_ref, tla.arch.RowMajor)
        for g in tla.range(c0, group_cnt + 1, c1):
            current_m = c1
            if g < group_cnt:
                current_m = group_list[g].to(tla.Int32)
                if tla.const_expr(cumulative):
                    current_m = current_m - m_start
            if current_m > 0:
                grid_m = (current_m + tm - 1) // tm
                mn_blocks = grid_m * grid_n
                base = start_core_idx
                limit = base + mn_blocks
                period = core_num * 21
                local_base = base % period - core_idx * 21
                if local_base < 0:
                    local_base = c0
                local_base = min(local_base, 21)
                local_limit = limit % period - core_idx * 21
                if local_limit < 0:
                    local_limit = c0
                local_limit = min(local_limit, 21)
                first = base // period * 21 + local_base
                last = limit // period * 21 + local_limit
                if g == group_cnt:
                    mn_blocks = c0
                    last = first + 1
                for owned in tla.range(first, last):
                    loop_idx = owned // 21 * period + core_idx * 21 + owned % 21 - base
                    if g == group_cnt:
                        loop_idx = c0
                    block_row = loop_idx // grid_n
                    block_col = loop_idx % grid_n
                    out_row = m_start + block_row * tm + sub_idx * half
                    has_block = loop_idx < mn_blocks
                    rows = current_m - block_row * tm - sub_idx * half
                    rows = min(rows, half)
                    cols_valid = n_out - block_col * 128
                    cols_valid = min(cols_valid, 128)
                    if prev_valid:
                        tla.cross_core_wait_flag(ub_ready, tla.pipes.VECTOR)
                        stripe = tla.make_layout(
                            tla.make_shape(half, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                        )
                        ub_act_half = tla.make_tensor(ub_act + (consumed % 2) * half * 256, stripe)
                        ub_gate_half = tla.make_tensor(ub_act + (consumed % 2) * half * 256 + half * 128, stripe)
                        prev_nchunks = prev_cols_valid // 64
                        if prev_rows > 0:
                            mtx_ub_out.lock(pipe=tla.pipes.VECTOR)
                            gm_y_t = tla.get_tile(
                                gm_y,
                                tla.make_coord(prev_out_row, prev_blk_col * (128 // 4)),
                                tla.make_shape(prev_rows, prev_cols_valid // 4),
                            )
                            gm_sy_t = tla.get_tile(
                                gm_sy, tla.make_coord(prev_out_row, prev_blk_col), tla.make_shape(prev_rows, 1)
                            )
                            with tla.vec.func(mode="simd"):
                                m_src = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                                m_lo = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
                                v7F80 = tla.full(32640, tla.Int32)
                                v_zero = tla.full(0, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo)
                                high_mask = tla.cmp(tla.arange(0, dtype=tla.Int32), 32, "ge")
                                cast_f8 = tla.params.CastParams(
                                    reg_slot=tla.params.RegSlot.ZERO,
                                    sat_mode=tla.params.SatMode.SAT,
                                    round_mode=tla.params.RoundMode.CAST_RINT,
                                )
                                for r in tla.range(c0, prev_rows, c1):
                                    scale_word = v_zero
                                    for chunk in tla.range(c0, prev_nchunks, c1):
                                        col = chunk * 64
                                        a_reg = tla.get_tile(
                                            ub_act_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                        ).load()
                                        g_reg = tla.get_tile(
                                            ub_gate_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                        ).load()
                                        narrow = tla.params.CastParams(
                                            reg_slot=tla.params.RegSlot.ZERO,
                                            sat_mode=tla.params.SatMode.NOSAT,
                                            round_mode=tla.params.RoundMode.CAST_RINT,
                                        )
                                        widen = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
                                        gate = a_reg.to(tla.BFloat16, narrow).to(tla.Float32, widen)
                                        up = g_reg.to(tla.BFloat16, narrow).to(tla.Float32, widen)
                                        one = tla.full(1.0, tla.Float32)
                                        abs_gate = tla.abs(gate)
                                        gate_exp = tla.exp(tla.mul(abs_gate, -2.0 / beta))
                                        sig_exp = tla.exp(tla.neg(abs_gate))
                                        gate_num = tla.sub(one, gate_exp)
                                        gate_num = tla.where(
                                            tla.cmp(gate, 0.0, "ge"), gate_num, tla.neg(tla.mul(gate_num, sig_exp))
                                        )
                                        gate_den = tla.mul(tla.add(gate_exp, 1.0), tla.add(sig_exp, 1.0))
                                        up_exp = tla.exp(tla.mul(tla.abs(up), -2.0 / linear_beta))
                                        up_num = tla.sub(one, up_exp)
                                        up_num = tla.where(tla.cmp(up, 0.0, "ge"), up_num, tla.neg(up_num))
                                        numerator = tla.mul(tla.mul(gate_num, up_num), beta * linear_beta)
                                        denominator = tla.mul(gate_den, tla.add(up_exp, 1.0))
                                        s_val = tla.div(numerator, denominator)
                                        s_bf = s_val.to(
                                            tla.BFloat16,
                                            tla.params.CastParams(
                                                reg_slot=tla.params.RegSlot.ZERO,
                                                sat_mode=tla.params.SatMode.NOSAT,
                                                round_mode=tla.params.RoundMode.CAST_RINT,
                                            ),
                                        ).to(tla.Float32, tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO))
                                        s_bf16 = tla.shift_right(s_bf.bitcast(tla.Int32), 16)
                                        exp_bits = tla.bitwise_and(s_bf16, v7F80)
                                        max_lo = exp_bits.reduce(tla.ReductionOp.MAX, mask=m_lo)
                                        max_hi = exp_bits.reduce(tla.ReductionOp.MAX, mask=high_mask)
                                        lo_exp = tla.shift_right(max_lo, 7)
                                        hi_exp = tla.shift_right(max_hi, 7)
                                        lo_byte = tla.max(tla.sub(lo_exp, 8), v_zero)
                                        hi_byte = tla.max(tla.sub(hi_exp, 8), v_zero)
                                        byte_lo = tla.add(
                                            lo_byte, tla.shift_left(tla.shift_right(tla.add(lo_exp, 1), 8), 3)
                                        )
                                        byte_hi = tla.add(
                                            hi_byte, tla.shift_left(tla.shift_right(tla.add(hi_exp, 1), 8), 3)
                                        )
                                        index = tla.where(
                                            m_lo, tla.full(lo_exp, tla.Int32), tla.full(hi_exp, tla.Int32)
                                        )
                                        inv = tla.gather(
                                            tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(0)),
                                            index,
                                            mask=m_src,
                                        )
                                        scaled = tla.mul(s_bf, inv, mask=m_src)
                                        upper = tla.full(clamp_value, tla.Float32)
                                        lower = tla.full(-clamp_value, tla.Float32)
                                        scaled = tla.where(tla.cmp(scaled, upper, "gt"), upper, scaled)
                                        scaled = tla.where(tla.cmp(scaled, lower, "lt"), lower, scaled)
                                        y_chunk = tla.get_tile(ub_y_f8, tla.make_coord(r, col), tla.make_shape(1, 64))
                                        y_chunk.store(
                                            scaled.to(out_dtype, cast_f8, mask=m_src),
                                            tla.params.NormalStoreParams(
                                                store_dist=tla.params.StoreDist.DIST_PACK4_B32
                                            ),
                                        )
                                        word16 = tla.bitwise_or(byte_lo, tla.shift_left(byte_hi, 8))
                                        scale_word = tla.bitwise_or(scale_word, tla.shift_left(word16, chunk * 16))
                                    sy_cell = tla.get_tile(ub_sy_half, tla.make_coord(r, 0), tla.make_shape(1, 1))
                                    sy_cell.store(scale_word)
                            mtx_ub_out.unlock(pipe=tla.pipes.VECTOR)
                            mtx_ub_out.lock(pipe=tla.pipes.MTE3)
                            tla.copy(gm_y_t, ub_y_half)
                            tla.copy(gm_sy_t, ub_sy_half)
                            mtx_ub_out.unlock(pipe=tla.pipes.MTE3)
                        tla.cross_core_set_flag(ub_free, tla.pipes.VECTOR)
                        consumed = consumed + 1
                    if has_block:
                        prev_out_row = out_row
                        prev_rows = rows
                        prev_cols_valid = cols_valid
                        prev_blk_col = block_col
                        prev_valid = True
                    else:
                        prev_valid = False
                start_core_idx = start_core_idx + mn_blocks
            if g < group_cnt:
                m_start = m_start + current_m
        if m_start < gm_y.origin_shape[0]:
            zeros_row = tla.make_tensor(
                tail_buffer,
                tla.make_layout(tla.make_shape(1, 768), tla.make_stride(768, 1), layoutTag=tla.arch.RowMajor),
            )
            zeros_scale = tla.make_tensor(
                tail_buffer, tla.make_layout(tla.make_shape(1, 24), tla.make_stride(24, 1), layoutTag=tla.arch.RowMajor)
            )
            flat_row = tla.make_tensor(tail_buffer, tla.make_layout(tla.make_shape(768), tla.make_stride(1)))
            with tla.vec.func(mode="simd"):
                zero_reg = tla.full(0, tla.Int32)
                for tile_i in tla.range(12):
                    tla.tile_view(flat_row, tla.make_shape(64), tla.make_coord(tile_i)).store(zero_reg)
            tail_ready = tla.flag("tail_ready", tla.pipes.VECTOR, tla.pipes.MTE3)
            tla.set_flag(tail_ready)
            tla.wait_flag(tail_ready)
            for row in tla.range(m_start + core_idx * 2 + sub_idx, gm_y.origin_shape[0], core_num * 2):
                tail_y = tla.get_tile(gm_y, tla.make_coord(row, 0), tla.make_shape(1, 768))
                tail_sy = tla.get_tile(gm_sy, tla.make_coord(row, 0), tla.make_shape(1, 24))
                tla.copy(tail_y, zeros_row)
                tla.copy(tail_sy, zeros_scale)


@tla.kernel
def grouped_situ_fixed_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_sa: tla.Tensor,
    gm_sb: tla.Tensor,
    group_list: tla.Tensor,
    gm_y: tla.Tensor,
    gm_sy: tla.Tensor,
    _tiling: tla.Constexpr[GmmTilingParams],
    cumulative: tla.Constexpr[bool],
    beta: tla.Constexpr[float],
    linear_beta: tla.Constexpr[float],
) -> None:
    out_dtype = tla.Float8E4M3FN
    c0 = 0
    c1 = 1
    tm = _tiling.tm
    # For two or more row waves, divide each expert's 24 columns by (column, wave parity).
    # This gives adjacent cores 21 tiles each across two waves with 14 experts.
    paired_waves = _tiling.experts == 14 and _tiling.trim_tail
    slots_per_expert = 48 if paired_waves else 24
    half = ((tm + 31) // 32) * 16
    k_dim = 3584
    n_out = 3072
    group_cnt = _tiling.experts
    grid_n = (n_out + 128 - 1) // 128
    emax = 8
    clamp_value = 448.0
    ub_dtype = tla.BFloat16 if _tiling.use_bf16 else tla.Float32
    partial_stream = _tiling.use_bf16 and tm > 224
    resident_k = 2 if partial_stream else (4 if _tiling.use_bf16 else 8)
    c_slots = 2 if _tiling.use_bf16 else 3
    ub_act = tla.allocate(2 * half * 256, ub_dtype, tla.AddressSpace.ub, 256)
    ub_y = tla.allocate(half * 128 // 4, tla.Int32, tla.AddressSpace.ub, 256)
    ub_sy = tla.allocate(half * 8, tla.Int32, tla.AddressSpace.ub, 256)
    tail_buffer = tla.allocate(768, tla.Int32, tla.AddressSpace.ub, 256)
    ub_ready = tla.cross_flag("ub_ready")
    ub_free = tla.cross_flag("ub_free")
    mtx_ub_out = tla.mutex(resource="ub_out", id=0)
    if tla.const_expr(tm == 112):
        dtype_a = gm_a.ptr.dtype
        dtype_b = tla.Float8E4M3FN
        sk = 128 // 32
        n_dim = n_out * 2
        k_groups = (k_dim + 32 - 1) // 32
        kg_half = (k_groups + 1) // 2
        kg_ru = kg_half * 2
        l1panel = tla.allocate(4 * 33792, tla.Int8, tla.AddressSpace.l1, 512)
        l1a = tla.allocate(26 * tm * 128, dtype_a, tla.AddressSpace.l1, 512)
        l1sa = tla.allocate(28 * tm * sk, tla.Float8E8M0, tla.AddressSpace.l1, 512)
        retained_a = tla.allocate(2 * tm * 128, dtype_a, tla.AddressSpace.l0a, 1024)
        l0a0 = tla.allocate(tm * 128, dtype_a, tla.AddressSpace.l0a, 1024)
        l0a1 = tla.allocate(tm * 128, dtype_a, tla.AddressSpace.l0a, 1024)
        l0b_act0 = tla.allocate(128 * 256, dtype_b, tla.AddressSpace.l0b, 1024)
        l0b_act1 = tla.allocate(128 * 256, dtype_b, tla.AddressSpace.l0b, 1024)
        l0c_act = tla.allocate(3 * tm * 128, tla.Float32, tla.AddressSpace.l0c, 1024)
        c_layout = tla.make_layout_with_tag((tm, 128), tla.Float32, tla.arch.L0Clayout)
        l0_ready = tla.flag("l0_top_ready", tla.pipes.MTE1, tla.pipes.CUBE)
        l0_ready_b = tla.flag("l0_bottom_ready", tla.pipes.MTE1, tla.pipes.CUBE)
        l0_free_p0 = tla.flag("l0_free_p0", tla.pipes.CUBE, tla.pipes.MTE1)
        l0_free_p1 = tla.flag("l0_free_p1", tla.pipes.CUBE, tla.pipes.MTE1)
        cf0 = tla.flag("acc_free0", tla.pipes.FIX, tla.pipes.CUBE)
        cf1 = tla.flag("acc_free1", tla.pipes.FIX, tla.pipes.CUBE)
        cf2 = tla.flag("acc_free2", tla.pipes.FIX, tla.pipes.CUBE)
        cr0 = tla.flag("acc_ready0", tla.pipes.CUBE, tla.pipes.FIX)
        cr1 = tla.flag("acc_ready1", tla.pipes.CUBE, tla.pipes.FIX)
        pf_free0 = tla.flag("pf_free0", tla.pipes.MTE1, tla.pipes.MTE2)
        pf_ready0 = tla.flag("pf_ready0", tla.pipes.MTE2, tla.pipes.MTE1)
        pf_free1 = tla.flag("pf_free1", tla.pipes.MTE1, tla.pipes.MTE2)
        pf_ready1 = tla.flag("pf_ready1", tla.pipes.MTE2, tla.pipes.MTE1)
        pf_free2 = tla.flag("pf_free2", tla.pipes.MTE1, tla.pipes.MTE2)
        pf_ready2 = tla.flag("pf_ready2", tla.pipes.MTE2, tla.pipes.MTE1)
        pf_free3 = tla.flag("pf_free3", tla.pipes.MTE1, tla.pipes.MTE2)
        pf_ready3 = tla.flag("pf_ready3", tla.pipes.MTE2, tla.pipes.MTE1)
        head_copied = tla.flag("a_head_cached", tla.pipes.MTE1, tla.pipes.MTE2)
        scale_free = tla.flag("activation_scale_free", tla.pipes.MTE1, tla.pipes.MTE2)
        with tla.cube():
            core_num = _tiling.core_count
            core_idx = tla.arch.block_idx()
            start_core_idx = c0
            m_start = c0
            saved_row = c0 - 1
            produced = c0
            tla.set_flag(cf0)
            tla.set_flag(cf1)
            tla.set_flag(cf2)

            tla.set_flag(scale_free)
            tla.set_flag(pf_free0)
            tla.set_flag(pf_free1)
            tla.set_flag(pf_free2)
            tla.set_flag(pf_free3)
            tla.set_flag(l0_free_p0)
            tla.set_flag(l0_free_p1)
            first_e = (core_idx * group_cnt * 24 // core_num) // 24
            last_e = ((core_idx + 1) * group_cnt * 24 // core_num - 1) // 24
            if tla.const_expr(cumulative):
                if first_e > 0:
                    m_start = group_list[first_e - 1].to(tla.Int32)
            else:
                for before in tla.range(first_e):
                    m_start = m_start + group_list[before].to(tla.Int32)
            for g in tla.range(first_e, last_e + 1):
                current_m = group_list[g].to(tla.Int32)
                if tla.const_expr(cumulative):
                    current_m = current_m - m_start
                if current_m > 0:
                    zero = current_m - current_m
                    grid_m = (current_m + tm - 1) // tm
                    mn_blocks = grid_m * grid_n
                    tla.make_tensor(
                        gm_sa.ptr + m_start * k_groups,
                        tla.make_layout(
                            tla.make_shape((1, current_m), (2, kg_half)),
                            tla.make_stride((zero, kg_ru), (1, 2)),
                            origin_shape=tla.make_shape(current_m, k_groups),
                            layoutTag=tla.arch.RowMajorMxScaleA,
                        ),
                    )
                    tla.make_tensor(
                        gm_b.ptr + g * n_dim * gm_b.stride[0],
                        tla.make_layout(
                            tla.make_shape(k_dim, n_dim),
                            tla.make_stride(1, k_dim),
                            origin_shape=tla.make_shape(k_dim, n_dim),
                            layoutTag=tla.arch.ColumnMajor,
                        ),
                    )
                    tla.make_tensor(
                        gm_sb.ptr + g * n_dim * k_groups,
                        tla.make_layout(
                            tla.make_shape((2, kg_half), (1, n_dim)),
                            tla.make_stride((1, 2), (zero, kg_ru)),
                            origin_shape=tla.make_shape(k_groups, n_dim),
                            layoutTag=tla.arch.ColMajorMxScaleB,
                        ),
                    )
                    col0 = core_idx * group_cnt * 24 // core_num - g * 24
                    if col0 < 0:
                        col0 = c0
                    col_end = (core_idx + 1) * group_cnt * 24 // core_num - g * 24
                    col_end = min(col_end, 24)
                    owned_cols = col_end - col0
                    first = c0
                    last = grid_m * owned_cols
                    prefetched = False
                    for owned in tla.range(first, last):
                        block_row = owned // owned_cols
                        block_col = col0 + owned % owned_cols
                        reload_panel = m_start + block_row * tm != saved_row
                        k_tiles = 28
                        sid0 = (produced * 2) % 3
                        sid1 = (produced * 2 + 1) % 3
                        ca = tla.make_tensor(l0c_act + sid0 * tm * 128, c_layout)
                        cb = tla.make_tensor(l0c_act + sid1 * tm * 128, c_layout)
                        fetch_next = owned % owned_cols + 1 < owned_cols
                        begin = c0
                        if prefetched:
                            begin = 1
                        for step in tla.range(begin, k_tiles + 1, c1):
                            if step < k_tiles or fetch_next:
                                kk = step
                                source_col = block_col
                                if step >= k_tiles:
                                    kk = step - k_tiles
                                    source_col = block_col + 1
                                local_rows = current_m - block_row * tm
                                local_rows = min(local_rows, tm)
                                if kk % 4 == 0:
                                    tla.wait_flag(pf_free0)
                                elif kk % 4 == 1:
                                    tla.wait_flag(pf_free1)
                                elif kk % 4 == 2:
                                    tla.wait_flag(pf_free2)
                                elif kk % 4 == 3:
                                    tla.wait_flag(pf_free3)
                                pl = tla.make_layout(
                                    tla.make_shape(33792), tla.make_stride(1), layoutTag=tla.arch.VectorLayout
                                )
                                tile_id = g * 24 + source_col
                                if tla.const_expr(_tiling.experts == 14):
                                    physical = (tile_id * 28 + kk) * 33792
                                else:
                                    # The 28-expert pack assigns 21 consecutive columns to each core.
                                    panel = (tile_id - core_idx * 21) * 4 + kk // 7
                                    physical = ((panel * core_num + core_idx) * 7 + kk % 7) * 33792
                                src = tla.make_tensor(gm_b.ptr + physical, pl)
                                dst = tla.make_tensor(l1panel + (kk % 4) * 33792, pl)
                                tla.copy(dst, src, cache_policy=tla.params.CachePolicy.DISABLE)
                                first_row = m_start + block_row * tm
                                if kk == 0 and step < k_tiles:
                                    tla.wait_flag(scale_free)
                                    if first_row != saved_row:
                                        ga = tla.make_tensor(
                                            gm_a.ptr + first_row * k_dim + kk * 128,
                                            tla.make_layout(
                                                tla.make_shape(local_rows, 8 * 128),
                                                tla.make_stride(k_dim, 1),
                                                layoutTag=tla.arch.RowMajor,
                                            ),
                                        )
                                        pa = tla.make_tensor(
                                            l1a + (0) * tm * 128,
                                            tla.make_layout_with_tag((tm, 8 * 128), dtype_a, tla.arch.zN),
                                        )
                                        tla.copy(
                                            tla.tile_view(
                                                pa, tla.make_shape(local_rows, 8 * 128), tla.make_coord(0, 0)
                                            ),
                                            ga,
                                        )
                                        scale_gm = tla.make_tensor(
                                            gm_sa.ptr + first_row * k_groups,
                                            tla.make_layout(
                                                tla.make_shape((1, local_rows), (2, 56)),
                                                tla.make_stride((zero, k_groups), (1, 2)),
                                                origin_shape=tla.make_shape(local_rows, 112),
                                                layoutTag=tla.arch.RowMajorMxScaleA,
                                            ),
                                        )
                                        scale_cache = tla.make_tensor(
                                            l1sa,
                                            tla.make_layout_with_tag((tm, 112), tla.Float8E8M0, tla.arch.zZMxScale),
                                        )
                                        tla.copy(
                                            tla.tile_view(
                                                scale_cache, tla.make_shape(local_rows, 112), tla.make_coord(0, 0)
                                            ),
                                            scale_gm,
                                        )
                                        saved_row = first_row
                                if kk % 4 == 0:
                                    tla.set_flag(pf_ready0)
                                elif kk % 4 == 1:
                                    tla.set_flag(pf_ready1)
                                elif kk % 4 == 2:
                                    tla.set_flag(pf_ready2)
                                elif kk % 4 == 3:
                                    tla.set_flag(pf_ready3)
                                if kk == 6 and reload_panel:
                                    other_a_8 = tla.make_tensor(
                                        gm_a.ptr + first_row * k_dim + 8 * 128,
                                        tla.make_layout(
                                            tla.make_shape(local_rows, 16 * 128),
                                            tla.make_stride(k_dim, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        ),
                                    )
                                    other_panel_8 = tla.make_tensor(
                                        l1a + 8 * tm * 128,
                                        tla.make_layout_with_tag((tm, 16 * 128), dtype_a, tla.arch.zN),
                                    )
                                    tla.copy(
                                        tla.tile_view(
                                            other_panel_8, tla.make_shape(local_rows, 16 * 128), tla.make_coord(0, 0)
                                        ),
                                        other_a_8,
                                    )
                                if kk == 22 and reload_panel:
                                    other_a_24 = tla.make_tensor(
                                        gm_a.ptr + first_row * k_dim + 24 * 128,
                                        tla.make_layout(
                                            tla.make_shape(local_rows, 2 * 128),
                                            tla.make_stride(k_dim, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        ),
                                    )
                                    other_panel_24 = tla.make_tensor(
                                        l1a + 24 * tm * 128,
                                        tla.make_layout_with_tag((tm, 2 * 128), dtype_a, tla.arch.zN),
                                    )
                                    tla.copy(
                                        tla.tile_view(
                                            other_panel_24, tla.make_shape(local_rows, 2 * 128), tla.make_coord(0, 0)
                                        ),
                                        other_a_24,
                                    )
                                if kk == 4 and reload_panel:
                                    tla.wait_flag(head_copied)
                                    tail_gm = tla.make_tensor(
                                        gm_a.ptr + first_row * 3584 + 26 * 128,
                                        tla.make_layout(
                                            tla.make_shape(local_rows, 256),
                                            tla.make_stride(3584, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        ),
                                    )
                                    tail_l1 = tla.make_tensor(
                                        l1a, tla.make_layout_with_tag((tm, 256), dtype_a, tla.arch.zN)
                                    )
                                    tla.copy(
                                        tla.tile_view(tail_l1, tla.make_shape(local_rows, 256), tla.make_coord(0, 0)),
                                        tail_gm,
                                    )
                                    # pf_ready for this K is set after both MTE2 transfers.
                            if step >= 1:
                                consumer_kk = step - 1
                                consumer_a_tag = tla.arch.zN
                                consumer_b_l1_tag = tla.arch.nZ
                                consumer_b_l1_shape = (128, 256)
                                apos = consumer_kk
                                if consumer_kk >= 26:
                                    apos = consumer_kk - 26
                                consumer_l1a_buf = l1a + apos * tm * 128
                                consumer_l1b_act_buf = tla.recast_ptr(
                                    l1panel + (consumer_kk % 4) * 33792 + 0, dtype=dtype_b
                                )
                                consumer_l1sb_act_buf = tla.recast_ptr(
                                    l1panel + (consumer_kk % 4) * 33792 + 32768, dtype=tla.Float8E8M0
                                )
                                consumer_t_l1a = tla.make_tensor(
                                    consumer_l1a_buf, tla.make_layout_with_tag((tm, 128), dtype_a, consumer_a_tag)
                                )
                                consumer_t_l1b_act = tla.make_tensor(
                                    consumer_l1b_act_buf,
                                    tla.make_layout_with_tag(consumer_b_l1_shape, dtype_b, consumer_b_l1_tag),
                                )
                                consumer_t_l1sb_act = tla.make_tensor(
                                    consumer_l1sb_act_buf,
                                    tla.make_layout_with_tag((sk, 256), tla.Float8E8M0, tla.arch.nNMxScale),
                                )
                                if consumer_kk % 4 == 0:
                                    tla.wait_flag(pf_ready0)
                                elif consumer_kk % 4 == 1:
                                    tla.wait_flag(pf_ready1)
                                elif consumer_kk % 4 == 2:
                                    tla.wait_flag(pf_ready2)
                                elif consumer_kk % 4 == 3:
                                    tla.wait_flag(pf_ready3)
                                l0a_buf = l0a0
                                l0b_act_buf = l0b_act0
                                if consumer_kk % 2 == 1:
                                    l0a_buf = l0a1
                                    l0b_act_buf = l0b_act1
                                if consumer_kk % 2 == 0:
                                    tla.wait_flag(l0_free_p0)
                                else:
                                    tla.wait_flag(l0_free_p1)
                                if consumer_kk < 2:
                                    l0a_buf = retained_a + consumer_kk * tm * 128
                                t_l0a = tla.make_tensor_like(l0a_buf, consumer_t_l1a, tla.arch.zN)
                                ba = tla.make_tensor(
                                    l0b_act_buf, tla.make_layout_with_tag((128, 128), dtype_b, tla.arch.nZ)
                                )
                                bb = tla.make_tensor(
                                    l0b_act_buf + 16384, tla.make_layout_with_tag((128, 128), dtype_b, tla.arch.nZ)
                                )
                                scale_panel = tla.make_tensor(
                                    l1sa, tla.make_layout_with_tag((tm, 112), tla.Float8E8M0, tla.arch.zZMxScale)
                                )
                                consumer_t_l1sa = tla.tile_view(
                                    scale_panel, tla.make_shape(tm, 4), tla.make_coord(0, consumer_kk)
                                )
                                if consumer_kk >= 2 or reload_panel:
                                    tla.copy(t_l0a, consumer_t_l1a, scale=consumer_t_l1sa)
                                if consumer_kk == 1 and reload_panel:
                                    tla.set_flag(head_copied)
                                if consumer_kk == 27 and not fetch_next:
                                    tla.set_flag(scale_free)
                                tla.copy(
                                    ba,
                                    tla.tile_view(consumer_t_l1b_act, tla.make_shape(128, 128), tla.make_coord(0, 0)),
                                    scale=tla.tile_view(
                                        consumer_t_l1sb_act, tla.make_shape(4, 128), tla.make_coord(0, 0)
                                    ),
                                )
                                tla.set_flag(l0_ready)
                                tla.copy(
                                    bb,
                                    tla.tile_view(consumer_t_l1b_act, tla.make_shape(128, 128), tla.make_coord(0, 1)),
                                    scale=tla.tile_view(
                                        consumer_t_l1sb_act, tla.make_shape(4, 128), tla.make_coord(0, 1)
                                    ),
                                )
                                if consumer_kk % 4 == 0:
                                    tla.set_flag(pf_free0)
                                elif consumer_kk % 4 == 1:
                                    tla.set_flag(pf_free1)
                                elif consumer_kk % 4 == 2:
                                    tla.set_flag(pf_free2)
                                elif consumer_kk % 4 == 3:
                                    tla.set_flag(pf_free3)
                                tla.set_flag(l0_ready_b)
                                tla.wait_flag(l0_ready)
                                if consumer_kk == 0:
                                    if sid0 == 0:
                                        tla.wait_flag(cf0)
                                    elif sid0 == 1:
                                        tla.wait_flag(cf1)
                                    elif sid0 == 2:
                                        tla.wait_flag(cf2)
                                tla.mmad_mx(ca, t_l0a, ba, init_c=(consumer_kk == 0))
                                if consumer_kk == 27:
                                    tla.set_flag(cr0)
                                tla.wait_flag(l0_ready_b)
                                if consumer_kk == 0:
                                    if sid1 == 0:
                                        tla.wait_flag(cf0)
                                    elif sid1 == 1:
                                        tla.wait_flag(cf1)
                                    elif sid1 == 2:
                                        tla.wait_flag(cf2)
                                tla.mmad_mx(cb, t_l0a, bb, init_c=(consumer_kk == 0))
                                if consumer_kk == 27:
                                    tla.set_flag(cr1)
                                if consumer_kk % 2 == 0:
                                    tla.set_flag(l0_free_p0)
                                else:
                                    tla.set_flag(l0_free_p1)
                        if produced >= 2:
                            tla.cross_core_wait_flag(ub_free, tla.pipes.FIX)
                        dst_shape = tla.make_layout(
                            tla.make_shape(tm, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                        )
                        dst0 = tla.make_tensor(ub_act + ((produced % 2) * 2 + 0) * half * 128, dst_shape)
                        tla.wait_flag(cr0)
                        out_0_0 = tla.make_tensor(
                            ub_act + ((produced % 2) * 2 + 0) * half * 128,
                            tla.make_layout(
                                tla.make_shape(half, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        tla.copy(
                            out_0_0,
                            tla.get_tile(ca, tla.make_coord(0 * half, 0), tla.make_shape(half, 128)),
                            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0),
                        )
                        out_0_1 = tla.make_tensor(
                            ub_act + ((produced % 2) * 2 + 0) * half * 128,
                            tla.make_layout(
                                tla.make_shape(tm - half, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        tla.copy(
                            out_0_1,
                            tla.get_tile(ca, tla.make_coord(1 * half, 0), tla.make_shape(tm - half, 128)),
                            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1),
                        )
                        if sid0 == 0:
                            tla.set_flag(cf0)
                        elif sid0 == 1:
                            tla.set_flag(cf1)
                        elif sid0 == 2:
                            tla.set_flag(cf2)
                        dst1 = tla.make_tensor(ub_act + ((produced % 2) * 2 + 1) * half * 128, dst_shape)
                        tla.wait_flag(cr1)
                        out_1_0 = tla.make_tensor(
                            ub_act + ((produced % 2) * 2 + 1) * half * 128,
                            tla.make_layout(
                                tla.make_shape(half, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        tla.copy(
                            out_1_0,
                            tla.get_tile(cb, tla.make_coord(0 * half, 0), tla.make_shape(half, 128)),
                            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0),
                        )
                        out_1_1 = tla.make_tensor(
                            ub_act + ((produced % 2) * 2 + 1) * half * 128,
                            tla.make_layout(
                                tla.make_shape(tm - half, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        tla.copy(
                            out_1_1,
                            tla.get_tile(cb, tla.make_coord(1 * half, 0), tla.make_shape(tm - half, 128)),
                            tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1),
                        )
                        if sid1 == 0:
                            tla.set_flag(cf0)
                        elif sid1 == 1:
                            tla.set_flag(cf1)
                        elif sid1 == 2:
                            tla.set_flag(cf2)
                        tla.cross_core_set_flag(ub_ready, tla.pipes.FIX)
                        produced = produced + 1
                        prefetched = fetch_next
                    start_core_idx = start_core_idx + mn_blocks
                m_start = m_start + current_m
            tla.wait_flag(pf_free0)
            tla.wait_flag(pf_free1)
            tla.wait_flag(pf_free2)
            tla.wait_flag(pf_free3)
            tla.wait_flag(scale_free)
            if produced > 0:
                tla.cross_core_wait_flag(ub_free, tla.pipes.FIX)
            if produced > 1:
                tla.cross_core_wait_flag(ub_free, tla.pipes.FIX)
            # Consume the final L0 ping-pong credits before exiting.
            tla.wait_flag(l0_free_p0)
            tla.wait_flag(l0_free_p1)
            tla.wait_flag(cf0)
            tla.wait_flag(cf1)
            tla.wait_flag(cf2)
    else:
        dtype_a = gm_a.ptr.dtype
        dtype_b = tla.Float8E4M3FN
        sk = 128 // 32
        n_dim = n_out * 2
        k_groups = (k_dim + 32 - 1) // 32
        kg_half = (k_groups + 1) // 2
        kg_ru = kg_half * 2
        l1panel = tla.allocate(4 * 33792, tla.Int8, tla.AddressSpace.l1, 512)
        l1a = tla.allocate((resident_k + 8) * tm * 128, dtype_a, tla.AddressSpace.l1, 512)
        l1sa = tla.allocate(28 * tm * sk, tla.Float8E8M0, tla.AddressSpace.l1, 512)
        l0a0 = tla.allocate(tm * 128, dtype_a, tla.AddressSpace.l0a, 1024)
        l0a1 = tla.allocate(tm * 128, dtype_a, tla.AddressSpace.l0a, 1024)
        l0b_act0 = tla.allocate(128 * 256, dtype_b, tla.AddressSpace.l0b, 1024)
        l0b_act1 = tla.allocate(128 * 256, dtype_b, tla.AddressSpace.l0b, 1024)
        l0c_act = tla.allocate(c_slots * tm * 128, tla.Float32, tla.AddressSpace.l0c, 1024)
        c_layout = tla.make_layout_with_tag((tm, 128), tla.Float32, tla.arch.L0Clayout)
        l0_ready = tla.flag("l0_top_ready", tla.pipes.MTE1, tla.pipes.CUBE)
        l0_ready_b = tla.flag("l0_bottom_ready", tla.pipes.MTE1, tla.pipes.CUBE)
        l0_free_p0 = tla.flag("l0_free_p0", tla.pipes.CUBE, tla.pipes.MTE1)
        l0_free_p1 = tla.flag("l0_free_p1", tla.pipes.CUBE, tla.pipes.MTE1)
        cf0 = tla.flag("acc_free0", tla.pipes.FIX, tla.pipes.CUBE)
        cf1 = tla.flag("acc_free1", tla.pipes.FIX, tla.pipes.CUBE)
        cf2 = tla.flag("acc_free2", tla.pipes.FIX, tla.pipes.CUBE)
        cr0 = tla.flag("acc_ready0", tla.pipes.CUBE, tla.pipes.FIX)
        cr1 = tla.flag("acc_ready1", tla.pipes.CUBE, tla.pipes.FIX)
        pf_free0 = tla.flag("pf_free0", tla.pipes.MTE1, tla.pipes.MTE2)
        pf_ready0 = tla.flag("pf_ready0", tla.pipes.MTE2, tla.pipes.MTE1)
        pf_free1 = tla.flag("pf_free1", tla.pipes.MTE1, tla.pipes.MTE2)
        pf_ready1 = tla.flag("pf_ready1", tla.pipes.MTE2, tla.pipes.MTE1)
        pf_free2 = tla.flag("pf_free2", tla.pipes.MTE1, tla.pipes.MTE2)
        pf_ready2 = tla.flag("pf_ready2", tla.pipes.MTE2, tla.pipes.MTE1)
        pf_free3 = tla.flag("pf_free3", tla.pipes.MTE1, tla.pipes.MTE2)
        pf_ready3 = tla.flag("pf_ready3", tla.pipes.MTE2, tla.pipes.MTE1)
        scale_free = tla.flag("activation_scale_free", tla.pipes.MTE1, tla.pipes.MTE2)
        pin_free = tla.flag("pin_free", tla.pipes.MTE1, tla.pipes.MTE2)
        a_slot0 = tla.flag("a_slot0", tla.pipes.MTE1, tla.pipes.MTE2)
        a_slot1 = tla.flag("a_slot1", tla.pipes.MTE1, tla.pipes.MTE2)
        with tla.cube():
            core_num = _tiling.core_count
            core_idx = tla.arch.block_idx()
            start_core_idx = c0
            m_start = c0
            saved_row = c0 - 1
            produced = c0
            tla.set_flag(cf0)
            tla.set_flag(cf1)
            tla.set_flag(cf2)

            tla.set_flag(scale_free)
            tla.set_flag(pin_free)
            tla.set_flag(a_slot0)
            tla.set_flag(a_slot1)
            tla.set_flag(pf_free0)
            tla.set_flag(pf_free1)
            tla.set_flag(pf_free2)
            tla.set_flag(pf_free3)
            tla.set_flag(l0_free_p0)
            tla.set_flag(l0_free_p1)
            first_e = (core_idx * group_cnt * slots_per_expert // core_num) // slots_per_expert
            last_e = ((core_idx + 1) * group_cnt * slots_per_expert // core_num - 1) // slots_per_expert
            if tla.const_expr(cumulative):
                if first_e > 0:
                    m_start = group_list[first_e - 1].to(tla.Int32)
            else:
                for before in tla.range(first_e):
                    m_start = m_start + group_list[before].to(tla.Int32)
            for g in tla.range(first_e, last_e + 1):
                current_m = group_list[g].to(tla.Int32)
                if tla.const_expr(cumulative):
                    current_m = current_m - m_start
                if current_m > 0:
                    zero = current_m - current_m
                    grid_m = (current_m + tm - 1) // tm
                    mn_blocks = grid_m * grid_n
                    tla.make_tensor(
                        gm_sa.ptr + m_start * k_groups,
                        tla.make_layout(
                            tla.make_shape((1, current_m), (2, kg_half)),
                            tla.make_stride((zero, kg_ru), (1, 2)),
                            origin_shape=tla.make_shape(current_m, k_groups),
                            layoutTag=tla.arch.RowMajorMxScaleA,
                        ),
                    )
                    tla.make_tensor(
                        gm_b.ptr + g * n_dim * gm_b.stride[0],
                        tla.make_layout(
                            tla.make_shape(k_dim, n_dim),
                            tla.make_stride(1, k_dim),
                            origin_shape=tla.make_shape(k_dim, n_dim),
                            layoutTag=tla.arch.ColumnMajor,
                        ),
                    )
                    tla.make_tensor(
                        gm_sb.ptr + g * n_dim * k_groups,
                        tla.make_layout(
                            tla.make_shape((2, kg_half), (1, n_dim)),
                            tla.make_stride((1, 2), (zero, kg_ru)),
                            origin_shape=tla.make_shape(k_groups, n_dim),
                            layoutTag=tla.arch.ColMajorMxScaleB,
                        ),
                    )
                    slot_begin = max(core_idx * group_cnt * slots_per_expert // core_num - g * slots_per_expert, 0)
                    slot_end = min(
                        (core_idx + 1) * group_cnt * slots_per_expert // core_num - g * slots_per_expert,
                        slots_per_expert,
                    )
                    slots = slot_end - slot_begin
                    last = grid_m * slots
                    if tla.const_expr(paired_waves):
                        even_begin = (slot_begin + 1) // 2
                        even_end = (slot_end + 1) // 2
                        even_count = even_end - even_begin
                        last = (grid_m // 2) * slots + (grid_m % 2) * even_count
                    prefetched = False
                    for owned in tla.range(c0, last):
                        block_row = owned // slots
                        lane = owned % slots
                        block_col = slot_begin + lane
                        col_end = slot_end
                        if tla.const_expr(paired_waves):
                            block_row = block_row * 2
                            block_col = even_begin + lane
                            col_end = even_end
                            if lane >= even_count:
                                block_row = block_row + 1
                                block_col = slot_begin // 2 + lane - even_count
                                col_end = slot_end // 2
                        k_tiles = 28
                        local_rows = current_m - block_row * tm
                        local_rows = min(local_rows, tm)
                        compute_rows = tm
                        if tla.const_expr(_tiling.trim_tail):
                            compute_rows = local_rows
                        tail_c_layout = tla.make_layout_with_tag((compute_rows, 128), tla.Float32, tla.arch.L0Clayout)
                        sid0 = (produced * 2) % c_slots
                        sid1 = (produced * 2 + 1) % c_slots
                        ca = tla.make_tensor(l0c_act + sid0 * tm * 128, tail_c_layout)
                        cb = tla.make_tensor(l0c_act + sid1 * tm * 128, tail_c_layout)
                        fetch_next = block_col + 1 < col_end
                        begin = c0
                        if prefetched:
                            begin = 1
                        local_rows = current_m - block_row * tm
                        local_rows = min(local_rows, tm)
                        for step in tla.range(begin, k_tiles + 1, c1):
                            if step < k_tiles or fetch_next:
                                kk = step
                                source_col = block_col
                                if step >= k_tiles:
                                    kk = step - k_tiles
                                    source_col = block_col + 1
                                local_rows = current_m - block_row * tm
                                local_rows = min(local_rows, tm)
                                if kk % 4 == 0:
                                    tla.wait_flag(pf_free0)
                                elif kk % 4 == 1:
                                    tla.wait_flag(pf_free1)
                                elif kk % 4 == 2:
                                    tla.wait_flag(pf_free2)
                                elif kk % 4 == 3:
                                    tla.wait_flag(pf_free3)
                                pl = tla.make_layout(
                                    tla.make_shape(33792), tla.make_stride(1), layoutTag=tla.arch.VectorLayout
                                )
                                tile_id = g * 24 + source_col
                                if tla.const_expr(_tiling.experts == 14):
                                    physical = (tile_id * 28 + kk) * 33792
                                else:
                                    # The 28-expert pack assigns 21 consecutive columns to each core.
                                    panel = (tile_id - core_idx * 21) * 4 + kk // 7
                                    physical = ((panel * core_num + core_idx) * 7 + kk % 7) * 33792
                                src = tla.make_tensor(gm_b.ptr + physical, pl)
                                dst = tla.make_tensor(l1panel + (kk % 4) * 33792, pl)
                                tla.copy(dst, src, cache_policy=tla.params.CachePolicy.DISABLE)
                                first_row = m_start + block_row * tm
                                if kk == 0 and step < k_tiles:
                                    tla.wait_flag(pin_free)
                                    tla.wait_flag(scale_free)
                                    if first_row != saved_row:
                                        ga = tla.make_tensor(
                                            gm_a.ptr + first_row * k_dim + kk * 128,
                                            tla.make_layout(
                                                tla.make_shape(local_rows, resident_k * 128),
                                                tla.make_stride(k_dim, 1),
                                                layoutTag=tla.arch.RowMajor,
                                            ),
                                        )
                                        pa = tla.make_tensor(
                                            l1a + (0) * tm * 128,
                                            tla.make_layout_with_tag((tm, resident_k * 128), dtype_a, tla.arch.zN),
                                        )
                                        tla.copy(
                                            tla.tile_view(
                                                pa, tla.make_shape(local_rows, resident_k * 128), tla.make_coord(0, 0)
                                            ),
                                            ga,
                                        )
                                        scale_gm = tla.make_tensor(
                                            gm_sa.ptr + first_row * k_groups,
                                            tla.make_layout(
                                                tla.make_shape((1, local_rows), (2, 56)),
                                                tla.make_stride((zero, k_groups), (1, 2)),
                                                origin_shape=tla.make_shape(local_rows, 112),
                                                layoutTag=tla.arch.RowMajorMxScaleA,
                                            ),
                                        )
                                        scale_cache = tla.make_tensor(
                                            l1sa,
                                            tla.make_layout_with_tag((tm, 112), tla.Float8E8M0, tla.arch.zZMxScale),
                                        )
                                        tla.copy(
                                            tla.tile_view(
                                                scale_cache, tla.make_shape(local_rows, 112), tla.make_coord(0, 0)
                                            ),
                                            scale_gm,
                                        )
                                        saved_row = first_row
                                elif kk >= resident_k and (kk - resident_k) % 4 == 0:
                                    stream_slot = ((kk - resident_k) // 4) % 2
                                    if stream_slot == 0:
                                        tla.wait_flag(a_slot0)
                                    else:
                                        tla.wait_flag(a_slot1)
                                    stream_cols = 4 * 128
                                    if tla.const_expr(partial_stream):
                                        stream_cols = min(4, 28 - kk) * 128
                                    ga = tla.make_tensor(
                                        gm_a.ptr + first_row * k_dim + kk * 128,
                                        tla.make_layout(
                                            tla.make_shape(local_rows, stream_cols),
                                            tla.make_stride(k_dim, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        ),
                                    )
                                    pa = tla.make_tensor(
                                        l1a + (resident_k + stream_slot * 4) * tm * 128,
                                        tla.make_layout_with_tag((tm, 4 * 128), dtype_a, tla.arch.zN),
                                    )
                                    tla.copy(
                                        tla.tile_view(
                                            pa, tla.make_shape(local_rows, stream_cols), tla.make_coord(0, 0)
                                        ),
                                        ga,
                                    )
                                if kk % 4 == 0:
                                    tla.set_flag(pf_ready0)
                                elif kk % 4 == 1:
                                    tla.set_flag(pf_ready1)
                                elif kk % 4 == 2:
                                    tla.set_flag(pf_ready2)
                                elif kk % 4 == 3:
                                    tla.set_flag(pf_ready3)
                            if step >= 1:
                                consumer_kk = step - 1
                                consumer_a_tag = tla.arch.zN
                                consumer_b_l1_tag = tla.arch.nZ
                                consumer_b_l1_shape = (128, 256)
                                apos = consumer_kk
                                if consumer_kk >= resident_k:
                                    apos = resident_k + (consumer_kk - resident_k) % 8
                                consumer_l1a_buf = l1a + apos * tm * 128
                                consumer_l1b_act_buf = tla.recast_ptr(
                                    l1panel + (consumer_kk % 4) * 33792 + 0, dtype=dtype_b
                                )
                                consumer_l1sb_act_buf = tla.recast_ptr(
                                    l1panel + (consumer_kk % 4) * 33792 + 32768, dtype=tla.Float8E8M0
                                )
                                consumer_t_l1a = tla.make_tensor(
                                    consumer_l1a_buf, tla.make_layout_with_tag((tm, 128), dtype_a, consumer_a_tag)
                                )
                                consumer_t_l1b_act = tla.make_tensor(
                                    consumer_l1b_act_buf,
                                    tla.make_layout_with_tag(consumer_b_l1_shape, dtype_b, consumer_b_l1_tag),
                                )
                                consumer_t_l1sb_act = tla.make_tensor(
                                    consumer_l1sb_act_buf,
                                    tla.make_layout_with_tag((sk, 256), tla.Float8E8M0, tla.arch.nNMxScale),
                                )
                                if consumer_kk % 4 == 0:
                                    tla.wait_flag(pf_ready0)
                                elif consumer_kk % 4 == 1:
                                    tla.wait_flag(pf_ready1)
                                elif consumer_kk % 4 == 2:
                                    tla.wait_flag(pf_ready2)
                                elif consumer_kk % 4 == 3:
                                    tla.wait_flag(pf_ready3)
                                l0a_buf = l0a0
                                l0b_act_buf = l0b_act0
                                if consumer_kk % 2 == 1:
                                    l0a_buf = l0a1
                                    l0b_act_buf = l0b_act1
                                if consumer_kk % 2 == 0:
                                    tla.wait_flag(l0_free_p0)
                                else:
                                    tla.wait_flag(l0_free_p1)
                                consumer_t_l1a = tla.get_tile(
                                    consumer_t_l1a, tla.make_coord(0, 0), tla.make_shape(compute_rows, 128)
                                )
                                t_l0a = tla.make_tensor_like(l0a_buf, consumer_t_l1a, tla.arch.zN)
                                ba = tla.make_tensor(
                                    l0b_act_buf, tla.make_layout_with_tag((128, 128), dtype_b, tla.arch.nZ)
                                )
                                bb = tla.make_tensor(
                                    l0b_act_buf + 16384, tla.make_layout_with_tag((128, 128), dtype_b, tla.arch.nZ)
                                )
                                scale_panel = tla.make_tensor(
                                    l1sa, tla.make_layout_with_tag((tm, 112), tla.Float8E8M0, tla.arch.zZMxScale)
                                )
                                consumer_t_l1sa = tla.tile_view(
                                    scale_panel, tla.make_shape(compute_rows, 4), tla.make_coord(0, consumer_kk)
                                )
                                tla.copy(t_l0a, consumer_t_l1a, scale=consumer_t_l1sa)
                                if consumer_kk == 27 and not fetch_next:
                                    tla.set_flag(scale_free)
                                tla.copy(
                                    ba,
                                    tla.tile_view(consumer_t_l1b_act, tla.make_shape(128, 128), tla.make_coord(0, 0)),
                                    scale=tla.tile_view(
                                        consumer_t_l1sb_act, tla.make_shape(4, 128), tla.make_coord(0, 0)
                                    ),
                                )
                                tla.set_flag(l0_ready)
                                tla.copy(
                                    bb,
                                    tla.tile_view(consumer_t_l1b_act, tla.make_shape(128, 128), tla.make_coord(0, 1)),
                                    scale=tla.tile_view(
                                        consumer_t_l1sb_act, tla.make_shape(4, 128), tla.make_coord(0, 1)
                                    ),
                                )
                                if consumer_kk == resident_k - 1 and not fetch_next:
                                    tla.set_flag(pin_free)
                                elif consumer_kk >= resident_k and (
                                    (consumer_kk - resident_k) % 4 == 3 or (partial_stream and consumer_kk == 27)
                                ):
                                    if ((consumer_kk - resident_k) // 4) % 2 == 0:
                                        tla.set_flag(a_slot0)
                                    else:
                                        tla.set_flag(a_slot1)
                                if consumer_kk % 4 == 0:
                                    tla.set_flag(pf_free0)
                                elif consumer_kk % 4 == 1:
                                    tla.set_flag(pf_free1)
                                elif consumer_kk % 4 == 2:
                                    tla.set_flag(pf_free2)
                                elif consumer_kk % 4 == 3:
                                    tla.set_flag(pf_free3)
                                tla.set_flag(l0_ready_b)
                                tla.wait_flag(l0_ready)
                                if consumer_kk == 0:
                                    if sid0 == 0:
                                        tla.wait_flag(cf0)
                                    elif sid0 == 1:
                                        tla.wait_flag(cf1)
                                    elif sid0 == 2:
                                        tla.wait_flag(cf2)
                                tla.mmad_mx(ca, t_l0a, ba, init_c=(consumer_kk == 0))
                                if consumer_kk == 27:
                                    tla.set_flag(cr0)
                                tla.wait_flag(l0_ready_b)
                                if consumer_kk == 0:
                                    if sid1 == 0:
                                        tla.wait_flag(cf0)
                                    elif sid1 == 1:
                                        tla.wait_flag(cf1)
                                    elif sid1 == 2:
                                        tla.wait_flag(cf2)
                                tla.mmad_mx(cb, t_l0a, bb, init_c=(consumer_kk == 0))
                                if consumer_kk == 27:
                                    tla.set_flag(cr1)
                                if consumer_kk % 2 == 0:
                                    tla.set_flag(l0_free_p0)
                                else:
                                    tla.set_flag(l0_free_p1)
                        if produced >= 2:
                            tla.cross_core_wait_flag(ub_free, tla.pipes.FIX)
                        top_rows = half
                        bottom_rows = tm - half
                        explicit_split = tla.const_expr(_tiling.use_bf16 or tm == 144)
                        if tla.const_expr(_tiling.trim_tail):
                            top_rows = min(local_rows, half)
                            bottom_rows = local_rows - half
                            explicit_split = (local_rows + 31) // 32 * 16 != half
                        dst_shape = tla.make_layout(
                            tla.make_shape(tm, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                        )
                        dst0 = tla.make_tensor(ub_act + ((produced % 2) * 2 + 0) * half * 128, dst_shape)
                        tla.wait_flag(cr0)
                        if explicit_split:
                            out_0_0 = tla.make_tensor(
                                ub_act + ((produced % 2) * 2 + 0) * half * 128,
                                tla.make_layout(
                                    tla.make_shape(top_rows, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            tla.copy(
                                out_0_0,
                                tla.get_tile(ca, tla.make_coord(0 * half, 0), tla.make_shape(top_rows, 128)),
                                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0),
                            )
                            if tla.const_expr(not _tiling.trim_tail) or local_rows > half:
                                out_0_1 = tla.make_tensor(
                                    ub_act + ((produced % 2) * 2 + 0) * half * 128,
                                    tla.make_layout(
                                        tla.make_shape(bottom_rows, 128),
                                        tla.make_stride(128, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                tla.copy(
                                    out_0_1,
                                    tla.get_tile(ca, tla.make_coord(1 * half, 0), tla.make_shape(bottom_rows, 128)),
                                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1),
                                )
                        else:
                            tla.copy(dst0, ca, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
                        if sid0 == 0:
                            tla.set_flag(cf0)
                        elif sid0 == 1:
                            tla.set_flag(cf1)
                        elif sid0 == 2:
                            tla.set_flag(cf2)
                        dst1 = tla.make_tensor(ub_act + ((produced % 2) * 2 + 1) * half * 128, dst_shape)
                        tla.wait_flag(cr1)
                        if explicit_split:
                            out_1_0 = tla.make_tensor(
                                ub_act + ((produced % 2) * 2 + 1) * half * 128,
                                tla.make_layout(
                                    tla.make_shape(top_rows, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            tla.copy(
                                out_1_0,
                                tla.get_tile(cb, tla.make_coord(0 * half, 0), tla.make_shape(top_rows, 128)),
                                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0),
                            )
                            if tla.const_expr(not _tiling.trim_tail) or local_rows > half:
                                out_1_1 = tla.make_tensor(
                                    ub_act + ((produced % 2) * 2 + 1) * half * 128,
                                    tla.make_layout(
                                        tla.make_shape(bottom_rows, 128),
                                        tla.make_stride(128, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                tla.copy(
                                    out_1_1,
                                    tla.get_tile(cb, tla.make_coord(1 * half, 0), tla.make_shape(bottom_rows, 128)),
                                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1),
                                )
                        else:
                            tla.copy(dst1, cb, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M))
                        if sid1 == 0:
                            tla.set_flag(cf0)
                        elif sid1 == 1:
                            tla.set_flag(cf1)
                        elif sid1 == 2:
                            tla.set_flag(cf2)
                        tla.cross_core_set_flag(ub_ready, tla.pipes.FIX)
                        produced = produced + 1
                        prefetched = fetch_next
                    start_core_idx = start_core_idx + mn_blocks
                m_start = m_start + current_m
            tla.wait_flag(pf_free0)
            tla.wait_flag(pf_free1)
            tla.wait_flag(pf_free2)
            tla.wait_flag(pf_free3)
            tla.wait_flag(scale_free)
            tla.wait_flag(pin_free)
            tla.wait_flag(a_slot0)
            tla.wait_flag(a_slot1)
            if produced > 0:
                tla.cross_core_wait_flag(ub_free, tla.pipes.FIX)
            if produced > 1:
                tla.cross_core_wait_flag(ub_free, tla.pipes.FIX)
            # Consume the final L0 ping-pong credits before exiting.
            tla.wait_flag(l0_free_p0)
            tla.wait_flag(l0_free_p1)
            tla.wait_flag(cf0)
            tla.wait_flag(cf1)
            tla.wait_flag(cf2)
    with tla.vector():
        tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
        core_num = _tiling.core_count
        core_idx = tla.arch.block_idx()
        sub_idx = tla.arch.sub_block_idx()
        start_core_idx = c0
        m_start = c0
        # Index the reciprocal by the largest BF16 exponent in each 32-value group.
        # E8M0 zero and NaN retain their production bit patterns in the lookup table.
        rp = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
        inverse_lut = tla.make_tensor(
            rp, tla.make_layout(tla.make_shape(256), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        )
        with tla.vec.func(mode="simd"):
            lane = tla.arange(0, dtype=tla.Int32)
            for j in tla.range_constexpr(4):
                exponent = tla.add(lane, 64 * j)
                bounded = tla.max(exponent, tla.full(emax, tla.Int32))
                bits = tla.shift_left(tla.sub(tla.full(262, tla.Int32), bounded), 23)
                bits = tla.where(tla.cmp(exponent, 0, "eq"), tla.full(0, tla.Int32), bits)
                bits = tla.where(tla.cmp(exponent, 255, "eq"), tla.full(0x7F810000, tla.Int32), bits)
                tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(j)).store(bits.bitcast(tla.Float32))
        tla.pipe_barrier(tla.pipes.ALL)
        prev_valid = False
        consumed = c0
        prev_out_row = c0
        prev_rows = c0
        prev_cols_valid = c0
        prev_blk_col = c0
        sy_ref = tla.make_tensor(
            gm_sy.ptr, tla.make_layout(tla.make_shape(half, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor)
        )
        y_ref = tla.make_tensor(
            gm_y.ptr,
            tla.make_layout(tla.make_shape(half, 128 // 4), tla.make_stride(128 // 4, 1), layoutTag=tla.arch.RowMajor),
        )
        ub_y_half = tla.make_tensor_like(ub_y, y_ref, tla.arch.RowMajor)
        ub_y_f8 = tla.make_tensor(
            tla.recast_ptr(ub_y, dtype=out_dtype),
            tla.make_layout(tla.make_shape(half, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor),
        )
        ub_sy_half = tla.make_tensor_like(ub_sy, sy_ref, tla.arch.RowMajor)
        first_e = (core_idx * group_cnt * slots_per_expert // core_num) // slots_per_expert
        last_e = ((core_idx + 1) * group_cnt * slots_per_expert // core_num - 1) // slots_per_expert
        if tla.const_expr(cumulative):
            if first_e > 0:
                m_start = group_list[first_e - 1].to(tla.Int32)
        else:
            for before in tla.range(first_e):
                m_start = m_start + group_list[before].to(tla.Int32)
        for g in tla.range(first_e, last_e + 2):
            current_m = c1
            if g <= last_e:
                current_m = group_list[g].to(tla.Int32)
                if tla.const_expr(cumulative):
                    current_m = current_m - m_start
            if current_m > 0:
                grid_m = (current_m + tm - 1) // tm
                mn_blocks = grid_m * grid_n
                slot_begin = max(core_idx * group_cnt * slots_per_expert // core_num - g * slots_per_expert, 0)
                slot_end = min(
                    (core_idx + 1) * group_cnt * slots_per_expert // core_num - g * slots_per_expert, slots_per_expert
                )
                slots = slot_end - slot_begin
                last = grid_m * slots
                if tla.const_expr(paired_waves):
                    even_begin = (slot_begin + 1) // 2
                    even_end = (slot_end + 1) // 2
                    even_count = even_end - even_begin
                    last = (grid_m // 2) * slots + (grid_m % 2) * even_count
                if g > last_e:
                    slots = c1
                    last = c1
                for owned in tla.range(c0, last):
                    block_row = owned // slots
                    lane = owned % slots
                    block_col = slot_begin + lane
                    if tla.const_expr(paired_waves):
                        block_row = block_row * 2
                        block_col = even_begin + lane
                        if lane >= even_count:
                            block_row = block_row + 1
                            block_col = slot_begin // 2 + lane - even_count
                    out_row = m_start + block_row * tm + sub_idx * half
                    has_block = g <= last_e
                    rows = current_m - block_row * tm - sub_idx * half
                    rows = min(rows, half)
                    if sub_idx == 1 and rows > tm - half:
                        rows = tm - half
                    cols_valid = 128
                    if prev_valid:
                        tla.cross_core_wait_flag(ub_ready, tla.pipes.VECTOR)
                        stripe = tla.make_layout(
                            tla.make_shape(half, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                        )
                        ub_act_half = tla.make_tensor(ub_act + (consumed % 2) * half * 256, stripe)
                        ub_gate_half = tla.make_tensor(ub_act + (consumed % 2) * half * 256 + half * 128, stripe)
                        if prev_rows > 0:
                            mtx_ub_out.lock(pipe=tla.pipes.VECTOR)
                            gm_y_t = tla.get_tile(
                                gm_y,
                                tla.make_coord(prev_out_row, prev_blk_col * (128 // 4)),
                                tla.make_shape(prev_rows, prev_cols_valid // 4),
                            )
                            gm_sy_t = tla.get_tile(
                                gm_sy, tla.make_coord(prev_out_row, prev_blk_col), tla.make_shape(prev_rows, 1)
                            )
                            with tla.vec.func(mode="simd"):
                                m_src = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                                m_lo = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
                                v7F80 = tla.full(32640, tla.Int32)
                                v_zero = tla.full(0, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo)
                                high_mask = tla.cmp(tla.arange(0, dtype=tla.Int32), 32, "ge")
                                cast_f8 = tla.params.CastParams(
                                    reg_slot=tla.params.RegSlot.ZERO,
                                    sat_mode=tla.params.SatMode.SAT,
                                    round_mode=tla.params.RoundMode.CAST_RINT,
                                )
                                for r in tla.range(c0, prev_rows, c1):
                                    scale_word = v_zero
                                    for chunk in tla.range_constexpr(2):
                                        col = chunk * 64
                                        if tla.const_expr(_tiling.use_bf16):
                                            a_reg = tla.get_tile(
                                                ub_act_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                            ).load(
                                                tla.params.NormalLoadParams(
                                                    load_dist=tla.params.LoadDist.DIST_UNPACK_B16
                                                )
                                            )
                                            g_reg = tla.get_tile(
                                                ub_gate_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                            ).load(
                                                tla.params.NormalLoadParams(
                                                    load_dist=tla.params.LoadDist.DIST_UNPACK_B16
                                                )
                                            )
                                            narrow = tla.params.CastParams(
                                                reg_slot=tla.params.RegSlot.ZERO,
                                                sat_mode=tla.params.SatMode.NOSAT,
                                                round_mode=tla.params.RoundMode.CAST_RINT,
                                            )
                                            widen = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
                                            gate = a_reg.to(tla.Float32, widen)
                                            up = g_reg.to(tla.Float32, widen)
                                        else:
                                            a_reg = tla.get_tile(
                                                ub_act_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                            ).load()
                                            g_reg = tla.get_tile(
                                                ub_gate_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                            ).load()
                                            narrow = tla.params.CastParams(
                                                reg_slot=tla.params.RegSlot.ZERO,
                                                sat_mode=tla.params.SatMode.NOSAT,
                                                round_mode=tla.params.RoundMode.CAST_RINT,
                                            )
                                            widen = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
                                            gate = a_reg.to(tla.BFloat16, narrow).to(tla.Float32, widen)
                                            up = g_reg.to(tla.BFloat16, narrow).to(tla.Float32, widen)
                                        one = tla.full(1.0, tla.Float32)
                                        abs_gate = tla.abs(gate)
                                        gate_exp = tla.exp(tla.mul(abs_gate, -2.0 / beta))
                                        sig_exp = tla.exp(tla.neg(abs_gate))
                                        gate_num = tla.sub(one, gate_exp)
                                        gate_num = tla.where(
                                            tla.cmp(gate, 0.0, "ge"), gate_num, tla.neg(tla.mul(gate_num, sig_exp))
                                        )
                                        gate_den = tla.mul(tla.add(gate_exp, 1.0), tla.add(sig_exp, 1.0))
                                        up_exp = tla.exp(tla.mul(tla.abs(up), -2.0 / linear_beta))
                                        up_num = tla.sub(one, up_exp)
                                        up_num = tla.where(tla.cmp(up, 0.0, "ge"), up_num, tla.neg(up_num))
                                        numerator = tla.mul(tla.mul(gate_num, up_num), beta * linear_beta)
                                        denominator = tla.mul(gate_den, tla.add(up_exp, 1.0))
                                        s_val = tla.div(numerator, denominator)
                                        s_bf = s_val.to(
                                            tla.BFloat16,
                                            tla.params.CastParams(
                                                reg_slot=tla.params.RegSlot.ZERO,
                                                sat_mode=tla.params.SatMode.NOSAT,
                                                round_mode=tla.params.RoundMode.CAST_RINT,
                                            ),
                                        ).to(tla.Float32, tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO))
                                        s_bf16 = tla.shift_right(s_bf.bitcast(tla.Int32), 16)
                                        exp_bits = tla.bitwise_and(s_bf16, v7F80)
                                        max_lo = exp_bits.reduce(tla.ReductionOp.MAX, mask=m_lo)
                                        max_hi = exp_bits.reduce(tla.ReductionOp.MAX, mask=high_mask)
                                        lo_exp = tla.shift_right(max_lo, 7)
                                        hi_exp = tla.shift_right(max_hi, 7)
                                        lo_byte = tla.max(tla.sub(lo_exp, 8), v_zero)
                                        hi_byte = tla.max(tla.sub(hi_exp, 8), v_zero)
                                        byte_lo = tla.add(
                                            lo_byte, tla.shift_left(tla.shift_right(tla.add(lo_exp, 1), 8), 3)
                                        )
                                        byte_hi = tla.add(
                                            hi_byte, tla.shift_left(tla.shift_right(tla.add(hi_exp, 1), 8), 3)
                                        )
                                        index = tla.where(
                                            m_lo, tla.full(lo_exp, tla.Int32), tla.full(hi_exp, tla.Int32)
                                        )
                                        inv = tla.gather(
                                            tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(0)),
                                            index,
                                            mask=m_src,
                                        )
                                        scaled = tla.mul(s_bf, inv, mask=m_src)
                                        upper = tla.full(clamp_value, tla.Float32)
                                        lower = tla.full(-clamp_value, tla.Float32)
                                        scaled = tla.where(tla.cmp(scaled, upper, "gt"), upper, scaled)
                                        scaled = tla.where(tla.cmp(scaled, lower, "lt"), lower, scaled)
                                        y_chunk = tla.get_tile(ub_y_f8, tla.make_coord(r, col), tla.make_shape(1, 64))
                                        y_chunk.store(
                                            scaled.to(out_dtype, cast_f8, mask=m_src),
                                            tla.params.NormalStoreParams(
                                                store_dist=tla.params.StoreDist.DIST_PACK4_B32
                                            ),
                                        )
                                        word16 = tla.bitwise_or(byte_lo, tla.shift_left(byte_hi, 8))
                                        scale_word = tla.bitwise_or(scale_word, tla.shift_left(word16, chunk * 16))
                                    sy_cell = tla.get_tile(ub_sy_half, tla.make_coord(r, 0), tla.make_shape(1, 1))
                                    sy_cell.store(scale_word)
                            mtx_ub_out.unlock(pipe=tla.pipes.VECTOR)
                            mtx_ub_out.lock(pipe=tla.pipes.MTE3)
                            tla.copy(gm_y_t, ub_y_half)
                            tla.copy(gm_sy_t, ub_sy_half)
                            mtx_ub_out.unlock(pipe=tla.pipes.MTE3)
                        tla.cross_core_set_flag(ub_free, tla.pipes.VECTOR)
                        consumed = consumed + 1
                    if has_block:
                        prev_out_row = out_row
                        prev_rows = rows
                        prev_cols_valid = cols_valid
                        prev_blk_col = block_col
                        prev_valid = True
                    else:
                        prev_valid = False
                start_core_idx = start_core_idx + mn_blocks
            if g <= last_e:
                m_start = m_start + current_m
        if tla.const_expr(cumulative):
            m_start = group_list[group_cnt - 1].to(tla.Int32)
        else:
            for remaining in tla.range(last_e + 1, group_cnt):
                m_start = m_start + group_list[remaining].to(tla.Int32)
        if m_start < gm_y.origin_shape[0]:
            zeros_row = tla.make_tensor(
                tail_buffer,
                tla.make_layout(tla.make_shape(1, 768), tla.make_stride(768, 1), layoutTag=tla.arch.RowMajor),
            )
            zeros_scale = tla.make_tensor(
                tail_buffer, tla.make_layout(tla.make_shape(1, 24), tla.make_stride(24, 1), layoutTag=tla.arch.RowMajor)
            )
            flat_row = tla.make_tensor(tail_buffer, tla.make_layout(tla.make_shape(768), tla.make_stride(1)))
            with tla.vec.func(mode="simd"):
                zero_reg = tla.full(0, tla.Int32)
                for tile_i in tla.range(12):
                    tla.tile_view(flat_row, tla.make_shape(64), tla.make_coord(tile_i)).store(zero_reg)
            tail_ready = tla.flag("tail_ready", tla.pipes.VECTOR, tla.pipes.MTE3)
            tla.set_flag(tail_ready)
            tla.wait_flag(tail_ready)
            for row in tla.range(m_start + core_idx * 2 + sub_idx, gm_y.origin_shape[0], core_num * 2):
                tail_y = tla.get_tile(gm_y, tla.make_coord(row, 0), tla.make_shape(1, 768))
                tail_sy = tla.get_tile(gm_sy, tla.make_coord(row, 0), tla.make_shape(1, 24))
                tla.copy(tail_y, zeros_row)
                tla.copy(tail_sy, zeros_scale)


def prepare_weight(weight):
    """Convert the stacked, N-major model weight once after checkpoint loading."""
    if weight.ndim != 3 or weight.dtype != torch.float4_e2m1fn_x2:
        raise ValueError("expected a stacked [G, N, K/2] E2M1 weight")
    if torch_npu.get_npu_format(weight) in (29, 50):
        weight = torch_npu.npu_format_cast(weight, 2)
    e, n, pk = weight.shape
    b = weight.view(torch.uint8)
    lut = torch.tensor(
        [0, 48, 56, 60, 64, 68, 72, 76, 128, 176, 184, 188, 192, 196, 200, 204], device=b.device, dtype=torch.uint8
    )
    # Bound checkpoint preparation memory by converting one expert at a time.
    result = torch.empty((e, n, pk * 2), device=b.device, dtype=torch.int8)
    for i in range(e):
        low = lut[(b[i] & 15).long()]
        high = lut[(b[i] >> 4).long()]
        tile = torch.stack((low, high), dim=-1).reshape(n // 128, 128, pk // 64, 4, 32).permute(0, 2, 3, 1, 4)
        result[i].copy_(tile.contiguous().view(n, pk * 2).view(torch.int8))
    return result


def _bind(tensor, dtype=None, tag=None, shape=None):
    if tag is None:
        tag = tla.arch.RowMajor
    return from_dlpack(tensor, layout_tag=tag, element_type=dtype, origin_shape=shape).mark_layout_dynamic()


PREFILL_ROWS = range(2689, 4193)


def _prefill_schedule(rows):
    if rows <= 3136:
        return 112, grouped_situ_fixed_kernel
    if rows <= 3584:
        return 128, grouped_situ_kernel
    if rows <= 4032:
        return 144, grouped_situ_fixed_kernel
    if rows == 4192:
        return 160, grouped_situ_kernel
    return 160, grouped_situ_fixed_kernel


def run(x, x_scale, weight, weight_scale, group_list, group_list_type=1, beta=4.0, linear_beta=25.0):
    """Run on the caller's stream. A prepared weight skips the NZ conversion."""
    if group_list_type not in (0, 1) or beta <= 0 or linear_beta <= 0:
        raise ValueError("expected cumulative or count routing and positive SiTU coefficients")
    if x.ndim != 2 or weight.ndim != 3:
        raise ValueError("expected rank-two activations and rank-three expert weights")
    m, k = x.shape
    e, n, pk = weight.shape
    if m not in range(1, 4193 if e == 28 else 4097) or (e not in (14, 28) or (n, k) != (6144, 3584)):
        raise ValueError("unsupported prefill row count or W13 shape")
    if pk != k + k // 32 or k % 128 or n % 256:
        raise ValueError("this kernel requires packed K, K divisible by 128, N divisible by 256")
    if weight.dtype != torch.int8:
        raise ValueError("prepare W13 before launch")
    if torch_npu.get_npu_format(weight) in (29, 50):
        weight = prepare_weight(weight)
    if x.dtype != torch.float8_e4m3fn or group_list.dtype != torch.int64:
        raise ValueError("expected E4M3 activations and int64 routing")
    if x_scale.dtype != torch.float8_e8m0fnu or weight_scale.dtype != torch.float8_e8m0fnu:
        raise ValueError("expected E8M0 scales")
    if group_list.shape != (e,) or x_scale.shape != (m, k // 64, 2) or weight_scale.shape != (e, n, k // 64, 2):
        raise ValueError("scale or group list shape mismatch")
    for tensor in (x, x_scale, weight, weight_scale, group_list):
        if tensor.device != x.device or not tensor.is_contiguous():
            raise ValueError("all inputs must be contiguous and resident on the same device")
    out = torch.empty((m, n // 2), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((m, n // 128, 2), dtype=torch.uint8, device=x.device)
    if m == 0:
        return out, scales.view(torch.float8_e8m0fnu)
    args = (
        _bind(x.view(torch.int8), tla.Float8E4M3FN),
        _bind(weight.view(torch.int8).reshape(e * n, pk), tla.Int8),
        _bind(x_scale.view(torch.int8).reshape(m, k // 32), tla.Float8E8M0, tla.arch.RowMajorMxScaleA, (m, k // 32)),
        _bind(weight_scale.view(torch.int8).reshape(e * n, k // 32), tla.Float8E8M0),
        from_dlpack(group_list, layout_tag=tla.arch.RowMajor).mark_compact_shape_dynamic(0),
        _bind(out.view(torch.int32), tla.Int32),
        _bind(scales.reshape(m, n // 64).view(torch.int32), tla.Int32),
    )
    tile_rows, kernel = _prefill_schedule(m)
    if e == 14:
        tile_rows = min(((m + 13) // 14 + 15) // 16 * 16, 256)
        if (m + 13) // 14 > 256:
            tile_rows = 160
        kernel = grouped_situ_fixed_kernel
    tiling = GmmTilingParams(
        tm=tile_rows, experts=e, use_bf16=(e == 14 and m <= 3584 and tile_rows != 160), trim_tail=(e == 14 and m > 3584)
    )
    # Dynamic layout bindings permit reuse across different M, routes and operand addresses.
    with torch.npu.device(x.device):
        stream = torch.npu.current_stream(x.device)
        key = (
            x.device,
            e,
            id(kernel),
            tiling.tm,
            tiling.use_bf16,
            tiling.trim_tail,
            group_list_type,
            float(beta),
            float(linear_beta),
        )
        artifact = _COMPILED.get(key)
        if artifact is None:
            artifact = tla.compile(
                kernel,
                *args,
                tiling,
                group_list_type == 0,
                float(beta),
                float(linear_beta),
                options="--npu-arch 3510",
            )
            _COMPILED[key] = artifact
        artifact(*args, block_num=tiling.core_count, stream=stream.npu_stream)
    return out, scales.view(torch.float8_e8m0fnu)


_COMPILED = {}


def prepare_weight_scale(scale):
    e, n, pairs, _ = scale.shape
    return (
        scale.view(torch.uint8)
        .reshape(e, n // 128, 8, 16, pairs // 2, 2, 2)
        .permute(0, 1, 4, 2, 5, 3, 6)
        .contiguous()
        .view(scale.shape)
        .view(scale.dtype)
    )


def join_panels(w, ws):
    e, n, k = w.shape
    nt, kt = n // 128, k // 128
    a, b = w.view(e, nt, kt, 16384).chunk(2, dim=1)
    sa, sb = ws.view(torch.int8).view(e, nt, kt, 512).chunk(2, dim=1)
    ab = torch.cat((a.reshape(e, nt // 2, kt, 4, 4096), b.reshape(e, nt // 2, kt, 4, 4096)), dim=-1).reshape(
        e, nt // 2, kt, 32768
    )
    if e == 14:
        return torch.cat((ab, sa, sb), dim=-1).reshape(e, n, k + k // 32)
    panels = torch.cat((ab, sa, sb), dim=-1).reshape(-1, e * 8 // 7, 21, 4, 7, 33792)
    return panels.permute(0, 2, 3, 1, 4, 5).contiguous().reshape(e, n, k + k // 32)
