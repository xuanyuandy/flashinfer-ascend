# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Balanced 32-core (10.5 tiles/core) CATLASS DSL decode kernels for 14-expert Kimi W13."""

import catlass.tla as tla


@tla.kernel
def grouped_situ_e14_m16_balanced_kernel(
    gx: tla.Tensor,
    gs: tla.Tensor,
    gw: tla.Tensor,
    gsb: tla.Tensor,
    gm_y: tla.Tensor,
    gm_sy: tla.Tensor,
    route: tla.Tensor,
    cumulative: tla.Constexpr[bool],
):
    """32-core balanced 10.5-tile E=14 kernel for M=14..224 (tile_rows=16).

    Uses 28/28 L0A activation residency, a 3-deep L1 weight queue, 3-slot HBM
    weight prefetching, zero-stall startup, hardware unit_flag=0b11, and a
    one-shot tail drain.
    """
    core_idx = tla.arch.block_idx()
    pair = core_idx // 2
    side = core_idx % 2
    split_tile = pair * 21 + 10
    first_tile = pair * 21 if side == 0 else (pair * 21 + 20)
    weight_slots = 3
    prefetch_slots = 3
    slot_bytes = 65536 + 1536
    dt = tla.Float8E4M3FN
    st = tla.Float8E8M0
    la = tla.allocate(28 * 16 * 128, dt, tla.AddressSpace.l1, 512)
    las = tla.allocate(2 * 2048, st, tla.AddressSpace.l1, 512)
    lb = tla.allocate((weight_slots * 2) * slot_bytes, dt, tla.AddressSpace.l1, 512)
    lbs = tla.allocate(2 * 28 * 1024, st, tla.AddressSpace.l1, 512)
    aa = tla.allocate(28 * 16 * 128, dt, tla.AddressSpace.l0a, 1024)
    bb = tla.allocate(2 * 128 * 256, dt, tla.AddressSpace.l0b, 1024)
    cc = tla.allocate(2 * 16 * 256, tla.Float32, tla.AddressSpace.l0c, 1024)
    scratch = tla.allocate(2 * 16 * 256, tla.BFloat16, tla.AddressSpace.ub, 256)
    ready = tla.cross_flag("weight_ready", mode=4)
    free = tla.cross_flag("weight_free", mode=4)
    result = tla.cross_flag("projection_ready")
    result_free = tla.cross_flag("projection_free")
    with tla.cube():
        input_ready = tla.flag("input_ready", tla.pipes.MTE2, tla.pipes.MTE1)
        input_free = tla.flag("input_free", tla.pipes.MTE1, tla.pipes.MTE2)
        l0_ready_a0 = tla.flag("l0_ready_a0", tla.pipes.MTE1, tla.pipes.CUBE)
        l0_ready_a1 = tla.flag("l0_ready_a1", tla.pipes.MTE1, tla.pipes.CUBE)
        slot0 = tla.flag("mx_slot0", tla.pipes.CUBE, tla.pipes.MTE1)
        slot1 = tla.flag("mx_slot1", tla.pipes.CUBE, tla.pipes.MTE1)
        cfree0 = tla.flag("c_free0", tla.pipes.FIX, tla.pipes.CUBE)
        cfree1 = tla.flag("c_free1", tla.pipes.FIX, tla.pipes.CUBE)
        ar = tla.make_layout_with_tag((16, 128), dt, tla.arch.zN)
        br_full = tla.make_layout_with_tag((128, 256), dt, tla.arch.nZ)
        br_half = tla.make_layout_with_tag((128, 128), dt, tla.arch.nZ)
        c_layout_full = tla.make_layout_with_tag((16, 256), tla.Float32, tla.arch.L0Clayout)
        c_layout_half = tla.make_layout_with_tag((16, 128), tla.Float32, tla.arch.L0Clayout)
        scale_panel_layout = tla.make_layout_with_tag((16, 112), st, tla.arch.zZMxScale)
        scale_b = tla.make_layout_with_tag((4, 256), st, tla.arch.nNMxScale)
        scale_b_half = tla.make_layout_with_tag((4, 128), st, tla.arch.nNMxScale)
        scale_mem = tla.make_layout(tla.make_shape(28 * 1024), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        scale_mem_half = tla.make_layout(tla.make_shape(28 * 512), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        scale_ready = tla.flag("scale_prefetch", tla.pipes.MTE2, tla.pipes.MTE1)
        scale_empty0 = tla.flag("scale_empty0", tla.pipes.MTE1, tla.pipes.MTE2)
        scale_empty1 = tla.flag("scale_empty1", tla.pipes.MTE1, tla.pipes.MTE2)
        tla.copy(
            tla.make_tensor(tla.recast_ptr(lbs, dtype=tla.Int8), scale_mem),
            tla.make_tensor(tla.recast_ptr(gsb.ptr + first_tile * 28 * 1024, dtype=tla.Int8), scale_mem),
        )
        tla.set_flag(scale_ready)
        lo_tile = pair * 21 if side == 0 else split_tile
        hi_tile = split_tile if side == 0 else pair * 21 + 20
        first_group = lo_tile // 24
        last_group = hi_tile // 24
        first_row = 0
        if tla.const_expr(cumulative):
            if first_group > 0:
                first_row = route[first_group - 1].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32) - first_row
            count1 = route[last_group].to(tla.Int32) - (first_row + count0)
        else:
            for group in tla.range(first_group):
                first_row = first_row + route[group].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32)
            count1 = route[last_group].to(tla.Int32)
        maximum = count0
        if last_group != first_group and count1 > maximum:
            maximum = count1
        num_waves = (maximum + 15) // 16
        if num_waves == 0:
            tla.wait_flag(scale_ready)
        for wave in tla.range(num_waves):
            tla.set_flag(slot0)
            tla.set_flag(slot1)
            tla.set_flag(input_free)
            tla.set_flag(cfree0)
            tla.set_flag(cfree1)
            prefetched = False
            if wave == 0:
                prefetched = True
                tla.set_flag(scale_empty1)
            else:
                tla.set_flag(scale_empty0)
                tla.set_flag(scale_empty1)
            prev = -1
            for turn in tla.range(10):
                c_full = tla.make_tensor(cc + (turn % 2) * 16 * 256, c_layout_full)
                tile = (pair * 21 + turn) if side == 0 else (pair * 21 + 20 - turn)
                next_tile = (pair * 21 + turn + 1) if side == 0 else (pair * 21 + 19 - turn)
                expert = tile // 24
                is_second = expert != first_group
                scale_panel = tla.make_tensor(las + (2048 if is_second else 0), scale_panel_layout)
                base_row = first_row + wave * 16
                active = count0 - wave * 16
                if is_second:
                    base_row = first_row + count0 + wave * 16
                    active = count1 - wave * 16
                active = min(active, 16)
                if active <= 0:
                    active = 1
                    base_row = 0
                refresh = expert != prev
                if refresh:
                    tla.wait_flag(input_free)
                    full_a = tla.make_tensor(la, tla.make_layout_with_tag((16, 3584), dt, tla.arch.zN))
                    ga = tla.make_tensor(
                        gx.ptr + base_row * 3584,
                        tla.make_layout(
                            tla.make_shape(active, 3584), tla.make_stride(3584, 1), layoutTag=tla.arch.RowMajor
                        ),
                    )
                    gsa = tla.make_tensor(
                        gs.ptr + base_row * 112,
                        tla.make_layout(
                            tla.make_shape((1, active), (2, 56)),
                            tla.make_stride((112, 112), (1, 2)),
                            origin_shape=tla.make_shape(active, 112),
                            layoutTag=tla.arch.RowMajorMxScaleA,
                        ),
                    )
                    tla.copy(tla.tile_view(full_a, tla.make_shape(active, 3584), tla.make_coord(0, 0)), ga)
                    tla.copy(tla.tile_view(scale_panel, tla.make_shape(active, 112), tla.make_coord(0, 0)), gsa)
                    prev = expert
                if prefetched:
                    tla.wait_flag(scale_ready)
                    if refresh:
                        tla.set_flag(input_ready)
                        tla.wait_flag(input_ready)
                else:
                    if turn % 2 == 0:
                        tla.wait_flag(scale_empty0)
                    else:
                        tla.wait_flag(scale_empty1)
                    tla.copy(
                        tla.make_tensor(tla.recast_ptr(lbs + (turn % 2) * 28 * 1024, dtype=tla.Int8), scale_mem),
                        tla.make_tensor(tla.recast_ptr(gsb.ptr + tile * 28 * 1024, dtype=tla.Int8), scale_mem),
                    )
                    tla.set_flag(input_ready)
                    tla.wait_flag(input_ready)
                for batch_no in tla.range_constexpr(7):
                    if tla.const_expr(batch_no == 2):
                        if turn % 2 == 0:
                            tla.wait_flag(scale_empty1)
                        else:
                            tla.wait_flag(scale_empty0)
                        if turn < 9:
                            tla.copy(
                                tla.make_tensor(
                                    tla.recast_ptr(lbs + ((turn + 1) % 2) * 28 * 1024, dtype=tla.Int8), scale_mem
                                ),
                                tla.make_tensor(
                                    tla.recast_ptr(gsb.ptr + next_tile * 28 * 1024, dtype=tla.Int8), scale_mem
                                ),
                            )
                        else:
                            tla.copy(
                                tla.make_tensor(tla.recast_ptr(lbs, dtype=tla.Int8), scale_mem_half),
                                tla.make_tensor(
                                    tla.recast_ptr(gsb.ptr + split_tile * 28 * 1024 + side * 28 * 512, dtype=tla.Int8),
                                    scale_mem_half,
                                ),
                            )
                        tla.set_flag(scale_ready)
                    epoch = turn * 7 + batch_no
                    for j in tla.range_constexpr(4):
                        k = batch_no * 4 + j
                        if tla.const_expr(j % 2 == 0):
                            tla.wait_flag(slot0)
                        else:
                            tla.wait_flag(slot1)
                        a = tla.make_tensor(aa + k * 16 * 128, ar)
                        if refresh:
                            tla.copy(
                                a,
                                tla.make_tensor(la + k * 16 * 128, ar),
                                scale=tla.tile_view(scale_panel, tla.make_shape(16, 4), tla.make_coord(0, k)),
                            )
                        if tla.const_expr(j == 0):
                            tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=1)
                        elif tla.const_expr(j == 2):
                            tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=0)
                        l1b_tile = tla.make_tensor(
                            lb + ((epoch % weight_slots) * 2 + j // 2) * slot_bytes + (j % 2) * 32768, br_full
                        )
                        l1sb_tile = tla.make_tensor(lbs + ((turn % 2) * 28 + k) * 1024, scale_b)
                        b_full = tla.make_tensor(bb + (j % 2) * 32768, br_full)
                        tla.copy(b_full, l1b_tile, scale=l1sb_tile)
                        if tla.const_expr(k == 27):
                            if turn % 2 == 0:
                                tla.set_flag(scale_empty0)
                            else:
                                tla.set_flag(scale_empty1)
                            if turn < 9 and next_tile // 24 != expert:
                                tla.set_flag(input_free)
                        if tla.const_expr(j == 1):
                            tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                        elif tla.const_expr(j == 3):
                            tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                        if tla.const_expr(j % 2 == 0):
                            tla.set_flag(l0_ready_a0)
                            tla.wait_flag(l0_ready_a0)
                        else:
                            tla.set_flag(l0_ready_a1)
                            tla.wait_flag(l0_ready_a1)
                        if tla.const_expr(k == 0):
                            if turn % 2 == 0:
                                tla.wait_flag(cfree0)
                            else:
                                tla.wait_flag(cfree1)
                        tla.mmad_mx(c_full, a, b_full, init_c=(k == 0), unit_flag=(3 if k == 27 else 2))
                        if tla.const_expr(j % 2 == 0):
                            tla.set_flag(slot0)
                        else:
                            tla.set_flag(slot1)
                prefetched = True
                if turn >= 2:
                    tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
                dst_full = tla.make_tensor(
                    scratch + (turn % 2) * 16 * 256,
                    tla.make_layout(tla.make_shape(16, 256), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor),
                )
                tla.copy(
                    dst_full,
                    c_full,
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=3),
                )
                if turn % 2 == 0:
                    tla.set_flag(cfree0)
                else:
                    tla.set_flag(cfree1)
                tla.cross_core_set_flag(result, tla.pipes.FIX)
            # === turn == 10: half N128 tile (all 28 A blocks already in L0A!) ===
            ca_half = tla.make_tensor(cc, c_layout_half)
            scale_panel_h = tla.make_tensor(
                las + (2048 if (split_tile // 24 != first_group) else 0), scale_panel_layout
            )
            tla.wait_flag(scale_ready)
            for batch_h in tla.range_constexpr(7):
                epoch_h = 70 + batch_h
                for j_h in tla.range_constexpr(4):
                    k_h = batch_h * 4 + j_h
                    if tla.const_expr(j_h % 2 == 0):
                        tla.wait_flag(slot0)
                    else:
                        tla.wait_flag(slot1)
                    a_h = tla.make_tensor(aa + k_h * 16 * 128, ar)
                    if prev < 0:
                        tla.copy(
                            a_h,
                            tla.make_tensor(la, ar),
                            scale=tla.tile_view(scale_panel_h, tla.make_shape(16, 4), tla.make_coord(0, k_h)),
                        )
                    if tla.const_expr(j_h == 0):
                        tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=1)
                    elif tla.const_expr(j_h == 2):
                        tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=0)
                    l1b_half = tla.make_tensor(
                        lb + ((epoch_h % weight_slots) * 2 + j_h // 2) * slot_bytes + (j_h % 2) * 16384, br_half
                    )
                    l1sb_half = tla.make_tensor(lbs + k_h * 512, scale_b_half)
                    ba_h = tla.make_tensor(bb + (j_h % 2) * 32768, br_half)
                    tla.copy(ba_h, l1b_half, scale=l1sb_half)
                    if tla.const_expr(k_h == 27):
                        tla.set_flag(scale_empty0)
                        tla.set_flag(input_free)
                    if tla.const_expr(j_h == 1):
                        tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                    elif tla.const_expr(j_h == 3):
                        tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                    if tla.const_expr(j_h % 2 == 0):
                        tla.set_flag(l0_ready_a0)
                        tla.wait_flag(l0_ready_a0)
                    else:
                        tla.set_flag(l0_ready_a1)
                        tla.wait_flag(l0_ready_a1)
                    if tla.const_expr(k_h == 0):
                        tla.wait_flag(cfree0)
                    tla.mmad_mx(ca_half, a_h, ba_h, init_c=(k_h == 0), unit_flag=(3 if k_h == 27 else 2))
                    if tla.const_expr(j_h % 2 == 0):
                        tla.set_flag(slot0)
                    else:
                        tla.set_flag(slot1)
            tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
            half_dst = tla.make_tensor(
                scratch,
                tla.make_layout(tla.make_shape(16, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor),
            )
            tla.copy(
                half_dst,
                ca_half,
                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=3),
            )
            tla.set_flag(cfree0)
            tla.cross_core_set_flag(result, tla.pipes.FIX)
            tla.wait_flag(cfree0)
            tla.wait_flag(cfree1)
            tla.wait_flag(slot0)
            tla.wait_flag(slot1)
            tla.wait_flag(scale_empty0)
            tla.wait_flag(scale_empty1)
            tla.wait_flag(input_free)
            tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
            tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
    with tla.vector():
        tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
        beta = 4.0
        linear_beta = 25.0
        clamp_value = 448.0
        out_dtype = tla.Float8E4M3FN
        y = tla.allocate(16 * 32, tla.Int32, tla.AddressSpace.ub, 256)
        sy = tla.allocate(16 * 8, tla.Int32, tla.AddressSpace.ub, 256)
        pk = tla.allocate(prefetch_slots * 32768, tla.Int8, tla.AddressSpace.ub, 256)
        ex = tla.allocate(4 * 32768, tla.Int8, tla.AddressSpace.ub, 256)
        pk_layout = tla.make_layout(tla.make_shape(32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        pk_layout_half = tla.make_layout(tla.make_shape(16384), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        vector_layout = tla.make_layout(tla.make_shape(2 * 32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        vector_layout_half = tla.make_layout(tla.make_shape(32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        transport = tla.make_layout_with_tag((4 * 128, 128), dt, tla.arch.zN)
        transport_half = tla.make_layout_with_tag((2 * 128, 128), dt, tla.arch.zN)
        loaded0 = tla.flag("loaded0", tla.pipes.MTE2, tla.pipes.VECTOR)
        loaded1 = tla.flag("loaded1", tla.pipes.MTE2, tla.pipes.VECTOR)
        loaded2 = tla.flag("loaded2", tla.pipes.MTE2, tla.pipes.VECTOR)
        empty0 = tla.flag("empty0", tla.pipes.VECTOR, tla.pipes.MTE2)
        empty1 = tla.flag("empty1", tla.pipes.VECTOR, tla.pipes.MTE2)
        empty2 = tla.flag("empty2", tla.pipes.VECTOR, tla.pipes.MTE2)
        mapped = tla.flag("mapped", tla.pipes.VECTOR, tla.pipes.MTE3)
        empty_out0 = tla.flag("empty_out0", tla.pipes.MTE3, tla.pipes.VECTOR)
        empty_out1 = tla.flag("empty_out1", tla.pipes.MTE3, tla.pipes.VECTOR)
        wr = tla.flag("write", tla.pipes.VECTOR, tla.pipes.MTE3)
        done = tla.flag("done", tla.pipes.MTE3, tla.pipes.VECTOR)
        rp = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
        inverse_lut = tla.make_tensor(
            rp, tla.make_layout(tla.make_shape(256), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        )
        sub_id = tla.arch.sub_block_idx()
        inv_sub = 1 - sub_id
        src_p0 = gw.ptr + ((first_tile * 7 + 0) * 2 + inv_sub) * 32768
        src_p1 = gw.ptr + ((first_tile * 7 + 1) * 2 + inv_sub) * 32768
        tla.copy(
            tla.make_tensor(pk, pk_layout),
            tla.make_tensor(src_p0, pk_layout),
            cache_policy=tla.params.CachePolicy.DISABLE,
        )
        tla.set_flag(loaded0)
        tla.copy(
            tla.make_tensor(pk + 32768, pk_layout),
            tla.make_tensor(src_p1, pk_layout),
            cache_policy=tla.params.CachePolicy.DISABLE,
        )
        tla.set_flag(loaded1)
        with tla.vec.func(mode="simd"):
            lane = tla.arange(0, dtype=tla.Int32)
            for j in tla.range_constexpr(4):
                exponent = tla.add(lane, 64 * j)
                bounded = tla.max(exponent, tla.full(8, tla.Int32))
                bits = tla.shift_left(tla.sub(tla.full(262, tla.Int32), bounded), 23)
                bits = tla.where(tla.cmp(exponent, 0, "eq"), tla.full(0, tla.Int32), bits)
                bits = tla.where(tla.cmp(exponent, 255, "eq"), tla.full(0x7F810000, tla.Int32), bits)
                tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(j)).store(bits.bitcast(tla.Float32))
        lo_tile = pair * 21 if side == 0 else split_tile
        hi_tile = split_tile if side == 0 else pair * 21 + 20
        first_group = lo_tile // 24
        last_group = hi_tile // 24
        first_row = 0
        if tla.const_expr(cumulative):
            if first_group > 0:
                first_row = route[first_group - 1].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32) - first_row
            count1 = route[last_group].to(tla.Int32) - (first_row + count0)
        else:
            for group in tla.range(first_group):
                first_row = first_row + route[group].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32)
            count1 = route[last_group].to(tla.Int32)
        maximum = count0
        if last_group != first_group and count1 > maximum:
            maximum = count1
        num_waves = (maximum + 15) // 16
        if num_waves == 0:
            tla.wait_flag(loaded0)
            tla.wait_flag(loaded1)
        for wave in tla.range(num_waves):
            tla.set_flag(empty_out0)
            tla.set_flag(empty_out1)
            tla.set_flag(done)
            if wave == 0:
                tla.set_flag(empty2)
            else:
                tla.copy(
                    tla.make_tensor(pk, pk_layout),
                    tla.make_tensor(src_p0, pk_layout),
                    cache_policy=tla.params.CachePolicy.DISABLE,
                )
                tla.set_flag(loaded0)
                tla.copy(
                    tla.make_tensor(pk + 32768, pk_layout),
                    tla.make_tensor(src_p1, pk_layout),
                    cache_policy=tla.params.CachePolicy.DISABLE,
                )
                tla.set_flag(loaded1)
                tla.set_flag(empty2)
            tot0 = max(min(count0 - wave * 16, 16), 0)
            tot1 = max(min(count1 - wave * 16, 16), 0)
            base0_w = first_row + wave * 16
            base1_w = first_row + count0 + wave * 16
            ld_t = 0
            ld_b = 2
            ep_turn = 0
            ep_cnt = 0
            for epoch in tla.range(77):
                ld_step = epoch + 2
                if ld_step < 77:
                    ld_slot = ld_step % 3
                    if ld_slot == 0:
                        tla.wait_flag(empty0)
                    elif ld_slot == 1:
                        tla.wait_flag(empty1)
                    else:
                        tla.wait_flag(empty2)
                    if ld_step < 70:
                        tile_w = (pair * 21 + ld_t) if side == 0 else (pair * 21 + 20 - ld_t)
                        src_ptr = gw.ptr + ((tile_w * 7 + ld_b) * 2 + inv_sub) * 32768
                        tla.copy(
                            tla.make_tensor(pk + ld_slot * 32768, pk_layout),
                            tla.make_tensor(src_ptr, pk_layout),
                            cache_policy=tla.params.CachePolicy.DISABLE,
                        )
                    else:
                        b_half = ld_step - 70
                        src_ptr = gw.ptr + split_tile * 28 * 16384 + (side * 14 + b_half * 2 + inv_sub) * 16384
                        tla.copy(
                            tla.make_tensor(pk + ld_slot * 32768, pk_layout_half),
                            tla.make_tensor(src_ptr, pk_layout_half),
                            cache_policy=tla.params.CachePolicy.DISABLE,
                        )
                    if ld_slot == 0:
                        tla.set_flag(loaded0)
                    elif ld_slot == 1:
                        tla.set_flag(loaded1)
                    else:
                        tla.set_flag(loaded2)
                    ld_b = ld_b + 1
                    if ld_b == 7:
                        ld_b = 0
                        ld_t = ld_t + 1
                pk_slot = epoch % 3
                ofs = epoch % 2
                if pk_slot == 0:
                    tla.wait_flag(loaded0)
                elif pk_slot == 1:
                    tla.wait_flag(loaded1)
                else:
                    tla.wait_flag(loaded2)
                if ofs == 0:
                    tla.wait_flag(empty_out0)
                else:
                    tla.wait_flag(empty_out1)
                if epoch < 70:
                    compressed = tla.make_tensor(pk + pk_slot * 32768, pk_layout)
                    expanded = tla.make_tensor(ex + ofs * 65536, vector_layout)
                    with tla.vec.func(mode="simd"):
                        for group in tla.range(64):
                            sv0 = tla.tile_view(compressed, tla.make_shape(256), tla.make_coord(group * 2 + 0)).load()
                            sv1 = tla.tile_view(compressed, tla.make_shape(256), tla.make_coord(group * 2 + 1)).load()
                            low0 = tla.bitwise_and(sv0, tla.full(-100, tla.Int8))
                            low1 = tla.bitwise_and(sv1, tla.full(-100, tla.Int8))
                            high0 = tla.bitwise_or(
                                tla.shift_left(tla.bitwise_and(sv0, tla.full(35, tla.Int8)), 2),
                                tla.shift_right(tla.bitwise_and(sv0, tla.full(64, tla.Int8)), 2),
                            )
                            high1 = tla.bitwise_or(
                                tla.shift_left(tla.bitwise_and(sv1, tla.full(35, tla.Int8)), 2),
                                tla.shift_right(tla.bitwise_and(sv1, tla.full(64, tla.Int8)), 2),
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2)).store(
                                low0
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2)).store(
                                low1
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2 + 1)).store(
                                high0
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2 + 1)).store(
                                high1
                            )
                else:
                    compressed = tla.make_tensor(pk + pk_slot * 32768, pk_layout_half)
                    expanded = tla.make_tensor(ex + ofs * 65536, vector_layout_half)
                    with tla.vec.func(mode="simd"):
                        for group in tla.range(32):
                            sv0 = tla.tile_view(compressed, tla.make_shape(256), tla.make_coord(group * 2 + 0)).load()
                            sv1 = tla.tile_view(compressed, tla.make_shape(256), tla.make_coord(group * 2 + 1)).load()
                            low0 = tla.bitwise_and(sv0, tla.full(-100, tla.Int8))
                            low1 = tla.bitwise_and(sv1, tla.full(-100, tla.Int8))
                            high0 = tla.bitwise_or(
                                tla.shift_left(tla.bitwise_and(sv0, tla.full(35, tla.Int8)), 2),
                                tla.shift_right(tla.bitwise_and(sv0, tla.full(64, tla.Int8)), 2),
                            )
                            high1 = tla.bitwise_or(
                                tla.shift_left(tla.bitwise_and(sv1, tla.full(35, tla.Int8)), 2),
                                tla.shift_right(tla.bitwise_and(sv1, tla.full(64, tla.Int8)), 2),
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2)).store(
                                low0
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2)).store(
                                low1
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2 + 1)).store(
                                high0
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2 + 1)).store(
                                high1
                            )
                if pk_slot == 0:
                    tla.set_flag(empty0)
                elif pk_slot == 1:
                    tla.set_flag(empty1)
                else:
                    tla.set_flag(empty2)
                tla.set_flag(mapped)
                tla.wait_flag(mapped)
                if epoch >= weight_slots:
                    if sub_id == 0:
                        tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                    else:
                        tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
                destination = lb + ((epoch % weight_slots) * 2 + inv_sub) * slot_bytes
                if epoch < 70:
                    tla.copy(
                        tla.make_tensor(destination, transport),
                        tla.make_tensor(tla.recast_ptr(ex + ofs * 65536, dtype=dt), transport),
                    )
                else:
                    tla.copy(
                        tla.make_tensor(destination, transport_half),
                        tla.make_tensor(tla.recast_ptr(ex + ofs * 65536, dtype=dt), transport_half),
                    )
                if ofs == 0:
                    tla.set_flag(empty_out0)
                else:
                    tla.set_flag(empty_out1)
                if sub_id == 0:
                    tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=0)
                else:
                    tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=1)
                # 1-part epilogue starting at epoch == 9 (handles turns 0..9 in 10 steps -> turn 9 finishes at epoch 72!)
                if epoch >= 9 and ep_turn < 10:
                    if ep_cnt == 0:
                        tla.cross_core_wait_flag(result, tla.pipes.VECTOR)
                        if sub_id == 0:
                            tla.wait_flag(done)
                            tile_e = (pair * 21 + ep_turn) if side == 0 else (pair * 21 + 20 - ep_turn)
                            base_e = base0_w
                            tot_e = tot0
                            if tile_e // 24 != first_group:
                                base_e = base1_w
                                tot_e = tot1
                            if tot_e > 0:
                                row_y = tla.make_layout(
                                    tla.make_shape(16, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                                )
                                row_s = tla.make_layout(
                                    tla.make_shape(16, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                                )
                                row_c = tla.make_layout(
                                    tla.make_shape(16, 128), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor
                                )
                                ub_y_f8 = tla.make_tensor(tla.recast_ptr(y, dtype=out_dtype), row_y)
                                ub_sy_half = tla.make_tensor(sy, row_s)
                                ub_act_half = tla.make_tensor(scratch + (ep_turn % 2) * 16 * 256, row_c)
                                ub_gate_half = tla.make_tensor(scratch + (ep_turn % 2) * 16 * 256 + 128, row_c)
                                with tla.vec.func(mode="simd"):
                                    m_src = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                                    high_mask = tla.cmp(tla.arange(0, dtype=tla.Int32), 32, "ge")
                                    m_lo = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
                                    v7F80 = tla.full(32640, tla.Int32)
                                    v_zero = tla.full(0, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo)
                                    cast_f8 = tla.params.CastParams(
                                        reg_slot=tla.params.RegSlot.ZERO,
                                        sat_mode=tla.params.SatMode.SAT,
                                        round_mode=tla.params.RoundMode.CAST_RINT,
                                    )
                                    for r in tla.range(tot_e):
                                        scale_word = v_zero
                                        for chunk in tla.range_constexpr(2):
                                            col = chunk * 64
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
                                            widen = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
                                            gate = tla.mul(a_reg.to(tla.Float32, widen), 64.0, mask=m_src)
                                            up = tla.mul(g_reg.to(tla.Float32, widen), 64.0, mask=m_src)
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
                                            upper_c = tla.full(clamp_value, tla.Float32)
                                            lower_c = tla.full(-clamp_value, tla.Float32)
                                            scaled = tla.where(tla.cmp(scaled, upper_c, "gt"), upper_c, scaled)
                                            scaled = tla.where(tla.cmp(scaled, lower_c, "lt"), lower_c, scaled)
                                            y_chunk = tla.get_tile(
                                                ub_y_f8, tla.make_coord(r, col), tla.make_shape(1, 64)
                                            )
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
                                tla.set_flag(wr)
                                tla.wait_flag(wr)
                                out_y = tla.make_tensor(
                                    gm_y.ptr + base_e * 768 + (tile_e % 24) * 32,
                                    tla.make_layout(
                                        tla.make_shape(tot_e, 32), tla.make_stride(768, 1), layoutTag=tla.arch.RowMajor
                                    ),
                                )
                                src_y = tla.make_tensor(
                                    y,
                                    tla.make_layout(
                                        tla.make_shape(tot_e, 32), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor
                                    ),
                                )
                                out_s = tla.make_tensor(
                                    gm_sy.ptr + base_e * 24 + tile_e % 24,
                                    tla.make_layout(
                                        tla.make_shape(tot_e, 1), tla.make_stride(24, 1), layoutTag=tla.arch.RowMajor
                                    ),
                                )
                                src_s = tla.make_tensor(
                                    sy,
                                    tla.make_layout(
                                        tla.make_shape(tot_e, 1), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                                    ),
                                )
                                tla.copy(out_y, src_y)
                                tla.copy(out_s, src_s)
                            tla.set_flag(done)
                        tla.cross_core_set_flag(result_free, tla.pipes.VECTOR)
                    ep_cnt = ep_cnt + 1
                    if ep_cnt == 7:
                        ep_cnt = 0
                        ep_turn = ep_turn + 1
            # === 1-shot half N128 tile (turn == 10) ===
            tla.cross_core_wait_flag(result, tla.pipes.VECTOR)
            if sub_id == 0:
                tla.wait_flag(done)
                base_h = base0_w
                tot_h = tot0
                if split_tile // 24 != first_group:
                    base_h = base1_w
                    tot_h = tot1
                if tot_h > 0:
                    row_y_h = tla.make_layout(
                        tla.make_shape(16, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                    )
                    row_s_h = tla.make_layout(tla.make_shape(16, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor)
                    row_c128 = tla.make_layout(
                        tla.make_shape(16, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                    )
                    ub_y_h = tla.make_tensor(tla.recast_ptr(y, dtype=out_dtype), row_y_h)
                    ub_sy_h = tla.make_tensor(sy, row_s_h)
                    ub_half_c = tla.make_tensor(scratch, row_c128)
                    with tla.vec.func(mode="simd"):
                        m_src_h = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                        high_mask_h = tla.cmp(tla.arange(0, dtype=tla.Int32), 32, "ge")
                        m_lo_h = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
                        v7F80_h = tla.full(32640, tla.Int32)
                        v_zero_h = tla.full(0, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo_h)
                        cast_f8_h = tla.params.CastParams(
                            reg_slot=tla.params.RegSlot.ZERO,
                            sat_mode=tla.params.SatMode.SAT,
                            round_mode=tla.params.RoundMode.CAST_RINT,
                        )
                        for r_h in tla.range(tot_h):
                            a_reg_h = tla.get_tile(ub_half_c, tla.make_coord(r_h, 0), tla.make_shape(1, 64)).load(
                                tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                            )
                            g_reg_h = tla.get_tile(ub_half_c, tla.make_coord(r_h, 64), tla.make_shape(1, 64)).load(
                                tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                            )
                            widen_h = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
                            gate_h = tla.mul(a_reg_h.to(tla.Float32, widen_h), 64.0, mask=m_src_h)
                            up_h = tla.mul(g_reg_h.to(tla.Float32, widen_h), 64.0, mask=m_src_h)
                            one_h = tla.full(1.0, tla.Float32)
                            abs_gate_h = tla.abs(gate_h)
                            gate_exp_h = tla.exp(tla.mul(abs_gate_h, -2.0 / beta))
                            sig_exp_h = tla.exp(tla.neg(abs_gate_h))
                            gate_num_h = tla.sub(one_h, gate_exp_h)
                            gate_num_h = tla.where(
                                tla.cmp(gate_h, 0.0, "ge"), gate_num_h, tla.neg(tla.mul(gate_num_h, sig_exp_h))
                            )
                            gate_den_h = tla.mul(tla.add(gate_exp_h, 1.0), tla.add(sig_exp_h, 1.0))
                            up_exp_h = tla.exp(tla.mul(tla.abs(up_h), -2.0 / linear_beta))
                            up_num_h = tla.sub(one_h, up_exp_h)
                            up_num_h = tla.where(tla.cmp(up_h, 0.0, "ge"), up_num_h, tla.neg(up_num_h))
                            numerator_h = tla.mul(tla.mul(gate_num_h, up_num_h), beta * linear_beta)
                            denominator_h = tla.mul(gate_den_h, tla.add(up_exp_h, 1.0))
                            s_val_h = tla.div(numerator_h, denominator_h)
                            s_bf_h = s_val_h.to(
                                tla.BFloat16,
                                tla.params.CastParams(
                                    reg_slot=tla.params.RegSlot.ZERO,
                                    sat_mode=tla.params.SatMode.NOSAT,
                                    round_mode=tla.params.RoundMode.CAST_RINT,
                                ),
                            ).to(tla.Float32, tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO))
                            s_bf16_h = tla.shift_right(s_bf_h.bitcast(tla.Int32), 16)
                            exp_bits_h = tla.bitwise_and(s_bf16_h, v7F80_h)
                            max_lo_h = exp_bits_h.reduce(tla.ReductionOp.MAX, mask=m_lo_h)
                            max_hi_h = exp_bits_h.reduce(tla.ReductionOp.MAX, mask=high_mask_h)
                            lo_exp_h = tla.shift_right(max_lo_h, 7)
                            hi_exp_h = tla.shift_right(max_hi_h, 7)
                            lo_byte_h = tla.max(tla.sub(lo_exp_h, 8), v_zero_h)
                            hi_byte_h = tla.max(tla.sub(hi_exp_h, 8), v_zero_h)
                            byte_lo_h = tla.add(lo_byte_h, tla.shift_left(tla.shift_right(tla.add(lo_exp_h, 1), 8), 3))
                            byte_hi_h = tla.add(hi_byte_h, tla.shift_left(tla.shift_right(tla.add(hi_exp_h, 1), 8), 3))
                            index_h = tla.where(m_lo_h, tla.full(lo_exp_h, tla.Int32), tla.full(hi_exp_h, tla.Int32))
                            inv_h = tla.gather(
                                tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(0)), index_h, mask=m_src_h
                            )
                            scaled_h = tla.mul(s_bf_h, inv_h, mask=m_src_h)
                            upper_c_h = tla.full(clamp_value, tla.Float32)
                            lower_c_h = tla.full(-clamp_value, tla.Float32)
                            scaled_h = tla.where(tla.cmp(scaled_h, upper_c_h, "gt"), upper_c_h, scaled_h)
                            scaled_h = tla.where(tla.cmp(scaled_h, lower_c_h, "lt"), lower_c_h, scaled_h)
                            y_chunk_h = tla.get_tile(ub_y_h, tla.make_coord(r_h, 0), tla.make_shape(1, 64))
                            y_chunk_h.store(
                                scaled_h.to(out_dtype, cast_f8_h, mask=m_src_h),
                                tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32),
                            )
                            word16_h = tla.bitwise_or(byte_lo_h, tla.shift_left(byte_hi_h, 8))
                            sy_cell_h = tla.get_tile(ub_sy_h, tla.make_coord(r_h, 0), tla.make_shape(1, 1))
                            sy_cell_h.store(word16_h)
                    tla.set_flag(wr)
                    tla.wait_flag(wr)
                    out_y_h = tla.make_tensor(
                        gm_y.ptr + base_h * 768 + (split_tile % 24) * 32 + side * 16,
                        tla.make_layout(
                            tla.make_shape(tot_h, 16), tla.make_stride(768, 1), layoutTag=tla.arch.RowMajor
                        ),
                    )
                    src_y_h = tla.make_tensor(
                        y,
                        tla.make_layout(tla.make_shape(tot_h, 16), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor),
                    )
                    out_s_h = tla.make_tensor(
                        tla.recast_ptr(gm_sy.ptr, dtype=tla.Int16) + base_h * 48 + (split_tile % 24) * 2 + side,
                        tla.make_layout(tla.make_shape(tot_h, 1), tla.make_stride(48, 1), layoutTag=tla.arch.RowMajor),
                    )
                    src_s_h = tla.make_tensor(
                        tla.recast_ptr(sy, dtype=tla.Int16),
                        tla.make_layout(tla.make_shape(tot_h, 1), tla.make_stride(16, 1), layoutTag=tla.arch.RowMajor),
                    )
                    tla.copy(out_y_h, src_y_h)
                    tla.copy(out_s_h, src_s_h)
                tla.set_flag(done)
            tla.cross_core_set_flag(result_free, tla.pipes.VECTOR)
            tla.wait_flag(done)
            tla.wait_flag(empty0)
            tla.wait_flag(empty1)
            tla.wait_flag(empty2)
            tla.wait_flag(empty_out0)
            tla.wait_flag(empty_out1)
            for _ws in tla.range_constexpr(weight_slots):
                if sub_id == 0:
                    tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)


@tla.kernel
def grouped_situ_e14_m32_balanced_kernel(
    gx: tla.Tensor,
    gs: tla.Tensor,
    gw: tla.Tensor,
    gsb: tla.Tensor,
    gm_y: tla.Tensor,
    gm_sy: tla.Tensor,
    route: tla.Tensor,
    cumulative: tla.Constexpr[bool],
    tile_rows: tla.Constexpr[int],
    cached_k_tiles: tla.Constexpr[int],
    split_n: tla.Constexpr[bool],
    compact_lb: tla.Constexpr[bool],
    prefetch_slots: tla.Constexpr[int],
    epilogue_parts: tla.Constexpr[int],
    epilogue_start: tla.Constexpr[int],
    lb_pad: tla.Constexpr[int] = 0,
    lb_base_off: tla.Constexpr[int] = 0,
):
    """32-core balanced 10.5-tile E=14 kernel for M=225..448 (tile_rows=32).

    Combines zero-stall startup, 28-slice L1 activation residency with dual-buffer
    cross-expert scale prefetching, 3-slot HBM weight prefetching, bank-staggered
    L1 weight slots, hardware unit_flag=0b11, and a one-shot tail drain.
    """
    core_idx = tla.arch.block_idx()
    pair = core_idx // 2
    side = core_idx % 2
    split_tile = pair * 21 + 10
    first_tile = pair * 21 if side == 0 else (pair * 21 + 20)
    vector_rows = ((tile_rows + 31) // 32) * 16
    out_rows_ub = tile_rows // 2
    slot_data_bytes = 32768 if compact_lb else 65536
    slot_bytes = slot_data_bytes + lb_pad
    las_stride = ((tile_rows * 112 + 511) // 512) * 512
    balance_rows = tile_rows == 32 or tile_rows == 64
    dt = tla.Float8E4M3FN
    st = tla.Float8E8M0
    la = tla.allocate(28 * tile_rows * 128, dt, tla.AddressSpace.l1, 512)
    las = tla.allocate(2 * las_stride, st, tla.AddressSpace.l1, 512)
    lb = tla.allocate(lb_base_off + 4 * slot_bytes, dt, tla.AddressSpace.l1, 512)
    lbs = tla.allocate(2 * 28 * 1024, st, tla.AddressSpace.l1, 512)
    aa = tla.allocate((cached_k_tiles + 2) * tile_rows * 128, dt, tla.AddressSpace.l0a, 1024)
    bb = tla.allocate(2 * 128 * 256, dt, tla.AddressSpace.l0b, 1024)
    cc = tla.allocate(4 * tile_rows * 128, tla.Float32, tla.AddressSpace.l0c, 1024)
    scratch = tla.allocate(2 * vector_rows * 256, tla.BFloat16, tla.AddressSpace.ub, 256)
    ready = tla.cross_flag("weight_ready", mode=4)
    free = tla.cross_flag("weight_free", mode=4)
    result = tla.cross_flag("projection_ready")
    result_free = tla.cross_flag("projection_free")
    with tla.cube():
        tail_ready = tla.flag("activation_tail_ready", tla.pipes.MTE2, tla.pipes.MTE1)
        head_copied = tla.flag("a_head_copied", tla.pipes.MTE1, tla.pipes.MTE2)
        next_a_ready = tla.flag("next_a_ready", tla.pipes.MTE2, tla.pipes.MTE1)
        input_ready = tla.flag("input_ready", tla.pipes.MTE2, tla.pipes.MTE1)
        input_free = tla.flag("input_free", tla.pipes.MTE1, tla.pipes.MTE2)
        l0_ready_a0 = tla.flag("l0_ready_a0", tla.pipes.MTE1, tla.pipes.CUBE)
        l0_ready_b0 = tla.flag("l0_ready_b0", tla.pipes.MTE1, tla.pipes.CUBE)
        l0_ready_a1 = tla.flag("l0_ready_a1", tla.pipes.MTE1, tla.pipes.CUBE)
        l0_ready_b1 = tla.flag("l0_ready_b1", tla.pipes.MTE1, tla.pipes.CUBE)
        slot0 = tla.flag("mx_slot0", tla.pipes.CUBE, tla.pipes.MTE1)
        slot1 = tla.flag("mx_slot1", tla.pipes.CUBE, tla.pipes.MTE1)
        cr0 = tla.flag("acc_ready0", tla.pipes.CUBE, tla.pipes.FIX)
        cr1 = tla.flag("acc_ready1", tla.pipes.CUBE, tla.pipes.FIX)
        cfree0a = tla.flag("c_free0a", tla.pipes.FIX, tla.pipes.CUBE)
        cfree0b = tla.flag("c_free0b", tla.pipes.FIX, tla.pipes.CUBE)
        cfree1a = tla.flag("c_free1a", tla.pipes.FIX, tla.pipes.CUBE)
        cfree1b = tla.flag("c_free1b", tla.pipes.FIX, tla.pipes.CUBE)
        ar = tla.make_layout_with_tag((tile_rows, 128), dt, tla.arch.zN)
        br_full = tla.make_layout_with_tag((128, 256), dt, tla.arch.nZ)
        br_half = tla.make_layout_with_tag((128, 128), dt, tla.arch.nZ)
        c_layout_half = tla.make_layout_with_tag((tile_rows, 128), tla.Float32, tla.arch.L0Clayout)
        c_layout_full = tla.make_layout_with_tag((tile_rows, 256), tla.Float32, tla.arch.L0Clayout)
        scale_panel_layout = tla.make_layout_with_tag((tile_rows, 112), st, tla.arch.zZMxScale)
        scale_b = tla.make_layout_with_tag((4, 256), st, tla.arch.nNMxScale)
        scale_b_half = tla.make_layout_with_tag((4, 128), st, tla.arch.nNMxScale)
        scale_mem = tla.make_layout(tla.make_shape(28 * 1024), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        scale_mem_half = tla.make_layout(tla.make_shape(28 * 512), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        scale_ready = tla.flag("scale_prefetch", tla.pipes.MTE2, tla.pipes.MTE1)
        scale_empty0 = tla.flag("scale_empty0", tla.pipes.MTE1, tla.pipes.MTE2)
        scale_empty1 = tla.flag("scale_empty1", tla.pipes.MTE1, tla.pipes.MTE2)
        # Startup optimization: launch first tile's 28 KB B-scale MTE2 copy BEFORE reading route!
        tla.copy(
            tla.make_tensor(tla.recast_ptr(lbs, dtype=tla.Int8), scale_mem),
            tla.make_tensor(tla.recast_ptr(gsb.ptr + first_tile * 28 * 1024, dtype=tla.Int8), scale_mem),
        )
        tla.set_flag(scale_ready)
        lo_tile = pair * 21 if side == 0 else split_tile
        hi_tile = split_tile if side == 0 else pair * 21 + 20
        first_group = lo_tile // 24
        last_group = hi_tile // 24
        first_row = 0
        if tla.const_expr(cumulative):
            if first_group > 0:
                first_row = route[first_group - 1].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32) - first_row
            count1 = route[last_group].to(tla.Int32) - (first_row + count0)
        else:
            for group in tla.range(first_group):
                first_row = first_row + route[group].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32)
            count1 = route[last_group].to(tla.Int32)
        maximum = count0
        if last_group != first_group and count1 > maximum:
            maximum = count1
        num_waves = (maximum + tile_rows - 1) // tile_rows
        if num_waves == 0:
            tla.wait_flag(scale_ready)
        for wave in tla.range(num_waves):
            tla.set_flag(slot0)
            tla.set_flag(slot1)
            tla.set_flag(input_free)
            tla.set_flag(cfree0a)
            tla.set_flag(cfree0b)
            tla.set_flag(cfree1a)
            tla.set_flag(cfree1b)
            prefetched = False
            if wave == 0:
                prefetched = True
                tla.set_flag(scale_empty1)
            else:
                tla.set_flag(scale_empty0)
                tla.set_flag(scale_empty1)
            prev = -1
            has_next_a = False
            head_sig_pending = False
            for turn in tla.range(10):
                ca = tla.make_tensor(cc + ((turn % 2) * 2 + 0) * tile_rows * 128, c_layout_half)
                cb = tla.make_tensor(cc + ((turn % 2) * 2 + 1) * tile_rows * 128, c_layout_half)
                c_full = tla.make_tensor(cc + (turn % 2) * tile_rows * 256, c_layout_full)
                tile = (pair * 21 + turn) if side == 0 else (pair * 21 + 20 - turn)
                next_tile = (pair * 21 + turn + 1) if side == 0 else (pair * 21 + 19 - turn)
                expert = tile // 24
                next_expert = next_tile // 24
                is_second_exp = expert != first_group
                las_off = las_stride if is_second_exp else 0
                scale_panel = tla.make_tensor(las + las_off, scale_panel_layout)
                base_row = first_row + wave * tile_rows
                active = count0 - wave * tile_rows
                if is_second_exp:
                    base_row = first_row + count0 + wave * tile_rows
                    active = count1 - wave * tile_rows
                active = min(active, tile_rows)
                if active <= 0:
                    active = 1
                    base_row = 0
                upper = (active + 1) // 2
                lower = active - upper
                refresh = expert != prev
                preloaded_head = refresh and has_next_a
                if refresh:
                    if preloaded_head:
                        tla.wait_flag(next_a_ready)
                        has_next_a = False
                    else:
                        tla.wait_flag(input_free)
                        full_a = tla.make_tensor(la, tla.make_layout_with_tag((tile_rows, 28 * 128), dt, tla.arch.zN))
                        if tla.const_expr(balance_rows):
                            ga = tla.make_tensor(
                                gx.ptr + base_row * 3584,
                                tla.make_layout(
                                    tla.make_shape(upper, 256), tla.make_stride(3584, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            gsa = tla.make_tensor(
                                gs.ptr + base_row * 112,
                                tla.make_layout(
                                    tla.make_shape((1, upper), (2, 56)),
                                    tla.make_stride((112, 112), (1, 2)),
                                    origin_shape=tla.make_shape(upper, 112),
                                    layoutTag=tla.arch.RowMajorMxScaleA,
                                ),
                            )
                            tla.copy(tla.get_tile(full_a, tla.make_coord(0, 0), tla.make_shape(upper, 256)), ga)
                            tla.copy(tla.get_tile(scale_panel, tla.make_coord(0, 0), tla.make_shape(upper, 112)), gsa)
                            if lower > 0:
                                ga_lo = tla.make_tensor(
                                    gx.ptr + (base_row + upper) * 3584,
                                    tla.make_layout(
                                        tla.make_shape(lower, 256),
                                        tla.make_stride(3584, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                gsa_lo = tla.make_tensor(
                                    gs.ptr + (base_row + upper) * 112,
                                    tla.make_layout(
                                        tla.make_shape((1, lower), (2, 56)),
                                        tla.make_stride((112, 112), (1, 2)),
                                        origin_shape=tla.make_shape(lower, 112),
                                        layoutTag=tla.arch.RowMajorMxScaleA,
                                    ),
                                )
                                tla.copy(
                                    tla.get_tile(full_a, tla.make_coord(vector_rows, 0), tla.make_shape(lower, 256)),
                                    ga_lo,
                                )
                                tla.copy(
                                    tla.get_tile(
                                        scale_panel, tla.make_coord(vector_rows, 0), tla.make_shape(lower, 112)
                                    ),
                                    gsa_lo,
                                )
                        else:
                            ga = tla.make_tensor(
                                gx.ptr + base_row * 3584,
                                tla.make_layout(
                                    tla.make_shape(active, 256), tla.make_stride(3584, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            gsa = tla.make_tensor(
                                gs.ptr + base_row * 112,
                                tla.make_layout(
                                    tla.make_shape((1, active), (2, 56)),
                                    tla.make_stride((112, 112), (1, 2)),
                                    origin_shape=tla.make_shape(active, 112),
                                    layoutTag=tla.arch.RowMajorMxScaleA,
                                ),
                            )
                            tla.copy(tla.tile_view(full_a, tla.make_shape(active, 256), tla.make_coord(0, 0)), ga)
                            tla.copy(tla.tile_view(scale_panel, tla.make_shape(active, 112), tla.make_coord(0, 0)), gsa)
                    prev = expert
                if prefetched:
                    tla.wait_flag(scale_ready)
                    if refresh and (not preloaded_head):
                        tla.set_flag(input_ready)
                        tla.wait_flag(input_ready)
                else:
                    if turn % 2 == 0:
                        tla.wait_flag(scale_empty0)
                    else:
                        tla.wait_flag(scale_empty1)
                    tla.copy(
                        tla.make_tensor(tla.recast_ptr(lbs + (turn % 2) * 28 * 1024, dtype=tla.Int8), scale_mem),
                        tla.make_tensor(tla.recast_ptr(gsb.ptr + tile * 28 * 1024, dtype=tla.Int8), scale_mem),
                    )
                    tla.set_flag(input_ready)
                    tla.wait_flag(input_ready)
                if refresh:
                    tail_a = tla.make_tensor(la, tla.make_layout_with_tag((tile_rows, 28 * 128), dt, tla.arch.zN))
                    if preloaded_head:
                        tla.wait_flag(input_free)
                        rem_k = 28 - cached_k_tiles
                        if tla.const_expr(balance_rows):
                            gtail_hi = tla.make_tensor(
                                gx.ptr + base_row * 3584 + cached_k_tiles * 128,
                                tla.make_layout(
                                    tla.make_shape(upper, rem_k * 128),
                                    tla.make_stride(3584, 1),
                                    layoutTag=tla.arch.RowMajor,
                                ),
                            )
                            tla.copy(
                                tla.get_tile(
                                    tail_a, tla.make_coord(0, cached_k_tiles * 128), tla.make_shape(upper, rem_k * 128)
                                ),
                                gtail_hi,
                            )
                            if lower > 0:
                                gtail_lo = tla.make_tensor(
                                    gx.ptr + (base_row + upper) * 3584 + cached_k_tiles * 128,
                                    tla.make_layout(
                                        tla.make_shape(lower, rem_k * 128),
                                        tla.make_stride(3584, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                tla.copy(
                                    tla.get_tile(
                                        tail_a,
                                        tla.make_coord(vector_rows, cached_k_tiles * 128),
                                        tla.make_shape(lower, rem_k * 128),
                                    ),
                                    gtail_lo,
                                )
                        else:
                            gtail = tla.make_tensor(
                                gx.ptr + base_row * 3584 + cached_k_tiles * 128,
                                tla.make_layout(
                                    tla.make_shape(active, rem_k * 128),
                                    tla.make_stride(3584, 1),
                                    layoutTag=tla.arch.RowMajor,
                                ),
                            )
                            tla.copy(
                                tla.get_tile(
                                    tail_a,
                                    tla.make_coord(0, cached_k_tiles * 128),
                                    tla.make_shape(active, rem_k * 128),
                                ),
                                gtail,
                            )
                    else:
                        if tla.const_expr(balance_rows):
                            gtail_hi = tla.make_tensor(
                                gx.ptr + base_row * 3584 + 256,
                                tla.make_layout(
                                    tla.make_shape(upper, 26 * 128),
                                    tla.make_stride(3584, 1),
                                    layoutTag=tla.arch.RowMajor,
                                ),
                            )
                            tla.copy(
                                tla.get_tile(tail_a, tla.make_coord(0, 256), tla.make_shape(upper, 26 * 128)),
                                gtail_hi,
                            )
                            if lower > 0:
                                gtail_lo = tla.make_tensor(
                                    gx.ptr + (base_row + upper) * 3584 + 256,
                                    tla.make_layout(
                                        tla.make_shape(lower, 26 * 128),
                                        tla.make_stride(3584, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                tla.copy(
                                    tla.get_tile(
                                        tail_a, tla.make_coord(vector_rows, 256), tla.make_shape(lower, 26 * 128)
                                    ),
                                    gtail_lo,
                                )
                        else:
                            gtail = tla.make_tensor(
                                gx.ptr + base_row * 3584 + 256,
                                tla.make_layout(
                                    tla.make_shape(active, 26 * 128),
                                    tla.make_stride(3584, 1),
                                    layoutTag=tla.arch.RowMajor,
                                ),
                            )
                            tla.copy(
                                tla.get_tile(tail_a, tla.make_coord(0, 256), tla.make_shape(active, 26 * 128)),
                                gtail,
                            )
                    tla.set_flag(tail_ready)
                for batch_no in tla.range_constexpr(7):
                    if tla.const_expr(batch_no == 2):
                        if turn % 2 == 0:
                            tla.wait_flag(scale_empty1)
                        else:
                            tla.wait_flag(scale_empty0)
                        if turn < 9:
                            tla.copy(
                                tla.make_tensor(
                                    tla.recast_ptr(lbs + ((turn + 1) % 2) * 28 * 1024, dtype=tla.Int8), scale_mem
                                ),
                                tla.make_tensor(
                                    tla.recast_ptr(gsb.ptr + next_tile * 28 * 1024, dtype=tla.Int8), scale_mem
                                ),
                            )
                        else:
                            tla.copy(
                                tla.make_tensor(tla.recast_ptr(lbs, dtype=tla.Int8), scale_mem_half),
                                tla.make_tensor(
                                    tla.recast_ptr(gsb.ptr + split_tile * 28 * 1024 + side * 28 * 512, dtype=tla.Int8),
                                    scale_mem_half,
                                ),
                            )
                        tla.set_flag(scale_ready)
                    if tla.const_expr(batch_no == 4):
                        if turn < 9 and next_expert != expert:
                            if head_sig_pending:
                                tla.wait_flag(head_copied)
                                head_sig_pending = False
                            nxt_is_second = next_expert != first_group
                            nxt_las_off = las_stride if nxt_is_second else 0
                            nxt_scale_panel = tla.make_tensor(las + nxt_las_off, scale_panel_layout)
                            nxt_base = first_row + wave * tile_rows
                            nxt_act = count0 - wave * tile_rows
                            if nxt_is_second:
                                nxt_base = first_row + count0 + wave * tile_rows
                                nxt_act = count1 - wave * tile_rows
                            nxt_act = min(nxt_act, tile_rows)
                            if nxt_act <= 0:
                                nxt_act = 1
                                nxt_base = 0
                            nxt_up = (nxt_act + 1) // 2
                            nxt_lo = nxt_act - nxt_up
                            nxt_full_a = tla.make_tensor(
                                la, tla.make_layout_with_tag((tile_rows, 28 * 128), dt, tla.arch.zN)
                            )
                            if tla.const_expr(balance_rows):
                                nga = tla.make_tensor(
                                    gx.ptr + nxt_base * 3584,
                                    tla.make_layout(
                                        tla.make_shape(nxt_up, cached_k_tiles * 128),
                                        tla.make_stride(3584, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                ngsa = tla.make_tensor(
                                    gs.ptr + nxt_base * 112,
                                    tla.make_layout(
                                        tla.make_shape((1, nxt_up), (2, 56)),
                                        tla.make_stride((112, 112), (1, 2)),
                                        origin_shape=tla.make_shape(nxt_up, 112),
                                        layoutTag=tla.arch.RowMajorMxScaleA,
                                    ),
                                )
                                tla.copy(
                                    tla.get_tile(
                                        nxt_full_a, tla.make_coord(0, 0), tla.make_shape(nxt_up, cached_k_tiles * 128)
                                    ),
                                    nga,
                                )
                                tla.copy(
                                    tla.get_tile(nxt_scale_panel, tla.make_coord(0, 0), tla.make_shape(nxt_up, 112)),
                                    ngsa,
                                )
                                if nxt_lo > 0:
                                    nga_lo = tla.make_tensor(
                                        gx.ptr + (nxt_base + nxt_up) * 3584,
                                        tla.make_layout(
                                            tla.make_shape(nxt_lo, cached_k_tiles * 128),
                                            tla.make_stride(3584, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        ),
                                    )
                                    ngsa_lo = tla.make_tensor(
                                        gs.ptr + (nxt_base + nxt_up) * 112,
                                        tla.make_layout(
                                            tla.make_shape((1, nxt_lo), (2, 56)),
                                            tla.make_stride((112, 112), (1, 2)),
                                            origin_shape=tla.make_shape(nxt_lo, 112),
                                            layoutTag=tla.arch.RowMajorMxScaleA,
                                        ),
                                    )
                                    tla.copy(
                                        tla.get_tile(
                                            nxt_full_a,
                                            tla.make_coord(vector_rows, 0),
                                            tla.make_shape(nxt_lo, cached_k_tiles * 128),
                                        ),
                                        nga_lo,
                                    )
                                    tla.copy(
                                        tla.get_tile(
                                            nxt_scale_panel,
                                            tla.make_coord(vector_rows, 0),
                                            tla.make_shape(nxt_lo, 112),
                                        ),
                                        ngsa_lo,
                                    )
                            else:
                                nga = tla.make_tensor(
                                    gx.ptr + nxt_base * 3584,
                                    tla.make_layout(
                                        tla.make_shape(nxt_act, cached_k_tiles * 128),
                                        tla.make_stride(3584, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                ngsa = tla.make_tensor(
                                    gs.ptr + nxt_base * 112,
                                    tla.make_layout(
                                        tla.make_shape((1, nxt_act), (2, 56)),
                                        tla.make_stride((112, 112), (1, 2)),
                                        origin_shape=tla.make_shape(nxt_act, 112),
                                        layoutTag=tla.arch.RowMajorMxScaleA,
                                    ),
                                )
                                tla.copy(
                                    tla.tile_view(
                                        nxt_full_a, tla.make_shape(nxt_act, cached_k_tiles * 128), tla.make_coord(0, 0)
                                    ),
                                    nga,
                                )
                                tla.copy(
                                    tla.tile_view(nxt_scale_panel, tla.make_shape(nxt_act, 112), tla.make_coord(0, 0)),
                                    ngsa,
                                )
                            tla.set_flag(next_a_ready)
                            has_next_a = True
                    epoch = turn * 7 + batch_no
                    for j in tla.range_constexpr(4):
                        k = batch_no * 4 + j
                        if tla.const_expr(k == 2):
                            if refresh and (not preloaded_head):
                                tla.wait_flag(tail_ready)
                        if tla.const_expr(k == cached_k_tiles):
                            if preloaded_head:
                                tla.wait_flag(tail_ready)
                        if tla.const_expr(j % 2 == 0):
                            tla.wait_flag(slot0)
                        else:
                            tla.wait_flag(slot1)
                        a_bank = k if k < cached_k_tiles else (cached_k_tiles + j % 2)
                        a = tla.make_tensor(aa + a_bank * tile_rows * 128, ar)
                        if tla.const_expr(k < cached_k_tiles):
                            if refresh:
                                tla.copy(
                                    a,
                                    tla.make_tensor(la + k * tile_rows * 128, ar),
                                    scale=tla.tile_view(
                                        scale_panel, tla.make_shape(tile_rows, 4), tla.make_coord(0, k)
                                    ),
                                )
                                if tla.const_expr(k == cached_k_tiles - 1):
                                    if last_group != first_group and not preloaded_head:
                                        tla.set_flag(head_copied)
                                        head_sig_pending = True
                        else:
                            tla.copy(
                                a,
                                tla.make_tensor(la + k * tile_rows * 128, ar),
                                scale=tla.tile_view(scale_panel, tla.make_shape(tile_rows, 4), tla.make_coord(0, k)),
                            )
                        if tla.const_expr(compact_lb):
                            if tla.const_expr(j < 2):
                                tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=1)
                            else:
                                tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=0)
                            l1b_tile = tla.make_tensor(
                                lb + lb_base_off + ((j % 2) * 2 + (j // 2)) * slot_bytes, br_full
                            )
                        else:
                            if tla.const_expr(j == 0):
                                tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=1)
                            elif tla.const_expr(j == 2):
                                tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=0)
                            l1b_tile = tla.make_tensor(
                                lb + lb_base_off + ((epoch % 2) * 2 + j // 2) * slot_bytes + (j % 2) * 32768, br_full
                            )
                        l1sb_tile = tla.make_tensor(lbs + ((turn % 2) * 28 + k) * 1024, scale_b)
                        if tla.const_expr(split_n):
                            ba = tla.make_tensor(bb + (j % 2) * 32768, br_half)
                            bb_hi = tla.make_tensor(bb + (j % 2) * 32768 + 16384, br_half)
                            tla.copy(
                                ba,
                                tla.tile_view(l1b_tile, tla.make_shape(128, 128), tla.make_coord(0, 0)),
                                scale=tla.tile_view(l1sb_tile, tla.make_shape(4, 128), tla.make_coord(0, 0)),
                            )
                            if tla.const_expr(j % 2 == 0):
                                tla.set_flag(l0_ready_a0)
                            else:
                                tla.set_flag(l0_ready_a1)
                            tla.copy(
                                bb_hi,
                                tla.tile_view(l1b_tile, tla.make_shape(128, 128), tla.make_coord(0, 1)),
                                scale=tla.tile_view(l1sb_tile, tla.make_shape(4, 128), tla.make_coord(0, 1)),
                            )
                        else:
                            b_full = tla.make_tensor(bb + (j % 2) * 32768, br_full)
                            tla.copy(b_full, l1b_tile, scale=l1sb_tile)
                        if tla.const_expr(k == 27):
                            if turn % 2 == 0:
                                tla.set_flag(scale_empty0)
                            else:
                                tla.set_flag(scale_empty1)
                            if turn < 9 and next_expert != expert:
                                tla.set_flag(input_free)
                        if tla.const_expr(compact_lb):
                            if tla.const_expr(j < 2):
                                tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                            else:
                                tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                        else:
                            if tla.const_expr(j == 1):
                                tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                            elif tla.const_expr(j == 3):
                                tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                        if tla.const_expr(split_n):
                            if tla.const_expr(j % 2 == 0):
                                tla.set_flag(l0_ready_b0)
                                tla.wait_flag(l0_ready_a0)
                            else:
                                tla.set_flag(l0_ready_b1)
                                tla.wait_flag(l0_ready_a1)
                            if tla.const_expr(k == 0):
                                if turn % 2 == 0:
                                    tla.wait_flag(cfree0a)
                                else:
                                    tla.wait_flag(cfree1a)
                            tla.mmad_mx(ca, a, ba, init_c=(k == 0))
                            if tla.const_expr(k == 27):
                                tla.set_flag(cr0)
                            if tla.const_expr(j % 2 == 0):
                                tla.wait_flag(l0_ready_b0)
                            else:
                                tla.wait_flag(l0_ready_b1)
                            if tla.const_expr(k == 0):
                                if turn % 2 == 0:
                                    tla.wait_flag(cfree0b)
                                else:
                                    tla.wait_flag(cfree1b)
                            tla.mmad_mx(cb, a, bb_hi, init_c=(k == 0))
                            if tla.const_expr(k == 27):
                                tla.set_flag(cr1)
                        else:
                            if tla.const_expr(j % 2 == 0):
                                tla.set_flag(l0_ready_a0)
                                tla.wait_flag(l0_ready_a0)
                            else:
                                tla.set_flag(l0_ready_a1)
                                tla.wait_flag(l0_ready_a1)
                            if tla.const_expr(k == 0):
                                if turn % 2 == 0:
                                    tla.wait_flag(cfree0a)
                                else:
                                    tla.wait_flag(cfree1a)
                            tla.mmad_mx(c_full, a, b_full, init_c=(k == 0), unit_flag=(3 if k == 27 else 2))
                        if tla.const_expr(j % 2 == 0):
                            tla.set_flag(slot0)
                        else:
                            tla.set_flag(slot1)
                prefetched = True
                if turn >= 2:
                    tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
                if tla.const_expr(split_n):
                    dst_layout = tla.make_layout(
                        tla.make_shape(vector_rows, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                    )
                    act_dst = tla.make_tensor(scratch + ((turn % 2) * 2 + 0) * vector_rows * 128, dst_layout)
                    gate_dst = tla.make_tensor(scratch + ((turn % 2) * 2 + 1) * vector_rows * 128, dst_layout)
                    tla.wait_flag(cr0)
                    tla.copy(
                        act_dst,
                        tla.get_tile(ca, tla.make_coord(0, 0), tla.make_shape(vector_rows, 128)),
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0),
                    )
                    tla.copy(
                        act_dst,
                        tla.get_tile(ca, tla.make_coord(tile_rows - vector_rows, 0), tla.make_shape(vector_rows, 128)),
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1),
                    )
                    if turn % 2 == 0:
                        tla.set_flag(cfree0a)
                    else:
                        tla.set_flag(cfree1a)
                    tla.wait_flag(cr1)
                    tla.copy(
                        gate_dst,
                        tla.get_tile(cb, tla.make_coord(0, 0), tla.make_shape(vector_rows, 128)),
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0),
                    )
                    tla.copy(
                        gate_dst,
                        tla.get_tile(cb, tla.make_coord(tile_rows - vector_rows, 0), tla.make_shape(vector_rows, 128)),
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1),
                    )
                    if turn % 2 == 0:
                        tla.set_flag(cfree0b)
                    else:
                        tla.set_flag(cfree1b)
                else:
                    split_dst = tla.make_tensor(
                        scratch + (turn % 2) * vector_rows * 256,
                        tla.make_layout(
                            tla.make_shape(vector_rows, 256), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor
                        ),
                    )
                    tla.copy(
                        split_dst,
                        tla.get_tile(c_full, tla.make_coord(0, 0), tla.make_shape(vector_rows, 256)),
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=3),
                    )
                    tla.copy(
                        split_dst,
                        tla.get_tile(
                            c_full, tla.make_coord(tile_rows - vector_rows, 0), tla.make_shape(vector_rows, 256)
                        ),
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=3),
                    )
                    if turn % 2 == 0:
                        tla.set_flag(cfree0a)
                    else:
                        tla.set_flag(cfree1a)
                tla.cross_core_set_flag(result, tla.pipes.FIX)
            # === turn == 10: half N128 tile (same expert as turn 9!) ===
            ca_half = tla.make_tensor(cc, c_layout_half)
            expert_s = split_tile // 24
            las_off_h = las_stride if (expert_s != first_group) else 0
            scale_panel_h = tla.make_tensor(las + las_off_h, scale_panel_layout)
            tla.wait_flag(scale_ready)
            for batch_h in tla.range_constexpr(7):
                epoch_h = 70 + batch_h
                for j_h in tla.range_constexpr(4):
                    k_h = batch_h * 4 + j_h
                    if tla.const_expr(j_h % 2 == 0):
                        tla.wait_flag(slot0)
                    else:
                        tla.wait_flag(slot1)
                    a_bank_h = k_h if k_h < cached_k_tiles else (cached_k_tiles + j_h % 2)
                    a_h = tla.make_tensor(aa + a_bank_h * tile_rows * 128, ar)
                    if tla.const_expr(k_h < cached_k_tiles):
                        if prev < 0:
                            tla.copy(
                                a_h,
                                tla.make_tensor(la, ar),
                                scale=tla.tile_view(
                                    scale_panel_h, tla.make_shape(tile_rows, 4), tla.make_coord(0, k_h)
                                ),
                            )
                    else:
                        tla.copy(
                            a_h,
                            tla.make_tensor(la + k_h * tile_rows * 128, ar),
                            scale=tla.tile_view(scale_panel_h, tla.make_shape(tile_rows, 4), tla.make_coord(0, k_h)),
                        )
                    if tla.const_expr(j_h == 0):
                        tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=1)
                    elif tla.const_expr(j_h == 2):
                        tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=0)
                    if tla.const_expr(compact_lb):
                        l1b_half = tla.make_tensor(
                            lb + lb_base_off + ((batch_h % 2) * 2 + j_h // 2) * slot_bytes + (j_h % 2) * 16384, br_half
                        )
                    else:
                        l1b_half = tla.make_tensor(
                            lb + lb_base_off + ((epoch_h % 2) * 2 + j_h // 2) * slot_bytes + (j_h % 2) * 16384, br_half
                        )
                    l1sb_half = tla.make_tensor(lbs + k_h * 512, scale_b_half)
                    ba_h = tla.make_tensor(bb + (j_h % 2) * 32768, br_half)
                    tla.copy(ba_h, l1b_half, scale=l1sb_half)
                    if tla.const_expr(k_h == 27):
                        tla.set_flag(scale_empty0)
                        tla.set_flag(input_free)
                    if tla.const_expr(j_h == 1):
                        tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                    elif tla.const_expr(j_h == 3):
                        tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                    if tla.const_expr(j_h % 2 == 0):
                        tla.set_flag(l0_ready_a0)
                        tla.wait_flag(l0_ready_a0)
                    else:
                        tla.set_flag(l0_ready_a1)
                        tla.wait_flag(l0_ready_a1)
                    if tla.const_expr(k_h == 0):
                        tla.wait_flag(cfree0a)
                    tla.mmad_mx(ca_half, a_h, ba_h, init_c=(k_h == 0), unit_flag=(3 if k_h == 27 else 2))
                    if tla.const_expr(j_h % 2 == 0):
                        tla.set_flag(slot0)
                    else:
                        tla.set_flag(slot1)
            tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
            half_dst = tla.make_tensor(
                scratch,
                tla.make_layout(tla.make_shape(vector_rows, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor),
            )
            tla.copy(
                half_dst,
                tla.get_tile(ca_half, tla.make_coord(0, 0), tla.make_shape(vector_rows, 128)),
                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=3),
            )
            tla.copy(
                half_dst,
                tla.get_tile(ca_half, tla.make_coord(tile_rows - vector_rows, 0), tla.make_shape(vector_rows, 128)),
                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=3),
            )
            tla.set_flag(cfree0a)
            tla.cross_core_set_flag(result, tla.pipes.FIX)
            tla.wait_flag(cfree0a)
            tla.wait_flag(cfree0b)
            tla.wait_flag(cfree1a)
            tla.wait_flag(cfree1b)
            tla.wait_flag(slot0)
            tla.wait_flag(slot1)
            tla.wait_flag(scale_empty0)
            tla.wait_flag(scale_empty1)
            tla.wait_flag(input_free)
            tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
            tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
    with tla.vector():
        tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
        beta = 4.0
        linear_beta = 25.0
        clamp_value = 448.0
        out_dtype = tla.Float8E4M3FN
        y = tla.allocate(out_rows_ub * 32, tla.Int32, tla.AddressSpace.ub, 256)
        sy = tla.allocate(out_rows_ub * 8, tla.Int32, tla.AddressSpace.ub, 256)
        pk = tla.allocate(prefetch_slots * 32768, tla.Int8, tla.AddressSpace.ub, 256)
        ex_bytes = 32768 if compact_lb else 65536
        ex = tla.allocate(2 * ex_bytes, tla.Int8, tla.AddressSpace.ub, 256)
        pk_layout = tla.make_layout(tla.make_shape(32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        pk_layout_half = tla.make_layout(tla.make_shape(16384), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        vector_layout = tla.make_layout(tla.make_shape(2 * 32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        vector_layout_half = tla.make_layout(tla.make_shape(32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        transport = tla.make_layout_with_tag((4 * 128, 128), dt, tla.arch.zN)
        transport_half = tla.make_layout_with_tag((2 * 128, 128), dt, tla.arch.zN)
        loaded0 = tla.flag("loaded0", tla.pipes.MTE2, tla.pipes.VECTOR)
        loaded1 = tla.flag("loaded1", tla.pipes.MTE2, tla.pipes.VECTOR)
        loaded2 = tla.flag("loaded2", tla.pipes.MTE2, tla.pipes.VECTOR)
        empty0 = tla.flag("empty0", tla.pipes.VECTOR, tla.pipes.MTE2)
        empty1 = tla.flag("empty1", tla.pipes.VECTOR, tla.pipes.MTE2)
        empty2 = tla.flag("empty2", tla.pipes.VECTOR, tla.pipes.MTE2)
        mapped = tla.flag("mapped", tla.pipes.VECTOR, tla.pipes.MTE3)
        empty_out0 = tla.flag("empty_out0", tla.pipes.MTE3, tla.pipes.VECTOR)
        empty_out1 = tla.flag("empty_out1", tla.pipes.MTE3, tla.pipes.VECTOR)
        wr = tla.flag("write", tla.pipes.VECTOR, tla.pipes.MTE3)
        done = tla.flag("done", tla.pipes.MTE3, tla.pipes.VECTOR)
        rp = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
        inverse_lut = tla.make_tensor(
            rp, tla.make_layout(tla.make_shape(256), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        )
        # Startup optimization: launch first 1-2 HBM weight reads IMMEDIATELY before inverse_lut & route!
        sub_id = tla.arch.sub_block_idx()
        inv_sub = 1 - sub_id
        src_p0 = gw.ptr + ((first_tile * 7 + 0) * 2 + inv_sub) * 32768
        tla.copy(
            tla.make_tensor(pk, pk_layout),
            tla.make_tensor(src_p0, pk_layout),
            cache_policy=tla.params.CachePolicy.DISABLE,
        )
        tla.set_flag(loaded0)
        if tla.const_expr(prefetch_slots >= 3):
            src_p1 = gw.ptr + ((first_tile * 7 + 1) * 2 + inv_sub) * 32768
            tla.copy(
                tla.make_tensor(pk + 32768, pk_layout),
                tla.make_tensor(src_p1, pk_layout),
                cache_policy=tla.params.CachePolicy.DISABLE,
            )
            tla.set_flag(loaded1)
        # Compute inverse_lut while MTE2 is in flight (NO pipe_barrier(ALL)!)
        with tla.vec.func(mode="simd"):
            lane = tla.arange(0, dtype=tla.Int32)
            for j in tla.range_constexpr(4):
                exponent = tla.add(lane, 64 * j)
                bounded = tla.max(exponent, tla.full(8, tla.Int32))
                bits = tla.shift_left(tla.sub(tla.full(262, tla.Int32), bounded), 23)
                bits = tla.where(tla.cmp(exponent, 0, "eq"), tla.full(0, tla.Int32), bits)
                bits = tla.where(tla.cmp(exponent, 255, "eq"), tla.full(0x7F810000, tla.Int32), bits)
                tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(j)).store(bits.bitcast(tla.Float32))
        lo_tile = pair * 21 if side == 0 else split_tile
        hi_tile = split_tile if side == 0 else pair * 21 + 20
        first_group = lo_tile // 24
        last_group = hi_tile // 24
        first_row = 0
        if tla.const_expr(cumulative):
            if first_group > 0:
                first_row = route[first_group - 1].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32) - first_row
            count1 = route[last_group].to(tla.Int32) - (first_row + count0)
        else:
            for group in tla.range(first_group):
                first_row = first_row + route[group].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32)
            count1 = route[last_group].to(tla.Int32)
        maximum = count0
        if last_group != first_group and count1 > maximum:
            maximum = count1
        num_waves = (maximum + tile_rows - 1) // tile_rows
        if num_waves == 0:
            tla.wait_flag(loaded0)
            if tla.const_expr(prefetch_slots >= 3):
                tla.wait_flag(loaded1)
        for wave in tla.range(num_waves):
            tla.set_flag(empty_out0)
            tla.set_flag(empty_out1)
            tla.set_flag(done)
            if wave == 0:
                if tla.const_expr(prefetch_slots >= 3):
                    tla.set_flag(empty2)
                else:
                    tla.set_flag(empty1)
            else:
                tla.copy(
                    tla.make_tensor(pk, pk_layout),
                    tla.make_tensor(src_p0, pk_layout),
                    cache_policy=tla.params.CachePolicy.DISABLE,
                )
                tla.set_flag(loaded0)
                if tla.const_expr(prefetch_slots >= 3):
                    src_p1w = gw.ptr + ((first_tile * 7 + 1) * 2 + inv_sub) * 32768
                    tla.copy(
                        tla.make_tensor(pk + 32768, pk_layout),
                        tla.make_tensor(src_p1w, pk_layout),
                        cache_policy=tla.params.CachePolicy.DISABLE,
                    )
                    tla.set_flag(loaded1)
                    tla.set_flag(empty2)
                else:
                    tla.set_flag(empty1)
            # Precompute per-expert row counts for this wave (avoids recomputing 44 times!)
            act0_raw = min(count0 - wave * tile_rows, tile_rows)
            act1_raw = min(count1 - wave * tile_rows, tile_rows)
            base0_w = first_row + wave * tile_rows
            base1_w = first_row + count0 + wave * tile_rows
            ioff0 = 0
            ioff1 = 0
            tot0 = 0
            tot1 = 0
            if tla.const_expr(balance_rows):
                sp0 = (act0_raw + 1) // 2
                sp1 = (act1_raw + 1) // 2
                if sub_id == 1:
                    tot0 = max(act0_raw - sp0, 0)
                    base0_w = base0_w + sp0
                    tot1 = max(act1_raw - sp1, 0)
                    base1_w = base1_w + sp1
                else:
                    tot0 = max(sp0, 0)
                    tot1 = max(sp1, 0)
            else:
                first_in_sec = tile_rows - vector_rows
                sp0 = min(max((act0_raw + 1) // 2, first_in_sec), vector_rows)
                sp1 = min(max((act1_raw + 1) // 2, first_in_sec), vector_rows)
                if sub_id == 1:
                    ioff0 = sp0 - first_in_sec
                    tot0 = max(act0_raw - sp0, 0)
                    base0_w = base0_w + sp0
                    ioff1 = sp1 - first_in_sec
                    tot1 = max(act1_raw - sp1, 0)
                    base1_w = base1_w + sp1
                else:
                    tot0 = max(min(act0_raw, sp0), 0)
                    tot1 = max(min(act1_raw, sp1), 0)
            # Division-free counters for weight loading and epilogue
            load_lag = prefetch_slots - 1
            ld_t = 0
            ld_b = load_lag
            ep_turn = 0
            ep_part = 0
            ep_cnt = 0
            finished_turns = 0
            # Main steady-state loop: 77 epochs (70 full N256 batches + 7 half N128 batches)
            for epoch in tla.range(77):
                # 1) Prefetch future weight block (lag = 1 or 2)
                ld_step = epoch + load_lag
                if ld_step < 77:
                    ld_slot = ld_step % prefetch_slots
                    if ld_slot == 0:
                        tla.wait_flag(empty0)
                    elif ld_slot == 1:
                        tla.wait_flag(empty1)
                    else:
                        tla.wait_flag(empty2)
                    if ld_step < 70:
                        tile_w = (pair * 21 + ld_t) if side == 0 else (pair * 21 + 20 - ld_t)
                        src_ptr = gw.ptr + ((tile_w * 7 + ld_b) * 2 + inv_sub) * 32768
                        tla.copy(
                            tla.make_tensor(pk + ld_slot * 32768, pk_layout),
                            tla.make_tensor(src_ptr, pk_layout),
                            cache_policy=tla.params.CachePolicy.DISABLE,
                        )
                    else:
                        b_half = ld_step - 70
                        src_ptr = gw.ptr + split_tile * 28 * 16384 + (side * 14 + b_half * 2 + inv_sub) * 16384
                        tla.copy(
                            tla.make_tensor(pk + ld_slot * 32768, pk_layout_half),
                            tla.make_tensor(src_ptr, pk_layout_half),
                            cache_policy=tla.params.CachePolicy.DISABLE,
                        )
                    if ld_slot == 0:
                        tla.set_flag(loaded0)
                    elif ld_slot == 1:
                        tla.set_flag(loaded1)
                    else:
                        tla.set_flag(loaded2)
                    ld_b = ld_b + 1
                    if ld_b == 7:
                        ld_b = 0
                        ld_t = ld_t + 1
                # 2) Unpack & send current epoch to L1
                pk_slot = epoch % prefetch_slots
                if pk_slot == 0:
                    tla.wait_flag(loaded0)
                elif pk_slot == 1:
                    tla.wait_flag(loaded1)
                else:
                    tla.wait_flag(loaded2)
                if tla.const_expr(compact_lb):
                    if epoch < 70:
                        for h_idx in tla.range_constexpr(2):
                            if tla.const_expr(h_idx == 0):
                                tla.wait_flag(empty_out0)
                            else:
                                tla.wait_flag(empty_out1)
                            comp_h = tla.make_tensor(pk + pk_slot * 32768 + h_idx * 16384, pk_layout_half)
                            exp_h = tla.make_tensor(ex + h_idx * 32768, vector_layout_half)
                            with tla.vec.func(mode="simd"):
                                for group in tla.range(32):
                                    sv0 = tla.tile_view(
                                        comp_h, tla.make_shape(256), tla.make_coord(group * 2 + 0)
                                    ).load()
                                    sv1 = tla.tile_view(
                                        comp_h, tla.make_shape(256), tla.make_coord(group * 2 + 1)
                                    ).load()
                                    low0 = tla.bitwise_and(sv0, tla.full(-100, tla.Int8))
                                    low1 = tla.bitwise_and(sv1, tla.full(-100, tla.Int8))
                                    high0 = tla.bitwise_or(
                                        tla.shift_left(tla.bitwise_and(sv0, tla.full(35, tla.Int8)), 2),
                                        tla.shift_right(tla.bitwise_and(sv0, tla.full(64, tla.Int8)), 2),
                                    )
                                    high1 = tla.bitwise_or(
                                        tla.shift_left(tla.bitwise_and(sv1, tla.full(35, tla.Int8)), 2),
                                        tla.shift_right(tla.bitwise_and(sv1, tla.full(64, tla.Int8)), 2),
                                    )
                                    tla.tile_view(
                                        exp_h, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2)
                                    ).store(low0)
                                    tla.tile_view(
                                        exp_h, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2)
                                    ).store(low1)
                                    tla.tile_view(
                                        exp_h, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2 + 1)
                                    ).store(high0)
                                    tla.tile_view(
                                        exp_h, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2 + 1)
                                    ).store(high1)
                            if tla.const_expr(h_idx == 1):
                                if pk_slot == 0:
                                    tla.set_flag(empty0)
                                elif pk_slot == 1:
                                    tla.set_flag(empty1)
                                else:
                                    tla.set_flag(empty2)
                            tla.set_flag(mapped)
                            tla.wait_flag(mapped)
                            if epoch >= 1:
                                if sub_id == 0:
                                    tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                                else:
                                    tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
                            dest_h = lb + lb_base_off + (h_idx * 2 + inv_sub) * slot_bytes
                            tla.copy(
                                tla.make_tensor(dest_h, transport_half),
                                tla.make_tensor(tla.recast_ptr(ex + h_idx * 32768, dtype=dt), transport_half),
                            )
                            if tla.const_expr(h_idx == 0):
                                tla.set_flag(empty_out0)
                            else:
                                tla.set_flag(empty_out1)
                            if sub_id == 0:
                                tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=0)
                            else:
                                tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=1)
                    else:
                        hb = (epoch - 70) % 2
                        if hb == 0:
                            tla.wait_flag(empty_out0)
                        else:
                            tla.wait_flag(empty_out1)
                        comp_h = tla.make_tensor(pk + pk_slot * 32768, pk_layout_half)
                        exp_h = tla.make_tensor(ex + hb * 32768, vector_layout_half)
                        with tla.vec.func(mode="simd"):
                            for group in tla.range(32):
                                sv0 = tla.tile_view(comp_h, tla.make_shape(256), tla.make_coord(group * 2 + 0)).load()
                                sv1 = tla.tile_view(comp_h, tla.make_shape(256), tla.make_coord(group * 2 + 1)).load()
                                low0 = tla.bitwise_and(sv0, tla.full(-100, tla.Int8))
                                low1 = tla.bitwise_and(sv1, tla.full(-100, tla.Int8))
                                high0 = tla.bitwise_or(
                                    tla.shift_left(tla.bitwise_and(sv0, tla.full(35, tla.Int8)), 2),
                                    tla.shift_right(tla.bitwise_and(sv0, tla.full(64, tla.Int8)), 2),
                                )
                                high1 = tla.bitwise_or(
                                    tla.shift_left(tla.bitwise_and(sv1, tla.full(35, tla.Int8)), 2),
                                    tla.shift_right(tla.bitwise_and(sv1, tla.full(64, tla.Int8)), 2),
                                )
                                tla.tile_view(exp_h, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2)).store(
                                    low0
                                )
                                tla.tile_view(exp_h, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2)).store(
                                    low1
                                )
                                tla.tile_view(
                                    exp_h, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2 + 1)
                                ).store(high0)
                                tla.tile_view(
                                    exp_h, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2 + 1)
                                ).store(high1)
                        if pk_slot == 0:
                            tla.set_flag(empty0)
                        elif pk_slot == 1:
                            tla.set_flag(empty1)
                        else:
                            tla.set_flag(empty2)
                        tla.set_flag(mapped)
                        tla.wait_flag(mapped)
                        if sub_id == 0:
                            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                        else:
                            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
                        dest_h = lb + lb_base_off + (hb * 2 + inv_sub) * slot_bytes
                        tla.copy(
                            tla.make_tensor(dest_h, transport_half),
                            tla.make_tensor(tla.recast_ptr(ex + hb * 32768, dtype=dt), transport_half),
                        )
                        if hb == 0:
                            tla.set_flag(empty_out0)
                        else:
                            tla.set_flag(empty_out1)
                        if sub_id == 0:
                            tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=0)
                        else:
                            tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=1)
                else:
                    ofs = epoch % 2
                    if ofs == 0:
                        tla.wait_flag(empty_out0)
                    else:
                        tla.wait_flag(empty_out1)
                    if epoch < 70:
                        compressed = tla.make_tensor(pk + pk_slot * 32768, pk_layout)
                        expanded = tla.make_tensor(ex + ofs * 65536, vector_layout)
                        with tla.vec.func(mode="simd"):
                            for group in tla.range(64):
                                sv0 = tla.tile_view(
                                    compressed, tla.make_shape(256), tla.make_coord(group * 2 + 0)
                                ).load()
                                sv1 = tla.tile_view(
                                    compressed, tla.make_shape(256), tla.make_coord(group * 2 + 1)
                                ).load()
                                low0 = tla.bitwise_and(sv0, tla.full(-100, tla.Int8))
                                low1 = tla.bitwise_and(sv1, tla.full(-100, tla.Int8))
                                high0 = tla.bitwise_or(
                                    tla.shift_left(tla.bitwise_and(sv0, tla.full(35, tla.Int8)), 2),
                                    tla.shift_right(tla.bitwise_and(sv0, tla.full(64, tla.Int8)), 2),
                                )
                                high1 = tla.bitwise_or(
                                    tla.shift_left(tla.bitwise_and(sv1, tla.full(35, tla.Int8)), 2),
                                    tla.shift_right(tla.bitwise_and(sv1, tla.full(64, tla.Int8)), 2),
                                )
                                tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2)).store(
                                    low0
                                )
                                tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2)).store(
                                    low1
                                )
                                tla.tile_view(
                                    expanded, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2 + 1)
                                ).store(high0)
                                tla.tile_view(
                                    expanded, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2 + 1)
                                ).store(high1)
                    else:
                        compressed = tla.make_tensor(pk + pk_slot * 32768, pk_layout_half)
                        expanded = tla.make_tensor(ex + ofs * 65536, vector_layout_half)
                        with tla.vec.func(mode="simd"):
                            for group in tla.range(32):
                                sv0 = tla.tile_view(
                                    compressed, tla.make_shape(256), tla.make_coord(group * 2 + 0)
                                ).load()
                                sv1 = tla.tile_view(
                                    compressed, tla.make_shape(256), tla.make_coord(group * 2 + 1)
                                ).load()
                                low0 = tla.bitwise_and(sv0, tla.full(-100, tla.Int8))
                                low1 = tla.bitwise_and(sv1, tla.full(-100, tla.Int8))
                                high0 = tla.bitwise_or(
                                    tla.shift_left(tla.bitwise_and(sv0, tla.full(35, tla.Int8)), 2),
                                    tla.shift_right(tla.bitwise_and(sv0, tla.full(64, tla.Int8)), 2),
                                )
                                high1 = tla.bitwise_or(
                                    tla.shift_left(tla.bitwise_and(sv1, tla.full(35, tla.Int8)), 2),
                                    tla.shift_right(tla.bitwise_and(sv1, tla.full(64, tla.Int8)), 2),
                                )
                                tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2)).store(
                                    low0
                                )
                                tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2)).store(
                                    low1
                                )
                                tla.tile_view(
                                    expanded, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2 + 1)
                                ).store(high0)
                                tla.tile_view(
                                    expanded, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2 + 1)
                                ).store(high1)
                    if pk_slot == 0:
                        tla.set_flag(empty0)
                    elif pk_slot == 1:
                        tla.set_flag(empty1)
                    else:
                        tla.set_flag(empty2)
                    tla.set_flag(mapped)
                    tla.wait_flag(mapped)
                    if epoch >= 2:
                        if sub_id == 0:
                            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                        else:
                            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
                    destination = lb + lb_base_off + (ofs * 2 + inv_sub) * slot_bytes
                    if epoch < 70:
                        tla.copy(
                            tla.make_tensor(destination, transport),
                            tla.make_tensor(tla.recast_ptr(ex + ofs * 65536, dtype=dt), transport),
                        )
                    else:
                        tla.copy(
                            tla.make_tensor(destination, transport_half),
                            tla.make_tensor(tla.recast_ptr(ex + ofs * 65536, dtype=dt), transport_half),
                        )
                    if ofs == 0:
                        tla.set_flag(empty_out0)
                    else:
                        tla.set_flag(empty_out1)
                    if sub_id == 0:
                        tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=0)
                    else:
                        tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=1)
                # 3) Steady-state interleaved epilogue for turns 0..9 (only while epoch < 77)
                if epoch >= epilogue_start and ep_turn < 10:
                    do_ep = False
                    if tla.const_expr(epilogue_parts == 2):
                        if ep_cnt == 0 or ep_cnt == 2:
                            do_ep = True
                    else:
                        if ep_cnt < 4:
                            do_ep = True
                    if do_ep:
                        tile_e = (pair * 21 + ep_turn) if side == 0 else (pair * 21 + 20 - ep_turn)
                        if ep_part == 0:
                            tla.cross_core_wait_flag(result, tla.pipes.VECTOR)
                            tla.wait_flag(done)
                        base_e = base0_w
                        tot_e = tot0
                        ioff_e = ioff0
                        if tile_e // 24 != first_group:
                            base_e = base1_w
                            tot_e = tot1
                            ioff_e = ioff1
                        row_offset = tot_e * ep_part // epilogue_parts
                        active_e = tot_e * (ep_part + 1) // epilogue_parts - row_offset
                        if active_e > 0:
                            row_y = tla.make_layout(
                                tla.make_shape(out_rows_ub, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                            )
                            row_s = tla.make_layout(
                                tla.make_shape(out_rows_ub, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                            )
                            ub_y_f8 = tla.make_tensor(tla.recast_ptr(y + row_offset * 32, dtype=out_dtype), row_y)
                            ub_sy_half = tla.make_tensor(sy + row_offset * 8, row_s)
                            if tla.const_expr(split_n):
                                row_c = tla.make_layout(
                                    tla.make_shape(vector_rows, 128),
                                    tla.make_stride(128, 1),
                                    layoutTag=tla.arch.RowMajor,
                                )
                                ub_act_half = tla.make_tensor(
                                    scratch + ((ep_turn % 2) * 2 + 0) * vector_rows * 128 + (ioff_e + row_offset) * 128,
                                    row_c,
                                )
                                ub_gate_half = tla.make_tensor(
                                    scratch + ((ep_turn % 2) * 2 + 1) * vector_rows * 128 + (ioff_e + row_offset) * 128,
                                    row_c,
                                )
                            else:
                                row_c = tla.make_layout(
                                    tla.make_shape(vector_rows, 128),
                                    tla.make_stride(256, 1),
                                    layoutTag=tla.arch.RowMajor,
                                )
                                ub_act_half = tla.make_tensor(
                                    scratch + (ep_turn % 2) * vector_rows * 256 + (ioff_e + row_offset) * 256,
                                    row_c,
                                )
                                ub_gate_half = tla.make_tensor(
                                    scratch + (ep_turn % 2) * vector_rows * 256 + (ioff_e + row_offset) * 256 + 128,
                                    row_c,
                                )
                            with tla.vec.func(mode="simd"):
                                m_src = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                                high_mask = tla.cmp(tla.arange(0, dtype=tla.Int32), 32, "ge")
                                m_lo = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
                                v7F80 = tla.full(32640, tla.Int32)
                                v_zero = tla.full(0, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo)
                                cast_f8 = tla.params.CastParams(
                                    reg_slot=tla.params.RegSlot.ZERO,
                                    sat_mode=tla.params.SatMode.SAT,
                                    round_mode=tla.params.RoundMode.CAST_RINT,
                                )
                                for r in tla.range(active_e):
                                    scale_word = v_zero
                                    for chunk in tla.range_constexpr(2):
                                        col = chunk * 64
                                        a_reg = tla.get_tile(
                                            ub_act_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                        ).load(
                                            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                                        )
                                        g_reg = tla.get_tile(
                                            ub_gate_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                        ).load(
                                            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                                        )
                                        widen = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
                                        gate = tla.mul(a_reg.to(tla.Float32, widen), 64.0, mask=m_src)
                                        up = tla.mul(g_reg.to(tla.Float32, widen), 64.0, mask=m_src)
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
                                        upper_c = tla.full(clamp_value, tla.Float32)
                                        lower_c = tla.full(-clamp_value, tla.Float32)
                                        scaled = tla.where(tla.cmp(scaled, upper_c, "gt"), upper_c, scaled)
                                        scaled = tla.where(tla.cmp(scaled, lower_c, "lt"), lower_c, scaled)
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
                        if ep_part == epilogue_parts - 1:
                            if tot_e > 0:
                                tla.set_flag(wr)
                                tla.wait_flag(wr)
                                out_y = tla.make_tensor(
                                    gm_y.ptr + base_e * 768 + (tile_e % 24) * 32,
                                    tla.make_layout(
                                        tla.make_shape(tot_e, 32), tla.make_stride(768, 1), layoutTag=tla.arch.RowMajor
                                    ),
                                )
                                src_y = tla.make_tensor(
                                    y,
                                    tla.make_layout(
                                        tla.make_shape(tot_e, 32), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor
                                    ),
                                )
                                out_s = tla.make_tensor(
                                    gm_sy.ptr + base_e * 24 + tile_e % 24,
                                    tla.make_layout(
                                        tla.make_shape(tot_e, 1), tla.make_stride(24, 1), layoutTag=tla.arch.RowMajor
                                    ),
                                )
                                src_s = tla.make_tensor(
                                    sy,
                                    tla.make_layout(
                                        tla.make_shape(tot_e, 1), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                                    ),
                                )
                                tla.copy(out_y, src_y)
                                tla.copy(out_s, src_s)
                            tla.set_flag(done)
                            tla.cross_core_set_flag(result_free, tla.pipes.VECTOR)
                            ep_part = 0
                            finished_turns = finished_turns + 1
                        else:
                            ep_part = ep_part + 1
                    ep_cnt = ep_cnt + 1
                    if ep_cnt == 7:
                        ep_cnt = 0
                        ep_turn = ep_turn + 1
            # === Zero-idle 1-shot tail drain: finish any remaining full turns (e.g. turn 9) + turn 10 ===
            for rem_turn in tla.range(finished_turns, 10):
                tile_r = (pair * 21 + rem_turn) if side == 0 else (pair * 21 + 20 - rem_turn)
                if ep_part == 0:
                    tla.cross_core_wait_flag(result, tla.pipes.VECTOR)
                    tla.wait_flag(done)
                base_r = base0_w
                tot_r = tot0
                ioff_r = ioff0
                if tile_r // 24 != first_group:
                    base_r = base1_w
                    tot_r = tot1
                    ioff_r = ioff1
                row_off_r = tot_r * ep_part // epilogue_parts
                act_r = tot_r - row_off_r
                if act_r > 0:
                    row_y_r = tla.make_layout(
                        tla.make_shape(out_rows_ub, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                    )
                    row_s_r = tla.make_layout(
                        tla.make_shape(out_rows_ub, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                    )
                    ub_y_r = tla.make_tensor(tla.recast_ptr(y + row_off_r * 32, dtype=out_dtype), row_y_r)
                    ub_sy_r = tla.make_tensor(sy + row_off_r * 8, row_s_r)
                    if tla.const_expr(split_n):
                        row_c_r = tla.make_layout(
                            tla.make_shape(vector_rows, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                        )
                        ub_act_r = tla.make_tensor(
                            scratch + ((rem_turn % 2) * 2 + 0) * vector_rows * 128 + (ioff_r + row_off_r) * 128,
                            row_c_r,
                        )
                        ub_gate_r = tla.make_tensor(
                            scratch + ((rem_turn % 2) * 2 + 1) * vector_rows * 128 + (ioff_r + row_off_r) * 128,
                            row_c_r,
                        )
                    else:
                        row_c_r = tla.make_layout(
                            tla.make_shape(vector_rows, 128), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor
                        )
                        ub_act_r = tla.make_tensor(
                            scratch + (rem_turn % 2) * vector_rows * 256 + (ioff_r + row_off_r) * 256, row_c_r
                        )
                        ub_gate_r = tla.make_tensor(
                            scratch + (rem_turn % 2) * vector_rows * 256 + (ioff_r + row_off_r) * 256 + 128, row_c_r
                        )
                    with tla.vec.func(mode="simd"):
                        m_src_r = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                        high_mask_r = tla.cmp(tla.arange(0, dtype=tla.Int32), 32, "ge")
                        m_lo_r = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
                        v7F80_r = tla.full(32640, tla.Int32)
                        v_zero_r = tla.full(0, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo_r)
                        cast_f8_r = tla.params.CastParams(
                            reg_slot=tla.params.RegSlot.ZERO,
                            sat_mode=tla.params.SatMode.SAT,
                            round_mode=tla.params.RoundMode.CAST_RINT,
                        )
                        for r_r in tla.range(act_r):
                            scale_word_r = v_zero_r
                            for chunk_r in tla.range_constexpr(2):
                                col_r = chunk_r * 64
                                a_reg_r = tla.get_tile(
                                    ub_act_r, tla.make_coord(r_r, col_r), tla.make_shape(1, 64)
                                ).load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16))
                                g_reg_r = tla.get_tile(
                                    ub_gate_r, tla.make_coord(r_r, col_r), tla.make_shape(1, 64)
                                ).load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16))
                                widen_r = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
                                gate_r = tla.mul(a_reg_r.to(tla.Float32, widen_r), 64.0, mask=m_src_r)
                                up_r = tla.mul(g_reg_r.to(tla.Float32, widen_r), 64.0, mask=m_src_r)
                                one_r = tla.full(1.0, tla.Float32)
                                abs_gate_r = tla.abs(gate_r)
                                gate_exp_r = tla.exp(tla.mul(abs_gate_r, -2.0 / beta))
                                sig_exp_r = tla.exp(tla.neg(abs_gate_r))
                                gate_num_r = tla.sub(one_r, gate_exp_r)
                                gate_num_r = tla.where(
                                    tla.cmp(gate_r, 0.0, "ge"), gate_num_r, tla.neg(tla.mul(gate_num_r, sig_exp_r))
                                )
                                gate_den_r = tla.mul(tla.add(gate_exp_r, 1.0), tla.add(sig_exp_r, 1.0))
                                up_exp_r = tla.exp(tla.mul(tla.abs(up_r), -2.0 / linear_beta))
                                up_num_r = tla.sub(one_r, up_exp_r)
                                up_num_r = tla.where(tla.cmp(up_r, 0.0, "ge"), up_num_r, tla.neg(up_num_r))
                                numerator_r = tla.mul(tla.mul(gate_num_r, up_num_r), beta * linear_beta)
                                denominator_r = tla.mul(gate_den_r, tla.add(up_exp_r, 1.0))
                                s_val_r = tla.div(numerator_r, denominator_r)
                                s_bf_r = s_val_r.to(
                                    tla.BFloat16,
                                    tla.params.CastParams(
                                        reg_slot=tla.params.RegSlot.ZERO,
                                        sat_mode=tla.params.SatMode.NOSAT,
                                        round_mode=tla.params.RoundMode.CAST_RINT,
                                    ),
                                ).to(tla.Float32, tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO))
                                s_bf16_r = tla.shift_right(s_bf_r.bitcast(tla.Int32), 16)
                                exp_bits_r = tla.bitwise_and(s_bf16_r, v7F80_r)
                                max_lo_r = exp_bits_r.reduce(tla.ReductionOp.MAX, mask=m_lo_r)
                                max_hi_r = exp_bits_r.reduce(tla.ReductionOp.MAX, mask=high_mask_r)
                                lo_exp_r = tla.shift_right(max_lo_r, 7)
                                hi_exp_r = tla.shift_right(max_hi_r, 7)
                                lo_byte_r = tla.max(tla.sub(lo_exp_r, 8), v_zero_r)
                                hi_byte_r = tla.max(tla.sub(hi_exp_r, 8), v_zero_r)
                                byte_lo_r = tla.add(
                                    lo_byte_r, tla.shift_left(tla.shift_right(tla.add(lo_exp_r, 1), 8), 3)
                                )
                                byte_hi_r = tla.add(
                                    hi_byte_r, tla.shift_left(tla.shift_right(tla.add(hi_exp_r, 1), 8), 3)
                                )
                                index_r = tla.where(
                                    m_lo_r, tla.full(lo_exp_r, tla.Int32), tla.full(hi_exp_r, tla.Int32)
                                )
                                inv_r = tla.gather(
                                    tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(0)),
                                    index_r,
                                    mask=m_src_r,
                                )
                                scaled_r = tla.mul(s_bf_r, inv_r, mask=m_src_r)
                                upper_c_r = tla.full(clamp_value, tla.Float32)
                                lower_c_r = tla.full(-clamp_value, tla.Float32)
                                scaled_r = tla.where(tla.cmp(scaled_r, upper_c_r, "gt"), upper_c_r, scaled_r)
                                scaled_r = tla.where(tla.cmp(scaled_r, lower_c_r, "lt"), lower_c_r, scaled_r)
                                y_chunk_r = tla.get_tile(ub_y_r, tla.make_coord(r_r, col_r), tla.make_shape(1, 64))
                                y_chunk_r.store(
                                    scaled_r.to(out_dtype, cast_f8_r, mask=m_src_r),
                                    tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32),
                                )
                                word16_r = tla.bitwise_or(byte_lo_r, tla.shift_left(byte_hi_r, 8))
                                scale_word_r = tla.bitwise_or(scale_word_r, tla.shift_left(word16_r, chunk_r * 16))
                            sy_cell_r = tla.get_tile(ub_sy_r, tla.make_coord(r_r, 0), tla.make_shape(1, 1))
                            sy_cell_r.store(scale_word_r)
                if tot_r > 0:
                    tla.set_flag(wr)
                    tla.wait_flag(wr)
                    out_y_r = tla.make_tensor(
                        gm_y.ptr + base_r * 768 + (tile_r % 24) * 32,
                        tla.make_layout(
                            tla.make_shape(tot_r, 32), tla.make_stride(768, 1), layoutTag=tla.arch.RowMajor
                        ),
                    )
                    src_y_r = tla.make_tensor(
                        y,
                        tla.make_layout(tla.make_shape(tot_r, 32), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor),
                    )
                    out_s_r = tla.make_tensor(
                        gm_sy.ptr + base_r * 24 + tile_r % 24,
                        tla.make_layout(tla.make_shape(tot_r, 1), tla.make_stride(24, 1), layoutTag=tla.arch.RowMajor),
                    )
                    src_s_r = tla.make_tensor(
                        sy,
                        tla.make_layout(tla.make_shape(tot_r, 1), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor),
                    )
                    tla.copy(out_y_r, src_y_r)
                    tla.copy(out_s_r, src_s_r)
                tla.set_flag(done)
                tla.cross_core_set_flag(result_free, tla.pipes.VECTOR)
                ep_part = 0
            # === 1-shot half N128 tile (turn == 10) ===
            tla.cross_core_wait_flag(result, tla.pipes.VECTOR)
            tla.wait_flag(done)
            base_h = base0_w
            tot_h = tot0
            ioff_h = ioff0
            if split_tile // 24 != first_group:
                base_h = base1_w
                tot_h = tot1
                ioff_h = ioff1
            if tot_h > 0:
                row_y_h = tla.make_layout(
                    tla.make_shape(out_rows_ub, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                )
                row_s_h = tla.make_layout(
                    tla.make_shape(out_rows_ub, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                )
                row_c128 = tla.make_layout(
                    tla.make_shape(vector_rows, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                )
                ub_y_h = tla.make_tensor(tla.recast_ptr(y, dtype=out_dtype), row_y_h)
                ub_sy_h = tla.make_tensor(sy, row_s_h)
                ub_half_c = tla.make_tensor(scratch + ioff_h * 128, row_c128)
                with tla.vec.func(mode="simd"):
                    m_src_h = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                    high_mask_h = tla.cmp(tla.arange(0, dtype=tla.Int32), 32, "ge")
                    m_lo_h = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
                    v7F80_h = tla.full(32640, tla.Int32)
                    v_zero_h = tla.full(0, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo_h)
                    cast_f8_h = tla.params.CastParams(
                        reg_slot=tla.params.RegSlot.ZERO,
                        sat_mode=tla.params.SatMode.SAT,
                        round_mode=tla.params.RoundMode.CAST_RINT,
                    )
                    for r_h in tla.range(tot_h):
                        a_reg_h = tla.get_tile(ub_half_c, tla.make_coord(r_h, 0), tla.make_shape(1, 64)).load(
                            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                        )
                        g_reg_h = tla.get_tile(ub_half_c, tla.make_coord(r_h, 64), tla.make_shape(1, 64)).load(
                            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                        )
                        widen_h = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
                        gate_h = tla.mul(a_reg_h.to(tla.Float32, widen_h), 64.0, mask=m_src_h)
                        up_h = tla.mul(g_reg_h.to(tla.Float32, widen_h), 64.0, mask=m_src_h)
                        one_h = tla.full(1.0, tla.Float32)
                        abs_gate_h = tla.abs(gate_h)
                        gate_exp_h = tla.exp(tla.mul(abs_gate_h, -2.0 / beta))
                        sig_exp_h = tla.exp(tla.neg(abs_gate_h))
                        gate_num_h = tla.sub(one_h, gate_exp_h)
                        gate_num_h = tla.where(
                            tla.cmp(gate_h, 0.0, "ge"), gate_num_h, tla.neg(tla.mul(gate_num_h, sig_exp_h))
                        )
                        gate_den_h = tla.mul(tla.add(gate_exp_h, 1.0), tla.add(sig_exp_h, 1.0))
                        up_exp_h = tla.exp(tla.mul(tla.abs(up_h), -2.0 / linear_beta))
                        up_num_h = tla.sub(one_h, up_exp_h)
                        up_num_h = tla.where(tla.cmp(up_h, 0.0, "ge"), up_num_h, tla.neg(up_num_h))
                        numerator_h = tla.mul(tla.mul(gate_num_h, up_num_h), beta * linear_beta)
                        denominator_h = tla.mul(gate_den_h, tla.add(up_exp_h, 1.0))
                        s_val_h = tla.div(numerator_h, denominator_h)
                        s_bf_h = s_val_h.to(
                            tla.BFloat16,
                            tla.params.CastParams(
                                reg_slot=tla.params.RegSlot.ZERO,
                                sat_mode=tla.params.SatMode.NOSAT,
                                round_mode=tla.params.RoundMode.CAST_RINT,
                            ),
                        ).to(tla.Float32, tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO))
                        s_bf16_h = tla.shift_right(s_bf_h.bitcast(tla.Int32), 16)
                        exp_bits_h = tla.bitwise_and(s_bf16_h, v7F80_h)
                        max_lo_h = exp_bits_h.reduce(tla.ReductionOp.MAX, mask=m_lo_h)
                        max_hi_h = exp_bits_h.reduce(tla.ReductionOp.MAX, mask=high_mask_h)
                        lo_exp_h = tla.shift_right(max_lo_h, 7)
                        hi_exp_h = tla.shift_right(max_hi_h, 7)
                        lo_byte_h = tla.max(tla.sub(lo_exp_h, 8), v_zero_h)
                        hi_byte_h = tla.max(tla.sub(hi_exp_h, 8), v_zero_h)
                        byte_lo_h = tla.add(lo_byte_h, tla.shift_left(tla.shift_right(tla.add(lo_exp_h, 1), 8), 3))
                        byte_hi_h = tla.add(hi_byte_h, tla.shift_left(tla.shift_right(tla.add(hi_exp_h, 1), 8), 3))
                        index_h = tla.where(m_lo_h, tla.full(lo_exp_h, tla.Int32), tla.full(hi_exp_h, tla.Int32))
                        inv_h = tla.gather(
                            tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(0)), index_h, mask=m_src_h
                        )
                        scaled_h = tla.mul(s_bf_h, inv_h, mask=m_src_h)
                        upper_c_h = tla.full(clamp_value, tla.Float32)
                        lower_c_h = tla.full(-clamp_value, tla.Float32)
                        scaled_h = tla.where(tla.cmp(scaled_h, upper_c_h, "gt"), upper_c_h, scaled_h)
                        scaled_h = tla.where(tla.cmp(scaled_h, lower_c_h, "lt"), lower_c_h, scaled_h)
                        y_chunk_h = tla.get_tile(ub_y_h, tla.make_coord(r_h, 0), tla.make_shape(1, 64))
                        y_chunk_h.store(
                            scaled_h.to(out_dtype, cast_f8_h, mask=m_src_h),
                            tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32),
                        )
                        word16_h = tla.bitwise_or(byte_lo_h, tla.shift_left(byte_hi_h, 8))
                        sy_cell_h = tla.get_tile(ub_sy_h, tla.make_coord(r_h, 0), tla.make_shape(1, 1))
                        sy_cell_h.store(word16_h)
                tla.set_flag(wr)
                tla.wait_flag(wr)
                out_y_h = tla.make_tensor(
                    gm_y.ptr + base_h * 768 + (split_tile % 24) * 32 + side * 16,
                    tla.make_layout(tla.make_shape(tot_h, 16), tla.make_stride(768, 1), layoutTag=tla.arch.RowMajor),
                )
                src_y_h = tla.make_tensor(
                    y,
                    tla.make_layout(tla.make_shape(tot_h, 16), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor),
                )
                out_s_h = tla.make_tensor(
                    tla.recast_ptr(gm_sy.ptr, dtype=tla.Int16) + base_h * 48 + (split_tile % 24) * 2 + side,
                    tla.make_layout(tla.make_shape(tot_h, 1), tla.make_stride(48, 1), layoutTag=tla.arch.RowMajor),
                )
                src_s_h = tla.make_tensor(
                    tla.recast_ptr(sy, dtype=tla.Int16),
                    tla.make_layout(tla.make_shape(tot_h, 1), tla.make_stride(16, 1), layoutTag=tla.arch.RowMajor),
                )
                tla.copy(out_y_h, src_y_h)
                tla.copy(out_s_h, src_s_h)
            tla.set_flag(done)
            tla.cross_core_set_flag(result_free, tla.pipes.VECTOR)
            tla.wait_flag(done)
            tla.wait_flag(empty0)
            tla.wait_flag(empty1)
            if tla.const_expr(prefetch_slots >= 3):
                tla.wait_flag(empty2)
            tla.wait_flag(empty_out0)
            tla.wait_flag(empty_out1)
            if sub_id == 0:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)


@tla.kernel
def grouped_situ_e14_multirow_balanced_kernel(
    gx: tla.Tensor,
    gs: tla.Tensor,
    gw: tla.Tensor,
    gsb: tla.Tensor,
    gm_y: tla.Tensor,
    gm_sy: tla.Tensor,
    route: tla.Tensor,
    cumulative: tla.Constexpr[bool],
    tile_rows: tla.Constexpr[int],
    cached_k_tiles: tla.Constexpr[int],
    l1_pin_tiles: tla.Constexpr[int],
    split_n: tla.Constexpr[bool],
    lb_pad: tla.Constexpr[int] = 0,
    lb_base_off: tla.Constexpr[int] = 0,
    slice_stride: tla.Constexpr[int] = 2,
    epilogue_start: tla.Constexpr[int] = 10,
    use_unit_flag: tla.Constexpr[bool] = False,
):
    """32-core balanced 10.5-tile E=14 kernel for M=449..1344 (tile_rows=48/64/80/96).

    Pairs split-N128 double-buffered MTE1/CUBE/FIX overlap with mutually exclusive
    L0A/L1 activation residency, bank-staggered 64 KB L1 weight slots, staggered
    epilogue interleaving, optional hardware unit_flag=0b11, and one-shot tail drain.
    """
    core_idx = tla.arch.block_idx()
    pair = core_idx // 2
    side = core_idx % 2
    split_tile = pair * 21 + 10
    first_tile = pair * 21 if side == 0 else (pair * 21 + 20)
    vector_rows = ((tile_rows + 31) // 32) * 16
    two_half_flush = (tile_rows // 2) > 40
    out_rows_ub = 24 if two_half_flush else (tile_rows // 2)
    res_end = cached_k_tiles + l1_pin_tiles
    full_res = res_end >= 28
    stream_base = 0 if cached_k_tiles >= 4 else res_end
    la_slots = (28 - cached_k_tiles) if full_res else ((l1_pin_tiles + 4) if cached_k_tiles >= 4 else (res_end + 4))
    slot_bytes = 2 * 32768 + lb_pad
    balance_rows = tile_rows == 32 or tile_rows == 64 or tile_rows == 96
    dt = tla.Float8E4M3FN
    st = tla.Float8E8M0
    la = tla.allocate(la_slots * tile_rows * 128, dt, tla.AddressSpace.l1, 512)
    las = tla.allocate(tile_rows * 112, st, tla.AddressSpace.l1, 512)
    lb = tla.allocate(lb_base_off + 4 * slot_bytes, dt, tla.AddressSpace.l1, 512)
    lbs = tla.allocate(2 * 28 * 1024, st, tla.AddressSpace.l1, 512)
    aa = tla.allocate((cached_k_tiles + 2) * tile_rows * 128, dt, tla.AddressSpace.l0a, 1024)
    bb = tla.allocate(2 * 128 * 256, dt, tla.AddressSpace.l0b, 1024)
    cc = tla.allocate(4 * tile_rows * 128, tla.Float32, tla.AddressSpace.l0c, 1024)
    scratch = tla.allocate(2 * vector_rows * 256, tla.BFloat16, tla.AddressSpace.ub, 256)
    ready = tla.cross_flag("weight_ready", mode=4)
    free = tla.cross_flag("weight_free", mode=4)
    result = tla.cross_flag("projection_ready")
    result_free = tla.cross_flag("projection_free")
    with tla.cube():
        tail_ready = tla.flag("activation_tail_ready", tla.pipes.MTE2, tla.pipes.MTE1)
        tail2_ready = tla.flag("activation_tail2_ready", tla.pipes.MTE2, tla.pipes.MTE1)
        head_copied = tla.flag("a_head_copied", tla.pipes.MTE1, tla.pipes.MTE2)
        input_ready = tla.flag("input_ready", tla.pipes.MTE2, tla.pipes.MTE1)
        input_free = tla.flag("input_free", tla.pipes.MTE1, tla.pipes.MTE2)
        l0_ready_a0 = tla.flag("l0_ready_a0", tla.pipes.MTE1, tla.pipes.CUBE)
        l0_ready_b0 = tla.flag("l0_ready_b0", tla.pipes.MTE1, tla.pipes.CUBE)
        l0_ready_a1 = tla.flag("l0_ready_a1", tla.pipes.MTE1, tla.pipes.CUBE)
        l0_ready_b1 = tla.flag("l0_ready_b1", tla.pipes.MTE1, tla.pipes.CUBE)
        slot0 = tla.flag("mx_slot0", tla.pipes.CUBE, tla.pipes.MTE1)
        slot1 = tla.flag("mx_slot1", tla.pipes.CUBE, tla.pipes.MTE1)
        cr0 = tla.flag("acc_ready0", tla.pipes.CUBE, tla.pipes.FIX)
        cr1 = tla.flag("acc_ready1", tla.pipes.CUBE, tla.pipes.FIX)
        cfree0a = tla.flag("c_free0a", tla.pipes.FIX, tla.pipes.CUBE)
        cfree0b = tla.flag("c_free0b", tla.pipes.FIX, tla.pipes.CUBE)
        cfree1a = tla.flag("c_free1a", tla.pipes.FIX, tla.pipes.CUBE)
        cfree1b = tla.flag("c_free1b", tla.pipes.FIX, tla.pipes.CUBE)
        ardy0 = tla.flag("a_stream_ready0", tla.pipes.MTE2, tla.pipes.MTE1)
        ardy1 = tla.flag("a_stream_ready1", tla.pipes.MTE2, tla.pipes.MTE1)
        afree0 = tla.flag("a_stream_free0", tla.pipes.MTE1, tla.pipes.MTE2)
        afree1 = tla.flag("a_stream_free1", tla.pipes.MTE1, tla.pipes.MTE2)
        ar = tla.make_layout_with_tag((tile_rows, 128), dt, tla.arch.zN)
        br_full = tla.make_layout_with_tag((128, 256), dt, tla.arch.nZ)
        br_half = tla.make_layout_with_tag((128, 128), dt, tla.arch.nZ)
        c_layout_half = tla.make_layout_with_tag((tile_rows, 128), tla.Float32, tla.arch.L0Clayout)
        c_layout_full = tla.make_layout_with_tag((tile_rows, 256), tla.Float32, tla.arch.L0Clayout)
        scale_panel = tla.make_tensor(las, tla.make_layout_with_tag((tile_rows, 112), st, tla.arch.zZMxScale))
        scale_b = tla.make_layout_with_tag((4, 256), st, tla.arch.nNMxScale)
        scale_b_half = tla.make_layout_with_tag((4, 128), st, tla.arch.nNMxScale)
        scale_mem = tla.make_layout(tla.make_shape(28 * 1024), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        scale_mem_half = tla.make_layout(tla.make_shape(28 * 512), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        scale_ready = tla.flag("scale_prefetch", tla.pipes.MTE2, tla.pipes.MTE1)
        scale_empty0 = tla.flag("scale_empty0", tla.pipes.MTE1, tla.pipes.MTE2)
        scale_empty1 = tla.flag("scale_empty1", tla.pipes.MTE1, tla.pipes.MTE2)
        # Zero-stall startup: launch first tile's 28KB B-scale copy BEFORE reading route!
        tla.copy(
            tla.make_tensor(tla.recast_ptr(lbs, dtype=tla.Int8), scale_mem),
            tla.make_tensor(tla.recast_ptr(gsb.ptr + first_tile * 28 * 1024, dtype=tla.Int8), scale_mem),
        )
        tla.set_flag(scale_ready)
        lo_tile = pair * 21 if side == 0 else split_tile
        hi_tile = split_tile if side == 0 else pair * 21 + 20
        first_group = lo_tile // 24
        last_group = hi_tile // 24
        first_row = 0
        if tla.const_expr(cumulative):
            if first_group > 0:
                first_row = route[first_group - 1].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32) - first_row
            count1 = route[last_group].to(tla.Int32) - (first_row + count0)
        else:
            for group in tla.range(first_group):
                first_row = first_row + route[group].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32)
            count1 = route[last_group].to(tla.Int32)
        maximum = count0
        if last_group != first_group and count1 > maximum:
            maximum = count1
        num_waves = (maximum + tile_rows - 1) // tile_rows
        if num_waves == 0:
            tla.wait_flag(scale_ready)
        for wave in tla.range(num_waves):
            tla.set_flag(afree0)
            tla.set_flag(afree1)
            tla.set_flag(slot0)
            tla.set_flag(slot1)
            tla.set_flag(input_free)
            tla.set_flag(cfree0a)
            tla.set_flag(cfree0b)
            tla.set_flag(cfree1a)
            tla.set_flag(cfree1b)
            prefetched = False
            if wave == 0:
                prefetched = True
                tla.set_flag(scale_empty1)
            else:
                tla.set_flag(scale_empty0)
                tla.set_flag(scale_empty1)
            prev = -1
            for turn in tla.range(10):
                ca = tla.make_tensor(cc + ((turn % 2) * 2 + 0) * tile_rows * 128, c_layout_half)
                cb = tla.make_tensor(cc + ((turn % 2) * 2 + 1) * tile_rows * 128, c_layout_half)
                c_full = tla.make_tensor(cc + (turn % 2) * tile_rows * 256, c_layout_full)
                tile = (pair * 21 + turn) if side == 0 else (pair * 21 + 20 - turn)
                next_tile = (pair * 21 + turn + 1) if side == 0 else (pair * 21 + 19 - turn)
                expert = tile // 24
                base_row = first_row + wave * tile_rows
                active = count0 - wave * tile_rows
                if expert != first_group:
                    base_row = first_row + count0 + wave * tile_rows
                    active = count1 - wave * tile_rows
                active = min(active, tile_rows)
                if active <= 0:
                    active = 1
                    base_row = 0
                upper = (active + 1) // 2
                lower = active - upper
                refresh = expert != prev
                if refresh:
                    tla.wait_flag(input_free)
                    full_a = tla.make_tensor(la, tla.make_layout_with_tag((tile_rows, la_slots * 128), dt, tla.arch.zN))
                    if tla.const_expr(balance_rows):
                        ga = tla.make_tensor(
                            gx.ptr + base_row * 3584,
                            tla.make_layout(
                                tla.make_shape(upper, 256), tla.make_stride(3584, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        gsa = tla.make_tensor(
                            gs.ptr + base_row * 112,
                            tla.make_layout(
                                tla.make_shape((1, upper), (2, 56)),
                                tla.make_stride((112, 112), (1, 2)),
                                origin_shape=tla.make_shape(upper, 112),
                                layoutTag=tla.arch.RowMajorMxScaleA,
                            ),
                        )
                        tla.copy(tla.get_tile(full_a, tla.make_coord(0, 0), tla.make_shape(upper, 256)), ga)
                        tla.copy(tla.get_tile(scale_panel, tla.make_coord(0, 0), tla.make_shape(upper, 112)), gsa)
                        if lower > 0:
                            ga_lo = tla.make_tensor(
                                gx.ptr + (base_row + upper) * 3584,
                                tla.make_layout(
                                    tla.make_shape(lower, 256), tla.make_stride(3584, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            gsa_lo = tla.make_tensor(
                                gs.ptr + (base_row + upper) * 112,
                                tla.make_layout(
                                    tla.make_shape((1, lower), (2, 56)),
                                    tla.make_stride((112, 112), (1, 2)),
                                    origin_shape=tla.make_shape(lower, 112),
                                    layoutTag=tla.arch.RowMajorMxScaleA,
                                ),
                            )
                            tla.copy(
                                tla.get_tile(full_a, tla.make_coord(vector_rows, 0), tla.make_shape(lower, 256)), ga_lo
                            )
                            tla.copy(
                                tla.get_tile(scale_panel, tla.make_coord(vector_rows, 0), tla.make_shape(lower, 112)),
                                gsa_lo,
                            )
                    else:
                        ga = tla.make_tensor(
                            gx.ptr + base_row * 3584,
                            tla.make_layout(
                                tla.make_shape(active, 256), tla.make_stride(3584, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        gsa = tla.make_tensor(
                            gs.ptr + base_row * 112,
                            tla.make_layout(
                                tla.make_shape((1, active), (2, 56)),
                                tla.make_stride((112, 112), (1, 2)),
                                origin_shape=tla.make_shape(active, 112),
                                layoutTag=tla.arch.RowMajorMxScaleA,
                            ),
                        )
                        tla.copy(tla.tile_view(full_a, tla.make_shape(active, 256), tla.make_coord(0, 0)), ga)
                        tla.copy(tla.tile_view(scale_panel, tla.make_shape(active, 112), tla.make_coord(0, 0)), gsa)
                    prev = expert
                if prefetched:
                    tla.wait_flag(scale_ready)
                    if refresh:
                        tla.set_flag(input_ready)
                        tla.wait_flag(input_ready)
                else:
                    if turn % 2 == 0:
                        tla.wait_flag(scale_empty0)
                    else:
                        tla.wait_flag(scale_empty1)
                    tla.copy(
                        tla.make_tensor(tla.recast_ptr(lbs + (turn % 2) * 28 * 1024, dtype=tla.Int8), scale_mem),
                        tla.make_tensor(tla.recast_ptr(gsb.ptr + tile * 28 * 1024, dtype=tla.Int8), scale_mem),
                    )
                    tla.set_flag(input_ready)
                    tla.wait_flag(input_ready)
                if refresh:
                    first_end = la_slots if full_res else res_end
                    tail_a = tla.make_tensor(la, tla.make_layout_with_tag((tile_rows, la_slots * 128), dt, tla.arch.zN))
                    if tla.const_expr(balance_rows):
                        gtail_hi = tla.make_tensor(
                            gx.ptr + base_row * 3584 + 256,
                            tla.make_layout(
                                tla.make_shape(upper, (first_end - 2) * 128),
                                tla.make_stride(3584, 1),
                                layoutTag=tla.arch.RowMajor,
                            ),
                        )
                        tla.copy(
                            tla.get_tile(tail_a, tla.make_coord(0, 256), tla.make_shape(upper, (first_end - 2) * 128)),
                            gtail_hi,
                        )
                        if lower > 0:
                            gtail_lo = tla.make_tensor(
                                gx.ptr + (base_row + upper) * 3584 + 256,
                                tla.make_layout(
                                    tla.make_shape(lower, (first_end - 2) * 128),
                                    tla.make_stride(3584, 1),
                                    layoutTag=tla.arch.RowMajor,
                                ),
                            )
                            tla.copy(
                                tla.get_tile(
                                    tail_a,
                                    tla.make_coord(vector_rows, 256),
                                    tla.make_shape(lower, (first_end - 2) * 128),
                                ),
                                gtail_lo,
                            )
                    else:
                        gtail = tla.make_tensor(
                            gx.ptr + base_row * 3584 + 256,
                            tla.make_layout(
                                tla.make_shape(active, (first_end - 2) * 128),
                                tla.make_stride(3584, 1),
                                layoutTag=tla.arch.RowMajor,
                            ),
                        )
                        tla.copy(
                            tla.get_tile(tail_a, tla.make_coord(0, 256), tla.make_shape(active, (first_end - 2) * 128)),
                            gtail,
                        )
                    tla.set_flag(tail_ready)
                for batch_no in tla.range_constexpr(7):
                    if tla.const_expr(batch_no == 2):
                        if turn % 2 == 0:
                            tla.wait_flag(scale_empty1)
                        else:
                            tla.wait_flag(scale_empty0)
                        if turn < 9:
                            tla.copy(
                                tla.make_tensor(
                                    tla.recast_ptr(lbs + ((turn + 1) % 2) * 28 * 1024, dtype=tla.Int8), scale_mem
                                ),
                                tla.make_tensor(
                                    tla.recast_ptr(gsb.ptr + next_tile * 28 * 1024, dtype=tla.Int8), scale_mem
                                ),
                            )
                        else:
                            tla.copy(
                                tla.make_tensor(tla.recast_ptr(lbs, dtype=tla.Int8), scale_mem_half),
                                tla.make_tensor(
                                    tla.recast_ptr(gsb.ptr + split_tile * 28 * 1024 + side * 28 * 512, dtype=tla.Int8),
                                    scale_mem_half,
                                ),
                            )
                        tla.set_flag(scale_ready)
                    epoch = turn * 7 + batch_no
                    for j in tla.range_constexpr(4):
                        k = batch_no * 4 + j
                        if tla.const_expr(k == 2):
                            if refresh:
                                tla.wait_flag(tail_ready)
                        if tla.const_expr(full_res and k == cached_k_tiles):
                            if refresh:
                                tla.wait_flag(head_copied)
                                rem = 28 - la_slots
                                tail2_l1 = tla.make_tensor(
                                    la, tla.make_layout_with_tag((tile_rows, rem * 128), dt, tla.arch.zN)
                                )
                                if tla.const_expr(balance_rows):
                                    t2_hi = tla.make_tensor(
                                        gx.ptr + base_row * 3584 + la_slots * 128,
                                        tla.make_layout(
                                            tla.make_shape(upper, rem * 128),
                                            tla.make_stride(3584, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        ),
                                    )
                                    tla.copy(
                                        tla.get_tile(tail2_l1, tla.make_coord(0, 0), tla.make_shape(upper, rem * 128)),
                                        t2_hi,
                                    )
                                    if lower > 0:
                                        t2_lo = tla.make_tensor(
                                            gx.ptr + (base_row + upper) * 3584 + la_slots * 128,
                                            tla.make_layout(
                                                tla.make_shape(lower, rem * 128),
                                                tla.make_stride(3584, 1),
                                                layoutTag=tla.arch.RowMajor,
                                            ),
                                        )
                                        tla.copy(
                                            tla.get_tile(
                                                tail2_l1,
                                                tla.make_coord(vector_rows, 0),
                                                tla.make_shape(lower, rem * 128),
                                            ),
                                            t2_lo,
                                        )
                                else:
                                    tail2_gm = tla.make_tensor(
                                        gx.ptr + base_row * 3584 + la_slots * 128,
                                        tla.make_layout(
                                            tla.make_shape(active, rem * 128),
                                            tla.make_stride(3584, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        ),
                                    )
                                    tla.copy(
                                        tla.tile_view(
                                            tail2_l1, tla.make_shape(active, rem * 128), tla.make_coord(0, 0)
                                        ),
                                        tail2_gm,
                                    )
                                tla.set_flag(tail2_ready)
                        if tla.const_expr(full_res and k == la_slots):
                            if refresh:
                                tla.wait_flag(tail2_ready)
                        if tla.const_expr(not full_res):
                            if tla.const_expr(k == cached_k_tiles):
                                if refresh:
                                    tla.wait_flag(head_copied)
                            if tla.const_expr(j % 2 == 0 and k >= res_end - 2 and k < 26):
                                ahead = k + 2
                                bank = ((ahead - res_end) // 2) % 2
                                if tla.const_expr(bank == 0):
                                    tla.wait_flag(afree0)
                                else:
                                    tla.wait_flag(afree1)
                                stream_dst = tla.make_tensor(
                                    la + (stream_base + bank * 2) * tile_rows * 128,
                                    tla.make_layout_with_tag((tile_rows, 256), dt, tla.arch.zN),
                                )
                                if tla.const_expr(balance_rows):
                                    s_hi = tla.make_tensor(
                                        gx.ptr + base_row * 3584 + ahead * 128,
                                        tla.make_layout(
                                            tla.make_shape(upper, 256),
                                            tla.make_stride(3584, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        ),
                                    )
                                    tla.copy(
                                        tla.get_tile(stream_dst, tla.make_coord(0, 0), tla.make_shape(upper, 256)), s_hi
                                    )
                                    if lower > 0:
                                        s_lo = tla.make_tensor(
                                            gx.ptr + (base_row + upper) * 3584 + ahead * 128,
                                            tla.make_layout(
                                                tla.make_shape(lower, 256),
                                                tla.make_stride(3584, 1),
                                                layoutTag=tla.arch.RowMajor,
                                            ),
                                        )
                                        tla.copy(
                                            tla.get_tile(
                                                stream_dst, tla.make_coord(vector_rows, 0), tla.make_shape(lower, 256)
                                            ),
                                            s_lo,
                                        )
                                else:
                                    stream_src = tla.make_tensor(
                                        gx.ptr + base_row * 3584 + ahead * 128,
                                        tla.make_layout(
                                            tla.make_shape(active, 256),
                                            tla.make_stride(3584, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        ),
                                    )
                                    tla.copy(
                                        tla.tile_view(stream_dst, tla.make_shape(active, 256), tla.make_coord(0, 0)),
                                        stream_src,
                                    )
                                if tla.const_expr(bank == 0):
                                    tla.set_flag(ardy0)
                                else:
                                    tla.set_flag(ardy1)
                            if tla.const_expr(k >= res_end and (k - res_end) % 2 == 0):
                                if tla.const_expr(((k - res_end) // 2) % 2 == 0):
                                    tla.wait_flag(ardy0)
                                else:
                                    tla.wait_flag(ardy1)
                        if tla.const_expr(full_res):
                            apos = k - la_slots if k >= la_slots else k
                        else:
                            apos = (
                                (stream_base + (((k - res_end) // 2) % 2) * 2 + (k - res_end) % 2)
                                if k >= res_end
                                else k
                            )
                        if tla.const_expr(j % 2 == 0):
                            tla.wait_flag(slot0)
                        else:
                            tla.wait_flag(slot1)
                        a_bank = k if k < cached_k_tiles else (cached_k_tiles + j % 2)
                        a = tla.make_tensor(aa + a_bank * tile_rows * 128, ar)
                        if tla.const_expr(k < cached_k_tiles):
                            if refresh:
                                tla.copy(
                                    a,
                                    tla.make_tensor(la + apos * tile_rows * 128, ar),
                                    scale=tla.tile_view(
                                        scale_panel, tla.make_shape(tile_rows, 4), tla.make_coord(0, k)
                                    ),
                                )
                                if tla.const_expr(k == cached_k_tiles - 1):
                                    tla.set_flag(head_copied)
                        else:
                            tla.copy(
                                a,
                                tla.make_tensor(la + apos * tile_rows * 128, ar),
                                scale=tla.tile_view(scale_panel, tla.make_shape(tile_rows, 4), tla.make_coord(0, k)),
                            )
                        if tla.const_expr(not full_res and k >= res_end and (k - res_end) % 2 == 1):
                            if tla.const_expr(((k - res_end) // 2) % 2 == 0):
                                tla.set_flag(afree0)
                            else:
                                tla.set_flag(afree1)
                        if tla.const_expr(j == 0):
                            tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=1)
                        elif tla.const_expr(j == 2):
                            tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=0)
                        l1b_tile = tla.make_tensor(
                            lb + lb_base_off + ((epoch % 2) * 2 + j // 2) * slot_bytes + (j % 2) * 32768, br_full
                        )
                        l1sb_tile = tla.make_tensor(lbs + ((turn % 2) * 28 + k) * 1024, scale_b)
                        if tla.const_expr(split_n):
                            ba = tla.make_tensor(bb + (j % 2) * 32768, br_half)
                            bb_hi = tla.make_tensor(bb + (j % 2) * 32768 + 16384, br_half)
                            tla.copy(
                                ba,
                                tla.tile_view(l1b_tile, tla.make_shape(128, 128), tla.make_coord(0, 0)),
                                scale=tla.tile_view(l1sb_tile, tla.make_shape(4, 128), tla.make_coord(0, 0)),
                            )
                            if tla.const_expr(j % 2 == 0):
                                tla.set_flag(l0_ready_a0)
                            else:
                                tla.set_flag(l0_ready_a1)
                            tla.copy(
                                bb_hi,
                                tla.tile_view(l1b_tile, tla.make_shape(128, 128), tla.make_coord(0, 1)),
                                scale=tla.tile_view(l1sb_tile, tla.make_shape(4, 128), tla.make_coord(0, 1)),
                            )
                        else:
                            b_full = tla.make_tensor(bb + (j % 2) * 32768, br_full)
                            tla.copy(b_full, l1b_tile, scale=l1sb_tile)
                        if tla.const_expr(k == 27):
                            if turn % 2 == 0:
                                tla.set_flag(scale_empty0)
                            else:
                                tla.set_flag(scale_empty1)
                            if turn < 9 and next_tile // 24 != expert:
                                tla.set_flag(input_free)
                        if tla.const_expr(j == 1):
                            tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                        elif tla.const_expr(j == 3):
                            tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                        if tla.const_expr(split_n):
                            if tla.const_expr(j % 2 == 0):
                                tla.set_flag(l0_ready_b0)
                                tla.wait_flag(l0_ready_a0)
                            else:
                                tla.set_flag(l0_ready_b1)
                                tla.wait_flag(l0_ready_a1)
                            if tla.const_expr(k == 0):
                                if turn % 2 == 0:
                                    tla.wait_flag(cfree0a)
                                else:
                                    tla.wait_flag(cfree1a)
                            if tla.const_expr(use_unit_flag):
                                tla.mmad_mx(ca, a, ba, init_c=(k == 0), unit_flag=(3 if k == 27 else 2))
                            else:
                                tla.mmad_mx(ca, a, ba, init_c=(k == 0))
                                if tla.const_expr(k == 27):
                                    tla.set_flag(cr0)
                            if tla.const_expr(j % 2 == 0):
                                tla.wait_flag(l0_ready_b0)
                            else:
                                tla.wait_flag(l0_ready_b1)
                            if tla.const_expr(k == 0):
                                if turn % 2 == 0:
                                    tla.wait_flag(cfree0b)
                                else:
                                    tla.wait_flag(cfree1b)
                            if tla.const_expr(use_unit_flag):
                                tla.mmad_mx(cb, a, bb_hi, init_c=(k == 0), unit_flag=(3 if k == 27 else 2))
                            else:
                                tla.mmad_mx(cb, a, bb_hi, init_c=(k == 0))
                                if tla.const_expr(k == 27):
                                    tla.set_flag(cr1)
                        else:
                            if tla.const_expr(j % 2 == 0):
                                tla.set_flag(l0_ready_a0)
                                tla.wait_flag(l0_ready_a0)
                            else:
                                tla.set_flag(l0_ready_a1)
                                tla.wait_flag(l0_ready_a1)
                            if tla.const_expr(k == 0):
                                if turn % 2 == 0:
                                    tla.wait_flag(cfree0a)
                                else:
                                    tla.wait_flag(cfree1a)
                            tla.mmad_mx(c_full, a, b_full, init_c=(k == 0))
                            if tla.const_expr(k == 27):
                                tla.set_flag(cr0)
                        if tla.const_expr(j % 2 == 0):
                            tla.set_flag(slot0)
                        else:
                            tla.set_flag(slot1)
                prefetched = True
                if turn >= 2:
                    tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
                if tla.const_expr(split_n):
                    dst_layout = tla.make_layout(
                        tla.make_shape(vector_rows, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                    )
                    act_dst = tla.make_tensor(scratch + ((turn % 2) * 2 + 0) * vector_rows * 128, dst_layout)
                    gate_dst = tla.make_tensor(scratch + ((turn % 2) * 2 + 1) * vector_rows * 128, dst_layout)
                    if tla.const_expr(not use_unit_flag):
                        tla.wait_flag(cr0)
                    tla.copy(
                        act_dst,
                        tla.get_tile(ca, tla.make_coord(0, 0), tla.make_shape(vector_rows, 128)),
                        tla.params.CopyL0C2DstParams(
                            l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=(3 if use_unit_flag else 0)
                        ),
                    )
                    tla.copy(
                        act_dst,
                        tla.get_tile(ca, tla.make_coord(tile_rows - vector_rows, 0), tla.make_shape(vector_rows, 128)),
                        tla.params.CopyL0C2DstParams(
                            l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=(3 if use_unit_flag else 0)
                        ),
                    )
                    if turn % 2 == 0:
                        tla.set_flag(cfree0a)
                    else:
                        tla.set_flag(cfree1a)
                    if tla.const_expr(not use_unit_flag):
                        tla.wait_flag(cr1)
                    tla.copy(
                        gate_dst,
                        tla.get_tile(cb, tla.make_coord(0, 0), tla.make_shape(vector_rows, 128)),
                        tla.params.CopyL0C2DstParams(
                            l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0, unit_flag=(3 if use_unit_flag else 0)
                        ),
                    )
                    tla.copy(
                        gate_dst,
                        tla.get_tile(cb, tla.make_coord(tile_rows - vector_rows, 0), tla.make_shape(vector_rows, 128)),
                        tla.params.CopyL0C2DstParams(
                            l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1, unit_flag=(3 if use_unit_flag else 0)
                        ),
                    )
                    if turn % 2 == 0:
                        tla.set_flag(cfree0b)
                    else:
                        tla.set_flag(cfree1b)
                else:
                    split_dst = tla.make_tensor(
                        scratch + (turn % 2) * vector_rows * 256,
                        tla.make_layout(
                            tla.make_shape(vector_rows, 256), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor
                        ),
                    )
                    tla.wait_flag(cr0)
                    tla.copy(
                        split_dst,
                        tla.get_tile(c_full, tla.make_coord(0, 0), tla.make_shape(vector_rows, 256)),
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0),
                    )
                    tla.copy(
                        split_dst,
                        tla.get_tile(
                            c_full, tla.make_coord(tile_rows - vector_rows, 0), tla.make_shape(vector_rows, 256)
                        ),
                        tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1),
                    )
                    if turn % 2 == 0:
                        tla.set_flag(cfree0a)
                    else:
                        tla.set_flag(cfree1a)
                tla.cross_core_set_flag(result, tla.pipes.FIX)
            # === turn == 10: half N128 tile ===
            ca_half = tla.make_tensor(cc, c_layout_half)
            expert_s = split_tile // 24
            base_row_s = first_row + wave * tile_rows
            active_s = count0 - wave * tile_rows
            if expert_s != first_group:
                base_row_s = first_row + count0 + wave * tile_rows
                active_s = count1 - wave * tile_rows
            active_s = min(active_s, tile_rows)
            if active_s <= 0:
                active_s = 1
                base_row_s = 0
            tla.wait_flag(scale_ready)
            for batch_h in tla.range_constexpr(7):
                epoch_h = 70 + batch_h
                for j_h in tla.range_constexpr(4):
                    k_h = batch_h * 4 + j_h
                    if tla.const_expr(not full_res):
                        if tla.const_expr(j_h % 2 == 0 and k_h >= res_end - 2 and k_h < 26):
                            ahead_h = k_h + 2
                            bank_h = ((ahead_h - res_end) // 2) % 2
                            if tla.const_expr(bank_h == 0):
                                tla.wait_flag(afree0)
                            else:
                                tla.wait_flag(afree1)
                            stream_dst_h = tla.make_tensor(
                                la + (stream_base + bank_h * 2) * tile_rows * 128,
                                tla.make_layout_with_tag((tile_rows, 256), dt, tla.arch.zN),
                            )
                            if tla.const_expr(balance_rows):
                                up_s = (active_s + 1) // 2
                                lo_s = active_s - up_s
                                sh_hi = tla.make_tensor(
                                    gx.ptr + base_row_s * 3584 + ahead_h * 128,
                                    tla.make_layout(
                                        tla.make_shape(up_s, 256),
                                        tla.make_stride(3584, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                tla.copy(
                                    tla.get_tile(stream_dst_h, tla.make_coord(0, 0), tla.make_shape(up_s, 256)), sh_hi
                                )
                                if lo_s > 0:
                                    sh_lo = tla.make_tensor(
                                        gx.ptr + (base_row_s + up_s) * 3584 + ahead_h * 128,
                                        tla.make_layout(
                                            tla.make_shape(lo_s, 256),
                                            tla.make_stride(3584, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        ),
                                    )
                                    tla.copy(
                                        tla.get_tile(
                                            stream_dst_h, tla.make_coord(vector_rows, 0), tla.make_shape(lo_s, 256)
                                        ),
                                        sh_lo,
                                    )
                            else:
                                stream_src_h = tla.make_tensor(
                                    gx.ptr + base_row_s * 3584 + ahead_h * 128,
                                    tla.make_layout(
                                        tla.make_shape(active_s, 256),
                                        tla.make_stride(3584, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                tla.copy(
                                    tla.tile_view(stream_dst_h, tla.make_shape(active_s, 256), tla.make_coord(0, 0)),
                                    stream_src_h,
                                )
                            if tla.const_expr(bank_h == 0):
                                tla.set_flag(ardy0)
                            else:
                                tla.set_flag(ardy1)
                        if tla.const_expr(k_h >= res_end and (k_h - res_end) % 2 == 0):
                            if tla.const_expr(((k_h - res_end) // 2) % 2 == 0):
                                tla.wait_flag(ardy0)
                            else:
                                tla.wait_flag(ardy1)
                    if tla.const_expr(full_res):
                        apos_h = k_h - la_slots if k_h >= la_slots else k_h
                    else:
                        apos_h = (
                            (stream_base + (((k_h - res_end) // 2) % 2) * 2 + (k_h - res_end) % 2)
                            if k_h >= res_end
                            else k_h
                        )
                    if tla.const_expr(j_h % 2 == 0):
                        tla.wait_flag(slot0)
                    else:
                        tla.wait_flag(slot1)
                    a_bank_h = k_h if k_h < cached_k_tiles else (cached_k_tiles + j_h % 2)
                    a_h = tla.make_tensor(aa + a_bank_h * tile_rows * 128, ar)
                    if tla.const_expr(k_h < cached_k_tiles):
                        if prev < 0:
                            tla.copy(
                                a_h,
                                tla.make_tensor(la, ar),
                                scale=tla.tile_view(scale_panel, tla.make_shape(tile_rows, 4), tla.make_coord(0, k_h)),
                            )
                    else:
                        tla.copy(
                            a_h,
                            tla.make_tensor(la + apos_h * tile_rows * 128, ar),
                            scale=tla.tile_view(scale_panel, tla.make_shape(tile_rows, 4), tla.make_coord(0, k_h)),
                        )
                    if tla.const_expr(not full_res and k_h >= res_end and (k_h - res_end) % 2 == 1):
                        if tla.const_expr(((k_h - res_end) // 2) % 2 == 0):
                            tla.set_flag(afree0)
                        else:
                            tla.set_flag(afree1)
                    if tla.const_expr(j_h == 0):
                        tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=1)
                    elif tla.const_expr(j_h == 2):
                        tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=0)
                    l1b_half = tla.make_tensor(
                        lb + lb_base_off + ((epoch_h % 2) * 2 + j_h // 2) * slot_bytes + (j_h % 2) * 16384, br_half
                    )
                    l1sb_half = tla.make_tensor(lbs + k_h * 512, scale_b_half)
                    ba_h = tla.make_tensor(bb + (j_h % 2) * 32768, br_half)
                    tla.copy(ba_h, l1b_half, scale=l1sb_half)
                    if tla.const_expr(k_h == 27):
                        tla.set_flag(scale_empty0)
                        tla.set_flag(input_free)
                    if tla.const_expr(j_h == 1):
                        tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                    elif tla.const_expr(j_h == 3):
                        tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                    if tla.const_expr(j_h % 2 == 0):
                        tla.set_flag(l0_ready_a0)
                        tla.wait_flag(l0_ready_a0)
                    else:
                        tla.set_flag(l0_ready_a1)
                        tla.wait_flag(l0_ready_a1)
                    if tla.const_expr(k_h == 0):
                        tla.wait_flag(cfree0a)
                    tla.mmad_mx(ca_half, a_h, ba_h, init_c=(k_h == 0))
                    if tla.const_expr(k_h == 27):
                        tla.set_flag(cr0)
                    if tla.const_expr(j_h % 2 == 0):
                        tla.set_flag(slot0)
                    else:
                        tla.set_flag(slot1)
            tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
            half_dst = tla.make_tensor(
                scratch,
                tla.make_layout(tla.make_shape(vector_rows, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor),
            )
            tla.wait_flag(cr0)
            tla.copy(
                half_dst,
                tla.get_tile(ca_half, tla.make_coord(0, 0), tla.make_shape(vector_rows, 128)),
                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0),
            )
            tla.copy(
                half_dst,
                tla.get_tile(ca_half, tla.make_coord(tile_rows - vector_rows, 0), tla.make_shape(vector_rows, 128)),
                tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1),
            )
            tla.set_flag(cfree0a)
            tla.cross_core_set_flag(result, tla.pipes.FIX)
            tla.wait_flag(cfree0a)
            tla.wait_flag(cfree0b)
            tla.wait_flag(cfree1a)
            tla.wait_flag(cfree1b)
            tla.wait_flag(slot0)
            tla.wait_flag(slot1)
            tla.wait_flag(afree0)
            tla.wait_flag(afree1)
            tla.wait_flag(scale_empty0)
            tla.wait_flag(scale_empty1)
            tla.wait_flag(input_free)
            tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
            tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
    with tla.vector():
        tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
        beta = 4.0
        linear_beta = 25.0
        clamp_value = 448.0
        out_dtype = tla.Float8E4M3FN
        y = tla.allocate(out_rows_ub * 32, tla.Int32, tla.AddressSpace.ub, 256)
        sy = tla.allocate(out_rows_ub * 8, tla.Int32, tla.AddressSpace.ub, 256)
        pk = tla.allocate(2 * 32768, tla.Int8, tla.AddressSpace.ub, 256)
        ex = tla.allocate(4 * 32768, tla.Int8, tla.AddressSpace.ub, 256)
        pk_layout = tla.make_layout(tla.make_shape(32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        pk_layout_half = tla.make_layout(tla.make_shape(16384), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        vector_layout = tla.make_layout(tla.make_shape(2 * 32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        vector_layout_half = tla.make_layout(tla.make_shape(32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        transport = tla.make_layout_with_tag((4 * 128, 128), dt, tla.arch.zN)
        transport_half = tla.make_layout_with_tag((2 * 128, 128), dt, tla.arch.zN)
        loaded0 = tla.flag("loaded0", tla.pipes.MTE2, tla.pipes.VECTOR)
        loaded1 = tla.flag("loaded1", tla.pipes.MTE2, tla.pipes.VECTOR)
        empty0 = tla.flag("empty0", tla.pipes.VECTOR, tla.pipes.MTE2)
        empty1 = tla.flag("empty1", tla.pipes.VECTOR, tla.pipes.MTE2)
        mapped = tla.flag("mapped", tla.pipes.VECTOR, tla.pipes.MTE3)
        empty_out0 = tla.flag("empty_out0", tla.pipes.MTE3, tla.pipes.VECTOR)
        empty_out1 = tla.flag("empty_out1", tla.pipes.MTE3, tla.pipes.VECTOR)
        wr = tla.flag("write", tla.pipes.VECTOR, tla.pipes.MTE3)
        done = tla.flag("done", tla.pipes.MTE3, tla.pipes.VECTOR)
        rp = tla.allocate(256, tla.Float32, tla.AddressSpace.ub, 256)
        inverse_lut = tla.make_tensor(
            rp, tla.make_layout(tla.make_shape(256), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        )
        # Zero-stall startup: issue first weight block MTE2 BEFORE inverse_lut & route!
        sub_id = tla.arch.sub_block_idx()
        inv_sub = 1 - sub_id
        src_p0 = gw.ptr + ((first_tile * 7 + 0) * 2 + inv_sub) * 32768
        tla.copy(
            tla.make_tensor(pk, pk_layout),
            tla.make_tensor(src_p0, pk_layout),
            cache_policy=tla.params.CachePolicy.DISABLE,
        )
        tla.set_flag(loaded0)
        with tla.vec.func(mode="simd"):
            lane = tla.arange(0, dtype=tla.Int32)
            for j in tla.range_constexpr(4):
                exponent = tla.add(lane, 64 * j)
                bounded = tla.max(exponent, tla.full(8, tla.Int32))
                bits = tla.shift_left(tla.sub(tla.full(262, tla.Int32), bounded), 23)
                bits = tla.where(tla.cmp(exponent, 0, "eq"), tla.full(0, tla.Int32), bits)
                bits = tla.where(tla.cmp(exponent, 255, "eq"), tla.full(0x7F810000, tla.Int32), bits)
                tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(j)).store(bits.bitcast(tla.Float32))
        lo_tile = pair * 21 if side == 0 else split_tile
        hi_tile = split_tile if side == 0 else pair * 21 + 20
        first_group = lo_tile // 24
        last_group = hi_tile // 24
        first_row = 0
        if tla.const_expr(cumulative):
            if first_group > 0:
                first_row = route[first_group - 1].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32) - first_row
            count1 = route[last_group].to(tla.Int32) - (first_row + count0)
        else:
            for group in tla.range(first_group):
                first_row = first_row + route[group].to(tla.Int32)
            count0 = route[first_group].to(tla.Int32)
            count1 = route[last_group].to(tla.Int32)
        maximum = count0
        if last_group != first_group and count1 > maximum:
            maximum = count1
        num_waves = (maximum + tile_rows - 1) // tile_rows
        if num_waves == 0:
            tla.wait_flag(loaded0)
        for wave in tla.range(num_waves):
            tla.set_flag(empty_out0)
            tla.set_flag(empty_out1)
            tla.set_flag(done)
            if wave == 0:
                tla.set_flag(empty1)
            else:
                tla.copy(
                    tla.make_tensor(pk, pk_layout),
                    tla.make_tensor(src_p0, pk_layout),
                    cache_policy=tla.params.CachePolicy.DISABLE,
                )
                tla.set_flag(loaded0)
                tla.set_flag(empty1)
            act0_raw = min(count0 - wave * tile_rows, tile_rows)
            act1_raw = min(count1 - wave * tile_rows, tile_rows)
            base0_w = first_row + wave * tile_rows
            base1_w = first_row + count0 + wave * tile_rows
            ioff0 = 0
            ioff1 = 0
            tot0 = 0
            tot1 = 0
            if tla.const_expr(balance_rows):
                sp0 = (act0_raw + 1) // 2
                sp1 = (act1_raw + 1) // 2
                if sub_id == 1:
                    tot0 = max(act0_raw - sp0, 0)
                    base0_w = base0_w + sp0
                    tot1 = max(act1_raw - sp1, 0)
                    base1_w = base1_w + sp1
                else:
                    tot0 = max(sp0, 0)
                    tot1 = max(sp1, 0)
            else:
                first_in_sec = tile_rows - vector_rows
                sp0 = min(max((act0_raw + 1) // 2, first_in_sec), vector_rows)
                sp1 = min(max((act1_raw + 1) // 2, first_in_sec), vector_rows)
                if sub_id == 1:
                    ioff0 = sp0 - first_in_sec
                    tot0 = max(act0_raw - sp0, 0)
                    base0_w = base0_w + sp0
                    ioff1 = sp1 - first_in_sec
                    tot1 = max(act1_raw - sp1, 0)
                    base1_w = base1_w + sp1
                else:
                    tot0 = max(min(act0_raw, sp0), 0)
                    tot1 = max(min(act1_raw, sp1), 0)
            ld_t = 0
            ld_b = 1
            ep_turn = 0
            ep_part = 0
            ep_cnt = 0
            finished_turns = 0
            for epoch in tla.range(77):
                ld_step = epoch + 1
                if ld_step < 77:
                    ld_slot = ld_step % 2
                    if ld_slot == 0:
                        tla.wait_flag(empty0)
                    else:
                        tla.wait_flag(empty1)
                    if ld_step < 70:
                        tile_w = (pair * 21 + ld_t) if side == 0 else (pair * 21 + 20 - ld_t)
                        src_ptr = gw.ptr + ((tile_w * 7 + ld_b) * 2 + inv_sub) * 32768
                        tla.copy(
                            tla.make_tensor(pk + ld_slot * 32768, pk_layout),
                            tla.make_tensor(src_ptr, pk_layout),
                            cache_policy=tla.params.CachePolicy.DISABLE,
                        )
                    else:
                        b_half = ld_step - 70
                        src_ptr = gw.ptr + split_tile * 28 * 16384 + (side * 14 + b_half * 2 + inv_sub) * 16384
                        tla.copy(
                            tla.make_tensor(pk + ld_slot * 32768, pk_layout_half),
                            tla.make_tensor(src_ptr, pk_layout_half),
                            cache_policy=tla.params.CachePolicy.DISABLE,
                        )
                    if ld_slot == 0:
                        tla.set_flag(loaded0)
                    else:
                        tla.set_flag(loaded1)
                    ld_b = ld_b + 1
                    if ld_b == 7:
                        ld_b = 0
                        ld_t = ld_t + 1
                ofs = epoch % 2
                if ofs == 0:
                    tla.wait_flag(loaded0)
                    tla.wait_flag(empty_out0)
                else:
                    tla.wait_flag(loaded1)
                    tla.wait_flag(empty_out1)
                if epoch < 70:
                    compressed = tla.make_tensor(pk + ofs * 32768, pk_layout)
                    expanded = tla.make_tensor(ex + ofs * 65536, vector_layout)
                    with tla.vec.func(mode="simd"):
                        for group in tla.range(64):
                            sv0 = tla.tile_view(compressed, tla.make_shape(256), tla.make_coord(group * 2 + 0)).load()
                            sv1 = tla.tile_view(compressed, tla.make_shape(256), tla.make_coord(group * 2 + 1)).load()
                            low0 = tla.bitwise_and(sv0, tla.full(-100, tla.Int8))
                            low1 = tla.bitwise_and(sv1, tla.full(-100, tla.Int8))
                            high0 = tla.bitwise_or(
                                tla.shift_left(tla.bitwise_and(sv0, tla.full(35, tla.Int8)), 2),
                                tla.shift_right(tla.bitwise_and(sv0, tla.full(64, tla.Int8)), 2),
                            )
                            high1 = tla.bitwise_or(
                                tla.shift_left(tla.bitwise_and(sv1, tla.full(35, tla.Int8)), 2),
                                tla.shift_right(tla.bitwise_and(sv1, tla.full(64, tla.Int8)), 2),
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2)).store(
                                low0
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2)).store(
                                low1
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2 + 1)).store(
                                high0
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2 + 1)).store(
                                high1
                            )
                else:
                    compressed = tla.make_tensor(pk + ofs * 32768, pk_layout_half)
                    expanded = tla.make_tensor(ex + ofs * 65536, vector_layout_half)
                    with tla.vec.func(mode="simd"):
                        for group in tla.range(32):
                            sv0 = tla.tile_view(compressed, tla.make_shape(256), tla.make_coord(group * 2 + 0)).load()
                            sv1 = tla.tile_view(compressed, tla.make_shape(256), tla.make_coord(group * 2 + 1)).load()
                            low0 = tla.bitwise_and(sv0, tla.full(-100, tla.Int8))
                            low1 = tla.bitwise_and(sv1, tla.full(-100, tla.Int8))
                            high0 = tla.bitwise_or(
                                tla.shift_left(tla.bitwise_and(sv0, tla.full(35, tla.Int8)), 2),
                                tla.shift_right(tla.bitwise_and(sv0, tla.full(64, tla.Int8)), 2),
                            )
                            high1 = tla.bitwise_or(
                                tla.shift_left(tla.bitwise_and(sv1, tla.full(35, tla.Int8)), 2),
                                tla.shift_right(tla.bitwise_and(sv1, tla.full(64, tla.Int8)), 2),
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2)).store(
                                low0
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2)).store(
                                low1
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 0) * 2 + 1)).store(
                                high0
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord((group * 2 + 1) * 2 + 1)).store(
                                high1
                            )
                if ofs == 0:
                    tla.set_flag(empty0)
                else:
                    tla.set_flag(empty1)
                tla.set_flag(mapped)
                tla.wait_flag(mapped)
                if epoch >= 2:
                    if sub_id == 0:
                        tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                    else:
                        tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
                destination = lb + lb_base_off + (ofs * 2 + inv_sub) * slot_bytes
                if epoch < 70:
                    tla.copy(
                        tla.make_tensor(destination, transport),
                        tla.make_tensor(tla.recast_ptr(ex + ofs * 65536, dtype=dt), transport),
                    )
                else:
                    tla.copy(
                        tla.make_tensor(destination, transport_half),
                        tla.make_tensor(tla.recast_ptr(ex + ofs * 65536, dtype=dt), transport_half),
                    )
                if ofs == 0:
                    tla.set_flag(empty_out0)
                else:
                    tla.set_flag(empty_out1)
                if sub_id == 0:
                    tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=0)
                else:
                    tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=1)
                # Staggered epilogue (slice_stride=2 -> ep_cnt in {0,2,4,6}; slice_stride=1 -> {0,1,2,3})
                if epoch >= epilogue_start and ep_turn < 10:
                    do_ep = False
                    if tla.const_expr(slice_stride == 2):
                        if ep_cnt == 0 or ep_cnt == 2 or ep_cnt == 4 or ep_cnt == 6:
                            do_ep = True
                    else:
                        if ep_cnt < 4:
                            do_ep = True
                    if do_ep:
                        tile_e = (pair * 21 + ep_turn) if side == 0 else (pair * 21 + 20 - ep_turn)
                        if ep_part == 0:
                            tla.cross_core_wait_flag(result, tla.pipes.VECTOR)
                            tla.wait_flag(done)
                        elif tla.const_expr(two_half_flush):
                            if ep_part == 2:
                                tla.wait_flag(done)
                        base_e = base0_w
                        tot_e = tot0
                        ioff_e = ioff0
                        if tile_e // 24 != first_group:
                            base_e = base1_w
                            tot_e = tot1
                            ioff_e = ioff1
                        mid_e = tot_e * 2 // 4
                        row_offset = tot_e * ep_part // 4
                        active_e = tot_e * (ep_part + 1) // 4 - row_offset
                        ub_off = row_offset
                        if tla.const_expr(two_half_flush):
                            if ep_part >= 2:
                                ub_off = row_offset - mid_e
                        if active_e > 0:
                            row_y = tla.make_layout(
                                tla.make_shape(out_rows_ub, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                            )
                            row_s = tla.make_layout(
                                tla.make_shape(out_rows_ub, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                            )
                            ub_y_f8 = tla.make_tensor(tla.recast_ptr(y + ub_off * 32, dtype=out_dtype), row_y)
                            ub_sy_half = tla.make_tensor(sy + ub_off * 8, row_s)
                            row_c = tla.make_layout(
                                tla.make_shape(vector_rows, 128),
                                tla.make_stride(128, 1),
                                layoutTag=tla.arch.RowMajor,
                            )
                            ub_act_half = tla.make_tensor(
                                scratch + ((ep_turn % 2) * 2 + 0) * vector_rows * 128 + (ioff_e + row_offset) * 128,
                                row_c,
                            )
                            ub_gate_half = tla.make_tensor(
                                scratch + ((ep_turn % 2) * 2 + 1) * vector_rows * 128 + (ioff_e + row_offset) * 128,
                                row_c,
                            )
                            with tla.vec.func(mode="simd"):
                                m_src = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                                high_mask = tla.cmp(tla.arange(0, dtype=tla.Int32), 32, "ge")
                                m_lo = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
                                v7F80 = tla.full(32640, tla.Int32)
                                v_zero = tla.full(0, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo)
                                cast_f8 = tla.params.CastParams(
                                    reg_slot=tla.params.RegSlot.ZERO,
                                    sat_mode=tla.params.SatMode.SAT,
                                    round_mode=tla.params.RoundMode.CAST_RINT,
                                )
                                for r in tla.range(active_e):
                                    scale_word = v_zero
                                    for chunk in tla.range_constexpr(2):
                                        col = chunk * 64
                                        a_reg = tla.get_tile(
                                            ub_act_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                        ).load(
                                            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                                        )
                                        g_reg = tla.get_tile(
                                            ub_gate_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                        ).load(
                                            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                                        )
                                        widen = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
                                        gate = tla.mul(a_reg.to(tla.Float32, widen), 64.0, mask=m_src)
                                        up = tla.mul(g_reg.to(tla.Float32, widen), 64.0, mask=m_src)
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
                                        upper_c = tla.full(clamp_value, tla.Float32)
                                        lower_c = tla.full(-clamp_value, tla.Float32)
                                        scaled = tla.where(tla.cmp(scaled, upper_c, "gt"), upper_c, scaled)
                                        scaled = tla.where(tla.cmp(scaled, lower_c, "lt"), lower_c, scaled)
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
                        if tla.const_expr(two_half_flush):
                            if ep_part == 1:
                                if mid_e > 0:
                                    tla.set_flag(wr)
                                    tla.wait_flag(wr)
                                    out_y = tla.make_tensor(
                                        gm_y.ptr + base_e * 768 + (tile_e % 24) * 32,
                                        tla.make_layout(
                                            tla.make_shape(mid_e, 32),
                                            tla.make_stride(768, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        ),
                                    )
                                    src_y = tla.make_tensor(
                                        y,
                                        tla.make_layout(
                                            tla.make_shape(mid_e, 32),
                                            tla.make_stride(32, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        ),
                                    )
                                    out_s = tla.make_tensor(
                                        gm_sy.ptr + base_e * 24 + tile_e % 24,
                                        tla.make_layout(
                                            tla.make_shape(mid_e, 1),
                                            tla.make_stride(24, 1),
                                            layoutTag=tla.arch.RowMajor,
                                        ),
                                    )
                                    src_s = tla.make_tensor(
                                        sy,
                                        tla.make_layout(
                                            tla.make_shape(mid_e, 1), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                                        ),
                                    )
                                    tla.copy(out_y, src_y)
                                    tla.copy(out_s, src_s)
                                tla.set_flag(done)
                        if ep_part == 3:
                            flush_base = (base_e + mid_e) if two_half_flush else base_e
                            flush_rows = (tot_e - mid_e) if two_half_flush else tot_e
                            if flush_rows > 0:
                                tla.set_flag(wr)
                                tla.wait_flag(wr)
                                out_y = tla.make_tensor(
                                    gm_y.ptr + flush_base * 768 + (tile_e % 24) * 32,
                                    tla.make_layout(
                                        tla.make_shape(flush_rows, 32),
                                        tla.make_stride(768, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                src_y = tla.make_tensor(
                                    y,
                                    tla.make_layout(
                                        tla.make_shape(flush_rows, 32),
                                        tla.make_stride(32, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                out_s = tla.make_tensor(
                                    gm_sy.ptr + flush_base * 24 + tile_e % 24,
                                    tla.make_layout(
                                        tla.make_shape(flush_rows, 1),
                                        tla.make_stride(24, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                src_s = tla.make_tensor(
                                    sy,
                                    tla.make_layout(
                                        tla.make_shape(flush_rows, 1),
                                        tla.make_stride(8, 1),
                                        layoutTag=tla.arch.RowMajor,
                                    ),
                                )
                                tla.copy(out_y, src_y)
                                tla.copy(out_s, src_s)
                            tla.set_flag(done)
                            tla.cross_core_set_flag(result_free, tla.pipes.VECTOR)
                            ep_part = 0
                            finished_turns = finished_turns + 1
                        else:
                            ep_part = ep_part + 1
                    ep_cnt = ep_cnt + 1
                    if ep_cnt == 7:
                        ep_cnt = 0
                        ep_turn = ep_turn + 1
            # === Zero-idle tail drain (handles both single-flush and two_half_flush!) ===
            for rem_turn in tla.range(finished_turns, 10):
                tile_r = (pair * 21 + rem_turn) if side == 0 else (pair * 21 + 20 - rem_turn)
                if ep_part == 0:
                    tla.cross_core_wait_flag(result, tla.pipes.VECTOR)
                base_r = base0_w
                tot_r = tot0
                ioff_r = ioff0
                if tile_r // 24 != first_group:
                    base_r = base1_w
                    tot_r = tot1
                    ioff_r = ioff1
                mid_r = tot_r * 2 // 4
                for half_r in tla.range_constexpr(2 if two_half_flush else 1):
                    need_half = True
                    if tla.const_expr(two_half_flush):
                        if half_r == 0 and ep_part >= 2:
                            need_half = False
                    if need_half:
                        start_r = 0
                        end_r = tot_r
                        ub_start_r = 0
                        flush_base_r = base_r
                        flush_rows_r = tot_r
                        if tla.const_expr(two_half_flush):
                            if half_r == 0:
                                start_r = tot_r * ep_part // 4
                                end_r = mid_r
                                ub_start_r = start_r
                                flush_base_r = base_r
                                flush_rows_r = mid_r
                            else:
                                start_r = tot_r * ep_part // 4 if ep_part >= 2 else mid_r
                                end_r = tot_r
                                ub_start_r = start_r - mid_r
                                flush_base_r = base_r + mid_r
                                flush_rows_r = tot_r - mid_r
                        else:
                            start_r = tot_r * ep_part // 4
                            ub_start_r = start_r
                        if ep_part == 0 or (two_half_flush and half_r == 1 and ep_part <= 2):
                            tla.wait_flag(done)
                        act_r = end_r - start_r
                        if act_r > 0:
                            row_y_r = tla.make_layout(
                                tla.make_shape(out_rows_ub, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                            )
                            row_s_r = tla.make_layout(
                                tla.make_shape(out_rows_ub, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                            )
                            ub_y_r = tla.make_tensor(tla.recast_ptr(y + ub_start_r * 32, dtype=out_dtype), row_y_r)
                            ub_sy_r = tla.make_tensor(sy + ub_start_r * 8, row_s_r)
                            row_c_r = tla.make_layout(
                                tla.make_shape(vector_rows, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                            )
                            ub_act_r = tla.make_tensor(
                                scratch + ((rem_turn % 2) * 2 + 0) * vector_rows * 128 + (ioff_r + start_r) * 128,
                                row_c_r,
                            )
                            ub_gate_r = tla.make_tensor(
                                scratch + ((rem_turn % 2) * 2 + 1) * vector_rows * 128 + (ioff_r + start_r) * 128,
                                row_c_r,
                            )
                            with tla.vec.func(mode="simd"):
                                m_src_r = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                                high_mask_r = tla.cmp(tla.arange(0, dtype=tla.Int32), 32, "ge")
                                m_lo_r = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
                                v7F80_r = tla.full(32640, tla.Int32)
                                v_zero_r = tla.full(0, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo_r)
                                cast_f8_r = tla.params.CastParams(
                                    reg_slot=tla.params.RegSlot.ZERO,
                                    sat_mode=tla.params.SatMode.SAT,
                                    round_mode=tla.params.RoundMode.CAST_RINT,
                                )
                                for r_r in tla.range(act_r):
                                    scale_word_r = v_zero_r
                                    for chunk_r in tla.range_constexpr(2):
                                        col_r = chunk_r * 64
                                        a_reg_r = tla.get_tile(
                                            ub_act_r, tla.make_coord(r_r, col_r), tla.make_shape(1, 64)
                                        ).load(
                                            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                                        )
                                        g_reg_r = tla.get_tile(
                                            ub_gate_r, tla.make_coord(r_r, col_r), tla.make_shape(1, 64)
                                        ).load(
                                            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                                        )
                                        widen_r = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
                                        gate_r = tla.mul(a_reg_r.to(tla.Float32, widen_r), 64.0, mask=m_src_r)
                                        up_r = tla.mul(g_reg_r.to(tla.Float32, widen_r), 64.0, mask=m_src_r)
                                        one_r = tla.full(1.0, tla.Float32)
                                        abs_gate_r = tla.abs(gate_r)
                                        gate_exp_r = tla.exp(tla.mul(abs_gate_r, -2.0 / beta))
                                        sig_exp_r = tla.exp(tla.neg(abs_gate_r))
                                        gate_num_r = tla.sub(one_r, gate_exp_r)
                                        gate_num_r = tla.where(
                                            tla.cmp(gate_r, 0.0, "ge"),
                                            gate_num_r,
                                            tla.neg(tla.mul(gate_num_r, sig_exp_r)),
                                        )
                                        gate_den_r = tla.mul(tla.add(gate_exp_r, 1.0), tla.add(sig_exp_r, 1.0))
                                        up_exp_r = tla.exp(tla.mul(tla.abs(up_r), -2.0 / linear_beta))
                                        up_num_r = tla.sub(one_r, up_exp_r)
                                        up_num_r = tla.where(tla.cmp(up_r, 0.0, "ge"), up_num_r, tla.neg(up_num_r))
                                        numerator_r = tla.mul(tla.mul(gate_num_r, up_num_r), beta * linear_beta)
                                        denominator_r = tla.mul(gate_den_r, tla.add(up_exp_r, 1.0))
                                        s_val_r = tla.div(numerator_r, denominator_r)
                                        s_bf_r = s_val_r.to(
                                            tla.BFloat16,
                                            tla.params.CastParams(
                                                reg_slot=tla.params.RegSlot.ZERO,
                                                sat_mode=tla.params.SatMode.NOSAT,
                                                round_mode=tla.params.RoundMode.CAST_RINT,
                                            ),
                                        ).to(tla.Float32, tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO))
                                        s_bf16_r = tla.shift_right(s_bf_r.bitcast(tla.Int32), 16)
                                        exp_bits_r = tla.bitwise_and(s_bf16_r, v7F80_r)
                                        max_lo_r = exp_bits_r.reduce(tla.ReductionOp.MAX, mask=m_lo_r)
                                        max_hi_r = exp_bits_r.reduce(tla.ReductionOp.MAX, mask=high_mask_r)
                                        lo_exp_r = tla.shift_right(max_lo_r, 7)
                                        hi_exp_r = tla.shift_right(max_hi_r, 7)
                                        lo_byte_r = tla.max(tla.sub(lo_exp_r, 8), v_zero_r)
                                        hi_byte_r = tla.max(tla.sub(hi_exp_r, 8), v_zero_r)
                                        byte_lo_r = tla.add(
                                            lo_byte_r, tla.shift_left(tla.shift_right(tla.add(lo_exp_r, 1), 8), 3)
                                        )
                                        byte_hi_r = tla.add(
                                            hi_byte_r, tla.shift_left(tla.shift_right(tla.add(hi_exp_r, 1), 8), 3)
                                        )
                                        index_r = tla.where(
                                            m_lo_r, tla.full(lo_exp_r, tla.Int32), tla.full(hi_exp_r, tla.Int32)
                                        )
                                        inv_r = tla.gather(
                                            tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(0)),
                                            index_r,
                                            mask=m_src_r,
                                        )
                                        scaled_r = tla.mul(s_bf_r, inv_r, mask=m_src_r)
                                        upper_c_r = tla.full(clamp_value, tla.Float32)
                                        lower_c_r = tla.full(-clamp_value, tla.Float32)
                                        scaled_r = tla.where(tla.cmp(scaled_r, upper_c_r, "gt"), upper_c_r, scaled_r)
                                        scaled_r = tla.where(tla.cmp(scaled_r, lower_c_r, "lt"), lower_c_r, scaled_r)
                                        y_chunk_r = tla.get_tile(
                                            ub_y_r, tla.make_coord(r_r, col_r), tla.make_shape(1, 64)
                                        )
                                        y_chunk_r.store(
                                            scaled_r.to(out_dtype, cast_f8_r, mask=m_src_r),
                                            tla.params.NormalStoreParams(
                                                store_dist=tla.params.StoreDist.DIST_PACK4_B32
                                            ),
                                        )
                                        word16_r = tla.bitwise_or(byte_lo_r, tla.shift_left(byte_hi_r, 8))
                                        scale_word_r = tla.bitwise_or(
                                            scale_word_r, tla.shift_left(word16_r, chunk_r * 16)
                                        )
                                    sy_cell_r = tla.get_tile(ub_sy_r, tla.make_coord(r_r, 0), tla.make_shape(1, 1))
                                    sy_cell_r.store(scale_word_r)
                        if flush_rows_r > 0:
                            tla.set_flag(wr)
                            tla.wait_flag(wr)
                            out_y_r = tla.make_tensor(
                                gm_y.ptr + flush_base_r * 768 + (tile_r % 24) * 32,
                                tla.make_layout(
                                    tla.make_shape(flush_rows_r, 32),
                                    tla.make_stride(768, 1),
                                    layoutTag=tla.arch.RowMajor,
                                ),
                            )
                            src_y_r = tla.make_tensor(
                                y,
                                tla.make_layout(
                                    tla.make_shape(flush_rows_r, 32),
                                    tla.make_stride(32, 1),
                                    layoutTag=tla.arch.RowMajor,
                                ),
                            )
                            out_s_r = tla.make_tensor(
                                gm_sy.ptr + flush_base_r * 24 + tile_r % 24,
                                tla.make_layout(
                                    tla.make_shape(flush_rows_r, 1), tla.make_stride(24, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            src_s_r = tla.make_tensor(
                                sy,
                                tla.make_layout(
                                    tla.make_shape(flush_rows_r, 1), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            tla.copy(out_y_r, src_y_r)
                            tla.copy(out_s_r, src_s_r)
                        tla.set_flag(done)
                tla.cross_core_set_flag(result_free, tla.pipes.VECTOR)
                ep_part = 0
            # === 1-shot half N128 tile (turn == 10, handles two_half_flush!) ===
            tla.cross_core_wait_flag(result, tla.pipes.VECTOR)
            base_h = base0_w
            tot_h = tot0
            ioff_h = ioff0
            if split_tile // 24 != first_group:
                base_h = base1_w
                tot_h = tot1
                ioff_h = ioff1
            mid_h = tot_h * 2 // 4
            for half_h in tla.range_constexpr(2 if two_half_flush else 1):
                tla.wait_flag(done)
                start_h = 0
                end_h = tot_h
                if tla.const_expr(two_half_flush):
                    if half_h == 0:
                        end_h = mid_h
                    else:
                        start_h = mid_h
                act_h = end_h - start_h
                if act_h > 0:
                    row_y_h = tla.make_layout(
                        tla.make_shape(out_rows_ub, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                    )
                    row_s_h = tla.make_layout(
                        tla.make_shape(out_rows_ub, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                    )
                    row_c128 = tla.make_layout(
                        tla.make_shape(vector_rows, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                    )
                    ub_y_h = tla.make_tensor(tla.recast_ptr(y, dtype=out_dtype), row_y_h)
                    ub_sy_h = tla.make_tensor(sy, row_s_h)
                    ub_half_c = tla.make_tensor(scratch + (ioff_h + start_h) * 128, row_c128)
                    with tla.vec.func(mode="simd"):
                        m_src_h = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                        high_mask_h = tla.cmp(tla.arange(0, dtype=tla.Int32), 32, "ge")
                        m_lo_h = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
                        v7F80_h = tla.full(32640, tla.Int32)
                        v_zero_h = tla.full(0, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo_h)
                        cast_f8_h = tla.params.CastParams(
                            reg_slot=tla.params.RegSlot.ZERO,
                            sat_mode=tla.params.SatMode.SAT,
                            round_mode=tla.params.RoundMode.CAST_RINT,
                        )
                        for r_h in tla.range(act_h):
                            a_reg_h = tla.get_tile(ub_half_c, tla.make_coord(r_h, 0), tla.make_shape(1, 64)).load(
                                tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                            )
                            g_reg_h = tla.get_tile(ub_half_c, tla.make_coord(r_h, 64), tla.make_shape(1, 64)).load(
                                tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                            )
                            widen_h = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
                            gate_h = tla.mul(a_reg_h.to(tla.Float32, widen_h), 64.0, mask=m_src_h)
                            up_h = tla.mul(g_reg_h.to(tla.Float32, widen_h), 64.0, mask=m_src_h)
                            one_h = tla.full(1.0, tla.Float32)
                            abs_gate_h = tla.abs(gate_h)
                            gate_exp_h = tla.exp(tla.mul(abs_gate_h, -2.0 / beta))
                            sig_exp_h = tla.exp(tla.neg(abs_gate_h))
                            gate_num_h = tla.sub(one_h, gate_exp_h)
                            gate_num_h = tla.where(
                                tla.cmp(gate_h, 0.0, "ge"), gate_num_h, tla.neg(tla.mul(gate_num_h, sig_exp_h))
                            )
                            gate_den_h = tla.mul(tla.add(gate_exp_h, 1.0), tla.add(sig_exp_h, 1.0))
                            up_exp_h = tla.exp(tla.mul(tla.abs(up_h), -2.0 / linear_beta))
                            up_num_h = tla.sub(one_h, up_exp_h)
                            up_num_h = tla.where(tla.cmp(up_h, 0.0, "ge"), up_num_h, tla.neg(up_num_h))
                            numerator_h = tla.mul(tla.mul(gate_num_h, up_num_h), beta * linear_beta)
                            denominator_h = tla.mul(gate_den_h, tla.add(up_exp_h, 1.0))
                            s_val_h = tla.div(numerator_h, denominator_h)
                            s_bf_h = s_val_h.to(
                                tla.BFloat16,
                                tla.params.CastParams(
                                    reg_slot=tla.params.RegSlot.ZERO,
                                    sat_mode=tla.params.SatMode.NOSAT,
                                    round_mode=tla.params.RoundMode.CAST_RINT,
                                ),
                            ).to(tla.Float32, tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO))
                            s_bf16_h = tla.shift_right(s_bf_h.bitcast(tla.Int32), 16)
                            exp_bits_h = tla.bitwise_and(s_bf16_h, v7F80_h)
                            max_lo_h = exp_bits_h.reduce(tla.ReductionOp.MAX, mask=m_lo_h)
                            max_hi_h = exp_bits_h.reduce(tla.ReductionOp.MAX, mask=high_mask_h)
                            lo_exp_h = tla.shift_right(max_lo_h, 7)
                            hi_exp_h = tla.shift_right(max_hi_h, 7)
                            lo_byte_h = tla.max(tla.sub(lo_exp_h, 8), v_zero_h)
                            hi_byte_h = tla.max(tla.sub(hi_exp_h, 8), v_zero_h)
                            byte_lo_h = tla.add(lo_byte_h, tla.shift_left(tla.shift_right(tla.add(lo_exp_h, 1), 8), 3))
                            byte_hi_h = tla.add(hi_byte_h, tla.shift_left(tla.shift_right(tla.add(hi_exp_h, 1), 8), 3))
                            index_h = tla.where(m_lo_h, tla.full(lo_exp_h, tla.Int32), tla.full(hi_exp_h, tla.Int32))
                            inv_h = tla.gather(
                                tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(0)), index_h, mask=m_src_h
                            )
                            scaled_h = tla.mul(s_bf_h, inv_h, mask=m_src_h)
                            upper_c_h = tla.full(clamp_value, tla.Float32)
                            lower_c_h = tla.full(-clamp_value, tla.Float32)
                            scaled_h = tla.where(tla.cmp(scaled_h, upper_c_h, "gt"), upper_c_h, scaled_h)
                            scaled_h = tla.where(tla.cmp(scaled_h, lower_c_h, "lt"), lower_c_h, scaled_h)
                            y_chunk_h = tla.get_tile(ub_y_h, tla.make_coord(r_h, 0), tla.make_shape(1, 64))
                            y_chunk_h.store(
                                scaled_h.to(out_dtype, cast_f8_h, mask=m_src_h),
                                tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32),
                            )
                            word16_h = tla.bitwise_or(byte_lo_h, tla.shift_left(byte_hi_h, 8))
                            sy_cell_h = tla.get_tile(ub_sy_h, tla.make_coord(r_h, 0), tla.make_shape(1, 1))
                            sy_cell_h.store(word16_h)
                    tla.set_flag(wr)
                    tla.wait_flag(wr)
                    out_y_h = tla.make_tensor(
                        gm_y.ptr + (base_h + start_h) * 768 + (split_tile % 24) * 32 + side * 16,
                        tla.make_layout(
                            tla.make_shape(act_h, 16), tla.make_stride(768, 1), layoutTag=tla.arch.RowMajor
                        ),
                    )
                    src_y_h = tla.make_tensor(
                        y,
                        tla.make_layout(tla.make_shape(act_h, 16), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor),
                    )
                    out_s_h = tla.make_tensor(
                        tla.recast_ptr(gm_sy.ptr, dtype=tla.Int16)
                        + (base_h + start_h) * 48
                        + (split_tile % 24) * 2
                        + side,
                        tla.make_layout(tla.make_shape(act_h, 1), tla.make_stride(48, 1), layoutTag=tla.arch.RowMajor),
                    )
                    src_s_h = tla.make_tensor(
                        tla.recast_ptr(sy, dtype=tla.Int16),
                        tla.make_layout(tla.make_shape(act_h, 1), tla.make_stride(16, 1), layoutTag=tla.arch.RowMajor),
                    )
                    tla.copy(out_y_h, src_y_h)
                    tla.copy(out_s_h, src_s_h)
                tla.set_flag(done)
            tla.cross_core_set_flag(result_free, tla.pipes.VECTOR)
            tla.wait_flag(done)
            tla.wait_flag(empty0)
            tla.wait_flag(empty1)
            tla.wait_flag(empty_out0)
            tla.wait_flag(empty_out1)
            if sub_id == 0:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
