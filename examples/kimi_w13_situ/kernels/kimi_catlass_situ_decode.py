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

import catlass.tla as tla
import torch
import torch_npu
from catlass.tla.runtime import from_dlpack

try:
    from .kimi_catlass_situ_decode_e14 import (
        grouped_situ_e14_m16_balanced_kernel,
        grouped_situ_e14_m32_balanced_kernel,
        grouped_situ_e14_multirow_balanced_kernel,
    )
except ImportError:
    from kimi_catlass_situ_decode_e14 import (
        grouped_situ_e14_m16_balanced_kernel,
        grouped_situ_e14_m32_balanced_kernel,
        grouped_situ_e14_multirow_balanced_kernel,
    )


@tla.kernel
def grouped_situ_kernel(
    gx: tla.Tensor,
    gs: tla.Tensor,
    gw: tla.Tensor,
    gsb: tla.Tensor,
    gm_y: tla.Tensor,
    gm_sy: tla.Tensor,
    route: tla.Tensor,
    cumulative: tla.Constexpr[bool],
):
    # Cache each activation K slice in L0A until this core changes output rows.
    dt = tla.Float8E4M3FN
    st = tla.Float8E8M0
    la = tla.allocate(16 * 3584, dt, tla.AddressSpace.l1, 512)
    las = tla.allocate(16 * 112, st, tla.AddressSpace.l1, 512)
    lb = tla.allocate(2 * 4 * 32768, dt, tla.AddressSpace.l1, 512)
    lbs = tla.allocate(2 * 28 * 1024, st, tla.AddressSpace.l1, 512)
    aa = tla.allocate(28 * 16 * 128, dt, tla.AddressSpace.l0a, 1024)
    bb = tla.allocate(2 * 128 * 256, dt, tla.AddressSpace.l0b, 1024)
    cc = tla.allocate(16 * 256, tla.Float32, tla.AddressSpace.l0c, 1024)
    scratch = tla.allocate(2 * 16 * 256, tla.Float32, tla.AddressSpace.ub, 256)
    # Two weights are in flight on each scalar/vector pair.
    ready = tla.cross_flag("weight_ready", mode=4)
    free = tla.cross_flag("weight_free", mode=4)
    result = tla.cross_flag("projection_ready")
    result_free = tla.cross_flag("projection_free")
    with tla.cube():
        input_ready = tla.flag("input_ready", tla.pipes.MTE2, tla.pipes.MTE1)
        input_free = tla.flag("input_free", tla.pipes.MTE1, tla.pipes.MTE2)
        staged = tla.flag("mx_staged", tla.pipes.MTE1, tla.pipes.CUBE)
        slot0 = tla.flag("mx_slot0", tla.pipes.CUBE, tla.pipes.MTE1)
        slot1 = tla.flag("mx_slot1", tla.pipes.CUBE, tla.pipes.MTE1)
        computed = tla.flag("computed", tla.pipes.CUBE, tla.pipes.FIX)
        cfree = tla.flag("c_free", tla.pipes.FIX, tla.pipes.CUBE)
        ar = tla.make_layout_with_tag((16, 128), dt, tla.arch.zN)
        br = tla.make_layout_with_tag((128, 256), dt, tla.arch.nZ)
        scale_panel = tla.make_tensor(las, tla.make_layout_with_tag((16, 112), st, tla.arch.zZMxScale))
        scale_b = tla.make_layout_with_tag((4, 256), st, tla.arch.nNMxScale)
        scale_mem = tla.make_layout(tla.make_shape(28 * 1024), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        c = tla.make_tensor(cc, tla.make_layout_with_tag((16, 256), tla.Float32, tla.arch.L0Clayout))
        copy_c = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0)
        tla.set_flag(slot0)
        tla.set_flag(slot1)
        tla.set_flag(input_free)
        tla.set_flag(cfree)
        # Rows are contiguous by expert. The cursor also accepts zero-sized groups.
        route_group = 0
        route_end = route[0].to(tla.Int32)
        scale_ready = tla.flag("scale_prefetch", tla.pipes.MTE2, tla.pipes.MTE1)
        prefetched = False
        scale_empty0 = tla.flag("scale_empty0", tla.pipes.MTE1, tla.pipes.MTE2)
        scale_empty1 = tla.flag("scale_empty1", tla.pipes.MTE1, tla.pipes.MTE2)
        tla.set_flag(scale_empty0)
        tla.set_flag(scale_empty1)
        prev = -1
        for turn in tla.range(21):
            cv = tla.make_tensor(
                scratch + (turn % 2) * 16 * 256,
                tla.make_layout(tla.make_shape(16, 256), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor),
            )
            tile = tla.arch.block_idx() * 21 + turn
            expert = tile // 24
            if expert >= route_end and route_group < 27:
                for scan in tla.range(27):
                    if expert >= route_end and route_group < 27:
                        route_group = route_group + 1
                        count = route[route_group].to(tla.Int32)
                        if tla.const_expr(cumulative):
                            route_end = count
                        else:
                            route_end = route_end + count
            weight_tile = route_group * 24 + tile % 24
            refresh = expert != prev
            if refresh:
                tla.wait_flag(input_free)
                ga = tla.make_tensor(
                    gx.ptr + expert * 3584,
                    tla.make_layout(tla.make_shape(1, 3584), tla.make_stride(3584, 1), layoutTag=tla.arch.RowMajor),
                )
                gsa = tla.make_tensor(
                    gs.ptr + expert * 112,
                    tla.make_layout(
                        tla.make_shape((1, 1), (2, 56)),
                        tla.make_stride((112, 112), (1, 2)),
                        origin_shape=tla.make_shape(1, 112),
                        layoutTag=tla.arch.RowMajorMxScaleA,
                    ),
                )
                full_a = tla.make_tensor(la, tla.make_layout_with_tag((16, 3584), dt, tla.arch.zN))
                tla.copy(tla.tile_view(full_a, tla.make_shape(1, 3584), tla.make_coord(0, 0)), ga)
                tla.copy(tla.tile_view(scale_panel, tla.make_shape(1, 112), tla.make_coord(0, 0)), gsa)
                prev = expert
            if prefetched:
                tla.wait_flag(scale_ready)
            else:
                if turn % 2 == 0:
                    tla.wait_flag(scale_empty0)
                else:
                    tla.wait_flag(scale_empty1)
                tla.copy(
                    tla.make_tensor(tla.recast_ptr(lbs + (turn % 2) * 28 * 1024, dtype=tla.Int8), scale_mem),
                    tla.make_tensor(tla.recast_ptr(gsb.ptr + weight_tile * 28 * 1024, dtype=tla.Int8), scale_mem),
                )
                tla.set_flag(input_ready)
                tla.wait_flag(input_ready)
            tla.wait_flag(cfree)
            for batch_no in tla.range(7):
                if batch_no == 3 and turn < 20 and tile % 24 < 23:
                    if turn % 2 == 0:
                        tla.wait_flag(scale_empty1)
                    else:
                        tla.wait_flag(scale_empty0)
                    tla.copy(
                        tla.make_tensor(tla.recast_ptr(lbs + ((turn + 1) % 2) * 28 * 1024, dtype=tla.Int8), scale_mem),
                        tla.make_tensor(
                            tla.recast_ptr(gsb.ptr + (weight_tile + 1) * 28 * 1024, dtype=tla.Int8), scale_mem
                        ),
                    )
                    tla.set_flag(scale_ready)
                epoch = turn * 7 + batch_no
                for j in tla.range_constexpr(4):
                    k = batch_no * 4 + j
                    if j == 0:
                        tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=1)
                    elif j == 2:
                        tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=0)
                    if j % 2 == 0:
                        tla.wait_flag(slot0)
                    else:
                        tla.wait_flag(slot1)
                    a = tla.make_tensor(aa + k * 16 * 128, ar)
                    b = tla.make_tensor(bb + (j % 2) * 128 * 256, br)
                    if refresh:
                        tla.copy(
                            a,
                            tla.make_tensor(la + k * 16 * 128, ar),
                            scale=tla.tile_view(scale_panel, tla.make_shape(16, 4), tla.make_coord(0, k)),
                        )
                    tla.copy(
                        b,
                        tla.make_tensor(lb + ((epoch % 2) * 4 + j) * 32768, br),
                        scale=tla.make_tensor(lbs + ((turn % 2) * 28 + k) * 1024, scale_b),
                    )
                    if batch_no == 6 and j == 3:
                        if turn % 2 == 0:
                            tla.set_flag(scale_empty0)
                        else:
                            tla.set_flag(scale_empty1)
                        if turn == 20 or tile % 24 == 23:
                            tla.set_flag(input_free)
                    if j == 1:
                        tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                    elif j == 3:
                        tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                    tla.set_flag(staged)
                    tla.wait_flag(staged)
                    tla.mmad_mx(c, a, b, init_c=(k == 0))
                    if j % 2 == 0:
                        tla.set_flag(slot0)
                    else:
                        tla.set_flag(slot1)
            prefetched = turn < 20 and tile % 24 < 23
            tla.set_flag(computed)
            tla.wait_flag(computed)
            if turn >= 2:
                tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
            tla.copy(cv, c, copy_c)
            tla.set_flag(cfree)
            tla.cross_core_set_flag(result, tla.pipes.FIX)
        tla.wait_flag(cfree)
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
        emax = 8
        emax_shifted = 1024
        clamp_value = 448.0
        out_dtype = tla.Float8E4M3FN
        y = tla.allocate(32, tla.Int32, tla.AddressSpace.ub, 256)
        sy = tla.allocate(8, tla.Int32, tla.AddressSpace.ub, 256)
        row = tla.make_layout(tla.make_shape(1, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor)
        ub_y_f8 = tla.make_tensor(tla.recast_ptr(y, dtype=out_dtype), row)
        ub_y_words = tla.make_tensor(
            y, tla.make_layout(tla.make_shape(32), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        )
        ub_sy_half = tla.make_tensor(
            sy, tla.make_layout(tla.make_shape(1, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor)
        )
        ub_sword = tla.make_tensor(
            sy, tla.make_layout(tla.make_shape(1), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        )
        pk = tla.allocate(2 * 32768, tla.Int8, tla.AddressSpace.ub, 256)
        ex = tla.allocate(4 * 32768, tla.Int8, tla.AddressSpace.ub, 256)
        pk_layout = tla.make_layout(tla.make_shape(32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        vector_layout = tla.make_layout(tla.make_shape(2 * 32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        transport = tla.make_layout_with_tag((4 * 128, 128), dt, tla.arch.zN)
        loaded0 = tla.flag("loaded0", tla.pipes.MTE2, tla.pipes.VECTOR)
        loaded1 = tla.flag("loaded1", tla.pipes.MTE2, tla.pipes.VECTOR)
        empty0 = tla.flag("empty0", tla.pipes.VECTOR, tla.pipes.MTE2)
        empty1 = tla.flag("empty1", tla.pipes.VECTOR, tla.pipes.MTE2)
        mapped = tla.flag("mapped", tla.pipes.VECTOR, tla.pipes.MTE3)
        empty_out0 = tla.flag("empty_out0", tla.pipes.MTE3, tla.pipes.VECTOR)
        empty_out1 = tla.flag("empty_out1", tla.pipes.MTE3, tla.pipes.VECTOR)
        wr = tla.flag("write", tla.pipes.VECTOR, tla.pipes.MTE3)
        done = tla.flag("done", tla.pipes.MTE3, tla.pipes.VECTOR)
        tla.set_flag(empty0)
        tla.set_flag(empty1)
        tla.set_flag(empty_out0)
        tla.set_flag(empty_out1)
        tla.set_flag(done)
        # Rows are contiguous by expert. The cursor also accepts zero-sized groups.
        route_group = 0
        route_end = route[0].to(tla.Int32)
        last_row = -1
        for step in tla.range(21 * 7 + 1 + 2):
            if step < 21 * 7:
                tile_write = tla.arch.block_idx() * 21 + step // 7
                routed_row = tile_write // 24
                if routed_row != last_row:
                    if routed_row >= route_end and route_group < 27:
                        for scan in tla.range(27):
                            if routed_row >= route_end and route_group < 27:
                                route_group = route_group + 1
                                count = route[route_group].to(tla.Int32)
                                if tla.const_expr(cumulative):
                                    route_end = count
                                else:
                                    route_end = route_end + count
                    last_row = routed_row
                src_ptr = (
                    gw.ptr
                    + (((route_group * 24 + tile_write % 24) * 7 + step % 7) * 2 + (1 - tla.arch.sub_block_idx()))
                    * 32768
                )
                if step % 2 == 0:
                    tla.wait_flag(empty0)
                else:
                    tla.wait_flag(empty1)
                tla.copy(
                    tla.make_tensor(pk + (step % 2) * 32768, pk_layout),
                    tla.make_tensor(src_ptr, pk_layout),
                    cache_policy=tla.params.CachePolicy.DISABLE,
                )
                if step % 2 == 0:
                    tla.set_flag(loaded0)
                else:
                    tla.set_flag(loaded1)
            if step > 0 and step <= 21 * 7:
                epoch = step - 1
                ofs = epoch % 2
                if ofs == 0:
                    tla.wait_flag(loaded0)
                    tla.wait_flag(empty_out0)
                else:
                    tla.wait_flag(loaded1)
                    tla.wait_flag(empty_out1)
                compressed = tla.make_tensor(pk + ofs * 32768, pk_layout)
                expanded = tla.make_tensor(ex + ofs * 2 * 32768, vector_layout)
                with tla.vec.func(mode="simd"):
                    for unit in tla.range(32768 // 256):
                        sv = tla.tile_view(compressed, tla.make_shape(256), tla.make_coord(unit)).load()
                        low = tla.bitwise_and(sv, tla.full(-100, tla.Int8))
                        high = tla.bitwise_or(
                            tla.shift_left(tla.bitwise_and(sv, tla.full(35, tla.Int8)), 2),
                            tla.shift_right(tla.bitwise_and(sv, tla.full(64, tla.Int8)), 2),
                        )
                        tla.tile_view(expanded, tla.make_shape(256), tla.make_coord(unit * 2)).store(low)
                        tla.tile_view(expanded, tla.make_shape(256), tla.make_coord(unit * 2 + 1)).store(high)
                if ofs == 0:
                    tla.set_flag(empty0)
                else:
                    tla.set_flag(empty1)
                tla.set_flag(mapped)
                tla.wait_flag(mapped)
                if epoch >= 2:
                    if tla.arch.sub_block_idx() == 0:
                        tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                    else:
                        tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
                destination = lb + (ofs * 2 + (1 - tla.arch.sub_block_idx())) * 2 * 32768
                tla.copy(
                    tla.make_tensor(destination, transport),
                    tla.make_tensor(tla.recast_ptr(ex + ofs * 2 * 32768, dtype=dt), transport),
                )
                if ofs == 0:
                    tla.set_flag(empty_out0)
                else:
                    tla.set_flag(empty_out1)
                if tla.arch.sub_block_idx() == 0:
                    tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=0)
                else:
                    tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=1)
            if step >= 9 and (step - 2) % 7 == 0:
                tile = tla.arch.block_idx() * 21 + (step - 2) // 7 - 1
                tla.cross_core_wait_flag(result, tla.pipes.VECTOR)
                if tla.arch.sub_block_idx() == 0:
                    tla.wait_flag(done)
                    ub_act_half = tla.make_tensor(scratch + ((tile % 21) % 2) * 16 * 256, row)
                    ub_gate_half = tla.make_tensor(scratch + ((tile % 21) % 2) * 16 * 256 + 128, row)
                    if tile // 24 < route_end:
                        with tla.vec.func(mode="simd"):
                            m_src = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                            m_lo = tla.create_mask(pattern=tla.mask.H, dtype=tla.Float32)
                            v7F80 = tla.full(32640, tla.Int32)
                            v_base = tla.full(32512 + emax_shifted, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo)
                            v_emax = tla.full(emax, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo)
                            v_emax_sh = tla.full(emax_shifted, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo)
                            v_zero = tla.full(0, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo)
                            v_254 = tla.full(254, tla.Int32).reduce(tla.ReductionOp.MAX, mask=m_lo)
                            cast_f8 = tla.params.CastParams(
                                reg_slot=tla.params.RegSlot.ZERO,
                                sat_mode=tla.params.SatMode.SAT,
                                round_mode=tla.params.RoundMode.CAST_RINT,
                            )
                            for r in tla.range_constexpr(1):
                                scale_word = v_zero
                                for chunk in tla.range_constexpr(2):
                                    col = chunk * 64
                                    a_reg = tla.get_tile(
                                        ub_act_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                    ).load()
                                    g_reg = tla.get_tile(
                                        ub_gate_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                    ).load()
                                    a_reg = tla.mul(a_reg, 64.0, mask=m_src)
                                    g_reg = tla.mul(g_reg, 64.0, mask=m_src)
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
                                    hi_only = tla.where(m_lo, v_zero, exp_bits)
                                    max_hi = hi_only.reduce(tla.ReductionOp.MAX, mask=m_src)
                                    max_lo_c = tla.max(max_lo, v_emax_sh)
                                    max_hi_c = tla.max(max_hi, v_emax_sh)
                                    byte_lo = tla.min(tla.sub(tla.shift_right(max_lo_c, 7), v_emax), v_254)
                                    byte_hi = tla.min(tla.sub(tla.shift_right(max_hi_c, 7), v_emax), v_254)
                                    half_lo_bits = tla.sub(v_base, max_lo_c)
                                    half_hi_bits = tla.sub(v_base, max_hi_c)
                                    # A BF16 exponent of 255 propagates E8M0 NaN. When all
                                    # exponents are zero the production reciprocal is zero.
                                    special_lo = tla.shift_right(tla.add(max_lo, 128), 15)
                                    special_hi = tla.shift_right(tla.add(max_hi, 128), 15)
                                    zero_lo = tla.shift_right(tla.add(tla.neg(max_lo), 32768), 15)
                                    zero_hi = tla.shift_right(tla.add(tla.neg(max_hi), 32768), 15)
                                    byte_lo = tla.add(byte_lo, tla.shift_left(special_lo, 3))
                                    byte_hi = tla.add(byte_hi, tla.shift_left(special_hi, 3))
                                    half_lo_bits = tla.sub(
                                        tla.add(half_lo_bits, tla.mul(special_lo, 0x7F81 - 0x0380)),
                                        tla.mul(zero_lo, 0x7F00),
                                    )
                                    half_hi_bits = tla.sub(
                                        tla.add(half_hi_bits, tla.mul(special_hi, 0x7F81 - 0x0380)),
                                        tla.mul(zero_hi, 0x7F00),
                                    )
                                    half_lo = tla.full(
                                        tla.shift_left(half_lo_bits, 16).bitcast(tla.Float32), tla.Float32
                                    )
                                    half_hi = tla.full(
                                        tla.shift_left(half_hi_bits, 16).bitcast(tla.Float32), tla.Float32
                                    )
                                    scaled = tla.where(
                                        m_lo,
                                        tla.mul(s_bf, half_lo, mask=m_src),
                                        tla.mul(s_bf, half_hi, mask=m_src),
                                    )
                                    upper = tla.full(clamp_value, tla.Float32)
                                    lower = tla.full(-clamp_value, tla.Float32)
                                    scaled = tla.where(tla.cmp(scaled, upper, "gt"), upper, scaled)
                                    scaled = tla.where(tla.cmp(scaled, lower, "lt"), lower, scaled)
                                    y_chunk = tla.get_tile(ub_y_f8, tla.make_coord(r, col), tla.make_shape(1, 64))
                                    y_chunk.store(
                                        scaled.to(out_dtype, cast_f8, mask=m_src),
                                        tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32),
                                    )
                                    word16 = tla.bitwise_or(byte_lo, tla.shift_left(byte_hi, 8))
                                    scale_word = tla.bitwise_or(scale_word, tla.shift_left(word16, chunk * 16))
                                sy_cell = tla.get_tile(ub_sy_half, tla.make_coord(r, 0), tla.make_shape(1, 1))
                                sy_cell.store(scale_word)
                    else:
                        with tla.vec.func(mode="simd"):
                            zeros = tla.full(0, tla.Int32)
                            mh = tla.create_mask(pattern=tla.mask.H, dtype=tla.Int32)
                            ub_y_words.store(zeros, mask=mh)
                            zs = zeros.reduce(tla.ReductionOp.MAX, mask=mh)
                            ub_sword.store(zs)
                    tla.set_flag(wr)
                    tla.wait_flag(wr)
                    tla.copy(tla.tile_view(gm_y, tla.make_shape(32), tla.make_coord(tile)), ub_y_words)
                    tla.copy(tla.tile_view(gm_sy, tla.make_shape(1), tla.make_coord(tile)), ub_sword)
                    tla.set_flag(done)
                tla.cross_core_set_flag(result_free, tla.pipes.VECTOR)
        tla.wait_flag(done)
        tla.wait_flag(empty0)
        tla.wait_flag(empty1)
        tla.wait_flag(empty_out0)
        tla.wait_flag(empty_out1)
        if tla.arch.sub_block_idx() == 0:
            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
        else:
            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
        if tla.arch.sub_block_idx() == 0:
            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
        else:
            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)


@tla.jit
def _small_expert_work(route, cumulative: tla.Constexpr[bool]):
    zero = tla.arch.block_idx() * 0
    # Only nonempty expert chunks consume tiles. A contiguous core range spans
    # at most two chunks for M <= 28 (24 projection tiles per chunk).
    chunks = zero
    prev_end = zero
    count = zero
    end_row = zero
    chunk_end = zero
    offset = zero
    for count_idx in tla.range(route.origin_shape[0]):
        count = route[count_idx].to(tla.Int32)
        if tla.const_expr(cumulative):
            end_row = count
            count = end_row - prev_end
            prev_end = end_row
        chunks = chunks + (count + 15) // 16
    tile_start = tla.arch.block_idx() * chunks * 24 // 32
    tile_end = (tla.arch.block_idx() + 1) * chunks * 24 // 32
    turns = tile_end - tile_start
    first_group = tile_start // 24
    last_group = (tile_end - 1) // 24
    first_row = zero
    count0 = zero
    count1 = zero
    physical0 = zero
    physical1 = zero
    chunk_begin = zero
    row_begin = zero
    for find_idx in tla.range(route.origin_shape[0]):
        count = route[find_idx].to(tla.Int32)
        if tla.const_expr(cumulative):
            count = count - row_begin
        chunk_end = chunk_begin + (count + 15) // 16
        if first_group >= chunk_begin and first_group < chunk_end:
            offset = (first_group - chunk_begin) * 16
            first_row = row_begin + offset
            count0 = count - offset
            count0 = min(count0, 16)
            physical0 = find_idx
        if last_group >= chunk_begin and last_group < chunk_end:
            count1 = count - (last_group - chunk_begin) * 16
            count1 = min(count1, 16)
            physical1 = find_idx
        chunk_begin = chunk_end
        row_begin = row_begin + count
    maximum = zero
    if turns > 0:
        maximum = 1
    return tile_start, turns, first_group, first_row, count0, count1, physical0, physical1, maximum, row_begin


@tla.kernel
def grouped_situ_multirow_kernel(
    gx: tla.Tensor,
    gs: tla.Tensor,
    gw: tla.Tensor,
    gsb: tla.Tensor,
    gm_y: tla.Tensor,
    gm_sy: tla.Tensor,
    route: tla.Tensor,
    cumulative: tla.Constexpr[bool],
    compact: tla.Constexpr[bool] = False,
    deep_prefetch: tla.Constexpr[bool] = False,
    deep_l1: tla.Constexpr[bool] = False,
    split_tiles: tla.Constexpr[bool] = False,
):
    # Each AIV owns two K tiles in an L1 slot. Its reverse credit follows
    # the corresponding MTE1 reads; UB and L1 use independent slot counters.
    weight_slots = 3 if deep_l1 else 2
    prefetch_slots = 3 if deep_prefetch else 2
    prefetch_lag = 2 if deep_prefetch else 1
    parts = 1 if compact else 3
    gap = 1 if compact else 2
    delay = (9 if compact else 13) + prefetch_lag - 1
    # Cache each activation K slice in L0A until this core changes output rows.
    dt = tla.Float8E4M3FN
    st = tla.Float8E8M0
    la = tla.allocate(16 * 3584, dt, tla.AddressSpace.l1, 512)
    las = tla.allocate(16 * 112, st, tla.AddressSpace.l1, 512)
    lb = tla.allocate(weight_slots * 4 * 32768, dt, tla.AddressSpace.l1, 512)
    lbs = tla.allocate(2 * 28 * 1024, st, tla.AddressSpace.l1, 512)
    aa = tla.allocate(28 * 16 * 128, dt, tla.AddressSpace.l0a, 1024)
    bb = tla.allocate(2 * 128 * 256, dt, tla.AddressSpace.l0b, 1024)
    cc = tla.allocate(32 * 256, tla.Float32, tla.AddressSpace.l0c, 1024)
    scratch = tla.allocate(2 * 16 * 256, tla.BFloat16, tla.AddressSpace.ub, 256)
    # Two weights are in flight on each scalar/vector pair.
    ready = tla.cross_flag("weight_ready", mode=4)
    free = tla.cross_flag("weight_free", mode=4)
    result = tla.cross_flag("projection_ready")
    result_free = tla.cross_flag("projection_free")
    with tla.cube():
        input_ready = tla.flag("input_ready", tla.pipes.MTE2, tla.pipes.MTE1)
        input_free = tla.flag("input_free", tla.pipes.MTE1, tla.pipes.MTE2)
        staged = tla.flag("mx_staged", tla.pipes.MTE1, tla.pipes.CUBE)
        slot0 = tla.flag("mx_slot0", tla.pipes.CUBE, tla.pipes.MTE1)
        slot1 = tla.flag("mx_slot1", tla.pipes.CUBE, tla.pipes.MTE1)
        computed = tla.flag("computed", tla.pipes.CUBE, tla.pipes.FIX)
        cfree0 = tla.flag("c_free0", tla.pipes.FIX, tla.pipes.CUBE)
        cfree1 = tla.flag("c_free1", tla.pipes.FIX, tla.pipes.CUBE)
        ar = tla.make_layout_with_tag((16, 128), dt, tla.arch.zN)
        br = tla.make_layout_with_tag((128, 256), dt, tla.arch.nZ)
        br_half = tla.make_layout_with_tag((128, 128), dt, tla.arch.nZ)
        scale_panel = tla.make_tensor(las, tla.make_layout_with_tag((16, 112), st, tla.arch.zZMxScale))
        scale_b = tla.make_layout_with_tag((4, 256), st, tla.arch.nNMxScale)
        scale_b_half = tla.make_layout_with_tag((4, 128), st, tla.arch.nNMxScale)
        scale_mem = tla.make_layout(tla.make_shape(28 * 1024), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        copy_c = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0)
        scale_ready = tla.flag("scale_prefetch", tla.pipes.MTE2, tla.pipes.MTE1)
        scale_empty0 = tla.flag("scale_empty0", tla.pipes.MTE1, tla.pipes.MTE2)
        scale_empty1 = tla.flag("scale_empty1", tla.pipes.MTE1, tla.pipes.MTE2)
        if tla.const_expr(compact):
            tile_start, turns, first_group, first_row, count0, count1, physical0, physical1, maximum, valid_rows = (
                _small_expert_work(route, cumulative)
            )
        else:
            first_group = tla.arch.block_idx() * 21 // 24
            last_group = (tla.arch.block_idx() * 21 + 20) // 24
            first_row = 0
            if tla.const_expr(cumulative):
                if first_group > 0:
                    first_row = route[first_group - 1].to(tla.Int32)
                count0 = route[first_group].to(tla.Int32) - first_row
                count1 = route[last_group].to(tla.Int32) - (first_row + count0)
            else:
                for cube_old_idx in tla.range(first_group):
                    first_row = first_row + route[cube_old_idx].to(tla.Int32)
                count0 = route[first_group].to(tla.Int32)
                count1 = route[last_group].to(tla.Int32)
            maximum = count0
            if last_group != first_group and count1 > maximum:
                maximum = count1
            turns = 21
            tile_start = tla.arch.block_idx() * 21
            physical0 = first_group
            physical1 = last_group
            valid_rows = 0
        weight_start = physical0 * 24 + tile_start % 24
        boundary = 24 - tile_start % 24
        weight_gap = (physical1 - physical0 - 1) * 24
        for wave in tla.range((maximum + 15) // 16):
            tla.set_flag(slot0)
            tla.set_flag(slot1)
            tla.set_flag(input_free)
            tla.set_flag(cfree0)
            tla.set_flag(cfree1)
            prefetched = False
            tla.set_flag(scale_empty0)
            tla.set_flag(scale_empty1)
            prev = -1
            for turn in tla.range(turns):
                c = tla.make_tensor(
                    cc + (turn % 2) * 16 * 256, tla.make_layout_with_tag((16, 256), tla.Float32, tla.arch.L0Clayout)
                )
                cv = tla.make_tensor(
                    scratch + (turn % 2) * 16 * 256,
                    tla.make_layout(tla.make_shape(16, 256), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor),
                )
                tile = tile_start + turn
                expert = tile // 24
                base_row = first_row + wave * 16
                active = count0 - wave * 16
                if expert != first_group:
                    base_row = first_row + count0 + wave * 16
                    active = count1 - wave * 16
                active = min(active, 16)
                weight_tile = tile
                if tla.const_expr(compact):
                    owner = physical0
                    if expert != first_group:
                        owner = physical1
                    weight_tile = owner * 24 + tile % 24
                refresh = expert != prev
                if refresh:
                    tla.wait_flag(input_free)
                    if active <= 0:
                        active = 1
                        base_row = 0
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
                    full_a = tla.make_tensor(la, tla.make_layout_with_tag((16, 3584), dt, tla.arch.zN))
                    tla.copy(tla.tile_view(full_a, tla.make_shape(active, 3584), tla.make_coord(0, 0)), ga)
                    tla.copy(tla.tile_view(scale_panel, tla.make_shape(active, 112), tla.make_coord(0, 0)), gsa)
                    prev = expert
                if prefetched:
                    tla.wait_flag(scale_ready)
                else:
                    if turn % 2 == 0:
                        tla.wait_flag(scale_empty0)
                    else:
                        tla.wait_flag(scale_empty1)
                    tla.copy(
                        tla.make_tensor(tla.recast_ptr(lbs + (turn % 2) * 28 * 1024, dtype=tla.Int8), scale_mem),
                        tla.make_tensor(tla.recast_ptr(gsb.ptr + weight_tile * 28 * 1024, dtype=tla.Int8), scale_mem),
                    )
                    tla.set_flag(input_ready)
                    tla.wait_flag(input_ready)
                if turn % 2 == 0:
                    tla.wait_flag(cfree0)
                elif turn % 2 == 1:
                    tla.wait_flag(cfree1)
                for batch_group in tla.range(1 if compact else 7):
                    for batch_lane in tla.range_constexpr(7 if compact else 1):
                        batch_no = batch_group * (7 if compact else 1) + batch_lane
                        if batch_no == 1 and turn < turns - 1 and tile % 24 < 23:
                            if turn % 2 == 0:
                                tla.wait_flag(scale_empty1)
                            else:
                                tla.wait_flag(scale_empty0)
                            tla.copy(
                                tla.make_tensor(
                                    tla.recast_ptr(lbs + ((turn + 1) % 2) * 28 * 1024, dtype=tla.Int8), scale_mem
                                ),
                                tla.make_tensor(
                                    tla.recast_ptr(gsb.ptr + (weight_tile + 1) * 28 * 1024, dtype=tla.Int8), scale_mem
                                ),
                            )
                            tla.set_flag(scale_ready)
                        epoch = turn * 7 + batch_no
                        for j in tla.range_constexpr(4):
                            k = batch_no * 4 + j
                            if j == 0:
                                tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=1)
                            elif j == 2:
                                tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=0)
                            if j % 2 == 0:
                                tla.wait_flag(slot0)
                            else:
                                tla.wait_flag(slot1)
                            a = tla.make_tensor(aa + k * 16 * 128, ar)
                            b = tla.make_tensor(bb + (j % 2) * 128 * 256, br)
                            if refresh:
                                tla.copy(
                                    a,
                                    tla.make_tensor(la + k * 16 * 128, ar),
                                    scale=tla.tile_view(scale_panel, tla.make_shape(16, 4), tla.make_coord(0, k)),
                                )
                            if tla.const_expr(split_tiles):
                                if weight_tile % 21 == 10:
                                    l1b_base = lb + ((epoch % weight_slots) * 4 + j) * 32768
                                    l1s_base = lbs + (turn % 2) * 28 * 1024
                                    ba_s = tla.make_tensor(bb + (j % 2) * 128 * 256, br_half)
                                    bb_s = tla.make_tensor(bb + (j % 2) * 128 * 256 + 16384, br_half)
                                    tla.copy(
                                        ba_s,
                                        tla.make_tensor(l1b_base, br_half),
                                        scale=tla.make_tensor(l1s_base + k * 512, scale_b_half),
                                    )
                                    tla.copy(
                                        bb_s,
                                        tla.make_tensor(l1b_base + 16384, br_half),
                                        scale=tla.make_tensor(l1s_base + 14336 + k * 512, scale_b_half),
                                    )
                                    if batch_no == 6 and j == 3:
                                        if turn % 2 == 0:
                                            tla.set_flag(scale_empty0)
                                        else:
                                            tla.set_flag(scale_empty1)
                                        if turn == turns - 1 or tile % 24 == 23:
                                            tla.set_flag(input_free)
                                    if j == 1:
                                        tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                                    elif j == 3:
                                        tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                                    tla.set_flag(staged)
                                    tla.wait_flag(staged)
                                    c_s0 = tla.make_tensor(
                                        cc + (turn % 2) * 16 * 256,
                                        tla.make_layout_with_tag((16, 128), tla.Float32, tla.arch.L0Clayout),
                                    )
                                    c_s1 = tla.make_tensor(
                                        cc + (turn % 2) * 16 * 256 + 16 * 128,
                                        tla.make_layout_with_tag((16, 128), tla.Float32, tla.arch.L0Clayout),
                                    )
                                    tla.mmad_mx(c_s0, a, ba_s, init_c=(k == 0))
                                    tla.mmad_mx(c_s1, a, bb_s, init_c=(k == 0))
                                else:
                                    tla.copy(
                                        b,
                                        tla.make_tensor(lb + ((epoch % weight_slots) * 4 + j) * 32768, br),
                                        scale=tla.make_tensor(lbs + ((turn % 2) * 28 + k) * 1024, scale_b),
                                    )
                                    if batch_no == 6 and j == 3:
                                        if turn % 2 == 0:
                                            tla.set_flag(scale_empty0)
                                        else:
                                            tla.set_flag(scale_empty1)
                                        if turn == turns - 1 or tile % 24 == 23:
                                            tla.set_flag(input_free)
                                    if j == 1:
                                        tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                                    elif j == 3:
                                        tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                                    tla.set_flag(staged)
                                    tla.wait_flag(staged)
                                    tla.mmad_mx(c, a, b, init_c=(k == 0))
                            else:
                                tla.copy(
                                    b,
                                    tla.make_tensor(lb + ((epoch % weight_slots) * 4 + j) * 32768, br),
                                    scale=tla.make_tensor(lbs + ((turn % 2) * 28 + k) * 1024, scale_b),
                                )
                                if batch_no == 6 and j == 3:
                                    if turn % 2 == 0:
                                        tla.set_flag(scale_empty0)
                                    else:
                                        tla.set_flag(scale_empty1)
                                    if turn == turns - 1 or tile % 24 == 23:
                                        tla.set_flag(input_free)
                                if j == 1:
                                    tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                                elif j == 3:
                                    tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                                tla.set_flag(staged)
                                tla.wait_flag(staged)
                                tla.mmad_mx(c, a, b, init_c=(k == 0))
                            if j % 2 == 0:
                                tla.set_flag(slot0)
                            else:
                                tla.set_flag(slot1)
                prefetched = turn < turns - 1 and tile % 24 < 23
                tla.set_flag(computed)
                tla.wait_flag(computed)
                if turn >= 2:
                    tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
                tla.copy(cv, c, copy_c)
                if turn % 2 == 0:
                    tla.set_flag(cfree0)
                elif turn % 2 == 1:
                    tla.set_flag(cfree1)
                tla.cross_core_set_flag(result, tla.pipes.FIX)
            tla.wait_flag(cfree0)
            tla.wait_flag(cfree1)
            tla.wait_flag(slot0)
            tla.wait_flag(slot1)
            tla.wait_flag(scale_empty0)
            tla.wait_flag(scale_empty1)
            tla.wait_flag(input_free)
            tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
            if turns >= 2:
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
        vector_layout = tla.make_layout(tla.make_shape(2 * 32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        transport = tla.make_layout_with_tag((4 * 128, 128), dt, tla.arch.zN)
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
                bounded = tla.max(exponent, tla.full(8, tla.Int32))
                bits = tla.shift_left(tla.sub(tla.full(262, tla.Int32), bounded), 23)
                bits = tla.where(tla.cmp(exponent, 0, "eq"), tla.full(0, tla.Int32), bits)
                bits = tla.where(tla.cmp(exponent, 255, "eq"), tla.full(0x7F810000, tla.Int32), bits)
                tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(j)).store(bits.bitcast(tla.Float32))
        tla.pipe_barrier(tla.pipes.ALL)
        if tla.const_expr(compact):
            tile_start, turns, first_group, first_row, count0, count1, physical0, physical1, maximum, valid_rows = (
                _small_expert_work(route, cumulative)
            )
        else:
            first_group = tla.arch.block_idx() * 21 // 24
            last_group = (tla.arch.block_idx() * 21 + 20) // 24
            first_row = 0
            if tla.const_expr(cumulative):
                if first_group > 0:
                    first_row = route[first_group - 1].to(tla.Int32)
                count0 = route[first_group].to(tla.Int32) - first_row
                count1 = route[last_group].to(tla.Int32) - (first_row + count0)
            else:
                for vec_old_idx in tla.range(first_group):
                    first_row = first_row + route[vec_old_idx].to(tla.Int32)
                count0 = route[first_group].to(tla.Int32)
                count1 = route[last_group].to(tla.Int32)
            maximum = count0
            if last_group != first_group and count1 > maximum:
                maximum = count1
            turns = 21
            tile_start = tla.arch.block_idx() * 21
            physical0 = first_group
            physical1 = last_group
            valid_rows = 0
        weight_start = physical0 * 24 + tile_start % 24
        boundary = 24 - tile_start % 24
        weight_gap = (physical1 - physical0 - 1) * 24
        for wave in tla.range((maximum + 15) // 16):
            tla.set_flag(empty0)
            tla.set_flag(empty1)
            if tla.const_expr(deep_prefetch):
                tla.set_flag(empty2)
            tla.set_flag(empty_out0)
            tla.set_flag(empty_out1)
            tla.set_flag(done)
            for step in tla.range(turns * 7 + delay + (parts - 1) * gap - 6):
                if step < turns * 7:
                    tile_write = tile_start + step // 7
                    weight_epoch = tile_write * 7 + step % 7
                    if tla.const_expr(compact):
                        weight_epoch = weight_start * 7 + step
                        if step >= boundary * 7:
                            weight_epoch = weight_epoch + weight_gap * 7
                    src_ptr = gw.ptr + (weight_epoch * 2 + (1 - tla.arch.sub_block_idx())) * 32768
                    if step % prefetch_slots == 0:
                        tla.wait_flag(empty0)
                    elif step % prefetch_slots == 1:
                        tla.wait_flag(empty1)
                    else:
                        tla.wait_flag(empty2)
                    if tla.const_expr(split_tiles):
                        w_tile_v = weight_epoch // 7
                        if w_tile_v % 21 == 10:
                            w_batch_v = weight_epoch % 7
                            pk_8k = tla.make_layout(
                                tla.make_shape(8192), tla.make_stride(1), layoutTag=tla.arch.VectorLayout
                            )
                            pk_base_v = pk + (step % prefetch_slots) * 32768
                            inv_sub_v = 1 - tla.arch.sub_block_idx()
                            tile_base_v = gw.ptr + w_tile_v * 28 * 16384
                            for j_sub in tla.range_constexpr(2):
                                k_sub = w_batch_v * 4 + inv_sub_v * 2 + j_sub
                                tla.copy(
                                    tla.make_tensor(pk_base_v + j_sub * 16384, pk_8k),
                                    tla.make_tensor(tile_base_v + k_sub * 8192, pk_8k),
                                    cache_policy=tla.params.CachePolicy.DISABLE,
                                )
                                tla.copy(
                                    tla.make_tensor(pk_base_v + j_sub * 16384 + 8192, pk_8k),
                                    tla.make_tensor(tile_base_v + 28 * 8192 + k_sub * 8192, pk_8k),
                                    cache_policy=tla.params.CachePolicy.DISABLE,
                                )
                        else:
                            tla.copy(
                                tla.make_tensor(pk + (step % prefetch_slots) * 32768, pk_layout),
                                tla.make_tensor(src_ptr, pk_layout),
                                cache_policy=tla.params.CachePolicy.DISABLE,
                            )
                    else:
                        tla.copy(
                            tla.make_tensor(pk + (step % prefetch_slots) * 32768, pk_layout),
                            tla.make_tensor(src_ptr, pk_layout),
                            cache_policy=tla.params.CachePolicy.DISABLE,
                        )
                    if step % prefetch_slots == 0:
                        tla.set_flag(loaded0)
                    elif step % prefetch_slots == 1:
                        tla.set_flag(loaded1)
                    else:
                        tla.set_flag(loaded2)
                if step >= prefetch_lag and step < turns * 7 + prefetch_lag:
                    epoch = step - prefetch_lag
                    ofs = epoch % 2
                    packed_slot = epoch % prefetch_slots
                    if packed_slot == 0:
                        tla.wait_flag(loaded0)
                    elif packed_slot == 1:
                        tla.wait_flag(loaded1)
                    else:
                        tla.wait_flag(loaded2)
                    if ofs == 0:
                        tla.wait_flag(empty_out0)
                    else:
                        tla.wait_flag(empty_out1)
                    compressed = tla.make_tensor(pk + packed_slot * 32768, pk_layout)
                    expanded = tla.make_tensor(ex + ofs * 2 * 32768, vector_layout)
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
                    if packed_slot == 0:
                        tla.set_flag(empty0)
                    elif packed_slot == 1:
                        tla.set_flag(empty1)
                    else:
                        tla.set_flag(empty2)
                    tla.set_flag(mapped)
                    tla.wait_flag(mapped)
                    if epoch >= weight_slots:
                        if tla.arch.sub_block_idx() == 0:
                            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                        else:
                            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
                    destination = lb + ((epoch % weight_slots) * 2 + (1 - tla.arch.sub_block_idx())) * 2 * 32768
                    tla.copy(
                        tla.make_tensor(destination, transport),
                        tla.make_tensor(tla.recast_ptr(ex + ofs * 2 * 32768, dtype=dt), transport),
                    )
                    if ofs == 0:
                        tla.set_flag(empty_out0)
                    else:
                        tla.set_flag(empty_out1)
                    if tla.arch.sub_block_idx() == 0:
                        tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=0)
                    else:
                        tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=1)
                if step >= delay and (step - delay) % 7 <= (parts - 1) * gap and ((step - delay) % 7) % gap == 0:
                    part = ((step - delay) % 7) // gap
                    tile = tile_start + (step - delay) // 7
                    if part == 0:
                        tla.cross_core_wait_flag(result, tla.pipes.VECTOR)
                    if tla.arch.sub_block_idx() == 0:
                        base_row = first_row + wave * 16
                        active = count0 - wave * 16
                        if tile // 24 != first_group:
                            base_row = first_row + count0 + wave * 16
                            active = count1 - wave * 16
                        active = min(active, 16)
                        row_offset = 0
                        if part == 0:
                            tla.wait_flag(done)
                        total_rows = active
                        total_rows = max(total_rows, 0)
                        row_offset = total_rows * part // parts
                        active = total_rows * (part + 1) // parts - row_offset
                        if active > 0:
                            row_y = tla.make_layout(
                                tla.make_shape(16, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                            )
                            row_s = tla.make_layout(
                                tla.make_shape(16, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                            )
                            ub_y_f8 = tla.make_tensor(tla.recast_ptr(y + row_offset * 32, dtype=out_dtype), row_y)
                            ub_sy_half = tla.make_tensor(sy + row_offset * 8, row_s)
                            row_c_full = tla.make_layout(
                                tla.make_shape(16, 256), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor
                            )
                            ub_row_full = tla.make_tensor(
                                scratch + (((step - delay) // 7) % 2) * 16 * 256 + row_offset * 256, row_c_full
                            )
                            is_split_e = False
                            if tla.const_expr(split_tiles):
                                owner_e = physical0
                                if tile // 24 != first_group:
                                    owner_e = physical1
                                if (owner_e * 24 + tile % 24) % 21 == 10:
                                    is_split_e = True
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
                                for r in tla.range(active):
                                    scale_word = v_zero
                                    for chunk in tla.range_constexpr(2):
                                        col = chunk * 64
                                        a_col = col
                                        g_col = 128 + col
                                        if tla.const_expr(split_tiles):
                                            if is_split_e:
                                                a_col = chunk * 128
                                                g_col = chunk * 128 + 64
                                        a_reg = tla.get_tile(
                                            ub_row_full, tla.make_coord(r, a_col), tla.make_shape(1, 64)
                                        ).load(
                                            tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
                                        )
                                        g_reg = tla.get_tile(
                                            ub_row_full, tla.make_coord(r, g_col), tla.make_shape(1, 64)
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
                        if part == parts - 1 and total_rows > 0:
                            tla.set_flag(wr)
                            tla.wait_flag(wr)
                            out_y = tla.make_tensor(
                                gm_y.ptr + base_row * 768 + (tile % 24) * 32,
                                tla.make_layout(
                                    tla.make_shape(total_rows, 32), tla.make_stride(768, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            src_y = tla.make_tensor(
                                y,
                                tla.make_layout(
                                    tla.make_shape(total_rows, 32), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            out_s = tla.make_tensor(
                                gm_sy.ptr + base_row * 24 + tile % 24,
                                tla.make_layout(
                                    tla.make_shape(total_rows, 1), tla.make_stride(24, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            src_s = tla.make_tensor(
                                sy,
                                tla.make_layout(
                                    tla.make_shape(total_rows, 1), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            tla.copy(out_y, src_y)
                            tla.copy(out_s, src_s)
                        if part == parts - 1:
                            tla.set_flag(done)
                    if part == parts - 1:
                        tla.cross_core_set_flag(result_free, tla.pipes.VECTOR)
            tla.wait_flag(done)
            tla.wait_flag(empty0)
            tla.wait_flag(empty1)
            if tla.const_expr(deep_prefetch):
                tla.wait_flag(empty2)
            tla.wait_flag(empty_out0)
            tla.wait_flag(empty_out1)
            for drain_slot in tla.range_constexpr(weight_slots):
                if tla.arch.sub_block_idx() == 0:
                    tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                else:
                    tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)

        if tla.const_expr(compact):
            out_rows = gm_y.origin_shape[0] // 768
            if valid_rows < out_rows:
                # The weight pipeline has drained. Reuse its unpack scratch to clear padding.
                zero_buf = tla.recast_ptr(pk, dtype=tla.Int32)
                row_layout = tla.make_layout(tla.make_shape(768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
                scale_layout = tla.make_layout(tla.make_shape(24), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
                zero_row = tla.make_tensor(zero_buf, row_layout)
                zero_scale = tla.make_tensor(zero_buf, scale_layout)
                with tla.vec.func(mode="simd"):
                    zeros = tla.full(0, tla.Int32)
                    for word in tla.range(12):
                        tla.tile_view(zero_row, tla.make_shape(64), tla.make_coord(word)).store(zeros)
                tla.set_flag(wr)
                tla.wait_flag(wr)
                worker = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
                for pad_row in tla.range(valid_rows + worker, out_rows, 64):
                    tla.copy(tla.make_tensor(gm_y.ptr + pad_row * 768, row_layout), zero_row)
                    tla.copy(tla.make_tensor(gm_sy.ptr + pad_row * 24, scale_layout), zero_scale)


@tla.kernel
def grouped_situ_streamed_kernel(
    gx: tla.Tensor,
    gs: tla.Tensor,
    gw: tla.Tensor,
    gsb: tla.Tensor,
    gm_y: tla.Tensor,
    gm_sy: tla.Tensor,
    route: tla.Tensor,
    cumulative: tla.Constexpr[bool],
):
    # Cache each activation K slice in L0A until this core changes output rows.
    dt = tla.Float8E4M3FN
    st = tla.Float8E8M0
    la = tla.allocate(32 * 3584, dt, tla.AddressSpace.l1, 512)
    las = tla.allocate(32 * 112, st, tla.AddressSpace.l1, 512)
    lb = tla.allocate(299008, dt, tla.AddressSpace.l1, 512)
    lbs = tla.allocate(2 * 28 * 1024, st, tla.AddressSpace.l1, 512)
    aa = tla.allocate(16 * 32 * 128, dt, tla.AddressSpace.l0a, 1024)
    bb = tla.allocate(2 * 128 * 256, dt, tla.AddressSpace.l0b, 1024)
    cc = tla.allocate(64 * 256, tla.Float32, tla.AddressSpace.l0c, 1024)
    scratch = tla.allocate(2 * 16 * 256, tla.BFloat16, tla.AddressSpace.ub, 256)
    # Two weights are in flight on each scalar/vector pair.
    ready = tla.cross_flag("weight_ready", mode=4)
    free = tla.cross_flag("weight_free", mode=4)
    result = tla.cross_flag("projection_ready")
    result_free = tla.cross_flag("projection_free")
    with tla.cube():
        tail_ready = tla.flag("activation_tail_ready", tla.pipes.MTE2, tla.pipes.MTE1)
        input_ready = tla.flag("input_ready", tla.pipes.MTE2, tla.pipes.MTE1)
        input_free = tla.flag("input_free", tla.pipes.MTE1, tla.pipes.MTE2)
        staged = tla.flag("mx_staged", tla.pipes.MTE1, tla.pipes.CUBE)
        slot0 = tla.flag("mx_slot0", tla.pipes.CUBE, tla.pipes.MTE1)
        slot1 = tla.flag("mx_slot1", tla.pipes.CUBE, tla.pipes.MTE1)
        computed = tla.flag("computed", tla.pipes.CUBE, tla.pipes.FIX)
        cfree0 = tla.flag("c_free0", tla.pipes.FIX, tla.pipes.CUBE)
        cfree1 = tla.flag("c_free1", tla.pipes.FIX, tla.pipes.CUBE)
        ar = tla.make_layout_with_tag((32, 128), dt, tla.arch.zN)
        br = tla.make_layout_with_tag((128, 256), dt, tla.arch.nZ)
        scale_panel = tla.make_tensor(las, tla.make_layout_with_tag((32, 112), st, tla.arch.zZMxScale))
        scale_b = tla.make_layout_with_tag((4, 256), st, tla.arch.nNMxScale)
        scale_mem = tla.make_layout(tla.make_shape(28 * 1024), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        copy_c = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0)
        scale_ready = tla.flag("scale_prefetch", tla.pipes.MTE2, tla.pipes.MTE1)
        scale_empty0 = tla.flag("scale_empty0", tla.pipes.MTE1, tla.pipes.MTE2)
        scale_empty1 = tla.flag("scale_empty1", tla.pipes.MTE1, tla.pipes.MTE2)
        first_group = tla.arch.block_idx() * 21 // 24
        last_group = (tla.arch.block_idx() * 21 + 20) // 24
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
        for wave in tla.range((maximum + 31) // 32):
            tla.set_flag(slot0)
            tla.set_flag(slot1)
            tla.set_flag(input_free)
            tla.set_flag(cfree0)
            tla.set_flag(cfree1)
            prefetched = False
            tla.set_flag(scale_empty0)
            tla.set_flag(scale_empty1)
            prev = -1
            for turn in tla.range(21):
                c = tla.make_tensor(
                    cc + (turn % 2) * 32 * 256, tla.make_layout_with_tag((32, 256), tla.Float32, tla.arch.L0Clayout)
                )
                cv = tla.make_tensor(
                    scratch + (turn % 2) * 16 * 256,
                    tla.make_layout(tla.make_shape(16, 256), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor),
                )
                tile = tla.arch.block_idx() * 21 + turn
                expert = tile // 24
                base_row = first_row + wave * 32
                active = count0 - wave * 32
                if expert != first_group:
                    base_row = first_row + count0 + wave * 32
                    active = count1 - wave * 32
                active = min(active, 32)
                weight_tile = tile
                refresh = expert != prev
                if refresh:
                    tla.wait_flag(input_free)
                    if active <= 0:
                        active = 1
                        base_row = 0
                    full_a = tla.make_tensor(la, tla.make_layout_with_tag((32, 3584), dt, tla.arch.zN))
                    upper = (active + 1) // 2
                    lower = active - upper
                    ga = tla.make_tensor(
                        gx.ptr + base_row * 3584,
                        tla.make_layout(
                            tla.make_shape(upper, 512), tla.make_stride(3584, 1), layoutTag=tla.arch.RowMajor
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
                    tla.copy(tla.get_tile(full_a, tla.make_coord(0, 0), tla.make_shape(upper, 512)), ga)
                    tla.copy(tla.get_tile(scale_panel, tla.make_coord(0, 0), tla.make_shape(upper, 112)), gsa)
                    if lower > 0:
                        ga_tail = tla.make_tensor(
                            gx.ptr + (base_row + upper) * 3584,
                            tla.make_layout(
                                tla.make_shape(lower, 512), tla.make_stride(3584, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        gsa_tail = tla.make_tensor(
                            gs.ptr + (base_row + upper) * 112,
                            tla.make_layout(
                                tla.make_shape((1, lower), (2, 56)),
                                tla.make_stride((112, 112), (1, 2)),
                                origin_shape=tla.make_shape(lower, 112),
                                layoutTag=tla.arch.RowMajorMxScaleA,
                            ),
                        )
                        tla.copy(tla.get_tile(full_a, tla.make_coord(16, 0), tla.make_shape(lower, 512)), ga_tail)
                        tla.copy(tla.get_tile(scale_panel, tla.make_coord(16, 0), tla.make_shape(lower, 112)), gsa_tail)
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
                        tla.make_tensor(tla.recast_ptr(gsb.ptr + weight_tile * 28 * 1024, dtype=tla.Int8), scale_mem),
                    )
                    tla.set_flag(input_ready)
                    tla.wait_flag(input_ready)
                if refresh:
                    batch_top = (active + 1) // 2
                    batch_bottom = active - batch_top
                    panel_tail = tla.make_tensor(la, tla.make_layout_with_tag((32, 3584), dt, tla.arch.zN))
                    top_tail = tla.make_tensor(
                        gx.ptr + base_row * 3584 + 512,
                        tla.make_layout(
                            tla.make_shape(batch_top, 3072), tla.make_stride(3584, 1), layoutTag=tla.arch.RowMajor
                        ),
                    )
                    tla.copy(
                        tla.get_tile(panel_tail, tla.make_coord(0, 512), tla.make_shape(batch_top, 3072)), top_tail
                    )
                    if batch_bottom > 0:
                        bottom_tail = tla.make_tensor(
                            gx.ptr + (base_row + batch_top) * 3584 + 512,
                            tla.make_layout(
                                tla.make_shape(batch_bottom, 3072),
                                tla.make_stride(3584, 1),
                                layoutTag=tla.arch.RowMajor,
                            ),
                        )
                        tla.copy(
                            tla.get_tile(panel_tail, tla.make_coord(16, 512), tla.make_shape(batch_bottom, 3072)),
                            bottom_tail,
                        )
                    tla.set_flag(tail_ready)
                if turn % 2 == 0:
                    tla.wait_flag(cfree0)
                elif turn % 2 == 1:
                    tla.wait_flag(cfree1)
                for batch_no in tla.range(7):
                    if batch_no == 1 and turn < 20:
                        if turn % 2 == 0:
                            tla.wait_flag(scale_empty1)
                        else:
                            tla.wait_flag(scale_empty0)
                        tla.copy(
                            tla.make_tensor(
                                tla.recast_ptr(lbs + ((turn + 1) % 2) * 28 * 1024, dtype=tla.Int8), scale_mem
                            ),
                            tla.make_tensor(
                                tla.recast_ptr(gsb.ptr + (weight_tile + 1) * 28 * 1024, dtype=tla.Int8), scale_mem
                            ),
                        )
                        tla.set_flag(scale_ready)
                    epoch = turn * 7 + batch_no
                    for j in tla.range_constexpr(4):
                        k = batch_no * 4 + j
                        if k == 4 and refresh:
                            tla.wait_flag(tail_ready)
                        if j % 2 == 0:
                            tla.wait_flag(slot0)
                        else:
                            tla.wait_flag(slot1)
                        a_bank = 14 + j % 2
                        if k < 14:
                            a_bank = k
                        a = tla.make_tensor(aa + a_bank * 32 * 128, ar)
                        b = tla.make_tensor(bb + (j % 2) * 128 * 256, br)
                        if refresh or k >= 14:
                            tla.copy(
                                a,
                                tla.make_tensor(la + k * 32 * 128, ar),
                                scale=tla.tile_view(scale_panel, tla.make_shape(32, 4), tla.make_coord(0, k)),
                            )
                        if j == 0:
                            tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=1)
                        elif j == 2:
                            tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=0)
                        tla.copy(
                            b,
                            tla.make_tensor(lb + 4096 + ((epoch % 2) * 2 + j // 2) * 73728 + j % 2 * 32768, br),
                            scale=tla.make_tensor(lbs + ((turn % 2) * 28 + k) * 1024, scale_b),
                        )
                        if batch_no == 6 and j == 3:
                            if turn % 2 == 0:
                                tla.set_flag(scale_empty0)
                            else:
                                tla.set_flag(scale_empty1)
                            if turn == 20 or tile % 24 == 23:
                                tla.set_flag(input_free)
                        if j == 1:
                            tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                        elif j == 3:
                            tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                        tla.set_flag(staged)
                        tla.wait_flag(staged)
                        tla.mmad_mx(c, a, b, init_c=(k == 0))
                        if j % 2 == 0:
                            tla.set_flag(slot0)
                        else:
                            tla.set_flag(slot1)
                prefetched = turn < 20
                tla.set_flag(computed)
                tla.wait_flag(computed)
                if turn >= 2:
                    tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
                tla.copy(cv, tla.get_tile(c, tla.make_coord(0, 0), tla.make_shape(16, 256)), copy_c)
                tla.copy(
                    cv,
                    tla.get_tile(c, tla.make_coord(16, 0), tla.make_shape(16, 256)),
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1),
                )
                if turn % 2 == 0:
                    tla.set_flag(cfree0)
                elif turn % 2 == 1:
                    tla.set_flag(cfree1)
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
        pk = tla.allocate(2 * 32768, tla.Int8, tla.AddressSpace.ub, 256)
        ex = tla.allocate(4 * 32768, tla.Int8, tla.AddressSpace.ub, 256)
        pk_layout = tla.make_layout(tla.make_shape(32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        vector_layout = tla.make_layout(tla.make_shape(2 * 32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        transport = tla.make_layout_with_tag((4 * 128, 128), dt, tla.arch.zN)
        loaded0 = tla.flag("loaded0", tla.pipes.MTE2, tla.pipes.VECTOR)
        loaded1 = tla.flag("loaded1", tla.pipes.MTE2, tla.pipes.VECTOR)
        empty0 = tla.flag("empty0", tla.pipes.VECTOR, tla.pipes.MTE2)
        empty1 = tla.flag("empty1", tla.pipes.VECTOR, tla.pipes.MTE2)
        mapped = tla.flag("mapped", tla.pipes.VECTOR, tla.pipes.MTE3)
        empty_out0 = tla.flag("empty_out0", tla.pipes.MTE3, tla.pipes.VECTOR)
        empty_out1 = tla.flag("empty_out1", tla.pipes.MTE3, tla.pipes.VECTOR)
        wr = tla.flag("write", tla.pipes.VECTOR, tla.pipes.MTE3)
        done = tla.flag("done", tla.pipes.MTE3, tla.pipes.VECTOR)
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
                bounded = tla.max(exponent, tla.full(8, tla.Int32))
                bits = tla.shift_left(tla.sub(tla.full(262, tla.Int32), bounded), 23)
                bits = tla.where(tla.cmp(exponent, 0, "eq"), tla.full(0, tla.Int32), bits)
                bits = tla.where(tla.cmp(exponent, 255, "eq"), tla.full(0x7F810000, tla.Int32), bits)
                tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(j)).store(bits.bitcast(tla.Float32))
        tla.pipe_barrier(tla.pipes.ALL)
        first_group = tla.arch.block_idx() * 21 // 24
        last_group = (tla.arch.block_idx() * 21 + 20) // 24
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
        for wave in tla.range((maximum + 31) // 32):
            tla.set_flag(empty0)
            tla.set_flag(empty1)
            tla.set_flag(empty_out0)
            tla.set_flag(empty_out1)
            tla.set_flag(done)
            for step in tla.range(21 * 7 + 1 + 6):
                if step < 21 * 7:
                    tile_write = tla.arch.block_idx() * 21 + step // 7
                    src_ptr = gw.ptr + ((tile_write * 7 + step % 7) * 2 + (1 - tla.arch.sub_block_idx())) * 32768
                    if step % 2 == 0:
                        tla.wait_flag(empty0)
                    else:
                        tla.wait_flag(empty1)
                    tla.copy(
                        tla.make_tensor(pk + (step % 2) * 32768, pk_layout),
                        tla.make_tensor(src_ptr, pk_layout),
                        cache_policy=tla.params.CachePolicy.DISABLE,
                    )
                    if step % 2 == 0:
                        tla.set_flag(loaded0)
                    else:
                        tla.set_flag(loaded1)
                if step > 0 and step <= 21 * 7:
                    epoch = step - 1
                    ofs = epoch % 2
                    if ofs == 0:
                        tla.wait_flag(loaded0)
                        tla.wait_flag(empty_out0)
                    else:
                        tla.wait_flag(loaded1)
                        tla.wait_flag(empty_out1)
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
                    if ofs == 0:
                        tla.set_flag(empty0)
                    else:
                        tla.set_flag(empty1)
                    tla.set_flag(mapped)
                    tla.wait_flag(mapped)
                    if epoch >= 2:
                        if tla.arch.sub_block_idx() == 0:
                            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                        else:
                            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
                    destination = lb + 4096 + (ofs * 2 + 1 - tla.arch.sub_block_idx()) * 73728
                    tla.copy(
                        tla.make_tensor(destination, transport),
                        tla.make_tensor(tla.recast_ptr(ex + ofs * 65536, dtype=dt), transport),
                    )
                    if ofs == 0:
                        tla.set_flag(empty_out0)
                    else:
                        tla.set_flag(empty_out1)
                    if tla.arch.sub_block_idx() == 0:
                        tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=0)
                    else:
                        tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=1)
                if step >= 11 and (step - 11) % 7 <= 2 and ((step - 11) % 7) % 2 == 0:
                    part = ((step - 11) % 7) // 2
                    tile = tla.arch.block_idx() * 21 + (step - 11) // 7
                    if part == 0:
                        tla.cross_core_wait_flag(result, tla.pipes.VECTOR)
                    base_row = first_row + wave * 32
                    active = count0 - wave * 32
                    if tile // 24 != first_group:
                        base_row = first_row + count0 + wave * 32
                        active = count1 - wave * 32
                    active = min(active, 32)
                    row_offset = 0
                    split = (active + 1) // 2
                    if tla.arch.sub_block_idx() == 0:
                        active = split
                    else:
                        row_offset = 0
                        base_row = base_row + split
                        active = active - split
                    if part == 0:
                        tla.wait_flag(done)
                    total_rows = active
                    total_rows = max(total_rows, 0)
                    part_begin = total_rows * part // 2
                    row_offset = row_offset + part_begin
                    active = total_rows * (part + 1) // 2 - part_begin
                    if active > 0:
                        row_y = tla.make_layout(
                            tla.make_shape(16, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                        )
                        row_c = tla.make_layout(
                            tla.make_shape(16, 128), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor
                        )
                        row_s = tla.make_layout(
                            tla.make_shape(16, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                        )
                        ub_y_f8 = tla.make_tensor(tla.recast_ptr(y + part_begin * 32, dtype=out_dtype), row_y)
                        ub_sy_half = tla.make_tensor(sy + part_begin * 8, row_s)
                        ub_act_half = tla.make_tensor(scratch + ((tile % 21) % 2) * 16 * 256 + row_offset * 256, row_c)
                        ub_gate_half = tla.make_tensor(
                            scratch + ((tile % 21) % 2) * 16 * 256 + row_offset * 256 + 128, row_c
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
                            for r in tla.range(active):
                                scale_word = v_zero
                                for chunk in tla.range_constexpr(2):
                                    col = chunk * 64
                                    a_reg = tla.get_tile(
                                        ub_act_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                    ).load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16))
                                    g_reg = tla.get_tile(
                                        ub_gate_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                    ).load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16))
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
                                    index = tla.where(m_lo, tla.full(lo_exp, tla.Int32), tla.full(hi_exp, tla.Int32))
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
                                        tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32),
                                    )
                                    word16 = tla.bitwise_or(byte_lo, tla.shift_left(byte_hi, 8))
                                    scale_word = tla.bitwise_or(scale_word, tla.shift_left(word16, chunk * 16))
                                sy_cell = tla.get_tile(ub_sy_half, tla.make_coord(r, 0), tla.make_shape(1, 1))
                                sy_cell.store(scale_word)
                    if part == 1 and total_rows > 0:
                        tla.set_flag(wr)
                        tla.wait_flag(wr)
                        out_y = tla.make_tensor(
                            gm_y.ptr + base_row * 768 + (tile % 24) * 32,
                            tla.make_layout(
                                tla.make_shape(total_rows, 32), tla.make_stride(768, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        src_y = tla.make_tensor(
                            y,
                            tla.make_layout(
                                tla.make_shape(total_rows, 32), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        out_s = tla.make_tensor(
                            gm_sy.ptr + base_row * 24 + tile % 24,
                            tla.make_layout(
                                tla.make_shape(total_rows, 1), tla.make_stride(24, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        src_s = tla.make_tensor(
                            sy,
                            tla.make_layout(
                                tla.make_shape(total_rows, 1), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        tla.copy(out_y, src_y)
                        tla.copy(out_s, src_s)
                    if part == 1:
                        tla.set_flag(done)
                    if part == 1:
                        tla.cross_core_set_flag(result_free, tla.pipes.VECTOR)
            tla.wait_flag(done)
            tla.wait_flag(empty0)
            tla.wait_flag(empty1)
            tla.wait_flag(empty_out0)
            tla.wait_flag(empty_out1)
            if tla.arch.sub_block_idx() == 0:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
            if tla.arch.sub_block_idx() == 0:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)


@tla.kernel
def grouped_situ_wider_decode_kernel(
    gx: tla.Tensor,
    gs: tla.Tensor,
    gw: tla.Tensor,
    gsb: tla.Tensor,
    gm_y: tla.Tensor,
    gm_sy: tla.Tensor,
    route: tla.Tensor,
    cumulative: tla.Constexpr[bool],
):
    # Cache each activation K slice in L0A until this core changes output rows.
    dt = tla.Float8E4M3FN
    st = tla.Float8E8M0
    la = tla.allocate(32 * 3584, dt, tla.AddressSpace.l1, 512)
    las = tla.allocate(32 * 112, st, tla.AddressSpace.l1, 512)
    lb = tla.allocate(2 * 4 * 32768, dt, tla.AddressSpace.l1, 512)
    lbs = tla.allocate(2 * 28 * 1024, st, tla.AddressSpace.l1, 512)
    aa = tla.allocate(16 * 32 * 128, dt, tla.AddressSpace.l0a, 1024)
    bb = tla.allocate(2 * 128 * 256, dt, tla.AddressSpace.l0b, 1024)
    cc = tla.allocate(64 * 256, tla.Float32, tla.AddressSpace.l0c, 1024)
    scratch = tla.allocate(2 * 32 * 256, tla.BFloat16, tla.AddressSpace.ub, 256)
    # Two weights are in flight on each scalar/vector pair.
    ready = tla.cross_flag("weight_ready", mode=4)
    free = tla.cross_flag("weight_free", mode=4)
    result = tla.cross_flag("projection_ready")
    result_free = tla.cross_flag("projection_free")
    with tla.cube():
        input_ready = tla.flag("input_ready", tla.pipes.MTE2, tla.pipes.MTE1)
        input_free = tla.flag("input_free", tla.pipes.MTE1, tla.pipes.MTE2)
        expert_done = tla.flag("expert_done", tla.pipes.CUBE, tla.pipes.MTE1)
        staged = tla.flag("mx_staged", tla.pipes.MTE1, tla.pipes.CUBE)
        slot0 = tla.flag("mx_slot0", tla.pipes.CUBE, tla.pipes.MTE1)
        slot1 = tla.flag("mx_slot1", tla.pipes.CUBE, tla.pipes.MTE1)
        computed = tla.flag("computed", tla.pipes.CUBE, tla.pipes.FIX)
        cfree0 = tla.flag("c_free0", tla.pipes.FIX, tla.pipes.CUBE)
        cfree1 = tla.flag("c_free1", tla.pipes.FIX, tla.pipes.CUBE)
        ar = tla.make_layout_with_tag((32, 128), dt, tla.arch.zN)
        br = tla.make_layout_with_tag((128, 256), dt, tla.arch.nZ)
        scale_panel = tla.make_tensor(las, tla.make_layout_with_tag((32, 112), st, tla.arch.zZMxScale))
        scale_b = tla.make_layout_with_tag((4, 256), st, tla.arch.nNMxScale)
        scale_mem = tla.make_layout(tla.make_shape(28 * 1024), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        copy_c = tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0)
        scale_ready = tla.flag("scale_prefetch", tla.pipes.MTE2, tla.pipes.MTE1)
        scale_empty0 = tla.flag("scale_empty0", tla.pipes.MTE1, tla.pipes.MTE2)
        scale_empty1 = tla.flag("scale_empty1", tla.pipes.MTE1, tla.pipes.MTE2)
        first_group = tla.arch.block_idx() * 21 // 24
        last_group = (tla.arch.block_idx() * 21 + 20) // 24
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
        for wave in tla.range((maximum + 31) // 32):
            tla.set_flag(slot0)
            tla.set_flag(slot1)
            tla.set_flag(input_free)
            tla.set_flag(cfree0)
            tla.set_flag(cfree1)
            prefetched = False
            tla.set_flag(scale_empty0)
            tla.set_flag(scale_empty1)
            prev = -1
            for turn in tla.range(21):
                c = tla.make_tensor(
                    cc + (turn % 2) * 32 * 256, tla.make_layout_with_tag((32, 256), tla.Float32, tla.arch.L0Clayout)
                )
                cv = tla.make_tensor(
                    scratch + (turn % 2) * 32 * 256,
                    tla.make_layout(tla.make_shape(32, 256), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor),
                )
                tile = tla.arch.block_idx() * 21 + turn
                expert = tile // 24
                base_row = first_row + wave * 32
                active = count0 - wave * 32
                if expert != first_group:
                    base_row = first_row + count0 + wave * 32
                    active = count1 - wave * 32
                active = min(active, 32)
                weight_tile = tile
                refresh = expert != prev
                if refresh:
                    tla.wait_flag(input_free)
                    if active <= 0:
                        active = 1
                        base_row = 0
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
                    full_a = tla.make_tensor(la, tla.make_layout_with_tag((32, 3584), dt, tla.arch.zN))
                    tla.copy(tla.tile_view(full_a, tla.make_shape(active, 3584), tla.make_coord(0, 0)), ga)
                    tla.copy(tla.tile_view(scale_panel, tla.make_shape(active, 112), tla.make_coord(0, 0)), gsa)
                    prev = expert
                if prefetched:
                    tla.wait_flag(scale_ready)
                else:
                    if turn % 2 == 0:
                        tla.wait_flag(scale_empty0)
                    else:
                        tla.wait_flag(scale_empty1)
                    tla.copy(
                        tla.make_tensor(tla.recast_ptr(lbs + (turn % 2) * 28 * 1024, dtype=tla.Int8), scale_mem),
                        tla.make_tensor(tla.recast_ptr(gsb.ptr + weight_tile * 28 * 1024, dtype=tla.Int8), scale_mem),
                    )
                    tla.set_flag(input_ready)
                    tla.wait_flag(input_ready)
                if turn % 2 == 0:
                    tla.wait_flag(cfree0)
                elif turn % 2 == 1:
                    tla.wait_flag(cfree1)
                if refresh and turn > 0:
                    tla.wait_flag(expert_done)
                c16 = tla.make_tensor(
                    cc + (turn % 2) * 32 * 256, tla.make_layout_with_tag((16, 256), tla.Float32, tla.arch.L0Clayout)
                )
                if active <= 16:
                    for batch_no in tla.range(7):
                        if batch_no == 1 and turn < 20 and tile % 24 < 23:
                            if turn % 2 == 0:
                                tla.wait_flag(scale_empty1)
                            else:
                                tla.wait_flag(scale_empty0)
                            tla.copy(
                                tla.make_tensor(
                                    tla.recast_ptr(lbs + ((turn + 1) % 2) * 28 * 1024, dtype=tla.Int8), scale_mem
                                ),
                                tla.make_tensor(
                                    tla.recast_ptr(gsb.ptr + (weight_tile + 1) * 28 * 1024, dtype=tla.Int8), scale_mem
                                ),
                            )
                            tla.set_flag(scale_ready)
                        epoch = turn * 7 + batch_no
                        for j in tla.range_constexpr(4):
                            k = batch_no * 4 + j
                            if j == 0:
                                tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=1)
                            elif j == 2:
                                tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=0)
                            if j % 2 == 0:
                                tla.wait_flag(slot0)
                            else:
                                tla.wait_flag(slot1)
                            a = tla.make_tensor(aa + k * 16 * 128, tla.make_layout_with_tag((16, 128), dt, tla.arch.zN))
                            b = tla.make_tensor(bb + (j % 2) * 128 * 256, br)
                            if refresh:
                                tla.copy(
                                    a,
                                    tla.get_tile(
                                        tla.make_tensor(la + k * 32 * 128, ar),
                                        tla.make_coord(0, 0),
                                        tla.make_shape(16, 128),
                                    ),
                                    scale=tla.tile_view(scale_panel, tla.make_shape(16, 4), tla.make_coord(0, k)),
                                )
                            tla.copy(
                                b,
                                tla.make_tensor(lb + ((epoch % 2) * 4 + j) * 32768, br),
                                scale=tla.make_tensor(lbs + ((turn % 2) * 28 + k) * 1024, scale_b),
                            )
                            if batch_no == 6 and j == 3:
                                if turn % 2 == 0:
                                    tla.set_flag(scale_empty0)
                                else:
                                    tla.set_flag(scale_empty1)
                                if turn == 20 or tile % 24 == 23:
                                    tla.set_flag(input_free)
                            if j == 1:
                                tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                            elif j == 3:
                                tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                            tla.set_flag(staged)
                            tla.wait_flag(staged)
                            tla.mmad_mx(c16, a, b, init_c=(k == 0))
                            if j % 2 == 0:
                                tla.set_flag(slot0)
                            else:
                                tla.set_flag(slot1)
                else:
                    for batch_no in tla.range(7):
                        if batch_no == 1 and turn < 20 and tile % 24 < 23:
                            if turn % 2 == 0:
                                tla.wait_flag(scale_empty1)
                            else:
                                tla.wait_flag(scale_empty0)
                            tla.copy(
                                tla.make_tensor(
                                    tla.recast_ptr(lbs + ((turn + 1) % 2) * 28 * 1024, dtype=tla.Int8), scale_mem
                                ),
                                tla.make_tensor(
                                    tla.recast_ptr(gsb.ptr + (weight_tile + 1) * 28 * 1024, dtype=tla.Int8), scale_mem
                                ),
                            )
                            tla.set_flag(scale_ready)
                        epoch = turn * 7 + batch_no
                        for j in tla.range_constexpr(4):
                            k = batch_no * 4 + j
                            if j == 0:
                                tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=1)
                            elif j == 2:
                                tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=0)
                            if j % 2 == 0:
                                tla.wait_flag(slot0)
                            else:
                                tla.wait_flag(slot1)
                            a_bank = 14 + j % 2
                            if k < 14:
                                a_bank = k
                            a = tla.make_tensor(aa + a_bank * 32 * 128, ar)
                            b = tla.make_tensor(bb + (j % 2) * 128 * 256, br)
                            if refresh or k >= 14:
                                tla.copy(
                                    a,
                                    tla.make_tensor(la + k * 32 * 128, ar),
                                    scale=tla.tile_view(scale_panel, tla.make_shape(32, 4), tla.make_coord(0, k)),
                                )
                            tla.copy(
                                b,
                                tla.make_tensor(lb + ((epoch % 2) * 4 + j) * 32768, br),
                                scale=tla.make_tensor(lbs + ((turn % 2) * 28 + k) * 1024, scale_b),
                            )
                            if batch_no == 6 and j == 3:
                                if turn % 2 == 0:
                                    tla.set_flag(scale_empty0)
                                else:
                                    tla.set_flag(scale_empty1)
                                if turn == 20 or tile % 24 == 23:
                                    tla.set_flag(input_free)
                            if j == 1:
                                tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                            elif j == 3:
                                tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                            tla.set_flag(staged)
                            tla.wait_flag(staged)
                            tla.mmad_mx(c, a, b, init_c=(k == 0))
                            if j % 2 == 0:
                                tla.set_flag(slot0)
                            else:
                                tla.set_flag(slot1)
                if turn < 20 and tile % 24 == 23:
                    tla.set_flag(expert_done)
                prefetched = turn < 20 and tile % 24 < 23
                tla.set_flag(computed)
                tla.wait_flag(computed)
                if turn >= 2:
                    tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
                if active <= 16:
                    cv16 = tla.get_tile(cv, tla.make_coord(0, 0), tla.make_shape(16, 256))
                    tla.copy(cv16, c16, copy_c)
                    tla.copy(cv16, c16, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1))
                else:
                    tla.copy(cv, c, copy_c)
                    tla.copy(cv, c, tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1))
                if turn % 2 == 0:
                    tla.set_flag(cfree0)
                elif turn % 2 == 1:
                    tla.set_flag(cfree1)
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
        pk = tla.allocate(2 * 32768, tla.Int8, tla.AddressSpace.ub, 256)
        ex = tla.allocate(4 * 32768, tla.Int8, tla.AddressSpace.ub, 256)
        pk_layout = tla.make_layout(tla.make_shape(32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        vector_layout = tla.make_layout(tla.make_shape(2 * 32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        transport = tla.make_layout_with_tag((4 * 128, 128), dt, tla.arch.zN)
        loaded0 = tla.flag("loaded0", tla.pipes.MTE2, tla.pipes.VECTOR)
        loaded1 = tla.flag("loaded1", tla.pipes.MTE2, tla.pipes.VECTOR)
        empty0 = tla.flag("empty0", tla.pipes.VECTOR, tla.pipes.MTE2)
        empty1 = tla.flag("empty1", tla.pipes.VECTOR, tla.pipes.MTE2)
        mapped = tla.flag("mapped", tla.pipes.VECTOR, tla.pipes.MTE3)
        empty_out0 = tla.flag("empty_out0", tla.pipes.MTE3, tla.pipes.VECTOR)
        empty_out1 = tla.flag("empty_out1", tla.pipes.MTE3, tla.pipes.VECTOR)
        wr = tla.flag("write", tla.pipes.VECTOR, tla.pipes.MTE3)
        done = tla.flag("done", tla.pipes.MTE3, tla.pipes.VECTOR)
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
                bounded = tla.max(exponent, tla.full(8, tla.Int32))
                bits = tla.shift_left(tla.sub(tla.full(262, tla.Int32), bounded), 23)
                bits = tla.where(tla.cmp(exponent, 0, "eq"), tla.full(0, tla.Int32), bits)
                bits = tla.where(tla.cmp(exponent, 255, "eq"), tla.full(0x7F810000, tla.Int32), bits)
                tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(j)).store(bits.bitcast(tla.Float32))
        tla.pipe_barrier(tla.pipes.ALL)
        first_group = tla.arch.block_idx() * 21 // 24
        last_group = (tla.arch.block_idx() * 21 + 20) // 24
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
        for wave in tla.range((maximum + 31) // 32):
            tla.set_flag(empty0)
            tla.set_flag(empty1)
            tla.set_flag(empty_out0)
            tla.set_flag(empty_out1)
            tla.set_flag(done)
            for step in tla.range(21 * 7 + 1 + 6):
                if step < 21 * 7:
                    tile_write = tla.arch.block_idx() * 21 + step // 7
                    src_ptr = gw.ptr + ((tile_write * 7 + step % 7) * 2 + (1 - tla.arch.sub_block_idx())) * 32768
                    if step % 2 == 0:
                        tla.wait_flag(empty0)
                    else:
                        tla.wait_flag(empty1)
                    tla.copy(
                        tla.make_tensor(pk + (step % 2) * 32768, pk_layout),
                        tla.make_tensor(src_ptr, pk_layout),
                        cache_policy=tla.params.CachePolicy.DISABLE,
                    )
                    if step % 2 == 0:
                        tla.set_flag(loaded0)
                    else:
                        tla.set_flag(loaded1)
                if step > 0 and step <= 21 * 7:
                    epoch = step - 1
                    ofs = epoch % 2
                    if ofs == 0:
                        tla.wait_flag(loaded0)
                        tla.wait_flag(empty_out0)
                    else:
                        tla.wait_flag(loaded1)
                        tla.wait_flag(empty_out1)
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
                    if ofs == 0:
                        tla.set_flag(empty0)
                    else:
                        tla.set_flag(empty1)
                    tla.set_flag(mapped)
                    tla.wait_flag(mapped)
                    if epoch >= 2:
                        if tla.arch.sub_block_idx() == 0:
                            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                        else:
                            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
                    destination = lb + (ofs * 2 + (1 - tla.arch.sub_block_idx())) * 2 * 32768
                    tla.copy(
                        tla.make_tensor(destination, transport),
                        tla.make_tensor(tla.recast_ptr(ex + ofs * 65536, dtype=dt), transport),
                    )
                    if ofs == 0:
                        tla.set_flag(empty_out0)
                    else:
                        tla.set_flag(empty_out1)
                    if tla.arch.sub_block_idx() == 0:
                        tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=0)
                    else:
                        tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=1)
                if step >= 11 and (step - 11) % 7 <= 2 and ((step - 11) % 7) % 2 == 0:
                    part = ((step - 11) % 7) // 2
                    tile = tla.arch.block_idx() * 21 + (step - 11) // 7
                    if part == 0:
                        tla.cross_core_wait_flag(result, tla.pipes.VECTOR)
                    base_row = first_row + wave * 32
                    active = count0 - wave * 32
                    if tile // 24 != first_group:
                        base_row = first_row + count0 + wave * 32
                        active = count1 - wave * 32
                    active = min(active, 32)
                    row_offset = 0
                    split = (active + 1) // 2
                    if tla.arch.sub_block_idx() == 0:
                        active = split
                    else:
                        row_offset = split
                        base_row = base_row + split
                        active = active - split
                    if part == 0:
                        tla.wait_flag(done)
                    total_rows = active
                    total_rows = max(total_rows, 0)
                    part_begin = total_rows * part // 2
                    row_offset = row_offset + part_begin
                    active = total_rows * (part + 1) // 2 - part_begin
                    if active > 0:
                        row_y = tla.make_layout(
                            tla.make_shape(16, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                        )
                        row_c = tla.make_layout(
                            tla.make_shape(16, 128), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor
                        )
                        row_s = tla.make_layout(
                            tla.make_shape(16, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                        )
                        ub_y_f8 = tla.make_tensor(tla.recast_ptr(y + part_begin * 32, dtype=out_dtype), row_y)
                        ub_sy_half = tla.make_tensor(sy + part_begin * 8, row_s)
                        ub_act_half = tla.make_tensor(scratch + ((tile % 21) % 2) * 32 * 256 + row_offset * 256, row_c)
                        ub_gate_half = tla.make_tensor(
                            scratch + ((tile % 21) % 2) * 32 * 256 + row_offset * 256 + 128, row_c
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
                            for r in tla.range(active):
                                scale_word = v_zero
                                for chunk in tla.range_constexpr(2):
                                    col = chunk * 64
                                    a_reg = tla.get_tile(
                                        ub_act_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                    ).load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16))
                                    g_reg = tla.get_tile(
                                        ub_gate_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                    ).load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16))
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
                                    index = tla.where(m_lo, tla.full(lo_exp, tla.Int32), tla.full(hi_exp, tla.Int32))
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
                                        tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32),
                                    )
                                    word16 = tla.bitwise_or(byte_lo, tla.shift_left(byte_hi, 8))
                                    scale_word = tla.bitwise_or(scale_word, tla.shift_left(word16, chunk * 16))
                                sy_cell = tla.get_tile(ub_sy_half, tla.make_coord(r, 0), tla.make_shape(1, 1))
                                sy_cell.store(scale_word)
                    if part == 1 and total_rows > 0:
                        tla.set_flag(wr)
                        tla.wait_flag(wr)
                        out_y = tla.make_tensor(
                            gm_y.ptr + base_row * 768 + (tile % 24) * 32,
                            tla.make_layout(
                                tla.make_shape(total_rows, 32), tla.make_stride(768, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        src_y = tla.make_tensor(
                            y,
                            tla.make_layout(
                                tla.make_shape(total_rows, 32), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        out_s = tla.make_tensor(
                            gm_sy.ptr + base_row * 24 + tile % 24,
                            tla.make_layout(
                                tla.make_shape(total_rows, 1), tla.make_stride(24, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        src_s = tla.make_tensor(
                            sy,
                            tla.make_layout(
                                tla.make_shape(total_rows, 1), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        tla.copy(out_y, src_y)
                        tla.copy(out_s, src_s)
                    if part == 1:
                        tla.set_flag(done)
                    if part == 1:
                        tla.cross_core_set_flag(result_free, tla.pipes.VECTOR)
            tla.wait_flag(done)
            tla.wait_flag(empty0)
            tla.wait_flag(empty1)
            tla.wait_flag(empty_out0)
            tla.wait_flag(empty_out1)
            if tla.arch.sub_block_idx() == 0:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
            if tla.arch.sub_block_idx() == 0:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)


@tla.kernel
def grouped_situ_middle_kernel(
    gx: tla.Tensor,
    gs: tla.Tensor,
    gw: tla.Tensor,
    gsb: tla.Tensor,
    gm_y: tla.Tensor,
    gm_sy: tla.Tensor,
    route: tla.Tensor,
    cumulative: tla.Constexpr[bool],
    tile_rows: tla.Constexpr[int],
    resident_k_tiles: tla.Constexpr[int],
    cached_k_tiles: tla.Constexpr[int],
):
    tile_start = tla.arch.block_idx() * route.origin_shape[0] * 24 // 32
    tile_count = (tla.arch.block_idx() + 1) * route.origin_shape[0] * 24 // 32 - tile_start
    vector_rows = ((tile_rows + 31) // 32) * 16
    # Interleave four epilogue slices with weight unpacking on the vector cores.
    epilogue_start = 10 if tile_rows == 64 else 12
    slice_stride = 2 if tile_rows == 64 else 1
    # Partition each expert's 24 projection tiles across all 32 Cube cores.
    dt = tla.Float8E4M3FN
    st = tla.Float8E8M0
    la = tla.allocate((resident_k_tiles + 4) * tile_rows * 128, dt, tla.AddressSpace.l1, 512)
    las = tla.allocate(tile_rows * 112, st, tla.AddressSpace.l1, 512)
    lb = tla.allocate(2 * 4 * 32768, dt, tla.AddressSpace.l1, 512)
    lbs = tla.allocate(2 * 28 * 1024, st, tla.AddressSpace.l1, 512)
    aa = tla.allocate((cached_k_tiles + 2) * tile_rows * 128, dt, tla.AddressSpace.l0a, 1024)
    bb = tla.allocate(2 * 128 * 256, dt, tla.AddressSpace.l0b, 1024)
    cc = tla.allocate(2 * tile_rows * 256, tla.Float32, tla.AddressSpace.l0c, 1024)
    scratch = tla.allocate(2 * vector_rows * 256, tla.BFloat16, tla.AddressSpace.ub, 256)
    # Two weights are in flight on each scalar/vector pair.
    ready = tla.cross_flag("weight_ready", mode=4)
    free = tla.cross_flag("weight_free", mode=4)
    result = tla.cross_flag("projection_ready")
    result_free = tla.cross_flag("projection_free")
    with tla.cube():
        tail_ready = tla.flag("activation_tail_ready", tla.pipes.MTE2, tla.pipes.MTE1)
        input_ready = tla.flag("input_ready", tla.pipes.MTE2, tla.pipes.MTE1)
        input_free = tla.flag("input_free", tla.pipes.MTE1, tla.pipes.MTE2)
        staged = tla.flag("mx_staged", tla.pipes.MTE1, tla.pipes.CUBE)
        slot0 = tla.flag("mx_slot0", tla.pipes.CUBE, tla.pipes.MTE1)
        slot1 = tla.flag("mx_slot1", tla.pipes.CUBE, tla.pipes.MTE1)
        computed = tla.flag("computed", tla.pipes.CUBE, tla.pipes.FIX)
        cfree0 = tla.flag("c_free0", tla.pipes.FIX, tla.pipes.CUBE)
        cfree1 = tla.flag("c_free1", tla.pipes.FIX, tla.pipes.CUBE)
        ardy0 = tla.flag("a_stream_ready0", tla.pipes.MTE2, tla.pipes.MTE1)
        ardy1 = tla.flag("a_stream_ready1", tla.pipes.MTE2, tla.pipes.MTE1)
        afree0 = tla.flag("a_stream_free0", tla.pipes.MTE1, tla.pipes.MTE2)
        afree1 = tla.flag("a_stream_free1", tla.pipes.MTE1, tla.pipes.MTE2)
        ar = tla.make_layout_with_tag((tile_rows, 128), dt, tla.arch.zN)
        br = tla.make_layout_with_tag((128, 256), dt, tla.arch.nZ)
        scale_panel = tla.make_tensor(las, tla.make_layout_with_tag((tile_rows, 112), st, tla.arch.zZMxScale))
        scale_b = tla.make_layout_with_tag((4, 256), st, tla.arch.nNMxScale)
        scale_mem = tla.make_layout(tla.make_shape(28 * 1024), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        scale_ready = tla.flag("scale_prefetch", tla.pipes.MTE2, tla.pipes.MTE1)
        scale_empty0 = tla.flag("scale_empty0", tla.pipes.MTE1, tla.pipes.MTE2)
        scale_empty1 = tla.flag("scale_empty1", tla.pipes.MTE1, tla.pipes.MTE2)
        first_group = tile_start // 24
        last_group = (tile_start + tile_count - 1) // 24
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
        for wave in tla.range((maximum + tile_rows - 1) // tile_rows):
            tla.set_flag(afree0)
            tla.set_flag(afree1)
            tla.set_flag(slot0)
            tla.set_flag(slot1)
            tla.set_flag(input_free)
            tla.set_flag(cfree0)
            tla.set_flag(cfree1)
            prefetched = False
            tla.set_flag(scale_empty0)
            tla.set_flag(scale_empty1)
            prev = -1
            for turn in tla.range(tile_count):
                c = tla.make_tensor(
                    cc + (turn % 2) * tile_rows * 256,
                    tla.make_layout_with_tag((tile_rows, 256), tla.Float32, tla.arch.L0Clayout),
                )
                tile = tile_start + turn
                expert = tile // 24
                base_row = first_row + wave * tile_rows
                active = count0 - wave * tile_rows
                if expert != first_group:
                    base_row = first_row + count0 + wave * tile_rows
                    active = count1 - wave * tile_rows
                active = min(active, tile_rows)
                weight_tile = tile
                if active <= 0:
                    active = 1
                    base_row = 0
                refresh = expert != prev
                if refresh:
                    tla.wait_flag(input_free)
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
                    full_a = tla.make_tensor(
                        la, tla.make_layout_with_tag((tile_rows, resident_k_tiles * 128), dt, tla.arch.zN)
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
                        tla.make_tensor(tla.recast_ptr(gsb.ptr + weight_tile * 28 * 1024, dtype=tla.Int8), scale_mem),
                    )
                    tla.set_flag(input_ready)
                    tla.wait_flag(input_ready)
                if refresh:
                    tail_a = tla.make_tensor(
                        la, tla.make_layout_with_tag((tile_rows, resident_k_tiles * 128), dt, tla.arch.zN)
                    )
                    gtail = tla.make_tensor(
                        gx.ptr + base_row * 3584 + 256,
                        tla.make_layout(
                            tla.make_shape(active, resident_k_tiles * 128 - 256),
                            tla.make_stride(3584, 1),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    tla.copy(
                        tla.get_tile(
                            tail_a, tla.make_coord(0, 256), tla.make_shape(active, resident_k_tiles * 128 - 256)
                        ),
                        gtail,
                    )
                    tla.set_flag(tail_ready)
                if turn % 2 == 0:
                    tla.wait_flag(cfree0)
                else:
                    tla.wait_flag(cfree1)
                for batch_no in tla.range(7):
                    if batch_no == 3 and turn < tile_count - 1:
                        if turn % 2 == 0:
                            tla.wait_flag(scale_empty1)
                        else:
                            tla.wait_flag(scale_empty0)
                        tla.copy(
                            tla.make_tensor(
                                tla.recast_ptr(lbs + ((turn + 1) % 2) * 28 * 1024, dtype=tla.Int8), scale_mem
                            ),
                            tla.make_tensor(
                                tla.recast_ptr(gsb.ptr + (weight_tile + 1) * 28 * 1024, dtype=tla.Int8), scale_mem
                            ),
                        )
                        tla.set_flag(scale_ready)
                    epoch = turn * 7 + batch_no
                    for j in tla.range_constexpr(4):
                        k = batch_no * 4 + j
                        if k == 2 and refresh:
                            tla.wait_flag(tail_ready)
                        if j % 2 == 0 and k >= resident_k_tiles - 2 and k < 28 - 2:
                            ahead = k + 2
                            bank = (ahead // 2) % 2
                            if bank == 0:
                                tla.wait_flag(afree0)
                            else:
                                tla.wait_flag(afree1)
                            stream_src = tla.make_tensor(
                                gx.ptr + base_row * 3584 + ahead * 128,
                                tla.make_layout(
                                    tla.make_shape(active, 256), tla.make_stride(3584, 1), layoutTag=tla.arch.RowMajor
                                ),
                            )
                            stream_dst = tla.make_tensor(
                                la + (resident_k_tiles + bank * 2) * tile_rows * 128,
                                tla.make_layout_with_tag((tile_rows, 256), dt, tla.arch.zN),
                            )
                            tla.copy(
                                tla.tile_view(stream_dst, tla.make_shape(active, 256), tla.make_coord(0, 0)), stream_src
                            )
                            if bank == 0:
                                tla.set_flag(ardy0)
                            else:
                                tla.set_flag(ardy1)
                        apos = k
                        if k >= resident_k_tiles:
                            current_bank = (k // 2) % 2
                            apos = resident_k_tiles + current_bank * 2 + j % 2
                            if j % 2 == 0:
                                if current_bank == 0:
                                    tla.wait_flag(ardy0)
                                else:
                                    tla.wait_flag(ardy1)
                        if j % 2 == 0:
                            tla.wait_flag(slot0)
                        else:
                            tla.wait_flag(slot1)
                        a_bank = cached_k_tiles + j % 2
                        reuse = k < cached_k_tiles
                        if reuse:
                            a_bank = k - 0
                        a = tla.make_tensor(aa + a_bank * tile_rows * 128, ar)
                        b = tla.make_tensor(bb + (j % 2) * 128 * 256, br)
                        if refresh or not reuse:
                            tla.copy(
                                a,
                                tla.make_tensor(la + apos * tile_rows * 128, ar),
                                scale=tla.tile_view(scale_panel, tla.make_shape(tile_rows, 4), tla.make_coord(0, k)),
                            )
                        if j == 0:
                            tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=1)
                        elif j == 2:
                            tla.cross_core_wait_flag(ready, tla.pipes.MTE1, aiv_id=0)
                        tla.copy(
                            b,
                            tla.make_tensor(lb + ((epoch % 2) * 4 + j) * 32768, br),
                            scale=tla.make_tensor(lbs + ((turn % 2) * 28 + k) * 1024, scale_b),
                        )
                        if k >= resident_k_tiles and j % 2 == 1:
                            if (k // 2) % 2 == 0:
                                tla.set_flag(afree0)
                            else:
                                tla.set_flag(afree1)
                        if batch_no == 6 and j == 3:
                            if turn % 2 == 0:
                                tla.set_flag(scale_empty0)
                            else:
                                tla.set_flag(scale_empty1)
                            if turn == tile_count - 1 or tile % 24 == 23:
                                tla.set_flag(input_free)
                        if j == 1:
                            tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=1)
                        elif j == 3:
                            tla.cross_core_set_flag(free, tla.pipes.MTE1, aiv_id=0)
                        tla.set_flag(staged)
                        tla.wait_flag(staged)
                        tla.mmad_mx(c, a, b, init_c=(k == 0))
                        if j % 2 == 0:
                            tla.set_flag(slot0)
                        else:
                            tla.set_flag(slot1)
                prefetched = turn < tile_count - 1
                tla.set_flag(computed)
                tla.wait_flag(computed)
                if turn >= 2:
                    tla.cross_core_wait_flag(result_free, tla.pipes.FIX)
                split_dst = tla.make_tensor(
                    scratch + (turn % 2) * vector_rows * 256,
                    tla.make_layout(
                        tla.make_shape(vector_rows, 256), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor
                    ),
                )
                tla.copy(
                    split_dst,
                    tla.get_tile(c, tla.make_coord(0, 0), tla.make_shape(vector_rows, 256)),
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0),
                )
                tla.copy(
                    split_dst,
                    tla.get_tile(c, tla.make_coord(tile_rows - vector_rows, 0), tla.make_shape(vector_rows, 256)),
                    tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1),
                )
                if turn % 2 == 0:
                    tla.set_flag(cfree0)
                else:
                    tla.set_flag(cfree1)
                tla.cross_core_set_flag(result, tla.pipes.FIX)
            tla.wait_flag(cfree0)
            tla.wait_flag(cfree1)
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
        y = tla.allocate(vector_rows * 32, tla.Int32, tla.AddressSpace.ub, 256)
        sy = tla.allocate(vector_rows * 8, tla.Int32, tla.AddressSpace.ub, 256)
        pk = tla.allocate(2 * 32768, tla.Int8, tla.AddressSpace.ub, 256)
        ex = tla.allocate(2 * 32768, tla.Int8, tla.AddressSpace.ub, 256)
        pk_layout = tla.make_layout(tla.make_shape(32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        vector_layout = tla.make_layout(tla.make_shape(2 * 32768), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        transport = tla.make_layout_with_tag((4 * 128, 128), dt, tla.arch.zN)
        loaded0 = tla.flag("loaded0", tla.pipes.MTE2, tla.pipes.VECTOR)
        loaded1 = tla.flag("loaded1", tla.pipes.MTE2, tla.pipes.VECTOR)
        empty0 = tla.flag("empty0", tla.pipes.VECTOR, tla.pipes.MTE2)
        empty1 = tla.flag("empty1", tla.pipes.VECTOR, tla.pipes.MTE2)
        mapped = tla.flag("mapped", tla.pipes.VECTOR, tla.pipes.MTE3)
        empty_out0 = tla.flag("empty_out0", tla.pipes.MTE3, tla.pipes.VECTOR)
        wr = tla.flag("write", tla.pipes.VECTOR, tla.pipes.MTE3)
        done = tla.flag("done", tla.pipes.MTE3, tla.pipes.VECTOR)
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
                bounded = tla.max(exponent, tla.full(8, tla.Int32))
                bits = tla.shift_left(tla.sub(tla.full(262, tla.Int32), bounded), 23)
                bits = tla.where(tla.cmp(exponent, 0, "eq"), tla.full(0, tla.Int32), bits)
                bits = tla.where(tla.cmp(exponent, 255, "eq"), tla.full(0x7F810000, tla.Int32), bits)
                tla.tile_view(inverse_lut, tla.make_shape(64), tla.make_coord(j)).store(bits.bitcast(tla.Float32))
        tla.pipe_barrier(tla.pipes.ALL)
        first_group = tile_start // 24
        last_group = (tile_start + tile_count - 1) // 24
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
        for wave in tla.range((maximum + tile_rows - 1) // tile_rows):
            tla.set_flag(empty0)
            tla.set_flag(empty1)
            tla.set_flag(empty_out0)
            tla.set_flag(done)
            for step in tla.range((tile_count - 1) * 7 + epilogue_start + 3 * slice_stride + 1):
                if step < tile_count * 7:
                    tile_write = tile_start + step // 7
                    src_ptr = gw.ptr + ((tile_write * 7 + step % 7) * 2 + (1 - tla.arch.sub_block_idx())) * 32768
                    if step % 2 == 0:
                        tla.wait_flag(empty0)
                    else:
                        tla.wait_flag(empty1)
                    tla.copy(
                        tla.make_tensor(pk + (step % 2) * 32768, pk_layout),
                        tla.make_tensor(src_ptr, pk_layout),
                        cache_policy=tla.params.CachePolicy.DISABLE,
                    )
                    if step % 2 == 0:
                        tla.set_flag(loaded0)
                    else:
                        tla.set_flag(loaded1)
                if step > 0 and step <= tile_count * 7:
                    epoch = step - 1
                    ofs = epoch % 2
                    if ofs == 0:
                        tla.wait_flag(loaded0)
                        tla.wait_flag(empty_out0)
                    else:
                        tla.wait_flag(loaded1)
                        tla.wait_flag(empty_out0)
                    compressed = tla.make_tensor(pk + ofs * 32768, pk_layout)
                    expanded = tla.make_tensor(ex, vector_layout)
                    with tla.vec.func(mode="simd"):
                        for unit in tla.range(32768 // 256):
                            sv = tla.tile_view(compressed, tla.make_shape(256), tla.make_coord(unit)).load()
                            low = tla.bitwise_and(sv, tla.full(-100, tla.Int8))
                            high = tla.bitwise_or(
                                tla.shift_left(tla.bitwise_and(sv, tla.full(35, tla.Int8)), 2),
                                tla.shift_right(tla.bitwise_and(sv, tla.full(64, tla.Int8)), 2),
                            )
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord(unit * 2)).store(low)
                            tla.tile_view(expanded, tla.make_shape(256), tla.make_coord(unit * 2 + 1)).store(high)
                    if ofs == 0:
                        tla.set_flag(empty0)
                    else:
                        tla.set_flag(empty1)
                    tla.set_flag(mapped)
                    tla.wait_flag(mapped)
                    if epoch >= 2:
                        if tla.arch.sub_block_idx() == 0:
                            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
                        else:
                            tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
                    destination = lb + (ofs * 2 + (1 - tla.arch.sub_block_idx())) * 2 * 32768
                    tla.copy(
                        tla.make_tensor(destination, transport),
                        tla.make_tensor(tla.recast_ptr(ex, dtype=dt), transport),
                    )
                    if ofs == 0:
                        tla.set_flag(empty_out0)
                    else:
                        tla.set_flag(empty_out0)
                    if tla.arch.sub_block_idx() == 0:
                        tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=0)
                    else:
                        tla.cross_core_set_flag(ready, tla.pipes.MTE3, aiv_id=1)
                slice_step = (step - epilogue_start) % 7
                if step >= epilogue_start and slice_step <= 3 * slice_stride and slice_step % slice_stride == 0:
                    part = slice_step // slice_stride
                    tile = tile_start + (step - epilogue_start) // 7
                    if part == 0:
                        tla.cross_core_wait_flag(result, tla.pipes.VECTOR)
                    base_row = first_row + wave * tile_rows
                    active = count0 - wave * tile_rows
                    if tile // 24 != first_group:
                        base_row = first_row + count0 + wave * tile_rows
                        active = count1 - wave * tile_rows
                    active = min(active, tile_rows)
                    split = (active + 1) // 2
                    first_in_second = tile_rows - vector_rows
                    split = max(split, first_in_second)
                    split = min(split, vector_rows)
                    input_offset = 0
                    if tla.arch.sub_block_idx() == 1:
                        input_offset = split - first_in_second
                        active = active - split
                        base_row = base_row + split
                    elif active > split:
                        active = split
                    if part == 0:
                        tla.wait_flag(done)
                    total_rows = active
                    total_rows = max(total_rows, 0)
                    row_offset = total_rows * part // 4
                    active = total_rows * (part + 1) // 4 - row_offset
                    if active > 0:
                        row_y = tla.make_layout(
                            tla.make_shape(vector_rows, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor
                        )
                        row_c = tla.make_layout(
                            tla.make_shape(vector_rows, 128), tla.make_stride(256, 1), layoutTag=tla.arch.RowMajor
                        )
                        row_s = tla.make_layout(
                            tla.make_shape(vector_rows, 8), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                        )
                        ub_y_f8 = tla.make_tensor(tla.recast_ptr(y + row_offset * 32, dtype=out_dtype), row_y)
                        ub_sy_half = tla.make_tensor(sy + row_offset * 8, row_s)
                        ub_act_half = tla.make_tensor(
                            scratch + ((tile - tile_start) % 2) * vector_rows * 256 + (input_offset + row_offset) * 256,
                            row_c,
                        )
                        ub_gate_half = tla.make_tensor(
                            scratch
                            + ((tile - tile_start) % 2) * vector_rows * 256
                            + (input_offset + row_offset) * 256
                            + 128,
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
                            for r in tla.range(active):
                                scale_word = v_zero
                                for chunk in tla.range_constexpr(2):
                                    col = chunk * 64
                                    a_reg = tla.get_tile(
                                        ub_act_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                    ).load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16))
                                    g_reg = tla.get_tile(
                                        ub_gate_half, tla.make_coord(r, col), tla.make_shape(1, 64)
                                    ).load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16))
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
                                    index = tla.where(m_lo, tla.full(lo_exp, tla.Int32), tla.full(hi_exp, tla.Int32))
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
                                        tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK4_B32),
                                    )
                                    word16 = tla.bitwise_or(byte_lo, tla.shift_left(byte_hi, 8))
                                    scale_word = tla.bitwise_or(scale_word, tla.shift_left(word16, chunk * 16))
                                sy_cell = tla.get_tile(ub_sy_half, tla.make_coord(r, 0), tla.make_shape(1, 1))
                                sy_cell.store(scale_word)
                    if part == 3 and total_rows > 0:
                        tla.set_flag(wr)
                        tla.wait_flag(wr)
                        out_y = tla.make_tensor(
                            gm_y.ptr + base_row * 768 + (tile % 24) * 32,
                            tla.make_layout(
                                tla.make_shape(total_rows, 32), tla.make_stride(768, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        src_y = tla.make_tensor(
                            y,
                            tla.make_layout(
                                tla.make_shape(total_rows, 32), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        out_s = tla.make_tensor(
                            gm_sy.ptr + base_row * 24 + tile % 24,
                            tla.make_layout(
                                tla.make_shape(total_rows, 1), tla.make_stride(24, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        src_s = tla.make_tensor(
                            sy,
                            tla.make_layout(
                                tla.make_shape(total_rows, 1), tla.make_stride(8, 1), layoutTag=tla.arch.RowMajor
                            ),
                        )
                        tla.copy(out_y, src_y)
                        tla.copy(out_s, src_s)
                    if part == 3:
                        tla.set_flag(done)
                    if part == 3:
                        tla.cross_core_set_flag(result_free, tla.pipes.VECTOR)
            tla.wait_flag(done)
            tla.wait_flag(empty0)
            tla.wait_flag(empty1)
            tla.wait_flag(empty_out0)
            if tla.arch.sub_block_idx() == 0:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)
            if tla.arch.sub_block_idx() == 0:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_wait_flag(free, tla.pipes.MTE3, aiv_id=1)


def prepare_weight(weight):
    """Pack both W13 projections for the supported expert counts."""
    if (
        weight.ndim != 3
        or weight.shape[0] not in (14, 28)
        or weight.shape[1:] != (6144, 1792)
        or weight.dtype != torch.float4_e2m1fn_x2
    ):
        raise ValueError("expected stacked E2M1 weights with shape [14|28,6144,1792]")
    if torch_npu.get_npu_format(weight) in (29, 50):
        weight = torch_npu.npu_format_cast(weight, 2)
    raw = weight.view(torch.uint8)
    packed = torch.empty((weight.shape[0], 24, 28, 16384), dtype=torch.int8, device=weight.device)
    for group in range(weight.shape[0]):
        values = raw[group].reshape(2, 24, 128, 1792).transpose(0, 1).reshape(24, 256, 1792)
        low = ((values & 8) << 4) | ((values & 7) << 2)
        high = (values & 128) | ((values & 112) >> 2)
        stripes = (
            torch.stack((low, high), dim=-1).reshape(24, 256, 28, 4, 32).permute(0, 2, 3, 1, 4).reshape(24, 28, -1, 512)
        )
        left, right = stripes.split(256, dim=-1)
        packed[group].view(torch.uint8).copy_(
            (left | ((right & 140) >> 2) | ((right & 16) << 2)).reshape(24, 28, 16384)
        )
        if weight.shape[0] == 14:
            for tile_col in range(24):
                if (group * 24 + tile_col) % 21 == 10:
                    hvals = raw[group].reshape(2, 24, 2, 64, 1792)[:, tile_col].transpose(0, 1).reshape(2, 128, 1792)
                    hlow = ((hvals & 8) << 4) | ((hvals & 7) << 2)
                    hhigh = (hvals & 128) | ((hvals & 112) >> 2)
                    hstripes = (
                        torch.stack((hlow, hhigh), dim=-1)
                        .reshape(2, 128, 28, 4, 32)
                        .permute(0, 2, 3, 1, 4)
                        .reshape(2, 28, -1, 512)
                    )
                    hl, hr = hstripes.split(256, dim=-1)
                    packed[group, tile_col].view(torch.uint8).copy_(
                        (hl | ((hr & 140) >> 2) | ((hr & 16) << 2)).reshape(28, 16384)
                    )
    return packed


def prepare_weight_scale(scale):
    """Store the 32-value groups in the same projection order as the weights."""
    if (
        scale.ndim != 4
        or scale.shape[0] not in (14, 28)
        or scale.shape[1:] != (6144, 56, 2)
        or scale.dtype != torch.float8_e8m0fnu
    ):
        raise ValueError("expected E8M0 scales with shape [14|28,6144,56,2]")
    out_s = (
        scale.view(torch.uint8)
        .reshape(scale.shape[0], 2, 24, 8, 16, 28, 2, 2)
        .permute(0, 2, 5, 1, 3, 6, 4, 7)
        .contiguous()
        .view(torch.float8_e8m0fnu)
        .reshape(scale.shape[0], 24, 28, 1024)
    )
    if scale.shape[0] == 14:
        su8 = scale.view(torch.uint8).reshape(14, 2, 24, 2, 4, 16, 28, 2, 2)
        out_u8 = out_s.view(torch.uint8)
        for group in range(14):
            for tile_col in range(24):
                if (group * 24 + tile_col) % 21 == 10:
                    hs = su8[group, :, tile_col].permute(1, 4, 0, 2, 5, 3, 6).contiguous().reshape(28, 1024)
                    out_u8[group, tile_col].copy_(hs)
    return out_s


_COMPILED = {}


DECODE_ROWS = range(1, 2689)


def _decode_schedule(rows, experts=28):
    if experts == 14:
        tile_rows = min(((rows + 13) // 14 + 15) // 16 * 16, 96)
        if rows <= 13:
            use_deep_queues = rows >= 8
            return grouped_situ_multirow_kernel, (True, use_deep_queues, use_deep_queues, True)
        if rows <= 224:
            return grouped_situ_e14_m16_balanced_kernel, ()
        if tile_rows == 32:
            return grouped_situ_e14_m32_balanced_kernel, (32, 14, False, False, 3, 2, 9, 8192, 4096)
        if tile_rows == 48:
            return grouped_situ_e14_multirow_balanced_kernel, (48, 8, 20, True, 8192, 4096, 2, 9, False)
        if tile_rows == 64:
            return grouped_situ_e14_multirow_balanced_kernel, (64, 6, 22, True, 4096, 0, 2, 9, True)
        if tile_rows == 80:
            return grouped_situ_e14_multirow_balanced_kernel, (80, 4, 14, True, 2048, 0, 2, 10, False)
        return grouped_situ_e14_multirow_balanced_kernel, (96, 2, 8, True, 0, 0, 2, 10, True)
    if rows <= 28:
        return grouped_situ_multirow_kernel, (True,)
    if rows <= 448:
        return grouped_situ_multirow_kernel, (False,)
    if rows == 449:
        return grouped_situ_wider_decode_kernel, ()
    if rows <= 896:
        return grouped_situ_streamed_kernel, ()
    if rows <= 1344:
        return grouped_situ_middle_kernel, (48, 22, 8)
    if rows <= 1792:
        return grouped_situ_middle_kernel, (64, 20, 6)
    if rows <= 2240:
        return grouped_situ_middle_kernel, (80, 14, 4)
    return grouped_situ_middle_kernel, (96, 10, 3)


def run(x, x_scale, weight, weight_scale, group_list, group_list_type=1, beta=4.0, linear_beta=25.0):
    """Run a routed W13 projection on the caller's stream using prepared model weights."""
    m = x.shape[0]
    if m not in range(1, 4097) or x.shape != (m, 3584) or x.dtype != torch.float8_e4m3fn:
        raise ValueError("unsupported decode shape or E4M3 input dtype")
    if x_scale.shape != (m, 56, 2) or x_scale.dtype != torch.float8_e8m0fnu:
        raise ValueError("expected E8M0 input scales with shape [M,56,2]")
    if (
        weight.shape != (group_list.numel(), 24, 28, 16384)
        or weight.dtype != torch.int8
        or weight_scale.shape != (group_list.numel(), 24, 28, 1024)
        or weight_scale.dtype != torch.float8_e8m0fnu
    ):
        raise ValueError("prepare the model weights and their scales before running decode")
    if group_list.shape not in ((14,), (28,)) or group_list.dtype != torch.int64 or group_list_type not in (0, 1):
        raise ValueError("expected 14 or 28 int64 counts or cumulative endpoints")
    if beta != 4.0 or linear_beta != 25.0:
        raise ValueError("this decode kernel uses the model SiTU coefficients 4 and 25")
    if not x.is_contiguous() or any(
        t.device != x.device or not t.is_contiguous() for t in (x_scale, weight, weight_scale, group_list)
    ):
        raise ValueError("all tensors must be contiguous and on the same device")
    out = torch.empty((m, 3072), dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty((m, 48, 2), dtype=torch.float8_e8m0fnu, device=x.device)

    def bind(t, element_type=None):
        flat = t.reshape(-1)
        if element_type is None:
            return from_dlpack(flat, layout_tag=tla.arch.VectorLayout).mark_layout_dynamic()
        return from_dlpack(flat, layout_tag=tla.arch.VectorLayout, element_type=element_type).mark_layout_dynamic()

    args = [
        bind(x.view(torch.int8), tla.Float8E4M3FN),
        bind(x_scale.view(torch.int8), tla.Float8E8M0),
        bind(weight),
        bind(weight_scale.view(torch.int8), tla.Float8E8M0),
        bind(out.view(torch.int32)),
        bind(scale.reshape(-1).view(torch.int32)),
        bind(group_list),
    ]
    kernel, schedule = _decode_schedule(m, group_list.numel())
    key = (x.device, id(kernel), schedule, group_list_type)
    if key not in _COMPILED:
        _COMPILED[key] = tla.compile(kernel, *args, group_list_type == 0, *schedule, options="--npu-arch 3510")
    _COMPILED[key](*args, block_num=32, stream=torch.npu.current_stream(x.device).npu_stream)
    return out, scale
