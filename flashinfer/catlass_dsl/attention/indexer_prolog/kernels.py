"""CATLASS DSL device kernels for the Kimi-K3.1 indexer prologue.

This file is the JIT source identity for the implementation. Keep the
``@tla.kernel``, ``@tla.jit`` and ``@tla.extern`` definitions together until
source-closure hashing covers imported device modules.
"""

from __future__ import annotations

from dataclasses import dataclass

import catlass.tla as tla


HIDDEN = 7168
KW_WIDTH = 160
HEAD_DIM = 128
NUM_HEADS = 32
Q_LORA = 1536
MX_GROUP = 32
FP8_MAX = 448.0
LN_EPS = 1e-6
CACHE_SLOTS = 4096 * 128


_QHAD_FULL_BF16_SRC = r"""
#include <cstdint>
#include "kernel_operator.h"

constexpr AscendC::FixpipeConfig IPQW_CFG_ROW_MAJOR_UB = {
    AscendC::CO2Layout::ROW_MAJOR, true};

extern "C" {
__aicore__ __attribute__((always_inline)) void ipqw_qhad_full(
    uint64_t a_gm, uint64_t b_gm, uint64_t a_l1, uint64_t b_l1,
    uint64_t a_l0, uint64_t b_l0, uint64_t c_l0, uint64_t ub) {
  using namespace AscendC;
  constexpr int32_t M = 128;
  constexpr int32_t N = 128;
  constexpr int32_t K = 128;

  GlobalTensor<bfloat16_t> srcA;
  GlobalTensor<bfloat16_t> srcB;
  srcA.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(a_gm), M * K);
  srcB.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(b_gm), K * N);
  LocalTensor<bfloat16_t> aL1(
      TPosition::A1, static_cast<uint32_t>(a_l1), M * K);
  LocalTensor<bfloat16_t> bL1(
      TPosition::B1, static_cast<uint32_t>(b_l1), K * N);
  LocalTensor<bfloat16_t> aL0(
      TPosition::A2, static_cast<uint32_t>(a_l0), M * K);
  LocalTensor<bfloat16_t> bL0(
      TPosition::B2, static_cast<uint32_t>(b_l0), K * N);
  LocalTensor<float> cL0(
      TPosition::CO1, static_cast<uint32_t>(c_l0), M * N);
  LocalTensor<float> ubF(
      TPosition::VECCALC, static_cast<uint32_t>(ub), M * N);

  Nd2NzParams ap0;
  ap0.ndNum = 1;
  ap0.nValue = M;
  ap0.dValue = K;
  ap0.srcNdMatrixStride = 0;
  ap0.srcDValue = K;
  ap0.dstNzC0Stride = M;
  ap0.dstNzNStride = 1;
  ap0.dstNzMatrixStride = 0;
  DataCopy(aL1, srcA, ap0);

  Nd2NzParams bp0;
  bp0.ndNum = 1;
  bp0.nValue = K;
  bp0.dValue = N;
  bp0.srcNdMatrixStride = 0;
  bp0.srcDValue = N;
  bp0.dstNzC0Stride = K;
  bp0.dstNzNStride = 1;
  bp0.dstNzMatrixStride = 0;
  DataCopy(bL1, srcB, bp0);

  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

  LoadData2DParamsV2 ap1;
  ap1.mStartPosition = 0;
  ap1.kStartPosition = 0;
  ap1.mStep = M / 16;
  ap1.kStep = K / 16;
  ap1.srcStride = 8;
  ap1.dstStride = 8;
  ap1.ifTranspose = false;
  LoadData(aL0, aL1, ap1);

  LoadData2DParamsV2 bp1;
  bp1.mStartPosition = 0;
  bp1.kStartPosition = 0;
  bp1.mStep = K / 16;
  bp1.kStep = N / 16;
  bp1.srcStride = 8;
  bp1.dstStride = 8;
  bp1.ifTranspose = true;
  LoadData(bL0, bL1, bp1);

  SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
  WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

  MmadParams mp;
  mp.m = M;
  mp.n = N;
  mp.k = K;
  mp.unitFlag = 3;
  mp.cmatrixInitVal = true;
  mp.cmatrixSource = false;
  mp.disableGemv = true;
  Mmad(cL0, aL0, bL0, mp);

  SetFlag<HardEvent::M_FIX>(EVENT_ID0);
  WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

  FixpipeParamsC310<CO2Layout::ROW_MAJOR> fp;
  fp.nSize = N;
  fp.mSize = M;
  fp.srcStride = N;
  fp.dstStride = N;
  fp.unitFlag = 3;
  fp.dualDstCtl = 1;
  fp.subBlockId = 0;
  Fixpipe<float, float, IPQW_CFG_ROW_MAJOR_UB>(ubF, cL0, fp);
  PipeBarrier<PIPE_FIX>();
}
}
"""


@tla.extern(source=_QHAD_FULL_BF16_SRC, name="ipqw_qhad_full")
def _ipqw_qhad_full(
    a_gm: tla.Pointer[tla.BFloat16, tla.AddressSpace.gm],
    b_gm: tla.Pointer[tla.BFloat16, tla.AddressSpace.gm],
    a_l1: tla.Pointer[tla.BFloat16, tla.AddressSpace.l1],
    b_l1: tla.Pointer[tla.BFloat16, tla.AddressSpace.l1],
    a_l0: tla.Pointer[tla.BFloat16, tla.AddressSpace.l0a],
    b_l0: tla.Pointer[tla.BFloat16, tla.AddressSpace.l0b],
    c_l0: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
    ub: tla.Pointer[tla.Float32, tla.AddressSpace.ub],
) -> None: ...


_KPOST_FULL_BF16_SRC = r"""
#include <cstdint>
#include "kernel_operator.h"

extern "C" {
__aicore__ __attribute__((always_inline)) void ipqw_kpost_full(
    uint64_t a_gm, uint64_t b_gm, uint64_t a_l1, uint64_t b_l1,
    uint64_t a_l0, uint64_t b_l0, uint64_t c_l0) {
  using namespace AscendC;
  constexpr int32_t M = 16;
  constexpr int32_t N = 128;
  constexpr int32_t K = 128;

  GlobalTensor<bfloat16_t> srcA;
  GlobalTensor<bfloat16_t> srcB;
  srcA.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(a_gm), M * K);
  srcB.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(b_gm), K * N);
  LocalTensor<bfloat16_t> aL1(
      TPosition::A1, static_cast<uint32_t>(a_l1), M * K);
  LocalTensor<bfloat16_t> bL1(
      TPosition::B1, static_cast<uint32_t>(b_l1), K * N);
  LocalTensor<bfloat16_t> aL0(
      TPosition::A2, static_cast<uint32_t>(a_l0), M * K);
  LocalTensor<bfloat16_t> bL0(
      TPosition::B2, static_cast<uint32_t>(b_l0), K * N);
  LocalTensor<float> cL0(
      TPosition::CO1, static_cast<uint32_t>(c_l0), M * N);

  Nd2NzParams ap0;
  ap0.ndNum = 1;
  ap0.nValue = M;
  ap0.dValue = K;
  ap0.srcNdMatrixStride = 0;
  ap0.srcDValue = K;
  ap0.dstNzC0Stride = M;
  ap0.dstNzNStride = 1;
  ap0.dstNzMatrixStride = 0;
  DataCopy(aL1, srcA, ap0);

  Nd2NzParams bp0;
  bp0.ndNum = 1;
  bp0.nValue = K;
  bp0.dValue = N;
  bp0.srcNdMatrixStride = 0;
  bp0.srcDValue = N;
  bp0.dstNzC0Stride = K;
  bp0.dstNzNStride = 1;
  bp0.dstNzMatrixStride = 0;
  DataCopy(bL1, srcB, bp0);

  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

  LoadData2DParamsV2 ap1;
  ap1.mStartPosition = 0;
  ap1.kStartPosition = 0;
  ap1.mStep = M / 16;
  ap1.kStep = K / 16;
  ap1.srcStride = 1;
  ap1.dstStride = 1;
  ap1.ifTranspose = false;
  LoadData(aL0, aL1, ap1);

  LoadData2DParamsV2 bp1;
  bp1.mStartPosition = 0;
  bp1.kStartPosition = 0;
  bp1.mStep = K / 16;
  bp1.kStep = N / 16;
  bp1.srcStride = 8;
  bp1.dstStride = 8;
  bp1.ifTranspose = true;
  LoadData(bL0, bL1, bp1);

  SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
  WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

  MmadParams mp;
  mp.m = M;
  mp.n = N;
  mp.k = K;
  mp.unitFlag = 3;
  mp.cmatrixInitVal = true;
  mp.cmatrixSource = false;
  mp.disableGemv = true;
  Mmad(cL0, aL0, bL0, mp);
  PipeBarrier<PIPE_M>();
}
}
"""


@tla.extern(source=_KPOST_FULL_BF16_SRC, name="ipqw_kpost_full")
def _ipqw_kpost_full(
    a_gm: tla.Pointer[tla.BFloat16, tla.AddressSpace.gm],
    b_gm: tla.Pointer[tla.BFloat16, tla.AddressSpace.gm],
    a_l1: tla.Pointer[tla.BFloat16, tla.AddressSpace.l1],
    b_l1: tla.Pointer[tla.BFloat16, tla.AddressSpace.l1],
    a_l0: tla.Pointer[tla.BFloat16, tla.AddressSpace.l0a],
    b_l0: tla.Pointer[tla.BFloat16, tla.AddressSpace.l0b],
    c_l0: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
) -> None: ...


@dataclass(frozen=True)
class MatmulTiling:
    l1_tm: tla.Constexpr[int] = 32
    l1_tn: tla.Constexpr[int] = 128
    l1_tk: tla.Constexpr[int] = 64
    l0_tm: tla.Constexpr[int] = 32
    l0_tn: tla.Constexpr[int] = 128
    l0_tk: tla.Constexpr[int] = 32
    b_row_major: tla.Constexpr[int] = 0


@dataclass(frozen=True)
class MxTiling:
    tm: tla.Constexpr[int] = 32
    tn: tla.Constexpr[int] = 128
    tk: tla.Constexpr[int] = 128


@tla.kernel
def q_projection_mx_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_sa: tla.Tensor,
    gm_sb: tla.Tensor,
    gm_c: tla.Tensor,
    _tiling: tla.Constexpr[MxTiling],
) -> None:
    """Q[C=MxN] = MXFP8(A[MxK]) @ MXFP8(B[KxN])."""
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    tm = _tiling.tm
    tn = _tiling.tn
    tk = _tiling.tk
    sk = tk // MX_GROUP
    m = gm_a.origin_shape[0]
    n = gm_b.origin_shape[1]
    k_tiles = (gm_a.origin_shape[1] + tk - 1) // tk
    grid_m = (m + tm - 1) // tm
    grid_n = (n + tn - 1) // tn
    total_blocks = grid_m * grid_n

    ab_ready = tla.flag("q_ab_ready", tla.pipes.MTE2, tla.pipes.MTE1)
    l0_ready = tla.flag("q_l0_ready", tla.pipes.MTE1, tla.pipes.CUBE)
    l1_free = tla.flag("q_l1_free", tla.pipes.MTE1, tla.pipes.MTE2)
    l0_free = tla.flag("q_l0_free", tla.pipes.CUBE, tla.pipes.MTE1)

    l1a = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l1, 512)
    l1sa = tla.allocate(tm * sk, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb = tla.allocate(sk * tn, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(tm * tn, tla.Float32, tla.AddressSpace.l0c, 1024)

    with tla.cube():
        block_range = tla.range(
            tla.arch.block_idx(), total_blocks, tla.arch.block_num()
        )
        for block_linear in block_range:
            block_row = block_linear // grid_n
            block_col = block_linear % grid_n
            gm_c_t = tla.tile_view(
                gm_c,
                tla.make_shape(tm, tn),
                tla.make_coord(block_row, block_col),
            )
            t_l0c = tla.make_tensor_like(l0c, gm_c_t)
            tla.set_flag(l1_free)
            tla.set_flag(l0_free)
            for kk in tla.range(0, k_tiles, 1):
                gm_a_t = tla.tile_view(
                    gm_a,
                    tla.make_shape(tm, tk),
                    tla.make_coord(block_row, kk),
                )
                gm_b_t = tla.tile_view(
                    gm_b,
                    tla.make_shape(tk, tn),
                    tla.make_coord(kk, block_col),
                )
                gm_sa_t = tla.tile_view(
                    gm_sa,
                    tla.make_shape(tm, sk),
                    tla.make_coord(block_row, kk),
                )
                gm_sb_t = tla.tile_view(
                    gm_sb,
                    tla.make_shape(sk, tn),
                    tla.make_coord(kk, block_col),
                )
                m_valid = gm_a_t.origin_shape[0]
                n_valid = gm_b_t.origin_shape[1]
                k_valid = gm_a_t.origin_shape[1]
                k_l0 = (k_valid + 63) // 64 * 64
                a_tag = (
                    tla.arch.zN
                    if gm_a_t.layout_tag in ("RowMajor", "zN")
                    else tla.arch.nZ
                )
                b_tag = (
                    tla.arch.nZ
                    if gm_b_t.layout_tag in ("ColumnMajor", "nZ")
                    else tla.arch.zN
                )
                t_l1a = tla.make_tensor(
                    l1a,
                    tla.make_layout_with_tag((m_valid, k_l0), dtype_a, a_tag),
                )
                t_l1b = tla.make_tensor(
                    l1b,
                    tla.make_layout_with_tag((k_l0, n_valid), dtype_b, b_tag),
                )
                t_l1sa = tla.make_tensor_like(l1sa, gm_sa_t, tla.arch.zZMxScale)
                t_l1sb = tla.make_tensor_like(l1sb, gm_sb_t, tla.arch.nNMxScale)
                tla.wait_flag(l1_free)
                tla.copy(
                    tla.tile_view(
                        t_l1a,
                        tla.make_shape(m_valid, k_valid),
                        tla.make_coord(0, 0),
                    ),
                    gm_a_t,
                )
                tla.copy(
                    tla.tile_view(
                        t_l1b,
                        tla.make_shape(k_valid, n_valid),
                        tla.make_coord(0, 0),
                    ),
                    gm_b_t,
                )
                tla.copy(t_l1sa, gm_sa_t)
                tla.copy(t_l1sb, gm_sb_t)
                if k_l0 > k_valid:
                    tla.get_tile(
                        t_l1a,
                        tla.make_coord(0, k_valid),
                        tla.make_shape(m_valid, k_l0 - k_valid),
                    ).fill(0)
                    tla.get_tile(
                        t_l1b,
                        tla.make_coord(k_valid, 0),
                        tla.make_shape(k_l0 - k_valid, n_valid),
                    ).fill(0)
                tla.set_flag(ab_ready)
                tla.wait_flag(ab_ready)
                t_l0a = tla.make_tensor_like(l0a, t_l1a, tla.arch.zN)
                t_l0b = tla.make_tensor_like(l0b, t_l1b, tla.arch.nZ)
                tla.wait_flag(l0_free)
                tla.copy(t_l0a, t_l1a, scale=t_l1sa)
                tla.copy(t_l0b, t_l1b, scale=t_l1sb)
                tla.set_flag(l1_free)
                tla.set_flag(l0_ready)
                tla.wait_flag(l0_ready)
                unit_flag = 0b11 if kk == k_tiles - 1 else 0b10
                tla.mmad_mx(
                    t_l0c,
                    t_l0a,
                    t_l0b,
                    init_c=(kk == 0),
                    unit_flag=unit_flag,
                )
                tla.set_flag(l0_free)
            tla.wait_flag(l1_free)
            tla.wait_flag(l0_free)
            tla.copy(
                gm_c_t,
                t_l0c,
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )


@tla.kernel(auto_sync="v0")
def q_projection_mx_pipelined_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_sa: tla.Tensor,
    gm_sb: tla.Tensor,
    gm_c: tla.Tensor,
) -> None:
    """T=32 Q MXFP8 projection with two-stage L1/L0 prefetch."""
    tm = 32
    tn = 128
    tk = 128
    sk = tk // MX_GROUP
    k_tiles = Q_LORA // tk
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    head = tla.arch.block_idx()

    l1a0 = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l1, 512)
    l1b0 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l1, 512)
    l1sa0 = tla.allocate(tm * sk, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb0 = tla.allocate(sk * tn, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1a1 = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l1, 512)
    l1b1 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l1, 512)
    l1sa1 = tla.allocate(tm * sk, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb1 = tla.allocate(sk * tn, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a0 = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b0 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l0b, 1024)
    l0a1 = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b1 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(tm * tn, tla.Float32, tla.AddressSpace.l0c, 1024)

    t_l1a0 = tla.make_tensor(
        l1a0, tla.make_layout_with_tag((tm, tk), dtype_a, tla.arch.zN)
    )
    t_l1b0 = tla.make_tensor(
        l1b0, tla.make_layout_with_tag((tk, tn), dtype_b, tla.arch.nZ)
    )
    t_l1sa0 = tla.make_tensor(
        l1sa0,
        tla.make_layout_with_tag((tm, sk), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    t_l1sb0 = tla.make_tensor(
        l1sb0,
        tla.make_layout_with_tag((sk, tn), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    t_l1a1 = tla.make_tensor(
        l1a1, tla.make_layout_with_tag((tm, tk), dtype_a, tla.arch.zN)
    )
    t_l1b1 = tla.make_tensor(
        l1b1, tla.make_layout_with_tag((tk, tn), dtype_b, tla.arch.nZ)
    )
    t_l1sa1 = tla.make_tensor(
        l1sa1,
        tla.make_layout_with_tag((tm, sk), tla.Float8E8M0, tla.arch.zZMxScale),
    )
    t_l1sb1 = tla.make_tensor(
        l1sb1,
        tla.make_layout_with_tag((sk, tn), tla.Float8E8M0, tla.arch.nNMxScale),
    )
    t_l0a0 = tla.make_tensor_like(l0a0, t_l1a0, tla.arch.zN)
    t_l0b0 = tla.make_tensor_like(l0b0, t_l1b0, tla.arch.nZ)
    t_l0a1 = tla.make_tensor_like(l0a1, t_l1a1, tla.arch.zN)
    t_l0b1 = tla.make_tensor_like(l0b1, t_l1b1, tla.arch.nZ)

    with tla.cube():
        gm_c_t = tla.tile_view(
            gm_c, tla.make_shape(tm, tn), tla.make_coord(0, head)
        )
        t_l0c = tla.make_tensor_like(l0c, gm_c_t, tla.arch.L0Clayout)
        gm_a0 = tla.tile_view(
            gm_a, tla.make_shape(tm, tk), tla.make_coord(0, 0)
        )
        gm_b0 = tla.tile_view(
            gm_b, tla.make_shape(tk, tn), tla.make_coord(0, head)
        )
        gm_sa0 = tla.tile_view(
            gm_sa, tla.make_shape(tm, sk), tla.make_coord(0, 0)
        )
        gm_sb0 = tla.tile_view(
            gm_sb, tla.make_shape(sk, tn), tla.make_coord(0, head)
        )
        tla.copy(t_l1a0, gm_a0)
        tla.copy(t_l1b0, gm_b0)
        tla.copy(t_l1sa0, gm_sa0)
        tla.copy(t_l1sb0, gm_sb0)
        tla.copy(t_l0a0, t_l1a0, scale=t_l1sa0)
        tla.copy(t_l0b0, t_l1b0, scale=t_l1sb0)

        for pair in tla.range(0, k_tiles // 2, 1):
            even = pair * 2
            odd = even + 1
            gm_a1 = tla.tile_view(
                gm_a, tla.make_shape(tm, tk), tla.make_coord(0, odd)
            )
            gm_b1 = tla.tile_view(
                gm_b, tla.make_shape(tk, tn), tla.make_coord(odd, head)
            )
            gm_sa1 = tla.tile_view(
                gm_sa, tla.make_shape(tm, sk), tla.make_coord(0, odd)
            )
            gm_sb1 = tla.tile_view(
                gm_sb, tla.make_shape(sk, tn), tla.make_coord(odd, head)
            )
            tla.copy(t_l1a1, gm_a1)
            tla.copy(t_l1b1, gm_b1)
            tla.copy(t_l1sa1, gm_sa1)
            tla.copy(t_l1sb1, gm_sb1)
            tla.copy(t_l0a1, t_l1a1, scale=t_l1sa1)
            tla.copy(t_l0b1, t_l1b1, scale=t_l1sb1)
            tla.mmad_mx(
                t_l0c,
                t_l0a0,
                t_l0b0,
                init_c=(even == 0),
                unit_flag=0b10,
            )
            if even + 2 < k_tiles:
                nxt = odd + 1
                gm_a_next = tla.tile_view(
                    gm_a, tla.make_shape(tm, tk), tla.make_coord(0, nxt)
                )
                gm_b_next = tla.tile_view(
                    gm_b, tla.make_shape(tk, tn), tla.make_coord(nxt, head)
                )
                gm_sa_next = tla.tile_view(
                    gm_sa, tla.make_shape(tm, sk), tla.make_coord(0, nxt)
                )
                gm_sb_next = tla.tile_view(
                    gm_sb, tla.make_shape(sk, tn), tla.make_coord(nxt, head)
                )
                tla.copy(t_l1a0, gm_a_next)
                tla.copy(t_l1b0, gm_b_next)
                tla.copy(t_l1sa0, gm_sa_next)
                tla.copy(t_l1sb0, gm_sb_next)
                tla.copy(t_l0a0, t_l1a0, scale=t_l1sa0)
                tla.copy(t_l0b0, t_l1b0, scale=t_l1sb0)
            tla.mmad_mx(
                t_l0c,
                t_l0a1,
                t_l0b1,
                init_c=False,
                unit_flag=0b11 if odd == k_tiles - 1 else 0b10,
            )
        tla.copy(
            gm_c_t,
            t_l0c,
            tla.params.CopyL0C2DstParams(unit_flag=0b11),
        )


@tla.kernel(auto_sync="v0")
def q_projection_mx_resident_a_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_sa: tla.Tensor,
    gm_sb: tla.Tensor,
    gm_c: tla.Tensor,
    _tm: tla.Constexpr[int],
    _heads_per_block: tla.Constexpr[int],
) -> None:
    """Q projection with resident A reused by two adjacent heads."""
    tm = _tm
    tn = 128
    tk = 128
    sk = tk // MX_GROUP
    k_tiles = Q_LORA // tk
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    block_idx = tla.arch.block_idx()

    l1a = tla.allocate(
        tm * Q_LORA, dtype_a, tla.AddressSpace.l1, 512
    )
    l1sa = tla.allocate(
        tm * (Q_LORA // MX_GROUP),
        tla.Float8E8M0,
        tla.AddressSpace.l1,
        512,
    )
    l1b0 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l1, 512)
    l1sb0 = tla.allocate(sk * tn, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1b1 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l1, 512)
    l1sb1 = tla.allocate(sk * tn, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a0 = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b0 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l0b, 1024)
    l0a1 = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b1 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(tm * tn, tla.Float32, tla.AddressSpace.l0c, 1024)

    t_l1a = tla.make_tensor(
        l1a,
        tla.make_layout_with_tag(
            (tm, Q_LORA), dtype_a, tla.arch.zN
        ),
    )
    t_l1sa = tla.make_tensor(
        l1sa,
        tla.make_layout_with_tag(
            (tm, Q_LORA // MX_GROUP),
            tla.Float8E8M0,
            tla.arch.zZMxScale,
        ),
    )
    t_l1b0 = tla.make_tensor(
        l1b0, tla.make_layout_with_tag((tk, tn), dtype_b, tla.arch.nZ)
    )
    t_l1sb0 = tla.make_tensor(
        l1sb0,
        tla.make_layout_with_tag(
            (sk, tn), tla.Float8E8M0, tla.arch.nNMxScale
        ),
    )
    t_l1b1 = tla.make_tensor(
        l1b1, tla.make_layout_with_tag((tk, tn), dtype_b, tla.arch.nZ)
    )
    t_l1sb1 = tla.make_tensor(
        l1sb1,
        tla.make_layout_with_tag(
            (sk, tn), tla.Float8E8M0, tla.arch.nNMxScale
        ),
    )

    with tla.cube():
        gm_a_full = tla.tile_view(
            gm_a,
            tla.make_shape(tm, Q_LORA),
            tla.make_coord(0, 0),
        )
        gm_sa_full = tla.tile_view(
            gm_sa,
            tla.make_shape(tm, Q_LORA // MX_GROUP),
            tla.make_coord(0, 0),
        )
        tla.copy(t_l1a, gm_a_full)
        tla.copy(t_l1sa, gm_sa_full)

        for local_head in tla.range(0, _heads_per_block, 1):
            head = block_idx * _heads_per_block + local_head
            gm_c_t = tla.tile_view(
                gm_c, tla.make_shape(tm, tn), tla.make_coord(0, head)
            )
            t_l0c = tla.make_tensor_like(
                l0c, gm_c_t, tla.arch.L0Clayout
            )
            gm_b0 = tla.tile_view(
                gm_b,
                tla.make_shape(tk, tn),
                tla.make_coord(0, head),
            )
            gm_sb0 = tla.tile_view(
                gm_sb,
                tla.make_shape(sk, tn),
                tla.make_coord(0, head),
            )
            tla.copy(t_l1b0, gm_b0)
            tla.copy(t_l1sb0, gm_sb0)

            l1a0 = tla.tile_view(
                t_l1a,
                tla.make_shape(tm, tk),
                tla.make_coord(0, 0),
            )
            l1sa0 = tla.tile_view(
                t_l1sa,
                tla.make_shape(tm, sk),
                tla.make_coord(0, 0),
            )
            t_l0a0 = tla.make_tensor_like(l0a0, l1a0, tla.arch.zN)
            t_l0b0 = tla.make_tensor_like(l0b0, t_l1b0, tla.arch.nZ)
            tla.copy(t_l0a0, l1a0, scale=l1sa0)
            tla.copy(t_l0b0, t_l1b0, scale=t_l1sb0)

            for pair in tla.range(0, k_tiles // 2, 1):
                even = pair * 2
                odd = even + 1
                gm_b1 = tla.tile_view(
                    gm_b,
                    tla.make_shape(tk, tn),
                    tla.make_coord(odd, head),
                )
                gm_sb1 = tla.tile_view(
                    gm_sb,
                    tla.make_shape(sk, tn),
                    tla.make_coord(odd, head),
                )
                tla.copy(t_l1b1, gm_b1)
                tla.copy(t_l1sb1, gm_sb1)
                l1a1 = tla.tile_view(
                    t_l1a,
                    tla.make_shape(tm, tk),
                    tla.make_coord(0, odd),
                )
                l1sa1 = tla.tile_view(
                    t_l1sa,
                    tla.make_shape(tm, sk),
                    tla.make_coord(0, odd),
                )
                t_l0a1 = tla.make_tensor_like(l0a1, l1a1, tla.arch.zN)
                t_l0b1 = tla.make_tensor_like(l0b1, t_l1b1, tla.arch.nZ)
                tla.copy(t_l0a1, l1a1, scale=l1sa1)
                tla.copy(t_l0b1, t_l1b1, scale=t_l1sb1)
                tla.mmad_mx(
                    t_l0c,
                    t_l0a0,
                    t_l0b0,
                    init_c=(even == 0),
                    unit_flag=0b10,
                )
                if even + 2 < k_tiles:
                    nxt = odd + 1
                    gm_b_next = tla.tile_view(
                        gm_b,
                        tla.make_shape(tk, tn),
                        tla.make_coord(nxt, head),
                    )
                    gm_sb_next = tla.tile_view(
                        gm_sb,
                        tla.make_shape(sk, tn),
                        tla.make_coord(nxt, head),
                    )
                    tla.copy(t_l1b0, gm_b_next)
                    tla.copy(t_l1sb0, gm_sb_next)
                    l1a_next = tla.tile_view(
                        t_l1a,
                        tla.make_shape(tm, tk),
                        tla.make_coord(0, nxt),
                    )
                    l1sa_next = tla.tile_view(
                        t_l1sa,
                        tla.make_shape(tm, sk),
                        tla.make_coord(0, nxt),
                    )
                    tla.copy(t_l0a0, l1a_next, scale=l1sa_next)
                    tla.copy(t_l0b0, t_l1b0, scale=t_l1sb0)
                tla.mmad_mx(
                    t_l0c,
                    t_l0a1,
                    t_l0b1,
                    init_c=False,
                    unit_flag=0b11
                    if odd == k_tiles - 1
                    else 0b10,
                )
            tla.copy(
                gm_c_t,
                t_l0c,
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )


@tla.kernel(auto_sync="v0")
def q_projection_mx_resident_a_tiled_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_sa: tla.Tensor,
    gm_sb: tla.Tensor,
    gm_c: tla.Tensor,
    _tiling: tla.Constexpr[MxTiling],
) -> None:
    """Q projection with a resident A tile and alternating B/L0 stages."""
    tm = _tiling.tm
    tn = _tiling.tn
    tk = 128
    sk = tk // MX_GROUP
    k_tiles = Q_LORA // tk
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    m = gm_a.origin_shape[0]
    n = gm_b.origin_shape[1]
    grid_n = (n + tn - 1) // tn
    total_blocks = ((m + tm - 1) // tm) * grid_n

    l1a = tla.allocate(
        tm * Q_LORA, dtype_a, tla.AddressSpace.l1, 512
    )
    l1sa = tla.allocate(
        tm * (Q_LORA // MX_GROUP),
        tla.Float8E8M0,
        tla.AddressSpace.l1,
        512,
    )
    l1b0 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l1, 512)
    l1sb0 = tla.allocate(sk * tn, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1b1 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l1, 512)
    l1sb1 = tla.allocate(sk * tn, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a0 = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b0 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l0b, 1024)
    l0a1 = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b1 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(tm * tn, tla.Float32, tla.AddressSpace.l0c, 1024)

    t_l1a = tla.make_tensor(
        l1a,
        tla.make_layout_with_tag(
            (tm, Q_LORA), dtype_a, tla.arch.zN
        ),
    )
    t_l1sa = tla.make_tensor(
        l1sa,
        tla.make_layout_with_tag(
            (tm, Q_LORA // MX_GROUP),
            tla.Float8E8M0,
            tla.arch.zZMxScale,
        ),
    )
    t_l1b0 = tla.make_tensor(
        l1b0, tla.make_layout_with_tag((tk, tn), dtype_b, tla.arch.nZ)
    )
    t_l1sb0 = tla.make_tensor(
        l1sb0,
        tla.make_layout_with_tag(
            (sk, tn), tla.Float8E8M0, tla.arch.nNMxScale
        ),
    )
    t_l1b1 = tla.make_tensor(
        l1b1, tla.make_layout_with_tag((tk, tn), dtype_b, tla.arch.nZ)
    )
    t_l1sb1 = tla.make_tensor(
        l1sb1,
        tla.make_layout_with_tag(
            (sk, tn), tla.Float8E8M0, tla.arch.nNMxScale
        ),
    )

    with tla.cube():
        for block_linear in tla.range(
            tla.arch.block_idx(), total_blocks, tla.arch.block_num()
        ):
            block_row = block_linear // grid_n
            block_col = block_linear % grid_n
            gm_a_full = tla.tile_view(
                gm_a,
                tla.make_shape(tm, Q_LORA),
                tla.make_coord(block_row, 0),
            )
            gm_sa_full = tla.tile_view(
                gm_sa,
                tla.make_shape(tm, Q_LORA // MX_GROUP),
                tla.make_coord(block_row, 0),
            )
            gm_c_t = tla.tile_view(
                gm_c,
                tla.make_shape(tm, tn),
                tla.make_coord(block_row, block_col),
            )
            m_valid = gm_a_full.origin_shape[0]
            tla.copy(
                tla.tile_view(
                    t_l1a,
                    tla.make_shape(m_valid, Q_LORA),
                    tla.make_coord(0, 0),
                ),
                gm_a_full,
            )
            tla.copy(
                tla.tile_view(
                    t_l1sa,
                    tla.make_shape(m_valid, Q_LORA // MX_GROUP),
                    tla.make_coord(0, 0),
                ),
                gm_sa_full,
            )

            gm_b0 = tla.tile_view(
                gm_b,
                tla.make_shape(tk, tn),
                tla.make_coord(0, block_col),
            )
            gm_sb0 = tla.tile_view(
                gm_sb,
                tla.make_shape(sk, tn),
                tla.make_coord(0, block_col),
            )
            tla.copy(t_l1b0, gm_b0)
            tla.copy(t_l1sb0, gm_sb0)

            l1a0 = tla.tile_view(
                t_l1a,
                tla.make_shape(m_valid, tk),
                tla.make_coord(0, 0),
            )
            l1sa0 = tla.tile_view(
                t_l1sa,
                tla.make_shape(m_valid, sk),
                tla.make_coord(0, 0),
            )
            t_l0c = tla.make_tensor_like(l0c, gm_c_t, tla.arch.L0Clayout)
            t_l0a0 = tla.make_tensor_like(l0a0, l1a0, tla.arch.zN)
            t_l0b0 = tla.make_tensor_like(l0b0, t_l1b0, tla.arch.nZ)
            tla.copy(t_l0a0, l1a0, scale=l1sa0)
            tla.copy(t_l0b0, t_l1b0, scale=t_l1sb0)

            for pair in tla.range(0, k_tiles // 2, 1):
                even = pair * 2
                odd = even + 1
                gm_b1 = tla.tile_view(
                    gm_b,
                    tla.make_shape(tk, tn),
                    tla.make_coord(odd, block_col),
                )
                gm_sb1 = tla.tile_view(
                    gm_sb,
                    tla.make_shape(sk, tn),
                    tla.make_coord(odd, block_col),
                )
                tla.copy(t_l1b1, gm_b1)
                tla.copy(t_l1sb1, gm_sb1)
                l1a1 = tla.tile_view(
                    t_l1a,
                    tla.make_shape(m_valid, tk),
                    tla.make_coord(0, odd),
                )
                l1sa1 = tla.tile_view(
                    t_l1sa,
                    tla.make_shape(m_valid, sk),
                    tla.make_coord(0, odd),
                )
                t_l0a1 = tla.make_tensor_like(l0a1, l1a1, tla.arch.zN)
                t_l0b1 = tla.make_tensor_like(l0b1, t_l1b1, tla.arch.nZ)
                tla.copy(t_l0a1, l1a1, scale=l1sa1)
                tla.copy(t_l0b1, t_l1b1, scale=t_l1sb1)
                tla.mmad_mx(
                    t_l0c,
                    t_l0a0,
                    t_l0b0,
                    init_c=(even == 0),
                    unit_flag=0b10,
                )
                if even + 2 < k_tiles:
                    nxt = odd + 1
                    gm_b_next = tla.tile_view(
                        gm_b,
                        tla.make_shape(tk, tn),
                        tla.make_coord(nxt, block_col),
                    )
                    gm_sb_next = tla.tile_view(
                        gm_sb,
                        tla.make_shape(sk, tn),
                        tla.make_coord(nxt, block_col),
                    )
                    tla.copy(t_l1b0, gm_b_next)
                    tla.copy(t_l1sb0, gm_sb_next)
                    l1a_next = tla.tile_view(
                        t_l1a,
                        tla.make_shape(m_valid, tk),
                        tla.make_coord(0, nxt),
                    )
                    l1sa_next = tla.tile_view(
                        t_l1sa,
                        tla.make_shape(m_valid, sk),
                        tla.make_coord(0, nxt),
                    )
                    tla.copy(t_l0a0, l1a_next, scale=l1sa_next)
                    tla.copy(t_l0b0, t_l1b0, scale=t_l1sb0)
                tla.mmad_mx(
                    t_l0c,
                    t_l0a1,
                    t_l0b1,
                    init_c=False,
                    unit_flag=0b11
                    if odd == k_tiles - 1
                    else 0b10,
                )
            tla.copy(
                tla.tile_view(
                    gm_c_t,
                    tla.make_shape(m_valid, tn),
                    tla.make_coord(0, 0),
                ),
                tla.tile_view(
                    t_l0c,
                    tla.make_shape(m_valid, tn),
                    tla.make_coord(0, 0),
                ),
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )


@tla.kernel(auto_sync="v0")
def q_projection_mx_m64_n512_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_sa: tla.Tensor,
    gm_sb: tla.Tensor,
    gm_c: tla.Tensor,
) -> None:
    """Q projection with one-wave M64xN512 output and two N256 halves."""
    tm = 64
    tn = 256
    heads_per_block = 2
    tk = 128
    sk = tk // MX_GROUP
    k_tiles = Q_LORA // tk
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    m = gm_a.origin_shape[0]
    n = gm_b.origin_shape[1]
    grid_n = n // (tn * heads_per_block)
    total_blocks = ((m + tm - 1) // tm) * grid_n

    l1a = tla.allocate(tm * Q_LORA, dtype_a, tla.AddressSpace.l1, 512)
    l1sa = tla.allocate(
        tm * (Q_LORA // MX_GROUP),
        tla.Float8E8M0,
        tla.AddressSpace.l1,
        512,
    )
    l1b0 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l1, 512)
    l1sb0 = tla.allocate(sk * tn, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1b1 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l1, 512)
    l1sb1 = tla.allocate(sk * tn, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a0 = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b0 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l0b, 1024)
    l0a1 = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b1 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(tm * tn, tla.Float32, tla.AddressSpace.l0c, 1024)

    t_l1a = tla.make_tensor(
        l1a, tla.make_layout_with_tag((tm, Q_LORA), dtype_a, tla.arch.zN)
    )
    t_l1sa = tla.make_tensor(
        l1sa,
        tla.make_layout_with_tag(
            (tm, Q_LORA // MX_GROUP),
            tla.Float8E8M0,
            tla.arch.zZMxScale,
        ),
    )
    t_l1b0 = tla.make_tensor(
        l1b0, tla.make_layout_with_tag((tk, tn), dtype_b, tla.arch.nZ)
    )
    t_l1sb0 = tla.make_tensor(
        l1sb0,
        tla.make_layout_with_tag(
            (sk, tn), tla.Float8E8M0, tla.arch.nNMxScale
        ),
    )
    t_l1b1 = tla.make_tensor(
        l1b1, tla.make_layout_with_tag((tk, tn), dtype_b, tla.arch.nZ)
    )
    t_l1sb1 = tla.make_tensor(
        l1sb1,
        tla.make_layout_with_tag(
            (sk, tn), tla.Float8E8M0, tla.arch.nNMxScale
        ),
    )

    with tla.cube():
        for block_linear in tla.range(
            tla.arch.block_idx(), total_blocks, tla.arch.block_num()
        ):
            block_row = block_linear // grid_n
            block_group = block_linear % grid_n
            gm_a_full = tla.tile_view(
                gm_a,
                tla.make_shape(tm, Q_LORA),
                tla.make_coord(block_row, 0),
            )
            gm_sa_full = tla.tile_view(
                gm_sa,
                tla.make_shape(tm, Q_LORA // MX_GROUP),
                tla.make_coord(block_row, 0),
            )
            m_valid = gm_a_full.origin_shape[0]
            tla.copy(
                tla.tile_view(
                    t_l1a,
                    tla.make_shape(m_valid, Q_LORA),
                    tla.make_coord(0, 0),
                ),
                gm_a_full,
            )
            tla.copy(
                tla.tile_view(
                    t_l1sa,
                    tla.make_shape(m_valid, Q_LORA // MX_GROUP),
                    tla.make_coord(0, 0),
                ),
                gm_sa_full,
            )

            for local_head in tla.range(0, heads_per_block, 1):
                head = block_group * heads_per_block + local_head
                gm_c_t = tla.tile_view(
                    gm_c,
                    tla.make_shape(tm, tn),
                    tla.make_coord(block_row, head),
                )
                t_l0c = tla.make_tensor_like(l0c, gm_c_t, tla.arch.L0Clayout)
                gm_b0 = tla.tile_view(
                    gm_b,
                    tla.make_shape(tk, tn),
                    tla.make_coord(0, head),
                )
                gm_sb0 = tla.tile_view(
                    gm_sb,
                    tla.make_shape(sk, tn),
                    tla.make_coord(0, head),
                )
                tla.copy(t_l1b0, gm_b0)
                tla.copy(t_l1sb0, gm_sb0)

                l1a0 = tla.tile_view(
                    t_l1a,
                    tla.make_shape(m_valid, tk),
                    tla.make_coord(0, 0),
                )
                l1sa0 = tla.tile_view(
                    t_l1sa,
                    tla.make_shape(m_valid, sk),
                    tla.make_coord(0, 0),
                )
                t_l0a0 = tla.make_tensor_like(l0a0, l1a0, tla.arch.zN)
                t_l0b0 = tla.make_tensor_like(l0b0, t_l1b0, tla.arch.nZ)
                tla.copy(t_l0a0, l1a0, scale=l1sa0)
                tla.copy(t_l0b0, t_l1b0, scale=t_l1sb0)

                for pair in tla.range(0, k_tiles // 2, 1):
                    even = pair * 2
                    odd = even + 1
                    gm_b1 = tla.tile_view(
                        gm_b,
                        tla.make_shape(tk, tn),
                        tla.make_coord(odd, head),
                    )
                    gm_sb1 = tla.tile_view(
                        gm_sb,
                        tla.make_shape(sk, tn),
                        tla.make_coord(odd, head),
                    )
                    tla.copy(t_l1b1, gm_b1)
                    tla.copy(t_l1sb1, gm_sb1)
                    l1a1 = tla.tile_view(
                        t_l1a,
                        tla.make_shape(m_valid, tk),
                        tla.make_coord(0, odd),
                    )
                    l1sa1 = tla.tile_view(
                        t_l1sa,
                        tla.make_shape(m_valid, sk),
                        tla.make_coord(0, odd),
                    )
                    t_l0a1 = tla.make_tensor_like(l0a1, l1a1, tla.arch.zN)
                    t_l0b1 = tla.make_tensor_like(l0b1, t_l1b1, tla.arch.nZ)
                    tla.copy(t_l0a1, l1a1, scale=l1sa1)
                    tla.copy(t_l0b1, t_l1b1, scale=t_l1sb1)
                    tla.mmad_mx(
                        t_l0c,
                        t_l0a0,
                        t_l0b0,
                        init_c=(even == 0),
                        unit_flag=0b10,
                    )
                    if even + 2 < k_tiles:
                        nxt = odd + 1
                        gm_b_next = tla.tile_view(
                            gm_b,
                            tla.make_shape(tk, tn),
                            tla.make_coord(nxt, head),
                        )
                        gm_sb_next = tla.tile_view(
                            gm_sb,
                            tla.make_shape(sk, tn),
                            tla.make_coord(nxt, head),
                        )
                        tla.copy(t_l1b0, gm_b_next)
                        tla.copy(t_l1sb0, gm_sb_next)
                        l1a_next = tla.tile_view(
                            t_l1a,
                            tla.make_shape(m_valid, tk),
                            tla.make_coord(0, nxt),
                        )
                        l1sa_next = tla.tile_view(
                            t_l1sa,
                            tla.make_shape(m_valid, sk),
                            tla.make_coord(0, nxt),
                        )
                        tla.copy(t_l0a0, l1a_next, scale=l1sa_next)
                        tla.copy(t_l0b0, t_l1b0, scale=t_l1sb0)
                    tla.mmad_mx(
                        t_l0c,
                        t_l0a1,
                        t_l0b1,
                        init_c=False,
                        unit_flag=0b11
                        if odd == k_tiles - 1
                        else 0b10,
                    )
                tla.copy(
                    tla.tile_view(
                        gm_c_t,
                        tla.make_shape(m_valid, tn),
                        tla.make_coord(0, 0),
                    ),
                    tla.tile_view(
                        t_l0c,
                        tla.make_shape(m_valid, tn),
                        tla.make_coord(0, 0),
                    ),
                    tla.params.CopyL0C2DstParams(unit_flag=0b11),
                )


@tla.kernel
def bf16_matmul_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_c: tla.Tensor,
    _tiling: tla.Constexpr[MatmulTiling],
    _parts: tla.Constexpr[int],
) -> None:
    """FP32-accumulating BF16 matmul with FP32 L0C and BF16 output."""
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    tm = _tiling.l1_tm
    tn = _tiling.l1_tn
    tk = _tiling.l1_tk
    l0m = _tiling.l0_tm
    l0n = _tiling.l0_tn
    l0k = _tiling.l0_tk
    m = gm_a.origin_shape[0]
    n = gm_b.origin_shape[1]
    k = gm_a.origin_shape[1]
    grid_m = (m + tm - 1) // tm
    grid_n = (n + tn - 1) // tn
    base_blocks = grid_m * grid_n
    total_blocks = base_blocks * _parts
    k_l1_count = (k + tk - 1) // tk
    k_part = (k_l1_count + _parts - 1) // _parts

    ab_ready = tla.flag("bf_ab_ready", tla.pipes.MTE2, tla.pipes.MTE1)
    l0_ready = tla.flag("bf_l0_ready", tla.pipes.MTE1, tla.pipes.CUBE)
    l1_free = tla.flag("bf_l1_free", tla.pipes.MTE1, tla.pipes.MTE2)
    l0_free = tla.flag("bf_l0_free", tla.pipes.CUBE, tla.pipes.MTE1)
    l1a = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(l0m * l0k, dtype_a, tla.AddressSpace.l0a, 512)
    l0b = tla.allocate(l0k * l0n, dtype_b, tla.AddressSpace.l0b, 512)
    l0c = tla.allocate(l0m * l0n, tla.Float32, tla.AddressSpace.l0c, 1024)
    t_l1a = tla.make_tensor(
        l1a,
        tla.make_layout_with_tag((tm, tk), dtype_a, tla.arch.zN),
    )
    if tla.const_expr(_tiling.b_row_major == 0):
        t_l1b = tla.make_tensor(
            l1b,
            tla.make_layout_with_tag((tk, tn), dtype_b, tla.arch.nZ),
        )
    else:
        t_l1b = tla.make_tensor(
            l1b,
            tla.make_layout_with_tag((tk, tn), dtype_b, tla.arch.zN),
        )
    c_ref = tla.make_tensor(
        gm_c.ptr,
        tla.make_layout_with_tag(
            (tm, tn), gm_c.ptr.dtype, tla.arch.RowMajor
        ),
    )
    t_l0c = tla.make_tensor_like(l0c, c_ref, tla.arch.L0Clayout)

    with tla.cube():
        block_range = tla.range(
            tla.arch.block_idx(), total_blocks, tla.arch.block_num()
        )
        for block_linear in block_range:
            part = block_linear // base_blocks
            in_part = block_linear % base_blocks
            block_row = in_part // grid_n
            block_col = in_part % grid_n
            out_row = block_row + part * grid_m if _parts > 1 else block_row
            gm_c_t = tla.tile_view(
                gm_c,
                tla.make_shape(tm, tn),
                tla.make_coord(out_row, block_col),
            )
            gm_a_edge = tla.tile_view(
                gm_a,
                tla.make_shape(tm, tk),
                tla.make_coord(block_row, 0),
            )
            gm_b_edge = tla.tile_view(
                gm_b,
                tla.make_shape(tk, tn),
                tla.make_coord(0, block_col),
            )
            m_valid = gm_a_edge.origin_shape[0]
            n_valid = gm_b_edge.origin_shape[1]
            m_store = m_valid
            if tla.const_expr(_parts == 1):
                m_store = gm_c_t.origin_shape[0]
            tla.set_flag(l1_free)
            tla.set_flag(l0_free)
            k_begin = part * k_part
            k_end = k_begin + k_part
            if k_end > k_l1_count:
                k_end = k_l1_count
            for kk in tla.range(k_begin, k_end, 1):
                gm_a_t = tla.tile_view(
                    gm_a,
                    tla.make_shape(tm, tk),
                    tla.make_coord(block_row, kk),
                )
                gm_b_t = tla.tile_view(
                    gm_b,
                    tla.make_shape(tk, tn),
                    tla.make_coord(kk, block_col),
                )
                k_valid = gm_a_t.origin_shape[1]
                tla.wait_flag(l1_free)
                tla.copy(
                    tla.tile_view(
                        t_l1a,
                        tla.make_shape(m_valid, k_valid),
                        tla.make_coord(0, 0),
                    ),
                    gm_a_t,
                )
                tla.copy(
                    tla.tile_view(
                        t_l1b,
                        tla.make_shape(k_valid, n_valid),
                        tla.make_coord(0, 0),
                    ),
                    gm_b_t,
                )
                tla.set_flag(ab_ready)
                tla.wait_flag(ab_ready)
                k0_count = (tk + l0k - 1) // l0k
                for jj in tla.range(0, k0_count, 1):
                    l1_a0 = tla.tile_view(
                        t_l1a,
                        tla.make_shape(l0m, l0k),
                        tla.make_coord(0, jj),
                    )
                    l1_b0 = tla.tile_view(
                        t_l1b,
                        tla.make_shape(l0k, l0n),
                        tla.make_coord(jj, 0),
                    )
                    l0_a = tla.make_tensor_like(l0a, l1_a0, tla.arch.zN)
                    l0_b = tla.make_tensor_like(l0b, l1_b0, tla.arch.nZ)
                    tla.wait_flag(l0_free)
                    tla.copy(l0_a, l1_a0)
                    tla.copy(l0_b, l1_b0)
                    tla.set_flag(l0_ready)
                    tla.wait_flag(l0_ready)
                    last = kk == k_end - 1 and jj == k0_count - 1
                    tla.mmad(
                        t_l0c,
                        l0_a,
                        l0_b,
                        init_c=(kk == k_begin and jj == 0),
                        unit_flag=0b11 if last else 0b10,
                    )
                    tla.set_flag(l0_free)
                tla.set_flag(l1_free)
            tla.wait_flag(l1_free)
            tla.wait_flag(l0_free)
            tla.copy(
                tla.tile_view(
                    gm_c_t,
                    tla.make_shape(m_store, n_valid),
                    tla.make_coord(0, 0),
                ),
                tla.tile_view(
                    t_l0c,
                    tla.make_shape(m_store, n_valid),
                    tla.make_coord(0, 0),
                ),
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )


@tla.kernel(auto_sync="v0")
def bf16_matmul_double_buffer_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_c: tla.Tensor,
    _tiling: tla.Constexpr[MatmulTiling],
) -> None:
    """BF16 matmul with alternating L1 and L0 double buffers."""
    tm = _tiling.l1_tm
    tn = _tiling.l1_tn
    tk = _tiling.l1_tk
    l0m = _tiling.l0_tm
    l0n = _tiling.l0_tn
    l0k = _tiling.l0_tk
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    m = gm_a.origin_shape[0]
    n = gm_b.origin_shape[1]
    k = gm_a.origin_shape[1]
    grid_m = (m + tm - 1) // tm
    grid_n = (n + tn - 1) // tn
    total_blocks = grid_m * grid_n
    k_tiles = (k + tk - 1) // tk

    l1a0 = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l1, 512)
    l1b0 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l1, 512)
    l1a1 = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l1, 512)
    l1b1 = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l1, 512)
    l0a0 = tla.allocate(l0m * l0k, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b0 = tla.allocate(l0k * l0n, dtype_b, tla.AddressSpace.l0b, 1024)
    l0a1 = tla.allocate(l0m * l0k, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b1 = tla.allocate(l0k * l0n, dtype_b, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(l0m * l0n, tla.Float32, tla.AddressSpace.l0c, 1024)
    t_l1a0 = tla.make_tensor(
        l1a0, tla.make_layout_with_tag((tm, tk), dtype_a, tla.arch.zN)
    )
    t_l1b0 = tla.make_tensor(
        l1b0, tla.make_layout_with_tag((tk, tn), dtype_b, tla.arch.nZ)
    )
    t_l1a1 = tla.make_tensor(
        l1a1, tla.make_layout_with_tag((tm, tk), dtype_a, tla.arch.zN)
    )
    t_l1b1 = tla.make_tensor(
        l1b1, tla.make_layout_with_tag((tk, tn), dtype_b, tla.arch.nZ)
    )
    t_l0a0 = tla.make_tensor_like(l0a0, t_l1a0, tla.arch.zN)
    t_l0b0 = tla.make_tensor_like(l0b0, t_l1b0, tla.arch.nZ)
    t_l0a1 = tla.make_tensor_like(l0a1, t_l1a1, tla.arch.zN)
    t_l0b1 = tla.make_tensor_like(l0b1, t_l1b1, tla.arch.nZ)
    c_ref = tla.make_tensor(
        gm_c.ptr,
        tla.make_layout_with_tag(
            (tm, tn), gm_c.ptr.dtype, tla.arch.RowMajor
        ),
    )
    t_l0c = tla.make_tensor_like(l0c, c_ref, tla.arch.L0Clayout)

    with tla.cube():
        for block_linear in tla.range(
            tla.arch.block_idx(), total_blocks, tla.arch.block_num()
        ):
            block_row = block_linear // grid_n
            block_col = block_linear % grid_n
            gm_c_t = tla.tile_view(
                gm_c,
                tla.make_shape(tm, tn),
                tla.make_coord(block_row, block_col),
            )
            gm_a0 = tla.tile_view(
                gm_a,
                tla.make_shape(tm, tk),
                tla.make_coord(block_row, 0),
            )
            gm_b0 = tla.tile_view(
                gm_b,
                tla.make_shape(tk, tn),
                tla.make_coord(0, block_col),
            )
            m_valid = gm_a0.origin_shape[0]
            if m_valid < tm:
                t_l1a0.fill(0)
                t_l1a1.fill(0)
            tla.copy(
                tla.tile_view(
                    t_l1a0,
                    tla.make_shape(m_valid, tk),
                    tla.make_coord(0, 0),
                ),
                gm_a0,
            )
            tla.copy(t_l1b0, gm_b0)
            tla.copy(t_l0a0, t_l1a0)
            tla.copy(t_l0b0, t_l1b0)

            for pair in tla.range(0, k_tiles // 2, 1):
                even = pair * 2
                odd = even + 1
                gm_a1 = tla.tile_view(
                    gm_a,
                    tla.make_shape(tm, tk),
                    tla.make_coord(block_row, odd),
                )
                gm_b1 = tla.tile_view(
                    gm_b,
                    tla.make_shape(tk, tn),
                    tla.make_coord(odd, block_col),
                )
                tla.copy(
                    tla.tile_view(
                        t_l1a1,
                        tla.make_shape(m_valid, tk),
                        tla.make_coord(0, 0),
                    ),
                    gm_a1,
                )
                tla.copy(t_l1b1, gm_b1)
                tla.copy(t_l0a1, t_l1a1)
                tla.copy(t_l0b1, t_l1b1)
                tla.mmad(
                    t_l0c,
                    t_l0a0,
                    t_l0b0,
                    init_c=(even == 0),
                    unit_flag=0b10,
                )
                if even + 2 < k_tiles:
                    nxt = odd + 1
                    gm_a_next = tla.tile_view(
                        gm_a,
                        tla.make_shape(tm, tk),
                        tla.make_coord(block_row, nxt),
                    )
                    gm_b_next = tla.tile_view(
                        gm_b,
                        tla.make_shape(tk, tn),
                        tla.make_coord(nxt, block_col),
                    )
                    tla.copy(
                        tla.tile_view(
                            t_l1a0,
                            tla.make_shape(m_valid, tk),
                            tla.make_coord(0, 0),
                        ),
                        gm_a_next,
                    )
                    tla.copy(t_l1b0, gm_b_next)
                    tla.copy(t_l0a0, t_l1a0)
                    tla.copy(t_l0b0, t_l1b0)
                tla.mmad(
                    t_l0c,
                    t_l0a1,
                    t_l0b1,
                    init_c=False,
                    unit_flag=0b11 if odd == k_tiles - 1 else 0b10,
                )
            tla.copy(
                tla.tile_view(
                    gm_c_t,
                    tla.make_shape(m_valid, tn),
                    tla.make_coord(0, 0),
                ),
                tla.tile_view(
                    t_l0c,
                    tla.make_shape(m_valid, tn),
                    tla.make_coord(0, 0),
                ),
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )


@tla.kernel
def reduce_splitk_kernel(
    gm_parts: tla.Tensor,
    gm_out: tla.Tensor,
) -> None:
    """Reduce sixteen FP32 split-K partials and round once to BF16."""
    rows = gm_out.origin_shape[0]
    cols = gm_out.origin_shape[1]
    total = rows * cols
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=128):
            tid, _, _ = tla.arch.thread_idx()
            for linear in tla.range(
                block_idx * 128 + tid, total, block_num * 128
            ):
                row = linear // cols
                col = linear % cols
                acc = tla.Float32(0.0)
                for part in tla.range_constexpr(16):
                    acc = acc + gm_parts[row + part * rows, col]
                gm_out[row, col] = acc.to(tla.BFloat16)


@tla.kernel
def kw_reduce_layernorm_vector_kernel(
    gm_parts: tla.Tensor,
    gm_ln_w: tla.Tensor,
    gm_ln_b: tla.Tensor,
    gm_k_norm: tla.Tensor,
    gm_weights: tla.Tensor,
) -> None:
    """Fuse sixteen-part BF16 reduction with LayerNorm and tail extraction."""
    rows = gm_k_norm.origin_shape[0]
    row = tla.arch.block_idx()
    input_slot = tla.mutex(resource="krln_input", id=0)
    output_slot = tla.mutex(resource="krln_output", id=1)
    row_bf16_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    tail_bf16_layout = tla.make_layout(
        tla.make_shape(1, 64),
        tla.make_stride(64, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_parts = tla.make_tensor(
        tla.allocate(
            16 * 192, tla.Float32, tla.AddressSpace.ub, 256
        ),
        tla.make_layout(
            tla.make_shape(16, 192),
            tla.make_stride(192, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_kw = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_bf16_layout,
    )
    ub_tail = tla.make_tensor(
        tla.allocate(64, tla.BFloat16, tla.AddressSpace.ub, 256),
        tail_bf16_layout,
    )
    ub_y = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_bf16_layout,
    )
    ub_w = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256),
        row_bf16_layout,
    )
    ub_b = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256),
        row_bf16_layout,
    )
    cast_round = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )
    pack_store = tla.params.NormalStoreParams(
        store_dist=tla.params.StoreDist.DIST_PACK_B32
    )
    cast_even = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )
    cast_odd = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ONE,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )
    widen_even = tla.params.CastParams()
    widen_odd = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE)

    with tla.vector():
        input_slot.lock(pipe=tla.pipes.MTE2)
        tla.copy(ub_w, gm_ln_w)
        tla.copy(ub_b, gm_ln_b)
        for part in tla.range_constexpr(16):
            gm_part = tla.tile_view(
                gm_parts,
                tla.make_shape(1, KW_WIDTH),
                tla.make_coord(row + part * rows, 0),
            )
            tla.copy(
                tla.tile_view(
                    ub_parts,
                    tla.make_shape(1, KW_WIDTH),
                    tla.make_coord(part, 0),
                ),
                gm_part,
            )
        input_slot.unlock(pipe=tla.pipes.MTE2)

        input_slot.lock(pipe=tla.pipes.VECTOR)
        output_slot.lock(pipe=tla.pipes.VECTOR)
        with tla.vec.func(mode="simd"):
            mask = tla.create_mask(
                pattern=tla.mask.ALL, dtype=tla.Float32
            )
            acc0 = tla.tile_view(
                ub_parts,
                tla.make_shape(1, 64),
                tla.make_coord(0, 0),
            ).load()
            acc1 = tla.tile_view(
                ub_parts,
                tla.make_shape(1, 64),
                tla.make_coord(0, 1),
            ).load()
            acc2 = tla.tile_view(
                ub_parts,
                tla.make_shape(1, 64),
                tla.make_coord(0, 2),
            ).load()
            for part in tla.range_constexpr(1, 16):
                acc0 = tla.add(
                    acc0,
                    tla.tile_view(
                        ub_parts,
                        tla.make_shape(1, 64),
                        tla.make_coord(part, 0),
                    ).load(),
                    mask=mask,
                )
                acc1 = tla.add(
                    acc1,
                    tla.tile_view(
                        ub_parts,
                        tla.make_shape(1, 64),
                        tla.make_coord(part, 1),
                    ).load(),
                    mask=mask,
                )
                acc2 = tla.add(
                    acc2,
                    tla.tile_view(
                        ub_parts,
                        tla.make_shape(1, 64),
                        tla.make_coord(part, 2),
                    ).load(),
                    mask=mask,
                )
            tla.tile_view(
                ub_kw,
                tla.make_shape(1, 64),
                tla.make_coord(0, 0),
            ).store(
                acc0.to(tla.BFloat16, cast_round, mask=mask),
                pack_store,
            )
            tla.tile_view(
                ub_kw,
                tla.make_shape(1, 64),
                tla.make_coord(0, 1),
            ).store(
                acc1.to(tla.BFloat16, cast_round, mask=mask),
                pack_store,
            )
            tla.tile_view(
                ub_tail,
                tla.make_shape(1, 64),
                tla.make_coord(0, 0),
            ).store(
                acc2.to(tla.BFloat16, cast_round, mask=mask),
                pack_store,
            )

        with tla.vec.func(mode="simd"):
            mask = tla.create_mask(
                pattern=tla.mask.ALL, dtype=tla.Float32
            )
            x = tla.tile_view(
                ub_kw,
                tla.make_shape(1, HEAD_DIM),
                tla.make_coord(0, 0),
            ).load()
            w_even, w_odd = tla.tile_view(
                ub_w,
                tla.make_shape(1, HEAD_DIM),
                tla.make_coord(0, 0),
            ).load(
                tla.params.NormalLoadParams(
                    load_dist=tla.params.LoadDist.DIST_DINTLV_B32
                )
            )
            b_even, b_odd = tla.tile_view(
                ub_b,
                tla.make_shape(1, HEAD_DIM),
                tla.make_coord(0, 0),
            ).load(
                tla.params.NormalLoadParams(
                    load_dist=tla.params.LoadDist.DIST_DINTLV_B32
                )
            )
            x_even = x.to(tla.Float32, widen_even)
            x_odd = x.to(tla.Float32, widen_odd)
            total = tla.add(
                x_even.reduce(tla.ReductionOp.ADD, mask=mask),
                x_odd.reduce(tla.ReductionOp.ADD, mask=mask),
                mask=mask,
            )
            square_total = tla.add(
                tla.mul(x_even, x_even, mask=mask).reduce(
                    tla.ReductionOp.ADD, mask=mask
                ),
                tla.mul(x_odd, x_odd, mask=mask).reduce(
                    tla.ReductionOp.ADD, mask=mask
                ),
                mask=mask,
            )
            mean = tla.full(
                tla.mul(total, 1.0 / 128.0, mask=mask),
                dtype=tla.Float32,
            )
            variance = tla.sub(
                tla.full(
                    tla.mul(square_total, 1.0 / 128.0, mask=mask),
                    dtype=tla.Float32,
                ),
                tla.mul(mean, mean, mask=mask),
                mask=mask,
            )
            rstd = tla.div(
                tla.full(1.0, dtype=tla.Float32),
                tla.sqrt(
                    tla.add(variance, LN_EPS, mask=mask), mask=mask
                ),
                mask=mask,
            )
            y_even = tla.add(
                tla.mul(
                    tla.mul(
                        tla.sub(x_even, mean, mask=mask),
                        rstd,
                        mask=mask,
                    ),
                    w_even,
                    mask=mask,
                ),
                b_even,
                mask=mask,
            )
            y_odd = tla.add(
                tla.mul(
                    tla.mul(
                        tla.sub(x_odd, mean, mask=mask),
                        rstd,
                        mask=mask,
                    ),
                    w_odd,
                    mask=mask,
                ),
                b_odd,
                mask=mask,
            )
            y = tla.add(
                y_even.to(tla.BFloat16, cast_even),
                y_odd.to(tla.BFloat16, cast_odd),
            )
            tla.tile_view(
                ub_y,
                tla.make_shape(1, HEAD_DIM),
                tla.make_coord(0, 0),
            ).store(y)
        output_slot.unlock(pipe=tla.pipes.VECTOR)
        input_slot.unlock(pipe=tla.pipes.VECTOR)

        output_slot.lock(pipe=tla.pipes.MTE3)
        gm_k_norm_row = tla.tile_view(
            gm_k_norm,
            tla.make_shape(1, HEAD_DIM),
            tla.make_coord(row, 0),
        )
        gm_weights_row = tla.tile_view(
            gm_weights,
            tla.make_shape(1, 32),
            tla.make_coord(row, 0),
        )
        tla.copy(gm_k_norm_row, ub_y)
        tla.copy(
            gm_weights_row,
            tla.tile_view(
                ub_tail,
                tla.make_shape(1, 32),
                tla.make_coord(0, 0),
            ),
        )
        output_slot.unlock(pipe=tla.pipes.MTE3)


@tla.kernel
def layer_norm_weights_kernel(
    gm_kw: tla.Tensor,
    gm_ln_w: tla.Tensor,
    gm_ln_b: tla.Tensor,
    gm_k_norm: tla.Tensor,
    gm_weights: tla.Tensor,
) -> None:
    """FP32 LayerNorm over 128 K columns and BF16 weights-tail copy."""
    rows = gm_kw.origin_shape[0]
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    loaded = tla.flag("ln_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    done = tla.flag("ln_done", tla.pipes.VECTOR, tla.pipes.MTE3)
    affine_loaded = tla.flag("ln_affine", tla.pipes.MTE2, tla.pipes.VECTOR)
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_x = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_y = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_w = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_b = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256),
        row_layout,
    )
    with tla.vector():
        tla.copy(ub_w, gm_ln_w)
        tla.copy(ub_b, gm_ln_b)
        tla.set_flag(affine_loaded)
        for row in tla.range(block_idx, rows, block_num):
            gm_x = tla.tile_view(
                gm_kw,
                tla.make_shape(1, HEAD_DIM),
                tla.make_coord(row, 0),
            )
            gm_y = tla.tile_view(
                gm_k_norm,
                tla.make_shape(1, HEAD_DIM),
                tla.make_coord(row, 0),
            )
            tla.copy(ub_x, gm_x)
            tla.set_flag(loaded)
            tla.wait_flag(affine_loaded)
            tla.wait_flag(loaded)
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                x0 = tla.tile_view(
                    ub_x, tla.make_shape(1, 64), tla.make_coord(0, 0)
                ).load(
                    tla.params.NormalLoadParams(
                        load_dist=tla.params.LoadDist.DIST_UNPACK_B16
                    )
                ).to(tla.Float32, tla.params.CastParams())
                x1 = tla.tile_view(
                    ub_x, tla.make_shape(1, 64), tla.make_coord(0, 1)
                ).load(
                    tla.params.NormalLoadParams(
                        load_dist=tla.params.LoadDist.DIST_UNPACK_B16
                    )
                ).to(tla.Float32, tla.params.CastParams())
                total = tla.add(x0, x1, mask=mask).reduce(
                    tla.ReductionOp.ADD, mask=mask
                )
                mean = tla.mul(tla.full(total, dtype=tla.Float32), 1.0 / 128.0)
                d0 = tla.sub(x0, mean, mask=mask)
                d1 = tla.sub(x1, mean, mask=mask)
                var = tla.mul(
                    tla.add(
                        tla.mul(d0, d0, mask=mask),
                        tla.mul(d1, d1, mask=mask),
                        mask=mask,
                    ).reduce(tla.ReductionOp.ADD, mask=mask),
                    1.0 / 128.0,
                )
                rstd = tla.div(
                    tla.full(1.0, dtype=tla.Float32),
                    tla.sqrt(tla.add(var, LN_EPS, mask=mask), mask=mask),
                    mask=mask,
                )
                w0 = tla.tile_view(
                    ub_w, tla.make_shape(1, 64), tla.make_coord(0, 0)
                ).load()
                w1 = tla.tile_view(
                    ub_w, tla.make_shape(1, 64), tla.make_coord(0, 1)
                ).load()
                b0 = tla.tile_view(
                    ub_b, tla.make_shape(1, 64), tla.make_coord(0, 0)
                ).load()
                b1 = tla.tile_view(
                    ub_b, tla.make_shape(1, 64), tla.make_coord(0, 1)
                ).load()
                y0 = tla.add(
                    tla.mul(tla.mul(d0, rstd, mask=mask), w0, mask=mask),
                    b0,
                    mask=mask,
                )
                y1 = tla.add(
                    tla.mul(tla.mul(d1, rstd, mask=mask), w1, mask=mask),
                    b1,
                    mask=mask,
                )
                tla.tile_view(
                    ub_y, tla.make_shape(1, 64), tla.make_coord(0, 0)
                ).store(
                    y0.to(
                        tla.BFloat16,
                        tla.params.CastParams(sat_mode=tla.params.SatMode.SAT),
                    )
                )
                tla.tile_view(
                    ub_y, tla.make_shape(1, 64), tla.make_coord(0, 1)
                ).store(
                    y1.to(
                        tla.BFloat16,
                        tla.params.CastParams(sat_mode=tla.params.SatMode.SAT),
                    )
                )
            tla.set_flag(done)
            tla.wait_flag(done)
            tla.copy(gm_y, ub_y)


@tla.kernel
def copy_weights_tail_kernel(
    gm_kw: tla.Tensor,
    gm_weights: tla.Tensor,
) -> None:
    """Copy kw[:,128:160] with one SIMT lane per output column."""
    rows = gm_kw.origin_shape[0]
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tid, _, _ = tla.arch.thread_idx()
            row = block_idx
            if row < rows:
                gm_weights[row, tid] = gm_kw[row, HEAD_DIM + tid]


@tla.kernel
def layer_norm_simt_kernel(
    gm_kw: tla.Tensor,
    gm_ln_w: tla.Tensor,
    gm_ln_b: tla.Tensor,
    gm_k_norm: tla.Tensor,
    gm_weights: tla.Tensor,
) -> None:
    """Correctness-first row-wise FP32 LayerNorm with scalar lane accesses."""
    rows = gm_kw.origin_shape[0]
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=1):
            tid, _, _ = tla.arch.thread_idx()
            row = block_idx
            if row < rows:
                total = tla.Float32(0.0)
                square_total = tla.Float32(0.0)
                for sum_col in tla.range(0, HEAD_DIM, 1):
                    sum_value = gm_kw[row, sum_col].to(tla.Float32)
                    total = total + sum_value
                    square_total = square_total + sum_value * sum_value
                mean = total * (1.0 / 128.0)
                variance = (
                    square_total * (1.0 / 128.0) - mean * mean
                )
                rstd = tla.Float32(1.0) / tla.sqrt(
                    variance + tla.Float32(LN_EPS)
                )
                for aff_col in tla.range(0, HEAD_DIM, 1):
                    aff_value = gm_kw[row, aff_col].to(tla.Float32)
                    normalized = (aff_value - mean) * rstd
                    affine = (
                        normalized * gm_ln_w[0, aff_col]
                        + gm_ln_b[0, aff_col]
                    )
                    gm_k_norm[row, aff_col] = affine.to(tla.BFloat16)
                for col in tla.range_constexpr(32):
                    gm_weights[row, col] = gm_kw[row, HEAD_DIM + col]


@tla.jit
def _layer_norm_simd_hoisted_row(
    gm_kw,
    ub_row,
    ub_w,
    ub_b,
    ub_y,
    gm_k_norm,
    gm_weights,
    row,
    input_slot,
):
    input_slot.lock(pipe=tla.pipes.MTE2)
    tla.copy(
        tla.tile_view(
            ub_row,
            tla.make_shape(1, KW_WIDTH),
            tla.make_coord(0, 0),
        ),
        tla.tile_view(
            gm_kw,
            tla.make_shape(1, KW_WIDTH),
            tla.make_coord(row, 0),
        ),
    )
    input_slot.unlock(pipe=tla.pipes.MTE2)

    input_slot.lock(pipe=tla.pipes.VECTOR)
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        x = tla.tile_view(
            ub_row,
            tla.make_shape(1, HEAD_DIM),
            tla.make_coord(0, 0),
        ).load()
        w_even, w_odd = tla.tile_view(
            ub_w,
            tla.make_shape(1, HEAD_DIM),
            tla.make_coord(0, 0),
        ).load(
            tla.params.NormalLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B32
            )
        )
        b_even, b_odd = tla.tile_view(
            ub_b,
            tla.make_shape(1, HEAD_DIM),
            tla.make_coord(0, 0),
        ).load(
            tla.params.NormalLoadParams(
                load_dist=tla.params.LoadDist.DIST_DINTLV_B32
            )
        )
        x_even = x.to(tla.Float32, tla.params.CastParams())
        x_odd = x.to(
            tla.Float32,
            tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE),
        )
        total = tla.add(
            x_even.reduce(tla.ReductionOp.ADD, mask=mask),
            x_odd.reduce(tla.ReductionOp.ADD, mask=mask),
            mask=mask,
        )
        square_total = tla.add(
            tla.mul(x_even, x_even, mask=mask).reduce(
                tla.ReductionOp.ADD, mask=mask
            ),
            tla.mul(x_odd, x_odd, mask=mask).reduce(
                tla.ReductionOp.ADD, mask=mask
            ),
            mask=mask,
        )
        mean = tla.full(
            tla.mul(total, 1.0 / 128.0, mask=mask),
            dtype=tla.Float32,
        )
        variance = tla.sub(
            tla.full(
                tla.mul(square_total, 1.0 / 128.0, mask=mask),
                dtype=tla.Float32,
            ),
            tla.mul(mean, mean, mask=mask),
            mask=mask,
        )
        rstd = tla.div(
            tla.full(1.0, dtype=tla.Float32),
            tla.sqrt(tla.add(variance, LN_EPS, mask=mask), mask=mask),
            mask=mask,
        )
        y_even = tla.add(
            tla.mul(
                tla.mul(
                    tla.sub(x_even, mean, mask=mask),
                    rstd,
                    mask=mask,
                ),
                w_even,
                mask=mask,
            ),
            b_even,
            mask=mask,
        )
        y_odd = tla.add(
            tla.mul(
                tla.mul(
                    tla.sub(x_odd, mean, mask=mask),
                    rstd,
                    mask=mask,
                ),
                w_odd,
                mask=mask,
            ),
            b_odd,
            mask=mask,
        )
        y = tla.add(
            y_even.to(
                tla.BFloat16,
                tla.params.CastParams(
                    reg_slot=tla.params.RegSlot.ZERO,
                    sat_mode=tla.params.SatMode.NOSAT,
                    round_mode=tla.params.RoundMode.CAST_ROUND,
                ),
            ),
            y_odd.to(
                tla.BFloat16,
                tla.params.CastParams(
                    reg_slot=tla.params.RegSlot.ONE,
                    sat_mode=tla.params.SatMode.NOSAT,
                    round_mode=tla.params.RoundMode.CAST_ROUND,
                ),
            ),
        )
        tla.tile_view(
            ub_y,
            tla.make_shape(1, HEAD_DIM),
            tla.make_coord(0, 0),
        ).store(y)
    input_slot.unlock(pipe=tla.pipes.VECTOR)

    input_slot.lock(pipe=tla.pipes.MTE3)
    tla.copy(
        tla.tile_view(
            gm_k_norm,
            tla.make_shape(1, HEAD_DIM),
            tla.make_coord(row, 0),
        ),
        ub_y,
    )
    tla.copy(
        tla.tile_view(
            gm_weights,
            tla.make_shape(1, 32),
            tla.make_coord(row, 0),
        ),
        tla.tile_view(
            ub_row,
            tla.make_shape(1, 32),
            tla.make_coord(0, HEAD_DIM // 32),
        ),
    )
    input_slot.unlock(pipe=tla.pipes.MTE3)


@tla.kernel
def layer_norm_simd_mix_t256_kernel(
    gm_kw: tla.Tensor,
    gm_ln_w: tla.Tensor,
    gm_ln_b: tla.Tensor,
    gm_k_norm: tla.Tensor,
    gm_weights: tla.Tensor,
) -> None:
    """T=256 LayerNorm with both AIVs of each block processing four rows."""
    block_idx = tla.arch.block_idx()
    vec_idx = tla.arch.sub_block_idx()
    input_slot = tla.mutex(resource="lnm_input", id=0)
    cube_ready = tla.cross_flag("lnm_ready")
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_row = tla.make_tensor(
        tla.allocate(256, tla.BFloat16, tla.AddressSpace.ub, 256),
        tla.make_layout(
            tla.make_shape(1, 256),
            tla.make_stride(256, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_w = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_b = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_y = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_layout,
    )

    with tla.cube():
        tla.cross_core_set_flag(cube_ready, tla.pipes.FIX)

    with tla.vector():
        tla.cross_core_wait_flag(cube_ready, tla.pipes.VECTOR)
        input_slot.lock(pipe=tla.pipes.MTE2)
        tla.copy(ub_w, gm_ln_w)
        tla.copy(ub_b, gm_ln_b)
        input_slot.unlock(pipe=tla.pipes.MTE2)
        row_start = block_idx * 8 + vec_idx * 4
        for local_row in tla.range_constexpr(4):
            _layer_norm_simd_hoisted_row(
                gm_kw,
                ub_row,
                ub_w,
                ub_b,
                ub_y,
                gm_k_norm,
                gm_weights,
                row_start + local_row,
                input_slot,
            )
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def layer_norm_simd_kernel(
    gm_kw: tla.Tensor,
    gm_ln_w: tla.Tensor,
    gm_ln_b: tla.Tensor,
    gm_k_norm: tla.Tensor,
    gm_weights: tla.Tensor,
    _hoist_affine: tla.Constexpr[int],
) -> None:
    """One-row SIMD LayerNorm with register-resident FP32 reductions."""
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    rows = gm_kw.origin_shape[0]
    input_slot = tla.mutex(resource="lns_input", id=0)
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_row = tla.make_tensor(
        tla.allocate(256, tla.BFloat16, tla.AddressSpace.ub, 256),
        tla.make_layout(
            tla.make_shape(1, 256),
            tla.make_stride(256, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_w = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_b = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_y = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_layout,
    )
    widen_even = tla.params.CastParams()
    widen_odd = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE)
    cast_even = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )
    cast_odd = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ONE,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )

    with tla.vector():
        if _hoist_affine:
            input_slot.lock(pipe=tla.pipes.MTE2)
            tla.copy(ub_w, gm_ln_w)
            tla.copy(ub_b, gm_ln_b)
            input_slot.unlock(pipe=tla.pipes.MTE2)
        for row in tla.range(block_idx, rows, block_num):
            input_slot.lock(pipe=tla.pipes.MTE2)
            tla.copy(
                tla.tile_view(
                    ub_row,
                    tla.make_shape(1, KW_WIDTH),
                    tla.make_coord(0, 0),
                ),
                tla.tile_view(
                    gm_kw,
                    tla.make_shape(1, KW_WIDTH),
                    tla.make_coord(row, 0),
                ),
            )
            if not _hoist_affine:
                tla.copy(ub_w, gm_ln_w)
                tla.copy(ub_b, gm_ln_b)
            input_slot.unlock(pipe=tla.pipes.MTE2)

            input_slot.lock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(
                    pattern=tla.mask.ALL, dtype=tla.Float32
                )
                x = tla.tile_view(
                    ub_row,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(0, 0),
                ).load()
                w_even, w_odd = tla.tile_view(
                    ub_w,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(0, 0),
                ).load(
                    tla.params.NormalLoadParams(
                        load_dist=tla.params.LoadDist.DIST_DINTLV_B32
                    )
                )
                b_even, b_odd = tla.tile_view(
                    ub_b,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(0, 0),
                ).load(
                    tla.params.NormalLoadParams(
                        load_dist=tla.params.LoadDist.DIST_DINTLV_B32
                    )
                )
                x_even = x.to(tla.Float32, widen_even)
                x_odd = x.to(tla.Float32, widen_odd)
                total = tla.add(
                    x_even.reduce(tla.ReductionOp.ADD, mask=mask),
                    x_odd.reduce(tla.ReductionOp.ADD, mask=mask),
                    mask=mask,
                )
                square_total = tla.add(
                    tla.mul(x_even, x_even, mask=mask).reduce(
                        tla.ReductionOp.ADD, mask=mask
                    ),
                    tla.mul(x_odd, x_odd, mask=mask).reduce(
                        tla.ReductionOp.ADD, mask=mask
                    ),
                    mask=mask,
                )
                mean = tla.full(
                    tla.mul(total, 1.0 / 128.0, mask=mask),
                    dtype=tla.Float32,
                )
                variance = tla.sub(
                    tla.full(
                        tla.mul(square_total, 1.0 / 128.0, mask=mask),
                        dtype=tla.Float32,
                    ),
                    tla.mul(mean, mean, mask=mask),
                    mask=mask,
                )
                rstd = tla.div(
                    tla.full(1.0, dtype=tla.Float32),
                    tla.sqrt(
                        tla.add(variance, LN_EPS, mask=mask), mask=mask
                    ),
                    mask=mask,
                )
                y_even = tla.add(
                    tla.mul(
                        tla.mul(
                            tla.sub(x_even, mean, mask=mask),
                            rstd,
                            mask=mask,
                        ),
                        w_even,
                        mask=mask,
                    ),
                    b_even,
                    mask=mask,
                )
                y_odd = tla.add(
                    tla.mul(
                        tla.mul(
                            tla.sub(x_odd, mean, mask=mask),
                            rstd,
                            mask=mask,
                        ),
                        w_odd,
                        mask=mask,
                    ),
                    b_odd,
                    mask=mask,
                )
                y = tla.add(
                    y_even.to(tla.BFloat16, cast_even),
                    y_odd.to(tla.BFloat16, cast_odd),
                )
                tla.tile_view(
                    ub_y,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(0, 0),
                ).store(y)
            input_slot.unlock(pipe=tla.pipes.VECTOR)

            input_slot.lock(pipe=tla.pipes.MTE3)
            tla.copy(
                tla.tile_view(
                    gm_k_norm,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(row, 0),
                ),
                ub_y,
            )
            tla.copy(
                tla.tile_view(
                    gm_weights,
                    tla.make_shape(1, 32),
                    tla.make_coord(row, 0),
                ),
                tla.tile_view(
                    ub_row,
                    tla.make_shape(1, 32),
                    tla.make_coord(0, HEAD_DIM // 32),
                ),
            )
            input_slot.unlock(pipe=tla.pipes.MTE3)


@tla.kernel
def layer_norm_vector_kernel(
    gm_kw: tla.Tensor,
    gm_ln_w: tla.Tensor,
    gm_ln_b: tla.Tensor,
    gm_k_norm: tla.Tensor,
) -> None:
    """Vector FP32 LayerNorm; even/odd halves stay deinterleaved in output."""
    rows = gm_kw.origin_shape[0]
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    input_slot = tla.mutex(resource="lnv_input", id=0)
    output_slot = tla.mutex(resource="lnv_output", id=1)
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_x = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_y = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_layout,
    )
    with tla.vector():
        for row in tla.range(block_idx, rows, block_num):
            gm_x = tla.tile_view(
                gm_kw, tla.make_shape(1, HEAD_DIM), tla.make_coord(row, 0)
            )
            gm_y = tla.tile_view(
                gm_k_norm, tla.make_shape(1, HEAD_DIM), tla.make_coord(row, 0)
            )
            input_slot.lock(pipe=tla.pipes.MTE2)
            tla.copy(ub_x, gm_x)
            input_slot.unlock(pipe=tla.pipes.MTE2)
            input_slot.lock(pipe=tla.pipes.VECTOR)
            output_slot.lock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                x = tla.tile_view(
                    ub_x, tla.make_shape(1, HEAD_DIM), tla.make_coord(0, 0)
                ).load()
                x_even = x.to(tla.Float32, tla.params.CastParams())
                x_odd = x.to(
                    tla.Float32,
                    tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE),
                )
                total = tla.add(x_even, x_odd, mask=mask).reduce(
                    tla.ReductionOp.ADD, mask=mask
                )
                mean = tla.mul(
                    tla.full(total, dtype=tla.Float32), 1.0 / 128.0
                )
                d_even = tla.sub(x_even, mean, mask=mask)
                d_odd = tla.sub(x_odd, mean, mask=mask)
                variance = tla.mul(
                    tla.add(
                        tla.mul(d_even, d_even, mask=mask),
                        tla.mul(d_odd, d_odd, mask=mask),
                        mask=mask,
                    ).reduce(tla.ReductionOp.ADD, mask=mask),
                    1.0 / 128.0,
                )
                rstd = tla.div(
                    tla.full(1.0, dtype=tla.Float32),
                    tla.sqrt(
                        tla.add(variance, LN_EPS, mask=mask), mask=mask
                    ),
                    mask=mask,
                )
                y_even = tla.mul(d_even, rstd, mask=mask)
                y_odd = tla.mul(d_odd, rstd, mask=mask)
                tla.tile_view(
                    ub_y, tla.make_shape(1, 64), tla.make_coord(0, 0)
                ).store(y_even)
                tla.tile_view(
                    ub_y, tla.make_shape(1, 64), tla.make_coord(0, 1)
                ).store(y_odd)
            output_slot.unlock(pipe=tla.pipes.VECTOR)
            input_slot.unlock(pipe=tla.pipes.VECTOR)
            output_slot.lock(pipe=tla.pipes.MTE3)
            tla.copy(gm_y, ub_y)
            output_slot.unlock(pipe=tla.pipes.MTE3)


@tla.kernel
def layer_norm_stats_vector_kernel(
    gm_kw: tla.Tensor,
    gm_mean: tla.Tensor,
    gm_rstd: tla.Tensor,
) -> None:
    """Compute FP32 LayerNorm statistics with one SIMD row per AIV."""
    rows = gm_kw.origin_shape[0]
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    input_slot = tla.mutex(resource="lns_input", id=0)
    output_slot = tla.mutex(resource="lns_output", id=1)
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    scalar_layout = tla.make_layout(
        tla.make_shape(1, 1),
        tla.make_stride(1, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_x = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_mean = tla.make_tensor(
        tla.allocate(1, tla.Float32, tla.AddressSpace.ub, 256),
        scalar_layout,
    )
    ub_rstd = tla.make_tensor(
        tla.allocate(1, tla.Float32, tla.AddressSpace.ub, 256),
        scalar_layout,
    )
    with tla.vector():
        for row in tla.range(block_idx, rows, block_num):
            gm_x = tla.tile_view(
                gm_kw, tla.make_shape(1, HEAD_DIM), tla.make_coord(row, 0)
            )
            gm_mean_t = tla.tile_view(
                gm_mean, tla.make_shape(1, 1), tla.make_coord(row, 0)
            )
            gm_rstd_t = tla.tile_view(
                gm_rstd, tla.make_shape(1, 1), tla.make_coord(row, 0)
            )
            input_slot.lock(pipe=tla.pipes.MTE2)
            tla.copy(ub_x, gm_x)
            input_slot.unlock(pipe=tla.pipes.MTE2)
            input_slot.lock(pipe=tla.pipes.VECTOR)
            output_slot.lock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                x = tla.tile_view(
                    ub_x, tla.make_shape(1, HEAD_DIM), tla.make_coord(0, 0)
                ).load()
                x_even = x.to(tla.Float32, tla.params.CastParams())
                x_odd = x.to(
                    tla.Float32,
                    tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE),
                )
                total = tla.add(
                    x_even.reduce(tla.ReductionOp.ADD, mask=mask),
                    x_odd.reduce(tla.ReductionOp.ADD, mask=mask),
                    mask=mask,
                )
                square_total = tla.add(
                    tla.mul(x_even, x_even, mask=mask).reduce(
                        tla.ReductionOp.ADD, mask=mask
                    ),
                    tla.mul(x_odd, x_odd, mask=mask).reduce(
                        tla.ReductionOp.ADD, mask=mask
                    ),
                    mask=mask,
                )
                mean = tla.mul(total, 1.0 / 128.0, mask=mask)
                variance = tla.sub(
                    tla.mul(square_total, 1.0 / 128.0, mask=mask),
                    tla.mul(mean, mean, mask=mask),
                    mask=mask,
                )
                rstd = tla.div(
                    tla.full(1.0, dtype=tla.Float32),
                    tla.sqrt(
                        tla.add(variance, LN_EPS, mask=mask), mask=mask
                    ),
                    mask=mask,
                )
                tla.tile_view(
                    ub_mean, tla.make_shape(1, 1), tla.make_coord(0, 0)
                ).store(mean)
                tla.tile_view(
                    ub_rstd, tla.make_shape(1, 1), tla.make_coord(0, 0)
                ).store(rstd)
            output_slot.unlock(pipe=tla.pipes.VECTOR)
            input_slot.unlock(pipe=tla.pipes.VECTOR)
            output_slot.lock(pipe=tla.pipes.MTE3)
            tla.copy(gm_mean_t, ub_mean)
            tla.copy(gm_rstd_t, ub_rstd)
            output_slot.unlock(pipe=tla.pipes.MTE3)


@tla.kernel
def layer_norm_stats_apply_kernel(
    gm_kw: tla.Tensor,
    gm_ln_w: tla.Tensor,
    gm_ln_b: tla.Tensor,
    gm_k_norm: tla.Tensor,
    gm_weights: tla.Tensor,
) -> None:
    """Fuse FP32 LayerNorm statistics, affine, and weights-tail copy."""
    rows = gm_kw.origin_shape[0]
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    input_slot = tla.mutex(resource="lnsa_input", id=0)
    output_slot = tla.mutex(resource="lnsa_output", id=1)
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    tail_layout = tla.make_layout(
        tla.make_shape(1, 32),
        tla.make_stride(32, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_x = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_y = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_tail = tla.make_tensor(
        tla.allocate(32, tla.BFloat16, tla.AddressSpace.ub, 256),
        tail_layout,
    )
    ub_w = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_b = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256),
        row_layout,
    )
    cast_even = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )
    cast_odd = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ONE,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )
    widen_even = tla.params.CastParams()
    widen_odd = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE)

    with tla.vector():
        tla.copy(ub_w, gm_ln_w)
        tla.copy(ub_b, gm_ln_b)
        tla.pipe_barrier(tla.pipes.ALL)
        for row in tla.range(block_idx, rows, block_num):
            gm_x = tla.tile_view(
                gm_kw, tla.make_shape(1, HEAD_DIM), tla.make_coord(row, 0)
            )
            gm_tail = tla.make_tensor(
                gm_kw.ptr
                + row.to(tla.Int64) * tla.Int64(KW_WIDTH)
                + tla.Int64(HEAD_DIM),
                tail_layout,
            )
            gm_y = tla.tile_view(
                gm_k_norm,
                tla.make_shape(1, HEAD_DIM),
                tla.make_coord(row, 0),
            )
            gm_weights_t = tla.make_tensor(
                gm_weights.ptr + row.to(tla.Int64) * tla.Int64(32),
                tail_layout,
            )
            input_slot.lock(pipe=tla.pipes.MTE2)
            tla.copy(ub_x, gm_x)
            tla.copy(ub_tail, gm_tail)
            input_slot.unlock(pipe=tla.pipes.MTE2)
            input_slot.lock(pipe=tla.pipes.VECTOR)
            output_slot.lock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(
                    pattern=tla.mask.ALL, dtype=tla.Float32
                )
                x = tla.tile_view(
                    ub_x,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(0, 0),
                ).load()
                w_even, w_odd = tla.tile_view(
                    ub_w,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(0, 0),
                ).load(
                    tla.params.NormalLoadParams(
                        load_dist=tla.params.LoadDist.DIST_DINTLV_B32
                    )
                )
                b_even, b_odd = tla.tile_view(
                    ub_b,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(0, 0),
                ).load(
                    tla.params.NormalLoadParams(
                        load_dist=tla.params.LoadDist.DIST_DINTLV_B32
                    )
                )
                x_even = x.to(tla.Float32, widen_even)
                x_odd = x.to(tla.Float32, widen_odd)
                total = tla.add(
                    x_even.reduce(tla.ReductionOp.ADD, mask=mask),
                    x_odd.reduce(tla.ReductionOp.ADD, mask=mask),
                    mask=mask,
                )
                square_total = tla.add(
                    tla.mul(x_even, x_even, mask=mask).reduce(
                        tla.ReductionOp.ADD, mask=mask
                    ),
                    tla.mul(x_odd, x_odd, mask=mask).reduce(
                        tla.ReductionOp.ADD, mask=mask
                    ),
                    mask=mask,
                )
                mean = tla.full(
                    tla.mul(total, 1.0 / 128.0, mask=mask),
                    dtype=tla.Float32,
                )
                variance = tla.sub(
                    tla.full(
                        tla.mul(square_total, 1.0 / 128.0, mask=mask),
                        dtype=tla.Float32,
                    ),
                    tla.mul(mean, mean, mask=mask),
                    mask=mask,
                )
                rstd = tla.div(
                    tla.full(1.0, dtype=tla.Float32),
                    tla.sqrt(
                        tla.add(variance, LN_EPS, mask=mask), mask=mask
                    ),
                    mask=mask,
                )
                y_even = tla.add(
                    tla.mul(
                        tla.mul(
                            tla.sub(x_even, mean, mask=mask),
                            rstd,
                            mask=mask,
                        ),
                        w_even,
                        mask=mask,
                    ),
                    b_even,
                    mask=mask,
                )
                y_odd = tla.add(
                    tla.mul(
                        tla.mul(
                            tla.sub(x_odd, mean, mask=mask),
                            rstd,
                            mask=mask,
                        ),
                        w_odd,
                        mask=mask,
                    ),
                    b_odd,
                    mask=mask,
                )
                y = tla.add(
                    y_even.to(tla.BFloat16, cast_even),
                    y_odd.to(tla.BFloat16, cast_odd),
                )
                tla.tile_view(
                    ub_y,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(0, 0),
                ).store(y)
            output_slot.unlock(pipe=tla.pipes.VECTOR)
            input_slot.unlock(pipe=tla.pipes.VECTOR)
            output_slot.lock(pipe=tla.pipes.MTE3)
            tla.copy(gm_y, ub_y)
            tla.copy(gm_weights_t, ub_tail)
            output_slot.unlock(pipe=tla.pipes.MTE3)


@tla.kernel
def layer_norm_apply_kernel(
    gm_kw: tla.Tensor,
    gm_mean: tla.Tensor,
    gm_rstd: tla.Tensor,
    gm_ln_w: tla.Tensor,
    gm_ln_b: tla.Tensor,
    gm_k_norm: tla.Tensor,
    gm_weights: tla.Tensor,
) -> None:
    """Apply FP32 LayerNorm and affine with one lane per feature."""
    rows = gm_kw.origin_shape[0]
    block_idx = tla.arch.block_idx()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=HEAD_DIM):
            tid, _, _ = tla.arch.thread_idx()
            row = block_idx
            if row < rows:
                value = gm_kw[row, tid].to(tla.Float32)
                normalized = (
                    value - gm_mean[row, 0]
                ) * gm_rstd[row, 0]
                affine = (
                    normalized * gm_ln_w[0, tid] + gm_ln_b[0, tid]
                )
                gm_k_norm[row, tid] = affine.to(tla.BFloat16)
                if tid < 32:
                    gm_weights[row, tid] = gm_kw[row, HEAD_DIM + tid]


@tla.kernel
def affine_bf16_kernel(
    gm_norm: tla.Tensor,
    gm_ln_w: tla.Tensor,
    gm_ln_b: tla.Tensor,
    gm_out: tla.Tensor,
) -> None:
    """Apply FP32 affine to deinterleaved normalization halves and round once."""
    rows = gm_norm.origin_shape[0]
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=128):
            tid, _, _ = tla.arch.thread_idx()
            row = block_idx * 128 + tid
            if row < rows:
                for pair in tla.range_constexpr(64):
                    even = (
                        gm_norm[row, pair].to(tla.Float32)
                        * gm_ln_w[0, pair * 2]
                        + gm_ln_b[0, pair * 2]
                    )
                    odd = (
                        gm_norm[row, 64 + pair].to(tla.Float32)
                        * gm_ln_w[0, pair * 2 + 1]
                        + gm_ln_b[0, pair * 2 + 1]
                    )
                    gm_out[row, pair * 2] = even.to(tla.BFloat16)
                    gm_out[row, pair * 2 + 1] = odd.to(tla.BFloat16)


@tla.jit
def _encode_e4m3_scalar(value):
    """Scalar E4M3FN encoding with round-to-nearest-even."""
    magnitude = tla.abs(value)
    bits = magnitude.bitcast(tla.Int32)
    raw_exp = (bits >> 23) & 0xFF
    code = tla.Int32(0)
    if magnitude == tla.Float32(0.0):
        code = tla.Int32(0)
    elif raw_exp <= 120:
        sub = (magnitude * 512.0).to(
            tla.Int32,
            round_mode=tla.params.ScalarRoundMode.NEAREST_EVEN,
        )
        if sub > 7:
            code = tla.Int32(8)
        else:
            code = sub
    else:
        rounded = bits + 0x7FFFF + ((bits >> 20) & 1)
        rounded = rounded & -0x100000
        field = (rounded >> 23) - 120
        if field >= 15:
            code = tla.Int32(0x7E)
        else:
            code = (field << 3) | ((rounded >> 20) & 7)
    if value < tla.Float32(0.0):
        code = code | 0x80
    return code.to(tla.UInt8)


@tla.jit
def _store64_fp8(p_reg, ub_q, chunk):
    """Narrow 64 FP32 lanes to 64 contiguous E4M3 bytes."""
    full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    cast = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO,
        sat_mode=tla.params.SatMode.SAT,
        round_mode=tla.params.RoundMode.CAST_RINT,
    )
    packed = p_reg.to(
        tla.Float8E4M3FN, cast, mask=full
    ).bitcast(tla.UInt8)
    tla.tile_view(
        ub_q, tla.make_shape(1, 64), tla.make_coord(0, chunk)
    ).store(
        packed,
        tla.params.NormalStoreParams(
            store_dist=tla.params.StoreDist.DIST_PACK4_B32
        ),
    )


@tla.kernel
def dynamic_quant_vector_kernel(
    gm_x: tla.Tensor,
    gm_q: tla.Tensor,
    gm_scale: tla.Tensor,
) -> None:
    """Vector DynamicQuantV2 with packed FP8 register stores."""
    rows = gm_x.origin_shape[0]
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    input_slot = tla.mutex(resource="dqv_input", id=0)
    output_slot = tla.mutex(resource="dqv_output", id=1)
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    scalar_layout = tla.make_layout(
        tla.make_shape(1, 1),
        tla.make_stride(1, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_x = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_q = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_scale = tla.make_tensor(
        tla.allocate(1, tla.Float32, tla.AddressSpace.ub, 256),
        scalar_layout,
    )
    with tla.vector():
        for row in tla.range(block_idx, rows, block_num):
            gm_x_t = tla.tile_view(
                gm_x, tla.make_shape(1, HEAD_DIM), tla.make_coord(row, 0)
            )
            gm_q_t = tla.tile_view(
                gm_q, tla.make_shape(1, HEAD_DIM), tla.make_coord(row, 0)
            )
            gm_scale_t = tla.tile_view(
                gm_scale, tla.make_shape(1, 1), tla.make_coord(row, 0)
            )
            input_slot.lock(pipe=tla.pipes.MTE2)
            tla.copy(ub_x, gm_x_t)
            input_slot.unlock(pipe=tla.pipes.MTE2)
            input_slot.lock(pipe=tla.pipes.VECTOR)
            output_slot.lock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                x = tla.tile_view(
                    ub_x, tla.make_shape(1, HEAD_DIM), tla.make_coord(0, 0)
                ).load()
                x_even = x.to(tla.Float32, tla.params.CastParams())
                x_odd = x.to(
                    tla.Float32,
                    tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE),
                )
                amax = tla.max(
                    tla.abs(x_even, mask=mask),
                    tla.abs(x_odd, mask=mask),
                    mask=mask,
                ).reduce(tla.ReductionOp.MAX, mask=mask)
                scale = tla.mul(amax, 1.0 / FP8_MAX)
                inv = tla.div(
                    tla.full(FP8_MAX, dtype=tla.Float32),
                    tla.max(
                        tla.full(amax, dtype=tla.Float32),
                        tla.full(1.0e-12, dtype=tla.Float32),
                        mask=mask,
                    ),
                    mask=mask,
                )
                packed0, packed1 = tla.interleave(x_even, x_odd)
                _store64_fp8(tla.mul(packed0, inv, mask=mask), ub_q, 0)
                _store64_fp8(tla.mul(packed1, inv, mask=mask), ub_q, 1)
                tla.tile_view(
                    ub_scale, tla.make_shape(1, 1), tla.make_coord(0, 0)
                ).store(scale)
            output_slot.unlock(pipe=tla.pipes.VECTOR)
            input_slot.unlock(pipe=tla.pipes.VECTOR)
            output_slot.lock(pipe=tla.pipes.MTE3)
            tla.copy(gm_q_t, ub_q)
            tla.copy(gm_scale_t, ub_scale)
            output_slot.unlock(pipe=tla.pipes.MTE3)


@tla.kernel
def dynamic_quant_tile16_kernel(
    gm_x: tla.Tensor,
    gm_q: tla.Tensor,
    gm_scale: tla.Tensor,
) -> None:
    """DynamicQuant over contiguous 16-row tiles with one load/store each."""
    tile_rows = 32
    rows = gm_x.origin_shape[0]
    total_tiles = rows // tile_rows
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    input_slot = tla.mutex(resource="dqt_input", id=0)
    output_slot = tla.mutex(resource="dqt_output", id=1)
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    tile_layout = tla.make_layout(
        tla.make_shape(tile_rows, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_x_ptr = tla.allocate(
        tile_rows * HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256
    )
    ub_q_ptr = tla.allocate(
        tile_rows * HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256
    )
    ub_scale_ptr = tla.allocate(
        tile_rows * 64, tla.Float32, tla.AddressSpace.ub, 256
    )
    with tla.vector():
        ub_x = tla.make_tensor(ub_x_ptr, tile_layout)
        ub_q = tla.make_tensor(ub_q_ptr, tile_layout)
        ub_scale = tla.make_tensor(
            ub_scale_ptr,
            tla.make_layout(
                tla.make_shape(tile_rows, 1),
                tla.make_stride(64, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        for tile in tla.range(block_idx, total_tiles, block_num):
            gm_x_tile = tla.tile_view(
                gm_x,
                tla.make_shape(tile_rows, HEAD_DIM),
                tla.make_coord(tile, 0),
            )
            gm_q_tile = tla.tile_view(
                gm_q,
                tla.make_shape(tile_rows, HEAD_DIM),
                tla.make_coord(tile, 0),
            )
            input_slot.lock(pipe=tla.pipes.MTE2)
            tla.copy(ub_x, gm_x_tile)
            input_slot.unlock(pipe=tla.pipes.MTE2)
            input_slot.lock(pipe=tla.pipes.VECTOR)
            output_slot.lock(pipe=tla.pipes.VECTOR)
            for local_row in tla.range(0, tile_rows, 1):
                ub_q_row = tla.make_tensor(
                    ub_q_ptr + local_row * HEAD_DIM,
                    row_layout,
                )
                with tla.vec.func(mode="simd"):
                    mask = tla.create_mask(
                        pattern=tla.mask.ALL, dtype=tla.Float32
                    )
                    x = tla.tile_view(
                        ub_x,
                        tla.make_shape(1, HEAD_DIM),
                        tla.make_coord(local_row, 0),
                    ).load()
                    x_even = x.to(tla.Float32, tla.params.CastParams())
                    x_odd = x.to(
                        tla.Float32,
                        tla.params.CastParams(
                            reg_slot=tla.params.RegSlot.ONE
                        ),
                    )
                    amax = tla.max(
                        tla.abs(x_even, mask=mask),
                        tla.abs(x_odd, mask=mask),
                        mask=mask,
                    ).reduce(tla.ReductionOp.MAX, mask=mask)
                    scale = tla.mul(amax, 1.0 / FP8_MAX)
                    inv = tla.div(
                        tla.full(FP8_MAX, dtype=tla.Float32),
                        tla.max(
                            tla.full(amax, dtype=tla.Float32),
                            tla.full(1.0e-12, dtype=tla.Float32),
                            mask=mask,
                        ),
                        mask=mask,
                    )
                    packed0, packed1 = tla.interleave(x_even, x_odd)
                    _store64_fp8(
                        tla.mul(packed0, inv, mask=mask), ub_q_row, 0
                    )
                    _store64_fp8(
                        tla.mul(packed1, inv, mask=mask), ub_q_row, 1
                    )
                    tla.tile_view(
                        ub_scale,
                        tla.make_shape(1, 1),
                        tla.make_coord(local_row, 0),
                    ).store(scale)
            output_slot.unlock(pipe=tla.pipes.VECTOR)
            input_slot.unlock(pipe=tla.pipes.VECTOR)
            output_slot.lock(pipe=tla.pipes.MTE3)
            for out_row in tla.range(0, tile_rows, 1):
                gm_q_row = tla.tile_view(
                    gm_q,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(tile * tile_rows + out_row, 0),
                )
                ub_q_row_out = tla.tile_view(
                    ub_q,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(out_row, 0),
                )
                tla.copy(gm_q_row, ub_q_row_out)
                gm_scale_row = tla.tile_view(
                    gm_scale,
                    tla.make_shape(1, 1),
                    tla.make_coord(tile * tile_rows + out_row, 0),
                )
                ub_scale_row = tla.tile_view(
                    ub_scale,
                    tla.make_shape(1, 1),
                    tla.make_coord(out_row, 0),
                )
                tla.copy(gm_scale_row, ub_scale_row)
            output_slot.unlock(pipe=tla.pipes.MTE3)


@tla.kernel
def dynamic_quant_cache_vector_kernel(
    gm_x: tla.Tensor,
    gm_cache: tla.Tensor,
    gm_scale_cache: tla.Tensor,
    gm_slots: tla.Tensor,
) -> None:
    """DynamicQuant K and write the packed FP8 row directly to paged cache."""
    rows = gm_x.origin_shape[0]
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    input_slot = tla.mutex(resource="dqk_input", id=0)
    output_slot = tla.mutex(resource="dqk_output", id=1)
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    scalar_layout = tla.make_layout(
        tla.make_shape(1, 1),
        tla.make_stride(1, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_x = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_q = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_scale = tla.make_tensor(
        tla.allocate(1, tla.Float32, tla.AddressSpace.ub, 256),
        scalar_layout,
    )
    with tla.vector():
        for row in tla.range(block_idx, rows, block_num):
            gm_x_t = tla.tile_view(
                gm_x, tla.make_shape(1, HEAD_DIM), tla.make_coord(row, 0)
            )
            input_slot.lock(pipe=tla.pipes.MTE2)
            tla.copy(ub_x, gm_x_t)
            input_slot.unlock(pipe=tla.pipes.MTE2)
            input_slot.lock(pipe=tla.pipes.VECTOR)
            output_slot.lock(pipe=tla.pipes.VECTOR)
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                x = tla.tile_view(
                    ub_x, tla.make_shape(1, HEAD_DIM), tla.make_coord(0, 0)
                ).load()
                x_even = x.to(tla.Float32, tla.params.CastParams())
                x_odd = x.to(
                    tla.Float32,
                    tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE),
                )
                amax = tla.max(
                    tla.abs(x_even, mask=mask),
                    tla.abs(x_odd, mask=mask),
                    mask=mask,
                ).reduce(tla.ReductionOp.MAX, mask=mask)
                scale = tla.mul(amax, 1.0 / FP8_MAX)
                inv = tla.div(
                    tla.full(FP8_MAX, dtype=tla.Float32),
                    tla.max(
                        tla.full(amax, dtype=tla.Float32),
                        tla.full(1.0e-12, dtype=tla.Float32),
                        mask=mask,
                    ),
                    mask=mask,
                )
                packed0, packed1 = tla.interleave(x_even, x_odd)
                _store64_fp8(tla.mul(packed0, inv, mask=mask), ub_q, 0)
                _store64_fp8(tla.mul(packed1, inv, mask=mask), ub_q, 1)
                tla.tile_view(
                    ub_scale, tla.make_shape(1, 1), tla.make_coord(0, 0)
                ).store(scale)
            output_slot.unlock(pipe=tla.pipes.VECTOR)
            input_slot.unlock(pipe=tla.pipes.VECTOR)
            slot = gm_slots[row, 0].to(tla.Int64)
            gm_cache_t = tla.make_tensor(
                gm_cache.ptr + slot * tla.Int64(HEAD_DIM),
                row_layout,
            )
            gm_scale_t = tla.make_tensor(
                gm_scale_cache.ptr + slot,
                scalar_layout,
            )
            output_slot.lock(pipe=tla.pipes.MTE3)
            tla.copy(gm_cache_t, ub_q)
            tla.copy(gm_scale_t, ub_scale)
            output_slot.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _quantize_k_cache_row(
    gm_k_out,
    gm_cache,
    gm_scale_cache,
    gm_slots,
    row,
    ub_x,
    ub_q,
    ub_scale,
    input_slot,
    output_slot,
):
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    scalar_layout = tla.make_layout(
        tla.make_shape(1, 1),
        tla.make_stride(1, 1),
        layoutTag=tla.arch.RowMajor,
    )
    gm_x = tla.tile_view(
        gm_k_out,
        tla.make_shape(1, HEAD_DIM),
        tla.make_coord(row, 0),
    )
    input_slot.lock(pipe=tla.pipes.MTE2)
    tla.copy(ub_x, gm_x)
    input_slot.unlock(pipe=tla.pipes.MTE2)
    input_slot.lock(pipe=tla.pipes.VECTOR)
    output_slot.lock(pipe=tla.pipes.VECTOR)
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        x0 = tla.tile_view(
            ub_x,
            tla.make_shape(1, 64),
            tla.make_coord(0, 0),
        ).load(
            tla.params.NormalLoadParams(
                load_dist=tla.params.LoadDist.DIST_UNPACK_B16
            )
        ).to(tla.Float32, tla.params.CastParams())
        x1 = tla.tile_view(
            ub_x,
            tla.make_shape(1, 64),
            tla.make_coord(0, 1),
        ).load(
            tla.params.NormalLoadParams(
                load_dist=tla.params.LoadDist.DIST_UNPACK_B16
            )
        ).to(tla.Float32, tla.params.CastParams())
        amax = tla.max(
            tla.abs(x0, mask=mask),
            tla.abs(x1, mask=mask),
            mask=mask,
        ).reduce(tla.ReductionOp.MAX, mask=mask)
        scale = tla.mul(amax, 1.0 / FP8_MAX)
        inv = tla.div(
            tla.full(FP8_MAX, dtype=tla.Float32),
            tla.max(
                tla.full(amax, dtype=tla.Float32),
                tla.full(1.0e-12, dtype=tla.Float32),
                mask=mask,
            ),
            mask=mask,
        )
        _store64_fp8(
            tla.mul(x0, inv, mask=mask), ub_q, 0
        )
        _store64_fp8(
            tla.mul(x1, inv, mask=mask), ub_q, 1
        )
        tla.tile_view(
            ub_scale,
            tla.make_shape(1, 1),
            tla.make_coord(0, 0),
        ).store(scale)
    output_slot.unlock(pipe=tla.pipes.VECTOR)
    input_slot.unlock(pipe=tla.pipes.VECTOR)

    slot = gm_slots[row, 0].to(tla.Int64)
    gm_cache_row = tla.make_tensor(
        gm_cache.ptr + slot * tla.Int64(HEAD_DIM),
        row_layout,
    )
    gm_scale = tla.make_tensor(
        gm_scale_cache.ptr + slot,
        scalar_layout,
    )
    output_slot.lock(pipe=tla.pipes.MTE3)
    tla.copy(gm_cache_row, ub_q)
    tla.copy(gm_scale, ub_scale)
    output_slot.unlock(pipe=tla.pipes.MTE3)


@tla.kernel
def k_hadamard_quant_cache_gm_kernel(
    gm_k_norm: tla.Tensor,
    gm_had: tla.Tensor,
    gm_k_out: tla.Tensor,
    gm_cache: tla.Tensor,
    gm_scale_cache: tla.Tensor,
    gm_slots: tla.Tensor,
) -> None:
    """Cube Hadamard publishes BF16, then two AIVs quantize into paged cache."""
    block_m = 16
    half_m = block_m // 2
    l0_k = 32
    rows = gm_k_norm.origin_shape[0]
    dtype_ab = gm_k_norm.ptr.dtype
    block_idx = tla.arch.block_idx()

    l1_loaded = tla.flag("kg_l1", tla.pipes.MTE2, tla.pipes.MTE1)
    l0_ready = tla.flag("kg_l0", tla.pipes.MTE1, tla.pipes.CUBE)
    l0_free = tla.flag("kg_l0_free", tla.pipes.CUBE, tla.pipes.MTE1)
    mmad_done = tla.flag("kg_mmad", tla.pipes.CUBE, tla.pipes.FIX)
    k_ready = tla.cross_flag("kg_ready")
    input_slot = tla.mutex(resource="kg_input", id=0)
    output_slot = tla.mutex(resource="kg_output", id=1)

    l1a_ptr = tla.allocate(block_m * HEAD_DIM, dtype_ab, tla.AddressSpace.l1, 512)
    l1b_ptr = tla.allocate(HEAD_DIM * HEAD_DIM, dtype_ab, tla.AddressSpace.l1, 512)
    l0a_ptr = tla.allocate(block_m * l0_k, dtype_ab, tla.AddressSpace.l0a, 512)
    l0b_ptr = tla.allocate(l0_k * HEAD_DIM, dtype_ab, tla.AddressSpace.l0b, 512)
    l0c_ptr = tla.allocate(block_m * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024)
    ub_x_ptr = tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256)
    ub_q_ptr = tla.allocate(HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256)
    ub_scale_ptr = tla.allocate(1, tla.Float32, tla.AddressSpace.ub, 256)

    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    scalar_layout = tla.make_layout(
        tla.make_shape(1, 1),
        tla.make_stride(1, 1),
        layoutTag=tla.arch.RowMajor,
    )

    with tla.cube():
        gm_a = tla.tile_view(
            gm_k_norm,
            tla.make_shape(block_m, HEAD_DIM),
            tla.make_coord(block_idx, 0),
        )
        gm_b = tla.tile_view(
            gm_had,
            tla.make_shape(HEAD_DIM, HEAD_DIM),
            tla.make_coord(0, 0),
        )
        gm_c = tla.tile_view(
            gm_k_out,
            tla.make_shape(block_m, HEAD_DIM),
            tla.make_coord(block_idx, 0),
        )
        m_valid = gm_a.origin_shape[0]
        l1_a = tla.make_tensor(
            l1a_ptr,
            tla.make_layout_with_tag(
                (block_m, HEAD_DIM), dtype_ab, tla.arch.zN
            ),
        )
        l1_b = tla.make_tensor(
            l1b_ptr,
            tla.make_layout_with_tag(
                (HEAD_DIM, HEAD_DIM), dtype_ab, tla.arch.zN
            ),
        )
        tla.copy(
            tla.tile_view(
                l1_a,
                tla.make_shape(m_valid, HEAD_DIM),
                tla.make_coord(0, 0),
            ),
            gm_a,
        )
        if m_valid < block_m:
            tla.tile_view(
                l1_a,
                tla.make_shape(block_m - m_valid, HEAD_DIM),
                tla.make_coord(m_valid, 0),
            ).fill(0)
        tla.copy(l1_b, gm_b)
        tla.set_flag(l1_loaded)
        tla.wait_flag(l1_loaded)
        tla.set_flag(l0_free)

        l0_c = tla.make_tensor(
            l0c_ptr,
            tla.make_layout_with_tag(
                (block_m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout
            ),
        )
        for kk in tla.range(0, HEAD_DIM // l0_k, 1):
            l1_a_k = tla.tile_view(
                l1_a,
                tla.make_shape(block_m, l0_k),
                tla.make_coord(0, kk),
            )
            l1_b_k = tla.tile_view(
                l1_b,
                tla.make_shape(l0_k, HEAD_DIM),
                tla.make_coord(kk, 0),
            )
            l0_a = tla.make_tensor_like(l0a_ptr, l1_a_k, tla.arch.zN)
            l0_b = tla.make_tensor_like(l0b_ptr, l1_b_k, tla.arch.nZ)
            tla.wait_flag(l0_free)
            tla.copy(l0_a, l1_a_k)
            tla.copy(l0_b, l1_b_k)
            tla.set_flag(l0_ready)
            tla.wait_flag(l0_ready)
            tla.mmad(
                l0_c,
                l0_a,
                l0_b,
                init_c=(kk == 0),
                unit_flag=0b11
                if kk == HEAD_DIM // l0_k - 1
                else 0b10,
            )
            tla.set_flag(l0_free)

        tla.wait_flag(l0_free)
        tla.copy(
            tla.tile_view(
                gm_c,
                tla.make_shape(m_valid, HEAD_DIM),
                tla.make_coord(0, 0),
            ),
            tla.tile_view(
                l0_c,
                tla.make_shape(m_valid, HEAD_DIM),
                tla.make_coord(0, 0),
            ),
            tla.params.CopyL0C2DstParams(unit_flag=0b11),
        )
        tla.set_flag(mmad_done)
        tla.wait_flag(mmad_done)
        tla.cross_core_set_flag(k_ready, tla.pipes.FIX)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        vec_idx = tla.arch.sub_block_idx()
        ub_x = tla.make_tensor(ub_x_ptr, row_layout)
        ub_q = tla.make_tensor(ub_q_ptr, row_layout)
        ub_scale = tla.make_tensor(ub_scale_ptr, scalar_layout)
        tla.cross_core_wait_flag(k_ready, tla.pipes.VECTOR)
        first_row = block_idx * block_m + vec_idx * half_m
        if first_row < rows:
            _quantize_k_cache_row(
                gm_k_out,
                gm_cache,
                gm_scale_cache,
                gm_slots,
                first_row,
                ub_x,
                ub_q,
                ub_scale,
                input_slot,
                output_slot,
            )

        for local_row in tla.range_constexpr(half_m):
            row = block_idx * block_m + vec_idx * half_m + local_row
            if row < rows:
                gm_x = tla.tile_view(
                    gm_k_out,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(row, 0),
                )
                input_slot.lock(pipe=tla.pipes.MTE2)
                tla.copy(ub_x, gm_x)
                input_slot.unlock(pipe=tla.pipes.MTE2)
                input_slot.lock(pipe=tla.pipes.VECTOR)
                output_slot.lock(pipe=tla.pipes.VECTOR)
                with tla.vec.func(mode="simd"):
                    mask = tla.create_mask(
                        pattern=tla.mask.ALL, dtype=tla.Float32
                    )
                    x0 = tla.tile_view(
                        ub_x,
                        tla.make_shape(1, 64),
                        tla.make_coord(0, 0),
                    ).load(
                        tla.params.NormalLoadParams(
                            load_dist=tla.params.LoadDist.DIST_UNPACK_B16
                        )
                    ).to(tla.Float32, tla.params.CastParams())
                    x1 = tla.tile_view(
                        ub_x,
                        tla.make_shape(1, 64),
                        tla.make_coord(0, 1),
                    ).load(
                        tla.params.NormalLoadParams(
                            load_dist=tla.params.LoadDist.DIST_UNPACK_B16
                        )
                    ).to(tla.Float32, tla.params.CastParams())
                    amax = tla.max(
                        tla.abs(x0, mask=mask),
                        tla.abs(x1, mask=mask),
                        mask=mask,
                    ).reduce(tla.ReductionOp.MAX, mask=mask)
                    scale = tla.mul(amax, 1.0 / FP8_MAX)
                    inv = tla.div(
                        tla.full(FP8_MAX, dtype=tla.Float32),
                        tla.max(
                            tla.full(amax, dtype=tla.Float32),
                            tla.full(1.0e-12, dtype=tla.Float32),
                            mask=mask,
                        ),
                        mask=mask,
                    )
                    _store64_fp8(
                        tla.mul(x0, inv, mask=mask), ub_q, 0
                    )
                    _store64_fp8(
                        tla.mul(x1, inv, mask=mask), ub_q, 1
                    )
                    tla.tile_view(
                        ub_scale,
                        tla.make_shape(1, 1),
                        tla.make_coord(0, 0),
                    ).store(scale)
                output_slot.unlock(pipe=tla.pipes.VECTOR)
                input_slot.unlock(pipe=tla.pipes.VECTOR)

                slot = gm_slots[row, 0].to(tla.Int64)
                gm_cache_row = tla.make_tensor(
                    gm_cache.ptr + slot * tla.Int64(HEAD_DIM),
                    row_layout,
                )
                gm_scale = tla.make_tensor(
                    gm_scale_cache.ptr + slot,
                    scalar_layout,
                )
                output_slot.lock(pipe=tla.pipes.MTE3)
                tla.copy(gm_cache_row, ub_q)
                tla.copy(gm_scale, ub_scale)
                output_slot.unlock(pipe=tla.pipes.MTE3)

        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def combined_qk_post_t96_kernel(
    gm_post: tla.Tensor,
    gm_had: tla.Tensor,
    gm_q_fp8: tla.Tensor,
    gm_q_scale: tla.Tensor,
    gm_k_out: tla.Tensor,
    gm_cache: tla.Tensor,
    gm_scale_cache: tla.Tensor,
    gm_slots: tla.Tensor,
) -> None:
    """One C1V2 wave for Q and K Hadamard plus their row epilogues."""
    block_m = 128
    half_m = block_m // 2
    l0_k = 64
    rows = gm_q_fp8.origin_shape[0]
    q_blocks = (rows + block_m - 1) // block_m
    k_rows = gm_k_out.origin_shape[0]
    dtype_ab = gm_post.ptr.dtype
    block_idx = tla.arch.block_idx()

    l1_loaded = tla.flag("qkp_l1", tla.pipes.MTE2, tla.pipes.MTE1)
    l0_ready = tla.flag("qkp_l0", tla.pipes.MTE1, tla.pipes.CUBE)
    l0_free = tla.flag("qkp_l0_free", tla.pipes.CUBE, tla.pipes.MTE1)
    done = tla.flag("qkp_done", tla.pipes.CUBE, tla.pipes.FIX)
    had_ready = tla.cross_flag("qkp_ready")
    scale_ready = tla.flag(
        "qkp_scale_ready", tla.pipes.VECTOR, tla.pipes.MTE3
    )
    input_slot = tla.mutex(resource="qkp_input", id=0)
    output_slot = tla.mutex(resource="qkp_output", id=1)

    l1a_ptr = tla.allocate(block_m * HEAD_DIM, dtype_ab, tla.AddressSpace.l1, 512)
    l1b_ptr = tla.allocate(HEAD_DIM * HEAD_DIM, dtype_ab, tla.AddressSpace.l1, 512)
    l0a_ptr = tla.allocate(block_m * l0_k, dtype_ab, tla.AddressSpace.l0a, 512)
    l0b_ptr = tla.allocate(l0_k * HEAD_DIM, dtype_ab, tla.AddressSpace.l0b, 512)
    l0c_ptr = tla.allocate(
        block_m * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024
    )
    ub_had_ptr = tla.allocate(
        block_m * HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256
    )
    ub_q_ptr = tla.allocate(
        half_m * HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256
    )
    ub_scale_ptr = tla.allocate(
        half_m, tla.Float32, tla.AddressSpace.ub, 256
    )
    ub_k_x_ptr = tla.allocate(
        HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256
    )
    ub_k_q_ptr = tla.allocate(
        HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256
    )
    ub_k_scale_ptr = tla.allocate(
        1, tla.Float32, tla.AddressSpace.ub, 256
    )
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    scalar_layout = tla.make_layout(
        tla.make_shape(1, 1),
        tla.make_stride(1, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_k_x = tla.make_tensor(ub_k_x_ptr, row_layout)
    ub_k_q = tla.make_tensor(ub_k_q_ptr, row_layout)
    ub_k_scale = tla.make_tensor(ub_k_scale_ptr, scalar_layout)

    with tla.cube():
        l1_a = tla.make_tensor(
            l1a_ptr,
            tla.make_layout_with_tag(
                (block_m, HEAD_DIM), dtype_ab, tla.arch.zN
            ),
        )
        l1_b = tla.make_tensor(
            l1b_ptr,
            tla.make_layout_with_tag(
                (HEAD_DIM, HEAD_DIM), dtype_ab, tla.arch.zN
            ),
        )
        gm_a = tla.tile_view(
            gm_post,
            tla.make_shape(block_m, HEAD_DIM),
            tla.make_coord(block_idx, 0),
        )
        m_valid = gm_a.origin_shape[0]
        tla.copy(
            tla.tile_view(
                l1_a,
                tla.make_shape(m_valid, HEAD_DIM),
                tla.make_coord(0, 0),
            ),
            gm_a,
        )
        if m_valid < block_m:
            tla.tile_view(
                l1_a,
                tla.make_shape(block_m - m_valid, HEAD_DIM),
                tla.make_coord(m_valid, 0),
            ).fill(0)

        gm_b = tla.tile_view(
            gm_had,
            tla.make_shape(HEAD_DIM, HEAD_DIM),
            tla.make_coord(0, 0),
        )
        tla.copy(l1_b, gm_b)
        tla.set_flag(l1_loaded)
        tla.wait_flag(l1_loaded)
        tla.set_flag(l0_free)

        l0_c = tla.make_tensor(
            l0c_ptr,
            tla.make_layout_with_tag(
                (block_m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout
            ),
        )
        for kk in tla.range(0, HEAD_DIM // l0_k, 1):
            l1_a_k = tla.tile_view(
                l1_a,
                tla.make_shape(block_m, l0_k),
                tla.make_coord(0, kk),
            )
            l1_b_k = tla.tile_view(
                l1_b,
                tla.make_shape(l0_k, HEAD_DIM),
                tla.make_coord(kk, 0),
            )
            l0_a = tla.make_tensor_like(l0a_ptr, l1_a_k, tla.arch.zN)
            l0_b = tla.make_tensor_like(l0b_ptr, l1_b_k, tla.arch.nZ)
            tla.wait_flag(l0_free)
            tla.copy(l0_a, l1_a_k)
            tla.copy(l0_b, l1_b_k)
            tla.set_flag(l0_ready)
            tla.wait_flag(l0_ready)
            tla.mmad(
                l0_c,
                l0_a,
                l0_b,
                init_c=(kk == 0),
                unit_flag=0b11
                if kk == HEAD_DIM // l0_k - 1
                else 0b10,
            )
            tla.set_flag(l0_free)

        tla.wait_flag(l0_free)
        ub_had = tla.make_tensor(
            ub_had_ptr,
            tla.make_layout(
                tla.make_shape(block_m, HEAD_DIM),
                tla.make_stride(HEAD_DIM, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        if block_idx < q_blocks:
            tla.copy(
                ub_had,
                l0_c,
                tla.params.CopyL0C2DstParams(
                    unit_flag=0b11,
                    l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M,
                ),
            )
        else:
            tla.copy(
                tla.tile_view(
                    gm_k_out,
                    tla.make_shape(k_rows, HEAD_DIM),
                    tla.make_coord(0, 0),
                ),
                tla.tile_view(
                    l0_c,
                    tla.make_shape(k_rows, HEAD_DIM),
                    tla.make_coord(0, 0),
                ),
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )
        tla.set_flag(done)
        tla.wait_flag(done)
        tla.pipe_barrier(tla.pipes.FIX)
        tla.cross_core_set_flag(had_ready, tla.pipes.FIX)
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        vec_idx = tla.arch.sub_block_idx()
        tla.cross_core_wait_flag(had_ready, tla.pipes.VECTOR)
        tla.pipe_barrier(tla.pipes.ALL)
        if block_idx < q_blocks:
            start = block_idx * block_m + vec_idx * half_m
            _quantize_q_ub_tile32(
                ub_had_ptr,
                gm_q_fp8,
                gm_q_scale,
                start,
                rows,
                ub_q_ptr,
                ub_scale_ptr,
                output_slot,
                scale_ready,
                half_m,
            )
        else:
            for local_row in tla.range(0, half_m, 1):
                row = vec_idx * half_m + local_row
                if row < k_rows:
                    _quantize_k_cache_row(
                        gm_k_out,
                        gm_cache,
                        gm_scale_cache,
                        gm_slots,
                        row,
                        ub_k_x,
                        ub_k_q,
                        ub_k_scale,
                        input_slot,
                        output_slot,
                    )
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def combined_qk_post_t96_wave_kernel(
    gm_post: tla.Tensor,
    gm_had: tla.Tensor,
    gm_q_fp8: tla.Tensor,
    gm_q_scale: tla.Tensor,
    gm_k_out: tla.Tensor,
    gm_cache: tla.Tensor,
    gm_scale_cache: tla.Tensor,
    gm_slots: tla.Tensor,
    _l0_k: tla.Constexpr[int],
) -> None:
    """T=96 Q M128 blocks plus K M16 blocks in one C1V2 launch."""
    q_block_m = 128
    q_half_m = 64
    k_block_m = 16
    k_half_m = 8
    l0_k = _l0_k
    q_rows = gm_post.origin_shape[0] - gm_k_out.origin_shape[0]
    q_blocks = (q_rows + q_block_m - 1) // q_block_m
    k_rows = gm_k_out.origin_shape[0]
    dtype_ab = gm_post.ptr.dtype
    block_idx = tla.arch.block_idx()

    l1_loaded = tla.flag("qkw_l1", tla.pipes.MTE2, tla.pipes.MTE1)
    l0_ready = tla.flag("qkw_l0", tla.pipes.MTE1, tla.pipes.CUBE)
    l0_free = tla.flag("qkw_l0_free", tla.pipes.CUBE, tla.pipes.MTE1)
    done = tla.flag("qkw_done", tla.pipes.CUBE, tla.pipes.FIX)
    had_ready = tla.cross_flag("qkw_ready")
    scale_ready = tla.flag(
        "qkw_scale_ready", tla.pipes.VECTOR, tla.pipes.MTE3
    )
    input_slot = tla.mutex(resource="qkw_input", id=0)
    output_slot = tla.mutex(resource="qkw_output", id=1)

    l1a_ptr = tla.allocate(q_block_m * HEAD_DIM, dtype_ab, tla.AddressSpace.l1, 512)
    l1b_ptr = tla.allocate(HEAD_DIM * HEAD_DIM, dtype_ab, tla.AddressSpace.l1, 512)
    l0a_ptr = tla.allocate(q_block_m * l0_k, dtype_ab, tla.AddressSpace.l0a, 512)
    l0b_ptr = tla.allocate(l0_k * HEAD_DIM, dtype_ab, tla.AddressSpace.l0b, 512)
    l0c_ptr = tla.allocate(
        q_block_m * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024
    )
    ub_had_ptr = tla.allocate(
        q_block_m * HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256
    )
    ub_q_ptr = tla.allocate(
        q_half_m * HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256
    )
    ub_scale_ptr = tla.allocate(
        q_half_m, tla.Float32, tla.AddressSpace.ub, 256
    )
    ub_k_x_ptr = tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256)
    ub_k_q_ptr = tla.allocate(HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256)
    ub_k_scale_ptr = tla.allocate(1, tla.Float32, tla.AddressSpace.ub, 256)
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    scalar_layout = tla.make_layout(
        tla.make_shape(1, 1),
        tla.make_stride(1, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_k_x = tla.make_tensor(ub_k_x_ptr, row_layout)
    ub_k_q = tla.make_tensor(ub_k_q_ptr, row_layout)
    ub_k_scale = tla.make_tensor(ub_k_scale_ptr, scalar_layout)
    l1_b = tla.make_tensor(
        l1b_ptr,
        tla.make_layout_with_tag(
            (HEAD_DIM, HEAD_DIM), dtype_ab, tla.arch.zN
        ),
    )

    with tla.cube():
        gm_b = tla.tile_view(
            gm_had,
            tla.make_shape(HEAD_DIM, HEAD_DIM),
            tla.make_coord(0, 0),
        )
        tla.copy(l1_b, gm_b)
        if block_idx < q_blocks:
            l1_a = tla.make_tensor(
                l1a_ptr,
                tla.make_layout_with_tag(
                    (q_block_m, HEAD_DIM), dtype_ab, tla.arch.zN
                ),
            )
            gm_a = tla.tile_view(
                gm_post,
                tla.make_shape(q_block_m, HEAD_DIM),
                tla.make_coord(block_idx, 0),
            )
            m_valid = gm_a.origin_shape[0]
            tla.copy(
                tla.tile_view(
                    l1_a,
                    tla.make_shape(m_valid, HEAD_DIM),
                    tla.make_coord(0, 0),
                ),
                gm_a,
            )
            if m_valid < q_block_m:
                tla.tile_view(
                    l1_a,
                    tla.make_shape(q_block_m - m_valid, HEAD_DIM),
                    tla.make_coord(m_valid, 0),
                ).fill(0)
            tla.set_flag(l1_loaded)
            tla.wait_flag(l1_loaded)
            tla.set_flag(l0_free)

            l0_c = tla.make_tensor(
                l0c_ptr,
                tla.make_layout_with_tag(
                    (q_block_m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout
                ),
            )
            for kk in tla.range(0, HEAD_DIM // l0_k, 1):
                l1_a_k = tla.tile_view(
                    l1_a,
                    tla.make_shape(q_block_m, l0_k),
                    tla.make_coord(0, kk),
                )
                l1_b_k = tla.tile_view(
                    l1_b,
                    tla.make_shape(l0_k, HEAD_DIM),
                    tla.make_coord(kk, 0),
                )
                l0_a = tla.make_tensor_like(l0a_ptr, l1_a_k, tla.arch.zN)
                l0_b = tla.make_tensor_like(l0b_ptr, l1_b_k, tla.arch.nZ)
                tla.wait_flag(l0_free)
                tla.copy(l0_a, l1_a_k)
                tla.copy(l0_b, l1_b_k)
                tla.set_flag(l0_ready)
                tla.wait_flag(l0_ready)
                tla.mmad(
                    l0_c,
                    l0_a,
                    l0_b,
                    init_c=(kk == 0),
                    unit_flag=0b11
                    if kk == HEAD_DIM // l0_k - 1
                    else 0b10,
                )
                tla.set_flag(l0_free)
            tla.wait_flag(l0_free)
            ub_had = tla.make_tensor(
                ub_had_ptr,
                tla.make_layout(
                    tla.make_shape(q_block_m, HEAD_DIM),
                    tla.make_stride(HEAD_DIM, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            tla.copy(
                ub_had,
                l0_c,
                tla.params.CopyL0C2DstParams(
                    unit_flag=0b11,
                    l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M,
                ),
            )
        else:
            k_block = block_idx - q_blocks
            k_base = k_block * k_block_m
            l1_ak = tla.make_tensor(
                l1a_ptr,
                tla.make_layout_with_tag(
                    (k_block_m, HEAD_DIM), dtype_ab, tla.arch.zN
                ),
            )
            gm_a_k = tla.make_tensor(
                gm_post.ptr
                + (q_rows + k_base).to(tla.Int64) * tla.Int64(HEAD_DIM),
                tla.make_layout_with_tag(
                    (k_block_m, HEAD_DIM), dtype_ab, tla.arch.RowMajor
                ),
            )
            m_valid_k = gm_a_k.origin_shape[0]
            tla.copy(
                tla.tile_view(
                    l1_ak,
                    tla.make_shape(m_valid_k, HEAD_DIM),
                    tla.make_coord(0, 0),
                ),
                gm_a_k,
            )
            if m_valid_k < k_block_m:
                tla.tile_view(
                    l1_ak,
                    tla.make_shape(k_block_m - m_valid_k, HEAD_DIM),
                    tla.make_coord(m_valid_k, 0),
                ).fill(0)
            tla.set_flag(l1_loaded)
            tla.wait_flag(l1_loaded)
            tla.set_flag(l0_free)
            l0_ck = tla.make_tensor(
                l0c_ptr,
                tla.make_layout_with_tag(
                    (k_block_m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout
                ),
            )
            for kk in tla.range(0, HEAD_DIM // l0_k, 1):
                l1_a_k = tla.tile_view(
                    l1_ak,
                    tla.make_shape(k_block_m, l0_k),
                    tla.make_coord(0, kk),
                )
                l1_b_k = tla.tile_view(
                    l1_b,
                    tla.make_shape(l0_k, HEAD_DIM),
                    tla.make_coord(kk, 0),
                )
                l0_a_k = tla.make_tensor_like(l0a_ptr, l1_a_k, tla.arch.zN)
                l0_b_k = tla.make_tensor_like(l0b_ptr, l1_b_k, tla.arch.nZ)
                tla.wait_flag(l0_free)
                tla.copy(l0_a_k, l1_a_k)
                tla.copy(l0_b_k, l1_b_k)
                tla.set_flag(l0_ready)
                tla.wait_flag(l0_ready)
                tla.mmad(
                    l0_ck,
                    l0_a_k,
                    l0_b_k,
                    init_c=(kk == 0),
                    unit_flag=0b11
                    if kk == HEAD_DIM // l0_k - 1
                    else 0b10,
                )
                tla.set_flag(l0_free)
            tla.wait_flag(l0_free)
            tla.copy(
                tla.tile_view(
                    gm_k_out,
                    tla.make_shape(m_valid_k, HEAD_DIM),
                    tla.make_coord(k_block, 0),
                ),
                tla.tile_view(
                    l0_ck,
                    tla.make_shape(m_valid_k, HEAD_DIM),
                    tla.make_coord(0, 0),
                ),
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )
        tla.set_flag(done)
        tla.wait_flag(done)
        tla.pipe_barrier(tla.pipes.FIX)
        tla.cross_core_set_flag(had_ready, tla.pipes.FIX)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        vec_idx = tla.arch.sub_block_idx()
        tla.cross_core_wait_flag(had_ready, tla.pipes.VECTOR)
        tla.pipe_barrier(tla.pipes.ALL)
        if block_idx < q_blocks:
            start = block_idx * q_block_m + vec_idx * q_half_m
            _quantize_q_ub_tile32(
                ub_had_ptr,
                gm_q_fp8,
                gm_q_scale,
                start,
                q_rows,
                ub_q_ptr,
                ub_scale_ptr,
                output_slot,
                scale_ready,
                q_half_m,
            )
        else:
            k_block = block_idx - q_blocks
            for local_row in tla.range(0, k_half_m, 1):
                row = k_block * k_block_m + vec_idx * k_half_m + local_row
                if row < k_rows:
                    _quantize_k_cache_row(
                        gm_k_out,
                        gm_cache,
                        gm_scale_cache,
                        gm_slots,
                        row,
                        ub_k_x,
                        ub_k_q,
                        ub_k_scale,
                        input_slot,
                        output_slot,
                    )
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def combined_qk_post_t96_ln_kernel(
    gm_post: tla.Tensor,
    gm_kw: tla.Tensor,
    gm_ln_w: tla.Tensor,
    gm_ln_b: tla.Tensor,
    gm_k_norm: tla.Tensor,
    gm_weights: tla.Tensor,
    gm_had: tla.Tensor,
    gm_q_fp8: tla.Tensor,
    gm_q_scale: tla.Tensor,
    gm_k_out: tla.Tensor,
    gm_cache: tla.Tensor,
    gm_scale_cache: tla.Tensor,
    gm_slots: tla.Tensor,
    _l0_k: tla.Constexpr[int],
    _k_first: tla.Constexpr[int],
    _q_rows: tla.Constexpr[int],
    _piggyback_k: tla.Constexpr[int],
) -> None:
    """T=96 combined post with K LayerNorm on both AIVs before Hadamard."""
    q_block_m = 128
    q_half_m = 64
    k_block_m = 16
    k_half_m = 8
    l0_k = _l0_k
    q_rows = _q_rows
    q_blocks = (q_rows + q_block_m - 1) // q_block_m
    k_rows = gm_k_out.origin_shape[0]
    k_blocks = (k_rows + k_block_m - 1) // k_block_m
    dtype_ab = gm_post.ptr.dtype
    block_idx = tla.arch.block_idx()
    is_k_block = False
    has_k_block = block_idx < k_blocks
    q_block = block_idx
    k_block = block_idx
    if tla.const_expr(_piggyback_k == 0):
        is_k_block = block_idx >= q_blocks
        has_k_block = False
        q_block = block_idx
        k_block = block_idx - q_blocks
        if _k_first:
            is_k_block = block_idx < k_blocks
            q_block = block_idx - k_blocks
            k_block = block_idx

    l1_loaded = tla.flag("qkl_l1", tla.pipes.MTE2, tla.pipes.MTE1)
    l0_ready = tla.flag("qkl_l0", tla.pipes.MTE1, tla.pipes.CUBE)
    l0_free = tla.flag("qkl_l0_free", tla.pipes.CUBE, tla.pipes.MTE1)
    done = tla.flag("qkl_done", tla.pipes.CUBE, tla.pipes.FIX)
    had_ready = tla.cross_flag("qkl_ready")
    norm_ready0 = tla.cross_flag("qkl_norm0", mode=4)
    norm_ready1 = tla.cross_flag("qkl_norm1", mode=4)
    scale_ready = tla.flag(
        "qkl_scale_ready", tla.pipes.VECTOR, tla.pipes.MTE3
    )
    input_slot = tla.mutex(resource="qkl_input", id=0)
    output_slot = tla.mutex(resource="qkl_output", id=1)
    ln_input0 = tla.mutex(resource="qkl_ln_input0", id=2)
    ln_input1 = tla.mutex(resource="qkl_ln_input1", id=3)

    l1a_ptr = tla.allocate(
        q_block_m * HEAD_DIM, dtype_ab, tla.AddressSpace.l1, 512
    )
    l1b_ptr = tla.allocate(
        HEAD_DIM * HEAD_DIM, dtype_ab, tla.AddressSpace.l1, 512
    )
    l0a_ptr = tla.allocate(
        q_block_m * HEAD_DIM, dtype_ab, tla.AddressSpace.l0a, 512
    )
    l0b_ptr = tla.allocate(
        HEAD_DIM * HEAD_DIM, dtype_ab, tla.AddressSpace.l0b, 512
    )
    l0c_ptr = tla.allocate(
        q_block_m * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024
    )
    ub_had_ptr = tla.allocate(
        q_block_m * HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256
    )
    ub_q_ptr = tla.allocate(
        q_half_m * HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256
    )
    ub_scale_ptr = tla.allocate(
        q_half_m, tla.Float32, tla.AddressSpace.ub, 256
    )
    ub_k_x_ptr = tla.allocate(
        HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256
    )
    ub_k_q_ptr = tla.allocate(
        HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256
    )
    ub_k_scale_ptr = tla.allocate(
        1, tla.Float32, tla.AddressSpace.ub, 256
    )
    ln_scratch_ptr = tla.allocate(
        2048, tla.UInt8, tla.AddressSpace.ub, 256
    )
    ub_ln_row_ptr = tla.recast_ptr(ln_scratch_ptr, dtype=tla.BFloat16)
    ub_ln_w_ptr = tla.recast_ptr(
        ln_scratch_ptr + 512, dtype=tla.Float32
    )
    ub_ln_b_ptr = tla.recast_ptr(
        ln_scratch_ptr + 1024, dtype=tla.Float32
    )
    ub_ln_y_ptr = tla.recast_ptr(
        ln_scratch_ptr + 1536, dtype=tla.BFloat16
    )
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    scalar_layout = tla.make_layout(
        tla.make_shape(1, 1),
        tla.make_stride(1, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_k_x = tla.make_tensor(ub_k_x_ptr, row_layout)
    ub_k_q = tla.make_tensor(ub_k_q_ptr, row_layout)
    ub_k_scale = tla.make_tensor(ub_k_scale_ptr, scalar_layout)
    ub_ln_row = tla.make_tensor(
        ub_ln_row_ptr,
        tla.make_layout(
            tla.make_shape(1, 256),
            tla.make_stride(256, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_ln_w = tla.make_tensor(ub_ln_w_ptr, row_layout)
    ub_ln_b = tla.make_tensor(ub_ln_b_ptr, row_layout)
    ub_ln_y = tla.make_tensor(ub_ln_y_ptr, row_layout)
    l1_b = tla.make_tensor(
        l1b_ptr,
        tla.make_layout_with_tag(
            (HEAD_DIM, HEAD_DIM), dtype_ab, tla.arch.zN
        ),
    )

    with tla.cube():
        if is_k_block:
            tla.cross_core_wait_flag(
                norm_ready0, tla.pipes.SCALAR, aiv_id=0
            )
            tla.cross_core_wait_flag(
                norm_ready1, tla.pipes.SCALAR, aiv_id=1
            )
            k_base = k_block * k_block_m
            l0_ck = tla.make_tensor(
                l0c_ptr,
                tla.make_layout_with_tag(
                    (k_block_m, HEAD_DIM),
                    tla.Float32,
                    tla.arch.L0Clayout,
                ),
            )
            _ipqw_kpost_full(
                gm_k_norm.ptr
                + k_base.to(tla.Int64) * tla.Int64(HEAD_DIM),
                gm_had.ptr,
                l1a_ptr,
                l1b_ptr,
                l0a_ptr,
                l0b_ptr,
                l0c_ptr,
            )
            tla.copy(
                tla.tile_view(
                    gm_k_out,
                    tla.make_shape(k_block_m, HEAD_DIM),
                    tla.make_coord(k_block, 0),
                ),
                tla.tile_view(
                    l0_ck,
                    tla.make_shape(k_block_m, HEAD_DIM),
                    tla.make_coord(0, 0),
                ),
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )
            tla.pipe_barrier(tla.pipes.FIX)
        else:
            _ipqw_qhad_full(
                gm_post.ptr
                + q_block.to(tla.Int64)
                * tla.Int64(q_block_m * HEAD_DIM),
                gm_had.ptr,
                l1a_ptr,
                l1b_ptr,
                l0a_ptr,
                l0b_ptr,
                l0c_ptr,
                ub_had_ptr,
            )
            tla.pipe_barrier(tla.pipes.FIX)
        tla.cross_core_set_flag(had_ready, tla.pipes.FIX)
        tla.pipe_barrier(tla.pipes.ALL)
        pig_k_base = k_block * k_block_m
        pig_l0_ck = tla.make_tensor(
            l0c_ptr,
            tla.make_layout_with_tag(
                (k_block_m, HEAD_DIM),
                tla.Float32,
                tla.arch.L0Clayout,
            ),
        )
        if tla.const_expr(_piggyback_k):
            if has_k_block:
                tla.cross_core_wait_flag(
                    norm_ready0, tla.pipes.SCALAR, aiv_id=0
                )
                tla.cross_core_wait_flag(
                    norm_ready1, tla.pipes.SCALAR, aiv_id=1
                )
                _ipqw_kpost_full(
                    gm_k_norm.ptr
                    + pig_k_base.to(tla.Int64) * tla.Int64(HEAD_DIM),
                    gm_had.ptr,
                    l1a_ptr,
                    l1b_ptr,
                    l0a_ptr,
                    l0b_ptr,
                    l0c_ptr,
                )
                tla.copy(
                    tla.tile_view(
                        gm_k_out,
                        tla.make_shape(k_block_m, HEAD_DIM),
                        tla.make_coord(k_block, 0),
                    ),
                    tla.tile_view(
                        pig_l0_ck,
                        tla.make_shape(k_block_m, HEAD_DIM),
                        tla.make_coord(0, 0),
                    ),
                    tla.params.CopyL0C2DstParams(unit_flag=0b11),
                )
                tla.pipe_barrier(tla.pipes.FIX)
                tla.cross_core_set_flag(had_ready, tla.pipes.FIX)
                tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        vec_idx = tla.arch.sub_block_idx()
        if is_k_block or has_k_block:
            k_block_ln = k_block
            if vec_idx == 0:
                ln_input0.lock(pipe=tla.pipes.MTE2)
                tla.copy(ub_ln_w, gm_ln_w)
                tla.copy(ub_ln_b, gm_ln_b)
                ln_input0.unlock(pipe=tla.pipes.MTE2)
                for ln_row in tla.range_constexpr(k_half_m):
                    row_ln = k_block_ln * k_block_m + ln_row
                    if row_ln < k_rows:
                        _layer_norm_simd_hoisted_row(
                            gm_kw,
                            ub_ln_row,
                            ub_ln_w,
                            ub_ln_b,
                            ub_ln_y,
                            gm_k_norm,
                            gm_weights,
                            row_ln,
                            ln_input0,
                        )
                tla.data_sync_barrier(tla.params.DsbTarget.GM)
                tla.pipe_barrier(tla.pipes.MTE3)
                tla.cross_core_set_flag(
                    norm_ready0, tla.pipes.MTE3, aiv_id=0
                )
            else:
                ln_input1.lock(pipe=tla.pipes.MTE2)
                tla.copy(ub_ln_w, gm_ln_w)
                tla.copy(ub_ln_b, gm_ln_b)
                ln_input1.unlock(pipe=tla.pipes.MTE2)
                for ln_row in tla.range_constexpr(k_half_m):
                    row_ln = (
                        k_block_ln * k_block_m
                        + k_half_m
                        + ln_row
                    )
                    if row_ln < k_rows:
                        _layer_norm_simd_hoisted_row(
                            gm_kw,
                            ub_ln_row,
                            ub_ln_w,
                            ub_ln_b,
                            ub_ln_y,
                            gm_k_norm,
                            gm_weights,
                            row_ln,
                            ln_input1,
                        )
                tla.data_sync_barrier(tla.params.DsbTarget.GM)
                tla.pipe_barrier(tla.pipes.MTE3)
                tla.cross_core_set_flag(
                    norm_ready1, tla.pipes.MTE3, aiv_id=1
                )
        tla.cross_core_wait_flag(had_ready, tla.pipes.VECTOR)
        tla.pipe_barrier(tla.pipes.ALL)
        if is_k_block:
            for quant_row in tla.range(0, k_half_m, 1):
                row = (
                    k_block * k_block_m
                    + vec_idx * k_half_m
                    + quant_row
                )
                if row < k_rows:
                    _quantize_k_cache_row(
                        gm_k_out,
                        gm_cache,
                        gm_scale_cache,
                        gm_slots,
                        row,
                        ub_k_x,
                        ub_k_q,
                        ub_k_scale,
                        input_slot,
                        output_slot,
                    )
        else:
            start = q_block * q_block_m + vec_idx * q_half_m
            _quantize_q_ub_tile32(
                ub_had_ptr,
                gm_q_fp8,
                gm_q_scale,
                start,
                q_rows,
                ub_q_ptr,
                ub_scale_ptr,
                output_slot,
                scale_ready,
                q_half_m,
            )
        if has_k_block:
            tla.cross_core_wait_flag(had_ready, tla.pipes.VECTOR)
            tla.pipe_barrier(tla.pipes.ALL)
            for pig_quant_row in tla.range(0, k_half_m, 1):
                pig_row = (
                    k_block * k_block_m
                    + vec_idx * k_half_m
                    + pig_quant_row
                )
                if pig_row < k_rows:
                    _quantize_k_cache_row(
                        gm_k_out,
                        gm_cache,
                        gm_scale_cache,
                        gm_slots,
                        pig_row,
                        ub_k_x,
                        ub_k_q,
                        ub_k_scale,
                        input_slot,
                        output_slot,
                    )
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def q_hadamard_quant_tile_kernel(
    gm_q_li: tla.Tensor,
    gm_had: tla.Tensor,
    gm_q_fp8: tla.Tensor,
    gm_q_scale: tla.Tensor,
) -> None:
    rows = gm_q_li.origin_shape[0]
    block_m = 96 if rows > 2048 else 64
    half_m = block_m // 2
    l0_k = 64 if block_m == 96 else 32
    dtype_ab = gm_q_li.ptr.dtype
    block_idx = tla.arch.block_idx()

    l1_loaded = tla.flag("qh_l1", tla.pipes.MTE2, tla.pipes.MTE1)
    l0_ready = tla.flag("qh_l0", tla.pipes.MTE1, tla.pipes.CUBE)
    l0_free = tla.flag("qh_l0_free", tla.pipes.CUBE, tla.pipes.MTE1)
    done = tla.flag("qh_done", tla.pipes.CUBE, tla.pipes.FIX)
    q_ready = tla.cross_flag("qh_ready")
    scale_ready = tla.flag(
        "qh_scale_ready", tla.pipes.VECTOR, tla.pipes.MTE3
    )
    output_slot = tla.mutex(resource="qh_output", id=1)

    l1a_ptr = tla.allocate(block_m * HEAD_DIM, dtype_ab, tla.AddressSpace.l1, 512)
    l1b_ptr = tla.allocate(HEAD_DIM * HEAD_DIM, dtype_ab, tla.AddressSpace.l1, 512)
    l0a_ptr = tla.allocate(block_m * l0_k, dtype_ab, tla.AddressSpace.l0a, 512)
    l0b_ptr = tla.allocate(l0_k * HEAD_DIM, dtype_ab, tla.AddressSpace.l0b, 512)
    l0c_ptr = tla.allocate(
        block_m * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024
    )
    ub_had_ptr = tla.allocate(
        block_m * HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256
    )
    ub_q_ptr = tla.allocate(
        half_m * HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256
    )
    ub_scale_ptr = tla.allocate(
        half_m, tla.Float32, tla.AddressSpace.ub, 256
    )

    with tla.cube():
        gm_a = tla.tile_view(
            gm_q_li,
            tla.make_shape(block_m, HEAD_DIM),
            tla.make_coord(block_idx, 0),
        )
        gm_b = tla.tile_view(
            gm_had,
            tla.make_shape(HEAD_DIM, HEAD_DIM),
            tla.make_coord(0, 0),
        )
        l1_a = tla.make_tensor(
            l1a_ptr,
            tla.make_layout_with_tag(
                (block_m, HEAD_DIM), dtype_ab, tla.arch.zN
            ),
        )
        l1_b = tla.make_tensor(
            l1b_ptr,
            tla.make_layout_with_tag(
                (HEAD_DIM, HEAD_DIM), dtype_ab, tla.arch.zN
            ),
        )
        m_valid = gm_a.origin_shape[0]
        tla.copy(
            tla.tile_view(
                l1_a,
                tla.make_shape(m_valid, HEAD_DIM),
                tla.make_coord(0, 0),
            ),
            gm_a,
        )
        if m_valid < block_m:
            tla.tile_view(
                l1_a,
                tla.make_shape(block_m - m_valid, HEAD_DIM),
                tla.make_coord(m_valid, 0),
            ).fill(0)
        tla.copy(l1_b, gm_b)
        tla.set_flag(l1_loaded)
        tla.wait_flag(l1_loaded)
        tla.set_flag(l0_free)

        l0_c = tla.make_tensor(
            l0c_ptr,
            tla.make_layout_with_tag(
                (block_m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout
            ),
        )
        for kk in tla.range(0, HEAD_DIM // l0_k, 1):
            l1_a_k = tla.tile_view(
                l1_a,
                tla.make_shape(block_m, l0_k),
                tla.make_coord(0, kk),
            )
            l1_b_k = tla.tile_view(
                l1_b,
                tla.make_shape(l0_k, HEAD_DIM),
                tla.make_coord(kk, 0),
            )
            l0_a = tla.make_tensor_like(l0a_ptr, l1_a_k, tla.arch.zN)
            l0_b = tla.make_tensor_like(l0b_ptr, l1_b_k, tla.arch.nZ)
            tla.wait_flag(l0_free)
            tla.copy(l0_a, l1_a_k)
            tla.copy(l0_b, l1_b_k)
            tla.set_flag(l0_ready)
            tla.wait_flag(l0_ready)
            tla.mmad(
                l0_c,
                l0_a,
                l0_b,
                init_c=(kk == 0),
                unit_flag=0b11
                if kk == HEAD_DIM // l0_k - 1
                else 0b10,
            )
            tla.set_flag(l0_free)

        tla.wait_flag(l0_free)
        ub_had = tla.make_tensor(
            ub_had_ptr,
            tla.make_layout(
                tla.make_shape(block_m, HEAD_DIM),
                tla.make_stride(HEAD_DIM, 1),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        tla.copy(
            ub_had,
            l0_c,
            tla.params.CopyL0C2DstParams(
                unit_flag=0b11,
                l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M,
            ),
        )
        tla.set_flag(done)
        tla.wait_flag(done)
        tla.pipe_barrier(tla.pipes.FIX)
        tla.cross_core_set_flag(q_ready, tla.pipes.FIX)
        tla.pipe_barrier(tla.pipes.ALL)

    with tla.vector():
        vec_idx = tla.arch.sub_block_idx()
        tla.cross_core_wait_flag(q_ready, tla.pipes.VECTOR)
        tla.pipe_barrier(tla.pipes.ALL)
        start = block_idx * block_m + vec_idx * half_m
        _quantize_q_ub_tile32(
            ub_had_ptr,
            gm_q_fp8,
            gm_q_scale,
            start,
            rows,
            ub_q_ptr,
            ub_scale_ptr,
            output_slot,
            scale_ready,
            half_m,
        )
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _quantize_q_ub_tile32(
    ub_had_ptr,
    gm_q,
    gm_scale,
    start,
    rows,
    ub_q_ptr,
    ub_scale_ptr,
    output_slot,
    scale_ready,
    tile_rows,
):
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    tile_layout = tla.make_layout(
        tla.make_shape(tile_rows, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_had = tla.make_tensor(ub_had_ptr, tile_layout)
    ub_q = tla.make_tensor(ub_q_ptr, tile_layout)
    ub_scale = tla.make_tensor(
        ub_scale_ptr,
        tla.make_layout(
            tla.make_shape(tile_rows),
            tla.make_stride(1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    cast_bf16 = tla.params.CastParams(
        reg_slot=tla.params.RegSlot.ZERO,
        sat_mode=tla.params.SatMode.NOSAT,
        round_mode=tla.params.RoundMode.CAST_ROUND,
    )
    widen = tla.params.CastParams()
    output_slot.lock(pipe=tla.pipes.VECTOR)
    with tla.vec.func(mode="simd"):
        mask = tla.create_mask(
            pattern=tla.mask.ALL, dtype=tla.Float32
        )
        scale_mask, _ = tla.update_mask(1, dtype=tla.Float32)
        for local_row in tla.range(0, tile_rows, 1):
            ub_q_row = tla.make_tensor(
                ub_q_ptr + local_row * HEAD_DIM,
                row_layout,
            )
            x0 = tla.tile_view(
                ub_had,
                tla.make_shape(1, 64),
                tla.make_coord(local_row, 0),
            ).load()
            x1 = tla.tile_view(
                ub_had,
                tla.make_shape(1, 64),
                tla.make_coord(local_row, 1),
            ).load()
            x0 = x0.to(
                tla.BFloat16, cast_bf16, mask=mask
            ).to(tla.Float32, widen)
            x1 = x1.to(
                tla.BFloat16, cast_bf16, mask=mask
            ).to(tla.Float32, widen)
            amax = tla.max(
                tla.abs(x0, mask=mask).reduce(
                    tla.ReductionOp.MAX, mask=mask
                ),
                tla.abs(x1, mask=mask).reduce(
                    tla.ReductionOp.MAX, mask=mask
                ),
                mask=mask,
            )
            scale = tla.mul(amax, 1.0 / FP8_MAX)
            inv = tla.div(
                tla.full(FP8_MAX, dtype=tla.Float32),
                tla.max(
                    tla.full(amax, dtype=tla.Float32),
                    tla.full(1.0e-12, dtype=tla.Float32),
                    mask=mask,
                ),
                mask=mask,
            )
            _store64_fp8(
                tla.mul(x0, inv, mask=mask), ub_q_row, 0
            )
            _store64_fp8(
                tla.mul(x1, inv, mask=mask), ub_q_row, 1
            )
            tla.scatter(
                ub_scale,
                tla.full(scale, dtype=tla.Float32),
                tla.full(local_row, dtype=tla.UInt32),
                mask=scale_mask,
            )
    output_slot.unlock(pipe=tla.pipes.VECTOR)

    tla.set_flag(scale_ready)
    tla.wait_flag(scale_ready)
    output_slot.lock(pipe=tla.pipes.MTE3)
    for q_chunk in tla.range(0, tile_rows // 8, 1):
        gm_q_chunk = tla.tile_view(
            gm_q,
            tla.make_shape(8, HEAD_DIM),
            tla.make_coord(start // 8 + q_chunk, 0),
        )
        ub_q_chunk = tla.tile_view(
            ub_q,
            tla.make_shape(8, HEAD_DIM),
            tla.make_coord(q_chunk, 0),
        )
        tla.copy(gm_q_chunk, ub_q_chunk)
    gm_scale_tile = tla.make_tensor(
        gm_scale.ptr + start.to(tla.Int64),
        tla.make_layout(
            tla.make_shape(tile_rows),
            tla.make_stride(1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.copy(gm_scale_tile, ub_scale)
    output_slot.unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _quantize_q_tile32(
    gm_x,
    gm_q,
    gm_scale,
    start,
    rows,
    ub_x_ptr,
    ub_q_ptr,
    ub_scale_ptr,
    input_slot,
    output_slot,
):
    tile_rows = 32
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    tile_layout = tla.make_layout(
        tla.make_shape(tile_rows, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_x = tla.make_tensor(ub_x_ptr, tile_layout)
    ub_q = tla.make_tensor(ub_q_ptr, tile_layout)
    ub_scale = tla.make_tensor(
        ub_scale_ptr,
        tla.make_layout(
            tla.make_shape(tile_rows, 1),
            tla.make_stride(64, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    gm_x_tile = tla.tile_view(
        gm_x,
        tla.make_shape(tile_rows, HEAD_DIM),
        tla.make_coord(start // tile_rows, 0),
    )
    input_slot.lock(pipe=tla.pipes.MTE2)
    tla.copy(ub_x, gm_x_tile)
    input_slot.unlock(pipe=tla.pipes.MTE2)
    input_slot.lock(pipe=tla.pipes.VECTOR)
    output_slot.lock(pipe=tla.pipes.VECTOR)
    ub_q_first = tla.make_tensor(ub_q_ptr, row_layout)
    with tla.vec.func(mode="simd"):
            mask_first = tla.create_mask(
                pattern=tla.mask.ALL, dtype=tla.Float32
            )
            x_first = tla.tile_view(
                ub_x,
                tla.make_shape(1, HEAD_DIM),
                tla.make_coord(0, 0),
            ).load()
            x_even_first = x_first.to(
                tla.Float32, tla.params.CastParams()
            )
            x_odd_first = x_first.to(
                tla.Float32,
                tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE),
            )
            amax_first = tla.max(
                tla.abs(x_even_first, mask=mask_first),
                tla.abs(x_odd_first, mask=mask_first),
                mask=mask_first,
            ).reduce(tla.ReductionOp.MAX, mask=mask_first)
            scale_first = tla.mul(amax_first, 1.0 / FP8_MAX)
            inv_first = tla.div(
                tla.full(FP8_MAX, dtype=tla.Float32),
                tla.max(
                    tla.full(amax_first, dtype=tla.Float32),
                    tla.full(1.0e-12, dtype=tla.Float32),
                    mask=mask_first,
                ),
                mask=mask_first,
            )
            packed0_first, packed1_first = tla.interleave(
                x_even_first, x_odd_first
            )
            _store64_fp8(
                tla.mul(packed0_first, inv_first, mask=mask_first),
                ub_q_first,
                0,
            )
            _store64_fp8(
                tla.mul(packed1_first, inv_first, mask=mask_first),
                ub_q_first,
                1,
            )
            tla.tile_view(
                ub_scale,
                tla.make_shape(1, 1),
                tla.make_coord(0, 0),
        ).store(scale_first)
    for local_row in tla.range(0, tile_rows, 1):
        in_row = start + local_row
        ub_q_row = tla.make_tensor(
            ub_q_ptr + local_row * HEAD_DIM,
            row_layout,
        )
        with tla.vec.func(mode="simd"):
                mask = tla.create_mask(
                    pattern=tla.mask.ALL, dtype=tla.Float32
                )
                x = tla.tile_view(
                    ub_x,
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_coord(local_row, 0),
                ).load()
                x_even = x.to(tla.Float32, tla.params.CastParams())
                x_odd = x.to(
                    tla.Float32,
                    tla.params.CastParams(
                        reg_slot=tla.params.RegSlot.ONE
                    ),
                )
                amax = tla.max(
                    tla.abs(x_even, mask=mask),
                    tla.abs(x_odd, mask=mask),
                    mask=mask,
                ).reduce(tla.ReductionOp.MAX, mask=mask)
                scale = tla.mul(amax, 1.0 / FP8_MAX)
                inv = tla.div(
                    tla.full(FP8_MAX, dtype=tla.Float32),
                    tla.max(
                        tla.full(amax, dtype=tla.Float32),
                        tla.full(1.0e-12, dtype=tla.Float32),
                        mask=mask,
                    ),
                    mask=mask,
                )
                packed0, packed1 = tla.interleave(x_even, x_odd)
                _store64_fp8(
                    tla.mul(packed0, inv, mask=mask), ub_q_row, 0
                )
                _store64_fp8(
                    tla.mul(packed1, inv, mask=mask), ub_q_row, 1
                )
                tla.tile_view(
                    ub_scale,
                    tla.make_shape(1, 1),
                    tla.make_coord(local_row, 0),
            ).store(scale)
    output_slot.unlock(pipe=tla.pipes.VECTOR)
    input_slot.unlock(pipe=tla.pipes.VECTOR)

    output_slot.lock(pipe=tla.pipes.MTE3)
    for q_chunk in tla.range(0, 4, 1):
        gm_q_chunk = tla.tile_view(
            gm_q,
            tla.make_shape(8, HEAD_DIM),
            tla.make_coord(start // 8 + q_chunk, 0),
        )
        ub_q_chunk = tla.tile_view(
            ub_q,
            tla.make_shape(8, HEAD_DIM),
            tla.make_coord(q_chunk, 0),
        )
        tla.copy(gm_q_chunk, ub_q_chunk)
    for out_row in tla.range(0, tile_rows, 1):
        out_global_row = start + out_row
        gm_scale_row = tla.tile_view(
            gm_scale,
            tla.make_shape(1, 1),
            tla.make_coord(out_global_row, 0),
        )
        ub_scale_row = tla.tile_view(
            ub_scale,
            tla.make_shape(1, 1),
            tla.make_coord(out_row, 0),
        )
        tla.copy(gm_scale_row, ub_scale_row)
    output_slot.unlock(pipe=tla.pipes.MTE3)


@tla.kernel
def dynamic_quant_simt_kernel(
    gm_x: tla.Tensor,
    gm_q: tla.Tensor,
    gm_scale: tla.Tensor,
) -> None:
    """Correctness-first scalar DynamicQuantV2 over each 128-value row."""
    rows = gm_x.origin_shape[0]
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=128):
            tid, _, _ = tla.arch.thread_idx()
            row = block_idx * 128 + tid
            if row < rows:
                amax = tla.Float32(0.0)
                for amax_col in tla.range(0, HEAD_DIM, 1):
                    amax_value = gm_x[row, amax_col].to(tla.Float32)
                    amax = tla.max(amax, tla.abs(amax_value))
                scale = amax * (1.0 / FP8_MAX)
                inv = tla.Float32(FP8_MAX) / tla.max(
                    amax, tla.Float32(1.0e-12)
                )
                for quant_col in tla.range(0, HEAD_DIM, 1):
                    quant_value = gm_x[row, quant_col].to(tla.Float32)
                    scaled = quant_value * inv
                    gm_q[row, quant_col] = _encode_e4m3_scalar(scaled)
                gm_scale[row, 0] = scale


@tla.kernel
def dynamic_quant_fp8_kernel(
    gm_x: tla.Tensor,
    gm_q: tla.Tensor,
    gm_scale: tla.Tensor,
) -> None:
    """Per-row DynamicQuantV2: scale=amax/448 and E4M3FN code."""
    rows = gm_x.origin_shape[0]
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    loaded = tla.flag("dq_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    done = tla.flag("dq_done", tla.pipes.VECTOR, tla.pipes.MTE3)
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_x = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_q = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_scale = tla.make_tensor(
        tla.allocate(1, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(
            tla.make_shape(1, 1),
            tla.make_stride(1, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    with tla.vector():
        for row in tla.range(block_idx, rows, block_num):
            gm_x_t = tla.tile_view(
                gm_x,
                tla.make_shape(1, HEAD_DIM),
                tla.make_coord(row, 0),
            )
            gm_q_t = tla.tile_view(
                gm_q,
                tla.make_shape(1, HEAD_DIM),
                tla.make_coord(row, 0),
            )
            gm_scale_t = tla.tile_view(
                gm_scale,
                tla.make_shape(1, 1),
                tla.make_coord(row, 0),
            )
            tla.copy(ub_x, gm_x_t)
            tla.set_flag(loaded)
            tla.wait_flag(loaded)
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                x0 = tla.tile_view(
                    ub_x, tla.make_shape(1, 64), tla.make_coord(0, 0)
                ).load(
                    tla.params.NormalLoadParams(
                        load_dist=tla.params.LoadDist.DIST_UNPACK_B16
                    )
                ).to(tla.Float32, tla.params.CastParams())
                x1 = tla.tile_view(
                    ub_x, tla.make_shape(1, 64), tla.make_coord(0, 1)
                ).load(
                    tla.params.NormalLoadParams(
                        load_dist=tla.params.LoadDist.DIST_UNPACK_B16
                    )
                ).to(tla.Float32, tla.params.CastParams())
                amax = tla.max(
                    tla.abs(x0, mask=mask), tla.abs(x1, mask=mask), mask=mask
                ).reduce(tla.ReductionOp.MAX, mask=mask)
                scale = tla.mul(amax, 1.0 / FP8_MAX)
                inv = tla.div(
                    tla.full(FP8_MAX, dtype=tla.Float32),
                    tla.max(
                        tla.full(amax, dtype=tla.Float32),
                        tla.full(1.0e-12, dtype=tla.Float32),
                        mask=mask,
                    ),
                    mask=mask,
                )
                q0 = tla.max(
                    tla.min(
                        tla.mul(x0, inv, mask=mask),
                        tla.full(FP8_MAX, dtype=tla.Float32),
                        mask=mask,
                    ),
                    tla.full(-FP8_MAX, dtype=tla.Float32),
                    mask=mask,
                ).to(
                    tla.Float8E4M3FN,
                    tla.params.CastParams(sat_mode=tla.params.SatMode.SAT),
                ).bitcast(tla.UInt8)
                q1 = tla.max(
                    tla.min(
                        tla.mul(x1, inv, mask=mask),
                        tla.full(FP8_MAX, dtype=tla.Float32),
                        mask=mask,
                    ),
                    tla.full(-FP8_MAX, dtype=tla.Float32),
                    mask=mask,
                ).to(
                    tla.Float8E4M3FN,
                    tla.params.CastParams(sat_mode=tla.params.SatMode.SAT),
                ).bitcast(tla.UInt8)
                tla.tile_view(
                    ub_q, tla.make_shape(1, 64), tla.make_coord(0, 0)
                ).store(q0)
                tla.tile_view(
                    ub_q, tla.make_shape(1, 64), tla.make_coord(0, 1)
                ).store(q1)
                tla.tile_view(
                    ub_scale, tla.make_shape(1, 1), tla.make_coord(0, 0)
                ).store(scale)
            tla.set_flag(done)
            tla.wait_flag(done)
            tla.copy(gm_q_t, ub_q)
            tla.copy(gm_scale_t, ub_scale)


@tla.kernel
def dynamic_quant_scatter_kernel(
    gm_x: tla.Tensor,
    gm_cache: tla.Tensor,
    gm_scale_cache: tla.Tensor,
    gm_slots: tla.Tensor,
) -> None:
    """Quantize K rows and scatter FP8 bytes plus FP32 scales."""
    rows = gm_x.origin_shape[0]
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    loaded = tla.flag("dqs_loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    slot_loaded = tla.flag("dqs_slot", tla.pipes.MTE2, tla.pipes.VECTOR)
    done = tla.flag("dqs_done", tla.pipes.VECTOR, tla.pipes.MTE3)
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    scalar_layout = tla.make_layout(
        tla.make_shape(1, 1),
        tla.make_stride(1, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_x = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.BFloat16, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_q = tla.make_tensor(
        tla.allocate(HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256),
        row_layout,
    )
    ub_scale = tla.make_tensor(
        tla.allocate(1, tla.Float32, tla.AddressSpace.ub, 256),
        scalar_layout,
    )
    ub_slot = tla.make_tensor(
        tla.allocate(1, tla.Int32, tla.AddressSpace.ub, 256),
        scalar_layout,
    )
    with tla.vector():
        for row in tla.range(block_idx, rows, block_num):
            gm_x_t = tla.tile_view(
                gm_x,
                tla.make_shape(1, HEAD_DIM),
                tla.make_coord(row, 0),
            )
            gm_slot = tla.tile_view(
                gm_slots,
                tla.make_shape(1, 1),
                tla.make_coord(row, 0),
            )
            tla.copy(ub_x, gm_x_t)
            tla.copy(ub_slot, gm_slot)
            tla.set_flag(loaded)
            tla.set_flag(slot_loaded)
            tla.wait_flag(loaded)
            tla.wait_flag(slot_loaded)
            with tla.vec.func(mode="simd"):
                mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
                x0 = tla.tile_view(
                    ub_x, tla.make_shape(1, 64), tla.make_coord(0, 0)
                ).load(
                    tla.params.NormalLoadParams(
                        load_dist=tla.params.LoadDist.DIST_UNPACK_B16
                    )
                ).to(tla.Float32, tla.params.CastParams())
                x1 = tla.tile_view(
                    ub_x, tla.make_shape(1, 64), tla.make_coord(0, 1)
                ).load(
                    tla.params.NormalLoadParams(
                        load_dist=tla.params.LoadDist.DIST_UNPACK_B16
                    )
                ).to(tla.Float32, tla.params.CastParams())
                amax = tla.max(
                    tla.abs(x0, mask=mask), tla.abs(x1, mask=mask), mask=mask
                ).reduce(tla.ReductionOp.MAX, mask=mask)
                scale = tla.mul(amax, 1.0 / FP8_MAX)
                inv = tla.div(
                    tla.full(FP8_MAX, dtype=tla.Float32),
                    tla.max(
                        tla.full(amax, dtype=tla.Float32),
                        tla.full(1.0e-12, dtype=tla.Float32),
                        mask=mask,
                    ),
                    mask=mask,
                )
                q0 = tla.max(
                    tla.min(
                        tla.mul(x0, inv, mask=mask),
                        tla.full(FP8_MAX, dtype=tla.Float32),
                        mask=mask,
                    ),
                    tla.full(-FP8_MAX, dtype=tla.Float32),
                    mask=mask,
                ).to(
                    tla.Float8E4M3FN,
                    tla.params.CastParams(sat_mode=tla.params.SatMode.SAT),
                ).bitcast(tla.UInt8)
                q1 = tla.max(
                    tla.min(
                        tla.mul(x1, inv, mask=mask),
                        tla.full(FP8_MAX, dtype=tla.Float32),
                        mask=mask,
                    ),
                    tla.full(-FP8_MAX, dtype=tla.Float32),
                    mask=mask,
                ).to(
                    tla.Float8E4M3FN,
                    tla.params.CastParams(sat_mode=tla.params.SatMode.SAT),
                ).bitcast(tla.UInt8)
                tla.tile_view(
                    ub_q, tla.make_shape(1, 64), tla.make_coord(0, 0)
                ).store(q0)
                tla.tile_view(
                    ub_q, tla.make_shape(1, 64), tla.make_coord(0, 1)
                ).store(q1)
                tla.tile_view(
                    ub_scale, tla.make_shape(1, 1), tla.make_coord(0, 0)
                ).store(scale)
            tla.set_flag(done)
            tla.wait_flag(done)
            slot = ub_slot[0, 0]
            slot_i64 = slot.to(tla.Int64)
            gm_cache_t = tla.make_tensor(
                gm_cache.ptr + slot_i64 * tla.Int64(HEAD_DIM),
                row_layout,
            )
            gm_scale_t = tla.make_tensor(
                gm_scale_cache.ptr + slot_i64,
                scalar_layout,
            )
            tla.copy(gm_cache_t, ub_q)
            tla.copy(gm_scale_t, ub_scale)


@tla.kernel
def scatter_fp8_rows_kernel(
    gm_patch: tla.Tensor,
    gm_patch_scale: tla.Tensor,
    gm_cache: tla.Tensor,
    gm_scale_cache: tla.Tensor,
    gm_slots: tla.Tensor,
) -> None:
    """Scatter already-quantized K rows with one SIMT lane per channel."""
    rows = gm_patch.origin_shape[0]
    block_idx = tla.arch.block_idx()
    block_num = tla.arch.block_num()
    with tla.vector():
        for row in tla.range(block_idx, rows, block_num):
            with tla.vec.func(mode="simt", thread_block_dim=HEAD_DIM):
                tid, _, _ = tla.arch.thread_idx()
                slot = gm_slots[row, 0]
                gm_cache[slot, tid] = gm_patch[row, tid]
                if tid == 0:
                    gm_scale_cache[slot, 0] = gm_patch_scale[row, 0]
