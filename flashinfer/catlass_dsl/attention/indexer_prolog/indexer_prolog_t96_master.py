"""Self-contained T=96 persistent projection/post path for indexer_prolog."""
from __future__ import annotations
import weakref
import torch
import torch_npu  # noqa: F401
import catlass.tla as tla
from .kernels import (
    FP8_MAX,
    HEAD_DIM,
    HIDDEN,
    KW_WIDTH,
    MX_GROUP,
    NUM_HEADS,
    Q_LORA,
    _artifact,
    _bind_cache_storage,
    _bind_static,
    _cache_layout as _cache_page_strides,
    _copy_ln_weight_rows_simt,
    _ipqw_kpost_full,
    _ipqw_qhad_full,
    _launch,
    _layer_norm_simd_hoisted_row,
    _layer_norm_simd_hoisted_rows8,
    _packed_k_weight_nz,
    _quantize_k_cache_row_paged,
    _quantize_k_cache_rows_paged8,
    _quantize_q_ub_tile32,
    _store64_fp8,
)
_SCALE_A_T96_ZZ_CACHE = {}
_SCALE_A_T120_ZZ_CACHE = {}
_SCALE_B_T96_NN_CACHE = {}
_QPROJ_FULL_MX_COMMON_SRC = '\n#ifndef IPQW_EVENT_BASE\n#define IPQW_EVENT_BASE 0\n#endif\n#include <cstdint>\n#include "kernel_operator.h"\n\nextern "C" {\n__aicore__ __attribute__((always_inline)) void IPQW_QPROJ_NAME(\n    uint64_t a_l1, uint64_t sa_l1, uint64_t b_l1, uint64_t sb_l1,\n    uint64_t b_gm, int32_t head,\n    uint64_t a0_l0, uint64_t a1_l0, uint64_t b0_l0, uint64_t b1_l0,\n    uint64_t c_l0) {\n  using namespace AscendC;\n  constexpr int32_t M = IPQW_QPROJ_M;\n  constexpr int32_t N = 128;\n  constexpr int32_t K = 1536;\n  constexpr int32_t KT = 256;\n  constexpr int32_t SKF = K / 32;\n\n  LocalTensor<fp8_e4m3fn_t> aL1(\n      TPosition::A1, static_cast<uint32_t>(a_l1), M * K);\n  LocalTensor<fp8_e8m0_t> saL1(\n      TPosition::A1, static_cast<uint32_t>(sa_l1), M * SKF);\n  LocalTensor<fp8_e4m3fn_t> bL1_0(\n      TPosition::B1, static_cast<uint32_t>(b_l1), KT * N);\n  LocalTensor<fp8_e4m3fn_t> bL1_1(\n      TPosition::B1, static_cast<uint32_t>(b_l1 + KT * N), KT * N);\n  LocalTensor<fp8_e8m0_t> sbL1(\n      TPosition::B1, static_cast<uint32_t>(sb_l1), SKF * N);\n  LocalTensor<fp8_e4m3fn_t> aL0_0(\n      TPosition::A2, static_cast<uint32_t>(a0_l0), M * KT);\n  LocalTensor<fp8_e4m3fn_t> aL0_1(\n      TPosition::A2, static_cast<uint32_t>(a1_l0), M * KT);\n  LocalTensor<fp8_e4m3fn_t> bL0_0(\n      TPosition::B2, static_cast<uint32_t>(b0_l0), KT * N);\n  LocalTensor<fp8_e4m3fn_t> bL0_1(\n      TPosition::B2, static_cast<uint32_t>(b1_l0), KT * N);\n  LocalTensor<float> cL0(\n      TPosition::CO1, static_cast<uint32_t>(c_l0), M * N);\n\n  GlobalTensor<fp8_e4m3fn_t> srcB;\n  srcB.SetGlobalBuffer(\n      reinterpret_cast<__gm__ fp8_e4m3fn_t *>(b_gm), 32 * N * K);\n\n  MmadParams mp;\n  mp.m = M;\n  mp.n = N;\n  mp.k = KT;\n  mp.cmatrixSource = false;\n  mp.disableGemv = true;\n\n  Nd2NzParams bPrefetch;\n  bPrefetch.ndNum = 1;\n  bPrefetch.nValue = N;\n  bPrefetch.dValue = KT;\n  bPrefetch.srcDValue = K;\n  bPrefetch.dstNzC0Stride = N;\n  bPrefetch.dstNzNStride = 1;\n  bPrefetch.srcNdMatrixStride = 0;\n  bPrefetch.dstNzMatrixStride = 0;\n\n  DataCopy(bL1_0, srcB[head * N * K], bPrefetch);\n  SetFlag<HardEvent::MTE2_MTE1>(IPQW_EVENT_BASE);\n  DataCopy(bL1_1, srcB[head * N * K + KT], bPrefetch);\n  SetFlag<HardEvent::MTE2_MTE1>(IPQW_EVENT_BASE + 1);\n\n  for (int32_t tile = 0; tile < K / KT; ++tile) {\n    const int32_t slot = tile & 1;\n    WaitFlag<HardEvent::MTE2_MTE1>(slot + IPQW_EVENT_BASE);\n    if (tile >= 2) {\n      WaitFlag<HardEvent::M_MTE1>(slot + IPQW_EVENT_BASE);\n    }\n\n    LoadData2DParamsV2 ap;\n    ap.mStartPosition = 0;\n    ap.kStartPosition = tile * (KT / 32);\n    ap.mStep = M / 16;\n    ap.kStep = KT / 32;\n    ap.srcStride = ap.mStep;\n    ap.dstStride = ap.mStep;\n    ap.ifTranspose = false;\n\n    LoadData2DMxParams amx;\n    amx.xStartPosition = 0;\n    amx.yStartPosition = tile * 4;\n    amx.xStep = M / 16;\n    amx.yStep = 4;\n    amx.srcStride = SKF / 2;\n    amx.dstStride = 4;\n    if (slot == 0) {\n      LoadData(aL0_0, aL1, saL1, ap, amx);\n    } else {\n      LoadData(aL0_1, aL1, saL1, ap, amx);\n    }\n\n    LoadData2DParamsV2 bp;\n    bp.mStartPosition = 0;\n    bp.kStartPosition = 0;\n    bp.mStep = N / 16;\n    bp.kStep = KT / 32;\n    bp.srcStride = bp.mStep;\n    bp.dstStride = bp.mStep;\n    bp.ifTranspose = false;\n\n    LoadData2DMxParams bmx;\n    bmx.xStartPosition = 0;\n    bmx.yStartPosition = tile * 4;\n    bmx.xStep = N / 16;\n    bmx.yStep = 4;\n    bmx.srcStride = SKF / 2;\n    bmx.dstStride = 4;\n    if (slot == 0) {\n      LoadData(bL0_0, bL1_0, sbL1, bp, bmx);\n    } else {\n      LoadData(bL0_1, bL1_1, sbL1, bp, bmx);\n    }\n    SetFlag<HardEvent::MTE1_M>(slot + IPQW_EVENT_BASE);\n    SetFlag<HardEvent::MTE1_MTE2>(slot + IPQW_EVENT_BASE);\n\n    if (tile + 2 < K / KT) {\n      WaitFlag<HardEvent::MTE1_MTE2>(slot + IPQW_EVENT_BASE);\n      if (slot == 0) {\n        DataCopy(\n            bL1_0, srcB[head * N * K + (tile + 2) * KT], bPrefetch);\n      } else {\n        DataCopy(\n            bL1_1, srcB[head * N * K + (tile + 2) * KT], bPrefetch);\n      }\n      SetFlag<HardEvent::MTE2_MTE1>(slot + IPQW_EVENT_BASE);\n    }\n\n    if (tile > 0) {\n      const int32_t prev = slot ^ 1;\n      WaitFlag<HardEvent::MTE1_M>(prev + IPQW_EVENT_BASE);\n      mp.unitFlag = 2;\n      mp.cmatrixInitVal = (tile == 1);\n      if (prev == 0) {\n        MmadMx(cL0, aL0_0, bL0_0, mp);\n      } else {\n        MmadMx(cL0, aL0_1, bL0_1, mp);\n      }\n      SetFlag<HardEvent::M_MTE1>(prev + IPQW_EVENT_BASE);\n    }\n  }\n\n  constexpr int32_t last = 1;\n  WaitFlag<HardEvent::MTE1_M>(last + IPQW_EVENT_BASE);\n  mp.unitFlag = 3;\n  mp.cmatrixInitVal = false;\n  MmadMx(cL0, aL0_1, bL0_1, mp);\n  SetFlag<HardEvent::M_MTE1>(last + IPQW_EVENT_BASE);\n}\n}\n'
_QPROJ_FULL_MX_SRC = "#define IPQW_QPROJ_M 96\n#define IPQW_QPROJ_NAME ipqw_qproj_full_mx\n" + _QPROJ_FULL_MX_COMMON_SRC
_QPROJ_FULL_MX_M128_SRC = "#define IPQW_QPROJ_M 128\n#define IPQW_QPROJ_NAME ipqw_qproj_full_mx_m128\n" + _QPROJ_FULL_MX_COMMON_SRC
_QPROJ_FULL_MX_M128_B_SRC = (
    "#define IPQW_QPROJ_M 128\n#define IPQW_QPROJ_NAME ipqw_qproj_full_mx_m128_b\n#define IPQW_EVENT_BASE 2\n" + _QPROJ_FULL_MX_COMMON_SRC
)
_QPROJ_FULL_MX3_COMMON_SRC = r"""
#ifndef IPQW_EVENT_BASE
#define IPQW_EVENT_BASE 0
#endif
#include <cstdint>
#include "kernel_operator.h"

extern "C" {
__aicore__ __attribute__((always_inline)) void IPQW_QPROJ_NAME(
    uint64_t a_l1, uint64_t sa_l1, uint64_t b_l1, uint64_t sb_l1,
    uint64_t b_gm, int32_t head,
    uint64_t a0_l0, uint64_t a1_l0, uint64_t b0_l0, uint64_t b1_l0,
    uint64_t c_l0) {
  using namespace AscendC;
  constexpr int32_t M = IPQW_QPROJ_M;
  constexpr int32_t N = 128;
  constexpr int32_t K = 1536;
  constexpr int32_t KT = 256;
  constexpr int32_t SKF = K / 32;

  LocalTensor<fp8_e4m3fn_t> aL1(
      TPosition::A1, static_cast<uint32_t>(a_l1), M * K);
  LocalTensor<fp8_e8m0_t> saL1(
      TPosition::A1, static_cast<uint32_t>(sa_l1), M * SKF);
  LocalTensor<fp8_e4m3fn_t> bL1_0(
      TPosition::B1, static_cast<uint32_t>(b_l1), KT * N);
  LocalTensor<fp8_e4m3fn_t> bL1_1(
      TPosition::B1, static_cast<uint32_t>(b_l1 + KT * N), KT * N);
  LocalTensor<fp8_e4m3fn_t> bL1_2(
      TPosition::B1, static_cast<uint32_t>(b_l1 + 2 * KT * N), KT * N);
  LocalTensor<fp8_e4m3fn_t> bL1_3(
      TPosition::B1, static_cast<uint32_t>(b_l1 + 3 * KT * N), KT * N);
  LocalTensor<fp8_e8m0_t> sbL1(
      TPosition::B1, static_cast<uint32_t>(sb_l1), SKF * N);
  LocalTensor<fp8_e4m3fn_t> aL0_0(
      TPosition::A2, static_cast<uint32_t>(a0_l0), M * KT);
  LocalTensor<fp8_e4m3fn_t> aL0_1(
      TPosition::A2, static_cast<uint32_t>(a1_l0), M * KT);
  LocalTensor<fp8_e4m3fn_t> bL0_0(
      TPosition::B2, static_cast<uint32_t>(b0_l0), KT * N);
  LocalTensor<fp8_e4m3fn_t> bL0_1(
      TPosition::B2, static_cast<uint32_t>(b1_l0), KT * N);
  LocalTensor<float> cL0(
      TPosition::CO1, static_cast<uint32_t>(c_l0), M * N);

  GlobalTensor<fp8_e4m3fn_t> srcB;
  srcB.SetGlobalBuffer(
      reinterpret_cast<__gm__ fp8_e4m3fn_t *>(b_gm), 32 * N * K);

  MmadParams mp;
  mp.m = M;
  mp.n = N;
  mp.k = KT;
  mp.cmatrixSource = false;
  mp.disableGemv = true;

  Nd2NzParams bPrefetch;
  bPrefetch.ndNum = 1;
  bPrefetch.nValue = N;
  bPrefetch.dValue = KT;
  bPrefetch.srcDValue = K;
  bPrefetch.dstNzC0Stride = N;
  bPrefetch.dstNzNStride = 1;
  bPrefetch.srcNdMatrixStride = 0;
  bPrefetch.dstNzMatrixStride = 0;

  DataCopy(bL1_0, srcB[head * N * K], bPrefetch);
  SetFlag<HardEvent::MTE2_MTE1>(IPQW_EVENT_BASE);
  DataCopy(bL1_1, srcB[head * N * K + KT], bPrefetch);
  SetFlag<HardEvent::MTE2_MTE1>(IPQW_EVENT_BASE + 1);
  DataCopy(bL1_2, srcB[head * N * K + 2 * KT], bPrefetch);
  SetFlag<HardEvent::MTE2_MTE1>(IPQW_EVENT_BASE + 2);
  DataCopy(bL1_3, srcB[head * N * K + 3 * KT], bPrefetch);
  SetFlag<HardEvent::MTE2_MTE1>(IPQW_EVENT_BASE + 3);

  for (int32_t tile = 0; tile < K / KT; ++tile) {
    const int32_t l1_slot = tile % 4;
    const int32_t l0_slot = tile & 1;
    WaitFlag<HardEvent::MTE2_MTE1>(l1_slot + IPQW_EVENT_BASE);
    if (tile >= 2) {
      WaitFlag<HardEvent::M_MTE1>(l0_slot + IPQW_EVENT_BASE);
    }

    LoadData2DParamsV2 ap;
    ap.mStartPosition = 0;
    ap.kStartPosition = tile * (KT / 32);
    ap.mStep = M / 16;
    ap.kStep = KT / 32;
    ap.srcStride = ap.mStep;
    ap.dstStride = ap.mStep;
    ap.ifTranspose = false;

    LoadData2DMxParams amx;
    amx.xStartPosition = 0;
    amx.yStartPosition = tile * 4;
    amx.xStep = M / 16;
    amx.yStep = 4;
    amx.srcStride = SKF / 2;
    amx.dstStride = 4;
    if (l0_slot == 0) {
      LoadData(aL0_0, aL1, saL1, ap, amx);
    } else {
      LoadData(aL0_1, aL1, saL1, ap, amx);
    }

    LoadData2DParamsV2 bp;
    bp.mStartPosition = 0;
    bp.kStartPosition = 0;
    bp.mStep = N / 16;
    bp.kStep = KT / 32;
    bp.srcStride = bp.mStep;
    bp.dstStride = bp.mStep;
    bp.ifTranspose = false;

    LoadData2DMxParams bmx;
    bmx.xStartPosition = 0;
    bmx.yStartPosition = tile * 4;
    bmx.xStep = N / 16;
    bmx.yStep = 4;
    bmx.srcStride = SKF / 2;
    bmx.dstStride = 4;
    if (l0_slot == 0) {
      if (l1_slot == 0) {
        LoadData(bL0_0, bL1_0, sbL1, bp, bmx);
      } else if (l1_slot == 1) {
        LoadData(bL0_0, bL1_1, sbL1, bp, bmx);
      } else if (l1_slot == 2) {
        LoadData(bL0_0, bL1_2, sbL1, bp, bmx);
      } else {
        LoadData(bL0_0, bL1_3, sbL1, bp, bmx);
      }
    } else {
      if (l1_slot == 0) {
        LoadData(bL0_1, bL1_0, sbL1, bp, bmx);
      } else if (l1_slot == 1) {
        LoadData(bL0_1, bL1_1, sbL1, bp, bmx);
      } else if (l1_slot == 2) {
        LoadData(bL0_1, bL1_2, sbL1, bp, bmx);
      } else {
        LoadData(bL0_1, bL1_3, sbL1, bp, bmx);
      }
    }
    SetFlag<HardEvent::MTE1_M>(l0_slot + IPQW_EVENT_BASE);
    SetFlag<HardEvent::MTE1_MTE2>(l1_slot + IPQW_EVENT_BASE);

    if (tile + 4 < K / KT) {
      WaitFlag<HardEvent::MTE1_MTE2>(l1_slot + IPQW_EVENT_BASE);
      if (l1_slot == 0) {
        DataCopy(
            bL1_0, srcB[head * N * K + (tile + 4) * KT], bPrefetch);
      } else if (l1_slot == 1) {
        DataCopy(
            bL1_1, srcB[head * N * K + (tile + 4) * KT], bPrefetch);
      } else if (l1_slot == 2) {
        DataCopy(
            bL1_2, srcB[head * N * K + (tile + 4) * KT], bPrefetch);
      } else {
        DataCopy(
            bL1_3, srcB[head * N * K + (tile + 4) * KT], bPrefetch);
      }
      SetFlag<HardEvent::MTE2_MTE1>(l1_slot + IPQW_EVENT_BASE);
    }

    if (tile > 0) {
      const int32_t prev = l0_slot ^ 1;
      WaitFlag<HardEvent::MTE1_M>(prev + IPQW_EVENT_BASE);
      mp.unitFlag = 2;
      mp.cmatrixInitVal = (tile == 1);
      if (prev == 0) {
        MmadMx(cL0, aL0_0, bL0_0, mp);
      } else {
        MmadMx(cL0, aL0_1, bL0_1, mp);
      }
      SetFlag<HardEvent::M_MTE1>(prev + IPQW_EVENT_BASE);
    }
  }

  constexpr int32_t last = 1;
  WaitFlag<HardEvent::MTE1_M>(last + IPQW_EVENT_BASE);
  mp.unitFlag = 3;
  mp.cmatrixInitVal = false;
  MmadMx(cL0, aL0_1, bL0_1, mp);
  SetFlag<HardEvent::M_MTE1>(last + IPQW_EVENT_BASE);
}
}
"""
_QPROJ_FULL_MX3_SRC = (
    "#define IPQW_QPROJ_M 96\n"
    "#define IPQW_QPROJ_NAME ipqw_qproj_full_mx\n"
    + _QPROJ_FULL_MX3_COMMON_SRC
)
_QPROJ_FULL_MX_M128_3_SRC = (
    "#define IPQW_QPROJ_M 128\n"
    "#define IPQW_QPROJ_NAME ipqw_qproj_full_mx_m128\n"
    + _QPROJ_FULL_MX3_COMMON_SRC
)
_QPROJ_FULL_MX_M128_B_3_SRC = (
    "#define IPQW_QPROJ_M 128\n"
    "#define IPQW_QPROJ_NAME ipqw_qproj_full_mx_m128_b\n"
    "#define IPQW_EVENT_BASE 4\n"
    + _QPROJ_FULL_MX3_COMMON_SRC
)
@tla.extern(source=_QPROJ_FULL_MX3_SRC, name="ipqw_qproj_full_mx")
def _ipqw_qproj_full_mx(
    a_l1: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l1],
    sa_l1: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    b_l1: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l1],
    sb_l1: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    b_gm: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.gm],
    head: tla.Int32,
    a0_l0: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0a],
    a1_l0: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0a],
    b0_l0: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0b],
    b1_l0: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0b],
    c_l0: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
) -> None: ...
@tla.extern(source=_QPROJ_FULL_MX_M128_SRC, name="ipqw_qproj_full_mx_m128")
def _ipqw_qproj_full_mx_m128(
    a_l1: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l1],
    sa_l1: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    b_l1: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l1],
    sb_l1: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    b_gm: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.gm],
    head: tla.Int32,
    a0_l0: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0a],
    a1_l0: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0a],
    b0_l0: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0b],
    b1_l0: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0b],
    c_l0: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
) -> None: ...
@tla.extern(source=_QPROJ_FULL_MX_M128_B_SRC, name="ipqw_qproj_full_mx_m128_b")
def _ipqw_qproj_full_mx_m128_b(
    a_l1: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l1],
    sa_l1: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    b_l1: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l1],
    sb_l1: tla.Pointer[tla.UInt8, tla.AddressSpace.l1],
    b_gm: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.gm],
    head: tla.Int32,
    a0_l0: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0a],
    a1_l0: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0a],
    b0_l0: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0b],
    b1_l0: tla.Pointer[tla.Float8E4M3FN, tla.AddressSpace.l0b],
    c_l0: tla.Pointer[tla.Float32, tla.AddressSpace.l0c],
) -> None: ...
@tla.jit
def _quantize_q_ub_head_scatter(
    ub_had_ptr,
    gm_q,
    gm_scale,
    head,
    start,
    rows,
    ub_q_ptr,
    ub_scale_ptr,
    output_slot,
    scale_ready,
    tile_rows,
):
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
    ub_scale_2d = tla.make_tensor(
        ub_scale_ptr,
        tla.make_layout(
            tla.make_shape(1, tile_rows),
            tla.make_stride(tile_rows, 1),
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
        mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        scale_mask, _ = tla.update_mask(1, dtype=tla.Float32)
        for local_row in tla.range(0, tile_rows, 1):
            ub_q_row = tla.make_tensor(
                ub_q_ptr + local_row * HEAD_DIM,
                tla.make_layout(
                    tla.make_shape(1, HEAD_DIM),
                    tla.make_stride(HEAD_DIM, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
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
            x0 = x0.to(tla.BFloat16, cast_bf16, mask=mask).to(tla.Float32, widen)
            x1 = x1.to(tla.BFloat16, cast_bf16, mask=mask).to(tla.Float32, widen)
            amax = tla.max(
                tla.abs(x0, mask=mask).reduce(tla.ReductionOp.MAX, mask=mask),
                tla.abs(x1, mask=mask).reduce(tla.ReductionOp.MAX, mask=mask),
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
            _store64_fp8(tla.mul(x0, inv, mask=mask), ub_q_row, 0)
            _store64_fp8(tla.mul(x1, inv, mask=mask), ub_q_row, 1)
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
    for chunk in tla.range_constexpr(tile_rows // 8):
        token = start + chunk * 8
        if token + 8 <= rows:
            gm_q_block = tla.make_tensor(
                gm_q.ptr + token.to(tla.Int64) * tla.Int64(NUM_HEADS * HEAD_DIM) + head.to(tla.Int64) * tla.Int64(HEAD_DIM),
                tla.make_layout(
                    tla.make_shape(8, HEAD_DIM),
                    tla.make_stride(NUM_HEADS * HEAD_DIM, 1),
                    layoutTag=tla.arch.RowMajor,
                ),
            )
            tla.copy(
                gm_q_block,
                tla.make_tensor(
                    ub_q_ptr + chunk * 8 * HEAD_DIM,
                    tla.make_layout(
                        tla.make_shape(8, HEAD_DIM),
                        tla.make_stride(HEAD_DIM, 1),
                        layoutTag=tla.arch.RowMajor,
                    ),
                ),
            )
        else:
            for local_row in tla.range(0, 8, 1):
                row = token + local_row
                if row < rows:
                    gm_q_row = tla.make_tensor(
                        gm_q.ptr + row.to(tla.Int64) * tla.Int64(NUM_HEADS * HEAD_DIM) + head.to(tla.Int64) * tla.Int64(HEAD_DIM),
                        tla.make_layout(
                            tla.make_shape(1, HEAD_DIM),
                            tla.make_stride(HEAD_DIM, 1),
                            layoutTag=tla.arch.RowMajor,
                        ),
                    )
                    tla.copy(
                        gm_q_row,
                        tla.make_tensor(
                            ub_q_ptr + (chunk * 8 + local_row) * HEAD_DIM,
                            tla.make_layout(
                                tla.make_shape(1, HEAD_DIM),
                                tla.make_stride(HEAD_DIM, 1),
                                layoutTag=tla.arch.RowMajor,
                            ),
                        ),
                    )
    output_slot.unlock(pipe=tla.pipes.MTE3)
    output_slot.lock(pipe=tla.pipes.VECTOR)
    with tla.vec.func(mode="simt", thread_block_dim=tile_rows):
        tid, _, _ = tla.arch.thread_idx()
        scale_row = start + tid
        if scale_row < rows:
            gm_scale[scale_row * NUM_HEADS + head, 0] = ub_scale[tid]
    output_slot.unlock(pipe=tla.pipes.VECTOR)
@tla.kernel(core_ratio=tla.arch.C1V2)
def t96_persistent_projection_post_kernel(
    gm_q_c: tla.Tensor,
    gm_wq_b: tla.Tensor,
    gm_q_scale: tla.Tensor,
    gm_wq_scale: tla.Tensor,
    gm_hidden: tla.Tensor,
    gm_wk_w: tla.Tensor,
    gm_had: tla.Tensor,
    gm_ln_w: tla.Tensor,
    gm_ln_b: tla.Tensor,
    gm_q_work: tla.Tensor,
    gm_kw: tla.Tensor,
    gm_k_norm: tla.Tensor,
    gm_weights: tla.Tensor,
    gm_q_fp8: tla.Tensor,
    gm_q_out_scale: tla.Tensor,
    gm_k_out: tla.Tensor,
    gm_cache: tla.Tensor,
    gm_scale_cache: tla.Tensor,
    gm_slots: tla.Tensor,
    cache_page_stride: tla.Int64,
    cache_scale_page_stride: tla.Int64,
    _q_m_alloc: tla.Constexpr[int],
    _q_m_valid: tla.Constexpr[int],
    _k_rows: tla.Constexpr[int],
) -> None:
    """One-launch projection/post master with Q/K overlap."""
    q_m = _q_m_alloc
    q_m_valid = _q_m_valid
    q_n = 128
    q_k = Q_LORA
    q_k_tile = 256
    q_sk = q_k // MX_GROUP
    q_block_m = 128
    q_half_m = 64
    k_m = 16
    k_n = 32
    k_k_tile = 512
    k_half_m = 8
    q_rows = gm_q_fp8.origin_shape[0]
    q_blocks = q_rows // q_block_m
    k_rows = _k_rows
    k_row_groups = (k_rows + k_m - 1) // k_m
    k_blocks = (k_rows + k_m - 1) // k_m
    k_tasks = k_row_groups * (KW_WIDTH // k_n)
    block_idx = tla.arch.block_idx()
    vec_idx = tla.arch.sub_block_idx()
    dtype_a = gm_q_c.ptr.dtype
    dtype_b = gm_wq_b.ptr.dtype
    bf16 = tla.BFloat16
    gm_wk_packed = tla.make_tensor(
        gm_wk_w.ptr,
        tla.make_layout_with_tag((HIDDEN, KW_WIDTH), bf16, tla.arch.nZ),
    )
    l1a = tla.allocate(q_m * q_k, dtype_a, tla.AddressSpace.l1, 512)
    l1sa = tla.allocate(q_m * q_sk, tla.UInt8, tla.AddressSpace.l1, 512)
    l1b_bytes = max(
        4 * q_k_tile * q_n,
        2 * k_k_tile * k_n * 2,
    )
    l1b = tla.allocate(l1b_bytes, dtype_b, tla.AddressSpace.l1, 512)
    l1sb = tla.allocate(q_sk * q_n, tla.UInt8, tla.AddressSpace.l1, 512)
    l0a_bytes = max(
        2 * q_m * q_k_tile,
        2 * k_m * k_k_tile * 2,
    )
    l0a = tla.allocate(l0a_bytes, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(
        max(32768, 2 * k_k_tile * k_n * 2),
        dtype_b,
        tla.AddressSpace.l0b,
        1024,
    )
    l0c = tla.allocate(q_block_m * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024)
    ub_had = tla.allocate(q_block_m * HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256)
    ub_q = tla.allocate(q_half_m * HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256)
    ub_q_scale = tla.allocate(q_half_m, tla.Float32, tla.AddressSpace.ub, 256)
    ub_k_x = tla.allocate(HEAD_DIM, bf16, tla.AddressSpace.ub, 256)
    ub_k_q = tla.allocate(HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256)
    ub_k_scale = tla.allocate(1, tla.Float32, tla.AddressSpace.ub, 256)
    ub_ln_row = tla.allocate(256, bf16, tla.AddressSpace.ub, 256)
    ub_ln_w = tla.allocate(HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256)
    ub_ln_b = tla.allocate(HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256)
    ub_ln_y = tla.allocate(HEAD_DIM, bf16, tla.AddressSpace.ub, 256)
    ub_ln_rows = tla.allocate((k_half_m + 1) * 256, bf16, tla.AddressSpace.ub, 256)
    ub_ln_y_rows = tla.allocate((k_half_m + 1) * HEAD_DIM, bf16, tla.AddressSpace.ub, 256)
    ub_k_x_rows = tla.allocate((k_half_m + 1) * HEAD_DIM, bf16, tla.AddressSpace.ub, 256)
    ub_k_q_rows = tla.allocate(
        (k_half_m + 1) * HEAD_DIM,
        tla.UInt8,
        tla.AddressSpace.ub,
        256,
    )
    ub_k_scale_rows = tla.allocate(
        (k_half_m + 1) * 64,
        tla.Float32,
        tla.AddressSpace.ub,
        256,
    )
    t_l1a = tla.make_tensor(l1a, tla.make_layout_with_tag((q_m, q_k), dtype_a, tla.arch.zN))
    t_l1sa = tla.make_tensor(
        l1sa,
        tla.make_layout(
            tla.make_shape(q_m * q_sk),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    t_l1sb = tla.make_tensor(
        l1sb,
        tla.make_layout(
            tla.make_shape(q_sk * q_n),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    t_l0c = tla.make_tensor(
        l0c,
        tla.make_layout_with_tag((q_m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout),
    )
    row_layout = tla.make_layout(
        tla.make_shape(1, HEAD_DIM),
        tla.make_stride(HEAD_DIM, 1),
        layoutTag=tla.arch.RowMajor,
    )
    wide_row_layout = tla.make_layout(
        tla.make_shape(1, 256),
        tla.make_stride(256, 1),
        layoutTag=tla.arch.RowMajor,
    )
    scalar_layout = tla.make_layout(
        tla.make_shape(1, 1),
        tla.make_stride(1, 1),
        layoutTag=tla.arch.RowMajor,
    )
    t_ub_k_x = tla.make_tensor(ub_k_x, row_layout)
    t_ub_k_q = tla.make_tensor(ub_k_q, row_layout)
    t_ub_k_scale = tla.make_tensor(ub_k_scale, scalar_layout)
    t_ub_ln_row = tla.make_tensor(ub_ln_row, wide_row_layout)
    t_ub_ln_w = tla.make_tensor(ub_ln_w, row_layout)
    t_ub_ln_b = tla.make_tensor(ub_ln_b, row_layout)
    t_ub_ln_y = tla.make_tensor(ub_ln_y, row_layout)
    t_ub_ln_rows = tla.make_tensor(
        ub_ln_rows,
        tla.make_layout(
            tla.make_shape(k_half_m, 256),
            tla.make_stride(256, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    t_ub_ln_y_rows = tla.make_tensor(
        ub_ln_y_rows,
        tla.make_layout(
            tla.make_shape(k_half_m, HEAD_DIM),
            tla.make_stride(HEAD_DIM, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    t_ub_k_x_rows = tla.make_tensor(
        ub_k_x_rows,
        tla.make_layout(
            tla.make_shape(k_half_m, HEAD_DIM),
            tla.make_stride(HEAD_DIM, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    t_ub_k_q_rows = tla.make_tensor(
        ub_k_q_rows,
        tla.make_layout(
            tla.make_shape(k_half_m, HEAD_DIM),
            tla.make_stride(HEAD_DIM, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    t_ub_k_scale_rows = tla.make_tensor(
        ub_k_scale_rows,
        tla.make_layout(
            tla.make_shape(k_half_m, 1),
            tla.make_stride(64, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    q_l1_ready = tla.flag("pm_q_l1", tla.pipes.MTE2, tla.pipes.MTE1, id=7)
    q_mmad_done = tla.flag("pm_q_mmad", tla.pipes.CUBE, tla.pipes.FIX, id=7)
    q_ready = tla.cross_flag("pm_q_ready", mode=2)
    q_scale_ready = tla.flag("pm_q_scale", tla.pipes.VECTOR, tla.pipes.MTE3, id=7)
    q_output_slot = tla.mutex(resource="pm_q_output", id=0)
    k_input_slot = tla.mutex(resource="pm_k_input", id=1)
    k_output_slot = tla.mutex(resource="pm_k_output", id=2)
    ln_input0 = tla.mutex(resource="pm_ln_input0", id=3)
    ln_input1 = tla.mutex(resource="pm_ln_input1", id=4)
    norm_ready0 = tla.cross_flag("pm_norm0", mode=4)
    norm_ready1 = tla.cross_flag("pm_norm1", mode=4)
    k_had_ready = tla.cross_flag("pm_k_had", mode=2)
    qbar_arrive = tla.cross_flag("pm_qbar_arrive", mode=4)
    qbar_ffts = tla.cross_flag("pm_qbar_ffts", mode=0)
    qbar_done = tla.cross_flag("pm_qbar_done", mode=2)
    kbar_arrive = tla.cross_flag("pm_kbar_arrive", mode=4)
    kbar_ffts = tla.cross_flag("pm_kbar_ffts", mode=0)
    kbar_done = tla.cross_flag("pm_kbar_done", mode=2)
    k_ab_ready0 = tla.flag("pm_k_ab0", tla.pipes.MTE2, tla.pipes.MTE1, id=3)
    k_ab_ready1 = tla.flag("pm_k_ab1", tla.pipes.MTE2, tla.pipes.MTE1, id=4)
    k_l0_ready0 = tla.flag("pm_k_l00", tla.pipes.MTE1, tla.pipes.CUBE, id=3)
    k_l0_ready1 = tla.flag("pm_k_l01", tla.pipes.MTE1, tla.pipes.CUBE, id=4)
    k_l1_free0 = tla.flag("pm_k_l1_free0", tla.pipes.MTE1, tla.pipes.MTE2, id=3)
    k_l1_free1 = tla.flag("pm_k_l1_free1", tla.pipes.MTE1, tla.pipes.MTE2, id=4)
    k_l0_free0 = tla.flag("pm_k_l0_free0", tla.pipes.CUBE, tla.pipes.MTE1, id=3)
    k_l0_free1 = tla.flag("pm_k_l0_free1", tla.pipes.CUBE, tla.pipes.MTE1, id=4)
    l1a_bf16 = tla.recast_ptr(l1a, dtype=bf16)
    l1b_bf16 = tla.recast_ptr(l1b, dtype=bf16)
    l0a_bf16 = tla.recast_ptr(l0a, dtype=bf16)
    l0b_bf16 = tla.recast_ptr(l0b, dtype=bf16)
    t_l1a_k = tla.make_tensor(
        l1a_bf16,
        tla.make_layout_with_tag((k_m, k_k_tile), bf16, tla.arch.zN),
    )
    t_l1b_k = tla.make_tensor(
        l1b_bf16,
        tla.make_layout_with_tag((k_k_tile, k_n), bf16, tla.arch.nZ),
    )
    t_l0a_k = tla.make_tensor(
        l0a_bf16,
        tla.make_layout_with_tag((k_m, k_k_tile), bf16, tla.arch.zN),
    )
    t_l0b_k = tla.make_tensor(
        l0b_bf16,
        tla.make_layout_with_tag((k_k_tile, k_n), bf16, tla.arch.nZ),
    )
    t_l0c_k = tla.make_tensor(
        l0c,
        tla.make_layout_with_tag((k_m, k_n), tla.Float32, tla.arch.L0Clayout),
    )
    t_l1a_k1 = tla.make_tensor(
        l1a_bf16 + k_m * k_k_tile,
        tla.make_layout_with_tag((k_m, k_k_tile), bf16, tla.arch.zN),
    )
    t_l1b_k1 = tla.make_tensor(
        l1b_bf16 + k_k_tile * k_n,
        tla.make_layout_with_tag((k_k_tile, k_n), bf16, tla.arch.nZ),
    )
    t_l0a_k1 = tla.make_tensor(
        l0a_bf16 + k_m * k_k_tile,
        tla.make_layout_with_tag((k_m, k_k_tile), bf16, tla.arch.zN),
    )
    t_l0b_k1 = tla.make_tensor(
        l0b_bf16 + k_k_tile * k_n,
        tla.make_layout_with_tag((k_k_tile, k_n), bf16, tla.arch.nZ),
    )
    with tla.cube():
        if block_idx < NUM_HEADS:
            tla.copy(
                tla.tile_view(
                    t_l1a,
                    tla.make_shape(q_m_valid, q_k),
                    tla.make_coord(0, 0),
                ),
                tla.tile_view(
                    gm_q_c,
                    tla.make_shape(q_m_valid, q_k),
                    tla.make_coord(0, 0),
                ),
            )
            tla.copy(
                t_l1sa,
                tla.tile_view(
                    gm_q_scale,
                    tla.make_shape(q_m * q_sk),
                    tla.make_coord(0),
                ),
            )
            tla.copy(
                t_l1sb,
                tla.tile_view(
                    gm_wq_scale,
                    tla.make_shape(q_sk * q_n),
                    tla.make_coord(block_idx),
                ),
            )
            tla.set_flag(q_l1_ready)
            tla.wait_flag(q_l1_ready)
            if tla.const_expr(q_m == 96):
                _ipqw_qproj_full_mx(
                    t_l1a.ptr,
                    t_l1sa.ptr,
                    l1b,
                    t_l1sb.ptr,
                    gm_wq_b.ptr,
                    tla.Int32(block_idx),
                    l0a,
                    l0a + q_m * q_k_tile,
                    l0b,
                    l0b + q_k_tile * q_n,
                    l0c,
                )
            else:
                _ipqw_qproj_full_mx_m128(
                    t_l1a.ptr,
                    t_l1sa.ptr,
                    l1b,
                    t_l1sb.ptr,
                    gm_wq_b.ptr,
                    tla.Int32(block_idx),
                    l0a,
                    l0a + q_m * q_k_tile,
                    l0b,
                    l0b + q_k_tile * q_n,
                    l0c,
                )
            tla.set_flag(q_mmad_done)
            tla.wait_flag(q_mmad_done)
            tla.copy(
                tla.tile_view(
                    gm_q_work,
                    tla.make_shape(q_m_valid, q_n),
                    tla.make_coord(0, block_idx),
                ),
                tla.tile_view(
                    t_l0c,
                    tla.make_shape(q_m_valid, q_n),
                    tla.make_coord(0, 0),
                ),
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )
            tla.pipe_barrier(tla.pipes.FIX)
        tla.sync_all()
        if block_idx < q_rows // q_block_m:
            _ipqw_qhad_full(
                gm_q_work.ptr + block_idx.to(tla.Int64) * tla.Int64(q_block_m * HEAD_DIM),
                gm_had.ptr,
                l1a_bf16,
                l1b_bf16,
                l0a_bf16,
                l0b_bf16,
                l0c,
                ub_had,
            )
            tla.pipe_barrier(tla.pipes.FIX)
            tla.cross_core_set_flag(q_ready, tla.pipes.FIX)
            tla.pipe_barrier(tla.pipes.ALL)
        for task_round in tla.range_constexpr(2):
            k_task = block_idx + task_round * 32
            if k_task < k_tasks:
                row_group_k = k_task // (KW_WIDTH // k_n)
                n_tile_k = k_task % (KW_WIDTH // k_n)
                tla.set_flag(k_l1_free0)
                tla.set_flag(k_l1_free1)
                tla.set_flag(k_l0_free0)
                tla.set_flag(k_l0_free1)
                tla.wait_flag(k_l1_free0)
                gm_k_a0 = tla.tile_view(
                    gm_hidden,
                    tla.make_shape(k_m, k_k_tile),
                    tla.make_coord(row_group_k, 0),
                )
                k_m_valid = gm_k_a0.origin_shape[0]
                if k_m_valid < k_m:
                    t_l1a_k.fill(0)
                tla.copy(
                    tla.tile_view(
                        t_l1a_k,
                        tla.make_shape(k_m_valid, k_k_tile),
                        tla.make_coord(0, 0),
                    ),
                    tla.tile_view(
                        gm_k_a0,
                        tla.make_shape(k_m_valid, k_k_tile),
                        tla.make_coord(0, 0),
                    ),
                )
                tla.copy(
                    t_l1b_k,
                    tla.tile_view(
                        gm_wk_packed,
                        tla.make_shape(k_k_tile, k_n),
                        tla.make_coord(0, n_tile_k),
                    ),
                )
                tla.set_flag(k_ab_ready0)
                tla.wait_flag(k_ab_ready0)
                tla.wait_flag(k_l0_free0)
                tla.copy(t_l0a_k, t_l1a_k)
                tla.copy(t_l0b_k, t_l1b_k)
                tla.set_flag(k_l1_free0)
                tla.set_flag(k_l0_ready0)
                tla.wait_flag(k_l0_ready0)
                for pair in tla.range_constexpr(HIDDEN // (2 * k_k_tile)):
                    even = pair * 2
                    odd = even + 1
                    tla.wait_flag(k_l1_free1)
                    gm_k_a1 = tla.tile_view(
                        gm_hidden,
                        tla.make_shape(k_m, k_k_tile),
                        tla.make_coord(row_group_k, odd),
                    )
                    k_m_valid1 = gm_k_a1.origin_shape[0]
                    if k_m_valid1 < k_m:
                        t_l1a_k1.fill(0)
                    tla.copy(
                        tla.tile_view(
                            t_l1a_k1,
                            tla.make_shape(k_m_valid1, k_k_tile),
                            tla.make_coord(0, 0),
                        ),
                        tla.tile_view(
                            gm_k_a1,
                            tla.make_shape(k_m_valid1, k_k_tile),
                            tla.make_coord(0, 0),
                        ),
                    )
                    tla.copy(
                        t_l1b_k1,
                        tla.tile_view(
                            gm_wk_packed,
                            tla.make_shape(k_k_tile, k_n),
                            tla.make_coord(odd, n_tile_k),
                        ),
                    )
                    tla.set_flag(k_ab_ready1)
                    tla.wait_flag(k_ab_ready1)
                    tla.wait_flag(k_l0_free1)
                    tla.copy(t_l0a_k1, t_l1a_k1)
                    tla.copy(t_l0b_k1, t_l1b_k1)
                    tla.set_flag(k_l1_free1)
                    tla.set_flag(k_l0_ready1)
                    tla.wait_flag(k_l0_ready1)
                    tla.mmad(
                        t_l0c_k,
                        t_l0a_k,
                        t_l0b_k,
                        init_c=(even == 0),
                        unit_flag=0b10,
                    )
                    tla.set_flag(k_l0_free0)
                    if even + 2 < HIDDEN // k_k_tile:
                        nxt = odd + 1
                        tla.wait_flag(k_l1_free0)
                        gm_k_a_next = tla.tile_view(
                            gm_hidden,
                            tla.make_shape(k_m, k_k_tile),
                            tla.make_coord(row_group_k, nxt),
                        )
                        k_m_valid0 = gm_k_a_next.origin_shape[0]
                        if k_m_valid0 < k_m:
                            t_l1a_k.fill(0)
                        tla.copy(
                            tla.tile_view(
                                t_l1a_k,
                                tla.make_shape(k_m_valid0, k_k_tile),
                                tla.make_coord(0, 0),
                            ),
                            tla.tile_view(
                                gm_k_a_next,
                                tla.make_shape(k_m_valid0, k_k_tile),
                                tla.make_coord(0, 0),
                            ),
                        )
                        tla.copy(
                            t_l1b_k,
                            tla.tile_view(
                                gm_wk_packed,
                                tla.make_shape(k_k_tile, k_n),
                                tla.make_coord(nxt, n_tile_k),
                            ),
                        )
                        tla.set_flag(k_ab_ready0)
                        tla.wait_flag(k_ab_ready0)
                        tla.wait_flag(k_l0_free0)
                        tla.copy(t_l0a_k, t_l1a_k)
                        tla.copy(t_l0b_k, t_l1b_k)
                        tla.set_flag(k_l1_free0)
                        tla.set_flag(k_l0_ready0)
                        tla.wait_flag(k_l0_ready0)
                    tla.mmad(
                        t_l0c_k,
                        t_l0a_k1,
                        t_l0b_k1,
                        init_c=False,
                        unit_flag=0b11 if odd == HIDDEN // k_k_tile - 1 else 0b10,
                    )
                    tla.set_flag(k_l0_free1)
                tla.wait_flag(k_l0_free0)
                tla.wait_flag(k_l0_free1)
                gm_kw_tile = tla.tile_view(
                    gm_kw,
                    tla.make_shape(k_m, k_n),
                    tla.make_coord(row_group_k, n_tile_k),
                )
                kw_valid = gm_kw_tile.origin_shape[0]
                tla.copy(
                    tla.tile_view(
                        gm_kw_tile,
                        tla.make_shape(kw_valid, k_n),
                        tla.make_coord(0, 0),
                    ),
                    tla.tile_view(
                        t_l0c_k,
                        tla.make_shape(kw_valid, k_n),
                        tla.make_coord(0, 0),
                    ),
                    tla.params.CopyL0C2DstParams(unit_flag=0b11),
                )
                tla.pipe_barrier(tla.pipes.FIX)
                tla.wait_flag(k_l1_free0)
                tla.wait_flag(k_l1_free1)
        tla.pipe_barrier(tla.pipes.ALL)
        if tla.const_expr(k_rows == 120):
            tla.sync_all()
        else:
            tla.cross_core_wait_flag(kbar_arrive, tla.pipes.SCALAR, aiv_id=0)
            tla.cross_core_wait_flag(kbar_arrive, tla.pipes.SCALAR, aiv_id=1)
            tla.cross_core_set_flag(kbar_ffts, tla.pipes.FIX)
            tla.cross_core_wait_flag(kbar_ffts, tla.pipes.SCALAR)
            tla.cross_core_set_flag(kbar_done, tla.pipes.SCALAR)
        if block_idx >= q_blocks + 2 and block_idx < q_blocks + 2 + k_blocks:
            k_post_block = block_idx - (q_blocks + 2)
            tla.cross_core_wait_flag(norm_ready0, tla.pipes.SCALAR, aiv_id=0)
            tla.cross_core_wait_flag(norm_ready1, tla.pipes.SCALAR, aiv_id=1)
            _ipqw_kpost_full(
                gm_k_norm.ptr + k_post_block.to(tla.Int64) * tla.Int64(k_m * HEAD_DIM),
                gm_had.ptr,
                l1a_bf16,
                l1b_bf16,
                l0a_bf16,
                l0b_bf16,
                l0c,
            )
            tla.copy(
                tla.tile_view(
                    gm_k_out,
                    tla.make_shape(k_m, HEAD_DIM),
                    tla.make_coord(k_post_block, 0),
                ),
                tla.make_tensor(
                    l0c,
                    tla.make_layout_with_tag(
                        (k_m, HEAD_DIM),
                        tla.Float32,
                        tla.arch.L0Clayout,
                    ),
                ),
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )
            tla.pipe_barrier(tla.pipes.FIX)
            tla.cross_core_set_flag(k_had_ready, tla.pipes.FIX)
            tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        tla.sync_all()
        if block_idx < q_blocks:
            tla.cross_core_wait_flag(q_ready, tla.pipes.VECTOR)
            start = block_idx * q_block_m + vec_idx * q_half_m
            _quantize_q_ub_tile32(
                ub_had,
                gm_q_fp8,
                gm_q_out_scale,
                start,
                ub_q,
                ub_q_scale,
                q_output_slot,
                q_scale_ready,
                q_half_m,
            )
        tla.pipe_barrier(tla.pipes.ALL)
        if tla.const_expr(k_rows == 120):
            tla.sync_all()
        else:
            if vec_idx == 0:
                tla.cross_core_set_flag(kbar_arrive, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_set_flag(kbar_arrive, tla.pipes.MTE3, aiv_id=1)
            tla.cross_core_wait_flag(kbar_done, tla.pipes.SCALAR)
        if block_idx >= q_blocks + 2 and block_idx < q_blocks + 2 + k_blocks:
            k_post_block = block_idx - (q_blocks + 2)
            row_start = k_post_block * k_m + vec_idx * k_half_m
            if vec_idx == 0:
                ln_input0.lock(pipe=tla.pipes.MTE2)
                tla.copy(t_ub_ln_w, gm_ln_w)
                tla.copy(t_ub_ln_b, gm_ln_b)
                ln_input0.unlock(pipe=tla.pipes.MTE2)
            else:
                ln_input1.lock(pipe=tla.pipes.MTE2)
                tla.copy(t_ub_ln_w, gm_ln_w)
                tla.copy(t_ub_ln_b, gm_ln_b)
                ln_input1.unlock(pipe=tla.pipes.MTE2)
            ln_slot = ln_input0 if vec_idx == 0 else ln_input1
            _layer_norm_simd_hoisted_rows8(
                gm_kw,
                t_ub_ln_rows,
                t_ub_ln_w,
                t_ub_ln_b,
                t_ub_ln_y_rows,
                gm_k_norm,
                row_start,
                ln_slot,
            )
            _copy_ln_weight_rows_simt(
                gm_kw,
                gm_weights,
                row_start,
            )
            tla.data_sync_barrier(tla.params.DsbTarget.GM)
            tla.pipe_barrier(tla.pipes.MTE3)
            if vec_idx == 0:
                tla.cross_core_set_flag(norm_ready0, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_set_flag(norm_ready1, tla.pipes.MTE3, aiv_id=1)
            tla.cross_core_wait_flag(k_had_ready, tla.pipes.VECTOR)
            tla.pipe_barrier(tla.pipes.ALL)
            if row_start + k_half_m <= k_rows:
                _quantize_k_cache_rows_paged8(
                    gm_k_out,
                    gm_cache,
                    gm_scale_cache,
                    gm_slots,
                    row_start,
                    t_ub_k_x_rows,
                    t_ub_k_q_rows,
                    t_ub_k_scale_rows,
                    k_input_slot,
                    k_output_slot,
                    cache_page_stride,
                    cache_scale_page_stride,
                )
            else:
                for quant_row in tla.range(0, k_half_m, 1):
                    row = row_start + quant_row
                    if row < k_rows:
                        _quantize_k_cache_row_paged(
                            gm_k_out,
                            gm_cache,
                            gm_scale_cache,
                            gm_slots,
                            row,
                            t_ub_k_x,
                            t_ub_k_q,
                            t_ub_k_scale,
                            k_input_slot,
                            k_output_slot,
                            cache_page_stride,
                            cache_scale_page_stride,
                        )
        tla.pipe_barrier(tla.pipes.ALL)
@tla.kernel(core_ratio=tla.arch.C1V2)
def t120_head_major_pipeline_kernel(
    gm_q_c: tla.Tensor,
    gm_wq_b: tla.Tensor,
    gm_q_scale: tla.Tensor,
    gm_wq_scale: tla.Tensor,
    gm_hidden: tla.Tensor,
    gm_wk_w: tla.Tensor,
    gm_had: tla.Tensor,
    gm_ln_w: tla.Tensor,
    gm_ln_b: tla.Tensor,
    gm_q_work: tla.Tensor,
    gm_kw: tla.Tensor,
    gm_k_norm: tla.Tensor,
    gm_weights: tla.Tensor,
    gm_q_fp8: tla.Tensor,
    gm_q_out_scale: tla.Tensor,
    gm_k_out: tla.Tensor,
    gm_cache: tla.Tensor,
    gm_scale_cache: tla.Tensor,
    gm_slots: tla.Tensor,
    cache_page_stride: tla.Int64,
    cache_scale_page_stride: tla.Int64,
) -> None:
    """T=120 head-major Q chain paired with sixteen K projection workers."""
    q_m = 128
    q_rows = 120
    q_n = 128
    q_k = Q_LORA
    q_k_tile = 256
    q_sk = q_k // MX_GROUP
    q_block_rows = 64
    q_workers = 16
    k_workers = 16
    k_m = 16
    k_n = 32
    k_k_tile = 512
    k_half_m = 8
    k_post_m = 16
    k_blocks = 8
    k_tasks = 40
    block_idx = tla.arch.block_idx()
    vec_idx = tla.arch.sub_block_idx()
    dtype_a = gm_q_c.ptr.dtype
    dtype_b = gm_wq_b.ptr.dtype
    bf16 = tla.BFloat16
    gm_wk_packed = tla.make_tensor(
        gm_wk_w.ptr,
        tla.make_layout_with_tag((HIDDEN, KW_WIDTH), bf16, tla.arch.nZ),
    )
    l1a = tla.allocate(q_m * q_k, dtype_a, tla.AddressSpace.l1, 512)
    l1sa = tla.allocate(q_m * q_sk, tla.UInt8, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(
        max(2 * q_k_tile * q_n, 2 * k_k_tile * k_n * 2),
        dtype_b,
        tla.AddressSpace.l1,
        512,
    )
    l1sb = tla.allocate(q_sk * q_n, tla.UInt8, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(
        max(2 * q_m * q_k_tile, 2 * k_m * k_k_tile * 2),
        dtype_a,
        tla.AddressSpace.l0a,
        1024,
    )
    l0b = tla.allocate(
        max(2 * q_k_tile * q_n, 2 * k_k_tile * k_n * 2),
        dtype_b,
        tla.AddressSpace.l0b,
        1024,
    )
    l0c = tla.allocate(q_m * HEAD_DIM, tla.Float32, tla.AddressSpace.l0c, 1024)
    ub_had = tla.allocate(q_m * HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256)
    ub_had1 = tla.allocate(q_m * HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256)
    ub_q = tla.allocate(
        q_block_rows * HEAD_DIM,
        tla.UInt8,
        tla.AddressSpace.ub,
        256,
    )
    ub_q_scale = tla.allocate(q_block_rows, tla.Float32, tla.AddressSpace.ub, 256)
    ub_ln_rows = tla.allocate((k_half_m + 1) * 256, bf16, tla.AddressSpace.ub, 256)
    ub_ln_y_rows = tla.allocate((k_half_m + 1) * HEAD_DIM, bf16, tla.AddressSpace.ub, 256)
    ub_k_x_rows = tla.allocate((k_half_m + 1) * HEAD_DIM, bf16, tla.AddressSpace.ub, 256)
    ub_k_q_rows = tla.allocate(
        (k_half_m + 1) * HEAD_DIM,
        tla.UInt8,
        tla.AddressSpace.ub,
        256,
    )
    ub_k_scale_rows = tla.allocate(
        (k_half_m + 1) * 64,
        tla.Float32,
        tla.AddressSpace.ub,
        256,
    )
    ub_k_x_ptr = tla.allocate(HEAD_DIM, bf16, tla.AddressSpace.ub, 256)
    ub_k_q_ptr = tla.allocate(HEAD_DIM, tla.UInt8, tla.AddressSpace.ub, 256)
    ub_k_scale_ptr = tla.allocate(1, tla.Float32, tla.AddressSpace.ub, 256)
    ub_ln_row_ptr = tla.allocate(256, bf16, tla.AddressSpace.ub, 256)
    ub_ln_w_ptr = tla.allocate(HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256)
    ub_ln_b_ptr = tla.allocate(HEAD_DIM, tla.Float32, tla.AddressSpace.ub, 256)
    ub_ln_y_ptr = tla.allocate(HEAD_DIM, bf16, tla.AddressSpace.ub, 256)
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
    wide_row_layout = tla.make_layout(
        tla.make_shape(1, 256),
        tla.make_stride(256, 1),
        layoutTag=tla.arch.RowMajor,
    )
    ub_k_x = tla.make_tensor(ub_k_x_ptr, row_layout)
    ub_k_q = tla.make_tensor(ub_k_q_ptr, row_layout)
    ub_k_scale = tla.make_tensor(ub_k_scale_ptr, scalar_layout)
    ub_ln_row = tla.make_tensor(ub_ln_row_ptr, wide_row_layout)
    ub_ln_w = tla.make_tensor(ub_ln_w_ptr, row_layout)
    ub_ln_b = tla.make_tensor(ub_ln_b_ptr, row_layout)
    ub_ln_y = tla.make_tensor(ub_ln_y_ptr, row_layout)
    ub_ln_rows = tla.make_tensor(
        ub_ln_rows,
        tla.make_layout(
            tla.make_shape(k_half_m, 256),
            tla.make_stride(256, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_ln_y_rows = tla.make_tensor(
        ub_ln_y_rows,
        tla.make_layout(
            tla.make_shape(k_half_m, HEAD_DIM),
            tla.make_stride(HEAD_DIM, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_k_x_rows = tla.make_tensor(
        ub_k_x_rows,
        tla.make_layout(
            tla.make_shape(k_half_m, HEAD_DIM),
            tla.make_stride(HEAD_DIM, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_k_q_rows = tla.make_tensor(
        ub_k_q_rows,
        tla.make_layout(
            tla.make_shape(k_half_m, HEAD_DIM),
            tla.make_stride(HEAD_DIM, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    ub_k_scale_rows = tla.make_tensor(
        ub_k_scale_rows,
        tla.make_layout(
            tla.make_shape(k_half_m, 1),
            tla.make_stride(64, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    t_l1a = tla.make_tensor(l1a, tla.make_layout_with_tag((q_m, q_k), dtype_a, tla.arch.zN))
    t_l1sa = tla.make_tensor(
        l1sa,
        tla.make_layout(
            tla.make_shape(q_m * q_sk),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    t_l1sb = tla.make_tensor(
        l1sb,
        tla.make_layout(
            tla.make_shape(q_sk * q_n),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    t_l0c_q = tla.make_tensor(
        l0c,
        tla.make_layout_with_tag((q_m, HEAD_DIM), tla.Float32, tla.arch.L0Clayout),
    )
    q_l1_ready = tla.flag("thp_q_l1", tla.pipes.MTE2, tla.pipes.MTE1, id=7)
    q_mmad_done = tla.flag("thp_q_mmad", tla.pipes.CUBE, tla.pipes.FIX, id=7)
    q_ready0 = tla.cross_flag("thp_q_ready0", mode=2)
    q_ready1 = tla.cross_flag("thp_q_ready1", mode=2)
    q_scale_ready = tla.flag("thp_q_scale", tla.pipes.VECTOR, tla.pipes.MTE3, id=7)
    q_output_slot = tla.mutex(resource="thp_q_output", id=0)
    k_input_slot = tla.mutex(resource="thp_k_input", id=1)
    k_output_slot = tla.mutex(resource="thp_k_output", id=2)
    ln_input0 = tla.mutex(resource="thp_ln_input0", id=3)
    ln_input1 = tla.mutex(resource="thp_ln_input1", id=4)
    norm_ready0 = tla.cross_flag("thp_norm0", mode=4)
    norm_ready1 = tla.cross_flag("thp_norm1", mode=4)
    k_had_ready = tla.cross_flag("thp_k_had", mode=2)
    k_ab_ready0 = tla.flag("thp_k_ab0", tla.pipes.MTE2, tla.pipes.MTE1, id=3)
    k_ab_ready1 = tla.flag("thp_k_ab1", tla.pipes.MTE2, tla.pipes.MTE1, id=4)
    k_l0_ready0 = tla.flag("thp_k_l00", tla.pipes.MTE1, tla.pipes.CUBE, id=3)
    k_l0_ready1 = tla.flag("thp_k_l01", tla.pipes.MTE1, tla.pipes.CUBE, id=4)
    k_l1_free0 = tla.flag("thp_k_l1_free0", tla.pipes.MTE1, tla.pipes.MTE2, id=3)
    k_l1_free1 = tla.flag("thp_k_l1_free1", tla.pipes.MTE1, tla.pipes.MTE2, id=4)
    k_l0_free0 = tla.flag("thp_k_l0_free0", tla.pipes.CUBE, tla.pipes.MTE1, id=3)
    k_l0_free1 = tla.flag("thp_k_l0_free1", tla.pipes.CUBE, tla.pipes.MTE1, id=4)
    l1a_bf16 = tla.recast_ptr(l1a, dtype=bf16)
    l1b_bf16 = tla.recast_ptr(l1b, dtype=bf16)
    l0a_bf16 = tla.recast_ptr(l0a, dtype=bf16)
    l0b_bf16 = tla.recast_ptr(l0b, dtype=bf16)
    t_l1a_k = tla.make_tensor(
        l1a_bf16,
        tla.make_layout_with_tag((k_m, k_k_tile), bf16, tla.arch.zN),
    )
    t_l1b_k = tla.make_tensor(
        l1b_bf16,
        tla.make_layout_with_tag((k_k_tile, k_n), bf16, tla.arch.nZ),
    )
    t_l0a_k = tla.make_tensor(
        l0a_bf16,
        tla.make_layout_with_tag((k_m, k_k_tile), bf16, tla.arch.zN),
    )
    t_l0b_k = tla.make_tensor(
        l0b_bf16,
        tla.make_layout_with_tag((k_k_tile, k_n), bf16, tla.arch.nZ),
    )
    t_l0c_k = tla.make_tensor(
        l0c,
        tla.make_layout_with_tag((k_m, k_n), tla.Float32, tla.arch.L0Clayout),
    )
    t_l1a_k1 = tla.make_tensor(
        l1a_bf16 + k_m * k_k_tile,
        tla.make_layout_with_tag((k_m, k_k_tile), bf16, tla.arch.zN),
    )
    t_l1b_k1 = tla.make_tensor(
        l1b_bf16 + k_k_tile * k_n,
        tla.make_layout_with_tag((k_k_tile, k_n), bf16, tla.arch.nZ),
    )
    t_l0a_k1 = tla.make_tensor(
        l0a_bf16 + k_m * k_k_tile,
        tla.make_layout_with_tag((k_m, k_k_tile), bf16, tla.arch.zN),
    )
    t_l0b_k1 = tla.make_tensor(
        l0b_bf16 + k_k_tile * k_n,
        tla.make_layout_with_tag((k_k_tile, k_n), bf16, tla.arch.nZ),
    )
    with tla.cube():
        if block_idx < q_workers:
            tla.copy(
                tla.tile_view(
                    t_l1a,
                    tla.make_shape(q_rows, q_k),
                    tla.make_coord(0, 0),
                ),
                tla.tile_view(
                    gm_q_c,
                    tla.make_shape(q_rows, q_k),
                    tla.make_coord(0, 0),
                ),
            )
            tla.copy(
                t_l1sa,
                tla.tile_view(
                    gm_q_scale,
                    tla.make_shape(q_m * q_sk),
                    tla.make_coord(0),
                ),
            )
            for q_store_pair in tla.range_constexpr(2):
                q_store_head = block_idx * 2 + q_store_pair
                tla.copy(
                    t_l1sb,
                    tla.tile_view(
                        gm_wq_scale,
                        tla.make_shape(q_sk * q_n),
                        tla.make_coord(q_store_head),
                    ),
                )
                tla.set_flag(q_l1_ready)
                tla.wait_flag(q_l1_ready)
                if q_store_pair == 0:
                    _ipqw_qproj_full_mx_m128(
                        t_l1a.ptr,
                        t_l1sa.ptr,
                        l1b,
                        t_l1sb.ptr,
                        gm_wq_b.ptr,
                        tla.Int32(q_store_head),
                        l0a,
                        l0a + q_m * q_k_tile,
                        l0b,
                        l0b + q_k_tile * q_n,
                        l0c,
                    )
                else:
                    _ipqw_qproj_full_mx_m128_b(
                        t_l1a.ptr,
                        t_l1sa.ptr,
                        l1b,
                        t_l1sb.ptr,
                        gm_wq_b.ptr,
                        tla.Int32(q_store_head),
                        l0a,
                        l0a + q_m * q_k_tile,
                        l0b,
                        l0b + q_k_tile * q_n,
                        l0c,
                    )
                tla.set_flag(q_mmad_done)
                tla.wait_flag(q_mmad_done)
                gm_q_store = tla.make_tensor(
                    gm_q_work.ptr + q_store_head.to(tla.Int64) * tla.Int64(q_m * HEAD_DIM),
                    tla.make_layout_with_tag(
                        (q_m, HEAD_DIM),
                        bf16,
                        tla.arch.RowMajor,
                    ),
                )
                tla.copy(
                    gm_q_store,
                    t_l0c_q,
                    tla.params.CopyL0C2DstParams(unit_flag=0b11),
                )
                tla.pipe_barrier(tla.pipes.FIX)
                tla.pipe_barrier(tla.pipes.ALL)
        if block_idx < q_workers:
            for q_had_pair in tla.range_constexpr(2):
                q_had_head = block_idx * 2 + q_had_pair
                gm_q_had = tla.make_tensor(
                    gm_q_work.ptr + q_had_head.to(tla.Int64) * tla.Int64(q_m * HEAD_DIM),
                    tla.make_layout_with_tag(
                        (q_m, HEAD_DIM),
                        bf16,
                        tla.arch.RowMajor,
                    ),
                )
                had_ub = ub_had if q_had_pair == 0 else ub_had1
                _ipqw_qhad_full(
                    gm_q_had.ptr,
                    gm_had.ptr,
                    l1a_bf16,
                    l1b_bf16,
                    l0a_bf16,
                    l0b_bf16,
                    l0c,
                    had_ub,
                )
                tla.pipe_barrier(tla.pipes.FIX)
                if q_had_pair == 0:
                    tla.cross_core_set_flag(q_ready0, tla.pipes.FIX)
                else:
                    tla.cross_core_set_flag(q_ready1, tla.pipes.FIX)
                tla.pipe_barrier(tla.pipes.ALL)
        if block_idx >= q_workers:
            worker = block_idx - q_workers
            for task_round in tla.range_constexpr(3):
                k_task = worker + task_round * k_workers
                if k_task < k_tasks:
                    row_group_k = k_task // (KW_WIDTH // k_n)
                    n_tile_k = k_task % (KW_WIDTH // k_n)
                    tla.set_flag(k_l1_free0)
                    tla.set_flag(k_l1_free1)
                    tla.set_flag(k_l0_free0)
                    tla.set_flag(k_l0_free1)
                    tla.wait_flag(k_l1_free0)
                    tla.copy(
                        t_l1a_k,
                        tla.tile_view(
                            gm_hidden,
                            tla.make_shape(k_m, k_k_tile),
                            tla.make_coord(row_group_k, 0),
                        ),
                    )
                    tla.copy(
                        t_l1b_k,
                        tla.tile_view(
                            gm_wk_packed,
                            tla.make_shape(k_k_tile, k_n),
                            tla.make_coord(0, n_tile_k),
                        ),
                    )
                    tla.set_flag(k_ab_ready0)
                    tla.wait_flag(k_ab_ready0)
                    tla.wait_flag(k_l0_free0)
                    tla.copy(t_l0a_k, t_l1a_k)
                    tla.copy(t_l0b_k, t_l1b_k)
                    tla.set_flag(k_l1_free0)
                    tla.set_flag(k_l0_ready0)
                    tla.wait_flag(k_l0_ready0)
                    for k_pair in tla.range_constexpr(HIDDEN // (2 * k_k_tile)):
                        even = k_pair * 2
                        odd = even + 1
                        tla.wait_flag(k_l1_free1)
                        tla.copy(
                            t_l1a_k1,
                            tla.tile_view(
                                gm_hidden,
                                tla.make_shape(k_m, k_k_tile),
                                tla.make_coord(row_group_k, odd),
                            ),
                        )
                        tla.copy(
                            t_l1b_k1,
                            tla.tile_view(
                                gm_wk_packed,
                                tla.make_shape(k_k_tile, k_n),
                                tla.make_coord(odd, n_tile_k),
                            ),
                        )
                        tla.set_flag(k_ab_ready1)
                        tla.wait_flag(k_ab_ready1)
                        tla.wait_flag(k_l0_free1)
                        tla.copy(t_l0a_k1, t_l1a_k1)
                        tla.copy(t_l0b_k1, t_l1b_k1)
                        tla.set_flag(k_l1_free1)
                        tla.set_flag(k_l0_ready1)
                        tla.wait_flag(k_l0_ready1)
                        tla.mmad(
                            t_l0c_k,
                            t_l0a_k,
                            t_l0b_k,
                            init_c=(even == 0),
                            unit_flag=0b10,
                        )
                        tla.set_flag(k_l0_free0)
                        if even + 2 < HIDDEN // k_k_tile:
                            nxt = odd + 1
                            tla.wait_flag(k_l1_free0)
                            tla.copy(
                                t_l1a_k,
                                tla.tile_view(
                                    gm_hidden,
                                    tla.make_shape(k_m, k_k_tile),
                                    tla.make_coord(row_group_k, nxt),
                                ),
                            )
                            tla.copy(
                                t_l1b_k,
                                tla.tile_view(
                                    gm_wk_packed,
                                    tla.make_shape(k_k_tile, k_n),
                                    tla.make_coord(nxt, n_tile_k),
                                ),
                            )
                            tla.set_flag(k_ab_ready0)
                            tla.wait_flag(k_ab_ready0)
                            tla.wait_flag(k_l0_free0)
                            tla.copy(t_l0a_k, t_l1a_k)
                            tla.copy(t_l0b_k, t_l1b_k)
                            tla.set_flag(k_l1_free0)
                            tla.set_flag(k_l0_ready0)
                            tla.wait_flag(k_l0_ready0)
                        tla.mmad(
                            t_l0c_k,
                            t_l0a_k1,
                            t_l0b_k1,
                            init_c=False,
                            unit_flag=0b11 if odd == HIDDEN // k_k_tile - 1 else 0b10,
                        )
                        tla.set_flag(k_l0_free1)
                    tla.wait_flag(k_l0_free0)
                    tla.wait_flag(k_l0_free1)
                    tla.copy(
                        tla.tile_view(
                            gm_kw,
                            tla.make_shape(k_m, k_n),
                            tla.make_coord(row_group_k, n_tile_k),
                        ),
                        t_l0c_k,
                        tla.params.CopyL0C2DstParams(unit_flag=0b11),
                    )
                    tla.pipe_barrier(tla.pipes.FIX)
                    tla.wait_flag(k_l1_free0)
                    tla.wait_flag(k_l1_free1)
            tla.pipe_barrier(tla.pipes.ALL)
        tla.sync_all()
        if block_idx >= q_workers + 8 and block_idx < q_workers + 16:
            k_post_block = block_idx - (q_workers + 8)
            tla.cross_core_wait_flag(norm_ready0, tla.pipes.SCALAR, aiv_id=0)
            tla.cross_core_wait_flag(norm_ready1, tla.pipes.SCALAR, aiv_id=1)
            _ipqw_kpost_full(
                gm_k_norm.ptr + k_post_block.to(tla.Int64) * tla.Int64(k_post_m * HEAD_DIM),
                gm_had.ptr,
                l1a_bf16,
                l1b_bf16,
                l0a_bf16,
                l0b_bf16,
                l0c,
            )
            tla.copy(
                tla.tile_view(
                    gm_k_out,
                    tla.make_shape(k_post_m, HEAD_DIM),
                    tla.make_coord(k_post_block, 0),
                ),
                tla.make_tensor(
                    l0c,
                    tla.make_layout_with_tag(
                        (k_post_m, HEAD_DIM),
                        tla.Float32,
                        tla.arch.L0Clayout,
                    ),
                ),
                tla.params.CopyL0C2DstParams(unit_flag=0b11),
            )
            tla.pipe_barrier(tla.pipes.FIX)
            tla.cross_core_set_flag(k_had_ready, tla.pipes.FIX)
            tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        if block_idx < q_workers:
            for q_vec_pair in tla.range_constexpr(2):
                q_vec_head = block_idx * 2 + q_vec_pair
                if q_vec_pair == 0:
                    tla.cross_core_wait_flag(q_ready0, tla.pipes.VECTOR)
                else:
                    tla.cross_core_wait_flag(q_ready1, tla.pipes.VECTOR)
                had_ub = ub_had if q_vec_pair == 0 else ub_had1
                _quantize_q_ub_head_scatter(
                    had_ub,
                    gm_q_fp8,
                    gm_q_out_scale,
                    q_vec_head,
                    vec_idx * q_block_rows,
                    q_rows,
                    ub_q,
                    ub_q_scale,
                    q_output_slot,
                    q_scale_ready,
                    q_block_rows,
                )
                tla.pipe_barrier(tla.pipes.ALL)
        tla.sync_all()
        if block_idx >= q_workers + 8 and block_idx < q_workers + 16:
            k_post_block = block_idx - (q_workers + 8)
            row_start = k_post_block * k_post_m + vec_idx * k_half_m
            if vec_idx == 0:
                ln_input0.lock(pipe=tla.pipes.MTE2)
                tla.copy(ub_ln_w, gm_ln_w)
                tla.copy(ub_ln_b, gm_ln_b)
                ln_input0.unlock(pipe=tla.pipes.MTE2)
            else:
                ln_input1.lock(pipe=tla.pipes.MTE2)
                tla.copy(ub_ln_w, gm_ln_w)
                tla.copy(ub_ln_b, gm_ln_b)
                ln_input1.unlock(pipe=tla.pipes.MTE2)
            ln_slot = ln_input0 if vec_idx == 0 else ln_input1
            if row_start + k_half_m <= q_rows:
                _layer_norm_simd_hoisted_rows8(
                    gm_kw,
                    ub_ln_rows,
                    ub_ln_w,
                    ub_ln_b,
                    ub_ln_y_rows,
                    gm_k_norm,
                    row_start,
                    ln_slot,
                )
                _copy_ln_weight_rows_simt(gm_kw, gm_weights, row_start)
            else:
                for ln_row in tla.range_constexpr(k_half_m):
                    row_ln = row_start + ln_row
                    if row_ln < q_rows:
                        _layer_norm_simd_hoisted_row(
                            gm_kw,
                            ub_ln_row,
                            ub_ln_w,
                            ub_ln_b,
                            ub_ln_y,
                            gm_k_norm,
                            gm_weights,
                            row_ln,
                            ln_slot,
                        )
            tla.data_sync_barrier(tla.params.DsbTarget.GM)
            tla.pipe_barrier(tla.pipes.MTE3)
            if vec_idx == 0:
                tla.cross_core_set_flag(norm_ready0, tla.pipes.MTE3, aiv_id=0)
            else:
                tla.cross_core_set_flag(norm_ready1, tla.pipes.MTE3, aiv_id=1)
            tla.cross_core_wait_flag(k_had_ready, tla.pipes.VECTOR)
            tla.pipe_barrier(tla.pipes.ALL)
            if row_start + k_half_m <= q_rows:
                _quantize_k_cache_rows_paged8(
                    gm_k_out,
                    gm_cache,
                    gm_scale_cache,
                    gm_slots,
                    row_start,
                    ub_k_x_rows,
                    ub_k_q_rows,
                    ub_k_scale_rows,
                    k_input_slot,
                    k_output_slot,
                    cache_page_stride,
                    cache_scale_page_stride,
                )
            else:
                for quant_row in tla.range(0, k_half_m, 1):
                    row = row_start + quant_row
                    if row < q_rows:
                        _quantize_k_cache_row_paged(
                            gm_k_out,
                            gm_cache,
                            gm_scale_cache,
                            gm_slots,
                            row,
                            ub_k_x,
                            ub_k_q,
                            ub_k_scale,
                            k_input_slot,
                            k_output_slot,
                            cache_page_stride,
                            cache_scale_page_stride,
                        )
        tla.pipe_barrier(tla.pipes.ALL)
def _pack_t96_scale_a_zz(scale: torch.Tensor) -> torch.Tensor:
    key = (
        scale.device,
        scale.data_ptr(),
        tuple(scale.shape),
        scale._version,
    )
    entry = _SCALE_A_T96_ZZ_CACHE.get(key)
    if entry is not None and entry[0]() is scale:
        return entry[1]
    value = scale.view(96, 24, 2).view(6, 16, 24, 2).permute(0, 2, 1, 3).contiguous().reshape(-1)
    _SCALE_A_T96_ZZ_CACHE[key] = (weakref.ref(scale), value)
    return value
def _pack_t120_scale_a_zz(scale: torch.Tensor) -> torch.Tensor:
    key = (
        scale.device,
        scale.data_ptr(),
        tuple(scale.shape),
        scale._version,
    )
    entry = _SCALE_A_T120_ZZ_CACHE.get(key)
    if entry is not None and entry[0]() is scale:
        return entry[1]
    padded = torch.full(
        (128, 24, 2),
        127,
        dtype=torch.uint8,
        device=scale.device,
    )
    padded[:120].copy_(scale)
    value = padded.view(8, 16, 24, 2).permute(0, 2, 1, 3).contiguous().reshape(-1)
    _SCALE_A_T120_ZZ_CACHE[key] = (weakref.ref(scale), value)
    return value
def _pack_t96_scale_b_nn(scale: torch.Tensor) -> torch.Tensor:
    key = (
        scale.device,
        scale.data_ptr(),
        tuple(scale.shape),
        scale._version,
    )
    entry = _SCALE_B_T96_NN_CACHE.get(key)
    if entry is not None and entry[0]() is scale:
        return entry[1]
    value = (
        scale.view(24, NUM_HEADS, HEAD_DIM, 2)
        .permute(1, 0, 3, 2)
        .reshape(NUM_HEADS, Q_LORA // MX_GROUP, HEAD_DIM)
        .view(NUM_HEADS, 24, 2, 8, 16)
        .permute(0, 3, 1, 4, 2)
        .contiguous()
        .reshape(NUM_HEADS, -1)
    )
    _SCALE_B_T96_NN_CACHE[key] = (weakref.ref(scale), value)
    return value
def _run_persistent_master(
    t,
    hidden,
    wk_w,
    q_c,
    q_c_scale,
    wq_b,
    wq_b_scale,
    ln_w,
    ln_b,
    had,
    k_cache,
    k_scale_cache,
    slots,
    device_index,
):
    device = hidden.device
    storage_rows = 128 if t == 120 else t
    cache_page_stride, cache_scale_page_stride = _cache_page_strides(k_cache, k_scale_cache)
    cache_page_stride_t = tla.Int64(cache_page_stride)
    cache_scale_page_stride_t = tla.Int64(cache_scale_page_stride)
    q_work = (
        torch.empty((NUM_HEADS, 128, HEAD_DIM), dtype=torch.bfloat16, device=device)
        if t == 120
        else torch.empty((t * NUM_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
    )
    kw = torch.empty((storage_rows, KW_WIDTH), dtype=torch.bfloat16, device=device)
    k_norm = torch.empty((storage_rows, HEAD_DIM), dtype=torch.bfloat16, device=device)
    weights = torch.empty((storage_rows, 32), dtype=torch.bfloat16, device=device)
    q_fp8 = torch.empty((t * NUM_HEADS, HEAD_DIM), dtype=torch.uint8, device=device)
    q_scale = torch.empty((t * NUM_HEADS, 1), dtype=torch.float32, device=device)
    k_out = torch.empty((storage_rows, HEAD_DIM), dtype=torch.bfloat16, device=device)
    qc_t = _bind_static(q_c, tla.arch.RowMajor, (t, Q_LORA), tla.Float8E4M3FN)
    wq_t = _bind_static(
        wq_b,
        tla.arch.ColumnMajor,
        (Q_LORA, NUM_HEADS * HEAD_DIM),
        tla.Float8E4M3FN,
    )
    qs_t = _bind_static(
        (_pack_t120_scale_a_zz if t == 120 else _pack_t96_scale_a_zz)(q_c_scale),
        tla.arch.VectorLayout,
    )
    ws_t = _bind_static(_pack_t96_scale_b_nn(wq_b_scale).reshape(-1), tla.arch.VectorLayout)
    hidden_t = _bind_static(hidden, tla.arch.RowMajor, (t, HIDDEN))
    wkw_t = _bind_static(
        _packed_k_weight_nz(wk_w),
        tla.arch.RowMajor,
        (HIDDEN, KW_WIDTH),
    )
    had_t = _bind_static(had, tla.arch.RowMajor, (HEAD_DIM, HEAD_DIM))
    lnw_t = _bind_static(ln_w, tla.arch.RowMajor, (1, HEAD_DIM))
    lnb_t = _bind_static(ln_b, tla.arch.RowMajor, (1, HEAD_DIM))
    qw_t = _bind_static(
        q_work.reshape(-1) if t == 120 else q_work.view(t, NUM_HEADS * HEAD_DIM),
        tla.arch.RowMajor,
        (NUM_HEADS * 128 * HEAD_DIM,) if t == 120 else (t, NUM_HEADS * HEAD_DIM),
    )
    kw_t = _bind_static(kw, tla.arch.RowMajor, (storage_rows, KW_WIDTH))
    kn_t = _bind_static(k_norm, tla.arch.RowMajor, (storage_rows, HEAD_DIM))
    weights_t = _bind_static(weights, tla.arch.RowMajor, (storage_rows, 32))
    q_t = _bind_static(q_fp8, tla.arch.RowMajor, (t * NUM_HEADS, HEAD_DIM))
    qsout_t = _bind_static(q_scale, tla.arch.RowMajor, (t * NUM_HEADS, 1))
    ko_t = _bind_static(k_out, tla.arch.RowMajor, (storage_rows, HEAD_DIM))
    cache_t = _bind_cache_storage(k_cache)
    cache_scale_t = _bind_cache_storage(k_scale_cache)
    slots_t = _bind_static(slots, tla.arch.RowMajor, (t, 1))
    args = (
        qc_t,
        wq_t,
        qs_t,
        ws_t,
        hidden_t,
        wkw_t,
        had_t,
        lnw_t,
        lnb_t,
        qw_t,
        kw_t,
        kn_t,
        weights_t,
        q_t,
        qsout_t,
        ko_t,
        cache_t,
        cache_scale_t,
        slots_t,
        cache_page_stride_t,
        cache_scale_page_stride_t,
    )
    artifact = _artifact(
        ("t96_persistent_projection_post" if t == 96 else "t120_head_major_projection_post", device_index),
        lambda: tla.compile(
            t96_persistent_projection_post_kernel if t == 96 else t120_head_major_pipeline_kernel,
            *args,
            *((96, 96, 96) if t == 96 else ()),
            options="--npu-arch 3510",
        ),
    )
    _launch(artifact, args, 32, device)
    torch.npu.synchronize()
    if t == 96:
        return q_fp8, q_scale.reshape(t * NUM_HEADS), k_out, weights
    return q_fp8, q_scale.reshape(t * NUM_HEADS), k_out[:t], weights[:t]
def _run_t96_persistent_master(*args, **kwargs):
    return _run_persistent_master(96, *args, **kwargs)
def _run_t120_persistent_master(*args, **kwargs):
    return _run_persistent_master(120, *args, **kwargs)
