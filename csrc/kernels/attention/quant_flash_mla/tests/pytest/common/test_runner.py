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
"""四阶段执行器 gen -> cpu -> npu -> compare，含精度判据与 L4 诊断指标。

合并自 result_compare_method + reference_metrics + test_runner。
"""
import json
import logging
import os

import numpy as np
import pytest
import torch

try:  # 包内导入（pytest 目录在 sys.path）；兼容 common 目录被直接加入 sys.path 的情形
    from . import qfmla_golden as golden
except ImportError:  # pragma: no cover
    import qfmla_golden as golden

# prolog C4 golden 与 A16C4 golden 已合并到同一模块
prolog = golden

logger = logging.getLogger(__name__)

# ====================================================================================================
# common/C4A16-result_compare_method.py
# ====================================================================================================
# 双指标比对（移植 QFMLA result_compare_method.py，复制改造不修改原件）。
# 
# 门限（测试方案 §6.1）：
#   attn_out BF16: isclose rtol=2^-7 / atol=1e-4，达标率 ≥99.5%，max EB < 10；
#   softmax_lse FP32: rtol=0.005 / atol=2.5e-5，达标率 ≥99.5%，max EB < 2000。
#   EB = |a-b| / (max(|a|,|b|, 2^-14/0.005) + 1e-10)
# 
# 附加硬校验：shape/dtype、有限性（与 golden 有限位置一致）、LSE +inf 位置逐一相等、
# TND padding 行 O=0 / LSE=+inf。
# -*- coding: utf-8 -*-



_EPS = 1e-10
_BF16_RTOL = 0.0078125   # 2^-7
_BF16_ATOL = 1e-4
_FP32_RTOL = 0.005
_FP32_ATOL = 2.5e-5
_PCT_THD = 99.5
_EB_BF16 = 10.0
_EB_FP32 = 2000.0


def check_result(expect, actual):
    """返回 (status, fulfill_percent, max_eb)。dtype 决定容差与 EB 上限。"""
    real = actual.detach().cpu().reshape(-1)
    ref = expect.detach().cpu().reshape(-1)
    if real.numel() != ref.numel():
        logger.error("[Compare] 元素数不一致: npu=%d golden=%d", real.numel(), ref.numel())
        return "Failed", 0.0, float("inf")
    if real.numel() == 0:
        return "Pass", 100.0, 0.0
    if actual.dtype == torch.bfloat16:
        rtol, atol, eb_max = _BF16_RTOL, _BF16_ATOL, _EB_BF16
    else:
        rtol, atol, eb_max = _FP32_RTOL, _FP32_ATOL, _EB_FP32
    real_f, ref_f = real.float(), ref.float()
    close = torch.isclose(real_f, ref_f, rtol=rtol, atol=atol, equal_nan=True)
    err_idx = torch.nonzero(~close, as_tuple=False).flatten()
    diff_abs = (ref_f - real_f).abs()
    denom = torch.maximum(real_f.abs(), ref_f.abs()).clamp_min((1.0 / (1 << 14)) / 0.005) + _EPS
    err_diff = (diff_abs / denom)[err_idx]
    err_diff = torch.where(torch.isnan(err_diff) | torch.isinf(err_diff),
                           torch.tensor(float("inf")), err_diff)
    pct = 100.0 * (real.numel() - err_idx.numel()) / real.numel()
    max_eb = float(err_diff.max()) if err_diff.numel() else 0.0
    status = "Pass" if pct >= _PCT_THD and max_eb < eb_max else "Failed"
    logger.info("[Compare] dtype=%s n=%d bad=%d pass=%.6f%% max_EB=%g (thd<%g) -> %s",
                actual.dtype, real.numel(), err_idx.numel(), pct, max_eb, eb_max, status)
    if status == "Failed":
        for i in err_idx[:10].tolist():
            logger.info("  err[%d]: golden=%.7g npu=%.7g absdiff=%.7g",
                        i, float(ref_f[i]), float(real_f[i]), float(diff_abs[i]))
    return status, pct, max_eb


def hard_check_outputs(npu_out, npu_lse, golden_out, golden_lse, p):
    """附加硬校验，返回失败原因列表（空列表=通过）。"""
    errs = []
    T, N = int(npu_out.shape[0]), int(npu_out.shape[1])
    if tuple(npu_out.shape) != (T, N, 512) or npu_out.dtype != torch.bfloat16:
        errs.append(f"attn_out shape/dtype 违约: {tuple(npu_out.shape)} {npu_out.dtype}")
    if tuple(golden_out.shape) != tuple(npu_out.shape):
        errs.append(f"attn_out shape 与 golden 不一致: {tuple(golden_out.shape)}")
    # 有限性：golden 有限位置 npu 必须有限；NaN 位置必须与 golden 一致（NaN 块注入用例）
    g_fin = torch.isfinite(golden_out.float())
    if not torch.isfinite(npu_out.float())[g_fin].all():
        errs.append("attn_out 在 golden 有限位置出现 NaN/Inf")
    if not torch.equal(torch.isnan(npu_out.float()), torch.isnan(golden_out.float())):
        errs.append("attn_out NaN 位置与 golden 不一致")
    if npu_lse is not None and bool(p.get("return_softmax_lse", True)):
        if tuple(npu_lse.shape) != (N, T) or npu_lse.dtype != torch.float32:
            errs.append(f"lse shape/dtype 违约: {tuple(npu_lse.shape)} {npu_lse.dtype}")
        else:
            if torch.isnan(npu_lse).any():
                errs.append("lse 含 NaN")
            if (npu_lse == float("-inf")).any():
                errs.append("lse 含 -inf")
            # +inf（空行/全掩码行）位置与 golden 逐一相等
            if not torch.equal(torch.isposinf(npu_lse), torch.isposinf(golden_lse)):
                errs.append("lse +inf 位置与 golden 不一致")
    # TND padding 行：O=0 / LSE=+inf
    store = [int(s) for s in p.get("q_store_lens", p["seqused_q"])]
    valid = [int(s) for s in p["seqused_q"]]
    cu = np.concatenate([[0], np.cumsum(store)]).astype(np.int64)
    for b, (st, va) in enumerate(zip(store, valid)):
        if st > va:
            pad = slice(int(cu[b]) + va, int(cu[b]) + st)
            if npu_out[pad].float().abs().sum() != 0:
                errs.append(f"batch{b} padding 行 attn_out 非 0")
            if npu_lse is not None and not torch.isposinf(npu_lse[:, pad]).all():
                errs.append(f"batch{b} padding 行 lse 非 +inf")
    return errs


def bitexact_equal(a, b):
    """L1 逐 bit 比对（numpy uint8）。"""
    return np.array_equal(np.asarray(a), np.asarray(b))


# ====================================================================================================
# common/C4A16-reference_metrics.py
# ====================================================================================================
# L4 诊断指标（移植 QFA qfa_mxfp4_test/common/reference_metrics.py，仅报告不放行）。
# 
# cosine / relative_L2 / RMSE / max_abs / mean_abs；fp64 参考与 BF16 基线共用。
# -*- coding: utf-8 -*-



def tensor_gap(actual, reference):
    """actual vs reference 的 fp64 差异统计；+inf（空行）位置必须一致。"""
    a, b = actual.double(), reference.double()
    if a.shape != b.shape or not torch.equal(torch.isposinf(a), torch.isposinf(b)):
        raise AssertionError("FP64 输出 shape 或空行(+inf)位置不一致")
    finite = torch.isfinite(b)
    if not torch.isfinite(a[finite]).all():
        raise AssertionError("参考有限位置出现非有限结果")
    a, b = a[finite].reshape(-1), b[finite].reshape(-1)
    if not a.numel():
        return dict(elements=0, max_abs=0.0, mean_abs=0.0, rmse=0.0, relative_l2=0.0, cosine=1.0)
    diff = a - b
    norm_a = torch.linalg.vector_norm(a)
    norm_b = torch.linalg.vector_norm(b)
    cosine = float(torch.dot(a, b) / (norm_a * norm_b)) if norm_a > 0 and norm_b > 0 else float(norm_a == norm_b)
    return dict(
        elements=int(a.numel()),
        max_abs=float(diff.abs().max()),
        mean_abs=float(diff.abs().mean()),
        rmse=float(diff.square().mean().sqrt()),
        relative_l2=float(torch.linalg.vector_norm(diff) / norm_b.clamp_min(1e-30)),
        cosine=cosine,
    )


def reference_gap(actual, reference):
    """actual/reference 均为 (attn_out, lse) 二元组。"""
    return dict(attention=tensor_gap(actual[0], reference[0]), lse=tensor_gap(actual[1], reference[1]))


def write_report(path, report):
    """诊断/比对报告落盘 JSON（tests/reports/，git ignore）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=float)


# ====================================================================================================
# common/C4A16-test_runner.py
# ====================================================================================================
# 四阶段执行器 gen → cpu → npu → compare（移植 QFMLA test_runner.py 结构）。
# 
# 产物 .pt 缓存 + comparison JSON，支持 --golden-mode 分阶段复跑。
# gen/cpu/compare 阶段不依赖 NPU（cpu 阶段 metadata 不可用时自动降级 global 并告警）。
# -*- coding: utf-8 -*-




_TESTS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_CACHE_ROOT = os.path.join(_TESTS_ROOT, "reports", "cache")


def _case_dir(case_name, cache_dir):
    d = os.path.join(cache_dir or DEFAULT_CACHE_ROOT, case_name)
    os.makedirs(d, exist_ok=True)
    return d


def _save(obj, path):
    torch.save(obj, path)


def _load(path):
    return torch.load(path, weights_only=False)


def execute_test(p, mode, cache_dir=None, device_id=0):
    """FIA 单用例四阶段。返回 (atten_result, lse_result, hard_errors)。

    mode 为 {"gen","cpu","npu","compare"} 子集；不含 compare 时返回 (None, None, [])。
    """
    p = dict(p)
    p["device_id"] = int(device_id)
    cdir = _case_dir(p["name"], cache_dir)
    f_in, f_cpu, f_npu = (os.path.join(cdir, n) for n in ("input.pt", "cpu.pt", "npu.pt"))

    # ---- gen ----
    if "gen" in mode:
        data = golden.generate_data(p)
        _save(data, f_in)
    else:
        data = _load(f_in)
    if mode == {"gen"}:
        return None, None, []

    # ---- cpu ----
    if "cpu" in mode:
        section_info = golden.get_section_info(p)  # NPU 不可用 → None → global 降级
        cpu_out, cpu_lse = golden.a16c4_golden(data, p, section_info)
        _save({"out": cpu_out, "lse": cpu_lse, "sectioned": section_info is not None}, f_cpu)
    else:
        cpu = _load(f_cpu)
        cpu_out, cpu_lse = cpu["out"], cpu["lse"]
    if not (mode & {"npu", "compare"}):
        return None, None, []

    # ---- npu ----
    if "npu" in mode:
        npu_out, npu_lse = golden.call_npu(data, p, device_id)
        _save({"out": npu_out, "lse": npu_lse}, f_npu)
    else:
        npu = _load(f_npu)
        npu_out, npu_lse = npu["out"], npu["lse"]
    if "compare" not in mode:
        return None, None, []

    # ---- compare ----
    hard_errors = hard_check_outputs(npu_out, npu_lse, cpu_out, cpu_lse, p)
    for e in hard_errors:
        logger.error("[HardCheck] %s", e)
    atten_result = check_result(cpu_out, npu_out)
    lse_result = None
    if bool(p.get("return_softmax_lse", True)):
        lse_result = check_result(cpu_lse, npu_lse)

    report = {
        "name": p["name"], "params": {k: v for k, v in p.items() if k != "name"},
        "hard_errors": hard_errors,
        "attn": dict(zip(("status", "percent", "max_eb"), atten_result)),
        "lse": dict(zip(("status", "percent", "max_eb"), lse_result)) if lse_result else None,
    }
    # L4 诊断（策略 B）：vs fp64 参考 / vs 量化前 BF16 基线，仅报告不放行
    if p.get("strategy") == "B" and "ckv_bf16" in data:
        try:
            fp64 = golden.fp64_reference(data, p)
            report["diag_fp64"] = reference_gap(
                (npu_out.float(), npu_lse), fp64)
            base = golden.bf16_baseline(data, p)
            report["diag_bf16_baseline"] = reference_gap(
                (npu_out.float(), npu_lse), (base[0].float(), base[1]))
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("[Diag] L4 诊断失败(%s)，不影响门限判定", exc)
    write_report(os.path.join(cdir, "comparison.json"), report)
    return atten_result, lse_result, hard_errors


def check_results(atten_result, lse_result, hard_errors):
    """pytest 断言入口。"""
    if atten_result is None:
        return
    if hard_errors:
        pytest.fail(f"硬校验失败: {hard_errors}")
    if atten_result[0] != "Pass":
        pytest.fail(f"attn_out 比对失败: pct={atten_result[1]:.6f}% max_EB={atten_result[2]}")
    if lse_result is not None and lse_result[0] != "Pass":
        pytest.fail(f"lse 比对失败: pct={lse_result[1]:.6f}% max_EB={lse_result[2]}")


def execute_prolog_test(p, mode, cache_dir=None, device_id=0):
    """L1 prolog 四阶段。注入档 NPU 逐 bit 由 UT/tikicpulib 承担（torch 接口无法绕过
    RmsNorm），pytest 侧注入档只跑 gen/cpu；全链路档跑 npu+宽松比对。"""
    cdir = _case_dir(p["name"], cache_dir)
    f_in, f_cpu, f_npu = (os.path.join(cdir, n) for n in ("input.pt", "cpu.pt", "npu.pt"))
    if "gen" in mode:
        data = prolog.generate_prolog_data(p)
        _save(data, f_in)
    else:
        data = _load(f_in)
    if mode == {"gen"}:
        return None
    if "cpu" in mode:
        cache, rows = prolog.prolog_quant_golden(data)
        _save({"cache": torch.from_numpy(cache), "rows": torch.from_numpy(rows)}, f_cpu)
    elif os.path.exists(f_cpu):
        cpu = _load(f_cpu)
        cache = cpu["cache"].numpy()
    else:
        cache, rows = prolog.prolog_quant_golden(data)
    if not (mode & {"npu", "compare"}):
        return None
    stage = p.get("stage", "inject")
    if stage == "inject":
        # 注入档：校验 scatter 位置逐字节正确 + 未写槽位保持毒化（设备逐 bit 走 UT）
        import numpy as np
        rows = _load(f_cpu)["rows"].numpy() if "cpu" not in mode else rows
        slots = data["cache_index"].numpy()
        flat = cache.reshape(-1, rows.shape[-1])
        ok_rows = np.array_equal(flat[slots], rows)
        mask = np.ones(flat.shape[0], dtype=bool)
        mask[slots] = False
        ok_poison = bool((flat[mask] == 0xFF).all())
        return {"stage": "inject", "pass": ok_rows and ok_poison,
                "note": "设备逐bit见 tests/ut（tikicpulib）"}
    if "npu" in mode:
        dev_cache, golden_cache = prolog.call_prolog_npu(data, p, device_id)
        _save({"dev": torch.from_numpy(dev_cache), "golden": torch.from_numpy(golden_cache)}, f_npu)
    else:
        npu = _load(f_npu)
        dev_cache, golden_cache = npu["dev"].numpy(), npu["golden"].numpy()
    if "compare" not in mode:
        return None
    slots = data["cache_index"].numpy()
    loose = prolog.compare_loose(dev_cache, golden_cache, slots)
    exact = prolog.compare_bitexact(dev_cache, golden_cache, written_slots=slots)
    report = {"name": p["name"], "stage": "fullchain", "loose": loose, "bitexact": exact}
    write_report(os.path.join(cdir, "comparison.json"), report)
    return report
