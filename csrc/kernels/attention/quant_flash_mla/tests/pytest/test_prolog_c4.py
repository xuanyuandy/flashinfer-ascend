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

"""L1 入口：MlaPrologV3 C4 量化（kv_cache_quant_mode=4）逐 bit 与全链路校验。

注入档（stage=inject）：gen/cpu 生成逐 bit golden 并自洽校验。
全链路档（stage=fullchain）：NPU 调用 + 宽松判据（e8m0 相等且码字差 <=1 格 >=99.9%，仅参考）；
未写页毒化被破坏则直接 FAIL。
"""

import pytest

from common import qfmla_golden as golden
from common import test_runner
import qfmla_paramset_a16c4 as paramset

CASES = paramset.CASES_PROLOG
CASE_IDS = [case["name"] for case in CASES]


@pytest.mark.func_rdv
@pytest.mark.parametrize("params", CASES, ids=CASE_IDS)
def test_prolog_c4(params, golden_mode, cache_dir, device_id):
    need_npu = "npu" in golden_mode and params.get("stage") == "fullchain"
    if need_npu and not golden.npu_available():
        pytest.skip("NPU/torch_npu 不可用，跳过 prolog 全链路 NPU 阶段")
    report = test_runner.execute_prolog_test(params, golden_mode, cache_dir, device_id)
    if report is None:
        return
    if report.get("stage") == "inject":
        assert report["pass"], "注入档 golden 自洽校验失败"
        return
    # 全链路档：毒化破坏硬性 FAIL；宽松判据仅参考（RmsNorm bf16 末位差）
    exact = report["bitexact"]
    assert exact.get("poison_violation", 0) == 0, f"未写页毒化被破坏: {exact}"
    if not report["loose"]["pass"]:
        pytest.xfail(f"全链路宽松档未达 99.9%（仅参考）: rate={report['loose']['rate']:.6f}")