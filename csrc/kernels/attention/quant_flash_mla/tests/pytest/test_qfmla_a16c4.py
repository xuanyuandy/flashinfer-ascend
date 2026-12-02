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

"""L2/L3/L5 入口：quant_flash_mla A16C4（quant_mode=2）kernel vs golden。"""

import pytest

from common import qfmla_golden as golden
from common import test_runner
import qfmla_paramset_a16c4 as paramset

CASES = paramset.CASES_A16C4
CASE_IDS = [case["name"] for case in CASES]


@pytest.mark.func_rdv
@pytest.mark.parametrize("params", CASES, ids=CASE_IDS)
def test_qfmla_a16c4(params, golden_mode, cache_dir, device_id):
    if "npu" in golden_mode and not golden.npu_available():
        pytest.skip("NPU/torch_npu 不可用，跳过 NPU 阶段（gen/cpu/compare 可离线运行）")
    atten_result, lse_result, hard_errors = test_runner.execute_test(
        params, golden_mode, cache_dir, device_id
    )
    test_runner.check_results(atten_result, lse_result, hard_errors)