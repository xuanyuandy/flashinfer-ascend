/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: CANN-Open-Software-License-2.0
 *
 * flashinfer op_package codegen does not add CANN include/op_common to the
 * host preprocessor path; forward to the canonical CANN log header.
 */
#pragma once
#include "op_common/log/log.h"