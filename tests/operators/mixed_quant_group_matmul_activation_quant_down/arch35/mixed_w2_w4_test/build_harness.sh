#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
vendor_dir="${1:?pass the installed vendor directory}"
toolkit_dir="${2:-${ASCEND_HOME_PATH:?source the CANN environment first}}"
binary="${3:-${script_dir}/../test_mixed_w2_w4_dynamic}"

header="${vendor_dir}/op_api/include/aclnnop/aclnn_mixed_quant_group_matmul_activation_quant_down.h"
if [[ ! -f "$header" ]]; then
    printf 'Cannot find operator header: %s\n' "$header" >&2
    exit 2
fi
if [[ ! -f "${toolkit_dir}/include/acl/acl.h" ]]; then
    printf 'Cannot find CANN acl/acl.h under: %s\n' "$toolkit_dir" >&2
    exit 2
fi

g++ -std=c++17 -O2 -Wall -Wextra \
    "${script_dir}/test_mixed_w2_w4_dynamic.cpp" -o "$binary" \
    -I"${vendor_dir}/op_api/include/aclnnop" \
    -I"${toolkit_dir}/include" \
    -I"${toolkit_dir}/include/aclnnop" \
    -L"${vendor_dir}/op_api/lib" -lcust_opapi \
    -Wl,-rpath,"${vendor_dir}/op_api/lib" \
    -L"${toolkit_dir}/lib64" -lascendcl -lnnopbase -lpthread \
    -Wl,-rpath,"${toolkit_dir}/lib64"

printf 'Built: %s\n' "$binary"
