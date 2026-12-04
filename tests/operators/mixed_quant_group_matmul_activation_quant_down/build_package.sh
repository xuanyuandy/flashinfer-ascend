#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    echo "Usage: $0 OPS_TRANSFORMER_CHECKOUT OUTPUT_DIRECTORY" >&2
    exit 2
fi
: "${ASCEND_HOME_PATH:?source the CANN set_env.sh before building}"
test_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
name="$(basename "$test_dir")"
op_dir="$(cd "$test_dir/../../.." && pwd)/csrc/kernels/gemm/$name"
checkout="$(cd "$1" && pwd)"
mkdir -p "$2"
output="$(cd "$2" && pwd)"
build_tree="$(mktemp -d)"
trap 'rm -rf -- "$build_tree"' EXIT
git clone --quiet --local "$checkout" "$build_tree/ops"
destination="$build_tree/ops/experimental/gmm/$name"
mkdir "$destination"
cp -R "$op_dir"/{CMakeLists.txt,op_api,op_host,op_kernel} "$destination/"
(
    cd "$build_tree/ops"
    bash build.sh --pkg --experimental --soc=ascend950 --ops="$name" -j"${JOBS:-16}"
)
cp "$build_tree"/ops/build_out/*.run "$output/"
