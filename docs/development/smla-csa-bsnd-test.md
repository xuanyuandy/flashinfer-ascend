# Ascend950 SMLA CSA BSND single-operator test

Use a Linux Ascend950 environment with a configured CANN toolkit, matching
PyTorch and TorchNPU, NumPy, and `ascend-catlass-dsl==2.2.1`. Activate the
environment and source its CANN `set_env.sh` before running the test.
Building the wheels also requires `setuptools>=61` and `wheel`.

## Build and install

From the FlashInfer repository root, build the source-only FlashInfer wheel
and the single-operator wheel from the same checkout.

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" FLASHINFER_AOT_ALL=0 \
  python -m pip wheel --no-deps --no-build-isolation --wheel-dir dist .
python tools/build_smla_csa_wheel.py --output-dir dist
python -m pip install --force-reinstall --no-deps \
  dist/flashinfer-0.1.0.dev0-py3-none-any.whl \
  dist/flashinfer_smla_csa-0.1.0.dev1-py3-none-any.whl
```

Install the CATLASS DSL runtime from your configured package source if it is
missing. The single-operator wheel uses the FlashInfer runtime from the
matching wheel. The first invocation compiles the kernel on the target NPU.

## Run the BSND test

Run the installed-wheel test from outside the repository root. Use the NPU
index visible to the current Python process. Set `--device 0` when exposing a
single physical card through `ASCEND_RT_VISIBLE_DEVICES`.

```bash
cd /path/outside/the/checkout
python /path/to/flashinfer-ascend/tools/test_smla_csa_bsnd.py --device 0 --batch 1 --sinks --lse
python /path/to/flashinfer-ascend/tools/test_smla_csa_bsnd.py --device 0 --batch 8 --trials 12
```

| Input | Shape | Dtype |
| --- | --- | --- |
| Query | `[B, 16384, 64, 512]` | BF16 |
| ORI KV and CMP KV | `[B, 16384, 1, 512]` each | BF16 |
| Query RoPE | `[B, 16384, 64, 64]` | BF16 |
| ORI and CMP KV RoPE | `[B, 16384, 1, 64]` each | BF16 |
| CMP sparse indices | `[B, 16384, 1, 2048]` | INT32 |
| CMP TopK lengths | `[B, 16384, 1]` | INT32 |
| Optional sinks | `[64]` | FP32 |

The test passes BSND operands in contiguous ND storage with per-query CMP
lengths and shuffled, non-repeating causal indices. It checks the output
shape and dtype and compares sampled rows against a CPU FP32 reference.
With `--lse`, it also checks the FP32 LSE of shape `[B, 1, 16384, 64]`.
Otherwise it checks for an empty FP32 LSE tensor.

A passing run prints JSON with the loaded module path, sampled row count,
and maximum absolute output error. With `--trials`, it also reports end-to-end
P50 and per-call times in milliseconds. Timing starts after the precision
check and warm-up, and includes synchronization. Use an idle NPU for timing.
