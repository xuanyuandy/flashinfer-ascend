# Kimi W13 GroupedMatmulSituQuant (CATLASS DSL)

本目录提供 Ascend 950DT 上 Kimi W13 分组矩阵乘（W4A8 MXFP4）、SiTU/SwiGLU 激活与 MXFP8 量化的 CATLASS DSL 融合算子实现、统一 PyTorch 调度接口、vLLM-Ascend 接入补丁，以及 14 / 28 专家与 `GMM + fast_situ_mx_quant` 拼接路径的完整同卡实测与 Roofline 分析。验证环境使用 `ascend-catlass 2.3.0`。

## 目录结构

```text
examples/kimi_w13_situ/
├── README.md                                      # 算子规格、接入指南、验证与性能总览
├── kernels/                                       # CATLASS DSL 核心算子实现
│   ├── kimi_catlass_situ_adapter.py               # 统一 Torch 接口注册与 Decode/Prefill 选路适配层
│   ├── kimi_catlass_situ_decode.py                # Decode 入口、静态权重重排、统一调度表及 E=28 / 小 M 内核
│   ├── kimi_catlass_situ_decode_e14.py            # E=14 32 核 10.5 瓦片精准均衡专用内核（M=14–1344）
│   └── kimi_catlass_situ_prefill.py               # Prefill 大 M 内核（M > 96×E，BF16/FP32 分段与动态尾行裁剪）
├── integration/                                   # 推理框架接入补丁
│   └── vllm-ascend.patch                          # vLLM-Ascend W4A8 MXFP4 接入补丁
├── tests/                                         # 回归与对拍测试
│   └── test_torch_dispatch.py                     # 统一 Torch/Meta 接口与非均匀路由对拍测试
└── benchmarks/                                    # Ascend 950DT 108 点同卡实测数据与图表
    ├── performance_e14_e28_fusion_vs_unfused.png  # 14 / 28 专家融合 vs (GMM + fast_situ) 耗时拆解对比图
    ├── performance_e14_e28_m1_4096.png            # 14 / 28 专家全范围（M=1–4096）耗时、MBU 与 MFU 曲线
    ├── performance_e14_e28_decode_m1_1344.png     # 14 / 28 专家 Decode 区间（M=1–1344）放大曲线
    ├── performance_e14_e28_roofline.png           # 14 / 28 专家 Roofline 及按 AI 对齐的利用率曲线
    ├── performance_e14_e28.csv                    # 108 点完整明细（含 CATLASS、GMM、fast_situ、加速比）
    └── performance_summary.md                     # 测试口径、14/28 专家拆解对照表与 Roofline 硬件分析
```

## 输入与输出规格

支持 `E = 14` 与 `E = 28` 专家，`M` 为全部专家合计 token 数（`E=14` 支持 `1–4096`，`E=28` 支持 `1–4192`，允许零 token 专家）：

| 张量 | 形状 | 数据类型 |
| --- | --- | --- |
| 输入激活 `x` / `x_scale` | `[M, 3584]` / `[M, 56, 2]` | `FLOAT8_E4M3FN` / `FLOAT8_E8M0` |
| 权重 `w`（打包 FP4）/ `w_scale` | `[E, 6144, 1792]` / `[E, 6144, 56, 2]` | `FLOAT4_E2M1` / `FLOAT8_E8M0` |
| 路由 `group_list` | `[E]`（`group_list_type=1` 计数，`0` 累积） | `INT64` |
| 输出激活 `y` / `y_scale` | `[M, 3072]` / `[M, 48, 2]` | `FLOAT8_E4M3FN` / `FLOAT8_E8M0` |

## 核心实现与调度策略

统一入口 `torch.ops._C_ascend.grouped_matmul_situ_quant_catlass` 在内部按 `(E, M)` 自动分派，对调用方与 ACL Graph 完全透明：

- **Decode / Prefill 边界**：`M ≤ 96 × E` 走 Decode 路径（片上 FP4→FP8 权重解压）；`M > 96 × E` 走 Prefill 路径（静态预解包面板 + BF16/FP32 分段与尾行裁剪）。
- **14 专家 32 核精准负载均衡（`kernels/kimi_catlass_situ_decode_e14.py`）**：
  - 将 14 专家的 336 个 N256 瓦片按 **每核 `10 N256 + 1 N128 = 10.5` 瓦片** 均分到 32 核；在加载期 `prepare_weight` / `prepare_weight_scale` 中静态重排 16 个切分瓦片（存储字节数不变），偶/奇核对向扫描并在第 11 轮 N128 复用已驻留激活。
  - 按 `M` 分段提供定制内核：`M=1..13` 走兼容切分瓦片的 `grouped_situ_multirow_kernel`；`M=14..224` 走 `grouped_situ_e14_m16_balanced_kernel`；`M=225..448` 走 `grouped_situ_e14_m32_balanced_kernel`；`M=449..1344` 走 `grouped_situ_e14_multirow_balanced_kernel`。
  - 28 专家路径通过编译期 `split_tiles=False` 与 14 专家均衡逻辑完全隔离。

## 接入 vLLM-Ascend

补丁面向带有 `fast_situ_mx_quant` 的 Kimi W4A8 MXFP4 版 vLLM-Ascend。将本目录赋给 shell 变量 `situ_dir` 后，在目标源码树根目录执行：

```sh
git apply --check "$situ_dir/integration/vllm-ascend.patch"
cp "$situ_dir"/kernels/kimi_catlass_situ_*.py vllm_ascend/ops/
git apply "$situ_dir/integration/vllm-ascend.patch"
export VLLM_ASCEND_CATLASS_SITU=1
```

关闭环境变量时自动回退至模型原有路径。

## 从 PyTorch 直接调用

```python
import torch
from vllm_ascend.ops.kimi_catlass_situ_adapter import PreparedGroupedMatmulSituQuant

prepared = PreparedGroupedMatmulSituQuant.from_model(
    w13_weight.view(torch.float4_e2m1fn_x2),
    w13_weight_scale.reshape(w13_weight.shape[0], 6144, 56, 2),
)
y, y_scale = torch.ops._C_ascend.grouped_matmul_situ_quant_catlass(
    x,
    x_scale,
    group_list,
    prepared.decode_weight,
    prepared.decode_scale,
    prepared.prefill_weight,
    prepared.prefill_scale,
    group_list_type=1,
    beta=4.0,
    linear_beta=25.0,
)
```

模型侧可直接调用 `prepared(x, x_scale, group_list, group_list_type, beta, linear_beta)`。支持 Meta 推导（`Meta` dispatch）及 ACL Graph 捕获与重放。

## 精度验证

与模型标杆路径 `GMM + fast_situ_mx_quant` 对拍，两路输出（MXFP8 数据与 E8M0 scale）全部 **逐字节完全一致（`diff == [0, 0]`）**：

- **全区间整数扫描**：`E = 14` 与 `E = 28` 分别覆盖 `M = 1–4096` × 两种 `group_list_type`，共 **16,384** 组用例 0 差异。
- **极端路由与边界专项**：覆盖单专家全量多波次、半零 token 专家、倾斜分布及全部分段临界点，共 **62** 项专项用例 0 差异。
- **ACL Graph 捕获重放**：`E = 14`（`M = 256 / 512 / 926`）与 `E = 28`（`M = 896`）图捕获重放逐字节一致。
- **PyTorch / Meta 回归**：`pytest tests/test_torch_dispatch.py` 156 项用例全部通过。

## 固定 M 采样复测（32～4K）

14 专家在 M=2017–2240 使用 FP32 暂存路径。M=2048 的两次独立同卡对照分别节省 1.85 µs 和 2.09 µs。[1K / 2K 分析、数据与图表](benchmarks/performance_mid_m.md)

按 M=32、64、128、256、512、1024、2048、4096 对 14 / 28 专家重新采集，共 16 个性能点。全部使用同一张空闲卡，`msopprof` 每项 8 次取后 5 次均值；本轮 32 项两路输出逐字节对拍通过。调优前后的小 M 带宽利用率、大 M 算力利用率及完整精度覆盖见[固定采样报告](benchmarks/performance_m_grid.md)。

![固定 M 采样：耗时、MBU 与 MFU](benchmarks/performance_m_grid.png)

![GMM＋激活/量化与融合耗时拆解](benchmarks/performance_m_grid_breakdown.png)

[本轮完整结果与测量口径](benchmarks/performance_m_grid.md) · [16 点 CSV](benchmarks/performance_m_grid.csv)。1K=1024；曲线为离散采样，不能据此保证每个整数 M 达到 80%。下方保留既有 108 点实测作为补充，两批数据分别标识。

## 950DT 性能实测：融合算子 vs `GMM + fast_situ_mx_quant` 拼接（既有 108 点）

固定分母口径：整芯峰值算力 `919 TFLOP/s`、带宽 `4 TB/s`（Ridge 拐点 `229.75 FLOP/Byte`），仅统计有效工作量；空闲单卡 1650 MHz 下对 14 / 28 专家各 54 个 `M` 由 `msopprof` 同卡配对采集 8 次取后 5 次设备耗时均值。

- **14 专家**：全 54 点均优于拼接路径，`M = 512–1344` 提速 **`1.32x–1.38x`**（如 `M = 896: 66.30 vs 91.14 μs` `1.38x`，`M = 926: 72.67 vs 96.94 μs` `1.33x`）；`M = 112` 达 `79.1% MBU`，`M = 3584` 达 `80.4% MFU`，`M = 4096` 节省 `58.71 μs`（`1.24x`）。
- **28 专家**：全 54 点均优于拼接路径，`M = 512–1344` 提速 **`1.16x–1.27x`**（如 `M = 896: 105.87 vs 134.66 μs` `1.27x`，`M = 1344: 121.59 vs 151.05 μs` `1.24x`）；`M = 28–896` 达 `78.6%–82.3% MBU`，`M = 3584` 达 `82.1% MFU`，`M = 4096` 节省 `60.57 μs`（`1.25x`）。

![14 / 28 专家融合与拼接耗时拆解对比](benchmarks/performance_e14_e28_fusion_vs_unfused.png)

![14 / 28 专家全范围性能曲线（M=1–4096）](benchmarks/performance_e14_e28_m1_4096.png)

![14 / 28 专家 Decode 区间性能曲线（M=1–1344）](benchmarks/performance_e14_e28_decode_m1_1344.png)

![14 / 28 专家 Roofline 分析](benchmarks/performance_e14_e28_roofline.png)

完整 108 点拆解对比表与硬件分析见 [benchmarks/performance_summary.md](benchmarks/performance_summary.md) 与 [benchmarks/performance_e14_e28.csv](benchmarks/performance_e14_e28.csv)。
