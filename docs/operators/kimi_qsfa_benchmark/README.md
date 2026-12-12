# Kimi QSFA 96 头性能对比与 MFU/MBU（Ascend950DT）

本目录记录最终版 Kimi QSFA（CATLASS DSL）在 **Q 头数 `H = 96`**、非 DCP 典型场景下的设备耗时对比（vs `vLLM-Ascend`）及 MFU / MBU 利用率结果。图表与 CSV 仅包含最终版数据，不包含任何中间优化过程曲线。

> **验证边界说明**：以下性能、精度门与 Sanitizer 数据均在源工程真机环境（Ascend950DT）测得；`flashinfer-ascend` 接入包的真机 `real_compile`、完整安装与 capture/replay 回归尚未完成。

## 测试范围与测量口径

- **硬件与软件**：Ascend950DT；所有数据在无外部进程争抢的独立 NPU 上采集。
- **问题规模**：`Q_heads = 96`、`KV_heads = 1`、`D_q = 576`（512 FP8 + 64 BF16 RoPE）、KV 记录 656 字节、块长 128、稀疏容量 `K = 2048`。
- **覆盖矩阵（共 90 例）**：
  - `S1 ∈ {32, 36, 48, 64, 128}`（整批总 query token 数）
  - 每序列 query 数 `q ∈ {4, 8}`（其中 `S1 = 36` 为 `q = 4, B = 9`；其余 4 档同时覆盖 `q = 4` 与 `q = 8`）
  - 十档上下文长度 `S2 ∈ {1K, 2K, 4K, 7K, 12K, 64K, 128K, 256K, 512K, 1M}`
- **计时与利用率口径**：
  - 使用 `msopprof`（`Memory` + `PipeUtilization`），每例 2 次预热 + 4 次热调用，取 4 次热调用中位数；多阶段路径（如 `>= 8 GB` KV 时的排序预处理阶段）完整累加所有设备阶段耗时与主存读写字节量。
  - **MFU**：按有用浮点计算量除以整芯峰值 `432 TFLOP/s` 计算。
  - **MBU**：按 `msopprof` 报告的全部阶段主存读写字节量除以整芯峰值 `4000 GB/s` 计算。
  - **对比基线**：`vLLM-Ascend`（`npu_kv_quant_sparse_flash_attention_vllm`，开启 `return_softmax_lse=True`，[基线标识摘要](v2_identity.json)）。

## 96 头总体统计（90 例）

全部 90 例中，最终版 QSFA **90 / 90 全部快于 `vLLM-Ascend`**：

- **整体中位加速比**：**`2.04×`**（范围 `1.56×–4.45×`）
- **整体中位 MFU**：**`67.98%`**（峰值 **`77.38%`**）
- **整体中位 MBU**：**`34.03%`**（峰值 **`35.74%`**）

按 `S1` 分组汇总（均取各组用例中位数）：

| `S1` | 用例数 | 胜出数 | QSFA 中位耗时 (μs) | vLLM-Ascend 中位耗时 (μs) | 中位加速比（范围） | 中位 MFU（峰值） | 中位 MBU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 20 | 20/20 | 46.42 | 97.06 | 2.11× (1.97×–3.62×) | 68.16% (69.39%) | 31.59% |
| 36 | 10 | 10/10 | 59.85 | 134.90 | 2.26× (1.77×–4.02×) | 59.46% (60.35%) | 34.48% |
| 48 | 20 | 20/20 | 74.40 | 136.62 | 1.83× (1.56×–3.27×) | 63.50% (64.37%) | 34.66% |
| 64 | 20 | 20/20 | 86.33 | 171.39 | 1.99× (1.83×–3.44×) | 73.15% (74.06%) | 33.88% |
| 128 | 20 | 20/20 | 165.20 | 322.97 | 1.97× (1.77×–4.45×) | 76.63% (77.38%) | 35.43% |

## 1. 最终版 QSFA vs vLLM-Ascend 耗时对比（96 头）

![Kimi QSFA 96 头 vs vLLM-Ascend 耗时对比](h96_latency_vs_vllm.png)

- 矢量图：[h96_latency_vs_vllm.svg](h96_latency_vs_vllm.svg)

## 2. 最终版 QSFA MFU / MBU 曲线（96 头）

![Kimi QSFA 96 头 MFU 与 MBU 曲线](h96_mfu_mbu.png)

- 矢量图：[h96_mfu_mbu.svg](h96_mfu_mbu.svg)

## 精度与正确性验证摘要

- **250 例精度门**（240 例 `H ∈ {6, 12, 96}` 典型矩阵 + 10 档 `S1 = 36, H = 96`）：
  - 首轮 3-stream 对拍（`attention` / `softmax_max` / `softmax_sum` 三输出对拍 FP64 与 peer 双标杆）：`229 / 250` 直接通过；
  - 其余 21 例（均为单次 `MARE`/`MERE` 边界波动，首轮 `RMSE` 比值 `0.985–1.005`、`softmax_max/sum` 零失败）全部完成 50 轮 LT50 统计复检，`21 / 21` 通过（中位 `RMSE` 比值 `0.9938–1.0007`、`softmax_max/sum` 全 `50/50`），最终 **`250 / 250`** 全部通过。
- **MindStudio Sanitizer**：在 Tail Split-K 路径（`S1 = 36`，`S2 = 1K / 2K`）运行 `memcheck`、`racecheck`、`synccheck`，**`6 / 6` 全部 `0 ERROR`**。
- **临时显存**：仅 `0 < T % 32 <= 16`（如 `S1 = 36 / 48`）启用单核融合 Tail Split-K 时申请约 6.32 MB 临时 workspace（调用结束释放）；`S1 = 32 / 64 / 128` 零新增 workspace。

## 数据文件与重绘方式

- 90 例逐点数据：[h96_benchmark.csv](h96_benchmark.csv)
- 结构化统计汇总：[h96_summary.json](h96_summary.json)
- 基线标识摘要：[v2_identity.json](v2_identity.json)

图表可由仓库根目录运行以下命令从 `h96_benchmark.csv` 确定性重建（需 `matplotlib`）：

```bash
python tools/plot_kimi_qsfa_comparison.py
```
