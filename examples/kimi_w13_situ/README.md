# Kimi W13 GroupedMatmulSituQuant

本目录保存 Ascend 950DT 上的 CATLASS DSL 实现和 vLLM-Ascend 模型接入补丁。算子把 28 个专家的 W13 分组矩阵乘、SiTU 激活与 MX 量化融合，返回 FP8 E4M3FN 激活和 E8M0 scale。验证环境使用 ascend-catlass 2.3.0。

| 输入或输出 | 形状 |
| --- | --- |
| 激活和 scale | `[M, 3584]`、`[M, 56, 2]` |
| FP4 E2M1 权重（每字节两个值）和 scale | `[28, 6144, 1792]`、`[28, 6144, 56, 2]` |
| INT64 grouplist | `[28]`，支持每专家 token 数或累积结束位置 |
| 输出激活和 scale | `[M, 3072]`、`[M, 48, 2]` |

### 接入模型

补丁面向已带有 `fast_situ_mx_quant` 的 Kimi W4A8 MXFP4 版 vLLM-Ascend。先将本目录的三个 `kimi_catlass_situ_*.py` 文件复制到目标源码树的 `vllm_ascend/ops/`，再从目标源码树根目录应用 `vllm-ascend.patch`。例如，先将本目录赋给 shell 变量 `situ_dir`，然后执行

```sh
git apply --check "$situ_dir/vllm-ascend.patch"
cp "$situ_dir"/kimi_catlass_situ_*.py vllm_ascend/ops/
git apply "$situ_dir/vllm-ascend.patch"
export VLLM_ASCEND_CATLASS_SITU=1
```

用更新后的 vLLM-Ascend 启动模型。适配层在模型加载时准备权重和 scale，在 W13 入口根据 M 调度：M=1～2688 使用 decode，M=2689～4192 使用 prefill。小 M 支持含零 token 专家的路由。开关关闭时使用模型原有路径。

### 从 PyTorch 直接调用

导入适配模块后即可通过 `torch.ops._C_ascend.grouped_matmul_situ_quant_catlass` 调用。用模型的 W13 权重和 scale 预处理一次，推理时复用两种布局。调用者提供同一 NPU 上的连续输入张量。

```python
import torch
from vllm_ascend.ops.kimi_catlass_situ_adapter import PreparedGroupedMatmulSituQuant

prepared = PreparedGroupedMatmulSituQuant.from_model(
    w13_weight.view(torch.float4_e2m1fn_x2),
    w13_weight_scale.reshape(28, 6144, 56, 2),
)
y, y_scale = torch.ops._C_ascend.grouped_matmul_situ_quant_catlass(
    x, x_scale, group_list,
    prepared.decode_weight, prepared.decode_scale,
    prepared.prefill_weight, prepared.prefill_scale,
    group_list_type=1, beta=4.0, linear_beta=25.0,
)
```

`group_list_type=1` 表示每个专家的 token 数，`0` 表示累积结束位置。模型继续使用 `prepared(x, x_scale, group_list, group_list_type, beta, linear_beta)`，该入口也调用上述 Torch 算子。NPU 实现按 M 选择 DSL 内核，首次编译后缓存，并在调用方当前 NPU stream 上启动。Meta 实现用于推导两个输出的形状和 dtype。

### 950DT 性能实测

下图覆盖 M=1～4096 的 76 个均匀切分采样点，包含 128～4096 的全部 32 个 128 倍数。左图比较 CATLASS DSL、模型 GMM + fast_situ 拼接及旧融合的设备耗时，右图分别给出 MBU、MFU 和 80% 目标线。

![950DT 上的设备耗时、MBU 和 MFU](performance-950dt.png)

完整表格还包含 M=4192 和小 M 的不同路由，共 90 组场景。每项由 msopprof 采集 8 次，取后 5 次均值。这批数据采自模型通过 Python 适配层直接启动 DSL 内核的版本，Torch 调度入口的额外开销尚未测量。[下载性能明细表](performance-950dt.xlsx)
