> **状态：性能验证（本轮仅执行性能测试）**——以下结果仅对应最终提交实现；性能对照均使用同输入、同协议的未融合小算子链。

## 1. 关联与背景

**MegaMhc** 是 DeepSeek-V4 mHC（multi-head communication）中 `hc_post → hc_pre` 的融合算子：把一层末尾的 `hc_post` 与下一层开头的 `hc_pre` 合并为一次调用，避免中间 `h` 在 GM 上的二次读取与两次 kernel 下发。本 PR 在现有 A2（Ascend910B）接入的基础上完成 **Atlas A3（Ascend910C / 910_93，dav-2201）** 适配；A2/A3 共用同一份 arch22 源码。本报告给出 A3 上的最终性能结果。

- 公共语义：`norm.mega_mhc`
- 输入：`x_src[b,s,d]` BF16、`residual[b,s,4,d]` BF16、`post[b,s,4]` FP32、`comb[b,s,4,4]` FP32、`hc_fn[24,4d]` FP32、`hc_scale[3]` FP32、`hc_base[24]` FP32
- 属性：`hc_mult=4`、`hc_sinkhorn_iters=20`、`hc_eps=1e-6`、`norm_eps=1e-6`
- 输出：`h[b,s,4,d]` BF16、`y[b,s,d]` BF16、`post_out[b,s,4]` FP32、`comb_out[b,s,4,4]` FP32
- 计算语义：`h = post*x_src + Σ_j comb[j,i]*residual[j]`（BF16 RNE 量化）；随后 RMSNorm → `hc_fn` 投影 → 三路门控 → softmax + Sinkhorn（初始列归一化 + N−1 次 row→col，每个分母加 `hc_eps`）→ `y` 加权（BF16 RNE）。
- 支持范围：`d ∈ [1,16383]`（`k=4d ≤ 65535`）、`b*s ≤ 320398`（224 MiB 用户 workspace 上限）；ND 连续布局；无动态 shape、无图捕获。

## 2. 实现概览

- **公共定义** `flashinfer/operators/norm/mega_mhc/operator.py`：`OperatorDefinition` 声明 7 输入 / 4 输出 / 4 属性与 shape/dtype 约束。
- **独立 golden** `flashinfer/operators/norm/mega_mhc/cases.py`：自包含 torch CPU golden（float64、BF16 RNE）。设备 tensor 统一按 ND format 下发（`npu_format_cast(..., 2)`），避免 TorchNPU 对 4-D tensor 默认 NCHW 标记导致布局校验失败；新增 `(b=1,s=49,d=1000)` 用例覆盖 y 尾块步长。
- **后端声明** `flashinfer/ascendc/norm/mega_mhc/implementation.py`：`soc_models=ARCH22_SOCS`（`Ascend910B` / `Ascend910C`），默认目标 `Ascend910B`；A3 构建目标为 `ascendc/norm/mega_mhc/native/Ascend910C`。
- **原生实现** `csrc/kernels/norm/mega_mhc/`：`FiMegaMhc` OpDef、`InferShape`/`InferDataType`、arch22 tiling、单 MIX kernel（AIC:AIV = 1:2）。
- **A3 适配增量**：
  - kernel 入口限制 `__CCE_AICORE__ == 220`（arch22 / dav-2201），A2/A3 共用；
  - 设备侧 `MegaMhcTilingData` 改为显式 POD（176 B，`static_assert` 校验），CANN 的 op-package 内核构建不生成该结构体；
  - `tests/inventory/mega_mhc.py`、`docs/operators/tensor-ops.md` 的目标列表更新为 A2/A3；
  - host 侧的调用元数据 memo（adapter / runtime 快路径，见 §2.1）。

### 2.1 当前优化实现

kernel 与源 OpsGen 工作区当前交付版同步（相对 A2 首次接入的 `513e4d4`包含了后续全部优化轮次）：

- **P0**：平方和（Gram）搬 Cube，AIV 阶段 A 不再累加平方和。
- **P7**：Gram 扩域（mL1 ≤ 64）与阶段 C 批行数上限（R = 22，Df 保持 128）。
- **P17**：小形状 stage B 的 K-split（每个 AIC 负责一个 1024 的 K chunk，8/9 号信用改为全局屏障排序）。
- **P18**：K-split 的按 K 块归并重写（每块一条整行 Add）。
- **P19 / P21 / P25**：平方和累加器加宽、SplitFn 尾部解耦、YPass 按平面信用。
- **P20**：流式快路 M tile 行数上限 32（M tile 落入 Gram 门限，Df 保持 256）。
- **P22 / P23**：K-split 的 L0A 用满 64 KiB、wsMix 行 pitch 32。
- **P34 / P35 / P37**：Sinkhorn 64-lane 窗口、YPass 按行发射、Init 表驱动（`#pragma nounroll`）。
- **token-in-lane Sinkhorn**：Sinkhorn 迭代在 32 位 NCHW 转置后的 token-in-lane 布局中完成（每迭代 10 条指令），四个输出逐位不变。
- **host 快路径**：adapter 级「已校验调用」memo（键覆盖 shape/dtype/contiguity/device/属性）与 operator 级 fast invocation 缓存，降低每步公共调用开销。

## 3. 通用前置

### 3.1 硬件与构建环境

- 设备：Ascend 910_9382（Atlas A3），24 AIC + 48 AIV / die；验证使用 device 0。
- 独占：每个测试单元前后检查 `npu-smi info` 的 die0 AICore=0% 与 `npu-smi info -t proc-mem -i 0 -c 0` 无进程。
- CANN：9.2.0；torch：2.10.0+cpu；torch_npu：2.10.0。
- 构建目标：`ascendc/norm/mega_mhc/native/Ascend910C`（`ascend910_93` / `dav-2201`）。
- 不依赖 CATLASS / Triton；仅 Ascend C + arch22 MIX kernel。

### 3.2 精度契约

- `h`、`y` 按 BF16 RNE 输出；`post_out`、`comb_out` 保持 FP32；混合、投影、Sinkhorn、`y` 归约均以 FP32 累加。
- `h` 的 BF16 量化点是 normative 语义（`hc_pre` 必须消费量化后的 BF16 `h`）。
- Sinkhorn 顺序固定为「初始列归一化 → (行 → 列) × (N−1)」，每个除法分母加 `hc_eps`。
- `cases.py` 的 `TOLERANCES` 保持源 spec 的 atol/rtol（BF16 输出 `1.5625e-2/1.5625e-2`，FP32 门输出 `1.52587890625e-5/9.765625e-4`）。

### 3.3 最终构建与实现一致性

- 最终 spec：`5f7f85108885b3e019d7d37951b3026a19a052cb682312bcad959df4300afe4c`。
- kernel object SHA256：`967ca7917d196d6075e1b817c75fc334b9641f35ead1654beddec0a67450f82f`。
- op-package SHA256：`0382beec7157c7c752b91725771cb4b7ceeec5bef019c7e3c679e1461280d076`。
- 构建命令：`python -B -m flashinfer.operators build --kernel-id ascendc/norm/mega_mhc/native/Ascend910C --cache-dir build/aot-cache --output-dir build/mega-a3`；由交付态源码树 fresh 构建。
- kernel 源文件 SHA1（与源工作区交付版逐字一致）：
  `mega_mhc.h f84168a100be…`、`mega_mhc_hc_post_fast.h f2913991b2bf…`、`mega_mhc_hc_pre_cube.h 3749c5196bfb…`、`mega_mhc_hc_pre_vector.h f0d4710b3250…`、`mega_mhc_tiling.cpp d908c697620e…`。

## 4. 变更范围与不含范围

相对同步基线 `00cdf02`，本 PR 当前共修改 **15 个文件，+1252 / −206**，并新增本报告：

- `csrc/kernels/norm/mega_mhc/`：kernel 五件套同步到当前交付版（P0/P7/P17/P18/P19/P20/P21/P22/P23/P25/P34/P35/P37/token-in-lane Sinkhorn），A3 适配（入口 arch22 限定、设备侧 TilingData POD）。
- `flashinfer/ascendc/norm/mega_mhc/implementation.py`、`tests/inventory/mega_mhc.py`、`docs/operators/tensor-ops.md`：目标列表 A2/A3。
- `flashinfer/operators/norm/mega_mhc/cases.py`：设备 tensor ND format 与新尾块用例。
- `flashinfer/jit/tensor_adapter.py`、`flashinfer/operators/runtime.py`：已校验调用 memo / fast invocation（host 快路径）。

**明确不包含**：

- 不改变公共输入输出语义、K 维累加顺序、FP32 累加或 BF16 舍入方式。
- 不包含图 capture/replay；保持 `NOT_CAPTURABLE`。
- 本轮不包含仓级 full / real_compile 验证与功能测试重跑（按任务要求只执行性能测试）。
- 本轮不在 A2 上重测性能；A2 支持保留在声明中。

## 5. 最新验证结果

本轮按要求**只执行性能测试**。功能正确性引用源工作区的 A3 验证（kernel 源文件与本仓逐字一致，SHA1 见 §3.3）；**未在本仓重跑功能测试**：

| 验证项（源工作区，A3） | 结果 |
|---|---|
| 仓库矩阵 | 7 用例 PASS，`max_abs` 与上一交付版逐值相同 |
| 163 形状矩阵 | `h`/`y` 0 超差；`post_out` 87 / `comb_out` 51 个超差（均不高于基线） |
| 大 S 矩阵（59 形状） | `h`/`y` 0 超差；`post_out` 1717 / `comb_out` 812（均不高于基线） |
| 压力与随机 | `h`/`y` 0 错 |
| pytest（`-m "not real_compile"`） | 50 passed / 48 deselected |

## 6. 最新性能结果

### 6.1 最终实现 vs 同路径小算子链（A3，cold-L2）

每个形状 3 轮，融合与链式在**同一进程内背靠背**测量（每次调用前写 1 GiB flush buffer，n=15 取中位）；每轮开始前检查 die0 AICore=0%、设备无其他进程。下表为三轮中位（`链/最终实现` > 1 表示融合更快）。

| S | 小算子链(us) | 最终实现(us) | 链/最终 |
|---:|---:|---:|---:|
| 64 | 63.6 | 58.5 | 1.0868 |
| 128 | 71.1 | 71.4 | 0.9952 |
| 192 | 88.5 | 83.4 | 1.0607 |
| 256 | 100.0 | 95.4 | 1.0484 |
| 384 | 121.4 | 113.8 | 1.0671 |
| 528 | 151.2 | 147.9 | 1.0229 |
| 768 | 195.4 | 168.1 | 1.1623 |
| 1024 | 234.1 | 205.2 | 1.1408 |
| 2048 | 396.9 | 317.7 | 1.2492 |
| 2560 | 474.9 | 388.9 | 1.2210 |
| 3072 | 548.3 | 443.8 | 1.2354 |
| 4096 | 697.6 | 573.2 | 1.2170 |
| 8192 | 1380.8 | 1064.4 | 1.2972 |
| prod (b=2, s=1024, d=4096) | 397.6 | 317.9 | 1.2506 |
| mid (b=2, s=256, d=4096) | 150.2 | 143.7 | 1.0449 |
| s=1024, d=7168 | 353.8 | 327.9 | 1.0787 |

注：链式小算子在本环境仅支持 `d=4096`/`d=7168`，因此 A2 首版使用的 mid/small 形状（d=2048/512）无法给出链式对照，改用 `d=4096` 的 prod/mid 形状替代。

### 6.2 汇总

- 几何平均 **链/最终实现 = 1.1323×**，最终实现相对未融合链整体约快 **13.2%**（cold-L2，A3）。
- 16 个形状中 **15 个更快**、1 个在噪声内持平略慢（S=128，链/最终 0.9952，逐轮中位 0.9989，1/3 轮胜）。
- 命名形状：prod **1.2506×**、mid **1.0449×**。
- kernel-only 中位（同次测量，供对照）：S=8192 1040.1 vs 1274.5 us、S=2048 300.9 vs 315.2 us、S=4096 550.3 vs 637.3 us；S=128 66.4 vs 56.5 us（该形状链式 kernel 更短，但端到端 cold 仍持平）。


## 7. 已知限制与风险

1. **仅性能测试**：本轮未执行仓级 full / real_compile 与功能测试重跑；功能结论引用源工作区。
2. **形状覆盖**：主扫描为 `b=1, d=4096`（S=64…8192）与 3 个命名形状（prod/mid/small）；`d` 非 4096 的其它维度、超大 `b*s` 边界未在本轮覆盖。
3. **A2 未重测**：A2 支持保留声明，但本报告的性能数据全部来自 A3。
4. **测量噪声**：共享机器上 cold 绝对值会漂移；本报告只使用同进程内的融合/链式比值，且每轮检查设备空闲。

## 8. 证据索引

| 交付件 | 路径 / 值 |
|---|---|
| 最终 spec | `5f7f85108885b3e019d7d37951b3026a19a052cb682312bcad959df4300afe4c` |
| 仓内验证报告 | `docs/reports/mega-mhc-a3-perf-20261209.md`（本文件） |
| 源性能与逐轮 A/B | OpsGen `a3_compare_20261130/REPORT.md`、`experiments/sinkhorn_tile_round_20261208/logs/AB_SUMMARY.txt` |
| 源功能验证 | OpsGen `experiments/sinkhorn_tile_round_20261208/logs/val_ti3final/` |
| A3 迁移记录 | `a3_compare_20261130/REPORT.md` §2（A3 适配）、§10.31（token-in-lane Sinkhorn） |

## 类型标签

- [ ] 🐛 Bug修复
- [x] ✨ 新特性
- [x] ⚡ 性能优化
- [ ] ♻️ 重构
- [ ] 🧪 测试
- [ ] 📦 构建/CI
- [ ] 🔧 配置变更
- [ ] 📝 文档更新
- [ ] ⬆️ 依赖升级
- [ ] 🔒 安全修复
- [ ] 🧹 代码清理
- [ ] ❓ 其他，请描述：
