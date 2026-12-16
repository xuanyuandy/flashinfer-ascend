# mega_mhc f3：Gram 形状两行合并 Cast —— 合入验证报告（A3）

> **状态：合入验证（功能全量 + 性能）**。本报告对应候选 spec `d12da148…`，基线为当前交付态 `5f7f8510…`；候选仅改 1 个文件，**四个输出与基线逐位相同**。

## 1. 关联与背景

`norm.mega_mhc` 是 DeepSeek-V4 mHC 的 `hc_post → hc_pre` 融合算子（公共语义与 I/O 见
`docs/reports/mega-mhc-a3-perf-20261209.md` §1）。A3 cold-L2 上融合已全面不慢于同输入小算子链
（15/16 形状更快、S=128 持平，几何平均 1.13×）。

本轮候选 **f3** 是一个行为保持（bit-identical）的微优化：Gram 形状下阶段 A 的平方和由 AIC 的 Gram
计算，`ComputeChunk` 里 2·dA 的 `sqAcc_` 缓冲空闲；借它把 comb 行的 `Cast` 从「每行一条」合并为
「两行一条」，每个整块 chunk 少 2 条向量指令。

项目惯例的单候选采纳门是 cold ≥3%；f3 实测 −0.3%~−1.4%，低于门限。**本次按用户要求走合入流程
并入**；本报告如实给出收益、代价与全部验证证据。

## 2. 实现概览

- 位置：`csrc/kernels/norm/mega_mhc/op_kernel/arch22/mega_mhc_hc_post_fast.h`，`ComputeChunk`
  （:535–:576）。
- 触发条件：`gramMode_ && (dLen == dA_)`（Gram 形状、整块 chunk）。
- 改动：原循环每个 comb 行 1 条 `Cast`（目标 `xCast_`）→ 新路径每 2 个 comb 行 1 条 `Cast`
  （目标 `sqAcc_`）；其后的 4 条逐行 `Mul` 与 1 条 4 行宽 `Add` 不变。尾块（`dLen < dA_`）与非
  Gram 形状保持原逐行路径。
- 数值：`Cast` 逐元素、`Mul`/`Add` 的操作数与结合顺序不变 ⇒ 四个输出与交付态**逐位相同**。
- 资源：UB 零增长（复用既有 `sqAcc_`）；公共接口/ABI/TilingData/workspace 均不变。

## 3. 通用前置

### 3.1 硬件与构建环境
- 设备：Atlas A3（Ascend910_9382 / 910_93，dav-2201 / arch22）。
- CANN 9.2.0；torch 2.10.0+cpu / torch_npu 2.10.0。
- 构建目标：`ascendc/norm/mega_mhc/native/Ascend910C`（A3）；交叉构建 `Ascend910B`（A2，无真机）。

### 3.2 精度契约
与 `docs/reports/mega-mhc-a3-perf-20261209.md` §3.2 相同：`h/y` BF16（atol=rtol=1.5625e-2）、
`postOut/combOut` FP32（atol=1.52587890625e-5，rtol=9.765625e-4）；不放宽任何校验。

### 3.3 构建与实现一致性
- 候选 spec：`d12da148bb8ed462cee9d70b3cf395f460cbea34ac76879f31a3c3d76294520e`
- 源文件 sha1：
  - `mega_mhc.h` `f84168a100be5ff3b8926b92a1fdedce60594eeb`
  - `mega_mhc_hc_post_fast.h` `493302db67f3144cb87a778c6eda0fce7e9d8946`（唯一改动）
  - `mega_mhc_hc_pre_cube.h` `3749c5196bfb336429c8f5f3ed234ac3898981bc`
  - `mega_mhc_hc_pre_vector.h` `f0d4710b3250448e570beaae7f364f73e11679f5`
  - `mega_mhc_tiling.cpp` `d908c697620e158575840af2f4ebff0854372ae9`
- kernel `.o` SHA256：`e0dd5e9e96490fe563ee212079e22ce2a05fba5a1e6443a0d1073695d95ab08b`
- `op-package.run` SHA256：`ea5eb2aa91c6b825e6687374ba7acdb0ca64493278dab43195809252a40c6e71`
- 基线（当前交付态）spec：`5f7f85108885b3e019d7d37951b3026a19a052cb682312bcad959df4300afe4c`

## 4. 变更范围与不含范围

- 变更：1 个文件，+35/−14 行（`experiments/f3_paircast_round_20261210/f3.diff`）。
- 不含：公共接口与 ABI；TilingData / workspace / UB 布局；兼容路径（T=FP32 由 `if constexpr`
  排除，代码路径不变）。

## 5. 验证结果（`val.sh f3m full`，spec `d12da148…`）

| 项 | 结果 |
|---|---|
| 163 形状矩阵 | `bad_shapes=57`：`h` 0 形状超差（max ratio 0.33）、`y` 0（0.44）、`postOut` 52（3.84）、`combOut` 23（2.00）；与基线 `5f7f8510` 同脚本结果一致（输出逐位相同） |
| 大 S 矩阵（60 形状） | `bad_shapes=60`（均为 `postOut`/`combOut` 极少数元素超紧 FP32 容差，交付态同性质）：`h` 0（0.33）、`y` 0（0.44）、`postOut` max 5.75、`combOut` max 2.87 |
| 仓库矩阵 | **PASS**（7 用例；max_abs 与基线逐值相同：`h/y` 除 d=1000 尾块用例 ≤0.0156 外均为 0；`postOut` ≤5.8e-5、`combOut` ≤3.7e-5） |
| 压力 · 小 S（64/100/128/256/384/512 × 60） | `h/y` 错误 0；`postOut` ≤4、`combOut` ≤2 元素 |
| 压力 · 大 S（2048/3072/4096/6144/8192 × 5） | `h/y` 错误 0；`postOut` ≤18、`combOut` ≤4 元素 |
| 输出哈希（16 形状：1…16384） | **与基线逐位相同**（四输出 sha1 diff 为空） |
| pytest（`not real_compile`） | **50 passed / 48 deselected**（4.80s，与基线口径一致） |
| A2 交叉构建 | **PASS**（spec `e3146887…`；无真机，未运行） |

## 6. 性能结果（A3 cold-L2，同进程 fused/chain，ABBA 两轮）

每轮 4 步（基线→f3→f3→基线）、每步 6 形状；cold=15 次中位，kernel=profiler 中位；链式参照同进程。

| S | 基线 cold（两轮） | f3 cold（两轮） | Δ（两轮） | 链式归一 Δ（两轮） |
|---|---|---|---|---|
| 64 | 58.66 / 58.07 | 60.04 / 60.34 | +2.35% / +3.94% | +2.91% / +3.5% |
| 256 | 96.82 / 97.56 | 96.41 / 94.51 | −0.42% / −3.13% | −1.50% / +1.8% |
| 1024 | 206.30 / 206.20 | 205.10 / 204.83 | −0.58% / −0.66% | +0.49% / −0.46% |
| 2048 | 318.12 / 318.81 | 313.92 / 314.77 | **−1.32% / −1.27%** | −0.81% / −1.37% |
| 4096 | 573.92 / 573.94 | 570.48 / 571.77 | **−0.60% / −0.38%** | −0.33% / −0.49% |
| 8192 | 1066.90 / 1066.88 | 1059.86 / 1063.44 | **−0.66% / −0.32%** | −0.44% / −0.59% |

f3 生效区间（bs ≥ 385）的中段形状补测（一轮 ABBA：deliv→f3→f3→deliv，逐对为两对配对差）：

| S | 基线 cold（两对） | f3 cold（两对） | Δ（逐对） | 链式归一 Δ | kernel Δ |
|---|---|---|---|---|---|
| 416 | 132.94 / 133.00 | 130.30 / 128.12 | **−2.83%**（−1.99 / −3.67） | −2.47% | −1.48% |
| 528 | 147.94 / 143.68 | 145.10 / 144.06 | −0.84%（−1.92 / +0.26） | +0.33% | −0.23% |
| 768 | 173.84 / 169.50 | 164.32 / 163.36 | **−4.56%**（−5.48 / −3.62） | −4.41% | −4.63% |

- **S≥2048：两轮 cold 与链式归一方向完全一致（6/6 配对为负），−0.3%~−1.4%**（绝对 −2~−7 us）；中段 416/768 同向（−2.8%/−4.6%，两对配对均为负），528 混合（−1.9%/+0.3%，链式归一为噪声）。
- S=1024：cold −0.6%（两轮一致），链式归一在噪声内。
- **S≤384（S=64 / S=256）：K-split 非 Gram 形状，f3 分支不执行**（`bs ≤ 16×24=384` 走
  K-split，`cubeBlockDimK>1` 强制 `stageCStream=false` → 非 Gram；执行的仍是原逐行路径）。
  表中 S=64 的 +2.4%/+3.9% 与 S=256 的 −0.4%/−3.1% 是改源码带来的代码布局 / 函数起始地址
  效应与噪声（项目实测该类敏感度 ±3~6%，S≤256 kernel profiler 抖动 ±8%），**不是 f3 算法代价**，
  无需也无法用形状门控消除。f3 的实际生效区间为 bs ≥ 385 的 Gram + 整块流式形状。
- kernel（支撑口径）：S=2048/4096/8192 −3.3%/−1.1%/−1.0%（第二轮 −3.1%/−1.4%/−1.1%）。

## 7. 已知限制与风险

- f3 只作用于 bs ≥ 385 的 Gram + 整块流式形状：S≥1024 收益 −0.3%~−1.4%（两轮 ABBA），中段
  416/768 −2.8%/−4.6%、528 噪声内；S≤384 的 K-split 形状不执行 f3（S=64 的 +2~4% 为代码布局效应，
  与 f3 路径无关，不存在需要门控的算法回退）。
- 中段 416/528/768 只做了一轮 ABBA（其余形状两轮）。
- 仅覆盖 Gram + 整块路径；尾块与非 Gram 形状保持原路径。
- 性能测量期间 device 0 有外部容器的常驻进程间歇活跃（逐 die 表 die0 在 0↔50 间跳），完整
  ABBA 两次作废；表中数字取机器状态可比的两点（同批链式参照对齐），并在两轮独立 ABBA 中复现。
- 并入后交付态 spec 由 `5f7f8510…` 变为 `d12da148…`；`docs/reports/mega-mhc-a3-perf-20261209.md` §3.3
  与 PR 正文的 spec/哈希需同步刷新（性能表为 `5f7f8510` 所测，f3 相对其 cold 差异在表内噪声以下）。
- 未 commit/push。

## 8. 证据索引

- 源码/补丁/ABBA 原始日志：`experiments/f3_paircast_round_20261210/`
  （`src_new/`、`f3.diff`、`abba4.log`（轮1）、`abba4_b.log`（轮2）、`abba_mid.log`（中段
  416/528/768）、`f3_spec.txt`）
- 全量验收日志：`experiments/f3_paircast_round_20261210/val_full/`（`ks_matrix.log`、
  `ks_matrix_large.log`、`repo_matrix.log`、`stress_small.log`、`stress_large.log`、
  `bitcmp.log`、`pytest.log`）
- 基线对照（`5f7f8510` 同脚本）：`val_full/val_base5f_matrix.log`、`val_full/val_base5f_bitcmp.log`、
  `val_full/val_f3B_bitcmp.log`
- A2 交叉构建：`val_full/build_a2_f3m.log`
- YPass 搬 Cube 的负结果（本轮前）见 `experiments/ypass_cube_wip/STATUS.md`

## 类型标签

`behavior-preserving` · `bit-identical-output` · `performance`（S≥2048 cold −0.3%~−1.4%）·
`A3-tested`（A2 仅交叉构建）
