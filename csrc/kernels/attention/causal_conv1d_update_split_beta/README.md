# CausalConv1dUpdateSplitBeta（Experimental）

## 产品支持情况

| 产品             | 是否支持 |
| ---------------- | :------: |
| Ascend950（A5）  |    √     |

## 功能说明

`CausalConv1dUpdateSplitBeta` 面向投机解码的 packed QKV 接收缓冲：按
`query_start_loc` 逐序列从 `packed_qkv[tp, capacity, 3*rank_width + rank_heads]`
的每个 rank 面板直接取 Q/K/V 列，做 4 抽头因果深度卷积，可选 SiLU，结果写入
`y[num_tokens, dim]`；同一内核将每个 rank 行尾的 `rank_heads` 列原样抽取为
`beta[num_tokens, tp * rank_heads]`，并原地更新分页
`conv_state[blocks, state_slots, dim]`。

- 默认验收场景是 MTP：调用方显式传入 `num_accepted_tokens[B]`，表示每条序列上一轮接受的 token 数。如果要保留本轮所有候选供下一轮部分接受，需保证 `state_slots >= 2 + chunk_len`。
  `accepted - 1`（截断到有效范围）只决定从哪一行读取 3 行历史。将其中最后 2 行和本轮所有候选从同一状态块的第 0 行写回；无接受数（普通解码）或空间不足时，仅从第 0 行写回最近 3 行。
- 未传 `conv_state_indices` 时，第 i 条序列使用第 i 块，状态块数须至少等于序列数。传入时按映射选择状态块；等于非负 `null_block_id`
  时跳过该序列的卷积和状态回写，仍抽取 beta。
- 前缀和允许相邻值相同，表示该序列本轮无 token，不更新其状态。
- `max_chunk_len` 由调用方保证（`query_start_loc` 相邻差不超过它），用于
  UB 工作区大小和 4/8 token 展开特化。

## 参数说明

| 参数名               | 输入/输出/属性 | 描述                                                        | 数据类型 | 格式 |
| -------------------- | -------------- | ----------------------------------------------------------- | -------- | :--: |
| packed_qkv           | 输入           | `[tp, capacity, 3*rank_width + rank_heads]`                 | BF16     | ND   |
| conv_state           | 输入（原地更新）| `[blocks, state_slots, dim]`                                | BF16     | ND   |
| weight               | 输入           | `[4, dim]` 深度卷积权重                                     | BF16     | ND   |
| query_start_loc      | 输入           | `[B + 1]` 序列前缀和                                        | INT32    | ND   |
| conv_state_indices   | 可选输入       | `[B]` 分页状态块号                                          | INT32    | ND   |
| num_accepted_tokens  | 可选输入       | `[B]` 投机接受 token 数                                     | INT32    | ND   |
| y                    | 输出           | `[num_tokens, dim]`                                         | BF16     | ND   |
| beta                 | 输出           | `[num_tokens, tp * rank_heads]`                             | BF16     | ND   |
| num_tokens           | 必选属性       | `y`/`beta` 行数，且不超过 `capacity`                        | INT      | -    |
| max_chunk_len        | 可选属性       | 单序列最大 chunk（默认 8，范围 1..255）                     | INT      | -    |
| use_silu             | 可选属性       | 是否在卷积后应用 SiLU（默认 True）                          | BOOL     | -    |
| null_block_id        | 可选属性       | 跳过卷积和状态更新的块号，`-1` 表示不跳过                             | INT      | -    |

## Python 调用入口

```python
from flashinfer.attention.causal_conv1d import causal_conv1d_update_split_beta
```

`y`、`beta` 和 `conv_state` 由调用方分配。所有非空 Tensor 都须连续，在 NPU 上使用 ND 格式。

## FlashInfer 源码构建

在仓库根目录按 [README 的环境准备和编译步骤](../../../../README.md#原生算子编译与精度验证)
构建设备包与 ACLNN 桥。真机用例：

```bash
python -B tools/run_regression.py --profile full --soc A5 -k causal_conv1d_update_split_beta \
  tests/operators tests/packaging/test_operator_packages_real.py
```

安装含该算子的 Ascend950 wheel 后，可在源码树外运行安装包自检：

```bash
python -m flashinfer selftest --kernel-id ascendc/attention/causal_conv1d_update_split_beta/native/Ascend950
```

`conv_state` 由内核原地写入，调用方必须当作已修改；该算子为 eager AOT-only，
不声明图捕获能力。
