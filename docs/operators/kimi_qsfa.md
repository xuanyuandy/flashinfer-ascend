# Kimi 量化稀疏 Attention

通过 `flashinfer.attention.kimi_qsfa.kimi_quant_sparse_flash_attention` 显式调用 CATLASS DSL 实现。
需要 Ascend950、匹配的 TorchNPU/CANN、CATLASS DSL 2.2.1 与 C++ 编译器。

Q 为 BF16 `[T,H,576]`，T 是整批总 query token 数，H 为 6/12/96；支持 `1 ≤ T (S1) ≤ 256` 内的每个整数，超出范围时公开入口抛出 `ValueError`。
KV 为 uint8 `[P,128,1,656]`：依次存放 FP8[512]、BF16 RoPE[64]、FP32 scale[4]。
页表按真实 B 传入；offsets 为 `[B+1]` 的 TND 累积长度，每条序列至少一个 query、B≤T，offsets 应严格递增。
indices 固定 `[T,2048]`；counts `[T]` 指定有效前缀，剩余槽位填 -1。
有效索引必须唯一、处于可见长度内，页表与长度必须符合输入物理池容量；这些值约束由调用者保证。

返回 attention `[T,H,512]`、softmax_max `[1,T,H]`、softmax_sum `[1,T,H]`。
有效 KV 索引数为 0 时返回 0、−2e38、1。单卡 DCP 仅表示不同有效索引数，不执行跨 rank 合并。
在 32 核设备上，96 头按 `r = T % 32` 处理尾波。`1 ≤ r ≤ 16` 时，末尾 r 行使用 `min(8, 32 // r)` 路融合 Tail Split-K，临时 workspace 最大约 6.32 MB，调用结束释放。其他长度无需 Split-K workspace。

当前仅在源工程真机环境中完成了 250 例精度门、MindStudio Sanitizer（`memcheck`/`racecheck`/`synccheck`）及 96 头 90 例 `msopprof` 性能/利用率实测；`flashinfer-ascend` 接入包的真机 `real_compile`、安装验证和 capture/replay 尚未完成，不超出已测 96 头范围声明性能结论。

[96 头最终版性能对比（vs vLLM-Ascend）与 MFU/MBU 曲线](kimi_qsfa_benchmark/README.md)。
