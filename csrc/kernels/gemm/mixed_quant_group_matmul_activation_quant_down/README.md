# MixedQuantGroupMatmulActivationQuantDown

该 Ascend 950 算子将混合 W2/W4 专家 Gate/Up 矩阵乘、激活、动态 MXFP8 量化和 Down 矩阵乘融合为一次调用。输出 `y` 为 BF16。Torch 接口、计算公式和权重布局见 [Torch 调用说明](docs/torch_api.md)。

Gate/Up 和 Down 各自使用一个连续 UINT8 二维 `weight_scale` 张量，按专家顺序拼接 W2 逐通道 scale 和 W4 K32 E8M0 scale。`weight_table` 仅包含 W2 专家的 FP8 码表，纯 W4 阶段可以省略。测试样例保留原 PR 输入文件，在创建 ACL 张量前按新格式打包，以便逐字节对照原结果。

公开参数 `activation_type` 支持 `swiglu`、`swiglu_clamped` 和 `situ_glu`，默认使用 `swiglu`。
