# mixed_quant_group_matmul_activation_quant_down

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：面向MoE FFN的专家前馈网络场景，在一次算子调用中融合Gate/Up GroupedMatmul、W2输出随路缩放、门控激活、MXFP8动态量化和Down GroupedMatmul，输出BF16结果。每个专家可独立选择W2A8或W4A8权重路径，适用于已经完成专家路由、且同一专家的token在输入中连续存放的计算场景。

- 权重格式：Gate/Up和Down权重均为预打包zN数据。W2权重使用2-bit code和N32×K32（GS32×32）pair LUT；W4权重使用MXFP4 E2M1 code和K32 E8M0 scale。输入激活及门控激活后的内部中间结果使用MXFP8 E4M3FN编码。

- 功能边界：当前不支持bias、smooth scale、top-k路由权重和额外残差输入。`group_list`固定采用count语义。每次调用为所有专家选择同一种激活。

- 专家路径：`is_gate_up_weight_w4`和`is_down_weight_w4`均为`UINT32` Tensor，每个专家只占用1 bit。专家编号为 $e$ 时，word索引为 $\lfloor e/32\rfloor$，bit索引为 $e\bmod 32$；bit为0表示W2，bit为1表示W4。

  | Gate/Up bit | Down bit | 专家路径 | Gate/Up、Down 的 scale 编码 |
  | :---: | :---: | --- | --- |
  | 0 | 0 | W2A8 Gate/Up + W2A8 Down | W2 逐通道、W2 逐通道 |
  | 0 | 1 | W2A8 Gate/Up + W4A8 Down | W2 逐通道、W4 K32 |
  | 1 | 1 | W4A8 Gate/Up + W4A8 Down | W4 K32、W4 K32 |
  | 1 | 0 | 不支持 | 不适用 |

- Host tiling：Gate/Up与Down分别根据packed weight的精确Byte长度判断是否存在W2/W4专家，
  仅构建实际启用分支的tiling。每阶段满足
  `weightBytes=(E+W4Count)*Kstage*Nstage/4`；两个权重Tensor的逻辑长度必须等于按位图拼接后的实际长度，
  不包含额外容量padding。纯W2+W2的`stageMask=0x5`，纯W4+W4为`0xA`，
  全W2 Gate/Up + 全W4 Down为`0x9`。不增加公开参数，也不读取设备位图或增加D2H同步。

- 激活类型、变体和目标模型：Gate/Up结果固定沿最后一维前后分半，前半部分为激活分支，后半部分为线性分支。`activation_type` 选择所有专家共用的公式。

  | `activation_type` | 变种 | 目标模型 |
  | :---: | --- | --- |
  | `swiglu` | 标准SwiGLU | GLM-5.3 |
  | `swiglu_clamped` | 固定阈值10.0的限幅SwiGLU | DeepSeek-V4、DeepSeek-V4.1 |
  | `situ_glu` | 固定系数4.0和25.0的SiTU-GLU | Kimi-K3 |

- 计算公式：

  公式中的符号含义如下。

  | 符号 | 含义 |
  | --- | --- |
  | $E$ | 专家数量 |
  | $M_e$ | 专家 $e$ 对应的token数量 |
  | $M$ | 输入token总数，$M=\sum_{e=0}^{E-1}M_e$ |
  | $K$ | Gate/Up Matmul的归约维度 |
  | $N$ | Gate和Up的总输出宽度 |
  | $H$ | 门控激活输出宽度及Down Matmul的归约维度，$H=N/2$ |
  | $D$ | Down Matmul的输出宽度 |
  | $X_e$ | 专家 $e$ 的输入激活，逻辑shape为 $[M_e,K]$ |
  | $s_e^X$ | 专家 $e$ 的输入激活scale，沿 $K$ 方向每32个元素广播一次 |
  | $Z_e$ | 专家 $e$ 的Gate/Up结果，逻辑shape为 $[M_e,N]$ |
  | $S_e$ | 专家 $e$ 的门控激活结果，逻辑shape为 $[M_e,H]$ |
  | $Q_e$、$s_e^Q$ | $S_e$动态量化得到的内部E4M3FN数据及E8M0 scale |
  | $Y_e$ | 专家 $e$ 的最终输出，逻辑shape为 $[M_e,D]$ |

  1. `group_list`固定保存各专家的token数量。根据前缀和确定专家 $e$ 的连续输入区间：

     $$\operatorname{rowBegin}(e)=\sum_{i=0}^{e-1}group_list[i]$$

     $$M_e=group_list[e]$$

     $$X_e=x[\operatorname{rowBegin}(e):\operatorname{rowBegin}(e)+M_e,:]$$

  2. 输入激活的MXFP8反量化对W2和W4路径相同：先将E4M3FN值与对应的K32 E8M0 scale相乘。

     $$\widetilde{X}_e[m,k]=X_e[m,k]\cdot s_e^X[m,k]$$

     当`is_gate_up_weight_w4`中专家 $e$ 的bit为0时，执行W2 Gate/Up路径。W2权重的每两个2-bit code通过所属N32×K32 pair LUT查表，得到两个E4M3FN值。完成FP32累加后，再逐输出通道应用W2随路scale并转为BF16：

     $$R_e^{GU}[m,n]=\sum_{k=0}^{K-1}\widetilde{X}_e[m,k]\cdot\operatorname{DecodeW2Lut}(gate_up_weight,gate_up_weight_table,e,n,k)$$

     $$Z_e[m,n]=\operatorname{BF16}\!\left(R_e^{GU}[m,n]\cdot s_{e}^{GU,W2}[n]\right)$$

  3. 当`is_gate_up_weight_w4`中专家 $e$ 的bit为1时，执行W4 Gate/Up路径。W4权重code先由E2M1精确解码，再与`gate_up_weight_scale`中对应输出通道、对应K32组的E8M0 scale相乘, 记解码后的权重scale为 $s_e^{W,GU}[n,g]$：

     $$\widetilde{W}_e^{GU}[n,k]=\operatorname{DecodeE2M1}(gate_up_weight,e,n,k)\cdot s_e^{W,GU}[n,\lfloor k/32\rfloor]$$

     $$Z_e[m,n]=\operatorname{BF16}\!\left(\sum_{k=0}^{K-1}\widetilde{X}_e[m,k]\cdot\widetilde{W}_e^{GU}[n,k]\right)$$

     该 W4 专家的 scale 在权重反量化时生效。

  4. $Z_e$的逻辑列顺序固定为`[Gate,Up]`，沿最后一维前后分半：

     $$x_{\mathrm{glu}}=Z_e[:,0:H],\qquad x_{\mathrm{linear}}=Z_e[:,H:N]$$

     根据激活类型和变体选择计算公式。`sigmoid`、`tanh`和乘法使用FP32中间计算。

     - `swiglu`，标准SwiGLU：

       $$S_e=\left(x_{\mathrm{glu}}\cdot\operatorname{sigmoid}(x_{\mathrm{glu}})\right)\odot x_{\mathrm{linear}}$$

     - `swiglu_clamped`，DeepSeek-V4限幅SwiGLU：

       $$\widehat{x}_{\mathrm{glu}}=\min(x_{\mathrm{glu}},10.0)$$

       $$\widehat{x}_{\mathrm{linear}}=\operatorname{clamp}(x_{\mathrm{linear}},-10.0,10.0)$$

       $$S_e=\left(\widehat{x}_{\mathrm{glu}}\cdot\operatorname{sigmoid}(\widehat{x}_{\mathrm{glu}})\right)\odot\widehat{x}_{\mathrm{linear}}$$

     - `situ_glu`，Kimi SiTU-GLU：

       $$\operatorname{SiTU}(x_{\mathrm{glu}})=4.0\cdot\operatorname{tanh}\!\left(\frac{x_{\mathrm{glu}}}{4.0}\right)\cdot\operatorname{sigmoid}(x_{\mathrm{glu}})$$

       $$\operatorname{LinearTanh}(x_{\mathrm{linear}})=25.0\cdot\operatorname{tanh}\!\left(\frac{x_{\mathrm{linear}}}{25.0}\right)$$

       $$S_e=\operatorname{SiTU}(x_{\mathrm{glu}})\odot\operatorname{LinearTanh}(x_{\mathrm{linear}})$$

  5. 将 $S_e$按最近偶数舍入转为BF16，再沿 $H$ 方向每32个元素形成一个MX量化组。量化固定采用cuBLAS方式，不提供算法选择参数。缩放乘法使用FP32中间计算，结果经BF16 RNE舍入后再转为FP8。固定某token行并省略行索引，设第 $g$ 个量化组中的BF16元素为 $V_{e,g,j}$，其中 $0\le j<32$，则：

     $$a_{e,g}=\max_{0\le j<32}\left|V_{e,g,j}\right|$$

     对有限非零的 $a_{e,g}$：

     $$r_{e,g}=\frac{a_{e,g}}{448},\qquad \eta_{e,g}=\max\left(-126,\left\lceil\log_2 r_{e,g}\right\rceil\right),\qquad s_{e,g}^{Q}=2^{\eta_{e,g}}$$

     $$Q_{e,g,j}=\operatorname{cast}_{\mathrm{E4M3FN},\mathrm{RNE},\mathrm{SAT}}\!\left(\operatorname{BF16}\!\left(V_{e,g,j}\cdot\operatorname{BF16}\!\left(\frac{1}{s_{e,g}^{Q}}\right)\right)\right)$$

     $s_{e,g}^{Q}$以带偏置的E8M0编码保存；每64个元素连续保存两个K32 scale。全零组使用单位scale，数值为$2^0=1$，对应E8M0编码`127`，量化结果为0。$Q_e$和$s_e^Q$均为workspace中的内部中间结果，不是接口输出。

  6. 当`is_down_weight_w4`中专家 $e$ 的bit为0时，执行W2 Down路径。W2权重同样由N32×K32 pair LUT解码；完成FP32累加后，逐输出通道应用W2随路scale并转为BF16。下式 $s_e^Q[m,g]$ 表示内部E8M0编码解码后的实际scale：

     $$R_e^{D}[m,d]=\sum_{h=0}^{H-1}\operatorname{DecodeE4M3FN}(Q_e[m,h])\cdot s_e^Q[m,\lfloor h/32\rfloor]\cdot\operatorname{DecodeW2Lut}(down_weight,down_weight_table,e,d,h)$$

     $$Y_e[m,d]=\operatorname{BF16}\!\left(R_e^{D}[m,d]\cdot s_{e}^{D,W2}[d]\right)$$

  7. 当`is_down_weight_w4`中专家 $e$ 的bit为1时，执行W4 Down路径。E2M1权重与`down_weight_scale`中的K32 E8M0 scale共同完成反量化,记解码后的权重scale为 $s_e^{W,D}[d,g]$：

     $$\widetilde{W}_e^{D}[d,h]=\operatorname{DecodeE2M1}(down_weight,e,d,h)\cdot s_e^{W,D}[d,\lfloor h/32\rfloor]$$

     $$Y_e[m,d]=\operatorname{BF16}\!\left(\sum_{h=0}^{H-1}\left(\operatorname{DecodeE4M3FN}(Q_e[m,h])\cdot s_e^Q[m,\lfloor h/32\rfloor]\right)\cdot\widetilde{W}_e^{D}[d,h]\right)$$

     该 W4 专家的 scale 在权重反量化时生效。

  8. 所有 $Y_e$按专家顺序拼接为最终`y`。


## 约束说明

- **确定性计算**：默认确定性实现。

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT系列产品</term>：

  - 所有关联参数必须使用同一组 $E$、$M$、$K$、$N$、$H$ 和 $D$。`x_scale`、`group_list`、两个W4位图、两组随路scale、`y`以及四个权重或辅助数据blob之间的shape和长度必须相互匹配。
  - K为64的整数倍；N为128的整数倍；D为32的整数倍。
  - 不支持某个专家的Gate/Up bit为1且Down bit为0，即W4 Gate/Up + W2 Down路径。
  - 每个零token专家仍须保留完整的权重段、scale 段以及 W2 专家的码表段。
  - 激活参数只支持上述三种激活；固定公式及常量见“计算公式”，不提供额外变种参数。
  - 门控激活后的MXFP8动态量化固定采用cuBLAS方式和RNE舍入，不提供量化算法或舍入模式参数。
<!-- end id7 -->

### `group_list`语义

`group_list[e]`固定表示专家 $e$ 的token数，即 $M_e$。所有元素必须非负，且满足：

$$\sum_{e=0}^{E-1}group_list[e]=M$$

例如：

```text
group_list = [3,1,0,2]
```

| 专家 | token数 | `x`/`y`行范围 |
| :---: | :---: | --- |
| 0 | 3 | `[0,3)` |
| 1 | 1 | `[3,4)` |
| 2 | 0 | 空分组 |
| 3 | 2 | `[4,6)` |

专家2虽然没有token，仍占用自己的权重段、scale 段以及适用的 W2 码表段。

## Torch 调用

使用预编译灰度 wheel 时，在进程启动后、首次创建 NPU Tensor 或执行其他 CANN 算子前准备随包的 vendor。

```python
from flashinfer.npu import prepare_wheel_aot

prepare_wheel_aot()
```

```python
from flashinfer.gemm import mixed_quant_group_matmul_activation_quant_down

y = mixed_quant_group_matmul_activation_quant_down(
    x, gate_up_weight, gate_up_weight_scale, down_weight, down_weight_scale,
    x_scale, group_list, is_gate_up_weight_w4, is_down_weight_w4,
    gate_up_weight_table=gate_up_weight_table, down_weight_table=down_weight_table,
    activation_type="swiglu_clamped", group_list_type=1,
)
```

输入为 NPU Tensor，返回形状为 `[M, D]` 的 BF16 Tensor。首次调用由 FlashInfer 注册
`torch.ops.flashinfer.mixed_quant_group_matmul_activation_quant_down`。纯 W4 阶段可以省略该阶段的码表。
