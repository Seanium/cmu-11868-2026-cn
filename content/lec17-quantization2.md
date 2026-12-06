## 一、课程封面与基础量化方法回顾

### Slide 01 · 大语言模型量化——GPTQ（课程封面）

![Slide 01：LLM Quantization - GPTQ 课程封面](/assets/slides/lec17-quantization2/slide-01.jpg)

- **课程主题**：LLM Quantization - GPTQ（大语言模型量化：GPTQ）
- **主讲人**：Lei Li（李磊）
- **开课院系**：卡内基梅隆大学计算机科学学院语言技术研究所（Language Technologies Institute, School of Computer Science, Carnegie Mellon University）
- **课程系列**：LLM Systems（大语言模型系统）
- **致谢**（Ack）：Kath Choi、Aashiq Muhamed、Zhen Wu、Hongyi Jin、Wayne Wang

---

### Slide 02 · 基础量化方法回顾

![Slide 02：基础量化方法回顾](/assets/slides/lec17-quantization2/slide-02.jpg)

**基础量化方法回顾**（Recap of Basic Quantization Methods）：

- **计算机中的低比特数值表示**（low-bit number representation in computer）
  - **BF16**：16 位半精度浮点数（16-bit half precision floating point numbers），动态范围与 FP32 一致，更适合机器学习任务（better for ML tasks）。
  - **INT8**：8 位定点数 / 整数表示（`int8`）。
- **数值的直接量化**（Direct quantization of numbers）
  - **Absmax 量化**（absmax）：依据张量元素绝对值的最大值进行线性缩放（linearly scale according to max abs value）。
  - **Zero-point 量化**（zero-point）：确定零点偏移量（zero-point）与缩放因子（scale）进行仿射映射（finding zero-point and scale）。
- **面向神经网络权重的逐层量化方法**（Layer-wise quantization approaches for NN weights）
  - **AdaQuant**
  - **知识蒸馏量化**（KD）：**ZeroQuant**
  - **LLM.int8()**：针对常规通道采用 8-bit 量化、针对离群特征（outliers）保留 16-bit 精度的混合量化策略（mixed strategy for 8-bit quantization and 16-bit for outliers）。

---

### Slide 03 · 将数值量化为 Int8

![Slide 03：Absmax 与 Zero-point 两种 Int8 量化公式及数值映射示意图](/assets/slides/lec17-quantization2/slide-03.jpg)

**将数值量化为 Int8**（Quantize a Number to Int8），本页并列对比两种基础线性量化方法的公式与映射示意图：

- **Absmax 量化**（对称量化，左列）：

$$
\mathbf{X}_{\text{quant}} = \operatorname{round}\!\left(\frac{127}{\max |\mathbf{X}|} \cdot \mathbf{X}\right)
$$

$$
\mathbf{X}_{\text{dequant}} = \frac{\max |\mathbf{X}|}{127} \cdot \mathbf{X}_{\text{quant}}
$$

- **Zero-point 量化**（非对称仿射量化，右列）：

$$
\text{scale} = \frac{255}{\max(\mathbf{X}) - \min(\mathbf{X})}
$$

$$
\text{zeropoint} = -\operatorname{round}\!\big(\text{scale} \cdot \min(\mathbf{X})\big) - 128
$$

$$
\mathbf{X}_{\text{quant}} = \operatorname{round}\!\big(\text{scale} \cdot \mathbf{X} + \text{zeropoint}\big)
$$

$$
\mathbf{X}_{\text{dequant}} = \frac{\mathbf{X}_{\text{quant}} - \text{zeropoint}}{\text{scale}}
$$

- **下方数值映射示意图解析**（以输入区间 `[-3.0, 3.2]` 中的三个代表值 `-3.0`、`0.1`、`3.2` 为例）：
  - **左图（Absmax 量化）**：以最大绝对值 $\max |\mathbf{X}| = 3.2$ 为基准，将 `[-3.2, 3.2]` 对称映射到 `[-127, 127]`。输入值 `0.1` 经缩放 $\frac{127}{3.2} \times 0.1 \approx 3.97$ 后四舍五入映射为 `4`；端点 `-3.0` 与 `3.2` 位于映射后的对称区间内（原图蓝色边界箭头示意将输入分布范围线性拉伸至 `[-127, 127]`）。
  - **右图（Zero-point 量化）**：先按完整动态范围 $\text{scale} = \frac{255}{3.2 - (-3.0)} \approx 41.13$ 进行第一步缩放，输入 `-3.0`、`0.1`、`3.2` 分别映射到中间值 `-123`、`4`、`132`（原图右端中间值误标为 `-132`）；再通过第二步加上零点偏移 $\text{zeropoint} = -(-123) - 128 = -5$，将整个区间精确对齐到有符号 8 位整数完整范围 `[-128, 127]`，最终输出为 `-128`、`-1`、`127`。

---

## 二、GPTQ 核心思想与算法流程

### Slide 04 · GPTQ 目标定位

![Slide 04：GPTQ 目标页](/assets/slides/lec17-quantization2/slide-04.jpg)

**GPTQ**：

- **核心目标**（Goal）：面向超大规模语言模型（very large models）实现低比特量化，同时尽可能保持模型精度（while maintain accuracy）。

---

### Slide 05 · GPTQ 的核心思想

![Slide 05：GPTQ 核心思想与逐层重构目标公式](/assets/slides/lec17-quantization2/slide-05.jpg)

**GPTQ 的总体思路**（Overall idea of GPTQ）：

- **重新审视权重矩阵的逐层量化问题**（Revisit layer-wise quantization of weight matrices）：

$$
\arg\min_{\widehat{W}} \left\| W X - \widehat{W} X \right\|_2^2
$$

其中：
- $X$：当前层的输入校准数据矩阵，形状为 $d \times \text{Len}$（input data to current layer）；
- $W$：当前层的投影权重矩阵（projection matrix）；
- $\widehat{W}$：量化后的权重矩阵。

- **两大核心思想**（Key ideas）：
  1. **按列分块逐块量化**（Quantizes one column-block of weights at a time）：每次处理权重矩阵中的一组列（一个列块）。
  2. **动态更新未量化权重以补偿误差**（Updates all the not-yet-quantized weights, to **compensate for the error** incurred by quantizing a single weight）：每当对单个权重（或一列权重）执行量化后，立即按二阶误差公式调整其余尚未量化的权重，以抵消该量化步骤引入的输出重构误差。

- **页底参考文献脉络**：
  - *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. Frantar et al. ICLR 2023.
  - *Optimal Brain Surgeon and General Network Pruning* (1993)
  - *Optimal Brain Compression: A framework for accurate post-training quantization and pruning* (2022)

---

### Slide 06 · GPTQ 算法总览

![Slide 06：GPTQ 算法步骤总览](/assets/slides/lec17-quantization2/slide-06.jpg)

**GPTQ 算法总览**（GPTQ algorithm: Overview）：

1. **预计算海森逆矩阵的 Cholesky 分解**（Pre-compute Cholesky decomposition of the Hessian inverse for input data $X$ of current Linear layer）：基于当前线性层的输入数据 $X$，预先构造海森矩阵并计算其逆矩阵的 Cholesky 分解因子。
2. **按列分批迭代处理权重矩阵 $W$**（Iteratively handle one batch of columns of weight matrix $W$）：
   1. 使用舍入方法对当前列权重执行量化（quantize the weights using a rounding method）；
   2. 计算对应的量化舍入误差（calculates the rounding error）；
   3. 依据该误差更新当前列块内剩余的未量化权重（updates the weights in the column block accordingly）；
   4. 完成整个列块（batch）的处理后，汇总本块的误差矩阵，一次性更新权重矩阵中其余所有未量化权重（After processing the batch, it updates all remaining weights based on the block's errors）。

---

### Slide 07 · 预计算海森逆矩阵与 Cholesky 分解

![Slide 07：海森逆矩阵 Cholesky 预计算及其与权重矩阵分块的对应关系](/assets/slides/lec17-quantization2/slide-07.jpg)

**预计算海森逆矩阵并执行分解**（Pre-compute Hessian Inverse and Decompose）：

$$
G = \operatorname{Cholesky}\!\left(\left(2 X \cdot X^T + \lambda I\right)^{-1}\right)^T
$$

- **Cholesky 分解定义**：给定任意对称正定矩阵 $A$（symmetric positive-definite matrix），可唯一分解为下三角矩阵 $L$ 与其转置的乘积：

$$
A = L \cdot L^T
$$

对 $(2 X \cdot X^T + \lambda I)^{-1}$ 执行 Cholesky 分解得到下三角矩阵后取转置，即得到上三角矩阵 $G$（其中 $\lambda I$ 为阻尼项，用于确保矩阵正定可逆）。

- **真实大模型输入维度示例**（右侧标注）：
  - 在 **DeepSeek-V3** 中，输入张量 $X$ 的三维形状为 $\text{batch\_size} \times 128\text{k}\ (\text{len}) \times 7168\ (\text{dim})$；
  - 将序列与批次维度展平并转置后，得到二维输入矩阵形状为 $7168 \times (\text{bs} \times 128\text{k})$，因此海森矩阵 $2XX^T$ 的维度仅为 $7168 \times 7168$（与 token 总数无关）。

- **图示解析**（左侧双矩阵对照图）：
  - **左矩阵**：**Inverse Layer Hessian (Cholesky Form)**（海森逆矩阵的 Cholesky 上三角形式），在量化开始前**一次性预先计算**（computed initially）。左下角灰色区域为零，右上角蓝色阶梯区域存储上三角因子；黑色方框标出当前块对应的行区段，其中白色横条代表当前正在处理的列 $j$ 对应的那一行。
  - **右矩阵**：**Weight Matrix / Block**（权重矩阵及其分块），按块 $i$ 递归地逐列量化（block $i$ quantized recursively column-by-column）。
  - **底部图例**：浅橙色/深橙色代表**已量化权重**（quantized weights，分别表示先前已完成量化的块与当前块中已量化的列）；白色竖条代表当前正在量化的列；深蓝色/浅蓝色代表**待更新的未量化权重**（unquantized weights that are updated，分别表示当前块中剩余列与后续全部未量化列）。双向箭头表明左侧 Cholesky 矩阵的当前行与右侧权重矩阵当前块的逐列更新一一对应。

---

### Slide 08 · 分块量化与更新（步骤 1：量化当前列）

![Slide 08：GPTQ 分块量化与更新步骤 1 示意图](/assets/slides/lec17-quantization2/slide-08.jpg)

**GPTQ：分块量化与更新**（GPTQ: Block-wise Quantize and Update），以块大小 $B = 4$ 的权重矩阵 $W$ 为例（图中网格为 $8 \times 12$ 矩阵，分为左侧 4 列浅橙色**已量化块** `quantized block`、中间第 $i$ 列起的 4 列**当前块** `current block`，以及右侧 4 列蓝色**剩余浮点块** `remaining block (float)`；当前块内前 2 列为浅红已处理列，第 $j$ 列为白色**当前列** `current column`，其右侧 1 列为深红待更新列）：

1. **量化当前列的权重**（quantize the column's weights，例如量化至 `int8` 或 `int4`）：

$$
q_{:, j} = \operatorname{quant}\!\left(W_{:, j}\right)
$$

---

### Slide 09 · 分块量化与更新（步骤 2：计算舍入误差）

![Slide 09：GPTQ 分块量化与更新步骤 2 示意图](/assets/slides/lec17-quantization2/slide-09.jpg)

**GPTQ：分块量化与更新**（接续 Slide 08，块大小 $B = 4$，当前处理块起始列为 $i$、当前列为 $j$）：

1. **量化当前列的权重**（例如使用 `int8` 或 `int4`）：

$$
q_{:, j} = \operatorname{quant}\!\left(W_{:, j}\right)
$$

2. **计算经对角元归一化的舍入误差**（calculates the rounding error）：

$$
E_{:, j-i} = \frac{W_{:, j} - Q_{:, j}}{G_{j, j}}
$$

其中 $G$ 即预计算的海森逆矩阵 Cholesky 上三角因子：

$$
G = \operatorname{Cholesky}\!\left(\left(2 X \cdot X^T + \lambda I\right)^{-1}\right)^T
$$

误差向量写入当前块误差缓存矩阵 $E$ 的第 $j - i$ 列（相对块内偏移）。

---

### Slide 10 · 分块量化与更新（步骤 3：更新当前块内剩余权重）

![Slide 10：GPTQ 分块量化与更新步骤 3 示意图](/assets/slides/lec17-quantization2/slide-10.jpg)

**GPTQ：分块量化与更新**（接续 Slide 09，块大小 $B = 4$）：

1. **量化当前列的权重**（例如使用 `int8` 或 `int4`）：

$$
q_{:, j} = \operatorname{quant}\!\left(W_{:, j}\right)
$$

2. **计算舍入误差**：

$$
E_{:, j-i} = \frac{W_{:, j} - Q_{:, j}}{G_{j, j}}
$$

3. **更新当前列块内剩余的未量化权重**（updates the remaining weights in the column block，图中当前列 $j$ 右侧、块边界 $i+B$ 以内的深红色列）：

$$
W_{:, j:(i+B)} = W_{:, j:(i+B)} - E_{:, j-i} \cdot G_{j, j:(i+B)}
$$

通过外积操作仅更新当前块内尚未量化的列，而暂不触碰右侧蓝色剩余块，为后续矩阵乘批量更新做好准备。

---

### Slide 11 · 分块量化与更新（步骤 4：对剩余全部权重执行懒更新）

![Slide 11：GPTQ 懒批量更新其余权重步骤 4 示意图](/assets/slides/lec17-quantization2/slide-11.jpg)

**GPTQ：对其余权重执行懒更新**（GPTQ: Lazy-update for rest weights，接续 Slide 10，块大小 $B = 4$）：

1. **量化当前列的权重**（例如使用 `int8` 或 `int4`）：

$$
q_{:, j} = \operatorname{quant}\!\left(W_{:, j}\right)
$$

2. **计算舍入误差**：

$$
E_{:, j-i} = \frac{W_{:, j} - Q_{:, j}}{G_{j, j}}
$$

3. **更新当前列块内剩余的未量化权重**：

$$
W_{:, j:(i+B)} = W_{:, j:(i+B)} - E_{:, j-i} \cdot G_{j, j:(i+B)}
$$

**完成当前整个列块的计算后**（After compute the current block）：

4. **一次性更新所有剩余权重**（update all remaining weights，对应图中右侧全部蓝色浮点列）：

$$
W_{:, (i+B):} = W_{:, (i+B):} - E \cdot G_{i:(i+B), (i+B):}
$$

该步将当前块累积的误差矩阵 $E$（形状 $d_{\text{row}} \times B$）与 $G$ 对应子块（形状 $B \times (d_{\text{col}} - i - B)$）执行一次高计算强度的矩阵乘法（GEMM），一次性将补偿应用到后续所有未量化列。

---

### Slide 12 · GPTQ 完整算法伪代码

![Slide 12：GPTQ Algorithm 1 完整伪代码](/assets/slides/lec17-quantization2/slide-12.jpg)

**GPTQ 算法**（GPTQ Algorithm），下表与代码块完整还原原论文 **Algorithm 1**：给定海森逆矩阵 $\mathbf{H}^{-1} = (2\mathbf{X}\mathbf{X}^\top + \lambda \mathbf{I})^{-1}$ 与块大小 $B$，量化权重矩阵 $\mathbf{W}$。

```text
Algorithm 1: Quantize W given inverse Hessian H^{-1} = (2 X X^T + \lambda I)^{-1} and blocksize B.
------------------------------------------------------------------------------------------------
Q <- 0_{d_row x d_col}                                    // 量化后的输出权重矩阵 (quantized output)
E <- 0_{d_row x B}                                        // 当前块的量化误差缓存 (block quantization errors)
H^{-1} <- Cholesky(H^{-1})^T                              // 海森逆矩阵信息 (即前几页中的矩阵 G)
for i = 0, B, 2B, ... do
    for j = i, ..., i + B - 1 do
        Q_{:, j} <- quant(W_{:, j})                       // 量化第 j 列权重 (quantize column)
        E_{:, j-i} <- (W_{:, j} - Q_{:, j}) / [H^{-1}]_{jj}  // 计算归一化量化误差 (quantization error)
        W_{:, j:(i+B)} <- W_{:, j:(i+B)} - E_{:, j-i} * H^{-1}_{j, j:(i+B)}  // 更新当前块内权重 (update weights in block)
    end for
    W_{:, (i+B):} <- W_{:, (i+B):} - E * H^{-1}_{i:(i+B), (i+B):}            // 懒批量更新所有剩余权重 (update all remaining weights)
end for
```

> 图中红字批注：`H^{-1} <- Cholesky(H^{-1})^T` 即对应前面 Slides 07–11 中记作 $G$ 的矩阵（`=G in previous slides`）。

---

## 三、理论溯源：从 OBS、OBQ 到 GPTQ 的加速演进

### Slide 13 · 为什么 GPTQ 能够奏效？

![Slide 13：GPTQ 有效的三大理论支柱](/assets/slides/lec17-quantization2/slide-13.jpg)

**为什么 GPTQ 有效？**（Why GPTQ works?）：

- **单权重误差补偿源于 OBS**：对权重矩阵 $W$ 中单个权重进行量化时的最优补偿问题，可借助**最优脑外科医生方法**（Optimal Brain Surgeon, OBS）求解；
  - $\rightarrow$ 推广到同一列的所有行同步处理，即可实现**按列更新权重**（We can update one column of weights）。
- **海森逆矩阵的高效迭代更新源于 OBQ**：在逐步消除已量化变量时，海森逆矩阵无需重复求逆，可利用**最优脑量化方法**（Optimal Brain Quantization, OBQ）进行高效的秩一更新（rank-1 update）；
  - $\rightarrow$ 进一步转化为**使用 Cholesky 分解进行一次性预计算**（Using Cholesky to pre-compute）。
- **访存瓶颈通过懒批量更新化解**：在计算出舍入误差后，对剩余权重的更新可以采用**分批与延迟（懒更新）方式**完成（Updating weights after calculating rounding errors can be done in batch and lazy-fashion），大幅提升 GPU 计算利用率。

---

### Slide 14 · 最优脑外科医生（OBS）

![Slide 14：Optimal Brain Surgeon 公式与复杂度瓶颈](/assets/slides/lec17-quantization2/slide-14.jpg)

**最优脑外科医生**（Optimal Brain Surgeon, OBS）：

- 利用二阶泰勒展开近似（Taylor approximation），在权重矩阵 $W$ 中寻找移除（置零）后导致损失增幅最小的单个最优权重，同时求出其余权重用于补偿损失的最优更新量。
- 带来最小损失增幅的待剪枝权重 $\omega_p$，以及其余权重对应的最优补偿更新量 $\delta_p$ 分别为：

$$
\omega_p = \arg\min_{\omega_p} \frac{\omega_p^2}{[H^{-1}]_{pp}}, \qquad \delta_p = -\frac{\omega_p}{[H^{-1}]_{pp}} \cdot H^{-1}_{:, p}
$$

- 在 Transformer 架构中，$\omega_p$ 可以是 LayerNorm、FFN 或 MHA 中的任意权重（In transformers, $\omega_p$ could potentially be LayerNorm/FFN/MHA weights）。
- **计算与存储瓶颈**：
  - $H$ 是 $d \times d$ 维的海森矩阵，其中总参数量 $d = d_{\text{row}} \cdot d_{\text{col}}$，存储与计算代价极其高昂（expensive to store and compute with）。
  - 在 $O(d)$ 次剪枝迭代中，每一步都需要更新并对 $H$ 求逆，单步复杂度为 $\Theta(d^3)$，导致总运行时间高达 $O(d^4)$，效率过低而无法直接应用于大模型（Total runtime $O(d^4)$ is too inefficient）。

---

### Slide 15 · 最优脑量化（OBQ）：贪心迭代量化

![Slide 15：Optimal Brain Quantization 贪心单权重量化公式与流程示意图](/assets/slides/lec17-quantization2/slide-15.jpg)

**最优脑量化**（Optimal Brain Quantization, OBQ）：

- OBQ 在每一步中贪心地挑选最优的待量化权重 $W_q$，同时计算对其余所有尚未量化权重集合 $F$ 的补偿更新量 $\delta_F$（OBQ picks the greedy optimal weight $W_q$ to quantize next, along with the update $\delta_F$ to all remaining unquantized weights $F$）：

$$
w_q = \arg\min_{w_q} \frac{\big(\operatorname{quant}(w_q) - w_q\big)^2}{[H_F^{-1}]_{pp}}, \qquad \delta_F = -\frac{w_q - \operatorname{quant}(w_q)}{[H_F^{-1}]_{pp}} \cdot \left(H_F^{-1}\right)_{:, q}
$$

（图中红色箭头标注：$w_q$ 为**全精度权重** `full-precision`，$\delta_F$ 为对应的**权重更新量** `update`；公式分母中下标 $p$ 对应当前候选权重索引 $q$，原论文写作 $[H_F^{-1}]_{qq}$。）

- **迭代过程**：重复上述贪心选择与补偿更新过程，直至所有权重全部量化完毕（quantizes weights iteratively until all weights are quantized）。
- **海森矩阵形式**：对于逐层二次重构目标 $\|WX - \widehat{W}X\|_2^2$，其海森矩阵具有精确解析形式：

$$
H = 2 X X^T
$$

- **右下角示意图解析**（来自 OBC 论文的按行压缩流程）：
  - 将稠密权重矩阵（`Dense Weight`）拆分为独立的行向量（`Weight Rows`），对每一行分别独立计算剪枝/量化轨迹（`Pruning Traces`）与对应的损失变化（`Loss Changes`），再汇总形成全局掩码（`Global Mask`）并得到压缩后的权重矩阵（`Pruned Weight`）。
  - 图示上下两条弧线分别展示了两种时空权衡模式：上方为**更少计算**（`Less compute: load stored trace elements`，直接加载缓存的轨迹元素），下方为**更少显存**（`Less memory: resolve not pruned weights`，按需重新求解未被移除的权重）。

---

### Slide 16 · 最优脑量化（OBQ）：按行分解与高效求逆

![Slide 16：OBQ 按行分解公式与高斯消元式秩一逆矩阵更新](/assets/slides/lec17-quantization2/slide-16.jpg)

**最优脑量化**（Optimal Brain Quantization）通过两项关键优化大幅降低 OBS 复杂度：

1. **按行分解**（Row wise decomposition）：OBQ 将 OBS 独立应用于权重矩阵的每一行：

$$
\sum_{i=1}^{d_{\text{row}}} \left\| W_{i,:} X - \widehat{W}_{i,:} X \right\|_2^2
$$

不同行之间不存在海森交叉项（No Hessian interaction between different rows），因此不必维护庞大的 $(d_{\text{row}} d_{\text{col}}) \times (d_{\text{row}} d_{\text{col}})$ 联合海森矩阵，只需为 $d_{\text{row}}$ 行中的每一行各自维护一个 $d_{\text{col}} \times d_{\text{col}}$ 的独立海森矩阵 $H$。

2. **高效求逆**（Efficient inverse）：通过单步高斯消元式的秩一更新，在移除已量化权重 $q$ 对应的行与列时直接更新逆矩阵，而无需重新执行 $O(d_{\text{col}}^3)$ 的矩阵求逆：

$$
\mathbf{H}_{-q}^{-1} = \left( \mathbf{H}^{-1} - \frac{1}{[\mathbf{H}^{-1}]_{qq}} \mathbf{H}_{:, q}^{-1} \mathbf{H}_{q, :}^{-1} \right)_{-p}
$$

（注：式末下标 $-p$ 在原论文推导中表示删去刚完成量化的第 $q$ 行与第 $q$ 列。）该优化将整体时间复杂度降至 $O(d_{\text{row}} \cdot d_{\text{col}}^3)$，空间复杂度降至 $O(d_{\text{col}}^2)$。

---

### Slide 17 · 基于 OBQ 的高效按列更新

![Slide 17：固定统一量化顺序实现按列共享海森逆矩阵更新](/assets/slides/lec17-quantization2/slide-17.jpg)

**利用 OBQ 实现高效的按列更新**（Column Update using OBQ is efficient）：

- **所有行采用相同的量化顺序**（Quantize all rows of **weights in same order**）：
  - $\rightarrow$ 转化为**按列更新**（column-wise update）。
- **所有行共享同一个 $H_F^{-1}$**：由于集合 $F$（尚未量化的列索引集合）在所有行中保持同步，而海森矩阵 $H_F = 2 X_F X_F^T$ 仅取决于该层的输入 $X_F$，对权重矩阵的所有行完全相同，因此 $F$ 与 $H_F^{-1}$ 在所有行之间始终一致（$F$ and $H_F^{-1}$ are always the same for all rows as $H_F$ depends only on the layer inputs $X_F$, which are the same for all rows）。
- **海森逆矩阵更新次数缩减 $d_{\text{row}}$ 倍**：只需对 $H_F^{-1}$ 执行 $d_{\text{col}}$ 次更新（每列一次），而不必像 OBQ 那样执行 $d_{\text{row}} \cdot d_{\text{col}}$ 次更新（每个权重一次）。
- **复杂度飞跃**：总运行时间从 $O(d_{\text{row}} \cdot d_{\text{col}}^3)$ 大幅降至：

$$
O\!\left(\max\!\left(d_{\text{row}} \cdot d_{\text{col}}^2,\ d_{\text{col}}^3\right)\right)
$$

- **右侧图示**：与 Slide 07 相同的 Cholesky 海森逆矩阵与权重矩阵分块对照图，说明所有行共享同一份初始预计算的上三角海森逆矩阵因子，从而按列推进整个块的量化与更新。

---

### Slide 18 · OBQ 任意量化顺序的关键洞察

![Slide 18：为何可以放弃 OBQ 贪心顺序改用任意固定顺序](/assets/slides/lec17-quantization2/slide-18.jpg)

**关于 OBQ 任意更新顺序的洞察**（Insight of Arbitrary Update Order for OBQ）：

- 原版 OBQ 依据每个权重对应的量化误差大小，按特定的贪心顺序依次量化权重（OBQ quantizes weights in a specific order defined by the corresponding errors）。
- **核心发现**：在大规模模型中，严格按贪心误差顺序量化相比**按任意固定顺序**量化，带来的精度提升通常非常有限（Improvement over quantizing the weights in arbitrary order is generally small）。原因在于：
  - 虽然固定顺序会提前量化某些单点误差较大的权重，但这一劣势会被量化流程后期的权重所抵消（quantized weights with large individual error is balanced out by those weights towards the end of the process）；
  - 在贪心策略下，误差最大的权重会被拖到最后才量化，此时几乎没有剩余的未量化权重可供调整以补偿这些巨大的误差（few other unquantized weights can be adjusted for compensation）。

- **页底出处**：*GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. Frantar et al. ICLR 2023.

---

### Slide 19 · 懒批量更新（Lazy Batch Updates）

![Slide 19：懒批量更新动机、核心观察与矩阵乘法更新公式](/assets/slides/lec17-quantization2/slide-19.jpg)

**懒批量更新**（Lazy Batch Updates）：

- **朴素按列更新在实际硬件上并不快**（Naïve column update is not fast in practice）：
  - **计算访存比过低**（**low compute-to-memory-access ratio**）：每量化一列就要对庞大的剩余权重矩阵执行一次低算术强度的秩一更新（读写整个矩阵却只做少量乘加运算）；
  - 无法充分发挥 GPU 的算力（cannot highly utilize GPUs compute），性能严重受限于显存带宽。
- **关键观察**（Observation）：
  - 对第 $i$ 列权重做出的舍入量化决策，**仅受作用于该列本身的更新影响**（Rounding decisions for col $i$ only affected by updates on this col）；
  - 在处理当前列时，对更靠后列的权重更新暂时无关紧要（Updates to later columns are irrelevant at this point in the process），完全可以推迟到当前块全部处理完毕后再统一应用。
- **高效批量更新公式**（Efficient update）：

$$
W_{:, (i+B):} = W_{:, (i+B):} - E \cdot G_{i:(i+B), (i+B):}
$$

- **右侧图示解析**：红色圆角方框圈出权重矩阵中当前正在处理的列块（block $i$），块内逐列实时更新以保证量化决策与逐列算法完全等价；块外右侧所有未量化列则暂缓更新，待该块结束后由上述矩阵-矩阵乘法（BLAS3 GEMM）一次性批量完成，大幅提升计算访存比与 GPU 利用率。

---

### Slide 20 · Cholesky 预计算与数值稳定性

![Slide 20：Cholesky 预计算解决大模型尺度下海森逆矩阵数值不稳定问题](/assets/slides/lec17-quantization2/slide-20.jpg)

**Cholesky 预计算**（Cholesky Pre-computation）：

- **大规模下的数值不稳定性问题**：在 LLM 规模（数千至上万维矩阵）下，**数值误差会演变为严重问题**（**Numerical inaccuracies, can become a major problem** at the scale of LLMs）。
- 经过数千次连续的秩一减法迭代更新后，舍入误差不断累积，可能导致 $H_F^{-1}$ 丧失正定性而变为**不定矩阵**（$H_F^{-1}$ can become indefinite），进而引发权重更新发散、量化彻底崩溃。
- **核心数学观察**（Observation）：
  - 当从剩余未量化集合 $F_q$ 中量化权重 $q$ 时，算法唯一需要从 $H_{F_q}^{-1}$ 中读取的信息，**仅仅是第 $q$ 行从主对角元素开始的右半部分元素**（Only information required from $H_{F_q}^{-1}$ when quantizing weight $q$ from unquantized $F_q$, are the elements in row $q$ starting with the diagonal）。
  - 这些行向量恰好在数学上等价于对原始 $H^{-1}$ 执行 Cholesky 分解所得到的上三角矩阵对应行（逐列高斯消元的过程与 Cholesky 分解完全一致）。
- **工程实现**：GPTQ 直接调用高度优化且数值稳定的 **Cholesky 内核**（**Cholesky kernels**），在量化开始前一次性预计算好来自 $H^{-1}$ 的全部所需信息，同时不会带来任何显著的额外显存开销（without any significant increase in memory consumption）。
- **右侧图示解析**：红色方框圈出左侧 `Inverse Layer Hessian (Cholesky Form)` 上三角矩阵中与当前块对应的行区段，直观展示块内每一步只需读取对应行的对角元及其右侧元素。

---

## 四、GPTQ 实验评估与性能分析

### Slide 21 · 评估 GPTQ 有效性的五个核心问题

![Slide 21：GPTQ 实验评估的五个核心研究问题](/assets/slides/lec17-quantization2/slide-21.jpg)

**检验 GPTQ 的有效性**（Examine Effectiveness of GPTQ），后续实验围绕以下五个核心问题展开：

1. 与高精度但计算昂贵的量化方法相比，GPTQ 在小模型上的表现如何？（How is GPT-Q's perf on small models compared with accurate-but-expensive methods?）
2. GPTQ 的量化耗时如何随模型规模扩展？（How does GPT-Q's quantization time scale with model size?）
3. 与最近邻舍入方法（Round-to-nearest, RTN）相比，GPTQ 在大语言模型上的表现如何？（How is GPT-Q's perf on large models compared with Round-to-nearest methods?）
4. GPTQ 在实际应用中如何实现模型推理加速？（How does GPT-Q speed up model inference in practical applications?）
5. GPTQ 在极端的 2-bit 量化场景下是否依然有效？（Does GPT-Q even work for extreme 2-bit quantization?）

---

### Slide 22 · 量化实验设置

![Slide 22：GPTQ 量化实验设置说明](/assets/slides/lec17-quantization2/slide-22.jpg)

**量化实验设置**（Quantization Experiment Setup）：

- **无任务偏向的校准数据**：从通用语料库 **C4**（C-4 dataset）中随机采样校准数据，确保 GPTQ 保持任务无关性（not task-aware），不依赖下游评测集分布。
- **量化格式**：采用标准的**逐行均匀非对称量化**（Standard uniform per-row asymmetric quantization），量化网格直接由每行权重的最小-最大值（min-max grid）确定。
- **逐块顺序校准**：以每个 Transformer 块（包含 6 个线性层）为单位依次执行量化，当前块的校准输入 $X$ 直接取自**上一个已量化 Transformer 块的输出**（Quantize on each transformer block (6 layers), with input $X$ from last quantized block output），从而让后续层的误差补偿能够感知前序层累积的量化误差。

---

### Slide 23 · 实际应用中的模型推理加速效果

![Slide 23：OPT-175B 在 A6000 与 A100 上的 FP16 与 GPTQ 3-bit 推理延迟及显存卡数对比表](/assets/slides/lec17-quantization2/slide-23.jpg)

**GPTQ 在实际应用中如何加速模型推理？**（How does GPT-Q speed up model inference in practical applications?）

在 **OPT-175B** 模型（原图写作 `OPT-175B mode`，采用流水线并行实测，Measured with pipeline parallelism）上的单 token 生成延迟与 GPU 数量对比：

| GPU 型号 | FP16 延迟 | GPTQ 3-bit 延迟 | 端到端加速比（Speedup） | 所需 GPU 数量缩减（GPU reduction） |
| :--- | :--- | :--- | :--- | :--- |
| **A6000 – 48GB** | 589 ms | 130 ms | **4.53×** | **8 张 $\rightarrow$ 2 张** |
| **A100 – 80GB** | 230 ms | 71 ms | **3.24×** | **5 张 $\rightarrow$ 1 张** |

- **加速机理分析**：单批次推理（Single-batch inference）由于核心算子为矩阵-向量乘（GEMV），本质上属于**显存带宽受限**（memory-bound）型负载。尽管低比特权重在计算前需要即时反量化（dequantization）并消耗额外算力，但定制内核大幅减少了从显存读取权重的数据搬运量，并减少了跨卡通信需求，因此显著缩短了端到端推理时间（reduces e2e time）。

---

### Slide 24 · 大模型对比 RTN：OPT 系列 4-bit 量化困惑度

![Slide 24：OPT 全系列模型 4-bit 量化下 RTN、GPTQ 与未量化模型的困惑度曲线对比](/assets/slides/lec17-quantization2/slide-24.jpg)

**与最近邻舍入方法（RTN）相比，GPTQ 在大模型上的表现如何？**（4-bit 量化对比）

**图表解析**：标题为 *Perplexity with 4-bit quantization on OPT*（OPT 模型 4-bit 量化困惑度，纵轴 Perplexity 范围 `0`–`120`，越低越好；横轴为 9 个模型规模：`125M`、`350M`、`1.3B`、`2.7B`、`6.7B`、`13B`、`30B`、`66B`、`175B`），对比三条折线：
- **深蓝色折线（RTN-4bit）**：在 `125M`（约 37）与 `1.3B`（骤升至约 48）处出现明显精度退化；在 `66B` 模型上发生灾难性崩溃，困惑度飙升至约 **110**（而未量化基线仅不到 10）。
- **橙色折线（GPTQ-4bit）**：在全尺寸范围内几乎与未量化基线完全重合；仅在最小的 `125M`（约 31 vs 27）和 `350M` 处有极其轻微的差距，从 `1.3B` 到 `175B` 与绿色基线贴合度极高，在 `66B` 与 `175B` 上实现了接近无损的 4-bit 压缩。
- **绿色折线（Unquantized）**：未量化 FP16 基线，困惑度随模型规模增大从约 27 平滑下降至 `175B` 的约 8.3。

---

### Slide 25 · 大模型对比 RTN：OPT 系列 3-bit 量化困惑度

![Slide 25：OPT 全系列模型 3-bit 量化下 RTN、GPTQ 与未量化模型的困惑度曲线对比](/assets/slides/lec17-quantization2/slide-25.jpg)

**与最近邻舍入方法（RTN）相比，GPTQ 在大模型上的表现如何？**（3-bit 量化对比）

**图表解析**：标题为 *Perplexity with 3-bit quantization on OPT*（OPT 模型 3-bit 量化困惑度，纵轴 Perplexity 采用科学计数法，范围 `0.00E+00` 至 `1.80E+04`；横轴同样覆盖 `125M` 至 `175B` 的 9 个模型规模）：
- **深蓝色折线（RTN-3bit）**：在 3-bit 下彻底失效，除 `350M` 外几乎所有规模的困惑度均发散至数千乃至上万——`125M` 约 `1.3E+03`，`1.3B` 飙升至约 `1.3E+04`，`2.7B` 达到峰值约 `1.6E+04`，`6.7B` 约 `5.8E+03`，`13B` 约 `3.4E+03`，`30B` 约 `1.6E+03`，`66B` 约 `6.1E+03`，`175B` 约 `7.3E+03`，模型输出完全失去语言能力。
- **橙色折线（GPTQ-3bit）与绿色折线（Unquantized）**：在纵轴万级量程下几乎完全重合于底部水平线（困惑度均维持在个位数至数十量级），表明 GPTQ 即使压缩至 3-bit 仍能在超大规模模型上保持极高的语言建模精度。

---

### Slide 26 · 量化耗时随模型规模的扩展性

![Slide 26：单张 A100 上 GPTQ 量化 OPT 与 BLOOM 的耗时随参数量线性增长曲线及 ZeroQuant-LKD 对比](/assets/slides/lec17-quantization2/slide-26.jpg)

**GPTQ 的量化耗时如何随模型规模扩展？**（How does GPT-Q's quantization time scale with model size?）

- **测试条件**（页底注释）：`* Measured on single A100`（全部数据均在单张 NVIDIA A100 GPU 上实测）。
- **左侧折线图（GPT-Q）**：横轴为模型参数量 `Model size (B)`（`0` 至 `200B`），纵轴为量化耗时 `Quantization time (h)`（`0` 至 `4.5` 小时），展示两条近似完美的线性增长曲线：
  - **深蓝色折线（OPT 系列）**：从数十亿参数不足 0.5 小时线性增长至 **OPT-175B 约 4.2 小时**（例如 30B 约 0.75 小时，66B 约 1.6 小时）。
  - **橙色折线（BLOOM 系列）**：同样呈线性扩展，**BLOOM-176B 仅需约 3.8 小时**即可在单卡 A100 上完成全模型量化。
- **右侧基线对比（ZeroQuant-LKD）**：
  - 仅量化一个 **1.3B 模型就需要 3 小时**（`1.3B model - 3h`），耗时与 GPTQ 量化百倍规模（175B）的模型相当，凸显了 GPTQ 在百亿至千亿参数量级上的巨大效率优势。

---

### Slide 27 · 极端 2-bit 量化的表现

![Slide 27：OPT-175B 与 BLOOM 在 2-bit 分组量化（g128/g64/g32）与 FP16、3-bit 的困惑度柱状对比图](/assets/slides/lec17-quantization2/slide-27.jpg)

**GPTQ 在极端的 2-bit 量化下是否依然有效？**（Does GPT-Q even work for extreme 2-bit quantization?）

**图表解析**：标题为 *Perplexity with 2-bit quantization*（纵轴 Perplexity 范围 `7` 至 `10`，越低越好），并列对比 **OPT-175B**（左组）与 **BLOOM**（右组，176B）在五种配置下的困惑度：

| 配置（图例） | 说明 | OPT-175B 困惑度（约值） | BLOOM 困惑度（约值） |
| :--- | :--- | :--- | :--- |
| **FP16**（深蓝） | 未量化半精度基线 | ~8.34 | ~8.11 |
| **g128**（橙色） | GPTQ 2-bit，分组大小 128 | ~9.58 | ~9.55 |
| **g64**（深绿） | GPTQ 2-bit，分组大小 64 | ~9.18 | ~9.16 |
| **g32**（浅蓝） | GPTQ 2-bit，分组大小 32 | ~8.94 | ~8.83 |
| **3-bit**（紫色） | GPTQ 3-bit（无分组） | ~8.68 | ~8.64 |

- **核心结论**：结合细粒度分组量化（如 `group_size = 128 / 64 / 32`）后，GPTQ 在极端 2-bit 精度下依然保持可用且合理的困惑度，且分组越细（`g128` $\rightarrow$ `g64` $\rightarrow$ `g32`），困惑度越接近 3-bit 与 FP16 基线。

---

### Slide 28 · 小模型上与高精度高开销方法的对比

![Slide 28：ResNet-18 与 ResNet-50 在 4-bit 和 3-bit 下 GPTQ 与 AdaRound、AdaQuant、BRECQ、OBQ 的精度柱状对比图](/assets/slides/lec17-quantization2/slide-28.jpg)

**与高精度但高开销的方法相比，GPTQ 在小模型上的表现如何？**（How is GPT-Q's perf on small models compared with accurate-but-expensive methods?）

**图表解析**：标题为 *Small model perf*（纵轴为 ImageNet 分类 Top-1 准确率，范围 `0` 至 `80`，越高越好），横向对比四个基准设置：`RN18-4bit`、`RN18-3bit`、`RN50-4bit`、`RN50-3bit`（即 ResNet-18 与 ResNet-50 的 4-bit 与 3-bit 量化），每组包含六根柱子（从左至右依次为 **AdaRound** 深蓝、**AdaQuant** 橙色、**BRECQ** 深绿、**OBQ** 浅蓝、**GPTQ** 紫色、**Unquantized** 浅绿）：

- **4-bit 设置（RN18-4bit / RN50-4bit）**：所有方法均非常接近未量化基线（ResNet-18 约 69.8%，ResNet-50 约 76.1%），GPTQ 与 AdaRound、BRECQ、OBQ 精度几乎持平，且略高于 AdaQuant。
- **3-bit 设置（RN18-3bit / RN50-3bit）**：
  - 图底部蓝色箭头特别指向 **AdaQuant** 并标注为**此前最快的方法**（`Fastest prior method`），但它在 3-bit 下精度出现明显滑坡（RN18-3bit 跌破 60%，RN50-3bit 跌至约 65%）。
  - 相比之下，**GPTQ** 在保持极高量化速度的同时，3-bit 准确率稳居 68%（RN18）与 75%（RN50）左右，显著超越 AdaQuant，并与耗时昂贵的 AdaRound、BRECQ、OBQ 处于同一精度梯队。

---

## 五、工程实现与 AutoGPTQ 工具链

### Slide 29 · GPTQ for LLaMA 开源代码仓库

![Slide 29：GPTQ-for-LLaMa 开源实现链接](/assets/slides/lec17-quantization2/slide-29.jpg)

**GPTQ for LLaMA** 开源参考实现：

- 项目仓库地址：[https://github.com/qwopqwop200/GPTQ-for-LLaMa/](https://github.com/qwopqwop200/GPTQ-for-LLaMa/)
- GPTQ 核心算法源码路径：
  - [https://github.com/qwopqwop200/GPTQ-for-LLaMa/blob/triton/gptq.py](https://github.com/qwopqwop200/GPTQ-for-LLaMa/blob/triton/gptq.py)

---

### Slide 30 · 代码解析：GPTQ 初始化

![Slide 30：GPTQ 类初始化方法源码截图与要点说明](/assets/slides/lec17-quantization2/slide-30.jpg)

**GPTQ：初始化**（GPTQ: Initialization），左侧展示 `gptq.py` 中 `__init__` 方法的完整源码（红框高亮了两处关键操作）：

```python
def __init__(self, layer):
    self.layer = layer
    self.dev = self.layer.weight.device
    W = layer.weight.data.clone()
    if isinstance(self.layer, nn.Conv2d):
        W = W.flatten(1)
    if isinstance(self.layer, transformers.Conv1D):
        W = W.t()
    self.rows = W.shape[0]
    self.columns = W.shape[1]
    self.H = torch.zeros((self.columns, self.columns), device=self.dev)
    self.nsamples = 0
```

右侧核心要点：
- **对输入层的权重执行形状重塑**（Reshape weights from the input layer，对应第一个红框）：
  - 若为 `nn.Conv2d`，将卷积核从第 1 维起展平为二维矩阵（`W.flatten(1)`）；
  - 若为 Hugging Face 的 `transformers.Conv1D`（如 GPT-2 所用），对其权重执行转置（`W.t()`），统一规范为 `(out_features, in_features)` 即 `(rows, columns)` 布局。
- **初始化海森矩阵**（Initialize Hessian matrix，对应第二个红框）：在权重所在设备上分配全零张量 `self.H`，形状为 `(self.columns, self.columns)`，并将已累计样本数 `self.nsamples` 置零。

---

### Slide 31 · 代码解析：海森矩阵增量更新

![Slide 31：add_batch 方法增量更新海森矩阵源码截图与要点说明](/assets/slides/lec17-quantization2/slide-31.jpg)

**GPTQ：海森矩阵更新**（GPTQ: Hessian Matrix Update），左侧展示 `add_batch` 方法源码（红框高亮在线滑动平均缩放行）：

```python
def add_batch(self, inp, out):
    if len(inp.shape) == 2:
        inp = inp.unsqueeze(0)
    tmp = inp.shape[0]
    if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp.t()
    if isinstance(self.layer, nn.Conv2d):
        unfold = nn.Unfold(
            self.layer.kernel_size,
            dilation=self.layer.dilation,
            padding=self.layer.padding,
            stride=self.layer.stride
        )
        inp = unfold(inp)
        inp = inp.permute([1, 0, 2])
        inp = inp.flatten(1)
    self.H *= self.nsamples / (self.nsamples + tmp)
    self.nsamples += tmp
    # inp = inp.float()
    inp = math.sqrt(2 / self.nsamples) * inp.float()
    # self.H += 2 / self.nsamples * inp.matmul(inp.t())
    self.H += inp.matmul(inp.t())
```

右侧核心要点：
- **使用新批次的输入/输出对更新海森矩阵**（Update Hessian matrix with information from a new batch of the input and output pairs）：
  - 根据层类型（`nn.Linear`、`transformers.Conv1D` 或通过 `nn.Unfold` 展开的 `nn.Conv2d`）将输入特征统一整理为 `(in_features, num_tokens)` 矩阵；
  - 红框所示 `self.H *= self.nsamples / (self.nsamples + tmp)` 先对历史海森均值按新旧样本数比例重加权，再将新批次输入乘以 $\sqrt{2 / \text{nsamples}}$ 并累加外积 `inp.matmul(inp.t())`，从而以固定显存增量式计算出精确的平均海森矩阵 $H = \frac{2}{N} X X^T$，无需一次性在显存中缓存所有校准样本。

---

### Slide 32 · 代码解析：懒批量更新（分块遍历与分组参数）

![Slide 32：GPTQ 懒批量更新外层分块循环与分组量化参数更新源码截图](/assets/slides/lec17-quantization2/slide-32.jpg)

**GPTQ：懒批量更新**（GPTQ: Lazy Batch-Update，第 1 部分），左侧展示主循环前半段源码（红框高亮分组量化参数更新逻辑）：

```python
for i1 in range(0, self.columns, blocksize):
    i2 = min(i1 + blocksize, self.columns)
    count = i2 - i1

    W1 = W[:, i1:i2].clone()
    Q1 = torch.zeros_like(W1)
    Err1 = torch.zeros_like(W1)
    Losses1 = torch.zeros_like(W1)
    Hinv1 = Hinv[i1:i2, i1:i2]

    for i in range(count):
        w = W1[:, i]
        d = Hinv1[i, i]

        if groupsize != -1:
            if not static_groups:
                if (i1 + i) % groupsize == 0:
                    self.quantizer.find_params(W[:, (i1 + i):(i1 + i + groupsize)], weight=True)
            else:
                idx = i1 + i
                if actorder:
                    idx = perm[idx]
                self.quantizer = groups[idx // groupsize]
```

右侧核心要点：
- **按块处理权重矩阵 $W$**（Processes weight matrix $W$ in blocks）：外层循环以步长 `blocksize` 切分列区间 `[i1, i2)`，提取当前权重子块 `W1` 和海森逆子块 `Hinv1`，并初始化块内量化输出 `Q1`、误差缓存 `Err1` 与损失缓存 `Losses1`。
- **依据分组大小与静态分组配置按条件更新量化参数**（Updates quantization parameters conditionally based on group size and static grouping settings，对应红框代码）：
  - 当启用分组量化（`groupsize != -1`）且未启用静态分组（`not static_groups`）时，每当到达分组边界 `(i1 + i) % groupsize == 0`，实时基于当前更新后的权重切片调用 `find_params` 重新计算该组的缩放因子与零点；
  - 若启用 `static_groups`，则直接按列索引（启用 `actorder` 激活排序时经置换表 `perm[idx]` 映射）查表获取预先算好的量化器 `groups[idx // groupsize]`。

---

### Slide 33 · 代码解析：懒批量更新（量化误差计算与权重补偿）

![Slide 33：GPTQ 懒批量更新内层量化误差计算、块内更新与块外批量更新源码截图](/assets/slides/lec17-quantization2/slide-33.jpg)

**GPTQ：懒批量更新**（GPTQ: Lazy Batch-Update，第 2 部分，紧接 Slide 32 的循环体），左侧展示量化执行、块内实时更新及块外懒批量更新源码（两个红框分别高亮量化调用与块内权重更新）：

```python
        q = quantize(
            w.unsqueeze(1), self.quantizer.scale, self.quantizer.zero, self.quantizer.maxq
        ).flatten()
        Q1[:, i] = q
        Losses1[:, i] = (w - q) ** 2 / d ** 2

        err1 = (w - q) / d
        W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
        Err1[:, i] = err1

    Q[:, i1:i2] = Q1
    Losses[:, i1:i2] = Losses1 / 2

    W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
```

右侧核心要点：
- **对权重应用量化函数并计算量化损失**（Applies quantization function `quantize` to weights and computes the loss due to quantization，对应上方红框）：将当前列权重 `w` 使用当前组参数量化得到 `q`，写入 `Q1[:, i]`，并计算该列带来的二阶损失项 `(w - q) ** 2 / d ** 2`。
- **根据量化误差调整剩余权重以最小化总误差**（Adjusts remaining block weights based on quantization error to minimize the overall error，对应下方红框及循环末尾）：
  - 计算归一化误差 `err1 = (w - q) / d`，通过外积 `err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))` 立即补偿当前块内剩余列 `W1[:, i:]`，同时将 `err1` 存入块误差矩阵 `Err1`；
  - 内层循环结束后，将 `Q1` 与 `Losses1 / 2` 写回全局矩阵，并执行最底行的懒批量更新 `W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])`，以单次矩阵乘法一次性补偿后续所有未量化列。

---

### Slide 34 · 代码解析：Cholesky 逆矩阵重构

![Slide 34：GPTQ 阻尼项施加与 Cholesky 分解求逆源码截图与要点说明](/assets/slides/lec17-quantization2/slide-34.jpg)

**GPTQ：Cholesky 重构**（GPTQ: Cholesky Reformulation），左侧展示海森矩阵阻尼与 Cholesky 预计算源码：

```python
damp = percdamp * torch.mean(torch.diag(H))
diag = torch.arange(self.columns, device=self.dev)
H[diag, diag] += damp
H = torch.linalg.cholesky(H)
H = torch.cholesky_inverse(H)
H = torch.linalg.cholesky(H, upper=True)
Hinv = H
```

右侧核心要点：
- **对海森矩阵主对角线施加阻尼项**（Applies damping to the Hessian matrix diagonals）：按对角线均值的固定比例 `percdamp` 计算阻尼量 `damp` 并加至主对角元素，防止奇异矩阵导致分解失败。
- **执行 Cholesky 分解与求逆**（Performs Cholesky decomposition and inversion）：先调用 `torch.linalg.cholesky(H)` 分解 $H = L L^T$，再调用 `torch.cholesky_inverse(H)` 数值稳定地求得 $H^{-1}$。
- **将海森逆矩阵转化为上三角 Cholesky 因子**（Transforms the Hessian into its inverse）：调用 `torch.linalg.cholesky(H, upper=True)` 计算上三角矩阵 $G = \operatorname{Cholesky}(H^{-1})^T$ 并赋给 `Hinv`，供后续懒批量更新直接索引使用。

---

### Slide 35 · AutoGPTQ 实战工具代码示例

![Slide 35：使用 AutoGPTQ 对 GPT-2 执行 4-bit 量化并保存的完整 Python 脚本](/assets/slides/lec17-quantization2/slide-35.jpg)

**AutoGPTQ 工具**（AutoGPTQ Tool），以下为本页完整可运行的 Python 量化脚本：

```python
import random
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
from datasets import load_dataset
import torch
from transformers import AutoTokenizer

# Define base model and output directory
model_id = "gpt2"  # modify to your model
out_dir = model_id + "-GPTQ"

# Load quantize config, model and tokenizer
quantize_config = BaseQuantizeConfig(bits=4, group_size=128, damp_percent=0.01, desc_act=False)
model = AutoGPTQForCausalLM.from_pretrained(model_id, quantize_config)
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Load data and tokenize examples
n_samples = 1024
data = load_dataset("allenai/c4", data_files="en/c4-train.00001-of-01024.json.gz", split=f"train[:{n_samples*5}]")
tokenized_data = tokenizer("\n\n".join(data['text']), return_tensors='pt')

# Format tokenized examples
examples_ids = []
for _ in range(n_samples):
    i = random.randint(0, tokenized_data.input_ids.shape[1] - tokenizer.model_max_length - 1)
    j = i + tokenizer.model_max_length
    input_ids = tokenized_data.input_ids[:, i:j]
    attention_mask = torch.ones_like(input_ids)
    examples_ids.append({'input_ids': input_ids, 'attention_mask': attention_mask})

# Quantize with GPTQ
model.quantize(examples_ids, batch_size=1, use_triton=True)

# Save model and tokenizer
model.save_quantized(out_dir, use_safetensors=True)
tokenizer.save_pretrained(out_dir)
```

脚本流程概览：
1. 指定基础模型 `model_id`（示例为 `"gpt2"`）与输出目录 `out_dir`；
2. 配置 `BaseQuantizeConfig`：4-bit 量化、分组大小 `group_size=128`、阻尼比例 `damp_percent=0.01`、关闭激活重排序 `desc_act=False`，并加载预训练模型与分词器；
3. 从 `allenai/c4` 数据集加载文本并拼接分词，随机截取 `n_samples = 1024` 条长度为 `model_max_length` 的校准序列；
4. 调用 `model.quantize(..., batch_size=1, use_triton=True)` 执行 Triton 加速的 GPTQ 量化；
5. 以 `safetensors` 格式保存量化权重及分词器至本地目录。

---

## 六、总结、局限性与后续阅读

### Slide 36 · 总结与局限性

![Slide 36：GPTQ 核心优势总结与方法局限性](/assets/slides/lec17-quantization2/slide-36.jpg)

**总结与局限性**（Summary and Limitations）：

- **GPTQ 核心要点**
  - 利用权重的近似二阶信息（approximate second-order of weights，即逐层海森逆矩阵）。
  - 结合**逐层量化 + 误差补偿 + Cholesky 预计算**三大机制（layer-wise quantization + compensation for errors + precompute）。
  - 能够将当前规模最大的开源大语言模型高精度压缩至 **3-bit 与 4-bit**，并带来显著的端到端推理加速（accurately compress some of the largest publicly-available models down to 3 and 4 bits, and bring end-to-end speedups）。
- **局限性**（Limitations）
  - **理论计算量未减少**（Theoretical computation is the same）：实际计算时低比特权重仍需反量化回浮点精度后与浮点激活相乘，FLOPs 并未降低（加速主要来自显存带宽压力的缓解）。
  - **仅关注权重量化，未考虑激活量化**（Focus on weight quantization, and does not consider activation quantization）：属于典型的仅权重量化（Weight-Only Quantization）方案，在高并发大批量计算受限（compute-bound）场景下无法直接利用低比特整型矩阵乘（如 INT8/INT4 Tensor Core）提升算力上限。

---

### Slide 37 · 下一讲推荐阅读

![Slide 37：下一讲参数高效微调（PEFT / LoRA / QLoRA）推荐阅读论文列表](/assets/slides/lec17-quantization2/slide-37.jpg)

**下一讲预习阅读材料**（Reading for Next Lecture，对应下一讲 [Lecture 18：大模型高效微调（LoRA / QLoRA / PEFT）](../lec18-peft/)）：

- Yaoming Zhu, Jiangtao Feng, Chengqi Zhao, Mingxuan Wang, Lei Li. *Counter-Interference Adapter for Multilingual Machine Translation*. EMNLP 2021.
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
- Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023.

---

### Slide 38 · 随堂测验（Quiz）

![Slide 38：随堂测验过渡页](/assets/slides/lec17-quantization2/slide-38.jpg)

**随堂测验**（Quiz）：本页为课堂互动测验环节过渡页，幻灯片无正文题目文本。
