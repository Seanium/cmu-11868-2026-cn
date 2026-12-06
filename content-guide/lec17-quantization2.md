<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 二阶误差补偿溯源</div>
    <p>从层内二次重建目标出发，完整推导 OBS 剪枝、OBQ 逐行量化与秩-1 逆矩阵更新公式，厘清 $O(d^4) \to O(d_{\text{row}} d_{\text{col}}^3)$ 的演进脉络。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · GPTQ 三大算法突破</div>
    <p>拆解任意列序共享逆海森、惰性批量矩阵更新（BLAS-3 GEMM）与 Cholesky 上三角预计算三大机制，将 175B 模型单卡量化压缩至 4 小时内。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · 实测基准与带宽收益</div>
    <p>系统复盘 OPT/BLOOM 3-bit、4-bit 与分组 2-bit 困惑度实验，结合 A100/A6000 端到端延迟与交互模拟器定量刻画 W4A16 访存加速边界。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 源码实现与工程边界</div>
    <p>逐行剖析 <code>GPTQ-for-LLaMa</code> 流式 Hessian 累积、阻尼 Cholesky 与 <code>AutoGPTQ</code> 实战脚本，明确 W4A16 仅压缩权重、不降理论 FLOPs 的局限。</p>
  </div>
</div>

本讲聚焦面向千亿参数大语言模型的后训练权重量化算法 **GPTQ**（Frantar et al., ICLR 2023），深入剖析如何借助近似二阶曲率信息在不依赖重训练的前提下，将权重高精度压缩至 4-bit、3-bit 乃至分组 2-bit，并在单批次解码阶段兑现真实的端到端加速。低比特数值表示、仿射/对称量化与 `LLM.int8()` 基础见 [Lecture 16 · 模型量化基础](../lec16-quantization1/)，基于量化基座的低秩微调（LoRA / QLoRA）见 [Lecture 18 · 参数高效微调 PEFT](../lec18-peft/)。

---

## 一、基础量化回顾与千亿模型的低比特困局

### 1. 基础量化方法脉络速览

在切入二阶误差补偿之前，先收束 [Lecture 16](../lec16-quantization1/) 建立的三层基础工具：

| 层次 | 代表方案 | 核心机制与定位 |
| :--- | :--- | :--- |
| **底层数值表示** | **BF16** / **INT8** | BF16 保留与 FP32 相同的 8 位指数域，动态范围更适配深度学习训练与推理；INT8 用 8 位定点数换取更高存储密度与整数指令吞吐 |
| **张量直接映射** | **Absmax** / **Zero-point** | 分别以最大绝对值做对称线性缩放，或以最小值与极差构造非对称仿射映射 |
| **逐层权重校准** | **AdaQuant** / **ZeroQuant** / **LLM.int8()** | AdaQuant 逐层优化舍入与参数；ZeroQuant 结合知识蒸馏（KD）；LLM.int8() 采用 8-bit 主体 + 16-bit 离群通道的混合精度分解 |

### 2. 对称 Absmax 与非对称 Zero-point 精确映射

以将浮点张量 $\mathbf{X}$ 量化至有符号 **INT8**（值域 $[-128, 127]$）为例，两种直接量化方案的编解码方程如下：

<div class="formula-card">
<div class="box-label">INT8 直接量化与反量化方程</div>

**1. 对称 Absmax 量化**（以 $0$ 为对称中心，使用 $[-127, 127]$ 区间）：
$$
\mathbf{X}_{\text{quant}} = \operatorname{round}\!\left(\frac{127}{\max|\mathbf{X}|} \cdot \mathbf{X}\right), \qquad
\mathbf{X}_{\text{dequant}} = \frac{\max|\mathbf{X}|}{127} \cdot \mathbf{X}_{\text{quant}}
$$

**2. 非对称 Zero-point（仿射）量化**（铺满 $[-128, 127]$ 全部 $255$ 格跨度）：
$$
\begin{aligned}
\text{scale} &= \frac{255}{\max(\mathbf{X}) - \min(\mathbf{X})} \\
\text{zeropoint} &= -\operatorname{round}\!\bigl(\text{scale} \cdot \min(\mathbf{X})\bigr) - 128 \\
\mathbf{X}_{\text{quant}} &= \operatorname{round}\!\bigl(\text{scale} \cdot \mathbf{X} + \text{zeropoint}\bigr) \\
\mathbf{X}_{\text{dequant}} &= \frac{\mathbf{X}_{\text{quant}} - \text{zeropoint}}{\text{scale}}
\end{aligned}
$$

</div>

以讲义第 3 页输入样本 $\mathbf{X} = [-3.0,\; 0.1,\; 3.2]$ 为例，逐步核对两种映射的数值结果：

- **Absmax 量化**：$\max|\mathbf{X}| = 3.2$，缩放系数 $127 / 3.2 = 39.6875$。
  - $3.2 \mapsto \operatorname{round}(3.2 \times 39.6875) = \mathbf{127}$；
  - $0.1 \mapsto \operatorname{round}(0.1 \times 39.6875) = \operatorname{round}(3.96875) = \mathbf{4}$；
  - $-3.0 \mapsto \operatorname{round}(-3.0 \times 39.6875) = \operatorname{round}(-119.0625) = \mathbf{-119}$（对称左端点 $-3.2$ 才对应 $-127$，负数侧浪费了 $[-127, -120]$ 这 $8$ 个编码槽位）。
- **Zero-point 量化**：极差 $\max(\mathbf{X}) - \min(\mathbf{X}) = 3.2 - (-3.0) = 6.2$，$\text{scale} = 255 / 6.2 \approx 41.129$。
  - 先缩放：$-3.0 \mapsto -123.39 \approx -123$，$0.1 \mapsto 4.11 \approx 4$，$3.2 \mapsto 131.61 \approx +132$（注：原讲义第 3 页示意图右端将 $+132$ 误印为 `-132`）；
  - 再计算零点偏移：$\text{zeropoint} = -(-123) - 128 = -5$；
  - 最终平移至有符号 INT8 全量程：$-123 + (-5) = \mathbf{-128}$，$4 + (-5) = \mathbf{-1}$，$132 + (-5) = \mathbf{127}$。

### 3. 直接就近舍入为何在 3-bit / 4-bit 崩溃？

在 INT8 下，离散格点多达 $256$ 个，直接就近舍入（Round-to-Nearest, RTN）尚可维持可用精度；但一旦推进到 **4-bit（16 个格点）**、**3-bit（8 个格点）** 甚至 **2-bit（4 个格点）**，舍入步长急剧变宽，单个关键权重上的舍入误差会经由后续几十层非线性变换被指数放大。

GPTQ 的核心出发点是重新审视 **逐层权重量化重建问题**（Layer-wise Weight Quantization）：给定某一线性层的输入激活矩阵 $X \in \mathbb{R}^{d_{\text{col}} \times \text{Len}}$ 与原始全精度投影权重 $W \in \mathbb{R}^{d_{\text{row}} \times d_{\text{col}}}$，寻找低比特量化权重矩阵 $\widehat{W}$，使该层输出的平方误差最小化：

$$
\arg\min_{\widehat{W}} \| W X - \widehat{W} X \|_2^2
$$

<div class="intuition-box">
<div class="box-label">GPTQ 的两条第一性直觉</div>

1. **分块逐列量化**：不把权重矩阵当作彼此独立的标量各自就近取整，而是每次按列块顺序量化一部分权重；
2. **动态误差补偿**：每当某个权重（或一整列权重）被强行压到离散格点并产生舍入误差时，立刻利用输入特征之间的相关性（二阶海森矩阵），**主动微调尚未量化的浮点权重来抵消这一输出偏差**。

</div>

这一思想并非凭空而来，而是沿着三篇里程碑论文一脉相承：
1. **OBS（1993）**：Hassibi & Stork, *Optimal Brain Surgeon and General Network Pruning*（二阶泰勒单权剪枝与最优补偿）；
2. **OBC / OBQ（2022）**：Frantar & Alistarh, *Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning*（将 OBS 推广至逐行量化与秩-1 逆矩阵更新）；
3. **GPTQ（ICLR 2023）**：Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*（任意列序共享海森 + 惰性批量更新 + Cholesky 预计算，真正打通千亿参数大模型）。

---

## 二、理论基石：从 OBS 到 OBQ 的二阶数学推导

### 1. Optimal Brain Surgeon（OBS）：最优单权移除与补偿

考虑一个已经训练收敛的网络（或单层目标函数 $L(w)$），在当前权重向量 $w \in \mathbb{R}^d$ 处梯度近似为零（$\nabla L(w) \approx 0$）。若对权重施加扰动 $\delta \in \mathbb{R}^d$，损失函数的二阶泰勒展开为：

$$
\Delta L = L(w + \delta) - L(w) \approx \underbrace{\nabla L(w)^\top \delta}_{\approx\, 0} + \frac{1}{2} \delta^\top H \delta
$$

其中 $H = \nabla^2 L(w) \in \mathbb{R}^{d \times d}$ 为海森矩阵（Hessian）。OBS 希望选出一个权重 $w_p$ 将其剪枝置零（即满足线性约束 $\delta_p + w_p = e_p^\top \delta + w_p = 0$，其中 $e_p$ 为第 $p$ 个标准基向量），同时调整其余所有权重 $\delta$ 使得总损失增量 $\Delta L$ 最小。

<div class="formula-card">
<div class="box-label">OBS 闭式解：最优剪枝对象与剩余权重补偿量</div>

$$
p^* = \arg\min_{p} \frac{w_p^2}{[H^{-1}]_{pp}}, \qquad
\delta_p = -\frac{w_p}{[H^{-1}]_{pp}} \cdot H^{-1}_{:, p}, \qquad
\Delta L_p = \frac{1}{2}\frac{w_p^2}{[H^{-1}]_{pp}}
$$

</div>

{% details 展开推导：OBS 拉格朗日乘子法完整求解过程 %}

构造带等式约束的拉格朗日函数（以标量 $\lambda$ 为乘子）：

$$
\mathcal{L}(\delta, \lambda) = \frac{1}{2} \delta^\top H \delta + \lambda \bigl(e_p^\top \delta + w_p\bigr)
$$

**第一步：对 $\delta$ 求偏导并令其为零**

$$
\nabla_\delta \mathcal{L} = H \delta + \lambda e_p = 0 \implies \delta = -\lambda H^{-1} e_p = -\lambda H^{-1}_{:, p}
$$

**第二步：代回剪枝约束 $e_p^\top \delta = -w_p$ 解出 $\lambda$**

$$
e_p^\top (-\lambda H^{-1} e_p) = -w_p \implies \lambda [H^{-1}]_{pp} = w_p \implies \lambda = \frac{w_p}{[H^{-1}]_{pp}}
$$

将 $\lambda$ 回代即得最优补偿向量：

$$
\delta_p = -\frac{w_p}{[H^{-1}]_{pp}} \cdot H^{-1}_{:, p}
$$

容易验证其第 $p$ 个分量恰好为 $(\delta_p)_p = -\frac{w_p}{[H^{-1}]_{pp}} [H^{-1}]_{pp} = -w_p$，严格满足剪枝后 $w_p + (\delta_p)_p = 0$。

**第三步：计算最小损失增量 $\Delta L_p$**

$$
\Delta L_p = \frac{1}{2} \delta_p^\top H \delta_p
= \frac{1}{2} \left(-\frac{w_p}{[H^{-1}]_{pp}} H^{-1} e_p\right)^\top H \left(-\frac{w_p}{[H^{-1}]_{pp}} H^{-1} e_p\right)
= \frac{1}{2} \frac{w_p^2}{\bigl([H^{-1}]_{pp}\bigr)^2} \, e_p^\top H^{-1} \underbrace{H H^{-1}}_{I} e_p
= \frac{1}{2} \frac{w_p^2}{[H^{-1}]_{pp}}
$$

由于常数因子 $\frac{1}{2}$ 不改变极小值点位置，选择最优剪枝索引时只需最小化 $\frac{w_p^2}{[H^{-1}]_{pp}}$（注：讲义第 14 页式子中 $\arg\min$ 右侧多印了一个冗余系数 $\omega_p$，正确目标即为 $\frac{w_p^2}{[H^{-1}]_{pp}}$）。

{% enddetails %}

**OBS 应用于 Transformer 的复杂度障碍**：在 Transformer 中，单个权重矩阵（如 MHA 或 FFN 线性投影层，以及 LayerNorm 参数）的参数总数为 $d = d_{\text{row}} \cdot d_{\text{col}}$。若直接维护全局 $d \times d$ 海森矩阵，并在 $O(d)$ 步剪枝中每步重算矩阵逆（耗时 $\Theta(d^3)$），则总存储为 $O(d^2)$、总计算复杂度高达 **$O(d^4)$**，即使对百万级参数层也完全不可行。

---

### 2. Optimal Brain Quantization（OBQ）：逐行解耦与秩-1 逆更新

OBQ（Frantar & Alistarh, 2022）将 OBS 框架精准迁移至逐层量化问题 $\|WX - \widehat{W}X\|_2^2$，实现了三项关键改造：

#### 改造一：将剪枝约束替换为量化约束
设当前尚未量化的权重下标集合为 $F$，若选择下标 $q \in F$ 将其全精度值 $w_q$ 量化为离散值 $\operatorname{quant}(w_q)$，则约束变为 $e_q^\top \delta_F = \operatorname{quant}(w_q) - w_q$（等价于将 OBS 公式中的 $-w_p$ 替换为 $\operatorname{quant}(w_q) - w_q$）。由此立即得到 OBQ 贪心选权与补偿公式：

<div class="formula-card">
<div class="box-label">OBQ 贪心量化与未量化集合补偿公式</div>

$$
q^* = \arg\min_{q \in F} \frac{\bigl(\operatorname{quant}(w_q) - w_q\bigr)^2}{[H_F^{-1}]_{qq}}, \qquad
\delta_F = -\frac{w_q - \operatorname{quant}(w_q)}{[H_F^{-1}]_{qq}} \cdot \bigl(H_F^{-1}\bigr)_{:, q}
$$

</div>

其中 $w_q$ 为当前全精度权重，$\delta_F$ 为施加到所有剩余未量化权重集合 $F$ 上的补偿更新量（注：讲义第 15 页分母下标误沿用了 OBS 的 $pp$，严格记法应为与选中权重一致的 $qq$）。OBQ 不断重复「选出损失增量最小的 $w_q$ → 量化 $w_q$ → 用 $\delta_F$ 更新剩余权重 → 将 $q$ 从 $F$ 中剔除」的循环，直至所有权重全部量化完毕。

#### 改造二：逐行独立分解与精确海森矩阵
展开 Frobenius 范数平方可见，输出矩阵的每一行仅由权重矩阵对应的那一行独立计算：

$$
\| W X - \widehat{W} X \|_2^2 = \sum_{i=1}^{d_{\text{row}}} \| W_{i,:} X - \widehat{W}_{i,:} X \|_2^2
$$

不同行之间**不存在任何海森交叉项**！对任意第 $i$ 行，记权重偏差列向量为 $\Delta w = (\widehat{W}_{i,:} - W_{i,:})^\top \in \mathbb{R}^{d_{\text{col}}}$，则该行的重建损失为严格二次型：

$$
E_i(\widehat{W}_{i,:}) = \| \Delta w^\top X \|_2^2 = \Delta w^\top (X X^\top) \Delta w
$$

对其求二阶导数，即得精确的、与权重取值无关的常系数海森矩阵：

$$
H = \frac{\partial^2 E_i}{\partial \widehat{W}_{i,:}^2} = 2 X X^\top \in \mathbb{R}^{d_{\text{col}} \times d_{\text{col}}}
$$

这一分解带来两个深刻结果：
1. 因为损失函数本身就是严格的二次函数，二阶泰勒展开**没有任何高阶截断误差**，OBS/OBQ 的补偿公式对该层局部重建误差是**严格精确**的；
2. 原本 $(d_{\text{row}} d_{\text{col}}) \times (d_{\text{row}} d_{\text{col}})$ 的巨型海森矩阵坍缩为 $d_{\text{row}}$ 个共享的 $d_{\text{col}} \times d_{\text{col}}$ 小矩阵，显存占用骤降至 **$O(d_{\text{col}}^2)$**。

#### 改造三：高斯消元秩-1 逆矩阵更新
每当权重 $q$ 量化完成并被锁死后，它不再参与后续补偿，需要从海森矩阵 $H_F$ 中删去第 $q$ 行与第 $q$ 列得到 $H_{F \setminus \{q\}}$，再求其逆 $H_{-q}^{-1}$。直接重算矩阵逆需 $O(d_{\text{col}}^3)$，而利用分块矩阵求逆（Schur 补）只需一步秩-1 高斯消元，在 **$O(d_{\text{col}}^2)$** 内即可精确完成更新：

$$
H_{-q}^{-1} = \left( H^{-1} - \frac{1}{[H^{-1}]_{qq}} H^{-1}_{:, q} H^{-1}_{q, :} \right)_{-q}
$$

{% details 展开推导：证明秩-1 逆更新公式 $H_{-q}^{-1} = (H^{-1} - \frac{1}{[H^{-1}]_{qq}} H^{-1}_{:,q} H^{-1}_{q,:})_{-q}$ %}

不失一般性，通过行列对称置换将待剔除的下标 $q$ 移至首位，将对称正定矩阵 $H$ 及其逆矩阵 $M = H^{-1}$ 分块写为：

$$
H = \begin{pmatrix} h_{qq} & u^\top \\ u & H_{-q} \end{pmatrix}, \qquad
M = H^{-1} = \begin{pmatrix} m_{qq} & v^\top \\ v & M_{-q} \end{pmatrix}
$$

其中 $m_{qq} = [H^{-1}]_{qq} > 0$，$v = (H^{-1})_{-q, q}$，$M_{-q} = (H^{-1})_{-q, -q}$。由 $H M = I$ 展开右下与左下子块方程：

$$
\begin{cases}
u m_{qq} + H_{-q} v = 0 & \text{(式 1)} \\
u v^\top + H_{-q} M_{-q} = I & \text{(式 2)}
\end{cases}
$$

由（式 1）解出 $u = -\dfrac{1}{m_{qq}} H_{-q} v$，代入（式 2）：

$$
-\frac{1}{m_{qq}} H_{-q} v v^\top + H_{-q} M_{-q} = I
\implies H_{-q} \left( M_{-q} - \frac{1}{m_{qq}} v v^\top \right) = I
$$

两边左乘 $H_{-q}^{-1}$，立得：

$$
H_{-q}^{-1} = M_{-q} - \frac{1}{m_{qq}} v v^\top = \left( H^{-1} - \frac{1}{[H^{-1}]_{qq}} H^{-1}_{:, q} H^{-1}_{q, :} \right)_{-q}
$$

（注：讲义第 16 页最末下标写作 $-p$，实为剔除第 $q$ 行第 $q$ 列之意。）

{% enddetails %}

借助逐行解耦与秩-1 逆更新，OBQ 对每行执行 $d_{\text{col}}$ 次 $O(d_{\text{col}}^2)$ 更新，单层总时间复杂度降至 **$O(d_{\text{row}} \cdot d_{\text{col}}^3)$**，显存降至 **$O(d_{\text{col}}^2)$**。但在大语言模型尺度下（如 OPT-175B 的 FFN 投影维度达 $d_{\text{col}} = 12288$ 或 $49152$），$O(d_{\text{row}} \cdot d_{\text{col}}^3)$ 依然高达数十万亿次浮点运算，量化单个 175B 模型需要数周时间。

---

## 三、GPTQ 核心算法：三大系统级突破与逐拍推演

GPTQ 在 OBQ 的二阶框架上连续引入三项环环相扣的算法与系统优化，彻底打穿了千亿模型量化的计算墙、访存墙与数值稳定墙。

### 1. 突破一：任意量化顺序与列级共享海森

**OBQ 为何依然慢？** 因为 OBQ 对每一行独立执行「贪心挑选最小损失权重」策略，导致第 $1$ 行与第 $2$ 行的量化顺序各不相同。一旦不同行的剩余未量化集合 $F$ 分道扬镳，每行就必须单独维护并迭代更新自己的 $H_F^{-1}$，累计触发 $d_{\text{row}} \cdot d_{\text{col}}$ 次秩-1 矩阵更新。

**GPTQ 的核心洞察（任意顺序等价性）**：
Frantar et al.（ICLR 2023）在实验中发现，当权重矩阵维度较大时，**按任意固定顺序量化权重**相比 OBQ 的贪心误差排序，最终精度差距微乎其微。背后的补偿动力学在于：
- 贪心排序固然把当前误差最小的权重优先处理，但它会把那些**单点量化误差极大的难啃权重全部挤压到最后阶段**——此时尚未量化的剩余权重已经所剩无几，根本无力吸收这些巨大的误差；
- 而在任意固定顺序下，部分大误差权重会较早被量化，此时后面还留有大量全精度权重可供精细调整补偿，二者在整体上几乎相互抵消。

**从逐权重升级为逐列同步更新**：
既然所有行可以采用**完全相同的固定列顺序**（例如从第 $0$ 列线性扫到第 $d_{\text{col}}-1$ 列），那么在任意时刻，所有 $d_{\text{row}}$ 行的未量化列集合 $F$ 完全一致。又因为 $H_F = 2 X_F X_F^\top$ 仅依赖于该层输入激活 $X_F$（与权重行号无关），**整张权重矩阵的 $d_{\text{row}}$ 行在每一步严格共享同一份 $H_F^{-1}$**！

由此，$H_F^{-1}$ 的更新次数从 $d_{\text{row}} \cdot d_{\text{col}}$ 骤降至仅 **$d_{\text{col}}$ 次**（每列一次），总时间复杂度从 $O(d_{\text{row}} \cdot d_{\text{col}}^3)$ 断崖式下降至：

$$
O\!\left(\max\bigl(d_{\text{row}} \cdot d_{\text{col}}^2,\; d_{\text{col}}^3\bigr)\right)
$$

对于方阵投影层（$d_{\text{row}} = d_{\text{col}} = d$），理论计算量直接缩减 **$O(d)\times$**（当 $d = 12288$ 时超过一万倍）。

---

### 2. 突破二：惰性批量更新（Lazy Batch Updates）

即便算法复杂度已经降至 $O(\max(d_{\text{row}} d_{\text{col}}^2, d_{\text{col}}^3))$，朴素的逐列更新在现代 GPU 上依然跑不快——根源在于**极低的计算访存比（Arithmetic Intensity）**。

每量化完第 $j$ 列，朴素算法都要用一列误差向量（$d_{\text{row}} \times 1$）与一行逆海森向量（$1 \times (d_{\text{col}} - j - 1)$）做外积，然后把整个右侧剩余权重矩阵 $W_{:, (j+1):}$ 从 HBM 读出、减去外积、再写回 HBM。这种逐列 BLAS-2 操作导致 GPU 大量时间空等显存读写，Tensor Core 严重闲置。

**关键依赖观察**：
在固定从左到右的列序下，**第 $j$ 列的量化舍入决策只取决于累积到第 $j$ 列上的历史误差补偿**；至于右侧更靠后列（如第 $i+B$ 列及以后）的更新是否立刻写回，完全不影响当前列块 $[i, i+B)$ 内部的任何舍入结果！

因此，GPTQ 将列按固定块大小 $B$（如 $B = 128$）切分为若干列块：
1. **块内即时更新**：处理列块 $[i, i+B)$ 时，仅将补偿实时写入当前块内的剩余列 $W_{:, j:(i+B)}$，同时把该块 $B$ 列的归一化误差缓存至小矩阵 $E \in \mathbb{R}^{d_{\text{row}} \times B}$；
2. **块外惰性批量更新**：待当前块全部 $B$ 列量化完毕后，用一次高算术强度的 **BLAS-3 矩阵乘（GEMM）** 一次性将累积误差刷到所有后续未量化列：

$$
W_{:, (i+B):} \leftarrow W_{:, (i+B):} - E \cdot G_{i:(i+B),\, (i+B):}
$$

这一改写与逐列更新在数学上**完全等价**（浮点累加顺序外的精确恒等），却将核心更新从带宽受限的 BLAS-2 转化为算力打满的 BLAS-3 GEMM，实际 GPU 量化速度再提速一个数量级。

---

### 3. 突破三：Cholesky 预计算与数值稳定性

在百亿至千亿参数尺度下，连续执行数千次甚至数万次 OBQ 秩-1 高斯消元更新 $H_{-q}^{-1} = (H^{-1} - \frac{1}{[H^{-1}]_{qq}} H^{-1}_{:,q} H^{-1}_{q,:})_{-q}$ 会触发严重的**浮点舍入误差累积**，甚至导致 $H_F^{-1}$ 失去正定性而变为**不定矩阵（Indefinite）**——一旦对角元 $[H_F^{-1}]_{qq}$ 趋近于零或变负，补偿更新会瞬间发散爆炸，彻底摧毁整层权重。

**关键代数观察**：
当按固定顺序 $q = 0, 1, \dots, d_{\text{col}}-1$ 逐列量化时，第 $q$ 步唯一需要从动态逆海森 $H_{F_q}^{-1}$ 读取的信息，仅仅是**第 $q$ 行从主对角元开始向右的切片** $(H_{F_q}^{-1})_{q, q:}$！

GPTQ 指出：通过先对海森矩阵加入微小对角阻尼 $\lambda I$（保证严格对称正定），求逆后再调用高度优化且数值稳定的底层 **Cholesky 分解内核**（LAPACK / cuSOLVER），可以一次性预计算出全过程所需的全部行切片：

<div class="formula-card">
<div class="box-label">Cholesky 上三角预计算矩阵 $G$</div>

$$
G = \operatorname{Cholesky}\!\left(\bigl(2 X X^\top + \lambda I\bigr)^{-1}\right)^\top
$$

其中对任意对称正定矩阵 $A$，标准 Cholesky 分解满足 $A = L L^\top$（$L$ 为下三角矩阵），因此其转置 $G = L^\top$ 是一个**上三角矩阵**（主对角线以下全为零）。

</div>

{% details 展开推导：为什么单次 Cholesky 分解 $G = \operatorname{Cholesky}(H^{-1})^\top$ 与逐列 OBQ 秩-1 更新严格代数等价？ %}

设 $A^{(0)} = H^{-1} = (2 X X^\top + \lambda I)^{-1}$ 为对称正定矩阵，其 Cholesky 分解为 $A^{(0)} = L L^\top$，记 $G = L^\top$（上三角矩阵）。我们将 $A^{(0)}$ 与 $L$ 按第 $0$ 列与剩余 $1:$ 列分块写出：

$$
A^{(0)} = \begin{pmatrix} a_{00} & b^\top \\ b & C \end{pmatrix}
= \begin{pmatrix} \ell_{00} & 0 \\ l & \tilde{L} \end{pmatrix}
  \begin{pmatrix} \ell_{00} & l^\top \\ 0 & \tilde{L}^\top \end{pmatrix}
= \begin{pmatrix} \ell_{00}^2 & \ell_{00} l^\top \\ \ell_{00} l & l l^\top + \tilde{L}\tilde{L}^\top \end{pmatrix}
$$

逐块比对等式两端，立刻得到三个精确恒等式：
1. **主对角元**：$a_{00} = [H^{-1}]_{00} = \ell_{00}^2 = G_{0,0}^2$；
2. **第 $0$ 行右侧切片**：$b^\top = (H^{-1})_{0, 1:} = \ell_{00} l^\top = G_{0,0} \cdot G_{0, 1:}$；
3. **Schur 补递归**：右下子块 $C = l l^\top + \tilde{L}\tilde{L}^\top$，因此 OBQ 剔除第 $0$ 列后的新逆海森 $A^{(1)} = H_{F_1}^{-1}$ 恰好等于：
   $$
   A^{(1)} = C - \frac{1}{a_{00}} b b^\top = C - \frac{1}{\ell_{00}^2}(\ell_{00} l)(\ell_{00} l^\top) = C - l l^\top = \tilde{L} \tilde{L}^\top
   $$

注意这一惊人的递归结构：**剔除第 $0$ 列后的动态逆海森 $H_{F_1}^{-1}$，其 Cholesky 因子恰好就是原 Cholesky 因子 $L$ 删去第 $0$ 行第 $0$ 列后的右下子矩阵 $\tilde{L}$！**

由数学归纳法推广至任意第 $q$ 列（$q = 0, 1, \dots, d_{\text{col}}-1$）：
- 动态逆海森对角元为 $[H_{F_q}^{-1}]_{qq} = G_{q,q}^2$；
- 动态逆海森第 $q$ 行切片为 $(H_{F_q}^{-1})_{q, q:} = G_{q,q} \cdot G_{q, q:}$；
- 代入 OBQ 补偿公式，分子分母各消去一个 $G_{q,q}$：
  $$
  \delta_{:, q:} = -\frac{W_{:, q} - Q_{:, q}}{[H_{F_q}^{-1}]_{qq}} \cdot (H_{F_q}^{-1})_{q, q:}
  = -\frac{W_{:, q} - Q_{:, q}}{G_{q,q}^2} \cdot \bigl(G_{q,q}\, G_{q, q:}\bigr)
  = -\underbrace{\frac{W_{:, q} - Q_{:, q}}{G_{q,q}}}_{E_{:, q-i}} \cdot G_{q, q:}
  $$
- 同时，该列引发的二阶重构损失增量为：
  $$
  \Delta L_q = \frac{1}{2} \frac{(W_{:, q} - Q_{:, q})^2}{[H_{F_q}^{-1}]_{qq}} = \frac{1}{2} \frac{(W_{:, q} - Q_{:, q})^2}{G_{q,q}^2}
  $$

这同时解释了 GPTQ 算法伪代码中为何只需除以一次 $G_{j,j}$（而非 $G_{j,j}^2$），以及源码 `gptq.py` 中计算损失时为何写成 `Losses1[:, i] = (w - q) ** 2 / d ** 2` 再整体除以 `2`！

{% enddetails %}

**维度实算（DeepSeek-V3 案例）**：在讲义第 7 页给出的 DeepSeek-V3 线性层场景中，若输入激活张量原始形状为 $\text{batch\_size} \times 128\text{k (len)} \times 7168\text{ (dim)}$，只需将其展平转置为二维矩阵 $X \in \mathbb{R}^{7168 \times (\text{bs} \times 128\text{k})}$，则外积 $H = 2 X X^\top$ 的尺寸恒定为 **$7168 \times 7168$**（FP32 仅占约 205 MB），完全不随校准序列长度或批大小膨胀，且 Cholesky 预计算几乎不增加额外显存开销。

---

### 4. 算法全流程与分块逐拍图解

将上述三大突破合并，即得到论文 **Algorithm 1（GPTQ 完整算法）**。下述伪代码中沿用原论文记号，将上三角 Cholesky 预计算结果 $G$ 原地覆写回 $H^{-1}$ 以节省显存：

```text
Algorithm 1: GPTQ — 给定逆海森 H^{-1} = (2 X X^T + λ I)^{-1} 与块大小 B，量化权重矩阵 W ∈ R^{d_row × d_col}
────────────────────────────────────────────────────────────────────────────────────────────
1: Q ← 0_{d_row × d_col}                              // 初始化量化输出矩阵
2: E ← 0_{d_row × B}                                  // 当前列块的归一化误差缓存
3: G ← Cholesky(H^{-1})^T                             // 上三角预计算（论文中原地复用符号 H^{-1}）
4: for i = 0, B, 2B, ... do                           // 按块步长 B 遍历所有列
5:     for j = i, ..., i + B - 1 do                   // 块内逐列量化与即时补偿
6:         Q_{:, j}     ← quant(W_{:, j})             // (1) 量化第 j 列（如 INT8 / INT4 / INT3）
7:         E_{:, j - i} ← (W_{:, j} - Q_{:, j}) / G_{j, j}   // (2) 计算经对角元归一化的舍入误差
8:         W_{:, j:(i+B)} ← W_{:, j:(i+B)} - E_{:, j - i} · G_{j, j:(i+B)}  // (3) 仅更新当前块内剩余列
9:     end for
10:    W_{:, (i+B):} ← W_{:, (i+B):} - E · G_{i:(i+B), (i+B):}  // (4) 块外所有剩余列执行一次 BLAS-3 GEMM 惰性更新
11: end for
```

以块大小 $B = 4$、当前处理块起始列为 $i$、当前列为 $j$ 为例，权重矩阵 $W$ 与上三角矩阵 $G$ 的内存划分和四步数据流如下：

```text
上三角矩阵 G = Cholesky(H^{-1})^T            权重矩阵 W（块大小 B = 4）
┌──────┬──────┬──────┐                       ┌───────────┬─────┬───┬─────┬─────────────┐
│ ╲    │      │      │                       │ 已量化区块 │ i.. │ j │..i+B│  剩余浮点区  │
│  ╲   │  行切片 G_{i:i+B, i+B:} ──(Step 4)─▶│  (锁死)   │已量化│当前│块内待│ (本块结束时  │
│   ╲  │      │      │                       │           │列   │列 │更列 │ 一次性 GEMM) │
│ 0  ╲ │ ╲    │      │                       │           │     │ ▲ │  ▲  │      ▲      │
│     ╲│  ╲   │      │                       │           │     │ │ │  │  │      │      │
└──────┴───╲──┴──────┘                       └───────────┴─────┴─┼─┴──┼──┴──────┼──────┘
            └─ Step 2/3 仅读 G_{j, j:(i+B)} ─────────────────────┴────┘         │
               Step 4 批量乘 E · G_{i:(i+B), (i+B):} ───────────────────────────┘
```

### 5. 四代二阶压缩方法复杂度全景对比

| 算法阶段 | 误差补偿粒度 | $H^{-1}$ 更新策略 | 矩阵更新形态 | 单层时间复杂度 | 额外海森显存 | 175B 可行性 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **全局 OBS (1993)** | 整层所有权重全局贪心 | 每删一权全量重求逆 | 逐权重更新 | $O(d^4)$（$d = d_{\text{row}} d_{\text{col}}$） | $O(d^2)$ | 完全不可行 |
| **OBQ (2022)** | 逐行独立贪心 | 每行独立秩-1 消元（$d_{\text{row}} d_{\text{col}}$ 次） | 逐权重逐行更新 | $O(d_{\text{row}} \cdot d_{\text{col}}^3)$ | $O(d_{\text{col}}^2)$ | 需数周，不可行 |
| **列序 OBQ** | 全行共享固定列序 | 整层共享秩-1 消元（$d_{\text{col}}$ 次） | 逐列 BLAS-2 外积 | $O(\max(d_{\text{row}} d_{\text{col}}^2, d_{\text{col}}^3))$ | $O(d_{\text{col}}^2)$ | 带宽受限且易数值不定 |
| **GPTQ (2023)** | 固定列序 + 块内/块外分治 | 单次阻尼 Cholesky 上三角预计算 | 块外 **BLAS-3 GEMM** 惰性更新 | $O(\max(d_{\text{row}} d_{\text{col}}^2, d_{\text{col}}^3))$ | $O(d_{\text{col}}^2)$ | **单张 A100 约 4 小时** |

---

## 四、实验评估、带宽收益与交互量化模拟

### 1. 标准实验设定

为严格检验 GPTQ 的泛化性与实用性，论文围绕五个核心问题展开评估，基础实验配置如下：
- **无任务偏置校准集**：校准样本随机抽样自通用语料 **C4** 数据集（非下游评估任务数据），确保 GPTQ 属于真正的任务无关后训练量化；
- **标准量化网格**：采用最基础的**逐行非对称均匀量化**（Uniform Per-row Asymmetric Quantization on Min-Max Grid），未依赖复杂非均匀浮点格式；
- **逐块串行前向传递**：以单个 Transformer Block（包含 Q/K/V/O 及 FFN 上下投影共 **6 个线性层**）为单位依次推进，**下一层的校准输入 $X$ 取自上一个已量化 Block 的实际输出**，使后续层自动吸收并补偿前序层累积的量化漂移。

### 2. 问题一：端到端推理加速与 W4A16 带宽瓶颈

在 **OPT-175B** 模型上启用流水线并行（Pipeline Parallelism）实测单批次（Batch Size = 1）单 Token 生成延迟，GPTQ 3-bit 配合定制反量化-矩阵向量乘核函数（Custom Dequant-GEMV Kernel）相比 FP16 基线的实测表现如下：

| 硬件平台 | FP16 单 Token 延迟 | GPTQ 3-bit 延迟 | 端到端加速比 | 所需 GPU 卡数缩减 |
| :--- | :---: | :---: | :---: | :---: |
| **NVIDIA A6000 (48 GB)** | `589 ms` | `130 ms` | **$4.53\times$** | `8 → 2`（节省 75% 卡数） |
| **NVIDIA A100 (80 GB)** | `230 ms` | `71 ms` | **$3.24\times$** | `5 → 1`（单卡完整部署 175B） |

**为何反量化增加了额外算术指令，端到端反而快了 $3.24\times$–$4.53\times$？**
根本原因在于单批次自回归解码阶段的核心算子是矩阵-向量乘（GEMV），其算术强度 $I \approx 1\text{ FLOP/byte}$ 远低于 GPU 的 Roofline 拐点，**完全处于显存带宽受限区（Memory-bound）**。
- 定制融合核函数以压缩后的 3-bit/4-bit 格式从 HBM 读取权重，将片外访存量削减 $4\times$–$5\times$；
- 权重读入片上寄存器后即时反量化为 FP16 并完成乘加，额外的反量化 ALU 指令完全隐藏在 HBM 访存延迟背后；
- 同时卡数从 `5 → 1`（A100）或 `8 → 2`（A6000）直接消除了跨卡流水线通信与启动开销，使 OPT-175B 首次能够在**单张 80 GB A100** 上实现低延迟生成。

#### 分组量化的有效位宽与理论带宽极限

实际部署 GPTQ 时，常结合**分组量化（Group-wise Quantization）**进一步拉升极低比特精度：将每行连续的 $g$ 个权重划为一组（Group Size $g \in \{32, 64, 128, 256\}$），每组共享一个 FP16 缩放因子 `scale`（16 bits）和一个 $b$-bit 零点 `zero-point`（$b$ bits）。则每个参数的**平均有效位宽**与单流 HBM 带宽吞吐上界为：

<div class="formula-card">
<div class="box-label">分组权重量化有效位宽与单流解码吞吐上界</div>

$$
b_{\text{eff}} = b + \frac{16 + b}{g} \quad (b < 16), \qquad
M_{\text{weight}} = \frac{\Phi \cdot b_{\text{eff}}}{8}\text{ bytes}, \qquad
\text{TPS}_{\max} = \frac{\text{BW}_{\text{HBM}}}{M_{\text{weight}}}
$$

</div>

在下方交互模拟器中亲手调节模型规模、权重位宽与分组大小，直接观察有效位宽、显存缩减及 H100（$3.35\text{ TB/s}$ HBM3）单流理论解码极限的变化拐点：

<div class="interactive-widget"><div data-widget="llmsys-quant-sim"></div></div>

**动手观察建议（操作上方模拟器）**：
- **拐点实验 1（70B 单卡落盘边界）**：保持参数量 `70B`、分组 `128`，将位宽从 `16-bit` 拨至 `4-bit`。观察权重显存从 `140.0 GB`（双卡 H100 才放得下）直降至 `36.4 GB`（单卡 80 GB 轻松部署且预留超 40 GB 给 KV Cache），有效位宽仅多出 $20 / 128 = 0.16\text{ bit}$（总 `4.16 bits/param`），H100 单流理论吞吐极限从 `23.9 tok/s` 跃升至 `92.1 tok/s`（压缩比 `3.85×`）。
- **拐点实验 2（2-bit 细粒度分组的元数据代价）**：将位宽拨至 `2-bit`，依次对比 Group Size = `256`、`128`、`64`、`32`。当 $g = 32$ 时，元数据开销高达 $(16+2)/32 = 0.56\text{ bit/param}$，有效位宽抬升至 `2.56 bits/param`（额外膨胀 $28\%$）；这也是下文 2-bit 实验中 `g32` 精度逼近 3-bit 但压缩比明显低于纯 2-bit 的定量原因。
- **拐点实验 3（超百亿模型单卡极限）**：将参数量推至 `120B`，测试 `4-bit (g=128)` 需要 `62.3 GB`，而 `2-bit (g=128)` 仅需 `32.1 GB`，H100 理论极限翻倍至 `104.3 tok/s`。

---

### 3. 问题二至五：精度、耗时、极低比特与小模型全维度验证

将讲义第 24–28 页五组核心实验图表定量汇总如下：

#### （1）大模型精度对比：GPTQ vs. Round-to-Nearest（OPT 125M → 175B）

在 OPT 全系列（`125M, 350M, 1.3B, 2.7B, 6.7B, 13B, 30B, 66B, 175B`）上对比 WikiText2 困惑度（Perplexity，越低越好）：

| 位宽设定 | Round-to-Nearest（RTN）表现 | GPTQ 表现 | 核心结论 |
| :--- | :--- | :--- | :--- |
| **4-bit 量化** | 出现严重非单调坍塌：在 **1.3B** 处 PPL 尖峰冲至 $\approx 48$，在 **66B** 处直接暴涨崩溃至 **$\approx 110$**（未量化基线仅 $\approx 9.3$） | 全尺寸曲线几乎与 **FP16 未量化基线完全重合**（66B 约 $9.5$，175B 约 $8.4$ vs. 基线 $8.3$） | 二阶误差补偿彻底消除了大模型 4-bit 的离群崩溃现象 |
| **3-bit 量化** | **全线灾难性崩溃**：1.3B 飙升至 $\approx 1.3 \times 10^4$，2.7B 峰值达 **$1.6 \times 10^4$**，即便在 66B / 175B 仍高达 $6.1 \times 10^3$ 与 $7.3 \times 10^3$ | 全尺寸稳定贴合 FP16 基线底部（66B / 175B 维持在 $10$ 以内，175B 仅约 $8.68$） | 在 3-bit 极端压缩下，GPTQ 是首个让 175B 模型保持可用生成能力的后训练量化方法 |

#### （2）量化耗时随模型规模的扩展性（单张 A100）

- **GPTQ**：在 OPT 与 BLOOM 两条曲线上均呈现**近乎完美的线性扩展**——13B 约 `0.35 h`、30B 约 `0.75 h`、66B 约 `1.6 h`、**OPT-175B 仅需约 `4.2 h`**、**BLOOM-176B 仅需约 `3.8 h`**（单卡 A100 完成全部层的 Cholesky 与分块更新）；
- **ZeroQuant-LKD 对比**：仅量化一个 **1.3B** 模型就需要 **`3 h`**——GPTQ 用接近的耗时完成了规模大 **$135\times$** 的千亿模型压缩。

#### （3）极限 2-bit 分组量化可行性（OPT-175B & BLOOM-176B）

配合细粒度分组（`g128` → `g64` → `g32`），GPTQ 在极端的 2-bit 下依然未崩溃，且困惑度随分组缩小单调逼近 3-bit 与 FP16 基线（讲义第 27 页柱状图读数）：

| 模型 | FP16 基线 | GPTQ 2-bit (`g128`) | GPTQ 2-bit (`g64`) | GPTQ 2-bit (`g32`) | GPTQ 3-bit（无分组） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OPT-175B** | `8.34` | `9.58`（$2.14\text{ bit}$） | `9.18`（$2.28\text{ bit}$） | `8.94`（$2.56\text{ bit}$） | `8.68`（$3.00\text{ bit}$） |
| **BLOOM-176B** | `8.11` | `9.55`（$2.14\text{ bit}$） | `9.17`（$2.28\text{ bit}$） | `8.83`（$2.56\text{ bit}$） | `8.64`（$3.00\text{ bit}$） |

#### （4）小模型横向对比：ResNet-18 / ResNet-50（4-bit & 3-bit）

在经典视觉模型 `RN18-4bit`、`RN18-3bit`、`RN50-4bit`、`RN50-3bit` 上对比高精度但昂贵的 PTQ 方法（`AdaRound`、`BRECQ`、`OBQ`）与此前最快的基线 `AdaQuant`（Top-1 准确率 %）：
- **4-bit 下**：GPTQ（RN18 $\approx 69.4\%$，RN50 $\approx 75.8\%$）与 AdaRound、BRECQ、OBQ 持平，逼近未量化基线，稳定优于 AdaQuant；
- **3-bit 下**：此前最快的 **AdaQuant** 出现明显掉点（RN18 跌至 $\approx 59\%$，RN50 跌至 $\approx 65\%$），而 **GPTQ**（RN18 $\approx 68\%$，RN50 $\approx 75\%$）与耗时昂贵的 AdaRound / BRECQ 处于同一梯队，仅略低于逐行贪心 OBQ 约 1%–2%，同时速度高出数个数量级。

---

## 五、生产级源码逐行拆解：`GPTQ-for-LLaMa` 与 `AutoGPTQ`

课程以开源社区代表实现 [`GPTQ-for-LLaMa/blob/triton/gptq.py`](https://github.com/qwopqwop200/GPTQ-for-LLaMa/blob/triton/gptq.py) 与高层封装库 **AutoGPTQ** 为蓝本，展示如何将上述数学方程落成仅几十行核心 PyTorch 代码。

### 1. 初始化与层权重统一重排（`__init__`）

不同 PyTorch 层类型的权重张量布局各异，初始化阶段先统一规整为二维矩阵 $W \in \mathbb{R}^{d_{\text{row}} \times d_{\text{col}}}$，再为海森矩阵分配 $(d_{\text{col}}, d_{\text{col}})$ 显存：

```python
def __init__(self, layer):
    self.layer = layer
    self.dev = self.layer.weight.device
    W = layer.weight.data.clone()
    if isinstance(self.layer, nn.Conv2d):
        W = W.flatten(1)                # [C_out, C_in, kH, kW] -> [C_out, C_in*kH*kW]
    if isinstance(self.layer, transformers.Conv1D):
        W = W.t()                       # HuggingFace GPT-2 Conv1D 存储为 [in, out]，需转置
    self.rows = W.shape[0]
    self.columns = W.shape[1]
    self.H = torch.zeros((self.columns, self.columns), device=self.dev)
    self.nsamples = 0
```

### 2. 在线流式海森矩阵累积（`add_batch`）

校准阶段通常包含数百条长序列，无法把全部输入 $X$ 同时堆在显存里一次性做 $2 X X^\top$。源码采用**在线加权移动平均**流式更新 `self.H`：

```python
def add_batch(self, inp, out):
    if len(inp.shape) == 2:
        inp = inp.unsqueeze(0)
    tmp = inp.shape[0]
    if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp.t()                   # 规整为 [d_col, batch * seq_len]
    if isinstance(self.layer, nn.Conv2d):
        unfold = nn.Unfold(
            self.layer.kernel_size,
            dilation=self.layer.dilation,
            padding=self.layer.padding,
            stride=self.layer.stride
        )
        inp = unfold(inp)               # im2col 展开为二维矩阵，统一纳入线性层框架
        inp = inp.permute([1, 0, 2])
        inp = inp.flatten(1)
    self.H *= self.nsamples / (self.nsamples + tmp)
    self.nsamples += tmp
    inp = math.sqrt(2 / self.nsamples) * inp.float()
    self.H += inp.matmul(inp.t())
```

<div class="intuition-box">
<div class="box-label">工程细节深挖：为何先乘 $\sqrt{2/\text{nsamples}}$ 再做矩阵乘？</div>

设已有 $N_0 = \text{nsamples}$ 个样本构成的均值海森 $H_0 = \frac{2}{N_0}\sum_{k=1}^{N_0} X_k X_k^\top$，新来 $\text{tmp}$ 个样本后令 $N_1 = N_0 + \text{tmp}$。上述四行代码计算的是：
$$
H_1 = \frac{N_0}{N_1} H_0 + \left(\sqrt{\frac{2}{N_1}} X_{\text{new}}\right)\left(\sqrt{\frac{2}{N_1}} X_{\text{new}}\right)^\top = \frac{2}{N_1}\left(\sum_{k=1}^{N_0} X_k X_k^\top + X_{\text{new}} X_{\text{new}}^\top\right)
$$
1. **比例缩放不改变补偿解**：将 $H$ 整体乘以正常数 $1/N$ 时，$H^{-1}$ 乘以 $N$，在误差补偿比值 $(H^{-1})_{:,q} / [H^{-1}]_{qq}$ 中因子 $N$ 精确抵消；归一化仅为了让海森对角元量级与校准集大小解耦；
2. **先缩放再乘防止溢出**：注释掉的写法 `# self.H += 2 / self.nsamples * inp.matmul(inp.t())` 在极长序列或大离群激活下可能使 `inp.matmul(inp.t())` 中间结果出现 FP32 上溢或精度损失，将 $\sqrt{2/N_1}$ 提前吸收进 `inp` 即可有效钳制中间值范围。

</div>

### 3. 对角阻尼与三步 Cholesky 逆矩阵重构

在校准前向全部收集完毕后，在进入分块量化循环之前，先对 `H` 施加相对均值阻尼并三步构造上三角预计算矩阵 $G$（代码中记为 `Hinv`）：

```python
damp = percdamp * torch.mean(torch.diag(H))
diag = torch.arange(self.columns, device=self.dev)
H[diag, diag] += damp
H = torch.linalg.cholesky(H)              # 第 1 步：H + λI = L_H L_H^T（下三角）
H = torch.cholesky_inverse(H)             # 第 2 步：利用 L_H 精确求逆得到 (H + λI)^{-1}
H = torch.linalg.cholesky(H, upper=True)  # 第 3 步：分解逆矩阵并直接取上三角 G = Cholesky(H^{-1})^T
Hinv = H
```

- **为何用均值比例阻尼 `percdamp * mean(diag(H))`**（默认 `percdamp = 0.01`）：不同网络层的激活幅值可能相差几个数量级，采用对角线均值的 $1\%$ 自适应缩放 $\lambda$，既能保证奇异或病态输入通道下矩阵严格正定，又不会过度扭曲真实的二阶曲率方向。

### 4. 惰性分块量化主循环与分组 / 激活排序控制

拿到上三角 `Hinv` 后，进入外层分块、内层逐列的核心量化循环（整合讲义第 32–33 页代码）：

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

        # 条件更新分组量化参数（支持动态分组、静态分组与 actorder 列重排）
        if groupsize != -1:
            if not static_groups:
                if (i1 + i) % groupsize == 0:
                    self.quantizer.find_params(W[:, (i1 + i):(i1 + i + groupsize)], weight=True)
            else:
                idx = i1 + i
                if actorder:
                    idx = perm[idx]
                self.quantizer = groups[idx // groupsize]

        # 1. 量化当前列并记录二阶重构损失 (w - q)^2 / G_{jj}^2
        q = quantize(
            w.unsqueeze(1), self.quantizer.scale, self.quantizer.zero, self.quantizer.maxq
        ).flatten()
        Q1[:, i] = q
        Losses1[:, i] = (w - q) ** 2 / d ** 2

        # 2. 计算归一化误差并立刻补偿当前块内剩余列
        err1 = (w - q) / d
        W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
        Err1[:, i] = err1

    # 3. 写回本块量化结果与完整二阶损失（补上 1/2 系数）
    Q[:, i1:i2] = Q1
    Losses[:, i1:i2] = Losses1 / 2

    # 4. 惰性批量更新：单次 BLAS-3 GEMM 将误差补偿至所有后续未量化列
    W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
```

**两个关键工程开关辨析**：
- **`groupsize` 与 `static_groups`**：当 `groupsize != -1`（如 `128`）且 `static_groups=False` 时，每走过一个分组边界就用**经过前面列补偿更新后的最新权重**重新计算该组的 `scale` / `zero`；若启用 `static_groups=True`，则预先按原始列索引算好所有组的量化参数并锁定。
- **`actorder`（在 AutoGPTQ 中命名为 `desc_act`）**：开启后按 `torch.diag(H)` 降序排列列顺序（`perm = torch.argsort(torch.diag(H), descending=True)`），优先量化输入激活方差最大的显著通道，让剩余的次要通道去吸收它们的舍入误差。注意：启用 `desc_act=True` 后，同一物理分组内的权重索引被打散，推理内核需要维护一张列重排索引表 `g_idx`，会略微降低部分定制内核的反量化吞吐；若结合 `static_groups=True` 则可在保留重排精度收益的同时避免推理期查找开销与组内参数错配。

### 5. `AutoGPTQ` 端到端一键量化脚本

在实际工程落地中，可直接通过 `auto_gptq` 配合 C4 随机校准集完成模型量化与 `safetensors` 导出（整理自讲义第 35 页）：

```python
import random
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
from datasets import load_dataset
import torch
from transformers import AutoTokenizer

# 1. 定义基座模型与输出目录
model_id = "gpt2"  # 可替换为任意支持的 CausalLM（如 LLaMA / OPT / Qwen）
out_dir = model_id + "-GPTQ"

# 2. 配置 GPTQ 超参并加载模型与分词器
quantize_config = BaseQuantizeConfig(
    bits=4,
    group_size=128,
    damp_percent=0.01,
    desc_act=False,
)
model = AutoGPTQForCausalLM.from_pretrained(model_id, quantize_config)
tokenizer = AutoTokenizer.from_pretrained(model_id)

# 3. 加载 C4 校准语料并随机切片构造校准样本
n_samples = 1024
data = load_dataset(
    "allenai/c4",
    data_files="en/c4-train.00001-of-01024.json.gz",
    split=f"train[:{n_samples * 5}]",
)
tokenized_data = tokenizer("\n\n".join(data["text"]), return_tensors="pt")

examples_ids = []
for _ in range(n_samples):
    i = random.randint(0, tokenized_data.input_ids.shape[1] - tokenizer.model_max_length - 1)
    j = i + tokenizer.model_max_length
    input_ids = tokenized_data.input_ids[:, i:j]
    attention_mask = torch.ones_like(input_ids)
    examples_ids.append({"input_ids": input_ids, "attention_mask": attention_mask})

# 4. 执行 GPTQ 量化（开启 Triton 加速核）
model.quantize(examples_ids, batch_size=1, use_triton=True)

# 5. 保存量化权重与分词器
model.save_quantized(out_dir, use_safetensors=True)
tokenizer.save_pretrained(out_dir)
```

---

## 六、GPTQ 的根本局限、方法定位与下讲衔接

### 1. 两大核心局限

尽管 GPTQ 在低比特权重量化上取得了巨大成功，但系统工程师在生产部署时必须清醒认识其两条硬边界：

1. **理论计算量（FLOPs）并未减少**：GPTQ 属于 **W4A16 / W3A16**（低比特权重 + FP16 激活）方案，计算时必须先将低比特权重反量化回 FP16 再执行 FP16 矩阵乘。因此：
   - 在**单批次或小批次 Decode** 阶段（访存受限），压缩权重带宽能带来 $3\times$–$4.5\times$ 实打实的端到端提速；
   - 一旦进入**大批量 Prefill 或高并发 Batch Decode**（算术强度超过硬件 Roofline 拐点进入计算受限区），反量化指令反而成为额外开销，速度可能**持平甚至略慢于原生 FP16**！
2. **仅聚焦权重量化，未处理激活量化**：输入激活与 KV Cache 依然维持 FP16 精度。若希望真正动用 INT8 / FP8 Tensor Core 将峰值算力翻倍（W8A8），必须解决激活值中动态出现的通道级离群点（详见 [Lecture 16](../lec16-quantization1/) 中 `LLM.int8()` 及后续 SmoothQuant / FP8 路线）。

### 2. 量化范式系统定位速查

| 量化路线 | 典型代表 | 权重 / 激活位宽 | 核心受益工作区 | 主要局限 |
| :--- | :--- | :---: | :--- | :--- |
| **混合精度离群分解** | `LLM.int8()` | W8A8 + 离群 FP16 | 显存减半（无校准） | 离群切分同步开销大，延迟往往慢于 FP16 |
| **二阶误差补偿 PTQ** | **GPTQ** | W4A16 / W3A16 / W2gA16 | **Memory-bound 解码**（显存省 $4\times$，单流提速 $3\times$–$4.5\times$） | 理论 FLOPs 不减；高批大小下失去提速优势 |
| **微调期量化底座** | **QLoRA**（[L18](../lec18-peft/)） | NF4 冻结底座 + BF16 LoRA | 极低显存微调 65B+ 模型 | 推理前反量化开销，侧重训练显存而非极致吞吐 |

### 3. 下讲预习文献（对应 [Lecture 18 · 参数高效微调 PEFT](../lec18-peft/)）

1. Yaoming Zhu, Jiangtao Feng, Chengqi Zhao, Mingxuan Wang, Lei Li. *Counter-Interference Adapter for Multilingual Machine Translation*. EMNLP 2021.
2. Edward J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR 2022.
3. Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023.

---

## 七、全讲核心总结与工程自测

<div class="takeaway">

**GPTQ 二阶权重量化核心速查卡**

1. **优化目标**：逐层最小化输出二次重建误差 $\arg\min_{\widehat{W}} \|WX - \widehat{W}X\|_2^2$，各行完全解耦，共享精确常系数海森矩阵 $H = 2 X X^\top \in \mathbb{R}^{d_{\text{col}} \times d_{\text{col}}}$。
2. **三大算法与系统飞跃**：
   - **任意固定列序**：全行共享同一份 $H_F^{-1}$，逆矩阵更新次数缩减 $d_{\text{row}}\times$，复杂度降至 $O(\max(d_{\text{row}} d_{\text{col}}^2, d_{\text{col}}^3))$；
   - **惰性批量更新**：块内局部更新 + 块外单次 BLAS-3 GEMM（$W_{:, (i+B):} \leftarrow W_{:, (i+B):} - E \cdot G_{i:(i+B), (i+B):}$），打满 GPU 算力；
   - **阻尼 Cholesky 预计算**：$G = \operatorname{Cholesky}((2XX^\top + \lambda I)^{-1})^\top$ 一次性给出所有动态行切片，彻底根除迭代求逆导致的数值不定性。
3. **关键实测坐标**：单张 A100 约 **4.2 小时** 即可量化 **OPT-175B**；3-bit 下 OPT-175B 在 A100 上从 5 卡缩至 **1 卡**、单 Token 延迟从 `230 ms` 降至 `71 ms`（**$3.24\times$**），A6000 上从 8 卡缩至 **2 卡**、延迟从 `589 ms` 降至 `130 ms`（**$4.53\times$**）；配合分组 `g32` 可将 2-bit 困惑度压低至接近 3-bit 水平。
4. **核心局限**：属于 **Weight-only（W4A16/W3A16）** 压缩，理论 FLOPs 不变，仅在访存受限的小批次解码阶段加速显著，未对激活与 KV Cache 做低比特量化。

</div>

{% details 自测题 1：在 `gptq.py` 源码中，`d = Hinv1[i, i]`，为何计算误差向量写成 `err1 = (w - q) / d`（除以 $d$ 的一次方），而计算重构损失却写成 `Losses1[:, i] = (w - q) ** 2 / d ** 2` 再整体除以 `2`（除以 $d$ 的平方）？ %}

因为源码中的 `Hinv` 并不是原始逆海森 $H^{-1}$，而是经过 `torch.linalg.cholesky(H_inv, upper=True)` 得到的**上三角 Cholesky 因子 $G$**（满足 $H^{-1} = G^\top G$）。

由第三节归纳证明，在第 $q$ 步时，动态逆海森 $H_{F_q}^{-1}$ 与上三角矩阵 $G$ 满足：
$$
[H_{F_q}^{-1}]_{qq} = G_{q,q}^2 = d^2, \qquad (H_{F_q}^{-1})_{q, q:} = G_{q,q} \cdot G_{q, q:} = d \cdot G_{q, q:}
$$

1. **补偿更新项**：
   $$
   \delta_{:, q:} = -\frac{w - q}{[H_{F_q}^{-1}]_{qq}} (H_{F_q}^{-1})_{q, q:} = -\frac{w - q}{d^2} \cdot (d \cdot G_{q, q:}) = -\left(\frac{w - q}{d}\right) G_{q, q:}
   $$
   因此外积左因子 `err1` 只需除以 $d$ 的一次方即可与 `Hinv1[i, i:]` 相乘得到精确补偿量。
2. **二阶重构损失项**：
   $$
   \Delta L_q = \frac{1}{2} \frac{(w - q)^2}{[H_{F_q}^{-1}]_{qq}} = \frac{1}{2} \frac{(w - q)^2}{d^2}
   $$
   这里分子没有额外乘上 $G_{q,q}$ 来约分，分母必须保留完整的 $[H_{F_q}^{-1}]_{qq} = d^2$，并在块末统一除以 `2`。

{% enddetails %}

{% details 自测题 2：既然 GPTQ 4-bit（`g=128`）不减少理论 FLOPs，在 NVIDIA H100 SXM（BF16 峰值 $989\text{ TFLOPS}$，HBM3 带宽 $3.35\text{ TB/s}$）上，对于隐藏维度 $d_{\text{in}} = d_{\text{out}} = 8192$ 的线性层，大约在多大的并发批大小 $B^*$ 以上，W4A16 将从访存受限转入计算受限、失去相对 FP16 的理论加速优势？ %}

计算线性层 $Y = X W$（$X \in \mathbb{R}^{B \times d_{\text{in}}}$，$W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$）在 W4A16 下的算术强度：
- **总浮点计算量**：仍为 FP16/BF16 矩阵乘的 $2 B d_{\text{in}} d_{\text{out}}\text{ FLOPs}$；
- **总 HBM 读写字节数**：权重 $W$ 有效位宽为 $b_{\text{eff}} = 4 + \frac{20}{128} = 4.15625\text{ bits} \approx 0.52\text{ bytes/param}$，激活 $X$ 与输出 $Y$ 仍为 2 字节/元素。在中等批大小 $B \ll d_{\text{in}}$ 时，访存量由权重读取主导：
  $$
  \text{Bytes}_{\text{W4A16}} \approx 0.52\, d_{\text{in}} d_{\text{out}} + 2 B (d_{\text{in}} + d_{\text{out}})
  $$
- **硬件临界算术强度**：$I^*_{\text{H100}} = \dfrac{989\text{ TFLOPS}}{3.35\text{ TB/s}} \approx 295\text{ FLOP/byte}$。

令 W4A16 的算术强度达到硬件拐点 $I_{\text{W4A16}} = I^*_{\text{H100}}$：
$$
\frac{2 B^* d^2}{0.52\, d^2 + 4 B^* d} = 295
\implies 2 B^* = 295 \times \left(0.52 + \frac{4 B^*}{8192}\right)
\implies 2 B^* \approx 153.4 + 0.144 B^*
\implies B^* \approx \mathbf{83}
$$

对比之下，原生 FP16 权重的临界拐点约为 $B^*_{\text{FP16}} \approx 320$：
- 当 $B < 83$（典型小批次在线解码）：两者均处于访存受限区，W4A16 凭 $\approx 3.85\times$ 更低的权重读取量获得近 $3.8\times$ 理论提速；
- 当 $83 \le B < 320$：W4A16 率先触及算力天花板，提速比随 $B$ 增大单调收缩；
- 当 $B \ge 320$（高并发解码或 Prefill）：两者同时进入 FP16 计算受限区，由于 W4A16 还需承担寄存器内解包与反量化指令开销，吞吐将持平甚至略低于原生 FP16。

{% enddetails %}

{% details 自测题 3：在 OPT-175B 的极低比特部署选型中，如果显存预算极度紧张，如何在「GPTQ 2-bit (`g32`)」与「GPTQ 3-bit（无分组，逐行量化）」之间权衡？请定量比较二者的有效位宽、权重显存与困惑度表现。 %}

依据分组有效位宽公式 $b_{\text{eff}} = b + \frac{16 + b}{g}$ 与讲义第 27 页 OPT-175B 实测结果：

1. **GPTQ 2-bit (`g32`)**：
   - 有效位宽：$2 + \frac{16 + 2}{32} = \mathbf{2.5625\text{ bits/param}}$；
   - 175B 权重显存：$175 \times 2.5625 / 8 \approx \mathbf{56.1\text{ GB}}$；
   - WikiText2 困惑度：**`8.94`**（较 FP16 基线 `8.34` 上升 `0.60`）。
2. **GPTQ 3-bit（逐行量化，$g = d_{\text{col}} \ge 12288$）**：
   - 有效位宽：$\approx \mathbf{3.00\text{ bits/param}}$（每行仅 1 对 `scale`/`zero`，摊销小于 $0.002\text{ bit}$）；
   - 175B 权重显存：$175 \times 3.00 / 8 \approx \mathbf{65.6\text{ GB}}$；
   - WikiText2 困惑度：**`8.68`**（较 FP16 基线 `8.34` 仅上升 `0.34`）。

**工程权衡结论**：
- 在单张 80 GB A100/H100 部署 175B 时，**3-bit 无分组**（65.6 GB）虽比 2-bit `g32` 多占约 **9.5 GB** 权重显存，但困惑度明显更优（`8.68` vs `8.94`），且无需在核函数内频繁加载细粒度组参数，计算访存更规整；
- 仅当那额外的 9.5 GB 显存必须让渡给长上下文 KV Cache（或需要把模型塞入 64 GB 显存边界）时，2-bit `g32`（或折中方案 2-bit `g64`，约 `49.9 GB`、PPL `9.18`）才具备优先选用价值。

{% enddetails %}

{% details 自测题 4：为什么开启 `desc_act=True`（即 `actorder`）通常能降低 GPTQ 量化困惑度？在工程部署中，`static_groups=False` 与 `desc_act=True` 组合会带来什么推理隐患？ %}

1. **精度提升机理**：在 LLM 的线性层中，输入激活的不同特征通道方差高度不均衡（存在显著通道 / 离群通道，其对应的海森对角元 $H_{jj} = 2 \sum_t x_{j,t}^2$ 极大）。按默认自然列序量化时，若某些高显著通道恰好位于矩阵右侧末尾，轮到它们量化时左侧列已被锁死，剩余可用于误差补偿的未量化列所剩无几。开启 `desc_act=True` 按 `diag(H)` 降序重排后，最重要的输入通道被安排在最前面量化，此时身后有几乎全部次要通道充当缓冲池吸收其舍入误差，从而显著压低整层输出重建误差。
2. **推理期隐患与权衡**：
   - 若 `desc_act=True` 且 `static_groups=False`，量化阶段是在重排后的列序上每 `groupsize` 列切一个分组；推理还原回原始输入通道顺序后，同一组 `scale`/`zero` 对应的权重在内存中变得**不连续**，反量化核函数被迫对每一列查表读取 `g_idx`（列到分组的映射索引），造成非连续访存与寄存器压力，显著拉低自定义 CUDA/Triton 内核的解码速度；
   - 若同时开启 `static_groups=True`（或对权重与前一层输出通道做离线协同重排），即可保持分组在物理内存上的连续性，在多数模型上兼得精度与推理速度。

{% enddetails %}
