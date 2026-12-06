<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 稀疏路由与架构演进</div>
    <p>从 Switch Transformer Top-1 路由到 DeepSpeed-MoE 共享专家与 DeepSeek 细粒度切分，解耦总参数容量与单 Token 计算量。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · 专家并行与 All-to-All 通信</div>
    <p>拆解 GShard 专家切分、跨卡 KV Cache 约束下的 Token 往返路径，以及负载均衡损失防路由坍塌的梯度机制。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · 推理系统与多维并行协同</div>
    <p>剖析 DeepSpeed-MoE 融合门控核（>6× 降延迟）、层级 All-to-All 与 EP×ES×TP×DP 四维并行拓扑，最大化集群聚合带宽。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · DeepSeek-V3 与工程源码拆解</div>
    <p>逐项核对 670B 模型 256 专家配置与参数账本，贯通 DeepSeek-V3 <code>model.py</code> 与 DeepSpeed <code>MoE</code> / <code>Experts</code> 源码实现。</p>
  </div>
</div>

本讲（主讲人：CMU LTI **Lei Li**）系统剖析混合专家模型（**Mixture-of-Experts**，MoE）的算法结构与分布式训练/推理系统架构，完整覆盖 **Switch Transformer**、**GShard**、**ST-MoE**、**DeepSpeed-MoE** 与 **DeepSeek-V3（670B）** 五大工业级里程碑，并深入 `DeepSeek-V3` 与 `DeepSpeed` 源码级实现。前序基础见 [Lecture 05 · LLM 架构与预训练](../lec05-llm-architecture/)、[Lecture 12 · 分布式数据并行 DDP](../lec12-data-parallel/) 与 [Lecture 13 · 模型与流水线并行](../lec13-model-parallel/)；后续显存分片与异构推理延伸见 [Lecture 15 · ZeRO 显存优化](../lec15-zero/) 与 [Lecture 28 · Mooncake 与 KTransformers 异构推理](../lec28-mooncake-ktransformers/)。

---

## 一、为什么需要稀疏架构：稠密扩展的算力墙

### 1.1 稠密大模型的训练代价基线

大语言模型扩展律表明，增大参数量与训练数据量可持续降低交叉熵损失。然而对于**稠密模型**（Dense Model），每一个输入 Token 都必须激活全部权重参数，其单步前反向训练总浮点运算量近似为 $C \approx 6 \Phi D$（$\Phi$ 为总参数量，$D$ 为训练 Token 总数）。当 $\Phi$ 迈入千亿级后，纯算力成本迅速逼近集群物理与经济极限：

| 稠密模型 | 参数规模（Model Size） | 训练硬件集群（Hardware） | 训练耗时（Days to Train） |
| :--- | :---: | :---: | :---: |
| **Megatron-LM GPT-2** | 8.3B | 512 × V100 GPU | 9.2 days |
| **OPT** | 175B | 992 × A100 GPU | 56 days |
| **MT-NLG** | 530B | 2,200 × A100 GPU | 60 days |
| **PaLM** | 540B | 6,144 × TPU v4 | 57 days |

### 1.2 条件计算与 MoE 的核心系统收益

**稀疏模型**（Sparse Model）通过**条件计算**（Conditional Computation）打破「参数量 $\equiv$ 单 Token 计算量」的硬绑定——**混合专家模型**（MoE）正是其中最具代表性的架构范式。其系统级收益体现在两个核心维度：

1. **预训练收敛显著提速**：在相同的单 Token 计算预算（FLOPs）下，MoE 以数倍乃至数十倍的总参数容量换取更低的验证损失；在达到同等模型质量时，预训练吞吐可较稠密基线提升数倍（如后文 DeepSpeed-MoE 实测的 **5×** 吞吐增益）。
2. **同等总参数量下推理更快**：相比总参数量相同的稠密模型，MoE 在每个前向步骤中仅激活一小部分子网络，显著削减单 Token 的矩阵乘 FLOPs 与活跃权重访存字节数（但代价是静态显存仍需承载全部专家权重，这一矛盾正是 MoE 推理系统设计的核心焦点）。

<div class="intuition-box">
<div class="box-label">概念辨析 · Transformer MoE ≠ 经典统计学习中的 MoE</div>

切勿将现代 **Transformer MoE 架构**与经典机器学习中的 **Mixture-of-Experts Learning** 混淆：

- **经典 MoE 学习**（Jacobs et al.）：是一种集成学习算法，训练多个完整且独立的预测器模型，由门控网络输出所有预测器的**稠密加权平均**，不以降低计算量为目标。
- **Transformer MoE 层**：在单个 Transformer Block 内部，仅将**前馈网络**（FFN）替换为「多个并行专家子网络 + 逐 Token 稀疏路由门控」，每个 Token 仅触发极少数（如 $k=1, 2, 8$）专家执行条件计算。

</div>

---

## 二、Transformer MoE 架构与路由数学原理

### 2.1 Switch Transformer 与 Top-k 门控路由

标准 Transformer 层的核心子模块为 `Multi-Head Attention → Add & Norm → Feed Forward → Add & Norm`。Transformer MoE 保留多头注意力层、残差连接与归一化层不变，仅将 **Feed Forward（FFN）** 替换为由 $N$ 个结构相同的专家网络 $\{E_1, \dots, E_N\}$ 与一个轻量级线性**路由器**（Router / Gating Network）组成的 MoE 层。

在 **Switch Transformer**（Fedus et al., JMLR 2022）中，作者将激活专家数简化至极致 $k = 1$：每个输入 Token 的隐藏状态 $h_t \in \mathbb{R}^d$ 仅路由通过**单个**被选中的 FFN 专家。设每个专家为标准两层 ReLU FFN：

$$\text{FFN}(x) = \max(0,\, x \cdot W_1 + b_1) \cdot W_2 + b_2$$

路由器通过线性投影矩阵 $W \in \mathbb{R}^{d \times N}$ 计算当前 Token 对各专家的路由 logits，再经由 Softmax 归一化为概率分布。将单专家扩展至一般化的 **Top-k 门控**（Top-k Gating），完整前向方程如下：

<div class="formula-card">
<div class="box-label">核心方程 · Transformer MoE 的 Top-k 门控前向计算</div>

1. **专家前向**：第 $i$ 个专家为独立参数化的前馈子网络
   $$E_i(h) = \text{FFN}_i(h), \qquad i \in \{1, 2, \dots, N\}$$
2. **稀疏截断算子**（$\text{TopK}$ / $\text{KeepTopK}$）：仅保留得分最高的前 $k$ 个分量，其余置为 $-\infty$
   $$\text{TopK}(v, k)_i = \begin{cases} v_i & \text{if } v_i \text{ is in the top } k \text{ elements of } v \\ -\infty & \text{otherwise} \end{cases}$$
3. **门控概率分布与加权聚合输出**：
   $$G(x) = \text{Softmax}\big(\text{TopK}(h_t \cdot W,\, k)\big), \qquad y = \sum_{i=1}^{N} G(x)_i \, E_i(h_t)$$

> 经由残差连接叠加后，当前层输出为 $h_{\text{out}} = h_t + y$。当 $v_i = -\infty$ 时 $e^{-\infty} = 0$，故 $G(x)_i = 0$，工程实现中只需对 $G(x)_i > 0$ 的 $k$ 个专家实际执行矩阵运算。

</div>

{% details 展开推导：为什么 Top-1（Switch Transformer）仍必须乘以标量门控权重 $G(x)_i$？ %}

直觉上，当 $k=1$ 时只选中唯一专家 $i^* = \arg\max_j (h_t \cdot W)_j$，似乎可以直接输出 $y = E_{i^*}(h_t)$ 而省去乘法 $\otimes$。**这种写法在反向传播中会彻底破坏路由器训练**：

1. **若省略标量乘法**（$y = E_{i^*}(h_t)$）：由于离散索引选取 $i^* = \arg\max_j z_j$ 几乎处处梯度为零（在决策边界处不可导），路由器权重 $W$ 根本不在计算图的可微路径上，导致 $\frac{\partial \mathcal{L}}{\partial W} \equiv 0$，路由器将永远停留在随机初始化状态。
2. **保留标量乘法**（$y = g_{i^*} \cdot E_{i^*}(h_t)$）：注意在 Switch Transformer 的 Top-1 实现中，先对全部 $N$ 个 logits 做 Softmax 得 $p_i = \frac{e^{z_i}}{\sum_{j=1}^N e^{z_j}}$，再取选中专家对应的概率值 $g_{i^*} = p_{i^*}$（若在 $k=1$ 时先 $\text{TopK}$ 再 $\text{Softmax}$，则唯一非 $-\infty$ 项经 Softmax 后恒等于常数 $1$，同样丢失梯度！）。
3. **显式梯度推导**：记 $z = h_t W \in \mathbb{R}^N$，$p = \text{Softmax}(z)$，损失对输出 $y$ 的梯度为 $\nabla_y \mathcal{L} \in \mathbb{R}^d$。由链式法则：
   $$\frac{\partial \mathcal{L}}{\partial p_{i^*}} = \langle \nabla_y \mathcal{L},\, E_{i^*}(h_t) \rangle$$
   再结合 Softmax 的雅可比矩阵 $\frac{\partial p_{i^*}}{\partial z_j} = p_{i^*}(\delta_{i^* j} - p_j)$，可得损失对路由器 logits 的梯度：
   $$\frac{\partial \mathcal{L}}{\partial z_j} = \langle \nabla_y \mathcal{L},\, E_{i^*}(h_t) \rangle \cdot p_{i^*}(\delta_{i^* j} - p_j)$$
   进而得到对路由矩阵 $W$ 第 $j$ 列的非零梯度 $\frac{\partial \mathcal{L}}{\partial W_{:,j}} = h_t^\top \frac{\partial \mathcal{L}}{\partial z_j}$。当 $k \ge 2$ 时，采用先 $\text{TopK}$ 再 $\text{Softmax}$ 仍保有非平凡相对概率分布，因而两种归一化顺序皆可产生有效梯度。

{% enddetails %}

### 2.2 跨层动态路由与几何边界解释

**1. 跨层与跨 Token 的差异化激活**

在多层 MoE Transformer 中，专家选择既是 **Token 相关的**，也是 **层级独立的**。例如在输入序列 `"red fox"` 中：

- Token `"red"` 在第 1 层可能激活 `Expert 1`，经过第 2 层注意力融合上下文信息后，隐藏表征发生变化，在第 2 层转而激活 `Expert 3`；
- 同一批次内的 Token `"fox"` 则在第 1 层路由至 `Expert N`，在第 2 层路由至 `Expert 2`。

对于一个含 $L$ 层 MoE、每层 $N$ 个专家的骨干网络，单个 Token 穿行全网的理论路径组合数在 Top-1 下为 $N^L$，在 Top-$k$ 下达到 $\binom{N}{k}^L$，赋予模型极强的条件表征能力。

**2. 专家路由的几何解释（KeepTop1）**

以 3 个路由专家（$N=3, k=1$）为例，忽略偏置项时，路由矩阵 $W = [w_1, w_2, w_3] \in \mathbb{R}^{d \times 3}$ 的每一列向量 $w_i \in \mathbb{R}^d$ 均可视为第 $i$ 个专家的**质心方向**（Expert Centroid）。Token 隐藏状态 $h \in \mathbb{R}^d$ 被分配给专家 $i$ 的充要条件为：

$$h^\top w_i > h^\top w_j \iff h^\top (w_i - w_j) > 0, \qquad \forall j \neq i$$

{% details 展开推导：路由器如何用线性超平面切分隐藏空间？ %}

1. **多面体锥划分**：对任意一对专家 $(i, j)$，方程 $(w_i - w_j)^\top h = 0$ 定义了一个经过原点的 $(d-1)$ 维**线性超平面**。专家 $i$ 所负责的激活区域 $\mathcal{R}_i = \{h \in \mathbb{R}^d \mid \forall j \neq i,\, (w_i - w_j)^\top h > 0\}$ 是若干半空间的交集，即一个凸多面体锥（Polyhedral Cone）。
2. **与 Voronoi 质心划分的等价条件**：比较 $h$ 到各专家质心 $w_i$ 的欧氏距离平方：
   $$\|h - w_i\|_2^2 = \|h\|_2^2 + \|w_i\|_2^2 - 2 h^\top w_i$$
   当各专家质心具有相同模长 $\|w_1\|_2 = \|w_2\|_2 = \dots = \|w_N\|_2$（或对 $w_i$ 做 $L_2$ 归一化，即余弦路由 Cosine Router）时，最大化内积 $h^\top w_i$ 严格等价于最小化欧氏距离 $\|h - w_i\|_2$——此时线性决策边界正是质心之间的垂直平分面，即隐藏空间上的 **Voronoi 划分**。若 $\|w_i\|_2$ 不相等，模长更大的专家对应的超平面会向其他专家偏移，这在几何上也直观解释了为什么未约束的路由器容易产生「强专家吞并整个空间」的路由坍塌。

{% enddetails %}

### 2.3 共享专家与路由专家（Shared vs. Routed Experts）

在纯路由 MoE 中，所有 Token 都必须依赖不同路由专家处理基础语法、通用标点与高频语义模式，这会迫使多个路由专家各自重复学习同一套通用知识，造成严重的**参数冗余**。

最早由 **DeepSpeed-MoE**（Rajbhandari et al., 2022，Residual-MoE）提出、后被 **DeepSeekMoE** 发扬光大的**共享–路由混合专家结构**（Shared + Routed Experts）从根本上解决了这一问题：

- **共享专家**（Shared Expert）：每个输入 Token **无条件**通过固定数量的共享专家 FFN，专门吸收跨上下文的**通用共性知识**（Common Knowledge）。
- **路由专家**（Routed Experts）：路由器通过 $\text{Softmax}(\text{TopK}(h_t \cdot W))$ 挑选 $k$ 个路由专家，专注于编码 **Token 特异的细分知识**（Token-Specific Knowledge），最后与共享专家输出经残差汇总（$\oplus$）合并：

$$y = \underbrace{\sum_{s=1}^{N_s} E_s^{\text{shared}}(h_t)}_{\text{所有 Token 必经路径}} + \underbrace{\sum_{i=1}^{N_r} G(h_t)_i \, E_i^{\text{routed}}(h_t)}_{\text{Top-}k\text{ 稀疏条件路径}}$$

### 2.4 参数量账本剖析：为什么 Mixtral 8×7B 是 47B 而非 56B？

工业界常见命名误区是将 `Mixtral 8x7B` 理解为 $8 \times 7\text{B} = 56\text{B}$ 参数。实际总参数量仅为 **47B**（精确约 46.7B），原因在于 **MoE 只复制 FFN 层，而词嵌入、输出投影、多头注意力与归一化层均在所有专家间全局共享（仅保留 1 份）**。

{% details 展开推导：Mixtral 8×7B 总参数量（46.7B）与单 Token 激活参数量（12.9B）精确核算 %}

参考 Mistral-7B / Mixtral 8×7B 架构规格：层数 $L = 32$，隐藏维度 $d = 4096$，SwiGLU 中间层维度 $d_{\text{ff}} = 14336$，词表大小 $V = 32000$，GQA 查询头 $H_q = 32$、键值头 $H_{kv} = 8$、单头维度 $d_h = 128$，每层路由专家数 $N = 8$、激活数 $k = 2$：

1. **非专家共享参数（全局仅 1 份）**：
   - **词嵌入 + 输出 LM Head**（未绑定）：$2 \times V \times d = 2 \times 32000 \times 4096 \approx 0.262\text{B}$。
   - **单层 GQA 注意力**（$W_Q, W_O \in \mathbb{R}^{4096 \times 4096}$；$W_K, W_V \in \mathbb{R}^{4096 \times 1024}$）：
     $$N_{\text{attn/layer}} = 2 \times 4096^2 + 2 \times (4096 \times 1024) = 41.94\text{M}$$
     32 层合计 $32 \times 41.94\text{M} \approx 1.342\text{B}$。
   - **路由器与 RMSNorm**：32 层路由器 $32 \times (4096 \times 8) \approx 1.05\text{M}$，RMSNorm 约 $0.27\text{M}$。
   - **非专家共享参数小计**：$\Phi_{\text{shared}} \approx \mathbf{1.61\text{B}}$。
2. **专家 FFN 参数（每层复制 $N = 8$ 份）**：
   - 单个 SwiGLU FFN 含三个矩阵（Gate、Up、Down），参数量为 $3 \times d \times d_{\text{ff}} = 3 \times 4096 \times 14336 \approx 176.16\text{M}$。
   - 整网 1 套完整 FFN（32 层）参数量：$32 \times 176.16\text{M} \approx \mathbf{5.637\text{B}}$。（验证单份稠密 Mistral-7B：$1.61\text{B} + 5.64\text{B} \approx 7.24\text{B}$！）
   - 8 套专家总参数量：$8 \times 5.637\text{B} \approx \mathbf{45.10\text{B}}$。
3. **最终总参数 vs 激活参数**：
   $$\Phi_{\text{total}} = 1.61\text{B} + 45.10\text{B} \approx \mathbf{46.7\text{B}} \approx \mathbf{47\text{B}} \quad (\neq 56\text{B})$$
   $$\Phi_{\text{active}} = 1.61\text{B} + 2 \times 5.637\text{B} \approx \mathbf{12.9\text{B}} \quad (\text{仅激活总参数的 } 27.6\%)$$

{% enddetails %}

### 2.5 MoE 的泛化行为与专家特化机制（ST-MoE 实证）

**1. 小数据集上的过拟合风险**

**ST-MoE**（Zoph et al., 2022）在 SuperGLUE 基准上揭示了 MoE 巨大的参数容量在下游微调时的双刃剑效应：

| 下游微调任务 | 数据集规模 | 训练集表现（`train_eval`） | 验证集表现（`validation_eval`） | 工程结论 |
| :--- | :---: | :--- | :--- | :--- |
| **SuperGLUE CB** | 极小数据集 | 稀疏 MoE 极快逼近 **100%**（快于稠密模型） | 稀疏 MoE 在约 **90%–91%** 停滞甚至回落；稠密模型最高达 **95.5%** 并稳定在 **93.5%–95%** | **严重过拟合**：高参数量记忆小样本细节，需提高专家 Dropout 或冻结非专家层 |
| **SuperGLUE ReCoRD** | 较大数据集 | 稀疏 MoE 更快收敛至 **~100%** | 稀疏 MoE 稳定在 **~89.5%**，显著领先稠密基线（**~86.8%**） | **容量红利释放**：数据量充足时，稀疏容量转化为实打实的泛化优势 |

**2. 专家网络究竟学到了什么？**

ST-MoE 通过统计编码器（Encoder）与解码器（Decoder）中各个专家高频接收的 Token 集合，发现了三条反直觉但极具工程指导意义的规律：

- **编码器专家倾向于浅层词汇/句法群组特化**（而非高阶抽象领域如「物理」「法律」）；
- **解码器专家的特化程度明显弱于编码器**；
- **多语言场景下专家不会按语言自动分家**：由于逐 Token 路由与负载均衡损失的双向拉扯，不同语言的 Token 会混合路由至同一批专家（按跨语言句法/词性角色聚类而非按语种隔离）。

下表完整保留 ST-MoE 实测的编码器专家特化统计（原讲义第 12 页）：

| 专家特化类别（Expert Specialization） | 所在层位（Position） | 高频路由样本 Token（Routed Tokens） |
| :--- | :--- | :--- |
| **哨兵占位符**（Sentinel tokens） | Layer 1, Layer 4, Layer 6 | `been <extra_id_4><extra_id_7>floral to <extra_id_10><extra_id_12>...`, `<extra_id_0>...<extra_id_19>` |
| **标点符号**（Punctuation） | Layer 2, Layer 6 | `......... - ..... ). )`, `.... ; : : , & , & & ? & - . , ? .... <extra_id_27>` |
| **连词与冠词**（Conjunctions & articles） | Layer 3, Layer 6 | `The the the the...`, `a and and and and and and and or and a and . the the if ? a designed does been is not` |
| **动词**（Verbs） | Layer 1 | `died falling identified fell closed left posted lost felt left said read miss place struggling falling signed died falling designed based disagree submitted develop` |
| **视觉描述**（颜色与空间位置） | Layer 0 | `her over her know dark upper dark outer center upper blue inner yellow raw mama bright bright over open your dark blue` |
| **专有名词**（Proper names） | Layer 1 | `A Mart Gr Mart Kent Med Cor Tri Ca Mart R Mart Lorraine Colin Ken Sam Ken Gr Angel A Dou Now Ga GT Q Ga C Ko C Ko Ga G` |
| **计数与数字**（书面与阿拉伯数字） | Layer 1 | `after 37 19. 6. 27 I I Seven 25 4, 54 I two dead we Some 2012 who we few lower each` |

---

## 三、MoE 分布式训练：专家并行、通信路径与负载均衡

### 3.1 专家并行（GShard）与四步前向流水

当 MoE 模型总参数达到数百亿至万亿级时，单块 GPU 显存远远无法容纳完整参数与优化器状态。**GShard**（Lepikhin et al., ICLR 2021）提出了面向 MoE 的专用并行维度——**专家并行**（Expert Parallelism，EP），其参数放置遵循极简二分原则：

- **非专家组件跨卡复制**（Replicate across devices）：Embedding、Attention、LayerNorm、Router 在所有工作 GPU 上各存一份完整副本，输入 Batch 按数据并行切分到各卡。
- **专家 FFN 跨卡切分**（Split across devices）：将 $N$ 个专家均匀分片部署到 $P$ 张工作 GPU（每卡持有 $N/P$ 个本地专家，最简情形每卡 1 个专家）。

以 4 卡 4 专家（`GPU1`–`GPU4` 分别持有 `Expert 1`–`Expert 4`）为例，单个 MoE 层的前向执行严格按四步推进：

```text
[本地输入 Token 分片: Batch_1 | Batch_2 | Batch_3 | Batch_4]
   │
   ▼ Step ① 本地复制层前向：Embedding ──▶ Attention ──▶ Router（决定每个 Token 目标专家 ID）
   │
   ▼ Step ② All-to-All Dispatch（跨卡全交换分发）
   │        每张 GPU 将本地 Token 隐藏状态按目标专家 ID 发送至对应 GPU
   │        GPU1 收集全集群发往 Expert 1 的 Token；GPU2 收集发往 Expert 2 的 Token ...
   │
   ▼ Step ③ 本地专家并行计算：GPU_i 独立执行 Expert_i FFN(x)（无跨卡通信）
   │
   ▼ Step ④ All-to-All Combine（跨卡全交换回传）
            将计算完毕的专家输出按原属关系传回各 Token 最初所在的 GPU，供残差相加与下一层使用
```

### 3.2 Token 计算路径、KV Cache 局部性与层间交错

**1. 为什么专家算完后必须立即 All-to-All 回传原设备？**

观察推理或训练中跨两层的 Token 计算路径（原讲义第 17 页，`GPU1` 处理 `batch1: red fox sits`，`GPU2` 处理 `batch2: the weather is`）：

- `GPU1` 的本地显存保存着 `batch1` 在第 1 层与第 2 层的 **KV Cache**；`GPU2` 保存着 `batch2` 的 **KV Cache**。
- **FFN 是逐 Token 独立运算**（无序列内跨 Token 依赖），因此 `batch1` 中某个 Token 可以经第 1 次 All-to-All 临时迁移到 `GPU2` 借用 `Expert 2 FFN` 计算。
- **Attention 是序列级强依赖运算**，下一层（Layer 2）的注意力计算必须读取该序列完整的历史 KV Cache。因此 Token 在 `Expert 2` 完成 FFN 后，**必须通过第 2 次 All-to-All 回到原属设备 `GPU1`**，才能与本地 `layer 2 KV-cache` 汇合并执行下一层 Attention，避免海量 KV Cache 跨卡搬运。

**2. GShard 的交错专家放置（Interleaving Expert）**

每次 MoE 层都需要执行**两次全局 All-to-All 集合通信**（Dispatch + Combine），反向传播同样需要两次 All-to-All。为削减通信频率，GShard 采用了**隔层交错结构**：每隔一层才将 FFN 替换为 MoE 层（即 `Attention + MoE → Attention + Dense FFN` 交替堆叠 $N/2$ 次），直接将整网 All-to-All 通信总次数砍半，同时基本保持同等模型质量。

{% details 展开推导：单层 MoE 的 All-to-All 通信量与计算–通信比建模 %}

设专家并行度为 $P$，每张 GPU 本地持有的微批次 Token 数为 $T_{\text{local}}$，隐藏维度为 $d$，每个 Token 激活 $k$ 个路由专家，通信数据类型占 $b$ 字节（BF16/FP16 下 $b=2$）：

1. **Dispatch 阶段单卡外发通信量**：在负载均衡的理想情形下，本地 $T_{\text{local}}$ 个 Token 共产生 $k T_{\text{local}}$ 份路由请求，其中有 $\frac{1}{P}$ 命中本地专家（无需跨卡），其余 $\frac{P-1}{P}$ 发往其他 $P-1$ 张卡。故单卡发出的字节数为：
   $$V_{\text{dispatch}} = \frac{P - 1}{P} \cdot k \cdot T_{\text{local}} \cdot d \cdot b$$
2. **Combine 阶段单卡回传通信量**：每个发送出去的 Token 均需传回一个同维度的 FFN 输出向量，通信量完全对称：
   $$V_{\text{combine}} = V_{\text{dispatch}} = \frac{P - 1}{P} \cdot k \cdot T_{\text{local}} \cdot d \cdot b$$
3. **前向单层总通信量与反向通信量**：
   - 前向每层单卡双向通信量：$V_{\text{fwd}} = 2 \cdot \frac{P-1}{P} k T_{\text{local}} d b$。
   - 反向传播需将输出梯度 Dispatch 回对应专家 GPU，再将输入梯度 Combine 回原 GPU，通信量同样为 $V_{\text{bwd}} = 2 \cdot \frac{P-1}{P} k T_{\text{local}} d b$。
   - **完整一步（前向 + 反向）单层单卡通信量**：$V_{\text{step}} = 4 \cdot \frac{P-1}{P} k T_{\text{local}} d b$。
4. **本地 FFN 计算量与计算–通信比**（以两矩阵 ReLU FFN $d \to d_{\text{ff}} \to d$ 为例，前向每 Token 约 $4 d d_{\text{ff}}$ FLOPs，SwiGLU 为 $6 d d_{\text{ff}}$ FLOPs）：
   - 负载均衡时每卡前向执行 $k T_{\text{local}}$ 个 Token 的专家计算，FLOPs 为 $F_{\text{fwd}} = 4 k T_{\text{local}} d d_{\text{ff}}$（SwiGLU 为 $6 k T_{\text{local}} d d_{\text{ff}}$）。
   - 计算–通信比（FLOPs / Byte）：
     $$\frac{F_{\text{fwd}}}{V_{\text{fwd}}} = \frac{4 k T_{\text{local}} d d_{\text{ff}}}{2 \frac{P-1}{P} k T_{\text{local}} d b} = \frac{2 P}{P - 1} \cdot \frac{d_{\text{ff}}}{b}$$
   - **关键系统洞察**：$k$ 与 $T_{\text{local}}$ 在分子分母中同时消去！计算–通信比正比于单个专家的宽度 $d_{\text{ff}}$。这也解释了后文 **DeepSeekMoE 细粒度专家切分**（把 $d_{\text{ff}}$ 切小到 $2048$）为何会大幅拉低计算–通信比、从而倒逼出 **组限制路由**（Group-Limited Routing）与 **DeepEP 异步重叠通信库**。

{% enddetails %}

### 3.3 静态显存墙测算：为什么 MoE 必须结合 EP 与 ZeRO？

在混合精度 Adam 训练下，每个参数需占用 $16\text{ bytes}$（FP16 参数 2B + 梯度 2B + FP32 主权重与一/二阶动量 12B）。尽管 Mixtral 8×7B 单 Token 仅激活 12.9B 参数，但优化器仍必须为全部 **47B** 参数维护状态，总静态显存高达 $47 \times 16 \approx \mathbf{752\text{ GB}}$——单卡 80GB H100 根本无从装载！

<div class="interactive-widget" data-widget="llmsys-zero-mem"></div>

**动手观察建议（操作上方分布式显存模拟器）**：
- **实验 1（Mixtral 8×7B 级 47B 模型静态显存压力）**：将参数量 $\Phi$ 调至 `47B`，数据并行卡数 $N_d = 8$。观察在 `Stage 0 (DDP)` 下单卡静态显存高达 `752.0 GB`；即使开启 `ZeRO-2`（仅分片优化器与梯度，保留全量参数），单卡仍需 `164.5 GB`（仅权重一项就占 `94.0 GB`，直接超出单张 80GB H100）；只有进一步切分参数（如引入 **专家并行 EP=8** 切分专家权重，或叠加 **ZeRO-3**）才能压入单卡显存边界。
- **实验 2（DeepSpeed-MoE 52B 模型跨多卡扩展）**：将 $\Phi$ 调至 `52B`（对应后文 `1.3B+MoE-128` 基准模型），将 $N_d$ 从 `8` 递增至 `16`、`32`，对比不同 Stage 下参数/梯度/优化器的显存占比变化，体会「非专家参数走 DP/ZeRO + 专家参数走 EP」的混合分片必要性（详见 [Lecture 15 · ZeRO 显存优化](../lec15-zero/)）。

### 3.4 负载均衡损失：防止路由坍塌的数学机制

若仅用交叉熵语言建模损失训练 MoE，路由器极易陷入**路由坍塌**（Routing Collapse）的马太效应：初始化时略占优势的少数专家收到更多 Token $\to$ 获得更充分的梯度更新 $\to$ 损失下降更快 $\to$ 吸引几乎全部 Token，其余专家彻底「饿死」。这不仅导致总参数容量形同虚设，在专家并行下更会造成灾难性的**木桶效应**（热点 GPU 计算暴涨，其余 GPU 全部空等同步）。

为此，MoE 训练引入可微的**专家级负载均衡辅助损失**（Expert-Level Balance Loss）：

<div class="formula-card">
<div class="box-label">核心方程 · Switch Transformer 专家级负载均衡损失</div>

$$L_{\text{ExpBal}} = \alpha_1 M \sum_{i=1}^{M} f_i P_i$$

其中 $M$ 为专家总数，$\alpha_1$ 为辅助损失权重系数（典型值 $10^{-2}$），对当前批次内 $T$ 个 Token：

- **实际分配比例** $f_i$（不可微离散统计）：分派给专家 $i$ 的 Token 占比
  $$f_i = \frac{\#\text{tokens routed to expert } i}{\#\text{tokens}} = \frac{1}{T} \sum_{t=1}^{T} \mathbb{I}(\text{token } t \to \text{expert } i)$$
- **平均路由概率** $P_i$（可微连续统计）：路由器分配给专家 $i$ 的平均路由权重 $s_{i,t}$
  $$P_i = \frac{1}{\#\text{tokens}} \sum_{t=1}^{T} s_{i,t}$$

</div>

{% details 展开推导：证明均匀分配最小化 $L_{\text{ExpBal}}$，以及不可微 $f_i$ 如何产生有效梯度 %}

**1. 最优解与极端坍塌对比（以 Top-1 为例，此时 $\sum_{i=1}^M f_i = 1$ 且 $\sum_{i=1}^M P_i = 1$）**：

当路由器对每个 Token 趋向置信度分配时，$P_i$ 与 $f_i$ 高度正相关（近似 $f_i \approx P_i$）。由 **Cauchy–Schwarz 不等式**：

$$\left(\sum_{i=1}^{M} 1 \cdot P_i\right)^2 \le \left(\sum_{i=1}^{M} 1^2\right)\left(\sum_{i=1}^{M} P_i^2\right) \implies \sum_{i=1}^{M} P_i^2 \ge \frac{1}{M}\left(\sum_{i=1}^{M} P_i\right)^2 = \frac{1}{M}$$

等号成立当且仅当 $P_1 = P_2 = \dots = P_M = \frac{1}{M}$。代入 $L_{\text{ExpBal}} = \alpha_1 M \sum_{i=1}^M f_i P_i$：

- **完全均匀平衡**（$f_i = P_i = \frac{1}{M}$）：
  $$L_{\text{ExpBal}}^{\text{balanced}} = \alpha_1 M \sum_{i=1}^{M} \frac{1}{M} \cdot \frac{1}{M} = \alpha_1 \quad (\text{与专家总数 } M \text{ 无关，便于调参})$$
- **完全路由坍塌**（所有 Token 涌向专家 1，即 $f_1 = 1, P_1 = 1$，其余为 $0$）：
  $$L_{\text{ExpBal}}^{\text{collapsed}} = \alpha_1 M \cdot (1 \times 1) = \alpha_1 M \quad (\text{惩罚放大了整整 } M \text{ 倍！})$$

**2. 反向传播的梯度方向**：

虽然 $f_i$ 包含离散指示函数 $\mathbb{I}(\cdot)$ 无法求导（在自动微分中视为常数权重 `stop_gradient`），但 $P_i = \frac{1}{T}\sum_t s_{i,t}$ 对路由器参数 $W$ 处处可微：

$$\nabla_W L_{\text{ExpBal}} = \alpha_1 M \sum_{i=1}^{M} f_i \, \nabla_W P_i$$

梯度的物理语义极其清晰：**当前接收 Token 越多的专家（$f_i$ 越大），它在损失中给对应平均概率 $P_i$ 施加的负向惩罚权重就越重**。梯度下降会精准压低过载专家的路由 logits，同时把概率质量挤向低负载专家，直至各专家负载收敛至均匀分布。

{% enddetails %}

---

## 四、MoE 高性能推理与 DeepSpeed-MoE 全栈优化

### 4.1 MoE 推理的性能瓶颈与系统设计目标

MoE 推理性能同时受限于三大核心硬件因素：
1. **总体模型规模**（Overall Model Size）：默认实现必须将**全部专家常驻 GPU HBM 显存**，显存容量需求随专家数线性膨胀；
2. **激活专家数量**（Activated Experts）：决定单步浮点计算量与实际需要从 HBM 流式读取的权重字节数；
3. **集群总内存带宽**（Overall Memory Bandwidth）：自回归 Decode 阶段批次较小时高度 **Memory-Bound**，延迟直接取决于从 HBM 读取活跃专家权重的速度。

针对上述瓶颈，**DeepSpeed-MoE**（Rajbhandari et al., ICML 2022）确立了四条协同的推理系统设计准则：

1. **最小化单设备关键数据路径，最大化集群可达成聚合显存带宽**（Minimize critical data path per device, maximize achievable aggregate memory bandwidth）；
2. **同路径 Token 分组路由**：将共享同一关键数据路径（分配至同一专家）的输入 Token 聚合在一起处理，削减单卡重复访存并榨干每卡 HBM 带宽；
3. **并行感知的通信调度优化**（Parallelism-coordinated communication optimization）；
4. **深度优化 Transformer 与 MoE 专用 CUDA 核函数**，消除逐算子细碎开销。

### 4.2 专家并行与张量并行的四维协同拓扑

当集群 GPU 总数大于单层专家数，或单个专家/注意力层在低延迟推理下需要更细粒度切分以聚合多卡 HBM 带宽时，单一 EP 维度不再够用。DeepSpeed-MoE 对 **非专家参数（Attention）** 与 **专家参数（MLP）** 实施**解耦的多维并行切分**（原讲义第 22 页，DeepSpeed-MoE Figure 7）：

以 **总计 16 张 GPU、每层 8 个专家** 为例，系统将同一组 16 张 GPU 映射为两套正交的逻辑并行网格：

| 参数子集 | 并行组合与切分度 | GPU 物理映射方式 | 涉及的集合通信 |
| :--- | :--- | :--- | :--- |
| **非专家参数**（Attention 等） | **DP = 4 × TP = 4**（Tensor-Slicing = 4） | 16 卡分为 4 个数据并行组（`GPU 0–3`, `4–7`, `8–11`, `12–15`）；组内 4 卡按张量切片切分 Attention 权重（通常在节点内 NVLink 上） | 仅 TP 组内执行 **AllReduce**；DP 组间**无通信** |
| **专家参数**（MLP Experts） | **EP = 8 × ES = 2**（Expert-Slicing = 2） | 8 个专家跨 8 个 EP 槽位分布；每个专家再按张量切片切为 2 份跨卡存放（如 Expert 0 切分在 `GPU 0` 与 `GPU 8`，Expert 7 切分在 `GPU 7` 与 `GPU 15`） | EP 维度执行 **All-to-All**；ES 切片对间执行 **AllGather**（汇聚同一专家切片所需 Token）与 **AllReduce**（合并切片输出） |

验证设备总数守恒：$\text{DP} \times \text{TP} = 4 \times 4 = 16$，且 $\text{EP} \times \text{ES} = 8 \times 2 = 16$。通过将 1 个专家切到 2 张 GPU 上（Expert Slicing），该专家的权重读取获得了 $2\times$ 的聚合 HBM 带宽，从而压低单步关键路径延迟。

### 4.3 MoE 专用核融合与层级 All-to-All 通信

**1. MoE 算子核优化（MoE Kernel 延迟降低 > 6×）**

原生 PyTorch 实现 MoE 门控与 Token 分发会触发数十次细碎小核（Softmax、TopK、One-Hot 掩码构造、Cumsum 计算槽位偏移、稀疏 Scatter/Gather、Einsum 矩阵乘），造成严重的 Kernel Launch 与 HBM 读写税（详见 [Lecture 08 · Transformer GPU 加速](../lec08-transformer-acc/)）。DeepSpeed-MoE 采取两项定向优化：

- **融合门控核**（Fused Gating Kernel）：将整个门控计算、Top-k 选择、容量截断与索引偏移计算合并为**单个 CUDA Kernel**；
- **稠密 Token–专家映射表**（Dense Token-to-Expert Mapping Table）：用紧凑的 $O(T \cdot k)$ 稠密索引映射表彻底取代原有 $O(T \cdot E \cdot C)$ 的巨型稀疏 One-Hot 派发矩阵，大幅削减显存占用与无效零元素运算。
- **实测收益**：MoE Kernel 相关延迟降低 **6× 以上**。

**2. 优化 All-to-All 集合通信**

朴素跨节点 All-to-All 要求集群内任意两张 EP 卡直接点对点通信，随着 EP 设备数 $P$ 增长，小消息数量激增且跨机 NIC 竞争加剧，**通信延迟随设备数近似线性恶化**。DeepSpeed-MoE 提出两项关键通信优化：

- **层级 All-to-All**（Hierarchical All-to-All）：利用「节点内 NVLink 带宽远高于节点间 InfiniBand/RDMA」的物理层级特性，将单步全局 All-to-All 拆解为「节点内高带宽 Gather/重排 $\to$ 节点间大包合并传输 $\to$ 节点内局部 Scatter」，显著减少跨节点通信跳数并提升单次 RDMA 消息包粒度。
- **并行协同通信调度**（Parallelism-Coordinated Communication Optimization）：感知模型当前的 TP/DP/EP 混合布局——由于同一 TP 组内的多张 GPU 在 Attention 结束后持有**完全相同的完整 Token 激活副本**，系统无需让每张卡重复向外部节点发送冗余副本，而是先按并行度协调本地切分与调度顺序，将跨节点 All-to-All 通信量按 TP 度成比例削减。

### 4.4 训练与推理端到端实测基准（DeepSpeed-MoE）

**1. 预训练验证损失曲线与等质量吞吐（128 × A100 GPU）**

DeepSpeed-MoE 在 0–300B Token 预训练轨迹上对比了稠密模型与 128 专家 MoE 模型的 Token-wise 验证损失：

- **`350M + MoE-128`**（300B 处验证损失 $\approx 2.29$）不仅远超 `350M dense`（$\approx 2.60$），而且全面超越参数计算量大近 4 倍的 **`1.3B dense`**（$\approx 2.33$）；
- **`1.3B + MoE-128`**（总参数 52B，300B 处验证损失 $\approx 2.12$）追平并略微超越 **`6.7B dense`**（$\approx 2.13$）。

在 **128 张 A100 GPU** 上达到同等模型质量时，两者的训练吞吐与算力成本对比如下：

| 模型（同等验证质量） | 训练吞吐（Training samples / sec） | 吞吐增益 / 训练成本削减 |
| :--- | :---: | :---: |
| **6.7B dense** | 70 | `1×` |
| **1.3B + MoE-128**（总计 52B） | **372** | **`5×`** |

**2. 大规模推理性能对比：52B 模型（`1.3B + MoE-128`）多卡扩展**

下图对应原讲义第 26 页实测数据，对比原生 PyTorch 与 DeepSpeed-MoE 在 8 / 16 / 32 / 64 张 GPU 上部署 52B MoE 模型的推理延迟与单卡吞吐：

| 集群规模 | PyTorch 延迟（ms） | DeepSpeed-MoE 延迟（ms） | 延迟加速比 | PyTorch 单卡吞吐（tok/s/GPU） | DeepSpeed-MoE 单卡吞吐（tok/s/GPU） |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **8 GPUs** | ~66.0 | **~27.5** | ~2.4× | ~120 | **~295** |
| **16 GPUs** | ~55.0 | **~19.0** | ~2.9× | ~145 | **~415** |
| **32 GPUs** | ~52.5 | **~14.5** | ~3.6× | ~150 | **~545** |
| **64 GPUs** | ~55.0 | **~12.8** | **~4.3×** | ~145 | **~620** |

> **关键观察**：当 GPU 数从 8 扩至 64 时，原生 PyTorch 受限于未优化的 All-to-All 与碎片化核函数，在 32 卡后延迟反而反弹至 ~55ms、单卡吞吐停滞于 ~145 tok/s；而 DeepSpeed-MoE 通过多维切分与层级通信持续释放集群聚合带宽，单卡吞吐随卡数**逆势跃升至 ~620 tok/s/GPU**（集群总吞吐超线性扩展！）。

<div class="interactive-widget" data-widget="llmsys-quant-sim"></div>

**动手观察建议（操作上方权重显存与 HBM3 带宽吞吐模拟器）**：
- **实验 1（MoE 推理「存全量、读激活」的双重约束）**：模拟 52B MoE（`1.3B+MoE-128`）或 47B Mixtral 8×7B 在 FP16（`16-bit`）下的静态显存——先将参数量调至 `47B`、`16-bit`，观察全量权重占 `94.0 GB`（单张 80GB H100 放不下，必须 EP 或量化）；再将位宽拨至 `4-bit`（Group Size `128`），观察权重显存骤降至 `24.4 GB`（单卡轻松容纳全部 8 专家）。
- **实验 2（对比稠密 vs 稀疏激活的带宽极限）**：保持 `16-bit`，将参数量从 `47B`（等价总参稠密模型，H100 B=1 理论极限 `35.6 tok/s`）拨动至 `13B`（Mixtral Top-2 单 Token 激活参数量，H100 B=1 理论极限跃升至 `128.8 tok/s`，提速 **3.6×**）——这正是 MoE 在同等总参数下推理远快于稠密模型的第一性硬件根源（量化细节见 [Lecture 16](../lec16-quantization1/) 与 [Lecture 17](../lec17-quantization2/)）。

---

## 五、DeepSeekMoE 与 DeepSeek-V3（670B）架构深析

### 5.1 DeepSeekMoE 两大核心创新（Dai et al., 2024）

在传统粗粒度 MoE（如 GShard 16 专家 Top-2）中，单个专家 FFN 维度宽大、内部被迫混杂多种无关知识，同时由于激活数 $k$ 极小，路由组合空间受限。**DeepSeekMoE** 引入了两项互补的结构革新：

1. **细粒度专家切分**（Fine-Grained Expert Segmentation）：在保持总专家参数量与单 Token 激活总计算量**严格不变**的前提下，将原本每个大 FFN 沿中间隐藏维切分为 $m$（讲义记作 $k$）个更窄的小专家——总专家数从 $N$ 增至 $mN$，每次路由激活的专家数同步从 $M$ 增至 $mM$。
2. **共享专家隔离**（Shared Expert Isolation）：显式划出 $N_s$ 个常驻激活的共享专家吸收通用语义，将剩余路由专家彻底解放出来专注高纯度领域/细粒度特化。

{% details 展开推导：细粒度切分如何以零额外 FLOPs 换取千万倍路由组合自由度？ %}

设原始粗粒度 MoE 拥有 $N = 16$ 个专家，每 Token 激活 $M = 2$ 个专家，单专家中间层宽度为 $d_{\text{ff}}$。现在沿中间层宽度按切分因子 $m = 4$ 细化：

- **新配置**：总专家数 $N' = mN = 64$，每专家宽度 $d'_{\text{ff}} = d_{\text{ff}} / 4$，每 Token 激活数 $M' = mM = 8$。
- **参数量与 FLOPs 守恒检验**：
  $$\text{总参数量：} 64 \times \frac{d_{\text{ff}}}{4} = 16 \, d_{\text{ff}} \quad (\text{不变}), \qquad \text{单 Token 激活计算量：} 8 \times \frac{d_{\text{ff}}}{4} = 2 \, d_{\text{ff}} \quad (\text{不变})$$
- **路由组合空间暴涨**：
  - 粗粒度组合数：$\binom{16}{2} = \mathbf{120}$ 种；
  - 细粒度组合数：$\binom{64}{8} = \frac{64!}{8!\,56!} = \mathbf{4{,}426{,}165{,}368}$ 种（提升超过 **$3.68 \times 10^7$ 倍**！）。

在 DeepSeek-V3 中，路由专家进一步细化至 $N_r = 256$、激活 $K_r = 8$，理论单层组合数高达 $\binom{256}{8} \approx 4.09 \times 10^{14}$，使每个 Token 都能以极高颗粒度动态拼装专属子网络。

{% enddetails %}

### 5.2 DeepSeek-V3（670B）完整架构规格与参数核算

DeepSeek-V3 将 **MLA**（Multi-head Latent Attention，见 [Lecture 05](../lec05-llm-architecture/)）与超细粒度 **DeepSeekMoE** 深度结合，采用 **SwiGLU** 作为每个专家的 FFN 算子：

$$\text{FFN}_{\text{SwiGLU}}(x) = \big(\text{Swish}(x \cdot W_1) \odot (x \cdot W_2)\big) \cdot W_3$$

讲义第 29 页给出的 DeepSeek-V3 完整生产级超参数配置如下：

| 配置字段 | 参数取值 | 架构与系统含义 |
| :--- | :---: | :--- |
| `vocab_size` | `129,280` | 词表大小 |
| `dim`（`dimension`） | `7,168` | 模型主干隐藏层维度 $d$ |
| `n_layers` | `61` | Transformer 总层数 |
| `n_dense_layers` | `3` | 最底层前 3 层采用稠密 FFN（稳定底层浅层表征），后 **58 层**为 MoE 层 |
| `n_heads` | `128` | 多头潜在注意力（MLA）头数 |
| `inter_dim`（`dim ffn`） | `18,432` | 前 3 层稠密 SwiGLU FFN 的中间维度 |
| `moe_inter_dim`（`moe dim`） | `2,048` | 每个细粒度 MoE 专家的中间维度（恰好约为 $18432 / 9$） |
| `n_shared_experts` | `1` | 每层固定激活的共享专家数 |
| `n_routed_experts` | `256` | 每层候选路由专家总数 |
| `n_activated_experts` | `8` | 每个 Token 动态激活的路由专家数（$k=8$） |
| `n_expert_groups` | `8` | 将 256 个路由专家划分为 8 个通信组（每组 32 个专家） |
| `n_limited_groups` | `4` | 每个 Token 最多只能从 **4 个**专家组中选择 Top-8，硬性封顶跨节点通信扇出 |

{% details 展开推导：逐项核验 DeepSeek-V3 的 671B 总参数量与 37B 激活参数量 %}

直接基于上表超参数核算各模块参数（不含微小的 Norm 与 Router 偏置）：

1. **词嵌入与输出 LM Head**：
   $$\Phi_{\text{emb+head}} = 2 \times 129{,}280 \times 7{,}168 \approx \mathbf{1.85\text{B}}$$
2. **前 3 层稠密 FFN**（每层 SwiGLU 含 3 个 $7168 \times 18432$ 矩阵）：
   $$\Phi_{\text{dense\_ffn}} = 3 \times \big(3 \times 7{,}168 \times 18{,}432\big) \approx \mathbf{1.19\text{B}}$$
3. **后 58 层 MoE 专家参数**：
   - 单个细粒度专家（`moe_dim = 2048`）参数量：$3 \times 7{,}168 \times 2{,}048 = 44{,}040{,}192 \approx 44.04\text{M}$。
   - 每层含 $1$ 个共享专家 + $256$ 个路由专家 = **$257$ 个专家**，单层专家参数：$257 \times 44.04\text{M} \approx 11.32\text{B}$。
   - 58 层 MoE 专家总参数：
     $$\Phi_{\text{moe\_total}} = 58 \times 11.32\text{B} \approx \mathbf{656.5\text{B}}$$
4. **61 层 MLA 注意力 + MTP 预测头**：约 **$11\text{B}$–$12\text{B}$**。
5. **总参数量与单 Token 激活参数量**：
   - **总参数量**：$1.85 + 1.19 + 656.5 + 11.5 \approx \mathbf{671\text{B}}$（讲义简称 **670B**）；
   - **单 Token 激活的 MoE 专家参数**（每层激活 $1$ 共享 + $8$ 路由 = $9$ 个专家）：$58 \times 9 \times 44.04\text{M} \approx \mathbf{22.99\text{B}}$；
   - **全网单 Token 激活参数**：$1.85 + 1.19 + 22.99 + 11.0 \approx \mathbf{37\text{B}}$（激活比例仅 **5.5%**！）。

**系统巧思：为什么设 `n_expert_groups = 8` 且 `n_limited_groups = 4`？**
在多机集群中，256 个专家通常按组映射到 8 个物理节点（每节点 32 个专家）。若放任 Top-8 无约束选择，单个 Token 最坏需向全部 8 个节点广播 RDMA 数据包；强制限定每个 Token 最多命中 **4 个组**（先对每组内 Top 得分求和选出前 4 组，再在这 $4 \times 32 = 128$ 个专家中选 Top-8），直接将跨节点 All-to-All 通信扇出上限压减 **50%**，大幅降低长尾通信延迟。

{% enddetails %}

### 5.3 DeepSeekMoE 双层负载均衡与系统加速生态

**1. 专家级与设备级双重均衡损失（原讲义第 30 页）**

当单卡或单节点承载多个细粒度专家时，即便单个专家的负载偏差很小，同一设备上所有专家的同向偏差累加后仍会引发严重的**设备级算力倾斜**。DeepSeekMoE 为此构建了两级均衡约束：

<div class="formula-card">
<div class="box-label">核心方程 · DeepSeekMoE 专家级与设备级负载均衡损失</div>

1. **专家级均衡损失**（Expert-Level Balance Loss，推广至 Top-$K'$ 路由）：
   $$L_{\text{ExpBal}} = \alpha_1 \sum_{i=1}^{N'} f_i P_i, \qquad f_i = \frac{N'}{K'} \cdot \frac{\#\text{tokens to expert } i}{\#\text{tokens}}, \qquad P_i = \frac{1}{\#\text{tokens}} \sum_{t=1}^{\#\text{tokens}} s_{i,t}$$
   其中 $N' = \#\text{experts}$，$K' = \#\text{activated\_experts}$，$s_{i,t}$ 为第 $t$ 个 Token 对专家 $i$ 的路由权重。
2. **设备级均衡损失**（Device-Level Balance Loss，跨设备组平衡计算负载）：
   $$L_{\text{DevBal}} = \alpha_2 \sum_{j=1}^{D} f'_j P'_j, \qquad f'_j = \text{avg}_{i \in \mathcal{E}_j}(f_i), \qquad P'_j = \sum_{i \in \mathcal{E}_j} P_i$$
   其中 $D = \#\text{groups}$ 为设备组数，$\mathcal{E}_j$ 表示部署在第 $j$ 组设备上的专家集合。

</div>

> **与 Switch Transformer 损失的数学统一**：在 Switch Transformer（$K'=1$）中，将全局乘子 $M=N'$ 移入 $f_i$ 内部并除以 $K'$，即得 DeepSeekMoE 的归一化定义 $f_i$。在理想均衡状态下，每个专家分摊 $K'/N'$ 的 Token，故 $f_i \equiv 1$、$P_i = 1/N'$，使 $L_{\text{ExpBal}} = \alpha_1$ 与 $N', K'$ 解耦；同理对设备组，$f'_j = 1$ 且 $\sum_{j=1}^D P'_j = 1$，保证 $L_{\text{DevBal}} = \alpha_2$ 尺度恒定。
>
> **工程演进补充**：在后续 DeepSeek-V3 训练中，团队进一步引入了**无辅助损失负载均衡**（Auxiliary-Loss-Free Load Balancing）——通过动态微调加在路由得分上的非梯度偏置 $b_i$（过载减 $\gamma$、欠载加 $\gamma$）实现均衡，避免大权重辅助损失干扰主语言模型梯度（仅保留极小权重的序列级均衡项防单序列极端偏斜）。

**2. DeepSeek 开源 MoE 系统加速双翼（原讲义第 31 页）**

- **DeepEP**（[github.com/deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP)）：专为 MoE 与专家并行（EP）打造的底层集合通信库。提供两套针对性内核：面向训练与 Prefill 的**高吞吐内核**（同时榨干机内 NVLink 与机间 RDMA 带宽，原生支持 FP8 低精度 Dispatch 与通信–计算无阻塞重叠钩子），以及面向延迟敏感 Decode 阶段的**纯 RDMA 低延迟内核**（利用 IBGDA 让 GPU 核函数直接驱动网卡绕过 CPU 控制面）。
- **EPLB**（Expert Parallelism Load Balancer，[github.com/deepseek-ai/EPLB](https://github.com/deepseek-ai/EPLB)）：专家并行负载均衡器。针对真实生产流量中「热点专家负载随语料分布漂移」的难题，EPLB 通过**冗余专家复制**（Redundant Experts）策略，按历史统计热度将最繁忙的逻辑专家复制为多个物理副本并经由分层/全局装箱算法均衡放置到不同 GPU 上，在不改动模型权重的条件下消除推理尾延迟。

---

## 六、工业级源码精读：DeepSeek-V3 与 DeepSpeed-MoE

### 6.1 DeepSeek-V3 推理核心源码走读（`inference/model.py`）

对应原讲义第 32 页的 `DeepSeek-V3/inference/model.py` 源码导读，下面提炼其核心三大组件 **`Gate`（分组限制路由器）**、**`Expert`（SwiGLU 专家）** 与 **`MoE`（共享 + 路由聚合与分布式归约）** 的核心执行逻辑，与第 5.2 节超参数一一对应：

```python
# 参考：https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

class Gate(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.dim = args.dim                              # 7168
        self.topk = args.n_activated_experts             # 8
        self.n_groups = args.n_expert_groups             # 8
        self.topk_groups = args.n_limited_groups         # 4
        self.score_func = args.score_func                # "sigmoid" (V3) 或 "softmax"
        self.route_scale = args.route_scale
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
        self.bias = nn.Parameter(torch.empty(args.n_routed_experts)) if self.dim == 7168 else None

    def forward(self, x: torch.Tensor):
        scores = F.linear(x, self.weight)                # [T, 256]
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1, dtype=torch.float32)
        else:
            scores = scores.sigmoid()
        original_scores = scores                         # 保留无偏置原始分数用于最终加权
        if self.bias is not None:
            scores = scores + self.bias                  # 无辅助损失负载均衡偏置仅影响路由决策

        if self.n_groups > 1:
            scores = scores.view(x.size(0), self.n_groups, -1)          # [T, 8, 32]
            if self.bias is None:
                group_scores = scores.amax(dim=-1)
            else:
                group_scores = scores.topk(2, dim=-1)[0].sum(dim=-1)    # 每组取前 2 之和作为组得分
            indices = group_scores.topk(self.topk_groups, dim=-1)[1]    # 选出得分最高的 4 个组
            mask = scores.new_ones(x.size(0), self.n_groups, dtype=bool).scatter_(1, indices, False)
            scores = scores.masked_fill_(mask.unsqueeze(-1), float("-inf")).flatten(1)

        indices = torch.topk(scores, self.topk, dim=-1)[1]              # 在限定的 4 组共 128 专家中选 Top-8
        weights = original_scores.gather(1, indices)                    # 按原始得分提取路由权重
        if self.score_func == "sigmoid":
            weights /= weights.sum(dim=-1, keepdim=True)                # Top-8 内部归一化
        weights *= self.route_scale
        return weights.type_as(x), indices

class Expert(nn.Module):
    def __init__(self, dim: int, inter_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, inter_dim, bias=False)  # Gate 投影 [7168 -> 2048]
        self.w2 = nn.Linear(inter_dim, dim, bias=False)  # Down 投影 [2048 -> 7168]
        self.w3 = nn.Linear(dim, inter_dim, bias=False)  # Up 投影   [7168 -> 2048]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))  # SwiGLU: (Swish(xW1) ⊙ xW3)W2

class MoE(nn.Module):
    def __init__(self, args, world_size: int, rank: int):
        super().__init__()
        self.dim = args.dim
        self.n_routed_experts = args.n_routed_experts
        self.n_local_experts = args.n_routed_experts // world_size
        self.experts_start_idx = rank * self.n_local_experts
        self.experts_end_idx = self.experts_start_idx + self.n_local_experts
        self.gate = Gate(args)
        self.experts = nn.ModuleList([
            Expert(args.dim, args.moe_inter_dim)
            if self.experts_start_idx <= i < self.experts_end_idx else None
            for i in range(self.n_routed_experts)
        ])
        self.shared_experts = Expert(args.dim, args.n_shared_experts * args.moe_inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.size()
        x = x.view(-1, self.dim)
        weights, indices = self.gate(x)
        y = torch.zeros_like(x)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        # 仅计算落在本卡局部专家区间 [experts_start_idx, experts_end_idx) 内的 Token
        for i in range(self.experts_start_idx, self.experts_end_idx):
            if counts[i] == 0:
                continue
            expert = self.experts[i]
            idx, top = torch.where(indices == i)
            y[idx] += expert(x[idx]) * weights[idx, top, None]
        z = self.shared_experts(x)                       # 共享专家计算
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(y)                           # 参考推理脚本以 AllReduce 汇总各卡部分和
        return (y + z).view(shape)
```

> **代码要点解析**：注意 `DeepSeek-V3/inference/model.py` 为教学与基准参考推理实现，输入 `x` 在多卡间完整复制，每张卡仅筛选命中本地专家的 Token 算完局部结果 `y` 后执行 `dist.all_reduce(y)` 汇总；而在超大规模生产集群（如 64–320 卡 EP）中，会替换为 **DeepEP All-to-All Dispatch/Combine** 与 **Grouped GEMM**，彻底消除逐专家 Python `for` 循环与全量 `all_reduce` 通信冗余。

### 6.2 DeepSpeed-MoE 源码级逐行拆解（原讲义第 33–36 页）

**1. 最小接入示例：三行代码把任意线性层升级为 MoE**

```python
# 来源：https://www.deepspeed.ai/tutorials/mixture-of-experts/
import torch
import deepspeed
import deepspeed.utils.groups as groups
from deepspeed.moe.layer import MoE

WORLD_SIZE = 4        # 全局共 4 张 GPU
EP_WORLD_SIZE = 2     # 专家并行度 EP = 2
EXPERTS = 8           # 本层共 8 个专家

fc3 = torch.nn.Linear(84, 84)
fc3 = MoE(hidden_size=84, expert=self.fc3, num_experts=EXPERTS, ep_size=EP_WORLD_SIZE, k=1)
fc4 = torch.nn.Linear(84, 10)
```

**并行度自动推导**：在 `WORLD_SIZE = 4`、`EP_WORLD_SIZE = 2`、`EXPERTS = 8` 配置下：
- **每卡本地专家数**：`num_local_experts = EXPERTS / EP_WORLD_SIZE = 8 / 2 = 4`（例如 `GPU 0` 与 `GPU 2` 持有专家 0–3，`GPU 1` 与 `GPU 3` 持有专家 4–7）；
- **专家数据并行度**（Expert-DP）：`WORLD_SIZE / EP_WORLD_SIZE = 4 / 2 = 2`（同一份专家在 2 个不同 EP 组之间各有一份副本，反向传播时只需在对应的专家数据并行组内做梯度同步！）。

**2. `class MoE(nn.Module)` 完整接口参数详解（`deepspeed/moe/layer.py`）**

原讲义第 34 页完整展示了 `MoE` 类的全部 15 个构造参数，下表按职责分类整理其核心机制：

| 参数名 | 默认值 | 作用与工程考量 |
| :--- | :---: | :--- |
| `hidden_size` | 必填 | 模型隐藏维度（同时作为本 MoE 层的输入与输出维度） |
| `expert` | 必填 | 定义单个专家结构的 `nn.Module` 模板（如 MLP 或 `nn.Linear`） |
| `num_experts` | `1` | 本层逻辑专家总数 |
| `ep_size` | `1` | 专家并行通信组内的 Rank 数量（EP 并行度） |
| `k` | `1` | Top-$k$ 门控数（DeepSpeed 默认门控原生支持 `k=1` 或 `k=2`） |
| `capacity_factor` | `1.0` | 训练期专家容量因子：单专家最大接收 Token 数 $C = \lceil \text{CF} \cdot \frac{k \cdot T}{N} \rceil$ |
| `eval_capacity_factor` | `1.0` | 评估/推理期专家容量因子（通常调高以避免推理丢弃 Token） |
| `min_capacity` | `4` | 无论 `capacity_factor` 多小，每专家保底分配的最小槽位数 |
| `use_residual` | `False` | 开启 **Residual-MoE**（共享专家 + 路由专家加权求和，见 arXiv:2201.05596） |
| `noisy_gate_policy` | `None` | 门控噪声探索策略：`'Jitter'`（乘性抖动）、`'RSample'`（重参数化采样）或 `'None'` |
| `drop_tokens` | `True` | 超过容量上限 $C$ 时是否丢弃溢出 Token（设为 `False` 等价于无限容量，不丢 Token 但显存动态波动） |
| `use_rts` | `True` | 是否启用 **Random Token Selection**（随机而非按顺序丢弃溢出 Token，消除序列位置偏差） |
| `use_tutel` | `False` | 是否启用微软 **Tutel** 高性能融合 MoE 核与动态调度优化 |
| `enable_expert_tensor_parallelism` | `False` | 是否对专家内部权重进一步开启张量并行（即前文 Expert Slicing） |
| `top2_2nd_expert_sampling` | `True` | 在 `k=2` 时是否按概率随机采样第 2 个专家（来自 GShard，鼓励训练期探索） |

**3. `MoE.__init__` 内部装配与 Residual-MoE 门控系数（原讲义第 35 页）**

```python
# 来源：https://github.com/microsoft/DeepSpeed/blob/master/deepspeed/moe/layer.py
experts = Experts(expert, self.num_local_experts, self.expert_group_name)
self.deepspeed_moe = MOELayer(
    TopKGate(hidden_size, num_experts, k, capacity_factor, eval_capacity_factor,
             min_capacity, noisy_gate_policy, drop_tokens, use_rts, None,
             top2_2nd_expert_sampling),
    experts,
    self.expert_group_name,
    self.ep_size,
    self.num_local_experts,
    use_tutel=use_tutel
)
if self.use_residual:
    self.mlp = expert
    # coefficient 用于学习共享 MLP 与路由 MoE 输出之间的逐 Token 动态加权和
    self.coefficient = nn.Linear(hidden_size, 2)
```

> **设计细节**：当开启 `use_residual=True` 时，DeepSpeed-MoE 并非简单地将共享 MLP 与路由 MoE 直接相加，而是增加了一个轻量线性头 `self.coefficient = nn.Linear(hidden_size, 2)`，经 Softmax 生成两个动态系数 $(\beta_1, \beta_2)$，输出 $\beta_1 \cdot \text{MLP}_{\text{shared}}(h) + \beta_2 \cdot \text{MoE}_{\text{routed}}(h)$，允许每个 Token 自适应平衡「通用知识」与「专有知识」的比重。

**4. `class Experts(nn.Module)` 与分布式梯度同步标记（原讲义第 36 页）**

```python
# 来源：https://github.com/microsoft/DeepSpeed/blob/master/deepspeed/moe/experts.py
class Experts(nn.Module):
    def __init__(self, expert: nn.Module, num_local_experts: int = 1,
                 expert_group_name: Optional[str] = None) -> None:
        super(Experts, self).__init__()

        self.deepspeed_experts = nn.ModuleList(
            [copy.deepcopy(expert) for _ in range(num_local_experts)]
        )
        self.num_local_experts = num_local_experts

        # TODO: revisit allreduce for moe.gate...
        for expert in self.deepspeed_experts:
            # TODO: Create param groups to handle expert + data case (e.g. param.group = moe_group)
            for param in expert.parameters():
                param.allreduce = False
                param.group_name = expert_group_name

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        chunks = inputs.chunk(self.num_local_experts, dim=1)
        expert_outputs: List[torch.Tensor] = []

        for chunk, expert in zip(chunks, self.deepspeed_experts):
            out = expert(chunk)
            if isinstance(out, tuple):
                out = out[0]  # Ignore the bias term for now
            expert_outputs += [out]

        return torch.cat(expert_outputs, dim=1)
```

<div class="intuition-box">
<div class="box-label">源码核心机关 · 为什么必须设置 <code>param.allreduce = False</code>？</div>

在 `Experts.__init__` 中，这两行代码是整个分布式 MoE 训练正确性的命门：

1. **为什么不能走全局 DDP AllReduce？** 在全局数据并行组内，不同 EP Rank 上存放的是**完全不同的专家**（如 `GPU 0` 存 Expert 0，`GPU 1` 存 Expert 1）。如果反向传播时按默认 DDP 对所有 GPU 执行全局 AllReduce，就会把 Expert 0 的梯度与 Expert 1 的梯度混在一起求平均，彻底破坏参数语义！
2. **正确的梯度同步域**：设置 `param.allreduce = False` 阻止引擎将其纳入全局非专家 AllReduce，同时打上 `param.group_name = expert_group_name` 标签，指示 DeepSpeed 优化器仅在持有**相同逻辑专家副本**的「专家数据并行组」（大小为 `WORLD_SIZE / ep_size`）内同步该组梯度。
3. **前向循环的性能瓶颈与演进**：`forward` 中先将经过 All-to-All Dispatch 排好序的输入张量沿第 1 维（本地专家维）`chunk` 切分，再通过 Python `for` 循环串行调用每个本地专家并 `torch.cat` 拼回。当每卡持有大量细粒度专家（如 DeepSeek-V3 每卡 8–32 个专家）时，该串行循环会导致 GPU SM 利用率暴跌并引发高频核启动——生产系统（如 Megatron-Core、Tutel、DeepGEMM）因此使用 **Grouped GEMM** 单核并行批量执行所有本地专家的矩阵乘。

</div>

---

## 七、全讲总结、延伸阅读与工程自检

<div class="takeaway">
<div class="box-label">MoE 模型与系统核心知识地图</div>

1. **MoE 架构范式**：用多个专家 FFN + 路由门控替代单一稠密 FFN；从 Switch Transformer（Top-1）演进至 **共享专家 + 路由专家**（DeepSpeed-MoE / DeepSeekMoE）、**细粒度专家切分** 与 **底层稠密 + 高层 MoE 混合堆叠**（DeepSeek-V3 前 3 层稠密、后 58 层 MoE）。
2. **分布式训练支柱**：以 **专家并行**（GShard：切分专家、复制非专家）突破单卡显存墙，借由 **Dispatch + Combine 双向 All-to-All** 完成跨卡计算并维护本地 KV Cache；通过 **专家级 + 设备级负载均衡损失**（及 V3 动态偏置）防止路由坍塌与设备长尾。
3. **高性能推理与源码工程**：围绕「缩减关键路径、最大化集群聚合 HBM 带宽」，将 **EP × ES × TP × DP 多维并行**、**融合门控核 + 稠密映射表**（>6× 降延迟）、**层级 All-to-All** 与 **DeepEP / EPLB** 组合落地，同时在分布式引擎中严格隔离专家参数的梯度同步域（`param.allreduce = False`）。

</div>

### 延伸阅读与下节衔接

- **下节预习阅读**（原讲义第 38 页）：Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, Yuxiong He. *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*, SC 2020 —— 对应下一讲 [Lecture 15 · 分布式训练显存优化（DeepSpeed ZeRO）](../lec15-zero/)。
- **核心参考文献**（原讲义第 40 页及讲内引用）：
  - Lepikhin et al. (ICLR 2021). *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding*.
  - Fedus et al. (JMLR 2022). *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*.
  - Zoph et al. (2022). *ST-MoE: Designing Stable and Transferable Sparse Expert Models*.
  - Rajbhandari et al. (ICML 2022). *DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale*.
  - Dai, D. et al. (2024). *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*.

### 课后工程自检（Quiz）

{% details 自检 1：假设某 MoE 模型每层有 16 个专家，训练集群共 32 张 GPU，配置为 `EP = 8`、`TP = 1`。请问：（1）每张 GPU 存放几个本地专家？（2）非专家参数（如 Attention）的梯度在多少张 GPU 间 AllReduce？（3）每个专家参数的梯度在多少张 GPU 间 AllReduce？ %}

**解析**：

1. **每卡本地专家数**：$16 / \text{EP} = 16 / 8 = \mathbf{2}$ 个本地专家。
2. **非专家参数梯度同步域**：由于 `TP = 1`，非专家参数在全部 32 张 GPU 上完整复制，其梯度必须在**全部 32 张 GPU**（全局数据并行组）之间执行 AllReduce。
3. **专家参数梯度同步域**：整个集群被划分为 $32 / \text{EP} = 32 / 8 = \mathbf{4}$ 个等价的专家并行组（每组 8 卡完整覆盖 16 个专家）。因此同一逻辑专家在集群中共存在 4 份副本，其梯度仅需在对应的 **4 张 GPU**（Expert Data Parallel Group）内执行 AllReduce——这正是 DeepSpeed 中必须将专家参数标记 `param.allreduce = False` 并分配 `expert_group_name` 的直接原因。

{% enddetails %}

{% details 自检 2：在 DeepSeek-V3 中，如果取消分组限制路由（即将 `num_limited_groups` 从 4 放宽为 8），对单 Token 激活 FLOPs 和最坏情况跨节点通信有何影响？ %}

**解析**：

- **单 Token 激活 FLOPs 不变**：由于最终依然是精确挑选 `n_activated_experts = 8` 个路由专家（外加 1 个共享专家），每个 Token 经过的 SwiGLU 矩阵乘法浮点计算量完全不变。
- **最坏跨节点通信扇出翻倍**：当 8 个专家组分布在 8 个物理节点上时，`num_limited_groups = 4` 硬性保证每个 Token 至多发往 4 个节点；取消限制后，单个 Token 的 Top-8 可能分散落入全部 8 个节点，导致跨节点 RDMA 通信扇出上限扩大 **2×**，不仅拉高总跨机通信量，还大幅增加 All-to-All 等待最慢节点的长尾延迟。

{% enddetails %}

{% details 自检 3：为什么在 MoE 推理中，即使单步只激活不到 10% 的参数（如 DeepSeek-V3 的 37B / 671B），单张 80GB H100 依然无法直接部署未量化的完整模型？这在系统上催生了哪些典型方案？ %}

**解析**：

1. **静态容量墙由总参数量决定**：由于路由决策是**动态且逐 Token 变化**的，在同一批次或同一句生成的相邻步骤中，几乎所有 256 个专家都会被不同 Token 轮番命中，因此默认高性能部署必须将全部 671B 参数常驻显存（BF16 需约 $1.34\text{ TB}$，FP8 仍需约 $671\text{ GB}$），远超单卡 80GB HBM 容量。
2. **三大主流系统解法**：
   - **大规模多机专家并行（EP）**：如 8 节点 64 卡或更大规模集群切分专家，配合 **DeepEP** 低延迟 RDMA 通信与 **EPLB** 热点专家复制（本讲核心）。
   - **低比特权重量化**：将专家权重压至 FP8 / INT4（[Lecture 16](../lec16-quantization1/)–[Lecture 17](../lec17-quantization2/)），同步缓解显存容量与 Decode 带宽压力。
   - **CPU/GPU 异构卸载**：将高频共享专家与注意力留在 GPU，将低频冷专家卸载至大容量主机 DRAM 并用 CPU AMX/AVX 指令异构计算（详见 [Lecture 28 · Mooncake 与 KTransformers](../lec28-mooncake-ktransformers/)）。

{% enddetails %}

{% details 自检 4：在 Switch Transformer 负载均衡损失 $L_{\text{ExpBal}} = \alpha_1 M \sum_{i=1}^M f_i P_i$ 中，如果某工程师误把 $f_i$ 替换为可微的 $P_i$（即直接最小化 $\alpha_1 M \sum_i P_i^2$），会带来什么潜在问题？ %}

**解析**：

最小化 $\sum_i P_i^2$ 只能迫使**软概率均值** $P_i$ 趋近 $1/M$，却无法感知离散 `Top-k` 路由后的**真实硬分配负载** $f_i$。一个典型的退化反例是：假设对所有 Token，专家 1 的路由概率总是 $0.26$，而专家 2、3、4 总是 $0.25, 0.25, 0.24$——此时软概率极其接近均匀分布（$P_i \approx 0.25$，$\sum P_i^2 \approx 0.2502$ 几乎达到最小值！），但在 Top-1 硬路由下，**100% 的 Token 全部涌入了专家 1**（$f_1 = 1, f_2=f_3=f_4=0$），彻底发生路由坍塌。

引入真实的离散统计量 $f_i$ 作为梯度系数 $\nabla_W L = \alpha_1 M \sum_i f_i \nabla_W P_i$，能确保只要实际硬分配发生倾斜（$f_1 = 1$），即便 $P_1$ 只比其他专家高出 $0.01$，也会遭到 $M$ 倍放大的定向惩罚，从而把真实 Token 负载拉回均衡点。

{% enddetails %}
