<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 语言模型范式与并行动机</div>
    <p>对比 Encoder-only、Encoder-Decoder 与 Decoder-only 三类架构，剖析循环网络（RNN/LSTM）的串行与对齐瓶颈如何催生全注意力架构。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · Transformer 核心组件与演进</div>
    <p>从词嵌入、多头注意力、因果掩码出发，系统推导缩放因子、GQA、MLA 矩阵吸收、SwiGLU、Pre-Norm 与 RoPE 的数学原理。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · 稳定训练与优化器工程</div>
    <p>拆解 Teacher-Forcing、Dropout、Label Smoothing、Noam 学习率预热调度，以及 Adam、AdamW 与 Muon 优化器的数值更新机制。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 预训练模型演进实证</div>
    <p>基于 T5、GPT-3 与 LLaMA 的完整超参数、语料配比与算力数据，梳理现代大语言模型架构收敛的工程逻辑。</p>
  </div>
</div>

<div class="takeaway">

**课程脉络衔接**：上一讲（[L04 · 深度学习框架与自动微分](../lec04-dlframework/)）确立了深度学习系统的底层抽象——将神经网络表达为有向无环计算图（DAG），沿拓扑序执行前向求值，并通过反向模式自动微分（Reverse-Mode Autodiff）自动构建梯度计算图，最终由框架调度至多设备执行。本讲在此基础上进入**模型架构层**，完整拆解 Transformer 及其面向现代 LLM 的关键演进（GQA、MLA、SwiGLU、Pre-Norm、RoPE），并结合 T5、GPT-3、LLaMA 解析大规模预训练与优化工程。本讲各模块直接对应 [HW3 · Transformer 构建](../hw3-transformer/) 的编码实现。

</div>

---

## 1. 语言模型架构谱系与序列建模演进

### 1.1 语言模型的三大架构分类

依据计算图是否包含双向编码器（Encoder）与自回归解码器（Decoder），现代预训练语言模型分为三大范式：

| 架构类型 | 注意力可见性 | 生成范式 | 典型训练目标 | 代表模型 | 典型适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Encoder-only** | 全双向（Bidirectional） | 非自回归（Non-autoregressive） | 掩码语言建模（Masked LM） | BERT、RoBERTa、ESM（蛋白质序列） | 文本分类、序列标注、语义表示、生物序列结构预测 |
| **Encoder-Decoder** | 编码器双向 + 解码器单向因果 + 交叉注意力 | 自回归（Autoregressive） | 跨度去噪恢复 / 条件序列生成 | T5、T5Gemma | 机器翻译、摘要、多任务统一文本到文本转换 |
| **Decoder-only** | 全程单向因果（Causal / Unidirectional） | 自回归（Autoregressive） | 下一词元预测（Next-Token Prediction） | GPT、LLaMA、Qwen、ProGen（蛋白质生成） | 通用对话、代码与长文生成、多步推理、少样本上下文学习 |

### 1.2 从 RNN Seq2Seq 到全注意力并行架构

对于条件文本生成（如将源序列 `我喜欢唱歌和跳舞。` 翻译为目标序列 `I like singing and dancing.`），序列到序列学习（Sequence-to-Sequence Learning，Sutskever et al., 2014）通过概率链式法则将联合条件概率分解为逐步自回归预测：

<div class="formula-card">
<div class="box-label">条件自回归序列生成模型</div>

$$
p_\theta(y \mid x) = \prod_{t=1}^{|y|} p(y_t \mid x, y_{1:t-1}; \theta)
$$

其中 $x$ 为源序列，$y_{1:t-1}$ 为已生成的目标前缀，$\theta$ 为神经网络（早期为 LSTM/GRU，现代为 Transformer）参数。

</div>

在早期基于循环神经网络（LSTM 或 GRU）的 Encoder-Decoder 范式中，编码器与解码器按时间步严格串行展开：

```text
Encoder (串行递归):
  <bos> ──▶ [RNN] ──▶ [RNN] ──▶ [RNN] ──▶ [RNN] ──▶ 固定维度上下文状态 h_T
             ▲         ▲         ▲         ▲
             我       喜欢      跳舞      <eos>
                                                     │
                                                     ▼
Decoder (串行自回归):                              [RNN] ──▶ [RNN] ──▶ [RNN] ──▶ [RNN] ──▶ [RNN]
                                                     │         │         │         │         │
                                                     ▼         ▼         ▼         ▼         ▼
                                                     I       like     singing  dancing      .
```

这种循环结构存在两个根本性的系统与建模瓶颈：

1. **硬件并行度受限**：编码阶段第 $t$ 步隐状态 $h_t$ 强依赖 $h_{t-1}$，时间步之间无法并发执行，在现代 GPU 的大规模矩阵计算单元（Tensor Core）上利用率极低。
2. **信息瓶颈与非单调对齐困难**：整个源句需压缩进定长隐状态向量，长距离依赖易衰减；同时，跨语言翻译往往需要灵活的**非单调词对齐**（例如中文定语/状语语序与英文不同，生成每个目标词时需动态聚焦源句不同位置的词元）。

**新架构的核心动机**：在编码器与解码器中全面引入**注意力机制**（Attention），彻底移除循环连接（No Recurrence）。由此获得两项直接收益：编码端所有词元可**完全并发计算**（Concurrent Encoding），且任意两个词元之间均以 $O(1)$ 路径长度直接交互并完成动态对齐。

---

## 2. Transformer 核心架构与现代 LLM 演进

Vaswani et al.（*Attention Is All You Need*, 2017）提出的原始 Transformer 采用对称的编码器-解码器堆叠结构：

```text
Inputs (源序列: 我 喜 欢 唱 歌 和 跳 舞 。)             Outputs shifted right (<BOS> I like ...)
  │                                                      │
  ▼                                                      ▼
[Token Embedding Table] + [Positional Emb]             [Token Embedding Table] + [Positional Emb]
  │                                                      │
  ▼  ┌──────────────────────────┐                        ▼  ┌──────────────────────────────┐
  ├─▶│  Multi-Head Attention    │                        ├─▶│  Masked Multi-Head Attention │
  │  └───────────┬──────────────┘                        │  └──────────────┬───────────────┘
  └───▶ (+) ──▶ [LayerNorm]                              └────▶ (+) ──▶ [LayerNorm]
                 │                                                       │
  ┌──────────────┤                                       ┌───────────────┤
  │  ┌───────────▼──────────────┐                        │  ┌────────────▼─────────────────┐
  │  │      Feed Forward        │   Encoder 输出 (K, V)  │  │   Cross Multi-Head Attention │◀──┐
  │  └───────────┬──────────────┘   ─────────────────────┼─▶└──────────────┬───────────────┘   │
  └───▶ (+) ──▶ [LayerNorm]                              └────▶ (+) ──▶ [LayerNorm]            │
                 │                                                       │                     │
           (重复 C = 6 层) ──────────────────────────────────────────────┼─────────────────────┘
                                                         ┌───────────────┤
                                                         │  ┌────────────▼─────────────────┐
                                                         │  │        Feed Forward          │
                                                         │  └──────────────┬───────────────┘
                                                         └────▶ (+) ──▶ [LayerNorm]
                                                                         │
                                                                   (重复 D = 6 层)
                                                                         │
                                                                         ▼
                                                                [Linear] ──▶ [Softmax]
                                                                         │
                                                                         ▼
                                                              Output Probabilities
```

**原始论文（Vaswani et al., 2017）基准配置**：编码器层数 $C = 6$，解码器层数 $D = 6$；词嵌入维度 $d_{\text{model}} = 512$（Base）/ $1024$（Large）；前馈网络中间维度 $d_{ff} = 2048$（Base）/ $4096$（Large）。

下面逐一剖析 Transformer 的六大核心模块及其在现代大语言模型中的演进形态。

---

### 2.1 词嵌入与正弦位置编码

#### 词嵌入（Token Embedding）

输入文本经分词器切分为离散词元索引后（分词算法详见下一讲 [L06 · 分词与词嵌入](../lec06-tokenization/)），通过可学习的查找表 $E \in \mathbb{R}^{|V| \times d}$ 将每个词元索引 $w \in \{0, \dots, |V|-1\}$ 映射为 $d$ 维稠密向量 $e_w = E[w]$。

在许多模型设计中，解码器底部的输入嵌入矩阵与顶部的词表输出投影矩阵采用**权重绑定**（Tied / Shared Input and Output Embedding），即输出 logits 由 $h E^T$ 计算，既显著减少大词表参数量，又保证输入/输出处于同一语义向量空间。

#### 正弦位置编码（Sinusoidal Positional Embedding）

由于纯注意力运算对输入集合具有**置换不变性**（Permutation Invariance），必须显式注入位置信息以区分不同位置的相同词元。原始 Transformer 为位置 $t$ 构造与词嵌入同维度 $d$ 的确定性正弦位置向量，并在第 0 层直接与词嵌入相加：

<div class="formula-card">
<div class="box-label">正弦位置编码公式（Vaswani et al., 2017）</div>

$$
PE_{t, 2i} = \sin\!\left(\frac{t}{10000^{2i/d}}\right), \qquad
PE_{t, 2i+1} = \cos\!\left(\frac{t}{10000^{2i/d}}\right)
$$

其中 $t \in \{0, 1, \dots, L-1\}$ 为词元在序列中的绝对位置，$i \in \{0, 1, \dots, d/2 - 1\}$ 为维度对索引。注：本讲原始幻灯片第 11–12 页将底数笔误印作 $1000^{2i/d}$，原始论文与工程实现标准底数为 $10000^{2i/d}$。

</div>

从频谱视角看，令角频率 $\omega_i = 10000^{-2i/d}$，各维度对形成从 $2\pi$（低维高频，捕捉相邻局部位置）到 $2\pi \cdot 10000$（高维低频，捕捉长程全局位置）的几何级数波长序列。

{% details 展开推导：为什么正弦位置编码能通过线性变换表示任意相对位置偏移？ %}

对任意维度对 $i$，令 $\omega_i = 10000^{-2i/d}$，将位置 $t$ 对应的二维子向量记为 $p_i(t) = \begin{pmatrix} \sin(\omega_i t) \\ \cos(\omega_i t) \end{pmatrix}$。

考虑向右平移固定偏移量 $\Delta$ 后的位置 $t + \Delta$，应用三角函数和角公式展开：

$$
\begin{aligned}
\sin(\omega_i (t + \Delta)) &= \sin(\omega_i t)\cos(\omega_i \Delta) + \cos(\omega_i t)\sin(\omega_i \Delta) \\
\cos(\omega_i (t + \Delta)) &= -\sin(\omega_i t)\sin(\omega_i \Delta) + \cos(\omega_i t)\cos(\omega_i \Delta)
\end{aligned}
$$

写成矩阵乘法形式：

$$
\begin{pmatrix} PE_{t+\Delta, 2i} \\ PE_{t+\Delta, 2i+1} \end{pmatrix}
=
\underbrace{\begin{pmatrix} \cos(\omega_i \Delta) & \sin(\omega_i \Delta) \\ -\sin(\omega_i \Delta) & \cos(\omega_i \Delta) \end{pmatrix}}_{M_i(\Delta)}
\begin{pmatrix} PE_{t, 2i} \\ PE_{t, 2i+1} \end{pmatrix}
$$

关键性质在于：正交矩阵 $M_i(\Delta)$ **仅依赖于相对偏移 $\Delta$，而与绝对位置 $t$ 无关**。因此理论上线性投影层可以学到依赖相对距离的注意力模式。不过，由于正弦编码在输入端采用加性叠加 $x_t + PE_t$，经过 $Q/K$ 投影并做点积后会产生 $x_m^T W_Q^T W_K PE_n$ 与 $PE_m^T W_Q^T W_K PE_n$ 等交叉项，破坏严格的平移不变性——这也直接引出了第 2.6 节的旋转位置编码（RoPE）。

{% enddetails %}

---

### 2.2 缩放点积注意力、多头注意力与因果掩码

#### 缩放点积注意力（Scaled Dot-Product Attention）

设来自上一层的输入隐状态矩阵为 $X \in \mathbb{R}^{L \times d}$（$L$ 为序列长度，$d$ 为模型隐藏维度）。通过三组线性投影得到查询（Query）、键（Key）和值（Value）：

$$
Q = X W^Q \in \mathbb{R}^{L \times d_k}, \qquad
K = X W^K \in \mathbb{R}^{L \times d_k}, \qquad
V = X W^V \in \mathbb{R}^{L \times d_v}
$$

<div class="formula-card">
<div class="box-label">缩放点积注意力与矩阵维度流</div>

$$
\text{Attention}(Q, K, V) = \text{Softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}}\right) V
$$

- **注意力分数矩阵** $S = \frac{Q K^T}{\sqrt{d_k}}$：维度为 $L \times L$（`sent_len × sent_len`）；
- **注意力权重矩阵** $A = \text{Softmax}(S)$：逐行归一化，维度仍为 $L \times L$；
- **注意力输出矩阵** $Z = A V$：维度为 $L \times d_v$（`len × dim`）。

</div>

幻灯片第 14 页提出了核心问题：**为什么点积必须除以 $\sqrt{d_k}$？** 下面从方差传播与 Softmax 梯度饱和两步给出严格证明。

{% details 展开推导：为什么注意力点积必须除以 sqrt(d_k)？ %}

**第一步：未缩放点积的方差随维度 $d_k$ 线性增长。**

假设查询向量 $q \in \mathbb{R}^{d_k}$ 与键向量 $k \in \mathbb{R}^{d_k}$ 的各分量相互独立，且均满足零均值、单位方差：$\mathbb{E}[q_j] = \mathbb{E}[k_j] = 0$，$\text{Var}(q_j) = \text{Var}(k_j) = 1$。则点积 $s = q \cdot k = \sum_{j=1}^{d_k} q_j k_j$ 的期望与方差为：

$$
\mathbb{E}[s] = \sum_{j=1}^{d_k} \mathbb{E}[q_j]\mathbb{E}[k_j] = 0
$$

$$
\text{Var}(s) = \sum_{j=1}^{d_k} \text{Var}(q_j k_j) = \sum_{j=1}^{d_k} \left(\mathbb{E}[q_j^2]\mathbb{E}[k_j^2] - (\mathbb{E}[q_j]\mathbb{E}[k_j])^2\right) = \sum_{j=1}^{d_k} 1 = d_k
$$

因此未缩放点积的标准差为 $\sqrt{d_k}$。当 $d_k = 64$ 或 $128$ 时，点积幅值可轻易达到 $\pm 10$ 甚至更大。

**第二步：过大 logits 导致 Softmax 梯度趋近于零。**

对于向量 $z \in \mathbb{R}^L$，设 $p = \text{Softmax}(z)$，其 Jacobian 矩阵元素为：

$$
\frac{\partial p_i}{\partial z_j} = p_i (\delta_{ij} - p_j)
$$

当 $z$ 的方差很大时，最大分量 $z_{m}$ 经指数运算后压倒其余所有项，分布退化为近似 one-hot 向量：$p_m \to 1$，其余 $p_{i \ne m} \to 0$。此时无论 $i = j$ 还是 $i \ne j$，乘积 $p_i(\delta_{ij} - p_j)$ 均趋近于 $0$，反向传播梯度在 Softmax 处发生严重消失，模型训练陷入停滞。

**第三步：除以 $\sqrt{d_k}$ 恢复单位方差。**

令缩放后分数 $\tilde{s} = \frac{q \cdot k}{\sqrt{d_k}}$，则：

$$
\text{Var}(\tilde{s}) = \frac{\text{Var}(s)}{(\sqrt{d_k})^2} = \frac{d_k}{d_k} = 1
$$

无论头维度 $d_k$ 如何扩大，输入 Softmax 的分数分布均保持 $O(1)$ 方差，确保训练初期梯度处于非饱和区。

{% enddetails %}

#### 多头注意力（Multi-Head Attention, MHA）

若每个词元只使用单一注意力权重分布，模型难以在同一层内同时捕捉语法依存、指代消解与长程语义关联。多头注意力将 $d$ 维表示拆分为 $h$ 个独立的子空间（通常取 $d_k = d_v = d / h$），并行执行 $h$ 组缩放点积注意力，再拼接并通过输出矩阵 $W^O \in \mathbb{R}^{(h d_v) \times d}$ 融合回模型维度：

<div class="formula-card">
<div class="box-label">多头注意力（MHA）定义</div>

$$
\text{Head}_i = \text{Attention}\!\left(Q W_i^Q,\; K W_i^K,\; V W_i^V\right), \qquad i = 1, \dots, h
$$

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{Head}_1, \text{Head}_2, \dots, \text{Head}_h)\, W^O
$$

在自注意力中 $Q = K = V = X$，总投影参数量为 $4 d^2$（$W^Q, W^K, W^V, W^O$ 各占 $d \times d$），与单头全维注意力完全一致，但表达子空间数量扩大了 $h$ 倍。

</div>

#### 解码器因果自注意力掩码（Causal Self-Attention Mask）

- **编码器（Encoder）**：采用**双向注意力**，序列中每个位置 $i$ 可见全部位置 $1, \dots, L$。
- **解码器（Decoder）**：自回归生成要求预测第 $t$ 个词元时只能依赖前缀 $y_{1:t-1}$，严禁泄露未来位置 $j > i$ 的信息。

为在训练期同时保持所有 $L$ 个位置的完全并行计算，解码器在 Softmax 之前向注意力分数矩阵叠加上三角因果掩码 $M \in \mathbb{R}^{L \times L}$：

$$
\text{CausalAttention}(Q, K, V) = \text{Softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V, \qquad
M_{ij} = \begin{cases}
0, & j \le i \\
-\infty, & j > i
\end{cases}
$$

由于 $\exp(-\infty) = 0$，所有未来位置的注意力权重严格归零，且梯度不会经由未来位置回传。

---

### 2.3 注意力机制的显存与复杂度演进：GQA、MLA 与稀疏注意力

在自回归解码（Decode）阶段，为了避免每生成一个新 token 就重新计算整个历史前缀的 Key 和 Value，推理系统会将历史各层的 $K, V$ 缓存于 GPU 显存中，即 **KV Cache**（完整推理系统剖析见 [L20 · PagedAttention/vLLM](../lec20-pagedattention/)）。

对于标准 MHA，单层 KV Cache 占用的标量元素数为：

$$
\text{KV Elements per Layer} = 2 \cdot L \cdot n_h \cdot d_h
$$

乘以总层数 $N_{\text{layers}}$、批大小 $B$ 与数据类型字节数 $b$（FP16/BF16 为 2 字节），显存占用与并发批大小 $B$ 及上下文长度 $L$ 呈线性膨胀，迅速成为长上下文、高并发推理的带宽与容量头号瓶颈。由此催生了两条核心演进路线：**压缩 KV Cache（GQA、MLA）**与**降低 $O(L^2)$ 计算复杂度（Sparse Attention）**。

#### 分组查询注意力（Grouped-Query Attention, GQA）

Ainslie et al.（EMNLP 2023）提出的 **GQA** 在标准多头注意力（MHA）与极端的多查询注意力（MQA，所有 Query 头共享唯一 1 组 KV 头）之间取得了最优工程折中：将 $n_h$ 个 Query 头划分为 $n_{kv}$ 组（每组包含 $n_h / n_{kv}$ 个 Query 头），同组 Query 头共享同一组 Key 和 Value 投影矩阵。

<div class="formula-card">
<div class="box-label">GQA 计算公式（映射函数 g(h) 将第 h 个 Query 头映射至所属 KV 组）</div>

$$
\text{Head}_h = \text{Attention}\!\left(X W_h^Q,\; X W_{g(h)}^K,\; X W_{g(h)}^V\right), \qquad g(h) \in \{1, \dots, n_{kv}\}
$$

$$
\text{GQA}(X) = \text{Concat}(\text{Head}_1, \dots, \text{Head}_{n_h})\, W^O
$$

</div>

| 变体 | Query 头数 | KV 头数 | 单层每 Token KV 元素数 | 相对 MHA 的 KV 压缩比 | 工程特征与代表模型 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **MHA** | $n_h$ | $n_h$ | $2 n_h d_h$ | $1\times$ | 表达力最强，但长上下文推理 KV 显存与 HBM 带宽开销最大（GPT-3、LLaMA-1） |
| **GQA** | $n_h$ | $n_{kv}$ | $2 n_{kv} d_h$ | $n_h / n_{kv}\times$ | 几乎无损保持 MHA 质量，显著降低 KV 显存与 Decode 带宽压力（LLaMA-2 70B、LLaMA-3、Qwen2） |
| **MQA** | $n_h$ | $1$ | $2 d_h$ | $n_h\times$ | 极致压缩 KV 显存，但直接从零训练或微调易引发质量退化与训练不稳定（PaLM、StarCoder） |

<div class="intuition-box">
<div class="box-label">动手实验 · 观察 GQA 头数与序列长度如何决定推理显存与并发上限</div>

使用下方交互模拟器调整参数，定量验证 GQA 对 KV Cache 的系统收益（基于 32 层、$d_h = 128$、FP16 模型）：
1. **对比 MHA 与 GQA**：固定显存 `32 GB`、序列长度 `4096`，将 **GQA KV Heads** 从 `32`（标准 MHA）拉低至 `8`（Llama-3-8B 配置）再至 `4`，观察每 Token KV 开销从 `512 KB/tok` 降至 `128 KB/tok`、`64 KB/tok`，最大并发请求数同步跃升 **4× 至 8×**。
2. **观察长上下文压力**：固定 `KV Heads = 8`，将 **平均序列长度** 从 `4096` 拉升至 `32768`，观察单请求 KV Cache 突破 `4 GB`，并发数骤降——这正是驱动下一代 **MLA** 低秩潜空间压缩的直接硬件诱因。

</div>

<div class="interactive-widget" data-widget="llmsys-kv-paged"></div>

#### 多头潜在注意力（Multi-Head Latent Attention, MLA）

由 **DeepSeek-V2** 首次提出并被现代前沿大模型广泛采用的 **MLA**，从低秩分解的数学第一性原理出发进一步突破了 GQA 的压缩极限：不再为每个词元的每个头分别缓存 $d_h$ 维的 $K$ 与 $V$，而是将 $K$ 和 $V$ 联合下投影（Joint Down-Projection）到一个极低维度的共享潜空间（秩为 $r \ll 2 n_h d_h$），推理时**仅缓存该潜向量 $C_{KV}$**。

<div class="formula-card">
<div class="box-label">MLA 低秩联合投影与权重吸收公式（Slides 17–18）</div>

定义下投影矩阵 $W_Q^D \in \mathbb{R}^{d \times r}$、共享 KV 下投影矩阵 $W_{KV}^D \in \mathbb{R}^{d \times r}$，以及上投影矩阵 $W_Q^U, W_K^U, W_V^U \in \mathbb{R}^{r \times (n_h d_h)}$：

$$
Q = X W_Q^D W_Q^U, \qquad
K = X W_{KV}^D W_K^U, \qquad
V = X W_{KV}^D W_V^U
$$

令低秩潜表示 $C_Q = X W_Q^D \in \mathbb{R}^{L \times r}$、$C_{KV} = X W_{KV}^D \in \mathbb{R}^{L \times r}$（跨所有头与 K/V 共享）。对第 $h$ 个头，定义可离线预计算的吸收矩阵 $W_{QK, h} = W_{Q, h}^U (W_{K, h}^U)^T \in \mathbb{R}^{r \times r}$，则：

$$
\text{MLA}(X)_h = \text{Softmax}\!\left(\frac{C_Q \, W_{QK, h} \, C_{KV}^T}{\sqrt{d_h}}\right) C_{KV} \, W_{V, h}^U
$$

</div>

{% details 展开推导：MLA 矩阵吸收（Weight Absorption）如何避免推理期显式重建大 KV 矩阵？ %}

直接按定义计算第 $h$ 个头的注意力分数时，需要将缓存的 $C_{KV} \in \mathbb{R}^{L \times r}$ 乘以 $W_{K,h}^U \in \mathbb{R}^{r \times d_h}$ 还原出 $K_h \in \mathbb{R}^{L \times d_h}$，这会重新引入庞大的中间显存读写。利用矩阵乘法结合律与转置性质 $(AB)^T = B^T A^T$，将第 $h$ 个头的注意力分子展开：

$$
\begin{aligned}
Q_h K_h^T &= \left(X W_Q^D W_{Q, h}^U\right) \left(X W_{KV}^D W_{K, h}^U\right)^T \\
&= \left(C_Q W_{Q, h}^U\right) \left(C_{KV} W_{K, h}^U\right)^T \\
&= C_Q \underbrace{\left(W_{Q, h}^U (W_{K, h}^U)^T\right)}_{W_{QK, h} \in \mathbb{R}^{r \times r}} C_{KV}^T
\end{aligned}
$$

同理，在输出侧将第 $h$ 个头的输出乘以输出投影矩阵对应分块 $W_h^O \in \mathbb{R}^{d_h \times d}$ 时，也可利用结合律吸收 $W_{V, h}^U$：

$$
\left(A_h C_{KV} W_{V, h}^U\right) W_h^O = \left(A_h C_{KV}\right) \underbrace{\left(W_{V, h}^U W_h^O\right)}_{W_{VO, h} \in \mathbb{R}^{r \times d}}
$$

**工程收益**：
1. **KV Cache 极致压缩**：每层每 token 只需缓存单个 $r$ 维向量 $C_{KV}$，显存占用从 $2 n_h d_h$ 骤降至 $r$（压缩比达 $2 n_h d_h / r$，例如 DeepSeek-V2 中 $n_h = 128, d_h = 128, r = 512$，单是压缩部分即可将 KV Cache 降低至标准 MHA 的约 $1/64$）。
2. **表达力不退化**：每个头仍拥有各自独立的上投影子空间 $W_{K, h}^U, W_{V, h}^U$，因此精度可媲美甚至优于全量 MHA。
3. **与 RoPE 的工程解耦（Decoupled RoPE）**：若直接对 $K_h = C_{KV} W_{K, h}^U$ 施加依赖位置的旋转矩阵 $R_m$，则 $W_{Q, h}^U R_{n-m} (W_{K, h}^U)^T$ 会夹在两个权重矩阵之间导致无法离线吸收。因此 DeepSeek-V2 在工程上额外拼接了一小段专用于携带位置信息的短向量 $k^R$（共享于所有头，不参与吸收），从而同时兼顾 RoPE 与矩阵吸收。

{% enddetails %}

#### 稀疏注意力（Sparse Attention）

为了缓解超长序列下密集因果注意力的 $O(L^2)$ 算力与显存复杂度，GPT-3（Brown et al., 2020）沿用了 Sparse Transformer（Child et al., 2019）的设计，在层间**交替使用全密集注意力与局部带状稀疏注意力**（Alternating Dense and Locally Banded Sparse Attention）。

| 注意力模式（对应 Slide 25 图示） | 单个位置 $i$ 的关注集合 | 单层时间/空间复杂度 | 全局感受野建立方式 |
| :--- | :--- | :---: | :--- |
| **(a) Full Causal Transformer** | 所有历史位置 $j \le i$ | $O(L^2 d)$ / $O(L^2)$ | 单层即可直连任意历史位置 |
| **(b) Sparse Transformer（Strided 跨步模式）** | 最近局部窗口（步长 $l \approx \sqrt{L}$）+ 每隔 $l$ 步的固定跨步列 | $O(L\sqrt{L}\, d)$ / $O(L\sqrt{L})$ | 经 2 层组合（局部 + 跨步）即可覆盖全部上文 |
| **(c) Sparse Transformer（Fixed 固定锚点模式）** | 所在局部块内历史词元 + 每个历史块末尾的固定汇总锚点列 | $O(L\sqrt{L}\, d)$ / $O(L\sqrt{L})$ | 通过固定锚点跨块传递全局摘要信息 |

---

### 2.4 前馈网络：从 ReLU FFN 到 SwiGLU

每个注意力子层之后紧跟一个**逐位置前馈网络**（Position-wise FFN），对每个词元向量独立施加非线性变换。

- **原始 Transformer（ReLU FFN）**：隐藏维度放大至 $4d$：

$$
\text{FFN}_{\text{ReLU}}(x) = \max(0,\, x W_1 + b_1)\, W_2 + b_2
$$

- **现代 LLM 标准（SwiGLU FFN，PaLM / LLaMA 及后续主流模型）**：引入门控线性单元（Gated Linear Unit）与平滑非单调激活函数 **Swish**（当 $\beta = 1$ 时即 **SiLU**）：

<div class="formula-card">
<div class="box-label">Swish 激活与 SwiGLU 前馈网络（Slide 20）</div>

$$
\text{Swish}_\beta(x) = x\,\sigma(\beta x), \qquad \sigma(x) = \frac{1}{1 + e^{-x}}
$$

$$
\text{FFN}_{\text{SwiGLU}}(x) = \Big(\text{Swish}(x W_1 + b_1) \odot (x W_2 + b_2)\Big) W_3 + b_3
$$

其中 $\odot$ 表示逐元素乘积（Hadamard Product），中间维度取 $d_{ff} = \frac{2}{3} \cdot 4d = \frac{8}{3}d$。注：幻灯片第 20 页末尾偏置项下标印作 $+ b_2$，实际对应第三层投影偏置 $b_3$；而 LLaMA 等现代大模型为提升稳定性与吞吐，通常会完全省略所有线性层偏置（Bias-free）：$\text{FFN}_{\text{SwiGLU}}(x) = (\text{SiLU}(x W_1) \odot (x W_2)) W_3$。

</div>

{% details 展开推导：为什么 SwiGLU 的中间维度恰好设为 8d/3 而不是 4d？ %}

对比两种 FFN 的权重矩阵参数量与单 Token 前向计算量（忽略可忽略的偏置项）：

1. **标准 ReLU FFN** 包含 2 个矩阵：$W_1 \in \mathbb{R}^{d \times 4d}$ 与 $W_2 \in \mathbb{R}^{4d \times d}$。
   - 参数量：$P_{\text{ReLU}} = 2 \cdot d \cdot 4d = 8 d^2$
   - 前向 FLOPs（每 token）：$2 \times 8d^2 = 16 d^2$

2. **SwiGLU FFN** 包含 3 个矩阵：门控投影 $W_1 \in \mathbb{R}^{d \times d_{ff}}$、值投影 $W_2 \in \mathbb{R}^{d \times d_{ff}}$ 与下投影 $W_3 \in \mathbb{R}^{d_{ff} \times d}$。
   - 参数量：$P_{\text{SwiGLU}} = 3 \cdot d \cdot d_{ff}$
   - 前向 FLOPs（每 token）：$2 \times 3 d d_{ff} = 6 d d_{ff}$

为了在**保持总参数量与计算预算严格一致**的前提下公平替换标准 FFN，令 $P_{\text{SwiGLU}} = P_{\text{ReLU}}$：

$$
3 \, d \, d_{ff} = 8 d^2 \quad \Longrightarrow \quad d_{ff} = \frac{8}{3} d = \frac{2}{3} \cdot 4d
$$

在硬件工程落地时（如 LLaMA），还会将 $\frac{8}{3} d$ 向上或向下取整为 `256` 的整数倍（例如 $d = 4096$ 时 $\frac{8}{3} \times 4096 \approx 10922.7$，LLaMA-7B 取 $d_{ff} = 11008 = 43 \times 256$），以对齐 GPU Tensor Core 的分块访存与矩阵乘尺寸，避免尾部填充造成算力浪费。

{% enddetails %}

---

### 2.5 残差连接与层归一化：Post-Norm vs Pre-Norm

#### 层归一化（Layer Normalization）与 RMSNorm

**LayerNorm** 在单个词元的特征维度（隐藏维 $d$）内计算均值与方差，将其标准化为零均值、单位方差后再通过可学习的仿射缩放 $w \in \mathbb{R}^d$ 与平移 $b \in \mathbb{R}^d$ 恢复表达能力：

<div class="formula-card">
<div class="box-label">LayerNorm 定义（Slide 15 & 21）</div>

$$
\mu(x) = \frac{1}{d}\sum_{j=1}^{d} x_j, \qquad
\sigma^2(x) = \frac{1}{d}\sum_{j=1}^{d} (x_j - \mu(x))^2
$$

$$
y_i = w_i \, \frac{x_i - \mu(x)}{\sqrt{\sigma^2(x) + \epsilon}} + b_i
$$

现代架构（如 LLaMA、Qwen、DeepSeek）进一步简化为 **RMSNorm**（Root Mean Square Normalization），去掉均值中心化与偏置项 $b_i$，仅用均方根 $\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{j=1}^d x_j^2 + \epsilon}$ 做缩放：$y_i = w_i \frac{x_i}{\text{RMS}(x)}$，在精度持平的前提下减少一次归约遍历与访存开销。

</div>

#### Post-Norm 与 Pre-Norm 的拓扑差异

结合残差连接（Residual Connection），归一化层放置位置的不同直接决定了深层 Transformer 的训练稳定性（Slide 21）：

```text
Post-Norm (原始 Transformer 2017)               Pre-Norm (GPT-3 / LLaMA 现代标准)

     x_{l+1}                                         x_{l+1}
        ▲                                               ▲
  [Layer Norm]                                       ( + ) ◀──────────┐
        ▲                                               ▲             │
     ( + ) ◀──────────┐                                 │           [FFN]
        ▲             │                                 │             ▲
        │           [FFN]                               │        [Layer Norm]
        │             ▲                                 ├─────────────┘
        ├─────────────┘                                 ▲
        ▲                                            ( + ) ◀──────────┐
  [Layer Norm]                                          ▲             │
        ▲                                               │     [Multi-Head Attn]
     ( + ) ◀──────────┐                                 │             ▲
        ▲             │                                 │        [Layer Norm]
        │     [Multi-Head Attn]                         ├─────────────┘
        │             ▲                                 ▲
        ├─────────────┘                                x_l
        ▲
       x_l
```

对应的递推方程分别为：

- **Post-Norm**：$x_{l+1} = \text{LN}\!\left(x_l + \text{Sublayer}(x_l)\right)$
- **Pre-Norm**：$x_{l+1} = x_l + \text{Sublayer}\!\left(\text{LN}(x_l)\right)$（需在最后一层输出进入 LM Head 前补充一个最终的 Final Norm）

{% details 展开推导：为什么 Pre-Norm 在深层网络中能避免梯度爆炸/消失并大幅降低对 Warmup 的敏感度？ %}

记第 $l$ 个子层变换为 $F_l(\cdot)$，总层数为 $L$，损失函数为 $\mathcal{L}$。分别考察梯度从顶层 $x_L$ 回传至底层 $x_0$ 的链式乘积：

**1. Post-Norm 反向梯度流**：

每一层的雅可比矩阵为：

$$
\frac{\partial x_{l+1}}{\partial x_l} = J_{\text{LN}}^{(l)} \left(I + \frac{\partial F_l(x_l)}{\partial x_l}\right)
$$

因此跨越多层后的梯度满足：

$$
\frac{\partial \mathcal{L}}{\partial x_0} = \frac{\partial \mathcal{L}}{\partial x_L} \prod_{l=0}^{L-1} J_{\text{LN}}^{(l)} \left(I + \frac{\partial F_l(x_l)}{\partial x_l}\right)
$$

注意 LayerNorm 的雅可比 $J_{\text{LN}}^{(l)}$ 具有缩放因子 $O\!\left(\frac{1}{\sigma(x_l + F_l(x_l))}\right)$。由于初始化时各层残差相加使方差逐层增大，主干通路上的恒等分支 $I$ 在**每一层都被迫穿过 $J_{\text{LN}}^{(l)}$ 的连乘**，导致靠近输出层的梯度显著大于底层（梯度范数跨层极不均衡）。若训练初期学习率过大而无足够长的 Warmup，顶层参数更新一步即失稳发散。

**2. Pre-Norm 反向梯度流**：

展开递推式 $x_L = x_0 + \sum_{l=0}^{L-1} F_l(\text{LN}(x_l))$，直接对 $x_0$ 求导：

$$
\frac{\partial \mathcal{L}}{\partial x_0} = \frac{\partial \mathcal{L}}{\partial x_L} \left(I + \sum_{l=0}^{L-1} \frac{\partial F_l(\text{LN}(x_l))}{\partial x_0}\right)
$$

主干残差通路全程是一条**未经任何归一化缩放的纯粹恒等梯度通道** $I$：损失梯度可直接无衰减地直达任意浅层，同时每层子模块输入均先被归一化至稳定方差，因而即使堆叠至 80–120 层，也能在极短 Warmup 下稳定收敛。

{% enddetails %}

---

### 2.6 相对位置编码与旋转位置编码（RoPE）

#### 相对位置不变性的动机

考虑两个句子（Slide 22）：
- `"I have a dream"`（`"I"` 在位置 0，`"dream"` 在位置 3）
- `"Today I have a dream"`（`"I"` 在位置 1，`"dream"` 在位置 4）

两句中 `"I"` 与 `"dream"` 之间的语义依存完全一致。理想的位置编码机制应当保证：任意两个位置 $i, j$ 之间的注意力相关性**仅依赖于相对距离 $j - i$，而与绝对位置平移 $\Delta$ 无关**：

$$
\text{Att}(x_i, x_j) = \text{Att}(x_{i+\Delta}, x_{j+\Delta})
$$

#### 旋转位置编码（Rotary Position Embedding, RoPE）

Su et al.（*RoFormer*, 2021）通过**乘性旋转变换**而非加性叠加实现了严格的相对位置内积性质。首先考虑二维向量 $x_m = \begin{pmatrix} x_{m,1} \\ x_{m,2} \end{pmatrix}$ 在绝对位置 $m$ 处的旋转编码：

<div class="formula-card">
<div class="box-label">RoPE 二维旋转与相对距离内积不变性（Slides 23–24）</div>

$$
f(x_m, m) = R_m x_m =
\begin{pmatrix}
\cos m\theta & -\sin m\theta \\
\sin m\theta & \cos m\theta
\end{pmatrix}
\begin{pmatrix}
x_{m,1} \\
x_{m,2}
\end{pmatrix}
$$

对于任意位置 $m$ 的查询向量与位置 $n$ 的键向量，经 RoPE 旋转后的点积严格满足：

$$
f(x_m, m)^T \cdot f(x_n, n) = x_m^T R_{n-m} x_n
$$

推广至 $d$ 维（$d$ 为偶数）头向量时，将相邻两维配对为 $d/2$ 个二维子空间，构造分块对角正交旋转矩阵：

$$
R_{\Theta, m}^d =
\begin{pmatrix}
\cos m\theta_1 & -\sin m\theta_1 & 0 & 0 & \cdots & 0 & 0 \\
\sin m\theta_1 & \cos m\theta_1 & 0 & 0 & \cdots & 0 & 0 \\
0 & 0 & \cos m\theta_2 & -\sin m\theta_2 & \cdots & 0 & 0 \\
0 & 0 & \sin m\theta_2 & \cos m\theta_2 & \cdots & 0 & 0 \\
\vdots & \vdots & \vdots & \vdots & \ddots & \vdots & \vdots \\
0 & 0 & 0 & 0 & \cdots & \cos m\theta_{d/2} & -\sin m\theta_{d/2} \\
0 & 0 & 0 & 0 & \cdots & \sin m\theta_{d/2} & \cos m\theta_{d/2}
\end{pmatrix}
$$

其中各子空间基频取 $\theta_j = 10000^{-2(j-1)/d},\; j \in \{1, \dots, d/2\}$。

</div>

{% details 展开推导：RoPE 相对距离不变性的矩阵与复数证明，以及 O(d) 稀疏工程实现 %}

**1. 矩阵恒等证明**：

计算 $R_m^T R_n$：

$$
\begin{aligned}
R_m^T R_n
&=
\begin{pmatrix}
\cos m\theta & \sin m\theta \\
-\sin m\theta & \cos m\theta
\end{pmatrix}
\begin{pmatrix}
\cos n\theta & -\sin n\theta \\
\sin n\theta & \cos n\theta
\end{pmatrix} \\
&=
\begin{pmatrix}
\cos m\theta \cos n\theta + \sin m\theta \sin n\theta & -\cos m\theta \sin n\theta + \sin m\theta \cos n\theta \\
-\sin m\theta \cos n\theta + \cos m\theta \sin n\theta & \sin m\theta \sin n\theta + \cos m\theta \cos n\theta
\end{pmatrix} \\
&=
\begin{pmatrix}
\cos((n - m)\theta) & -\sin((n - m)\theta) \\
\sin((n - m)\theta) & \cos((n - m)\theta)
\end{pmatrix}
= R_{n-m}
\end{aligned}
$$

因此对每个二维子空间均有 $f(x_m, m)^T f(x_n, n) = x_m^T R_m^T R_n x_n = x_m^T R_{n-m} x_n$；对分块对角矩阵 $R_{\Theta, m}^d$ 逐块求和后，依然严格仅依赖相对距离 $n - m$。

**2. 复数空间等价视角**：

将二维向量 $(x_{m,1}, x_{m,2})$ 视为复数 $z_m = x_{m,1} + i x_{m,2}$，旋转 $m\theta$ 等价于乘以单位模复指数 $e^{i m \theta}$。两向量点积等价于复内积实部：

$$
\langle f(x_m, m), f(x_n, n) \rangle = \text{Re}\!\left[(z_m e^{i m\theta})^* (z_n e^{i n\theta})\right] = \text{Re}\!\left[z_m^* z_n e^{i (n - m)\theta}\right]
$$

**3. 零开销 $O(d)$ 稀疏工程实现**：

由于 $R_{\Theta, m}^d$ 极度稀疏，生产代码中**绝不构造** $d \times d$ 旋转矩阵，而是通过两次逐元素乘法加一次重排在 $O(d)$ 时间完成：

$$
R_{\Theta, m}^d x =
\begin{pmatrix} x_1 \\ x_2 \\ x_3 \\ x_4 \\ \vdots \\ x_{d-1} \\ x_d \end{pmatrix}
\odot
\begin{pmatrix} \cos m\theta_1 \\ \cos m\theta_1 \\ \cos m\theta_2 \\ \cos m\theta_2 \\ \vdots \\ \cos m\theta_{d/2} \\ \cos m\theta_{d/2} \end{pmatrix}
+
\begin{pmatrix} -x_2 \\ x_1 \\ -x_4 \\ x_3 \\ \vdots \\ -x_d \\ x_{d-1} \end{pmatrix}
\odot
\begin{pmatrix} \sin m\theta_1 \\ \sin m\theta_1 \\ \sin m\theta_2 \\ \sin m\theta_2 \\ \vdots \\ \sin m\theta_{d/2} \\ \sin m\theta_{d/2} \end{pmatrix}
$$

此外，RoPE 仅作用于 $Q$ 和 $K$（不作用于 $V$），既保留了绝对位置缓存的兼容性（每个历史位置 $n$ 的 $R_n k_n$ 可直接写入 KV Cache），又天然具备随相对距离增大而衰减的远程注意力特性，且可通过调整基频（如 NTK-aware Scaling / YaRN）外推至更长上下文窗口。

{% enddetails %}

---

## 3. Transformer 训练工程与优化器体系

### 3.1 自回归交叉熵损失与 Teacher-Forcing

在监督训练与自回归语言建模中，给定包含 $N$ 条样本的数据集，模型最小化所有目标词元的负对数似然（交叉熵损失）：

<div class="formula-card">
<div class="box-label">自回归序列交叉熵损失（Slide 28）</div>

$$
\mathcal{L}(\theta) = -\sum_{n=1}^{N} \sum_{t=1}^{T_n} \log f_\theta\!\left(y_{n,t} \mid x_n, y_{n,1}, \dots, y_{n,t-1}\right)
$$

</div>

**Teacher-Forcing（教师强制）机制**：在训练阶段，解码器预测第 $t$ 个词元时，输入的历史前缀直接采用**真实标签前缀** $y_{1:t-1}$（假装模型此前每一步都预测正确），而非模型自己上一步生成的预测词元 $\hat{y}_{t-1}$。

- **系统收益**：配合第 2.2 节的因果掩码，整条序列所有 $T$ 个时间步的损失可在一次前向矩阵乘法中**完全并行计算**，彻底消除训练期的串行循环。
- **潜在副作用**：训练期见到的是无误的真实前缀，推理期却必须基于自身生成的可能含错前缀滚动预测，这种分布偏移称为**曝光偏差**（Exposure Bias）。

### 3.2 正则化：Dropout 与标签平滑（Label Smoothing）

在原始 Transformer（面向机器翻译 MT）训练配置中，核心正则化手段包括（Slides 29–30）：

1. **Dropout**：以概率 $p \in [0.1, 0.3]$ 施加于两个位置——① 每个子层输出进入残差相加之前；② 词嵌入与位置编码相加之后的输入表示上。
2. **标签平滑（Label Smoothing）**：将离散真实类别的硬 one-hot 分布软化，分配总计 $\epsilon = 0.1$ 的概率质量给所有非目标类别：

<div class="formula-card">
<div class="box-label">One-Hot 目标与标签平滑目标对比（类别总数 n）</div>

$$
\text{硬标签：}\quad y_i = \begin{cases} 1, & \text{属于类别 } i \\ 0, & \text{其他} \end{cases}
\qquad \Longrightarrow \qquad
\text{平滑标签：}\quad \tilde{y}_i = \begin{cases} 1 - \epsilon, & \text{属于类别 } i \\ \dfrac{\epsilon}{n - 1}, & \text{其他} \end{cases}
$$

原始 Transformer 取 $\epsilon = 0.1$；需注意在现代大规模预训练（如 LLaMA）中通常**关闭**标签平滑（见第 4.3 节）。

</div>

{% details 展开推导：为何 Softmax 无法严格达到 0/1，以及标签平滑的 KL 散度等价形式？ %}

**1. 硬标签导致 logits 发散与过度自信**：

设词表大小为 $n$，Softmax 输出 $p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$。要使真实类别概率 $p_y \to 1$ 且其余 $p_{k \ne y} \to 0$，必须要求差值 $z_y - z_k \to +\infty$。持续优化交叉熵会驱使权重范数与 logits 不断膨胀，模型对训练样本过度自信，泛化能力下降。

**2. 平滑交叉熵的数学分解**：

记平滑目标为 $\tilde{y} = (1 - \epsilon') y + \epsilon' u$（其中 $u = (\frac{1}{n}, \dots, \frac{1}{n})$ 为词表均匀分布，若按幻灯片严格写法排除真实类则 $\epsilon' = \frac{n}{n-1}\epsilon \approx \epsilon$）。将目标分布 $\tilde{y}$ 与预测分布 $p$ 的交叉熵展开：

$$
\begin{aligned}
H(\tilde{y}, p) &= -\sum_{i=1}^{n} \tilde{y}_i \log p_i \\
&= (1 - \epsilon') H(y, p) + \epsilon' H(u, p) \\
&= (1 - \epsilon') H(y, p) + \epsilon' \Big(D_{\text{KL}}(u \| p) + H(u)\Big)
\end{aligned}
$$

由于均匀分布熵 $H(u) = \log n$ 是常数，标签平滑等价于在标准交叉熵损失上追加一项**指向均匀分布的 KL 散度正则项** $\epsilon' D_{\text{KL}}(u \| p)$，从而惩罚过尖锐的预测分布，促使同类样本 logits 差距保持在有界常数内（提升翻译 BLEU，尽管会略微抬高验证集困惑度 PPL）。而在万亿 token 规模的现代 LLM 预训练中，数据几乎不重复（仅 1–2 个 epoch），过拟合风险低，开启标签平滑反而会损伤生成校准度与精确概率估计，因此 LLaMA 等现代大模型改用无标签平滑的交叉熵 + 辅助 z-loss。

{% enddetails %}

### 3.3 词表、批处理策略、硬件基准与模型平均

原始 Transformer 机器翻译训练的完整工程设定汇总如下（Slides 29、31、34）：

| 工程维度 | 原始 Transformer（Vaswani et al., 2017）配置 | 系统考量 |
| :--- | :--- | :--- |
| **分词与词表** | WMT En-De：37K **BPE**；WMT En-Fr：32K **WordPiece**（与 BPE 类似） | 平衡词表内存开销与 OOV（未登录词）覆盖率（详见 [L06 · 分词与词嵌入](../lec06-tokenization/)） |
| **长度分桶批处理** | 按近似句子长度分组（Length Bucketing）组成 Batch，同时保留批次间随机打乱（Shuffling） | 显著降低同一 Batch 内的 `<pad>` 填充冗余，提升有效 token 计算占比 |
| **训练硬件与耗时** | 单机 8 GPU（2017 年论文采用 NVIDIA P100）；Base 模型 100k 步（12 小时），Large 模型 300k 步（3.5 天） | 全并行架构将训练时长从 RNN 的数周压缩至小时/天级 |
| **模型平均（Model Average）** | Base 模型取最后 5 个 Checkpoint（每 10 分钟保存一次）做参数平均得到单一最终模型 | 在平坦损失盆地内平均参数可降低方差、稳定提升测试 BLEU，且零额外推理开销 |
| **解码长度约束** | 生成上限设为 `源句长度 + 50`（解码算法详见下一讲 [L07 · 生成与投机解码](../lec07-decoding/)） | 防止自回归解码陷入死循环重复生成 |

### 3.4 学习率调度与优化器演进：Noam、Adam、AdamW 与 Muon

#### Noam 学习率预热与逆平方根衰减调度

原始 Transformer 采用著名的 **Warmup + Inverse Square Root Decay**（Noam）调度策略：在前 $t_0$ 步（`warmup_steps`，论文取 $t_0 = 4000$）线性增大步长，随后按步数的逆平方根衰减：

<div class="formula-card">
<div class="box-label">Noam 学习率调度公式（Slide 31）</div>

$$
\eta(t) = \frac{1}{\sqrt{d}} \min\!\left(\frac{1}{\sqrt{t}},\; \frac{t}{\sqrt{t_0^3}}\right)
$$

其中 $d = d_{\text{model}}$ 为模型隐藏维度，$t \ge 1$ 为当前训练步数，$t_0$ 为预热步数。

</div>

{% details 展开推导：验证 Noam 调度的分段转折点与峰值学习率 %}

令括号内两项相等以求分段转折点 $t^*$：

$$
\frac{1}{\sqrt{t^*}} = \frac{t^*}{\sqrt{t_0^3}} \implies (t^*)^{3/2} = t_0^{3/2} \implies t^* = t_0
$$

因此调度曲线严格分为两个连续阶段：
1. **线性预热期**（$1 \le t \le t_0$）：$\eta(t) = \frac{1}{\sqrt{d \, t_0^3}} \cdot t$，从接近 0 线性上升，避免训练初期（尤其在 Post-Norm 与随机初始化下）大方差梯度破坏权重方向；
2. **逆平方根衰减期**（$t > t_0$）：$\eta(t) = \frac{1}{\sqrt{d \, t}}$，随训练推进平滑缩小步长以收敛至局部极小点。

在转折点 $t = t_0$ 处达到**峰值学习率**：

$$
\eta_{\max} = \eta(t_0) = \frac{1}{\sqrt{d \cdot t_0}}
$$

例如 Base 模型（$d = 512, t_0 = 4000$）峰值学习率为 $\frac{1}{\sqrt{512 \times 4000}} \approx 6.99 \times 10^{-4}$；模型宽度 $d$ 越大，峰值学习率按 $d^{-1/2}$ 自动缩小，与现代大模型的宽度缩放规律一致。

{% enddetails %}

#### Adam 优化器及其偏差修正

Adam 结合了一阶动量（梯度指数滑动平均）与二阶自适应缩放（梯度平方指数滑动平均），每步更新流程如下（Slide 32）：

<div class="formula-card">
<div class="box-label">Adam 优化器完整迭代方程</div>

记第 $t$ 步反向自动微分得到的梯度为 $g_t = \nabla \ell(x_t)$（初始化 $m_0 = 0, v_0 = 0$）：

$$
\begin{aligned}
m_{t+1} &= \beta_1 m_t + (1 - \beta_1)\, g_t && \text{（一阶动量 / Momentum）} \\
v_{t+1} &= \beta_2 v_t + (1 - \beta_2)\, g_t^2 && \text{（二阶矩 / Variance 估计）} \\
\hat{m}_{t+1} &= \frac{m_{t+1}}{1 - \beta_1^{t+1}}, \qquad \hat{v}_{t+1} = \frac{v_{t+1}}{1 - \beta_2^{t+1}} && \text{（零初始化偏差修正）} \\
x_{t+1} &= x_t - \frac{\eta}{\sqrt{\hat{v}_{t+1}} + \epsilon}\, \hat{m}_{t+1} && \text{（自适应参数更新）}
\end{aligned}
$$

注：幻灯片第 32 页第一行将 $m_{t+1}$ 中的加号笔误写作减号（若 $m$ 取负梯度则末行应为加号）；标准 Adam 算法与 PyTorch `torch.optim.Adam` 实现均为上述加号形式。

</div>

{% details 展开推导：Adam 为什么要除以 (1 - beta^{t+1}) 做偏差修正？ %}

由于初始值 $m_0 = 0$，将一阶动量递推式展开至第 $k = t + 1$ 步：

$$
m_k = (1 - \beta_1) \sum_{i=1}^{k} \beta_1^{k - i} g_{i-1}
$$

假设各步梯度服从平稳分布 $\mathbb{E}[g_i] = \mu_g$，对两边取期望并应用等比数列求和公式：

$$
\mathbb{E}[m_k] = (1 - \beta_1)\,\mu_g \sum_{i=1}^{k} \beta_1^{k-i} = (1 - \beta_1)\,\mu_g \cdot \frac{1 - \beta_1^k}{1 - \beta_1} = (1 - \beta_1^k)\,\mu_g
$$

当训练刚开始（如 $k = 1, \beta_1 = 0.9, \beta_2 = 0.999$）时，$(1 - \beta_2^1) = 0.001$，$v_1$ 严重偏向于 0，若不修正会导致初始有效步长被放大 $\sqrt{1000} \approx 31.6$ 倍！除以 $(1 - \beta_1^k)$ 和 $(1 - \beta_2^k)$ 恰好消去零初始化偏差，使 $\mathbb{E}[\hat{m}_k] = \mu_g$ 且 $\mathbb{E}[\hat{v}_k] = \mathbb{E}[g^2]$。

{% enddetails %}

#### 从 AdamW 到 Muon：现代大模型优化器演进

| 优化器 | 代表使用模型 | 核心更新机制 | 显存与系统特征 |
| :--- | :--- | :--- | :--- |
| **Adam** | 原始 Transformer (2017) | 自适应一二阶矩缩放；若直接向损失加 $L_2$ 正则 $\frac{\lambda}{2}\|x\|^2$，正则梯度会被 $\frac{1}{\sqrt{\hat{v}}}$ 扭曲缩放 | 每个参数需维护 $m, v$ 两个 FP32 状态（混合精度训练占 12 字节/参数，详见 [L15 · ZeRO 显存优化](../lec15-zero/)） |
| **AdamW** | GPT-3、LLaMA 系列、绝大多数 LLM | **解耦权重衰减**（Decoupled Weight Decay）：$x_{t+1} = (1 - \eta\lambda)x_t - \frac{\eta}{\sqrt{\hat{v}_{t+1}}+\epsilon}\hat{m}_{t+1}$，权重衰减独立于二阶自适应缩放 | 有效解耦学习率与正则强度，显著改善大模型泛化与训练稳定性 |
| **Muon** | 前沿开源大模型（如 DeepSeek 生态探索） | 面向 **2D 权重矩阵**，对动量矩阵 $M$ 执行快速**牛顿-舒尔茨迭代**（Newton-Schulz Iterations）近似正交化为极因子 $U V^T$（近似矩阵符号函数），再执行矩阵更新 | 无需维护逐元素二阶矩 $v$（降低优化器状态显存），且将各奇异方向步长统一归一化，显著提升矩阵参数收敛效率；1D 参数（Norm/Embedding）仍配合 AdamW |

{% details 展开补充：Muon 中的牛顿-舒尔茨（Newton-Schulz）正交化迭代原理 %}

设 2D 权重矩阵的动量矩阵为 $M \in \mathbb{R}^{m \times n}$，其奇异值分解为 $M = U \Sigma V^T$。Muon 的目标是用最近的半正交矩阵 $O = U V^T$（将所有非零奇异值拉齐为 $1$）替换 $M$ 作为更新方向，从而避免少数大奇异值方向主导更新而小奇异值方向停滞。

直接做 SVD 分解在 GPU 上极其昂贵且难以并行，Muon 先将 $M$ 按 Frobenius 范数归一化 $X_0 = M / \|M\|_F$（保证奇异值落在 $(0, 1]$ 内），再运行 5 步纯矩阵乘法的五次多项式牛顿-舒尔茨迭代：

$$
X_{k+1} = a X_k + b (X_k X_k^T) X_k + c (X_k X_k^T)^2 X_k
$$

由于 $X_k X_k^T = U \Sigma_k^2 U^T$，每步迭代等价于对所有奇异值并行施加标量映射 $\sigma \mapsto a\sigma + b\sigma^3 + c\sigma^5$（典型系数 $a = 3.4445, b = -4.7750, c = 2.0315$）。该迭代全部由 BF16 矩阵乘法构成，在 Tensor Core 上极快，5 步即可将区间 $(0, 1]$ 内的奇异值迅速推近至 $1$ 附近。

{% enddetails %}

---

## 4. 三大里程碑预训练模型深度剖析：T5、GPT-3 与 LLaMA

自 2017 年 Transformer 问世后，大语言模型经历了从 **Encoder-Decoder 统一文本转换（T5）** 到 **超大规模 Decoder-only 涌现（GPT-3）**，最终收敛至 **现代开源架构标准（LLaMA）** 的清晰演进路径。

### 4.0 横向架构演进总览

| 维度 | Original Transformer (2017) | T5 (2020) | GPT-3 (2020) | LLaMA (2023) |
| :--- | :--- | :--- | :--- | :--- |
| **整体拓扑** | Encoder-Decoder | Encoder-Decoder | Decoder-only | Decoder-only |
| **归一化位置与类型** | Post-Norm（LayerNorm） | Pre-Norm（RMSNorm 无偏置） | Pre-Norm（LayerNorm） | Pre-Norm（RMSNorm） |
| **FFN 激活函数** | ReLU（$d_{ff} = 4d$） | ReLU / GEGLU（v1.1） | GeLU（$d_{ff} = 4d$） | **SwiGLU**（$d_{ff} = \frac{8}{3}d$ 取整） |
| **位置编码** | 绝对正弦位置编码 | 相对位置偏置（Relative Bias） | 可学习绝对位置编码 | **RoPE** 旋转位置编码 |
| **注意力机制** | 密集 MHA | 密集 MHA | 交替密集 + 局部带状稀疏 MHA | 密集 MHA（LLaMA-2/3 演进为 GQA） |
| **预训练目标** | 有监督序列翻译 | 随机跨度去噪恢复（Span Corruption） | 无监督下一词元预测 | 无监督下一词元预测 + 辅助 z-loss |
| **代表最大规模** | ~213M（Large） | 11B | 175B | 65.2B（LLaMA-1） |

---

### 4.1 T5：统一文本到文本迁移范式（Raffel et al., JMLR 2020）

**核心思想**：将所有 NLP 任务（翻译、分类、回归、摘要、问答）统一表述为 **"Text-to-Text"**——输入端以自然语言前缀指定任务指令，输出端直接生成文本答案。

#### 模型规格与解码超参（Slide 36）

T5 采用标准 Encoder-Decoder Transformer，解码使用束搜索（Beam Search），**Beam Width = 4，Length Penalty = 0.6**。三个核心尺寸规格如下：

| 模型规格 | 参数量 | 块数（Encoder / Decoder 各） | $d_{\text{model}}$ | $d_{ff}$ | $d_{kv}$ | 注意力头数 $n_{\text{heads}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **T5-Base** | 220M | 12 | 768 | 3072 | 64 | 12 |
| **T5-3B** | 3B | 24 | 1024 | 16384 | 128 | 32 |
| **T5-11B** | 11B | 24 | 1024 | 65536 | 128 | 128 |

注意 T5-11B 的特殊缩放方式：保持 $d_{\text{model}} = 1024$ 不变，而是大幅拉宽 $d_{ff} = 65536$ 与头数 $n_{\text{heads}} = 128$（总注意力投影宽度 $128 \times 128 = 16384$）。

#### 预训练语料与跨度去噪目标（Slides 37–38）

- **预训练语料**：**C4**（Colossal Clean Crawled Corpus），从 Common Crawl 清洗过滤得到的 **750 GB** 英文高质量语料，至今仍广泛用于预训练配比。
- **预训练目标（Span Corruption / Cloze-style QA）**：随机破坏原文中 **15%** 的词元，将每个连续被遮挡的片段替换为唯一哨兵词元（Sentinel Token，如 `<X>`、`<Y>`），要求解码器按标准下一词元交叉熵损失仅预测被遮挡的片段序列：

```text
Original text : Thank you [for inviting] me to your party [last] week.
Inputs (Enc)  : Thank you <X> me to your party <Y> week.
Targets (Dec) : <X> for inviting <Y> last <Z>
```

- **训练吞吐与总 Token 数**：通过多序列打包（Sequence Packing）填满每个长度 512 的窗口，每批次 **128 条序列 × 512 长度 = 65,536（约 65K）tokens/batch**，共预训练 **0.5M（50 万）步**，累计训练约 **34B tokens**（$5 \times 10^5 \times 65536 \approx 3.28 \times 10^{10}$）。

#### 多任务指令微调（Multitask SFT，Slides 37 & 39）

预训练完成后，T5 在四大类下游任务上进行统一自然语言指令微调——语言理解/分类（GLUE / SuperGLUE）、摘要（CNN/DailyMail）、问答（SQuAD）、翻译（WMT 英译德/法/罗）：

| 任务类型 | 输入格式（含自然语言任务指令） | 目标输出文本 |
| :--- | :--- | :--- |
| 机器翻译 | `"translate English to German: That is good."` | `"Das ist gut."` |
| 语法可接受度（CoLA） | `"cola sentence: The course is jumping well."` | `"not acceptable"` |
| 语义相似度回归（STS-B） | `"stsb sentence1: The rhino grazed on the grass. sentence2: A rhino is grazing in a field."` | `"3.8"` |
| 新闻摘要 | `"summarize: state authorities dispatched emergency crews tuesday to survey the damage after an onslaught of severe weather in mississippi..."` | `"six people hospitalized after a storm in attala county."` |

这种将任务指令直接融入自然语言输入的统一格式，使模型具备向未见任务泛化的能力；进一步大规模扩展指令微调集合后，直接演化出了 **T0** 与 **Flan-T5**。

---

### 4.2 GPT-3：超大规模 Decoder-Only 与算力缩放（Brown et al., NeurIPS 2020）

#### 架构设计（Slide 43）

GPT-3 全面转向纯 **Decoder-only** 无监督自回归预训练，在标准 Transformer 上做出四项关键调整：
1. **改进的权重初始化**（Modified Initialization，按层数 $\frac{1}{\sqrt{2N}}$ 缩放残差输出层权重，稳定深层残差方差）；
2. **Pre-Normalization**（替代 Post-Norm）；
3. **可逆分词**（Reversible Tokenization，字节级 BPE，无损编码任意 UTF-8 字符串）；
4. **交替密集与局部带状稀疏注意力**（Alternating Dense and Locally Banded Sparse Attention）。

#### 完整模型尺寸族谱（Slide 44）

| 模型名称 | 参数量 $n_{\text{params}}$ | 层数 $n_{\text{layers}}$ | 模型维度 $d_{\text{model}}$ | 注意力头数 $n_{\text{heads}}$ | 单头维度 $d_{\text{head}}$ | Batch Size（tokens） | 学习率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-3 Small** | 125M | 12 | 768 | 12 | 64 | 0.5M | $6.0 \times 10^{-4}$ |
| **GPT-3 Medium** | 350M | 24 | 1024 | 16 | 64 | 0.5M | $3.0 \times 10^{-4}$ |
| **GPT-3 Large** | 760M | 24 | 1536 | 16 | 96 | 0.5M | $2.5 \times 10^{-4}$ |
| **GPT-3 XL** | 1.3B | 24 | 2048 | 24 | 128 | 1M | $2.0 \times 10^{-4}$ |
| **GPT-3 2.7B** | 2.7B | 32 | 2560 | 32 | 80 | 1M | $1.6 \times 10^{-4}$ |
| **GPT-3 6.7B** | 6.7B | 32 | 4096 | 32 | 128 | 2M | $1.2 \times 10^{-4}$ |
| **GPT-3 13B** | 13.0B | 40 | 5140* | 40 | 128 | 2M | $1.0 \times 10^{-4}$ |
| **GPT-3 175B ("GPT-3")** | 175.0B | 96 | 12288 | 96 | 128 | 3.2M | $0.6 \times 10^{-4}$ |

*注：Brown et al. (2020) 原论文 Table 2.1（及 Slide 44）将 GPT-3 13B 的 $d_{\text{model}}$ 印作 `5140`，按 $n_{\text{heads}} \times d_{\text{head}} = 40 \times 128$ 实际对应 `5120`；此外可见明显的工程缩放规律：随着参数量增大，**Batch Size 稳步放大**（0.5M → 3.2M），而**峰值学习率单调递减**（$6.0 \times 10^{-4} \to 0.6 \times 10^{-4}$）。*

#### 预训练语料配比（Slide 45，总训练量 300B tokens）

GPT-3 并非按原始语料大小均匀采样，而是对高质量语料（WebText2、Wikipedia、Books1）进行**过采样**，对海量网页语料（Common Crawl）进行**欠采样**：

| 数据集 | 原始规模（tokens） | 训练混合采样权重 | 训练 300B tokens 经历的 Epochs |
| :--- | :---: | :---: | :---: |
| **Common Crawl（过滤后）** | 410 billion | 60% | 0.44 |
| **WebText2** | 19 billion | 22% | 2.9 |
| **Books1** | 12 billion | 8% | 1.9 |
| **Books2** | 55 billion | 8% | 0.43 |
| **Wikipedia** | 3 billion | 3% | 3.4 |

#### 训练总算力跨代对比（Slide 46）

将训练总算力统一换算为 **Petaflop/s-days**（$1\text{ PF-day} = 10^{15}\text{ FLOP/s} \times 86400\text{ s} = 8.64 \times 10^{19}\text{ FLOPs}$），Slide 46 对数坐标柱状图揭示了三个数量级的算力跃迁：

- **BERT / RoBERTa 家族**：BERT-Base（~2 PF-days）→ BERT-Large（~6）→ RoBERTa-Base（~18）→ RoBERTa-Large（~50）；
- **T5 家族**：T5-Small（~2）→ T5-Base（~8）→ T5-Large（~27）→ T5-3B（~105）→ T5-11B（~380）；
- **GPT-3 家族**：GPT-3 Small（~2.6）→ Medium（~7.5）→ Large（~16）→ XL（~28）→ 2.7B（~56）→ 6.7B（~140）→ 13B（~270）→ **GPT-3 175B（~3,640 PF-days）**。

{% details 展开校验：用 6ND 公式反推 GPT-3 175B 的训练总算力 %}

对于稠密 Transformer 模型，前向传播每个 token 经过每个参数贡献约 $2$ FLOPs（一次乘加），反向传播计算激活梯度与权重梯度贡献约 $4$ FLOPs（详见 [L04 · 深度学习框架与自动微分](../lec04-dlframework/) 矩阵乘反向 FLOPs 分析），故总训练计算量满足经验公式 $C \approx 6 N D$：

$$
C_{\text{GPT-3 175B}} \approx 6 \times (175 \times 10^9) \times (300 \times 10^9) = 3.15 \times 10^{23}\text{ FLOPs}
$$

换算为 Petaflop/s-days：

$$
\frac{3.15 \times 10^{23}}{8.64 \times 10^{19}\text{ FLOPs / PF-day}} \approx 3645.8\text{ PF-days}
$$

与 Slide 46 图表中 GPT-3 175B 约 `3640 PF-days` 的实测值高度吻合。

{% enddetails %}

---

### 4.3 LLaMA：现代开源大模型架构定型（Touvron et al., 2023）

LLaMA 将此前各家论文中经过验证的最优模块有机整合进统一的 **Decoder-only** 骨架，奠定了当今开源与闭源大模型的标准架构基线（Slide 40）：

- **Pre-Normalization**（源自 GPT-3，并采用 **RMSNorm** 提升稳定性与速度）；
- **SwiGLU 激活函数**（源自 PaLM，中间维取 $\frac{8}{3}d$ 并对齐 256 倍数）；
- **Rotary Embeddings（RoPE）**（源自 RoFormer，替代绝对位置编码）。

#### 完整模型尺寸表（Slide 41）

| 参数量 `params` | 隐藏维度 `dimension` | 头数 `n heads` | 层数 `n layers` | 峰值学习率 `learning rate` | 批大小 `batch size` | 训练词元数 `n tokens` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **6.7B** | 4096 | 32 | 32 | $3.0 \times 10^{-4}$ | 4M | 1.0T |
| **13.0B** | 5120 | 40 | 40 | $3.0 \times 10^{-4}$ | 4M | 1.0T |
| **32.5B** | 6656 | 52 | 60 | $1.5 \times 10^{-4}$ | 4M | 1.4T |
| **65.2B** | 8192 | 64 | 80 | $1.5 \times 10^{-4}$ | 4M | 1.4T |

与 GPT-3 175B 仅训练 300B tokens 形成鲜明对比，LLaMA 在更小参数规模（6.7B–65.2B）上投入了 **1.0T–1.4T tokens**（超训练 / Over-training），以换取极高的**推理性价比**（更低的推理显存与延迟预算）。

#### 训练策略与全开源预训练语料配比（Slide 42）

**损失函数设计**：
1. 采用标准自回归语言模型交叉熵损失（所有词元的平均负对数似然），**不使用 Label Smoothing**；
2. 增加**辅助损失**（Auxiliary z-loss，形式为 $\alpha (\log Z)^2$，其中 $Z = \sum_k e^{z_k}$ 为 Softmax 归一化分母），鼓励 $\log Z$ 逼近 $0$，防止低精度（BF16/FP16）训练后期 logits 整体漂移引发数值溢出或训练尖刺（Loss Spike）。

**全开源预训练语料构成**：

| 数据集 | 采样比例（Sampling prop.） | 经历轮数（Epochs，按 1.4T tokens 计） | 磁盘占用（Disk size） |
| :--- | :---: | :---: | :---: |
| **CommonCrawl** | 67.0% | 1.10 | 3.3 TB |
| **C4** | 15.0% | 1.06 | 783 GB |
| **Github** | 4.5% | 0.64 | 328 GB |
| **Wikipedia** | 4.5% | 2.45 | 83 GB |
| **Books** | 4.5% | 2.23 | 85 GB |
| **ArXiv** | 2.5% | 1.06 | 92 GB |
| **StackExchange** | 2.0% | 1.03 | 78 GB |

---

## 5. 代码研读、全讲总结与工程自检

<div class="takeaway">

**全讲核心要点回溯（Slides 47–48）**：
1. **Transformer 与 LLM 核心组件**：词嵌入与位置编码（从正弦编码演进至 RoPE）、缩放点积多头注意力（演进至 GQA 与 MLA 低秩矩阵吸收）、因果掩码、残差连接与层归一化（从 Post-Norm 演进至 Pre-Norm + RMSNorm）、前馈网络（从 ReLU 演进至 SwiGLU）。
2. **训练工程技术**：Teacher-Forcing 并行化、Dropout、Label Smoothing（MT 常用而现代 LLM 预训练关闭）、长度分桶批处理、Noam Warmup 调度、优化器演进（Adam → AdamW → Muon）以及 Checkpoint 模型平均。
3. **预训练与微调范式**：从掩码跨度恢复（T5）与下一词元自回归预测（GPT-3 / LLaMA），到以自然语言指令模板驱动的多任务有监督微调（T5 / T0 / Flan-T5 / InstructGPT）。

</div>

### 代码研读与下讲预习

- **经典逐行代码对照（Slide 49）**：Harvard NLP *The Annotated Transformer* — [https://nlp.seas.harvard.edu/annotated-transformer/](https://nlp.seas.harvard.edu/annotated-transformer/)，建议与 [HW3 · Transformer 构建](../hw3-transformer/) 同步精读实现。
- **下一讲预习文献（Slide 51，衔接 [L06 · 分词与词嵌入](../lec06-tokenization/)）**：
  - Rico Sennrich, Barry Haddow, Alexandra Birch, *Neural Machine Translation of Rare Words with Subword Units* (BPE), ACL 2016
  - Taku Kudo, John Richardson, *SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing*, EMNLP 2018

### 工程自检 Q&A（对应 Slide 50 Quiz）

{% details 自检 1：如果将某 32 层、d = 4096、32 头（d_h = 128）的 FP16 模型从 MHA 改为 GQA（8 KV 头）或 MLA（潜维 r = 512），单请求 8K 上下文的 KV Cache 显存分别下降多少？ %}

**解析**：按公式 $\text{KV Bytes} = N_{\text{layers}} \times L \times (\text{每层每 token 元素数}) \times 2\text{ B}$ 计算（$N_{\text{layers}} = 32,\; L = 8192$）：

1. **标准 MHA**（$n_{kv} = 32$）：每层每 token 存 $2 \times 32 \times 128 = 8192$ 个 FP16 数（$16\text{ KB}$）。
   - 总显存：$32 \times 8192 \times 16\text{ KB} = 4.0\text{ GB}$。
2. **GQA**（$n_{kv} = 8$）：每层每 token 存 $2 \times 8 \times 128 = 2048$ 个 FP16 数（$4\text{ KB}$）。
   - 总显存：$1.0\text{ GB}$（相比 MHA 压缩 **4×**）。
3. **MLA**（仅缓存 $C_{KV} \in \mathbb{R}^{512}$，不含额外 Decoupled RoPE 小向量）：每层每 token 仅存 $512$ 个 FP16 数（$1\text{ KB}$）。
   - 总显存：$256\text{ MB}$（相比 MHA 压缩 **16×**；即使计入额外 64 维共享 RoPE 键向量，总显存也仅 $288\text{ MB}$，压缩超 **14×**）。

{% enddetails %}

{% details 自检 2：在原始 Transformer（2017）的基础上，现代 LLaMA 风格模型做了哪四项核心架构替换？各自解决了什么工程或数学问题？ %}

**解析**：
1. **Encoder-Decoder → Decoder-only**：统一预训练与推理计算图，通过因果掩码直接利用无标注互联网文本执行下一词元预测，具备极强的规模扩展律（Scaling Law）与少样本上下文学习能力。
2. **Post-Norm (LayerNorm) → Pre-Norm (RMSNorm)**：保持主干残差通路上的恒等梯度直达所有浅层，解决深层网络梯度失衡与对 Warmup 的脆弱依赖；RMSNorm 进一步省去均值计算归约，提升 GPU 访存效率。
3. **绝对正弦位置编码 → RoPE**：将位置信息从加性叠加改为作用于 $Q/K$ 的乘性正交旋转，使注意力点积严格仅依赖相对距离 $n - m$，且与 KV Cache 天然兼容、利于长上下文外推。
4. **ReLU FFN ($4d$) → SwiGLU FFN ($\frac{8}{3}d$)**：引入平滑门控机制，在参数量与 FLOPs 严格持平的前提下显著提升语言建模困惑度与下游任务精度。

{% enddetails %}

{% details 自检 3：为什么 MLA 中不能直接对还原出的 K_h 施加标准 RoPE，否则会破坏矩阵吸收？ %}

**解析**：矩阵吸收依赖的关键代数变形是 $Q_h K_h^T = C_Q \big(W_{Q,h}^U (W_{K,h}^U)^T\big) C_{KV}^T$，其中乘积 $W_{Q,h}^U (W_{K,h}^U)^T$ **与词元位置无关**，因此可在推理前离线合并为一个定常矩阵。若直接对 $Q_h$ 与 $K_h$ 施加标准 RoPE，点积变为：

$$
(C_Q W_{Q,h}^U R_m^T)(C_{KV} W_{K,h}^U R_n^T)^T = C_Q \Big(W_{Q,h}^U \, R_{n-m} \, (W_{K,h}^U)^T\Big) C_{KV}^T
$$

此时依赖相对位置 $(n-m)$ 的旋转矩阵 $R_{n-m}$ 被夹在 $W_{Q,h}^U$ 与 $(W_{K,h}^U)^T$ 中间，无法合并为与位置无关的静态矩阵，迫使推理时必须对每个历史位置重新展开 $K_h$，丧失 MLA 的低显存带宽优势。DeepSeek-V2 通过 **Decoupled RoPE** 将注意力通道拆分为“不带 RoPE 的压缩主通道（执行矩阵吸收）”与“维度极小且跨头共享的 RoPE 位置通道”之和，完美化解了该矛盾。

{% enddetails %}

{% details 自检 4：LLaMA 为什么既关闭了 Label Smoothing，又额外加入了惩罚 Softmax 归一化对数项 log(Z) 的辅助 z-loss？ %}

**解析**：
- **关闭 Label Smoothing**：机器翻译语料小、重复多，需要标签平滑抑制过拟合；而 LLaMA 预训练数据达 1T–1.4T tokens（几乎单遍扫描），过拟合风险极低，施加 0.1 的均匀平滑会人为压低模型对确定词元的置信度、恶化困惑度与概率校准。
- **加入辅助 z-loss**：Softmax 具有全局平移不变性——将所有词元的 logits 同时加上任意常数 $c$，输出概率分布完全不变，但 $\log Z = \log \sum_k e^{z_k}$ 会随之平移 $+c$。在长时间低精度（BF16/FP16）预训练中，如果 logits 出现无约束的整体正向或负向漂移，会迅速触发指数溢出（`inf`/`NaN`）或精度损失。加入 $\alpha (\log Z)^2$ 锚定 $\log Z \approx 0$，在不改变最优概率分布的前提下彻底锁死了 logits 的绝对尺度，显著抑制训练 Loss Spike。

{% enddetails %}
