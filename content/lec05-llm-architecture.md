## 一、课程导览与前置回顾

### Slide 01 · 大语言模型架构：Transformer 及其变体

![Slide 01：大语言模型架构 Transformer 及其变体](/assets/slides/lec05-llm-architecture/slide-01.jpg)

**大语言模型架构：Transformer 及其变体**（LLM Architecture: Transformer and variants）

- 主讲人：Lei Li（李磊）
- 所属机构：卡内基梅隆大学计算机科学学院（Carnegie Mellon University, School of Computer Science）语言技术研究所（Language Technologies Institute, LTI）
- 课程标识：LLM Systems（大语言模型系统，CMU 11-868）

---

### Slide 02 · 上节回顾：计算图、自动微分与深度学习框架

![Slide 02：上节回顾 计算图与自动微分](/assets/slides/lec05-llm-architecture/slide-02.jpg)

回顾上一讲 [Lecture 04（深度学习框架与自动微分）](../lec04-dlframework/) 的核心内容：

- **神经网络参数学习**（Learning parameters of an NN）依赖于梯度计算（gradient calculation）。
- **计算图**（Computation Graph）：
  - 执行前向计算的方式是沿有向无环图（DAG）进行**拓扑遍历**（topological traversal）。
- **自动微分**（Auto Differentiation）：
  - 构建用于梯度计算的**反向计算图**（backward computation graph）。
- **系统整合：深度学习框架**（Deep Learning Framework）：
  1. **定义程序**：即构建包含占位符（placeholders）、变量（variable）与算子（operation）节点的符号计算图（symbolic computation graph）。
  2. **执行程序**：在一组可用硬件设备上执行（经优化的）计算图。

---

### Slide 03 · 本讲议程（一）：编码器-解码器架构

![Slide 03：本讲议程 编码器-解码器架构](/assets/slides/lec05-llm-architecture/slide-03.jpg)

本讲围绕四大核心模块展开，当前红色箭头指向第一部分：

- $\Rightarrow$ **编码器-解码器架构**（Encoder-decoder Architecture）
- **Transformer 模型**（Transformer Model）
  - 嵌入层（Embedding）
  - 多头注意力与解码器自注意力（Multihead Attention, Decoder Self-Attention）
  - 前馈网络与 SwiGLU（FFN and SwiGLU）
  - 层归一化（Layernorm）
  - 旋转位置嵌入（RoPE）
- **Transformer 的训练技术与性能**（Training Techniques and Performance of Transformer）
- **预训练大语言模型**（Pretrained LLMs）

---

## 二、编码器-解码器架构与注意力机制动机

### Slide 04 · 语言模型的三种架构类型

![Slide 04：语言模型的三种架构类型](/assets/slides/lec05-llm-architecture/slide-04.jpg)

本页从架构拓扑与生成范式两个维度，将主流语言模型划分为三类：

| 架构类型 | 生成范式与特征 | 结构示意 | 代表模型 |
| :--- | :--- | :--- | :--- |
| **仅编码器**（Encoder-only） | 掩码语言模型（Masked LM）、非自回归（Non-autoregressive） | 单个 `Encoder` 模块 | BERT、RoBERTa、ESM（面向蛋白质序列） |
| **编码器-解码器**（Encoder-decoder） | 条件序列到序列生成 | `Encoder` 输出经箭头传入 `Decoder` | T5、T5Gemma |
| **仅解码器**（Decoder-only） | 自回归（Autoregressive） | 单个 `Decoder` 模块 | GPT、LLaMA、QWen、ProGen（面向蛋白质序列） |

---

### Slide 05 · 编码器-解码器（Encoder-Decoder）范式

![Slide 05：编码器-解码器范式](/assets/slides/lec05-llm-architecture/slide-05.jpg)

左侧架构图以中译英任务为例展示编码器-解码器的数据流：

- **源序列**（Source）：`我喜欢唱歌和跳舞。` 输入至 **Encoder**，编码后的上下文表示沿有向边传递至 **Decoder**。
- **目标序列**（target）：**Decoder** 基于编码器表示生成 `I like singing and dancing.`。

右侧框出的核心概率分解公式：

$$p_\theta(y \mid x) = \prod_{i} p(y_i \mid x, y_{1:i-1})$$

- 箭头指向下划线标注的 $p(y_i \mid x, y_{1:i-1})$：该条件概率分布由神经网络（即 **Transformer**）进行建模。

---

### Slide 06 · 序列到序列学习（Seq2Seq）

![Slide 06：序列到序列学习](/assets/slides/lec05-llm-architecture/slide-06.jpg)

- **条件文本生成**（Conditional text generation）：直接学习一个从源序列映射到目标序列的函数：

$$p_\theta(y \mid x) = \prod_{t} p(y_t \mid x, y_{1:t-1}; \theta)$$

- **早期的编码器/解码器主干**：循环神经网络 **LSTM** 或 **GRU**。

**底部展开结构图解析**：

- **Encoder（左侧 5 步 RNN）**：按时间步依次读入源序列词元嵌入（蓝色向量）`I`、`like`、`dancing`、`.`、`<eos>`，每步更新隐状态向量（紫色向量）并向右传递；最终隐状态汇总整句语义，作为初始状态送入解码器。
- **Decoder（右侧 4 步 RNN）**：以 `<bos>` 为起始输入，自回归逐词生成目标序列（Target）：读入 `<bos>` 预测 `我`，读入 `我` 预测 `喜欢`，读入 `喜欢` 预测 `跳舞`，读入 `跳舞` 预测 `<eos>` 结束生成。
- 参考文献：Sutskever et al., *Sequence to Sequence Learning with Neural Networks*, 2014.

---

### Slide 07 · 新架构的设计动机：全局上下文与并行编码

![Slide 07：新架构的设计动机](/assets/slides/lec05-llm-architecture/slide-07.jpg)

针对 RNN/LSTM 串行递归难以并行且存在长程信息瓶颈的局限，本页提出新架构的核心设计动机：

- **全局上下文与并行化**（Full context and parallel）：在编码器与解码器两端均采用**注意力机制**（Attention）。
- **摒弃循环结构 $\implies$ 并发编码**（no recurrent $\implies$ concurrent encoding）：不再依赖逐步递推隐状态，能够同时对整个源序列执行并行编码。

下方沿用中译英编码器-解码器示意图（Source: `我喜欢唱歌和跳舞。` $\to$ `Encoder` $\to$ `Decoder` $\to$ target: `I like singing and dancing.`）。

---

### Slide 08 · 注意力机制的动机：跨语言词对齐差异

![Slide 08：注意力机制的动机 跨语言词对齐差异](/assets/slides/lec05-llm-architecture/slide-08.jpg)

本页以同一语义在法语、英语、日语三种语言中的逐词对齐图，直观说明为何翻译任务需要灵活的词级动态对齐能力：

- **法语（顶部）**：`Je veux essayer un costume que j'ai vu dans une boutique en face de l'hôtel`
- **英语（中部）**：`I want to try on a suit that I saw in a shop that's across the street from the hotel`
- **日语（底部）**：`私は ホテル の 向かいに ある お店 で 見た スーツを 着て み たい です。`

**对齐连线观察**：

- **法语—英语**之间词序高度近似单调（连线大多近似垂直或轻微斜交，如 `Je`—`I`、`un costume`—`a suit`、`l'hôtel`—`the hotel`）。
- **英语—日语**之间除主语 `I`—`私は` 保持句首对应外，其余成分几乎呈**完全逆序交叉**（连线在中段大幅交叉，例如句尾的 `the hotel` 对应日语靠前的 `ホテル`，而靠前的 `want` 对应日语句末的 `たい`）。
- 固定窗口或单向递推很难高效捕获这种远距离重排关系，因此需要**注意力机制**在任意位置对之间建立直接的动态对齐权重。

---

## 三、Transformer 模型核心组件与现代变体

### Slide 09 · 本讲议程（二）：Transformer 模型

![Slide 09：本讲议程 Transformer 模型](/assets/slides/lec05-llm-architecture/slide-09.jpg)

本页红色箭头推进至第二部分：

- 编码器-解码器架构（Encoder-decoder Architecture）
- $\Rightarrow$ **Transformer 模型**（Transformer Model）
  - 嵌入层（Embedding）
  - 多头注意力与解码器自注意力（Multihead Attention, Decoder Self-Attention）
  - 前馈网络与 SwiGLU（FFN and SwiGLU）
  - 层归一化（Layernorm）
  - 旋转位置嵌入（RoPE）
- Transformer 的训练技术与性能（Training Techniques and Performance of Transformer）
- 预训练大语言模型（Pretrained LLMs）

---

### Slide 10 · Transformer 整体架构与数据流

![Slide 10：Transformer 整体架构与数据流](/assets/slides/lec05-llm-architecture/slide-10.jpg)

本页以中译英实例完整描绘经典 Encoder-Decoder Transformer（Vaswani et al., *Attention Is All You Need*, 2017）的内部数据流：

- **源端嵌入与编码器**（左侧虚线框 `Encoder`）：
  - 源句 `我 喜 欢 唱 歌 和 跳 舞 。` 通过左侧 **Token Embedding Table**（`我 一 和 ...`）查表映射为词元向量，并加上位置嵌入（`+pos emb`）。
  - 经过多层堆叠的 **MHA + FFN**（多头注意力 + 前馈网络）模块；虚线箭簇表明编码器内每个位置都与整句所有位置执行双向交互，输出顶部整句上下文隐藏表示序列。
- **跨注意力连接**（顶部粗黑总线）：编码器顶层输出向量序列作为 Key/Value 同时馈入解码器的每一层 `MHA + FFN`。
- **目标端嵌入与解码器**（右侧虚线框 `Decoder`）：
  - 目标词元序列以 `<BOS>`、`I`、`like` 为输入，经右侧 **Token Embedding Table**（`I like you ...`）查表并加上位置嵌入（`+pos emb`）。
  - 解码器内多层 `MHA + FFN` 之间的彩色有向箭头仅指向当前位置及左侧历史位置（绿色：第 1 位仅看自身；橙色：第 2 位看前两位；青色：第 3 位看前三位），体现**单向因果自注意力**。
  - 每步顶层输出经 **Softmax** 预测下一个词元（`I`、`like`、`singing`，完整目标为 `I like singing and dancing.`），推理时前一步预测的词元回填至下一步输入。

---

### Slide 11 · 词元嵌入与位置嵌入（Embedding）

![Slide 11：词元嵌入与位置嵌入](/assets/slides/lec05-llm-architecture/slide-11.jpg)

- **词元嵌入**（Token Embedding，分词技术将在下一讲 [Lecture 06（分词与词嵌入）](../lec06-tokenization/) 详述）：
  - 将离散的词元索引映射为稠密向量：$\text{token index} \to \text{vector}$。
  - 输入嵌入与输出投影可从同一查找表（lookup table）中**共享（绑定，tied）权重**。
- **位置嵌入**（Positional Embedding）：
  - 用于区分处于序列不同位置的词元；将位置标签映射为与词元嵌入维度 $d$ 相同的向量。
  - 对于第 $t$ 个位置、第 $i$ 组维度（偶维 $2i$ 与奇维 $2i+1$），幻灯片给出的正弦余弦公式为：

$$PE_{t, 2i} = \sin\left(\frac{t}{1000^{2i/d}}\right)$$

$$PE_{t, 2i+1} = \cos\left(\frac{t}{1000^{2i/d}}\right)$$

  > **注**：原版幻灯片此处底数印作 $1000$，Vaswani et al. (2017) 原始论文标准底数为 $10000$。

---

### Slide 12 · 正弦余弦位置嵌入（Sinusoidal Positional Embedding）

![Slide 12：正弦余弦位置嵌入热力图](/assets/slides/lec05-llm-architecture/slide-12.jpg)

左侧复现第 $t$ 个位置、第 $i$ 组维度的正弦余弦位置编码公式：

$$PE_{t, 2i} = \sin\left(\frac{t}{1000^{2i/d}}\right), \qquad PE_{t, 2i+1} = \cos\left(\frac{t}{1000^{2i/d}}\right)$$

**右侧热力图解析**（*128-Dimensional Positional Encoding Heatmap*）：

- **横轴**：位置时间步 `Position (Timestep): 1000`（范围 $0$ 至 $999$）。
- **纵轴**：嵌入维度 `Embedding Dimension: 128`（从顶部 $0$ 向下递增至 $127$）。
- **颜色条**：嵌入数值范围 $[-1.00, +1.00]$（深红接近 $-1.0$，白色为 $0.0$，深蓝接近 $+1.0$）。
- **频率分布特征**：低维度索引（图上方）振荡波长极短、频率极高，对相邻细粒度位置敏感；高维度索引（图下方）波长呈几何级数拉长、变化平缓，负责编码长距离全局位置信息，构成类似多尺度二进制时钟的连续位置表征。

---

### Slide 13 · 多头注意力（Multi-head Attention）

![Slide 13：多头注意力](/assets/slides/lec05-llm-architecture/slide-13.jpg)

- 不再对每个词元仅使用单一向量执行一次注意力计算；
- 而是将其**拆分到多个注意力头**（multiple heads）的子空间中；
- 每个头独立执行缩放点积注意力（Scaled Dot-Product Attention），最后拼接并通过输出线性投影合并：

$$\mathrm{Head}_i = \mathrm{Attention}\left(Q W_i^Q,\; K W_i^K,\; V W_i^V\right)$$

$$\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}\left(\mathrm{Head}_1, \mathrm{Head}_2, \dots, \mathrm{Head}_h\right) W^O$$

**右侧结构图**：输入 $Q, K, V$ 分别经过 $h$ 组独立的 `Linear` 投影层，并行输入 $h$ 层堆叠的 `Scaled Dot-Product Attention` 模块，输出沿特征维 `Concat` 拼接后再经过一层 `Linear`（即 $W^O$）输出。

---

### Slide 14 · 多头注意力的矩阵维度与缩放因子

![Slide 14：多头注意力的矩阵维度与缩放因子](/assets/slides/lec05-llm-architecture/slide-14.jpg)

本页引用 Jay Alammar 的 *The Illustrated Transformer* 图示，拆解单头注意力的矩阵乘法形状：

- $X$ 为来自上一层的输入嵌入矩阵，形状为 $\text{num of tok} \times \text{dim}$（序列长度 $\times$ 隐藏维度）。
- **线性投影（左侧）**：
  - **Query**：$X \times W^Q = Q$
  - **Key**：$X \times W^K = K$
  - **Value**：$X \times W^V = V$
- **缩放点积注意力（右侧）**：

$$Z = \mathrm{softmax}\left(\frac{Q \times K^T}{\sqrt{d_k}}\right) V$$

  - 其中 $Q \times K^T$ 产生形状为 `sent len x sent len`（序列长度 $\times$ 序列长度）的注意力分数矩阵；
  - 经 $\mathrm{softmax}$ 归一化并与 $V$ 相乘后，得到输出矩阵 $Z$，形状为 `len x dim`（序列长度 $\times$ 头部维度）。
- **课堂思考问题**：**为什么要点积除以 $\sqrt{d}$？（Q: why divided by sqrt(d)?）**
  - **原理解析**：假设 $q, k$ 各分量独立同分布且均值为 $0$、方差为 $1$，则点积 $q \cdot k = \sum_{j=1}^{d_k} q_j k_j$ 的方差为 $d_k$。当 $d_k$ 较大时，点积数值幅度过大，会将 Softmax 推向梯度几乎为零的饱和区；除以 $\sqrt{d_k}$ 可将方差重新缩放回 $1$，维持梯度稳定。

---

### Slide 15 · 多头注意力与前馈网络（MHA & FFN）内部结构

![Slide 15：多头注意力与前馈网络内部结构](/assets/slides/lec05-llm-architecture/slide-15.jpg)

本页给出单个 Transformer 层内部 **MHA** 与 **FFN** 两大子层的完整计算公式与数据流图：

- **顶部公式**：

$$\mathrm{Attention}(Q, K, V, x) = \mathrm{Softmax}\left(\frac{(Qx)^T Kx}{\sqrt{d}}\right) \cdot (Vx)^T$$

$$\mathrm{FFN}(x) = \max(0,\; x \cdot W_1 + b_1) \cdot W_2 + b_2$$

- **左侧 MHA 子层数据流**：
  1. 底部输入向量序列 $x$ 分别投影为 $Qx$、$Kx$、$Vx$（图中虚线框显示按多头切分）。
  2. $Qx$ 与 $Kx$ 做点积并缩放：$(Qx)^T \times Kx / \sqrt{d_k}$，经 **Softmax** 得到多头注意力权重立方体（蓝白方格矩阵栈）。
  3. 注意力权重与 $Vx$ 相乘（`×`），拼接输出（绿色向量）后通过输出 **Linear** 层（红色向量）。
  4. 经 **LayerNorm** 归一化（图中给出逐元素归一化公式）：

$$y_i = w_i \frac{x_i - \mu(x)}{\sigma(x)} + b_i$$

  5. 与来自底部的残差支路相加（`+`）后送入右侧 FFN 子层。
- **右侧 FFN 子层数据流**：
  - 输入向量依次经过 `Linear`（升维，黄色）$\to$ `ReLU` 激活（紫色）$\to$ `Linear`（降维回原隐藏维度，红色）$\to$ `LayerNorm`（灰色），最终与绕过 FFN 的**残差连接**（Residual Conn）相加（`+`）输出本层结果。

---

### Slide 16 · 注意力变体：分组查询注意力（GQA）

![Slide 16：分组查询注意力 GQA](/assets/slides/lec05-llm-architecture/slide-16.jpg)

为降低推理阶段 KV Cache 显存占用与带宽压力，分组查询注意力（Grouped-Query Attention, GQA）将多个 Query 头编组，组内共享同一组 Key/Value 投影：

$$\mathrm{Head}_i = \mathrm{Attention}\left(X W_h^Q,\; X W_{g(h)}^K,\; X W_{g(h)}^V\right)$$

$$\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}\left(\mathrm{Head}_1, \mathrm{Head}_2, \dots, \mathrm{Head}_h\right) W^O$$

其中 $g(h)$ 表示第 $h$ 个 Query 头所映射到的 KV 组索引。

**底部对比图示**：

- **Multi-head（左图，MHA）**：8 个 Query 头（蓝色）一一对应 8 个独立 Key 头（粉色）与 8 个独立 Value 头（黄色）。
- **Grouped-query（右图，GQA）**：同样 8 个 Query 头，每 2 个 Query 头为一组，仅共享 4 个 Key 头与 4 个 Value 头，直接将 KV 投影与 KV Cache 减半（推广至所有 Query 共享 1 组 KV 即为 MQA）。
- 参考文献：Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai, *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, EMNLP 2023.

---

### Slide 17 · 注意力变体：多头潜在注意力（MLA）

![Slide 17：多头潜在注意力 MLA](/assets/slides/lec05-llm-architecture/slide-17.jpg)

- **显存瓶颈**：推理时缓存的 Keys 与 Values 占用大量 GPU 显存（后续将在 [Lecture 20（PagedAttention 与 KV Cache）](../lec20-pagedattention/) 中深入讨论），单层单序列的 KV 元素量为：

$$2 \cdot \mathrm{len} \cdot n_h \cdot d_h$$

  （右侧缩略图提示标准注意力计算中需保留历史所有词元的 $K^T$ 与 $V$ 矩阵）。
- **低秩潜在压缩思想**：不再为每个词元、每个头分别缓存维度为 $d_h$ 的 $K, V$ 向量，而是将其压缩至秩为 $r$ 的低维潜在空间（latent space with rank $r$）：

$$Q = X \cdot W_Q^D \cdot W_Q^U$$

$$K = X \cdot W_{KV}^D \cdot W_K^U$$

$$V = X \cdot W_{KV}^D \cdot W_V^U$$

  - 图中红色标注阐明矩阵维度与共享机制：
    - 下投影矩阵 $W_Q^D, W_{KV}^D$ 维度为 $d \times r$；
    - 上投影矩阵 $W_Q^U, W_K^U, W_V^U$ 维度为 $r \times (n \cdot d_h)$；
    - **Key 与 Value 共享同一个下投影矩阵 $W_{KV}^D$**（Key and Value share down-projection）。
- **工业界应用**：首次提出于 **DeepSeek-V2**，已成为现代大语言模型广泛采用的注意力架构之一。

---

### Slide 18 · 多头潜在注意力（MLA）的矩阵吸收与缓存推导

![Slide 18：多头潜在注意力 MLA 矩阵吸收推导](/assets/slides/lec05-llm-architecture/slide-18.jpg)

本页延续 MLA 的低秩分解公式（顶部再次强调：下投影为 $d \times r$、上投影为 $r \times (n \cdot d_h)$，且 **Key 与 Value 不仅彼此共享下投影，还在所有注意力头之间共享**），给出推理时避免显式还原完整 $K$ 矩阵的**矩阵吸收**（weight absorption）等价改写：

$$Q = X \cdot W_Q^D \cdot W_Q^U, \qquad K = X \cdot W_{KV}^D \cdot W_K^U, \qquad V = X \cdot W_{KV}^D \cdot W_V^U$$

对第 $h$ 个注意力头，展开 MLA 计算并利用矩阵乘法结合律重组：

$$\begin{aligned}
\mathrm{MLA}(x)_h &= \mathrm{Softmax}\left(\frac{X \cdot W_Q^D \cdot W_{Q,h}^U \cdot \left(X \cdot W_{KV}^D \cdot W_{K,h}^U\right)^T}{\sqrt{d_h}}\right) \cdot X \cdot W_{KV}^D \cdot W_{V,h}^U \\
&= \mathrm{Softmax}\left(\frac{C_Q \cdot W_{QK,h} \cdot C_{KV}^T}{\sqrt{d_h}}\right) \cdot C_{KV} \cdot W_{V,h}^U
\end{aligned}$$

右下角红色标注列出**预计算 / 缓存项**（Precomputed/cached）：

- **离线预合并权重**：$W_{QK,h} = W_{Q,h}^U \cdot \left(W_{K,h}^U\right)^T$
- **低秩潜在表示**：$C_Q = X \cdot W_Q^D$，$C_{KV} = X \cdot W_{KV}^D$

推理阶段只需在 KV Cache 中缓存极小维度的共享潜在向量 $C_{KV}$（每词元仅 $r$ 维，而非 $2 n_h d_h$ 维），即可通过吸收矩阵 $W_{QK,h}$ 直接计算各头注意力分数，大幅削减显存占用。

---

### Slide 19 · 解码器自注意力掩码（Decoder Self-Attention Mask）

![Slide 19：解码器自注意力掩码](/assets/slides/lec05-llm-architecture/slide-19.jpg)

- **编码器**（Encoder）采用**双向注意力**（bidirectional attention），每个词元可关注序列中的所有位置。
- **解码器**（Decoder）采用**单向（因果）注意力**（unidirectional attention）：
  - 在执行 `Softmax` 之前，将当前位置右侧（未来词元）对应的注意力分数**掩码置为 $-\infty$**（Maskout right side before softmax (-inf)），经指数运算后权重精确变为 $0$，防止信息泄漏。

**图示说明**：

- **左下 $5 \times 5$ 掩码网格**：白色下三角区域（含主对角线）为允许关注的可见历史与当前位置，右上角深灰色上三角区域为被屏蔽的未来位置。
- **右侧缩放点积注意力框图**（Scaled Dot-Product Attention）：自底向上依次为 `Q, K` $\to$ `MatMul` $\to$ `Scale` $\to$ `Mask (opt.)` $\to$ `SoftMax`，再与旁路直通的 `V` 做 `MatMul` 输出。

---

### Slide 20 · 基于 SwiGLU 的前馈网络（FFN with SwiGLU）

![Slide 20：基于 SwiGLU 的前馈网络](/assets/slides/lec05-llm-architecture/slide-20.jpg)

本页对比经典 ReLU FFN 与现代 LLM 标配的 SwiGLU FFN：

- **Swish 激活函数**（左侧曲线与公式）：

$$\mathrm{swish}(x) = x\,\sigma(\beta x), \qquad \sigma(x) = \frac{1}{1 + e^{-x}}$$

  - 左侧坐标曲线显示 Swish 是平滑、非单调激活函数：在 $x > 0$ 时近似线性增长，在 $x < 0$ 附近存在轻微负向凹谷并渐近趋于 $0$，避免了 ReLU 在负半轴梯度完全截断的问题。
- **传统 ReLU FFN**（右上）：

$$\mathrm{FFN}(x) = \max(0,\; x \cdot W_1 + b_1) \cdot W_2 + b_2$$

  - 仅含两个权重矩阵 $W_1, W_2$，中间隐藏层维度设为 $\mathrm{dim} = 4d$。
- **SwiGLU FFN**（右下）：

$$\mathrm{FFN}_{\mathrm{SwiGLU}}(x) = \left(\mathrm{Swish}(x \cdot W_1 + b_1) \odot (x \cdot W_2 + b_2)\right) \cdot W_3 + b_2$$

  > **注**：幻灯片末项偏置印作 $b_2$（标准记法通常记为 $b_3$，LLaMA 等现代实现则常省略全部偏置项）。
  - 包含三个线性变换矩阵 $W_1, W_2, W_3$（门控支路、值支路与输出投影）及逐元素哈达玛积 $\odot$。为与 ReLU FFN 保持相近的总参数量与计算量，中间维度按比例缩减为：

$$\mathrm{dim} = \frac{2}{3} \times 4d$$

- **应用现状**：被 **LLaMA 及此后几乎所有现代大语言模型**广泛采用（used in LLaMA and all later LLMs）。

---

### Slide 21 · 残差连接与层归一化（Post-norm 与 Pre-norm）

![Slide 21：残差连接与层归一化](/assets/slides/lec05-llm-architecture/slide-21.jpg)

左侧要点：

- **残差连接**（Residual Connection）：在子层输入与输出间引入恒等捷径，缓解深层网络梯度消失。
- **层归一化作用**：在每一层内部将特征激活标准化为**零均值与单位方差**（Make it zero mean and unit variance within layer）。
- 两种主流排布范式：**Post-norm** 与 **Pre-norm**。

**右侧结构对比图解析**：

- **左列（Post-norm，原始 Transformer 2017 采用）**：主干路径自下而上为 $x_l \to$ 分叉进入 `Multi-Head Attention` $\to$ `addition`（残差相加）$\to$ **`Layer Norm` 位于主干上** $\to$ 分叉进入 `FFN` $\to$ `addition` $\to$ **`Layer Norm` 位于主干上** $\to x_{l+1}$。残差主干被 LayerNorm 截断，深层训练时更容易出现梯度不稳定，往往需要精细的 Learning Rate Warmup。
- **右列（Pre-norm，GPT-2/3、LLaMA 等现代 LLM 采用）**：`Layer Norm` 移入支路内部，置于 `Multi-Head Attention` 与 `FFN` 之前；主干灰色箭头从 $x_l$ 经两次 `addition` 无阻断直达 $x_{l+1}$，构成一条纯净的梯度高速通道，训练收敛显著更稳健。

---

### Slide 22 · 相对位置嵌入（Relative Positional Embedding）

![Slide 22：相对位置嵌入](/assets/slides/lec05-llm-architecture/slide-22.jpg)

通过对比两个仅在句首相差一词的句子引出相对位置建模需求：

- 例句 1：`"I have a dream"`
- 例句 2：`"Today I have a dream"`
- **核心问题**：在这两句话中，词元 `"I"` 与 `"dream"` 之间的注意力权重应当如何表现？
- **设计目标**：确保两个词元嵌入之间的相似度**仅依赖于它们的相对位置距离**，而与各自在句子中的绝对位置无关（平移不变性）：

$$\mathrm{Att}(x_i, x_j) = \mathrm{Att}(x_{i+\Delta}, x_{j+\Delta})$$

---

### Slide 23 · 旋转位置嵌入（RoPE）：二维旋转原理

![Slide 23：旋转位置嵌入 RoPE 二维原理](/assets/slides/lec05-llm-architecture/slide-23.jpg)

旋转位置嵌入（Rotary Position Embedding, RoPE）的核心目标是让注意力权重（仅）取决于位置差（make the attention weight depending (only) on position distance）。

在二维平面（$d=2$）下，将位置 $m$ 处的二维向量 $x_m = (x_{m,1}, x_{m,2})^T$ 逆时针旋转角度 $m\theta$：

$$f(x_m, m) = \begin{pmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{pmatrix} \begin{pmatrix} x_{m,1} \\ x_{m,2} \end{pmatrix}$$

由正交旋转矩阵性质 $R_m^T R_n = R_{n-m}$，两个位置旋转后向量的内积自动仅依赖相对位移 $n - m$：

$$f(x_m, m) \cdot f(x_n, n) = x_m^T R_{n-m} x_n$$

**底部 RoFormer 原理图解析**：

- 上半部分（$d=2$ 虚线框）：展示常数角频率 $\theta_1$ 与位置索引 $m$ 共同决定旋转角 $m\theta_1$，将原始 Query/Key 二维向量 $(x_1, x_2)$ 在平面坐标系中旋转至位置编码后的向量 $(x'_1, x'_2)$。
- 下半部分（整句多维示意）：对句子 `Enhanced Transformer with Rotary Position Embedding`（位置 $1 \sim 6$），将每个词元的 $d$ 维 Query/Key 向量两两分组为 $d/2$ 对，分别施加对应频率 $\theta_1, \theta_2, \dots, \theta_{d/2}$ 的二维旋转，得到位置编码后的 Query/Key 向量。
- 参考文献：Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021.

---

### Slide 24 · 旋转位置嵌入（RoPE）：高维分块推广

![Slide 24：旋转位置嵌入 RoPE 高维分块推广](/assets/slides/lec05-llm-architecture/slide-24.jpg)

本页将 RoPE 从 $d=2$ 推广至高维向量（以 $d=4$ 为例）：通过**分块对角旋转矩阵**对每对相邻维度独立施加不同频率 $\theta_1, \theta_2, \dots$ 的二维旋转（非对角块全为 $0$）：

$$f(x_m, m) = \begin{pmatrix} \cos(m\theta_1) & -\sin(m\theta_1) & 0 & 0 \\ \sin(m\theta_1) & \cos(m\theta_1) & 0 & 0 \\ 0 & 0 & \cos(m\theta_2) & -\sin(m\theta_2) \\ 0 & 0 & \sin(m\theta_2) & \cos(m\theta_2) \end{pmatrix} \begin{pmatrix} x_{m,1} \\ x_{m,2} \\ x_{m,3} \\ x_{m,4} \end{pmatrix}$$

高维情形下同样严格满足相对位置内积恒等式：

$$f(x_m, m)^T \cdot f(x_n, n) = x_m^T R_{n-m} x_n$$

右下角附 RoFormer 多对维度并行旋转示意图。

- 参考文献：Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021.

---

### Slide 25 · 稀疏注意力（Sparse Attention）

![Slide 25：稀疏注意力](/assets/slides/lec05-llm-architecture/slide-25.jpg)

- **GPT-3 的注意力模式**：交替使用**稠密注意力**（dense attention）与**局部带状稀疏注意力**（locally banded sparse attention）模式（Alternating dense and locally banded sparse attention patterns）。

**底部三种注意力连接矩阵对比**（上方小网格表示二维感受野示意，下方大矩阵为因果注意力连接掩码，深蓝为当前位置或直接局部关注，浅蓝为跨步/固定锚点关注，灰色为屏蔽位置）：

- **(a) Transformer**：标准稠密因果注意力，下三角矩阵全部填充，时间与空间复杂度为 $O(n^2)$。
- **(b) Sparse Transformer (strided)**：步长稀疏注意力，结合局部滑动带状窗口与固定步长周期性关注的斜线模式，将复杂度降至 $O(n\sqrt{n})$。
- **(c) Sparse Transformer (fixed)**：固定块稀疏注意力，每个位置关注当前局部块内前序词元，并跨块关注若干固定列位置（摘要锚点词元）。
- 参考文献：Brown, Tom, et al., *Language models are few-shot learners*, Advances in Neural Information Processing Systems 33 (2020): 1877–1901.

---

## 四、Transformer 训练技术与优化策略

### Slide 26 · 本讲议程（三）：Transformer 训练技术与性能

![Slide 26：本讲议程 Transformer 训练技术与性能](/assets/slides/lec05-llm-architecture/slide-26.jpg)

本页红色箭头推进至第三部分：

- 编码器-解码器架构（Encoder-decoder Architecture）
- Transformer 模型（Transformer Model）
  - Embedding / Multihead Attention, Decoder Self-Attention / FFN and SwiGLU / Layernorm / RoPE
- $\Rightarrow$ **Transformer 的训练技术与性能**（Training Techniques and Performance of Transformer）
- 预训练大语言模型（Pretrained LLMs）

---

### Slide 27 · 原始论文中的 Transformer 配置与结构

![Slide 27：原始论文中的 Transformer 配置与结构](/assets/slides/lec05-llm-architecture/slide-27.jpg)

左侧列出 Vaswani et al. (2017) 原版 Transformer 的关键超参数规格：

- 编码器层数：$C = 6$ 层（C layers of encoder (=6)）。
- 解码器层数：$D = 6$ 层（D layers of decoder (=6)）。
- 词元嵌入维度（Token Embedding）：**512**（base 版本），**1024**（large 版本）。
- 前馈网络中间维度：**FFN dim = 2048**（对应 base 版本的 $4 \times 512$）。

**右侧三层级联架构图**（出自原论文 Fig. 1 与 Fig. 2）：

1. **完整 Encoder-Decoder 框架**：左侧编码器由 `Inputs` $\to$ `Input Embedding` + 正弦位置编码 $\to$ 堆叠的（`Multi-Head Attention` + `Add & Norm` + `Feed Forward` + `Add & Norm`）组成；右侧解码器接收右移目标序列 `Outputs (shifted right)` $\to$ `Output Embedding` + 正弦位置编码 $\to$ 堆叠的（`Masked Multi-Head Attention` + `Add & Norm` + 交叉 `Multi-Head Attention` + `Add & Norm` + `Feed Forward` + `Add & Norm`）$\to$ `Linear` $\to$ `Softmax` 输出 `Output Probabilities`。
2. **中层放大**：`Multi-Head Attention` 的 $h$ 路并行线性投影、缩放点积注意力、`Concat` 与输出线性层。
3. **最右放大**：`Scaled Dot-Product Attention` 内部的 `MatMul` $\to$ `Scale` $\to$ `Mask (opt.)` $\to$ `SoftMax` $\to$ `MatMul`。

---

### Slide 28 · Transformer 的训练目标与教师强制（Teacher-Forcing）

![Slide 28：Transformer 的训练目标与教师强制](/assets/slides/lec05-llm-architecture/slide-28.jpg)

- 序列条件概率的链式分解：

$$P(Y \mid X) = \prod P(y_t \mid y_{<t}, x)$$

- **训练损失函数：交叉熵**（Training loss: Cross-Entropy）：

$$\ell = -\sum_{n} \sum_{t} \log f_\theta(x_n, y_{n,1}, \dots, y_{n,t-1})$$

  其中 $f_\theta(\cdot)$ 给出模型在真实目标词元 $y_{n,t}$ 上的预测概率。
- **训练阶段采用教师强制**（Teacher-forcing during training）：
  - 在预测第 $t$ 个词元时，直接将**真实标签前缀**（groundtruth for prefix）送入解码器输入，而非使用模型上一步自身生成的预测词元；配合因果掩码，整个目标序列所有时间步可在单次前向传播中完全并行计算损失。

右侧再次附中译英编码器-解码器示意（Source: `我喜欢唱歌和跳舞。` $\to$ target: `I like singing and dancing`）。

---

### Slide 29 · 机器翻译中的 Transformer 训练技巧

![Slide 29：机器翻译中的 Transformer 训练技巧](/assets/slides/lec05-llm-architecture/slide-29.jpg)

本页总结原始 Transformer 论文在机器翻译（MT）任务上采用的三大正则化与词表工程细节：

- **Dropout**：
  - 施加在每个子层输出进入**残差连接之前**（Applied to before residual）；
  - 同时施加在词元嵌入与位置嵌入之和（embedding, pos emb.）上；
  - 丢弃概率 $p = 0.1 \sim 0.3$。
- **标签平滑**（Label smoothing）：
  - 将 $0.1$ 的概率质量分配给非真实标签类别（0.1 probability assigned to non-truth）。
- **词表构建**（Vocabulary）：
  - **英德翻译（En-De）**：使用 **BPE** 构建 37K 共享子词词表；
  - **英法翻译（En-Fr）**：使用 **WordPiece**（与 BPE 类似）构建 32K 子词词表。

---

### Slide 30 · 标签平滑（Label Smoothing）

![Slide 30：标签平滑](/assets/slides/lec05-llm-architecture/slide-30.jpg)

- 设 $y \in \mathbb{R}^n$ 为类别标签的独热编码（one-hot encoding）：

$$y_i = \begin{cases} 1 & \text{if belongs to class } i \\ 0 & \text{otherwise} \end{cases}$$

- **动机**：使用 Softmax 去逼近精确的 $0/1$ 硬标签非常困难（需要将正确类 logit 推向 $+\infty$，极易导致模型过度自信与过拟合）。
- **平滑后的软标签分布**（The smoothed version）：

$$y_i = \begin{cases} 1 - \epsilon & \text{if belongs to class } i \\ \epsilon / (n - 1) & \text{otherwise} \end{cases}$$

  - 工程实践中常用超参数：$\epsilon = 0.1$。

---

### Slide 31 · 批处理、硬件训练规模与学习率调度

![Slide 31：批处理 硬件训练规模与学习率调度](/assets/slides/lec05-llm-architecture/slide-31.jpg)

- **批处理与硬件**（Batch & Hardware，原幻灯片将 "still need shuffling" 与 "Hardware" 误连写为一行）：
  - 按近似句子长度分组打包成 Batch（group by approximate sentence length），减少无效填充（padding）算力浪费；
  - 批间仍需执行随机打乱（still need shuffling）；
  - **硬件规模**：2017 年论文使用单机 8 卡 GPU（8 块 NVIDIA P100）；
  - **base 模型**：训练 100k 步，耗时 **12 小时**；
  - **large 模型**：训练 300k 步，耗时 **3.5 天**。
- **Adam 优化器与学习率调度**（Noam Scheduler）：
  - 在预热阶段（warmup）线性增大学习率，随后按步数的逆平方根衰减：

$$\eta = \frac{1}{\sqrt{d}} \min\left(\frac{1}{\sqrt{t}},\; \frac{t}{\sqrt{t_0^3}}\right)$$

  其中 $d$ 为模型隐藏维度 $d_{\text{model}}$，$t$ 为当前训练步数，$t_0$ 为预热步数（warmup steps）。

---

### Slide 32 · Adam 优化器更新规则

![Slide 32：Adam 优化器更新规则](/assets/slides/lec05-llm-architecture/slide-32.jpg)

本页逐步列出 **ADAM** 优化器在时间步 $t \to t+1$ 的一阶矩、二阶矩与参数更新方程（右侧与顶部红色文字分别标注各公式的物理含义）：

1. **一阶矩（动量，momentum）与二阶矩（未中心化方差，variance）递推**（红色箭头指向 $\nabla\ell(x_t)$，标注为通过自动微分/反向传播获得的梯度 `Gradient (via autograd/backprop)`）：

$$m_{t+1} = \beta_1 m_t - (1 - \beta_1)\nabla\ell(x_t)$$

$$v_{t+1} = \beta_2 v_t + (1 - \beta_2)\left(\nabla\ell(x_t)\right)^2$$

   > **注**：原版幻灯片在一阶矩式中使用了减号；在标准 Adam 论文及下方减法更新规则 $x_{t+1} = x_t - \cdots \hat{m}_{t+1}$ 配套使用时，该项符号应为加号 $m_{t+1} = \beta_1 m_t + (1 - \beta_1)\nabla\ell(x_t)$。

2. **偏差校正（Bias Correction）**：

$$\hat{m}_{t+1} = \frac{m_{t+1}}{1 - \beta_1^{t+1}} \qquad \text{（momentum，动量）}$$

$$\hat{v}_{t+1} = \frac{v_{t+1}}{1 - \beta_2^{t+1}} \qquad \text{（variance，方差）}$$

3. **参数更新（Parameter update）**：

$$x_{t+1} = x_t - \frac{\eta}{\sqrt{\hat{v}_{t+1}} + \epsilon}\,\hat{m}_{t+1}$$

---

### Slide 33 · 其他主流优化器：AdamW 与 Muon

![Slide 33：其他主流优化器 AdamW 与 Muon](/assets/slides/lec05-llm-architecture/slide-33.jpg)

除经典 Adam 外，现代大语言模型训练中两类代表性优化器：

- **AdamW**（用于 LLaMA 等绝大多数主流 LLM）：
  - 结构与 Adam 类似，但在参数更新步骤引入**解耦权重衰减**（update with weight decay），直接对权重施加衰减而非混入 $L_2$ 梯度正则项。
- **Muon**（用于 DeepSeek 等前沿模型）：
  - 针对神经网络中的**二维权重矩阵**（2D weight matrix），采用快速正交化 **Newton-Schulz 迭代**（fast and orthogonal Newton-Schulz iterations）对动量矩阵进行近似正交化更新，提升大模型训练效率与收敛速度。

---

### Slide 34 · 模型平均（Model Average）与解码长度设置

![Slide 34：模型平均与解码长度设置](/assets/slides/lec05-llm-architecture/slide-34.jpg)

- **检查点平均**（Model Average）：
  - 对于 Transformer-base 模型，将训练末尾每隔 10 分钟保存的**最后 5 个检查点**（checkpoints）参数取算术平均，得到最终用于评测的单一模型（可有效降低方差并提升 BLEU 表现）。
- **解码最大长度限制**（decoding length）：
  - 设定为不超过 `源句长度 + 50`（within source length + 50）。
  - 关于自回归解码算法的更多内容将在后续课程 [Lecture 07（自回归生成与投机解码）](../lec07-decoding/) 中系统展开。

---

## 五、典型预训练大语言模型：T5、LLaMA 与 GPT-3

### Slide 35 · 本讲议程（四）：预训练大语言模型

![Slide 35：本讲议程 预训练大语言模型](/assets/slides/lec05-llm-architecture/slide-35.jpg)

本页红色箭头推进至最后一项核心议题：

- 编码器-解码器架构（Encoder-decoder Architecture）
- Transformer 模型（Transformer Model）
  - Embedding / Multihead Attention, Decoder Self-Attention / FFN and SwiGLU / Layernorm / RoPE
- Transformer 的训练技术与性能（Training Techniques and Performance of Transformer）
- $\Rightarrow$ **预训练大语言模型**（Pretrained LLMs）

---

### Slide 36 · T5：模型架构与参数规模

![Slide 36：T5 模型架构与参数规模](/assets/slides/lec05-llm-architecture/slide-36.jpg)

- **模型架构**（Model Architecture）：
  - 标准编码器-解码器 Transformer（Standard encoder-decoder Transformer）。
  - 右侧结构图展示编码器（绿色，输入 $x_1, x_2, x_3, x_4$，双向全连接注意力）经交叉注意力连接至解码器（粉色，单向因果注意力，自回归输出 $y_1, y_2, \cdot$）。
  - **解码方式**：束搜索（beam search），束宽 `Beam width = 4`，长度惩罚 `length penalty = 0.6`。
- **模型规模配置**（Model Size）：

| 模型规格 | 参数量 | 层数（blocks） | $d_{\text{model}}$ | $d_{kv}$ | $d_{\text{ff}}$ | 注意力头数 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **T5-base** | 220M（2.2 亿） | 12 | 768 | 64 | 3072 | 12 |
| **T5-3B** | 3B（30 亿） | 24 | 1024 | 128 | 16384 | 32 |
| **T5-11B** | 11B（110 亿） | 24 | 1024 | 128 | 65536 | 128 |

- 参考文献：Raffel, Colin, et al., *Exploring the limits of transfer learning with a unified text-to-text transformer*, The Journal of Machine Learning Research 21.1 (2020): 5485–5551.

---

### Slide 37 · T5 训练流程：预训练与多任务微调

![Slide 37：T5 训练流程 预训练与多任务微调](/assets/slides/lec05-llm-architecture/slide-37.jpg)

顶部两阶段流程图：`Pre-training`（预训练） $\longrightarrow$ `Multitask Finetuning`（多任务微调）。

- **预训练阶段**（Pretraining）：
  - 使用 **C4** 数据集：从 Common Crawl 网页语料经清洗过滤得到的英文文本库；
  - 规模约 **750 GB**，至今仍被广泛使用。
- **有监督微调阶段**（Supervised fine-tuning），涵盖四大类自然语言处理基准：
  - **语言理解 / 文本分类**：GLUE / SuperGLUE
  - **文本摘要**：CNN/Daily Mail 语料库
  - **问答任务**：SQuAD
  - **机器翻译**：WMT 英语译德语、法语、罗马尼亚语

---

### Slide 38 · T5 预训练目标：恢复随机损坏片段

![Slide 38：T5 预训练目标 恢复随机损坏片段](/assets/slides/lec05-llm-architecture/slide-38.jpg)

T5 预训练采用**完形填空式片段恢复**（Cloze-style QA / Span Corruption），结合标准的下一词元交叉熵损失（Standard next token cross entropy loss）：

- 随机损坏（遮蔽）输入文本中约 **15%** 的连续片段，并用唯一的哨兵词元（sentinel tokens，如 `<X>`、`<Y>`）替代。

**中部示例图解**：

- **原始文本（Original text）**：`Thank you` ~~`for inviting`~~ `me to your party` ~~`last`~~ `week.`
- **编码器输入（Inputs）**：`Thank you <X> me to your party <Y> week.`
- **解码器目标（Targets）**：`<X> for inviting <Y> last <Z>`（按顺序输出被遮蔽的片段，以哨兵符分隔并结束）

**底部预训练超参数**：

- 共预训练 **0.5M（50 万）步**，每批次包含 **128 条长度为 512 的序列**；
- 通过多序列拼接打包（packing multiple seqs），每批次包含约 **65k 词元**，总计训练词元量达 **34B（340 亿）tokens**。

---

### Slide 39 · T5 多任务指令微调（Multitask SFT）

![Slide 39：T5 多任务指令微调](/assets/slides/lec05-llm-architecture/slide-39.jpg)

T5 将所有下游 NLP 任务统一建模为**文本到文本**（Text-to-Text）格式，直接把自然语言任务指令前缀置于输入端。

**图示中传入同一 T5 模型的四个任务实例**：

| 颜色支路 | 输入文本（含任务指令前缀） | T5 输出文本 |
| :--- | :--- | :--- |
| 绿色（机器翻译） | `"translate English to German: That is good."` | `"Das ist gut."` |
| 粉色（语法可接受性 CoLA） | `"cola sentence: The course is jumping well."` | `"not acceptable"` |
| 黄色（语义相似度 STS-B） | `"stsb sentence1: The rhino grazed on the grass. sentence2: A rhino is grazing in a field."` | `"3.8"` |
| 蓝色（新闻摘要） | `"summarize: state authorities dispatched emergency crews tuesday to survey the damage after an onslaught of severe weather in mississippi..."` | `"six people hospitalized after a storm in attala county."` |

- **底部总结**：将任务指令以自然语言形式统一嵌入输入的格式，使模型具备向新任务迁移的能力；进一步扩大指令微调（instruction tuning）规模后，衍生出 **T0**、**Flan-T5** 等强泛化模型。

---

### Slide 40 · LLaMA：解码器架构与关键改进

![Slide 40：LLaMA 解码器架构与关键改进](/assets/slides/lec05-llm-architecture/slide-40.jpg)

- **模型架构**（Model Architecture）：
  - 基于 **Transformer 仅解码器**（decoder-only）架构，并集成多项关键改进：
  - **预归一化**（Pre-normalization，借鉴 `[GPT3]`）：在每个子层输入前而非输出后应用归一化（具体采用 RMSNorm），显著改善深层训练稳定性；
  - **SwiGLU 激活函数**（借鉴 `[PaLM]`）：即 Swish-Gated Linear Unit，替代传统 ReLU FFN；
  - **旋转位置嵌入**（Rotary Embeddings，借鉴 `[RoFormer]`）：用 RoPE 替代绝对位置嵌入。
- 参考文献：Touvron, Hugo, et al., *Llama: Open and efficient foundation language models*, arXiv preprint arXiv:2302.13971 (2023).

---

### Slide 41 · LLaMA：模型规模与超参数配置

![Slide 41：LLaMA 模型规模与超参数配置](/assets/slides/lec05-llm-architecture/slide-41.jpg)

LLaMA 系列四个参数档位的架构维度与预训练超参数配置如下表：

| 参数量（params） | 隐藏维度（dimension） | 注意力头数（$n$ heads） | 层数（$n$ layers） | 学习率（learning rate） | 批次大小（batch size） | 训练词元量（$n$ tokens） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **6.7B** | 4096 | 32 | 32 | $3.0 \times 10^{-4}$ | 4M | 1.0T |
| **13.0B** | 5120 | 40 | 40 | $3.0 \times 10^{-4}$ | 4M | 1.0T |
| **32.5B** | 6656 | 52 | 60 | $1.5 \times 10^{-4}$ | 4M | 1.4T |
| **65.2B** | 8192 | 64 | 80 | $1.5 \times 10^{-4}$ | 4M | 1.4T |

- 参考文献：Touvron, Hugo, et al., *Llama: Open and efficient foundation language models*, arXiv preprint arXiv:2302.13971 (2023).

---

### Slide 42 · LLaMA：训练策略与开源预训练语料配比

![Slide 42：LLaMA 训练策略与开源预训练语料配比](/assets/slides/lec05-llm-architecture/slide-42.jpg)

- **训练策略**（Training Strategy）：
  - 使用标准语言建模损失函数训练：计算所有词元的平均负对数似然，**不使用标签平滑**（without label smoothing）；
  - 引入**辅助损失**（Auxiliary loss，即 z-loss），促使 Softmax 归一化分母（的对数）趋近于 $0$，增强大规模训练数值稳定性。
- **预训练数据细节**（Pre-training Details）：
  - **仅使用公开可获取的开源数据**（Using only open-source data），各数据源采样比例、遍历轮次与磁盘体积如下：

| 数据集（Dataset） | 采样比例（Sampling prop.） | 训练轮次（Epochs） | 磁盘体积（Disk size） |
| :--- | :--- | :--- | :--- |
| **CommonCrawl** | 67.0% | 1.10 | 3.3 TB |
| **C4** | 15.0% | 1.06 | 783 GB |
| **Github** | 4.5% | 0.64 | 328 GB |
| **Wikipedia** | 4.5% | 2.45 | 83 GB |
| **Books** | 4.5% | 2.23 | 85 GB |
| **ArXiv** | 2.5% | 1.06 | 92 GB |
| **StackExchange** | 2.0% | 1.03 | 78 GB |

- 参考文献：Touvron, Hugo, et al., *Llama: Open and efficient foundation language models*, arXiv preprint arXiv:2302.13971 (2023).

---

### Slide 43 · GPT-3：模型架构与交替稀疏注意力

![Slide 43：GPT-3 模型架构与交替稀疏注意力](/assets/slides/lec05-llm-architecture/slide-43.jpg)

- **模型架构**（Model Architecture）：
  - 基于标准解码器 Transformer 架构；
  - 引入改进的参数初始化、**预归一化**（pre-normalization）以及**可逆分词**（reversible tokenization，即字节级 BPE）；
  - 在网络各层中**交替使用稠密注意力与局部带状稀疏注意力**（Alternating dense and locally banded sparse attention patterns）。

下方重现与 Slide 25 相同的稀疏注意力结构对比图：(a) 标准稠密 Transformer、(b) 步长稀疏 Sparse Transformer (strided)、(c) 固定块稀疏 Sparse Transformer (fixed)。

- 参考文献：Brown, Tom, et al., *Language models are few-shot learners*, Advances in Neural Information Processing Systems 33 (2020): 1877–1901.

---

### Slide 44 · GPT-3：模型规模与超参数配置

![Slide 44：GPT-3 模型规模与超参数配置](/assets/slides/lec05-llm-architecture/slide-44.jpg)

GPT-3 家族从 1.25 亿到 1750 亿参数的 8 档完整配置表：

| 模型名称（Model Name） | 参数量（$n_{\text{params}}$） | 层数（$n_{\text{layers}}$） | 隐藏维度（$d_{\text{model}}$） | 头数（$n_{\text{heads}}$） | 单头维度（$d_{\text{head}}$） | 批次大小（Batch Size） | 学习率（Learning Rate） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GPT-3 Small** | 125M | 12 | 768 | 12 | 64 | 0.5M | $6.0 \times 10^{-4}$ |
| **GPT-3 Medium** | 350M | 24 | 1024 | 16 | 64 | 0.5M | $3.0 \times 10^{-4}$ |
| **GPT-3 Large** | 760M | 24 | 1536 | 16 | 96 | 0.5M | $2.5 \times 10^{-4}$ |
| **GPT-3 XL** | 1.3B | 24 | 2048 | 24 | 128 | 1M | $2.0 \times 10^{-4}$ |
| **GPT-3 2.7B** | 2.7B | 32 | 2560 | 32 | 80 | 1M | $1.6 \times 10^{-4}$ |
| **GPT-3 6.7B** | 6.7B | 32 | 4096 | 32 | 128 | 2M | $1.2 \times 10^{-4}$ |
| **GPT-3 13B** | 13.0B | 40 | 5140 | 40 | 128 | 2M | $1.0 \times 10^{-4}$ |
| **GPT-3 175B or "GPT-3"** | 175.0B | 96 | 12288 | 96 | 128 | 3.2M | $0.6 \times 10^{-4}$ |

> **注**：表中 `GPT-3 13B` 的 $d_{\text{model}} = 5140$ 为 Brown et al. (2020) 原始论文表格记录数值（实际 $40 \times 128 = 5120$）。

- 参考文献：Brown, Tom, et al., *Language models are few-shot learners*, Advances in Neural Information Processing Systems 33 (2020): 1877–1901.

---

### Slide 45 · GPT-3：无监督预训练策略与数据集构成

![Slide 45：GPT-3 无监督预训练策略与数据集构成](/assets/slides/lec05-llm-architecture/slide-45.jpg)

- **训练策略**（Training Strategy）：无监督自回归预训练（Unsupervised Pre-training）。
- **训练数据构成**（Training Details，总训练量为 300B tokens）：

| 数据集（Dataset） | 词元总量（Quantity, tokens） | 训练混合权重（Weight in training mix） | 训练 300B tokens 经历的轮次（Epochs elapsed） |
| :--- | :--- | :--- | :--- |
| **Common Crawl (filtered)** | 410 billion | 60% | 0.44 |
| **WebText2** | 19 billion | 22% | 2.9 |
| **Books1** | 12 billion | 8% | 1.9 |
| **Books2** | 55 billion | 8% | 0.43 |
| **Wikipedia** | 3 billion | 3% | 3.4 |

高质量语料（如 WebText2、Wikipedia、Books1）被显著上采样（经历多轮遍历），而体量庞大但噪声较高的 Common Crawl 仅遍历了不足半轮（0.44 epoch）。

- 参考文献：Brown, Tom, et al., *Language models are few-shot learners*, Advances in Neural Information Processing Systems 33 (2020): 1877–1901.

---

### Slide 46 · 预训练算力消耗对比（BERT、T5 与 GPT-3）

![Slide 46：预训练算力消耗对比](/assets/slides/lec05-llm-architecture/slide-46.jpg)

本页柱状图（*Total Compute Used During Training*）以**对数纵轴**对比三代典型预训练模型家族的总训练算力消耗：

- **纵轴**：训练总算力，单位为 **Petaflop/s-days**（$1\text{ PF-day} \approx 8.64 \times 10^{19}$ 次浮点运算），对数刻度从 $1$ 跨越至 $10000$。
- **三组模型对比**（从左至右）：
  - **绿色组（Encoder-only）**：`BERT-Base`（约 2）$\to$ `BERT-Large`（约 6）$\to$ `RoBERTa-Base`（约 18）$\to$ `RoBERTa-Large`（约 50）。
  - **紫色组（Encoder-Decoder）**：`T5-Small`（约 2）$\to$ `T5-Base`（约 8）$\to$ `T5-Large`（约 28）$\to$ `T5-3B`（约 100）$\to$ `T5-11B`（约 380）。
  - **蓝色组（Decoder-only）**：`GPT-3 Small`（约 2.7）$\to$ `GPT-3 Medium`（约 7.5）$\to$ `GPT-3 Large`（约 16）$\to$ `GPT-3 XL`（约 28）$\to$ `GPT-3 2.7B`（约 55）$\to$ `GPT-3 6.7B`（约 140）$\to$ `GPT-3 13B`（约 270）$\to$ **`GPT-3 175B`（超过 3600 PF-days）**，较此前最大的 T5-11B 高出近一个数量级。
- 参考文献：Brown, Tom, et al., *Language models are few-shot learners*, Advances in Neural Information Processing Systems 33 (2020): 1877–1901.

---

## 六、课程总结、代码精读与下节预习

### Slide 47 · 本讲总结（一）：Transformer 与 LLM 核心架构组件

![Slide 47：本讲总结 核心架构组件](/assets/slides/lec05-llm-architecture/slide-47.jpg)

Transformer 与现代大语言模型架构的六大核心组件（Key components in Transformer and LLM Architecture）：

- **位置嵌入**（Positional Embedding）：用于区分处于不同序列位置的词元。
- **多头注意力**（Multihead attention）：在多个子空间并行捕获不同粒度的语义与对齐依赖（并延伸出 GQA、MLA 等高效变体）。
- **残差连接**（Residual connection）：构建跨层梯度高速通道，支撑深层堆叠。
- **层归一化**（layer norm）：稳定各层激活分布（现代 LLM 普遍采用 Pre-norm）。
- **前馈网络与 SwiGLU**（FFN and SwishGLU）：提供逐位置非线性特征变换。
- **旋转位置嵌入**（RoPE）：以分块正交旋转将相对位置信息直接注入 Query/Key 内积。

---

### Slide 48 · 本讲总结（二）：训练技术、预训练与指令微调

![Slide 48：本讲总结 训练技术与预训练](/assets/slides/lec05-llm-architecture/slide-48.jpg)

- **训练技术**（Training Technique）：
  - Dropout 正则化
  - 标签平滑（Label smoothing）
  - 优化算法（optimization alg，如 Adam、AdamW、Muon）
- **预训练范式**（Pretraining）：
  - 基于掩码哨兵符的随机片段恢复（Mask-labeled recovery of random spans，如 T5）+ 下一词元自回归预测（next token prediction，如 GPT-3、LLaMA）。
- **基于指令模板的多任务有监督微调**（Multitask supervised fine-tuning with instruction templates）：
  - 代表工作：T5、InstructGPT（幻灯片原文拼作 `InsturctGPT`）。

---

### Slide 49 · 代码精读：The Annotated Transformer

![Slide 49：代码精读 The Annotated Transformer](/assets/slides/lec05-llm-architecture/slide-49.jpg)

**代码走查**（Code Go-through）：哈佛大学 NLP 组维护的经典逐行注释版 PyTorch Transformer 实现：

- <https://nlp.seas.harvard.edu/annotated-transformer/>

（对应本周 Recitation 3 的逐模块源码拆解与实现对照。）

---

### Slide 50 · 课堂测验（Quiz）

![Slide 50：课堂测验](/assets/slides/lec05-llm-architecture/slide-50.jpg)

**Quiz（课堂测验）**：本页为本讲结束后的随堂测验提示页，用于检验对 Transformer 注意力维度与缩放因子、GQA/MLA 显存压缩、RoPE 相对位置性质及预训练范式的理解。

---

### Slide 51 · 下节课前预习文献

![Slide 51：下节课前预习文献](/assets/slides/lec05-llm-architecture/slide-51.jpg)

下一讲 [Lecture 06（分词与词嵌入）](../lec06-tokenization/) 课前必读论文：

- Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units*, 2016.（字节对编码 BPE 经典论文）
- Kudo and Richardson, *SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing*, 2018.（语言无关端到端分词器 SentencePiece）
