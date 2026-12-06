## 一、课程导览与稀疏模型动机

### Slide 01 · 面向 MoE 模型的系统设计

![Slide 01：面向 MoE 模型的系统设计](/assets/slides/lec14-moe/slide-01.jpg)

**面向 MoE 模型的系统设计**（System for MOE Models）

- 主讲人：Lei Li（李磊）
- 所属机构：卡内基梅隆大学计算机科学学院（Carnegie Mellon University, School of Computer Science）语言技术研究所（Language Technologies Institute, LTI）
- 课程标识：LLM Systems（大语言模型系统，CMU 11-868）

---

### Slide 02 · 本讲大纲

![Slide 02：本讲大纲](/assets/slides/lec14-moe/slide-02.jpg)

本讲围绕以下三个核心部分展开：

- **Transformer 混合专家模型**（Transformer Mixture-of-Expert Model）
  - Switch Transformer 架构（Switch Transformer architecture）
  - 共享专家与路由专家（Shared-routed Experts）
- **MoE 的训练与推理**（Training and inference for MoE）
  - 专家并行（Expert parallelism，以 GShard 为代表）
- **DeepSeek MoE（V3 模型）**
  - 代码走读（code walkthrough）

---

### Slide 03 · 动机：稠密模型的扩展瓶颈

![Slide 03：动机 稠密模型的扩展瓶颈](/assets/slides/lec14-moe/slide-03.jpg)

- **背景**：算力（Compute）是训练超大规模模型面临的首要挑战。

页面中部表格列出了代表性稠密大语言模型的参数规模、硬件集群配置与训练耗时：

| 模型（Model） | 模型规模（Model Size） | 硬件配置（Hardware） | 训练天数（Days to Train） |
| :--- | :--- | :--- | :--- |
| Megatron-LM GPT-2 | 8.3B | 512 块 V100 GPU | 9.2 天 |
| OPT | 175B | 992 块 A100 GPU | 56 天 |
| MT-NLG | 530B | 2200 块 A100 GPU | 60 天 |
| PaLM | 540B | 6144 块 TPU v4 | 57 天 |

- **核心结论**：**稀疏模型**（Sparse model，例如 MoE）是一条极具前景的技术路径——它能够在不增加训练计算开销的前提下，有效提升模型质量。

---

### Slide 04 · 为何需要稀疏模型

![Slide 04：为何需要稀疏模型](/assets/slides/lec14-moe/slide-04.jpg)

- 稠密模型（Dense model）难以持续扩大规模，而稀疏模型（Sparse model）可以扩展到更大的参数量级。
- **混合专家模型**（Mixture-of-Expert, MoE）是一种典型的稀疏模型架构：
  - 相较于稠密模型，其**预训练速度显著更快**；
  - 在**总参数量相同**的条件下，MoE 的**推理速度也更快**（因为每个输入 token 仅激活一小部分专家参数）。

---

## 二、Transformer 混合专家模型（MoE）架构

### Slide 05 · Transformer 混合专家模型

![Slide 05：Transformer 混合专家模型](/assets/slides/lec14-moe/slide-05.jpg)

- **架构改造方式**：将标准 Transformer 层中的前馈网络（FFN）替换为两部分：
  - **多个小型专家**（multiple small experts），每个专家本身是一个独立的神经网络（例如小型 FFN）；
  - **一个门控网络**（gating network），根据当前输入的 token 动态选择需要激活哪个（或哪些）专家。
- **概念辨析**：切勿将神经网络中的 Transformer MoE 与传统机器学习中的**混合专家学习**（Mixture-of-Expert learning）相混淆——后者是一种学习多个独立预测器模型加权平均值的集成学习算法。
- **右侧结构图说明**：展示了一个标准 Transformer 块的数据流（自下而上依次经过 `Multi-Head Attention` $\rightarrow$ 残差连接与 `Add & Norm` $\rightarrow$ `Feed Forward` $\rightarrow$ 残差连接与 `Add & Norm`）。一条红色虚线箭头从左侧文字直接指向粉色的 `Feed Forward` 模块，明确标示 MoE 改造替换的正是这一前馈网络子层。

---

### Slide 06 · Transformer MoE：Switch Transformer

![Slide 06：Switch Transformer 架构](/assets/slides/lec14-moe/slide-06.jpg)

**核心思想**：每个输入 token 仅通过**一个**被选中的 FFN 专家（one token is only passed through one selected FFN）。

- **架构图数据流解析**（以输入 token `"red"` 为例）：
  1. 输入词元 `"red"` 进入 `Multihead Attention`（含残差连接），输出隐藏状态向量 $h$；
  2. $h$ 一方面沿最左侧旁路送往顶部的残差相加节点 $\oplus$，另一方面送入 `Router`（路由器）；
  3. 路由器计算各专家的路由概率分布（图中以蓝色柱状图表示），选出概率最高的专家（图中指向 `Expert 3`）；
  4. $h$ 被送入 `Expert 3` 计算专家输出，同时将路由器给出的对应专家概率权重引入乘法节点 $\otimes$ 与专家输出相乘；
  5. 加权后的专家输出在顶部节点 $\oplus$ 与来自 $h$ 的残差路径相加，形成本层最终输出。
- **右侧公式标注**：
  - 每个专家是一个小型前馈网络（红色虚线指向 `Expert 1` 至 `Expert N`）：
    $$\mathrm{FFN}(x) = \max(0, x \cdot W_1 + b_1) \cdot W_2 + b_2$$
  - 路由器依据概率分布选取一个专家（红色虚线指向 `Router`）：
    $$\mathrm{Softmax}(h_t \cdot W)$$
- **底部文献引用**：Fedus et al. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. JMLR 2022.

---

### Slide 07 · Switch Transformer 的 Top-k 门控机制

![Slide 07：Switch Transformer Top-k 门控机制](/assets/slides/lec14-moe/slide-07.jpg)

- **门控网络**（Gating network, $G$）负责学习将输入的特定部分路由发送至哪些专家（$E$）：

$$E_i = \mathrm{FFN}(h)$$

$$G(x) = \mathrm{Softmax}(h_t \cdot W)$$

$$y = \sum_{i=1}^{n} G(x)_i E_i(h)$$

- **Top-k 门控**（Top-k gating）：仅保留打分最高的前 $k$ 个专家，将其余专家的打分置为 $-\infty$（经 Softmax 后权重归零，从而避免对其执行计算）：

$$\mathrm{TopK}(v, k)_i = \begin{cases} v_i & \text{if } v_i \text{ is in the top } k \\ -\infty & \text{otherwise} \end{cases}$$

$$G(x) = \mathrm{Softmax}(\mathrm{TopK}(h_t \cdot W, k))$$

（注：原幻灯片底部左侧写为 `Softmax(TopK(h_t · W), k)`，与右侧论文原始公式截图中的 `KeepTopK(v, k)_i` 定义一致，语义均为先对路由器 logits $h_t \cdot W$ 取前 $k$ 项再做 Softmax 归一化。）

- **右侧图示说明**：复用 Switch Transformer 的单层结构图（输入 `"red"` 经 `Multihead Attention` $\rightarrow$ `Router` $\rightarrow$ `Expert 3` $\rightarrow$ $\otimes$ $\rightarrow$ $\oplus$），上方叠加展示了原论文中 `KeepTopK(v, k)_i` 的分段定义公式。
- **底部文献引用**：Fedus et al. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. JMLR 2022.

---

### Slide 08 · 不同网络层激活的专家各不相同

![Slide 08：不同网络层激活的专家各不相同](/assets/slides/lec14-moe/slide-08.jpg)

本页通过包含两个连续 token（`"red"` 与 `"fox"`）和两层 MoE Transformer 块的结构图，直观展示了**逐层、逐 token 的动态条件路由**行为：

- **第 1 层（底层）**：
  - token `"red"` 经过 `Attention` 后，路由激活了粉底高亮的 **`Expert 1`**；
  - token `"fox"` 经过 `Attention` 后，路由激活了粉底高亮的 **`Expert N`**；
  - 第 1 层 `"red"` 的输出不仅送往自身位置在第 2 层的 `Attention`，同时通过一条跨列向右的因果注意力连线提供给 `"fox"` 在第 2 层的 `Attention` 计算。
- **第 2 层（顶层）**：
  - 同一位置的 `"red"` 经过第 2 层 `Attention` 后，转而激活 **`Expert 3`**；
  - 同一位置的 `"fox"` 经过第 2 层 `Attention` 后，转而激活 **`Expert 2`**；
  - 两路输出继续沿残差与自回归注意力路径向更高层传递。

这表明 MoE 中专家的选择并非按样本或按词表静态绑定，而是每一层的每个 token 依据当前上下文隐状态独立决策。

---

### Slide 09 · 共享专家与路由专家

![Slide 09：共享专家与路由专家](/assets/slides/lec14-moe/slide-09.jpg)

- **左侧架构图解析**：在标准路由专家结构的基础上，从 `Multihead Attention` 输出的隐状态 $h$ 引出两条并行路径：
  - **左侧固定路径**（标注 `always pass through one fixed expert FFN`）：所有 token 始终无条件通过一个固定的**共享专家前馈网络**（紫色框 `Expert FFN (shared)`）；
  - **右侧路由路径**：$h$ 进入粉色框 `Router`，通过公式 $\mathrm{Softmax}(\mathrm{TopK}(h_t \cdot W))$ 选中路由专家（图中高亮指向 `Expert 3`），经路由权重相乘节点 $\otimes$ 加权；
  - 两条路径的输出在顶部节点 $\oplus$ 相加汇合后输出。
- **右侧核心分工说明**：
  - **共享专家**（Shared expert）：负责计算所有 token 通用的**共性知识**（calculating common knowledge）；
  - **路由专家**（Routed experts）：负责计算与特定 token 相关的**专属知识**（token-specific knowledge）；
  - **技术演进**：这一设计最早源自 **DeepSpeed-MoE**（原论文称 Residual-MoE），随后被 **DeepSeek-MoE** 进一步采纳并发展壮大。
- **底部文献引用**：Rajbhandari et al. (2022). *DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale*.

---

### Slide 10 · MoE 模型的参数量计算

![Slide 10：MoE 模型的参数量计算](/assets/slides/lec14-moe/slide-10.jpg)

- **问题**：Mixtral 8x7B 模型总共有多少参数？
- **常见误区**：$8 \times 7\text{B} = 56\text{B}$ 吗？
- **正确答案**：**47B**！
  - **原因**：在 Transformer MoE 架构中，**仅有 FFN 层被复制为多个专家**，而其余所有组件的参数（如注意力层 Attention、词嵌入层 Embedding、归一化层与输出头等）在所有专家之间都是**共享**的，因此总参数量并非 $8 \times 7\text{B}$，而是约为 $47\text{B}$。

---

### Slide 11 · MoE 在小数据集上的过拟合风险

![Slide 11：MoE 在小数据集上的过拟合风险](/assets/slides/lec14-moe/slide-11.jpg)

由于 MoE 模型的总参数容量远高于同等计算量的稠密模型，在数据量较小的下游任务微调时极易发生过拟合。页面展示了来自 **ST-MoE** 论文的两组训练/验证评估曲线对比（横轴为训练步数 `Step`，纵轴为任务评测指标 `Metric`；包含四条曲线：`Sparse train_eval` 蓝线、`Sparse validation_eval` 橙线、`Dense train_eval` 绿线、`Dense validation_eval` 红线）：

- **左图：`SuperGLUE CB Task`（小规模任务）**
  - 稀疏模型的训练集指标（蓝线）上升极快并迅速饱和至接近 100；
  - 然而稀疏模型的验证集指标（橙线）停滞在约 90–91，明显低于稠密模型的验证集指标（红线，峰值达到约 95.5、稳定在 94 附近），暴露出显著的**过拟合现象**。
- **右图：`SuperGLUE ReCoRD Task`（较大规模任务）**
  - 当任务数据规模足够大时，稀疏模型不仅训练收敛更快，其验证集指标（橙线，约 89）也持续领先于稠密模型的验证集指标（红线，约 86.5）。
- **底部图注译文**：“在左侧的小规模任务中，可以看到明显的过拟合，稀疏模型在验证集上的表现明显更差；而在右侧较大规模的任务中，MoE 表现良好。该图出自 ST-MoE 论文。”

---

### Slide 12 · 专家网络究竟学到了什么？

![Slide 12：专家网络究竟学到了什么](/assets/slides/lec14-moe/slide-12.jpg)

- **左侧核心结论**：
  - **编码器（Encoder）专家**倾向于在特定词元分组（token groups）或浅层概念上形成专业化分工（例如标点符号、专有名词等）；
  - **解码器（Decoder）专家**表现出的专业化程度相对较弱；
  - 在**多语言**（multilingual）配置下，由于按 token 粒度的路由机制以及负载均衡约束的存在，专家并不会分化为“某种语言对应某个专属专家”。
- **右侧表格解析**（出自 ST-MoE 论文，展示不同专家所接收的典型路由 token 分组）：

| 专家特化类别（Expert specialization） | 专家所在层（Expert position） | 典型路由词元（Routed tokens） |
| :--- | :--- | :--- |
| **哨兵词元**（Sentinel tokens） | Layer 1 / Layer 4 / Layer 6 | `been <extra_id_4><extra_id_7>floral to <extra_id_10><extra_id_12>...` 等掩码占位符 |
| **标点符号**（Punctuation） | Layer 2 / Layer 6 | `.`、`,`、`:`、`;`、`&`、`?`、`-`、`)` 等各类标点 |
| **连词与冠词**（Conjunctions and articles） | Layer 3 / Layer 6 | `The`、`the`、`a`、`and`、`or`、`if`、`does`、`been`、`is`、`not` 等功能词 |
| **动词**（Verbs） | Layer 1 | `died`、`falling`、`identified`、`fell`、`closed`、`left`、`posted`、`lost`、`felt`、`said`、`read`、`struggling`、`signed`、`designed`、`disagree`、`submitted`、`develop` 等 |
| **视觉描述**（Visual descriptions：颜色与空间位置） | Layer 0 | `her`、`over`、`dark`、`upper`、`outer`、`center`、`blue`、`inner`、`yellow`、`bright`、`open` 等 |
| **专有名词**（Proper names） | Layer 1 | `A`、`Mart`、`Gr`、`Kent`、`Med`、`Cor`、`Tri`、`Ca`、`Lorraine`、`Colin`、`Ken`、`Sam`、`Angel`、`Ga`、`GT`、`Ko` 等人名与地名片段 |
| **计数与数字**（Counting and numbers：书面与阿拉伯数字） | Layer 1 | `after`、`37`、`19`、`6`、`27`、`I`、`Seven`、`25`、`4`、`54`、`two`、`Some`、`2012`、`few`、`lower`、`each` 等 |

- **表格底注译文**：“表格出自 ST-MoE 论文，展示了哪些词元分组被路由发送到了哪个专家。”

---

### Slide 13 · 专家路由的几何解释

![Slide 13：专家路由的几何解释](/assets/slides/lec14-moe/slide-13.jpg)

- **页面正文**：以包含 3 个路由专家的 `KeepTop1` 路由为例——其本质是在各专家质心（expert centroids）之间寻找**线性决策边界**（finding linear boundaries among expert centroids）。
- **几何直观说明**（该页下方留白用于课堂板书推演）：路由器为每个专家 $i \in \{1, 2, 3\}$ 维护一个权重向量 $w_i$（对应路由矩阵 $W$ 的第 $i$ 列，可视为专家 $i$ 的“质心”方向）。对于输入隐状态 $h_t$，Top-1 路由选择使内积 $h_t \cdot w_i$ 最大的专家：
  - 专家 $i$ 与专家 $j$ 之间的分界面由线性超平面 $(w_i - w_j)^\top h_t = 0$ 确定；
  - 三个专家的路由区域将隐藏表示空间划分为三个相邻的凸锥区域（类似 Voronoi 划分），落在哪一侧线性边界内，token 就会被分配给对应的专家处理。

---

## 三、MoE 的分布式训练与推理系统

### Slide 14 · 本讲大纲：进入 MoE 训练与推理

![Slide 14：本讲大纲 MoE 训练与推理](/assets/slides/lec14-moe/slide-14.jpg)

红色箭头移至第二部分，开启系统层面的并行与优化讨论：

- Transformer 混合专家模型（Transformer Mixture-of-Expert Model）
  - Switch Transformer 架构
  - 共享专家与路由专家
- $\Rightarrow$ **MoE 的训练与推理**（Training and inference for MoE）
  - **专家并行**（Expert parallelism，GShard）
- DeepSeek MoE（V3 模型）
  - 代码走读

---

### Slide 15 · MoE 训练：专家并行（GShard）

![Slide 15：MoE 训练 专家并行 GShard](/assets/slides/lec14-moe/slide-15.jpg)

- **左侧核心要点**：
  - 完整的 MoE 模型参数规模过大，**无法放入单块 GPU 显存**；
  - **专家切分**：在每个工作设备（worker device）上仅存放一个（或一部分）专家；
  - **其余组件复制**：在所有设备上复制（replicate）除专家以外的所有网络组件（如 Embedding、Multi-Head Attention、LayerNorm、Gating 以及稠密层 FFN）；
  - **通信需求**：需要高速的 **All-to-All** 集合通信来完成跨设备的 token 分发与结果回收。
- **右侧 GShard 架构图解析**：
  - 横向展开为 `Device 1` 到 `Device E`（共 $E$ 个设备），各自接收数据并行的输入分片 `Input embeddings + Positional embeddings (shard 1 ... shard E)`；
  - 纵向展示 $(N/2)\times$ 个成对堆叠的编码器块：下半部分是红色框标出的 **Model-parallel MoE** 层，每个设备完成本地 `Multi-Head Attention` 与 `Gating` 后，通过 **`All-to-All Dispatch`** 将 token 路由到目标专家所在设备执行 `FFN_1 ... FFN_E`，再通过 **`All-to-All Combine`** 将专家输出传回原设备；上半部分是常规稠密 `Multi-Head Attention` 与 `Feed Forward FFN`（各设备独立执行，无需跨设备专家通信）；
  - 顶部输出各自对应的 `Encoder output (shard 1 ... shard E)`。
- **底部文献引用**：Lepikhin et al. *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding*. ICLR 2021.

---

### Slide 16 · 专家并行的四步执行流程

![Slide 16：专家并行的四步执行流程](/assets/slides/lec14-moe/slide-16.jpg)

本页以 4 块 GPU（`GPU1`、`GPU2`、`GPU3`、`GPU4`）为例，拆解单层 MoE 在专家并行下的完整前向计算与通信步骤：

- **底层复制区域**（`Replicate across device`）：每块 GPU 均持有完整的 `Embedding` 与 `Attention` 参数副本，独立处理分配给本卡的局部批次数据。
- **四步执行流程**（图中以圆圈数字 ① 至 ④ 标注）：
  1. **步骤 ①：路由决策（`Router`）**：各 GPU 上的路由器独立计算本卡所持有 token 的专家分配目标；
  2. **步骤 ②：全对全分发（`all-to-all dispatch`）**：通过跨 GPU 的全互联箭头执行一次 All-to-All 通信，将需要由某专家处理的 token 从源 GPU 发送至持有该专家的目标 GPU；
  3. **步骤 ③：专家并行计算（`Split across device`）**：各 GPU 仅存放切分后的本地专家（`GPU1` 持有 `Expert 1 FFN`，`GPU2` 持有 `Expert 2 FFN`，`GPU3` 持有 `Expert 3 FFN`，`GPU4` 持有 `Expert 4 FFN`），并行对汇聚到本卡的所有 token 执行 FFN 计算；
  4. **步骤 ④：全对全回传（`all-to-all original dev`）**：再次执行一次 All-to-All 通信，将计算完毕的专家输出送回每个 token 原本所属的源设备，随后继续进入下一层的计算（顶部虚线箭头）。

---

### Slide 17 · MoE 中的 Token 计算路径

![Slide 17：MoE 中的 Token 计算路径](/assets/slides/lec14-moe/slide-17.jpg)

本页以两块 GPU（`GPU1` 与 `GPU2`）、两层 Transformer 及两个输入批次为例，演示**为什么经过专家计算后必须将 token 送回原设备**：

- **数据与状态布局**：
  - `GPU1` 负责处理 `batch1: red fox sits`，显存中维护着该批次对应的 `layer 1 KV-caches` 与 `layer 2 KV-caches`，同时存放第 1 层和第 2 层的 `Expert 1 FFN`；
  - `GPU2` 负责处理 `batch2: the weather is`，显存中维护着该批次对应的 `layer 1 KV-caches` 与 `layer 2 KV-caches`，同时存放第 1 层和第 2 层的 `Expert 2 FFN`。
- **跨层计算路径**：
  1. 在第 1 层，`GPU1` 和 `GPU2` 各自完成 `Embedding`、`Attention`（读写本地 `layer 1 KV-caches`）与 `Router`；
  2. 交叉箭头表示 All-to-All 分发：`GPU1` 中路由给 Expert 2 的 token 被发往 `GPU2` 的 `Expert 2 FFN`，`GPU2` 中路由给 Expert 1 的 token 被发往 `GPU1` 的 `Expert 1 FFN`；
  3. 专家计算完成后，上方交叉箭头通过第二次 All-to-All 将结果**送回各自原始 GPU**——因为第 2 层的 `Attention` 需要访问同一序列的 `layer 2 KV-caches`（并保持同一句子的所有 token 位于同一设备上以便执行自注意力计算）；
  4. 回到原设备后，两块 GPU 继续各自执行第 2 层的 `Attention`、`Router` 及对应的专家计算。

---

### Slide 18 · GShard 的交错专家设计

![Slide 18：GShard 的交错专家设计](/assets/slides/lec14-moe/slide-18.jpg)

- **核心策略**：**每隔一层使用一次 MoE 层**（For every other layer, use MoE），即稠密 FFN 层与稀疏 MoE 层交替排列（这与 Slide 15 的 GShard 架构图中每个循环单元包含 1 个 MoE 层 + 1 个稠密 FFN 层的 `(N/2)x` 结构完全对应）。
- **工程考量**：交错放置 MoE 层可以将整网的 All-to-All 通信次数减半，在模型容量收益与分布式通信开销之间取得更优平衡。

---

### Slide 19 · MoE 训练中的负载均衡

![Slide 19：MoE 训练中的负载均衡](/assets/slides/lec14-moe/slide-19.jpg)

- **专家级均衡损失**（Expert-Level Balance Loss）：用于防止**路由坍缩**（routing collapse，即路由器过度偏好少数几个专家，导致其余大量专家得不到训练、同时造成硬件负载严重倾斜）：

$$L_{\mathrm{ExpBal}} = \alpha_1 M \sum_{i=1}^{\#\mathrm{experts}} f_i P_i$$

其中各符号定义如下：

- $M$：专家总数（num of experts）；
- $\alpha_1$：负载均衡辅助损失的权重系数；
- $f_i$：实际分配给专家 $i$ 的 token 占比：
  $$f_i = \frac{\#\mathrm{tokens\ to\ expert\ } i}{\#\mathrm{tokens}}$$
- $P_i$：所有 token 路由到专家 $i$ 的平均路由概率权重：
  $$P_i = \frac{1}{\#\mathrm{tokens}} \sum_{t=1}^{\#\mathrm{tokens}} s_{i,t}$$
  其中箭头标注的 $s_{i,t}$ 表示第 $t$ 个 token 分配给专家 $i$ 的**路由权重**（routing weight）。

由于 $f_i$ 来自离散的 argmax / Top-k 选择而不可微，但 $P_i$ 对路由器参数可微，将二者相乘求和可以在 $\sum_i f_i = 1$、$\sum_i P_i = 1$ 的条件下于均匀分布 $f_i = P_i = 1/M$ 处取得最小值，从而通过梯度引导路由分布趋向均衡。

---

### Slide 20 · MoE 推理的性能瓶颈

![Slide 20：MoE 推理的性能瓶颈](/assets/slides/lec14-moe/slide-20.jpg)

（注：原幻灯片右下角页码为 21。）

- **MoE 推理性能取决于三个关键因素**：
  - **整体模型规模**（overall model size）；
  - **激活的专家数量**（how many activated experts）；
  - **整体显存带宽**（overall memory bandwidth）。
- **默认实现方式**：
  - 将所有专家的权重常驻保存在 GPU 显存中（需要极大的显存容量）。

---

### Slide 21 · 优化 MoE 推理的系统目标

![Slide 21：优化 MoE 推理的系统目标](/assets/slides/lec14-moe/slide-21.jpg)

（注：原幻灯片右下角页码为 22。）

- **系统设计目标**：最小化单个设备上的**关键数据路径**（critical data path），最大化可实现的**聚合显存带宽**（achievable aggregate memory bandwidth）。
- **数据路径分组路由**：将具有相同关键数据路径（即路由至同一组专家）的所有 token 分组并路由到一起，以减少单个设备上的重复权重访存，实现最大聚合带宽。
- **并行协同的通信调度**：结合模型的并行策略协调优化通信调度（Optimize communication scheduling with parallelism coordination）。
- **算子内核优化**：优化 Transformer 与 MoE 相关的底层 GPU Kernel，提升单设备执行性能。

---

### Slide 22 · 专家并行与张量并行的混合协同

![Slide 22：专家并行与张量并行的混合协同](/assets/slides/lec14-moe/slide-22.jpg)

（注：原幻灯片右下角页码为 23。）

- **右侧核心并行策略**：
  - **专家并行 / 专家切分**（Expert Parallelism / Expert slicing）：将分配给同一专家的所有输入 token 归入同一条关键数据路径，并利用专家并行将具有不同关键路径的 token 分组分布到不同设备上并行处理；
  - **张量并行 / 张量切分**（Tensor Parallelism / Tensor slicing）：将非专家参数（例如 Attention 层）切分到多个设备上（通常限定在单机节点内部进行以利用高带宽 NVLink）；
  - **进一步结合数据并行**（Further with Data parallelism）。
- **左侧架构图解析**（`Figure 7`：DeepSpeed-MoE 针对模型不同部分采用多维混合并行的设计示例）：
  - **配置参数**：`Total GPUs = 16, Total Experts = 8`；`expert-slicing degree = 2, expert-parallel degree = 8`；`tensor-slicing degree = 4, data-parallel degree = 4`。
  - **专家参数部分（`Expert Parameters (e.g. MLP)`）**：
    - 8 个专家沿专家并行维度分布在 8 组设备上，组间通过 **`Alltoall`** 通信交换 token；
    - 每个专家内部再沿专家切分维度（`Expert-slicing`，切分度为 2）拆分为 `Expert-Slice 0` 与 `Expert-Slice 1`（例如 `GPU 0` 与 `GPU 8` 共同持有第 0 个专家，`GPU 7` 与 `GPU 15` 共同持有第 7 个专家），切片之间执行 `All-reduce` 与 `Allgather`（如 `GPU0 <-> GPU8`、`GPU7 <-> GPU15`）。
  - **非专家参数部分（`Non-expert Parameters (e.g. Attention)`）**：
    - 16 块 GPU 分为 4 个数据并行副本组（`Data-parallelism (no communication)`，推理时副本间无需通信）；
    - 每个副本组内包含 4 块 GPU（如 `GPU 0..3` 至 `GPU 12..15`），对 Attention 参数执行 4 路 `Tensor-slicing`（`Slice 0..3`），组内通过 `All-reduce` 同步结果。
- **底部文献引用**：Rajbhandari et al. (2022). *DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale*.

---

### Slide 23 · 优化 MoE 底层算子（Kernel）

![Slide 23：优化 MoE 底层算子](/assets/slides/lec14-moe/slide-23.jpg)

（注：原幻灯片右下角页码为 24。）

- **面向 MoE 的专属 Kernel 优化**：
  - 将整个**门控函数融合为单个 GPU Kernel**（fuse the gating function into a single kernel），消除大量细碎算子启动与显存读写开销；
  - 使用**稠密的 token 到专家映射表**（dense token-to-expert mapping table），替代原本稀疏矩阵乘法（如 one-hot 掩码矩阵乘）带来的大量无效零计算。
- **实测收益**：与 MoE Kernel 相关的计算延迟降低了 **6 倍以上**（over 6x reduction in MoE Kernel related latency）。

---

### Slide 24 · All-to-All 通信优化机会

![Slide 24：All-to-All 通信优化机会](/assets/slides/lec14-moe/slide-24.jpg)

（注：原幻灯片右下角页码为 25。）

- **通信瓶颈**：专家并行需要在所有参与专家并行的设备之间执行 All-to-All 通信；随着设备数量增加，朴素 All-to-All 的通信延迟呈**线性增长**。
- **两项关键优化手段**：
  - **分层 All-to-All 通信模式**（hierarchical all-to-all communication pattern）：利用机内高带宽互联与机间网络的层级拓扑结构（先机内汇聚再跨机交换），有效**减少跨节点的通信跳数**（communication hops）与小包碎片；
  - **并行协同通信优化**（parallelism-coordinated communication optimization）：依据模型的混合并行策略（如 TP 与 EP 的叠加关系）重新编排通信调度，消除冗余数据传输并最小化整体通信开销。
- **底部文献引用**：Rajbhandari et al. (2022). *DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale*.

---

### Slide 25 · MoE 的训练损失与吞吐量对比

![Slide 25：MoE 的训练损失与吞吐量对比](/assets/slides/lec14-moe/slide-25.jpg)

（注：原幻灯片右下角页码为 26。）

本页展示稠密大语言模型与 MoE 大语言模型在同等训练 token 数下的验证损失收敛曲线及训练吞吐量对比：

- **左图：按 Token 计的验证损失曲线**（`Token-wise validation loss curves for dense and MoE LLMs`）
  - 横轴为训练 Token 数量（`0` 至 `300B`），纵轴为验证损失（`Validation loss`，`2.0` 至 `3.0`）；
  - 五条曲线自上而下依次为：`350M dense`（红虚线，300B 处约 2.59）、`1.3B dense`（蓝虚线，300B 处约 2.34）、`350M+MoE-128`（红实线，300B 处约 2.29，已优于 1.3B 稠密模型）、`6.7B dense`（黄虚线，300B 处约 2.13）与 `1.3B+MoE-128`（蓝实线，300B 处约 2.12，与 6.7B 稠密模型达到同等甚至略优的模型质量）。
- **右表：在 128 块 A100 GPU 上达到同等模型质量时的训练吞吐量对比**：

| 模型配置 | 训练吞吐量（Training samples per sec） | 吞吐增益 / 成本降幅（Throughput gain / Cost Reduction） |
| :--- | :--- | :--- |
| 6.7B dense | 70 | 1x |
| 1.3B+MoE-128 | 372 | **5x** |

- **右下方文字说明**：在 128 块 A100 GPU 上，对比能够达到相同模型质量的 MoE 模型与稠密模型的训练吞吐量——`1.3B+MoE-128` 实现了 **5 倍**的训练吞吐提升（即训练成本降低至原来的 1/5）。
- **底部文献引用**：Rajbhandari et al. (2022). *DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale*.

---

### Slide 26 · DeepSpeed-MoE 的推理性能

![Slide 26：DeepSpeed-MoE 的推理性能](/assets/slides/lec14-moe/slide-26.jpg)

（注：原幻灯片右下角页码为 27。）

本页柱状图与折线图复合展示了 520 亿参数模型 **`52 Billion (1.3B+MoE-128)`** 在不同 GPU 规模（`8 GPUs`、`16 GPUs`、`32 GPUs`、`64 GPUs`）下，原生 PyTorch 基线与 DeepSpeed-MoE 推理引擎的延迟与单卡吞吐量对比：

- **左纵轴：推理延迟 `Latency (ms)`（柱状图，越低越好）**
  - `Latency (PyTorch)`（绿柱）：在 8 / 16 / 32 / 64 GPUs 上分别约为 **66 ms / 55 ms / 52 ms / 55 ms**，扩展到 64 卡时因通信与 Kernel 瓶颈延迟不降反升；
  - `Latency (DeepSpeed)`（蓝柱）：分别约为 **28 ms / 19 ms / 15 ms / 13 ms**，随 GPU 数增加持续显著下降，最高实现超过 4 倍的延迟缩减。
- **右纵轴：单卡吞吐量 `Throughput (#tokens-per-second) per GPU`（折线图，越高越好）**
  - `Throughput (PyTorch)`（灰线）：在 8 至 64 GPUs 间几乎停滞不前，始终维持在约 **120–150 tokens/s/GPU**；
  - `Throughput (DeepSpeed)`（黄线）：从 8 GPUs 的约 **290 tokens/s/GPU** 稳步攀升至 16 GPUs 的约 **415**、32 GPUs 的约 **545**，直至 64 GPUs 的约 **620 tokens/s/GPU**，展现出优异的并行可扩展性。
- **底部文献引用**：Rajbhandari et al. (2022). *DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale*.

---

## 四、DeepSeek MoE（V3 架构）与代码剖析

### Slide 27 · 本讲大纲：进入 DeepSeek MoE 与代码走读

![Slide 27：本讲大纲 DeepSeek MoE 与代码走读](/assets/slides/lec14-moe/slide-27.jpg)

（注：原幻灯片右下角页码为 28。）

红色箭头移至第三部分，聚焦工业界前沿的 DeepSeek MoE 架构及代码实现：

- Transformer 混合专家模型（Transformer Mixture-of-Expert Model）
  - Switch Transformer 架构
  - 共享专家与路由专家
- MoE 的训练与推理（Training and inference for MoE）
  - 专家并行（GShard）
- $\Rightarrow$ **DeepSeek MoE（V3 模型）**
  - **代码走读**（code walkthrough）

---

### Slide 28 · DeepSeek MoE 核心设计

![Slide 28：DeepSeek MoE 核心设计](/assets/slides/lec14-moe/slide-28.jpg)

（注：原幻灯片右下角页码为 30。）

- **左侧三大设计原则**：
  - **细粒度专家切分**（Fine-grained experts）：将每个传统大专家 FFN 进一步拆分为 $k$ 个更小的专家，使总专家数从原来的 $N$ 变为 $kN$，大幅提升专家组合的灵活性与知识特化精度；
  - **共享专家 + 路由专家**（shared experts + routing experts）：保留少量始终激活的共享专家吸收通用知识，其余细粒度路由专家专注于差异化特征；
  - **路由专家的 Top-k 加权平均**（topk weighted average of routing experts）：在保持总激活参数量不变的前提下，同步将激活的路由专家个数按比例扩大为 $kM$。
- **右侧架构图解析**：
  - 右上角图例标明：蓝色块代表 `Routed Expert`（路由专家），绿色块代表 `Shared Expert`（共享专家）；
  - 底部 `Input Hidden` 一路直接进入绿色的共享专家 `1`，另一路进入黄色 `Router`（通过 $\mathrm{Softmax}(h \cdot e)$ 计算路由分数并取 $K = 3$ 个最高分路由专家，图中蓝色专家编号为 `2, 3, 4, ..., 2N-1, 2N`）；
  - 被选中的 3 个路由专家（图中为 `4`、中间省略位置、`2N`）各自输出后，与对应的黄色虚线路由权重在节点 $\otimes$ 相乘，再与共享专家 `1` 的输出共同在节点 $\oplus$ 汇合相加，得到顶部 `Output Hidden`。

---

### Slide 29 · DeepSeek V3 MoE（670B）完整配置与架构

![Slide 29：DeepSeek V3 MoE 670B 架构](/assets/slides/lec14-moe/slide-29.jpg)

（注：原幻灯片右下角页码为 32。）

本页完整列出了 DeepSeek-V3（约 670B 总参数）的核心超参数、模块计算公式与单层架构图：

- **左侧模型超参数配置**：

| 配置项 | 数值 | 说明 |
| :--- | :--- | :--- |
| `Vocab` | `129,280` | 词表大小 |
| `dimension` | `7168` | 模型隐藏层维度 $d_{\text{model}}$ |
| `num layer` | `61` | Transformer 总层数 |
| `num dense layer` | `3 (lowest)` | 最底层 3 层采用稠密 FFN，其余 58 层采用 MoE |
| `num head` | `128` | 注意力头数 |
| `dim ffn (inter dim)` | `18432` | 稠密层 FFN 的中间隐藏维度 |
| `moe dim` | `2048` | 单个细粒度 MoE 专家的中间隐藏维度 |
| `num shared experts` | `1` | 共享专家数量 |
| `num routed experts` | `256` | 路由专家总数 |
| `num activated experts` | `8` | 每个 token 激活的路由专家数（$k = 8$） |
| `num expert group` | `8` | 专家分组数（用于节点受限路由与负载均衡） |
| `num limited group` | `4` | 每个 token 最多路由到的专家组数上限 |

- **右侧架构图与底部公式**：
  - 底层为多头潜在注意力 **`Multihead Attention (MLA)`**，输出隐状态 $h$；
  - 左侧紫色路径进入共享专家 `Expert FFN (shared)`，每个专家均采用 **SwiGLU** 结构（红色虚线标注）：
    $$\mathrm{FFN}_{\mathrm{SwiGLU}}(x) = \bigl(\mathrm{Swish}(x \cdot W_1) \odot (x \cdot W_2)\bigr) \cdot W_3$$
  - 右侧粉色 `Router` 从 256 个路由专家（`Expert 1` 至 `Expert 256`）中选出 $k = 8$ 个专家（图中示意激活 `Expert 3`、`Expert 5`、…、`Expert 256`），红色虚线标注其路由计算公式：
    $$\mathrm{TopK}\bigl(\mathrm{Softmax}(h_t \cdot W),\, 8\bigr)$$
  - 选中的 8 个路由专家输出经各自权重 $\otimes$ 加权后，与共享专家输出在顶部 $\oplus$ 求和输出。
- **底部源码链接**：https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py

---

### Slide 30 · DeepSeek MoE 中的负载均衡损失

![Slide 30：DeepSeek MoE 中的负载均衡损失](/assets/slides/lec14-moe/slide-30.jpg)

（注：原幻灯片右下角页码为 33。）

为同时防止专家级路由坍缩与跨设备计算失衡，DeepSeek MoE 设计了两级辅助平衡损失：

- **1. 专家级均衡损失**（Expert-Level Balance Loss，用于避免路由坍缩至少数专家）：

$$L_{\mathrm{ExpBal}} = \alpha_1 \sum_{i=1}^{\#\mathrm{experts}} f_i P_i$$

$$f_i = \frac{\#\mathrm{experts}}{\#\mathrm{activated\_experts}} \cdot \frac{\#\mathrm{tokens\ to\ expert\ } i}{\#\mathrm{tokens}}, \qquad P_i = \frac{1}{\#\mathrm{tokens}} \sum_{t=1}^{\#\mathrm{tokens}} s_{i,t}$$

其中箭头标注的 $s_{i,t}$ 表示第 $t$ 个 token 分配给专家 $i$ 的**路由权重**（routing weight）。与单专家激活（$k=1$）场景相比，此处 $f_i$ 显式除以 `#activated_experts` 进行归一化缩放。

- **2. 设备级均衡损失**（Device-level balance loss，用于在各设备/分组间均衡计算负载）：

$$L_{\mathrm{DevBal}} = \alpha_2 \sum_{j=1}^{\#\mathrm{groups}} f_j P_j$$

其中：
  - $f_j = \mathrm{avg}(f \text{ in group } j)$（第 $j$ 个设备组内所有专家的 $f_i$ 的平均值）；
  - $P_j = \mathrm{sum\ of\ } P \text{ in group } j$（第 $j$ 个设备组内所有专家的 $P_i$ 之和）。

---

### Slide 31 · DeepSeek 开源的 MoE 加速库

![Slide 31：DeepSeek 开源的 MoE 加速库](/assets/slides/lec14-moe/slide-31.jpg)

（注：原幻灯片右下角页码为 34。）

- **DeepEP**：专为混合专家模型（MoE）和专家并行（EP）量身定制的高性能通信库（面向高速 All-to-All dispatch 与 combine 通信优化）。
  - 项目地址：https://github.com/deepseek-ai/DeepEP
- **Expert Parallelism Load Balancer（EPLB）**：专家并行负载均衡器，通过冗余专家复制与分层放置策略动态平衡各 GPU 间的专家计算负载。
  - 项目地址：https://github.com/deepseek-ai/EPLB

---

### Slide 32 · DeepSeek V3 MoE 代码走读入口

![Slide 32：DeepSeek V3 MoE 代码走读入口](/assets/slides/lec14-moe/slide-32.jpg)

（注：原幻灯片右下角页码为 35。）

本页给出课堂现场代码走读的官方参考实现路径：

- DeepSeek-V3 官方推理模型源码：https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py

（在该文件中包含 `Gate` 分组路由、`Expert` SwiGLU 前馈层以及 `MoE` 组合共享专家与分布式 `all_reduce` 汇总的完整 PyTorch 实现。）

---

### Slide 33 · DeepSpeed MoE 代码示例（一）：用户层调用接口

![Slide 33：DeepSpeed MoE 代码示例 用户层调用接口](/assets/slides/lec14-moe/slide-33.jpg)

（注：原幻灯片右下角页码为 36。）

本页展示如何在 PyTorch 网络中通过 DeepSpeed 的 `MoE` 封装类将普通线性/前馈层快速转换为支持专家并行的 MoE 层：

```python
import torch
import deepspeed
import deepspeed.utils.groups as groups
from deepspeed.moe.layer import MoE

WORLD_SIZE = 4
EP_WORLD_SIZE = 2
EXPERTS = 8

fc3 = torch.nn.Linear(84, 84)
fc3 = MoE(hidden_size=84, expert=self.fc3, num_experts=EXPERTS, ep_size=EP_WORLD_SIZE, k=1)
fc4 = torch.nn.Linear(84, 10)
```

- **配置含义**：总进程数 `WORLD_SIZE = 4`，专家并行组大小 `EP_WORLD_SIZE = 2`，共 `EXPERTS = 8` 个专家（即每个 EP 进程持有 $8 / 2 = 4$ 个本地专家，同时跨 2 组做数据并行），每次 Top-1 路由（`k=1`）。
- **底部教程链接**：https://www.deepspeed.ai/tutorials/mixture-of-experts/

---

### Slide 34 · DeepSpeed MoE 代码示例（二）：`MoE` 类参数说明

![Slide 34：DeepSpeed MoE 代码示例 MoE 类参数说明](/assets/slides/lec14-moe/slide-34.jpg)

（注：原幻灯片右下角页码为 37。）

本页截图展示 `deepspeed/moe/layer.py` 中 `class MoE(nn.Module)` 的完整初始化参数文档（原文件第 17–36 行）：

```python
class MoE(nn.Module):
    """Initialize an MoE layer.

    Arguments:
        hidden_size (int): the hidden dimension of the model, importantly this is also the input and output dimension.
        expert (nn.Module): the torch module that defines the expert (e.g., MLP, torch.linear).
        num_experts (int, optional): default=1, the total number of experts per layer.
        ep_size (int, optional): default=1, number of ranks in the expert parallel world or group.
        k (int, optional): default=1, top-k gating value, only supports k=1 or k=2.
        capacity_factor (float, optional): default=1.0, the capacity of the expert at training time.
        eval_capacity_factor (float, optional): default=1.0, the capacity of the expert at eval time.
        min_capacity (int, optional): default=4, the minimum capacity per expert regardless of the capacity_factor.
        use_residual (bool, optional): default=False, make this MoE layer a Residual MoE (https://arxiv.org/abs/2201.05596) layer.
        noisy_gate_policy (str, optional): default=None, noisy gate policy, valid options are 'Jitter', 'RSample' or 'None'.
        drop_tokens (bool, optional): default=True, whether to drop tokens - (setting to False is equivalent to infinite capacity).
        use_rts (bool, optional): default=True, whether to use Random Token Selection.
        use_tutel (bool, optional): default=False, whether to use Tutel optimizations (if installed).
        enable_expert_tensor_parallelism (bool, optional): default=False, whether to use tensor parallelism for experts
        top2_2nd_expert_sampling (bool, optional): default=True, whether to perform sampling for 2nd expert
    """
```

**参数中文逐项释义**：

- `hidden_size (int)`：模型隐藏维度，同时也是该层的输入与输出维度。
- `expert (nn.Module)`：定义单个专家结构的 PyTorch 模块（如 MLP、`torch.nn.Linear`）。
- `num_experts (int, optional)`：默认 `1`，每层的专家总数。
- `ep_size (int, optional)`：默认 `1`，专家并行通信组中的进程（rank）数量。
- `k (int, optional)`：默认 `1`，Top-k 门控数，仅支持 `k=1` 或 `k=2`。
- `capacity_factor (float, optional)`：默认 `1.0`，训练时每个专家的容量系数。
- `eval_capacity_factor (float, optional)`：默认 `1.0`，评估/推理时的专家容量系数。
- `min_capacity (int, optional)`：默认 `4`，不受 `capacity_factor` 影响的每个专家最小容量下限。
- `use_residual (bool, optional)`：默认 `False`，是否启用 Residual MoE（即共享专家路径，参见 arXiv:2201.05596）。
- `noisy_gate_policy (str, optional)`：默认 `None`，门控噪声策略，可选 `'Jitter'`、`'RSample'` 或 `'None'`。
- `drop_tokens (bool, optional)`：默认 `True`，超出专家容量上限时是否丢弃 token（设为 `False` 等价于无限容量）。
- `use_rts (bool, optional)`：默认 `True`，是否启用随机词元选择（Random Token Selection）。
- `use_tutel (bool, optional)`：默认 `False`，若已安装 Tutel，是否启用 Tutel 底层内核优化。
- `enable_expert_tensor_parallelism (bool, optional)`：默认 `False`，是否对专家内部进一步启用张量并行。
- `top2_2nd_expert_sampling (bool, optional)`：默认 `True`，在 Top-2 路由时是否对第 2 个专家进行概率采样。
- **底部源码链接**：https://github.com/microsoft/DeepSpeed/blob/master/deepspeed/moe/layer.py

---

### Slide 35 · DeepSpeed MoE 代码示例（三）：构建 `MOELayer` 与残差分支

![Slide 35：DeepSpeed MoE 代码示例 构建 MOELayer 与残差分支](/assets/slides/lec14-moe/slide-35.jpg)

（注：原幻灯片右下角页码为 38。）

本页展示 `deepspeed/moe/layer.py` 中装配专家容器、门控层、核心 `MOELayer` 以及可选 Residual MoE（共享专家）分支的代码片段：

```python
experts = Experts(expert, self.num_local_experts, self.expert_group_name)
self.deepspeed_moe = MOELayer(TopKGate(hidden_size, num_experts, k, capacity_factor, eval_capacity_factor,
                                       min_capacity, noisy_gate_policy, drop_tokens, use_rts, None,
                                       top2_2nd_expert_sampling),
                              experts,
                              self.expert_group_name,
                              self.ep_size,
                              self.num_local_experts,
                              use_tutel=use_tutel)
if self.use_residual:
    self.mlp = expert
    # coefficient is used for weighted sum of the output of expert and mlp
    self.coefficient = nn.Linear(hidden_size, 2)
```

- **关键逻辑解读**：
  - `Experts(...)` 在当前 GPU 上实例化 `self.num_local_experts` 个本地专家副本，并绑定专家并行通信组 `self.expert_group_name`；
  - `MOELayer` 将 `TopKGate`（负责路由打分、容量截断与辅助损失）和 `experts` 组装为完整的分布式专家层；
  - 当 `self.use_residual=True` 时，额外保留一个所有 token 共享的 `self.mlp = expert`，并通过一个线性层 `self.coefficient = nn.Linear(hidden_size, 2)` 学习路由专家输出与共享 MLP 输出的动态加权系数。
- **底部源码链接**：https://github.com/microsoft/DeepSpeed/blob/master/deepspeed/moe/layer.py

---

### Slide 36 · DeepSpeed MoE 代码示例（四）：`Experts` 模块实现

![Slide 36：DeepSpeed MoE 代码示例 Experts 模块实现](/assets/slides/lec14-moe/slide-36.jpg)

（注：原幻灯片右下角页码为 39。）

本页展示 `deepspeed/moe/experts.py` 中 `class Experts(nn.Module)` 的完整源码：

```python
class Experts(nn.Module):

    def __init__(self, expert: nn.Module, num_local_experts: int = 1, expert_group_name: Optional[str] = None) -> None:
        super(Experts, self).__init__()

        self.deepspeed_experts = nn.ModuleList([copy.deepcopy(expert) for _ in range(num_local_experts)])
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

- **实现要点解析**：
  - **`__init__`**：使用 `copy.deepcopy(expert)` 复制出 `num_local_experts` 个参数独立的专家模块；对每个专家的所有参数设置 `param.allreduce = False` 并标记 `param.group_name = expert_group_name`，以告知分布式优化器不要对专家参数执行全局数据并行的梯度 AllReduce（而应仅在对应专家组内同步）；
  - **`forward`**：将经过 All-to-All 分发后送达本卡的输入张量 `inputs` 沿第 1 维（本地专家维）均分为 `num_local_experts` 个分块（`chunks`），逐一送入对应的本地专家计算（若返回元组则取首项 `out[0]`），最后沿 `dim=1` 拼接回单个张量，供后续的 All-to-All Combine 回传。
- **底部源码链接**：https://github.com/microsoft/DeepSpeed/blob/master/deepspeed/moe/experts.py

---

## 五、总结、下讲阅读与参考文献

### Slide 37 · 本讲总结

![Slide 37：本讲总结](/assets/slides/lec14-moe/slide-37.jpg)

（注：原幻灯片右下角页码为 40。）

- **LLM 混合专家模型**（LLM Mixture-of-Expert Model）
  - 使用多个小型 FFN（专家）替代单一的稠密 FFN；
  - 通过路由网络（Routing network）动态选择一个或多个专家；
  - 采用共享专家 + 路由专家（Shared-routed experts）的混合架构（DeepSpeed-MoE、DeepSeek MoE）；
  - 模型底层保留若干稠密层，其上再堆叠 MoE 层（DeepSeek MoE）。
- **可扩展的训练与推理系统**（Scalable training/inference）
  - **专家并行**（Expert parallelism）：在设备间切分专家，同时复制非专家参数（GShard）；
  - 通过 **All-to-All 通信**完成专家输入的分发与专家输出的回收；
  - **负载均衡**（Load balancing）：结合分组约束与均衡损失，防止路由坍缩（DeepSeek）；
  - 针对 MoE 场景深度优化的底层 GPU 算子（optimized kernel for MoE）。

---

### Slide 38 · 下一讲阅读材料

![Slide 38：下一讲阅读材料](/assets/slides/lec14-moe/slide-38.jpg)

（注：原幻灯片右下角页码为 41。）

- Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, Yuxiong He. *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*. SC 2020.

---

### Slide 39 · 随堂测验（Quiz）

![Slide 39：随堂测验](/assets/slides/lec14-moe/slide-39.jpg)

（注：原幻灯片右下角页码为 42。）

本页为课堂随堂测验（Quiz）过渡页，正中仅显示标题 `Quiz`，用于课堂现场提问与互动评测。

---

### Slide 40 · 参考文献

![Slide 40：参考文献](/assets/slides/lec14-moe/slide-40.jpg)

（注：原幻灯片右下角页码为 43。）

- Rajbhandari et al. (2022). *DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale*.
- Dai, D. et al. (2024). *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*.
