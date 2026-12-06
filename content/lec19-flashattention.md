## 一、背景：长序列、注意力瓶颈与 GPU 内存层次

### Slide 01 · 面向现代硬件的注意力机制优化（课程封面）

![Slide 01：面向现代硬件的注意力机制优化课程封面](/assets/slides/lec19-flashattention/slide-01.jpg)

- **课程主题**：Optimizing Attention for Modern Hardware（面向现代硬件的注意力机制优化）
- **主讲人**：Lei Li（李磊）
- **开课院系**：卡内基梅隆大学计算机科学学院语言技术研究所（Language Technologies Institute, School of Computer Science, Carnegie Mellon University）
- **课程系列**：LLM Systems（大语言模型系统）
- **致谢说明**：本讲幻灯片改编自 Tri Dao 的报告材料（Slides adapted from Tri Dao）。

---

### Slide 02 · 课程大纲

![Slide 02：本讲内容大纲](/assets/slides/lec19-flashattention/slide-02.jpg)

**大纲**（Outline）：

- **背景知识：长序列、注意力机制与 GPU 内存层次**（Background: Long Sequences, Attention, GPU Memory）
- **FlashAttention：分块计算与重计算**（FlashAttention: Tiling and Recomputation）
- **FlashAttention-3：面向 Hopper 架构的深度优化**（FlashAttention-3: Optimizing for Hopper）
- **解码推理阶段优化**（Optimizations for Decoding Inference）
- **多头潜在注意力与 Blackwell 架构**（Multi-head Latent Attention and Blackwell）

---

### Slide 03 · 长序列建模的现实需求

![Slide 03：长序列在 NLP、计算机视觉与科学医疗领域的三大驱动场景](/assets/slides/lec19-flashattention/slide-03.jpg)

**长序列建模的需求**（The Need for Long Sequences）。页面以三张并列卡片及对应示意图展示扩大上下文长度的三大核心价值：

1. **解锁全新能力**（Enable New Capabilities）：
   - **自然语言处理（NLP）**：理解整本著作、剧本与大型代码库需要超长上下文窗口。
   - 配图：多页密集排版的长文档缩略视图。
2. **弥合现实差距**（Close Reality Gap）：
   - **计算机视觉（Computer vision）**：更高的图像分辨率能够带来更精准、更稳健的视觉理解。
   - 配图：左侧为低分辨率马赛克人像，右侧为高分辨率清晰人像，直观呈现分辨率提升带来的细节飞跃。
3. **开拓全新领域**（Open New Areas）：
   - 时间序列、音频、视频与医学影像数据天然可建模为包含数百万步的超长序列。
   - 配图：超高分辨率全视野数字病理切片图，局部病灶区域以蓝色和红框标注。

---

### Slide 04 · 效率是注意力机制建模长序列的瓶颈

![Slide 04：上下文长度增长导致 GPT-3 训练吞吐下降示意图](/assets/slides/lec19-flashattention/slide-04.jpg)

**效率是利用注意力机制建模长序列的瓶颈**（Efficiency is the Bottleneck for Modeling Long Sequences with Attention）：

- **左侧说明**：上下文长度决定了序列中当前元素需要与多少个其他元素发生交互（Context length determines how many other elements in the sequence does the current element interact with）。
- **右侧图表**（`GPT3 training speed`）：
  - 核心结论：**增加上下文长度会显著拖慢（甚至中止）训练**（Increasing context length slows down (or stops) training）。
  - 柱状图横轴对比 `GPT3-1.3B` 与 `GPT3-2.7B` 两个模型规模，纵轴为训练吞吐 `Training speed TFLOPs/s`（范围 `0–250`）。
  - 在 `Megatron-LM 2K` 上下文配置下，`GPT3-1.3B` 达到 **142 TFLOPs/s**，`GPT3-2.7B` 达到 **149 TFLOPs/s**；柱旁标注 **2x↓**，示意随着上下文长度加倍，训练速度直接腰斩，继续拉长序列甚至触发显存溢出（OOM）而无法运行。
- **底部核心问题**：如何高效地将模型扩展到更长的序列？（How to efficiently scale models to longer sequences?）

---

### Slide 05 · 注意力是长序列下的计算瓶颈

![Slide 05：Transformer 解码器块与多头注意力内部结构图](/assets/slides/lec19-flashattention/slide-05.jpg)

**注意力是长序列的计算瓶颈**（Attention is the Computational Bottleneck for Long Seqs）：

- **左侧核心结论**：注意力机制随序列长度的扩展性极差（呈平方级增长），而前馈网络（FFN）仅随序列长度线性扩展（Attention does not scale well w/ length; FFN scales linearly w/ length!）。
- **中间架构图**（标准 Transformer Decoder 结构）：
  - 输入 `Outputs (shifted right)` 经过 `Output Embedding` 并叠加位置编码（正弦波图标与加号节点）。
  - 主体模块依次包含：`Masked Multi-Head Attention` → 残差连接与归一化 `Add & Norm` → `Feed Forward` → 残差连接与归一化 `Add & Norm`。
  - 顶部接输出线性投影 `Linear` → `Softmax` → `Output Probabilities`。
- **右侧放大图**（`Multi-Head Attention` 内部结构）：
  - 查询 $Q$、键 $K$、值 $V$ 分别通过 $h$ 组并行的线性投影层 `Linear`，进入 `Scaled Dot-Product Attention`（缩放点积注意力）并行计算 $h$ 个注意力头，再经 `Concat` 拼接与最终 `Linear` 投影输出。

---

### Slide 06 · 注意力机制的计算与空间复杂度

![Slide 06：标准注意力矩阵运算流程与维度标注图](/assets/slides/lec19-flashattention/slide-06.jpg)

**注意力机制的计算复杂度与空间复杂度**（Computational and Space Complexity in Attention）：

- **标准注意力公式**：

$$
O = \mathrm{Softmax}(Q K^T) V
$$

- **图示矩阵流与维度标注**（绿色窄矩形为 $N \times d$ 矩阵，蓝色大方块为 $N \times N$ 矩阵）：
  1. $Q$（形状 $N \times d$，Query 查询）与 $K$（形状 $N \times d$，Key 键）相乘，得到相似度得分矩阵 $S = Q K^T$（形状 $N \times N$，Similarity Score）。
  2. 对 $S$ 按行执行 Softmax 归一化，得到注意力概率矩阵 $A = \mathrm{Softmax}(S)$（形状 $N \times N$，Attention prob = row-wise normalized similarity score）。
  3. 将 $A$ 与 $V$（形状 $N \times d$，Value 值）相乘，得到输出矩阵 $O$（形状 $N \times d$，Output）。
- **按行 Softmax 定义**：

$$
\mathrm{Softmax}([s_1, \dots, s_N]) = \left[ \frac{e^{s_1}}{\sum_i e^{s_i}}, \dots, \frac{e^{s_N}}{\sum_i e^{s_i}} \right]
$$

- **典型规模参数**：
  - 典型序列长度 $N$：`1K – 8K`
  - 注意力头维度 $d$：`64 – 128`
- **底部结论**：注意力的时间与空间开销均随序列长度 $N$ 呈**平方级增长**（Attention scales quadratically in sequence length $N$）。

---

### Slide 07 · 通过近似注意力加速的局限性

![Slide 07：稀疏注意力与低秩线性注意力两类近似方法对比图](/assets/slides/lec19-flashattention/slide-07.jpg)

**通过近似注意力加速**（Accelerate via Approximate Attention）。图示总结了两类经典的近似注意力范式：

- **左框：稀疏注意力（SPARSE）**：
  - 仅计算注意力分数矩阵 $S$ 中的少量非零位置（图中紫色格点），再与 $V$ 相乘。
  - 代表工作：`Sparse Transformer`（Child et al., 2019）、`Reformer`（Kitaev et al., 2020）、`Routing Transformer`（Roy et al., 2020）。
- **右框：低秩 / 核方法近似（LOWRANK）**：
  - 通过特征映射将注意力改写为 $\phi(Q)\bigl(\phi(K)^T V\bigr)$，利用矩阵乘法结合律先算 $\phi(K)^T V$，规避显式构造 $N \times N$ 矩阵。
  - 代表工作：`Linformer`（Wang et al., 2020）、`Linear Transformer`（Katharopoulos et al., 2020）、`Performer`（Choromanski et al., 2020）。
- **核心批判**：近似注意力是以牺牲模型质量来换取 ~~速度~~ **更少的浮点运算量（FLOPs）**（Approximate attention: tradeoff quality for ~~speed~~ fewer FLOPs）——但减少 FLOPs 并不必然带来实际墙钟时间（wall-clock time）的加速。
- **综述出处**：Tay et al., *Long Range Arena: A Benchmark for Efficient Transformers*, ICLR 2020。
- **底部核心设问**：是否存在一种**快速、内存高效且数学精确**的注意力算法？（Is there a **fast**, **memory-efficient**, and **exact** attention algorithm?）

---

### Slide 08 · 关键洞察：注意力的瓶颈在于显存读写

![Slide 08：标准注意力实现中 N×N 中间矩阵反复读写 HBM 示意图](/assets/slides/lec19-flashattention/slide-08.jpg)

**关键洞察：注意力的瓶颈在于显存读写**（Key Observation: Attention is Bottlenecked by Memory Reads/Writes）：

- **图示重点标注**：在标准注意力计算流水线 $Q (N \times d) \times K (N \times d) \to S = Q K^T (N \times N) \to A = \mathrm{Softmax}(S) (N \times N) \times V (N \times d) = O (N \times d)$ 中，两个巨大的 $N \times N$ 中间矩阵 $S = QK^T$ 与 $A = \mathrm{Softmax}(S)$ 被红框圈出，它们正是显存读写膨胀的根源。
- **典型参数范围**：
  - 典型序列长度 $N$：`1K – 8K`，最高可达 `256k`
  - 注意力头维度 $d$：`64–128`
- **核心论断**：
  - **最大的开销在于搬运比特！**（The biggest cost is in moving the bits!）
  - 标准实现需要在（相对）缓慢的 GPU 显存（HBM）之间反复读写中间矩阵（Standard implementation requires repeated R/W from (relatively) slow GPU memory）。

---

### Slide 09 · 回顾：GPU 计算模型与内存层次结构

![Slide 09：GPU 流式多处理器计算模型与 SRAM/HBM 带宽容量金字塔](/assets/slides/lec19-flashattention/slide-09.jpg)

**回顾：GPU 计算模型与内存层次结构**（Recap: GPU Compute Model & Memory Hierarchy）：

- **左侧计算执行三步流程**（配合中间 `Streaming Multiprocessors` 硬件框图）：
  1. 输入数据初始存放在 GPU 显存 **HBM** 中（Inputs start out in HBM (GPU memory)）。
  2. 数据经由较慢的数据传输通道（`Slow Data Transfer`）从 HBM 搬运至片上计算单元（`Compute`）与高速静态存储器（`SRAM`）执行运算（Data moved to compute units & SRAM for computation）。
  3. 计算结果写回 HBM（Output written back to HBM）。
- **右侧内存层次金字塔**（以 NVIDIA A100 40GB 为例）：
  - **GPU SRAM**（片上高速缓存）：带宽 **19 TB/s**，容量仅 **20 MB**。
  - **GPU HBM**（高带宽显存）：带宽 **1.5 TB/s**，容量达 **40 GB**。
  - 二者存在超过一个数量级的带宽与容量不对称。
- **参考资料**：Horace He 博客文章 *Making Deep Learning Go Brrrr From First Principles*。
- **底部核心设问**：能否利用这种内存层次的不对称性实现加速？答案是通过 **IO 感知**（IO-awareness）——在算法设计中显式计入不同内存层级之间的读写开销（Can we exploit the memory asymmetry to get speed up? With IO-awareness (accounting for R/W to different levels of memory)）。

---

## 二、FlashAttention：分块计算与重计算

### Slide 10 · 章节过渡：FlashAttention 分块与重计算

![Slide 10：课程大纲高亮第二部分 FlashAttention](/assets/slides/lec19-flashattention/slide-10.jpg)

进入本讲第二部分（大纲红框高亮）：

- 背景：长序列、注意力与 GPU 内存
- **FlashAttention：分块计算与重计算**（FlashAttention: Tiling and Recomputation）
- FlashAttention-3：面向 Hopper 架构优化
- 解码推理优化
- 多头潜在注意力与 Blackwell

---

### Slide 11 · FlashAttention 核心思路：按块增量计算

![Slide 11：FlashAttention 两大核心技术路径与两大技术挑战](/assets/slides/lec19-flashattention/slide-11.jpg)

**FlashAttention：按块增量计算**（FlashAttention: Incremental Compute by Blocks）：

- **核心方法**（Approaches）：
  1. **分块（Tiling）**：重构注意力算法，按块将数据从 HBM 加载到 SRAM 中完成局部注意力计算。
  2. **重计算（Recomputation）**：前向传播阶段不将庞大的 $N \times N$ 注意力矩阵存入 HBM，而是在反向传播阶段按需在 SRAM 中重新计算。
- **面临的技术挑战**（Challenges）：
  1. 如何在无法访问完整输入序列的情况下，正确计算 Softmax 的行归一化常数？
  2. 如何在前向阶段未保存大型注意力矩阵的前提下，高效完成反向传播求导？

---

### Slide 12 · 标准注意力计算的数据流拆解

![Slide 12：标准注意力计算流与 K/V 切分难题示意图](/assets/slides/lec19-flashattention/slide-12.jpg)

**注意力计算流程**（Attention Computation）。图示展示未分块时的完整计算依赖关系：

- $Q$ 与 $K^T$ 相乘得到得分矩阵 $S = Q K^T$。
- 逐元素取指数得到未归一化权重矩阵 $A = \exp(S)$，同时按行累加得到 **Softmax 行归一化常数**（Softmax row-wise normalization constant）：

$$
l = \sum_i \exp(S)_i
$$

- 将 $A$ 与 $V$ 相乘并除以行归一化常数 $l$，得到最终输出：

$$
\text{Output} = \frac{A}{l} \cdot V
$$

- **底部关键问题**：按块计算时，切分 $Q$ 非常容易（各行相互独立），但**如何切分 $K$ 与 $V$**？（Compute by blocks: easy to split $Q$, but how do we split $K$ & $V$?）

---

### Slide 13 · 分块第一次尝试：朴素按块切分 K 与 V

![Slide 13：将 K 与 V 切分为两块后的局部计算与全局归一化难题](/assets/slides/lec19-flashattention/slide-13.jpg)

**分块——第一次尝试：按块计算注意力**（Tiling – 1st Attempt: Computing Attention by Blocks）：

- **目标**：将每个数据块从 HBM 加载到 SRAM 中并仅做**局部计算**（Load each block from HBM to SRAM & do local computation）。
- **示例**：将 $K$（以及对应的 $V$）切分为 2 个子块 $(K^{(1)})^T, (K^{(2)})^T$ 与 $V^{(1)}, V^{(2)}$：
  - 第 1 块：$S^{(1)} = Q (K^{(1)})^T$，$A^{(1)} = \exp(S^{(1)})$。
  - 第 2 块：$S^{(2)} = Q (K^{(2)})^T$，$A^{(2)} = \exp(S^{(2)})$。
- **全局归约耦合问题**（红框标出）：
  - 完整的 Softmax 行归一化常数同时依赖两块结果：

$$
l = \sum_i \exp(S^{(1)})_i + \sum_i \exp(S^{(2)})_i
$$

  - 最终输出也必须用全局分母 $l$ 归一化：

$$
\text{Output} = \frac{A^{(1)}}{l} \cdot V^{(1)} + \frac{A^{(2)}}{l} \cdot V^{(2)}
$$

- **核心挑战**：在尚未读完所有 $K$ 块之前，全局分母 $l$ 未知——如何仅凭**局部结果**完成 Softmax 归一化？（Challenge: How to compute softmax normalization with just local results?）

---

### Slide 14 · 分块第二次尝试：结合 Softmax 重缩放的在线分块

![Slide 14：通过在线 Softmax 重缩放实现全片上 SRAM 局部计算示意图](/assets/slides/lec19-flashattention/slide-14.jpg)

**分块——第二次尝试：带 Softmax 重缩放的按块计算**（Tiling – 2nd Attempt: Computing Attention by Blocks, with Softmax Rescaling）：

- **图例区分**：
  - 蓝色实底虚框：存储在 HBM 中（Stored in HBM），包括 $Q$、$(K^{(1)})^T$、$(K^{(2)})^T$、$V^{(1)}$、$V^{(2)}$ 与最终 `Output`。
  - 橙色空心虚框：**仅在 SRAM 中计算，不在 HBM 中物化**（Computed in SRAM, not materialized in HBM），包括 $S^{(1)}, S^{(2)}, A^{(1)}, A^{(2)}$。
- **目标输出**（右上角）：

$$
l = \sum_i \exp(S^{(1)})_i + \sum_i \exp(S^{(2)})_i, \qquad O = \frac{A^{(1)}}{l} \cdot V^{(1)} + \frac{A^{(2)}}{l} \cdot V^{(2)}
$$

- **在线分块与重缩放推导**（两步局部更新）：
  1. **处理第 1 块**：先在 SRAM 中计算局部归一化因子与局部输出：

$$
l^{(1)} = \sum_i \exp(S^{(1)})_i, \qquad O^{(1)} = \frac{A^{(1)}}{l^{(1)}} \cdot V^{(1)}
$$

     此时 $O^{(1)}$ 使用的是不完整的“错误分母” $l^{(1)}$（图中标注 `Wrong denominator`）。
  2. **处理第 2 块并重缩放**：累加更新归一化因子，并用比例系数 $\frac{l^{(1)}}{l^{(2)}}$ 修正先前的局部输出（图中标注 `Rescaling to correct denominator`）：

$$
l^{(2)} = l^{(1)} + \sum_i \exp(S^{(2)})_i
$$

$$
O^{(2)} = \frac{l^{(1)}}{l^{(2)}} O^{(1)} + \frac{A^{(2)}}{l^{(2)}} \cdot V^{(2)} = \frac{A^{(1)}}{l^{(2)}} V^{(1)} + \frac{A^{(2)}}{l^{(2)}} V^{(2)} = O
$$

- **核心结论**：**分块 + 重缩放**使所有中间计算完全局限在片上 SRAM 中完成，无需将 $N \times N$ 矩阵写回 HBM（Tiling + Rescaling allows local computation in SRAM, without writing to HBM）。（注：实际工程实现中为防止数值溢出，还需同步维护每行滑动最大值 $m^{(j)}$ 并作 $\exp(m^{(j-1)} - m^{(j)})$ 数值稳定修正。）

---

### Slide 15 · FlashAttention 中的显存读写访问模式

![Slide 15：FlashAttention 分块加载、片上融合计算与输出缩放更新动画帧](/assets/slides/lec19-flashattention/slide-15.jpg)

**FlashAttention 中的内存读写流程**（Memory Read/Write in FlashAttention）：

- **核心思想**：通过动态缩放，将大规模 Softmax 分解为一系列更小的分块 Softmax（Decomposing large softmax into smaller ones by scaling）。
- **执行三步骤**：
  1. 按块从 HBM 加载输入（$Q$、$K$、$V$ 子块）至片上 SRAM（Load inputs by blocks from HBM to SRAM）。
  2. 在片上针对当前数据块完成局部注意力输出计算（On chip, compute attention output with respect to that block）。
  3. 通过缩放因子将局部结果增量更新回 HBM 中的输出块（Update output in HBM by scaling）。
- **左侧示意图**：展示了左侧纵条 `Queries (N×K)`、顶部横条 `Keys (N×K)` 与概念上的 `Q @ tr(K)`（$N \times N$ 绿色大矩阵）的局部蓝色高亮滑动窗口；该窗口仅在片上计算并结合右侧对应分块 `Values (N×K)` 更新 `Output (N×K)` 的蓝色块，整个 $N \times N$ 矩阵从未在 HBM 中落地。
- **底部致谢**：Animation credit: Francisco Massa。

---

### Slide 16 · FlashAttention 反向传播：重计算机制

![Slide 16：FlashAttention 反向传播重计算数据流及与标准注意力的量化对比表](/assets/slides/lec19-flashattention/slide-16.jpg)

**FlashAttention 反向传播：重计算**（FlashAttention Backward: Recomputation）：

- **核心机制**：前向传播仅需额外保存长度为 $N$ 的 Softmax 行归一化统计量 $l = \sum_i \exp(S)_i$（图中红框标出，与 $Q, K^T, V, O$ 一同存于 HBM）；反向传播时从 HBM 读取输入块，在片上 SRAM 中快速重算 $S = Q K^T$ 与 $A = \exp(S)$（橙色虚框标注 `Recomputed in SRAM (not materialized in HBM)`），完全避免存储与读取 $O(N^2)$ 规模的注意力矩阵。
- **性能实测对比表**（标准注意力 vs. FlashAttention）：

| 性能指标（Attention） | 标准实现（Standard） | FlashAttention | 相对变化 |
| :--- | :---: | :---: | :---: |
| 计算量（GFLOPs） | 66.6 | 75.2 | **↑13%** |
| HBM 读写量（GB） | 40.3 | 4.4 | **↓9x** |
| 运行时间（Runtime, ms） | 41.7 | 7.3 | **↓6x** |

- **底部结论**：即便重计算使总浮点运算量（FLOPs）增加了 13%，由于 HBM 读写流量骤降 9 倍，FlashAttention 依然将反向传播速度提升了 **6 倍**（FlashAttention speeds up backward pass even with increased FLOPs）。

---

### Slide 17 · FlashAttention 整体收益：2–4 倍加速与 10–20 倍显存缩减

![Slide 17：FlashAttention 在 A100 上的加速比与显存节省柱状图](/assets/slides/lec19-flashattention/slide-17.jpg)

**FlashAttention：2–4 倍加速，10–20 倍显存缩减**（FlashAttention: 2-4x speedup, 10-20x memory reduction）：

- **左图**（`FlashAttention Speedup, A100`）：横轴为序列长度 `128, 256, 512, 1024, 2048, 4096`，纵轴为相对标准 PyTorch 实现的加速倍数（`Speedup (X times faster)`）：
  - `Dropout + Masking`（蓝柱）：长度 128–256 时约 **2.2×**，长度 512–4096 时达 **4.0×–4.3×**。
  - `Masking Only`（橙柱）：长度 128–256 时约 **2.6×–2.7×**，长度 512–4096 时达 **3.8×–4.2×**。
  - `No Masking, No Dropout`（红柱）：各序列长度下稳定维持在 **2.0×–2.5×**。
- **右图**（`FlashAttention Memory Reduction`，`Dropout + Masking` 配置）：纵轴为显存缩减倍数（`Memory Reduction (X times less)`），随序列长度线性攀升：
  - 序列长度 `128`：约 **1.5×**；`256`：约 **2.3×**；`512`：约 **3.2×**；`1024`：约 **5.6×**；`2048`：约 **10.5×**；`4096`：高达 **20.2×**。
- **底部总结**：
  - **2–4 倍加速——且无任何数学近似！**（2-4x speedup — with no approximation!）
  - **10–20 倍显存缩减——显存占用随序列长度呈线性增长**（10-20x memory reduction — memory linear in sequence length）。

---

## 三、FlashAttention-3：面向 Hopper 架构的深度优化

### Slide 18 · 章节过渡：FlashAttention-3 面向 Hopper 优化

![Slide 18：课程大纲高亮第三部分 FlashAttention-3](/assets/slides/lec19-flashattention/slide-18.jpg)

进入本讲第三部分（大纲红框高亮）：

- 背景：长序列、注意力与 GPU 内存
- FlashAttention：分块计算与重计算
- **FlashAttention-3：面向 Hopper 架构的优化**（FlashAttention-3: Optimizing for Hopper）
- 解码推理优化
- 多头潜在注意力与 Blackwell

---

### Slide 19 · 新挑战：FlashAttention-2 在 H100 上算力利用率偏低

![Slide 19：H100 80GB SXM5 上 PyTorch、FlashAttention 与 FlashAttention-2 前向吞吐对比](/assets/slides/lec19-flashattention/slide-19.jpg)

**挑战：为现代硬件优化 FlashAttention**（Challenge: Optimizing FlashAttention for Modern Hardware）：

- FlashAttention-2 在 **A100** 上高度优化，算力利用率高达 **70%**。
- 然而在 **H100** 上，FlashAttention-2 仅能达到 **35%–40%** 的峰值算力利用率！
- **柱状图实测数据**（`Attention forward speed (H100 80GB SXM5)`，单位：TFLOPs/s）：

| 实现方式 | 512 | 1k | 2k | 4k | 8k | 16k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch | 74 | 100 | 119 | 133 | 139 | OOM |
| FlashAttention | 117 | 119 | 118 | 118 | 117 | 118 |
| FlashAttention-2 | 322 | 353 | 366 | 361 | 366 | 358 |

- H100 SXM5 的 FP16/BF16 Tensor Core 理论峰值接近 989 TFLOPs/s，FlashAttention-2 停留在 350–366 TFLOPs/s 附近，表明旧一代同步执行模式远未压榨出 Hopper 架构的新硬件特性。

---

### Slide 20 · FlashAttention-3 面向 Hopper 架构的核心优化总览

![Slide 20：FlashAttention-3 三大核心优化支柱及附加技术路线总览](/assets/slides/lec19-flashattention/slide-20.jpg)

**FlashAttention-3：面向 Hopper 架构的 FlashAttention 优化**（FlashAttention-3: Optimizing FlashAttention for Hopper Architecture）：

1. **利用 H100 新增硬件指令**（New instructions on H100）：
   - **WGMMA**（Warpgroup Matrix Multiply-Accumulate）：线程束组级异步矩阵乘加指令，具备更高的吞吐率。
   - **TMA**（Tensor Memory Accelerator）：加速全局显存（`gmem`）与共享内存（`smem`）之间的双向异步数据搬运，并节省寄存器消耗。
2. **充分发掘异步执行并行性**（Asynchrony）：
   - **线程束组间重叠**（Inter-warpgroup overlapping）：采用 Warp 角色特化（warp-specialization）与乒乓调度（pingpong scheduling）。
   - **线程束组内重叠**（Intra-warpgroup overlapping）：将 Softmax 运算与异步矩阵乘法流水重叠。
3. **低精度计算——FP8**（Low-precision – FP8）：
   - 解决硬件内存布局一致性（layout conformance）要求，并实现核内 $V$ 矩阵转置（in-kernel $V$ transpose）。
- **其他关键工程优化**（Plus）：持久化内核（Persistent kernels）、面向因果注意力的最长处理时间优先调度（LPT scheduling for causal attention）、GQA 打包（GQA packing）以及多头潜在注意力（MLA）。
- **核心收益**（Upshot）：在 Hopper GPU 上获得 **1.6–3 倍**加速，且这套算法与调度思想同样适用于 Blackwell 架构。
- **作者署名**：Jay Shah\*、Ganesh Bikshandi\*、Ying Zhang、Vijay Thakkar、Pradeep Ramani、Tri Dao。

---

### Slide 21 · Hopper 新硬件指令：WGMMA 与 TMA

![Slide 21：H100 FP16 WGMMA 3 倍吞吐对比与 TMA 二维张量异步拷贝机制图](/assets/slides/lec19-flashattention/slide-21.jpg)

**Hopper 架构新指令：WGMMA 与 TMA**（New Instructions on Hopper: WGMMA & TMA）：

- **左侧图示（WGMMA）**：对比 `A100 FP16` 与 `H100 FP16` 的 Tensor Core 阵列结构，标注 H100 实现 **3× 吞吐提升**（`3X THROUGHPUT`）。
  - 必须使用 `wgmma` 指令；传统 `mma.sync` 指令在 Hopper 上最高仅能达到峰值吞吐的 **2/3**（`wgmma necessary, mma.sync can only reach 2/3 peak throughput`）。
- **右侧图示（TMA）**：展示二维张量拷贝硬件加速器模型。在一块位于显存中的二维张量（`2D Tensor in Mem`，具 `base addr`、`Tensor height`、`Tensor width`、`padding` 与 `Tensor stride`）中，TMA 硬件单元可直接根据描述符异步搬运指定子区域 `Region to copy`（尺寸 `block height` × `block width`）。
  - TMA 加速 `gmem -> smem` 的数据拷贝，同时省去了线程手动计算地址的开销，显著**节省寄存器**（`TMA: accelerate gmem -> smem copy, saves registers`）。
- **底部核心特性**：WGMMA 与 TMA 均属于**异步**（asynchronous）指令：线程发射指令后无需阻塞等待，可在硬件后台执行的同时继续处理其他计算任务（Both WGMMA and TMA are asynchronous instructions: threads issue them and can then do other work while they execute）。

---

### Slide 22 · 异步重叠动机：GEMM 与 Softmax 的周期失衡

![Slide 22：H100 上 WGMMA 与 MUFU.EX2 硬件吞吐与时钟周期量化分析](/assets/slides/lec19-flashattention/slide-22.jpg)

**异步执行：重叠 GEMM 与 Softmax**（Asynchrony: Overlapping GEMM and Softmax）：

- **为什么要重叠？**（Why overlap?）
  - 相比高吞吐的 Tensor Cores，负责超越函数运算的**特殊函数单元（Special Function Units, SFU）吞吐率极低**。
- **量化算例**：设注意力头维度 `headdim = 128`，分块大小 `block size = 128 × 128`：
  - **矩阵乘法阶段（Query × Key 与 P × V 两次 GEMM 合计）**：
    - `FP16 WGMMA`：计算量 $2 \times 2 \times 128 \times 128 \times 128 = 8.4\text{ MFLOPS}$，吞吐 `4096 FLOPS/cycle` → 耗时 **2048 cycles**。
  - **Softmax 阶段**：
    - `MUFU.EX2`（硬件以 2 为底指数指令）：计算量 $128 \times 128 = 16\text{k OPS}$，吞吐 `16 OPS/cycle` → 耗时 **1024 cycles**。
- **关键瓶颈洞察**：
  - 仅指数指令 `MUFU.EX2` 一项就占去了 WGMMA 时钟周期的 **50%**！
  - 在 **FP8** 或 **Blackwell** 架构上该失衡更加严峻：WGMMA 耗时减半至 **1024 cycles**，与 `EX2` 的 **1024 cycles** 持平（1:1）。
  - 因此，必须在 Tensor Cores 忙于执行 WGMMA 的同时并行执行 `EX2`（We want to be doing EX2 while tensor cores are busy with WGMMA）。

---

### Slide 23 · 线程束组间重叠：乒乓调度（Pingpong Scheduling）

![Slide 23：两个 Warpgroup 借助 bar.sync 屏障实现 GEMM 与 Softmax 乒乓调度时序图](/assets/slides/lec19-flashattention/slide-23.jpg)

**线程束组间重叠 GEMM 与 Softmax**（Inter-warpgroup Overlapping of GEMM and Softmax）：

- **朴素思路**：直接交给硬件的 Warp 调度器自动排程（Easy solution: leave it to the warp schedulers!）。这种方式效果尚可，但仍有很大提升空间。
- **时序图解析（乒乓调度）**：
  - 将计算拆分为两个线程束组 `Warpgroup 1` 与 `Warpgroup 2`，通过竖直虚线表示的同步屏障 `bar.sync` 显式错开执行相位（图中粉、米黄、浅绿三种颜色分别代表连续的迭代轮次）：
    - 当 `Warpgroup 1` 在 SFU 上执行 `Softmax` 时，`Warpgroup 2` 恰好占用 Tensor Cores 执行 `GEMM0`；
    - 越过屏障后，`Warpgroup 1` 连续执行 `GEMM1` 与下一轮 `GEMM0`，而 `Warpgroup 2` 在 SFU 上执行 `Softmax`；
    - 如此往复交替，使 Tensor Cores 与 SFU 两大硬件流水线均保持高度饱和，避免了两个线程束组同时争抢同一硬件单元。
- **性能收益**：引入基于 `bar.sync` 同步屏障的乒乓调度后，实测吞吐从 **580 TFLOPS 提升至 640 TFLOPS**。

---

### Slide 24 · 线程束组内重叠：二阶段流水线化

![Slide 24：单个 Warpgroup 内部 WGMMA0、Softmax 与 WGMMA1 的二阶段重叠流水线图](/assets/slides/lec19-flashattention/slide-24.jpg)

**线程束组内重叠 GEMM 与 Softmax**（Intra-warpgroup Overlapping of GEMM and Softmax）：

- 在单个线程束组（per warpgroup）内部，可以进一步释放 WGMMA 的**异步**特性：
  - 将第 $k$ 轮迭代的 `GEMM1`（即 $P_k V_k$）与第 $k+1$ 轮迭代的 `Softmax` 重叠执行（Overlap GEMM1 for $k$-th iteration with softmax for $(k+1)$-th iteration）。
  - **代价与权衡**：会占用更多寄存器，因为下一轮 `GEMM0` 的累加器与当前轮 `GEMM1` 的操作数必须同时保持活跃（Uses more registers since accumulator for next GEMM0 and operand for current GEMM1 are now live concurrently）。
- **时序图解析**：
  - 纵轴列出三条流水线轨道：`WGMMA0`、`Softmax`、`WGMMA1`；横轴为 `time`。
  - 迭代 `0`（粉色）先完成 `WGMMA0(0)` → `Softmax(0)`；进入下一个同步区间后，先发射 `WGMMA0(1)`（橙色），随后在执行 `Softmax(1)` 的同时，后台异步执行上一轮的 `WGMMA1(0)`；
  - 依此类推，`Softmax(2)` 与 `WGMMA1(1)` 并行，直到最后 `Softmax(N-1)` 与 `WGMMA1(N-2)` 并行，最后收尾执行 `WGMMA1(N-1)`。
- **性能收益**：二阶段线程束组内重叠将吞吐从 **640 TFLOPS 进一步提升至 670 TFLOPS**。

---

### Slide 25 · 低精度计算：Hopper FP8 Tensor Cores

![Slide 25：A100 FP16 与 H100 FP8 Tensor Core 6 倍吞吐对比示意图](/assets/slides/lec19-flashattention/slide-25.jpg)

**低精度计算：FP8**（Low-precision Computation: FP8）：

- **图示对比**：左侧为 `A100 FP16`，右侧为 `H100 FP8`，标注 H100 FP8 的 Tensor Core 吞吐高达 A100 FP16 的 **6 倍**（`6X THROUGHPUT`）。
- **核心权衡**：FP8 Tensor Cores 将 H100 的 WGMMA 吞吐再翻一倍，但需要在数值精度上做出权衡（FP8 Tensor Cores double WGMMA throughput, but trade off accuracy）。

---

### Slide 26 · 基于非相干处理的 FP8 注意力精度优化

![Slide 26：利用 Hadamard 正交变换抑制离群值与 FP16/FP8 RMSE 精度对比表](/assets/slides/lec19-flashattention/slide-26.jpg)

**采用非相干处理的 FP8 注意力**（FP8 Attention with Incoherent Processing）：

- **核心思想**：在量化为 FP8 之前，将 $Q$ 和 $K$ 同时右乘一个随机正交矩阵（如随机 Hadamard 矩阵 $J$），将激活中的极端离群值（outliers）均匀“打散”到各个维度，从而大幅降低量化误差。
- **数学等价性**：由于正交矩阵满足 $J J^T = I$，注意力得分矩阵严格保持不变：

$$
S = Q K^T = (Q J)(K J)^T
$$

- **量化误差收益**：在含 0.1% 大幅值元素（模拟离群值）的正态分布 $Q, K, V$ 测试数据上，该方法将量化误差降低了 **2.6 倍**。
- **精度消融对比表（均方根误差 RMSE，越低越好）**：

| 精度档位 | 方法（Method） | RMSE |
| :--- | :--- | :---: |
| FP16 | Baseline FP16 | `3.2e-4` |
| FP16 | FlashAttention-2 FP16 | **`1.9e-4`** |
| FP16 | FlashAttention-3 FP16 | **`1.9e-4`** |
| FP8 | Baseline FP8 | `2.4e-2` |
| FP8 | **FlashAttention-3 FP8** | **`9.1e-3`** |
| FP8 | No block quant（无分块量化） | `9.3e-3` |
| FP8 | No incoherent processing（无非相干处理） | `2.4e-2` |

由消融数据可见，去掉非相干处理后误差直接退化回 `2.4e-2`，证明随机正交变换是 FP8 精度保持的核心功臣。

---

### Slide 27 · 持久化内核：隐藏序言与尾声开销

![Slide 27：持久化内核的设计动机与核心机制说明](/assets/slides/lec19-flashattention/slide-27.jpg)

**持久化内核：隐藏序言与尾声**（Persistent Kernels: Hiding Prologue & Epilogue）：

- **设计动机**（Motivation）：现代 GPU 的 Tensor Cores 运算速度极快，导致每个工作块的序言（Prologue，数据初始加载）和尾声（Epilogue，结果规约与写回）延迟占比变得不可忽视。
- **核心思路**（Idea）：启动固定数量的线程块（CTAs，数量等于 GPU 的 SM 总数），使其常驻在 SM 上并持久化循环处理多个工作块（work tiles）。
  - 结合异步 **TMA store** 指令，使前一个工作块的尾声写回、下一个工作块的序言预取以及主循环（mainloop）计算彼此流水重叠。

---

### Slide 28 · 持久化内核流水重叠时序与性能提升

![Slide 28：Work tile 1 与 Work tile 2 的序言、主循环与尾声重叠示意图](/assets/slides/lec19-flashattention/slide-28.jpg)

**持久化内核：隐藏序言与尾声（时序图）**（Persistent Kernels: Hiding Prologue & Epilogue）：

- **时序图解析**：
  - `Work tile 1` 依次经历 `Prologue: Load Q, first KV`（加载 $Q$ 与首批 $K, V$）→ `Mainloop`（主循环计算）→ `Epilogue: Write O, LSE`（写回输出 $O$ 与 LogSumExp 统计量）。
  - 在持久化内核调度下，当 `Work tile 1` 尚未结束 `Mainloop` 时，`Work tile 2` 的 `Prologue: Load Q, first KV` 便提前启动与之重叠；紧接着 `Work tile 2` 进入 `Mainloop` 时，`Work tile 1` 的 `Epilogue: Write O, LSE` 在后台通过异步 TMA store 同步写回，完全隐藏了块切换的空泡。
- **性能收益**：持久化内核将吞吐从 **670 TFLOPS 提升至 700 TFLOPS**。

---

### Slide 29 · 因果注意力负载均衡：问题设定

![Slide 29：两个 Batch 的下三角因果注意力矩阵与 3 个 SM 工人设定图](/assets/slides/lec19-flashattention/slide-29.jpg)

**负载均衡：因果注意力**（Load Balancing: Causal Attention）：

- **挑战**（Challenge）：不同工作块的计算量严重不均衡（Unequal work per tile）。
- **演示算例**（Example）：2 个批次（2 batches，图中左右两个 $4 \times 4$ 分块网格），3 个计算工人（3 workers / SMs）。
- **图示说明**：受因果掩码（causal mask）约束，每个批次仅左下三角的灰色块需要实际计算（上三角白色块直接跳过）。从第 1 行到第 4 行，各行包含的有效计算块数分别为 1、2、3、4 个，单批次共 10 块，两批次总计 20 个有效计算块。

---

### Slide 30 · 因果注意力朴素调度演示（T = 1）

![Slide 30：朴素顺序调度动画帧 T=1](/assets/slides/lec19-flashattention/slide-30.jpg)

**朴素顺序调度——时刻 $T = 1$**（2 个批次，3 个 SM 工人）：

- 按自上而下的默认顺序分配任务：
  - **SM 1**（橙色）领取 Batch 1 第 1 行（长度 1 块），完成第 1 块（1/1，该行结束）。
  - **SM 2**（蓝色）领取 Batch 1 第 2 行（长度 2 块），完成第 1 块（1/2）。
  - **SM 3**（绿色）领取 Batch 1 第 3 行（长度 3 块），完成第 1 块（1/3）。

---

### Slide 31 · 因果注意力朴素调度演示（T = 2）

![Slide 31：朴素顺序调度动画帧 T=2](/assets/slides/lec19-flashattention/slide-31.jpg)

**朴素顺序调度——时刻 $T = 2$**：

- **SM 1** 空闲后领取 Batch 1 第 4 行（最长的 4 块行），完成第 1 块（1/4）。
- **SM 2** 继续执行 Batch 1 第 2 行，完成第 2 块（2/2，该行结束）。
- **SM 3** 继续执行 Batch 1 第 3 行，完成第 2 块（2/3）。

---

### Slide 32 · 因果注意力朴素调度演示（T = 3）

![Slide 32：朴素顺序调度动画帧 T=3](/assets/slides/lec19-flashattention/slide-32.jpg)

**朴素顺序调度——时刻 $T = 3$**：

- **SM 1** 继续执行 Batch 1 第 4 行，完成第 2 块（2/4）。
- **SM 2** 空闲后跨入 Batch 2，领取 Batch 2 第 1 行（长度 1 块），完成第 1 块（1/1，该行结束）。
- **SM 3** 继续执行 Batch 1 第 3 行，完成第 3 块（3/3，该行结束）。

---

### Slide 33 · 因果注意力朴素调度演示（T = 4）

![Slide 33：朴素顺序调度动画帧 T=4](/assets/slides/lec19-flashattention/slide-33.jpg)

**朴素顺序调度——时刻 $T = 4$**：

- **SM 1** 继续执行 Batch 1 第 4 行，完成第 3 块（3/4）。
- **SM 2** 领取 Batch 2 第 2 行（长度 2 块），完成第 1 块（1/2）。
- **SM 3** 领取 Batch 2 第 3 行（长度 3 块），完成第 1 块（1/3）。

---

### Slide 34 · 因果注意力朴素调度演示（T = 5）

![Slide 34：朴素顺序调度动画帧 T=5](/assets/slides/lec19-flashattention/slide-34.jpg)

**朴素顺序调度——时刻 $T = 5$**：

- **SM 1** 完成 Batch 1 第 4 行的第 4 块（4/4，该行结束）。
- **SM 2** 完成 Batch 2 第 2 行的第 2 块（2/2，该行结束）。
- **SM 3** 完成 Batch 2 第 3 行的第 2 块（2/3）。

---

### Slide 35 · 因果注意力朴素调度演示（T = 6）

![Slide 35：朴素顺序调度动画帧 T=6](/assets/slides/lec19-flashattention/slide-35.jpg)

**朴素顺序调度——时刻 $T = 6$**：

- **SM 1** 领取最后剩余的 Batch 2 第 4 行（长达 4 块），完成第 1 块（1/4）。
- **SM 2** 此时已无新任务可领，进入**空闲等待**状态。
- **SM 3** 完成 Batch 2 第 3 行的第 3 块（3/3，该行结束）。

---

### Slide 36 · 因果注意力朴素调度演示（T = 7）

![Slide 36：朴素顺序调度动画帧 T=7](/assets/slides/lec19-flashattention/slide-36.jpg)

**朴素顺序调度——时刻 $T = 7$**：

- **SM 1** 继续独自处理 Batch 2 第 4 行，完成第 2 块（2/4）。
- **SM 2** 与 **SM 3** 均处于**空闲停滞**状态（严重长尾效应显现）。

---

### Slide 37 · 因果注意力朴素调度演示（T = 8）

![Slide 37：朴素顺序调度动画帧 T=8](/assets/slides/lec19-flashattention/slide-37.jpg)

**朴素顺序调度——时刻 $T = 8$**：

- **SM 1** 继续独自处理 Batch 2 第 4 行，完成第 3 块（3/4）。
- **SM 2** 与 **SM 3** 持续空转等待。

---

### Slide 38 · 因果注意力朴素调度结果总结（T = 9）

![Slide 38：朴素顺序调度完成图 T=9 与负载分布 9-5-6](/assets/slides/lec19-flashattention/slide-38.jpg)

**朴素顺序调度——时刻 $T = 9$（全部完成）**：

- **SM 1** 终于完成 Batch 2 第 4 行的最后 1 块（4/4），总耗时 **$T = 9$**。
- **负载分布**：`[9, 5, 6]` 块（SM 1 承担 9 块，SM 2 仅 5 块，SM 3 为 6 块）。
- **根因诊断**：在默认顺序下，**耗时最长的工作块总是被安排在最后才调度**（Work distribution: `[9, 5, 6]` blocks. Longest tile is always scheduled last!），导致末尾阶段大量 SM 闲置。右上角配以一只挤在小纸盒里的布偶猫表情包，幽默比喻负载不均的窘境。

---

### Slide 39 · 改进思路：最长处理时间优先调度（LPT）

![Slide 39：引入 Graham 1969 经典论文提出 LPT 调度思路](/assets/slides/lec19-flashattention/slide-39.jpg)

**负载均衡：因果注意力——LPT 调度理论依据**（Load Balancing: Causal Attention）：

- **挑战**：每个工作块的计算量不相等（Unequal work per tile）。
- **核心思路**（Idea）：采用**最长处理时间优先**（longest-processing-time-first, LPT）策略向计算工人分配任务。
- **经典文献配图**：引用 R. L. Graham 于 1969 年发表在 *SIAM Journal on Applied Mathematics*（Vol. 17, No. 2, March 1969）的开创性论文 ***Bounds on Multiprocessing Timing Anomalies***。引言指出：多处理器并行系统在看似自然的规则下可能出现反直觉的“时序异常”（例如增加处理器数量反而可能延长总执行时间），该论文系统分析了任务调度顺序对并行完工时间（makespan）的精确上界，确立了 LPT 调度的理论保证。

---

### Slide 40 · LPT 调度演示：初始状态

![Slide 40：LPT 调度演示初始状态（2 批次、3 工人）](/assets/slides/lec19-flashattention/slide-40.jpg)

**LPT 调度演示——初始状态**：

- 保持完全相同的因果注意力任务设定（2 个批次的下三角矩阵，共 20 个有效计算块，3 个 SM 工人），准备按照**从最长的行到最短的行**（4 块 → 3 块 → 2 块 → 1 块）的逆序进行派发。

---

### Slide 41 · LPT 调度演示（T = 1）

![Slide 41：LPT 调度动画帧 T=1](/assets/slides/lec19-flashattention/slide-41.jpg)

**LPT 调度——时刻 $T = 1$**：

- 优先派发最长的 3 个工作块：
  - **SM 1**（橙色）领取 Batch 1 第 4 行（长度 4 块），完成第 1 块（1/4）。
  - **SM 2**（蓝色）领取 Batch 2 第 4 行（长度 4 块），完成第 1 块（1/4）。
  - **SM 3**（绿色）领取 Batch 1 第 3 行（长度 3 块），完成第 1 块（1/3）。

---

### Slide 42 · LPT 调度演示（T = 2）

![Slide 42：LPT 调度动画帧 T=2](/assets/slides/lec19-flashattention/slide-42.jpg)

**LPT 调度——时刻 $T = 2$**：

- **SM 1** 继续处理 Batch 1 第 4 行，完成第 2 块（2/4）。
- **SM 2** 继续处理 Batch 2 第 4 行，完成第 2 块（2/4）。
- **SM 3** 继续处理 Batch 1 第 3 行，完成第 2 块（2/3）。

---

### Slide 43 · LPT 调度演示（T = 3）

![Slide 43：LPT 调度动画帧 T=3](/assets/slides/lec19-flashattention/slide-43.jpg)

**LPT 调度——时刻 $T = 3$**：

- **SM 1** 继续处理 Batch 1 第 4 行，完成第 3 块（3/4）。
- **SM 2** 继续处理 Batch 2 第 4 行，完成第 3 块（3/4）。
- **SM 3** 完成 Batch 1 第 3 行的第 3 块（3/3，该行结束）。

---

### Slide 44 · LPT 调度演示（T = 4）

![Slide 44：LPT 调度动画帧 T=4](/assets/slides/lec19-flashattention/slide-44.jpg)

**LPT 调度——时刻 $T = 4$**：

- **SM 1** 完成 Batch 1 第 4 行的第 4 块（4/4，该行结束）。
- **SM 2** 完成 Batch 2 第 4 行的第 4 块（4/4，该行结束）。
- **SM 3** 立即领取剩余最长的 Batch 2 第 3 行（长度 3 块），完成第 1 块（1/3）。

---

### Slide 45 · LPT 调度演示（T = 5）

![Slide 45：LPT 调度动画帧 T=5](/assets/slides/lec19-flashattention/slide-45.jpg)

**LPT 调度——时刻 $T = 5$**：

- **SM 1** 领取 Batch 1 第 2 行（长度 2 块），完成第 1 块（1/2）。
- **SM 2** 领取 Batch 2 第 2 行（长度 2 块），完成第 1 块（1/2）。
- **SM 3** 继续处理 Batch 2 第 3 行，完成第 2 块（2/3）。

---

### Slide 46 · LPT 调度演示（T = 6）

![Slide 46：LPT 调度动画帧 T=6](/assets/slides/lec19-flashattention/slide-46.jpg)

**LPT 调度——时刻 $T = 6$**：

- **SM 1** 完成 Batch 1 第 2 行的第 2 块（2/2，该行结束）。
- **SM 2** 完成 Batch 2 第 2 行的第 2 块（2/2，该行结束）。
- **SM 3** 完成 Batch 2 第 3 行的第 3 块（3/3，该行结束）。

---

### Slide 47 · LPT 调度结果对比（T = 7）

![Slide 47：LPT 调度完成图 T=7 与负载分布 7-7-6 对比 9-5-6](/assets/slides/lec19-flashattention/slide-47.jpg)

**LPT 调度——时刻 $T = 7$（全部完成）**：

- **SM 1** 领取并完成 Batch 1 第 1 行（1 块），**SM 2** 领取并完成 Batch 2 第 1 行（1 块），**SM 3** 在 $T = 6$ 完工，总完工时间由 $T = 9$ 缩短至 **$T = 7$**（缩短 22%）。
- **负载分布对比**：`[7, 7, 6]` vs. 之前的 `[9, 5, 6]`，达到了 20 块分给 3 个工人的理论最优均衡状态。右上角配以布偶猫舒适端坐于合适纸盒中的图片，与第 38 页形成鲜明对比。

---

### Slide 48 · LPT 调度的缓存注意事项与实测加速

![Slide 48：LPT 调度配合 L2 缓存重排将因果注意力提升至 730 TFLOPS](/assets/slides/lec19-flashattention/slide-48.jpg)

**负载均衡：因果注意力总结**（Load Balancing: Causal Attention）：

- **挑战**：各工作块计算量不均（Unequal work per tile）。
- **思路**：采用最长处理时间优先（LPT）策略分配工作块。
- **工程注意事项**（Caveat）：必须注意避免打穿 L2 缓存——需要配合 **L2 缓存重排**（L2 swizzling），确保并发执行的工作块尽量复用相同的 $K, V$ 缓存行（Take care to not spill L2 cache (using L2 swizzling)）。
- **实测性能收益**：因果注意力前向吞吐从 **670 TFLOPS 跃升至 730 TFLOPS**。

---

### Slide 49 · BF16 基准测试（头维度 128）：1.8–2.2 倍加速

![Slide 49：H100 80GB SXM5 上 BF16 头维度 128 非因果与因果注意力吞吐对比](/assets/slides/lec19-flashattention/slide-49.jpg)

**BF16 基准测试：1.8–2.2 倍加速**（BF16 Benchmark: 1.8-2.2x speedup）。测试平台：`H100 80GB SXM5`，头维度 `head dim = 128`，软件栈：`CUDA toolkit 12.8`、`Triton 3.1`、`cuDNN 9.6`。

- **左图：无因果掩码**（`Without causal mask`，单位：TFLOPs/s）：

| 实现方式 | 1K | 2K | 4K | 8K | 16K |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Standard attention | 100 | 119 | 133 | 139 | OOM |
| FlashAttention-2 | 337 | 354 | 363 | 367 | 368 |
| Triton | 382 | 422 | 441 | 451 | 449 |
| cuDNN | 607 | 665 | 692 | 704 | 708 |
| **FlashAttention-3** | **600** | **676** | **713** | **742** | **750** |

- **右图：带因果掩码**（`With causal mask`，单位：TFLOPs/s）：

| 实现方式 | 1K | 2K | 4K | 8K | 16K |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Standard attention | 31 | 34 | 35 | 35 | OOM |
| FlashAttention-2 | 255 | 295 | 318 | 330 | 336 |
| Triton | 277 | 336 | 377 | 403 | 421 |
| cuDNN | 445 | 537 | 602 | 633 | 655 |
| **FlashAttention-3** | **458** | **592** | **683** | **729** | **756** |

- **底部核心亮点**：因果注意力达到 **730–750 TFLOPS**，已几乎追平纯矩阵乘法（Matmul）的速度（Causal Attention 730-750 TFLOPS ≈ Matmul speed!）。

---

### Slide 50 · BF16 基准测试（头维度 256）：最高达 840 TFLOPS

![Slide 50：H100 80GB SXM5 上 BF16 头维度 256 吞吐对比，最高达 841 TFLOPs/s](/assets/slides/lec19-flashattention/slide-50.jpg)

**BF16 基准测试：最高可达 840 TFLOPS！**（BF16 Benchmark: Reach up to 840 TFLOPS!）。测试平台：`H100 80GB SXM5`，头维度 `head dim = 256`，软件栈：`CUDA toolkit 12.8`、`Triton 3.1`、`cuDNN 9.6`。

- **左图：无因果掩码**（`Without causal mask`，单位：TFLOPs/s）：

| 实现方式 | 1K | 2K | 4K | 8K | 16K |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FlashAttention-2 | 317 | 330 | 336 | 339 | 341 |
| cuDNN | 615 | 700 | 744 | 766 | 775 |
| **FlashAttention-3** | **657** | **750** | **798** | **827** | **841** |

- **右图：带因果掩码**（`With causal mask`，单位：TFLOPs/s）：

| 实现方式 | 1K | 2K | 4K | 8K | 16K |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FlashAttention-2 | 254 | 280 | 296 | 300 | 309 |
| cuDNN | 447 | 551 | 616 | 647 | 668 |
| **FlashAttention-3** | **474** | **622** | **727** | **789** | **823** |

更大的头维度提高了矩阵乘法相对 Softmax 的计算占比，使 FlashAttention-3 在 16K 序列长度下无掩码达到 **841 TFLOPs/s**、因果掩码达到 **823 TFLOPs/s**，显著领先 cuDNN 9.6 与 FlashAttention-2。

---

### Slide 51 · FP8 基准测试（头维度 256）：最高达 1.3 PFLOPS

![Slide 51：H100 80GB SXM5 上 FP8 头维度 256 吞吐对比，最高达 1276 TFLOPs/s](/assets/slides/lec19-flashattention/slide-51.jpg)

**FP8 基准测试：最高可达 1.3 PFLOPS！**（FP8 Benchmark: Up to 1.3 PFLOPS!）。测试平台：`H100 80GB SXM5`，头维度 `head dim = 256`，软件栈：`CUDA toolkit 12.8`、`Triton 3.1`、`cuDNN 9.6`。

- **左图：无因果掩码**（`Without causal mask`，单位：TFLOPs/s）：

| 实现方式 | 1K | 2K | 4K | 8K | 16K |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Triton | 664 | 766 | 854 | 897 | 903 |
| cuDNN | 878 | 1001 | 1087 | 1122 | 1139 |
| **FlashAttention-3** | **962** | **1125** | **1217** | **1259** | **1276** |

- **右图：带因果掩码**（`With causal mask`，单位：TFLOPs/s）：

| 实现方式 | 1K | 2K | 4K | 8K | 16K |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Triton | 425 | 520 | 591 | 628 | 663 |
| cuDNN | 449 | 768 | 1015 | 1056 | 1099 |
| **FlashAttention-3** | **646** | **865** | **1044** | **1156** | **1216** |

FlashAttention-3 在 FP8 精度下于 16K 长度达到 **1276 TFLOPs/s**（近 1.3 PFLOPS），带因果掩码亦高达 **1216 TFLOPs/s**，全面超越 Triton 3.1 与 cuDNN 9.6。

---

## 四、解码推理阶段优化

### Slide 52 · 章节过渡：解码推理优化

![Slide 52：课程大纲高亮第四部分解码推理优化](/assets/slides/lec19-flashattention/slide-52.jpg)

进入本讲第四部分（大纲红框高亮）：

- 背景：长序列、注意力与 GPU 内存
- FlashAttention：分块计算与重计算
- FlashAttention-3：面向 Hopper 架构优化
- **解码推理阶段优化**（Optimizations for Decoding Inference）
- 多头潜在注意力与 Blackwell

---

### Slide 53 · 解码推理的新旧优化：Flash-Decoding 切分 KV 序列

![Slide 53：Flash-Decoding 沿 KV 序列长度切分为 5 份并行计算的示意图](/assets/slides/lec19-flashattention/slide-53.jpg)

**解码推理优化：旧方案与新演进**（Optimizations for Decoding Inference: Old and New）：

- **解码阶段特征**：在自回归解码（decoding）阶段，查询长度（query length）极短（通常仅几个 token），而历史上下文长度（context length）很长（例如 `128k`）。若仍仅按批次与注意力头并行，GPU 上的大量 SM 将因并行任务数不足而严重闲置。
- **沿用自 FA-2 的技术——Flash-Decoding**：沿 KV 序列长度维度将超长的 `Keys` 与 `Values` 切分为多个分片（图示将长 KV 条均匀切分为 `Split 1/5` 至 `Split 5/5` 五个分段，每个分段独立与短小的 `Queries` 计算局部注意力与 LSE，最后再归约合并为 `Output`），以产生足够的并行任务填满 GPU 算力与显存带宽（From FA-2, have Flash Decoding: split along the KV sequence length to occupy the GPU with enough work）。

---

### Slide 54 · GQA 打包：将多个查询头打包填满 WGMMA 块

![Slide 54：未打包 64×128 Query Tile 严重浪费与 GQA 打包 16 个查询头填满对比图](/assets/slides/lec19-flashattention/slide-54.jpg)

**GQA 打包：为每个 KV 头同时计算多个查询头**（GQA Packing: compute for multiple query heads per KV head）：

- **硬件约束与浪费**：Hopper 的 WGMMA 矩阵乘法指令在 $M$ 维度上的最小块宽为 **64**。在短查询长度场景下，绝大部分算力被白白浪费！（WGMMA tile is 64 wide in the M dimension. This is wasted for short query length!）
- **核心解法**：在多查询注意力（MQA）与分组查询注意力（GQA）中，多个查询头共享同一组 KV 头，因此可以将多个查询头沿 $M$ 维度打包进同一个 WGMMA 计算块中。
- **图示直观对比**：
  - **左图**（`Unpacked 64x128 Query Tile for a single head (4 query tokens)`）：单个查询头仅有 4 个 query token，仅占 64 行中的顶部 4 行（紫色细条），其余 60 行（白色斜线区域，占比 93.75%）全部空置浪费。
  - **右图**（`Packed 64x128 Query Tile (16 query heads, 4 query tokens)`）：将共享同一 KV 头的 16 个查询头（每头 4 个 token）打包到一起，$16 \times 4 = 64$ 行，**100% 填满**整个 `64×128` 的 WGMMA tile。
- **从 FA-2 到 FA-3 的演进**：
  - FlashAttention-2 仅针对**单个 query token**（`seqlen_q = 1`）的情况通过简单张量重塑（simple reshape）实现了该技巧。
  - FlashAttention-3 将其推广到更复杂的**任意查询长度**（arbitrary query length，如投机解码或短前缀推理场景）。
  - 同时也有益于部分存在块量化效应（tile quantization effects）的计算密集型场景。

---

### Slide 55 · MQA 解码延迟基准测试（BF16，越低越好）

![Slide 55：H100 PCIe 上 MQA-16（查询长度 4）解码延迟对比，FA-3 延迟降低超过 6 倍](/assets/slides/lec19-flashattention/slide-55.jpg)

**MQA 的 BF16 解码基准测试——越低越好！**（BF16 Decode Benchmark for MQA. Lower is better!）。测试配置：`BF16 Attention`，头维度 `head dim = 128`，硬件 `H100 80GB PCIe`，`MQA 16`（16 个查询头共享 1 个 KV 头），查询序列长度 `query sequence length = 4`。

- **延迟实测对比表**（单位：微秒 `us`，横轴为 `(Context length, Batch size)` 组合，保持总 token 数为 256k）：

| `(Context length, Batch size)` | FlashAttention-2（`us`） | FlashAttention-3（`us`） | 加速比 |
| :--- | :---: | :---: | :---: |
| `(1k, 256)` | 658 | **93** | **7.08×** |
| `(2k, 128)` | 612 | **98** | **6.24×** |
| `(4k, 64)` | 568 | **85** | **6.68×** |
| `(8k, 32)` | 561 | **86** | **6.52×** |
| `(16k, 16)` | 568 | **88** | **6.45×** |
| `(32k, 8)` | 570 | **86** | **6.63×** |
| `(64k, 4)` | 572 | **87** | **6.57×** |
| `(128k, 2)` | 566 | **88** | **6.43×** |

借助 GQA 打包与 Hopper 异步优化，FlashAttention-3 在全跨度上下文配置下均实现了 **6.2×–7.1×** 的端到端解码延迟压缩。

---

## 五、多头潜在注意力（MLA）与 Blackwell 架构优化

### Slide 56 · 章节过渡：MLA 与 Blackwell 架构

![Slide 56：课程大纲高亮第五部分 MLA 与 Blackwell](/assets/slides/lec19-flashattention/slide-56.jpg)

进入本讲第五部分（大纲红框高亮）：

- 背景：长序列、注意力与 GPU 内存
- FlashAttention：分块计算与重计算
- FlashAttention-3：面向 Hopper 架构优化
- 解码推理优化
- **多头潜在注意力与 Blackwell**（Multi-head Latent Attention and Blackwell）

---

### Slide 57 · 多头潜在注意力（MLA）：大头维度下的 Warp 角色特化

![Slide 57：DeepSeek MLA 576/512 大头维度下 WG1 与 WG2 非对称分工与寄存器分配图](/assets/slides/lec19-flashattention/slide-57.jpg)

**多头潜在注意力（MLA）：面向大头维度的 Warp 角色特化**（Multi-head Latent Attention (MLA): Warp specialization for large head dim）：

- **硬件瓶颈**：DeepSeek 提出的 MLA 架构具有极大的注意力头维度（$Q, K$ 维度高达 **576**，$V$ 维度高达 **512**）。如果沿用标准切分方式，单线程所需的累加器寄存器数量将超出 GPU 寄存器文件上限（Standard splitting doesn't have enough registers!）。
- **非对称 Warp 角色特化方案**（图示配色区分）：
  - **WG1**（蓝色，每线程分配 **160 个累加器寄存器**）：同时负责计算 `QK Matmul`（尺寸 `64 × 64`）以及 `PV Matmul` 的左半部分（尺寸 `64 × 256`）。
  - **WG2**（绿色，每线程分配 **128 个累加器寄存器**）：仅负责计算 `PV Matmul` 的右半部分（尺寸 `64 × 256`）。
  - 两个线程束组联手拼出完整的 $512$ 维 $V$ 输出，同时通过非对称寄存器预算（`setmaxnreg` 动态调配）避免寄存器溢出（register spilling）。

---

### Slide 58 · MLA 解码性能基准测试：超越 FlashMLA

![Slide 58：H100 80GB SXM5 上 MLA 解码速度对比，FA-3 最高达 646 TFLOPs/s](/assets/slides/lec19-flashattention/slide-58.jpg)

**多头潜在注意力（MLA）：大头维度 Warp 角色特化实测性能**（Multi-head Latent Attention (MLA): Warp specialization for large head dim）。测试配置：`MLA decoding speed`，`batch = 128`，`query heads = 128`，硬件 `H100 80GB SXM5`。

- **解码吞吐实测对比表**（单位：TFLOPs/s；原图图例拼作 `DeekSeek FlashMLA`）：

| 序列长度（Sequence length） | DeepSeek FlashMLA | **FlashAttention-3** |
| :--- | :---: | :---: |
| 1K | 360 | **431** |
| 2K | 459 | **521** |
| 4K | 521 | **582** |
| 8K | 545 | **616** |
| 16K | 568 | **631** |
| 32K | 573 | **637** |
| 64K | 569 | **643** |
| 128K | 568 | **646** |

- **底部关键洞察**：得益于 MLA 极高的查询头与潜在 KV 共享比例（128 个查询头复用同一份压缩 KV 潜向量），**即便在 `seqlen_q = 1`（单步仅解码 1 个 token）时，计算强度也已经进入计算受限（compute-bound）区间！**（Even `seqlen_q = 1` (decoding 1 token) already hits compute-bound regime!）

---

### Slide 59 · Blackwell 架构新 SASS 指令：缓解指令发射压力

![Slide 59：Blackwell 架构 FADD2/FMUL2/FFMA2 与 FMNMX3 新指令说明](/assets/slides/lec19-flashattention/slide-59.jpg)

**Blackwell 的全新 SASS 指令：降低指令发射压力**（Blackwell's new SASS instructions: Reducing issuing pressure）：

- **挑战**（Challenge）：每个 SM 每周期最多发射 **4 条指令**，但浮点乘加（FMA）硬件峰值吞吐达到 **128 ops/cycle**（单条 32 线程 warp 指令执行 32 个标量操作，4 条恰好 128）。这意味着几乎每一条发射的指令都必须是 FMA 才能打满峰值吞吐，任何辅助指令都会挤占发射槽位。
- **应对方案：利用 Blackwell 新增指令**（Approach: New instructions）：
  - **双路浮点指令** `FADD2`、`FMUL2`、`FFMA2`：单条指令执行 **2 组浮点运算**（每周期等效发射能力翻倍）：
    - 可通过 PTX 指令（`add.f32x2`、`mul.f32x2`、`fma.f32x2`）调用；
    - 也可通过 CUDA 内建函数（`__fadd2_rn`、`__fmul2_rn`、`__ffma2_rn`）直接调用。
  - **三输入浮点最大值指令** `FMNMX3`：单条指令求 3 个浮点数的最大值，显著减少 Softmax 归约阶段的总指令数：
    - 虽无直接显式内建函数，但当代码写作 `fmax(a, fmax(b, c))` 时，编译器会自动将其融合生成 `FMNMX3`。
- **参考代码**：CUTLASS 团队 Example 77（`https://github.com/NVIDIA/cutlass/tree/main/examples/77_blackwell_fmha`）。

---

### Slide 60 · Blackwell 上的异步调度：再次启用乒乓流水

![Slide 60：Blackwell B200 上 UMMA（512 周期）与 MUFU.EX2（1024 周期）乒乓流水时序图](/assets/slides/lec19-flashattention/slide-60.jpg)

**Blackwell 上的异步调度：再次启用乒乓流水**（Asynchrony on Blackwell: Pingpong (again)）：

- **量化算例**（Example）：头维度 `headdim = 128`，分块大小 `block size = 128 × 128`，硬件平台 **B200**：
  - `BF16 UMMA`（Blackwell 第五代 Tensor Core 统一矩阵指令）：吞吐翻倍至 `8192 FLOPS/cycle` → 单次 GEMM 仅耗时 **512 cycles**。
  - `MUFU.EX2`（SFU 指数指令）：吞吐仍维持 `16 OPS/cycle` → 耗时仍为 **1024 cycles**。
  - 此时单个 Softmax 的耗时恰好等于**两次**矩阵乘法（$O = P \cdot V$ 与下轮 $S = Q \cdot K$）的耗时之和！
- **时序图解析**（将 $Q$ 切分为上下两半 $Q^H$ 与 $Q^L$，交错喂给 Tensor Cores 与 MUFU）：
  1. 起始阶段：Tensor Cores 先用 512 周期计算 $S_0^H = Q^H \cdot K_0$；随后在 MUFU 用 1024 周期计算 $P_0^H = \mathrm{softmax}(S_0^H)$ 的同时，Tensor Cores 用 512 周期计算下半块 $S_0^L = Q^L \cdot K_0$。
  2. 稳态流水：
     - MUFU 执行 $P_0^L = \mathrm{softmax}(S_0^L)$（1024 周期）↔ 上方 Tensor Cores 连续执行 $O^H = P_0^H \cdot V_0$（512 周期）+ $S_1^H = Q^H \cdot K_1$（512 周期），耗时完美对齐 1024 周期！
     - MUFU 执行 $P_1^H = \mathrm{softmax}(S_1^H)$（1024 周期）↔ 下方 Tensor Cores 连续执行 $O^L = P_0^L \cdot V_0$（512 周期）+ $S_1^L = Q^L \cdot K_1$（512 周期），再度完美对齐！
     - 下一节拍：MUFU 执行 $P_1^L = \mathrm{softmax}(S_1^L)$ ↔ 上方 Tensor Cores 执行 $O^H = P_1^H \cdot V_1$ + $S_2^H = Q^H \cdot K_2$，如此循环往复，令 MUFU 与 Tensor Cores 双双实现近 100% 满载。
- 右上角配以猫咪打乒乓球的经典趣图，呼应标题中的“Pingpong (again)”。
- **参考代码**：CUTLASS 团队 Example 77（`https://github.com/NVIDIA/cutlass/tree/main/examples/77_blackwell_fmha`）。

---

### Slide 61 · 本讲总结：FlashAttention 核心要点与代码仓库

![Slide 61：FlashAttention 全讲核心要点总结与官方开源代码链接](/assets/slides/lec19-flashattention/slide-61.jpg)

**总结——FlashAttention**（Summary – FlashAttention）：

- **定位**：面向现代硬件深度优化的快速、精确注意力算法（Fast and accurate attention optimized for modern hardware）。
- **核心算法思想**：**异步执行**（asynchrony）与**低精度计算**（low-precision）：
  - 面向因果注意力：结合**持久化内核**（Persistent kernels）与 **LPT 负载均衡调度**（LPT scheduling for causal attention）。
  - 面向推理场景：结合 **KV 序列切分**（Flash-Decoding）与 **GQA 打包**（GQA packing）。
- **最终收益**（Upshot）：实现更快的模型训练，并赋能模型在更长序列上取得更优质量（faster training, better models with longer sequences）。
- **开源代码地址**（Code）：
  - `https://github.com/Dao-AILab/flash-attention`
  - `https://github.com/NVIDIA/cutlass/tree/main/examples/77_blackwell_fmha`

---

### Slide 62 · 下讲预习文献

![Slide 62：下一讲预习论文 PagedAttention（SOSP 2023）](/assets/slides/lec19-flashattention/slide-62.jpg)

**下讲阅读材料**（Reading for Next Lecture）：

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. ***Efficient Memory Management for Large Language Model Serving with PagedAttention***. SOSP 2023.
