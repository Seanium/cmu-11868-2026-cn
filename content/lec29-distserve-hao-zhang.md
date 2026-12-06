本讲为 UCSD 教授 Hao Zhang 的客座讲座，系统阐述面向有效吞吐量（Goodput）优化的大语言模型预填充-解码分离（Prefill-Decode Disaggregation）架构。内容从 LLM 推理服务的计算与访存特征出发，逐步解析连续批处理（Continuous Batching）的逐轮调度机制及其在服务级别目标（SLO）约束下引发的阶段干扰与并行耦合问题，随后深入剖析 DistServe 的 $X\text{P}Y\text{D}$ 集群放置算法、KV Cache 迁移实现与源码架构，并延伸至 LMCache、DeepSeek-V3 推理部署及 NVIDIA Dynamo 等工业界前沿系统。

## 一、大语言模型推理服务基础（LLM Serving）

### Slide 01 · 讲座主题：面向有效吞吐量优化的 Prefill 与 Decode 分离式 LLM 服务

![Slide 01：课程标题与主讲人信息](/assets/slides/lec29-distserve-hao-zhang/slide-01.jpg)

- **讲座标题**：Disaggregating prefill and decode for goodput-optimized LLM serving（面向有效吞吐量优化的预填充与解码分离式大语言模型服务）。
- **主讲人**：Hao Zhang（加州大学圣迭戈分校，UCSD）。

---

### Slide 02 · 讲座议程总览

![Slide 02：本讲五大核心议题总览](/assets/slides/lec29-distserve-hao-zhang/slide-02.jpg)

本讲共包含五个核心部分：

1. **LLM 服务基础**（LLM Serving）
2. **连续批处理**（Continuous Batching）
3. **预填充与解码分离架构**（Disaggregated prefill and decode）
4. **DistServe / Dynamo：核心设计与实现**（DistServe/Dynamo: Key Design and Implementations）
5. **基于分离架构的系统与模型**（Systems and Models based on Disaggregation）

---

### Slide 03 · 大语言模型时代：典型应用场景与 GPU 算力底座

![Slide 03：LLM 驱动的五大应用场景与底层 GPU 集群示意图](/assets/slides/lec29-distserve-hao-zhang/slide-03.jpg)

- **标题**：大语言模型时代（The era of Large Language Models, LLMs）。
- **图示解析**：
  - 中心为 **LLM** 模型引擎，向外辐射出五大核心应用场景：
    - **对话交互**（Chatting，代表产品：ChatGPT）
    - **辅助编程**（Programming，代表产品：GitHub Copilot）
    - **业务运营自动化**（BizOps）
    - **内容创作**（Content creation）
    - **开发者工具**（Dev tools）
  - 底部以红色标注 **由 GPU 提供服务支撑**（Served by GPUs），并展示两张典型 GPU 硬件图（左侧为 PCIe 加速卡形态，右侧为高集成度数据中心 GPU 封装形态）。

---

### Slide 04 · 当下主流 LLM 服务系统的核心优化目标：吞吐量

![Slide 04：主流 LLM 推理框架与 vLLM 吞吐量基准对比图](/assets/slides/lec29-distserve-hao-zhang/slide-04.jpg)

- **核心论点**：当前的 LLM 服务系统普遍围绕**吞吐量**（Throughput）进行优化（LLM System Today Optimize Throughput）。
- **图示解析**：
  - **左侧**：列举业界代表性推理服务系统与生态图标，包括 **vLLM**、**Hugging Face**、**DeepSpeed MII** 与 **NVIDIA**。
  - **右侧**：引用 vLLM 官方技术博客的性能基准图《Beyond State-of-the-art Performance》：
    - 重点高亮两项吞吐量指标：**相比 Hugging Face（HF）提升高达 24 倍吞吐量**（24x higher throughput compared to HF）以及 **相比 TGI 提升高达 3.5 倍吞吐量**（3.5x higher throughput than TGI）。
    - 实验方法说明：从 ShareGPT 数据集采样请求的输入/输出长度。在单输出补全（one output completion）场景下，vLLM 相比 HF 取得 14x–24x 吞吐量提升，相比 TGI 取得 2.2x–2.5x 吞吐量提升。
    - 柱状图对比（纵轴为吞吐量 Throughput，单位 `req/min`）：
      - **LLaMA-13B，A100-40GB**：HF 为 `6.4`，TGI 为 `61.8`，vLLM 显著领先。
      - **LLaMA-7B，A10G**：HF 为 `8.3`，TGI 为 `50.4`，vLLM 显著领先。

---

### Slide 05 · LLM 的自回归推理过程

![Slide 05：LLM 逐 token 自回归前向推理流程图](/assets/slides/lec29-distserve-hao-zhang/slide-05.jpg)

- **图示解析**（Inference process of LLMs）：
  - **第 1 步（输入提示词处理）**：将完整输入序列 `Artificial | Intelligence | is` 送入模型，依次经过 `Layer 1` 至 `Layer N` 计算，输出首个生成 token `the`。
  - **第 2 步（自回归迭代）**：将上一步生成的 `the` 作为本步输入送入 `Layer 1` 至 `Layer N`，输出下一个 token `future`。
  - **第 3 步（继续生成）**：将 `future` 作为输入送入 `Layer 1` 至 `Layer N`，输出 `of`。
- **终止条件**：上述循环不断重复，直到生成序列满足以下任一条件（Repeat until the sequence）：
  - 达到预设的最大序列长度（例如 `2048` tokens）；
  - 生成特定结束标记（例如 `<|end of sequence|>`）。

---

### Slide 06 · 生成式 LLM 推理：自回归解码与 KV Cache

![Slide 06：预填充阶段、解码阶段与 KV Cache 核心概念](/assets/slides/lec29-distserve-hao-zhang/slide-06.jpg)

- **预填充阶段**（Pre-filling phase，第 0 次迭代）：
  - 一次性并行处理所有输入 token（Process all input tokens at once）。
- **解码阶段**（Decoding phase，其余所有迭代）：
  - 每次迭代仅处理上一步生成的单个新 token（Process a single token generated from previous iteration）。
- **键值缓存**（Key-value cache）：
  - 保存历史注意力层计算出的 Key 与 Value 张量供后续迭代复用，从而避免重复计算（Save attention keys and values for the following iterations to avoid recomputation）。
  - 备注：Woosuk Kwon 已在上一讲（PagedAttention）中详细讲授了 KV Cache 机制。

---

### Slide 07 · 服务（Serving）与推理（Inference）的本质区别

![Slide 07：大规模在线服务与低并发离线推理的场景对比](/assets/slides/lec29-distserve-hao-zhang/slide-07.jpg)

本页从批大小 $b$ 与流量形态两个维度区分 **Serving** 与 **Inference**：

| 维度 | Serving（在线服务，左侧） | Inference（单次/离线推理，右侧） |
| :--- | :--- | :--- |
| **批大小特征** | **大批量**（large $b$，多用户并发图标） | **单请求或极小批量**（$b \to 1$，单用户图标） |
| **请求与流量特征** | 海量并发请求、在线实时流量（many requests, online traffic） | 少量请求、低并发或离线流量（fewer requests, low/offline traffic） |
| **核心优化目标** | 强调**单次查询成本**（emphasize cost-per-query） | 强调**端到端延迟**（emphasize latency） |

---

### Slide 08 · LLM 在线服务的核心挑战

![Slide 08：大批量在线服务场景下的吞吐量与成本等价目标](/assets/slides/lec29-distserve-hao-zhang/slide-08.jpg)

- **场景前提**：右上角标注 **large $b$**（多用户高并发服务场景）。
- **核心挑战**（Challenge）：如何在高效服务海量用户请求的同时，最小化资金成本（How to efficiently serve many users requests while minimizing the \$ cost）。
- **等价优化目标**：
  - $=$ 最大化**吞吐量**（max **throughput**，原页红色高亮）
  - $=$ 最小化 **GPU 使用数量**（min #GPU used）
  - $=$ 最大化 **GPU 利用率**（max GPU utilization）

---

### Slide 09 · 回顾：典型大语言模型单层架构与张量维度

![Slide 09：现代 LLaMA 类 Transformer 层的多头注意力与 SwiGLU FFN 张量维度图](/assets/slides/lec29-distserve-hao-zhang/slide-09.jpg)

本页以现代 Transformer 单层（RMSNorm + Self-Attention + SwiGLU FFN）为例，给出精确的权重与激活张量形状（其中 $b$ 为批大小，$s$ 为序列长度，$h$ 为隐藏层维度，$n$ 为注意力头数，$d$ 为单头维度，$i$ 为 FFN 中间层维度）：

- **左侧：多头自注意力子层（Self-Attention）**：
  1. **RMS Norm**：权重 $W_{\text{RMS1}}$ 形状为 $(h,)$，输出激活形状为 $(b, s, h)$。
  2. **QKV 线性投影**：分别乘以权重 $W_Q, W_K, W_V$，各自形状为 $(h, n, d)$，得到张量 $Q, K, V$，形状均为 $(b, s, n, d)$。
  3. **缩放点积注意力**：计算 $\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)$，得到注意力分数矩阵，形状为 $(b, n, s, s)$。
  4. **加权求和（Multiply $V$）**：与形状为 $(b, s, n, d)$ 的 $V$ 相乘，输出形状为 $(b, s, n, d)$。
  5. **输出投影（Output）**：乘以权重 $W_{\text{Output}}$（形状 $(h, h)$），得到形状为 $(b, s, h)$ 的输出张量。
- **右侧：前馈网络子层（SwiGLU FFN）**：
  1. **RMS Norm**：权重 $W_{\text{RMS2}}$ 形状为 $(h,)$，输出激活形状为 $(b, s, h)$。
  2. **门控与升维投影**：并行乘以 $W_{\text{gate}}$（形状 $(h, i)$）和 $W_{\text{up}}$（形状 $(h, i)$），得到 `gate` 与 `up` 张量，形状均为 $(b, s, i)$。
  3. **SwiGLU 激活**：逐元素门控融合，输出形状仍为 $(b, s, i)$。
  4. **降维投影（Down）**：乘以权重 $W_{\text{down}}$（形状 $(i, h)$），还原为形状 $(b, s, h)$ 的隐藏状态。

---

### Slide 10 · 回顾：LLM 推理的计算、访存与通信特征

![Slide 10：Transformer 单层推理的计算、访存、通信特征及思考问题](/assets/slides/lec29-distserve-hao-zhang/slide-10.jpg)

结合上方单层架构图，LLM 推理系统呈现出三大维度特征：

- **计算（Compute）**：
  - **Prefill 阶段**：包含注意力计算与大规模通用矩阵乘（large GEMM），计算形态与模型训练阶段基本一致（mostly same with training）。
  - **Decode 阶段**：每步仅输入单个 token（$s = 1$），线性层中的矩阵乘（GEMM）退化为矩阵-向量乘（GEMV）。
- **显存（Memory）**：
  - **新增要素**：KV Cache 成为推理阶段特有的动态显存占用。
- **通信（Communication）**：
  - 分布式并行通信模式与训练阶段基本一致（mostly same with training）。
- **核心设问**（红色高亮）：**批大小 $b$ 如何改变上述计算与访存图景？**（Q: how batch size $b$ changes the picture?）

---

### Slide 11 · 本讲切入点：批大小 $b$ 对推理特征的影响

![Slide 11：明确本讲核心关注点为批大小 b 对推理性能图景的影响](/assets/slides/lec29-distserve-hao-zhang/slide-11.jpg)

本页延续 Slide 10 的架构图与计算/显存/通信特征总结，将右下角红色提问进一步聚焦为本讲的核心研究主线：

- **计算**：Prefill 为注意力与大 GEMM（与训练类似）；Decode 阶段 $s = 1$，GEMM 退化为 GEMV。
- **显存**：新增 KV Cache。
- **通信**：与训练基本相同。
- **核心聚焦**（红色高亮）：**我们的关注点在于——批大小 $b$ 如何改变整个图景？**（Our focus: how batch size $b$ changes the picture?）

---

### Slide 12 · 大批量服务场景下的潜在瓶颈

![Slide 12：大批量服务在 Prefill 批处理、Decode 不定长与 KV Cache 显存上的瓶颈](/assets/slides/lec29-distserve-hao-zhang/slide-12.jpg)

在右上角 **large $b$** 的高并发在线服务场景下，上述架构暴露出三类关键瓶颈：

- **计算瓶颈（Compute）**：
  - **Prefill 阶段**：不同用户提示词具有**不同的输入长度**（different length），如何将变长输入高效组成一个批次？（Different prompts have different length: how to batch?）
  - **Decode 阶段**：不同提示词将生成**不同且事先未知数量的输出 token**（different, unknown #generated tokens），导致同一批次内请求完成时间参差不齐。
- **显存瓶颈（Memory）**：
  - **新增压力**：KV Cache 总容量随批大小 $b$ 线性增长（KV cache size grows with $b$），成为制约最大并发度的核心瓶颈。
  - **已有解法**（绿色高亮）：**PagedAttention**（通过分页虚拟显存管理消除 KV Cache 碎片）。

---

## 二、连续批处理（Continuous Batching）

### Slide 13 · 议程推进：进入连续批处理

![Slide 13：议程页，已完成 LLM Serving，进入 Continuous Batching](/assets/slides/lec29-distserve-hao-zhang/slide-13.jpg)

已完成第一部分（黑色显示），接下来进入第二部分：

- **LLM Serving**（已完成）
- **Continuous Batching**（即将展开）
- Disaggregated prefill and decode
- DistServe/Dynamo: Key Design and Implementations
- Systems and Models based on Disaggregation

---

### Slide 14 · 单个请求的 LLM 解码时间线

![Slide 14：单条序列从 Prefill 到逐轮 Decode 直至生成 END 标记的时间线手绘图](/assets/slides/lec29-distserve-hao-zhang/slide-14.jpg)

- **图示解析**（LLM Decoding Timeline）：
  - 横轴表示序列的 token 槽位 $T_1, T_2, \dots, T_8$；纵轴箭头向下表示**生成迭代轮次**（Generation Iteration）。
  - **第 0 行**：初始空状态。
  - **第 1 行（Prefill）**：一次性填充 3 个黄色输入提示词 token（$T_1, T_2, T_3$）。
  - **第 2–4 行（Decode）**：每次迭代自回归追加 1 个蓝色输出 token，依次占据 $T_4$、$T_5$、$T_6$。
  - **第 5 行（终止）**：在第 7 个位置 $T_7$ 生成红色 `END` 结束标记，解码结束，剩余槽位 $T_8$ 未使用。

---

### Slide 15 · 静态批处理请求以提升 GPU 性能及其缺陷

![Slide 15：4 条请求采用静态批处理导致 GPU 空转气泡的手绘对比图](/assets/slides/lec29-distserve-hao-zhang/slide-15.jpg)

- **图示解析**（Batching Requests to Improve GPU Performance）：
  - 图中同时批处理 4 条序列 $S_1, S_2, S_3, S_4$，横轴为 $T_1 \dots T_8$：
    - **左图（初始阶段）**：各序列提示词长度（黄色）各异，完成预填充并生成首个蓝色 token：$S_1$ 有 3 个黄色 + $T_4$ 蓝色，$S_2$ 有 2 个黄色 + $T_3$ 蓝色，$S_3$ 有 3 个黄色 + $T_4$ 蓝色，$S_4$ 有 4 个黄色 + $T_5$ 蓝色。
    - **右图（静态批处理执行完毕）**：$S_3$ 在 $T_5$ 率先生成 `END`，$S_1$ 在 $T_6$ 生成 `END`，$S_4$ 在 $T_7$ 生成 `END`，而 $S_2$ 一直运行到 $T_8$ 才结束。其余三条序列提前结束后留下大量空白格，GPU 槽位被迫空等最长序列 $S_2$ 完成。
- **静态批处理的问题**（Issues with static batching）：
  - 不同请求可能在不同的迭代轮次完成（Requests may complete at different iterations）；
  - 造成大量空闲 GPU 计算周期（Idle GPU cycles）；
  - 新到达的请求无法立即开始执行，必须等待整批结束（New requests cannot start immediately）。

---

### Slide 16 · 连续批处理（Continuous Batching）

![Slide 16：Orca 迭代级连续批处理立即填补已完成序列空槽的手绘图](/assets/slides/lec29-distserve-hao-zhang/slide-16.jpg)

- **图示解析**：
  - **左图**：与 Slide 15 相同的 4 条初始序列 $S_1 \dots S_4$。
  - **右图（连续批处理）**：改为**迭代级调度**（iteration-level scheduling）。只要批次中任意序列生成红色 `END` 结束，下一轮迭代立即从等待队列接入新请求填补空槽：
    - $S_3$ 在 $T_5$ 结束后，新请求 $S_5$ 立即在 $T_6, T_7$ 执行预填充（黄色），并在 $T_8$ 生成首个解码 token（蓝色）；
    - $S_1$ 在 $T_6$ 结束后，新请求 $S_6$ 立即在 $T_7, T_8$ 进入执行（黄色）；
    - $S_4$ 在 $T_7$ 结束后，新请求 $S_7$ 立即在 $T_8$ 进入执行（黄色）。
- **核心收益**（Benefits）：
  - 显著提高 **GPU 利用率**（Higher GPU utilization）；
  - 新到达请求可**立即开始执行**（New requests can start immediately），大幅降低排队延迟。
- **文献来源**：*Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI'22。

---

### Slide 17 · 连续批处理逐步演练（1）：接收新请求 R1 与 R2

![Slide 17：CPU 请求池接收到 R1 与 R2，GPU 执行引擎尚处于空闲状态](/assets/slides/lec29-distserve-hao-zhang/slide-17.jpg)

- **当前步骤**：系统接收到两条新请求 R1 与 R2（Receives two new requests R1 and R2）。
- **系统状态图示**：
  - **左侧——请求池（Request Pool，位于 CPU）**：暂存新到达的两条请求：
    - `R1: optimizing ML systems`
    - `R2: LLM serving is`
  - **右侧——执行引擎（Execution Engine，位于 GPU）**：配置最大服务批大小为 3（Maximum serving batch size = 3），当前为空。

---

### Slide 18 · 连续批处理逐步演练（2）：第 1 轮迭代开始处理 R1 与 R2

![Slide 18：R1 与 R2 被调度至 GPU 执行引擎开始 Iteration 1](/assets/slides/lec29-distserve-hao-zhang/slide-18.jpg)

- **当前步骤**：第 1 轮迭代（Iteration 1）：调度并处理 R1 与 R2（Iteration 1: decode R1 and R2，注：对新请求而言首轮即执行预填充并产出首个输出 token）。
- **系统状态图示**：
  - **CPU 请求池**：已清空。
  - **GPU 执行引擎**（最大批大小 = 3）：装入 `R1: optimizing ML systems` 与 `R2: LLM serving is`，右侧循环图标指示当前处于 **Iteration 1**，尚余 1 个空闲槽位。

---

### Slide 19 · 连续批处理逐步演练（3）：追问——如何批处理变长预填充？

![Slide 19：对照 Transformer 计算图追问如何对变长输入 R1 与 R2 进行批处理](/assets/slides/lec29-distserve-hao-zhang/slide-19.jpg)

- **当前步骤**：第 1 轮迭代处理 R1 与 R2。
- **图示解析**：
  - 左侧再次展示 Transformer 单层张量维度图（含 $(b, s, h)$ 与 $(b, n, s, s)$ 等形状）；
  - 右侧 GPU 执行引擎用红色方框同时圈出 `R1: optimizing ML systems` 与 `R2: LLM serving is`，并以红色醒目提问：**Q: How to batch these?**（如何将这两条长度不同的序列合批计算？）。
- **核心工程洞察**：R1 与 R2 的输入 token 长度 $s$ 不同，若强行拼接为规整三维张量 $(b, s, h)$ 需要大量无效填充（padding）；实际上，RMSNorm、线性投影（$W_Q, W_K, W_V, W_{\text{Output}}$）与 FFN 都是逐 token 独立运算，可将所有序列的 token 沿 token 维展平拼接为 $(\sum s_i, h)$ 直接执行高效大矩阵乘（GEMM），仅在 Attention 算子内按各自序列边界分别计算（即 Orca 提出的选择性批处理 / ragged batching）。

---

### Slide 20 · 连续批处理逐步演练（4）：接收 R3 并完成 R1、R2 首轮生成

![Slide 20：R1 与 R2 分别生成首个新 token，同时新请求 R3 到达 CPU 请求池](/assets/slides/lec29-distserve-hao-zhang/slide-20.jpg)

- **当前步骤**：接收到新请求 R3；同时完成 R1 与 R2 在第 1 轮的推理计算（Receive a new request R3; finish decoding R1 and R2）。
- **系统状态图示**：
  - **CPU 请求池**：新到达 `R3: A man`。
  - **GPU 执行引擎（Iteration 1 结束）**：
    - `R1: optimizing ML systems requires`（黄色高亮新生成 token `requires`）
    - `R2: LLM serving is critical.`（黄色高亮新生成 token `critical.`）

---

### Slide 21 · 连续批处理逐步演练（5）：追问——如何批处理解码阶段的单 token 输入？

![Slide 21：红框标出 R1 与 R2 的新生成单 token，追问解码阶段批处理机制](/assets/slides/lec29-distserve-hao-zhang/slide-21.jpg)

- **当前步骤**：完成第 1 轮后，准备对 R1 和 R2 执行下一步自回归解码。
- **图示解析**：
  - 右侧用两个红色小方框分别圈出 R1 的单个新 token `requires` 与 R2 的单个新 token `critical.`，再次提出问题：**Q: How to batch these?**
- **核心工程洞察**：借助 KV Cache，R1 与 R2 在下一轮解码中都只需输入 1 个新 token（$s = 1$），因此线性层与 FFN 可以天然拼成形状为 $(b, 1, h)$ 的规整批次做 GEMM；但两者对应的历史上下文长度（KV Cache 长度）不同，因此 Attention 算子仍需读取各自独立长度的 KV Cache 分开计算。

---

### Slide 22 · 传统批处理（静态批处理）在第 2 轮迭代的行为

![Slide 22：传统批处理下 R3、R4、R5 全部阻塞在 CPU 请求池等待 R1 和 R2 彻底结束](/assets/slides/lec29-distserve-hao-zhang/slide-22.jpg)

- **标题**：传统批处理（Traditional Batching）。
- **对比演示**（Iteration 2）：
  - **CPU 请求池**：尽管 GPU 最大批大小为 3 且当前仅有 2 条请求在跑，新到达的 `R3: A man`、`R4: A dog is`、`R5: How are` 全部被迫滞留在 CPU 请求池中无法入队。
  - **GPU 执行引擎（Iteration 2）**：继续只运行 R1 与 R2：
    - `R1: optimizing ML systems requires ML`（新生成 `ML`）
    - `R2: LLM serving is critical. <EOS>`（生成终止符 `<EOS>`，但在传统批处理下仍无法立即释放槽位给新请求）。

---

### Slide 23 · 连续批处理在第 2 轮迭代的行为

![Slide 23：连续批处理在 Iteration 2 立即接纳 R3 与 R1、R2 同批运行](/assets/slides/lec29-distserve-hao-zhang/slide-23.jpg)

- **当前步骤**：第 2 轮迭代同时处理 R1、R2、R3；期间接收 R4、R5；本轮结束后 R2 完成（Iteration 2: decode R1, R2, R3; receive R4, R5; R2 completes）。
- **系统状态图示**：
  - **CPU 请求池**：仅剩新到达的 `R4: A dog is` 与 `R5: How are` 等待空位。
  - **GPU 执行引擎（Iteration 2，已满载 3/3）**：
    - 新接入的 `R3: A man`（执行 Prefill）
    - `R1: optimizing ML systems requires ML`（执行 Decode）
    - `R2: LLM serving is critical. <EOS>`（执行 Decode 并产出 `<EOS>` 结束）

---

### Slide 24 · 连续批处理逐步演练（6）：追问——如何将预填充与解码混批？

![Slide 24：红框同时圈出预填充请求 R3 与单 token 解码请求 R1、R2，揭示混批关键问题](/assets/slides/lec29-distserve-hao-zhang/slide-24.jpg)

- **当前步骤**：第 2 轮迭代同时包含处于预填充阶段的 R3 以及处于解码阶段的 R1、R2。
- **图示解析**：
  - 右侧红框分别圈出完整的提示词 `R3: A man`（多 token Prefill）、R1 的单 token `ML` 以及 R2 的单 token `<EOS>`，并发出最关键的一问：**Q: How to batch these?**
- **核心工程洞察**：这一步正是连续批处理落地的关键所在——将 R3 的所有输入 token 与 R1、R2 各自的单 token 拼接为统一的一维 token 序列送入共享权重的线性投影与 FFN 算子（实现权重读取摊销），同时在 Attention 层采用选择性批处理分别执行 Prefill 注意力与 Decode 注意力。这也为后文揭示「Prefill 与 Decode 混批引发相互干扰」埋下伏笔。

---

### Slide 25 · 传统批处理与连续批处理的并排对比

![Slide 25：第 2 轮迭代中传统批处理与连续批处理的 GPU 槽位利用率并排对比](/assets/slides/lec29-distserve-hao-zhang/slide-25.jpg)

- **图示解析**（Traditional vs. Continuous Batching，Iteration 2）：
  - **左侧（CPU 请求池）**：R4、R5 在队列中等待；`R3: A man` 以灰色标示（在传统批处理下仍滞留池中，而在连续批处理下已被移出进入 GPU）。
  - **中间（传统批处理 GPU 引擎）**：最大批大小 = 3，仅运行 R1 与 R2（2/3 利用率），1 个槽位白白闲置。
  - **右侧（连续批处理 GPU 引擎）**：最大批大小 = 3，同时运行 R3、R1、R2（3/3 满载运行）。

---

### Slide 26 · 连续批处理第 2 轮迭代结束状态

![Slide 26：第 2 轮迭代结束时 R2 生成 EOS 准备退出，R4 和 R5 在请求池待命](/assets/slides/lec29-distserve-hao-zhang/slide-26.jpg)

- **当前步骤**：Iteration 2 结束，R2 已生成 `<EOS>` 标记完成，即将立即退出 GPU 执行引擎；此时 CPU 请求池中有 `R4: A dog is` 与 `R5: How are` 待调度，GPU 引擎内有 R3、R1 与已完成的 R2。

---

### Slide 27 · 连续批处理逐步演练（7）：第 3 轮迭代退出 R2 并接入 R4

![Slide 27：Iteration 3 立即移出已完成的 R2 并调度 R4 进入 GPU 与 R1、R3 并行计算](/assets/slides/lec29-distserve-hao-zhang/slide-27.jpg)

- **当前步骤**：第 3 轮迭代处理 R1、R3、R4（Iteration 3: decode R1, R3, R4）。
- **系统状态图示**：
  - **CPU 请求池**：仅剩 `R5: How are` 继续等待。
  - **GPU 执行引擎（Iteration 3，保持 3/3 满载）**：
    - `R3: A man is`（进入解码阶段，新生成黄色 token `is`）
    - `R1: optimizing ML systems requires ML`（继续解码）
    - `R4: A dog is`（立即顶替已退出的 R2 空位，启动预填充）

---

### Slide 28 · 小结：连续批处理的优势

![Slide 28：连续批处理核心收益总结——相比静态批处理吞吐量最高提升 10 倍](/assets/slides/lec29-distserve-hao-zhang/slide-28.jpg)

- 更高效地处理**提前完成**（early-finished）与**延迟到达**（late-arrived）的请求；
- 显著提升 **GPU 利用率**（Improve GPU utilization）；
- 相比静态批处理，连续批处理可将服务吞吐量提升高达 **10 倍**（Continuous Batching can improve the throughput by 10x compared to static batching）。

---

## 三、预填充与解码分离（Disaggregated Prefill and Decode）

### Slide 29 · 议程推进：进入 Prefill 与 Decode 分离架构

![Slide 29：议程页，已完成前两部分，进入 Disaggregated prefill and decode](/assets/slides/lec29-distserve-hao-zhang/slide-29.jpg)

已完成前两部分（黑色显示），接下来进入本讲核心第三部分：

- **LLM Serving**（已完成）
- **Continuous Batching**（已完成）
- **Disaggregated prefill and decode**（即将展开）
- DistServe/Dynamo: Key Design and Implementations
- Systems and Models based on Disaggregation

---

### Slide 30 · 反思现状：只追求高吞吐量足够吗？

![Slide 30：重温主流 LLM 系统追求高吞吐量的现状，引出对延迟 SLO 与有效吞吐量的反思](/assets/slides/lec29-distserve-hao-zhang/slide-30.jpg)

本页再次回顾 Slide 04 展示的行业现状（vLLM、Hugging Face、DeepSpeed MII、NVIDIA 等系统普遍以最高 `req/min` 吞吐量为首要宣传指标，如 vLLM 相比 HF 提升 24 倍、相比 TGI 提升 3.5 倍），以此作为转折点提出核心质疑：**单纯追求原始吞吐量（Throughput）是否等同于真实的线上服务质量？**

---

### Slide 31 · 动机：不同应用拥有截然不同的服务级别目标（SLO）

![Slide 31：TTFT 与 TPOT 双延迟指标定义及聊天机器人与文本摘要场景 SLO 差异对比](/assets/slides/lec29-distserve-hao-zhang/slide-31.jpg)

线上交互式 LLM 应用对用户体验的核心衡量包含两个独立延迟指标：

- **TTFT（Time to First Token，首字延迟）**：
  - 定义为初始响应时间（Initial response time），图中以一条较长的绿色水平条表示预填充计算耗时。
- **TPOT（Time Per Output Token，单 token 输出延迟）**：
  - 定义为相邻两个生成 token 之间的平均时间间隔（Average time between two subsequent generated tokens），图中以一连串等距蓝色色块表示逐 token 解码过程。
- **典型应用的差异化 SLO 需求**：
  - **聊天机器人（Chatbot，对话图标）**：
    - **TTFT 要求严格**：需要极快的初始响应（Fast initial response，绿色条较短）；
    - **TPOT 要求相对宽松**：只需超过人类阅读速度即可，例如 P99 延迟 $= 250\text{ ms}$（Human reading speed, P99 latency = 250ms，蓝色色块较宽）。
  - **文本摘要/数据生成（Summarization，书本图标）**：
    - **TTFT 要求宽松**：用户能够容忍较长的初始文档阅读与等待时间（User can tolerate longer initial response，绿色条较长）；
    - **TPOT 要求极严**：后台批式数据输出生成需要极高的逐字产出速率，例如 P99 延迟 $= 35\text{ ms}$（Data output generation, P99 latency = 35ms，蓝色色块极窄）。

---

### Slide 32 · 高吞吐量 ≠ 高有效吞吐量（1）：原始吞吐量定义

![Slide 32：10 条请求在 1 秒内完成的 TTFT 与 TPOT 分布图，吞吐量为 10 rps](/assets/slides/lec29-distserve-hao-zhang/slide-32.jpg)

- **核心命题**：**高吞吐量不等于高有效吞吐量**（High Throughput $\neq$ High Goodput）。
- **图示与计算**：
  - 左侧柱状图展示某系统在 1 秒内完成的 10 条请求：纵轴向上（绿色柱）为每条请求的 **TTFT**，纵轴向下（蓝色柱）为每条请求的 **TPOT**（图注：Suppose 10 requests complete within 1 second...）。
  - **原始吞吐量定义**：
    $$\text{Throughput} = \frac{\text{completed requests}}{\text{time}} = 10\text{ rps}$$
  - 右侧引出推论开端：一个**高吞吐量系统**（High Throughput System）……

---

### Slide 33 · 高吞吐量 ≠ 高有效吞吐量（2）：引入 SLO 过滤后的有效吞吐量

![Slide 33：叠加 TTFT 200ms 与 TPOT 50ms 红色 SLO 阈值线后，仅 3 条请求达标，Goodput 骤降至 3 rps](/assets/slides/lec29-distserve-hao-zhang/slide-33.jpg)

- **图示解析**：
  - 在下方副本图中加入两条红色虚线代表 **SLO 延迟标准**（under SLO criteria）：上方 `TTFT ≤ 200ms`，下方 `TPOT ≤ 50ms`。
  - 经过筛选后，10 条已完成请求中**仅有 3 条**同时落入两条红线以内（高亮深绿与深蓝柱），其余 7 条均违反了 TTFT 或 TPOT 约束（变淡显示；图注：... but only 3 (out of 10) hold the latency target）。
- **有效吞吐量（Goodput）定义**：
  $$\text{Goodput} = \frac{\text{completed requests within SLO}}{\text{time}} = 3\text{ rps}$$
- **结论**：高吞吐量系统在 SLO 约束下依然可能出现**极低的有效吞吐量**（High Throughput System ... can have Low Goodput!）。

---

### Slide 34 · 高吞吐量 ≠ 高有效吞吐量（3）：低有效吞吐量导致糟糕的用户体验

![Slide 34：醒目总结框强调高吞吐量仍可能导致低有效吞吐量与糟糕的用户体验](/assets/slides/lec29-distserve-hao-zhang/slide-34.jpg)

本页在 Slide 33 的基础上叠加醒目结论卡片：

- **高吞吐量系统仍可能表现为低有效吞吐量 $\Rightarrow$ 糟糕的用户体验**（High Throughput can still have Low Goodput $\Rightarrow$ Poor UX）。
- 这一洞察确立了后续系统设计的新优化北极星：**最大化单位 GPU 的有效吞吐量（Per-GPU Goodput）**，而非盲目拉高无视延迟的原始吞吐量。

---

### Slide 35 · 回顾：传统连续批处理的单 GPU 混布执行模式

![Slide 35：单 GPU Worker 同时承接请求执行连续批处理的架构示意图](/assets/slides/lec29-distserve-hao-zhang/slide-35.jpg)

- **图示解析**（Recall: Continuous Batching）：
  - 展示混布（Colocation）模式下，新到达的请求（Request）被统一路由到同一个 **GPU Worker** 上，在同一块（或同一组）GPU 内共享算力与显存、按时间线（Timeline）交替或混批执行 Prefill 与 Decode 阶段。
  - 注：该页原件为嵌入式演示动画首帧（左上角附有动画导语 “Disaggregation is a technique that...”），用于引出下一组页面对混布机制的拆解。

---

### Slide 36 · Prefill 与 Decode 截然不同的硬件资源特征

![Slide 36：Prefill 计算受限与 Decode 访存受限的资源瓶颈特征对比](/assets/slides/lec29-distserve-hao-zhang/slide-36.jpg)

- **Prefill（预填充阶段，绿色长条）**：
  - **计算受限**（Compute-bound）；
  - 单个请求的预填充计算就足以打满 GPU 算力（One prefill saturates compute）。
- **Decode（解码阶段，蓝色离散短块）**：
  - **访存受限**（Memory-bound）；
  - 每步仅处理 1 个 token 却需读取全部模型权重与历史 KV Cache，必须将大量请求合批在一起才能饱和 GPU 算力（Must batch a lot of requests together to saturate compute）。

---

### Slide 37 · 混布问题一：连续批处理引发 Prefill-Decode 严重相互干扰（双请求对比）

![Slide 37：单卡连续批处理下 R1 与 R2 双向延迟浪费 vs 双卡分离执行零干扰对比图](/assets/slides/lec29-distserve-hao-zhang/slide-37.jpg)

本页以两条请求 R1（正在解码）与 R2（中途到达需先做预填充）为例，对比混布与分离两种执行时间线（灰色区块表示浪费的等待/拖慢时间 `wasted time`）：

- **左侧：连续批处理（将 R1 与 R2 混批在 1 块 GPU 上）**：
  - R1 正在稳步执行逐 token 解码（蓝色块）；当 R2 到达并插入批次执行耗时的 Prefill（绿色长条）时，产生**双向干扰**（红色阴影区域）：
    - **对 Decode 的干扰（Time wasted for decode）**：R1 原本只需很短时间即可完成一次解码步，却被迫等待 R2 的长预填充结束才能推进下一步，导致 R1 的 TPOT 急剧恶化；
    - **对 Prefill 的干扰（Time wasted for prefill）**：R2 的预填充在同批中叠加了 R1 的解码开销，延长了 R2 自身的 TTFT。
- **右侧：分离 Prefill / Decode（将 R1 与 R2 分别置于独立 GPU 上）**：
  - GPU 1 专注运行 R1 的解码，GPU 2 在 R2 到达时立即独立执行其预填充；
  - 两者互不阻塞，彻底实现**无干扰**（No Interference，浅蓝阴影区域）。

---

### Slide 38 · 混布问题一加剧：多请求并发下的级联干扰放大

![Slide 38：4 条请求混布在单卡上时新到达 Prefill 反复打断所有在途 Decode 请求的时间线图](/assets/slides/lec29-distserve-hao-zhang/slide-38.jpg)

- **图示对比**（Continuous Batching Cause Interference）：
  - **左侧**：复用 Slide 37 的 R1、R2 双请求混布干扰示意。
  - **右侧**：扩展至 4 条请求 `R1~R4` 在单块 GPU 上混批执行：
    - 当 R2 到达执行 Prefill 时，R1 被迫停顿等待；
    - 刚恢复一个解码步，R3 又到达执行更长的 Prefill，导致 R1 和 R2 同时被阻塞产生大段灰色 `wasted time`；
    - 随后 R4 到达再次执行 Prefill，把 R1、R2、R3 全部再次拖慢。
- **核心结论**：在连续请求流下，任何新请求的预填充都会成为所有在途解码请求的「队头阻塞」源，导致整机 TPOT 尾延迟雪崩式恶化。

---

### Slide 39 · 混布的代价：为满足 SLO 被迫过度配置 GPU 资源

![Slide 39：混布架构为了压低延迟满足 SLO 需将 GPU 数量扩容 4 倍导致成本飙升](/assets/slides/lec29-distserve-hao-zhang/slide-39.jpg)

- **核心论点**：混布架构迫使系统**过度配置硬件资源以满足 SLO**（Colocation $\to$ Overprovision Resource to meet SLO）。
- **图示解析**：
  - **左侧（1 块 GPU）**：成本较低（lower cost），但在干扰下仅 3/10 请求满足 `TTFT ≤ 200ms` 与 `TPOT ≤ 50ms`，用户体验极差（Poor UX）。
  - **中间转换**：为了把所有请求的延迟压缩到红线以内，混布架构只能硬堆算力（add more GPU），将 GPU 规模从 `x1` 扩容至 `x4`（底部天平图标象征成本与体验的艰难权衡）。
  - **右侧（4 块 GPU）**：通过大幅压低单卡批大小与并发负载，10 条请求的 TTFT 与 TPOT 全部降至红线以下，获得良好用户体验（Good UX），但代价是 **4 倍的硬件成本**（Higher cost）。

---

### Slide 40 · 混布问题二：耦合的并行策略无法同时适配两阶段

![Slide 40：TTFT 紧而 TPOT 松场景图以及 Prefill 与 Decode 对 PP、TP、DP 并行策略的偏好矩阵](/assets/slides/lec29-distserve-hao-zhang/slide-40.jpg)

- **核心论点**：混布导致 Prefill 与 Decode 被强制绑定在同一套模型并行策略上（Colocation $\to$ Coupled Parallelism），而两个阶段的偏好截然相反。
- **左侧场景示例**：设某应用要求 `TTFT ≤ 200ms`（严格）且 `TPOT ≤ 300ms`（宽松，即 TTFT tight, TPOT loose）。图中全部 10 条请求都轻松满足 TPOT，但绝大多数请求违背了 TTFT。
- **右侧并行策略偏好表**（Prefill and Decode have different preferences）：

| 阶段 | 流水线并行（PP） | 张量并行（TP） | 数据并行（DP） |
| :--- | :---: | :---: | :---: |
| **Prefill** | 😐 不偏好（增加气泡与延迟，不缩短单请求 TTFT） | ❤️ 偏好（多卡切分计算，直接加速单请求计算、大幅降低 TTFT） | ❤️ 偏好（多副本扩展并发，减少排队等待时间） |
| **Decode** | ❤️ 偏好（跨节点扩展吞吐量且层间通信量极小，对宽松 TPOT 性价比极高） | 😐 不偏好（高频 AllReduce 同步通信在低算术强度下收益递减） | 😐 不偏好（单副本仍需承受完整显存带宽读取或增大显存开销） |

- **矛盾本质**：当两阶段混布在同一组 GPU 上时，无法为 Prefill 配置高 TP/DP、同时为 Decode 配置高 PP 或大批量部署，只能被迫折中牺牲效率。

---

### Slide 41 · 总结：混布架构引发的两大根本缺陷

![Slide 41：总结混布架构的两大痛点——连续批处理干扰与耦合并行策略](/assets/slides/lec29-distserve-hao-zhang/slide-41.jpg)

本页以左右两张卡片汇总混布（Colocation）带来的系统性问题：

1. **连续批处理引发阶段间干扰**（Continuous Batching Cause Interference）：Prefill 与 Decode 在同一 GPU 上共享时间片，相互拖累 TTFT 与 TPOT。
2. **并行策略被迫耦合**（Coupled Parallelism Strategy）：Prefill（偏好 TP、DP）与 Decode（偏好 PP）无法各自选择最优并行方案与资源配比。

---

### Slide 42 · 核心设问：是否存在实现更高单卡有效吞吐量的方案？

![Slide 42：在混布缺陷总结之上弹出核心提问——如何获得更高的单 GPU 有效吞吐量](/assets/slides/lec29-distserve-hao-zhang/slide-42.jpg)

本页在 Slide 41 之上叠加核心问题卡片，正式引出分离式架构范式：

- **是否存在一种更好的方法，能够实现更高的单 GPU 有效吞吐量？**（Is there a better way to achieve better **Goodput per GPU**?）

---

### Slide 43 · 解决方案：将 Prefill 与 Decode 物理分离

![Slide 43：Prefill Worker 与 Decode Worker 部署在不同 GPU 上协同服务的架构示意图](/assets/slides/lec29-distserve-hao-zhang/slide-43.jpg)

- **解决方案**（Solution: Disaggregating Prefill and Decode）：
  - 如图所示，将原本单一的混布 Worker 拆分为部署在不同 GPU 上的两类专用工作节点：
    - **Prefill Worker（绿色 GPU 节点）**：接收新到达的 Request，专门执行输入提示词的预填充计算并产出首字与初始 KV Cache；
    - **高速互联链路**：将生成好的 KV Cache 传递给解码节点；
    - **Decode Worker（浅蓝 GPU 节点）**：接管 KV Cache，专门负责后续所有自回归解码步（Timeline）。

---

### Slide 44 · 分离式架构带来的系统优化机遇

![Slide 44：Prefill 与 Decode 分离消除干扰并将 SLO 解耦为两个独立优化问题](/assets/slides/lec29-distserve-hao-zhang/slide-44.jpg)

- **彻底消除 Prefill-Decode 干扰**：两阶段运行在不同物理 GPU 上，互不争抢算力与时间片（Prefill-Decoding interference is immediately eliminated）。
- **将复杂的 SLO 满足问题自然拆解为两个独立子优化**（Naturally divide the SLO satisfaction problem into two optimizations）：
  - **Prefill 实例**专注优化 **TTFT**（Prefill instance optimizes for TTFT）；
  - **Decoding 实例**专注优化 **TPOT**（Decoding instance optimizes for TPOT）；
  - 分别为两个阶段独立选择**最合适的并行策略与硬件资源配比**（Choose the most suitable parallelism and resource allocation for each phase）。

---

### Slide 45 · 量化对比（1）：混布架构的单卡有效吞吐量基线

![Slide 45：1 块 GPU 混布 Prefill 与 Decode 在 P90 TTFT 400ms 和 P90 TPOT 40ms 下的最大有效吞吐量仅为 1.6 rps/GPU](/assets/slides/lec29-distserve-hao-zhang/slide-45.jpg)

本页以具体实测曲线演示 **Colocate（1 块 GPU 同时承担 Prefill 与 Decode）** 的性能上限（SLO 目标：`P90 TTFT <= 400 ms` 且 `P90 TPOT <= 40 ms`）：

- **上方曲线（Colocate P90 TTFT vs. 请求速率）**：满足 `P90 TTFT <= 400 ms` 的最大承载速率为 $\text{Prefill} = 3\text{ rps}$。
- **下方曲线（Colocate P90 TPOT vs. 请求速率）**：受 Prefill 频繁插入干扰，满足 `P90 TPOT <= 40 ms` 的最大承载速率仅为 $\text{Decode} = 1.6\text{ rps}$。
- **系统最大单卡有效吞吐量**：受短板效应限制，
  $$\text{Max System Goodput} = \min(\text{Prefill}, \text{Decode}) = \min(3, 1.6) = 1.6\text{ rps / GPU}$$

---

### Slide 46 · 量化对比（2）：2P1D 分离部署的单卡有效吞吐量跃升

![Slide 46：对比混布与 2P1D 分离架构，分离后单卡有效吞吐量从 1.6 跃升至 3.3 rps/GPU](/assets/slides/lec29-distserve-hao-zhang/slide-46.jpg)

右侧引入 **Disaggregate (2P1D)** 配置（2 块 GPU 专做 Prefill + 1 块 GPU 专做 Decode，共 3 块 GPU），在完全相同的 SLO 约束（`P90 TTFT <= 400 ms`，`P90 TPOT <= 40 ms`）下对比：

- **Prefill-only 曲线**：消除 Decode 干扰后，单块 P 卡可承载 $\text{Prefill} = 5.6\text{ rps}$；2 块 P 卡合计提供 $5.6 \times 2 = 11.2\text{ rps}$。
- **Decode-only 曲线**：彻底消除 Prefill 打断后，单块 D 卡的承载能力暴涨至 $\text{Decode} = 10\text{ rps}$（相比混布时的 $1.6\text{ rps}$ 提升超过 6 倍）。
- **2P1D 分离架构的单卡有效吞吐量**：
  $$\text{Disaggregate (2P1D) Goodput} = \frac{\min(5.6 \times 2,\; 10)\text{ rps}}{3\text{ GPU}} = \frac{10}{3} \approx 3.3\text{ rps / GPU}$$

---

### Slide 47 · 量化对比（3）：简单分离即可实现 2 倍单卡有效吞吐量

![Slide 47：高亮结论——仅采用简单 2P1D 分离即可获得超过 2 倍的单卡有效吞吐量提升](/assets/slides/lec29-distserve-hao-zhang/slide-47.jpg)

本页在 Slide 46 的完整对比图右侧弹出总结卡片：

- **简单的预填充-解码分离即可实现 2 倍的单 GPU 有效吞吐量**（Simple Disaggregation achieves **2x** goodput per GPU，即从 `1.6 rps/GPU` 提升至 `3.3 rps/GPU`）。

---

### Slide 48 · 分离式架构面临的工程与优化挑战

![Slide 48：分离式架构的两大挑战——KV Cache 传输开销与多维耦合的单卡有效吞吐量优化](/assets/slides/lec29-distserve-hao-zhang/slide-48.jpg)

尽管收益显著，将 Prefill 与 Decode 分离也引入了两个严峻的系统挑战（Challenges of Disaggregation）：

1. **KV Cache 传输的通信开销**（Communication overhead for KV-Cache transmission）：Prefill 节点生成的海量 KV Cache 必须快速迁移至 Decode 节点，不能成为新的延迟瓶颈。
2. **单 GPU 有效吞吐量这一优化目标难以直接求解**（The optimization target — per-GPU goodput, is difficult to optimize），因为它同时强依赖于五个耦合维度：
   - **工作负载分布模式**（The workload pattern，如输入/输出长度分布、到达率）；
   - **SLO 约束要求**（SLO requirements，如 TTFT 与 TPOT 阈值组合）；
   - **并行策略选择**（Parallelism strategies，P 与 D 各自的 TP/PP 组合）；
   - **资源配比分配**（Resource allocation，P 实例与 D 实例的数量比例）；
   - **集群网络带宽拓扑**（Network bandwidth，机内 NVLink 与跨机 InfiniBand/Ethernet 的带宽差异）。

---

## 四、DistServe / Dynamo：核心设计与实现

### Slide 49 · 议程推进：进入 DistServe 核心设计与实现

![Slide 49：议程页，已完成前三部分，进入 DistServe 核心设计与实现](/assets/slides/lec29-distserve-hao-zhang/slide-49.jpg)

已完成前三部分（黑色显示），接下来进入第四部分：

- **LLM Serving**（已完成）
- **Continuous Batching**（已完成）
- **Disaggregated prefill and decode**（已完成）
- **DistServe: Key Design and Implementations**（即将展开）
- Systems and Models based on Disaggregation

---

### Slide 50 · 核心抽象：$X\text{P}Y\text{D}$ 两大基本问题

![Slide 50：将分离式集群抽象为 XPYD，提炼放置求解与 KV Cache 通信最小化两大核心问题](/assets/slides/lec29-distserve-hao-zhang/slide-50.jpg)

将分离式推理集群抽象为 **$X\text{P}Y\text{D}$**（$X$ 个 Prefill 实例配对 $Y$ 个 Decode 实例），DistServe 围绕两大核心问题展开设计（Core Problems）：

- **P1 — 放置问题（Placement）**：在给定工作负载特征与 SLO 需求的前提下，求解最优的 $X$ 与 $Y$（以及各自的并行配置与物理拓扑映射），以**最大化单 GPU 有效吞吐量**（Solve $X, Y$ given workload requirement that maximizes GPU goodput）。
- **P2 — 通信问题（Communication）**：最小化 $X\text{P}$ 与 $Y\text{D}$ 之间 **KV Cache 的传输通信开销**（Minimize the communication of KV Cache between $X\text{P}$ and $Y\text{D}$）。

---

### Slide 51 · DistServe 设计概览：放置定义与三大核心算法

![Slide 51：DistServe 对集群放置的三要素定义及三大核心算法框架](/assets/slides/lec29-distserve-hao-zhang/slide-51.jpg)

- **放置（Placement）的三要素定义**（Definition of Placement）：
  1. Prefill 实例与 Decoding 实例各自的**并行策略**（parallelism strategy for prefill/decoding instance）；
  2. 两类实例各自需要部署的**副本数量**（the number of each instance to deploy）；
  3. 将这些实例映射到**物理 GPU 集群上的具体位置**（how to place them onto the physical cluster）。
- **三大特色算法**（Featured algorithms）：
  1. **高节点亲和性（高跨机带宽）集群放置算法**（Placement for High Node-Affinity Cluster）；
  2. **低节点亲和性（低跨机带宽）集群放置算法**（Placement for Low Node-Affinity Cluster）；
  3. **在线调度优化算法**（Online Scheduling Optimization）。

---

### Slide 52 · 高带宽集群放置算法

![Slide 52：基于 InfiniBand 高跨机带宽假设的独立优化与副本扩展放置算法](/assets/slides/lec29-distserve-hao-zhang/slide-52.jpg)

- **前提假设**（Assumption）：
  - 集群内各计算节点之间通过高带宽高速网络互联，例如 **InfiniBand**（Nodes are connected with high bandwidth network, e.g., InfiniBand）。
- **关键洞察**（Observation）：
  - 由于跨节点传输 KV Cache 足够快，我们可以将 Prefill 实例与 Decoding 实例**完全解耦、分别独立优化**（We can optimize prefill and decoding instances separately）。
- **算法概要**（Algorithm Sketch）：
  - 利用性能仿真器（simulation）评估特定并行配置下的有效吞吐量（goodput）；
  - 分别为 Prefill 与 Decode 阶段搜寻各自的**最优并行配置**（optimal parallelism config）；
  - 通过**水平复制实例副本**（replication）匹配集群整体的在线流量需求。

---

### Slide 53 · 低带宽集群放置算法

![Slide 53：面向跨机带宽受限但机内具备 NVLink 集群的同层同机约束放置算法](/assets/slides/lec29-distserve-hao-zhang/slide-53.jpg)

- **前提假设**（Assumption）：
  - 跨节点网络带宽受限，但**单个节点内部的 GPU 之间通过高速 NVLink 互联**（GPUs inside one node are connected with NVLINK）。
- **关键洞察**（Observation）：
  - KV Cache 的传输**仅发生在模型的相同层之间**（KV-Cache transmission only happens between the same layer），即第 $l$ 层的 Prefill KV Cache 只会被第 $l$ 层的 Decode 实例消费。
- **算法概要**（Algorithm Sketch）：
  - 整体流程与高带宽算法类似，但额外施加一条拓扑约束：**将 Prefill 实例与 Decoding 实例的相同流水线阶段（same stage）放置在同一个物理节点上**（constrain the same stage of prefill/decoding instances to be on the same node），从而让庞大的 KV Cache 迁移全部消化在机内高速 NVLink 上，跨节点仅传输体积很小的流水线激活值。

---

### Slide 54 · 低带宽集群放置拓扑示例

![Slide 54：Node 0 与 Node 1 同阶段共置示例——机内 NVLink 传大 KV Cache，跨机仅传小激活值](/assets/slides/lec29-distserve-hao-zhang/slide-54.jpg)

- **图示解析**（Example Placement）：
  - 集群包含两个物理节点 `Node 0` 与 `Node 1`，模型按流水线并行（PP = 2）划分为阶段 `s0` 与 `s1`：
    - **Node 0**：同时部署 `Prefill.s0`（绿色宽框）与 `Decode.s0`（黄色窄框），两者之间通过 4 条粗蓝色向下箭头表示**机内高速 NVLink 通道**，承担同层海量 KV Cache 的直接传输。
    - **Node 1**：同样共置 `Prefill.s1` 与 `Decode.s1`，机内通过 4 条粗蓝色向下箭头走 NVLink 传输后半部分层的 KV Cache。
    - **跨节点通信**：`Prefill.s0 -> Prefill.s1`（浅绿细箭头）与 `Decode.s0 -> Decode.s1`（浅黄细箭头）仅需传输单层隐状态激活张量，通信量比完整 KV Cache 小数个数量级，彻底规避跨机低带宽瓶颈。

---

### Slide 55 · KV Cache 迁移到底有多昂贵？

![Slide 55：175B 模型在 A100 集群上长短序列的 KV Cache 传输延迟均低于单步 Decode 耗时](/assets/slides/lec29-distserve-hao-zhang/slide-55.jpg)

- **量化分析条件**（How Expensive is Communication of KV Caches?）：
  - 假设部署 **175B 参数规模模型**，硬件为 **A100 GPU**（Assume: 175B Model, A100 GPUs）；
  - 即使仅使用 **PCIe** 总线，KV Cache 的传输延迟依然**小于单步解码（1 decode step）的耗时**（If using PCIe, latency of KV Cache transfer < time of a decode step）；
  - 若结合 **NVLink + DistServe 同层同机放置算法**，传输开销将进一步大幅降低（NVLink + DistServe algorithm will do better）。
- **底部时间条对比图**：
  - **长序列（Long Sequence）**：`kv cache transfer`（浅黄短条）远短于 `Decode (1 step)`（浅蓝长条）；
  - **短序列（Short Sequence）**：`kv cache transfer` 同样短于单步 `Decode` 耗时。
  - 这表明 KV Cache 迁移不仅本身延迟可控，还可通过异步流水化与计算重叠将其对端到端延迟的影响近乎隐藏。

---

### Slide 56 · DistServe 实验评估结果

![Slide 56：DistServe 相比原生 vLLM 在五项代表性负载上取得 2.0x 至 4.5x 有效吞吐量提升的柱状图](/assets/slides/lec29-distserve-hao-zhang/slide-56.jpg)

- **柱状图解析**（Evaluation）：
  - 纵轴指标：**单 GPU 每秒在延迟 SLO 要求内完成的归一化请求数**（Completed Requests within latency requirement per Second per GPU, normalized），以原生 vLLM 为 `1.0x` 基准（蓝柱），对比 DistServe（橙柱）：
    - **Chatbot1**：`3.4x`
    - **Chatbot2**：`2.2x`
    - **Chatbot3**：`2.0x`
    - **Code Completion（代码补全）**：`3.2x`
    - **Summarization（文本摘要）**：`4.5x`
- **文字结论**：
  - 相比原生 vLLM，DistServe 整体取得 **2.0x – 4.48x** 的单卡有效吞吐量提升（Achieves 2.0x - 4.48x compared to vanilla vLLM）：
    - Chatbot：2.0 – 3.4x
    - Code Completion：3.2x
    - Summarization：4.5x
- **论文出处**：*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving* — Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, Hao Zhang。

---

### Slide 57 · 辩证辨析：连续批处理与分离架构是「来回折腾」吗？

![Slide 57：辨析连续批处理与分离架构的互补关系——目标不同且核心洞察一脉相承](/assets/slides/lec29-distserve-hao-zhang/slide-57.jpg)

- **常见疑问**：先用连续批处理把 Prefill 和 Decode 合并到一起，现在又用分离架构把它们拆开，听起来像是在来回摇摆（It seems we are going back and forth）？
- **实质并非如此（Actually no）**：两者的优化目标存在本质递进关系：
  - **连续批处理（Continuous batching）**：旨在提高 GPU 利用率，从而最大化**原始吞吐量**（improve GPU utilization hence throughput）；
  - **分离架构（Disaggregation）**：旨在最大化**有效吞吐量（Goodput）**——即在满足严格 SLO 约束前提下的吞吐量（to address goodput — throughput s.t. SLOs）。
- **技术脉络的继承**：连续批处理的核心思想在分离架构内部依然全面沿用（key insights of CB carries to disaggregation）：
  - 对 Attention 与 MLP 算子采取差异化的批处理方式（Batch attentions and MLPs differently）；
  - 请求完成后立即退出批次，并尽可能快地接入新请求（Exit finished request and pick up new request asap），例如在 Decode 实例内部依然使用连续批处理以推高解码批大小。

---

### Slide 58 · 分离架构的演进趣史（一）：从学术论文到工业界默契共识

![Slide 58：2023 年底至 2025 年 PD 分离从开源遇冷到成为大厂标配与 DeepSeek-V3 核心架构的演进历程](/assets/slides/lec29-distserve-hao-zhang/slide-58.jpg)

- **2023 年底**：UCSD（Hao Zhang 课题组）发表并开源了 DistServe，同期微软也发表了一项并行工作（Splitwise，但未开源）。
- **2024 年（开源社区阶段）**：相比连续批处理与 PagedAttention，分离架构在开源推理引擎中的集成推进较慢，原因是在小规模测试场景下未能观察到显著收益（OSS integration is slower compared to CB/paged attention as no significant gain was observed）。
- **2024 年（大型科技公司生产实践）**：然而在大规模线上生产集群中，分离架构却悄然取代传统混布连续批处理，成为字节跳动（ByteDance）、Google 等大型科技公司的首选架构（silently become the chosen architecture replacing continuous batching at large scale in large corporates）。
- **2025 年（前沿模型推理范式）**：**DeepSeek-V3** 正式公开采用 Prefill-Decode 分离架构，并为预填充实例与解码实例分别定制了完全不同的大规模并行策略（Deepseek-v3 uses prefill-decode disaggregation combined with different parallelisms for prefill and decoding instances）。

---

### Slide 59 · 分离架构的演进趣史（二）：2025 NVIDIA GTC 主题演讲发布 Dynamo

![Slide 59：2025 年 NVIDIA GTC 主题演讲现场黄仁勋发布分布式推理服务库 NVIDIA Dynamo](/assets/slides/lec29-distserve-hao-zhang/slide-59.jpg)

- **里程碑事件**：**2025 年 NVIDIA GTC 主题演讲**（2025: Nvidia GTC Keynote）。
- **配图解析**：
  - 舞台大屏标题：**Announcing NVIDIA Dynamo — Distributed Inference Serving Library**（发布 NVIDIA Dynamo 分布式推理服务库）。
  - 架构示意图展示核心数据流：`Query` $\to$ `Prefill` GPU $\to$ `KV$`（KV 缓存传输/路由）$\to$ `Decode` GPU 循环自回归生成输出序列。
  - 下方列出 Dynamo 四大核心能力支柱：
    1. **分离式推理**（Disaggregated Inference）
    2. **GPU 资源动态分配**（GPU Resource Allocation）
    3. **KV Cache 感知路由**（KV Cache Routing）
    4. **底层通信库 NIXL**（Communication Library, NIXL）
  - 底部展示首批生态合作伙伴：Cohere、Fireworks AI、Meta、Microsoft Azure、Perplexity、PyTorch、together.ai、VAST、vLLM。

---

### Slide 60 · DistServe 系统总体架构

![Slide 60：DistServe 架构图——全局 Controller 调度多个 Prefill 实例并将 KV Cache 传输至多个 Decoding 实例](/assets/slides/lec29-distserve-hao-zhang/slide-60.jpg)

- **架构组件解析**（DistServe Architecture）：
  - **全局控制器（Controller，粉色模块）**：统一接收外部请求流（Requests），按负载均衡与延迟状态将请求分发至合适的 Prefill 实例。
  - **预填充实例池（Prefill Instance，左侧多层堆叠实例）**：每个实例内部包含完整的 **LLM Model**（黄色）与多卡 **Parallel Runtime**（蓝色框内含多块绿色 GPU），按 Prefill 最优并行策略运行。
  - **KV Cache 传输通道（KV Cache Transfer，中间大箭头）**：Prefill 完成后，将首轮生成的 KV Cache 高效传输至选定的 Decoding 实例。
  - **解码实例池（Decoding Instance，右侧多层堆叠实例）**：同样包含 **LLM Model** 与独立配置的多卡 **Parallel Runtime**，接管 KV Cache 后持续执行高并发连续批处理解码。

---

### Slide 61 · 核心代码组件：相较 vLLM 的关键增量设计

![Slide 61：DistServe 相较 vLLM 新增的 ContextStageScheduler、DecodingStageScheduler 及对应单阶段引擎代码](/assets/slides/lec29-distserve-hao-zhang/slide-61.jpg)

本页以核心类定义展示 DistServe 在 vLLM 基础上的增量改造（Key Components: Delta from vLLM，右上角附 DistServe 架构缩略图）：将单一调度器与引擎解耦为 **上下文（Prefill）阶段** 与 **解码（Decode）阶段** 各自独立的抽象类与引擎子类。

- **1. 预填充阶段调度器与引擎**：

```python
class ContextStageScheduler(ABC):
    """
    ContextStageScheduler: The abstract class for a context scheduler.

    It should maintain all the requests in the current systems, and support two basic ops:
      - add_request: Add a newly arrived request into the waiting queue
      - get_next_batch_and_pop: Get the next batch for the context stage, and
        pop the requests in the batch from the waiting queue.

    This scheduler is much simpler than DecodingStageScheduler since one request
    will only be processed by one context stage.
    """
```

```python
class ContextStageLLMEngine(SingleStageLLMEngine):
    def _get_scheduler(self) -> ContextStageScheduler:
        return get_context_stage_scheduler(
            self.sched_config,
            self.parallel_config,
            self.block_manager
        )
```

  - **中文要点**：`ContextStageScheduler` 仅需维护等待队列并支持 `add_request`（入队新请求）与 `get_next_batch_and_pop`（取出下一批预填充请求并立即弹出队列）。由于每条请求仅经过一次预填充阶段，该调度器比解码调度器简洁得多。

- **2. 解码阶段调度器与引擎**：

```python
class DecodingStageScheduler(ABC):
    """The abstract class for a decoding stage scheduler.
    It should maintain all the requests in the current systems and their
    runtime statistics which are needed for scheduling. Before each iteration
    begins, the LLMEngine will call get_next_batch() method to get a
    BatchedRequets object for the next iteration. After each iteration ends,
    the LLMEngine will call the pop_finished_requests() method to get the
    finished requests in the current iteration.
    """
```

```python
class DecodingStageLLMEngine(SingleStageLLMEngine):
    def _get_scheduler(self) -> DecodingStageScheduler:
        return get_decoding_stage_scheduler(
            self.sched_config,
            self.parallel_config,
            self.block_manager,
            self._migrate_blocks
        )
```

  - **中文要点**：`DecodingStageScheduler` 维护所有在途解码请求及其调度所需的运行时统计信息：每轮迭代前引擎调用 `get_next_batch()` 获取待执行的批次对象（代码中原拼写为 `BatchedRequets`），迭代结束后调用 `pop_finished_requests()` 回收已完成请求。注意 `DecodingStageLLMEngine` 在构造调度器时额外注入了 `self._migrate_blocks` 回调，用于触发跨实例的 KV Cache 块迁移。

---

### Slide 62 · 核心函数：Decode 实例主动拉取迁移 KV Cache

![Slide 62：异步方法 _migrate_blocks 源码签名与三步 KV 块迁移流程说明](/assets/slides/lec29-distserve-hao-zhang/slide-62.jpg)

本页展示解码实例迁移 KV Cache 块的核心异步函数（Key Function: Decode Instances Migrate KV Caches）：

```python
async def _migrate_blocks(
    self,
    migrating_req: MigratingRequest
) -> None:
    """
    Migrate one request from the context engine to the decoding engine

    This function will be called be the decoding stage scheduler

    This function performs the following steps:
    - Allocate blocks on the decoding engine's side
    - Transfer the blocks
    - Clear the blocks on the context engine's side
    """
```

- **核心迁移三步骤**（由解码阶段调度器异步调用，实现显存解耦与无阻塞流水）：
  1. **在解码引擎侧分配物理块**（Allocate blocks on the decoding engine's side）：利用 PagedAttention 的 Block Manager 预留目标 KV 块；
  2. **执行 KV 块数据传输**（Transfer the blocks）：通过高速互联（NVLink / RDMA）把预填充侧的 KV 块拷贝到解码侧；
  3. **清理预填充引擎侧的旧块**（Clear the blocks on the context engine's side）：迁移确认完成后立即释放 Prefill 显存，供后续新请求复用。
- **底部参考文献**：*On Optimizing the Communication of Model Parallelism*, MLSYS'23。

---

## 五、基于分离架构的前沿系统、模型与总结

### Slide 63 · 议程推进：进入基于分离架构的前沿系统与模型

![Slide 63：议程页，已完成前四部分，进入 Systems and Models based on Disaggregation](/assets/slides/lec29-distserve-hao-zhang/slide-63.jpg)

已完成前四部分（黑色显示），接下来进入最后一部分：

- **LLM Serving**（已完成）
- **Continuous Batching**（已完成）
- **Disaggregated prefill and decode**（已完成）
- **DistServe/Dynamo: Key Design and Implementations**（已完成）
- **Systems and Models based on Disaggregation**（即将展开）

---

### Slide 64 · 构建于 DistServe 范式之上的代表性新模型与新系统

![Slide 64：列举 LMCache/CacheGen、DeepSeek-V3 服务架构与 NVIDIA Dynamo 三大代表性系统](/assets/slides/lec29-distserve-hao-zhang/slide-64.jpg)

本页点出三个建立在 Prefill-Decode 分离理念之上的代表性工业界与学术界新系统/新模型（A Few New Models/Systems Build on DistServe）：

- **LMCache / CacheGen**
- **DeepSeek-V3 Serving**
- **NVIDIA Dynamo**

---

### Slide 65 · LMCache / CacheGen：面向分离架构的 KV 压缩传输与分层存储

![Slide 65：在 DistServe 架构底部引入带压缩传输与有损存取能力的共享 KV Storage 层](/assets/slides/lec29-distserve-hao-zhang/slide-65.jpg)

- **图示解析**（LMCache/）：
  - 在标准的 DistServe（Controller + Prefill Instances + Decoding Instances）架构下方，新增独立的共享 **KV Storage** 存储池（圆柱体图标）：
  - **压缩网络传输**（`network transfer w/ compression`，细箭头所示）：Prefill 实例生成的 KV Cache 可经压缩后写入外部 KV Storage，再由 Decoding 实例按需压缩拉取；
  - **有损存储与检索**（KV cache can also be lossily stored and retrieved）：KV Cache 不仅可无损跨节点直传，还可利用 CacheGen 等上下文感知量化/编码技术以极低比特率有损持久化与复用，大幅缓解网络带宽与 GPU 显存瓶颈，并支持跨请求的前缀缓存共享。

---

### Slide 66 · DeepSeek-V3：结合异构专用并行策略的大规模分离部署

![Slide 66：DeepSeek-V3 在 Prefill 与 Decode 阶段分别采用不同规模 TP/SP、DP 与 MoE EP 并行配置的架构图](/assets/slides/lec29-distserve-hao-zhang/slide-66.jpg)

- **标题**：DeepSeek-V3：结合专用并行策略的预填充-解码分离（DeepSeek-V3: Disaggregation with Specialized Parallelisms）。
- **图示解析**：在 DistServe 分离架构之上，DeepSeek-V3 针对其大规模混合专家（MoE）模型结构，为两个阶段定制了完全不同的大规模并行部署方案：
  - **Prefill 实例配置**（追求高计算密度与低 TTFT）：
    - `4 TP/SP + 8 DP`（4 路张量/序列并行 $\times$ 8 路数据并行，共 32 张 GPU 组成部署单元）；
    - MoE 层采用 `32EP`（32 路专家并行），并引入**冗余专家**（redundant experts）以均衡不同路由热点导致的专家负载倾斜。
  - **Decoding 实例配置**（追求极大批大小与极低单专家访存压力）：
    - `4 TP/SP + DP80`（4 路张量/序列并行 $\times$ 80 路数据并行，共 320 张 GPU 组成超大解码集群）；
    - MoE 层采用 `EP320`（320 路大规模专家并行），将海量专家参数分散到 320 张卡上，使每张 GPU 仅承载极少量专家权重，从而显著放大单卡可用批大小并压低 TPOT。

---

### Slide 67 · NVIDIA Dynamo：工业级分离式推理框架架构

![Slide 67：NVIDIA Dynamo 以分离式服务为核心、整合智能调度、显存管理与低延迟互联传输的三叶草架构图](/assets/slides/lec29-distserve-hao-zhang/slide-67.jpg)

- **图示解析**（Nvidia Dynamo: Nvidia's Implementation）：
  - 架构以绿色中心圆 **分离式服务（Disaggregated Serving）** 为核心——核心职能为**解耦 Prefill 与 Decode**（Decouple prefill and decode）；
  - 外围紧密耦合三大灰色支柱模块：
    1. **调度模块（Scheduling）**：实现**智能路由与全局规划**（Smart routing and planning），根据集群负载与 KV 缓存命中状态动态路由请求并弹性扩缩 P/D 节点配比；
    2. **显存管理模块（Memory Management）**：实现**避免 KV Cache 重复计算**（Avoid recomputation of KV Cache），通过多级显存/内存/存储卸载与前缀复用降低计算浪费；
    3. **数据传输模块（Data Transfer）**：实现**任意互联介质上的低延迟传输**（Low latency transfer of any interconnect），依托 NIXL 统一封装 NVLink、InfiniBand、RoCE 等底层异构高速网络完成零拷贝 KV 迁移。

---

### Slide 68 · 讲座总结

![Slide 68：全讲四大核心结论及 Prefill-Decode 分离架构回顾](/assets/slides/lec29-distserve-hao-zhang/slide-68.jpg)

- **架构范式演进**：从连续批处理迈向预填充-解码分离（**From continuous batching to disaggregation**）；
- **优化目标升级**：从单纯追求原始吞吐量迈向优化 SLO 约束下的有效吞吐量（**From Throughput to Goodput**）；
- **核心验证结论**：分离式架构是优化有效吞吐量的高效途径（**Disaggregation** is effective to optimize **goodput**!）；
- **量化收益**：相比传统混布基线，分离式架构可实现 **2.0x – 4.48x** 的单卡有效吞吐量提升（**Disaggregation** achieves 2.0x - 4.48x）。
- 底部再次以缩略图回顾 Prefill Worker 与 Decode Worker 解耦协同的核心架构。
