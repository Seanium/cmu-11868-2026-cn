## 一、课程背景、Transformer 架构回顾与优化全景

### Slide 01 · 加速 Transformer 训练与推理（课程封面）

![Slide 01：加速 Transformer 训练与推理课程封面](/assets/slides/lec08-transformer-acc/slide-01.jpg)

- **课程主题**：Accelerating Transformer Training and Inference（加速 Transformer 训练与推理）
- **主讲人**：Lei Li（李磊）
- **开课院系**：卡内基梅隆大学计算机科学学院语言技术研究所（Language Technologies Institute, School of Computer Science, Carnegie Mellon University）
- **课程系列**：LLM Systems（大语言模型系统）

---

### Slide 02 · Transformer 作为通用模型架构

![Slide 02：Transformer 作为跨模态通用基础架构](/assets/slides/lec08-transformer-acc/slide-02.jpg)

**Transformer 模型已成为通用基础架构**（Transformer Models as universal architecture）。页面中央展示经典的 Encoder-Decoder 架构的 **Transformer** 结构图（包含输入/输出嵌入、位置编码、多头注意力、前馈网络、残差连接与层归一化、线性层与 Softmax），向五个方向辐射到各大核心模态与任务领域：

- **视觉的自然语言监督**（Natural Language Supervision for Vision，如 **CLIP**）：左上角示意图展示文本编码器（Text Encoder）与图像编码器（Image Encoder）分别编码 $T_1 \dots T_N$ 与 $I_1 \dots I_N$，计算图文对比相似度矩阵 $I_i \cdot T_j$。
- **图像分类**（Image Classification，如 **Vision Transformer**、**Swin-Transformer**）：右上角示意图展示将图像切分输入特征层与隐藏层并输出苹果等分类标签的流程。
- **语言模型**（Language Model，如 **BERT**、**T5**、**GPT-3/4**）：左下角展示完形/续写示例 `"the students opened their ___"`，候选词包括 `books`、`laptops`、`exams`、`minds`。
- **文生图**（Text to Image，如 **Stable Diffusion**）：底部中央展示经典生成图像示例（宇航员骑马）。
- **语音识别**（Speech Recognition，如 **wav2vec**、**HuBERT**）：右下角展示声波波形转录为文本文档的示意图。

---

### Slide 03 · 训练大模型的算力与碳排放成本

![Slide 03：大模型参数量指数增长、训练开销与碳足迹对比](/assets/slides/lec08-transformer-acc/slide-03.jpg)

**训练大模型的成本极其高昂！**（Training Large Models Are Expensive!）

- **左上角趋势图（参数量随时间演进，纵轴为百万参数量，对数刻度 0 至 2000k）**：
  - 2018/06 附近：AI2 **ELMo**（94M）、OpenAI **GPT**（110M）、Google AI **BERT-Large**（340M）、AI2 **Transformer ELMo**（465M）。
  - 2019/06 附近：OpenAI **GPT-2**（1,500M）、微软 **MT-DNN**（330M）、**Grover-Mega**（1,500M）、CMU **XLNet**（340M）、Facebook **XLM**（665M）、**RoBERTa**（355M）、Hugging Face **DistilBERT**（66M）。
  - 2020/06 及以后：NVIDIA **Megatron-LM**（8,300M）、OpenAI **GPT-3**（175,000M）、Google AI **Switch Transformer**（1,600,000M）。橙色向上箭头与钱袋图标标注了规模与资金成本的急剧攀升。
- **左下角柱状图（参数规模与训练成本对数对比）**：横轴为 `MT`、`BERT`、`GPT-2`、`XLNet`、`T5`、`GPT-3`，橙色柱为参数量（Parameters，单位十亿 B），绿色柱为训练费用（Costs，单位百万美元 M），二者同步跨数量级攀升，至 GPT-3 阶段参数量达百亿级以上（175B）、单次训练花费达千万美元级。
- **右侧碳足迹可视化**：
  - 图例：1 辆蓝色汽车图标 $= 1$ 辆汽车行驶 1 年的二氧化碳排放量（`1 Car Year CO2`）。
  - 核心结论：**碳足迹：训练一次 GPT-3 相当于驾驶一辆汽车行驶 146 年！**（Carbon footprint: Training GPT3 = driving a car for 146 years!）右侧共排布 146 辆小汽车图标直观呈现该排放量。

---

### Slide 04 · 回顾 Transformer 架构

![Slide 04：Encoder-Decoder 机器翻译 Transformer 架构回顾](/assets/slides/lec08-transformer-acc/slide-04.jpg)

页面以中译英任务（输入 `"我喜欢唱歌和跳舞。"` $\to$ 输出 `"I like singing and dancing."`）为例，回顾标准 **Encoder-Decoder Transformer** 架构的数据流：

- **源端词表嵌入**（左侧 **Token Embedding Table**）：包含源语言词表（如 `"我"`、`"一"`、`"和"`……），将输入序列 `"我 喜 欢 唱 歌 和 跳 舞 。"` 映射为橙色词向量序列。
- **编码器**（Encoder）：
  - 由多层堆叠的 **MHA + FFN**（多头注意力 + 前馈神经网络）构成；
  - 每一层中，序列内任意位置都通过双向自注意力聚合所有源端 token 的上下文表示（虚线扇入连线），最终顶部输出浅蓝色上下文编码表示。
- **解码器**（Decoder）：
  - 右侧对应目标端词表嵌入（**Token Embedding Table**，包含 `"I"`、`"like"`、`"you"`……）。
  - 自回归逐步生成：起始输入 `<BOS>`，经多层 **MHA + FFN** 与顶部 **Softmax** 输出 `"I"`；随后将 `"I"` 反馈为下一步输入，生成 `"like"`；再将 `"like"` 反馈为下一步输入，生成 `"sing"`……
  - 解码器内包含两类注意力连接：一是**因果掩码自注意力**（彩色斜向箭头仅指向当前及之前时刻，不能看见未来 token），二是**交叉注意力**（顶部黑色折线将 Encoder 最终输出同时送入 Decoder 每一层的 MHA 模块）。

---

### Slide 05 · Transformer 训练阶段概览

![Slide 05：数据并行下的 Transformer 训练四阶段流程图](/assets/slides/lec08-transformer-acc/slide-05.jpg)

图示展示典型分布式数据并行场景下 Transformer 单步训练的完整流水阶段（自下而上再自上而下闭环）：

1. **数据分片与采样**（Data Shards $\to$ Samples）：训练数据切分为多个数据分片，通过蓝色向上箭头为各个工作节点读取本批次样本（Samples）。
2. **前向与反向传播**（Forward / Backward）：各节点持有独立的**模型副本**（Model Replicas，图示每个副本包含 Encoder 与 Decoder 两部分及其底部词嵌入层），各自执行前向计算与反向求导，得到本地梯度（Gradients）。
3. **梯度同步**（Synchronization）：各副本通过跨卡通信（顶部环形同步箭头，如 AllReduce）交换并汇总梯度，得到**聚合梯度**（Aggregated Gradients，向下黑色空心箭头）。
4. **参数更新**（Update Parameters）：各节点利用聚合后的梯度更新本地模型参数（红点标注更新动作），随后进入下一轮迭代。

---

### Slide 06 · 本讲范围：单卡中等规模模型的 GPU 训练加速

![Slide 06：本讲定位与核心参考论文](/assets/slides/lec08-transformer-acc/slide-06.jpg)

**本讲主题**（This Lecture）：面向 Transformer 训练的 **GPU 加速计算**（Accelerated GPU Computation for Transformer Training）。

- **适用范围**：中等规模模型（单张 GPU 即可容纳，模型与训练状态总量小于单卡 GPU 显存，即 `single GPU, < GPU memory`）。
- **核心案例库**：基于 **LightSeq** 高性能加速库展开剖析。
- **核心参考文献与对比工具**：
  - *LightSeq: A High Performance Inference Library for Transformers.* Wang et al., **NAACL 2021**.
  - *LightSeq2: Accelerated Training for Transformer-based Models on GPUs.* Wang et al., **SC 2022**.
  - **TensorRT-LLM**（原 FasterTransformer）：仅面向推理（only for inference）。

---

### Slide 07 · Transformer 加速库对比

![Slide 07：主流 Transformer 加速库特性对比表](/assets/slides/lec08-transformer-acc/slide-07.jpg)

对比四大主流 Transformer GPU 加速库对完整架构、训练、推理以及框架生态的支持情况：

| 加速库 | 完整 Transformer（Full Transformer） | 训练（Training） | 推理（Inference） | PyTorch | TensorFlow |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TensorRT-LLM** | ✔ | ✘ | ✔ | ✔ | ✔ |
| **TurboTransformers** | ✔ | ✘ | ✔ | ✔ | ? |
| **DeepSpeed** | ✔\* | ✔ | ✔ | ✔ | ✘ |
| **LightSeq** | ✔ | ✔ | ✔ | ✔ | ✔ |

> 脚注：`*DeepSpeed implemented Transformer Kernel in Oct 2022`（DeepSpeed 于 2022 年 10 月实现了 Transformer 定制 Kernel）。

---

### Slide 08 · LightSeq 与 LightSeq2 优化全景

![Slide 08：LightSeq/LightSeq2 四大核心优化维度总览](/assets/slides/lec08-transformer-acc/slide-08.jpg)

LightSeq / LightSeq2 从四个正交维度系统加速 Transformer 训练与推理（图中从左至右分为四个彩色模块）：

1. **计算图优化**（Computational Graph Optimizations，粉色模块）：通过算子融合合并相邻逐元素操作。图示将串行的 `Dropout` 与 `ReLU`（激活曲线）及其间的中间张量 $x$ 合并为单一融合算子，消除中间结果的显存读写与重复 Kernel 启动。
2. **依赖归约重写**（Dependent Reduction Rewriting，紫色模块）：对存在前后依赖的两阶段归约进行代数等价改写。图示以标准差 $\sigma(x)$ 为例：原流程先算 `Mean` 得 $\mu(x)$ 再将 $x$ 与 $\mu(x)$ 送入 `Var` 得 $\sigma(x)$（两次串行归约）；优化后改为并行计算 `Mean Square` 得 $\mu(x^2)$ 与 `Mean` 得 $\mu(x)$，再直接合成 $\sigma(x)$（单次同步即可完成）。
3. **训练器加速**（Trainer Speedup，黄色模块）：消除传统混合精度更新中的冗余格式转换与拷贝。优化前需将分散的 FP16 梯度 $g_1$ 拷贝并转为 FP32 副本 $g_1'$，在 FP32 中累加更新 $p_1'$，再拷回 FP16 参数 $p_1$；优化后将梯度 $g$ 与参数 $p$ 组织在连续空间中，通过单一 `fp32+` Kernel 直接完成高精度计算与低精度存储更新。
4. **显存管理**（Memory Management，浅蓝模块）：基于张量生命周期分析进行原地与跨步显存复用。图示反向传播中，顶部 $\nabla x$ 经乘法算子（同时产生 $\nabla w$）得到中间 $\nabla x$，再经 `LayerNorm` 产生底部 $\nabla x$；红色虚线标注顶部不再使用的 $\nabla x$ 缓冲区直接复用于底部输出（**Reuse Memory**）。

---

## 二、核心技术一：算子融合（Kernel Fusion）与计算图优化

### Slide 09 · 技术一：算子融合（Kernel Fusion）原理

![Slide 09：算子融合减少 Kernel 启动开销的时间轴示意图](/assets/slides/lec08-transformer-acc/slide-09.jpg)

**技术一：算子融合**（Technique 1: Kernel Fusion）。

- **未融合时**（上方时间轴）：依次启动 `Kernel 1`、$\dots$、`Kernel N`。每一个 CUDA Kernel 的执行前后都伴随不可忽略的调度与访存准备**开销**（Overhead，灰色段），单次启动开销约 **$3 \sim 5\,\mu\text{s}$**，折合 **约 4000 个时钟周期**（`= 4000 cycles`），而真正用于**计算**（Computation，绿色段）的时间占比被严重稀释。
- **融合之后**（下方时间轴）：将 `Kernel 1` 至 `Kernel N` 合并为单个定制 Kernel 执行。多个计算段紧邻执行，只需承担头尾一次总开销，大幅摊薄 Kernel 启动延迟并减少中间张量落盘到全局显存的次数。

---

### Slide 10 · 算子融合示例：矩阵连加

![Slide 10：三矩阵相加的算子融合访存对比示例](/assets/slides/lec08-transformer-acc/slide-10.jpg)

以三个矩阵相加 $E = A + B + D$ 为例，对比未融合与融合实现的性能差异：

- **未融合方案（需 2 次 Kernel 执行）**：
  - 表达式：$C = A + B$，$E = C + D$
  - 函数调用：`C = MatAdd(A, B)`，`E = MatAdd(C, D)`
  - 访存与计算开销：**4 次读取（load）、2 次写入（stores）、2 次矩阵加法**（需先将中间矩阵 $C$ 写回显存，再在下一个 Kernel 中重新读出）。
- **定制融合 Kernel 方案（仅需 1 次 Kernel 执行）**：
  - 若编写自定义三矩阵相加 Kernel：
  - 表达式：$E = A + B + D$
  - 函数调用：`E = TriMatAdd(A, B, D)`
  - 访存与计算开销：**3 次读取（load）、1 次写入（store）、2 次矩阵加法**（中间结果驻留在寄存器中，完全省去 $C$ 的读写）。
- **核心收益**（Benefits）：
  - **降低启动与调度开销**（reduce overhead）；
  - **减少多余显存访问**（reduce extra memory access）。

---

### Slide 11 · 多头注意力（MHA）与前馈网络（FFN）内部结构

![Slide 11：Transformer 单层中 MHA 与 FFN 的详细算子结构图](/assets/slides/lec08-transformer-acc/slide-11.jpg)

页面详细拆解 Transformer 层的两大子模块——**多头注意力**（MHA）与**前馈神经网络**（FFN）的算子构成：

- **左侧：多头注意力（MHA）**
  - 输入序列特征（底部橙色向量）分别经线性投影得到查询 $Qx$（黄）、键 $Kx$（蓝）、值 $Vx$（粉），并按多头维度切分（粉色虚线框）。
  - 对 $Qx$ 与 $Kx$ 执行**点积**（Dot Product）并经 **Softmax** 得到多头注意力权重矩阵（蓝色方格堆叠）。
  - 注意力权重与 $Vx$ 相乘（$\times$）得到绿色上下文特征，随后经过 **Linear** 线性输出层（红色）与 **LayerNorm** 层归一化（灰色）。
  - 图中给出 LayerNorm 公式：
    $$y_i = w_i \frac{x_i - \mu(x)}{\sigma(x)} + b_i$$
  - 最后与原始输入通过残差相加（`+`）输出至 FFN。
- **右侧：前馈网络（FFN）**
  - 输入特征（青色向量）依次通过第一层 **Linear**（黄色）、**ReLU** 激活（紫色）、第二层 **Linear**（红色）与 **LayerNorm**（灰色），最终与 FFN 输入做残差相加（`+`）并输出至下一层。

---

### Slide 12 · 通过算子融合加速非 GEMM 算子

![Slide 12：Transformer 全流程算子分类与非 GEMM 算子融合蓝图](/assets/slides/lec08-transformer-acc/slide-12.jpg)

**通过算子融合加速非 GEMM 算子**（Accelerate non-GEMM Operators via Fusion）。页面将 Transformer 端到端前向计算划分为三类算子（右侧图例）：
- **浅蓝色**：自定义逐元素融合算子（Custom Elementwise）；
- **浅粉色**：自定义归约算子（Custom Reduce）；
- **浅灰色**：直接调用 **cuBLAS GEMM**（通用矩阵乘法，硬件利用率已高度优化）。

完整计算链路（按数据流顺序，自左下至右上）如下：

1. **自注意力模块**（Self Attention，左侧虚线框，自下而上）：
   - `Embedding`（Custom Elementwise）
   - `LayerNorm`（Custom Reduce）
   - $Q, K, V = Y \cdot (W_Q, W_K, W_V)$（cuBLAS GEMM，将三个投影合并为一次大矩阵乘）
   - `Bias adding & Reshape Q, K, V`（Custom Elementwise，融合加偏置与多头重排）
   - $S = Q \cdot K^T / \sqrt{d_K}$（cuBLAS GEMM）
   - `Softmax`（Custom Reduce）
   - `Dropout`（Custom Elementwise）
   - $Y = S \cdot V$（cuBLAS GEMM）
   - `Reshape Y`（Custom Elementwise）
   - $Y = Y \cdot W_{\text{out}}$（cuBLAS GEMM）
   - `Bias adding & Dropout & Residual`（Custom Elementwise，三合一融合）
2. **前馈网络模块**（FFN，右下虚线框，自下而上）：
   - `LayerNorm`（Custom Reduce）
   - $Y = Y \cdot W_1$（cuBLAS GEMM）
   - `Bias adding & ReLU & Dropout`（Custom Elementwise，三合一融合）
   - $Y = Y \cdot W_2$（cuBLAS GEMM）
   - `Bias adding & Dropout & Residual`（Custom Elementwise，三合一融合）
3. **堆叠与损失计算**（右上虚线框）：
   - 重复 `N Layers ...`
   - **Criterion** 模块：依次执行词表投影 $Y = Y \cdot W_{\text{emb}}$（cuBLAS GEMM）、`Softmax`（Custom Reduce）、`Cross Entropy`（Custom Elementwise）。

核心设计哲学：矩阵乘法交由高度优化的 cuBLAS，而在相邻 GEMM 之间夹杂的大量细碎访存密集型算子全部融合为极少数定制 CUDA Kernel。

---

### Slide 13 · 融合 Embedding 前向算子

![Slide 13：Embedding 前向传播从 5 次 Kernel 启动融合为 1 次](/assets/slides/lec08-transformer-acc/slide-13.jpg)

**融合 Embedding 前向算子**（Fused Embedding Forward Operator），计算目标为：

$$y = \text{Dropout}(s \cdot \mathbf{E}_w + \mathbf{P}_p)$$

- **融合前（左侧：5 次 CUDA Kernel 启动）**：
  1. 用词索引 $w$（Word）查词嵌入表 $\mathbf{E}$（Word Embedding Table）执行 `Lookup`，得 $\mathbf{E}_w$；
  2. 将 $\mathbf{E}_w$ 乘以缩放常数 $s$（Scale Constant）得中间张量 $x$；
  3. 用位置索引 $p$（Position）查位置嵌入表 $\mathbf{P}$（Position Embedding Table）执行 `Lookup`，得 $\mathbf{P}_p$；
  4. 执行加法 `+` 将 $s \cdot \mathbf{E}_w$ 与 $\mathbf{P}_p$ 相加，写回中间张量 $x$；
  5. 执行 `Dropout`，生成输出 $y$ 及反向传播所需的 `Mask`。
- **融合后（右侧：1 次 CUDA Kernel 启动）**：
  - 输入 $w, \mathbf{E}, s, p, \mathbf{P}$，在单个融合算子 $\text{Dropout}(s \cdot \mathbf{E}_w + \mathbf{P}_p)$ 内部全部在寄存器中完成查表、缩放、相加与随机失活，仅输出最终结果 $y$ 与 `Mask`。
- **优化收益**：
  - **显著减少中间结果的显存 I/O**（Less IO for intermediate results）；
  - **降低 Kernel 启动开销**（Less Kernel launch overhead，从 5 次降至 1 次）。

---

### Slide 14 · 融合 Embedding 反向算子

![Slide 14：Embedding 反向传播从 3 次 Kernel 启动融合为 1 次](/assets/slides/lec08-transformer-acc/slide-14.jpg)

**融合 Embedding 反向算子**（Fused Embedding Backward Operator），梯度计算公式为：

$$\nabla \mathbf{E} = \text{ReduceSum}(s \cdot \nabla y \odot \text{Mask})$$

- **融合前（左侧：3 次 CUDA Kernel 启动）**：
  1. 上游梯度 $\nabla y$ 与前向保存的 `Mask` 做逐元素乘（$\odot$），输出 $\nabla x$；
  2. $\nabla x$ 乘以缩放常数 $s$（$\times$），输出每个 token 位置的嵌入梯度 $\nabla \mathbf{E}_w$；
  3. 根据词索引 $w$ 执行 `Reduce Sum`，将批次中**相同词的梯度聚合累加**（Aggregate Gradients of same words），得到词表梯度矩阵 $\nabla \mathbf{E}$。
- **融合后（右侧：1 次 CUDA Kernel 启动）**：
  - 输入 $\nabla y, \text{Mask}, s, w$，单个融合 Kernel 直接计算 $s \cdot \nabla y \odot \text{Mask}$，并通过 **原子加**（`AtomicAdd`）直接累加至 $\nabla \mathbf{E}$ 中对应词索引的位置，将 3 次 Kernel 启动缩减为 1 次，省去 $\nabla x$ 与 $\nabla \mathbf{E}_w$ 的显存读写。

---

### Slide 15 · 代码示例：Embedding 前向 CUDA Kernel

![Slide 15：LightSeq Embedding 前向融合 CUDA Kernel 代码实现](/assets/slides/lec08-transformer-acc/slide-15.jpg)

源码出处：`https://github.com/bytedance/lightseq/blob/master/lightseq/csrc/kernels/cuda/embedding_kernels.cu`

幻灯片展示 LightSeq 中 `lookup_scale_pos_dropout<float>` 融合前向 Kernel 的完整实现，并用红框标注了五大核心工程要点：

1. **向量化访存查表**（Word Embedding Lookup / Positional Embedding Lookup）：将 `output`、`embeddings`、`pos_embeddings` 强转为 `float4*`（每次 128-bit 读取 4 个 float），并将 `dropout_mask` 转为 `uint32_t*`（打包 4 个 `uint8_t` 掩码），成倍提升显存带宽利用率。
2. **Padding 零开销短路**：若 `tid == padding_idx`，直接将 `output4[i]` 置零并返回，无需计算 Dropout 掩码。
3. **片上生成 Dropout 掩码**（Dropout mask）：利用 `curandStatePhilox4_32_10_t` 与 `curand_uniform4(&state)` 一次生成 4 个均匀分布随机数，直接与 `dropout_ratio` 比较生成 `m[0..3]`。
4. **应用 Dropout 缩放**（Apply dropout）：计算 `scale_mask[k] = dropout_scale * m[k]`，其中 `dropout_scale = 1.f / (1.f - dropout_ratio)`。
5. **融合缩放、加位置编码与量化裁剪**（Scale）：在寄存器内一次性完成可选的 `fake_quantize` 裁剪与 `res4 = (emb_scale * e4 + pe4) * scale_mask`，最后写回 `output4[i]` 与 `dropout_mask4[i]`。

```cuda
template <>
__global__ void lookup_scale_pos_dropout<float>(
    float *output, const int *input, const int *tokens_position,
    const float *embeddings, const float *pos_embeddings, const float *clip_max,
    uint8_t *dropout_mask, int seq_len, int embedding_dim, int padding_idx,
    float dropout_ratio, float emb_scale, int step, int seed) {
  int batch_id = blockIdx.x;
  int seq_id = blockIdx.y * blockDim.x + threadIdx.x;
  if (seq_id >= seq_len) return;

  int target_pos = batch_id * seq_len + seq_id;
  int start = target_pos * embedding_dim + threadIdx.y;
  int end = (target_pos + 1) * embedding_dim;
  int tid = input[target_pos];

  int token_pos_id = tokens_position[target_pos];

  // Word Embedding Lookup & Positional Embedding Lookup (float4 向量化指针)
  float4 *output4 = reinterpret_cast<float4 *>(output);
  const float4 *embeddings4 = reinterpret_cast<const float4 *>(embeddings);
  const float4 *pos_embeddings4 =
      reinterpret_cast<const float4 *>(pos_embeddings);
  uint32_t *dropout_mask4 = reinterpret_cast<uint32_t *>(dropout_mask);

  // no need to calculate dropout_mask
  if (tid == padding_idx) {
    float4 zero4;
    zero4.x = zero4.y = zero4.z = zero4.w = 0.f;
    for (uint i = start; i < end; i += blockDim.y) {
      output4[i] = zero4;
    }
    return;
  }

  const float dropout_scale = 1.f / (1.f - dropout_ratio);
  float clip_max_val;
  if (clip_max) {
    clip_max_val = clip_max[0];
  }
  curandStatePhilox4_32_10_t state;

  for (uint i = start; i < end; i += blockDim.y) {
    // Dropout mask
    curand_init(seed, i, 0, &state);
    float4 rand4 = curand_uniform4(&state);
    uint8_t m[4];
    // dropout mask
    m[0] = (uint8_t)(rand4.x > dropout_ratio);
    m[1] = (uint8_t)(rand4.y > dropout_ratio);
    m[2] = (uint8_t)(rand4.z > dropout_ratio);
    m[3] = (uint8_t)(rand4.w > dropout_ratio);

    int offset = i - target_pos * embedding_dim;
    // step is non-zero only in inference
    float4 e4 = embeddings4[tid * embedding_dim + offset];
    float4 pe4 =
        pos_embeddings4[(token_pos_id + step) * embedding_dim + offset];
    float4 res4;

    // Apply dropout
    float scale_mask[4];
    scale_mask[0] = dropout_scale * m[0];
    scale_mask[1] = dropout_scale * m[1];
    scale_mask[2] = dropout_scale * m[2];
    scale_mask[3] = dropout_scale * m[3];

    uint8_t clip_mask[4];
    if (clip_max) {
      e4.x = fake_quantize(e4.x, clip_max_val, clip_mask[0], 2);
      e4.y = fake_quantize(e4.y, clip_max_val, clip_mask[1], 2);
      e4.z = fake_quantize(e4.z, clip_max_val, clip_mask[2], 2);
      e4.w = fake_quantize(e4.w, clip_max_val, clip_mask[3], 2);
    }

    // Scale
    res4.x = (emb_scale * e4.x + pe4.x) * scale_mask[0];
    res4.y = (emb_scale * e4.y + pe4.y) * scale_mask[1];
    res4.z = (emb_scale * e4.z + pe4.z) * scale_mask[2];
    res4.w = (emb_scale * e4.w + pe4.w) * scale_mask[3];

    output4[i] = res4;
    uint32_t *m4 = reinterpret_cast<uint32_t *>(m);
    if (clip_max) {
      m4[0] = m4[0] | reinterpret_cast<uint32_t *>(clip_mask)[0];
    }
    dropout_mask4[i] = m4[0];
  }
}
```

---

### Slide 16 · 代码示例：Embedding 反向 CUDA Kernel

![Slide 16：LightSeq Embedding 反向融合 CUDA Kernel 代码实现](/assets/slides/lec08-transformer-acc/slide-16.jpg)

源码出处：`https://github.com/bytedance/lightseq/blob/master/lightseq/csrc/kernels/cuda/embedding_kernels.cu`

幻灯片展示反向融合 Kernel `d_lookup_scale_pos_dropout<float>` 的完整代码，并以三个红框标注关键段：

1. **Dropout 掩码与缩放融合**（Dropout mask / Scale）：向量化读取 4 个上游梯度 `go4` 与打包掩码 `m4`，按位取最低位 `(m4_ptr[k] & 1)` 并乘以 `emb_scale` 和 `scale`。
2. **原子加归约求和**（Reduce sum）：计算该词在梯度表中的扁平下标 `idx = (tid * embedding_dim + offset) << 2`，对 4 个分量执行 `atomicAdd` 累加到 `grad_embeddings`，聚合不同位置上相同 token 的梯度。
3. **梯度裁剪与块级梯度累加**（Gradient clipping / Gradient accumulation）：若启用量化裁剪梯度 `grad_clip_max`，先在线程块内的共享内存 `__shared__ float block_cmax_grad` 中做线程级 `atomicAdd` 归约，同步后再由 `(0, 0)` 线程执行一次全局 `atomicAdd`，大幅缓解全局原子竞争。

```cuda
template <>
__global__ void d_lookup_scale_pos_dropout<float>(
    float *grad_embeddings, float *grad_clip_max, const float *grad_output,
    const int *input, const uint8_t *dropout_mask, int seq_len,
    int embedding_dim, int padding_idx, float dropout_ratio, float emb_scale) {
  int batch_id = blockIdx.x;
  int seq_id = blockIdx.y * blockDim.x + threadIdx.x;
  if (seq_id >= seq_len) return;

  int target_pos = batch_id * seq_len + seq_id;
  int start = target_pos * embedding_dim + threadIdx.y;
  int end = (target_pos + 1) * embedding_dim;
  int tid = input[target_pos];

  if (tid == padding_idx) {
    return;
  }

  const float scale = 1.f / (1.f - dropout_ratio);
  const float4 *grad_output4 = reinterpret_cast<const float4 *>(grad_output);
  const uint32_t *dropout_mask4 =
      reinterpret_cast<const uint32_t *>(dropout_mask);
  // float block_g_clip_max = 0;
  float thread_cmax_grad = 0;
  float temp_cmax_grad = 0;

  for (uint i = start; i < end; i += blockDim.y) {
    // Dropout mask & Scale
    float4 go4 = grad_output4[i];
    uint32_t m4 = dropout_mask4[i];
    uint8_t *m4_ptr = reinterpret_cast<uint8_t *>(&m4);
    float4 res4;
    res4.x = emb_scale * go4.x * (m4_ptr[0] & 1) * scale;
    res4.y = emb_scale * go4.y * (m4_ptr[1] & 1) * scale;
    res4.z = emb_scale * go4.z * (m4_ptr[2] & 1) * scale;
    res4.w = emb_scale * go4.w * (m4_ptr[3] & 1) * scale;

    int offset = i - target_pos * embedding_dim;
    int idx = (tid * embedding_dim + offset) << 2;
    clip_bwd(res4.x, temp_cmax_grad, res4.x, m4_ptr[0], 2);
    thread_cmax_grad += temp_cmax_grad;
    clip_bwd(res4.y, temp_cmax_grad, res4.y, m4_ptr[1], 2);
    thread_cmax_grad += temp_cmax_grad;
    clip_bwd(res4.z, temp_cmax_grad, res4.z, m4_ptr[2], 2);
    thread_cmax_grad += temp_cmax_grad;
    clip_bwd(res4.w, temp_cmax_grad, res4.w, m4_ptr[3], 2);
    thread_cmax_grad += temp_cmax_grad;

    // Reduce sum
    atomicAdd(grad_embeddings + idx, res4.x);
    atomicAdd(grad_embeddings + idx + 1, res4.y);
    atomicAdd(grad_embeddings + idx + 2, res4.z);
    atomicAdd(grad_embeddings + idx + 3, res4.w);
  }

  // Gradient clipping & Gradient accumulation
  if (grad_clip_max) {
    __shared__ float block_cmax_grad;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
      block_cmax_grad = 0;
    }
    __syncthreads();
    if (thread_cmax_grad != 0) {
      atomicAdd(&block_cmax_grad, thread_cmax_grad);
    }
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
      if (block_cmax_grad != 0) {
        atomicAdd(&grad_clip_max[0], block_cmax_grad);
      }
    }
  }
}
```

---

### Slide 17 · 损失函数（Criterion）算子的梯度推导

![Slide 17：标签平滑交叉熵与 Softmax 联合梯度的数学推导](/assets/slides/lec08-transformer-acc/slide-17.jpg)

**损失函数算子的梯度**（Gradient of Criterion Operator）。交叉熵损失定义为：

$$\mathcal{L} = -\sum_{i} p_i \log(q_i)$$

- **标签平滑后的独热真实分布**（Smoothed one-hot ground truth）：
  $$p = (1 - \alpha)y + \frac{\alpha}{V} \cdot \mathbf{1}$$
  - $\alpha$：平滑参数（smoothing parameter），满足 $0 < \alpha < 1$；
  - $V$：词表大小（vocabulary size），即向量 $p, q$ 的长度。
- **Softmax 输出**（Softmax output）：
  $$q = \text{Softmax}(h)$$
- **Softmax 雅可比梯度**（Gradient of Softmax）：
  $$\frac{\partial \mathbf{q}_i}{\partial \mathbf{h}_j} = \begin{cases} -\mathbf{q}_i \mathbf{q}_j & i \neq j \\ \mathbf{q}_i (1 - \mathbf{q}_i) & i = j \end{cases}$$
- **分情况推导 $\nabla \mathbf{h}_i = \frac{\partial \mathcal{L}}{\partial \mathbf{h}_i}$**：
  - **当 $i$ 等于真实标签 token 下标 $k$ 时**（When $i$ is equal to ground truth token index $k$）：
    $$\begin{aligned}
    \nabla \mathbf{h}_i = \frac{\partial \mathcal{L}}{\partial \mathbf{h}_i}
    &= -\frac{\alpha}{V} \sum_{j \neq k} \frac{1}{\mathbf{q}_j} \cdot \frac{\partial \mathbf{q}_j}{\partial \mathbf{h}_k} - \left(1 - \alpha + \frac{\alpha}{V}\right) \cdot \frac{1}{\mathbf{q}_k} \cdot \frac{\partial \mathbf{q}_k}{\partial \mathbf{h}_k} \\
    &= \mathbf{q}_k - \frac{\alpha}{V} - 1 + \alpha
    \end{aligned}$$
  - **其他情况**（Otherwise，$i \neq k$）：
    $$\begin{aligned}
    \nabla \mathbf{h}_i = \frac{\partial \mathcal{L}}{\partial \mathbf{h}_i}
    &= -\frac{\alpha}{V} \sum_{j \neq k} \frac{1}{\mathbf{q}_j} \cdot \frac{\partial \mathbf{q}_j}{\partial \mathbf{h}_i} - \left(1 - \alpha + \frac{\alpha}{V}\right) \cdot \frac{1}{\mathbf{q}_k} \cdot \frac{\partial \mathbf{q}_k}{\partial \mathbf{h}_i} \\
    &= -\frac{\alpha}{V} \sum_{j \neq k, j \neq i} \frac{1}{\mathbf{q}_j} \cdot \frac{\partial \mathbf{q}_j}{\partial \mathbf{h}_i} - \frac{\alpha}{V} \cdot \frac{1}{\mathbf{q}_i} \cdot \frac{\partial \mathbf{q}_i}{\partial \mathbf{h}_i} - \left(1 - \alpha + \frac{\alpha}{V}\right) \cdot \frac{1}{\mathbf{q}_k} \cdot \frac{\partial \mathbf{q}_k}{\partial \mathbf{h}_i} \\
    &= \mathbf{q}_i - \frac{\alpha}{V}
    \end{aligned}$$
- **合并结论**（Therefore）：
  $$\nabla \mathbf{h}_i = \begin{cases} \mathbf{q}_i - \frac{\alpha}{V} - 1 + \alpha & \text{if token } i \text{ is the ground truth} \\ \mathbf{q}_i - \frac{\alpha}{V} & \text{otherwise} \end{cases}$$
  $$\Longrightarrow \quad g = q - p$$

这一化简极其关键：原本看似需要跨越全词表 $V$ 的复杂求和归约，经代数合并后退化为纯粹的逐元素减法。

---

### Slide 18 · 融合 Criterion 前向与反向算子

![Slide 18：Criterion 算子前向融合与反向退化为逐元素算子](/assets/slides/lec08-transformer-acc/slide-18.jpg)

**融合 Criterion 算子**（Fused Criterion Operator）：

- **前向传播**（Forward）：
  - 输入 logits $x$ 经 `Softmax` 得到预测概率分布 $q$；
  - 将取对数（Log）与内积求和（Inner Prod）融合为单个算子（`Log & Inner Prod`，标注 **Fusion**），与常数标签平滑独热分布 $p$（Smoothed One Hot Constant）计算交叉熵损失：
    $$\mathcal{L} = -\sum_{i} p_i \log(q_i)$$
- **反向传播**（Backward）：
  - 基于上一页的代数推导，反向传播无需再经历复杂的 Softmax 雅可比矩阵求导，直接化简为一个简单的**逐元素算子**（element-wise operator）：
    $$\nabla x = q - p$$
  - 图中右侧示意：直接输入 $q$ 与 $p$（加权/作差节点）即刻逐元素输出 $\nabla x$，彻底消除跨词表归约与中间显存开销。

---

### Slide 19 · 跨层批处理交叉注意力（Layer-Batched Cross Attention）

![Slide 19：将 Decoder 多层交叉注意力的 K/V 投影合并为单次大 GEMM](/assets/slides/lec08-transformer-acc/slide-19.jpg)

**跨层批处理交叉注意力**（Layer-Batched Cross Attention）：

- **原始实现**（Original，左侧）：
  - Encoder 的最终输出 $x$ 需要在 Decoder 的每一层分别与该层的投影权重 $W_1, W_2, \dots, W_L$ 做矩阵乘法（以生成各层交叉注意力所需的 Key 与 Value），共需启动 $L$ 次相互独立的小矩阵乘法（$L$ 个黄色 $\times$ 节点）。
- **LightSeq2 优化**（右侧）：
  - 注意到各层的投影计算均共享相同的 Encoder 输出 $x$，且彼此之间没有层间串行依赖！
  - 因此将 $L$ 个权重矩阵拼接为一个大权重矩阵 $[W_1, \dots, W_L]$，一次性执行**单次大 GEMM**（**One Big GEMM**）：$x \cdot [W_1, \dots, W_L]$，得到合并输出 $[y_1, \dots, y_L]$ 后再通过 `Split` 分发给对应的 Decoder 各层。
  - **优势**：显著提高单次矩阵乘法的计算密度与 Tensor Core 利用率，同时只读取一次 Encoder 输出 $x$ 并大幅减少 cuBLAS 启动次数。

---

## 三、核心技术二：代数重写与减少线程同步

### Slide 20 · 技术二：减少线程同步

![Slide 20：技术二章节过渡页——减少线程同步](/assets/slides/lec08-transformer-acc/slide-20.jpg)

**技术二：减少线程同步**（Technique 2: Reduce synchronization）。

在 GPU 并行归约（如 LayerNorm 的均值/方差计算与 Softmax 的最大值/指数和计算）中，线程块内的同步栅栏（如 `__syncthreads()`）和跨归约阶段的串行数据依赖会严重拖慢执行效率。接下来展示如何通过代数恒等变换重写归约过程，将两次串行同步合并为一次。

---

### Slide 21 · 归约重写：LayerNorm 前向传播

![Slide 21：利用方差恒等式将 LayerNorm 前向的两次串行同步改写为一次并行同步](/assets/slides/lec08-transformer-acc/slide-21.jpg)

**归约重写：LayerNorm 前向传播**（Rewrite Reduction: LayerNorm Forward）。

**LayerNorm** 通过对输入进行重缩放以稳定训练分布：

$$y_i = w_i \frac{x_i - \mu(x)}{\sigma(x)} + b_i$$

其中 $\mu(x)$ 为均值（Mean），$\sigma(x)$ 为标准差（Standard dev）。

- **重写前（左侧，需两次线程同步）**：
  - 按标准差定义公式计算：
    $$\sigma(x) = \sqrt{\frac{1}{N} \sum_{i} \left(x_i - \mu(x)_i\right)^2}$$
  - 数据流必须先对 $x$ 做第一次归约 `Mean` 得到 $\mu(x)$，再将 $x$ 与 $\mu(x)$ 一起送入第二次归约 `Var` 才能算出 $\sigma(x)$。两者存在强先后依赖，需要**两次线程同步**（Two thread synchronizations）与两次遍历。
- **重写后（右侧，仅需一次线程同步）**：
  - 利用概率统计中的方差展开恒等式：
    $$\sigma(x) = \sqrt{\mu(x^2) - \mu(x)^2}$$
  - 只需读取一次 $x$，在**同一次归约与单次线程同步**（One thread synchronization，红色虚线框）内并行算出二阶矩 `Mean Square` $\mu(x^2)$ 与一阶矩 `Mean` $\mu(x)$，随后直接求差开方即得 $\sigma(x)$。
- **混合精度数值稳定性保障**：
  - **存储精度**：输入 $x$ 与中间统计量等采用 **FP16**（`storage: FP16`）以节约显存带宽；
  - **计算精度**：归约求平方均值与均值时提升至 **FP32**（`Calculation: FP32`），防止 $\mu(x^2) - \mu(x)^2$ 在半精度下溢出或发生灾难性抵消。

---

### Slide 22 · 归约重写：LayerNorm 反向传播

![Slide 22：通过代数重排将 LayerNorm 反向传播合并为单次线程同步](/assets/slides/lec08-transformer-acc/slide-22.jpg)

**归约重写：LayerNorm 反向传播**（Rewrite Reduction: LayerNorm Backward）。

- **重写前**（Before）：
  $$\nabla \mathbf{x}_i = \frac{\mathbf{w}_i \nabla \mathbf{y}_i}{\sigma(\mathbf{x})} - \frac{1}{m \sigma(\mathbf{x})} \left( \sum_{j} \nabla \mathbf{y}_j \mathbf{w}_j + \hat{\mathbf{x}}_i \sum_{j} \nabla \mathbf{y}_j \mathbf{w}_j \hat{\mathbf{x}}_j \right)$$
  其中 $\hat{\mathbf{x}}_j = \frac{x_j - \mu(x)}{\sigma(x)}$ 为归一化后的激活值（若未缓存 $\hat{\mathbf{x}}$，需先还原或分阶段归约）。
- **代数重排后**（Rearrange）：将 $\hat{\mathbf{x}}_j$ 展开并提取与求和下标 $j$ 无关的因子，改写为直接依赖原始输入 $x_j$ 的两个独立内积归约：
  $$\nabla x_i = \frac{w_i \nabla y_i}{\sigma(x)} + \alpha \cdot \sum_{j} w_j \nabla y_j + \beta \cdot \sum_{j} w_j \nabla y_j x_j$$
  其中（幻灯片原文所列系数）：
  $$\alpha = \frac{[x_i - \mu(x)]\mu(x) - \sigma(x)}{m \sigma(x)^3}, \qquad \beta = \frac{\mu(x) - x_i}{m \sigma(x)^3}$$
  > 注：严格按 $\hat{x}_j = (x_j - \mu(x))/\sigma(x)$ 展开时，$\alpha$ 分子中的第二项为 $\sigma(x)^2$，即 $\frac{[x_i - \mu(x)]\mu(x) - \sigma(x)^2}{m\sigma(x)^3}$；上式保留幻灯片原公式以方便对照。
- **右侧计算图解析**：
  - 两个内积归约 $\sum w_j \nabla y_j$ 与 $\sum w_j x_j \nabla y_j$（红色虚线框内两个 `Inner Prod` 节点）完全相互独立，可在**单次线程同步**（One thread synchronization）中并行求得；
  - 随后结合前向缓存的 $\sigma(x)$、$\mu(x)$ 与输入 $x$，经单一逐元素算子（`Element-wise OP`）直接输出 $\nabla x$。
- **课程作业提示**：**你将在 HW3 中亲手实现 LayerNorm！**（You will implement LayerNorm in hw3!）

---

### Slide 23 · 归约重写：Softmax 前向传播与同步瓶颈

![Slide 23：注意力矩阵的按行 Softmax 归一化及其两次归约同步开销](/assets/slides/lec08-transformer-acc/slide-23.jpg)

**归约重写：Softmax 前向传播**（Rewrite Reduction: Softmax Forward）。

- **张量形态与操作含义**（左上角图示）：多头注意力的分数张量维度为 `(heads, queries, keys)`，Softmax 沿最后一维 `keys` 执行**按行归一化**（row-wise normalization，红色虚线框标出其中一行）。
- **数值稳定 Softmax 计算流程**（左下角公式与计算图）：
  $$y_i = \frac{e^{x_i}}{\sum_j e^{x_j}}, \qquad Z = \sum_{i} e^{x_i - x^*}$$
  1. 先对整行 $x$ 做归约求最大值 `Max`，得到 $x^*$（防止指数上溢）；
  2. 将 $x$ 与 $x^*$ 送入 `Add & SumExp` 做第二次归约，求得归一化分母 $Z = \sum_i e^{x_i - x^*}$；
  3. 最后经 `Exp & Divide` 逐元素计算输出 $y$。
- **性能瓶颈**：上述流程包含**两次线程同步**（Two thread synchronizations），**两次归约代价高昂**（Two reduce: Costly!）。与 LayerNorm 不同，Softmax 的最大值依赖不易直接用多项式展开消除，因此工程优化的核心转向**贴合 GPU Warp 硬件机制的形状自适应并行调度**。

---

### Slide 24 · 归约重写：面向输入形状自适应调优的 Softmax 前向传播

![Slide 24：根据序列列宽自适应映射 Warp 线程的 Softmax 优化策略](/assets/slides/lec08-transformer-acc/slide-24.jpg)

**归约重写：Softmax 前向传播（形状自适应线程映射）**。

- **核心优化思想**：**为了获得极致加速，内核启动参数（如线程块数量、每个线程块的 Warp 数量等）必须依赖于输入张量的具体形状**（Parameters, e.g. # of blocks, warps per block, are shape dependent for maximal speedup）。
- **右侧线程映射示意**（一个 CUDA Warp 包含 32 个线程，编号 `0` 到 `31`）：
  - **当列宽 $\text{column} \le 32$ 时**：每个线程仅处理 1 个元素，单个 Warp（线程 `0..31`）即可完整覆盖整行（`Row1`、`Row2` 各自映射到一个 Warp），归约全部通过 **Warp Shuffle** 指令在寄存器内零共享内存开销完成，无需跨 Warp 的 `__syncthreads()`。
  - **当 $32 < \text{column} \le 64$ 时**：每条线程负责处理 2 个元素（图示线程 `0` 对应 2 格、`1` 对应 2 格……线程 `31` 对应最后 2 格），依然用单个 Warp 完成整行归约，最大化寄存器复用并避免线程块级同步。
  - **其他更长列宽形状**（And Other Shapes ...）：按 2 的幂次递增 `block_dim` 与每线程元素数 `ele_per_thread`，针对不同序列长度特化最优配置。
- **课程作业提示**：**你将在 HW3 中亲手实现 Softmax！**（You will implement Softmax in HW3!）

---

### Slide 25 · 代码示例：基于模板的 Softmax 前向 CUDA Kernel

![Slide 25：使用 C++ 模板参数静态特化 Softmax CUDA Kernel](/assets/slides/lec08-transformer-acc/slide-25.jpg)

源码出处：`https://github.com/bytedance/lightseq/blob/master/lightseq/csrc/kernels/cuda/softmax_kernels.cu`

**通过 C++ 模板进行编译期参数调优**（Parameters tuning by using templates）：将数据类型 `T`、线程块维度 `block_dim` 以及每线程负责的元素个数 `ele_per_thread` 设为模板参数，使编译器能够展开循环、把数组放入寄存器并消除运行时分支。

幻灯片展示两个核心 Kernel 声明（分别针对常规长度与 $\le 64$ 极短长度的单 Warp 特化版本 `lt32`）：

```cuda
template <typename T, int block_dim, int ele_per_thread>
__global__ void ker_attn_softmax(T *inp, const T *attn_mask, int from_len,
                                 int to_len, bool mask_future) {

template <typename T, int block_dim, int ele_per_thread>
__global__ void ker_attn_softmax_lt32(T *inp, const T *attn_mask, int from_len,
                                      int to_len, bool mask_future) {
```

---

### Slide 26 · 代码示例：Softmax 前向 Kernel 的形状分发启动函数

![Slide 26：根据序列长度 to_len 动态分发模板化 Softmax Kernel 的启动函数](/assets/slides/lec08-transformer-acc/slide-26.jpg)

源码出处：`https://github.com/bytedance/lightseq/blob/master/lightseq/csrc/kernels/cuda/softmax_kernels.cu`

- **左侧**：复用模板声明（Parameters tuning by using templates），并在启动函数中按输入长度填入对应模板参数调用（Then call with parameters in launch）。
- **右侧完整启动代码**（`launch_attn_softmax<float>`）：根据 `to_len`（Key 序列长度）的分段阈值（32 / 64 / 128 / 256 / 512 / 1024）分派不同的 `grid_dim.x`、`block_dim` 与特化 Kernel：

```cuda
void launch_attn_softmax<float>(float *inp, const float *attn_mask,
                                int batch_size, int nhead, int from_len,
                                int to_len, bool mask_future,
                                cudaStream_t stream) {
  dim3 grid_dim(1, batch_size, nhead);
  if (to_len <= 32) {
    ker_attn_softmax_lt32<float, 32, 1><<<grid_dim, 32, 0, stream>>>(
        inp, attn_mask, from_len, to_len, mask_future);
  } else if (to_len <= 64) {
    ker_attn_softmax_lt32<float, 32, 2><<<grid_dim, 32, 0, stream>>>(
        inp, attn_mask, from_len, to_len, mask_future);
  } else if (to_len <= 128) {
    grid_dim.x = 16;
    ker_attn_softmax<float, 64, 2><<<grid_dim, 64, 0, stream>>>(
        inp, attn_mask, from_len, to_len, mask_future);
  } else if (to_len <= 256) {
    grid_dim.x = 32;
    ker_attn_softmax<float, 128, 2><<<grid_dim, 128, 0, stream>>>(
        inp, attn_mask, from_len, to_len, mask_future);
  } else if (to_len <= 512) {
    grid_dim.x = 64;
    ker_attn_softmax<float, 256, 2><<<grid_dim, 256, 0, stream>>>(
        inp, attn_mask, from_len, to_len, mask_future);
  } else if (to_len <= 1024) {
    grid_dim.x = 128;
    ker_attn_softmax<float, 512, 2><<<grid_dim, 512, 0, stream>>>(
        inp, attn_mask, from_len, to_len, mask_future);
  } else {
    throw std::runtime_error(
        "Sequence length greater than 512 is currently not supported");
  }
}
```

> 注：代码中最后一个 `else` 分支的报错字符串仍沿用早期版本的 `"Sequence length greater than 512 is currently not supported"`，实际分支已扩展支持至 `to_len <= 1024`。

---

## 四、核心技术三与四：混合精度参数更新与显存复用

### Slide 27 · 技术三：混合精度计算

![Slide 27：混合精度计算（FP16/FP8）在显存、带宽与算力上的三大收益](/assets/slides/lec08-transformer-acc/slide-27.jpg)

**技术三：混合精度计算**（Technique 3: Mixed-precision Calculation）：

- 现代 GPU 原生支持半精度（**FP16**）甚至 **FP8**（如 NVIDIA H100）。
- **三大核心收益**（Benefits）：
  1. **显存占用更低**：存储模型参数与激活数据所需显存减半 $\Longrightarrow$ 允许显著**增大批大小**（enlarge batch size）；
  2. **有效传输速率翻倍**：在相同显存带宽下，GPU 主存（HBM）与流多处理器（SM）之间单位时间可搬运更多数值元素；
  3. **算力峰值暴增**：相较于 FP32，FP16 借助 Tensor Core 可提供**最高达 8 倍的浮点算力**（more FLOPs for FP16, up to 8x more, compared to FP32）。

---

### Slide 28 · 能否全部数据都使用低精度？

![Slide 28：混合精度训练中优化器精度需求与 APEX 的局限性](/assets/slides/lec08-transformer-acc/slide-28.jpg)

**所有数据都可以全部使用低精度吗？**（Use low-precision for all data?）

- **前向与反向传播**（Forward / Backward）可以使用 **FP16** 或 **FP8**；
- **优化器（或训练器）中的参数梯度更新**（Gradient update in Optimizer / trainer）仍需要 **FP32**（因为学习率乘以梯度后的更新量往往极小，在 FP16 下易发生下溢丢失，导致训练不收敛）；
- **NVIDIA APEX** 库已为诸多神经网络层提供了自动混合精度（Automatic Mixed Precision）计算；
- **现有局限**：但在大语言模型（LLM）场景下，APEX 仍缺少针对混合精度参数更新的**细粒度显存布局与 Kernel 优化**。

---

### Slide 29 · 加速混合精度参数更新（LightSeq2 Trainer）

![Slide 29：传统混合精度更新与 LightSeq2 连续空间单 Kernel 更新对比](/assets/slides/lec08-transformer-acc/slide-29.jpg)

**加速混合精度参数更新**（Accelerated Mixed-Precision Update）：

- **原始方案**（Original，左侧）：
  - **Model** 持有分散存储的 FP16 参数 $p_1, p_2, p_3$，经 FP16 前向与反向传播生成分散的 FP16 梯度 $g_1, g_2, g_3$；
  - 每次更新时，需先将 $g_1, g_2, g_3$ 逐一拷贝并转换为 FP32 副本 $g_1', g_2', g_3'$（`16 -> 32 copy`）送入 **Trainer**；
  - **Trainer** 针对每个参数张量分别启动独立的 FP32 更新 Kernel，更新主权重副本 $p_1', p_2', p_3'$；
  - 最后再将 $p_1', p_2', p_3'$ 逐一转换并拷回模型的 FP16 参数 $p_1, p_2, p_3$（`16 <- 32 copy`）。
  - 缺陷：大量碎片化 Kernel 启动、额外显存占用以及频繁的数据类型拷贝。
- **LightSeq2 优化方案**（右侧）：
  - **零冗余指针链接**：在 Trainer 中预先分配两块**连续显存工作区**（`workspace`），分别存放全部模型的 FP16 梯度与 FP16 参数；模型内部的 $g_1, g_2, g_3$ 和 $p_1, p_2, p_3$ 仅作为指向连续工作区的视图链接（虚线框与 `link` 箭头标注：`Dotted lines: no actual memory storage`，不占用额外物理显存）。
  - **单次 Kernel 完成全模型更新**：借助连续内存空间，**仅需一次 Kernel 启动**（`Continuous space. Only one kernel launch`）即可更新整个模型的全部参数。
  - **计算与存储精度分离**：Kernel 内部读入 FP16 后在寄存器中以 **FP32 精度执行优化器计算**（`Calculation Precision: FP32`），更新结果直接以 **FP16 精度写回存储**（`Storage Precision: FP16`），彻底省去 16/32 位来回拷贝开销。

---

### Slide 30 · 技术四：显存复用——自注意力反向传播的 GPU 显存管理

![Slide 30：自注意力反向传播每一步中间梯度的生命周期与最小显存复用排布](/assets/slides/lec08-transformer-acc/slide-30.jpg)

**技术四：显存复用——自注意力反向传播的 GPU 显存管理**（Technique 4: Memory Reuse — GPU Memory Management for Self Attention Backward）。

记符号：$B$ 为批大小（batch size），$L$ 为序列长度（sequence length），$H$ 为隐藏层维度（hidden units），$N$ 为注意力头数。右侧图示按自上而下的反向传播步骤展示每个中间张量的内存槽位复用（实线框表示当前新写入的活跃缓冲区，虚线框表示本步读取后即释放、可被后续复用的缓冲区，绿色弧线表示数据流依赖）：

| 反向步骤 | 数学计算 | 显存分配与复用策略 |
| :--- | :--- | :--- |
| 1 | $\nabla Y = \nabla\text{Dropout}(\nabla \text{out})$ | 输入 $\nabla \text{out}$（大小 $B \times L \times H$），写入新槽位 $\nabla Y$（$B \times L \times H$） |
| 2 | $\nabla Z = \nabla Y^\top W_{\text{out}}$ | $\nabla \text{out}$ 在此路径中不再需要，**直接复用 $\nabla \text{out}$ 的槽位存放 $\nabla Z$**（图中注：`B × L × H, ∇out : not used again, reuse its memory`） |
| 3 | $\nabla Y = \text{Reshape}(\nabla Z)$ | **复用原 $\nabla Y$ 的槽位**存放重排后的 $\nabla Y$（图中注：`B × L × H, reuse memory for ∇Y`） |
| 4 | $\nabla S = \nabla Y V^\top,\; \nabla V = S^\top \nabla Y$ | 分配槽位存放 $\nabla V$（$BLH$）及注意力分数梯度 $\nabla S$（图中标注 `attentions : B × L² × H`，底部公式按多头记为 $BL^2N$） |
| 5 | $\nabla S = \nabla\text{Dropout}(\nabla S)$ | 在 $\nabla S$ 槽位上原地更新 |
| 6 | $\nabla S = \nabla\text{Softmax}(\nabla S)$ | 在 $\nabla S$ 槽位上原地更新 |
| 7 | $\nabla K = Q^\top \nabla S,\; \nabla Q = \nabla S^\top K$ | 前两块 $BLH$ 槽位已空闲，直接复用于 $\nabla K$ 与 $\nabla Q$ |
| 8（峰值瓶颈） | $\nabla \tilde{Q}, \nabla \tilde{K}, \nabla \tilde{V} = \text{Reshape}(\nabla Q, \nabla K, \nabla V)$ | 需同时保存输入 $(\nabla K, \nabla Q, \nabla V)$（共 $3BLH$）与输出 $(\nabla \tilde{K}, \nabla \tilde{Q}, \nabla \tilde{V})$（共 $3BLH$），此时输出直接**复用已不再需要的 $\nabla S$ 区域**！该步构成整个反向过程的显存**瓶颈**（**Bottleneck**） |
| 9 | $\nabla Y = \nabla \tilde{Q}^\top W_Q + \nabla \tilde{K}^\top W_K + \nabla \tilde{V}^\top W_V$ | 结果写回首个 $BLH$ 槽位 $\nabla Y$ |
| 10 | $\nabla \text{in} = \nabla\text{LayerNorm}(\nabla Y) + \nabla \text{out}$ | 写回首个 $BLH$ 槽位输出 $\nabla \text{in}$ |

**最小显存分配下界**（Least Memory Allocation，底部青色条）：整条自注意力反向链路仅需预先分配固定大小的共享缓冲区：

$$3BLH + \max\{BL^2N,\, 3BLH\}$$

图中将其直观切分为四段：`BLH | BLH | BLH | max{BL²N, 3BLH}`，彻底避免训练过程中频繁动态申请/释放显存带来的碎片与延迟。

---

## 五、Transformer 训练加速实验评估

### Slide 31 · 机器翻译训练：1.4–3.5× 加速（实验配置与批大小影响）

![Slide 31：WMT14 英德翻译任务上 LightSeq2 与 Fairseq+Apex 的加速比曲线](/assets/slides/lec08-transformer-acc/slide-31.jpg)

**机器翻译训练：1.4–3.5× 加速**（Machine Translation Training: 1.4-3.5x Speedup）。

- **任务示意图**（左上角）：Encoder-Decoder Transformer 批量处理（Batched Samples）英译德样本：
  - 输入英语：`You and me are like the devil and holy water.` / `Number of people serving as mentors` / `For the Player who Refuses to be Played`
  - 输出德语：`Du und ich, wir sind wie der Teufel und das Weihwasser.` / `Die Anzahl von Personen, die als Mentoren dienen` / `Für den Spieler, der sich weigert ausgespielt zu werden.`
- **实验配置表**（左下角）：

| 配置项 | 具体设置 |
| :--- | :--- |
| **数据集**（DataSet） | WMT14 English-German 机器翻译 |
| **模型**（Model） | Transformer：24 层 Encoder + 24 层 Decoder |
| **硬件**（Hardware） | 1 台节点，配备 8× NVIDIA A100 |
| **基线**（Baseline） | FairSeq（PyTorch）+ Apex（含优化算子） |

- **右侧加速比折线图分析**（横轴为 `Batch token size`：512、1024、2048、4096；纵轴为 `Speedup`，以 Fairseq 为 $1.0\times$）：
  - `Fairseq+Apex`（橙色虚线）仅提供约 $1.1\times$ 的微弱加速；
  - **LightSeq2**（绿色实线）在 `512` tokens 时取得近 **$3.5\times$** 加速，随批大小增大至 `4096` tokens 仍保持约 **$1.75\times$** 加速。
  - **趋势原因标注**：随着批大小增大（`Experiment with different batch sizes`），单次迭代中优化器更新的时间占比下降（`as trainer % ↓`），而不可融合的 cuBLAS GEMM 计算占比上升，因此相对加速比平缓回落。

---

### Slide 32 · 机器翻译训练：V100 与 A100 跨模型规模加速对比

![Slide 32：V100 与 A100 上 6e6d / 12e12d / 24e24d 三种深度模型的训练加速对比](/assets/slides/lec08-transformer-acc/slide-32.jpg)

页面展示 6 组子图，系统对比 **V100**（第一行 `(a) 6e6d`、`(b) 12e12d`、`(c) 24e24d`）与 **A100**（第二行 `(d) 6e6d`、`(e) 12e12d`、`(f) 24e24d`）在不同批 token 数下的训练加速比（基线为 Fairseq 与 Fairseq+Apex）：

- **V100 加速比范围**：**1.4–2.8×**（6e6d 最高约 2.4×，12e12d 约 3.1× 至 1.5×，24e24d 约 2.8× 至 1.7×）；
- **A100 加速比范围**：**1.5–3.5×**（6e6d 约 3.1× 至 1.5×，12e12d 约 3.1× 至 1.7×，24e24d 约 3.5× 至 1.75×）；
- **硬件对比洞察**：**A100 在 GEMM 矩阵乘法上效率更高**（`A100 is more efficient in GEMM`），这意味着在原始框架中，非 GEMM 算子与启动开销在 A100 上的相对瓶颈更加突出，因而 LightSeq2 对非 GEMM 算子的融合优化在 A100 上释放出更大的端到端加速比。
- **规模规律**（底部总结）：**模型规模越大 $\Longrightarrow$ 加速比越高**（`Model Size ↑ ==> Speedup ↑`）。

---

### Slide 33 · GPU 训练时间线可视化对比（Fairseq vs. LightSeq）

![Slide 33：NVIDIA Profiler 下 Fairseq（457ms）与 LightSeq（214ms）单步训练时间线对比](/assets/slides/lec08-transformer-acc/slide-33.jpg)

**GPU 训练过程可视化**（Visualization of Training on GPU）。页面通过 GPU Profiler 时间线直观对比单次训练迭代的执行情况：

- **Fairseq 总耗时**：**457 ms**（上方时间线，实测约 `456.936 ms`）；
- **LightSeq 总耗时**：**214 ms**（下方时间线，实测约 `213.784 ms`，提速超 2.1×）。
- 红色箭头逐一对应标出单步训练的六个连续阶段：
  1. `encoder fw`（编码器前向）
  2. `decoder fw`（解码器前向）
  3. `output projection`（词表输出投影与损失计算）
  4. `decoder bw`（解码器反向）
  5. `encoder bw`（编码器反向）
  6. `optimize`（优化器参数更新）
- **视觉观察**：在 Fairseq 的时间线中，各阶段（尤其是 `decoder fw` 和 `optimize`）充斥着海量细碎的 Kernel 启动间隙（大量竖直细条与空闲留白）；而 LightSeq 的时间线极为紧凑，算子数量锐减，GPU 计算单元保持高密度持续满载，其中 `optimize` 阶段更是从长达百余毫秒被压缩至极短的单 Kernel 执行块。

---

### Slide 34 · 训练加速拆解：各阶段耗时与单算子加速比

![Slide 34：训练各阶段耗时柱状对比与核心算子加速比汇总表](/assets/slides/lec08-transformer-acc/slide-34.jpg)

**训练加速拆解**（Training Speedup Breakdown）。测试任务：WMT14 英德机器翻译（后续几页如无另注均沿用同套评测设置）。

- **左侧柱状图：各训练阶段耗时对比**（Time cost for each training stages，单位 ms，蓝色柱为 Fairseq，绿色柱为 LightSeq2）：
  - **Forward**（前向传播）：Fairseq 约 48 ms $\to$ LightSeq2 约 13 ms；
  - **Backward**（反向传播）：Fairseq 约 71 ms $\to$ LightSeq2 约 37 ms；
  - **Synchronize**（多卡梯度同步）：两者均很短（约 3–4 ms），LightSeq2 略低；
  - **Update**（参数更新）：Fairseq 约 62 ms $\to$ LightSeq2 约 19 ms。
- **右侧表格：核心单算子加速比**（Operator Speedup）：

| 算子（Operator） | 加速比（Speedup） |
| :--- | :---: |
| **LayerNorm** | **4×** |
| **Softmax** | **2.5–3.4×** |
| **Dropout** | **1.1–2.5×** |
| **Trainer** | **2.3×** |

---

### Slide 35 · 多机多卡与深层模型的可扩展性：1.12–1.41× 加速

![Slide 35：多节点扩展（1×8 至 5×8 A100）与深层模型（24e24d 至 60e60d）的加速比曲线](/assets/slides/lec08-transformer-acc/slide-35.jpg)

**可扩展性：1.12–1.41× 加速**（Scalability: 1.12-1.41x Speedup）。

- **左图：1 至 5 台工作节点的扩展性**（Speedup on 1 to 5 workers, each has 8x A100）：
  - 横轴为 GPU 总数（`1×8`、`2×8`、`3×8`、`4×8`、`5×8`，即 8 卡至 40 卡 A100），纵轴为相对 Fairseq 的加速比。
  - 在 `1×8` 单机 8 卡上取得约 **$1.41\times$** 加速；随着跨机节点数增加至 `5×8`（40 卡），由于跨机网络梯度同步通信时间占比上升，端到端加速比平缓过渡至约 **$1.14\times$**，仍稳定优于 Fairseq。
- **右图：不同层数超深模型的扩展性**（Speedup of Models with different layers）：
  - 横轴为模型深度配置：`24e24d`、`36e36d`、`48e48d`、`60e60d`（最高达 120 层 Transformer）。
  - LightSeq2 在从 48 层到 120 层的超深架构上持续保持 **$1.12\times \sim 1.22\times$** 的稳定加速。

---

### Slide 36 · 训练显存占用对比：节省约 6 GB 显存

![Slide 36：Transformer Base 与 Transformer Large 40 分钟训练过程中的 GPU 显存占用曲线](/assets/slides/lec08-transformer-acc/slide-36.jpg)

**训练显存开销：减少 6 GB**（Training Memory Cost: 6G less）。两张图均追踪 40 分钟训练时长（横轴 `Time (min)`）内的 GPU 显存占用（纵轴 `GPU Memory (GB)`），橙色点线为 Fairseq，绿色实线为 LightSeq2：

- **左图：Transformer Base**
  - Fairseq 显存占用稳定在约 **17 GB**；
  - LightSeq2 显存占用稳定在约 **10.5 GB**，节省超过 **6 GB**（降幅近 38%）。
- **右图：Transformer Large**
  - Fairseq 显存占用稳定在约 **23 GB**；
  - LightSeq2 显存占用稳定在约 **16.5 GB**，同样节省超过 **6 GB**。
- **工程意义**：显存的显著压缩直接得益于算子融合消除中间激活与技术四的反向显存复用机制，同时曲线高度平稳，无碎片增长波动。

---

### Slide 37 · GPT-2 训练：1.6–1.9× 加速

![Slide 37：WikiText 上 GPT-2 Large 在 V100 与 A100 上的训练加速对比](/assets/slides/lec08-transformer-acc/slide-37.jpg)

**GPT-2 训练：1.6–1.9× 加速**（GPT2 Training: 1.6-1.9x Speedup）。

- **任务与架构示意图**（左上角）：纯解码器（**Decoder-only**）自回归语言模型，采用因果下三角注意力连线：输入 `"Would you please come"`，逐位预测下一个词 `"you please come here"`。
- **实验配置表**（左下角）：

| 配置项 | 具体设置 |
| :--- | :--- |
| **数据集**（DataSet） | WikiText |
| **模型**（Model） | GPT2 |
| **硬件**（Hardware） | 1 台节点，配备 8× V100 / A100 |
| **基线**（Baseline） | Hugging Face（PyTorch） |

- **右侧两条折线图**（横轴 `Batch size`：8、16、24；纵轴为相对 Hugging Face 的 `Speedup`）：
  - **V100 上的 GPT-2 Large**（中图）：取得 **1.7–1.8×** 加速，随批大小从 8 增至 24 加速比小幅上升（约 1.72× 升至 1.84×）。
  - **A100 上的 GPT-2 Large**（右图）：取得 **1.6–1.9×** 加速，批大小从 8 增至 24 时加速比从约 1.63× 稳步提升至超 1.9×。

---

### Slide 38 · 复述识别（BERT）：1.28–1.44× 加速与 DeepSpeed 差异对比

![Slide 38：MRPC 任务上 BERT 训练加速比及 LightSeq2 与 DeepSpeed 覆盖范围对比](/assets/slides/lec08-transformer-acc/slide-38.jpg)

**复述识别（Paraphrase Identification）：1.28–1.44× 加速**。

- **任务示意图**（左上角）：纯编码器（**Encoder-only**）双句分类任务，输入句子对（`"Those who only had surgery lived an average of 46 months."` 与 `"For those who got surgery alone, median survival was 41 months."`），判别语义等价（`Equivalent`）还是不同（`Different`）。
- **实验配置表**（左下角）：

| 配置项 | 具体设置 |
| :--- | :--- |
| **数据集**（DataSet） | Microsoft Research Paraphrase Corpus（MRPC） |
| **模型**（Model） | BERT |
| **硬件**（Hardware） | 1 台节点，配备 8× V100 |
| **基线**（Baseline） | Hugging Face（PyTorch）、DeepSpeed（Kernel Fusion） |

- **右上角加速比对比图**（横轴为 `BERT-Base` 与 `BERT-Large`，以 Hugging Face 为 $1.0\times$）：
  - DeepSpeed（橙色虚线）相对 Hugging Face 约 $1.14\times$（BERT-Base）与 $1.23\times$（BERT-Large）；
  - LightSeq2（绿色实线）达到约 $1.64\times$（BERT-Base）与 $1.58\times$（BERT-Large）；
  - **相对 DeepSpeed 的额外提速**：在 BERT-Base 上快 **1.44×**，在 BERT-Large 上快 **1.28×**。
- **右下角差异表：LightSeq2 与 DeepSpeed 的主要区别**（LightSeq2 vs DeepSpeed Major Differences）：

| 加速库（Library） | Criterion（损失算子） | Embedding（嵌入层） | Trainer（训练器） |
| :--- | :---: | :---: | :---: |
| **DeepSpeed** | ✘ | ✘ | ✘ |
| **LightSeq2** | ✔ | ✔ | ✔ |

DeepSpeed 仅融合了 Transformer 编码器层内部算子，而 LightSeq2 将融合优化覆盖到了 Criterion、Embedding 与 Trainer 全链路，因而进一步拉开差距。

---

### Slide 39 · 图像分类：Vision Transformer（ViT）架构示意

![Slide 39：Vision Transformer 图像分类背景过渡页](/assets/slides/lec08-transformer-acc/slide-39.jpg)

**图像分类：Vision Transformer（ViT）**（Image Classification: Vision Transformer (ViT)）。

- 底部引用来源：`Vision Transformer for Image classification from google AI blog`（出自 Google AI 博客关于 ViT 图像分类的经典动态演示页，原幻灯片中嵌入了建筑图像切块送入 Transformer Encoder 的动画，静态导出为首帧淡显画面）。

---

### Slide 40 · ViT 图像分类训练：1.2–1.7× 加速

![Slide 40：CIFAR-10 上 ViT Base 与 ViT Large 训练加速曲线](/assets/slides/lec08-transformer-acc/slide-40.jpg)

**图像分类：1.2–1.7× 加速**（Image Classification: 1.2-1.7x Speedup）。

- **任务示意图**（左上角）：将输入建筑照片切分为图像块序列（**Patches**），送入纯 **Encoder**，输出分类标签（候选类别：`Bird`、`Ball`、`Building`、`Car`，箭头指向 `Building`）。
- **实验配置表**（左下角）：

| 配置项 | 具体设置 |
| :--- | :--- |
| **数据集**（DataSet） | CIFAR-10 |
| **模型**（Model） | Vision Transformer（ViT） |
| **硬件**（Hardware） | 1 台节点，配备 8× V100 |
| **基线**（Baseline） | Hugging Face（PyTorch） |

- **右侧加速比折线图**（横轴 `Batch size`：16、32、64、128、256）：
  - **ViT Base**：从 Batch size 16 时的约 **$1.74\times$** 随批大小增大降至 256 时的约 **$1.2\times$**；
  - **ViT Large**：从 Batch size 16 时的约 **$1.55\times$** 降至 256 时的约 **$1.16\times$**。
- **右下角趋势规律**：**批大小（即图像块总数 `#Patches`）增大 $\Longrightarrow$ 相对加速比下降**（`Batch Size (#Patches) ↑ ==> Speedup ↓`），原因与翻译实验一致：大批次下矩阵乘法计算占比上升，非 GEMM 融合带来的相对提速比例随之收敛。

---

### Slide 41 · Transformer 训练加速核心技术总结

![Slide 41：Transformer 训练加速三大支柱与四项关键技术总结图](/assets/slides/lec08-transformer-acc/slide-41.jpg)

**Transformer 训练加速总结**（Summary for Accelerating Transformer Training）。

页面上方归纳训练优化的**三大支柱**（附图标示意）：
1. **高性能前向与反向 Kernel**（High performance Kernels for Forward and Backward）：如将反向 $\nabla y$ 经融合的 `Dropout + ReLU` 直接输出 $\nabla x$；
2. **高效参数更新**（Efficient Parameter Update）：通过单次 `fp32+` Kernel 完成梯度 $g$ 到参数 $p$ 的混合精度更新；
3. **显存管理**（Memory Management）：在 $\nabla z \to (\times) \to \nabla y \to (\text{LayerNorm}) \to \nabla x$ 链路中复用释放的缓冲区（Reuse Memory）。

页面下方提炼支撑上述三大支柱的**四项关键技术**（key techniques）：
- **算子融合**（Kernel Fusion）：合并矩阵乘法（matmul）之外的各类非 GEMM Kernel；
- **代数变换**（Algebraic Transformation）：重写归约公式以减少线程同步次数；
- **混合精度计算**（Mix-precision calculation）：尽可能在计算与存储中使用半精度；
- **显存复用**（Memory reuse）：依赖具体模型计算图结构进行静态缓冲规划。

---

## 六、Transformer 快速推理与分层自回归搜索（HARS）

### Slide 42 · Transformer 快速推理代表工作

![Slide 42：Transformer 快速推理两篇代表论文（LightSeq 与 TurboTransformers）](/assets/slides/lec08-transformer-acc/slide-42.jpg)

**Transformer 快速推理**（Fast Inference for Transformer），两篇里程碑式系统论文：

1. ***LightSeq: A High Performance Inference Library for Transformers***
   - 作者：Xiaohui Wang, Ying Xiong, Yang Wei, Mingxuan Wang, Lei Li
   - 会议：**NAACL 2021**
2. ***TurboTransformers: An Efficient GPU Serving System For Transformer Models***
   - 作者：Jiarui Fang, Yang Yu, Chengduo Zhao, Jie Zhou
   - 会议：**PPoPP 2021**

---

### Slide 43 · 推理阶段：束搜索（Beam Search）

![Slide 43：推理阶段束搜索（Beam Search）核心四步算法](/assets/slides/lec08-transformer-acc/slide-43.jpg)

**推理：束搜索**（Inference: Beam Search）。解码目标是寻找条件概率最大的输出序列：

$$\arg\max_{y} P(Y \mid X)$$

束搜索算法流程包含四步：
1. 从空序列集合 $S$ 开始（`start with empty S`）；
2. 在每一步解码中，仅保留当前得分最高的 $k$ 条部分序列（`at each step, keep k best partial sequences`）；
3. 对这 $k$ 条部分序列各执行一步前向生成，向后扩展一个新 token（`expand them with one more forward generation`）；
4. 收集所有新生成的部分候选序列，并从中筛选保留前 $k$ 优序列（`collect new partial results and keep top-k`）。

---

### Slide 44 · 束搜索代码示例（TensorFlow 实现）

![Slide 44：基于 TensorFlow 的单步束搜索核心实现代码](/assets/slides/lec08-transformer-acc/slide-44.jpg)

页面以 TensorFlow 伪代码展示传统束搜索单步解码的三个标准步骤：计算对数概率并累加、在展平后的 `beam_size * vocab_size` 空间上执行全量 `top_k` 排序、以及根据胜出束编号刷新解码器 KV Cache。

```python
# 1.compute next token log probability
log_token_prob = tf.nn.log_softmax(logit) # [batch_size, beam_size, vocab_size]
log_seq_prob += log_token_prob # [batch_size, beam_size, vocab_size]
log_seq_prob = tf.reshape(log_seq_prob, [-1, beam_size * vocab_size])
# 2. compute the top k sequence probability for each batch sequence
topk_log_probs, topk_indices = tf.nn.top_k(log_seq_prob, k=K)
# 3. refresh the cache (decoder key and values) based on beam id
refresh_cache(cache, topk_indices)
```

---

### Slide 45 · 面向解码的分层自回归搜索（HARS）核心思想

![Slide 45：分层自回归搜索（HARS）通过检索加精排降低 Beam Search 排序复杂度](/assets/slides/lec08-transformer-acc/slide-45.jpg)

**面向解码的分层自回归搜索（HARS）**（Hierarchical Auto Regressive Search (HARS) for decoding）：

- **束搜索单步包含两项核心计算**：
  - 使用 Softmax 计算词表中每个 token 的条件概率；
  - 按序列概率选出前 $k$ 条最优束（top-$k$ beams）——这一步**需要对 $k \times V$ 个元素进行排序**（`need sorting k*V elements!`），当词表 $V$ 达数万乃至十万级时，全量 Top-$k$ 排序在 GPU 上成为严重的性能瓶颈。
- **加速核心思想：用于解码的 HARS**：
  - 引入**粗检索**（retrieve）与**精重排**（re-rank）两阶段架构，先用高度并行的归约与过滤剔除绝大多数不可能进入 Top-$k$ 的低分候选，再仅对极少数候选元素排序，大幅降低计算复杂度与显存写回开销。

---

### Slide 46 · HARS 检索阶段（Retrieve Step）

![Slide 46：HARS 检索阶段四步算法与直接排序对比示意图](/assets/slides/lec08-transformer-acc/slide-46.jpg)

**HARS —— 检索阶段**（HARS - Retrieve step）：

1. 将每个 beam 内的 logits 划分为 **$k$ 个小组**（`Divide logits into k groups.`）。
2. 计算第 $i$ 组的最大值，记为 **$m_i$**（图中以红色数字标出：`Calculate the maximum of group i, denoted as m_i, marked red`）。
3. 在每个 beam 内，计算所有组最大值 $m_i$ 的**最小值**，将其作为粗略的第 $k$ 大阈值，记为 **$\mathcal{R}$**（`Calculate the minimum of m_i in each beam, denoted as rough top-kth logit R.`）。
   - **正确性保证**：既然每个小组里都至少有 1 个数 $\ge \mathcal{R}$，且共有 $k$ 个互不相交的小组，那么整个 beam 内至少存在 $k$ 个元素 $\ge \mathcal{R}$；因此**任何严格小于 $\mathcal{R}$ 的元素绝无可能进入全局 Top-$k$**，可以安全丢弃而零精度损失！
4. 筛选出大于（实际实现包含等于）$\mathcal{R}$ 的候选 logits，仅将这些极少数候选写回 GPU 全局显存（`Select logits larger than R and write them into GPU memory.`）。

**右侧对比图解**：
- 上框 `Directly sorting`：将 $2 \times 8 = 16$ 个 logits 全部拉平排序 `[1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 7, 8]`；
- 下框 `Retrieve-1 -> Retrieve-2 -> Re-rank`：先分组求极值并过滤，16 个元素瞬间压缩为 5 个候选 `[4, 4, 5, 7, 8]`，最后仅对这 5 个元素重排。

---

### Slide 47 · HARS 重排阶段（Re-rank Step）

![Slide 47：HARS 重排阶段对检索出的候选集合执行精确排序](/assets/slides/lec08-transformer-acc/slide-47.jpg)

**HARS —— 重排阶段**（HARS - Re-rank step）：

- **仅对检索阶段保留下来的候选 logits 执行精确重排**（排序，`Re-rank (sorting) on candidate logits`）。
- 如图右侧底部 `Re-rank` 步骤所示，候选集规模从原本的 $k \times V$ 骤降至极小常数级（本例从 16 降至 5 个元素 `[4, 4, 5, 7, 8]`），排序结果与全量直接排序**数学上完全等价**，但耗时大幅缩减。

---

### Slide 48 · HARS 解码示例（步骤 1）：原始 Logits 矩阵

![Slide 48：HARS 解码演练步骤 1——Beam size=2、Vocab size=8 的原始 Logits 矩阵](/assets/slides/lec08-transformer-acc/slide-48.jpg)

**HARS 解码示例**（HARS Decoding Example）：

- 给定原始 logits 矩阵，设 **束宽 Beam size $= 2$**、**词表大小 Vocab size $= 8$**（共 16 个待选分数）：

| Beam 编号 | Token 0 | Token 1 | Token 2 | Token 3 | Token 4 | Token 5 | Token 6 | Token 7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Beam 0** | 2 | 4 | 2 | 4 | 3 | 5 | 1 | 2 |
| **Beam 1** | 1 | 3 | 7 | 4 | 1 | 5 | 8 | 6 |

---

### Slide 49 · HARS 解码示例（步骤 2）：按 Beam 分组划分

![Slide 49：HARS 解码演练步骤 2——每个 Beam 内的 8 个 logits 划分为 2 组](/assets/slides/lec08-transformer-acc/slide-49.jpg)

**HARS 解码示例**：

- **对每个 beam，将其 8 个 logits 划分为 2 个小组**（`For each beam, divide the eight logits into two groups.`），因为目标束宽 $k = 2$。
- 图中通过不同底色标出各组归属：
  - **Beam 0**：浅米色组 `{2, 4, 3, 1}`（列 0, 1, 4, 6）；浅绿色组 `{2, 4, 5, 2}`（列 2, 3, 5, 7）。
  - **Beam 1**：明黄色组 `{1, 4, 1, 8}`（列 0, 3, 4, 6）；浅橙色组 `{3, 7, 5, 6}`（列 1, 2, 5, 7）。

---

### Slide 50 · HARS 解码示例（步骤 3）：计算每组最大值

![Slide 50：HARS 解码演练步骤 3——并行计算每个分组内的最大值并标红](/assets/slides/lec08-transformer-acc/slide-50.jpg)

**HARS 解码示例**：

- **并行计算每个小组的最大值**（`Calculate the maximum of each group.`），图中以红色粗体标出各组最大值 $m_i$：
  - **Beam 0**：浅米色组最大值为 **4**，浅绿色组最大值为 **5**；
  - **Beam 1**：浅橙色组最大值为 **7**，明黄色组最大值为 **8**。

---

### Slide 51 · HARS 解码示例（步骤 4）：求各组最大值的最小值作为阈值

![Slide 51：HARS 解码演练步骤 4——计算各 Beam 组最大值的最小值作为筛选阈值](/assets/slides/lec08-transformer-acc/slide-51.jpg)

**HARS 解码示例**：

- **对每个 beam，计算其各组最大值的最小值**（`For each beam, calculate the minimum of each group's maximum.`），得到各 beam 的粗略第 $k$ 大下界阈值 $\mathcal{R}$：
  - **Beam 0**：$\mathcal{R}_0 = \min(4, 5) = \mathbf{4}$（图中标红数字 `4`）；
  - **Beam 1**：$\mathcal{R}_1 = \min(7, 8) = \mathbf{7}$（图中标红数字 `7`）。

---

### Slide 52 · HARS 解码示例（步骤 5）：标记大于等于阈值的候选 Logits

![Slide 52：HARS 解码演练步骤 5——标出不小于各自 Beam 阈值的候选元素](/assets/slides/lec08-transformer-acc/slide-52.jpg)

**HARS 解码示例**：

- **对每个 beam，筛选大于（含等于）上一步所得最小阈值的 logits**（`For each beam, select logits larger than the minimum in previous step.`）：
  - **Beam 0**（阈值 $\mathcal{R}_0 = 4$）：标红选中 **4**、**4**、**5**（共 3 个元素，其余 5 个元素 `2, 2, 3, 1, 2` 均严格小于 4，直接淘汰）；
  - **Beam 1**（阈值 $\mathcal{R}_1 = 7$）：标红选中 **7**、**8**（共 2 个元素，其余 6 个元素 `1, 3, 4, 1, 5, 6` 均严格小于 7，直接淘汰）。

---

### Slide 53 · HARS 解码示例（步骤 6）：过滤非候选元素

![Slide 53：HARS 解码演练步骤 6——清除被淘汰元素，仅保留 5 个候选 Logits](/assets/slides/lec08-transformer-acc/slide-53.jpg)

**HARS 解码示例**：

- **完成过滤并仅保留候选 logits**（`For each beam, select logits larger than the minimum in previous step.`）：
  - 图中所有未选中的格子被清空，整个 $2 \times 8$ 矩阵中仅剩 **5 个候选元素**写回缓冲区：Beam 0 的 `4, 4, 5` 与 Beam 1 的 `7, 8`。

---

### Slide 54 · HARS 解码示例（步骤 7）：仅对 5 个候选 Logits 重排

![Slide 54：HARS 解码演练步骤 7——仅对 5 个候选 Logits 执行排序](/assets/slides/lec08-transformer-acc/slide-54.jpg)

**HARS 解码示例**：

- **仅需对这 5 个候选 logits 进行重排**（`Re-rank only on five logits`）：
  - 排序后的紧凑数组为 `[4, 4, 5, 7, 8]`（保留各自来源分组底色），直接读取末尾最大的 2 个元素 `8` 与 `7` 即可精确得到 Top-2 结果。
  - 相比全量排序 16 个元素，候选规模压缩超过 3 倍；在实际大词表（如 $V = 32{,}000$ 或 $50{,}000$）场景下，过滤压缩比可达数百甚至上千倍。

---

### Slide 55 · GPU 推理实现的关键工程细节

![Slide 55：GPU 推理实现中的显存共享、FP16、向量化与无梯度模式细节](/assets/slides/lec08-transformer-acc/slide-55.jpg)

**GPU 推理实现细节**（Details in GPU Inference Implementation）：

- **跨层共享张量显存**（share tensor memory across layers）：因为推理无需保留各层激活用于反向求导，不同 Transformer 层可以循环复用同一块静态显存缓冲。
- **混合精度计算**（mixed precision computation）：绝大部分算子采用 **FP16** 执行计算以充分发挥 Tensor Core 吞吐。
- **向量化访存指令**（Using `float4` and `half2` to increase bandwidth）：通过 `float4`（128 位单精度向量）与 `half2`（32 位双半精度打包指令）合并访存事务并提升有效显存带宽。
- **免存中间激活与梯度**（No need to keep intermediate results and gradients during inference）：效果等同于 PyTorch 中的 `with torch.no_grad()`，大幅缩减峰值显存占用。

---

## 七、软件架构、生态集成、推理评测与全讲总结

### Slide 56 · LightSeq 软件架构分层

![Slide 56：LightSeq 从底层 CUDA Kernel 到顶层 Python API 与模型库的四层软件架构](/assets/slides/lec08-transformer-acc/slide-56.jpg)

**LightSeq 软件架构**（LightSeq Software Architecture）自底向上分为四个清晰层级，并在右侧按对外可见性标注为 **Public APIs**（蓝框）、**Internal APIs**（红框）与 **3rd Party**（灰框）：

1. **CUDA Kernel 层**（Internal APIs + 3rd Party）：
   - 左侧 **LightSeq2 Kernel**（绿色内部核函数）：`Softmax FW`、`Softmax BW`、`Dropout BW`、`...`；
   - 右侧第三方高性能库（3rd Party）：**cuBLAS**（矩阵乘法）、**CUB**（高性能并行归约/扫描原语）。
2. **C++ Operator 层**（Internal APIs）：
   - 将底层 CUDA Kernel 封装为面向对象的高层 C++ 算子模块：`Encoder`、`Decoder`、`Softmax`、`Embedding`、`Trainer`、`...`。
3. **底层 Python API 层**（Public APIs）：
   - 暴露对应的 Python 模块接口：`Encoder`、`Decoder`、`Softmax`、`Embedding`、`Trainer`、`...`，供框架灵活调用。
4. **顶层 Python API 层**（Public APIs）：
   - 左侧 **LightSeq Model Zoo**：开箱即用的加速模型库，覆盖 `Transformer`、`BERT`、`GPT2`、`ViT`、`...`；
   - 右侧 **Model Translator**（对接 3rd Party 生态）：内置模型权重与结构转换工具，支持从 **Hugging Face**、**Fairseq**、**DeepSpeed** 等主流生态一键迁移至 LightSeq。

---

### Slide 57 · API 示例：无缝替换 HuggingFace BERT 层

![Slide 57：三步将 HuggingFace BERT 编码器层替换为 LightSeq2 加速层的 Python 代码示例](/assets/slides/lec08-transformer-acc/slide-57.jpg)

**API 示例：HuggingFace BERT**（API Example: HuggingFace BERT）。用户只需三步即可零侵入地将 HuggingFace 模型中的原生层替换为 LightSeq2 加速层：

- **步骤 1**：导入 LightSeq（`Step 1: import LightSeq`）；
- **步骤 2**：配置并实例化加速模型/层（`Step 2: Config and define your model/layer`）；
- **步骤 3**：直接替换原 HuggingFace 对应层（`Step 3: Replace HuggingFace Layer`）。

```python
from lightseq.training import LSTransformerEncoderLayer

config = LSTransformerEncoderLayer.get_config(
    model="bert-base",
    max_batch_tokens=4096,
    max_seq_len=512,
    fp16=True,
    local_rank=0)

ls_layer = LSTransformerEncoderLayer(config)

# replace the 1st Hugging Face layer with LightSeq2
bert_model.layer[0] = ls_layer
```

---

### Slide 58 · LightSeq 与 Fairseq 集成（单机训练命令）

![Slide 58：使用 lightseq-train 与 ls_ 前缀无缝对接 Fairseq 的训练命令](/assets/slides/lec08-transformer-acc/slide-58.jpg)

**LightSeq + Fairseq 集成**（LightSeq + Fairseq Integration）：

- **无缝兼容**：LightSeq 可与 Fairseq 无缝协同工作（`LightSeq can be seamlessly used with Fairseq`）；
- **最小改动**：只需将启动命令改为 `lightseq-train`，并在模型架构、优化器与损失函数参数前添加 `ls_` 前缀即可开启全链路 GPU 加速（`Training: lightseq-train, using prefix ls_`）：

```bash
lightseq-train DATA_SET \
    --task translation \
    --arch ls_transformer_wmt_en_de_big_t2t \
    --optimizer ls_adam \
    --criterion ls_label_smoothed_cross_entropy \
    --OTHER_PARAMS
```

---

### Slide 59 · LightSeq + Fairseq + DeepSpeed 联合集成

![Slide 59：LightSeq 兼容 Fairseq 缓存、Apex 与 DeepSpeed 的联合分布式训练命令](/assets/slides/lec08-transformer-acc/slide-59.jpg)

**LightSeq + Fairseq 集成（进阶兼容特性）**：

- LightSeq 为 Fairseq 全面加速了 Transformer 的 `embedding`、`encoder`、`decoder`、`Adam` 优化器以及 `cross entropy` 损失算子；
- 完整兼容 Fairseq 的推理缓存（`cache`）与束重排（`reorder`）机制；
- 可在 Fairseq 中与 **Apex** 及 **DeepSpeed** 组合叠加使用（结合 LightSeq 的单卡算子极速优化与 DeepSpeed 的分布式/ZeRO 显存扩展能力）：

```bash
deepspeed ds_fairseq.py DATA_SET \
    --user-dir fs_modules \
    --deepspeed_config deepspeed_config.json \
    --task translation \
    --arch ls_transformer_wmt_en_de_big_t2t \
    --optimizer ls_adam \
    --criterion ls_label_smoothed_cross_entropy \
    --OTHER_PARAMS
```

---

### Slide 60 · GPU 算子耗时占比对比（GPU Occupation）

![Slide 60：优化前后 GPU 核函数时间占比饼图——GEMM 占比从 24.5% 提升至 87.0%](/assets/slides/lec08-transformer-acc/slide-60.jpg)

**GPU 算子耗时占比**（GPU Occupation）：

- **核心结论**：**LightSeq 极大降低了非 GEMM 核函数在 GPU 执行时间中的占比**（`LightSeq greatly reduces the proportion of kernels other than GEMM.`）。
- **左右饼图精确数据对比**：

| 优化前（左图）算子类别 | 耗时占比 | 优化后 LightSeq（右图）算子类别 | 耗时占比 |
| :--- | :---: | :--- | :---: |
| **Cast**（精度转换） | 39.7% | **GEMM**（矩阵乘法） | **87.0%** |
| **Others**（其他杂项算子） | 30.1% | **Cache Refreshing**（KV 缓存刷新） | 6.4% |
| **GEMM**（矩阵乘法） | 24.5% | **Layer Normalization**（层归一化） | 3.6% |
| **Top-k**（束搜索排序） | 3.2% | **HARS**（分层自回归搜索） | 2.9% |
| **Element-wise Sum**（逐元素加） | 2.5% | **Others**（其他） | 0.1% |

优化前近 75.5% 的 GPU 时间都浪费在类型转换和零碎非矩阵算子上；经 LightSeq 融合与 HARS 优化后，GPU 高达 **87.0%** 的时间都在全速运行高吞吐的 GEMM 计算，逼近硬件算力天花板。

---

### Slide 61 · 机器翻译推理性能：最高 14× 加速

![Slide 61：机器翻译推理中 LightSeq 与 FasterTransformer、PyTorch、TensorFlow 的加速比曲线](/assets/slides/lec08-transformer-acc/slide-61.jpg)

**机器翻译推理：14× 加速**（Machine Translation Inference: 14x speedup）。

- **核心结论**：**LightSeq 在绝大多数配置下均领先其他框架，在大批大小（large batch size）下优势尤为明显**（`LightSeq outperforms others in most cases, especially in large batch size.`）。
- **折线图细节解析**（横轴为 `(Batch size, Seq len)` 组合，从 `(1, 32)`、`(1, 64)`、`(8, 32)`、`(8, 64)`、`(32, 32)`、`(32, 64)`、`(64, 32)`、`(64, 64)`、`(128, 32)` 至 `(128, 64)`；纵轴为以 TensorFlow 为 $1\times$ 基线的 `Speedup`）：
  - **TensorFlow**（黑色点线）与 **PyTorch**（灰色点划线）均贴近 $1\times$ 水平线；
  - **FasterTransformer**（灰色虚线）在极小批 `(1, 32)` 时约 $16\times$、`(1, 64)` 时约 $15\times$，但进入中大批次（如 `(32, 32)` 及以上）后跌至 $6.5\times \to 3.2\times$；
  - **LightSeq**（粉色实线）在 `(1, 32)` 下达到 **$14\times$** 加速，并在 `(8, 32)` 及以上的所有中大 `(Batch size, Seq len)` 配置下全面超越 FasterTransformer（如 `(32, 32)` 约 $9\times$，`(128, 64)` 仍保持约 $4.3\times$）。

---

### Slide 62 · GPT-2 推理性能：最高 6× 加速

![Slide 62：GPT-2 推理中 LightSeq 与 FasterTransformer、TensorFlow 的加速比曲线](/assets/slides/lec08-transformer-acc/slide-62.jpg)

**GPT-2 推理：6× 加速**（GPT2 Inference: 6x speedup）。

- **核心结论**：**LightSeq 在绝大多数情况下优于其他推理引擎**（`LightSeq outperforms others in most cases`）。
- **折线图细节解析**（横轴为 `(Batch size, Seq len)`：`(1, 32)`、`(1, 64)`、`(32, 32)`、`(32, 64)`、`(128, 32)`、`(128, 64)`；纵轴以 TensorFlow 为 $1\times$ 基准）：
  - **TensorFlow**（黑色点线）：固定为 $1.0\times$ 基准；
  - **FasterTransformer**（灰色虚线）：从 `(1, 32)` 约 $5.35\times$ 降至 `(128, 64)` 约 $3.18\times$；
  - **LightSeq**（粉色实线）：在 `(1, 32)` 取得超过 **$6.2\times$** 加速，在 `(1, 64)`（约 $5.9\times$）、`(32, 32)`（约 $5.6\times$）、`(32, 64)`（约 $4.55\times$）与 `(128, 32)`（约 $4.23\times$）均显著领先 FasterTransformer，仅在最大负载 `(128, 64)` 处略低于 FasterTransformer（约 $2.9\times$ vs. $3.18\times$）。

---

### Slide 63 · 全讲总结：训练优化三维度与解码加速

![Slide 63：全讲总结——训练优化三维度、跨网络可复用算子与 HARS 解码加速](/assets/slides/lec08-transformer-acc/slide-63.jpg)

**总结**（Summary）：

- **从三个维度优化训练流程**（We optimize the training process from 3 aspects）：
  1. **高性能前向与反向 Kernel**（High performance Kernels for Forward and Backward）：依托**算子融合**（Fusion）与**代数改写技巧**（Algebra trick）；
  2. **高效参数更新**（Efficient Parameter Update）：依托**混合精度计算**（mixed precision）与连续空间单 Kernel 更新；
  3. **显存管理**（Memory Management）：基于生命周期分析实现**显存复用**（Reuse Memory）。
- **可复用于其他神经网络的通用算子**（Operators that can be reused in Other Networks）：
  - `Dropout`、`LayerNorm`、`Softmax`、`Cross Entropy`。
- **解码加速**（Accelerating decoding）：
  - 面向大词表的**分层自回归搜索**（hierarchical auto-regressive search，HARS）；
  - 将串行昂贵的全局排序转化为高度并行的三步操作：**求最大值（max）、阈值过滤（filter）、候选重排（re-rank）**。

---

### Slide 64 · 其他 Transformer 加速研究方向

![Slide 64：除算子与系统优化外的三大类 Transformer 加速研究方向](/assets/slides/lec08-transformer-acc/slide-64.jpg)

**其他加速路径**（Other Approaches for Acceleration）。页面将更广义的 Transformer 加速方法归纳为三大阵营：

1. **替代模型结构**（Alternative Model Structures，左侧蓝色框）：如 **Linformer**、**Reformer** 等，通过低秩投影、局部敏感哈希或稀疏注意力模式（图中展示局部注意力窗口 Local Attention Window、全局注意力 Global Attention、固定稀疏结构 Fixed Sparsity Structure 以及低秩投影 $K, V$ 示意图）降低自注意力的 $O(L^2)$ 复杂度。
2. **训练策略优化**（Training Strategy，中间绿色框）：如 **从浅到深渐进训练**（Shallow to Deep，先训练 $L$ 层编码器再复制权重堆叠为 $2L$ 层继续训练）、**层随机丢弃**（Layer Dropout，以门控 $G$ 随机跳过部分子层）以及模型压缩/蒸馏（顶部压机图标）。
3. **高效计算与硬件协同**（Efficient Computation，右侧粉色框）：如大批量优化器 **LAMB**（左上角损失曲面优化轨迹）、**低比特量化**（Quantization，右上角展示 FP32 / FP16 / Int32 / Int16 / Int8 的符号位、指数位与尾数位布局）、以及**硬件底层优化**（Hardware Optimization，中图展示消除中间存储的算子融合 `Fuse!`，下图展示跨多 GPU 的流水线并行调度时间线 `GPU-0 ~ GPU-3`）。

---

### Slide 65 · LightSeq 开源代码仓库

![Slide 65：LightSeq GitHub 开源地址与二维码](/assets/slides/lec08-transformer-acc/slide-65.jpg)

- **开源代码地址**（code is available at）：https://github.com/bytedance/lightseq
- 页面中央附有指向该 GitHub 仓库的二维码（含 LightSeq 标志）。

---

### Slide 66 · 下节预告与推荐阅读

![Slide 66：下节分布式数据并行与 FSDP 推荐阅读文献](/assets/slides/lec08-transformer-acc/slide-66.jpg)

**下节阅读材料**（Reading for Next）：

- *PyTorch Distributed: Experiences on Accelerating Data Parallel Training*（PyTorch 分布式数据并行训练加速工程实践）
- *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel*（PyTorch 全分片数据并行 FSDP 的大规模扩展实践）
