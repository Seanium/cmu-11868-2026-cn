## 一、课程导览与参数高效微调概览

### Slide 01 · 大语言模型的参数高效微调（课程封面）

![Slide 01：大语言模型的参数高效微调课程封面](/assets/slides/lec18-peft/slide-01.jpg)

- **课程主题**：Parameter Efficient Fine-Tuning for LLM（大语言模型的参数高效微调）
- **主讲人**：Lei Li（李磊）
- **开课院系**：卡内基梅隆大学计算机科学学院语言技术研究所（Language Technologies Institute, School of Computer Science, Carnegie Mellon University）
- **课程系列**：LLM Systems（大语言模型系统，CMU 11-868）
- **致谢**（Ack）：Kath Choi、Jiaqi Song、Xianwei Zou、Hanshi Sun、Steven Kolawole

---

### Slide 02 · 上讲回顾：模型量化

![Slide 02：模型量化核心技术回顾](/assets/slides/lec18-peft/slide-02.jpg)

**回顾**（Recap）：

- **面向低比特数值的直接量化**（Direct quantization for low-bit numbers）：
  - **绝对最大值量化**（`absmax`）：依据绝对值的最大值进行线性缩放（linearly scale according to max abs value）。
  - **零点量化**（`zero-point`）：求解零点偏移量（zero-point）与缩放因子（scale）。
- **逐层量化方法**（Layer-wise quantization approaches）：
  - AdaQuant / 知识蒸馏（KD）：ZeroQuant / `LLM.int8()`。
- **GPTQ**：
  - 逐层量化 + 误差补偿 + 预计算（layer-wise quantization + compensation for errors + precompute）。
  - 能够将部分规模最大的公开大语言模型精确压缩至 3-bit 与 4-bit，并带来端到端的推理加速。

---

### Slide 03 · 本讲大纲

![Slide 03：本讲内容大纲](/assets/slides/lec18-peft/slide-03.jpg)

**大纲**（Outline）：

- **参数高效微调概览**（Overview of Parameter Efficient Fine-Tuning）
- **LoRA**：低秩适配（Low-rank Adaptation，或称抗干扰适配器 Counter-interference adapter，CIAT）
- **QLoRA**：量化与低秩联合训练（Quantization + Low-rank training）
- **代码走读**（Code Walkthrough）

---

### Slide 04 · 大语言模型全参数微调的高昂开销

![Slide 04：全参数微调显存占用估算](/assets/slides/lec18-peft/slide-04.jpg)

**LLM 微调代价高昂**（LLM Fine-tuning is Expensive）：

- **全参数微调**（Full-parameter Fine-Tuning）：
  - 更新模型的全部参数 $\rightarrow$ 需要极高的 GPU 显存。
- **示例：使用 Adam 优化器的半精度微调单参数开销**（注：原幻灯片拼写为 Harf-precision，即 Half-precision）：
  - **权重**（Weight）：$16\text{ bits}$（$2\text{ bytes}$）$\times N$
  - **权重梯度**（Weight Gradient）：$16\text{ bits}$（$2\text{ bytes}$）$\times N$
  - **优化器状态**（Optimizer States）：$2 \times 16\text{ bits}$（$4\text{ bytes}$）$\times N$（注：此处按半精度一阶与二阶矩估算；若使用混合精度 FP32 优化器状态与主权重，开销将更高）
  - **前向激活值**（Activations）：约为参数显存的 $1\text{--}2\times$
  - **以 LLaMA-8B 为例** $\rightarrow$ 约需 **$80\text{ GB}$ 工作显存**（working memory）。

---

### Slide 05 · 参数高效微调（PEFT）

![Slide 05：基于 LoRA 的参数高效微调显存估算](/assets/slides/lec18-peft/slide-05.jpg)

**参数高效微调**（Parameter Efficient Fine-tuning, PEFT）：

- 仅更新参数中的极小子集（或低秩增量部分）（Only update a small subset (or low-rank) of parameters）。
- **示例：采用 LoRA 时的单参数微调均摊开销**（Fine-tuning cost per parameter with LoRA）：
  - **基础权重**（Weight）：$16\text{ bits}$
  - **权重梯度**（Weight Gradient）：约 $0.4\text{ bits}$
  - **优化器状态**（Optimizer State）：约 $0.8\text{ bits}$
  - **适配器权重**（Adapter Weights）：约 $0.4\text{ bits}$
  - **前向激活值**（Activations）：约为参数显存的 $1\text{--}2\times$
  - **以 LLaMA-8B 为例** $\rightarrow$ 约需 **$33\text{ GB}$ 工作显存**，可装入单张 A100 GPU。

---

### Slide 06 · 结合量化的参数高效微调（QLoRA）

![Slide 06：QLoRA 将 LLaMA-8B 微调显存压低至 9.2GB](/assets/slides/lec18-peft/slide-06.jpg)

**结合量化的 PEFT**（PEFT with Quantization）：

- 将参数高效微调与模型量化技术结合（Parameter efficient fine-tuning together with quantization）。
- **示例：采用 QLoRA 时的单参数微调均摊开销**（Fine-tuning cost per parameter with QLoRA）：
  - **基础权重**（Weight）：$4\text{ bits}$
  - **权重梯度**（Weight Gradient）：约 $0.4\text{ bit}$
  - **优化器状态**（Optimizer State）：约 $0.8\text{ bit}$
  - **适配器权重**（Adapter Weights）：约 $0.4\text{ bit}$
  - **前向激活值**（Activations）：约为参数显存的 $1\text{--}2\times$
  - **以 LLaMA-8B 为例** $\rightarrow$ 约需 ~~$33\text{ GB}$~~ **$9.2\text{ GB}$ 工作显存**（幻灯片以删除线划去 `33GB`，并用醒目红字标出 `9.2GB` 与 `!!!` 强调显存降幅）。

**页脚参考文献**：Dettmers et al., *QLoRA: Efficient Finetuning of Quantized Large Language Models*, 2022（正式发表于 NeurIPS 2023）。

---

### Slide 07 · 参数高效微调方法谱系

![Slide 07：PEFT 方法三大分类与维恩图谱系](/assets/slides/lec18-peft/slide-07.jpg)

**PEFT 方法分类**（PEFT Approaches）：

- **选择式方法**（Selective Methods）：
  - 仅微调原模型中选定的部分参数子集（fine-tune selected subsets；原幻灯片拼写为 fune-tune）。
- **重参数化方法**（Reparameterization Method）：
  - 以低秩表示形式对权重更新进行重参数化（low-rank representation weights）。
- **加性方法**（Additive Methods）：
  - 额外引入可训练的网络层或参数（add trainable layers or parameters）。
  - 例如：适配器（Adapters）、软提示（Soft prompts / Prompt Tuning）。

**右侧维恩图解析**（引自 Lialin et al., 2024 综述）：展示三大 PEFT 范式及其交叉子类与代表算法：

1. **加性范式**（Addition-based，蓝色大圆）：包含 `Ladder-Side Tuning`、`AttentionFusion`、`(IA)^3`、`LeTS`，以及两个核心子集：
   - **适配器类**（Adapters，紫色圆）：包含 `Adapters`、`Parallel Adapters`、`AdaMix`、`MAM Adapter`，以及与重参数化或选择式交叉的 `Sparse Adapter`、`KronA_res^B`、`S4`、`PHM Adapter`、`Compacter`、`UniPELT`。
   - **软提示类**（Soft prompts，青绿色圆）：包含 `IPT`、`P-tuning`、`Prefix-Tuning`、`WARP`、`Spot`、`Prompt-tuning`。
2. **选择式范式**（Selection-based，黄色大圆）：包含 `BitFit`、`FAR`、`LN Tuning`、`Attention Tuning`，以及**稀疏子集**（sparse，黄绿色圆）中的 `Diff-Pruning`、`LT-SFT`、`Fish-Mask` 与交叉区的 `Sparse LoRA`。
3. **重参数化范式**（Reparameterization-based，橙红色大圆）：包含 `KronA`、`Intrinsic-SAID`，以及核心子类 **`*LoRA`**（深橙红圆）中的 `LoRA`、`ReLoRA`、`fLoRA`、`QLoRA`。

**页脚参考文献**：Lialin et al., *Scaling Down to Scale Up: A Guide to Parameter-Efficient Fine-Tuning*, 2024。

---

## 二、LoRA 与抗干扰适配器（CIAT）

### Slide 08 · 本讲大纲：LoRA 与 CIAT

![Slide 08：大纲定位至 LoRA 与 CIAT 章节](/assets/slides/lec18-peft/slide-08.jpg)

**大纲**（Outline，左侧红色箭头指向第二部分）：

- 参数高效微调概览（Overview of Parameter Efficient Fine-Tuning）
- $\Rightarrow$ **LoRA：低秩适配（抗干扰适配器，CIAT）**（LoRA: Low-rank Adaptation, Counter-interference adapter, CIAT）
- QLoRA：量化与低秩联合训练（QLoRA: Quantization + Low-rank training）
- 代码走读（Code Walkthrough）

---

### Slide 09 · 加性微调与低秩更新

![Slide 09：加性微调双分支计算示意图](/assets/slides/lec18-peft/slide-09.jpg)

**加性微调**（Additive Fine-tuning）：

- 冻结预训练参数 $W_0$（Freeze the pre-trained parameters $W_0$）。
- 为参数训练一个低秩更新量 $\delta_W$（Train a low-rank update to the parameters $\delta_W$）：

$$W' = W_0 + \delta_W$$

**下方结构图解析**：

- 底部蓝色模块为输入 $X$（Input），并行分流进入两个计算分支：
  - **左侧绿色分支**：冻结的预训练权重 $W$（Pre-trained Weights），输出中间结果 $W \cdot x$。
  - **右侧橙色分支**：可微调的低秩权重更新 $\Delta W$（Weight Update，旁注 `fine-tune low-rank`），输出增量结果 $\Delta W \cdot x$。
- 顶部粉色模块将两路输出逐元素相加，得到最终输出 $W \cdot x + \Delta W \cdot x$（Output）。

---

### Slide 10 · 用于微调的低秩适配（LoRA / CIAT）

![Slide 10：CIAT 与 LoRA 架构及低秩分解公式](/assets/slides/lec18-peft/slide-10.jpg)

**用于微调的低秩适配**（Low-rank Adaptation (LoRA) for Fine-tuning；原幻灯片标题拼写为 Adapation）：

- **学术源流**：该方法最早在面向多语言机器翻译的**抗干扰适配器**（Counter-Interference Adapter, CIAT）[Zhu et al., EMNLP 2021] 中提出，随后在《大语言模型的低秩适配》（Low-Rank Adaptation of Large Language Models）[Hu et al., ICLR 2022] 中被独立重新提出并推广为 LoRA。
- **核心低秩分解公式**（右侧）：

$$W' = W + A_{d \times r} \cdot B_{r \times d}$$

其中低秩超参数满足 $r \ll d$（low rank $r \ll d$）。通过将 $d \times d$ 的更新矩阵分解为两个极窄矩阵 $A_{d \times r}$ 与 $B_{r \times d}$ 的乘积，可训练参数量由 $d^2$ 骤降至 $2dr$。

- **左侧架构图解析**（CIAT 编码器-解码器结构）：
  - 在源句（`source sentence`）和目标句（`target sentence`）的 `Embedding` 层之后，并联接入**嵌入适配器**（`Emb Adapter`，旁路经虚线连接至逐元素加法节点），其内部放大结构自下而上为：`Layer Norm` $\rightarrow$ `Down Projection` $\rightarrow$ `ReLU` $\rightarrow$ `Up Projection`。
  - 在 `Encoder x N` 的 `Self Attention` 与 `Feed Forward` 子层旁，以及 `Decoder x N` 的 `Self Attention` 与 `Feed Forward` 子层旁（`Cross Attention` 位于二者之间），均并联接入**层适配器**（`Layer Adapter`），其内部放大结构自下而上为：`Down Projection` $\rightarrow$ `ReLU` $\rightarrow$ `Up Projection`（注：标准 LoRA 去掉了非线性激活 `ReLU`，使旁路保持纯线性，从而支持推理时无损合并回主权重）。

---

### Slide 11 · 将 LoRA/CIAT 应用于大语言模型

![Slide 11：LoRA 与 CIAT 在 Transformer 注意力层及 FFN 中的应用位置](/assets/slides/lec18-peft/slide-11.jpg)

**将 LoRA/CIAT 应用于 LLM**（Applying LoRA/CIAT to LLM）：

- **LoRA 的典型挂载位置**：将 LoRA 应用于注意力层（Attention layer）中的投影权重矩阵：

$$W_Q,\; W_K,\; W_V,\; W$$

但不应用于前馈网络（FFN）的线性权重（因其通常被认为主要负责存储世界知识）（but not to FFN's linear weights (storing knowledge)）。

- **CIAT 方法的扩展**：在 CIAT 方法中，低秩适配器同样应用于词嵌入层（embeddings）和前馈网络（FFN）层，并取得了进一步的性能提升（In CIAT method, it is also applied to embeddings and FFN layers, and improves）。
- **典型秩取值**：$\text{rank}\; r = 8$ 或 $16$。
- **左侧与中部图示解析**：左侧为标准 Transformer 编码器-解码器全貌（包含 `Input Embedding`、`Output Embedding`、位置编码、`Multi-Head Attention`、`Masked Multi-Head Attention`、`Feed Forward`、`Add & Norm`、`Linear` 与 `Softmax` 输出概率）；中部将 `Multi-Head Attention` 模块放大展开，展示输入 $Q, K, V$ 分别经由 $h$ 组并行 `Linear` 投影层（即 $W_Q, W_K, W_V$）进入 `Scaled Dot-Product Attention`，经 `Concat` 拼接后再通过最终输出 `Linear` 层（即 $W$ / $W_O$）。

---

### Slide 12 · LoRA 微调模型的推理与多领域切换

![Slide 12：LoRA 权重合并推理与跨领域快速切换机制](/assets/slides/lec18-peft/slide-12.jpg)

**LoRA 训练模型的推理**（Inference for LoRA-trained models）：

- **零额外推理延迟**：推理阶段，对每个权重矩阵直接预先计算并合并为 $W' = W + A \cdot B$，同时保留 $A, B$ 矩阵以备切换（额外存储开销极小，典型秩 $r = 8$ 或 $16$）。
- **多任务 / 多领域热切换**：可以为不同任务或领域快速切换对应的 LoRA 权重：

$$W'' = W' - \underbrace{A \cdot B}_{\text{当前领域的 LoRA 权重}} + \underbrace{A'' \cdot B''}_{\text{新领域的 LoRA 权重}}$$

图中通过箭头明确标注：$A \cdot B$ 为当前领域的 LoRA 权重（LoRA weights for current domain），$A'' \cdot B''$ 为新领域的 LoRA 权重（LoRA weights for new domain）。先减去旧适配器乘积恢复基础权重，再叠加新适配器乘积即可完成切换，无需重新加载庞大的基础模型。

- **左侧图示**：完整 Transformer 推理架构，表明权重合并后网络拓扑与原始模型完全一致，不增加任何推理算子或延迟。

**页脚参考文献**：
- *Counter-Interference Adapter (CIAT) for Multilingual Machine Translation* [Zhu et al., EMNLP 2021]
- *Low-Rank Adaptation of Large Language Models* [Hu et al., ICLR 2022]

---

### Slide 13 · LoRA/CIAT 的反向传播计算

![Slide 13：LoRA/CIAT 反向传播梯度推导公式](/assets/slides/lec18-peft/slide-13.jpg)

**LoRA/CIAT 的反向计算**（Backward Computation of LoRA/CIAT）：

$$W' = W_0 + A \cdot B$$

- 原始预训练权重矩阵 $W_0$ 保持固定不变，反向传播时只需计算损失函数 $L$ 关于低秩矩阵 $A$ 和 $B$ 的梯度（The original pre-trained weight matrix is fixed. We only need to compute the gradients with respect to $A$ and $B$）：

$$\frac{\partial L}{\partial A} = g_{\text{out}} \cdot \frac{\partial (W_0 x + A \cdot B x)}{\partial A} = g_{\text{out}} \cdot (Bx)^T$$

$$\frac{\partial L}{\partial B} = g_{\text{out}} \cdot \frac{\partial (W_0 x + A \cdot B x)}{\partial B} = \left(g_{\text{out}}^T \cdot A\right) x^T$$

（注：上式按幻灯片原式忠实给出；在列向量约定下，$g_{\text{out}} \in \mathbb{R}^{d \times 1}$ 为输出端传回的梯度，$A \in \mathbb{R}^{d \times r}$、$B \in \mathbb{R}^{r \times d}$、$x \in \mathbb{R}^{d \times 1}$，其中 $\frac{\partial L}{\partial B}$ 维度匹配的转置写法为 $A^T g_{\text{out}} x^T = (g_{\text{out}}^T A)^T x^T$，核心工程意义在于完全省去了针对 $d \times d$ 矩阵 $W_0$ 的梯度计算与存储。）

---

### Slide 14 · LoRA/CIAT 的训练显存组成

![Slide 14：LoRA/CIAT 训练期间需存储的显存条目与结构图](/assets/slides/lec18-peft/slide-14.jpg)

**训练 LoRA/CIAT**（Training LoRA/CIAT）：

- 无需为原始预训练参数存储优化器状态（No need to store original parameter states）。
- 训练过程中仅需存储以下内容（Only need to store）：
  - **原始参数**（original parameters）：只读冻结，无梯度与优化器状态；
  - **适配器权重**（adapter weights）：每层 $2 \times d \times r$；
  - **适配器梯度**（adapter gradients）：每层 $2 \times d \times r$；
  - **适配器优化器状态**（adapter states）：一阶矩与二阶矩（first and second moments），每项 $2 \times d \times r$；
  - **前向激活值**（activations）。

右侧再次展示 CIAT 编码器-解码器适配器架构图，标明可训练参数集中于旁路低秩投影模块。

**页脚参考文献**：
- *Counter-Interference Adapter (CIAT) for Multilingual Machine Translation* [Zhu et al., EMNLP 2021]
- *Low-Rank Adaptation of Large Language Models* [Hu et al., ICLR 2022]

---

### Slide 15 · LoRA 训练的显存消耗测算

![Slide 15：LLaMA 8B 全量微调与 LoRA 微调显存对比](/assets/slides/lec18-peft/slide-15.jpg)

**LoRA 训练的显存消耗**（Memory Consumption of LoRA Training）：

- LoRA 大幅减少可训练参数数量，从而显著降低 GPU 显存需求（LoRA reduce the number of trainable parameters thus reducing the GPU memory requirement）。
- **LLaMA 8B 全参数微调**：
  - $8\text{B}$ 参数 $\rightarrow$ $16\text{ GB}$（BF16 权重）
  - 优化器状态 $\rightarrow$ $48\text{ GB}$（Adam）
- **使用 LoRA/CIAT 后**：
  - 仅 $4\text{M}$ 可训练参数 $\rightarrow$ $8\text{ MB}$
  - 优化器状态 $\rightarrow$ $24\text{ MB}$（Adam）

优化器状态显存从 $48\text{ GB}$ 锐减至 $24\text{ MB}$（压缩约 $2000\times$），主权重本身仍占 $16\text{ GB}$。

---

### Slide 16 · LoRA 对大模型的优势总结

![Slide 16：LoRA 对大语言模型微调与推理的四大优势](/assets/slides/lec18-peft/slide-16.jpg)

**LoRA 对大模型的优势**（Benefits of LoRA for Large Models）：

- **显存占用大幅降低**（Reduced Memory Footprint）：
  - 无需为冻结参数保存优化器状态（no need to store state for frozen params）；
  - 以 LLaMA 8B 为例：可训练参数从 $8\text{B} \rightarrow 4\text{M}$。
- **训练（微调）速度更快**（Faster Training / fine-tuning）：
  - 缩短整体训练时间（training time）。
- $\Rightarrow$ **使大模型微调更加普惠，并可在显存更小的硬件设备上完成微调**（Enable fine-tuning of large models, and on smaller devices）。
- **推理过程与常规 LLM 完全一致**（Inference is as normal LLM，合并低秩矩阵后无额外推理开销）。

---

### Slide 17 · LoRA 实验设置：任务、指标与基线方法

![Slide 17：LoRA 评估任务、指标与六种对比基线](/assets/slides/lec18-peft/slide-17.jpg)

**LoRA 实验设置**（Experiments of LoRA）：

- **评测任务**（Tasks）：
  - **自然语言理解**（Natural Language Understanding, NLU）：骨干模型为 RoBERTa、DeBERTa。
    - 子任务（GLUE 基准）：`MNLI`、`SST-2`、`MRPC`、`CoLA`、`QNLI`、`QQP`、`RTE`、`STS-B`。
  - **自然语言生成**（Natural Language Generation, NLG）：骨干模型为 GPT-2、GPT-3。
    - 评测指标：`BLEU`、`NIST`、`MET`（METEOR）、`ROUGE-L`、`CIDEr`。
- **六种对比基线**（Six Baselines）：
  - 全量微调（Fine-Tuning）、仅微调偏置项（Bias-only 或 BitFit）、前缀嵌入微调（Prefix-embedding tuning, PreEmbed）、前缀层微调（Prefix-layer tuning, PreLayer）、适配器微调（Adapter tuning）、LoRA。

---

### Slide 18 · LoRA 对比其他微调方法的 NLU 与 NLG 实验结果

![Slide 18：LoRA 在 GLUE（NLU）与 E2E（NLG）基准上的完整实验对比表](/assets/slides/lec18-peft/slide-18.jpg)

**LoRA 比其他微调方法更有效**（LoRA is more effective than other fine-tuning methods）：

- **核心结论**：LoRA 以更少的可训练参数增强模型适配能力，同时兼顾高效性与更优的任务性能（LoRA enhances model adaptation with fewer parameters, ensuring both efficiency and improved performance）。

**左表（NLU 任务，原文 Table 2）**：$\text{RoBERTa}_{\text{base}}$、$\text{RoBERTa}_{\text{large}}$ 与 $\text{DeBERTa}_{\text{XXL}}$ 在 GLUE 基准上的不同适配方法对比（MNLI 报告 matched 与 mismatched 综合准确率，CoLA 报告 Matthew 相关系数，STS-B 报告 Pearson 相关系数，其余任务报告准确率；所有指标均越高越好；`*` 表示引自既有文献的数值，`†` 表示按 Houlsby et al., 2019 设定运行以保证公平对比）。幻灯片用红框标出 `Avg.` 列，并用紫红框高亮 LoRA 的参数量与平均分：

| 模型与方法 | 可训练参数量 | MNLI | SST-2 | MRPC | CoLA | QNLI | QQP | RTE | STS-B | 平均分（Avg.） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $\text{RoB}_{\text{base}}$ (FT)* | 125.0M | **87.6** | 94.8 | 90.2 | **63.6** | 92.8 | **91.9** | 78.7 | 91.2 | 86.4 |
| $\text{RoB}_{\text{base}}$ (BitFit)* | 0.1M | 84.7 | 93.7 | **92.7** | 62.0 | 91.8 | 84.0 | 81.5 | 90.8 | 85.2 |
| $\text{RoB}_{\text{base}}$ ($\text{Adpt}^{\text{D}}$)* | 0.3M | $87.1_{\pm .0}$ | $94.2_{\pm .1}$ | $88.5_{\pm 1.1}$ | $60.8_{\pm .4}$ | $93.1_{\pm .1}$ | $90.2_{\pm .0}$ | $71.5_{\pm 2.7}$ | $89.7_{\pm .3}$ | 84.4 |
| $\text{RoB}_{\text{base}}$ ($\text{Adpt}^{\text{D}}$)* | 0.9M | $87.3_{\pm .1}$ | $94.7_{\pm .3}$ | $88.4_{\pm .1}$ | $62.6_{\pm .9}$ | $93.0_{\pm .2}$ | $90.6_{\pm .0}$ | $75.9_{\pm 2.2}$ | $90.3_{\pm .1}$ | 85.4 |
| $\text{RoB}_{\text{base}}$ (LoRA) | **0.3M** | $87.5_{\pm .3}$ | **$95.1_{\pm .2}$** | $89.7_{\pm .7}$ | $63.4_{\pm 1.2}$ | **$93.3_{\pm .3}$** | $90.8_{\pm .1}$ | **$86.6_{\pm .7}$** | **$91.5_{\pm .2}$** | **87.2** |
| $\text{RoB}_{\text{large}}$ (FT)* | 355.0M | 90.2 | **96.4** | **90.9** | 68.0 | 94.7 | **92.2** | 86.6 | 92.4 | 88.9 |
| $\text{RoB}_{\text{large}}$ (LoRA) | 0.8M | **$90.6_{\pm .2}$** | $96.2_{\pm .5}$ | **$90.9_{\pm 1.2}$** | **$68.2_{\pm 1.9}$** | **$94.9_{\pm .3}$** | $91.6_{\pm .1}$ | **$87.4_{\pm 2.5}$** | **$92.6_{\pm .2}$** | **89.0** |
| $\text{RoB}_{\text{large}}$ ($\text{Adpt}^{\text{P}}$)† | 3.0M | $90.2_{\pm .3}$ | $96.1_{\pm .3}$ | $90.2_{\pm .7}$ | **$68.3_{\pm 1.0}$** | **$94.8_{\pm .2}$** | **$91.9_{\pm .1}$** | $83.8_{\pm 2.9}$ | $92.1_{\pm .7}$ | 88.4 |
| $\text{RoB}_{\text{large}}$ ($\text{Adpt}^{\text{P}}$)† | 0.8M | $90.5_{\pm .3}$ | **$96.6_{\pm .2}$** | $89.7_{\pm 1.2}$ | $67.8_{\pm 2.5}$ | **$94.8_{\pm .3}$** | $91.7_{\pm .2}$ | $80.1_{\pm 2.9}$ | $91.9_{\pm .4}$ | 87.9 |
| $\text{RoB}_{\text{large}}$ ($\text{Adpt}^{\text{H}}$)† | 6.0M | $89.9_{\pm .5}$ | $96.2_{\pm .3}$ | $88.7_{\pm 2.9}$ | $66.5_{\pm 4.4}$ | $94.7_{\pm .2}$ | $92.1_{\pm .1}$ | $83.4_{\pm 1.1}$ | $91.0_{\pm 1.7}$ | 87.8 |
| $\text{RoB}_{\text{large}}$ ($\text{Adpt}^{\text{H}}$)† | 0.8M | $90.3_{\pm .3}$ | $96.3_{\pm .5}$ | $87.7_{\pm 1.7}$ | $66.3_{\pm 2.0}$ | $94.7_{\pm .2}$ | $91.5_{\pm .1}$ | $72.9_{\pm 2.9}$ | $91.5_{\pm .5}$ | 86.4 |
| $\text{RoB}_{\text{large}}$ (LoRA)† | **0.8M** | **$90.6_{\pm .2}$** | $96.2_{\pm .5}$ | **$90.2_{\pm 1.0}$** | $68.2_{\pm 1.9}$ | **$94.8_{\pm .3}$** | $91.6_{\pm .2}$ | **$85.2_{\pm 1.1}$** | **$92.3_{\pm .5}$** | **88.6** |
| $\text{DeB}_{\text{XXL}}$ (FT)* | 1500.0M | 91.8 | **97.2** | 92.0 | 72.0 | **96.0** | 92.7 | 93.9 | 92.9 | 91.1 |
| $\text{DeB}_{\text{XXL}}$ (LoRA) | **4.7M** | **$91.9_{\pm .2}$** | $96.9_{\pm .2}$ | **$92.6_{\pm .6}$** | **$72.4_{\pm 1.1}$** | **$96.0_{\pm .1}$** | **$92.9_{\pm .1}$** | **$94.9_{\pm .4}$** | **$93.0_{\pm .2}$** | **91.3** |

**右表（NLG 任务，原文 Table 3）**：GPT-2 Medium（M）与 Large（L）在 E2E NLG Challenge 上的对比（所有指标均越高越好；LoRA 在同等或更少的可训练参数下超越所有基线；幻灯片以红框标出 `GPT-2 M (Adapter^H)` 一行以对比其 11.09M 参数却显著低于 0.35M 参数的 LoRA）：

| 模型与方法 | 可训练参数量 | BLEU | NIST | MET | ROUGE-L | CIDEr |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| GPT-2 M (FT)* | 354.92M | 68.2 | 8.62 | 46.2 | 71.0 | 2.47 |
| GPT-2 M ($\text{Adapter}^{\text{L}}$)* | 0.37M | 66.3 | 8.41 | 45.0 | 69.8 | 2.40 |
| GPT-2 M ($\text{Adapter}^{\text{L}}$)* | 11.09M | 68.9 | 8.71 | 46.1 | 71.3 | 2.47 |
| GPT-2 M ($\text{Adapter}^{\text{H}}$) | 11.09M | $67.3_{\pm .6}$ | $8.50_{\pm .07}$ | $46.0_{\pm .2}$ | $70.7_{\pm .2}$ | $2.44_{\pm .01}$ |
| GPT-2 M ($\text{FT}^{\text{Top2}}$)* | 25.19M | 68.1 | 8.59 | 46.0 | 70.8 | 2.41 |
| GPT-2 M (PreLayer)* | 0.35M | 69.7 | 8.81 | 46.1 | 71.4 | 2.49 |
| **GPT-2 M (LoRA)** | **0.35M** | **$70.4_{\pm .1}$** | **$8.85_{\pm .02}$** | **$46.8_{\pm .2}$** | **$71.8_{\pm .1}$** | **$2.53_{\pm .02}$** |
| GPT-2 L (FT)* | 774.03M | 68.5 | 8.78 | 46.0 | 69.9 | 2.45 |
| GPT-2 L ($\text{Adapter}^{\text{L}}$) | 0.88M | $69.1_{\pm .1}$ | $8.68_{\pm .03}$ | $46.3_{\pm .0}$ | $71.4_{\pm .2}$ | **$2.49_{\pm .0}$** |
| GPT-2 L ($\text{Adapter}^{\text{L}}$) | 23.00M | $68.9_{\pm .3}$ | $8.70_{\pm .04}$ | $46.1_{\pm .1}$ | $71.3_{\pm .2}$ | $2.45_{\pm .02}$ |
| GPT-2 L (PreLayer)* | 0.77M | 70.3 | 8.85 | 46.2 | 71.7 | 2.47 |
| **GPT-2 L (LoRA)** | **0.77M** | **$70.4_{\pm .1}$** | **$8.89_{\pm .02}$** | **$46.8_{\pm .2}$** | **$72.0_{\pm .2}$** | $2.47_{\pm .02}$ |

---

### Slide 19 · 如何在 LoRA 中选择合适的秩

![Slide 19：不同秩 r 在 WikiSQL 与 MultiNLI 上的消融实验表](/assets/slides/lec18-peft/slide-19.jpg)

**如何在 LoRA 中选择合适的秩**（How to choose a proper rank in LoRA?）：

- 一味增大秩 $r$ 并不能覆盖更多有意义的子空间（Increasing rank does not cover more meaningful subspaces）$\Rightarrow$ 采用低秩适配矩阵（如 $r = 8$）即可达到最优或近最优效果。

**下方实验对比表**（幻灯片以红框高亮 $r = 8$ 这一列）：

| 任务 | 适配权重类型（Weight Type） | $r = 1$ | $r = 2$ | $r = 4$ | $r = 8$（高亮） | $r = 64$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| WikiSQL ($\pm 0.3\%$) | $W_q, W_v$ | 73.4 | 73.3 | **73.7** | **73.8** | 73.5 |
| WikiSQL ($\pm 0.3\%$) | $W_q$ | 68.8 | 69.6 | **70.5** | **70.4** | 70.0 |
| MultiNLI ($\pm 0.1\%$) | $W_q, W_v$ | 91.3 | 91.4 | 91.3 | **91.7** | 91.4 |

表格表明：在 $W_q, W_v$ 联合适配下，即使 $r = 1$ 或 $r = 2$ 也已经十分接近峰值；当 $r = 8$ 时在 WikiSQL（73.8）和 MultiNLI（91.7）上均取得最高分，而继续扩大到 $r = 64$ 反而略有回落。此外，同时适配 $W_q, W_v$ 明显优于仅适配 $W_q$。

---

### Slide 20 · LoRA 扩展性压力测试：GPT-3 175B

![Slide 20：GPT-3 175B 验证集准确率随可训练参数量变化曲线](/assets/slides/lec18-peft/slide-20.jpg)

**LoRA 实验：扩展至 175B 参数的 GPT-3 压力测试**（NLG Stress Test: Scale up to GPT-3 with 175B parameter）：

- **关键发现**（红字标注）：并非所有微调方法都能随着可训练参数量的增加而单调获益（Not all methods benefit monotonically from an increase in trainable parameters）。

**下方双子图解析**（原论文 Figure 2：GPT-3 175B 在 `WikiSQL` 与 `MultiNLI-matched` 上的验证集准确率随 $\log_{10}(\text{可训练参数量})$ 的变化；详见原论文 Section F.2）：

- 对比五种方法：`Fine-Tune`（蓝色圆点，参数量位于 $10^{11}$ 量级）、`PrefixEmbed`（橙黄色加号虚线）、`PrefixLayer`（绿色星号虚线）、`Adapter(H)`（橙色叉号虚线）、`LoRA`（紫色倒三角虚线）。
- **左图（WikiSQL）**：红框与红色箭头重点标出 `PrefixEmbed` 与 `PrefixLayer`——当可训练参数继续增大（对应前缀 token 过长）时，其验证集准确率呈现先升后骤降的倒 U 形退化（`PrefixEmbed` 跌至约 0.56，`PrefixLayer` 跌至约 0.65）；而 `LoRA` 始终稳定保持在约 0.74 的高位，与 175B 全量微调持平且扩展性更平滑。
- **右图（MultiNLI-matched）**：绿框与绿色箭头高亮该任务名称及高参数量区域，展示出相同规律：`PrefixEmbed` 与 `PrefixLayer` 随参数增加明显下滑，而 `LoRA` 在 $10^7$ 量级即可达到约 0.917 的准确率，甚至高于 175B 全量微调（约 0.895）。

---

### Slide 21 · LoRA 在数学推理基准上的表现（GSM8K）

![Slide 21：Anyscale 在 GSM8K 上对比 7B/13B/70B 基线、LoRA 与全量微调柱状图](/assets/slides/lec18-peft/slide-21.jpg)

**LoRA 在数学推理任务上的表现**（LoRA Performance on Math (GSM8K)）：

图表来源为 Anyscale 评测（`Accuracy on GSM testset`），横轴为模型规模（`7B`、`13B`、`70B` 及参考基线 `GPT-4`），纵轴为测试集准确率（`Accuracy`，范围 0.0–1.0）。每组开源模型从左到右的三根柱状图依次对应**原始基线**（baseline，深色）、**LoRA 微调**（中色）与**全参数微调**（full-parameter，浅色）：

- **7B 模型（红棕色系）**：基线准确率约 0.14，LoRA 微调提升至约 0.23，全参数微调进一步提升至约 0.30（在较小模型且涉及复杂推理的任务上，LoRA 与全量微调之间仍存在可观差距）。
- **13B 模型（绿色系）**：基线约 0.28，LoRA 微调约 0.36，全参数微调约 0.47（全参数微调仍明显领先 LoRA）。
- **70B 模型（蓝色系）**：基线约 0.58，LoRA 微调约 0.61，全参数微调约 0.62（随着基础模型容量增大，LoRA 与全参数微调的差距显著缩小，二者已非常接近）。
- **GPT-4（粉色单柱）**：准确率接近 0.98，作为顶部参照基准。

---

## 三、QLoRA：量化与低秩联合训练

### Slide 22 · 本讲大纲：QLoRA

![Slide 22：大纲定位至 QLoRA 章节](/assets/slides/lec18-peft/slide-22.jpg)

**大纲**（Outline，左侧红色箭头指向第三部分）：

- 参数高效微调概览（Overview of Parameter Efficient Fine-Tuning）
- LoRA：低秩适配（抗干扰适配器，CIAT）（LoRA: Low-rank Adaptation, Counter-interference adapter, CIAT）
- $\Rightarrow$ **QLoRA：量化与低秩联合训练**（QLoRA: Quantization + Low-rank training）
- 代码走读（Code Walkthrough）

---

### Slide 23 · 量化感知训练与训练后量化

![Slide 23：PTQ 与 QAT 概念对比](/assets/slides/lec18-peft/slide-23.jpg)

**量化感知训练**（Quantization-Aware Training）：

- **训练后量化**（Post-Training Quantization, PTQ，如 GPTQ）：将已经训练完成的模型权重直接转换为低精度格式，整个过程不进行任何重新训练（converting the weights of an already trained model to a lower precision without any retraining）。
- **量化感知训练**（Quantization-Aware Training, QAT，如 QLoRA）：将权重精度转换过程集成到训练阶段之中，通常能够获得更优越的模型性能（integrates the weight conversion process during the training stage; often superior model performance）。

---

### Slide 24 · QLoRA 概览

![Slide 24：QLoRA 核心创新与全量微调、LoRA、QLoRA 显存架构对比图](/assets/slides/lec18-peft/slide-24.jpg)

**QLoRA 概览**（Overview of QLoRA）：

$$\text{QLoRA} = \text{低秩训练（Low-rank）} + \text{量化训练（Quantized training）}$$

- **三大核心创新**（Major innovations）：
  - **4-bit 正态浮点存储格式**（4-bit Normal Float for storage，NF4）
  - **双重量化**（Double Quantization，DQ）
  - **分页优化器**（Paged Optimizer；原幻灯片写作 Page Optimizer）
- **计算精度**：前向与反向计算统一使用 **BF16**（BF16 for computation）。
- **显著成效**：
  - $\rightarrow$ 将微调一个 $65\text{B}$ 参数模型的平均 GPU 显存需求从 **$780\text{ GB}$ 降至单卡 $48\text{ GB}$**（Reduces the average memory requirements of fine-tuning a 65B parameter model from 780GB of GPU memory to 48GB on a single GPU）。
  - $\rightarrow$ 相比 16-bit 微调完整保持模型性能（Preserving performance compared to a 16-bit finetuning）。

**右侧架构对比图解析**（原论文 Figure 1，对比三种微调方式的显存构成与数据流，蓝箭头表示参数更新 Parameter Updates，绿箭头表示梯度流 Gradient Flow，粉红箭头表示分页流 Paging Flow）：

1. **全量微调**（Full Finetuning, No Adapters）：底部为 16-bit Transformer 基础模型，顶部为庞大的 32-bit 优化器状态，梯度直接贯穿基础模型并更新全部权重。
2. **LoRA**：基础模型仍为 16-bit Transformer，中间引入极小的 16-bit Adapters，32-bit 优化器状态仅对应 Adapters，体积大幅缩小；梯度穿透基础模型流向 Adapters，并仅更新 Adapters。
3. **QLoRA**：将基础模型压缩为 **4-bit Transformer**，同时通过粉红色 `Paging Flow` 箭头将 32-bit 优化器状态在 GPU 与 CPU 内存之间按页动态换出/换入，以平滑应对梯度检查点引发的显存尖峰。

**页脚参考文献**：Dettmers et al., *QLORA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023。

---

### Slide 25 · QLoRA 算法流程

![Slide 25：QLoRA 四步算法执行流程](/assets/slides/lec18-peft/slide-25.jpg)

**QLoRA 算法**（QLoRA algorithm）：

QLoRA 采用一种**存储数据类型**（storage data type，通常为 4-bit NormalFloat / NF4）和一种**计算数据类型**（computation data type，BF16）：

1. 将模型基础权重通过**双重量化**压缩为 NF4 格式（Double Quantize the model weights to NF4 format）。
2. 在计算前将权重**双重反量化**还原为 BF16 格式（Double De-quantize the weights to BF16）。
3. 在 BF16 精度下执行前向传播与反向传播（Perform forward and backward pass in BF16）。
4. 仅针对 LoRA 适配器参数计算 BF16 权重梯度（Compute weight gradients (BF16) only for the LoRA parameters）。

**页脚参考文献**：Dettmers et al., *QLORA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023。

---

### Slide 26 · 4-bit 数值表示与等宽量化的局限

![Slide 26：4-bit 量化与标准均匀分箱的误差问题](/assets/slides/lec18-peft/slide-26.jpg)

**4-bit 数值**（4-bit Number）：

- 一个 4-bit 数总共只能表示 $2^4 = 16$ 个离散值（A 4-bit number can represent 16 values）。
- **标准量化**（如 `absmax`）将数据范围划分为**等宽分箱**（equal-sized bins）：
  - 对于非均匀分布的数据（例如神经网络权重通常服从零均值正态分布），会产生很高的量化误差（high quantization error for non-uniform distributed data）；
  - 大量彼此仅有细微差异的高密度中心区域数据，都会被粗暴地量化到同一个离散值上（lots of data with small difference, all get quantized to the same value）。

---

### Slide 27 · 4-bit 正态浮点量化（NF-4）

![Slide 27：NF-4 分块归一化与 16 值查找表量化步骤](/assets/slides/lec18-peft/slide-27.jpg)

**4-bit 正态浮点量化**（Normal Float 4 bit quantization, NF-4）：

1. 将权重张量切分为每块包含 **64 个数值**的量化块（split weights into blocks of 64 numbers）。
2. 计算块内绝对值的最大值作为缩放因子（Find max abs value $\rightarrow$ `scale`）。
3. 使用缩放因子对这 64 个数值执行归一化（Normalize the 64 numbers w/ scale）：

$$\hat{x} = \frac{x}{\text{scale}}$$

4. 在预定义的 16 值 NF-4 查找表（lookup table）中查找距离 $\hat{x}$ 最近的量化点：

```text
[-1.     -0.6962 -0.5251 -0.3949 -0.2844 -0.1848 -0.0911  0.
  0.0796  0.1609  0.2461  0.3379  0.4407  0.5626  0.723   1.    ]
```

5. 输出对应的量化值——即该最近邻元素在查找表中的索引，范围为 $[-7, 8]$（共 16 个整数，恰好占 4 bit）（Output the quantized values (index from lookup table) `[-7, 8]`）。

---

### Slide 28 · NF-4 量化示例图解

![Slide 28：NF-4 量化数值映射示例与非均匀分桶色带](/assets/slides/lec18-peft/slide-28.jpg)

**图解：NF-4**（Illustration: NF-4）：

以单个权重数值为例演示完整量化过程：

- 原始权重值：`value = 0.0045`
- 该 64 元素块的绝对最大值缩放因子：`scale = max(abs(x)) = 0.0071`
- 归一化后的数值：

$$\text{normalized value} = \frac{0.0045}{0.0071} \approx 0.63$$

**中部数轴与色带图示**（`NF4 Values`）：

- 水平数轴标出了 16 个黑点（即 NF-4 查找表中的 16 个数值：`-1.`、`-0.696`、`-0.525`、`-0.395`、`-0.28`、`-0.18`、`-0.09`、`0.`、`0.08`、`0.16`、`0.25`、`0.34`、`0.44`、`0.56`、`0.72`、`1.`）。
- 色带宽度直观呈现了**中心密集、两端稀疏**的非均匀分桶特性：在接近 0 的深紫色高概率密度区域，分箱极窄、分辨率高；越往 $-1$ 和 $+1$ 尾部（青色、黄绿色），分箱越宽。
- 箭头从 `0.63` 指向数轴上 `0.56` 与 `0.72` 之间（更靠近 `0.56`），随后底部箭头回指并输出最终映射结果：
  - **映射值**（mapped value）= `0.56`（精确表值 `0.5626`）
  - **量化存储值**（quantized value）= `6`（对应 `[-7, 8]` 中的索引 6）

---

### Slide 29 · 构造 NF-4 查找表

![Slide 29：基于标准正态分布分位数构造 NF-4 查找表的五步流程](/assets/slides/lec18-peft/slide-29.jpg)

**构造 NF-4 查找表**（Constructing NF-4 Lookup Table）：

NF4 数据类型的精确数值基于标准正态分布 $\mathcal{N}(0, 1)$（均值 $\text{Mean} = 0$，标准差 $\text{Standard deviation} = 1$）的分位数构造，确保每个量化分箱包含相等的概率质量（信息论最优量化）。图中自上而下分 5 步展示生成过程（注：图中旁注的 `probably quantile` 应理解为概率分位数 `probability quantile`）：

1. **生成正半轴概率序列**（蓝色，Set I）：在 $[0.56, 0.97]$ 区间生成 **8 个等距概率值**（实际对应正半轴分位中点，含端点数）：
   `[0.56, 0.62, 0.68, 0.73, 0.79, 0.85, 0.91, 0.97]`
2. **生成负半轴概率序列**（蓝色，Set II）：在 $[0.57, 0.97]$ 区间生成 **7 个等距概率值**（因负半轴比正半轴少一个非零值，从而为精确的 `0` 留出编码位）：
   `[0.97, 0.9, 0.83, 0.77, 0.7, 0.63, 0.57]`
3. **计算标准正态分布分位数（z-score）**（绿色）：对 Set I 和 Set II 中的概率值分别求解标准正态分布逆累积分布函数对应的 z-score，并对 Set II 取负值：
   - 负半轴（Set II 取负）：`[-1.85, -1.29, -0.97, -0.73, -0.53, -0.34, -0.17]`
   - 正半轴（Set I）：`[0.15, 0.3, 0.45, 0.62, 0.81, 1.04, 1.34, 1.85]`
4. **拼接并插入精确零点**（红色，Concatenation）：将负半轴、精确零值 `0`、正半轴依次拼接为 16 个元素：
   `[-1.85, -1.29, -0.97, -0.73, -0.53, -0.34, -0.17, 0, 0.15, 0.3, 0.45, 0.62, 0.81, 1.04, 1.34, 1.85]`
5. **最大值归一化**（橙色，Normalisation）：将全部 16 个值除以绝对最大值（约 `1.85`），映射到 $[-1, 1]$ 区间，即得最终 NF-4 查找表：
   `[-1., -0.7, -0.53, -0.39, -0.28, -0.18, -0.09, 0., 0.08, 0.16, 0.25, 0.34, 0.44, 0.56, 0.72, 1.]`

---

### Slide 30 · NF-4 反量化过程

![Slide 30：NF-4 查表与乘缩放因子反量化图解](/assets/slides/lec18-peft/slide-30.jpg)

**NF-4 的反量化**（De-quantization of NF-4）：

图示展示如何从存储的 4-bit 索引恢复出高精度浮点权重（承接 Slide 28 数值示例）：

1. **读取索引并查表**（顶部）：从 4-bit 压缩张量中读取各位置索引（图示色块上方标注 `Index: -7, -6, -5, -4, -3, ..., 6, ..., 8`）。对于索引 `6`，在 NF-4 查找表 `[-1., -0.6962, ..., 0.5626, 0.723, 1.]` 中定位到对应的归一化值 **`0.5626`**。
2. **乘以缩放因子还原**（中部，`Multiply to Restore`）：将查表得到的 `0.5626` 乘以该块保存的缩放因子（`Scaling Factor`，例如 `0.0071`）：

$$\text{de-quantized value} = 0.5626 \times 0.0071 \approx 0.00399$$

3. **恢复权重与舍入误差**（底部，`Restored Values (with slight rounding error)`）：
   - 还原后的近似值：`de-quantized value = 0.00399`
   - 舍入误差：`rounding error = 0.0045 - 0.00399 = 0.0005`

---

### Slide 31 · 缩放因子的双重量化动机

![Slide 31：小量化块引入缩放因子显存开销及双重量化动机](/assets/slides/lec18-peft/slide-31.jpg)

**针对缩放因子的双重量化**（Double Quantization for Scale Factors）：

- **动机**（Motivation）：虽然为了实现高精度的 4-bit 量化必须使用较小的量化块（small blocksize），但小量化块本身也会带来可观的额外存储开销（considerable overhead）。
  - 例如：若使用 32-bit 浮点数量化常数（FP32 scale）且块大小为 64，则量化常数平均为每个参数额外增加：

$$\frac{32\text{ bits}}{64} = 0.5\text{ bits / param}$$

- **核心思想**（红字强调）：**双重量化**（Double Quantization, DQ）通过**对量化常数本身再次进行量化，以获得额外的显存节省**（quantizes the quantization constants for additional memory savings；原幻灯片写作 quantized）。

**页脚参考文献**：Dettmers et al., *QLORA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023。

---

### Slide 32 · QLoRA 双重量化计算与显存核算

![Slide 32：QLoRA 双重量化流程与每参数 0.52 字节显存核算图](/assets/slides/lec18-peft/slide-32.jpg)

**QLoRA 双重量化**（QLoRA Double Quantization）：

- 对每 **64 个权重值**组成的一级块，应用 **NF-4 量化**，得到 1 个 FP32 缩放因子。
- 对每 **256 个一级缩放因子**（来自 NF-4）组成的二级块，再次应用 **FP8 量化**，并将二级缩放因子以 **FP32** 格式存储。

**中部示意图解析**（图源：Tim Dettmers, *Democratizing Foundation Models via k-bit Quantization*）：

1. 原始 `Weight (16 bit)` 经一级量化拆分为：`Quantized weight (4 bit)` + `Absmax constant (0.5 bit)`（即每 64 个参数存储 1 个 32-bit 常数）。
2. 对 `Absmax constant (0.5 bit)` 执行二次量化（`Quantize again`），拆分为：
   - **量化后的一级缩放常数**（`Quantized absmax constant`，FP8）：每 64 个权重占 $8\text{ bits}$，均摊 $8 / 64 = 0.125\text{ bit/param}$；
   - **二级缩放常数**（`2nd Absmax constant`，FP32）：每 $64 \times 256 = 16384$ 个权重占 $32\text{ bits}$，均摊 $32 / (64 \times 256) \approx 0.00195 \approx 0.002\text{ bit/param}$。

**底部单参数显存核算公式**（以字节计）：

$$\text{memory needed} = 0.5 + \frac{1}{64} + \frac{1}{64 \times 256} \times 4 \approx 0.52\text{ bytes per param}$$

其中 $0.5\text{ byte}$ 对应 4-bit NF4 权重，$\frac{1}{64}\text{ byte}$ 对应 FP8 一级缩放因子，$\frac{4}{64 \times 256}\text{ byte}$ 对应 FP32 二级缩放因子（折合约 $4.127\text{ bits/param}$，相比未双重量化的 $4.5\text{ bits/param}$ 节省约 $0.373\text{ bits/param}$）。

---

### Slide 33 · QLoRA 完整前向与双反量化公式

![Slide 33：QLoRA 混合精度前向传播与 doubleDequant 数学定义](/assets/slides/lec18-peft/slide-33.jpg)

**QLoRA**：

- 以 NF4 配合双重量化存储预训练基础权重（Store pre-trained weights in NF4 with double quantization）：
  - $c_1$ 采用 FP32 格式（块大小 256），$c_2$ 采用 FP8 格式（块大小 64）。
- 挂载 LoRA 适配器，并将 LoRA 权重以 **BF16** 存储（Apply LoRA, store LoRA weights in BF16）。
- 输入张量以 **BF16** 存储，前向传播、反向传播与优化器计算均在 **BF16** 精度下完成（Store input in BF16, computing (forward/backward/opt) in BF16）。

**下方核心公式**：单个线性层的前向计算定义为：

$$\mathbf{Y}^{\text{BF16}} = \mathbf{X}^{\text{BF16}} \operatorname{doubleDequant}\!\left(c_1^{\text{FP32}},\, c_2^{\text{k-bit}},\, \mathbf{W}^{\text{NF4}}\right) + \mathbf{X}^{\text{BF16}} \mathbf{L}_1^{\text{BF16}} \mathbf{L}_2^{\text{BF16}}$$

其中双重反量化函数 $\operatorname{doubleDequant}(\cdot)$ 定义为：

$$\operatorname{doubleDequant}\!\left(c_1^{\text{FP32}},\, c_2^{\text{k-bit}},\, \mathbf{W}^{\text{k-bit}}\right) = \operatorname{dequant}\!\left(\operatorname{dequant}\!\left(c_1^{\text{FP32}},\, c_2^{\text{k-bit}}\right),\, \mathbf{W}^{\text{4bit}}\right) = \mathbf{W}^{\text{BF16}}$$

先用二级缩放因子 $c_1^{\text{FP32}}$ 将量化后的一级常数 $c_2^{\text{k-bit}}$（FP8）还原，再用还原后的一级常数将 4-bit NF4 权重 $\mathbf{W}^{\text{4bit}}$ 反量化为 $\mathbf{W}^{\text{BF16}}$，随后与输入 $\mathbf{X}^{\text{BF16}}$ 相乘，并叠加上 BF16 精度的 LoRA 低秩分支输出 $\mathbf{X}^{\text{BF16}} \mathbf{L}_1^{\text{BF16}} \mathbf{L}_2^{\text{BF16}}$。

**页脚参考文献**：Dettmers et al., *QLORA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023。

---

### Slide 34 · 分页优化器与统一内存架构

![Slide 34：NVIDIA 统一内存连接 CPU 与 GPU 的分页优化器架构图](/assets/slides/lec18-peft/slide-34.jpg)

**分页优化器**（Paged Optimizers）：

- 训练大语言模型时，GPU 显存溢出（OOM, Out-of-Memory）错误非常常见（When training LLMs, GPU's OOM error is common），尤其在处理含超长序列的批次引起瞬时激活值尖峰时。
- **图示解析**：顶部米黄色矩形为**统一内存**（`Unified Memory`），通过两条双向箭头分别连接左下角的 **CPU**（示例标注 `~670 GFLOPS, Ivy Bridge EX`）与右下角的 **GPU**（示例标注 `~4 TFLOPS, Tesla K40`），展示 CPU 与 GPU 共享统一虚拟地址空间的硬件/驱动级机制。
- **核心作用**：分页优化器用于在训练过程中动态管理显存占用，防止偶发显存峰值导致训练崩溃（Paged optimizers are used to manage memory usage during training）。

**页脚参考文献**：Dettmers et al., *QLORA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023。

---

### Slide 35 · 分页优化器的工作机制

![Slide 35：基于 NVIDIA 统一内存的优化器状态换出与换入机制说明](/assets/slides/lec18-peft/slide-35.jpg)

**分页优化器**（Paged Optimizers）：

- 利用 **NVIDIA 统一内存**（NVIDIA unified memory）机制，在 CPU 与 GPU 之间自动执行页对页（page-to-page）数据传输，使 GPU 在偶发显存不足时仍能无报错继续运行（error-free GPU processing when the GPU occasionally runs out-of-memory）。
  - 类比操作系统中 CPU 内存（RAM）与磁盘（disk）之间的常规虚拟内存分页机制（like regular memory paging between CPU RAM and the disk）。
  - 具体做法：为**优化器状态**分配分页内存（paged memory）；当 GPU 出现显存不足（OOM）压力时，优化器状态页会被自动换出（evicted）至 CPU 内存，待进入优化器参数更新步骤（optimizer update step）需要访问这些状态时，再自动按页换回 GPU 显存。

---

### Slide 36 · 不同规模 LLaMA 模型的 QLoRA 显存分解

![Slide 36：7B/13B/33B/65B LLaMA 模型在 QLoRA 下的显存占比堆叠柱状图](/assets/slides/lec18-peft/slide-36.jpg)

**分页优化器与 QLoRA 显存构成**（Paged Optimizers，原论文 Figure 6）：

堆叠百分比柱状图展示了四种规模 LLaMA 模型在使用 QLoRA 时的显存分解情况（测试条件：批大小 $\text{batch size} = 1$、序列长度 $512$；输入梯度大小仅针对适配器与基础模型权重估算，未计入注意力激活；柱上数字为各组成部分的绝对显存占用，单位 **MB**）：

| LLaMA 模型规模（总显存） | 基础模型（Model，蓝） | 适配器（Adapters，红）与权重梯度（Weight gradient，黄） | 优化器状态（Optimizer，绿） | 输入梯度（Input gradient，橙） |
| :--- | :--- | :--- | :--- | :--- |
| **7B**（$6.9\text{ GB}$） | $5046\text{ MB}$ | 各约 $288\text{ MB}$ | $1152\text{ MB}$ | 顶部极薄橙条 |
| **13B**（$11.3\text{ GB}$） | $8476\text{ MB}$ | 各约 $450\text{ MB}$ | $1800\text{ MB}$ | 顶部极薄橙条 |
| **33B**（$24.7\text{ GB}$） | $19302\text{ MB}$ | 各约 $877.5\text{ MB}$ | $3510\text{ MB}$ | 顶部极薄橙条 |
| **65B**（$45.0\text{ GB}$） | $37074\text{ MB}$ | 各约 $1440\text{ MB}$ | $5760\text{ MB}$ | 顶部极薄橙条 |

**图注核心结论**：虽然部分模型总显存略微逼近或超出特定 GPU 的物理显存上限（例如 33B 需 $24.7\text{ GB}$ 接近 24GB 消费级显卡上限，65B 需 $45.0\text{ GB}$ 接近 48GB 显卡上限），但借助**分页优化器**（paged optimizer，将绿色的优化器状态在峰值期换出至 CPU）即可释放足够显存，使这些大模型顺利在单卡上完成微调。

**页脚参考文献**：Dettmers et al., *QLORA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023。

---

### Slide 37 · QLoRA 性能分析：超参数配置与 NF4 对比 FP4

![Slide 37：QLoRA 挂载模块消融、4-bit 数据类型零样本准确率与困惑度对比](/assets/slides/lec18-peft/slide-37.jpg)

**QLoRA 性能分析**（Performance of QLoRA）：

- **要点一**：默认 LoRA 超参数配置（仅挂载于注意力层）无法追平 16-bit 全量微调性能（Default LoRA Hyperparameters do not match 16-bit performance），必须将 LoRA 挂载到所有线性层。
- **要点二**：**NF4** 的性能显著优于标准 4-bit 浮点格式 **FP4**（NF4 yield better performance than 4-bit Float (FP4)）。

**底部三项实验证据解析**：

1. **左图（不同模块挂载的 RougeL 散点对比）**：纵轴为 `RougeL`（60–64+），蓝色为 4-bit QLoRA，橙色为 16-bit 全量微调基线：
   - 仅将 QLoRA 应用于注意力层（`QLoRA-Attention`）时，RougeL 仅约 63.4，明显落后于 16-bit 全量微调的 `Alpaca (ours)`（约 64.3）；
   - 应用于 FFN 层（`QLoRA-FFN`）提升至约 64.0；
   - 应用于**全部线性层**（`QLoRA-All`）达到约 64.5，全面追平甚至小幅超越 16-bit 全量微调（且远高于 `Stanford-Alpaca` 的 59.7–61.2）。
2. **中图（4-bit LLaMA 零样本准确率随总比特数变化曲线）**：横轴为对数刻度的总模型比特数（`Total model bits`，$10^{10}\text{--}10^{11}+$），纵轴为平均零样本准确率（`Mean zeroshot accuracy`，0.60–0.67+）。在所有模型规模下，`NFloat`（橙线）和 `NFloat + DQ`（绿线，且总比特数更少、曲线略微左移占优）均大幅领先标准 `Float`（蓝线，约高出 1–1.5 个百分点）。
3. **右表（原文 Table 2：Pile Common Crawl 平均困惑度，覆盖 125M 至 13B 的 OPT、BLOOM、LLaMA 与 Pythia 模型）**：

| 数据类型（Data type） | 平均困惑度（Mean PPL，越低越好） |
| :--- | :--- |
| Int4 | 34.34 |
| Float4 (E2M1) | 31.07 |
| Float4 (E3M0) | 29.48 |
| **NFloat4 + DQ** | **27.41** |

**页脚参考文献**：Dettmers et al., *QLORA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023。

---

### Slide 38 · QLoRA 实验结果：5-shot MMLU 对比 16-bit 微调

![Slide 38：LLaMA 7B-65B 在 Alpaca 与 FLAN v2 上的 5-shot MMLU 准确率对比表](/assets/slides/lec18-peft/slide-38.jpg)

**QLoRA 实验结果**（Experiments of QLoRA）：

- **核心结论**：4-bit QLoRA 的性能完全追平 16-bit 全参数微调与 16-bit LoRA 微调（4-bit QLoRA matches 16-bit full fine-tuning and 16-bit LoRA performance）。

**原文 Table 4 完整数据**（LLaMA 7B–65B 模型在 Alpaca 与 FLAN v2 数据集上使用不同数据类型微调后的 5-shot MMLU 测试集平均准确率；整体而言，采用双重量化的 NF4 追平 BFloat16 性能，而 FP4 稳定落后约 1 个百分点；幻灯片用红框重点标出最右侧 `Mean` 列）：

| 数据类型 \ 模型与数据集 | 7B Alpaca | 7B FLAN v2 | 13B Alpaca | 13B FLAN v2 | 33B Alpaca | 33B FLAN v2 | 65B Alpaca | 65B FLAN v2 | 总平均（Mean，高亮） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BFloat16** | 38.4 | 45.6 | 47.2 | 50.6 | 57.7 | 60.5 | 61.8 | 62.5 | **53.0** |
| **Float4** | 37.2 | 44.0 | 47.3 | 50.0 | 55.9 | 58.5 | 61.3 | 63.3 | **52.2** |
| **NFloat4 + DQ** | 39.0 | 44.5 | 47.5 | 50.7 | 57.3 | 59.2 | 61.8 | 63.9 | **53.1** |

**页脚参考文献**：Dettmers et al., *QLORA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023。

---

## 四、代码走读、总结与延伸阅读

### Slide 39 · 本讲大纲：代码走读

![Slide 39：大纲定位至代码走读章节](/assets/slides/lec18-peft/slide-39.jpg)

**大纲**（Outline，左侧红色箭头指向第四部分）：

- 参数高效微调概览（Overview of Parameter Efficient Fine-Tuning）
- LoRA：低秩适配（抗干扰适配器，CIAT）（LoRA: Low-rank Adaptation, Counter-interference adapter, CIAT）
- QLoRA：量化与低秩联合训练（QLoRA: Quantization + Low-rank training）
- $\Rightarrow$ **代码走读**（Code Walkthrough）

---

### Slide 40 · LoRA 代码走读（一）：定义 `LoRALayer` 基类

![Slide 40：LoRALayer 基类定义代码截图](/assets/slides/lec18-peft/slide-40.jpg)

**LoRA 代码走读**（LoRA Code Walkthrough）：

- **定义 LoRA 基础抽象层**（Define the LoRA Layer），用于统一管理秩 $r$、缩放系数 $\alpha$、可选 Dropout 以及权重合并状态标志：

```python
class LoRALayer():
    def __init__(
        self,
        r: int,
        lora_alpha: int,
        lora_dropout: float,
        merge_weights: bool,
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        # Optional dropout
        if lora_dropout > 0.:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        # Mark the weight as unmerged
        self.merged = False
        self.merge_weights = merge_weights
```

**逐行要点**：
- `self.r` 与 `self.lora_alpha` 共同决定低秩增量分支的缩放系数 $\alpha / r$；
- 当 `lora_dropout > 0.` 时构造 `nn.Dropout`，否则退化为恒等映射 `lambda x: x`；
- `self.merged = False` 标记当前低秩权重尚未合并进预训练主权重，`self.merge_weights` 控制切换到评估模式时是否自动合并。

---

### Slide 41 · LoRA 代码走读（二）：在线性层中实现 LoRA 与参数冻结

![Slide 41：Linear 类中初始化 LoRA 矩阵 A、B 并冻结原权重代码截图](/assets/slides/lec18-peft/slide-41.jpg)

**LoRA 代码走读**（LoRA Code Walkthrough）：

- **在全连接线性层中实现 LoRA**（LoRA implement in the linear layer），通过多重继承 `nn.Linear` 与 `LoRALayer` 复用标准线性层接口。
- **初始化 LoRA 矩阵 A 与 B**（Initialize the LoRA A and B layer，代码中第一处红框高亮）。
- **冻结预训练权重矩阵**（Freeze the pre-trained weight matrix，代码中第二处红框高亮）。

```python
class Linear(nn.Linear, LoRALayer):
    # LoRA implemented in a dense layer
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.,
        fan_in_fan_out: bool = False, # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        merge_weights: bool = True,
        **kwargs
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                           merge_weights=merge_weights)

        self.fan_in_fan_out = fan_in_fan_out
        # Actual trainable parameters
        if r > 0:
            self.lora_A = nn.Parameter(self.weight.new_zeros((r, in_features)))
            self.lora_B = nn.Parameter(self.weight.new_zeros((out_features, r)))
            self.scaling = self.lora_alpha / self.r
            # Freezing the pre-trained weight matrix
            self.weight.requires_grad = False
        self.reset_parameters()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.transpose(0, 1)
```

**关键实现细节**：
- `self.lora_A` 形状为 `(r, in_features)`，`self.lora_B` 形状为 `(out_features, r)`（随后在 `reset_parameters()` 中通常对 `lora_A` 做 Kaiming 均匀初始化、保持 `lora_B` 为全零，使训练起始时增量 $\Delta W = B A = 0$，保证模型初始输出与原预训练模型完全一致）；
- `self.weight.requires_grad = False` 明确冻结主权重，使其不再产生梯度与优化器状态；
- `fan_in_fan_out=True` 用于兼容 GPT-2 等将权重按 `(fan_in, fan_out)` 排布的 `Conv1D` 风格线性层。

---

### Slide 42 · LoRA 代码走读（三）：权重合并与双分支前向传播

![Slide 42：LoRA Linear 类的 train 模式权重合并与 forward 双分支计算代码截图](/assets/slides/lec18-peft/slide-42.jpg)

**LoRA 代码走读**（LoRA Code Walkthrough）：

- **`train` 方法在训练与评估模式间自动拆分或合并权重**（Train module merge the weights of LoRA layer into the pre-train weights）：
  - 当切换到**评估模式**（`mode=False`）且 `self.merge_weights` 为真、尚未合并时，直接执行 `self.weight.data += T(self.lora_B @ self.lora_A) * self.scaling`（红框高亮）并置 `self.merged = True`，消除推理额外开销；
  - 当切回**训练模式**（`mode=True`）且当前已合并时，减去对应增量以还原未合并状态。
- **前向传播计算双分支之和**（Given an input $x$, the forward process compute the sum of the result from two branches，红框高亮）：

$$h = W_0 x + \Delta W x = W_0 x + B A x$$

```python
def train(self, mode: bool = True):
    def T(w):
        return w.transpose(0, 1) if self.fan_in_fan_out else w
    nn.Linear.train(self, mode)
    if mode:
        if self.merge_weights and self.merged:
            # Make sure that the weights are not merged
            if self.r > 0:
                self.weight.data -= T(self.lora_B @ self.lora_A) * self.scaling
            self.merged = False
    else:
        if self.merge_weights and not self.merged:
            # Merge the weights and mark it
            if self.r > 0:
                self.weight.data += T(self.lora_B @ self.lora_A) * self.scaling
            self.merged = True

def forward(self, x: torch.Tensor):
    def T(w):
        return w.transpose(0, 1) if self.fan_in_fan_out else w
    if self.r > 0 and not self.merged:
        result = F.linear(x, T(self.weight), bias=self.bias)
        result += (self.lora_dropout(x) @ self.lora_A.transpose(0, 1) @ self.lora_B.transpose(0, 1)) * self.scaling
        return result
    else:
        return F.linear(x, T(self.weight), bias=self.bias)
```

---

### Slide 43 · QLoRA 代码实现与 `BitsAndBytesConfig` 配置

![Slide 43：使用 Hugging Face Transformers 与 BitsAndBytesConfig 加载 4-bit QLoRA 模型代码](/assets/slides/lec18-peft/slide-43.jpg)

**QLoRA 代码**（QLoRA code）：

使用 QLoRA 进行训练时，只需在加载预训练模型时传入量化配置，随后按常规方式挂载 LoRA 运行即可。`BitsAndBytes` 库内置了面向 CUDA 量化与反量化算子的定制封装（To train with QLoRA, load the model with the quantization config, then run with LoRA. BitsAndBytes contains custom wrapper for CUDA quantization operations）：

```python
AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=args.bits == 4,
        load_in_8bit=args.bits == 8,
        llm_int8_threshold=6.0,
        llm_int8_has_fp16_weight=False,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=args.double_quant,
        bnb_4bit_quant_type=args.quant_type,
    )
)
```

**关键配置项说明**：
- `load_in_4bit` / `load_in_8bit`：控制是否以 4-bit（QLoRA）或 8-bit 加载基础权重；
- `bnb_4bit_compute_dtype`：指定反量化后的计算精度（通常设为 `torch.bfloat16`）；
- `bnb_4bit_use_double_quant`：是否启用双重量化（DQ）；
- `bnb_4bit_quant_type`：指定 4-bit 量化格式（如 `"nf4"` 或 `"fp4"`）。

**推理演示链接**（Inference Demo）：https://github.com/artidoro/qlora/blob/main/examples/guanaco_7B_demo_colab.ipynb

---

### Slide 44 · 总结（一）：LoRA/CIAT 核心要点

![Slide 44：LoRA/CIAT 总结](/assets/slides/lec18-peft/slide-44.jpg)

**总结**（Summary）：

- **高性价比的大模型适配**：LoRA/CIAT 通过以低秩形式仅修改极少数参数，实现了低成本的大模型微调（enables cost-effective adaptation of large models by modifying fewer parameters (low-rank)）。
- **良好的扩展性**（Scalability）：在 GPT-3 等超大规模模型上依然表现出色，大幅降低了大模型适配的硬件门槛（Effective for giant models like GPT-3, making adaptation more accessible）。
- **低数据场景优势**（Low-Data Efficacy）：在数据量受限的场景下表现尤为突出，减少了对海量微调数据的依赖（Superior in low-data settings, reducing the need for large datasets）。

---

### Slide 45 · 总结（二）：QLoRA 核心要点

![Slide 45：QLoRA 总结](/assets/slides/lec18-peft/slide-45.jpg)

**总结**（Summary）：

- **核心技术组合**：QLoRA 使用 **NF4** 对基础权重执行**双重量化**，并在 **BF16** 精度下完成前向与反向计算（double quantizing weights using NF4, computing in BF16）。
- **无损微调质量**：QLoRA 能够达到与原始 16-bit 低秩适配器（LoRA）相媲美的微调效果（matches original Low-rank Adapter performance）。
- **单卡微调里程碑**：这是首个能够在**单张消费级 GPU** 上微调 **33B 参数大语言模型**的方法（1st method that enables fine-tuning of 33B LLM on a single consumer GPU）。

---

### Slide 46 · 下一讲延伸阅读：FlashAttention 系列论文

![Slide 46：下一讲推荐阅读文献 FlashAttention 1/2/3](/assets/slides/lec18-peft/slide-46.jpg)

**下一讲延伸阅读**（Reading for Next Lecture）：

- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022.
- Tri Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. ICLR 2024.
- Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*. NeurIPS 2024.

---

### Slide 47 · 课堂测验（Quiz）

![Slide 47：课堂测验页](/assets/slides/lec18-peft/slide-47.jpg)

**课堂测验**（Quiz）：本页为课堂随堂测验过渡页，用于检验本讲关于参数高效微调（PEFT）、LoRA/CIAT 显存与低秩推导，以及 QLoRA（NF4、双重量化与分页优化器）的核心概念掌握情况。
