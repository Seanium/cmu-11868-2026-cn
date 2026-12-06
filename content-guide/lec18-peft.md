<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 微调显存墙与 PEFT 谱系</div>
    <p>拆解全量微调、LoRA 与 QLoRA 的逐比特显存账本（LLaMA-8B 从 80 GB 压至 33 GB 再至 9.2 GB），厘清选择式、加法式与重参数化三大 PEFT 路线。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · LoRA / CIAT 数学与系统机制</div>
    <p>从低秩增量重参数化出发，完整推导前反向矩阵梯度、初始化不变量、零延迟推理合并与多领域热切换，厘清冻结主干下的真实 FLOPs 账单。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · QLoRA 三大系统创新</div>
    <p>深挖 4-bit NormalFloat 分位量化构造、64/256 双重量化位宽精算（4.127 bit/param）与 NVIDIA 统一内存 Paged Optimizers，实现 65B 单卡 48 GB 无损微调。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 实证边界与源码逐行精读</div>
    <p>完整复盘 GLUE、E2E NLG、GPT-3 175B、GSM8K 与 MMLU 基准消融，并逐行拆解 PyTorch <code>LoRALayer</code> 合并状态机与 <code>BitsAndBytesConfig</code> 实战配置。</p>
  </div>
</div>

本讲对应 CMU 11-868 **Lecture 18：大模型参数高效微调**（Parameter Efficient Fine-Tuning for LLM，主讲：Lei Li；致谢：Kath Choi、Jiaqi Song、Xianwei Zou、Hanshi Sun、Steven Kolawole），围绕 **CIAT**（Zhu et al., EMNLP 2021）、**LoRA**（Hu et al., ICLR 2022）与 **QLoRA**（Dettmers et al., NeurIPS 2023）三条主线，系统阐述如何通过低秩增量注入与 4-bit 量化训练协同打破大模型微调显存墙。前序量化基础与 GPTQ 误差补偿详见 [Lecture 16 · 模型量化基础](../lec16-quantization1/) 与 [Lecture 17 · 模型量化进阶（GPTQ）](../lec17-quantization2/)，分布式全量训练显存分片见 [Lecture 15 · DeepSpeed ZeRO](../lec15-zero/)，下一讲硬件感知注意力内核见 [Lecture 19 · FlashAttention 1–4](../lec19-flashattention/)。

---

## 一、前序回顾与大模型微调显存墙

### 1. 前序量化技术回顾

在进入低比特微调之前，先汇总前两讲（[L16](../lec16-quantization1/) 与 [L17](../lec17-quantization2/)）建立的权重量化基线——它们构成了 QLoRA 量化存储层的直接前置知识：

| 技术类别 | 代表方法 | 核心机制与系统收益 |
| :--- | :--- | :--- |
| **直接低比特量化** | `absmax` / `zero-point` | `absmax` 按最大绝对值线性对称缩放；`zero-point` 通过零点偏移与缩放因子实现非对称仿射映射 |
| **逐层量化与混合精度** | AdaQuant / ZeroQuant（KD）/ LLM.int8() | 逐层校准权重与激活误差；ZeroQuant 引入知识蒸馏辅助；LLM.int8() 将离群特征通道分离至 FP16 以保精度 |
| **二阶误差补偿量化** | **GPTQ** | 逐层量化 + 基于海森逆矩阵的权重误差补偿 + Cholesky 预计算，可将主流开源大模型无损压至 **3-bit / 4-bit** 并带来端到端推理加速 |

### 2. 全量微调、LoRA 与 QLoRA 的显存定量账本

大模型全量微调（Full-parameter Fine-Tuning）需要同步更新全部 $N$ 个参数，因此单卡必须常驻**模型权重、权重梯度、优化器状态**与**前向激活**四类张量。将三代微调方案按「单参数摊销比特数」并列对比（以半精度 Adam 为讲义基准口径）：

| 显存组成部分 | 全量微调（Half-precision Adam） | LoRA 微调（16-bit 基座） | QLoRA 微调（4-bit NF4 基座） |
| :--- | :--- | :--- | :--- |
| **基座权重（Weight）** | $16\text{ bits}$ （$2\text{ B} \times N$） | $16\text{ bits}$ （冻结） | **$4\text{ bits}$** （冻结，含双重量化 $\approx 4.13\text{ bits}$） |
| **权重梯度（Weight Gradient）** | $16\text{ bits}$ （$2\text{ B} \times N$） | **$\sim 0.4\text{ bits}$** （仅适配器） | **$\sim 0.4\text{ bits}$** （仅适配器） |
| **优化器状态（Optimizer States）** | $2 \times 16\text{ bits}$ （$4\text{ B} \times N$） | **$\sim 0.8\text{ bits}$** （仅适配器一/二阶矩） | **$\sim 0.8\text{ bits}$** （仅适配器一/二阶矩） |
| **适配器权重（Adapter Weights）** | $0$ | $\sim 0.4\text{ bits}$ | $\sim 0.4\text{ bits}$ |
| **前向激活（Activations）** | $\sim 1\text{–}2\times$ 参数规模 | $\sim 1\text{–}2\times$ 参数规模 | $\sim 1\text{–}2\times$ 参数规模 |
| **LLaMA-8B 总工作显存** | **$\sim 80\text{ GB}$**（逼近/超出单卡 80 GB 上限） | **$\sim 33\text{ GB}$**（可装入单张 A100） | **$\sim 9.2\text{ GB}$**（消费级显卡即可运行） |

<div class="intuition-box">
<div class="box-label">口径对齐 · 讲义三处显存数字的精确算术来源</div>

阅读原讲义时，不同页面分别给出了 8B 与 65B 的显存实算数字，背后的参数占比与优化器精度假设完全可逐项核验：

1. **为什么 LoRA / QLoRA 摊销到每个基座参数上恰好是 $0.4\text{ bit}$ 权重、$0.4\text{ bit}$ 梯度与 $0.8\text{ bit}$ 优化器状态？**
   设可训练适配器参数占基座总参数 $N$ 的比例为 $\rho \approx 2.5\%$（例如在所有线性层挂 LoRA，8B 模型对应约 $200\text{M}$ 适配器参数）：
   - 适配器权重（16-bit）：$0.025 \times 16 = 0.4\text{ bits/param}$；
   - 适配器梯度（16-bit）：$0.025 \times 16 = 0.4\text{ bits/param}$；
   - 适配器优化器状态（Adam 两份 16-bit 矩估计）：$0.025 \times 32 = 0.8\text{ bits/param}$。
   三项之和仅 $1.6\text{ bits/param}$（约 $0.2\text{ B/param}$）。对 LLaMA-8B 而言：
   - **全量微调**：静态状态 $8\text{B} \times (2 + 2 + 4)\text{ B} = 64\text{ GB}$，叠加约 $16\text{ GB}$ 激活 $\Rightarrow \mathbf{80\text{ GB}}$；
   - **LoRA**：基座权重 $16\text{ GB}$ + 适配器三项 $1.6\text{ GB}$ + 激活约 $15\text{–}16\text{ GB}$ $\Rightarrow \mathbf{\approx 33\text{ GB}}$；
   - **QLoRA**：4-bit 基座权重 $4\text{ GB}$（含双重量化 $\approx 4.13\text{ GB}$）+ 适配器三项 $1.6\text{ GB}$ + 激活（配合梯度检查点压缩至约 $3.5\text{ GB}$）$\Rightarrow \mathbf{\approx 9.2\text{ GB}}$。
2. **仅改注意力层时的极致压缩（Slide 15）**：若仅在注意力投影矩阵加小秩 LoRA，LLaMA-8B 的可训练参数可压低至 **$4\text{M}$**（占比仅 $0.05\%$）。按 BF16 权重（$2\text{ B}$）与 $3\times$ 规模的梯度+Adam 状态（$6\text{ B}$）口径对比：全量微调为权重 $16\text{ GB}$ + 优化器/状态 $48\text{ GB}$；LoRA 骤降至适配器权重 **$8\text{ MB}$** + 优化器/状态 **$24\text{ MB}$**，动态更新态显存削减 **$2000\times$**。
3. **65B 模型混合精度 FP32 Adam 口径（Slide 24，Dettmers et al. 2023）**：在工业标准的 FP32 主权重+动量+方差（总计 $12\text{ B/param}$ 静态优化器状态，详见 [L15 ZeRO](../lec15-zero/)）下，微调 LLaMA-65B 的平均显存高达 **$780\text{ GB}$**（仅优化器状态就占 $65 \times 12 = 780\text{ GB}$ 级别）；QLoRA 将其压至单张 GPU 的 **$48\text{ GB}$**，降幅超过 **$16\times$**。

</div>

### 3. PEFT 方法三大技术流派全景

根据 Lialin et al. (2024) *Scaling Down to Scale Up: A Guide to Parameter-Efficient Fine-Tuning* 的系统分类，现有参数高效微调方法可划分为**选择式**、**加法式**与**重参数化式**三大族（以及三者交叠产生的混合方法）：

```text
PEFT 方法全景（Lialin et al., 2024）
├── 1. 选择式（Selection-based）：冻结大部分权重，仅微调选定子集
│   ├── 结构化子集：BitFit（仅偏置）、LN Tuning（仅层归一化）、Attention Tuning、FAR
│   └── 稀疏掩码（Sparse）：Diff-Pruning、LT-SFT、Fish-Mask、Sparse LoRA（与重参数化交叠）
│
├── 2. 加法式（Addition-based）：引入全新可训练层或前缀参数
│   ├── 适配器（Adapters）：Adapters、Parallel Adapters、AdaMix、MAM Adapter、
│   │                       PHM Adapter、Compacter、KronA_res^B、S4、Sparse Adapter
│   ├── 软提示（Soft Prompts）：Prompt-tuning、Prefix-Tuning、P-tuning、IPT、WARP、Spot
│   └── 其他侧向/缩放结构：Ladder-Side Tuning、AttentionFusion、(IA)^3、LeTS、UniPELT（融合多类）
│
└── 3. 重参数化式（Reparametrization-based）：用低秩/结构化分解表征权重更新，推理期可合并
    ├── *LoRA 家族：LoRA / CIAT、QLoRA、ReLoRA、fLoRA
    └── 其他分解：KronA（Kronecker 积分解）、Intrinsic-SAID
```

三类路线的系统工程权衡一目了然：

| 流派 | 训练显存节省 | 推理额外延迟 | 上下文长度损耗 | 核心系统瓶颈 |
| :--- | :---: | :---: | :---: | :--- |
| **选择式**（如 BitFit） | 极高 | **无** | 无 | 表达能力受限于预定义子集，复杂生成/推理任务精度常低于全量微调 |
| **加法式 · 串行 Adapter** | 高 | **有**（加深网络串行深度） | 无 | 小批量推理时额外小矩阵乘受限于 Kernel 启动延迟与 HBM 访存 |
| **加法式 · Soft Prompts** | 极高 | **有**（有效序列变长） | **有**（前缀占据窗口） | 缩短可用上下文，且过长软提示在百亿级模型上出现精度非单调退化 |
| **重参数化 · LoRA / CIAT** | 高 | **无**（线性合并回原权重） | 无 | 推理阶段与原模型完全同构，且支持多任务插件热切换 |

---

## 二、LoRA / CIAT：低秩增量适配的数学与系统机制

### 1. 学术渊源与低秩重参数化公式

低秩增量适配（Low-Rank Adaptation）的核心思想是**冻结预训练权重矩阵 $W_0$，将下游任务的权重变化量 $\Delta W$ 约束为一个极低秩的矩阵乘积**。

- **学术脉络**：该结构最早在多语言机器翻译工作 **CIAT**（*Counter-Interference Adapter for Multilingual Machine Translation*, Zhu et al., EMNLP 2021）中提出，用于缓解多语言共享主干间的负迁移干扰；随后在 **LoRA**（*Low-Rank Adaptation of Large Language Models*, Hu et al., ICLR 2022）中被独立重新发现并系统化推广到大语言模型微调。

<div class="formula-card">
<div class="box-label">核心方程 · 低秩增量重参数化（讲义符号 vs 工程代码符号）</div>

设某一线性层的预训练权重为 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$（方阵情形 $d_{\text{out}} = d_{\text{in}} = d$），设定秩 $r \ll \min(d_{\text{in}}, d_{\text{out}})$（常见取 $r = 8$ 或 $r = 16$）：

1. **讲义与 CIAT 符号约定**（Slide 10 / 13）：
   $$
   W' = W_0 + \Delta W = W_0 + A_{d \times r} \cdot B_{r \times d}, \qquad y = W_0 x + A (B x)
   $$
   其中 $B \in \mathbb{R}^{r \times d}$ 负责**降维投影**（Down Projection，$d \to r$），$A \in \mathbb{R}^{d \times r}$ 负责**升维投影**（Up Projection，$r \to d$）。

2. **Hu et al. 论文与 PyTorch `loralib` 代码约定**（Slide 41–42）：
   $$
   h = W_0 x + \frac{\alpha}{r}\, B_{\text{out} \times r} A_{r \times \text{in}}\, x
   $$
   代码中 `lora_A` 维度为 `(r, in_features)`（降维），`lora_B` 维度为 `(out_features, r)`（升维），并乘以常数缩放因子 $s = \alpha / r$。

> **符号对齐提示**：两套写法数学完全等价，仅交换了字母 $A$ 与 $B$ 的名称。本章数学推导沿用讲义 Slide 10–13 的 $W' = W_0 + A_{d \times r} B_{r \times d}$，第五节源码精读严格对应 `loralib` 中的 `lora_B @ lora_A`。

</div>

#### 注入位置差异：标准 LoRA vs CIAT

在标准 Transformer 架构（Encoder-Decoder 或 Decoder-only）中，不同方法选择注入低秩旁路的层集合存在明确区别：

- **标准 LoRA**（Hu et al., 2022）：默认仅作用于多头注意力层的投影权重 $W_Q, W_K, W_V, W_O$（常见仅 $W_Q, W_V$ 或全部四个，取 $r = 8$ 或 $16$），**保留 FFN 线性层不动**（原论文认为 FFN 主要承载预训练事实知识，冻结有助于防遗忘）。
- **CIAT**（Zhu et al., 2021）：不仅在 Self-Attention 旁路挂载 `Layer Adapter`（结构为 `Down Projection → ReLU → Up Projection` 残差分支），还进一步在 **FFN 层**与 **Embedding 层**（`LayerNorm → Down Projection → ReLU → Up Projection` 的 `Emb Adapter`）同时注入适配器，实证效果优于仅改注意力层。后文的 QLoRA 消融实验同样证实：在 4-bit 量化微调中，将 LoRA 覆盖至包括 FFN 在内的**全部线性层**是追平 16-bit 精度的必要条件。

### 2. 参数量压缩与初始化不变量

对单个 $d \times d$ 权重矩阵而言，原始参数量为 $d^2$，引入秩 $r$ 的低秩分支 $(A, B)$ 后，可训练参数量仅为 $2dr$，压缩比为：

$$
\text{可训练参数占比} = \frac{2dr}{d^2} = \frac{2r}{d}
$$

代入典型大模型维度 $d = 4096$、$r = 8$，单层可训练参数仅占原矩阵的 $\frac{16}{4096} = \mathbf{0.39\%}$；即使 $d = 12288$（GPT-3 175B），$r = 8$ 时占比仅 **$0.13\%$**。

**为何必须「一零一随机」初始化？**
训练起点（$t = 0$）必须满足 $\Delta W_0 = A_0 B_0 = 0$，使微调第一步的前向输出严格等于预训练模型，避免随机噪声摧毁原有表征。但绝不能将 $A_0$ 和 $B_0$ 同时初始化为 $0$——下文反向公式会立即证明，若 $A_0 = 0$ 且 $B_0 = 0$，则第一步梯度 $\frac{\partial L}{\partial A} = g_{\text{out}}(B_0 x)^T = 0$ 且 $\frac{\partial L}{\partial B} = (A_0^T g_{\text{out}}) x^T = 0$，参数将永久锁死在零点！因此标准做法是**降维矩阵采用随机高斯或 Kaiming 均匀初始化，升维矩阵严格初始化为全 $0$**（在 `loralib` 中即 `lora_A` 用 Kaiming Uniform，`lora_B` 用全 $0$）。

### 3. 反向传播完整推导与真实计算量分析

由于预训练矩阵 $W_0$ 冻结（`requires_grad = False`），反向传播无需计算也不必存储 $\frac{\partial L}{\partial W_0}$，仅需计算关于 $A$ 与 $B$ 的参数梯度。

<div class="formula-card">
<div class="box-label">核心方程 · LoRA / CIAT 反向参数梯度（Slide 16）</div>

设单样本列向量输入 $x \in \mathbb{R}^{d}$、输出 $y = W_0 x + A B x \in \mathbb{R}^{d}$，上游传回的输出梯度为 $g_{\text{out}} = \frac{\partial L}{\partial y} \in \mathbb{R}^{d}$，则：

$$
\begin{aligned}
\frac{\partial L}{\partial A} &= g_{\text{out}} \cdot (Bx)^T \in \mathbb{R}^{d \times r} \\
\frac{\partial L}{\partial B} &= (A^T g_{\text{out}}) \cdot x^T = (g_{\text{out}}^T A)^T x^T \in \mathbb{R}^{r \times d}
\end{aligned}
$$

> **勘误注记**：课程第 16 页幻灯片将 $\frac{\partial L}{\partial B}$ 误记为 $(g_{\text{out}}^T \cdot A) x^T$。核对矩阵维度可知，$g_{\text{out}}^T A$ 为 $1 \times r$ 行向量，$x^T$ 为 $1 \times d$ 行向量，二者无法直接相乘；必须对括号整体取转置得到 $r \times 1$ 列向量 $(g_{\text{out}}^T A)^T = A^T g_{\text{out}}$，再与 $x^T \in \mathbb{R}^{1 \times d}$ 作外积，方得维度正确的 $r \times d$ 梯度矩阵。

</div>

{% details 展开推导：基于 Frobenius 内积的 LoRA 完整反向传播（含批处理矩阵形式与真实 FLOPs 账单） %}

#### 第一步：单样本矩阵微分严格推导

利用标量损失 $L$ 对输出向量 $y$ 的一阶全微分（Frobenius 内积 $\mathrm{d}L = \langle g_{\text{out}}, \mathrm{d}y \rangle = \operatorname{tr}(g_{\text{out}}^T \mathrm{d}y)$）：

1. **对 $A \in \mathbb{R}^{d \times r}$ 求导**：固定 $W_0, B, x$，有 $\mathrm{d}y = (\mathrm{d}A)(Bx)$。代入迹表达式并利用迹的循环不变性 $\operatorname{tr}(UVW) = \operatorname{tr}(WUV)$：
   $$
   \mathrm{d}L = \operatorname{tr}\!\bigl(g_{\text{out}}^T (\mathrm{d}A)(Bx)\bigr) = \operatorname{tr}\!\bigl((Bx) g_{\text{out}}^T \,\mathrm{d}A\bigr) = \bigl\langle g_{\text{out}}(Bx)^T,\, \mathrm{d}A \bigr\rangle_F
   $$
   故 $\dfrac{\partial L}{\partial A} = g_{\text{out}}(Bx)^T \in \mathbb{R}^{d \times r}$。

2. **对 $B \in \mathbb{R}^{r \times d}$ 求导**：固定 $W_0, A, x$，有 $\mathrm{d}y = A(\mathrm{d}B)x$。同样利用迹的循环不变性：
   $$
   \mathrm{d}L = \operatorname{tr}\!\bigl(g_{\text{out}}^T A (\mathrm{d}B) x\bigr) = \operatorname{tr}\!\bigl(x g_{\text{out}}^T A \,\mathrm{d}B\bigr) = \bigl\langle (A^T g_{\text{out}}) x^T,\, \mathrm{d}B \bigr\rangle_F
   $$
   故 $\dfrac{\partial L}{\partial B} = (A^T g_{\text{out}}) x^T \in \mathbb{R}^{r \times d}$。

3. **对输入 $x \in \mathbb{R}^{d}$ 求导（容易被忽略但绝不可省！）**：固定 $W_0, A, B$，有 $\mathrm{d}y = (W_0 + AB)\mathrm{d}x$，因此回传给浅层的激活梯度为：
   $$
   g_{\text{in}} = \frac{\partial L}{\partial x} = W_0^T g_{\text{out}} + B^T (A^T g_{\text{out}})
   $$

#### 第二步：实际训练中的批处理行向量形式

设输入批张量 $X \in \mathbb{R}^{B \times d_{\text{in}}}$（$B$ 为总 Token 数）、上游梯度 $G_{\text{out}} \in \mathbb{R}^{B \times d_{\text{out}}}$，且 $Y = X W_0^T + (X B^T) A^T$（记隐状态 $Z = X B^T \in \mathbb{R}^{B \times r}$），则：
$$
\frac{\partial L}{\partial A} = G_{\text{out}}^T Z \in \mathbb{R}^{d_{\text{out}} \times r}, \qquad
\frac{\partial L}{\partial B} = (G_{\text{out}} A)^T X \in \mathbb{R}^{r \times d_{\text{in}}}, \qquad
G_{\text{in}} = G_{\text{out}} W_0 + (G_{\text{out}} A) B \in \mathbb{R}^{B \times d_{\text{in}}}
$$

#### 第三步：为什么 LoRA 的计算加速约在 $1.3\times\text{–}1.5\times$ 而非 $100\times$？

比较单层方阵（$d \times d$）在全量微调与 LoRA 下处理 $B$ 个 Token 的总 FLOPs（每次 $M \times K$ 乘 $K \times N$ 矩阵计 $2MKN$ FLOPs）：

- **全量微调**：前向 $Y = X W_0^T$ 耗 $2 B d^2$；反向求激活梯度 $G_{\text{in}} = G_{\text{out}} W_0$ 耗 $2 B d^2$；反向求权重梯度 $\nabla_{W_0} = G_{\text{out}}^T X$ 耗 $2 B d^2$。总计 **$6 B d^2$**。
- **LoRA 微调**：
  - 前向 $X W_0^T + (X B^T) A^T$ 耗 $2 B d^2 + 4 B d r$；
  - 反向求激活梯度 $G_{\text{out}} W_0 + (G_{\text{out}} A) B$ **仍必须计算主干矩阵乘 $G_{\text{out}} W_0$**（因为更浅层也有 LoRA 分支需要接收梯度），耗 $2 B d^2 + 4 B d r$；
  - 反向求适配器梯度 $\nabla_A, \nabla_B$ 仅耗 $4 B d r$（彻底省去了 $2 B d^2$ 的主干权重梯度计算！）。
  - 总计 **$4 B d^2 + 12 B d r \approx 4 B d^2$**（当 $r \ll d$）。

由此得出一个核心系统结论：**LoRA 省去了全量微调反向阶段约 $1/3$ 的主干计算量（理论计算加速上限约 $1.5\times$），外加彻底消除主干权重优化器更新与多卡梯度 AllReduce 通信，从而带来显著的端到端训练提速**。

{% enddetails %}

#### 训练显存结构与系统收益汇总（Slides 14–16）

在训练阶段，LoRA 无需为任何冻结参数维护梯度与优化器状态，GPU 仅需保存五项数据：

1. **原始预训练参数** $W_0$（只读）；
2. **适配器权重**：每层 $2 \times d \times r$；
3. **适配器梯度**：每层 $2 \times d \times r$；
4. **适配器优化器状态**：Adam 一阶矩与二阶矩，合计 $2 \times (2 \times d \times r)$；
5. **前向激活**：供反向传递 $G_{\text{in}}$ 与计算 $\nabla_A, \nabla_B$。

综合收益表现为四点：**显存大幅缩减**（LLaMA-8B 可训练参数从 $8\text{B}$ 降至 $4\text{M}$）、**微调速度更快**、**可在更小显存设备上微调大模型**，以及**推理与普通 LLM 完全一致**。

### 4. 零延迟推理合并与多领域热切换（Slide 12）

部署推理时，由于线性变换满足分配律，只需将低秩增量预先加回预训练权重即可彻底消除旁路计算：

$$
W' = W_0 + A \cdot B
$$

更进一步，在多租户或多领域在线服务场景中，显存只需常驻一份合并权重 $W'$，并将不同任务/领域对应的轻量级适配器 $(A^{(k)}, B^{(k)})$（$r = 8$ 或 $16$ 时仅占数 MB）存放在显存或主机内存中。当请求从当前领域切换至新领域时，只需执行一次原地加减即可完成毫秒级热切换：

$$
W'' = W' - A \cdot B + A'' \cdot B''
$$

无需为 $K$ 个业务场景部署 $K$ 份完整的 16 GB 基座副本，极大降低了多任务推理的存储与显存成本。

---

## 三、LoRA 实证评估：基准表现、秩选择与任务边界

### 1. NLU（GLUE）与 NLG（E2E）基准完整对比

Hu et al. (2022) 在自然语言理解（NLU：RoBERTa、DeBERTa 覆盖 GLUE 全部 8 项子任务 MNLI / SST-2 / MRPC / CoLA / QNLI / QQP / RTE / STS-B）与自然语言生成（NLG：GPT-2 Medium / Large 覆盖 E2E NLG Challenge 全部 5 项指标 BLEU / NIST / MET / ROUGE-L / CIDEr）上，将 LoRA 与**六大基线**进行了系统对照：全量微调（FT）、仅偏置微调（BitFit）、前缀嵌入微调（PreEmbed）、前缀层微调（PreLayer）、适配器微调（$\text{Adpt}^D / \text{Adpt}^P / \text{Adpt}^H / \text{Adapter}^L$）及 LoRA。

#### 表 1：NLU 任务（GLUE 基准完整结果，Table 2）

| 模型与方法 | 可训练参数量 | MNLI | SST-2 | MRPC | CoLA | QNLI | QQP | RTE | STS-B | **平均（Avg.）** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\text{RoB}_{\text{base}}$ (FT)* | 125.0M | **87.6** | 94.8 | 90.2 | **63.6** | 92.8 | **91.9** | 78.7 | 91.2 | 86.4 |
| $\text{RoB}_{\text{base}}$ (BitFit)* | 0.1M | 84.7 | 93.7 | **92.7** | 62.0 | 91.8 | 84.0 | 81.5 | 90.8 | 85.2 |
| $\text{RoB}_{\text{base}}$ ($\text{Adpt}^D$)* | 0.3M | 87.1 | 94.2 | 88.5 | 60.8 | 93.1 | 90.2 | 71.5 | 89.7 | 84.4 |
| $\text{RoB}_{\text{base}}$ ($\text{Adpt}^D$)* | 0.9M | 87.3 | 94.7 | 88.4 | 62.6 | 93.0 | 90.6 | 75.9 | 90.3 | 85.4 |
| **$\text{RoB}_{\text{base}}$ (LoRA)** | **0.3M** | 87.5 | **95.1** | 89.7 | 63.4 | **93.3** | 90.8 | **86.6** | **91.5** | **87.2** |
| $\text{RoB}_{\text{large}}$ (FT)* | 355.0M | 90.2 | **96.4** | **90.9** | 68.0 | 94.7 | **92.2** | 86.6 | 92.4 | 88.9 |
| **$\text{RoB}_{\text{large}}$ (LoRA)** | **0.8M** | **90.6** | 96.2 | **90.9** | **68.2** | **94.9** | 91.6 | **87.4** | **92.6** | **89.0** |
| $\text{RoB}_{\text{large}}$ ($\text{Adpt}^P$)† | 3.0M | 90.2 | 96.1 | 90.2 | **68.3** | **94.8** | **91.9** | 83.8 | 92.1 | 88.4 |
| $\text{RoB}_{\text{large}}$ ($\text{Adpt}^P$)† | 0.8M | **90.5** | **96.6** | 89.7 | 67.8 | **94.8** | 91.7 | 80.1 | 91.9 | 87.9 |
| $\text{RoB}_{\text{large}}$ ($\text{Adpt}^H$)† | 6.0M | 89.9 | 96.2 | 88.7 | 66.5 | 94.7 | 92.1 | 83.4 | 91.0 | 87.8 |
| $\text{RoB}_{\text{large}}$ ($\text{Adpt}^H$)† | 0.8M | 90.3 | 96.3 | 87.7 | 66.3 | 94.7 | 91.5 | 72.9 | 91.5 | 86.4 |
| **$\text{RoB}_{\text{large}}$ (LoRA)†** | **0.8M** | **90.6** | 96.2 | **90.2** | 68.2 | **94.8** | 91.6 | **85.2** | **92.3** | **88.6** |
| $\text{DeB}_{\text{XXL}}$ (FT)* | 1500.0M | 91.8 | **97.2** | 92.0 | 72.0 | **96.0** | 92.7 | 93.9 | 92.9 | 91.1 |
| **$\text{DeB}_{\text{XXL}}$ (LoRA)** | **4.7M** | **91.9** | 96.9 | **92.6** | **72.4** | **96.0** | **92.9** | **94.9** | **93.0** | **91.3** |

> 注：MNLI 报告 matched/mismatched 总体准确率，CoLA 为 Matthew 相关系数，STS-B 为 Pearson 相关系数，其余为准确率；* 表示引用前人发表数值，† 表示按 Houlsby et al. (2019) 公平设定复现。

#### 表 2：NLG 任务（GPT-2 在 E2E NLG Challenge 完整结果，Table 3）

| 模型与方法 | 可训练参数量 | BLEU | NIST | MET | ROUGE-L | CIDEr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GPT-2 M (FT)* | 354.92M | 68.2 | 8.62 | 46.2 | 71.0 | 2.47 |
| GPT-2 M ($\text{Adapter}^L$)* | 0.37M | 66.3 | 8.41 | 45.0 | 69.8 | 2.40 |
| GPT-2 M ($\text{Adapter}^L$)* | 11.09M | 68.9 | 8.71 | 46.1 | 71.3 | 2.47 |
| GPT-2 M ($\text{Adapter}^H$) | 11.09M | 67.3 | 8.50 | 46.0 | 70.7 | 2.44 |
| GPT-2 M ($\text{FT}^{\text{Top2}}$)* | 25.19M | 68.1 | 8.59 | 46.0 | 70.8 | 2.41 |
| GPT-2 M (PreLayer)* | 0.35M | 69.7 | 8.81 | 46.1 | 71.4 | 2.49 |
| **GPT-2 M (LoRA)** | **0.35M** | **70.4** | **8.85** | **46.8** | **71.8** | **2.53** |
| GPT-2 L (FT)* | 774.03M | 68.5 | 8.78 | 46.0 | 69.9 | 2.45 |
| GPT-2 L ($\text{Adapter}^L$) | 0.88M | 69.1 | 8.68 | 46.3 | 71.4 | **2.49** |
| GPT-2 L ($\text{Adapter}^L$) | 23.00M | 68.9 | 8.70 | 46.1 | 71.3 | 2.45 |
| GPT-2 L (PreLayer)* | 0.77M | 70.3 | 8.85 | 46.2 | 71.7 | 2.47 |
| **GPT-2 L (LoRA)** | **0.77M** | **70.4** | **8.89** | **46.8** | **72.0** | 2.47 |

可以看到，无论是仅有 $0.3\text{M}$ 参数的 $\text{RoB}_{\text{base}}$（平均分 **87.2** > FT 86.4）、$4.7\text{M}$ 参数的 $\text{DeB}_{\text{XXL}}$（**91.3** > FT 91.1），还是仅用 $0.35\text{M}$ 参数微调 GPT-2 Medium（BLEU **70.4** > FT 68.2），LoRA 均以不到 $0.3\%$ 的可训练参数匹配甚至超越了全量微调与所有适配器基线。

### 2. 如何选择秩 $r$ 与目标权重矩阵？（Slide 23）

增大秩 $r$ 是否意味着覆盖更有意义的表示子空间？Hu et al. 在 GPT-3 175B 上对 WikiSQL 与 MultiNLI 进行了秩 $r \in \{1, 2, 4, 8, 64\}$ 及目标权重矩阵的系统消融：

| 任务（误差带） | 适配权重类型 | $r = 1$ | $r = 2$ | $r = 4$ | **$r = 8$** | $r = 64$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **WikiSQL** ($\pm 0.3\%$) | $W_q, W_v$ | 73.4 | 73.3 | 73.7 | **73.8** | 73.5 |
| **WikiSQL** ($\pm 0.3\%$) | 仅 $W_q$ | 68.8 | 69.6 | **70.5** | 70.4 | 70.0 |
| **MultiNLI** ($\pm 0.1\%$) | $W_q, W_v$ | 91.3 | 91.4 | 91.3 | **91.7** | 91.4 |

两项规律高度明确：
1. **极低秩即已饱和**：下游任务所需的增量权重矩阵具有极低的内在秩（Intrinsic Rank）。在 $(W_q, W_v)$ 上甚至 $r = 1$ 就已拿到 73.4 / 91.3 的高分，**$r = 8$ 达到峰值（73.8 / 91.7）**；将秩暴增至 $r = 64$ 既不能捕获更有价值的新子空间，反而因自由度冗余出现轻微掉点（73.5 / 91.4）。
2. **多矩阵低秩优于单矩阵高秩**：同等甚至更少参数预算下，将预算分配给 $(W_q, W_v)$（73.8）比全部砸在单个 $W_q$ 上（哪怕 $r=64$ 也仅 70.0）高出 **3.4 个百分点**。

### 3. 千亿级扩展压力测试与数学推理容量边界

#### 压力测试：GPT-3 175B 上的非单调退化现象（Slide 20）

在 GPT-3 175B（$\log_{10}(\#\text{Params}) \approx 11.24$）的 WikiSQL 与 MultiNLI-matched 验证集扩展实验中，各方法随可训练参数规模变化呈现截然不同的趋势：

- **非单调塌陷**：`PrefixEmbed`（软提示嵌入）与 `PrefixLayer`（逐层软提示）**并不随可训练参数增加单调受益**——在参数量跨过约 $10^7$ 后验证准确率急剧下跌（如 WikiSQL 上 `PrefixEmbed` 从约 0.63 跌回 0.56，`PrefixLayer` 从 0.70 跌回 0.65），因为过长的可学习前缀严重挤压并扭曲了自注意力的原始上下文分布。
- **稳定扩展**：`Adapter(H)` 在约 $10^7\text{–}10^8$ 参数区间趋于平稳，而 **LoRA** 在极小参数区间（$10^{6.5}\text{–}10^7$）即超越所有基线并与全量微调（Fine-Tune）齐平，且在继续放大参数量时保持极高稳定性。

#### 能力边界：数学推理（GSM8K）上的尺度效应（Slide 28，Anyscale 评测）

LoRA 并非在所有模型尺度与任务上都能无条件追平全量微调。Anyscale 在小学数学多步推理基准 **GSM8K** 上对比了 LLaMA 7B / 13B / 70B（Baseline、LoRA 与 Full-parameter Fine-tuning）以及 GPT-4（准确率约 **0.98**）：

| 模型规模 | 基座模型（Baseline） | LoRA 微调 | 全量微调（Full-parameter） | 关键观察 |
| :--- | :---: | :---: | :---: | :--- |
| **LLaMA-7B** | $\sim 0.14$ | $\sim 0.23$ | $\sim 0.30$ | 较小模型上，LoRA 相对全量微调存在明显精度鸿沟（约 7 个百分点） |
| **LLaMA-13B** | $\sim 0.28$ | $\sim 0.36$ | $\sim 0.47$ | 中等模型在强推理任务上，低秩更新容量仍明显落后于全量微调（约 11 个百分点） |
| **LLaMA-70B** | $\sim 0.58$ | **$\sim 0.61$** | **$\sim 0.62$** | 底座足够强大时，LoRA 几乎完全追平全量微调 |
| **GPT-4（参考）** | — | — | $\sim 0.98$ | 顶级闭源模型参考上界 |

<div class="intuition-box">
<div class="box-label">工程选型直觉 · 什么时候 LoRA 够用，什么时候必须加宽覆盖或全量微调？</div>

当下游任务主要是**风格对齐、指令遵循、抽取或分类**，或者基座模型本身已具备充沛的领域推理能力（如 70B 级模型）时，任务适配本质是在原特征空间内做低秩重定向，小秩 LoRA 即可无损替代全量微调。但若在**小参数模型（7B/13B）上注入全新高密度领域知识或复杂多步数学/代码推理能力**，仅对 Attention 做小秩微调会出现容量瓶颈——工程上应将 LoRA 扩展至全部线性层（含 FFN）并适当提高秩 $r$，或在算力允许时直接采用全量微调。

</div>

---

## 四、QLoRA：4-bit 量化与低秩微调的系统融合

### 1. PTQ、QAT 与 QLoRA 的双精度计算架构

回顾前两讲的量化范式：
- **训练后量化（PTQ，如 GPTQ）**：直接将已训练好的模型权重转换为低比特，**不进行重训练**，极度依赖校准集与误差补偿。
- **量化感知训练（QAT）**：将量化/反量化过程直接嵌入训练计算图，使模型梯度能够主动适应量化误差，通常能获得更优精度。

**QLoRA**（Dettmers et al., NeurIPS 2023）将 **4-bit 权重量化存储**与 **BF16 低秩微调**结合，提出三大核心系统创新——**4-bit NormalFloat**（NF4）、**双重量化**（Double Quantization）与**分页优化器**（Paged Optimizers），成功将 **65B 模型微调的平均显存从 780 GB 压缩至单张 GPU 的 48 GB**，并保持与 16-bit 全量微调等价的下游性能。

QLoRA 严格区分**存储数据类型**（NF4）与**计算数据类型**（BF16），每个训练迭代执行四步流水线（Slides 25 & 33）：

1. 将冻结的预训练权重通过**双重量化**压缩并常驻存储为 **NF4** 格式（一级缩放因子 $c_2$ 存为 FP8、块大小 64；二级缩放因子 $c_1$ 存为 FP32、块大小 256）；
2. 计算当前线性层时，通过**双重反量化**即时将权重恢复为 **BF16**；
3. 输入激活、LoRA 权重（$\mathbf{L}_1, \mathbf{L}_2$）与前/反向矩阵乘全部在 **BF16** 下执行；
4. 仅计算并更新 **LoRA 参数的 BF16 梯度**，随即丢弃临时反量化的 BF16 基座权重。

<div class="formula-card">
<div class="box-label">核心方程 · QLoRA 单个线性层的前向计算与双重反量化（Slide 41）</div>

$$
\mathbf{Y}^{\text{BF16}} = \mathbf{X}^{\text{BF16}} \operatorname{doubleDequant}\!\bigl(c_1^{\text{FP32}},\, c_2^{k\text{-bit}},\, \mathbf{W}^{\text{NF4}}\bigr) + \mathbf{X}^{\text{BF16}} \mathbf{L}_1^{\text{BF16}} \mathbf{L}_2^{\text{BF16}}
$$

其中双重反量化算子定义为：

$$
\operatorname{doubleDequant}\!\bigl(c_1^{\text{FP32}},\, c_2^{k\text{-bit}},\, \mathbf{W}^{k\text{-bit}}\bigr) = \operatorname{dequant}\!\Bigl(\operatorname{dequant}\!\bigl(c_1^{\text{FP32}},\, c_2^{k\text{-bit}}\bigr),\, \mathbf{W}^{\text{4bit}}\Bigr) = \mathbf{W}^{\text{BF16}}
$$

实际配置中 $c_2$ 为 FP8（每 64 个权重 1 个），$c_1$ 为 FP32（每 256 个 $c_2$ 共享 1 个，即覆盖 $64 \times 256 = 16384$ 个权重）。

</div>

### 2. 创新一：4-bit NormalFloat（NF4）信息论最优分位量化

#### 为什么标准 4-bit 均匀量化会失效？

一个 4-bit 编码总共只能表示 $2^4 = 16$ 个离散值。标准 `absmax` 量化将 $[-1, 1]$ 等宽切分为 16 个桶：
- 预训练神经网络权重高度服从**零均值正态分布** $\mathcal{N}(0, \sigma^2)$，绝大多数权重密集挤在 $0$ 附近，尾部极稀疏；
- 等宽分桶导致大量细微差别的中心权重全部塌缩到同一个量化值，而两端高幅值桶几乎空置，白白浪费了宝贵的 4-bit 编码空间。

#### NF4 查表的精确构造（Slides 27 & 29）

NF4 基于**分位量化**（Quantile Quantization）思想设计：让 16 个量化码字按标准正态分布 $\mathcal{N}(0, 1)$ 的等概率分位数非均匀排布——**中心极密、两翼稀疏**，并刻意保留**精确的零点 `0.0`**（防止填充零值或稀疏权重产生漂移）。

讲义 Slide 37 给出了构造 NF4 16 个精确码字的 5 步流程：

1. **正半轴概率采样（Set I）**：在 $[0.56, 0.97]$ 区间生成 **8 个**等距累积概率值（对应正侧 8 个非零分位）：`[0.56, 0.62, 0.68, 0.73, 0.79, 0.85, 0.91, 0.97]`；
2. **负半轴概率采样（Set II）**：在 $[0.57, 0.97]$ 区间生成 **7 个**等距概率值（镜像至负侧）：`[0.97, 0.90, 0.83, 0.77, 0.70, 0.63, 0.57]`；
3. **计算标准正态分位点（$z$-score）**：对 Set I 求逆累积分布函数 $z = \Phi^{-1}(p)$，对 Set II 取负逆分位 $z = -\Phi^{-1}(p)$：
   - 负侧 7 值：`[-1.85, -1.29, -0.97, -0.73, -0.53, -0.34, -0.17]`；
   - 正侧 8 值：`[0.15, 0.30, 0.45, 0.62, 0.81, 1.04, 1.34, 1.85]`；
4. **拼接精确零点**：将负侧 7 值、精确零点 **`0`** 与正侧 8 值拼接为 16 项非对称序列（索引范围 `[-7, 8]`，共 $7 + 1 + 8 = 16$ 项）；
5. **绝对最大值归一化**：全部元素除以最大绝对值（精确值 $\Phi^{-1}(0.9677083) \approx 1.8481$），映射到 $[-1, 1]$，得到 NF4 最终 16 项标准查表：

```text
索引 [-7 .. 8]:
  -7       -6       -5       -4       -3       -2       -1        0
[-1.0000, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911,  0.0000,
   1        2        3        4        5        6        7        8
  0.0796,  0.1609,  0.2461,  0.3379,  0.4407,  0.5626,  0.7230,  1.0000]
```

{% details 展开推导：为何分位量化是正态分布权重的信息论最优表示？（含精确非对称分位公式） %}

#### 1. 最大化量化码字香农熵

设连续权重随机变量 $W \sim \mathcal{N}(0, \sigma^2)$ 经 4-bit 量化器映射到离散集合 $\{q_1, \dots, q_{16}\}$，落入第 $i$ 个量化区间的概率为 $p_i = \mathbb{P}(W \in I_i)$，满足 $\sum_{i=1}^{16} p_i = 1$。量化输出码字携带的信息熵为：

$$
H(Q) = -\sum_{i=1}^{16} p_i \log_2 p_i
$$

由 Gibbs 不等式（或拉格朗日乘子法求极值），当且仅当所有量化区间拥有**完全相等的概率质量** $p_1 = p_2 = \dots = p_{16} = \frac{1}{16}$ 时，$H(Q)$ 取得全局最大值 $\log_2 16 = 4\text{ bits}$。这意味着每一个 4-bit 码字都在被最大化地利用，不存在均匀量化中「两翼码字几乎从不触发」的比特浪费。

#### 2. Dettmers et al. (2023) 的精确非对称分位公式

若直接使用 16 个对称分位点，由于 $16$ 是偶数，$0$ 会落在第 8 和第 9 个桶的边界上而无法被精确表示。为保证 `0.0` 占据一个独立码字，QLoRA 论文将 $2^k = 16$ 个码字拆分为：
- **负半轴**：含 $2^{k-1} = 8$ 个端点（含 $0$），即 $7$ 个负值 $+ 1$ 个零点；
- **正半轴**：含 $2^{k-1} + 1 = 9$ 个端点（含 $0$），即 $8$ 个正值 $+ 1$ 个零点；
- 合并两半轴并去除重复的 $0$，总计 $7 + 1 + 8 = 16$ 个码字。

对每个分位区间的代表值，取左右两分位端点的中点（记边界偏移 $\delta = \frac{1}{2}\bigl(\frac{1}{32} + \frac{1}{30}\bigr) \approx 0.0322917$，对应尾部截断概率 $1 - \delta = 0.9677083$）：

$$
q_i = \frac{1}{2}\!\left(Q_X\!\left(\frac{i}{2^k + 1}\right) + Q_X\!\left(\frac{i+1}{2^k + 1}\right)\right)
$$

其中 $Q_X(\cdot) = \Phi^{-1}(\cdot)$ 为标准正态分位函数。按此精确构造并除以 $\Phi^{-1}(0.9677083)$，即可逐位复现上述 16 项 NF4 查表（例如正侧首项 $0.0796$ 间隔极密，尾项从 $0.7230$ 跃迁至 $1.0000$ 跨度最宽）。

{% enddetails %}

#### NF4 分块量化与反量化端到端数值演算（Slides 27, 28, 30）

实际执行中，NF4 采用**块大小 $B_1 = 64$** 的逐块绝对最大值缩放，防止单个离群大权重毁掉整张矩阵的精度。以下完整追踪讲义中的具体数值算例：

1. **分块与求缩放因子**：取包含 64 个权重的一块，测得块内最大绝对值 $\text{scale} = \max_j |x_j| = \mathbf{0.0071}$。
2. **归一化**：对目标权重 $x = \mathbf{0.0045}$ 执行归一化：
   $$
   \hat{x} = \frac{x}{\text{scale}} = \frac{0.0045}{0.0071} \approx \mathbf{0.6338} \quad (\text{讲义保留两位写为 } 0.63)
   $$
3. **查表最近邻映射**：比较 $\hat{x} = 0.6338$ 与相邻两个 NF4 码字的距离：
   - $|0.6338 - 0.5626| = 0.0712$（索引 `6`）
   - $|0.7230 - 0.6338| = 0.0892$（索引 `7`）
   因为 $0.0712 < 0.0892$，映射到最近码字 **`0.5626`**，存储的 4-bit 量化索引为 **`6`**。
4. **计算前反量化恢复**：取出索引 `6` 查表还原出 `0.5626`，再乘以该块的缩放因子 `0.0071`：
   $$
   \tilde{x} = 0.5626 \times 0.0071 = 0.00399446 \approx \mathbf{0.00399}
   $$
5. **量化舍入误差**：
   $$
   \epsilon = x - \tilde{x} = 0.0045 - 0.00399 \approx \mathbf{0.0005}
   $$

### 3. 创新二：双重量化（Double Quantization, DQ）

#### 动机与精确字节推导（Slides 31–32）

块大小 $B_1 = 64$ 虽能把离群权重的影响局限在 64 个元素以内，但每 64 个权重就必须配套存储一个 **FP32（32-bit）缩放因子**，其摊销开销不可忽视：

$$
\text{单级缩放因子开销} = \frac{32\text{ bits}}{64\text{ params}} = \mathbf{0.5\text{ bits/param}}
$$

这意味着「号称 4-bit」的权重实际占用了 **$4.5\text{ bits/param}$**（对 65B 模型，仅缩放因子就额外吃掉 $65\text{B} \times 0.5 / 8 \approx 4.06\text{ GB}$ 显存）。

**双重量化**（DQ）的思路极为干脆：**对第一级缩放因子本身再做一次分块量化**。具体而言：
- 每 $B_1 = 64$ 个模型权重做一次 NF4 量化，产生 1 个一级缩放因子；
- 每 $B_2 = 256$ 个一级缩放因子聚为一组，做一次 **FP8（8-bit）量化**得到 $c_2^{\text{FP8}}$，同时产生 1 个 **FP32（32-bit）二级缩放因子** $c_1^{\text{FP32}}$。

<div class="formula-card">
<div class="box-label">核心方程 · 双重量化后每参数精确显存开销（Slide 40）</div>

**按比特（bit）逐项拆解**：

$$
b_{\text{DQ}} = \underbrace{4}_{\text{NF4 权重}} + \underbrace{\frac{8}{64}}_{c_2^{\text{FP8}} = 0.125\text{ bit}} + \underbrace{\frac{32}{64 \times 256}}_{c_1^{\text{FP32}} \approx 0.00195\text{ bit}} = \mathbf{4.12695\text{ bits/param}}
$$

**按字节（byte）逐项拆解**（与 Slide 40 底部公式完全一致）：

$$
\text{Bytes/param} = 0.5 + \frac{1}{64} + \frac{4}{64 \times 256} = 0.5 + 0.015625 + 0.000244 \approx \mathbf{0.5159 \approx 0.52\text{ bytes/param}}
$$

- **净节省**：每参数削减 $4.5 - 4.127 = \mathbf{0.373\text{ bits/param}}$；对于 **LLaMA-65B**，仅此一项即净省显存 $65 \times 10^9 \times \frac{0.373}{8 \times 10^9} \approx \mathbf{3.03\text{ GB}}$，且几乎不损失任何模型精度。

</div>

#### 交互探索：分组大小与权重量化有效位宽权衡

下方模拟器展示了通用分组量化（单级 FP16 缩放因子 + 零点）下，**模型规模**、**权重位宽**与**分组大小**（Group Size）对有效位宽、显存节省与 H100 单流 Decode 吞吐极限的实时影响：

<div class="interactive-widget"><div data-widget="llmsys-quant-sim"></div></div>

**动手观察建议（操作上方模拟器）**：
- **实验 1（切身验证双重量化的系统动因）**：将模型参数量设为 `65B`（对应 QLoRA 主实验）、位宽设为 `4-bit`，把 `Group Size` 从 `256` 逐步下调至 `64` 再至 `32`。观察顶部徽章中的**有效位宽**如何从 `4.08 bits/param` 抬升至 `4.31 bits/param` 与 `4.62 bits/param`——分组越细、量化误差越低，但单级缩放常数的显存税急剧上升；QLoRA 的双重量化正是在保持 `G = 64` 高精度细粒度的同时，把有效位宽强行压回接近 `G = 256` 水平的 **`4.13 bits/param`**。
- **实验 2（对比 LLaMA-8B 与 65B 基座权重压降）**：将参数量调至 `8B`、`4-bit`、`G = 64`，量化权重仅占 **`4.3 GB`**（相比 FP16 的 `16.0 GB` 节省 `11.7 GB`），直接印证第一节表格中 QLoRA 将 LLaMA-8B 总工作显存从 `33 GB` 压低至 `9.2 GB` 的核心来源（基座权重一项就砍掉近 `12 GB`）；再切到 `65B`、`4-bit`、`G = 64`，量化权重骤降为 `35.0 GB`（省 `95.0 GB`），从而使 65B 首次能塞入单张 48 GB GPU。

### 4. 创新三：分页优化器（Paged Optimizers）与显存实测分解

即便把基座权重压到 4-bit，大模型训练仍频繁遭遇突发性 GPU OOM——典型诱因是某条极长序列的微批次（Mini-batch）在开启梯度检查点（Gradient Checkpointing）反向重计算时，前向激活与输入梯度瞬间产生尖峰（Memory Spikes）。

**分页优化器**（Paged Optimizers）利用 **NVIDIA Unified Memory**（统一内存）机制，自动完成 CPU RAM 与 GPU HBM 之间的页级（Page-to-page）透明迁移，原理完全类比操作系统在物理内存与磁盘之间执行的虚拟内存分页：

```text
正常前向 / 反向阶段（显存充裕）：
  GPU HBM：[ 4-bit NF4 基座权重 ] [ BF16 LoRA 权重/梯度 ] [ 优化器状态页 (驻留 GPU) ] [ 激活 ]

长序列反传触发显存尖峰（接近 OOM）：
  GPU HBM：[ 4-bit NF4 基座权重 ] [ BF16 LoRA 权重/梯度 ] [ 腾出空间容纳激活峰值! ]
                                                                │ 自动按页驱逐 (Evict)
                                                                ▼
  CPU RAM：                                               [ 暂存被换出的优化器状态页 ]

进入 optimizer.step() 更新阶段（激活已释放）：
  CPU RAM ──(自动按需换入 Page-in)──▶ GPU HBM 完成 LoRA 参数更新，全程零 OOM 崩溃
```

#### 表 3：QLoRA 微调 LLaMA 7B–65B 的逐项显存分解（Figure 6, Slide 44）

下表完整还原 Dettmers et al. (2023) Figure 6 在 `batch_size = 1`、`seq_len = 512`（仅统计基座与适配器，不含 Attention 激活）下的实测显存账本（单位：MB）：

| LLaMA 模型规模 | 总显存占用 | 4-bit 基座模型（Model） | 适配器权重（Adapters） | 权重梯度（Weight grad） | 优化器状态（Optimizer） | 输入梯度（Input grad） | 硬件门槛与 Paged Optimizer 作用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **7B** | **6.9 GB** | 5046 MB | 288 MB | 288 MB | **1152 MB** | 极小 | 8–12 GB 消费卡可跑 |
| **13B** | **11.3 GB** | 8476 MB | 450 MB | 450 MB | **1800 MB** | 极小 | 12–16 GB 显卡可跑 |
| **33B** | **24.7 GB** | 19302 MB | 877.5 MB | 877.5 MB | **3510 MB** | 极小 | 恰超 24 GB 消费卡 0.7 GB，靠分页优化器稳跑单张 **24 GB 消费级 GPU** |
| **65B** | **45.0 GB** | 37074 MB | 1440 MB | 1440 MB | **5760 MB** | 极小 | 恰逼近 48 GB 上限，靠分页优化器稳跑单张 **48 GB GPU** |

注意观察两个细节：第一，所有规模下 Adapters 与 Weight grad 严格相等，而 Optimizer 状态恰好是 Adapters 的 **$4\times$**（BF16 适配器占 2 字节，FP32 Adam 两份矩估计占 $2 \times 4 = 8$ 字节，比例正好 $8/2 = 4$）；第二，**33B 恰好 24.7 GB、65B 恰好 45.0 GB**，若没有 Paged Optimizers 把 3.5 GB / 5.76 GB 的优化器页临时卸到 CPU 内存来吸收长序列激活尖峰，这两档模型都将直接 OOM。

### 5. QLoRA 核心消融与无损精度实证（Slides 45–46）

#### 发现一：默认 Attention-only LoRA 超参无法追平 16-bit

在 Alpaca 指令微调的 RougeL 消融实验（Slide 45 左图）中，仅在 Attention 层挂载 LoRA 的 `QLoRA-Attention`（约 63.4）与仅在 FFN 层挂载的 `QLoRA-FFN`（约 63.95）均明显落后于 16-bit 全量微调基线 `Alpaca (ours)`（约 64.3）；**只有将 LoRA 注入所有 Transformer 线性层（`QLoRA-All`，约 64.5），4-bit QLoRA 才能完全追平并微超 16-bit 全量微调**（同时显著高于原始 `Stanford-Alpaca` 的 59.7–61.2）。

#### 发现二：NF4 + DQ 全面碾压 Int4 与 FP4（Table 2, Slide 45）

在覆盖 125M 至 13B 参数的 OPT、BLOOM、LLaMA、Pythia 系列模型上，评测 Pile Common Crawl 平均困惑度（Mean PPL，越低越好）：

| 4-bit 数据类型 | Pile Common Crawl 平均困惑度（Mean PPL ↓） | 精度差距解读 |
| :--- | :---: | :--- |
| **Int4**（均匀整数） | 34.34 | 中心高密度区分辨率严重不足，精度最差 |
| **Float4（E2M1）** | 31.07 | 引入浮点指数后动态范围改善，但非正态最优 |
| **Float4（E3M0）** | 29.48 | 更多指数位贴合长尾，仍逊于分位分布 |
| **NFloat4 + DQ（NF4 + 双重量化）** | **27.41** | **信息论最优正态分位表，显著领先所有 4-bit 格式** |

同时在 4-bit LLaMA 零样本平均准确率 vs 总模型比特数曲线（Slide 45 中图）上，`NFloat + DQ` 曲线全程位于 `NFloat` 左侧（更省比特）且整体高出 `Float` 约 **1–1.5 个百分点**。

#### 发现三：LLaMA 7B–65B 5-shot MMLU 全面追平 16-bit（Table 4, Slide 46）

下表完整呈现 LLaMA 7B / 13B / 33B / 65B 在 Alpaca 与 FLAN v2 上微调后的 **5-shot MMLU 测试准确率**：

| 数据类型 | 7B Alpaca | 7B FLAN v2 | 13B Alpaca | 13B FLAN v2 | 33B Alpaca | 33B FLAN v2 | 65B Alpaca | 65B FLAN v2 | **全局均值（Mean）** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BFloat16**（16-bit 基线） | 38.4 | **45.6** | 47.2 | 50.6 | **57.7** | **60.5** | **61.8** | 62.5 | **53.0** |
| **Float4**（FP4） | 37.2 | 44.0 | 47.3 | 50.0 | 55.9 | 58.5 | 61.3 | 63.3 | 52.2 |
| **NFloat4 + DQ（QLoRA）** | **39.0** | 44.5 | **47.5** | **50.7** | 57.3 | 59.2 | **61.8** | **63.9** | **53.1** |

结论清晰明确：`Float4` 稳定落后 `BFloat16` 约 **0.8–1.0 个百分点**，而 **`NFloat4 + DQ` 以 53.1 的平均分彻底抹平了 4-bit 量化带来的精度折损，全面追平 16-bit 全量与 16-bit LoRA 微调**。

---

## 五、工程源码精读：LoRA 底层实现与 QLoRA 配置

### 1. PyTorch `LoRALayer` 与 `Linear` 逐行拆解（Slides 49–51）

下面完整还原讲义展示的经典 PyTorch LoRA 实现（源自 Microsoft `loralib`），包含基类定义、稠密线性层封装、训练/推理切换时的权重自动合并与卸载状态机，以及双分支前向传播：

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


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


class Linear(nn.Linear, LoRALayer):
    # LoRA implemented in a dense layer
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.,
        fan_in_fan_out: bool = False,  # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        merge_weights: bool = True,
        **kwargs
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoRALayer.__init__(
            self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            merge_weights=merge_weights
        )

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

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, 'lora_A'):
            # initialize A the same way as the default for nn.Linear and B to zero
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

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
            result += (
                self.lora_dropout(x)
                @ self.lora_A.transpose(0, 1)
                @ self.lora_B.transpose(0, 1)
            ) * self.scaling
            return result
        else:
            return F.linear(x, T(self.weight), bias=self.bias)
```

> 注：`reset_parameters` 方法在原幻灯片中以 `self.reset_parameters()` 隐式调用，此处补全其标准 `loralib` 实现，避免读者误以为 `lora_A` 与 `lora_B` 停留在 `new_zeros` 的双零初始化状态。

#### 四大关键工程细节解析

1. **权重转置兼容（`fan_in_fan_out` 与 `T(w)`）**：PyTorch 原生 `nn.Linear` 按 `(out_features, in_features)` 存储权重，但 HuggingFace GPT-2 的 `Conv1D` 层按 `(in_features, out_features)` 存储。`T(w)` 保证无论替换哪种底座线性层，`lora_B @ lora_A` 都能以正确维度合并进 `self.weight.data`。
2. **缩放因子 `self.scaling = self.lora_alpha / self.r`**：将更新量按 $\alpha / r$ 缩放，相当于解耦了秩 $r$ 与有效步长——当调大 $r$ 时无需大幅重调学习率 $\eta$，直接固定 $\alpha$ 即可保持初始更新幅度稳定。
3. **幂等合并/卸载状态机（`train(mode)`）**：
   - 调用 `model.eval()`（即 `train(False)`）时，若 `merge_weights=True` 且尚未合并（`not self.merged`），原地把 `T(lora_B @ lora_A) * scaling` 加到 `self.weight.data` 并标记 `merged = True`，此后 `forward()` 直接走单分支 `F.linear`，实现**零额外推理开销**；
   - 重新调用 `model.train()`（`train(True)`）继续训练时，检测 `self.merged == True` 后反向减去增量并重置 `merged = False`，避免重复 `eval() → train() → eval()` 循环将 LoRA 权重加进底座两次！
4. **前向矩阵乘法结合律优化（`forward`）**：代码严格写作 `(x @ A.T) @ B.T`（从左到右结合），先将输入 $x \in \mathbb{R}^{B \times d_{\text{in}}}$ 压成极窄的中间表示 $\mathbb{R}^{B \times r}$，再升维至 $\mathbb{R}^{B \times d_{\text{out}}}$，复杂度仅 $O\bigl(B r (d_{\text{in}} + d_{\text{out}})\bigr)$；若错误地先算 `B @ A` 形成稠密矩阵 $d_{\text{out}} \times d_{\text{in}}$ 再与 $x$ 相乘，复杂度会瞬间退化为 $O\bigl(r d_{\text{in}} d_{\text{out}} + B d_{\text{in}} d_{\text{out}}\bigr)$，彻底丧失低秩计算优势。

### 2. QLoRA 实战加载与 BitsAndBytes CUDA 封装（Slide 52）

在实际工程中，QLoRA 无需手写底层 NF4 查表与双重量化 CUDA 核函数——只需借助 **BitsAndBytes** 提供的 `BitsAndBytesConfig` 将底座模型以 4-bit NF4 + 双重量化格式加载，再在其上挂载标准 LoRA 适配器（如 HuggingFace `peft` 库）即可训练：

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-70b",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=args.bits == 4,
        load_in_8bit=args.bits == 8,
        llm_int8_threshold=6.0,
        llm_int8_has_fp16_weight=False,
        bnb_4bit_compute_dtype=compute_dtype,        # 推荐 torch.bfloat16
        bnb_4bit_use_double_quant=args.double_quant, # 启用双重量化 (True)
        bnb_4bit_quant_type=args.quant_type,         # 推荐 "nf4"
    ),
)
```

- **官方推理演示 Notebook**：`https://github.com/artidoro/qlora/blob/main/examples/guanaco_7B_demo_colab.ipynb`

关键配置项逐一说明：

| 参数 | 典型取值 | 底层系统语义 |
| :--- | :---: | :--- |
| `load_in_4bit` / `load_in_8bit` | `True` / `False` | 选择 4-bit QLoRA 路径还是 8-bit LLM.int8() 路径 |
| `llm_int8_threshold` | `6.0` | 仅 8-bit 模式生效：离群特征幅值超过 $6.0$ 的通道拆出至 FP16 计算（见 [L16](../lec16-quantization1/)） |
| `llm_int8_has_fp16_weight` | `False` | 8-bit 模式下不在显存额外常驻 FP16 权重副本，专用于纯推理或低显存微调 |
| `bnb_4bit_compute_dtype` | `torch.bfloat16` | 指定双重反量化后的前/反向计算精度；A100/H100 优先 BF16，T4/V100 选 FP16 |
| `bnb_4bit_use_double_quant` | `True` | 开启对 64-块缩放因子的 FP8 二次量化，每参数再省 $0.373\text{ bits}$ |
| `bnb_4bit_quant_type` | `"nf4"` | 使用 4-bit NormalFloat 分位查表（优于 `"fp4"`） |

<div class="intuition-box">
<div class="box-label">生产部署避坑 · QLoRA 权重合并切勿直接写回 4-bit 张量</div>

与 16-bit LoRA 不同，QLoRA 的底座权重 $W_0$ 以 4-bit NF4 压缩存储。如果训练结束后直接在量化状态下调用合并（或把合并后的高精度权重再重新量化回 4-bit），会产生额外的双重舍入误差导致精度下滑。正确导出流程是：**以 FP16/BF16 重新加载原始未量化基座权重 $\to$ 合并高精度 LoRA 增量 $W' = W_0^{\text{BF16}} + \frac{\alpha}{r} B A$ $\to$ 若仍需低比特部署，再对合并后的 $W'$ 单独执行一次 GPTQ/AWQ 或 NF4 量化**。

</div>

---

## 六、全讲核心总结、下节预习与工程自测

<div class="takeaway">

**Lecture 18 · LoRA / CIAT 与 QLoRA 工程速查卡**

1. **微调显存墙突破路径**：对 LLaMA-8B 而言，全量半精度微调需 **$\sim 80\text{ GB}$**；**LoRA** 仅更新低秩旁路（权重/梯度/优化器合计摊销 $\sim 1.6\text{ bits/param}$），将显存压至 **$\sim 33\text{ GB}$**（单张 A100）；**QLoRA** 进一步将冻结基座压至 4-bit，把工作显存压至 **$\sim 9.2\text{ GB}$**。
2. **LoRA / CIAT 四大特征**：参数高效且具有**强可扩展性**（适用于 GPT-3 175B 级巨型模型，避免 Prefix 类方法随参数增长的非单调退化）、**低数据高效性**（小样本场景抗过拟合表现突出）、**推理零额外延迟**（$W' = W_0 + AB$）与**多任务毫秒级热切换**（$W'' = W' - AB + A''B''$）。
3. **QLoRA 三驾马车**：**NF4**（基于 $\mathcal{N}(0, 1)$ 分位点的信息论最优 4-bit 编码，保留精确零点）+ **双重量化 DQ**（$B_1=64$ 配合 $B_2=256$ FP8 二次量化，将存储压至 $4.127\text{ bits/param} \approx 0.52\text{ B/param}$）+ **Paged Optimizers**（借助 NVIDIA Unified Memory 吸收长序列激活峰值 OOM），首次实现 **33B 模型在单张消费级 GPU 微调**与 **65B 模型在单张 48 GB GPU 上无损追平 16-bit 性能**（5-shot MMLU 53.1 vs 53.0）。
4. **实战关键超参法则**：标准 16-bit LoRA 在注意力层取 $r = 8$ 往往已逼近饱和；但在 **4-bit QLoRA** 或 **中小模型复杂推理任务**（如 GSM8K）中，必须将 LoRA 挂载到**全部线性层**（含 FFN）方能追平 16-bit 全量微调。

</div>

### 下节预习文献（对应 [Lecture 19 · 现代硬件注意力优化（FlashAttention 1–4）](../lec19-flashattention/)）

1. Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022.
2. Tri Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. ICLR 2024.
3. Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*. NeurIPS 2024.

---

### 工程自测题（Quiz）

{% details 自测题 1：在 LoRA 微调中，冻结的预训练矩阵 $W_0$ 占了 99% 以上的参数，为什么反向传播依然必须读取 $W_0$ 并执行大矩阵乘？单层反向传播实际节省了多少比例的 FLOPs？ %}

因为 Transformer 是深度堆叠网络，第 $\ell$ 层的输出是第 $\ell+1$ 层的输入。为了计算更浅层（第 $1, \dots, \ell-1$ 层）中 LoRA 适配器 $A^{(k)}, B^{(k)}$ 的梯度，第 $\ell$ 层必须把上游梯度 $G_{\text{out}}^{(\ell)}$ 通过链式法则完整回传至其输入端：

$$
G_{\text{in}}^{(\ell)} = G_{\text{out}}^{(\ell)} W_0^{(\ell)} + \bigl(G_{\text{out}}^{(\ell)} A^{(\ell)}\bigr) B^{(\ell)}
$$

其中主干项 $G_{\text{out}}^{(\ell)} W_0^{(\ell)}$（计算量 $2Bd^2$）不可省略。真正被省去的是对冻结权重本身求梯度的矩阵乘 $\nabla_{W_0} = (G_{\text{out}}^{(\ell)})^T X^{(\ell)}$（计算量同样为 $2Bd^2$）。

因此，对单个线性层而言：
- **仅看反向传播**：计算量从 $4Bd^2$（激活梯度 + 权重梯度）降至约 $2Bd^2$（仅激活梯度 + 极小的适配器梯度 $8Bdr$），节省约 **$50\%$**；
- **看前向 + 反向总计**：计算量从 $6Bd^2$ 降至约 $4Bd^2$，节省约 **$33\%$**（理论计算加速上限约 **$1.5\times$**）。

{% enddetails %}

{% details 自测题 2：在 QLoRA 双重量化中，若将第一级量化块大小从 $B_1 = 64$ 缩小至 $B_1 = 32$ 以进一步提升极端离群权重的精度，二级量化仍保持 FP8 且 $B_2 = 256$、二级缩放因子为 FP32，请计算新方案下每参数的精确比特数与字节数，并估算 70B 模型的基座权重显存变化。 %}

逐项计算新方案每参数的存储位宽：
1. **NF4 权重本体**：$4\text{ bits}$；
2. **一级缩放因子 $c_2^{\text{FP8}}$**（每 32 个参数 1 个 FP8）：$\dfrac{8}{32} = 0.25\text{ bits}$；
3. **二级缩放因子 $c_1^{\text{FP32}}$**（每 $32 \times 256 = 8192$ 个参数 1 个 FP32）：$\dfrac{32}{32 \times 256} = \dfrac{1}{256} \approx 0.00391\text{ bits}$。

三项相加得每参数精确位宽与字节数：
$$
b_{\text{new}} = 4 + 0.25 + 0.00391 = \mathbf{4.2539\text{ bits/param}} \approx \mathbf{0.5317\text{ bytes/param}}
$$

对比原默认配置（$B_1 = 64$ 时为 $4.1270\text{ bits/param}$）：
- 每参数额外增加 $0.127\text{ bits}$；
- 对 **70B 模型**，基座权重显存由 $70 \times 4.127 / 8 \approx \mathbf{36.11\text{ GB}}$ 上升至 $70 \times 4.2539 / 8 \approx \mathbf{37.22\text{ GB}}$，仅增加约 **$1.11\text{ GB}$**（而若不使用双重量化，$B_1 = 32$ 的 FP32 缩放因子将高达 $32/32 = 1.0\text{ bit/param}$，总位宽飙升至 $5.0\text{ bits/param}$，显存暴涨至 $43.75\text{ GB}$）。

{% enddetails %}

{% details 自测题 3：在 PyTorch `LoRALayer` 实现中，如果误将 `lora_A` 和 `lora_B` 都初始化为全零张量，会发生什么现象？如果把 `lora_A` 改为全零、`lora_B` 改为随机高斯初始化，能否正常训练？ %}

1. **双零初始化（$A_0 = 0, B_0 = 0$）**：训练彻底失效。由反向梯度公式（采用代码约定 $h = W_0 x + s B A x$）：
   $$
   \frac{\partial L}{\partial B} = s\, g_{\text{out}} (A x)^T, \qquad \frac{\partial L}{\partial A} = s\, (B^T g_{\text{out}}) x^T
   $$
   当 $A_0 = 0$ 且 $B_0 = 0$ 时，第一步反向传播算得 $\frac{\partial L}{\partial B} = 0$ 且 $\frac{\partial L}{\partial A} = 0$，两个矩阵的梯度恒为零，权重永远停留在原点无法更新。

2. **`lora_A = 0` 且 `lora_B ~ Normal`**：**在理论数学上可以打破对称并启动训练**——第一步虽然 $A_0 x = 0 \Rightarrow \frac{\partial L}{\partial B} = 0$（$B$ 第一步不动），但 $B_0 \ne 0 \Rightarrow \frac{\partial L}{\partial A} = s (B_0^T g_{\text{out}}) x^T \ne 0$，于是 $A_1$ 在第一步即变为非零，从第二步开始 $A_1 x \ne 0$，随后 $B$ 也开始正常接收非零梯度。且起步同样满足 $B_0 A_0 = 0$。
   - **工程实践偏好**：`loralib` 惯例选择 `A ~ Kaiming`、`B = 0`（而非反过来），因为在标准列/行特征尺度下，先让随机投影矩阵 $A$ 在第一步就能把输入特征 $x$ 投射到 $r$ 维子空间，使升维矩阵 $B$ 直接获得与输入方向对齐的首步梯度，通常具有更稳定的早期收敛特性（且在多秩初始化分析如 LoRA+ 中，两侧学习率与初始化的非对称性对收敛速度有直接影响）。

{% enddetails %}

{% details 自测题 4：为什么在 QLoRA 4-bit 微调实验中，只给 Attention 的 $(W_q, W_v)$ 挂 LoRA（即便把秩 $r$ 调大到 64）仍然打不过 16-bit 全量微调，而改为在所有线性层（含 FFN）挂较小秩的 LoRA 却能立刻追平？ %}

有两个叠加的底层原因：

1. **量化误差补偿覆盖面**：4-bit NF4 量化不仅作用于 Attention 权重，同样作用于占据 Transformer 约 **2/3 参数量**的 FFN 线性层（`gate_proj`、`up_proj`、`down_proj`）。QLoRA 本质上带有量化感知适应（QAT-like）作用——可训练的低秩分支不仅学习下游任务增量，还在反向传播中顺带**吸收并补偿底座 4-bit 量化引入的逐层数值偏移**。如果 FFN 层完全不挂载 LoRA，占全模型主体的 FFN 量化残差将无处补偿，只能强行压给 Attention 层，导致精度明显下滑。
2. **矩阵覆盖度优先于单矩阵高秩**：正如同第三节秩与目标权重消融在 WikiSQL 上验证的规律（$W_q, W_v$ 在 $r=4$ 得分 73.7 远超仅 $W_q$ 在 $r=64$ 的 70.0），下游任务的梯度主方向分布在 Transformer 各个功能子模块中；将有限的可训练参数预算分散到**所有线性投影层**，远比把高秩堆砌在少数注意力矩阵上更符合权重更新的真实低秩结构。

{% enddetails %}
