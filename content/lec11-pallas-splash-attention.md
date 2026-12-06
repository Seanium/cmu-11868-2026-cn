本讲为卡内基梅隆大学（CMU）11-868 Fall 2026 特邀讲座，由 Google CoreML Frameworks 团队的 Srinath Mandalapu 主讲，聚焦于 Google TPU 平台上的自定义核函数编程框架 **Pallas** 以及面向长上下文与稀疏注意力的生产级核函数 **Splash Attention**。内容从突破 XLA 自动算子融合的内存墙瓶颈出发，系统讲授 TPU 内存层级（HBM / VMEM / SMEM / Semaphore）、`BlockSpec` 分块映射、隐式与显式异步 DMA 流水线、多维网格矩阵乘法、Roofline 模型与 MLIR/LLO 编译链路；随后结合开源核函数库 **Tokamax** 与底层指令剖析工具 **Pacchetto**，逐步演进实现并调优单头与多头 **Flash Attention**（涵盖延迟归一化、微观分块消除寄存器溢出及最大 Logit 估计 MLE），最终深入剖析 **Splash Attention** 的稀疏掩码压缩表示（`MaskInfo`）、联合掩码（因果掩码、局部滑动窗口与 Segment ID）、`pallas_call` 网格编排及 DeepSeek-V3 生产配置。

## 课程封面与自定义核函数动机（Slides 001–011）

### Slide 001 · 课程封面：Pallas 核函数与 Splash Attention

![Slide 001：Pallas Kernels 与 Splash Attention 课程封面](/assets/slides/lec11-pallas-splash-attention/slide-001.jpg)

- **讲义主题**：Pallas Kernels —— Splash Attention（Pallas 自定义核函数与 Splash 注意力机制）
- **主讲人**：Srinath Mandalapu
- **所属团队**：CoreML Frameworks - Google（Google 核心机器学习框架团队）

### Slide 002 · 课程议程（Agenda）

![Slide 002：课程四大模块议程总览](/assets/slides/lec11-pallas-splash-attention/slide-002.jpg)

- **自定义核函数的动机**（Motivation for Custom Kernels）
  - HBM 带宽瓶颈与内存墙（HBM Bottleneck & Memory Wall）
- **Pallas 基础原理**（Pallas Fundamentals）
  - 内存层级结构：HBM、VMEM 与 SMEM（Memory Hierarchy: HBM, VMEM, SMEM）
  - `BlockSpec` 数据分块划分与异步流水线（BlockSpec Partitioning, Asynchronous Pipelining）
- **Flash Attention 架构**（Flash Attention Architecture）
  - 基于 $Q$、$K$、$V$ 的分块执行与在线 Softmax（Tiled execution over Q, K, and V, Online Softmax）
  - 融合关键算子与延迟归一化（Fused Key Ops & Delayed Normalization）
- **Splash Attention 与稀疏性**（Splash Attention & Sparsity）
  - 稀疏执行映射表 `MaskInfo`（Sparse Execution Map）
  - 联合掩码：因果掩码、局部掩码与分段标识（Joint Masking: Causal, Local, & Segment IDs）
  - 性能调优与分块尺寸选择（Performance Tuning: Tile Sizes）

### Slide 003 · 章节导引：自定义核函数的动机

![Slide 003：Motivation 章节封面](/assets/slides/lec11-pallas-splash-attention/slide-003.jpg)

本节开启全讲第一部分——**动机**（Motivation），通过剖析标准注意力机制在 XLA 自动算子融合下的硬件瓶颈，阐明为何必须借助 Pallas 编写自定义核函数。

### Slide 004 · 超越 XLA 算子融合（Moving Beyond XLA Fusions）

![Slide 004：超越 XLA 算子融合的四大工程动因](/assets/slides/lec11-pallas-splash-attention/slide-004.jpg)

- **HBM 带宽瓶颈**（The HBM Bottleneck）：尽管 XLA 能够成功融合基础算子，但标准的 Attention 融合方案往往仍需将庞大的 Logit 矩阵写回高带宽内存（High Bandwidth Memory，HBM）以执行 Softmax 规约，导致计算访存比（Compute-to-Memory Efficiency）偏低。
- **向量单元的局限性**（Vector Unit Limitations）：标准 JIT 编译生成的融合核函数在向量处理单元（Vector Processing Unit，VPU）执行复杂的指数与求和操作时，往往会使矩阵执行单元（Matrix Execution Unit，MXU）陷入空闲，最终仅能发挥极低比例的峰值算力（Peak FLOPs）。
- **VMEM 驻留与循环控制**（VMEM Residency & Loop Control）：Pallas 赋予开发者对迭代空间以及 HBM 与 VMEM 之间数据搬运的直接控制权。这使得实现「在线 Softmax」（Online Softmax）算法成为可能——数据始终驻留在片上本地内存中，从而绕过限制标准 XLA 融合的 HBM「内存墙」（Memory Wall）。
- **基于 LLO 的时序控制**（Temporal Control via LLO）：由开发者负责管理**时间流**（Temporal Flow，即调度计算**何时**发生），而由编译器后端处理**空间布局**（Spatial Layout，即 $T(8, 128)$ 分块排布）。通过绕过 HLO，沿 `Pallas Custom Call → MLIR → LLO` 路径直接降级（原页文字中 Pallas 误拼为 Palls），Pallas 可防止编译器重排人工优化策略或「撤销」核函数的精细编排。

### Slide 005 · 回顾：标准注意力机制（Recap: Simple Attention Mechanism）

![Slide 005：标准缩放点积注意力与因果掩码示例](/assets/slides/lec11-pallas-splash-attention/slide-005.jpg)

- **核心机制**（Core Mechanism）：注意力机制通过对输入各部分赋予权重并计算加权和，使模型能够聚焦于相关信息：
  $$O = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V$$
  - $Q$ = 查询（Query），$K$ = 键（Key），$V$ = 值（Value）
  - $d_k$ = 键的维度（Key dimension），$O$ = 输出（Output）
- **因果掩码**（Causal Masking）：在解码器（Decoder）中，需在执行 Softmax 之前对 $QK^{\top}$ 施加因果掩码，以阻止当前词元关注未来词元：
  - 若 $\text{mask}[i, j] = 0$，则令 $(QK^{\top})[i, j] = -\infty$
  - 其中 $i$ 表示查询位置（query position），$j$ 表示键位置（key position）。
- **正则化**（Regularization）：在乘以 $V$ 之前，对 Softmax 输出施加丢弃率（Dropout）$p$ 进行正则化：
  $$O = \operatorname{dropout}\!\left(\operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right),\, p\right) V$$

**右侧图示解析**（8 个词元的简单示例，Simple Example: 8 tokens）：
- 顶部示意矩阵乘法流程：$\operatorname{softmax}(QK^{\top} / \sqrt{d_k}) \cdot V = Z$。
- 中上部展示 $8 \times 8$ 下三角布尔因果注意力掩码矩阵（主对角线及以下为 `1`，上三角为 `0`）。
- 中下部展示 $Q$ 与 $K^{\top}$ 相乘得到 $8 \times 8$ 原始分数矩阵，随后通过 `jnp.where(mask, 0, -jnp.inf)`（加法形式叠加下三角 `0`、上三角 `-inf` 的偏置矩阵）屏蔽未来位置。
- 底部标注 **Apply softmax**：对每行施加 Softmax 后，上三角全部归零，下三角各行概率之和为 $1$，最后与右侧 $V$ 矩阵相乘得到输出。

### Slide 006 · 基础注意力机制的 JAX 实现与 XLA Trace（Basic Attention）

![Slide 006：基础 Attention 的 JAX 代码实现与 XProf 耗时 Trace](/assets/slides/lec11-pallas-splash-attention/slide-006.jpg)

本页左侧与右上展示了一段单头简化版注意力的 JAX 实现代码，底部为其在 TPU 上的 XProf 时间线追踪（Trace）：

**输入构造与 JIT 调用（左侧代码）**：

```python
# Create inputs
key = jax.random.PRNGKey(0)
kq, kk, kv = jax.random.split(key, 3)

s, d = 1024, 512
q = jax.random.normal(kq, (s, d), dtype=jnp.float32)
k = jax.random.normal(kk, (s, d), dtype=jnp.float32)
v = jax.random.normal(kv, (s, d), dtype=jnp.float32)

# Boolean mask
mask = jnp.tril(jnp.ones((s, s), dtype=jnp.bool_))

# JIT and execute
apply_attn = jax.jit(attention)
output = apply_attn(mask, q, k, v)
```

**简化版注意力函数（右侧代码）**：

```python
import jax
import jax.numpy as jnp

# Simplified Attention
def attention(mask, q, k, v, mask_val=-1e38):

    # Q @ K^T
    with jax.named_scope("attention_logits"):
        logits = jnp.einsum("sd,td->st", q, k)
        logits = jnp.where(mask, logits, mask_val)

    # Softmax
    with jax.named_scope("attention_softmax"):
        m = jnp.max(logits, axis=-1, keepdims=True)
        s = jnp.exp(logits - m)
        l = jnp.sum(s, axis=-1, keepdims=True)
        probs = s / l

    # S @ V
    with jax.named_scope("attention_output"):
        out = jnp.einsum("st,td->sd", probs, v)

    return out
```

**底部 XProf Trace 图解**（`/device:TPU:0`）：
- 整个 `jit(attention)` 执行总耗时为 **$7.411\,\mu\text{s}$**（不含前导 `copy` 掩码拷贝）。
- XLA 编译器将整个计算图拆分为三个核心融合阶段依次执行：`fusion.5`（对应 `attention_logits` 中的 `sd,td->st` `dot_general` 及求最大值）、`fusion.2`（对应 `attention_softmax` 中的 `reduce_sum`）、以及中间穿插 `copy-done.1` 后的 `fusion`（对应 `attention_output` 中的 `st,td->sd` `dot_general`）。

### Slide 007 · XLA 注意力算子融合汇总（Summary of XLA Fusions for Attention）

![Slide 007：XLA 编译器对 Attention 生成的三大融合核汇总表](/assets/slides/lec11-pallas-splash-attention/slide-007.jpg)

| 融合阶段名称 | 功能描述与关键步骤 | 主要输入与输出 |
| :--- | :--- | :--- |
| **Logit 与最大值融合**（Logit & Max Fusion，`%fused_computation.7`） | **Logit 生成与行最大值**：执行第一次矩阵收缩（$Q \times K^{\top}$），施加注意力掩码，并立即计算逐行最大值以保障数值稳定性。 | **输入**：$Q\,(1024 \times 512)$、$K\,(1024 \times 512)$、Mask $(1024 \times 1024)$<br>**输出**：Max Logits $(1024)$、Masked Logits $(1024 \times 1024)$ |
| **Softmax 分母融合**（Softmax Denominator，`%fused_computation.3`） | **指数与规约**：从 Logits 中减去行最大值，计算硬件原生的以 2 为底指数（$e^{x - \max}$），并通过求和规约生成 Softmax 分母。 | **输入**：Masked Logits $(1024 \times 1024)$、Max Logits $(1024)$<br>**输出**：指数和 Sum of Exponentials $(1024)$ |
| **注意力输出融合**（Attention Output，`%fused_computation`） | **重计算与投影**：重新计算 $e^{(x - \max)}$ 并除以指数和以生成概率矩阵，随后将结果直接送入 MXU 执行最终的 $PV$ 矩阵收缩。 | **输入**：值矩阵 $V\,(1024 \times 512)$、Masked Logits $(1024 \times 1024)$、Max Logits $(1024)$、Sum of Exponentials $(1024)$<br>**输出**：上下文向量 Context Vector $(1024 \times 512)$ |

### Slide 008 · TPU Ironwood 简单注意力融合性能汇总

![Slide 008：TPU Ironwood 上三大 XLA 融合阶段的性能指标对比表](/assets/slides/lec11-pallas-splash-attention/slide-008.jpg)

**TPU Ironwood 单 TensorCore 硬件峰值规格**：
- **峰值算力**（Peak FLOP Rate per TensorCore）：$1028.75\text{ TFLOP/s}$
- **峰值 HBM 带宽**（Peak HBM Bandwidth per TensorCore）：$3433\text{ GiB/s}$
- **峰值 VMEM 读带宽**（Peak VMEM Read Bandwidth per TensorCore）：$27180\text{ GiB/s}$
- **峰值 VMEM 写带宽**（Peak VMEM Write Bandwidth per TensorCore）：$19932\text{ GiB/s}$

| 性能指标 | Fusion 1：Logit 与最大值 | Fusion 2：Softmax 分母 | Fusion 3：注意力输出 |
| :--- | :--- | :--- | :--- |
| **核心任务** | $Q \times K^{\top}$、Mask、Row-Max<br>$Q(1024,512)$、$K(1024,512)$<br>$\text{FLOPs} = 2 \times 1024 \times 512 \times 1024$ | $e^{x-\max}$ 与逐行求和（Row-Sum） | $P \times V$ 投影<br>$P(1024,1024)$、$V(1024,512)$ |
| **关键输入** | $Q$、$K$、Mask | Masked Logits、Max Logits | $V$、Masked Logits、Max、Sum |
| **关键输出** | Max Logits、Masked Logits | Sum of Exponentials | Context Vector |
| **平均执行耗时** | $3.04\,\mu\text{s}$ | $636.25\text{ ns}$ | $2.92\,\mu\text{s}$ |
| **FLOPs 利用率** | $34.45\%$（基于 $1028.75$） | $0.32\%$ | $35.82\%$ |
| **实测算力（单核）** | $354.36\text{ TFLOP/s}$ | $3.29\text{ TFLOP/s}$ | $368.49\text{ TFLOP/s}$ |
| **HBM 带宽利用率** | $18.74\%$（基于 $3433\text{ GiB/s}$） | $0.00\%$（纯片上执行） | $19.49\%$ |
| **片上读带宽利用率** | $3.55\%$（基于 $27180\text{ GiB/s}$） | $22.61\%$ | $7.39\%$ |

**核心性能洞察**：
- **计算吞吐与 MXU 效率**：Fusion 1 与 Fusion 3 充分利用矩阵执行单元（MXU），实现了超过 $350\text{ TFLOP/s}$（约 $35\%$ 峰值算力），在约 $3\,\mu\text{s}$ 内完成 $2mkn$（$2 \times 1024 \times 512 \times 1024$）次浮点运算，同时近乎「零额外开销」地顺带完成了掩码与偏置处理。
- **SRAM 驻留与 HBM 绕过**：在序列长度仅为 $1024$ 的小尺寸场景下，XLA 将 $1024 \times 1024$ 的 Logit 矩阵直接驻留在 VMEM 中，使 Fusion 2 达到 $0.00\%$ 的 HBM 带宽占用，成功绕过 $3433\text{ GiB/s}$ 的 HBM 瓶颈并实现了高速本地规约。
- **向量单元瓶颈与 VMEM 压力**：切换至 VPU 执行 Softmax 时，FLOPs 利用率骤降至 $0.32\%$，而片上读带宽利用率飙升至 $22.61\%$——VPU 正以 $6.60\text{ TB/s}$ 的速率从 VMEM 读取数据以执行指数与行求和运算。

### Slide 009 · 再次审视：超越 XLA 算子融合

![Slide 009：超越 XLA 算子融合的总结回顾页](/assets/slides/lec11-pallas-splash-attention/slide-009.jpg)

在展示完小尺寸（$1024 \times 512$）XLA 融合的实测数据后，本页重申当序列变长、Logit 矩阵不再能驻留片上 VMEM 时，必须超越 XLA 自动融合的四项核心原因：

- **HBM 带宽瓶颈**（The HBM Bottleneck）：尽管 XLA 能够融合基础算子，但在标准大规模 Attention 融合中，庞大的 Logit 矩阵往往必须写回 HBM 才能执行 Softmax 规约，导致计算访存比低下。
- **向量单元的局限性**（Vector Unit Limitations）：标准 JIT 编译融合在 VPU 处理复杂的指数与求和操作时，容易使 MXU 处于空闲状态，从而拉低整体峰值算力利用率。
- **VMEM 驻留与循环控制**（VMEM Residency & Loop Control）：Pallas 提供对迭代空间与 HBM ↔ VMEM 数据搬运的直接控制，能够落地在线 Softmax（Online Softmax）算法并将数据保持在本地片上内存，突破限制标准 XLA 融合的 HBM 内存墙。
- **基于 LLO 的时序控制**（Temporal Control via LLO）：由开发者主导时间流调度（决定计算发生的时机），由后端负责空间布局（$T(8, 128)$ 分块）。通过绕过 HLO 并沿 `Pallas Custom Call → MLIR → LLO` 路径降级，避免编译器重排或破坏人工核函数编排。

### Slide 010 · LLM 训练中的 Pallas 核函数（Pallas Kernels in LLM Training）

![Slide 010：LLM 训练三大典型 Pallas 核函数及其架构示意图](/assets/slides/lec11-pallas-splash-attention/slide-010.jpg)

- **Splash Attention（融合与稀疏性）**：通过将多个计算阶段融合进单一核函数来避免 HBM 瓶颈，从而大幅优化访存；同时利用「稀疏感知」（Sparsity-Awareness）跳过无关区域或填充（Padding）区域，在长上下文序列训练中最大化吞吐量。
  - *右上图示*：展示了分块 Flash/Splash Attention 的片上迭代计算流程——将 $Q$ 划分为 $T_r$ 块（每块 $B_r$ 行），将 $K^{\top}$ 与 $V$ 划分为 $T_c$ 块（每块 $B_c$ 列），依次完成 $S_{ij} = Q_i K_j^{\top}$、更新 $m, l, P$ 以及累加输出 $O_i$。
- **Ring Attention（分布式上下文并行）**：通过将键值块（KV Blocks）在设备网格之间以「环形传递」（Ringing）方式流转，将注意力计算分布到多台设备上，从而支持远超单个 TPU 节点显存容量的超长序列训练。
  - *右中图示*：展示了多设备环形流水线，外层循环遍历 Query 块，各设备在本地执行 Blockwise Attention 与 Blockwise FeedForward 的同时，将本地 Key/Value 块发送给下一设备并从上一设备接收新的 Key/Value 块，实现通信与计算重叠。
- **MoE 优化（Ragged All-to-All 与 GMM）**：采用稀疏专家网络替代标准 MLP 层。专用的 **Ragged All-to-All**（不等长全对全通信）核函数负责在设备间交换变长词元批次，而**分组矩阵乘法**（Grouped Matrix Multiplication，GMM）核函数则可在单次调用中并行执行多个专家的计算——彻底消除填充（Padding）开销与「词元丢弃」（Token Dropping）需求。
  - *右下图示*：展示了多头注意力（MHA）经归一化（Norm）与门控路由（Gating）后，通过 `all2all` 将词元分发至分布在不同设备上的 Expert 1–4，计算完毕后再经 `all2all` 汇总恢复原序的完整 MoE 并行数据流。

### Slide 011 · LLM 推理中的 Pallas 核函数（Pallas Kernels in LLM Inference）

![Slide 011：LLM 推理中的 Paged Attention 与 Pallas 间接寻址机制](/assets/slides/lec11-pallas-splash-attention/slide-011.jpg)

- **分页内存映射**（Paged Memory Mapping）：为消除变长序列批处理中的填充浪费，**Paged Attention** 将 KV Cache 划分为固定大小的物理内存页（Physical Pages），允许逻辑上连续的序列以非连续方式存储在全局页面池中，从而在「不规则批次」（Ragged Batches）场景下实现接近 $100\%$ 的显存利用率。
- **基于 Pallas 的页表间接寻址**（Pallas for Page Indirection）：由于标准 XLA 无法直接遍历非连续的页表结构，**Pallas 核函数**可手动编排指针间接寻址（Pointer Indirection），使 TPU 能够以峰值带宽高效加载分散在各处的物理内存页，突破推理阶段的「内存墙」。
- **Paged Attention 内存映射示例（四个序列，右图与右下说明）**：
  - Page Attention 通过将逻辑序列映射到碎片化的物理显存页，实现高效 KV Cache 存储。
  - *右图解析*：上方展示 4 条长度不一的逻辑序列（批次维度 $B=4$，最大长度 $N_t$），若按矩形连续分配将产生大量空白填充浪费；通过全局 12 个物理页（索引 `0`–`11`）进行离散映射后：
    - `Sequence 0: page_indices = [0, 1, 2, 4, 5, 6]`
    - `Sequence 1: page_indices = [7]`
    - `Sequence 2: page_indices = [3, 8]`
    - `Sequence 3: page_indices = [9, 10]`
- **左下示意图（带 KV Cache 的自回归采样）**：对比了推理的两个阶段——**Prefill（预填充）阶段**一次性处理整段提示词（如 `"never gonna give you"`）并初始化 KV Cache，属于**计算受限**（Compute bound）；随后的 **Generate（自回归解码）阶段**每步仅生成单个新词元（如 `"up."`、`"never"`）并向 KV Cache 追加新键值对，需反复搬运全部历史 KV Cache，属于**内存带宽受限**（Memory bandwidth bound）。

---

## Pallas 核心基础：内存层级、流水线与分块矩阵乘法（Slides 012–037）

### Slide 012 · 章节导引：Pallas 核函数基础

![Slide 012：Pallas Kernels Fundamentals 章节封面](/assets/slides/lec11-pallas-splash-attention/slide-012.jpg)

本节开启全讲第二部分——**Pallas 核函数基础**（Pallas Kernels Fundamentals），从 TPU 硬件内存层级讲起，系统展开 `pallas_call`、`BlockSpec`、网格划分、双级分块及 1D/2D/3D 矩阵乘法核函数设计。

### Slide 013 · 为何编写 Pallas 核函数？（Why Pallas Kernels?）

![Slide 013：使用 Pallas 核函数突破抽象天花板与内存墙的三项核心理由](/assets/slides/lec11-pallas-splash-attention/slide-013.jpg)

- **抽象天花板**（The Abstraction Ceiling）：尽管 JAX JIT 能够自动完成 HLO 算子融合，但其通用降级流程往往掩盖了数据搬运的「物理现实」。对于 Attention 这类复杂算子，编译器可能退回到保守的访存模式，致使硬件算力严重欠利用。
- **突破内存墙**（Breaking the Memory Wall）：Pallas 允许开发者显式编排内存层级。通过手动调度 HBM 与 VMEM 之间的数据传输，可以确保下一次计算所需的数据提前预取就绪，从而绕过自动融合带来的访存延迟瓶颈。
- **手动宏观分块与流水线**（Manual Macro-Tiling & Pipelining）：开发者能够直接掌控循环嵌套结构与分块尺寸（Macro-Tiling），进而实现「乒乓缓冲」（Ping-Pong Buffering）——在计算当前数据块的同时重叠加载下一个数据块——确保 MXU 永不因等待内存而闲置。

### Slide 014 · TPU TensorCore 架构布局（TPU Tensor Core Layout）

![Slide 014：TPU TensorCore 抽象微架构与内存连接示意图](/assets/slides/lec11-pallas-splash-attention/slide-014.jpg)

本页以抽象框图展示了单个 TPU TensorCore 内部核心功能单元与外部高带宽内存（HBM）的互联关系：

- **标量单元**（Scalar Unit）与 **SMEM**（标量内存）：标量单元的作用类似于 CPU，负责向 VPU 和 MXU「分派」（Dispatching）控制流与指令，配有片上高速标量内存 SMEM，并与 HBM 之间具备数据通路。
- **向量单元**（Vector Unit，VPU）与 **VMEM**（向量内存）：VPU 负责执行逐元素运算（例如激活函数），并负责将数据加载送入 MXU；其紧邻大容量高速片上 SRAM——**VMEM**。
- **矩阵乘法单元**（Matrix Multiply Unit，MXU）：专门执行高吞吐矩阵乘法，是整颗芯片核心 FLOP/s 算力的主要驱动引擎。
- **高带宽内存**（High Bandwidth Memory，HBM）：位于片外，用于存放模型权重、激活值、优化器状态以及新批次训练数据等。
- **HBM 带宽**（HBM Bandwidth，图中双向红色粗箭头）：连接 VMEM 与 HBM，直接决定了数据进出片上计算单元的速率上限。

### Slide 015 · 内存性能：HBM 对比 VMEM（Memory Performance: HBM vs. VMEM）

![Slide 015：HBM 与 VMEM 容量、带宽及算术强度对比](/assets/slides/lec11-pallas-splash-attention/slide-015.jpg)

**右上硬件层级量级示意**：
- **HBM**（容量 $O(10\text{–}100)\text{ GiB}$）$\xrightarrow{\text{HBM 带宽 } O(1000)\text{ GiB/s}}$ **VMEM**（容量 $O(0.1)\text{ GiB}$）$\xrightarrow{\text{VMEM 带宽 } O(10000)\text{ GiB/s}}$ **VPU**（向量运算算力 $O(1\text{–}10)\text{ TFLOP/s}$）与 **MXU**（矩阵乘法算力 $O(100\text{–}1000)\text{ TFLOP/s}$）。

**核心概念拆解**：
- **算术强度定义**（Arithmetic Intensity Defined）：指数学计算操作次数（FLOPs）与从内存搬运的数据字节数（Bytes）之比。
- **访存受限对比计算受限**（Memory-Bound vs. Compute-Bound）：低算术强度任务大部分时间在等待数据搬运（访存受限，Memory-Bound），而高算术强度任务能让硬件算力单元持续满载执行数学计算（计算受限，Compute-Bound）。
- **VMEM 的速度优势**（The VMEM Speed Advantage）：VMEM 提供的带宽比 HBM 高出一个数量级，相当于紧贴执行单元铺设的一条「高速专用车道」。
- **低算术强度下仍可触达峰值算力**（Peak Efficiency at Low Intensity）：由于 VMEM 中的数据流转极快，即便算术强度仅为 **10–20** 的数据密集型算法，只要数据驻留于 VMEM，同样能够达到峰值 FLOPs。
- **容量权衡**（Capacity Trade-off）：VMEM 以容量换速度，单核片上容量仅约 **$0.1\text{ GiB}$**，而片外 HBM 容量则高达 **$10\text{–}100\text{ GiB}$**。

### Slide 016 · TPU 内存空间枚举（TPU Memory Spaces）

![Slide 016：Pallas 中四大 TPU 内存空间枚举及用途说明表](/assets/slides/lec11-pallas-splash-attention/slide-016.jpg)

| Pallas 枚举常量 | 对应 TPU 内存空间 | 功能描述 |
| :--- | :--- | :--- |
| `pltpu.MemorySpace.HBM` | HBM（或 VMEM） | 默认内存空间，用于无需指定精确片上位置的场景；对于大型张量通常会解析映射至 HBM。 |
| `pltpu.MemorySpace.VMEM` | 向量内存（Vector Memory，VMEM） | 面向向量单元（矩阵/向量运算）的高速片上 SRAM；容量小于 HBM，但访问速度远超 HBM。 |
| `pltpu.MemorySpace.SMEM` | 标量内存（Scalar Memory，SMEM） | 面向标量单元的高速片上 SRAM；用于存放小尺寸的临时标量及控制流状态值。 |
| `pltpu.MemorySpace.SEMAPHORE` | 信号量内存（Semaphore Memory） | 极小容量的专用 SRAM 区域，用于计算单元之间的跨核同步（如加锁、DMA 完成通知等）。 |

### Slide 017 · Pallas 编程抽象（Pallas Abstractions）

![Slide 017：Pallas Python 数组抽象、自动数据编排与硬件扩展](/assets/slides/lec11-pallas-splash-attention/slide-017.jpg)

- **Python 风格数组抽象**（Pythonic Array Abstraction）：Pallas 提供基于 Python 的 API，允许开发者以高级数组程序的方式编写核函数。它屏蔽了底层硬件同步细节，使开发者能专注于计算逻辑而非特定硬件的汇编指令。
- **自动化数据编排**（Automated Data Orchestration）：语言与运行时自动承担繁重的 **HBM ↔ VMEM 数据传输**以及访存与执行间的**流水线调度**，免除了手动管理 DMA 或显式内存暂存的负担。
- **托管式硬件扩展**（Managed Hardware Scaling）：Pallas 自动将 Python 计算逻辑映射到底层硬件，完成跨 **TPU 核心的并行化**，并生成在数据流与计算效率之间达成平衡的优化代码。

*右侧示意图*：展示 `pallas`（Custom kernels for accelerators）如何将高层逻辑 $z = x \mathbin{@} y$ 自动降维切分为按网格坐标并行分块计算的底层执行模式。

### Slide 018 · 简单矩阵加法核函数（Simple Matrix Addition Kernel）

![Slide 018：不含 BlockSpec 的基础 Pallas 矩阵加法核函数代码](/assets/slides/lec11-pallas-splash-attention/slide-018.jpg)

```python
def add_matrices_kernel(x_vmem_ref, y_vmem_ref, z_vmem_ref):
    # Load x and y from VMEM into registers
    x_regs = x_vmem_ref[:, :]
    y_regs = y_vmem_ref[:, :]
    # Execute a vectorized add
    z_regs = x_regs + y_regs
    # Store the output values in registers back into VMEM
    z_vmem_ref[:, :] = z_regs

def add_matrices(x: jax.Array, y: jax.Array) -> jax.Array:
    # pallas_call will first allocate scratch buffers for `x` and `y` in VMEM.
    # It will then copy `x` and `y` from HBM into VMEM.
    z = pl.pallas_call(
        add_matrices_kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype)
    )(x, y)
    # pallas_call will also copy the output from VMEM back into HBM.
    return z

x, y = jnp.ones((512, 512)), jnp.ones((512, 512))
add_matrices(x, y)
```

该示例展示了最精简的 Pallas 核函数调用流程：`pallas_call` 自动在 VMEM 中为 `x`、`y` 与 `z` 分配临时缓冲区，将输入从 HBM 拷入 VMEM，在核函数内经由向量寄存器完成加法，最后再由 `pallas_call` 将结果从 VMEM 写回 HBM。

### Slide 019 · VMEM 内存溢出（VMEM - Out-of-Memory (OOM)）

![Slide 019：未使用 BlockSpec 时 2048x2048 矩阵触发 VMEM OOM 的报错分析](/assets/slides/lec11-pallas-splash-attention/slide-019.jpg)

- **VMEM 容量瓶颈**（The VMEM Bottleneck）：最简 Pallas 用法（不带 `BlockSpec` 的 `pallas_call`）会尝试将整个输入和输出张量一次性全部加载到片上 VMEM（SRAM）中。由于单核 VMEM 容量极小（例如每核仅 $32\text{ MB}$），即便只是一个标准的 $2048 \times 2048$ FP32 矩阵（单个张量即占 $16\text{ MB}$），加上输入、输出与工作空间后便会迅速触发内存溢出（Out-of-Memory，OOM）错误。
- **使用 `BlockSpec` 进行分块**（Tiling with BlockSpec）：要处理大语言模型规模的张量，必须将计算划分为更小、可容纳的数据块。`BlockSpec` 用于定义这些分块，确保任意时刻仅有当前计算必需的数据片段驻留在 VMEM 中。
- **通过流水线隐藏延迟**（Hiding Latency via Pipelining）：完成分块后，Pallas 可启用软件流水线来「隐藏」较慢的 HBM 访存延迟——当 TPU 在 VMEM 中计算当前块时，Pallas 会在后台从 HBM 预取下一个块，从而保证计算单元始终不空闲。

**底部实测错误日志**（2048×2048 三个 FP32 矩阵合计需 $48.01\text{ MB}$，超出 $32.00\text{ MB}$ 的 Scoped VMEM 上限 $16.01\text{ MB}$）：

```text
XlaRuntimeError: RESOURCE_EXHAUSTED: Ran out of memory in memory space vmem while allocating on stack for %tpu_custom_call.1 = f32[2048,2048]{1,0:T(8,128)} custom-call(%args_0_.1, %args_1_.1), custom_call_target="tpu_custom_call", operand_layout_constraints={f32[2048,2048]{1,0}, f32[2048,2048]{1,0}}, metadata={op_name="jit(wrapped)/pallas_call" source_file="/tmp/ipython-input-6-1996092727.py" source_line=14 source_end_line=17 source_column=6 source_end_column=9}.
Scoped allocation with size 48.01M and limit 32.00M exceeded scoped vmem limit by 16.01M. It should not be possible to run out of scoped vmem - please file a bug against XLA.
```

### Slide 020 · TPU 中的流水线机制（Pipelining in TPU）

![Slide 020：TPU 流水线加法数据流示意图](/assets/slides/lec11-pallas-splash-attention/slide-020.jpg)

- **以并行换效率**（Efficiency through Parallelism）：TPU 利用流水线机制将数据搬运与数学计算重叠执行，彻底消除执行单元的等待空闲时间。
- **VPU 与 MXU 的分工**（VPU vs. MXU Roles）：矩阵执行单元（MXU）负责大型矩阵乘法，而向量处理单元（VPU）则执行加法、激活函数等逐元素操作。
- **流式数据通路**（Streamlined Data Flow）：数据从高带宽内存（HBM）拷贝至向量内存（VMEM），经向量寄存器（VREGs）送入 VPU/MXU 执行计算，最终结果再流式写回 HBM。
- **消除瓶颈**（Bottleneck Reduction）：持续的重叠执行使计算单元保持饱和状态，避免复杂机器学习负载陷入访存受限停顿。

*右侧示意图（Pipelining - Addition）*：展示 TPU 完整数据与控制通道——左侧通路为 `HBM ↔ VMEM ↔ VREGs ↔ Vector / MXU`，右侧控制通路为 `HBM ↔ SMEM ↔ SREGs ↔ Scalar`，HBM 中的分块红/绿张量流式加载至 VMEM 缓冲区。

### Slide 021 · 流水线执行示例（Pipelining Example）

![Slide 021：双缓冲分块加法流水线的逐步执行流程](/assets/slides/lec11-pallas-splash-attention/slide-021.jpg)

**核心思路**（Idea）：通过对输入与输出进行分块，将加载/写回操作与计算过程重叠执行。

**逐步执行步骤**：
1. 在 HBM 中为输出 $z$ 分配缓冲区（划分为 $z_0, z_1$）。
2. 在 VMEM 中分配临时暂存空间（Scratch Space）。
3. 将 $x_0, y_0$ 从 HBM 拷贝至 VMEM。
4. **异步启动**将下一块 $x_1, y_1$ 从 HBM 拷贝至 VMEM。
5. 将已就绪的 $x_0, y_0$ 从 VMEM 加载到向量寄存器（VREGs）。
6. 使用向量核心（Vector Core）计算 $x_0 + y_0$。
7. 将结果 $z_0$ 存回 VMEM。
8. **异步启动**将 $z_0$ 从 VMEM 写回 HBM。
9. 等待 $x_1, y_1$ 拷贝至 VMEM 的 DMA 传输完成。
10. 将 $x_1, y_1$ 加载到向量寄存器（VREGs）。
11. 使用向量核心计算 $x_1 + y_1$（随后写回 $z_1$）。

*右侧示意图*：以实线与虚线箭头清晰勾勒 HBM 中 $(x_0, x_1)$、$(y_0, y_1)$、$(z_0, z_1)$ 与 VMEM 双槽位及顶部 VREGs 之间的交错异步传输路径。

### Slide 022 · Pallas 流水线 API（Pallas Pipelining API）

![Slide 022：Pallas 流水线四大核心组件（Grid、BlockSpecs、Kernel、pallas_call）对比表](/assets/slides/lec11-pallas-splash-attention/slide-022.jpg)

Pallas 流水线 API 自动管理多缓冲槽位（Multiple Buffers）与异步内存传输，通过将数据搬运与有效计算重叠来隐藏 HBM 访存延迟。

| 组件 | 在流水线中的角色 | 核心特性 |
| :--- | :--- | :--- |
| **Grid** | 定义流水线的结构 | 以元组 `(N, M, ...)` 形式定义循环结构；决定总迭代空间，核函数将被调用 $\prod(\text{grid})$ 次以共同完成全局计算。 |
| **BlockSpecs**（`pl.BlockSpec`） | 负责数据通信与分块编排 | 通过定义 `block_shape` 与 `index_map` 管理数据编排，精确指定每个网格索引对应哪一片 HBM 数据应拷贝至 VMEM。 |
| **Kernel** | 指定单块计算阶段 | 处理单个数据块的计算逻辑；直接操作 VMEM 缓冲区引用，并通过 `pl.program_id` 查询当前实例在网格中的坐标位置。 |
| **Pallas Call**（`pl.pallas_call`） | 主入口点与全局编排器 | 将核函数（Kernel）、网格（Grid）与分块规格（BlockSpecs）绑定为一条完整的可执行异步流水线。 |

### Slide 023 · 流水线矩阵加法核函数（Pipelined Sum Kernel）

![Slide 023：基于 BlockSpec 与 2x2 网格的流水线矩阵加法代码与分块图](/assets/slides/lec11-pallas-splash-attention/slide-023.jpg)

```python
def add_matrices_pipelined_param(
    x: jax.Array, y: jax.Array, *, bm: int = 256, bn: int = 256
) -> jax.Array:
    m, n = x.shape
    block_spec = pl.BlockSpec((bm, bn), lambda i, j: (i, j))
    return pl.pallas_call(
        add_matrices_kernel,
        out_shape=x,
        in_specs=[block_spec, block_spec],
        out_specs=block_spec,
        grid=(m // bm, n // bn),
    )(x, y)

x, y = jnp.ones((512, 512)), jnp.ones((512, 512))

np.testing.assert_array_equal(
    add_matrices_pipelined_param(x, y, bm=256, bn=256), x + y
)
```

*右侧图示*：三个 $512 \times 512$ 矩阵 `x[512, 512]`、`y[512, 512]` 与 `out[512, 512]` 均按 $256 \times 256$ 划分为 $2 \times 2$ 的分块网格 `(0, 0)`、`(0, 1)`、`(1, 0)`、`(1, 1)`。红框标示当前正在 VMEM 中计算的块 `(0, 0)`，蓝色虚线框标示后台正通过异步流水线预取的下一块 `(0, 1)`。

### Slide 024 · Pallas 中的分块计算（Block Computation in Pallas）

![Slide 024：Pallas 网格并行、BlockSpec 分块与 pallas_call 调度模型](/assets/slides/lec11-pallas-splash-attention/slide-024.jpg)

- **网格并行**（Grid Parallelism）：`grid` 参数定义了迭代空间，总共启动 `prod(grid)` 次核函数调用。该结构允许 Pallas 将相互独立的数组程序并行分配到多个 TPU 核心上执行。
- **`BlockSpec` 划分**（BlockSpec Partitioning）：`BlockSpec` 将 HBM 中的全局大张量切分为可装入 VMEM 的小块，并借助 `index_map`（索引映射函数）精确确定每个网格坐标所对应的数据切片。
- **流水线调度**（Pipelined Scheduling）：`pallas_call` 充当编排器，调度各核函数实例的启动并构建异步流水线，将 HBM 数据搬运与活跃计算重叠执行以最大化吞吐量。

**右侧图示（Pallas call scheduler 伪代码与数据流）**：

```python
for i in range(grid[0]):
  for j in range(grid[1]):
    ...
    for k in range(grid[-1]):
      in_refs = get_in_refs(in_specs, (i, j, ..., k), *inputs)
      out_refs = get_out_refs(out_specs, (i, j, ..., k))
      kernel((i, j, ..., k), *in_refs, *out_refs)
      outputs = update(out_specs, (i, j, ..., k), outputs, out_refs)
```

下方框图示意每次迭代的数据流：`inputs (HBM)` 拷入 `in_refs (VMEM)`，经 `kernel(in_refs (VMEM), out_refs (VMEM))` 计算后，再将 `out_refs (VMEM)` 写回 `outputs (HBM)`。

### Slide 025 · `pallas_call`：流水线编排器（`pallas_call`: The Pipeline Orchestrator）

![Slide 025：pallas_call 的循环调度、异步重叠与缓冲区复用机制](/assets/slides/lec11-pallas-splash-attention/slide-025.jpg)

- **循环调度器**（For-Loop Scheduler）：`pallas_call` 本质上是一个高性能循环调度器，它将 `grid` 解释为一组嵌套循环，并在所定义的迭代空间内编排核函数实例的执行。
- **异步重叠**（Asynchronous Overlap）：自动生成将 **HBM ↔ VMEM 数据搬运**与活跃计算重叠的流水线，确保当 MXU 正在处理当前分块时，下一个分块已经在后台从内存预取。
- **缓冲区复用与高效性**（Buffer Reuse & Efficiency）：为降低内存与拷贝开销，若连续核函数实例的 `in_specs` 或 `out_specs` 指向同一块数据（索引映射结果不变），`pallas_call` 会直接**复用同一块 VMEM 缓冲区**，从而彻底消除冗余的分配与数据拷贝（这正是实现片上累加的关键基础）。

下方再次对照给出了嵌套循环伪代码与 `inputs (HBM) → kernel(in_refs (VMEM), out_refs (VMEM)) → outputs (HBM)` 框图。

### Slide 026 · Pallas 输出别名与原地计算（Pallas Output Aliasing: In-Place Computation）

![Slide 026：通过 input_output_aliases 实现零拷贝原地更新的代码示例](/assets/slides/lec11-pallas-splash-attention/slide-026.jpg)

- **输入-输出别名**（Input-Output Aliasing）：通过将某个输入索引映射至输出索引（例如 `input_output_aliases={2: 0}`，表示第 2 号输入与第 0 号输出共享同一缓冲区），Pallas 指示 XLA 直接复用该输入的内存缓冲区存放输出，免去分配新显存的开销。
- **原地更新**（In-Place Updates）：核函数直接覆写原始输入数据（例如 `out[...] = out[...] + x[...]`），执行真正的原地操作以节省显存空间。
- **零拷贝效率**（Zero-Copy Efficiency）：该优化消除了不同内存地址之间冗余的数据复制开销，大幅削减 HBM 带宽消耗与执行延迟。

**右侧代码示例**（红框重点标出了 `z1_ref, z1_output, z2_ref` 参数位置、`in_specs` 中第 3 项、`out_specs`、`input_output_aliases={2: 0}` 以及传入参数 `z1_initial`）：

```python
total_shape = (4096, 4096)
block_shape = (1024, 1024)

def multi_output_kernel(x_ref, y_ref, z1_ref, z1_output, z2_ref):
    z1_output[...] = z1_ref[...] + x_ref[...] + y_ref[...]
    z2_ref[...] = x_ref[...] - y_ref[...]

def multi_output_pipelined(x: jax.Array, y: jax.Array, z1_initial: jax.Array):
    output_shape_struct = jax.ShapeDtypeStruct(x.shape, dtype=jnp.float32)
    output_spec = pl.BlockSpec(block_shape, index_map=lambda i, j: (i, j))

    return pl.pallas_call(
        multi_output_kernel,
        grid=tuple(total // block for (total, block) in zip(total_shape, block_shape)),
        in_specs=[
            pl.BlockSpec(block_shape, index_map=lambda i, j: (i, j)),
            pl.BlockSpec(block_shape, index_map=lambda i, j: (i, j)),
            pl.BlockSpec(block_shape, index_map=lambda i, j: (i, j)),
        ],
        out_specs=(output_spec, output_spec),
        out_shape=(output_shape_struct, output_shape_struct),
        input_output_aliases={2: 0},
        debug=False,
    )(x, y, z1_initial)

x = jnp.ones(total_shape, dtype=jnp.float32)
y = jnp.ones(total_shape, dtype=jnp.float32)
z1_initial = jnp.full(total_shape, 100.0, dtype=jnp.float32)
result = multi_output_pipelined(x, y, z1_initial)
```

### Slide 027 · 两级分块策略（Two Level Tiling Strategy）

![Slide 027：宏观分块与微观分块协同覆盖 HBM-VMEM-VREG-VPU 链路](/assets/slides/lec11-pallas-splash-attention/slide-027.jpg)

- **宏观分块**（Macro-Tiling，由 Pallas / 用户掌控）：编排 **HBM ↔ VMEM** 边界。开发者定义大尺寸软件分块（例如 $1024 \times 1024$）以隐藏高延迟的 DMA 传输；Pallas 负责管理网格，在计算*当前*分块的同时以流水线方式从 HBM 预取*下一个*分块至 VMEM。
- **微观分块**（Micro-Tiling，由编译器 / 硬件掌控）：编排 **VMEM ↔ VPU** 边界。编译器将宏观大块自动拆解为硬件原生的 **$8 \times 128$** 处理单元，并将计算翻译为紧凑的底层向量加载（Vector Load）、算术逻辑（ALU）与向量存储（Store）指令循环。

**完整数据通路**：

$$\text{HBM (DMA / 宏观分块)} \;\longleftrightarrow\; \text{VMEM (向量加载/存储 · 微观分块)} \;\longleftrightarrow\; \text{VREGS} \;\longrightarrow\; \text{VPU}$$

### Slide 028 · 编译器 MLIR 与硬件内存对齐（Compiler MLIR & Hardware Alignment）

![Slide 028：MLIR 方言、vector.load 抽象与 T(8,128) 物理分块布局](/assets/slides/lec11-pallas-splash-attention/slide-028.jpg)

- **MLIR 桥梁**（The MLIR Bridge）：MLIR 是一套编译器框架，通过一系列既理解高层计算逻辑、又洞悉底层 TPU 硬件限制的「方言」（Dialects），将 Python 代码逐步翻译为硬件指令。
- **向量抽象**（Vector Abstraction）：编译器无需显式展开繁琐的底层循环，而是使用简化的 `vector.load` 将整个大块（如 $1024 \times 1024$）视作单一逻辑向量单元，把琐碎的硬件指令调度交由后端处理。
- **物理布局 `T(8,128)`**（Physical Layout）：数据在内存中按照硬件原生的 **$8 \times 128$** 处理粒度排布（右上标注 `f32[32768,32768]{1,0:T(8,128)}`），确保每一次内存传输都能以峰值效率喂饱 VPU。
- **统一零填充**（Uniform Padding）：Pallas 自动用零填充不规则的矩阵边界，保证所有分块尺寸完全一致，从而避免在硬件执行路径中引入低效的 `if-else` 条件分支逻辑。

*右下 MLIR 代码片段解读*：展示了 `@add_matrices_pipelined_kernel` 的 Mosaic MLIR 表示——包含 `vector.load` 从 VMEM 将 $1024 \times 1024$ 的 `x`、`y` 块加载至寄存器、`arith.addf` 在 VPU 上以 $8 \times 128$ 瓦片执行加法、`tpu.vector_store` 写回 VMEM，以及底部由 `BlockSpec` `index_map` 生成的 `@transform_0` / `@transform_1` / `@transform_2` 索引变换函数。

### Slide 029 · VPU 向量流水线（VPU Pipelining）

![Slide 029：VPU 三级流水线（VLOAD/VALU/VSTORE）与向量加法 Perfetto 性能剖析](/assets/slides/lec11-pallas-splash-attention/slide-029.jpg)

- **VLOAD（向量加载）**：从向量内存（VMEM）中读取**下一个 $8 \times 128$ 数据块**（$N+1$）的输入 $X$ 和 $Y$，并将其搬运至向量寄存器（VRegs）。
- **VALU（向量算术逻辑单元）**：在向量处理器上对**当前数据块**（$N$）执行核心逐元素计算（$X + Y$）。
- **VSTORE（向量存储）**：将**上一个已完成数据块**（$N-1$）的计算结果 $O$ 从 VRegs 写回 VMEM。

**性能瓶颈分析与 Perfetto Trace 解读**：
- 矩阵加法 $O = X + Y$ 是典型的 **VMEM 带宽受限**（VMEM bandwidth-bound）操作。其算术强度仅为 **$1\text{ FLOP} / 12\text{ Bytes}$**（每次加法需 2 次 FP32 读取共 8 字节与 1 次 FP32 写入共 4 字节），数据搬运完全打满了 VMEM 带宽。
- 右下 Perfetto Trace 红框区域证实了这一结论：`VLOAD` 与 `VSTORE` 单元利用率持续处于 **$100\%$ 满载**状态，导致 `VALU` 处于「饥饿」状态，利用率始终徘徊在低位（约 $30\%\text{–}50\%$）。

### Slide 030 · 分块矩阵乘法原理（BlockWise Matrix Multiplication）

![Slide 030：三重循环分块矩阵乘法的 NumPy 参考实现与原理拆解](/assets/slides/lec11-pallas-splash-attention/slide-030.jpg)

- **分解思路**（Decomposition）：核心思想是将规模为 $(m, k) \times (k, n)$ 的大型矩阵乘法 $\operatorname{matmul}(X, Y)$ 拆解为大量小型、易于管理的小块矩阵乘法。
- **三重嵌套循环**（Three Nested Loops）：整个过程由对应输出矩阵二维块坐标及规约累加轴的三重嵌套循环控制：
  - **外层循环（$M$）**：遍历输出矩阵的行分块（`m // bm`）
  - **中层循环（$N$）**：遍历输出矩阵的列分块（`n // bn`）
  - **内层循环（$K$）**：遍历求和规约轴分块（`k // bk`），在此维度上持续累加部分和
- **数据复用与局部性**（Data Reuse and Locality）：在整个 $K$ 轴累加阶段，将当前的输出块 $Z$ 始终驻留在高速 VMEM 中，避免频繁读写 HBM。

**右侧 NumPy 分块矩阵乘法参考代码**：

```python
def matmul_small(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    m, k, n = x.shape[0], x.shape[1], y.shape[1]  # 注：原页笔误写为 y.shape[0]
    return np.matmul(x, y)

def block_matmul(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bm: int = 256,
    bk: int = 256,
    bn: int = 256,
) -> np.ndarray:
    m, k = x.shape
    _, n = y.shape
    z = np.zeros((m, n), dtype=x.dtype)
    for m_i in range(m // bm):
        for n_i in range(n // bn):
            for k_i in range(k // bk):
                m_slice = slice(m_i * bm, (m_i + 1) * bm)
                k_slice = slice(k_i * bk, (k_i + 1) * bk)
                n_slice = slice(n_i * bn, (n_i + 1) * bn)
                x_block = x[m_slice, k_slice]
                y_block = y[k_slice, n_slice]
                z[m_slice, n_slice] += matmul_small(x_block, y_block)
    return z
```

### Slide 031 · Pallas 核心概念回顾（Pallas Fundamentals）

![Slide 031：Grid、BlockSpec 与 Pipelining 三大基础原语回顾](/assets/slides/lec11-pallas-splash-attention/slide-031.jpg)

- **网格**（Grid）：定义并行执行空间。例如 `grid=(2, 2)` 表示核函数将被调用 4 次，每次实例处理数据的不同逻辑切片。TPU 按字典序（Lexicographical Order）顺序推进网格中的迭代。
- **分块规格**（BlockSpec）：Pallas 内存管理的核心机制。它将 HBM 中的全局大张量切分为较小的数据块，并映射到具体的网格坐标上。Pallas 借助 `BlockSpec` 隐式管理 HBM 与 VMEM 之间的 DMA 传输，从而自动启用流水线。
- **流水线**（Pipelining）：Pallas 将 HBM 与 VMEM 之间的数据加载/写回操作与 MXU 的实际计算过程重叠执行，这是保持 MXU 持续忙碌、避免陷入访存受限性能的关键。

### Slide 032 · 1D 网格 Pallas 矩阵乘法示例（1D Grid Pallas Matmul Example）

![Slide 032：沿 K 轴切分的 1D 网格矩阵乘法代码与执行流程示意](/assets/slides/lec11-pallas-splash-attention/slide-032.jpg)

一维网格主要沿内层累加规约维度（$k$ 轴）对输入矩阵进行切分：

```python
def pallas_matmul(x, y):  # x: f32[m, k], y: f32[k, n], out: f32[m, n]（原页注释字母 n/k 互换）
    def kernel(x_ref, y_ref, out_ref):
        # x_ref: f32[m, k // num_blocks], y_ref: f32[k // num_blocks, n]
        # out_ref: f32[m, n]
        x_block = x_ref[...]
        y_block = y_ref[...]
        # accumulate the result
        out_ref[...] = out_ref[...] + jnp.dot(x_block, y_block)

    m, k, n = x.shape[0], x.shape[1], y.shape[1]
    num_blocks = 4
    return pl.pallas_call(
        kernel,
        grid=(num_blocks,),  # `num_blocks` kernel calls in total
        in_specs=[
            pl.BlockSpec(
                index_map=lambda i: (0, i),
                block_shape=(m, k // num_blocks),  # x
            ),
            pl.BlockSpec(
                index_map=lambda i: (i, 0),
                block_shape=(k // num_blocks, n),  # y
            ),
        ],
        out_shape=jax.ShapeDtypeStruct(shape=(m, n), dtype=x.dtype),
        out_specs=pl.BlockSpec(
            index_map=lambda i: (0, 0),  # out
            block_shape=(m, n),
        ),
    )(x, y)
```

*右侧图示*：将矩阵 $X\,(m, k)$ 沿列切分为 4 个 $(m, k/4)$ 条带 `(0,0)` 至 `(0,3)`，将矩阵 $Y\,(k, n)$ 沿行切分为 4 个 $(k/4, n)$ 条带 `(0,0)` 至 `(3,0)`；在形状为 `[4]` 的一维计算网格中，4 次核函数调用依次相乘并持续累加到同一个常驻 VMEM 的完整输出块 `out(m, n)`（图中黄色方块）中。

### Slide 033 · 1D 网格矩阵乘法的主要挑战（1D Grid Matmul: Primary Challenges）

![Slide 033：1D 网格矩阵乘法面临的 VMEM 溢出与零输出并行局限](/assets/slides/lec11-pallas-splash-attention/slide-033.jpg)

- **VMEM 容量限制**（The VMEM Constraint）：该方案要求**完整的输出矩阵 $Z(M, N)$** 同时驻留在 VMEM 中。面对大规模矩阵时，仅输出张量的占用就会耗尽可用 VMEM，导致输入缓冲区空间不足并触发内存溢出（OOM）错误。
- **零输出并行度**（Zero Output Parallelism）：由于 $M$ 和 $N$ 两个维度完全未划分，执行网格被迫按顺序串行累加。这使得工作负载无法拆分调度到多个独立的 **TensorCore** 上并行执行，将计算吞吐量死死限制在硬件潜能的一小部分。

*右侧示意图*：复用 1D 网格累加路径图，直观揭示了 4 步串行依赖（虚线箭头连接 4 个完整 $(m, n)$ 黄色输出块）无法跨核并行的本质。

### Slide 034 · 2D 网格 Pallas 矩阵乘法（2D Grid Pallas Matmul）

![Slide 034：基于 grid=(2,2) 的 2D 网格矩阵乘法代码与分块示意](/assets/slides/lec11-pallas-splash-attention/slide-034.jpg)

- **极简抽象核函数**（Abstracted Kernel）：仅需一行 Python 代码即可表达核心矩阵乘法逻辑，将繁杂的硬件调度完全委托给 Pallas 运行时。
- **`pallas_call` 编排器**（`pallas_call` Orchestrator）：作为主调度器将核函数绑定至 TPU，并自动配置流水线执行环境。
- **`grid=(2, 2)` 并行化**（`grid=(2, 2)` Parallelism）：启动四个独立的核函数实例，将计算扩展至多个独立的 TPU 计算单元上并行执行。
- **`BlockSpec` 数据映射**（BlockSpec Data Mapping）：利用 `lambda` 索引映射函数，根据网格坐标将指定的 HBM 数据切片精准路由至 VMEM，实现高效分块与数据复用。

**右侧代码示例与分块图**：

```python
def matmul_kernel(x_ref, y_ref, z_ref):
    z_ref[...] = x_ref[...] @ y_ref[...]

def matmul(x: jax.Array, y: jax.Array):
    return pl.pallas_call(
        matmul_kernel,
        out_shape=jax.ShapeDtypeStruct((x.shape[0], y.shape[1]), x.dtype),
        grid=(2, 2),
        in_specs=[
            pl.BlockSpec((x.shape[0] // 2, x.shape[1]), lambda i, j: (i, 0)),
            pl.BlockSpec((y.shape[0], y.shape[1] // 2), lambda i, j: (0, j)),
        ],
        out_specs=pl.BlockSpec(
            (x.shape[0] // 2, y.shape[1] // 2), lambda i, j: (i, j)
        ),
    )(x, y)

k1, k2 = jax.random.split(jax.random.key(0))
x = jax.random.normal(k1, (1024, 1024))
y = jax.random.normal(k2, (1024, 1024))
z = matmul(x, y)
```

*右下图示*：$X\,(1024, 1024)$ 按行切分为两个 `[512, 1024]` 行块，$Y\,(1024, 1024)$ 按列切分为两个 `[1024, 512]` 列块，二者两两相乘生成 $2 \times 2$ 个互不依赖的 `[512, 512]` 输出块 $Z$。

### Slide 035 · 2D 网格矩阵乘法的挑战（2D-Grid MatMul Challenges）

![Slide 035：1D/2D 网格的局限性与 3D 网格解决思路](/assets/slides/lec11-pallas-splash-attention/slide-035.jpg)

- **1D 网格的局限**（The 1D Limit）：1D 网格仅对规约轴（$K$）进行分块以完成求和，却未能对输出平面（$M \times N$）实现并行化。
- **2D 网格的挑战——VMEM 溢出**（The 2D Challenge: VMEM Overflow）：尽管 `grid=(2, 2)` 实现了输出并行，但它隐含假设整个共享规约维度（$K$）能够完整装入 VMEM。对于大规模模型，切片 $X_{i,\text{full}}$ 与 $Y_{\text{full},j}$ 对片上内存而言过于庞大，会立刻引发 **VMEM 溢出**（VMEM Overflow）。
- **3D 网格解决方案**（The 3D Solution）：要在不崩溃的前提下处理超大 $K$ 维度，必须引入 **3D 网格**（3D Grid）。通过将累加规约轴作为第三维加入网格，Pallas 能够同时对 $M$、$N$ 和 $K$ 三个维度分块，既保证每个数据块都能舒适地容纳于 VMEM 限额之内，又完整保留了输出维度的并行性。

### Slide 036 · 3D 网格矩阵乘法示例与 MegaCore（3D Grid Matrix Multiplication Example - MegaCore）

![Slide 036：3D 网格矩阵乘法完整代码及双 TensorCore（MegaCore）分块执行示意](/assets/slides/lec11-pallas-splash-attention/slide-036.jpg)

**左侧完整 3D 网格 Pallas 矩阵乘法代码**（红框标出 `grid`、`in_specs` 与 `out_specs`）：

```python
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

def matmul_kernel(x_ref, y_ref, z_ref):
    @pl.when(pl.program_id(2) == 0)
    def _():
        z_ref[...] = jnp.zeros_like(z_ref)
    z_ref[...] += x_ref[...] @ y_ref[...]

def matmul(x: jax.Array, y: jax.Array, bm: int, bk: int, bn: int) -> jax.Array:
    m, k = x.shape
    _, n = y.shape
    grid = (m // bm, n // bn, k // bk)
    return pl.pallas_call(
        matmul_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), x.dtype),
        grid=grid,
        in_specs=[
            pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
            pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
        compiler_params=pltpu.TPUCompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")
        ),
        debug=False,
    )(x, y)

m, k, n = 4096, 4096, 4096
x = jnp.ones((m, k))
y = jnp.ones((k, n))
z = matmul(x, y, 1024, 1024, 1024)
```

*右侧图示（MegaCore 架构）*：展示了单颗 TPU 芯片上的双核（`TensorCore 1` 与 `TensorCore 2`）共享底层 HBM 并行处理 `grid = [4, 4, 4]`（共 64 个程序实例）的分块映射关系——`dimension_semantics=("parallel", "parallel", "arbitrary")` 告知编译器将前两个并行维度 $(M, N)$ 拆分到双核并发执行，而第三维 $K$ 则在各自核心上串行累加对应的 $X$ 行条带（红框）与 $Y$ 列条带（蓝框）至输出块 $Z_{i,j}$（紫框）。

### Slide 037 · 3D 网格矩阵乘法：全并行与累加机制（3D Grid Matmul: Full Parallelism & Accumulation）

![Slide 037：3D 网格矩阵乘法四大核心组件机制汇总表](/assets/slides/lec11-pallas-splash-attention/slide-037.jpg)

3D 网格 $(m, n, k)$ 是分块矩阵乘法的标准可扩展实现，同时对问题的全部三个维度——输出高度（$M$）、输出宽度（$N$）以及求和规约轴（$K$）——进行分块。

| Pallas 组件 | 在 3D 分块中的角色 | 核心机制 |
| :--- | :--- | :--- |
| **Grid** | `grid=(m//bm, n//bn, k//bk)` | 定义 3D 迭代空间：前两个轴（$M, N$）用于并行化输出分块，第三个轴（$K$）将规约维度切分为可安全装入 VMEM 的小块。 |
| **输出（$Z$）** | 累加器初始化（Accumulator Initialization） | 仅在 $K$ 轴循环起始时（`pl.program_id(2) == 0`），将 VMEM 中的输出块 $Z_{i,j}$ 初始化为零，确保部分和在核心本地内存中干净累加。 |
| **输出（$Z$）** | 最终写回（Final Write-back） | Pallas 仅在整个 $K$ 轴遍历完全结束后，才将最终累加完成的 $Z_{i,j}$ 块写回主存 HBM，避免了冗余的中间结果写回，大幅优化 HBM 带宽。 |
| **调度策略** | 并行与串行协同（Parallelism vs. Serialism） | $M$ 与 $N$ 轴被分发至多个物理核心并行执行，而 $K$ 轴则在单个核心内部串行推进，从而最大化该核 VMEM 中 $X$ 与 $Y$ 瓦片的时间局部性。 |

---

## Roofline 性能分析、编译链路、算子融合与手动 DMA 流水线（Slides 038–052）

### Slide 038 · 矩阵乘法性能：FLOPs 对比内存带宽（Matrix Multiplication Performance: FLOPs vs. Bandwidth）

![Slide 038：矩阵乘法计算量与最小访存带宽的阶数对比表](/assets/slides/lec11-pallas-splash-attention/slide-038.jpg)

矩阵乘法 $(m, k) \mathbin{@} (k, n)$ 的关键性能度量指标：

| 指标 | 定义 | 计算公式 | 增长阶数 |
| :--- | :--- | :--- | :--- |
| **浮点运算次数**（FLOPs） | 完成矩阵乘法所需的总算术操作数 | $\text{FLOPs} \approx 2 \cdot m \cdot k \cdot n$ | 立方级 $O(N^3)$ |
| **最小内存带宽占用**（Minimum Memory Bandwidth Usage） | 输入（$X, Y$）与输出（$Z$）在 HBM 与 VMEM 之间必须搬运的最小数据总量 | $\text{BW Usage} \approx (m \cdot k + k \cdot n + m \cdot n) \cdot 4\text{ bytes}$（针对 `float32`） | 平方级 $O(N^2)$ |

由于两者的增长速率不同（$O(N^3)$ 对比 $O(N^2)$），随着矩阵尺寸增大，FLOPs 与内存带宽占用之比会不断提升。这一比值称为**算术强度**（Arithmetic Intensity，单位 $\text{FLOPs/Byte}$），它直接决定了核函数受限于处理器算力还是受限于内存带宽。

### Slide 039 · 算术强度比与 Ironwood 拐点测算（The Arithmetic Intensity Ratio）

![Slide 039：TPU Ironwood 算术强度临界点与方阵计算受限最小尺寸推导](/assets/slides/lec11-pallas-splash-attention/slide-039.jpg)

- **算术强度 > 芯片算力带宽比**（Compute-Bound，理想状态）：处理器算力（$\text{FLOP/s}$）成为瓶颈；硬件算力单元满载运转，程序耗时取决于计算速度。
- **算术强度 < 芯片算力带宽比**（Memory-Bound）：内存带宽成为瓶颈；计算单元在等待数据搬运（HBM ↔ VMEM）的过程中处于空闲状态。

**TPU Ironwood 硬件指标**（脚注：$\text{GiB} = 2^{30}$，$\text{GB} = 10^9$）：
- 单 TensorCore 峰值算力：$1028.75\text{ TFLOP/s}$
- 单 TensorCore 峰值 HBM 带宽：$3433\text{ GiB/s} = 3433 \times 1.07374 \approx 3685.5\text{ GB/s}$
- Ironwood 硬件算术强度临界点（拐点）：
  $$\text{Ironwood Arithmetic Intensity} = \frac{\text{FLOP/s}}{\text{BW}} = \frac{1028.75}{3.685} \approx 279.16\text{ FLOPs/Byte}$$

**方阵矩阵乘法临界规模推导**（$M = K = N$，FP32 每元素 4 字节）：
- 方阵矩阵乘法算术强度：
  $$\frac{2 \cdot M \cdot M \cdot M}{(M \cdot M + M \cdot M + M \cdot M) \times 4} = \frac{M}{6}\text{ FLOPs/Byte}$$
- 达到计算受限的最小方阵尺寸：
  $$\frac{M}{6} > 279 \;\Longrightarrow\; M > 279 \times 6 = 1674$$

### Slide 040 · 矩阵乘法性能实测：`(4096, 7168) × (7168, 18432)`

![Slide 040：XLA dot_general 执行 (4096,7168)x(7168,18432) 的 XProf 实测数据](/assets/slides/lec11-pallas-splash-attention/slide-040.jpg)

- **待测矩阵乘法**：$(4096, 7168) \times (7168, 18432)$
  - 未使用 Pallas 核函数，直接调用 `jnp.dot(x, y)` $\rightarrow$ 降低为 XLA `dot_general`
  - 总浮点运算量：$\text{FLOPs} = 2 \times 4096 \times 7168 \times 18432 = 1.087\text{ TFLOPs}$
- **Ironwood 硬件基准**：
  - 单 TensorCore 峰值算力：$1028.75\text{ TFLOP/s}$
  - 单 TensorCore 峰值 HBM 带宽：$3433\text{ GiB/s} \approx 3685.5\text{ GB/s}$
- **实测耗时与算力利用率**：$(4096, 7168) \times (7168, 18432) \rightarrow 1.45\text{ ms}$
  - 实测算力（Achieved FLOP/s）：$\dfrac{1.087 \times 10^{12}\text{ FLOPs}}{1.45 \times 10^{-3}\text{ s}} = 748.46\text{ TFLOP/s}$
  - 算力利用率（FLOPs Utilization）：$\dfrac{748.46}{1028.75} = 72.75\%$
- **实测 HBM 带宽**：
  - 单核 HBM 带宽 $\approx 655.51\text{ GB/s}$
  - HBM 带宽利用率：$\dfrac{655.51}{3685.5} = 17.78\%$

*右侧 XProf 面板补充指标*：`bf16 normalized FLOP rate (per core): 748.46 TFLOP/s`，`On-chip Read/Write bandwidth (per core): 0.00 B/s`，`Total Time Sum: 1.45 ms`——典型的高算力利用率计算受限特征。

### Slide 041 · Pallas 矩阵乘法核函数的 Perfetto 可视化

![Slide 041：1024 分块 Pallas 矩阵乘法核函数的 Perfetto 单元利用率 Trace](/assets/slides/lec11-pallas-splash-attention/slide-041.jpg)

针对 $(4096, 7168) \mathbin{@} (7168, 18432)$ 矩阵乘法，该 Perfetto 可视化结果验证了经过充分调优的 $1024$ 分块 Pallas 核函数已成功进入**计算受限**（Compute-Bound）状态：核函数利用 `VLOAD`/`VSTORE` 与计算的流水线重叠，使 `MXU`（图中红框标出）几乎全程维持在接近 $100\%$ 的连续活跃状态，有效隐藏了全部 $504$ 次核函数调用的内存访存延迟。同时可以看到 `VLOAD:FILL` 与 `VSTORE:SPILL` 均处于极低水平，不存在严重的寄存器溢出停顿。

### Slide 042 · 计算受限与访存受限：Roofline 模型（Compute vs Memory Bound）

![Slide 042：TPU 大模型工作负载的 Roofline 模型分析](/assets/slides/lec11-pallas-splash-attention/slide-042.jpg)

- TPU 上大语言模型的性能优化核心在于平衡计算受限与访存受限操作。
- **计算受限**（Compute-bound）：
  - MXU 是性能瓶颈，在 LLM 的矩阵乘法（注意力投影、前馈网络）中被充分打满。
  - 示例：隐藏层维度极大的大型语言模型层。
- **访存受限**（Memory-bound）：
  - HBM 到 VMEM 的数据传输成为性能瓶颈。
  - MXU 陷入等待，耗费时间加载庞大的张量（$Q, K, V$ 与权重矩阵）。
  - 示例：超长序列下的标准注意力计算。
- 为了在 TPU 上实现高 LLM 执行效率，需要追求更高的**算术强度**（每字节数据对应的 FLOPs）。

*右侧 Roofline 模型图解*：横轴为算术强度（$\#\text{OPs}/\#\text{Bytes}$），纵轴为可达到的吞吐量（$\text{Attainable OPs/s}$）。在**拐点**（Ridge point）左侧，性能受斜线所示的内存带宽斜率制约（Memory-bound）；在拐点右侧，性能触及水平屋顶线所示的峰值算力上限（$\text{Peak OPs/s}$，Compute-bound）。

### Slide 043 · 计算受限与访存受限的流水线时序对比

![Slide 043：计算受限与访存受限在双缓冲流水线中的时序差异示意](/assets/slides/lec11-pallas-splash-attention/slide-043.jpg)

- **计算受限**（Compute Bound）：瓶颈在于 TPU 的处理速度（$\text{FLOP/s}$），核函数耗时完全由计算执行速率决定。
  - *上方时序图*：`copy_in 1` 完全隐藏在 `compute 0` 执行期间，`copy_in 2` 隐藏在 `compute 1` 期间，`copy_in 3` 隐藏在 `compute 2` 期间——各 `compute` 阶段首尾相接、零空闲间隙。
- **访存受限**（Memory Bound）：瓶颈在于内存访问（延迟 $L$ 或带宽 $B$，原页印刷为 `LL` / `BB`），处理器耗费大量时间空闲等待数据传输完成。
  - *下方时序图*：由于 `copy_in` 耗时长于 `compute`，在 `compute 0` 与 `compute 1`、`compute 1` 与 `compute 2`、`compute 2` 与 `compute 3` 之间均出现了明显的红色 **Idle**（空闲等待）气泡。
- **理想场景**（Ideal Scenario）：当程序处于计算受限状态时即达成优化目标——硬件被充分打满，总运行时间由所需总 FLOPs 除以峰值 FLOP/s 主导。

### Slide 044 · Pallas 编译路径全景（Pallas Compilation Path: An Overview）

![Slide 044：从 JAX/Pallas Python 核函数经 HLO、Mosaic IR（MLIR）到 LLO Bundle 与 ISA 的完整编译链路](/assets/slides/lec11-pallas-splash-attention/slide-044.jpg)

本页全景展示了 Pallas 核函数从高层 Python 代码降级至 TPU 机器指令（ISA）的双轨编译路径：

1. **JAX 与 Pallas 核函数**（左列）：编写 `matmul_kernel`（含 `@pl.when(pl.program_id(2) == 0)` 初始化与 `z_ref[...] += x_ref[...] @ y_ref[...]` 累加）及 `pl.pallas_call` 包装函数，配置 `in_specs`、`out_specs`、`grid` 与 `TPUCompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary"))`。
2. **JAX $\rightarrow$ HLO**（中上）：JAX 将 Pallas 核函数封装为 HLO 中的 `custom-call`（`custom_call_target="tpu_custom_call"`），附带操作数物理布局约束（如 `f32[3,7]{1,0:T(4,128)}`），并将核函数体以 Base64 编码形式序列化存放在 `backend_config.custom_call_config.body` 中（红框标出），同时设置 `"serialization_format": 1` 与 `"needs_layout_passes": true`。
3. **Decode $\rightarrow$ Mosaic IR（MLIR 方言）**（中下）：解码 Base64 载荷即可得到 Mosaic IR（一种 MLIR 方言），如 `module @_matmul_pallas_kernel`，显式记录 `memref<512x1024xbf16, #tpu.memory_space<vmem>>`、`dimension_semantics`、`iteration_bounds = array<i64: 16, 8, 8>`、`scalar_prefetch`、`scratch_operands` 与 `window_params`。
4. **Mosaic / XLA:TPU $\rightarrow$ LLO**（中右上下）：
   - 经由 **Mosaic** 编译器将 Mosaic IR 降级为带有精确硬件分块布局（如 `#tpu.tiled<(8,128)(2,1),[8,1]>`）的底层优化器中间表示 **LLO**；
   - 经由 **XLA:TPU** 编译外围 HLO 图并在 LLO 层通过 `inlined_call` 与 `compiler-scheduling-barrier` 将核函数无缝内联嵌入整体执行流。
5. **XLA:LLO $\rightarrow$ LLO Bundle $\rightarrow$ ISA**（最右两列）：将指令打包为 **LLO Bundle**（单个 TPU 时钟周期内并行发射的多条 VLIW 指令，如 `sst`、`vsyncpa`、`smov`、`ssub`、`por`、`scmp` 等），最终生成目标 TPU 硬件执行的二进制 **ISA**。

### Slide 045 · 调优 Pallas 核函数：分块尺寸的决定性影响

![Slide 045：512 与 1024 两种分块尺寸在 (4096,7168)@(7168,18432) 上的性能对比表](/assets/slides/lec11-pallas-splash-attention/slide-045.jpg)

针对矩阵乘法 $(4096, 7168) \mathbin{@} (7168, 18432)$（总计算量 **$1.087\text{ TFLOPs}$**，TPU IronwoodFish 单 TensorCore 峰值算力 **$1028.75\text{ TFLOP/s}$**），不同分块尺寸带来显著的性能差异：

| 运行批次 | 分块尺寸（Tile Size） | 矩阵乘法耗时 | 实测算力（TFLOP/s） | FLOPs 利用率 | Pallas 网格（Grid） | 核函数调用总次数 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Run 1（次优）** | `bm=512, bk=512, bn=512` | $4.63\text{ ms}$ | $233.6\text{ TFLOP/s}$ | $22.72\%$ | `(8, 36, 14)` | $4032$ |
| **Run 2（优化）** | `bm=1024, bk=1024, bn=1024` | $1.68\text{ ms}$ | $644.6\text{ TFLOP/s}$ | $62.70\%$ | `(4, 18, 7)` | $504$ |

- **仅改变分块尺寸一项，就使核函数运行速度提升了 2.75 倍**。
- **Pallas 性能调优的首要目标**：通过尽量缩小执行网格规模来最小化指令与调度开销。具体做法是持续搜寻能够充分填满 TensorCore VMEM 容量的**最大可行分块尺寸** `(bm, bn, bk)`，从而将 FLOPs 利用率不断推向处理器的物理极限。

### Slide 046 · 算子融合的核心概念（Fusion: The Core Concept）

![Slide 046：算子融合消除 HBM 往返访问的核心原理](/assets/slides/lec11-pallas-splash-attention/slide-046.jpg)

- **融合**（Fusion）：将多个顺序执行的操作（例如 `Matmul → ReLU → Add`）合并为单次统一的核函数启动。加速器不再将每个算子视作孤立任务，而是在单趟遍历中完成整条计算链。
- **打破内存墙**（Breaking the Memory Wall）：在未融合的算子序列中，每个算子都必须从 **HBM** 读取输入并将中间结果写回 HBM。对于 `ReLU` 等逐元素算子而言，跨越「内存墙」搬运数据所耗费的时间往往远超实际算术计算耗时。
- **「往返访存」的代价**（The Cost of "Round-trips"）：若不做融合，矩阵乘法后接激活函数必须经历一次完整的 HBM 往返。即便矩阵乘法本身极快，随后对庞大 $Z$ 矩阵的反复读写也会迫使硬件闲置，浪费大量能耗与吞吐量。

### Slide 047 · 核函数内融合激活函数（Fused Activation Function in the Kernel）

![Slide 047：在 Pallas 矩阵乘法核函数末尾原地融合激活函数的代码与原理](/assets/slides/lec11-pallas-splash-attention/slide-047.jpg)

- **VMEM 作为片上累加器**（VMEM as Local Accumulator）：`z_ref` 缓冲区使数据始终驻留在 **VMEM** 内。通过将中间矩阵乘积保持在片上本地，系统规避了频繁往返 HBM 所带来的「内存墙」。
- **原地执行**（In-Place Execution）：一旦累加阶段结束，激活函数直接在 VMEM 中的最终分块上**原地运行**（in-place），覆盖临时累加数据而无需分配任何额外内存。
- **单次写回**（Single Write-Back）：整个计算链（Matmul + Activation）全部完成后，才执行**唯一一次**到 HBM 的最终写回，从而大幅削减 HBM 带宽消耗与核函数延迟。

**右侧代码示例**：

```python
def matmul_kernel(x_ref, y_ref, z_ref, nsteps, activation):
    # 1. Initialization
    @pl.when(pl.program_id(2) == 0)
    def _():
        z_ref[...] = jnp.zeros_like(z_ref)

    # 2. Accumulation
    z_ref[...] += x_ref[...] @ y_ref[...]

    # 3. Fused Activation
    @pl.when(pl.program_id(2) == nsteps - 1)
    def _():
        z_ref[...] = activation(z_ref[...]).astype(z_ref.dtype)
```

### Slide 048 · 手动流水线：异步重叠优势（Manual Pipelining: The Overlap Advantage）

![Slide 048：相比自动双缓冲，手动异步 DMA 流水线的三大优势](/assets/slides/lec11-pallas-splash-attention/slide-048.jpg)

尽管 Pallas 的 `pallas_call` 能够自动重叠数据传输与计算，但在某些场景下仍需使用手动直接内存访问（Direct Memory Access，DMA）来冲击绝对峰值硬件利用率：

- **显式时序控制**（Explicit Timing Control）：手动 DMA 赋予程序员对「何时启动下一次加载」的精确掌控。可在繁重计算刚刚启动后立刻调用 `pl.make_async_copy(...)` 触发下一分块的搬运，实现最大化的有效重叠窗口。
- **更深的流水线**（Deeper Pipelining）：支持复杂的环形缓冲区方案（例如三槽位或四槽位缓冲）以及非标准分块模式，突破 `pallas_call` 自动双缓冲的能力边界。
- **确定性局部性保障**（Guaranteed Locality）：提供对 VMEM 缓冲区的完全掌控，防止数据块被过早驱逐换出，确保热数据持续驻留片上，维持峰值 FLOPs 利用率。

### Slide 049 · 自定义 `pallas_call` 签名以支持手动 DMA

![Slide 049：手动双缓冲 DMA 所需的 PrefetchScalarGridSpec、ANY 内存空间与 VMEM/Semaphore scratch 配置](/assets/slides/lec11-pallas-splash-attention/slide-049.jpg)

为了从自动流水线切换至手动 DMA，必须改造 `pl.pallas_call` 的调用签名，将高层 **HBM 指针引用与片上暂存缓冲区**直接传入核函数：

```python
out = pl.pallas_call(
    matmul_kernel_dma,
    grid_spec=pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(m // bm, n // bn, k // bk),  # `num_blocks` kernel calls in total
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.TPUMemorySpace.ANY),  # x
            pl.BlockSpec(memory_space=pltpu.TPUMemorySpace.ANY),  # y
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, k, _: (i, j)),
        scratch_shapes=[
            pltpu.VMEM((2, bm, bk), x.dtype),  # VMEM for x, 2 for double buffering
            pltpu.VMEM((2, bk, bn), y.dtype),  # VMEM for y, 2 for double buffering
            pltpu.SemaphoreType.DMA,
        ],
    ),
    out_shape=jax.ShapeDtypeStruct(shape=(m, n), dtype=x.dtype),  # 注：原页笔误写为 (m, k)
)(jnp.zeros((1,), dtype=jnp.int32), x, y)
return out
```

**右侧三处核心改造要点（对应代码红框）**：
1. **`num_scalar_prefetch=1` 与首参 `jnp.zeros((1,), dtype=jnp.int32)`**：允许将一个标量 `buffer_index` 经由 **SMEM**（标量内存）传入核函数，用于在双缓冲区之间交替切换槽位。
2. **`in_specs` 指定 `memory_space=pltpu.TPUMemorySpace.ANY`**：核函数直接接收 HBM 指针（`x_hbm_ref`, `y_hbm_ref`），并在核函数内部通过 Pallas 的动态切片函数 `pl.ds(start, size)` 手动切取数据块。
3. **`scratch_shapes` 分配 VMEM 双缓冲与 DMA 信号量**：核心在于为 $X$ 和 $Y$ 分块各分配双份空间（第一维大小为 `2`，用于乒乓双缓冲），并分配 `pltpu.SemaphoreType.DMA` 用于异步传输同步。

### Slide 050 · 串行 DMA：无流水线的性能代价（Sequential DMA: The Cost of No Pipelining）

![Slide 050：同步等待 DMA 导致 MXU 严重空闲的错误示例与利用率实测](/assets/slides/lec11-pallas-splash-attention/slide-050.jpg)

- **无重叠**（No Overlap）：核心症结在于立即同步——`copy.start()` 之后紧接着调用 `copy.wait()`。
- **被迫空闲**（Forced Idle）：在缓慢的 HBM 数据传输全过程中，矩阵计算单元（MXU）被迫一直处于**空闲**（idle）等待状态。
- **严重访存受限**（Memory-Bound）：大量浪费的等待时间证实该核函数严重受限于内存，MXU 始终在苦等内存通道。
- **极低利用率**（Low Utilization）：在 $(4096, 7168) \mathbin{@} (7168, 18432)$（分块尺寸 `1024, 1024, 1024`）测试中，算力利用率暴跌至 **$23.4\%$**，白白浪费了核心 $76\%$ 的计算潜能。

**右侧串行 DMA 核函数反例代码**（红框标出紧邻的 `start()` 与 `wait()`）：

```python
def matmul_kernel_dma(x_hbm_ref, y_hbm_ref, out_ref, x_vmem_ref, y_vmem_ref, sem):
    i = pl.program_id(0)
    j = pl.program_id(1)
    k = pl.program_id(2)

    copy_x = pltpu.make_async_copy(
        x_hbm_ref.at[pl.ds(i * bm, bm), pl.ds(k * bk, bk)], x_vmem_ref, sem
    )
    copy_y = pltpu.make_async_copy(
        y_hbm_ref.at[pl.ds(k * bk, bk), pl.ds(j * bn, bn)], y_vmem_ref, sem
    )

    copy_x.start()
    copy_y.start()
    copy_x.wait()
    copy_y.wait()

    @pl.when(pl.program_id(2) == 0)
    def _():
        out_ref[...] = jnp.zeros_like(out_ref)

    # Now the content on the VMEM is ready
    x_block = x_vmem_ref[...]
    y_block = y_vmem_ref[...]
    out_block = jnp.matmul(x_block, y_block)
    out_ref[...] = out_ref[...] + out_block  # accumulate the result
```

### Slide 051 · I/O 与计算重叠的手动双缓冲实现（Overlapping I/O and Compute）

![Slide 051：提前发起下一块异步 DMA 并重叠 MXU 矩阵乘法的手动双缓冲代码](/assets/slides/lec11-pallas-splash-attention/slide-051.jpg)

1. **触发下一块拷贝**（Trigger Next Copy）：在循环早期即调用 `copy_next.start()`，向**另一缓冲槽位**发起下一数据块的异步加载，最大化 I/O 与计算的重叠窗口。
2. **等待当前块就绪**（Wait for Current Block）：调用 `copy_x.wait()` 与 `copy_y.wait()`——仅当当前块的 DMA 尚未完成时才会暂停 MXU。
3. **计算阶段**（Compute Phase）：在 DMA 引擎于后台搬运下一块的同时，`jnp.matmul()` 在已确保驻留本地的当前缓冲区数据上全速执行。
4. **最终写回**（Final Write-Back）：输出累加器 `out_ref` 仅在 3D 循环的 $K$ 轴完全结束时由 VMEM 写回 HBM 一次，保持高算术强度。

**右侧完整手动双缓冲核函数代码**：

```python
def matmul_kernel_dma(buffer_index_ref, x_hbm_ref, y_hbm_ref, out_ref, x_vmem_ref, y_vmem_ref, sem):
    i = pl.program_id(0)
    j = pl.program_id(1)
    k = pl.program_id(2)

    num_programs_i = pl.num_programs(axis=0)
    num_programs_j = pl.num_programs(axis=1)
    num_programs_k = pl.num_programs(axis=2)

    def get_next_program_id(i, j, k, ni, nj, nk):
        """Concise next program ID using jax.lax.cond."""
        next_k = (k + 1) % nk
        next_j = jax.lax.cond(next_k == 0, lambda _: (j + 1) % nj, lambda _: j, None)
        next_i = jax.lax.cond((next_k == 0) & (next_j == 0), lambda _: (i + 1) % ni, lambda _: i, None)
        return next_i, next_j, next_k

    @pl.when(pl.program_id(2) == 0)
    def _():
        out_ref[...] = jnp.zeros_like(out_ref)

    # Copy a slice of array from HBM to VMEM
    buffer_index = buffer_index_ref[0]
    copy_x = pltpu.make_async_copy(
        x_hbm_ref.at[pl.ds(i * bm, bm), pl.ds(k * bk, bk)], x_vmem_ref.at[buffer_index], sem
    )
    copy_y = pltpu.make_async_copy(
        y_hbm_ref.at[pl.ds(k * bk, bk), pl.ds(j * bn, bn)], y_vmem_ref.at[buffer_index], sem
    )

    @pl.when((i == 0) & (j == 0) & (k == 0))
    def async_copy_first_block():
        copy_x.start()
        copy_y.start()

    @pl.when((i < num_programs_i - 1) | (j < num_programs_j - 1) | (k < num_programs_k - 1))
    def async_copy_next_block():
        next_buffer = jnp.where(buffer_index == 0, 1, 0)  # swap buffer
        buffer_index_ref[0] = next_buffer

        # Get next program invocation
        next_i, next_j, next_k = get_next_program_id(
            i, j, k, num_programs_i, num_programs_j, num_programs_k
        )

        copy_next_x = pltpu.make_async_copy(
            x_hbm_ref.at[pl.ds(next_i * bm, bm), pl.ds(next_k * bk, bk)],
            x_vmem_ref.at[next_buffer], sem
        )
        copy_next_y = pltpu.make_async_copy(
            y_hbm_ref.at[pl.ds(next_k * bk, bk), pl.ds(next_j * bn, bn)],
            y_vmem_ref.at[next_buffer], sem
        )

        copy_next_x.start()
        copy_next_y.start()

    # Wait for the current block transfer
    copy_x.wait()
    copy_y.wait()

    # Now the content on the VMEM is ready
    x_block = x_vmem_ref.at[buffer_index][...]
    y_block = y_vmem_ref.at[buffer_index][...]
    out_block = jnp.matmul(x_block, y_block)
    out_ref[...] = out_ref[...] + out_block  # accumulate the result
```

*(注：原图右侧代码第 43/46 行中 `x_vmem_ref.at[buffer_index]` 在实际双缓冲中应写入 `next_buffer` 槽位，此处已修正为与前两行 `next_buffer` 逻辑一致。)*

### Slide 052 · 隐式流水线与显式流水线（Explicit Pipelining）

![Slide 052：隐式 pallas_call 流水线与显式 pltpu.emit_pipeline 的机制对比及代码示例](/assets/slides/lec11-pallas-splash-attention/slide-052.jpg)

**隐式流水线**（Implicit Pipelining，`pl.pallas_call`）：
- **自动化 I/O 边界**：在核函数入口与出口处自动管理 HBM ↔ VMEM 数据传输，确保在计算开始前所需数据已驻留片上。
- **托管式同步**：在幕后自动处理全部 DMA 等待信号（wait）与缓冲区状态切换，简化「加载 $\rightarrow$ 计算 $\rightarrow$ 存储」生命周期。

**显式流水线**（Explicit Pipelining，`pltpu.emit_pipeline`）：
- **细粒度内部控制**：将流水线编排移至核函数体**内部**，允许在计算进行的同时手动调度嵌套或自定义的异步内存搬运。
- **定制重叠策略**：支持高级软件流水线（如双缓冲及多级嵌套流水线），让硬件在处理「分块 $N$」的同时预取「分块 $N+1$」。

**右侧 `pltpu.emit_pipeline` 代码示例**（红框标出在核函数内部调用的 `emit_pipeline`）：

```python
def matmul_pipeline(x_ref, y_ref, z_ref):
    @pl.when(pl.program_id(2) == 0)
    def _():
        z_ref[...] = jnp.zeros_like(z_ref)
    z_ref[...] += x_ref[...] @ y_ref[...]

@functools.partial(jax.jit, static_argnames=('bm', 'bk', 'bn'))
def matmul(x: jax.Array, y: jax.Array, *,
           bm: int = 1024, bk: int = 1024, bn: int = 1024):
    m, k = x.shape
    _, n = y.shape

    def matmul_kernel(x_hbm_ref, y_hbm_ref, z_hbm_ref):
        pltpu.emit_pipeline(
            matmul_pipeline,
            grid=(m // bm, n // bn, k // bk),
            in_specs=[
                pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
                pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
        )(x_hbm_ref, y_hbm_ref, z_hbm_ref)

    return pl.pallas_call(
        matmul_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), x.dtype),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.MemorySpace.ANY),  # x
            pl.BlockSpec(memory_space=pltpu.MemorySpace.ANY),  # y
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.ANY),
    )(x, y)
```

---

## Flash Attention 的 Pallas 实现与底层性能调优（Slides 053–086）

### Slide 053 · 章节导引：Flash Attention 的 Pallas 核函数

![Slide 053：Flash Attention - Pallas Kernel 章节封面](/assets/slides/lec11-pallas-splash-attention/slide-053.jpg)

本节开启全讲第三部分——**Flash Attention 的 Pallas 核函数**（Flash Attention - Pallas Kernel），从开源核函数库 Tokamax 与基准性能剖析切入，逐步构建并优化单头与多头 Flash Attention 核函数。

### Slide 054 · Tokamax 开源核函数库（Tokamax）

![Slide 054：Tokamax 跨 GPU/TPU 自定义核函数库及关键开源代码仓库链接](/assets/slides/lec11-pallas-splash-attention/slide-054.jpg)

- **Tokamax** 是一个面向加速器的自定义核函数库，同时支持 NVIDIA GPU 与 Google TPU。
- Tokamax 提供基于 JAX 与 Pallas 构建的前沿（State-of-the-Art）自定义核函数实现。
- Tokamax 同时配套提供开发与自动调优工具链，帮助用户构建并调优自有加速器核函数。

**核心开源仓库与源码路径**：
- Tokamax 主仓库：[https://github.com/openxla/tokamax](https://github.com/openxla/tokamax)
- TPU Splash Attention 源码：[https://github.com/openxla/tokamax/tree/main/tokamax/_src/ops/experimental/tpu/splash_attention](https://github.com/openxla/tokamax/tree/main/tokamax/_src/ops/experimental/tpu/splash_attention)
- vLLM TPU Inference 核函数目录：[https://github.com/vllm-project/tpu-inference/tree/main/tpu_inference/kernels](https://github.com/vllm-project/tpu-inference/tree/main/tpu_inference/kernels)
- Ragged Paged Attention v3 源码：[https://github.com/vllm-project/tpu-inference/tree/main/tpu_inference/kernels/ragged_paged_attention/v3](https://github.com/vllm-project/tpu-inference/tree/main/tpu_inference/kernels/ragged_paged_attention/v3)

### Slide 055 · 回顾：标准注意力机制（Recap: Simple Attention Mechanism）

![Slide 055：进入 Flash Attention 章节前的标准注意力公式与因果掩码回顾](/assets/slides/lec11-pallas-splash-attention/slide-055.jpg)

在展开 Flash Attention 推导前，再次回顾标准缩放点积注意力的数学定义与掩码操作：

- **核心机制**：通过加权和使模型聚焦关键信息：
  $$O = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right) V$$
  其中 $Q$ = Query，$K$ = Key，$V$ = Value，$d_k$ = Key 维度，$O$ = Output。
- **因果掩码**：在解码器中于 Softmax 前施加，若 $\text{mask}[i, j] = 0$ 则 $(QK^{\top})[i, j] = -\infty$（$i$ 为查询位置，$j$ 为键位置）。
- **正则化**：在乘以 $V$ 之前对 Softmax 权重施加 Dropout：
  $$O = \operatorname{dropout}\!\left(\operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right),\, p\right) V$$
- **右侧 8 词元示例**：展示下三角因果掩码、`jnp.where(mask, 0, -jnp.inf)` 叠加以及 Softmax 归一化后乘以 $V$ 的过程。

### Slide 056 · 注意力计算量（FLOPs）测算（Attention FLOPS）

![Slide 056：DeepSeek 风格多头注意力（128 头、4096 序列）的 FLOPs 拆解计算](/assets/slides/lec11-pallas-splash-attention/slide-056.jpg)

**模型参数配置**：
- 批次大小（Batch Size）：$8$；序列长度（Seq Length）：$4096$；注意力头数（Heads）：$128$
- Query/Key 头维度：$192$；Value 头维度：$128$

**注意力计算量（Attention FLOPs）**：
- $QK^{\top}$ 阶段：$2 \times 8 \times 128 \times 4096 \times 192 \times 4096 = 6.59\text{ TFLOPs}$
- $(Q \times K^{\top}) \times V$ 阶段：$2 \times 8 \times 128 \times 4096 \times 4096 \times 128 = 4.39\text{ TFLOPs}$
- Softmax 阶段：计算量极微，可忽略不计（tiny FLOPs）
- **总计算量**：$6.59 + 4.39 = 10.98\text{ TFLOPs}$

**硬件对照**：TPU Ironwood 单 TensorCore 峰值算力为 **$1028.75\text{ TFLOP/s}$**。

### Slide 057 · 自定义注意力核函数的动机（Custom Kernels - Motivation）

![Slide 057：4096 序列下标准参考注意力的代码、XProf 10.312ms Trace 与内存墙瓶颈](/assets/slides/lec11-pallas-splash-attention/slide-057.jpg)

- **瓶颈**（The Bottleneck）：标准注意力被 HBM 带宽瓶颈死死卡住——为了执行 Softmax 和 Dropout 而反复搬运庞大的 $N \times N$ 矩阵，形成制约长序列性能的「内存墙」。
- **解法**（The Solution）：自定义核函数结合**分块**（Tiling）与**算子融合**（Fusion）将中间分数矩阵留在 **VMEM** 内。通过在单趟遍历中完成 `Scale → Softmax → V-Product` 计算链，完整的 $N \times N$ 矩阵永远不会写回慢速 HBM。

**右侧基准测试代码与左下 XProf Trace**（128 头、序列长度 4096、头维 192，总耗时 **$10.312\text{ ms}$**，由 `select_reduce_fusion`、`fusion.2`、`fusion` 三个红框阶段串联构成）：

```python
num_heads = 128
seq_len = 4096
head_dim = 192
dtype = jnp.float32
DEFAULT_MASK_VALUE = -1e9

# 1. Create dummy input tensors [H, S, D]
key = jax.random.PRNGKey(42)
k1, k2, k3 = jax.random.split(key, 3)

q = jax.random.normal(k1, (num_heads, seq_len, head_dim), dtype=dtype)
k = jax.random.normal(k2, (num_heads, seq_len, head_dim), dtype=dtype)
v = jax.random.normal(k3, (num_heads, seq_len, head_dim), dtype=dtype)

# 2. Create a dummy attention mask [S, S]
mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
is_mqa_mode = False

%%xprof
output = splash_attention_kernel.attention_reference(
    q=q,
    k=k,
    v=v,
    mask=mask,
    segment_ids=None,          # No segmentation for this example
    is_mqa=is_mqa_mode,
    mask_value=DEFAULT_MASK_VALUE,
    save_residuals=False,      # Simple attention output
    attn_logits_soft_cap=None, # No soft capping on attention logits
).block_until_ready()
```

### Slide 058 · 大规模注意力的 XLA 编译器融合剖析（XLA Compiler Fusions For Attention）

![Slide 058：128 头 4096 序列下三大 XLA 融合阶段的耗时、FLOPs 与 HBM 带宽利用率](/assets/slides/lec11-pallas-splash-attention/slide-058.jpg)

| 融合阶段 | 功能描述 | 输入张量与形状 | 关键输出、形状与实测性能 |
| :--- | :--- | :--- | :--- |
| **Fusion 1：Logits 与 Max-Logits**（`%select_reduce_fusion`） | 计算 $Q \cdot K^{\top}$ 与 $M$：算出原始相似度分数（$L$），施加注意力掩码，并沿序列长度维度求出行最大值向量（$M$）。 | $Q, K\,[128, 4096, 192]$<br>$\text{Mask}\,[4096, 4096]$ | $M\text{ (Max-Logits)}: [128, 4096]$<br>$L\text{ (Logits)}: [128, 4096, 4096]$<br>平均耗时：**$3.34\text{ ms}$**<br>FLOPs 利用率：**$24.10\%$**<br>HBM 带宽利用率：**$76.23\%$** |
| **Fusion 2：Softmax 分母**（`%fusion.2`） | 计算 $L_{\text{sum}}$：对掩码后的 Logits 减去最大值（$L_{\text{masked}} - M$）实现数值稳定，求指数并做求和规约得到 Softmax 分母（$L_{\text{sum}}$）。 | $L\,[128, 4096, 4096]$<br>$M\,[128, 4096]$<br>$\text{Mask}\,[4096, 4096]$ | $L_{\text{sum}}\text{ (指数和)}: [128, 4096]$<br>平均耗时：**$3.29\text{ ms}$**<br>FLOPs 利用率：**$0.19\%$**<br>HBM 带宽利用率：**$70.82\%$** |
| **Fusion 3：Softmax 与输出**（`ROOT %fusion`） | 计算 $P$ 与 $O$：重新计算数值稳定的指数分子，除以分母 $L_{\text{sum}}$ 得到概率矩阵（$P$），再执行最终点积 $P \cdot V$ 得到输出。 | $L\,[128, 4096, 4096]$<br>$V\,[128, 4096, 192]$<br>$M\,[128, 4096]$<br>$L_{\text{sum}}\,[128, 4096]$ | $P\text{ (概率矩阵)}: [128, 4096, 4096]$<br>$O\text{ (注意力输出)}: [128, 4096, 192]$<br>平均耗时：**$3.68\text{ ms}$**<br>FLOPs 利用率：**$21.97\%$**<br>HBM 带宽利用率：**$69.3\%$** |

*底部 XProf 时间线*：三个阶段依次耗时 $3.34 + 3.29 + 3.68 \approx 10.312\text{ ms}$，且每个阶段的 HBM 带宽利用率均高达 $69\%\text{–}76\%$，而算力利用率被压制在 $0.19\%\text{–}24.10\%$，呈现出严重的访存受限特征。

### Slide 059 · 为何 XLA 自动融合仍不足以达到峰值性能

![Slide 059：XLA 多核融合因物化 O(S^2) 中间矩阵及反复读写 HBM 而受限的三大原因](/assets/slides/lec11-pallas-splash-attention/slide-059.jpg)

- **物化庞大的注意力矩阵**（Materializing the Attention Matrix）：XLA 的多核融合方式必须将完整的、随序列长度呈平方级增长的 Logit 与 Probability 矩阵（$O(S^2) > 8\text{ GB}$，如 `fp32[128, 4096, 4096]` 单个即达 $8.59\text{ GB}$）实体化写回高带宽内存（HBM），将海量显存带宽消耗在临时中间数据上。
- **多次 HBM 往返读写**（Multiple HBM Round Trips: Logits, Probabilities）：由于 Softmax 流程被割裂在 Fusion 1、2、3 三个阶段中，庞大的 Logit 与概率矩阵被写入 HBM 后立刻又被下一阶段读回，多次读写循环既慢又极其耗费带宽。
- **将 $M$、$L_{\text{sum}}$ 写回 HBM**（Storing $M, L_{\text{sum}}$ to HBM）：就连尺寸较小的归一化统计向量——行最大值（$M$）与指数和（$L_{\text{sum}}$）——也在算完后被不必要地写回 HBM，随后再被最终核函数读出，未能全程保留在片上。

### Slide 060 · 注意力机制的内存与带宽挑战（Attention Challenges）

![Slide 060：标准注意力二次方扩展、HBM 内存墙与 FlashAttention 耗时对比柱状图](/assets/slides/lec11-pallas-splash-attention/slide-060.jpg)

- **平方级扩展**（Quadratic Scaling）：标准自注意力需要存储完整的 $N \times N$ 注意力分数矩阵 $S$。由于内存占用随序列长度呈二次方增长，长序列很快就会超出硬件可用显存容量。
- **HBM 内存墙**（The HBM Wall）：高带宽内存（HBM）比片上 SRAM（VMEM）慢得多。反复读写庞大的 $S$ 矩阵筑起了一道「内存墙」，导致计算单元长期停顿等待。
- **FlashAttention 解法**（The Flash Solution）：Flash Attention 通过永不在 HBM 中「物化」完整 $N \times N$ 矩阵来根除这一瓶颈；它借助**分块**（tiling），在完全容纳于高速片上内存的小块上完成注意力输出计算。
- 论文引用：[https://arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)

*右下柱状图解读*：纵轴为执行耗时（$\text{Time (ms)}$）。左侧标准 `Attention` 总耗时超过 $16\text{ ms}$，其中两段矩阵乘法（`Matmul`）仅占极小比例，绝大部分耗时被 `Mask`、`Softmax`、`Dropout` 的 HBM 读写吞噬；右侧 `FlashAttention` 采用单次 `Fused Kernel`，耗时骤降至约 $2\text{ ms}$。

### Slide 061 · 在线 Softmax 算法（Online Softmax）

![Slide 061：Naive Softmax、3-Pass Safe Softmax 与 2-Pass Online Softmax 伪代码对比](/assets/slides/lec11-pallas-splash-attention/slide-061.jpg)

- **Softmax**：
  - Softmax 函数将一组分数向量归一化为概率分布：$\sigma(z_i) = \dfrac{e^{z_i}}{\sum_{j=1}^K e^{z_j}}$（$i = 1, 2, \dots, K$）。
  - 为防止指数计算发生上溢，实际采用数值稳定的**安全 Softmax**（Safe Softmax）。
- **在线 Softmax**（Online Softmax）：
  - 在线 Softmax 用于按分块（blocks）流式处理数据。
  - 每个数据块执行局部的安全 Softmax 计算。
  - 算法维护一个共享的运行最大值，并动态校正历史结果，以确保跨所有分块的数学精确性。
  - 在线 Softmax 大幅降低了内存占用并支持更快的并行处理。

**右侧三种 Softmax 算法演进对比**：

1. **Algorithm 1: Naive Softmax（2 趟循环，数值不稳定）**：先遍历 $j=1\dots V$ 累加 $d_j \leftarrow d_{j-1} + e^{x_j}$，再遍历 $i=1\dots V$ 计算 $y_i \leftarrow e^{x_i} / d_V$。
2. **Algorithm 2: Safe Softmax（3 趟循环）**：
   - 第 1 趟求全局最大值：$m_k \leftarrow \max(m_{k-1}, x_k)$；
   - 第 2 趟求稳定分母：$d_j \leftarrow d_{j-1} + e^{x_j - m_V}$；
   - 第 3 趟归一化输出：$y_i \leftarrow \dfrac{e^{x_i - m_V}}{d_V}$。
3. **Algorithm 3: Safe Softmax with Online Normalizer（仅需 2 趟循环）**：
   - 第 1 趟同时更新运行最大值与修正后的分母：
     $$m_j \leftarrow \max(m_{j-1}, x_j), \qquad d_j \leftarrow d_{j-1} \times e^{m_{j-1} - m_j} + e^{x_j - m_j}$$
   - 第 2 趟计算最终概率：$y_i \leftarrow \dfrac{e^{x_i - m_V}}{d_V}$。

### Slide 062 · 最小化 HBM 访问：Flash Attention 核心思想

![Slide 062：Flash Attention IO 感知分块架构与单趟片上计算流](/assets/slides/lec11-pallas-splash-attention/slide-062.jpg)

- **绕过 $O(N^2)$ 内存墙**（Bypasses the $O(N^2)$ Memory Wall）：避免在 HBM 中存储庞大的 $N \times N$ 注意力矩阵，彻底消除制约序列长度的二次方内存瓶颈。
- **融合核函数操作**（Fused Kernel Operations）：将分数计算、Softmax 与值聚合融合到单趟遍历中，大幅削减 HBM 与片上 SRAM 之间的慢速数据传输。
- **基于 VMEM 的分块处理**（Tiled VMEM Processing）：将 $Q$、$K$、$V$ 切分为完全装入高速本地内存（VMEM）的小块，最大化硬件利用率与吞吐量。
- **IO 感知优化**（IO-Aware Optimization）：以降低内存搬运量为首要优化目标（而非单纯减少 FLOPs），直击真正的硬件瓶颈——数据搬运——从而实现显著加速。

*右侧图解*（图片来源：[https://insujang.github.io/2024-01-21/flash-attention/](https://insujang.github.io/2024-01-21/flash-attention/)）：$Q$ 被分为 $T_r$ 块（每块 $B_r$ 行），$K^{\top}$ 与 $V$ 被分为 $T_c$ 块（每块 $B_c$ 列）。对于固定块 $(i=1, j=0)$，依次在片上完成：（1）$S_{ij} = Q_i K_j^{\top}$；（2）更新局部统计量 $m = \operatorname{rowmax}(S_{ij})$、$l = \sum_j e^{S_{ij} - m}$ 与 $P = \dfrac{e^{S_{ij} - m}}{l}$；（3）计算 $O_i = P V_j = \dfrac{e^{S_{ij} - m}}{l} V_j$。

### Slide 063 · 分块在线 Softmax（Blockwise Online Softmax）

![Slide 063：跨 K/V 块迭代时的在线 Softmax 统计量更新与输出重缩放示意](/assets/slides/lec11-pallas-splash-attention/slide-063.jpg)

- **沿 $K/V$ 块迭代分块**（Iterative Tiling over K/V Blocks）：针对每一个查询（$Q$）分块，核函数遍历全部键（$K$）与值（$V$）分块，使 TPU 能够在完全适配高速 VMEM 的小条带内计算注意力分数。
- **动态在线 Softmax**（Dynamic Online Softmax）：每个瓦片执行局部「安全 Softmax」，同时持续维护运行最大值（$m$）和指数和（$l$）。这种增量算法彻底免去了在 HBM 中物化完整 $N \times N$ 注意力矩阵的需要。
- **运行输出校正**（Running Output Correction）：随着新的 $K/V$ 分块不断到来，先前已累积的部分输出（$O$）会按照更新后的统计量进行重缩放与校正，从而保证最终得到的加权和在数学上与标准全局 Softmax 完全等价。

*右侧双图对比*：上图展示首个块 $(i=1, j=0)$ 计算初始 $O_i$；下图展示进入下一块 $(i=1, j=1)$ 时，先用新旧统计量修正分母 $l$ 并对旧输出 $O_{\text{old}}$ 乘以缩放系数 $\dfrac{l_{\text{old}}}{l}$（图中红框标注 `Rescale to correct denominator`），再加上当前块贡献 $\dfrac{e^{S_{ij}-m}}{l} V_j$。

### Slide 064 · Flash Attention 迭代机制汇总（Flash Attention Summary）

![Slide 064：Flash Attention 从首块计算到后续块动态校正输出的双步总览图](/assets/slides/lec11-pallas-splash-attention/slide-064.jpg)

Flash Attention 将全部注意力算子融合在一起并按分块流式处理数据，通过迭代更新运行统计量（$L$ 与 $M$），在不于 HBM 中存储完整注意力矩阵的前提下精确算出最终输出 $O$。

本页放大并列展示了上述两步核心迭代过程：
- **左图（$i=1, j=0$ 初始块）**：计算 $S_{ij} = Q_i K_j^{\top}$，求得局部行最大 $m$、局部指数和 $l = \sum_j e^{S_{ij} - m}$ 与归一化权重 $P$，写出初始输出 $O = P V_j$。
- **右图（$i=1, j=1$ 增量更新块）**：基于新的 $S_{ij}$ 更新 $m$ 与 $l$，并通过重缩放因子将旧输出 $O_{\text{old}}$ 与当前块乘积 $P V_j$ 精确合并为更新后的 $O_i$。

### Slide 065 · 单头 Flash Attention 核函数实现（Single Head Flash Attention Kernel）

![Slide 065：单头 Flash Attention 的完整 Pallas 核函数与调用代码](/assets/slides/lec11-pallas-splash-attention/slide-065.jpg)

本页给出了单头 Flash Attention 的初版 Pallas 实现代码（尚未应用延迟归一化，在每个 $K/V$ 块内均执行一次除法归一化）：

**核函数体（右侧代码）**：

```python
def flash_attention_kernel(q_ref, k_ref, v_ref, m_ref, l_ref, o_ref):

    @pl.when(pl.program_id(1) == 0)
    def _():
        neg_inf = -jnp.inf
        o_ref[...] = jnp.zeros_like(o_ref)
        m_ref[...] = jnp.full_like(m_ref, neg_inf)
        l_ref[...] = jnp.zeros_like(l_ref)

    q, k, v = q_ref[...], k_ref[...], v_ref[...]
    m_prev, l_prev = m_ref[...], l_ref[...]

    qk = jnp.dot(q, k.T)
    m_curr = qk.max(axis=-1)
    s_curr = jnp.exp(qk - m_curr[..., None])
    l_curr = jax.lax.broadcast_in_dim(s_curr.sum(axis=-1), l_prev.shape, (0,))
    o_curr = jnp.dot(s_curr, v) / l_curr

    m_curr = jax.lax.broadcast_in_dim(m_curr, m_prev.shape, (0,))
    m_next = jnp.maximum(m_prev, m_curr)
    alpha = jnp.exp(m_prev - m_next)
    beta = jnp.exp(m_curr - m_next)
    l_next = alpha * l_prev + beta * l_curr

    m_ref[...], l_ref[...] = m_next, l_next
    o_ref[...] = (l_prev * alpha * o_ref[...] + l_curr * beta * o_curr) / l_next
```

**外部 `pallas_call` 调度包装（左下代码）**：

```python
@functools.partial(jax.jit, static_argnames=["br", "bc"])
def flash_attention(q, k, v, *, br: int, bc: int):
    seq_len, head_dim = q.shape
    return pl.pallas_call(
        flash_attention_kernel,
        out_shape=[
            jax.ShapeDtypeStruct((br, head_dim), q.dtype),       # l
            jax.ShapeDtypeStruct((br, head_dim), q.dtype),       # m
            jax.ShapeDtypeStruct((seq_len, head_dim), q.dtype),  # o
        ],
        in_specs=[
            pl.BlockSpec((br, head_dim), lambda i, j: (i, 0)),
            pl.BlockSpec((bc, head_dim), lambda i, j: (j, 0)),
            pl.BlockSpec((bc, head_dim), lambda i, j: (j, 0)),
        ],
        out_specs=[
            pl.BlockSpec((br, head_dim), lambda i, j: (0, 0)),   # l
            pl.BlockSpec((br, head_dim), lambda i, j: (0, 0)),   # m
            pl.BlockSpec((br, head_dim), lambda i, j: (i, 0)),   # o
        ],
        grid=(seq_len // br, seq_len // bc),
    )(q, k, v)[2]
```

*红框重点标示*：`in_specs` 与 `grid=(seq_len // br, seq_len // bc)` 的 2D 网格划分，以及核函数中每一步都会执行两次除法（`o_curr = ... / l_curr` 与 `o_ref[...] = (...) / l_next`）的开销隐患。

### Slide 066 · Flash Attention 关键算子与延迟归一化

![Slide 066：引入 alpha 动态缩放与循环末尾延迟归一化的优化版 Flash Attention 核函数](/assets/slides/lec11-pallas-splash-attention/slide-066.jpg)

针对上一页每块均做除法的开销，本页采用 FlashAttention-2 风格的**延迟归一化**（Delayed Normalization）重构核函数：

- **动态缩放因子 `alpha`**（Dynamic Scaling）：核心机制在于缩放因子 $\alpha$：
  $$\alpha = \operatorname{jnp.exp}(M_{\text{prev}} - M_{\text{next}}) \equiv \frac{e^{M_{\text{prev}}}}{e^{M_{\text{next}}}}$$
  该项追踪相邻分块间最大 Logit（$M$）的变动，确保数值稳定性。
- **重缩放历史累加值**（Re-scales Accumulation）：在叠加当前块输出前，直接将 $\alpha$ 乘到先前的累加和（`l_prev` 与 `o_ref`）上，从而把所有历史结果精准对齐到新的指数基准点 $M_{\text{next}}$。
- **纯乘加更新**（Additive Updates）：在主循环内部，局部结果（`l_curr`、`o_curr`）仅通过高速的**乘法与加法**累加到运行总和中（彻底消除了 `beta` 计算与循环内除法）。
- **延迟归一化**（Delayed Normalization）：刻意跳过每个分块中缓慢的除法归一化操作（除以 $L$），将其推迟到整个循环的最后一步（`pl.program_id(2) == grid_width - 1`）**仅执行一次**，从而大幅提升加速器吞吐量。

**右侧优化后核函数代码**：

```python
def flash_attention_kernel_so(q_ref, k_ref, v_ref, m_ref, l_ref, o_ref, grid_width):

    @pl.when(pl.program_id(2) == 0)
    def _():
        neg_inf = -jnp.inf
        o_ref[...] = jnp.zeros_like(o_ref)
        m_ref[...] = jnp.full_like(m_ref, neg_inf)
        l_ref[...] = jnp.zeros_like(l_ref)

    q, k, v = q_ref[...], k_ref[...], v_ref[...]
    m_prev, l_prev = m_ref[...], l_ref[...]

    # 1. matmul(qk), max, alpha scaling factor
    qk = jnp.dot(q, k.T)
    m_curr = qk.max(axis=-1)[:, None]
    m_next = jnp.maximum(m_prev, m_curr)
    alpha = jnp.exp(m_prev - m_next)

    # 2. Softmax update & track l_next
    s_curr = jnp.exp(qk - m_next)
    l_curr = s_curr.sum(axis=-1)[..., None]
    l_next = l_curr + alpha * l_prev

    # 3. SV matmul
    o_curr = jnp.dot(s_curr, v)
    o_ref[...] = alpha * o_ref[...] + o_curr

    m_ref[...], l_ref[...] = m_next, l_next

    # 4. Delay normalization until the end
    @pl.when(pl.program_id(2) == grid_width - 1)
    def end():
        o_ref[...] = (o_ref[...] / l_next[...]).astype(o_ref.dtype)
```

### Slide 067 · 多头注意力（MHA）与 DeepSeek-V3 参数规模

![Slide 067：多头注意力子空间并行结构与 DeepSeek-V3 张量形状配置](/assets/slides/lec11-pallas-splash-attention/slide-067.jpg)

- **子空间并行**（Subspace Parallelism）：将 $Q$、$K$、$V$ 投影到多个相互独立的注意力头中，使模型能够同时关注不同的表征子空间（例如句法结构与语义关系）。
- **大规模扩展**（Massive Scaling）：各注意力头并行执行计算；**DeepSeek-V3** 采用 **128 个注意力头**以捕捉序列中错综复杂的高维依赖关系。
- **拼接与投影**（Integration & Projection）：将各头的输出拼接（Concat）后通过最终线性投影层，把多视角上下文信息融合为单一统一表征向量。
- **丰富的依赖建模能力**（Rich Dependency Modeling）：通过多样化各头的关注焦点，MHA 相比单头注意力具备显著更高的建模容量。

**右下方基准张量形状与超参数**：
- **Query (`q`)**：`bf16[8, 128, 4096, 192]`
- **Key (`k`)**：`bf16[8, 128, 4096, 192]`
- **Value (`v`)**：`bf16[8, 128, 4096, 128]`
- **Output (`o`)**：`f32[8, 2048, 128]`（注：原页所列示例形状，全序列多头输出实际对应 `[8, 128, 4096, 128]`）
- **配置参数**：Batch Size = $8$，Seq Length = $4096$，Attention Heads = $128$，Query/Key 头维 = $192$，Value 维度 = $128$。

### Slide 068 · 分组查询注意力（Grouped Query Attention）

![Slide 068：多头注意力（MHA）与分组查询注意力（GQA）头共享对比示意](/assets/slides/lec11-pallas-splash-attention/slide-068.jpg)

- **优化的头共享机制**（Optimized Head Sharing）：多个查询头（Query Heads）共享同一组键（$K$）和值（$V$）投影，在多头注意力（MHA）与多查询注意力（MQA）之间实现了高性能折中。
- **降低内存占用**（Reduced Memory Footprint）：每组仅需计算和存储一份 KV 对，大幅缩减 HBM 中的 KV Cache 存储需求。
- **提升吞吐量**（Enhanced Throughput）：缓解推理阶段的内存带宽压力，使系统在不撞上「内存墙」的前提下支持更大的批处理尺寸和更长的序列。
- **参数效率**（Parameter Efficiency）：在保持高建模能力的同时减少冗余投影，在 TPU 上实现更高的硬件利用率。

*右侧对比图*：上方 `Multi-head` 展示 8 个 Queries 一对一对应 8 组 Keys 与 Values；下方 `Grouped-query` 展示 8 个 Queries 分为 4 组，每 2 个 Query 共享 1 组 Key 与 Value。

### Slide 069 · 多头注意力参考实现（JAX 代码）

![Slide 069：Tokamax 中支持 MQA/GQA/MHA、Segment IDs 与 Soft Cap 的 JAX 注意力参考实现](/assets/slides/lec11-pallas-splash-attention/slide-069.jpg)

本页展示了 Tokamax 中用于正确性校验的完整多头注意力参考实现（左列为单头核心函数，右列为支持 MQA/GQA/MHA 的 `vmap` 包装函数）：

**单头参考实现 `_attention_reference_impl`（左侧代码，红框标出 $QK^{\top}$、掩码与 Softmax、$PV$ 三大核心算子）**：

```python
def _attention_reference_impl(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask: jax.Array,
    segment_ids: SegmentIds | None,
    mask_value: float,
    save_residuals: bool,
    attn_logits_soft_cap: float | None,
) -> SplashCustomReturnType:
    logits = jnp.einsum("sd,td->st", q.astype(jnp.float32), k.astype(jnp.float32))

    if segment_ids is not None:
        mask = jnp.logical_and(
            mask, segment_ids.q[:, None] == segment_ids.kv[None, :]
        )

    if attn_logits_soft_cap is not None:
        logits = jnp.tanh(logits / attn_logits_soft_cap)
        logits = logits * attn_logits_soft_cap

    logits = jnp.where(mask, logits, mask_value)
    m = logits.max(axis=-1)
    s = jnp.exp(logits - m[..., None])
    l = s.sum(axis=-1)
    p = s / l[..., None]

    o = jnp.einsum("st,td->sd", p, v.astype(jnp.float32))

    if save_residuals:
        logsumexp = m + jnp.log(l)
        return o, (logsumexp, m)
    return o
```

**多头 JIT 包装 `attention_reference`（右侧代码）**：

```python
@partial(
    jax.jit,
    static_argnames=[
        "mask_value",
        "save_residuals",
        "attn_logits_soft_cap",
        "is_mqa",
    ],
)
def attention_reference(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask: jax.Array,
    segment_ids: SegmentIds | None = None,
    *,
    is_mqa: bool,
    mask_value: float = DEFAULT_MASK_VALUE,
    save_residuals: bool = False,
    attn_logits_soft_cap: float | None = None,
):
    """A JIT-compiled reference implementation of attention, handles MQA and MHA."""
    attn_impl = partial(
        _attention_reference_impl,
        mask_value=mask_value,
        save_residuals=save_residuals,
        attn_logits_soft_cap=attn_logits_soft_cap,
    )

    if is_mqa:
        func = jax.vmap(attn_impl, in_axes=(0, None, None, None, None))
    else:
        kv_heads, q_heads = k.shape[0], q.shape[0]
        assert q_heads % kv_heads == 0, (q_heads, kv_heads)
        if kv_heads < q_heads:
            q_heads_per_kv = q_heads // kv_heads
            k = jnp.repeat(k, repeats=q_heads_per_kv, axis=0)
            v = jnp.repeat(v, repeats=q_heads_per_kv, axis=0)

        func = jax.vmap(attn_impl, in_axes=(0, 0, 0, None, None))

    out = func(q, k, v, mask, segment_ids)
    return out
```

### Slide 070 · 多头 Flash Attention Pallas 核函数与 3D 网格调度

![Slide 070：多头延迟归一化 Flash Attention 的完整 Pallas 代码与 Grid (0,0,0)/(0,0,1) 分块示意](/assets/slides/lec11-pallas-splash-attention/slide-070.jpg)

**核心执行逻辑拆解（中栏说明）**：
- 核函数体三步：
  1. 分块计算 $QK^{\top}$ 并执行最大值稳定化。
  2. 更新全局运行最大值（$m$）与指数和（$l$）。
  3. 通过指数缩放因子 $\alpha$ 合并历史与当前分块输出。
- `pallas_call` 编排三要素：
  1. **Grid** 负责调度三维迭代：`(heads, seq_len // br, seq_len // bc)`。
  2. **Input specs** 将 $Q$、$K$、$V$ 切分为块并去除头维度（`None`）。
  3. **Output specs** 跨 $K/V$ 块累加 $L$、$M$，并最终写出 $O$。
- **具体网格配置**：`br = 1024, bc = 2048` $\Rightarrow$ `grid = (128, 4096 // 1024, 4096 // 2048) = (128, 4, 2)`。

**左侧完整多头 Flash Attention Pallas 代码**：

```python
def flash_attention_kernel_so(q_ref, k_ref, v_ref, m_ref, l_ref, o_ref, grid_width):
    @pl.when(pl.program_id(2) == 0)
    def _():
        neg_inf = -jnp.inf
        o_ref[...] = jnp.zeros_like(o_ref)
        m_ref[...] = jnp.full_like(m_ref, neg_inf)
        l_ref[...] = jnp.zeros_like(l_ref)

    q, k, v = q_ref[...], k_ref[...], v_ref[...]
    m_prev, l_prev = m_ref[...], l_ref[...]

    qk = jnp.dot(q, k.T)

    m_curr = qk.max(axis=-1)[:, None]
    m_next = jnp.maximum(m_prev, m_curr)
    s_curr = jnp.exp(qk - m_next)
    l_curr = s_curr.sum(axis=-1)[..., None]
    alpha = jnp.exp(m_prev - m_next)
    l_next = l_curr + alpha * l_prev
    m_ref[...], l_ref[...] = m_next, l_next

    o_curr = jnp.dot(s_curr, v)
    o_ref[...] = alpha * o_ref[...] + o_curr

    @pl.when(pl.program_id(2) == grid_width - 1)
    def end():
        o_ref[...] = (o_ref[...] / l_next[...]).astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=["br", "bc"])
def flash_attention_so(q, k, v, *, br: int, bc: int):
    num_heads, seq_len, q_head_dim = q.shape
    _, _, v_head_dim = v.shape
    return pl.pallas_call(
        functools.partial(flash_attention_kernel_so, grid_width=seq_len // bc),
        out_shape=[
            jax.ShapeDtypeStruct((br, 1), q.dtype),                       # l
            jax.ShapeDtypeStruct((br, 1), q.dtype),                       # m
            jax.ShapeDtypeStruct((num_heads, seq_len, v_head_dim), q.dtype),  # o
        ],
        in_specs=[
            pl.BlockSpec((None, br, q_head_dim), lambda h, i, j: (h, i, 0)),
            pl.BlockSpec((None, bc, q_head_dim), lambda h, i, j: (h, j, 0)),
            pl.BlockSpec((None, bc, v_head_dim), lambda h, i, j: (h, j, 0)),
        ],
        out_specs=[
            pl.BlockSpec((br, 1), lambda h, i, j: (0, 0)),                # l
            pl.BlockSpec((br, 1), lambda h, i, j: (0, 0)),                # m
            pl.BlockSpec((None, br, v_head_dim), lambda h, i, j: (h, i, 0)),  # o
        ],
        grid=(num_heads, seq_len // br, seq_len // bc),
    )(q, k, v)[2]

from jax import random
num_heads, seq_len, q_head_dim, v_head_dim = 128, 4096, 192, 128
k1, k2, k3 = random.split(random.PRNGKey(0), 3)
q = random.normal(k1, (num_heads, seq_len, q_head_dim))
k = random.normal(k2, (num_heads, seq_len, q_head_dim))
v = random.normal(k3, (num_heads, seq_len, v_head_dim))

out = flash_attention_so(q, k, v, br=1024, bc=2048).block_until_ready()
```

*右侧图示*：对比 `Grid (0, 0, 0)` 与 `Grid (0, 0, 1)` 两个连续步——$Q$ 固定取第 0 个 `[1024, 192]` 块，而 $K$（`[192, 2048]`）与 $V$（`[2048, 128]`）先后滑过左/上块与右/下块，更新同一片 `l[1024, 1]`、`m[1024, 1]` 与输出块 `O[1024, 128]`。

### Slide 071 · 多头注意力 MFU 性能测算（Multi-Head Attention MFU）

![Slide 071：多头 Flash Attention 初版核函数（4ms）的 MFU 算力测算与 HLO custom-call 图](/assets/slides/lec11-pallas-splash-attention/slide-071.jpg)

- **注意力总计算量**（输入形状：`q/k [128, 4096, 192]`，`v [128, 4096, 128]`）：
  - 单头 $\text{FLOPs}_{QK^{\top}} = 2 \times 4096 \times 192 \times 4096 = 6.43\text{ GFLOPs}$（原页笔误标为 `TFLOPs`，下同）
  - 单头 $\text{FLOPs}_{SV} = 2 \times 4096 \times 4096 \times 128 = 4.30\text{ GFLOPs}$
  - 全部 128 头总计：$\text{Total FLOPs} = 128 \times (\text{FLOPs}_{QK^{\top}} + \text{FLOPs}_{SV}) = 1373.4\text{ GFLOPs} = 1.3734\text{ TFLOPs}$
- **MFU 利用率测算**：
  - 核函数执行耗时：$4\text{ ms}$（$4 \times 10^{-3}\text{ s}$）
  - 实测算力（Achieved FLOPs/s）：$\dfrac{1.3734\text{ TFLOPs}}{4 \times 10^{-3}\text{ s}} = 343.35\text{ TFLOP/s}$
  - Ironwood 单 TensorCore 峰值算力：$1028.75\text{ TFLOP/s}$
  - **MFU 利用率**：$(342.5 / 1028.75) \times 100\% = \mathbf{33.29\%}$

*底部 XProf 与 HLO 图*：相比基准参考实现（$10.312\text{ ms}$），初版 Pallas Flash Attention 已将整体耗时压缩至 $4.843\text{ ms}$（其中核心 `flash_attention_so.1` `tpu_custom_call` 耗时 $4.01\text{ ms}$，前导 `copy`/`copy.1` 布局转换各约 $417\,\mu\text{s}$），但 $33.29\%$ 的 MFU 仍有巨大优化空间。

### Slide 072 · Pacchetto：Pallas 核函数底层调试工具（Pacchetto - Debugging Pallas Kernels）

![Slide 072：Pacchetto LLO 指令束可视化剖析工具四大核心能力](/assets/slides/lec11-pallas-splash-attention/slide-072.jpg)

- **LLO 指令束可视化器**（LLO Bundle Visualizer）：专为分析底层优化器（Low-Level Optimizer，LLO）指令束设计的高保真工具，能够将复杂的 TPU 机器指令映射至 Perfetto 时间线视图，提供指令周期级的核函数执行剖面。
- **硬件级洞察**（Hardware-Level Insights）：精确可视化 TensorCore 各功能单元的利用率，专门追踪 MXU（矩阵乘法单元）与 VPU 的活跃曲线，让开发者一眼看清计算单元究竟在何时闲置或停顿。
- **内存与寄存器分析**（Memory & Register Analysis）：追踪数据在 TPU 内存层级中的流动并监控向量寄存器压力（Register Pressure），这对定位导致性能暴跌的「寄存器溢出」（Spills）或低效访存至关重要。
- **核函数瓶颈定位**（Kernel Bottleneck Detection）：优化 FlashAttention、GMM 等复杂手写核函数的必备利器，帮助工程师快速判定核函数属于计算受限（MXU 瓶颈）还是访存受限（HBM/VMEM 带宽瓶颈）。

### Slide 073 · Pacchetto Trace 结构解析（Pacchetto Trace Structure）

![Slide 073：Pacchetto 追踪视图三大硬件执行引擎（ALU、MXU/XLU/EUP、VLD/VST）对照表](/assets/slides/lec11-pallas-splash-attention/slide-073.jpg)

Pacchetto 追踪视图自上而下可视化了加速器芯片上的**三大主要执行引擎**及其最大吞吐容量（对应左侧纵轴刻度）：

| Trace 区域 | 对应功能单元（FU） | 关键指令 | 最大容量（示例刻度） | 职责说明 |
| :--- | :--- | :--- | :--- | :--- |
| **ALU（顶部）** | 向量/标量单元（XLU / VALU） | `vmax`, `vpack`, `vadd`, `vmov` | $\approx 350\text{ OPC}$ | **Softmax 与激活函数**：执行所有逐元素数学运算、非线性函数（ReLU、exp）与数据打包格式化。 |
| **MXU/XLU/EUP（中部）** | 矩阵单元（MXU）与控制流水线 | `vmatmul`, `vmatprep`, `vpop`, `vmatpush` | $\approx 400\text{ OPC}$ | **核心矩阵计算**：执行高吞吐的 $QK^{\top}$ 与 $SV$ 矩阵乘法运算。 |
| **VLD/VST（底部）** | 加载/存储单元（LSU） | `vld`, `vst` | — | **片上内存 I/O**：在片上向量内存（VMEM）与向量寄存器堆之间搬运数据。 |

### Slide 074 · 解读流水线与指令级并行（Reading Pipelining and Parallelism）

![Slide 074：通过 Pacchetto Trace 解读指令级并行、MXU-ALU 融合与延迟隐藏对照表](/assets/slides/lec11-pallas-splash-attention/slide-074.jpg)

Pacchetto Trace 中最关键的信息在于观察编译器如何跨时钟周期重叠三大执行阶段以隐藏硬件延迟：

| Trace 视觉特征 | 硬件语义解读 | 性能洞察 |
| :--- | :--- | :--- |
| **指令级并行**（Instruction-Level Parallelism） | 在同一窄时间片（一个「指令包」或「指令束」Bundle）内水平并排调度的指令会在**同一时钟周期**并行发射执行。 | 例如 `vmatmul.mxu0` 与 `vmatmul.mxu1` 同时运行，表明单次矩阵乘法已被拆分并在加速器的两颗 MXU 上并发执行。 |
| **MXU $\rightarrow$ ALU 流水线**（MXU → ALU Pipelining） | **生产者-消费者握手**：`vpop` 指令（MXU 输出弹出）之后立刻紧接或重叠执行 `vmax` 或 `vpack` 指令（ALU 启动）。 | **Softmax 融合**：无需等待 MXU 算完整块 $QK^{\top}$ 矩阵，ALU 即可率先处理已经出炉的首批瓦片（例如求局部行最大 $M_{\text{curr}}$）。 |
| **延迟隐藏（前置准备）**（Latency Hiding - Setup） | **重叠预装操作**：在当前 `vmatmul` 执行期间，同步调度下一轮的 `vmatprep` 与 `vmatpush`（矩阵准备与权重推入）。 | **持续满载吞吐**：MXU 输入缓冲区得到不间断补给，确保当前 `vmatmul` 一结束，硬件即可零停顿立即发射下一次矩阵乘法。 |
| **垂直对齐（VLD/VST）**（Vertical Alignment） | **输入/输出带宽配合**：`vmatmul` 前的高密度 `vld`（加载）与 `vmax` 后的密集 `vst`（存储）表明访存正紧密喂给计算单元。 | **内存瓶颈识别**：若成簇的 `VLD` 或 `VST` 导致上方计算条出现塌陷或稀疏断层，则说明已遭遇内存带宽瓶颈。 |

### Slide 075 · 多头注意力的 Pacchetto Trace 诊断（Multi-Head Attention - Pacchetto Trace）

![Slide 075：多头 Flash Attention 核函数中因高向量寄存器压力引发 VSTORE:SPILL 的 Pacchetto Trace](/assets/slides/lec11-pallas-splash-attention/slide-075.jpg)

尽管初版多头 Flash Attention 在局部阶段达到了较高的 MXU 饱和度并实现了部分流水线融合，但整个程序依然处于严重的**访存受限**（memory bound）状态——根源在于极端的**向量寄存器压力**（Vector Register Pressure，顶部轨道长期紧贴 65 上限），迫使编译器插入高频且带来显著延迟的 `VSTORE:SPILL`（寄存器溢出写回 VMEM）与 `VLOAD:FILL`（重新填回寄存器）操作，造成中段 `MXU` 利用率出现剧烈锯齿状抖动与间歇性 I/O 停顿。

### Slide 076 · 从 Trace 观察到的核心性能瓶颈（Performance Bottleneck Observations from Trace）

![Slide 076：从多头注意力 Pacchetto Trace 归纳的五大性能瓶颈](/assets/slides/lec11-pallas-splash-attention/slide-076.jpg)

- **零散的 MXU 停顿**（Sporadic MXU Stalls）：矩阵乘法单元呈现高频空闲断层，表明数据供给「饥饿」，计算引擎不断停下来等待流水线。
- **饱和的寄存器压力**（Saturated Register Pressure）：向量寄存器堆持续处于 $100\%$ 满载极限，触发大量高昂的 `VSTORE.SPILL` 操作以将中间数据换出至 VMEM 腾挪寄存器空间。
- **访存受限导致的碎片化**（Memory-Bound Fragmentation）：支离破碎的 `VLOAD`/`VSTORE` 活动印证核函数受制于内存带宽，计算单元在数据搬运间隙频繁停顿。
- **低效的计算重叠**（Inefficient Compute Overlap）：断断续续的 `VALU` 活动表明向量数学运算（如 Softmax）未能成功隐藏在 MXU 矩阵乘法背后执行。
- **偏低的持续 MFU**（Low Sustained MFU）：性能剖面缺乏「稳态」（steady state），仅表现为偶发高脉冲而非高模型算力利用率（MFU）所需的持续满载。

### Slide 077 · 调优分块尺寸以持续打满 MXU（Tuning Block Sizes for Peak MXU Sustained Utilization）

![Slide 077：不同 (br, bc) 分块尺寸对多头 Flash Attention 耗时与 MFU 利用率的影响对比表](/assets/slides/lec11-pallas-splash-attention/slide-077.jpg)

- **最优分块尺寸搜索**（Optimal Block Size Search）：系统性地测试并剖析能够容纳于 VMEM 内的最大 `br`、`bc` 组合，以最大化计算访存比并让 MXU 持续满载。

**基准配置**：多头注意力 $Q/K\,[128, 4096, 192]$、$V\,[128, 4096, 128]$；Ironwood 单 TensorCore 峰值算力 $1028.75\text{ TFLOP/s}$。

| 分块尺寸 `(br, bc)` | 网格大小（Grid） | 执行耗时（ms） | 实测算力（TFLOP/s） | MFU 利用率 |
| :--- | :--- | :--- | :--- | :--- |
| `1024, 2048` | `(128, 4, 2)` | $4.03$ | $343.35$ | $33.37\%$ |
| `2048, 2048` | `(128, 2, 2)` | $3.36$ | $408.75$ | $39.73\%$ |
| `4096, 4096` | N/A | N/A | N/A | 触发内存上限（Memory Limit Exceeded） |

将 Query 分块大小 `br` 从 `1024` 翻倍至 `2048`（从方案 1 到方案 2）带来了显著的 **$19\%$ 性能提升**（从 $343.35$ 跃升至 $408.75\text{ TFLOP/s}$），证实该核函数此前确实受限于过小的 $Q$ 分块尺寸。

### Slide 078 · Pallas 分块映射与双 MXU 配置（Pallas Block Tiling & MXU Configuration）

![Slide 078：1024x192 Query 块与 192x2048 Key 块在 Ironwood 双 256x256 MXU 上的行划分并行示意](/assets/slides/lec11-pallas-splash-attention/slide-078.jpg)

- **Pallas 宏观分块**：核函数单次处理一个查询块 $Q \in [1024, 192]$ 与一个键块 $K \in [2048, 192]$（转置为 $K^{\top} \in [192, 2048]$）。内层循环遍历 $K^{\top}$ 的 $8$ 个列子块（$j = 0 \dots 7$，每块宽度 $256$）。
- **MXU 硬件规格**：TPU Ironwood 单核配备**双 `[256, 256]` 脉动阵列 MXU**（`MXU0` 与 `MXU1`）。
- **基于行切分的双 MXU 并行**（Dual MXU Parallelism, Row-Based）：输出矩阵 $QK^{\top} \in [1024, 2048]$ 共拆分为 $4 \times 8 = 32$ 个硬件原生输出瓦片，按 $Q$ 的行方向一分为二（每颗 MXU 负责 $16$ 个瓦片）以兼顾负载均衡与数据局部性：
  - **MXU 0**（蓝虚线框，粉色块）：负责 $Q$ 的上半部分 $512$ 行（2 个 `[256, 192]` 行块）$\times$ 全部 8 个 $K^{\top}$ 列块。
  - **MXU 1**（红虚线框，绿色块）：负责 $Q$ 的下半部分 $512$ 行（2 个 `[256, 192]` 行块）$\times$ 全部 8 个 $K^{\top}$ 列块。

### Slide 079 · MXU 数据对齐与隐式零填充（MXU Data Alignment & Implicit Zero Padding）

![Slide 079：192 头维在 256x256 MXU 中通过 vmatprep 隐式清零节省 16 次 vmatpush 指令的原理图](/assets/slides/lec11-pallas-splash-attention/slide-079.jpg)

面对头维度为 `192` 的非 256 整数倍张量（如 DeepSeek-V3 的 $Q/K$ 维度 $192$），LLO 编译器会将其隐式填充对齐至硬件 MXU 所需的 `256` 维度：

- **$K$（增益矩阵寄存器，Gain Matrix Register / GMR）优化**：一个完整的 `[256, 256]` 增益矩阵由 $32 \times 2 = 64$ 个 `[8, 128]` 向量子块构成，通常需要 $64$ 条 `vmatpush` 指令装入。针对 `[192, 256]` 的 $K^{\top}$，LLO 仅发射 $\approx 48$ 条显式 `vmatpush` 指令，而剩余的 $1/4$（底部 64 行全零填充区）由 `vmatprep` 指令自动执行**隐式清零**（implicit zeroing），直接省去了 $16$ 次冗余的 push 操作。
- **三大底层 MXU 指令分工（中栏注释与底部流式阵列图）**：
  - **`vmatmul`（向量矩阵乘法）**：将左操作数（LHS，即 $Q$ 切片，右侧 64 列填充零）按 `[8, 128]` 流式推入 MXU 执行乘累加，并将结果存入矩阵结果寄存器堆（MRF）。
  - **增益矩阵寄存器（GMR）**：MXU 内部存放右操作数（增益矩阵 `[256, 256]`）的寄存器堆，常规需 $32 \times 2 = 64$ 条 `vmatpush` 指令。
  - **`vpop mrf`（矩阵结果弹出）**：将计算完成的输出 `[8, 128]` 瓦片从 MRF 弹出至向量寄存器中供 VALU 后续消费。

### Slide 080 · MXU 与 VALU 流水线融合（MXU/VALU Pipelining）

![Slide 080：MXU 与 VALU 经由寄存器直接握手实现零 VMEM 访存 Softmax 融合的三阶段流水表](/assets/slides/lec11-pallas-splash-attention/slide-080.jpg)

MXU/VALU 流水线通过**直接经由寄存器传递矩阵瓦片**实现「零内存访存」的 Softmax 融合，彻底绕过缓慢的 VMEM 读写。

| 阶段 | 核心代码操作 | 硬件执行单元 | LLO 指令流 | 关键动作与融合机制 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Softmax 分子准备**（Softmax Numerator Prep） | `qk = Q K^T` $\rightarrow$ `M_curr`, `S_curr` | MXU $\rightarrow$ VALU/XLU | `vmatmul` $\rightarrow$ `vpop` $\rightarrow$ `vmax` $\rightarrow$ `vsub`/`vexp` | **QK 流水线**：VALU 在 $QK^{\top}$ 瓦片弹出瞬间即刻消费，计算行最大值与指数项（$M, S$）。 |
| **2. $L$ 项更新（标量/统计量）**（L-Term Update） | $\alpha = \exp(M_{\text{prev}} - M_{\text{next}})$ $\rightarrow$ $l_{\text{next}} = l_{\text{curr}} + \alpha \cdot l_{\text{prev}}$ | VALU/XLU（+ SALU） | `vsub` $\rightarrow$ `vexp` $\rightarrow$ `vmul` $\rightarrow$ `vadd` | **关键融合**：$L$ 项更新属于纯向量/标量算术，完全在 VALU 上与主 MXU/IO 数据流并发执行。 |
| **3. 输出累加**（Output Accumulation） | $O_{\text{curr}} = S_{\text{curr}} \cdot V$ $\rightarrow$ `O_ref.update(·)` | VALU $\rightarrow$ MXU $\rightarrow$ VALU | `vpack` $\rightarrow$ `vmatmul` $\rightarrow$ `vpop` $\rightarrow$ `vmul` $\rightarrow$ `vadd` | **SV 流水线**：VALU 生成的 $S$ 立刻喂给 MXU 执行第二次矩阵乘法（$SV$），结果再由 VALU 缩放并累加。 |

### Slide 081 · 命名作用域与隐式屏障（Named Scopes and Implicit Barriers）

![Slide 081：通过 named_scope 切分观察到的三大互不重叠阶段（QK_MATMUL、SOFTMAX_UPDATE、SV_MATMUL）及其隐式同步屏障](/assets/slides/lec11-pallas-splash-attention/slide-081.jpg)

借助 `named_scope`（右上代码分别标注了 `QK_MATMUL`、`SOFTMAX_UPDATE`、`SV_MATMUL` 与 `END`），底层 Pacchetto Trace 清晰揭示出三个**完全分离、互不重叠**的执行阶段：

- **根因诊断**：由于庞大的中间矩阵 $qk^{\top}$ 尺寸过大（如 `[1024, 2048]` 无法全部装入向量寄存器），它被迫成为一个**强制同步点**（隐式屏障，Implicit Barrier）——MXU 必须先将整块 $qk^{\top}$ 矩阵写回较慢的 VMEM（伴随大量 `VSTORE:SPILL`），随后 VALU 再将其从 VMEM 完整读回（伴随大量 `VLOAD:FILL`）以执行 Softmax 更新，待全部算完后 `SV_MATMUL` 才能启动。

**右上带 `named_scope` 的诊断代码**：

```python
q, k, v = q_ref[...], k_ref[...], v_ref[...]
m_prev, l_prev = m_ref[...], l_ref[...]

with named_scope("QK_MATMUL"):
    qk = jnp.dot(q, k.T)
    m_curr = qk.max(axis=-1)[:, None]
    m_next = jnp.maximum(m_prev, m_curr)
    alpha = jnp.exp(m_prev - m_next)

with named_scope("SOFTMAX_UPDATE"):
    s_curr = jnp.exp(qk - m_next)
    l_curr = s_curr.sum(axis=-1)[..., None]
    l_next = l_curr + alpha * l_prev

with named_scope("SV_MATMUL"):
    o_curr = jnp.dot(s_curr, v)
    o_ref[...] = alpha * o_ref[...] + o_curr

m_ref[...], l_ref[...] = m_next, l_next

@pl.when(pl.program_id(2) == grid_width - 1)
@named_scope("END")
def end():
    o_ref[...] = (o_ref[...] / l_next[...])
```

*底部 Trace 现象*：在 `SOFTMAX_UPDATE` 阶段，`MXU` 利用率直接跌落至 **$0\%$**（完全空白），而 `EUP`/`VALU` 与 `VLOAD:FILL`/`VSTORE:SPILL` 均处于高位；直到 `SV_MATMUL` 阶段 `MXU` 才重新启动。

### Slide 082 · 微观分块：寄存器局部性策略（Micro-Tiling: The Memory Locality Strategy）

![Slide 082：将 1024×2048 宏观块拆分为两个 1024×1024 微观计算块以消除寄存器溢出的示意图](/assets/slides/lec11-pallas-splash-attention/slide-082.jpg)

- **显式矩阵分解**（Explicit Matrix Decomposition）：有策略地将庞大的宏观计算块（例如 `[1024, 2048]`）在核函数内部进一步拆解为一系列更小的迭代微块（例如两个 `[1024, 1024]`），使其严格匹配硬件物理寄存器容量约束。
- **寄存器堆优化**（Register-File Optimization）：精准锁定能够**完全装入处理器最快片上寄存器**的计算块尺寸，确保中间数据紧贴计算单元不外溢。
- **消除内存溢出**（Elimination of Memory Spills）：将中间值留在寄存器内，防止系统触发高昂的 `VSTORE.SPILL` 操作（当寄存器耗尽时被迫将数据换出至慢速 VMEM）。
- **零停顿流水线融合**（Zero-Stall Pipeline Fusion）：确保下一组操作数已在寄存器中准备就绪，使 **MXU** 与 **VALU** 得以持续饱和协同运转，彻底消除流水线停顿。

*右侧上下对比图*：上方为单次整体处理绿色的 `[1024, 2048]` 中间块；下方红框内将该宏观块切分为**红色**与**橙色**两半微观块，依次完成片上融合计算与累加更新。

### Slide 083 · 微观分块的 Pacchetto Trace 与代码实现（Micro-tiling Pacchetto Trace）

![Slide 083：核函数内使用 lax.fori_loop 实现微观分块（bkv_compute）的代码与两轮微块 Trace](/assets/slides/lec11-pallas-splash-attention/slide-083.jpg)

- **核内微块拆分**：微观分块在核函数内部将原本 `[1024, 2048]` 的 $QK^{\top}$ 块拆分为两块易于容纳的 `[1024, 1024]`（即 `[1024, 192] @ [192, 1024]`）子块依次处理（对应 `num_micro_iters = 2` / `bkv_compute` 切片，原页括号写 `bkv_compute=2` 意指拆分为 2 份）。
- **以极小循环开销换取消除停顿**：仅付出极小的循环控制开销，便可让更小的中间块完整驻留于高速片上寄存器，消除内存溢出停顿并逼近峰值吞吐（*工程提示：正式压测性能时务必移除 `named_scope`，以免其成为调度屏障*）。

**右侧微观分块实现代码**（红框标出 `body_micro_tile` 与 `lax.fori_loop(..., unroll=True)`）：

```python
@named_call
def body_micro_tile(k_micro_idx, carry):
    m_prev_inner, l_prev_inner, o_prev_inner = carry

    # Calculate the slice for the current K/V micro-block
    k_slice = pl.ds(k_micro_idx * bkv_compute, bkv_compute)
    k_micro = k_ref[k_slice, :]
    v_micro = v_ref[k_slice, :]

    with named_scope("QK_MATMUL"):
        qk = jnp.dot(q, k_micro.T)
        m_curr = qk.max(axis=-1)[:, None]
        m_next = jnp.maximum(m_prev_inner, m_curr)
        alpha = jnp.exp(m_prev_inner - m_next)

    with named_scope("SOFTMAX_UPDATE"):
        s_curr = jnp.exp(qk - m_next)
        l_curr = s_curr.sum(axis=-1)[:, None]
        l_next = alpha * l_prev_inner + l_curr

    with named_scope("SV_MATMUL"):
        o_curr = jnp.dot(s_curr, v_micro)
        o_next = alpha * o_prev_inner + o_curr

    return m_next, l_next, o_next

# Initialize inner loop state with loaded M/L/O (inner micro-tiling)
initial_carry = (m_prev, l_prev, o_prev)
m_final, l_final, o_final = lax.fori_loop(
    0, num_micro_iters, body_micro_tile, initial_carry, unroll=True
)

# Write back the final accumulated state
m_ref[...], l_ref[...] = m_final, l_final

@pl.when(pl.program_id(2) == grid_width - 1)
@named_scope("END")
def end():
    l_inv = 1.0 / l_final
    o_ref[...] = (o_final * l_inv).astype(o_ref.dtype)

# Write back the accumulated state for the next call to read
@pl.when(pl.program_id(2) != grid_width - 1)
@named_scope("interim_write")
def interim_write():
    o_ref[...] = o_final.astype(o_ref.dtype)
```

*左下 Pacchetto Trace*：两个红框分别展示 `body_micro_tile` 的两次展开迭代，每轮内部均包含 `QK_MATMUL` $\rightarrow$ `SOFTMAX_UPDATE` $\rightarrow$ `SV_MATMUL`，移除 `named_scope` 后编译器即可将两轮微块与 MXU/VALU 紧密交错融合。

### Slide 084 · 最大 Logit 估计（MLE）：绕过向量规约开销

![Slide 084：使用预设常量 max_logit_estimate 替代动态 vmax 规约的 MLE 优化原理与代码](/assets/slides/lec11-pallas-splash-attention/slide-084.jpg)

**最大 Logit 估计**（Max Logit Estimate，MLE）策略通过为 `m_next` 代入一个安全合理的预设常量，跳过流水线中复杂的向量规约步骤：

- **绕过慢速规约**（Bypasses Slow Reduction）：跳过每个分块中耗费大量向量算力的真实最大值规约指令 `vmax`。
- **常量替代**（Substitutes Constant）：将动态计算的局部最大值 `m_max` 替换为预先确定的常量 `max_logit_estimate`（并且由于基准恒定，缩放因子 $\alpha \equiv 1.0$，无需重缩放历史累加器！）。
- **简化执行流水线**（Simplifies the Pipeline）：将 `vmax` 与 `jnp.maximum` 等复杂向量算术指令从关键路径上彻底移除，使编译器能够生成更简洁、更高效的机器代码。
- **更高执行吞吐**（Achieves Faster Throughput）：简化数学路径后，处理器在控制流与向量规约上的耗时大幅缩减，释放出更高的有效算力。

**右侧 MLE 代码对比**（红框标出启用 `use_estimate` 时的精简路径）：

```python
qk = jnp.dot(q, k.T)
if not use_estimate:
    m_curr = qk.max(axis=-1)[:, None]
    m_next = jnp.maximum(m_prev, m_curr)
    alpha = jnp.exp(m_prev - m_next)
    logit_subtractor = m_next
else:
    m_next = jnp.full_like(m_prev, max_logit_estimate)
    alpha = jnp.full_like(m_prev, 1.0)
    logit_subtractor = m_next

s_curr = jnp.exp(qk - logit_subtractor)
l_curr = s_curr.sum(axis=-1)[..., None]
l_next = l_curr + alpha * l_prev
o_curr = jnp.dot(s_curr, v)
o_ref[...] = alpha * o_ref[...] + o_curr

if not use_estimate:
    m_ref[...], l_ref[...] = m_next, l_next
else:
    l_ref[...] = l_next

@pl.when(pl.program_id(2) == grid_width - 1)
def end():
    o_ref[...] = (o_ref[...] / l_next[...]).astype(o_ref.dtype)
```

### Slide 085 · Flash Attention MFU：引入 MLE 后的性能飞跃

![Slide 085：引入 MLE 优化后耗时降至 2.64ms、MFU 跃升至 50.27% 的对比表与 MXU 满载 Trace](/assets/slides/lec11-pallas-splash-attention/slide-085.jpg)

**基准配置**：多头注意力 $Q/K\,[128, 4096, 192]$、$V\,[128, 4096, 128]$；Ironwood 单 TensorCore 峰值算力 $1028.75\text{ TFLOP/s}$。

| 分块尺寸 `(br, bc)` | 网格大小（Grid） | 执行耗时（ms） | 实测算力（TFLOP/s） | MFU 利用率 |
| :--- | :--- | :--- | :--- | :--- |
| `1024, 2048` | `(128, 4, 2)` | $4.03$ | $343.35$ | $33.37\%$ |
| `2048, 2048` | `(128, 2, 2)` | $3.36$ | $408.75$ | $39.73\%$ |
| **`2048, 2048 (MLE)`** | **`(128, 2, 2)`** | **$2.64$** | **$520.23$** | **$50.27\%$** |
| `4096, 4096` | — | N/A | N/A | 超出内存上限（Memory Limit Exceeded） |

*底部 Pacchetto Trace*：引入 MLE 后（绿色高亮行），耗时从 $3.36\text{ ms}$ 进一步压低至 **$2.64\text{ ms}$**，MFU 从 $39.73\%$ 大幅跃升至 **$50.27\%$**；下方红框标注的 **MXU** 轨道呈现出近乎不间断的实心蓝色满载长条，彻底消除了此前中段的大片空洞停顿。

### Slide 086 · Flash Attention 优化策略总览（Flash Attention Optimization Summary）

![Slide 086：Flash Attention 五大核心硬件优化策略总结](/assets/slides/lec11-pallas-splash-attention/slide-086.jpg)

- **优化的 I/O 分块尺寸**（Optimized I/O Block Sizes）：精细选择并手动调优外层分块维度 `(br, bc)`，以最大化内存并发度以及慢速 HBM 与片上 VMEM 之间的数据传输速率。
- **面向寄存器局部性的微观分块**（Micro-Tiling for Register Locality）：在核函数内部对计算块进行二次细分（如 `bc=2048` $\rightarrow$ `bkv_compute=1024`），确保中间矩阵完全驻留于高速片上寄存器中，从而消除 `VSTORE.SPILL` 停顿。
- **零内存流水线融合**（Zero-Memory Pipeline Fusion）：MXU 与 VALU 直接通过寄存器握手传递数据瓦片，确保双单元协同饱和并避免为庞大中间矩阵缓冲带来的停顿。
- **算术简化（MLE）**（Arithmetic Simplification）：最大 Logit 估计（MLE）允许核函数用合理常量替代动态 $M$ 项，彻底绕过昂贵的 VALU 向量最大规约 `vmax` 指令。
- **延迟归一化与动态缩放**（Delayed Normalization & Dynamic Scaling）：将完整的除法归一化推迟至最后一块仅执行一次；在每块迭代中借助 $\alpha$ 因子动态重缩放历史累加结果（$L, O$），仅使用高速乘加即可保障数值稳定。

源码参考：[https://github.com/openxla/tokamax/tree/main/tokamax/_src/ops/experimental/tpu/splash_attention](https://github.com/openxla/tokamax/tree/main/tokamax/_src/ops/experimental/tpu/splash_attention)

---

## Splash Attention：稀疏掩码、元数据编排与生产级优化（Slides 087–111）

### Slide 087 · 章节导引：Splash Attention

![Slide 087：Splash Attention 章节封面](/assets/slides/lec11-pallas-splash-attention/slide-087.jpg)

本节开启全讲第四部分——**Splash Attention**（Sparse + Flash Attention），深入剖析如何在 Flash Attention 的片上融合框架之上叠加结构化块级稀疏性，跳过无效掩码区域并将逻辑稀疏转化为真实的 TPU 物理加速。

### Slide 088 · Flash Attention 优化要点回顾（Flash Attention - Recap）

![Slide 088：进入 Splash Attention 前的 Flash Attention 五大核心技术回顾](/assets/slides/lec11-pallas-splash-attention/slide-088.jpg)

- **优化的 I/O 分块**（Optimized I/O Tiling）：手动调优分块尺寸以最大化 HBM 到 VMEM 的数据传输速率。
- **微观分块**（Micro-Tiling）：进一步细分瓦片，使数据驻留在寄存器内并消除内存溢出。
- **流水线融合**（Pipeline Fusion）：在 MXU 与 VALU 之间建立直接寄存器握手，消除执行停顿。
- **算术简化（MLE）**（Arithmetic Simplification）：使用常量估计跳过昂贵的向量最大值规约。
- **延迟归一化**（Delayed Normalization）：在循环内采用逐块缩放替代除法，兼顾高速与数值稳定性。

### Slide 089 · 掩码与稀疏性（Masks and Sparsity）

![Slide 089：序列长度 8、分块 2x2 下的因果掩码三类分块（全零跳过、部分掩码、全注意力）示意图](/assets/slides/lec11-pallas-splash-attention/slide-089.jpg)

- **因果约束与局部约束**（Causal & Local Constraints）：掩码用于施加架构约束，例如解码器中的**因果掩码**（Causal Masks）防止词元「偷看」未来信息，而**局部注意力掩码**（Local Attention Masks）则将关注范围限制在相邻上下文的滑动窗口内。
- **逻辑稀疏性**（Logical Sparsity）：通过将特定连接置零，掩码将稠密注意力转化为稀疏运算，使模型仅关注相关位置，大幅削减理论计算量。
- **跳过计算**（Computational Skipping）：硬件感知核函数利用此类稀疏性直接**绕过全被屏蔽区域的计算**，同时节省宝贵的内存带宽与 MXU 计算周期。
- **吞吐量加速**（Throughput Acceleration）：将掩码转化为稀疏执行映射表后，硬件可直接跳过「空白」分块，从而将逻辑约束真正转化为物理加速与功耗降低。

**右侧图示解析**（因果掩码，`seq_length = 8`，分块尺寸 $B_q = 2, B_{kv} = 2$，将 $8 \times 8$ 矩阵划分为 $4 \times 4$ 个块）：
- **黄色块（Yellow）**：全零块（all zeros），**无需任何计算**（直接跳过，占右上三角 6 块）。
- **蓝色块（Blue）**：部分掩码块（Partial Mask），沿主对角线分布（4 块，需施加逐元素掩码）。
- **红色块（Red，原页笔误拼为 Read）**：全注意力块（Full attention，左下三角 6 块，全为 `1`，**无需加载或施加任何掩码**）。

### Slide 090 · 掩码信息预处理与压缩表示（Pre-Processing Mask Information）

![Slide 090：4096×4096 因果掩码按 1024×2048 分块后生成的紧凑 MaskInfo 元数据与 2 种唯一局部掩码模式](/assets/slides/lec11-pallas-splash-attention/slide-090.jpg)

- **稀疏剪枝**（Sparsity Pruning）：将 `[4096, 4096]` 因果掩码按块大小 `[1024, 2048]` 划分为 $4 \times 2$ 共 8 个块，丢弃其中 2 个全零的非活跃块，构建出仅含 **6 个活跃块**的紧凑计算映射。
- **数据压缩**（Data Compression）：系统分析全部活跃块后发现，所有 4 个部分掩码块实际上只对应 **2 种唯一原始掩码模式**（Pattern 0 与 Pattern 1，存储于 `partial_mask_blocks`），大幅压缩显存占用。
- **执行映射与预取**（Execution Map & Prefetching）：预生成 `active_rows`、`active_cols`、`mask_next` 等一维索引数组，显式规划计算顺序并告知硬件下一次应预取 2 种唯一模式中的哪一种，以实现零延迟掩码应用。

**左下 `MaskInfo` 核心数组详情（针对 `Seq_length = 4096`，`Block Sizes = [1024, 2048]`，`Block Mask Shape = [4, 2]`）**：

| 数组名称 | 数值 / 形状 | 作用说明 |
| :--- | :--- | :--- |
| `block_mask` | `[1 1 2 1 2 1 0 0]` | 告知 MXU 当前活跃块是否需要施加掩码（`1` = 部分掩码 Partial，`2` = 全注意力 Full，尾部 `0` 为填充）。 |
| `active_rows`（$Q$ 轴索引） | `[0 1 2 2 3 3 0 0]` | 每个活跃块对应的 $Q$ 轴行块索引。 |
| `active_cols`（$KV$ 轴索引） | `[0 0 0 1 0 1 0 0]` | 每个活跃块对应的 $KV$ 轴列块索引。 |
| `partial_mask_blocks` | `Shape (2, 1024, 2048)` | 存放去重后的 2 种唯一原始部分掩码模式（Pattern 0：浅蓝块；Pattern 1：深蓝块）。 |
| `mask_next` | `[0 1 0 0 1 1 0 0]` | **核心字段**：告知硬件针对每个活跃块下一步需预取 2 种唯一掩码模式中的哪一个索引。 |
| `num_active_blocks` | `6` | 实际需要执行的活跃块总数（原本 $4 \times 2 = 8$ 块中跳过 2 个全零黄块）。 |

*右侧图示*：上半部分以 8×8 逻辑格示意 `[4, 2]` 块切分下的因果掩码分布（浅蓝=Pattern 0、深蓝=Pattern 1、红色=全 1 块、黄色=全 0 块）；下半部分列出其对应的 `[4, 2]` 块掩码矩阵 `[[1, 0], [1, 0], [2, 1], [2, 1]]` 及右下角去重后的 `[2, 1024, 2048]` 两种唯一局部掩码模式。

### Slide 091 · 稀疏执行元数据结构（Sparse Execution Metadata Structures）

![Slide 091：Splash Attention 四类常驻 SMEM 的稀疏执行元数据结构解析](/assets/slides/lec11-pallas-splash-attention/slide-091.jpg)

- **分块过滤（`block_mask`）**：将所有 $QK$ 分块划分为三类——全零（zero）、全非零（non-zero/full）或部分掩码（partial），使核函数直接跳过空白区域，把 MXU 计算周期集中投入有效数据。
- **坐标映射（`active_rows` / `active_cols`）**：为硬件提供精确的 $(Q, KV)$ 网格索引（原页 `Q, KV` 后误多出一个 `$` 字符）以算出准确内存地址，保障从 HBM 高效加载活跃块。
- **掩码流水线预取（`mask_next`）**：存放预取索引，允许硬件在当前计算进行的同时以**零延迟**预取下一块所需的部分掩码模式。
- **常驻 SMEM 的元数据**（SMEM-Resident Metadata）：每个掩码仅需在预处理阶段计算一次并常驻高速标量内存 **SMEM** 中，核函数无需反复往返 HBM 即可极速访问整张稀疏执行图。

### Slide 092 · Tokamax Splash Attention 调用示例（Tokamax Splash Attention Kernel）

![Slide 092：使用 Tokamax splash_attention_kernel 构建并调用多头因果 Splash Attention 的完整代码](/assets/slides/lec11-pallas-splash-attention/slide-092.jpg)

**核心工作机制**：
- **静态稀疏映射**（Static Sparse Mapping）：`make_splash_mha` 预先计算 `MaskInfo` 结构以识别活跃块（例如 8 块中的 6 块），使硬件直接跳过空区并将算力聚焦于非零数据。
- **零延迟预取**（Zero-Latency Prefetching）：核函数在活跃计算期间依据 `mask_next` 数组提前预取即将用到的掩码元数据，确保 MXU 流水线持续饱和、不发生访存停顿。

**完整 Python 调用代码**：

```python
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_kernel as splash
from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_mask as mask_lib

(bs, q_heads, kv_heads) = (8, 128, 128)
(q_seq_len, kv_seq_len) = (4096, 4096)
(qk_head_dim, v_head_dim) = (192, 128)

mask = mask_lib.make_causal_mask((q_seq_len, kv_seq_len))
config = splash.SplashConfig(
    block_q=1024,
    block_kv=2048,
    block_kv_compute=256,
)
attn_fn = splash.make_splash_mha(mask, is_mqa=False, q_seq_shards=1, config=config)
attn_fn = jax.vmap(attn_fn, in_axes=(0, 0, 0))

key, key1, key2, key3, key4 = jax.random.split(jax.random.key(42), 5)
q = jax.random.uniform(key1, (bs, q_heads, q_seq_len, qk_head_dim), dtype=jnp.float32)
k = jax.random.uniform(key2, (bs, kv_heads, kv_seq_len, qk_head_dim), dtype=jnp.float32)
v = jax.random.uniform(key3, (bs, kv_heads, kv_seq_len, v_head_dim), dtype=jnp.float32)
o = attn_fn(q, k, v).block_until_ready()
```

### Slide 093 · Splash Attention 核心原理（Sparse + Flash = Splash）

![Slide 093：Splash Attention 三步核心工作流（剪枝、元数据生成、细粒度掩码）](/assets/slides/lec11-pallas-splash-attention/slide-093.jpg)

1. **识别非活跃区域**（Identifying Inactive Regions）：掩码预处理函数扫描整张注意力掩码，识别并直接跳过所有全零（all-zero）分块——这些区域查询无需关注，因此第一步即可剪除绝大部分无效计算。
2. **生成执行元数据**（Execution Metadata）：预处理函数算出辅助数据结构（如 `block_mask`、`active_rows` 与 `active_cols`），充当稀疏执行的「路线图」（roadmap），精确刻画每一个待计算活跃块的二维坐标。
3. **按需施加细粒度掩码**（Fine-Grained Masking）：系统仅在确有必要的位置（即部分掩码块 `partial_blocks`）施加逐元素细粒度掩码，并通过去重压缩的 `partial_masks` 与预计算预取索引 `mask_next` 高效读取掩码数据。

### Slide 094 · 短序列下因果掩码的效率权衡挑战（The Challenge of Causal Masking on Smaller Seq Lengths）

![Slide 094：2048 大分块与 512 小分块在因果掩码剪枝粒度与 MXU MFU 利用率间的权衡对比](/assets/slides/lec11-pallas-splash-attention/slide-094.jpg)

- **MFU 与有效计算效率的权衡**（The MFU vs. Efficiency Trade-off）：为了充分打满 Ironwood 庞大的 MXU 以获取峰值算力，往往需要采用大分块尺寸（例如 `2048`），但这会迫使硬件在因果掩码的对角块内计算大面积被屏蔽的「填充零区域」（fill-in areas of zeros）。
- **剪枝粒度与硬件利用率矛盾**（Granularity vs. Utilization）：较小的分块（例如 `512`）能够更精细地贴合下三角边界，跳过更多空白区域（如图右下角所示跳过 $6/16$ 块，而右上角 `2048` 仅跳过 $1/4$ 块），但往往因无法填满硬件计算流水线而导致模型算力利用率（MFU）大幅下滑。
- **寻找「甜点区间」**（The "Sweet Spot" Search）：最优性能要求找到一个折中的分块尺寸——既足够大以保持高计算密度，又足够小以尽量减少在被掩码词元上的无效计算。
- **访存与计算瓶颈切换**（Memory vs. Compute Bottlenecks）：在较短序列上，过小分块带来的调度与管理开销会把瓶颈从纯算力拉回到内存带宽，使扩展策略更加复杂。

*右侧对比图*：上方 `Block_q = 2048, Block_kv = 2048` 将 $4096 \times 4096$ 分为 $2 \times 2$ 块，仅右上 1 个黄块可跳过；下方 `Block_q = 512, Block_kv = 512` 将矩阵分为更细网格，对角线上方大片黄色区域均可直接剪除，但每块计算密度明显下降。

### Slide 095 · 序列分段标识（Segment IDs）

![Slide 095：4 段打包序列（Packed Sequence）由 Segment ID 形成的块对角稀疏注意力掩码](/assets/slides/lec11-pallas-splash-attention/slide-095.jpg)

- **序列切分**（Sequence Partitioning）：为 $Q$ 与 $KV$ 词元分别分配一维整数数组，用以标识「打包序列」（Packed Sequence）中各自独立的训练样本，防止互不相关的数据发生交叉交互。
- **基于身份匹配的掩码**（Identity-Based Masking）：强制执行严格规则——词元只能关注与自身 Segment ID 相同的词元，彻底杜绝拼接样本之间的信息泄露。
- **块对角稀疏结构**（Block-Diagonal Sparsity）：自然形成仅主对角线簇块活跃、其余广大矩阵区域全空的块对角结构化稀疏模式（如右图所示：长度 4096 被均分为 4 段，仅对角线上 4 个 $1000 \times 1000$ 黄色方块为有效注意力区域，其余紫色区域占比达 $75\%$）。
- **跳块计算优化**（Skip-Computation Optimization）：高性能核函数利用 Segment IDs 直接跳过所有「非对角」（off-diagonal）空白块，节省海量内存带宽与 MXU 计算周期。

### Slide 096 · 分段掩码与联合掩码（Segment ID Masks and Joint Masking）

![Slide 096：Segment ID 掩码与因果掩码、局部滑动窗口掩码按位逻辑与（AND）形成复合高稀疏度掩码的示意图](/assets/slides/lec11-pallas-splash-attention/slide-096.jpg)

- **逻辑合取**（Logical Conjunction）：通过逐位逻辑与（`AND`）操作将 Segment ID 掩码与因果掩码或局部窗口掩码组合；仅当所有掩码条件同时满足时，才允许注意力连接。
- **强制样本隔离**（Enforced Isolation）：将注意力严格限制在同一样本内部，确保即使某个词元满足「局部窗口」或「因果前序」条件，也绝不会越界关注属于不同 Segment ID 的数据。
- **复合稀疏性**（Compound Sparsity）：多重掩码叠加会大幅增加全零空块的数量（例如 `Local + Segment` 掩码），形成一条极度收窄的锯齿对角带，最大化可跳过的计算比例。
- **统一执行映射表**（Unified Execution Map）：合并后的联合掩码结果被统一烘焙（bake）进单一的 `MaskInfo` 数据结构中，使硬件在运行时只需沿一条优化后的稀疏路径执行，而无需在核函数内重复评估多张独立掩码。

*右侧双排热力图*：
- **上排（4 段 `segment mask [4096, 4096]` $\land$ `causal mask`）**：块对角掩码与下三角因果掩码相交，得到对角线上 4 个独立的小下三角（非零占比进一步降至 $12.5\%$）。
- **下排（4 段 `segment mask [4096, 4096]` $\land$ `local_window_mask`）**：块对角掩码与局部带状滑动窗口掩码相交，形成极度稀疏的截断窄带。

### Slide 097 · Splash Attention `pallas_call` 架构拆解（Splash Attention Pallas Call）

![Slide 097：Splash Attention pallas_call 的二维网格、分块尺寸、SMEM 元数据与 VMEM 输入组成](/assets/slides/lec11-pallas-splash-attention/slide-097.jpg)

- **并行执行网格**（Parallel Execution Grid）：
  - `grid = (num_q_heads, num_active_blocks)`（将原先稠密的 3D 网格 `(heads, num_q_blocks, num_kv_blocks)` 展平压缩为仅遍历活跃块的 2D 网格）。
- **分块尺寸**（Tiling Sizes）：
  - `bq`、`bkv` 与 `bkv_compute` 分别定义核函数分块逻辑所使用的外层内存块尺寸与内层微观计算子块尺寸。
- **掩码 / 稀疏元数据（常驻 SMEM）**：
  - `fwd_mask_info.{block_mask, mask_next, active_rows, active_cols, partial_mask_blocks}` 传入供 `next_nonzero` 遍历函数使用的预计算查找表，使核函数能够以零延迟支持稀疏与分段注意力遍历（标量索引表常驻 **SMEM**）。
- **张量输入（流式加载至 VMEM）**：
  - `q`、`k` 与 `v`
  - `q_segment_ids`、`kv_segment_ids`
  - `q_sequence`：保存当前 Query 分块内各词元的全局绝对位置索引。例如若完整序列长度 $L = 8192$，且当前块起始位置为 $2048$，则该张量切片包含 `2048, 2049, ..., 4095`。

### Slide 098 · `pallas_call` 执行网格与 SMEM/VMEM 输入配置

![Slide 098：Tokamax Splash Attention 中 pl.pallas_call 的动态网格大小、num_scalar_prefetch=6 与输入传参源码](/assets/slides/lec11-pallas-splash-attention/slide-098.jpg)

- **网格定义**（Grid Definition）：网格由两个维度组成 `(num_q_heads, grid_size)`，其中 `grid_size` 根据预计算的稀疏元数据 `fwd_mask_info.num_active_blocks[0]` 动态设定，确保只为掩码中的活跃非零区域启动计算实例，最大化硬件效率。
- **SMEM 标量预取输入**（SMEM Inputs）：设置 `num_scalar_prefetch=6`，指示硬件在核函数开始计算**之前**，将前 6 个关键标量/元数据数组（`active_rows`、`active_cols`、`mask_next`、`bounds_start`、`bounds_end`、`block_mask`）积极预取至速度最快的片上 **SMEM**。
- **VMEM 张量输入**（VMEM Inputs）：随后传入的 `(q, k, v)` 及辅助张量（`q_segment_ids`、`kv_segment_ids`、`partial_mask_blocks`、`q_sequence`、`max_logit_value`）经由 `BlockSpec` 按需从 HBM 流水线搬运至 **VMEM** 执行。

**右侧 Tokamax 源码片段**（红框标出动态 `grid`、`num_scalar_prefetch=6` 及 6 个 SMEM 输入；蓝框标出 VMEM 张量输入）：

```python
if fwd_mask_info.num_active_blocks is not None:
    grid_size = fwd_mask_info.num_active_blocks[0]
else:
    grid_size = kv_steps * (q_seq_len // bq)

grid = (num_q_heads, grid_size)

with jax.named_scope(kernel_name):
    all_out = pl.pallas_call(
        partial(
            flash_attention_kernel,
            mask_value=mask_value,
            kv_steps=kv_steps,
            bq=bq,
            bkv=bkv,
            bkv_compute=bkv_compute,
            head_dim_v=head_dim_v,
            # note: fuse_reciprocal can only be False if save_residuals is True
            # fuse_reciprocal = (config.fuse_reciprocal or not save_residuals)
            fuse_reciprocal=fuse_reciprocal,
            config=config,
            mask_function=mask_function,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=grid,
            scratch_shapes=[
                pltpu.VMEM((bq, NUM_LANES), jnp.float32),  # m_scratch
                pltpu.VMEM((bq, NUM_LANES), jnp.float32),  # l_scratch
                pltpu.VMEM((bq, head_dim_v), jnp.float32), # o_scratch
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
        ),
        out_shape=out_shapes,
        name=kernel_name,
        cost_estimate=cost_estimate,
        interpret=config.interpret,
        metadata=metadata,
    )(
        fwd_mask_info.active_rows,
        fwd_mask_info.active_cols,
        fwd_mask_info.mask_next,
        bounds_start,
        bounds_end,
        fwd_mask_info.block_mask,
        q if q_layout == QKVLayout.HEAD_DIM_MINOR else q.swapaxes(-1, -2),
        k if k_layout == QKVLayout.HEAD_DIM_MINOR else k.swapaxes(-1, -2),
        v if v_layout == QKVLayout.HEAD_DIM_MINOR else v.swapaxes(-1, -2),
        q_segment_ids,
        kv_segment_ids,
        fwd_mask_info.partial_mask_blocks,
        q_sequence,
        max_logit_value,
    )
```

### Slide 099 · Pallas 索引机制：QKV 分块地址映射（Pallas Indexing: QKV Block Address Mapping）

![Slide 099：借助预取 SMEM 索引数组将一维 grid_idx 解码为二维 (i, j) 块坐标的地址映射机制](/assets/slides/lec11-pallas-splash-attention/slide-099.jpg)

- **地址查找函数入参**（Address Lookup Inputs）：每个 `BlockSpec` 的 `index_map` 接收 8 个参数（原页描述为 7 个签名片段）：`(h, grid_idx, rows_ref, cols_ref, *refs)`，由当前头索引（`h`）、一维线性程序编号（`grid_idx`）以及全部 6 个已预取到 SMEM 的元数据数组引用组成。
- **一维到二维坐标解码**（Linear to 2D Mapping）：核心辅助函数 `_unravel` 将一维线性索引 `grid_idx` 还原为二维分块坐标 $(i, j)$——直接从常驻 SMEM 的稀疏元数据数组 `rows_ref[grid_idx]` 与 `cols_ref[grid_idx]` 中查表读出预计算好的 $Q$ 行块索引 $i$ 与 $KV$ 列块索引 $j$。
- **查询张量（$Q$）映射规格**（Query Specification）：`q_index_map` 仅依赖行索引加载 Query 数据，使用头索引（`h`）与解码出的 $Q$ 行块索引（`i`）确定该块的起始内存地址，忽略列索引（`j`）。（若连续多个 `grid_idx` 对应相同的 `i`，Pallas 将自动复用 VMEM 中已驻留的 $Q$ 块！）
- **键/值张量（$K, V$）映射规格**（Key/Value Specification）：`k_index_map` 与 `v_index_map` 仅依赖列索引加载数据，使用对应的 KV 头索引（`h_kv`）与解码出的 $KV$ 列块索引（`j`）定位 $K/V$ 分块的起始地址。

*右侧查表示例*（`Block Sizes = [1024, 2048]`，`Seq_length = 4096`，`Block Mask Shape = [4, 2]`）：对照展示 `block_mask = [1 1 2 1 2 1 0 0]`、`active_rows = [0 1 2 2 3 3 0 0]`、`active_cols = [0 0 0 1 0 1 0 0]`、`partial_mask_blocks: (2, 1024, 2048)`、`mask_next = [0 1 0 0 1 1 0 0]` 与 `num_active_blocks = 6`。

### Slide 100 · Splash Attention 辅助输入分块（Splash Attention: Auxiliary Input Blocks）

![Slide 100：Segment IDs、Partial Mask Blocks 与 Q Sequence Index 三类辅助输入张量的分块映射机制](/assets/slides/lec11-pallas-splash-attention/slide-100.jpg)

- **分段标识（Segment IDs，针对 $Q$ 与 $KV$）**：原始形状为一维 `{seq_len}`，用于强制实施样本分段边界以防止跨样本交叉注意力；分别按 `bq`（针对 $Q$）与 `bkv`（针对 $KV$）切分加载，供核函数内部执行分段相等性匹配检查。
- **部分掩码块（Partial Mask Blocks）**：预先去重拼接的大数组（如形状 `[2, 1024, 2048]`），存放具体的逐元素布尔掩码模式。`mask_index_map` 借助 `mask_next` 精确索引并取回当前分块对应的 `[bq, bkv]` 掩码切片，实现细粒度稀疏控制。
- **$Q$ 序列位置索引（Q Sequence Index）**：原始形状为 `(seq_len,)`，提供每个 Query 词元的全局位置序号；按 `bq` 切分后专用于**动态掩码**（dynamic masking），允许核函数内部函数直接基于词元位置实时算出注意力掩码（从而省去大体积静态掩码的 HBM 传输）。

*右侧图示*：展示 4 段打包序列的块对角掩码示例以及 `partial_mask_blocks`（Shape `(2, 1024, 2048)`）与 `mask_next`（`[0 1 0 0 1 1 0 0]`）的索引对照。

### Slide 101 · Splash Attention 输出与残差张量（Splash Output: Attention and Residuals）

![Slide 101：Splash Attention 的最终输出 O、反向传播残差（LogSumExp 与 Max Logits）及片上 VMEM scratch 累加器配置](/assets/slides/lec11-pallas-splash-attention/slide-101.jpg)

- **最终注意力输出（$O$）**：按与输入对应的分块写出（单块对应 `(Head, bq, head_dim_v)`，原页简记为 `(Head, head_dim_v)`），代表 $V$ 分块的加权和，即注意力机制最终归一化后的输出。
- **LogSumExp（$L$ 残差）**：Softmax 归一化分母的对数和以 `(Head, bq, _)` 的块形式按 $Q$ 序列分块尺寸 `bq` 对齐写出，专门保存用于保障反向传播（Backward Pass）时的数值稳定性与重计算。
- **最大 Logits（$M$ 残差）**：用于数值平移的逐行最大 Logit 同样按 `(Head, bq, _)` 对齐写出，是反向传播稳定梯度计算的关键残差。
- **片上暂存累加器（Scratch Buffers：`o_scratch`, `m_scratch`, `l_scratch`）**：在右侧源码红框中通过 `scratch_shapes` 分配的强制性 VMEM 累加缓冲区：
  - `pltpu.VMEM((bq, NUM_LANES), jnp.float32)`（`m_scratch`）
  - `pltpu.VMEM((bq, NUM_LANES), jnp.float32)`（`l_scratch`）
  - `pltpu.VMEM((bq, head_dim_v), jnp.float32)`（`o_scratch`）
  三者用于跨多个 $K/V$ 分块持续保存运行总和、最大值与指数和，直至整行聚合完毕后再将最终完整结果写回全局输出张量。

### Slide 102 · Splash Attention `pallas_call` 输入输出与内存层级全景

![Slide 102：Splash Attention 在 HBM、VMEM 与 SMEM 三个内存层级间所有输入、输出与元数据张量的映射全景图](/assets/slides/lec11-pallas-splash-attention/slide-102.jpg)

本页以完整硬件数据流图将 `[4096, 4096]` 因果注意力（单块 `[1024, 2048]`）的所有张量精确落位到 TPU 三级内存空间：

| 内存层级 | 驻留张量与形状 | 作用说明 |
| :--- | :--- | :--- |
| **HBM（全局输入与输出）** | 输入：`Q[128, 4096, 192]`、`K[128, 4096, 192]`、`V[128, 4096, 128]`、`Q_segment_ids[4096,]`、`Kv_segment_ids[4096,]`、`Partial_mask_blocks[2, 1024, 2048]`、`Q_sequence[4096,]`<br>输出：`O[128, 4096, 128]`、`LogSumExp[128, 4096]`、`MaxLogits[128, 4096]` | 存放全序列输入张量、压缩掩码池以及最终写回的输出与反向残差。 |
| **VMEM（单核当前分块）** | `Q[1024, 192]`、`K[2048, 192]`、`V[1024, 128]`（注：原图此处笔误写 `1024`，实际对应 `bkv=2048`）、`q_segment_ids[1024,]`、`Kv_segment_ids[2048,]`、`Partial_mask_blocks[1024, 2048]`、`q_sequence[1024,]` | 经由 `BlockSpec` 按当前活跃块自动流水线加载至片上，直接喂给 VREGs、Vector 与 MXU。 |
| **SMEM（预取标量控制表）** | `fwd_mask_info.active_rows`、`fwd_mask_info.active_cols`、`fwd_mask_info.mask_next`、`bounds_start`、`bounds_end`、`fwd_mask_info.block_mask` | 经 `num_scalar_prefetch=6` 预取至高速标量内存，供 Scalar 单元与 SREGs 零延迟驱动稀疏寻址与边界控制。 |

### Slide 103 · Splash Attention 核函数框架（Splash Attention Kernel Outline）

![Slide 103：Splash Attention 核函数完整参数签名与四大代码段（控制流、初始化、累加循环、最终写回）](/assets/slides/lec11-pallas-splash-attention/slide-103.jpg)

本页展示了生产级 `flash_attention_kernel` 的完整函数签名（右列）及核心控制骨架（左列四段红框）：

**核函数参数签名（按 SMEM 预取、VMEM 输入、输出、Scratch 与静态超参五组有序排列）**：

```python
def flash_attention_kernel(
    # Prefetched inputs (SMEM)
    active_rows_ref,
    active_cols_ref,
    mask_next_ref,
    bounds_start_ref,
    bounds_end_ref,
    block_mask_ref,
    # Inputs (VMEM)
    q_ref,
    k_ref,
    v_ref,
    q_segment_ids_ref,
    kv_segment_ids_ref,
    mask_ref,
    q_sequence_ref,
    max_logit_value_ref,
    # Outputs
    o_ref,
    logsumexp_ref,
    max_logits_ref,
    # Scratch (VMEM)
    m_scratch_ref,
    l_scratch_ref,
    o_scratch_ref,
    *,
    mask_value: float,
    kv_steps: int,
    bq: int,
    bkv: int,
    bkv_compute: int,
    head_dim_v: int,
    mask_function: MaskFunction,
    fuse_reciprocal: bool,
    config: SplashConfig,
):
```

**四大执行阶段骨架（左侧红框代码）**：

```python
    # 1. Kernel Control Flow
    grid_idx = pl.program_id(1)
    h = pl.program_id(0)

    should_not_mask = block_mask_ref[grid_idx].astype(jnp.int32) != 1
    should_initialize = bounds_start_ref[grid_idx].astype(jnp.bool_)
    should_write = bounds_end_ref[grid_idx].astype(jnp.bool_)
    j = active_cols_ref[grid_idx].astype(jnp.int32)

    # 2. Initialization
    @pl.when(should_initialize)
    def init():
        o_scratch_ref[...] = jnp.zeros_like(o_scratch_ref)
        m_scratch_ref[...] = jnp.full_like(m_scratch_ref, max_logit_estimate)
        l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)

    def body(kv_compute_index, _, has_partial_mask=False):
        ...  # Micro-tiled QK^T, optional masking, online softmax & SV accumulation

    # 3. Accumulation Loop
    @pl.when(should_not_mask)
    def _():
        lax.fori_loop(0, num_iters, body, None, unroll=True)

    @pl.when(~should_not_mask)
    def _():
        lax.fori_loop(0, num_iters, partial(body, has_partial_mask=True), None, unroll=True)

    # 4. Final Write
    @pl.when(should_write)
    def end():
        l_inv = pltpu.repeat(1.0 / l_scratch_ref[...], head_dim_v_repeats, axis=1)
        o_ref[...] = (o_scratch_ref[...] * l_inv).astype(o_ref.dtype)
        logsumexp = m_scratch_ref[...] + log(l)
        logsumexp_ref[...] = logsumexp.astype(logsumexp_ref.dtype)
        max_logits_ref[...] = m_scratch_ref[...].astype(max_logits_ref.dtype)
```

### Slide 104 · 核函数控制流与 `bounds_start` / `bounds_end` 调度（Kernel Execution Flow）

![Slide 104：基于 bounds_start 与 bounds_end 布尔标记控制稀疏行块初始化与写回的真值表与分块调度](/assets/slides/lec11-pallas-splash-attention/slide-104.jpg)

由于在稀疏网格中不同 $Q$ 行块包含的活跃 $K/V$ 列块数量各不相同（不能再用 `program_id == 0` 或 `grid_width - 1` 判定起止），Splash Attention 引入两个预计算的布尔标志数组 **`bounds_start`** 与 **`bounds_end`**：

- **核函数控制流**（Kernel Control Flow）：核函数接收线性程序编号 `grid_idx`，直接索引 `bounds_start` 与 `bounds_end` 标志，精准控制当前正在处理的 $Q$ 分块何时初始化累加器、何时执行最终写回。
- **初始化（`init`）**：由 `bounds_start` 触发，执行 `@pl.when(should_initialize)` 代码块以初始化 VMEM 中的 `O`、`L`、`M` 暂存累加器，为新 $Q$ 块的累加做好准备。
- **累加循环（Accumulation Loop）**：在微块循环内遍历 $K/V$ 子块，内部路径由 `block_mask_ref` 控制——当 `should_not_mask` 为真（全注意力块 `2`）时走无掩码高速累加路径，为假（部分掩码块 `1`）时施加逐元素掩码。
- **最终写回（`end`）**：由 `bounds_end` 触发，执行 `@pl.when(should_write)` 代码块，对已累加完成的输出执行一次归一化，并将最终的 `O`、`logsumexp` 与 `max_logits` 从 VMEM 写回 HBM。

**右上标志数组真值表**（对应 `active_rows = [0, 1, 2, 2, 3, 3, 0, 0]`）：

| 索引 `grid_idx` | `0` | `1` | `2` | `3` | `4` | `5` | `6` | `7` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `active_rows` | `0` | `1` | `2` | `2` | `3` | `3` | `0` | `0` |
| `bounds_start` | `T` | `T` | `T` | `F` | `T` | `F` | `T` | `F` |
| `bounds_end` | `T` | `T` | `F` | `T` | `F` | `T` | `F` | `T` |

**各 $Q$ 行块对应的执行区间与动作**：

| 行块索引（Block Row Index） | `grid_idx` 范围 | 执行动作 |
| :--- | :--- | :--- |
| **Row 0** | `0` | 在同一实例内即刻初始化并结束，单块完成累加与写回。 |
| **Row 1** | `1` | 在同一实例内即刻初始化并结束，单块完成累加与写回。 |
| **Row 2** | `2` 到 `3` | 在索引 `2` 处初始化，跨 2 个 $K/V$ 块累加，在索引 `3` 处归一化并写回。 |
| **Row 3** | `4` 到 `5` | 在索引 `4` 处初始化，跨 2 个 $K/V$ 块累加，在索引 `5` 处归一化并写回。 |

### Slide 105 · Flash Attention 核函数主循环体七步拆解（Flash Attention Kernel Body）

![Slide 105：Splash/Flash Attention 核函数微观分块循环体内的七步核心运算代码](/assets/slides/lec11-pallas-splash-attention/slide-105.jpg)

核函数内层 `body` 的每一个微块迭代严格执行以下 7 个步骤：

1. **计算 Logits**（Logits Computation）：
   ```python
   qk = lax.dot_general(q, k, qk_dims, preferred_element_type=float32)
   ```
2. **施加掩码与软上限裁剪**（Masking and Conditioning）：
   ```python
   qk = apply_mask_and_soft_cap()  # 详见下一页
   ```
3. **更新运行最大 Logit**（Updating Max Logit）：
   ```python
   m_curr = qk.max(axis=-1)[:, None]
   m_next = jnp.maximum(m_prev, m_curr)
   ```
4. **归一化 Logits 并累加局部指数和**（Normalizing Logits and Summing Contribution）：
   ```python
   s_curr = jnp.exp(qk - pltpu.repeat(m_next, bkv_repeats, axis=1))
   l_curr = jax.lax.broadcast_in_dim(s_curr.sum(axis=-1), l_prev.shape, (0,))
   ```
5. **计算动态缩放因子并更新全局分母**（Scaling and Final Sum Update）：
   ```python
   alpha = jnp.exp(m_prev - m_next)
   l_next = l_curr + alpha * l_prev
   ```
6. **计算当前片段的加权和**（Weighted Sum for the Current Segment）：
   ```python
   o_curr = lax.dot_general(s_curr, v, sv_dims)
   ```
7. **缩放并更新输出累加器**（Output Accumulator Scaling and Update）：
   ```python
   alpha_o = pltpu.repeat(alpha, head_dim_v_repeats, axis=1)[..., :o_scratch_ref.shape[-1]]
   o_scratch_ref[:] = alpha_o * o_scratch_ref[:] + o_curr
   ```

*(注：`m_scratch` 与 `l_scratch` 均以 `(bq, NUM_LANES)` 对齐存储，因此借助 `pltpu.repeat` 在列维高效广播至 `bkv_compute` 或 `head_dim_v`。)*

### Slide 106 · 注意力 Logits 的掩码施加与软上限（Soft Cap）

![Slide 106：静态掩码、动态索引掩码、分段掩码的逻辑合并及 tanh Logits Soft Cap 计算流程](/assets/slides/lec11-pallas-splash-attention/slide-106.jpg)

- **计算各类掩码**（Compute Masks）：
  - **预定义 / 静态掩码**（Pre-defined/Static Masks）：施加预先加载的显式布尔数组，屏蔽填充词元（padding tokens）或预设因果依赖等无效连接。
  - **动态 / 索引掩码**（Dynamic/Index Masks）：利用重建的全局序列位置索引（`q_sequence` 与 `k_sequence`）在核函数内即时算出掩码，适用于滑动窗口或局部因果注意力等规则模式。
  - **分段 ID 掩码**（Segment ID Masks）：面向**打包序列**（packed sequences）强制校验合法性，确保每个 Query 仅能关注归属同一逻辑分段的 Key/Value 词元（`q_ids == kv_ids`）。
- **施加 Logits 软上限**（Apply Cap Logits，如 Gemma 2/3 使用的 Soft Capping 机制）：
  ```python
  logits = jnp.tanh(qk / attn_logits_soft_cap)
  logits = logits * attn_logits_soft_cap
  ```
- **合并并施加最终掩码**（Apply Mask）：
  ```python
  mask = functools.reduce(jnp.logical_and, masks)
  qk = cap_logits(qk)
  qk = jnp.where(mask, qk, mask_value)
  ```

### Slide 107 · DeepSeek-V3 上的 Splash Attention 核函数剖析（Splash Attention Kernel - DeepSeekV3）

![Slide 107：DeepSeek-V3 生产训练中 Splash Attention 的张量形状、XProf Trace、HLO Custom Call 元数据与 MaskInfo 实例](/assets/slides/lec11-pallas-splash-attention/slide-107.jpg)

**从实际训练 Trace 提取的张量形状**（`bq = 2048, bkv = 2048`，配置为 128 查询头、批次大小 8、序列长度 4096、QK 头维 192、V 头维 128）：
- **Query (`q`)**：`bf16[8, 128, 4096, 192]`
- **Key (`k`)**：`bf16[8, 128, 4096, 192]`
- **Value (`v`)**：`bf16[8, 128, 4096, 128]`
- **Output (`o`)**：`f32[8, 2048, 128]`（注：原页示例摘录，全批次多头实际输出对应 `bf16[8, 128, 4096, 128]`）
- **Logsumexp**：`f32[8, 128, 4096, 128]`（最后一维填充至 `NUM_LANES = 128` 以对齐硬件向量总线）

**Custom Call 附带的元数据与掩码张量**：
- `block_mask`：`s8[4]`（`2 × 2` 共仅 4 块）
- `mask_next`：`s8[4]`（共 4 块）
- `partial_mask_blocks`：在 `Block_q = 2048, Block_k = 2048` 切分下，4096 序列被划分为 $2 \times 2$ 瓦片，仅存在 **1 种唯一局部掩码模式**（主对角线 2 块同构、左下 1 块全 1、右上 1 块全 0 跳过）。

**右侧 XProf Trace 与 HLO `custom-call` 关键实测信息**：
- Trace 显示单次 `splash_mha_fwd_segmented_residuals.10` 在完整训练步（`jit_train_step`）中执行。
- HLO `frontend_attributes` 暴露了生产级最佳配置：`block_q: 2048`、`block_kv: 2048`、`block_kv_compute: 512`（注：左侧正文示例标注 `2048`，而下方实测 HLO 中开启了微观分块 `512`）、`use_fused_bwd_kernel: true`、`fuse_reciprocal: true`、`use_base2_exp: true`、`max_logit_const: 70`。

**左下实际 `MaskInfo` 打印输出**：

```python
MaskInfo(
    mask_next=Array([0, 0, 0, 0], dtype=int8),
    active_rows=Array([0, 1, 1, 0], dtype=int8),
    active_cols=Array([0, 0, 1, 0], dtype=int8),
    block_mask=Array([1, 2, 1, 0], dtype=int8),
    num_active_blocks=Array([3], dtype=int32),
    partial_mask_blocks=Array([[[1, 0, 0, ..., 0, 0, 0],
                                [1, 1, 0, ..., 0, 0, 0],
                                [1, 1, 1, ..., 0, 0, 0],
                                ...,
                                [1, 1, 1, ..., 1, 0, 0],
                                [1, 1, 1, ..., 1, 1, 0],
                                [1, 1, 1, ..., 1, 1, 1]]], dtype=int8),
    q_sequence=None,
)
```

### Slide 108 · Splash Attention 优化策略全景汇总

![Slide 108：Splash Attention 七大核心优化技术与工程目标全景汇总表](/assets/slides/lec11-pallas-splash-attention/slide-108.jpg)

| 类别 | 优化技术 | 核心目标 |
| :--- | :--- | :--- |
| **I/O 与分块**（I/O & Tiling） | 分块处理（Block-Wise Processing） | 将 $Q \times KV$ 拆分为可装入片上的小瓦片 `(bq, bkv)`，避免在 HBM 中物化庞大的注意力矩阵。 |
| **I/O 与分块**（I/O & Tiling） | 调优与微观分块（Tuning & Micro-Tiling） | 手动将 `bq`/`bkv` 设为能装入 VMEM 的最大尺寸，并在循环内按 `bkv_compute` 进一步细分，使中间结果完全落入高速向量寄存器，实现零停顿计算。 |
| **稀疏性**（Sparsity） | 稀疏执行映射表（Sparse Execution Map） | 对掩码一次性预处理生成记账索引数组（`active_rows`、`mask_next`）构建执行路线图，让硬件直接跳过非活跃块、节省大量算力。 |
| **稀疏性**（Sparsity） | 联合掩码（Joint Masking） | 通过逻辑 `AND` 合并全部掩码约束（因果、动态窗口、Segment IDs），精准界定注意力边界并严防跨段信息泄露。 |
| **数值稳定性**（Numerical Stability） | 在线 Softmax 与延迟归一化（Online Softmax & Delayed Norm） | 跨分块迭代累积最大 Logits（$M$）与 LogSumExp（$L$）残差完成 Softmax 计算，将最终除法归一化推迟至最后一步。 |
| **数值稳定性**（Numerical Stability） | 最大 Logit 估计（Max Logit Estimate, MLE） | 用合理的安全常量替代昂贵的动态 $M$ 计算，绕过慢速向量最大值规约指令以提升算术吞吐。 |
| **硬件对齐**（Hardware Vector Alignment） | 向量总线对齐（Hardware Vector Alignment） | 将标量累加缓冲区（$M, L$）从 `(bq,)` 填充扩展至 `(bq, 128)`，对齐 `NUM_LANES` 宽内存总线，把大量低效标量读取转化为单次高速向量事务。 |

### Slide 109 · Splash Attention 核函数的 Pacchetto Trace 诊断

![Slide 109：bkv_compute=1024 未做更细微观分块时 Splash Attention 出现 MXU 空洞与 VSTORE:SPILL 的 Pacchetto Trace](/assets/slides/lec11-pallas-splash-attention/slide-109.jpg)

- **剖析配置**：Splash Attention 核函数，参数为 `seq_len = 4096`，`bq = 1024`，`bkv = 1024`，`bkv_compute = 1024`（即未进一步细分计算微块）。
- **MXU 断层现象**：图中 `MXU` 利用率长条出现多处明显空洞（红框标出两处完全跌零的间隙），无法维持 $100\%$ 持续饱和。
- **根因诊断**：由于 `bkv_compute = 1024` 引发过高的**向量寄存器压力**（Vector Register Pressure 紧贴 65 上限），导致大量断续的 `VLOAD` / `VLOAD:FILL` 活动与致命的 `VSTORE:SPILL` 溢出写回，直接打断处理流水线，使矩阵单元（MXU）无法维持持续的高吞吐计算。

### Slide 110 · 核函数调优练习：分块、算术与 I/O 优化

![Slide 110：面向 Splash Attention 的五项系统性性能调优实验清单](/assets/slides/lec11-pallas-splash-attention/slide-110.jpg)

本页给出面向 Splash Attention 的五步系统调优实践路径：

1. **探索最优分块与微观分块组合**（Experiment with Optimal Tiling）：将外层内存块尺寸设为 `bq = 2048`、`bkv = 2048`，同时在循环内部强制启用微观分块，将计算子块设为 `bkv_compute = 512`（消除上一页观察到的寄存器溢出与 MXU 空洞）。
2. **启用算术简化（MLE）**（Enable Arithmetic Simplification）：配置 `max_logit_const`（例如设为 `70`），绕过核函数内层循环中昂贵的动态 `vmax` 指令，显著提升 VALU 的算术吞吐率。
3. **启用以 2 为底的指数运算**（Enable Base-2 Exponentiation）：设置 `use_base2_exp=True` 标志，用 `exp2` 替代原生自然指数 `exp`——`exp2` 通常直接映射到速度更快的专用硬件指令，从而加速核函数中执行频次最高的核心步骤。
4. **启用稀疏访存优化**（Enable Sparsity Optimization）：为进一步减轻内存带宽压力，禁用体积庞大的 `partial_mask_blocks` 数组传输，改为让核函数利用位置索引逻辑动态实时计算逐元素掩码，以极少计算时间换取显著的 HBM 内存 I/O 节省。
5. **长序列扩展性验证**（Scaling Validation）：在 **16K、32K、128K** 等超长序列长度下全面剖析并验证调优配置的性能扩展表现。

### Slide 111 · 推荐阅读材料（Reading Material）

![Slide 111：FlashAttention 系列论文与 Tokamax 开源项目推荐阅读列表](/assets/slides/lec11-pallas-splash-attention/slide-111.jpg)

- **奠基性论文**（Earlier Work）
  - Flash Attention Paper（Dao et al., 2022，[https://arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)）
  - Flash Attention - 2 Paper（Dao, 2023）
  - Flash Attention - 3 Paper（Shah et al., 2024）
- **Tokamax 开源库**
  - [https://github.com/openxla/tokamax](https://github.com/openxla/tokamax)
