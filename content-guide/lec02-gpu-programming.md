<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 模型到算子下沉</div>
    <p>所有神经网络层最终分解为矩阵乘法、逐元素与归约三类底层算子，是 GPU 高度并行化的计算基础。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. GPU 微架构与互连</div>
    <p>拆解 SM、4 分区 128 核、寄存器与共享 L1/L2 缓存，对比 A100/H100/B200 算力、带宽与 NVLink 拓扑。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. SIMT 与 Warp 调度</div>
    <p>理解 Grid → Block → Warp → Thread 映射、32 线程锁步执行与零开销上下文切换如何隐藏访存延迟。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. CUDA 内存与核函数</div>
    <p>掌握 <code>cudaMalloc</code>/<code>cudaMemcpy</code>/<code>cudaFree</code>、Hopper TMA 异步拷贝，以及 1D/2D/3D 核函数索引推导。</p>
  </div>
</div>

## 1. 从大语言模型到 GPU 底层算子

### 1.1 自回归语言模型回顾与规模化系统挑战

大语言模型的核心建模范式是**自回归条件概率分解**：给定长度为 $T$ 的 token 序列 $x_{1..T}$，联合概率表示为逐步预测下一个 token 的连乘（详见 [Lecture 01：LLM 系统导论](../lec01-intro/)）：

$$
P(x_{1..T}) = \prod_{t=1}^{T} P(x_{t+1} \mid x_{1..t})
$$

在任意解码步 $t$，解码器读取前缀上下文 $x_{<t}$ 并输出词表上的条件概率分布 $P(x_t \mid x_{<t})$。例如输入 `[BOS] Pgh is a city of` 时，模型为候选词分配概率：`bridges` 对应 $0.6$，`corn` 对应 $0.02$，依此类推。

2016 至 2026 年间，主流模型参数规模沿对数坐标从亿级跃升至万亿级以上：从早期的 Transformer、GPT-1、GPT-2，到百亿至千亿级的 GPT-3、Gopher、PaLM，再到近年来的 GPT-4、LLaMA 3.1、DeepSeek-V3、Qwen3、Kimi K2 与 DeepSeek-V4-Pro，规模跨越四个数量级（$10^0\text{ B} \to 10^4\text{ B}$）。支撑这一扩展曲线的核心在于同时沿**模型**（Model）、**数据**（Data）与**设备**（Device）三个维度推进，进而直接引出底层系统的三项硬性目标与四大工程支柱：

| 维度 | 核心系统要求 | 工程落地焦点 |
| :--- | :--- | :--- |
| **三大加速目标** | 更快的计算（Faster computation） | 提升芯片峰值 FLOPS 利用率（如 GPU / Tensor Core） |
| | 更快的数据搬运（Faster data movement） | 压缩片外显存（HBM/GDDR）与主机内存（PCIe）访存瓶颈 |
| | 更快的设备间通信与协同（Faster communication & coordination） | 借助 NVLink、高速网卡与集合通信算法降低多卡同步开销 |
| **四大系统支柱** | 编程模型（Programming Model） | 屏蔽硬件细节同时暴露足够并行度（CUDA、Triton、Pallas） |
| | 延迟与吞吐（Latency / Throughput） | 兼顾单请求响应速度与集群总体算力产出 |
| | 可靠性（Reliability） | 万卡长周期训练中的容错与检查点恢复 |
| | 安全性（Security） | 模型权重保护、租户隔离与推理安全边界 |

### 1.2 神经网络层如何下沉为三类基础算子

以**在线电影评论情感分类**（Text Classification：正面 / 负面 / 中性）为例：

- 正面样本：`"Spider-Man is an almost-perfect extension of the experience of reading comic-book adventures."`
- 负面样本：`"It was a boring! It was a waste of a movie to even be made. It should have been called a family reunion."`

考虑一个处理输入短句 `"It is a good movie"` 的简单前馈神经网络，其前向计算按顺序经过 6 个网络层：

```text
"It is a good movie"
  ──► Embedding (查表)
  ──► Average Pooling (句向量平均)
  ──► Linear (线性变换)
  ──► ReLU (非线性激活)
  ──► Linear (分类投影)
  ──► Softmax (概率归一化)
```

把每个网络层的数学定义展开后，就能清晰看到高层抽象是如何下沉到底层计算算子的：

<div class="formula-card">
<div class="box-label">前馈网络逐层数学展开与算子映射</div>

设输入句子包含 $L$ 个 token 索引 $(w_1, \dots, w_L)$，嵌入矩阵 $E \in \mathbb{R}^{V \times d}$，两层线性权重分别为 $W_1 \in \mathbb{R}^{h \times d}, b_1 \in \mathbb{R}^{h}$ 与 $W_2 \in \mathbb{R}^{C \times h}, b_2 \in \mathbb{R}^{C}$：

1. **Embedding（查表）**：按索引取出词向量 $e_t = E[w_t] \in \mathbb{R}^d$，本质是按索引寻址的**内存读取**（Gather）。
2. **Average Pooling（平均池化）**：$\bar{e} = \frac{1}{L}\sum_{t=1}^{L} e_t$，本质是沿序列维的**归约求和**（Reduce Sum）接**逐元素缩放**（Scale）。
3. **Linear（线性层）**：$z_1 = W_1 \bar{e} + b_1$，在批量输入 $X \in \mathbb{R}^{B \times d}$ 下变为 $Z_1 = X W_1^\top + \mathbf{1} b_1^\top$，核心为**矩阵乘法**（GEMM）加偏置。
4. **ReLU（激活层）**：$a_1 = \max(0, z_1)$，对每个分量独立施加非线性映射，属于**逐元素算子**（Element-wise）。
5. **Linear（输出层）**：$z_2 = W_2 a_1 + b_2 \in \mathbb{R}^{C}$，同样是**矩阵乘法**。
6. **Softmax（归一化）**：$p_k = \frac{\exp(z_{2,k})}{\sum_{j=1}^{C} \exp(z_{2,j})}$，由逐元素指数运算、**归约求和**（实际实现中先做归约求最大值以防溢出）与逐元素除法组成。

</div>

由此可见，无论上层网络是简单的 MLP 还是万亿参数的 Transformer，最终都可以规约为三类最核心的底层计算算子：

1. **矩阵乘法（Matrix Multiplication / GEMM）**：计算密度最高，决定峰值算力上限。
2. **逐元素算子（Element-wise Ops）**：如加法（`add`）、缩放（`scale`）、`ReLU`，数据间无依赖，天然完全并行。
3. **归约算子（Reduce Ops）**：如求和（`sum`）、均值（`avg`）、最大值（`max`），需要跨元素聚合，对并行同步与访存模式极为敏感。

这三类算子共同的特征是**极高的数据并行度**（成千上万个元素或输出位置同时执行相同运算），这正是 GPU 相较 CPU 占据压倒性优势的根本原因。

---

## 2. GPU 硬件架构与服务器互连拓扑

### 2.1 计算设备对比：CPU vs. GPU vs. FPGA

当前主流计算设备可分为三类：**CPU**（面向低延迟串行控制流与复杂分支）、**GPU**（面向高吞吐大规模数据并行）与 **FPGA**（可编程硬件逻辑，适合定制低延迟流水线）。先对比典型服务器级 CPU 与工作站级 GPU 的核心参数：

| 指标 | Intel Xeon 8593Q（CPU） | AMD EPYC 9754（CPU） | NVIDIA RTX A6000（GPU） | A6000 / EPYC 9754 倍数 |
| :--- | :--- | :--- | :--- | :--- |
| **物理核心 / 硬件线程** | 64 核 / 128 线程 | 128 核 / 256 线程 | 10,752 CUDA 核 | 线程并发度 $42\times$ |
| **主频（Clock）** | 2.2 GHz | 2.25 GHz | 1.8 GHz | $0.80\times$ |
| **末级缓存 / 显存** | 320 MB L3 | 256 MB L3 | 48 GB GDDR6（6 MB L2） | — |
| **FP32 峰值算力** | — | 576 GFLOPS | 38.7 TFLOPS | **$67.2\times$** |
| **热设计功耗（TDP）** | — | 360 W | 300 W | $0.83\times$ |
| **单位功耗算力（能效比）** | — | 1.60 GFLOPS/W | 129.0 GFLOPS/W | **$80.6\times$** |

一张单卡 NVIDIA RTX A6000（38.7 TFLOPS）的算力已经超过 2001 年全球排名第一的超级计算机（ASCI White，峰值约 12.3 TFLOPS）。尽管 GPU 主频（1.8 GHz）低于 CPU（2.25 GHz），但通过把绝大部分芯片面积投入算术逻辑单元（ALU）而非分支预测器和超大 L3 缓存，GPU 在更低功耗下获得了近两个数量级的吞吐与能效领先。

<details class="problem-details">
<summary>数学推导：从核心数与主频验证 CPU 与 A6000 的峰值 FP32 算力</summary>
<div class="details-body">

每个 FP32 算术单元支持**融合乘加指令**（FMA，Fused Multiply-Add：$d = a \times b + c$），单时钟周期可完成 **2 次浮点运算**（1 次乘法 + 1 次加法）。因此峰值 FP32 算力满足：

$$
\text{Peak FLOPS}_{\text{FP32}} = N_{\text{cores}} \times f_{\text{clock}} \times 2
$$

- **NVIDIA RTX A6000（GA102）**：拥有 84 个 SM，每个 SM 含 128 个 FP32 核心，故总核心数 $N_{\text{cores}} = 84 \times 128 = 10{,}752$。在标称频率 $f_{\text{clock}} = 1.8\text{ GHz}$ 下：
  $$
  \text{Peak FLOPS}_{\text{A6000}} = 10{,}752 \times 1.8 \times 10^9 \times 2 = 38{,}707.2\text{ GFLOPS} \approx 38.7\text{ TFLOPS}
  $$
- **AMD EPYC 9754（标量基准）**：128 核、$2.25\text{ GHz}$ 下的标量 FMA 算力基准为：
  $$
  128 \times 2.25 \times 10^9 \times 2 = 576\text{ GFLOPS}
  $$
- **能效比对比**：
  $$
  \frac{38{,}700\text{ GFLOPS} / 300\text{ W}}{576\text{ GFLOPS} / 360\text{ W}} = \frac{129.0}{1.60} \approx 80.6\times
  $$

</div>
</details>

### 2.2 现代 GPU 计算服务器与卡间互连拓扑

单卡显存和算力无法满足大模型训练，工程上通常将多张 GPU 集成于单台多路服务器节点内。以下为课程实验室一台典型 4U GPU 服务器的完整配置（CX4860s-EK9）：

| 子系统 | 具体硬件配置 | 系统级总量 / 角色 |
| :--- | :--- | :--- |
| **机箱形态** | CX4860s-EK9 4U 服务器 | 容纳双路 CPU 与 8 张双槽 GPU |
| **主机处理器（CPU）** | 2× AMD EPYC 9354 | 双路 NUMA 拓扑，负责数据预处理与核函数调度 |
| **系统内存（RAM）** | 16× 64 GB DDR5 | 共 1 TB 主机内存，缓存数据集与模型检查点 |
| **本地存储（SSD）** | 4× Intel D7-P5520 15.36 TB Gen4 NVMe | 共 61.44 TB 高速本地存储 |
| **计算加速器（GPU）** | 8× NVIDIA RTX A6000（48 GB） | 共 384 GB 聚合显存、~310 TFLOPS FP32 |
| **高速卡间互连** | 4× 2-slot NVLink 桥接器 | 将 8 张 GPU 两两直连为 4 组高速互连对 |

服务器内部的互连带宽差异巨大，直接决定了多卡并行时的通信瓶颈：

<div class="compare-grid">
  <div class="compare-card">
    <h4>PCIe Gen4 ×16 通道</h4>
    <p>单通道速率为 <strong>2 GB/s</strong>，16 通道单向总带宽为：</p>
    <p>$$16\text{ lanes} \times 2\text{ GB/s} = 32\text{ GB/s}$$</p>
    <p>同时承担主机与 GPU 间的数据拷贝，以及未配 NVLink 的 GPU 间通信。</p>
  </div>
  <div class="compare-card">
    <h4>NVLink（A6000 3rd-Gen）</h4>
    <p>GPU 间点对点专用高速链路，双向带宽可达 <strong>112.5 GB/s</strong>（约 PCIe Gen4 ×16 单向带宽的 $3.5\times$）。</p>
    <p>绕过 PCIe Switch 与 CPU 根复合体，大幅降低延迟与带宽争用。</p>
  </div>
</div>

<div class="intuition-box">
<div class="box-label">为什么服务器互连拓扑直接影响大模型训练？</div>

在**数据并行训练**（Data Parallel，详见 [Lecture 12：分布式数据并行](../lec12-data-parallel/)）中，每一步反向传播结束后，所有 GPU 必须通过 AllReduce 交换并聚合整份模型梯度。如果两张 GPU 之间通过 NVLink 直连，梯度可以 $112.5\text{ GB/s}$ 高速流转；若跨越 PCIe Switch 甚至跨双路 CPU 的 NUMA 互连总线，不仅带宽骤降至 $\le 32\text{ GB/s}$，还会与主机数据加载争抢通路，使通信时间成为整个训练步的主导瓶颈。

</div>

### 2.3 三代数据中心 GPU 架构演进：Ampere → Hopper → Blackwell

面向大规模 AI 训练与推理，NVIDIA 数据中心旗舰 GPU 从 Ampere（A100）演进至 Hopper（H100）与 Blackwell（B200），其核心演进逻辑是**在更低数值精度上爆发式扩展 Tensor Core 算力，同时同步拉升 HBM 容量与显存带宽**：

| 规格指标 | Ampere（NVIDIA A100） | Hopper（NVIDIA H100） | Blackwell（NVIDIA B200） | B200 / A100 提升 |
| :--- | :--- | :--- | :--- | :--- |
| **FP64（标量）** | 9.7 TFLOPS | 34 TFLOPS | 37 TFLOPS | $3.8\times$ |
| **FP64 Tensor Core** | 19.5 TFLOPS | 67 TFLOPS | 37 TFLOPS | $1.9\times$ |
| **FP32（标量）** | 19.5 TFLOPS | 67 TFLOPS | 75 TFLOPS | $3.8\times$ |
| **FP32 Tensor Core（TF32）** | 312 TFLOPS | 989 TFLOPS | 2.2 PFLOPS | $7.1\times$ |
| **FP16 / BF16 Tensor Core** | 624 TFLOPS | 1,979 TFLOPS | 4.5 PFLOPS | $7.2\times$ |
| **INT8 Tensor Core** | 1,248 TOPS | 3,958 TOPS | 9 POPS | $7.2\times$ |
| **FP8 Tensor Core** | — | 3,958 TFLOPS | 9 PFLOPS | H100 引入 FP8 |
| **FP4 Tensor Core** | — | — | 18 PFLOPS | B200 引入 FP4 |
| **GPU 显存容量与类型** | 80 GB HBM2e | 80 GB HBM3 | 192 GB HBM3e | $2.4\times$ |
| **显存带宽（Bandwidth）** | 2 TB/s | 3.2 TB/s | 最高 7.7 TB/s | $3.85\times$ |

> **规格口径说明**：上表沿用课程讲义与 NVIDIA 官方规格表的标称口径，其中 Tensor Core 峰值包含 **2:4 结构化稀疏**（Structured Sparsity）加速系数（稠密矩阵乘法峰值取表值的一半，例如 A100 FP16 稠密为 312 TFLOPS，H100 FP16 稠密为 989 TFLOPS，B200 FP16 稠密为 2.25 PFLOPS）。H100 首次在硬件层原生引入 **FP8**（E4M3 / E5M2）运算单元，B200 进一步引入 **FP4** Tensor Core，以翻倍算力并减半显存占用。

<details class="problem-details">
<summary>延伸推导：从上表计算三代 GPU 的算术强度拐点（Ridge Point）</summary>
<div class="details-body">

在 Roofline 性能模型中，判定一个算子是**计算受限**（Compute-bound）还是**显存带宽受限**（Memory-bound）的关键阈值是硬件的**算术强度拐点**（Ridge Point）：

$$
\mathrm{AI}_{\text{ridge}} = \frac{\text{Peak Compute (FLOPS)}}{\text{Memory Bandwidth (Bytes/s)}} \quad [\text{FLOPs/Byte}]
$$

取各代 GPU 的**稠密 FP16/BF16 Tensor Core 算力**（即标称稀疏值的一半）与对应 HBM 带宽计算：

- **A100**：$\mathrm{AI}_{\text{ridge}} = \frac{312\text{ TFLOPS}}{2.0\text{ TB/s}} = 156\text{ FLOPs/Byte}$
- **H100**：$\mathrm{AI}_{\text{ridge}} = \frac{989.5\text{ TFLOPS}}{3.2\text{ TB/s}} \approx 309\text{ FLOPs/Byte}$
- **B200**：$\mathrm{AI}_{\text{ridge}} = \frac{2250\text{ TFLOPS}}{7.7\text{ TB/s}} \approx 292\text{ FLOPs/Byte}$

**系统启示**：从 A100 到 H100/B200，计算吞吐的增长速度（约 $7\times$）远超显存带宽的增长速度（约 $3.8\times$），导致算术强度门槛翻倍至约 $300\text{ FLOPs/Byte}$。这意味着在现代 GPU 上，简单地把数据从显存搬到核心只算一次加法的逐元素算子（$\mathrm{AI} < 1\text{ FLOP/Byte}$）会严重受限于显存带宽，必须依赖**算子融合**、**片上 Shared Memory 复用**（见 [Lecture 03](../lec03-gpu-acceleration/)）与 **FlashAttention**（见 [Lecture 19](../lec19-flashattention/)）来提高片上数据复用率。

</div>
</details>

### 2.4 片上微架构拆解：从全芯片到 SM 内部

一张 GPU 芯片并非一块铁板，而是由大量结构完全相同的**流式多处理器**（Streaming Multiprocessor，简称 **SM**）、所有 SM 共享的 **L2 Cache** 以及外围的**显存控制器**共同构成：

- **NVIDIA RTX A6000（GA102 架构）**：
  - **84 个 SM**（Streaming Multiprocessors）；
  - **6 MB L2 Cache**（全芯片所有 SM 共享）；
  - **12 个显存控制器**，每个位宽 32-bit，合计总显存位宽 $12 \times 32 = 384\text{-bit}$。
- **NVIDIA H100（GH100 架构）**：
  - **132 个 SM**（SXM5 形态）或 **114 个 SM**（PCIe 形态），搭配 **80 GB HBM3** 显存与全新 FP8 Tensor Core。

继续放大单个 **SM** 的内部结构，可以看到 A6000 与 H100 共享高度规整的 **4 分区**（4 Partitions）设计：

```text
┌────────────────────────────── 单个 SM ──────────────────────────────┐
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ │
│  │ Partition 0  │ │ Partition 1  │ │ Partition 2  │ │ Partition 3  │ │
│  │ 32 Cores     │ │ 32 Cores     │ │ 32 Cores     │ │ 32 Cores     │ │
│  │ (32 threads) │ │ (32 threads) │ │ (32 threads) │ │ (32 threads) │ │
│  │ 64 KB Regs   │ │ 64 KB Regs   │ │ 64 KB Regs   │ │ 64 KB Regs   │ │
│  └──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘ │
│            ↕                    ↕                    ↕               │
│  ┌────────────────────────────────────────────────────────────────┐  │
│  │   共享片上 SRAM：Shared L1 Cache / Shared Memory               │  │
│  │   • A6000 (GA102): 128 KB / SM     • H100 (GH100): 256 KB / SM │  │
│  └────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
```

| 单个 SM 内部组件 | NVIDIA RTX A6000（GA102） | NVIDIA H100（GH100） | 设计意义 |
| :--- | :--- | :--- | :--- |
| **分区数（Partitions）** | 4 个分区 | 4 个分区 | 每个分区配独立 Warp 调度器与发射端口 |
| **每分区核心数** | 32 核（对应 32 线程） | 32 核（对应 32 线程） | 与 32 线程的 Warp 粒度 1:1 对齐 |
| **单 SM 总核心数** | $4 \times 32 = 128$ 核 | $4 \times 32 = 128$ 核 | 每周期可完成 128 次 FP32 运算（FMA 下 256 FLOPs） |
| **寄存器文件（Register File）** | 每分区 64 KB（共 256 KB / SM） | 每分区 64 KB（共 256 KB / SM） | 片上访问速度最快的线程私有存储（共 65,536 个 32-bit 寄存器） |
| **共享 L1 / Shared Memory** | **128 KB / SM** | **256 KB / SM** | H100 容量翻倍，支持更大分块（Tiling）驻留片上 |

<details class="problem-details">
<summary>数学验证：A6000 的 384-bit 显存位宽与 768 GB/s 显存带宽如何得出？</summary>
<div class="details-body">

A6000 采用 12 个 32-bit GDDR6 显存控制器，单引脚等效数据速率为 $16\text{ Gbps}$：

1. **总总线位宽**：$12 \times 32\text{ bit} = 384\text{ bit} = \frac{384}{8}\text{ Bytes} = 48\text{ Bytes/transfer}$。
2. **理论峰值带宽**：
   $$
   \text{Bandwidth}_{\text{A6000}} = 48\text{ Bytes} \times 16 \times 10^9\text{ transfers/s} = 768\text{ GB/s}
   $$

这一数值正好对应后文第 3.4 节数据搬运拓扑中标注的 GPU 显存带宽 `768 GB/s`。

</div>
</details>

---

## 3. GPU 异构执行模型：SIMT、线程层次与 Warp 调度

### 3.1 异构编程模型：Host 与 Device

CUDA 采用**异构协同编程模型**，同一份程序被划分为在两个处理器上协作运行的两部分：

- **CPU 端（Host，主机）**：运行常规 C++ 串行逻辑，负责分配设备显存、发起主机与设备间的数据搬运，并异步或同步地启动 GPU 核函数。
- **GPU 端（Device，设备）**：运行**CUDA 核函数**（CUDA Kernel），在成千上万个线程上以极高并发执行数据并行计算。

先看一个最简向量加法核函数（Vector Addition）：

```cuda
__global__ void VecAddKernel(int* A, int* B, int* C, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

int main() {
    VecAddKernel<<<1, N>>>(A, B, C, N);
}
```

尽管 `VecAddKernel` 的函数体写法看起来像一段**串行代码**，但在运行时 GPU 会同时拉起成千上万个（$10^4+$ 量级）线程实例并行执行同一份代码体；每个线程凭借独一无二的线程编号 `i` 定位并计算自己负责的那一份数据元素 `C[i] = A[i] + B[i]`。

### 3.2 SIMT 执行模型与三级线程层次

GPU 的底层执行范式称为 **SIMT**（Single Instruction, Multiple Threads，单指令多线程）。为了将百万级逻辑线程规整地映射到有限的物理 SM 上，CUDA 定义了严格的三级软件抽象层次，并与物理硬件形成清晰的一一对应：

| 软件编程层次 | 构成关系 | 对应的物理硬件映射 | 协作与同步范围 |
| :--- | :--- | :--- | :--- |
| **Grid（网格）** | 一次核函数启动所创建的全部线程块集合 | 整张 **GPU** | 全局显存可见，通常无跨块硬件屏障 |
| **Thread Block（线程块）** | 由若干线程组成（1D/2D/3D，总数 $\le 1024$） | 绑定到**单个 SM** 执行（不可跨 SM 拆分） | 共享同一块 Shared Memory，可调用 `__syncthreads()` 同步 |
| **Warp（线程束）** | SM 自动将线程块按连续 32 个线程切分而成 | 映射到 SM 内的一个 **Partition（32 核）** | 硬件调度与指令发射的最小基本单位 |
| **Thread（线程）** | 执行核函数代码的单个逻辑执行流 | 占用 Partition 内的单个 ALU 与私有寄存器 | 拥有独立的寄存器状态与程序计数器（PC） |

> **关键调度约束**：一个 Thread Block 一旦被分派到某个 SM，其整个生命周期都会驻留在该 SM 上，直到块内全部线程执行完毕；而一个 SM 只要寄存器与共享内存足够，可以**同时驻留多个 Thread Block**，相互交错执行以压满流水线。

### 3.3 Warp 执行机制：为什么恰好是 32 个线程？

当一个 Thread Block 被指派到某个 SM 后，SM 会将其划分为若干个 **Warp**（线程束）。**Warp 是 GPU 创建、管理、调度和执行线程的真正硬件单位**，每个 Warp 固定包含 **32 个线程**。

<div class="intuition-box">
<div class="box-label">核心追问（Slide 28）：为什么每个 Warp 固定为 32 个线程？</div>

Warp 大小取 32 并非随意约定，而是微架构面积、指令吞吐与访存效率三方权衡的最优解：

1. **与 SM 分区硬件宽度 1:1 匹配**：每个 SM 的 4 个分区各含 32 个 FP32 核心，因此每个分区在一个周期内恰好可以为 1 个 Warp 的 32 条线程同时发射并执行同一条指令；整个 SM 4 个分区在同一周期可并行推进 **4 个 Warp**（128 条线程）。
2. **与片外缓存行对齐**：32 条线程各读取一个 4 字节（`float` / `int`）元素时，合并后恰好为 $32 \times 4\text{ B} = 128\text{ B}$，正好填满一个标准 GPU L1/L2 缓存行（Cache Line），避免带宽浪费。
3. **分摊取指开销与分支发散的折中**：Warp 越大，多个线程均摊同一套取指/译码电路的硬件开销越低；但一旦 Warp 内遇到 `if-else` 分支发散（Warp Divergence），不同路径必须串行掩码执行，Warp 过大会显著放大发散损耗并浪费小型任务的尾块算力。

</div>

单个 Warp 的运行时行为具备以下四个关键机制：

1. **锁步发射与独立分支**：同一 Warp 内的 32 个线程从相同的程序地址启动，每周期共同执行一条指令；但每个线程拥有各自的程序计数器（PC）与私有寄存器，允许在条件语句处独立分支（发散时硬件屏蔽非激活线程，逐分支串行执行后再重新汇合）。
2. **上下文全程驻留片上**：在 Warp 的整个生命周期内，其执行上下文（程序计数器、所有私有寄存器、所属块的 Shared Memory）始终保存在 SM 片上存储中，**无需像 CPU 线程切换那样将寄存器压栈写回内存**。
3. **零开销即时切换（Instant Context Switch）**：正因上下文常驻片上，SM 的 Warp 调度器（Warp Scheduler）在每个时钟周期都可以零延迟地从所有驻留 Warp 中挑选一个**就绪（Active & Ready）**的 Warp 发射指令。当 Warp 1 发起高延迟全局显存读取而停顿时，调度器下一周期立刻切换去执行 Warp 2、Warp 3、Warp 4——这就是 GPU 用**海量并发隐藏访存延迟**的本质原理。
4. **4 个 Warp 并行执行**：单个 SM 内有 4 个分区（Partition 1–4），因此同一时刻可在单 SM 上物理并行执行 4 个 Warp；而 SM 上总共能同时驻留多少个 Warp（即**占用率 Occupancy**），取决于每个线程消耗的寄存器数与每个 Block 申请的 Shared Memory 容量。

<div class="formula-card">
<div class="box-label">SM 驻留线程块数与占用率（Occupancy）约束推导</div>

设单个 SM 的硬件资源上限为：最大寄存器数 $R_{\text{SM}}$（如 65,536 个 32-bit 寄存器）、最大共享内存 $S_{\text{SM}}$（如 A6000 为 128 KB、H100 为 256 KB）、最大驻留 Warp 数 $W_{\max}$、最大驻留 Block 数 $B_{\max}$。若核函数每个 Block 含 $T_b$ 个线程（即 $W_b = \lceil T_b / 32 \rceil$ 个 Warp），每线程使用 $r$ 个寄存器，每 Block 使用 $s$ 字节共享内存，则单个 SM 最多能同时驻留的 Block 数为：

$$
B_{\text{active}} = \min\!\left( B_{\max},\; \left\lfloor \frac{W_{\max}}{W_b} \right\rfloor,\; \left\lfloor \frac{R_{\text{SM}}}{T_b \cdot r} \right\rfloor,\; \left\lfloor \frac{S_{\text{SM}}}{s} \right\rfloor \right)
$$

对应的理论占用率为 $\text{Occupancy} = \frac{B_{\text{active}} \cdot W_b}{W_{\max}}$。由此可见，单个核函数如果申请了过多寄存器或共享内存，就会直接拉低 $B_{\text{active}}$，导致 SM 上可供切换隐藏延迟的活跃 Warp 不足。

</div>

### 3.4 CPU–GPU 数据搬运瓶颈与 `nvcc` 编译流程

数据在主机与 GPU 之间的三级带宽存在量级鸿沟（以实验室 A6000 服务器为例）：

```text
┌───────────────────┐    64 ~ 512 GB/s     ┌───────────────────┐
│        CPU        │ ◄──────────────────► │   System Memory   │
└─────────┬─────────┘                      └───────────────────┘
          │
          │  PCIe Gen4 ×16 : 32 GB/s   ◄── 系统级最大吞吐瓶颈！
          ▼
┌───────────────────┐      768 GB/s        ┌───────────────────┐
│   GPU (84 SMs)    │ ◄──────────────────► │  GPU Memory (48G) │
└───────────────────┘                      └───────────────────┘
```

- **GPU 片外显存带宽**（A6000 为 `768 GB/s`，H100 为 `3.2 TB/s`，B200 高达 `7.7 TB/s`）是 **PCIe Gen4 ×16 带宽**（`32 GB/s`）的 **$24\times$ 至 $240\times$**。
- **核心工程铁律**：尽量将数据常驻在 GPU 显存中连续完成多步计算，避免在 CPU 与 GPU 之间高频来回拷贝中间张量；否则通信时间会彻底淹没 GPU 带来的计算加速。

在工程实践中，包含 Host 与 Device 代码的 `.cu` 源文件使用 NVIDIA 编译器 **`nvcc`** 编译。若需要将 CUDA 算子打包为供 Python（如 `ctypes`、PyBind11 或作业中的 MiniTorch 后端）调用的动态链接库，标准编译命令为：

```bash
nvcc -o output.so --shared src.cu -Xcompiler -fPIC
```

- `nvcc` 自动分离源文件中的主机端 C++ 代码与设备端核函数代码，分别编译为 CPU 机器码与 GPU PTX / SASS 指令；
- `--shared` 指示生成共享动态库 `.so`；
- `-Xcompiler -fPIC` 将位置无关代码（Position-Independent Code）标志透传给底层主机 C++ 编译器（如 `g++`），这是构建共享库的必要参数。

---

## 4. CUDA 显存层级、内存操作与 Hopper 异步拷贝

### 4.1 标准五步 CUDA 程序执行生命周期

一个完整的 CUDA 异构计算流程遵循严格且清晰的五步闭环：

1. **<span class="step-badge">Step 1</span>分配设备显存**：CPU 调用 `cudaMalloc` 在 GPU 全局显存中申请缓冲区；
2. **<span class="step-badge">Step 2</span>主机到设备拷贝（H2D）**：CPU 调用 `cudaMemcpy(..., cudaMemcpyHostToDevice)` 将输入数据经 PCIe 传至 GPU 显存；
3. **<span class="step-badge">Step 3</span>启动 GPU 核函数**：CPU 以 `Kernel<<<Dg, Db>>>(...)` 配置网格与线程块维度，在 GPU 上并行执行计算；
4. **<span class="step-badge">Step 4</span>设备到主机拷贝（D2H）**：CPU 调用 `cudaMemcpy(..., cudaMemcpyDeviceToHost)` 将结果取回系统内存；
5. **<span class="step-badge">Step 5</span>释放设备显存**：CPU 调用 `cudaFree` 归还 GPU 显存，防止显存泄漏。

### 4.2 设备内存分配、释放与拷贝 API 详解

#### 1. 分配 GPU 显存：`cudaMalloc`

```cuda
cudaError_t cudaMalloc(void** devPtr, size_t size);
```

- `devPtr`：指向设备指针变量的**二级指针**（用于回填分配到的 GPU 显存首地址）；
- `size`：请求分配的字节数（`size_t`）；
- 返回值 `cudaError_t` 用于判断分配是否成功（如显存不足时返回 `cudaErrorMemoryAllocation`）。分配出的全局显存对核函数中的所有线程均可见。

```cuda
int *dA;
cudaMalloc(&dA, n * sizeof(int));

float *dB;
cudaMalloc(&dB, n * sizeof(float));
```

<div class="intuition-box">
<div class="box-label">为什么必须传二级指针 <code>&amp;dA</code>？（Slide 35 内存布局拆解）</div>

变量 `dA` 本身存放在 **CPU 主机内存**中（例如位于主机地址 `306`），它保存的**值**是一个指向 **GPU 显存**的地址（例如 GPU 地址 `12`，对应连续的 GPU 内存区间 `[12, 13, 14, 15, 16]`）。因为 C 语言采用值传递，且 `cudaMalloc` 已将返回值用于报告错误码 `cudaError_t`，所以必须把 `dA` 在主机内存中的地址 `&dA`（`306`）传给 `cudaMalloc`，函数才能往主机地址 `306` 处写入新分配的 GPU 地址 `12`。**切忌在 CPU 代码中直接解引用 `*dA`**，因为 `12` 是 GPU 虚拟地址空间中的地址，主机直接解引用会触发段错误（Segfault）。

</div>

#### 2. 释放 GPU 显存：`cudaFree`

```cuda
cudaError_t cudaFree(void *devPtr);
```

- `devPtr`：待释放的设备显存指针。每次 `cudaMalloc` 都必须配对 `cudaFree`，切勿遗漏，否则在训练迭代中会迅速耗尽显存触发 OOM。

#### 3. 跨设备数据搬运：`cudaMemcpy`

```cuda
cudaError_t cudaMemcpy(void* dst, const void* src,
                       size_t count, cudaMemcpyKind kind);
```

- `dst`：目标内存地址；
- `src`：源内存地址；
- `count`：拷贝字节数；
- `kind`：传输方向枚举，最常用为 `cudaMemcpyHostToDevice`（CPU → GPU）与 `cudaMemcpyDeviceToHost`（GPU → CPU）。

```cuda
cudaMemcpy(dGPU, hCpu, n * sizeof(int), cudaMemcpyHostToDevice);
```

> **同步语义提示**：标准 `cudaMemcpy` 对主机而言是阻塞调用，在数据传输完成前 CPU 不会继续往下执行；并且它会隐式等待此前同一流中已提交的核函数执行完毕后再拷贝结果。

### 4.3 GPU 三级存储层次

CUDA 向程序员暴露了与硬件对应的三级核心存储空间（详见 [Lecture 03：GPU 性能加速](../lec03-gpu-acceleration/) 的深度调优实践）：

| 存储层级 | 声明方式 | 物理位置 | 可见作用域 | 生命周期 | 相对访问速度 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **寄存器（Registers）** | 核函数内普通局部变量 | SM 片上（每分区 64 KB） | 仅单个 **Thread** 私有 | 随该线程结束销毁 | **最快**（~1 周期） |
| **共享内存（Shared Memory）** | `__shared__` 修饰符 | SM 片上 SRAM（与 L1 共用 128/256 KB） | 同一 **Thread Block** 内全部线程共享 | 随该线程块结束销毁 | **极快**（低延迟、高片上带宽） |
| **全局显存（Global Memory）** | `cudaMalloc` 分配 | 片外 HBM / GDDR（经 L2 缓存） | 整个 **Grid** 所有线程均可访问 | **跨多次核函数启动持续有效**（直至 `cudaFree` 或进程退出） | **最慢**（数百周期延迟） |

### 4.4 Hopper 架构新特性：TMA 与异步执行模型

在传统的 Ampere 及更早架构中，将数据从全局显存搬运到片上共享内存时，需要由 SM 内的常规线程逐个计算多维张量地址并发起加载指令，既消耗寄存器又挤占算力周期。NVIDIA H100（Hopper）在硬件层面引入了 **TMA**（Tensor Memory Accelerator，张量内存加速器）与异步屏障协同机制：

```cuda
void cuda::memcpy_async(
    void* destination,
    void const* source,
    Shape size,
    cuda::barrier<Scope, CompletionFunction>& barrier
);

// 线程在等待期间可执行其他独立计算，需要消费数据时再等待屏障就绪：
barrier.wait();
```

- **硬件自主搬运**：单个线程只需向 TMA 硬件引擎提交一次多维张量分块（`Shape size`）的异步拷贝描述符，TMA 即可在后台独立完成多维地址计算、越界填零与 Global Memory $\leftrightarrow$ Shared Memory 之间的高吞吐 DMA 搬运，释放 SM 核心与寄存器。
- **计算与访存深度重叠**：借助 `cuda::barrier` 的到达/等待机制，消费者 Warp 可以在 Tensor Core 计算当前 Tile 的同时，由生产者异步预取下一个 Tile；待 `barrier.wait()` 返回后无缝消费新数据。这一硬件特性正是现代高性能算子（如 FlashAttention-3，见 [Lecture 19](../lec19-flashattention/)）榨干 Hopper 算力的关键基础。

---

## 5. CUDA 核函数定义、维度配置与多维索引推导

### 5.1 函数空间修饰符与设备内建坐标变量

因为主机代码与设备代码共存在同一 `.cu` 文件中，CUDA 提供三类函数修饰符明确指示函数的**调用位置**与**执行位置**：

| 修饰符关键字 | 调用位置（Call on） | 执行位置（Execute on） | 关键规则 |
| :--- | :--- | :--- | :--- |
| `__global__` | Host（CPU） | Device（GPU） | 定义核函数入口，返回类型必须为 `void`，通过 `<<<Dg, Db>>>` 启动 |
| `__device__` | Device（GPU） | Device（GPU） | 设备端辅助子函数，仅能被核函数或其他 `__device__` 函数调用 |
| `__host__` | Host（CPU） | Host（CPU） | 普通 C++ 主机函数（默认修饰符）；可与 `__device__` 同时标注以双端编译 |

核函数启动后，编译器会为每个 GPU 线程自动注入四个只读内建变量（均包含 `.x`、`.y`、`.z` 三个分量），使每个线程都能确定自身在网格中的精确坐标：

| 内建变量 | 类型 | 含义 | 取值范围 |
| :--- | :--- | :--- | :--- |
| `gridDim` | `dim3` | Grid 的三维尺寸（各维度的 Block 数量） | 正整数 |
| `blockIdx` | `uint3` | 当前 Block 在 Grid 中的三维索引 | `0 <= blockIdx.{x,y,z} < gridDim.{x,y,z}` |
| `blockDim` | `dim3` | Block 的三维尺寸（各维度的线程数量） | 正整数，且 $x \cdot y \cdot z \le 1024$ |
| `threadIdx` | `uint3` | 当前 Thread 在所属 Block 中的三维索引 | `0 <= threadIdx.{x,y,z} < blockDim.{x,y,z}` |

### 5.2 启动配置 `<<<Dg, Db>>>` 与向上取整公式证明

主机在运行时通过三重尖括号语法指定网格与线程块的几何维度：

```cuda
dim3 Dg(4, 2, 1);
dim3 Db(8, 8, 1);
kernelFuncName<<<Dg, Db>>>(args);
```

- `Dg` 与 `Db` 既可以是 `dim3` 结构体，也可以直接传单个 `int`（传入整数 `k` 等价于 `dim3(k, 1, 1)`，未指定维度默认为 `1`）；
- **Grid 总块数**：$N_{\text{blocks}} = D_g.x \times D_g.y \times D_g.z$（上例为 $4 \times 2 \times 1 = 8$ 个 Block）；
- **每 Block 总线程数**：$N_{\text{threads/block}} = D_b.x \times D_b.y \times D_b.z \le 1024$（硬性硬件上限；上例为 $8 \times 8 \times 1 = 64$ 线程/块，总计 $512$ 线程）。

当待处理向量长度为任意正整数 $n$、每块固定分配 `threads_per_block` 个线程时，主机端标准块数计算写法为：

```cuda
// n: 向量长度
int n = 1024;
int threads_per_block = 256;
int num_blocks = (n + threads_per_block - 1) / threads_per_block;
VecAddKernel<<<num_blocks, threads_per_block>>>(dA, dB, dC, n);
```

<details class="problem-details">
<summary>数学证明：为什么整数向上取整公式写作 <code>(n + B - 1) / B</code>？</summary>
<div class="details-body">

设待处理元素数 $n \in \mathbb{Z}^+$，每块线程数 $B \in \mathbb{Z}^+$。我们需要分配的最小块数应满足 $N_{\text{blocks}} \cdot B \ge n$，即 $N_{\text{blocks}} = \lceil n / B \rceil$。按 $n$ 除以 $B$ 的余数分两种情形讨论（C/C++ 正整数除法为向下取整 $\lfloor \cdot \rfloor$）：

1. **整除情形（$n = k B,\; k \in \mathbb{Z}^+$）**：
   $$
   \left\lfloor \frac{n + B - 1}{B} \right\rfloor = \left\lfloor \frac{kB + B - 1}{B} \right\rfloor = \left\lfloor k + 1 - \frac{1}{B} \right\rfloor = k = \left\lceil \frac{n}{B} \right\rceil
   $$
   若错误地写成 `n / B + 1`，在此情形下会多分配一个完全空闲的线程块。
2. **非整除情形（$n = k B + r,\; 1 \le r \le B - 1$）**：
   因为 $1 \le r \le B - 1$，有 $B \le r + B - 1 \le 2B - 2 < 2B$，故 $\left\lfloor \frac{r + B - 1}{B} \right\rfloor = 1$：
   $$
   \left\lfloor \frac{n + B - 1}{B} \right\rfloor = \left\lfloor k + \frac{r + B - 1}{B} \right\rfloor = k + 1 = \left\lceil \frac{n}{B} \right\rceil
   $$

**越界保护的必要性**：在非整除情形下，总启动线程数为 $(k + 1) B > n$，最后一个线程块末尾的 $B - r$ 条线程计算出的全局下标 $i \ge n$。若核函数中省略了 `if (i < n)` 判断，这些尾部线程就会读写非法显存地址，引发静默数据损坏或非法访存崩溃（`cudaErrorIllegalAddress`）。

</div>
</details>

### 5.3 1D 向量加法完整工程实现

将核函数与五步主机封装组合起来，即可得到完整的向量加法 CUDA 实现（对应 Slide 24 & 52）：

```cuda
__global__ void VecAddKernel(int* A, int* B, int* C, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

void VecAddCUDA(int* Acpu, int* Bcpu, int* Ccpu, int n) {
    int *dA, *dB, *dC;
    cudaMalloc(&dA, n * sizeof(int));
    cudaMalloc(&dB, n * sizeof(int));
    cudaMalloc(&dC, n * sizeof(int));

    cudaMemcpy(dA, Acpu, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, Bcpu, n * sizeof(int), cudaMemcpyHostToDevice);

    int threads_per_block = 256;
    int num_blocks = (n + threads_per_block - 1) / threads_per_block;
    VecAddKernel<<<num_blocks, threads_per_block>>>(dA, dB, dC, n);

    cudaMemcpy(Ccpu, dC, n * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
}
```

### 5.4 2D 矩阵加法与合并访存伏笔

对于 $N \times N$ 方阵逐元素相加，可直接使用二维 Grid 与二维 Block 映射行、列坐标（官方交互 Notebook 见 [CUDA_Code_Examples.ipynb](https://github.com/llmsystem/llmsys_code_examples/blob/main/simple_cuda_demo/CUDA_Code_Examples.ipynb)，可上传至 Google Colab 直接运行）：

```cuda
// Slide 49：2D 矩阵加法核函数（基础单块版本 N = 32）
__global__ void MatAddKernel(float* A, float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    C[i * N + j] = A[i * N + j] + B[i * N + j];
}

int main() {
    int N = 32;
    dim3 threads_per_block(N, N); // 32 * 32 = 1024 线程，恰好达到单块上限
    int num_blocks = 1;
    MatAddKernel<<<num_blocks, threads_per_block>>>(dA, dB, dC, N);
}
```

当矩阵边长 $n$ 超过 32 时，扩展为多 Block 启动的完整主机端封装（对应 Slide 53，注意实际编译时需确保 `MatAddKernel` 的指针元素类型与主机端 `int*`/`float*` 一致）：

```cuda
void MatAddCUDA(int* Acpu, int* Bcpu, int* Ccpu, int n) {
    int *dA, *dB, *dC;
    cudaMalloc(&dA, n * n * sizeof(int));
    cudaMalloc(&dB, n * n * sizeof(int));
    cudaMalloc(&dC, n * n * sizeof(int));

    cudaMemcpy(dA, Acpu, n * n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, Bcpu, n * n * sizeof(int), cudaMemcpyHostToDevice);

    int THREADS = 32;
    int BLOCKS = (n + THREADS - 1) / THREADS;
    dim3 threads(THREADS, THREADS); // 32 * 32 = 1024 <= 1024
    dim3 blocks(BLOCKS, BLOCKS);

    MatAddKernel<<<blocks, threads>>>(dA, dB, dC, n);

    cudaMemcpy(Ccpu, dC, n * n * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
}
```

<div class="intuition-box">
<div class="box-label">两处关键工程细节：越界检查与合并访存方向</div>

1. **通用维度下的越界保护**：当 $n$ 不是 `THREADS`（32）的整数倍时，必须在 `MatAddKernel` 访问数组前加上二维边界守卫 `if (i < N && j < N)`。
2. **合并访存（Memory Coalescing）伏笔**：C/C++ 中二维矩阵按行优先展平，相邻内存地址对应列下标递增（`j` 递增）。而在 CUDA 中，同一个 Warp 内的 32 条连续线程是沿 `threadIdx.x` 最快变化的！若按 `i = ...x, j = ...y` 写法访问 `A[i * N + j]`，同一 Warp 内相邻线程的访存跨度为 $N$ 个元素（跨行跳跃访问，带宽利用率暴跌）。工程高性能写法应令 **`row = blockIdx.y * blockDim.y + threadIdx.y`**、**`col = blockIdx.x * blockDim.x + threadIdx.x`**，访问 `A[row * N + col]`，使同一 Warp 的 32 条线程恰好读取连续 128 字节缓存行（详见 [Lecture 03：GPU 性能加速](../lec03-gpu-acceleration/)）。

</div>

### 5.5 3D 网格展平与 A6000 并行度实战分析

对于三维张量或体数据，可以同时启用 `x`、`y`、`z` 三个维度（对应 Slide 50–51）：

```cuda
__global__ void fullKernel(float* din, float* dout) {
    int block_id = blockIdx.x
                 + blockIdx.y * gridDim.x
                 + blockIdx.z * gridDim.x * gridDim.y;

    int block_offset = block_id * blockDim.x * blockDim.y * blockDim.z;

    int thread_offset = threadIdx.x
                      + threadIdx.y * blockDim.x
                      + threadIdx.z * blockDim.x * blockDim.y;

    int tid = block_offset + thread_offset;
    dout[tid] = func(din[tid]);
}

int main() {
    dim3 threads_per_block(2, 4, 8);
    dim3 blocks_per_grid(2, 3, 4);
    fullKernel<<<blocks_per_grid, threads_per_block>>>(some_input, some_output);
}
```

<div class="formula-card">
<div class="box-label">3D 坐标到 1D 全局线程号（tid）的双射展平公式</div>

按 `x` 维最快变化、`y` 维次之、`z` 维最慢变化的混合进制编码，任意合法三维块坐标 $(b_x, b_y, b_z)$ 与块内线程坐标 $(t_x, t_y, t_z)$ 映射到唯一线性编号：

$$
\begin{aligned}
\text{block\_id} &= b_x + b_y \cdot G_x + b_z \cdot (G_x G_y) \in [0,\; G_x G_y G_z - 1] \\
\text{thread\_offset} &= t_x + t_y \cdot B_x + t_z \cdot (B_x B_y) \in [0,\; B_x B_y B_z - 1] \\
\text{tid} &= \text{block\_id} \cdot (B_x B_y B_z) + \text{thread\_offset} \in [0,\; G_x G_y G_z B_x B_y B_z - 1]
\end{aligned}
$$

其中 $(G_x, G_y, G_z) = (\texttt{gridDim.x}, \texttt{gridDim.y}, \texttt{gridDim.z})$，$(B_x, B_y, B_z) = (\texttt{blockDim.x}, \texttt{blockDim.y}, \texttt{blockDim.z})$。由于 $\text{thread\_offset}$ 严格小于步长 $B_x B_y B_z$，该映射为严格**一一对应（双射）**，无重复且无空洞。

</div>

<details class="problem-details">
<summary>课堂思考题解答（Slide 50）：上述 3D 配置能在 NVIDIA A6000 上全部同时运行吗？</summary>
<div class="details-body">

先统计该次启动的规模：
- **总 Block 数**：$2 \times 3 \times 4 = 24$ 个 Block；
- **每 Block 线程数**：$2 \times 4 \times 8 = 64$ 条线程（$= 64 / 32 = 2$ 个 Warp）；
- **全局总线程数**：$24 \times 64 = 1{,}536$ 条线程。

对照 **NVIDIA RTX A6000（GA102）** 硬件资源进行逐项核对：
1. **SM 数量**：A6000 拥有 **84 个 SM**，而本核函数仅启动 24 个 Block（$24 \le 84$），完全可以每个 SM 分配 1 个 Block，甚至还有 $84 - 24 = 60$ 个 SM 处于完全空闲状态。
2. **单 SM 同步发射宽度**：每个 SM 有 4 个分区、共 128 个 FP32 核心，单周期可同时并行执行 4 个 Warp（128 条线程）；而每个 Block 仅有 2 个 Warp（64 条线程），只用到了所在 SM 一半的发射分区。
3. **结论**：**完全可以同时运行**，1,536 条线程不仅能全部驻留片上，甚至可以在同一个时钟周期内物理同步执行。但从性能工程角度看，这种配置严重欠载——仅使用了 $24 / 84 \approx 28.6\%$ 的 SM 与 $1{,}536 / 10{,}752 \approx 14.3\%$ 的 FP32 核心，且每 SM 仅 2 个 Warp 无法有效隐藏访存延迟。

</div>
</details>

---

## 6. 核心脉络总结、延伸阅读与工程自测

<div class="takeaway">

**本讲核心脉络总结（Slides 54–56）**

1. **神经网络到算子**：神经网络由多层堆叠构成，每层定义输入/输出向量或嵌入的变换；所有层的计算最终分解为矩阵乘法、逐元素与归约等底层算子，交由 GPU、CPU 或 FPGA 等计算设备执行。
2. **GPU 硬件与线程映射**：GPU 由众多 **SM**（每 SM 含 4 个 32 核分区与共享 L1 缓存）、全片共享的 **L2 缓存**及片外显存构成；软件线程组织为 **Grid → Thread Block → Warp**，每个线程块在单个 SM 上拆分为 32 线程的 Warp 并行调度。
3. **CUDA 编程基本功**：围绕四类基础操作展开——显存分配与释放（`cudaMalloc` / `cudaFree`）、跨设备数据搬运（`cudaMemcpy`）、指定网格与块维度在 SM 上启动线程（`<<<Dg, Db>>>`），以及在核函数内利用内建坐标变量定位并操作全局显存数据。

</div>

### 延伸阅读与课程实践

- **教材精读**：Wen-mei W. Hwu, David B. Kirk, Izzat El Hajj, *Programming Massively Parallel Processors (4th Edition)*, Chapters 2, 3, 4（CMU 学生可通过 [O'Reilly 校园通道](https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/?sso_link=yes&sso_link_from=cmu-edu)免费阅读）。
- **示例代码**：课程官方示例仓库 [CUDA_Code_Examples.ipynb](https://github.com/llmsystem/llmsys_code_examples/blob/main/simple_cuda_demo/CUDA_Code_Examples.ipynb)（支持 Google Colab 直接运行）。
- **课程作业与下节衔接**：
  - 实战作业：[Assignment 1 官网主页](https://llmsystem.github.io/llmsystemhomework/) 与本站配套精讲 [Assignment 1：CUDA 并行核函数编程](../hw1-cuda/)；
  - 进阶优化：下一讲 [Lecture 03：GPU 性能加速](../lec03-gpu-acceleration/) 将深入 Shared Memory 分块矩阵乘、并行归约、Warp 同步与合并访存优化。

### 工程自测（Quiz 1.2 核心演练）

<details class="problem-details">
<summary>自测 1：假设向量长度为 n = 1000，选择每块 256 线程启动 VecAddKernel，一共启动了多少个线程？产生多少个 Warp？有多少线程会被 if (i &lt; n) 拦截？</summary>
<div class="details-body">

- **Block 数量**：$\lfloor (1000 + 256 - 1) / 256 \rfloor = \lfloor 1255 / 256 \rfloor = 4$ 个 Block。
- **总启动线程数**：$4 \times 256 = 1{,}024$ 条线程。
- **总 Warp 数**：每个 Block 包含 $256 / 32 = 8$ 个 Warp，共 $4 \times 8 = 32$ 个 Warp。
- **被越界守卫拦截的线程数**：$1{,}024 - 1{,}000 = 24$ 条线程（位于第 3 号 Block 的最后一个 Warp 中，编号为 `i = 1000..1023`）。该 Warp 会发生一次轻微的尾部发散，其中 8 条线程执行加法，24 条线程被屏蔽空转。

</div>
</details>

<details class="problem-details">
<summary>自测 2：为什么把线程块大小设为 100（非 32 的倍数）会浪费硬件算力？设为 32 相比设为 128 在单 SM 上又有什么劣势？</summary>
<div class="details-body">

1. **Block 大小为 100 时**：SM 按 32 线程切分 Warp，需要分配 $\lceil 100 / 32 \rceil = 4$ 个 Warp（共 128 个硬件槽位），其中第 4 个 Warp 仅有 $100 - 96 = 4$ 条有效线程，其余 28 个硬件计算通道全程空转，造成明显的通道浪费。因此工程上 Block 总线程数几乎总是 **32 的整数倍**。
2. **Block 大小为 32 vs. 128**：每 SM 拥有 4 个分区，若单块只有 32 线程（1 个 Warp），则需要 SM 同时调度至少 4 个不同的 Block 才能填满 4 个分区；一旦受限于单个 SM 的最大 Block 驻留数上限（或同步粒度），每块仅 32 线程往往难以喂满硬件，而选择 **128 或 256**（4 或 8 个 Warp）既能自然覆盖单 SM 的 4 个执行分区，又留有充裕的寄存器与共享内存调度弹性。

</div>
</details>

<details class="problem-details">
<summary>自测 3：在 fullKernel 的 3D 配置（blocks_per_grid(2,3,4), threads_per_block(2,4,8)）下，若某线程坐标为 blockIdx = (1, 2, 1)、threadIdx = (1, 3, 2)，它的全局线性编号 tid 是多少？</summary>
<div class="details-body">

代入第 5.5 节的 3D-to-1D 展平公式（$G_x = 2, G_y = 3, G_z = 4$；$B_x = 2, B_y = 4, B_z = 8$）：

1. **计算 `block_id`**：
   $$
   \text{block\_id} = 1 + 2 \times 2 + 1 \times (2 \times 3) = 1 + 4 + 6 = 11
   $$
2. **计算 `block_offset`**：每块 $2 \times 4 \times 8 = 64$ 条线程，故
   $$
   \text{block\_offset} = 11 \times 64 = 704
   $$
3. **计算 `thread_offset`**：
   $$
   \text{thread\_offset} = 1 + 3 \times 2 + 2 \times (2 \times 4) = 1 + 6 + 16 = 23
   $$
4. **全局线性编号 `tid`**：
   $$
   \text{tid} = 704 + 23 = 727 \in [0, 1535]
   $$

</div>
</details>

<details class="problem-details">
<summary>自测 4：一段主机代码连续循环 1000 次：每次在循环体内对一个仅执行 50 微秒的轻量向量加法都调用 cudaMalloc → H2D cudaMemcpy → VecAddKernel → D2H cudaMemcpy → cudaFree。最主要的性能瓶颈在哪里？如何改造？</summary>
<div class="details-body">

1. **核心瓶颈**：不是 GPU 计算本身，而是三类主机-设备协同开销——① `cudaMalloc` / `cudaFree` 的显存页表分配与隐式同步开销；② 每轮往返 PCIe（仅 `32 GB/s`）的数据搬运延迟远大于 GPU 内部显存访问（`768 GB/s` 起）与核函数计算时间；③ 逐次同步阻塞导致 GPU 长期处于空闲等待状态。
2. **标准改造方案**：
   - 将 `cudaMalloc` / `cudaFree` 移至循环外部一次性预分配（或使用显存池 / Caching Allocator）；
   - 将数据保留在 GPU 显存中连续执行全部 1000 步迭代，仅在循环开始前拷贝一次输入、结束后拷贝一次最终结果；
   - 若多步之间确实需要流式传输新批次数据，改用锁页内存（Pinned Memory）+ 异步拷贝（`cudaMemcpyAsync` / Hopper TMA）配合 CUDA Stream 实现传输与计算重叠。

</div>
</details>
