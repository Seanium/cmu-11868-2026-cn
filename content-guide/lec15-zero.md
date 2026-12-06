<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 混合精度显存账本</div>
    <p>量化拆解 DDP 单卡显存构成（$16N$ / $20N$ 静态状态 + 激活 + 临时缓冲与碎片），揭示优化器状态占据 75%–80% 显存的结构性冗余。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · ZeRO-1/2/3 三级分片</div>
    <p>沿优化器状态（$P_{os}$）、梯度（$P_{os+g}$）、参数（$P_{os+g+p}$）逐级切分冗余，逐拍追踪 NCCL ReduceScatter、Reduce、AllGather 与 Broadcast 生命周期。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · 通信量与显存定量界</div>
    <p>从 Ring 集合通信第一性原理推导 ZeRO-1/2 零额外通信（$2\Psi$）与 ZeRO-3 $1.5\times$ 通信（$3\Psi$）的精确代价，并结合交互模拟器验证千亿级切分拐点。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · ZeRO-R、ZeRO++ 与 3D 并行</div>
    <p>整合分区激活重计算、定长缓冲区、显存碎片整理、ZeRO++ 低比特量化/分层通信，以及 ZeRO + PP + TP 三维并行拓扑映射。</p>
  </div>
</div>

本讲聚焦大规模分布式训练中的核心显存瓶颈，以 **DeepSpeed ZeRO**（Rajbhandari et al., SC 2020）及其通信演进 **ZeRO++**（Wang et al., ICLR 2024）为主线，系统拆解如何在保持数据并行高计算效率的同时，将模型状态显存冗余消除至线性可扩（$1/K$）。前序集合通信与数据并行基础见 [Lecture 12 · 分布式数据并行 DDP](../lec12-data-parallel/)，张量与流水线并行见 [Lecture 13 · 模型并行训练](../lec13-model-parallel/)，单卡动态显存复用见 [Lecture 08 · GPU 上的 Transformer 加速](../lec08-transformer-acc/)，配套分布式训练实验见 [Assignment 5 · 分布式训练](../hw5-distributed/)。

---

## 一、分布式训练的效率-显存困境

### 1. 数据并行（DDP）与模型并行（MP）的根本权衡

在多卡分布式训练中，标准数据并行（Distributed Data Parallel, DDP）将训练数据按批维度切分给各个计算节点，每次迭代严格执行四步闭环：

```text
Data ──(1. Partition)──▶ [Worker 0 | Worker 1 | Worker 2 | Worker 3]
                                │ (2. Forward + Backward: 计算各自 local grad)
                                ▼
                     [local grad 0..3]
                                │ (3. AllReduce: 聚合计算全局平均梯度)
                                ▼
                     [param update 0..3]  (4. 各卡独立更新本地完整参数与优化器状态)
```

与之相对，模型并行（Model Parallelism）将模型本身的计算与显存拆分到多张 GPU 上，典型形式包括按层切分的**流水线并行**（Pipeline Parallelism, PP）与按算子矩阵行列切分的**张量并行**（Tensor Parallelism, TP）。两类并行范式在硬件效率与显存效率上呈现尖锐互补：

| 并行范式 | 核心优势 | 核心短板 | 实测瓶颈证据 |
| :--- | :--- | :--- | :--- |
| **模型并行**（TP / PP） | **显存效率高**：参数、梯度与优化器状态天然分摊至多卡 | **计算/通信效率低**：层内 AllReduce 或跨阶段激活通信频繁，易受跨机互联带宽拖累 | 使用 Megatron-LM 跨节点训练 **40B** 模型时，仅能达到硬件峰值算力的 **5%** |
| **数据并行**（DDP） | **计算/通信效率高**：前反向完全独立，梯度同步粒度粗且易于与反向计算重叠 | **显存效率极低**：每张 GPU 都冗余保存一整份完整模型状态 | 单卡无法容纳百亿/千亿参数模型的静态状态，训练直接触发 OOM |

<div class="intuition-box">
<div class="box-label">核心问题定义</div>

分布式训练显存优化的核心目标是：**保留 DDP 的计算图独立性与高算力利用率，同时消除各卡之间完全重复的模型状态存储**，使原本只能靠跨节点模型并行勉强运行的百亿至万亿参数模型，能够在数据并行维度上实现显存容量随卡数 $K$ 线性扩展。

</div>

---

## 二、混合精度 DDP 的显存构成与定量账本

### 1. 混合精度 Adam 训练的逐项显存拆解

现代大语言模型训练普遍采用 **FP16/BF16 计算 + FP32 参数更新** 的混合精度范式。设模型总参数量为 $N$（部分文献记作 $\Phi$），批大小为 $b$，序列长度为 $\text{len}$，层数为 $n_{\text{layer}}$，隐藏维度为 $d$。

在标准 **Adam** 优化器下，参数 $x_t$、一阶动量 $m_t$ 与二阶原始矩（方差估计）$v_t$ 的第 $t+1$ 步更新规则为：

<div class="formula-card">
<div class="box-label">Adam 优化器更新方程</div>

$$
\begin{aligned}
m_{t+1} &= \beta_1 m_t + (1 - \beta_1)\nabla \ell(x_t) \\
v_{t+1} &= \beta_2 v_t + (1 - \beta_2)\bigl(\nabla \ell(x_t)\bigr)^2 \\
\hat{m}_{t+1} &= \frac{m_{t+1}}{1 - \beta_1^{t+1}}, \qquad \hat{v}_{t+1} = \frac{v_{t+1}}{1 - \beta_2^{t+1}} \\
x_{t+1} &= x_t - \frac{\eta}{\sqrt{\hat{v}_{t+1}} + \epsilon}\,\hat{m}_{t+1}
\end{aligned}
$$

> **勘误注记**：课程第 6 页幻灯片在 $m_{t+1}$ 一式中误将加号写为减号 $m_{t+1} = \beta_1 m_t - (1 - \beta_1)\nabla\ell(x_t)$；由于末行参数更新已执行减法 $x_{t+1} = x_t - \dots \hat{m}_{t+1}$，标准梯度下降方向要求 $m_{t+1}$ 沿 $+\nabla\ell(x_t)$ 做指数移动平均。

</div>

为何混合精度训练不能直接用 FP16 维护优化器状态？根源在于 FP16 仅有 **10 位尾数**（机器精度 $\approx 2^{-10} \approx 9.77 \times 10^{-4}$）和 **5 位指数**（最小正规数 $2^{-14} \approx 6.1 \times 10^{-5}$）：当学习率 $\eta \sim 10^{-4}$ 时，单步更新量 $\Delta x = \eta \hat{m}_{t+1}/(\sqrt{\hat{v}_{t+1}} + \epsilon)$ 往往远小于权重本身 $x_t$ 的最后一位精度（ULP），在 FP16 下相加会直接发生**精度吞噬（Swamping / Underflow）**，导致参数停滞不更新。因此，优化器必须在 **FP32（4 字节/参数）** 下维护主权重副本与动量/方差状态。

由此，单卡在混合精度 DDP 下需要存储的显存可分为**模型状态**（Model States）与**剩余状态**（Residual States）两大类：

| 显存类别 | 具体组成 | 精度 | 单卡字节公式（参数量 $N$） | 占静态状态比例（$M=16$ / $M=12$） |
| :--- | :--- | :---: | :--- | :---: |
| **模型参数（Parameters）** | 前反向计算所用低精度权重 | FP16 | $2N$ | 10.0% / 12.5% |
| **反向梯度（Gradients）** | 反向传播生成的低精度局部梯度 | FP16 | $2N$ | 10.0% / 12.5% |
| **优化器状态（Optimizer States）** | FP32 主参数（$4N$）、FP32 一阶动量 $m$（$4N$）、FP32 二阶方差 $v$（$4N$）；若保留独立 FP32 梯度副本则再加 $4N$ | FP32 | $M \cdot N$（$M = 16$ 或 $12$） | **80.0% / 75.0%** |
| **前向激活（Activations）** | 各层前向保存的中间隐藏状态（供反向求导） | FP16 | 简化主项 $2 \cdot b \cdot \text{len} \cdot n_{\text{layer}} \cdot d$（实际含注意力与 FFN 中间张量） | 随 $b, \text{len}$ 动态增长 |
| **临时缓冲区（Temporary Buffers）** | AllReduce 或梯度范数计算前展平融合的连续张量缓冲 | FP16/FP32 | 取决于单次融合规模 | 峰值突刺 |
| **显存碎片（Fragmentation）** | 长短生命周期张量交错分配导致的不可用空洞 | — | 极端情况下可达总显存的 **30%** | 隐性浪费 |

<div class="intuition-box">
<div class="box-label">两种常见口径统一：$20N$（$M=16$）与 $16N$（$M=12$）为何相差 $4N$？</div>

阅读讲义与原始论文时，容易遇到两个略有差异的静态显存系数，二者完全源于**是否长期驻留一份独立的 FP32 梯度副本**：

- **讲义 $20N$ 口径（$M = 16$，对应 Slide 6 / 11 / 12）**：优化器状态计入 FP32 参数（$4N$）+ **FP32 梯度（$4N$）** + FP32 动量（$4N$）+ FP32 方差（$4N$）= $16N$，加上 FP16 参数（$2N$）与 FP16 梯度（$2N$），总计 **$20N + \text{act}$**。许多分布式框架在开启梯度累加（Gradient Accumulation）时会常驻 FP32 梯度缓存以防低精度累加溢出，正对应此口径。
- **ZeRO 原论文 $16N$ 口径（$M = 12$，对应 Slide 17 / 71 基准表与下方模拟器）**：优化器仅常驻 FP32 主参数、动量与方差三项（$12N$），反向梯度以 FP16 存储并在优化器核函数内即时转为 FP32 消费，总计 **$16N + \text{act}$**。
- **广义表达（Slide 64）**：记优化器单参数占用 $M$ 字节（典型取 $M \in \{8, 12, 16\}$；如不维护 FP32 主权重或轻量优化器时 $M=8$），则单卡静态显存统一写为 **$(4 + M)N$**。

</div>

### 2. 16 层 Transformer 冗余视图与典型大模型实算

考虑一个 16 层 Transformer 在 2 张 GPU（`GPU0` 处理 `Data0`，`GPU1` 处理 `Data1`）上运行标准 DDP。若将每层的各部分显存绘制为网格单元，两张卡的显存布局完全镜像重复：

```text
GPU 0 (Data 0)                                  GPU 1 (Data 1)
[Layer 01 ... Layer 16]  ── FP16 Parameters     [Layer 01 ... Layer 16]  ── FP16 Parameters
[Layer 01 ... Layer 16]  ── FP16 Gradients      [Layer 01 ... Layer 16]  ── FP16 Gradients
[Layer 01 ... Layer 16]  ── FP32 Gradients      [Layer 01 ... Layer 16]  ── FP32 Gradients
[Layer 01 ... Layer 16]  ── FP32 Variance       [Layer 01 ... Layer 16]  ── FP32 Variance
[Layer 01 ... Layer 16]  ── FP32 Momentum       [Layer 01 ... Layer 16]  ── FP32 Momentum
[Layer 01 ... Layer 16]  ── FP32 Parameters     [Layer 01 ... Layer 16]  ── FP32 Parameters
  ▲ 绿区（FP32 优化器状态）占单卡静态显存的 75%–80%，且在 K 张卡上完全重复存储 K 份！
```

代入两个真实大语言模型参数规模，仅**静态模型状态**（尚未计入前向激活、临时缓冲区与碎片）就已远超单卡显存容量：

| 模型 | 参数量 $N$ | FP16 参数（$2N$） | FP16 梯度（$2N$） | 优化器状态（$16N$ / $12N$） | 单卡静态总显存（$20N$ 口径 / $16N$ 口径） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LLaMA-3 8B** | $8 \times 10^9$ | 16 GB | 16 GB | **128 GB** / 96 GB | **160 GB** / 128 GB |
| **GPT-3 175B** | $175 \times 10^9$ | 350 GB | 350 GB | **2,800 GB** / 2,100 GB | **3,500 GB** / 2,800 GB |

此外，实际训练中还必须警惕两项**非模型状态隐性开销**：
1. **临时缓冲区（Temporary Buffers）**：为提高通信带宽利用率，梯度 AllReduce 或全局梯度范数裁剪（Gradient Norm Clipping）通常将所有层的梯度拼接到一个扁平的连续缓冲（Flattened Buffer）中统一处理；对于 175B 模型，一次全量扁平化缓冲本身就可能瞬间吃掉数百 GB 显存。
2. **显存碎片（Memory Fragmentation）**：频繁分配与释放不同大小的短期张量（如前向激活、临时梯度），会与长期驻留张量（参数、优化器状态）交错排列，导致即便总空闲显存充足，仍因缺乏足够大的连续显存块而触发 OOM——极端情况下碎片浪费可达 **30%**。

---

## 三、显存优化技术路线与 ZeRO 三级分片

### 1. 四类主流显存优化路线对比

在深入 ZeRO 之前，先定位分布式训练显存压缩的四条正交工程路线：

| 优化路线 | 核心机制 | 显存收益 | 主要代价与局限 |
| :--- | :--- | :--- | :--- |
| **ZeRO 状态分片** | 跨数据并行卡切分优化器状态、梯度与参数 | 静态显存最高降低 **$K\times$**（如 7.5B 模型在 4 卡上从 **120 GB → 30 GB**） | Stage 1/2 零额外通信；Stage 3 通信量升至 DDP 的 $1.5\times$ |
| **激活显存压缩** | 激活重计算（Activation Checkpointing）与激活量化/压缩 | 将激活显存从 $O(n_{\text{layer}})$ 降至 $O(\sqrt{n_{\text{layer}}})$ 或更低 | 重计算引入约 $33\%$ 额外前向计算开销 |
| **CPU 卸载（CPU Offload）** | 将优化器状态或参数卸载至主机内存，按需通过 PCIe 搬运 | 突破单机 GPU 显存上限 | **CPU–GPU–CPU 往返传输可能占据高达 50% 的训练时间** |
| **显存高效优化器** | 维护更粗粒度的参数与梯度统计量（如 Adafactor 行列分解、8-bit Adam） | 直接缩小系数 $M$ | 可能引入超参敏感度变化或轻微收敛折损 |

**ZeRO**（Zero Redundancy Optimizer，实现于微软 **DeepSpeed**，并在 PyTorch 中演化为 **FSDP**）的核心思想是：**在数据并行 $K$ 张卡之间，按 $P_{os}$（优化器状态）→ $P_{os+g}$（梯度）→ $P_{os+g+p}$（参数）三个阶段逐步消除完全重复的状态副本**。

---

### 2. ZeRO Stage 1（$P_{os}$）：切分优化器状态

#### 设计洞察
在标准 DDP 中，所有 $K$ 张卡做完 `AllReduce` 后拿到完全相同的全局平均梯度，随后每张卡都在本地重复执行一模一样的 Adam 更新。既然优化器状态占静态显存的 $75\%$–$80\%$，完全可以将参数索引划分为 $K$ 个互不相交的分区，**每张 GPU 只存储并更新属于自己那 $1/K$ 分区的优化器状态**，更新完成后再把新的 FP16 参数同步回其他卡。

#### 逐拍执行流程（以 $K = 2$ 卡、16 层 Transformer 为例）

设 `GPU0` 负责前 8 层的优化器状态分区，`GPU1` 负责后 8 层的优化器状态分区。两张卡仍各自持有完整的 16 层 FP16 参数与 FP16 梯度缓冲：

| 步序 | 阶段与操作 | `GPU0` 行为 | `GPU1` 行为 | 涉及集合通信原语 |
| :---: | :--- | :--- | :--- | :---: |
| **1** | **前向传播（Forward）** | 用完整 FP16 参数处理 `Data0`，逐层生成激活与 `Loss0` | 用完整 FP16 参数处理 `Data1`，逐层生成激活与 `Loss1` | 无 |
| **2** | **反向传播（Backward）** | 从 `Loss0` 反向逐层计算全部 16 层的本地 FP16 梯度 | 从 `Loss1` 反向逐层计算全部 16 层的本地 FP16 梯度 | 无 |
| **3** | **梯度归约散射** | 收集 `GPU1` 的前 8 层梯度并求均值，写入本地前 8 层 **FP32 全局梯度** | 收集 `GPU0` 的后 8 层梯度并求均值，写入本地后 8 层 **FP32 全局梯度** | **`ncclReduceScatter`** |
| **4** | **局部优化器更新** | 仅对前 8 层依次更新 FP32 方差 → FP32 动量 → FP32 主参数 | 仅对后 8 层依次更新 FP32 方差 → FP32 动量 → FP32 主参数 | 无 |
| **5** | **权重降精度回写** | 将更新后的前 8 层 FP32 参数拷贝转为 FP16 参数 | 将更新后的后 8 层 FP32 参数拷贝转为 FP16 参数 | 无 |
| **6** | **参数全收集** | 广播自己更新好的前 8 层 FP16 权重，并接收后 8 层新权重 | 广播自己更新好的后 8 层 FP16 权重，并接收前 8 层新权重 | **`ncclAllGather`** |

```text
ZeRO-1 单步闭环通信视角（与 DDP AllReduce 完全同构）：
  本地全量 FP16 梯度 ──▶ [ncclReduceScatter] ──▶ 各卡仅持 1/K 全局梯度
                                                      │ (各卡仅更新 1/K 的 FP32 优化器状态与主权重)
                                                      ▼
  全卡完整新 FP16 权重 ◀── [ncclAllGather]  ◀── 各卡仅持 1/K 更新后 FP16 权重
```

#### 显存公式
$$
M_{\text{ZeRO-1}} = 2N + 2N + \frac{M \cdot N}{K} = 4N + \frac{M \cdot N}{K}
$$
当 $K$ 足够大时，单卡静态显存趋近于 $4N$：在 $M=12$ 口径下最高压缩 **$4\times$**（$16N \to 4N$）；在 $M=16$ 口径下最高压缩 **$5\times$**（$20N \to 4N$）。

---

### 3. ZeRO Stage 2（$P_{os+g}$）：进一步切分梯度

#### 设计洞察
在 ZeRO-1 中，每张卡在反向传播期间仍然保留了全部 $N$ 个参数的 FP16 梯度，直到反向彻底结束才做 `ReduceScatter`。但仔细观察反向传播的**严格逆序依赖**：当反向传播刚算完最后几层的梯度时，这些梯度对于不负责该分区的 GPU 而言，一旦通过归约发送给负责该分区的目标 GPU，**就再也没有任何用处了**，无需等到整张网络反传完毕，可以**立即释放**！

#### 逐拍执行流程（以 $K = 4$ 卡、分区 $M_0, M_1, M_2, M_3$ 为例）

将全部模型层由浅至深分为 4 个连续分区 $M_0, M_1, M_2, M_3$，分别由 `GPU0, GPU1, GPU2, GPU3` 永久持有其优化器状态与归约后的梯度：

1. **反传至最深分区 $M_3$**：`GPU0, 1, 2` 开辟临时缓冲计算 $M_3$ 的本地梯度；
2. **归约 $M_3$**：`GPU0, 1, 2` 执行 **`ncclReduce`**，将 $M_3$ 梯度归约求和并发送至负责人 `GPU3`；
3. **即时释放 $M_3$**：`GPU0, 1, 2` **立即删除**本地 $M_3$ 临时梯度，仅 `GPU3` 持久保留 $M_3$ 全局梯度；
4. **反传至 $M_2$**：`GPU0, 1, 3` 在临时缓冲中计算 $M_2$ 本地梯度 → 执行 **`ncclReduce`** 发送至负责人 `GPU2` → `GPU0, 1, 3` **立即删除** $M_2$ 临时梯度，仅 `GPU2` 保留；
5. **依次推进至 $M_1$ 与 $M_0$**：分别归约至 `GPU1` 与 `GPU0` 并即时释放非负责卡上的临时梯度；
6. **参数更新与同步**：每张卡各自用持久保留的 $1/K$ 梯度更新本地 $1/K$ 优化器状态与主权重，转为 FP16 后执行 **`ncclAllGather`** 同步最新权重。

```text
反向传播时间轴（从 Loss 端逆向推进）：
  计算 M3 梯度 ─▶ ncclReduce(M3 → GPU3) ─▶ GPU 0,1,2 释放 M3
  计算 M2 梯度 ─▶ ncclReduce(M2 → GPU2) ─▶ GPU 0,1,3 释放 M2
  计算 M1 梯度 ─▶ ncclReduce(M1 → GPU1) ─▶ GPU 0,2,3 释放 M1
  计算 M0 梯度 ─▶ ncclReduce(M0 → GPU0) ─▶ GPU 1,2,3 释放 M0
  结果：任一时刻各卡持久梯度仅 1/K，且梯度 Reduce 可与前一层反传计算并行重叠！
```

#### 显存公式
持久梯度从 $2N$ 压缩为 $\frac{2N}{K}$（忽略单个分桶临时缓冲的常数开销）：
$$
M_{\text{ZeRO-2}} = 2N + \frac{2N}{K} + \frac{M \cdot N}{K} = 2N + \frac{(2 + M)N}{K}
$$
当 $K \to \infty$ 时，单卡静态显存趋近于 $2N$：在 $M=12$ 口径下最高压缩 **$8\times$**（$16N \to 2N$），这正是课程 Slide 65 所强调的「不增加任何通信量即可获得最高 $8\times$ 显存缩减」；在 $M=16$ 口径下最高压缩 **$10\times$**（$20N \to 2N$）。

---

### 4. ZeRO Stage 3（$P_{os+g+p}$）：彻底切分模型参数

#### 设计洞察
当模型大到 $2N$ 本身就超过单卡显存上限（例如 GPT-3 175B 的 FP16 参数高达 350 GB）时，仅切分优化器状态与梯度已不够，必须连 **FP16 参数本身**也按 $K$ 份切分到各张 GPU 上。由于任何一层的前向与反向计算只在极短的时间窗口内用到该层的参数，ZeRO-3 采用**按需即时拉取、用完即毁**（Fetch-on-Demand & Discard-Immediately）的策略。

#### 逐拍执行流程（以 $K = 4$ 卡、参数分 4 段为例）

初始状态下，`GPU0` 仅持久化存储 Part 1 参数，`GPU1` 仅存储 Part 2，`GPU2` 仅存储 Part 3，`GPU3` 仅存储 Part 4。

**第一阶段：前向传播（Forward Pass）**
1. **Part 1**：`GPU0` 通过 **`ncclBroadcast`**（若按层内细粒度切片则为 `ncclAllGather`）将 Part 1 的 FP16 参数发送给 `GPU1, 2, 3` → 四张卡在各自本地数据上并行计算 Part 1 各层的前向输出与激活 → **`GPU1, 2, 3` 立即删除 Part 1 参数**，`GPU0` 保留自己的持久分片；
2. **Part 2**：`GPU1` 广播 Part 2 参数 → 四张卡计算 Part 2 前向 → `GPU0, 2, 3` 删除 Part 2 参数；
3. **Part 3**：`GPU2` 广播 Part 3 参数 → 四张卡计算 Part 3 前向 → `GPU0, 1, 3` 删除 Part 3 参数；
4. **Part 4**：`GPU3` 广播 Part 4 参数 → 四张卡计算 Part 4 前向并得出各自 Loss。

**第二阶段：反向传播（Backward Pass）**
1. **Part 4**：四张卡刚用完 Part 4 参数（无需二次广播，若已释放则由 `GPU3` 重广播）→ 计算 Part 4 局部梯度 → 按 ZeRO-2 方式将 Part 4 梯度 **`ncclReduce`** 至 `GPU3` → **`GPU0, 1, 2` 同时删除 Part 4 参数与梯度**；
2. **Part 3**：由于前向时非负责卡已经删掉了 Part 3 参数，`GPU2` 必须**再次广播** Part 3 参数给 `GPU0, 1, 3` → 四张卡计算 Part 3 局部梯度 → **`ncclReduce`** 梯度至 `GPU2` → **`GPU0, 1, 3` 同时删除 Part 3 参数与梯度**；
3. **Part 2 与 Part 1**：完全对称地依次由 `GPU1`、`GPU0` 重新广播参数 → 反向计算 → 梯度归约回负责人 → 非负责人删除临时参数与梯度。

**第三阶段：本地优化器更新**
- 此时每张 GPU 恰好手握自己负责那 $1/K$ 分区的**完整全局梯度、FP32 优化器状态与 FP16 参数**，直接本地完成 Adam 更新即可——**不再需要迭代末尾的 `AllGather`**（因为下一次迭代的前向传播会按需广播最新参数）。

#### 显存公式
模型状态全部三项均按 $K$ 均分，彻底消除随模型规模增长的常驻冗余项：
$$
M_{\text{ZeRO-3}} = \frac{2N}{K} + \frac{2N}{K} + \frac{M \cdot N}{K} = \frac{(4 + M)N}{K}
$$
静态显存随 GPU 数量 $K$ 实现严格**线性缩减**（$K\times$）。

---

## 四、显存与集合通信量的严格定量分析

### 1. 静态显存与通信量总表

设单份低精度模型参数（或梯度）的数据总量为 $\Psi$ 字节（即 FP16 下 $\Psi = 2N\text{ bytes}$）。在 $K$ 卡数据并行集群上，四种方案的显存占用与单步集合通信量对比如下：

| 方案 | 单卡静态显存公式（广义 $M$） | $M=12$ 口径 | $M=16$ 口径 | 最大显存压缩比（$M=12$） | 每步集合通信构成 | 单卡通信量（大 $K$ 近似） | 相对 DDP 通信倍数 |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: |
| **标准 DDP** | $4N + MN$ | $16N$ | $20N$ | $1\times$ | 梯度 `AllReduce`（= `ReduceScatter` + `AllGather`） | $2\Psi$ | $1.0\times$ |
| **ZeRO-1**（$P_{os}$） | $4N + \dfrac{MN}{K}$ | $4N + \dfrac{12N}{K}$ | $4N + \dfrac{16N}{K}$ | **$4\times$** | 梯度 `ReduceScatter` + 更新后权重 `AllGather` | $2\Psi$ | **$1.0\times$**（零额外开销） |
| **ZeRO-2**（$P_{os+g}$） | $2N + \dfrac{(2+M)N}{K}$ | $2N + \dfrac{14N}{K}$ | $2N + \dfrac{18N}{K}$ | **$8\times$** | 梯度逐分区 `Reduce`/`ReduceScatter` + 权重 `AllGather` | $2\Psi$ | **$1.0\times$**（零额外开销） |
| **ZeRO-3**（$P_{os+g+p}$） | $\dfrac{(4+M)N}{K}$ | $\dfrac{16N}{K}$ | $\dfrac{20N}{K}$ | **$K\times$**（线性） | 前向权重 `AllGather`/`Broadcast` + 反向权重 `AllGather`/`Broadcast` + 反向梯度 `ReduceScatter`/`Reduce` | **$3\Psi$** | **$1.5\times$** |

{% details 展开推导：基于 Ring 集合通信模型证明 ZeRO-1/2 零额外通信与 ZeRO-3 的精确通信比 %}

考虑 $K$ 张 GPU 组成的逻辑环（Ring）拓扑，单份全量模型参数（或全量梯度）的数据量为 $\Psi$ 字节，切分为 $K$ 个等长分片，每片大小为 $\Psi / K$ 字节。

**1. 三个基础集合原语的单卡发送/接收流量**
- **Ring ReduceScatter**：将各卡长度为 $\Psi$ 的向量规约求和并分散至各卡（每卡最终得到 $\Psi/K$）。共需 $K - 1$ 轮环上传输，每轮每张卡发送并接收一个分片（$\Psi/K$ 字节）。故单卡收发总流量（记单向传输量，即带宽瓶颈决定量）为：
  $$V_{\text{RS}} = (K - 1) \cdot \frac{\Psi}{K} = \frac{K - 1}{K}\Psi$$
- **Ring AllGather**：将各卡手握的 $\Psi/K$ 分片拼接为全卡共享的完整 $\Psi$ 向量。同样需 $K - 1$ 轮环上传输，每轮每卡收发 $\Psi/K$ 字节，故单卡单向流量为：
  $$V_{\text{AG}} = (K - 1) \cdot \frac{\Psi}{K} = \frac{K - 1}{K}\Psi$$
- **Ring AllReduce**：算法上严格等于一次 ReduceScatter 串联一次 AllGather：
  $$V_{\text{AR}} = V_{\text{RS}} + V_{\text{AG}} = 2\,\frac{K - 1}{K}\Psi \xrightarrow{K \gg 1} 2\Psi$$

**2. 逐阶段核对总通信量**
- **标准 DDP**：执行一次全梯度 `AllReduce`，通信量为：
  $$V_{\text{DDP}} = 2\,\frac{K - 1}{K}\Psi$$
- **ZeRO-1**：用一次全梯度 `ReduceScatter`（$\frac{K-1}{K}\Psi$）替代 AllReduce 的前半段，本地更新完 $1/K$ 参数后，再用一次 FP16 权重 `AllGather`（$\frac{K-1}{K}\Psi$）替代 AllReduce 的后半段。两者之和恰好与 DDP 完全相等：
  $$V_{\text{ZeRO-1}} = V_{\text{RS}}(\text{grad}) + V_{\text{AG}}(\text{param}) = 2\,\frac{K - 1}{K}\Psi = V_{\text{DDP}}$$
- **ZeRO-2**：把一次性大 `ReduceScatter` 拆为反向传播过程中按分区触发的 $K$ 次 `Reduce`（每次针对第 $i$ 个大小 $\Psi/K$ 的分片归约到负责人 GPU $i$）。对每张卡而言，累计发送非己分片 $(K-1)\cdot \frac{\Psi}{K}$、接收属己分片的归约结果总和亦等价于一次完整的 `ReduceScatter` 流量 $\frac{K-1}{K}\Psi$；末尾权重 `AllGather` 仍为 $\frac{K-1}{K}\Psi$。总计：
  $$V_{\text{ZeRO-2}} = 2\,\frac{K - 1}{K}\Psi = V_{\text{DDP}}$$
- **ZeRO-3**：
  1. 前向传播逐段收集/广播全部 $K$ 段参数：每张卡需获取不属于自己的 $K-1$ 段参数，流量 $V_{\text{fwd-param}} = \frac{K-1}{K}\Psi$；
  2. 反向传播需**再次**收集/广播参数（注：若最后一段参数在前向结束后立即接续反向则可省去第 $K$ 段的重拉取，通信量为 $\frac{K-1}{K}\cdot\frac{K-1}{K}\Psi$，大 $K$ 下仍趋近 $\Psi$）；
  3. 反向传播按分区 `ReduceScatter` 梯度：流量 $V_{\text{bwd-grad}} = \frac{K-1}{K}\Psi$；
  4. 优化器本地更新后无需再做 `AllGather`。
  三项相加得：
  $$V_{\text{ZeRO-3}} = 3\,\frac{K - 1}{K}\Psi \xrightarrow{K \gg 1} 3\Psi$$

**3. 澄清「$3\times$」与「$1.5\times$」的表述关系**
- 讲义 Slide 65 写「Total 3x communication overhead」是以**单份全模型参数体积 $\Psi$** 为基准单位（前向参数 $1\Psi$ + 反向参数 $1\Psi$ + 反向梯度 $1\Psi$ = $3\Psi$）；
- 而基线 DDP 本身已经需要 `ReduceScatter`（$1\Psi$）+ `AllGather`（$1\Psi$）= $2\Psi$。因此，ZeRO-3 相对于标准 DDP 的**净通信倍增比**严格为：
  $$\frac{V_{\text{ZeRO-3}}}{V_{\text{DDP}}} = \frac{3\,\frac{K-1}{K}\Psi}{2\,\frac{K-1}{K}\Psi} = \mathbf{1.5\times}$$

**4. 隐藏通信延迟的关键机制：异步预取与计算重叠**
在实际 DeepSpeed / FSDP 实现中，ZeRO-3 的前向/反向参数 `AllGather` 并非阻塞等待——系统会在计算第 $l$ 层时，在独立 CUDA Stream 上提前异步预取（Prefetch）第 $l+1$ 层的参数分片，同时将第 $l+1$ 层的梯度 `ReduceScatter` 与第 $l$ 层的反向矩阵乘并行重叠。只要单层计算耗时大于单层通信耗时（即高算术强度、足够大的微批大小与 NVLink 高带宽互联），这多出来的 $0.5\times$ 通信可以被大部分隐藏。

{% enddetails %}

### 2. 交互式验证：ZeRO Stage 0–3 显存与通信拐点模拟

下方的交互模拟器内置了经典 ZeRO 论文口径（$M = 12$，即 $2\Phi$ 参数 + $2\Phi$ 梯度 + $12\Phi$ 优化器状态 = $16\Phi$ 静态显存），可实时观察模型规模 $\Phi$、数据并行卡数 $N_d$（即 $K$）与 ZeRO Stage 之间的相变关系：

<div class="interactive-widget"><div data-widget="llmsys-zero-mem"></div></div>

**动手探索与拐点观察建议**：
1. **验证 7B 模型的单卡越界与 Stage 1 收益**：保持 $\Phi = 7\text{B}$、$N_d = 8$，将 Stage 从 `0 (DDP)` 拨至 `1 (ZeRO-1)`。观察静态显存如何从 `112.0 GB`（直接爆掉单卡 80 GB H100）骤降至 `38.5 GB`，同时每步集合通信量保持 `2.0Φ` 不变。
2. **定位 70B 模型的 Stage 2 显存硬地板**：将 $\Phi$ 拉至 `70B`、$N_d$ 拉至最大 `64`，停在 `Stage 2`。此时即使有 64 张卡，梯度与优化器状态合起来仅剩 `15.3 GB`，但未切分的 FP16 参数仍死死卡在 `140.0 GB`（单卡显存的不可压缩地板 $2\Phi$），单卡总计 `155.3 GB` 依然无法放入 80 GB H100。
3. **触发 Stage 3 线性缩放与通信相变**：紧接上一步，仅将 Stage 从 `2` 拨至 `3`。观察单卡静态显存瞬间从 `155.3 GB` 暴跌至 `17.5 GB`（削减 **88.7%**），代价是集合通信量从 `2.0Φ` 跃升至 `3.0Φ`。再反向减小 $N_d$，验证 70B 模型在 ZeRO-3 下最少需要多少张 80 GB 卡才能容纳静态状态（提示：$1120 / 80 = 14$，即 2 节点 16 卡）。

---

## 五、超越模型状态：ZeRO-R 剩余显存优化与 ZeRO++ 通信压缩

切分完参数、梯度与优化器状态（ZeRO-DP）后，**剩余显存（Residual Memory）**与**跨节点集合通信瓶颈**会浮出水面成为新的主导限制。课程围绕四个核心系统技术展开：

### 1. ZeRO-R：消除激活、缓冲区与碎片三大剩余开销

| 优化组件 | 解决的硬件/系统痛点 | 核心实现机制 |
| :--- | :--- | :--- |
| **分区激活检查点**（Partitioned Activation Checkpointing, $P_a$） | 张量并行（TP）虽然切分了权重，但每层输入/输出激活在各 TP 卡上天然存在**完整冗余副本**（如 LayerNorm 输入、Dropout 残差输入） | 将需要保留用于反向重计算的激活检查点按张量并行度 $N_{\text{MP}}$ **均匀切分**到各 TP 卡上；反向传播需要重算某层时，先通过 `AllGather` 临时拼回该层激活，算完即删，使激活显存再降 **$N_{\text{MP}}\times$** |
| **定长缓冲区**（Constant Size Buffers, CB） | 现代框架常把所有参数/梯度融合成一个超大扁平连续缓冲来跑 AllReduce，虽然跑满带宽，但缓冲区随模型参数 $N$ 线性膨胀导致 OOM | 类比 PyTorch DDP 的梯度分桶（Bucketing），采用**固定上限大小的缓冲区**（例如固定几百 MB）分批执行集合通信：既足够大以饱和 NVLink/IB 带宽，又将峰值临时显存锁定在常数级 $O(1)$ |
| **显存碎片整理**（Memory Defragmentation, MD） | 长寿命张量（模型参数、优化器状态、保留的激活检查点）与短寿命张量（反向即弃的激活与临时梯度）混杂分配，极端碎片率高达 **30%** | 按张量生命周期实施**分区隔离管理**：将长寿命对象集中连续存放，将短寿命对象隔离在独立动态池中（必要时原地搬移压缩空闲块）；结合 [Lecture 08 · LightSeq2](../lec08-transformer-acc/) 的静态生命周期槽位复用，可进一步消除动态分配碎片 |

### 2. ZeRO++：面向跨节点低带宽集群的通信压缩（ICLR 2024）

当集群扩展至多机、微批大小变小时，ZeRO-3 的 $3\Psi$ 通信（尤其是每步两次全参数 `AllGather`）在跨机网络（以太网 / 低带宽 InfiniBand）上会成为严重瓶颈。**ZeRO++**（Wang et al., ICLR 2024）针对 ZeRO-3 的三次通信分别给出定向优化，可将跨节点通信总量压低多达 **$4\times$**：

```text
标准 ZeRO-3 单步跨节点通信（3Ψ）：
  [前向参数 AllGather: FP16, 跨全集群] ──▶ 1.0Ψ
  [反向参数 AllGather: FP16, 跨全集群] ──▶ 1.0Ψ
  [反向梯度 ReduceScatter: FP16, 跨全集群] ──▶ 1.0Ψ

ZeRO++ 三重通信压缩：
  ① qwZ（前向权重块级量化）：前向参数广播/AllGather 从 FP16 量化为 INT8（Zero-point 量化）──▶ 通信量减半（0.5Ψ）
  ② hpZ（分层参数切分）：每个多卡节点内维护一份完整参数副本，反向参数 AllGather 仅走节点内高速 NVLink ──▶ 消除反向跨机通信（0Ψ 跨机）
  ③ qgZ（反向梯度量化归约）：反向 ReduceScatter 将梯度从 FP16 量化为 INT8 或 INT4 ──▶ 通信量压缩 2×–4×（0.25Ψ–0.5Ψ）
```

<div class="formula-card">
<div class="box-label">ZeRO++ 核心技术要点：分块零点量化（Block-wise Zero-point Quantization）</div>

对一个权重张量按固定元素块大小（Block）独立计算量化缩放因子 $s$ 与零点 $z$，将 FP16 映射为 INT8（或梯度映射为 INT4）：
$$
q = \text{clamp}\!\left(\left\lfloor \frac{x}{s} \right\rceil + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = s\,(q - z)
$$
按块独立量化大幅缩小了单个量化区间内的离群值动态范围，避免全局量化导致的精度崩塌；同时所有前反向矩阵乘与优化器更新依然在高精度下完成，**量化仅作用于网络通信链路上的载荷压缩**（关于量化误差与离群通道处理详见下讲 [Lecture 16 · 模型量化基础](../lec16-quantization1/)）。

</div>

> **工程权衡提示**：**hpZ（Hierarchical Partitioning）** 以「用单节点内多卡显存换取跨节点网络带宽」为代价——节点内每张卡需多存约 $2N / K_{\text{intra}}$ 的参数副本（例如 8 卡单机内每卡多存 $2N/8$），但彻底消灭了反向传播期间最昂贵的跨机参数同步。

---

## 六、规模化实测基准与 3D 并行拓扑

### 1. 万亿参数级理论显存基准表（32 GB V100 集群）

原论文基于 32 GB V100 集群（最多 1,024 卡，采用 $M=12$ 即 $16N$ 静态显存口径），测算了 **7.5B**、**128B** 与 **1T（1,000B）** 三种模型在不同数据并行度 $K$ 与三个 ZeRO 阶段下的单卡静态显存（**加粗数字**代表该列首次落入单张 32 GB V100 容量边界的配置）：

| 数据并行度 $K$（DP） | 7.5B：$P_{os}$ | 7.5B：$P_{os+g}$ | 7.5B：$P_{os+g+p}$ | 128B：$P_{os}$ | 128B：$P_{os+g}$ | 128B：$P_{os+g+p}$ | 1T：$P_{os}$ | 1T：$P_{os+g}$ | 1T：$P_{os+g+p}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 120 GB | 120 GB | 120 GB | 2,048 GB | 2,048 GB | 2,048 GB | 16,000 GB | 16,000 GB | 16,000 GB |
| **4** | 52.5 GB | 41.3 GB | **30 GB** | 896 GB | 704 GB | 512 GB | 7,000 GB | 5,500 GB | 4,000 GB |
| **16** | 35.6 GB | **21.6 GB** | 7.5 GB | 608 GB | 368 GB | 128 GB | 4,750 GB | 2,875 GB | 1,000 GB |
| **64** | **31.4 GB** | 16.6 GB | 1.88 GB | 536 GB | 284 GB | **32 GB** | 4,187 GB | 2,218 GB | 250 GB |
| **256** | 30.4 GB | 15.4 GB | 0.47 GB | 518 GB | 263 GB | 8 GB | 4,046 GB | 2,054 GB | 62.5 GB |
| **1024** | 30.1 GB | 15.1 GB | 0.12 GB | 513 GB | 257 GB | 2 GB | 4,011 GB | 2,013 GB | **15.6 GB** |

从表中可以直接读出三条决定集群选型的硬规律：
1. **地板效应一目了然**：对 1T 模型，$P_{os}$ 无论堆多少卡都会撞上 $4\text{ TB}$ 的显存地板（$K=1024$ 仍需 4,011 GB）；$P_{os+g}$ 撞上 $2\text{ TB}$ 地板（$K=1024$ 仍需 2,013 GB）；**唯独 $P_{os+g+p}$（ZeRO-3）没有显存地板**，在 1,024 张 32 GB V100 上降至 **15.6 GB/卡**，仍为激活与缓冲区留出一半以上余量。
2. **理论上无 GPU 数量上限约束**：只要有足够的全局批大小支撑数据并行度 $K$，ZeRO-3 的静态显存可无限细分。
3. **小规模模型优选 Stage 1/2**：对于 7.5B 模型，在 16 卡上使用零额外通信的 ZeRO-2 已降至 21.6 GB，无需强行开启带来 $1.5\times$ 通信开销的 ZeRO-3。

### 2. 端到端训练吞吐与收敛实测（400 × V100）

课程第 72 页展示了 ZeRO 在两大真实大规模训练任务上的性能表现：

1. **Turing-NLG 17B 模型收敛质量（2020 年 1 月当时全球最大公开语言模型）**：
   - 在 WebText-103 数据集上训练 300,000 步，`Model-ZeRO-17B` 验证集困惑度（Validation Perplexity）稳定收敛至 **~8.8**，刷新 SOTA，显著优于 `Megatron-LM-8.3B` 的 **~9.3**，验证了 ZeRO 在严格数学等价下零精度损失。
2. **1.5B–170B 扩展吞吐对比（400 张 V100 GPU 集群）**：

| 模型规模区间 | 基线方案（Megatron-LM MP）单卡吞吐 | ZeRO 单卡吞吐 | 相对基线加速比与关键现象 |
| :--- | :--- | :--- | :--- |
| **1.5B / 8B**（单节点内 MP 即可容纳） | ~26 / ~23 TFLOPS（单节点 NVLink 内 MP） | ~30 / ~37 TFLOPS | **1.1×–1.5×**：ZeRO 省去 MP 层内同步，增大单卡微批提升算力利用率 |
| **40B–80B**（基线被迫跨节点 MP） | 骤降至 **~5–6 TFLOPS**（40B 仅达峰值 ~5%） | 稳定在 **~36–38 TFLOPS** | **5.7×–7.3×**：基线跨机 TP 通信打崩流水，ZeRO 避免跨机 TP |
| **100B**（核心里程碑） | ~3.8 TFLOPS | **~38.5 TFLOPS**（总算力突破 **15 PFLOPS**，达理论峰值 **~30%**） | **~10× 加速**：同时支撑超大规模参数与高硬件 MFU |
| **120B–170B** | ~2.2–3.8 TFLOPS | ~21–28 TFLOPS | **7×–9.3×**：170B 仍保持近 10 倍吞吐优势 |

### 3. 三维并行（3D Parallelism）：ZeRO + PP + TP 协同架构

当单机卡数固定、跨机互联带宽受限时，单一并行维度无法同时兼顾显存、通信与全局批大小约束。工业界超大规模训练（如 Megatron-DeepSpeed）将 **张量并行（TP/MP）**、**流水线并行（PP）** 与 **ZeRO 数据并行（DP）** 正交组合为 **3D 并行**。

以课程第 73–74 页的 **32 层 Transformer、32 张 GPU** 拓扑为例（$N_{\text{TP}} = 4,\; N_{\text{PP}} = 4,\; N_{\text{DP}} = 2$，总卡数 $4 \times 4 \times 2 = 32$）：

```text
3D 并行三维坐标映射（32 GPUs = 4 TP × 4 PP × 2 ZeRO-DP）：

                      Pipeline Parallel (PP = 4, 跨机器点对点传激活)
                 Stage 0        Stage 1        Stage 2        Stage 3
               (Layers 0-7)   (Layers 8-15)  (Layers 16-23) (Layers 24-31)
              ┌────────────┐   ┌────────────┐   ┌────────────┐   ┌────────────┐
  DP Rank 0   │ GPU 0..3   │══▶│ GPU 8..11  │══▶│ GPU 16..19 │══▶│ GPU 24..27 │
  (节点组 A)   │ (MP 0..3)  │   │ (MP 0..3)  │   │ (MP 0..3)  │   │ (MP 0..3)  │
              └─────▲──────┘   └─────▲──────┘   └─────▲──────┘   └─────▲──────┘
                    │ ZeRO           │ ZeRO           │ ZeRO           │ ZeRO
                    │ (同阶段同 MP 分片跨 DP 切分并同步优化器状态/梯度)
              ┌─────▼──────┐   ┌─────▼──────┐   ┌─────▼──────┐   ┌─────▼──────┐
  DP Rank 1   │ GPU 4..7   │══▶│ GPU 12..15 │══▶│ GPU 20..23 │══▶│ GPU 28..31 │
  (节点组 B)   │ (MP 0..3)  │   │ (MP 0..3)  │   │ (MP 0..3)  │   │ (MP 0..3)  │
              └────────────┘   └────────────┘   └────────────┘   └────────────┘
  注：每个 Stage 内部纵深方向的 4 张卡（如 GPU 0, 1, 2, 3）构成一个 Tensor/Model Parallel 组（MP-0..MP-3）。
```

**硬件拓扑映射的第一性原则（按通信强度匹配互联带宽）**：
1. **张量并行（TP，图中纵深轴 `MP-0..3`）→ 置于单节点内部（NVLink / NVSwitch）**：TP 每层前向和反向均需执行高频 `AllReduce`（详见 [Lecture 13](../lec13-model-parallel/)），对带宽与延迟极度敏感，严禁跨低速网络切分（否则重演 40B 模型仅 5% 峰值算力的惨剧）。
2. **流水线并行（PP，图中横向轴 `Stage 0..3`）→ 跨节点点对点通信（InfiniBand / RoCE）**：PP 相邻阶段之间仅在层边界传递单份隐藏状态激活张量，通信量小且为点对点（P2P）流量。
3. **ZeRO 数据并行（DP，图中纵向轴 `DP Rank 0 ↔ 1`）→ 跨副本组横向扩展**：仅在同 Stage、同 MP Rank 的对应卡之间（例如 `GPU 0 ↔ GPU 4`、`GPU 8 ↔ GPU 12`）运行 ZeRO 切分与同步；实践中最常使用 **TP + PP + ZeRO-1/2**（避免 ZeRO-3 与 PP 微批调度叠加导致每个微批反复 AllGather 权重，从而在保持 0 额外通信的同时切分所有优化器状态与梯度）。

---

## 七、工程落地：DeepSpeed 实战配置与延伸阅读

### 1. DeepSpeed ZeRO 典型配置参考

课程配套代码仓库提供了完整可运行的 DeepSpeed 交互笔记本：[DeepSpeed-Example.ipynb ↗](https://github.com/llmsystem/llmsys_code_examples/blob/main/deepspeed_example/DeepSpeed-Example.ipynb)。在工程接入时，几乎无需改写模型前反向代码，只需通过 JSON 配置文件声明 ZeRO Stage、定长通信缓冲区与可选卸载策略：

```json
{
  "train_batch_size": 256,
  "train_micro_batch_size_per_gpu": 4,
  "bf16": { "enabled": true },
  "zero_optimization": {
    "stage": 2,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "reduce_bucket_size": 5e8,
    "allgather_bucket_size": 5e8
  }
}
```

- `stage`：取 `1` / `2` / `3` 分别启用 $P_{os}$、$P_{os+g}$、$P_{os+g+p}$；
- `overlap_comm`：开启反向计算与梯度 `ReduceScatter`（以及 Stage 3 参数预取）的异步重叠；
- `contiguous_gradients`：分配连续梯度空间以消除动态显存碎片（对应 ZeRO-R 碎片整理）；
- `reduce_bucket_size` / `allgather_bucket_size`：设定**定长缓冲区**（Constant Size Buffers）上限（此处为 $5 \times 10^8$ 元素），在带宽饱和度与峰值临时显存之间取得平衡。

### 2. 选型决策速查与下节延伸阅读

- **何时用 ZeRO-1 / ZeRO-2**：集群为 PCIe 或普通跨机网络、单卡放得下 $2N$ 权重与激活时，优先选择 ZeRO-2——零额外通信，白拿最高 $8\times$ 静态显存压缩。
- **何时用 ZeRO-3 / ZeRO++**：单卡连 $2N$ 权重都放不下（或不想引入复杂的 PP/TP 代码改动）时启用 ZeRO-3；若跨节点带宽成为瓶颈，开启 ZeRO++（`qwZ` + `hpZ` + `qgZ`）或结合 TP/PP 组成 3D 并行。
- **何时慎用 CPU Offload**：仅在 GPU 显存严重不足且追求低成本微调时启用，因为 PCIe 往返传输可能吃掉近 **50%** 的端到端训练时间。

**下节预习文献（对应 [Lecture 16 · 模型量化基础](../lec16-quantization1/)）**：
1. Markus Nagel et al., *A White Paper on Neural Network Quantization* (2021)
2. Hubara et al., *Improving Post Training Neural Quantization: Layer-wise Calibration and Integer Programming* (2020)
3. Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* (NeurIPS 2022)

---

## 八、全讲核心总结与工程自测

<div class="takeaway">

**ZeRO 分布式显存优化核心速查卡**

1. **冗余病灶**：混合精度 Adam 训练的单卡静态显存为 $(4 + M)N$（$M = 12$ 时 $16N$，$M = 16$ 时 $20N$），其中 FP32 优化器状态独占 **75%–80%**，标准 DDP 将其在 $K$ 张卡上完整复制 $K$ 份。
2. **三级渐进分片**：
   - **ZeRO-1（$P_{os}$）**：显存 $4N + MN/K$，通信量 $2\Psi$（零额外开销），`ReduceScatter` 梯度 + 局部更新 + `AllGather` 权重；
   - **ZeRO-2（$P_{os+g}$）**：显存 $2N + (2+M)N/K$，通信量 $2\Psi$（零额外开销），反向逐区 `Reduce` 后非负责卡即时释放梯度，最高省 **$8\times$**（$M=12$）；
   - **ZeRO-3（$P_{os+g+p}$）**：显存 $(4+M)N/K$，线性可扩，前向与反向按需 `Broadcast`/`AllGather` 参数用完即删，总通信量 $3\Psi$（相对 DDP 为 **$1.5\times$**）。
3. **剩余显存与跨机提速**：ZeRO-R 通过分区激活重计算、定长缓冲区（CB）与长短生命周期显存隔离（MD，对抗高达 30% 的碎片）治理非模型状态开销；ZeRO++ 通过块级权重/梯度量化与节点内分层参数副本大幅压低跨节点通信。
4. **3D 并行黄金映射**：高通信频次的 TP 锁在单节点 NVLink 内，点对点 PP 跨越节点，ZeRO-DP 横跨多副本组，实现万亿级模型与高算力利用率兼得。

</div>

{% details 自测题 1：在 8 卡 80 GB H100 单节点上训练 30B 模型，采用混合精度 Adam（按 $M = 12$ 口径），假设每卡需预留 24 GB 给激活与定长缓冲区，最低需要开启哪一阶段的 ZeRO？若改按讲义 $M = 16$ 口径结果是否变化？ %}

每张 80 GB GPU 留给静态模型状态的可用上限为：
$$
M_{\text{budget}} = 80 - 24 = 56\text{ GB}
$$

**情况一：按 $M = 12$ 口径（$N = 30\text{B}, K = 8$）**
- **DDP**：$16 \times 30 = 480\text{ GB} > 56\text{ GB}$（OOM）
- **ZeRO-1**：$4 \times 30 + \dfrac{12 \times 30}{8} = 120 + 45 = 165\text{ GB} > 56\text{ GB}$（OOM）
- **ZeRO-2**：$2 \times 30 + \dfrac{14 \times 30}{8} = 60 + 52.5 = 112.5\text{ GB} > 56\text{ GB}$（仅 FP16 权重 $60\text{ GB}$ 就已超预算，OOM）
- **ZeRO-3**：$\dfrac{16 \times 30}{8} = \mathbf{60\text{ GB}} > 56\text{ GB}$——仍超 4 GB！此时需在 ZeRO-3 基础上配合**激活重计算**压缩激活预算（压至 $\le 20\text{ GB}$），或扩展至 $K = 16$ 卡（静态显存降至 $30\text{ GB}$）。

**情况二：按讲义 $M = 16$ 口径（$N = 30\text{B}, K = 8$）**
- **ZeRO-3**：$\dfrac{20 \times 30}{8} = \mathbf{75\text{ GB}}$，单卡仅剩 5 GB 给激活与缓冲区，极易 OOM，必须扩容节点数或关闭独立 FP32 梯度常驻副本（回退至 $M = 12$ 实现）。

{% enddetails %}

{% details 自测题 2：为何在 3D 并行中，将 ZeRO-3 与流水线并行（PP）叠加时常出现严重通信退化，而工程上更推荐「TP + PP + ZeRO-1/2」？ %}

在流水线并行（如 GPipe 或 1F1B 调度）中，为压低流水线气泡率，一个全局 Mini-Batch 会被拆分为 $m$ 个微批次（Micro-batches，通常 $m \ge 4 \times N_{\text{PP}}$），同一个参数权重需要在一次权重更新前被连续复用 $m$ 次前向与 $m$ 次反向。

- 若使用 **ZeRO-3**：每个微批次执行前向和反向时，由于非负责卡用完参数就会立即释放，同一份参数可能被迫在 $m$ 个微批次中被重复 `AllGather` 多达 $2m$ 次，导致参数通信量放大 $m$ 倍（除非牺牲显存把当前阶段参数缓存至整个 Mini-Batch 结束，但这又退化回了 ZeRO-2 的参数显存占用）。
- 若使用 **ZeRO-1 或 ZeRO-2**：模型已经先被 TP 和 PP 切分为了 $1/(N_{\text{TP}} \cdot N_{\text{PP}})$，单卡负责的参数分片原本就不大；保留这部分 FP16 参数常驻显存即可被全部 $m$ 个微批次零通信复用，梯度在所有微批次累加完毕后仅需做一次 `ReduceScatter`（与一次权重 `AllGather`），通信量与微批数量 $m$ 完全无关。

{% enddetails %}

{% details 自测题 3：在 ZeRO-3 的反向传播中，为什么最后一段模型参数（如 $K=4$ 时的 Part 4）不需要像 Part 3、Part 2、Part 1 那样再做一次 `ncclBroadcast`？这种省下的通信在大 $K$ 时占比多少？ %}

前向传播按 `Part 1 → Part 2 → Part 3 → Part 4` 顺序推进，当 Part 4 完成前向计算得出 Loss 时，所有 $K$ 张 GPU 显存中**恰好还驻留着刚刚广播过来的 Part 4 完整 FP16 参数**，紧接着的反向传播第一步正是计算 Part 4 的梯度，因此可直接就地复用，省去一次 $1/K$ 规模的参数广播，用完后再删除。

但在进入 Part 3 时，各非负责卡在前向阶段为了腾出显存早已删除了 Part 3 参数，因此 Part 3、Part 2、Part 1（共 $K-1$ 段）均必须重新广播一次。省下的通信量仅为单段参数，占整轮反向参数广播总量的比例为：
$$
\frac{1}{K}
$$
当 $K = 4$ 时可节省反向参数通信的 $25\%$（总通信量约从 $3\Psi$ 降至 $2.75\Psi$）；当 $K = 64$ 或 $1024$ 时，省下的比例不足 $1.6\%$，渐近总通信量仍严格收敛于 $3\Psi$。

{% enddetails %}

{% details 自测题 4：ZeRO-2 相比 ZeRO-1 仅增加了「反向过程中即时释放非己梯度」这一改动，为何其峰值梯度显存不是严格等于 $2N/K$，而是 $2N/K + B_{\text{bucket}}$？ %}

为了避免逐个参数张量触发成百上千次小包 `ncclReduce` 导致严重的网络启动延迟（Latency-bound），DeepSpeed ZeRO-2 结合了 ZeRO-R 的**定长缓冲区**（Constant Size Buffers）机制：反向传播产生的局部梯度会先写入一个固定容量的连续归约桶（大小为 $B_{\text{bucket}}$ 字节，例如 500M 元素 $\approx 1\text{ GB}$），待桶填满或该分区计算完成时一次性发起 `ncclReduce` / `ncclReduceScatter`，传输结束后立即清空该桶以供前序层复用。

因此，任意时刻单卡的梯度相关显存为「已归约持久保存的属己梯度 $\frac{2N}{K}$」加上「正在填充/传输中的临时归约桶 $B_{\text{bucket}}$」。只要 $B_{\text{bucket}}$ 选取得当（远小于 $2N$，同时足以打满网卡/NVLink 带宽），就能在维持接近 $2N/K$ 峰值显存的同时不损失集合通信吞吐。

{% enddetails %}
