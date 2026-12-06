<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 长序列内存墙与 IO 感知原理</div>
    <p>拆解标准注意力在序列长度 <em>N</em> 上的二次算力与 HBM 读写复杂度，基于 GPU 片上 SRAM 与 HBM 的带宽/容量不对称性建立 Roofline 第一性原理分析。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · FlashAttention 分块与反向重计算</div>
    <p>严格推导 Online Softmax 数值稳定递推公式、HBM IO 复杂度上界与仅存 <em>O(N)</em> 标量统计量的反向梯度重算，解析“增加 13% FLOPs 却提速 6×”的系统机制。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · FlashAttention-3 与 Hopper 深度压榨</div>
    <p>剖析 WGMMA/TMA 异步原语、跨/内 Warpgroup 流水重叠、FP8 Hadamard 非相干处理、Persistent Kernels 与因果 LPT 负载均衡，复盘从 366 到 841 TFLOPS（BF16）与 1.3 PFLOPS（FP8）的跃迁。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 长上下文解码、MLA 与 Blackwell 演进</div>
    <p>贯通 Flash-Decoding Split-KV、任意长度 GQA Packing（降延迟 6–7×）、DeepSeek MLA 非对称寄存器特化，以及 Blackwell UMMA + <code>FFMA2</code>/<code>FMNMX3</code> 双 Q 块乒乓流水线。</p>
  </div>
</div>

本讲由 **Lei Li** 讲授（讲义改编自 **Tri Dao**），系统梳理现代 GPU 上精确注意力内核从 **FlashAttention-1/2** 到 **FlashAttention-3（Hopper）** 再到 **MLA 与 Blackwell（B200 / CUTLASS FMHA）** 的完整软硬件协同演进。前置 GPU 存储与分块基础见 [Lecture 03 · GPU 性能加速](../lec03-gpu-acceleration/) 与 [Lecture 08 · Transformer GPU 加速](../lec08-transformer-acc/)，TPU 侧对称实现对照见 [Lecture 11 · Pallas 与 Splash Attention](../lec11-pallas-splash-attention/)，推理 KV Cache 分页管理衔接下讲 [Lecture 20 · PagedAttention / vLLM](../lec20-pagedattention/)。

---

## 一、背景：长序列瓶颈、标准注意力与 GPU 存储层次

### 1.1 为什么现代模型迫切需要长序列？

上下文长度决定了序列中当前元素可以与多少其他元素直接建立交互。推动序列长度从早期的 `1K–8K` 一路扩展到 `128K–256K+` 乃至百万级步长的三大应用驱动力如下：

| 应用领域 | 典型长序列形态 | 上下文扩展带来的核心收益 |
| :--- | :--- | :--- |
| **自然语言处理（NLP）** | 整本图书、完整剧本、大型多文件代码仓库 | 跨章节语义连贯理解、全仓库级代码推理（Enable New Capabilities） |
| **计算机视觉（CV）** | 高分辨率图像（更多 Patch Token）与多视角输入 | 更精细的局部细节感知与更稳健的视觉表征（Close Reality Gap） |
| **时序 / 音频 / 视频 / 医学影像** | 连续采样波形、长视频帧流、三维断层扫描序列 | 天然表现为数百万步序列，突破局部窗口建模天花板（Open New Areas） |

然而，在标准 Transformer 架构中，**前馈网络**（FFN）对每个 token 独立做线性映射，其计算与显存开销随序列长度 $N$ 严格呈 **线性扩展** $O(N)$；而 **多头自注意力**（Multi-Head Attention）需要计算任意两两 token 之间的相关性，其时间和空间开销均随 $N$ 呈 **平方扩展** $O(N^2)$。一旦序列长度拉长，注意力层会迅速主导整体耗时甚至直接触发显存溢出（OOM），迫使训练大幅减速或中断。

### 1.2 标准注意力的计算、显存与 HBM IO 账本

对单个注意力头，给定输入查询矩阵 $Q \in \mathbb{R}^{N \times d}$、键矩阵 $K \in \mathbb{R}^{N \times d}$、值矩阵 $V \in \mathbb{R}^{N \times d}$（典型头维度 $d \in \{64, 128\}$，序列长度 $N \in [1\text{K}, 256\text{K}]$；为书写简洁，缩放因子 $1/\sqrt{d}$ 可合并入 $Q$），标准精确注意力分三步执行：

$$S = QK^\top \in \mathbb{R}^{N \times N}, \qquad A = \text{softmax}(S) \in \mathbb{R}^{N \times N}, \qquad O = A V \in \mathbb{R}^{N \times d}$$

其中逐行 Softmax 定义为：

$$\text{softmax}(s_1, \dots, s_N) = \left( \frac{e^{s_1}}{\sum_{i=1}^{N} e^{s_i}},\ \dots,\ \frac{e^{s_N}}{\sum_{i=1}^{N} e^{s_i}} \right)$$

在标准框架实现（如朴素 PyTorch）中，这三个算子按独立 CUDA Kernel 依次发射，中间矩阵 $S$ 与 $A$ 必须反复在 **GPU 显存**（HBM）中物化、写回与重读：

| 计算步骤 | 运算内容 | 浮点计算量（FLOPs） | HBM 读写元素量（假定每步独立 Kernel） | 算术强度（FP16，2 B/elem） |
| :--- | :--- | :--- | :--- | :--- |
| **Step 1：相似度打分** | $S = QK^\top$ | $2 N^2 d$ | 读 $Q, K$（$2Nd$），写 $S$（$N^2$） | $\dfrac{2N^2d}{2(2Nd + N^2)} \approx d$（当 $N \gg d$ 时） |
| **Step 2：行 Softmax** | $A = \text{softmax}(S)$ | $\approx 5 N^2$（max/sub/exp/sum/div） | 读 $S$（$N^2$），写 $A$（$N^2$） | $\dfrac{5N^2}{4N^2} \approx 1.25\text{ FLOPs/Byte}$ |
| **Step 3：加权聚合** | $O = AV$ | $2 N^2 d$ | 读 $A$（$N^2$），读 $V$（$Nd$），写 $O$（$Nd$） | $\dfrac{2N^2d}{2(N^2 + 2Nd)} \approx d$ |
| **总计（含 Mask / Dropout）** | 多次逐元素读写 $N \times N$ | $4 N^2 d + O(N^2)$ | $\Theta(Nd + N^2)$（实际常达 $4N^2\text{–}8N^2$） | **受限于 $\Theta(N^2)$ 级低算术强度搬运** |

早期的 **近似注意力**（Approximate Attention，综述见 Tay et al., *Long Range Arena: A Benchmark for Efficient Transformers*, ICLR 2020）试图通过稀疏模式、低秩投影或核函数近似把 FLOPs 从 $O(N^2 d)$ 降到 $O(Nd)$ 或 $O(N \log N)$，但普遍存在双重硬伤：（1）以牺牲模型表达质量换取更少 FLOPs；（2）由于忽略了底层内存搬运开销，在真实 GPU 上常常未能换来预期的端到端墙钟加速（Wall-Clock Speedup）。

### 1.3 GPU 存储不对称性与 IO 感知第一性原理

如 Horace He 在经典博文 *Making Deep Learning Go Brrrr From First Principles* 中指出的，GPU 算子性能的核心并非“算了多少次”，而是“数据在各级存储间搬了多少字节”。每次标准 GPU Kernel 执行都遵循三段式路径：

1. 输入张量初始位于片外 **HBM**（GPU 显存）；
2. 数据经由较慢的显存总线搬运至 SM 内部的 **计算单元**（Tensor Cores / CUDA Cores）与片上 **SRAM**（Shared Memory / 寄存器文件）完成计算；
3. 计算结果再写回片外 HBM。

以 NVIDIA **A100 40GB** 为例，片上 SRAM 与片外 HBM 之间存在悬殊的物理不对称性：

| 存储层级 | 典型容量（A100 40GB） | 聚合带宽 | 相对比例 | 工程角色 |
| :--- | :--- | :--- | :--- | :--- |
| **片上 GPU SRAM** | **20 MB**（108 SM × ~192 KB） | **19 TB/s** | 容量小 **2000×**，带宽高 **12.7×** | 紧邻计算单元，适合高频复用局部块 |
| **片外 GPU HBM** | **40 GB** | **1.5 TB/s** | 容量大、访问代价高昂 | 存放模型权重、完整 $Q, K, V, O$ 序列 |

<div class="intuition-box">
<div class="box-label">核心洞见：注意力的真正瓶颈是“搬运比特”而非 FLOPs</div>

A100 FP16 Tensor Core 峰值算力为 $312\text{ TFLOPs/s}$，HBM 带宽为 $1.5\text{ TB/s}$，硬件屋顶线拐点（Ridge Point）为：

$$\text{AI}_{\text{ridge}} = \frac{312\text{ TFLOPs/s}}{1.5\text{ TB/s}} = 208\text{ FLOPs/Byte}$$

对照上表：Softmax（含 Mask / Dropout）的算术强度仅 `~1–2 FLOPs/Byte`，比屋顶线低两个数量级；即便 $QK^\top$ 和 $AV$ 在 $d=64$ 时也只有 $\approx 64\text{ FLOPs/Byte}$。标准注意力将 $N \times N$ 矩阵 $S$ 与 $A$ 反复落盘到 HBM，导致绝大部分时间花在搬运比特上，Tensor Cores 长时间空转。如果能通过 **IO 感知**（IO-Aware）算法设计，让 $S$ 和 $A$ 始终停留在 `19 TB/s` 的片上 SRAM 中完成计算、绝不写回 HBM，就能在 **零近似、数学完全精确** 的前提下同时击穿速度与显存双瓶颈。

</div>

---

## 二、FlashAttention：分块、Online Softmax 与反向重计算

FlashAttention 用两项正交技术构建了精确的 IO 感知注意力算法：

1. **分块计算（Tiling）**：将 $Q, K, V$ 切分为能装入 SRAM 的小块，逐块加载到片上一次性完成局部 $QK^\top \to \text{softmax} \to PV$，避免在 HBM 中物化 $N \times N$ 矩阵。
2. **反向重计算（Recomputation）**：前向不保存巨大的 $N \times N$ 注意力矩阵，仅保存长度为 $N$ 的逐行归一化统计量，在反向传播时直接从 HBM 重读 $Q, K, V$ 并在 SRAM 中高速重算 $S$ 和 $A$。

这两项策略分别对应两个核心数学与系统挑战：（1）**如何在看不到一整行输入的情况下分块计算全局 Softmax？**（2）**没有保存前向注意力矩阵，如何精确计算梯度 $dQ, dK, dV$？**

### 2.1 分块演化：从直觉受阻到 Softmax 重缩放（Online Softmax）

沿行切分 $Q$ 非常直观——因为 Softmax 是逐行独立的，不同行块之间毫无数据依赖。真正的难点在于沿序列长度切分 $K$ 与 $V$。假设将 $K, V$ 沿序列维度一分为二：$K = [K^{(1)}, K^{(2)}]$，$V = [V^{(1)}, V^{(2)}]$（每块长度 $B_c$）：

- **第一次尝试（朴素分块受阻）**：
  在片上可分别计算局部未归一化指数矩阵：
  $$S^{(1)} = Q (K^{(1)})^\top,\quad A^{(1)} = \exp(S^{(1)}); \qquad S^{(2)} = Q (K^{(2)})^\top,\quad A^{(2)} = \exp(S^{(2)})$$
  最终期望的精确输出是：
  $$O = \frac{A^{(1)}}{\ell} V^{(1)} + \frac{A^{(2)}}{\ell} V^{(2)}, \qquad \text{其中 } \ell = \sum_i \exp(S^{(1)})_i + \sum_i \exp(S^{(2)})_i$$
  困境在于：当 SRAM 处理完第 1 块 $K^{(1)}, V^{(1)}$ 时，尚未读入 $K^{(2)}$，因此拿不到全局分母 $\ell$；如果强行等所有块算完再归一化，就必须把 $A^{(1)}$ 存回 HBM，退回 $O(N^2)$ 访存。

- **第二次尝试（Softmax Rescaling 破局）**：
  先用第 1 块的 **局部分母** $\ell^{(1)}$ 算出一个“分母暂不正确”的局部输出 $O^{(1)}$；当第 2 块到达时，先更新累计分母 $\ell^{(2)}$，再用修正系数 $\frac{\ell^{(1)}}{\ell^{(2)}}$ 把旧输出 $O^{(1)}$ 的错误分母约去并替换为新分母 $\ell^{(2)}$，同时累加第 2 块的贡献：

<div class="formula-card">
<div class="box-label">两块 Softmax Rescaling 恒等式（讲义核心递推）</div>

$$\ell^{(1)} = \sum_i \exp(S^{(1)})_i, \qquad O^{(1)} = \frac{A^{(1)}}{\ell^{(1)}} V^{(1)}$$

$$\ell^{(2)} = \ell^{(1)} + \sum_i \exp(S^{(2)})_i, \qquad O^{(2)} = \frac{\ell^{(1)}}{\ell^{(2)}} O^{(1)} + \frac{A^{(2)}}{\ell^{(2)}} V^{(2)}$$

**代入验证**：

$$O^{(2)} = \frac{\ell^{(1)}}{\ell^{(2)}} \left(\frac{A^{(1)}}{\ell^{(1)}} V^{(1)}\right) + \frac{A^{(2)}}{\ell^{(2)}} V^{(2)} = \frac{A^{(1)} V^{(1)} + A^{(2)} V^{(2)}}{\ell^{(1)} + \sum_i \exp(S^{(2)})_i} = O$$

</div>

通过这种“先用局部分母归一化，后续块到来时按比例重缩放旧累加器”的递推机制，$S^{(j)}$ 与 $A^{(j)}$ 仅在 SRAM 中瞬时存在，计算完立即丢弃，**全程无需将任何 $N \times N$ 中间张量写入 HBM**。

### 2.2 完整推导：数值稳定版 Safe Online Softmax 与 HBM IO 复杂度

直接计算 $\exp(S)$ 在 FP16/BF16 下极易发生指数上溢（例如 $e^{12} \approx 1.6 \times 10^5$ 已超过 FP16 最大表示值 $65504$）。工程实现中必须配合 **Safe Softmax**（减去当前行最大值），将上述两块重缩放推广到任意 $T_c = \lceil N / B_c \rceil$ 块。

{% details 完整数学推导：数值稳定版 Safe Online Softmax 递推公式与延迟归一化 %}

考虑 $Q$ 的某一行块（含 $B_r$ 行）依次流式处理 $j = 1, 2, \dots, T_c$ 个键/值块 $K^{(j)}, V^{(j)} \in \mathbb{R}^{B_c \times d}$。

**1. 维护三组按行统计量**（每行只需 2 个 FP32 标量 + 1 个 $d$ 维输出向量）：
初始化 $m^{(0)} = -\infty \in \mathbb{R}^{B_r}$，$\ell^{(0)} = 0 \in \mathbb{R}^{B_r}$，$O^{(0)} = 0 \in \mathbb{R}^{B_r \times d}$。

**2. 第 $j$ 块片上计算**：
- 计算局部分数块：$S^{(j)} = Q_i (K^{(j)})^\top \in \mathbb{R}^{B_r \times B_c}$
- 计算当前块局部行最大值与新全局行最大值：
  $$\tilde{m}^{(j)} = \text{rowmax}(S^{(j)}), \qquad m^{(j)} = \max\!\left(m^{(j-1)},\, \tilde{m}^{(j)}\right)$$
- 计算当前块稳定化指数分子与局部行和：
  $$\tilde{P}^{(j)} = \exp\!\left(S^{(j)} - \tilde{m}^{(j)}\right), \qquad \tilde{\ell}^{(j)} = \text{rowsum}\!\left(\tilde{P}^{(j)}\right)$$
- 更新全局稳定化分母 $\ell^{(j)}$（同时把旧和从基准 $m^{(j-1)}$ 校正到 $m^{(j)}$，把当前和从基准 $\tilde{m}^{(j)}$ 校正到 $m^{(j)}$）：
  $$\ell^{(j)} = e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} + e^{\tilde{m}^{(j)} - m^{(j)}} \tilde{\ell}^{(j)}$$
- 展开 $O^{(j)}$ 的精确递推：
  由于历史 $j-1$ 块构成的精确输出满足 $O^{(j-1)} = \frac{1}{\ell^{(j-1)}} \sum_{t=1}^{j-1} \exp(S^{(t)} - m^{(j-1)}) V^{(t)}$，两侧乘以 $\ell^{(j-1)} e^{m^{(j-1)} - m^{(j)}}$ 即可将其还原并切换至新最大值基准 $m^{(j)}$：
  $$\begin{aligned}
  \ell^{(j)} O^{(j)} &= \sum_{t=1}^{j} \exp\!\left(S^{(t)} - m^{(j)}\right) V^{(t)} \\
  &= e^{m^{(j-1)} - m^{(j)}} \sum_{t=1}^{j-1} \exp\!\left(S^{(t)} - m^{(j-1)}\right) V^{(t)} + e^{\tilde{m}^{(j)} - m^{(j)}} \tilde{P}^{(j)} V^{(j)} \\
  &= e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} O^{(j-1)} + e^{\tilde{m}^{(j)} - m^{(j)}} \tilde{P}^{(j)} V^{(j)}
  \end{aligned}$$
  两边同除以 $\ell^{(j)}$，得到 **FlashAttention-1 逐块归一化形式**：
  $$O^{(j)} = \text{diag}(\ell^{(j)})^{-1} \left( \text{diag}(\ell^{(j-1)}) e^{m^{(j-1)} - m^{(j)}} O^{(j-1)} + e^{\tilde{m}^{(j)} - m^{(j)}} \tilde{P}^{(j)} V^{(j)} \right)$$

**3. FlashAttention-2 的延迟归一化简化**：
注意到内层循环中没必要每一步都乘 $\ell^{(j-1)}$ 又除 $\ell^{(j)}$！只需直接维护 **未归一化分子累加器** $\tilde{O}^{(j)} = \ell^{(j)} O^{(j)}$，并使用更新后的 $m^{(j)}$ 直接算 $\hat{P}^{(j)} = \exp(S^{(j)} - m^{(j)})$：
$$\ell^{(j)} = e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} + \text{rowsum}(\hat{P}^{(j)}), \qquad \tilde{O}^{(j)} = e^{m^{(j-1)} - m^{(j)}} \tilde{O}^{(j-1)} + \hat{P}^{(j)} V^{(j)}$$
直到全部 $T_c$ 块循环结束后，在 Epilogue 阶段执行 **唯一一次** 除法 $O = \text{diag}(\ell^{(T_c)})^{-1} \tilde{O}^{(T_c)}$，并仅将单个标量 **LogSumExp** $L_i = m_i^{(T_c)} + \log \ell_i^{(T_c)}$ 写回 HBM 供反向传播使用。这既减少了内层循环非 Matmul 标量指令，又节省了 HBM 写回体积（从存 $m, \ell$ 两个向量减半为仅存 $L$）。

{% enddetails %}

{% details 完整数学推导：FlashAttention HBM IO 复杂度定理 Θ(N²d² / M) %}

设单 SM 片上 SRAM 可用容量为 $M$（以元素数计），需在 SRAM 中同时容纳 $Q_i \in \mathbb{R}^{B_r \times d}$、$K_j, V_j \in \mathbb{R}^{B_c \times d}$ 和输出累加器 $O_i \in \mathbb{R}^{B_r \times d}$。

1. **块尺寸约束**：
   要求 $2 B_r d + 2 B_c d \le M$（严格计入双缓冲与中间块 $S_{ij} \in \mathbb{R}^{B_r \times B_c}$ 时，取 $B_c = \lceil \frac{M}{4d} \rceil$，$B_r = \min(\lceil \frac{M}{4d} \rceil, d)$）。
2. **FlashAttention-1（外层遍历 $K, V$，内层遍历 $Q, O$）的 HBM 读写量**：
   - 外循环共 $T_c = \lceil N / B_c \rceil$ 轮；每轮从 HBM 读入一对 $K_j, V_j$，总读取量为 $2Nd$。
   - 内循环对全部 $Q, O$ 遍历一次：每轮外循环需读取完整 $Q$（$Nd$）、读取旧 $O$（$Nd$）并写回更新后的 $O$（$Nd$），共 $3Nd$。
   - 因此 $T_c$ 轮外循环总 HBM IO 为：
     $$\text{IO}_{\text{FA1}} = \Theta\!\left(Nd + T_c \cdot Nd\right) = \Theta\!\left(\frac{N}{B_c} \cdot Nd\right) = \Theta\!\left(\frac{N^2 d^2}{M}\right)$$
3. **FlashAttention-2（反转循环：外层遍历 $Q$，内层遍历 $K, V$）的进一步省流**：
   将 $Q_i$ 与 $O_i$ 常驻寄存器/SRAM，内层流式扫描全部 $K_j, V_j$，仅在 $Q_i$ 全部算完后将 $O_i$ 写回 HBM **一次**！此时 $Q, O$ 的 HBM 读写降至 $2Nd$，仅 $K, V$ 被读取 $T_r = \lceil N / B_r \rceil$ 次，常数因子显著优于 FA-1，且不同 $Q_i$ 块之间彻底解耦，天然支持跨 SM 并行调度。

以 A100（$d=64, M \approx 100\text{ KB} = 5 \times 10^4\text{ FP16 elems}$）代入比较：$\frac{d^2}{M} = \frac{4096}{50000} \approx 0.082$，即 FlashAttention 的 HBM 读写量比标准注意力的 $\Theta(N^2)$ 减少了一个数量级以上！

{% enddetails %}

### 2.3 反向传播重计算：为什么多算 13% FLOPs 反而快了 6 倍？

标准反向传播需要前向保存 $N \times N$ 的注意力概率矩阵 $P = \text{softmax}(S)$（显存 $O(N^2)$）。FlashAttention 在前向 **完全不保存 $S$ 和 $P$**，仅向 HBM 写入每行一个标量（归一化分母 $\ell$ 与最大值 $m$，或合并为单标量 LogSumExp $L_i = m_i + \log \ell_i$，总大小仅 $O(N)$）。反向传播时，按块将 $Q_i, K_j, V_j, O_i, dO_i$ 和 $L_i$ 读入 SRAM，直接片上重算 $S_{ij} = Q_i K_j^\top$ 与 $P_{ij} = \exp(S_{ij} - L_i)$ 即可精确还原所有梯度。

{% details 完整数学推导：仅凭 LogSumExp 标量 L_i 在 SRAM 内精确重建反向梯度 dQ, dK, dV %}

给定上游梯度 $dO \in \mathbb{R}^{N \times d}$，由 $O = PV$（其中 $P = \text{softmax}(S)$，$S = QK^\top$）根据矩阵微积分逐层反推：

1. **重建 $P_{ij}$**：利用前向保存的 $L_i = m_i + \log \sum_k \exp(S_{ik} - m_i) = \log \sum_k \exp(S_{ik})$，在 SRAM 中逐块精确还原：
   $$S_{ij} = Q_i K_j^\top, \qquad P_{ij} = \exp(S_{ij} - L_i) = \frac{\exp(S_{ij})}{\sum_k \exp(S_{ik})}$$
2. **求 $dV$ 与 $dP$**：
   $$dV = P^\top dO, \qquad dP = dO \, V^\top$$
3. **求 Softmax 局部梯度 $dS$**：对第 $i$ 行，由于 $\frac{\partial P_{ik}}{\partial S_{ij}} = P_{ik}(\delta_{kj} - P_{ij})$，应用链式法则：
   $$dS_{ij} = \sum_{k=1}^{N} dP_{ik} \frac{\partial P_{ik}}{\partial S_{ij}} = P_{ij} \left( dP_{ij} - \sum_{k=1}^{N} P_{ik} dP_{ik} \right)$$
   关键化简：定义行标量 $D_i = \sum_{k=1}^{N} P_{ik} dP_{ik}$。展开 $dP_{ik} = \langle dO_i, V_k \rangle$，有：
   $$D_i = \sum_{k=1}^{N} P_{ik} \langle dO_i, V_k \rangle = \left\langle dO_i,\, \sum_{k=1}^{N} P_{ik} V_k \right\rangle = \langle dO_i,\, O_i \rangle = \text{rowsum}(dO_i \odot O_i)$$
   $D_i$ 完全不依赖 $P$ 或 $V$，仅需在进入主循环前做一次 $O(Nd)$ 的逐行点积即可预先求出！于是每个分块在片上一步算出：
   $$dS_{ij} = P_{ij} \odot (dP_{ij} - D_i)$$
4. **求 $dQ$ 与 $dK$**：
   $$dQ = dS \, K, \qquad dK = dS^\top Q$$

整个反向过程只增加了一次 $QK^\top$ 重算（1 次额外 GEMM，使反向从 4 次 GEMM 增至 5 次，算力增加约 $13\%\text{–}25\%$），却彻底省去了读写 $N \times N$ 矩阵 $S, P, dP, dS$ 的巨额 HBM 带宽。

{% enddetails %}

讲义给出的标准注意力与 FlashAttention 实测对比直观揭示了“以算换存”的威力：

| 评测指标（GPT-2 中等规模注意力实测） | Standard Attention | FlashAttention | 变化倍数 / 幅度 |
| :--- | :--- | :--- | :--- |
| **计算量（GFLOPs）** | `66.6` | **`75.2`** | **$\uparrow 13\%$**（反向重算 $S, P$ 带来额外算力） |
| **HBM 读写总量（GB）** | `40.3` | **`4.4`** | **$\downarrow 9\times$**（彻底消除 $N \times N$ 矩阵落盘） |
| **端到端运行耗时（ms）** | `41.7` | **`7.3`** | **$\downarrow 6\times$**（带宽瓶颈解除，速度反超） |

在 A100 上的完整端到端基准（Slide 17，覆盖序列长度 `128` 至 `4096`）进一步证实了无近似的双向收益：
- **速度提升（2–4×）**：启用 `Dropout + Masking` 或 `Masking Only` 时，在 `N = 512–4096` 区间稳定取得 **3.8–4.2×** 加速；即便在最轻量的 `No Masking, No Dropout` 配置下也有 **2.0–2.5×** 加速。
- **显存节省（10–20×）**：随着序列长度线性增长，显存压缩比持续放大——在 `Dropout + Masking` 下，从 `N = 128` 的 ~1.5×、`512` 的 ~3.2×、`1024` 的 ~5.6× 跃升至 `2048` 的 **10.5×** 与 `4096` 的 **20.2×**，显存占用严格随序列长度呈 **线性增长** $O(N)$。

---

## 三、FlashAttention-3：面向 Hopper（H100）架构的系统级压榨

### 3.1 为什么 FlashAttention-2 在 H100 上只跑出 35–40% 利用率？

FlashAttention-2 在 A100 上通过反转循环与减少非矩阵运算达到了 **~70%** 的算力利用率。然而当直接迁移到 NVIDIA **H100 80GB SXM5**（BF16/FP16 峰值算力约 `989 TFLOPs/s`，为 A100 的 **3×**）时，性能却撞上了天花板（Slide 19 实测前向吞吐，单位 `TFLOPs/s`）：

| 序列长度 | PyTorch Standard | FlashAttention-1 | FlashAttention-2 | FA-2 相对 H100 峰值利用率 |
| :--- | :--- | :--- | :--- | :--- |
| `512` | `74` | `117` | `322` | ~32.6% |
| `1K` | `100` | `119` | `353` | ~35.7% |
| `2K` | `119` | `118` | `366` | ~37.0% |
| `4K` | `133` | `118` | `361` | ~36.5% |
| `8K` | `139` | `117` | `366` | ~37.0% |
| `16K` | **OOM** | `118` | `358` | ~36.2% |

核心原因在于：**Hopper 架构彻底改变了计算与访存的异步执行模型**，而 FA-2 沿用了 Ampere 时代的同步编程范式（`mma.sync`、手工线程搬运、GEMM 与 Softmax 串行执行），完全没有利用 Hopper 的异步硬件引擎与 FP8 Tensor Cores。

由 **Jay Shah\*, Ganesh Bikshandi\*, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao** 提出的 **FlashAttention-3** 围绕三大支柱展开重构，并辅以持久化核函数、因果 LPT 调度、GQA Packing 与 MLA 扩展，在 Hopper 上实现 **1.6–3×** 加速（且核心算法思想直接延续至 Blackwell）：

1. **拥抱 Hopper 新异步硬件指令**：`WGMMA` 与 `TMA`；
2. **深度异步重叠（Asynchrony）**：跨 Warpgroup 乒乓调度 + Warpgroup 内部 2 阶段重叠；
3. **低精度计算（FP8）**：解决布局一致性、内核内 $V$ 转置与 Hadamard 非相干量化保真。

### 3.2 Hopper 两大核心异步原语：WGMMA 与 TMA

| 硬件原语 | 英文全称与执行粒度 | 核心硬件能力 | 相对 Ampere 时代指令的关键优势 |
| :--- | :--- | :--- | :--- |
| **WGMMA** | Warpgroup Matrix Multiply-Accumulate（4 个连续 Warp = 128 线程协同） | 异步发射大尺寸矩阵乘累加，可直接从 Shared Memory 读取操作数 | **必须使用 WGMMA**：旧同步指令 `mma.sync` 在 H100 上最高仅能触达 **2/3 峰值吞吐**；H100 FP16 配合 WGMMA 峰值达 A100 的 **3×** |
| **TMA** | Tensor Memory Accelerator（独立硬件 DMA 引擎） | 单线程发射描述符，硬件自动处理基址、宽/高、stride 与 padding，异步完成 2D/多维张量 `gmem ↔ smem` 搬运 | 极大加速全局内存到共享内存拷贝，省去大量地址计算指令并 **大幅节省线程寄存器**，且支持异步屏障通知 |

两者最本质的共同特征是 **异步性（Asynchrony）**：线程发出 `WGMMA` 或 `TMA` 指令后无需原地阻塞，可以立刻继续发射其他计算（如 Softmax 指数运算），从而让异构硬件单元并行运转。

### 3.3 为什么必须重叠 GEMM 与 Softmax？精确周期预算剖析

当 Tensor Core 吞吐随代际暴涨时，**特殊函数单元**（SFU，负责执行 Softmax 中的指数指令 `MUFU.EX2`）的吞吐却几乎原地踏步。以 `headdim = 128`、块尺寸 `128 × 128` 在 H100 单 SM 上的单次迭代周期预算为例（Slide 22）：

<div class="formula-card">
<div class="box-label">H100 单 SM 周期预算：WGMMA vs MUFU.EX2（block 128 × 128, d = 128）</div>

1. **两次 FP16 WGMMA**（$S = QK^\top$ 与 $O \mathrel{+}= PV$，各 $2 \times 128 \times 128 \times 128$ FLOPs）：
   $$\text{FLOPs}_{\text{GEMM}} = 2 \times \left(2 \times 128 \times 128 \times 128\right) = 8{,}388{,}608 \approx 8.4\text{ MFLOPs}$$
   H100 单 SM FP16 Tensor Core 吞吐为 `4096 FLOPs/cycle`，所需周期：
   $$T_{\text{WGMMA}} = \frac{8{,}388{,}608}{4096} = \mathbf{2048\text{ cycles}}\quad (\text{单次 GEMM 仅 } 1024\text{ cycles})$$

2. **Softmax 指数计算**（对 $128 \times 128$ 分数块执行以 2 为底指数指令 `MUFU.EX2`）：
   $$\text{Ops}_{\text{EX2}} = 128 \times 128 = 16{,}384\text{ OPS}$$
   H100 单 SM SFU 吞吐仅 `16 OPS/cycle`，所需周期：
   $$T_{\text{EX2}} = \frac{16{,}384}{16} = \mathbf{1024\text{ cycles}}$$

</div>

即便不算最大值归约、减法与行求和，仅 `MUFU.EX2` 耗时就高达 WGMMA 总周期的 **50%**！若切换至 **FP8**（WGMMA 吞吐翻倍，两次 GEMM 合计仅 `1024 cycles`）或 **Blackwell B200**，WGMMA 与 `MUFU.EX2` 甚至达到 **1:1 持平（同为 `1024 cycles`）**。如果让 GEMM 和 Softmax 串行执行，Tensor Core 将有 33%–50% 的时间白白空转——**必须让 SFU 在 Tensor Core 忙于 WGMMA 的同时并行执行 `MUFU.EX2`**。

### 3.4 两级异步重叠：跨 Warpgroup 乒乓与组内 2 阶段流水

FlashAttention-3 采用 **Producer-Consumer Warp Specialization**（将 1 个 Producer Warpgroup 专职负责 TMA 异步加载 KV，2 个 Consumer Warpgroups 专职执行计算，并动态调整寄存器配额 `setmaxnreg` 把 Producer 省下的寄存器拨给 Consumer），随后在 Consumer 侧叠加两级重叠调度：

#### 1. 跨 Warpgroup 乒乓调度（Inter-warpgroup Pingpong Scheduling）

把工作交给硬件 Warp Scheduler 自由调度虽能凑合运行，但两个 Consumer Warpgroup 往往会同时冲向 Tensor Core 争抢资源，又同时冲向 SFU 排队堵车。FlashAttention-3 使用显式同步屏障（`bar.sync`）人为错开两个 Warpgroup 的相位：

```text
时间轴 ──►   | Phase 1 | Phase 2 |  bar.sync  | Phase 3 | Phase 4 | Phase 5 |  bar.sync  | ...
Warpgroup 1: [ GEMM0  ][ Softmax ]─────┼─────[ GEMM1  ][ GEMM0  ][ Softmax ]─────┼─────
Warpgroup 2:           [ GEMM0  ][ Softmax ]─────┼─────[ GEMM1  ][ GEMM0  ][ Softmax ]──
                         ▲                               ▲
             WG1 跑 Softmax 时，WG2 独占 Tensor Core；WG2 跑 Softmax 时，WG1 独占 Tensor Core！
```

当 Warpgroup 1 进入 `Softmax`（占用 SFU）时，Warpgroup 2 恰好在执行 `GEMM0 / GEMM1`（独占 Tensor Core）；随后在 `bar.sync` 处交换角色。仅此一项显式乒乓调度，H100 实测吞吐便从 **`580 TFLOPS` 跃升至 `640 TFLOPS`**（+10.3%）。

#### 2. 组内 2 阶段重叠（Intra-warpgroup 2-Stage Overlapping）

在单个 Warpgroup 内部，`GEMM0(k)` $\to$ `Softmax(k)` $\to$ `GEMM1(k)` 存在严格的数据依赖，看似无法重叠。但跨迭代观察会发现：**第 $k$ 轮的 `GEMM1`（$P^{(k)} V^{(k)}$）与第 $k+1$ 轮的 `GEMM0 / Softmax` 彼此完全独立！**

借助 `WGMMA` 的异步发射能力，单个 Warpgroup 可以把第 $k$ 轮的 `WGMMA1(k)` 与第 $k+1$ 轮的 `Softmax(k+1)` 重叠在同一时间窗口执行（Slide 24）：

```text
时间轴 ──►    | t0  |   t1    | t2  |    t3     | t4  |    t5     | ... |   t_end   |
WGMMA0 (QKᵀ): [  0  ]         [  1  ]           [  2  ]                 [N-1]
Softmax:            [    0    ]     [     1     ]     [     2     ]         [  N-1  ]
WGMMA1 (PV):                        [  0  ]           [  1  ]               [ N-2 ] [ N-1 ]
                                      ▲
                      WGMMA1(k) 异步在后台跑 Tensor Core，前景同时跑 Softmax(k+1)！
```

- **性能收益**：实测吞吐从 **`640 TFLOPS` 进一步提升至 `670 TFLOPS`**。
- **工程代价**：**更高的寄存器占用**——因为下一轮 `GEMM0` 的分数累加器与当前轮 `GEMM1` 的输入操作数必须同时保持活跃（live concurrently），需要在块尺寸与寄存器溢出（Spill）之间精细权衡。

### 3.5 FP8 低精度加速与 Hadamard 非相干处理

H100 的 **FP8 Tensor Cores** 将 WGMMA 吞吐再翻一倍（达到 A100 FP16 吞吐的 **6×**），但在注意力内核中落地 FP8 面临两类硬骨头：

1. **硬件布局约束（Layout Conformance）与内核内 $V$ 转置**：FP8 `WGMMA` 要求两个输入操作数满足特定的 $K$-major 内存排布，导致 $P V$ 矩阵乘所需的 $V$ 张量排布与常规 BF16 路径不兼容；FlashAttention-3 利用 Hopper 指令在片上完成 **in-kernel $V$ transpose** 并对齐寄存器碎片排布，同时采用 **分块量化（Block Quantization）** 为每个分块维护独立的缩放因子，抑制长序列跨块动态范围漂移。
2. **离群值（Outliers）导致的严重量化误差**：大语言模型的 $Q, K$ 激活中普遍存在少量幅度极大的离群通道，直接量化到动态范围狭窄的 FP8（如 E4M3）会拉大整个块的量化步长，导致其余 99.9% 的正常数值精度崩塌。

**数学解法：非相干处理（Incoherent Processing）**。用一个随机正交矩阵 $J$（工程中采用带随机符号翻转的快速 **Hadamard 矩阵**，$JJ^\top = I$，乘法复杂度仅 $O(d \log d)$）同时右乘 $Q$ 与 $K$：

<div class="formula-card">
<div class="box-label">正交变换保内积与离群值能量均摊</div>

$$S = QK^\top = Q I K^\top = Q (J J^\top) K^\top = (QJ)(KJ)^\top$$

**为什么有效？**
- **数学完全等价**：由于 $JJ^\top = I$，旋转后的点积矩阵 $S$ 与原始 $QK^\top$ 严格相等，不改变任何注意力语义。
- **离群值被“抹平”**：若某一行只有一个极大离群值 $[M, 0, \dots, 0]$，右乘归一化 Hadamard 矩阵 $J = \frac{1}{\sqrt{d}} H_d D$（$D$ 为随机 $\pm 1$ 对角阵）后，其最大元素幅值被均匀分散到所有 $d$ 个坐标上，峰值幅值骤降 $\sqrt{d}$ 倍（$d=128$ 时降低超过 **11 倍**！），从而极大缩小 FP8 量化步长与舍入误差。

</div>

在含 **0.1% 大幅值离群值** 的正态分布 QKV 合成基准上，Slide 26 给出了精确的 RMSE 量化误差消融表：

| 精度与方法 | RMSE 数值误差（越低越好） | 相对结论 |
| :--- | :--- | :--- |
| Baseline FP16 | `3.2e-4` | 朴素 FP16 参考实现 |
| FlashAttention-2 FP16 | **`1.9e-4`** | FP32 累加器带来更低舍入误差 |
| FlashAttention-3 FP16 | **`1.9e-4`** | 与 FA-2 保持同等高精度 |
| Baseline FP8（直接每张量量化） | `2.4e-2` | 离群值主导量化区间，误差剧增 |
| **FlashAttention-3 FP8（分块量化 + 非相干处理）** | **`9.1e-3`** | **量化误差降低 2.6×**（$2.4\text{e-2} / 9.1\text{e-3} \approx 2.64\times$） |
| 消融：关闭 Block Quant（No block quant） | `9.3e-3` | 非相干处理贡献了最核心的误差削减 |
| 消融：关闭非相干处理（No incoherent processing） | `2.4e-2` | 退回与 Baseline FP8 相同的高误差水平 |

### 3.6 持久化核函数（Persistent Kernels）与 LPT 因果负载均衡

当主循环（Mainloop）被优化到接近硬件极限后，另外两个原本不起眼的系统瓶颈浮出水面：**Prologue/Epilogue 串行开销** 与 **因果掩码导致的 SM 负载严重不均**。

#### 1. Persistent Kernels：用异步 TMA Store 隐藏 Prologue 与 Epilogue

传统 GPU Kernel 为每个输出分块启动一个独立的线程块（CTA），每个 CTA 都要经历 `Prologue（加载 Q 和首块 KV）→ Mainloop → Epilogue（将 O 与 LSE 写回 HBM）` 的完整生命周期；块间切换导致 Tensor Cores 在头尾阶段反复空转。

**Persistent Kernels** 固定只启动 **等于 GPU SM 数量** 的 CTA（如 H100 为 132 个），常驻 SM 并通过内部调度循环连续消费多个工作块（Work Tiles）。借助 **异步 TMA Store**，当上一个工作块（Tile 1）进入 Epilogue 写回 $O, \text{LSE}$ 的同时，CTA 即可立即启动下一个工作块（Tile 2）的 Prologue 加载新 $Q$ 与首块 $KV$，实现 **Epilogue + Prologue + Mainloop 三重重叠**，将实测吞吐从 **`670 TFLOPS` 推升至 `700 TFLOPS`**。

#### 2. 因果注意力的 LPT（Longest-Processing-Time-First）负载均衡

在自回归因果注意力（Causal Attention）中，注意力矩阵是一个 **下三角矩阵**：第 1 行块只需计算 1 个 KV 块，第 2 行块需计算 2 个 KV 块，第 $k$ 行块需计算 $k$ 个 KV 块。各工作块的计算量极度不均！

下面完整复现讲义（Slides 29–48）的 **2 Batches × 4 行块、3 个 SM Workers** 步进调度对比（总工作量 $= 2 \times (1 + 2 + 3 + 4) = 20$ 个 KV 块，3 台 SM 的理论最优完成时间下界为 $\lceil 20 / 3 \rceil = 7$）：

| 调度策略 | 任务派发顺序（括号内为该 Tile 需处理的 KV 块数） | 各 SM 最终承接任务与总块数 | Makespan 总步数 | 尾部气泡分析 |
| :--- | :--- | :--- | :--- | :--- |
| **朴素顺序调度**（从上到下按行派发） | Batch 0: `1, 2, 3, 4` $\to$ Batch 1: `1, 2, 3, 4` | SM1: `1 + 4 + 4` = **9**<br>SM2: `2 + 1 + 2` = **5**<br>SM3: `3 + 3` = **6** | **`T = 9`** | 工作分布 `[9, 5, 6]`；**最长 Tile（长度 4）总被排在最后**，导致 SM2/SM3 早在 $T=5, 6$ 就空转等 SM1！ |
| **LPT 调度**（Longest-Processing-Time-First，按块长降序派发） | 先派最长块：`4, 4, 3, 3, 2, 2, 1, 1`（谁先空闲谁领下一个最长未分配块） | SM1: `4 + 2 + 1` = **7**<br>SM2: `4 + 2 + 1` = **7**<br>SM3: `3 + 3` = **6** | **`T = 7`** | 工作分布 **`[7, 7, 6]`**，**精准触达理论最优下界 7**，消除尾部拖尾气泡！ |

- **实测加速**：因果注意力吞吐从 **`670 TFLOPS` 跃升至 `730 TFLOPS`**（+9%）。
- **关键工程 caveats —— L2 Cache Swizzling**：纯按最长任务优先跨 Batch 乱序派发会破坏多个 $Q$ 行块复用同一份 $K, V$ 块时的 **L2 缓存局部性**，引发 L2 缓存抖动（Thrashing / Spill）。因此 FlashAttention-3 在持久化调度器中结合了 **L2 Swizzling**，在保持相邻头/同批次 KV 缓存命中的前提下执行倒序（LPT）派发。

### 3.7 H100 80GB SXM5 全景基准实测（BF16 & FP8）

以下完整汇总讲义 Slides 49–51 的 H100 80GB SXM5 实测前向吞吐（软件栈：`CUDA Toolkit 12.8`, `Triton 3.1`, `cuDNN 9.6`，单位均为 `TFLOPs/s`）：

#### 1. BF16 `head_dim = 128`（相对 FA-2 提速 **1.8–2.2×**，因果速度达 `730–756 TFLOPS ≈ Matmul` 速度）

| 序列长度 | 非因果：Standard / FA-2 / Triton / cuDNN / **FA-3** | 因果：Standard / FA-2 / Triton / cuDNN / **FA-3** |
| :--- | :--- | :--- |
| `1K` | `100` / `337` / `382` / `607` / **`600`** | `31` / `255` / `277` / `445` / **`458`** |
| `2K` | `119` / `354` / `422` / `665` / **`676`** | `34` / `295` / `336` / `537` / **`592`** |
| `4K` | `133` / `363` / `441` / `692` / **`713`** | `35` / `318` / `377` / `602` / **`683`** |
| `8K` | `139` / `367` / `451` / `704` / **`742`** | `35` / `330` / `403` / `633` / **`729`** |
| `16K` | `OOM` / `368` / `449` / `708` / **`750`** | `OOM` / `336` / `421` / `655` / **`756`** |

#### 2. BF16 `head_dim = 256`（最高触达 **841 TFLOPS**，约 **85%** H100 峰值利用率）

| 序列长度 | 非因果：FA-2 / cuDNN / **FA-3** | 因果：FA-2 / cuDNN / **FA-3** |
| :--- | :--- | :--- |
| `1K` | `317` / `615` / **`657`** | `254` / `447` / **`474`** |
| `2K` | `330` / `700` / **`750`** | `280` / `551` / **`622`** |
| `4K` | `336` / `744` / **`798`** | `296` / `616` / **`727`** |
| `8K` | `339` / `766` / **`827`** | `300` / `647` / **`789`** |
| `16K` | `341` / `775` / **`841`** | `309` / `668` / **`823`** |

#### 3. FP8 `head_dim = 256`（最高触达 **1276 TFLOPS ≈ 1.3 PFLOPS**）

| 序列长度 | 非因果：Triton / cuDNN / **FA-3** | 因果：Triton / cuDNN / **FA-3** |
| :--- | :--- | :--- |
| `1K` | `664` / `878` / **`962`** | `425` / `449` / **`646`** |
| `2K` | `766` / `1001` / **`1125`** | `520` / `768` / **`865`** |
| `4K` | `854` / `1087` / **`1217`** | `591` / `1015` / **`1044`** |
| `8K` | `897` / `1122` / **`1259`** | `628` / `1056` / **`1156`** |
| `16K` | `903` / `1139` / **`1276`** | `663` / `1099` / **`1216`** |

<div class="intuition-box">
<div class="box-label">为什么 head_dim = 256 的 TFLOPS 比 head_dim = 128 更高？</div>

回顾周期预算：对同一个 $128 \times 128$ 的分数块，Softmax 的 `MUFU.EX2` 周期 **只与 $B_r \times B_c$ 有关**（恒为 `1024 cycles`），而两次 GEMM 的 FLOPs 与头维度 $d$ 成正比！当 $d$ 从 `128` 翻倍到 `256` 时，WGMMA 算力密度翻倍而 Softmax 相对开销减半，Tensor Core 得以更容易把 SFU 与访存延迟完全掩盖，推动 BF16 吞吐冲上 `841 TFLOPS`、FP8 冲上 `1.28 PFLOPS`。

</div>

---

## 四、解码推理优化：Flash-Decoding 与 GQA Packing

训练与 Prefill 阶段中，$Q$ 与 $K, V$ 的序列长度相等且很长（如 $N_q = N_{kv} = 8\text{K}$），天然有足够的 $Q$ 行块把全卡 132 个 SM 喂饱。但在自回归 **解码（Decode）** 阶段，情况发生剧烈翻转：**查询长度 $N_q$ 极短**（常规解码 $N_q = 1$，投机解码/树验证 $N_q \approx 4\text{–}16$），而 **上下文 KV 长度 $N_{kv}$ 极长**（如 `128K`）。

### 4.1 旧优化：Flash-Decoding（沿 KV 序列长度并行切分）

常规 FlashAttention-2 仅沿 `(batch_size, num_heads, N_q)` 三个维度切分并行 CTA。在长上下文小批量解码时（例如 `batch = 2, N_q = 1, N_kv = 128k`），并行任务数远少于 H100 的 132 个 SM，导致超过 80% 的 SM 彻底闲置，同时无法打满 `3.35 TB/s` 的 HBM3 带宽！

**Flash-Decoding（Split-KV）** 从 FA-2 起引入两阶段并行化：
1. **Stage 1（Split-KV 并行扫描）**：将长 KV 序列沿长度维度切分为 $S$ 个分片（如讲义 Slide 53 的 `Split 1/5 ... Split 5/5`），让多个 SM 并行计算同一 Query 对不同 KV 分片的局部精确注意力输出 $O^{(s)}$ 与标量 LogSumExp $L^{(s)}$；
2. **Stage 2（轻量跨分片归约）**：启动一个极快的 Reduction Kernel，按精确 Softmax 重缩放公式合并 $S$ 份局部结果。

{% details 数学推导：Flash-Decoding 跨分片 LogSumExp 无损合并公式 %}

设第 $s \in \{1, \dots, S\}$ 个 KV 分片返回的局部注意力输出与对数分母为：
$$O^{(s)} = \frac{\sum_{j \in \mathcal{I}_s} e^{s_j} v_j}{\sum_{j \in \mathcal{I}_s} e^{s_j}}, \qquad L^{(s)} = \log \sum_{j \in \mathcal{I}_s} e^{s_j}$$

先求全局最大对数分母以保数值稳定：$L_{\max} = \max_{1 \le s \le S} L^{(s)}$，再计算全局精确 LogSumExp：
$$L_{\text{global}} = L_{\max} + \log \sum_{s=1}^{S} \exp\!\left(L^{(s)} - L_{\max}\right)$$

于是每个分片的精确全局权重为 $w_s = \exp\!\left(L^{(s)} - L_{\text{global}}\right) = \dfrac{\sum_{j \in \mathcal{I}_s} e^{s_j}}{\sum_{t=1}^{S}\sum_{j \in \mathcal{I}_t} e^{s_j}}$，最终精确输出只需一次加权求和：
$$O = \sum_{s=1}^{S} \exp\!\left(L^{(s)} - L_{\text{global}}\right) O^{(s)}$$

验证：$\sum_s w_s O^{(s)} = \frac{\sum_s \sum_{j \in \mathcal{I}_s} e^{s_j} v_j}{\sum_t \sum_{j \in \mathcal{I}_t} e^{s_j}} = \text{softmax}(s) V$，数学完全精确，且阶段 2 仅处理 $S \times d$ 的极小张量，延迟可忽略。

{% enddetails %}

### 4.2 新优化：GQA Packing 攻克 WGMMA Tile 量化浪费

即便做了 Split-KV，Hopper 硬件上还隐藏着一个致命的 **Tile 量化效应（Tile Quantization Effect）**：
- `WGMMA` 指令在 $M$ 维度（即 Query 行数维度）的硬件最小块高为 **`M = 64`**！
- 在投机解码（例如 `seqlen_q = 4`）中，如果按单个 Query 头独立映射到一个 `64 × 128` 的 WGMMA Tile，只有顶部 `4` 行是有效数据，其余 **`60` 行（高达 93.75%！）全填零空算**，不仅浪费 Tensor Core 算力，还迫使同一个 KV 头被重复读取 $g$ 遍！

**GQA Packing 的核心思路**：在 **MQA / GQA**（Grouped-Query Attention，见 [Lecture 05 · LLM 架构](../lec05-llm-architecture/)）中，同一组内的 $g = H_q / H_{kv}$ 个查询头共享 **完全相同的 $K, V$ 头**。因此可以把这 $g$ 个查询头的 $N_q$ 个查询 token **纵向打包进同一个 WGMMA Tile 的 M 维度**！
- **实例对照（Slide 54）**：MQA-16（$g = 16$）且 `seqlen_q = 4`：
  - 未打包：单头只占 `4 / 64` 行，利用率 **6.25%**；
  - 打包后：`16 个头 × 4 个 token = 64` 行，**100% 填满 `64 × 128` WGMMA Tile**，同时让一份加载进 SRAM 的 KV 块被 16 个查询头复用一次！
- **FA-2 vs FA-3 演进**：FA-2 仅支持 `seqlen_q = 1` 的简单 `reshape` 打包；**FA-3 将 GQA Packing 推广至任意 `seqlen_q`**（需要正确处理打包行内不同头对应的因果掩码偏移与归约索引），这不仅在解码期带来暴增，在部分 compute-bound 且 `seqlen_q` 不是 64 整数倍的场景中也能消除 Tile 量化损耗。

### 4.3 MQA-16 BF16 解码实测与 KV Cache 显存交互实验

在 H100 80GB PCIe 上测试 MQA-16（`head_dim = 128, seqlen_q = 4`，保持总 token 预算 `context_len × batch_size = 256K` 恒定，**延迟越低越好**，Slide 55）：

| `(Context Length, Batch Size)` | FlashAttention-2 延迟（μs） | FlashAttention-3 延迟（μs） | 端到端加速比 |
| :--- | :--- | :--- | :--- |
| `(1k, 256)` | `658` | **`93`** | **7.08×** |
| `(2k, 128)` | `612` | **`98`** | **6.24×** |
| `(4k, 64)` | `568` | **`85`** | **6.68×** |
| `(8k, 32)` | `561` | **`86`** | **6.52×** |
| `(16k, 16)` | `568` | **`88`** | **6.45×** |
| `(32k, 8)` | `570` | **`86`** | **6.63×** |
| `(64k, 4)` | `572` | **`87`** | **6.57×** |
| `(128k, 2)` | `566` | **`88`** | **6.43×** |

结合 Split-KV、异步 TMA 加载与 GQA Packing，FA-3 在全序列区间内将解码延迟稳定压低至 **`85–98 μs`**，相对 FA-2 取得 **6.2–7.1×** 的巨大领先，且即使 Batch 缩至 2、上下文拉长至 `128K` 也几乎没有延迟抖动。

下面通过交互模拟器动手观察 **GQA KV 头数** 与 **上下文长度** 如何共同决定 KV Cache 的 HBM 占用与最大并发批大小（这也是长上下文解码为何既要 GQA Packing 压榨带宽，又要下讲 PagedAttention 消除显存碎片的根本原因）：

<div class="interactive-widget" data-widget="llmsys-kv-paged"></div>

> **动手观察**：
> 1. 保持 `可用 KV 显存 = 32 GB`、`序列长度 = 4096`，将 `GQA KV Heads` 从 `32`（标准 MHA）拉低至 `8`（Llama-3-8B GQA-4）再至 `2`，观察单请求 KV Cache 如何缩小 **16×**、最大并发请求数同步放大 **16×**——KV 头越少，每个 KV 头对应的查询头倍率 $g$ 越大，GQA Packing 填满 64 行 WGMMA Tile 的收益越显著。
> 2. 将 `序列长度` 拉至 `32768`，观察单请求 KV 体积与并发批上限的挤压：当 `最大并发请求数` 跌至个位数时，常规按 Batch 并行已无法喂饱 132 个 SM，必须依靠 **Flash-Decoding（Split-KV）** 维持 HBM 带宽饱和。

---

## 五、前沿演进：MLA 宽头特化与 Blackwell 新一代硬件

### 5.1 Multi-head Latent Attention（MLA）：大头维度的非对称 Warp 特化

DeepSeek-V2 / V3 采用的 **多头潜在注意力**（MLA，原理详参 [Lecture 05 · LLM 架构](../lec05-llm-architecture/)）将所有头的键值压缩至单一低秩潜在向量 $c_{KV} \in \mathbb{R}^{512}$，并在解码期通过权重吸收（Matrix Absorption）把解压矩阵合并进查询侧，使得直接参与注意力计算的张量呈现极特殊的 **超宽头维度**：

$$d_{qk} = 576\ (512\text{ latent} + 64\text{ RoPE}), \qquad d_v = 512$$

这在 Hopper 上触发了一个全新的硬件硬约束——**寄存器文件容量不足（Standard splitting doesn't have enough registers）**！

<div class="intuition-box">
<div class="box-label">算笔精确寄存器账：为什么标准 Warpgroup 切分装不下 MLA？</div>

Hopper 上每个线程最多拥有 **255 个 32-bit 寄存器**；一个 Warpgroup 含 `128` 个线程，全组 FP32 寄存器物理硬上限为 $128 \times 255 = 32{,}640$ 个。
- 如果让单个 Warpgroup 按常规方式负责一个 `64` 行 $Q$ 块（$B_r = 64, B_c = 64$）：
  - 存储 $O \in \mathbb{R}^{64 \times 512}$ 的 FP32 累加器需要 $\dfrac{64 \times 512}{128} = \mathbf{256}$ 个寄存器/线程——**仅仅 $O$ 累加器本身就已经超过 255 的物理硬上限！**
  - 更何况还需要额外 $\dfrac{64 \times 64}{128} = \mathbf{32}$ 个寄存器/线程存放 $QK^\top$ 累加器 $S \in \mathbb{R}^{64 \times 64}$，再加上循环控制、Softmax 统计量与临时变量，根本无法编译执行或会引发毁灭性的 Local Memory Spill。

</div>

**FlashAttention-3 的解法：非对称 Warp Specialization（Slide 57）**。将 $d_v = 512$ 的输出累加器沿通道维度均分为左半 `256` 与右半 `256`，交由两个 Consumer Warpgroup **非对称分工**：

| Warpgroup 角色 | 承担的矩阵计算任务 | 累加器矩阵尺寸 | 每线程累加寄存器占用 | 硬件可行性 |
| :--- | :--- | :--- | :--- | :--- |
| **WG1** | **既算** `QK Matmul`，**又算**左半 `PV Matmul` | `64 × 64` + `64 × 256` | $32 + 128 = \mathbf{160\text{ regs/thread}}$ | 留出 ~95 寄存器给 Softmax 与地址控制，零 Spill |
| **WG2** | **只算**右半 `PV Matmul`（从 SMEM 读取 WG1 算好的 $P$） | `64 × 256` | $\mathbf{128\text{ regs/thread}}$ | 寄存器宽松，与 WG1 并行吞吐两半输出 |

**为什么 MLA 连 `seqlen_q = 1` 解码都直接进入 Compute-Bound 区间？**
由于 `128` 个查询头共享同一份长度为 $576$ 的 latent+RoPE 缓存，每从 HBM 读取 1 个 token 的缓存（仅 $576 \times 2 = 1{,}152\text{ B}$，因为 $V$ 直接取自 $c_{KV}$ 的前 512 维，无需额外搬运独立 $V$！），就能服务全部 128 个查询头完成 $QK^\top$ 与 $PV$ 两次乘加：

$$\text{FLOPs/token} = 2 \times 128 \times 576 + 2 \times 128 \times 512 = 278{,}528\text{ FLOPs}$$

$$\text{AI}_{\text{MLA, } N_q=1} = \frac{278{,}528\text{ FLOPs}}{1{,}152\text{ Bytes}} \approx \mathbf{241.8\text{ FLOPs/Byte}}$$

这已经直逼 H100 实际有效计算屋顶线拐点（有效吞吐 `750–800 TFLOPS / 3.35 TB/s ≈ 225–240 FLOPs/Byte`）！在 H100 80GB SXM5 上（`batch = 128, query heads = 128, seqlen_q = 1`，Slide 58），FlashAttention-3 全面超越 DeepSeek FlashMLA：

| 上下文序列长度 | `1K` | `2K` | `4K` | `8K` | `16K` | `32K` | `64K` | `128K` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DeepSeek FlashMLA（TFLOPs/s）** | `360` | `459` | `521` | `545` | `568` | `573` | `569` | `568` |
| **FlashAttention-3（TFLOPs/s）** | **`431`** | **`521`** | **`582`** | **`616`** | **`631`** | **`637`** | **`643`** | **`646`** |

### 5.2 Blackwell（B200）新 SASS 指令与双 Q 块乒乓流水（FlashAttention-4 演进方向）

进入 NVIDIA **Blackwell（B200）** 时代（对应 CUTLASS Example 77 `77_blackwell_fmha` 与后续 FlashAttention-4 的设计主线），Tensor Core 算力再次翻倍，把 **指令发射带宽** 与 **SFU Softmax 瓶颈** 推向了新的极限。

#### 1. 新 SASS 指令缓解发射压力（Reducing Issuing Pressure）

- **硬件瓶颈**：Blackwell 单个 SM 每周期最多只能发射 **4 条指令**，而其 FP32 FMA 峰值吞吐高达 **128 ops/cycle**（4 个 Warp Scheduler × 每条指令覆盖 32 线程 = 128 ops）。这意味着只有几乎每一周期全发 FMA 指令才能触达标量峰值，任何非 FMA 指令（如地址算术、常规 max 比较、单独的加/乘）都会直接抢占宝贵的发射槽位。
- **Blackwell 新增指令原语（Slide 59）**：

| 新 SASS 指令 | 功能与吞吐增益 | 编程调用接口（PTX / CUDA C++ Intrinsics） | 在 FlashAttention 中的作用 |
| :--- | :--- | :--- | :--- |
| **`FADD2` / `FMUL2` / `FFMA2`** | **单条指令执行 2 个 FP32 运算**（Packed FP32x2，发射压力直接减半） | PTX：`add.f32x2` / `mul.f32x2` / `fma.f32x2`<br>Intrinsics：`__fadd2_rn` / `__fmul2_rn` / `__ffma2_rn` | 批量加速 Softmax 减最大值、乘缩放系数 $\log_2 e$、输出累加器重缩放 $O \leftarrow \alpha O$ |
| **`FMNMX3`** | **3 输入浮点最大值/最小值**，一次比较 3 个数，减少比较指令数 | 暂无直接 intrinsic，但写成 `fmax(a, fmax(b, c))` 时 **NVCC 编译器会自动生成** | 显著缩短 Online Softmax 中每行寻找局部最大值 `rowmax` 的指令序列 |

#### 2. B200 周期失衡与双 Q 块乒乓流水（Pingpong Again）

在 **B200** 上考察与前文完全相同的配置（`headdim = 128, block_size = 128 × 128`，BF16，Slide 60）：
- **BF16 UMMA**（Blackwell 新一代统一矩阵乘累加，搭配专用片上张量内存 TMEM）：单 SM 吞吐翻倍至 **`8192 FLOPs/cycle`**，单次 `128 × 128 × 128` GEMM（$4.19\text{ MFLOPs}$）仅需：
  $$T_{\text{UMMA, 1 GEMM}} = \frac{2 \times 128^3}{8192} = \mathbf{512\text{ cycles}}$$
- **Softmax `MUFU.EX2`**：SFU 吞吐依然维持在 `16 OPS/cycle`，耗时仍为：
  $$T_{\text{EX2}} = \frac{128 \times 128}{16} = \mathbf{1024\text{ cycles}}$$

**关键比例恰好变成 `512 + 512 = 1024 cycles`**：一次 Softmax 的时间刚好等于 **两次 GEMM（一次 $PV$ + 一次 $QK^\top$）的时间总和**！

因此，CUTLASS Example 77 在 Blackwell 上再次祭出 **双 Q 块乒乓调度**：将同一个 CTA 的查询块拆为高半块 $Q^H$ 与低半块 $Q^L$，让 `MUFU`（SFU）连续 100% 满载执行 $P_0^H \to P_0^L \to P_1^H \to P_1^L$，同时让 `Tensor Cores` 在每一段 `1024 cycles` 的 Softmax 窗口内精准塞入另一半块的 `O = P·V (512c)` 与下一轮 `S = Q·K (512c)`：

```text
周期窗口 (每格 512c) |  0–512  | 512–1024 | 1024–1536 | 1536–2048 | 2048–2560 | 2560–3072 | 3072–3584 | 3584–4096 |
Tensor Cores (H半): [ S0^H=Q^H·K0 ]                  [ O^H=P0^H·V0 ][ S1^H=Q^H·K1 ]                  [ O^H=P1^H·V1 ][ S2^H=Q^H·K2 ]
MUFU (Softmax 1024c):         [   P0^H = softmax(S0^H)   ][   P0^L = softmax(S0^L)   ][   P1^H = softmax(S1^H)   ][   P1^L = softmax(S1^L)   ]
Tensor Cores (L半):           [ S0^L=Q^L·K0 ]                                        [ O^L=P0^L·V0 ][ S1^L=Q^L·K1 ]
```

观察上述时序图可以发现一个极其工整的硬件对称美：
- 在 `1536–2560` 这 `1024 cycles` 里，MUFU 正在算 $P_0^L = \text{softmax}(S_0^L)$，而 Tensor Cores 刚好无空隙地连续跑完 $O^H = P_0^H V_0$（512c）与 $S_1^H = Q^H K_1$（512c）；
- 紧接着在 `2560–3584` 这 `1024 cycles` 里，MUFU 无缝切去算 $P_1^H = \text{softmax}(S_1^H)$，而 Tensor Cores 刚好跑完 $O^L = P_0^L V_0$（512c）与 $S_1^L = Q^L K_1$（512c）！
- **稳态下，Tensor Cores 与 MUFU 双双达到近乎 100% 满载！**（而在后续面向 Blackwell 的 FlashAttention-4 中，这一思路会进一步与 TMEM、软件模拟多项式指数分流 SFU 压力等技术结合，继续突破算力墙。）

---

## 六、演进全景对照与工程自检

### 6.1 四代硬件注意力优化演进全景

| 演进代际 / 平台 | 代表硬件原语 | 核心算法与调度突破 | 关键量化收益 |
| :--- | :--- | :--- | :--- |
| **FlashAttention-1**（Ampere A100） | `mma.sync`、Shared Memory | IO 感知分块 + Online Softmax 重缩放 + $O(N)$ 统计量反向重计算 | 相对标准注意力提速 **2–4×**（反向 **6×**），显存省 **10–20×**，HBM IO 降 **9×** |
| **FlashAttention-2**（Ampere A100） | `mma.sync`、Warp 切分优化 | 反转内外循环（外 $Q$ 内 $KV$）、延迟归一化单标量 $L$、Flash-Decoding（Split-KV） | A100 达 **~70%** 利用率；但迁移 H100 仅 `35–40%`（`~366 TFLOPS`） |
| **FlashAttention-3**（Hopper H100） | 异步 `WGMMA`、`TMA`、FP8 Tensor Core | Producer-Consumer 特化 + 跨/内 Warpgroup 重叠 + FP8 Hadamard 非相干处理 + Persistent Kernel + LPT（含 L2 Swizzle）+ 任意长度 GQA Packing + MLA 非对称分工 | BF16 最高 **841 TFLOPS**（因果 **756 TFLOPS**），FP8 最高 **1.3 PFLOPS**，MQA 解码降延迟 **6–7×**，MLA 解码 **646 TFLOPS** |
| **Blackwell FMHA / FA-4 方向**（B200） | `UMMA`、TMEM、`FADD2/FMUL2/FFMA2`、`FMNMX3` | 双路打包指令压缩发射压力 + $Q^H/Q^L$ 双块 `512+512 = 1024c` 精准填满 MUFU 乒乓流水 | 在 Tensor Core 吞吐再翻倍（`8192 FLOPs/c`）下维持 Tensor Core 与 SFU 同步满载 |

### 6.2 工程自检思考题

{% details 自检 1：为什么 FlashAttention 反向传播增加了 13% 的 FLOPs，运行时间反而缩短了 6 倍？这在什么条件下会失效？ %}

**解析**：
标准注意力反向传播处于严重的 **Memory-Bound** 区间：必须从 HBM 读写 $N \times N$ 大小的 $S, P, dP, dS$ 等中间矩阵（实测 `40.3 GB`），Tensor Core 绝大多数周期都在等待数据。FlashAttention 通过片上重算 $S, P$ 仅增加了 1 次 $QK^\top$ GEMM（总 FLOPs 仅从 `66.6` 增至 `75.2 GFLOPs`），却把 HBM 读写骤降 9 倍至 `4.4 GB`，算子从严重带宽受限转向计算高效执行，因此耗时从 `41.7 ms` 暴跌至 `7.3 ms`。
**边界条件**：如果序列长度 $N$ 极短（例如 $N \le 64$），$N \times N$ 中间矩阵本来就能完全留在 L2/SRAM 中且 Kernel 启动开销占主导，此时重计算节省的 HBM 流量微乎其微，加速收益会收窄甚至消失。

{% enddetails %}

{% details 自检 2：在 FlashAttention-3 的 FP8 路径中，为什么 Hadamard 矩阵乘 (QJ)(KJ)^T 既不改变注意力结果，又能把 RMSE 降低 2.6×？ %}

**解析**：
1. **数学不变性**：Hadamard 变换矩阵满足正交性 $JJ^\top = I$，因此 $(QJ)(KJ)^\top = Q(JJ^\top)K^\top = QK^\top$，在实数域上与原始相似度矩阵完全一致。
2. **误差降低机理**：FP8（E4M3）尾数位仅 3 bit，动态范围极易被 0.1% 的大幅离群值撑大，导致同一量化块内正常值落入粗糙刻度甚至下溢归零。右乘随机符号 Hadamard 矩阵相当于把能量高度集中的离群脉冲正交旋转并均摊到全部 $d$ 个通道上（峰值幅值降低约 $\sqrt{d}$ 倍），使分布更接近均匀高斯分布，显著缩小量化步长，因此将含 0.1% 离群值数据的 RMSE 从 `2.4e-2` 压低至 `9.1e-3`。

{% enddetails %}

{% details 自检 3：为什么在 Hopper 上单纯使用 LPT 调度因果注意力可能损害性能，需要配合 L2 Swizzling？ %}

**解析**：
LPT（Longest-Processing-Time-First）把不同 Batch 或不同 Head 中最长的尾部行块集中排到最前面执行，消除了最后阶段个别 SM 独跑长块的尾部气泡（2 Batch × 3 SM 案例中 Makespan 从 9 降至 7）。但如果完全无视数据局部性、让相邻 SM 同时去读不同 Batch/Head 的 $K, V$ 张量，会打破多个 $Q$ 行块共享同一份 $K, V$ 块时的 L2 缓存复用，引发 L2 Cache 频繁换出（Spill）并放大 HBM 读取压力。因此必须通过 **L2 Swizzling** 在 L2 驻留窗口内对相邻头/块做局部聚类调度，同时兼顾 SM 负载均衡与 L2 命中率。

{% enddetails %}

{% details 自检 4：同样是长上下文单 Token 解码（seqlen_q = 1），为什么标准 MHA 是极度 Memory-Bound，而 DeepSeek MLA 却能直接达到 Compute-Bound（646 TFLOPs/s）？ %}

**解析**：
算术强度决定了算子落在屋顶线的哪一侧。在标准 MHA 单 Token 解码中，每个查询头各自读取独占的 $K_h, V_h \in \mathbb{R}^{d}$（共 $4d$ 字节），完成 $4d$ FLOPs，算术强度恒为 **`1 FLOP/Byte`**（远低于 H100 的 ~295 拐点），完全卡死在 HBM 带宽上。而在 DeepSeek MLA 的矩阵吸收解码形态下，**128 个查询头共享同一份压缩缓存**（$512 + 64 = 576$ 个 BF16 元素，即 `1152 Bytes/token`），一次加载可触发 $2 \times 128 \times (576 + 512) = 278{,}528$ FLOPs，算术强度飙升至 **`~242 FLOPs/Byte`**，放大了两个数量级，从而在 `seqlen_q = 1` 下就足以把 H100 Tensor Cores 推入计算受限的高吞吐区间！

{% enddetails %}

### 6.3 开源代码与下节阅读

- **官方开源实现**：
  - FlashAttention 1/2/3 官方仓库：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)
  - Blackwell FMHA 示范内核：[NVIDIA CUTLASS Example 77 (`77_blackwell_fmha`)](https://github.com/NVIDIA/cutlass/tree/main/examples/77_blackwell_fmha)
- **前置与延伸参考**：
  - Horace He, *Making Deep Learning Go Brrrr From First Principles*
  - Tay et al., *Long Range Arena: A Benchmark for Efficient Transformers*, ICLR 2020
- **下节必读（Reading for Next Lecture）**：
  - Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023 $\to$ 参见 [Lecture 20 · LLM 推理服务与 PagedAttention（vLLM / ORCA）](../lec20-pagedattention/)。

<div class="takeaway">
<div class="box-label">全章核心要点</div>

1. **IO 感知是精确注意力加速的根基**：标准注意力的主要成本在于反复在 HBM 读写 $O(N^2)$ 中间矩阵；FlashAttention 通过 SRAM 分块 + Online Softmax 重缩放 + $O(N)$ 统计量反向重计算，在 **零近似** 下将 HBM IO 降至 $\Theta(N^2 d^2 / M)$、显存降至 $O(N)$，取得 2–4× 加速与 10–20× 显存节省。
2. **异步流水与低精度保真是 Hopper 时代的关键**：H100 峰值算力暴涨使 SFU（`MUFU.EX2` 占 WGMMA 周期 50%）与 Prologue/Epilogue 成为新瓶颈；FlashAttention-3 综合 `WGMMA + TMA`、跨/内 Warpgroup 重叠、FP8 Hadamard 非相干处理（误差降 2.6×）、Persistent Kernels 与 LPT + L2 Swizzle，将 BF16 推至 `841 TFLOPS`、FP8 推至 `1.3 PFLOPS`。
3. **推理与前沿架构需要算子与模型结构深度协同**：长上下文解码依靠 Split-KV（Flash-Decoding）填满 SM 并依靠任意长度 GQA Packing 填满 `M = 64` 的 WGMMA Tile（降延迟 6–7×）；MLA 宽头（`576 / 512`）通过 WG1/WG2 非对称寄存器分工在 `seqlen_q = 1` 下跑出 `646 TFLOPS`；Blackwell 则以 `UMMA` + `FFMA2/FMNMX3` + 双 Q 块 `512+512 = 1024c` 乒乓流水延续软硬件协同主线。

</div>
