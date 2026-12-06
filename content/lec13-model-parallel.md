本讲为卡内基梅隆大学（CMU）11-868 Fall 2026 第十三讲，由 Lei Li 主讲，系统阐述大语言模型训练中的**模型并行**（Model Parallelism）核心技术。随着模型参数规模突破万亿级，单张 GPU 显存已远不足以容纳模型参数、梯度、优化器状态与前向激活值。本讲从大模型显存账本切入，依次深入剖析按层切分的**流水线并行**（Pipeline Parallelism，涵盖朴素流水线、GPipe 微批次调度、激活重计算与梯度检查点、PipeDream-Flush 1F1B、Megatron-LM 交错阶段调度以及 PyTorch 原生 `torch.distributed.pipelining` 实现）与按算子内部矩阵切分的**张量并行**（Tensor Parallelism，涵盖 Megatron-LM 对 FFN、Self-Attention 与 Embedding 层的列/行切分策略及通信消除机制），最后给出 3D 混合并行（TP + PP + DP）在多机多卡集群上的配置准则。

## 一、背景动机与并行训练策略概览（Slides 01–06）

### Slide 01 · 课程封面：模型并行训练

![Slide 01：Model Parallel Training 课程封面](/assets/slides/lec13-model-parallel/slide-01.jpg)

- **讲义标题**：Model Parallel Training（模型并行训练）
- **课程标识**：LLM SYSTEMS（大语言模型系统）
- **主讲人**：Lei Li
- **开课院系**：卡内基梅隆大学计算机科学学院语言技术研究所（Language Technologies Institute, School of Computer Science, Carnegie Mellon University）

### Slide 02 · 大语言模型的参数规模演进

![Slide 02：2017 至 2026 年代表性大语言模型参数规模对数演进图](/assets/slides/lec13-model-parallel/slide-02.jpg)

**大语言模型的规模演进**（Scale of LLMs）

本页对数坐标散点图展示了 2016 年至 2026 年间代表性语言模型参数规模（纵轴 `size(B)`，单位为十亿参数，跨度从低于 $1\text{B}$ 至 $10{,}000\text{B}$）的指数级增长趋势：

| 发布年份 | 代表模型 | 图中所示量级位置 |
| :--- | :--- | :--- |
| 2017 | **Transformer** | 约 $0.065\text{B}$（千万级参数起步） |
| 2018 | **GPT1** | 约 $0.117\text{B}$（亿级参数） |
| 2019 | **GPT2** | 约 $1.5\text{B}$（十亿级） |
| 2020 | **GPT3** | $175\text{B}$（千亿级） |
| 2021 | **Gopher** | $280\text{B}$ |
| 2022 | **PALM** | $540\text{B}$ |
| 2023 | **GPT4** | 约 $1.8\text{T}$（跨越万亿门槛） |
| 2024 | **LLaMA3.1**、**DeepSeek-v3** | 分别处于 $405\text{B}$ 与 $671\text{B}$ 区间 |
| 2025 | **Qwen3**、**Kimi K2** | 分别处于数百亿/两千亿级与 $1\text{T}$ 级别 |
| 2026 | **DeepSeek-V4-Pro**、**Kimi K3** | **DeepSeek-V4-Pro** 处于 $1.5\text{T}\text{–}2\text{T}$ 区间，**Kimi K3** 达到图中醒目标注的 **2.8T**（2.8 万亿参数） |

### Slide 03 · 训练大语言模型的显存需求分析

![Slide 03：以 16-bit 精度训练 Qwen 3.5 9B 模型的显存占用分解与 H100 容量对比](/assets/slides/lec13-model-parallel/slide-03.jpg)

**训练大语言模型的显存需求**（Memory Requirement for Training LLM）

- 训练一个 **Qwen 3.5 9B** 模型需要多少显存？（采用 16-bit 混合精度训练）
  - **模型参数**（model parameters）：18 GB（$9 \times 10^9 \times 2\text{ bytes}$）
  - **梯度**（gradients）：18 GB（与 16-bit 参数同尺寸）
  - **优化器状态**（optimizer states）：约 108 GB（混合精度 Adam/AdamW 通常维护 FP32 主权重副本以及一阶矩、二阶矩状态，合计约每参数 12 字节）
  - **激活值显存**（activation memory，覆盖全部网络层）：在 8k 上下文长度、`batch=1` 条件下约 6 GB
  - **总计**（total）：**150 GB**
- **H100 GPU 显存容量**：**80 GB**

即便是相对中等规模的 9B 参数模型，其完整训练态显存需求（150 GB）也已接近单卡 NVIDIA H100 显存上限（80 GB）的两倍，纯数据并行（每张卡完整复制一份模型状态）已无法容纳。

### Slide 04 · 可扩展分布式训练策略分类

![Slide 04：数据切分与模型切分两大类可扩展训练策略架构图](/assets/slides/lec13-model-parallel/slide-04.jpg)

**可扩展训练策略**（Strategies for Scalable Training）

- **核心动机**（Motivation）：大语言模型的参数规模呈指数级增长，已经不可能将单个大语言模型完整塞入单张 GPU 的显存中。

图中将分布式训练策略按切分维度划分为两大主分支与五种子范式：

| 主分类 | 具体并行范式 | 核心思想 |
| :--- | :--- | :--- |
| **数据切分**（Partition the data） | **数据并行**（Data parallel） | 各工作节点持有完整模型副本，切分训练样本并在反向传播时同步梯度（详见 [Lecture 12](../lec12-data-parallel/)） |
| **数据切分**（Partition the data） | **参数服务器**（Parameter server） | 将全局参数集中或分片托管于参数服务器，工作节点拉取权重并推送梯度更新 |
| **模型切分**（Partition the Model） | **流水线并行**（Pipeline parallel） | 按网络层深度切分模型，不同设备负责连续的若干层 |
| **模型切分**（Partition the Model） | **张量并行**（Tensor parallel） | 在算子内部切分权重矩阵与张量运算，多卡协同完成单层计算 |
| **模型切分**（Partition the Model） | **专家并行**（Expert Parallel） | 面向稀疏混合专家（MoE）架构，将不同专家子网络分布到不同设备（详见 [Lecture 14](../lec14-moe/)） |

### Slide 05 · 本讲议程

![Slide 05：本讲两大核心议题——流水线并行训练与张量并行训练](/assets/slides/lec13-model-parallel/slide-05.jpg)

**今日主题**（Today's Topic）

- **流水线并行训练**（Pipeline Parallel Training）
- **张量并行训练**（Tensor Parallel Training）

### Slide 06 · 模型并行训练的两种基本范式

![Slide 06：按层分布式计算与按张量分布式计算对比示意图](/assets/slides/lec13-model-parallel/slide-06.jpg)

**模型并行训练**（Model Parallel Training）

核心定义：将模型的计算过程（前向传播 / 反向传播 / 参数更新，forward / backward / update）切分并分布到多个工作设备（workers）上执行。

幻灯片左右并列展示了模型并行的两种基础形态：

1. **分布式按层计算**（Distributed layer-wise computation，左图）：
   - 将第 0 层至第 3 层依次放置于 `device 0` 至 `device 3`（`device 0, layer 0` 到 `device 3, layer 3`）。
   - 前向计算沿层自底向上传递：$F_0 \to F_1 \to F_2 \to F_3 \to \text{loss}$。
   - 反向梯度自顶向下回传：$\text{loss} \to B_3 \to B_2 \to B_1 \to B_0 \to \text{grad update}$。
   - 水平箭头 $F_i \to B_i$ 表示各设备需暂存对应层的前向激活值以供反向计算梯度。
2. **分布式张量计算**（Distributed tensor computation，右图）：
   - 单设备上的矩阵乘法输入 `inputs`（$X$）乘以权重 `weights`（$A$）得到输出 `outputs`（$Y$），即 $X \cdot A = Y$。
   - 该运算等价于将权重矩阵 $A$ 按列切分为 $[A_1, A_2, A_3]$ 分布到多张设备，并行计算局部乘积 $[Y_1, Y_2, Y_3] = [X A_1, X A_2, X A_3]$，再拼接得到完整输出 $Y$。

页底注释：更进阶的模型并行训练方法（如**专家并行**，expert parallelism）将在后续课程中介绍。

---

## 二、流水线并行原理、微批次与显存优化（Slides 07–19）

### Slide 07 · 朴素模型并行与按层流水线切分

![Slide 07：朴素按层模型并行的设备执行时间线与空闲缺陷示意](/assets/slides/lec13-model-parallel/slide-07.jpg)

**流水线并行**（Pipeline Parallelism）

- **朴素模型并行**（Naïve Model Parallel）：按网络层将模型分布到多张 GPU 上（图中左侧：`dev0, layer 0` 至 `dev3, layer 3` 依次串行执行前向 $F_0 \to F_3$、计算 `loss`、反向 $B_3 \to B_0$ 及 `grad update`）。
- 右侧时间轴（`time`）展示了 4 台设备（`dev0` 至 `dev3`）的真实执行轨迹：相邻层之间通过 `nccl send/recv` 点对点通信传递激活值与梯度。`dev0` 执行完 $F_0$ 后传给 `dev1` 执行 $F_1$，以此类推直到 `dev3` 完成 $F_3$ 和 $B_3$，再逆向传回至 `dev0` 完成 $B_0$，最后各设备并行执行 `update`。
- **有何缺点？**（Any disadvantage?）
  - **在任意给定时刻，除了一张 GPU 在工作之外，其余所有 GPU 均处于空闲状态！**（all but one GPU is idle at any given moment!）

### Slide 08 · 流水线并行的数据流与显存状态图示

![Slide 08：双 GPU 流水线并行的前向/反向数据流、激活缓存与 MPI Send 通信图示](/assets/slides/lec13-model-parallel/slide-08.jpg)

**流水线并行原理图示**（Pipeline Parallelism Illustration）

- 每台设备都需要独立执行本地所分配网络层的前向与反向计算（forward / backward）。
- **显存职责**（memory）：每台设备仅需存储其所负责网络层的参数（params）、梯度（grads）与前向激活值（activations）。

图示解析（2 卡 4 层示例）：

- **GPU 1** 负责第 1、2 层（参数 $W_1, W_2$）：接收 `Input` 后依次计算 `FWD1` 与 `FWD2`，并将各层中间结果写入本地 `Cache`；前向完成后通过 `MPI Send` 将第 2 层输出激活发送至 GPU 2。反向阶段接收来自 GPU 2 的上游梯度，结合本地 `Cache` 依次执行 `BWD2` 与 `BWD1`，产出 `W2.grad` 与 `W1.grad`。
- **GPU 2** 负责第 3、4 层（参数 $W_3, W_4$）：接收来自 GPU 1 的激活，执行 `FWD3` 与 `FWD4` 并写入各自 `Cache`，结合 `Target` 计算 `Loss`；随后反向执行 `BWD4` 与 `BWD3`，产出 `W4.grad` 与 `W3.grad`，再经 `MPI Send` 将梯度回传给 GPU 1。

参考来源：[https://siboehm.com/articles/22/pipeline-parallel-training](https://siboehm.com/articles/22/pipeline-parallel-training)

### Slide 09 · PyTorch 朴素按层模型并行示例：ModelParallelResNet50

![Slide 09：PyTorch 中通过显式 .to('cuda:0') 与 .to('cuda:1') 实现双卡 ResNet50 模型并行的代码](/assets/slides/lec13-model-parallel/slide-09.jpg)

本页以 PyTorch 官方教程中的双卡 `ModelParallelResNet50` 为例，演示如何将网络层手动放置到不同 GPU 上，并在前向传播中完成跨卡张量搬运：

```python
class ModelParallelResNet50(ResNet):
    def __init__(self, *args, **kwargs):
        super(ModelParallelResNet50, self).__init__(
            Bottleneck, [3, 4, 6, 3], num_classes=num_classes, *args, **kwargs)

        self.seq1 = nn.Sequential(
            self.conv1,
            self.bn1,
            self.relu,
            self.maxpool,

            self.layer1,
            self.layer2
        ).to('cuda:0')

        self.seq2 = nn.Sequential(
            self.layer3,
            self.layer4,
            self.avgpool,
        ).to('cuda:1')

        self.fc.to('cuda:1')

    def forward(self, x):
        x = self.seq2(self.seq1(x).to('cuda:1'))
        return self.fc(x.view(x.size(0), -1))
```

- **代码关键点与右侧紫色标注**：在 `forward` 中，`self.seq1(x)` 在 `cuda:0` 上计算完毕后，通过 `.to('cuda:1')` 将中间激活张量显式拷贝至 `cuda:1` 供 `self.seq2` 继续计算；在多进程分布式环境下，这一跨设备边界传输对应底层的 `nccl send/recv` 点对点通信操作。

### Slide 10 · 朴素流水线并行的三大局限性

![Slide 10：朴素流水线并行的 GPU 利用率低、计算通信无重叠与高显存需求三大缺陷](/assets/slides/lec13-model-parallel/slide-10.jpg)

**朴素流水线并行的局限性**（Limitations of Naïve Pipeline Parallel）

- **GPU 利用率极低**（Low GPU utilization）
  - 在任意时间点，只有一台设备处于计算状态，其余所有设备均处于空闲等待状态。
- **计算与通信没有交错重叠**（No interleaving of computation and communication）
  - 在将中间结果发送到下一台设备的通信期间，GPU 处于完全空闲状态。
- **高显存需求**（High memory demand）
  - 第一张 GPU（`1st GPU`）必须一直保存全部前向激活值，直到整个批次（whole batch）的前向与反向过程全部结束。

### Slide 11 · 改进流水线并行：GPipe 核心思想

![Slide 11：GPipe 通过将批次切分为更小微批次并流水线化执行的核心思想](/assets/slides/lec13-model-parallel/slide-11.jpg)

**改进流水线并行：GPipe**（Improving Pipeline Parallel: GPipe）

- **核心思想**（Key idea）：将输入的训练数据批次（data batches）切分为更小的**微批次**（micro-batches），并对这些微批次进行流水线化（pipelining）调度执行。
- **传统批次大小决定因素**：单个批次（batch）的尺寸通常受限于 GPU 显存容量以及单条数据样本执行前向/反向传播所需的显存
  - 常规做法是尽可能增大批次以填满 GPU 显存。
- **微批次优势**：单个微批次（micro-batch，原页拼写为 `mciro-batch`）可以远小于完整批次，从而让多个微批次在不同流水线阶段上并发流动。

参考文献：[1] Huang, Yanping, et al. "Gpipe: Efficient training of giant neural networks using pipeline parallelism." *Advances in neural information processing systems* 32 (2019).

### Slide 12 · 基于微批次的流水线并行调度

![Slide 12：GPipe 在 4 台设备与 4 个微批次上的前向/反向/更新流水线时间线及气泡区域](/assets/slides/lec13-model-parallel/slide-12.jpg)

**基于微批次的流水线并行**（Pipeline Parallel via Micro-batching）

- **GPipe 调度规则**：
  - 将输入的数据小批次（mini-batches）切分为若干更小的微批次（micro-batches）。
  - 每当一个微批次在当前阶段完成一次（较小的）前向计算后，立即将结果（层输出激活）发送给下一台设备。
  - **先完成所有微批次的前向计算，再启动微批次的反向计算**（Finishing all forward before starting backward for micro-batches）。

时间线图解（以 4 台设备 `dev0`–`dev3`、4 个微批次为例）：

- 每个方块 $F_{k, m}$ 表示设备 $k$ 执行第 $m$ 个微批次的前向传播，$B_{k, m}$ 表示设备 $k$ 执行第 $m$ 个微批次的反向传播。
- `dev0` 连续执行 $F_{0,0}, F_{0,1}, F_{0,2}, F_{0,3}$；每完成一个就立即下发给 `dev1`，使多卡在稳态时段并行工作。
- 在所有前向完成与反向回传到达之间的空闲区域构成**流水线气泡**（Bubble）；所有微批次反向完成后，全部设备在末尾同步执行一次梯度更新（`Update`），因此参数更新语义与同步小批次梯度下降完全等价。

核心符号定义：

- (i) 模型分区数（即设备数量）：$K$（the number of model partitions $K$, i.e. number of devices）
- (ii) 微批次数量：$M$（the number of micro-batches $M$）
- (iii) 模型总层数：$L$（the number of model layers: $L$）

参考文献：[1] Huang, Yanping, et al. "Gpipe: Efficient training of giant neural networks using pipeline parallelism." *Advances in neural information processing systems* 32 (2019).

### Slide 13 · 微批次流水线的气泡、通信与激活显存分析

![Slide 13：GPipe 气泡开销、边界通信开销与配合梯度检查点后的峰值激活显存复杂度公式](/assets/slides/lec13-model-parallel/slide-13.jpg)

**微批次流水线分析**（Microbatch Pipelining）

- **GPipe 反向机制**：将输入小批次切分为更小的微批次；在反向传播期间，先按需重计算前向（recomputes forward），一旦微批次梯度就绪即立刻向前一级设备发送。
- **气泡开销**（Bubble overhead）：

$$O\left(\frac{K - 1}{M + K - 1}\right)$$

  当 $M > 4 \times K$（微批次数量大于分区数的 4 倍）时，气泡开销通常可忽略不计（占比低于 20%）。

- **通信开销**（Communication overhead）：仅需在模型分区边界处传输相邻阶段之间的激活张量（前向）与梯度张量（反向）。
- **峰值激活显存**（Peak activation memory）：配合后文将介绍的**梯度检查点**（gradient checkpoint）技术，单次迭代的峰值激活显存从全量保存时的 $O(N \times L)$ 降至：

$$O(N \times L) \longrightarrow O\left(N + \frac{L}{K} \times \frac{N}{M}\right)$$

  其中 $N$ 为小批次（mini-batch）大小，$L$ 为总层数，$K$ 为分区设备数，$M$ 为微批次个数。前一项 $O(N)$ 对应跨微批次在分区边界缓存的输入激活，后一项 $O\left(\frac{L}{K} \times \frac{N}{M}\right)$ 对应反向重计算单个微批次时在分区内部展开的临时激活。

### Slide 14 · GPipe 吞吐扩展性能实测

![Slide 14：GPipe 在不同分区数 K 与微批次数量 M 下于 TPU 和无高速互联 GPU 上的归一化训练吞吐量实测表](/assets/slides/lec13-model-parallel/slide-14.jpg)

**GPipe 性能表现**（GPipe Performance）

本页展示了 GPipe 在 **TPU** 以及**无高速互联的 GPU**（GPUs without high-speed interconnect）集群上，针对不同分区数 $K$ 与不同微批次数量 $M$ 所测得的归一化训练吞吐量（Normalized training throughput，以 $K=2, M=1$ 或 $K=2$ 基线归一化为 1）：

**左表：TPU 集群归一化训练吞吐量**

| TPU 配置 | AmoebaNet ($K=2$) | AmoebaNet ($K=4$) | AmoebaNet ($K=8$) | Transformer ($K=2$) | Transformer ($K=4$) | Transformer ($K=8$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $M = 1$ | 1 | 1.13 | 1.38 | 1 | 1.07 | 1.3 |
| $M = 4$ | 1.07 | 1.26 | 1.72 | 1.7 | 3.2 | 4.8 |
| $M = 32$ | 1.21 | 1.84 | 3.48 | 1.8 | 3.4 | **6.3** |

**右表：无高速互联 GPU 集群归一化训练吞吐量**

| GPU 配置 | AmoebaNet ($K=2$) | AmoebaNet ($K=4$) | AmoebaNet ($K=8$) | Transformer ($K=2$) | Transformer ($K=4$) | Transformer ($K=8$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $M = 32$ | 1 | 1.7 | 2.7 | 1 | 1.8 | **3.3** |

数据趋势解读：当 $M=1$（退化为朴素模型并行）时，即使扩展到 8 卡（$K=8$），吞吐仅提升至 $1.3\times\text{–}1.38\times$；而增大微批次至 $M=32$（满足 $M \ge 4K$）后，Transformer 在 8 颗 TPU 上可获得 $6.3\times$ 相对加速，在无 NVLink 高速互联的 8 卡 GPU 上（从 2 卡扩展至 8 卡，卡数增至 4 倍）亦可获得 $3.3\times$ 的高线性度加速（因为流水线并行边界通信量相对较低）。

### Slide 15 · 降低流水线显存开销：梯度检查点与重计算

![Slide 15：标准反向传播与极致省显存反向传播的激活显存与计算复杂度对比](/assets/slides/lec13-model-parallel/slide-15.jpg)

**降低流水线并行显存开销：梯度检查点**（Reduce PP Memory Cost: Gradient Checkpointing）

**重物质化 / 重计算**（Re-materialization）：

- **前向传播阶段**（Forward pass）：每个加速器仅保存分区边界的输出激活值（丢弃分区内部的各层中间激活）。
- **反向传播阶段**（Backward pass）：第 $k$ 个加速器从已保存的输入边界出发，重新计算其所负责的复合前向函数 $F_k$，即时重建反向求导所需的中间激活。

幻灯片下方对比了两种极端反向传播策略的计算图与复杂度（设网络深度为 $n$）：

1. **标准反向传播**（Vanilla backprop，左图）：前向保存每一层的激活节点，反向直接复用。
   - **激活显存开销**（Memory for activations）：$O(n)$
   - **节点计算开销**（Node computation）：$O(n)$
2. **极度省显存反向传播**（Memory poor backprop，右图）：前向完全不保存中间层激活，仅保留输入；反向每求一层梯度就从头重算一次前向。
   - **激活显存开销**（Memory for activations）：$O(1)$
   - **节点计算开销**（Node computation）：$O(n^2)$

参考文献：
- [1] Chen, Tianqi, et al. "Training deep nets with sublinear memory cost." arXiv preprint arXiv:1604.06174 (2016).
- [2] [https://github.com/cybertronai/gradient-checkpointing](https://github.com/cybertronai/gradient-checkpointing)

### Slide 16 · $\sqrt{n}$ 间隔梯度检查点策略

![Slide 16：每隔 sqrt(n) 层设置梯度检查点的计算图与复杂度分析](/assets/slides/lec13-model-parallel/slide-16.jpg)

**梯度检查点**（Gradient Checkpointing）

**梯度检查点策略**（Gradient checkpoint）：

- 每隔 $\sqrt{n}$ 层缓存一次激活值（原页写作 `Cash the activations of every sqrt(n) layers`，即 Cache 的笔误）。
- 图中左侧双圆圈节点标注为 `checkpoint`，代表被持久化保存的检查点层；反向传播至某一段时，仅需从最近的检查点出发向后重算最多 $\sqrt{n}$ 层，而无需从网络起点重算。
- **激活显存开销**（Memory for activations）：原页文字标注为 $O(n)$（工程注：此处为原幻灯片笔误，漏写根号；每隔 $\sqrt{n}$ 层保存一个检查点，加上单段重算所需的 $\sqrt{n}$ 层临时激活，实际峰值激活显存为亚线性的 $O(\sqrt{n})$）。
- **节点计算开销**（Node computation）：$O(\sqrt{n} \times \sqrt{n}) = O(n)$（共 $\sqrt{n}$ 个分段，每段重算 $\sqrt{n}$ 层，总额外计算量仅为一次前向传播，保持线性复杂度）。

参考文献：
- [1] Chen, Tianqi, et al. "Training deep nets with sublinear memory cost." arXiv preprint arXiv:1604.06174 (2016).
- [2] [https://github.com/cybertronai/gradient-checkpointing](https://github.com/cybertronai/gradient-checkpointing)

### Slide 17 · GPipe 流水线并行的在途微批次显存瓶颈

![Slide 17：GPipe 在 4 台设备 8 个微批次下的全前向后全反向调度时序及在途激活积压问题](/assets/slides/lec13-model-parallel/slide-17.jpg)

**流水线并行的局限性**（Limitations of Pipeline Parallel）

本页时序图展示了 4 台设备（`Device 1`–`Device 4`）、每批次包含 8 个微批次（编号 `1`–`8`，以及下一轮批次 `9`–`16`）时的 GPipe（F-then-B）调度模式，其中蓝色块代表**前向传播**（Forward Pass，占 1 单位时间），绿色块代表**反向传播**（Backward Pass，占 2 单位时间），灰色块代表**设备空闲**（Devices idle），黑色粗竖线代表批次结束的同步刷新边界：

- 调度逻辑为先完成全部微批次的前向传播，再开始微批次的反向传播（finishing all forward before backward on micro-batches）。
- **在途微批次数量**（number of micro-batches in-flight，即已完成前向传播但尚未完成反向传播的微批次数量）：在此示例中多达 **8 个**（即等于全部微批次总数 $M$）。
- 设备必须同时在显存中存储所有这 8 个在途微批次的前向激活值，导致激活显存需求随微批次数量 $M$ 线性膨胀。

### Slide 18 · 使用 1F1B Flush 改进流水线并行：PipeDream-Flush

![Slide 18：PipeDream-Flush 1F1B 调度时序图，在途微批次上限由 8 降至 4](/assets/slides/lec13-model-parallel/slide-18.jpg)

**使用 1F1B Flush 改进流水线并行**（Improving Pipeline Parallel with 1F1B flush）

- **PipeDream-Flush 1F1B**（One Forward, One Backward 交替调度加批次末尾刷新）：**尽早启动反向传播**（start backward as soon as possible）。
  - 从时序图可见，预热阶段（Warmup）结束后，`Device 4` 在完成微批次 1 的前向后立刻执行微批次 1 的反向；随后各设备进入稳态 1F1B 交替阶段——每执行一次新微批次的蓝色前向块，便紧接着执行一个已就绪微批次的绿色反向块并立即释放其激活显存；批次末尾排空剩余反向任务后同步更新权重（黑色粗竖线）。
- **核心收益**（benefit）：显著降低用于存储前向激活值的显存开销（同时保持与 GPipe 完全相同的同步优化语义与相同的总气泡比例）。
- **在途微批次数量上限**（number of micro-batches in flight，已完成前向但尚未反向）：最多为 **4 个**（等于流水线阶段数 $p=4$，图中假设反向耗时为前向的 2 倍，即 $1\text{B} = 2\text{F}$），相比 GPipe 的 **8 个**减半，且不再随微批次总数 $M$ 增长！

参考文献：*PipeDream: generalized pipeline parallelism for DNN training*. Narayanan et al., SOSP 2019.

### Slide 19 · 模型层分块与交错阶段调度

![Slide 19：Megatron-LM 将 16 层切分为两个 Chunk 并在 4 卡上执行交错 1F1B 调度的映射表与时序图](/assets/slides/lec13-model-parallel/slide-19.jpg)

**通过模型层分块与阶段交错进一步改进流水线并行**（Further Improving Pipeline Parallel by Chunking Model Layers and Interleaving Stages）

为了进一步压缩流水线气泡比例，Megatron-LM 提出**交错 1F1B**（Interleaved 1F1B）调度：不再让每台设备连续持有一大段相邻层，而是将模型划分为多个更小的**模型块**（Chunks / 虚拟流水线阶段），循环交错地分配给各台设备。

**模型层与设备分配表**（共 16 层、4 台设备、每台设备负责 2 个模型块）：

| 设备 | 模型块 1 层号（Chunk 1 Layers） | 模型块 2 层号（Chunk 2 Layers） |
| :--- | :---: | :---: |
| **Device 1** | 1, 2 | 9, 10 |
| **Device 2** | 3, 4 | 11, 12 |
| **Device 3** | 5, 6 | 13, 14 |
| **Device 4** | 7, 8 | 15, 16 |

- **调度机制与图解**：每个模型块仅需完成更小粒度的计算，并经历 2 轮前向/反向阶段（Complete smaller computation for each chunk and 2 stages of F/B）。
  - 图中深蓝/深绿方块对应 **Chunk 1**（如红色箭头由 `Device 1` 的层 `1, 2` 与 `Device 4` 的层 `7, 8` 指向深蓝前向块），浅蓝/浅绿方块对应 **Chunk 2**（红色箭头由层 `9, 10` 与层 `15, 16` 指向浅蓝前向块）。
  - 单块前向耗时减半，使微批次更快流经全部设备并提前触发反向传播，从而将流水线气泡时间缩小为原来的 $1/v$（$v$ 为每台设备上的虚拟块数，本例 $v=2$），代价是跨设备点对点通信次数增加 $v$ 倍。

参考文献：*Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*. Narayanan et al., SC 2021.

---

## 三、流水线并行的工程实现与 PyTorch 原生支持（Slides 20–26）

### Slide 20 · 实现 GPipe 流水线调度主循环

![Slide 20：ShallowSpeed 中 minibatch_steps 函数实现 GPipe 两阶段微批次调度的 Python 代码](/assets/slides/lec13-model-parallel/slide-20.jpg)

**实现 GPipe 流水线并行**（Implementing GPipe Parallelism）

本页给出开源教学实现 `shallowspeed` 中 GPipe 调度器的顶层生成器函数，按「梯度清零 → 全部微批次前向 → 逆序全部微批次反向 → 优化器更新」四步产出指令序列：

```python
def minibatch_steps(self):
    yield [ZeroGrad()]

    # STAGE 1: First, we FWD all microbatches
    for microbatch_id in range(self.num_micro_batches):
        yield self.steps_FWD_microbatch(microbatch_id)

    # at this position, all microbatches are in flight and
    # memory demand is highest

    # STAGE 2: Then, we BWD all microbatches
    for microbatch_id in reversed(range(self.num_micro_batches)):
        yield from self.steps_BWD_microbatch(microbatch_id)

    # updating the weights is the last step of processing any batch
    yield [OptimizerStep()]
```

关键逻辑注释翻译：
- **STAGE 1**：首先对所有微批次依次执行前向传播（`FWD`）。
- **峰值显存点**：在 STAGE 1 与 STAGE 2 交界处，所有微批次均处于在途（in flight）状态，此时显存占用达到最高峰。
- **STAGE 2**：随后按逆序对所有微批次执行反向传播（`BWD`）。
- **权重更新**：处理完整个批次的最后一步是调用 `OptimizerStep()` 更新模型权重。

完整代码仓库：[https://github.com/siboehm/shallowspeed](https://github.com/siboehm/shallowspeed)

### Slide 21 · 微批次前向阶段指令生成（`steps_FWD_microbatch`）

![Slide 21：steps_FWD_microbatch 函数代码及 SendActivations 非阻塞通信标注](/assets/slides/lec13-model-parallel/slide-21.jpg)

本页展示单个微批次前向传播阶段的指令构造逻辑：

```python
def steps_FWD_microbatch(self, microbatch_id):
    cmds = []
    if self.is_first_stage:
        # first pipeline stage loads data from disk
        cmds.append(LoadMicroBatchInput(microbatch_id=microbatch_id))
    else:
        # all other stages receive activations from prev pipeline stage
        cmds.append(RecvActivations())

    cmds.append(Forward(microbatch_id=microbatch_id))

    if not self.is_last_stage:
        # all but the last pipeline stage send their output to next stage
        cmds.append(SendActivations())
    return cmds
```

- **执行流程**：
  1. 若当前设备是**第一级流水线阶段**（`is_first_stage`），则从磁盘/数据加载器读取微批次输入数据（`LoadMicroBatchInput`）；否则，从前一级阶段接收输入激活值（`RecvActivations`）。
  2. 执行本地前向计算（`Forward`）。
  3. 只要当前设备不是**最后一级流水线阶段**（`not self.is_last_stage`），就将输出激活值发送到下一级阶段（`SendActivations`）。
- **右侧红色高亮标注**：`non-blocking`（**非阻塞通信**）——`SendActivations()` 采用异步非阻塞发送，使当前设备无需等待下一级接收完毕即可立刻投入下一个微批次的前向计算，实现通信与计算重叠。

### Slide 22 · 微批次反向阶段指令生成与梯度同步（`steps_BWD_microbatch`）

![Slide 22：steps_BWD_microbatch 函数代码，包含梯度累加与最后一个反向微批次的 AllReduce 重叠](/assets/slides/lec13-model-parallel/slide-22.jpg)

本页展示单个微批次反向传播阶段的指令构造逻辑：

```python
def steps_BWD_microbatch(self, microbatch_id):
    cmds = []
    if self.is_last_stage:
        # last pipeline stage loads data from disk
        cmds.append(LoadMicroBatchTarget(microbatch_id=microbatch_id))
    else:
        # all other stages wait to receive grad from prev stage
        cmds.append(RecvOutputGrad())

    # the first microBatch is the lasted one that goes through backward pass
    if self.is_first_microbatch(microbatch_id):
        # interleaved backprop and AllReduce during last microBatch of BWD
        cmds.append(BackwardGradAllReduce(microbatch_id=microbatch_id))
    else:
        cmds.append(BackwardGradAcc(microbatch_id=microbatch_id))

    if not self.is_first_stage:
        # all but last pipeline stage send their input grad to prev stage
        cmds.append(SendInputGrad())
    yield cmds
```

- **执行流程与细节说明**：
  1. 若当前设备为**最后一级流水线阶段**（`is_last_stage`），加载微批次目标标签（`LoadMicroBatchTarget`）以计算损失并启动反向；其余阶段则等待接收下游阶段传回的输出梯度（`RecvOutputGrad`）。
  2. 由于反向阶段按逆序遍历微批次，编号最靠前的**第一个微批次**（`is_first_microbatch`）实际是**最后一个**进入反向传播的微批次：
     - 对于前面的微批次，仅执行本地梯度累加（`BackwardGradAcc`），避免频繁同步通信；
     - 对于最后一个反向微批次，在反向传播同时交错触发数据并行组内的梯度归约（`BackwardGradAllReduce`），实现反向计算与 AllReduce 通信重叠。
  3. 除**第一级阶段**外（`if not self.is_first_stage:`，原代码注释笔误写作 `all but last pipeline stage`，实际语义为「除第一级外的所有阶段」），各阶段均需调用 `SendInputGrad()` 将输入梯度回传至上一级阶段。

### Slide 23 · PyTorch 原生流水线并行模块 `torch.distributed.pipelining`

![Slide 23：PyTorch 原生 torch.distributed.pipelining 的两阶段抽象：PipelineStage 与 PipelineSchedule](/assets/slides/lec13-model-parallel/slide-23.jpg)

**PyTorch 中的流水线并行**（Pipeline Parallelism in PyTorch）

PyTorch 官方提供了原生模块 `torch.distributed.pipelining`，其整体使用流程包含两个阶段：

- **第一阶段：构建 `PipelineStage`**（build `PipelineStage`）
  - 支持**手动切分模型**（manually splitting the model）
  - 也支持**自动切分模型**（splitting model automatically）
- **第二阶段：使用 `PipelineSchedule` 驱动执行**（use `PipelineSchedule` for execution）

### Slide 24 · 支持流水线切分的 `Transformer` 模块设计

![Slide 24：使用 ModuleDict 存放层并在 forward 中兼容 None 子模块以方便流水线切分的 Transformer 代码](/assets/slides/lec13-model-parallel/slide-24.jpg)

本页展示了 PyTorch 官方文档推荐的流水线友好型 `Transformer` 模型写法：

```python
class Transformer(nn.Module):
    def __init__(self, model_args: ModelArgs):
        super().__init__()
        self.tok_embeddings = nn.Embedding(...)
        # Using a ModuleDict lets us delete layers without affecting names,
        # ensuring checkpoints will correctly save and load.
        self.layers = torch.nn.ModuleDict()
        for layer_id in range(model_args.n_layers):
            self.layers[str(layer_id)] = TransformerBlock(...)
        self.output = nn.Linear(...)

    def forward(self, tokens: torch.Tensor):
        # Handling layers being 'None' at runtime enables easy pipeline splitting
        h = self.tok_embeddings(tokens) if self.tok_embeddings else tokens
        for layer in self.layers.values():
            h = layer(h, self.freqs_cis)
        h = self.norm(h) if self.norm else h
        output = self.output(h).float() if self.output else h
        return output
```

关键工程设计要点：
- **使用 `nn.ModuleDict` 存储 Transformer 层**：删除非本阶段负责的层时，其余层的参数名称（`state_dict` 键名）保持不变，确保分布式检查点（checkpoints）能够正确保存与加载。
- **在 `forward` 中容忍子模块为 `None`**：当 `tok_embeddings`、`norm` 或 `output` 在当前流水线阶段被置为 `None` 时自动透传张量，使同一套模型定义可以无缝切分到任意流水线阶段。

官方文档链接：[https://pytorch.org/docs/main/distributed.pipelining.html](https://pytorch.org/docs/main/distributed.pipelining.html)

### Slide 25 · 基于 `meta` 设备构建手动切分的 `PipelineStage`

![Slide 25：在 torch.device("meta") 上下文构造完整模型、删除无关层并封装为 PipelineStage 的代码](/assets/slides/lec13-model-parallel/slide-25.jpg)

本页演示如何在不占用实际显存的 `meta` 设备上下文中实例化完整 `Transformer`，再按 `stage_index` 裁剪出当前阶段所需的子模型并构造 `PipelineStage`：

```python
from torch.distributed.pipelining import PipelineStage

with torch.device("meta"):
    assert num_stages == 2, "This is a simple 2-stage example"
    # we construct the entire model, then delete the parts we do not need for this stage
    # in practice, this can be done using a helper function that automatically divides up layers across stages.
    model = Transformer()
    if stage_index == 0:  # prepare the first stage model
        del model.layers["1"]
        model.norm = None
        model.output = None
    elif stage_index == 1:  # prepare the second stage model
        model.tok_embeddings = None
        del model.layers["0"]
    stage = PipelineStage(model, stage_index, num_stages, device)
```

代码要点解读：
- `with torch.device("meta"):` 创建零显存占用的元张量（meta tensor）模型骨架，避免单卡因先实例化全量权重而 OOM。
- `stage_index == 0` 保留词嵌入层与第 0 层，删除第 1 层及尾部归一化与输出头；`stage_index == 1` 置空词嵌入层并删除第 0 层，仅保留第 1 层与输出部分。
- 实际生产中可编写辅助函数根据层数与阶段数自动分配各阶段子层，最后统一交由 `PipelineStage(model, stage_index, num_stages, device)` 封装。

### Slide 26 · 使用 `ScheduleGPipe` 执行微批次流水线训练

![Slide 26：初始化 ScheduleGPipe 并在 rank 0 传入完整批次自动切分执行的代码](/assets/slides/lec13-model-parallel/slide-26.jpg)

本页展示如何将构建好的 `PipelineStage` 传入 `ScheduleGPipe` 调度器并执行单步流水线前向/训练：

```python
from torch.distributed.pipelining import ScheduleGPipe

# Create a schedule
schedule = ScheduleGPipe(stage, n_microbatches)

# Input data (whole batch)
x = torch.randn(batch_size, in_dim, device=device)

# Run the pipeline with input `x`
# `x` will be divided into microbatches automatically
if rank == 0:
    schedule.step(x)
else:
    output = schedule.step()
```

- `ScheduleGPipe(stage, n_microbatches)` 接管所有微批次切分、跨阶段点对点激活/梯度收发以及 GPipe 调度逻辑。
- 调用 `schedule.step(...)` 时，仅首阶段（`rank == 0`）传入完整输入批次 `x`（框架自动将其等分为 `n_microbatches` 个微批次），其余阶段直接无参调用 `schedule.step()`，末阶段返回最终输出 `output`。

---

## 四、张量并行原理与 Transformer 算子切分（Slides 27–33）

### Slide 27 · 章节过渡：张量并行训练

![Slide 27：议程推进至第二部分——张量并行训练（Tensor Parallel Training）](/assets/slides/lec13-model-parallel/slide-27.jpg)

**今日主题**（Today's Topic）

- 流水线并行训练（Pipeline Parallel Training，已完成）
- $\rightarrow$ **张量并行训练**（Tensor Parallel Training，本节进入重点讲授）

### Slide 28 · 张量并行基础——矩阵乘法的列切分与 AllGather

![Slide 28：单 GPU 矩阵乘法与双 GPU 按列切分矩阵 B 并经 AllGather 汇总输出的对比图](/assets/slides/lec13-model-parallel/slide-28.jpg)

**张量并行——切分矩阵计算**（Tensor Parallelism – splitting the matrix computation）

- **单 GPU 上的矩阵乘法**（Matrix multiplication on 1 GPU）：计算 $A \cdot B = C$（图示为 $2 \times 2$ 矩阵 $A$ 乘以 $2 \times 4$ 矩阵 $B$ 得到 $2 \times 4$ 矩阵 $C$）。
- **双 GPU 上的矩阵乘法**（Matrix multiplication on 2 GPUs）：
  - 输入矩阵 $A$ 在 `GPU1` 与 `GPU2` 上各存一份副本。
  - 将权重矩阵 $B$ **按列切分**为两个 $2 \times 2$ 子块：$B = [B_1, B_2]$，其中 $B_1$ 存放于 `GPU1`，$B_2$ 存放于 `GPU2`。
  - 两张 GPU 并行独立完成局部矩阵乘法：`GPU1` 计算 $C_1 = A B_1$，`GPU2` 计算 $C_2 = A B_2$。
  - 若后续算子需要完整的输出矩阵 $C$，则通过一次 **AllGather** 集合通信在两张 GPU 上拼接得到 $C = [C_1, C_2]$。

### Slide 29 · FFN 的行切分方案及其通信瓶颈

![Slide 29：Transformer FFN（MLP）模块若将输入 X 按列、权重 A 按行切分，则必须在 GeLU 之前执行 All-Reduce](/assets/slides/lec13-model-parallel/slide-29.jpg)

**面向 FFN（大矩阵乘法）的张量并行**（Tensor Parallelism for FFN (big mat mul)）

左侧为标准 Transformer 层结构图，红框标出 **MLP（FFN）子模块**（包含 `MLP H->4H`、非线性激活 `GeLU`、`MLP 4H->H` 与 `Dropout`），红色箭头指向右侧的 Megatron-LM 并行计算拓扑图（上层标示 $Y = \text{GeLU}(XA)$ 与 $Z = \text{Dropout}(YB)$）。

本页首先分析一种看似直观但**效率不佳**的切分思路——**同时切分输入 $X$ 与权重 $A$**（Splitting $X$ and $A$）：

- 设前向公式为 $Y = \text{GeLU}(XA)$。
- 若将输入 $X$ 按列切分、权重 $A$ 按行切分：

$$X = \begin{bmatrix} X_1 & X_2 \end{bmatrix}, \quad A = \begin{bmatrix} A_1 \\ A_2 \end{bmatrix}$$

- 则两张 GPU 分别得到局部乘积 $X_1 A_1$ 与 $X_2 A_2$，而目标输出为：

$$Y = \text{GeLU}(X_1 A_1 + X_2 A_2)$$

- 由于 **GeLU 是非线性激活函数**，不满足加法分配律：

$$\text{GeLU}(X_1 A_1 + X_2 A_2) \neq \text{GeLU}(X_1 A_1) + \text{GeLU}(X_2 A_2)$$

- **结论**：在此切分方式下，**必须在执行 GeLU 之前进行一次 All-Reduce 集合通信来求和得到完整的 $XA$！**（All-reduce (to compute $XA$) is needed!）这会在 FFN 内部引入额外的同步通信开销。

### Slide 30 · FFN 的列切分接行切分方案：消除中间 All-Reduce

![Slide 30：Megatron-LM FFN 并行方案——第一层权重 A 按列切分、第二层权重 B 按行切分，消除中间 All-Reduce](/assets/slides/lec13-model-parallel/slide-30.jpg)

**面向 FFN 的张量并行（最优配对切分）**（Tensor Parallelism for FFN）

为了彻底消除第一层线性变换与 GeLU 之间的通信同步，Megatron-LM 采用「**先列切分、后行切分**」的配对设计：

- **第一层权重 $A$ 按列切分**（Splitting weight $A$）：

$$A = [A_1, A_2]$$

  输入 $X$ 经前向恒等算子 $f$ 复制到 `GPU1` 与 `GPU2` 上，两卡分别独立计算 $X \cdot A_1$ 与 $X \cdot A_2$，并各自直接施加逐元素激活函数 GeLU：

$$[Y_1, Y_2] = [\text{GeLU}(X \cdot A_1),\ \text{GeLU}(X \cdot A_2)]$$

  **关键优势：计算 $Y$ 时不需要执行 All-Reduce！**（All-reduce is **not** needed (for $Y$)!）

- **第二层权重 $B$ 按行切分**（weight $B$）：

$$B = \begin{bmatrix} B_1 \\ B_2 \end{bmatrix}$$

  两张 GPU 将各自的局部激活 $Y_1, Y_2$ 直接与本地权重分片 $B_1, B_2$ 相乘，得到局部结果 $Z_1 = Y_1 B_1$（`GPU1`）和 $Z_2 = Y_2 B_2$（`GPU2`）。

- **汇总输出**：通过算子 $g$ 执行**唯一一次 All-Reduce 求和**，得到完整的输出：

$$Z = Y_1 \cdot B_1 + Y_2 \cdot B_2$$

  随后执行 `Dropout`。

- **图示中的共轭算子 $f$ 与 $g$**：在 Megatron-LM 中，$f$ 与 $g$ 互为前/反向共轭——前向传播时 $f$ 为恒等映射（无操作）、$g$ 为 All-Reduce；反向传播时 $g$ 为恒等映射、$f$ 为 All-Reduce。因此整个两层 FFN 在前向与反向各只需 **1 次** All-Reduce。

### Slide 31 · 自注意力层的按头列切分方案

![Slide 31：Megatron-LM 自注意力层按多头维度列切分 Q/K/V 权重并按行切分输出投影矩阵 B 的拓扑图](/assets/slides/lec13-model-parallel/slide-31.jpg)

**面向自注意力层的张量并行**（Tensor Parallelism for Self-Attention）

左侧 Transformer 结构图红框高亮了 **Attention 子模块**（`Self Attention & Attention Dropout` 与 `Dropout`），右侧展示了多头自注意力（Multi-Head Self-Attention）天然适配张量并行的切分方式：

- **按列（按注意力头）切分 $Q, K, V$ 权重**（Split weights over columns (heads)）：

$$\text{split attention heads} \longrightarrow \begin{cases} Q = [Q_1, Q_2] \\ K = [K_1, K_2] \\ V = [V_1, V_2] \end{cases}$$

  `GPU1` 负责前半部分注意力头（计算 $Q_1, K_1, V_1$ 及其缩放点积、`Softmax`、`Dropout` 与加权求和得到 $Y_1$），`GPU2` 独立负责后半部分注意力头（得到 $Y_2$）。
- **中间无需 All-Reduce！**（All-reduce is not needed!）因为不同注意力头之间在计算注意力分数和上下文向量时完全独立。
- **输出线性投影矩阵 $B$ 按行切分**：$B = \begin{bmatrix} B_1 \\ B_2 \end{bmatrix}$，`GPU1` 计算 $Z_1 = Y_1 B_1$，`GPU2` 计算 $Z_2 = Y_2 B_2$，最后在算子 $g$ 处执行**唯一一次 All-Reduce** 并经过 `Dropout` 输出完整张量 $Z$。
- 由此，单个完整的 Transformer 层（包含 1 个 Self-Attention 子块与 1 个 FFN 子块）在前向传播中总共仅需 **2 次 All-Reduce**，在反向传播中也仅需 **2 次 All-Reduce**。

### Slide 32 · 输入与输出词嵌入层的张量并行切分

![Slide 32：Transformer 输入词嵌入层与输出词嵌入（LM Head）的张量并行切分及交叉熵融合优化](/assets/slides/lec13-model-parallel/slide-32.jpg)

**张量并行——词嵌入层**（Tensor Parallelism - Embeddings）

左侧展示了 Transformer 编解码器架构与词嵌入位置（红字标示 `Input tokens: [34792, 121, 32, 76, ...]`、`Output tokens: [321, 11, 99, 21, ...]` 以及红色箭头指向输入词嵌入、输出词嵌入与顶部线性输出层 `Linear`）。由于大词表嵌入矩阵参数量庞大（$V \times H$），同样需要做张量并行切分：

- **输入词嵌入**（Input embedding）
  - **按列切分**（Split over columns，注：此处按词表维度切分嵌入表 $E = [E_1, E_2]$，原页标注为 `column-wise`）：
    $$E = [E_1, E_2] \quad (\text{column-wise})$$
  - 每张 GPU 仅查找落入本卡词表区间内的 token 嵌入（其余位置置零），因此**需要执行一次 All-Reduce**（all-reduce is required）以汇总出完整的 token 嵌入向量。
- **输出词嵌入**（Output embedding，即语言模型输出投影层 `Linear`，常与输入词嵌入共享权重）
  - **按列切分**（Split over columns），各卡并行执行矩阵乘法：
    $$\text{GEMM } [Y_1, Y_2] = [X E_1,\ X E_2]$$
  - **将输出层与交叉熵损失函数融合**（Fuse outputs with cross-entropy loss）：直接对分片后的 logits 在各卡本地协同计算词汇并行交叉熵（Vocab-Parallel Cross-Entropy），避免把庞大的 $[b, s, V]$ 完整 logits 张量跨卡收集，从而实现**通信量的巨幅削减**（huge reduction in communication）。
  - 若不与交叉熵融合而直接收集完整词表 logits，则**需要执行 All-Gather**（all-gather is needed）。

### Slide 33 · 归一化、Dropout 与残差连接的复制策略

![Slide 33：Transformer 中 LayerNorm、Dropout 与残差连接在各张量并行 GPU 上复制存储与独立优化的说明](/assets/slides/lec13-model-parallel/slide-33.jpg)

**张量并行其余组件的处理**（Tensor Parallelism）

除大型矩阵乘法（FFN、Attention）和词嵌入层之外，Transformer 内部其余轻量级算子的处理策略如下：

- **层归一化、Dropout 与残差连接**（Layer normalization, dropout, residual connections）：
  - **在所有张量并行 GPU 上完整复制**（Duplicate across GPUs）。因为这些操作参数量极小（相对矩阵权重可忽略）且计算轻量，复制执行可避免额外的跨卡同步开销。
- **参数优化归属**：
  - **每个模型并行工作进程各自独立优化其所持有的一份参数子集**（Each model parallel worker optimizes its own set of parameters），从而天然分摊了模型权重、梯度与优化器状态的显存占用。

---

## 五、多维混合并行、课程总结与下节预习（Slides 34–39）

### Slide 34 · 流水线并行与张量并行的组合架构

![Slide 34：两层 Transformer 分别划分为 2 个流水线分区、每个流水线分区内部再划分为 2 个张量并行分区的 2D 模型并行拓扑图](/assets/slides/lec13-model-parallel/slide-34.jpg)

**流水线并行与张量模型并行的组合**（Combination of Pipeline and Tensor Model Parallelism）

图示展示了一个 2D 模型并行配置（`#PP = 2`、`#TP = 2`，共使用 4 张 GPU）：

- **外层按流水线并行切分**（绿色实线框）：
  - `Pipeline MP partition #1` 承载 `Transformer layer #1`；
  - `Pipeline MP partition #2` 承载 `Transformer layer #2`；
  - 两分区之间通过绿色箭头所示的点对点通信传递层间激活值与梯度。
- **内层按张量并行切分**（蓝色点划线框）：
  - 每个流水线分区内部又沿水平方向切分为 `Tensor MP partition #1` 与 `Tensor MP partition #2`，在同一层的 Self-Attention 与 FFN 内部并行执行矩阵运算与 All-Reduce。
- **核心原则**：流水线并行度（`#PP`）与张量并行度（`#TP`）的最优取值取决于**具体的模型架构**以及 **GPU 服务器的硬件互联配置**（`#PP` and `#TP` depend on model architecture and GPU server config）。

### Slide 35 · 混合模型并行核心结论 #1：机内张量并行、跨机流水线并行

![Slide 35：Megatron-LM 在 64 张 A100 GPU 上训练 162.2B GPT 模型时不同 (PP, TP) 组合的每卡吞吐量实测折线图](/assets/slides/lec13-model-parallel/slide-35.jpg)

**流水线并行与张量模型并行的组合（核心结论 #1）**（Combination of Pipeline and Tensor Model Parallelism）

- **核心结论 #1**（Takeaway #1）：在综合考虑不同形式的模型并行时，当使用配备 $g$ 张 GPU 的服务器节点（$g$-GPU servers）时，**张量模型并行的并行度一般应最高扩展至单机卡数 $g$**，之后再使用**流水线模型并行**跨多台服务器扩展至更大规模的模型 $\rightarrow$ **张量并行（TP）专用于单节点机内并行计算**（TP for in-node parallel computing）。

**实验图表解读（Figure 13）**：

- **原图标题**：Figure 13: Throughput per GPU of various parallel configurations that combine pipeline and tensor model parallelism using a GPT model with 162.2 billion parameters and 64 A100 GPUs.（在 64 张 A100 GPU 上训练 1622 亿参数 GPT 模型时，不同流水线并行与张量并行组合配置下的单卡吞吐量。）
- **坐标与曲线**：横轴为 `(Pipeline-parallel size, Tensor-parallel size)` 组合（总模型并行度固定为 64），依次测试 `(2, 32)`、`(4, 16)`、`(8, 8)`、`(16, 4)`、`(32, 2)`；纵轴为每张 GPU 实测算力吞吐（`Achieved teraFLOP/s per GPU`，范围 0–200）；两条曲线分别对应 `Batch size = 32`（蓝色圆点）与 `Batch size = 128`（橙色菱形）。
- **关键观测**：
  - 在 8 卡 DGX A100 服务器集群（$g=8$）上，**`(PP=8, TP=8)` 取得全场最高单卡吞吐**（`Batch size = 128` 时超过 160 TFLOP/s，`Batch size = 32` 时约 140 TFLOP/s）。
  - 当 `TP > 8`（如 `(4, 16)`、`(2, 32)`）时，张量并行的高频 All-Reduce 被迫跨越节点间相对较慢的网络（InfiniBand），通信瓶颈导致吞吐明显下滑。
  - 当 `TP < 8`（如 `(16, 4)`、`(32, 2)`）时，流水线深度增大导致气泡占比上升（在较小批次 `Batch size = 32` 下尤为显著），同时单个矩阵块变大或微批次切分空间受限，吞吐同样下降。

### Slide 36 · 模型并行与数据并行组合核心结论 #2：显存适配与数据并行扩展

![Slide 36：Megatron-LM 不同 GPU 总数 n、微批比 b' 与数据并行度 d 下的流水线气泡占比变化曲线图](/assets/slides/lec13-model-parallel/slide-36.jpg)

**模型并行 + 数据并行**（Model Parallel + Data Parallel）

- **核心结论 #2**（Takeaway #2）：当同时使用数据并行（DP）与模型并行（TP + PP）时，应选取总模型并行规模 $M = t \cdot p$（其中 $t$ 为张量并行度，$p$ 为流水线并行度），**恰好使模型的参数与中间元数据能够装入 GPU 显存**；在此基础上，**利用数据并行（DP）将训练进一步扩展至更多 GPU**。

**实验图表解读（Figure 6）**：

- **原图标题**：Figure 6: Fraction of time spent idling due to pipeline flush (pipeline bubble size) versus data-parallel size ($d$), for different numbers of GPUs ($n$) and ratio of batch size to microbatch size ($b' = B/b$).（不同 GPU 总数 $n$ 以及总批次与微批次之比 $b' = B/b$ 下，由流水线刷新导致的空闲时间占比即流水线气泡大小随数据并行度 $d$ 的变化曲线。）
- **坐标与四条曲线**：横轴为数据并行度 $d$（$1, 2, 4, 8, 16, 32, 64$），纵轴为流水线气泡占比（`Pipeline bubble size`，范围 0.00–1.00），包含四组配置：
  - `n=32, b'=32`（蓝色圆点）
  - `n=32, b'=128`（橙色菱形）
  - `n=128, b'=128`（绿色三角）
  - `n=128, b'=512`（红色方块）
- **关键观测**：在总 GPU 数 $n$ 与 $b'$ 固定时，增大数据并行度 $d$ 会相应减小流水线深度 $p$，从而降低流水线刷新带来的空闲气泡占比（当 $d=32, n=32$ 时流水线退化为单阶段，气泡降至 0）；同时提高 $b' = B/b$（增大全局批次或减小微批次）可将气泡占比压低至 0.25 以下。因此在满足显存约束的前提下，应控制 $M = t \cdot p$ 尽量紧凑，优先通过增大数据并行度 $d$ 扩展集群规模。

### Slide 37 · 模型并行训练核心要点总结

![Slide 37：模型并行训练两大技术路线——流水线并行与张量并行的核心要点总结页](/assets/slides/lec13-model-parallel/slide-37.jpg)

**模型并行训练总结**（Summary of Model Parallel Training）

- **流水线并行**（Pipeline Parallelism）
  - 按网络层切分模型（水平切分，split by layers / horizontal split）
  - 核心挑战在于消除流水线气泡（设备空闲，eliminate the bubbles / idle）
  - 采用前向/反向交错调度（1F1B，interleaving forward/backward）以削减在途微批次激活显存
  - 进一步采用模型层分块与交错阶段调度（chunking layers and interleaving stages）以成倍压缩气泡比例
- **张量并行**（Tensor Parallelism）
  - 将单层内部的矩阵乘法运算切分到多张 GPU 上并行执行（split the matrix computation over multiple GPUs）
  - 因集合通信频繁，通常限制在单个服务器节点内部（利用 NVLink/NVSwitch 等高带宽互联，usually within a single node）使用

### Slide 38 · 课堂测验

![Slide 38：课堂测验（Quiz）过场页](/assets/slides/lec13-model-parallel/slide-38.jpg)

**课堂测验**（Quiz）

本页为课堂随堂测验环节提示页，用于即时检验本讲关于流水线并行气泡/显存计算与张量并行通信分析的掌握程度。

### Slide 39 · 下讲推荐阅读：混合专家模型系统

![Slide 39：下一讲混合专家模型（MoE）三篇核心推荐阅读文献列表](/assets/slides/lec13-model-parallel/slide-39.jpg)

**下讲推荐阅读**（Reading for Next Lecture）

以下三篇论文为下一讲 [Lecture 14：混合专家模型系统（Systems for MoE）](../lec14-moe/) 的核心预习文献：

- **GShard**：Lepikhin et al. *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding*. ICLR 2021.
- **Switch Transformers**：Fedus et al. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. JMLR 2022.
- **DeepSeekMoE**：Dai et al. *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*. ACL 2024.
