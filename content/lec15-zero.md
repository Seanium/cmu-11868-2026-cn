## 一、分布式训练显存瓶颈分析

### Slide 01 · 分布式训练中的显存优化（课程封面）

![Slide 01：分布式训练中的显存优化课程封面](/assets/slides/lec15-zero/slide-01.jpg)

- **课程主题**：Memory Optimization in Distributed Training（分布式训练中的显存优化）
- **主讲人**：Lei Li（李磊）
- **开课院系**：卡内基梅隆大学计算机科学学院语言技术研究所（Language Technologies Institute, School of Computer Science, Carnegie Mellon University）
- **课程系列**：LLM Systems（大语言模型系统）

---

### Slide 02 · 课程大纲

![Slide 02：本讲内容大纲](/assets/slides/lec15-zero/slide-02.jpg)

**大纲**（Outline）：

- **大语言模型训练的显存消耗**（Memory Consumption for LLM training）
- **数据并行训练中的显存切分与缩减**（Partitioning and reducing the memory for data parallel training）
  - 切分优化器状态（Partition optimizer states）
  - 切分梯度（Partition gradients）
  - 切分模型参数（Partition parameters）
- **其他显存优化技术**（Other memory optimizations）

---

### Slide 03 · 分布式数据并行训练（DDP）

![Slide 03：分布式数据并行训练四步流程图](/assets/slides/lec15-zero/slide-03.jpg)

**分布式数据并行训练**（Distributed Data Parallel Training）。图示展示 4 个工作节点（worker）协同完成单步数据并行训练的完整流程，每个节点均持有一份完整模型副本：

1. **数据切分**（partition）：将全局训练数据集（Data）按批次切分，分发给各个工作节点，每个 worker 仅读取属于自己的本地数据分片。
2. **本地梯度计算**（local grad）：各 worker 基于本地数据分片独立执行前向与反向传播，计算各自的本地梯度。
3. **全局梯度归约**（AllReduce, compute average grad）：所有 worker 通过跨卡集合通信算子 `AllReduce` 交换并求平均，得到一致的全局平均梯度。
4. **参数更新**（param update）：每个 worker 使用相同的全局平均梯度独立更新各自的模型副本，保持各卡参数同步。

---

### Slide 04 · 模型并行训练

![Slide 04：流水线并行与张量并行架构示意图](/assets/slides/lec15-zero/slide-04.jpg)

**模型并行训练**（Model Parallel Training）：将单个模型的显存占用与计算负载分布到多个工作节点上（Model Parallel: memory usage and computation of a model is distributed across multiple workers）。图中并列对比两种主流范式：

- **流水线并行**（Pipeline Parallelism，左图）：按网络层深度切分模型。`GPU 1` 持有前两层权重 $W_1, W_2$，依次执行 `FWD1`、`FWD2` 并缓存中间激活（Cache），再经由 `MPI Send` 将激活发送至 `GPU 2`；`GPU 2` 持有后两层权重 $W_3, W_4$，执行 `FWD3`、`FWD4` 并结合 `Target` 计算 `Loss`，随后反向执行 `BWD4`、`BWD3` 得到 $W_4.\text{grad}, W_3.\text{grad}$，再经由 `MPI Send` 将激活梯度回传给 `GPU 1` 执行 `BWD2`、`BWD1`，得到 $W_2.\text{grad}, W_1.\text{grad}$。
- **张量并行**（Tensor Parallelism，右图）：按单层内部权重矩阵的维度进行算子内切分（以 Megatron-LM 的 MLP 块为例）：
  - 第一线性层与 GeLU 激活执行**列切分**：将权重矩阵按列拆分为 $A = [A_1, A_2]$，输入 $X$ 经恒等映射算子 $f$ 复制到两张卡上，分别并行计算 $Y_1 = \text{GeLU}(XA_1)$ 与 $Y_2 = \text{GeLU}(XA_2)$，对应 $Y = \text{GeLU}(XA)$。
  - 第二线性层执行**行切分**：将权重矩阵按行拆分为 $B = \begin{bmatrix} B_1 \\ B_2 \end{bmatrix}$，两张卡分别计算局部乘积 $Z_1 = Y_1 B_1$ 与 $Z_2 = Y_2 B_2$，再通过归约算子 $g$（前向 `AllReduce`、反向恒等）汇总后经过 Dropout 输出最终结果 $Z = \text{Dropout}(YB)$。

---

### Slide 05 · 数据并行与模型并行的对比

![Slide 05：模型并行与数据并行的优缺点对比表](/assets/slides/lec15-zero/slide-05.jpg)

**对比数据并行与模型并行**（Comparing Data and Model Parallelism）：

| 并行方式 | 优势（Pros） | 劣势（Cons） |
| :--- | :--- | :--- |
| **模型并行**（Model Parallelism） | 显存效率高（Good memory efficiency） | 计算/通信效率低：例如使用 Megatron 训练 40B 模型时仅达到硬件峰值性能的 5%（Poor compute/communication efficiency: 5% of peak perf in training 40B model with Megatron） |
| **数据并行**（Data Parallelism） | 计算/通信效率高（Good compute/communication efficiency） | 显存效率低：每台设备都必须保存一份完整的模型副本（Poor memory efficiency: Every device has one copy of model） |

---

### Slide 06 · 混合精度 DDP 中的显存消耗与 Adam 优化器

![Slide 06：混合精度 DDP 显存构成与 Adam 优化器更新公式](/assets/slides/lec15-zero/slide-06.jpg)

**混合精度 DDP 中的显存消耗**（Memory Consumption in DDP, Mixed Precision）。对于参数量为 $N$ 的模型，每张 GPU 需要存储的显存总量为 $20N + \text{act}$ 字节，具体拆解如下：

- **模型参数**（Model parameters）：$N \times 2\text{ bytes}$（FP16 格式）。
- **各层前向激活值**（Forward activation for each layer）：$b \times \text{len} \times n_{\text{layer}} \times d \times 2\text{ bytes}$（其中 $b$ 为批大小，$\text{len}$ 为序列长度，$n_{\text{layer}}$ 为层数，$d$ 为隐藏维度，FP16 占 2 字节）。
- **反向传播梯度**（Backward gradients）：$N \times 2\text{ bytes}$（FP16 格式）。
- **优化器状态**（Optimizer state，以 Adam 为例）：$N \times 4 \times 4 = 16N\text{ bytes}$（4 份 FP32 状态，每份每参数占 4 字节）：
  - 包含 FP32 主副本参数（parameters）、FP32 梯度（gradients）、一阶动量（momentum）和二阶方差（variance）。

页面右侧给出 **Adam 优化器**（Adam Optimizer）的迭代更新公式（按原幻灯片忠实呈现）：

$$m_{t+1} = \beta_1 m_t - (1 - \beta_1)\nabla \ell(x_t)$$

$$v_{t+1} = \beta_2 v_t + (1 - \beta_2)\left(\nabla \ell(x_t)\right)^2$$

$$\hat{m}_{t+1} = \frac{m_{t+1}}{1 - \beta_1^{t+1}}, \qquad \hat{v}_{t+1} = \frac{v_{t+1}}{1 - \beta_2^{t+1}}$$

$$x_{t+1} = x_t - \frac{\eta}{\sqrt{\hat{v}_{t+1}} + \epsilon}\hat{m}_{t+1}$$

（注：标准 Adam 算法中一阶矩递推项通常写作 $m_{t+1} = \beta_1 m_t + (1 - \beta_1)\nabla \ell(x_t)$，此处公式符号严格保留课程原片写法。）

---

### Slide 07 · DDP 显存消耗示例：双卡 16 层 Transformer

![Slide 07：双卡 16 层 Transformer 数据并行示例设置](/assets/slides/lec15-zero/slide-07.jpg)

**DDP 显存消耗**（DDP Memory Consumption）。

- **示例设定**：在两张 GPU（$\text{GPU}_0$ 与 $\text{GPU}_1$）上切分两份数据分片（$\text{Data}_0$ 与 $\text{Data}_1$）。
- **模型规模**：16 层 Transformer 模型（16 layer Transformer Model）。
- **图示说明**：左侧 $\text{GPU}_0$ 接收粉色数据块 $\text{Data}_0$ 并送入 16 个连续排列的 Transformer 层；右侧 $\text{GPU}_1$ 接收紫色数据块 $\text{Data}_1$ 并送入一份完全相同的 16 层 Transformer 副本。

---

### Slide 08 · DDP 显存格子模型：逐层显存分布

![Slide 08：DDP 显存网格图及第 1 层显存高亮](/assets/slides/lec15-zero/slide-08.jpg)

**DDP 显存消耗**（DDP Memory Consumption）。

- **每个网格单元代表对应 Transformer 层所占用的 GPU 显存**（Each cell represents GPU memory used by the corresponding transformer layer）。
- **图示说明**：在 $\text{GPU}_0$ 与 $\text{GPU}_1$ 的 16 个 Transformer 层下方，各绘制一个红框显存矩阵（共 10 行 $\times$ 16 层列组，代表每参数 20 字节的静态模型状态）。本页将第 1 个 Transformer 层（蓝色高亮）及其正下方的完整一列显存单元高亮显示：顶部 1 行蓝色单元、次行 1 行橙色单元，以及底部 8 行绿色单元，两张卡上的显存布局完全镜像冗余。

---

### Slide 09 · DDP 显存拆解：FP16 参数

![Slide 09：DDP 显存网格高亮第 1 行 FP16 参数](/assets/slides/lec15-zero/slide-09.jpg)

**DDP 显存消耗**（DDP Memory Consumption）。

- 每个网格单元代表对应 Transformer 层所占用的 GPU 显存。
- 静态显存由 **FP16 参数**（FP16 parameters）、**FP16 梯度**（FP16 Gradients）和 **FP32 优化器状态**（FP32 Optimizer States，含梯度、方差、动量、参数）构成。
- **本页高亮部分**：网格最上方第 1 行蓝色区域（`FP16 Param`），每参数占 2 字节，全部 16 层在 $\text{GPU}_0$ 与 $\text{GPU}_1$ 上完整复制存储。

---

### Slide 10 · DDP 显存拆解：FP16 梯度

![Slide 10：DDP 显存网格高亮第 2 行 FP16 梯度](/assets/slides/lec15-zero/slide-10.jpg)

**DDP 显存消耗**（DDP Memory Consumption）。

- 每个网格单元代表对应 Transformer 层所占用的 GPU 显存。
- 静态显存由 FP16 参数、FP16 梯度与 FP32 优化器状态（梯度、方差、动量、参数）构成。
- **本页高亮部分**：紧邻 FP16 参数下方的第 2 行黄色/橙色区域（`FP16 Gradient`），每参数占 2 字节，同样在 $\text{GPU}_0$ 与 $\text{GPU}_1$ 上保存完整 16 层副本。

---

### Slide 11 · DDP 显存拆解：FP32 优化器状态

![Slide 11：DDP 显存网格高亮底部 8 行 FP32 优化器状态](/assets/slides/lec15-zero/slide-11.jpg)

**DDP 显存消耗**（DDP Memory Consumption）。

- 每个网格单元代表对应 Transformer 层所占用的 GPU 显存。
- 静态显存由 FP16 参数、FP16 梯度与 FP32 优化器状态（梯度、方差、动量、参数）构成。
- **本页高亮部分**：底部 8 行绿色区域，自上而下依次对应 **FP32 梯度**（`FP32 Gradient`，2 行）、**FP32 方差**（`FP32 Variance`，2 行）、**FP32 动量**（`FP32 Momentum`，2 行）和 **FP32 参数**（`FP32 Parameters`，2 行）。每项占 4 字节（高度为 FP16 行的 2 倍），合计每参数 16 字节，占静态模型状态总显存（20 字节/参数）的 **80%**，且在 $\text{GPU}_0$ 与 $\text{GPU}_1$ 上全部重复保存。

---

### Slide 12 · 典型大模型 DDP 显存占用测算

![Slide 12：LLaMA-3 8B 与 GPT-3 175B 的 DDP 显存占用对比](/assets/slides/lec15-zero/slide-12.jpg)

**DDP 显存占用测算**（DDP Memory Usage，按混合精度每参数 20 字节计算，不含激活值）：

| 模型 | FP16 参数（$2N$） | FP16 梯度（$2N$） | FP32 优化器状态（$16N$） | 单卡静态显存总计（$20N$） |
| :--- | :---: | :---: | :---: | :---: |
| **LLaMA-3 8B** | 16 GB | 16 GB | 128 GB | **160 GB** |
| **GPT-3 175B** | 350 GB | 350 GB | 2,800 GB | **3,500 GB** |

即便对于 8B 参数量级模型，仅静态训练状态就高达 160 GB，已远超单张主流 GPU（如 80 GB H100/A100）的显存容量；175B 模型更需要 3.5 TB，单卡完全无法容纳。

---

### Slide 13 · DDP 中的其他显存开销

![Slide 13：DDP 中的临时缓冲区与显存碎片开销](/assets/slides/lec15-zero/slide-13.jpg)

**DDP 中的其他显存占用**（Other Memory Usages in DDP）：

- **临时缓冲区**（Temporary Buffers）：
  - 用于存放中间计算结果。为了提升通信与计算吞吐，诸如梯度 `AllReduce` 或梯度范数（gradient norm）计算等操作往往会先将所有参数梯度融合并拷贝到一个连续展平的单一缓冲区（single flattened buffer）中，再统一执行集合操作，这会带来额外的峰值显存占用。
- **显存碎片**（Memory Fragmentation）：
  - 不同生命周期的张量频繁分配与释放会导致严重的显存碎片化，在极端情况下显存碎片占比可达 **30%**。

---

### Slide 14 · 核心目标

![Slide 14：核心目标——降低 DDP 显存占用以训练超大模型](/assets/slides/lec15-zero/slide-14.jpg)

**核心目标**：降低 DDP 中的显存占用 $\rightarrow$ 实现超大规模模型的训练（Goal: Reduce Memory Usage in DDP $\rightarrow$ Training Extremely Large Models）。

---

## 二、显存优化路线与 ZeRO 总览

### Slide 15 · 课程大纲：聚焦数据并行显存切分与缩减

![Slide 15：课程大纲进展——进入数据并行显存切分章节](/assets/slides/lec15-zero/slide-15.jpg)

**大纲**（Outline，左侧红箭头指示当前进入第二部分）：

- 大语言模型训练的显存消耗
- $\Rightarrow$ **数据并行训练中的显存切分与缩减**（Partitioning and reducing the memory for data parallel training）
  - 切分优化器状态（Partition optimizer states）
  - 切分梯度（Partition gradients）
  - 切分模型参数（Partition parameters）
- 其他显存优化

---

### Slide 16 · 降低训练显存的常见方法

![Slide 16：降低分布式训练显存占用的四大常见技术路线](/assets/slides/lec15-zero/slide-16.jpg)

**降低显存的常见方法**（Common Approaches to Reduce Memory）：

- **ZeRO**：切分优化器状态、梯度与模型参数（Partition Optimizer States, Gradients, Parameters）。
- **缩减激活显存**（Reducing Activation Memory）：
  - 激活检查点/重计算（Activation Checkpoint）、激活压缩（Compression）。
- **CPU 卸载**（CPU Offload）：
  - 将部分状态卸载至主机内存，但需要频繁执行 CPU-GPU-CPU 跨 PCIe 数据传输，可能占据高达 **50%** 的训练时间。
- **显存高效优化器**（Memory Efficient Optimizer）：
  - 仅维护模型参数与梯度的更粗粒度统计信息（maintaining coarser-grained statistics of model parameters and gradients，例如 Adafactor 等）。

---

### Slide 17 · ZeRO（零冗余优化器）核心思想与概述

![Slide 17：ZeRO 零冗余优化器核心思想与论文出处](/assets/slides/lec15-zero/slide-17.jpg)

**ZeRO — 零冗余优化器**（Zero Redundancy Optimizer）：

- **核心思想**（Key idea）：
  - 通过依次切分**优化器状态**（ZeRO-1）、**梯度**（ZeRO-2）与**模型参数**（ZeRO-3），彻底消除标准 DDP 中各卡保存完整冗余副本造成的显存浪费。
- **工程应用**：广泛用于大语言模型训练。
  - 例如 7B 模型的单卡显存占用（在 4 张 GPU 上）：$120\text{ GB} \rightarrow 30\text{ GB}$。
- **框架实现**：已在 **DeepSpeed** 中完整实现。
- **参考文献**：Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*, SC 2020.

---

## 三、ZeRO Stage 1：切分优化器状态

### Slide 18 · ZeRO Stage 1 初始状态（$K=2$ GPU 示例）

![Slide 18：ZeRO Stage 1 动画初始态——切分前的双卡显存布局](/assets/slides/lec15-zero/slide-18.jpg)

**ZeRO Stage 1：切分优化器状态**（Partitioning Optimizer States），示例设定 $K = 2$ 张 GPU（$\text{GPU}_0$ 与 $\text{GPU}_1$）。

- **图示说明**：展示切分前的基线布局。两张 GPU 分别读入 $\text{Data}_0$ 与 $\text{Data}_1$，中间为 16 层 Transformer 栈（`Transformer stack`），上方预留 `Activations` 激活槽位，下方仍完整存放 16 层的 FP16 参数（浅蓝）、FP16 梯度（浅橙）以及全部 8 行 FP32 优化器状态（浅绿）。

---

### Slide 19 · ZeRO Stage 1 切分优化器状态并启动前向传播

![Slide 19：ZeRO Stage 1 将优化器状态切分为两份并启动第 1 层前向](/assets/slides/lec15-zero/slide-19.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **将优化器状态切分为 $K$ 份，每张 GPU 仅负责处理其中一个分片**（Partition the optimizer states to $K$ parts, each GPU process one partition）。
- **前向传播（基于 FP16 参数）生成激活值与损失**（forward pass to produce activations and loss by fp16 parameters）。
- **图示变化**：绿色 FP32 优化器状态已一分为二——$\text{GPU}_0$ 仅保留左半部分（第 1–8 层），$\text{GPU}_1$ 仅保留右半部分（第 9–16 层），优化器显存立即减半；而蓝色 `FP16 Parameters` 仍完整保留 16 层。此时前向计算刚启动，两张卡上第 1 层的 FP16 参数高亮（深蓝色），准备计算第 1 层输出。

---

### Slide 20 · ZeRO Stage 1 前向传播：第 1 层激活值生成

![Slide 20：ZeRO Stage 1 前向传播第 1 层激活值生成](/assets/slides/lec15-zero/slide-20.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **前向传播（基于 FP16 参数）生成激活值与损失**（forward pass to produce activations and loss by fp16 parameters）。
- **图示变化**：两张 GPU 利用第 1 层的 `FP16 Parameters` 对本地数据完成第 1 层前向计算，顶部 `Activations` 行中第 1 层对应的激活单元被点亮并存入显存。

---

### Slide 21 · ZeRO Stage 1 前向传播：推进至第 2 层

![Slide 21：ZeRO Stage 1 前向传播推进至第 2 层](/assets/slides/lec15-zero/slide-21.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **前向传播（基于 FP16 参数）生成激活值与损失**（forward pass to produce activations and loss by fp16 parameters）。
- **图示变化**：前向传播推进至第 2 层，两张卡上前 2 层的 `FP16 Parameters` 与 `Activations` 依次激活（右侧 $\text{GPU}_1$ 上对应第 1–2 个 Transformer 层方块同时高亮为浅蓝色）。

---

### Slide 22 · ZeRO Stage 1 前向传播：推进至第 4 层

![Slide 22：ZeRO Stage 1 前向传播推进至第 4 层](/assets/slides/lec15-zero/slide-22.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **前向传播（基于 FP16 参数）生成激活值与损失**（forward pass to produce activations and loss by fp16 parameters）。
- **图示变化**：前向传播推进至第 4 层，第 1–4 层的 `FP16 Parameters` 已参与计算（当前第 4 层以深蓝标示），顶部已累积保存前 4 层的 `Activations`。

---

### Slide 23 · ZeRO Stage 1 前向传播：完成前半段（第 1–8 层）

![Slide 23：ZeRO Stage 1 前向传播完成第 1 至第 8 层](/assets/slides/lec15-zero/slide-23.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **前向传播（基于 FP16 参数）生成激活值与损失**（forward pass to produce activations and loss by fp16 parameters）。
- **图示变化**：前向传播抵达第 8 层（即模型前半段边界，也是 $\text{GPU}_0$ 所负责的优化器状态分区边界）。两张 GPU 因均持有完整的 FP16 参数，前向传播全程无需跨卡通信即可继续向后推进。

---

### Slide 24 · ZeRO Stage 1 前向传播：推进至第 11 层

![Slide 24：ZeRO Stage 1 前向传播推进至第 11 层](/assets/slides/lec15-zero/slide-24.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **前向传播（基于 FP16 参数）生成激活值与损失**（forward pass to produce activations and loss by fp16 parameters）。
- **图示变化**：前向计算跨越中点推进至第 11 层，$\text{GPU}_0$ 虽然没有第 9–16 层的优化器状态，但仍持有完整的 `FP16 Parameters`，因此可以与 $\text{GPU}_1$ 一样无阻塞地逐层生成并缓存第 1–11 层的 `Activations`。

---

### Slide 25 · ZeRO Stage 1 前向传播：完成全部 16 层

![Slide 25：ZeRO Stage 1 前向传播完成全部 16 层计算](/assets/slides/lec15-zero/slide-25.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **前向传播（基于 FP16 参数）生成激活值与损失**（forward pass to produce activations and loss by fp16 parameters）。
- **图示变化**：全部 16 层前向计算执行完毕，第 16 层（深蓝色）及其之前全部 16 层的 `Activations` 均已填充就绪。

---

### Slide 26 · ZeRO Stage 1 前向传播结束：计算损失（Loss）

![Slide 26：ZeRO Stage 1 前向传播结束并在两张卡上分别计算 Loss](/assets/slides/lec15-zero/slide-26.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **前向传播（基于 FP16 参数）生成激活值与损失**（forward pass to produce activations and loss by fp16 parameters）。
- **图示变化**：第 16 层输出经右侧向右的黄色箭头计算出各自的本地损失 `Loss`（黄色竖条），$\text{GPU}_0$ 与 $\text{GPU}_1$ 分别得到对应 $\text{Data}_0$ 与 $\text{Data}_1$ 的前向损失。

---

### Slide 27 · ZeRO Stage 1 反向传播启动：从 Loss 反向回传

![Slide 27：ZeRO Stage 1 反向传播启动箭头反转](/assets/slides/lec15-zero/slide-27.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **从损失出发执行反向传播，计算 FP16 本地梯度**（backward from loss to calculate fp16 local gradients）。
- **图示变化**：`Loss` 左侧的黄色箭头翻转为向左指向第 16 层 Transformer，右侧标签切换为 `FP16 Gradient`，标志两张 GPU 即将沿网络逆序计算本地 FP16 梯度。

---

### Slide 28 · ZeRO Stage 1 反向传播：计算第 16 层 FP16 本地梯度

![Slide 28：ZeRO Stage 1 反向传播计算第 16 层 FP16 本地梯度](/assets/slides/lec15-zero/slide-28.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **从损失出发执行反向传播，计算 FP16 本地梯度**（backward from loss to calculate fp16 local gradients）。
- **图示变化**：两张卡结合前向缓存的激活与第 16 层参数完成第 16 层反向求导，第 16 层 Transformer 方块转为黄色，其正下方 `FP16 Gradient` 行最右侧单元亮起深橙色。

---

### Slide 29 · ZeRO Stage 1 反向传播：推进至第 14–16 层

![Slide 29：ZeRO Stage 1 反向传播推进至第 14 至第 16 层](/assets/slides/lec15-zero/slide-29.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **从损失出发执行反向传播，计算 FP16 本地梯度**（backward from loss to calculate fp16 local gradients）。
- **图示变化**：反向传播向左推进至第 14 层（深橙色表示当前正在计算的层，第 15–16 层已完成并呈黄色），两张卡各自累积本地 FP16 梯度。

---

### Slide 30 · ZeRO Stage 1 反向传播：完成右半段（第 9–16 层）

![Slide 30：ZeRO Stage 1 反向传播完成第 9 至第 16 层](/assets/slides/lec15-zero/slide-30.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **从损失出发执行反向传播，计算 FP16 本地梯度**（backward from loss to calculate fp16 local gradients）。
- **图示变化**：反向传播完成右半部分第 9–16 层（第 9 层处于当前计算状态，以深橙色标出），第 9–16 层的 `FP16 Gradient` 均已在两张卡上就绪。

---

### Slide 31 · ZeRO Stage 1 反向传播：推进至第 5–16 层

![Slide 31：ZeRO Stage 1 反向传播推进至第 5 层](/assets/slides/lec15-zero/slide-31.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **从损失出发执行反向传播，计算 FP16 本地梯度**（backward from loss to calculate fp16 local gradients）。
- **图示变化**：反向传播跨越中点进入前半段，推进至第 5 层（第 5 层深橙色，第 6–16 层黄色），此时两张卡均继续保存全部已算出的本地梯度（ZeRO Stage 1 尚未对梯度进行切分）。

---

### Slide 32 · ZeRO Stage 1 反向传播：回传至第 1 层

![Slide 32：ZeRO Stage 1 反向传播回传至第 1 层](/assets/slides/lec15-zero/slide-32.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **从损失出发执行反向传播，计算 FP16 本地梯度**（backward from loss to calculate fp16 local gradients）。
- **图示变化**：全部 16 个 Transformer 层均转为黄色，第 1 层正在计算其 FP16 本地梯度（最左侧 2 个深橙色单元）。

---

### Slide 33 · ZeRO Stage 1 反向传播完成：全部 FP16 本地梯度就绪

![Slide 33：ZeRO Stage 1 全部 16 层 FP16 本地梯度计算完毕](/assets/slides/lec15-zero/slide-33.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **从损失出发执行反向传播，计算 FP16 本地梯度**（backward from loss to calculate fp16 local gradients）。
- **图示变化**：两张 GPU 上完整的 16 层 `FP16 Gradient` 行全部变为黄色，本地反向传播结束。注意此时两张卡各自持有对应自身数据分片的完整 16 层本地梯度，尚未跨卡平均。

---

### Slide 34 · ZeRO Stage 1 梯度归约散射（`ncclReduceScatter`）

![Slide 34：ZeRO Stage 1 使用 ncclReduceScatter 聚合各自负责分区的全局梯度](/assets/slides/lec15-zero/slide-34.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **从其他 GPU 收集梯度并计算平均梯度 $\rightarrow$ 得到全局梯度**（gradient gathering from another GPU and average gradient calculation $\rightarrow$ global gradient）。
- **通信原语**：`ncclReduceScatter`。
- **图示说明**：
  - 上方主图：$\text{GPU}_0$ 仅收集并平均其负责的左半段（第 1–8 层）梯度（变为深橙色），$\text{GPU}_1$ 仅收集并平均其负责的右半段（第 9–16 层）梯度（变为深橙色）。
  - 右下角 NCCL 示意图（以 4 rank 为例）：`rank 0` 到 `rank 3` 各自持有完整输入向量 `in0`–`in3`（切分为 4 块），经 `ReduceScatter` 后，每个 `rank Y` 仅获得第 $Y$ 块的规约结果 `outY`，满足公式 `outY[i] = sum(inX[Y*count+i])`。

---

### Slide 35 · ZeRO Stage 1 转换为 FP32 全局梯度

![Slide 35：ZeRO Stage 1 将聚合后的分区梯度转为 FP32 全局梯度](/assets/slides/lec15-zero/slide-35.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **从其他 GPU 收集梯度并计算平均梯度 $\rightarrow$ 写入 FP32 全局梯度**（gradient gathering from another GPU and average gradient calculation $\rightarrow$ FP32 global gradient）。
- **通信原语**：`ncclReduceScatter`。
- **图示变化**：每张 GPU 将自己负责分区的全局梯度转换为单精度并存入绿色优化器状态区的最上方 2 行（`FP32 Gradient`，亮绿色高亮）：$\text{GPU}_0$ 仅填充第 1–8 层，$\text{GPU}_1$ 仅填充第 9–16 层。

---

### Slide 36 · ZeRO Stage 1 更新 FP32 方差

![Slide 36：ZeRO Stage 1 各卡独立更新所负责分区的 FP32 方差](/assets/slides/lec15-zero/slide-36.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **更新 FP32 方差**（fp32 variance update）。
- **图示变化**：各 GPU 利用本地分区内的 `FP32 Gradient`，独立更新所属分区的 Adam 二阶矩 `FP32 Variance`（绿色网格第 3–4 行亮起），无需任何跨卡通信。

---

### Slide 37 · ZeRO Stage 1 更新 FP32 动量

![Slide 37：ZeRO Stage 1 各卡独立更新所负责分区的 FP32 动量](/assets/slides/lec15-zero/slide-37.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **更新 FP32 动量**（fp32 momentum update）。
- **图示变化**：各 GPU 独立更新所属分区的 Adam 一阶矩 `FP32 Momentum`（绿色网格第 5–6 行亮起），同样完全在本地完成。

---

### Slide 38 · ZeRO Stage 1 更新 FP32 参数

![Slide 38：ZeRO Stage 1 各卡独立更新所负责分区的 FP32 参数](/assets/slides/lec15-zero/slide-38.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **更新 FP32 参数**（fp32 parameters update）。
- **图示变化**：各 GPU 结合更新后的动量与方差，更新所属分区的单精度主权重 `FP32 Parameters`（绿色网格最底部 2 行，以蓝色矩形框标出）。相比标准 DDP，每个优化器步的计算量也随之分摊为原来的 $1/K$。

---

### Slide 39 · ZeRO Stage 1 将 FP32 参数拷贝回 FP16 参数分片

![Slide 39：ZeRO Stage 1 将更新后的 FP32 参数转换为 FP16 参数分片](/assets/slides/lec15-zero/slide-39.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **将 FP32 参数拷贝（降精度转换）至 FP16 参数**（copy fp32 parameters to fp16 parameters）。
- **图示变化**：蓝色弯曲箭头示意每张卡将底部蓝框中的新版 `FP32 Parameters` 回写到上方 `FP16 Parameters` 对应分片中：$\text{GPU}_0$ 更新左半段（第 1–8 层变为深蓝），$\text{GPU}_1$ 更新右半段（第 9–16 层变为深蓝）。

---

### Slide 40 · ZeRO Stage 1 本地分片 FP16 参数就绪

![Slide 40：ZeRO Stage 1 每张 GPU 各自负责分片的 FP16 参数已更新就绪](/assets/slides/lec15-zero/slide-40.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **本地分片的 FP16 参数准备就绪**（fp16 parameters ready）。
- **图示说明**：此时 $\text{GPU}_0$ 持有第 1–8 层的新版 FP16 权重（深蓝）与第 9–16 层的旧版权重（浅蓝）；$\text{GPU}_1$ 则相反，持有第 9–16 层的新版权重（深蓝）与第 1–8 层的旧版权重（浅蓝）。在进入下一轮前向传播前，必须同步各自更新的权重分片。

---

### Slide 41 · ZeRO Stage 1 权重全收集（`ncclAllGather`）完成迭代

![Slide 41：ZeRO Stage 1 通过 ncclAllGather 同步全部 FP16 权重完成单步迭代](/assets/slides/lec15-zero/slide-41.jpg)

**ZeRO Stage 1：切分优化器状态**（$K = 2$ GPU 示例）：

- **通过 AllGather 聚合全部 FP16 权重，完成本轮迭代**（AllGather the fp16 weights to complete the iteration）。
- **通信原语**：`ncclAllGather`。
- **图示说明**：
  - 上方主图：$\text{GPU}_0$ 与 $\text{GPU}_1$ 交换各自更新后的半份 FP16 参数，双方全部 16 层 `FP16 Parameters` 均变为深蓝色最新版权重，准备开始下一轮训练迭代。
  - 右下角 NCCL 示意图（以 4 rank 为例）：`rank 0` 到 `rank 3` 分别持有各自的分片 `in0`–`in3`，经 `AllGather` 后所有 rank 均获得拼接完整的输出 `out`，满足 `out[Y*count+i] = inY[i]`。
  - **关键洞察**：一次 `ReduceScatter` + 一次 `AllGather` 的总通信量与标准 DDP 的一次 `AllReduce` 完全等价，因此 ZeRO Stage 1 在零额外通信开销下将优化器状态显存降至 $1/K$。

---

## 四、ZeRO Stage 2：切分梯度

### Slide 42 · ZeRO Stage 2 核心思想：梯度切分

![Slide 42：ZeRO Stage 2 梯度切分的核心思想](/assets/slides/lec15-zero/slide-42.jpg)

**ZeRO Stage 2：切分梯度**（Partition Gradients）：

- **核心思想**（Key idea）：
  - 每张 GPU 仍针对自身的数据分片计算模型全部参数的梯度；
  - 但每张 GPU **只持久化存储其中一个梯度分片**，而不再保存全部梯度；
  - 将不属于自己负责范围的梯度立即发送给对应负责该分片的 GPU（Passing the gradients out of its responsibility to the GPU responsible for those gradients），随后即可释放临时显存。
- **显存收益**：梯度显存占用降低为原来的 $1/K$（Memory for gradients reduced by $K$ times，其中 $K$ 为 GPU 数量）。

---

### Slide 43 · ZeRO Stage 2 反向传播：为 $M_3$ 梯度分配临时缓冲区

![Slide 43：ZeRO Stage 2 在 4 卡上为 M3 梯度分配临时缓冲区](/assets/slides/lec15-zero/slide-43.jpg)

**ZeRO Stage 2：切分梯度**（示例设定 $K = 4$ 张 GPU：$\text{GPU}_0, \text{GPU}_1, \text{GPU}_2, \text{GPU}_3$，将 16 层模型划分为 4 个分片 $M_0, M_1, M_2, M_3$，每张卡负责 4 层）。

- **在反向传播过程中，$\text{GPU}_0, \text{GPU}_1, \text{GPU}_2$ 为 $\text{GPU}_3$ 所负责的 $M_3$ 梯度分配临时缓冲区**（In backward pass, GPU 0, 1, 2 hold temporary buffers for the gradients that GPU 3 is responsible for, M3）。
- **图示说明**：4 张卡已完成各自数据分片（$\text{Data}_0$–$\text{Data}_3$）的前向传播并算出 `Loss`。每张卡均持有完整 16 层的蓝色 FP16 参数条，但仅保留各自负责的 $1/4$ 绿色优化器状态（$M_0$ 在 $\text{GPU}_0$，$M_1$ 在 $\text{GPU}_1$，$M_2$ 在 $\text{GPU}_2$，$M_3$ 在 $\text{GPU}_3$）。反向传播从最右侧 $M_3$（第 13–16 层）开始，$\text{GPU}_0, \text{GPU}_1, \text{GPU}_2$ 仅在 $M_3$ 位置下方临时分配了浅黄色梯度缓冲槽。

---

### Slide 44 · ZeRO Stage 2 梯度归约：将 $M_3$ 梯度汇总至 GPU 3（`ncclReduce`）

![Slide 44：ZeRO Stage 2 通过 ncclReduce 将 M3 梯度归约至 GPU 3](/assets/slides/lec15-zero/slide-44.jpg)

**ZeRO Stage 2：切分梯度**（$K = 4$ GPU 示例）：

- **$\text{GPU}_0, \text{GPU}_1, \text{GPU}_2$ 将各自算出的 $M_3$ 本地梯度归约发送给 $\text{GPU}_3$（`ncclReduce`）**（GPU 0, 1, 2 pass the M3 gradients to GPU 3 via `ncclReduce`）。
- **图示说明**：
  - 上方主图：各卡完成 $M_3$（第 13–16 层，黄色高亮）的反向计算后，3 条红色箭头分别从 $\text{GPU}_0, \text{GPU}_1, \text{GPU}_2$ 的 $M_3$ 梯度缓冲指向 $\text{GPU}_3$ 的 $M_3$ 梯度区，归约完成后 $\text{GPU}_3$ 上的 $M_3$ 梯度变为深橙色全局梯度。
  - 右下角 NCCL `Reduce` 示意图：4 个 rank 的输入 `in0`–`in3` 经规约后仅写入指定的根节点（图中以 `rank 2 (root)` 为例），满足 `out[i] = sum(inX[i])`。

---

### Slide 45 · ZeRO Stage 2 释放显存：非负责卡删除 $M_3$ 梯度

![Slide 45：ZeRO Stage 2 归约后 GPU 0/1/2 删除 M3 梯度，仅 GPU 3 保留](/assets/slides/lec15-zero/slide-45.jpg)

**ZeRO Stage 2：切分梯度**（$K = 4$ GPU 示例）：

- **随后 $\text{GPU}_0, \text{GPU}_1, \text{GPU}_2$ 删除本地的 $M_3$ 梯度，仅 $\text{GPU}_3$ 保留 $M_3$ 全局梯度**（Then GPU0, GPU1, GPU2 delete M3 gradients, GPU 3 keeps M3 gradients）。
- **图示变化**：$\text{GPU}_0, \text{GPU}_1, \text{GPU}_2$ 上原本位于 $M_3$ 下方的临时梯度缓冲区被立即释放；同时，4 张卡顶部 $M_3$ 对应的前向激活值也因反向完成而被释放（变灰）。

---

### Slide 46 · ZeRO Stage 2 反向传播：为 $M_2$ 梯度分配临时缓冲区

![Slide 46：ZeRO Stage 2 反向传播推进至 M2 并分配临时梯度缓冲区](/assets/slides/lec15-zero/slide-46.jpg)

**ZeRO Stage 2：切分梯度**（$K = 4$ GPU 示例）：

- **继续反向传播：$\text{GPU}_0, \text{GPU}_1, \text{GPU}_3$ 为 $\text{GPU}_2$ 所负责的 $M_2$ 梯度分配临时缓冲区**（Continue backward pass: GPU 0, 1, 3 hold temporary buffers for the gradients that GPU 2 is responsible for, M2）。
- **图示变化**：反向传播向左推进至第 9–12 层（$M_2$），$\text{GPU}_0, \text{GPU}_1, \text{GPU}_3$ 在 $M_2$ 位置下方分配浅黄色临时梯度缓冲区，此时 $\text{GPU}_3$ 上已持久化保存着深橙色的 $M_3$ 梯度。

---

### Slide 47 · ZeRO Stage 2 梯度归约：将 $M_2$ 梯度汇总至 GPU 2（`ncclReduce`）

![Slide 47：ZeRO Stage 2 通过 ncclReduce 将 M2 梯度归约至 GPU 2](/assets/slides/lec15-zero/slide-47.jpg)

**ZeRO Stage 2：切分梯度**（$K = 4$ GPU 示例）：

- **$\text{GPU}_0, \text{GPU}_1, \text{GPU}_3$ 将 $M_2$ 本地梯度归约发送给 $\text{GPU}_2$（`ncclReduce`）**（GPU 0, 1, 3 pass the M2 gradients to GPU 2 via `ncclReduce`）。
- **图示说明**：$M_2$ 对应网络层完成反向计算（变黄）后，3 条红色箭头将 $\text{GPU}_0, \text{GPU}_1, \text{GPU}_3$ 的 $M_2$ 梯度汇总到 $\text{GPU}_2$，使其 $M_2$ 梯度区转为深橙色；右下角同样附带 NCCL `Reduce` 规约原语示意图。

---

### Slide 48 · ZeRO Stage 2 释放显存：非负责卡删除 $M_2$ 梯度

![Slide 48：ZeRO Stage 2 归约后 GPU 0/1/3 删除 M2 梯度，仅 GPU 2 保留](/assets/slides/lec15-zero/slide-48.jpg)

**ZeRO Stage 2：切分梯度**（$K = 4$ GPU 示例）：

- **随后 $\text{GPU}_0, \text{GPU}_1, \text{GPU}_3$ 删除 $M_2$ 梯度，仅 $\text{GPU}_2$ 保留 $M_2$ 梯度**（Then GPU0, 1, 3 delete M2 gradients, GPU 2 will keep M2 gradients）。
- **图示变化**：非负责卡上的 $M_2$ 临时梯度缓冲释放，且 $M_2$ 激活值同步释放。此时 $\text{GPU}_2$ 仅存 $M_2$ 梯度，$\text{GPU}_3$ 仅存 $M_3$ 梯度。

---

### Slide 49 · ZeRO Stage 2 继续反向传播：完成 $M_1$ 梯度归约与释放

![Slide 49：ZeRO Stage 2 完成 M1 梯度计算、归约至 GPU 1 并释放其余卡临时缓冲](/assets/slides/lec15-zero/slide-49.jpg)

**ZeRO Stage 2：切分梯度**（$K = 4$ GPU 示例）：

- **继续针对 $M_1$ 梯度执行反向传播**（Continue backward pass for M1 gradients）。
- **图示变化**：反向计算完成第 5–8 层（$M_1$），其余卡将 $M_1$ 梯度经 `ncclReduce` 发送至 $\text{GPU}_1$ 后立即释放本地缓冲；$\text{GPU}_1$ 保留 $M_1$ 全局梯度（深橙色），且 $M_1$ 对应激活值同步释放。

---

### Slide 50 · ZeRO Stage 2 继续反向传播：完成 $M_0$ 梯度归约与释放

![Slide 50：ZeRO Stage 2 完成 M0 梯度计算与归约，4 卡各自仅持 1/4 梯度](/assets/slides/lec15-zero/slide-50.jpg)

**ZeRO Stage 2：切分梯度**（$K = 4$ GPU 示例）：

- **继续针对 $M_0$ 梯度执行反向传播**（Continue backward pass for M0 gradients）。
- **图示变化**：第 1–4 层（$M_0$）反向传播结束并归约至 $\text{GPU}_0$，所有 16 层激活值均已释放。最终每张 GPU 仅存储其负责分片对应的 $1/4$ 梯度与 $1/4$ 优化器状态，随后各卡独立执行优化器更新并通过 `AllGather` 同步 FP16 参数（与 ZeRO Stage 1 后半流程一致）。

---

## 五、ZeRO Stage 3：切分模型参数

### Slide 51 · ZeRO Stage 3 参数切分为 $K$ 份（$K=4$ GPU 示例）

![Slide 51：ZeRO Stage 3 将 FP16 参数也按 K=4 份切分到各 GPU](/assets/slides/lec15-zero/slide-51.jpg)

**ZeRO Stage 3：切分模型参数**（Partition Parameters，$K = 4$ GPU 示例）：

- **将模型参数也切分为 $K$ 份**（Partition parameters to $K$ parts）。
- **图示说明**：在 ZeRO Stage 2 的基础上进一步消除 `FP16 Params` 的跨卡冗余——4 张 GPU 不再保存完整 16 层参数，而是各自仅常驻保存属于自己那 $1/4$ 区的 `FP16 Params`（蓝色）、`FP16 Grads`（橙/黄色）以及 FP32 优化器状态（绿色），即 $\text{GPU}_0$ 仅存第 1 部分（第 1–4 层），$\text{GPU}_1$ 存第 2 部分（第 5–8 层），$\text{GPU}_2$ 存第 3 部分（第 9–12 层），$\text{GPU}_3$ 存第 4 部分（第 13–16 层）。

---

### Slide 52 · ZeRO Stage 3 前向广播：GPU 0 广播第 1 部分参数

![Slide 52：ZeRO Stage 3 前向传播中 GPU 0 通过 ncclBroadcast 广播第 1 部分参数](/assets/slides/lec15-zero/slide-52.jpg)

**ZeRO Stage 3：切分模型参数**（$K = 4$ GPU 示例）：

- **将模型参数切分为 $K$ 份**（Partition parameters to $K$ parts）。
- **在前向传播期间，$\text{GPU}_0$ 通过 `ncclBroadcast` 将第 1 部分参数发送给其他 GPU**（During forward, GPU0 send first params to other GPUs via `ncclBroadcast`）。
- **图示变化**：3 条红色箭头从 $\text{GPU}_0$ 的深蓝色第 1 部分 `FP16 Params` 分别指向 $\text{GPU}_1, \text{GPU}_2, \text{GPU}_3$ 的第 1–4 层参数槽位，使所有 GPU 临时获得第 1 部分权重。

---

### Slide 53 · ZeRO Stage 3 前向计算：执行第 1 部分网络层前向传播

![Slide 53：ZeRO Stage 3 所有 GPU 并行计算第 1 部分网络层前向传播](/assets/slides/lec15-zero/slide-53.jpg)

**ZeRO Stage 3：切分模型参数**（$K = 4$ GPU 示例）：

- 将模型参数切分为 $K$ 份；
- 在前向传播期间，$\text{GPU}_0$ 将第 1 部分参数广播（`ncclBroadcast`）至其他 GPU；
- **执行第 1 部分网络层的前向计算**（compute forward for first part layers）。
- **图示说明**：全部 4 张 GPU 均已就位第 1 部分深蓝色 FP16 参数，各自结合自己的本地输入数据（$\text{Data}_0$–$\text{Data}_3$）并行完成第 1–4 层的前向计算。

---

### Slide 54 · ZeRO Stage 3 前向释放：GPU 1、2、3 删除第 1 部分参数

![Slide 54：ZeRO Stage 3 第 1 部分前向完成后非持有卡立即删除该部分参数](/assets/slides/lec15-zero/slide-54.jpg)

**ZeRO Stage 3：切分模型参数**（$K = 4$ GPU 示例）：

- **$\text{GPU}_1, \text{GPU}_2, \text{GPU}_3$ 删除第 1 部分参数，$\text{GPU}_0$ 仍保留第 1 部分参数**（GPU1, 2, 3 delete first part parameters, GPU0 still keep first part params）。
- **图示变化**：第 1–4 层前向计算一结束，$\text{GPU}_1, \text{GPU}_2, \text{GPU}_3$ 立即释放刚刚接收的第 1 部分参数槽位，仅由参数的归属者 $\text{GPU}_0$ 继续常驻保存，避免全量参数堆积在单卡显存中。

---

### Slide 55 · ZeRO Stage 3 前向推进：GPU 1 广播并计算第 2 部分网络层

![Slide 55：ZeRO Stage 3 前向推进至第 2 部分——GPU 1 广播参数并并行计算](/assets/slides/lec15-zero/slide-55.jpg)

**ZeRO Stage 3：切分模型参数**（$K = 4$ GPU 示例）：

- **继续下一部分的前向传播：$\text{GPU}_1$ 通过 `ncclBroadcast` 将其负责的参数发送给其他 GPU，随后各卡计算第 2 部分网络层的前向传播**（Continue forward for next part, GPU1 send its params to other GPUs via `ncclBroadcast`, compute forward for second part layers）。
- **图示变化**：3 条红色箭头从 $\text{GPU}_1$ 的第 2 部分参数指向 $\text{GPU}_0, \text{GPU}_2, \text{GPU}_3$，各卡接收后并行计算第 5–8 层前向输出（计算完毕后非持有卡同样释放该部分参数）。

---

### Slide 56 · ZeRO Stage 3 前向推进：GPU 2 广播并计算第 3 部分网络层

![Slide 56：ZeRO Stage 3 前向推进至第 3 部分——GPU 2 广播参数并并行计算](/assets/slides/lec15-zero/slide-56.jpg)

**ZeRO Stage 3：切分模型参数**（$K = 4$ GPU 示例）：

- **继续下一部分的前向传播：$\text{GPU}_2$ 通过 `ncclBroadcast` 将其负责的参数发送给其他 GPU，随后各卡计算第 3 部分网络层的前向传播**（Continue forward for next part, GPU2 send its params to other GPUs via `ncclBroadcast`, compute forward for 3rd part layers）。
- **图示变化**：第 2 部分参数已在非持有卡上释放；3 条红色箭头由 $\text{GPU}_2$ 将第 3 部分参数广播至 $\text{GPU}_0, \text{GPU}_1, \text{GPU}_3$，并行完成第 9–12 层前向计算。

---

### Slide 57 · ZeRO Stage 3 前向推进：GPU 3 广播并计算第 4 部分网络层

![Slide 57：ZeRO Stage 3 前向推进至第 4 部分——GPU 3 广播参数并并行计算](/assets/slides/lec15-zero/slide-57.jpg)

**ZeRO Stage 3：切分模型参数**（$K = 4$ GPU 示例）：

- **继续下一部分的前向传播：$\text{GPU}_3$ 通过 `ncclBroadcast` 将其负责的参数发送给其他 GPU，随后各卡计算第 4 部分网络层的前向传播**（Continue forward for next part, GPU3 send its params to other GPUs via `ncclBroadcast`, compute forward for 4th part layers）。
- **图示变化**：第 3 部分参数已在非持有卡上释放；3 条红色箭头由 $\text{GPU}_3$ 将第 4 部分参数广播至 $\text{GPU}_0, \text{GPU}_1, \text{GPU}_2$，完成最后 4 层（第 13–16 层）的前向传播并算出 `Loss`。注意此时第 4 部分参数正好留在各卡上，可直接衔接即将开始的反向传播。

---

### Slide 58 · ZeRO Stage 3 反向传播：计算第 4 部分梯度并归约至 GPU 3

![Slide 58：ZeRO Stage 3 反向计算第 4 部分梯度并归约至 GPU 3](/assets/slides/lec15-zero/slide-58.jpg)

**ZeRO Stage 3：切分模型参数**（$K = 4$ GPU 示例）：

- **在反向传播期间，计算第 4 部分网络层的反向传播**（During backward, compute backward for 4th part layers）。
- **将梯度归约至 $\text{GPU}_3$（与 ZeRO Stage 2 相同）**（Reduce grads to GPU3, same as ZeRO stage 2）。
- **图示说明**：4 张 GPU 利用手中尚未释放的第 4 部分参数，分别算出第 4 部分的深橙色 `FP16 Grads`，随后通过 `ncclReduce` 归约至负责该分区的 $\text{GPU}_3$。

---

### Slide 59 · ZeRO Stage 3 反向释放：GPU 0、1、2 删除第 4 部分参数与梯度

![Slide 59：ZeRO Stage 3 第 4 部分反向完成后 GPU 0/1/2 删除对应参数与梯度](/assets/slides/lec15-zero/slide-59.jpg)

**ZeRO Stage 3：切分模型参数**（$K = 4$ GPU 示例）：

- **$\text{GPU}_0, \text{GPU}_1, \text{GPU}_2$ 删除第 4 部分的参数和梯度**（GPU0, 1, 2 delete 4th part parameters and gradients）。
- **图示变化**：归约完成后，$\text{GPU}_0, \text{GPU}_1, \text{GPU}_2$ 将第 4 部分的临时参数与临时梯度一并销毁，仅 $\text{GPU}_3$ 保留属于自己的第 4 部分参数与归约后的全局梯度。

---

### Slide 60 · ZeRO Stage 3 反向传播：GPU 2 广播第 3 部分参数并计算本地梯度

![Slide 60：ZeRO Stage 3 反向传播中 GPU 2 再次广播第 3 部分参数以计算本地梯度](/assets/slides/lec15-zero/slide-60.jpg)

**ZeRO Stage 3：切分模型参数**（$K = 4$ GPU 示例）：

- **继续反向传播：$\text{GPU}_2$ 将其负责的参数广播给 $\text{GPU}_0, \text{GPU}_1, \text{GPU}_3$**（Continue backward, GPU2 broadcast its parameters to GPU0, 1, 3）。
- **所有 GPU 执行反向传播，计算第 3 部分的本地梯度**（All GPUs perform backward to calculate local gradients for part 3）。
- **图示变化**：由于第 3 部分参数在前向阶段结束后已被非持有卡释放，因此在反向传播进入第 3 部分时，必须由 $\text{GPU}_2$ **再次广播**该部分参数（深蓝色），各卡据此计算出第 3 部分的本地梯度（深橙色）。这也是 ZeRO Stage 3 在反向阶段引入第二次参数广播通信的根源。

---

### Slide 61 · ZeRO Stage 3 反向归约：将第 3 部分梯度发送至 GPU 2

![Slide 61：ZeRO Stage 3 将第 3 部分本地梯度归约发送至 GPU 2](/assets/slides/lec15-zero/slide-61.jpg)

**ZeRO Stage 3：切分模型参数**（$K = 4$ GPU 示例）：

- **$\text{GPU}_0, \text{GPU}_1, \text{GPU}_3$ 将其计算的第 3 部分梯度发送给 $\text{GPU}_2$（与 ZeRO Stage 2 相同）**（GPU0, 1, 3 sends its gradients for part 3 to GPU2, the same as ZeRO stage 2）。
- **图示说明**：各卡已算出第 3 部分的深橙色本地梯度，通过 `ncclReduce` 汇总至 $\text{GPU}_2$。

---

### Slide 62 · ZeRO Stage 3 反向释放：GPU 0、1、3 删除第 3 部分参数与梯度

![Slide 62：ZeRO Stage 3 第 3 部分反向完成后非持有卡删除参数与梯度](/assets/slides/lec15-zero/slide-62.jpg)

**ZeRO Stage 3：切分模型参数**（$K = 4$ GPU 示例）：

- **$\text{GPU}_0, \text{GPU}_1, \text{GPU}_3$ 删除第 3 部分的参数与梯度**（GPU0, 1, 3 deletes its parameters and gradients for part 3）。
- **图示变化**：$\text{GPU}_0, \text{GPU}_1, \text{GPU}_3$ 释放第 3 部分的临时参数和梯度，仅 $\text{GPU}_2$ 保留第 3 部分参数及全局梯度。

---

### Slide 63 · ZeRO Stage 3 反向推进：依次完成第 2 部分与第 1 部分反向传播

![Slide 63：ZeRO Stage 3 反向传播继续推进至第 2 部分与第 1 部分](/assets/slides/lec15-zero/slide-63.jpg)

**ZeRO Stage 3：切分模型参数**（$K = 4$ GPU 示例）：

- **继续对第 2 部分和第 1 部分执行反向传播**（Continue backward for part 2, part 1）。
- **图示说明**：按照完全相同的“广播参数 $\rightarrow$ 计算本地梯度 $\rightarrow$ 归约至归属 GPU $\rightarrow$ 非持有卡删除参数与梯度”模式，先由 $\text{GPU}_1$ 广播第 2 部分参数并完成第 2 部分反向求导与归约（图中展示第 2 部分参数与梯度在 4 张卡上的计算态），随后再由 $\text{GPU}_0$ 广播第 1 部分参数并完成最后一部分反向传播。反向结束后，每张卡仅持有自身 $1/K$ 的参数、梯度与优化器状态，在本地独立完成参数更新后即可直接进入下一轮迭代，**无需**像 ZeRO-1/2 那样在迭代末尾执行全量参数的 `AllGather`。

---

## 六、ZeRO 显存与通信开销定量分析

### Slide 64 · ZeRO 各阶段在 DDP 中的显存消耗公式

![Slide 64：DDP 基线与 ZeRO-1/2/3 单卡显存消耗公式对比](/assets/slides/lec15-zero/slide-64.jpg)

**ZeRO 在 DDP 中的显存消耗**（Memory Consumption for ZeRO in DDP）：

- 设大语言模型参数量为 $N$，优化器为每个参数需要 $M$ 字节状态（例如 $M = 8, 12$ 或 $16$），数据并行卡数为 $K$（FP16 参数占 $2N$，FP16 梯度占 $2N$，合称 $4N$）：
  - **原始 DDP 显存**（Original memory）：$4N + M \cdot N$
  - **ZeRO-1**：$4N + \dfrac{M \cdot N}{K}$
  - **ZeRO-2**：$2N + \dfrac{(2 + M) \cdot N}{K}$
  - **ZeRO-3**：$\dfrac{(4 + M) \cdot N}{K}$
- **代价**：ZeRO-3 实现全量线性显存缩减，但以**额外的参数传输通信开销**为代价（But, at the cost of additional parameter transfer）。

---

### Slide 65 · ZeRO 各阶段的通信开销分析

![Slide 65：ZeRO Stage 1/2/3 与基线 DDP 的通信开销对比](/assets/slides/lec15-zero/slide-65.jpg)

**ZeRO 通信开销**（ZeRO Communication Cost）：

- **ZeRO Stage 1 与 Stage 2**（切分优化器状态与梯度）：**不引入任何额外通信开销**，同时可实现最高达 **8 倍**的显存缩减（Zero stage 1 and 2 doesn't introduce additional communication, while enabling up to 8x memory reduction）。
- **ZeRO Stage 3**（切分模型参数）通信开销：
  - 前向与反向传播中需要 **2 次参数广播**（`Broadcast` / `AllGather`，共 $2\times$ 参数量），加上 ZeRO-2 阶段的梯度归约（`Reduce` / `ReduceScatter`，$1\times$ 参数量），总计 **$3\times$ 通信量**（2x broadcast during forward/backward, plus Reduce in Zero2. Total 3x communication overhead，相较基线总通信量 $2\times$ 增加了 $1.5\times$）。
  - **基线 DDP**（Baseline）：需要一次 `ReduceScatter` + 一次 `AllGather`（等价于标准 `AllReduce`，总通信量为 $2\times$ 参数量）。

---

## 七、其他显存与通信优化、基准测试与 3D 并行

### Slide 66 · 课程大纲：其他显存优化技术

![Slide 66：课程大纲进展——进入其他显存优化章节](/assets/slides/lec15-zero/slide-66.jpg)

**大纲**（Outline，左侧红箭头指示当前进入第三部分）：

- 大语言模型训练的显存消耗
- 数据并行训练中的显存切分与缩减
  - 切分优化器状态
  - 切分梯度
  - 切分模型参数
- $\Rightarrow$ **其他显存优化**（Other memory optimization）

---

### Slide 67 · ZeRO 激活显存优化：切分激活检查点

![Slide 67：ZeRO 切分激活检查点降低张量并行中的激活冗余](/assets/slides/lec15-zero/slide-67.jpg)

**ZeRO：降低激活值显存**（ZeRO: Reduce Memory for Activations）：

- **切分激活检查点**（Partitioned Activation Checkpointing，即 ZeRO-R 中的 $P_a$ 优化）：
  - 张量并行（Tensor Parallelism）在结构设计上需要在多个模型并行设备间复制保存相同的激活值（Tensor Parallelism by design requires a replication of the activations）。
  - ZeRO 将每层需要保存的激活检查点切分存储到不同设备上，待反向传播需要重计算时再按需收集聚合（Split every activation to different devices. Gather them when needed），从而消除模型并行维度的激活显存冗余。

---

### Slide 68 · ZeRO 缓冲区优化：固定大小缓冲区

![Slide 68：ZeRO 采用固定大小缓冲区控制集合通信峰值显存](/assets/slides/lec15-zero/slide-68.jpg)

**ZeRO：缓冲区优化**（ZeRO: Buffers）：

- **固定大小缓冲区**（Constant Size Buffers，思想类似于 PyTorch DDP 中的分桶 Bucketing，即 ZeRO-R 中的 $C_B$ 优化）：
  - 在执行 `AllReduce` 等集合通信时，通常借助连续缓冲区来提升网络带宽利用率。
  - 现代框架的朴素实现往往将全部参数或梯度融合进单一超大缓冲区，这在超大模型下会导致缓冲区本身占用极高显存。
  - ZeRO 使用**固定大小缓冲区**（Constant Size Buffers）：既保证单次通信块足够大以打满链路带宽，又将临时缓冲显存上限锁定为常数，对超大模型训练更加高效。

---

### Slide 69 · ZeRO 显存碎片整理与复用

![Slide 69：ZeRO 按生命周期隔离长短期显存以减少碎片](/assets/slides/lec15-zero/slide-69.jpg)

**ZeRO：显存碎片整理**（ZeRO: Memory Defragmentation）：

- **显存碎片整理**（Memory Defragmentation，即 ZeRO-R 中的 $M_D$ 优化）：
  - **长生命周期显存**（Long-lived memory，如模型参数、优化器状态、激活检查点）：集中存放在一起（Store together），避免与短周期张量交错分配。
  - **短生命周期显存**（Short-lived memory，如前向/反向后立即丢弃的中间激活值）：独立管理并及时回收，防止在长生命周期对象之间留下无法复用的显存空洞。
- **进一步优化**：可借鉴 **LightSeq** 中的显存复用（memory reuse）技术进一步压缩动态显存峰值。

---

### Slide 70 · 降低 ZeRO DDP 通信开销：ZeRO++

![Slide 70：ZeRO++ 通过分块量化与节点内参数二级切分降低通信开销](/assets/slides/lec15-zero/slide-70.jpg)

**降低 ZeRO DDP 中的通信开销**（Reduce Communication in ZeRO DDP）：

- **前向参数广播分块量化**（qwZ）：在前向传播广播模型参数时，采用**分块量化**（block-wise quantization）技术将参数从 $\text{FP16} \rightarrow \text{INT8}$，通信量减半。
  - 具体采用**零点量化**（zeropoint quantization）。
- **反向梯度归约散射量化**（qgZ）：在反向传播执行 `ReduceScatter` 时应用量化，将梯度从 $\text{FP16} \rightarrow \text{INT8}$ 或 $\text{INT4}$。
- **更优的参数切分策略**（hpZ，分层参数切分）：在每个物理计算节点内部维护一套完整的模型参数副本（maintain a full set of parameters on each node），从而将反向传播中的高频参数 `AllGather` 限制在高速节点内互联（NVLink）中完成，避免昂贵的跨节点通信。
- **参考文献**：Wang et al., *ZeRO++: Extremely Efficient Collective Communication for Giant Model Training*, ICLR 2024.

---

### Slide 71 · ZeRO 显存基准测试

![Slide 71：ZeRO 在 7.5B、128B 与 1T 模型上的单卡理论显存占用基准表](/assets/slides/lec15-zero/slide-71.jpg)

**ZeRO 显存基准测试**（Memory Benchmarking of ZeRO）：

- **理论推算**：在单卡 32 GB 显存的 V100 集群上（最多 1024 张 V100 GPU）：
- **万亿级扩展能力**：支持使用 1024 张 V100 训练 **1 万亿（1 Trillion / 1000B）** 参数的模型（单卡模型状态显存仅 15.6 GB，可装入 32 GB 显存）。
- **无扩展上限**：数据并行 GPU 数量理论上没有上限，因此可支撑更大规模模型（There is no limit to the number of GPUs, so probably more）。

**表：不同优化阶段下的单设备显存消耗（单位：GB）**（Per-device memory consumption of different optimizations，加粗项表示首次可装入单张 32 GB V100 的配置）：

| DP 规模 | 7.5B 模型：$P_{os}$ | 7.5B 模型：$P_{os+g}$ | 7.5B 模型：$P_{os+g+p}$ | 128B 模型：$P_{os}$ | 128B 模型：$P_{os+g}$ | 128B 模型：$P_{os+g+p}$ | 1T 模型：$P_{os}$ | 1T 模型：$P_{os+g}$ | 1T 模型：$P_{os+g+p}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 120 | 120 | 120 | 2048 | 2048 | 2048 | 16000 | 16000 | 16000 |
| **4** | 52.5 | 41.3 | **30** | 896 | 704 | 512 | 7000 | 5500 | 4000 |
| **16** | 35.6 | **21.6** | 7.5 | 608 | 368 | 128 | 4750 | 2875 | 1000 |
| **64** | **31.4** | 16.6 | 1.88 | 536 | 284 | **32** | 4187 | 2218 | 250 |
| **256** | 30.4 | 15.4 | 0.47 | 518 | 263 | 8 | 4046 | 2054 | 62.5 |
| **1024** | 30.1 | 15.1 | 0.12 | 513 | 257 | 2 | 4011 | 2013 | **15.6** |

（注：$P_{os}$ 对应 ZeRO-1，$P_{os+g}$ 对应 ZeRO-2，$P_{os+g+p}$ 对应 ZeRO-3；表中假设混合精度下每参数总静态显存为 $16\text{ bytes}$，即 FP16 参数 2B + FP16 梯度 2B + FP32 权重/动量/方差 12B。）

---

### Slide 72 · ZeRO 训练性能基准

![Slide 72：ZeRO 训练 17B Turing-NLG 困惑度曲线及 1.5B-170B 吞吐与加速比基准图](/assets/slides/lec15-zero/slide-72.jpg)

**ZeRO 训练性能**（Training Performance of ZeRO）：

- **17B 模型实战**：成功训练 **17B 参数模型 Turing-NLG**（截至 2020 年 1 月全球最大语言模型），并在 WebText-103 基准上取得当时最优（SOTA）困惑度。
- **百亿至千亿级吞吐**：在 400 张 GPU 上训练 **100B 模型**，相比基线模型并行实现约 **10 倍**高吞吐加速，达到硬件理论峰值算力的 **30%**（Train a 100B model on 400 GPUs, achieving high throughput over baseline, ~10x, 30% of the theoretical peak）。

**图示详细解读**：

- **左图（验证集困惑度收敛曲线）**：横轴为训练迭代步数 `Iteration`（0 至 300,000），纵轴为 `Validation Perplexity`（8 至 14）。绿色曲线 `Model-ZeRO-17B` 全程明显低于黄色曲线 `Megatron-LM-8.3B`，在 300,000 步时困惑度降至 9 以下（约 8.7–8.8），优于 Megatron-LM-8.3B 的约 9.2–9.3。
- **右图（不同模型规模下的单卡吞吐与加速比）**：横轴为模型参数规模 `Model Size - Billion Parameters`（1.5B、8B、40B、60B、80B、100B、120B、140B、170B）；左纵轴为单卡吞吐量 `Throughput per GPU (Tflops)`（0 至 50），右纵轴为 `ZeRO Speed-up`（0 至 12 倍）。
  - 绿色圆点（`ZeRO`）在 8B–100B 范围内稳定维持在 35–39 Tflops/GPU 附近，在 100B 模型上逼近 **15 Pflops**（图中点划线）的集群总吞吐；
  - 橙色三角（`Baseline-MP`，节点内模型并行）仅支撑到 1.5B 与 8B，单卡吞吐约 23–26 Tflops；
  - 红色三角（`Baseline w. internode MP`，跨节点模型并行）在 40B–170B 区间由于跨节点通信瓶颈，单卡吞吐暴跌至 5 Tflops 以下（170B 时更接近 2 Tflops）；
  - 灰色柱状图（`ZeRO Speed-up`）显示在 40B–170B 规模下 ZeRO 相对基线获得 **6x 至 10x 以上**的显著训练加速（100B 处突破 10x）。

---

### Slide 73 · 3D 并行：结合 ZeRO、流水线并行与张量并行（架构视图）

![Slide 73：3D 并行架构图——数据并行 ZeRO、流水线并行与张量并行三维协同](/assets/slides/lec15-zero/slide-73.jpg)

**将 ZeRO 与流水线并行、张量并行相结合（3D 并行）**（Combining ZeRO with Pipeline Parallelism and Tensor Parallelism, 3D Parallelism）。

图示以一个 32 层网络部署在 32 张 GPU 上为例，直观展示三维正交并行划分：

- **流水线并行维度（横向，4 级流水）**：将 32 层网络顺序切分为 4 个阶段——`Pipeline Stage 0`（`Network Layers 0-7`）、`Pipeline Stage 1`（`Network Layers 8-15`）、`Pipeline Stage 2`（`Network Layers 16-23`）和 `Pipeline Stage 3`（`Network Layers 24-31`）。相邻阶段之间通过对应颜色的水平双向箭头传递前向激活与反向激活梯度。
- **张量/模型并行维度（每个 Stage 内部，4 路切分）**：每个流水线阶段内部将每一层的张量算子切分为 4 份：`MP-0`（紫色）、`MP-1`（绿色）、`MP-2`（橙色）、`MP-3`（蓝色），通常部署在同一节点的高速 NVLink 内以支撑高频 `AllReduce`。
- **数据并行 + ZeRO 维度（纵向，2 个数据并行副本）**：上下分别为 `Data Parallel Rank 0` 与 `Data Parallel Rank 1`。两个数据并行副本中处于相同 `(Pipeline Stage, MP)` 位置的对应 GPU 之间，通过标注 `ZeRO` 的竖直双向箭头进行优化器状态/梯度/参数的跨副本切分与通信同步。

---

### Slide 74 · 3D 并行：32 卡三维并行拓扑立方体视图

![Slide 74：32 张 GPU 构成的 3D 并行三维立方体拓扑视图](/assets/slides/lec15-zero/slide-74.jpg)

**将 ZeRO 与流水线并行、张量并行相结合（3D 并行）**（Combining ZeRO with Pipeline Parallelism and Tensor Parallelism, 3D Parallelism）。

图示将 32 张 GPU（`GPU 0` 至 `GPU 31`）抽象为一个 $2 \times 4 \times 4$ 的三维立方体阵列，明确标出三大并行轴向及其设备编号映射：

- **纵轴：ZeRO 数据并行**（ZeRO Data Parallel，大小 $= 2$）：上下两层构成数据并行组，例如前排对应配对为 `(GPU 0, GPU 4)`、`(GPU 8, GPU 12)`、`(GPU 16, GPU 20)`、`(GPU 24, GPU 28)`。
- **横轴：流水线并行**（Pipeline Parallel，大小 $= 4$）：从左向右依次跨越 4 个流水线阶段，例如顶层前排为 `GPU 0` $\rightarrow$ `GPU 8` $\rightarrow$ `GPU 16` $\rightarrow$ `GPU 24`，底层前排为 `GPU 4` $\rightarrow$ `GPU 12` $\rightarrow$ `GPU 20` $\rightarrow$ `GPU 28`。
- **纵深轴：模型并行/张量并行**（Model Parallel，大小 $= 4$）：沿深度方向由近及远排布的 4 张同色 GPU 构成一个张量并行通信组（如 `GPU 0, 1, 2, 3` 位于同一高速域内）。

---

### Slide 75 · 全讲总结

![Slide 75：ZeRO 显存优化核心思想与优缺点总结](/assets/slides/lec15-zero/slide-75.jpg)

**总结**（Summary）：

- **ZeRO**：降低分布式训练中的显存占用 $\rightarrow$ 得以训练规模显著更大的模型（reducing memory footprint in distributed training $\rightarrow$ enables training significantly larger models）。
- **核心思想**：切分优化器状态、梯度与模型参数（partition optimizer states, gradients, and parameters）。
- **优势**（Pros）：
  - 显著降低单卡显存占用（Lower memory usages significantly）。
  - 具备良好的可扩展性、灵活性且易于使用（Scalable, flexible, easy-to-use）。
- **劣势**（Cons）：
  - 部分阶段（尤其是 ZeRO Stage 3）会引入额外通信开销，其实际性能影响高度依赖底层互联基础设施（如 PCI-E 与 NVLink 带宽差异）（Some stages introduce extra communication overhead, depending on infrastructure: PCI-E / NVLink）。

---

### Slide 76 · 代码示例（DeepSpeed）

![Slide 76：DeepSpeed 实战代码示例链接](/assets/slides/lec15-zero/slide-76.jpg)

**代码示例**（Code Example）：

- 课程配套 DeepSpeed 实战 Notebook：[DeepSpeed-Example.ipynb](https://github.com/llmsystem/llmsys_code_examples/blob/main/deepspeed_example/DeepSpeed-Example.ipynb)

---

### Slide 77 · 课后推荐阅读

![Slide 77：下一讲模型量化相关推荐阅读论文列表](/assets/slides/lec15-zero/slide-77.jpg)

**下一讲预习阅读材料**（Reading for Next）：

- Markus Nagel, Marios Fournarakis, Rana Ali Amjad, Yelysei Bondarenko, Mart van Baalen, Tijmen Blankevoort. *A White Paper on Neural Network Quantization*. 2021.
- Hubara et al. *Improving Post Training Neural Quantization: Layer-wise Calibration and Integer Programming*. 2020.
- Dettmers et al. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. NeurIPS 2022.

---

### Slide 78 · 随堂测验（Quiz）

![Slide 78：随堂测验过渡页](/assets/slides/lec15-zero/slide-78.jpg)

**随堂测验**（Quiz）：本页为课堂互动测验环节过渡页，无正文题目文本。
