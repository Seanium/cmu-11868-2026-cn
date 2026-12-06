本讲为卡内基梅隆大学（CMU）11-868 Fall 2026《大语言模型系统》（LLM Systems）第 12 讲，由李磊（Lei Li）主讲，主题为**分布式数据并行训练**（Distributed Data Parallel Training）。讲义围绕大语言模型规模扩张背景下的多机多卡数据并行展开，依次剖析经典参数服务器（Parameter Server）架构、多 GPU 互联硬件与 NCCL 集合通信原语、单向环广播的切块流水线优化、基于 Ring AllReduce（Scatter-Reduce + AllGather）的去中心化梯度同步算法，以及 PyTorch DDP 通过梯度分桶（Gradient Bucketing）与异步反向通信重叠实现通信隐藏的底层 C++ Reducer 与分布式进程启动机制。

## 一、大规模模型训练概览与经典参数服务器（Slides 01–07）

### Slide 01 · 分布式数据并行训练（课程封面）

![Slide 01：分布式数据并行训练课程封面](/assets/slides/lec12-data-parallel/slide-01.jpg)

- **课程系列**：LLM Systems（大语言模型系统）
- **讲义标题**：Distributed Data Parallel Training（分布式数据并行训练）
- **主讲人**：Lei Li（李磊）
- **开课院系**：卡内基梅隆大学计算机科学学院语言技术研究所（Language Technologies Institute, School of Computer Science, Carnegie Mellon University）

---

### Slide 02 · 课程大纲

![Slide 02：本讲内容大纲](/assets/slides/lec12-data-parallel/slide-02.jpg)

本讲共包含四个核心部分（Outline）：

- **大规模模型训练概览**（Overview of large-scale model training）
- **多 GPU 通信**（Multi-GPU communication）
- **基于 AllReduce 的数据并行训练**（Data Parallel Training via AllReduce）
- **分布式数据并行训练：隐藏通信开销**（Distributed Data Parallel Training: hiding communication）

---

### Slide 03 · 大语言模型的参数规模演进

![Slide 03：2017 至 2026 年大语言模型参数规模演进散点图](/assets/slides/lec12-data-parallel/slide-03.jpg)

页面展示题为 **Scale of LLMs**（大语言模型规模）的对数坐标散点图：

- **横轴**：年份，范围从 2016 至 2026 年。
- **纵轴**：模型参数量 `size(B)`（单位：十亿参数，对数刻度，标注 `0`、`0`、`1`、`10`、`100`、`1,000`、`10,000`，其中底部两个 `0` 分别对应 $0.01\text{B}$ 与 $0.1\text{B}$ 量级的取整显示）。
- **代表性模型演进轨迹**：
  - 2017 年：**Transformer**（不足 $0.1\text{B}$）
  - 2018 年：**GPT1**（约 $0.1\text{B}$ 级）
  - 2019 年：**GPT2**（约 $1.5\text{B}$）
  - 2020 年：**GPT3**（$175\text{B}$）
  - 2021 年：**Gopher**（$280\text{B}$）
  - 2022 年：**PALM**（$540\text{B}$）
  - 2023 年：**GPT4**（逾 $1,000\text{B}$ / 万亿级）
  - 2024 年：**LLaMA3.1**（$405\text{B}$）、**DeepSeek-v3**（$671\text{B}$）
  - 2025 年：**Qwen3**（百亿至千亿级）、**Kimi K2**（约 $1,000\text{B}$ / 万亿级）
  - 2026 年：**DeepSeek-V4-Pro**（千亿至数万亿级）、**Kimi K3**（图右上角以红色大字特别标注 **2.8T**，即 $2.8$ 万亿参数）

---

### Slide 04 · 训练数据规模演进

![Slide 04：2017 至 2026 年大语言模型训练数据 Token 规模演进散点图](/assets/slides/lec12-data-parallel/slide-04.jpg)

页面展示题为 **Scale of Training Data**（训练数据规模）的对数坐标散点图：

- **横轴**：年份，范围从 2016 至 2026 年。
- **纵轴**：训练语料规模 `Tokens (B)`（单位：十亿 Token，对数刻度，从 `0`、`1`、`10`、`100`、`1,000`、`10,000` 至 `100,000`）。
- **代表性模型训练数据量演进轨迹**：
  - 2017 年：**Transformer**（不足 $1\text{B}$ Token）
  - 2018 年：**GPT1**（接近 $1\text{B}$ Token）
  - 2019 年：**GPT2**（约数十 B Token）
  - 2020 年：**GPT3**（约 $300\text{B}$ Token）
  - 2021 年：**Gopher**（约 $300\text{B}$ Token）
  - 2022 年：**PALM**（接近 $1,000\text{B}$ / 万亿级 Token）
  - 2023 年：**GPT4**（约 $13\text{T}$ / 万亿级以上 Token）
  - 2024 年：**DeepSeek-v3** 与 **LLaMA3.1**（均处于约 $15\text{T}$ Token 附近，数据点重合）
  - 2025 年：**Kimi K2**（约 $15\text{T}$ Token 级）、**Qwen3**（逾 $30\text{T}$ Token，图上方以红色字标注 **15T** 级别基准参考）
  - 2026 年：**DeepSeek-V4-Pro**（同样处于逾 $30\text{T}$ Token 的数万亿级规模）

---

### Slide 05 · 大规模分布式训练实例

![Slide 05：DeepSeek V3 与 LLaMA 3.1 大规模分布式预训练算力消耗对比](/assets/slides/lec12-data-parallel/slide-05.jpg)

**大规模分布式训练**（Large-scale Distribution Training）的两个典型工业级算力案例：

- **DeepSeek V3（671B 参数）预训练**（Pretraining for Deepseek V3 (671B)）：
  - 使用 `2,048` 张 H800 GPU
  - 持续训练 `2` 个月
  - 总计消耗 `266.4 万` H800 GPU 小时（`2.664 million H800 GPU hours`）
- **LLaMA 3.1（405B 参数）**（LLaMA 3.1 (405B)）：
  - 使用 `16,000` 张 H100 GPU
  - 总计消耗 `3,084 万` GPU 小时（`30.84 million GPU hours`）

---

### Slide 06 · 可扩展训练的并行策略分类

![Slide 06：按切分数据与切分模型划分的可扩展分布式训练策略树状图](/assets/slides/lec12-data-parallel/slide-06.jpg)

**可扩展训练策略**（Strategies for Scalable Training）的层次分类图将并行训练方法归纳为两大分支：

- **切分数据**（Partition the data）：每个计算节点保留完整模型副本，将训练数据分片并行处理。
  - **数据并行**（Data parallel）
  - **参数服务器**（Parameter server）
- **切分模型**（Partition the Model）：当单卡显存无法容纳整个模型或需进一步扩展规模时，将模型本身切分到多张卡上。
  - **流水线并行**（Pipeline parallel）
  - **张量并行**（Tensor parallel）
  - **专家并行**（Expert Parallel）

---

### Slide 07 · 经典分布式训练：参数服务器架构

![Slide 07：经典参数服务器架构的 5 步执行流程图](/assets/slides/lec12-data-parallel/slide-07.jpg)

**经典分布式训练：参数服务器**（Classical Distributed Training: Parameter Server）架构图由左侧数据集（`Data`）、上方四个工作节点（`worker`）、中部蓝色推送通道以及底部的**参数服务器**（`Parameter server`）组成。每个工作节点保存一份神经网络模型副本，完整迭代包含 5 个编号步骤：

1. **步骤 1（pull，拉取参数）**：右侧双线箭头从底部的 `Parameter server` 指向各工作节点中的模型，各 `worker` 从参数服务器拉取最新全局模型参数。
2. **步骤 2（partition，数据切分）**：左侧双线箭头将全局数据集 `Data` 切分（`partition`）成若干分片，分别分发至各个 `worker` 的本地数据分片中。
3. **步骤 3（计算本地梯度 `local grad`）**：四个 `worker` 各自基于当前模型副本与本地数据分片独立执行前向与反向传播，产出各自的本地梯度 `local grad`。
4. **步骤 4（push，工作节点推送至服务器）**：四个 `worker` 将各自的 `local grad` 向下推送（`push (worker to server)`）汇入参数服务器。
5. **步骤 5（聚合梯度并更新参数）**：底部的 `Parameter server` 汇总所有工作节点发来的梯度并执行参数更新（`aggregate grads, update parameters`），随后进入下一轮的步骤 1（`pull`）。

---

## 二、多 GPU 通信与 NCCL 集合原语（Slides 08–33）

### Slide 08 · 大纲导航：多 GPU 通信

![Slide 08：大纲切换至第二部分多 GPU 通信](/assets/slides/lec12-data-parallel/slide-08.jpg)

大纲指示箭头移至第二项：

- 大规模模型训练概览（Overview of large-scale model training）
- **→ 多 GPU 通信**（Multi-GPU communication）
- 基于 AllReduce 的数据并行训练（Data Parallel Training via AllReduce）
- 分布式数据并行训练：隐藏通信开销（Distributed Data Parallel Training: hiding communication）

---

### Slide 09 · 多 GPU 通信与 NCCL 概述

![Slide 09：多 GPU 通信需求与 NCCL 核心特性](/assets/slides/lec12-data-parallel/slide-09.jpg)

**多 GPU 通信**（Multi-GPU Communication）的核心定位与软件库基础：

- 大语言模型训练过程中传递梯度所必需的基础能力（Required for passing gradients in LLM training）。
- **NCCL**（Nvidia Collective Communication Library，NVIDIA 集合通信库）：
  - 提供跨 GPU 通信的编程接口（provides inter-GPU communication APIs）。
  - 同时支持**集合通信**原语与**点对点发送/接收**原语（both collective and point-to-point send/receive primitives）。
  - 支持多种底层互联技术（supports various of interconnect technologies）：
    - **PCIe**
    - **NVLink**
    - **InfiniBand**
    - **IP sockets**（基于 IP 套接字的网络通信）
  - 所有通信操作均绑定到特定的 **CUDA 流**（Operations are tied to a CUDA stream）。

---

### Slide 10 · 基于 PCIe 的典型 GPU 服务器拓扑

![Slide 10：双路 CPU 与 8 张 PCIe Gen5 x16 GPU 的服务器互联拓扑图](/assets/slides/lec12-data-parallel/slide-10.jpg)

**GPU 服务器**（GPU Server）的经典 PCIe 互联硬件拓扑结构如下：

- **双路 CPU 互联**：顶部左右各有一颗 `CPU`，两颗 CPU 之间通过 `2+1 xGMI` 总线直连；每颗 CPU 外侧各连接一张 `PCIe x16` 接口扩展卡（如网卡）。
- **PCIe GPU 挂载**：每颗 CPU 下方各挂载 `4` 张双宽 GPU（`4x PCIe Gen5 x16 double width GPUs`），整台服务器共配置 `8` 张 GPU。
- **带宽特性**：`PCIe Gen5` 提供 `128 GB/s` 双向总带宽，即单向各 `64 GB/s`（`PCIe Gen5 provides 128GB/s bidirectional bandwidth (64GB/s ea)`）。在这种树状拓扑下，跨 CPU 插槽的 GPU 间通信必须经过 PCIe 根复合体与 CPU 间总线，易形成带宽瓶颈。

---

### Slide 11 · 配备 NVSwitch 的 GPU 服务器拓扑

![Slide 11：配备 8 张 H100 与 4 颗 NVSwitch 的全互联 GPU 服务器架构图](/assets/slides/lec12-data-parallel/slide-11.jpg)

**配备 NVSwitch 的 GPU 架构**（GPU with NVSwitch）展示了典型的 8 卡 H100 服务器（如 DGX H100）全互联拓扑：

- **左侧硬件架构图自上而下**：
  - **顶层 CPU**：2 颗 `CPU` 互连，每颗 CPU 下行分出 4 条链路连接至蓝色网卡/交换芯片模块。
  - **网络与 PCIe 交换层**：共 `8` 颗蓝色 `CX7 HCA/NIC w/ PCIe Switch`（ConnectX-7 主机通道适配器/网卡及 PCIe 交换芯片），每颗垂直对接下方 `1` 张绿色 `H100` GPU，同时外接紫色 `OSFP` 光模块端口用于跨节点通信。
  - **GPU 计算层**：`8` 张绿色 `H100` GPU 并排部署。
  - **NVSwitch 交换层**：下方配置 `4` 颗深绿色 `NVSwitch` 芯片，上方 `8` 张 `H100` GPU 均与全部 `4` 颗 `NVSwitch` 呈绿色全连接交叉布线，底部延伸出多组紫色 `OSFP` 外部高速互连接口。
- **右侧核心带宽与通信能力说明**：
  - **NVLink** 为单卡提供 `900 GB/s` 聚合带宽（NVLink provides 900GB/s in aggregated bandwidth）。
  - **NVSwitch** 提供无阻塞的**全对全通信**能力（NVSwitch provides all-to-all communication）。

---

### Slide 12 · NCCL 核心集合通信原语列表

![Slide 12：NCCL 五大核心集合通信原语清单](/assets/slides/lec12-data-parallel/slide-12.jpg)

**NCCL 原语**（NCCL Primitives）主要包括以下五种集合通信操作：

- **Broadcast**（广播）
- **Reduce**（规约）
- **ReduceScatter**（规约散射）
- **AllGather**（全收集）
- **AllReduce**（全规约）

---

### Slide 13 · Broadcast（广播）原语

![Slide 13：NCCL Broadcast 数据流示意图与 C API 函数签名](/assets/slides/lec12-data-parallel/slide-13.jpg)

**Broadcast**（广播）定义与图示说明：

- **语义**：广播操作将根进程（`root rank`）上包含 $N$ 个元素的缓冲区复制到所有进程/设备（`all ranks (devices)`）。
- **图示说明**：左侧 4 个进程（`rank 0` 至 `rank 3`）中仅 `rank 2 (root)` 持有输入缓冲区 `in`；经 `Broadcast` 操作后，右侧 `rank 0`、`rank 1`、`rank 2`、`rank 3` 均获得完全相同的输出缓冲区 `out`，满足 $\text{out}[i] = \text{in}[i]$。
- **NCCL C API 签名**：

```c
ncclResult_t ncclBroadcast(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    int root,
    ncclComm_t comm,
    cudaStream_t stream
);
```

---

### Slide 14 · Reduce（规约）原语

![Slide 14：NCCL Reduce 数据流示意图与 C API 函数签名](/assets/slides/lec12-data-parallel/slide-14.jpg)

**Reduce**（规约）定义与图示说明：

- **语义**：跨所有设备计算规约操作（如最大值 `max`、最小值 `min`、求和 `sum`），并将结果写入指定的单个目标进程/设备（`root`）。
- **图示说明**：左侧 `rank 0` 至 `rank 3` 分别持有不同颜色的输入缓冲区 `in0`（蓝）、`in1`（红）、`in2`（绿）、`in3`（黄）；经 `Reduce` 后，仅右侧 `rank 2 (root)` 写入规约输出 `out`，满足 $\text{out}[i] = \sum_X \text{in}_X[i]$（图中写作 `out[i] = sum(inX[i])`）。
- **NCCL C API 签名**：

```c
ncclResult_t ncclReduce(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    ncclRedOp_t op,
    int root,
    ncclComm_t comm,
    cudaStream_t stream
);
```

---

### Slide 15 · AllReduce（全规约）原语

![Slide 15：NCCL AllReduce 数据流示意图与 C API 函数签名](/assets/slides/lec12-data-parallel/slide-15.jpg)

**AllReduce（= Reduce & Broadcast）** 定义与图示说明：

- **语义**：跨所有设备执行规约计算（`sum`、`min`、`max` 等），并将最终规约结果写入**每一个进程**（every rank）的接收缓冲区中。从逻辑效果上看，等价于先执行一次 `Reduce` 再执行一次 `Broadcast`。
- **图示说明**：左侧 `rank 0` 至 `rank 3` 分别持有 `in0`、`in1`、`in2`、`in3`；经 `AllReduce` 后，右侧全部 4 个 rank 均得到相同的完整规约输出 `out`，满足 $\text{out}[i] = \sum_X \text{in}_X[i]$（图中写作 `out[i] = sum(inX[i])`）。
- **NCCL C API 签名**（注意与 `ncclReduce` 相比不再需要 `root` 参数）：

```c
ncclResult_t ncclAllReduce(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    ncclRedOp_t op,
    ncclComm_t comm,
    cudaStream_t stream
);
```

---

### Slide 16 · ReduceScatter（规约散射）原语

![Slide 16：NCCL ReduceScatter 数据流示意图与 C API 函数签名](/assets/slides/lec12-data-parallel/slide-16.jpg)

**ReduceScatter**（规约散射）定义与图示说明：

- **语义**：跨所有设备执行规约运算（`sum`、`min`、`max` 等），并将规约结果切分为不同分片、分别**散射**（scattered）写入各个 rank 的接收缓冲区中。
- **图示说明**：左侧每个 rank 的输入缓冲区（`in0` 至 `in3`）按虚线均分为 4 个连续分块；经 `ReduceScatter` 后，右侧 `rank 0` 仅保留第 0 块的规约结果 `out0`，`rank 1` 仅保留第 1 块的规约结果 `out1`，`rank 2` 保留 `out2`，`rank 3` 保留 `out3`。对任意进程 $Y$ 的输出元素满足 $\text{out}_Y[i] = \sum_X \text{in}_X[Y \cdot \text{count} + i]$（图中写作 `outY[i] = sum(inX[Y*count+i])`）。
- **NCCL C API 签名**（其中 `recvcount` 为每个 rank 接收分片的元素数量）：

```c
ncclResult_t ncclReduceScatter(
    const void* sendbuff,
    void* recvbuff,
    size_t recvcount,
    ncclDataType_t datatype,
    ncclRedOp_t op,
    ncclComm_t comm,
    cudaStream_t stream
);
```

---

### Slide 17 · AllGather（全收集）原语与 AllReduce 分解恒等式

![Slide 17：NCCL AllGather 数据流示意图、API 签名与 AllReduce 分解关系](/assets/slides/lec12-data-parallel/slide-17.jpg)

**AllGather**（全收集）定义与图示说明：

- **语义**：从 $k$ 个 rank 上各自收集 $N$ 个数值，拼接成总大小为 $k \times N$ 的完整输出，并将该拼接结果分发给所有 rank（设备）。
- **图示说明**：左侧 `rank 0` 至 `rank 3` 各自持有单个分片 `in0`（蓝）、`in1`（红）、`in2`（绿）、`in3`（黄）；经 `AllGather` 后，右侧全部 4 个 rank 都获得由 4 种颜色分片依次拼接而成的完整缓冲区 `out`，满足 $\text{out}[Y \cdot \text{count} + i] = \text{in}_Y[i]$（图中写作 `out[Y*count+i] = inY[i]`）。
- **NCCL C API 签名**（其中 `sendcount` 为每个 rank 发送分片的元素数量）：

```c
ncclResult_t ncclAllGather(
    const void* sendbuff,
    void* recvbuff,
    size_t sendcount,
    ncclDataType_t datatype,
    ncclComm_t comm,
    cudaStream_t stream
);
```

- **核心分解恒等式**（页面底部强调）：
  $$\text{AllReduce} = \text{ReduceScatter} \ \& \ \text{AllGather}$$
  即将一次全规约分解为“先规约散射、再全收集”两个阶段，这正是高效 Ring AllReduce 算法的理论基石。

---

### Slide 18 · CUDA 中 NCCL 支持的数据指针类型

![Slide 18：NCCL 通信缓冲区支持的 CUDA 数据指针类型](/assets/slides/lec12-data-parallel/slide-18.jpg)

**CUDA 中的数据指针**（Data Pointers in CUDA）——传入 NCCL 通信原语的 `sendbuff` / `recvbuff` 可以指向以下三类内存：

- 位于当前 CUDA 设备本地的**设备显存**（device memory local to the CUDA device）。
- 通过 `cudaHostRegister` 注册或通过 `cudaGetDevicePointer` 映射得到的**主机内存**（host memory registered using `cudaHostRegister` or `cudaGetDevicePointer`）。
- **托管内存与统一内存**（managed and unified memory）。

---

### Slide 19 · NCCL 点对点通信接口

![Slide 19：NCCL Group 包装的点对点 Send 与 Recv 调用方式](/assets/slides/lec12-data-parallel/slide-19.jpg)

**点对点通信**（Point-to-Point Communication）需使用 NCCL 组调用接口（`ncclGroupStart` / `ncclGroupEnd`）将发送与接收操作打包发起，以避免双向收发死锁并合并调度开销：

```c
ncclGroupStart();
ncclSend(sendbuff, sendcount, sendtype, peer, comm, stream);
ncclRecv(recvbuff, recvcount, recvtype, peer, comm, stream);
ncclGroupEnd();
```

---

### Slide 20 · Broadcast 与 Reduce 的底层环形拓扑实现

![Slide 20：NCCL 在双路 PCIe 8 卡服务器上构建逻辑环路的示意图](/assets/slides/lec12-data-parallel/slide-20.jpg)

**Broadcast 与 Reduce 是如何实现的？**（How Broadcast/Reduce is Implemented?）

- **核心机制**：NCCL 使用**环形拓扑**（rings）在所有 GPU 之间搬运数据并执行广播与规约操作（NCCL uses rings to move data across all GPUs and perform broadcast/reductions）。
- **图示解析**：图示一台双路 `CPU`（蓝色方块）、双 `PCI` 交换总线（灰色横条）挂载共 8 张绿色 `GPU` 的服务器。红色闭合折线依次串联左侧 4 张 GPU → 经左侧 PCI 与 CPU 跨越 CPU 间互联 → 穿过右侧 CPU 与 PCI 依次串联右侧 4 张 GPU，再沿上行通道返回左侧，构成一条覆盖全部 8 卡的**逻辑环路**（Logical Ring），确保每条物理链路在环形传递中仅承担均衡且无冲突的流量。

---

### Slide 21 · 单向环广播（朴素版）：初始状态

![Slide 21：单向环广播朴素实现初始状态（仅 GPU0 持有数据）](/assets/slides/lec12-data-parallel/slide-21.jpg)

**单向环广播**（Broadcast with unidirectional ring）——朴素整块传输分析的初始状态：

- **集群规模与符号定义**：共 $K = 4$ 张 GPU（`GPU0`、`GPU1`、`GPU2`、`GPU3`）组成单向环。
  - $N$：待传输的数据总字节数（`N = bytes to transfer`）。
  - $B$：相邻 GPU 之间的单向链路带宽（`B = bandwidth`）。
- **初始状态**：只有 `GPU0`（绿色填满）持有完整的 $N$ 字节数据；`GPU1`、`GPU2`、`GPU3`（灰白矩形）均为空。

---

### Slide 22 · 单向环广播（朴素版）：第 1 步

![Slide 22：单向环广播朴素实现第 1 步（GPU0 整块发送至 GPU1）](/assets/slides/lec12-data-parallel/slide-22.jpg)

- **动作**：`GPU0`（紫色高亮边框）将全部 $N$ 字节数据一次性发送给下游的 `GPU1`，`GPU1` 变为绿色填满状态。
- **本步耗时**：$\text{Step 1}: t = N / B$。
- **参数回顾**：$N = \text{bytes to transfer}$，$B = \text{bandwidth}$。

---

### Slide 23 · 单向环广播（朴素版）：第 2 步

![Slide 23：单向环广播朴素实现第 2 步（GPU1 整块发送至 GPU2）](/assets/slides/lec12-data-parallel/slide-23.jpg)

- **动作**：`GPU1` 完整接收后（紫色高亮边框），再将全部 $N$ 字节数据转发给 `GPU2`，`GPU2` 变为绿色填满状态。
- **累计步数与耗时**：
  - $\text{Step 1}: t = N / B$
  - $\text{Step 2}: t = N / B$
- **参数回顾**：$N = \text{bytes to transfer}$，$B = \text{bandwidth}$。

---

### Slide 24 · 单向环广播（朴素版）：第 3 步与总耗时分析

![Slide 24：单向环广播朴素实现第 3 步及总耗时 (K-1)N/B](/assets/slides/lec12-data-parallel/slide-24.jpg)

- **动作**：`GPU2`（紫色高亮边框）将全部 $N$ 字节数据转发给 `GPU3`，全部 4 张 GPU 均完成数据接收。
- **逐步与总耗时计算**：
  - $\text{Step 1}: t = N / B$
  - $\text{Step 2}: t = N / B$
  - $\text{Step 3}: t = N / B$
  - 推广至 $K$ 张 GPU 时，总耗时为：
    $$\text{total time} = (K - 1)\frac{N}{B}$$
- **性能缺陷**：总延迟随 GPU 数量 $K$ 线性膨胀；在每一步中，仅有 1 条环路链路处于工作状态，其余 $K - 2$ 条链路完全闲置。

---

### Slide 25 · 单向环广播（切块流水线版）：初始状态

![Slide 25：单向环广播切块流水线优化的初始状态](/assets/slides/lec12-data-parallel/slide-25.jpg)

针对朴素单向环链路利用率极低的问题，重新回到 `GPU0` 持有完整 $N$ 字节数据、`GPU1` 至 `GPU3` 为空的初始状态，引入**消息切块与流水线传输**（pipelining / batching）优化方案。

- 符号定义不变：$N = \text{bytes to transfer}$，$B = \text{bandwidth}$。

---

### Slide 26 · 单向环广播（切块流水线版）：第 1 步

![Slide 26：将数据切分为 S 块后第 1 步（GPU0 发送第 1 块至 GPU1）](/assets/slides/lec12-data-parallel/slide-26.jpg)

- **核心策略**：**将数据切分为 $S$ 条消息分块**（`break data into S messages`），每块大小为 $N / S$ 字节。
- **第 1 步动作**：`GPU0` 将最顶部的第 1 个分块（紫色方框高亮）发送至 `GPU1`，`GPU1` 顶部填入第 1 块绿色数据。
- **本步耗时**：$\text{Step 1}: t = \frac{N}{SB}$。

---

### Slide 27 · 单向环广播（切块流水线版）：第 2 步

![Slide 27：切块流水线第 2 步（GPU0 发第 2 块的同时 GPU1 转发第 1 块）](/assets/slides/lec12-data-parallel/slide-27.jpg)

- **第 2 步动作（双链路并行）**：
  - `GPU1` 立即将刚收到的第 1 个分块转发给 `GPU2`；
  - 与此同时，`GPU0` 并行将第 2 个分块发送给 `GPU1`。
- **当前进度**：`GPU1` 已收到前 2 块，`GPU2` 已收到第 1 块。
- **耗时记录**：
  - $\text{Step 1}: t = N / SB$
  - $\text{Step 2}: t = N / SB$

---

### Slide 28 · 单向环广播（切块流水线版）：第 3 步

![Slide 28：切块流水线第 3 步（全部 3 条链路满载并行传输）](/assets/slides/lec12-data-parallel/slide-28.jpg)

- **第 3 步动作（全链路满载）**：三条单向链路同时工作——`GPU2` 将第 1 块发往 `GPU3`，`GPU1` 将第 2 块发往 `GPU2`，`GPU0` 将第 3 块发往 `GPU1`。
- **当前进度**：`GPU1` 收到前 3 块，`GPU2` 收到前 2 块，`GPU3` 收到第 1 块，流水线完全填满。
- **耗时记录**：
  - $\text{Step 1}: t = N / SB$
  - $\text{Step 2}: t = N / SB$
  - $\text{Step 3}: t = N / SB$

---

### Slide 29 · 单向环广播（切块流水线版）：第 4 步

![Slide 29：切块流水线第 4 步（稳态流水推进）](/assets/slides/lec12-data-parallel/slide-29.jpg)

- **第 4 步动作（稳态推进）**：`GPU2` 将第 2 块发往 `GPU3`，`GPU1` 将第 3 块发往 `GPU2`，`GPU0` 将第 4 块发往 `GPU1`。
- **当前进度**：`GPU1` 收到前 4 块，`GPU2` 收到前 3 块，`GPU3` 收到前 2 块。
- **耗时记录**：
  - $\text{Step 1}: t = N / SB$
  - $\text{Step 2}: t = N / SB$
  - $\text{Step 3}: t = N / SB$
  - $\text{Step 4}: t = N / SB$

---

### Slide 30 · 单向环广播（切块流水线版）：完成状态与渐近最优复杂度

![Slide 30：切块流水线广播完成状态及总耗时公式 (K-2+S)N/(SB) 约等于 N/B](/assets/slides/lec12-data-parallel/slide-30.jpg)

- **完成状态**：流水线持续推进直至第 $S$ 个分块抵达 `GPU3`，所有 4 张 GPU 均被绿色填满，广播完毕。
- **总步数与总耗时推导**：
  - 首块从 `GPU0` 到达 `GPU3` 需 $K - 1$ 步，此后每步均有 1 块到达 `GPU3`，剩余 $S - 1$ 块还需 $S - 1$ 步；
  - 幻灯片给出总步数表达式为 $(K - 2 + S)$ 步（注：在 $K$ 卡单向链/环模型中严格步数为 $(K - 1) + (S - 1) = K - 2 + S$ 步！完全精确！），每步耗时 $\frac{N}{SB}$，故总时间为：
    $$\text{total time} = (K - 2 + S)\frac{N}{SB} = \left(1 + \frac{K - 2}{S}\right)\frac{N}{B} \approx \frac{N}{B}$$
- **核心结论**：当切块数 $S \gg K$ 时，广播总耗时趋近于单卡发送下界 $N / B$，几乎**与 GPU 数量 $K$ 无关**（带宽最优）。

---

### Slide 31 · NCCL 多设备通信完整代码示例

![Slide 31：单进程管理多张 GPU 初始化 NCCL、执行 AllReduce 与流同步的 C++ 示例](/assets/slides/lec12-data-parallel/slide-31.jpg)

**示例**（Example）展示了单个线程/进程管理多张 GPU（`nDev` 张设备）时，使用 `ncclGroupStart` / `ncclGroupEnd` 初始化通信域、发起 `ncclAllReduce` 并在 CUDA 流上同步的标准 C++ 代码流程：

```cpp
// initializing NCCL, group API is required around ncclCommInitRank as it is
// called across multiple GPUs in each thread/process
NCCLCHECK(ncclGroupStart());
for (int i = 0; i < nDev; i++) {
  CUDACHECK(cudaSetDevice(localRank * nDev + i));
  NCCLCHECK(ncclCommInitRank(comms + i, nRanks * nDev, id, myRank * nDev + i));
}
NCCLCHECK(ncclGroupEnd());

// calling NCCL communication API. Group API is required when using
// multiple devices per thread/process
NCCLCHECK(ncclGroupStart());
for (int i = 0; i < nDev; i++)
  NCCLCHECK(ncclAllReduce((const void*)sendbuff[i], (void*)recvbuff[i], size, ncclFloat, ncclSum, comms[i], s[i]));
NCCLCHECK(ncclGroupEnd());

// synchronizing on CUDA stream to complete NCCL communication
for (int i = 0; i < nDev; i++)
  CUDACHECK(cudaStreamSynchronize(s[i]));
```

（注：原幻灯片排版中第一段 `NCCLCHECK(ncclGroupStart());` 与注释第二行处于同一视觉行，此处按合法 C++ 语法独立成行展示。）

---

### Slide 32 · 用 NCCL 原语映射经典参数服务器架构

![Slide 32：在参数服务器架构中分别用 ncclReduce 与 ncclBroadcast 标注 Push 与 Pull](/assets/slides/lec12-data-parallel/slide-32.jpg)

在 Slide 07 的参数服务器架构图基础上，用红色标注明确对应底层的 NCCL 集合通信原语：

- **步骤 4（`push (worker to server)`）** $\longrightarrow$ **`ncclReduce`**：全部工作节点将各自的 `local grad` 规约求和并发送至作为 `root` 的参数服务器。
- **步骤 1（`pull`）** $\longrightarrow$ **`ncclBroadcast`**：参数服务器完成步骤 5（`aggregate grads, update parameters`）后，作为 `root` 将更新后的全局参数广播给全部工作节点。

---

### Slide 33 · 使用 NCCL 实现参数服务器的通信与同步剖析

![Slide 33：使用 NCCL 实现参数服务器的 Pull、Push 与同步瓶颈分析](/assets/slides/lec12-data-parallel/slide-33.jpg)

**使用 NCCL 实现参数服务器**（Implementing Parameter Server using NCCL）的操作映射与同步代价：

- **拉取参数（Pull）**：**`ncclBroadcast`**
  - 参数服务器将最新模型参数发送给所有工作节点（Parameter server to send parameters to all workers）。
- **推送梯度（Push）**：**`ncclReduce`**
  - 各工作节点将本地梯度发送至参数服务器并求和（workers send grads to server and sum）。
- **同步开销**（Synchronization）：
  - 所有工作节点必须等待参数服务器广播发完参数（workers need to wait for server to send param）。
  - 参数服务器必须等待全部 $N$ 个工作节点将梯度发送完毕（server need to wait for work to send grad * N）。

---

## 三、基于 AllReduce 的数据并行训练与 Ring AllReduce 算法（Slides 34–49）

### Slide 34 · 大纲导航：基于 AllReduce 的数据并行训练

![Slide 34：大纲切换至第三部分基于 AllReduce 的数据并行训练](/assets/slides/lec12-data-parallel/slide-34.jpg)

大纲指示箭头移至第三项：

- 大规模模型训练概览（Overview of large-scale model training）
- 多 GPU 通信（Multi-GPU communication）
- **→ 基于 AllReduce 的数据并行训练**（Data Parallel Training via AllReduce）
- 分布式数据并行训练：隐藏通信开销（Distributed Data Parallel Training: hiding communication）

---

### Slide 35 · 基于 AllReduce 的数据并行训练流程

![Slide 35：去中心化 AllReduce 数据并行训练的 4 步执行流程图](/assets/slides/lec12-data-parallel/slide-35.jpg)

**数据并行训练**（Data Parallel Training）彻底移除了中心化的参数服务器，四个对称的工作节点（`worker`）均持有完整模型副本，单步训练简化为 4 个步骤：

1. **步骤 1（partition，数据切分）**：左侧全局数据集 `Data` 经双线箭头切分并分配给 4 个工作节点的本地数据分片。
2. **步骤 2（计算本地梯度 `local grad`）**：各 `worker` 独立使用当前模型副本与本地数据分片完成前向与反向计算，得到各自的 `local grad`。
3. **步骤 3（AllReduce 计算平均梯度）**：跨越全部 4 个工作节点的蓝色集合通信层执行 **`AllReduce (compute average grad)`**，使每个 `worker` 都获得所有节点梯度的平均值。
4. **步骤 4（本地参数更新 `param update`）**：每个 `worker` 利用完全一致的平均梯度，在本地独立执行优化器参数更新（`param update`），从而无需再广播参数即可保持所有副本参数严格同步。

---

### Slide 36 · 如何同步梯度：朴素 All-Reduce 方案

![Slide 36：四个工作节点全连接两两交换梯度的朴素 All-Reduce 示意图](/assets/slides/lec12-data-parallel/slide-36.jpg)

**如何同步梯度？**（How to Synchronize Gradients?）——**朴素全规约**（Naïve all-reduce）：

- **图示解析**：四个蓝色方框分别代表 `Worker A`、`Worker B`、`Worker C`、`Worker D`，各自持有一个包含 4 个梯度元素的向量：
  - `Worker A`：`[17, 11, 1, 9]`
  - `Worker B`：`[5, 13, 23, 14]`
  - `Worker C`：`[3, 6, 10, 8]`
  - `Worker D`：`[12, 7, 2, 12]`
- **通信模式与瓶颈**：图中任意两个 Worker 之间均存在双向箭头（全连接网格，共 $\binom{4}{2} = 6$ 条双向边）。在朴素全规约中，每个节点需将完整梯度向量发送给其余所有 $K - 1$ 个节点并在本地求和，总通信连接数呈 $O(K^2)$ 增长，单节点带宽压力随卡数线性恶化，无法扩展至大规模集群。

---

### Slide 37 · Ring AllReduce 演示：初始状态

![Slide 37：Ring AllReduce 初始状态（4 个工作节点按顺时针成环，各自持有 4 个分块）](/assets/slides/lec12-data-parallel/slide-37.jpg)

**Ring AllReduce** 算法通过 4 个组成顺时针单向逻辑环的工作节点演示（`worker 0` $\to$ `worker 1` $\to$ `worker 2` $\to$ `worker 3` $\to$ `worker 0`）。每个节点的梯度数组均被切分为 $K = 4$ 个等长分块（索引 0、1、2、3）：

| 工作节点 | 分块 0 | 分块 1 | 分块 2 | 分块 3 |
| :--- | :---: | :---: | :---: | :---: |
| `worker 0` | `a0` | `a1` | `a2` | `a3` |
| `worker 1` | `b0` | `b1` | `b2` | `b3` |
| `worker 2` | `c0` | `c1` | `c2` | `c3` |
| `worker 3` | `d0` | `d1` | `d2` | `d3` |

---

### Slide 38 · Ring AllReduce（Scatter-Reduce 第 1 轮）：发送阶段

![Slide 38：Scatter-Reduce 第 1 轮发送阶段，每个节点沿环发送各自对应的 1 个分块](/assets/slides/lec12-data-parallel/slide-38.jpg)

进入 **Scatter-Reduce**（规约散射）阶段第 1 轮，4 个工作节点**同时**向下游邻居发送 1 个数据分块：

- `worker 0` $\xrightarrow{\text{a0}}$ `worker 1`（发送分块 0）
- `worker 1` $\xrightarrow{\text{b1}}$ `worker 2`（发送分块 1）
- `worker 2` $\xrightarrow{\text{c2}}$ `worker 3`（发送分块 2）
- `worker 3` $\xrightarrow{\text{d3}}$ `worker 0`（发送分块 3）

---

### Slide 39 · Ring AllReduce（Scatter-Reduce 第 1 轮）：本地累加后状态

![Slide 39：Scatter-Reduce 第 1 轮完成后各节点对应分块实现两项求和](/assets/slides/lec12-data-parallel/slide-39.jpg)

每个工作节点收到上游发来的分块后，将其与本地相同索引位置的分块相加，更新后各节点数组状态如下：

| 工作节点 | 分块 0 | 分块 1 | 分块 2 | 分块 3 |
| :--- | :---: | :---: | :---: | :---: |
| `worker 0` | `a0` | `a1` | `a2` | **`a3+d3`** |
| `worker 1` | **`a0+b0`** | `b1` | `b2` | `b3` |
| `worker 2` | `c0` | **`b1+c1`** | `c2` | `c3` |
| `worker 3` | `d0` | `d1` | **`d2+c2`** | `d3` |

---

### Slide 40 · Ring AllReduce（Scatter-Reduce 第 2 轮）：发送阶段

![Slide 40：Scatter-Reduce 第 2 轮发送阶段，各节点转发上一轮累加得到的部分和](/assets/slides/lec12-data-parallel/slide-40.jpg)

进入 **Scatter-Reduce** 第 2 轮，每个节点将上一轮刚刚完成累加的部分和分块继续沿顺时针方向发送给下游：

- `worker 0` $\xrightarrow{\text{a3+d3}}$ `worker 1`（发送分块 3）
- `worker 1` $\xrightarrow{\text{a0+b0}}$ `worker 2`（发送分块 0）
- `worker 2` $\xrightarrow{\text{b1+c1}}$ `worker 3`（发送分块 1）
- `worker 3` $\xrightarrow{\text{c2+d2}}$ `worker 0`（发送分块 2）

---

### Slide 41 · Ring AllReduce（Scatter-Reduce 第 2 轮）：本地累加后状态

![Slide 41：Scatter-Reduce 第 2 轮完成后各节点对应分块实现三项求和](/assets/slides/lec12-data-parallel/slide-41.jpg)

各节点将收到的两项部分和与本地同位置分块再次累加，得到三项部分和：

| 工作节点 | 分块 0 | 分块 1 | 分块 2 | 分块 3 |
| :--- | :---: | :---: | :---: | :---: |
| `worker 0` | `a0` | `a1` | **`a2+c2+d2`** | `a3+d3` |
| `worker 1` | `a0+b0` | `b1` | `b2` | **`a3+b3+d3`** |
| `worker 2` | **`a0+b0+c0`** | `b1+c1` | `c2` | `c3` |
| `worker 3` | `d0` | **`b1+c1+d1`** | `c2+d2` | `d3` |

---

### Slide 42 · Ring AllReduce（Scatter-Reduce 第 3 轮）：发送阶段

![Slide 42：Scatter-Reduce 第 3 轮发送阶段，各节点转发三项部分和](/assets/slides/lec12-data-parallel/slide-42.jpg)

进入 **Scatter-Reduce** 第 3 轮（即第 $K - 1 = 3$ 轮，也是规约散射的最后一轮），各节点沿环发送上一步得到的三项部分和：

- `worker 0` $\xrightarrow{\text{a2+c2+d2}}$ `worker 1`（发送分块 2）
- `worker 1` $\xrightarrow{\text{a3+b3+d3}}$ `worker 2`（发送分块 3）
- `worker 2` $\xrightarrow{\text{a0+b0+c0}}$ `worker 3`（发送分块 0）
- `worker 3` $\xrightarrow{\text{b1+c1+d1}}$ `worker 0`（发送分块 1）

---

### Slide 43 · Ring AllReduce（Scatter-Reduce 第 3 轮）：完成全部四项规约

![Slide 43：Scatter-Reduce 第 3 轮本地累加后每个节点各拥有 1 个完整全局规约分块](/assets/slides/lec12-data-parallel/slide-43.jpg)

完成第 3 轮累加后，4 个工作节点各自在互不重叠的一个分块位置上集齐了全部 4 份梯度的完整总和：

| 工作节点 | 分块 0 | 分块 1 | 分块 2 | 分块 3 |
| :--- | :---: | :---: | :---: | :---: |
| `worker 0` | `a0` | **`a1+b1+c1+d1`** | `a2+c2+d2` | `a3+d3` |
| `worker 1` | `a0+b0` | `b1` | **`a2+b2+c2+d2`** | `a3+b3+d3` |
| `worker 2` | `a0+b0+c0` | `b1+c1` | `c2` | **`a3+b3+c3+d3`** |
| `worker 3` | **`a0+b0+c0+d0`** | `b1+c1+d1` | `c2+d2` | `d3` |

---

### Slide 44 · Ring AllReduce：Scatter-Reduce 结束状态确认

![Slide 44：Scatter-Reduce 结束时的完整缓冲状态保留帧](/assets/slides/lec12-data-parallel/slide-44.jpg)

本页保留展示 Scatter-Reduce 全部 $K - 1 = 3$ 轮结束时的缓冲快照，承接向下一阶段过渡：

- `worker 0` 已拥有完整分块 1（`a1+b1+c1+d1`）；
- `worker 1` 已拥有完整分块 2（`a2+b2+c2+d2`）；
- `worker 2` 已拥有完整分块 3（`a3+b3+c3+d3`）；
- `worker 3` 已拥有完整分块 0（`a0+b0+c0+d0`）。

其余位置仍残留中间部分和或原始值，在接下来的 AllGather 阶段将被覆盖。

---

### Slide 45 · Ring AllReduce：聚焦已完成的散射规约分块

![Slide 45：隐去非最终分块后清晰展示 Scatter-Reduce 产出的 4 个分布式最终分块](/assets/slides/lec12-data-parallel/slide-45.jpg)

为便于观察第二阶段的输入，本页隐去未完成规约的冗余槽位，仅高亮保留各节点经 **Scatter-Reduce** 产出的最终完整分块：

- `worker 0`：分块 1 = `a1+b1+c1+d1`
- `worker 1`：分块 2 = `a2+b2+c2+d2`
- `worker 2`：分块 3 = `a3+b3+c3+d3`
- `worker 3`：分块 0 = `a0+b0+c0+d0`

这恰好构成了标准 `AllGather` 操作的起始状态。

---

### Slide 46 · Ring AllReduce：AllGather 阶段完成全局同步

![Slide 46：执行 AllGather 后各节点集齐全部 4 个完整规约分块](/assets/slides/lec12-data-parallel/slide-46.jpg)

经过第二阶段 **AllGather**（同样沿顺时针环传递 $K - 1 = 3$ 轮，每轮直接覆盖对应槽位而不再相加），全部工作节点均集齐 4 个完整的全局规约分块：

- 最终每个节点的 4 个分块均为：`[a0+b0+c0+d0, a1+b1+c1+d1, a2+b2+c2+d2, a3+b3+c3+d3]`。
- （注：原幻灯片图面中 `worker 1` 的第 4 格因绘图遗漏显示为空白，逻辑上与 `worker 0`、`worker 2`、`worker 3` 一致，同样填有 `a3+b3+c3+d3`。）
- **通信量总结**：整个 Ring AllReduce 共耗时 $2(K - 1)$ 步，每步每卡收发 $N / K$ 字节，单卡总发送与接收量各为 $2 \frac{K - 1}{K} N$，当 $K$ 增大时趋近于常数 $2N$，彻底消除了卡数扩展瓶颈。

---

### Slide 47 · Ring AllReduce 代码实现：Scatter-Reduce 阶段

![Slide 47：基于 MPI 实现 Ring AllReduce 中 Scatter-Reduce 阶段的 C/C++ 代码](/assets/slides/lec12-data-parallel/slide-47.jpg)

**Ring all-reduce：实现 Scatter-reduce**（Ring all-reduce: Implementing Scatter-reduce）核心循环代码（基于 MPI 接口）：

```cpp
for (int i = 0; i < size - 1; i++) {
    int recv_chunk = (rank - i - 1 + size) % size;
    int send_chunk = (rank - i + size) % size;
    float* segment_send = &(output[segment_ends[send_chunk] -
                            segment_sizes[send_chunk]]);

    MPI_Irecv(buffer, segment_sizes[recv_chunk],
              datatype, recv_from, 0, MPI_COMM_WORLD, &recv_req);

    MPI_Send(segment_send, segment_sizes[send_chunk],
             MPI_FLOAT, send_to, 0, MPI_COMM_WORLD);

    float *segment_update = &(output[segment_ends[recv_chunk] -
                              segment_sizes[recv_chunk]]);

    // Wait for recv to complete before reduction
    MPI_Wait(&recv_req, &recv_status);

    reduce(segment_update, buffer, segment_sizes[recv_chunk]);
}
```

**代码要点说明**：

- 外层循环执行 `size - 1` 轮（对应 $K - 1$ 步），每轮按 `(rank - i + size) % size` 与 `(rank - i - 1 + size) % size` 精确索引本轮待发送分块 `send_chunk` 与待接收分块 `recv_chunk`。
- 先发起非阻塞接收 `MPI_Irecv` 将上游分块读入临时缓冲区 `buffer`，同时通过 `MPI_Send` 发送本节点的 `segment_send`，防止环内所有进程同时阻塞发送引发死锁。
- 通过 `MPI_Wait` 确认接收完成后，调用 `reduce` 将 `buffer` 累加规约至 `output` 的目标分块 `segment_update`。

---

### Slide 48 · Ring AllReduce 代码实现：All-Gather 阶段

![Slide 48：基于 MPI 实现 Ring AllReduce 中 All-Gather 阶段的 C/C++ 代码](/assets/slides/lec12-data-parallel/slide-48.jpg)

**Ring all-reduce：实现 All-gather**（Ring all-reduce: Implementing All-gather）核心循环代码（基于 MPI 接口）：

```cpp
for (size_t i = 0; i < size_t(size - 1); ++i) {
    int send_chunk = (rank - i + 1 + size) % size;
    int recv_chunk = (rank - i + size) % size;

    // Segment to send - at every iteration we send segment (r+1-i)
    float* segment_send = &(output[segment_ends[send_chunk] -
                            segment_sizes[send_chunk]]);

    // Segment to recv - at every iteration we receive segment (r-i)
    float* segment_recv = &(output[segment_ends[recv_chunk] -
                            segment_sizes[recv_chunk]]);

    MPI_Sendrecv(segment_send, segment_sizes[send_chunk],
                 datatype, send_to, 0, segment_recv,
                 segment_sizes[recv_chunk], datatype, recv_from,
                 0, MPI_COMM_WORLD, &recv_status);
}
```

**代码要点说明**：

- 同样循环 `size - 1` 轮；第 `i` 轮发送已完整规约好的分块 `(rank + 1 - i) % size`，并接收上游发来的完整分块 `(rank - i) % size`。
- 因为无需再执行本地加法规约，直接调用成对通信函数 `MPI_Sendrecv` 将上游数据原位写入 `segment_recv` 覆盖旧数据即可。

---

### Slide 49 · 参数服务器与 AllReduce 数据并行对比

![Slide 49：参数服务器与 AllReduce 数据并行的同步次数与本地更新代价对比](/assets/slides/lec12-data-parallel/slide-49.jpg)

**参数服务器 vs. AllReduce 数据并行**（Parameter Server vs AllReduce Data Parallel）：

- **参数服务器**（Parameter Server）：
  - 每轮迭代需要**同步两次**：一次用于拉取参数，另一次用于推送本地梯度（needs to synchronize twice (parameters and local gradients)）。
- **AllReduce 数据并行**（AllReduce Data Parallel）：
  - 每个本地工作节点都需要独立执行一次参数更新（each local worker needs to update parameters）。
  - 这看起来似乎存在计算冗余（redundant?）？
  - 实际上，**在 GPU 本地执行优化器更新的速度远快于跨 GPU 传输参数数据**（local updating is much faster than transferring data across gpus），因此用极低开销的本地重复更新换取省去一轮全局参数广播是高度划算的。

---

## 四、分布式数据并行（DDP）：通信隐藏、梯度分桶与工程实践（Slides 50–62）

### Slide 50 · 大纲导航：分布式数据并行与通信隐藏

![Slide 50：大纲切换至第四部分分布式数据并行训练与通信隐藏](/assets/slides/lec12-data-parallel/slide-50.jpg)

大纲指示箭头移至第四项：

- 大规模模型训练概览（Overview of large-scale model training）
- 多 GPU 通信（Multi-GPU communication）
- 基于 AllReduce 的数据并行训练（Data Parallel Training via AllReduce）
- **→ 分布式数据并行训练：隐藏通信开销**（Distributed Data Parallel Training: hiding communication）

---

### Slide 51 · 多机多卡分布式数据并行（DDP）架构

![Slide 51：4 个节点各配多张 GPU 的分布式数据并行架构示意图](/assets/slides/lec12-data-parallel/slide-51.jpg)

**分布式数据并行**（Distributed Data Parallel）将单机多卡数据并行无缝扩展至多机集群：

- 与数据并行核心原理相同（Same as Data Parallel）。
- **多节点、每节点多 GPU**（multiple nodes, each with multiple GPUs）：
  - 在多个计算节点上创建相同的模型副本（Create replicas of a model on multiple nodes）。
  - 每个模型副本独立执行前向传播与反向传播（Each model performs the forward pass and the backward pass independently）。
  - 跨节点聚合平均梯度（Gather average gradients across nodes）。
  - 优化器在各个副本上本地运行且完全一致（Optimizers run locally (identical)）。
- **右侧架构图**：展示 `node 0`、`node 1`、`node 2`、`node 3` 四个计算节点，每个节点下方配有多张 GPU 卡图标，上方承载一份完整的神经网络模型副本。

---

### Slide 52 · 在 DDP 中用计算隐藏通信开销

![Slide 52：通信与计算重叠动机及不同单次 AllReduce 参数量下的 NCCL 总耗时箱线图](/assets/slides/lec12-data-parallel/slide-52.jpg)

**在分布式数据并行中用计算隐藏通信**（Hiding Communication with Computation in Distributed Data Parallel）：

- **朴素方案**：等待**整个**反向传播全部结束后再统一同步梯度（Naïve solution: synchronize gradients after the *entire* backward pass finishes）。
  - 改进洞察：我们可以将**梯度计算与梯度同步重叠执行**（We can overlap gradient computation and synchronization!）——反向传播自输出层向输入层逐层推进，先算完的浅层/后端参数梯度不必等待前面所有层算完即可启动通信。
- **核心权衡**：但同步频率应当如何把握？过于频繁的细粒度同步会显著拖慢执行速度（But how often should we synchronize? Too much synchronization slows down execution）。
- **关键思想**：**通信与计算重叠**（Key idea: overlapping comm with comp）。
- **右侧实测图表解析——`(a) NCCL` 性能箱线图**：
  - **横轴**：单次 AllReduce 传输的参数数量（`Number of Parameters per AllReduce`，对数刻度：`1K`、`10K`、`100K`、`1M`、`10M`）。
  - **纵轴**：NCCL 通信总执行时间（`Total NCCL Execution Time (Sec)`，对数刻度：$10^{-4}\text{s}$ 至超过 $10^{0}\text{s}$）。
  - **实验结论**：在总传输参数量固定时，单次 AllReduce 包含的参数越少（如 `1K` 级别），由于频繁启动通信内核的固定延迟开销主导，NCCL 总耗时高达秒级（$> 10^0\text{s}$）；而将参数打包为更大批次（如 `1M` 至 `10M` 级别）后，总耗时呈近线性跨数量级下降至 $10^{-4}\text{s}$ 量级。因此必须将梯度合并成适度大小的“桶”进行批量异步通信。

---

### Slide 53 · 通过梯度分桶（Gradient Bucketing）隐藏通信

![Slide 53：PyTorch DDP 将参数梯度分组放入 Bucket 并执行异步 AllReduce 的示意图](/assets/slides/lec12-data-parallel/slide-53.jpg)

**通过梯度分桶隐藏通信**（Hiding Comm by Gradient Bucketing）：

- **核心机制**：当一个桶（bucket）内所有参数的梯度均计算就绪时，立即对该桶发起异步 `allreduce`（Asynchronously allreduce when a bucket of parameter grads are ready）。
- **图示解析**：展示 `Process 0` 与 `Process 1` 两个进程各自持有 4 个模型参数（蓝色圆角块 `param0` 至 `param3`）及其对应梯度（橙色圆角块 `grad0` 至 `grad3`）。
  - `grad3` 与 `grad2` 被打包归入灰色容器 **`bucket0`**（反向传播中最先就绪）；
  - `grad1` 与 `grad0` 被打包归入灰色容器 **`bucket1`**（反向传播中较后就绪）。
  - 两进程对应的 `bucket0` 之间与 `bucket1` 之间分别通过红色连线独立执行 `allreduce`。
- **参考文献脚注**：`Shen Li et al. PyTorch Distributed: Experiences on Accelerating Data Parallel Training. VLDB 2020.`

---

### Slide 54 · 梯度分桶的容量配置与映射时机

![Slide 54：DDP 构造函数中 bucket_cap_mb 配置与静态分桶映射规则](/assets/slides/lec12-data-parallel/slide-54.jpg)

**梯度分桶**（Gradient Bucketing）配置与构造规则：

- 桶的容量上限可通过在 DDP 构造函数中设置 **`bucket_cap_mb`** 参数进行配置（Bucket size can be configured by setting the `bucket_cap_mb` argument in DDP constructor）。
- 参数梯度到各个桶的映射关系在 **DDP 构造阶段**（construction time）即依据桶大小上限与各参数张量尺寸确定下来（The mapping from parameter gradients to buckets is determined at the construction time, based on the bucket size limit and parameter sizes）。
- 右侧复用 `Process 0` 与 `Process 1` 的 `bucket0` / `bucket1` 分桶示意图。
- **参考文献脚注**：`Shen Li et al. PyTorch Distributed: Experiences on Accelerating Data Parallel Training. VLDB 2020.`

---

### Slide 55 · 梯度分桶的参数逆序分配策略

![Slide 55：按 Model.parameters() 逆序将模型参数分配至梯度桶的规则说明](/assets/slides/lec12-data-parallel/slide-55.jpg)

**梯度分桶**（Gradient Bucketing）的参数排布顺序：

- 模型参数大致按照给定模型 **`Model.parameters()` 的逆序**分配进各个桶中（Model parameters are allocated into buckets in (roughly) the reverse order of `Model.parameters()` from the given model）。例如右侧图中 `param3`、`param2` 先进入 `bucket0`，`param1`、`param0` 后进入 `bucket1`。
- 之所以采用逆序，是因为 DDP 预期在反向传播过程中，各层参数的梯度大致按与前向定义相反的顺序依次计算就绪（DDP expects gradients to become ready during the backward pass in approximately that order），从而让编号靠前的桶能够尽早装满并触发通信。
- **参考文献脚注**：`Shen Li et al. PyTorch Distributed: Experiences on Accelerating Data Parallel Training. VLDB 2020.`

---

### Slide 56 · Reducer 触发异步 AllReduce 实现计算通信重叠

![Slide 56：单个梯度桶就绪后由 Reducer 发起异步 allReduce 实现反向计算与通信重叠](/assets/slides/lec12-data-parallel/slide-56.jpg)

**梯度分桶**（Gradient Bucketing）的异步执行机制：

- 当某一个桶内的所有梯度都准备就绪时，**Reducer** 会立即针对该桶启动一次**异步 `allReduce`**，以计算所有进程间的平均梯度（When gradients in one bucket are all ready, the Reducer kicks off an asynchronous `allReduce` on that bucket to calculate average of gradients across all processes）。
- **核心收益**（原页红色高亮）：**将反向传播计算与 AllReduce 通信重叠执行**（Overlapping computation (backward) with communication (AllReduce)）。
- **参考文献脚注**：`Shen Li et al. PyTorch Distributed: Experiences on Accelerating Data Parallel Training. VLDB 2020.`

---

### Slide 57 · PyTorch DDP 梯度规约的完整自动微分与内存交互图

![Slide 57：PyTorch DDP 跨两进程 Autograd 反向传播、梯度拷贝至 Bucket 与异步 AllReduce 交互详图](/assets/slides/lec12-data-parallel/slide-57.jpg)

**梯度规约**（Gradient Reduction）详细架构图完整刻画了 `Process 1`（包含 `local model 1` 与 `DDP1`）和 `Process 2`（包含 `local model 2` 与 `DDP2`）在反向传播期间的内部协作机制：

- **图例说明**：
  - 深灰色方块：模型参数（`Parameter`，包括 $w_1, b_1, w_2, b_2$）
  - 橙色方块：梯度张量（`Gradient`，包括 $g_{w1}, g_{b1}, g_{w2}, g_{b2}$）
  - 黑色实线箭头：自动微分计算图边（`Autograd Edge`）
  - 黑色虚线双向箭头：梯度拷贝（`Copy`）
  - 红色实线端点连线：跨进程集合通信（`Communication`）
- **自底向上执行轨迹**：
  1. 反向传播从底部的 `loss` 出发，经 `mse_loss` 流入输出层矩阵乘加节点 `addmm2`，计算出该层参数 $w_2, b_2$ 的本地梯度 $g_{w2}, g_{b2}$。
  2. 绑定在参数上的 Autograd 钩子将 $g_{w2}, g_{b2}$ 拷贝（或直接视图映射）至 `DDP` 管理的 **`bucket1`**；一旦 `bucket1` 内梯度全部就绪，立即在 `DDP1` 与 `DDP2` 之间启动 **`allreduce1`**。
  3. **在 `allreduce1` 后台通信进行的同时**，Autograd 引擎继续向上执行前一层 `addmm1` 的反向传播，计算 $w_1, b_1$ 的梯度 $g_{w1}, g_{b1}$ 并填入 **`bucket2`**，就绪后启动 **`allreduce2`**。
  4. 当每个桶的 `allreduce` 异步通信完成后，平均后的全局梯度再写回本地模型对应的梯度张量中，供优化器更新使用。
- **参考文献脚注**：`Shen Li et al. PyTorch Distributed: Experiences on Accelerating Data Parallel Training. VLDB 2020.`

---

### Slide 58 · PyTorch DDP 底层 C++ Reducer 实现源码

![Slide 58：PyTorch DDP C++ Reducer 类中 autograd_hook、mark_variable_ready、mark_bucket_ready 与 all_reduce_bucket 核心源码](/assets/slides/lec12-data-parallel/slide-58.jpg)

**DDP 实现**（DDP Implementation）展示了 PyTorch `Reducer` 类中负责梯度就绪追踪与按序触发桶规约的四个核心 C++ 成员函数：

```cpp
// The function `autograd_hook` is called after the gradient for a
// model parameter has been accumulated into its gradient tensor.
// This function is only to be called from the autograd thread.
void Reducer::autograd_hook(size_t index) {
    mark_variable_ready(index);
}

void Reducer::mark_variable_ready(size_t variable_index) {
    const auto& bucket_index = variable_locators_[variable_index];
    auto& bucket = buckets_[bucket_index.bucket_index];

    if (--bucket.pending == 0) {
        mark_bucket_ready(bucket_index.bucket_index);
    }
}

void Reducer::mark_bucket_ready(size_t bucket_index) {
    for (; next_bucket_ < buckets_.size() && buckets_[next_bucket_].pending == 0; next_bucket_++) {
        num_buckets_ready_++;
        auto& bucket = buckets_[next_bucket_];
        all_reduce_bucket(bucket);
    }
}

void Reducer::all_reduce_bucket(Bucket& bucket) {
    auto variables_for_bucket = get_variables_for_bucket(next_bucket_, bucket);
    const auto& tensor = bucket.gradients;
    GradBucket grad_bucket(next_bucket_, buckets_.size(), tensor, bucket.offsets,
        bucket.lengths, bucket.sizes_vec, variables_for_bucket);
    bucket.future_work = run_comm_hook(grad_bucket);
}
```

**底层设计细节解析**：

- **钩子触发**：每当某个参数的梯度累加完成，Autograd 线程调用 `autograd_hook(index)`，进而调用 `mark_variable_ready`。
- **倒计数检测**：通过 `variable_locators_` 查表定位参数所属的桶，将该桶未就绪参数计数 `bucket.pending` 减 1；减至 `0` 时调用 `mark_bucket_ready`。
- **严格保序发射防死锁**：注意 `mark_bucket_ready` 并不会盲目对当前 `bucket_index` 直接发起通信，而是从指针 `next_bucket_` 开始顺序扫描——只有当 `buckets_[next_bucket_].pending == 0` 时才推进并调用 `all_reduce_bucket`。这确保集群中**所有进程以完全相同的桶序号顺序发起 AllReduce**，避免因不同进程计算微差导致乱序触发集合通信而死锁。
- **异步句柄**：`all_reduce_bucket` 构造 `GradBucket` 视图并调用 `run_comm_hook(grad_bucket)`，返回非阻塞的 `bucket.future_work` 句柄供反向传播结束时统一等待。

---

### Slide 59 · 配置分布式训练进程：World Size 与 Rank 体系

![Slide 59：双节点 4 GPU 场景下的 World size、Global rank 与 Local rank 映射关系图](/assets/slides/lec12-data-parallel/slide-59.jpg)

**配置分布式进程**（Setting up the Distributed Process）的三个核心标识符概念：

- **World size**（全局进程总数）：参与本次分布式训练的总进程数 $W$（total number of processes $W$）。
- **Global rank**（全局编号）：进程在整个分布式任务中的唯一全局 ID（global process id），取值范围 $0 \dots W - 1$。
- **Local rank**（本地编号）：进程在当前单台物理节点内部的本地 ID（local process id），常用于绑定本机对应的 GPU 设备号。
- **右侧双节点 4 卡示意图**（$W = 4$，每个节点运行 `train.py` 并配 2 张 GPU）：
  - **`node 0`**：两张 GPU 分别对应 `global rank 0 / local rank 0` 与 `global rank 1 / local rank 1`。
  - **`node 1`**：两张 GPU 分别对应 `global rank 2 / local rank 0` 与 `global rank 3 / local rank 1`。

---

### Slide 60 · 启动分布式进程：`launch.py` 与环境变量约定

![Slide 60：torch.distributed.launch 环境变量传递规范与训练脚本命令行参数解析代码](/assets/slides/lec12-data-parallel/slide-60.jpg)

**启动分布式进程**（Launch Distributed Processes）：

- 启动器 `launch.py`（位于 `torch/distributed/launch.py`）会通过**环境变量**向每个训练进程实例传递世界大小（world size）、全局编号（global rank）、主节点地址（master address）与主节点端口（master port），并通过**命令行参数**传入本地编号（local rank）。
- **环境变量**（Env Vars）：`"MASTER_ADDR"`、`"MASTER_PORT"`、`"RANK"`、`"WORLD_SIZE"`。
- **入口参数解析代码**：

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument("--local_world_size", type=int, default=1)
    args = parser.parse_args()
    local_proc(args.local_world_size, args.local_rank)
```

---

### Slide 61 · 启动本地进程与初始化进程组

![Slide 61：使用 dist.init_process_group 和 dist.destroy_process_group 管理分布式生命周期的 Python 代码](/assets/slides/lec12-data-parallel/slide-61.jpg)

**启动本地进程**（Launching Local Process）展示了进程组初始化、执行本地训练与销毁清理的标准三段式封装：

```python
def local_proc(local_world_size, local_rank):
    dist.init_process_group(backend="nccl")   # start process group（启动进程组）

    local_train(local_world_size, local_rank)

    dist.destroy_process_group()              # tear down process group（销毁进程组）
```

- 图中右侧红色注释分别标出：`dist.init_process_group(backend="nccl")` 用于**启动进程组**（`start process group`，指定 NCCL 作为 GPU 集合通信后端），`dist.destroy_process_group()` 用于训练结束后的**销毁进程组**（`tear down process group`）。

---

### Slide 62 · PyTorch DDP 基础训练循环代码示例

![Slide 62：PyTorch DDP 模型封装、前向传播、反向梯度同步与优化器更新的完整 demo_basic 示例](/assets/slides/lec12-data-parallel/slide-62.jpg)

本页给出完整的 PyTorch DDP 单步训练演示函数 `demo_basic`（其中紫色高亮部分标出与单卡训练相比引入 DDP 封装的核心变更行）：

```python
def demo_basic(local_world_size, local_rank):
    n = torch.cuda.device_count() // local_world_size
    device_ids = list(range(local_rank * n, (local_rank + 1) * n))
    model = MyModel().cuda(device_ids[0])
    ddp_model = DDP(model, device_ids)
    loss_fn = nn.MSELoss()
    optimizer = optim.SGD(ddp_model.parameters(), lr=0.001)
    optimizer.zero_grad()
    outputs = ddp_model(torch.randn(20, 10))
    labels = torch.randn(20, 5).to(device_ids[0])
    loss_fn(outputs, labels).backward()
    optimizer.step()
```

**逐行逻辑解析**：

- 根据当前节点的 GPU 总数与 `local_world_size`，为当前 `local_rank` 划分专属的 CUDA 设备列表 `device_ids`。
- 将 `MyModel()` 迁移至主设备 `device_ids[0]` 后，通过 **`ddp_model = DDP(model, device_ids)`** 完成分布式包装（构造时自动广播初始权重以确保副本一致，并完成梯度分桶与 Autograd 钩子注册）。
- 优化器绑定 `ddp_model.parameters()`；前向调用 **`ddp_model(...)`**，随后调用 `loss_fn(outputs, labels).backward()` 时，底层 Reducer 自动在反向计算期间异步触发各梯度桶的 AllReduce；最终 `optimizer.step()` 利用同步完毕的全局平均梯度完成本地参数更新。

---

## 五、课程总结与延伸阅读（Slides 63–65）

### Slide 63 · 课程总结（一）：数据并行、参数服务器与 NCCL

![Slide 63：课程总结第一页，回顾数据切分、参数服务器与 NCCL 环形通信优化](/assets/slides/lec12-data-parallel/slide-63.jpg)

**总结**（Summary，第 1 页）：

- **总体思想**：切分训练数据，将前向与反向传播分布到多个设备并行执行（Overall idea: partition the data, distribute the forward/backward）。
- **参数服务器**（Parameter Server）：
  - 由服务器负责更新并分发参数，各工作节点负责计算本地梯度（server to update and distribute parameters, worker to get local grad）。
- **NCCL 多 GPU 通信**（NCCL Multi-GPU communication）：
  - 利用环形拓扑（ring）与消息切块批处理（batching）降低广播操作延迟（using ring and batching to reduce the latency for Broadcast）。
  - 环形规约（Ring-reduce）。

---

### Slide 64 · 课程总结（二）：AllReduce 与 DDP 通信隐藏

![Slide 64：课程总结第二页，回顾 Ring AllReduce 与 DDP 梯度分桶通信重叠](/assets/slides/lec12-data-parallel/slide-64.jpg)

**总结**（Summary，第 2 页）：

- **基于 AllReduce 的数据并行训练**（Data Parallel Training via All Reduce）：
  - 高效的 **Ring AllReduce** 算法，分解为 `ScatterReduce + AllGather` 两个阶段（Efficient Ring AllReduce (ScatterReduce+AllGather)）。
- **分布式数据并行训练**（Distributed Data Parallel Training）：
  - 梯度分桶机制（gradient bucketing）。
  - 将反向传播计算与 AllReduce 通信重叠以隐藏通信延迟（overlay backward and AllReduce communication）。

---

### Slide 65 · 下一讲延伸阅读文献

![Slide 65：下一讲关于流水线并行与张量模型并行的三篇经典阅读论文清单](/assets/slides/lec12-data-parallel/slide-65.jpg)

**下一讲阅读材料**（Reading for next lecture），衔接模型并行与大规模集群训练主题：

- **GPipe**：Huang et al., *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism*, 2018.
- **Megatron-LM（模型并行）**：Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*, 2019.
- **Megatron-LM（大规模 GPU 集群高效训练）**：Narayanan et al., *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*, SC 2021.
