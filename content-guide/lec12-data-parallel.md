<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 大规模训练全景与并行分类</div>
    <p>追踪 2016–2026 LLM 参数与语料规模跃迁、DeepSeek-V3 与 LLaMA 3.1 集群算力账本，梳理数据切分与模型切分五大范式及 Parameter Server 架构。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · 硬件互联与 NCCL 集合原语</div>
    <p>对比 PCIe Gen5（128 GB/s）与 NVLink/NVSwitch（900 GB/s）拓扑，详解五大 NCCL 原语 API、分块流水线环形广播推导与多卡防死锁编程。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · Ring AllReduce 与显存边界</div>
    <p>逐步推演 4 节点 Scatter-Reduce 与 AllGather 状态转移，证明带宽最优下界 $2\frac{K-1}{K}\frac{N}{B}$，精读 MPI 源码并衔接 ZeRO 显存分片。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · PyTorch DDP 通信计算重叠</div>
    <p>深入梯度分桶机制、`Reducer` C++ 源码中的有序异步发射逻辑，以及多机多卡 World Size / Global Rank / Local Rank 启动全流程。</p>
  </div>
</div>

本讲由 **Lei Li** 主讲，聚焦大规模分布式训练的第一块基石——**分布式数据并行（Distributed Data Parallel, DDP）**。课程从工业级集群的算力与通信硬约束切入，沿 **硬件互联与 NCCL 原语 → Ring AllReduce 算法与源码 → PyTorch DDP 梯度分桶与异步重叠** 逐层展开。后续模型并行与显存分片见 [Lecture 13 · 模型与流水线并行](../lec13-model-parallel/)、[Lecture 14 · MoE 混合专家系统](../lec14-moe/) 与 [Lecture 15 · DeepSpeed ZeRO](../lec15-zero/)，配套编码实验见 [Assignment 5 · 分布式训练与微调](../hw5-distributed/)。

---

## 一、大规模分布式训练全景与并行策略分类

### 1.1 模型参数量与训练数据规模的指数级演进

2016 至 2026 年间，大语言模型的参数规模与预训练语料长度均跨越了四个数量级，彻底超出了单张 GPU 甚至单台 8 卡服务器的显存容量与算力上限：

| 演进维度 | 2016–2020 代表模型 | 2021–2023 代表模型 | 2024–2026 代表模型 | 十年量级跨度 |
| :--- | :--- | :--- | :--- | :--- |
| **参数规模（Parameters）** | Transformer、GPT-1、GPT-2、GPT-3（175B） | Gopher（280B）、PaLM（540B）、GPT-4 | LLaMA 3.1（405B）、DeepSeek-V3（671B）、Qwen3、Kimi K2、DeepSeek-V4-Pro、Kimi K3 | $10^8 \to \mathbf{2.8\text{T}}$（约 $10^4\times$） |
| **预训练语料（Tokens）** | Transformer、GPT-1/2、GPT-3（300B） | Gopher、PaLM、GPT-4 | LLaMA 3.1（15T）、DeepSeek-V3（14.8T）、Qwen3、Kimi K2、DeepSeek-V4-Pro | $<10\text{B} \to \mathbf{15\text{T}+}$（超过 $10^3\times$） |

现代前沿模型的预训练已经成为数千至上万张 GPU 连续运行数月的超算级工程。讲义给出两个代表性工业基线：

| 模型 | 总参数量 | 训练集群配置 | 实际墙钟时长 / 总算力消耗 | 等效单卡运行时间 |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSeek-V3** | 671B（MoE） | **2,048 × NVIDIA H800** | 约 **2 个月**，总计 **2.664M H800 GPU hours** | $\approx 304$ 年 |
| **LLaMA 3.1** | 405B（Dense） | **16,000 × NVIDIA H100** | 总计 **30.84M H100 GPU hours** | $\approx 3{,}520$ 年 |

{% details 展开核算：从 GPU Hours 反推墙钟时间与集群有效利用率 %}

1. **DeepSeek-V3（671B）**：
   - 若 2,048 张 H800 连续满载运行 60 天（2 个月），理论最大机时为：
     $$2{,}048 \times 60 \times 24 = 2{,}949{,}120\text{ GPU hours} \approx 2.95\text{M GPU hours}$$
   - 实际预训练消耗 $2.664\text{M GPU hours}$，折合全集群连续计算约 $\frac{2{,}664{,}000}{2{,}048 \times 24} \approx 54.2$ 天（其余时间涵盖上下文扩展、后训练与容错恢复）。
2. **LLaMA 3.1（405B）**：
   - 30.84M GPU hours 均摊到 16,000 张 H100 上，等效满载运行时间为：
     $$T_{\text{wall}} = \frac{30{,}840{,}000}{16{,}000 \times 24} \approx 80.3\text{ 天}$$
   - 若退化到单张 H100 训练，$30{,}840{,}000 / (24 \times 365) \approx \mathbf{3{,}520.5\text{ 年}}$——这从时间维度说明分布式并行不是可选优化，而是大模型训练得以成立的前提条件。

{% enddetails %}

### 1.2 可扩展训练的五大并行策略

面对单卡装不下模型或单卡算得太慢两类瓶颈，分布式训练按 **切分对象** 划分为两大路线、五种核心策略：

| 顶层分类 | 并行策略 | 切分维度 | 核心通信模式 | 课程对应章节 |
| :--- | :--- | :--- | :--- | :--- |
| **切分数据**（Partition the Data） | **Parameter Server**（参数服务器） | 按样本切分 Mini-batch；参数集中存储于 Server | Worker $\leftrightarrow$ Server 的 `Push` / `Pull` | 本讲 1.3 节与 2.4 节 |
| **切分数据**（Partition the Data） | **Data Parallel**（数据并行 / DDP） | 按样本切分 Mini-batch；每卡持有完整模型副本 | 去中心化 **AllReduce** 同步梯度 | 本讲第三、四章 |
| **切分模型**（Partition the Model） | **Pipeline Parallel**（流水线并行，PP） | 按网络 **层（Layer）** 纵向切分到不同阶段 | 相邻阶段间的点对点激活/梯度 `Send/Recv` | [Lecture 13](../lec13-model-parallel/) |
| **切分模型**（Partition the Model） | **Tensor Parallel**（张量并行，TP） | 按单层权重矩阵的 **行或列** 横向切分 | 层内高频 `AllReduce` / `AllGather` / `ReduceScatter` | [Lecture 13](../lec13-model-parallel/) |
| **切分模型**（Partition the Model） | **Expert Parallel**（专家并行，EP） | 将 MoE 层中不同 **专家子网络** 分布到不同设备 | 按路由动态分发的 `All-to-All` | [Lecture 14](../lec14-moe/) |

### 1.3 经典分布式范式：Parameter Server（参数服务器）

在去中心化集合通信成熟之前，**Parameter Server（PS）** 是大规模分布式机器学习的主流架构。系统将计算节点划分为负责梯度计算的 **Worker** 节点与负责参数存储和更新的 **Parameter Server** 节点，单步迭代包含严格串行的五个步骤：

```text
[1. Data Partition]  将全局训练批次均匀切分至各 Worker（Worker 0 .. K-1）
         │
         ▼
[2. Pull Parameters] 各 Worker 从 Parameter Server 拉取最新全局参数 θ^(t)
         │
         ▼
[3. Local Compute]   各 Worker 独立执行前向与反向传播，产出局部梯度 g_k
         │
         ▼
[4. Push Gradients]  所有 Worker 将局部梯度 g_k 推送至 Parameter Server
         │
         ▼
[5. Aggregate & Step] Parameter Server 聚合梯度 g = (1/K) Σ g_k 并更新 θ^(t+1)
```

<div class="intuition-box">
<div class="box-label">工程洞察 · 为什么 Parameter Server 在现代 LLM 集群中退居次席？</div>

Parameter Server 的物理瓶颈在于 **星型拓扑的中心拥塞**：假设模型参数量为 $N$ 字节、共有 $K$ 个 Worker，每步迭代中 Server 的网络接口必须先向 $K$ 个 Worker 发出总计 $K \cdot N$ 字节的参数（Pull），再接收 $K$ 个 Worker 发回的 $K \cdot N$ 字节梯度（Push）。若单节点网络带宽为 $B$，仅通信时间下界就高达 $\frac{2KN}{B}$——**通信开销随节点数 $K$ 线性恶化**，且存在显式的双重全局同步栅栏。即使引入多台分片 Parameter Server（Sharded PS），跨机带宽配比与负载均衡仍远不如现代 GPU 集群上的对称集合通信。

</div>

---

## 二、多卡互联硬件拓扑与 NCCL 集合通信原语

在数据并行训练中，梯度同步的速度直接受限于底层物理互联带宽与集合通信库的算法效率。本节拆解 NVIDIA GPU 服务器的硬件拓扑、**NCCL**（NVIDIA Collective Communication Library）的五大原语，以及环形拓扑如何通过分块流水线消除节点数 $K$ 对广播时延的线性放大。

### 2.1 多卡物理互联层级：PCIe Gen5 vs NVLink + NVSwitch

NCCL 屏蔽了底层传输介质差异，统一支持四种互联技术：**PCIe**、**NVLink**、**InfiniBand**（跨机 RDMA）与 **IP Sockets**（以太网 TCP/IP），并将所有通信算子绑定到 **CUDA Stream** 上异步执行，从而能与计算核函数并发。

在单台多卡服务器内部，硬件互联架构决定节点内通信的天花板：

| 互联架构 | 关键带宽指标 | 拓扑特征与通信行为 |
| :--- | :--- | :--- |
| **PCIe Gen5 GPU Server** | **128 GB/s 双向带宽**（单向 **64 GB/s**） | GPU 经 PCIe Switch 挂载至 CPU Root Complex；跨 Socket 通信需经 CPU 互联总线（UPI/xGMI），多卡并发易发生上行链路争用 |
| **NVLink + NVSwitch 架构** | **900 GB/s 聚合带宽**（单卡 H100，第 4 代 NVLink） | **NVSwitch** 提供机内全互联 **All-to-All** 无阻塞交换矩阵，任意两张 GPU 可直连并发传输而不经 CPU |

单卡 NVLink 900 GB/s 相对 PCIe Gen5 128 GB/s 具备 **$7.03\times$ 带宽优势**，且无 CPU 桥接争用。因此多机训练通常呈现显著的 **层次化带宽落差**（机内 NVSwitch 数百 GB/s vs 机间 InfiniBand 50–100 GB/s/卡），这也是分布式通信库进行拓扑感知调度（Topology-aware Routing）的硬件根源。

### 2.2 NCCL 五大集合通信原语与点对点接口

NCCL 提供了五个最核心的集合通信原语，所有 API 均返回 `ncclResult_t` 并在指定的 `ncclComm_t` 通信域与 `cudaStream_t` 上异步提交：

| 原语名称 | 语义定义 | 输入 $\to$ 输出数据布局（设共 $k$ 个 Rank） | 核心 C API 签名 |
| :--- | :--- | :--- | :--- |
| **Broadcast** | 将 `root` 节点上长度为 $N$ 的缓冲区原样复制到所有节点 | Rank `root` 持有 $[x]$ $\to$ 所有 Rank 均持有 $[x]$ | `ncclBroadcast(sendbuff, recvbuff, count, datatype, root, comm, stream)` |
| **Reduce** | 对所有节点数据执行逐元素归约（`sum`/`min`/`max` 等 `op`），结果仅写入 `root` | 各 Rank 持有 $x_r$ $\to$ 仅 `root` 获得 $\bigoplus_r x_r$ | `ncclReduce(sendbuff, recvbuff, count, datatype, op, root, comm, stream)` |
| **AllReduce** | 对所有节点执行归约，并将完整归约结果写入 **每一个** 节点的 `recvbuff` | 各 Rank 持有 $x_r$ $\to$ 所有 Rank 均获得 $\bigoplus_r x_r$ | `ncclAllReduce(sendbuff, recvbuff, count, datatype, op, comm, stream)` |
| **ReduceScatter** | 执行跨节点归约，并将结果 **按块分散** 写入各 Rank（每 Rank 收 `recvcount` 元素） | 各 Rank 持有 $k$ 块 $\to$ Rank $r$ 获得第 $r$ 块的归约结果 | `ncclReduceScatter(sendbuff, recvbuff, recvcount, datatype, op, comm, stream)` |
| **AllGather** | 从 $k$ 个 Rank 各收集 $N$（`sendcount`）个值拼接成 $k \cdot N$，并分发给所有 Rank | Rank $r$ 持有分片 $y_r$ $\to$ 所有 Rank 获得 $[y_0, \dots, y_{k-1}]$ | `ncclAllGather(sendbuff, recvbuff, sendcount, datatype, comm, stream)` |

<div class="formula-card">
<div class="box-label">核心代数等价 · AllReduce 的两阶段分解</div>

$$\text{AllReduce} \;\equiv\; \text{Reduce} + \text{Broadcast} \;\equiv\; \text{ReduceScatter} + \text{AllGather}$$

前一种分解（Reduce + Broadcast）会受限于单一 `root` 节点瓶颈；而后一种分解（**ReduceScatter + AllGather**）使全部 $k$ 张 GPU 在两个阶段都对称分担归约与分发负载，不仅构成 **Ring AllReduce** 的算法核心，也是 [Lecture 15 · DeepSpeed ZeRO](../lec15-zero/) 将优化器状态与梯度分片却不增加通信量的数学基础。

</div>

#### CUDA 合法数据指针与点对点分组通信

NCCL 要求传入 `sendbuff` / `recvbuff` 的指针必须属于以下三类 CUDA 可寻址内存之一：
1. **本地设备显存**（Device memory local to the CUDA device，如 `cudaMalloc` 分配的 HBM）；
2. **已注册的主机内存**（Host memory registered via `cudaHostRegister` 或通过 `cudaGetDevicePointer` 映射的零拷贝锁页内存）；
3. **托管与统一内存**（Managed and unified memory，如 `cudaMallocManaged`）。

除集合通信外，NCCL 亦支持点对点发送与接收（`ncclSend` / `ncclRecv`）。为了避免配对通信因阻塞顺序不当引发死锁，并允许底层批量融合调度，点对点调用必须包裹在 **`ncclGroupStart()`** 与 **`ncclGroupEnd()`** 之间：

```c
ncclGroupStart();
ncclSend(sendbuff, sendcount, sendtype, peer, comm, stream);
ncclRecv(recvbuff, recvcount, recvtype, peer, comm, stream);
ncclGroupEnd();
```

#### 完整多卡 NCCL 编程示例（单进程管理多 GPU）

当单个进程/线程同时控制多张 GPU（`nDev` 张）时，初始化通信域 `ncclCommInitRank` 与发起集合操作同样必须包裹在 Group API 内。否则在循环到第 0 张卡时，单线程会被阻塞等待同进程尚未启动的第 1 张卡加入通信域，立即触发死锁：

```cpp
// 1. 初始化 NCCL：单线程/进程管理多张 GPU 时，ncclCommInitRank 外围必须使用 Group API
NCCLCHECK(ncclGroupStart());
for (int i = 0; i < nDev; i++) {
    CUDACHECK(cudaSetDevice(localRank * nDev + i));
    NCCLCHECK(ncclCommInitRank(comms + i, nRanks * nDev, id, myRank * nDev + i));
}
NCCLCHECK(ncclGroupEnd());

// 2. 发起异步 AllReduce：同一进程多卡调用同样需要 Group API 聚合提交
NCCLCHECK(ncclGroupStart());
for (int i = 0; i < nDev; i++) {
    NCCLCHECK(ncclAllReduce((const void*)sendbuff[i], (void*)recvbuff[i],
                            size, ncclFloat, ncclSum, comms[i], s[i]));
}
NCCLCHECK(ncclGroupEnd());

// 3. 在各张卡的 CUDA Stream 上同步，等待异步 NCCL 通信执行完毕
for (int i = 0; i < nDev; i++) {
    CUDACHECK(cudaStreamSynchronize(s[i]));
}
```

### 2.3 环形广播（Ring Broadcast）与分块流水线推导

NCCL 底层广泛将 $K$ 张 GPU 组织成逻辑 **环（Ring）** 来执行 Broadcast 与 Reduction。设待传输数据总量为 $N$ 字节，相邻 GPU 间单向链路带宽为 $B$（字节/秒），对比两种单向环实现策略：

#### 策略 A：朴素整块环形广播（Un-pipelined Ring Broadcast）

每次将完整的 $N$ 字节消息从当前节点传给下一跳，每跳耗时 $t = \frac{N}{B}$：
- **Step 1**：GPU 0 $\to$ GPU 1（$t = N/B$），此时仅链路 $0 \to 1$ 忙碌，其余链路全部闲置；
- **Step 2**：GPU 1 $\to$ GPU 2（$t = N/B$）；
- **Step $K-1$**：GPU $K-2$ $\to$ GPU $K-1$（$t = N/B$）。

总耗时随 GPU 数量线性增长：

$$T_{\text{naive}} = (K - 1) \frac{N}{B}$$

#### 策略 B：分块流水线环形广播（Pipelined Ring Broadcast）

将 $N$ 字节数据均匀切分为 **$S$ 条小消息（Chunks）**，每条消息大小为 $\frac{N}{S}$ 字节，单步传输耗时降至 $t_{\text{step}} = \frac{N}{SB}$。当第 1 块到达 GPU 1 后，下一拍 GPU 1 将第 1 块转发给 GPU 2 的同时，GPU 0 立即并发向 GPU 1 发送第 2 块，形成全链路流水线：

```text
步数 (每步耗时 N/SB)   GPU 0 → GPU 1      GPU 1 → GPU 2      GPU 2 → GPU 3   (以 K=4 为例)
───────────────────────────────────────────────────────────────────────────────
Step 1                 发送 Chunk 1       (空闲)              (空闲)
Step 2                 发送 Chunk 2       转发 Chunk 1        (空闲)
Step 3                 发送 Chunk 3       转发 Chunk 2        转发 Chunk 1    ← 流水线满载
Step 4                 发送 Chunk 4       转发 Chunk 3        转发 Chunk 2
 ...                        ...                ...                 ...
Step S                 发送 Chunk S       转发 Chunk S-1      转发 Chunk S-2
Step S + 1             (结束)             转发 Chunk S        转发 Chunk S-1
Step S + K - 2         (结束)             (结束)              转发 Chunk S    ← 全部完成
```

<div class="formula-card">
<div class="box-label">核心推导 · 分块流水线环形广播总耗时</div>

首块消息需要 $K - 1$ 步抵达环尾（GPU $K-1$），此后每隔 $1$ 步便有一块新消息抵达环尾，剩余 $S - 1$ 块还需 $S - 1$ 步，因此总步数为 $(K - 1) + (S - 1) = K - 2 + S$：

$$T_{\text{pipe}}(S) = (K - 2 + S) \cdot \frac{N}{SB} = \left(1 + \frac{K - 2}{S}\right) \frac{N}{B}$$

当分块数满足 $S \gg K$ 时，前缀系数 $1 + \frac{K-2}{S} \to 1$，总时间收敛至：

$$T_{\text{pipe}} \approx \frac{N}{B}$$

这意味着理想带宽模型下，**环形广播耗时几乎完全与 GPU 数量 $K$ 无关**，彻底消除了 $(K-1)$ 倍线性退化。

</div>

{% details 展开推导：计入固定启动延迟 α 后的最优分块数 S* %}

实际网络中，每发送一条独立消息不仅消耗带宽传输时间 $\frac{N}{SB}$，还会产生固定的软件协议栈与链路传播延迟 $\alpha$（即经典 **$\alpha$-$\beta$ 通信模型**，其中 $\beta = 1/B$）。此时总耗时为：

$$T(S) = (K - 2 + S)\left(\alpha + \frac{N}{SB}\right) = (K - 2)\alpha + \frac{N}{B} + S\alpha + \frac{(K - 2)N}{SB}$$

可见分块数 $S$ 存在清晰的双向权衡：
- **$S$ 过小**：流水线气泡 $\frac{(K-2)N}{SB}$ 占比大，链路利用率低；
- **$S$ 过大**：高频小包导致延迟项 $S\alpha$ 急剧膨胀。

对 $S$ 求一阶导数并令 $\frac{dT}{dS} = 0$：

$$\frac{dT}{dS} = \alpha - \frac{(K - 2)N}{S^2 B} = 0 \implies S^* = \sqrt{\frac{(K - 2)N}{\alpha B}}$$

代回原式可得计入启动延迟后的理论最短时间：

$$T_{\min} = \left(\sqrt{\frac{N}{B}} + \sqrt{(K - 2)\alpha}\right)^2$$

这正是 NCCL 内部依据消息字节数动态切分 Chunk 大小（而非无限制拆细）的理论依据。

{% enddetails %}

### 2.4 用 NCCL 实现 Parameter Server 及其同步缺陷

借助上述原语，经典 Parameter Server 可直接映射为两条 NCCL 集合调用：
- **Pull（下发参数）**：调用 **`ncclBroadcast`**，由 Parameter Server 作为 `root` 将最新参数广播给所有 Worker；
- **Push（回传梯度）**：调用 **`ncclReduce`**，所有 Worker 将局部梯度归约求和至 Parameter Server。

该实现暴露出两处结构性同步瓶颈：
1. **双向强制等待**：所有 Worker 必须等待 Server 广播完完整参数才能开始前向计算；Server 必须等待全部 $K$ 个 Worker 传回梯度并汇总后才能执行更新；
2. **两次通信栅栏**：每步迭代需要跨越 **参数同步** 与 **梯度同步** 两道全局同步墙，且中心节点承受非对称计算与显存压力。

---

## 三、基于 Ring AllReduce 的数据并行训练

为彻底移除中心化的 Parameter Server 瓶颈，现代数据并行采用完全对称的 **AllReduce Data Parallel** 范式：每张 GPU 持有完整模型副本，在局部数据分片上独立完成前向与反向传播，随后通过 **AllReduce** 计算全局平均梯度，最后在各自本地执行 **完全相同的优化器参数更新**。

```text
[1. Data Partition]   全局 Mini-batch 切分至 Worker 0 .. K-1
         │
         ▼
[2. Local Fwd/Bwd]    各 Worker 独立前向 + 反向，产出局部梯度 g_0 .. g_{K-1}
         │
         ▼
[3. AllReduce]        全卡对称集合通信，所有 Worker 均获得全局平均梯度 ḡ = (1/K) Σ g_k
         │
         ▼
[4. Local Opt Step]   各 Worker 本地独立更新参数 θ^(t+1) ← Opt(θ^(t), ḡ)（结果完全一致）
```

### 3.1 为什么朴素 AllReduce 不可扩展？

若用朴素方式实现 AllReduce，常见有两种拙劣方案：
- **星型主节点方案**（`Reduce` 到 Rank 0 + `Broadcast`）：Rank 0 成为严峻的带宽单点瓶颈，耗时仍为 $O(K \cdot N/B)$；
- **全互联朴素发散**（每个 Worker 向其余 $K-1$ 个 Worker 发送完整 $N$ 字节梯度）：每张卡出站数据量高达 $(K-1)N$，通信时间随 $K$ 线性增长，在多机规模下迅速坍塌。

工业界标准解法是将 AllReduce 分解为两阶段的 **Ring AllReduce**（**Scatter-Reduce + AllGather**）。

### 3.2 Ring AllReduce 全流程推演（4 节点实例）

考虑讲义中 $K = 4$ 个 Worker 组成的逻辑单向环（`W0 → W1 → W2 → W3 → W0`）。每张卡的本地梯度向量（总大小 $N$ 字节）被均匀划分为 $K = 4$ 个切片（每片大小 $N/4$）：
- **Worker 0**：$[a_0,\; a_1,\; a_2,\; a_3]$
- **Worker 1**：$[b_0,\; b_1,\; b_2,\; b_3]$
- **Worker 2**：$[c_0,\; c_1,\; c_2,\; c_3]$
- **Worker 3**：$[d_0,\; d_1,\; d_2,\; d_3]$

#### 第一阶段：Scatter-Reduce（共 $K - 1 = 3$ 步）

每一步中，每个 Worker 向下一跳发送 **1 个分片**，同时从上一跳接收 **1 个分片** 并将其 **累加（Reduce）** 到本地对应位置：

| 步骤 | 环上传输动作（并发执行） | W0 本地缓冲 `[chunk 0, 1, 2, 3]` | W1 本地缓冲 `[chunk 0, 1, 2, 3]` | W2 本地缓冲 `[chunk 0, 1, 2, 3]` | W3 本地缓冲 `[chunk 0, 1, 2, 3]` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **初始** | — | $[a_0,\; a_1,\; a_2,\; a_3]$ | $[b_0,\; b_1,\; b_2,\; b_3]$ | $[c_0,\; c_1,\; c_2,\; c_3]$ | $[d_0,\; d_1,\; d_2,\; d_3]$ |
| **Step 1** | W0$\to$W1: $a_0$ · W1$\to$W2: $b_1$<br>W2$\to$W3: $c_2$ · W3$\to$W0: $d_3$ | $[a_0,\; a_1,\; a_2,\; a_3{+}d_3]$ | $[a_0{+}b_0,\; b_1,\; b_2,\; b_3]$ | $[c_0,\; b_1{+}c_1,\; c_2,\; c_3]$ | $[d_0,\; d_1,\; c_2{+}d_2,\; d_3]$ |
| **Step 2** | W0$\to$W1: $a_3{+}d_3$ · W1$\to$W2: $a_0{+}b_0$<br>W2$\to$W3: $b_1{+}c_1$ · W3$\to$W0: $c_2{+}d_2$ | $[a_0,\; a_1,\; a_2{+}c_2{+}d_2,\; a_3{+}d_3]$ | $[a_0{+}b_0,\; b_1,\; b_2,\; a_3{+}b_3{+}d_3]$ | $[a_0{+}b_0{+}c_0,\; b_1{+}c_1,\; c_2,\; c_3]$ | $[d_0,\; b_1{+}c_1{+}d_1,\; c_2{+}d_2,\; d_3]$ |
| **Step 3** | W0$\to$W1: $a_2{+}c_2{+}d_2$ · W1$\to$W2: $a_3{+}b_3{+}d_3$<br>W2$\to$W3: $a_0{+}b_0{+}c_0$ · W3$\to$W0: $b_1{+}c_1{+}d_1$ | $[a_0,\; \mathbf{S_1},\; a_2{+}c_2{+}d_2,\; a_3{+}d_3]$ | $[a_0{+}b_0,\; b_1,\; \mathbf{S_2},\; a_3{+}b_3{+}d_3]$ | $[a_0{+}b_0{+}c_0,\; b_1{+}c_1,\; c_2,\; \mathbf{S_3}]$ | $[\mathbf{S_0},\; b_1{+}c_1{+}d_1,\; c_2{+}d_2,\; d_3]$ |

其中 $S_j = a_j + b_j + c_j + d_j$ 表示第 $j$ 个分片的完整全局归约和。**阶段一结束时，每张 GPU 恰好持有一个完整归约分片**：一般地，Rank $r$ 拥有完整分片 $(r + 1) \bmod K$（即 W0 持 $S_1$、W1 持 $S_2$、W2 持 $S_3$、W3 持 $S_0$）。

#### 第二阶段：AllGather（共 $K - 1 = 3$ 步）

每张 GPU 将自己已完成的完整分片沿环顺时针接力转发，接收方 **直接覆盖写入** 对应槽位（不再执行加法）：

| 步骤 | 环上传输动作（纯覆盖拷贝） | W0 已集齐的完整分片 | W1 已集齐的完整分片 | W2 已集齐的完整分片 | W3 已集齐的完整分片 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Step 1** | W0$\to$W1: $S_1$ · W1$\to$W2: $S_2$ · W2$\to$W3: $S_3$ · W3$\to$W0: $S_0$ | $S_0, S_1$ | $S_1, S_2$ | $S_2, S_3$ | $S_3, S_0$ |
| **Step 2** | W0$\to$W1: $S_0$ · W1$\to$W2: $S_1$ · W2$\to$W3: $S_2$ · W3$\to$W0: $S_3$ | $S_3, S_0, S_1$ | $S_0, S_1, S_2$ | $S_1, S_2, S_3$ | $S_2, S_3, S_0$ |
| **Step 3** | W0$\to$W1: $S_3$ · W1$\to$W2: $S_0$ · W2$\to$W3: $S_1$ · W3$\to$W0: $S_2$ | **$[S_0, S_1, S_2, S_3]$** | **$[S_0, S_1, S_2, S_3]$** | **$[S_0, S_1, S_2, S_3]$** | **$[S_0, S_1, S_2, S_3]$** |

至此，所有 4 张 GPU 均获得完整的全局归约梯度向量，除以 $K$ 即得平均梯度。

### 3.3 通信复杂度与带宽最优性证明

<div class="formula-card">
<div class="box-label">核心方程 · Ring AllReduce 的通信量与带宽最优性</div>

设梯度总字节数为 $N$，集群卡数为 $K$，单卡单向链路带宽为 $B$，单跳启动延迟为 $\alpha$：

1. **单卡总发送（及接收）字节数**：
   - **Scatter-Reduce**：共 $K - 1$ 步，每步发送 $\frac{N}{K}$ 字节，合计 $V_{\text{RS}} = \frac{K - 1}{K} N$；
   - **AllGather**：共 $K - 1$ 步，每步发送 $\frac{N}{K}$ 字节，合计 $V_{\text{AG}} = \frac{K - 1}{K} N$；
   - **两阶段总计**：
     $$V_{\text{Ring-AR}} = 2 \cdot \frac{K - 1}{K} N$$

2. **总通信时间（$\alpha$-$\beta$ 模型）**：
   $$T_{\text{Ring-AR}} = 2(K - 1)\alpha + 2 \cdot \frac{K - 1}{K} \cdot \frac{N}{B}$$

当消息量 $N$ 足够大使得带宽项占主导时，$T_{\text{Ring-AR}} \to \frac{2N}{B}$（严格上界），**几乎不随卡数 $K$ 增长**！

</div>

{% details 展开证明：为什么 2(K-1)/K · N/B 是任意拓扑下 AllReduce 的带宽理论下界？ %}

考虑任意互联拓扑下的 $K$ 张 GPU，假设每张卡的发送/接收带宽上限均为 $B$，需要归约的总数据量为 $N$ 字节：

1. **归约阶段必要信息流**：对于最终输出中的每一个元素（共 $N$ 字节），它都依赖于全部 $K$ 张 GPU 的本地值。因此，至少有 $K - 1$ 张卡必须把各自的该元素值发送出去参与归约——全集群归约阶段总跨卡发送量下界为 $(K - 1) N$ 字节。
2. **分发阶段必要信息流**：每个归约完成后的元素（共 $N$ 字节）最初只存在于完成最后一次加法的某 1 张卡上，必须分发给其余 $K - 1$ 张卡——全集群分发阶段总跨卡发送量下界同样为 $(K - 1) N$ 字节。
3. **均摊到单张 GPU**：全集群两阶段总跨卡发送量至少为 $2(K - 1)N$ 字节，由 $K$ 张 GPU 共同承担，故至少存在一张 GPU 的发送量不低于平均值：
   $$V_{\min} = \frac{2(K - 1)N}{K} = 2 \cdot \frac{K - 1}{K} N \implies T_{\text{bw, lower}} = 2 \cdot \frac{K - 1}{K} \cdot \frac{N}{B}$$

Ring AllReduce 的带宽项 **严丝合缝地触及该信息论下界**，因此被称为 **Bandwidth-Optimal（带宽最优）** 算法。

**工程补充（Ring vs Double Binary Tree）**：尽管 Ring AllReduce 带宽最优，但其延迟项 $2(K - 1)\alpha$ 随卡数 $K$ 线性增长。当集群规模极大（如数千卡）或单次消息量 $N$ 较小时，延迟项会反超带宽项。因此 NCCL 2.4+ 同时实现了 **Double Binary Tree（双二叉树）AllReduce**：将延迟复杂度从 $O(K)$ 压缩至 **$O(\log K)$**，同时通过两棵互补二叉树保持满带宽利用率，并在运行时依据消息大小与集群规模自动在 Ring 与 Tree 算法之间切换。

{% enddetails %}

### 3.4 Ring AllReduce MPI 源码精读

讲义给出了经典的 Ring AllReduce C++/MPI 实现（源自 Baidu Ring AllReduce 开源实现），用不到 30 行代码完整表达了两阶段索引轮转与防死锁机制。

#### 阶段一：Scatter-Reduce 实现

```cpp
for (int i = 0; i < size - 1; i++) {
    int recv_chunk = (rank - i - 1 + size) % size;
    int send_chunk = (rank - i + size) % size;

    float* segment_send = &(output[segment_ends[send_chunk] -
                                   segment_sizes[send_chunk]]);

    // 先投递非阻塞接收，再同步发送，避免所有进程卡死在阻塞发送上
    MPI_Irecv(buffer, segment_sizes[recv_chunk],
              datatype, recv_from, 0, MPI_COMM_WORLD, &recv_req);
    MPI_Send(segment_send, segment_sizes[send_chunk],
             MPI_FLOAT, send_to, 0, MPI_COMM_WORLD);

    float* segment_update = &(output[segment_ends[recv_chunk] -
                                     segment_sizes[recv_chunk]]);
    // 等待接收完成后，将临时 buffer 中的部分和累加到本地 segment_update
    MPI_Wait(&recv_req, &recv_status);
    reduce(segment_update, buffer, segment_sizes[recv_chunk]);
}
```

#### 阶段二：AllGather 实现

```cpp
for (size_t i = 0; i < size_t(size - 1); ++i) {
    int send_chunk = (rank - i + 1 + size) % size;
    int recv_chunk = (rank - i + size) % size;

    // 每轮发送索引为 (rank + 1 - i) mod size 的已完成分片
    float* segment_send = &(output[segment_ends[send_chunk] -
                                   segment_sizes[send_chunk]]);
    // 每轮接收索引为 (rank - i) mod size 的已完成分片，直接原地写入 output
    float* segment_recv = &(output[segment_ends[recv_chunk] -
                                   segment_sizes[recv_chunk]]);

    MPI_Sendrecv(segment_send, segment_sizes[send_chunk],
                 datatype, send_to, 0, segment_recv,
                 segment_sizes[recv_chunk], datatype, recv_from,
                 0, MPI_COMM_WORLD, &recv_status);
}
```

<div class="intuition-box">
<div class="box-label">源码关键细节拆解 · 索引衔接、临时缓冲与防死锁</div>

1. **为什么两阶段的起始索引恰好无缝衔接？**
   在 Scatter-Reduce 最后一轮 $i = \text{size} - 2$ 中，当前 Rank 最终完成归约并持有的分片编号是：
   $$\text{recv\_chunk}\big|_{i = \text{size} - 2} = (\text{rank} - (\text{size} - 2) - 1 + \text{size}) \bmod \text{size} = (\text{rank} + 1) \bmod \text{size}$$
   恰好等于 AllGather 在 $i = 0$ 时发出的 `send_chunk = (rank - 0 + 1 + size) % size`！
2. **为什么 Scatter-Reduce 需要额外 `buffer`，而 AllGather 直接原地 `MPI_Sendrecv`？**
   Scatter-Reduce 收到上游数据后，必须与本地旧值执行 `reduce(segment_update, buffer, ...)` 累加，不能直接覆写 `output`；而 AllGather 收到的已是最终完整分片，直接覆盖写入 `segment_recv` 即可零拷贝落位。
3. **如何避免环形死锁？**
   若所有节点同时调用阻塞式 `MPI_Send` 后再调用 `MPI_Recv`，在大消息超过系统内核缓冲时，所有进程都会互相等待对方接收而永久死锁。上述代码在阶段一采用 **先 `MPI_Irecv`（非阻塞接收）后 `MPI_Send` + `MPI_Wait`**，在阶段二采用原子配对的 **`MPI_Sendrecv`**，从根源消除环形死锁。

</div>

### 3.5 Parameter Server vs AllReduce Data Parallel 与显存冗余边界

综合第二、三章，两种数据并行架构的工程取舍如下：

| 对比维度 | Parameter Server | AllReduce Data Parallel（DDP） |
| :--- | :--- | :--- |
| **每步同步次数** | **2 次**（Pull 参数 + Push 梯度） | **1 次**（仅 AllReduce 同步梯度） |
| **通信瓶颈** | 中心 Server 吞吐随 $K$ 线性受限（$\propto KN/B$） | Ring AllReduce 带宽最优（$\approx 2N/B$，与 $K$ 无关） |
| **优化器参数更新** | 仅在 Server 上执行一次 | 每张 GPU 本地各自独立更新完整参数副本 |
| **冗余更新的代价** | 无冗余计算，但换来昂贵的跨机参数拉取 | 本地更新计算虽“冗余”，但 GPU HBM 访存带宽（TB/s 级）比跨卡网络通信快 $10\times$–$100\times$，**算力换通信极具性价比** |

然而，AllReduce Data Parallel 留下的真正瓶颈并非“冗余的优化器计算”，而是 **“冗余的静态显存占用”**。在混合精度（FP16/BF16 + FP32 主权重）Adam 训练中，每张卡完整复制模型会导致单卡静态显存高达：

$$M_{\text{DDP}} = \underbrace{2\Phi}_{\text{FP16 参数}} + \underbrace{2\Phi}_{\text{FP16 梯度}} + \underbrace{12\Phi}_{\text{FP32 主权重 + }m_t + v_t} = \mathbf{16\Phi\text{ bytes}}$$

奇妙的是，既然 Ring AllReduce 本身就是 `ReduceScatter + AllGather`，我们只需打破“每卡保留完整副本”的约束：在 `ReduceScatter` 之后仅让每卡保留并更新自己的 $1/N_d$ 优化器与梯度分片，再通过 `AllGather` 广播更新后的权重——这就是 **DeepSpeed ZeRO / PyTorch FSDP** 的核心思想（详见 [Lecture 15 · DeepSpeed ZeRO](../lec15-zero/)），且 ZeRO-1/2 的总集合通信量依然严格等于标准 DDP 的 $2\Phi$！

<div class="interactive-widget"><div data-widget="llmsys-zero-mem"></div></div>

**动手观察建议（操作上方显存与通信模拟器）**：
- **实验 1（定位 DDP 显存天花板）**：将 `ZeRO Stage` 拨至 **`0 (DDP)`**、卡数 `N_d = 8`，从 `1B` 开始逐步调大模型参数量 $\Phi$。观察当 $\Phi = 5\text{B}$ 时单卡静态显存恰好触及 **`80.0 GB`**（未计激活值已填满 H100），且无论把 `N_d` 从 `8` 增至 `64`，DDP 模式下单卡显存纹丝不动——这就是纯数据并行无法突破单卡容量的定量边界。
- **实验 2（观察 ReduceScatter + AllGather 的“免费”显存红利）**：将 $\Phi$ 固定为 `14B`、`N_d = 8`，将 Stage 从 `0 (DDP)` 切换为 `1 (ZeRO-1)` 与 `2 (ZeRO-2)`。注意单卡静态显存从 **`224.0 GB`** 骤降至 **`77.0 GB` / `52.5 GB`**，而下方 **每步集合通信量依然维持 `2.0Φ (ReduceScatter + AllGather)` 不变**；只有切到 `Stage 3` 分片参数后，通信量才升至 `3.0Φ`。

---

## 四、PyTorch DDP 工程架构：梯度分桶与通信计算重叠

即使采用了带宽最优的 Ring AllReduce，在多机多卡集群上如果直接采用 **朴素同步策略**——等整张计算图的反向传播（Backward Pass）全部算完后再启动一次全局 AllReduce——GPU 的 Tensor Core 在整个梯度同步窗口内都将完全空转。本节拆解 PyTorch **DistributedDataParallel（DDP）** 的核心工程论文（*Shen Li et al., PyTorch Distributed: Experiences on Accelerating Data Parallel Training, VLDB 2020*）如何将通信彻底隐藏在反向计算背后。

### 4.1 核心思想：反向计算与梯度通信流水重叠

反向传播严格遵循链式法则，从靠近 Loss 的最后一层逐层向输入层反推。这意味着：**当第 $L$ 层的权重梯度计算完毕时，网络还在忙着计算第 $L-1, L-2, \dots, 1$ 层的梯度**。如果立刻将已就绪的梯度交由后台 NCCL CUDA Stream 异步执行 AllReduce，通信时间就可以与后续层的反向矩阵乘并行重叠：

```text
【朴素 DDP：无重叠，通信完全暴露在关键路径】
Compute Stream: [    Forward    ][       Backward (L → 1)       ][    Idle (等待通信)    ][ Opt ]
NCCL Stream:                                                     [     AllReduce 全模型    ]

【PyTorch DDP：梯度分桶 + 异步重叠，通信隐藏于反向计算】
Compute Stream: [    Forward    ][ Bwd B0 ][ Bwd B1 ][ Bwd B2 ][ Bwd B3 ][ 极短尾延 ][ Opt ]
NCCL Stream:                               [  AR B0  ][  AR B1  ][  AR B2  ][ AR B3 ]
```

随之而来的关键工程权衡是：**同步粒度应该切多细？**
- **太细（每算完一个参数张量立刻发 AllReduce）**：Transformer 中存在大量小张量（如 LayerNorm 权重、Bias 仅数 KB），频繁发射成百上千次小包通信会放大内核启动与网络延迟 $\alpha$，且无法跑满 NVLink / InfiniBand 带宽；
- **太粗（全模型合为一个大包）**：退化回朴素 DDP，失去早期层的计算重叠窗口，拖长尾部暴露通信时间。

### 4.2 梯度分桶（Gradient Bucketing）四大设计机制

PyTorch DDP 通过 **梯度分桶（Gradient Bucketing）** 在“启动开销”与“重叠度”之间取得平衡，包含四个协同机制：

1. **可配置桶容量上限（`bucket_cap_mb`）**：
   在构造 `DDP(model, bucket_cap_mb=25)` 时指定单桶字节容量（默认 25 MB；注：首个桶在 PyTorch 实现中通常设得更小以尽早启动首次通信）。多个参数梯度被打包进一块 **连续显存张量（Contiguous Buffer）**，一次 AllReduce 合并同步整个桶，摊薄网络延迟 $\alpha$ 并最大化链路吞吐。
2. **构造期静态映射（Construction-time Mapping）**：
   参数到桶的归属关系及桶内偏移量（`offsets` / `lengths`）在 `DDP` 初始化阶段即依据参数尺寸与 `bucket_cap_mb` 预先确定，避免每步迭代动态拷贝重组带来的显存碎片。
3. **按 `Model.parameters()` 逆序分桶（Reverse Order Allocation）**：
   模型定义通常从输入层到输出层排列参数，而反向传播按 **近似相反顺序** 产出梯度。因此 DDP 将参数按 `Model.parameters()` 的 **逆序** 依次装入 Bucket 0, Bucket 1, …，确保输出端附近最先算完的梯度集中落入 Bucket 0，从而最早触发异步通信。
4. **就绪触发异步归约（Async AllReduce on Bucket Ready）**：
   当某桶内所有参数的梯度均计算并累加完毕时，`Reducer` 立即在独立通信流上发起该桶的异步 `AllReduce`，将梯度平均化，同时主计算流无缝继续后续层的反向传播。

{% details 展开推导：梯度分桶后的理论暴露通信时间与桶大小选型定量分析 %}

设模型总梯度字节数为 $N$，均匀切分为 $M$ 个桶，每个桶大小为 $b = N / M$。假设反向传播总计算时间为 $T_{\text{bwd}}$（均匀分布于各桶，每桶对应计算耗时 $T_{\text{bwd}} / M$），单桶 Ring AllReduce 通信时间为：

$$T_{\text{comm}}(b) = 2(K - 1)\alpha + 2\frac{K - 1}{K}\frac{b}{B}$$

在理想流水线下，当满足 **单桶通信不慢于单桶反向计算**（即 $T_{\text{comm}}(b) \le T_{\text{bwd}} / M$）时，前 $M - 1$ 个桶的通信均可被后续层的反向计算完全遮蔽，**唯一暴露在反向结束之后的通信尾巴仅为最后一个桶的耗时**：

$$T_{\text{exposed}} = T_{\text{comm}}(b) = 2(K - 1)\alpha + 2\frac{K - 1}{K}\frac{N}{M B}$$

而若桶切得过细导致总启动延迟膨胀，全模型通信总和 $M \cdot T_{\text{comm}}(b) = 2M(K-1)\alpha + 2\frac{K-1}{K}\frac{N}{B}$ 一旦超过 $T_{\text{bwd}}$，通信流就会积压并反过来拖慢整步训练！因此最优 `bucket_cap_mb` 的工程选择准则是：
- 足够大，使单桶带宽传输项 $\frac{2(K-1)b}{KB} \gg 2(K-1)\alpha$（跑满网卡/NVLink 带宽，典型值 25–100 MB）；
- 足够小（$M \ge 5\text{–}10$），使末尾暴露的 $1/M$ 通信尾巴仅占整步迭代时间的极小比例。

{% enddetails %}

### 4.3 PyTorch `Reducer` C++ 核心源码精读

讲义给出了 PyTorch 底层 `Reducer` 类（位于 `c10d/reducer.cpp`）处理反向钩子与分桶发射的真实 C++ 代码。读懂这 4 个方法即可透彻理解 DDP 的并发核心：

```cpp
// 当某参数的梯度已累加进其 grad tensor 后，由 Autograd 线程回调此钩子
void Reducer::autograd_hook(size_t index) {
    mark_variable_ready(index);
}

// 定位该参数所属的桶，将桶内未就绪计数 pending 减 1；归零时标记该桶就绪
void Reducer::mark_variable_ready(size_t variable_index) {
    const auto& bucket_index = variable_locators_[variable_index];
    auto& bucket = buckets_[bucket_index.bucket_index];
    if (--bucket.pending == 0) {
        mark_bucket_ready(bucket_index.bucket_index);
    }
}

// 按严格的全局顺序（next_bucket_ = 0, 1, 2, ...）连续发射已就绪的桶
void Reducer::mark_bucket_ready(size_t bucket_index) {
    for (; next_bucket_ < buckets_.size() && buckets_[next_bucket_].pending == 0;
         next_bucket_++) {
        num_buckets_ready_++;
        auto& bucket = buckets_[next_bucket_];
        all_reduce_bucket(bucket);
    }
}

// 将桶内连续梯度视图封装为 GradBucket，提交异步通信钩子（默认 AllReduce）
void Reducer::all_reduce_bucket(Bucket& bucket) {
    auto variables_for_bucket = get_variables_for_bucket(next_bucket_, bucket);
    const auto& tensor = bucket.gradients;
    GradBucket grad_bucket(next_bucket_, buckets_.size(), tensor, bucket.offsets,
                           bucket.lengths, bucket.sizes_vec, variables_for_bucket);
    bucket.future_work = run_comm_hook(grad_bucket);
}
```

<div class="intuition-box">
<div class="box-label">源码精要 · 为什么 mark_bucket_ready 必须用 next_bucket_ 顺序循环？</div>

初看 `mark_bucket_ready(size_t bucket_index)` 会发现一个反直觉之处：**函数体内部甚至没有直接使用传入的 `bucket_index` 立刻发射通信**，而是从全局游标 `next_bucket_` 开始，用 `for` 循环检查 `buckets_[next_bucket_].pending == 0`！

**根因在于跨 Rank 的集合通信顺序一致性**：在多分支网络（如残差连接、多头注意力或动态控制流）中，不同 GPU 上的 Autograd 线程池调度微差可能导致 Rank 0 上 Bucket 1 比 Bucket 0 先归零，而 Rank 1 上 Bucket 0 比 Bucket 1 先归零。如果允许“谁先归零谁立刻发 AllReduce”，Rank 0 就会拿 Bucket 1 去匹配 Rank 1 的 Bucket 0——轻则两个不同层的梯度被错误相加导致训练崩溃，重则因桶字节数不等直接引发 **NCCL 永久死锁**。

通过 `next_bucket_` 游标强制所有 Rank 按 **$0 \to 1 \to 2 \to \dots$ 的严格确定性顺序** 入队 AllReduce：即便 Bucket 1 提前归零，也会暂时等待直到 Bucket 0 归零，随后在同一次 `for` 循环中被连续发射，彻底保证全集群通信顺序一致。

</div>

### 4.4 多机多卡进程拓扑与 PyTorch DDP 端到端启动

在多节点、多 GPU 环境下部署 DDP 时，每个进程通常独占一张 GPU（1 Process = 1 GPU，避免 Python GIL 争用），通过三个核心身份标识定位自己在集群中的坐标：

| 进程标识 | 环境变量 / 参数 | 含义与取值范围 | 示例（2 节点 × 每节点 2 卡） |
| :--- | :--- | :--- | :--- |
| **World Size**（$W$） | `WORLD_SIZE` | 整个分布式作业的总进程数 | `4` |
| **Global Rank** | `RANK` | 当前进程在全集群的全局唯一编号（$0 \dots W-1$） | Node 0：`0, 1`；Node 1：`2, 3` |
| **Local Rank** | `--local_rank` / `LOCAL_RANK` | 当前进程在 **本机节点内** 的编号，用于绑定本地 GPU 卡号 | Node 0：`0, 1`；Node 1：`0, 1` |
| **Master 协调地址** | `MASTER_ADDR`, `MASTER_PORT` | Rank 0 监听的 rendezvous 握手地址与端口，用于建立 NCCL 通信域 | 如 `10.0.0.1:29500` |

#### 1. 启动入口与进程参数解析

`torch/distributed/launch.py`（现代 PyTorch 中已升级为弹性启动器 `torchrun`）会自动向每个子进程注入环境变量 `"MASTER_ADDR"`、`"MASTER_PORT"`、`"RANK"`、`"WORLD_SIZE"`，并将本地编号作为命令行参数传入：

```python
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument("--local_world_size", type=int, default=1)
    args = parser.parse_args()
    local_proc(args.local_world_size, args.local_rank)
```

#### 2. 进程组初始化与销毁生命周期

每个进程在进入训练前必须通过 `dist.init_process_group` 完成握手并绑定 NCCL 后端，训练结束后调用 `dist.destroy_process_group()` 释放通信上下文：

```python
import torch.distributed as dist

def local_proc(local_world_size, local_rank):
    dist.init_process_group(backend="nccl")   # 启动进程组并初始化 NCCL 通信域
    local_train(local_world_size, local_rank) # 执行本地训练循环
    dist.destroy_process_group()              # 销毁进程组，释放通信资源
```

#### 3. 最小完整 PyTorch DDP 训练循环

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP

def demo_basic(local_world_size, local_rank):
    # 为当前本地进程切分专属 GPU 设备列表（常见单进程单卡时 n = 1）
    n = torch.cuda.device_count() // local_world_size
    device_ids = list(range(local_rank * n, (local_rank + 1) * n))

    # 1. 将模型迁移至本地主设备并用 DDP 封装（自动广播初始权重并注册反向分桶钩子）
    model = MyModel().cuda(device_ids[0])
    ddp_model = DDP(model, device_ids)

    loss_fn = nn.MSELoss()
    optimizer = optim.SGD(ddp_model.parameters(), lr=0.001)

    # 2. 单步训练迭代：梯度清空 → 前向 → 反向（后台异步分桶 AllReduce）→ 本地参数更新
    optimizer.zero_grad()
    outputs = ddp_model(torch.randn(20, 10))
    labels = torch.randn(20, 5).to(device_ids[0])
    loss_fn(outputs, labels).backward()  # 等待所有桶异步 AllReduce 完成后返回
    optimizer.step()                     # 所有进程本地执行完全相同的参数更新
```

> **工程补充**：在实际生产训练中，还需配合 `DistributedSampler` 对数据集进行无重叠切分（保证各 Rank 读取不同数据子集），并在每轮 Epoch 开始前调用 `sampler.set_epoch(epoch)` 确保跨卡随机打乱一致且不重复。

---

## 五、工程自检思考题与下讲预习

### 5.1 工程自检思考题

{% details 自检 1：如果模型中某层权重在当前迭代的前向传播中未被用到（例如条件分支或冻结未声明的参数），PyTorch DDP 的 Reducer 会发生什么？ %}

**解析**：
回顾第 4.3 节 `Reducer` 源码：每个桶只有在 `--bucket.pending == 0` 时才会触发 `mark_bucket_ready`。如果某参数参与了分桶但在本次前向中未进入计算图，其 `autograd_hook` 永远不会被调用，导致所在桶的 `pending` 永远无法归零。更严重的是，由于 `next_bucket_` 游标严格按序推进，**该桶之后的所有后续桶都会被卡住**，最终导致 `backward()` 无限挂起（Hang）或抛出超时错误。

**工程解法**：对无梯度参数显式设置 `requires_grad = False`（不纳入分桶），或在存在动态控制流分支时开启 `DDP(..., find_unused_parameters=True)`，令框架在每次前向后遍历 Autograd 计算图提前将未参与前向的参数标记为 ready（会带来额外图遍历开销）。

{% enddetails %}

{% details 自检 2：在 2 节点 × 8 卡（共 16 张 H100）集群上训练 7B 模型（FP16 梯度 N = 14 GB），假设跨机 InfiniBand 单卡带宽为 50 GB/s、机内 NVLink 为 450 GB/s 单向，使用全局 Ring AllReduce 的理论瓶颈带宽是多少？ %}

**解析**：
在单一全局逻辑环上，所有链路串联推进，**全局环的有效吞吐严格受限于环上最慢的那条边（Bottleneck Link）**。由于环必须跨过两台机器之间的 InfiniBand 链路（$B_{\text{IB}} = 50\text{ GB/s}$），即使机内 14 条边都是 450 GB/s NVLink，整个单环的传输速率仍被锁死在 $50\text{ GB/s}$：

$$T_{\text{single-ring}} \approx 2 \cdot \frac{15}{16} \cdot \frac{14\text{ GB}}{50\text{ GB/s}} \approx \mathbf{525\text{ ms}}$$

**系统优化方向**：现实 NCCL 会利用 **多轨（Multi-Rail）并发多环** 或 **分层归约（Hierarchical AllReduce）**——先在机内 NVSwitch 上完成本地 ReduceScatter / Reduce，仅让跨机通信承载压缩后的分片，再经机内 Broadcast/AllGather 扩散，使跨机流量尽可能打满全部 8 张网卡的聚合带宽（$8 \times 50 = 400\text{ GB/s}$）。

{% enddetails %}

{% details 自检 3：为什么在单进程控制多卡的 NCCL 示例中，去掉 ncclCommInitRank 外围的 ncclGroupStart() / ncclGroupEnd() 就会立刻死锁？ %}

**解析**：
`ncclCommInitRank` 是一个 **集合同步握手操作**——参与同一 `ncclUniqueId` 的所有 `nRanks * nDev` 张 GPU 必须全部发起初始化调用，握手才能完成并返回。当单个 CPU 线程用 `for (int i = 0; i < nDev; i++)` 顺序循环调用时，若没有 `ncclGroupStart()` 延迟聚合，线程在 `i = 0` 时就会阻塞在 `ncclCommInitRank` 内部，等待 `i = 1, 2, ...` 的调用到来；而 `i = 1` 永远没有机会执行，形成经典单线程自死锁。加上 Group API 后，循环内所有调用仅入队，直至 `ncclGroupEnd()` 才由 NCCL 底层统一并发拉起所有设备的初始化。

{% enddetails %}

{% details 自检 4：将 PyTorch DDP 的 bucket_cap_mb 从 25 MB 调大到 500 MB，或调小到 1 MB，分别会对训练吞吐造成什么影响？ %}

**解析**：
- **调大到 500 MB**：总桶数 $M$ 急剧减少，Bucket 0 需要等待更长的反向计算时间才填满，通信启动被显著推迟；同时最后一个 500 MB 大桶的通信完全暴露在反向传播结束之后（$T_{\text{exposed}}$ 暴涨），GPU 在进入 `optimizer.step()` 前被迫空等，吞吐下降。
- **调小到 1 MB**：总桶数激增至数百个，每轮迭代触发海量小规模 AllReduce，网络固定延迟 $\alpha$ 与 CUDA kernel 启动开销累积为不可忽视的税负，且 1 MB 消息难以跑满高带宽 InfiniBand / NVLink，通信流排队反压计算流，同样拉低端到端吞吐。

{% enddetails %}

### 5.2 全章总结与下讲必读文献

<div class="takeaway">
<div class="box-label">全章核心总结与架构坐标</div>

1. **数据并行演进主线**：面对百亿至万亿级参数规模与千万 GPU-hour 级训练任务，数据并行按样本切分 Mini-batch，从存在中心带宽瓶颈与双重同步墙的 **Parameter Server**，演进为完全对称的 **AllReduce Data Parallel**。
2. **NCCL 与环形通信最优性**：借助 PCIe Gen5（128 GB/s）与 NVLink/NVSwitch（900 GB/s）互联，NCCL 提供五大集合原语；通过 **分块流水线** 将环形广播从 $(K-1)\frac{N}{B}$ 降至 $\approx \frac{N}{B}$，并通过 **Ring AllReduce（Scatter-Reduce + AllGather）** 触及 $2\frac{K-1}{K}\frac{N}{B}$ 的带宽理论下界。
3. **PyTorch DDP 隐藏通信**：通过逆序静态 **梯度分桶（Gradient Bucketing）**、`next_bucket_` 严格有序异步发射与独立 NCCL CUDA Stream，将绝大部分梯度同步时间隐藏在反向传播计算之中。
4. **遗留瓶颈与下一站**：纯 DDP 要求单卡容纳完整 $16\Phi$ 静态状态，当模型规模超越单卡显存极限时，必须走向 **模型切分**（[Lecture 13 · 模型与流水线并行](../lec13-model-parallel/)、[Lecture 14 · MoE](../lec14-moe/)）与 **状态分片**（[Lecture 15 · DeepSpeed ZeRO](../lec15-zero/)）。

</div>

#### 下讲预习必读文献（Reading for Next Lecture）

为衔接 [Lecture 13 · 模型并行训练（GPipe & Megatron-LM）](../lec13-model-parallel/)，讲义指定了三篇奠基论文：
1. **Huang et al. (2018)** — *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism*（微批次流水线并行与重计算奠基之作）。
2. **Shoeybi et al. (2019)** — *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*（Transformer MLP 与自注意力的层内列/行切分张量并行）。
3. **Narayanan et al. (SC 2021)** — *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*（PTD-P 3D 并行组合、交错式 1F1B 流水线调度与千卡集群扩展分析）。
