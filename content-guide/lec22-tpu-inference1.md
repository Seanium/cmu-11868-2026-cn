<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · Ironwood (v7x) 双引擎微架构</div>
    <p>拆解 TPU v7x 的 TensorCore 与 SparseCore 异构硅片拓扑、四级片上存储、256×256 脉动矩阵乘指令流与屋顶线算术强度拐点。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · vLLM + TorchTPU 全栈与混合分片</div>
    <p>贯通 PyTorch PrivateUse1、StableHLO/Mosaic 双轨编译与 vLLM 五层架构，定量权衡 Qwen 3.5 (397B) 在 8 核上的 Attention TP/DP 与 MoE TP/EP 分片。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · 分页注意力内核 RPA 与 BatchedRPA</div>
    <p>推导 Qwen 3.5 KV Cache 显存账本，剖析静态定形页表、RPA 异步双缓冲 DMA 循环、张量对齐布局与 SMEM 静态调度的 BatchedRPA。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · MoE、GDN 融合核与 AgentX 负载</div>
    <p>深入 SparseCore 不规则 Gather-Reduce、GMM v2 三缓冲流水、低并发 Fused MoE、Conv1D+GDN 硬件算力划分，以及 GLM-5.2 (744B) 代理工作负载。</p>
  </div>
</div>

本讲由 Google CoreML Frameworks 团队 **Srinath Mandalapu** 主讲，是 [Lecture 10 · JAX、XLA 编译栈与 TPU 架构](../lec10-jax-xla-tpu/)、[Lecture 11 · Pallas 内核编程与 Splash Attention](../lec11-pallas-splash-attention/) 与 [Lecture 20 · PagedAttention / vLLM](../lec20-pagedattention/) 在生产级 TPU 推理系统上的全面汇流。课程以 **TPU Ironwood (v7x)** 硬件为底座，围绕 **Qwen 3.5 (397B-A17B)** 与 **GLM-5.2 (744B-A40B)** 两大超大规模前沿模型，逐层剖析从框架分发、分布式分片到 Pallas 自定义注意力/MoE/线性注意力内核的全栈推理工程实践。后续大规模集群调优与异构服务见 [Lecture 23 · TPU 推理优化（下）](../lec23-tpu-inference2/) 与 [Lecture 24 · Prefill-Decode 分离架构](../lec24-disaggregated-pd/)。

---

## 一、TPU Ironwood (v7x) 硬件微架构：TensorCore 与 SparseCore 异构协同

现代大规模 LLM 推理同时面临两类截然不同的硬件压力：一方面，Prefill 与大批量 GEMM 是高度规则的**稠密矩阵计算**；另一方面，MoE 路由重排、不规则索引收集（Ragged Gather）、稀疏归约与集合通信则是高度不规则的**细粒度访存操作**。TPU Ironwood（即 TPU v7x）通过在单颗芯片内异构集成 **TensorCore** 与 **SparseCore** 两类专用引擎来分别击破这两类瓶颈。

### 1.1 芯片与 Pod 级系统规格及屋顶线建模

每台宿主机节点（Host Node）管理一块包含 **4 颗 Ironwood 芯片** 的托盘（Tray），单颗芯片包含 **2 个 TensorCore** 与 **4 个 SparseCore**（在 8 设备分布式调度视图下，1 块 4 芯片托盘通常按 TensorCore 逻辑切分为 **8 个独立 TPU 执行核/设备**）。

| 硬件维度 | TPU Ironwood (v7x) 单芯片规格 | 单 TensorCore 折算（逻辑设备视图） | 工程含义 |
| :--- | :--- | :--- | :--- |
| **集群扩展规模** | **9,216 chips / Pod** | 18,432 逻辑核心 / Pod | 支撑万卡级超大模型训推互联 |
| **片内核心组成** | **2 TensorCores + 4 SparseCores** | 1 TensorCore + 2 SparseCores | 稠密 GEMM 与稀疏 Gather/通信硬件解耦 |
| **BF16 峰值算力** | **2,307 TFLOP/s** | **1,153.5 TFLOP/s** | 高精度激活、线性注意力与常规投影 |
| **FP8 峰值算力** | **4,614 TFLOP/s** | **2,307.0 TFLOP/s** | 权重与 KV Cache 量化后的主流推理精度 |
| **HBM 容量与带宽** | **192 GiB**，**7,380 GB/s** | **~95.9 GiB**，**3,690 GB/s** | 决定最大模型权重驻留、KV 页池与 Decode 延迟下限 |
| **片间互联（ICI）** | **1,200 GB/s**（双向，Bytes） | 600 GB/s / 逻辑核 | 芯片间高速光互联，承载 TP/EP 集合通信 |
| **数据中心网络（DCN）** | **100 Gb/s**（bits = 12.5 GB/s） | — | 跨 Pod / 跨主机控制面与远端存储通信 |

<div class="formula-card">
<div class="box-label">推导 · TPU v7x 的算术强度屋顶线拐点（Ridge Point）</div>

算术强度（Arithmetic Intensity, AI）定义为单位 HBM 访存字节对应的浮点运算数。硬件从 **访存受限**（Memory-Bound）转为 **计算受限**（Compute-Bound）的临界拐点为峰值算力与 HBM 带宽之比：

$$\text{AI}_{\text{ridge}}^{\text{BF16}} = \frac{2307 \times 10^{12}\text{ FLOP/s}}{7380 \times 10^{9}\text{ B/s}} \approx 312.6\text{ FLOPs/Byte}$$

$$\text{AI}_{\text{ridge}}^{\text{FP8}} = \frac{4614 \times 10^{12}\text{ FLOP/s}}{7380 \times 10^{9}\text{ B/s}} \approx 625.2\text{ FLOPs/Byte}$$

对于线性层矩阵乘 $Y = X W$（其中 $X \in \mathbb{R}^{B \times K},\; W \in \mathbb{R}^{K \times N}$，权重采用 $b$ 字节精度存储），当 $B \ll K, N$ 时，访存量由读取权重 $b \cdot K N$ 主导，计算量为 $2 B K N$，因此算术强度近似为：

$$\text{AI}(B) \approx \frac{2 B K N}{b \cdot K N} = \frac{2 B}{b}$$

令 $\text{AI}(B) \ge \text{AI}_{\text{ridge}}$，即可得到打满 Ironwood 脉动阵列所需的**临界有效批大小** $B^*$：

- **BF16 权重（$b = 2$）**：$B^* \ge \text{AI}_{\text{ridge}}^{\text{BF16}} \approx 313$ tokens；
- **FP8 权重（$b = 1$）**：$B^* \ge \frac{1}{2}\text{AI}_{\text{ridge}}^{\text{FP8}} \approx 313$ tokens。

这一数值揭示了 TPU 推理优化的底层物理规律：**单条 Decode 请求（$B = 1$）仅能发挥不到 $0.35\%$ 的 MXU 峰值算力**；只有通过连续批处理、混合 Prefill 打包、大并发注意力 DP 以及 MoE 激活批合并，把每个权重矩阵的有效批大小推向数百量级，才能跨越屋顶线拐点。

</div>

### 1.2 TensorCore 内部布局与四级存储层次

TensorCore 采用 **超长指令字**（VLIW）架构，由 **VLIW Instruction Dispatcher** 同步驱动标量、向量与专用矩阵/变换单元，并通过异步 **DMA Engine** 隐藏片外 HBM 访存延迟：

```text
┌────────────────────────────── TensorCore ───────────────────────────────┐
│ Core-Local Memory: [ IMEM ]  [ SMEM (1024 KiB) ]  [ VMEM (64 MiB) ] [ SFLAG ]
│                      └──────────────┬───────────────┘                   │
│                         VLIW Instruction Dispatcher                     │
│             ┌───────────────────────┴───────────────────────┐           │
│   ┌─────────▼─────────┐                           ┌─────────▼─────────┐ │
│   │ Scalar Units      │  32 Scalar Regs           │ Async DMA Unit    │ │
│   │ Control Flow / ALU│  Mask & Predicate Regs    │ (HBM ◄═══► VMEM)  │ │
│   └─────────┬─────────┘                           └─────────┬─────────┘ │
│   ┌─────────▼─────────────────────────────────────┐         │           │
│   │ Vector Units (VPU)  |  64 × [8×128] VRegs     │         │           │
│   │ Vector ALUs (逐元素/激活/规约) + Vector Ld/St  │         │           │
│   └─────────┬─────────────────────────────────────┘         │           │
│   ┌─────────▼─────────────────────────────────────┐         │           │
│   │ Specialized Units (异步执行):                 │         │           │
│   │  [ MXU (256×256) ]  [ XLU (跨通道置换) ] [ EUP ] │         │           │
│   └───────────────────────────────────────────────┘         │           │
└─────────────────────────────────────────────────────────────┼───────────┘
                                                              ▼
               Chip-Wide Shared Memory: HBM (95.9 GiB / TC) ◄──► OCI / ICI ◄──► DCN
```

各计算部件与存储层级的分工如下：

- **四大核心计算部件**：
  - **VPU（Vector Processing Unit）**：执行逐元素算术、非线性激活（SiLU/Softplus/指数）、归一化，并负责向 MXU 装载数据；
  - **MXU（Matrix Multiply Unit）**：硬件脉动阵列，芯片峰值 FLOP/s 的绝对引擎；
  - **XLU（Cross-Lane Unit）**：跨 128 通道（lane）的数据置换与转置单元；
  - **EUP（Extended Unary Pipeline）**：扩展一元流水线，加速超越函数（如 `exp`、`rsqrt`、`tanh` 等）。
- **四级存储与寄存器体系**：
  - **HBM（95.9 GiB / TC）**：大容量片外主存，存放模型权重、KV Cache 页池与全局激活，必须经由异步 DMA 访问；
  - **VMEM（64 MiB）**：紧邻 VPU/MXU 的高速片上暂存 SRAM，是异步 DMA 预取与计算分块的主战场；
  - **SMEM（1,024 KiB）**：低延迟标量暂存器，存放动态 gather 索引、页表指针、静态调度表与控制流元数据；
  - **IMEM（Instruction Memory）与 SFLAG（Sync Flag）**：分别存储指令流与异步 DMA/跨核同步信号量；
  - **物理寄存器**：**64 个二维向量寄存器（VRegs）**，每个形状为 `8 sublanes × 128 lanes = 1,024` 个元素，直接喂给 VPU 与 MXU；另配 **Mask / Predicate 寄存器**与 **32 个标量寄存器**。

### 1.3 指令级透视：TPU v7x 上的 $256 \times 256$ FP32 矩阵乘法

在 TPU v7x（与 v6e 同样配备完整 $256 \times 256$ MXU）上，单次 $256 \times 256$ 权重的矩阵乘法需要把 128 列宽的硬件寄存器（VREG 形状为 $8 \times 128$）与 256 列宽的脉动阵列精准对接。整个执行流程严格分为三个微架构阶段：

1. **推送阶段（Push Phase — 装载 $256 \times 256$ 权重块）**：
   - 由于单个 VREG 一次仅携带 $8 \times 128$ 个元素，装满 $256 \times 256$ 权重矩阵在行维度需要 $256 / 8 = 32$ 步，在列维度拆为左半 `cols 0..127` 与右半 `cols 128..255`；
   - 指令流发射 **32 对**推送指令：`vmatpushprep` 将右半权重（`cols 128..255`）暂存至 **SUBR**（Secondary Upper Buffer Register），紧随其后的 `vmatpush_msra` 将左半权重（`cols 0..127`）推入 **MSRA**（Matrix Shift Register A），协同完成完整 $256 \times 256$ 权重块的 Staging。
2. **执行阶段（Execution Phase — 激活流入与点积触发）**：
   - 左操作数激活块 $\text{LHS} \in \mathbb{R}^{R \times 256}$（以 8 行为粒度，$8 \times 256$）同样按列切分为两半；
   - 先执行 `tpu_vmatmulprep` 将激活的右半（`cols 128..255`）暂存进 **MUBR**；再执行 `tpu_vmatmul_lgmr_msra_mrb`，通过 **VREG** 传入激活的左半（`cols 0..127`），并在同一指令内**融合 `MSRA → GMR`（权重加载进 Gain Matrix Register）与脉动点积发射**。
3. **写回阶段（Writeback Phase — 排空结果缓冲）**：
   - 脉动阵列计算结果输出至 **MRB（Matrix Result Buffer）** 的两个槽位：**Slot 0（Out Lo，`cols 0..127`）** 与 **Slot 1（Out Hi，`cols 128..255`）**；
   - 最后通过 `tpu_vpop_mrb` 将其依次出队至 **2 个输出 VREG**，拼出最终的 $8 \times 256$ 结果块。

<div class="intuition-box">
<div class="box-label">微架构映射要点</div>

之所以出现 `vmatpushprep` + `vmatpush_msra` 和 `tpu_vmatmulprep` + `tpu_vmatmul_lgmr_msra_mrb` 这种“成对发射”的指令结构，根源在于 **VREG 硬件宽度为 128 lanes，而 MXU 阵列宽度升级到了 256**。通过 `SUBR`/`MUBR` 暂存高 128 列，再用主指令携带低 128 列并一次性触发完整 $256 \times 256$ 运算，硬件得以在不破坏 `8×128` 向量寄存器文件向后兼容性的前提下，将单周期矩阵乘吞吐翻倍。

</div>

### 1.4 SparseCore 子系统微架构

当算子从稠密矩阵乘切换为 MoE 词元重排（Permute / Gather）、变长专家归约或集合通信整理时，TensorCore 宽大的 `8×128` 向量块会产生严重的数据对齐浪费与带宽空转。Ironwood 在芯片内并行集成了 **4 个 SparseCore**（部分配置为 2 或 4 个），专门应对细粒度、非连续访存密集型负载：

- **主从并行拓扑（1 Sequencer + 16 Tiles）**：
  - **1 个 SparseCore Sequencer（SCS）**：自带 `SIMEM / SMEM / SFLAG`、VLIW 分发器、Scalar Units、DMA Engine 与 **Tile Task Dispatcher**，负责通过 `dregs` 向各执行瓦片派发任务、编排动态索引与全局数据流；
  - **16 个 Tile Execute Cores（TEC / Vector Subcores）**：每个 Tile 独立执行 **16-lane SIMD（$N = 16$）** 向量运算，配有专属的标量单元、**Stream Engine**、**XPU（Cross-Lane Permute）** 与 **EUP**。16 个瓦片并行拉取独立数据流（各自依据 `tile_id` 切片数据），通过高并发流彻底隐藏随机访问 HBM 的长延迟。
- **隔离与共享两级片上存储**：
  - **私有瓦片内存（Private Tile Memory）**：每个 Tile 独占 **TileSpmem（512 KiB = $8{,}192 \times 16 \times 32\text{-bit}$）**、**Tile SMEM（2,048 words）** 与 **Tile SFLAG**；瓦片之间**不能直接互访私有内存**，避免片上一致性开销；
  - **共享内存（Shared SPMEM，8 MiB + TIMEM）**：由 Sequencer 与全部 16 个 Tile 共同可见，仅允许通过 **Streams / DMA** 进行受控数据交换。

在真实 Qwen 3.5 的 XProf Decode Step 剖析图（单步耗时 **25.814 ms**）中，可以清晰观察到 TensorCore（`TPU:0`、`TPU:1`）在连续执行矩阵投影与注意力核的同时，底层 **SparseCore 0 / SparseCore 1** 轨道上密集穿插着 `SparseCore Offload` 任务——两类核心异步接力，将稀疏数据整理从主计算关键路径中彻底剥离。

---

## 二、TPU 推理软件栈与 vLLM + TorchTPU 五层架构

让 PyTorch 生态的开源推理框架（如 vLLM）在不重写为 JAX 模型的前提下，直接榨干 TPU Ironwood 的双引擎算力，依赖一套“上层复用 PyTorch 生态 + 底层直通 XLA/Mosaic 编译器”的双轨软件栈。

### 2.1 双轨编译流：Graph Flow vs. Custom Kernel Flow

```text
  vLLM / SGLang / TorchRec / TorchTitan / Ray
        │
  ┌─────┴───────────────┐                   ┌─────────────────────┐
  │ PyTorch (+TorchTPU) │      JAX          │   Pallas Kernel     │
  └──────────┬──────────┘       │           └──────────┬──────────┘
             └────────┬─────────┘                      │
                      ▼                                ▼
                 StableHLO                           Mosaic
  ┌───────────────────┼────────────────────────────────┼──────────┐
  │  OpenXLA Compiler │                                │          │
  │                   ▼                                ▼          │
  │             sHLO ──► HLO                    Mosaic ──► LLO    │
  │                   │                                │          │
  │                   ▼                                │          │
  │           HLO Optimizations                        │          │
  │                   │                                │          │
  │                   ▼                                │          │
  │             HLO ──► LLO ◄──────────────────────────┘          │
  │                   │                                           │
  │                   ▼                                           │
  │           LLO Optimizations ──► TPU Codegen                   │
  └───────────────────┼───────────────────────────────────────────┘
                      ▼
               TPU Executable ──► Physical TPU Cores
```

两条编译路径各司其职：
- **标准图编译路径（Graph Flow）**：`PyTorch (+TorchTPU)` 与 `JAX` 等高层框架将常规算子图下沉为 **StableHLO**，经过 `sHLO → HLO → HLO Optimizations → HLO → LLO → LLO Optimizations → TPU Codegen`，由编译器自动完成常规融合与内存规划。
- **自定义内核路径（Kernel Flow）**：针对 XLA 自动融合无法触及的内存墙与动态寻址瓶颈（如 PagedAttention、MoE GMM、SparseCore Gather、Fused GDN），工程师使用 **Pallas** 编写内核，经由 **Mosaic** 直接注入 **LLO（Low-Level Optimizer）**，**完全绕过高层 HLO 图变换**，确保手工编排的 VMEM 分块与异步 DMA 流水线不被编译器破坏。

### 2.2 PyTorch 算子分发机制与 TorchTPU (`PrivateUse1`)

PyTorch 的底层 C++ 算子库 **ATen（`aten::`）** 包含约 **2,000 个算子**（矩阵乘、加法、卷积等）。每次算子调用都经过 PyTorch **Dispatcher**，依据输入张量所在设备（CPU、CUDA、TPU）路由到对应后端内核。

**TorchTPU** 通过 PyTorch 原生扩展槽位 **`PrivateUse1`** 无缝接入这套机制：
1. 实现约 **450 个核心 ATen 算子**的前向与反向执行；
2. 当张量驻留在 TPU 设备上时，PyTorch Dispatcher 通过 `PrivateUse1` 拦截调用并直接查表跳转至 TorchTPU 的 C++ Dispatch Table；
3. 被分发的算子既可以累积追踪下沉为 **StableHLO** 计算图（支持 Eager 模式下的 `DeferAndFuse` 延迟融合，以及 `torch.compile` 编译模式），也可以直接路由至预先注册的 **Pallas 自定义内核**。

### 2.3 vLLM TorchTPU 五层端到端架构

| 架构层级 | 核心组件 | 层间交接接口 | 核心工程职责 |
| :--- | :--- | :--- | :--- |
| **Layer 1** | **Upstream vLLM** | `vllm.platform_plugins` | 1. **服务核心**：标准 API Server、CLI、连续批处理调度器（Scheduler）。<br>2. **模型零重写复用**：直接运行社区原生 PyTorch 模型定义，无需移植到 JAX。 |
| **Layer 2** | **`vllm-torchtpu` Plugin** | `torch.compile` / `PrivateUse1` | 1. **平台适配器**：采用与 GPU Runner 一致的 **1-process-per-device** 工作进程架构。<br>2. **自定义内核注入**：注册 Pallas PagedAttention、MoE 内核及 TPU Sync 零拷贝卸载。 |
| **Layer 3** | **TorchTPU Runtime** | `StableHLO` / `Mosaic` | 1. **ATen 下沉**：支持约 450 个核心 ATen 算子的 Eager（`DeferAndFuse`）与编译双模式。<br>2. **有界动态化（Bounded Dynamism）**：使用上界定形张量彻底消除 XLA 动态形状触发的重编译停顿。 |
| **Layer 4** | **XLA & PjRT** | `TPU Executable Binary` | 1. **OpenXLA 编译器**：执行 HLO 图优化、算子融合与 LLO 底层代码生成。<br>2. **C++ PjRT Client**：通过 `PjRTBuffer` 句柄异步调度设备端执行与内存生命周期。 |
| **Layer 5** | **TPU Silicon** | `Physical Hardware (v7x)` | 1. **双引擎硅片**：TensorCore 脉动阵列 MXU 执行稠密 GEMM，SparseCore 执行集合通信与不规则 Gather。<br>2. **高速内存与互联**：高带宽 HBM 与片间光互联 ICI。 |

---

## 三、端到端案例研究：Qwen 3.5 (397B-A17B) 的混合架构、分片策略与帕累托基准

本节以 **Qwen 3.5 (397B-A17B-FP8)** 在单台主机（4 颗物理 TPU 芯片 = **8 个独立 TPU 执行核**）上的 vLLM 部署为主线，剖析前沿混合架构大模型的分布式切分权衡与性能前沿。

### 3.1 Qwen 3.5 (397B) 混合架构解剖（3:1 线性/全注意力交替 + 超稀疏 MoE）

Qwen 3.5 (397B-A17B) 拥有 **397B 总参数**、单 Token 仅激活 **17B 参数**、**248k 词表**、**60 层解码器**、隐层维度 $d_{\text{model}} = 4096$、支持高达 **262k tokens** 上下文窗口。它打破了传统“全层二次注意力 + 稠密 FFN”的均质设计，在注意力层与 FFN 层同时引入结构性稀疏：

1. **注意力层：3:1 混合交替架构（每 4 层为一组）**
   - **Gated DeltaNet（45 层，占 75%，Layer 1/2/3…）**：线性注意力机制，结合 $k=4$ 因果 Conv1D、L2 Norm、$\alpha/\beta$ 门控 Delta 规则状态更新与 SiLU Output Gate。维护**常数 $O(1)$ 内存状态**，Prefill 阶段高度计算受限，Decode 阶段不随上下文增长膨胀显存。
   - **Gated Attention（15 层，占 25%，Layer 4/8/12…）**：完整二次 **GQA（16:1 分组比，32 Q heads，2 KV heads，$d_{\text{head}} = 256$）**，仅在这些层施加 **Partial RoPE**、**QKNorm（RMSNorm）** 与 **Sigmoid Gate**，承担全局长程精确检索。
2. **前馈网络层：极高稀疏度 MoE（512 路由专家 + 1 共享专家）**
   - 相比传统较小规模 MoE（如 Gemini S MoE 采用 32 专家、路由矩阵 `[4096, 32]`、每 Token 激活 Top-1 或 Top-2），Qwen 3.5 将专家细粒度扩展至 **512 个路由专家**；
   - **路由矩阵** $W_{\text{router}} \in \mathbb{R}^{4096 \times 512}$ 为每个 Token 激活 **Top-10 路由专家**，并叠加 **1 个常驻共享专家（Shared Expert）** 以捕获跨任务通用表征；
   - **SwiGLU 权重维度**：融合门控与升维投影 $W_{13} \in \mathbb{R}^{512 \times 4096 \times 2048}$（前半 1024 为 Gate，后半 1024 为 Up，计算 $\text{SiLU}(\text{Gate}) \odot \text{Up}$），降维投影 $W_2 \in \mathbb{R}^{512 \times 1024 \times 4096}$；最终将 10 个路由专家输出按 Softmax 路由权重加权求和，再加上带专用缩放系数的共享专家输出。

### 3.2 三大算子家族在 8 核上的分片策略权衡（TP vs. DP vs. EP）

当模型部署在 **8 个 TPU 核心**上时，Gated Attention、Gated DeltaNet 与 MoE 三类模块对并行策略的敏感度截然不同。

#### 1. Gated Attention 分片：TP=8 vs. Attention DP=8

Qwen 3.5 的 Gated Attention 仅有 **2 个 KV 头**，却要映射到 **8 个设备**上——这正是高分组比 GQA 在张量并行下的经典痛点：

| 架构维度 | 策略一：张量并行（TP=8） | 策略二：注意力数据并行（Attention DP=8） |
| :--- | :--- | :--- |
| **请求分配方式** | 单条请求切分到全部 8 个设备共同计算 | 请求级路由（Device 0 $\to$ Req A，Device 1 $\to$ Req B） |
| **Query 头分配** | 每核 **4 个 Q 头**（$32 / 8$） | 每核完整保留 **32 个 Q 头** |
| **KV 头切分** | **分数头（0.25 KV 头/核）**：1 个 KV 头必须复制到 4 个设备 | 每核完整保留 **2 个 KV 头** |
| **HBM KV 显存占用** | **4× 冗余复制**，大幅压缩集群最大并发批容量 | **最优零冗余切分**：每条请求的 KV 页仅存在于归属核心 |
| **集合通信开销** | 每层末端必须执行一次全局 **All-Reduce** | **零集合通信开销** |

#### 2. Gated DeltaNet 分片：TP=8 vs. Attention DP=8

GDN 拥有 16 个 Q 头、16 个 K 头与 64 个 V 头（$d_k = d_v = 128$，拼接 QKV 通道 $2048+2048+8192 = 12288$），恰好可被 8 整除，因此不存在分数头复制，但仍存在通信与状态切分权衡：

| 架构维度 | 张量并行（TP=8） | 注意力数据并行（Attention DP=8） |
| :--- | :--- | :--- |
| **请求分配** | 单请求跨 8 核切分 | 请求级路由（Device $k \to$ Request $k$） |
| **头切分** | 每核 **2 Q 头 + 8 V 头**（$16/8,\; 64/8$） | 每核完整 **16 Q 头 + 64 V 头** |
| **投影权重切分** | $W_{qkv}$ 按列切分，$W_o$ 按行切分 | 每核持有一份完整未切分的 $W_{qkv}$ 与 $W_o$ |
| **Conv1D 与 GDN 状态** | 状态按核切分：Conv `[3, 1536]` + GDN `[8, 128, 128]` / 核 | 完整状态：Conv `[3, 12288]` + GDN `[64, 128, 128]` / 核 |
| **注意力局部输出** | 每核计算 8 个局部 V 头（$8 \times 128 = 1024$） | 每核计算全部 64 个 V 头（$64 \times 128 = 8192$） |
| **集合通信开销** | 每层末端需执行 **All-Reduce** 合并部分和 | **零集合通信开销** |

#### 3. MoE 分片：TP=8 vs. EP=8 及其双路由通信拓扑

对于 512 个专家（$d_{\text{model}} = 4096$，$W_{13}: [4096, 2048]$，$W_2: [1024, 4096]$），EP=8 将 512 专家均匀分配到 8 核（每核 **64 个完整专家**），而 TP=8 则在所有核心上切分每个专家的中间维度：

| 对比维度 | 张量并行（MoE TP=8） | 专家并行（MoE EP=8） |
| :--- | :--- | :--- |
| **权重分布与形状** | 全部 512 个专家均存在于每核，中间维 8 切分：<br>$W_{13} \to [512, 4096, 128_{\text{gate}}+128_{\text{up}}]$<br>$W_2 \to [512, 128, 4096]$ | 每核独占 64 个完整未切分专家：<br>$W_{13} \to [64, 4096, 2048]$<br>$W_2 \to [64, 1024, 4096]$ |
| **词元摄取与路由** | 1. 激活已在各核副本一致（接 TP 注意力时无需 All-Gather）<br>2. 本地按专家顺序 Gather 词元<br>3. 无跨核词元派发通信 | 两条路由拓扑可选：<br>**Option A（All-to-All 动态洗牌）**：词元直发目标专家所在核，算完再 All-to-All 传回；零重复计算但对小包通信延迟和负载不均敏感<br>**Option B（All-Gather 全复制 + Reduce-Scatter）**：先 All-Gather 全集群激活，每核仅掩码计算本地 64 个专家，再经 Reduce-Scatter 归约回数据并行布局；规避不规则点对点路由，代价是更高的本地激活显存 |
| **本地计算粒度** | 窄通道矩阵乘（中间维仅 128），难以打满 $256\times 256$ MXU | 宽通道完整矩阵乘（中间维 1024/2048），MXU 硬件效率显著更高 |
| **输出聚合与通信** | 本地对 Top-$k$ 求和后，跨 8 核执行全局 **All-Reduce** | Option A：回传 **All-to-All** $\to$ 本地 Top-$k$ 合并<br>Option B：本地 Top-$k$ 合并 $\to$ 全局 **Reduce-Scatter** |

<div class="formula-card">
<div class="box-label">定量对比 · 两种整网混合分片拓扑的通信与延迟定位</div>

将注意力层与 MoE 层组合，在单机 4 芯片（8 逻辑核）上形成两种主导生产拓扑：

1. **低延迟导向：`Attention TP=8 + MoE EP=8`**
   - 单条请求跨 8 核协同，最大化单用户交互速度（tok/s/user）；
   - **每层通信**：1 次 `Attention All-Reduce`（将 8 核局部注意力输出同步并复制给所有核）+ 1 次 `MoE All-Reduce`（各核算完本地 64 个专家的局部贡献后全局求和）；
   - **显存代价**：在 15 层 Gated Attention 中，2 个 KV 头被迫复制 4 份，有效 KV 容量缩水至 $25\%$。
2. **高吞吐导向：`Attention DP=8 + MoE EP=8`**
   - 前端 **Request Load Balancer** 将不同请求分散至 8 核，每核独立执行全量 32 Q / 2 KV 头注意力，**彻底消除 KV 4× 冗余与 Attention All-Reduce**；
   - **每层通信**：1 次 `MoE All-Gather Tokens`（FP8 精度将各核 $(B/N, D)$ 汇聚为 $(B, D)$）+ 1 次 `MoE Reduce-Scatter`（将 $(B, D)$ 归约回各核 $(B/N, D)$）。
   - **通信量校验**：在 $N=8$ 核 Ring/ICI 拓扑下，1 次 All-Reduce 的单核通信量为 $2\frac{N-1}{N} \cdot V$，恰好等于 1 次 All-Gather（$\frac{N-1}{N} V$）与 1 次 Reduce-Scatter（$\frac{N-1}{N} V$）之和；但 `Attention DP + MoE EP` 直接**砍掉了整整一次 Attention All-Reduce**，且 All-Gather 可使用 **FP8（1 字节）** 减半传输量，同时把全局 MoE 有效批大小放大 $8\times$ 以跨越屋顶线拐点！

</div>

### 3.3 连续批处理、混合打包与吞吐-延迟帕累托前沿

在请求调度层面，vLLM on TPU 采用**连续批处理（Continuous Batching）+ 混合模式分块打包（Mixed-Mode Chunked Prefill）**：

- **零气泡槽位回收**：序列生成 `[EOS]` 后立即释放槽位，下一迭代步立即接入新请求，消除静态批处理的尾部空闲气泡；
- **单步硬边界约束（`max_batched_tokens = 8,192`）**：
  $$\sum \text{Active Decode Tokens} + \sum \text{Chunked Prefill Tokens} \le 8{,}192$$
  - **优先级 1**：首先无条件分配全部活跃的 1-token Decode 请求，严守低词元间延迟（TPOT）；
  - **优先级 2**：将剩余 Token 预算切分为 Prefill Prompt 分块（Chunked Prefill），将访存受限的 Decode 与计算受限的 Prefill 打包进同一步骤，把闲置的 MXU 算力吃满。

在性能评测中，系统效率（单芯片聚合吞吐 `Tokens/Chip/Sec`）与用户体验（单流交互速度 `Tokens/Sec/User`）构成一条**帕累托前沿（Pareto Frontier）**，并受工作负载不对称性（Workload Asymmetry）深刻影响：

- **8K Prefill / 1K Decode**：重输入型负载，主要压测计算受限的 Chunked Prefill 吞吐；
- **1K Prefill / 8K Decode**：长生成型负载，并发从 **64 $\to$ 128 $\to$ 256 $\to$ 512** 阶梯拉升时，全面压测 HBM 内存带宽利用率（MBU）与 KV 页碎片；
- **SemiAnalysis InferenceX 实测结论（Qwen 3.5 397B, FP8, 8K/1K, No MTP）**：
  - 按单加速器（Accelerator）口径对比，**TPU v7x + vLLM 峰值吞吐突破 9,000+ tok/s/accelerator**，持平或超越同测的 **NVIDIA B200 与 B300（SGLang）**，并在整条延迟-吞吐帕累托曲线上保持高度竞争力；
  - 按单芯片（Chip）完整曲线观察，TPU v7x 可在极端高并发端提供近 **16.8k tok/s/chip** 吞吐，或在低并发交互端将单用户中位速度拉升至 **~215 tok/s/user**。

<div class="interactive-widget" data-widget="llmsys-pd-disagg"></div>

> **动手探索**：拖动上方滑块对比本讲两类典型负载不对称配置——将输入设为 `8192`、输出设为 `1024`（8K/1K），再反转为输入 `1024`、输出 `2048`（逼近 1K/8K 长输出趋势），观察 Prefill 与 Decode 算力消耗比例如何剧烈翻转，体会为何单一批处理策略难以同时最优覆盖两类负载。

---

## 四、TPU 注意力内核：Paged KV Cache、Ragged Page Attention 与 BatchedRPA

在长上下文与高并发 Decode 场景下，二次注意力层的瓶颈完全锁死在 **HBM KV Cache 的显存容量与访存带宽**。如何在 XLA 强静态形状编译体系下实现媲美 GPU vLLM 的零碎片动态分页注意力，是 TPU 推理内核的第一个硬骨头。

### 4.1 Qwen 3.5 KV Cache 显存账本与 PagedAttention 双层协同

KV Cache 通过缓存历史 Key/Value 向量将单步生成复杂度从 $O(N^2)$ 降至 $O(N)$，但其显存随批大小与上下文长度线性增长 $O(B \times L)$。借助 3:1 混合架构（仅 15 层全注意力）与 16:1 GQA（仅 2 个 KV 头）和 FP8 量化，Qwen 3.5 将单 Token KV 开销压缩到了极低水平：

<div class="formula-card">
<div class="box-label">推导 · Qwen 3.5 (397B) 在 FP8 精度下的单序列 8K KV Cache 显存</div>

单 Token 在 15 层 Gated Attention 中需存储的字节数为（$2$ 代表 K+V，$d_{\text{head}} = 256$，FP8 为 $1\text{ Byte/elem}$）：

$$\text{Bytes/token} = 2 \times 15\text{ layers} \times 2\text{ KV heads} \times 256\text{ }d_{\text{head}} \times 1\text{ B} = 15{,}360\text{ Bytes/token} = 15\text{ KiB/token}$$

对于 8K 上下文（$L = 8{,}192$ tokens），单条用户序列的 KV Cache 占用为：

$$\text{Footprint}_{8\text{K}} = 8{,}192 \times 15{,}360\text{ Bytes} = 125{,}829{,}120\text{ Bytes} = \mathbf{120\text{ MiB / sequence}}$$

**反事实对比**：若未采用 3:1 混合架构（60 层全为全注意力），单序列将膨胀 $4\times$ 至 $480\text{ MiB}$；若再采用 `TP=8` 导致 2 个 KV 头复制 $4\times$，等效每序列 HBM 消耗更将暴涨至 $1.92\text{ GiB}$。而在 `Attention DP=8` + 混合架构 + FP8 下，单逻辑核可轻松容纳数百并发 8K 请求！

</div>

<div class="interactive-widget" data-widget="llmsys-kv-paged"></div>

> **动手探索**：将 KV Heads 调至 `2`（对应 Qwen 3.5 的 2 KV heads）、可用 KV 显存设为 `64 GB`、序列长度在 `4096` 与 `32768` 间滑动，观察分页块内部碎片如何始终压低在 $0.2\%$ 以内，以及序列拉长如何直接挤压最大并发请求数。

传统连续预分配会因请求长度未知而产生严重的**内存内部/外部碎片**，并导致共享系统 Prompt 反复冗余存储。vLLM 在 TPU 上通过**主机调度器与设备运行时双层解耦**落地 PagedAttention（详见 [Lecture 20](../lec20-pagedattention/)）：

| 管理层级 | 职责与核心数据结构 | TPU 专属适配机制 |
| :--- | :--- | :--- |
| **vLLM Central Scheduler**<br>（主机逻辑控制面） | 1. **容量计算**：$\text{num\_blocks} = \lfloor \text{Available HBM} / (\text{block\_size} \times 2 \times H_{kv} \times d_{\text{head}} \times b) \rfloor$<br>2. **页池追踪**：维护空闲逻辑 `Block ID`（$0 \dots \text{num\_blocks}-1$），按需分配并在 `[EOS]` 立即回收<br>3. **Prefix Caching**：对块内 Token 内容哈希，共享前缀直接指向已有物理 `Block ID`，零重复分配 | 逻辑页表与物理内存解耦，屏蔽底层设备差异 |
| **TPURunner / KVCacheManager**<br>（设备物理运行时） | 1. **启动静态预分配**：一次性在 HBM 分配定形全局页池 `[num_blocks, block_size, n_kv_heads, d_head]`<br>2. **每步同步 `block_table`**：传输二维映射表 `block_table[batch_size, max_blocks]`<br>3. **物理偏移寻址**：$\text{HBM Address} = \text{block\_id} \times \text{block\_stride}$ | **静态定形数组**：`block_table` 固定为 `[max_num_seqs, max_blocks_per_seq]`（如 `[32, 1024]`），未激活槽位以 **`-1`** 填充，**彻底避免 XLA 触发重编译** |

### 4.2 Ragged Page Attention (RPA)：统一混合批次与异步双缓冲内核

标准 XLA 编译器无法对非连续的间接页表指针执行高效访存融合，因此 TPU 推理栈采用手写 Pallas 内核——**Ragged Page Attention（RPA）**，在一个统一内核中处理混合批次里的所有异构序列（按序逐条处理）：
- **Decode 序列**：$b_{q,\text{sz}} = 1$（1 个查询 Token 关注全部历史 KV 页 + 1 个新 KV Token）；
- **Prefill / Chunked Prefill 序列**：$b_{q,\text{sz}} > 1$（如 `128`），带或不带历史 KV 上下文。

#### 1. RPA Decode 生产级输入/输出张量与硬件对齐布局

在 64 并发、页面大小 256 tokens、FP8 KV Cache 的典型 Qwen 3.5 Decode 步骤中，RPA 内核的张量排布深度贴合 TPU `8×128` 向量寄存器与 32-bit 访存宽度约束：

| 张量名称 | 形状（Shape） | 精度（Dtype） | 功能映射与 TPU 硬件微架构布局 |
| :--- | :--- | :--- | :--- |
| **Query Tensor** | `[2, 64, 8, 2, 256]` | `bf16` | 64 条序列各 1 个新 Token；最外维 `2` 对应 2 个 KV 头；内维 `(8×2)` 将每个 KV 头对应的 16 个 Q 头打包进 32-bit 通道对齐访问 |
| **Fresh KV Input** | `[64, 1, 4, 256]` | `fp8` | 本步新生成的 K/V 投影；将 4 个 8-bit 元素 `(K0, V0, K1, V1)` 紧凑打包为一个 32-bit VMEM 字 |
| **KV Cache** | `[114863, 256, 1, 4, 256]` | `fp8` | 全局 HBM 分页池（共 114,863 页 × 每页 256 tokens），同样采用 4 字节紧凑 KV 打包 |
| **KV Lengths** | `[64]` | `int32` | 每条活跃请求的运行时上下文长度（例如从 8,192 增长至 9,216 tokens） |
| **Page Indices** | `[36864]` | `int32` | 展平的物理 HBM 页指针表（$64\text{ seqs} \times 576\text{ max pages}$） |
| **Cum. Query Len** | `[65]` | `int32` | 查询长度前缀和（纯 Decode 时为 `[0, 1, 2, …, 64]`），严格界定每条序列的 Ragged 边界 |
| **Distribution** | `[3]` | `int32` | 批次构成标志（Decode / Prefill / Mixed 计数），纯 Decode 模式下直接跳过因果掩码计算 |
| **Output Attention** | `[2, 64, 8, 2, 256]` | `bf16` | 注意力输出；通过 XLA `output_to_operand_aliasing` **与输入 Query 缓冲区别名复用，原地覆写** |
| **Updated KV Cache** | `[114863, 256, 1, 4, 256]` | `fp8` | **原地修改**（In-Place Mutate）全局 HBM 页池，将新 Token 的 KV 直接写入目标物理页槽位 |

#### 2. 单请求 $R_1$ 分块推演与完整异步 DMA 循环

以序列 $R_1$ 为例：单个 Decode Token（$b_{q,\text{sz}} = 1$，32 Q 头 / 2 KV 头）查询 **9,106 tokens** 历史上下文，跨越 $\lceil 9106 / 256 \rceil = 36$ 个非连续物理页。取 KV 分块大小 $b_{kv,\text{sz}} = 4096$（即每次搬运 $4096 / 256 = 16$ 页）：

- **Chunk 1 & Chunk 2（tokens `0..4095`、`4096..8191`）**：双缓冲流水并行预取下一组 16 页，同时 TensorCore 在当前块上执行 Online FlashAttention 累加 $B_o = \text{SM}(b_q b_k^\top) b_v$；
- **Chunk 3（tokens `8192..9105` + New KV）**：加载最后剩余的 914 个历史 Token，并在片上直接拼接新生成的 `KV[1, 4, 256]` 参与最终注意力归约；
- **重叠尾声（Overlapped Epilogue）**：在下一迭代启动计算的同时，异步 DMA 将归一化后的注意力输出 $B_o$ 写回 HBM，并将新 KV Token 同步插入第 36 页的空闲槽位。

核心嵌套循环与异步 DMA 同步原语如下所示：

```python
for bq_idx in range(num_bq):
    # 异步预取下一个 Query 块
    start_fetch_bq(next_bq_idx=bq_idx + 1)

    for bkv_idx in range(start_bkv_idx, end_bkv_idx):
        # 异步预取下一个非连续 KV 页块（双缓冲隐藏 HBM 延迟）
        start_fetch_bkv(next_bkv_idx=bkv_idx + 1)

        # 等待当前 bq（仅首轮）和当前 bkv 的异步 DMA 完成
        if bkv_idx == start_bkv_idx:
            wait_fetch_bq(current_bq_idx=bq_idx)
        wait_fetch_bkv(current_bkv_idx=bkv_idx)

        # 若当前是最末查询块且包含新 KV，异步触发页池原地更新 DMA
        if is_last_query_block(bq_idx == num_bq - 1) and update_kv_cache:
            start_update_kv_cache(current_bkv_block)

        # 遍历本地 KV 头执行片上 Online Softmax 注意力累加
        for kv_head_idx in range(actual_num_kv_heads):
            bq_tile = load_bq(bq_idx, kv_head_idx)
            bk_tile, bv_tile = load_bkv(bkv_idx, kv_head_idx)
            flash_attention(bq_tile, bk_tile, bv_tile)

    # 结束当前 Query 块的 KV 归约：延迟归一化并异步写回输出
    final_output = acc_ref * reciprocal(l_ref)
    wait_send_bo(previous_output_buffer)
    strided_store(out_bound_buffer, final_output)
    start_send_bo(current_output_block)
```

在真实 **XProf 单步 Decode 轨迹**（整步 46.431 ms）中，可以清晰数出 **15 个等间隔分布的 `RPAd` 自定义内核调用**（恰好对应 Qwen 3.5 的 15 层 Gated Attention），单层核函数 `RPAd-p_16-bq_1_1-bkv_9216_9216.3` 墙钟耗时仅 **426.3 μs**（426,286 ns），并通过 `output_to_operand_aliasing={{0}: (7, {}), {1}: (9, {})}` 实现了零额外 HBM 分配的原地读写。

### 4.3 BatchedRPA：静态 SMEM 调度表驱动的多通道并行注意力

尽管 RPA 已实现优秀的双缓冲重叠，但它的外层循环仍**逐条序列串行推进**。当面对纯 Decode（$b_{q,\text{sz}} = 1$）或短上下文时，单条序列的单个分块工作量过小，MXU 宽大的 $256\times 256$ 阵列与 DMA 通道均处于欠饱和状态。

**BatchedRPA** 通过将“单序列串行”重构为 **多槽位并行批处理**（Multi-Lane Parallel Block Execution）来彻底解放 MXU 利用率：

1. **Ahead-of-Time `RPASchedule` 静态预编译**：在进入主注意力计算核之前，先由轻量级调度核（`rpa_metadata_schedule`）将整批所有 $(Q_j, K_k^\top, V_k)$ 分块计算任务扁平化编译为一张**二维元数据调度矩阵**，直接驻留片上 **SMEM**，彻底消除计算核内部的动态分支与运行时编排开销。
2. **每步元数据描述符内容**：
   - **任务坐标**：`s_idx`（序列号）、`q_idx`（查询块号）、`k_idx`（KV 块号）、`is_last_k`（是否触发归一化与写回）；
   - **精确内存指针**：`dma_q`（源偏移与长度）、`dma_kv_cache`（分页查表地址）、`dma_kv_new`（新 Token 读取与页池写回地址）；
   - **预计算屏障字节计数**：`total_wait_q_in`、`total_wait_kv_in`、`total_wait_o_out`，让同步信号量直接按精确总字节数一次性等待，避免零碎屏障开销。
3. **32 Decode 序列调度实算**：
   - 设 32 条 Decode 序列，每条上下文 4,096 tokens，取 $b_{kv,\text{sz}} = 3{,}072$ $\implies$ 每序列需 $\lceil 4096 / 3072 \rceil = 2$ 个 KV 分块 $\implies$ 全批共 $32 \times 2 = \mathbf{64}$ 个分块任务；
   - 配置 **8 个并行 Batch 槽位（Batch 0..7）** $\implies$ 总计仅需 $64 / 8 = \mathbf{8}$ 个并行步即可完成整批计算（例如 **Step 0 同时并发执行 4 条序列 × 每条 2 个 KV 块 = 8 个并行任务**），在 XProf 中呈现为 8 个极其规整、紧密无缝的 `ep_run` 流水脉冲。

---

## 五、MoE 与线性注意力内核深度优化：SparseCore、GMM v2、Fused MoE 与 Conv1D+GDN

在 Qwen 3.5 的 60 层中，**每一层都包含 512 专家的 MoE 模块**，且 **75% 的层（45 层）采用 Gated DeltaNet 线性注意力**。这两类算子的内核效率直接决定整机吞吐上限。

### 5.1 高并发 MoE 全流水线（Attention DP $\to$ MoE EP）

在 `Attention DP=8 + MoE EP=8` 模式下，每层 MoE 的 8 步标准执行流严格围绕 TensorCore 与 SparseCore 的能力边界切分：

```text
Local Attention Output (B/N, D)
        │
        ▼  [ICI 集合通信]
1. FP8 All-Gather ─────────────────────────► (B, D)        [全集群词元汇聚]
        │
        ▼  [SparseCore 卸载: sc_ragged_gather_v2]
2. Token Permute / Dispatch ───────────────► (B × k, D)    [仅拉取命中本地 64 专家的词元]
        │
        ▼  [TensorCore: gmm_v2 (Up+Gate + 融合 SiLU/SwiGLU)]
3. Grouped GEMM Up ────────────────────────► (B × k, H)
        │
        ▼  [TensorCore: gmm_v2 (Down)]
4. Grouped GEMM Down ──────────────────────► (B × k, D)
        │
        ▼  [SparseCore 卸载: Ragged Gather-Reduce 融合核]
5. Token Unpermute + Weighted Expert Reduce ► (B, D)       [反向重排 + 路由权重加权累加]
        │
        ▼  [ICI 集合通信]
6. Reduce-Scatter ─────────────────────────► (B/N, D)      [恢复 Attention DP 布局]
```

### 5.2 Ragged Gather 瓶颈与 SparseCore `pl.Indirect` 9.5× 加速

以 8 设备各持 1,024 tokens 为例：All-Gather 后的全局激活矩阵为 `X: bf16[8192, 4096]`；Top-10 路由产生 $8192 \times 10 = \mathbf{81{,}920}$ 个 `(token, expert)` 对；排序后，属于当前核本地 64 个专家的条目落在 `raw_indices[81920]` 的动态区间 `[start, end)` 内（均值仅占 $64/512 = \mathbf{12.5\%}$，约 10,240 行）。

<div class="formula-card">
<div class="box-label">剖析 · 为什么朴素 JAX Gather 耗时 894 μs 且浪费 87.5% 带宽？</div>

由于 XLA 静态编译必须预先确定输出张量形状，朴素写法 `X[raw_indices]` 被迫分配并物化完整的 `[81920, 4096]` 输出缓冲，把所有 81,920 行（含 87.5% 不属于本核专家的无效行）全部从 HBM 读出再写回：

$$\text{单向数据量} = 81{,}920 \times 4{,}096 \times 2\text{ B (BF16)} \approx 671.1\text{ MiB}$$

读 + 写双向总访存高达 **$1.34\text{ GiB}$**！即便在 TPU v7x 单核 $3.69\text{ TB/s}$ HBM 峰值带宽下，其理论下限也接近 $363\text{ μs}$，叠加随机分散行读取的非连续访存损耗，实测耗时高达 **894 μs**——其中整整 **87.5% 的 HBM 带宽纯属无效搬运**。

</div>

通过 `pl.kernel` 将该操作下沉至逻辑核附带的 **2 个 SparseCore × 16 Vector Subcores = 32 个向量子核**（每子核 512 KiB 私有 VMEM，片上工作空间总计 16 MiB），实现三项核心突破：

1. **分层分块与提前裁剪**：将 81,920 索引切分为 **2,048-index 宏块**（32 子核 × 64 索引/子核），仅对落入动态有效区间 `[start, end)` 内的宏块执行调度（如 XProf 实测 `start=4096, end=12288` 仅需 **4 次外层迭代**，直接跳过其余 36 个无效块）；
2. **`pl.Indirect` 并发非连续 DMA**：每个子核在内部按 `(64/16, 4096/2048) = (4, 2)` 共 **8 次内层流水迭代**，通过 `pl.Indirect` 硬件间接寻址原语直接从 HBM 并发拉取 16 行分散词元进 VMEM；
3. **2:1 子字位打包（Sub-Word Bit Packing）**：在每列步长中将 16 个逻辑 `bf16` 行打包为 8 个物理 32-bit 字（遵循硬件平铺布局 `T(8, 128)(2, 1)`），保证每次传输严格对齐硬件宽位边界。

**XProf 实测结果**：`sc_ragged_gather_v2` 耗时从朴素 JAX 的 **894 μs** 骤降至 **93.785 μs**，实现近 **9.5× 端到端加速**！

### 5.3 TensorCore 分组矩阵乘：`gmm_v2` 与 `pltpu.emit_pipeline`

MoE 路由给每个专家分配的 Token 数量互不相等（不规则批维度 $M$，例如连续 4 个专家分别收到 `120, 124, 90, 160` 个 Token）。若按最大专家长度做零填充（Padding），会白白消耗大量 MXU 算力。生产级 `gmm_v2`（位于 `tpu_inference/kernels/megablox/gmm_v2.py`）通过四段式架构彻底消除填充：

1. **内核入口（`kernel_main`）**：配置 $(N, M, K)$ 网格并分配 VMEM/SMEM 暂存缓冲；
2. **动态元数据映射（`fill_metadata`）**：依据 `group_counts[512]` 与 `Device start expert id`，将不规则词元切片（`120, 124, 90, 160`）映射到固定静态瓦片（`tile_m = 128`），在 SMEM 记录每个瓦片的有效行起止 `(m_start, m_end)` 及归属专家 ID；
3. **三缓冲异步流水（`pltpu.emit_pipeline`）**：自动编排序言预取与三缓冲 DMA，结合 **`pl.BoundedSlice`** 仅从 HBM 搬运 `[m_start, m_end)` 范围内的有效行，**零填充传输**；
4. **融合核心计算（`inner_kernel`）**：在 VMEM 中执行分块矩阵乘，并将 Gate+Up 融合权重 $W_{\text{fused}} \in \mathbb{R}^{64 \times 4096 \times 2048}$ 与非线性激活内联融合：
   $$X_{\text{fused}} = \text{GMM}\!\left(X_{[81920, 4096]} @ W_{\text{fused}\,[64, 4096, 2048]}\right)$$
   $$x_1, x_2 = \operatorname{split}(X_{\text{fused}}, \text{axis}=-1), \qquad X_{\text{gated}} = \operatorname{SiLU}(x_1) \odot x_2 \in \mathbb{R}^{81920 \times 1024}$$

在 XProf 实测中，64 本地专家的 `gmm_v2` Up+SiLU（`tm=128, tk=4096, tn=1024`）与 Down（`tm=128, tk=1024, tn=4096`）两次完整分组矩阵乘串联总耗时仅 **365.11 μs**。

### 5.4 SparseCore Ragged Gather-Reduce 内核

完成 GMM Down 投影后，需要将稀疏排列的 `[81920, 4096]` 专家输出反向重排并按 `topk_weights[81920]` 加权归约为稠密的 `[8192, 4096]`。该步骤同样卸载至 **32 个 SparseCore 子核** 一次融合完成：

- **2D 网格切分（`[16, 2]` 拓扑）**：将 81,920 行均分为 16 组（每组 5,120 行，如 `[0,0]` 负责 `0..5119` 行、`0..2047` 列，`[15,1]` 负责 `76800..81919` 行、`2048..4095` 列），通道维一分为二（每核 2,048 通道），将单子核工作集严控在 512 KiB VMEM 内防止寄存器溢出；
- **前置打包提前退出（Front-Packed Early Exit）**：对本地 `Valid Mask [81920]` 执行局部稳定 `argsort`，将所有有效行紧凑前置，外层循环上限直接截断为 $\lceil \text{valid} / 64 \rceil$，彻底跳过海量空填充区；
- **两级分块融合归约**：外层按 **64 行宏块**推进，内层通过 `(4, 16)` 网格（4 组 16 行 SIMD × 16 组 128 列条带）在片上直接完成权重缩放与原位累加。

### 5.5 低并发 MoE Decode 优化：权重流式加载与 Fused MoE Decode 内核

当推理处于**低并发交互优化区间**（例如 32 条 Decode 序列）时，上述“重排 $\to$ GMM $\to$ 反重排”的吞吐范式会发生根本反转：
- 32 条序列 × Top-10 路由 = 仅 **320 个 `(token, expert)` 对**；
- 在 512 个专家中，本步最多仅有 $\le 320$ 个专家被触发（每专家平均不到 1 个 Token！）；
- 此时对微小激活做 Token Permute / Gather / Ungather 的排序与 HBM 往返完全是纯开销。

为此，低并发 EP 模式启用专用 **Fused MoE Decode 内核**，建立在三大微架构支柱之上：

| 架构支柱 | 核心实现机制 | 消除的瓶颈 |
| :--- | :--- | :--- |
| **1. 持久化 VMEM 驻留**<br>（Persistent VMEM Staging） | 将整批激活（$M \le 256$）常驻片上 VMEM（仅占极小空间）；沿 $K=4096$ 切分为 **8 个动态 FP8 量化块（`kb 0..kb 7`，每块 512 维）** | 彻底取消 Token Gather / Ungather 与动态路由分支 |
| **2. 异步权重环形 DMA**<br>（Async Weight Ring DMA） | 仅从 HBM 流式拉取**被触发专家**的权重（$W_{13}, W_2$），跳过未激活专家；采用**深度 3–6 的多槽位环形双缓冲**，严格重叠 `Active j` 计算、`In-Flight j+1` 预取与 `Queued j+2` 排队 | 用权重流式预取隐藏 HBM 读取延迟，节省未命中专家带宽 |
| **3. 5 阶段量化融合循环**<br>（5-Stage Quantized Loop） | 单次片上循环依次完成：**① Gate & Up MatMul $\to$ ② SwiGLU & 原位掩码缩放 $\to$ ③ Dynamic FP8 Cast $\to$ ④ Down MatMul & 片上 VMEM 累加 $\to$ ⑤ 通过直接远程 DMA 集成跨核集合通信** | 消除所有中间结果 VMEM/HBM 往返，最终仅一次写回 `[32, 4096]` 合并结果 |

### 5.6 线性注意力：Gated DeltaNet (GDN) 数学推导与 Fused Conv1D+GDN 内核

在 Qwen 3.5 的 45 层 Gated DeltaNet 中，注意力计算由 **Stage 1（局部 $k=4$ 深度可分离 Conv1D）** 与 **Stage 2（门控 Delta 规则递推线性注意力）** 级联构成。各投影头维度配置为：$d_k = d_v = 128$，**16 个 Q 头（2,048 维）**、**16 个 K 头（2,048 维）**、**64 个 V 头（8,192 维）**，拼接 QKV 通道总计 **12,288 维**；输出阶段每个 Q 头按 **1:4 广播**至 4 个 V 头，拼接全部 64 头输出（8,192 维）经 $W_o \in \mathbb{R}^{8192 \times 4096}$ 映射回模型隐维。

<div class="formula-card">
<div class="box-label">数学推导 · 门控 Delta 规则（Gated Delta Rule）与 $O(1)$ 状态更新机制</div>

1. **Stage 1（因果 Conv1D，$k=4$）**：
   维护滑动窗口缓存 $C_{t-1} \in \mathbb{R}^{3 \times 12288}$（保存最近 3 个历史 Token 的 QKV 投影）。新 Token 到达时，将历史窗口与当前投影拼接为 $U_t \in \mathbb{R}^{4 \times 12288}$，执行逐通道卷积与 SiLU 激活，随后切片 `U_t[1:4]` 更新状态缓冲，再拆分出 $Q_t, K_t, V_t$ 并对 $Q_t, K_t$ 做 $L_2$ 归一化。

2. **Stage 2（门控衰减与 Delta 纠错递推）**：
   每个 Value 头 $h \in \{1, \dots, 64\}$ 维护一个固定大小的关联记忆矩阵 $S_t^{(h)} \in \mathbb{R}^{128 \times 128}$。先由通道投影 $a_t, b_t \in \mathbb{R}^{64}$ 计算对数衰减门 $g_t$ 与写入步长 $\beta_t \in (0, 1)$：
   $$g_t = -\exp(A_{\log}) \cdot \operatorname{softplus}(a_t + \text{dt\_bias}) \le 0 \implies e^{g_t} \in (0, 1]$$
   状态更新与查询输出遵循 **Gated Delta Rule**：
   $$S_t = e^{g_t} S_{t-1} + \beta_t K_t^\top \!\left(V_t - K_t S_{t-1}\right), \qquad O_t = Q_t S_t$$

3. **为什么 Delta 残差项 $\beta_t(V_t - K_t S_{t-1})$ 能防止状态爆炸？**
   将矩阵 $S$ 视为键值对的线性关联记忆器，目标是最小化当前步的键值重建平方误差 $\mathcal{L}_t(S) = \frac{1}{2}\|K_t S - V_t\|_2^2$。对其求矩阵梯度：
   $$\nabla_S \mathcal{L}_t(S_{t-1}) = K_t^\top (K_t S_{t-1} - V_t)$$
   沿负梯度方向走一步（步长 $\beta_t$）并叠加遗忘因子 $e^{g_t}$，恰好导出上式！相比朴素线性注意力无条件累加 $S_t = S_{t-1} + K_t^\top V_t$（当相似 Key 反复出现时范数无界发散），Delta 规则先用 $K_t S_{t-1}$ 读出当前记忆中该 Key 的旧值，**仅将预测残差 $(V_t - K_t S_{t-1})$ 写入状态**，在数学上等价于在隐状态上执行带权重衰减的在线梯度下降（Online Gradient Descent），从而彻底防止状态爆炸。

4. **常数显存 $O(1)$ 校验**：
   每层 GDN 状态大小恒定为 $64 \times 128 \times 128 = 1{,}048{,}576$ 个元素（BF16 占 **2 MiB**，FP32 占 **4 MiB**），加上 Conv1D 状态 $3 \times 12{,}288$ 元素（BF16 仅 **72 KiB**）。无论上下文是 1K 还是 262K tokens，显存占用严格恒定。

5. **Prefill 阶段为何采用 64-token Chunking 矩阵化？**
   Decode 每次仅 1 个 Token，原地覆写 `[64, 128, 128]` 状态是典型的访存延迟受限算子；但 Prefill 拥有数千个输入 Token，若逐 Token 串行递推，MXU 利用率几乎为零。通过将连续 $C=64$ 个 Token 打包为一个分块，利用递推关系的线性展开（将块内依赖转化为 $64\times 64$ 下三角衰减/纠错权重矩阵与稠密 $Q, K, V$ 块矩阵乘），可以把串行循环改写为**高算术强度的稠密矩阵乘法**，彻底打满 TensorCore MXU，仅在块边界传递状态 $S$。

</div>

#### Fused Conv1D + GDN 内核的硬件协同设计

若将 Conv1D 与 GDN 拆为两个独立内核，中间 `[B, 12288]` 卷积激活必须先写回 HBM 再读入，白白消耗大量带宽。生产级 **Fused Conv1D-GDN 内核** 通过五项底层技巧实现极致提速：

1. **片上 VMEM 零 HBM 交接与混合批处理**：卷积输出直接留在 VMEM 喂给 GDN，单个内核同时处理 Decode（带历史状态）、新 Prefill 与 Chunked Prefill（带状态）；Prefill 跨 64-token 块流转时，状态 $S$ 全程驻留 VMEM，仅在最末块结束后一次性刷回 HBM。
2. **Batched Decode 4× 向量化堆叠（`seq_tile_size = 4, chunk_size = 1`）**：
   - 将 4 条独立 Decode 序列堆叠为 `[4, 4, 1, 12288]`，同步执行深度卷积乘加，**将原本 75% 空转的 SIMD ALU 转化为有效算力（4× Compute/Cycle）**；
   - 卷积核权重仅加载一次并广播至 4 条序列，最大化寄存器复用；
   - 4 条序列同步拼接历史窗口 `[-3, -2, -1]` 与当前 Token `T0`，仅需**一条向量写指令切片 `lhs[:, 1:4]`** 即可同步更新全部 4 条序列的 `[4, 3, 1, 12288]` 卷积缓存；
   - 在满载的 SIMD 通道上执行**零谓词掩码（Zero-Masking）SiLU**，直接馈入 QKV 解混与并发 $L_2$ 归一化、$(\beta_t, g_t)$ 门控计算（全部在 VPU 上 4 序列并发执行）。
3. **异步双缓冲（`emit_pipeline`）与顺序状态步进**：
   - 外层 `emit_pipeline` 在处理当前 4 序列块（`pid = 0`）的同时，后台异步 DMA 预取下一个 4 序列块（`pid = 1`）的卷积与 GDN 状态；
   - 进入 GDN 状态矩阵更新时，转为**逐序列串行步进（`seq_tile_size` 循环）**，将活跃工作集显存严格封顶在**单个 `[64, 128, 128]` 状态矩阵**，精准规避 VMEM 容量溢出与寄存器 Spill。
4. **精确的 MXU / VPU 异构算力划分**：
   内核将 GDN 递推公式拆解到 TPU TensorCore 的两个并行执行单元上，使矩阵乘与逐元素向量更新高度重叠：

$$S_t^{[64,128,128]} = \underbrace{e^{g_t^{[64,1,1]}} \odot S_{t-1}^{[64,128,128]}}_{\textbf{VPU}} + \underbrace{K_t^{\top\,[64,128,1]} \otimes \!\left(\beta_t^{[64,1,1]} \odot \!\left(V_t^{[64,1,128]} - \overbrace{K_t^{[64,1,128]} S_{t-1}^{[64,128,128]}}^{\textbf{MXU}}\right)\right)}_{\textbf{VPU}}$$

$$O_t^{[64,128]} = \underbrace{Q_t^{[64,1,128]} S_t^{[64,128,128]}}_{\textbf{MXU}}$$

---

## 六、前沿 AgentX 工作负载与 GLM-5.2 (744B) 稀疏注意力系统案例

传统基准（如 8K/1K 或 1K/8K）假设请求彼此独立且上下文适中；但在真实的代码智能体（Coding Agent）生产环境中，工作负载呈现出截然不同的时间相关性与树状共享拓扑。

### 6.1 AgentX 真实编程轨迹特征（393 会话 / 68K 请求）

对 393 个真实编程会话、总计 68,000 次模型调用的统计分析，揭示了单代理与多代理两类核心访问模式：

| 负载维度 | 单代理模式（Single Agent） | 多代理模式（Multi Agent） |
| :--- | :--- | :--- |
| **执行拓扑** | `Prefill → Decode → Tool/Pause → Next Turn`（0 子代理），连续单链跨越 **7–225 轮** | `Lead Forks → 1–10 Subagents Parallel Loops → Join & Return Diffs`，**树状分叉拓扑** |
| **前缀复用与显存效应** | 极高前缀复用：**~98.7% KV Cache 命中率**，每轮仅新增约 **~1.6K** Prefill Tokens | 1–10 个并发子代理共享 **90K–180K 仓库根上下文 KV 前缀**，在 HBM 中实现 **~75% 显存压缩** |
| **输出与生命周期特征** | 短解码：**~440–530 output tokens/turn**（代码补丁、工具命令、测试脚本） | 短命工作代理：仅运行 **5–20 轮**，返回 Diff 后立即终止并释放私有页 |

<div class="intuition-box">
<div class="box-label">AgentX 对推理系统设计的三大刚性要求</div>

1. **多级 KV 缓存命中决定经济性**：近 99% 的前缀复用意味着 Prefill 算力不再是绝对主导，核心瓶颈转移到 **HBM + Host DRAM 多级 Prefix Caching 的命中率与换入带宽**；
2. **动态分叉/销毁压测分页管理器**：多代理瞬时分叉出 10 个子代理共享 180K 根页并快速销毁，要求分页表支持零拷贝写时共享与毫秒级页回收；
3. **超长上下文（100K–1M）下的稀疏注意力刚需**：面对 180K 甚至 1M 的代码仓库上下文，即便缓存全部命中，全量扫描 KV Cache 的 Decode 带宽成本也会压垮延迟，必须引入原生稀疏注意力机制。

</div>

### 6.2 GLM-5.2 (744B-A40B)：MLA + DeepSeek Sparse Attention (IndexShare) 与 TPU 实测

**GLM-5.2 (744B)** 是面向超长上下文代理任务的代表性前沿架构，其核心系统配置如下：

- **规模与混合稀疏结构**：总参数 **744B**，单步激活仅 **40B**；词表 **155k**，隐层维度 **6,144**，共 **78 层**，原生支持高达 **1M tokens** 上下文；
- **分层 FFN 设计**：**前 3 层**采用稠密 FFN（隐藏维 **12,288**）稳定浅层表征；其余 **75 层**采用 **256 专家 MoE**（单专家中间维 **2,048**，SwiGLU），每 Token 激活 **8 个路由专家 + 1 个共享专家**；
- **稀疏潜在注意力（MLA + DSA with IndexShare + Top-k Indexer / DCP）**：
  - 结合 **Multi-head Latent Attention（MLA）** 低秩压缩 KV 维度（参见 [Lecture 05](../lec05-llm-architecture/)），同时引入 **DeepSeek Sparse Attention（DSA）与 IndexShare**；
  - 轻量级 **Top-k Indexer**（在分布式上下文并行 DCP 下协同筛选）为当前 Token 动态挑出最相关的少量历史 Token 索引，使每个 Token **仅关注自身与被选中的关键历史 Token**，彻底打破 1M 上下文下全量 KV 扫描的带宽墙。

**TPU v7x + vLLM 实测性能（SemiAnalysis InferenceX · GLM-5.2/5.3 744B Agentic 负载）**：
- **集群配置**：8 颗 Ironwood 芯片（FP8 精度，**TEP16 / DCP16 + MTP 多词元投机预测**）；
- **高并发吞吐表现**：在并发度 48 下，单芯片吞吐高达 **17.7K tok/s/chip**（对应 P90 交互性 **20.3 tok/s/user**）；
- **低延迟交互弹性**：随着并发度下调，单用户 P90 生成速度最高可推升至 **~310 tok/s/user**（此时单芯片吞吐约 2.7K tok/s/chip）；
- **多级 KV 缓存命中率**：在真实 Agentic 流量下（`raiden → DRAM` 两级缓存），综合 KV 命中率达到 **94.7%**——其中 **92.4% 直接命中片上 TPU HBM**、**2.3% 命中主机 CPU DRAM**，极为逼近 **97.2%** 的理论命中上限！

<div class="takeaway">

**全讲核心系统设计准则总结**

1. **硬件-算子严格匹配**：稠密矩阵乘（GEMM、Prefill GDN、GMM）喂给 TensorCore 的 $256\times 256$ MXU；不规则索引收集、去重排归约与集合通信下沉给 SparseCore 的 16-lane 并行流引擎。
2. **用静态边界驯服动态负载**：XLA 编译依赖静态形状，vLLM TorchTPU 通过 `Bounded Dynamism`、定形 `-1` 填充 `block_table`、SMEM 预编译 `RPASchedule` 与 `pl.BoundedSlice`，在“零重编译”与“零无效填充计算”之间取得了完美平衡。
3. **分片与内核随并发度动态切换**：高并发用 `Attention DP + MoE EP` 搭配 SparseCore Gather + GMM v2 吃满屋顶线；低并发用 `Fused MoE Decode`（权重流式预取 + VMEM 持久化激活）和 `BatchedRPA` 压低单流延迟。
4. **架构级显存压缩 + 系统级前缀复用**：Qwen 3.5 的 3:1 GDN 混合架构与 GLM-5.2 的 MLA + DSA IndexShare，配合多级 HBM/DRAM Prefix Caching，共同将 100K–1M 级 Agentic 推理拉入高吞吐实时交互区间。

</div>

---

## 七、工程推导与核心自测

{% details 练习 1：定量推导 Qwen 3.5 在 TP=8 与 Attention DP=8 下的 8 核总 KV 容量差 %}

**题目**：假设单台 Ironwood 托盘（8 个逻辑 TPU 核）在扣除模型权重与运行时开销后，每个逻辑核可用于 KV Cache 的 HBM 空间为 $40\text{ GiB}$。在 FP8 精度、平均序列长度 8K（$8{,}192$ tokens）条件下，分别计算 Qwen 3.5 (397B) 在 `TP=8` 与 `Attention DP=8` 下整机最大并发请求数（忽略 GDN 的微小 $O(1)$ 状态）。

**推导与答案**：
1. 已由第 4.1 节算得，单条 8K 序列的完整非冗余 KV Cache 为：
   $$M_{\text{seq}} = 2 \times 15 \times 2 \times 256 \times 1\text{ B} \times 8{,}192 = 120\text{ MiB}$$
2. **在 `Attention DP=8` 下**：
   每条请求完整落在一个逻辑核上，无任何 KV 复制。单核可容纳：
   $$B_{\text{core}}^{\text{DP}} = \left\lfloor \frac{40 \times 1024\text{ MiB}}{120\text{ MiB}} \right\rfloor = 341\text{ 条序列}$$
   8 核整机总并发上限为 $8 \times 341 = \mathbf{2{,}728}$ 条 8K 序列。
3. **在 `TP=8` 下**：
   全模型仅有 2 个 KV 头，切分到 8 个核时每个核至少必须持有 1 个完整 KV 头（即每份 KV 头被复制到 4 个核），单核为每条全局共享序列需存储 $120\text{ MiB} / 2 = 60\text{ MiB}$。因为全部 8 核服务同一批请求，整机最大并发数受限于单核容量：
   $$B_{\text{total}}^{\text{TP}} = \left\lfloor \frac{40 \times 1024\text{ MiB}}{60\text{ MiB}} \right\rfloor = \mathbf{682}\text{ 条序列}$$
4. **结论**：$2{,}728 / 682 = \mathbf{4.0\times}$。由于 `TP=8` 导致 2 个 KV 头产生 4 倍物理冗余，切换到 `Attention DP=8` 直接将整机 KV 并发承载能力放大整整 **4 倍**。

{% enddetails %}

{% details 练习 2：为什么 SparseCore Ragged Gather 能达到 ~9.5× 加速，甚至超过理论 8× 有效数据量缩减？ %}

**题目**：在 8 核 EP 中，本地 64 个专家仅占总 512 个专家的 $1/8$（12.5%）。为什么 SparseCore Ragged Gather（93.785 μs）相比朴素 JAX Gather（894 μs）获得了约 **9.53×** 的实测加速，超过了单纯数据量减少的 8×？

**解析**：
加速来自**双重乘法效应**：
1. **数据量缩减（~8×）**：朴素 JAX `X[raw_indices]` 受限于静态输出形状，必须读写全部 81,920 行；SparseCore 仅按有效区间 `[start, end)`（实测 4 个 2,048-index 宏块 = 8,192 行，仅为全量的 $10\%$）执行搬运，跳过绝大部分无效索引。
2. **硬件访存效率提升（额外 ~1.2×–1.5×）**：TensorCore 的访存路径针对大块连续 `T(8, 128)` 张量优化，执行随机行 Gather 时会产生大量缓存行浪费与流水线气泡；而 SparseCore 通过 32 个独立的 16-lane Vector Subcores 并发发射 `pl.Indirect` 非连续 DMA，并用 2:1 子字打包 `T(8, 128)(2, 1)` 消除未对齐惩罚，将随机读取的有效 HBM 带宽利用率拉近物理极限。

{% enddetails %}

{% details 练习 3：Fused Conv1D+GDN 内核为何在 Conv1D 阶段采用 4 序列并发，却在 GDN 递推阶段退回逐序列循环？ %}

**题目**：在 `Fused Conv1D + GDN Decode` 内核中，输入被按 `seq_tile_size = 4` 分组进入 VMEM，卷积与 $Q/K$ 归一化均对 4 条序列并行执行，为什么进入 GDN 状态更新 $S_t$ 时反而要写一个顺序循环逐条序列处理？

**解析**：
直接算一下片上 VMEM 的工作集压力：
- **Conv1D 与预处理阶段**：单条序列的滑动窗口 `[4, 12288]` 在 BF16 下仅占 $4 \times 12288 \times 2\text{ B} = 96\text{ KiB}$，4 条序列叠加也仅 **384 KiB**；如果不堆叠 4 条序列，单条序列无法填满 TPU SIMD 通道，会导致 75% ALU 闲置。
- **GDN 状态更新阶段**：每条序列的关联状态矩阵 $S_t$ 形状为 `[64, 128, 128]`，FP32 精度下即占 **4 MiB**，加上双缓冲（当前块 + 下一块预取）与中间外积张量，若将 4 条序列的状态矩阵同时展开在 VMEM 与 64 个 VReg 中，活跃工作集将瞬间突破 32+ MiB 并触发灾难性的 **VMEM 溢出与寄存器 Spill**。
- **最优折中**：在轻量级的 Conv1D/VPU 预处理段用 4 序列向量化打满 ALU，在重量级的矩阵状态更新段逐序列步进并借助 `emit_pipeline` 异步双缓冲隐藏下一组 DMA 延迟，兼顾高利用率与零溢出。

{% enddetails %}

---

## 参考资料

- **SemiAnalysis InferenceX — Qwen 3.5 (397B-A17B) on TPU v7x**：[https://inferencex.semianalysis.com/inference/qwen-3-5?g_model=Qwen-3.5-397B-A17B](https://inferencex.semianalysis.com/inference/qwen-3-5?g_model=Qwen-3.5-397B-A17B)
- **SemiAnalysis Blog — TPU InferenceX Full Steam**：[https://inferencex.semianalysis.com/blog/tpu-inferencex-full-steam](https://inferencex.semianalysis.com/blog/tpu-inferencex-full-steam)
- **SemiAnalysis InferenceX — GLM-5.2 / 5.3 (744B) Agentic Benchmark**：[https://inferencex.semianalysis.com/infx/inference/glm-5-3](https://inferencex.semianalysis.com/infx/inference/glm-5-3)
- **Introducing TorchTPU (PyTorch Official Blog)**：[https://pytorch.org/blog/introducing-torchtpu/](https://pytorch.org/blog/introducing-torchtpu/)
- **vLLM TorchTPU Plugin & Pallas Kernels**：[https://github.com/vllm-project/vllm-torchtpu](https://github.com/vllm-project/vllm-torchtpu) · [vllm_torchtpu/kernels](https://github.com/vllm-project/vllm-torchtpu/tree/main/src/vllm_torchtpu/kernels)
- **MegaBlox GMM v2 Pallas Kernel (`gmm_v2.py`)**：[https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/megablox/gmm_v2.py](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/megablox/gmm_v2.py)
- **Qwen 3.5-397B-A17B-FP8 模型配置与 vLLM 实现**：[HuggingFace config.json](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8/blob/main/config.json) · [vLLM registry.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/registry.py) · [qwen3_5.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5.py) · [qwen3_next.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_next.py)
- **PagedAttention 原始论文（SOSP 2023）**：[https://arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)
- **GLM-5.2 IndexShare 架构解析**：[https://sebastianraschka.com/blog/2026/glm-5-2-indexshare.html](https://sebastianraschka.com/blog/2026/glm-5-2-indexshare.html)
