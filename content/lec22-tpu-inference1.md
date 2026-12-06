本讲为卡内基梅隆大学（CMU）11-868 Fall 2026 特邀讲座，由 Google CoreML Frameworks 团队的 Srinath Mandalapu 主讲，聚焦 Google TPU 平台（重点为 Ironwood / v7x）上的高性能大语言模型推理系统与自定义核函数工程。课程从 TPU Ironwood 的 TensorCore 与 SparseCore 双引擎微架构切入，梳理 `vLLM + TorchTPU + OpenXLA / Pallas` 全栈推理软件体系；以 8 核 TPU 上部署 397B 参数混合架构模型 **Qwen 3.5** 为主线，系统分析 `TP` 与 `Attention DP / MoE EP` 分片权衡、连续批处理与帕累托前沿基准，随后逐层拆解 **Ragged Page Attention（RPA）**、**BatchedRPA**、**SparseCore Gather-Reduce**、**GMM v2**、**Fused MoE Decode** 以及 **Fused Conv1D + Gated DeltaNet（GDN）** 等核心 Pallas 核函数实现，最后结合 **AgentX** 智能体代码负载与 **GLM-5.2（744B）** 展示面向长前缀复用与稀疏 MLA 注意力的前沿推理优化。

## 课程概览与 Qwen 3.5 推理引子（Slides 01–04）

### Slide 01 · 课程封面：TPU 上的高性能 LLM 推理

![Slide 01：TPU 上的高性能 LLM 推理课程封面](/assets/slides/lec22-tpu-inference1/slide-01.jpg)

- **讲义标题**：High-Performance LLM Inference on TPUs（TPU 上的高性能大语言模型推理）
- **主讲人**：Srinath Mandalapu
- **所属团队**：CoreML Frameworks - Google（Google 核心机器学习框架团队）

---

### Slide 02 · 课程议程（Agenda）

![Slide 02：课程六大主题议程总览](/assets/slides/lec22-tpu-inference1/slide-02.jpg)

1. **TPU 基础导论**（TPU Premier）
   - Ironwood（v7x，原页误拼为 `ronwood`）的 TensorCore 与 SparseCore 微架构。
2. **推理软件栈**（Inference Stack）
   - `vLLM + TorchTPU` 与 `OpenXLA / Pallas` 自定义核函数体系。
3. **案例研究：Qwen 3.5 397B**（Case Study: Qwen 3.5 397B）
   - 8 设备 8K/1K 基准测试与分片策略对比（`TP` 对比 `DP / EP`）。
4. **注意力核函数**（Attention Kernels）
   - 分页 KV Cache（Paged KV cache）、不规则分页注意力（Ragged Page Attention，RPA）与多通道批量分页注意力（BatchedRPA）。
5. **MoE 与线性注意力**（MoE & Linear Attention）
   - SparseCore 汇聚规约（gather-reduce）、分组矩阵乘法 `GMM v2`、融合 MoE（Fused MoE）以及 `Conv1D + GDN` 融合核函数。
6. **AgentX 智能体负载 —— 案例研究：GLM-5.2**（AgentX Workloads - Case Study - GLM5.2）
   - Top-k 索引器与上下文并行（Topk Indexer - DCP）；
   - 稀疏多头潜在注意力（Sparse MLA Attention）。

---

### Slide 03 · 案例引入：在 TPU 上部署 Qwen 3.5（397B）

![Slide 03：Qwen 3.5 397B 在 TPU v7x 上的 InferenceX 帕累托曲线与模型架构图](/assets/slides/lec22-tpu-inference1/slide-03.jpg)

- **参考链接**：[SemiAnalysis InferenceX —— Qwen 3.5 397B-A17B 基准测试](https://inferencex.semianalysis.com/inference/qwen-3-5?g_model=Qwen-3.5-397B-A17B)
- **左图解析（SemiAnalysis InferenceX 基准曲线）**：
  - 图表标题：`Qwen3.5 397B 8K / 1K Token Throughput per Chip vs. Median Interactivity`（更新日期 2026-10-22，来源：SemiAnalysis InferenceX）。
  - 横轴为中位交互速度 `Median Interactivity (tok/s/user)`（范围 0 至 240），纵轴为单芯片词元吞吐量 `Token Throughput per Chip (tok/s/chip)`（范围 0 至 18k）。
  - 蓝色曲线为 **TPU7x (vLLM)**（InferenceX 官方预览结果）：在高并发/低交互速度端，单芯片峰值吞吐逼近约 17k tok/s/chip；随着并发下降、单用户交互速度提升至约 215 tok/s/user，吞吐沿平滑的帕累托前沿递减至约 1.8k tok/s/chip。
- **右图解析（Qwen3.5 397B 架构示意图，来源：Sebastian Raschka）**：
  - **整体规格**：总参数 397B、512 个专家（每步激活 17B 参数），共 60 层（`60 × Layers`），词表大小 248k，嵌入维度 4096，支持上下文长度达 262k tokens；仅在注意力层使用部分旋转位置编码（Partial RoPE）。
  - **3:1 混合层交替比例**：每 4 层为一组循环——第 1 至第 3 层采用 `Linear attention + MoE`（Gated DeltaNet 线性注意力 + MoE），第 4 层采用 `Full attention + MoE`（Gated Attention 全注意力 + MoE）。
  - **子模块细节**（图中红框高亮核心优化目标）：
    - **Gated Attention**（右上）：输入经线性投影生成 $Q$、$K$、$V$ 及 Sigmoid 门控分支，对 $Q$、$K$ 施加 `QKNorm`（RMSNorm）后执行缩放点积注意力，乘以 Sigmoid Gate 并经输出线性层映射。
    - **Gated DeltaNet**（右下）：线性投影生成 $Q$、$K$、$V$、衰减系数 $\alpha$、更新门 $\beta$ 及 SiLU 门控分支；$Q$、$K$、$V$ 先经 **1D 卷积（Conv）**（红框标注），对 $Q$、$K$ 做 L2 Norm 后输入 **Gated Delta Rule** 状态更新模块，再经 RMSNorm、与 SiLU Gate 相乘并线性投影输出。
    - **MoE 模块**（主干红框）：取代标准 FFN，每层在 `RMSNorm 2` 之后执行稀疏专家路由计算。

---

### Slide 04 · 性能剖析：TPU 解码步的 XProf 执行时间线

![Slide 04：TPU Decode 单步执行的 XProf 剖析时间线](/assets/slides/lec22-tpu-inference1/slide-04.jpg)

- **主题**：Profiling the TPU Decode Step（剖析 TPU 解码步的执行特征）
- **XProf 追踪图要点解析**：
  - 顶部标尺展示一次完整解码步（Decode Step）的总耗时为 **25.814 ms**（时间区间约 1,905 ms 至 1,931 ms）。
  - 界面依次列出同一芯片上两个 TensorCore 设备（`/device:TPU:0 (pid 3)`、`/device:TPU:1 (pid 4)`）以及对应的 4 个 SparseCore（`TPU:0 SparseCore 0/1`、`TPU:1 SparseCore 0/1`）的执行轨道。
  - **核心同步与分层重复模式**：解码步起始处可见 `barrier-cores` 核间同步屏障；随后进入周期性密集排布的 `XLA Ops` 与 `Framework Name Scope` 条带，对应模型 60 层的逐层算子执行（其中可见 `/workspace/vllm-torchtpu/src/vllm_torchtpu/kernels... [177.729 us]` 等自定义核函数调用）。
  - **TensorCore 与 SparseCore 异构协同**：在下方 `TPU:0 SparseCore 0` 的 `Sparse Core Modules` 与 `SparseCore Offload Type` 轨道中，可以看到大量标注为 `OFF`（Offload）与 `O` 的绿色短块与 TensorCore 计算交错执行，直观呈现了 MoE 路由/收集与通信任务被卸载到 SparseCore 并行运行的真实硬件行为。

---

## 一、TPU Ironwood（v7x）硬件架构导论（Slides 05–12）

### Slide 05 · 章节导引：TPU 基础导论（TPU Premier）

![Slide 05：TPU Premier 章节封面](/assets/slides/lec22-tpu-inference1/slide-05.jpg)

本节开启第一部分 **TPU Premier**（TPU 基础导论），系统拆解 Google Ironwood（TPU v7x）的芯片拓扑、TensorCore 内存与矩阵指令流水，以及 SparseCore 的异构微架构。

---

### Slide 06 · TPU Ironwood（v7x）芯片与集群架构

![Slide 06：TPU Ironwood 架构框图、物理托盘照片与核心硬件规格](/assets/slides/lec22-tpu-inference1/slide-06.jpg)

- **芯片核心配置**：每颗 Ironwood TPU 芯片集成 **2 个 TensorCore**（张量核心）与 **4 个 SparseCore**（稀疏核心）。
- **宿主机托盘拓扑**：每个宿主机节点（Host Node）管理一块包含 **4 颗 Ironwood 芯片** 的单托盘（Single Tray，右下方展示 4 颗芯片并排排布的实物图）。
- **集群与单芯片关键硬件指标**：
  - **Pod 扩展规模**（Scale）：单 Pod 最高扩展至 **9,216 颗芯片**（9216 chips per pod）。
  - **峰值算力（单芯片）**（Peak Compute）：**2,307 TFLOPs**（BF16）与 **4,614 TFLOPs**（FP8）。
  - **显存容量与带宽（单芯片）**（Memory）：**192 GiB** HBM 容量，**7,380 GB/s** 显存带宽。
  - **芯片间高速互联（ICI）**（Inter-Chip Interconnect）：单芯片 **1,200 GB/s**（字节每秒）双向互联带宽。
  - **数据中心网络（DCN）**（Data Center Network）：单芯片 **100 Gb/s**（比特每秒）网络带宽。
- **左图微架构框图解析**：
  - 上方红框为 **High performance vector/matrix compute**（高性能向量/矩阵计算区），包含 2 个对称的 TensorCore，每个 TensorCore 内部配备 TCS（TensorCore Sequencer）、`VPU + Vmem`、2 个 `XLU` 与 2 个 `MXU`。
  - 中部紫框为 **Sparse Compute Engines**（稀疏计算引擎），共 4 个 SparseCore（每侧 2 个），紧邻 8 个 HBM3 控制器（每侧 4 个 `HBM3 Ctrl`）。
  - 底部绿框为 **Latest Gen HBM**（最新一代高带宽内存），包含 8 组 HBM3E 堆叠（8-Hi HBM3E Stack）。
  - 右侧蓝框为 **Fast, Scale-up (9216 chips) Interconnect**（面向 9216 芯片规模的高速纵向扩展互联），集成 ICI 路由器（ICR Router）、`6× Link stack` 与 `6×112G SerDes octals + PCS` 芯粒；左侧经 `PCIe Gen5 x16` 连接宿主机（Host），经 `PCIe Gen2 x1` 连接 `gBMC` 与 `Chip Manager`。

---

### Slide 07 · TPU TensorCore 抽象布局

![Slide 07：TPU TensorCore 抽象逻辑布局与数据通路](/assets/slides/lec22-tpu-inference1/slide-07.jpg)

- **图题**：Abstract layout of a TPU TensorCore（TPU TensorCore 抽象布局）。
- **核心功能单元解析**：
  - **标量单元**（Scalar Unit）：功能类似 CPU，负责向 VPU 和 MXU「派发」（dispatching）指令，并连接片上标量内存 **SMEM**（通过双向通道访问 HBM）。
  - **向量单元**（Vector Unit，VPU）：执行逐元素运算（例如激活函数），并负责将数据加载进 MXU；直接与片上向量内存 **VMEM**（Vector Memory）相连。
  - **矩阵乘法单元**（Matrix Multiply Unit，MXU）：专门执行高吞吐矩阵乘法，是整颗芯片 FLOP/s 峰值算力的核心引擎。
  - **高带宽内存**（High Bandwidth Memory，HBM）：片外主存，用于存放模型权重、激活值、优化器状态以及新批次数据等。
  - **HBM 带宽**（红色双向箭头）：位于 VMEM 与 HBM 之间，决定了数据进出计算单元的传输速率，是解码阶段最核心的物理瓶颈。

---

### Slide 08 · TPU 内存层级结构

![Slide 08：TPU v7 芯片拓扑与 TensorCore 四级存储层级结构](/assets/slides/lec22-tpu-inference1/slide-08.jpg)

本页给出单个 TensorCore 视角下的四级存储层级参数（注：单颗 v7x 芯片共 192 GiB HBM，分配到单个逻辑 TensorCore 视图约 95.9 GiB）：

- **HBM（95.9 GiB）**：海量片外主存，存放全局张量，必须通过异步 DMA（Async DMA）进行访问。
- **VMEM（64 MiB）**：高速片上暂存缓冲区（On-chip SRAM Staging Area），是向计算单元馈送数据的 DMA 传输主要目标。
- **SMEM（1,024 KiB）**：低延迟标量便笺式存储器（Scalar Scratchpad），用于管理动态 Gather 索引、内存指针与控制流。
- **VRegs（$64 \times [8 \times 128]$）**：64 个物理二维向量寄存器（每个寄存器包含 8 条子通道 sublanes × 128 条通道 lanes = 1,024 个元素），直接向 VPU 和 MXU 馈送数据。
- **右侧双图解析**：
  - 右上图（`TPU v7 Chip`）：单芯片包含多个异构核心——2 个绿色 TensorCore，每个下方配对 2 个红色 SparseCore。
  - 右下图（`TensorCore Architecture`）：展示完整数据流向——`HBM` 通过 `Asynchronous DMA` 流入 `VMEM`（再经 `Load/Store` 进入 `VRegs`，最终分别送入 `MXU` 执行矩阵乘与 `VPU` 执行向量运算），同时 `HBM` 也可流入 `SMEM` 驱动 `Scalar Unit`（负责控制流与地址计算，虚线箭头 `Controls` 协调向量与矩阵执行）。

---

### Slide 09 · TPU v7x 上的 256×256 FP32 矩阵乘法指令流水

![Slide 09：TPU v7x 256x256 FP32 矩阵乘法三阶段指令执行图解](/assets/slides/lec22-tpu-inference1/slide-09.jpg)

TPU v6e / v7x 的 MXU 脉动阵列扩展至 $256 \times 256$ 规格，而单条向量寄存器通道宽为 128，因此完整 $256 \times 256$ 矩阵乘法通过「低半区（列 `0..127`）+ 高半区（列 `128..255`）」配对指令完成：

- **推送阶段**（Push Phase）：通过 32 对 `vmatpushprep`（将权重列 `128..255` 写入 `SUBR`）与 `vmatpush_msra`（将权重列 `0..127` 写入 `MSRA`）指令，分批将完整的 $256 \times 256$ 权重分块加载并暂存到阵列缓冲区。
- **执行阶段**（Execution Phase）：先由 `tpu_vmatmulprep` 将左操作数（LHS）的列 `128..255` 暂存到 `MUBR`，紧接着由 `tpu_vmatmul_lgmr_msra_mrb` 通过 `VREG` 传入列 `0..127`，同时融合执行 `MSRA → GMR` 的权重切换加载并触发完整点积运算。
- **写回阶段**（Writeback Phase）：硬件将计算结果写入矩阵结果缓冲区（MRB）的槽位 0（`Out Lo`）与槽位 1（`Out Hi`），随后由 `tpu_vpop_mrb` 将二者依次出队到两个 `VREG` 中，拼成最终的 $8 \times 256$ 结果分块。
- **右侧图解**（`2. 256 × 256 Full (v6e, tpu7x)`）：左侧 `LHS (R × 256)` 由 `VREG (0..127)` 与 `MUBR (128..255)` 拼接而成，右乘 `GMR (256 × 256)`（左半 `MSR 0..127` + 右半 `SUBR 128..255`），产出 `Out Lo` 与 `Out Hi` 两个输出向量寄存器（`1× (256 × 256) Matmul: VREG + MUBR → 2 Output VREGs (Lo, Hi)`）。

---

### Slide 10 · TensorCore 架构总览（TC Summary）

![Slide 10：TensorCore 核心算力单元、存储层级与寄存器文件精细规格图](/assets/slides/lec22-tpu-inference1/slide-10.jpg)

- **核心计算组件**（Core Compute components）：`VPU`、`XLU`、`MXU`、`EUP`。
- **内存层级**（Memory Hierarchy）：`HBM`、`VMEM`、`SMEM` 以及 `IMEM`（指令存储器，Instruction Memory）。
- **寄存器文件**（Registers）：
  - $8 \times 128$ 向量寄存器（共 64 个寄存器）；
  - 掩码寄存器与谓词寄存器（Mask and predicate registers）；
  - 32 个标量寄存器（32 Scalar registers）。
- **右侧 TensorCore 详细硬件规格框图解析**（标注 `one of two per chip`，单芯片含 2 个 TensorCore）：
  - **顶层控制与同步**：
    - `scalar unit`（标量单元）：32 个寄存器，支持分支跳转，每个 VLIW 指令包含 2 个标量槽（`2 slots per bundle`）；
    - `SMEM`：1 MiB 标量字存储；
    - `sync flags`（同步标志）：4,096 个硬件计数器，用于异步 DMA 与核间同步。
  - **左侧 `vector unit`（向量单元）**：
    - 64 个向量寄存器，每个规格为 `8 sublanes × 128 lanes × 32 bits`（每寄存器 1,024 个值）；
    - 每条指令包提供 **4 个 ALU 槽**（`4 ALU slots per bundle`），对整条寄存器并行执行算术、比较与选择操作；
    - 配备 **16 个掩码寄存器**（mask registers）与 **14 个谓词寄存器**（predicate registers）；
    - 下接 VMEM 的向量读写通道为 `2 + 1 slots`（2 读 + 1 写或等效组合）。
  - **右侧推送/弹出专用单元**（`push / pop units`）：
    - `XLU`（Cross-Lane Unit）：跨通道转置（transpose）、旋转（rotate）与规约（reduce）；
    - `EUP`（Extended Unary Pipeline）：超越函数单元，执行 `exp`、`log`、`rsqrt`、`tanh`；
    - `MXU 0` 与 `MXU 1`：各为一套 $256 \times 256$ 脉动阵列（权重驻留、输入行流过，`weights in, rows through`）；
    - `result buffers`（结果缓冲区）：矩阵、跨通道及超越函数运算结果在此等待 `pop` 回向量寄存器。
  - **片上与片外存储**：
    - `VMEM`：64 MiB，按每行 128 个 32-bit 字组织；
    - `IMEM`：65,536 条 512-bit 宽 VLIW 指令包，每周期发射一条，无缓存（`no cache`），代码通过 `DMA: code` 从 HBM 搬入；
    - `HBM`：单芯片共 192 GB，由 2 个 TensorCore 与 4 个 SparseCore 共享；DMA 还可经 ICI 跨芯片读写远端芯片的 VMEM 或 HBM。

---

### Slide 11 · SparseCore 架构总览（Sparse Core Summary）

![Slide 11：SparseCore 多子核拓扑、流式调度与双层便笺存储架构](/assets/slides/lec22-tpu-inference1/slide-11.jpg)

- **芯片拓扑**（Chip Topology）：每颗 TPU 芯片集成 **2 或 4 个 SparseCore**，每个 SparseCore 内部包含多个独立子核（Subcores）。
- **1 个定序器 + 16 个计算瓦片**（1 Sequencer + 16 Tiles）：定序器（Sequencer）负责分派任务描述符（`dregs`），16 个计算瓦片（Tiles）运行并行数据流以掩盖 HBM 访问延迟——每个瓦片根据自身的 `tile_id` 切分并处理对应数据分片。
- **向量子核 / 瓦片**（Vector Subcores / Tiles）：在 **16 条并行通道**（$N = 16$）上执行 SIMD 向量运算，各子核间数据流相互隔离。
- **标量子核**（Scalar Subcore）：管理标量逻辑与动态索引计算，并编排 DMA 传输与数据流（Data Streams）。
- **内存层级**（Memory Hierarchy）：
  - **私有瓦片内存**（Private Tile Memory）：`TileSpmem`（512 KiB，组织为 $8{,}192 \times 16 \times 32\text{-bit}$）+ `SMEM`（2,048 个字）；各瓦片之间不直接共享私有内存。
  - **共享 SPMEM**（Shared SPMEM，8 MiB）：跨定序器与全部 16 个瓦片共享，但只能通过流（Streams）或 DMA 访问。
- **右侧架构图解析**：左侧 `Scalar Subcore` 挂载 `SMEM` 并经 DMA 连至底部 `HBM`；中部 `Vector Subcore 0, 1, ..., N` 通过黄色双向 `SIMD Lane` 上接 `Shared VMEM`（即 Shared SPMEM）、下接各自私有的 `VMEM`（TileSpmem），再经橙色 `DMA` 通路与 `HBM` 交互；右侧并列展示同一芯片上共用该 `HBM` 的 `TensorCore`。

---

### Slide 12 · TPU 芯片计算架构全景图（TensorCore + SparseCore 子系统）

![Slide 12：TPU 芯片计算架构全景图——TensorCore 与 SparseCore 子系统内部组件对照](/assets/slides/lec22-tpu-inference1/slide-12.jpg)

本页以统一图例（黄色框 = 工作内存 Working Memory，紫色框 = 异步单元 Asynchronous Unit，灰色框 = 同步单元 Synchronous Unit，层叠框 = 多实例 Cascaded boxes）完整呈现 TPU 芯片的两大异构计算子系统及片上/片外共享互联：

1. **左侧：TensorCore（多实例）**
   - **核心本地内存**（Core-Local Memory）：`IMEM`、`SMEM`、`VMEM`、`SFLAG`（同步标志）。
   - **指令发射**：`VLIW Instruction Dispatcher`（超长指令字派发器）。
   - **同步标量单元**（Scalar Units）：`Control Flow`（控制流）、`Scalar ALU`、`Scalar Load / Store`。
   - **异步 DMA 单元**（DMA Unit）：`DMA Engine`。
   - **同步向量单元**（Vector Units，VPU）：`Vector ALUs`、`Vector Load / Store`。
   - **异步专用单元**（Specialized Units）：`MXU`（Matrix Multiply Unit，多实例）、`XLU`（Cross-Lane Unit，多实例）、`EUP`（Extended Unary Pipeline）。
2. **右侧：SparseCore 子系统（SparseCore Subsystem，多实例）**
   - **SparseCore 定序器（SCS）**：
     - 本地内存（SCS Local Memory）：`SIMEM`、`SMEM`、`SFLAG`；
     - `VLIW Instruction Dispatcher` 与标量单元（`Control Flow`、`Scalar ALU`、`Scalar Load / Store`）；
     - 异步单元：`DMA Unit (DMA Engine)` 与 `Task Dispatch (Tile Task Dispatcher)`（紫色箭头向各 TEC 下发任务）。
   - **瓦片执行核（Tile Execute Core，TEC，16 个级联实例）**：
     - 瓦片本地内存（Tile-Local Memory）：`Tile SMEM`、`Tile SPMEM`、`Tile SFLAG`；
     - `VLIW Instruction Dispatcher`、标量单元、异步 `DMA / Stream (Stream Engine)`、向量单元（`Vector ALUs`、`Vector Load / Store`）以及异步专用单元 `XPU`（Cross-Lane Permute）与 `EUP`（Extended Unary Pipeline）。
   - **SparseCore 共享内存**（Shared Across SCS & All TEC Tiles）：`TIMEM`（瓦片指令存储器）与 `SPMEM`（共享便笺内存）。
3. **底部：芯片级共享内存与互联**（Chip-Wide Shared Memory & Interconnect）
   - `High-Bandwidth Memory (HBM)`（多堆叠实例）、`On-Chip & Inter-Chip Interconnect (OCI / ICI)` 与 `Data Center Network (DCN)`，双向连接 TensorCore 与 SparseCore 子系统。

---

## 二、TPU 推理软件栈：vLLM、TorchTPU 与 OpenXLA（Slides 13–16）

### Slide 13 · 章节导引：LLM 推理系统（LLM Inference）

![Slide 13：LLM Inference 章节封面](/assets/slides/lec22-tpu-inference1/slide-13.jpg)

本节进入第二部分 **LLM Inference**（大语言模型推理软件栈与系统架构），剖析上层 PyTorch/vLLM 生态如何无缝桥接至 OpenXLA 与 Pallas 底层核函数。

---

### Slide 14 · TPU 软件与编译栈（StableHLO / Mosaic / OpenXLA）

![Slide 14：TPU 软件前端、Pallas/Mosaic 旁路与 OpenXLA 编译链路](/assets/slides/lec22-tpu-inference1/slide-14.jpg)

- **高层框架前端**（High-Level Framework Frontends）：
  - **生态栈**（Ecosystem Stack）：涵盖 JAX、PyTorch（+ TorchTPU）、vLLM、SGLang（以及右图所示的 TorchRec、TorchTitan、Ray 等）。
  - **标准路径（StableHLO）**：图级框架直接降级（lower）为标准中间表示 **StableHLO**。
- **自定义核函数路径（Pallas & Mosaic）**：
  - **Pallas Kernels** 直接通过 **Mosaic** 降级；
  - 绕过高层 HLO 图变换，直接注入 **低级优化器（Low-Level Optimizer，LLO）**，确保手工精细调优的访存与调度不被高层图优化破坏。
- **OpenXLA 编译器核心**（OpenXLA Compiler Core）：
  - **图编译流**（Graph Flow）：`sHLO → HLO → HLO Optimizations → HLO → LLO`。
  - **核函数编译流**（Kernel Flow）：`Mosaic → LLO → LLO Optimizations → TPU Codegen`。
  - 两条路径在 LLO 层汇合，经 `LLO Optimizations` 与 `TPU Codegen` 生成最终面向物理 TPU 核心的 **TPU Executable** 可执行文件。

---

### Slide 15 · PyTorch 算子分发与 TorchTPU PrivateUse1 机制

![Slide 15：PyTorch ATen 算子分发器、PrivateUse1 拦截路径与示例代码](/assets/slides/lec22-tpu-inference1/slide-15.jpg)

- **核心机制**（The Core Mechanism）：
  - **ATen**（`aten::`）：PyTorch 的底层 C++ 算子库，包含约 2,000 个基础算子（如矩阵乘、加法、卷积等）。
  - **分发器**（The Dispatcher）：检查输入张量所处的设备位置（CPU、CUDA 或 TPU），将算子调用动态路由至对应后端实现。
- **TorchTPU：基于 `PrivateUse1` 的原生 ATen 分发**：
  - 为约 **450 个核心 ATen 算子** 实现了前向与反向执行；
  - 对于位于 TPU 上的张量，PyTorch 分发器通过扩展后端键 `PrivateUse1` 拦截调用，并将其直接路由至 TorchTPU 的 C++ 分发表（Dispatch Table）；
  - 分发后的算子要么降级为 **StableHLO** 计算图，要么路由至自定义的 **Pallas** 核函数。
- **左下角代码示例**：

```python
torch.rename_privateuse1_backend("tpu")

a = torch.randn(2048, 4096, device="tpu")
b = torch.randn(4096, 4096, device="tpu")

# Intercepted by PrivateUse1 -> Routed to TorchTPU C++
# Lowered to StableHLO/Pallas
c = torch.matmul(a, b)
```

- **右侧路由流程图解析**：用户代码调用 `torch.add(a, b)` 进入 `PyTorch Dispatcher (Central Routing Engine)`，检查张量设备与上下文键（Tensor Device & Context Keys）后分为三路——`[CPU Tensor]` 走 `CPU Kernel (AVX / Vectorized)`，`[CUDA Tensor]` 走 `CUDA Kernel (cuBLAS / CUTLASS)`，`[TPU Tensor]` 经 `TorchTPU (via PrivateUse1)` 降级至 `StableHLO / Pallas` 并执行于 `TPU Hardware`。

---

### Slide 16 · vLLM TorchTPU 端到端五层架构栈

![Slide 16：vLLM TorchTPU 端到端五层架构栈与职责分工表](/assets/slides/lec22-tpu-inference1/slide-16.jpg)

| 层级（Layer） | 组件（Stack Component） | 交接接口（Handoff Interface） | 核心职责（Core Responsibilities） |
| :--- | :--- | :--- | :--- |
| **Layer 1** | **Upstream vLLM**（上游 vLLM） | `vllm.platform_plugins` | 1. **服务核心**：标准 API 服务、CLI、请求调度器与连续批处理（Continuous Batching）。<br>2. **模型复用**：直接运行原生 PyTorch 模型定义，无需任何 JAX 重写。 |
| **Layer 2** | **vllm-torchtpu Plugin**（插件层） | `torch.compile` / `PrivateUse1` | 1. **平台适配**：采用与 GPU Runner 一致的「单设备单进程（1-process-per-device）」Worker 架构。<br>2. **自定义核函数**：注入 Pallas Paged Attention、MoE 核函数以及 TPU Sync 零拷贝卸载。 |
| **Layer 3** | **TorchTPU Runtime**（运行时） | `StableHLO` / `Mosaic` | 1. **ATen 降级**：在 Eager（`DeferAndFuse` 延迟融合）与编译模式下支持约 450 个核心 ATen 算子。<br>2. **有界动态性**（Bounded Dynamism）：利用带上限的动态形状消除 XLA 计算图重编译。 |
| **Layer 4** | **XLA & PjRT**（编译器与执行客户端） | `TPU Executable Binary` | 1. **编译器**：执行 HLO 图变换、算子融合（Fusion Passes）以及 LLO 代码生成。<br>2. **C++ PjRT Client**：通过 `PjRTBuffer` 句柄调度异步执行。 |
| **Layer 5** | **TPU Silicon**（物理芯片） | `Physical Hardware (v7x)` | 1. **双引擎芯片**：TensorCore 脉动阵列 MXU 负责稠密 GEMM。<br>2. **SparseCore**：专门加速集合通信与 Gather 访存操作。<br>3. **互联与显存**：高带宽 HBM 配合光互联 ICI（Inter-Chip Interconnect）。 |

---

## 三、案例研究：8 核 TPU 上的 Qwen 3.5（397B MoE）分片与调度（Slides 17–32）

### Slide 17 · 8 个 TPU 核心上的 Qwen 3.5（397B MoE）vLLM 推理蓝图

![Slide 17：8 核 TPU 上 Qwen 3.5 397B MoE 推理的硬件拓扑、核函数路线图与代码参考](/assets/slides/lec22-tpu-inference1/slide-17.jpg)

- **目标硬件拓扑**（Target Hardware Topology）：
  - 单宿主机执行引擎，配备 **4 颗物理 TPU GFC 芯片**；
  - 逻辑切分为 **8 个独立执行核心 / TPU 设备**（每芯片 2 个 TensorCore）以供分布式调度。
- **核函数研发路线图**（Kernel Development Roadmap）：
  - 针对内存带宽瓶颈定制 Pallas 核函数；
  - 核心攻关方向：**Ragged Page Attention（RPA）与 Batched RPA**、**MoE 分组矩阵乘法（GMM）**、**SparseCore Scatter-Gather / Reduce** 以及 **Conv1D 与线性注意力原语**。
- **推理服务栈**（Inference Serving Stack）：
  - 由统一的 **vLLM** 引擎管理动态请求批处理、PagedAttention 块表（Block Tables）以及面向全部 8 台设备的执行分发。
- **开源代码与模型配置参考**：
  - [Qwen3.5-397B-A17B-FP8 config.json](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8/blob/main/config.json)
  - [vLLM 模型注册表 registry.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/registry.py)
  - [vLLM Qwen 3.5 实现 qwen3_5.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5.py)
  - [vLLM Qwen 3 Next 解码层 qwen3_next.py（Qwen3NextDecoderLayer）](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_next.py)

---

### Slide 18 · 混合层架构：3:1 的 Gated DeltaNet 与 Gated Attention 交替设计

![Slide 18：Qwen 3.5 的 3:1 混合层结构与两类层的计算访存特征分化](/assets/slides/lec22-tpu-inference1/slide-18.jpg)

- **模型规模与基本结构**（Model Scale & Structure）：
  - 总计 397B 参数的 MoE 模型，分布于 **60 层** 之中；
  - 上下文窗口容量高达 **262k tokens**；
  - 隐藏维度 $d_{\text{model}} = 4096$，注意力头维度 $d_{\text{head}} = 256$。
- **3:1 交替层结构**（Structural 3:1 Layer Alternation）：
  - 每 4 层组成一个结构块，交替排布 **3 层 Gated DeltaNet** 与 **1 层 Gated Attention**。
- **两类层的工作负载分化**（Layer Workload Divergence）：
  - **Gated DeltaNet（占 75% 的层，即 45 层）**：采用线性注意力机制，维护常量级显存占用的状态更新；在 Prefill 阶段主要受计算瓶颈（compute-bound）主导。
  - **Gated Attention（占 25% 的层，即 15 层）**：采用完整的二次复杂度分组查询注意力（GQA，16:1 分组比，32 个 $Q$ 头、2 个 $KV$ 头），专门承担全局词元交互与长历史 KV 检索任务。
- **右侧配图**：复用 Qwen 3.5（397B）架构图，直观对应 60 层内 `3:1 Ratio` 交替结构与 Gated Attention / Gated DeltaNet 两类子层的内部数据流。

---

### Slide 19 · Gated Attention 分片策略对比：TP=8 与 Attention DP=8

![Slide 19：Gated Attention 在 8 核 TPU 上采用 TP=8 与 Attention DP=8 的五维对比表](/assets/slides/lec22-tpu-inference1/slide-19.jpg)

对于仅包含 **2 个 KV 头** 的 Gated Attention 层，在 8 核 TPU 上对比两种并行切分策略：

| 架构维度（Architectural Dimension） | 策略一：张量并行（TP=8） | 策略二：注意力数据并行（Attention DP=8） |
| :--- | :--- | :--- |
| **请求分配**（Request Allocation） | 单个请求拆分到全部 8 个设备共同处理 | 请求级路由（如设备 0 → 请求 A，设备 1 → 请求 B） |
| **Query 头分配**（Query Head Allocation） | 每设备分得 4 个 $Q$ 头（$32 / 8$） | 整体保留：每个核心本地拥有全部 32 个 $Q$ 头 |
| **KV 头切分**（KV Head Partitioning） | **分数级切分**（每设备 $0.25$ 头）：1 个 KV 头被迫在 4 个设备上冗余复制 | 整体保留：每个核心本地拥有完整的 2 个 KV 头 |
| **HBM 缓存占用**（HBM Cache Footprint） | 高冗余消耗：KV 跨芯片重复存储，严重压缩最大批处理容量 | 最优缓存划分：每个请求独占映射唯一的 KV Cache 物理页 |
| **集合通信开销**（Collective Overhead） | 每个注意力层末尾均需执行一次 `All-Reduce` | **零集合通信网络开销** |

---

### Slide 20 · 混合专家模型（MoE）的核心动机

![Slide 20：大模型的扩展困境与 MoE 稀疏激活解决方案示意图](/assets/slides/lec22-tpu-inference1/slide-20.jpg)

- **超大模型面临的挑战**（The Challenge with Large Models）：
  - **容量需求增长**（Growing Demands）：大语言模型需要海量参数容量来学习复杂语言与推理模式。
  - **扩展成本高昂**（Costly Scaling）：单纯扩大稠密 MLP 的尺寸会导致推理计算量急剧攀升，使超大模型在生产中难以落地。
- **MoE 解决方案**（The MoE Solution）：
  - **海量容量与高效计算兼得**（Massive Capacity, Efficient Computation）：MoE 显著扩充模型总参数量，而不引起单词元推理计算开销的等比例上升。
  - **稀疏激活**（Sparse Activation）：不再为每个词元激活一个巨型 MLP，而是仅路由并激活一小部分相关的「专家」（较小的独立 MLP）。
  - **专家特化**（Expert Specialization）：不同专家能够自主学习处理特定类型的数据或任务，从而带来更高的学习效率与更优的模型性能。
- **右上示意图解析**：左侧对比稠密模型（Dense Model，单块 `FFNN`）与稀疏模型（Sparse Model，将 `FFNN` 替换为 `FFNN 1..4` 多个专家）；右侧展示 `MoE Layer` 内部通过 `Router` 权重 $W$ 计算 $H(x)$、经 `Softmax` 得到门控权重 $G(x)$、选择对应专家输出 $E(x)$ 并加权求和的流程。

---

### Slide 21 · MoE 核心组件详解（Qwen 3.5 规格）

![Slide 21：Qwen 3.5 的 512 路由专家、1 共享专家配置、维度与输出融合公式](/assets/slides/lec22-tpu-inference1/slide-21.jpg)

- **专家规模与 Top-10 路由**（Expert Scaling & Top-10 Routing）：
  - 共 **512 个路由专家**（$d_{\text{model}} = 4096$）；
  - 路由矩阵形状为 `[4096, 512]`，为每个词元动态激活 **Top-10 专家**；
  - **1 个共享专家**（始终激活，always active）：处理每一个输入词元，用于捕获全局通用表征。
- **MLP 维度与 SwiGLU 计算**（MLP Dimensions & SwiGLU Compute）：
  - 门控 + 上投影融合权重 `Gate + Up`（$W_{13}$）：形状 `[512, 4096, 2048]`，计算 $\operatorname{SiLU}(\text{Gate}) \odot \text{Up}$；
  - 下投影权重 `Down Projection`（$W_2$）：形状 `[512, 1024, 4096]`。
- **输出融合**（Output Fusion）：
  - 将选中的 10 个路由专家输出按路由器 Softmax 权重 $s_i$ 加权求和；
  - 叠加经专用权重因子 $w_{\text{shared}}$ 缩放后的共享专家输出：

$$\text{Token } X \longrightarrow \left[\sum_{i=1}^{10} s_i \cdot \operatorname{Expert}_i(X)\right] + \left(w_{\text{shared}} \cdot \operatorname{SharedExpert}(X)\right)$$

- **右侧示意图**：展示输入 $X$ 进入 MoE 层后，经 `Router (W) → H(x) → Softmax → G(x)` 激活对应 `FFNN` 得到 $E(x)$，再与 $G(x)$ 相乘输出 $y$ 的过程。

---

### Slide 22 · MoE 架构基础与通用工作流

![Slide 22：MoE 通用工作原理、Gemini S 32 专家示例与简化执行流](/assets/slides/lec22-tpu-inference1/slide-22.jpg)

- **工作原理**（How it Works）：MoE 层用一组专业化的「专家」及其选择机制取代单一的巨型 MLP。
  - **多专家结构**（Multiple Experts）：每个 Transformer 层包含多个独立的 MLP 块；例如在 Gemini S MoE 中共设有 **32 个专家**。
  - **路由机制**（Routing Mechanism / Router）：一个可学习组件，评估每个输入词元并决定 32 个专家中最相关的 1 或 2 个，由形状为 $[d_{\text{model}}, \text{experts}]$ 的权重矩阵（例如 `[4096, 32]`）驱动。
  - **稀疏激活**（Sparse Activation）：只有被选中的专家会处理该词元，相较激活单一巨型 MLP 大幅削减有效计算量，最终再将各选中专家的输出合并。
- **简化执行流**（Simplified Flow）：
  - `Input Token → Router → Select Top Experts → Experts Process → Combine Outputs → Layer Output`（输入词元 → 路由器 → 选取 Top 专家 → 专家计算 → 合并输出 → 层输出）。

---

### Slide 23 · MoE 路由拓扑与跨设备集合通信

![Slide 23：8 核 TPU 上 512 专家的两种路由与集合通信拓扑方案对比](/assets/slides/lec22-tpu-inference1/slide-23.jpg)

- **集群专家排布**（Cluster Expert Layout）：
  - 共 512 个稀疏专家均匀映射至 8 个 TPU 核心 → **每设备承载 64 个本地专家**。
- **路由拓扑选项**（Routing Topology Options）：
  - **方案 A：动态重排**（Dynamic Shuffling，`All-to-All → Local MoE → All-to-All`）
    - 词元直接路由至托管其目标 Top-$k$ 专家的设备，在本地完成专家计算后，再经第二次 `All-to-All` 重排回源设备。
    - **优缺点**：消除了冗余计算；但对跨芯片点对点通信延迟以及动态负载不均衡高度敏感。
  - **方案 B：全量词元复制**（Full Token Replication，`All-Gather → Local MoE → Reduce-Scatter`）
    - 先通过一次 `All-Gather` 在集群范围内复制全部词元激活值；每个核心仅掩码筛选分配给自身 64 个本地专家的词元进行计算，最后通过 `Reduce-Scatter` 归约聚合。
    - **优缺点**：避免了不规则点对点路由的通信与同步开销，代价是需要更高的本地激活值显存占用。

---

### Slide 24 · 8 核 TPU 上的 MoE 分片策略对比：TP 模式与 EP 模式

![Slide 24：8 核 TPU 上 MoE 采用 TP 模式与 EP 模式的四维对比表](/assets/slides/lec22-tpu-inference1/slide-24.jpg)

基本规格：`512 Experts | Hidden Dim: 4096 | W_13: [4096, 2048] (Gate+Up) | W_2: [1024, 4096] (Down)`。

| 对比维度（Dimension） | 张量并行（TP Mode） | 专家并行（EP Mode） |
| :--- | :--- | :--- |
| **权重分布**（Weight Distribution） | 全部 512 个专家均存于每个核心；权重沿中间隐藏维切分 8 份：<br>`W13 → [512, 4096, 128 gate + 128 up]`<br>`W2 → [512, 128, 4096]` | 每核心持有 64 个完整专家（$512 / 8$）；每个本地专家权重不切分：<br>`W13 → [64, 4096, 2048]`<br>`W2 → [64, 1024, 4096]` |
| **词元摄入与路由**（Token Ingestion & Routing） | 1. 词元跨芯片复制（在 TP Attention 下已处于本地，无需 `All-Gather`）；<br>2. 按顺序汇聚分配给各专家的词元；<br>3. 无跨芯片词元分发网络通信调用。 | 1. 词元经两条路径之一路由至目标专家所在核；<br>2. **路径 A（All-to-All）**：将路由词元分发至目标核心；<br>3. **路径 B（All-Gather）**：复制全部词元，并在本地筛选属于 64 个专家的词元。 |
| **本地计算**（`W13 → SwiGLU → W2`） | 为本地所有专家计算切分后的 **128 维** 通道分片 | 为本地 64 个专家计算完整的 **1024 维** 通道 |
| **输出聚合与集合通信**（Output Aggregation & Collectives） | 1. 本地对每个词元的 Top-$k$ 专家结果求和；<br>2. 跨全部 8 核执行全局 **All-Reduce** 累加各核心的部分通道投影结果。 | 1. **路径 A**：经 `All-to-All` 返程重排 → 本地 Top-$k$ 合并；<br>2. **路径 B**：本地 Top-$k$ 合并 → 经全局 **Reduce-Scatter** 聚合回源设备。 |

---

### Slide 25 · 组合分片方案一：Attention TP=8 + MoE EP=8

![Slide 25：单机 4 芯片 8 核上的 Attention TP=8 与 MoE EP=8 拓扑流图](/assets/slides/lec22-tpu-inference1/slide-25.jpg)

本页以架构拓扑图展示单宿主机（4 颗物理芯片，红框标出 `TPU 0` 与 `TPU 1` 同属 `1 Chip`）上采用 **TP=8（Attention）+ EP=8（MoE）** 策略的数据流：

1. **请求入口**：顶部单个请求（`Single Request`）被同时广播切分到 `TPU 0` 至 `TPU 7` 全部 8 个核心。
2. **注意力层**：每个核心执行 `1/8 Attention`（负责 4 个 $Q$ 头与 1 个复制的 $KV$ 头：`4 q_h, 1 kv_h`）。
3. **注意力归约**：跨 8 核执行 `Attention - All Reduce`，使每个核心获得完整的隐藏状态激活（此时所有词元已在各核本地就绪）。
4. **MoE 层**：每个核心持有 `1/8 Experts`（64 个本地专家，构成 `1/8 MoE`），筛选并计算发往自身本地专家的词元。
5. **MoE 归约与输出**：跨 8 核执行 `MoE - All Reduce` 汇总各核心贡献的专家输出，最终汇集成 `Single Response`。该模式主打低单请求延迟，但存在 KV Cache 冗余复制与每层两次 `All-Reduce` 的带宽代价。

---

### Slide 26 · 组合分片方案二：Attention DP=8 + MoE EP=8

![Slide 26：单机 4 芯片 8 核上的 Attention DP=8 与 MoE EP=8 拓扑流图](/assets/slides/lec22-tpu-inference1/slide-26.jpg)

本页对比展示单宿主机（4 颗芯片、8 个 TPU 核心）上采用 **DP=8（Attention）+ EP=8（MoE）** 策略的高吞吐拓扑流：

1. **请求负载均衡**：顶部由请求负载均衡器（`Request Load Balancer`）将不同并发请求独立分发至 `TPU 0` 至 `TPU 7`。
2. **数据并行注意力**：每个核心独立服务分配给自己的请求子集（注：图标沿用 `1/8 Attention` 标注批次占比，但核心内保留完整的 `32 q_h, 2 kv_h`），**无需任何 KV 复制，也无需 Attention 后的 `All-Reduce`**。
3. **MoE 词元全汇聚**：跨 8 核执行 `MoE - All Gather Tokens`，将各核处理的请求词元汇聚成全局词元集合。
4. **专家并行计算**：8 个核心各自运行本地 `1/8 Experts`（64 个完整专家）。
5. **MoE 规约散射与独立响应**：通过 `MoE - Scatter Reduce`（即 Reduce-Scatter）在聚合各专家输出的同时直接将结果按原请求归属发回对应 TPU 核心，8 个核心并行输出各自的 `Response`。该方案显著提升批量容量与整体吞吐量。

---

### Slide 27 · Qwen 3.5 的 Gated DeltaNet（GDN）架构详解

![Slide 27：Qwen 3.5 Gated DeltaNet 的层占比、头配置、Conv1D 与 O(1) 状态机制](/assets/slides/lec22-tpu-inference1/slide-27.jpg)

- **层分配与注意力头拓扑**（Layer Allocation & Head Topology）：
  - **层分布**：60 层中有 **45 层（75%）** 使用 Gated DeltaNet，仅 15 层保留二次复杂度全注意力。
  - **头维度拆解**（$d_k = 128, d_v = 128$）：
    - 16 个 Query（$Q$）头：$16 \times 128 = 2048$；
    - 16 个 Key（$K$）头：$16 \times 128 = 2048$；
    - 64 个 Value（$V$）头：$64 \times 128 = 8192$；
    - 拼接后的 `[Q, K, V]` 总投影宽度为 **12,288**。
- **阶段一：融合一维卷积**（Stage 1: Fused Conv1D, $k = 4$）：
  - 在完整的拼接投影上施加核宽 $k = 4$ 的一维因果卷积，以捕获局部序列上下文。
  - **Conv1D 状态缓冲**（Conv1D State Buffer）：跨全部通道缓存前 3 个历史词元，每层形状为 `[3, 12288]`。
- **阶段二：结合律线性注意力**（Stage 2: Associative Linear Attention，$Q(K^{\top} V)$）：
  - 移除 Softmax，利用矩阵乘法结合律计算 $Q(K^{\top} V)$，彻底消除随上下文长度线性增长的 KV Cache 显存开销。
  - **GDN 循环状态（$S$）**：跨全部 64 个 Value 头维护，每层形状为 **`[64, 128, 128]`**（每个头为一个 $128 \times 128$ 状态矩阵）。
  - **$O(1)$ 显存占用**：无论服务 1K 还是 256K 上下文长度，单序列的状态内存分配严格保持常量不变。

---

### Slide 28 · GDN 执行机制：Prefill 与 Decode 阶段对比

![Slide 28：GDN 的 Delta Rule 状态更新公式、Decode 与 Prefill 分块策略及输出投影](/assets/slides/lec22-tpu-inference1/slide-28.jpg)

- **Delta Rule 数学公式**（Delta Rule Formulation）：

$$S_t = e^{g_t} S_{t-1} + \beta_t K_t^{\top} \left(V_t - K_t S_{t-1}\right) \quad \Big| \quad O_t = Q_t \cdot S_t$$

  - 其中 $e^{g_t}$ 表示指数衰减因子（exponential decay）；
  - $\beta_t (V_t - K_t S_{t-1})$ 为误差修正残差项（error-correction residual），用于抑制状态矩阵无限累积爆炸。
- **Decode 阶段（单词元 —— 延迟与访存受限）**：
  - 将新到来的 `[Q, K, V]` 与滚动 3 词元历史缓冲做一维卷积，并更新 `[3, 12288]` 卷积状态；
  - **原地循环更新**（In-Place Recurrence）：计算当前词元输出并直接原地覆写 `[64, 128, 128]` 状态矩阵（$O(1)$ 显存占用，主要受限于显存访问延迟）。
- **Prefill 阶段（多词元提示词 —— 计算受限）**：
  - **分块并行化**（Chunking）：将串行逐词元循环改写为 **64 词元并行块**（64-token parallel chunks）；
  - 将顺序状态更新转化为高算术强度的稠密矩阵乘法，充分打满 TensorCore 的 MXU 算力。
- **输出投影**（Output Projection）：
  - 16 个 $Q$ 头按 `1:4` 比例广播映射到 64 个 $V$ 头 → 拼接全部 64 个头的输出 `[64 × 128 = 8192]` → 经输出权重矩阵 $W_o$（形状 `[8192, 4096]`）线性投影回模型隐藏维度 4096。

---

### Slide 29 · Gated DeltaNet 分片策略对比：TP=8 与 Attention DP=8

![Slide 29：Gated DeltaNet 在 TP=8 与 Attention DP=8 下的六维分片对照表](/assets/slides/lec22-tpu-inference1/slide-29.jpg)

| 分片维度（Sharding Dimension） | 张量并行（TP=8） | 注意力数据并行（Attention DP=8） |
| :--- | :--- | :--- |
| **请求分配**（Request Allocation） | 单个请求切分到全部 8 台 TPU 设备 | 请求级路由（设备 $k \to$ 请求 $k$） |
| **头切分方式**（Head Partitioning） | 每设备 2 个 $Q$ 头与 8 个 $V$ 头（$16/8$ 与 $64/8$） | 每核心本地持有全部 16 个 $Q$ 头与 64 个 $V$ 头 |
| **权重投影切分**（Weight Projections） | $W_{qkv}$ 按列切分（column-wise），$W_o$ 按行切分（row-wise） | 每台设备保存完整、未切分的 $W_{qkv}$ 与 $W_o$ 权重 |
| **Conv1D 与 GDN 状态**（States） | 分片状态：卷积缓冲 `[3, 1536]`，GDN 状态每核 `[8, 128, 128]` | 完整状态：卷积缓冲 `[3, 12288]`，GDN 状态每核 `[64, 128, 128]` |
| **注意力输出**（Attention Output） | 每核计算本地 8 个 $V$ 头（$8 \times 128 = 1{,}024$） | 每核计算全部 64 个 $V$ 头（$64 \times 128 = 8{,}192$） |
| **集合通信开销**（Collective Overhead） | 每层需执行一次 `All-Reduce` 以累加部分输出 | **零集合通信网络开销** |

---

### Slide 30 · 连续批处理（Continuous Batching）与混合模式打包

![Slide 30：混合模式执行、零气泡连续批处理与 max_batched_tokens 调度边界](/assets/slides/lec22-tpu-inference1/slide-30.jpg)

- **混合模式执行**（Mixed-Mode Execution）：
  - 将**计算受限的 Prefill** 与**访存受限的 Decode** 压缩打包进同一个执行步（Single Execution Step）；
  - 调度器不再将提示词摄入与词元生成拆分为彼此隔离的独立批次，而是协同混排以均衡算力与显存带宽利用率。
- **连续批处理（零空闲气泡）**（Continuous Batching, Zero Idle Bubbles）：
  - 生成结束的序列立即退出批次——新请求在紧邻的下一个执行步即可接管释放出的槽位，彻底消除传统静态批处理的尾延迟空闲气泡。
- **硬调度边界**（Hard Scheduler Boundary，`max_batched_tokens = 8,192`）：
  - 每步满足配置约束：$\sum(\text{Active Decode Tokens}) + \sum(\text{Chunked Prefill Tokens}) \le 8192$；
  - **优先级 1**（Priority 1）：优先为所有活跃的 1-token Decode 请求分配名额，严格保障低词元生成延迟（TPOT）；
  - **优先级 2**（Priority 2）：将剩余词元预算切分给分块预填充（Chunked Prefill）提示词块，以充分打满 TPU 计算核心。

---

### Slide 31 · 吞吐量与并发扩展基准测试方法

![Slide 31：帕累托前沿权衡、非对称长短负载配置与并发扩展阶梯](/assets/slides/lec22-tpu-inference1/slide-31.jpg)

- **帕累托前沿权衡**（Pareto Frontier Trade-Off）：
  - **系统效率**（System Efficiency）：聚合吞吐量（`Tokens/Chip/Sec`）。
  - **用户体验**（User Experience）：单流生成速度 / 交互性（`Tokens/Sec/User`）。
  - **优化目标**：在保持亚秒级词元延迟的前提下，最大化单芯片词元吞吐密度。
- **非对称工作负载画像**（Workload Asymmetry Profiles）：
  - **8K Prefill / 1K Decode**：重输入型负载，重点压测计算受限的分块 Prefill 算力效率。
  - **1K Prefill / 8K Decode**：长文本输出型负载，重点压测高并发 Decode 下的显存带宽利用率（MBU）。
- **并发扩展阶梯**（Concurrency Scaling Ladder）：
  - 沿 `64 → 128 → 256 → 512` 并发流逐级扫描，用以暴露 KV Cache 分页碎片化问题以及计算核心饱和点。

---

### Slide 32 · 帕累托前沿：Qwen 3.5 397B 的吞吐量与交互速度对比

![Slide 32：Qwen 3.5 397B FP8 8K/1K 场景下 TPU v7x 与 NVIDIA B200/B300 的帕累托前沿对比](/assets/slides/lec22-tpu-inference1/slide-32.jpg)

- **正文要点**：
  - 在 **Qwen 3.5 397B（FP8，8K/1K，No MTP）** 测试中，帕累托曲线刻画了单加速器词元吞吐量与用户交互速度之间的权衡关系。
  - 运行 vLLM 的 **TPU v7x** 峰值吞吐突破 **9k tokens/accelerator**，追平乃至超越运行 SGLang 的 **NVIDIA B200** 与 **B300**，并在整条延迟曲线上保持高度竞争力。
- **图表细节解析**：
  - 纵轴：`Token Throughput per Accelerator (tok/s/accelerator)`（0 至 10k）；横轴：`Interactivity (tok/s/user)`（0 至 180）。
  - 三条曲线分别为浅绿色 `B300 (SGLang)`、深绿色 `B200 (SGLang)` 与蓝色 `TPU7x (vLLM)`。在左侧高吞吐端（约 18 tok/s/user），蓝色 TPU7x 曲线跃升至约 9.4k tok/s/accelerator，超过 B200/B300（约 8.9k）；向右侧高交互速度延伸（至 130+ tok/s/user），三条曲线紧密并行贴近。
- **来源博客**：[SemiAnalysis InferenceX —— TPU InferenceX Full Steam](https://inferencex.semianalysis.com/blog/tpu-inferencex-full-steam)

---

## 四、注意力核函数：Paged KV Cache、RPA 与 BatchedRPA（Slides 33–44）

### Slide 33 · 章节导引：不规则分页注意力（Ragged Page Attention）

![Slide 33：Ragged Page Attention 章节封面](/assets/slides/lec22-tpu-inference1/slide-33.jpg)

本节进入第四部分 **Ragged Page Attention**（不规则分页注意力），从 KV Cache 内存瓶颈与 PagedAttention 原理出发，逐步剖析 TPU 生产级 Pallas 注意力核函数 RPA 与 BatchedRPA 的内部设计。

---

### Slide 34 · 什么是 KV Cache 及其在 Qwen 3.5 中的显存占用

![Slide 34：KV Cache 原理、两阶段执行图示与 Qwen 3.5 FP8 显存计算](/assets/slides/lec22-tpu-inference1/slide-34.jpg)

- **KV Cache 基础**（KV Cache Foundation）：
  - 在自回归注意力步骤间复用历史 Key 与 Value 状态；
  - 消除 $O(N^2)$ 级别的重复计算，实现高速词元生成。
- **两阶段执行**（Two-Phase Execution）：
  - **Prefill**：并行处理完整提示词，填充初始 KV Cache；
  - **Decode**：每步生成一个新词元，将其新计算出的 K/V 向量顺序追加至缓存末尾。
- **在线服务瓶颈**（Serving Bottleneck）：
  - 缓存大小随批大小 $B$ 与上下文长度 $L$ 线性扩张，复杂度为 $O(B \times L)$；
  - 动态内存碎片化直接封顶了服务器的并发度与整体吞吐量。
- **Qwen 3.5 8K 上下文显存占用（FP8 精度）**：
  - **15 层 Gated Attention（占总层数 25%）**：单词元占用为
    $$2\ (K + V) \times 15\text{ 层} \times 2\text{ KV 头} \times 256\ (d_{\text{head}}) \times 1\text{ Byte (FP8)} = 15{,}360\text{ bytes/token}$$
  - **8K 上下文占用（8,192 tokens）**：$8192 \times 15360\text{ bytes} = 120\text{ MiB}$ / 每条用户序列。
- **右侧图示解析**：上半部展示 `Prefill` 阶段整个 Prompt 矩阵分别乘以 $W_Q$、$W_K$、$W_V$ 计算注意力并将完整 $K$、$V$ 写入 `KV Cache`；下半部展示 `Decoding` 阶段仅输入单个 `new token`，将其投影出的新 $K$、$V$ 向量分别与 `KV Cache` 中取出的历史 $K$、$V$ 执行 `concat` 拼接并循环（`loop`）生成。

---

### Slide 35 · LLM 推理内存管理的核心挑战

![Slide 35：连续预分配缓冲区导致的内部碎片与显存浪费示意图](/assets/slides/lec22-tpu-inference1/slide-35.jpg)

- **KV Cache 基础**：跨生成步缓存 Key/Value 向量，避免二次复杂度重算。
- **内存碎片化**（Memory Fragmentation）：按最大长度静态预分配的连续缓冲区会在变长请求间留下大量未被使用的内存空洞（右图所示批次 $B$ 内四条长短不一的序列右侧均为灰色 `Unused memory`）。
- **冗余复制**（Redundant Duplication）：通用的系统提示词与共享前缀在多条并发流之间被反复重复存储。
- **并发受限**（Concurrency Limits）：显存过早耗尽限制了最大批大小（Batch Size），导致硬件计算单元处于欠饱和状态。
- **吞吐量损失**（Throughput Loss）：高昂的显存额外开销压低了词元生成速率并推高了尾延迟。

---

### Slide 36 · PagedAttention：高效分页 KV Cache 管理机制

![Slide 36：PagedAttention 固定尺寸分块、非连续物理页存储与页表映射图解](/assets/slides/lec22-tpu-inference1/slide-36.jpg)

- **解决 LLM 内存低效的四大机制**：
  - **固定尺寸分块划分**（Fixed-Size Block Partitioning）：将逻辑连续的 KV Cache 切分为固定大小的小内存块（Page / Block）。
  - **非连续物理存储**（Non-Contiguous Storage）：跨非连续的物理显存按需动态分配缓存块，彻底消除外部与大幅降低内部碎片。
  - **按需块检索**（On-Demand Block Retrieval）：在注意力计算过程中仅拉取当前序列所需的离散 KV 块。
  - **服务收益**（Serving Impact）：最小化闲置显存余量，直接释放更大批处理规模与更高服务吞吐量。
- **右侧页表映射图解**：
  - 物理显存池按页编号 `0..11` 管理（`PageTable`），四条变长序列通过逻辑索引数组（`PageSequence`）映射到离散物理页：
    - `Sequence 0: page_indices = [0, 1, 2, 4, 5, 6]`
    - `Sequence 1: page_indices = [7]`
    - `Sequence 2: page_indices = [3, 8]`
    - `Sequence 3: page_indices = [9, 11]`
- **论文引用**：[Efficient Memory Management for Large Language Model Serving with PagedAttention（arXiv:2309.06180）](https://arxiv.org/abs/2309.06180)

---

### Slide 37 · KV Cache 管理分工：vLLM 调度器与 TPURunner

![Slide 37：vLLM 中央调度器与 TPURunner/KVCacheManager 职责对照](/assets/slides/lec22-tpu-inference1/slide-37.jpg)

- **左侧：vLLM 中央调度器**（vLLM Central Scheduler，Host 逻辑管理层）
  - **容量计算**（Capacity）：计算总块池规模 $\text{num\_blocks} = \text{Available TPU HBM} / \text{Bytes per Block}$（其中单块字节数由 `tokens × 2 kv heads × head dim` 决定）。
  - **块池追踪**（Pool Tracking）：维护空闲与已用的逻辑块编号（`0` 到 `num_blocks - 1`）。
  - **动态分配**（Dynamic Allocation）：随序列在 Prefill / Decode 阶段增长按需分配新块。
  - **即时回收**（Instant Reclamation）：一旦序列生成结束符（EOS），立即回收其占用的全部 Block ID。
  - **前缀缓存**（Prefix Caching）：对每个块内的词元内容计算哈希，映射到已有 Block ID，在共享前缀间直接复用物理页以避免重复分配。
- **右侧：TPURunner / KVCacheManager**（Device 物理运行时层）
  - **HBM 预分配**（HBM Pre-Allocation）：启动时一次性分配静态 KV 张量池，形状为 `[num_blocks, block_size, n_kv_heads, d_head]`。
  - **块表同步**（`block_table` Sync）：每步下发二维映射张量 `block_table[batch_size, max_blocks] → [block_id_0, ...]`。
  - **静态数组尺寸**（Static Array Sizing）：采用固定形状 `[max_num_seqs, max_blocks_per_seq]`（例如 `[32, 1024]`）以规避 XLA 重编译，未激活的槽位统一填充 `-1`。
  - **物理偏移解析**（Offset Resolution）：将块号直接换算为 TPU 物理显存地址：$\text{HBM Address} = \text{block\_id} \times \text{block\_stride}$。

---

### Slide 38 · 不规则分页注意力（RPA）的核心设计

![Slide 38：Ragged Page Attention 混合批处理、分块双缓冲与流水线写回架构图](/assets/slides/lec22-tpu-inference1/slide-38.jpg)

- **统一混合批处理**（Unified Mixed-Batch Processing）：同一批次内包含异构序列，核函数逐序列顺序处理：
  - **Decode**：1 个查询词元（`bq_sz = 1`），关注全部历史 KV 上下文 + 1 个新产生的 KV 词元；
  - **Prefill / Chunked Prefill**：多个查询词元（`bq_sz > 1`，例如 `128`）配合多个新 KV 词元，可有也可无历史 KV 上下文。
- **分块平铺执行**（Block-Tiled Execution，`bq_sz`, `bkv_sz`）：将不规则拼接的输入查询与非连续分页历史 KV 切分为离散计算块（例如 `bq_sz ∈ {1, 128}`，`bkv_sz = 512`）。
- **全双缓冲与计算访存重叠**（Full Double-Buffering & Compute Overlap）：
  - **异步预取**（Async Prefetch）：当 TensorCore 在当前块上计算注意力 $B_o = \operatorname{SM}(b_q b_k^{\top}) b_v$ 时，后台同步预取下一组 `bq` 与 `bkv` 块；
  - **流水线写回**（Pipelined Writeback）：在后续计算进行的同时，并发地将上一块注意力输出 `bo` 写回 HBM，并将新 KV 词元更新写回分页 KV Cache。
- **右侧 `(c) RPA Design` 架构图解析**：
  - 顶部为 `Paged KV Cache` 物理页网格，经 `Fetch bkv from cache` 与右侧 `Ragged KV`（经 `Fetch bkv from new kv`）汇入 `bkv for prefetch` / `bkv for attention` 双缓冲区，同时新 KV 经虚线路径 `Update new kv to cache` 回写缓存页；
  - 左侧为紧致打包的 `Ragged Q`（`R1, R1, R2, R3, R3, R3, R4, R4`），经 `Prefetch next bq` 流入 `bq for prefetch` / `bq for attention` 双缓冲区；
  - 中央 `Compute on TC` 加载 `bq` 与 `bkv`（拆分为 `bk, bv`）计算 `Bo = SM(bq @ bk) @ bv`，结果存入底部双缓冲 `bo for attention result` / `bo for output to HBM`，再写回 `Ragged Output`。

---

### Slide 39 · 实例详解：RPA Decode 核函数的输入与输出张量布局

![Slide 39：RPA Decode 核函数 9 个输入输出张量的形状、精度与硬件内存布局表](/assets/slides/lec22-tpu-inference1/slide-39.jpg)

本页以 64 条并发 Decode 序列（2 KV 头、32 Q 头、FP8 缓存、页大小 256）为例，完整列出 RPA 核函数的张量接口与 TPU 硬件对齐布局：

| 张量名称（Tensor Name） | 形状 / 维度（Shape / Dimensions） | 数据类型（Dtype） | 功能映射与硬件布局（Functional Mapping & Hardware Layout） |
| :--- | :--- | :--- | :--- |
| **Query Tensor** | `[2, 64, 8, 2, 256]` | `bf16` | 跨 64 条序列的 1 个新词元；外维 `2` 映射 2 个 KV 头，内维 `8 × 2` 将每个 KV 头对应的 16 个 Q 头打包进 32-bit 通道。 |
| **Fresh KV Input** | `[64, 1, 4, 256]` | `fp8` | 当前步新生成的 K/V 投影；将 4 个元素 `(K0, V0, K1, V1)` 紧致打包进单个 32-bit 向量内存字。 |
| **KV Cache** | `[114863, 256, 1, 4, 256]` | `fp8` | 全局 HBM 分页池（共 114,863 页，每页 256 个词元），存储紧致打包的历史上下文。 |
| **KV Lengths** | `[64]` | `int32` | 运行时序列长度数组，追踪每条请求的上下文增长（如 `8,192 → 9,216` tokens）。 |
| **Page Indices** | `[36864]` | `int32` | 跨全部活跃流展平后的物理 HBM 块指针（`64 seqs × 576 max pages`）。 |
| **Cum. Query Len** | `[65]` | `int32` | 前缀和词元偏移量（`[0, 1, 2, ..., 64]`），严格界定纯解码模式下的单词元边界（`qlen = 1`）。 |
| **Distribution** | `[3]` | `int32` | 批次构成标志位，指示当前处于纯 Decode 模式，从而跳过因果掩码计算。 |
| **Output Attention** | `[2, 64, 8, 2, 256]` | `bf16` | 输出的注意力结果；与输入 `Query` 缓冲区建立内存别名（Alias），原地覆写结果以节省显存。 |
| **Updated KV Cache** | `[114863, 256, 1, 4, 256]` | `fp8` | 原地更新后的全局 HBM 缓存池，将当前步新 K/V 词元写入目标物理页槽位。 |

---

### Slide 40 · RPA Decode 逐步推演：请求 $R_1$ 的流水线执行

![Slide 40：请求 R1（9106 历史词元）在 bkv_sz=4096 下的分块流水线执行示意图](/assets/slides/lec22-tpu-inference1/slide-40.jpg)

- **序列配置（$R_1$）**：单个解码词元（`bq_sz = 1`，32 个 $Q$ 头 / 2 个 $KV$ 头），查询长度为 **9,106 个词元** 的历史上下文（按每页 256 词元计，分散在 36 个非连续物理页中）。
- **流水线上下文处理**（`bkv_sz = 4096`，即每次加载 $4096 / 256 = 16$ 页）：
  - **Chunk 1 与 Chunk 2（词元 `0 … 8192`）**：并行预取并计算两个 16 页大块（每块 4,096 词元，形状 `[4096, 1, 4, 256]`）；
  - **Chunk 3（词元 `8192 … 9106` + 新 KV）**：加载剩余的 914 个历史上下文词元，并在最后一个注意力步中并入当前新词元 `KV[1, 4, 256]`。
- **重叠尾声**（Overlapped Epilogue）：在下一计算周期进行的同时，并发地将注意力输出 $B_o$ 流式写回 HBM，并将新的 KV 词元插入分页缓存的第 36 个物理页中。
- **右侧图解**：聚焦请求 `R1 (KV len: 9106)`（浅红色块，36 页）与 `R2 (KV len: 9104)`（深蓝色块，36 页）在物理页网格中的离散排布，以及 `Q[2, 1, 8, 2, 256]` 扫过 3 个 `[4096, 1, 4, 256]` 分块并拼接末尾 `KV[1, 4, 256]` 的完整数据视图。

---

### Slide 41 · RPA 嵌套循环执行与异步 DMA 调度伪代码

![Slide 41：RPA 三层嵌套循环与双缓冲异步 DMA 调度伪代码](/assets/slides/lec22-tpu-inference1/slide-41.jpg)

本页左侧完整给出 RPA 核函数的三层嵌套循环（外层红框 `bq_idx`、中层红框 `bkv_idx`、内层红框 `kv_head_idx`）及异步 DMA 预取/等待/写回编排逻辑，右侧对应请求 $R_1$ 的分页数据视图：

```python
for bq_idx in range(num_bq):
  # Prefetch next bq
  start_fetch_bq(next_bq_idx=bq_idx + 1)

  for bkv_idx in range(start_bkv_idx, end_bkv_idx):
    # Prefetch next bkv
    start_fetch_bkv(next_bkv_idx=bkv_idx + 1)

    # Wait for the current bq and bkv blocks
    if bkv_idx == start_bkv_idx:
      wait_fetch_bq(current_bq_idx=bq_idx)
    wait_fetch_bkv(current_bkv_idx=bkv_idx)

    # Trigger kv cache update for the bkv blocks containing new kv tokens
    if is_last_query_block(bq_idx == num_bq - 1) and update_kv_cache:
      start_update_kv_cache(current_bkv_block)

    # KV head loop
    for kv_head_idx in range(actual_num_kv_heads):
      bq_tile = load_bq(bq_idx, kv_head_idx)
      bk_tile, bv_tile = load_bkv(bkv_idx, kv_head_idx)
      flash_attention(bq_tile, bk_tile, bv_tile)

  # End of bkv loop
  final_output = acc_ref * reciprocal(l_ref)
  wait_send_bo(previous_output_buffer)

  # Store output from acc to bo.
  strided_store(out_bound_buffer, final_output)
  start_send_bo(current_output_block)
```

- **核心工程要点**：
  - 在 `bkv_idx` 循环内部，先发起下一块 `bkv_idx + 1` 的异步 DMA 预取，再等待当前块就绪，实现 `DMA 搬运` 与 `flash_attention` 算子执行的完全重叠；
  - 当处于最后一个查询块且包含新 KV 词元时，直接在当前循环内异步触发 `start_update_kv_cache` 回写物理页；
  - `bkv` 循环结束后用在线 Softmax 分母倒数 `reciprocal(l_ref)` 对累加器 `acc_ref` 执行延迟归一化，等待上一轮输出写回完成（`wait_send_bo`），随后通过 `strided_store` 写入输出缓冲区并发起新一轮异步 HBM 写回（`start_send_bo`）。

---

### Slide 42 · XProf 追踪：RPA 核函数单步 Decode 执行剖析

![Slide 42：Qwen 3.5 单步 Decode 全流程 XProf 追踪与 15 次 RPA 核函数调用细节](/assets/slides/lec22-tpu-inference1/slide-42.jpg)

- **时间线全局视图**：
  - 上方标尺显示一次完整单步解码耗时 **46.431 ms**；
  - 在 `/device:TPU:0` 的 `XLA Ops` 轨道上，共有 **15 个红色方框** 均匀间隔排布，精准对应 Qwen 3.5 模型中 15 层 Gated Attention（占 60 层的 25%）的 RPA 核函数执行。
- **单次 RPA 核函数调用详情**（下方详情面板）：
  - **核函数名**：`RPAd-p_16-bq_1_1-bkv_9216_9216.3`（对应 `tpu_inference/kernels/ragged_paged_attention/v3/kernel.py:1868`）。
  - **单次耗时**（Wall Duration）：**426,286 ns**（约 0.426 ms，15 层总计仅约 6.4 ms）。
  - **HLO Custom Call 签名**（底部红框）：调用目标为 `custom_call_target="tpu_custom_call"`，输出张量包含 `bf16[2,64,8,2,256]`（输出注意力）与 `f8e4m3fn[114863,16,1,4,256]`（更新后的 FP8 KV Cache），并通过 `output_to_operand_aliasing={{0}: (7, {}), {1}: (9, {})}` 实现了输出缓冲区与输入 Query / KV Cache 的零拷贝原地别名绑定。

---

### Slide 43 · BatchedRPA：面向 MXU 饱和的多通道并行注意力

![Slide 43：BatchedRPA 二维静态调度表 RPASchedule 与每步元数据描述符设计](/assets/slides/lec22-tpu-inference1/slide-43.jpg)

- **最大化 MXU 利用率**（Maximizing MXU Utilization）：用跨批次槽位（例如每步并行处理 `Batch 0` 至 `Batch 7` 共 8 个槽位）的多通道并行分块执行，取代传统 RPA 的单序列顺序执行，解决单序列 Decode 时 MXU 算力严重欠饱和的问题。
- **预编译调度表 `RPASchedule`**（Ahead-of-Time RPASchedule）：提前将全部瓦片任务（$Q_j K_k^{\top} V_k$）编译为一张二维元数据矩阵（纵轴 `Step 0 .. Step n`，横轴 `Batch 0 .. Batch 7`）并常驻加载到 **SMEM**，彻底消除核函数运行时的动态编排开销。
- **每步元数据描述符**（Per-Step Metadata Descriptors）：
  - **序列与瓦片编号**：`s_idx`（序列索引）、`q_idx`（查询块索引）、`k_idx`（键块索引）、`is_last_k`（标记最后一个键块，以及右图中的 `do_writeback` 控制缓存写回 HBM）。
  - **内存与 DMA 指针**：
    - `dma_q[2]`：`{ q_src: start_index, q_sz_task: token_count }`（源偏移与词元数）；
    - `dma_kv_cache[bkv_p_cache, 3]`：历史缓存读取表 `[src_hbm: page_index, dst_vmem: offset, spec: size_or_valid]`；
    - `dma_kv_new[bkv_p_new]`：新词元拉取与写回结构 `Struct(fetch_hbm, fetch_vmem, wb_hbm, wb_vmem, flags)`。
  - **同步屏障字节计数**（Barrier Counts）：预先计算好的每步 DMA 传输总字节数，供硬件同步标志精确等待——`total_wait_q_in`、`total_wait_kv_in`、`total_wait_kv_out`（右图补充）与 `total_wait_o_out`，配合总步数 `actual_steps`。

---

### Slide 44 · BatchedRPA 实例：32 个 Decode 请求的调度与 XProf 追踪

![Slide 44：32 条 Decode 请求在 BatchedRPA 8 槽位下的 8 步调度与 XProf 追踪图](/assets/slides/lec22-tpu-inference1/slide-44.jpg)

- **工作负载与调度计算**（Workload & Schedule）：
  - **32 条 Decode 序列**：每条上下文长度 4,096，`bkv_sz = 3,072`（每条序列划分为 2 个 KV 块）→ 总计 **64 个分块任务**。
  - **8 个并行批次槽位**（8 Parallel Batch Slots）：均匀排布为 $64 / 8 = \mathbf{8\text{ 步}}$（8 steps）。
    - 例如 Step 0 同时并行执行 `4 条序列 × 2 块 = 8 个并行任务`。
- **下方 XProf 追踪解析**（链接标注 `xprof`）：
  - 在 `/device:TPU:0` 的 `XLA Ops` 中执行 `RPAd-anh-p256-b8-q1-k3072.1`（来自 `experimental/users/alynie/batched_rpa/kernel/kernel.py:574`），紧随其后的是为下一层准备调度表的 `rpa_metadata_schedule`。
  - 红色方框高亮了 `XLA TraceMe` 轨道中紧密衔接的 8 个绿色 `ep_run...`（emit_pipeline 执行步）与起始预取等待，总跨度仅约 **40 微秒**（从约 21,615 us 到 21,652 us），几乎不存在计算气泡。

---

## 五、MoE 核函数优化：SparseCore Gather-Reduce、GMM v2 与融合解码（Slides 45–56）

### Slide 45 · 章节导引：MoE 算子流水线（Permute + GMM + UnPermute + Reduce）

![Slide 45：MoE（Permute + GMM + UnPermute + Reduce）章节封面](/assets/slides/lec22-tpu-inference1/slide-45.jpg)

本节进入第五部分 **MoE（Permute + GMM + UnPermute + Reduce）**，深入剖析分布式专家并行中的不规则访存瓶颈以及 SparseCore 与 TensorCore 协同加速的关键核函数。

---

### Slide 46 · MoE 端到端执行流：从 Attention DP 到 MoE EP/TP

![Slide 46：8 核 TPU 上 Attention DP 到 MoE EP/TP 的八阶段张量流转图](/assets/slides/lec22-tpu-inference1/slide-46.jpg)

本页以左右对照形式展示了 8 核集群中单个 MoE 层的完整 8 步数据变换及每步张量形状（$B$ 为全局词元数，$N$ 为设备数，$D$ 为隐藏维，$k$ 为 Top-$k$ 路由数，$H$ 为专家中间维）：

1. **Local Attention Output** `(B/N, D)`：各核心本地注意力层的独立输出。
2. **FP8 All-Gather** `(B, D)`：量化为 FP8 后跨设备全汇聚，每核获得全部 $B$ 个词元激活值。
3. **Token Permute / Dispatch** `(B × k, D)`：按路由目标专家 ID 对词元重排分发（每核生成 FP8 Permute 缓冲区）。
4. **Grouped GEMM Up** `(B × k, H)`：分组矩阵乘执行门控与上投影（融合 SwiGLU 激活）。
5. **Grouped GEMM Down** `(B × k, D)`：分组矩阵乘执行下投影回到隐藏维度 $D$。
6. **Token Unpermute** `(B × k, D)`：将专家输出按原词元顺序逆重排。
7. **Weighted Expert Reduce** `(B, D)`：按路由权重对每个词元的 Top-$k$ 专家输出加权规约求和。
8. **Reduce-Scatter** `(B/N, D)`：跨设备规约散射，在汇总全局专家贡献的同时恢复 `(B/N, D)` 的数据并行布局。

---

### Slide 47 · 分布式 MoE 中的不规则汇聚（Ragged Gather）瓶颈

![Slide 47：8 设备 MoE EP 中朴素 JAX Gather 浪费 87.5% HBM 带宽的问题图解](/assets/slides/lec22-tpu-inference1/slide-47.jpg)

- **工作负载与分片规模**（Workload & Sharding）：
  - 8 台设备 × 每设备 1,024 个词元 = 全局激活张量 `X`，形状为 `bf16[8192, 4096]`；
  - Top-$k = 10$ 路由产生 **81,920 个** 总「词元-专家」对；
  - 在 EP=8 下，每台设备仅托管 512 个专家中的 **64 个**（即总工作量的 $1/8 = \mathbf{12.5\%}$）。
- **朴素 JAX 实现的性能瓶颈**（The Naive JAX Bottleneck）：
  - 按专家排序后的路由索引将属于本地专家的词元映射为 `raw_indices[81920]` 中的一段动态连续切片 `[start, end)`（右图蓝色 `Valid Data` 区域）；
  - 受静态编译形状约束，编译器被迫分配完整大小的 `[81920, 4096]` 输出缓冲区；
  - 默认的 JAX 索引汇聚 `X[raw_indices]` 会无差别地从 HBM 读取全部 81,920 行数据，白白浪费了 **87.5% 的 HBM 带宽**，单次耗时高达 **894 µs**（原文 `894 mus`）。

---

### Slide 48 · SparseCore 分块与 `pl.Indirect` 间接访存分解

![Slide 48：32 个 SparseCore 向量子核的分层分块与 pl.Indirect 2:1 位打包图解](/assets/slides/lec22-tpu-inference1/slide-48.jpg)

为彻底消除前述 87.5% 的无效 HBM 读取，采用 Pallas SparseCore 核函数仅搬运 `[start, end)` 区间内的有效词元行：

- **硬件拓扑**（Hardware Topology）：
  - 通过 `pl.kernel` 在 **2 个 SparseCore × 16 个向量子核 = 32 个向量子核** 上并行执行；
  - 每个子核拥有 **512 KiB 私有 VMEM** 工作区（片上总计 16 MiB）。
- **分层工作负载分块**（Hierarchical Workload Tiling）：
  - 全局 81,920 个索引划分为大小为 **2,048 个索引的宏块**（`32 subcores × 64 indices/subcore`），动态跳过落在 `[start, end)` 之外的无效宏块；
  - **`pl.Indirect` 间接内存解析**：发起并行、非连续的异步 DMA 读取，直接从 HBM 将 16 条离散分布的词元行拉入各子核 VMEM；
  - **2:1 子字位打包**（2:1 Sub-Word Bit Packing）：在每个列分块步中将 16 条逻辑 `bf16` 行压缩打包为 8 个物理 32-bit 字（硬件布局 `T(8, 128)(2, 1)`），以严格维持 TPU 硬件内存对齐。
- **右下图图解**：左侧 `Indices [81920]` 拆分为 `Block 0, Block 1, ..., Block N`，每个 Block 分配给 32 个子核（粉框标注 `SC Vector Subcore 0` 负责 64 行，红框标注单次 `Row chunk (16)`）；中间通过 `pl.Indirect` 从 `X bf16[8192, 4096]` 离散抽取 16 行（以 8 个 32-bit 物理行对齐，列方向切分为 2 个 `Col Chunk (2048)`，内层网格为 `4 × 2`），写入右侧 `output[81920, 4096]` 的对应偏移位置。

---

### Slide 49 · SparseCore（SC）Gather 核函数的 XProf 时间线剖析

![Slide 49：SparseCore Gather 核函数（93.785 us）的外层 4 步与内层 8 步流水线 XProf 追踪](/assets/slides/lec22-tpu-inference1/slide-49.jpg)

- **配置与流水线迭代次数**：
  - 有效切片区间：`start, end = 4096, 12288`（共 $8192$ 行 = **4 个** 2,048-索引宏块）；
  - **外层流水线**（Outer pipeline）：**4 次迭代**（图中 `TEC 0` 轨道上的 4 个红色方框，每次迭代执行一个 2,048 索引块）；
  - **内层流水线**（Inner Pipeline）：行方向 $64 / 16 = 4$ 步、列方向 $4096 / 2048 = 2$ 步，网格 `(4, 2)` 共 **8 次迭代**（图中蓝色方框内包含 8 个紧密交错的 DMA 等待与计算微块）；
  - 界面仅展开展示了 32 个子核中的 5 个（`TEC 0` 至 `TEC 4`）。
- **实测加速收益**（XProf 顶栏红框数据）：
  - `jit(ragged_gather_v2)` 总耗时从朴素 JAX 的 894 µs 骤降至 **93.785 µs**，实现近 **9.5 倍** 端到端加速。

---

### Slide 50 · Attention DP → MoE EP 完整执行流与 512 并发 XProf 追踪

![Slide 50：8K/1K Prefill 512 并发下 Attention DP + MoE EP 的 TensorCore/SparseCore 协同追踪](/assets/slides/lec22-tpu-inference1/slide-50.jpg)

- **三阶段协同执行流**：
  1. **词元分发（SC Gather）**：词元激活值与路由信息先经 `All-Gather` 全汇聚；随后由 **SparseCore** 按专家 ID 将路由至本地专家的词元分组打包。
  2. **TensorCore 分组矩阵乘（`gmm`）**：在 TensorCore MXU 上执行融合的「上投影 + 激活函数（SiLU/SwiGLU）」，紧接下投影。
  3. **本地与全局规约**（Local & Global Reduction）：由 **SparseCore** 在本地累加每个词元来自多个本地专家的输出，最后通过 `Reduce-Scatter / All-Reduce` 恢复数据并行布局。
- **右侧 XProf 追踪解析**（标注 `Attention DP + MoE EP Mode`，场景 `8K/1K Prefill (512 Concurrency)`）：
  - 完整 MoE 层跨度约 **2.787 ms**；
  - 下方 SparseCore 轨道依次标出洋红框 `all-gather` → 蓝框 **SC Gather Kernel**（`sc_ragged_gather_v2`）→ 上方 TensorCore 轨道红框 **GMM Kernels**（两次连续的 `gmm_v2` `pallas_call`）→ 下方蓝框 **SC Gather Reduce Kernel**（`sc_ragged_gather_reduce`）→ 洋红框 `reduce-scatter`，清晰展现了 SparseCore 与 TensorCore 的接力流水线。

---

### Slide 51 · 分组矩阵乘法（GMM）与不规则批维计算

![Slide 51：GMM v2 XProf 追踪（365.11 us）与融合门控上投影矩阵乘示意图](/assets/slides/lec22-tpu-inference1/slide-51.jpg)

- **核心问题**：MoE 动态路由会向每个专家发送数量不等的词元，导致矩阵乘法的批维度 $M$ 呈现不规则分段特征（Ragged Batch Dimension $M$）。
- **上方 XProf 追踪解析**：
  - 单个 MoE 层的两次 GMM 调用总耗时 **365.11 µs**：
    - 左侧红框：`gmm_v2-g_64-m_81920-k_4096-act_silu-n_2048-tm_128-tk_4096-tn_1024`（融合 SiLU/SwiGLU 的 Gate+Up 投影）；
    - 右侧蓝框：`gmm_v2-g_64-m_81920-k_1024-act_None-n_4096-tm_128-tk_1024-tn_4096`（Down 投影）。
- **左下角运算示意图解析**：
  - 依据 `group_counts[512]` 与 `Device start expert id` 定位 `X[81920, 4096]` 中属于当前设备 64 个专家的有效数据区间 `[start, end)`（按专家着不同颜色）；
  - 与融合权重矩阵 `W_fused = Wgate + Wup`（形状 `[64, 4096, 2048]`）执行分组矩阵乘并内联切分激活，产出 `Xgated [81920, 1024]`：

```python
X_fused = GMM(X[81920, 4096] @ W_fused[64, 4096, 2048])
x_1, x_2 = split(X_fused, axis=-1)
X_gated = SiLU(x_1) * x_2  # -> [81920, 1024]
```

---

### Slide 52 · 基于 `pltpu.emit_pipeline` 的不规则 MoE 分块（GMM v2）

![Slide 52：GMM v2 利用 fill_metadata 与 pl.BoundedSlice 实现零填充三缓冲流水线分块](/assets/slides/lec22-tpu-inference1/slide-52.jpg)

1. **核函数入口（`kernel_main`）**：配置 $(N, M, K)$ 三维执行网格，并分配片上 VMEM / SMEM 暂存缓冲区。
2. **动态元数据构建（`fill_metadata`）**：将不规则的各专家词元切片（例如右图所示 4 个专家分别含 `120, 124, 90, 160` 个词元）映射到静态分块（`tile_m = 128`）上，生成每个分块对应的有效行范围 `(m_start, m_end)` 以及所属专家 ID。
3. **流水线循环（`emit_pipeline`）**：自动化序言预取（Prologue Prefetching）与三缓冲异步 DMA，并借助 `pl.BoundedSlice` 仅传输有效词元行，彻底免除无效填充（Padding）。
4. **核心计算（`inner_kernel`）**：在 VMEM 中执行分块矩阵乘法，并内联融合激活函数（SiLU / SwiGLU），避免中间结果落盘 HBM。
- **右侧分块矩阵乘图解**：左矩阵 `[512, 4096]` 按 `tile_m = 128`、`tile_k = 1024` 切块（注意单个 128 行静态块可跨专家边界按需截断），乘以中间 4 个专家权重 `[4, 4096, 2048]`（`tile_k = 1024`，`Wgate` 与 `Wup` 各按 `tile_n = 512` 切块），直接融合输出右侧 `[512, 1024]`（`tile_m = 128, tile_n = 512`）。
- **开源实现链接**：[vllm-project/tpu-inference —— gmm_v2.py](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/megablox/gmm_v2.py)

---

### Slide 53 · SparseCore 不规则汇聚规约核函数（Ragged Gather-Reduce）

![Slide 53：SparseCore Ragged Gather-Reduce 的 16×2 网格、前向紧致早停与两级分块图解](/assets/slides/lec22-tpu-inference1/slide-53.jpg)

- **核心目标**（Objective）：将稀疏排布的 GMM 输出 `[81920, 4096]` 压缩规约为稠密张量 `[8192, 4096]`，把词元逆重排（Un-shuffling）与加权累加任务卸载给 32 个 SparseCore 子核并行执行。
- **二维网格切分**（2D Mesh Grid）：将工作负载切分到 **`[16, 2]`** 拓扑网格上（每个子核处理 $5{,}120\text{ 行} \times 2{,}048\text{ 通道}$），防止局部 VMEM 寄存器溢出（Register Spills）。
- **前向紧致早停**（Front-Packed Early Exit）：利用本地稳定 `argsort` 对有效掩码（`Valid Mask [81920]`）排序，将所有有效行紧凑前置到数组头部，从而将外层循环上界截断为 $\lceil \text{valid} / 64 \rceil$，直接跳过尾部空填充。
- **两级分块**（Two-Stage Tiling）：外层以 64 行宏块（Macro-chunks）驱动，内层通过 `(4, 16)` 网格（每次处理 `16 行 SIMD × 128 列条带`）执行融合的路由权重缩放与累加写回。
- **右侧图示解析**：
  - 上半部展示由 `GMM output [81920, 4096]` 结合 `Indices [81920]` 与 `topk_weights [81920]`（每 10 个权重对应一个 Token），经 `Valid Mask` 与 `Arg Sort Valid Mask` 过滤出有效条目并规约写入 `output [8192, 4096]`；
  - 左下表列出 `[0,0]` 至 `[15,1]` 共 32 个子核的全局行区间（每步跨 5,120 行，0 到 81,919）与列区间（`0..2047` 或 `2048..4095`）；右下示意 `Outer Pipeline`（每宏块含 4 组 16 行）展开为 `Inner Pipeline` 的 `(4, 16)` 网格（列块宽 128）。

---

### Slide 54 · MoE Decode 阶段优化：专家权重流式加载（Expert Weight Streaming）

![Slide 54：低并发 Decode 场景下消除 Token Permute 与按需流式加载专家权重的优化思路](/assets/slides/lec22-tpu-inference1/slide-54.jpg)

- **低并发场景下的优化契机**（Opportunity at Low Concurrency）：
  - 以 32 条 Decode 序列为例：$32 \times \text{Top-10 路由} = \mathbf{320\text{ 个}}$ 总 `(token, expert)` 对；
  - 在 512 个托管专家中，实际被触发的活跃专家数最多 $\le 320$ 个；此时传统的词元排序与重排（`permute / gather`）几乎沦为纯粹的额外开销。
- **精简融合核函数流水线**（Streamlined Kernel Flow）：
  - **消除词元重排**（Eliminate Token Permute）：将全部激活值直接常驻锁定在片上 VMEM（如 `[320, 4096]` 对应批次），实现零 Gather / 零排序开销；
  - **仅流式拉取活跃权重**（Stream Active Weights Only）：仅从 HBM 流式拉取被当前批次触发的专家权重（$W_{13}, W_2$），完全跳过未激活的休眠专家；
  - **片上 VMEM 融合规约**（On-Chip VMEM Reduction）：在片上本地内存内部直接融合 GEMM 投影与 Softmax 加权规约；
  - **单次 HBM 写回**（Single HBM Writeback）：仅在全部计算结束后，将最终合并好的序列隐藏状态 `[32, 4096]` 一次性刷回全局 HBM。

---

### Slide 55 · 融合 MoE Decode 架构：EP 模式拓扑

![Slide 55：单机 4 芯片 8 核上 TP=8 Attention 与 Fused GMM Up+Down EP=8 的 Decode 拓扑图](/assets/slides/lec22-tpu-inference1/slide-55.jpg)

本页以系统框图呈现低延迟 Decode 模式下的 **Fused MoE Decode（EP Mode）** 部署拓扑（单机 4 芯片、8 个 TPU 核心，`TP=8 (Attention) + EP=8 (MoE)`）：

- 请求经 `1/8 Attention (4 q_h, 1 kv_h)` 与 `Attention - All Reduce` 后，进入各核心的 `1/8 Experts (64 Experts, 1/8 MoE)`；
- 与标准多核分步路径（`SC Gather → GMM Up → GMM Down → SC Gather-Reduce`）不同，此处每个核心在底层直接调用绿框标注的 **`Fused GMM Up+Down`** 单一融合核函数——将上投影、SwiGLU、下投影与本地加权规约全部留在片上 VMEM 内部一气呵成，最后仅通过一次 `MoE - All Reduce` 输出 `Single Response`。

---

### Slide 56 · 融合 MoE Decode 核函数内部架构（三阶段持久化与量化流水线）

![Slide 56：Fused MoE Decode Kernel 三大核心模块——持久化 VMEM 暂存、异步权重环形 DMA 与五阶段量化执行循环](/assets/slides/lec22-tpu-inference1/slide-56.jpg)

本页完整剖析 **Fused MoE Decode Kernel Architecture**（持久化暂存与量化执行流）的三大架构支柱：

1. **持久化 VMEM 暂存**（1. Persistent VMEM Staging）
   - **常驻 VMEM 批次**（Resident VMEM Batch）：当批大小 $M \le 256$ 时，将全部输入激活 $X$ 持久驻留于片上 VMEM；
   - **零词元汇聚/逆汇聚**（Zero Token Gather/Ungather）：彻底规避动态路由重排与分支开销；
   - **动态 FP8 分块量化**（Dynamic FP8 Block Quantization）：沿隐藏维度 $K = 4096$ 切分为 8 个量化块（`kb 0` 至 `kb 7`）实施块级动态 FP8 量化。
2. **异步权重环形 DMA**（2. Async Weight Ring DMA）
   - **多缓冲环形队列**（Multi-Buffering）：采用深度为 3–6 的多槽位环形缓冲区（multi-slot ring depth 3–6）以充分隐藏 HBM 权重访存延迟；
   - **双缓冲流式搬运**（Double-Buffered Streaming）：持续从 `HBM → VMEM` 流式预取专家权重；
   - **异步预取流水**（Asynchronous Prefetch）：在计算当前专家 $j$（`Active j`）的同时，后台同步传输下一个专家（`In-Flight j+1`）并排入再下一个专家（`Queued j+2`）。
3. **五阶段量化执行循环**（3. 5-Stage Quantized Execution Loop）
   - **全片上融合执行**（Fused Execution）：彻底消除中间结果往返 VMEM/HBM 的搬运开销；
   - **原地缩放与掩码**（In-Place Scaling & Masking）：无需词元重排即可直接在目标位置完成加权过滤；
   - **集成跨设备输出**（Integrated Cross-Rank Output）：通过直接远端 DMA（Direct Remote DMA）将集合通信融合进核函数尾部；
   - **五步流水链**：`1. Gate & Up MatMul` → `2. SwiGLU & Mask` → `3. Dynamic FP8 Cast` → `4. Down MatMul & Sum` → `5. Integrated Collective`。
- **底部核心创新总结**（Architectural Key Innovations）：**零词元重排**（Zero-Token Permutations）· **异步双缓冲**（Asynchronous Double-Buffering）· **块级 FP8 量化**（Blockwise FP8 Quantization）。

---

## 六、融合线性注意力核函数：Fused Conv1D + GDN（Slides 57–60）

### Slide 57 · 章节导引：融合卷积与门控 DeltaNet（Fused Conv + GDN）

![Slide 57：Fused Conv + GDN 章节封面](/assets/slides/lec22-tpu-inference1/slide-57.jpg)

本节进入第六部分 **Fused Conv + GDN**，详解 Qwen 3.5 中占 75% 层数的 Gated DeltaNet 线性注意力与前置一维卷积的片上融合核函数设计。

---

### Slide 58 · Fused Conv1D-GDN：混合序列片上融合执行

![Slide 58：Fused Conv1D-GDN 混合批处理数据布局与片上状态流转示意图](/assets/slides/lec22-tpu-inference1/slide-58.jpg)

- **VMEM 片上融合**（In-VMEM Fusion）：将一维卷积后的激活结果直接保留在片上 VMEM 中并送入 GDN 计算，彻底消除中间张量往返 HBM 的读写开销。
- **混合批处理**（Mixed Batching）：在单次核函数调用内统一服务三类异构序列——带状态的 **Decode**、无历史状态的全新 **Prefill** 以及带历史状态的 **Chunked Prefill**。
- **批量解码**（Batched Decode）：将多条单词元 Decode 序列分组打包进并行瓦片（例如每瓦片 4 条序列）以提升硬件利用率。
- **逐序列预填充**（Per-Sequence Prefill）：对 Prefill 流每次处理一条序列，切分为 **64 词元分块**，利用闭式并行矩阵运算打满 MXU。
- **状态管理**（State Management）：前置拼接 3 词元卷积历史状态并追踪 `[64, 128, 128]` 循环状态；在分块之间全程将状态保留于 VMEM 中传递，仅在最后一个瓦片计算完成后一次性刷回 HBM。
- **右侧示意图解析**：横轴同一批次内依次排布 `3 Decode Sequences`（如单词元 `T1026`、`T2045`、`T516`）、`1 Prefill Sequence`（`T0 .. T1023`）与 `1 Chunked Prefill Sequence`（`T2048 .. T2072`）；纵轴自下而上依次标注输入特征（`qkv[12288]`, `a[64]`, `b[64]`）与更新公式 $g_t = -\exp(A_{\log}) \cdot \operatorname{softplus}(a + \text{dt\_bias})$、$S_t = e^{g_t} S_{t-1} + \beta_t K_t^{\top}(V_t - K_t S_{t-1})$、`Seq Conv States`（历史槽 `-3, -2, -1`）、`Seq GDN States`（`[64, 128, 128]`）以及最终输出 `[64, 128]`。

---

### Slide 59 · Fused Conv1D-GDN：批量解码（Batched Decode）的向量化执行

![Slide 59：seq_tile_size=4 批量解码瓦片排布与 4x SIMD 向量化加速图解](/assets/slides/lec22-tpu-inference1/slide-59.jpg)

- **单周期 4 倍算力**（4× Compute per Cycle）：将 4 条 Decode 序列堆叠为 `[4, 4, 1, 12288]`（4 条序列 × 4 词元窗口 × 1 × 12,288 通道）同时执行深度可分离乘加，将原本 **75% 闲置的向量 ALU** 转化为有效算力。
- **均摊权重复用**（Amortized Weight Reuse）：将卷积核权重一次性广播复用至全部 4 条并行序列，最大化寄存器复用并削减显存流量。
- **向量化状态滑窗**（Vectorized State Windowing）：在 VMEM 内同时对全部 4 条序列将 3 个历史词元 `[-3, -2, -1]` 与当前词元 `T0` 拼接成完整卷积窗口。
- **单算子缓存移位**（Single-Op Cache Shift）：仅通过一次切片 `lhs[:, 1:4]` 配合单次向量写入，即可同步更新全部 4 条序列的 3 词元历史缓存 `[4, 3, 1, 12288]`。
- **零掩码激活**（Zero-Masking Activation）：在完全占满的 SIMD 子通道上直接执行逐元素 SiLU 激活，无需任何谓词掩码判断，输出无缝送入后续 QKV 拆解。
- **右侧图示解析**：展示 `seq_tile_size = 4, chunk_size = 1` 的分块执行结构——`pid = 0` 处理前 4 条 Decode 序列（`T1026, T2045, T516, T1027`），`pid = 1` 处理后 4 条 Decode 序列（`T517, T2078, T890, T2096`），二者通过异步流水线衔接。

---

### Slide 60 · Fused Conv1D + GDN 解码核函数架构与 MXU/VPU 算力分工

![Slide 60：Fused Conv1D + GDN 解码核函数异步双缓冲与 MXU/VPU 细粒度算力分工公式](/assets/slides/lec22-tpu-inference1/slide-60.jpg)

- **异步双缓冲**（Async Double-Buffering，`emit_pipeline`）：将当前瓦片的活跃计算与后台 DMA 重叠执行，提前预取下一个 4 序列瓦片（`pid = 1`）的卷积与 GDN 状态。
- **零 HBM 交接**（Zero-HBM Conv1D Handoff）：卷积后的激活值直接在 VMEM 内部移交给 GDN 阶段，彻底消除中间 HBM 往返读写。
- **向量化瓦片预处理**（Vectorized Tile Preprocessing）：在 VPU 上跨全部 4 条序列并发计算 $Q/K$ 的 `l2_norm` 归一化以及更新门控系数（$\beta_t, g_t$）。
- **逐序列循环步**（Sequential Recurrent Steps，`seq_tile_size`）：进入状态矩阵更新时逐条序列循环，将活跃工作显存严格封顶为单个 `[64, 128, 128]` 状态矩阵，避免 VMEM 溢出与寄存器溢出。
- **MXU 与 VPU 算力分工**（MXU & VPU Compute Partition）：

$$S_t^{[64,128,128]} = \underbrace{e^{g_t^{[64,1,1]}} \odot S_{t-1}^{[64,128,128]}}_{\text{VPU}} + \underbrace{K_t^{\top\,[64,128,1]} \otimes \left(\beta_t^{[64,1,1]} \odot \left(V_t^{[64,1,128]} - \overbrace{K_t^{[64,1,128]} S_{t-1}^{[64,128,128]}}^{\text{MXU}}\right)\right)}_{\text{VPU}}$$

$$O_t^{[64,128]} = \underbrace{Q_t^{[64,1,128]} S_t^{[64,128,128]}}_{\text{MXU}}$$

  - **MXU 负责矩阵-向量乘**：包括状态读取 $K_t S_{t-1}$ 与最终查询输出 $Q_t S_t$；
  - **VPU 负责逐元素与外积更新**：包括指数衰减 $e^{g_t} \odot S_{t-1}$、误差残差缩放 $\beta_t \odot (V_t - K_t S_{t-1})$ 以及外积累加 $K_t^{\top} \otimes (\cdots)$。

---

## 七、AgentX 智能体推理负载与 GLM-5.2 案例研究（Slides 61–65）

### Slide 61 · 章节导引：AgentX 推理负载（AgentX Inference Workloads）

![Slide 61：AgentX Inference Workloads 章节封面](/assets/slides/lec22-tpu-inference1/slide-61.jpg)

本节进入全讲最后一部分 **AgentX Inference Workloads**（智能体推理工作负载），结合真实编码智能体会话特征与 744B 参数的 **GLM-5.2** 模型案例，剖析超长上下文前缀缓存与稀疏注意力的系统收益。

---

### Slide 62 · AgentX 负载特征：单智能体与多智能体对比

![Slide 62：393 个真实编码会话中单智能体与多智能体推理负载特征对比](/assets/slides/lec22-tpu-inference1/slide-62.jpg)

基于 **393 个真实世界编码会话**（共 **68K 次请求**）的统计画像：

- **单智能体模式**（Single Agent）：
  - **执行闭环**：`Request (Prefill) → Decode → Tool / Pause → Next Turn`（无子智能体，`0 subagents`）。
  - **长连续线程**（Continuous Thread）：单条不间断会话横跨 **7–225 轮** 交互。
  - **极高前缀复用率**（Heavy Prefix Reuse）：KV Cache 命中率高达 **~98.7%**，每轮仅新增约 **~1.6K** 个预填充词元。
  - **短解码输出**（Short Decodes）：每轮仅输出约 **~440–530 tokens**（用于代码编辑、工具调用命令或测试执行）。
- **多智能体模式**（Multi Agent）：
  - **执行拓扑**：`Lead Forks → 1–10 Subagents Run Parallel Loops → Join & Return Diffs`（主智能体派生 → 1–10 个子智能体并行循环 → 汇合并返回代码差异）。
  - **分支拓扑**（Branching Topology）：主智能体动态派生 1–10 个并发子智能体。
  - **共享根 KV 前缀**（Shared Root KV Prefix）：HBM 中共享 **90K–180K tokens** 的代码仓库根上下文，带来约 **~75% 的显存节省**。
  - **短生命周期子智能体**（Ephemeral Subagents）：轻量工作节点仅运行 5–20 轮，返回代码 Diff 后即终止销毁。

---

### Slide 63 · 案例研究：GLM-5.2（744B）架构与 DeepSeek 稀疏注意力（DSA + IndexShare）

![Slide 63：GLM-5.2 744B 模型架构图——MLA、DeepSeek 稀疏注意力 DSA 与 IndexShare](/assets/slides/lec22-tpu-inference1/slide-63.jpg)

本页引用 Sebastian Raschka 整理的 **GLM-5.2（744B）** 完整架构图（参考博客：[GLM-5.2 IndexShare 技术解析](https://sebastianraschka.com/blog/2026/glm-5-2-indexshare.html)）：

- **模型全局规模与稀疏节省**（Resource Savings）：
  - 总参数量 **744B**，共 **78 层**（`78 ×`），词表大小 **155k**，嵌入维度 **6,144**，支持高达 **1M tokens** 上下文长度（结合 RoPE）；
  - 前 **3 个模块** 使用隐藏维度为 **12,288** 的稠密 FFN 替代 MoE；
  - 其余 MoE 层包含 **256 个路由专家**（输入专家维度 6,144，中间投影维度 2,048，采用 SwiGLU 结构），每词元仅激活 **8 个路由专家 + 1 个共享专家**，单步推理仅激活 **40B 参数**。
- **核心注意力模块**：**Multi-head Latent Attention (MLA) + DeepSeek Sparse Attention (DSA) with IndexShare**：
  - 左侧虚线框图解 **DeepSeek Sparse Attention（DSA）**：在传统下三角因果矩阵的基础上，借助 Top-$k$ 索引器动态筛选历史重要词元——例如生成词元 `to` 时，仅需关注自身以及被选中的历史词元（如图中 `The` 与 `attends`，对应掩码位为 `1`，其余历史位置为 `0`），从而将超长上下文（百万词元级）的注意力计算量大幅压缩；配合 **IndexShare** 与 **DCP（Decode Context Parallelism）**，可在智能体超长上下文场景下高效扩展。

---

### Slide 64 · GLM-5.2/5.3 智能体推理吞吐量帕累托前沿基准

![Slide 64：GLM-5.2/5.3 744B 在 8 颗 TPU v7x 芯片上的 Agentic 吞吐与 P90 交互速度帕累托曲线](/assets/slides/lec22-tpu-inference1/slide-64.jpg)

- **基准链接**：[SemiAnalysis InferenceX —— GLM-5.2/5.3 推理基准](https://inferencex.semianalysis.com/infx/inference/glm-5-3)
- **图表解析**（`GLM5.2/GLM5.3 744B Agentic Token Throughput per Chip vs. P90 Interactivity`）：
  - 横轴为 P90 用户交互速度 `P90 Interactivity (tok/s/user)`（0 至 350），纵轴为单芯片词元吞吐量 `Token Throughput per Chip (tok/s/chip)`（0 至 20k）。
  - 曲线展示 **TPU7x FP8 (vLLM)**（InferenceX 官方预览结果）在智能体负载上的表现：
    - 左侧高吞吐工作点（详情浮窗）：并发度 `conc 48`、FP8 精度、部署于 **8 颗芯片**（采用 `TEP16 / DCP16` 专家与解码上下文并行 + `MTP` 多词元预测），实现 **17.7K tok/s/chip** 的惊人吞吐量与 **20.3 P90 tok/s/user** 的交互速度；
    - **KV Cache 命中率分解**：借助两级前缀缓存（`raiden → DRAM`），总 KV Cache 命中率高达 **94.7%**（其中片上/芯片侧命中 **92.4%**，宿主机 CPU 侧命中 **2.3%**，逼近 **97.2%** 的理论上限）；
    - 随着并发降低，右端交互速度可扩展至超过 **300 P90 tok/s/user**，同时单芯片仍保持约 2.7K tok/s/chip 的稳定吞吐。

---

### Slide 65 · 参考资料（References）

![Slide 65：TorchTPU 与 vLLM-TorchTPU 官方参考资料链接](/assets/slides/lec22-tpu-inference1/slide-65.jpg)

- PyTorch 官方博客：[Introducing TorchTPU](https://pytorch.org/blog/introducing-torchtpu/)
- vLLM TorchTPU 插件仓库：[vllm-project/vllm-torchtpu](https://github.com/vllm-project/vllm-torchtpu)
- vLLM TorchTPU 自定义 Pallas 核函数源码目录：[vllm-torchtpu/tree/main/src/vllm_torchtpu/kernels](https://github.com/vllm-project/vllm-torchtpu/tree/main/src/vllm_torchtpu/kernels)
