本讲由卡内基梅隆大学语言技术研究所（LTI）Lei Li 主讲，从大语言模型的底层算子出发，系统拆解 GPU 硬件微架构、SIMT 与 Warp 执行模型、CUDA 显存管理与 Hopper TMA 异步拷贝机制，并给出完整的 CUDA 核函数编写与启动实例。相关先修内容见 [Lecture 01：大语言模型系统导论](../lec01-intro/)，后续性能优化见 [Lecture 03：GPU 性能加速](../lec03-gpu-acceleration/)，配套实践见 [Assignment 1：CUDA 编程](../hw1-cuda/)。

## 一、课程引入与大语言模型扩展挑战

### Slide 01 · 课程标题：GPU 编程（GPU Programming）

![Slide 01：GPU 编程课程封面](/assets/slides/lec02-gpu-programming/slide-01.jpg)

- **课程专题**：GPU 编程（GPU Programming）
- **主讲人**：Lei Li
- **所属机构**：卡内基梅隆大学计算机科学学院 · 语言技术研究所（Language Technologies Institute, School of Computer Science, Carnegie Mellon University）
- **视觉元素**：页面顶部为 **LLM SYSTEMS** 课程徽标（融合神经网络大脑、CUDA 计算单元与 KV 缓存模块意象），底部为 LTI 与 CMU SCS 联合标识。

### Slide 02 · 回顾：自回归语言模型

![Slide 02：回顾自回归语言模型](/assets/slides/lec02-gpu-programming/slide-02.jpg)

**核心概率分解公式**：

$$P(x_{1..T}) = \prod_{t=1}^{T} P(x_{t+1} \mid x_{1..t})$$

（注：图示右侧同步给出了等价的条件概率记法 $P(x_t \mid x_{<t})$。）

**图示说明（Decoder 自回归预测流程）**：

- **输入序列**（解码器底部输入，从左到右依次送入）：`[BOS]`、`Pgh`、`is`、`a`、`city`、`of`
- **模型主体**：`Decoder`（自回归解码器），每个时间步通过垂直虚线箭头向上输出对下一个词元（Token）的预测。
- **输出序列**（解码器顶部输出，向右移位一格）：`Pgh`、`is`、`a`、`city`、`of`，以及最后一个位置上的下一词概率分布 $P(x_t \mid x_{<t})$：
  - `bridges`：概率 `0.6`（匹兹堡被称为“桥梁之城”）
  - `corn`：概率 `0.02`

### Slide 03 · 回顾：大语言模型的规模扩展

![Slide 03：大语言模型参数规模扩展趋势](/assets/slides/lec02-gpu-programming/slide-03.jpg)

**副标题**：系统优化的迫切需求（the need for system optimization）

**图表解读（2016–2026 年大语言模型参数量对数增长趋势）**：

- **横轴**：年份（`2016` 至 `2026`）。
- **纵轴**：模型参数规模 `size(B)`（单位：十亿参数，采用对数刻度，从 `0.01B`、`0.1B`（图中因取整显示为 `0`、`0`）递增至 `1`、`10`、`100`、`1,000`、`10,000`）。
- **代表性模型演进轨迹**：
  - `2017`：Transformer（低于 0.1B 级别）
  - `2018`：GPT1（约 0.1B 级别）
  - `2019`：GPT2（约 1.5B）
  - `2020`：GPT3（百亿至千亿级跨越，约 175B）
  - `2021`：Gopher（约 280B）
  - `2022`：PALM（约 540B）
  - `2023`：GPT4（突破 1,000B / 万亿级）
  - `2024`：LLaMA3.1（约 405B）、DeepSeek-v3（约 671B）
  - `2025`：Qwen3（约 235B 级）、Kimi K2（约 1,000B 级）
  - `2026`：DeepSeek-V4-Pro（超过 1,000B，迈向数万亿规模）

模型参数量在不到十年间跨越了 4 到 5 个数量级，单纯依赖硬件自然迭代已无法满足训练与推理需求，必须依靠底层系统优化。

### Slide 04 · 扩展至更大规模 LLM 的系统挑战

![Slide 04：扩展至更大规模 LLM 的系统挑战](/assets/slides/lec02-gpu-programming/slide-04.jpg)

**核心系统工程维度**（左侧要点）：

- **编程模型**（Programming Model）
- **延迟与吞吐量**（Latency / Throughput）
- **可靠性**（Reliability）
- **安全性**（Security）

**规模扩展（Scaling）三角拓扑图**（右侧图示）：

以 **Scaling**（规模扩展）为核心节点，向外辐射三大关键瓶颈与对应优化目标：

1. **Model（模型维度）** → **更快的计算**（faster computation）
2. **Data（数据维度）** → **更快的数据搬运**（faster data movement）
3. **Device（设备维度）** → **设备间更快的通信与协同**（faster communication and coordination among devices）

## 二、神经网络层与底层计算算子

### Slide 05 · 本讲提纲：神经网络层与底层算子

![Slide 05：本讲提纲——神经网络层与底层算子](/assets/slides/lec02-gpu-programming/slide-05.jpg)

本讲共包含五个部分（当前箭头指向第 1 部分）：

1. **当前章节**：神经网络层与底层算子（Neural Network Layer and low-level operators）
2. GPU 架构（GPU Architecture）
3. GPU 上的程序执行（Program Execution on GPU）
4. CUDA 显存操作（CUDA Memory Operation）
5. 定义 CUDA 核函数（Defining CUDA Kernel）

### Slide 06 · 文本分类任务示例

![Slide 06：文本分类与情感分析示例](/assets/slides/lec02-gpu-programming/slide-06.jpg)

**任务定义**：对在线电影评论进行情感分类——正面（Positive）、负面（negative）、中性（neutral）。

**示例样本**：

- **正面评论**（右侧标注点赞图标 👍）：
  > "Spider-Man is an almost-perfect extension of the experience of reading comic-book adventures."
  > （《蜘蛛侠》近乎完美地延续了阅读漫画冒险故事的体验。）
- **负面评论**（右侧标注点踩图标 👎）：
  > "It was a boring! It was a waste of a movie to even be made. It should have been called a family reunion."
  > （太无聊了！拍这部电影简直是浪费资源，它干脆改名叫《家庭聚会》算了。）

### Slide 07 · 简单前馈神经网络结构

![Slide 07：简单前馈神经网络层级结构](/assets/slides/lec02-gpu-programming/slide-07.jpg)

**神经网络层组成**（左侧要点）：

- **Embedding**（嵌入层 / 查找表，lookup table）
- **Linear**（线性层 / 全连接层）
- **Relu**（ReLU 激活层）
- **Average pooling**（平均池化层）
- **Softmax**（归一化指数输出层）

**右侧数据流图（自底向上前向传播）**：

输入文本 `"It is a good movie"` 依次经过以下各层变换：

`“It is a good movie”` → `Embedding` → `Linear` → `Relu` → `Linear` → `Avg` → `Softmax`

### Slide 08 · 底层计算算子

![Slide 08：神经网络分解为底层计算算子](/assets/slides/lec02-gpu-programming/slide-08.jpg)

将右侧前馈网络（`Embedding` → `Linear` → `Relu` → `Linear` → `Avg` → `Softmax`）的各层抽象拆解后，其实际执行归结为几类高度规整的底层计算算子：

- **矩阵乘法**（Matrix multiplication）：支撑 `Linear` 等密集线性变换
- **逐元素算子**（Element-wise ops）：如加法 `add`、缩放 `scale`、`relu` 等
- **归约算子**（Reduce ops）：如求和 `sum`、求均值 `avg` 等（支撑 `Avg` 池化与 `Softmax` 分母归一化）
- **硬件诉求**：高效执行上述大规模并行算子需要借助 **GPU**（Efficient computation requires GPUs）

## 三、GPU 硬件与服务器架构

### Slide 09 · 本讲提纲：GPU 架构

![Slide 09：本讲提纲——GPU 架构](/assets/slides/lec02-gpu-programming/slide-09.jpg)

当前箭头切换至第 2 部分：

1. 神经网络层与底层算子（Neural Network Layer and low-level operators）
2. **当前章节**：GPU 架构（GPU Architecture）
3. GPU 上的程序执行（Program Execution on GPU）
4. CUDA 显存操作（CUDA Memory Operation）
5. 定义 CUDA 核函数（Defining CUDA Kernel）

### Slide 10 · 计算设备对比（CPU、GPU 与 FPGA）

![Slide 10：主流计算设备规格对比](/assets/slides/lec02-gpu-programming/slide-10.jpg)

本页展示了三类典型计算硬件的实物与核心规格：

| 设备类型 | 代表型号 | 核心与线程数 | 主频 / 缓存 / 显存 | 峰值算力与备注 |
| :--- | :--- | :--- | :--- | :--- |
| **CPU** | AMD EPYC 9754 | 128 核 / 256 线程 | 2.25 GHz，256 MB L3 缓存 | 通用多核服务器处理器 |
| **CPU** | Intel Xeon 8593Q | 64 核 / 128 线程 | 2.2 GHz，320 MB L3 缓存 | 通用多核服务器处理器 |
| **GPU** | NVIDIA A6000 | 10,752 核心 | 48 GB 显存 | **38.7 TFLOPS** |
| **FPGA** | Altera Stratix IV（图示实物） | 可编程逻辑阵列 | 可定制片上存储与互连 | 专用可重构硬件加速 |

**底部高亮标注**：单张 NVIDIA A6000 的算力（38.7 TFLOPS）已经超过 2001 年世界排名第一的超级计算机（More powerful than the #1 supercomputer in 2001）。

### Slide 11 · 现代计算服务器硬件配置

![Slide 11：现代多卡 GPU 计算服务器配置示例](/assets/slides/lec02-gpu-programming/slide-11.jpg)

**示例配置（主讲人实验室实机，A Sample Config (my lab)）**：

- **机箱与平台**：CX4860s-EK9 4U 服务器
- **处理器**：2 颗 AMD EPYC 9354 CPU
- **系统内存**：16 条 64 GB DDR5 内存（总计 1 TB）
- **本地存储**：4 块 Intel D7 P5520 15.36 TB PCIe Gen4 NVMe SSD
- **加速卡**：8 张 NVIDIA A6000 48 GB GPU
- **高速卡间互联**：4 组双槽 NVLink 桥接器（4x 2slot NVLink）

**右侧服务器内部俯视结构标注**：

- **后部左右两侧**：各分布 4 张 GPU（PCIe Gen4 x16），左侧标注 `4 GPUs (PCIe Gen4 x16) mapped to GPU1`（对应一侧 CPU/PCIe 根复合体），右侧标注 `4 GPUs (PCIe Gen4 x16) mapped to GPU0`（对应另一侧 CPU/PCIe 根复合体）；上方黄色引线指向 GPU 间插槽区域。
- **中部核心区**：`2 CPUs`（双路 CPU 散热器）及其两侧分布的 `Memory: 24 DIMM DDR5` 内存插槽。
- **中前部散热区**：`8 Internal fans`（8 组高风量内部散热风扇）。
- **前部存储区**：`Storage: 4x 2.5" NVMe` 硬盘位。

### Slide 12 · GPU 间高速互联通信

![Slide 12：GPU-to-GPU 通信带宽对比](/assets/slides/lec02-gpu-programming/slide-12.jpg)

**GPU-to-GPU 互联带宽对比**：

- **NVLink**：`112.5 GB/s`（A6000 所配备的第 3 代 NVLink 双向总带宽）
- **PCIe Gen4**：`32 GB/s`（由 16 条通道组成，每条通道单向带宽 `2 GB/s`，即 `16 lanes × 2 GB/s per lane`）

右侧复用同一台 8 卡 4U 服务器内部结构图，直观说明物理上相邻两张 GPU 通过 NVLink 桥接可获得远超 PCIe Gen4 的直连带宽，而未桥接的跨组 GPU 则需走 PCIe 与 CPU 互连总线。

### Slide 13 · 现代计算服务器拓扑架构

![Slide 13：双路 CPU 与 8 卡 GPU 服务器拓扑架构](/assets/slides/lec02-gpu-programming/slide-13.jpg)

**架构拓扑图解读**：

- **双路 CPU 互联**：两颗 `CPU` 之间通过 `2+1 xGMI` 高速总线相连（AMD EPYC 跨 Socket 互联链路）。
- **外部扩展网卡/外设**：左右两颗 CPU 外侧各自通过一条 `PCIe x16` 链路连接高速扩展卡（如 NIC/InfiniBand 网卡）。
- **GPU 分组挂载**：每颗 CPU 下方各自通过 PCIe 交换/根总线挂载 `4x PCIe Gen5 x16 double width GPUs`（4 张双宽 PCIe Gen5 x16 GPU），整机合计 8 张 GPU。

**为什么服务器拓扑很重要？（Why is it relevant?）**：

- 考虑在**数据并行**（data parallel）训练中将梯度从一张 GPU 传输到另一张 GPU 的场景：同一 CPU 下的两张 GPU 通信只需经过本地 PCIe/NVLink，而跨越两颗 CPU 的 GPU 通信必须额外穿过 `xGMI` 跨路链路，通信路径与有效带宽差异巨大，直接决定分布式集合通信的效率。

### Slide 14 · GPU 服务器内部：算力发生之所

![Slide 14：GPU 服务器内部——算力发生之所](/assets/slides/lec02-gpu-programming/slide-14.jpg)

- **页面主题**：GPU 服务器内部（Inside a GPU server）
- **核心要点**：这里是实际计算发生的地方（where the compute happens）

（注：本页为课堂中承上启下的过渡页，通常配合实物拆解/机房视频或口头演示展示 GPU 服务器内部计算模组。）

### Slide 15 · NVIDIA 数据中心 GPU 产品线对比

![Slide 15：Blackwell、Hopper 与 Ampere 三代 GPU 规格对比](/assets/slides/lec02-gpu-programming/slide-15.jpg)

本页表格横向对比了 NVIDIA 三代旗舰数据中心架构（注：表中 Tensor Core 峰值算力为含 2:4 结构化稀疏时的官方标称值，带浅红底纹高亮的为 LLM 训练/推理最核心的 FP32、FP16/BF16 与显存容量行）：

| 架构（Architecture） | Blackwell | Hopper | Ampere |
| :--- | :--- | :--- | :--- |
| **GPU 型号（GPU Name）** | NVIDIA B200 | NVIDIA H100 | NVIDIA A100 |
| **FP64** | 37 teraFLOPS | 34 teraFLOPS | 9.7 teraFLOPS |
| **FP64 Tensor Core** | 37 teraFLOPS | 67 teraFLOPS | 19.5 teraFLOPS |
| **FP32** | 75 teraFLOPS | 67 teraFLOPS | 19.5 teraFLOPS |
| **FP32 Tensor Core（TF32）** | 2.2 petaFLOPS | 989 teraFLOPS | 312 teraFLOPS |
| **FP16/BF16 Tensor Core** | 4.5 petaFLOPS | 1979 teraFLOPS | 624 teraFLOPS |
| **INT8 Tensor Core** | 9 petaOPs | 3958 teraOPs | 1248 teraOPs |
| **FP8 Tensor Core** | 9 petaFLOPS | 3958 teraFLOPS | `-` |
| **FP4 Tensor Core** | 18 petaFLOPS | `-` | `-` |
| **显存容量（GPU Memory）** | 192 GB HBM3e | 80 GB HBM3 | 80 GB HBM2e |
| **显存带宽（Memory Bandwidth）** | 最高 7.7 TB/s | 3.2 TB/s | 2 TB/s |

从 Ampere（A100）到 Hopper（H100）再到 Blackwell（B200），低精度张量算力（FP16/BF16 → FP8 → FP4）呈指数级跃升，同时 HBM 显存容量与带宽同步扩大以缓解大语言模型的显存墙瓶颈。

### Slide 16 · NVIDIA RTX A6000（GA102）架构剖析

![Slide 16：NVIDIA RTX A6000 (GA102) 整卡微架构](/assets/slides/lec02-gpu-programming/slide-16.jpg)

**右侧核心参数**：

- **型号与核心代号**：NVIDIA RTX A6000（GA102）
- **计算单元**：**84 个 SM**（Streaming Multiprocessors，流多处理器）
- **显存控制器**：**12 个显存控制器**（每个 32-bit 位宽），总显存位宽 **384-bit**
- **二级缓存**：**6 MB L2 Cache**（片上所有 SM 共享）

**左侧芯片架构框图解读**：

- **顶部接口与调度**：`PCI Express 4.0 Host Interface`（主机接口）下方为橙色的 `GigaThread Engine`（全局线程块调度引擎）。
- **计算阵列**：由 **7 个 GPC**（Graphics Processing Cluster，上排 4 个、下排 3 个）构成，每个 GPC 内含 6 个 TPC（共 12 个 SM），合计 $7 \times 12 = 84$ 个 SM；每个 SM 包含绿色核心阵列与黄色 RT Core。
- **中央共享缓存**：横跨芯片中部的浅蓝色 `L2 Cache` 区域。
- **左右边缘**：左右两侧各有 6 个 `Memory Controller`（合计 12 个 32-bit 显存控制器）。
- **底部高速互联**：灰色 `High-Speed Hub` 与绿色 `NVLink - Four x4 Links`。

### Slide 17 · NVIDIA H100（Hopper）整卡架构剖析

![Slide 17：NVIDIA H100 整卡微架构](/assets/slides/lec02-gpu-programming/slide-17.jpg)

**副标题规格**：**132 / 114 个 SM，80 GB HBM3**（注：完整 GH100 芯片包含 144 个 SM，SXM5 版 H100 启用 132 个 SM，PCIe 版 H100 启用 114 个 SM）。

**芯片架构框图解读**：

- **顶部接口与调度**：升级为 `PCI Express 5.0 Host Interface` 与橙色 `GigaThread Engine with MIG Control`（支持多实例 GPU 硬件切分）。
- **计算阵列**：8 个 `GPC`（上排 4 个、下排 4 个），每个 GPC 内含 9 个 TPC（18 个 SM，共 144 个物理 SM 位），呈高度规整的矩阵排布。
- **中央分离式共享缓存**：中部浅蓝色 `L2 Cache` 分为左右两个互连分区（通过双向高速互联同步，总计 50 MB）。
- **左右边缘 HBM3 显存子系统**：左右两侧各布置 3 组 HBM3 堆栈与对应显存控制器（图示为完整 6 堆栈布局，量产 80 GB 版本启用其中 5 组 HBM3 堆栈）。
- **底部互联**：灰色 `High-Speed Hub` 与底部 18 条绿色 `NVLink` 通道（第 4 代 NVLink，双向总带宽达 900 GB/s）。

### Slide 18 · 流多处理器（SM）微架构（Ampere）

![Slide 18：Ampere 流多处理器 SM 内部结构](/assets/slides/lec02-gpu-programming/slide-18.jpg)

**左侧核心规格**：

- **分区结构**：每个 SM 包含 **4 个处理分区（partitions）**，每个分区拥有 **32 个计算核心** $\rightarrow$ 每个分区可同时执行 **32 个线程**（即 1 个 Warp）
- **单 SM 总核心数**：**128 个核心**（$4 \times 32$）
- **寄存器文件**：每个分区配备 **64 KB 寄存器**（访问速度最快的存储介质，整块 SM 合计 256 KB）
- **共享一级缓存**：每个 SM 配备 **128 KB 共享 L1 缓存 / 共享内存**（128 KB shared L1 cache per SM）
- **单周期吞吐**：每个时钟周期可执行 **128 次 FP32 运算**（128 FP32 operations in one cycle）

**右侧 SM 微架构图解读**：

- **4 个对称子分区**：每个子分区自上而下依次包含：
  - `L0 I-Cache + Warp Scheduler + Dispatch (32 thread/clk)`（零级指令缓存、线程束调度器与每周期 32 线程发射单元）
  - `Register File (16,384 x 32-bit)`（$16384 \times 4\text{ B} = 64\text{ KB}$ 寄存器文件）
  - 执行单元阵列：16 个 `FP32 / INT32` 混合通道 + 16 个纯 `FP32` 通道 + 1 个 `TENSOR CORE 3rd Gen`（第 3 代张量核心）
  - 底部 4 个 `LD/ST`（加载/存储单元）与 1 个 `SFU`（特殊函数单元，负责超越函数计算）
- **SM 底部共享部件**：`128KB L1 Data Cache / Shared Memory`（统一配置的一级数据缓存与共享内存）、4 个 `Tex`（纹理单元），以及最底部的 `RT CORE 2nd Generation`（第 2 代光线追踪核心）。

### Slide 19 · H100 流多处理器（SM）微架构（Hopper）

![Slide 19：H100 流多处理器 SM 内部结构](/assets/slides/lec02-gpu-programming/slide-19.jpg)

**左侧核心规格**：

- **分区结构**：每个 SM 仍包含 **4 个处理分区**，每个分区 **32 个核心** $\rightarrow$ 每个分区并行执行 **32 个线程**
- **单 SM 总核心数**：**128 个 FP32 核心**
- **寄存器文件**：每个分区 **64 KB 寄存器**（访问速度最快）
- **共享一级缓存（红字高亮升级）**：每个 SM 的共享 L1 缓存 / 共享内存翻倍至 **256 KB**（相比 Ampere GA102 的 128 KB 提升一倍）

**右侧 H100 SM 微架构图解读**：

- **顶层共享指令缓存**：`L1 Instruction Cache`。
- **4 个对称子分区**：每个分区包含 `L0 Instruction Cache`、`Warp Scheduler (32 thread/clk)`、`Dispatch Unit (32 thread/clk)`、`Register File (16,384 x 32-bit)`；计算单元包含独立的 `INT32`、`FP32`（双列）、`FP64` 单元阵列，以及全新的 `TENSOR CORE 4th GENERATION`（第 4 代张量核心，原生支持 FP8 与异步 WGMMA）；底部为 8 个 `LD/ST` 单元与 1 个 `SFU`。
- **底部新增硬件模块**：浅绿色横条为 Hopper 独有的 **Tensor Memory Accelerator（TMA，张量内存加速器）**，紧邻其下为 `256 KB L1 Data Cache / Shared Memory` 以及 4 个 `Tex` 单元（数据中心计算卡 H100 移除了 RT Core）。

### Slide 20 · H100 新增特性：FP8 运算与张量核心流水线

![Slide 20：H100 新增 FP8 数据格式与张量核心运算流程](/assets/slides/lec02-gpu-programming/slide-20.jpg)

**左图：浮点数位宽布局与“动态范围 vs 精度”权衡**（底部说明：Allocate 1 bit to either range or precision，将 1 个比特灵活分配给动态范围或数值精度）

| 数据格式 | 符号位（sign） | 指数位 / 动态范围（exponent / Range） | 尾数位 / 精度（mantissa / Precision） | 总位宽 |
| :--- | :---: | :---: | :---: | :---: |
| **FP32** | `s`（1 bit） | `e8`（8 bits） | `m23`（23 bits） | 32 bits |
| **FP16** | `s`（1 bit） | `e5`（5 bits） | `m10`（10 bits） | 16 bits |
| **BF16** | `s`（1 bit） | `e8`（8 bits） | `m7`（7 bits） | 16 bits |
| **FP8 (E5M2)** | `s`（1 bit） | `e5`（5 bits，更大范围，适合反向梯度） | `m2`（2 bits） | 8 bits |
| **FP8 (E4M3)** | `s`（1 bit） | `e4`（4 bits） | `m3`（3 bits，更高精度，适合前向权重与激活） | 8 bits |

**右图：SM 内 Tensor Core（TC）的多精度累加与输出流水线**（底部说明：Support for multiple accumulator and output types，支持多种累加器与输出数据类型）

1. **输入**：两个 `FP8 matrix`（FP8 输入矩阵）送入绿色 `TC`（Tensor Core）模块。
2. **乘加运算**：先执行 `multiply`（矩阵乘法），随后进入 `accumulate into FP32 or FP16`（以 FP32 或 FP16 高精度循环累加，避免低精度溢出或舍入误差累积）。
3. **后处理与转换**：累加结果离开 TC 后，在 `SM` 内经过 `bias/act/...`（偏置加与激活函数等融合后处理）以及 `convert`（类型转换）。
4. **输出**：写回为 `FP32 | FP16 | BF16 | FP8 matrix` 中的任意目标精度矩阵。

### Slide 21 · CPU 与 GPU 核心规格横向对比

![Slide 21：CPU (AMD EPYC 9754) 与 GPU (A6000) 规格对比](/assets/slides/lec02-gpu-programming/slide-21.jpg)

| 指标 | CPU（AMD EPYC 9754） | GPU（NVIDIA A6000） |
| :--- | :--- | :--- |
| **并发线程数（num. threads）** | 256 | 10,752 |
| **时钟频率（clock）** | 2.25 GHz | 1.8 GHz |
| **峰值算力（compute）** | 576 GFlops | 38.7 TFlops |
| **功耗（Power）** | 360 W | 300 W |

对比可见：尽管 GPU 的单核时钟频率略低于 CPU，但凭借高出 40 倍以上的海量轻量级计算核心，在更低功耗（300 W vs 360 W）下实现了高出约 67 倍的吞吐算力。

## 四、GPU 上的程序执行模型

### Slide 22 · 本讲提纲：GPU 上的程序执行

![Slide 22：本讲提纲——GPU 上的程序执行](/assets/slides/lec02-gpu-programming/slide-22.jpg)

当前箭头切换至第 3 部分：

1. 神经网络层与底层算子（Neural Network Layer and low-level operators）
2. GPU 架构（GPU Architecture）
3. **当前章节**：GPU 上的程序执行（Program Execution on GPU）
4. CUDA 显存操作（CUDA Memory Operation）
5. 定义 CUDA 核函数（Defining CUDA Kernel）

### Slide 23 · GPU 异构编程模型（Host 与 Device）

![Slide 23：GPU 异构编程模型](/assets/slides/lec02-gpu-programming/slide-23.jpg)

- **CPU —— 主机端（host）**
  - 运行常规串行控制程序（C++）
- **GPU —— 设备端（device）**
  - 运行并行化的 CUDA 核函数代码（cuda kernel code）
- **CUDA 异构协作模式**：同一份 CUDA 程序中，一部分代码在 CPU 上运行，另一部分代码在 GPU 上运行
- **显式数据迁移**：程序需要在系统主存（system memory）与 GPU 显存（GPU memory）之间主动搬运数据

### Slide 24 · CUDA 示例：向量加法核函数

![Slide 24：CUDA 向量加法核函数示例](/assets/slides/lec02-gpu-programming/slide-24.jpg)

**示例**：使用 CUDA 将两个向量相加（定义 CUDA 核函数，Define CUDA kernel function）

```cpp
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

**代码解析**：

- `__global__` 声明该函数为运行在 GPU 上、由 CPU 调用的核函数。
- 每个线程根据全局索引公式 `i = blockDim.x * blockIdx.x + threadIdx.x` 定位自身负责的数组元素，并通过 `if (i < n)` 防止越界访问。
- `main()` 中通过三重尖括号 `<<<1, N>>>` 启动 1 个线程块、包含 `N` 个线程来并行完成向量逐元素相加。

### Slide 25 · CUDA 核函数（Kernel）核心概念

![Slide 25：CUDA 核函数核心概念](/assets/slides/lec02-gpu-programming/slide-25.jpg)

- 每个 **Kernel**（核函数）都是一个运行在 GPU 上的函数（程序）
- 从单个线程的视角看，核函数代码本身是**串行编写**的（Program itself is serial）
- GPU 可以**同时并发运行数以万计（10k+）的线程**
- 每个线程利用自身的**线程索引**（thread index）去定位并计算属于自己的那一部分数据

### Slide 26 · GPU 上的 SIMT 执行模型

![Slide 26：GPU 上的 SIMT 执行模型与线程层次](/assets/slides/lec02-gpu-programming/slide-26.jpg)

**左侧核心要点**：

- **SIMT**：单指令多线程（Single Instruction Multiple Threads）
- 线程（Threads）被组织为**线程块**（Thread Blocks）
- 线程块（Thread Blocks）进一步被组织为**网格**（Grid）
- 每个核函数在 GPU 上以“**由线程块构成的网格，每个线程块由线程构成**”（Grid of Blocks of Threads）的三级层次形式执行

**右侧硬件抽象示意图**：

方框标示 `GPU`，内部排列多个 `SM`（流多处理器）单元，底部大括号标注总数 **84**（对应前文 RTX A6000 的 84 个 SM）。

### Slide 27 · 指令与线程块在 GPU 上的调度执行

![Slide 27：Grid 中的线程块向 GPU SM 映射调度](/assets/slides/lec02-gpu-programming/slide-27.jpg)

**图示说明（How instructions are executed on GPU）**：

- **左侧逻辑视图（Grid）**：浅蓝色 `Grid` 方框内包含多个独立的 `Thread Block`（线程块）。
- **右侧物理硬件（GPU）**：方框内包含多个 `SM`（流多处理器）。
- **调度映射（黑色箭头）**：硬件全局调度器（GigaThread Engine）将 Grid 中的各个 `Thread Block` 动态分配到不同的空闲 `SM` 上执行。同一 Thread Block 内的所有线程必然被调度到同一个 SM 上执行，从而保证块内线程可以共享片上 Shared Memory 并进行同步；而不同 Thread Block 之间相互独立，可按任意顺序并行或分批调度到任意 SM 上。

### Slide 28 · 核函数线程的执行粒度：线程束（Warp）

![Slide 28：SM 将线程块划分为 Warp 执行](/assets/slides/lec02-gpu-programming/slide-28.jpg)

- SM 会把分配给它的线程块（CUDA 程序实例）进一步划分为若干个 **Warp（线程束）**
- **Warp** 是 GPU 创建、管理、调度和执行线程的基本硬件单位
- 每个 Warp 包含 **32 个线程**（课堂思考：为什么是 32？——这与 Slide 18/19 中每个 SM 分区内置 32 个执行核心及每周期 32 线程的 Warp 调度发射宽度严格一一对应）
  - 同一 Warp 内的线程从相同的程序起始地址开始执行
  - 每个线程拥有自己独立的程序计数器（program counter）与寄存器（registers）
  - 在同一时钟周期内，Warp 内所有活跃线程执行一条共同的指令
  - 线程可以进行条件分支并独立执行（分支分化时由硬件掩码串行化不同路径，并在汇合点重新收敛）

### Slide 29 · GPU 上的 Warp 调度与零开销上下文切换

![Slide 29：Warp 在 GPU 上的执行上下文与调度机制](/assets/slides/lec02-gpu-programming/slide-29.jpg)

- 在整个 Warp 的生命周期内，其**执行上下文始终常驻在 SM 片上**（包括程序计数器 Program counter、寄存器 Registers 以及共享内存 Shared memory），无需像 CPU 那样换入换出主存
- 因此，**Warp 到 Warp 之间的上下文切换是瞬时（零开销）的**（Warp-to-warp context switch is instant）
- 在运行期，**Warp 调度器**（warp scheduler）每个周期执行以下动作：
  - 选择一个拥有就绪活跃线程（active threads）的 Warp（例如当其他 Warp 在等待显存访存数据时，立即切换去执行已就绪的 Warp 以隐藏访存延迟）
  - 向该 Warp 中的线程发射指令
- 单个 SM 上能同时驻留的 Warp 数量（即占用率 Occupancy），取决于每个线程/线程块所申请的寄存器与共享内存总量，以及 SM 可用的片上硬件资源上限

### Slide 30 · 单个线程块在单个 SM 上的并行执行

![Slide 30：单个线程块拆分为 4 个 Warp 映射到 SM 的 4 个分区](/assets/slides/lec02-gpu-programming/slide-30.jpg)

**核心结论**：每个 SM 在同一时刻可以并行执行 **4 个 Warp**（4 warps can be executed in parallel at one time on each SM）。

**图示解读**：

- **左侧（Grid 与 Thread Block）**：`Grid` 中包含多个 `Thread Block`，前景的线程块被划分为 `Warp1`、`Warp2`、`Warp3`、`Warp4` 四个线程束（每个 32 线程，共 128 线程）。
- **右侧（GPU 与 SM）**：`GPU` 内部展示单个 `SM`，被虚线十字划分为 4 个子分区（左上标注 `partition1`）。
- **紫色映射箭头**：`Warp1`、`Warp2`、`Warp3`、`Warp4` 分别被映射到该 SM 的 4 个独立处理分区中同步并行执行。

### Slide 31 · CPU 与 GPU 之间的数据传输与带宽层级

![Slide 31：CPU-GPU 数据搬运路径与带宽层级](/assets/slides/lec02-gpu-programming/slide-31.jpg)

**系统带宽层级对比图**：

- **CPU ↔ System Memory（系统主存）**：内存总线带宽约 **`64 ~ 512 GB/s`**
- **CPU ↔ GPU（PCIe 总线）**：PCIe Gen4 x16 互联带宽仅 **`32 GB/s`**（整个系统最窄的通信瓶颈）
- **GPU Memory（显存）↔ SM 阵列（84 个 SM）**：RTX A6000 内部 GDDR6 显存带宽高达 **`768 GB/s`**（H100 的 HBM3 更是高达 3.2 TB/s）

**数据流动色块示意**：

输入数据（蓝色方块）需先从 `System Memory` 经 `PCIe (32 GB/s)` 拷贝至 `GPU Memory`，再以高带宽（`768 GB/s`）送入 `SM` 进行计算；计算结果（橙色/浅杏色方块）由 `SM` 写回 `GPU Memory`，最终再经 `PCIe` 拷回 `System Memory`。由于 PCIe 带宽比 GPU 内部显存带宽低一个数量级以上，高效 GPU 编程的核心原则之一就是**尽量减少 CPU-GPU 间的数据拷贝次数**。

### Slide 32 · CUDA 代码编译流程（NVCC）

![Slide 32：NVCC 编译 CUDA 源代码流程图](/assets/slides/lec02-gpu-programming/slide-32.jpg)

**编译流程图（自顶向下）**：

1. **输入源码**：包含 CUDA 扩展语法的集成 C/C++ 程序（`Integrated C programs with CUDA extensions`，通常为 `.cu` 文件）
2. **NVCC 编译器（NVCC Compiler）**：将源码自动分离为两条编译管线：
   - **左侧主机代码（Host Code）** → 交由 `Host C preprocessor, compiler / linker`（主机端 C/C++ 预处理器、编译器与链接器，如 `gcc`/`g++`）编译为 CPU 机器码
   - **右侧设备代码（Device Code (PTX)）** → 先编译为虚拟汇编指令集 PTX，再经由 `Device just-in-time compiler`（设备端即时编译器 / `ptxas`）生成目标 GPU 架构的本地机器指令（SASS）
3. **最终运行平台**：整合输出至异构计算平台（`Heterogeneous Computing Platform with CPUs, GPUs`）执行

**底部典型编译命令（生成供 Python/C++ 加载的共享动态库）**：

```bash
nvcc -o output.so --shared src.cu -Xcompiler -fPIC
```

- `-o output.so`：指定输出的共享库文件名
- `--shared`：生成动态链接库（Shared Object）
- `src.cu`：输入的 CUDA 源文件
- `-Xcompiler -fPIC`：向底层主机 C++ 编译器透传 `-fPIC`（生成位置无关代码，Position-Independent Code）

## 五、CUDA 显存管理与异步拷贝

### Slide 33 · 本讲提纲：CUDA 显存操作

![Slide 33：本讲提纲——CUDA 显存操作](/assets/slides/lec02-gpu-programming/slide-33.jpg)

当前箭头切换至第 4 部分：

1. 神经网络层与底层算子（Neural Network Layer and low-level operators）
2. GPU 架构（GPU Architecture）
3. GPU 上的程序执行（Program Execution on GPU）
4. **当前章节**：CUDA 显存操作（CUDA Memory Operation）
5. 定义 CUDA 核函数（Defining CUDA Kernel）

### Slide 34 · CUDA 程序执行的标准生命周期

![Slide 34：CUDA 程序执行的五个标准步骤](/assets/slides/lec02-gpu-programming/slide-34.jpg)

一个标准的 CUDA 程序遵循以下五步执行流程：

1. **分配显存**：CPU 调用 `cudaMalloc` 在 GPU 上分配显存空间
2. **拷入数据（Host → Device）**：CPU 调用 `cudaMemcpy` 将输入数据从主存复制到 GPU 显存
3. **启动核函数**：CPU 在 GPU 上发起（launch）CUDA 核函数执行并行计算
4. **拷回结果（Device → Host）**：CPU 调用 `cudaMemcpy` 将计算结果从 GPU 显存复制回主存
5. **释放显存**：CPU 调用 `cudaFree` 释放不再使用的 GPU 显存

### Slide 35 · 分配 GPU 显存（`cudaMalloc`）

![Slide 35：cudaMalloc 接口、示例与二级指针内存图示](/assets/slides/lec02-gpu-programming/slide-35.jpg)

**API 函数签名**：

```cpp
cudaError_t cudaMalloc(void** devPtr, size_t size)
```

- `devPtr`：指向“已分配设备显存指针”的指针（二级指针，用于将分配好的 GPU 显存首地址写回给主机端指针变量）
- `size`：请求分配的显存大小，单位为**字节**（bytes）

**代码示例**：

```cpp
int *dA;
cudaMalloc(&dA, n * sizeof(int));

float *dB;
cudaMalloc(&dB, n * sizeof(float));
```

- **可见性**：通过 `cudaMalloc` 分配的全局显存可被 GPU 上的**所有线程**访问（The allocated mem is accessible by all threads）。

**右侧指针内存示意图解读**：

- 在 **CPU mem** 中，指针变量 `devPtr` 自身存放在主机内存地址 `306` 处；调用 `cudaMalloc` 时传入的是它的地址 `&devPtr`（值为 `306`）。
- `cudaMalloc` 在 **GPU memory** 中分配了一段连续显存块（示例地址 `12, 13, 14, 15, 16`），并将该块的首地址 `12` 写入主机地址 `306` 处的 `devPtr` 变量中。
- 由此，主机端变量 `devPtr` 存储的值为 `12`（指向 GPU 显存），但切记不可在 CPU 代码中直接解引用该 GPU 地址。

### Slide 36 · 释放 GPU 显存（`cudaFree`）

![Slide 36：cudaFree 释放 GPU 显存](/assets/slides/lec02-gpu-programming/slide-36.jpg)

- **重要提醒**：切勿忘记释放显存（donot forgot!），否则会导致严重的显存泄漏（OOM）。

**API 函数签名**：

```cpp
cudaError_t cudaFree(void *devPtr);
```

- **参数说明（Parameters）**：
  - `devPtr`：指向待释放 GPU 显存区域的设备指针（A device pointer to the memory you want to free）。

### Slide 37 · GPU 内存层次结构

![Slide 37：GPU 寄存器、共享内存与全局显存三层结构](/assets/slides/lec02-gpu-programming/slide-37.jpg)

GPU 编程模型暴露了三类核心存储层级（速度由快到慢、作用域由小到大）：

- **私有寄存器（Private registers）**
  - 每个线程独享，**访问速度最快**（fastest to access）
- **共享内存（Shared memory）**
  - 每个线程块（Thread Block）独享一份片上共享内存
  - 对同一线程块内的所有线程可见（Visible to all threads in a block）
  - 在 CUDA 代码中使用 `__shared__` 修饰符声明
- **全局显存（Global GPU memory）**
  - 所有线程均可访问（All threads can access global gpu memory）
  - 在同一个应用程序的多次核函数启动之间数据持久存在（Persistent across kernel launches in the same app）

右侧附带 Ampere SM 微架构图，直观对应片上 `Register File`（寄存器）与底部 `128KB L1 Data Cache / Shared Memory`（共享内存）的物理位置。

### Slide 38 · 主机与设备间的数据拷贝（`cudaMemcpy`）

![Slide 38：cudaMemcpy 主机与设备间数据拷贝](/assets/slides/lec02-gpu-programming/slide-38.jpg)

**功能**：在不同设备间复制数据——从 CPU 到 GPU，或从 GPU 到 CPU（Copy data from devices: cpu to gpu, gpu to cpu）。

**API 函数签名**：

```cpp
cudaError_t cudaMemcpy(void* dst, const void* src,
                       size_t count, cudaMemcpyKind kind)
```

**参数说明（Parameters）**：

- `dst`：目标内存地址（Destination memory address）
- `src`：源内存地址（Source memory address）
- `count`：待复制的数据大小，单位为**字节**（Size in bytes to copy）
- `kind`：传输方向类型，常用 `cudaMemcpyHostToDevice`（主机到设备）或 `cudaMemcpyDeviceToHost`（设备到主机）

**调用示例**：

```cpp
cudaMemcpy(dGPU, hCpu, n * sizeof(int), cudaMemcpyHostToDevice);
```

### Slide 39 · H100 新增特性：张量内存加速器（TMA）

![Slide 39：H100 张量内存加速器 TMA 与二维张量分块异步拷贝](/assets/slides/lec02-gpu-programming/slide-39.jpg)

**异步拷贝 API 与同步屏障**：

```cpp
void cuda::memcpy_async(void* destination, void const* source,
    Shape size, cuda::barrier<Scope, CompletionFunction>& barrier);

barrier.wait();
```

**下方示意图（内存中二维张量的 TMA 块拷贝）**：

- **整体张量区域**：绿色区域为 `2D Tensor in Mem`（内存中的二维张量），其有效尺寸为 `Tensor height` × `Tensor width`，左下角起点为 `base addr`（基地址）。
- **内存对齐填充**：右侧黄色区域为 `padding`（对齐填充字节），因此行步长 `Tensor stride` 等于有效宽度加上填充宽度。
- **目标拷贝子块**：绿色张量内部的粉色矩形区域为 `Region to copy`（待拷贝区域），尺寸为 `block height` × `block width`。
- **硬件优势**：传统 GPU 需要线程手工计算每个元素的地址并逐个发起访存指令；而 H100 的 **TMA（Tensor Memory Accelerator）** 硬件单元只需单线程下发描述符（基址、步长、块尺寸），即可自动在全局显存与共享内存之间完成多维张量块的异步 DMA 搬运与越界填充，并结合 `cuda::barrier` 在传输完成时通知计算线程，极大释放计算核心与寄存器压力。

### Slide 40 · Hopper GPU 中的异步执行流水线

![Slide 40：Hopper GPU 异步执行流水线与 A100/H100 同步原语对比](/assets/slides/lec02-gpu-programming/slide-40.jpg)

**上图：三轨重叠的异步执行流水线示意图**

三条水平时间轴展示了数据搬运与计算的完全重叠（绿、蓝、紫分别代表连续的三个数据分块 / 流水阶段）：

1. **Async Mem Copy（异步内存拷贝轨道）**：依次执行绿色 `Copy into SMEM` → 蓝色 `Copy` → 绿色 `Copy to Global`（写回全局显存）→ 紫色 `Copy` → 蓝色 `Copy` → 紫色 `Copy`。
2. **Pipelined Processing（流水线计算轨道）**：绿色分块拷贝就绪后立即启动绿色 `Process`，同时后台并行预取蓝色分块；绿色计算完成并触发写回时，无缝衔接蓝色 `Process` 与紫色 `Process`。
3. **Independent Threads（独立线程工作轨道）**：在等待异步拷贝或屏障期间，独立线程可同步执行绿色 `Independent Work`、蓝色 `Work`、紫色 `Work`，进一步掩盖延迟。

黑色与蓝色斜向箭头清晰标注了各轨道间由异步事务屏障驱动的依赖触发关系。

**下表：CUDA 编程模型异步原语在 A100 与 H100 上的硬件演进对比**

| CUDA 编程模型接口（CUDA Programming Model Exposure） | A100（Ampere） | H100 新增能力（New for H100） |
| :--- | :--- | :--- |
| `Barrier.arrive()`, `Barrier.wait()` | 异步屏障（Asynchronous Barrier） | **异步事务屏障（Asynchronous Transaction Barrier）**，可直接追踪异步拷贝完成的字节数 |
| `Barrier.arrive()`, `Barrier.wait()`（等待行为） | 等待者在 SMEM 中自旋轮询（Waiter spins in SMEM） | **等待者休眠直至所有线程/事务到达（Waiter sleeps until all threads arrive）**，大幅降低功耗与指令发射占用 |
| `Memcpy_async()` | 直接拷贝到 SMEM（Direct copy to SMEM，仍需线程逐元素发起） | **专用异步内存拷贝硬件单元 TMA（Asynchronous mem copy unit, called TMA）** |

## 六、定义与调用 CUDA 核函数及实战代码

### Slide 41 · 本讲提纲：定义 CUDA 核函数

![Slide 41：本讲提纲——定义 CUDA 核函数](/assets/slides/lec02-gpu-programming/slide-41.jpg)

当前箭头切换至第 5 部分（最后一部分）：

1. 神经网络层与底层算子（Neural Network Layer and low-level operators）
2. GPU 架构（GPU Architecture）
3. GPU 上的程序执行（Program Execution on GPU）
4. CUDA 显存操作（CUDA Memory Operation）
5. **当前章节**：定义 CUDA 核函数（Defining CUDA Kernel）

### Slide 42 · 主机与设备函数的限定符声明

![Slide 42：CUDA 主机与设备函数执行空间限定符](/assets/slides/lec02-gpu-programming/slide-42.jpg)

- 主机端（host）与设备端（device）代码可以写在同一个 `.cu` 源文件中
- 通过函数执行空间限定符（keyword）明确告知编译器该函数在哪里被调用、在哪里执行：

| 关键字（keyword） | 调用位置（call on） | 执行位置（execute on） |
| :--- | :--- | :--- |
| `__global__` | host（CPU） | device（GPU） |
| `__device__` | device（GPU） | device（GPU） |
| `__host__` | host（CPU） | host（CPU） |

（注：未添加任何限定符的普通函数默认为 `__host__`；`__host__ __device__` 也可组合使用以同时生成主机与设备两份代码。）

### Slide 43 · 定义在 GPU 上执行的核函数（`__global__`）

![Slide 43：使用 __global__ 定义在 GPU 上执行的核函数](/assets/slides/lec02-gpu-programming/slide-43.jpg)

**核心语法**：使用 `__global__` 定义核函数（Define kernel function, `__global__`），其返回类型必须为 `void`：

```cpp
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

### Slide 44 · 运行时配置并调用核函数

![Slide 44：在运行时指定 Grid 与 Block 维度调用核函数](/assets/slides/lec02-gpu-programming/slide-44.jpg)

- 主机程序在**运行时**为核函数指定 Grid–Block–Thread 的执行配置（grid-block-threads configurations）：
  - `Dg` 与 `Db` 的类型可以是 `dim3`（三维结构，缺省维度默认为 1）或 `int`（一维标量）

```cpp
dim3 Dg(4, 2, 1);
dim3 Db(8, 8, 1);
kernelFuncName<<<Dg, Db>>>(args);
```

- **`Dg`**：网格尺寸（size of grid，即包含的线程块数量）
  - 总线程块数 = `Dg.x * Dg.y * Dg.z`（上例为 $4 \times 2 \times 1 = 8$ 个线程块）
- **`Db`**：线程块尺寸（size of block，即每个线程块包含的线程数量）
  - 单块总线程数 = `Db.x * Db.y * Db.z`，**硬件上限为不超过 1024**（`<= 1024`，上例为 $8 \times 8 \times 1 = 64$ 个线程）

### Slide 45 · 设备端运行时内置变量

![Slide 45：CUDA 设备端内置坐标与维度变量](/assets/slides/lec02-gpu-programming/slide-45.jpg)

- 主机端在 GPU 设备上启动核函数
- 每个核函数线程都需要知道“当前正在运行的是哪一个线程”
- 编译器会自动为每个线程提供只读内置变量（built-in variables），均带有 `x`、`y`、`z` 三个分量字段：

| 内置变量 | 类型 | 含义 |
| :--- | :--- | :--- |
| `gridDim` | `dim3` | 网格（Grid）的维度大小（各维度的线程块数） |
| `blockIdx` | `uint3` | 当前线程块（Block）在网格内的三维索引 |
| `blockDim` | `dim3` | 线程块（Block）的维度大小（各维度的线程数） |
| `threadIdx` | `uint3` | 当前线程（Thread）在所属线程块内的三维索引 |

### Slide 46 · 从 CPU 端启动 CUDA 核函数

![Slide 46：从 CPU 端向上取整计算 Block 数并启动核函数](/assets/slides/lec02-gpu-programming/slide-46.jpg)

**在 GPU 上运行核函数（Running kernels on GPU）**：

```cpp
// n: the size of the vector（向量长度）
int n = 1024;
int threads_per_block = 256;
int num_blocks = (n + threads_per_block - 1) / threads_per_block;
VecAddKernel<<<num_blocks, threads_per_block>>>(dA, dB, dC, n);
```

**工程要点**：`(n + threads_per_block - 1) / threads_per_block` 是 CUDA 编程中最经典的**整数向上取整公式** $\lceil n / B \rceil$，确保即便 `n` 不能被 `threads_per_block` 整除，也能分配足够的线程块覆盖全部元素（多余的尾部线程由核函数内的 `if (i < n)` 保护跳过）。

### Slide 47 · 矩阵计算的 CUDA 代码示例（章节过渡）

![Slide 47：矩阵计算的 CUDA 代码示例过渡页](/assets/slides/lec02-gpu-programming/slide-47.jpg)

- **专题标题**：面向矩阵计算的 CUDA 代码示例（CUDA Code Examples for Matrix Computation）

本页引出后续多维线程索引与向量/矩阵计算的完整实现代码。

### Slide 48 · 基于 CUDA 的矩阵乘法 Notebook 示例

![Slide 48：基于 CUDA 的矩阵乘法 Notebook 与 Colab 链接](/assets/slides/lec02-gpu-programming/slide-48.jpg)

**主题**：使用 CUDA 实现矩阵乘法（Matrix Multiplication with CUDA）

- 请参阅课程配套 Jupyter Notebook 代码示例（See notebook example.）
- 代码仓库地址：[https://github.com/llmsystem/llmsys_code_examples/blob/main/simple_cuda_demo/CUDA_Code_Examples.ipynb](https://github.com/llmsystem/llmsys_code_examples/blob/main/simple_cuda_demo/CUDA_Code_Examples.ipynb)
- 可将其上传至 **Google Colab** 中直接配置 GPU 环境运行调试（You may upload and run it in Google Colab.）

### Slide 49 · 二维网格与线程块：矩阵加法核函数

![Slide 49：使用二维线程索引实现矩阵加法核函数](/assets/slides/lec02-gpu-programming/slide-49.jpg)

```cpp
__global__ void MatAddKernel(float* A, float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    C[i * N + j] = A[i * N + j] + B[i * N + j];
}

int main() {
    int N = 32;
    dim3 threads_per_block(N, N);
    int num_blocks = 1;
    MatAddKernel<<<num_blocks, threads_per_block>>>(dA, dB, dC, N);
}
```

**代码解析**：

- 对于 $N \times N$ 按行主序（row-major）展平存储的二维矩阵，每个线程通过二维全局坐标 `(i, j)` 映射到一维线性下标 `i * N + j`。
- 当 $N = 32$ 时，单个线程块包含 $32 \times 32 = 1024$ 个线程，恰好触及单块最大线程数上限（1024），因此只需 `num_blocks = 1` 即可覆盖整个矩阵；若矩阵尺寸更大，则需扩展为二维 Grid（如 Slide 53 所示，并在核函数中加上 `if (i < N && j < N)` 边界检查）。

### Slide 50 · 三维网格与线程块配置及 A6000 并发思考题

![Slide 50：三维 Grid 与 Block 配置及 A6000 并发执行思考题](/assets/slides/lec02-gpu-programming/slide-50.jpg)

```cpp
int main() {
    dim3 threads_per_block(2, 4, 8);
    dim3 blocks_per_grid(2, 3, 4);
    fullKernel<<<blocks_per_grid, threads_per_block>>>(some_input, some_output);
}
```

**配置维度计算**：

- 每个网格包含的线程块数：`24 blocks per grid`（$2 \times 3 \times 4 = 24$）
- 每个线程块包含的线程数：`64 threads per block`（$2 \times 4 \times 8 = 64$，即 2 个 Warp）
- 核函数启动的总线程数：`1536 threads in total`（$24 \times 64 = 1536$）

**随堂思考题**：能否在 NVIDIA A6000 上同时并发运行这全部 1536 个线程？（`can you run this simultaneously on A6000?`）

- **硬件验证**：RTX A6000 拥有 84 个 SM、10,752 个并发核心（每个 SM 有 4 个分区，单周期可同时发射 4 个 Warp = 128 线程）。本次启动仅有 24 个线程块、每个线程块仅 2 个 Warp，24 个线程块可以一次性全部分配到 24 个不同的 SM 上（仅占用 84 个 SM 中的一小部分），且每个 SM 只需同时执行 2 个 Warp（远小于单 SM 的 4 分区并行能力），因此完全可以在 A6000 上**真正同时并行执行**。

### Slide 51 · 三维全局线程索引（`tid`）通用计算公式

![Slide 51：三维 Grid 与三维 Block 的全局线性线程索引计算](/assets/slides/lec02-gpu-programming/slide-51.jpg)

```cpp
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
```

**三维展平公式拆解**：

1. **块全局编号 `block_id`**：在三维网格中按 `x` 最快变化、`y` 次之、`z` 最慢变化的顺序展平：
   $$\text{block\_id} = \text{blockIdx.x} + \text{blockIdx.y}\cdot\text{gridDim.x} + \text{blockIdx.z}\cdot\text{gridDim.x}\cdot\text{gridDim.y}$$
2. **块起始偏移 `block_offset`**：当前线程块之前所有线程的总数：
   $$\text{block\_offset} = \text{block\_id} \times (\text{blockDim.x}\cdot\text{blockDim.y}\cdot\text{blockDim.z})$$
3. **块内局部编号 `thread_offset`**：在三维线程块内以同样的 `x → y → z` 顺序展平：
   $$\text{thread\_offset} = \text{threadIdx.x} + \text{threadIdx.y}\cdot\text{blockDim.x} + \text{threadIdx.z}\cdot\text{blockDim.x}\cdot\text{blockDim.y}$$
4. **全局唯一线程号 `tid`**：`tid = block_offset + thread_offset`，据此对一维连续显存 `din[tid]` 执行逐元素映射 `func(...)` 并写回 `dout[tid]`。

### Slide 52 · 完整示例：CUDA 向量加法端到端流程

![Slide 52：CUDA 向量加法端到端主机端封装函数](/assets/slides/lec02-gpu-programming/slide-52.jpg)

```cpp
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

完整串联了 CUDA 执行的五个步骤：显存分配（`cudaMalloc`）→ 主机到设备拷贝（`cudaMemcpyHostToDevice`）→ 一维网格/线程块配置与核函数启动 → 设备到主机拷贝（`cudaMemcpyDeviceToHost`）→ 显存释放（`cudaFree`）。

### Slide 53 · 完整示例：CUDA 矩阵加法端到端流程

![Slide 53：CUDA 矩阵加法端到端主机端封装函数](/assets/slides/lec02-gpu-programming/slide-53.jpg)

```cpp
void MatAddCUDA(int* Acpu, int* Bcpu, int* Ccpu, int n) {
    int *dA, *dB, *dC;
    cudaMalloc(&dA, n * n * sizeof(int));
    cudaMalloc(&dB, n * n * sizeof(int));
    cudaMalloc(&dC, n * n * sizeof(int));

    cudaMemcpy(dA, Acpu, n * n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, Bcpu, n * n * sizeof(int), cudaMemcpyHostToDevice);

    int THREADS = 32;
    int BLOCKS = (n + THREADS - 1) / THREADS;
    dim3 threads(THREADS, THREADS); // should be <= 1024
    dim3 blocks(BLOCKS, BLOCKS);
    MatAddKernel<<<blocks, threads>>>(dA, dB, dC, n);

    cudaMemcpy(Ccpu, dC, n * n * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
}
```

**要点说明**：

- 矩阵规模为 $n \times n$，显存分配与拷贝字节数均为 `n * n * sizeof(int)`。
- 使用二维 `dim3 threads(32, 32)`（每块 1024 线程，满足 `<= 1024` 约束）与二维 `dim3 blocks(BLOCKS, BLOCKS)` 覆盖任意尺寸的方阵（实际生产代码中 `MatAddKernel` 需配套 `if (i < n && j < n)` 边界防护，且指针类型需与 `int*` 保持一致）。

## 七、课程总结、推荐阅读与作业测验

### Slide 54 · 总结一：神经网络层与底层算子

![Slide 54：课程总结一——神经网络层与底层计算算子](/assets/slides/lec02-gpu-programming/slide-54.jpg)

- **神经网络（Neural network）**
  - 由若干网络层（layers）组合而成，每一层定义了输入与输出的向量/嵌入表示（vectors / embeddings）
  - 每一层的计算均可分解为底层基础算子（low-level operators），并最终交由底层计算设备（GPU、CPU、FPGA 等）执行

### Slide 55 · 总结二：GPU 硬件架构与线程组织层次

![Slide 55：课程总结二——GPU 硬件架构与线程组织层次](/assets/slides/lec02-gpu-programming/slide-55.jpg)

- **GPU 硬件组成**
  - **流多处理器（SMs，streaming processing units）**
    - 每个 SM 包含 4 个处理分区，每个分区配备 32 个计算核心
    - 配备片上共享 L1 缓存（shared L1 cache）
  - **全局显存（memory）**
  - **二级缓存（L2 cache）**：由芯片上所有 SM 共同共享
- **线程组织层次**
  - 线程按“由线程块组成的网格（grid of thread blocks）”进行组织
  - 每个线程块在调度到单个 SM 后，被划分为多个 **Warp** 在该 SM 上并行执行

### Slide 56 · 总结三：CUDA 基础操作流程

![Slide 56：课程总结三——CUDA 基础操作流程](/assets/slides/lec02-gpu-programming/slide-56.jpg)

- **基础 GPU CUDA 编程操作**
  - **显存分配**（memory allocation）：`cudaMalloc` / `cudaFree`
  - **数据搬运**（data movement）：`cudaMemcpy`
  - **创建线程并在 SM 上运行**（creating threads and running on SMs）
    - 通过执行配置指定网格内的线程块数量与每块内的线程数量
  - **在线程内定位并访问 GPU 显存中的数据**（referring to data in GPU memory within a thread）
    - 利用编译器内置的线程/块索引变量（`gridDim`、`blockIdx`、`blockDim`、`threadIdx`）计算目标数据下标

### Slide 57 · 推荐阅读材料

![Slide 57：推荐阅读——大规模并行处理器编程第 4 版](/assets/slides/lec02-gpu-programming/slide-57.jpg)

- **教材章节**：《Programming Massively Parallel Processors》（《大规模并行处理器编程》）第 4 版，第 2、3、4 章（Chap 2, 3, 4）
- **在线阅读链接**：[https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/?sso_link=yes&sso_link_from=cmu-edu](https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/?sso_link=yes&sso_link_from=cmu-edu)
- **访问权限**：对 CMU 在校学生免费开放（Free for CMU students）

### Slide 58 · 作业一（Assignment 1）

![Slide 58：Assignment 1 作业发布链接](/assets/slides/lec02-gpu-programming/slide-58.jpg)

- **作业主页**：[https://llmsystem.github.io/llmsystemhomework/](https://llmsystem.github.io/llmsystemhomework/)
- 本站中文导读与实现解析请见：[Assignment 1：CUDA 并行核函数编程](../hw1-cuda/)

### Slide 59 · 随堂测验（Quiz 1.2）

![Slide 59：随堂测验 Quiz 1.2](/assets/slides/lec02-gpu-programming/slide-59.jpg)

- **课堂环节**：Quiz 1.2（随堂测验，检验本讲 GPU 硬件架构、Warp 执行机制与 CUDA 核函数索引计算掌握情况）
