本指南对应卡内基梅隆大学（CMU）2026 年秋季学期研究生课程 **11-868: Large Language Model Systems**（由 CMU Li Lab 开设，[课程官网 ↗](https://llmsystem.github.io/llmsystem2026fall/) · [作业平台 ↗](https://llmsystem.github.io/llmsystemhomework/)）。课程以「从底层 CUDA 核函数与自动微分引擎出发，逐层向上构建大规模分布式训练与生产级推理服务栈」为主线，完整覆盖 **27 讲核心讲义**、**12 节工程习题课（Recitation）** 与 **7 次端到端系统实践作业**。

<div class="guide-hero-grid">
<div class="guide-card accent-blue">
<div class="guide-card-title">01 · GPU 核函数与框架底层</div>
<p>CUDA 线程层级、共享内存分块、合并访存、自动微分引擎 MiniTorch、Transformer 架构、分词与投机解码（L01–L07）。</p>
</div>
<div class="guide-card accent-green">
<div class="guide-card-title">02 · 硬件编译栈与分布式训练</div>
<p>LightSeq 算子融合、JAX/XLA/TPU 与 Pallas、DDP 集合通信、张量/流水线并行、MoE 路由与 ZeRO 显存分片（L08–L15）。</p>
</div>
<div class="guide-card accent-amber">
<div class="guide-card-title">03 · 量化压缩、微调与注意力核</div>
<p>PTQ/QAT、LLM.int8() 离群通道分解、GPTQ 二阶海森补偿、LoRA/QLoRA，以及 FlashAttention 1–4 硬件演进（L16–L19）。</p>
</div>
<div class="guide-card accent-red">
<div class="guide-card-title">04 · 大规模推理与异构服务栈</div>
<p>Continuous Batching、PagedAttention、SGLang 前缀树、TPU 推理、PD 分离、LMCache、Mooncake 与 Triton/LightLLM（L20–L30）。</p>
</div>
</div>

---

## 全栈架构全景：四大系统主线与学习路径

大语言模型系统的本质是在 **计算吞吐（FLOPS）**、**显存容量（HBM Capacity）**、**片上/片外带宽（SRAM / HBM Bandwidth）** 与 **多卡互联带宽（NVLink / ICI / RDMA）** 四重硬约束之间寻找帕累托最优。CMU 11-868 将这四个维度的工程技术拆解为自底向上的全栈体系：

```text
应用与推理服务层  ──► Triton / LightLLM / DistServe / Mooncake / LMCache / SGLang / vLLM (L20–L30)
                        ▲ 解决 TTFT/TPOT 双 SLO、KV 碎片、跨节点传输与异构部署
算法-系统协同层   ──► FlashAttention 1–4 / LoRA & QLoRA / GPTQ & LLM.int8() (L16–L19)
                        ▲ 解决 IO 瓶颈、微调显存墙与权重带宽墙
多卡/集群并行层   ──► DeepSpeed ZeRO / MoE All-to-All / GPipe & Megatron-LM / DDP (L12–L15)
                        ▲ 解决单卡容量不足与多机通信开销
硬件与编译器层    ──► LightSeq / JAX & XLA / TPU 脉动阵列 / Pallas & SplashAttn (L08, L10–L11)
                        ▲ 解决算子融合、编译图优化与非 GPU 加速器编程
底层算子与框架层  ──► CUDA Kernel / MiniTorch Autodiff / Transformer / BPE / Speculative (L01–L07)
                        ▲ 建立张量步长、反传计算图与 SIMT 执行模型的第一性直觉
```

<div class="intuition-box">
<div class="box-label">课程工程哲学 · Build to Understand</div>

CMU 11-868 不满足于调用高层框架黑盒：前半学期要求在扩展版 **MiniTorch** 中亲手编写 CUDA `map`/`zip`/`reduce`/分块 `matmul` 以及融合 Softmax 与 LayerNorm 核函数（HW1–HW4）；后半学期直接切入 PyTorch 分布式并行、RLHF 后训练与 Google Cloud TPU v5e 的 JAX 推理优化（HW5–HW7），打通学术论文与工业基础设施之间的断层。

</div>

### 按目标定制学习路径

| 读者背景与目标 | 优先精读讲义 | 配套核心作业 | 重点掌握指标 |
| :--- | :--- | :--- | :--- |
| **系统全栈精修**（完整跟课） | [L01](lec01-intro/) → [L30](lec30-app-stack-serving/) 顺序通读 | [HW1](hw1-cuda/)–[HW7](hw7-tpu-inference/) 全部完成 | 算术强度、MFU、Goodput、显存账本 |
| **GPU / TPU 底层算子开发** | [L02](lec02-gpu-programming/)、[L03](lec03-gpu-acceleration/)、[L08](lec08-transformer-acc/)、[L10](lec10-jax-xla-tpu/)、[L11](lec11-pallas-splash-attention/)、[L19](lec19-flashattention/) | [HW1](hw1-cuda/)、[HW4](hw4-transformer-cuda/)、[HW7](hw7-tpu-inference/) | 合并访存、Shared Memory Bank 冲突、HBM IO 复杂度 |
| **大规模分布式训练与微调** | [L04](lec04-dlframework/)、[L12](lec12-data-parallel/)、[L13](lec13-model-parallel/)、[L14](lec14-moe/)、[L15](lec15-zero/)、[L18](lec18-peft/) | [HW2](hw2-minitorch/)、[HW5](hw5-distributed/)、[HW6](hw6-rlhf/) | 集合通信量、流水线气泡率、ZeRO 显存切分 |
| **高吞吐推理引擎与部署** | [L07](lec07-decoding/)、[L16](lec16-quantization1/)、[L17](lec17-quantization2/)、[L20](lec20-pagedattention/)–[L30](lec30-app-stack-serving/) | [HW3](hw3-transformer/)、[HW7](hw7-tpu-inference/) | TTFT、TPOT、KV Cache 命中率、P:D 实例配比 |

---

## 第一性原理：大模型系统的算力与显存定量边界

在进入各讲细节之前，先掌握贯穿全课程的三组核心定量方程：**混合精度训练显存账本**、**硬件 Roofline 算术强度界限** 与 **推理 KV Cache 容量公式**。几乎所有现代 LLM 系统优化，都是对这三组方程中某一项的定向削减。

### 1. 混合精度训练的静态显存与 ZeRO 分片方程

设模型总参数量为 $\Phi$，采用工业界标准的 **FP16/BF16 + FP32 主权重混合精度 Adam** 训练时，每个参数需要维护的静态状态字节数逐项拆解如下：

1. **低精度参数副本（FP16/BF16）**：前向与反向计算使用，每个参数占 $2$ 字节，总计 $2\Phi\text{ bytes}$。
2. **低精度梯度（FP16/BF16）**：反向传播累加所得，每个参数占 $2$ 字节，总计 $2\Phi\text{ bytes}$。
3. **FP32 优化器状态（Adam）**：包含 FP32 主权重副本（$4\Phi$）、一阶动量 $m_t$（$4\Phi$）与二阶动量 $v_t$（$4\Phi$），共 $12\Phi\text{ bytes}$。

三项求和得到单副本静态显存基线：

$$M_{\text{static}} = 2\Phi + 2\Phi + 12\Phi = 16\Phi\text{ bytes}$$

在 $N_d$ 卡数据并行（Data Parallelism）集群中，标准 DDP 在每张卡上完整冗余存储上述 $16\Phi$ 字节；而 DeepSpeed **ZeRO（Zero Redundancy Optimizer）** 沿优化器状态 $O_s$、梯度 $G$、参数 $P$ 三级逐步消除冗余：

<div class="formula-card">
<div class="box-label">核心方程 · ZeRO Stage 0–3 单卡静态显存与集合通信量</div>

$$M_{\text{DDP}} = 16\Phi, \qquad M_{\text{ZeRO-1}} = 4\Phi + \frac{12\Phi}{N_d}, \qquad M_{\text{ZeRO-2}} = 2\Phi + \frac{14\Phi}{N_d}, \qquad M_{\text{ZeRO-3}} = \frac{16\Phi}{N_d}$$

- **通信量对比**：在 Ring 拓扑下，一次标准 AllReduce 等价于一次 ReduceScatter（通信量 $\Phi$）加一次 AllGather（通信量 $\Phi$），总计 $2\Phi$。ZeRO-1 与 ZeRO-2 仅将 AllReduce 拆解并重排生命周期，**总通信量仍维持在 $2\Phi$**；ZeRO-3 由于参数分片存放，前向需 AllGather 参数（$\Phi$）、反向需重新 AllGather 参数（$\Phi$）并 ReduceScatter 梯度（$\Phi$），总通信量升至 **$3\Phi$**（相对 DDP 增加 $1.5\times$）。

</div>

<div class="interactive-widget"><div data-widget="llmsys-zero-mem"></div></div>

**动手观察建议（操作上方模拟器）**：
- **拐点实验 1（7B 模型单卡瓶颈）**：保持 $\Phi = 7\text{B}$、$N_d = 8$，将 Stage 从 `0 (DDP)` 拨动到 `1 (ZeRO-1)`。观察单卡静态显存如何从 `112.0 GB`（直接爆掉 80GB H100）骤降至 `38.5 GB`（削减 **65.6%**），且每步集合通信量依然保持 `2.0Φ` 不变——这就是优化器状态占静态显存 $12/16 = 75\%$ 的直接推论。
- **拐点实验 2（70B 模型的并行边界）**：将 $\Phi$ 拉至 `70B`、$N_d = 8$，依次测试 Stage 1 / 2 / 3。即使开启 ZeRO-2，每张卡仍需 `262.5 GB`（仅权重一项就占 `140 GB`）；只有切到 ZeRO-3 才降至 `140.0 GB/卡`，仍超出单卡 80GB，此时必须扩大 $N_d \ge 16$ 或引入张量并行（TP，详见 [L13](lec13-model-parallel/) 与 [L15](lec15-zero/)）。

### 2. Roofline 算术强度与推理 KV Cache 容量公式

对于任何一次算子执行，定义 **算术强度（Arithmetic Intensity）** 为总浮点运算量与 HBM 读写字节数之比 $I = \frac{\text{FLOPs}}{\text{Bytes}}$。硬件的临界平衡点（Ridge Point）为：

$$I^* = \frac{P_{\text{peak}}}{\text{BW}_{\text{HBM}}}$$

- 当 $I < I^*$ 时，算子处于 **访存受限区（Memory-bound）**，计算单元大量空转（如单条请求的 Decode 阶段、未融合的 Softmax/LayerNorm）。
- 当 $I > I^*$ 时，算子处于 **计算受限区（Compute-bound）**，接近芯片峰值算力（如大批量 GEMM、长序列 Prefill 阶段）。

而在自回归推理中，决定最大并发批大小（从而决定 Decode 能否推高算术强度）的核心约束是 **KV Cache 显存占用**。对于层数为 $L$、每层 KV 头数为 $n_{\text{kv}}$、单头维度为 $d_h$、数据类型占 $b$ 字节（FP16/BF16 时 $b=2$）的模型，每个 Token 的 KV Cache 占用为：

$$M_{\text{KV/tok}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot b$$

<details class="problem-details">
<summary>展开推导：为什么 H100 上 Prefill 是计算受限而 Batch=1 Decode 严重访存受限？</summary>
<div class="details-body">

以 NVIDIA H100 SXM（BF16 Tensor Core 峰值 $P_{\text{peak}} \approx 989\text{ TFLOPS}$，HBM3 带宽 $\text{BW}_{\text{HBM}} \approx 3.35\text{ TB/s}$）为例：

1. **硬件临界算术强度**：
   $$I^*_{\text{H100}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ B/s}} \approx 295\text{ FLOP/byte}$$
2. **线性层 $Y = XW$ 的算术强度推导**：设输入激活 $X \in \mathbb{R}^{B \times d_{\text{in}}}$、权重 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$（BF16 占 $2$ 字节/元素），则浮点计算量为 $2 B d_{\text{in}} d_{\text{out}}$，读写字节数为 $2(B d_{\text{in}} + d_{\text{in}} d_{\text{out}} + B d_{\text{out}})$。于是：
   $$I_{\text{GEMM}} = \frac{2 B d_{\text{in}} d_{\text{out}}}{2(B d_{\text{in}} + d_{\text{in}} d_{\text{out}} + B d_{\text{out}})} = \frac{1}{\frac{1}{d_{\text{out}}} + \frac{1}{B} + \frac{1}{d_{\text{in}}}}$$
3. **两个极端工作区**：
   - **Decode ($B = 1$)**：由于 $d_{\text{in}}, d_{\text{out}} \gg 1$，分母被 $\frac{1}{B} = 1$ 主导，故 $I_{\text{decode}} \approx 1\text{ FLOP/byte} \ll 295$，硬件算力利用率不足 $0.4\%$。这就是为何必须引入 **Continuous Batching**（[L20](lec20-pagedattention/)）、**权重量化**（[L16](lec16-quantization1/)–[L17](lec17-quantization2/)）与 **投机解码**（[L07](lec07-decoding/)）来抬高有效 $B$ 或减少字节搬运。
   - **Prefill ($B = \text{batch} \times S_{\text{prompt}} \gg 295$)**：此时 $\frac{1}{B}$ 趋近于 $0$，若 $d_{\text{in}} = d_{\text{out}} = 4096$，则 $I_{\text{prefill}} \approx \frac{4096}{2} = 2048\text{ FLOP/byte} \gg 295$，完全进入计算受限区。这正是 **Prefill-Decode 分离架构**（[L24](lec24-disaggregated-pd/)、[L29](lec29-distserve-hao-zhang/)）的物理根源。

</div>
</details>

---

## 课程核心模块与 27 讲精学导航

全课程 27 讲交互精学指南按技术栈划分为四大核心模块，点击任意讲次标题即可进入对应精学页面。

### 模块一：基础架构、GPU 编程与框架（L01–L07）

本模块建立硬件执行模型、自动微分框架与 LLM 前向/解码机制的底层认知，直接支撑 HW1–HW3 的工程实现。

| 讲次 | 精学指南入口 | 核心技术主题 | 官方推荐阅读 |
| :--- | :--- | :--- | :--- |
| **L01** | [Lecture 01：大语言模型系统导论](lec01-intro/) | LLM 规模演进、算力/显存瓶颈、训练与推理全栈全景 | — |
| **L02** | [Lecture 02：GPU 编程基础](lec02-gpu-programming/) | CUDA Grid/Block/Thread 层级、SIMT 执行、全局内存访问与基础核函数 | *PMPP 4th Ed* Ch. 2, 3, 4 |
| **L03** | [Lecture 03：GPU 性能加速](lec03-gpu-acceleration/) | Shared Memory 分块（Tiling）、树形归约、Warp 同步、合并访存与计算访存比 | *PMPP 4th Ed* Ch. 5, 6 |
| **L04** | [Lecture 04：深度学习框架与自动微分](lec04-dlframework/) | 静态/动态计算图、前向与反向 AD、Tensor 步长（Stride）与 MiniTorch 设计 | TensorFlow (OSDI'16), Auto Diff Survey, Differentiable Programming |
| **L05** | [Lecture 05：大语言模型架构与预训练](lec05-llm-architecture/) | Transformer 演进、位置编码、GQA/MLA 注意力压缩、归一化与预训练目标 | *Attention Is All You Need*, DeepSeek-V2, GPT-3, *Annotated Transformer* |
| **L06** | [Lecture 06：分词与嵌入系统](lec06-tokenization/) | BPE、SentencePiece、Unigram、VOLT 最优传输词表与大词表嵌入开销 | BPE, SentencePiece, VOLT |
| **L07** | [Lecture 07：自回归生成与投机解码](lec07-decoding/) | 贪心/Top-k/Top-p 采样、Beam Search、KV Cache 与投机解码无损拒绝采样 | *Speculative Decoding* (Leviathan et al.) |

### 模块二：硬件加速、JAX/TPU 与分布式训练（L08、L10–L15）

本模块从单卡 Transformer 融合核函数出发，横向拓展至 Google TPU/JAX 编译栈，再纵向切入多卡多机 3D 并行、MoE 专家路由与 ZeRO 显存优化。

| 讲次 | 精学指南入口 | 核心技术主题 | 官方推荐阅读与特邀讲者 |
| :--- | :--- | :--- | :--- |
| **L08** | [Lecture 08：GPU 上的 Transformer 加速（LightSeq / LightSeq2）](lec08-transformer-acc/) | 涵盖课表 Part 1 & Part 2：粗粒度算子融合、动态显存复用、FP16 混合精度训练/推理核函数 | LightSeq, LightSeq2 |
| **L10** | [Lecture 10：JAX、XLA 编译栈与 TPU 架构](lec10-jax-xla-tpu/) | 函数式变换 `jit`/`vmap`/`pmap`、XLA HLO 图融合、MXU 脉动阵列与 SPMD 自动分片 | 特邀讲者：Srinath Mandalapu (Google) |
| **L11** | [Lecture 11：Pallas 内核编程与 Splash Attention](lec11-pallas-splash-attention/) | TPU VMEM 分块、DMA 异步双缓冲流水线、Mosaic 编译器与块稀疏注意力内核 | 特邀讲者：Srinath Mandalapu (Google) |
| **L12** | [Lecture 12：分布式数据并行训练（DDP）](lec12-data-parallel/) | AllReduce/ReduceScatter/AllGather 原语、Ring/Tree 算法、梯度分桶与通信计算重叠 | PyTorch DDP (VLDB'20) |
| **L13** | [Lecture 13：模型并行训练（GPipe & Megatron-LM）](lec13-model-parallel/) | 列/行切分张量并行通信分析、微批次流水线气泡公式与 1F1B 调度 | GPipe, Megatron-LM |
| **L14** | [Lecture 14：混合专家模型系统（Systems for MoE）](lec14-moe/) | 门控路由、负载均衡与容量因子、All-to-All 通信优化、细粒度/共享专家设计 | GShard, Switch Transformer, DeepSpeed-MoE, DeepSeek-MoE |
| **L15** | [Lecture 15：分布式训练显存优化（DeepSpeed ZeRO）](lec15-zero/) | $16\Phi$ 显存账本、ZeRO Stage 1/2/3 分片、ZeRO-Offload、激活重计算与通信开销 | ZeRO (DeepSpeed) |

### 模块三：量化压缩、高效微调与注意力内核（L16–L19）

本模块聚焦算法-硬件协同设计：通过低比特数值表示、低秩参数适配与 IO 感知分块注意力，在不牺牲或极少牺牲精度的前提下突破带宽与显存墙。

| 讲次 | 精学指南入口 | 核心技术主题 | 官方推荐阅读 |
| :--- | :--- | :--- | :--- |
| **L16** | [Lecture 16：模型量化基础（Model Quantization I）](lec16-quantization1/) | 仿射/对称量化、PTQ vs QAT、AdaQuant 与 LLM.int8() 离群特征通道混合精度分解 | NN Quantization Survey, AdaQuant, LLM.int8() |
| **L17** | [Lecture 17：模型量化进阶（GPTQ）](lec17-quantization2/) | 二阶海森矩阵误差补偿、OBQ 到 GPTQ 逐块 Cholesky 量化与 W4A16 推理加速 | GPTQ |
| **L18** | [Lecture 18：大模型高效微调（LoRA / QLoRA / PEFT）](lec18-peft/) | 低秩增量注入与零推理延迟合并、NF4 数据类型、双重量化、Paged Optimizers 与多租户服务 | CIAT, LoRA, QLoRA |
| **L19** | [Lecture 19：现代硬件注意力优化（FlashAttention 1–4）](lec19-flashattention/) | SRAM 分块与 Online Softmax、$O(N)$ 显存反向重计算、Hopper WGMMA/TMA 与 Blackwell 演进 | FlashAttention 1, 2, 3, 4 (arXiv:2603.05451) |

### 模块四：大规模推理、KV Cache 与异构服务（L20–L24、L26、L28–L30）

本模块覆盖现代生产级 LLM Serving 的全部关键组件：迭代级调度、虚拟分页显存、跨请求前缀复用、TPU 集群推理、Prefill/Decode 解耦、多级 KV 缓存压缩与异构硬件卸载。

| 讲次 | 精学指南入口 | 核心技术主题 | 官方推荐阅读与特邀讲者 |
| :--- | :--- | :--- | :--- |
| **L20** | [Lecture 20：LLM 推理服务与 PagedAttention（vLLM / ORCA）](lec20-pagedattention/) | 迭代级 Continuous Batching、虚拟分页 KV Cache 块表、Copy-on-Write 与抢占调度 | vLLM, ORCA (OSDI'22) |
| **L21** | [Lecture 21：SGLang 结构化生成与高效推理](lec21-sglang-serving/) | RadixAttention 基数树自动前缀缓存、压缩有限状态机（FSM）结构化解码与前端运行时协同 | SGLang |
| **L22** | [Lecture 22：TPU 上的 LLM 推理优化（上）](lec22-tpu-inference1/) | Prefill/Decode Roofline 建模、TPU HBM 带宽约束、ICI 拓扑与张量分片延迟分析 | 特邀讲者：Srinath Mandalapu (Google) |
| **L23** | [Lecture 23：TPU 上的 LLM 推理优化（下）](lec23-tpu-inference2/) | 大规模 TPU 集群批处理调度、量化推理与生产级延迟/吞吐调优实践 | 特邀讲者：Srinath Mandalapu (Google) |
| **L24** | [Lecture 24：Prefill-Decode 分离推理架构](lec24-disaggregated-pd/) | Prefill 与 Decode 混部干扰分析、异构并行配比优化与跨节点 KV Cache 传输流水线 | DistServe |
| **L26** | [Lecture 26：面向 LLM 服务的高效 KV 缓存（LMCache）](lec26-lmcache/) | CacheGen 感知压缩与流式传输、CacheBlend 非前缀片段重组与多级 KV 缓存池 | CacheGen, CacheBlend（特邀：Junchen Jiang） |
| **L28** | [Lecture 28：异构硬件上的 LLM 服务（Mooncake & KTransformers）](lec28-mooncake-ktransformers/) | 以 KV Cache 为中心的分离式集群调度、CPU/GPU 异构 MoE 专家卸载与极致性价比部署 | Mooncake, KTransformers |
| **L29** | [Lecture 29：DistServe：Goodput 驱动的 PD 分离系统（特邀）](lec29-distserve-hao-zhang/) | TTFT/TPOT 双 SLO Goodput 建模、P/D 阶段并行策略解耦与跨机器放置算法 | DistServe（特邀：Hao Zhang） |
| **L30** | [Lecture 30：LLM 应用栈与生产级模型服务（Triton / LightLLM）](lec30-app-stack-serving/) | TokenAttention 细粒度显存管理、异步流式服务栈、动态批处理网关与端到端工程 | NVIDIA Triton, LightLLM |

### 拓展阅读与无独立幻灯片专题（Syllabus 完整收录）

官方课程大纲在 Week 15 及拓展模块中还列出了 **6 个重要专题与必读论文**（官网未单独发布 PDF 幻灯片，在此集中收录以便查漏补缺）：

| 所属位置 | 专题名称 | 官方指定文献 | 关联本课程模块 |
| :--- | :--- | :--- | :--- |
| **Week 15 (11/30)** | **Efficient Reinforcement Learning System for LLMs**（高效大模型强化学习对齐系统） | [ReaLHF (arXiv:2406.14088) ↗](https://arxiv.org/abs/2406.14088) | 对应 [HW6：RLHF 对齐系统](hw6-rlhf/)，涉及 Actor/Critic/Ref/RM 多角色异构并行切换 |
| **拓展专题** | **Triton for Kernel Optimization**（编译器与核函数优化） | [JAX / Compiling ML Programs (MLSys'18) ↗](https://mlsys.org/Conferences/doc/2018/146.pdf) | 与 [L10](lec10-jax-xla-tpu/)、[L11](lec11-pallas-splash-attention/) 互补 |
| **拓展专题** | **Retrieval-Augmented Language Models**（检索增强语言模型） | [RAG (arXiv:2005.11401) ↗](https://arxiv.org/abs/2005.11401) | 与 [L26 LMCache](lec26-lmcache/) 的 RAG 上下文复用直接相关 |
| **拓展专题** | **Nearest Vector Search for Embeddings**（稠密向量近邻检索） | [HNSW (arXiv:1603.09320) ↗](https://arxiv.org/abs/1603.09320) | 支撑 RAG 召回层的分层可导航小世界图索引 |
| **拓展专题** | **Multimodal LLMs**（多模态大语言模型） | [Flamingo (arXiv:2204.14198) ↗](https://arxiv.org/abs/2204.14198) | 视觉-语言跨模态交叉注意力与前缀注入系统 |
| **拓展专题** | **Efficient Streaming Language Models with Attention Sinks**（注意力汇聚与无限流式生成） | [Attention Sink / StreamingLLM (arXiv:2309.17453) ↗](https://arxiv.org/abs/2309.17453) | 保留初始 Sink Token 的滑动窗口 KV Cache 机制 |

---

## 完整学期进度表（Fall 2026 Syllabus）

下表完整保留官方 15 周教学日历，包括所有正课、Recitation 习题课、假期安排、文献链接以及作业与课程项目（Project）截止节点。

| 周次 | 日期 | 课程主题 / 习题课 | 核心文献与资源 | 作业与项目节点 |
| :--- | :--- | :--- | :--- | :--- |
| **Week 1** | 8/24 | [L01 · Introduction to LLM](lec01-intro/) | — | — |
| | 8/26 | [L02 · GPU Programming Basics 1](lec02-gpu-programming/) | *PMPP 4th Ed* Ch. 2, 3, 4 | — |
| | 8/28 | Recitation 1：PSC 集群指南、CUDA 演示与 HW1 | 官方 Recitation Slides | — |
| **Week 2** | 8/31 | [L03 · GPU Acceleration](lec03-gpu-acceleration/) | *PMPP 4th Ed* Ch. 5, 6 | — |
| | 9/2 | [L04 · Deep Learning Frameworks and Auto Differentiation](lec04-dlframework/) | TensorFlow, Auto Diff Survey, Differentiable Programming | **[HW1 Due](hw1-cuda/)** |
| | 9/4 | Recitation 2：HW2、MiniTorch 与进阶 GPU | — | — |
| **Week 3** | 9/7 | 停课（No class / Labor Day） | — | — |
| | 9/9 | [L05 · LLM Architecture and Pre-training](lec05-llm-architecture/) | Attention Is All You Need, DeepSeek-V2, GPT-3 | **[HW2 Due](hw2-minitorch/)** |
| | 9/11 | Recitation 3：Annotated Transformers 源码精读 | Harvard NLP Annotated Transformer | — |
| **Week 4** | 9/14 | [L06 · Tokenization and Embedding](lec06-tokenization/) | BPE, SentencePiece, VOLT | — |
| | 9/16 | [L07 · Generation and Speculative Decoding](lec07-decoding/) | Speculative Decoding | **Project Team Due** |
| | 9/18 | Recitation 4：Tokens and Decoding | 官方 Recitation Slides | — |
| **Week 5** | 9/21 | [L08 · Accelerating Transformer on GPU Part 1](lec08-transformer-acc/) | LightSeq | — |
| | 9/23 | [L08 · Accelerating Transformer on GPU Part 2](lec08-transformer-acc/) | LightSeq2 | **[HW3 Due](hw3-transformer/)** |
| | 9/25 | Recitation 5：LightSeq 演示 | — | — |
| **Week 6** | 9/28 | [L10 · TPU and JAX](lec10-jax-xla-tpu/)（Srinath Mandalapu, Google） | — | — |
| | 9/30 | [L11 · Pallas and Splash Attention](lec11-pallas-splash-attention/)（Srinath Mandalapu, Google） | — | **Project Proposal Due** |
| | 10/2 | Recitation 6：JAX and TPU 实操 | — | — |
| **Week 7** | 10/5 | [L12 · Distributed Data Parallel Training](lec12-data-parallel/) | PyTorch DDP | — |
| | 10/7 | [L13 · Model Parallel Training](lec13-model-parallel/) | GPipe, Megatron-LM | **[HW4 Due](hw4-transformer-cuda/)** |
| | 10/9 | Recitation 7：Distributed Training | — | — |
| **Week 8** | 10/12 | 休假周（原课表标注 Spring Break / 期中休假） | — | — |
| **Week 9** | 10/19 | [L14 · Systems for Mixture-of-Expert Models](lec14-moe/) | GShard, Switch Transformer, DeepSpeed-MoE, DeepSeek-MoE | — |
| | 10/21 | [L15 · Memory Optimization in Distributed Training](lec15-zero/) | ZeRO (DeepSpeed) | — |
| | 10/23 | Recitation 8：MoE 系统实践 | — | — |
| **Week 10** | 10/26 | [L16 · Model Quantization](lec16-quantization1/) | NN Quantization, AdaQuant, LLM.int8() | **[HW5 Due](hw5-distributed/)** |
| | 10/28 | [L17 · Model Quantization II](lec17-quantization2/) | GPTQ | — |
| | 10/30 | Recitation 9：Quantization | — | — |
| **Week 11** | 11/2 | [L18 · Efficient Fine-tuning for Large Models](lec18-peft/) | CIAT, LoRA, QLoRA | — |
| | 11/4 | [L19 · Optimizing Attention for Modern Hardware](lec19-flashattention/) | FlashAttention 1, 2, 3, 4 | **Mid-term Report Due** |
| | 11/6 | Recitation 10：LoRA and FlashAttention | — | — |
| **Week 12** | 11/9 | [L20 · LLM Serving and PagedAttention](lec20-pagedattention/) | vLLM, ORCA | — |
| | 11/11 | [L21 · LLM Serving with SGL](lec21-sglang-serving/) | SGLang | — |
| | 11/13 | Recitation 11：SGLang and vLLM | — | **[HW6 Due](hw6-rlhf/)** |
| **Week 13** | 11/16 | [L22 · LLM Inference on TPU](lec22-tpu-inference1/)（Srinath Mandalapu, Google） | — | — |
| | 11/18 | [L23 · LLM Inference on TPU 2](lec23-tpu-inference2/)（Srinath Mandalapu, Google） | — | — |
| | 11/20 | Recitation 12：工业界分布式训练经验分享（Srinath Mandalapu） | Distributed Training | — |
| **Week 14** | 11/23 | [L24 · Serving with Disaggregated Prefill-Decoding](lec24-disaggregated-pd/) | DistServe | — |
| | 11/25 | 感恩节停课（Thanksgiving, no class） | — | — |
| **Week 15** | 11/30 | Efficient Reinforcement Learning System for LLMs | ReaLHF（配套 [HW6](hw6-rlhf/)） | — |
| | 12/2 | [L26 · Better KV Cache for LLM Serving](lec26-lmcache/)（Junchen Jiang） | CacheGen, CacheBlend | — |
| | 12/4 | Final Project Presentation（期末项目展示） | — | — |
| | 12/6 | — | — | **Final Report Due** |
| **专题加讲** | — | [L28 · 异构硬件 LLM 服务](lec28-mooncake-ktransformers/) / [L29 · DistServe（Hao Zhang）](lec29-distserve-hao-zhang/) / [L30 · 应用栈与模型服务](lec30-app-stack-serving/) | Mooncake, KTransformers, DistServe, Triton, LightLLM | **[HW7 · TPU 推理](hw7-tpu-inference/)** |

---

## MiniTorch 代码架构与 7 次核心实践作业

课程前半程的工程载体是教学型深度学习框架 **MiniTorch**——最初由 Sasha Rush 教授为教学设计，CMU 11-868 在此基础上扩展了 **真实 CUDA C++ 核函数后端** 与多项 GPU 加速特性，使学生能够在千行级代码库内完整实现张量运算、反向传播与 Transformer 融合算子。

### MiniTorch 核心目录结构

```text
minitorch/                  # MiniTorch 核心框架源码
    autodiff.py             # 自动微分引擎（拓扑排序与链式法则反传）
    cuda_kernel_ops.py      # 将 Python Tensor 后端桥接至编译后的 CUDA Kernel
    tensor.py               # 定义高层 Tensor 类及其算子重载
    tensor_data.py          # 定义底层 TensorData 类（形状、步长、广播与索引映射）
    tensor_functions.py     # 定义各类可微 Function 的 forward / backward 方法
    tensor_ops.py           # 定义 TensorBackend 抽象算子调度接口
src/
    combine.cu              # CUDA C++ 并行核函数源码（map / zip / reduce / matmul 等）
project/
    run_sentiment.py        # 句子情感分类任务的网络定义与端到端训练脚本
```

### 7 次系统实践作业总览

| 作业 | 精学指南入口 | 核心工程交付物 | 对应前置讲义 | 课表截止节点 |
| :--- | :--- | :--- | :--- | :--- |
| **HW1** | [Assignment 1：CUDA 并行核函数编程](hw1-cuda/) | 在 `src/combine.cu` 中实现 GPU 版 `map`、`zip`、`reduce` 与基于 Shared Memory 分块的矩阵乘核函数 | [L02](lec02-gpu-programming/)、[L03](lec03-gpu-acceleration/) | Week 2 (9/2) |
| **HW2** | [Assignment 2：MiniTorch 张量与自动微分框架](hw2-minitorch/) | 完善 `autodiff.py`、`tensor_functions.py` 与神经网络基础层，完成情感分类模型训练 | [L04](lec04-dlframework/) | Week 3 (9/9) |
| **HW3** | [Assignment 3：基于 MiniTorch 构建 Transformer 与解码](hw3-transformer/) | 从零搭建多头自注意力、LayerNorm、FFN、GPT Decoder 与语言模型训练/文本解码流程 | [L05](lec05-llm-architecture/)–[L07](lec07-decoding/) | Week 5 (9/23) |
| **HW4** | [Assignment 4：Transformer 高性能 CUDA 融合算子](hw4-transformer-cuda/) | 手写前向/反向融合 Softmax 与 LayerNorm CUDA Kernel，显著降低 HBM 访存往返 | [L03](lec03-gpu-acceleration/)、[L08](lec08-transformer-acc/) | Week 7 (10/7) |
| **HW5** | [Assignment 5：分布式数据/流水线并行与高效微调](hw5-distributed/) | 实现多卡 DDP、Pipeline Parallelism 调度与大模型参数高效微调实战 | [L12](lec12-data-parallel/)、[L13](lec13-model-parallel/)、[L15](lec15-zero/)、[L18](lec18-peft/) | Week 10 (10/26) |
| **HW6** | [Assignment 6：RLHF 强化学习对齐系统实践](hw6-rlhf/) | 实现奖励模型、策略梯度优化、KL 散度约束与多角色后训练对齐流水线 | Week 15 ReaLHF、[L12](lec12-data-parallel/)–[L15](lec15-zero/) | Week 12 (11/13) |
| **HW7** | [Assignment 7：基于 JAX 的 TPU v5e LLM 推理优化](hw7-tpu-inference/) | 基于 JAX/XLA 编译优化、KV Cache 管理与 Cloud TPU v5e 端到端低延迟推理加速 | [L10](lec10-jax-xla-tpu/)、[L11](lec11-pallas-splash-attention/)、[L22](lec22-tpu-inference1/)、[L23](lec23-tpu-inference2/) | 期末专题实践 |

---

## 工程自测与全栈知识串联

在开启逐讲精读前，可先通过以下三道跨模块系统设计题检验对 LLM 基础设施全局因果链的理解。

<details class="problem-details">
<summary>自测题 1：为什么 FlashAttention 与 GPU 分块矩阵乘（L03 / HW1）本质上是同一类硬件优化？</summary>
<div class="details-body">

两者均针对 **HBM 带宽远低于片上 SRAM 带宽**（H100 上 HBM3 为 $3.35\text{ TB/s}$，而 SM 内 SRAM 聚合带宽高达数十 TB/s）的硬件不对称性，采用 **Tiling（分块驻留片上）** 消除中间结果的片外写回：

- **分块矩阵乘（[L03](lec03-gpu-acceleration/) / [HW1](hw1-cuda/)）**：将 $A, B$ 按 $B_r \times B_c$ 分块载入 Shared Memory，每个载入的元素被复用 $B_k$ 次，将全局内存访存量缩减 $B_k$ 倍。
- **FlashAttention（[L19](lec19-flashattention/)）**：标准注意力必须将 $N \times N$ 的注意力分数矩阵 $S = QK^\top$ 与 $P = \text{softmax}(S)$ 写回 HBM 再读出，带来 $\Theta(N^2)$ 的 HBM IO 与显存开销；FlashAttention 借助 **Online Softmax** 递推维护行最大值 $m_i$ 与归一化分母 $\ell_i$，使 $QK^\top \to \text{softmax} \to PV$ 全部在 SRAM 中单遍融合完成，将 HBM 访问量降至 $\Theta\!\left(\frac{N^2 d^2}{M}\right)$（$M$ 为 SRAM 容量），同时显存降至 $O(N)$。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：既然 ZeRO-3 已经能把静态显存按 $1/N_d$ 线性切分，为何超大规模训练仍必须叠加张量并行（TP）与流水线并行（PP）？</summary>
<div class="details-body">

1. **激活显存与微批次下限**：ZeRO-3 仅切分模型状态（参数、梯度、优化器），不切分单卡前向产生的层内激活值（Activation）；在超长上下文或超大隐藏维度下，单层激活仍可能撑爆单卡显存，而 **张量并行（TP，[L13](lec13-model-parallel/)）** 与序列并行（SP）可以直接切分每层的激活张量。
2. **跨节点通信拓扑约束**：ZeRO-3 在每个微步都需要全量参数 AllGather，若跨低带宽以太网/IB 扩展到数百节点，通信延迟会暴露在关键路径上；工业界因此采用 **3D 并行**：节点内高带宽 NVLink 域走 TP，跨节点按层切分走点对点低通信量的 PP，最外层集群维度走 ZeRO/DP（[L12](lec12-data-parallel/)–[L15](lec15-zero/)）。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：现代推理系统如何协同解决「KV Cache 显存墙」与「TTFT/TPOT 相互干扰」两大核心痛点？</summary>
<div class="details-body">

四层系统技术形成完整闭环：
1. **模型结构减容（[L05](lec05-llm-architecture/)）**：用 GQA 或 DeepSeek-V2 的 MLA 直接把 $M_{\text{KV/tok}}$ 压缩数倍至数十倍。
2. **显存虚拟化与前缀复用（[L20](lec20-pagedattention/)、[L21](lec21-sglang-serving/)）**：PagedAttention 用固定大小物理块消除连续预分配导致的 60%–80% 显存碎片；SGLang RadixAttention 用基数树跨请求共享系统提示词与多轮对话前缀。
3. **跨节点/多级缓存扩展（[L26](lec26-lmcache/)、[L28](lec28-mooncake-ktransformers/)）**：LMCache 与 Mooncake 将热/温 KV Cache 卸载至主机 DRAM、NVMe SSD 及分布式内存池，突破单卡 HBM 容量上限。
4. **计算阶段物理隔离（[L24](lec24-disaggregated-pd/)、[L29](lec29-distserve-hao-zhang/)）**：由于 Prefill 为计算受限而 Decode 为访存受限，混部会导致长 Prefill 阻塞正在进行的 Decode 产生 TPOT 尖峰；DistServe 与 PD 分离架构将两类实例物理拆解、独立配置并行策略与集群配比，从而最大化满足双 SLO 的 **Goodput**。

</div>
</details>

<div class="takeaway">

**开始精学**：建议从 [Lecture 01：大语言模型系统导论](lec01-intro/) 建立全局坐标，随后配合 [Lecture 02：GPU 编程基础](lec02-gpu-programming/) 与 [Assignment 1：CUDA 并行核函数编程](hw1-cuda/) 动手写出第一个高吞吐 CUDA 核函数；若需查阅原版讲义逐页精译，可随时点击页面右上角的「**讲义精译版**」按钮无缝切换。

</div>
