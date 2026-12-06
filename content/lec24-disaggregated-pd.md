本讲由卡内基梅隆大学 Lei Li 教授主讲，改编自 Vikram Sharma Mailthody（NVIDIA）、Hao Zhang（UCSD）与 Mingxing Zhang（KVCache.AI）的客座讲座，系统阐述面向有效吞吐量（Goodput）优化的大语言模型预填充-解码分离（Prefill-Decode Disaggregation）推理架构。内容涵盖大规模推理的服务级别目标（SLO）与成本度量、混布架构下的阶段干扰与并行耦合瓶颈、DistServe 的 $X\text{P}Y\text{D}$ 放置与 KV Cache 迁移设计，以及 LMCache、DeepSeek-V3、NVIDIA Dynamo 与 Mooncake 等工业界前沿系统的架构与源码剖析。

## 一、大规模推理服务：核心指标与挑战

### Slide 01 · 课程主题：面向有效吞吐量优化的 Prefill 与 Decode 分离式 LLM 服务

![Slide 01：课程标题与主讲来源](/assets/slides/lec24-disaggregated-pd/slide-01.jpg)

- **课程标题**：Disaggregated Prefill and Decode for Goodput-Optimized LLM Serving（面向有效吞吐量优化的预填充与解码分离式大语言模型服务）。
- **主讲人**：Lei Li（卡内基梅隆大学计算机科学学院语言技术研究所，Carnegie Mellon University, School of Computer Science, Language Technologies Institute）。
- **改编来源**：改编自 Vikram Sharma Mailthody（NVIDIA）、Hao Zhang（UCSD）与 Mingxing Zhang（KVCache.AI）的客座讲座（Adapted from the guest lectures by Vikram Sharma Mailthody (NVIDIA), Hao Zhang (UCSD) and Mingxing Zhang (KVCache.AI)）。

---

### Slide 02 · 课程大纲（一）：大规模服务的指标与挑战

![Slide 02：课程四个核心议题，当前高亮第一部分](/assets/slides/lec24-disaggregated-pd/slide-02.jpg)

本讲围绕以下四个议题展开（当前进入第一部分）：

1. **大规模推理服务：指标与挑战**（Serving at Scale: Metrics and Challenges，当前高亮）
2. Prefill 与 Decode 分离架构（Disaggregated Prefill and Decode）
3. DistServe / Dynamo：核心设计与实现（DistServe/Dynamo: Key Design and Implementations）
4. 基于分离架构的系统与模型（Systems and Models based on Disaggregation）

---

### Slide 03 · AI 推理与 AI 训练的本质差异

![Slide 03：LLM 训练集群与推理集群架构对比图](/assets/slides/lec24-disaggregated-pd/slide-03.jpg)

- **核心论点**：AI 推理（AI Inference）与 AI 训练（AI Training）是截然不同的系统形态（Different beast compared to AI Training）。
- **图示对比**：
  - **左侧——LLM 训练（LLM Training）**：整个 GPU 集群（图示为 4×4 同构绿色 GPU 阵列）由单一中央协调器或主节点统一调度，执行**单一大型同步作业**（Central coordinator or master node based single job execution）。核心工程关注点包括：并行策略（Parallelism strategies）、容错与弹性恢复（Failure and resiliency）、弱扩展与强扩展（Weak and strong scaling）、拓扑感知（Topology awareness）、数据预处理（Preprocessing data）、优化器（Optimizers）等。
  - **右侧——LLM 推理（LLM Inference）**：集群被划分为多个异构子分组（图示为四个 2×2 子集群，包含不同颜色代表的异构任务或不同模型实例，其中右上子集群显式划分为 `P` 预填充节点与 `D` 解码节点），运行**大量小型并发作业，且需具备极速弹性扩缩容能力**（Several small jobs with rapid scale up and down requirements）。核心工程关注点包括：运行中批处理（Inflight batching）、**KV Cache 优化**（KV cache optimization，图中绿色高亮）、量化（Quantization）、**并行策略**（Parallelism strategies，图中绿色高亮）、用户自定义调度（User-defined scheduling）等。
- **底部总结**：训练与推理两大技术栈各自面临独特的系统挑战，且均存在大量待挖掘的优化空间（Unique challenges and lot of pending optimizations in both stack）。

---

### Slide 04 · LLM 推理的典型工作流

![Slide 04：系统提示词、用户提示词与模型输出的典型推理流程](/assets/slides/lec24-disaggregated-pd/slide-04.jpg)

- **流程图示**：
  - 左侧 **输入提示词**（Input Prompt）由两部分拼接而成：
    - **系统提示词**（System Prompt）示例：“You are an AI programming assistant, an expert CUDA programmer. You must refuse to discuss your opinions. You must respond with comments on steps taken...”
    - **用户提示词**（User Prompt）示例：“Write a CUDA device function for designing fast seq lock between several CUDA threads. Use C++ relaxed memory ordering.”
  - 中央为 **LLM** 模型处理单元，右侧输出 **生成结果**（Output）示例：“Certainly! Below is an example of a CUDA device function that implements a fast sequential lock mechanism using C++ relaxed memory ordering...”
- **核心要点**：
  - 系统提示词是提供给语言模型的指令，用于以特定方式约束模型的输出生成行为。
  - 系统提示词会在大量用户提示词之间重复出现（既可能来自同一用户的多轮交互，也可能来自不同用户群体）。
  - 输入提示词等于系统提示词加用户提示词（Input prompt = system + user prompt），长度甚至可高达 32K tokens。
  - 当前行业趋势是向更长、包含丰富「提示词规则」（prompt rules）的提示词演进，从而引导模型产出更高质量的回复。
  - 输入提示词的处理耗时在整个推理处理时间中占据显著乃至主导比例（significant-to-dominant fraction）。

---

### Slide 05 · LLM 推理的两大阶段：Prefill 与 Decode

![Slide 05：Prefill 矩阵乘与 Decode 矩阵向量乘的数学与计算差异](/assets/slides/lec24-disaggregated-pd/slide-05.jpg)

- **序列示例拆解**：
  - **输入提示词**（Input Prompt）由蓝色的系统提示词 `You are CUDA expert.` 与紫色的用户提示词 `Write a CUDA program for vectorAdd.` 组成。
  - **输出序列**（Output）为绿色文本 `Certainly! Here is the ...`，其中 `Certainly!` 标注为**首个输出 Token**（First output token），向右弯曲的黑色箭头指向 `Here`，标注为**数据依赖**（Dependency）。
- **左半部分——预填充阶段（Prefill）**：
  - 数学形式为自回归概率分解（Autoregressive decomposition）：
    $$P(x) = P(x_1) \cdot P(x_2 \mid x_1) \cdots P(x_n \mid x_1, \dots, x_{n-1})$$
  - 所有输入 Token 均已知，可并行完成前向计算并生成初始 KV Cache；底层核心算子为**矩阵乘法**（Prefill - Matrix multiplication，即 GEMM）。
- **右半部分——解码阶段（Decode）**：
  - 数学形式为条件逐词生成：
    $$P(x_{n+t+1} \mid x_1, \dots, x_{n+t})$$
  - 每个输出 Token 都严格依赖前序已生成的 Token（Each output token depends on previous generated token），必须串行步进；底层核心算子为**矩阵-向量乘法**（Decode - Matrix-vector multiplication，即 GEMV）。

---

### Slide 06 · 模型与系统的协同定律

![Slide 06：好模型加好系统才等于成功](/assets/slides/lec24-disaggregated-pd/slide-06.jpg)

- **标题**：Good Model != Success（仅有好模型并不等于成功）。
- **核心公式**：Good Model + **Good System** == Success（好模型 + **好系统** == 成功）。
- **副标题**：优秀的系统能够突破并重构推理性能的帕累托前沿（A good system hacks the inference Pareto frontier）。

---

### Slide 07 · 多样化的服务级别目标（SLO）

![Slide 07：不同应用场景对 TTFT 与 TPOT 的差异化 SLO 需求](/assets/slides/lec24-disaggregated-pd/slide-07.jpg)

- **核心延迟指标定义**：
  - **TTFT**（Time for First Token）：首 Token 生成延迟，衡量用户提交请求到看到第一个返回 Token 的等待时间。
  - **TPOT**（Time Per Output Token）：单输出 Token 平均耗时，衡量后续流式生成的输出速率。
- **典型应用场景 SLO 对比表**：

| 应用场景 | TTFT 要求 | TPOT 要求 |
| :--- | :--- | :--- |
| **对话**（Chat） | 低（Low，`< 1s`） | 匹配人类阅读速度（Match read speed，`~100ms`） |
| **搜索**（Search） | 极低（Very Low，`~200ms`） | 匹配人类阅读速度（Match read speed，`~100ms`） |
| **编程助手**（Program） | 极低（Very Low，`~200ms`） | 极低（Very Low，`~50ms`） |

- **脚注署名**：Credits: Junda Chen。

---

### Slide 08 · 当代 LLM 推理系统的传统优化目标：吞吐量

![Slide 08：主流推理引擎以纯吞吐量作为核心基准的现状](/assets/slides/lec24-disaggregated-pd/slide-08.jpg)

- **左侧生态徽标**：列举了当下主流 LLM 推理框架与生态代表，包括 **vLLM**、**Hugging Face**、**DeepSpeed MII** 与 **NVIDIA**。
- **右侧基准截图解读**（来自 vLLM 早期官方博客《Beyond State-of-the-art Performance》）：
  - 放大高亮的宣传结论：**相比 Hugging Face（HF）吞吐量提升 24 倍**（24x higher throughput compared to HF），**相比 TGI 吞吐量提升 3.5 倍**（3.5x higher throughput than TGI）。
  - 实验配置：从 ShareGPT 数据集采样请求的输入/输出长度，每个请求生成一条完整输出（one output completion）：
    - 左图（LLaMA-13B，A100-40GB）：HF 吞吐量为 `6.4 req/min`，TGI 为 `61.8 req/min`，vLLM 显著领先；
    - 右图（LLaMA-7B，A10G）：HF 吞吐量为 `8.3 req/min`，TGI 为 `50.4 req/min`，vLLM 同样大幅领先（整体较 HF 提升 14x–24x，较 TGI 提升 2.2x–2.5x）。
  - **隐含批判**：传统推理系统只关注原始吞吐量（Throughput），却忽略了在线服务的延迟 SLO 约束。

---

### Slide 09 · 衡量服务成本：从吞吐量到有效吞吐量

![Slide 09：Throughput 与 Goodput 定义对比及 GTC 2025 帕累托前沿曲线](/assets/slides/lec24-disaggregated-pd/slide-09.jpg)

- **左侧指标定义与经济含义**：
  - **吞吐量**（Throughput）：
    $$\text{Throughput} = \text{每秒处理的请求数（\# Requests / sec）} \approx \text{单请求成本（USD / request）}$$
    吞吐量通常被用作衡量单个请求美元成本的代理指标（Throughput as a proxy of dollar per request，原图以钱袋图标表示 `$ per request`）。
  - **有效吞吐量**（Goodput）：
    $$\text{Goodput} = \text{每秒满足 SLO 约束的请求数（\# Requests / sec satisfying the SLO constraint）} \approx \text{单合格请求成本（USD / good request）}$$
    对应每个满足延迟 SLO 的合格请求成本（原图以钱袋图标表示 `$ per good request`）。
- **右侧配图解读**（标注来源：`Jensen, GTC'25`）：
  - 标题为《Blackwell 25X Hopper：FP4, NVL72, Dynamo, and TRT-LLM Continuous Optimization（1K ISL / 2K OSL）》。
  - **纵轴**：每兆瓦功耗的吞吐量（`TPS / MW`，标注为 `Throughput ↑`），刻度从 0 延伸至 10,000,000。
  - **横轴**：单用户交互速率（`TPS for 1 User`，标注为 `Smart AI Fast Response →`），刻度从 0 延伸至 600+。
  - **曲线对比**：下方曲线为 `Hopper FP8 NVL8 Dynamo`，上方大幅向外扩展的帕累托前沿曲线为 `Blackwell FP4 NVL72 Dynamo`；曲线上各数据点标注了从关闭分离（Disagg Off，大 Batch 高吞吐低单用户速度，如 `EP8 Batch 3072`、`EP64 Batch 512`）到开启 PD 分离与多专家并行（如 `EP64+EP4`、`TEP8/EP8+EP4`、高单用户响应速度）的不同运行工况。
- **脚注署名**：Credits: Junda Chen。

---

### Slide 10 · 高吞吐量不等于高有效吞吐量（步骤一：原始吞吐量）

![Slide 10：10 个请求在 1 秒内完成的 TTFT 与 TPOT 分布示意图](/assets/slides/lec24-disaggregated-pd/slide-10.jpg)

- **左侧双向柱状图**：
  - 上半纵轴表示每个请求的 **TTFT**（绿色柱条，向上越高代表首字延迟越大），下半纵轴表示对应请求的 **TPOT**（蓝色柱条，向下越长代表每 Token 解码延迟越大）。
  - 底部括号标注：假设在 1 秒内共有 10 个请求完成处理（Suppose 10 requests complete within 1 second...）。
- **中部计算**：
  $$\text{Throughput} = 10\text{ rps} = \frac{\text{已完成的请求数（completed request）}}{\text{时间（time）}}$$
- **右侧提示**：高吞吐量系统（High Throughput System）……（留待下一页揭示其在 SLO 约束下的真实表现）。

---

### Slide 11 · 高吞吐量不等于高有效吞吐量（步骤二：叠加 SLO 约束）

![Slide 11：引入 TTFT 200ms 与 TPOT 50ms 阈值后仅 3 个请求达标](/assets/slides/lec24-disaggregated-pd/slide-11.jpg)

- **上方对比**：沿用上一页的 10 个请求，`Throughput = 10 rps`。
- **向下箭头标注**：在 SLO 判定标准下（under SLO criteria）。
- **下方过滤图**：
  - 在纵轴上划出两条红色虚线作为严格 SLO 门槛：**TTFT ≤ 200ms** 与 **TPOT ≤ 50ms**。
  - 10 个请求中，有 7 个请求在 TTFT 或 TPOT 上超标（柱条变为浅色置灰），仅有 3 个请求同时落在两条红线以内（保持深绿与深蓝高亮）。底部标注：`... but only 3 (out of 10) hold the latency target`。
- **中部计算**：
  $$\text{Goodput} = 3\text{ rps} = \frac{\text{在 SLO 约束内完成的请求数（completed request within SLO）}}{\text{时间（time）}}$$
- **右侧结论**：高吞吐量系统……**可能只有极低的有效吞吐量**（High Throughput System ... can have Low Goodput!）。

---

### Slide 12 · 高吞吐量不等于高有效吞吐量（步骤三：用户体验结论）

![Slide 12：高吞吐但低有效吞吐导致糟糕的用户体验](/assets/slides/lec24-disaggregated-pd/slide-12.jpg)

- 本页在 Slide 11 的双图背景上弹出浅黄色总结卡片，点明核心工程结论：
  - **高吞吐量系统依然可能仅有极低的有效吞吐量**（High Throughput can still have Low Goodput）$\Rightarrow$ **糟糕的用户体验**（Poor UX）。
- 这直接引出本讲的根本优化目标：面向在线 LLM 服务，系统设计必须从「吞吐量优先」转向「SLO 约束下的单卡 Goodput 优先」。

---

### Slide 13 · 大规模 AI 推理服务的六大核心挑战

![Slide 13：大规模推理挑战清单与 SemiAnalysis OCP 2025 算力需求预测表](/assets/slides/lec24-disaggregated-pd/slide-13.jpg)

- **左侧工程挑战清单**：
  1. **动态调整并行策略**：需要根据负载变化调整并行策略，以达成性能 SLA（Need to vary the parallelism strategy for hitting performance SLAs）。
  2. **输入/输出长度高度异构**：大量并发请求具有差异极大的输入序列长度（ISL）与输出序列长度（OSL）：
     - 部分请求属于多轮对话（Some doing multiturn）；
     - 部分请求来自智能体工作流（Some from agents）。
  3. **异构硬件环境**：集群中存在跨代际、跨平台的异构硬件（Heterogenous hardware: Different generations and across platforms）。
  4. **容错需求**：大规模部署必须具备完善的容错机制（Need for fault tolerance）。
  5. **多模型并发服务**：同一集群需同时托管和服务多个不同模型（Multiple models to serve）。
  6. **AI 工厂总拥有成本（TCO）是规模化关键**（AI factory TCO is key at scale）：
     - 优化有效吞吐量（Optimize for goodput）；
     - 优化功耗能效（Optimize for power）；
     - 优化并最大化 KV Cache 命中率（Optimize for maximizing KV cache hit rate）。
- **右侧数据表解读**（来源：`Source: SemiAnalysis OCP'25`，表题为 *Inference Demand Analysis – Broad Estimates / Inference Tokenomics - OAI Inference Economics*）：

| 指标（Measure） | 单位 | 2025 | 2028 | 2030 | 全球互联网上限 | 分析方法 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| 全球人口（不含中国） | M | 6,770 | 6,852 | 6,906 | 6,770 | OpenAI 数据披露 |
| 周活渗透率（WAU Penetration Rate） | % | 12.9% | 35.5% | 44.3% | 66.0% | OpenAI 数据披露 |
| 年末周活用户（WAU） | M | 875 | 2,435 | 3,061 | 4,468 | OpenAI 数据披露 |
| MAU/WAU 比率 | % | 80.0% | 80.0% | 80.0% | 80.0% | OpenAI 数据披露 |
| 月活用户（MAU） | M | 1,094 | 3,044 | 3,826 | 5,585 | OpenAI 数据披露 |
| ChatGPT 单月活消耗 Token | MTok/MAU/Month | 1.95 | 2.99 | 3.74 | — | AI Tokenomics 模型 |
| ChatGPT 日均 Token 总量 | Trillion Tok/Day | 71 | 303 | 477 | — | AI Tokenomics 模型 |
| API 日均 Token 总量 | Trillion Tok/Day | 12 | 237 | 482 | — | AI Tokenomics 模型 |
| **所需 GPU 数量（GPUs Required，红框高亮）** | GPUs | **1,298,905** | **3,918,757** | **3,666,803** | — | InferenceMAX 基准测试 |
| AI 数据中心电力容量 | MW | 1,370 | 8,794 | 12,009 | — | AI 数据中心模型 |

- 表格底部小字注脚说明：2025 年基准基于 H200 运行 DeepSeek R1 FP8（采用 SGLang，8K 输入、1K 输出、43 交互速率）；后续年份采用演进后的模型与新一代 GPU 假设。

---

### Slide 14 · 现代 LLM 部署需求：前所未有的规模增长

![Slide 14：推动现代 LLM 部署规模爆发的五大增长维度](/assets/slides/lec24-disaggregated-pd/slide-14.jpg)

- **副标题**：前所未有的规模（Scale Never Seen Before）。
- 图中以五个向上的绿色粗箭头展示驱动推理基础设施升级的五大压力维度：
  1. **输入长度激增**（Input Length）：借助 RAG 检索增强、视频理解、代码库分析等场景，上下文输入突破百万级 Token（`1M+ with RAG, Video understanding, Code...`）。
  2. **输出长度激增**（Output Length）：长思考链推理（Reasoning）与智能体工作流（Agentic Workflows）带来超长生成序列。
  3. **模型规模激增**（Model Size）：参数量进入千亿至万亿级（$O(100\text{B}) - O(1\text{T})$ parameters）。
  4. **用户规模与体验要求提升**（Users + UX）：更快的 Token 输出速率直接等同于更高的商业营收（Fast tokens served = Revenue generated）。
  5. **物理部署约束收紧**（Deployment Constraints）：面临硬件供给、电力功耗、机架空间与液冷/散热等刚性限制（HW availability, power, rack space, cooling...）。

---

## 二、Prefill 与 Decode 分离架构

### Slide 15 · 课程大纲（二）：Prefill 与 Decode 分离

![Slide 15：课程四个核心议题，当前高亮第二部分](/assets/slides/lec24-disaggregated-pd/slide-15.jpg)

本页切换至第二部分核心内容：

1. 大规模推理服务：指标与挑战（Serving at Scale: Metrics and Challenges）
2. **Prefill 与 Decode 分离架构**（Disaggregated Prefill and Decode，当前高亮）
3. DistServe / Dynamo：核心设计与实现（DistServe/Dynamo: Key Design and Implementations）
4. 基于分离架构的系统与模型（Systems and Models based on Disaggregation）

---

### Slide 16 · Prefill 与 Decode 截然不同的硬件计算特征

![Slide 16：Prefill 计算受限与 Decode 访存受限特征图示](/assets/slides/lec24-disaggregated-pd/slide-16.jpg)

- **Prefill（预填充阶段）**：
  - **计算受限**（Compute-bound）：右侧以一根较长的绿色连续实心条表示。
  - **特征说明**：单个请求的 Prefill 计算即可打满 GPU 算力（One prefill saturates compute）。
- **Decode（解码阶段）**：
  - **访存受限**（Memory-bound）：右侧以一排细碎的蓝色短竖条表示（每步仅生成一个 Token，需重复读取全量模型权重与 KV Cache）。
  - **特征说明**：必须将大量并发请求合并成一个大 Batch 才能打满 GPU 算力（Must batch a lot of requests together to saturate compute）。

---

### Slide 17 · 连续批处理引发的阶段干扰：混布 vs 分离

![Slide 17：连续批处理单卡混布与双卡分离执行时间线对比](/assets/slides/lec24-disaggregated-pd/slide-17.jpg)

- **左侧——连续批处理（Continuous Batching，将请求 R1 与 R2 混布在同一张 GPU 上）**：
  - 请求 `R1` 正在执行蓝色短条表示的 Decode 步骤；当新请求 `R2` 到达时（`R2 arrives`），其较长的绿色 Prefill 阶段插入同一批处理迭代。
  - 粉色阴影区揭示了双向干扰（灰色块图例标注为 **浪费的时间** `wasted time`）：
    - `R1` 的 Decode 必须等待 `R2` 漫长的 Prefill 完成，造成大段 **Decode 等待浪费**（Time wasted for decode），导致 `R1` 的 TPOT 急剧劣化；
    - 与此同时，由于合并了 `R1` 的 Decode 访存开销，`R2` 的 Prefill 也被轻微拖慢，产生 **Prefill 额外耗时**（Time wasted for prefill）。
- **右侧——Prefill 与 Decode 分离执行（Separate prefill / decode，将 R1 与 R2 分配至不同 GPU）**：
  - 上方 GPU 持续平滑执行 `R1` 的蓝色 Decode 步骤；
  - `R2` 到达后直接在下方独立 GPU 上执行绿色 Prefill 计算。
  - **结果**：两阶段彻底隔离，**零相互干扰**（No Interference）。

---

### Slide 18 · 连续批处理干扰的规模化放大效应

![Slide 18：多请求连续到达时单卡混布导致严重的时间浪费](/assets/slides/lec24-disaggregated-pd/slide-18.jpg)

- **左侧回顾**：单卡混布 `R1` 与 `R2` 两个请求时的阶段干扰时间线（与 Slide 17 左侧相同）。
- **右侧拓展——单卡混布 R1~R4 四个请求（Batch R1~R4 together in 1 GPU）**：
  - 当 `R2`、`R3`、`R4` 依次到达并进入同一张 GPU 的连续批处理队列时，每当一个新请求执行绿色 Prefill，所有已在解码阶段的请求（如 `R1` 在 `R2`、`R3`、`R4` 到达时被连续打断三次；`R2` 在 `R3`、`R4` 到达时被打断两次）都会被迫停顿，在时间线上堆叠出大面积灰白色的 `wasted time`。
  - 结论：在真实高并发到达流下，混布式的连续批处理会导致所有在线解码请求的 TPOT 出现剧烈长尾抖动。

---

### Slide 19 · 混布架构被迫过度配置硬件以满足 SLO

![Slide 19：混布模式下为满足 SLO 将 1 卡盲目扩容至 4 卡的成本权衡](/assets/slides/lec24-disaggregated-pd/slide-19.jpg)

- **左侧——1× GPU 混布状态**：
  - 在 TTFT ≤ 200ms、TPOT ≤ 50ms 的红线约束下，10 个请求仅有 3 个达标。
  - 状态评估：**糟糕的用户体验**（Poor UX），但**硬件成本较低**（lower cost，1 个钱袋图标）。
- **中间操作**：为了把超标请求强行压入红线以内，混布架构只能不断堆叠算力——`GPU x1 → GPU x4`（`add more GPU`），底部天平图标表示体验与成本的艰难权衡。
- **右侧——4× GPU 过度配置状态**：
  - 所有 10 个请求的绿色 TTFT 柱条与蓝色 TPOT 柱条均通过向下/向上箭头压缩至两条红色 SLO 虚线之内。
  - 状态评估：**良好的用户体验**（Good UX），但付出**极高的硬件成本**（Higher cost，4 个钱袋图标），且大量 GPU 算力或显存带宽在实际运行中处于闲置浪费状态。

---

### Slide 20 · 混布架构导致并行策略强耦合

![Slide 20：紧 TTFT 宽 TPOT 场景与 P/D 对 PP、TP、DP 的差异化并行偏好](/assets/slides/lec24-disaggregated-pd/slide-20.jpg)

- **左侧场景示意**：
  - 展示了一种典型非对称 SLO 场景：**TTFT 约束紧（200ms），TPOT 约束宽（300ms）**（TTFT tight, TPOT loose）。此时所有请求的蓝色 TPOT 均轻松达标，但绝大多数请求的绿色 TTFT 超出 200ms 红线。
- **右侧并行策略偏好对比表**（`Prefill and Decode have different preferences`）：

| 推理阶段 | 流水线并行（PP） | 张量并行（TP） | 数据并行（DP） |
| :--- | :---: | :---: | :---: |
| **Prefill（预填充）** | 😐 一般（增加气泡与阶段传递延迟，不减少单请求计算时间） | ❤️ 偏好（多卡协同切分单次大矩阵乘，直接降低 TTFT） | ❤️ 偏好（横向扩展副本数，线性提升 Prefill 吞吐与排队效率） |
| **Decode（解码）** | ❤️ 偏好（层间流水线通信量极小，以低通信开销换取高吞吐） | 😐 一般（每步逐层 AllReduce 带来高频同步通信开销） | 😐 一般（受限于模型权重显存复制与小 Batch 访存瓶颈） |

- **核心矛盾**：在混布架构下，Prefill 和 Decode 共享同一组 GPU 实例，被迫绑定在同一套并行策略上（Coupled Parallelism），无法兼顾两阶段截然相反的并行偏好。

---

### Slide 21 · 小结：混布架构引发的两大根本问题

![Slide 21：混布架构两大缺陷汇总卡片](/assets/slides/lec24-disaggregated-pd/slide-21.jpg)

本页以左右两张卡片总结传统混布（Colocation）架构的固有缺陷：

1. **左卡片——连续批处理导致阶段干扰**（Continuous Batching Cause Interference）：Prefill 与 Decode 在同一张 GPU 上互相抢占与阻塞，拉高 TPOT 长尾延迟并浪费有效计算周期。
2. **右卡片——并行策略强耦合**（Coupled Parallelism Strategy）：Prefill 偏好 TP/DP 而 Decode 偏好 PP，混布架构迫使两阶段采用妥协的单一并行配置，难以同时满足异构 SLO。

---

### Slide 22 · 引出核心问题：如何提升单卡有效吞吐量？

![Slide 22：核心设问如何实现更高的单卡有效吞吐量](/assets/slides/lec24-disaggregated-pd/slide-22.jpg)

- 在 Slide 21 两张混布缺陷卡片之上叠加浅黄色提问弹窗：
  > **是否存在更好的方法，以实现更高的单 GPU 有效吞吐量？**（Is there a better way to achieve better **Goodput per GPU**?）
- 该问题直接引出下一节的核心架构革新：Prefill-Decode 分离。

---

### Slide 23 · 解决方案：将 Prefill 与 Decode 物理分离

![Slide 23：Scheduler 衔接 Prefill worker 与 Decode worker 的分离式流水线](/assets/slides/lec24-disaggregated-pd/slide-23.jpg)

- **架构流向图示**：
  $$\text{requests} \longrightarrow \text{Scheduler（调度器）} \longrightarrow \text{Prefill worker（预填充工作节点，独立 GPU）} \longrightarrow \text{Decode worker（解码工作节点，独立 GPU）}$$
- 请求进入系统后，由调度器先派发至专用 **Prefill worker** 计算输入提示词并生成初始 KV Cache 与首个 Token，随后将请求状态与 KV Cache 移交至独立的 **Decode worker** 完成后续自回归生成。

---

### Slide 24 · Prefill 与 Decode 分离的核心优势

![Slide 24：PD 分离消除干扰并将 SLO 拆解为两个独立优化问题](/assets/slides/lec24-disaggregated-pd/slide-24.jpg)

- **立即消除阶段干扰**：Prefill 与 Decode 之间的互相抢占与阻塞被彻底消除（Prefill-Decoding interference is immediately eliminated）。
- **将 SLO 满足问题自然拆解为两个独立优化子问题**（Naturally divide the SLO satisfaction problem into two optimizations）：
  - **Prefill 实例**专门针对 **TTFT** 进行优化（Prefill instance optimizes for TTFT）；
  - **Decoding 实例**专门针对 **TPOT** 进行优化（Decoding instance optimizes for TPOT）；
  - 可分别为两个阶段独立选择**最合适的并行策略与硬件资源配比**（Choose the most suitable parallelism and resource allocation for each phase）。

---

### Slide 25 · 分离架构为何带来更高 Goodput（一：混布基线测算）

![Slide 25：混布模式下单 GPU 最大有效吞吐量为 1.6 rps/GPU](/assets/slides/lec24-disaggregated-pd/slide-25.jpg)

- **混布配置（Colocate）**：使用 **1 张 GPU** 同时承担 Prefill 与 Decode 任务。
- **双指标实测曲线**（横轴均为每秒请求速率 `Request rate per second`）：
  - **上图（P90 TTFT）**：在约束 $\text{P90 TTFT} \le 400\text{ ms}$ 下，Prefill 阶段可支撑的最大请求速率为 **3 rps**；
  - **下图（P90 TPOT）**：在约束 $\text{P90 TPOT} \le 40\text{ ms}$ 下，由于受到 Prefill 干扰，Decode 阶段仅能支撑 **1.6 rps**。
- **系统瓶颈计算**：
  $$\text{Max System Goodput} = \min(\text{Prefill},\ \text{Decode}) = \min(3,\ 1.6) = 1.6\text{ rps / GPU}$$
- 尽管 Prefill 仍有余量，整个系统的单卡有效吞吐量仍被短板 Decode 死死锁在 **1.6 rps / GPU**。

---

### Slide 26 · 分离架构为何带来更高 Goodput（二：2P1D 配比测算）

![Slide 26：2P1D 分离模式下单卡有效吞吐量跃升至 3.3 rps/GPU](/assets/slides/lec24-disaggregated-pd/slide-26.jpg)

- **左侧回顾**：Colocate 混布模式单卡有效吞吐量为 **1.6 rps / GPU**。
- **右侧对比——分离配置 Disaggregate (2P1D)**：分配 **2 张 GPU 专用于 Prefill + 1 张 GPU 专用于 Decode**（共 3 张 GPU）。
- **独立运行后的性能解放**：
  - **上图（Prefill-only）**：消除 Decode 干扰后，在 $\text{P90 TTFT} \le 400\text{ ms}$ 约束下，单张 Prefill GPU 吞吐量从 3 rps 提升至 **5.6 rps**（两张 Prefill 卡合计 $5.6 \times 2 = 11.2\text{ rps}$）；
  - **下图（Decode-only）**：彻底摆脱 Prefill 阻塞后，在 $\text{P90 TPOT} \le 40\text{ ms}$ 约束下，单张 Decode GPU 吞吐量从 1.6 rps 飙升至 **10 rps**。
- **单卡平均有效吞吐量计算**：
  $$\text{Disaggregate (2P1D) Goodput} = \frac{\min(5.6 \times 2,\ 10)\text{ rps}}{3\text{ GPU}} = \frac{10}{3} \approx 3.3\text{ rps / GPU}$$

---

### Slide 27 · 分离架构为何带来更高 Goodput（三：2 倍收益总结）

![Slide 27：简单 PD 分离即可将单卡有效吞吐量提升 2 倍](/assets/slides/lec24-disaggregated-pd/slide-27.jpg)

- 本页在 Slide 26 的完整对比计算右侧弹出浅黄色结论卡片：
  > **简单的分离架构即可实现 2 倍的单 GPU 有效吞吐量**（Simple Disaggregation achieves **2x** goodput per GPU，即从 `1.6 rps/GPU` 跃升至 `3.3 rps/GPU`）。

---

### Slide 28 · 分离架构引入的新挑战

![Slide 28：KV Cache 传输开销与高维 Goodput 优化挑战](/assets/slides/lec24-disaggregated-pd/slide-28.jpg)

将 Prefill 与 Decode 拆分到不同物理 GPU 后，系统面临两大全新工程难题：

1. **KV Cache 传输通信开销**：Prefill 实例计算生成的庞大 KV Cache 必须跨卡或跨节点传输给 Decode 实例（Communication overhead for KV-Cache transmission）。
2. **单卡有效吞吐量难以全局寻优**：优化目标「per-GPU goodput」涉及五个高度耦合的维度（The optimization target — per-GPU goodput, is difficult to optimize）：
   - 工作负载特征（The workload pattern，如输入/输出长度分布与请求到达率）；
   - 服务级别目标约束（SLO requirements，如 TTFT 与 TPOT 阈值）；
   - 并行策略选择（Parallelism strategies，如 TP、PP、DP 组合）；
   - 资源配比分配（Resource allocation，即 Prefill 与 Decode 实例的 GPU 数量比）；
   - 集群网络带宽条件（Network bandwidth，如 NVLink、PCIe、InfiniBand/RoCE）。

---

## 三、DistServe 与 Dynamo 的核心设计与实现

### Slide 29 · 课程大纲（三）：DistServe 与 Dynamo 核心设计与实现

![Slide 29：课程四个核心议题，当前高亮第三部分](/assets/slides/lec24-disaggregated-pd/slide-29.jpg)

本页切换至第三部分核心内容：

1. 大规模推理服务：指标与挑战（Serving at Scale: Metrics and Challenges）
2. Prefill 与 Decode 分离架构（Disaggregated Prefill and Decode）
3. **DistServe / Dynamo：核心设计与实现**（DistServe/Dynamo: Key Design and Implementations，当前高亮）
4. 基于分离架构的系统与模型（Systems and Models based on Disaggregation）

---

### Slide 30 · 核心问题抽象：$X\text{P}Y\text{D}$

![Slide 30：XPYD 架构下的两大核心优化问题 P1 与 P2](/assets/slides/lec24-disaggregated-pd/slide-30.jpg)

将分离式推理集群抽象为 **$X\text{P}Y\text{D}$** 模型（$X$ 个 Prefill 实例配对 $Y$ 个 Decode 实例），核心挑战归结为两大问题：

- **P1 — 放置与配比问题**（Placement）：在给定工作负载与 SLO 需求的前提下，求解最优的 $X$ 与 $Y$（及各自并行配置与物理部署位置），以最大化单 GPU 有效吞吐量（Solve $X, Y$ given workload requirement that maximizes GPU goodput）。
- **P2 — 通信优化问题**（Communication）：最小化 $X\text{P}$ 与 $Y\text{D}$ 之间传输 KV Cache 的通信开销与延迟（Minimize the communication of KV Cache between $X\text{P}$ and $Y\text{D}$）。

---

### Slide 31 · DistServe 设计概览

![Slide 31：DistServe 对放置问题的定义与三大核心算法](/assets/slides/lec24-disaggregated-pd/slide-31.jpg)

- **放置（Placement）的三层完整定义**：
  1. Prefill 实例与 Decoding 实例各自的并行策略（parallelism strategy for prefill/decoding instance）；
  2. 两类实例各自需要部署的副本数量（the number of each instance to deploy）；
  3. 如何将这些实例映射到物理集群的具体节点与 GPU 上（how to place them onto the physical cluster）。
- **DistServe 的三大核心算法**（Featured algorithms）：
  1. 面向高节点亲和性集群的放置算法（Placement for High Node-Affinity Cluster）；
  2. 面向低节点亲和性集群的放置算法（Placement for Low Node-Affinity Cluster）；
  3. 在线调度优化算法（Online Scheduling Optimization）。

---

### Slide 32 · 高带宽集群的放置算法

![Slide 32：基于 InfiniBand 高带宽互联集群的解耦放置算法](/assets/slides/lec24-disaggregated-pd/slide-32.jpg)

- **硬件假设**（Assumption）：物理节点之间通过高带宽网络互联，例如 InfiniBand（Nodes are connected with high bandwidth network, e.g., InfiniBand），跨节点 KV Cache 传输不再是主导瓶颈。
- **核心观察**（Observation）：Prefill 实例与 Decoding 实例可以完全解耦、分别独立寻找最优配置（We can optimize prefill and decoding instances separately）。
- **算法思路**（Algorithm Sketch）：
  1. 利用性能仿真器（simulation）评估特定并行策略配置下的 Goodput；
  2. 分别为 Prefill 阶段和 Decode 阶段求出单实例最优并行配置；
  3. 通过按比例复制实例副本（replication），匹配集群的整体输入/输出业务流量。

---

### Slide 33 · 低带宽集群的放置算法

![Slide 33：跨节点带宽受限时利用节点内 NVLink 的分层协同放置算法](/assets/slides/lec24-disaggregated-pd/slide-33.jpg)

- **硬件假设**（Assumption）：跨节点网络带宽较低（如普通以太网），但同一物理节点内部的 GPU 之间通过高速 **NVLink** 互联（GPUs inside one node are connected with NVLINK）。
- **核心观察**（Observation）：KV Cache 的传输只发生在模型**相同的 Transformer 层**之间（KV-Cache transmission only happens between the same layer），无需跨层全互联。
- **算法思路**（Algorithm Sketch）：整体流程与高带宽集群算法类似，但额外施加一条拓扑约束——强制将 Prefill 实例与 Decoding 实例的**同一流水线阶段**（same stage，即相同层区间）放置在同一物理节点内部，使海量 KV Cache 传输全部走节点内 NVLink，跨节点仅传递体量极小的中间层激活张量。

---

### Slide 34 · 同节点流水线阶段对齐的放置示例

![Slide 34：Node 0 与 Node 1 上同阶段 Prefill 与 Decode 共置示意图](/assets/slides/lec24-disaggregated-pd/slide-34.jpg)

- **拓扑图详解**：
  - **Node 0（物理节点 0）**：内部同时部署浅绿色的 `Prefill.s0`（Prefill 阶段 0，负责前半部分网络层）与浅黄色的 `Decode.s0`（Decode 阶段 0，负责相同的网络层）。二者之间以**四条粗壮的蓝色向下箭头**相连，代表利用节点内高带宽 **NVLink** 并行高速传输对应层的 KV Cache。
  - **Node 1（物理节点 1）**：对称部署 `Prefill.s1` 与 `Decode.s1`，同样在节点内部通过四条粗蓝色向下箭头完成本地 NVLink KV Cache 传输。
  - **跨节点通信**：Node 0 与 Node 1 之间仅有两条纤细的水平箭头——浅绿色箭头连接 `Prefill.s0 → Prefill.s1`，浅黄色箭头连接 `Decode.s0 → Decode.s1`，仅用于传输流水线并行（PP）的层间激活值，彻底规避了低带宽跨节点网络上的 KV Cache 传输瓶颈。

---

### Slide 35 · KV Cache 通信开销的定量评估

![Slide 35：长短序列下 KV Cache 传输耗时与单步 Decode 耗时对比](/assets/slides/lec24-disaggregated-pd/slide-35.jpg)

- **评估假设**：175B 参数规模模型（如 OPT-175B / GPT-3 级），部署于 NVIDIA A100 GPU。
- **核心结论**：
  - 即便仅使用 **PCIe** 总线传输，KV Cache 的传输延迟依然**小于单个 Decode 步的执行时间**（If using PCIe, latency of KV Cache transfer < time of a decode step）；
  - 结合 **NVLink** 与 **DistServe 放置算法**，通信开销将被进一步压缩至近乎可忽略（NVLink + DistServe algorithm will do better）。
- **下方条形时间线对比**（横轴为 `time`）：
  - **长序列**（Long Sequence）：上方蓝条 `Decode (1 step)` 耗时极长（需读取庞大历史 KV Cache），下方黄条 `kv cache transfer` 仅占单步 Decode 耗时的一小部分（约 1/4 左右）；
  - **短序列**（Short Sequence）：上方蓝条 `Decode` 较短，下方黄条 `kv cache transfer` 依然明显短于单步 Decode 时间。

---

### Slide 36 · DistServe 端到端性能评估

![Slide 36：DistServe 相比原生 vLLM 在五大工作负载上实现 2.0x 到 4.5x 有效吞吐提升](/assets/slides/lec24-disaggregated-pd/slide-36.jpg)

- **左侧柱状图详情**：
  - 纵轴：单 GPU 每秒在延迟 SLO 要求内完成的归一化请求数（Completed Requests within latency requirement per Second per GPU (normalized)）。
  - 图例：蓝色柱为基线 **vLLM**（全部归一化为 `1.0x`），橙色柱为 **DistServe**。
  - 五项基准测试实测加速比：
    - `Chatbot1`：**3.4x**
    - `Chatbot2`：**2.2x**
    - `Chatbot3`：**2.0x**
    - `Code Completion`（代码补全）：**3.2x**
    - `Summarization`（长文本摘要）：**4.5x**（右侧文本精确标注区间上限为 `4.48x`）
- **右侧汇总**：
  - 相比原生 vLLM，整体实现 **2.0x – 4.48x** 的单卡有效吞吐量提升：
    - 对话机器人（Chatbot）：`2.0 – 3.4x`；
    - 代码补全（Code Completion）：`3.2x`；
    - 文本摘要（Summarization）：`4.5x`（长输入、短输出场景下 Prefill 干扰最严重，因此分离收益最大）。
- **底部论文引用**：*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*. Zhong et al., OSDI 2024（完整深度解读可参见 [Lecture 29：DistServe 专题](../lec29-distserve-hao-zhang/)）。

---

### Slide 37 · 连续批处理 vs 分离架构：演进而非反复

![Slide 37：连续批处理与分离架构的关系辨析与核心洞见继承](/assets/slides/lec24-disaggregated-pd/slide-37.jpg)

- **常见疑问**：从早期的阶段分开到连续批处理（混布），再到如今的 PD 分离，技术路线看起来像是在「来回摇摆」（It seems we are going back and forth）。
- **事实并非如此（Actually no）**：
  - **连续批处理**（Continuous batching）：核心目标是提升 GPU 利用率，从而最大化原始**吞吐量**（throughput）；
  - **PD 分离**（Disaggregation）：核心目标是解决**有效吞吐量**（goodput），即严格满足延迟 SLO 约束下的有效吞吐（throughput meeting SLOs）。
- **技术脉络的继承**：连续批处理（CB）的核心系统洞见同样完整延续到了分离式架构的各自实例内部（Also, key insights of CB carry to disaggregation）：
  - 对 Attention 算子与 MLP 算子采取差异化批处理策略（Batch attentions and MLPs differently）；
  - 迭代级调度：已完成的请求立即退出批次，并尽快接纳新请求填充空槽（Exit finished request and pick up new request asap，详见 [Lecture 20：PagedAttention 与 vLLM](../lec20-pagedattention/)）。

---

### Slide 38 · PD 分离架构的演进历程

![Slide 38：2023 年底至 2025 年 PD 分离从学术开源到全面工业落地的演进时间线](/assets/slides/lec24-disaggregated-pd/slide-38.jpg)

- **2023 年底**：加州大学圣迭戈分校（UCSD，Hao Zhang 实验室）发表论文并开源 DistServe；同期微软亦提出相近的分离架构工作（Splitwise，但未开源）。
- **2024 年（开源社区阶段）**：相比连续批处理与 PagedAttention，开源社区（OSS）对 PD 分离的集成推进较慢，原因是在中小规模实验环境中尚未观测到压倒性的性能增益。
- **2024 年（工业界大规模落地）**：然而在大型科技公司（例如字节跳动 Bytedance、Google）的超大规模生产集群中，PD 分离已悄然取代传统混布连续批处理，成为事实上的首选架构。
- **2025 年（前沿模型深度融合）**：DeepSeek-V3 在生产推理服务中采用 Prefill-Decode 分离，并为 Prefill 与 Decoding 实例量身定制了截然不同的多维并行策略。
- **2025 年（硬件原厂标准化）**：PD 分离被正式集成至 NVIDIA Dynamo 分布式推理服务库中。

---

### Slide 39 · 产业高光时刻：2025 NVIDIA GTC 主题演讲

![Slide 39：黄仁勋在 2025 GTC 主题演讲中发布 NVIDIA Dynamo](/assets/slides/lec24-disaggregated-pd/slide-39.jpg)

- **2025 年：NVIDIA GTC 主题演讲**（Nvidia GTC Keynote）。
- **演讲现场截图内容解读**：
  - 屏幕主标题：`Announcing NVIDIA Dynamo — Distributed Inference Serving Library`（发布 NVIDIA Dynamo 分布式推理服务库）。
  - 中央架构动画展示：`Query → Prefill（GPU）→ KVs（KV Cache 传输）→ Decode（GPU）→ 自回归循环输出 Token 序列`。
  - 下方四大核心特性框：`Disaggregated Inference`（分离式推理）、`GPU Resource Allocation`（GPU 资源分配）、`KV Cache Routing`（KV Cache 感知路由）、`Communication Library (NIXL)`（高性能通信库 NIXL）。
  - 底部列出首批生态合作伙伴徽标：Cohere、Fireworks AI、Meta、Microsoft Azure、Perplexity、PyTorch、Together.ai、VAST、vLLM。

---

### Slide 40 · DistServe 系统架构总览

![Slide 40：DistServe 控制器与 Prefill、Decoding 多实例架构图](/assets/slides/lec24-disaggregated-pd/slide-40.jpg)

- **架构组件流向**：
  - 顶部粉色模块 **Controller**（中央控制器）接收外部进入的 `Requests`，并将其路由分发至左侧的多个 **Prefill Instance**（预填充实例，图中以多层叠放卡片表示水平扩展的多个副本）。
  - 每个 **Prefill Instance** 内部包含黄色模块 **LLM Model** 以及下方蓝色模块 **Parallel Runtime**（并行运行时，管理一组 4 张绿色 GPU，执行针对 Prefill 优化的并行策略）。
  - 预填充完成后，通过中央宽箭头 **KV Cache Transfer** 将生成的 KV Cache 传输至右侧对应的一组 **Decoding Instance**（解码实例，同样包含 **LLM Model** 与独立配置的 4 GPU **Parallel Runtime**），完成后续所有 Token 的自回归解码。

---

### Slide 41 · DistServe 核心组件实现（相对 vLLM 的增量改动）

![Slide 41：DistServe 拆分 Context 与 Decoding 调度器及引擎的 Python 源码](/assets/slides/lec24-disaggregated-pd/slide-41.jpg)

本页右上角附有 DistServe 架构缩略图，下方展示 DistServe 相比原生 vLLM 的四个核心类增量设计：将原本统一的调度器与引擎，拆分为 **上下文预填充阶段**（Context Stage）与 **解码阶段**（Decoding Stage）两套独立抽象。

**1. 预填充阶段调度器基类与引擎**：

```python
class ContextStageScheduler(ABC):
    """
    ContextStageScheduler: The abstract class for a context scheduler.

    It should maintain all the requests in the current systems, and support two basic ops:
      - add_request: Add a newly arrived request into the waiting queue
      - get_next_batch_and_pop: Get the next batch for the context stage, and
        pop the requests in the batch from the waiting queue.

    This scheduler is much simpler than DecodingStageScheduler since one request
    will only be processed by one context stage.
    """
```

```python
class ContextStageLLMEngine(SingleStageLLMEngine):
    def _get_scheduler(self) -> ContextStageScheduler:
        return get_context_stage_scheduler(
            self.sched_config,
            self.parallel_config,
            self.block_manager
        )
```

- **设计要点**：`ContextStageScheduler` 仅需维护当前系统请求并支持两个基础操作——`add_request`（将新到达请求加入等待队列）与 `get_next_batch_and_pop`（取出下一预填充批次并将这些请求从等待队列弹出）。由于每个请求仅经历一次预填充阶段，该调度器比解码阶段调度器简洁得多。

**2. 解码阶段调度器基类与引擎**：

```python
class DecodingStageScheduler(ABC):
    """The abstract class for a decoding stage scheduler.
    It should maintain all the requests in the current systems and their
    runtime statistics which are needed for scheduling. Before each iteration
    begins, the LLMEngine will call get_next_batch() method to get a
    BatchedRequets object for the next iteration. After each iteration ends,
    the LLMEngine will call the pop_finished_requests() method to get the
    finished requests in the current iteration.
    """
```

```python
class DecodingStageLLMEngine(SingleStageLLMEngine):
    def _get_scheduler(self) -> DecodingStageScheduler:
        return get_decoding_stage_scheduler(
            self.sched_config,
            self.parallel_config,
            self.block_manager,
            self._migrate_blocks
        )
```

- **设计要点**：`DecodingStageScheduler` 需维护所有在途请求及其调度所需的运行时统计信息；每轮迭代开始前由引擎调用 `get_next_batch()` 获取下一轮待执行的 `BatchedRequests` 对象，每轮迭代结束后调用 `pop_finished_requests()` 弹出已完成请求。注意 `DecodingStageLLMEngine` 在构造调度器时额外注入了关键回调函数 `self._migrate_blocks`，用于拉取和迁移 KV Cache 显存块。

---

### Slide 42 · 核心函数：Decode 实例执行 KV Cache 块迁移

![Slide 42：DecodingStageLLMEngine 中异步迁移 KV 显存块的 _migrate_blocks 函数定义](/assets/slides/lec24-disaggregated-pd/slide-42.jpg)

本页展示了由解码阶段调度器触发的异步 KV Cache 迁移接口定义：

```python
async def _migrate_blocks(
    self,
    migrating_req: MigratingRequest
) -> None:
    """
    Migrate one request from the context engine to the decoding engine

    This function will be called be the decoding stage scheduler

    This function performs the following steps:
    - Allocate blocks on the decoding engine's side
    - Transfer the blocks
    - Clear the blocks on the context engine's side
    """
```

- **三步迁移流程**（由解码阶段调度器按需拉取式调用）：
  1. 在解码引擎侧分配目标 KV Cache 物理显存块（Allocate blocks on the decoding engine's side）；
  2. 执行跨引擎显存块数据传输（Transfer the blocks）；
  3. 传输完毕后，释放预填充上下文引擎侧对应的源显存块（Clear the blocks on the context engine's side）。
- **底部相关文献脚注**：*On Optimizing the Communication of Model Parallelism*, MLSYS'23。

---

## 四、基于分离架构的前沿系统与模型实践

### Slide 43 · 课程大纲（四）：基于分离架构的系统与模型

![Slide 43：课程四个核心议题，当前高亮第四部分](/assets/slides/lec24-disaggregated-pd/slide-43.jpg)

本页切换至第四部分核心内容：

1. 大规模推理服务：指标与挑战（Serving at Scale: Metrics and Challenges）
2. Prefill 与 Decode 分离架构（Disaggregated Prefill and Decode）
3. DistServe / Dynamo：核心设计与实现（DistServe/Dynamo: Key Design and Implementations）
4. **基于分离架构的系统与模型**（Systems and Models based on Disaggregation，当前高亮）

---

### Slide 44 · 基于 DistServe 架构演进的代表性新系统与模型

![Slide 44：三大代表性分离式系统与模型列表](/assets/slides/lec24-disaggregated-pd/slide-44.jpg)

本节将重点剖析构建在 PD 分离思想之上的代表性前沿系统与大模型部署方案（此外还将介绍 Mooncake）：

- **LMCache / CacheGen**（面向跨实例与分层存储的 KV Cache 压缩与共享系统）
- **DeepSeek-V3 Serving**（结合超大规模 MoE 异构并行的分离式推理架构）
- **NVIDIA Dynamo**（英伟达开源的模块化生产级分布式推理服务框架）

---

### Slide 45 · LMCache：融合压缩传输与分层 KV 存储的分离架构

![Slide 45：LMCache 在 PD 分离架构下引入分层 KV 存储与压缩传输](/assets/slides/lec24-disaggregated-pd/slide-45.jpg)

- **架构演进图示**：
  - 上半部分沿用 DistServe 的标准 PD 分离拓扑（`Requests → Controller → Prefill Instance --KV Cache Transfer--> Decoding Instance`）。
  - 下半部分新增了独立的 **KV Storage**（持久化/多级 KV 存储池，以灰色圆柱体表示）：
    - `Prefill Instance` 与 `KV Storage` 之间、以及 `KV Storage` 与 `Decoding Instance` 之间通过细灰色箭头相连，图例标注为 **带压缩的网络传输**（network transfer w/ compression，对应 CacheGen 压缩编码机制）；
    - 右侧独立的 `KV Storage` 旁补充说明：**KV Cache 还可以以有损压缩形式进行存储与检索**（KV cache can also be lossily stored and retrieved），在极小精度损失代价下大幅降低跨节点带宽占用与存储成本（更多细节参见 [Lecture 26：LMCache 与高效 KV 缓存](../lec26-lmcache/)）。

---

### Slide 46 · DeepSeek-V3：结合专用多维并行的 PD 分离实践

![Slide 46：DeepSeek-V3 为 Prefill 与 Decode 分别配置差异化 TP、SP、DP 与 EP 并行度](/assets/slides/lec24-disaggregated-pd/slide-46.jpg)

- **架构图示与并行参数对比**：在标准 PD 分离拓扑（`Controller → Prefill Instance --KV Cache Transfer--> Decoding Instance`）下，DeepSeek-V3 针对 MoE 架构的两阶段特征实施了高度不对称的专用并行配置：
  - **Prefill 实例配置**：
    - 注意力与稠密层：`4 TP/SP + 8 DP`（4 路张量并行/序列并行 + 8 路数据并行，单部署单元 32 张 GPU）；
    - MoE 专家层：`32EP in MoE`（32 路专家并行），并引入**冗余专家**（redundant experts）机制缓解热点专家的负载均衡瓶颈。
  - **Decoding 实例配置**：
    - 注意力与稠密层：`4 TP/SP + DP80`（4 路张量并行/序列并行 + 80 路数据并行，单部署单元高达 320 张 GPU）；
    - MoE 专家层：`EP320`（320 路超大规模专家并行），使每张 GPU 仅承载极少量路由专家，最大化聚合显存带宽并显著放大全局批大小，从而同时守住严格 TPOT 与高吞吐目标。

---

### Slide 47 · NVIDIA Dynamo：英伟达的分离式推理核心设计理念

![Slide 47：NVIDIA Dynamo 以分离式服务为中心的四大核心支柱](/assets/slides/lec24-disaggregated-pd/slide-47.jpg)

图中以三瓣相交的维恩图结构呈现 NVIDIA Dynamo 的核心技术支柱：

- **中心核心圆（绿色）——分离式服务（Disaggregated Serving）**：
  - 批注：**解耦 Prefill 与 Decode**（Decouple prefill and decode）。
- **上方灰圆——调度（Scheduling）**：
  - 批注：**智能路由与弹性规划**（Smart routing and planning）。
- **左下灰圆——内存管理（Memory Management）**：
  - 批注：**避免 KV Cache 的重复计算**（Avoid recomputation of KV Cache）。
- **右下灰圆——数据传输（Data Transfer）**：
  - 批注：**在任意互联介质上实现低延迟传输**（Low latency transfer of any interconnect）。

---

### Slide 48 · NVIDIA Dynamo：大规模分布式推理模块化架构

![Slide 48：NVIDIA Dynamo 全栈模块化系统架构图](/assets/slides/lec24-disaggregated-pd/slide-48.jpg)

- **副标题**：模块化设计，各组件可独立扩展且保持极致高效（Modular design, independently scalable yet highly efficient）。
- **全栈组件层级详解**（从上至下、从左至右）：
  1. **入口与接口层**：`User Requests` 进入 **API Server**（兼容 OpenAI API、Llama Stack API 等主流协议，Compatible With OpenAI API, Llama Stack API, and More）。
  2. **智能路由与控制平面**：
     - **Smart Router**（智能路由器）：执行**KV Cache 感知路由，并配备专用 KV Cache 插入与淘汰算法**（KV Cache-Aware Routing With Specialized KV Cache Insertion and Eviction Algorithms），将请求定向派发至命中前缀缓存或负载均衡的 Worker；
     - **Planner**（左侧弹性规划器）：根据实时负载指标执行**实时性能调优**（Real-Time Performance Tuning），动态调整 Prefill 与 Decode 引擎的副本数量（$X$ 与 $Y$）；
     - **Event Plane**（右侧事件平面）：负责**在 Dynamo 各组件之间高速传递遥测与监控指标**（Metric Transfer Across Dynamo Components）。
  3. **分离式执行层（Disaggregated Serving）**：
     - 左侧 **Prefill Worker**（多副本）：内部包含 `Prefill Engine` 与 `Distributed KV Cache`；
     - 右侧 **Decode Worker**（多副本）：内部包含 `Decode Engine` 与 `Distributed KV Cache`。
  4. **传输与分层卸载底座**：
     - 底部 **NVIDIA Inference Transfer Engine (NIXL)**：提供**低延迟、底层互联无关的多节点数据传输**（Low-Latency Interconnect-Agnostic Multi-Node Data Transfer），统一抽象 NVLink、InfiniBand、RoCE、以太网与存储总线；
     - 右下 **KV Cache Manager**：负责 **KV Cache 卸载管理**（KV Cache Offloading），可将冷/温 KV Cache 经 NIXL 异步卸载或回捞至外部**对象存储**（Object Storage）与**主机内存**（Host Memory）。

---

### Slide 49 · Dynamo 源码剖析：Decode Worker 委托 Prefill 执行

![Slide 49：Dynamo v0.4.1 中 Decode Worker 通过 NIXL 委托 Prefill 的源码详解](/assets/slides/lec24-disaggregated-pd/slide-49.jpg)

- **源码定位**：`components/backends/vllm/src/dynamo/vllm/handlers.py @ v0.4.1 · lines 113–165`
- **核心概念**：预填充到解码的请求交接（Concept: prefill → decode handoff）。

```python
async def generate(self, request):
    ...
    if self.can_prefill:
        # Create a copy for prefill with specific modifications
        prefill_sampling_params = deepcopy(sampling_params)          # (1)
        ...
        prefill_sampling_params.extra_args["kv_transfer_params"] = {
            "do_remote_decode": True,
        }
        prefill_sampling_params.max_tokens = 1
        ...
        if self.prefill_worker_client is not None:
            prefill_response = await anext(                          # (2)
                await self.prefill_worker_client.round_robin(prefill_request)
            )
            ...
            sampling_params.extra_args[                              # (3)
                "kv_transfer_params"
            ] = prefill_response.kv_transfer_params

    async for tok in self.generate_tokens(prompt, sampling_params, request_id):  # (4)
        yield tok
```

- **右侧执行流程逐点解析**：
  - **控制流与数据流分离**：请求实际上**首先到达 Decode Worker**；如果检测到存在可用的 Prefill Worker（`can_prefill` 为真），Decode Worker 便主动发起远程调用委托预填充。但底层 **KV Cache 数据依然严格沿 P → D 方向流动**（The request reaches the decode worker first; if a prefill worker is up (`can_prefill`), it calls one. KV still flows P → D）。
  - **步骤 ①**：构造一份专用于 Prefill 的采样参数深拷贝——将 `max_tokens` 设为 `1`（生成首个 Token 后即停止），并设置 `"do_remote_decode": True`，指示 Prefill Worker 为远端解码节点保留 KV Cache 显存块。
  - **步骤 ②**：通过轮询客户端将 `prefill_request` 发往 Prefill Worker。注意返回的 `prefill_response` 中只包含 **KV 显存块的物理地址元数据**（where the KV blocks are），而非庞大的 KV Cache 数据本体。
  - **步骤 ③**：将返回结果中的 `kv_transfer_params`（即 KV 块位置元数据）附加到当前解码请求的 `sampling_params` 上。
  - **步骤 ④**：本节点的 vLLM 引擎执行 `generate_tokens`，内部通过 **NIXL** 直接执行 **GPU-to-GPU** 零拷贝高速拉取远端 KV 块，随后立即接续自回归解码并流式 `yield` 输出 Token。

---

### Slide 50 · Dynamo 源码剖析：SLA Planner 在线动态求解 $X$ 与 $Y$

![Slide 50：Dynamo v0.4.1 中 SLA Planner 在线计算 Prefill 与 Decode 引擎数的公式与源码](/assets/slides/lec24-disaggregated-pd/slide-50.jpg)

- **源码定位**：`components/planner/src/dynamo/planner/utils/planner_core.py @ v0.4.1 · lines 266–297`
- **核心概念**：在线周期性重算 $X$ 与 $Y$ 引擎数量（Concept: $X, Y$ counts re-solved online）。
- **引擎数量计算公式**：
  $$X\text{（Prefill 引擎数）} = \left\lceil \frac{\text{输入速率（input tokens/s）}}{\text{单 GPU Prefill 吞吐（prefill tokens/s per GPU）} \times \text{单引擎 GPU 数（GPUs per engine）}} \right\rceil$$
  $$Y\text{（Decode 引擎数）} = \left\lceil \frac{\text{输出速率（output tokens/s）}}{\text{满足 TPOT 目标的单 GPU Decode 吞吐} \times \text{单引擎 GPU 数（GPUs per engine）}} \right\rceil$$
  - **注记说明**：一个引擎（`engine`）对应一份完整模型副本（例如 `TP = 4` 时每个引擎占用 `4 GPUs`）；在 `v0.4.1` 版本中，$X$ 的计算尚未显式纳入 TTFT 延迟目标，而是确保 Prefill 算力能够及时消化输入的 Token 到达负载（`X has no TTFT target in v0.4.1: it just keeps up with input load`）。

```python
next_num_p = math.ceil(
    pred_prefill_load_per_gpu
    / self.prefill_interpolator.interpolate_thpt_per_gpu(next_isl)
    / self.args.prefill_engine_num_gpu
)
...
next_num_d = math.ceil(
    next_num_req
    * next_osl
    / self.args.adjustment_interval
    / pred_decode_thpt_per_gpu
    / self.args.decode_engine_num_gpu
)
```

- **右侧关键变量与实现注记**：
  - `pred_prefill_load_per_gpu`：尽管变量名带有 `per_gpu` 后缀，其实际语义近似等于**所有 Prefill Worker 的总输入 Token 速率**（input tokens/s of all prefill workers, despite the name）。
  - `next_num_req` / `next_isl` / `next_osl`：分别表示对下一个调度窗口 `adjustment_interval`（默认 `180 s`）内预测的请求总数、平均输入长度与平均输出长度。
  - 单 GPU 吞吐量通过**离线性能剖析**（offline profiling）预先标定并插值查表；其中 Decode 阶段选取的是**仍能满足目标 TPOT 约束的最高单卡吞吐率**（decode takes the highest one that still meets TPOT）。

---

### Slide 51 · Mooncake：以 KVCache 为中心的分离式架构

![Slide 51：月之暗面与清华大学联合研发的 Mooncake 架构与 Kimi 生产落地成果](/assets/slides/lec24-disaggregated-pd/slide-51.jpg)

- **背景与来源**：Kimi 大模型的底层在线推理服务平台，由 **月之暗面（Moonshot AI）** 与 **清华大学 KVCache.AI 团队** 联合打造（开源地址：`github.com/kvcache-ai/Mooncake`，专题详解见 [Lecture 28：Mooncake 与 KTransformers](../lec28-mooncake-ktransformers/)）。
- **左侧三大核心特征**：
  1. 以分布式 KVCache 存储池为核心构建的 Prefill-Decode 分离架构（P/D disaggregation architecture centered around the distributed KVCache pool）；
  2. **以存换算**（Trading more storage for less compute）——通过大规模复用跨请求、跨节点的历史 KVCache，将 Kimi 线上服务的有效吞吐量提升了 **75%**；
  3. 严格满足在线服务的 **SLO 保障**（Meet SLO guarantee）。
- **右侧系统架构图解析**：
  - **最左侧——以 KVCache 为中心的全局协调器（KVCache-centric Conductor）**，内部包含三个协同调度模块：
    - **缓存感知预填充调度器**（Cache-aware Prefill Scheduler）→ 指向顶部蓝色虚线框的 **Prefill Pool**；
    - **KVCache 均衡调度器**（KVCache Balance Scheduler）→ 指向中部绿色虚线框的 **KVCache Pool**；
    - **负载均衡解码调度器**（Load-balance Decoding Scheduler）→ 指向底部橙色虚线框的 **Decoding Pool**。
  - **顶部——Prefill Pool（预填充池）**：由多个 `Prefill Instance` 组成，实例间支持 `PP/SP` 流水线/序列并行；每个实例的 `GPU/VRAM` 内运行 `Local Chunked Prefill Scheduler`（本地分块预填充调度器）与 `Paged KVCache`。
  - **中部——KVCache Pool（分布式 KVCache 池）**：充分利用集群各节点的闲置 `CPU/DRAM/SSD` 资源构建统一分布式缓存池，各节点通过高速 **RDMA** 互联网络执行 **跨节点 KVCache 传输**（Inter-node KVCache Transfer）。
  - **底部——Decoding Pool（解码池）**：由多个 `Decoding Instance` 组成，各自通过 `GPU/VRAM` 中的 `Paged KVCache` 与 `Local Scheduler` 从分布式池拉取所需缓存块并高效完成解码。

---

### Slide 52 · 极速传输引擎：Mooncake Transfer Engine

![Slide 52：Mooncake Transfer Engine 分层架构与 RoCE RDMA 实测延迟带宽数据](/assets/slides/lec24-disaggregated-pd/slide-52.jpg)

- **左上——核心特性（Key features）**：
  - **拓扑感知路径选择**（Topology-aware path selection）：自动感知 PCIe/NVLink/NUMA/NIC 物理拓扑并优选最短无拥塞路径；
  - **多网卡池化**（Multi-NIC pooling）：聚合多张高速 RDMA 网卡并发打满链路带宽；
  - **多协议统一接口**（Supports multiple protocols and provides unified interfaces）；
  - **多语言 API 支持**（Multi-language APIs）。
- **右上——Mooncake Transfer Engine 三层软件栈架构**：
  - **语言绑定层**：`C/C++ APIs`、`Python APIs`、`Go APIs`、`Rust APIs`；
  - **批量传输抽象层**：`Batch Transfer Interface`（统一异步批量读写接口）；
  - **底层传输协议层**：`RDMA Transport`（支持 `RoCE`、`IB`、`eRDMA`）、`TCP Transport`、`CXL/SHM Transport`、`NVMe-of Transport` 以及研发中的 `libfabric Transport [WIP]`。
- **左下——传输延迟对比实测曲线**（横轴为 `Cache Size (GB)` 0–100 GB，纵轴为 `Latency (s)` 0–4+ s，对比蓝色 `Transfer Engine`、橙色 `TCP` 与绿色 `Gloo`）：
  - **左图（`4 × 200 Gbps NICs`）**：在 40 GB 缓存规模虚线处，Transfer Engine 比 TCP 快 **2.4x**，比 Gloo 快 **7.5x**；
  - **右图（`8 × 400 Gbps NICs`）**：在 40 GB 缓存规模虚线处，Transfer Engine 比 TCP 快 **4.6x**，比 Gloo 快 **16.2x**，100 GB 传输仍可保持在亚秒级。
- **右下——RDMA 实测极速吞吐（Lightning fast over RDMA）**：
  - 测试对象：**40 GB KVCache**（对应 **128k tokens** 上下文的 **LLaMA3-70B** 模型）；
  - **87 GB/s**（基于 `4 × 200 Gbps` RoCE 网络）；
  - **190 GB/s**（基于 `8 × 400 Gbps` RoCE 网络）。
- **底部论文引用**：*Mooncake: Trading More Storage for Less Computation*. Qin et al., FAST 2025。

---

### Slide 53 · 课程总结

![Slide 53：本讲核心要点总结](/assets/slides/lec24-disaggregated-pd/slide-53.jpg)

- **架构范式演进**：从连续批处理迈向 Prefill-Decode 分离架构（From continuous batching to disaggregation）。
- **优化目标升级**：从原始吞吐量迈向 SLO 约束下的有效吞吐量（From Throughput to Goodput）。
- **核心结论**：PD 分离架构是优化在线 LLM 服务 Goodput 的高效手段（Disaggregation is effective to optimize goodput!）。
- **实测收益**：相比传统混布引擎，PD 分离架构可实现 **2.0x – 4.48x** 的单 GPU 有效吞吐量提升（Disaggregation achieves 2.0x - 4.48x）。
