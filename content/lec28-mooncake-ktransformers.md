本讲由清华大学计算机系长聘副教授、KVCache.AI 发起人张明星（Mingxing Zhang）主讲，主题为 **异构硬件上的大语言模型推理与微调服务**（LLM Serving on Heterogeneous Hardware）。课程围绕 KVCache.AI 开源生态的两大核心系统——**Mooncake** 与 **KTransformers**——系统阐述云端大规模集群与本地消费级工作站上的异构推理和微调架构：前半部分解析 Prefill/Decode 负载差异、集群级以 KVCache 为中心的分离式架构（Mooncake Store 与 Transfer Engine）及其与 SGLang、vLLM、NVIDIA Dynamo 及强化学习检查点引擎的集成；后半部分针对稀疏混合专家模型（MoE）的参数容量与算术强度特征，剖析 KTransformers 的 CPU/GPU 异构卸载策略、Intel AMX 分块 GEMM 内核、CUDA Graph、NUMA 感知张量并行与 Expert Deferral 并发机制，并完整给出基于 LLaMA-Factory 的本地超大规模模型 LoRA 微调与基于 SGLang 的异构推理部署实战教程。

## 一、背景与异构硬件 LLM 服务动机（Slide 01–09）

### Slide 01 · 主题封面：异构硬件上的 LLM 服务

![Slide 01：异构硬件上的 LLM 服务课程封面](/assets/slides/lec28-mooncake-ktransformers/slide-01.jpg)

- **课程与演讲主标题**：异构硬件上的大语言模型服务（LLM Serving on Heterogeneous Hardware）
- **主讲人**：张明星（Mingxing Zhang）@ **KVCache.AI**
- **机构标识**：清华大学（Tsinghua University）
- **开源组织主页**：<https://github.com/kvcache-ai>
- **底部核心开源项目标识**：
  - **Mooncake**：面向大规模集群的以 KVCache 为中心的分离式推理与存储平台；
  - **KTransformers**：面向本地与多卡 CPU/GPU 协同的异构推理与微调框架；
  - **TrEnv-X**：KVCache.AI 生态下的相关训练/推理基础设施项目。

---

### Slide 02 · 背景：大语言模型（LLMs）的广泛应用

![Slide 02：大语言模型在工业界与学术界的四大典型应用场景](/assets/slides/lec28-mooncake-ktransformers/slide-02.jpg)

- **页面标题**：背景：大语言模型（Background: Large Language Models (LLMs)）
- **核心陈述**：大语言模型（LLMs）已在工业界得到广泛应用，并在学术界引发深入研究（Large Language Models (LLMs) are widely applied in industry and researched in academia.）。
- **四大典型应用场景图示**：
  1. **知识问答**（Knowledge Q&A）：以多轮对话客服与智能问答机器人界面示意，根据用户查询即时检索并生成专业解答（如信用卡推荐对话）。
  2. **内容创作**（Content Creation）：展示 AI 平面设计与多媒体创作工具生态（AI Graphic Design Tools），包括 Canva、Adobe Creative Cloud Express、Desygner、PicsArt、Snappa、BeFunky、Photopea、Pixlr。
  3. **代码生成**（Code Generation）：展示 GitHub Copilot 与 OpenAI Codex 的工作流——利用互联网公开代码与文本训练模型，在编辑器中读取私有代码上下文，向用户提供实时代码补全建议并迭代改进。
  4. **办公助手**（Office Assistant）：以智能助理机器人与笔记本电脑协作的插画示意文档处理、数据分析与日常办公自动化。

---

### Slide 03 · 在线模型即服务（MaaS）系统的挑战：更强智能的驱动因素

![Slide 03：长输入 Kimi 与长输出 DeepSeek V3/R1 带来的爆发式增长](/assets/slides/lec28-mooncake-ktransformers/slide-03.jpg)

- **页面标题**：在线模型即服务系统的挑战（Challenge of Online Model as a Service System）
- **核心公式**：
  $$\text{更多数据 (More Data)} + \text{更大模型 (Larger Model)} + \underline{\text{更长上下文 (Longer Context)}} = \text{更高智能 (Higher Intelligence)}$$
  （页面中特别将 **Longer Context** 加粗斜体并加下划线，配以微笑表情，强调上下文长度扩展对模型智能跃升的关键作用。）
- **两大里程碑案例与增长曲线**：
  - **左图（长输入代表 · Moonshot AI Kimi）**：
    - 数据来源：SimilarWeb（2024 年 2 月至 2024 年 7 月访问量趋势，纵轴 0 至 30.00M）。
    - Kimi（深蓝折线，末端标注 K 图标）从 2024 年 2 月约 2.5M 迅猛攀升，于 5 月反超其他同类产品，至 7 月逼近 25M。
    - 底部说明：**长输入**（Long input）：月之暗面（Moonshot AI）的 Kimi 于 2024 年 3 月率先支持 200 万汉字超长文本输入，成为中国广受认可的国民级 AI 应用。
  - **右图（长输出代表 · DeepSeek V3/R1）**：
    - 图标为 GitHub Star History（2023 年至 2025 年初，纵轴 0 至 60.0k+ Stars），对比仓库包括 `deepseek-ai/DeepSeek-V3`、`deepseek-ai/DeepSeek-R1`、`meta-llama/llama`、`meta-llama/llama3`、`QwenLM/Qwen2.5`、`openai/openai-cookbook`、`THUDM/ChatGLM-6B`。
    - 2025 年初，DeepSeek-V3（红线）与 DeepSeek-R1（蓝线）呈近乎垂直的陡峭飙升，迅速突破 60k–70k Stars，远超此前主流开源仓库增速。
    - 底部说明：**长输出**（Long output）：DeepSeek 于 2024 年 12 月发布 V3/R1，凭借深度推理与长思维链输出成为全球广受认可的现象级应用。

---

### Slide 04 · 在线 MaaS 系统的现实痛点：更高的服务负载与过载

![Slide 04：Kimi 频繁宕机与 DeepSeek 服务器繁忙限流的真实线上困境](/assets/slides/lec28-mooncake-ktransformers/slide-04.jpg)

- **页面标题**：在线模型即服务系统的挑战（Challenge of Online Model as a Service System）
- **核心矛盾公式**（微笑变为哭脸，文字转为红色警示）：
  $$\text{更多数据 (More Data)} + \text{更大模型 (Larger Model)} + \underline{\text{更长上下文 (Longer Context)}} = \text{更高的服务负载 (Higher Service Loads)}$$
- **两大现象级应用遭遇的系统瓶颈标注**：
  - **左图（Kimi 流量激增阶段）**：箭头指向 2024 年 2–3 月流量起飞拐点，红色标注 **“即使我们多次对推理集群进行水平扩容，服务仍频繁宕机（Frequent out of service even though we scaling out the inference cluster for several times）”**。
  - **右图（DeepSeek-R1 爆火阶段）**：上方叠加真实的 DeepSeek 界面报错截图——**“已深度思考（用时 0 秒）”** 与 **“服务器繁忙，请稍后再试。”**，箭头指向 2025 年初陡增曲线，红色标注 **“大量请求被限流（A lot of throttling）”**。
- **底部文字保留**：与 Slide 03 相同，对比长输入（Kimi 200 万字上下文）与长输出（DeepSeek V3/R1）两类重负载场景如何将传统同构推理系统推至极限。

---

### Slide 05 · 报告目录（Content）

![Slide 05：本次课程的四大核心章节目录](/assets/slides/lec28-mooncake-ktransformers/slide-05.jpg)

本讲内容分为四个部分：

1. **异构 LLM 服务的动机**（Motivation for Heterogeneous LLM Serving）
2. **Mooncake 的核心技术**（Core Technologies of Mooncake）
3. **KTransformers 的核心技术**（Core Technologies of KTransformers）
4. **实践教程：在本地微调并与你的定制模型对话**（Tutorial: Fine-Tune and Chat with Your Customized Model Locally）

---

### Slide 06 · 第一部分封面：异构 LLM 服务的动机与硬件规格对比

![Slide 06：H800、H20 与 Xeon SPR CPU 内存平台的规格及性价比维度对比](/assets/slides/lec28-mooncake-ktransformers/slide-06.jpg)

- **章节标题**：**1 异构 LLM 服务的动机**（1 Motivation for Heterogeneous LLM Serving）
- **顶部免责提示**：`!!! The price numbers are not accurate, just a demonstration!`（价格数字并非精确市场报价，仅用于量级演示！）
- **三类典型硬件规格与核心优势对比表**：

| 对比维度 | H800 | H20 | Xeon SPR + 8 × DDR5-4800 |
| :--- | :--- | :--- | :--- |
| **硬件规格（Hardware Spec）** | 80 GB VRAM，3.3 TB/s 显存带宽<br>约 1 PFLOPS 算力<br>价格 > \$10,000 | 96 GB VRAM，4 TB/s 显存带宽<br>约 200 TFLOPS 算力<br>价格约 \$50,000 | 8 × 64 GB DRAM（共 512 GB），8 × 40 GB/s 带宽<br>< 20 TFLOPS 算力<br>价格约 ¥60,000 |
| **最擅长维度（Best for）** | 全能型，尤其是 **单位成本算力**（TFLOPS/\$） | **单位成本带宽**（Bandwidth/\$） | **单位成本容量**（Capacity/\$） |

> 注：幻灯片原图在演示数字中标注 H800 为 `> $10,000`、H20 为 `~ $50,000`（原片左上角明确提示价格仅作示意；在真实市场环境中，H20 单价通常显著低于 H800，因此在单位价格带宽 Bandwidth/\$ 上更具优势）。表格上方配有 GPU 模块与 DDR5 内存条实物图。

---

### Slide 07 · LLM 推理机制：Prefill 与 Decode 两阶段特征

![Slide 07：LLM 自回归推理的 Prefill 与 Decode 阶段及 TTFT/TBT 指标示意图](/assets/slides/lec28-mooncake-ktransformers/slide-07.jpg)

- **页面标题**：大语言模型推理（LLM Inference）
- **两阶段流水线图示**（以用户输入 `"What day is it today?"` 生成 `"Today is Friday END"` 为例）：
  1. **预填充阶段（Prefill）**：
     - **LLM Iteration 1**（绿色框）：一次性并行接收用户的全部提示词 `"What day is it today?"`，计算所有输入 token 的注意力并生成首个输出 token `"Today"`，同时产出初始的 **KV Cache**。
     - **核心延迟指标**：**首字延迟**（Time To First Token, **TTFT**），对应从收到请求到产出第一个 token 的耗时（底部紫色双向箭头标注）。
  2. **解码阶段（Decode）**：
     - **LLM Iteration 2**（粉色框）：读取前一轮生成的 **KV Cache**（紫色圆柱）和刚生成的 token `"Today"`（黄色框），产出 `"is"` 并追加更新 KV Cache；
     - **LLM Iteration 3**：读取更新后的 **KV Cache** 与 `"is"`，产出 `"Friday"` 并更新 KV Cache；
     - **LLM Iteration 4**：读取更新后的 **KV Cache** 与 `"Friday"`，产出结束符 `"END"`，推理终止。
     - **核心延迟指标**：**字间延迟**（Time Between Tokens, **TBT**），对应自回归阶段每生成一个新 token 所需的时间间隔（底部三段连续紫色双向箭头分别标注 Iteration 2、3、4 的耗时）。

---

### Slide 08 · LLM 推理优化：前缀缓存（Prefix Caching）

![Slide 08：相同前缀请求之间复用 KV Cache 以避免重复计算的示意图](/assets/slides/lec28-mooncake-ktransformers/slide-08.jpg)

- **页面标题**：LLM 推理：前缀缓存（LLM Inference: Prefix Caching）
- **核心要点**：具有相同前缀（prefix）的请求之间可以共享 **KVCache**，从而大幅减少重复计算（KVCache can be shared across requests with the same prefix, reducing computation）。
- **双请求对比图示**：
  - **左侧：请求 I 的预填充**（Prefill for Request I）
    - 输入序列：`"What day is it today"`（共 5 个 token：`What`、`day`、`is`、`it`、`today`）。
    - 系统必须完整计算这 5 个 token 对应的 KV 状态并存入缓存圆柱中。
    - 底部标注：**（计算了 5 个 token）**（5 tokens computed）。
  - **中间箭头**：**KVCache 复用**（KVCache Reuse）。
  - **右侧：请求 II 的预填充**（Prefill for Request II）
    - 输入序列：`"What day is it tomorrow"`。
    - 前 4 个 token（`What`、`day`、`is`、`it`）与请求 I 完全一致（图示中以虚线边框和绿色阴影标识），直接命中并复用已有 KVCache，无需重新计算；仅需为最后一个新增词 `tomorrow` 执行前向计算并追加对应 KV 条目。
    - 底部标注：**（仅计算了 1 个 token）**（1 token computed）。

---

### Slide 09 · 不同硬件各擅胜场：按负载维度匹配异构资源

![Slide 09：将 H800、H20 与 Xeon CPU DRAM 分别匹配至 Prefill、Decode 与 KVCache 角色](/assets/slides/lec28-mooncake-ktransformers/slide-09.jpg)

- **页面标题**：不同硬件擅长不同维度（Different Hardware are Good at Different Dimension）
- **核心映射结论**（在 Slide 06 硬件表格基础上，用红、蓝、绿三个圆角框明确标出各硬件在 LLM 服务中的最优定位）：
  1. **H800（红色边框）——专为 Prefill 而生（For Prefill!）**
     - 规格：80 GB VRAM，3.3 TB/s，约 1 PFLOPS，> \$10,000；
     - 定位：全能型，尤其具备极高的 **TFLOPS/\$**，契合计算密集型（Compute-bound）的 Prefill 阶段。
  2. **H20（蓝色边框）——专为 Decode 而生（For Decode!）**
     - 规格：96 GB VRAM，4 TB/s，约 200 TFLOPS，约 \$50,000；
     - 定位：高显存带宽与大容量显存带来突出的 **Bandwidth/\$**，契合访存密集型（Memory-bandwidth-bound）的 Decode 阶段。
  3. **Xeon SPR + 8 × DDR5-4800（绿色边框）——专为 KVCache 而生（For KVCache!）**
     - 规格：8 × 64 GB DRAM，8 × 40 GB/s，< 20 TFLOPS，约 ¥60,000；
     - 定位：极致的 **Capacity/\$**，最适合作为海量可复用 KVCache 的分布式内存存储池。
- **右下角提示**：`!!! The price numbers are not accurate, just a demonstration!`（价格数字并非精确值，仅作演示用途！）

---

## 二、Mooncake 核心技术：以 KVCache 为中心的分离式架构（Slide 10–31）

### Slide 10 · 第二部分封面：Mooncake 核心技术全景图

![Slide 10：Mooncake 全栈软件架构与训练/推理生态集成全景图](/assets/slides/lec28-mooncake-ktransformers/slide-10.jpg)

- **章节标题**：**2 Mooncake 的核心技术**（2 Core Technologies of Mooncake）
- **右侧项目定位**：**Mooncake** —— 一种以 KVCache 为中心的分离式大语言模型服务架构（A KVCache-centric Disaggregated Architecture for LLM Serving）。
- **左侧全栈架构图**（自顶向下分为四层）：
  1. **训练/推理工作流层**（Train/Inference Workflow）：
     - 左侧训练/权重分发流：集成 **Checkpoint Engine** 与 **NVIDIA NIXL**（负责模型分发、检查点保存、数据传输与权重热更新）；
     - 右侧推理服务流：集成 **SGLang (SGL)**、**vLLM**、**NVIDIA Dynamo**、**RTP-LLM**、**LMCache**、**LMDeploy**、**Chitu**、**TensorRT-LLM**、**xLLM**（负责 P/D 分离与 KVCache 共享）。
  2. **核心服务模块层**（绿色框）：
     - **Mooncake P2P**（面向点对点权重与缓存同步）；
     - **Mooncake EP Backend**（面向 MoE 专家并行通信后端）；
     - **Mooncake Store**（面向分布式多级 KVCache 存储池）。
  3. **Mooncake 传输引擎层**（Mooncake Transfer Engine, TE，红色虚线框高亮）：
     - 多语言绑定：**C/C++ APIs**、**Python APIs**、**Go APIs**、**Rust APIs**；
     - 统一抽象：**批量传输接口**（Batch Transfer Interface，零拷贝、张量/KVCache 感知）；
     - 多协议传输实现：**RDMA Transport**（支持 RoCE、IB、eRDMA）、**TCP Transport**、**CXL/SHM/NVMe-oF Transport**、**MultiNode NVLink Transport**、**Ascend HIXL Transport**；
     - 底层支撑：**自动发现**（Auto Discover）与 **容错机制**（Fault Tolerance）。
  4. **异构硬件与互联拓扑层**：
     - 节点内与跨节点涵盖 DRAM、CPU、Non-volatile memory (NVM)、VRAM、GPU（NVLink 互联）、PCIe、RDMA NIC、NVMe SSD（经由 RDMA、TCP、NVMe-oF 互联）；
     - 广泛适配多厂商芯片生态：**NVIDIA**、**AMD**、**平头哥**、**摩尔线程（Moore Threads）**、**昇腾（Ascend）**。

---

### Slide 11 · Mooncake 总体架构：以 KVCache 为中心的分离式推理平台

![Slide 11：Mooncake 以 KVCache 为中心的 Conductor 调度器与 P/D 分离池化架构图](/assets/slides/lec28-mooncake-ktransformers/slide-11.jpg)

- **页面标题**：Mooncake：以 KVCache 为中心的分离式 LLM 服务架构（Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving）
- **左侧核心亮点**（由 **Moonshot AI + KVCache.AI @ Tsinghua** 联合研发）：
  - **Kimi 的在线推理服务平台**（The serving platform of Kimi）。
  1. **以分布式 KVCache 池为核心的 P/D 分离架构**（P/D disaggregation architecture centered around the distributed KVCache pool）；
  2. **以存代算！将 Kimi 线上吞吐量提升 75%**（Trading more storage of less compute! Increase the throughput of Kimi by 75%）；
  3. **严格满足 SLO 延迟保障**（Meet SLO guarantee）。
- **底部参考链接**：
  - GitHub 仓库：<https://github.com/kvcache-ai/Mooncake>
  - 技术博客：`Mooncake (1): 在月之暗面做月饼，Kimi 以 KVCache 为中心的分离式推理架构`
- **右侧系统架构图解析**：
  - **全局控制面——KVCache 中心调度器**（KVCache-centric Conductor），包含三大协同调度器：
    1. **缓存感知 Prefill 调度器**（Cache-aware Prefill Scheduler）：指向顶部的 **Prefill Pool**，优先将请求路由至已命中最长前缀缓存且负载适宜的 Prefill 实例；
    2. **KVCache 均衡调度器**（KVCache Balance Scheduler）：指向中部的 **KVCache Pool**，负责跨节点缓存副本调度与热度均衡；
    3. **负载均衡 Decoding 调度器**（Load-balance Decoding Scheduler）：指向底部的 **Decoding Pool**，保障解码集群负载均衡与 TBT SLO。
  - **三层数据面资源池**：
    - **Prefill Pool**：由多个 Prefill Instance 组成，每个实例的 `GPU/VRAM` 内部运行 **本地分块预填充调度器**（Local Chunked Prefill Scheduler）与 **分页 KVCache**（Paged KVCache），超长上下文节点间通过 **PP/SP**（流水线并行/序列并行）协作；
    - **KVCache Pool**：聚合集群中所有 Prefill 与 Decoding 节点闲置的 `CPU/DRAM/SSD` 构成 **分布式 KVCache 池**（Distributed KVCache Pool），各节点通过 **RDMA** 互联网络执行 **跨节点 KVCache 传输**（Inter-node KVCache Transfer）；
    - **Decoding Pool**：由多个 Decoding Instance 组成，其 `GPU/VRAM` 通过 **本地调度器**（Local Scheduler）和 **Paged KVCache** 连续批处理执行自回归解码，并异步从分布式 KVCache 池拉取预填充生成的缓存块。

---

### Slide 12 · 旗舰应用场景：月之暗面 Kimi 与 Kimi K2 表现

![Slide 12：Kimi 产品界面、Nature 对 Kimi K2 的报道及 Agent 工具调用基准排名](/assets/slides/lec28-mooncake-ktransformers/slide-12.jpg)

- **页面标题**：Kimi @ Moonshot AI
- **左侧截图**：Kimi 对话应用界面，底部包含 `Researcher`（深度研究模式）与 `K2` 模型切换选项，主输入框为 `Ask Anything...`。
- **右上角媒体报道**：*Nature* 期刊新闻（作者 E. Gibney，2025 年），标题为 **“‘另一个 DeepSeek 时刻’：中国开源权重 AI 模型 Kimi K2”**（'Another DeepSeek moment': Chinese AI model Kimi K2 — As with DeepSeek's models, Kimi K2 is open-weight, making it free for researchers to download and build on.）。
- **右下角基准柱状图**：**$\tau^2$-Bench Telecom（智能体工具调用，Agentic Tool Use）** 评测结果，展示 Kimi K2 Thinking 跃居榜首（紫色箭头标示从 Kimi K2 0905 的 73% 跃升至 Kimi K2 Thinking 的 93%）：

| 模型名称 | $\tau^2$-Bench Telecom 得分 |
| :--- | :---: |
| **Kimi K2 Thinking** | **93%** |
| GPT-5 Codex (high) | 87% |
| MiniMax-M2 | 87% |
| GPT-5 (high) | 85% |
| Claude 4.5 Sonnet | 78% |
| Grok 4 | 75% |
| Kimi K2 0905 | 73% |
| Claude 4.1 Opus | 71% |
| GLM-4.6 | 71% |
| Apriel-v1.5-15B-Thinker | 68% |
| gpt-oss-120B (high) | 66% |
| Grok 4 Fast | 66% |
| Kimi K2 | 61% |

---

### Slide 13 · P&D 分离式推理的核心收益与执行流程

![Slide 13：P&D 分离式推理在 MFU-TBT 帕累托前沿的突破及四步执行流示意图](/assets/slides/lec28-mooncake-ktransformers/slide-13.jpg)

- **页面标题**：P&D 分离式推理（P&D Disaggregated Inference）
- **两大核心优势**：
  - **避免干扰**（Avoid interference）：消除混合批处理（mixed batch）中 Prefill 与 Decoding 相互抢占算力与显存带宽的干扰；
  - **提升 MFU**（Decouple resources and parallelism to improve MFU）：解耦两阶段的计算资源配置与并行策略，从而显著提升 **模型算力利用率**（Model Flops Utilization, MFU）。
- **左图：MFU vs. TBT 权衡坐标图**（横轴 MFU 越右越好 Better，纵轴 TBT 越上越差 Worse）：
  - **解码优先**（Decode prioritizing）：TBT 低，但 MFU 也很低；
  - **预填充优先**（Prefill prioritizing）：MFU 较高，但 TBT 严重恶化；
  - **分块预填充**（Chunked prefill [1]）：位于两者连线中段，折中权衡吞吐与延迟；
  - **P&D 分离**（P&D disaggregation，五角星标注）：突破原有虚线折中边界，向右下方移动，同时实现 **高 MFU** 与 **低 TBT**。
- **右图：分离式实例间的四步协作流水线**：
  - **Prefill Instance**（左侧节点）：
    - `(s1): KVCache Reuse`：通过 CPU 与 GPU 间的 **逐层加载与写回**（Layer-wise Load and Store）机制，将命中的 `Prefix KVCache` 从主机内存加载至 GPU 显存复用；
    - `s2: Incremental Prefill`：GPU 仅对未命中前缀的新增部分执行增量预填充，生成 `Incremental KVCache`，同时逐层异步写回 CPU 内存；
  - **跨节点传输**：
    - `s3: KVCache Transfer`：将完整的 `Prefix KVCache + Incremental KVCache` 经由高速网络从 Prefill 节点传输至 Decoding 节点的 CPU 内存，汇总为 `Full KVCache`；
  - **Decoding Instance**（右侧节点）：
    - `Async Load`：通过异步加载将 `Full KVCache` 从 CPU 搬运至 GPU 显存；
    - `s4: Decoding`：GPU 基于完整的 `Full KVCache` 专注执行低延迟自回归解码。
- **底部参考文献**：`[1] Agrawal et al. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve (OSDI'24)`

---

### Slide 14 · P&D 分离 vs. Chunked Prefill：更优的 SLO 控制能力

![Slide 14：Conversation 与 Tool Use 场景下 Mooncake 与 vLLM 变体的请求容量比 CDF 对比](/assets/slides/lec28-mooncake-ktransformers/slide-14.jpg)

- **页面标题**：P&D 分离对比分块预填充（P&D Disaggregation V.S. Chunked Prefill）
- **核心结论**：**更优的 SLO 延迟控制能力**（Better SLO control）。
- **实验对比曲线**（横轴为对数刻度的字间延迟 Time between Tokens (ms)，范围 100–1000 ms，标出三条 SLO 阈值线 Threshold I = 100 ms、Threshold II = 200 ms、Threshold III = 300 ms；纵轴为满足延迟要求的请求容量占比 Request Capacity Ratio (%)；对比系统为 `MoC`（Mooncake）、`vLLM`、`vLLM Prefix Caching`、`vLLM Chunked Prefill`）：
  - **(a) 对话场景（Conversation）**：
    - 在 100 ms（Threshold I）严格 SLO 下，MoC 曲线几乎达到 100%，相较最强基线提升 **+498%**；
    - 在 200 ms（Threshold II）下提升 **+157%**；
    - 在 300 ms（Threshold III）下提升 **+59%**。
  - **(b) 工具调用场景（Tool Use）**：
    - 在 100 ms（Threshold I）下，MoC 相较 `vLLM Prefix Caching` 提升 **+64%**（而 `vLLM Chunked Prefill` 因预填充块干扰解码，满足率不足 20%）；
    - 在 200 ms（Threshold II）下提升 **+42%**；
    - 在 300 ms（Threshold III）下提升 **+22%**。

---

### Slide 15 · P&D 分离已成为超大规模 MoE 服务的必然选择

![Slide 15：DeepSeek V3/R1 采用独立负载均衡与专家并行策略的 P/D 分离服务架构](/assets/slides/lec28-mooncake-ktransformers/slide-15.jpg)

- **页面标题**：P&D 分离成为必然（P&D Disaggregation Becomes a Necessary）
- **核心要点**：Prefill 与 Decode 阶段需要截然不同的并行策略，例如 **DeepSeek V3/R1**（Prefill and decode needs different parallelism strategy, e.g., DeepSeek V3/R1）。
- **架构图示**（源自知乎 `@DeepSeek` 官方架构图）：
  - 用户请求首先进入 **API Server**，由 **Prefill 负载均衡器**（Prefill Load Balancer）分发至多组 **Prefill Service** 实例（青色堆叠框），内部配备独立的 **专家并行负载均衡器**（Expert-Parallel Load Balancer）；
  - Prefill 完成后，请求上下文经由 **Decode 负载均衡器**（Decode Load Balancer）转交至多组 **Decode Service** 实例（粉色堆叠框），内部同样运行针对解码阶段定制的大规模 **Expert-Parallel Load Balancer**，并将生成的 token 流回传至 **API Server**；
  - 底部为 **外部 KVCache 存储（可选）**（External KVCache Storage (Optional)）：Prefill Service 与之双向读写（查询复用历史前缀、写入新生成的 KV 块），Decode Service 亦支持与外部存储交互以实现跨请求与跨集群缓存共享。

---

### Slide 16 · KVCache 缓存对存储系统带来的严峻挑战

![Slide 16：从 10B 模型到 PB 级可复用 KVCache 的容量量级星球对比示意图](/assets/slides/lec28-mooncake-ktransformers/slide-16.jpg)

- **页面标题**：KVCache 缓存给存储系统带来巨大挑战（KVCache Cache introduces High Challenges to Storage System）
- **核心定量分析**：
  - **单 token 缓存体积公式**：
    $$\text{每个 token 的 KVCache 大小} \propto 2 \times \text{layers} \times \text{hidden dimension} \approx \text{数十 KB}$$
  - **双维度压力**：KVCache 不仅 **总体容量极为庞大**，而且要求 **极高的传输带宽**，否则 GPU 将因等待 KV 数据加载而发生严重停顿（Not only the size of KVCache is large, it also requires high transfer bandwidth to avoid stall of GPU）。
- **天体尺寸类比图**（从左到右按体积量级递增展示存储需求爆炸）：
  1. **火星** — `10B+ 模型`：**GB 级**（GB）；
  2. **地球** — `100B+ 模型`：**数百 GB 级**（Hundreds of GB）；
  3. **土星** — `TB 级模型`：**TB 级**（TB）；
  4. **木星** — `TB 级模型的 KVCache`：**数十 TB 级**（tens of TB）；
  5. **太阳** — `可复用的全局 KVCache`：**数百 TB 至 PB 级**（Hundreds of TB ~ PB）。

---

### Slide 17 · KVCache 缓存范围选择：本地缓存还是全局缓存？

![Slide 17：不同业务场景下缓存命中率随缓存容量从 10^4 到 10^9 tokens 增长的曲线](/assets/slides/lec28-mooncake-ktransformers/slide-17.jpg)

- **页面标题**：KVCache 缓存：本地还是全局（KVCache Cache: Local or Global）
- **右侧核心结论**：
  - **缓存命中率随缓存容量增长呈正比提升**（Cache hit ratio grows proportional to the size of the cache）；
    - 不同应用场景具有不同的工作集特征与配置需求（Different scenarios has different settings）；
    - 总体而言，生产环境需要 **PB 级缓存容量**，远远超出单台物理服务器的内存上限（Overall, we need PB-level cache that exceeds to size of a single machine），因此必须构建跨机全局缓存池。
- **左侧实测曲线解析**（横轴为对数刻度的缓存容量 `Cache Capacity (tokens)`，范围 $10^4$ 至 $10^9$；纵轴为 `Cache Hit Rate`，范围 $0.0$ 至 $0.65+$；灰色竖直虚线标示单机本地缓存上限约 $3 \times 10^6$ tokens）：
  - 四类负载在单机上限处的命中率占其全局最大命中率的比例分别标注为：
    - **Tool&Agent**（橙色虚线）：单机仅能达到最大命中率的 **75% max**，全局上限接近 0.60；
    - **Synthetic**（绿色点划线）：单机仅能达到 **46% max**，全局上限超过 0.65；
    - **All（综合负载）**（红色点线）：单机仅能达到 **48% max**，全局上限约 0.54；
    - **Conversation**（蓝色实线）：单机仅能达到 **41% max**，全局上限约 0.40。
  - 这表明跨过单机容量边界进入分布式全局缓存后，各类工作负载的缓存命中率均获得成倍跃升。

---

### Slide 18 · Mooncake Store：分布式多层 KVCache 缓存池

![Slide 18：Mooncake Store 独立池化内存架构与核心设计原则](/assets/slides/lec28-mooncake-ktransformers/slide-18.jpg)

- **页面标题**：Mooncake Store：分布式多层 KVCache 缓存（Mooncake Store: Distributed Multi-layer KVCache Cache）
- **核心设计关键**：KVCache 缓存的关键在于 **大容量** 与 **高带宽**，必须充分利用如 **(GPUDirect) RDMA/Storage** 等高性能直连通道（Key of KVCache Cache: Large size and bandwidth. Utilize high performance connection like (GPUDirect) RDMA/Storage）。
- **右侧核心特性**（紫色大括号从左侧 Mooncake 架构图中框出中间的 `Distributed KVCache Pool` 与 `Inter-node KVCache Transfer` 层，并注明即将开源 `Will be open sourced soon!`）：
  - **池化内存作为 KVCache 缓存**（Pooled memory as KVCache cache）；
  - **独立于特定推理引擎**（Independent to specific inference engine），可无缝对接 vLLM、SGLang 等多种框架；
  - **针对多网卡（Multi-NIC）场景深度优化**（Optimized for multi-NIC scenario），充分聚合多张高速 RDMA 网卡的带宽。

---

### Slide 19 · Mooncake Store 的外部集成与分层架构

![Slide 19：Mooncake Store 向上对接推理/训练引擎、向下对接裸金属与第三方存储的四层集成图](/assets/slides/lec28-mooncake-ktransformers/slide-19.jpg)

- **页面标题**：Mooncake Store：外部集成（Mooncake Store: External Integration）
- **自顶向下的分层集成架构**：
  1. **推理/训练引擎层**（Inference Engine）：
     - 左侧：`vLLM` 及其他主流推理引擎（vLLM, and other inference engine）；
     - 右侧：`Megatron` 等分布式训练框架（Megatron, training）。
  2. **上层交互接口**：**零拷贝对象存取**（Zero-copy Object Put/Get）。
  3. **Mooncake Store 存储服务层**：
     - **托管存储模式**（Managed Store, master-slave）：含元数据主节点的中心化分布式缓存管理；
     - **点对点存储模式**（P2P Store, client-only）：去中心化纯客户端直连模式，适用于低延迟权重与检查点同步。
  4. **中层传输接口**：**Mooncake Store 批量传输 API**（Mooncake Store BatchTransfer API）。
  5. **底层传输核心**：**Mooncake Transfer Engine**，向下执行直接 **内存读写**（Memory Read/Write）。
  6. **底层存储资源层**（Storage Resource）：
     - **裸金属存储资源**（Bare-metal Storage Resource）：
       - **本地内存**（Local mem）：多 NUMA 节点本地 DRAM；
       - **远端内存**（Remote mem）：通过 **RDMA** 与 **CXL**（Compute Express Link）访问的跨机内存池；
       - **本地/远端 SSD**（(Remote) SSD）：通过 **NVMe over Fabrics (NVMe-oF)** 与本地 NVMe 接口访问的高速固态盘。
     - **第三方内存存储系统**（Third-party Memory Storage）：支持对接外部企业级分布式内存或对象存储集群。

---

### Slide 20 · 性能评估：有效请求容量（Effective Request Capacity）

![Slide 20：Mooncake 在 Conversation、Tool&Agent、Synthetic 三类负载上的有效请求容量对比](/assets/slides/lec28-mooncake-ktransformers/slide-20.jpg)

- **页面标题**：性能评估：有效请求容量（Evaluation: Effective Request Capacity）
- **指标定义**：**有效请求容量**（Effective request capacity）指满足给定延迟要求（SLO）的请求数量。
- **核心量化成果**：相较于原生 vLLM、开启前缀缓存的 vLLM（vLLM with prefix caching）以及开启分块预填充的 vLLM（vLLM with chunked prefill），Mooncake 将有效请求容量最高提升了 **498%**。
- **三组实验子图解析**（左上角紫色箭头标注 **Better**，即曲线越靠左上角性能越优；横轴为 TBT (ms)，三条虚线分别对应 Threshold I = 100 ms、Threshold II = 200 ms、Threshold III = 300 ms）：
  - **(a) 对话场景（Conversation）**：在 100 ms 阈值处用红圈重点标出 **+498%** 的跃升；200 ms 与 300 ms 阈值处分别提升 **+157%** 与 **+59%**。
  - **(b) 工具与智能体场景（Tool&Agent）**：在 100 ms、200 ms、300 ms 阈值处分别提升 **+64%**、**+42%** 与 **+22%**。
  - **(c) 合成负载场景（Synthetic）**：在 100 ms、200 ms、300 ms 阈值处分别提升 **+62%**、**+40%** 与 **+28%**。

---

### Slide 21 · 性能评估：GPU 计算成本节省

![Slide 21：全局缓存与本地缓存对比下 Prefill GPU 耗时与算力成本节省柱状图](/assets/slides/lec28-mooncake-ktransformers/slide-21.jpg)

- **页面标题**：性能评估：GPU 计算成本（Evaluation: GPU Computation Cost）
- **核心发现**：
  - **缓存命中率对比**：**全局缓存 > 本地缓存**（Cache hit rate: global cache > local cache）；
  - **算力节省**：总体可节省 **29% – 61%** 的 GPU 计算成本（Save 29% - 61% on GPU computation costs）。
- **柱状图详情**（纵轴为单请求平均 **Prefill GPU Time (s)**，越低越好；以 Mooncake 蓝色斜线柱为 1.00× 基准，标注其他三种系统相对 Mooncake 的耗时倍数）：

| 测试场景 | Mooncake（基准） | vLLM | vLLM Prefix Caching | vLLM Chunked Prefill |
| :--- | :---: | :---: | :---: | :---: |
| **Conversation** | ~1.06 s（1.00×） | **1.56×** | **1.43×** | **1.90×** |
| **Tool&Agent** | ~0.53 s（1.00×） | **2.12×** | **1.40×** | **2.68×** |
| **Synthetic** | ~0.73 s（1.00×） | **2.76×** | **2.59×** | **3.33×** |

---

### Slide 22 · Mooncake 开源历程、最佳论文荣誉与生态共建

![Slide 22：Mooncake 从 Kimi 爆火到 FAST 2025 Best Paper 及全行业生态演进时间轴](/assets/slides/lec28-mooncake-ktransformers/slide-22.jpg)

- **页面标题**：Mooncake —— 开源并与社区共建（Mooncake – Open Sourced and Build with the Community）
- **发展主线**：**从旗舰应用走向全行业采纳**（From flagship applications $\rightarrow$ To industry-wide adoption）
- **关键时间轴里程碑**：
  1. **2024 年 3 月**：Kimi 凭借长上下文能力爆火，采用 Mooncake 扛住激增流量（Kimi went viral for its long-context capabilities, using Mooncake to handle surging traffic）；
  2. **2024 年 6 月**：Mooncake 技术报告发布，引发业界广泛讨论（Mooncake tech report sparked wide industry discussion）；
  3. **2024 年 11 月**：Mooncake 正式开源，并被阿里巴巴与蚂蚁集团采纳（Mooncake open-sourced; adopted by Alibaba and Ant Finance）；
  4. **2025 年 2 月**：荣获 **USENIX FAST 2025 最佳论文奖**（Erik Riedel Best Paper Award）；
  5. **2025 年 GTC**：被用于 GTC 2025 主题演讲重点推出的分布式推理系统 **NVIDIA Dynamo**（Used in Dynamo, the distributed inference system highlighted at GTC 2025 Keynote，附图为黄仁勋演讲画面）。
- **左下角荣誉证书**：USENIX **Erik Riedel Best Paper Award** 奖状（2025 年 2 月 25 日颁发于第 23 届 USENIX FAST 会议），授予作者 Ruoyu Qin、Zheming Li、Weiran He、Jialei Cui、Feng Ren、Mingxing Zhang、Yongwei Wu、Weimin Zheng、Xinran Xu，论文题目为 *Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot*。
- **右下角开源生态伙伴**：`kvcache-ai/Mooncake` 由月之暗面与清华大学联合发起，并与众多大模型与基础设施厂商协同共建，展示标识包括：**Moonshot AI**、**清华 MADSys 实验室**、**华为（HUAWEI）**、**阿里云（Alibaba Cloud）**、**趋境科技（APPROACHING.AI）**、**九章云极（9#AI SOFT）**、**蚂蚁集团（ANT FINANCIAL）**、**火山引擎（VolcanoEngine）**、**面壁智能（MODELBEST）**、**金山云**、**NVIDIA** 等（and more ...）。

---

### Slide 23 · Mooncake 与顶级开源推理社区的深度采纳与合作

![Slide 23：vLLM、NVIDIA Dynamo 与 SGLang 集成并公开致谢 Mooncake 的社区截图](/assets/slides/lec28-mooncake-ktransformers/slide-23.jpg)

- **页面标题**：Mooncake —— 被其他著名社区采纳与合作（Mooncake – Adopted/Collaborated with Other Famous Communities）
- **三大顶级开源项目集成实证**：
  1. **vLLM**（左上，41.5K GitHub Stars 增长曲线）：
     - 最广泛使用的推理引擎之一，被各大云厂商采用；其分布式分离推理架构基于 Mooncake 构建；
     - 附 `v0.8.3` Release Notes 截图：**Cluster Scale Serving** —— `Support XpYd disaggregated prefill with MooncakeStore (#12957)`（高亮标注 `MooncakeStore`）。
  2. **NVIDIA Dynamo**（右上）：
     - 黄仁勋在 GTC 2025 Keynote 重点介绍（配发布会现场图 *Announcing NVIDIA Dynamo: Distributed Inference Serving Library*）；
     - 架构设计深受 Mooncake 启发，并在官方文档的 **Acknowledgement** 中明确致谢 `Mooncake`（提及跨 HBM、DDR、NVMe 内存层级的 KV Cache 卸载加速机制，与 vLLM、SGLang、DistServe、AIBrix、LMCache 并列）。
  3. **SGLang (SGL)**（底部）：
     - xAI 使用的推理引擎，广泛用于 DeepSeek V3/R1 线上推理；其分布式 P/D 分离架构由 SGLang 与 Mooncake 团队联合开发；
     - 附 LMSYS Org 官方推文截图：宣布 AMD、NVIDIA、Azure、Baseten、Novita AI、ByteDance、DataCrunch、Hyperbolic、Vultr、RunPod 等采用 SGLang 运行 DeepSeek V3/R1；另一条推文专项致谢 **MoonCake team**（Teng Ma、Shangming Cai、Xuchun Shang、Yuan Luo）及 Atlas Cloud（H100 集群支持）助力 SGLang 完整实现 PD Disaggregation 里程碑。

---

### Slide 24 · 构建高性能 KVCache 系统的三大支柱

![Slide 24：Mooncake 高性能分布式 KV 缓存存储的三大核心支柱三角图](/assets/slides/lec28-mooncake-ktransformers/slide-24.jpg)

- **页面标题**：KVCache 的关键（Key to KVCache）
- **核心三角架构图**（中心为 **Mooncake：高性能分布式 KV 缓存存储 / High-performance distributed KV cache storage**）：
  1. **顶角：传输快（Transfer Fast）**
     - **Mooncake 传输引擎**（Mooncake Transfer Engine）；
     - **端到端零拷贝**（End-to-end zero-copy）。
  2. **左下角：存得多（Store More）**
     - **弹性、共享、多层次 KV 缓存**（Elastic, Shared, and Multi-layer KV Cache）；
     - **专为 LLM 推理优化的内存分配器**（Memory Allocator Optimized for LLM Inference）。
  3. **右下角：易使用（Easy to Use）**
     - **丰富且开发者友好的 API**（Extensive and user-friendly APIs）。

---

### Slide 25 · 传输快：Mooncake Transfer Engine 架构与 RDMA 实测

![Slide 25：Mooncake Transfer Engine 多协议栈架构与 4×200G/8×400G RoCE 实测延迟对比](/assets/slides/lec28-mooncake-ktransformers/slide-25.jpg)

- **页面标题**：传输快：Mooncake 传输引擎（Transfer Fast: Mooncake Transfer Engine）
- **核心特性**（Key features）：
  - **拓扑感知的路径选择**（Topology-aware path selection）；
  - **多网卡池化聚合**（Multi-NIC pooling）；
  - **支持多种底层协议并提供统一接口**（Supports multiple protocols and provides unified interfaces）；
  - **多语言 API 支持**（Multi-language APIs）。
- **右上角引擎分层图**：
  - 语言绑定：`C/C++ APIs`、`Python APIs`、`Go APIs`、`Rust APIs`；
  - 统一层：`Batch Transfer Interface`；
  - 传输后端：`RDMA Transport`（RoCE / IB / eRDMA）、`TCP Transport`、`CXL/SHM Transport`、`NVMe-of Transport`、`libfabric Transport [WIP]`。
- **底部 RDMA 极速实测性能**（Lightening fast over RDMA，测试对象为 LLaMA3-70B 128K tokens 对应的 **40 GB KVCache**）：
  - **左图（4 × 200 Gbps RoCE 网卡）**：传输 40 GB KVCache 时，Mooncake Transfer Engine 实测带宽达 **87 GB/s**，延迟比 **TCP 快 2.4×**，比 **Gloo 快 7.5×**；
  - **右图（8 × 400 Gbps RoCE 网卡）**：传输 40 GB KVCache 时，实测带宽达 **190 GB/s**，延迟比 **TCP 快 4.6×**，比 **Gloo 快 16.2×**。

---

### Slide 26 · 存得多：弹性共享的多层次 KV 缓存

![Slide 26：多 SGLang 实例通过 Mooncake 共享前缀 KV Cache 的示意图与弹性扩缩容特性](/assets/slides/lec28-mooncake-ktransformers/slide-26.jpg)

- **页面标题**：存得多：弹性共享的多层 KV 缓存（Store More: Elastic Shared Multi-layer KV Cache）
- **三大核心特性**（Key features）：
  - **分布式 KV 缓存共享**（Distributed KV cache sharing）：**一处存储，全集群可用**（storing one and usable by all）；
  - **动态资源扩缩容**（Dynamic resource scaling）：支持动态添加和移除存储节点（例如具备 **500 GB 内存与 8 张 RDMA 网卡** 的存储节点可在 **80 秒内** 完成启动注册：`startup in <80s for 500GB memory and 8 RDMA NICs`）；
  - **多层次存储（开发中，WIP）**（Multi-layer storage (WIP)）：支持将冷缓存数据从内存（RAM）自动卸载至固态硬盘（SSD）。
- **右侧手绘风格共享示意图**：
  - 左侧 **SGLang instance** 处理请求 `"What day is it today?"`，将 `What`、`day`、`is`、`it`、`today`、`?` 六个 token 对应的 KV 块写入底部的 **Mooncake** 共享池；
  - 右侧另一台 **SGLang instance** 收到新请求 `"What day is it tomorrow?"`，直接通过 `shared KV cache` 通路从 Mooncake 拉取前四个 token（`What day is it`）的已缓存 KV 块，避免跨实例重复计算。

---

### Slide 27 · 易使用：丰富的 API 与 Hello World 示例

![Slide 27：Mooncake Store 的 Put/Get API 能力清单与 Python Hello World 代码示例](/assets/slides/lec28-mooncake-ktransformers/slide-27.jpg)

- **页面标题**：丰富的 API，简单易用（Extensive APIs, Easy to Use）
- **左侧核心接口能力**：
  - **Put/Get APIs**：
    - 单对象存取（Put/Get single object）；
    - 批量存取（Batch Put/Get）；
    - **（批量）零拷贝存取：官方推荐**（(Batch) Zero-copy Put/Get: recommended）；
    - （批量且零拷贝）分片/多段存取（(Batch and zero-copy) Put/Get from/into multi-parts）。
  - **可配置的 KV 缓存放置策略**（Configurable KV cache placement）：
    - 副本数配置（Replica number）；
    - 软固定缓存（With soft pin，防提前淘汰）；
    - 首选存储段（Preferred segment，控制数据亲和性）。
- **右侧 Python Hello World 完整示例**：

```python
from mooncake.store import MooncakeDistributedStore

# 1. Create store instance
store = MooncakeDistributedStore()

# 2. Setup with all required parameters
store.setup(
    "localhost",                    # Your node's address
    "http://localhost:8080/metadata",  # HTTP metadata server
    512*1024*1024,                  # 512MB segment size
    128*1024*1024,                  # 128MB local buffer
    "tcp",                          # Use TCP (RDMA for production)
    "",                             # Leave empty; Mooncake auto-discovers
    "localhost:50051"               # Master service
)

# 3. Store data
store.put("hello_key", b"Hello, Mooncake Store!")

# 4. Retrieve data
data = store.get("hello_key")
print(data.decode())  # Output: Hello, Mooncake Store!

# 5. Clean up
store.close()
```

---

### Slide 28 · 如何与 SGLang 集成？——HiCache 分层缓存架构

![Slide 28：SGLang HiCache 分层基数树架构与 Layer-first / Page-first 内存布局对比](/assets/slides/lec28-mooncake-ktransformers/slide-28.jpg)

- **页面标题**：如何与 SGLang 集成？——HiCache（How to Integrate with SGLang? - HiCache）
- **左侧架构图：HiCache（by Zhiqiang, et al.）**：
  - 外部请求进入 **请求队列**（Request Queue），由 **调度器**（Scheduler）调度：一方面向 **GPU 执行器**（GPU Executor）下发计算任务（Dispatch）并回收执行结果（Result）返回响应（Response）；另一方面对 **分层基数树**（HiRadixTree）发起查询与更新（Query / Update）。
  - **HiRadixTree** 以 `[Token_ids]` 为键索引多级存储中的元数据：`{GPU_indices, CPU_indices, hit_count, ...}`（绿色节点代表驻留 GPU，蓝色节点代表驻留主机内存/外部存储），并向 **缓存控制器**（Cache Controller）下发异步的 `Store / Load` 指令，接收 `Completion ACK` 完成确认。
  - **Cache Controller** 统一管理三层缓存介质：**GPU HBM**（绿色） $\leftrightarrow$ **CPU DRAM**（蓝色） $\leftrightarrow$ **External Storage**（粉色，即 Mooncake Store），由 GPU Executor 直接读写 GPU HBM。
- **右下角关键布局优化：页优先布局**（Page First Layout）：
  - **GPU 显存池采用层优先布局**（Layer-first GPU Memory Pool）：同一层的所有页面连续排列（`Layer 0: [A, B, ...]`、`Layer 1: [A, B, ...]`、`Layer 2: [A, B, ...]`），便于 GPU 逐层执行注意力算子；
  - **主机内存池采用页优先布局**（Page-first Host Memory Pool）：同一页面的所有网络层连续聚合在一起（`A: [Layer 0, Layer 1, Layer 2, ...]`、`B: [Layer 0, Layer 1, Layer 2, ...]`），大幅减少跨 PCIe 与 RDMA 传输远端 KV 页时的碎片化小包 I/O 次数，显著提高传输吞吐。

---

### Slide 29 · SGLang + Mooncake 生产级大规模实测（96 GPU）

![Slide 29：SGLang 结合 Mooncake 在 96 张 H100 上部署 DeepSeek V3/R1 的吞吐量实测](/assets/slides/lec28-mooncake-ktransformers/slide-29.jpg)

- **页面标题**：SGLang + Mooncake
- **左上角 LMSYS Org 官方公告**：
  - SGLang 发布了首个在 **96 张 GPU** 上以 **大规模专家并行**（EP）与 **Prefill-Decode 分离** 架构部署 **DeepSeek V3/R1** 的开源实现；
  - 吞吐量几乎追平 DeepSeek 官方博客公布的成绩，单节点达到 **52.3K input tokens/s** 与 **22.3K output tokens/s**，相比传统张量并行（vanilla TP）将输出吞吐最高提升 **5 倍**。
- **右上角部署拓扑与核心技术**：
  - **集群配比**：**3 个 Prefill 节点 + 9 个 Decode 节点**（3 Prefill + 9 Decode，共 12 节点 96 卡），中间经由 Mooncake `KV Cache Transfer` 桥接；
  - **关键技术栈**：**DeepEP + EPLB**（专家并行通信与负载均衡）+ **双批次重叠**（Double Batch Overlap）。
- **右下角核心指标汇总**：
  - 单节点输入吞吐：**52.3k input tps**；
  - 单节点输出吞吐：**22.3k output tps**（per node）。
- **底部两张性能柱状图与致谢截图**：
  - **左柱状图（Prefill 输入吞吐）**：对比 `DeepSeek (Profile)`、`EP32`、`TP16`、`EP32 (Fake Perfect EPLB)` 在 `1k / 2k / 4k input` 下的单节点吞吐——EP32 在 1k–4k 输入下均达 50k–60k tokens/s，而 TP16 仅约 17k tokens/s；
  - **右柱状图（Decode 输出吞吐）**：对比 `DeepSeek (Profile)`、`EP72`、`TP16` 及可运行批大小（bs）在 `0.5k in 1.5k out`、`1k in 1k out`、`2k in 100 out`、`4k in 100 out (simulated MTP)` 下的表现——EP72 稳定超过 21k–22.3k tokens/s，远超 TP16 的约 4k tokens/s；
  - **左下角官方致谢**：特别高亮 `Mooncake Team — Shangming Cai, Teng Ma, Mingxing Zhang, and colleagues — for their collaboration on PD disaggregation in SGLang`，并致谢 SGLang Core Team、Atlas Cloud、NVIDIA、LinkedIn、FlashInfer 与 Dynamo 团队。

---

### Slide 30 · SGLang + HiCache + Mooncake：多轮对话线上收益与蚂蚁集团实践

![Slide 30：多轮对话基准测试中三级缓存对 TTFT 与命中率的改善及蚂蚁集团线上反馈](/assets/slides/lec28-mooncake-ktransformers/slide-30.jpg)

- **页面标题**：SGLang + HiCache + Mooncake
- **主图：多轮对话基准测试**（SGLang HiCache with Mooncake Backend on Multi-turn Conversation Benchmark，横轴为对话轮数 `# Rounds` 1 至 10，对比 `GPU only` 蓝点线、`+ L2` 橙虚线、`+ L3 Mooncake` 绿实线）：
  - **左图（Prefill 性能：Avg TTFT (sec)）**：
    - `GPU only` 随轮数增加 TTFT 从约 0.4 s 线性飙升至 4.5 s；
    - `+ L2`（本地主机内存）在前 4 轮有效压低延迟，但第 4 轮后因本地容量溢出迅速恶化至 4.2 s；
    - **`+ L3 Mooncake`**（分布式全局内存池）全程将平均 TTFT 稳定控制在 **0.5 s – 0.8 s** 之间。
  - **右图（缓存命中率变化：Cache Hit Rate (%)）**：
    - `GPU only` 在第 2 轮短暂达到约 18% 后很快跌回接近 0%；
    - `+ L2` 在第 3 轮达峰值 ~66%，随后因换出持续跌落至不足 10%；
    - **`+ L3 Mooncake`** 命中率一路稳步攀升，至第 10 轮逼近 **90%**。
- **左下角蚂蚁集团线上实测引用**（— Ant Group）：
  > “有效的 KV 缓存通过消除冗余且昂贵的重计算显著降低了 TTFT。将 **SGLang HiCache 与 Mooncake 服务集成** 实现了可扩展的 KV 缓存留存与高性能访问。在我们的评测中，我们在 PD 分离部署下，使用采集自 **通用问答场景**（general QA scenario）的内部线上真实请求对 **DeepSeek-R1-671B** 模型进行了测试。平均而言，**缓存命中相比完全重计算使 TTFT 降低了 84%**。”
- **右侧生态致谢**（Thanks）：九章云极（9#AI SOFT）、阿里云、蚂蚁集团（ANT GROUP）、趋境科技（APPROACHING.AI）。

---

### Slide 31 · Mooncake P2P Store：加速强化学习（RL）中的检查点与 KVCache 恢复

![Slide 31：Mooncake P2P Store 与 checkpoint-engine 加速 RL 权重分发和 Partial Rollout 架构图](/assets/slides/lec28-mooncake-ktransformers/slide-31.jpg)

- **页面标题**：Mooncake P2P Store：强化学习中更快的检查点/KVCache 恢复（Mooncake P2P Store: Faster Checkpoint/KVCache Restore in RL）
- **开源项目链接**：<https://github.com/MoonshotAI/checkpoint-engine/>
- **左图：(a) RL 训练系统总览**（System overview）：
  - **Trainer Workers**（包含 Policy Model 与 Reference Model）在梯度更新（gradient update）后，通过高速权重流（weight flow）将最新模型参数推送至 **Rollout Workers**；
  - Rollout Workers 生成的采样轨迹（rollout trajectories）经由 **Master** 节点发往 **Reward Models**（涵盖 Code、Math、K-12、Vision 等评判维度）进行评估（eval request），并将经验存入 **Replay Buffer**，再以训练数据流（data flow）供给 Trainer Workers。
- **右上图：快速检查点传输**（Fast Checkpoint Transfer）：
  - 展示同一 Kubernetes Pod 内 `Megatron Sidecar`（训练侧：Train $\rightarrow$ Offload / Convert HF $\rightarrow$ Register Shard $\rightarrow$ Update Weight）与 `vLLM Sidecar`（推理侧：Dummy Start / Start vLLM $\rightarrow$ Update Weight $\rightarrow$ Rollout $\rightarrow$ Terminate）通过 **Checkpoint Engine**、**Shared Memory**、**etcd** 协调以及跨 Pod 的 **RDMA** 通道，实现极速参数热更新与权重分发。
- **右下图：(b) 部分采样回放**（Partial Rollout）：
  - 在第 $N$ 轮迭代（iteration N）中，rollout worker 处理来自提示词集合（from prompt set）的生成任务：除正常结束（normal stop）与重复提前终止（repeat, early stop）外，因长度截断（cut by length）未完成的长推理轨迹可保存状态与缓存进入 **Replay Buffer**（save for partial rollout），供下一轮继续续写，避免长思维链算力浪费。

---

## 三、本地异构 LLM 服务与稀疏 MoE 的动机（Slide 32–37）

### Slide 32 · 第三部分封面：本地异构 LLM 服务的动机

![Slide 32：Attention + MoE 稀疏模型结构与 GPU + CPU 异构内存算力层级示意图](/assets/slides/lec28-mooncake-ktransformers/slide-32.jpg)

- **章节标题**：**3 本地异构 LLM 服务的动机**（3 Motivation for Local Heterogeneous LLM Serving）
- **副标题**：LLM 与稀疏混合专家（Sparse Mixture-of-Experts, MoE）的背景与核心观察（Background and Observation of LLM and Sparse Mixture-of-Experts (MoE)）。
- **上下双图对照**：
  - **上图：Attention + MoE**：展示 Transformer Block 内部由稠密前馈网络（Dense FFN）演进为 DeepSeekMoE 稀疏专家架构——单个大矩阵拆分为数百个小专家矩阵，每次推理仅激活其中 6–8 个。
  - **下图：GPU + CPU 异构硬件层级**：
    - **GPU 侧**：高算力（**100–9000 TFLOPS**）、片上高速缓存（L1 192 KB/SM、L2 Cache 40 MB）、高带宽但容量受限的显存（**HBM Memory 10–90 GB**）；
    - **互联总线**：**PCIe**（带宽 **10–90 GB/s**）；
    - **CPU 侧**：算力相对较低（**< 50 TFLOPS**），但坐拥海量内存（**DRAM 1–9 TB**，带宽 **100–900 GB/s**）及更大容量外存（**SSD 10–40 TB**，带宽 **10–90 GB/s**）。

---

### Slide 33 · 背景：大语言模型的全面稀疏化趋势

![Slide 33：CompassBench 2024 年 7 月与 2025 年 7 月开源榜单 Top 10 中 MoE 占比从 2/10 升至 10/10](/assets/slides/lec28-mooncake-ktransformers/slide-33.jpg)

- **页面标题**：背景：LLM 的稀疏化趋势（Background: Sparsification Trends in LLMs）
- **左右榜单对比（CompassBench LLM Leaderboard — Official Closed Benchmark）**：
  - **左图（2024 年 7 月榜单 `24-07`）**：开源前 10 模型中 **仅有 2 个是 MoE**（2 out of top 10 open-source models are MoE），以红框标出：
    - 第 2 名：`DeepSeek-V2-Chat-0628`（236B，均分 61.7）；
    - 第 9 名：`Mixtral-8x22B-Instruct`（141B，均分 46.3）；
    - 其余 8 名均为稠密模型（Mistral-Large-Instruct-2 123B、Qwen2-72B、Llama3.1-70B、Gemma-2-27B、Qwen1.5-110B、GLM-4-9B、Yi-1.5-34B、Gemma-2-9B）。
  - **右图（2025 年 7 月榜单 `25-07`）**：开源前 10 模型 **全部为 MoE 架构**（All top 10 open-source models are MoE），整列被红框圈出：
    1. `Qwen3-235B-A22B-Thinking`（235B，63.8）
    2. `DeepSeek-R1-0528`（671B，63.2）
    3. `GLM-4.5`（358B，59.6）
    4. `Qwen3-235B-A22B-Instruct`（235B，57.6）
    5. `GLM-4.5-Air`（110B，56.8）
    6. `Kimi-K2-Instruct`（1000B，55.5）
    7. `MiniMax-M1-80k`（456B，55.0）
    8. `DeepSeek-V3-0324`（671B，54.4）
    9. `Hunyuan-A13B-Instruct`（80B，51.9）
    10. `ERNIE-4.5-Turbo-128K`（300B，49.4）

---

### Slide 34 · 背景：稀疏混合专家（Sparse MoE）架构原理

![Slide 34：标准 Transformer 块与 DeepSeekMoE 共享专家加路由专家内部结构图](/assets/slides/lec28-mooncake-ktransformers/slide-34.jpg)

- **页面标题**：背景：稀疏混合专家（Background: Sparse Mixture-of-Experts (MoE)）
- **左侧：标准 Transformer 架构**（Transformer Architecture）：
  - 完整堆叠从 `Input Embedding` 经由 `Transformer Block Layer 1 .. Layer 32` 到最终 `RMSNorm -> Linear -> SoftMax`；
  - 展开单个 Transformer Block：下半部为 `Attention`（RMSNorm $\rightarrow$ Linear 映射 Q/K/V $\rightarrow$ RoPE $\rightarrow$ 带 Mask 的注意力计算与 SoftMax $\rightarrow$ 输出投影 Linear + 残差相加）；上半部为 `FeedForward`（RMSNorm $\rightarrow$ 门控双分支 Linear + SiLU 逐元素乘 $\rightarrow$ 输出投影 Linear + 残差相加）。
- **右上角：DeepSeekMoE 替换传统 FeedForward**：
  - 输入隐状态 $\mathbf{u}_t$ 同时送入两组专家并最终残差求和得到输出隐状态 $\mathbf{h}'_t$：
    - **共享专家**（Shared Expert，绿色框 $1 \dots N_s$）：对所有 token 恒定激活；
    - **路由专家**（Routed Expert，浅蓝框 $1 \dots N_r$）：经由 **路由器**（Router）计算门控权重并仅选取 **$\text{Top-}K_r$** 个专家参与加权求和。
- **右下角核心概括**：
  - **稠密 FFN $\rightarrow$ 稀疏混合专家（MoE）**（Dense FFN $\rightarrow$ Sparse Mixture-of-Experts (MoE)）：
  - **一个大矩阵**（One large matrix） $\Longrightarrow$ **数百个小矩阵**（Hundreds of small matrices） **+** **每次仅激活 6–8 个**（Activate only 6~8 at a time）。

---

### Slide 35 · 背景：本地部署面临的新硬件成本挑战

![Slide 35：DeepSeek-MoE、DeepSeek-V2 与 DeepSeek-V3 总参数量与激活参数量及纯 GPU 硬件需求对比](/assets/slides/lec28-mooncake-ktransformers/slide-35.jpg)

- **页面标题**：背景：本地部署的新挑战（Background: New Challenge in local deployment）
- **核心痛点**：随着模型总参数规模不断增长，传统的纯 GPU 部署方案需要越来越昂贵的硬件（As model sizes grow, traditional GPU-only solutions demand increasingly expensive hardware.）。
- **三代 DeepSeek 模型对比柱状图**（纵轴为参数量 `Parameters (Billion)` 0–700B，浅蓝柱为 **总参数量 Total Parameters**，深蓝柱为 **激活参数量 Activated Parameters**）：
  1. **DeepSeek-MoE**（约 16B 总参 / 约 2.8B 激活）：纯 GPU 部署需 **1 × RTX 4090**；
  2. **DeepSeek-V2**（约 236B 总参 / 约 21B 激活）：纯 GPU 部署跃升至 **4 × A100**；
  3. **DeepSeek-V3**（约 671B 总参 / 约 37B 激活）：纯 GPU 部署高达 **8 × H20**。
- **本质矛盾**：激活参数量始终只占极小比例，但为容纳庞大的非活跃路由专家权重，纯 GPU 方案不得不为昂贵的 HBM 显存容量买单。

---

### Slide 36 · 核心观察：CPU DRAM 更契合稀疏模型

![Slide 36：A100 与 Xeon SPR + DDR5 平台在带宽成本与容量成本上的悬殊对比](/assets/slides/lec28-mooncake-ktransformers/slide-36.jpg)

- **页面标题**：观察：CPU DRAM 更适合稀疏模型（Observation: CPU DRAM is More Suitable for Sparse Models）
- **硬件规格与经济学指标对比表**：

| 对比维度 | A100 | 大小关系 | Xeon SPR + 8 × DDR5-4800 |
| :--- | :---: | :---: | :---: |
| **硬件规格（Hardware Spec）** | 80 GB VRAM，2 TB/s<br>价格 > \$15,000 | — | 8 × 64 GB DRAM，8 × 40 GB/s<br>价格约 \$8,000 |
| **带宽成本（Bandwidth Cost）** | **\$7.5 / GBps** | **$<$** | **\$25 / GBps** |
| **容量成本（Capacity Cost）** | **\$187 / GB** | **$\gg$** | **\$15.6 / GB** |

- **右侧总结结论**：虽然 CPU DRAM 的单位带宽成本略高于 GPU（\$25 vs. \$7.5 per GBps），但其 **单位容量成本低出一个数量级以上**（\$15.6 vs. \$187 per GB），因此 **极其契合稀疏模型**（Well Suited for Sparsity）——海量低频激活的专家权重存放在廉价大容量 CPU DRAM 中，高频计算的密集算子留在高带宽 GPU VRAM 中。
- **右下角提示**：`The price numbers are not accurate, just a demonstration!`（价格数字并非精确报价，仅作演示之用！）

---

### Slide 37 · KTransformers：算术强度感知的异构卸载策略

![Slide 37：基于 DeepSeek-V3 各算子体积与算术强度的 CPU/GPU 卸载优先级划分图](/assets/slides/lec28-mooncake-ktransformers/slide-37.jpg)

- **页面标题**：KTransformers：算术强度感知的卸载策略（KTransformers: Arithmetic Intensity-Aware Offloading Strategy）
- **上方模型计算图**（以 DeepSeek-V3 单层为例）：
  - **左框：MLA 模块**（MLA Module）：`Layer Norm` $\rightarrow$ `Absorbed Q Linear` 与 `KV Linear` $\rightarrow$ `MLA`（与 `KV Cache` 交互）$\rightarrow$ `Absorbed Out Linear` + 残差连接；
  - **右框：前馈网络**（Feed-Forward Network）：`Layer Norm` 一路送入常驻激活的 `Shared Expert 1`，另一路经由 `Router` 从 256 个路由专家中稀疏激活 8 个（`8 out of 256 MoE experts are activated`），汇总输出并做残差连接。
- **下方算子分类与异构放置策略表**：

| 算子类别（Operator） | 总规模（Total Size） | 算术强度（Arithmetic Intensity） | 放置位置 |
| :--- | :---: | :---: | :--- |
| **MLA 注意力**（MLA Attention） | **约 5B**（128K 上下文 KV 规模） | **高（High）** | **单张 GPU**（On a Single GPU） |
| **归一化、线性层与共享专家**（Norm & Linear & Shared Experts） | **约 17B** | **中（Medium）** | **单张 GPU**（On a Single GPU） |
| **路由专家**（Routed Experts） | **约 654B** | **低（Low）** | **卸载至 CPU**（Offloaded to CPUs） |

- **右侧卸载优先级准则**（Offload Priority）：
  $$\text{路由专家 (Routed Experts)} > \text{共享专家 (Shared Experts)} > \text{MLA 注意力 (MLA Attention)}$$
  优先将参数占比高达 97% 以上、但每次前向访问稀疏且算术强度最低的路由专家卸载到 CPU DRAM，将体积小、算术强度高的 MLA 与共享层保留在单张 GPU 显存内。

---

## 四、KTransformers 核心技术：Prefill 与 Decode 端到端优化（Slide 38–50）

### Slide 38 · 第四部分封面：KTransformers 核心技术总览

![Slide 38：KTransformers 整体系统模块架构与面向 CPU 缓存层级的多级分块计算流图](/assets/slides/lec28-mooncake-ktransformers/slide-38.jpg)

- **章节标题**：**4 KTransformers 的核心技术**（4 Core Technologies of KTransformers）
- **副标题**：整体 KT 系统架构及 Prefill 与 Decode 阶段优化（Overall KT-System and Optimize in Prefill & Decode）。
- **左图：KTransformers 整体架构**：
  - **顶部用户接口**（User Interface）：无缝兼容 **HuggingFace Transformers**；
  - **左侧模型支持**（MoE Models）：DeepSeek、Qwen、Llama、Mixtral、Kimi 等；
  - **中心核心引擎**（KTransformers）：对原始计算图执行三大关键变换——**模块注入**（Module Injection）、**内核替换**（Kernel Replacement）与 **调度开销消减**（Overhead Reduction）；
  - **右侧高性能算子库**（Advanced Operators）：Fused-MoE Module、AMX Kernel、AVX-512 Kernel、FlashInfer Module、Marlin Kernel 等；
  - **底部异构硬件**（Heterogeneous Hardware）：Intel Xeon CPUs、NVIDIA A100、NVIDIA RTX 4080 等。
- **右图：面向 CPU L1/L2/L3/DRAM 缓存金字塔的多级分块矩阵乘法**：
  - 编号 ① 至 ⑤ 依次展示输入激活与专家权重的分块调度（Task Scheduler 分发至多线程）以及 Loop 1 到 Loop 4 对应 DRAM $\rightarrow$ L3 $\rightarrow$ L2 $\rightarrow$ L1 寄存器瓦片（Tile 0–7）的缓存友好型分块计算流程。

---

### Slide 39 · KTransformers：Prefill 与 Decode 阶段的核心挑战及对策

![Slide 39：KTransformers 在 Prefill 与 Decode 阶段面临的挑战与对应技术解决方案矩阵](/assets/slides/lec28-mooncake-ktransformers/slide-39.jpg)

- **页面标题**：KTransformers：挑战与关键解决方案（KTransformers: Challenges and Key Solutions）
- **两阶段挑战与方案对照表**：

| 维度 | Prefill 阶段 | Decode 阶段 |
| :--- | :--- | :--- |
| **核心挑战（Challenges）** | **CPU 成为密集计算瓶颈**（CPU is the Bottleneck for Intense Computation） | **CPU/GPU 协同延迟过高**（Latency of CPU/GPU Coordination）<br>**CPU/GPU 计算重叠度差**（Poor CPU/GPU Overlap） |
| **关键方案（Solutions）** | **先进 CPU 矩阵指令集：Intel AMX**（Advanced CPU Instructions: Intel AMX） | **CUDA Graph**<br>**NUMA 感知张量并行**（Numa-aware Tensor Parallel）<br>**专家延迟执行机制**（Expert Deferral） |

---

### Slide 40 · Prefill 优化：Intel 高级矩阵扩展指令集（Intel AMX）

![Slide 40：AVX-512 与 Intel AMX 在 INT8 矩阵乘法上的指令级并行与 8 倍算力对比图](/assets/slides/lec28-mooncake-ktransformers/slide-40.jpg)

- **页面标题**：Prefill 优化：Intel 高级矩阵扩展（Prefill: Intel Advanced Matrix Extensions (Intel AMX)）
- **核心结论**：**AMX 比 AVX-512 快 8 倍**（AMX is 8x faster than AVX-512）。
- **左侧矩阵计算原理解析**：
  1. **AVX-512 求解 INT8 矩阵乘法**（How AVX-512 solves INT8 matrix multiplication problems）：
     - 每次向量乘加（FMA）指令将 $1 \times 64$ 的行向量与 $64 \times 1$ 的列向量点积累加到 $1 \times 1$ 的标量结果中；
     - 吞吐量：**128 OPS/cycle/FMA**，单核配备 2 个 FMA 单元，合计 **256 OPS/cycle/core**。
  2. **AMX 求解 INT8 矩阵乘法**（How AMX solves INT8 matrix multiplication problems）：
     - 直接在二维瓦片寄存器（Tile Register）上执行矩阵块乘加，将 $16 \times 64$ 瓦片与 $64 \times 16$ 瓦片相乘并累加到 $16 \times 16$ 结果瓦片中（单条指令完成 $16 \times 16 \times 64 \times 2 = 32768$ 次操作）；
     - 吞吐量：**32,768 OPS / 16 cycles / core**，折合 **2,048 OPS/cycle/core**（红色高亮）。
- **右侧对比柱状图**（纵轴：100% 利用率下单核每周期操作数 `Ops/cycle per core at 100% utilization (higher is better)`，横轴 `Integer`）：
  - `Intel AVX-512 VNNI (INT8)`：**256**；
  - `Intel AMX (INT8)`：**2,048**（标注 **8x faster**）。

---

### Slide 41 · Prefill 优化：AMX 分块感知 GEMM 内核与单 CPU 实测算力

![Slide 41：AMX 分块感知内存布局与单颗 Xeon4 CPU 上 BF16 与 INT8/INT4 GEMM 吞吐曲线](/assets/slides/lec28-mooncake-ktransformers/slide-41.jpg)

- **页面标题**：Prefill 优化：AMX 分块感知 GEMM 内核（Prefill: AMX Tiling-aware GEMM Kernel）
- **核心设计**：精心设计的内存数据排布（memory layouts）与面向 CPU 多级缓存优化的矩阵乘内核（Carefully designed memory layouts and cache-optimized kernels）。
- **左侧五步分块计算图**（配合 L1 / L2 / L3 / DRAM 缓存金字塔）：
  - **步骤 ①**：将各激活专家的输入激活（Input Activations）与专家权重（Expert Weights）切分为微任务块，交由任务调度器（Task Scheduler）负载均衡地派发至多个 CPU 线程；
  - **步骤 ②（Loop 1）**：沿 $K$ 维规约分块，将激活与权重子块加载进 L3/L2；
  - **步骤 ③（Loop 2）**：沿 $M$ 维切分矩阵行块，最大化权重子块在 L2 缓存中的复用；
  - **步骤 ④（Loop 3）**：沿 $N$ 维切分矩阵列块，使子块精确契合 L1 缓存容量；
  - **步骤 ⑤（Loop 4）**：在最内层微内核中将 $2 \times 2$ 组 AMX Tile 寄存器（左矩阵瓦片 `0, 1` $\times$ 右矩阵瓦片 `2, 3` $\rightarrow$ 累加至输出瓦片 `4, 5, 6, 7`）填满，隐藏指令延迟并跑满 AMX 流水线。
- **右侧单颗第 4 代至强处理器（Single Xeon4 CPU）GEMM 实测吞吐曲线**（横轴为矩阵 $m$ 维度 0–1024，覆盖多种 MoE 矩阵尺寸）：
  - **上图：BF16 GEMM 吞吐**（BF16 GEMM Throughput）：当 $m \ge 400$ 时，实测算力突破 **20 TFLOPS**（红箭头标注 `Over 20 TFLOPS`，高配形状接近 23–24 TFLOPS）；
  - **下图：INT8/INT4 GEMM 吞吐**（INT8/INT4 GEMM Throughput）：当 $m \ge 400$ 时，实测算力突破 **37 TOPS**（红箭头标注 `Over 37 TOPS`，高配形状达 42–46 TOPS）。

---

### Slide 42 · Prefill 优化：端到端预填充性能对比

![Slide 42：KTransformers 与 Llama.cpp、Fiddler 在 DS-3、DS-2、QW-2 上不同长度的 Prefill 速度对比](/assets/slides/lec28-mooncake-ktransformers/slide-42.jpg)

- **页面标题**：Prefill 优化：端到端性能（Prefill: End-to-end Performance）
- **核心加速比结论**：
  - 相比 **Llama.cpp**（未使用 AMX 内核）最高加速 **19.74×**（Up to 19.74× faster than Llama.cpp (which does not use AMX kernel)）；
  - 相比 **Fiddler**（使用 PyTorch 原生 AMX 内核，分块与访存次优）最高加速 **5.88×**（Up to 5.88× faster than Fiddler (which uses Torch's native AMX kernel, sub-optimal)）。
- **六组模型与精度端到端 Prefill 速度柱状图**（横轴为 Prompt Length：32、64、128、256、512、1024、2048、4096、8192 tokens；纵轴为 Prefilling Speed (Tokens/s)；绿色网格柱为 **KTransformers**，灰色斜线柱为 **Fiddler**，橙色点状柱为 **Llama.cpp**）：
  - **第一行（BF16/FP16 精度）**：
    - `DS-3 BF16/FP16`（DeepSeek-V3）：KTransformers 随长度增长突破 **400+ tokens/s**（8192 tokens 处），远超 Fiddler（~70 tokens/s）与 Llama.cpp（~20 tokens/s）；
    - `DS-2 BF16/FP16`（DeepSeek-V2）：KTransformers 峰值超过 **600+ tokens/s**（2048–4096 tokens 处）；
    - `QW-2 BF16/FP16`（Qwen2-57B-A14B）：KTransformers 峰值超过 **1,800 tokens/s**（4096 tokens 处）。
  - **第二行（量化精度，对比 Llama.cpp 与 KTransformers）**：
    - `DS-3 Int4`：KTransformers 峰值突破 **500+ tokens/s**（2048 tokens 处），而 Llama.cpp 全程低于 40 tokens/s；
    - `DS-2 Int8`：KTransformers 峰值突破 **800+ tokens/s**（2048 tokens 处）；
    - `QW-2 Int8`：KTransformers 峰值接近 **2,500 tokens/s**（2048 tokens 处）。

---

### Slide 43 · Decode 优化：CUDA Graph 消除 CPU-GPU 协同启动开销

![Slide 43：Fiddler 与 Llama.cpp 内核启动耗时分布及 CUDA Graph 融合捕获时序对比图](/assets/slides/lec28-mooncake-ktransformers/slide-43.jpg)

- **页面标题**：Decode 优化：CUDA Graph（Decode: CUDA Graph）
- **核心挑战：低效的 CPU-GPU 协同**（Challenge: Inefficient CPU-GPU coordination）：
  - 在 Fiddler 与 Llama.cpp 中，生成 **单个 token 的前向传播** 分别需要启动约 **7,000 / 3,000 个 CUDA 内核**，内核启动耗时分别占总时间的 **73% / 21%**（Fiddler/Llama.cpp forward (a single token) requires ~7000/3000 CUDA kernels, with launch time taking 73%/21% of total）。
- **右上角实测分布图**（纵轴对数刻度耗时 Time ($\mu\text{s}$)，横轴为内核分位数 Percentile (%)；蓝实线为 `Kernel Execution Time`，红虚线为 `Average Kernel Launch Time`）：
  - **Fiddler**：仅有 **8%** 的内核执行时间超过平均启动耗时，绝大多数小内核的时间全部浪费在 CPU 启动开销上；
  - **Llama.cpp**：有 **75%** 的内核执行时间超过平均启动耗时，启动开销仍占总时间 21%。
- **解决方案：CUDA Graph**（Solution: CUDA Graph）：
  - 将 **完整的前向传播过程** 捕获进单一的 CUDA Graph 中，一次性下发执行以消除逐个内核启动开销，同时精心规避会引入图断点（breakpoints）的 CPU 同步操作（Capture the full forward in a CUDA Graph to remove launch overhead, while carefully avoiding CPU-based operations that introduce breakpoints）。
- **左下角时序对比图**：
  - **传统模式**：CPU 依次执行 `Launch A` $\rightarrow$ `Launch B` $\rightarrow$ `Launch C` $\rightarrow$ `Launch D` $\rightarrow$ `Launch E`，每次调用均附带 `Launch Latency`，导致 GPU 上 `A, B, C, D, E` 之间存在大量空闲气泡；
  - **CUDA Graph 模式**：预先 `Build Graph` 后，CPU 仅执行一次 `Launch Graph`，GPU 紧接着无缝连续执行 `A, B, C, D, E`，显著压缩端到端耗时（标注 `time saved`）。

---

### Slide 44 · Decode 优化：NUMA 感知张量并行（NUMA-aware Tensor Parallel）

![Slide 44：多路 CPU NUMA 拓扑结构与专家权重按 NUMA 本地内存切分执行示意图](/assets/slides/lec28-mooncake-ktransformers/slide-44.jpg)

- **页面标题**：Decode 优化：NUMA 感知张量并行（Decode: Numa-aware Tensor Parallel）
- **核心挑战：低效的 CPU-CPU 协同**（Challenge: Inefficient CPU-CPU coordination）：
  - 现代多路服务器跨越多个 NUMA 节点，跨 NUMA 内存访问（cross-NUMA memory access）的延迟与带宽性能远逊于本地内存（Modern systems span multiple NUMA nodes, cross-NUMA memory access has worse latency/bandwidth）。
- **右上角硬件拓扑图**（CPU architecture）：展示四路 CPU（CPU 0–3）通过 QPI/UPI 互联，每个 CPU 拥有独立的 Cores、LLC（末级缓存）、Memory Controller（直连本地 Memory）和 I/O Controller（直连 PCI-E）。
- **解决方案：NUMA 感知张量并行**（Solution: Numa-aware Tensor Parallel）：
  - 将每个专家的权重张量按切分片（weight slices）放置在各个 NUMA 节点的 **本地内存**（local memory）中，使各节点线程的计算几乎全部命中本地内存，彻底避免高昂的跨 NUMA 内存流量（Place expert weight slices in the local memory of each NUMA node so that memory access is mostly local, avoiding expensive cross-NUMA memory traffic）。
- **左下角权重切分与执行流图**（蓝底实线为 `Local Weights/States`，白底虚线为 `Remote Weights/States`）：
  - 专家 `a..h` 的权重均等切分为左半（存放于 Node 0 本地内存）和右半（存放于 Node 1 本地内存）；
  - 放大展开节点内执行细节：仅需将极小的 `Input` 激活拷贝（Copy）到各节点，Node 1 利用本地权重片执行 `Gate`、`Up` 矩阵乘、激活函数 `Act`、中间态 `Inter.` 与 `Down` 投影得到局部 `Output`，最后与 Node 0 的局部输出执行一次极低开销的规约求和（Reduce）即可，无需搬运庞大的权重矩阵。

---

### Slide 45 · Decode 优化：专家延迟执行机制（Expert Deferral Mechanism）

![Slide 45：传统 CPU/GPU 交替空等模式与 Expert Deferral 跨层并发流水线对比示意图](/assets/slides/lec28-mooncake-ktransformers/slide-45.jpg)

- **页面标题**：Decode 优化：专家延迟执行机制（Decode: Expert Deferral Mechanism）
- **左图：传统方式——CPU 与 GPU 交替工作**（CPU and GPU work alternately）：
  - `Layer k MoE` 阶段：CPU 忙于计算路由专家 `a, b, c, d`（**CPU busy**），GPU 计算完 `Shared` 专家后被迫等待；
  - `Layer k+1 Attention` 阶段：GPU 执行下一层的 `Norm -> Attention -> +`，此时 **CPU 完全空闲（CPU idle）**；
  - `Layer k+1 MoE` 阶段：CPU 再次繁忙（**CPU busy**），GPU 再次陷入等待。
- **右图：Expert Deferral——CPU 与 GPU 并发工作**（CPU and GPU work concurrently）：
  - 在 `Layer k MoE` 阶段，CPU 先仅计算并即时返回部分路由专家 **`a, b`**（CPU process experts a, b），立即放行 GPU 结合残差与 `Shared`、`a, b` 的输出进入 `Layer k+1 Attention`；
  - 在 GPU 执行 `Layer k+1 Attention` 的同时，CPU **不空闲，而是继续后台计算被延迟的专家 `c, d`**（CPU continue with experts c, d）；
  - 延迟专家 `c, d` 的计算结果通过红色残差旁路（红线箭头）延迟汇入下一层的残差流（`Layer k+1` 之后的加法节点），并在进入 `Layer k+1 MoE` 时平滑衔接 CPU 对新一层专家 `a, b` 的计算，从而实现 CPU 与 GPU 的高度并行重叠。

---

### Slide 46 · Decode 优化：如何确定延迟专家的数量？

![Slide 46：不同延迟专家数量下的 CPU/GPU 时序加速比与七大评测集精度变化热力图](/assets/slides/lec28-mooncake-ktransformers/slide-46.jpg)

- **页面标题**：Decode 优化：确定延迟专家的数量（Decode: Determining the Number of Deferred Experts）
- **左图：考量 1 —— 解码加速收益**（Concern 1: Decoding Speedup，横轴为时间轴 Timeline ($\mu\text{s}$) 0–2700 $\mu\text{s}$，展示 GPU 与 CPU 各项阶段 Wait、Attention、Gate、Send+Submit、Shared Experts、Sync+Receive、Immediate Experts、Deferred Experts 的重叠情况）：
  - `8 Immediate Experts + 0 Deferred Experts`（基线）：总耗时约 2780 $\mu\text{s}$，GPU 算完 Attention/Gate/Shared 前 CPU 全程空等（约 680 $\mu\text{s}$ 气泡）；
  - `6 Immediate Experts + 2 Deferred Experts`：总耗时缩短 **$\downarrow 19\%$ Time**（CPU 仍有少量等待气泡）；
  - `5 Immediate Experts + 3 Deferred Experts`：CPU 已被完全填满零气泡，总耗时缩短 **$\downarrow 26\%$ Time**；
  - `4 Immediate Experts + 4 Deferred Experts`：总耗时同样为 **$\downarrow 26\%$ Time**，延迟超过 3 个专家不再带来额外加速收益。
- **右图：考量 2 —— 模型精度下降热力图**（Concern 2: Model Accuracy Drop，横轴为延迟专家数 `Number of Deferred Experts` 0 至 8，第 0 列为基线绝对得分，1–8 列为相对基线的变化百分比）：

| 评测维度 | 0（基线） | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Coding** | 68.8 | -0.1% | +0.1% | +0.4% | +1.1% | +0.7% | -0.6% | -4.7% | -11.2% |
| **Data Analysis** | 57.8 | +0.2% | +0.3% | +0.4% | +0.0% | +0.6% | +1.0% | +1.0% | -2.4% |
| **Instruction Following** | 82.6 | +0.3% | -0.0% | +0.2% | -0.2% | +0.1% | -0.2% | -0.5% | -1.8% |
| **Language** | 46.3 | -0.0% | -0.1% | +1.2% | +1.0% | +0.4% | +0.5% | +0.9% | +0.4% |
| **Math** | 71.7 | +0.2% | +0.4% | +0.1% | -0.1% | -0.2% | -1.6% | -4.7% | -13.4% |
| **Reasoning** | 71.5 | +0.4% | -0.2% | -0.4% | -0.3% | -0.9% | -1.6% | -2.2% | -9.4% |
| **Average** | **66.4** | **+0.2%** | **+0.1%** | **+0.2%** | **+0.2%** | **+0.1%** | **-0.5%** | **-1.9%** | **-6.7%** |

- **右下角平衡配置准则**（Balanced Configuration）：
  - **在刚好打满 CPU 利用率的前提下延迟尽可能少的专家，同时每层至少保留 2 个非延迟（即时）专家以保护模型精度**（defer as few experts as needed to saturate the CPU, while keep at least 2 non-deferred experts per layer to protect model accuracy）。

---

### Slide 47 · Decode 优化：端到端解码性能对比

![Slide 47：KTransformers 及开启 Expert Deferral 后在 BF16/FP16 与量化模型上的端到端解码速度](/assets/slides/lec28-mooncake-ktransformers/slide-47.jpg)

- **页面标题**：Decode 优化：端到端性能（Decode: End-to-end Performance）
- **核心量化成果**：
  - **无损全精度实现**（Full-accuracy implementation）相比 **Llama.cpp** 最高提速 **1.92×**，相比 **Fiddler** 最高提速 **4.09×**；
  - 启用 **Expert Deferral** 后，可进一步提供最高 **1.45×** 的额外加速（Expert Deferral provides up to 1.45× additional speedups）。
- **左右双图解析**（纵轴 `Decoding Speed (Tokens/s)`，对比 Fiddler、Llama.cpp、KTransformers、KTransformers + Expert Deferral）：
  - **左图：BF16/FP16 模型**（BF16/FP16 Models）：
    - `DS-3`：Fiddler ~2.5、Llama.cpp ~4.8、KTransformers ~5.9、KTransformers + Expert Deferral ~7.8 tokens/s；
    - `DS-2`：Fiddler ~3.6、Llama.cpp ~7.1、KTransformers ~12.0、KTransformers + Expert Deferral ~17.4 tokens/s；
    - `QW-2`：Fiddler ~5.6、Llama.cpp ~13.0、KTransformers ~22.9、KTransformers + Expert Deferral ~25.7 tokens/s。
  - **右图：量化模型**（Quantized Models）：
    - `DS-3 Int4`：Llama.cpp ~9.3、KTransformers ~16.2、KTransformers + Expert Deferral ~23.2 tokens/s；
    - `DS-2 Int8`：Llama.cpp ~10.0、KTransformers ~17.6、KTransformers + Expert Deferral ~25.5 tokens/s；
    - `QW-2 Int8`：Llama.cpp ~19.3、KTransformers ~37.0、KTransformers + Expert Deferral ~44.0 tokens/s。

---

### Slide 48 · 开源项目 KTransformers 的演进历程与社区影响力

![Slide 48：KTransformers 从 2024 年 7 月首发到 15K Stars 及多模型多硬件生态全景时间轴](/assets/slides/lec28-mooncake-ktransformers/slide-48.jpg)

- **页面标题**：开源项目：KTransformers 高性能异构推理系统（Open Source: KTransformers High-performance Heterogeneous Inference System）
- **发展主线**：**探索性开源框架 $\rightarrow$ 广泛使用**（Exploratory Open-Source Framework $\rightarrow$ Widely Used）
- **里程碑时间轴**：
  1. **2024 年 7 月**：首次开源发布，实现 **单张 GPU + 136 GB DRAM** 本地运行 DeepSeek-V2；
  2. **2024 年 8 月**：支持 **1M 级超长上下文**（Support 1M-level long context）；
  3. **2025 年 2 月**：实现 **单张 GPU + 382 GB DRAM** 本地运行 DeepSeek-V3/R1；
  4. **2025 年 4 月**：支持多批次并发推理（Support multiple batch size）；
  5. **2025 年 5 月**：发布基于 **AMX 的 CPU 高性能内核**（Release AMX-based CPU kernel）；
  6. **2025 年 10 月**：正式集成进 **SGLang (SGL)**；
  7. **未来规划**：持续集成更多特性，支持更广泛的异构硬件与前沿模型。
- **底部三张生态子图**：
  - **(a) 灵活框架（Flexible Framework）**：支持 WebUI、OpenAI API、Ollama API、HuggingFace Transformers，内核支持按需量化（On-demand Quantization）、模块注入、算子放置，后端涵盖 llamafile、Marlin、Flash Attention、oneAPI、cuBLAS，硬件涵盖 Intel/AMD CPUs、NVIDIA GeForce、Apple Silicon。
  - **(b) GitHub Top 0.01%**：Star History 曲线在 2025 年初（DeepSeek-R1 发布后）垂直起飞，突破 **15K GitHub Stars**。
  - **(c) 广泛的模型与硬件矩阵（Various models and hardware supported）**：模型侧覆盖 DeepSeek、Kimi、Qwen、Meta Llama、Mistral、智谱 GLM、MiniMax 等；硬件侧覆盖 Intel、NVIDIA、AMD、华为昇腾（Ascend）、鲲鹏（Kunpeng）、摩尔线程（Moore Threads）。

---

### Slide 49 · Qwen3 与 Kimi K2 官方首发合作伙伴

![Slide 49：Qwen3 官方博客推荐 KTransformers 以及 Kimi-K2-Thinking 官方集成部署指南截图](/assets/slides/lec28-mooncake-ktransformers/slide-49.jpg)

- **页面标题**：Qwen 与 Kimi K2（SOTA 开源大模型）的首发合作伙伴（Release Partner of Qwen and Kimi K2 – SOTA Open Source LLMs）
- **两张官方首发背书截图**：
  1. **Qwen3 官方发布博客**（`https://qwenlm.github.io/blog/qwen3`，2025 年 4 月 29 日，标题 *Qwen3: Think Deeper, Act Faster | Qwen*）：
     - 正文明确推荐：“对于本地使用，强烈推荐 Ollama、LMStudio、MLX、llama.cpp 以及 **KTransformers** 等工具”（For local usage, tools such as Ollama, LMStudio, MLX, llama.cpp, and **KTransformers** are highly recommended）。
  2. **Kimi-K2-Thinking 官方模型库**（`moonshotai/Kimi-K2-Thinking`）：
     - 官方部署文档专设 **KTransformers Deployment** 与 **KTransformers+SGLang Inference Deployment** 章节：“使用 KTransformers + SGLang 启动 CPU+GPU 异构推理”（Launch with KTransformers + SGLang for CPU+GPU heterogeneous inference）。

---

### Slide 50 · 未来演进方向：稀疏注意力（Sparse Attention）

![Slide 50：从 Dense Attention 向 MoBA 与 DeepSeek NSA 等稀疏注意力演进的架构对比图](/assets/slides/lec28-mooncake-ktransformers/slide-50.jpg)

- **页面标题**：未来方向：稀疏注意力（Future: Sparse Attention）
- **核心类比与架构演变**：继 FFN 通过 MoE 实现稀疏化之后，Transformer Block 的另一大核心——**Attention 层**也正迈向稀疏化：
  - **稠密注意力 $\rightarrow$ 稀疏注意力**（Dense Attention $\rightarrow$ Sparse Attention）；
  - **完整全局注意力**（Full Attention） $\Longrightarrow$ **划分为数百个小分块**（Hundreds of small chunks） **+** **每次仅扫描其中少数几个分块**（Scan only a few at a time）。
- **两大前沿代表工作**：
  1. **Kimi — 块混合注意力（MoBA）**：*MoBA: Mixture of Block Attention for Long-Context LLMs*；
  2. **DeepSeek — 原生稀疏注意力（NSA）**：*Native Sparse Attention: Hardware-Aligned and Nationally/Natively Trainable Sparse Attention*（原文标题：*Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention*）。
- **异构系统含义**：当超长上下文的 KV Cache 访问也呈现高度稀疏性时，同样可以将海量非活跃 KV 分块卸载至大容量低成本 CPU DRAM，仅按需计算或加载稀疏命中的少数块，延续 KTransformers 的异构红利。

---

## 五、实践教程：基于 KTransformers × LLaMA-Factory 与 SGLang 的本地微调与推理（Slide 51–70）

### Slide 51 · 第五部分封面：本地定制模型微调与对话教程

![Slide 51：KTransformers 联合 LLaMA-Factory 与 SGLang 进行猫娘风格微调前后的对话效果对比](/assets/slides/lec28-mooncake-ktransformers/slide-51.jpg)

- **章节标题**：**5 实践教程：微调并与定制模型对话**（5 Tutorial: Fine-Tune and Chat with Customized Model）
- **副标题**：**KTransformers $\times$ LLaMaFactory & SGLang**
- **上方终端实测对比图**（原中文数据集对话已翻译为英文展示：`We translate the conversation to English. (a Chinese dataset)`，目标风格为 **猫娘语气 Styled with a CatGirl tone**）：
  - **微调前模型输出（Before Fine-Tuning Model Output）**：
    - 面对俏皮提问 `"One of my socks is missing? Then maybe the other one went to a beauty contest!"` 与 `"My tongue seems broken — everything sour like lemon tastes wrong."`，基础模型给出中规中矩、条理化的百科/医疗式回答（如列出 1–6 条口腔护理与就医建议；解码速度约 31.30–39.03 tokens/s）。
  - **微调后模型输出（After Fine-Tuning Model Output）**：
    - 面对相同问题，微调后的模型自然融入猫娘人设、动作描写与口癖（如 `(tilts head, ears twitch lightly)`、`meow~ (closes eyes, purring softly)`、`Baby's worried, meow~ (ears twitch slightly)`、`That way Baby won't worry, meow~`），同时保持流畅的推理速度（约 31.92–34.37 tokens/s）。

---

### Slide 52 · 更多开源生态集成：LLaMA-Factory 微调与 SGLang 推理

![Slide 52：KTransformers 集成至 LLaMA-Factory（#9266）与 SGLang（#11425）的官方 Issue 路线图](/assets/slides/lec28-mooncake-ktransformers/slide-52.jpg)

- **页面标题**：更多开源集成（More Open Source Integration）
- **两大上游生态融合**：
  1. **微调（FineTuning）—— 集成进 LLaMA-Factory 实现本地微调**：
     - 对应社区路线图：`[Roadmap] Integration of KTransformers as a LoRA Fine-Tuning Backend for LLaMA-Factory #9266`；
     - 链接：<https://github.com/hiyouga/LLaMA-Factory/issues/9266>
  2. **推理（Inference）—— 集成进 SGLang 实现更广泛的模型支持与多 GPU 加速**：
     - 对应社区特性单：`[Feature] KTransformers Integration to Support CPU/GPU Hybrid Inference for MoE Models #11425`；
     - 链接：<https://github.com/sgl-project/sglang/issues/11425>
- **底部核心愿景**：你将能够仅凭 **消费级 GPU + 服务器 CPU** 在本地完成 **671B DeepSeek** 与 **1TB Kimi K2** 的微调与推理！（You will be able to fine-tuning and inference 671B DeepSeek and 1TB Kimi K2 locally with consumer GPUs + server CPUs!）

---

### Slide 53 · KTransformers LoRA SFT：总体架构与项目生态

![Slide 53：KTransformers 作为高性能后端引擎无缝嵌入 LLaMA-Factory 微调与推理模块架构图](/assets/slides/lec28-mooncake-ktransformers/slide-53.jpg)

- **页面标题**：KTransformers LoRA SFT：总体框架（KTransformers LoRA SFT: Overview Framework）
- **核心定位**：作为高性能后端引擎，KTransformers 与简单易用的微调框架 **LLaMA-Factory** 深度结合（As a high performance backend engine, KTransformers combined with Easy-to-use framework LLaMA-Factory）。
- **左侧架构图解析**：
  - 顶层为 **LLaMA-Factory 微调模块**（Fine-tuning Modules），覆盖五大标准流程：`Data Prepocess`（数据预处理）、`Model Template`（对话模板）、`Train Tuning`（训练调优）、`Inference Interface`（推理接口）、`Log Visual`（日志可视化）；
  - **微调算法层**（Fine-tuning Algorithm）：支持 `Full`（全参）、`LoRA`、`DoRA` 等；
  - **LoRA 后端引擎**（LoRA Backend Engine，标注主要适用于显存受限 GPU 环境 `mainly used in limited GPU(s)`）：在原有的 HuggingFace、Unsloth 之外新增 **KTransformers**；
  - **推理后端引擎**（Inference Backend Engine）：与 HuggingFace、SGLang、vLLM 并列支持 **KTransformers**。
- **右侧两大 GitHub 仓库卡片**：
  - `hiyouga/LLaMA-Factory`（ACL 2024，支持 100+ LLM 与 VLM 统一高效微调）：**61.3k Star**，**7.4k Fork**；
  - `kvcache-ai/ktransformers`（体验前沿 LLM 推理优化的灵活框架）：**15.3k Star**，**1.1k Fork**。

---

### Slide 54 · KTransformers LoRA SFT：与 HuggingFace 及 Unsloth 的性能对比

![Slide 54：在 14B DeepSeek-V2-Lite 与 671B DeepSeek-V3 上三大 LoRA 微调后端的吞吐与显存对比](/assets/slides/lec28-mooncake-ktransformers/slide-54.jpg)

- **页面标题**：KTransformers LoRA SFT：性能评测（KTransformers LoRA SFT: Performance）
- **实验说明**：在 LLaMA-Factory 中评测三种 LoRA 微调后端（`HuggingFace` 绿色、`Unsloth` 橙色、`KTransformers` 蓝紫色），测试两档规模模型（注：14B 图中显存柱按 $\times 10$ 缩放以同图展示）：
  1. **左图：14B DeepSeek-V2-Lite $\rightarrow$ 个性化助手（Personalize Assistant）**：
     - **训练吞吐量（Throughput, token/s）**：HuggingFace **303.58**、Unsloth **455.37**、KTransformers **530.38**（相比 HuggingFace 提速 **1.8×**，标注 `fast x1.8`）；
     - **GPU 显存占用（GPU Memory, GB）**：HuggingFace **32.12 GB**（4090-Level）、Unsloth **9.64 GB**、KTransformers 仅 **6.08 GB**（PC-Level，普通个人电脑即可运行，相比 HuggingFace 显存直降 **82% OFF**）。
  2. **右图：671B DeepSeek-V3 $\rightarrow$ 探索 AI 规模化（Explore AI Scaling）**：
     - **训练吞吐量（Throughput, token/s）**：HuggingFace 因模型过大无法在 4090 级环境运行（`Too Huge` $\times$），Unsloth 不支持该规模（`NOT Support` $\times$），**KTransformers 是唯一支持在 4090 级别显卡上微调的后端**（`ONLY ONE SUPPORT with 4090s` $\checkmark$），实测吞吐 **40.35 token/s**；
     - **GPU 显存占用（GPU Memory, GB）**：HuggingFace 需要高达 **1,400 GB**（H100-Level 集群），Unsloth 不支持，而 KTransformers 仅需 **70 GB** 显存（4090-Level 多卡工作站，仅为原显存需求的 **5% ONLY**）。

---

### Slide 55 · KTransformers LoRA SFT：现场演示占位页

![Slide 55：KTransformers LoRA SFT 现场演示过渡页](/assets/slides/lec28-mooncake-ktransformers/slide-55.jpg)

- **页面标题**：KTransformers LoRA SFT：演示（KTransformers LoRA SFT: Demo）
- **页面内容说明**：本页为课堂现场实时演示/视频播放的过渡占位页（主体留白），用于现场展示结合 LLaMA-Factory 启动 KTransformers LoRA 监督微调（SFT）并实时观察训练 loss 收敛与对话效果的全过程。

---

### Slide 56 · KTransformers LoRA SFT：风格化效果与医学问答基准评测

![Slide 56：三档模型微调资源开销、猫娘风格对话展示与 AfriMed-QA 医疗问答指标提升表](/assets/slides/lec28-mooncake-ktransformers/slide-56.jpg)

- **页面标题**：KTransformers LoRA SFT：风格化与基准评测性能（KTransformers LoRA SFT: Stylized and Benchmark Performance）
- **左侧三档超大规模 MoE 模型的本地微调资源与速度实测**：
  - **DeepSeek-V2-Lite-14B**：5 GB GPU VRAM + 30 GB CPU RAM，端到端吞吐 **227.6 token/s**；
  - **DeepSeek-V3/R1-671B**：70 GB GPU VRAM + 1.2 TB CPU RAM，端到端吞吐 **40.35 token/s**；
  - **Kimi-K2-1T**：81 GB GPU VRAM + 2.1 TB CPU RAM，端到端吞吐 **36.55 token/s**。
- **右上角**：猫娘风格微调前后的完整英文翻译对话终端截图（同 Slide 51）。
- **右下角：AfriMed-QA (SAQ) 医学简答题基准评测表**（验证 KTransformers LoRA 微调不仅能改变风格，也能在专业领域大幅提升客观指标）：

| 模型配置 | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| V2-Lite (no LoRA) | 13.58 | 11.12 | 9.10 | 7.23 | 22.48 | 7.81 | 11.73 |
| **KT-LoRA fine-tuned V2-Lite** | **35.90** | **27.63** | **22.99** | **19.15** | **35.25** | **17.50** | **28.44** |
| V3 base (no LoRA) | 12.75 | 10.27 | 8.05 | 5.99 | 20.33 | 5.65 | 10.11 |
| **KT-LoRA fine-tuned V3** | **42.42** | **34.12** | **28.95** | **24.54** | **41.97** | **22.37** | **33.28** |

---

### Slide 57 · 定制 KTransformers-FT（一）：准备与转换 BF16 基座模型

![Slide 57：检查模型权重精度并将 FP8/INT4 模型转换为 BF16 后填入 YAML 配置的操作指引](/assets/slides/lec28-mooncake-ktransformers/slide-57.jpg)

- **页面标题**：定制你的 KTransformers-FT：定制模型（Customize your KTransformers-FT: Customize model）
- **关键前提**：配置项 `model_name_or_path` **必须指向 BF16 格式的模型**（`model_name_or_path: must be BF16 model`）。
- **如何判断 HuggingFace 原始权重格式**（左侧两张仓库文件截图）：
  - `deepseek-ai/DeepSeek-V3`：总大小 $\approx 689\text{ GB}$，671B 参数 $\Rightarrow$ 原始发布为 **FP8** 格式（单参数约 1 字节）；
  - `deepseek-ai/DeepSeek-V2-Lite`：总大小 $\approx 32\text{ GB}$，14B 参数 $\Rightarrow$ 原始发布即为 **BF16** 格式（单参数约 2 字节）。
- **权重转换与配置步骤**：
  - 对于 FP8 发布的 DeepSeek-V3，参考官方仓库 <https://github.com/deepseek-ai/DeepSeek-V3> 中第 6 节 *How to Run Locally* 提供的转换脚本 `fp8_cast_bf16.py` 将 FP8 权重转换为 BF16：
    ```bash
    cd inference
    python fp8_cast_bf16.py --input-fp8-hf-path /path/to/fp8_weights --output-bf16-hf-path /path/to/bf16_weights
    ```
  - 同样地，**Kimi-K2 原始发布为 INT4 格式，也需要先转换为 BF16，再使用 KTransformers 进行微调**（Similarly, Kimi-K2 is INT4 format, need convert to BF16, then fine-tuning with KT）。
  - 将转换后的 BF16 模型目录填入 YAML 配置文件（右上角代码片段）：

```yaml
### model
model_name_or_path: opensourcerelease/DeepSeek-V3-bf16
trust_remote_code: true

### method
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 8
lora_target: all
```

---

### Slide 58 · 定制 KTransformers-FT（二）：配置 LoRA 与训练超参数

![Slide 58：LLaMA-Factory 微调 YAML 中 LoRA 参数含义及显存紧张/过拟合调优对照表](/assets/slides/lec28-mooncake-ktransformers/slide-58.jpg)

- **页面标题**：定制你的 KTransformers-FT：定制 LoRA 与训练参数（Customize your KTransformers-FT: Customize LoRA & Train）
- **右上角 YAML 配置示例**：

```yaml
### method
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 8
lora_target: all

### train
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1.0e-4
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
ddp_timeout: 180000000
resume_from_checkpoint: null
```

- **左上角：LoRA 核心参数说明表**：

| 参数名（Settings） | 作用说明（What it does） |
| :--- | :--- |
| `lora_rank` | 常用取值范围 `[4, 8, 16, 32]`；秩越高消耗越多显存，越适合大规模微调数据集。 |
| `lora_target` | 指定需要注入 LoRA 微调的目标网络层；选择更少的层可有效降低显存占用。 |

- **底部：常见训练问题调参指南**：

| 遇到的挑战（Challenge） | 推荐调整策略（How to Adjust） |
| :--- | :--- |
| **GPU 显存紧张**（GPU memory tight） | 设置 `per_device_train_batch_size=1` + `gradient_accumulation_steps=16` |
| **模型过拟合**（Model overfits） | 添加 `lora_dropout: 0.1` + 将 `num_train_epochs` 降至 `2` |

---

### Slide 59 · 定制 KTransformers-FT（三）：准备与注册自定义数据集

![Slide 59：三步完成 Alpaca JSON 数据构造、dataset_info.json 注册与 YAML 模板配置的流程指南](/assets/slides/lec28-mooncake-ktransformers/slide-59.jpg)

- **页面标题**：定制你的 KTransformers-FT：定制数据集（Customize your KTransformers-FT: Customize Dataset）
- **三步配置流程**：
  - **Step 1：按规范格式构造自有数据集**（参考 `LLaMA-Factory/data/alpaca_en_demo.json`）：
    ```json
    [
      {
        "instruction": "Describe a process of making crepes.",
        "input": "",
        "output": "Making crepes is an easy and delicious process! Here are step-by-step instructions..."
      },
      {
        "instruction": "Transform the following sentence using a synonym: The car sped quickly.",
        "input": "",
        "output": "The car accelerated rapidly."
      }
    ]
    ```
  - **Step 2：将数据集名称与路径注册至 `LLaMA-Factory/data/dataset_info.json`**：
    ```json
    {
      "identity": {
        "file_name": "identity.json"
      },
      "alpaca_en_demo": {
        "file_name": "alpaca_en_demo.json"
      },
      "alpaca_zh_demo": {
        "file_name": "alpaca_zh_demo.json"
      }
    }
    ```
  - **Step 3：在训练 YAML 中替换数据集名称并配置采样与输出项**（replace the default name with your data name）：
    ```yaml
    ### dataset
    dataset: identity
    template: deepseek
    cutoff_len: 2048
    max_samples: 100000
    overwrite_cache: true
    preprocessing_num_workers: 16
    dataloader_num_workers: 4

    ### output
    output_dir: saves/Kllama_deepseekV3
    logging_steps: 10
    save_steps: 500
    plot_loss: true
    overwrite_output_dir: true
    save_only_model: false
    report_to: none  # choices: [none, wandb, tensorboard, swanlab, mlflow]
    ```
- **右下角关键参数说明**（附 Supported Models 模板速查表，如 `DeepSeek (Code/MoE) -> deepseek`、`DeepSeek 2.5/3 -> deepseek3`、`ChatGLM3 -> chatglm3`、`Baichuan 2 -> baichuan2`、`Command R -> cohere`）：
  - `template`：**必须与预训练基座模型匹配**（must fit the pre-trained model）；
  - `cutoff_len`：用于截断超长文本序列（truncates long texts）；
  - `max_samples`：调试阶段可设为 `100`，正式全量训练时设为 `None`（set 100 for debug, None for full training）。

---

### Slide 60 · 定制 KTransformers-FT（四）：编写 KT-Optimize 算子替换规则

![Slide 60：KTransformers YAML 算子替换规则正则表达式示例、多卡放置配置与支持算子清单](/assets/slides/lec28-mooncake-ktransformers/slide-60.jpg)

- **页面标题**：定制你的 KTransformers-FT：定制 KT 优化规则（Customize your KTransformers-FT: Customize KT-Optimize）
- **什么是 KT 优化规则？**（What is KT Optimize Rule?）：
  - KTransformers 提供一系列高性能异构算子，按照用户编写的 YAML 优化规则通过正则表达式匹配并替换原始模型算子（KTransformers offers high-performance operators, which replace the original model operators following our optimization rules）。
- **右上角主配置开启 KTransformers 后端**：

```yaml
### ktransformers
use_kt: true  # use KTransformers as LoRA sft backend
kt_optimize_rule: examples/kt_optimize_rules/DeepSeek-V3-Chat-sft-amx-multi-gpu.yaml
cpu_infer: 32
chunk_size: 8192
```

- **左侧规则 YAML 示例**（展示正则表达式匹配、SFT 专家并行算子替换以及多卡分片放置）：

```yaml
- match:
    name: "^model\\.layers\\.(0|[1-9]|[12][0-9])\\.mlp\\.experts$"  # Regular Expression（匹配第 0–29 层）
  replace:
    class: ktransformers.operators.experts.KTransformersExperts
    kwargs:
      prefill_device: "cuda:0"
      prefill_op: "KExpertsTorch"
      generate_device: "cpu"
      generate_op: "KSFTExpertsCPU"   # Expert-Parallel Operator with SFT
      out_device: "cuda:0"
      backend: "AMXInt8"  # or "AMXBF16" or "llamafile" (default)
  recursive: False  # don't recursively inject submodules of this module

# 不同网络层放置到不同的 CUDA 设备上（Different layer place on different cuda device）
- match:
    name: "^model\\.layers\\.([3456][0-9])\\.mlp\\.experts$"  # 匹配第 30–69 层
    out_device: "cuda:1"
```

- **右下角：KTransformers 支持的部分算子表**（KT Support Operators (Partly)）：

| 匹配模块（match） | 替换类（replace） | 可选后端（backends） | 说明（descriptions） |
| :--- | :--- | :--- | :--- |
| `Linear` | `KTransformersLinear` | `KLinearMarlin` / `KLinearTorch` / `KLinearCPUInfer` / `KLinearFP8` | Marlin 后端 / PyTorch 后端 / llamafile 后端 / Triton `fp8_gemm` 内核（需 GPU 支持 FP8 计算） |
| `experts` | `KTransformersExperts` | `KExpertsTorch` / `KExpertsMarlin` / `KExpertsCPU` | PyTorch 后端 / Marlin 后端 / llamafile 后端 |
| `Attention` | `KDeepseekV2Attention` | `KDeepseekV2Attention` | MLA 注意力实现 |
| `MoE` | `KMistralSparseMoEBlock` / `KDeepseekV2MoE` | `KQwen2MoeSparseMoEBlock` / `KDeepseekV2MoE` | 分别对应 Qwen2 与 DeepSeekV2 的 MoE 实现 |
| `Model` | `KQwen2MoeModel` / `KDeepseekV2Model` | `KQwen2MoeModel` / `KDeepseekV2Model` | 分别对应 Qwen2 与 DeepSeekV2 顶层模型 |
| `RoPE` | `RotaryEmbedding` / `YarnRotaryEmbedding` | `RotaryEmbedding` / `YarnRotaryEmbedding` | 旋转位置编码模块 |

---

### Slide 61 · KT-FT 核心技术（一）：KT-Attention（KTLinearLora 混合继承设计）

![Slide 61：KTransformersLinearLora 多重继承类图与同时保留 KT 加速和 LoRA 反向计算图机制](/assets/slides/lec28-mooncake-ktransformers/slide-61.jpg)

- **页面标题**：KT-FT 核心技术第一部分：KT-Attention（KT-FT Tech Part I: KT-Attention (KTLinearLora)）
- **设计目标**：**同时保留 KTransformers 与 LoRA 双方注入的特性**（Retaining the inserted features of both KT and LoRA）。
- **中部类继承与注入机制图**：
  - `torch.nn.Module` 被 **PyTorch 计算图捕获**（Capture by Torch Compute Graph），其子类 `BaseInjectedModule` 接收 `KT_inject`（来自左侧框架的 Module Injection）；
  - `ABC` 抽象基类派生出 `KLinearBase` 与 PEFT 的 `BaseTunerLayer`；
  - `KTransformersLinear` 继承自 `BaseInjectedModule` 与 `KLinearBase`（承载 **KT Features**）；`LoraLayer` 继承自 `BaseTunerLayer` 并接收针对 `Linear LoRA target_modules` 的 `LoRA_inject`（承载 **LoRA Features**）；
  - 最终构建的 **`KTransformersLinearLora`** 同时多重继承自 `KTransformersLinear` 与 `LoraLayer`，由 `KT load` 加载权重，既保留 KTransformers 的高效算子注入，又完整支持 LoRA 梯度回传。
- **右侧 PyTorch 反向计算图剖面**：标注注意力模块中 `KV_a`、`Q`、`O` 投影替换为 `KTLinearLora`，`KV_b` 使用 `Lora.Linear`，中间无缝衔接 **FlashAttention Backward** 算子。

---

### Slide 62 · KT-FT 核心技术（二）：KT-MoE 反向传播与 CPU 卸载优化

![Slide 62：KT-MoE 在 CPU 端执行反向传播从而极大精简 Torch 计算图的对比与性能实测表](/assets/slides/lec28-mooncake-ktransformers/slide-62.jpg)

- **页面标题**：KT-FT 核心技术第二部分：KT-MoE 反向传播（KT-FT Tech Part II: KT-MoE (backward)）
- **计算图对比分析**（In torch compute graph）：
  - **在 CPU 端完成 MoE 的反向传播计算，不在 PyTorch 自动微分计算图中展开海量专家子图**（Compute the backward of MoE in CPU, not seen in torch compute graph）。
  - 左侧图展示 **KT-MoE** 精简紧凑的 PyTorch 计算图（整个 MoE 层封装为单个自定义算子节点，红色小框标出）；右侧图对比 **Torch-MoE**，其 `layer1-MoE` 在计算图中展开为极其庞大冗长的专家节点森林，调度与显存开销巨大。
- **右上角实测硬件平台与每层性能数据**：
  - 测试环境：`MoE: AMX + Intel(R) Xeon(R) Platinum 8488C + 2 × RTX 4090 (48 GB VRAM)`

| 阶段 | 实测算力（TFLOPS） | 单层耗时（Time/layer） |
| :--- | :---: | :---: |
| **前向传播（Forward）** | **9.53** | **50.6 ms** |
| **反向传播（Backward）** | **11.09** | **67.4 ms** |

- **右下角三大底层特性**：
  - 支持 **AMX / llamafile** CPU 加速后端（Support AMX/llamafile）；
  - 支持 **NUMA** 多路内存亲和性优化（Support NUMA）；
  - 支持 **前向缓存**（Support forward cache），避免反向传播时重复计算激活值。

---

### Slide 63 · KT-FT 核心技术（三）：多卡协同（KTrainer & KAccelerate）

![Slide 63：KTrainer 与 KAccelerate 多 GPU 模型并行微调架构及 Qwen3MoE-235B 和 Kimi-K2-1000B 实测](/assets/slides/lec28-mooncake-ktransformers/slide-63.jpg)

- **页面标题**：KT-FT 核心技术第三部分：KT 多 GPU 支持（KT-FT Tech Part III: KT-multi-GPU (KTrainer & KAccelerate)）
- **核心动机**（Motivation）：DeepSeek-V3-671B 在 KTransformers 微调中需要约 **70 GB VRAM**，超出了单张消费级显卡容量，因此必须跨 **2 张及以上 RTX 4090** 分布放置（DeepSeek-V3-671B requires 70G VRAM in KT, needs to place on 2 or more RTX 4090）。
- **核心改造：构建 `KTrainer` 与 `KAccelerate` 两个定制类**（Construct Class KTrainer & KAccelerate）：
  1. **保留 KT 放置策略**：防止原生 HuggingFace `transformers` 在启动训练时自动把整个模型搬运到单张 GPU 上，严格维持 KTransformers 的异构跨卡放置（Avoid transformers carry model to single-gpu, keep KT placement）；
  2. **`KTrainer`**：在多 GPU 环境下强制使用 **模型并行**（ModelParallel），禁用 **数据并行**（DataParallel）（Use ModelParallel, forbid DataParallel for multi-gpu）；
  3. **`KAccelerate`**：仅将标量 `loss` 归集至 `cuda:0`，其余所有模型参数与激活张量保持原地分布在多张 GPU 上（loss move to cuda:0, other tensor remain in multi-gpu）。
- **底部两大超大规模模型实测结果**（Test Result，附实时终端日志与 `nvitop` 监控截图）：
  - **Qwen3MoE-235B**：仅需 **16 GB GPU VRAM + 455 GB CPU DRAM**，微调目标 `target_module: QKVO + shared experts + FFN`，端到端训练速度：$512 \times 8 / 119 = \mathbf{34.4\text{ token/s}}$；
  - **Kimi-K2-1000B（1 万亿参数）**：仅需 **81 GB GPU + 1.9 TB CPU + 200 GB swap**，微调目标 `target_module: QKVO + shared experts + FFN`，端到端训练速度：$512 \times 8 / 115 = \mathbf{35.6\text{ token/s}}$。

---

### Slide 64 · KTransformers 推理架构：与 SGLang 融合的多卡混合专家服务引擎

![Slide 64：KTransformers 混合专家后端与 SGLang 多 GPU 张量并行融合推理架构图](/assets/slides/lec28-mooncake-ktransformers/slide-64.jpg)

- **页面标题**：KTransformers 推理：总体框架（KTransformers Inference: Overview Framework）
- **核心动机**（Motivation）：**将更多专家放置到 GPU 上 $\rightarrow$ 在 CPU 内存带宽受限时减少 CPU 访存次数**（more experts placed on GPUs $\rightarrow$ fewer CPU memory accesses under bandwidth bottleneck）。
- **左侧架构复用**：基于 DeepSeek-V3 算术强度感知划分（MLA Attention ~5B 高强度、Norm/Linear/Shared Experts ~17B 中强度驻留 GPU；Routed Experts ~654B 低强度卸载至 CPU，并在多卡有余量时将部分热门/高负载路由专家放回 GPU）。
- **右侧双引擎融合架构（KTransformers + SGLang）**：
  - **混合专家后端**（Hybrid Expert Backend，由 KTransformers 提供）：融合 **AMX 优化 CPU 内核** 与 **面向 MoE 的 CPU/GPU 混合专家并行**（AMX-optimized CPU kernels + CPU/GPU Hybrid Expert Parallelism for MoE）；
  - **多 GPU 混合服务引擎**（Multi-GPU Hybrid Serving Engine，由 SGLang 提供）：提供 **多 GPU 张量并行**（Multi-GPU Tensor Parallelism），并在统一服务 API 下无缝混合调度不同硬件后端（Mixes different backends under one API）。

---

### Slide 65 · KTransformers 推理：现场演示占位页

![Slide 65：KTransformers 推理现场演示过渡页](/assets/slides/lec28-mooncake-ktransformers/slide-65.jpg)

- **页面标题**：KTransformers 推理：演示（KTransformers Inference: Demo）
- **页面内容说明**：本页为课堂现场实时演示/视频播放的过渡占位页（主体留白），用于演示通过 SGLang + KTransformers 启动超大规模 MoE 模型的 CPU/GPU 混合推理服务并进行实时对话与吞吐观测。

---

### Slide 66 · KTransformers 推理：单卡与多卡端到端性能评测

![Slide 66：原生单卡 KTransformers 对比基线与 SGLang+KTransformers 1–8 卡混合推理吞吐扩展图](/assets/slides/lec28-mooncake-ktransformers/slide-66.jpg)

- **页面标题**：KTransformers 推理：性能表现（KTransformers Inference: Performance）
- **左侧：原生 KTransformers —— 单 GPU + CPU**（Native KTransformers: single-GPU+CPU）：
  - 展示论文 Figure 12 解码速度对比柱状图（涵盖 BF16/FP16 与量化版 DS-3、DS-2、QW-2）；
  - 总结：KTransformers 得益于大幅降低 CPU/GPU 协同开销，最高实现 **4× 加速**（KTransformers gains to reduced CPU/GPU coordination overhead, reaching up to 4× speedup）。
- **右侧：SGLang + KTransformers —— 多 GPU + CPU**（SGLang+KTransformers: multi-GPU+CPU）：
  - **测试配置**：`DeepSeek-V3 (int4)` 运行于 `8 × L20 GPUs + Dual Intel Xeon Gold 6454S`，输入长度 128 tokens，输出长度 512 tokens；
  - **不同 GPU 数量与并发度（Concurrency = 1 vs. 8）下的总吞吐量（Throughput, tokens/s）**：

| 硬件配置 | Concurrency = 1 | Concurrency = 8 |
| :--- | :---: | :---: |
| **1 GPU + CPU** | 24.9 tokens/s | 41.2 tokens/s |
| **2 GPU + CPU** | 25.2 tokens/s | 47.9 tokens/s |
| **4 GPU + CPU** | 28.7 tokens/s | 70.3 tokens/s |
| **8 GPU + CPU** | 31.5 tokens/s | **150.3 tokens/s** |

  - 总结：在同一节点上，**8-GPU 配置相比 1-GPU 配置实现了 264% 的吞吐量提升**（$(150.3 - 41.2) / 41.2 \approx 264.8\%$，The same 8-GPU configuration achieves a 264% throughput gain compared to 1 GPU）。

---

### Slide 67 · KTransformers 推理实战（一）：准备与转换模型权重

![Slide 67：通过魔搭下载预量化权重或脚本转换 HuggingFace 权重并传入 SGLang 启动参数的步骤](/assets/slides/lec28-mooncake-ktransformers/slide-67.jpg)

- **页面标题**：KTransformers 推理：实践教程（KTransformers Inference: Practice Tutorial）
- **Step 1：准备模型权重**（Prepare the model weights），提供两种方式任选其一（OR）：
  - **方式 1（Method 1）**：直接从魔搭社区（ModelScope）下载已转换好的量化权重：<https://modelscope.cn/profile/ApproachingAI2024>（截图展示 `ApproachingAI2024/bge-m3-FP16`、`ApproachingAI2024/DeepSeek-R1-NextN` 等仓库）。
  - **方式 2（Method 2）**：从 HuggingFace 下载原始模型，并使用官方脚本 <https://github.com/kvcache-ai/ktransformers/blob/main/kt-kernel/scripts/convert_cpu_weights.py> 转换为 CPU AMX 所需的离线布局与量化权重：
    ```bash
    python scripts/convert_cpu_weights.py \
      --input-path /mnt/data/models/Qwen3-235B-A22B-Instruct-2507 \
      --input-type bf16 \
      --output /mnt/data/models/Qwen3-235B-A22B-Instruct-2507-INT8 \
      --quant-method int8
    ```
- **右上角完整 SGLang 启动命令示例**（紫色框标出 `--model` 指向原模型目录、`--kt-weight-path` 指向转换后的 CPU 量化权重目录）：

```bash
CUDA_VISIBLE_DEVICES=1,2 python -m sglang.launch_server \
  --host 0.0.0.0 \
  --port 8000 \
  --model /mnt/data/models/Qwen3-235B-A22B-Instruct-2507 \
  --kt-weight-path /mnt/data/models/Qwen3-235B-A22B-Instruct-2507-INT8 \
  --kt-method AMXINT8 \
  --kt-cpuinfer 64 \
  --kt-threadpool-count 2 \
  --kt-num-gpu-experts 1 \
  --kt-max-deferred-experts-per-token 2 \
  --mem-fraction-static 0.92 \
  --chunked-prefill-size 2048 \
  --served-model-name Qwen3-235B-A22B \
  --enable-mixed-chunk \
  --max-running-requests 4 \
  --max-total-tokens 512 \
  --tensor-parallel-size 2 \
  --enable-p2p-check \
  --disable-shared-experts-fusion
```

---

### Slide 68 · KTransformers 推理实战（二）：启动 SGLang 服务与核心参数调优

![Slide 68：SGLang 启动命令中 KT 性能/精度参数与防 CUDA OOM 参数详解](/assets/slides/lec28-mooncake-ktransformers/slide-68.jpg)

- **页面标题**：KTransformers 推理：实践教程 —— Step 2：启动 SGLang 服务（Step2: Launch the SGLang server）
- **右上角：决定运行速度与精度的 KT 关键参数**（KT settings about run faster/ more precise）：
  - `--kt-method`：选 `AMXINT4` 可获更高吞吐，选 `AMXINT8` 精度更高；若 CPU 不支持 AMX 指令集，可选 `LLAMAFILE`；
  - `--kt-cpuinfer`：分配给推理的 CPU 核心数——**CPU 核心越多 $\rightarrow$ MoE 计算吞吐越高**（More CPU cores $\rightarrow$ higher MoE throughput）；
  - `--kt-threadpool-count`：线程池数量，应设为 **服务器的 NUMA 节点数量**（The number of NUMA nodes）；
  - `--kt-num-gpu-experts`：常驻于 GPU 显存中的专家数量——**GPU 专家越多 $\rightarrow$ 计算越快，但所需 GPU 显存也越高**（More gpu-experts $\rightarrow$ faster calculation, but higher GPU VRAM needs）。
  - （命令中同时包含 `--kt-max-deferred-experts-per-token 2`，用于控制每个 token 最大延迟专家数。）
- **右下角：应对 CUDA OOM（显存溢出）的 SGLang 关键参数**（SGL settings if you deal with CUDA OOM）：
  - `--mem-fraction-static`（简写 `--mem-frac...`）：若出现 OOM，调小该比例以减少静态预分配的 KV Cache 显存；
  - `--chunked-prefill-size`：若在 Prefill 阶段出现 OOM，将其调小至 `2048` 或 `4096`；
  - `--max-running-requests`：若在 Decoding 阶段出现 OOM，降低最大并发请求数；
  - `--max-total-tokens`：若业务不涉及超长提示词，调低该上限以防止 OOM。
- **更多原生 SGLang 参数参考**：<https://docs.sglang.ai/references/faq.html>

---

### Slide 69 · KTransformers 推理实战（三）：OpenAI 兼容 API 调用与压测基准

![Slide 69：通过 Python HTTP POST 调用 OpenAI 兼容接口及运行 sglang.bench_serving 压测结果展示](/assets/slides/lec28-mooncake-ktransformers/slide-69.jpg)

- **页面标题**：KTransformers 推理：实践教程（KTransformers Inference: Practice Tutorial）
- **核心说明**：启动 SGLang 服务后，模型对外暴露完全 **兼容 OpenAI 规范的 Chat Completions API**（After launch the sglang server, the model exposes an OpenAI-compatible Chat Completions API）。
- **左侧：通过 HTTP POST 发送推理请求的 Python 示例**（Just send HTTP requests to call the server by POST）：

```python
import requests

server_host_address = "http://127.0.0.1:8000"
chat_completion_endpoint = f"{server_host_address}/v1/chat/completions"

request_headers = {
    "Content-Type": "application/json"
}

request_payload = {
    "model": "Qwen3-235B-A22B",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Please introduce KTransformers."}
    ],
    "max_tokens": 256,
    "temperature": 0.7,
    "stream": False
}

http_response = requests.post(chat_completion_endpoint, headers=request_headers, json=request_payload)
http_response.raise_for_status()

response_json_content = http_response.json()
assistant_message_content = response_json_content["choices"][0]["message"]["content"]

print(assistant_message_content)
```

- **中间与右侧：使用 SGLang 内置压测工具 `bench_serving`**（Use the bench_serving in sglang）：

```bash
python -m sglang.bench_serving \
  --backend sglang \
  --host 127.0.0.1 \
  --port 30000 \
  --num-prompts 1000 \
  --model models/DeepSeek-R1-0528-GPU-weight
```

- **右侧压测输出报告示例（Serving Benchmark Result）**：
  - 汇总统计：Backend `sglang`，Traffic request rate `inf`，Successful requests `10`，Benchmark duration `177.11 s`，Total input tokens `1997`，Total generated tokens `2354`（retokenized `2349`），Request throughput `0.06 req/s`，Input token throughput `11.28 tok/s`，Output token throughput `13.29 tok/s`，Total token throughput `24.57 tok/s`，Concurrency `5.86`；
  - 端到端延迟（End-to-End Latency）：Mean `103867.77 ms`，Median `116207.06 ms`；
  - 首字延迟（Time to First Token, TTFT）：Mean `73474.43 ms`，Median `68896.86 ms`，P99 `148945.34 ms`；
  - 单输出 token 延迟（TPOT, excl. 1st token）：Mean `129.39 ms`，Median `70.35 ms`，P99 `513.43 ms`；
  - 字间延迟（Inter-Token Latency, ITL）：Mean `129.66 ms`，Median `70.04 ms`，P95 `125.38 ms`，P99 `140.76 ms`，Max `111682.53 ms`。

---

### Slide 70 · 致谢与 KVCache.AI 开源主页

![Slide 70：致谢页与 kvcache-ai GitHub 组织置顶仓库展示](/assets/slides/lec28-mooncake-ktransformers/slide-70.jpg)

- **页面标题**：致谢！（Thanks!）
- **GitHub 组织主页截图（`kvcache.ai`）**：
  - 组织简介：KVCache.AI 是清华大学 MADSys 实验室与顶尖产业合作伙伴共同推进的联合研究项目，聚焦高效大语言模型推理服务（KVCache.AI is a joint research project between MADSys and top industry collaborators, focusing on efficient LLM serving）；
  - 联系与主页：903 followers · <https://madsys.cs.tsinghua.edu.cn/> · `zhang_mingxing@mail.tsinghua.edu.cn`
  - **置顶开源仓库（Pinned）**：
    1. **Mooncake**（C++ · 4.1k Stars · 388 Forks）：Mooncake is the serving platform for Kimi, a leading LLM service provided by Moonshot AI；
    2. **ktransformers**（Python · 15.2k Stars · 1.1k Forks）：A Flexible Framework for Experiencing Cutting-edge LLM Inference Optimizations；
    3. **TrEnv-X**（Go · 58 Stars）。
- **底部开源地址**：<https://github.com/kvcache-ai>
