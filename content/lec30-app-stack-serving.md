## 一、课程导览与 LLM 应用技术栈全景

### Slide 01 · 课程主题：大语言模型推理服务（LLM Serving）

![Slide 01：课程主题与大语言模型推理服务](/assets/slides/lec30-app-stack-serving/slide-01.jpg)

**11868 LLM Systems：大语言模型推理服务**（LLM Serving）

- **主讲人**：Lei Li（李磊）
- **所属机构**：卡内基梅隆大学（Carnegie Mellon University）语言技术研究所（Language Technologies Institute, LTI）
- **课程编号**：CMU 11-868 LLM Systems

---

### Slide 02 · 本讲核心议题（上半场导引）

![Slide 02：本讲两大核心议题](/assets/slides/lec30-app-stack-serving/slide-02.jpg)

**今日主题**（Today's Topic）：

1. **大语言模型应用架构**（Architectures for LLM Applications）—— 当前高亮聚焦的上半场主题；
2. **大语言模型推理服务框架**（Frameworks for LLM Serving）—— 下半场主题（本页以灰色显示，将在 Slide 19 起展开）。

---

### Slide 03 · LLM 应用技术栈全貌（a16z 参考架构）

![Slide 03：a16z LLM 应用技术栈全貌](/assets/slides/lec30-app-stack-serving/slide-03.jpg)

本页引用 Andreessen Horowitz（a16z）经典的 **LLM 应用技术栈**（LLM App Stack）参考架构图（来源：https://a16z.com/emerging-architectures-for-llm-applications/），完整刻画生产级大语言模型应用的组件分层与数据流向：

- **图例说明**（LEGEND）：
  - **灰色方框**：代表技术栈中的关键功能组件，并列出代表性工具/系统；
  - **四类有向箭头**表示数据在技术栈中的流动：
    - **黑色虚线箭头**：应用开发者提供的上下文数据（Contextual data），用于约束和引导 LLM 输出；
    - **黑色实线箭头**：发送给 LLM 的提示词与少样本示例（Prompts and few-shot examples）；
    - **蓝色实线箭头**：终端用户提交的查询请求（Queries submitted by users）；
    - **红色实线箭头**：最终返回给用户的模型输出结果（Output returned to users）。
- **核心组件与代表系统**：
  - **上下文数据接入层**（顶部）：
    - **Data Pipelines**（数据流水线）：Databricks、Airflow、Unstructured 等，接收外部 `Contextual data`；
    - **Embedding Model**（嵌入模型）：OpenAI、Cohere、Hugging Face，将文本块向量化；
    - **Vector Database**（向量数据库）：Pinecone、Weaviate、Chroma、pgvector，存储并检索上下文向量。
  - **提示词调试与核心编排层**（中部）：
    - **Playground**（提示词试验场）：OpenAI、nat.dev、Humanloop，接收 `Prompt / Few-shot examples`；
    - **Orchestration**（编排层）：Python/DIY、LangChain、LlamaIndex、ChatGPT，处于全栈中枢位置，承接用户查询、提示词模板、向量检索与外部工具；
    - **APIs/Plugins**（外部 API 与插件）：Serp、Wolfram、Zapier 等，由编排层与向量检索链路调用。
  - **应用托管与推理辅助中间件层**（中下部）：
    - **App Hosting**（应用托管）：Vercel、Steamship、Streamlit、Modal，负责承接前端 `Query` 并返回 `Output`；
    - **LLM Cache**（LLM 缓存）：Redis、SQLite、GPTCache；
    - **Logging/LLMOps**（日志与可观测性）：Weights & Biases、MLflow、PromptLayer、Helicone；
    - **Validation**（输出校验与安全护栏）：Guardrails、Rebuff、Guidance、LMQL。
  - **底层模型 API 与托管层**（右下角 `LLM APIs and Hosting` 大框）：
    - **Proprietary API**（闭源专有 API）：OpenAI、Anthropic；
    - **Open API**（开源模型托管 API）：Hugging Face、Replicate；
    - **Cloud Provider**（通用云厂商）：AWS、GCP、Azure、CoreWeave；
    - **Opinionated Cloud**（面向 AI 定制的专用云）：Databricks、Anyscale、Mosaic、Modal、Runpod 等。

---

### Slide 04 · LLM 应用技术栈的三大阶段划分

![Slide 04：LLM 应用技术栈的三大阶段划分](/assets/slides/lec30-app-stack-serving/slide-04.jpg)

本页在 a16z 全景架构图上以黑、蓝、红三种颜色的闭合边界框，将整个 **LLM 应用技术栈**（LLM App Stack）清晰划分为三个核心工程阶段：

1. **数据预处理与向量嵌入**（Data Preprocessing / Embedding，黑色边界框）：覆盖 `Contextual data`、`Data Pipelines`、`Embedding Model`、`Vector Database`，并与中枢 `Orchestration` 相连；
2. **提示词构建与检索**（Prompt Construction / Retrieval，蓝色边界框）：覆盖 `Prompt / Few-shot examples`、`Playground`、`Orchestration`、`Embedding Model`、`Vector Database`、`APIs/Plugins` 以及前端 `Query` 到编排层的请求接入路径；
3. **提示词执行与推理服务**（Prompt Execution / Inference，红色边界框）：覆盖 `Query`、`App Hosting`、`Output`、`Orchestration`、`LLM Cache`、`Logging/LLMOps`、`Validation` 以及整个 `LLM APIs and Hosting`（专有 API、开源 API、通用云、专用云）推理执行链路。

---

## 二、LLM 应用架构拆解：数据预处理、提示词编排与推理执行

### Slide 05 · 阶段一总览：数据预处理与向量嵌入

![Slide 05：阶段一数据预处理与向量嵌入范围定位](/assets/slides/lec30-app-stack-serving/slide-05.jpg)

**1. 数据预处理与向量嵌入**（Data Preprocessing / Embedding）

本页在全景架构图中单独以黑色边界框高亮第一阶段所涉及的组件边界：原始上下文数据（`Contextual data`）首先进入 **Data Pipelines** 完成抽取、清洗与切片，再经由 **Embedding Model** 编码为稠密语义向量，写入 **Vector Database** 建立索引，并通过虚线上下文数据流与中枢 **Orchestration** 交互，为后续检索增强生成（RAG）提供高质量的领域知识底座。

---

### Slide 06 · 阶段一核心组件：数据流水线（Data Pipelines）

![Slide 06：数据流水线与 Databricks Delta Live Tables 示例](/assets/slides/lec30-app-stack-serving/slide-06.jpg)

**1. 数据预处理与向量嵌入**（Data Preprocessing / Embedding）

- **数据流水线**（Data Pipelines）：
  - 包含数据加载器（loaders）、文档解析器（parsers）与数据预处理模块（preprocessing）；
  - 代表性工具：Databricks、Airflow 与 Unstructured。

下方以 Databricks 工作流架构为例，展示典型多源数据流水线的端到端处理拓扑：

- **上路分支**：`Order data`（订单数据） $\rightarrow$ `Delta Live Tables pipeline` $\rightarrow$ `Prepared data`（预处理完成的数据）；
- **下路分支**：`Clickstream data`（点击流数据） $\rightarrow$ `Delta Live Tables pipeline` $\rightarrow$ `Sessionized data`（会话化数据）；
- **汇聚与特征工程**：两路数据汇合至 `Join order and clickstream data`（关联订单与点击流数据） $\rightarrow$ `Extract features`（特征提取）；
- **下游消费**：特征分流输出至上方的 `Persist features`（持久化特征库）与下方的 `Train model`（模型训练）。

---

### Slide 07 · 阶段一核心组件：嵌入模型（Embedding Model）

![Slide 07：嵌入模型选型对比](/assets/slides/lec30-app-stack-serving/slide-07.jpg)

**1. 数据预处理与向量嵌入**（Data Preprocessing / Embedding）

- **嵌入模型**（Embedding Model）：
  - 不同嵌入模型各有其适用场景与工程优势（Different models have their own advantages）：
  - **OpenAI**：效果出色且调用成本低廉（Effective but cheap）；
  - **Cohere**：更加专注于语义嵌入与检索表征能力（Focus more on embeddings）；
  - **Hugging Face**：丰富的开源模型生态，支持自托管与灵活定制（Open-source）；
  - **自定义嵌入模型**（Customer Embedding，原词指 Custom Embedding）：例如基于 **BERT** 等预训练编码器在特定领域语料上微调得到的专属向量化模型。

---

### Slide 08 · 阶段一核心组件：向量数据库（Vector Database）机制

![Slide 08：向量数据库存储、索引与查询工作流](/assets/slides/lec30-app-stack-serving/slide-08.jpg)

**1. 数据预处理与向量嵌入**（Data Preprocessing / Embedding）

- **向量数据库**（Vector Database）：
  - 针对高维向量嵌入的独特数据结构，提供专门优化的存储与近邻查询能力（Offer optimized storage and query capabilities for the unique structure of vector embeddings）。

下方图示拆解了向量数据库的外部交互链路（左图）与内部处理流水线（右图红框放大视图）：

- **左图（端到端检索闭环）**：
  - 知识内容（`Content`，绿色菱形）与应用程序发起的查询（`Application`，蓝色菱形，标注 `Query`）均经过同一个 `Embedding Model`（红色菱形），转化为高维浮点数向量 `Vector Embedding [1.25, 0.76, ..., 0.34]`（黄色矩形）；
  - 向量写入或输入至 `Vector Database`（灰色圆角容器），数据库在向量空间中执行近似最近邻（ANN）搜索（图中黄色圆形高亮圈定与查询向量最相近的一组紫色向量点）；
  - 检索到的最相关条目作为 `Query Result` 返回给 `Application`。
- **右图（向量数据库内部流水线）**：
  - 批量嵌入向量（`Vectors`） $\rightarrow$ `Indexing`（索引构建，如 HNSW、IVF 等数据结构） $\rightarrow$ 持久化至 `Vector Database`（蓝色圆柱体） $\rightarrow$ 线上执行 `Querying`（向量相似度查询） $\rightarrow$ `Post-Processing`（后处理，如元数据过滤、重排序等）。

---

### Slide 09 · 阶段一核心组件：主流向量数据库生态

![Slide 09：主流向量数据库对比](/assets/slides/lec30-app-stack-serving/slide-09.jpg)

**1. 数据预处理与向量嵌入**（Data Preprocessing / Embedding）

- **向量数据库**（Vector Database）代表系统：
  - **Pinecone**：全托管云原生向量数据库服务（Fully cloud-hosted，幻灯片原文拼作 `clound-hosted`）；
  - **Chroma**：面向本地开发与轻量级部署的本地向量管理工具（Local vector management）；
  - **Faiss**：由 Meta 开源的高性能稠密向量相似度检索与聚类库（by Meta）；
  - **Weaviate**：功能完备的开源向量数据库引擎（Open-source）。

---

### Slide 10 · 阶段二总览：提示词构建与检索

![Slide 10：阶段二提示词构建与检索范围定位](/assets/slides/lec30-app-stack-serving/slide-10.jpg)

**2. 提示词构建与检索**（Prompt Construction / Retrieval）

本页在全景架构图中以蓝色边界框标出第二阶段的覆盖范围：从开发者在 **Playground** 中调试的提示词与少样本示例（`Prompt / Few-shot examples`），到用户发起的 `Query`，均汇入核心 **Orchestration** 编排层；编排层按需调用 **Embedding Model** 对查询编码、向 **Vector Database** 检索上下文切片，并对接外部 **APIs/Plugins** 获取实时信息，最终动态拼装出送往 LLM 的完整上下文提示词。

---

### Slide 11 · 阶段二核心组件：编排层（Orchestration）的五大职责

![Slide 11：LLM 编排层的核心能力与职责](/assets/slides/lec30-app-stack-serving/slide-11.jpg)

**2. 提示词构建与检索**（Prompt Construction / Retrieval）

- **编排层：提示词优化与工程化**（Orchestration: Prompt Optimization/Engineering）：
  - 抽象并封装提示词链式调用（prompt chaining）中的大量底层细节；
  - 统一对接各类外部 API 与工具接口（Interface with external APIs）；
  - 从向量数据库中检索与当前任务相关的上下文数据（Retrieve contextual data from vector databases）；
  - 在多轮 LLM 调用之间维护会话记忆与状态（Maintain memory across multiple LLM calls）；
  - 输出单条提示词或一组有序提示词序列，提交给后端 LLM 执行（Output a prompt, or a series of prompts, to submit to an LLM）。

右侧概念图概括了 **LLM ORCHESTRATION** 的四大核心维度：

1. **Prompting LLMs**（构造与管理大模型提示词）；
2. **Chaining LLMs**（串联多步大模型调用链）；
3. **Managing LLM Resources**（统一调度与管理大模型资源）；
4. **Monitoring LLM Resources**（持续监控大模型运行状态与资源消耗）。

---

### Slide 12 · 阶段二核心组件：主流编排框架（LlamaIndex 与 LangChain）

![Slide 12：LlamaIndex 与 LangChain 及 RAG 记忆编排流程](/assets/slides/lec30-app-stack-serving/slide-12.jpg)

**2. 提示词构建与检索**（Prompt Construction / Retrieval）

- **编排框架**（Orchestration）：
  - **LlamaIndex**：专为构建搜索与检索增强型应用而设计（Specially designed for building search and retrieval applications）；
  - **LangChain**：面向广泛类型 LLM 应用的通用编排框架（A general-purpose framework for a wide variety of applications）。

下方流程图展示了检索增强与多轮记忆融合的标准编排机制（红色箭头标示 LangChain/LlamaIndex 对检索与上下文组装的编排控制）：

- 输入的用户问题（`Question`）同时触发三条路径：
  1. **上方可选检索路径**（`Retrieval (Optional)` 虚线框）：根据 `Question` 查询外部 `Storage`（存储/向量库），召回多段相关文档块 `Retrieved Chunks`；
  2. **中间直通路径**：保留原始 `Question` 本身；
  3. **下方记忆路径**（`Memory`）：读取历史多轮对话上下文记忆。
- 三路信息经大括号汇聚整合为最终的 `Prompt`，送入 `LLM` 推理生成 `Answer`；
- 生成的 `Answer` 除返回给用户外，同时沿底部反馈回路写回 `Memory`，供下一轮对话持续引用。

---

### Slide 13 · 阶段三总览：提示词执行与模型推理

![Slide 13：阶段三提示词执行与模型推理范围定位](/assets/slides/lec30-app-stack-serving/slide-13.jpg)

**3. 提示词执行与推理**（Prompt Execution / Inference）

本页在全景架构图中以红色边界框标出第三阶段涵盖的运行时基础设施：包含面向用户的 **App Hosting** 入口与输出通道、承上启下的 **Orchestration**、推理链路中的三大中间件（**LLM Cache**、**Logging/LLMOps**、**Validation**），以及最右侧负责实际计算的 **LLM APIs and Hosting**（闭源专有 API、开源托管 API、通用云与专用 AI 云）。

---

### Slide 14 · 阶段三核心组件：LLM APIs 与生产延迟实测

![Slide 14：LLM API 分类与 ChatGPT 延迟分位数实测表](/assets/slides/lec30-app-stack-serving/slide-14.jpg)

**3. 提示词执行与推理**（Prompt Execution / Inference）

- **大语言模型 API**（LLM APIs）：
  - **专有闭源 API**（Proprietary APIs）：例如 OpenAI 与 Anthropic；
  - **开源模型托管 API**（Open APIs）：例如 Hugging Face 与 Replicate；
  - **ChatGPT 生产延迟风险**：在生产环境中可能存在不可靠的延迟波动（May have unreliable latency for production）。

下方表格展示了不同输入/输出词元长度下（引用自 Chip Huyen 博客实测）API 延迟的分位数统计数据：

| 词元数量（`# tokens`） | p50 延迟（秒） | p75 延迟（秒） | p90 延迟（秒） |
| :--- | :---: | :---: | :---: |
| `input: 51 tokens, output: 1 token` | `0.58` | `0.63` | `0.75` |
| `input: 232 tokens, output: 1 token` | `0.53` | `0.58` | `0.64` |
| `input: 228 tokens, output: 26 tokens` | `1.43` | `1.49` | `1.62` |

从实测数据可以直观观察到：首先，网络排队与服务端抖动会导致短输入（51 tokens）的首词元延迟甚至高于较长输入（232 tokens）；其次，自回归解码阶段逐词元串行生成主导端到端延迟——当输出从 1 个词元增至 26 个词元时，p50 延迟从 0.53 秒攀升至 1.43 秒，p90 延迟达 1.62 秒。

---

### Slide 15 · 阶段三核心组件：模型托管、缓存与输出校验

![Slide 15：LLM 托管、缓存与校验中间件](/assets/slides/lec30-app-stack-serving/slide-15.jpg)

**3. 提示词执行与推理**（Prompt Execution / Inference）

- **LLM 托管平台**（LLM Hosting）：
  - **通用云平台**（General Cloud，幻灯片原文拼作 `General Could`）：例如 AWS、GCP 与 Azure，提供底层 GPU 算力实例与弹性集群；
  - **面向 AI 定制的专用云**（Opinionated Cloud）：例如 Databricks、Anyscale 与 Mosaic，内置针对大模型训练与推理优化的托管运行时与编排能力。
- **LLM 缓存层**（LLM Cache）：
  - 例如 Redis、SQLite 与 GPTCache，通过精确匹配或语义相似度匹配缓存历史问答结果，降低重复推理开销与响应延迟。
- **输出校验与约束层**（Validation）：
  - 例如 Guardrails、Rebuff 与 Guidance，负责防范提示词注入攻击、校验生成结果是否符合既定 Schema/事实规范，或在解码期约束输出结构。

---

### Slide 16 · 阶段三核心组件：日志追踪与模型能力迭代曲线

![Slide 16：日志追踪工具与提示工程到微调的准确率-复杂度演进曲线](/assets/slides/lec30-app-stack-serving/slide-16.jpg)

**3. 提示词执行与推理**（Prompt Execution / Inference）

- **日志与实验追踪**（Logging）：
  - 例如 Weights & Biases、MLflow 与 PromptLayer，用于记录提示词版本、推理输入输出、延迟与评测指标，形成数据飞轮。

下方坐标图刻画了随着工程投入与系统复杂度（横轴 `effort / complexity`）增加，任务准确率（纵轴 `task accuracy`，0% 至 100%）在四个演进阶段的提升趋势，并对比了 **大型基座模型**（`big base model`，蓝色折线）与 **小型基座模型**（`small base model`，红色折线）的表现差异：

1. **零样本提示**（`zero-shot prompts`，浅蓝背景区，属于 `prompt engineering` 阶段）：大型基座模型可迅速获得可观的基础准确率，而小型基座模型几乎停留在接近 0% 的水平；
2. **少样本提示**（`few-shot prompts`，浅红背景区）：通过加入少量示例，大模型的准确率进一步稳步跃升，小模型仅出现轻微抬头；
3. **检索增强的少样本提示**（`retrieval-augmented few-shot prompting`，浅绿背景区）：结合外部知识检索与动态示例后，大模型准确率逼近高分平台期；
4. **模型微调与对齐**（`finetuning`，浅黄背景区，标注 `model training (finetuning, RLHF) data engine`）：借助线上日志与数据引擎积累的高质量反馈数据开展微调与 RLHF，大型基座模型可逼近 100% 准确率上限，小型基座模型也能获得显著幅度的能力爬升，但受限于基础容量，仍明显低于大型基座模型。

---

### Slide 17 · 阶段三核心组件：应用托管平台（App Hosting）

![Slide 17：LLM 应用托管平台对比](/assets/slides/lec30-app-stack-serving/slide-17.jpg)

**3. 提示词执行与推理**（Prompt Execution / Inference）

- **应用托管**（App Hosting）：
  - **Vercel**：提供云原生前端与 Serverless 边缘托管方案（Provide a cloud-native solution）；
  - **Steamship**：提供面向 AI Agent 与提示词应用的端到端托管服务（end-to-end hosting）；
  - **Anyscale 与 Modal**：支持在同一平台上统一托管机器学习模型与 Python 业务代码（Host models and Python code in one place），简化模型服务与业务逻辑之间的部署与弹性伸缩。

---

### Slide 18 · 基于 AI 智能体自主构建应用（AutoGPT）

![Slide 18：AutoGPT 与自主 AI 智能体闭环机制](/assets/slides/lec30-app-stack-serving/slide-18.jpg)

**借助 AI 智能体自主构建与执行应用**（Build App Autonomously with AI Agent）

- **核心设问**：我们能否利用 AI 自主完成任意任务？（Can we use AI to perform any task?）
- **AutoGPT**：
  - 让基于 LLM 的 AI 智能体自主决策下一步行动，并将执行结果不断反馈回提示词上下文中（Let an LLM-based AI agent decide what to do, while feeding its results back into the prompt）；
  - 这种自反馈循环使程序能够以迭代、增量的方式持续向最终目标推进（This allows the program to iteratively and incrementally work towards its objective）。

右侧架构图详细刻画了 **自主 AI 运行机制**（Autonomous AI Mechanism）：

1. **目标设定**（`Setting Goals`，顶部绿色方框，由人类蓝色小人图标发起）：用户指定高层任务目标；
2. **任务拆解与排序**（`Defining & Sequencing Tasks`，左侧蓝色方框，红机器人图标）：AI 智能体将高层目标分解为有序的子任务列表；
3. **任务执行**（`Task Execution`，下方蓝色方框，红机器人图标）：智能体通过双向调用底部的三大基础资源池执行当前子任务：
   - **大语言模型**（`AI Large Language Models (GPT-4)`）；
   - **互联网访问**（`Internet`）；
   - **其他外部工具**（`Other Tools`）。
4. **结果评估与闭环决策**（`Evaluation`，右侧蓝色方框，红机器人图标）：评估当前执行产出是否达成既定目标：
   - 若 **目标未完成**（`Goals not complete`）：沿水平左向箭头返回 `Defining & Sequencing Tasks`，重新规划并迭代执行；
   - 若 **目标已完成**（`Goals complete`）：沿斜向上箭头返回 `Setting Goals` 结束任务循环并汇报结果。

---

## 三、大语言模型推理服务框架总览与 NVIDIA Triton 体系

### Slide 19 · 本讲核心议题（下半场转折）

![Slide 19：下半场议题转向 LLM 推理服务框架](/assets/slides/lec30-app-stack-serving/slide-19.jpg)

**今日主题**（Today's Topic）：

1. ~~大语言模型应用架构（Architectures for LLM Applications）~~ —— 上半场已讲完（灰色置灰）；
2. **大语言模型推理服务框架**（Frameworks for LLM Serving）—— 下半场核心内容（黑色高亮）。

---

### Slide 20 · 主流 LLM 推理服务框架版图与通用服务工作流

![Slide 20：本讲与后续课程涵盖的 LLM 推理框架及 Orca 通用服务工作流](/assets/slides/lec30-app-stack-serving/slide-20.jpg)

**大语言模型推理服务框架**（Frameworks for LLM Serving）

- **本讲重点涵盖的框架**（In this lecture）：
  - NVIDIA Triton + LightSeq / TensorRT-LLM；
  - Text Generation Inference（Hugging Face TGI）；
  - OpenLLM；
  - MLC LLM；
  - LightLLM。
- **后续课程专题展开的框架**（In the later lectures，灰色显示）：
  - vLLM / DeepSpeed（vLLM 与 PagedAttention 详见 [Lecture 20（PagedAttention 与 vLLM）](../lec20-pagedattention/)）。

右下角引用 Orca 论文（OSDI 2022）的 **Figure 2**：`Overall workflow of serving a generative language model with existing systems`（现有系统服务生成式语言模型的总体工作流），展示通用 LLM Serving 系统的四步标准链路：

- 客户端发送 `request` 至 **Serving System** 的 `Endpoint`（服务端点），由端点放入 `Request Queue`（请求队列）；
- **步骤 ①**：`Scheduler`（调度器）与 `Request Queue` 双向交互，从队列中挑选并组装待执行批次；
- **步骤 ②**：`Scheduler` 将批次请求（例如 $x_1$: `I think`，$x_2$: `I love`）下发至右侧的 `Execution Engine`（执行引擎）；
- **步骤 ③**：`Execution Engine` 在 GPU 等加速器上执行大模型前向计算与自回归解码；
- **步骤 ④**：`Execution Engine` 将生成结果（例如 $x_1$: `this is great`，$x_2$: `you`）回传给 `Scheduler`，再经由 `Endpoint` 作为 `response` 返回给客户端。

---

### Slide 21 · 概念辨析：两个“Triton”的区别

![Slide 21：NVIDIA Triton 推理服务器与 OpenAI Triton 编译器辨析](/assets/slides/lec30-app-stack-serving/slide-21.jpg)

**两个“Triton”的区分**（Triton“s”）—— 在 LLM 系统领域极易混淆的两个同名技术：

- **NVIDIA 的 Triton（Inference Server）**：
  - 一款开源的 AI 推理服务软件，旨在标准化并简化各类 AI 模型的在线推理部署与批处理调度（An open-source inference serving software that streamlines AI inferencing）。
- **OpenAI 的 Triton**：
  - 一种面向 GPU 的领域特定编程语言与编译器，用于高效编写自定义深度学习底层算子原语（A language and compiler for writing highly efficient custom Deep-Learning primitives）。

---

### Slide 22 · NVIDIA Triton Inference Server 核心特性

![Slide 22：NVIDIA Triton 核心特性概览](/assets/slides/lec30-app-stack-serving/slide-22.jpg)

**NVIDIA Triton 推理服务器**（NVIDIA Triton）具备三大核心系统优势：

- **广泛支持多种深度学习框架**（It supports for various deep learning frameworks）：
  - 例如 TensorFlow、PyTorch、ONNX Runtime、TensorRT 等；
- **针对多种查询模式优化推理性能**（It optimizes inference for multiple query types）：
  - 例如实时在线推理（real-time）、离线批处理（batch）与流式推理（streaming）；
- **支持跨多种异构环境灵活部署**（It can be deployed on different environments）：
  - 例如公有云数据中心集群（public cloud）以及边缘嵌入式设备（embedded devices）。

---

### Slide 23 · NVIDIA Triton 核心机制：动态批处理（Dynamic Batching）

![Slide 23：NVIDIA Triton 动态批处理原理图](/assets/slides/lec30-app-stack-serving/slide-23.jpg)

**NVIDIA Triton —— 动态批处理**（Dynamic Batching）

本页图示（`Figure 2. NVIDIA Triton dynamic batching`）展示了 Triton 在服务端自动聚合并发请求以提升 GPU 利用率的核心工作机制：

- **左侧多终端并发请求**：来自桌面端、移动端、平板等 8 个独立客户端的推理请求异步到达 **Triton Inference Server**（绿色大框）；
- **动态批处理器**（`Dynamic Batcher - batch size 8`）：服务器内部不逐条单独调用模型，而是在预设时间窗口内将零散到达的 8 个独立请求暂存并动态拼装成一个大小为 8 的批次张量（图中由 8 个分散图标规整为 $2 \times 4$ 网格批次）；
- **批量 GPU 执行与结果分发**：整批数据一次性送入右侧 **GPU** 进行高并行度矩阵计算，计算完成后再由 Triton 将各条响应精准拆包并沿双向箭头分别返回给对应的客户端。

---

### Slide 24 · NVIDIA Triton + LightSeq / TensorRT-LLM 协同架构

![Slide 24：NVIDIA Triton 与 LightSeq 或 TensorRT-LLM 的分工映射](/assets/slides/lec30-app-stack-serving/slide-24.jpg)

**NVIDIA Triton + LightSeq / TensorRT-LLM**

- **必须搭配专用推理引擎**：在服务大语言模型时，Triton 需要与高性能 LLM 推理执行引擎配合使用，例如 **LightSeq** 或 **TensorRT-LLM**（For LLM serving, Triton has to use with an inference engine, e.g., LightSeq or TensorRT-LLM）；
- **Triton 侧职责**：负责网络接入与请求调度，将来自多个客户端的请求分组打包为一个批次（Triton groups multiple client requests into a batch）；
- **引擎侧职责**：由 **TensorRT-LLM**（或 LightSeq）以批处理方式高效执行底层 Transformer 推理计算流程（TensorRT-LLM conducts the inference procedure in the batched manner）。

右侧直接将这一组合映射到 Orca 的 **Figure 2** 通用服务架构中：

- **蓝色框（Triton Inference Server）**：对应左侧的 `Serving System`（包含 `Endpoint`、`Request Queue` 与 `Scheduler`），负责步骤 ① 请求排队调度与步骤 ② 批量下发、步骤 ④ 响应回传；
- **红色框（LightSeq / TensorRT-LLM）**：对应右侧的 `Execution Engine`，负责步骤 ③ 高性能底层 GPU 算子与 KV Cache 推理执行。

---

### Slide 25 · NVIDIA Triton + FasterTransformer 实战代码（服务端部署）

![Slide 25：NVIDIA Triton 搭配 FasterTransformer 的 Docker 服务端部署步骤](/assets/slides/lec30-app-stack-serving/slide-25.jpg)

**NVIDIA Triton + FasterTransformer —— 代码实战**（注：FasterTransformer 为 TensorRT-LLM 的前代推理引擎）

使用 Docker 构建并启动 Web 推理服务器（Run web server using docker）的完整 8 步命令如下：

```bash
# Step 1: Clone fastertransformer_backend from the Triton GitHub repository
git clone https://github.com/triton-inference-server/fastertransformer_backend.git
cd fastertransformer_backend && git checkout -b t5_gptj_blog remotes/origin/dev/t5_gptj_blog

# Step 2: Build Docker container with Triton and FasterTransformer libraries
docker build --rm --build-arg TRITON_VERSION=22.03 -t triton_with_ft:22.03 \
             -f docker/Dockerfile .
cd ../
docker run -it --rm --gpus=all --shm-size=4G -v $(pwd):/ft_workspace \
           -p 8888:8888 triton_with_ft:22.03 bash
apt install jupyter-lab && jupyter lab -ip 0.0.0.0

# Steps 3 and 4: Clone FasterTransformer source codes and build the library
git clone https://github.com/NVIDIA/FasterTransformer.git
mkdir -p FasterTransformer/build && cd FasterTransformer/build
git submodule init && git submodule update
cmake -DSM=xx -DCMAKE_BUILD_TYPE=Release -DBUILD_PYT=ON -DBUILD_MULTI_GPU=ON ..
make -j32

# Step 5 (GPT-J): Download and prepare weights of the GPT-J model
wget https://mystic.the-eye.eu/public/AI/GPT-J-6B/step_383500_slim.tar.zstd
tar -axf step_383500_slim.tar.zstd -C ./models/

# Step 6 (GPT-J): Convert weights into FT format
python3 ./FasterTransformer/examples/pytorch/gptj/utils/gptj_ckpt_convert.py \
        --output-dir ./models/j6b_ckpt \
        --ckpt-dir ./step_383500/ \
        --n-inference-gpus 2

# Step 7 (GPT-J): Kernel-autotuning for the GPT-J inference
./FasterTransformer/build/bin/gpt_gemm 8 1 32 12 128 6144 51200 1 2

# Step 8 (GPT-J): Prepare the Triton config and serve the model
CUDA_VISIBLE_DEVICES=0,1 /opt/tritonserver/bin/tritonserver --model-repository=./triton-model-store/gptj/ &
```

各步骤工程要点说明：

1. **Step 1**：拉取 Triton 官方 `fastertransformer_backend` 仓库并切换至对应示例分支；
2. **Step 2**：基于 `TRITON_VERSION=22.03` 构建包含 Triton 与 FasterTransformer 依赖的 Docker 镜像并启动挂载 GPU 的容器；
3. **Steps 3–4**：克隆 FasterTransformer 源码，按目标 GPU 计算能力 `-DSM=xx` 编译支持 PyTorch 与多卡（`BUILD_MULTI_GPU=ON`）的 C++/CUDA 库；
4. **Step 5–6**：下载 GPT-J-6B 权重并转换为 2 卡张量并行（`--n-inference-gpus 2`）的 FasterTransformer 格式；
5. **Step 7**：运行 `gpt_gemm` 对不同矩阵乘算法执行 GEMM 内核自动调优（kernel auto-tuning）；
6. **Step 8**：指定两张 GPU（`CUDA_VISIBLE_DEVICES=0,1`）启动 `tritonserver` 加载模型仓库提供在线服务。

---

### Slide 26 · NVIDIA Triton + FasterTransformer 实战代码（客户端查询）

![Slide 26：使用 Triton HTTP Python 客户端发起推理请求](/assets/slides/lec30-app-stack-serving/slide-26.jpg)

**NVIDIA Triton + FasterTransformer —— 代码实战**

客户端发起推理请求（Make queries）的 Python 代码示例：

```python
# Import libraries
import tritonclient.http as httpclient

# Initizlize client
client = httpclient.InferenceServerClient("localhost:8000",
                                          concurrency=1,
                                          verbose=False)

# ...

# Sending request
result = client.infer(MODEL_GPTJ_FASTERTRANSFORMER, "Funniest joke ever:")
print(result.as_numpy("OUTPUT_0"))
```

代码逻辑说明：通过 `tritonclient.http` 初始化指向本地 `8000` 端口的 `InferenceServerClient` 实例（原代码片段中注释 `# ...` 处对应请求输入张量与采样参数配置），随后调用 `client.infer(...)` 向指定模型发送提示词 `"Funniest joke ever:"`，并通过 `result.as_numpy("OUTPUT_0")` 读取返回的生成结果。

---

## 四、主流开源推理引擎：TGI、OpenLLM 与端侧 MLC LLM

### Slide 27 · Hugging Face Text Generation Inference（TGI）核心特性

![Slide 27：Text Generation Inference 核心特性](/assets/slides/lec30-app-stack-serving/slide-27.jpg)

**Text Generation Inference**（简称 **TGI**，由 Hugging Face 开发维护）：

- **深度优化的 Transformer 推理内核**：
  - 集成 **FlashAttention**（详见 [Lecture 19（FlashAttention 与 IO 感知注意力）](../lec19-flashattention/)）与 **PagedAttention**（详见 [Lecture 20（PagedAttention 与 vLLM）](../lec20-pagedattention/)）对 Transformer 推理代码进行全面加速；
  - 原生无缝支持 Hugging Face 生态中的各类开源大模型（Native support for models from HuggingFace）。
- **生产级可观测性与运维就绪**：
  - 具备完善的生产级监控能力，可实时观测服务器负载并洞察推理性能瓶颈（It is production ready and can monitor the server load and get insights into its performance）；
  - 内置基于 **OpenTelemetry** 的分布式链路追踪与 **Prometheus** 监控指标暴露（Distributed tracing with Open Telemetry, Prometheus metrics）。
- **丰富的推理配置与管理选项**：
  - 提供多维度推理调控开关（It offers a wide range of options to manage model inference），例如计算精度调整（precision adjustment）与模型量化（quantization，详见 [Lecture 16（模型量化基础）](../lec16-quantization1/)）。

---

### Slide 28 · TGI 系统架构：Rust 前端路由 + 多卡张量并行分片

![Slide 28：Text Generation Inference 系统架构图](/assets/slides/lec30-app-stack-serving/slide-28.jpg)

**Text Generation Inference —— 系统架构**（Framework）

本页架构图展示了 TGI 高吞吐、低开销的混合语言微服务架构：

- **左侧 Rust Web Server（高并发请求接入与批调度层）**：
  - 采用 **Rust** 编写，避免 Python GIL 瓶颈，暴露多个 `/generate` HTTP 推理接口接收海量并发请求；
  - 请求汇入队列缓冲区 `Buffer`，由 `Batcher`（连续批调度器）动态从缓冲区拉取请求并组装执行批次。
- **跨进程通信层**：
  - `Batcher` 通过高性能 **gRPC** 协议将批处理任务同步分发给右侧的多个 Python 推理工作进程。
- **右侧多卡张量并行后端**（`tensor-parallel`，张量并行原理参见 [Lecture 13（模型并行与张量并行）](../lec13-model-parallel/)）：
  - 每个计算节点运行一个基于 Python 的 `Model Shard`（模型分片），承载模型权重的一部分；
  - 底层硬件广泛兼容 **NVIDIA GPUs、AMD GPUs、AWS Inferentia2 或 Intel Gaudi2**；
  - 各 `Model Shard` 之间通过右侧的 **NCCL**（或 AMD 平台上的 `rccl` 等集合通信库）完成张量并行所需的 All-Reduce / All-Gather 同步通信。

---

### Slide 29 · TGI 实战代码：Docker 启动与 Python 客户端调用

![Slide 29：Text Generation Inference 服务端启动与客户端查询代码](/assets/slides/lec30-app-stack-serving/slide-29.jpg)

**Text Generation Inference —— 代码实战**

使用 Docker 一键启动 Web 推理服务器（Run web server using docker）：

```bash
mkdir data
docker run --gpus all --shm-size 1g -p 8080:80 \
-v data:/data ghcr.io/huggingface/text-generation-inference:0.9 \
  --model-id huggyllama/llama-13b \
  --num-shard 1
```

通过官方 `text-generation` 客户端发起推理查询（Make queries）：

```python
# pip install text-generation
from text_generation import Client

client = Client("http://127.0.0.1:8080")
prompt = "Funniest joke ever:"
print(client.generate(prompt, max_new_tokens=17, temperature=0.95).generated_text)
```

> 工程提示：幻灯片原代码截图第 6 行中 `max_new_tokens=17` 与 `temperature=0.95` 之间遗漏了一个逗号，上述代码块已补齐为可直接运行的合法 Python 语法。

与 Slide 25 中 NVIDIA Triton + FasterTransformer 繁琐的 8 步源码编译和权重转换流程相比，TGI 仅需一条 `docker run` 命令指定 `--model-id` 与 `--num-shard` 即可自动拉取权重并上线服务，大幅降低了工程部署门槛。

---

### Slide 30 · OpenLLM 核心特性

![Slide 30：OpenLLM 核心特性概览](/assets/slides/lec30-app-stack-serving/slide-30.jpg)

**OpenLLM**（由 BentoML 团队推出的开源 LLM 服务与编排平台）：

- **易于组合构建复杂 AI 应用**：
  - 允许开发者便捷地将大语言模型与其他模型、微服务和生态工具链组合，快速构建端到端 AI 应用（It allows users to easily create AI applications by composing LLMs with other models and services）；
  - 原生兼容 **LangChain**、**LlamaIndex** 与 **Hugging Face** 等主流生态组件。
- **支持自带模型与微调**：
  - 支持用户引入自有定制大模型并开展微调（It allows users to bring their own LLM and fine-tune them）。
- **持续演进的开源平台**：
  - 完全开源且社区迭代活跃（It is an open-source platform and constantly developing）。

---

### Slide 31 · OpenLLM 实战代码：CLI 启动与 HTTPClient 查询

![Slide 31：OpenLLM 服务启动与查询代码](/assets/slides/lec30-app-stack-serving/slide-31.jpg)

**OpenLLM —— 代码实战**

安装依赖并通过命令行直接启动本地 Web 服务器（Run web server）：

```bash
pip install openllm scipy
openllm start llama --model-id huggyllama/llama-13b \
  --max-new-tokens 200 \
  --temperature 0.95 \
  --api-workers 1 \
  --workers-per-resource 1
```

使用 Python SDK 发起推理查询（Make queries）：

```python
import openllm

client = openllm.client.HTTPClient('http://localhost:3000')
print(client.query("Funniest joke ever:"))
```

与 TGI 相比，OpenLLM 甚至无需手动编写 Docker 启动脚本，在本地 Python 环境中直接通过 `openllm start` 即可指定模型架构、生成长度、采样温度及 API Worker 并发数，并默认在 `3000` 端口暴露推理接口。

---

### Slide 32 · MLC LLM 核心特性：端侧消费级设备原生部署

![Slide 32：MLC LLM 核心特性](/assets/slides/lec30-app-stack-serving/slide-32.jpg)

**MLC LLM**（Machine Learning Compilation for LLM，由陈天奇团队主导）：

- **面向消费级硬件的原生开发、优化与部署**：
  - 让开发者能够在各类消费级终端设备上原生开发、编译优化并直接部署 AI 模型（It enables the users to develop, optimize and deploy AI models natively on consumer devices）。
- **跨平台多语言编译能力**：
  - 可将同一大模型针对不同目标操作系统与硬件后端编译为原生运行时代码（It can compile the model for different platforms）：
  - **C++**：用于命令行与桌面端本地运行（for the command line）；
  - **JavaScript / WebGPU**：用于浏览器端无服务端运行（for the web）；
  - **Swift**：用于 iOS / macOS 苹果生态设备（for iOS）；
  - **Java / Kotlin**：用于 Android 移动终端（for Android）。

---

### Slide 33 · MLC LLM 编译架构：三阶段跨端部署管线

![Slide 33：MLC LLM 三阶段模型编译与跨平台运行时架构](/assets/slides/lec30-app-stack-serving/slide-33.jpg)

**MLC LLM —— 系统架构**（Framework）

本页图示完整呈现 MLC LLM 基于 Apache TVM Unity 编译栈的三阶段端到端工作流：

1. **① 模型定义**（Model definition）：从 Hugging Face 等开源模型库导入各类开源大模型架构与权重（图中示例包含 Vicuna、Dolly、Alpaca、Llama 等开源模型图标）；
2. **② 模型编译**（Model compilation）：借助机器学习编译器执行一系列硬件感知的图优化与代码生成变换：
   - **权重量化**（`weight quantization`，如 INT4/INT3 分组量化以压缩端侧显存/内存占用）；
   - **算子融合**（`operator fusion`，减少访存带宽开销与内核启动延迟）；
   - **内存静态规划**（`memory planning`，最小化端侧峰值内存占用）；
   - 编译产物分为两部分：虚线上框 `compiler output` 包含编译生成的原生算子库 `model lib` 与量化压缩后的权重 `weights`；虚线下框 `spec` 包含对话模板与推理超参配置 `chat config`。
3. **③ 平台原生运行时**（Platform-native runtimes）：一套编译流程无缝对接四大终端平台及其异构硬件加速接口：
   - **Android**（`MLCChat.apk`）：支持 Android 手机与高通 Adreno / Snapdragon 等移动 GPU（OpenCL / Vulkan）；
   - **iOS**（`MLCChat.app`）：支持 iPhone、iPad 与 Apple Silicon（如 M2 芯片，Metal 后端）；
   - **Command Line**（`mlc_chat_cli`）：支持 AMD Radeon（ROCm / Vulkan）与 NVIDIA GPU（CUDA）桌面及服务器环境；
   - **Web browsers**（`WebLLM`）：基于 **WebGPU** 与 **WebAssembly**（WA）直接在浏览器沙箱内本地运行大模型，无需云端推理服务器。

---

### Slide 34 · MLC LLM 核心价值：本地化部署大模型的四大优势

![Slide 34：本地部署 LLM 的四大核心优势](/assets/slides/lec30-app-stack-serving/slide-34.jpg)

**MLC LLM —— 本地大语言模型的优势**（Advantage of Local LLM）

本页通过四个象限系统总结了将 LLM 部署在本地端侧设备的核心价值：

1. **个性化与数据隐私**（Personalization，左上）：
   - 在本地设备（`Local devices`）内，用户的个人模型（`My LLM`）直接读取并学习受隐私保护的个人数据（`Personal data`）；仅在需要通用世界知识时，通过受控交互（`interactions`）与云端（`Cloud`）的通用基础模型（`Foundation Models`）和公共数据（`Common Data`）协作，避免敏感数据外泄。
2. **离线支持与云边协同**（Offline Support，右上）：
   - 移动设备在联网状态下（`online`）可调用云端更大规模的模型（`Bigger Models`）处理复杂推理；而在断网环境或轻量级请求场景下（`offline / lightweight requests`），直接无缝回退至端侧的本地模型（`Local Models`），保证零网络延迟与高可用性。
3. **垂直专业化与应用内嵌**（Specialization and App Embedding，左下）：
   - 在游戏主机或个人电脑（`Game console/PC`）中，应用程序（例如 `Game` 游戏本体）可直接通过本地链路（`links`）嵌入垂直特化的剧情对话大模型（`Story specialized LLM Dialog Model`），实现零 API 计费、低延迟的实时 NPC 交互。
4. **去中心化架构**（Decentralization，右下）：
   - 算力不再高度垄断于中心化云厂商，大量分散的个人主机与终端节点通过点对点（P2P）网络互联，形成去中心化的分布式推理与协作生态。

---

### Slide 35 · MLC LLM 实战代码：环境配置、REST 服务与 OpenAI 兼容查询

![Slide 35：MLC LLM 服务端配置启动与 OpenAI 兼容客户端代码](/assets/slides/lec30-app-stack-serving/slide-35.jpg)

**MLC LLM —— 代码实战**

配置 Conda 环境、拉取预编译二进制库与模型权重并启动 REST API 服务（Run web server）：

```bash
# 1. Make sure that you have python >= 3.9
# 2. You have to run it using conda:
conda create -n mlc-chat-venv -c mlc-ai -c conda-forge mlc-chat-nightly
conda activate mlc-chat-venv

# 3. Then install package:
pip install --pre --force-reinstall mlc-ai-nightly-cu118 \
  mlc-chat-nightly-cu118 \
  -f https://mlc.ai/wheels

# 4. Download the model weights from HuggingFace and binary libraries:
git lfs install && mkdir -p dist/prebuilt && \
  git clone https://github.com/mlc-ai/binary-mlc-llm-libs.git dist/prebuilt/lib && \
  cd dist/prebuilt && \
  git clone https://huggingface.co/huggyllama/llama-13b dist/ && \
  cd ../..

# 5. Run server:
python -m mlc_chat.rest --device-name cuda --artifact-path dist
```

使用标准 `requests` 库向 OpenAI 兼容的 `/v1/chat/completions` 接口发起查询（Make queries）：

```python
import requests

payload = {
    "model": "lama-30b",
    "messages": [{"role": "user", "content": "Funniest joke ever:"}],
    "stream": False
}
r = requests.post("http://127.0.0.1:8000/v1/chat/completions", json=payload)
print(r.json()['choices'][0]['message']['content'])
```

> 工程提示：MLC LLM REST 服务直接暴露与 OpenAI 兼容的 `/v1/chat/completions` 协议格式；幻灯片右侧 `"model": "lama-30b"` 为原示例中的拼写笔误，实际部署时需与左侧加载的模型目录名保持一致。

---

## 五、LightLLM 异步推理架构、Token Attention 与 Efficient Router

### Slide 36 · LightLLM 核心技术创新概览

![Slide 36：LightLLM 三大核心技术特性](/assets/slides/lec30-app-stack-serving/slide-36.jpg)

**LightLLM**（纯 Python 编写的高性能轻量级 LLM 推理服务框架）围绕以下三大核心机制实现极致吞吐：

- **全链路异步流水线**（Asynchronous Execution）：
  - 将分词（tokenization）、模型前向推理（model inference）与反分词（detokenization）解耦为三个异步并行阶段，隐藏 CPU 文本处理开销，大幅提升 GPU 利用率（to improve GPU utilization）。
- **词元级注意力显存管理：Token Attention**：
  - 提出并实现 **Token Attention**，一种细粒度到单个词元（token-wise）的 KV Cache 显存动态管理算法，较块级分页（如 PagedAttention 固定 Block 大小）进一步消除块内碎片。
- **高效路由调度器：Efficient Router**：
  - 采用 **Efficient Router** 批调度策略，与 Token Attention 深度协同，基于显存中每一个词元的动态生命周期精准规划批处理接纳，最大化并发批次规模并防止 OOM（collaborates with Token Attention to manage the GPU memory of each token）。

---

### Slide 37 · LightLLM 系统架构：三进程异步解耦与 RPC 协作

![Slide 37：LightLLM 异步三进程系统架构图](/assets/slides/lec30-app-stack-serving/slide-37.jpg)

**LightLLM —— 系统架构**（Framework：`LIGHT LLM — A Light and Fast Inference Service for LLM`）

架构图清晰展示了 LightLLM 如何将前端通信、调度编排、模型计算与反分词解耦为独立异步组件：

1. **HTTP 服务与分词进程**（`httpserver`，浅蓝模块）：接收来自客户端的多路并发 `request`，在 CPU 侧完成输入文本的分词（tokenization），将打包好的 `tokenized requests` 异步发送给 `Router`；
2. **核心路由调度器**（`Router`，浅橙模块）：维护请求队列与词元级显存账本，运行 **Efficient Router** 算法决定每一步参与推理的动态批次；
3. **底层模型推理后端**（`model backend with Token Attention`，浅绿模块）：`Router` 通过多路并行 **RPC** 双向通道（图中标注 6 组双向 `rpc` 箭头，对应多卡张量并行 Worker）调度后端 GPU 执行融合 **Token Attention** 的模型前向计算；
4. **独立反分词进程**（`detokenization`，浅黄模块）：每完成一步解码，`Router` 立即将新生成的 `next token id` 异步推送至 `detokenization` 模块，后者将其解码为人类可读的 `output text` 并回传给 `httpserver` 流式返回给客户端，全过程不阻塞 GPU 下一解码步的启动。

---

### Slide 38 · LightLLM Token Attention 演进（步骤 1）：初始化显存缓存池

![Slide 38：Token Attention 步骤 1——初始化显存缓存池与 Token Table](/assets/slides/lec30-app-stack-serving/slide-38.jpg)

**LightLLM —— Token Attention**

**步骤 1：初始化显存缓存**（`1. Init the Memory Cache`）

- **待处理示例请求**（左侧）：
  - `Seq1: The capital of China is`（5 个词元）；
  - `Seq2: Shanghai is`（2 个词元）。
- **核心元数据与显存结构**：
  - **词元映射表**（`Token Table`，中部）：包含 `Input`（输入词元）与 `Token id`（对应物理缓存槽位编号）两列，初始化阶段全部槽位均为空（`-`）；
  - **预分配词元缓存池**（`Pre-allocated Token Cache`，右侧）：系统启动时一次性在 GPU 显存中预分配出大片连续的词元级 KV 槽位数组（图中纵向排列 `token 1`、`token 2`、`token 3`、`token 4`、`token 5`、$\dots$、`token n-2`、`token n-1`、`token n`），初始化时全部为空白可用状态，彻底避免推理期频繁调用 `cudaMalloc` / `cudaFree` 产生的开销与显存碎片。

---

### Slide 39 · LightLLM Token Attention 演进（步骤 2）：存入输入前缀的 KV Cache

![Slide 39：Token Attention 步骤 2——预填充阶段按词元粒度写入非连续 KV Cache](/assets/slides/lec30-app-stack-serving/slide-39.jpg)

**LightLLM —— Token Attention**

**步骤 2：存储输入序列的 KV Cache**（`2. Store the input's KV cache`）

在预填充（Prefill）阶段，系统为 `Seq1` 与 `Seq2` 的每一个输入词元动态分配独立的物理槽位，无需物理地址连续，并在 `Token Table` 中建立逻辑词元到物理槽位编号（`Token id`）的精确索引映射：

- **`Seq1: The capital of China is`** 的映射关系：
  - `The` $\rightarrow$ `0`（指向 `token 0`）；
  - `capital` $\rightarrow$ `1`（指向 `token 1`）；
  - `of` $\rightarrow$ `2`（指向 `token 2`）；
  - `China` $\rightarrow$ `3`（指向 `token 3`）；
  - `is` $\rightarrow$ `n-1`（指向 `token n-1`，展示非连续离散槽位分配能力）。
- **`Seq2: Shanghai is`** 的映射关系：
  - `Shanghai` $\rightarrow$ `4`（指向 `token 4`）；
  - `is` $\rightarrow$ `n-2`（指向 `token n-2`）。
- 此时右侧 `Pre-allocated Token Cache` 中 `token 0` 至 `token 4` 以及 `token n-2`、`token n-1` 均被标记为已占用（浅灰底色），而 `token n` 等其余槽位保持空闲（白色）。

---

### Slide 40 · LightLLM Token Attention 演进（步骤 3）：自回归解码与增量缓存写入

![Slide 40：Token Attention 步骤 3——解码生成新词元并增量分配 KV 槽位](/assets/slides/lec30-app-stack-serving/slide-40.jpg)

**LightLLM —— Token Attention**

**步骤 3：自回归解码并写入新生成的 KV Cache**（`3. Decoding and store new cache`）

- 在当前解码步中：
  - `Seq1` 生成新词元 **`Beijing`**（左侧以红色高亮显示为 `Seq1: The capital of China is Beijing`）；
  - `Seq2` 生成新词元 **`a`**（左侧以红色高亮显示为 `Seq2: Shanghai is a`）。
- **注意力读取与增量写入机制**：
  - 左侧花括号标示出两条序列各自在 `Token Table` 中对应的历史前缀范围，Token Attention 算子直接根据 `Token Table` 记录的非连续 `Token id` 索引，从 `Pre-allocated Token Cache` 中按需读取各条序列的全部历史 $K$、$V$ 向量完成注意力计算；
  - 随后在 `Token Table` 末尾新增两行灰色条目记录新词元的槽位分配：`Beijing` $\rightarrow$ `5`，`a` $\rightarrow$ `6`，并将其新计算出的 KV 向量直接写入预分配缓存池中对应的空闲槽位（箭头指向缓存池中段空闲位置）。

---

### Slide 41 · LightLLM Token Attention 演进（步骤 4）：即时释放已完成序列的显存

![Slide 41：Token Attention 步骤 4——Seq1 完成后立即释放全部已占词元槽位](/assets/slides/lec30-app-stack-serving/slide-41.jpg)

**LightLLM —— Token Attention**

**步骤 4：释放已完成的输入序列 `Seq1`**（`4. Free finished input Seq 1`）

- 当 `Seq1`（`The capital of China is Beijing`）生成结束符并完成响应时：
  - `Token Table` 中原属于 `Seq1` 的全部表项（`The`、`capital`、`of`、`China`、`is`、`Beijing`）立即被清空复位为 `-`；
  - 右侧 `Pre-allocated Token Cache` 中对应的物理槽位（`token 0`、`token 1`、`token 2`、`token 3`、`token n-1` 以及 `token 5`）瞬间变回白色空闲状态，可立即供新请求复用；
- 仍在生成中的 `Seq2`（`Shanghai is a`）则毫不受影响，继续保留其在 `Token Table` 中的映射记录（图中简记为 `Shang` $\rightarrow$ `4`、`is` $\rightarrow$ `n-2`、`a` $\rightarrow$ `6`）以及对应的浅灰色物理缓存槽位。

---

### Slide 42 · LightLLM Token Attention 演进（步骤 5）：无缝并入新序列 `Seq3`

![Slide 42：Token Attention 步骤 5——新请求 Seq3 即刻复用已释放的离散词元槽位](/assets/slides/lec30-app-stack-serving/slide-42.jpg)

**LightLLM —— Token Attention**

**步骤 5：合入新的请求序列 `Seq3`**（`5. Merge a new seq3`）

- 新请求 `Seq3: Who are you`（3 个词元）到达后，立即被连续批调度器并入当前正在运行 `Seq2: Shanghai is a` 的活跃批次；
- 系统直接复用步骤 4 中由 `Seq1` 刚释放出的空闲词元槽位（红色字体与红色箭头标示）：
  - `Who` $\rightarrow$ `0`（复用 `token 0`）；
  - `are` $\rightarrow$ `1`（复用 `token 1`）；
  - `you` $\rightarrow$ `2`（复用 `token 2`）。
- 剩余的 `token 3`、`token n-1`、`token n` 继续保持空闲待命，而 `Seq2` 仍稳定使用 `token 4`、`token n-2` 与 `token 6`。通过精确到单个词元的分配与回收机制，Token Attention 实现了接近零内部碎片的动态显存利用率。

---

### Slide 43 · LightLLM Efficient Router 调度演进（时刻 Time 0）：准入评估起点

![Slide 43：Efficient Router 在 Time 0 评估新请求准入的词元生命周期分布](/assets/slides/lec30-app-stack-serving/slide-43.jpg)

**LightLLM —— 高效路由调度器**（Efficient Router）

面对高并发下的变长输入与变长输出，若仅按所有请求的最大可能长度之和保守预留显存，会导致批次过小、GPU 算力闲置；若盲目合入新请求，又可能在后续解码步中触发显存溢出（OOM）。本页及随后三页（Slide 43–46）通过时间轴动画演示 **Efficient Router** 如何结合每个请求的剩余生成步数，动态估算未来各关键时刻的峰值词元占用量：

- **图例含义**：
  - **黄色方块**：正在运行的老请求已占用 KV Cache 的历史词元；
  - **绿色方块**（标注 `new req`）：拟决定是否合入当前批次的新请求（第 2 行，包含 4 个输入词元）；
  - **浅蓝色方块**：各请求预计在未来解码步中还将继续生成的词元（分别在不同未来检查点 `Time 1`、`Time 2`、`Time 3` 结束）；
  - **红色向下箭头**：当前正在模拟校验的检查点时刻。
- **`Time 0` 时刻状态（箭头指向 `Time 0`）**：
  - 批次中共计 5 条请求（4 条老请求 + 1 条绿色 `new req`）：
    - 第 1 行（老请求）：已占 5 个黄色词元，后续需再生成 4 个蓝色词元（至 `Time 3` 完成）；
    - 第 2 行（绿色 `new req`）：已占 4 个绿色词元，后续需再生成 3 个蓝色词元（至 `Time 2` 完成）；
    - 第 3 行（老请求）：已占 5 个黄色词元，后续需再生成 3 个蓝色词元（至 `Time 2` 完成）；
    - 第 4 行（老请求）：已占 3 个黄色词元，后续需再生成 2 个蓝色词元（至 `Time 1` 完成）；
    - 第 5 行（老请求）：已占 4 个黄色词元，后续需再生成 2 个蓝色词元（至 `Time 1` 完成）。
  - 此时 `Time 0` 的实际活跃词元总数为 $5 + 4 + 5 + 3 + 4 = 21$。

---

### Slide 44 · LightLLM Efficient Router 调度演进（时刻 Time 1）：峰值校验与首批短请求释放

![Slide 44：Efficient Router 推进至 Time 1——短请求到达终点并准备释放显存](/assets/slides/lec30-app-stack-serving/slide-44.jpg)

**LightLLM —— 高效路由调度器**（Efficient Router）

**检查点 `Time 1`**（红色箭头移动至 `Time 1`）：

- 经过 2 步并行自回归解码后，所有 5 条请求各自向后推进 2 个词元（`Time 0` 与 `Time 1` 之间的 2 列蓝色方块全部转为已占用的黄色/绿色方块）；
- 在 `Time 1` 释放前瞬间，5 条请求的总词元占用量达到本次模拟的最高峰：
  $$7 + 6 + 7 + 5 + 6 = 31\text{ tokens}$$
- 与此同时，**第 4 行**（共 5 词元）与**第 5 行**（共 6 词元）两条较短请求恰好在 `Time 1` 结束生成，随后立即通过 Token Attention 释放总计 $5 + 6 = 11$ 个词元的 KV Cache 显存槽位。

---

### Slide 45 · LightLLM Efficient Router 调度演进（时刻 Time 2）：中长请求完成与显存回落

![Slide 45：Efficient Router 推进至 Time 2——释放短请求后继续推进剩余 3 条请求](/assets/slides/lec30-app-stack-serving/slide-45.jpg)

**LightLLM —— 高效路由调度器**（Efficient Router）

**检查点 `Time 2`**（红色箭头移动至 `Time 2`）：

- 第 4 行与第 5 行已从活跃批次中移除并释放显存；剩余 3 条请求继续推进 1 步解码至 `Time 2`：
  - 第 1 行：累计 8 个黄色词元（仍余 1 个蓝色词元至 `Time 3`）；
  - 第 2 行（绿色 `new req`）：累计 7 个绿色词元，到达生成终点；
  - 第 3 行：累计 8 个黄色词元，到达生成终点。
- `Time 2` 时刻的总词元占用量回落至 $8 + 7 + 8 = 23$，明显低于 `Time 1` 的 31；随后第 2 行与第 3 行完成生成并释放共计 15 个词元的显存。

---

### Slide 46 · LightLLM Efficient Router 调度演进（时刻 Time 3）：最长请求收尾与全局准入判定

![Slide 46：Efficient Router 推进至 Time 3——最后一条长请求完成并确认全局峰值安全](/assets/slides/lec30-app-stack-serving/slide-46.jpg)

**LightLLM —— 高效路由调度器**（Efficient Router）

**检查点 `Time 3`**（红色箭头移动至 `Time 3`）：

- 仅剩第 1 行最长请求继续推进最后 1 步解码至 `Time 3`（共 9 个黄色词元），随后完成并释放全部显存；
- **调度准入决策总结**：
  - 通过遍历各请求结束时间点（`Time 0`、`Time 1`、`Time 2`、`Time 3`），Efficient Router 精确计算出合并 `new req` 后的全局最大并发词元需求为：
    $$\max(21, 31, 23, 9) = 31$$
  - 若采用朴素方法将 5 条请求的最终总长度直接相加，则会高估为 $9 + 7 + 8 + 5 + 6 = 35$；
  - 只要算出的真实峰值（31）不超过系统预设的 `max_total_token_num` 显存上限，Router 即可安全地将 `new req` 立即并入当前批次，从而在严格避免 OOM 的前提下显著提升并发度与推理吞吐量。

---

### Slide 47 · LightLLM 性能基准评测与消融实验

![Slide 47：LightLLM 跨框架吞吐量对比与 Token Attention / Efficient Router 消融实验](/assets/slides/lec30-app-stack-serving/slide-47.jpg)

**LightLLM —— 性能表现**（Performance）

本页以两组柱状图（纵轴指标均为吞吐量 **Throughput，单位 `requests/s`**）展示 LightLLM 相比主流推理框架的端到端加速效果与核心组件消融收益：

#### 1. 跨框架端到端吞吐量对比（左图）

| 模型与硬件配置 | NV Triton + FasterTransformer | TGI | vLLM-0.2.1 | LightLLM |
| :--- | :---: | :---: | :---: | :---: |
| `BLOOM-7B (1 x A800-80G)` | `2.43` | `1.33` | `7.05` | **`9.95`** |
| `LLaMA-7B (1 x A800-80G)` | — | `2.7` | `5.38` | **`10.33`** |
| `LLaMA-65B (8 x A800-80G)` | — | `2.86` | `2.48` | **`7.31`** |

- 在单卡 A800-80G 运行 **BLOOM-7B** 时，LightLLM 达到 **9.95 req/s**，分别是 NV Triton + FasterTransformer（2.43）的 **4.09 倍**、TGI（1.33）的 **7.48 倍**、vLLM-0.2.1（7.05）的 **1.41 倍**；
- 在单卡 A800-80G 运行 **LLaMA-7B** 时，LightLLM 达到 **10.33 req/s**，分别是 TGI（2.7）的 **3.83 倍**、vLLM-0.2.1（5.38）的 **1.92 倍**；
- 在 8 卡 A800-80G 运行 **LLaMA-65B** 时，LightLLM 达到 **7.31 req/s**，分别是 TGI（2.86）的 **2.56 倍**、vLLM-0.2.1（2.48）的 **2.95 倍**。

#### 2. 核心优化组件消融实验（右图，基于 TGI 逐项叠加优化）

| 模型与硬件配置 | TGI（基线） | TGI + TokenAttention | TGI + TokenAttention + Efficient Router |
| :--- | :---: | :---: | :---: |
| `LLaMA-7B (1 x A800-80G)` | `2.7` | `10.33` | **`10.85`** |
| `LLaMA-65B (8 x A800-80G)` | `2.86` | `8.22` | **`8.53`** |

- 引入 **Token Attention** 贡献了最主要的吞吐跃升：LLaMA-7B 从 2.7 跃升至 10.33 req/s（约 **3.83 倍**），LLaMA-65B 从 2.86 跃升至 8.22 req/s（约 **2.87 倍**）；
- 进一步叠加 **Efficient Router** 动态显存预测调度后，吞吐继续提升至 **10.85 req/s**（LLaMA-7B）与 **8.53 req/s**（LLaMA-65B），充分验证了两项机制协同设计的有效性。

---

### Slide 48 · LightLLM 实战代码：Docker 启动与 HTTP 生成接口调用

![Slide 48：LightLLM 服务端部署与 Python 客户端查询代码](/assets/slides/lec30-app-stack-serving/slide-48.jpg)

**LightLLM —— 代码实战**

使用 Docker 拉取镜像、安装环境并启动 API 服务（Run web server using docker）：

```bash
pip install -r requirements.txt
docker pull ghcr.io/modeltc/lightllm:main
docker run -it --gpus all -p 8080:8080 \
    --shm-size 1g -v your_local_path:/data/ \
    ghcr.io/modeltc/lightllm:main /bin/bash
python setup.py install
pip install triton==2.0.0.dev20221202
python -m lightllm.server.api_server --model_dir /path/llama-7B \
    --host 0.0.0.0 \
    --port 8080 \
    --tp 1 \
    --max_total_token_num 120000
```

关键启动参数说明：

- `--model_dir /path/llama-7B`：本地模型权重目录；
- `--tp 1`：张量并行度（单卡设为 1，多卡按 GPU 数量设置）；
- `--max_total_token_num 120000`：预分配的 **Token Attention** 全局最大 KV Cache 词元槽位总数，亦是 **Efficient Router** 准入校验的显存硬上限。

通过 HTTP POST 请求向 `/generate` 端点发起推理查询（Make queries）：

```python
import time
import requests
import json

url = 'http://localhost:8080/generate'
headers = {'Content-Type': 'application/json'}
data = {
    'inputs': 'Funniest joke ever:',
    "parameters": {
        'do_sample': False,
        'ignore_eos': False,
        'max_new_tokens': 1024,
    }
}
response = requests.post(url, headers=headers, data=json.dumps(data))
if response.status_code == 200:
    print(response.json())
else:
    print('Error:', response.status_code, response.text)
```

---

### Slide 49 · 参考文献（References）

![Slide 49：本讲参考文献列表](/assets/slides/lec30-app-stack-serving/slide-49.jpg)

**参考文献**（References）：

- a16z：《Emerging Architectures for LLM Applications》 — https://a16z.com/emerging-architectures-for-llm-applications/
- Superwise：《Considerations & Best Practices for LLM Architectures》 — https://superwise.ai/blog/considerations-best-practices-for-llm-architectures/
- Chip Huyen：《Building LLM applications for production》 — https://huyenchip.com/2023/04/11/llm-engineering.html
- Better Programming：《Frameworks for Serving LLMs》 — https://betterprogramming.pub/frameworks-for-serving-llms-60b7f7b23407
- NVIDIA Developer Blog：《Fast and Scalable AI Model Deployment with NVIDIA Triton Inference Server》 — https://developer.nvidia.com/blog/fast-and-scalable-ai-model-deployment-with-nvidia-triton-inference-server/
- Hugging Face 官方文档：《Text Generation Inference》 — https://huggingface.co/docs/text-generation-inference/en/index
- Databricks 官方文档：《Databricks Workflows》 — https://docs.databricks.com/en/workflows/index.html
- KDnuggets：《Why Vector Databases Are Important for LLMs》 — https://www.kdnuggets.com/2023/06/vector-databases-important-llms.html
- Spot Intelligence：《LLM Orchestration Frameworks》 — https://spotintelligence.com/2023/11/17/llm-orchestration-frameworks/
- Yu, G. I., Jeong, J. S., Kim, G. W., Kim, S., & Chun, B. G. (2022). *Orca: A distributed serving system for Transformer-Based generative models*. In 16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22), pp. 521–538.
