## 一、课程导览与 LLM 服务前置回顾

### Slide 01 · 课程主题：基于 RadixAttention 的大语言模型服务

![Slide 01：基于 RadixAttention 的大语言模型服务](/assets/slides/lec21-sglang-serving/slide-01.jpg)

**基于 RadixAttention 的大语言模型服务**（LLM Serving with RadixAttention）

- **主讲人**：Lei Li（李磊）
- **所属机构**：卡内基梅隆大学计算机科学学院（Carnegie Mellon University, School of Computer Science）语言技术研究所（Language Technologies Institute, LTI）
- **课程标识**：LLM Systems（大语言模型系统，CMU 11-868）

---

### Slide 02 · 大语言模型在线服务架构与生产负载规模

![Slide 02：大语言模型在线服务架构与生产负载规模](/assets/slides/lec21-sglang-serving/slide-02.jpg)

本页以拓扑图与生产流量指标刻画大规模 LLM 在线服务（LLM Serving）的系统全貌：

- **系统核心拓扑**：
  - 左侧为海量并发用户群（`user`），向中央的 **LLM Server**（大语言模型推理服务器）发起请求。
  - **LLM Server** 对接右侧两大核心后端模块：上方的 **Backend Computing Engine**（后端计算引擎）与下方的 **Memory (session data)**（用于保存会话状态与 KV Cache 的显存/内存存储）；计算引擎与存储模块之间存在双向数据读写交互。
- **典型生产级服务规模**：
  - **2 亿日活跃用户**（200 million DAU）；
  - **每日 25 亿条提示词请求**（2.5 billion prompt daily）；
  - **每秒 3 万次并发请求**（30k reqs/s）。

---

### Slide 03 · LLM 请求调度器主循环

![Slide 03：LLM 请求调度器主循环](/assets/slides/lec21-sglang-serving/slide-03.jpg)

**LLM 请求调度器**（LLM Request Scheduler）负责在主事件循环中持续编排请求接收、批处理构建、显存分配与模型执行，其五大核心职责如下：

1. **接收输入消息**（Receive input messages）
2. **流式返回模型输出**（Stream model outputs）
3. **检查停止条件**（Check the stop conditions，如命中 `[EOS]` 或达到最大生成长度）
4. **重排请求并组装批次**（Reorder requests and prepare a batch）
5. **为下一批次与运行中批次分配显存**（Allocate memory for the next batch and running batch）

右侧给出标准调度器主循环伪代码：

```python
while True:
    recv_reqs = recv_requests()
    process_input_requests(recv_reqs)
    batch = get_next_batch_to_run()
    result = run_batch(batch)
    process_batch_result(batch, result)
```

---

### Slide 04 · KV Cache 管理与自回归注意力计算

![Slide 04：KV Cache 管理与自回归注意力计算](/assets/slides/lec21-sglang-serving/slide-04.jpg)

本页回顾自回归解码过程中的 **KV Cache 管理**（KV Cache Management）机制：

- **多层注意力计算图示（以两层 Transformer 为例）**：
  - 底部输入前缀序列为 `The`、`red`、`fox`，当前正在解码的新词元为 `sits`。
  - 在 `Layer1` 与 `Layer2` 中，历史词元（`The`、`red`、`fox`）的键（`K`）与值（`V`）向量（橙色长条）已在先前步中计算完毕并缓存；当前词元 `sits`（蓝色长条）只需计算自身的查询向量 $q$ 以及新的 `K`、`V`（浅青色），随后通过虚线箭头与全部历史前缀的 `K`、`V` 进行注意力交互。
- **KV Cache 存储结构（右上角圆柱体）**：
  - 显存中的 `KV Cache` 按词元与网络层保存前缀 `The red fox` 对应的全部历史 $K$、$V$ 张量块，避免在后续每一步自回归解码中重复计算。
- **单步注意力计算公式（右下角）**：

$$\text{Att} = \text{Softmax}(q \cdot K^T) \cdot V$$

---

### Slide 05 · 基于 PagedAttention 的 KV Cache 分页管理

![Slide 05：基于 PagedAttention 的 KV Cache 分页管理](/assets/slides/lec21-sglang-serving/slide-05.jpg)

本页回顾上一讲 [Lecture 20（PagedAttention 与 vLLM）](../lec20-pagedattention/) 中引入的分页显存管理机制（KV Cache Management with PagedAttention）：

- **示例请求**：`Request A`，提示词为 `Prompt: "Alan Turing is a computer scientist"`。
- **逻辑 KV 块（Logical KV blocks，左侧）**：每个块固定包含 4 个词元槽位。
  - `block 0`：`Alan` | `Turing` | `is` | `a`（已填满 4 个槽位）；
  - `block 1`：`computer` | `scientist` | 空 | 空（已填充 2 个槽位）；
  - `block 2` 与 `block 3`：尚未分配。
- **块表（Block table，中间）**：记录逻辑块到物理块的映射关系及已填充槽位数（`# Filled`）：

| 逻辑块编号 | 物理块编号（Physical block number） | 已填充槽位数（# Filled） |
| :--- | :---: | :---: |
| `block 0` | `7` | `4` |
| `block 1` | `1` | `2` |
| `block 2` | `–` | `–` |
| `block 3` | `–` | `–` |

- **物理 KV 块（Physical KV blocks，右侧）**：物理显存被划分为等长块（`block 0` 至 `block 7`），无需连续分配：
  - 逻辑 `block 0` 通过块表映射到物理 `block 7`（存放 `Alan`、`Turing`、`is`、`a`）；
  - 逻辑 `block 1` 通过块表映射到物理 `block 1`（存放 `computer`、`scientist`）。
- **参考文献脚注**：Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023.

---

### Slide 06 · 本讲议程总览

![Slide 06：本讲议程总览](/assets/slides/lec21-sglang-serving/slide-06.jpg)

本讲（Outline）围绕三大核心系统主题展开：

- **基于 RadixAttention 的 KV Cache 管理**（KV Cache Management with RadixAttention）
- **缓存感知调度与负载均衡**（Cache-aware scheduling and load balancing）
- **零开销调度器与工作进程**（Zero-overhead scheduler and worker）

---

## 二、基于 RadixAttention 的 KV Cache 管理

### Slide 07 · PagedAttention 共享机制中的显存与写时复制浪费

![Slide 07：PagedAttention 共享机制中的显存与写时复制浪费](/assets/slides/lec21-sglang-serving/slide-07.jpg)

本页剖析 **PagedAttention 前缀共享机制中的资源浪费**（Waste in PagedAttention sharing）：

- **双样本对比图示**：`Sample A`（左侧黄色）与 `Sample B`（右侧绿色）共享几乎相同的长提示词前缀，两者仅在最后一个未填满的块中出现分歧：
  - **前三个逻辑块完全相同（粉色）**：
    - `The | future | of | cloud`
    - `comput-ing | is | likely | to`
    - `be | charac-terized | by | several`
    - 这三个逻辑块直接指向中央 `Physical KV blocks` 中同一组物理块，实现零拷贝共享。
  - **第四个逻辑块出现词元级分歧**：
    - `Sample A` 为 `key | trends | that | [空]`；
    - `Sample B` 为 `key | trends | each | [空]`。
- **写时复制（Copy-on-Write）开销**：
  - 由于 PagedAttention 以固定大小的块（block）为共享与引用计数粒度，当两个请求在同一块内的第三个槽位发生分歧（`that` 与 `each`）时，系统必须触发 **Copy-on-Write**（图中蓝色弧形箭头），将整个物理块复制一份，分别为 `Sample A` 与 `Sample B` 维护独立的物理块。
  - 这导致公共前缀中的 `key` 与 `trends` 被重复存储与拷贝。
- **底部核心结论**：除最后一个块之外，所有提示词块均可在请求之间共享（All prompt blocks (except the last) are *shared* across requests）；此外，PagedAttention 的块级共享难以在请求结束后跨多轮会话、跨用户、跨不同工作负载自动持久化复用任意粒度的公共前缀。

---

### Slide 08 · 使用 RadixAttention 管理 KV Cache

![Slide 08：使用 RadixAttention 管理 KV Cache](/assets/slides/lec21-sglang-serving/slide-08.jpg)

本页正式引入 SGLang 提出的 **RadixAttention** KV Cache 管理机制（Managing KV Cache with RadixAttention）：

- **将 KV 显存指针存储在基数树（radix tree，即压缩前缀树 prefix tree）中**：
  - 每条边（edge）代表一段词元序列/字符串（each edge is a string）；
  - 每个节点（node）保存该边对应 KV 张量的显存指针（each node contains memory pointers of KVs）；
  - 从根节点到任意节点的整条路径所拼接的字符串，即代表对应的提示词前缀（the whole path's string represent the prefix）。
- **为给定提示词检索可复用的 KV Cache**：
  - 在基数树中查找提示词的最长匹配前缀（lookup a prompt string's longest prefix from the radix tree）：通过逐边匹配实现极低开销的快速检索；
  - 返回结果包含两部分：**匹配到的前缀词元数量**（number of tokens in prefix matched）以及**对应的匹配节点**（the matched node）。
- **参考文献脚注**：Zheng et al., *SGLang: efficient execution of structured language model programs*, NeurIPS 2024.

---

### Slide 09 · 基数树（Radix Tree）前缀索引结构

![Slide 09：基数树前缀索引结构](/assets/slides/lec21-sglang-serving/slide-09.jpg)

本页以具体实例直观展示 **基数树**（Radix Tree）的层级结构与路径前缀语义：

- **树形结构图示（左侧）**：
  - 根节点向下分出两条边：
    - 左分支边为 `"the red fox"`，直达叶节点；
    - 右分支边为 `"you are an assistant."`，到达中间节点后进一步分出三条子边：
      - `"what is"`，继续分叉为两条叶边 `"the weather"` 与 `"jellyfish"`；
      - `"please"`，直达叶节点；
      - `"translate"`，直达叶节点。
  - 例如，从根沿 `"you are an assistant."` $\rightarrow$ `"what is"` $\rightarrow$ `"the weather"` 走完的路径，即对应完整前缀 `"you are an assistant. what is the weather"`。
- **结构定义（右侧标注）**：
  - 每条边对应一段字符串（each edge is a string）；
  - 整条路径上的字符串共同表示该节点对应的前缀（the whole path's string represent the prefix）。

---

### Slide 10 · 用于 KV Cache 管理的基数树与 CPU/GPU 协同存储

![Slide 10：用于 KV Cache 管理的基数树与 CPU/GPU 协同存储](/assets/slides/lec21-sglang-serving/slide-10.jpg)

本页阐明 RadixAttention 在主机内存（CPU）与设备显存（GPU）之间的分工协作（Radix Tree for KV Cache Management）：

- **CPU 与 GPU 的职责划分（右侧要点）**：
  - **基数树结构本身维护在 CPU 内存中**（RadixTree is maintained in CPU），仅存储轻量的词元序列索引与元数据；
  - 每条边对应一段字符串（each edge is a string）；
  - 整条路径的字符串表示完整前缀（the whole path's string represent the prefix）；
  - **树中每个节点保存指向 GPU 显存的指针**，指向该节点入边上各词元对应的实际 KV 张量（node points to the GPU memory storing the KVs on the edge）。
- **指针映射图示（右下角 `KV in GPU mem` 区域）**：
  - 边 `"you are an assistant."` 末端节点通过红色虚线箭头指向 GPU 显存中存放 `"you are an assistant."` 的橙色 KV 张量组；
  - 边 `"translate"` 末端节点通过红色虚线箭头指向 GPU 显存中存放 `"translate"` 的橙色 KV 张量组。

---

### Slide 11 · 基数树边前缀与 GPU 显存 KV 指针映射（续）

![Slide 11：基数树边前缀与 GPU 显存 KV 指针映射](/assets/slides/lec21-sglang-serving/slide-11.jpg)

本页为 Slide 10 的聚焦强化视图（Radix Tree for KV Cache Management），将右侧文字焦点集中于基数树语义与显存映射关系本身：

- **左侧树结构与右下角 `KV in GPU mem`**：保持相同的提示词前缀树（`"the red fox"`、`"you are an assistant."` 及其子分支 `"what is"` $\rightarrow$ `"the weather"` / `"jellyfish"`、`"please"`、`"translate"`），并保留从 `"you are an assistant."` 与 `"translate"` 节点指向 GPU 显存 KV 块的红色虚线指针。
- **右侧核心规则重申**：
  - 每条边是一段字符串（each edge is a string）；
  - 整条路径上的字符串拼接构成前缀（the whole path's string represent the prefix）；
  - 节点指向存储对应边上 KV 数据的 GPU 显存位置（node points to the GPU memory storing the KVs on the edge）。

---

### Slide 12 · 基数树演进（1–2）：为新请求插入初始 KV Cache

![Slide 12：为新请求插入初始 KV Cache](/assets/slides/lec21-sglang-serving/slide-12.jpg)

从本页起至 Slide 19，课程逐步演示 SGLang 论文中 RadixAttention 基数树在 9 个连续时刻的动态演进过程。本页展示阶段 **(1)** 与 **(2)**（Add KV for New Request Radix Tree）：

- **状态 (1)**：初始时刻基数树为空，仅包含一个灰色的根节点（无任何已缓存前缀）。
- **状态 (2)**：首个对话请求到达并执行完成，系统将其完整上下文及生成结果的 KV Cache 保留在显存中，并在基数树根节点下插入一条新边与绿色叶节点 `a`（绿色表示本步新增节点），边内容为：
  - `You are a helpful assistant.`
  - `User: Hello!`
  - `Assistant: Hi!`

---

### Slide 13 · 基数树演进（3）：为多轮对话的下一轮用户输入追加 KV Cache

![Slide 13：为多轮对话的下一轮用户输入追加 KV Cache](/assets/slides/lec21-sglang-serving/slide-13.jpg)

本页展示阶段 **(3)**（Add KVs for Next Round User Input in Chat）：

- 同一用户发起第二轮对话输入 `User: Solve this problem ...`。
- 调度器在基数树中进行前缀匹配，直接命中先前的节点 `b`（蓝色表示缓存命中节点，完整覆盖 `You are a helpful assistant. / User: Hello! / Assistant: Hi!`），跳过该段历史上下文的预填充计算。
- 模型仅需对新输入及新回复计算 KV，并在节点 `b` 下方追加一条新边与绿色叶节点，边内容为：
  - `User: Solve this problem ...`
  - `Assistant: Sure! ...`

---

### Slide 14 · 基数树演进（4）：新用户请求到达时的节点分裂与分支插入

![Slide 14：新用户请求到达时的节点分裂与分支插入](/assets/slides/lec21-sglang-serving/slide-14.jpg)

本页展示阶段 **(4)**（Node Split and Add for a new user's request）：

- 一名新用户发送请求，共享相同的系统提示词 `You are a helpful assistant.`，但后续用户输入变为 `User: What can you do?`。
- **节点分裂（`node split`，图中红色斜体标注）**：由于新请求仅匹配了原有边的前半段，基数树在 `You are a helpful assistant.` 末尾处将原边分裂，生成一个蓝色的公共前缀中间节点，无需重新计算系统提示词的 KV Cache。
- **分裂后的双分支结构**：
  - 左侧分支保留第一位用户的两轮对话：`User: Hello! / Assistant: Hi!` $\rightarrow$ `User: Solve this question... / Assistant: Sure! ...`（叶节点 `c`）；
  - 右侧分支为新用户插入绿色叶节点 `d`，边内容为 `User: What can you do? / Assistant: I can ...`。
- **参考文献脚注**：Zheng et al., *SGLang: efficient execution of structured language model programs*, NeurIPS 2024.

---

### Slide 15 · 基数树演进（5）：显存溢出时的 LRU 节点驱逐

![Slide 15：显存溢出时的 LRU 节点驱逐](/assets/slides/lec21-sglang-serving/slide-15.jpg)

本页展示阶段 **(5)**（Node Eviction after next round of input）：

- 第二位用户继续发送新一轮请求（`User: Write a story ...`），命中 `You are a helpful assistant.` 与 `User: What can you do? / Assistant: I can ...` 两个蓝色节点，并在其下方追加绿色叶节点 `User: Write a story ... / Assistant: Sure! ...`。
- **基于 LRU 的叶节点驱逐**：当 GPU 显存中的 KV Cache 容量溢出时，系统按最近最少使用策略（LRU）优先驱逐最早未被访问的叶节点——此处左侧分支最底端的叶节点 `c` 被驱逐（图中以橙色虚线 `evicted` 与虚线框 `X` 标示），释放其占用的 GPU 显存块供新分支使用。
- **底部红色斜体说明**：若缓存溢出，使用频率最低/最久未使用的 KV 节点将从 GPU 缓存中被驱逐（least used KV nodes are evicted from GPU Cache if over flow）。
- **参考文献脚注**：Zheng et al., *SGLang: efficient execution of structured language model programs*, NeurIPS 2024.

---

### Slide 16 · 基数树演进（6）：插入带上下文学习示例的用户请求 KV Cache

![Slide 16：插入带上下文学习示例的用户请求 KV Cache](/assets/slides/lec21-sglang-serving/slide-16.jpg)

本页展示阶段 **(6)**（Add KV for User Request with In-context Examples）：

- 一个包含少样本上下文示例（In-context Examples / Few-shot）的新请求到达，其提示词未与现有系统提示词共享前缀，因此直接从根节点引出一条新分支并生成绿色叶节点 `e`。
- 新增边的内容包含上下文示例及首个待答问题与回答：
  - `Question 1: ...` / `Answer 1: ...`
  - `Question 2: ...` / `Answer 2:...`
  - `Question 3: ..` / `Answer 3: ..`
- 左侧原有对话子树此时均处于空闲缓存状态（灰色节点）。
- **参考文献脚注**：Zheng et al., *SGLang: efficient execution of structured language model programs*, NeurIPS 2024.

---

### Slide 17 · 基数树演进（7）：少样本前缀共享与多查询分支扩展

![Slide 17：少样本前缀共享与多查询分支扩展](/assets/slides/lec21-sglang-serving/slide-17.jpg)

本页展示阶段 **(7)**（Add KV for User Request with In-context Examples）：

- 随后一批新的少样本查询请求到达，它们携带完全相同的上下文学习示例前缀（`Question 1: ...` 至 `Question 3:`），仅在 `Question 3` 的具体提问上不同（分别为 `When ...` 与 `How ...`）。
- 右侧少样本分支发生节点分裂，形成蓝色的共享前缀节点（保存 `Question 1`、`Answer 1`、`Question 2`、`Answer 2` 与 `Question 3:` 的公共 KV Cache），其下挂接三个并列分支：
  - 原有分支（灰色）：`What ... / Answer 3: ...`；
  - 新增分支 1（绿色）：`When ... / Answer 3: ...`；
  - 新增分支 2（绿色）：`How ... / Answer 3: ...`。
- 左侧原对话分支节点在图中依次标号为 `f`（`User: Hello! / Assistant: Hi!`）、`g`（`User: What can you do? / Assistant: I can ...`）与 `h`（`User: Write a story ... / Assistant: Sure! ...`）。
- **参考文献脚注**：Zheng et al., *SGLang: efficient execution of structured language model programs*, NeurIPS 2024.

---

### Slide 18 · 基数树演进（8）：旧会话恢复后的 KV Cache 驱逐

![Slide 18：旧会话恢复后的 KV Cache 驱逐](/assets/slides/lec21-sglang-serving/slide-18.jpg)

本页展示阶段 **(8)**（KV Eviction after next round of prior user session）：

- 早期第一位用户的会话重新活跃，命中左侧路径 `You are a helpful assistant.` 与 `User: Hello! / Assistant: Hi!`（两个蓝色命中节点）。由于该会话之前的第二轮记录已在阶段 (5) 被驱逐，系统重新计算并追加第二轮与最新第三轮对话，生成绿色叶节点 `i`：
  - `User: Solve this question... / Assistant: Sure! ...`
  - `User: How about ..? / Assistant: It is a ...`
- **级联驱逐**：GPU 缓存再次触发溢出，系统自底向上按 LRU 依次驱逐最久未用的第二位用户整条分支（节点 `h` 与 `g`，图中以橙色虚线与两个 `X` 框标注 `evicted`）。
- 右侧三个少样本查询叶节点（标号为 `j`、`k`、`l`）因近期访问过而得以保留。
- **底部红色斜体说明**：若缓存溢出，最久未使用的 KV 节点将从 GPU 缓存中被驱逐（least used KV nodes are evicted from GPU Cache if over flow）。
- **参考文献脚注**：Zheng et al., *SGLang: efficient execution of structured language model programs*, NeurIPS 2024.

---

### Slide 19 · 基数树演进（9）：上下文提示多路生成与跨分支 KV 驱逐

![Slide 19：上下文提示多路生成与跨分支 KV 驱逐](/assets/slides/lec21-sglang-serving/slide-19.jpg)

本页展示阶段 **(9)**（Next round of In-context Prompt – Evicting KVs），完整体现 RadixAttention 对多路采样（Parallel Sampling / Self-Consistency）的支持：

- 针对 `What ... / Answer 3:` 这一少样本问题，请求发起多路候选回答生成。系统连续命中两个蓝色前缀节点（公共少样本示例节点与 `What ... / Answer 3:` 节点），并在后者下方展开 4 条并行生成分支：
  - `This is ...`（灰色，复用已有前缀/生成片段）；
  - `Let us ...`（绿色，新增生成）；
  - `We can ...`（绿色，新增生成）；
  - `To solve ...`（绿色，新增生成）。
- **跨子树 LRU 驱逐**：为容纳新生成的三路分支 KV Cache，系统同时驱逐了全局最久未用的三个叶节点（图中三处橙色虚线 `evicted` 与 `X`）：左侧对话树的叶节点 `i`，以及右侧少样本分支中未被本次访问的叶节点 `k`（`When ...`）与 `l`（`How ...`）。
- **底部红色斜体说明**：若缓存溢出，最久未使用的 KV 节点将从 GPU 缓存中被驱逐（least used KV nodes are evicted from GPU Cache if over flow）。
- **参考文献脚注**：Zheng et al., *SGLang: efficient execution of structured language model programs*, NeurIPS 2024.

---

## 三、缓存感知调度与负载均衡

### Slide 20 · 议程推进：缓存感知调度与负载均衡

![Slide 20：议程推进 缓存感知调度与负载均衡](/assets/slides/lec21-sglang-serving/slide-20.jpg)

议程（Outline）推进至第二部分（红色箭头指向第二项）：

- 基于 RadixAttention 的 KV Cache 管理（KV Cache Management with RadixAttention）
- **$\rightarrow$ 缓存感知调度与负载均衡**（Cache-aware scheduling and load balancing）
- 零开销调度器与工作进程（Zero-overhead scheduler and worker）

---

### Slide 21 · 集成 RadixAttention 的请求调度器

![Slide 21：集成 RadixAttention 的请求调度器](/assets/slides/lec21-sglang-serving/slide-21.jpg)

本页对比展示了引入 RadixAttention 之后的请求调度器（Scheduler with RadixAttention），其中第 4 项（橙色高亮）是相较于基础调度器（Slide 03）最核心的演进：

1. 接收输入消息（Receive input messages）
2. 流式返回模型输出（Stream model outputs）
3. 检查停止条件（Check the stop conditions）
4. **维护基数树并执行请求重排**（Maintaining radix tree and request reorder）
5. 为下一批次分配显存（Allocate memory for the next batch）

右侧主循环骨架保持一致，核心调度逻辑封装在 `get_next_batch_to_run()` 与 `process_batch_result()` 中：

```python
while True:
    recv_reqs = recv_requests()
    process_input_requests(recv_reqs)
    batch = get_next_batch_to_run()
    result = run_batch(batch)
    process_batch_result(batch, result)
```

- **参考文献脚注**：Zheng et al., *SGLang: efficient execution of structured language model programs*, NeurIPS 2024.

---

### Slide 22 · SGLang 调度器内部执行逻辑剖析

![Slide 22：SGLang 调度器内部执行逻辑剖析](/assets/slides/lec21-sglang-serving/slide-22.jpg)

本页深入剖析 **SGLang 调度器内部实现**（Inside Scheduler of SGLang），拆解 `get_next_batch_to_run()` 与结果处理的核心状态机：

- **`get_next_batch_to_run()` 调度分支**：
  - **若存在刚完成预填充（prefill）的批次**：将已完成预填充的请求移入解码批次（moving the completed prefill to decode batch）。
  - **若存在新的预填充请求**：调用 `get_new_batch_prefill`：
    - 根据当前批次中的可用槽位以及等待队列中的请求情况（计算各请求的调度优先级），选取新请求并调用 `addPrefill` 加入预填充批次。
  - **若无新的预填充请求**：调用 `update_running_batch()` 继续执行解码阶段：
    - 通过 `check_decode_mem` 检查当前 GPU 显存是否足以支撑所有运行中请求的下一步解码：
      - **充足（`yes`）** $\rightarrow$ 执行 `prepare_for_decode`，并调低 `new_token_ratio`（保守预估的新生成词元比例系数，以允许更高并发）；
      - **不足（`no`）** $\Rightarrow$ 执行 `batch.retract_decode`（回退/抢占部分解码请求），调高 `new_token_ratio`，并将被回退的请求重新放回 `prefill_waiting_list` 等待队列。
- **`process_batch_result` 结果处理**：
  - 检查批次中是否有请求已满足停止条件而完成；
  - 对已完成请求释放其 KV Cache 占用——**仅释放引用计数，而非立刻回收物理显存**（only reference, not actually free mem），使对应的 KV 块继续留在基数树中供后续请求复用，直至显存紧张时由 LRU 统一驱逐。

---

### Slide 23 · 基于 RadixAttention 的 KV 缓存感知调度器与前缀排序算法

![Slide 23：基于 RadixAttention 的 KV 缓存感知调度器与前缀排序算法](/assets/slides/lec21-sglang-serving/slide-23.jpg)

本页给出 **KV 缓存感知调度器**（KV Cache-aware Scheduler with RadixAttention）的核心策略、命中率定义与伪代码实现：

- **最长前缀优先调度策略**：
  - 对等待队列中的请求，按其在基数树中匹配到的前缀长度进行排序（For requests in the queue, sort the requests according to matched prefix length），优先调度匹配前缀更长的请求以最大化 KV Cache 命中率（to maximize the KV cache hit），避免热点前缀在请求等待期间被 LRU 驱逐。
- **缓存命中率定义（Hit rate）**：

$$\text{Hit rate} = \frac{\#\text{cached tokens}}{\#\text{total prompt tokens}}$$

- **批处理构造伪代码（右侧）**：

```python
def get_next_batch():
    # Match prefix
    for req in waiting_queue:
        req.prefix_length = match_prefil(req, radix_tree_cache)

    # Sort according to the prefix_length
    waiting_queue.sort()

    # Add requests in the next batch within memory constraint
    next_prefill_batch = []
    for req in waiting_queue:
        if can_run(req):
            next_prefill_batch.append(req)

    return next_prefill_batch
```

*(注：原幻灯片伪代码中前缀匹配函数写作 `match_prefil`，实际含义为在 `radix_tree_cache` 中执行前缀匹配并记录 `req.prefix_length`。)*

- **参考文献脚注**：Zheng et al., *SGLang: efficient execution of structured language model programs*, NeurIPS 2024.

---

### Slide 24 · 缓存感知负载均衡器：传统轮询数据并行的缓存命中瓶颈

![Slide 24：传统轮询数据并行的缓存命中瓶颈](/assets/slides/lec21-sglang-serving/slide-24.jpg)

当服务扩展至多工作节点（多 GPU 副本）集群时，单机 RadixAttention 必须配合 **缓存感知负载均衡器**（Cache-aware Load Balancer）：

- **核心背景**：需要在多个工作节点（worker nodes）上协同维护各自的 KV Cache（Maintain KV-Caches on multiple worker nodes）。
- **反面基线：轮询数据并行（`Round Robin Data Parallel (SGLang v0.3)`）**：
  - 左侧进入 4 条请求：两条蓝色 `Prefix 1` 请求与两条橙色 `Prefix 2` 请求。
  - 中央的 `Round Robin Router`（轮询路由器）不感知前缀内容，机械地将请求轮流分发给两个 `Workers`。
  - 结果右侧每个 Worker 都同时收到一条 `Prefix 1` 和一条 `Prefix 2`，导致相同的公共前缀被分散到不同节点上重复计算与缓存，缓存容量被成倍稀释。
  - **实测表现（右上角负向标注）**：不具备缓存感知能力，缓存命中率仅约 **20%**（Not cache aware, ~20% Cache Hit Rate）。
- **参考文献脚注**：Zheng et al., *SGLang: efficient execution of structured language model programs*, NeurIPS 2024.

---

### Slide 25 · 缓存感知负载均衡器：基于近似基数树的缓存感知路由

![Slide 25：基于近似基数树的缓存感知路由](/assets/slides/lec21-sglang-serving/slide-25.jpg)

本页介绍 SGLang v0.4 引入的 **缓存感知数据并行路由**（`Cache Aware Data Parallel (SGLang v0.4)`）：

- **核心路由原则**：
  - 预测各工作节点上的前缀 KV Cache 命中率（Predict prefix KV cache hit rates on workers）；
  - 将请求优先路由至前缀匹配率最高的工作节点（Select those with the highest match rates）。
- **架构图示**：
  - 左侧同样进入两条蓝色 `Prefix 1` 请求与两条橙色 `Prefix 2` 请求。
  - 中央的 **Cache-Aware Router**（缓存感知路由器）为每个下游 Worker 维护一棵轻量的 **Approximate Tree**（近似基数树，灰色树图标），用以低开销预测对应 Worker 上真实 **Actual Tree**（实际基数树，绿色树图标）中的缓存状态。
  - 路由结果（右侧）：两条 `Prefix 1` 请求被定向汇聚至上方 Worker，两条 `Prefix 2` 请求被定向汇聚至下方 Worker，从而在各节点内部实现高局部性前缀复用。
  - **实测表现（右上角正向标注）**：具备缓存感知能力，缓存命中率大幅提升至约 **75%**（Cache aware, ~75% Cache Hit Rate）。
- **参考文献脚注**：Zheng et al., *SGLang: efficient execution of structured language model programs*, NeurIPS 2024.

---

### Slide 26 · 缓存感知负载均衡器的副本映射与吞吐性能对比

![Slide 26：缓存感知负载均衡器的副本映射与吞吐性能对比](/assets/slides/lec21-sglang-serving/slide-26.jpg)

本页以副本亲和映射图与实测数据表量化 **缓存感知负载均衡器**（Cache-aware Load Balancer）的收益：

- **前缀到副本组的亲和路由示意（上半部分）**：
  - 路由树将 `Prefix 1` 对应的请求集合导向 `Replica 1, replica 2`；
  - 将 `Prefix 2` 对应的请求集合导向 `Replica 3, replica 4`。
  - 在保障负载均衡的同时，显著减少跨副本的重复预填充计算。
- **轮询与缓存感知负载均衡性能对比表（下半部分）**：

| 评测指标 | 轮询路由（Round robin） | 缓存感知负载均衡器（Cache aware load balancer） |
| :--- | :---: | :---: |
| **吞吐量（Throughput, token/s）** | `82665` | `158596` |
| **缓存命中率（Cache hit rate）** | `20%` | `75%` |

从实测结果可见，缓存命中率由 `20%` 提升至 `75%` 后，系统整体吞吐量几乎翻倍（约 **1.92 倍**加速）。

- **参考文献脚注**：Zheng et al., *SGLang: efficient execution of structured language model programs*, NeurIPS 2024.

---

## 四、零开销调度器、工作进程重叠与系统全链路

### Slide 27 · 议程推进：零开销调度器与工作进程

![Slide 27：议程推进 零开销调度器与工作进程](/assets/slides/lec21-sglang-serving/slide-27.jpg)

议程（Outline）推进至第三部分（红色箭头指向第三项）：

- 基于 RadixAttention 的 KV Cache 管理（KV Cache Management with RadixAttention）
- 缓存感知调度与负载均衡（Cache-aware scheduling and load balancing）
- **$\rightarrow$ 零开销调度器与工作进程**（Zero-overhead scheduler and worker）

---

### Slide 28 · 阻塞式调度器引入的 CPU 调度开销

![Slide 28：阻塞式调度器引入的 CPU 调度开销](/assets/slides/lec21-sglang-serving/slide-28.jpg)

本页揭示传统同步阻塞调度器导致的 GPU 空泡与 **CPU 调度开销**（CPU Overhead with Scheduler）：

- **CPU/GPU 串行执行时间线（顶部图示）**：
  - `CPU` 行上的 `Scheduler` 与 `GPU` 行上的 `Model Worker` 严格交替串行执行：`Scheduler` $\rightarrow$ `Model Worker` $\rightarrow$ `Scheduler` $\rightarrow$ `Model Worker` $\rightarrow$ `Scheduler` $\rightarrow$ `Model Worker`。
  - 每当 CPU 在执行调度逻辑时，昂贵的 GPU 处于完全空闲状态（出现明显计算空泡）。
- **理想目标（居中标注）**：实现 GPU 满载利用，彻底消除 CPU 调度开销（Ideal case: full GPU usage, eliminate CPU overhead）。
- **CPU 调度器的五项核心工作（左下角 `Jobs of the CPU scheduler`）**：
  - 接收用户的输入消息（Receives input messages from the user）；
  - 处理模型工作进程返回的结果（Processes results from the model worker）；
  - 检查停止条件（Checks the stop conditions）；
  - 执行前缀匹配与请求重排（Runs prefix matching and request reorder）；
  - 为下一批次分配显存（Allocates memory for the next batch）。
- **同步阻塞伪代码（右下角 `Pseudo code (every line is blocking)`）**：

```python
while True:
    recv_reqs = recv_requests()
    process_input_requests(recv_reqs)
    batch = get_next_batch_to_run()
    result = run_batch(batch)
    process_batch_result(batch , result)
```

由于上述每一行调用都是同步阻塞的，CPU 必须等待 `run_batch(batch)` 完成并同步回传结果后才能启动下一轮调度，而 GPU 亦必须等待整个 CPU 调度流程结束后才能启动下一轮前向计算。

---

### Slide 29 · 重叠 CPU 调度器与 GPU 模型工作进程

![Slide 29：重叠 CPU 调度器与 GPU 模型工作进程](/assets/slides/lec21-sglang-serving/slide-29.jpg)

本页阐述如何 **重叠 CPU 调度器与 GPU 模型工作进程**（Overlap CPU scheduler and GPU worker）以隐藏 CPU 调度延迟：

- **阻塞调度与重叠调度时间线对比（顶部图示）**：
  - **阻塞式调度器（Blocking Scheduler）**：`Scheduler` 与 `Model Worker` 串行交替，GPU 轨道存在大量空白等待区间；
  - **重叠式调度器（Overlapped Scheduler）**：仅首个批次需要前置 `Scheduler` 启动，此后当 GPU 正在执行当前批次的 `Model Worker` 时，CPU 并行提前执行下一批次的 `Scheduler` 逻辑，使 GPU 上的连续 `Model Worker` 紧密衔接、消除空闲间隙。
- **CPU 调度器职责列表（左下角 `Jobs of the CPU scheduler`）**：
  - 接收输入消息（Receive input messages）；
  - 流式发送模型输出（Stream model outputs）；
  - 检查停止条件（Check the stop conditions）；
  - 维护基数树并执行前缀匹配（Maintaining radix tree and run prefix matching）；
  - 为下一批次分配显存（Allocate memory for the next batch）。
- **核心设计思想（右下角 `Ideas`）**：
  - **延迟停止条件检查以解除数据依赖**（Resolve the dependency by delaying the stop condition check）：当前步无需阻塞等待 GPU 采样结果返回以判断是否命中 `[EOS]`，而是乐观地提前为下一步准备元数据与调度批次，待前一步结果异步返回后再滞后一步处理终止逻辑（最多多算 1 个词元即被丢弃）；
  - **利用 CUDA 事件（CUDA events）与 CUDA 流（CUDA streams）实现细粒度异步调度**（Use CUDA events and streams to do fine-grained scheduling）。
- **参考文献脚注**：*NanoFlow: Towards Optimal Large Language Model Serving Throughput*, Kan Zhu et al.

---

### Slide 30 · 零开销 CPU 调度的实际性能剖析轨迹

![Slide 30：零开销 CPU 调度的实际性能剖析轨迹](/assets/slides/lec21-sglang-serving/slide-30.jpg)

本页结合真实 GPU 性能剖析工具轨迹展示 **零开销 CPU 调度**（Zero-overhead CPU scheduling）的工程落地效果：

- **上半部分**：重申 `Overlapped Scheduler` 的并行重叠模型——CPU 端的 `Scheduler` 与 GPU 端的连续 `Model Worker` 块完全并行。
- **下半部分（NVIDIA Nsight Systems 时间线剖析截图，时间窗口 `+250ms` 至 `+280ms`）**：
  - 在 `Processes (106)` $\rightarrow$ `[123335] python` $\rightarrow$ `CUDA HW (0000:04:00.0)` 硬件轨道下，`[All Streams]` 上的蓝紫色 GPU 核函数执行条带几乎无缝铺满整个时间轴：
    - **99.8% Kernels**（核函数计算占比高达 99.8%）；
    - **0.2% Memory**（显存拷贝/操作仅占 0.2%）。
  - 下方 `Threads (15)` 展示了 `[123335] pt_main_thread` 与 `[124390] pt_main_thread` 的运行情况：CPU 调度线程在 `OS runtime libraries`（如 `sem_wait`）与极短的 `CUDA API` 启动脉冲之间异步协作，成功将全部调度开销隐藏在 GPU 持续计算时间之内。

---

### Slide 31 · 调度器与工作进程重叠带来的吞吐提升基准测试

![Slide 31：调度器与工作进程重叠带来的吞吐提升基准测试](/assets/slides/lec21-sglang-serving/slide-31.jpg)

本页以实际基准测试柱状图展示 **调度器与工作进程重叠带来的性能提升**（Increased Performance of Scheduler-worker Overlapping）：

- **基准测试配置**：`Llama 3.2 3B Throughput Benchmark on H100 (Higher is Better)`（NVIDIA H100 GPU 上运行 Llama 3.2 3B 模型的输出吞吐量，单位 `token/s`，纵轴范围 `0` 至 `6000`）。由于小参数模型在 H100 上单步前向计算极快，CPU 调度开销在总耗时中占比尤为突出，因此该场景最能检验零开销调度器的实效。
- **三组系统实测吞吐对比**：
  - **SOTA OSS baseline**（蓝色柱）：约 `4150 token/s`；
  - **SGLang v0.3**（红色柱）：约 `4900 token/s`；
  - **SGLang v0.4**（黄色柱）：约 `5500 token/s`。
- **左侧核心结论**：SGLang v0.4 相比当时的最先进开源基线快 **1.3 倍**（1.3x faster than SOTA OSS baseline）。

---

### Slide 32 · SGLang 端到端完整请求执行流

![Slide 32：SGLang 端到端完整请求执行流](/assets/slides/lec21-sglang-serving/slide-32.jpg)

本页通过三大架构分区与 14 个带编号的数据流步骤，完整勾勒 **SGLang 端到端请求执行全链路**（Full Execution Flow on SGLang）：

- **三大系统分区**：
  - **服务端组件（Server Components，左列）**：`User Client`、`FastAPI Server`、`TokenizerManager`、`DetokenizerManager`；
  - **调度器（Scheduler，中列）**：`process_input_requests`、`get_next_batch_to_run`、`run_batch`、`process_batch_result`；
  - **模型执行组件（Model Components，右列）**：`TpModelWorker`（张量并行模型工作进程）、`ModelRunner`、`Model`、`AttentionBackend`。
- **完整 14 步端到端数据流**：
  1. `User Client` $\rightarrow$ `FastAPI Server`：客户端通过 HTTP/API 发送推理请求；
  2. `FastAPI Server` $\rightarrow$ `TokenizerManager`：Web 服务层将原始文本转发给分词管理器；
  3. `TokenizerManager` $\rightarrow$ `Scheduler::process_input_requests`：完成分词编码后，将词元化请求送入调度器输入处理阶段；
  4. `process_input_requests` $\rightarrow$ `get_next_batch_to_run`：入队并触发下一运行批次的缓存感知选取与编排；
  5. `get_next_batch_to_run` $\rightarrow$ `run_batch`：将组装好的批次提交执行；
  6. `run_batch` $\rightarrow$ `TpModelWorker`：调度器下发批次元数据至张量并行模型工作进程；
  7. `TpModelWorker` $\rightarrow$ `ModelRunner`：交由底层模型运行器准备张量与 CUDA Graph/前向上下文；
  8. `ModelRunner` $\rightarrow$ `Model`：调用具体大模型网络结构的前向传播；
  9. `Model` $\rightarrow$ `AttentionBackend`：在各 Transformer 层调用高效注意力后端（如 FlashInfer / FlashAttention 等）读写 RadixAttention KV 显存；
  10. `AttentionBackend` $\rightarrow$ `Scheduler::process_batch_result`：前向计算与采样生成的词元结果回传给调度器进行状态更新与停止条件检查；
  11. `process_batch_result` $\rightarrow$ `DetokenizerManager`：将新生成的词元 ID 推送至反分词管理器；
  12. `DetokenizerManager` $\rightarrow$ `TokenizerManager`：反分词为增量文本字符串后回传至管理器汇总流式响应；
  13. `TokenizerManager` $\rightarrow$ `FastAPI Server`：由服务端接口层封装流式输出包；
  14. `FastAPI Server` $\rightarrow$ `User Client`：最终将生成的文本结果流式返回给用户客户端。

---

### Slide 33 · 现代 LLM 推理服务器的进阶特性

![Slide 33：现代 LLM 推理服务器的进阶特性](/assets/slides/lec21-sglang-serving/slide-33.jpg)

除 KV Cache 管理、缓存感知调度与零开销执行外，现代生产级 LLM 推理服务器还集成以下四项进阶特性（Additional Features of LLM Server）：

1. **投机解码（Speculative Decoding：`SpecForge`）**：结合草稿模型与目标模型并行验证加速解码（算法原理参见 [Lecture 07（序列解码与投机解码）](../lec07-decoding/)）；
2. **高效受限解码（Efficient Constraint Decoding：`XGrammar`）**：基于编译加速的下推自动机与位掩码引擎，低开销强制模型输出严格符合 JSON Schema、正则表达式或上下文无关文法（CFG）的结构化结果；
3. **专家并行（Expert Parallelism：`DeepEP`）**：针对大规模 MoE 架构的高吞吐、低延迟 All-to-All 专家通信库（MoE 架构参见 [Lecture 14（专家混合模型 MoE）](../lec14-moe/)）；
4. **特定模型架构优化支持（Model-specific Support：`MLA`）**：针对多头潜在注意力（Multi-head Latent Attention，如 DeepSeek-V2/V3 系列）的专用低秩 KV 压缩存储与融合算子支持。

---

### Slide 34 · 大语言模型推理服务全篇总结

![Slide 34：大语言模型推理服务全篇总结](/assets/slides/lec21-sglang-serving/slide-34.jpg)

本页系统总结大语言模型推理服务的核心技术脉络（Summary of LLM Serving）：

1. **基础 LLM 请求调度器**（Basic LLM Request Scheduler）
2. **连续批处理**（Continuous Batching）
   - 高效处理变长输入与变长输出请求（handling requests with varying lengths）
3. **基于 PagedAttention 的 KV Cache 管理**（KV Cache Management with PagedAttention）
   - 利用块表组织非连续的物理注意力显存块（Use block table to organize the physical attention block）
4. **基于 RadixAttention 的 KV Cache 管理**（KV Cache Management with RadixAttention）
   - 利用基数树按提示词前缀维护并自动跨请求复用 KV Cache（using radix tree to maintain KVs based on prompt prefix）
   - 缓存感知的多节点负载均衡（Load balancing）

---

### Slide 35 · 课堂测验（Quiz）

![Slide 35：课堂测验](/assets/slides/lec21-sglang-serving/slide-35.jpg)

本页为课程收尾的 **课堂测验**（Quiz）环节，供学生即时回顾并检验对 RadixAttention 前缀树分裂与 LRU 驱逐、缓存感知调度排序、缓存感知负载均衡以及零开销 CPU/GPU 重叠调度的掌握程度。
