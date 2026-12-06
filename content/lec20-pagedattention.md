本讲改编自 vLLM 核心作者 Woosuk Kwon 的客座讲座，系统剖析大语言模型在线推理服务的核心瓶颈，深入拆解 PagedAttention 的分页虚拟化 KV Cache 管理机制及其在 vLLM v0.1.7 中的源码实现，并全面介绍现代开源推理引擎 vLLM 在降低 CPU 开销、GPU 算子融合、多维并行与混合架构内存分配上的工程优化体系。

## 一、LLM 服务背景与推理过程

### Slide 01 · 课程主题：面向高效 LLM 推理引擎的 PagedAttention 与 vLLM

![Slide 01：课程标题与主讲来源](/assets/slides/lec20-pagedattention/slide-01.jpg)

- **标题**：Paged Attention & vLLM for Efficient LLM Inference Engine（面向高效大语言模型推理引擎的 PagedAttention 与 vLLM）
- **来源标注**：改编自 Woosuk Kwon 的客座讲座（Adapted from the guest lecture by Woosuk Kwon）。

---

### Slide 02 · LLM 服务面临的核心问题

![Slide 02：LLM 服务的高算力成本与低 QPS 困境](/assets/slides/lec20-pagedattention/slide-02.jpg)

- 大语言模型通常运行在高端 GPU 上（例如 NVIDIA H100）。
- 然而，单张 GPU 每秒仅能服务屈指可数的查询请求（QPS）；即便是一个简单的查询（开启推理模式时），也可能需要耗时数分钟。
- **配图要点**：
  - 左侧引用了 Sam Altman 于 2025 年 3 月 27 日发布的推文（8.7M 浏览量）：用户对 ChatGPT 图像功能的热情导致“我们的 GPU 正在融化（GPUs are melting）”，因此不得不临时引入速率限制以优化效率，免费用户即将限制为每天 3 次生成。
  - 右侧引用了 2025 年 4 月 4 日的新闻标题《OpenAI 的 o3 推理模型运行成本极其高昂（OpenAI's o3 Reasoning Models Are Extremely Expensive to Run）》，副标题指出测试 OpenAI 的 o3 模型单次任务成本可能高达 \$30,000。

---

### Slide 03 · LLM 服务架构与真实负载规模

![Slide 03：大规模 LLM 在线服务系统与流量指标](/assets/slides/lec20-pagedattention/slide-03.jpg)

- **系统拓扑图示**：
  - 左侧为海量并发用户群（`user`），请求发往中央的 **LLM Server**（LLM 推理服务器）。
  - **LLM Server** 连接右侧两个核心后端组件：上方的 **Backend Computing Engine**（后端计算引擎）与下方的 **Memory (session data)**（存储会话数据的内存/显存），二者之间存在双向数据交互。
- **典型生产负载规模**：
  - 2 亿日活跃用户（200 million DAU）；
  - 每日 25 亿条提示词请求（2.5 billion prompt daily）；
  - 每秒 3 万次并发请求（30k reqs/s）。

---

### Slide 04 · 离线推理与在线服务对比

![Slide 04：Inference 与 Serving 的核心差异](/assets/slides/lec20-pagedattention/slide-04.jpg)

- **推理（Inference）**：
  - 通常是离线的（offline）：批处理吞吐量（batch throughput）是最核心的指标；
  - 单用户场景（single user）：无需维护多用户会话状态。
- **服务（Serving）**：
  - 在线实时响应（online）；
  - 多用户并发访问（multi-user）；
  - 延迟（Latency）至关重要！

---

### Slide 05 · LLM 服务模式：多用户单轮生成

![Slide 05：多用户单轮生成模式示意图](/assets/slides/lec20-pagedattention/slide-05.jpg)

- **模式定义**：多用户单轮生成（Multi-user Single Round Generation）。
- **交互图示**：
  - `User1` 向 LLM 发送 `Prompt1`，LLM 返回 `Answer1`；
  - `User2` 向 LLM 发送 `Prompt2`，LLM 返回 `Answer2`。
- **关键观察**：不同用户可能会发出完全相同的提示词（例如共享相同的系统提示词、任务模板或热门问题）。

---

### Slide 06 · LLM 服务模式：多轮对话

![Slide 06：多轮对话服务模式与历史状态保留问题](/assets/slides/lec20-pagedattention/slide-06.jpg)

- **模式定义**：多轮对话（Multi-round Chat）。
- **交互图示**：同一 `User` 与 LLM 连续进行多轮交互——发送 `Prompt 1` 获得 `Answer 1`，随后发送 `Prompt 2` 获得 `Answer 2`，再发送 `Prompt 3` 获得 `Answer 3`。
- **核心设计拷问**：LLM 服务器是否应该将用户的对话历史保留在 GPU 显存中，等待用户的下一轮输入？

---

### Slide 07 · LLM 服务模式：多路生成与上下文示例共享

![Slide 07：多路生成与少样本上下文提示词模式](/assets/slides/lec20-pagedattention/slide-07.jpg)

- **模式定义**：多路生成（Multi-Generation）。
- **上半部分图示**：单个 `User` 发送一条 `Prompt`，要求 LLM 同时生成多个候选回答（`Answer 1`、`Answer 2`、`Answer 3`）。由此引发思考：是否需要把整个 LLM 生成过程从头到尾独立执行三次？
- **下半部分图示**：`User` 发送带有少样本上下文示例的提示词（`Prompt w/ in-context examples`），同样要求 LLM 生成 `Answer 1`、`Answer 2`、`Answer 3`，其公共前缀更长，重复计算和重复存储的代价更加显著。

---

### Slide 08 · 高效 LLM 服务的目标与挑战

![Slide 08：高效 LLM 推理服务器的五大目标与挑战](/assets/slides/lec20-pagedattention/slide-08.jpg)

高效 LLM 服务器必须同时应对以下五大目标与挑战：

- 维护多用户会话状态（Maintain multi-user sessions）；
- 同时处理海量并发用户请求（Handle massive user requests at one time）；
- 支持超大参数模型与超长序列生成（Enable Large Model and Long sequence generation）；
- 兼顾优化吞吐量与延迟（Optimizing for Throughput and Latency）；
- 高效利用异构计算设备，如 CPU 与 GPU（Utilize heterogeneous devices (CPU/GPU)）。

---

### Slide 09 · LLM 推理过程：提示词预填充阶段

![Slide 09：LLM 推理的提示词并行预填充过程](/assets/slides/lec20-pagedattention/slide-09.jpg)

- **图示解析**：展示了输入提示词（Input prompt）`"A red fox"` 经过嵌入层（`Emb`）及自底向上堆叠的 $N$ 层 Transformer 层（`Layer 1` $\cdots$ `Layer N-1`、`Layer N`）的前向计算流程。
- 在每一层中，右侧词元通过因果注意力箭头依赖于自身及所有左侧历史词元的表示（如 `"red"` 关注 `"A"` 和 `"red"`，`"fox"` 关注 `"A"`、`"red"` 和 `"fox"`）。
- 所有输入提示词的词元可以一次性并行处理，最终在最后一个输入词元 `"fox"` 的顶层 `Layer N` 预测并输出第一个生成词元（图中示例输出为 `"the"`）。

---

### Slide 10 · LLM 推理过程：自回归解码第一步

![Slide 10：自回归生成将输出词元反馈为下一步输入](/assets/slides/lec20-pagedattention/slide-10.jpg)

- **图示解析**：在完成提示词 `"A red fox"` 的处理并生成词元 `"sits"` 后，虚线箭头将顶层生成的 `"sits"` 反馈回底层作为新一步的输入词元。
- 此时新词元 `"sits"` 依次经过 `Emb`、`Layer 1` $\cdots$ `Layer N-1`、`Layer N`。在每一层的注意力计算中，它都需要回顾前方所有词元 `"A"`、`"red"`、`"fox"` 在对应层的历史状态（图中黑色实线箭头），最终在 `Layer N` 顶层生成下一个词元 `"on"`。

---

### Slide 11 · LLM 推理过程：循环解码与停止条件

![Slide 11：自回归解码循环及终止条件说明](/assets/slides/lec20-pagedattention/slide-11.jpg)

- **图示解析**：上一步生成的 `"on"` 再次通过虚线反馈回底层输入，逐层向上聚合所有历史词元的注意力信息，在顶层生成新词元 `"a"`，如此往复（右侧以省略号表示持续迭代）。
- **重复生成直至满足以下停止条件（Repeat until）**：
  - 达到最大序列长度（例如 1M tokens）；
  - 生成特定终止词元（例如 `[EOS]`、`[EOT]`）；
  - 以及其他用户自定义的停止条件。

---

### Slide 12 · LLM 推理中的延迟瓶颈：顺序依赖

![Slide 12：自回归解码的严格顺序依赖限制 GPU 并行度](/assets/slides/lec20-pagedattention/slide-12.jpg)

- **图示解析**：在提示词 `"A red fox"` 之后，生成 `"sits"` 必须等待前一步完成，生成 `"on"` 必须等待 `"sits"` 输入并走完所有层，生成 `"a"` 又必须等待 `"on"` 完成（图中红色折线箭头标示了步与步之间无法打破的串行数据依赖链）。
- **核心结论**：**顺序依赖（Sequential dependency） $\rightarrow$ 难以进行 GPU 并行化（Hard for GPU parallelization）**。单条请求的解码阶段每次仅处理 1 个词元，计算强度极低，无法打满 GPU 的大规模并行算力。

---

## 二、LLM 推理服务架构、调度与连续批处理

### Slide 13 · LLM 推理服务器架构（vLLM / SGLang）

![Slide 13：SGLang 与 vLLM 共享的典型推理服务器架构](/assets/slides/lec20-pagedattention/slide-13.jpg)

- **架构说明**：SGLang 与 vLLM 共享相似的系统分层架构。
- **客户端接口层（Client API）**：
  - 原生生成接口（Native generation API）；
  - OpenAI 兼容接口（OpenAI-compatible API）；
  - 结构化语言前端（Structured language frontend）。
- **LLM 服务端内部模块（LLM Server）**：
  - **入口与调度控制面**：由 `FastAPI Server`、`Tokenizer`（分词器）和 `Scheduler`（调度器）组成，并与顶部的 `Request Queue`（请求队列）双向交互；
  - **执行与显存数据面**：调度器将组装好的批次下发给 `Model Worker`，内部包含 `Memory pool`（内存池）、`KV cache`（键值缓存）以及 `Attention backend`（注意力计算后端）；
  - **输出反分词路径**：`Model Worker` 产生的词元 ID 送入 `Detokenizer`（反分词器），还原为文本后流式返回给调度/服务前端并传回客户端。

---

### Slide 14 · LLM 请求调度器主循环

![Slide 14：LLM 请求调度器的五大职责与核心主循环代码](/assets/slides/lec20-pagedattention/slide-14.jpg)

- **调度器的五项核心职责**：
  1. 接收输入请求消息（Receive input messages）；
  2. 流式返回模型输出（Stream model outputs）；
  3. 检查停止条件（Check the stop conditions）；
  4. 对请求重新排序并准备执行批次（Reorder requests and prepare a batch）；
  5. 为新批次和正在运行的批次分配显存（Allocate memory for the next batch and running batch）。
- **调度器事件主循环伪代码**：

```python
while True:
    recv_reqs = recv_requests()
    process_input_requests(recv_reqs)
    batch = get_next_batch_to_run()
    result = run_batch(batch)
    process_batch_result(batch, result)
```

---

### Slide 15 · 服务端重叠调度器代码示例

![Slide 15：带重叠调度流水线的真实服务端调度器代码](/assets/slides/lec20-pagedattention/slide-15.jpg)

- **代码展示**：演示了真实推理引擎（如 SGLang 重叠调度器）如何将当前批次的 GPU 执行与上一批次的结果处理重叠，以掩盖 CPU 后处理开销。
- 图中用两个红框分别标出了“发起当前批次执行并将结果入队”与“出队处理上一批次结果”两个关键阶段：

```python
while True:
    recv_reqs = self.recv_requests()
    self.process_input_requests(recv_reqs)

    # [红框 1] 准备并异步启动当前批次
    batch = self.get_next_batch_to_run()
    self.cur_batch = batch

    if batch:
        result = self.run_batch(batch)
        self.result_queue.append((batch.copy(), result))

    if self.last_batch is None:
        # Create a dummy first batch to start the pipeline for overlap schedule.
        # It is now used for triggering the sampling_info_done event.
        tmp_batch = ScheduleBatch(
            reqs=None,
            forward_mode=ForwardMode.DUMMY_FIRST,
            next_batch_sampling_info=self.tp_worker.cur_sampling_info,
        )
        self.process_batch_result(tmp_batch, None)

    # [红框 2] 在当前 batch 运行的同时，处理上一批（last_batch）的输出结果
    if self.last_batch:
        # Process the results of the last batch
        tmp_batch, tmp_result = self.result_queue.popleft()
        tmp_batch.next_batch_sampling_info = (
            self.tp_worker.cur_sampling_info if batch else None
        )
        self.process_batch_result(tmp_batch, tmp_result)
    elif batch is None:
        # When the server is idle, do self-check and re-init some states
        self.check_memory()
        self.new_token_ratio = self.init_new_token_ratio

    self.last_batch = batch
```

---

### Slide 16 · 批处理：提升并行硬件利用率

![Slide 16：通过跨请求批处理提升 GPU 并行硬件利用率](/assets/slides/lec20-pagedattention/slide-16.jpg)

- **图示解析**：将两条独立的请求合并进同一个批次并行前向计算：
  - 请求 1：输入 `"Artificial Intelligence is"`，逐步自回归生成 `"the"` $\rightarrow$ `"future"` $\rightarrow$ `"of"` $\cdots$；
  - 请求 2（蓝色高亮）：输入 `"Alan Turing is"`，在同一批次中同步自回归生成 `"a"` $\rightarrow$ `"computer"` $\rightarrow$ `"scientist"` $\cdots$。
- **核心收益**：**更充分地利用并行硬件（Better utilize parallel hardware）**。尽管单条序列内部存在时间步串行依赖，跨请求批处理可以在每个解码步将矩阵-向量乘转化为矩阵-矩阵乘，显著提高 GPU 计算吞吐。

---

### Slide 17 · 服务挑战：等待最长生成序列

![Slide 17：静态请求级批处理导致短序列空等最长序列](/assets/slides/lec20-pagedattention/slide-17.jpg)

- **核心问题**：
  - 同一个请求批次中的不同请求，其提示词长度和生成长度往往各不相同；
  - 朴素的静态批处理实现（Naïve implementation）必须等待整个批次中最长的序列生成完毕，才能释放槽位并开始下一批请求。
- **图示解析**：展示了一个包含 4 条序列（$S_1, S_2, S_3, S_4$）、横跨 8 个时间步（$T_1$ 至 $T_8$）的网格，其中黄色为 `prefill`（预填充），蓝色为 `decode`（解码），红色为 `END`（生成结束）：
  - 左图（初始状态）：$S_1$ 和 $S_3$ 预填充占 3 步（$T_1 \sim T_3$），$S_2$ 占 2 步（$T_1 \sim T_2$），$S_4$ 占 4 步（$T_1 \sim T_4$）；
  - 右图（完整过程）：$S_3$ 在 $T_5$ 结束，$S_1$ 在 $T_6$ 结束，$S_4$ 在 $T_7$ 结束，而 $S_2$ 一直解码到 $T_8$ 才输出 `END`。在 $T_6 \sim T_8$ 期间，已提前结束的序列槽位完全闲置，造成严重的 GPU 算力空转。

---

### Slide 18 · 连续批处理（Continuous Batching）

![Slide 18：ORCA 提出的迭代级连续批处理机制](/assets/slides/lec20-pagedattention/slide-18.jpg)

- **迭代级调度（Iteration-level）**：在每一次迭代（即每一个词元生成步）结束后，只要批次中有任意一条请求完成，就立即从等待队列中调度一条新请求填补空位。
- **图示解析**：与 Slide 17 的静态批处理对比（同样以 $T_1 \sim T_8$ 为时间轴）：
  - 当 $S_3$ 在 $T_5$ 结束时，新请求 $S_5$ 在 $T_6$ 立即插槽进入并开始 `prefill`（$T_6, T_7$），随后在 $T_8$ 进入 `decode`；
  - 当 $S_1$ 在 $T_6$ 结束时，新请求 $S_6$ 在 $T_7$ 立即插槽进入并执行 `prefill`（$T_7, T_8$）；
  - 当 $S_4$ 在 $T_7$ 结束时，新请求 $S_7$ 在 $T_8$ 立即进入执行 `prefill`。
  - 所有空闲槽位被实时填满，极大消除了“长尾等待”气泡。
- **参考文献**：Yu et al., *ORCA: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022。

---

### Slide 19 · 选择性批处理（Selective Batching）

![Slide 19：ORCA 的选择性批处理计算数据流](/assets/slides/lec20-pagedattention/slide-19.jpg)

- **核心思想**：选择性地将所有**非注意力算子**（线性层 `Linear`、层归一化 `LayerNorm`、激活函数 `GeLU`、前馈网络 `FFN` 等）进行批处理（Selectively batch all non-attention operations）。
- **图示数据流解析**：
  - 同一迭代步包含 4 条异构请求：`Input 1`（1 个解码词元 $x_{14}$）、`Input 2`（1 个解码词元 $x_{22}$）、`Input 3`（2 个预填充词元 $x_{31}, x_{32}$）、`Input 4`（3 个预填充词元 $x_{41}, x_{42}, x_{43}$）。预填充词元被打包进同一步（`prefill is grouped into one step`），合并后的总词元数为 $1+1+2+3=7$。
  - **前置批处理阶段（Batched）**：将 7 个词元拼接为形状 `[7, H]` 的张量，统一执行 QKV 线性投影计算；
  - **拆分与独立注意力阶段（Split $\rightarrow$ Attention）**：按请求拆分为各自的 $(Q_i, K_i, V_i)$ 张量——形状分别为 `[D, 1, D/H]`、`[D, 1, D/H]`、`[D, 2, D/H]`、`[D, 3, D/H]`。解码请求 `Attn_1` 和 `Attn_2` 分别读取各自长度不同的历史 `KV Cache`（如 `[D, 3, D/H]` 与 `[D, 1, D/H]`），预填充请求执行 `Attn_3`、`Attn_4`。这一步由专门的注意力引擎执行（例如后文将介绍的 PagedAttention）；
  - **合并与后置批处理阶段（Merge $\rightarrow$ Batched）**：将各请求注意力输出重新合并，批量执行 `Linear`、`LayerNorm`、`FFN` 等逐词元算子，得到 `Batched Outputs`。
- **参考文献**：Yu et al., *ORCA: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022。

---

## 三、KV Cache 显存瓶颈与碎片问题

### Slide 20 · KV Cache 的引入与管理需求

![Slide 20：为什么 Transformer 推理必须引入 KV Cache](/assets/slides/lec20-pagedattention/slide-20.jpg)

- 标准神经网络推理只保存当前层的输出激活，不需要保留每一层所有的历史中间结果。
- 这种做法对于 LSTM/RNN 是可行的（它们将历史压缩进固定大小的隐状态），但对于 Transformer 推理则会变得越来越慢——因为生成每一个新词元时，都需要用到每一个 Transformer 层中所有历史词元的键（Keys）和值（Values）。
- 因此，工程上必须把每一层所有历史词元的键和值缓存在 GPU 显存中 $\rightarrow$ 即 **KV Cache**。

---

### Slide 21 · 注意力计算对历史 KV 的依赖

![Slide 21：第 i 层 Transformer 注意力计算需要读取所有历史词元的 KV 向量](/assets/slides/lec20-pagedattention/slide-21.jpg)

- **图示解析**：在 Transformer 第 $i$ 层（`Transformer layer i`）中，当前输入词元 `"sits"` 对应的向量为 $[-0.8, 0.1, \dots, 0.6]^T$，用于预测下一个词元 `"on"`。
- 为了计算注意力，`"sits"` 必须读取前面全部历史词元 `"The"`（$[-0.1, 0.3, \dots, 1.2]^T$）、`"red"`（$[0.3, -0.4, \dots, -0.7]^T$）和 `"fox"`（$[0.5, -0.9, \dots, 1.1]^T$）的键与值（Keys and values），如图所示由三条指向当前步的箭头标示。

---

### Slide 22 · 多层 Transformer 中的 KV Cache 复用机制

![Slide 22：多层 Transformer 解码步从 KV Cache 池中复用历史 K 和 V](/assets/slides/lec20-pagedattention/slide-22.jpg)

- **图示解析**：
  - 左侧展示 `Layer 1` 和 `Layer 2` 两层 Transformer 在处理新词元 `"sits"`（蓝色）时的计算过程：历史词元 `"The"`、`"red"`、`"fox"` 的键 $K$ 和值 $V$（橙色柱状条）已经存储在右侧圆柱体所示的 **KV Cache** 中，无需重新计算；
  - 当前步只需为新词元 `"sits"` 计算其查询向量 $q$（深蓝）以及新的 $K, V$（浅蓝），并用 $q$ 与所有历史 $K, V$（虚线箭头）做注意力计算，同时将新的 $K, V$ 追加存入 KV Cache。
- **注意力公式**：

$$\text{Att} = \text{Softmax}(q \cdot K^T) \cdot V$$

---

### Slide 23 · KV Cache 的巨大显存开销示例（LLaMA3 70B）

![Slide 23：LLaMA3 70B 的单请求 KV Cache 显存量化测算](/assets/slides/lec20-pagedattention/slide-23.jpg)

- **模型配置示例：LLaMA3 70B**（以未采用 GQA 压缩的 FP32 标准多头尺寸估算）：
  - Transformer 层数：80 层；
  - 隐藏层维度（dimension）：8192；
  - 每个词元的 KV Cache 占用约 2.5 MB（按 FP32 存储：$80 \text{ 层} \times 2\text{ (K/V)} \times 8192 \times 4\text{ Bytes} \approx 5.24\text{ MB}$，注：若按 FP16 则为 2.62 MB，幻灯片原文标注 `per token KV uses 2.5MB (stored in FP32)`）；
  - 当上下文长度为 8K（8192）时 $\Rightarrow$ **单个用户请求就需要消耗高达 20 GB 显存**。

---

### Slide 24 · 高效 KV Cache 管理的重要性：批大小上限

![Slide 24：13B 模型在 A100-40GB 上显存占用构成与批大小上限对比](/assets/slides/lec20-pagedattention/slide-24.jpg)

- **左侧显存分布图（13B LLM 运行在 A100-40GB 上）**：
  - **模型参数（Parameters）**：占 26 GB（65%），属于静态固定开销；
  - **KV Cache**：占 12 GB（30%），随并发请求数（Batch size）动态线性增长；
  - **其他开销（Others）**：如激活值、临时缓冲区等，占剩余约 2 GB（5%）。
- **右侧显存占用曲线图（Memory usage (GB) vs. Batch size (# requests)）**：
  - 纵轴从 26 GB（参数基准线 `Param. size`）起步，顶部黑线为 40 GB 显存上限；
  - 橙色陡峭直线代表低效的 KV Cache 管理方式，仅支持 **8 个并发请求**即触及 40 GB 显存天花板；
  - 蓝色平缓直线代表高效的 KV Cache 管理方式，在相同显存上限下可将批大小提升至 **40 个并发请求**（扩大 5 倍）。

---

### Slide 25 · 高效 KV Cache 管理的重要性：批大小与吞吐量提升

![Slide 25：更大批大小直接转化为 4 倍系统吞吐量提升](/assets/slides/lec20-pagedattention/slide-25.jpg)

- **实验背景**：13B LLM 运行在 A100-40GB 上（注：*2023 年常见配置）。
- **上下联动曲线分析**：
  - 上半部分承接 Slide 24 的显存占用与批大小关系（低效管理上限为 Batch size = 8，高效管理上限为 Batch size = 40）；
  - 下半部分新增 **吞吐量曲线（Throughput (reqs/s) vs. Batch size (# requests)）**，绿色曲线随批大小增大单调上升：
    - 当 Batch size = 8（橙色虚线映射）时，吞吐量仅为 **0.8 reqs/s**；
    - 当 Batch size = 40（蓝色虚线映射）时，吞吐量跃升至 **3.2 reqs/s**（提升整整 4 倍）。
- **核心洞察**：更高的 KV Cache 显存利用率 $\rightarrow$ 更大的并发批大小 $\rightarrow$ 显著更高的服务吞吐量。

---

### Slide 26 · 稀疏 MoE 模型对 KV Cache 提出的更高挑战

![Slide 26：高稀疏度 MoE 模型需要 32-48 倍更大批大小以打满 GPU 算力](/assets/slides/lec20-pagedattention/slide-26.jpg)

- 现代混合专家模型（MoE）具有极高的激活稀疏度：
  - **DeepSeek V3**：32 倍稀疏度（$\text{top-}k = 8$，总专家数 $E = 256$）；
  - **Kimi K2**：48 倍稀疏度（$\text{top-}k = 8$，总专家数 $E = 384$）。
- 这意味着在每个解码步中，每个专家平均仅处理当前批次中 $\frac{1}{32}$ 到 $\frac{1}{48}$ 的词元。
- 为了使 GPU 矩阵计算单元达到饱和，MoE 模型需要比稠密模型大 **32 倍至 48 倍的批大小**。
- 因此，MoE 时代对 KV Cache 显存容量和管理效率的需求变得比以往更加严峻。

---

### Slide 27 · 传统连续预分配 KV Cache 的内存碎片问题

![Slide 27：连续预分配导致内部碎片与外部碎片示意](/assets/slides/lec20-pagedattention/slide-27.jpg)

- **传统做法**：为每个请求按照其**最大可能长度**（maximum length）预分配一块**连续显存**（Pre-allocates contiguous memory）。
  - 这延续了早期深度学习框架中处理静态输入/输出张量形状的惯例。
- **引发两类严重的显存碎片（Memory fragmentation）**：
  - **内部碎片（Internal fragmentation）**：由于请求最终生成的输出长度事先未知，系统不得不按最大长度提前预留大量 `<resv>` 槽位，实际生成结束后未用完的部分全部浪费；
  - **外部碎片（External fragmentation）**：由于不同请求的最大长度各不相同（non-uniform），在连续显存空间中反复分配和释放后，请求之间会残留无法被新请求利用的零散空隙。
- **图示解析**：
  - 槽位 `0` 到 `3` 存放请求 A 的 3 个提示词 KV 槽位（`Artificial`、`Intelligence`、`is`）；
  - 槽位 `3` 到 `A's max length` 是为请求 A 输出预留的大量棕色 `<resv>` 槽位，即**内部碎片**；
  - 请求 A 与右侧绿色 `Request B`（`Alan`、`Turing` $\cdots$）之间夹杂的灰色空闲块，即**外部碎片**。

---

### Slide 28 · KV Cache 空间的严重浪费实测数据

![Slide 28：Orca 不同预分配策略下 KV Cache 实际利用率仅 20%-40%](/assets/slides/lec20-pagedattention/slide-28.jpg)

- **核心结论**：在传统系统中，**仅有 20%–40% 的 KV Cache 显存空间被真正用于存储有效的词元状态**。
- **堆叠柱状图实测数据（KV Cache space usage %）**：

| 分配策略 | 有效 KV Cache（绿） | 内部碎片（黄） | 外部碎片及其他（红） |
| :--- | :---: | :---: | :---: |
| **Orca (Max)**（按最大长度预留） | 20.4% | 70.6% | 8.9% |
| **Orca (Pow2)**（按 2 的幂次向上取整） | 26.8% | 31.5% | 41.6% |
| **Orca (Oracle)**（假设预知确切输出长度） | 38.2% | 25.2% | 36.6% |

- 图中最右侧预留了 `Ours` 空白列（将在 Slide 39 揭晓 PagedAttention 的结果）。即便在理想化的 `Orca (Oracle)` 假设下（上帝视角预知长度），连续分配依然造成超过 60% 的显存浪费。
- **参考文献**：Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022。

---

## 四、PagedAttention：虚拟化分页 KV Cache 管理

### Slide 29 · PagedAttention 核心思想：借鉴操作系统内存分页

![Slide 29：操作系统虚拟内存分页与 PagedAttention KV 块分页类比](/assets/slides/lec20-pagedattention/slide-29.jpg)

- **核心定义**：**面向 GPU 注意力 KV Cache 的应用层内存分页与虚拟化机制（Application-level memory paging and virtualization for attention KV Cache in GPU）**。
- **左右类比图示**：
  - **左侧：操作系统内存管理（Memory management in OS）**——物理内存（`Physical Memory`）被划分为固定大小的页（`Page 0` 至 `Page 4`）；`Process A` 占用不连续的 `Page 1` 与 `Page 4`，`Process B` 占用不连续的 `Page 0` 与 `Page 2`，`Page 3` 空闲；
  - **右侧：PagedAttention**——GPU 上的 `KV Cache` 被划分为固定大小的块（`KV Block 0` 至 `KV Block 4`）；`Request A` 占用不连续的 `KV Block 1` 与 `KV Block 4`，`Request B` 占用不连续的 `KV Block 0` 与 `KV Block 2`，`KV Block 3` 空闲。
- **参考文献**：Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023。

---

### Slide 30 · 将 KV Cache 空间分页划分为固定大小 KV 块

![Slide 30：从连续 KV Cache 切分为固定块大小的 KV Blocks](/assets/slides/lec20-pagedattention/slide-30.jpg)

- **KV 块定义**：**KV block** 是一块**固定大小**（fixed-size）的显存单元，按**从左到右**（from left to right）的顺序依次存放词元的 KV Cache。
- **图示解析**：
  - 上方为传统的一维连续 KV Cache（`Contiguous KV Cache`），其中存放了 `"The red fox sits"` 4 个词元；
  - 经分页切分后（下方右侧 `KV Blocks`），整个 KV Cache 池被组织为 `block 0` 至 `block 5`，每个块的容量为 **Block size = 4**（可存放 4 个词元）；`"The red fox sits"` 依次填入物理 `block 4` 的 4 个槽位中。
- **参考文献**：Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023。

---

### Slide 31 · 虚拟化 KV Cache：逻辑块、块表与物理块映射

![Slide 31：请求 A 的逻辑 KV 块通过块表映射到非连续物理 KV 块](/assets/slides/lec20-pagedattention/slide-31.jpg)

- **示例场景**：`Request A` 的输入提示词为 `"Alan Turing is a computer scientist"`（共 6 个词元，块大小 = 4）。
- **三层映射结构图示**：
  - **左侧：逻辑 KV 块（Logical KV blocks）**——在请求 A 看来，其 KV 空间是逻辑连续的：`block 0` 存放 `["Alan", "Turing", "is", "a"]`（已满），`block 1` 存放 `["computer", "scientist", _, _]`（已填 2 槽），`block 2` 和 `block 3` 为空；
  - **中间：块表（Block table）**——记录每个逻辑块对应的**物理块号**（Physical block number）与**已填充词元数**（# Filled）：

| 逻辑块编号 | 物理块编号（Physical block number） | 已填充数（# Filled） |
| :---: | :---: | :---: |
| `block 0` | `7` | `4` |
| `block 1` | `1` | `2` |
| `block 2` | `–` | `–` |
| `block 3` | `–` | `–` |

  - **右侧：物理 KV 块（Physical KV blocks，共 `block 0` 至 `block 7`）**——物理显存中无需连续存储：`block 7` 存放 `["Alan", "Turing", "is", "a"]`，`block 1` 存放 `["computer", "scientist", _, _]`，其余物理块可供其他请求自由分配。
- **参考文献**：Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023。

---

### Slide 32 · 基于虚拟化 KV Cache 的注意力计算机制

![Slide 32：PagedAttention 利用块表动态拉取非连续 KV 块执行注意力](/assets/slides/lec20-pagedattention/slide-32.jpg)

- **执行步骤**：
  1. 通过块表查找并读取非连续存储的物理 KV 块（Fetch non-contiguous KV blocks using the block table）；
  2. 在片上实时完成注意力计算（Apply attention operation on the fly）。
- **图示解析**：当解码步的当前查询词元（Query）为 `"for"` 时，注意力内核查询该请求的 `Block table`：
  - 表项 0 指向物理块 `5`（`# Filled = 4`），读取 `Block 0`：`["Alan", "Turing", "is", "a"]`；
  - 表项 1 指向物理块 `0`（`# Filled = 4`），读取 `Block 1`：`["computer", "scientist", "and", "mathematician"]`；
  - 表项 2 指向物理块 `2`（`# Filled = 2`），读取 `Block 2`：`["renowned", "for", _, _]`。
- **性能开销标注**：由于引入了内存间接寻址（memory indirection），单个 GPU 注意力内核的延迟会有 **5%–10% 的轻微下降（slowdown）**，但这相对于批大小扩大带来的数倍系统吞吐收益几乎可以忽略。

---

### Slide 33 · PagedAttention 伪代码对比与算子融合

![Slide 33：标准注意力与分页注意力的 PyTorch 伪代码对比](/assets/slides/lec20-pagedattention/slide-33.jpg)

- **左右代码对比**：展示标准连续注意力 `normal_attn` 与分页注意力 `paged_attn` 的张量布局及索引差异（紫框标出了 KV 缓存形状从 `[batch, max_kv_len, head_size]` 变为 `[total_num_blocks, block_size, head_size]`，以及新增的 `block_table` 参数与间接索引 `key = key_cache[block_table]`）：

```python
# 标准连续 KV Cache 注意力
def normal_attn(
    query: torch.Tensor,        # [batch, 1, head_size]
    key_cache: torch.Tensor,    # [batch, max_kv_len, head_size]
    value_cache: torch.Tensor,  # [batch, max_kv_len, head_size]
    kv_len: int,
) -> torch.Tensor:              # [batch, 1, head_size]
    key = key_cache[:, :kv_len]
    value = value_cache[:, :kv_len]
    scores = torch.einsum("bqd,bkd->bqk", query, key)
    scores = scores.softmax(dim=-1)
    return scores @ value
```

```python
# 分页 KV Cache 注意力（概念伪代码）
def paged_attn(
    query: torch.Tensor,        # [batch, 1, head_size]
    key_cache: torch.Tensor,    # [total_num_blocks, block_size, head_size]
    value_cache: torch.Tensor,  # [total_num_blocks, block_size, head_size]
    kv_len: int,
    block_table: torch.Tensor,  # [batch, num_blocks]
) -> torch.Tensor:              # [batch, 1, head_size]
    batch, _, head_size = query.shape
    key = key_cache[block_table]    # [batch, num_blocks, block_size, head_size]
    key = key.view(batch, -1, head_size)
    key = key[:, :kv_len]
    value = value_cache[block_table]  # [batch, num_blocks, block_size, head_size]
    value = value.view(batch, -1, head_size)
    value = value[:, :kv_len]

    scores = torch.einsum("bqd,bkd->bqk", query, key)
    scores = scores.softmax(dim=-1)
    return scores @ value
```

- **工程实现要点**：
  - 在实际系统中，PagedAttention 被实现为**定制 GPU 内核（custom GPU kernel）**，从而**避免在显存中物化收集拼接后的 K 和 V 张量（avoid materializing gathered keys and values）**；
  - 可以与 **FlashAttention** 无缝结合使用。

---
### Slide 34 · PagedAttention 内存管理演示（步骤 1）：生成新词元 "and"

![Slide 34：请求 A 生成新词元 "and" 前的逻辑块、块表与物理块状态](/assets/slides/lec20-pagedattention/slide-34.jpg)

- **当前状态**：`Request A` 的提示词为 `"Alan Turing is a computer scientist"`，模型刚刚解码生成了新的补全词元（Completion）`"and"`（图中下划线标示）。
- **KV 映射状态**：
  - 逻辑 `block 0`（`["Alan", "Turing", "is", "a"]`）映射到物理 `block 7`（`# Filled = 4`）；
  - 逻辑 `block 1`（`["computer", "scientist", _, _]`）映射到物理 `block 1`（`# Filled = 2`），尚有 2 个空闲槽位，无需分配新物理块；
  - 新词元 `"and"` 尚未写入逻辑块与物理块。

---

### Slide 35 · PagedAttention 内存管理演示（步骤 2）：写入逻辑块

![Slide 35：新词元 "and" 写入逻辑块 1 的第三个槽位](/assets/slides/lec20-pagedattention/slide-35.jpg)

- **动画步进**：请求 A 将新生成的词元 `"and"` 追加写入**逻辑 KV 块** `block 1` 的第 3 个槽位（深金色高亮：`["computer", "scientist", "and", _]`）。
- 此时块表（`block 1 -> physical block 1, # Filled = 2`）与右侧物理块 `block 1` 尚未更新，准备根据块表映射完成物理写入。

---

### Slide 36 · PagedAttention 内存管理演示（步骤 3）：写入物理块并更新计数

![Slide 36："and" 写入物理块 1 且块表已填充数更新为 3](/assets/slides/lec20-pagedattention/slide-36.jpg)

- **动画步进**：系统根据块表查得逻辑 `block 1` 对应物理 `block 1`，将 `"and"` 的 KV 状态写入物理 `block 1` 的第 3 个槽位（深金色高亮）。
- 同步更新块表第 2 行的 `# Filled` 字段，从 `2` 递增为 `3`（粉色高亮）。整个过程无需预留或搬移任何连续内存。

---

### Slide 37 · PagedAttention 内存管理演示（步骤 4）：填满逻辑块与物理块 1

![Slide 37：生成 "mathematician" 后物理块 1 全部填满](/assets/slides/lec20-pagedattention/slide-37.jpg)

- **动画步进**：请求 A 继续生成下一个词元 `"mathematician"`（补全变为 `"and mathematician"`）。
- `"mathematician"` 写入逻辑 `block 1` 与物理 `block 1` 的第 4 个（最后一个）槽位（深金色高亮）。
- 块表中逻辑 `block 1` 对应的 `# Filled` 更新为 `4`（粉色高亮），标志着当前物理块 `block 1` 已完全填满。

---

### Slide 38 · PagedAttention 内存管理演示（步骤 5）：按需分配新物理块

![Slide 38：生成 "renowned" 时按需分配物理块 5 并写入块表](/assets/slides/lec20-pagedattention/slide-38.jpg)

- **动画步进**：请求 A 继续生成词元 `"renowned"`（补全变为 `"and mathematician renowned"`）。
- 由于前一个块已满，系统启用**按需分配（Allocated on demand）**：
  - 从空闲物理块池中分配物理 `block 5`（蓝色虚线框标示）；
  - 在块表中新增第 3 条映射记录：逻辑 `block 2` $\rightarrow$ `Physical block number = 5`，`# Filled = 1`（粉色高亮）；
  - 将 `"renowned"` 写入逻辑 `block 2` 与物理 `block 5` 的第 1 个槽位（深金色高亮）。

---

### Slide 39 · PagedAttention 的显存利用率优势（96.3%）

![Slide 39：PagedAttention 将 KV Cache 有效利用率提升至 96.3%](/assets/slides/lec20-pagedattention/slide-39.jpg)

- **显存高效性的两大保证**：
  - **极小的内部碎片（Minimal internal fragmentation）**：
    - 仅发生在每条序列的最后一个块（Only happens at the last block of a sequence）；
    - 每条序列浪费的词元槽位数严格小于一个块大小（`# wasted tokens/seq < block size`）：例如一条序列约 1000 个词元，而块大小仅约 10 个词元（vLLM 默认 16），内部碎片率不到 1%；
  - **零外部碎片（No external fragmentation）**：所有物理块大小完全一致，任意空闲块均可分配给任意请求。
- **右上示意图**：请求 A 的 3 个逻辑块中，前两块 100% 填满，仅最后一块在 `"renowned"` 后剩余 3 个空槽构成唯一的 `Internal fragmentation`。
- **下方柱状图实测对比（承接 Slide 28）**：

| 系统 / 策略 | 有效 KV Cache（绿） | 内部碎片（黄） | 外部碎片及其他（红） |
| :--- | :---: | :---: | :---: |
| **Orca (Max)** | 20.4% | 70.6% | 8.9% |
| **Orca (Pow2)** | 26.8% | 31.5% | 41.6% |
| **Orca (Oracle)** | 38.2% | 25.2% | 36.6% |
| **Ours（PagedAttention）** | **96.3%** | 极微（<4%） | 0% |

- **总体收益**：相比传统连续分配方案，PagedAttention 实现 **2.5–5 倍的显存有效利用率提升（2.5–5x improvement）**。

---

## 五、KV 块共享、显存耗尽抢占与吞吐量评估

### Slide 40 · 分页机制天然支持显存共享：并行采样示例

![Slide 40：并行采样中多条输出共享同一提示词前缀](/assets/slides/lec20-pagedattention/slide-40.jpg)

- **示例场景：并行采样（Parallel sampling）**——用户输入一条提示词（Prompt）：
  > *"The future of cloud computing is likely to be characterized by several key trends"*
- LLM 针对同一条提示词并行采样生成多条不同回答（Multiple outputs）：
  - 输出 1：*"that will shape the industry and its impact on businesses and individuals…"*
  - 输出 2：*"each playing a pivotal role in reshaping how businesses leverage technology…"*
  - 输出 3：*"which will not only transform the way organizations operate but also empowering them…"*
- **核心机会**：所有输出序列的提示词前缀完全一致，可在多条序列之间**共享 KV Cache（Shared btw. sequences）**。
- **参考文献**：Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023。

---

### Slide 41 · 共享 KV 块：初始提示词物理块共享

![Slide 41：样本 A 与样本 B 通过逻辑块表指向同一组物理 KV 块](/assets/slides/lec20-pagedattention/slide-41.jpg)

- **图示解析**：并行采样中的 `Sample A`（左）和 `Sample B`（右）各自拥有独立的逻辑 KV 块视图（均包含提示词的 4 个逻辑块：`["The", "future", "of", "cloud"]`、`["comput-", "ing", "is", "likely", "to"]`、`["be", "charac-", "terized", "by", "several"]`、`["key", "trends", _, _]`）。
- 在中间的**物理 KV 块**（Physical KV blocks）池中，这 4 个提示词块**只存储一份物理副本**：`Sample A` 与 `Sample B` 的块表箭头共同指向这 4 个相同的物理块（此时每个共享物理块的引用计数 `ref_count = 2`），实现了零冗余的提示词显存共享。

---

### Slide 42 · 共享 KV 块与写时复制（Copy-on-Write）

![Slide 42：样本 A 与 B 在最后一个共享块分叉时触发写时复制机制](/assets/slides/lec20-pagedattention/slide-42.jpg)

- **写时复制（Copy-on-Write, CoW）触发过程**：
  - `Sample A` 生成新词元 `"that"`，`Sample B` 生成新词元 `"each"`，二者都需要向各自的第 4 个逻辑块（`["key", "trends", _, _]`）的第 3 个槽位写入新 KV；
  - 由于该物理块当前被两条序列共享（`ref_count > 1`），系统触发 **Copy-on-Write**（蓝色弧形箭头）：新分配一块物理块，将原物理块中的 `["key", "trends"]` 复制过去，再分别写入 `"that"`（供 `Sample A` 独占，黄色）与 `"each"`（供 `Sample B` 独占，绿色）；
  - 与此同时，前面 3 个已填满的提示词物理块依然保持只读共享。
- **底部核心结论**：**除最后一个部分填充的块之外，所有提示词块在各请求之间完全共享（All prompt blocks (except the last) are shared across requests）**。

---

### Slide 43 · 更复杂的共享模式：束搜索（Beam Search）

![Slide 43：束搜索中跨多条 Beam 动态分叉与共享 KV 块](/assets/slides/lec20-pagedattention/slide-43.jpg)

- **图示解析**：展示束宽为 3 的束搜索（`Beam 0`、`Beam 1`、`Beam 2`）的动态共享树结构：
  - 提示词 `["Alan", "Turing", "is", "a"]`（左侧蓝色虚线框）由**全部三条 Beam 共享（Shared btw. three beams）**；
  - 上方分支生成 `["famous", "computer", "scientist", "who"]`（上方蓝色虚线框），由 **`Beam 0` 与 `Beam 1` 两条 Beam 共享（Shared btw. two beams）**，随后在末尾分叉：`Beam 0` 生成 `"created"`，`Beam 1` 生成 `"led"`；
  - 下方分支 `Beam 2` 独立演化为 `["British", "mathematician", "and", "computer", "scientist"]`。
- **系统类比与实现机制**：
  - 束搜索的候选分支演化类似于操作系统的**进程树（process tree，即 `fork` 与 `kill`）**；
  - 借助 PagedAttention 的分页映射、引用计数与写时复制（Copy-on-Write）机制，可以极其高效地支持动态分支共享与剪枝回收，彻底省去传统系统中频繁的整条 KV Cache 拷贝开销。

---

### Slide 44 · PagedAttention 赋能 LLM 服务的两大收益

![Slide 44：PagedAttention 的两大核心收益总结](/assets/slides/lec20-pagedattention/slide-44.jpg)

PagedAttention 通过两个互补的维度显著提升 LLM 服务的显存与计算效率：

1. **通过分页大幅消除显存碎片（Reduce memory fragmentation with paging）**；
2. **通过块共享进一步削减显存占用（Further reduce memory usage with sharing）**。

---

### Slide 45 · 基于共享机制的显存节省实测

![Slide 45：并行采样与束搜索场景下 KV 块共享带来的显存节省比例](/assets/slides/lec20-pagedattention/slide-45.jpg)

- **指标定义**：

$$\text{Memory Saving (\%)} = \frac{\text{\#blocks saved by sharing}}{\text{\#total blocks without sharing}} \times 100\%$$

- **实验配置**：OPT-13B 模型，单卡 A100-40GB，ShareGPT 数据集。
- **左右柱状图实测数据**：

| 采样 / 束宽设置 | 并行解码采样（#Parallel Decoding Samples）显存节省 | 束搜索（Beam Search Width）显存节省 |
| :---: | :---: | :---: |
| **2** | 16.2% | 44.3% |
| **4** | 25.7% | 61.0% |
| **6** | 30.5% | **66.3%** |

- 随着并行采样数或束宽增加，共享比例单调上升；在束宽为 6 时，块共享机制可直接节省高达 **66.3%** 的 KV Cache 显存。
- **参考文献**：Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023。

---

### Slide 46 · KV 块显存耗尽场景（步骤 1）：物理块池已满

![Slide 46：请求 A 与请求 B 共同占满全部物理 KV 块](/assets/slides/lec20-pagedattention/slide-46.jpg)

- **场景设定**：系统中同时运行 `Request A`（浅黄）与 `Request B`（浅绿），整个物理 KV 块池共有 5 个物理块，现已全部被分配（右侧括号标注 `Full`）：
  - 物理块 0（绿，B）：`["The", "future", "of", "cloud"]`；
  - 物理块 1（黄，A）：`["computer", "scientist", "and", "mathematician"]`；
  - 物理块 2（绿，B）：`["computing", "is", "likely", "to"]`；
  - 物理块 3（黄，A）：`["renowned", _, _, _]`（仍有空槽）；
  - 物理块 4（黄，A）：`["Alan", "Turing", "is", "a"]`。

---

### Slide 47 · KV 块显存耗尽场景（步骤 2）：无法为请求 B 分配新块

![Slide 47：请求 B 生成新词元时触发物理块显存耗尽](/assets/slides/lec20-pagedattention/slide-47.jpg)

- **冲突发生**：在下一个解码步中：
  - `Request A` 生成新词元 `"for"`，可直接写入其已分配的物理块 3 的第 2 个空槽（深黄高亮）；
  - `Request B` 的最后一个物理块（物理块 2）已经填满 4 个槽位，因此生成下一个词元 `"be"` 时必须申请一块新的物理块，但物理块池已无空闲块（图中红色大叉标示：**无法为请求 B 分配新的物理块，Cannot allocate a new physical block for Request B**）。
- 由于动态按需分配不再预先锁死最大长度，系统必须具备**抢占与恢复**（Preemption & Recovery）机制来安全化解显存耗尽问题。

---

### Slide 48 · 请求抢占与恢复策略：换出与重计算

![Slide 48：两种请求抢占与恢复方案：CPU 换出与丢弃重计算](/assets/slides/lec20-pagedattention/slide-48.jpg)

- **核心目标（Goal）**：释放部分正在运行请求的 KV Cache 显存，让其他请求能够优先完成并释放显存（Free some requests' KV cache to let others run first）。
- **两种抢占与恢复方案**：
  - **方案 1：换出（Option 1: Swapping）**——将被抢占请求的 KV 块从 GPU 拷贝到 CPU 内存（`Swap to CPU`），待后续 GPU 显存空闲时再换回 GPU（`Swap back to GPU`）；
  - **方案 2：重计算（Option 2: Recomputation）**——直接删除释放被抢占请求的 KV Cache（`Delete`），仅保留其已生成的词元序列；待后续重新调度时，将提示词与已生成词元拼接作为新输入，通过一次预填充重新计算其 KV Cache（`Recompute`）。
- **参考文献**：Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023。

---

### Slide 49 · 抢占恢复机制分析与延迟实测

![Slide 49：不同块大小下 Swapping 与 Recomputation 恢复 256 个词元的延迟对比](/assets/slides/lec20-pagedattention/slide-49.jpg)

- **关键设计观察**：
  - **全请求粒度（Whole request）**：必须对**整条请求**执行换出或重计算（Swap/recompute the whole request），因为解码的每一步注意力计算都需要用到该请求全部的历史词元（与操作系统按页缺页调入不同，逐块换出会导致请求无法前进）；
  - **换出特性（Swapping）**：块大小越小 $\rightarrow$ PCIe 小粒度数据传输次数越多、调用开销越大，导致总延迟急剧攀升；
  - **重计算特性（Recomputation）**：速度出人意料地快，因为重计算本质上是一次并行 prefill，所有历史词元的 KV Cache 可以在 GPU 上一次性并行算出。
- **右图实测曲线（Figure: Swap/Recomputation latency of 256 tokens）**：
  - 横轴为块大小（Block size：`1, 2, 4, 8, 16, 32, 64, 128, 256`），纵轴为耗时（Time in ms，`0` 至 `140 ms`）；
  - **Recompute（蓝线）**：几乎不随块大小变化，恒定在 **38–40 ms**；
  - **Swap in + out 总耗时（红线）**：块大小为 `1` 时高达 **~138 ms**，块大小为 `2` 时约 **90 ms**，块大小为 `4` 时约 **61 ms**，块大小为 `8` 时约 **47 ms**，在块大小为 **`16`** 时与蓝线交汇（约 **40 ms**），块大小为 `32–256` 时略低于重计算（约 **33–37 ms**，其中 Swap in 橙线与 Swap out 绿线各约 17–19 ms）。
- **vLLM 采用的默认策略（底部蓝色横幅）**：**采用结合先来先服务（FCFS）策略的重计算机制（Use recomputation with FCFS policy）**——显存不足时优先抢占最晚到达的请求，保证最早到达的请求优先完成，避免饥饿。

---

### Slide 50 · PagedAttention 与操作系统虚拟内存的异同对比

![Slide 50：PagedAttention 与操作系统虚拟内存的相似点与差异点](/assets/slides/lec20-pagedattention/slide-50.jpg)

| 对比维度 | 操作系统虚拟内存（OS Virtual Memory） | PagedAttention |
| :--- | :--- | :--- |
| **相似点（Analogies）** | 物理页（OS pages）减少内存碎片；跨进程共享页减少内存浪费 | KV 块（KV blocks）减少显存碎片；跨采样样本共享 KV 块减少显存浪费 |
| **页表层级（Differences）** | 多级页表（以应对庞大的虚拟地址空间） | **单级块表（Single-level block table）**：块表体积极小，相对实际 KV 数据微不足道 |
| **抢占与恢复（Differences）** | 页级换出/缺页中断（Page-level swapping） | **请求级抢占**（Request-level preemption）与**基于重计算的恢复**（Recomputation-based recovery） |

---

### Slide 51 · PagedAttention 吞吐量评估：贪心解码

![Slide 51：贪心解码下 vLLM 与 FasterTransformer、Orca 的吞吐量及平均批大小对比](/assets/slides/lec20-pagedattention/slide-51.jpg)

- **实验配置**：OPT-13B 模型，单卡 A100-40GB，ShareGPT 真实请求轨迹（trace），贪心解码（greedy decoding）。
- **左图（系统吞吐量，Throughput in req/s）与右图（平均批处理请求数，Average number of batched requests）实测对比**：

| 系统 | 吞吐量（req/s） | 平均并发批大小（# Batched requests） |
| :--- | :---: | :---: |
| **FT（FasterTransformer）** | 0.2 | — |
| **Orca (Max)** | 0.5 | 7.00 |
| **Orca (Pow2)** | 0.8 | 9.81 |
| **Orca (Oracle)** | 1.1 | 13.62 |
| **vLLM（PagedAttention）** | **1.9** | **30.42** |

- **核心结论**：vLLM 相比 `Orca (Pow2)` 实现了 **2.4 倍吞吐量加速（2.4x speedup）**，相比 `Orca (Oracle)` 依然大幅领先，其根本原因在于几乎无碎片的显存管理使平均并发批大小从 9.81 暴增至 **30.42**。
- **参考文献**：Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023。

---

### Slide 52 · PagedAttention 吞吐量评估：束搜索

![Slide 52：不同束宽下 vLLM 相比 Orca 吞吐量加速比从 1.8x 提升至 3.5x](/assets/slides/lec20-pagedattention/slide-52.jpg)

- **实验配置**：OPT-13B 模型，单卡 A100-40GB，Alpaca 请求轨迹（trace）；加速比基准为 `vLLM v.s. Orca (Pow2)`。
- **四组子图吞吐量（Throughput in req/s）对比**：

| 束搜索配置 | Orca (Max) | Orca (Pow2) | Orca (Oracle) | **vLLM** | 相对 Orca (Pow2) 加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **No beam search（无束搜索）** | 4.0 | 16.0 | 21.0 | **28.0** | **1.8x speedup** |
| **Beam width = 2** | 1.2 | 7.0 | 9.0 | **17.0** | **2.4x speedup** |
| **Beam width = 4** | 0.2 | 3.0 | 5.0 | **9.5** | **3.2x speedup** |
| **Beam width = 6** | 0.2 | 2.0 | 3.0 | **7.0** | **3.5x speedup** |

- **核心趋势**：束宽越大，KV 块共享机制节省的显存越多，vLLM 相对传统系统的吞吐量优势越发显著（从 1.8x 持续扩大至 **3.5x**）。
- **参考文献**：Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023。

---

## 六、vLLM 源码走读：PagedAttention 的工程实现

### Slide 53 · vLLM v0.1.7 代码导览与核心文件映射

![Slide 53：vLLM v0.1.7（SOSP'23 论文对应版本）核心源码导览表](/assets/slides/lec20-pagedattention/slide-53.jpg)

- **代码版本**：vLLM `v0.1.7`（2023 年 9 月，固定提交哈希 `90eb3f4`），即 SOSP'23 PagedAttention 论文背后的原始实现。vLLM 采用 Apache-2.0 协议开源，后续代码节选使用 `...` 省略非核心细节。
- **概念与源码文件映射表**：

| 核心概念（Concept） | 源码文件（Source file @ v0.1.7） | 对应代码页（Code slides） |
| :--- | :--- | :--- |
| KV 块、块表、引用计数 | `vllm/block.py`、`vllm/core/block_manager.py` | Logical vs. physical blocks · `BlockAllocator` · `BlockSpaceManager` · `append_slot` & copy-on-write · `fork` / `free` |
| 调度与抢占 | `vllm/core/scheduler.py` | Scheduler admission & preemption |
| 基于块表的注意力计算 | `tests/kernels/test_attention.py`、`csrc/attention/attention_kernels.cu` | PyTorch reference · CUDA kernel block lookup |

---

### Slide 54 · 源码解析：逻辑 KV 块与物理 KV 块定义

![Slide 54：vllm/block.py 中 LogicalTokenBlock 与 PhysicalTokenBlock 实现](/assets/slides/lec20-pagedattention/slide-54.jpg)

- **源码位置**：`vllm/block.py @ v0.1.7 · lines 9–63`
- **对应概念**：逻辑 KV 块与物理 KV 块（logical vs. physical KV blocks）。

```python
class LogicalTokenBlock:
    ...
        self.token_ids = [_BLANK_TOKEN_ID] * block_size
        self.num_tokens = 0
    ...
    def is_full(self) -> bool:
        return self.num_tokens == self.block_size
    ...

class PhysicalTokenBlock:
    """Represents the state of a block in the KV cache."""
    ...
        self.device = device
        self.block_number = block_number
        self.block_size = block_size

        self.ref_count = 0
```

- **代码解读**：
  - `LogicalTokenBlock` 是序列视角的逻辑抽象：保存长度为 `block_size` 的 `token_ids` 槽位与计数器 `num_tokens`，**不存放任何实际的 KV 张量数据**；
  - `PhysicalTokenBlock` 同样仅仅是轻量级**元数据对象**：记录所在设备 `device`（GPU 或 CPU）、物理块号 `block_number`（作为大块预分配 KV Cache 张量的下标索引）以及引用计数 `ref_count`；
  - `ref_count` 记录当前有多少张块表指向该物理块 $\rightarrow$ 直接驱动**块共享（sharing）、释放（freeing）与写时复制（copy-on-write）**；
  - 默认 `block_size` 为 **16 个词元**。

---

### Slide 55 · 源码解析：BlockAllocator 空闲列表分配器

![Slide 55：vllm/core/block_manager.py 中基于空闲列表的 BlockAllocator 实现](/assets/slides/lec20-pagedattention/slide-55.jpg)

- **源码位置**：`vllm/core/block_manager.py @ v0.1.7 · lines 9–47`
- **对应概念**：物理 KV 块管理与引用计数（physical KV blocks, ref counts）。

```python
class BlockAllocator:
    ...
    def allocate(self) -> PhysicalTokenBlock:
        if not self.free_blocks:
            raise ValueError("Out of memory! No free blocks are available.")
        block = self.free_blocks.pop()
        block.ref_count = 1
        return block

    def free(self, block: PhysicalTokenBlock) -> None:
        if block.ref_count == 0:
            raise ValueError(f"Double free! {block} is already freed.")
        block.ref_count -= 1
        if block.ref_count == 0:
            self.free_blocks.append(block)
```

- **代码解读**：
  - 所有物理块在引擎初始化时一次性创建完毕；`free_blocks` 只是一个普通的 Python 列表（栈式 $O(1)$ 弹入弹出）；
  - `allocate()` 从空闲列表弹出一个块并将 `ref_count` 置为 `1`；若列表为空则抛出显存耗尽异常；
  - `free()` 仅将 `ref_count` 减 `1`；只有当引用计数归零（`ref_count == 0`）时，才真正把物理块归还给 `free_blocks`（并检测重复释放 Double free）；
  - 调度器会在分配前先调用 `can_allocate()` 检查余量，因此这里的异常仅作为最后的安全防线（safety net）。

---

### Slide 56 · 源码解析：BlockSpaceManager 块表管理与准入控制

![Slide 56：BlockSpaceManager 的水位线检查 can_allocate 与块表初始化 allocate](/assets/slides/lec20-pagedattention/slide-56.jpg)

- **源码位置**：`vllm/core/block_manager.py @ v0.1.7 · lines 57–106`
- **对应概念**：块表与请求准入（block table, admission）。

```python
class BlockSpaceManager:
    ...
    def can_allocate(self, seq_group: SequenceGroup) -> bool:
        ...
        num_required_blocks = len(seq.logical_token_blocks)
        num_free_gpu_blocks = self.gpu_allocator.get_num_free_blocks()
        return (num_free_gpu_blocks - num_required_blocks >=
                self.watermark_blocks)

    def allocate(self, seq_group: SequenceGroup) -> None:
        ...
        block_table: BlockTable = []
        for _ in range(len(seq.logical_token_blocks)):
            block = self.gpu_allocator.allocate()
            block.ref_count = seq_group.num_seqs()
            block_table.append(block)
        for seq in seq_group.get_seqs():
            self.block_tables[seq.seq_id] = block_table.copy()
```

- **代码解读**：
  - `block_tables` 字典将每个序列 ID 映射到其对应的块表（每个逻辑块对应一个物理块）；
  - `can_allocate()` 执行水位线准入控制：仅当分配该提示词所需全部块后，GPU 上至少还剩余 **$\ge 1\%$ 的空闲块**（watermark）时才允许准入，以减少解码期间频繁触发抢占；
  - `allocate()` 为提示词的每个逻辑块申请一个物理块并追加至块表；
  - 若请求组包含多条序列（例如并行采样），每个物理块的初始 `ref_count` 直接设为 `seq_group.num_seqs()`，且每条序列获得该块表列表的一份独立浅拷贝（`block_table.copy()`），便于后续各自独立演进。

---

### Slide 57 · 源码解析：append_slot 与写时复制触发逻辑

![Slide 57：append_slot 在每个解码步按需分配新块或触发 Copy-on-Write](/assets/slides/lec20-pagedattention/slide-57.jpg)

- **源码位置**：`vllm/core/block_manager.py @ v0.1.7 · lines 115–139`
- **对应概念**：写时复制（copy-on-write）。

```python
def append_slot(self, seq: Sequence) -> Optional[Tuple[int, int]]:
    ...
    block_table = self.block_tables[seq.seq_id]
    if len(block_table) < len(logical_blocks):
        block = self.gpu_allocator.allocate()
        block_table.append(block)
        return None
    last_block = block_table[-1]
    assert last_block.device == Device.GPU
    if last_block.ref_count == 1:
        return None
    else:
        new_block = self.gpu_allocator.allocate()
        block_table[-1] = new_block
        self.gpu_allocator.free(last_block)
        return last_block.block_number, new_block.block_number
```

- **代码解读**：
  - 在每一个解码步被调用，为序列最新生成的词元预留 KV 槽位；
  - **分支 1（需要新块）**：若逻辑块数量已超过当前块表长度（说明上一个逻辑块已满），则直接分配一个全新物理块追加进块表，返回 `None`（无需拷贝）；
  - **分支 2（独占写入）**：若末尾物理块的 `ref_count == 1`，说明没有其他序列共享它，直接原地写入，返回 `None`；
  - **分支 3（写时复制）**：若末尾物理块被多条序列共享（`ref_count > 1`），则为当前序列分配 `new_block` 替换块表末项，调用 `free(last_block)` 将原块引用计数减 1，并返回 `(src, dst)` 物理块号对；
  - 返回的 `(src, dst)` 映射对会交给 GPU Worker，在模型前向计算开始前通过显存块拷贝内核完成底层数据复制。

---

### Slide 58 · 源码解析：fork() 共享与 free() 引用计数释放

![Slide 58：通过 fork() 零拷贝共享块表与 free() 引用计数释放](/assets/slides/lec20-pagedattention/slide-58.jpg)

- **源码位置**：`vllm/core/block_manager.py @ v0.1.7 · lines 141–239`
- **对应概念**：面向并行采样与束搜索的块共享（sharing for parallel sampling and beam search）。

```python
def fork(self, parent_seq: Sequence, child_seq: Sequence) -> None:
    src_block_table = self.block_tables[parent_seq.seq_id]
    self.block_tables[child_seq.seq_id] = src_block_table.copy()
    for block in src_block_table:
        block.ref_count += 1
...
def _free_block_table(self, block_table: BlockTable) -> None:
    for block in block_table:
        if block.device == Device.GPU:
            self.gpu_allocator.free(block)
        else:
            self.cpu_allocator.free(block)

def free(self, seq: Sequence) -> None:
    ...
    block_table = self.block_tables[seq.seq_id]
    self._free_block_table(block_table)
    del self.block_tables[seq.seq_id]
```

- **代码解读**：
  - `fork()` 仅浅拷贝父序列的块表并递增其中每个物理块的 `ref_count`，**不消耗任何新的物理显存**；
  - 在采样之后调用：并行采样在提示词处理后 fork 一次；束搜索则在每一个解码步动态 fork 新候选分支；
  - 共享同一个未填满末尾块的多条序列在写入时会依次触发写时复制，直到最后剩下 `ref_count == 1` 的那条序列可以直接原地写入；
  - `free()` 逐块递减对应设备（GPU 或 CPU）上的引用计数，确保共享块一直存活到最后一个持有者释放它为止。

---

### Slide 59 · 源码解析：调度器准入与抢占逻辑

![Slide 59：vllm/core/scheduler.py 中的 FCFS 准入、抢占与 RECOMPUTE/SWAP 抉择](/assets/slides/lec20-pagedattention/slide-59.jpg)

- **源码位置**：`vllm/core/scheduler.py @ v0.1.7 · lines 127–340`
- **对应概念**：FCFS 调度与抢占策略（recompute vs. swap）。

```python
    if not self.swapped:
        ...
        while self.waiting:
            ...
            if not self.block_manager.can_allocate(seq_group):
                break
        ...
    while self.running:
        seq_group = self.running.pop(0)
        while not self.block_manager.can_append_slot(seq_group):
            if self.running:
                victim_seq_group = self.running.pop(-1)
                self._preempt(victim_seq_group, blocks_to_swap_out)
...
def _preempt(
    ...
    if seq_group.get_max_num_running_seqs() == 1:
        preemption_mode = PreemptionMode.RECOMPUTE
    else:
        preemption_mode = PreemptionMode.SWAP
```

- **代码解读**：
  - **新请求准入**：仅当 `self.swapped` 为空（没有被换出的旧请求在等待恢复）时，才按先来先服务（FCFS）顺序从 `waiting` 队列准入新提示词，直到 `can_allocate()` 返回 False 或触及 token/序列上限；
  - **显存不足时的抢占循环**：`running` 队列按到达时间从老到新排序；当队首较老的请求无法追加新槽位（`can_append_slot` 为 False）时，通过 `self.running.pop(-1)` 不断弹出**最新到达的请求**作为牺牲者（victim）实施抢占，直至当前请求有足够空间继续；
  - **重计算与换出的自动选择**：若被抢占请求组只有 1 条运行序列，选择 `RECOMPUTE`（直接释放显存并重新入队）；若包含多条并发序列（如束搜索），重计算多条分叉路径代价较高，则选择 `SWAP` 换出至 CPU 内存；
  - 注：在 `v0.1.7` 版本中，每次调度步要么全部是 prefill（全预填充），要么全部是 decode（全解码），尚未引入后续版本的 Chunked Prefill 混合批处理。

---

### Slide 60 · 源码解析：PyTorch 参考版分页注意力实现

![Slide 60：tests/kernels/test_attention.py 中的纯 PyTorch 分页注意力参考实现](/assets/slides/lec20-pagedattention/slide-60.jpg)

- **源码位置**：`tests/kernels/test_attention.py @ v0.1.7 · lines 39–74`
- **对应概念**：基于块表的注意力计算（attention over a block table）。

```python
def ref_single_query_cached_kv_attention(
    ...
    for i in range(num_seqs):
        q = query[i].unsqueeze(0)
        block_table = block_tables[i]
        context_len = int(context_lens[i])
        ...
        for j in range(context_len):
            block_number = int(block_table[j // block_size])
            block_offset = j % block_size

            k = key_cache[block_number, :, :, block_offset, :]
            k = k.reshape(num_kv_heads, head_size)
            keys.append(k)

            v = value_cache[block_number, :, :, block_offset]
            values.append(v)
```

- **代码解读**：
  - 这是用于验证 CUDA 定制内核正确性的纯 PyTorch 参考实现：每条序列在解码阶段对应单个查询向量 `q`；
  - 核心二维地址翻译公式：第 `j` 个词元的 KV 存放在物理块 `block_table[j // block_size]` 内的第 `j % block_size` 号槽位中；
  - 参考实现将分散的 K/V 收集拼接后再送入常规 Softmax 注意力计算；
  - 真实的 CUDA 内核采用完全相同的寻址映射，但在片上寄存器/共享内存中流式完成计算，**绝不会在全局显存中物化拼接后的 K/V 张量**。

---

### Slide 61 · 源码解析：CUDA 内核中的块表寻址实现

![Slide 61：csrc/attention/attention_kernels.cu 中的 PagedAttention CUDA 内核块寻址](/assets/slides/lec20-pagedattention/slide-61.jpg)

- **源码位置**：`csrc/attention/attention_kernels.cu @ v0.1.7 · lines 142–170`
- **对应概念**：PagedAttention GPU 内核（PagedAttention kernel）。

```cpp
constexpr int x = 16 / sizeof(scalar_t);
...
const int* block_table = block_tables + seq_idx * max_num_blocks_per_seq;
const int context_len = context_lens[seq_idx];
const int num_blocks = (context_len + BLOCK_SIZE - 1) / BLOCK_SIZE;

// Iterate over the key blocks.
for (int block_idx = warp_idx; block_idx < num_blocks; block_idx += NUM_WARPS) {
    const int physical_block_number = block_table[block_idx];
    ...
    for (int i = 0; i < NUM_TOKENS_PER_THREAD_GROUP; i++) {
        const int physical_block_offset = (thread_group_idx + i * WARP_SIZE) % BLOCK_SIZE;
        const int token_idx = block_idx * BLOCK_SIZE + physical_block_offset;
        ...
        for (int j = 0; j < NUM_VECS_PER_THREAD; j++) {
            const scalar_t* k_ptr = k_cache + physical_block_number * kv_block_stride
                                            + kv_head_idx * kv_head_stride
                                            + physical_block_offset * x;
```

- **代码解读**：
  - **线程并行粒度**：为每一个 `(head, sequence)` 分配一个 CUDA 线程块（thread block）；线程块内的各个 Warp 以跨步 `NUM_WARPS` 并行遍历该序列的所有逻辑块 `block_idx`；
  - **极简间接寻址**：`physical_block_number = block_table[block_idx]` 是相比连续 KV 注意力内核**唯一多出的一步查表操作**；
  - **向量化 16 字节访存对齐**：`x = 16 / sizeof(scalar_t)`（例如 FP16 下 `x = 8` 个元素），确保每个线程组每次加载连续的 **16 字节**（128-bit 宽指令，最大化 HBM 合并访存效率）；
  - 物理块可以离散分布在预分配的大块 KV Cache 池中的任意位置，内核通过 `physical_block_number * kv_block_stride` 精准定位。

---

## 七、vLLM 推理引擎架构与 CPU 开销优化

### Slide 62 · 下半场议题：真实世界的开源推理引擎 vLLM

![Slide 62：课程下半场议题过渡页：vLLM 开源推理引擎](/assets/slides/lec20-pagedattention/slide-62.jpg)

本讲的两大主题与当前进度：

- PagedAttention：面向 KV Cache 的高效显存管理（上半场已完成）；
- **vLLM：真实世界中的开源 LLM 推理引擎（A real-world open-source inference engine）**（下半场重点，图中加粗高亮）。

---

### Slide 63 · vLLM 接口（一）：面向离线批推理的 LLM 类

![Slide 63：vLLM 离线批推理 Python LLM 类接口示例](/assets/slides/lec20-pagedattention/slide-63.jpg)

- **接口定位**：面向离线批量推理的极简 Python 接口（A Python interface for offline batched inference），直接支持传入 Hugging Face 模型名称：

```python
from vllm import LLM

# Example prompts.
prompts = ["Hello, my name is", "The capital of France is"]

# Create an LLM with HF model name.
llm = LLM(model="Qwen/Qwen3-VL-8B-Instruct")

# Generate texts from the prompts.
outputs = llm.generate(prompts)
```

---

### Slide 64 · vLLM 接口（二）：OpenAI 兼容在线服务端

![Slide 64：vLLM OpenAI 兼容在线服务端启动与 curl 调用示例](/assets/slides/lec20-pagedattention/slide-64.jpg)

- **接口定位**：基于 FastAPI 的在线推理服务器（A FastAPI-based server for online serving），开箱即用兼容 OpenAI REST API。
- **服务端启动命令（Server）**：

```bash
$ vllm serve Qwen/Qwen3-VL-8B-Instruct
```

- **客户端请求示例（Client）**：

```bash
$ curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-VL-8B-Instruct",
    "prompt": "San Francisco is a",
    "max_tokens": 7,
    "temperature": 0
  }'
```

---
### Slide 65 · vLLM 系统整体架构概览

![Slide 65：vLLM 分布式多进程整体架构分层图](/assets/slides/lec20-pagedattention/slide-65.jpg)

- **架构分层图示（自顶向下共四层）**：
  1. **路由层**：顶部的 **`vLLM Router (Rust)`**（使用 Rust 编写的高性能路由器），将外部用户请求分发到多个后端 OpenAI API 服务器实例；
  2. **API 服务层**：多个并行的 **`OpenAI API Server (Single Process Python)`** 实例，内部包含两大模块：
     - **`Renderer`（请求渲染预处理）**：集成 `Tokenizer`（分词器）、`Multimodal Input Processor`（多模态输入处理器）、`Chat Template`（对话模板）与 `Tool Parser`（工具调用解析器）；
     - **`AsyncLLM (Engine Client)`**：负责与后端引擎核心异步通信；
  3. **引擎核心层（`Engine Core`）**：每个引擎实例包含 `Scheduler`（调度器）、`KV Cache Manager`（KV 缓存管理器）与 `Executor`（执行编排器）；
  4. **GPU 工作进程层（`Worker`）**：每个 `Executor` 扇出管理多个底层 GPU `Worker`（每张 GPU 一个 Worker），每个 Worker 内部运行 `Model`（模型前向计算）与 `Sampler`（词元采样器）。

---

### Slide 66 · vLLM 优化 LLM 推理的四大支柱

![Slide 66：vLLM 优化大语言模型推理性能的四大核心维度](/assets/slides/lec20-pagedattention/slide-66.jpg)

vLLM 围绕以下四个系统级维度全方位优化 LLM 推理性能：

1. **最小化 CPU 开销（Minimizing CPU overheads）**；
2. **高效的 GPU 内核（Efficient GPU kernels）**；
3. **模型并行策略（Model parallelisms）**；
4. **高效的显存管理与缓存（Efficient memory management & caching）**。

---

### Slide 67 · 支柱一：最小化 CPU 开销

![Slide 67：聚焦 vLLM 优化支柱一：最小化 CPU 开销](/assets/slides/lec20-pagedattention/slide-67.jpg)

本节进入四大优化支柱的第一部分（图中第 1 项蓝色加粗高亮）：

1. **最小化 CPU 开销（Minimizing CPU overheads）**
2. 高效的 GPU 内核（Efficient GPU kernels）
3. 模型并行策略（Model parallelisms）
4. 高效的显存管理与缓存（Efficient memory management & caching）

---

### Slide 68 · 为什么 CPU 开销在 LLM 推理中至关重要

![Slide 68：LLM 单步解码仅 5-10ms 导致 1ms Python CPU 开销就会损失 20% 性能](/assets/slides/lec20-pagedattention/slide-68.jpg)

- 在 LLM 推理中，每一个解码步的执行速度极快，通常仅需 **5–10 ms**（对应 100–200 tok/s 的生成速度）。
  - 对比：在模型训练中，每个训练步要慢得多，通常需要 **100 ms 到 1 秒以上**。
- 这意味着在推理场景下，哪怕极小的 CPU 延迟也会造成显著影响：
  - **仅仅增加 1 ms 的额外 CPU 开销，就可能导致整体性能暴跌 20%**。
- 遗憾的是，在 Python 环境下，随随便便就会轻易撞上 1 ms 的 CPU 开销红线。

---

### Slide 69 · 最小化 CPU 开销的系统化优化手段

![Slide 69：vLLM 在 API 层、调度层与 Worker 层全链路消除 CPU 开销](/assets/slides/lec20-pagedattention/slide-69.jpg)

结合左侧 vLLM 架构图，vLLM 在三个层级逐层削减 CPU 开销（其中加粗项为随后重点展开内容）：

- **API Server**：将 Python 前端服务重写为 **Rust**；
- **Scheduler & KV Cache Manager**：
  - **异步调度（Async Scheduling）**；
  - 异步反分词（Async De-tokenization）；
- **Worker**：
  - **GPU 原生输入准备（GPU-native Input Preparation）**；
  - **CUDA 计算图（CUDA Graphs）**。

---

### Slide 70 · 同步调度的问题：CPU 位于关键路径

![Slide 70：同步调度中 CPU 调度与准备阻塞 GPU 形成大量空闲气泡](/assets/slides/lec20-pagedattention/slide-70.jpg)

- **时间线图示（CPU vs. GPU Timeline）**：
  - CPU 必须先串行执行 `Schedule step N + 1` $\rightarrow$ `Prepare step N + 1`，完成后 GPU 才开始 `Execute step N + 1`；
  - GPU 执行完毕并同步回传结果后，CPU 才能启动 `Schedule step N + 2` $\rightarrow$ `Prepare step N + 2`，随后 GPU 再执行 `Execute step N + 2`。
- **核心痛点**：**调度与输入准备完全落在关键路径（critical path）上，导致 GPU 在每个步间反复陷入空闲等待（making GPU idle）**。

---

### Slide 71 · 异步调度：将主机端开销与模型执行重叠

![Slide 71：异步调度提前一步准备下一批次实现 GPU 零空闲](/assets/slides/lec20-pagedattention/slide-71.jpg)

- **时间线图示（CPU vs. GPU Timeline）**：
  - 当 GPU 正在执行 `Execute step N` 时，CPU 并行执行 `Schedule step N + 1` 与 `Prepare step N + 1`；
  - GPU 完成 `step N` 后无缝衔接地开始 `Execute step N + 1`，而 CPU 同步进入 `Schedule step N + 2` 与 `Prepare step N + 2`，以此类推（`Execute step N + 2` 与 `step N + 3` 准备完全重叠）。
- **核心设计要点**：
  - vLLM 将主机端 CPU 开销与 GPU 模型执行完全重叠（overlaps the host overheads with model execution）；
    - **核心思想**：“提前一步调度并准备下一个批次（schedule & prepare the next batch one step ahead）”；
  - vLLM 实现了**零同步（zero synchronization）**，确保 GPU 在**任何情况下**都不会被 CPU 阻塞停顿。
- **参考文献**：Zhu et al., *NanoFlow: Towards Optimal Large Language Model Serving Throughput*。

---

### Slide 72 · GPU 原生输入准备（MRV2 与自定义 Triton 内核）

![Slide 72：MRV2 用定制 Triton 内核替代零散 CPU PyTorch 算子实现 GPU 原生输入准备](/assets/slides/lec20-pagedattention/slide-72.jpg)

- **左侧执行流水线图示**：单步 Worker 执行包含三大阶段：`Input Preparation`（输入准备，绿框） $\rightarrow$ `Model Forward`（模型前向，灰框） $\rightarrow$ `Output Processing & State Update`（输出处理与状态更新，绿框）。
- **技术演进要点**：
  - vLLM 需要为连续批处理、PagedAttention 块表以及采样参数维护极其**复杂的元数据记账逻辑（complex bookkeeping）**；
  - 在早期版本中，这些记账与输入组装逻辑由**大量零碎的小 PyTorch 算子**（many small PyTorch ops）拼接而成，且大多运行在 CPU 上，既缓慢又臃肿复杂；
  - 新一代模型运行器 **MRV2** 将上述逻辑全部替换为**自定义 Triton 内核**（custom Triton kernels）直接在 GPU 上原生执行，实现了既快速又简洁的工程架构。

---

### Slide 73 · 异步调度与投机解码的天然兼容

![Slide 73：GPU 原生输入准备使异步调度与投机解码拒绝采样天然无缝协同](/assets/slides/lec20-pagedattention/slide-73.jpg)

- **时间线图示（CPU vs. GPU Timeline）**：
  - 在 GPU 执行当前步的 `prep` $\rightarrow$ `Run model` $\rightarrow$ `Rejection sample`（拒绝采样，红框）期间，CPU 异步完成下一步的 `Schedule` 并发射 `Launch prep kernels`（红框）；
  - 当 GPU 流执行完本步的 `Rejection sample` 后，紧随其后在同一条 GPU 流中排队的下一步 `prep` 内核（红框）立刻开始执行，直接读取显存中刚刚产出的拒绝采样结果，无需任何 CPU-GPU 同步。
- **核心优势**：
  - GPU 原生输入准备（GPU-native input preparation）天然解决了异步调度（async scheduling）与投机解码（spec decoding）之间的兼容性难题；
  - 因为输入准备内核运行在 GPU 上，可以直接在显存中看到上一步拒绝采样的接受/回退结果，完全避免了 CPU 等待拒绝采样结果的同步停顿。

---

### Slide 74 · 使用 CUDA Graph 消除 Python/PyTorch 启动开销

![Slide 74：常规 Eager 执行中 Python/PyTorch 发射开销占总延迟 50% 与 CUDA Graph 对比](/assets/slides/lec20-pagedattention/slide-74.jpg)

- **上方时间线（传统 Eager 模式）**：
  - CPU 逐个执行 `torch.nn.Linear`、`torch.nn.GELU`、`torch.nn.Linear` 的 Python/PyTorch 调度开销（`Python/PyTorch overhead`），分别发射 GPU 上的 `matmul kernel`、`gelu kernel`、`matmul kernel`；
  - 由于 GPU 算子执行时间短于 CPU 发射耗时，GPU 在内核之间出现大片 **Idle**（空闲）气泡。
  - **关键量化结论**：**Python/PyTorch 的框架调度开销最高可占到整体推理延迟的 50%（Python/PyTorch overhead takes up to 50% of overall latency）**。
- **下方时间线（CUDA Graph 模式）**：
  - CPU 仅需发起一次极轻量的 **CUDA Graph** 重放调用（绿色短块），即可将整个算子序列一次性提交给 GPU；
  - GPU 端 `matmul kernel`、`gelu kernel`、`matmul kernel` 紧密无缝背靠背执行，彻底消除内核启动间隙。

---

### Slide 75 · 全图 CUDA Graph（Full CUDA Graph）及其局限

![Slide 75：将整个模型捕获为单个 Full CUDA Graph 的架构及优缺点](/assets/slides/lec20-pagedattention/slide-75.jpg)

- **左侧模型结构图**：从底层的 `Q/K/V` 投影 $\rightarrow$ `Attention` $\rightarrow$ `O` 投影 $\rightarrow$ `MLP 0` $\rightarrow$ `MLP 1` $\rightarrow$ 下一层 `Q/K/V`，整个模型被包裹进同一个绿色大框（单个 CUDA Graph）。
- **优缺点剖析**：
  - 可以将**整个模型**（entire model）捕获进**单个**（single）CUDA Graph 中；
  - **优点（Pros）**：模型前向执行阶段的 **CPU 开销降至最低（Minimal CPU overheads）**；
  - **缺点（Cons）**：**灵活性严重受限（Limited flexibility）**：
    - 必须要求**静态张量形状（Static shapes are required）**；
    - 图中**不允许存在任何 CPU 操作（No CPU operations are allowed）**；
    - $\rightarrow$ 极大增加了系统的工程开发与维护负担（Increased development burden）。

---

### Slide 76 · LLM 推理中的动态性挑战

![Slide 76：LLM 推理中的动态调度、启发式内核与 CPU 卸载与全图 CUDA Graph 的冲突](/assets/slides/lec20-pagedattention/slide-76.jpg)

现代 LLM 推理存在三大难以静态化的动态特性（Dynamisms）：

- **动态调度（Dynamic scheduling）**：模型必须在同一个批次中处理任意比例的预填充（prefills）与解码（decodes）混合请求；
- **内核运行时启发式策略（Kernel heuristics）**：例如级联注意力（Cascade Attention），依赖运行时才能确定的启发式切分逻辑，无法在图捕获前预先固定；
- **CPU 卸载（CPU offloading）**：在模型执行过程中需要穿插执行 CPU 侧的数据搬运或控制操作。

在采用 Full CUDA Graph 的前提下，开发者往往陷入两难：
- 要么**放弃 CUDA Graph** 退回 PyTorch Eager 模式（牺牲性能）；
- 要么为每一种动态特性**专门开发复杂的定制 GPU 内核**来绕开限制（牺牲系统简洁性）。

- **参考文献**：Ye et al., *Cascade Inference: Memory Bandwidth Efficient Shared Prefix Batch Decoding*。

---

### Slide 77 · 分段 CUDA Graph（Piecewise CUDA Graphs）的设计洞察

![Slide 77：按无状态逐词元算子与动态有状态注意力算子拆解 Transformer 层](/assets/slides/lec20-pagedattention/slide-77.jpg)

- **核心结构洞察**：观察 Transformer 模型内部的算子构成，可以清晰地划分为两类截然不同的计算区域：
  - **逐词元操作（Token-wise Operations）**（如 `Q/K/V` 线性投影、`O` 投影、`MLP 0`、`MLP 1`）：**无状态且易于处理（Stateless & Easy to deal with）**，只依赖于总词元数，对请求内部结构不敏感；
  - **注意力操作（Attention）**：**动态、有状态且复杂（Dynamic & Stateful & Complex）**，紧密耦合变长序列、分页 KV Cache、prefill/decode 混合与启发式调度。

---

### Slide 78 · 分段 CUDA Graph：借助 torch.compile 切分计算图

![Slide 78：利用 torch.compile 将 Attention 保留在 Eager 模式而前后逐词元算子捕获为分段 CUDA Graph](/assets/slides/lec20-pagedattention/slide-78.jpg)

- **解决方案图示（Piecewise CUDA Graphs）**：利用 **`torch.compile`** 自动在 `Attention` 算子边界处切分计算图（Graph split using `torch.compile`）：
  - 下半段无状态算子（如 `Q/K/V`）捕获为 **`CUDA graph N-1`**（绿框）；
  - 中间的 **`Attention`** 算子保留为 **`PyTorch Eager`** 模式动态执行（橙框）；
  - 上半段无状态算子（`O` $\rightarrow$ `MLP 0` $\rightarrow$ `MLP 1` $\rightarrow$ 下一层 `Q/K/V`）捕获为 **`CUDA graph N`**（绿框）。

---

### Slide 79 · 全图与分段 CUDA Graph 执行时间线对比

![Slide 79：Full CUDA Graph 与 Piecewise CUDA Graphs 的 CPU/GPU 执行流水线对比](/assets/slides/lec20-pagedattention/slide-79.jpg)

- **上方时间线（Full CUDA graph）**：CPU 一次性提交包含特制注意力内核（`(specialized) attn kernel`）在内的所有算子，GPU 端连续无间隙执行，但要求注意力内核必须专门改造为完全静态、CUDA Graph 兼容。
- **下方时间线（Piecewise CUDA graphs）**：
  - CPU 先重放 `CUDA Graph N-1`（发射前 3 个逐词元内核），随后立即在 `PyTorch Eager` 下调度 `Attention`，再紧接着重放 `CUDA Graph N`；
  - **关键流水线效应**：由于前一段 `CUDA Graph N-1` 在 GPU 上异步执行需要一定时间，这段 GPU 执行窗口恰好**掩盖了 CPU 侧 Eager Attention 的大部分启动开销**！因此 GPU 端依然几乎无缝衔接，同时可以直接使用任何**现成的标准注意力内核（`(off-the-shelf) attn kernel`）**。

---

### Slide 80 · 分段 CUDA Graph 的权衡分析

![Slide 80：分段 CUDA Graph 的架构拆分与优缺点总结](/assets/slides/lec20-pagedattention/slide-80.jpg)

- **核心机制**：将模型按注意力边界切分为多个片段（Split the model into pieces）：
  - 以 Eager 模式 PyTorch 运行注意力算子（Runs the attention op in eager-mode PyTorch）；
  - 以 CUDA Graph 运行其余所有逐词元算子（Runs other ops with CUDA graphs）。
- **优点（Pros）**：在实现注意力算子时具备**极高灵活性（High flexibility）**：
  - 对序列和批次形状没有任何限制（No restriction on shapes）；
  - 允许在运行时自由执行任意 CPU 逻辑（Any CPU operations are allowed at runtime）。
- **缺点（Cons）**：如果注意力算子自身的 CPU 启动开销过大（例如极小模型或极小批大小），仍有可能成为潜在的性能瓶颈。

---

### Slide 81 · 性能实测：全图 vs 分段 CUDA Graph vs Eager

![Slide 81：H100 上 Llama 3.2 1B、Llama 3.1 8B 与 70B 的延迟对比柱状图](/assets/slides/lec20-pagedattention/slide-81.jpg)

- **实验配置**：*输入长度 4K，输出长度 50，批大小 Batch size = 1（最严苛的小批次场景），NVIDIA H100 GPU。
- **柱状图实测端到端延迟（Latency in ms，越低越好）**：

| 模型配置 | Full CUDA graph（青） | Piecewise CUDA graphs（橙） | PyTorch Eager（红） |
| :--- | :---: | :---: | :---: |
| **Llama 3.2 1B** | 130 ms | 139 ms | 193 ms |
| **Llama 3.1 8B** | 459 ms | 468 ms | 498 ms |
| **Llama 3.1 70B (TP = 4)** | 1162 ms | 1199 ms | 1382 ms |

- **核心性能结论**：
  - 比 PyTorch Eager 模式快 **6%–39%**；
  - 在最坏情况（Batch size = 1）下仅比 Full CUDA Graph 慢 **2%–7%**；
  - 当 **Batch size $\ge 8$** 时，差距进一步缩小到仅 **0%–2%**，几乎与全图 CUDA Graph 持平。

---

## 八、高效 GPU 内核与算子融合

### Slide 82 · 支柱二：高效 GPU 内核

![Slide 82：聚焦 vLLM 优化支柱二：高效 GPU 内核](/assets/slides/lec20-pagedattention/slide-82.jpg)

本节进入四大优化支柱的第二部分（图中第 2 项蓝色加粗高亮）：

1. 最小化 CPU 开销（Minimizing CPU overheads）
2. **高效的 GPU 内核（Efficient GPU kernels）**
3. 模型并行策略（Model parallelisms）
4. 高效的显存管理与缓存（Efficient memory management & caching）

---

### Slide 83 · vLLM 中的 GPU 内核架构与自动/手动融合

![Slide 83：vLLM 利用 FlashInfer、AttentionBackend/FusedMoE 抽象与 torch.compile 融合内核](/assets/slides/lec20-pagedattention/slide-83.jpg)

- **复杂或性能关键内核（Complex / performance-critical kernels）**：
  - vLLM 充分复用 **FlashInfer** 及其他顶级底层算子库；
  - 提供清晰的 **`AttentionBackend`** 与 **`FusedMoE`** 抽象接口，支持灵活插拔不同硬件与算法对应的内核实现。
- **访存受限内核（Memory-bound kernels，例如 RMSNorm、RoPE）**：
  - 使用 **`torch.compile`** 自动执行算子融合与代码生成；
  - 或者针对极端热点路径手动编写定制的融合内核（manually implements fused kernels）。

---

### Slide 84 · 算子融合案例：DeepSeek V3.2 原始计算图

![Slide 84：DeepSeek V3.2 注意力模块的细粒度未融合原始计算图](/assets/slides/lec20-pagedattention/slide-84.jpg)

- **图示解析**：展示了 **DeepSeek V3.2** 稀疏多头潜在注意力（Sparse MLA + Indexer MQA）模块在未融合状态下的完整细粒度算子 DAG（粉色为计算密集型 GEMM/投影/注意力算子，灰色为访存受限的归一化、位置编码、量化与缓存算子）：
  - 顶部入口：`AR + Add + RMS`（AllReduce + 残差相加 + RMSNorm）同时分流至三条分支：
    - **左分支（Indexer 权重）**：`Indexer W` $\rightarrow$ `Indexer W scale`；
    - **中分支（QKV 投影与 MLA）**：`QKV A Proj` 分出 `Q RMS`、`KV C RMS`、`KV RoPE`；其中 `Q RMS` 分流到 `Indexer Q Proj -> Indexer Q RoPE -> Indexer Q FP8` 与 `Q B Proj -> (W_UK_T, Q RoPE) -> Cat -> Q Quantize FP8`；`KV C RMS` 与 `KV RoPE` 合流至 `KV Quant FP8 -> MLA Cache`；
    - **右分支（Indexer Key）**：`Indexer K -> LayerNorm -> RoPE -> Quantize FP8 -> Indexer Cache`；
  - **索引筛选与稀疏 MLA 主干**：三条支路在 `Indexer MQA` 汇合，经 `Logits Top K -> Top K Page Indices` 选出稀疏页索引，随后与 `Q Quantize FP8` 和 `MLA Cache` 共同输入 **`MLA`** $\rightarrow$ `W_UV` $\rightarrow$ `Quantize FP4` $\rightarrow$ `O Proj`。
- 原始图中包含超过 25 个零散细粒度内核，直接逐个发射会带来严重的 HBM 往返读写与内核启动开销。

---

### Slide 85 · 算子融合案例：DeepSeek V3.2 计算图剖析

![Slide 85：DeepSeek V3.2 原始计算图布局左移以准备对比融合方案](/assets/slides/lec20-pagedattention/slide-85.jpg)

- 本页承接 Slide 84，将 DeepSeek V3.2 的原始细粒度计算图移至画布左侧，为下一页展示跨分支大规模算子融合的映射关系及融合后精简流水线预留对比空间。

---

### Slide 86 · 算子融合案例：DeepSeek V3.2 融合后的执行流水线

![Slide 86：DeepSeek V3.2 将 25+ 细粒度算子合并为 5 大融合内核与 11 步线性流水线](/assets/slides/lec20-pagedattention/slide-86.jpg)

- **左侧融合区域划分（5 大融合内核）**：
  - **Fused Kernel 1（红框）**：将三个同源输入的线性投影 `Indexer W`、`QKV A Proj`、`Indexer K` 合并为单个 **`Fused Linear 1`**；
  - **Fused Kernel 2（橙框）**：将 `Q RMS`、`KV C RMS`、`KV RoPE`、`KV Quant FP8`、`MLA Cache` 写入与右侧 `LayerNorm`、`RoPE`、`Quantize FP8`、`Indexer Cache` 写入合并为单个访存融合内核 **`Q RMS + KV RMS + RoPE + Quant + Index K LayerNorm`**；
  - **Fused Kernel 3（绿框）**：将 `Indexer Q Proj`、`Q B Proj` 与 `W_UK_T` 合并为 **`Fused Linear 2`**；
  - **Fused Kernel 4（蓝框）**：将 `Indexer Q RoPE`、`Indexer Q FP8`、`Indexer W scale`、`Q RoPE`、`Cat`、`Q Quantize FP8` 合并为 **`Q RoPE + Index Q RoPE + Quant`**；
  - **Fused Kernel 5（紫框）**：将 `Logits Top K` 与 `Top K Page Indices` 合并为 **`Top K Selection + Gather Page Indices`**。
- **右侧融合后的精简线性执行流（仅 11 步）**：
  1. `AR + Add + RMS`
  2. `Fused Linear 1`
  3. `Q RMS + KV RMS + RoPE + Quant + Index K LayerNorm`
  4. `Fused Linear 2`
  5. `Q RoPE + Index Q RoPE + Quant`
  6. `Indexer MQA (DeepGeMM)`
  7. `Top K Selection + Gather Page Indices`
  8. `Sparse MLA (FlashInfer)`
  9. `W_UV`
  10. `FP4 Quantize`
  11. `O Proj`
- 通过结合水平 GEMM 合并、垂直访存融合以及 DeepGeMM / FlashInfer 等高性能专用内核，极大压缩了内核启动次数与 HBM 流量。

---

## 九、模型并行、PD 分离与混合并行部署

### Slide 87 · 支柱三：模型并行策略

![Slide 87：聚焦 vLLM 优化支柱三：模型并行策略](/assets/slides/lec20-pagedattention/slide-87.jpg)

本节进入四大优化支柱的第三部分（图中第 3 项蓝色加粗高亮）：

1. 最小化 CPU 开销（Minimizing CPU overheads）
2. 高效的 GPU 内核（Efficient GPU kernels）
3. **模型并行策略（Model parallelisms）**
4. 高效的显存管理与缓存（Efficient memory management & caching）

---

### Slide 88 · 为什么推理需要模型并行

![Slide 88：万亿参数大模型超越单卡 HBM 容量且需要多卡算力与带宽](/assets/slides/lec20-pagedattention/slide-88.jpg)

- **模型规模持续膨胀，远超单卡显存容量**：
  - 例如 **Kimi K2.5** 拥有 **1 万亿（1+ T）以上参数**，即便经过量化后权重仍需 **600+ GB**；
  - 顶级单卡 **NVIDIA B200 GPU** 的 HBM 容量也仅为 **285 GB**；
  - 显存不仅用于存放模型权重，激活值（Activations）和 KV Cache 同样需要占用海量空间。
- **聚合多卡算力与显存带宽（Multiply FLOPS and bandwidth）**：
  - 降低单请求服务延迟（Reduce serving latency）；
  - 提升系统整体服务吞吐量（Increase serving throughput）。

---

### Slide 89 · 面向推理的并行策略回顾与对比（DP/TP/EP/CP/PP）

![Slide 89：DP、TP、EP、CP、PP 五种推理并行策略的切分维度与优缺点汇总表](/assets/slides/lec20-pagedattention/slide-89.jpg)

- **核心优化目标**：最小化**跨卡通信开销**（对比：节点内 NVLink 带宽高达 **1.8 TB/s**，而跨节点 InfiniBand 仅 **50 GB/s**）以及**负载不均衡（load imbalance）**。
- **五大并行策略全面对比**：

| 并行策略 | 切分对象（What is split） | 推理优势（+ for serving） | 推理劣势（− for serving） | 课程对应章节 |
| :---: | :--- | :--- | :--- | :---: |
| **DP**（数据并行） | 完整复制整个推理引擎；负载均衡器按负载、KV Cache 使用率、前缀缓存命中率路由请求 | 引擎之间完全无通信开销 | 不节省参数显存；不降低单请求延迟 | L14–15 |
| **TP**（张量并行） | 线性层权重（KV Cache 按注意力头维度切分） | 若互联网络够快，可显著降低延迟 | 通信极其繁重，强依赖 NVLink；并行度受限于 KV 头数 | L16 |
| **EP**（专家并行） | 将 MoE 层的不同专家分布到不同 GPU（注意力层需配合其他方案，如 DP） | 对 GPU 内核友好；通信量低于 TP | 仅适用于 MoE 层；易出现专家间负载不均 | L17 |
| **CP**（上下文并行） | 切分单条超长请求的序列维度；GPU 间交换 Q 或 KV | 面向超长上下文；在多卡间均衡 KV Cache | 不节省参数显存；需要跨请求做负载均衡 | 下一页 |
| **PP**（流水线并行） | 将模型不同层切分到不同 GPU，以流水线方式执行 | 跨卡通信量最低 | 延迟更高；容易出现阶段间负载不均 | L16 |

- **实践注记**：真实生产部署会将上述策略组合使用（见后文“Mixed Parallelism”），例如稠密模型常用 **TP + PP**，MoE 模型常用 **DP 注意力 + EP**。

---

### Slide 90 · 上下文并行（Context Parallelism）

![Slide 90：上下文并行沿序列维度切分并借助 Ring Attention 环形交换 KV 分片](/assets/slides/lec20-pagedattention/slide-90.jpg)

- **核心原理**：
  - 将数据并行（DP）的思想扩展到**单条超长序列的子序列**（subsequences）维度；
  - 在不同分片（shards）之间通信交换查询向量 $Q$ 或键值向量 $K, V$。
- **优势（👍）**：
  - 在序列维度上并行处理超长序列，并将庞大的 KV Cache 均匀分摊到多张 GPU 上。
- **局限（👎）**：
  - 不节省模型参数显存（每张卡仍需存完整权重或配合 TP）；
  - 当仅对单条请求进行采样解码时，可能只有单张 GPU 在承担当前步计算，需要结合多请求负载均衡来提升整体利用率。
- **右图解析（Ring Attention 示意图，来源 `coconut-mode.com/posts/ring-attention/`）**：
  - 将一条长序列的 Query 切分为 `Q1, Q2, Q3, Q4` 分别常驻于 `GPU 1` 至 `GPU 4`，各卡在 `Iteration 0` 先计算本地 `(Qi, Ki, Vi)`，随后沿环形拓扑依次传递 `(K1, V1) -> (K2, V2) -> (K3, V3) -> (K4, V4)`，在每个 GPU 上逐步累加得到完整的注意力输出 `O1 + O2 + O3 + O4`。

---

### Slide 91 · 预填充与解码分离（Prefill Disaggregation, PD）

![Slide 91：Prefill 与 Decode 节点解耦部署并通过 NIXL 传输 KV Cache](/assets/slides/lec20-pagedattention/slide-91.jpg)

- **架构图示**：
  - 顶部的 **`Routing Layer`**（路由层）统一接入请求，并分别连接左侧的 **`Prefill Workers`** 集群（多个 vLLM Engine）和右侧的 **`Decode Workers`** 集群（多个 vLLM Engine）；
  - 请求先在 Prefill Worker 上完成提示词预填充，随后通过高速互联将计算好的 **`KV Cache`**（绿色宽箭头）直接传输到 Decode Worker 继续完成自回归解码。
- **为什么要做 PD 分离（Why PD?）**：
  - 使**首字延迟（TTFT）与每词元生成延迟（TPOT）更可控**，彻底消除长 prefill 请求阻塞正在进行的 decode 请求造成的干扰；
  - 允许针对计算密集型的 prefill 阶段和访存密集型的 decode 阶段**独立进行硬件选型与并行度优化**。
- **主流路由后端（Routing backends）**：`vLLM Router`、`NVIDIA Dynamo`、`llm-d`、`Ray Serve LLM`。
- **KV Cache 传输引擎**：使用 **`NIXL`**（NVIDIA Inference Xfer Library）实现高效低延迟的跨节点 KV Cache 传输。

---

### Slide 92 · 混合并行（Mixed Parallelism）部署拓扑

![Slide 92：稠密模型 TP+PP 拓扑（Llama 3 405B）与 MoE 模型 DP+EP 拓扑（DeepSeek V3）对比](/assets/slides/lec20-pagedattention/slide-92.jpg)

- **左侧：张量并行 + 流水线并行（Tensor + Pipeline Parallelism，例如 Llama 3 405B）**：
  - 跨两台 8 卡主机（`Host 0` 含 `Device 0..7`，`Host 1` 含 `Device 8..15`）；
  - **节点内走高带宽 NVLink**：`Host 0` 内部 8 张卡组成 `PP 0` 阶段内的 `TP 0..7`；`Host 1` 内部 8 张卡组成 `PP 1` 阶段内的 `TP 0..7`；
  - **跨节点走低通信 PP**：`Host 0` 仅将阶段输出激活通过单向箭头传给 `Host 1`。
- **右侧：数据并行 + 专家并行（Data + Expert Parallelism，例如 DeepSeek V3）**：
  - 同样跨两台 8 卡主机（`Device 0..15`）；
  - **注意力层采用数据并行（DP）**：每张卡各自持有独立的 `Attn Replica 0..15`，处理不同请求批次，零注意力跨卡通信；
  - **MoE 层采用专家并行（EP）**：每张卡存放不同的专家子集（`Expert 0..15`），通过跨卡 All-to-All 路由（图中密集交叉连线）将各卡注意力输出分发至对应的目标专家计算。

---

### Slide 93 · 工程案例研究：Kimi K2.5（NVFP4）吞吐与延迟权衡

![Slide 93：GB200 上 Kimi K2.5 (NVFP4) 的单卡吞吐量 TPGS 与交互速度 1/P50 TPOT 帕累托前沿](/assets/slides/lec20-pagedattention/slide-93.jpg)

- **实验设定**：模型 **Kimi K2.5 (NVFP4)**，输入长度 **8K**、输出长度 **1K**，硬件平台 **NVIDIA GB200**。
- **帕累托前沿图解析（Efficiency: TPGS vs 1/TPOT P50，越靠右上角越优）**：
  - 横轴为交互流畅度（`Interactivity (tok/s/user) · 1/P50 TPOT`，范围 `7` 至 `116 tok/s/user`）；
  - 纵轴为单 GPU 吞吐量（`TPGS (tok/s/GPU)`，范围 `0` 至 `15.2k tok/s/GPU`）；
  - 散点上方数字表示部署使用的总 GPU 数量（`64, 40, 28, 28, 20, 12, 12, 4, 4`），呈现出经典的“吞吐 vs. 延迟”帕累托权衡曲线：
    - **极致高吞吐配置（左上角，64 卡，~14k tok/s/GPU）**：采用 **PD 分离 + 大规模 DEP**——Prefill 节点配置 `10x DEP 4 GPUs`（共 40 卡），Decode 节点配置 `1x DEP 24 GPUs`（24 卡），最大化集群每卡产出；
    - **极致低延迟配置（右下角，4 卡，>100 tok/s/user）**：采用 **非 PD 分离 + 张量专家并行（Non-PD, TEP 4）**，利用极低通信开销的 4 卡紧密协作实现超快单用户生成速度。

---

## 十、混合架构内存管理与全课总结

### Slide 94 · 支柱四：高效内存管理与缓存

![Slide 94：聚焦 vLLM 优化支柱四：高效内存管理与缓存](/assets/slides/lec20-pagedattention/slide-94.jpg)

本节进入四大优化支柱的最后一部分（图中第 4 项蓝色加粗高亮）：

1. 最小化 CPU 开销（Minimizing CPU overheads）
2. 高效的 GPU 内核（Efficient GPU kernels）
3. 模型并行策略（Model parallelisms）
4. **高效的显存管理与缓存（Efficient memory management & caching）**

---

### Slide 95 · 混合架构模型的 KV Cache 管理挑战（GPT-OSS 与 Qwen 3.5）

![Slide 95：GPT-OSS 与 Qwen 3.5 的混合层架构及静态内存分区的碎片问题](/assets/slides/lec20-pagedattention/slide-95.jpg)

- **左侧模型层堆叠对比图**：
  - **GPT-OSS**：交替堆叠 `Sliding Window Attention`（滑动窗口注意力，绿框）与 `Full Attention`（全注意力，黄框），呈 1:1 交错结构；
  - **Qwen 3.5**：将多层 `Gated DeltaNet`（线性循环状态层，蓝框）与少量 `Full Attention`（黄框）混合堆叠（如 3 层 Gated DeltaNet 接 1 层 Full Attention，再接 2 层 Gated DeltaNet）。
- **核心问题**：
  - 现代大语言模型普遍采用**混合架构**（hybrid architecture，即 Full Attention + X）以高效支持超长上下文；
  - 如何为这类不同层具有截然不同缓存形态的混合模型管理 KV Cache？
    - 最直接的做法是**静态分区（static partitioning）**——事先为每种层类型划死固定比例的显存池；
    - 然而，请求长度分布随负载动态变化，静态分区会导致**严重的显存碎片与容量失衡（severe memory fragmentation）**（例如长序列打爆 Full Attention 池时，Gated DeltaNet 池却大量闲置）。

---

### Slide 96 · 动态分区与混合内存分配器（Hybrid Memory Allocator）

![Slide 96：vLLM 通过共享统一内存池与自适应块大小实现混合架构动态分区](/assets/slides/lec20-pagedattention/slide-96.jpg)

- **架构图示**：
  - 上方两个不同语义的专属分配器——左侧的 **`Full Attention Allocator`**（请求如 *"Allocate 1024 tokens"*）与右侧的 **`Gated DeltaNet Allocator`**（请求如 *"Allocate a sequence"*，因其状态大小仅与序列数成正比而与长度无关）；
  - 二者共同指向底层同一个 **`Shared Memory Pool for KV Cache`**（统一共享 KV 缓存内存池）。
- **核心设计亮点**：
  - vLLM 采用**动态分区**（dynamic partitioning）机制，在统一内存池上按实时负载灵活利用全部可用显存；
  - vLLM 自动调整不同层类型的**分配粒度（“block sizes”）**，使其在物理页尺寸上对齐，从而将显存碎片降至最低；
  - 实测在所有开源混合架构模型（OSS models）上，将显存浪费严格控制在 **0%–12%** 之间。

---

### Slide 97 · 全课总结

![Slide 97：PagedAttention、连续批处理、前缀复用与 vLLM 引擎核心要点总结](/assets/slides/lec20-pagedattention/slide-97.jpg)

- **PagedAttention**：将 KV Cache 存储在固定大小的物理块中，并通过每条请求专属的块表进行虚拟化映射（类比操作系统内存分页）：
  - 仅在每条请求的最后一个块内产生极微碎片 $\rightarrow$ 支持显著更大的并发批次 $\rightarrow$ 带来 **2–4 倍的吞吐量提升**；
  - 结合**引用计数（ref counts）与写时复制（copy-on-write）**，在多路采样（并行采样、束搜索）之间高效共享 KV 块；
  - 当物理 KV 块耗尽时 $\rightarrow$ 抢占低优先级请求，随后通过换回（swap）或重计算（recompute）恢复执行。
- **连续批处理（Continuous batching）**：请求在每一次迭代步动态加入与退出批次，其 KV Cache 随之按块动态生长。
- **跨请求共享前缀（Shared prefixes across requests）**：系统提示词、多轮对话历史等跨请求公共前缀同样可以复用 KV Cache $\rightarrow$ **下一讲预告：SGLang RadixAttention**。
- **vLLM 推理引擎**：通过异步调度、GPU 原生输入准备与分段 CUDA Graph 彻底掩盖 CPU 开销，辅以高效融合 GPU 内核、多维混合模型并行及动态混合内存管理，构建工业级高性能 LLM 服务引擎。
