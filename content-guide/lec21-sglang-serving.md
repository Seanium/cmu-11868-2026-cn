<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 从 PagedAttention 到 RadixAttention</div>
    <p>回顾生产级 LLM 服务的调度循环与块表分页机制，剖析 PagedAttention 跨请求共享的尾部拷贝浪费，引出 CPU 侧基数树索引与 GPU 侧 KV 池解耦架构。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · 基数树全生命周期演进</div>
    <p>完整推演 RadixAttention 九步状态转移：多轮对话追加、零拷贝节点分裂、自底向上 LRU 淘汰，以及 Few-Shot 与多路采样的自动前缀复用。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · 缓存感知调度与多机负载均衡</div>
    <p>拆解 SGLang 调度器内存回撤机制、最长匹配前缀优先（LPM）调度算法，以及近似前缀树驱动的跨副本缓存感知路由（命中率 20% → 75%）。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 零开销异步调度与全链路架构</div>
    <p>剖析停止条件延迟检查与 CUDA Event/Stream 重叠流水线如何将 GPU 核函数占比推至 99.8%，并串联 SGLang 14 步端到端执行流与高级特性。</p>
  </div>
</div>

本讲聚焦 **SGLang** 推理引擎（Zheng et al., NeurIPS 2024）的三大系统支柱：**RadixAttention 自动前缀缓存**、**缓存感知调度与多节点负载均衡**，以及**零开销 CPU-GPU 重叠调度**。前置连续批处理与虚拟分页显存基础见 [Lecture 20 · PagedAttention 与 vLLM](../lec20-pagedattention/)；后续跨节点 KV 压缩传输与多级存储扩展见 [Lecture 24 · Prefill-Decode 分离架构](../lec24-disaggregated-pd/)、[Lecture 26 · LMCache](../lec26-lmcache/) 与 [Lecture 28 · Mooncake 与异构推理](../lec28-mooncake-ktransformers/)。

---

## 一、生产级 LLM 服务瓶颈与 PagedAttention 共享局限

### 1. 在线服务吞吐量级与请求调度器主循环

现代生产级 LLM 服务已进入超高并发常态：头部在线平台通常面临 **2 亿 DAU**、日均 **25 亿条 Prompt** 与峰值约 **30,000 reqs/s** 的请求吞吐（换算日均速率：$\frac{2.5 \times 10^9}{86{,}400\text{ s}} \approx 28{,}935\text{ reqs/s}$）。在此量级下，**LLM Server** 由两大核心模块协同工作：面向多用户维护会话上下文状态的**显存/内存管理层**（Memory / Session Data），以及负责张量前向计算的**后端计算引擎**（Backend Computing Engine）。

在迭代级连续批处理（Continuous Batching）框架下，**请求调度器**（Request Scheduler）在每个解码步循环执行五项核心任务：

1. **接收输入消息**（Receive input messages）；
2. **流式回传模型输出**（Stream model outputs）；
3. **检查停止条件**（Check the stop conditions，如命中 `[EOS]` 或达到 `max_tokens`）；
4. **重排等待队列并组装批次**（Reorder requests and prepare a batch）；
5. **为当前运行批次与下一批次分配显存**（Allocate memory for the next batch and running batch）。

基础同步调度器的核心主循环如下：

```python
while True:
    recv_reqs = recv_requests()
    process_input_requests(recv_reqs)
    batch = get_next_batch_to_run()
    result = run_batch(batch)
    process_batch_result(batch, result)
```

### 2. KV Cache 计算机制与 PagedAttention 复习

在多层因果自回归 Transformer（如 Layer 1 → Layer 2，处理前缀 `"The red fox"` 并预测下一 Token `"sits"`）中，当前位置查询向量 $q_t \in \mathbb{R}^{1 \times d_h}$ 需要与历史所有位置 $1 \dots t$ 的键矩阵 $K_{1:t} \in \mathbb{R}^{t \times d_h}$ 及值矩阵 $V_{1:t} \in \mathbb{R}^{t \times d_h}$ 执行注意力聚合（讲义简写为 $\text{Att} = \text{Softmax}(q \cdot K^\top) \cdot V$，完整带缩放形式如下）：

$$\text{Att}(q_t, K_{1:t}, V_{1:t}) = \text{Softmax}\left(\frac{q_t K_{1:t}^\top}{\sqrt{d_h}}\right) V_{1:t}$$

若不缓存每一层已计算好的 $K_{1:t-1}, V_{1:t-1}$，每生成一个新 Token 均需重算全部历史投影，生成长度为 $T$ 的序列将产生 $O(T^2)$ 投影算力与 $O(T^3)$ 累计注意力算力；将历史 $K, V$ 驻留于 GPU HBM 构成 **KV Cache** 后，单步解码的注意力计算降至 $O(t d_h)$，代价是显存占用随序列长度与并发批大小线性膨胀。

<div class="formula-card">
<div class="box-label">核心定量边界 · KV Cache 显存账本与 PagedAttention 映射</div>

对于层数为 $L$、每层 KV 头数为 $n_{\text{kv}}$、单头维度为 $d_h$、元素字节宽度为 $b$（FP16/BF16 取 $b=2$）的模型，每 Token 的 KV Cache 占用为：

$$M_{\text{KV/tok}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot b$$

为消除连续显存预分配带来的 60%–80% 内部与外部碎片，**PagedAttention**（Kwon et al., SOSP 2023）将序列按固定块大小 $B$（如 $B=4$ 或 $B=16$ 个 Token）切分为**逻辑 KV 块**（Logical KV Blocks），通过**块表**（Block Table）映射到非连续的**物理 KV 块**（Physical KV Blocks）。例如对 Prompt `"Alan Turing is a computer scientist"`（$B=4$）：

| 逻辑块编号 | 对应 Token 内容 | 物理块编号（Physical Block） | 已填充槽位数（`# Filled`） |
| :---: | :--- | :---: | :---: |
| `block 0` | `Alan`, `Turing`, `is`, `a` | `7` | `4` |
| `block 1` | `computer`, `scientist`, —, — | `1` | `2` |
| `block 2` | （未分配） | `–` | `–` |
| `block 3` | （未分配） | `–` | `–` |

</div>

<div class="interactive-widget"><div data-widget="llmsys-kv-paged"></div></div>

**动手观察建议（操作上方模拟器）**：
- **实验 1（长上下文下的并发容量塌缩）**：保持可用 KV 显存 `32 GB`、GQA KV Heads `8`（Llama-3-8B 配置），将平均序列长度从 `2048` 推高至 `16384`。观察单请求 KV 占用如何从 `256.0 MB` 暴增至 `2048.0 MB`，最大并发批大小从 `128` 骤降至 `16`——当单请求吞噬如此巨大的 HBM 预算时，若不跨请求复用共享前缀的 KV Cache，GPU 显存将在极低并发下耗尽。
- **实验 2（前缀复用等价于压缩有效序列长度）**：假设 32 条并发请求共享 `75%` 的系统提示词或 Few-Shot 前缀（例如 4096 tokens 中有 3072 tokens 共享）。若每条请求独立缓存，总 KV 需求按 `4096` 计（每条 `512.0 MB`）；若通过前缀树仅存 1 份共享前缀 + 各请求独有的 `1024` tokens 后缀，边际显存开销逼近把长度调至 `1024` 时的 `128.0 MB/请求`，并发承载力直接提升近 $4\times$。

### 3. PagedAttention 共享机制的两大工程浪费

尽管 PagedAttention 支持通过引用计数与**写时复制**（Copy-on-Write，CoW）在同一请求的并行采样（Parallel Sampling）或束搜索中共享前缀块，但在真实多用户在线服务中仍暴露出两类显著浪费：

![讲义 Slide 7：PagedAttention 共享中的尾部块写时复制开销——Sample A 与 Sample B 共享前三个完整块，但在末块分叉时必须整体复制已有前缀 Token](assets/slides/lec21-sglang-serving/slide-07.jpg)

1. **块对齐导致的尾部写时复制浪费**：如 Slide 7 所示，Sample A 与 Sample B 共享前缀 `"The future of cloud computing is likely to be characterized by several key trends ..."`，两者仅在最后一个未满物理块（`[key, trends, _, _]`）出现分叉（Sample A 生成 `"that"`，Sample B 生成 `"each"`）。由于 PagedAttention 以固定块为共享与写入最小单元，系统只能共享**除最后一个块之外的所有完整块**；末块必须触发 **Copy-on-Write**，把已存在的 `"key"`、`"trends"` 完整复制到新物理块再追加各自的新 Token。当块尺寸 $B$ 较大（如 $B=16$ 或 $32$）或大量多分支结构化程序在非块边界处分叉时，会产生大量冗余显存拷贝与存储副本。
2. **请求结束即释放，缺乏跨请求、跨轮次的持久化前缀复用**：基础 PagedAttention 仅关注活跃运行请求之间的显存映射，一旦请求生成完毕，其物理 KV 块立即被回收释放。这意味着多轮对话的下一轮、多用户共享同一系统提示词、Agent 多步工具调用、以及不同批次的 Few-Shot 示例均无法自动复用此前已经算好的 KV Cache，被迫反复执行高代价的 Prefill 重算。

---

## 二、RadixAttention：基于基数树的自动前缀 KV 缓存

为彻底打破上述限制，SGLang 提出 **RadixAttention**（Zheng et al., NeurIPS 2024），核心思想十分直接：**请求结束后不立即销毁其 KV Cache，而是将所有活跃与历史 KV Cache 的显存指针统一组织在一棵基数树中，实现跨请求、任意 Token 边界的自动前缀匹配与按需 LRU 淘汰。**

### 1. 数据结构设计：CPU 基数树 + GPU KV 池解耦

**基数树**（Radix Tree，又称压缩前缀树 / Compact Trie）是一种空间优化的前缀树，它将只有一个子节点的连续链条压缩为单条带标签的边。RadixAttention 将控制面索引与数据面张量严格分离：

- **控制面（驻留 CPU 内存）**：维护完整的 `RadixTree` 结构，占用极小的主机内存，不消耗宝贵的 GPU HBM。
  - **边（Edge）**：代表一段可变长度的 Token 序列（或字符串片段），不再受固定 Block 大小限制。
  - **路径（Path）**：从根节点（Root）到任意节点的整条路径上所有边标签拼接而成的序列，即代表该节点对应的完整前缀。
  - **节点（Node）**：保存指向 GPU 显存中对应**入边（Incoming Edge）**所有 Token 的 KV 物理索引/指针数组，同时记录**引用锁计数**（`lock_ref`，标识当前有多少正在执行的请求依赖此节点）与**最近访问时间戳**（用于 LRU 淘汰）。
- **数据面（驻留 GPU HBM）**：统一的 KV Cache 显存池，存放各层各 Token 的真实 $K, V$ 张量。

![讲义 Slide 10：Radix Tree 管理 KV Cache 架构——CPU 维护压缩前缀树结构，每个节点持有指向 GPU HBM 中该入边对应 KV 张量的显存指针](assets/slides/lec21-sglang-serving/slide-10.jpg)

以 Slide 9–11 中的基数树为例：根节点分出 `"the red fox"` 与 `"you are an assistant."` 两条边；后者进一步分叉出 `"what is"`（其下再分 `"the weather"` 与 `"jellyfish"`）、`"please"` 与 `"translate"`。当新 Prompt `"you are an assistant. translate ..."` 到达时，前缀检索操作从根节点出发沿边逐段匹配：

- **输入**：待执行请求的 Prompt Token 序列 $P = (x_1, x_2, \dots, x_m)$。
- **过程**：利用首 Token 哈希在子节点字典中以 $O(1)$ 定位候选边，逐 Token 比对最长公共前缀并向下推进；若在某条边中途失配，则立即停止。
- **返回**：已命中的前缀长度 `#matched_tokens`（以及对应的 KV 显存索引列表）与最终匹配节点 `matched_node`。整个检索时间复杂度为 $O(|P|)$，且因路径压缩，实际树跳转次数远少于 Token 数，CPU 耗时在微秒级。

### 2. RadixAttention 九步全生命周期推演

下面结合原论文与讲义 Slide 12–19 的完整 9 步演化序列，逐一拆解 RadixAttention 如何统一处理**单轮请求、多轮对话、跨用户共享、节点分裂、LRU 淘汰、Few-Shot 样本以及并行多路生成**这五类典型推理负载：

| 演进阶段（Slide） | 触发事件 / 工作负载类型 | 基数树结构动作 | 关键系统收益与不变量 |
| :--- | :--- | :--- | :--- |
| **Step (1)–(2)**（Slide 12） | 初始空树迎来用户 1 首轮对话：`System + "Hello!" -> "Hi!"` | 从 Root 插入单条压缩边，终点为叶节点 `a` | 请求完成后 `lock_ref` 归零，但 KV 仍驻留 GPU 池中 |
| **Step (3)**（Slide 13） | 用户 1 发送第 2 轮：`User: Solve this problem...` | 命中前缀至节点 `b`（原 `a`），在其下方追加第 2 轮新边 | 第 1 轮历史与 System Prompt 实现 **100% 零重算复用** |
| **Step (4)**（Slide 14） | 用户 2 到来：相同 System Prompt + `"What can you do?"` | 边中途失配，触发 **Node Split**（节点分裂），生成共享内节点，右侧新建叶节点 `d` | **零 GPU 显存拷贝**：仅在 CPU 端切分指针数组并调整父子指针 |
| **Step (5)**（Slide 15） | 用户 2 继续第 2 轮：`"Write a story..."`，触发显存上限 | **LRU 淘汰**：驱逐最久未使用的非锁定叶节点 `c`（用户 1 第 2 轮） | 保留用户 1 仍可能被复用的祖先节点 `"Hello!/Hi!"` |
| **Step (6)**（Slide 16） | 新任务携带 Few-Shot 示例（`Q1/A1/Q2/A2/Q3/A3`） | 无公共前缀，直接在 Root 下新建分支叶节点 `e` | 异构业务流共存于同一棵前缀树，统一竞争显存池 |
| **Step (7)**（Slide 17） | 同批并发到达多个共享 `Q1..Q2 + Q3:` 前缀的新查询（`What/When/How`） | 在 `"Question 3:"` 处分裂原边 `e`，挂出三个平行叶分支 | 极长 Few-Shot 示例仅算一次 Prefill、仅占一份 GPU KV 显存 |
| **Step (8)**（Slide 18） | 用户 1 回归发第 3 轮（新建叶节点 `i`），再次显存溢出 | 自底向上级联淘汰用户 2 整条陈旧分支（先删叶 `h`，再删变为叶的 `g`） | 淘汰严格满足因果前缀依赖，绝不破坏剩余分支完整性 |
| **Step (9)**（Slide 19） | 对 `Q3: What... Answer 3:` 发起 4 路自洽采样（Self-Consistency） | 在 `Answer 3:` 后分裂出 4 条新解码路径；溢出淘汰叶 `i` 与兄弟叶 `k, l` | 自动保活高频热前缀，无需人工配置缓存键或手动 TTL |

![讲义 Slide 14：Step (4) 节点分裂（Node Split）——新用户仅共享系统提示词时，原边在分叉点自动分裂，仅切分 CPU 指针数组，不触发 GPU 显存拷贝](assets/slides/lec21-sglang-serving/slide-14.jpg)

![讲义 Slide 18：Step (8) 级联 LRU 淘汰——当先前用户会话恢复并产生新 KV 导致显存溢出时，系统自底向上连续驱逐最久未访问的冷分支](assets/slides/lec21-sglang-serving/slide-18.jpg)

<div class="intuition-box">
<div class="box-label">第一性原理剖析 · 为什么节点分裂是零拷贝，且 LRU 必须自底向上从叶节点淘汰？</div>

1. **节点分裂为何零 GPU 拷贝？** 在细粒度 Token 索引（或 1-Token Page）的 KV 池下，一条长度为 $k$ 的边对应的只是一段存储在 CPU 节点中的 GPU 槽位索引列表 `indices[0:k]`。若新请求在偏移量 $p$（$0 < p < k$）处分叉，CPU 只需创建新父节点持有 `indices[0:p]`、将原节点更新为持有 `indices[p:k]` 并挂为子节点即可。GPU HBM 中已计算的 KV 张量字节纹丝不动，彻底规避了 PagedAttention 的末块 CoW 数据搬运。
2. **为何必须自底向上从叶节点淘汰？** 自回归注意力满足严格的因果依赖：子节点对应的 KV 只有在所有祖先节点的 KV 全部存在时才能用于后续解码。如果先淘汰内部祖先节点而保留子节点，子节点在语义上立即失效成为悬空垃圾。因此 RadixAttention 维护一个小顶堆（按 `last_access_time` 排序）仅存放 **`lock_ref == 0` 且当前为叶子节点**的候选集：每次弹出最久未访问的叶节点释放其 GPU 槽位；若释放后其父节点不再有其他子节点且 `lock_ref == 0`，再将父节点压入可淘汰叶节点堆中（正是 Slide 18 中先删 `h`、再删 `g` 的递归过程）。

</div>

<details class="problem-details">
<summary>展开推导：RadixAttention 下的 Prefill 计算量与显存节省定量分析</summary>
<div class="details-body">

设单条请求的输入 Prompt 总长度为 $S$，在基数树中命中的已缓存前缀长度为 $P = h \cdot S$（其中 $h \in [0, 1)$ 为**前缀缓存命中率**），剩余未命中、必须执行 Prefill 计算的后缀长度为 $U = (1 - h) S$。设模型隐藏层维度为 $d$、层数为 $L$。

**1. 线性投影（QKV + Output + FFN）FLOPs 节省**

无前缀缓存时，全量 Prefill 对全部 $S$ 个 Token 执行线性映射，每层计算量约为 $C_{\text{proj}}^{\text{full}} = \alpha S d^2$（对于标准 SwiGLU Transformer，$\alpha \approx 24$）。启用 RadixAttention 后，仅需对未命中的 $U$ 个后缀 Token 计算投影：

$$C_{\text{proj}}^{\text{radix}} = \alpha U d^2 = (1 - h) \, C_{\text{proj}}^{\text{full}}$$

投影计算加速比为：

$$\text{Speedup}_{\text{proj}} = \frac{1}{1 - h}$$

当命中率 $h = 75\%$ 时，线性层 Prefill 计算量直接削减至原来的 $25\%$，理论加速 **$4.0\times$**。

**2. 因果自注意力（Causal Self-Attention）FLOPs 节省**

无前缀缓存时，长度为 $S$ 的因果掩码注意力覆盖下三角区域，查询-键点积与加权求和的浮点运算量为（忽略系数 2 与层数公共因子）：

$$C_{\text{attn}}^{\text{full}} \propto \frac{S^2}{2} \cdot d$$

启用 RadixAttention 后，仅需计算 $U$ 个后缀 Token 作为 Query，去关注前 $P$ 个已缓存前缀 Token（全矩形 $U \times P$）以及后缀内部的下三角区域（$\frac{U^2}{2}$）：

$$C_{\text{attn}}^{\text{radix}} \propto \left(U P + \frac{U^2}{2}\right) d = U \left(P + \frac{U}{2}\right) d$$

将 $P = hS$ 与 $U = (1 - h)S$ 代入上式：

$$U \left(P + \frac{U}{2}\right) = (1 - h)S \cdot \left(hS + \frac{1 - h}{2}S\right) = (1 - h) \cdot \frac{1 + h}{2} S^2 = \frac{1 - h^2}{2} S^2$$

因此，注意力核心计算量的保留比例与加速比分别为：

$$\frac{C_{\text{attn}}^{\text{radix}}}{C_{\text{attn}}^{\text{full}}} = 1 - h^2, \qquad \text{Speedup}_{\text{attn}} = \frac{1}{1 - h^2}$$

**工程结论**：
- 当 $h = 0.75$ 时，$1 - h^2 = 1 - 0.5625 = 0.4375$，长上下文场景下注意力加速比约 $2.29\times$；
- 当 $h = 0.90$（例如多轮长对话或长系统提示词场景）时，线性层加速 **$10\times$**，二次项注意力亦加速 $\frac{1}{1 - 0.81} \approx \mathbf{5.26\times}$，从而显著压低首字延迟（TTFT）。

</div>
</details>

---

## 三、缓存感知调度与多副本负载均衡

仅有被动的前缀树缓存还远远不够：在高并发流量下，**请求进入 GPU 执行的顺序**与**多机集群中请求被路由到的副本节点**，直接决定了热前缀是否会在被复用之前就惨遭驱逐。SGLang 在单节点调度器与多节点路由器两个层面均引入了缓存感知机制。

### 1. SGLang 调度器内部状态机与显存回撤（Retract Decode）

在集成 RadixAttention 后，调度器的第四项职责由普通批组装升级为**维护基数树并按前缀亲和度重排请求**（Slide 21–22）。`get_next_batch_to_run()` 与 `process_batch_result()` 构成了 SGLang 调度器的核心状态机：

1. **Prefill 完成合流**：若上一轮刚执行完一个 Prefill 批次，则将这些请求无缝并入当前活跃的 Decode 批次（`running_batch`）。
2. **新请求准入（`get_new_batch_prefill()`）**：当等待队列非空且显存与批槽位仍有余量时，基于缓存感知优先级从 `waiting_queue` 挑选请求，调用 `addPrefill()` 组建新的 Prefill 批次（优先注入新 Prefill 可尽快释放排队延迟，并防止高价值前缀在等待期间被淘汰）。
3. **Decode 延续与自适应回撤（`update_running_batch()`）**：若本轮无新 Prefill，则推进 Decode 批次，首先调用 `check_decode_mem()` 检查剩余 GPU 显存是否足以支撑当前批次继续增长：
   - **显存充足**：调用 `prepare_for_decode()` 正常步进，并**调低 `new_token_ratio`**（该参数用于估计新准入请求未来将占用的保守显存比例，显存宽松时逐步减小保守冗余以提升并发度）。
   - **显存不足**：触发 **`batch.retract_decode()`**——从正在解码的批次中剥离部分请求，释放其显存锁并将其退回 `prefill_waiting_list` 等待后续重算或续算；同时**调高 `new_token_ratio`**，使后续准入策略更保守，防止系统陷入「激进准入 → OOM 回撤 → 再次激进准入」的震荡死循环。
4. **延迟释放（`process_batch_result()`）**：检查本轮输出是否触发停止条件。当某请求完成时，**仅递减其在基数树上的引用计数（`lock_ref -= 1`），绝不立即物理回收 GPU 显存**；其 KV 块自然转入可复用的缓存态，等待未来前缀命中或显存紧张时的 LRU 淘汰。

### 2. 单机缓存感知调度：最长匹配前缀优先（LPM）

若调度器采用传统的**先来先服务**（FCFS）顺序处理等待队列，当两类不同前缀（如 Prefix A 与 Prefix B）的请求交替到达且总工作集超过 GPU 显存容量时，会发生严重的**缓存抖动**（Cache Thrashing）：执行 B 时逐出 A，紧接着下一个又是 A，结果所有请求全部缓存未命中。

SGLang 定义**前缀缓存命中率**（Cache Hit Rate）为核心优化目标：

$$\text{Hit Rate} = \frac{\#\text{cached tokens}}{\#\text{total prompt tokens}}$$

调度器采用**最长共享前缀优先**（Longest Prefix Match，LPM）策略，在每轮组建 Prefill 批次前，扫描等待队列并按已命中前缀长度降序排序（Slide 23 伪代码，原幻灯片中 `match_prefil` 为 `match_prefix` 笔误）：

```python
def get_next_batch():
    # 1. 在基数树中为等待队列里的每条请求匹配最长已缓存前缀
    for req in waiting_queue:
        req.prefix_length = match_prefix(req, radix_tree_cache)

    # 2. 按匹配前缀长度降序排序（最大化当前驻留 KV 的复用率）
    waiting_queue.sort(key=lambda r: r.prefix_length, reverse=True)

    # 3. 在显存预算约束下贪心装入下一个 Prefill 批次
    next_prefill_batch = []
    for req in waiting_queue:
        if can_run(req):
            next_prefill_batch.append(req)

    return next_prefill_batch
```

<div class="takeaway">

**调度直觉与饥饿防护**：LPM 调度相当于对基数树做**深度优先遍历**（DFS）式的请求聚合——所有共享同一热前缀的请求被连续打包执行，趁该前缀还热在 HBM 中一次性榨干其复用价值，然后再切换到下一分支，避免反复换入换出。在生产部署中，为防止零命中短请求在持续高压下无限期饥饿（Starvation），工程上通常会配合等待时间老化权重（Aging）或队列长度阈值回退机制。

</div>

### 3. 多副本缓存感知负载均衡（Cache-Aware Load Balancer）

当单机算力无法承载高并发、需要以**数据并行**（Data Parallelism，多副本独立部署相同模型权重与各自本地 KV Cache）横向扩展至 $W$ 个 Worker 节点时，传统的路由策略会瞬间击穿 RadixAttention 的缓存收益。

- **轮询路由的失效（SGLang v0.3 · Round Robin Router）**：如 Slide 24 所示，面对交错到达的 `Prefix 1` 与 `Prefix 2` 请求，无状态的轮询路由器将它们均匀打散到所有 Worker。每个 Worker 不得不同时缓存 `Prefix 1` 与 `Prefix 2`，导致 $W$ 个节点重复存储完全相同的热前缀，全集群有效去重缓存容量退化为单节点容量 $C$，实测缓存命中率暴跌至 **~20%**。
- **缓存感知路由（SGLang v0.4 · Cache-Aware Router）**：如 Slide 25 所示，路由器在前端为每个后端 Worker 维护一棵轻量级的**近似基数树**（Approximate Tree，根据路由历史近似追踪各 Worker 内部的真实树 Actual Tree，无需同步跨网络拉取 Worker 精确元数据）。当新请求到达时：
  1. 在所有 Worker 的近似基数树上并行预测前缀命中率；
  2. 将请求路由至**命中率最高**的 Worker（从而将相同前缀自然聚拢到特定副本子集上，如 Slide 26 中 `Prefix 1 → {Replica 1, Replica 2}`、`Prefix 2 → {Replica 3, Replica 4}`）；
  3. **负载均衡防倾斜**：当集群出现热点前缀（某节点待处理队列远长于最空闲节点，负载不均衡度超过阈值）时，路由器主动将该前缀溢出路由至最空闲的副本，在「高缓存亲和度」与「低排队延迟」之间实现动态平衡。

![讲义 Slide 25：SGLang v0.4 缓存感知数据并行路由——路由器维护每个 Worker 的近似前缀树以预测命中率，将共享前缀聚拢到同一副本，使命中率从 20% 跃升至 75%](assets/slides/lec21-sglang-serving/slide-25.jpg)

![讲义 Slide 26：多副本缓存感知负载均衡实测收益——Prefix 1/2 分别亲和至不同副本组，吞吐量由 82,665 token/s 翻倍至 158,596 token/s](assets/slides/lec21-sglang-serving/slide-26.jpg)

| 负载均衡策略 | 集群吞吐量（token/s） | 相对吞吐加速 | 前缀缓存命中率 | 集群有效去重 KV 容量 |
| :--- | :---: | :---: | :---: | :---: |
| **Round Robin**（SGLang v0.3） | `82,665` | `1.00×` | `20%` | $\approx C$（各副本高度冗余） |
| **Cache-Aware Load Balancer**（SGLang v0.4） | **`158,596`** | **`1.92×`（+91.9%）** | **`75%`（+55 pp）** | 逼近 $W \cdot C$（前缀空间分区） |

<details class="problem-details">
<summary>展开推导：为什么缓存感知路由能将集群有效缓存容量放大 W 倍？</summary>
<div class="details-body">

假设多副本集群共有 $W$ 个同构 Worker 节点，每个节点的 GPU KV Cache 容量为 $C$（单位：Token）。设线上活跃的不同系统前缀/文档前缀工作集总大小为 $V$（且单个热点前缀远小于 $C$）。

1. **轮询路由（Round Robin）**：每条前缀的请求以等概率 $1/W$ 落入任意 Worker。只要某个前缀在 LRU 窗口内的请求数显著大于 $W$，所有 $W$ 个 Worker 都会各自独立缓存一份该前缀的副本。因此，每个 Worker 上看到的去重前缀流大小仍为 $V$，全集群能完整容纳而不发生抖动的最大工作集仅为：
   $$V_{\max}^{\text{RR}} \approx C$$
   当 $V > C$ 时（例如 $V = 4C$），每个 Worker 的缓存命中率受限于 $C / V \approx 25\%$（与实测 $20\%$ 高度吻合）。
2. **缓存感知路由（Cache-Aware Routing）**：路由器依据前缀哈希/近似树将 $V$ 的前缀空间近似划分为 $W$ 个互不相交的子集 $V_1, V_2, \dots, V_W$（每个子集大小约 $V / W$），分别亲和到对应的 Worker。只要 $\frac{V}{W} \le C$，即：
   $$V_{\max}^{\text{CA}} \approx W \cdot C$$
   全集群即可无抖动地把整个工作集常驻在 HBM 中。对于需要跨副本扩容的超高流量单前缀（如 Slide 26 中 `Prefix 1` 分配给 2 个副本），假设其占用 $k$ 个副本，则仅产生 $k$ 倍而非 $W$ 倍复制，实现**缓存容量与计算负载的联合最优折中**。

</div>
</details>

---

## 四、零开销异步调度（Zero-Overhead Scheduler）

随着硬件算力演进（如 NVIDIA H100）以及中小参数量高性能模型（如 Llama 3.2 3B）和投机解码的普及，单次 Decode 迭代在 GPU 上的纯计算时间已被压缩至仅数毫秒。此时，传统同步架构中 **CPU 调度器自身的开销** 反客为主，成为制约吞吐的头号瓶颈。

### 1. 阻塞式调度的 GPU 空转气泡

回顾阻塞式主循环的每一步：CPU 必须依次完成接收新请求、处理上一轮 Worker 返回结果、检查停止条件、执行基数树前缀匹配与重排、以及为下一批次分配内存，然后才能向 GPU 提交核函数；接着 CPU 又阻塞等待 GPU 算完并把采样 Token 拷贝回主机内存。如 Slide 28 所示，CPU 与 GPU 在时间轴上呈严格**串行交替**状态，GPU 在每个迭代间隙都暴露出明显的空转气泡（Bubble）。

<div class="formula-card">
<div class="box-label">定量模型 · 阻塞调度 vs. 重叠调度的 GPU 利用率与加速上限</div>

设单次迭代中 CPU 调度耗时为 $T_{\text{CPU}}$，GPU 模型前向计算耗时为 $T_{\text{GPU}}$：

- **阻塞式调度（Blocking Scheduler）**：每步周期为 $T_{\text{CPU}} + T_{\text{GPU}}$，GPU 有效计算占比为：
  $$U_{\text{block}} = \frac{T_{\text{GPU}}}{T_{\text{CPU}} + T_{\text{GPU}}}$$
- **重叠式调度（Overlapped Scheduler）**：CPU 准备第 $t+1$ 步批次与 GPU 执行第 $t$ 步前向完全并行，每步周期缩减为 $\max(T_{\text{CPU}}, T_{\text{GPU}})$，GPU 有效计算占比提升至：
  $$U_{\text{overlap}} = \frac{T_{\text{GPU}}}{\max(T_{\text{CPU}}, T_{\text{GPU}})}$$

只要满足 $T_{\text{CPU}} \le T_{\text{GPU}}$，CPU 调度开销将被**100% 隐藏**（$U_{\text{overlap}} = 100\%$），相对阻塞调度的理论吞吐加速比为：

$$\text{Speedup}_{\text{overlap}} = \frac{T_{\text{CPU}} + T_{\text{GPU}}}{\max(T_{\text{CPU}}, T_{\text{GPU}})} = 1 + \frac{T_{\text{CPU}}}{T_{\text{GPU}}} \quad (T_{\text{CPU}} \le T_{\text{GPU}})$$

**物理推论**：当模型较小、算力较强（例如 H100 上运行 Llama 3.2 3B）时，$T_{\text{GPU}}$ 极短，导致比值 $T_{\text{CPU}} / T_{\text{GPU}}$ 显著增大（常达 $0.25$–$0.50$），消除 CPU 阻塞带来的端到端吞吐增益最为可观。

</div>

### 2. 打破数据依赖的两大核心机制

为何 CPU 不能直接提前把第 $t+1$ 步的批次准备好？核心障碍在于**跨步数据依赖**：CPU 必须先拿到第 $t$ 步 GPU 采样出的 Token ID，才能执行**停止条件检查**（是否生成了 `[EOS]` 或达到长度上限），从而确定哪些请求要从第 $t+1$ 步的运行批次中移除。

借鉴 *NanoFlow*（Kan Zhu et al.）与现代异步执行思想，SGLang 通过两项关键技术彻底解耦 CPU 与 GPU（Slide 29）：

1. **将停止条件检查延后一步（Delayed Stop Condition Check）**：在 GPU 正在计算第 $t$ 步的同时，CPU **乐观假设**当前批次的所有请求在第 $t$ 步都不会结束，直接提前准备第 $t+1$ 步的元数据、分配下一槽位 KV 指针并向 GPU 发射第 $t+1$ 步核函数；待第 $t$ 步结果异步回传后，再由 CPU 补检停止条件并流式输出。若某条请求实际在第 $t$ 步就已命中 `[EOS]`，仅会在第 $t+1$ 步多算 **1 个冗余 Token**（随后丢弃并释放其引用）。相比整条回复动辄上百个 Token，1 个 Token 的计算浪费不足 $1\%$，却彻底消除了每步必发的同步阻塞墙。
2. **基于 CUDA Events 与 Streams 的细粒度异步同步**：使用独立的拷贝流与计算流配合轻量级设备端 `CUDA Event` 传递张量就绪信号（例如将第 $t$ 步刚采样出的输出 Token 直接在 GPU 显存内原地填入第 $t+1$ 步的输入缓冲区 `input_ids`，无需经由 CPU 往返中转），仅在 CPU 领先 GPU 超过一步时通过信号量短暂挂起（`sem_wait`），杜绝昂贵的全局 `cudaDeviceSynchronize()`。

![讲义 Slide 29：CPU 调度器与 GPU Worker 重叠流水线——通过延迟停止条件检查与 CUDA Event/Stream 同步，消除步间空转气泡](assets/slides/lec21-sglang-serving/slide-29.jpg)

### 3. Nsight Systems 实测剖析与 H100 吞吐基准

在启用零开销调度后，NVIDIA Nsight Systems 真实火焰图（Slide 30）直观验证了流水线饱和度：

- **GPU 硬件时间线（`CUDA HW`）**：连续多个迭代（`+250ms` 至 `+280ms`）之间几乎不存在任何空闲缝隙，**核函数执行时间占比高达 99.8%（`99.8% Kernels`）**，显存拷贝仅占 **0.2%（`0.2% Memory`）**。
- **CPU 线程时间线（`Threads`）**：主调度线程快速完成下一轮元数据发射后大部分时间安静休眠在 `sem_wait` 等待事件通知，证明控制面已完全不再是关键路径瓶颈。

![讲义 Slide 30：零开销 CPU 调度的 Nsight Systems 剖析结果——GPU 侧核函数时间占比达 99.8%，跨批次无缝衔接](assets/slides/lec21-sglang-serving/slide-30.jpg)

在 NVIDIA H100 上的 **Llama 3.2 3B 输出吞吐基准测试**（Slide 31）中：
- **SOTA OSS Baseline**：约 **4,150 token/s**；
- **SGLang v0.3**：约 **4,900 token/s**；
- **SGLang v0.4（集成零开销调度器）**：约 **5,500 token/s**，较 SOTA 开源基线实现 **1.3× 端到端吞吐加速**。

![讲义 Slide 31：Llama 3.2 3B 在 H100 上的吞吐对比——引入调度器与 Worker 重叠后，SGLang v0.4 相比 SOTA 开源基线提速 1.3×](assets/slides/lec21-sglang-serving/slide-31.jpg)

---

## 五、SGLang 14 步端到端执行流与生产级生态特性

### 1. 三大子系统与 14 步完整数据流

将前述所有组件串联起来，Slide 32 展示了 SGLang 从 HTTP 请求进入到底层注意力核执行、再到流式文本回传的完整 **14 步端到端架构**：

![讲义 Slide 32：SGLang 完整 14 步执行流——清晰划分为 Server Components、Scheduler 与 Model Components 三大异步解耦进程域](assets/slides/lec21-sglang-serving/slide-32.jpg)

```text
[Server Components]                   [Scheduler]                       [Model Components]
User Client ──(1)──▶ FastAPI Server
                         │ (2)
                         ▼
                  TokenizerManager ──(3)──▶ process_input_requests
                         ▲                         │ (4)
                         │ (12)                    ▼
                 DetokenizerManager         get_next_batch_to_run
                         ▲                         │ (5)
                         │                         ▼
                         │                     run_batch ───────(6)────▶ TpModelWorker
                         │                                                    │ (7)
                         │                                                    ▼
                         │                                               ModelRunner
                         │                                                    │ (8)
                         │                                                    ▼
                         │                                                  Model
                         │                                                    │ (9)
                         │                                                    ▼
                         └───(11)─── process_batch_result ◀────(10)──── AttentionBackend

回传路径：DetokenizerManager ──(12)──▶ TokenizerManager ──(13)──▶ FastAPI Server ──(14)──▶ User Client
```

三大进程域的职责边界高度清晰（通常通过 ZeroMQ / 共享内存 IPC 异步解耦，防止 Python GIL 阻塞 GPU 发射）：

| 子系统域 | 核心组件 | 对应步骤与工程职责 |
| :--- | :--- | :--- |
| **Server Components**（前端服务层） | `User Client` → `FastAPI Server` → `TokenizerManager` / `DetokenizerManager` | **步骤 1–3**：接收 HTTP/OpenAI API 请求并完成异步分词；**步骤 12–14**：增量反分词（支持 UTF-8 多字节流式拼接）并通过 SSE 流式推回客户端 |
| **Scheduler**（调度与缓存控制层） | `process_input_requests` → `get_next_batch_to_run` → `run_batch` → `process_batch_result` | **步骤 4–6**：维护基数树、执行 LPM 排序、显存准入/回撤与零开销批次发射；**步骤 10–11**：异步回收采样 Token、延迟判定停止条件并递减 KV 锁计数 |
| **Model Components**（张量计算执行层） | `TpModelWorker` → `ModelRunner` → `Model` → `AttentionBackend` | **步骤 7–9**：执行张量并行（TP）协同、CUDA Graph 捕获/重放、Transformer 层前向，并调用 FlashInfer / FlashAttention / Triton 等底层注意力后端读写非连续 KV 池 |

### 2. 现代生产级 LLM 服务器的四大扩展特性

除 RadixAttention、缓存感知路由与零开销调度外，现代 SGLang 推理引擎还原生集成了四项关键生产特性（Slide 33），与课程其他章节形成完整技术拼图：

1. **投机解码（Speculative Decoding · `SpecForge`）**：结合小草稿模型（或 EAGLE / Medusa 预测头）单步提出多 Token 候选树，主模型一次性并行验证，在严格无损输出分布的前提下成倍降低单请求 Decode 延迟（数学推导见 [Lecture 07 · 自回归生成与投机解码](../lec07-decoding/)）；树状候选验证可天然复用 RadixAttention 的树前缀管理机制。
2. **高效结构化约束解码（Constrained Decoding · `XGrammar`）**：针对 JSON Schema、正则表达式与上下文无关文法（CFG）输出需求，传统方法在解码每一步扫描全词表构造合法 Token 掩码，CPU 开销高达数十毫秒。`XGrammar` 将词表按状态划分为「上下文无关 Token」（离线预编译位掩码）与极少量「上下文相关 Token」（运行时增量校验），并配合语法状态机跳过确定性片段（Jump-Forward Decoding），将约束掩码开销压低至微秒级，与零开销调度无缝重叠。
3. **大规模专家并行通信（Expert Parallelism · `DeepEP`）**：针对 DeepSeek-V3 等超大规模细粒度 MoE 模型，提供面向 NVLink（节点内）与 RDMA（节点间）高度优化的低延迟 / 高吞吐 All-to-All Dispatch 与 Combine 通信核，并与计算流深度重叠（MoE 架构基础见 [Lecture 14 · MoE 混合专家系统](../lec14-moe/)）。
4. **模型专用架构优化（`MLA` — Multi-Head Latent Attention）**：原生支持 DeepSeek 系列引入的多头潜在注意力，通过低秩压缩潜在向量 $c_t^{KV}$ 将单 Token KV Cache 占用压减超过 90%，并在推理期利用矩阵结合律将解压矩阵吸收到权重中，使 RadixAttention 的同一 HBM 池可驻留高出数倍量级的历史前缀（架构推导见 [Lecture 05 · 大语言模型架构](../lec05-llm-architecture/)）。

---

## 六、全讲核心脉络与工程自测

<div class="takeaway">

**LLM Serving 核心技术演进闭环（Slide 34）**：
1. **基础请求调度器（Basic LLM Request Scheduler）**：构建「收请求 → 组装批次 → 执行前向 → 处理输出与停止条件」的在线服务闭环。
2. **连续批处理（Continuous Batching）**：打破静态批处理的尾部等待，在迭代级别动态插拔不同长度请求。
3. **PagedAttention（SOSP 2023）**：以块表映射非连续物理块，消除 60%–80% 显存碎片，但受限于固定块对齐 CoW 与请求结束即释放机制。
4. **RadixAttention + 缓存感知调度与路由 + 零开销重叠（SGLang, NeurIPS 2024）**：以 CPU 基数树实现零拷贝分裂、跨请求/跨轮次自动前缀复用与自底向上 LRU 淘汰；单机以 LPM 最大化命中率，多机以近似前缀树路由将命中率从 `20%` 推升至 `75%`（吞吐 `1.92×`）；通过延迟停止检查与 CUDA Event 重叠将 GPU 核函数占比推至 `99.8%`（Llama 3.2 3B 吞吐 `1.3×`）。

</div>

### 工程自测题（Quiz）

<details class="problem-details">
<summary>自测 1：如果一条长度为 1000 Token 的 Prompt 在基数树中命中了前 600 个 Token，但分叉点恰好落在一条 800-Token 边的中间位置，系统是否需要在 GPU 上拷贝那 600 个 Token 的 KV Cache？为什么？</summary>
<div class="details-body">

**不需要任何 GPU 显存拷贝。**

- RadixTree 完全驻留在 CPU 内存中，边对应的节点保存的是指向 GPU KV 显存池的索引数组 `indices[0:800]`。
- 在第 600 个 Token 处执行 **Node Split** 时，CPU 仅新建一个父节点持有切片 `indices[0:600]`，并将原节点截断为 `indices[600:800]` 作为子节点挂在下方，同时把新请求剩余 400 个 Token 分配的新 GPU 槽位挂成另一条兄弟边。
- 整个分裂过程仅修改 CPU 侧元数据指针，GPU HBM 中的前 600 个 Token 的 KV 数据原地保持不变，实现了真正的**零拷贝任意边界前缀共享**。

</div>
</details>

<details class="problem-details">
<summary>自测 2：在 SGLang 调度器中，当 Decode 阶段发生显存不足触发 batch.retract_decode() 时，为什么必须同步调高 new_token_ratio？</summary>
<div class="details-body">

- `new_token_ratio` 是调度器在 `get_new_batch_prefill()` 准入新请求时，用来预估「每个在途请求在完成前还会新生成多少 Token」的保守安全系数。
- 当 `check_decode_mem()` 失败并被迫回撤（Retract）运行中的 Decode 请求时，说明此前对未来显存增长的估计过于乐观——准入了过多并发请求，导致它们在解码生长过程中撑爆了 HBM。
- 若不立即调高 `new_token_ratio`，下一轮退回等待队列的请求又会被过于乐观的准入检查重新放进批次，引发反复「准入 → 算到一半显存不足 → 回撤重算」的活锁抖动（Thrashing）。通过自适应调高 `new_token_ratio` 收紧准入门槛，待显存压力缓解后再随 `prepare_for_decode()` 逐步回调，可使系统快速收敛到稳定的最大安全并发度。

</div>
</details>

<details class="problem-details">
<summary>自测 3：在零开销异步调度中，假设单次 CPU 调度耗时为 1.2 ms，某大模型在 H100 上单步 Decode 耗时为 12 ms，而某 3B 小模型单步 Decode 耗时为 3.6 ms。分别计算两种场景开启重叠调度后的理论吞吐加速比，并说明重叠调度对哪类模型收益更大。</summary>
<div class="details-body">

由重叠调度吞吐公式 $\text{Speedup} = \frac{T_{\text{CPU}} + T_{\text{GPU}}}{\max(T_{\text{CPU}}, T_{\text{GPU}})}$：

1. **大模型场景**（$T_{\text{CPU}} = 1.2\text{ ms},\; T_{\text{GPU}} = 12.0\text{ ms}$）：
   $$\text{Speedup}_{\text{large}} = \frac{1.2 + 12.0}{\max(1.2, 12.0)} = \frac{13.2}{12.0} = 1.10\times \quad (+10\%)$$
2. **3B 小模型场景**（$T_{\text{CPU}} = 1.2\text{ ms},\; T_{\text{GPU}} = 3.6\text{ ms}$）：
   $$\text{Speedup}_{\text{small}} = \frac{1.2 + 3.6}{\max(1.2, 3.6)} = \frac{4.8}{3.6} = 1.33\times \quad (+33.3\%)$$

**结论**：单步 GPU 执行时间越短（小模型、高张量并行度、FP8/FP4 量化、高速硬件如 H100/B200），CPU 调度在阻塞周期中的占比 $T_{\text{CPU}} / (T_{\text{CPU}} + T_{\text{GPU}})$ 越大，零开销异步调度带来的端到端吞吐收益越显著（这正对应 Slide 31 中 Llama 3.2 3B 在 H100 上取得 `1.3×` 加速的物理原因）。

</div>
</details>

<details class="problem-details">
<summary>自测 4：在多副本数据并行部署中，如果路由器始终严格按「近似前缀树命中率最高」路由而完全不做负载均衡保护，会出现什么线上故障？应如何解决？</summary>
<div class="details-body">

- **潜在故障（热点副本过载）**：若线上突发大量请求共享同一个超热系统前缀（例如某热门 Agent 模板占全站流量的 80%），纯最大命中率路由会把这 80% 的流量全部砸向缓存了该前缀的单个 Replica，导致该 Replica 队列爆满、TTFT/TPOT 急剧恶化，而其余 Replica 算力大量闲置。
- **工程解法（双模式自适应切换）**：SGLang Cache-Aware Router 持续监控各 Worker 的运行负载（待处理请求数 / Token 数）。当集群负载相对均衡（$\text{max\_load} / \text{min\_load}$ 低于设定阈值）时，优先走**缓存亲和模式**（最大化命中率）；一旦检测到负载倾斜超限，自动切换至**最短队列优先模式**，将溢出流量分散到最空闲的 Replica（类似 Slide 26 中 `Prefix 1` 同时在 `Replica 1` 与 `Replica 2` 上形成热副本组），在轻微增加前缀副本数的代价下彻底消除尾延迟尖峰。

</div>
</details>
