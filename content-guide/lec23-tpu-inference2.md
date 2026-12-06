<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 连续混合批处理与帕累托基准</div>
    <p>解析 Mixed-Mode Chunked Prefill 调度硬边界 <code>max_batched_tokens = 8,192</code>、<code>8K/1K</code> 与 <code>1K/8K</code> 负载非对称性，以及 Qwen 3.5 397B 在 TPU v7x 上的帕累托吞吐实测。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · 分页 KV Cache 与 Ragged Page Attention</div>
    <p>精确核算 Qwen 3.5 FP8 KV 显存账本，剖析 vLLM 调度面与 TPURunner 静态防重编译设计，贯通 RPA 异步双缓冲解码与 SMEM 预编译的 BatchedRPA 多通道并发。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · 分布式 MoE 异构核与 Conv1D+GDN 融合</div>
    <p>深挖 SparseCore <code>pl.Indirect</code> 聚拢/归约、TensorCore <code>GMM v2</code> 不规则分块、低并发权重流式解码，以及四序列并行批处理的 Conv1D + Gated DeltaNet 片上融合。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · AgentX 负载与 GLM 5.2 稀疏注意力全栈</div>
    <p>拆解单/多智能体编码负载特征，逐层追踪 TC+SC 跨核流水线（<code>StreamIdxTC</code> + 4 轮基数排序 <code>sc_topk</code>）、<code>sc_csa_gather</code> 128 通道打包、<code>MLA-sparsecore</code> 与分布式上下文并行（DCP）。</p>
  </div>
</div>

本讲承接 [Lecture 22 · TPU 上的 LLM 推理优化（上）](../lec22-tpu-inference1/)，继续由 Google CoreML Frameworks 团队的 **Srinath Mandalapu** 主讲，从 TPU Ironwood（v7x）硬件架构与并行切分进入**生产级核心内核实现与智能体（AgentX）长上下文推理全栈**。前半程围绕 **Qwen 3.5 397B-A17B** 混合架构（15 层 Gated Attention + 45 层 Gated DeltaNet + 512 专家 Top-10 MoE），逐一拆解连续混合批处理调度、Ragged Page Attention（RPA / BatchedRPA）、SparseCore + TensorCore 协同 MoE 以及 Fused Conv1D + GDN 内核；后半程聚焦 **GLM 5.2** 在真实智能体编码工作负载下的两阶段稀疏注意力全栈（TopK Indexer + SparseMLA）与分布式上下文并行（DCP）。前置 TPU 硬件与 Pallas 编程基础见 [Lecture 10 · JAX、XLA 与 TPU](../lec10-jax-xla-tpu/) 与 [Lecture 11 · Pallas 与 Splash Attention](../lec11-pallas-splash-attention/)，GPU 侧对照见 [Lecture 20 · PagedAttention / vLLM](../lec20-pagedattention/) 与 [Lecture 24 · Prefill-Decode 分离架构](../lec24-disaggregated-pd/)。

---

## 一、连续混合批处理调度与吞吐–延迟帕累托基准

### 1.1 Mixed-Mode Execution 与硬调度边界

在单步推理执行中，**Prefill**（预填充，处理大量输入 Token，典型计算受限）与 **Decode**（自回归解码，每条序列仅生成 1 个 Token，典型访存带宽受限）具有互补的硬件资源画像。若将两者隔离在独立批次中串行执行，Decode 批次会让 TPU 的矩阵乘法单元（MXU）严重空转，而长 Prefill 批次则会阻塞等待生成的在线用户。

生产级 vLLM + TorchTPU 推理引擎采用 **混合模式执行**（Mixed-Mode Execution）与 **连续批处理**（Continuous Batching）：

1. **零空闲气泡**（Zero Idle Bubbles）：任意序列一旦生成终止符（EOS）即刻退出执行槽位，新到达请求在下一个迭代步立即接管空闲槽位，彻底消除静态批处理的尾部等待气泡。
2. **单步混合打包**（Mixed-Mode Packing）：调度器不再隔离 Prefill 与 Decode，而是在同一个执行步内将正在进行的解码 Token 与切分后的预填充块（Chunked Prefill）打包进同一个前向批次，用 Prefill 的高算术强度填满 Decode 留下的 MXU 算力空隙。
3. **硬调度边界**（Hard Scheduler Boundary，典型配置 `max_batched_tokens = 8,192`）：

<div class="formula-card">
<div class="box-label">混合模式调度预算约束与双优先级分配法则</div>

在每个调度迭代步中，活跃解码 Token 数与本步切入的预填充块 Token 数之和必须严格满足静态编译上限：

$$\sum_{i \in \mathcal{D}_{\text{active}}} 1 \;+\; \sum_{j \in \mathcal{P}_{\text{chunked}}} c_j \;\le\; B_{\max} = 8{,}192$$

其中 $|\mathcal{D}_{\text{active}}|$ 为当前活跃 Decode 序列数，$c_j$ 为第 $j$ 条等待 Prefill 序列本步分配的 Token 切片长度。调度器按严格的两级优先级填充该预算：

- **优先级 1（保延迟）**：优先将所有活跃请求的 **单 Token Decode** 全部纳入当前步，保证每条在线流的逐 Token 生成延迟（TPOT）不被长 Prompt 阻塞；
- **优先级 2（榨算力）**：将剩余 Token 预算 $B_{\text{rem}} = B_{\max} - |\mathcal{D}_{\text{active}}|$ 切分为若干个 **Chunked Prefill 块**，使单步总 Token 数逼近 `8,192`，持续打满 TPU TensorCore 的 MXU 阵列。

</div>

{% details 展开推演：8,192 预算下不同并发度对 Decode 延迟与算术强度的影响 %}

假设当前在线并发解码流数按阶梯扫描 $|\mathcal{D}_{\text{active}}| \in \{64, 128, 256, 512\}$，硬件为 TPU Ironwood（单芯片 FP8 峰值算力 $4{,}614\text{ TFLOP/s}$，HBM 带宽 $7{,}380\text{ GB/s}$，对应 FP8 屋顶线算术强度拐点为 $\text{AI}_{\text{FP8}} = \frac{4614 \times 10^{12}}{7380 \times 10^9} \approx \mathbf{625.2\text{ FLOPs/Byte}}$）：

- **纯 Decode 场景**：对 FP8 权重（1 Byte/参数）执行一次全连接投影，每个活跃 Token 对每字节权重贡献 $2\text{ FLOPs}$，因此批量大小 $B$ 对应的线性层算术强度近似为 $\text{AI}(B) \approx 2B\text{ FLOPs/Byte}$。当并发流 $B = 64$ 时，$\text{AI} \approx 128 \ll 625.2$，MXU 利用率不足 21%；即便升至 $B = 256$，$\text{AI} \approx 512$ 仍未跨过 FP8 计算受限拐点。
- **叠加 Chunked Prefill 后**：在 $|\mathcal{D}_{\text{active}}| = 256$ 时，调度器仍有 $B_{\text{rem}} = 8{,}192 - 256 = 7{,}936$ 个 Token 预算可供 Prefill 切片填入。此时所有线性层（QKV 投影、Output 投影、MoE 路由与专家投影）统一按总批大小 $8{,}192$ 执行，算术强度跃升至理论峰值上限区域，将读取一遍权重的高昂 HBM 带宽开销摊薄到 $8{,}192$ 个 Token 上，而每个 Decode 用户仅承受单步微小的计算增量。

{% enddetails %}

### 1.2 吞吐–交互性帕累托前沿与非对称负载画像

评估大模型推理系统不能只看单一吞吐或单一延迟，必须在 **帕累托前沿**（Pareto Frontier）上同时衡量两个正交目标：

- **系统效率**（System Efficiency）：芯片级聚合吞吐量（$\text{Tokens / Chip / Sec}$），决定单位算力的推理成本；
- **用户体验**（User Experience / Interactivity）：单条并发流的生成速率（$\text{Tokens / Sec / User}$，即 $1 / \text{TPOT}$），目标是在维持亚秒级响应与流畅交互速率的前提下，最大化芯片上的 Token 密度。

为了全面暴露调度器、KV 分页和芯片核心在不同瓶颈区的真实行为，标准基准测试采用两类 **非对称负载画像**（Workload Asymmetry Profiles）与四级 **并发缩放阶梯**（Concurrency Scaling Ladder）：

| 负载画像 | 输入 / 输出长度 | 主导瓶颈维度 | 压测暴露的核心系统机制 |
| :--- | :--- | :--- | :--- |
| **重输入型（8K / 1K）** | 8K Prefill / 1K Decode | **计算受限**（Compute-Bound） | 检验 Chunked Prefill 切片调度、MXU 矩阵算力饱和度与 Prefill/Decode 混合打包效率 |
| **重输出型（1K / 8K）** | 1K Prefill / 8K Decode | **显存带宽受限**（MBU-Bound） | 检验高并发 Decode 下的 HBM 带宽利用率、权重/KV 读取开销与低算术强度核函数 |
| **并发缩放阶梯** | `64 → 128 → 256 → 512` 并发流 | 显存容量与核心饱和拐点 | 逐步拉高并发流数，暴露 KV 分页碎片、块表开销以及芯片算力/带宽达到饱和的临界并发点 |

在 **Qwen 3.5 397B（FP8 精度，8K Prefill / 1K Decode）** 基准测试（[SemiAnalysis InferenceX TPU 评测](https://inferencex.semianalysis.com/blog/tpu-inferencex-full-steam)）中，将聚合吞吐量对用户交互速率绘制帕累托曲线，结果显示：**运行 vLLM 的 TPU v7x（Ironwood）峰值聚合吞吐突破 9,000 tokens/s/accelerator**，在峰值吞吐上持平甚至超越运行 SGLang 的 **NVIDIA B200 与 B300**，且在从低延迟高交互到高并发高吞吐的整条延迟曲线上均保持强竞争力。

理解 `8K/1K` 与 `1K/8K` 负载非对称性如何改变 Prefill 与 Decode 的算力配比，是连接本讲 **同构节点混合批处理** 与 [Lecture 24 · PD 分离架构](../lec24-disaggregated-pd/) 的关键桥梁。使用下方模拟器直观对比不同输入/输出长度比例下的 Prefill/Decode 资源权重偏移：

<div class="interactive-widget" data-widget="llmsys-pd-disagg"></div>

<div class="intuition-box">
<div class="box-label">动手观察：8K/1K 与 1K/8K 负载的算力天平反转</div>

1. 将 **输入 Prompt 长度** 设为 `8192`、**输出 Decode 长度** 设为 `1024`（对应 `8K/1K` 重输入画像），观察 Prefill 算力占比大幅跃升——此时混合模式调度中 `max_batched_tokens = 8,192` 的绝大部分预算都用于填满 Chunked Prefill；
2. 将滑块反转为 **输入 `1024`**、**输出 `2048`**（趋近 `1K/8K` 重输出画像），观察系统迅速转为 Decode 访存带宽主导，此时降低单步 Decode 的权重与 KV Cache HBM 访存量成为决定帕累托上限的胜负手。

</div>

---

## 二、分页 KV Cache 管理与 Ragged Page Attention（RPA $\to$ BatchedRPA）

### 2.1 KV Cache 显存账本：Qwen 3.5 精确核算

自回归生成每一步都需对全部历史 Token 计算注意力；**KV Cache** 通过缓存历史层的 Key 与 Value 向量，将单步解码复杂度从 $O(N^2)$ 重算降至 $O(N)$ 增量读取。其代价是显存占用随批大小 $B$ 和上下文长度 $L$ 线性膨胀，规模为 $O(B \times L)$。

<div class="formula-card">
<div class="box-label">Qwen 3.5 397B（FP8 精度）KV Cache 显存占用完整推导</div>

Qwen 3.5 共 60 层，其中仅 **25%（15 层）** 采用标准二次方全注意力（Gated Attention），其余 **75%（45 层）** 采用具有 $O(1)$ 恒定状态大小的 Gated DeltaNet 线性注意力（详见第四节）。针对 15 层 Gated Attention（每层 $n_{\text{kv}} = 2$ 个 KV 头，头维度 $d_{\text{head}} = 256$，KV 存储采用 FP8 即 $1\text{ Byte/elem}$）：

1. **单 Token KV 显存占用**：
   $$\text{Bytes/Token} = \underbrace{2}_{\text{K 与 V}} \times \underbrace{15}_{\text{Gated Attn 层数}} \times \underbrace{2}_{n_{\text{kv\_heads}}} \times \underbrace{256}_{d_{\text{head}}} \times \underbrace{1\text{ B}}_{\text{FP8}} = \mathbf{15{,}360\text{ Bytes/token}} = 15\text{ KiB/token}$$
2. **8K 上下文（$L = 8{,}192\text{ tokens}$）单用户序列显存占用**：
   $$\text{Footprint}_{8\text{K}} = 8{,}192 \times 15{,}360\text{ B} = 125{,}829{,}120\text{ B} = \frac{125{,}829{,}120}{1{,}024^2}\text{ MiB} = \mathbf{120\text{ MiB / 序列}}$$
3. **高并发扩展估算**（对应并发阶梯的 512 条流）：
   $$\text{Footprint}_{512 \times 8\text{K}} = 512 \times 120\text{ MiB} = 61{,}440\text{ MiB} = \mathbf{60\text{ GiB}}$$

得益于混合架构仅保留 25% 全注意力层、强 GQA 压缩（32 Q 头共享 2 KV 头，16:1）以及 FP8 KV 存储，单条 8K 序列的 KV Cache 被压低至 `120 MiB`，使得单张 192 GiB HBM 的 TPU Ironwood 芯片（配合模型权重分片）得以轻松承载数百条并发长序列。

</div>

### 2.2 显存碎片根因与 PagedAttention 映射机制

传统连续缓冲管理在 LLM 在线服务中面临四重系统损耗：

1. **固定预分配碎片**（Memory Fragmentation）：因生成长度不可预知，按最大序列长度预留连续显存会在不同长度的并发请求间制造大量未使用的空洞；
2. **共享前缀冗余复制**（Redundant Duplication）：公共 System Prompt、代码库上下文等共享前缀被在每条流中重复存储；
3. **并发度上限受压**（Concurrency Limits）：显存过早耗尽直接截断最大批大小 $B$，导致硬件计算单元闲置；
4. **吞吐下跌与延迟恶化**（Throughput Loss）：有效批大小下降进一步拖累整体 Token 生成速率与排队等待时间。

**PagedAttention**（[Kwon et al., SOSP 2023](https://arxiv.org/abs/2309.06180)）借鉴操作系统虚拟内存分页思想，将连续的逻辑 KV 序列切分为固定大小的物理块（Block / Page），支持**非连续物理存储**、**按需动态分配**与**注意力计算期按块索引抓取**。下图还原了讲义中的逻辑页表到物理块池（编号 `0..11`）的映射实例：

```text
物理 HBM KV 块池（共 12 个固定尺寸物理块，块 10 当前空闲）：
┌────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┬────┐
│  0 │  1 │  2 │  3 │  4 │  5 │  6 │  7 │  8 │  9 │ 10 │ 11 │
│ S0 │ S0 │ S0 │ S2 │ S0 │ S0 │ S0 │ S1 │ S2 │ S3 │空闲│ S3 │
└────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┴────┘

逻辑页表（PageTable）：
  Sequence 0 : page_indices = [0, 1, 2, 4, 5, 6]
  Sequence 1 : page_indices = [7]
  Sequence 2 : page_indices = [3, 8]
  Sequence 3 : page_indices = [9, 11]
```

使用下方交互模拟器调整可用显存、序列长度与 GQA KV 头数，直观观察分页后 KV 显存预算、单页体积、内部碎片率与最大并发批大小之间的定量联动：

<div class="interactive-widget" data-widget="llmsys-kv-paged"></div>

<div class="intuition-box">
<div class="box-label">动手观察：GQA 压缩与上下文长度对并发上限的乘数效应</div>

将 `GQA KV Heads` 从 `16` 调低至 `2`（贴近 Qwen 3.5 的 2 KV 头设计），再把 `平均序列长度` 拉升到 `16384` 与 `32768`，观察：每 16-token 物理块的尾页平均内部碎片仅占总长度的 $\frac{8}{L}$（在 8K 长度下低于 `0.1%`），而降低 KV 头数直接将最大并发请求数线性放大 `8×`。

</div>

### 2.3 控制面与设备面解耦：vLLM Scheduler vs. TPURunner

在 TPU 上运行 vLLM 时，最大工程挑战在于 **XLA 静态形状编译约束**——任何张量维度的动态变化都会触发耗时数秒至数十秒的 XLA 重编译。为此，系统将逻辑块调度与设备物理内存管理严格拆分为两层：

| 维度 | vLLM Central Scheduler（主机侧控制面） | TPURunner / KVCacheManager（TPU 设备物理运行时） |
| :--- | :--- | :--- |
| **容量与内存初始化** | 启动前计算全局块池总数：<br>$\text{num\_blocks} = \lfloor \text{Available TPU HBM} / \text{Bytes per Block} \rfloor$，其中单块字节数由 `block_size × 2 × n_kv_heads × d_head × dtype_bytes`（乘以全注意力层数）决定 | 启动时在 HBM 一次性**静态预分配**整块 KV 张量：<br>`[num_blocks, block_size, n_kv_heads, d_head]` |
| **块表管理与同步** | 维护全局空闲逻辑 Block ID 池（`0` 至 `num_blocks - 1`）；Prefill/Decode 扩展时按需分配，序列遇到 EOS 时**瞬时回收** | 每步向设备同步二维映射张量：<br>`block_table[batch_size, max_blocks] -> [block_id_0, ...]` |
| **防 XLA 重编译机制** | 通过哈希块内 Token 内容实现 **Prefix Caching**，将共享前缀直接指向已存在的物理 Block ID，避免重复分配与计算 | 强制固定静态数组形状 `[max_num_seqs, max_blocks_per_seq]`（例如 `[32, 1024]`），**所有未激活槽位统一填充 `-1`**，彻底消除 XLA 重编译 |
| **物理地址解析** | 仅处理抽象逻辑块号，不感知硬件地址细节 | 内核中按线性步长将逻辑块号翻译为物理 HBM 偏移：<br>$\text{HBM Address} = \text{block\_id} \times \text{block\_stride}$ |

### 2.4 Ragged Page Attention（RPA）：混合批次统一内核

由于单个混合执行步中同时包含长度各异的 Decode 与 Chunked Prefill 序列（形成长度参差不齐的 **Ragged 批次**），且每条序列的历史 KV 分散在非连续物理页中，标准 XLA 算子无法高效执行。TPU 推理栈为此设计了 Pallas 自定义内核 **Ragged Page Attention（RPA）**（详见 [arXiv:2604.15464](https://arxiv.org/abs/2604.15464)）：

1. **统一混合批次处理**（Unified Mixed-Batch Processing）：在同一个内核调用内依次处理批次中的异构序列：
   - **Decode 序列**：仅 1 个查询 Token（`bq_sz = 1`），需关注全部历史 KV 上下文并纳入当前新生成的 1 个 KV Token；
   - **Prefill / Chunked Prefill 序列**：多个查询 Token（`bq_sz > 1`，如 `128`）携带多个新 KV Token，可能从零开始（无历史 KV）或接续已有前缀缓存（带历史 KV）。
2. **二维分块执行**（Block-Tiled Execution）：将输入 Query 与非连续分页 KV 历史切分为离散计算瓦片，典型配置为 `bq_sz ∈ {1, 128}`、`bkv_sz = 512`（或长上下文解码场景下的 `4096`）。
3. **全双缓冲与计算–搬运重叠**（Full Double-Buffering & Compute Overlap）：
   - **异步预取**（Async Prefetch）：TensorCore 在当前分块上计算注意力 $B_o = \text{SM}(b_q b_k^\top) b_v$ 的同时，DMA 引擎在后台异步拉取下一组 `bq` 与经页表间接寻址的非连续 `bkv` 块；
   - **流水写回**（Pipelined Writeback）：在进入后续分块/序列计算的同时，并发地将已完成的注意力输出 $b_o$ 写回 HBM，并将本步新产生的 KV Token 同步插入分页 KV Cache 的目标空槽中。

### 2.5 RPA 单步解码全流程走查：请求 $R_1$ 实例

以讲义中的具体解码请求 **$R_1$** 为例，完整追踪 RPA 内核在单步执行中的分页切块、DMA 重叠与收尾写回：

- **序列规格**：单条 Decode 请求，`bq_sz = 1`（32 个 Q 头、2 个 KV 头，16:1 GQA，$d_{\text{head}} = 256$），查询历史长度为 **9,106 个 Token**；
- **分页映射**：单页容量 `256 tokens/page`，共占用非连续物理页数：
  $$\left\lceil \frac{9{,}106}{256} \right\rceil = \mathbf{36\text{ 页}}\quad\big(\text{前 35 页满载 }35 \times 256 = 8{,}960\text{ tokens，第 36 页已写入 }146\text{ tokens}\big)$$
- **分块流水执行**（取 `bkv_sz = 4,096`，即每次加载 **16 个物理页**）：

| 执行块 | 覆盖历史 Token 范围 | 涉及物理页数 | TensorCore 与异步 DMA 行为 |
| :--- | :--- | :--- | :--- |
| **Chunk 1** | `0 .. 4,095`（4,096 tok） | 16 页 | 计算 Chunk 1 的 $Q K_1^\top \to \text{Online Softmax} \to P_1 V_1$，同时后台 DMA 预取 Chunk 2 的 16 个非连续页 |
| **Chunk 2** | `4,096 .. 8,191`（4,096 tok） | 16 页 | 计算 Chunk 2 并更新运行统计量 $(m, \ell, \tilde{O})$，同时后台预取 Chunk 3 的剩余历史页与新 Token KV |
| **Chunk 3** | `8,192 .. 9,105`（914 tok）+ **New KV** | 4 页 + 新块 | 加载剩余 $9{,}106 - 8{,}192 = 914$ 个历史 Token，并在片上直接并入当前步新生成的 `KV[1, 4, 256]`（其中 `4 = 2 KV heads × (K, V)` 打包维度）完成最终一步注意力与延迟归一化 |
| **重叠收尾**（Overlapped Epilogue） | — | 第 36 页第 147 槽 | 在下一计算周期启动的同时，并发将注意力输出 $B_o$ 流式写回 HBM，并把新 KV Token 持久化插入第 36 个物理页的尾部空槽 |

### 2.6 BatchedRPA：SMEM 预编译调度表与多通道并发

从单步 RPA 的 XProf Trace 中可以清晰发现一个核心硬件瓶颈：**逐序列串行执行单 Token Decode 时，TensorCore 的 MXU 严重欠饱和**。即便将 16 个共享同一 KV 头的 Q 头折叠到行维度，单条序列的 Query 矩阵高度也仅 16 行（远低于 TPU Ironwood 单个 $256 \times 256$ MXU 的硬件阵列高度），且在短历史或小块边界上难以隐藏异步 DMA 延迟。

**BatchedRPA**（Multi-Lane Attention）通过两项关键设计打破单序列串行瓶颈：

1. **多通道槽位并行**（Multi-Lane Parallel Execution）：将逐序列执行替换为每步在多个 **批处理槽位**（如 `Batch 0` 至 `Batch 7`，共 8 条并行通道）上同时发射并执行分块注意力任务，大幅提升单步有效计算密度与 DMA 并发度。
2. **提前编译静态调度表**（Ahead-of-Time `RPASchedule`）：将所有变长序列的全部瓦片任务 $Q_j @ K_k^\top @ V_k$ 预先编译为一张扁平的二维元数据矩阵，并在核函数启动前直接加载进高速标量内存 **SMEM**，彻底消除核内动态条件分支与运行时编排开销。

SMEM 中每个执行步的元数据描述符（Per-Step Metadata Descriptor）包含三类核心字段：

| 描述符类别 | 核心字段名 | 硬件执行职责 |
| :--- | :--- | :--- |
| **序列与瓦片坐标** | `s_idx`, `q_idx`, `k_idx`, `is_last_k` | 标识当前槽位所属序列编号、Query 块号、KV 块号，以及是否为该序列最后一个 KV 块（触发最终归一化与输出写回） |
| **内存与页表指针** | `dma_q`, `dma_kv_cache`, `dma_kv_new` | 精确指示 Query 源偏移与长度、分页 KV Cache 的物理块查找表偏移，以及新 Token KV 的抓取与持久化写回目标地址 |
| **DMA 栅栏字节计数** | `total_wait_q_in`, `total_wait_kv_in`, `total_wait_o_out` | 预先算好本步所有并行通道合计需等待的输入/输出 DMA 传输总字节数，使异步信号量（Semaphore）一次性完成整步同步，避免逐条等待的串行停顿 |

**实例推演（32 条 Decode 请求的 BatchedRPA 调度）**：
- **负载设定**：32 条并发解码序列，每条上下文长度 $L = 4{,}096$，KV 分块尺寸 `bkv_sz = 3,072`；
- **总块任务数**：每条序列需要 $\lceil 4{,}096 / 3{,}072 \rceil = 2$ 个 KV 块（块 0 覆盖 `0..3071`，块 1 覆盖 `3072..4095`），32 条序列合计 $32 \times 2 = \mathbf{64}$ **个块任务**；
- **8 通道并行排程**：硬件配置 8 个并行批处理槽位，全部任务压缩为 $64 / 8 = \mathbf{8}$ **个执行步**；
- **Step 0 快照**：同时装载 **4 条序列 × 2 个 KV 块 = 8 个并行块任务** 并发计算与预取，从 XProf Trace 中可见 DMA 搬运与 MXU/VPU 计算形成紧密重叠的满载流水线。

{% details 展开思考：同一步执行同一序列的 2 个 KV 块时，输出如何合并？ %}

当 `Step 0` 在不同并行通道上同时计算同一序列 $s$ 的 `k_idx = 0`（覆盖前 3,072 个 Token）与 `k_idx = 1`（覆盖后 1,024 个 Token）时，两个分块各自产生局部统计量 $(m_0, \ell_0, \tilde{O}_0)$ 与 $(m_1, \ell_1, \tilde{O}_1)$。借助与 FlashAttention Online Softmax 完全相同的结合律：

$$m = \max(m_0, m_1), \quad \ell = e^{m_0 - m}\ell_0 + e^{m_1 - m}\ell_1, \quad O = \frac{e^{m_0 - m}\tilde{O}_0 + e^{m_1 - m}\tilde{O}_1}{\ell}$$

内核可在片上 VMEM 中直接完成跨块归约（或沿序列槽位顺序累加），既无需将中间注意力矩阵落盘 HBM，又将原本 64 步串行扫描缩短为 8 步 8 通道高密度并发执行。

{% enddetails %}

---

## 三、分布式 MoE 异构加速：SparseCore Gather/Reduce、GMM v2 与低并发权重流式融合

### 3.1 Attention DP $\to$ MoE EP/TP 端到端八阶段执行流

在 [Lecture 22](../lec22-tpu-inference1/) 中已论证，对于 Qwen 3.5（仅 2 个 KV 头、512 个路由专家）在 8 颗 TPU 芯片上的部署，**Attention 采用数据并行（DP=8）** 可彻底消除 KV Cache 跨卡复制与 Attention 层 All-Reduce 通信，而 **MoE 层采用专家并行（EP=8，每卡承载 $512 / 8 = 64$ 个完整专家）** 则最大化本地专家的批次汇聚度。跨层切换时，数据流经如下完整的八阶段管线：

```text
[1] Local Attention Output : (B/N, D)           ← 每卡独立完成本地请求的 Attention（无通信）
              │
              ▼
[2] FP8 All-Gather         : (B, D)             ← 量化为 FP8 后跨 N 芯全收集，ICI 通信量减半
              │
              ▼
[3] Token Permute/Dispatch : (B × k, D)         ← SparseCore Gather 按专家 ID 分组打包本地路由 Token
              │
              ▼
[4] Grouped GEMM Up        : (B × k, H)         ← TensorCore GMM v2 融合 W_13（Gate+Up）与 SiLU/SwiGLU
              │
              ▼
[5] Grouped GEMM Down      : (B × k, D)         ← TensorCore GMM v2 执行 W_2 降维投影
              │
              ▼
[6] Token Unpermute        : (B × k, D)         ← 逆重排还原各 Token 对应的多专家输出
              │
              ▼
[7] Weighted Expert Reduce : (B, D)             ← SparseCore 本地按路由权重加权累加多专家结果
              │
              ▼
[8] Reduce-Scatter         : (B/N, D)           ← 跨芯归约散射（或 All-Reduce）恢复 Attention DP 布局
```

在这条管线中，TPU Ironwood 的异构分工展现得淋漓尽致：**不规则索引搬运与散列归约（步骤 3、6、7）卸载至擅长小粒度随机访存的 SparseCore**，而 **高密度矩阵乘加（步骤 4、5）全部聚焦于 TensorCore MXU**。

### 3.2 Ragged Gather 瓶颈：为什么朴素 JAX Gather 浪费 87.5% 带宽？

以 Qwen 3.5 在 8 颗 TPU 上执行单步混合批次为例，量化拆解步骤 3（Token Permute / Dispatch）的访存瓶颈：

- **全局激活张量**：8 设备 × 每设备 1,024 tokens $\implies$ 全局激活 $X \in \text{bf16}[8{,}192,\; 4{,}096]$；
- **Top-10 路由规模**：每个 Token 激活 10 个专家，全局共计 $8{,}192 \times 10 = \mathbf{81{,}920}$ 个 `(token, expert)` 配对；
- **本地有效占比**：每颗芯片仅托管 512 个专家中的 **64 个**（$64 / 512 = 1/8 = \mathbf{12.5\%}$），按均匀路由期望每卡实际仅需处理约 $10{,}240$ 行。

**朴素 JAX 实现的致命缺陷**：虽然排序后的路由索引 `raw_indices[81920]` 将属于本卡 64 个专家的条目汇聚在一段动态连续区间 `[start, end)` 内，但 **XLA 静态形状编译约束** 迫使编译器为输出分配完整的 `[81920, 4096]` 缓冲区；默认写法 `X[raw_indices]` 会无差别地从 HBM 读取并搬运全部 **81,920 行**，直接浪费 **87.5% 的 HBM 带宽**，单次 Gather 耗时高达 **894 μs**！

{% details 展开核算：894 μs 背后的 HBM 流量账本与理论加速比 %}

对 `bf16`（2 Bytes/elem）张量执行朴素 `X[raw_indices]`（输出形状 `[81920, 4096]`）：

1. **朴素全量读写数据量**：
   - 散列读入 HBM：$81{,}920 \times 4{,}096 \times 2\text{ B} = 671{,}088{,}640\text{ B} \approx \mathbf{640\text{ MiB}}\;(\approx 671.1\text{ MB})$；
   - 写出新缓冲 HBM：同样为 $\mathbf{640\text{ MiB}}$；
   - 往返总 HBM 流量高达 **$1.28\text{ GiB}\;(\approx 1.342\text{ GB})$**。在 `894 μs` 耗时下，有效搬运带宽仅 $\frac{1.342\text{ GB}}{894 \times 10^{-6}\text{ s}} \approx 1.50\text{ TB/s}$（受限于 TensorCore 处理随机行索引的非合并访存惩罚）。
2. **仅读取动态区间 `[start, end)` 的有效数据量**（占比 12.5%，约 $10{,}240$ 行）：
   - 有效读写流量骤降至 $1.342\text{ GB} \times 12.5\% \approx \mathbf{167.8\text{ MB}}$，理论 HBM 流量直接削减 **8 倍**；再叠加 SparseCore 32 子核并发小粒度间接 DMA 通道，实际延迟较朴素 JAX 实现实现数量级压缩。

{% enddetails %}

### 3.3 SparseCore 层次分块、`pl.Indirect` 与 2:1 子字位打包

通过 Pallas 的 `pl.kernel` 将 Ragged Gather 显式映射到 TPU 的 **SparseCore** 子系统，可以彻底绕过静态全量读取：

- **硬件拓扑与片上工作区**：跨越 **2 颗 SparseCore × 16 个向量子核 = 32 个 Vector Subcores** 并行执行；每个子核独享 **512 KiB** 私有片上 VMEM（TileSpmem），全芯片聚合片上暂存达 $32 \times 512\text{ KiB} = \mathbf{16\text{ MiB}}$。
- **两级层次分块**（Hierarchical Workload Tiling）：
  1. **外层宏块**（2,048 索引/块）：将全局 `81,920` 个索引按每块 `2,048` 切分为 40 个宏块（恰好对应 `32 子核 × 64 索引/子核`）。外层循环仅遍历落入动态有效区间 `[start, end)` 的宏块，彻底跳过其余 87.5% 的无效区域。
  2. **内层 `pl.Indirect` 散列 DMA**：每个子核将分配到的 64 个索引按每批 16 行发起并行非连续间接 DMA（`pl.Indirect`），直接从 HBM 将 16 条离散 Token 行拉入私有 VMEM。
  3. **2:1 子字位打包**（Sub-Word Bit Packing）：为严密契合 TPU 硬件原生 32-bit 向量通道对齐，内核采用 **`T(8, 128)(2, 1)`** 物理布局，在每个列步长上将 **16 个逻辑 `bf16` 行打包压缩为 8 个物理 32-bit 字**（$16 \times 16\text{ bit} = 8 \times 32\text{ bit}$），避免半字对齐浪费与额外解包指令。

<div class="intuition-box">
<div class="box-label">XProf Trace 精确核验：以 <code>start = 4096, end = 12288</code> 为例</div>

当本卡活跃区间为 `[4096, 12288)`（有效条目共 $12{,}288 - 4{,}096 = 8{,}192$ 条）时：

- **外层流水线**（Outer Pipeline）：仅执行 $8{,}192 / 2{,}048 = \mathbf{4}$ **次迭代**（跳过全部 40 块中的另外 36 个空块！）；
- **内层流水线**（Inner Pipeline）：单子核每轮负责 64 行 × 4,096 列，拆分为行向 $64 / 16 = 4$ 步与列向 $4{,}096 / 2{,}048 = 2$ 步，合计 $(4, 2) = \mathbf{8}$ **次内层迭代**；
- **私有 VMEM 容量校核**：每个内层微块体积为 $16 \times 2{,}048 \times 2\text{ B} = \mathbf{64\text{ KiB}}$，即便采用双缓冲也仅占 $128\text{ KiB}$，远低于单子核 `512 KiB` 的私有 VMEM 上限，完全杜绝寄存器溢出。

</div>

### 3.4 TensorCore 分组矩阵乘法（GMM v2）

Token 按专家 ID 聚拢后，各专家实际收到的 Token 数量各不相同（即不规则的批次维度 $M$，例如 4 个专家分别收到 `120, 124, 90, 160` 个 Token）。若对每个专家独立启动一次 GEMM 或按最大专家长度做零填充，都会浪费大量算力与核启动开销。

开源实现 [`gmm_v2.py`](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/megablox/gmm_v2.py) 基于 `pltpu.emit_pipeline` 构建了四段式不规则分组矩阵乘法内核：

1. **内核入口**（`kernel_main`）：配置全局 `(N, M, K)` 三维网格并预分配片上 VMEM / SMEM 暂存缓冲；
2. **动态元数据构建**（`fill_metadata`）：将不规则的专家切片长度（如 `120, 124, 90, 160`）映射到固定静态分块高度（如 `tile_m = 128`）上，生成每个网格步精确对应的活跃行区间 `(m_start, m_end)` 与所属 `expert_id`（例如：专家 0 占 1 个局部块 `[0, 120)`，专家 1 占 `[120, 244)`，专家 2 占 `[244, 334)`，专家 3 因 $160 > 128$ 拆为 `[334, 462)` 与 `[462, 494)` 两块）；
3. **三缓冲流水循环**（`pltpu.emit_pipeline` + `pl.BoundedSlice`）：自动生成序言预取（Prologue Prefetching）与三缓冲异步 DMA，并借助 `pl.BoundedSlice` **仅搬运每个切片内的有效 Token 行**，彻底消除越界填充搬运；
4. **核内融合计算**（`inner_kernel`）：在 VMEM 中直接对当前专家权重与激活分块执行矩阵乘累加，并在片上内联执行 **SiLU / SwiGLU 激活函数**，避免中间门控激活写回 HBM。

### 3.5 SparseCore Ragged Gather-Reduce 内核

GMM 完成后，需要将稀疏展开的 `[81920, 4096]` 专家输出按原 Token 归属与路由概率权重压缩归约为稠密的 `[8192, 4096]`。该步骤（管线第 6、7 步）同样卸载至 32 个 SparseCore 子核执行融合的 **Ragged Gather-Reduce**：

- **二维网格切分**（`[16, 2]` Mesh Grid）：将 32 个子核组织为 16 个行分区 × 2 个通道分区，每个子核仅处理 $81{,}920 / 16 = \mathbf{5{,}120}$ **行** × $4{,}096 / 2 = \mathbf{2{,}048}$ **通道**，防止局部 VMEM 寄存器溢出；
- **前置打包早退**（Front-Packed Early Exit）：对本分区内的有效路由条目执行局部稳定 `argsort`，将有效行全部紧致打包到数组前端，使外层循环上界动态封顶于 $\lceil \text{valid} / 64 \rceil$，直接跳过尾部全部空填充；
- **两级精细分块**（Two-Stage Tiling）：外层按 **64 行宏块**推进，内层驱动 **`(4, 16)` 网格**——沿行向切分为 $4 \times 16 = 64$ 行（契合 SparseCore 16-lane SIMD），沿列向切分为 $16 \times 128 = 2{,}048$ 通道（契合 128 列条带）——在片上一次融合完成路由权重缩放（Weight Scaling）与局部累加。

### 3.6 低并发 Decode 机制跃迁：Fused MoE Decode（Expert Weight Streaming）

当系统运行在 **低并发纯 Decode 区间** 时，MoE 的访存瓶颈会发生根本性的结构反转：

- 考察 `32` 条并发解码序列 × `Top-10` 路由：全局总计仅有 $32 \times 10 = \mathbf{320}$ 个 `(token, expert)` 配对！
- 在 512 个专家中，活跃专家数上限绝不会超过 320 个；按均匀路由的占据概率估算，期望被命中的专家数仅为：
  $$\mathbb{E}[E_{\text{active}}] = 512 \cdot \left[1 - \left(1 - \frac{10}{512}\right)^{32}\right] \approx 512 \times 0.468 \approx \mathbf{240\text{ 个专家}}$$
  超过一半的专家完全冷置，而活跃专家平均每个仅分到 1.3 个 Token！此时执行完整的 `Permute → GMM Up → GMM Down → Unpermute → Reduce` 不仅毫无必要，反而引入了多次多余的 HBM 往返与排序开销。

**Fused MoE Decode（EP 模式，Expert Weight Streaming）** 彻底重构了低并发执行流（参见论文 [arXiv:2611.17857v1](https://arxiv.org/pdf/2611.17857v1)）：

1. **彻底消除 Token Permute**：320 对激活的完整体量仅为 $320 \times 4{,}096 \times 2\text{ B} = \mathbf{2.5\text{ MiB}}$（BF16），可直接常驻片上 VMEM（64 MiB），**零排序、零 Gather 开销**；
2. **仅流式拉取活跃专家权重**（Stream Active Weights Only）：依据路由掩码，仅从 HBM 流式加载本步被触发专家的权重矩阵 `W_13` 与 `W_2`，完全跳过所有未激活的冷专家；
3. **片上 VMEM 融合归约**（On-Chip VMEM Reduction）：在 VMEM 内原地完成 `W_13 → SwiGLU → W_2` 矩阵投影以及 Softmax 路由加权累加；
4. **单次最终 HBM 写回**（Single HBM Writeback）：整层 MoE 结束时，仅将最终融合后的 32 条序列状态 `[32, 4096]`（仅 `256 KiB`！）一次性写回 HBM。

| 对比维度 | 高并发 / Prefill 三段式异构 MoE | 低并发 Decode：Fused Expert Weight Streaming |
| :--- | :--- | :--- |
| **典型 Token–专家对规模** | 数万级（如 `8,192 × 10 = 81,920` 对） | 数百级（如 `32 × 10 = 320` 对） |
| **活跃专家占比** | 几乎全部 512 个专家均处于高负载激活状态 | $\le 320$（期望约 240 个），大量专家冷置 |
| **Token 路由排布** | SparseCore `pl.Indirect` Gather 按专家 ID 物理重排 | **零重排**：全部 `[320, 4096]` 激活直接常驻 VMEM |
| **权重与算子执行** | TensorCore `GMM v2`（`W_13` + `W_2`）分块矩阵乘 | 仅从 HBM 流式拉取活跃专家 `W_13/W_2`，片上直算 |
| **结果归约与落盘** | SparseCore Ragged Gather-Reduce 写回 HBM | VMEM 原地完成 Softmax 加权归约，**仅 1 次 HBM 写回 `[32, 4096]`** |

---

## 四、混合线性注意力内核：Fused Conv1D + Gated DeltaNet（GDN）

### 4.1 Qwen 3.5 GDN 架构参数与 Delta Rule 递推公式

在 Qwen 3.5 397B 中，**45 / 60 层（75%）** 使用 **Gated DeltaNet（GDN）** 替代标准二次方注意力，因此 GDN 内核效率直接主导端到端延迟。结合 [Lecture 22](../lec22-tpu-inference1/) 的层参数定义：

- **拼接投影宽度**：16 个 Q 头（$16 \times 128 = 2{,}048$）+ 16 个 K 头（$16 \times 128 = 2{,}048$）+ 64 个 V 头（$64 \times 128 = 8{,}192$）$\implies$ 拼接 `[Q, K, V]` 总通道数 **$C = 12{,}288$**（输出时每个 Q 头按 1:4 广播至 4 个 V 头）；
- **Stage 1：因果深度卷积（Depthwise Conv1D, $k = 4$）**：对拼接后的 12,288 维向量施加窗口为 4 的因果一维卷积，需为每条序列缓存前 3 个历史 Token 的滚动窗口状态，形状固定为 **`[3, 12288]`**；
- **Stage 2：门控 Delta Rule 线性注意力**：摒弃 Softmax，维护每个 V 头的二维状态矩阵 $S_t \in \mathbb{R}^{128 \times 128}$，全层循环状态固定为 **`[64, 128, 128]`**——无论上下文是 1K 还是 256K，显存占用严格为 **$O(1)$ 常数**！

<div class="formula-card">
<div class="box-label">Gated DeltaNet（GDN）单步递推与 64-Token 分块并行数学表达</div>

经 Conv1D 与 SiLU 激活并拆分、做 $L_2$ 归一化得到 $\hat{q}_t, \hat{k}_t \in \mathbb{R}^{128}$ 及值向量 $v_t \in \mathbb{R}^{128}$，配合标量衰减门控 $g_t \in (0, 1)$ 与 Delta 更新步长 $\beta_t \in (0, 1)$：

1. **Decode 阶段（单 Token 原地递推，$O(1)$ 状态更新）**：
   先对历史记忆状态施加门控衰减 $S'_t = g_t S_{t-1}$，提取旧记忆在当前键 $\hat{k}_t$ 上的投影 $S'^\top_t \hat{k}_t$，再以步长 $\beta_t$ 写入新旧残差（Delta Rule）：
   $$S_t = g_t S_{t-1}\!\left(I - \beta_t \hat{k}_t \hat{k}_t^\top\right) + \beta_t \hat{k}_t v_t^\top = g_t S_{t-1} + \beta_t \hat{k}_t \!\left(v_t - (g_t S_{t-1})^\top \hat{k}_t\right)^\top, \qquad o_t = S_t^\top \hat{q}_t$$
2. **Prefill 阶段（64-Token 分块闭式并行）**：
   若逐 Token 串行执行上述递推，MXU 将彻底闲置。利用线性递推的结合律与 Householder / WY 表示，将连续 $L_c = 64$ 个 Token 打包为一个分块，把块内依赖转化为稠密下三角矩阵乘法与标准 GEMM，从而在 Prefill 期充分打满 TensorCore 的 MXU 算力，并仅在块边界向下一块传递一次更新后的 `[64, 128, 128]` 状态矩阵。

</div>

### 4.2 混合序列融合与四序列并行解码（Batched Decode）

若将 Conv1D 与 GDN 拆成两个独立算子，宽达 `12,288` 维的卷积输出必须先写回 HBM 再立即读回给 GDN，造成严重的带宽浪费。**Fused Conv1D-GDN** 内核将两阶段彻底融于片上 VMEM，并同时支持三类异构请求在单次调用内混合执行：

| 请求类型 | 核内执行策略 | 状态管理方式 |
| :--- | :--- | :--- |
| **Decode（带历史状态）** | 多条单 Token 解码序列按 **4 条/瓦片**（`4 seqs/tile`）分组并行执行 | 在 VMEM 内原地滚动更新 `[3, 12288]` 卷积缓存与 `[64, 128, 128]` GDN 状态 |
| **Prefill（全新序列）** | 逐序列按 **64-Token 分块**执行闭式并行矩阵运算 | 初始化零状态，跨 64-Token 块始终常驻 VMEM，**仅在最后一块结束后一次性写回 HBM** |
| **Chunked Prefill（带历史状态）** | 同样逐序列按 64-Token 块并行推进 | 头部拼接已有 3-Token 卷积历史并载入前序 GDN 状态，末块统一落盘 |

在 Decode 分支中，将 4 条独立序列打包执行深度卷积带来五项直接的微架构红利：

1. **单周期 4× 有效算力**：将 4 条序列堆叠成张量 **`[4, 4, 1, 12288]`**（4 序列 × 4 窗口长度 × 1 × 12,288 通道）并发执行深度乘加，把单序列解码时 **75% 闲置的向量 ALU** 全部转化为有效算力；
2. **卷积权重摊销复用**：将 Conv1D 权重一次性广播至全部 4 条序列，最大化向量寄存器复用并削减权重访存；
3. **向量化状态拼接**：在 VMEM 中同步将 4 条序列的 3 个历史 Token `[-3, -2, -1]` 与当前新 Token `T0` 拼接为完整窗口；
4. **单操作缓存移位**（Single-Op Cache Shift）：直接切片 `lhs[:, 1:4]`，用**单条向量写指令**同时更新全部 4 条序列的 3-Token 滚动缓存 `[4, 3, 1, 12288]`；
5. **零掩码满通道激活**（Zero-Masking Activation）：在完全填满的 SIMD 子通道上无分支、无谓词掩码地执行逐元素 SiLU 激活，结果不经 HBM 直接进入 QKV 拆分与 GDN 计算。

### 4.3 Fused Conv1D + GDN 解码微架构与 VMEM 防溢出权衡

将 4 条序列打包加速了 Conv1D 与门控预处理，但为什么 GDN 的循环状态更新不能也把 4 条序列的状态矩阵全部同时装进 VMEM？算一笔片上容量账就一目了然：

- 单条序列的 `[64, 128, 128]` 状态矩阵在 FP32 下占 $64 \times 128 \times 128 \times 4\text{ B} = \mathbf{4\text{ MiB}}$（BF16 下为 `2 MiB`）；
- 若 4 条序列同时常驻并叠加异步双缓冲，仅状态矩阵就会吞掉 $4 \times 2 \times 4\text{ MiB} = 32\text{ MiB}$，加上中间张量极易突破单 TensorCore 的 VMEM 作用域上限并触发剧烈寄存器溢出。

因此，**Fused Conv1D + GDN 解码内核**采用“**前端 4 序列并发向量化 + 后端逐序列状态封顶**”的混合微架构：

```text
emit_pipeline 异步双缓冲：
  ├─ 后台 DMA (pid = 1)：预取下一组 4 条序列的 [4, 3, 12288] 卷积状态与输入
  └─ 前台计算 (pid = 0)：
       ├─ [VPU · 4 序列并发] 深度 Conv1D → 单操作切片更新缓存 → 零掩码 SiLU
       ├─ [VMEM 零 HBM 交接] 拆分 Q / K / V（不落盘 HBM）
       ├─ [VPU · 4 序列并发] 计算 Q/K 的 L2 归一化（l2_norm）与门控（beta, g_t）
       └─ [VPU/MXU · 逐序列循环 seq_tile_size]
            for s in 0..3:
                仅驻留单份 [64, 128, 128] 状态矩阵 → 执行 Delta Rule 递推 → 输出 o_s
```

<div class="takeaway">

**架构精髓**：通过 `emit_pipeline` 异步双缓冲隐藏 HBM 状态读写延迟，以 4 序列并批把 VPU 上的 Conv1D、SiLU、L2 归一化与门控计算打满至 4× 效率，再在状态体量最大的 GDN 递推处回退为逐序列循环，将活跃工作集严格封顶在单份 `[64, 128, 128]` 状态矩阵内——在计算吞吐与 VMEM 容量边界之间取得了精确平衡。

</div>

---

## 五、AgentX 智能体负载与 GLM 5.2 稀疏注意力全栈（TopK Indexer + SparseMLA + DCP）

### 5.1 AgentX 真实编码会话画像：单智能体 vs. 多智能体

现代编程智能体工作负载彻底改写了大语言模型推理的流量统计特征。基于 **393 个真实编码会话（总计 68K 次请求）** 的生产采集数据，AgentX 负载呈现两类截然不同但高度重度依赖前缀复用的模式：

| 负载维度 | 单智能体（Single Agent） | 多智能体（Multi Agent） |
| :--- | :--- | :--- |
| **执行拓扑** | `Prefill → Decode → Tool/Pause → 下一轮`（0 个子代理） | `Lead 分叉 → 1–10 个子代理并行循环 → 汇合并返回 Diff` |
| **会话轮次与寿命** | 连续不断的长主线，横跨 **7–225 轮** | 短命并行子代理，运行 **5–20 轮** 后提交补丁并终止 |
| **KV 前缀复用特征** | 极高前缀命中率：**~98.7% KV Cache 命中**，每轮仅新增 **~1.6K** Prefill Token | 共享 **90K–180K** 仓库根上下文前缀驻留 HBM，Prefix Caching 带来 **~75% 显存削减** |
| **解码长度特征** | 短解码：**~440–530** 输出 Token/轮（代码修改、工具指令或测试输出） | 各并行分支短步迭代，与共享长前缀叠加形成超高总上下文长度 |

当上下文动辄达到 `90K–180K` 甚至更高时，即便采用了 Prefix Caching 复用显存，每新增 `1.6K` Prefill 或生成新 Token 若仍需对全部十几万历史 Token 做稠密注意力，计算与 HBM 带宽开销仍会呈 $O(N^2)$ 与 $O(N)$ 急剧攀升。

### 5.2 GLM 5.2 两阶段异构稀疏注意力架构

**GLM 5.2**（参见 [GLM 5.2 IndexShare 解析](https://sebastianraschka.com/blog/2026/glm-5-2-indexshare.html) 与 [InferenceX GLM 5.2 吞吐基准](https://inferencex.semianalysis.com/infx/inference/glm-5-3)）采用 **动态稀疏注意力**：每个查询 Token 不再稠密关注整段历史，而是先筛选出与自身最相关的 **Top-$k$（$k = 2{,}048$）** 个历史 Token，仅在这 $2{,}048$ 个胜出位置上执行精确的多头潜在注意力（MLA），将注意力访存带宽与计算复杂度从 $O(N^2)$ 压缩至 **$O(N \cdot k)$**。

在 TPU 上，这一算法天然契合 **TensorCore（TC）+ SparseCore（SC）双核异构流水线**，拆分为两大阶段四个核心算子：

```text
阶段 1：TopK Indexer（streamindex_topk）── 筛出每个 Query 关注哪 2,048 个历史 Token
  ├─ [1A] TensorCore (StreamIdxTC) : 轻量级 Pallas 核计算压缩 Query 与 FP8 KV 键的相关性分数
  └─ [1B] SparseCore (sc_topk)     : 多子核基数排序选出 Top-2048 索引
        ▲▲ 跨块流水重叠：SC 对 Chunk i 排序的同时，TC 对 Chunk i+1 打分 ▲▲

阶段 2：SparseMLA Attention（sparse_ragged_paged_attention）── 仅在 Top-2048 胜出项上算精确 MLA
  ├─ [2A] SparseCore (sc_csa_gather) : 按物理页地址仅聚拢非连续的 Top-2048 压缩潜在 KV 项
  └─ [2B] TensorCore (MLA-sparsecore): 在聚拢后的稠密 Top-2048 子集上运行 FlashAttention-2 风格 MLA
        ▲▲ 跨块流水重叠：SC 聚拢 Chunk i+1 的同时，TC 对 Chunk i 计算稀疏 MLA ▲▲
```

### 5.3 Stage 1A：TensorCore 轻量打分核 `StreamIdxTC`

以 **4,096 个混合批次输入 Token** 为例，逐项解析 `StreamIdxTC` 的输入布局、分块策略、因果剪枝与 SMEM 静态调度。

#### （1）16 块切分与紧凑内存布局

- **输入查询 `q`**：`4,096` 个打包 Token，形状 `[4096, 32, 128]`（FP8，32 个查询头，头维度 128），被切分为 **16 个 Chunk，每块 256 Token**；
- **分页索引键缓存 `cache_kv`**：共 `2,922` 页 × `256 tokens/page`，物理存储形状为 **`u8[2922, 33, 4, 256]`**——每个 32-bit 字打包 4 个 FP8 字节，因此 128 维键占 $128 / 4 = 32$ 行，额外追加 **1 行存放量化缩放因子（scale）**，合计 `33` 行（每 Token 占 $33 \times 4 = 132\text{ Bytes}$）；
- **页表 `page_indices`**：最多 `16` 条序列 × 每序列最多 `512` 页，可寻址高达 $512 \times 256 = \mathbf{131{,}072}$（128K）个历史位置；
- **HBM 分数中转缓冲压缩 16 倍**：每块 256 个 Token 最多需对 131,072（`1024 × 128`）个历史位置打分，生成紧凑的 **`[256, 1024, 128]`** FP32 分数缓冲写回 HBM（仅占 $256 \times 131{,}072 \times 4\text{ B} = \mathbf{128\text{ MiB}}$，相比一次性物化全批 4,096 Token 的 `2 GiB` 直接缩减 **16 倍**），随后立即移交 SparseCore（`sc_topk`）排序，同时 TensorCore 无缝推进至下一个 256-Token Chunk。

#### （2）序列感知分块与 VMEM 环形多缓冲

1. **绝不跨序列混合**（Sequence-Aware Tiling）：`bq = 128` 分块严格止步于序列边界，尾部不满 128 的残块通过 `pl.BoundedSlice` 精准切片，无跨序列冗余计算；
2. **固定 `bq`、流式扫描 `bkv`**（Stationary `bq`, Streaming `bkv`）：将一个 `bq = 128` 块钉在 VMEM 中，依次流式扫过由 `bkvp = 4` 个连续逻辑页组成的 KV 块（注：每页 256 tokens 时 $4 \times 256 = \mathbf{1{,}024}$ **tokens**，与下方多序列走查实例中的 `bkv = 1024` 严格一致；原始讲义第 69 页括号内将 $4 \times 256$ 误标为 `2048`，实应为 `1024`）；
3. **VMEM 环形多缓冲流水**（Ring-Buffer Pipelining）：为输入 `q / kv` 分配 **`buffer_count = 3`** 的三槽队列，为输出 `scores` 分配 **`buffer_count = 2`** 的双槽队列，彻底将 HBM 异步 DMA 隐藏在 MXU 相关性打分计算之下：
   $$\text{Score}(q, k) = \sum_{h} w_h \cdot \text{ReLU}\!\big(q_h k^\top\big) \cdot \text{scale}$$

#### （3）多序列分块与因果剪枝走查（Chunk 1 实例）

考察 **Chunk 1**（总计 `256` 个查询 Token，配置 `bq = 128`，`bkv = 1,024`），该 Chunk 内打包了两条不同长度的序列：
- **Seq A**（总长度 `seq_len = 2,100`，本 Chunk 含 `180` 个查询 Token，位置 `1920 .. 2099`）：
  - `bq 0`（前 128 个 Token，位置 `1920 .. 2047`）：最大位置 `2047` 恰好停在 `bkv 1`（`1024 .. 2047`）边界，**绝不会访问未来块 `bkv 2`**，因果剪枝直接跳过 `bkv 2`（仅需 2 步）；
  - `bq 1`（剩余 52 个 Token，位置 `2048 .. 2099`）：跨入 `bkv 2`（`2048 .. 3071`），必须扫描 `bkv 0, 1, 2`（3 步）。
- **Seq B**（总长度 `seq_len = 900`，本 Chunk 含 `76` 个查询 Token，位置 `824 .. 899`）：
  - 从全新 `bq 0` 开始，且 `899 < 1024`，仅需扫描 `bkv 0`（1 步）。

| 执行步 `p_id` | 所属序列 | Query 块 `bq_idx`（有效长度） | KV 块 `bkv_idx` | TensorCore 核心动作 |
| :---: | :---: | :--- | :---: | :--- |
| **0 – 1** | Seq A | `0`（128 tok，`1920..2047`） | `0, 1` | 在 `bkv=0` 时载入并固定 `bq 0`；流扫 `bkv 0..1`（**剪枝跳过 `bkv 2`**） |
| **2 – 4** | Seq A | `1`（52 tok，`2048..2099`） | `0, 1, 2` | 在 `bkv=0` 时载入并固定 `bq 1`；流扫 `bkv 0..2` |
| **5** | Seq B | `0`（76 tok，`824..899`） | `0` | 载入 Seq B 的 `bq 0`；仅计算 `bkv 0` 即完成 |

#### （4）SMEM 静态调度元数据与 1D 流水执行

为在不规则长度与因果剪枝下仍维持零填充高效执行，系统将全部 16 个 Chunk 的有效三元组 `(seq, bq, bkv)` 展平打包为 **跨层复用的 SMEM 静态数组**（`MetadataRef`）：
- `num_steps`（`s32[16]`）：记录每个 Chunk 的有效步数（如上例 Chunk 1 为 `6`）；
- `batch_tile_idx`, `bq_idx`, `bkv_idx`（各为 `s32[8192]`）：将全部 16 个 Chunk 的调度条目首尾紧贴打包；
- **执行第 $m$ 个 Chunk 时**：先通过前缀和计算起始偏移 $\text{step\_offset}_m = \sum_{i=0}^{m-1} \text{num\_steps}[i]$，再启动一维网格 `pltpu.emit_pipeline(grid=(num_steps[m],))`，每步从 `step_offset_m + p_id` 读取元数据。整个内核彻底消除了跨序列填充与因果未来块空转。

### 5.4 Stage 1B：SparseCore 多子核基数选择 `sc_topk_dcp_b256_n131072_k2048_d8`

TensorCore 写出的 `[256, 131072]` FP32 分数矩阵立即交由 **SparseCore** 执行异步 Top-$k$ 选择（$B = 256$，$N = 131{,}072$，$k = 2{,}048$）：

- **输入输出张量**：
  - `scores`（`s32[33554432]`）：展平后的 $256 \times 131{,}072 = 33{,}554{,}432$ 个原始 FP32 分数位模式；
  - `row_len`：每条查询 Token 的实际合法因果 KV 长度；
  - `output_indices`（`s32[524288]`）：展平后的 $256 \times 2{,}048 = 524{,}288$ 个本地 Top-2048 索引（不足部分填 `-1`）。
- **32 子核自适应行映射与 Wave 调度**：
  每个 SparseCore 子核的本地暂存区（SPMEM）每次可容纳 **32,768（32k）个 FP32 分数**（$32{,}768 \times 4\text{ B} = 128\text{ KiB}$）。记分配给单行的协作子核数为 $p$，则单波（Wave）可并行处理 $32 / p$ 行，总波次公式为：
  $$\text{num\_waves} = \left\lceil \frac{B}{32 / p} \right\rceil$$
  - **短行（$\text{row\_len} \le 32{,}768$，$p = 1$）**：每子核独立处理 1 行，每波 32 行 $\implies$ $256 / 32 = \mathbf{8\text{ waves}}$；
  - **满长行（$N = 131{,}072$，$p = 4$）**：$131{,}072 = 4 \times 32{,}768$，每 4 个子核协作切分 1 行，每波并行 8 行 $\implies$ $256 / 8 = \mathbf{32\text{ waves}}$；
  - **长度感知切片**：按每行实际有效长度 `row_len` 动态切片，跳过尾部无效填充与空波次。

#### 4 轮 8-bit 跨子核基数选择（Multi-Subcore Radix Top-K）

相比在 131,072 个元素上做 $O(N \log N)$ 全排序或维护堆，SparseCore 采用纯线性的 **4 轮 8-bit 基数阈值搜索**（仅需 4 遍扫描即可精确锁死第 2,048 大的枢轴值）：

<div class="formula-card">
<div class="box-label">步骤一：IEEE-754 FP32 $\to$ 严格保序 <code>uint32</code> 双射变换推导</div>

IEEE-754 单精度浮点数采用**符号位 + 阶码 + 尾数**的原码表示：正数按无符号整数解释已是单调递增的，但负数越大（绝对值越小）其原始 `uint32` 反而越小，且所有负数的符号位 `1` 都排在正数 `0` 之后。为了在不执行任何浮点比较的前提下直接用无符号字节直方图排序，必须对原始 32 位表示 $u$ 施加如下保序位翻转：

$$\text{key}(u) = \begin{cases} u \oplus \texttt{0x80000000}, & \text{若符号位 }(u \gg 31) = 0\quad(\text{非负数 } x \ge +0.0) \\ \sim u = u \oplus \texttt{0xFFFFFFFF}, & \text{若符号位 }(u \gg 31) = 1\quad(\text{负数 } x \le -0.0) \end{cases}$$

写成无分支 SIMD 位运算仅需两条指令：
$$\text{mask} = \big(-(u \gg 31)\big) \;\big|\; \texttt{0x80000000}, \qquad \text{key}(u) = u \oplus \text{mask}$$

**单调性边界核验**：
- $-\infty$ (`0xFF800000`) $\xrightarrow{\oplus \texttt{FFFFFFFF}}$ `0x007FFFFF`（最小）
- $-1.0$ (`0xBF800000`) $\xrightarrow{\oplus \texttt{FFFFFFFF}}$ `0x407FFFFF`
- $-0.0$ (`0x80000000`) $\xrightarrow{\oplus \texttt{FFFFFFFF}}$ `0x7FFFFFFF`
- $+0.0$ (`0x00000000`) $\xrightarrow{\oplus \texttt{80000000}}$ `0x80000000`
- $+1.0$ (`0x3F800000`) $\xrightarrow{\oplus \texttt{80000000}}$ `0xBF800000`
- $+\infty$ (`0x7F800000`) $\xrightarrow{\oplus \texttt{80000000}}$ `0xFF800000`（最大）

任意两个非 NaN 浮点数满足 $a < b \iff \text{key}(a) < \text{key}(b)$！

</div>

完成保序位转换后，单波内的选择逻辑（`_run_step`）按三步推进：

1. **4 轮字节直方图统计（MSB $\to$ LSB，依次抽取高到低第 3、2、1、0 字节）**：在第 $r$ 轮中，每个子核仅过滤出与前 $r-1$ 轮已锁定前缀完全匹配的本地分数，将其当前 8-bit 字节值累加进 SPMEM 中 256 个桶的局部直方图；
2. **跨子核直方图归约与阈值收窄**：当 $p > 1$（如 $p = 4$）时，将 4 个子核的局部 256 桶直方图经由 **`VMEM_SHARED`** 求和合并为全局 256 桶直方图；随后从桶 `255` 向桶 `0` 倒序累加计数，找到令累计计数首次跨越剩余配额 $k_{\text{rem}}$（初值 `2,048`）的临界桶 $b^*$，将 $b^*$ 锁定进前缀字节，并更新 $k_{\text{rem}} \leftarrow k_{\text{rem}} - \sum_{b > b^*} \text{hist}[b]$；
3. **精确枢轴过滤与 Top-2048 发射**：4 轮后 32-bit 精确枢轴阈值 $\tau$ 全部解析完毕。各子核最后扫描一次本地 32,768 个分数，将全局位置 $\text{slice\_id} \times 32{,}768 + \text{local\_idx}$ 中严格大于 $\tau$ 的所有索引，以及等于 $\tau$ 的平局项（精确截断至总计 `2,048` 个，不足填 `-1`）直接发射写回 HBM。

整体内核通过三层嵌套组织 **`pl.kernel → wave_body → _run_step`**：在 `wave_body` 遍历 `num_waves` 期间，每个子核在当前波执行 `_run_step` 的同时，后台异步 DMA 同步将下一波分配给该子核的 32,768 元素切片预取至 `slices_vmem`，实现全流水线隐藏。

### 5.5 Stage 2：分块 CSA Gather（`sc_csa_gather`）与稀疏 MLA（`MLA-sparsecore`）

拿到每条查询对应的 2,048 个获胜历史索引后，第二阶段将 4,096 个输入查询切分为 **8 个 Chunk × 512 Token**（每块含 $512 \times 2{,}048 = \mathbf{1{,}048{,}576}$ 条 KV 项），从而控制 HBM 中转缓冲体积，并让 **SparseCore 聚拢 Chunk $i+1$** 与 **TensorCore 计算 Chunk $i$ 的稀疏 MLA** 严密重叠。

#### 前置步骤：逻辑索引到平坦物理行地址翻译

分页 KV Cache 在 HBM 中逻辑上呈三维分页布局（`nope: [num_pages, 128, 128]`，`rope: [num_pages, 128, 32]`，共计 `5,844` 页 × `128 tokens/page` = **`748,032` 物理行**），而 SparseCore 间接搬运将其视作平坦的二维行缓冲（`nope_cache: u32[748032, 128]` 与 `rope_cache: u32[748032, 32]`）。在启动 `sc_csa_gather` 前，必须把 Indexer 输出的序列相对索引 `topk_indices: i32[num_tokens, 2048]` 翻译为平坦物理行号：

```python
# 1. 通过累计查询长度 cu_q_lens 确定每条查询所属序列 seq_id
# 2. 将序列相对位置拆分为逻辑页号与页内偏移（每页 128 tokens）
logical_page_id = topk_indices // 128
token_offset    = topk_indices % 128
# 3. 查页表映射至物理页号并线性化为平坦行号
physical_page_id = page_table[seq_id, logical_page_id]
physical_indices = physical_page_id * 128 + token_offset   # i32[num_tokens, 2048]
```

#### Stage 2A：SparseCore CSA Gather 两级流水与 128-Lane 对齐打包

`sc_csa_gather` 在 32 个 SparseCore 子核上运行精密的两级流水线：

- **外层流水线（16 Waves）**：将 512 条查询按每子核 1 条查询（含 2,048 个物理索引）分配给 32 个子核，共 $512 / 32 = \mathbf{16\text{ waves}}$；利用 `valid_indices = active_queries × 2048` 跳过尾部无效填充查询。
- **内层流水线（32 Steps）**：每个子核将 2,048 个索引拆为 128 个 16-lane 子块，同时并发开启 **`4` 条 NoPE + `4` 条 RoPE 的 `pl.Indirect` 异步聚拢流**（`num_streams = 4`，每步同时拉取 $4 \times 16 = 64$ 个索引，共 $2{,}048 / 64 = \mathbf{32\text{ steps}}$）进入双缓冲 VMEM，充分打满 HBM 随机读带宽。

为了契合 TensorCore 原生的 **128-lane（每行 512 Bytes = 128 个 `u32` 字）** 内存对齐并杜绝通道浪费，NoPE 与 RoPE 采用了差异化的片上打包策略：

| 中转张量 | 物理形状与单块 HBM 体积 | 数据打包格式与对齐机制 | DMA 写回策略 |
| :--- | :--- | :--- | :--- |
| **`nope_out`** | `u32[1048576, 128]`<br>（`512 MiB / chunk`） | 单行恰好存储 1 条 KV 项：`448` 个 FP8（`e4m3fn`）NoPE 潜在值 + `64` 字节块量化缩放区（承载每 64 维一组共 7 个 `e8m0` 缩放因子并对齐填满至 64 B）$= 512\text{ B} = 128\text{ u32}$ | 直接通过 `make_async_copy` 从 VMEM 异步直写 HBM（无需输出双缓冲） |
| **`rope_out`** | `u32[262144, 128]`<br>（`128 MiB / chunk`） | 原始每条 RoPE 仅含 `64` 个 BF16（$= 128\text{ B} = 32\text{ u32}$）。若单条占一行将浪费 75% 通道！因此在双缓冲 VMEM（`rope_o`）内将 **4 条 Token 紧密打包进 1 行 128 `u32`**（前 2 条占通道 `0:64`，后 2 条占通道 `64:128`），行数锐减 **4 倍**（$1{,}048{,}576 / 4 = 262{,}144$） | 利用 NoPE DMA 执行空隙在片上完成 4-Token 打包，随后通过双缓冲写回 HBM |

#### Stage 2B：TensorCore 稀疏 MLA（`MLA-sparsecore`）

中转缓冲就绪后，TensorCore 启动稀疏 MLA 内核，在每个 512-Token Chunk 上执行三步高效计算：

1. **乒乓批处理**（Ping-Pong Batching，32 步 × 16 条查询）：以 16 条查询为一组（每条含 `32 heads × 512 dim` = 448 NoPE + 64 RoPE），利用 Ping/Pong 双缓冲 VMEM 严密重叠下一批 16 条查询及其 KV 项的 HBM 预取、当前批的 TensorCore 计算以及上一批的结果写回；
2. **一对一查询–KV 分块打分**（8 个 256-Key 瓦片）：每条查询拥有各自专属的 2,048 条 KV 项，内核分 8 轮（每轮 256 个 Key）推进：
   - 将 `nope_out` 按位强转（Bitcast）回 FP8（`e4m3fn`）并乘以 `e8m0` 块缩放因子反量化为 BF16；
   - 将紧凑打包的 `rope_out` 拆解还原回 `(top_k, 64)`；
   - 计算融合位置编码的联合注意力打分：
     $$S = \Big(Q_{\text{nope}} K_{\text{nope}}^\top + Q_{\text{rope}} K_{\text{rope}}^\top\Big) \cdot \text{scale}$$
3. **在线 Softmax 与原地覆写写回**（Online Softmax & In-Place Writeback）：跨全部 8 个 KV 瓦片维护运行统计量 $(m, \ell)$（同时兼容融合 Attention Sinks 与滑动窗口注意力 SWA 的累加器），仅对 448 维无位置编码的值向量累加 $P \cdot V_{\text{nope}}$（$V$ 不包含 RoPE 分量）；最后完成归一化 $O / \ell$，并通过异步 DMA 将结果 `bf16[512, 32, 512]` **原地覆写到输入缓冲 `q` 上**（In-Place Overwrite），彻底省去一份独立的输出 HBM 空间。

### 5.6 分布式上下文并行（DCP）：超长智能体历史的跨卡切分与精确归并

当多智能体共享上下文扩展到 `180K+` 甚至更长，单颗 TPU 芯片的 HBM 已无法装下完整的 Indexer K-Cache 与 MLA KV Cache。为此引入 **分布式上下文并行**（Distributed Context Parallelism, **DCP**，前文核函数名 `sc_topk_dcp_..._d8` 中的 `d8` 即表示 8 路 DCP 切分）：

- **张量分布策略**：将 Indexer K-Cache 与 NoPE/RoPE KV Cache 沿序列维度**均匀分片**到 $P_{\text{dcp}}$ 颗设备上；Query 与 Indexer 权重则在所有 DCP 设备间**完整复制**。
- **阶段 1：分布式 Top-K Indexer**：
  1. 每个 DCP 设备 $r \in \{0, \dots, P_{\text{dcp}}-1\}$ 将复制的 Query 与本地 K 分片打分，选出本地的 Top-$k$ 候选分数；
  2. 跨 DCP Rank 执行 **All-Gather** 交换候选分数；
  3. 各设备在本地执行过滤与归并，精确确定**全局 Top-$k$ 胜出者中归属本卡分片的子集**（记为 $\mathcal{I}_r$，满足 $\sum_r |\mathcal{I}_r| = k$）。
- **阶段 2：分布式 Sparse MLA 精确归并**：
  各卡仅聚拢归属本分片的 $\mathcal{I}_r$ 条 NoPE/RoPE KV 项，在本地算出局部归一化输出 $O_r$ 与局部 Softmax 统计量 $(m_r, \ell_r)$，随后只需极小体积的跨卡通信即可还原数学完全精确的全局注意力输出：

<div class="formula-card">
<div class="box-label">DCP 跨设备 Online Softmax 重缩放与 All-Reduce 精确归并推导</div>

设设备 $r$ 在其本地胜出 KV 子集 $\mathcal{I}_r$ 上求得局部最大 Logit $m_r = \max_{j \in \mathcal{I}_r} s_j$、局部指数和 $\ell_r = \sum_{j \in \mathcal{I}_r} e^{s_j - m_r}$ 与局部归一化输出 $O_r = \frac{1}{\ell_r}\sum_{j \in \mathcal{I}_r} e^{s_j - m_r} V_j$。

1. **交换标量统计量 $(m_r, \ell_r)$**，在所有设备求得全局最大值与全局归一化分母：
   $$m_{\text{global}} = \max_{0 \le r < P_{\text{dcp}}} m_r, \qquad \ell_{\text{global}} = \sum_{r=0}^{P_{\text{dcp}}-1} \ell_r \cdot \exp(m_r - m_{\text{global}})$$
2. **本地重缩放并执行一次 `All-Reduce (Sum)`**：
   $$O_{\text{global}} = \sum_{r=0}^{P_{\text{dcp}}-1} \underbrace{\frac{\ell_r \exp(m_r - m_{\text{global}})}{\ell_{\text{global}}}}_{w_r} \cdot O_r$$
3. **严格等价性验证**：将 $O_r$ 的定义代入上式：
   $$\sum_{r=0}^{P_{\text{dcp}}-1} \frac{\ell_r e^{m_r - m_{\text{global}}}}{\ell_{\text{global}}} \cdot \frac{1}{\ell_r}\sum_{j \in \mathcal{I}_r} e^{s_j - m_r} V_j = \frac{\sum_{r=0}^{P_{\text{dcp}}-1} \sum_{j \in \mathcal{I}_r} e^{s_j - m_{\text{global}}} V_j}{\sum_{r=0}^{P_{\text{dcp}}-1} \sum_{j \in \mathcal{I}_r} e^{s_j - m_{\text{global}}}} = \text{softmax}\!\left(S_{\bigcup_r \mathcal{I}_r}\right) V_{\bigcup_r \mathcal{I}_r}$$

整个分布式注意力阶段**从未跨卡传输过一条原始 KV 向量**，仅需交换极轻量的标量 $(m_r, \ell_r)$ 并对输出做一次 `All-Reduce (Sum)`！

</div>

---

## 六、全栈内核全景总结、自检练习与开源索引

### 6.1 TPU 生产级推理内核设计全景对照

| 推理子系统 / 内核 | 执行硬件 | 关键数据结构与布局 | 异步流水与核心优化策略 | 消除的核心瓶颈 |
| :--- | :--- | :--- | :--- | :--- |
| **混合模式调度 + 分页 KV** | Host + HBM | 定形 `block_table[max_seqs, max_blocks]`（`-1` 填充） | `max_batched_tokens = 8,192` 双优先级填充；哈希前缀复用 | 尾部空转气泡、连续预分配碎片、XLA 动态形状重编译 |
| **RPA / BatchedRPA** | TensorCore + SMEM | SMEM 预编译 `RPASchedule` 与字节栅栏计数 | 多通道并行槽位（如 8 槽）；双缓冲预取 + 重叠 KV 写回 | 单序列 Decode MXU 行欠饱和、页表随机访存延迟 |
| **SparseCore Gather / Reduce** | 32 SparseCore 子核 | `T(8, 128)(2, 1)` 2:1 位打包；`[16, 2]` 网格 | `pl.Indirect` 散列 DMA；稳定 `argsort` 前置打包 + $\lceil\text{valid}/64\rceil$ 早退 | 朴素 `X[raw_indices]` 87.5% HBM 带宽浪费（894 μs） |
| **TensorCore GMM v2** | TensorCore MXU | `fill_metadata` 动态切片映射至 `tile_m = 128` | `pltpu.emit_pipeline` 三缓冲 + `pl.BoundedSlice` + 核内 SwiGLU | 不规则专家批次长度带来的零填充与中间激活落盘 |
| **Fused MoE Decode (EP)** | TensorCore VMEM/MXU | 活跃激活 `[320, 4096]` 常驻 VMEM | 仅流式拉取活跃专家权重 `W_13/W_2`；片上归约单次写回 `[32, 4096]` | 低并发下 Token Permute 排序开销与冷专家无效权重读取 |
| **Fused Conv1D + GDN** | TensorCore VPU/MXU | 4 序列打包 `[4, 4, 1, 12288]`；单份 `[64, 128, 128]` 状态 | `emit_pipeline` 双缓冲；前端 4× 向量化 + 后端逐序列状态封顶 | Conv1D$\to$GDN HBM 往返、单序列 75% ALU 空转与 VMEM 溢出 |
| **GLM 5.2 TopK + SparseMLA + DCP** | TC $\leftrightarrow$ SC 跨核流水 | `u8[2922, 33, 4, 256]`；`nope_out`/`rope_out` 128 通道打包 | 16 块 TC/SC 评分–排序重叠；4 轮保序基数选择；8 块 SC/TC 聚拢–MLA 重叠；DCP $(m, \ell)$ 归并 | 超长智能体上下文 $O(N^2)$ 算力/带宽墙与单卡 HBM 容量上限 |

### 6.2 工程自检练习

{% details 练习 1：计算不同并发度下的 KV Cache 预算与 TPURunner 防重编译代价 %}

**问题**：已知 Qwen 3.5 397B（FP8 KV）单 Token 占 `15,360 B`。若单页 `block_size = 256 tokens`，且某 TPU 设备分片后预留给 KV Cache 的可用 HBM 为 `96 GiB`：
1. 全局块池总共有多少个物理块 `num_blocks`？
2. 若同时运行 512 条长度均为 8K（8,192 tokens）的序列，总共消耗多少个物理块？HBM 占用率是多少？
3. 若将 `block_table` 静态定形为 `[512, 1024]`（`int32`），这张页表本身仅占用多少 HBM？为什么宁可用 `-1` 填充也绝不动态缩小它？

**参考解答**：
1. 单页大小 $= 256 \times 15{,}360\text{ B} = 3{,}932{,}160\text{ B} = 3.75\text{ MiB}$。可用容量 $96\text{ GiB} = 98{,}304\text{ MiB}$，因此：
   $$\text{num\_blocks} = \left\lfloor \frac{98{,}304}{3.75} \right\rfloor = \mathbf{26{,}214\text{ 个物理块}}$$
2. 每条 8K 序列需 $8{,}192 / 256 = 32$ 块，512 条并发序列共需 $512 \times 32 = \mathbf{16{,}384\text{ 块}}$（占用 $60\text{ GiB}$），占 96 GiB 块池的 $62.5\%$，仍有约 $36\text{ GiB}$ 余量支撑长度波动与前缀缓存。
3. `[512, 1024]` 的 `int32` 页表仅占 $512 \times 1{,}024 \times 4\text{ B} = \mathbf{2\text{ MiB}}$（不到 HBM 的 0.002%）。保持其形状静态不变可使 XLA 编译图缓存 100% 命中，避免因并发流数增减触发数秒级的重新编译停顿。

{% enddetails %}

{% details 练习 2：为什么 Fused MoE Decode 仅在低并发下优于 SparseCore Gather + GMM v2？ %}

**问题**：在 Qwen 3.5 397B（EP=8，每卡 64 个专家，`d_model = 4096`，BF16 激活）上，分析从 `B = 32` 增长到 `B = 1024`（每卡全局视角 `8192` tokens）时，为什么不能继续沿用把所有 `(token, expert)` 激活常驻 VMEM 的 Weight Streaming 策略？

**参考解答**：
1. **VMEM 容量硬上限**：当 $B = 32$、$k = 10$ 时，全局激活对 `[320, 4096]` 仅占 `2.5 MiB`，轻松常驻 64 MiB VMEM；一旦升至 `8,192` tokens（81,920 对），全部激活高达 `640 MiB`（即便只算本地 12.5% 也达 `80 MiB`），彻底溢出单核 VMEM。
2. **权重复用率反转**：当 $B = 32$ 时，每个活跃专家平均仅分到 1.3 个 Token，无法组成高算术强度矩阵乘，流式加载活跃权重并跳过超过 50% 的冷专家是核心收益；当 `8,192` tokens 到来时，几乎全部 64 个本地专家均被高度激活且每个专家汇聚约 `160` 个 Token——此时跳过冷专家的收益归零，反而必须通过 SparseCore Gather 按专家聚拢 Token，才能让 TensorCore `GMM v2` 以大 `M` 维度复用每一份专家权重，进入 Compute-Bound 满载状态。

{% enddetails %}

{% details 练习 3：GLM 5.2 稀疏注意力中，RoPE 4-Token 打包与 DCP 通信量估算 %}

**问题**：
1. 在 `sc_csa_gather` 中，若不对 `rope_out` 做 4-Token 打包，而是 1 Token 占满 1 行 128 个 `u32` 通道，每个 512-Token Chunk 会多消耗多少 HBM 中转带宽（读+写）？
2. 在 8 路 DCP（$P_{\text{dcp}} = 8$）执行分布式 Sparse MLA 时，对 1 个 512-Token Chunk（32 头，输出维度 512，BF16），交换统计量 $(m_r, \ell_r)$（FP32）与输出 `All-Reduce` 各涉及多少本地数据体量？相比把 2,048 条原始压缩 KV（512 B NoPE + 128 B RoPE = 640 B/项）跨卡搬运缩减了多少倍？

**参考解答**：
1. 每个 Chunk 有 $512 \times 2{,}048 = 1{,}048{,}576$ 条 KV 项。4-Token 打包后 `rope_out` 占 $262{,}144 \times 512\text{ B} = \mathbf{128\text{ MiB}}$；若不打包则膨胀为 `512 MiB`，单次写出（SC）+ 读入（TC）合计多浪费 $(512 - 128) \times 2 = \mathbf{768\text{ MiB / chunk}}$ 的宝贵 HBM 带宽。
2. 在 DCP 中：
   - 统计量 $(m_r, \ell_r)$：每条查询每头 2 个 FP32 标量 $\implies 512 \times 32 \times 2 \times 4\text{ B} = \mathbf{128\text{ KiB}}$（微乎其微）；
   - 部分输出 $O_r$：`bf16[512, 32, 512]` $= 512 \times 32 \times 512 \times 2\text{ B} = \mathbf{16\text{ MiB}}$；
   - 若直接搬运原始 Top-2048 KV：$512 \times 2{,}048 \times 640\text{ B} = \mathbf{640\text{ MiB}}$。DCP 仅交换输出与标量，通信有效负载直接压低了 **$640 / 16.125 \approx 39.7\times$**！

{% enddetails %}

### 6.3 开源内核代码库与延伸文献

讲义列出的全部核心开源代码与技术论文索引如下，建议对照上文数据结构与流水线逐行精读源码：

- **vLLM – TorchTPU 生态入口**：
  - 官方技术博客：[Introducing TorchTPU (PyTorch Blog)](https://pytorch.org/blog/introducing-torchtpu/)
  - 主代码仓库：[vllm-project/vllm-torchtpu](https://github.com/vllm-project/vllm-torchtpu)
- **Qwen 3.5 核心 TPU Pallas 内核**：
  - 内核总目录：[src/vllm_torchtpu/kernels](https://github.com/vllm-project/vllm-torchtpu/tree/main/src/vllm_torchtpu/kernels)
  - Ragged Page Attention：[kernels/ragged_paged_attention](https://github.com/vllm-project/vllm-torchtpu/tree/glm-agentx/src/vllm_torchtpu/kernels/ragged_paged_attention)
  - Fused MoE Decode：[kernels/fused_moe](https://github.com/vllm-project/vllm-torchtpu/tree/glm-agentx/src/vllm_torchtpu/kernels/fused_moe)
  - Grouped GEMM（Megablox / GMM v2）：[kernels/megablox](https://github.com/vllm-project/vllm-torchtpu/tree/glm-agentx/src/vllm_torchtpu/kernels/megablox) 与 [tpu-inference/megablox/gmm_v2.py](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/megablox/gmm_v2.py)
  - SparseCore Gather / Reduce：[kernels/sparse_core](https://github.com/vllm-project/vllm-torchtpu/tree/glm-agentx/src/vllm_torchtpu/kernels/sparse_core)
  - Fused Conv1D + GDN：[kernels/gdn](https://github.com/vllm-project/vllm-torchtpu/tree/glm-agentx/src/vllm_torchtpu/kernels/gdn)
- **DCP GLM 5.2 稀疏注意力内核**：
  - TopK Indexer（`StreamIdxTC` + `sc_topk`）：[streamindex_topk.py](https://github.com/vllm-project/vllm-torchtpu/blob/glm-agentx/src/vllm_torchtpu/kernels/deepseek_v4/streamindex_topk/streamindex_topk.py)
  - Sparse MLA（`sc_csa_gather` + `MLA-sparsecore`）：[kernels/mla/sparse](https://github.com/vllm-project/vllm-torchtpu/tree/glm-agentx/src/vllm_torchtpu/kernels/mla/sparse)
- **核心论文与基准评测**：
  - PagedAttention：[Efficient Memory Management for Large Language Model Serving with PagedAttention (arXiv:2309.06180)](https://arxiv.org/abs/2309.06180)
  - Ragged Page Attention (TPU)：[arXiv:2604.15464](https://arxiv.org/abs/2604.15464)
  - Fused MoE (TPU)：[arXiv:2611.17857v1](https://arxiv.org/pdf/2611.17857v1)
  - 性能基准与架构解析：[SemiAnalysis TPU InferenceX](https://inferencex.semianalysis.com/blog/tpu-inferencex-full-steam)、[GLM 5.2 IndexShare](https://sebastianraschka.com/blog/2026/glm-5-2-indexshare.html)、[InferenceX GLM 5.2](https://inferencex.semianalysis.com/infx/inference/glm-5-3)
