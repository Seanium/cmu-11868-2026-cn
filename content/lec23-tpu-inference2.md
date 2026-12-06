本讲为 Google 工程师 Srinath Mandalapu 主讲的 TPU 大模型推理优化下篇（承接 [Lecture 22：TPU 上的 LLM 推理优化（上）](../lec22-tpu-inference1/)），聚焦 vLLM-TorchTPU 在 Qwen 3.5 397B 与 GLM-5.2 744B 生产级推理中的核心调度策略与底层 Pallas 核函数设计，依次深入剖析连续批处理与混合打包、分页 KV Cache 与 Ragged Page Attention（RPA / BatchedRPA）、面向分布式 MoE 的 SparseCore Gather / Grouped GEMM / 权重流式融合解码、融合 Conv1D + GDN（Gated DeltaNet）核函数、AgentX 智能体负载特征，以及基于 TensorCore 与 SparseCore 异构流水线协同的 Top-K Indexer、CSA Gather、Sparse MLA 与分布式上下文并行（DCP）。

## 一、连续批处理、混合打包与吞吐基准

### Slide 01 · 连续批处理与混合模式打包

![Slide 01：连续批处理与混合模式打包](/assets/slides/lec23-tpu-inference2/slide-01.jpg)

- **混合模式执行**（Mixed-Mode Execution）：
  - 将**计算密集型 Prefill**（compute-bound Prefill）与**访存密集型 Decode**（memory-bound Decode）压入同一个执行步（execution step）中协同运行。
  - 调度器不再将提示词摄入（prompt ingestion）与词元生成（token generation）拆分到相互隔离的独立批次中执行，而是将两者打包在同一批次中合并处理。
- **连续批处理**（Continuous Batching，零空闲气泡）：
  - 已完成的序列立即退出批次——新到达的请求在紧接着的下一个执行步即可接管释放出的槽位，从而彻底消除尾部延迟气泡（tail-end latency bubbles）。
- **调度器硬边界**（`max_batched_tokens = 8,192`）：
  - 单步总词元数满足配置约束：
    $$\sum(\text{Active Decode Tokens}) + \sum(\text{Chunked Prefill Tokens}) \le 8{,}192$$
  - **优先级 1**：优先为所有活跃的 1-token Decode 请求分配预算（保障低词元生成延迟）。
  - **优先级 2**：将剩余词元预算切分为分块预填充（Chunked Prefill）的提示词块，以充分打满 TPU 计算核心的算力利用率。

---

### Slide 02 · 吞吐量与并发度基准测试

![Slide 02：吞吐量与并发度基准测试方法](/assets/slides/lec23-tpu-inference2/slide-02.jpg)

- **帕累托前沿权衡**（Pareto Frontier Trade-Off）：
  - **系统效率**：芯片级聚合吞吐量（`Tokens/Chip/Sec`）。
  - **用户体验**：单流生成速率 / 交互响应度（`Tokens/Sec/User`）。
  - **优化目标**：在保持亚秒级词元延迟的前提下，最大化单芯片词元处理密度。
- **非对称负载画像**（Workload Asymmetry Profiles）：
  - **8K Prefill / 1K Decode**：重输入型负载，重点压测计算受限的分块预填充（Chunked Prefill）性能。
  - **1K Prefill / 8K Decode**：长输出型负载，重点压测高并发解码阶段的内存带宽利用率（MBU）。
- **并发扩展阶梯**（Concurrency Scaling Ladder）：
  - 依次扫描 $64 \to 128 \to 256 \to 512$ 路并发流，以充分暴露显存分页碎片问题与核心算力饱和拐点。

---

### Slide 03 · 帕累托前沿：词元吞吐量与交互速度对比（Qwen 3.5 397B）

![Slide 03：Qwen 3.5 397B 吞吐量与交互度帕累托前沿曲线](/assets/slides/lec23-tpu-inference2/slide-03.jpg)

- **核心结论**：
  - 在 **Qwen 3.5 397B**（FP8 精度、8K 输入 / 1K 输出、未开启 MTP）基准测试中，帕累托前沿曲线刻画了单加速器词元吞吐量（纵轴，`tok/s/accelerator`）与用户交互速率（横轴，`tok/s/user`）之间的权衡关系。
  - 运行 **vLLM** 的 **TPU v7x** 在峰值吞吐量上达到或超过了运行 **SGLang** 的 **NVIDIA B200** 与 **B300**，突破 **9,000+ tokens/accelerator**，并在整条延迟曲线上保持强竞争力。
- **图表细节解析**：
  - 曲线包含三条对比轨迹：`B300 (SGLang)`（浅绿）、`B200 (SGLang)`（深绿）与 `TPU7x (vLLM)`（蓝色）。
  - 在左侧高吞吐区（约 $18\text{ tok/s/user}$），`TPU7x (vLLM)` 峰值攀升至约 $9{,}400\text{ tok/s/accelerator}$，高于 B200/B300 约 $8{,}900\text{ tok/s/accelerator}$ 的峰值；随着并发度降低、交互速度提高至 $130+\text{ tok/s/user}$，TPU v7x 曲线贴近 B200/B300 平滑下降。
- **参考来源**：[SemiAnalysis InferenceX: TPU Full Steam](https://inferencex.semianalysis.com/blog/tpu-inferencex-full-steam)

---

## 二、KV Cache 分页管理与 Ragged Page Attention（RPA）

### Slide 04 · 章节导引：Ragged Page Attention

![Slide 04：Ragged Page Attention 章节封面](/assets/slides/lec23-tpu-inference2/slide-04.jpg)

- 本节进入 **Ragged Page Attention（RPA）** 专题，从 KV Cache 内存瓶颈与 PagedAttention 机制出发，完整拆解 vLLM 调度器与 TPURunner 的分工、RPA 异步流水线内核实现以及多通道并行加速的 BatchedRPA。

---

### Slide 05 · 什么是 KV Cache？

![Slide 05：KV Cache 原理、两阶段执行与 Qwen 3.5 显存占用测算](/assets/slides/lec23-tpu-inference2/slide-05.jpg)

- **KV Cache 基础原理**：
  - 跨注意力计算步复用历史词元的 Key 与 Value 状态向量。
  - 消除自回归生成过程中的 $O(N^2)$ 重复计算，实现高速词元生成。
- **两阶段执行模式**：
  - **Prefill（预填充）**：并行处理完整输入提示词，填充初始 KV Cache。
  - **Decode（解码）**：每步仅生成一个新词元，并将新计算出的 K/V 向量按序追加至缓存末尾。
- **推理服务瓶颈**：
  - 缓存占用随批大小与上下文长度线性增长，规模为 $O(B \times L)$。
  - 动态内存碎片化直接限制了推理服务器的最大并发度与整体吞吐量。
- **Qwen 3.5 在 8K 上下文下的显存占用**（FP8 精度）：
  - **15 层 Gated Attention**（占全部层数的 25%，其余 75% 为线性注意力 GDN 层）：单词元 KV 开销为
    $$2\,(K+V) \times 15\text{ layers} \times 2\text{ KV heads} \times 256\,d_{\text{head}} = 15{,}360\text{ bytes/token}\quad(\text{FP8})$$
  - **8K 上下文占用**（8,192 tokens）：$8{,}192 \times 15{,}360\text{ bytes} = 120\text{ MiB}$ / 用户序列。
- **右侧流程示意图解析**：
  - 上半部（Prefill）：整个 `prompt` 矩阵与权重 $W_Q, W_K, W_V$ 相乘，生成的 $K, V$ 矩阵写入中央 `KV Cache`，同时计算 $A = \text{softmax}(QK^T)$ 并与 $V$ 相乘输出。
  - 下半部（Decoding）：每个 `new token` 仅产生单行 $Q, K, V$；新生成的 $K, V$ 分别与从 `KV Cache` 读出的历史 $K, V$ 拼接（`concat`）并回写更新缓存，随后执行注意力计算并在 `loop` 中循环迭代。

---

### Slide 06 · LLM 内存管理的核心挑战

![Slide 06：变长序列预分配导致的显存碎片与利用率困境](/assets/slides/lec23-tpu-inference2/slide-06.jpg)

- **KV Cache 基础**：跨生成步缓存 Key/Value 向量，以避免二次方级别的重复计算。
- **内存碎片化**（Memory Fragmentation）：固定尺寸的预分配缓冲区（fixed, pre-allocated buffers）在面对变长请求时会留下大量未使用的显存空洞。
- **冗余复制**（Redundant Duplication）：通用的系统提示词（system prompts）与共享前缀在多路并发流之间被重复存储多份。
- **并发上限受制**（Concurrency Limits）：显存过快耗尽限制了最大批大小（batch size），导致底层硬件计算单元长期处于欠饱和状态。
- **吞吐量损失**（Throughput Loss）：高昂的显存开销压低了词元生成速率并推高了请求延迟。
- **右侧图示解析**：纵轴为批维度 $B$（4 条不同长度的并发序列），横轴为序列最大长度（`Sequence length`）；每条序列均按最大长度预留连续空间，浅灰色的大片区域即为被白白浪费的 `Unused memory`。

---

### Slide 07 · PagedAttention：高效的 KV Cache 分页管理

![Slide 07：PagedAttention 固定块切分、非连续物理存储与页表映射](/assets/slides/lec23-tpu-inference2/slide-07.jpg)

**解决 LLM 显存低效问题的四大机制**：

- **固定大小分块**（Fixed-Size Block Partitioning）：将连续的 KV Cache 逻辑空间切分为小而固定大小的内存块（page / block）。
- **非连续物理存储**（Non-Contiguous Storage）：在非连续的物理显存池中按需动态分配缓存块，彻底消除外部碎片与大规模预留浪费。
- **按需块级读取**（On-Demand Block Retrieval）：在注意力计算阶段仅拉取当前序列实际所需的离散 KV 块。
- **服务收益**（Serving Impact）：最大限度压缩闲置显存余量，直接释放更大批大小与更高的在线服务吞吐量。
- **右侧页表映射图示解析**：
  - 物理显存池按块编号 `0` 到 `11` 组织为全局 **PageTable**；4 条变长序列的逻辑块通过 **PageSequence** 映射到离散物理页：
    - `Sequence 0`: `page_indices = [0, 1, 2, 4, 5, 6]`
    - `Sequence 1`: `page_indices = [7]`
    - `Sequence 2`: `page_indices = [3, 8]`
    - `Sequence 3`: `page_indices = [9, 11]`
  - 仅在每条序列的最后一个物理页中存在极少量页内尾碎片，空闲页（如块 `10`）随时可供任意序列分配。
- **参考论文**：[vLLM / PagedAttention (arXiv:2309.06180)](https://arxiv.org/abs/2309.06180)

---

### Slide 08 · KV Cache 管理架构：vLLM 调度器 vs. TPURunner

![Slide 08：vLLM 中央调度器与 TPURunner 设备物理运行时的职责边界](/assets/slides/lec23-tpu-inference2/slide-08.jpg)

| 维度 | vLLM 中央调度器（Host 逻辑控制面） | TPURunner / KVCacheManager（Device 物理运行时） |
| :--- | :--- | :--- |
| **容量与预分配** | 计算总块池容量：$\text{Available TPU HBM} / \text{Bytes per Block}$（每块字节数由 $\text{tokens} \times 2\,\text{KV heads} \times d_{\text{head}}$ 决定） | 启动时在 HBM 静态预分配统一 KV 张量：`[num_blocks, block_size, n_kv_heads, d_head]` |
| **块表追踪与同步** | 维护空闲逻辑块 ID 池（`0` 至 `num_blocks - 1`） | 每步同步下发二维映射张量：`block_table[batch_size, max_blocks] -> [block_id_0, ...]` |
| **动态分配与静态形状** | 在 Prefill/Decode 序列增长时按需分配块；序列结束（EOS）时立即回收块 ID | 采用固定静态数组形状 `[max_num_seqs, max_blocks_per_seq]`（如 `[32, 1024]`）以避免 XLA 反复重编译；非活跃槽位以 `-1` 填充 |
| **前缀缓存与地址解析** | 对块内词元内容计算哈希并映射到已有块 ID，跨请求复用共享前缀物理页 | 将逻辑块 ID 直接翻译为物理 TPU 显存偏移：$\text{HBM Address} = \text{block\_id} \times \text{block\_stride}$ |

---

### Slide 09 · Ragged Page Attention（RPA）核心设计

![Slide 09：Ragged Page Attention 混合批处理与双缓冲异步流水线设计](/assets/slides/lec23-tpu-inference2/slide-09.jpg)

- **统一混合批处理**（Unified Mixed-Batch Processing）：同一批次内包含异构序列，核函数逐条顺序处理：
  - **Decode**：1 个查询词元（`bq_sz = 1`），关注全部历史 KV 上下文以及 1 个新生成的 KV 词元。
  - **Prefill / Chunked Prefill**：多个查询词元（`bq_sz > 1`，例如 `128`）携带新 KV 词元，可附带或不附带历史 KV 上下文。
- **分块平铺执行**（Block-Tiled Execution，参数 `bq_sz`, `bkv_sz`）：将输入查询与非连续分页 KV 历史切分为离散计算块（例如 `bq_sz` $\in \{1, 128\}$，`bkv_sz = 512`）。
- **全双缓冲与计算通信重叠**（Full Double-Buffering & Compute Overlap）：
  - **异步预取**（Async Prefetch）：当 TensorCore 在当前块上执行注意力计算 $B_o = \text{SM}(b_q b_k^T)\,b_v$ 时，后台同步预取下一组 `bq` 与 `bkv` 数据块。
  - **流水线回写**（Pipelined Writeback）：在后续计算进行的同时，并发地将注意力输出 `bo` 写回 HBM，并将新生成的 KV 词元更新写入分页缓存。
- **右侧 `(c) RPA Design` 架构图解析**：
  - 顶部为二维网格表示的 `Paged KV Cache`，通过 `Fetch bkv from cache` 异步预取至 `bkv for prefetch` 槽位，计算时切换至 `bkv for attention`，并拆分为 `bk, bv` 送入 TensorCore（`Compute on TC`）；同时右侧 `Ragged KV` 将新 KV 经 `Fetch bkv from new kv` 并入末尾块，并沿虚线 `Update new kv to cache` 写回物理页。
  - 左侧 `Ragged Q`（由不同长度请求 `R1, R2, R3, R4` 紧致拼接而成）经 `Prefetch next bq` 进入 `bq for prefetch` / `bq for attention` 双缓冲并 `Load bq` 送入计算区。
  - 底部结果从 `bo for attention result` 切换至 `bo for output to HBM`，经 `Send prev bq` 写回紧致的 `Ragged Output`。

---

### Slide 10 · 实例：RPA 核函数 Decode 阶段的输入与输出张量

![Slide 10：RPA Decode 核函数输入输出张量规格与硬件布局表](/assets/slides/lec23-tpu-inference2/slide-10.jpg)

本页以 64 路并发解码为例，完整给出 RPA 核函数全部 9 个输入/输出张量的形状、数据类型及 TPU 硬件布局映射：

| 张量名称（Tensor Name） | 形状 / 维度（Shape） | 数据类型（Dtype） | 功能映射与硬件布局（Functional Mapping & Hardware Layout） |
| :--- | :--- | :--- | :--- |
| `Query Tensor` | `[2, 64, 8, 2, 256]` | `bf16` | 64 条序列各 1 个新词元；最外层维度 `2` 对应 2 个 KV 头，内层 `(8×2)` 将每个 KV 头对应的 16 个 Q 头打包进 32-bit 通道。 |
| `Fresh KV Input` | `[64, 1, 4, 256]` | `fp8` | 当前步新生成的 K/V 投影；将 4 个元素 `(K0, V0, K1, V1)` 打包进 32-bit 向量内存字（word）。 |
| `KV Cache` | `[114863, 256, 1, 4, 256]` | `fp8` | 全局 HBM 分页池（共 114,863 页，每页 256 词元），存放打包后的历史上下文。 |
| `KV Lengths` | `[64]` | `int32` | 运行时序列长度数组，追踪每条请求的上下文增长（例如从 8,192 增至 9,216 tokens）。 |
| `Page Indices` | `[36864]` | `int32` | 展平后的物理 HBM 块指针数组（`64 seqs × 576 max pages`）。 |
| `Cum. Query Len` | `[65]` | `int32` | 查询长度前缀和偏移（`[0, 1, 2, ..., 64]`），严格界定单词元解码边界（`qlen = 1`）。 |
| `Distribution` | `[3]` | `int32` | 批次构成标志位，用于标识纯 Decode 模式从而跳过因果掩码（causal masking）计算。 |
| `Output Attention` | `[2, 64, 8, 2, 256]` | `bf16` | 注意力计算结果输出；与输入 `Query Tensor` 缓冲区建立别名（alias），实现原地覆写（in-place overwrite）。 |
| `Updated KV Cache` | `[114863, 256, 1, 4, 256]` | `fp8` | 全局 HBM 页池原地更新，将本步新生成的 K/V 词元直接插入其目标物理块。 |

---

### Slide 11 · RPA 解码全流程走查：请求 $R_1$ 的执行过程

![Slide 11：请求 R1 在 9106 历史上下文上的 RPA 分块流水执行示意](/assets/slides/lec23-tpu-inference2/slide-11.jpg)

- **序列配置**（$R_1$）：单解码词元（`bq_sz = 1`，32 个 Q 头 / 2 个 KV 头），需查询长达 **9,106 词元**的历史上下文（按 256 tokens/页折算为 $\lceil 9{,}106 / 256 \rceil = 36$ 个非连续物理页）。
- **流水线上下文处理**（`bkv_sz = 4096`，即每次处理 16 页）：
  - **Chunk 1 与 Chunk 2**（词元范围 $0 \dots 8191$）：并行预取并计算前两个 16 页大块（每块 4,096 词元）。
  - **Chunk 3**（词元范围 $8192 \dots 9105$ + 新 KV）：加载剩余的 914 个历史上下文词元，并将新词元 `KV[1, 4, 256]` 并入最后一步注意力计算中。
- **重叠尾声**（Overlapped Epilogue）：在下一计算周期进行的同时，并发地将注意力输出 $B_o$ 流式写回 HBM，并将新的 KV 词元插入分页缓存的第 36 个物理页。
- **右侧图示解析**：对比了 `R1 (KV len: 9106)`（粉色页）与 `R2 (KV len: 9104)`（蓝色页）在 `KV Cache: [2304, 16, 1, 4, 256]` 中的非连续物理页分布（两者均占 36 页）；下方展示 `Q[2, 1, 8, 2, 256]` 与 3 个 `[4096, 1, 4, 256]` 分块的计算过程，第 3 块有效部分后紧接追加新生成的 `KV[1, 4, 256]`。

---

### Slide 12 · RPA 循环执行结构与异步 DMA 伪代码

![Slide 12：RPA 三层嵌套循环与异步预取回写伪代码](/assets/slides/lec23-tpu-inference2/slide-12.jpg)

本页以伪代码完整呈现 RPA 核函数内部的三层嵌套循环（外层 `bq_idx`、中层 `bkv_idx`、内层 `kv_head_idx`）及其与异步 DMA 预取/写回的精确同步点：

```python
for bq_idx in range(num_bq):
  # 预取下一个查询块 bq
  start_fetch_bq(next_bq_idx=bq_idx + 1)

  for bkv_idx in range(start_bkv_idx, end_bkv_idx):
    # 预取下一个键值块 bkv
    start_fetch_bkv(next_bkv_idx=bkv_idx + 1)

    # 等待当前 bq（仅在首个 bkv 步等待）和当前 bkv 块就绪
    if bkv_idx == start_bkv_idx:
      wait_fetch_bq(current_bq_idx=bq_idx)
    wait_fetch_bkv(current_bkv_idx=bkv_idx)

    # 当处于最后一个查询块且包含新 KV 词元时，异步触发 KV Cache 写回更新
    if is_last_query_block(bq_idx == num_bq - 1) and update_kv_cache:
      start_update_kv_cache(current_bkv_block)

    # KV 头内层循环：加载 VMEM 分块并执行 FlashAttention 计算
    for kv_head_idx in range(actual_num_kv_heads):
      bq_tile = load_bq(bq_idx, kv_head_idx)
      bk_tile, bv_tile = load_bkv(bkv_idx, kv_head_idx)
      flash_attention(bq_tile, bk_tile, bv_tile)

  # bkv 循环结束：归一化累加结果，等待上一输出块写回完成，再异步写出当前输出块
  final_output = acc_ref * reciprocal(l_ref)
  wait_send_bo(previous_output_buffer)

  # 将输出从累加器写入输出缓冲区并启动异步写回
  strided_store(out_bound_buffer, final_output)
  start_send_bo(current_output_block)
```

- **设计要点**：图中红框突出三层循环边界；在最内层 `flash_attention` 计算执行期间，下一轮的 `start_fetch_bkv`、`start_update_kv_cache` 以及上一轮的 `start_send_bo` 均在后台 DMA 引擎中并发推进，实现计算与 HBM 访存的深度掩盖。

---

### Slide 13 · XProf 性能剖析：RPA 核函数单步解码执行轨迹

![Slide 13：XProf 中 Qwen 3.5 单步解码的 15 层 RPA 核函数执行时间线](/assets/slides/lec23-tpu-inference2/slide-13.jpg)

- **全局时间线解析**：
  - 图中展示了单次解码步（总跨度约 **48.431 ms**）在 `/device:TPU:0` 与 `/device:TPU:1` 上的 XProf 轨迹。
  - 时间线上清晰标出 **15 个红框**（`RP`），精确对应 Qwen 3.5 架构中分布于各层间的 **15 层 Gated Attention** 的 RPA 核函数调用（其间穿插 GDN 线性注意力层与 MoE 层）。
- **单次核函数调用详情**（左下角红框展开）：
  - **算子名称**：`RPAd-p_16-bq_1_1-bkv_9216_9216.3`（Decode 模式，页块配置 16，查询块 `bq=1`，KV 块上限 `9216`）。
  - **单次执行耗时**（Wall Duration）：**426.286 μs**（约 0.426 ms）。
  - **源码定位**：`tpu_inference/kernels/ragged_paged_attention/v3/kernel.py:1868`。
  - **底层 HLO 签名关键特征**：调用目标为 `custom_call_target="tpu_custom_call"`，输入包含 `bf16[2,64,8,2,256]`（Query）、`f8e4m3fn[64,1,4,256]`（新 KV）与 `f8e4m3fn[114863,16,1,4,256]`（KV Cache），并通过 `output_to_operand_aliasing={{0}: (7, {}), {1}: (9, {})}` 显式声明输出张量与输入 Query 及 KV Cache 的原地内存别名，避免额外 HBM 拷贝。

---

### Slide 14 · BatchedRPA：多通道并行注意力

![Slide 14：BatchedRPA 静态 RPASchedule 二维调度表与多槽位并行执行](/assets/slides/lec23-tpu-inference2/slide-14.jpg)

- **最大化 MXU 利用率**：用跨批次槽位（例如每步并行执行 `Batch 0` 至 `Batch 7` 共 8 条通道）的多通道并行分块执行，取代传统 RPA 逐条序列串行处理的模式。
- **提前编译的静态调度表**（Ahead-of-Time `RPASchedule`）：将所有分块计算任务（$Q_j K_k^T V_k$）提前编译为一张二维元数据矩阵并直接加载至 SMEM，彻底消除运行时的控制流编排开销。
- **每步元数据描述符**（Per-Step Metadata Descriptors）：
  - **序列与分块 ID**：`s_idx`（序列索引）、`q_idx`（查询块索引）、`k_idx`（键块索引）、`is_last_k`（标记是否为最后一块键块），以及图示中的 `do_writeback`（是否将缓存写回 HBM）。
  - **内存指针与 DMA 描述**：
    - `dma_q [2]`：查询源偏移与长度 `{q_src: start_index, q_sz_task: token_count}`；
    - `dma_kv_cache [bkv_p_cache, 3]`：历史分页缓存读取三元组 `[src_hbm: page_index, dst_vmem: offset, spec: size_or_valid]`；
    - `dma_kv_new [bkv_p_new]`：新词元拉取与写回结构体 `Struct {fetch_hbm, fetch_vmem, wb_hbm, wb_vmem, flags}`。
  - **屏障字节计数**（Barrier Counts）：预先计算好每步的 DMA 传输总字节数（`total_wait_q_in`、`total_wait_kv_in`、`total_wait_kv_out`、`total_wait_o_out`），配合 `actual_steps` 驱动高效同步。

---

### Slide 15 · BatchedRPA 实例：32 路并发解码请求

![Slide 15：32 路解码请求在 8 并行槽位下的 BatchedRPA 调度与 XProf 轨迹](/assets/slides/lec23-tpu-inference2/slide-15.jpg)

- **负载与调度编排**（Workload & Schedule）：
  - **32 条解码序列**：每条序列上下文长度为 4,096，KV 分块尺寸 `bkv_sz = 3,072`（每条序列需划分为 2 个 KV 块），全批次共产生 $32 \times 2 = 64$ 个分块任务。
  - **8 个并行批次槽位**：调度为 $64 / 8 = 8$ **个执行步**（steps）。
    - 例如 Step 0 同时并行执行 `4 seqs × 2 blocks = 8` 个并行任务。
- **底部 XProf 轨迹解析**：
  - 时间线上部显示主 Pallas 核函数 `RPAd-anh-p256-b8-q1-k3072.1`（耗时约 30 余微秒）；红框内 `XLA TraceMe` 轨道清晰呈现出 8 个连续紧致排列的 `ep_run_...` 绿色执行步，前方紧跟首个预取等待步 `ep_w...`，后端衔接输出收尾与下一阶段的 `rpa_metadata_schedule.3` 调度表生成，几乎不存在空闲间隙。

---

## 三、分布式 MoE 算子：SparseCore Gather、GMM 与融合解码

### Slide 16 · 章节导引：MoE 算子流水线

![Slide 16：MoE 算子流水线章节封面](/assets/slides/lec23-tpu-inference2/slide-16.jpg)

- 本节深入解析 TPU 上大规模混合专家模型（MoE）的核心四步执行链路：**Permute（词元重排分发）+ GMM（分组矩阵乘）+ UnPermute（逆重排）+ Reduce（加权归约）**，以及针对低并发解码场景的零重排融合核函数。

---

### Slide 17 · MoE 执行流：Attention DP 到 MoE EP/TP

![Slide 17：8 路设备上 Attention DP 切换至 MoE EP/TP 的端到端数据流](/assets/slides/lec23-tpu-inference2/slide-17.jpg)

本页以 8 路并行设备（$N=8$）为例，展示从数据并行（DP）注意力输出进入专家并行/张量并行（EP/TP）MoE 层再恢复 DP 布局的完整张量形状演进：

1. **本地注意力输出**（Local Attention Output）：每台设备持有局部输出 `(B/N, D)`。
2. **FP8 All-Gather**：在通信域内执行 FP8 精度全收集，各设备获得全局词元激活 `(B, D)`。
3. **词元重排 / 分发**（Token Permute / Dispatch）：按专家路由结果将激活扩展并重排为 `(B × k, D)`（图中标注为 `FP8 Permute`）。
4. **上投影分组矩阵乘**（Grouped GEMM Up）：执行各本地专家的门控与上投影计算，输出 `(B × k, H)`。
5. **下投影分组矩阵乘**（Grouped GEMM Down）：将中间表示投影回隐藏维度，输出 `(B × k, D)`。
6. **词元逆重排**（Token Unpermute）：将专家输出结果映射回原始词元顺序 `(B × k, D)`。
7. **加权专家归约**（Weighted Expert Reduce）：按路由权重对同一词元的多个专家输出求和，压缩回 `(B, D)`。
8. **Reduce-Scatter**：执行规约散射集合通信，每台设备取回属于自身数据并行分片的最终输出 `(B/N, D)`。

---

### Slide 18 · 分布式 MoE 中的不规则收集（Ragged Gather）瓶颈

![Slide 18：朴素 JAX Gather 在 512 专家分布式 MoE 中的 87.5% 带宽浪费问题](/assets/slides/lec23-tpu-inference2/slide-18.jpg)

- **负载与切分配置**（Workload & Sharding）：
  - 8 台设备 × 每设备 1,024 词元 = 全局激活矩阵 $X$，形状为 `bf16[8192, 4096]`。
  - Top-$k = 10$ 路由共产生 **81,920** 个（词元，专家）配对。
  - 每台设备仅托管 512 个专家中的 **64 个本地专家**（仅占全部词元配对的 $1/8$，即 **12.5%**）。
- **朴素 JAX 实现的性能瓶颈**（The Naive JAX Bottleneck）：
  - 经排序后的路由索引将属于本地专家的数据映射到 `raw_indices[81920]` 中的一个动态切片区间 `[start, end)`。
  - 受限于静态编译器的形状约束，必须为输出静态分配完整的 `[81920, 4096]` 缓冲区。
  - 默认的 JAX 索引操作 `X[raw_indices]` 会无差别地从 HBM 读取全部 81,920 行，导致 **87.5% 的 HBM 带宽被白白浪费**，单次耗时高达 **894 μs**。
- **右侧图示解析**：展示了 `ragged_gather` 操作——输入 `x[8192, 4096]` 与索引向量 `raw_indices[81920]` 中仅有蓝色 `[start, end)` 区间对应有效本地专家数据，目标输出 `output[81920, 4096]` 中也只需填充该段蓝色 `Valid Data`。

---

### Slide 19 · SparseCore 分块策略与 `pl.Indirect` 内存分解

![Slide 19：SparseCore 硬件拓扑、层级分块与 2:1 子字位打包机制](/assets/slides/lec23-tpu-inference2/slide-19.jpg)

- **硬件拓扑**（Hardware Topology）：
  - 通过 `pl.kernel` 在 **2 个 SparseCore × 16 个向量子核（Vector Subcores）= 32 个向量子核**上并行执行。
  - 片上局部工作区：每个子核拥有 **512 KiB 私有 VMEM**（全芯片片上总计 **16 MiB**）。
- **层级负载分块**（Hierarchical Workload Tiling）：
  - 将全局 81,920 个索引切分为每块 **2,048 个索引**的宏块（即 32 个子核 × 每子核 64 个索引）。
  - **`pl.Indirect` 间接内存解析**：发起并行非连续 DMA 读取，直接从 HBM 中拉取 16 条离散分布的词元行至 VMEM。
  - **2:1 子字位打包**（2:1 Sub-Word Bit Packing）：将 16 条逻辑 `bf16` 行在每个列步长压缩打包为 8 个物理 32-bit 字（布局 `T(8, 128)(2, 1)`），以严格维持硬件向量对齐。
- **右侧双图解析**：
  - 上图描绘 SparseCore 硬件微架构：Scalar Subcore（配 SMEM）与 16 个 Vector Subcore（各自拥有私有 VMEM，并共享顶层 `Shared VMEM`）通过 SIMD Lane 与双向 DMA 连接到底层 HBM，旁侧并列运行 TensorCore（TC + VMEM）。
  - 下图展示 `Indices[81920]` 到 `output[81920, 4096]` 的分块映射：每个 `Block` 内由 1 个子核负责 64 行（拆分为 4 个 16 行 `Row Chunk`），列维按 `Col Chunk (2048)` 拆为 2 块，形成 `(4, 2)` 内部网格（`Grid(0, 0)` 至 `Grid(3, 1)`），借助间接寻址从 `X bf16[8192, 4096]` 抓取离散行写入目标区间。

---

### Slide 20 · SparseCore（SC）Gather 的 XProf 执行轨迹

![Slide 20：SparseCore Ragged Gather 内核的 XProf 多子核流水线剖析](/assets/slides/lec23-tpu-inference2/slide-20.jpg)

- **运行参数与流水结构**：
  - 有效切片范围：`start, end = 4096, 12288`（共 8,192 条有效索引，对应 $8192 / 2048 = 4$ 个外层宏块）。
  - **外层流水线**（Outer pipeline）：共 **4 次迭代**（图中 `TEC 0` 轨道上用 4 个红框清晰标出 4 段 `ep_run_kernel`）。
  - **内层流水线**（Inner Pipeline）：网格尺寸为 `(64/16, 4096/2048) = (4, 2)`，即每个外层宏块内部包含 **8 次子迭代**（图中蓝框框出第 1 次外层迭代内的 8 个小格）。
  - 视图仅展示 32 个子核中的前 5 个（`TEC 0` 至 `TEC 4`）。
- **性能跃升**：从顶部 `Framework Name Scope` 红框标注可见，`sc_ragged_gather_v2` 整次执行耗时仅 **93.785 μs**，相比 Slide 18 朴素 JAX Gather 的 894 μs 实现了近 **9.5 倍加速**。

---

### Slide 21 · MoE 执行流总览：Attention DP 到 MoE EP（XProf 全景）

![Slide 21：Attention DP 到 MoE EP 在 8K/1K Prefill 512 并发下的 XProf 全景轨迹](/assets/slides/lec23-tpu-inference2/slide-21.jpg)

1. **词元分发**（Token Dispatch，SC Gather）：对词元激活与路由信息执行 All-Gather；随后由 SparseCore 按专家 ID 将路由至本地专家的词元分组并紧凑打包。
2. **TensorCore 分组矩阵乘**（TensorCore GMM，`gmm`）：执行融合的“上投影 + 激活函数（SiLU / SwiGLU）”，随后执行下投影计算。
3. **本地与全局归约**（Local & Global Reduction）：SparseCore 在片上局部累加同一词元的多个专家输出；最后通过 Reduce-Scatter / All-Reduce 恢复数据并行（DP）布局。
- **右侧 XProf 轨迹解析**（8K/1K Prefill，512 并发，总窗口约 2.787 ms）：
  - 上半部为 TensorCore 轨道，红框标出连续执行的两个 `GMM Kernels`（Up 与 Down 投影）；
  - 下半部为 SparseCore 轨道，粉框为前后集合通信（`all-gather` 与 `reduce-scatter`），中间两个蓝框紧贴 GMM 前后，分别对应 `SC Gather Kernel` 与 `SC Gather Reduce Kernel`，清晰体现了 TensorCore 计算与 SparseCore 稀疏访存的紧密衔接。

---

### Slide 22 · 分组矩阵乘法（Group Matrix Multiplication，GMM）

![Slide 22：MoE 不规则批次维度 M 上的融合门控上投影 GMM 与 XProf 耗时](/assets/slides/lec23-tpu-inference2/slide-22.jpg)

- **核心特征**：MoE 路由向每个专家发送的词元数量并不固定，因此批维度 $M$ 呈不规则（ragged）分布。
- **图中计算与 XProf 细节解析**：
  - 上方 XProf 轨迹（总耗时 **365.11 μs**）展示连续执行的两次 `gmm_v2` 核函数：
    - 红框为融合门控上投影：`gmm_v2-g_64-m_81920-k_4096-act_silu-n_2048-tm_128-tk_4096-tn_1024`；
    - 蓝框为下投影：`gmm_v2-g_64-m_81920-k_1024-act_None-n_4096-tm_128-tk_1024-tn_4096`。
  - 下方红框放大解析融合上投影逻辑：输入 `X[81920, 4096]` 中仅有 `[start, end)` 区间为本地 64 个专家的有效数据（由 `group_counts[512]` 与 `Device start expert id` 界定），与融合权重 `W_fused = Wgate + Wup`（形状 `[64, 4096, 2048]`）相乘并内联执行门控激活：
    ```python
    X_fused = GMM(X[81920, 4096] @ W_fused[64, 4096, 2048])
    x_1, x_2 = split(X_fused, axis=-1)
    X_gated = SiLU(x_1) * x_2  # -> [81920, 1024]
    ```

---

### Slide 23 · 基于 `pltpu.emit_pipeline` 的不规则 MoE 分块

![Slide 23：使用 pltpu.emit_pipeline 与 BoundedSlice 实现零填充不规则 MoE GMM 分块](/assets/slides/lec23-tpu-inference2/slide-23.jpg)

1. **核函数入口**（`kernel_main`）：配置 `N, M, K` 三维计算网格，并分配 VMEM 与 SMEM 暂存缓冲区。
2. **动态元数据构建**（`fill_metadata`）：将各专家长度不一的词元切片（例如图示中的 120、124、90、160 行）映射到静态分块尺寸（`tile_m = 128`）上，生成每个分块对应的有效行范围 `(m_start, m_end)` 及所属专家 ID。
3. **流水线循环**（`emit_pipeline`）：自动编程序幕预取（prologue prefetching），并借助 `pl.BoundedSlice` 实现三缓冲 DMA，仅传输有效词元行而无需零填充（padding）。
4. **核心计算**（`inner_kernel`）：在 VMEM 中执行分块矩阵乘法，并内联融合激活函数（SiLU / SwiGLU）。
- **右侧分块图示解析**：输入 `[512, 4096]`（含 4 个专家，行数分别为 120、124、90、160）按 `tile_m = 128`、`tile_k = 1024` 切块；权重 `[4, 4096, 2048]` 按 `tile_k = 1024` 与左右两半 `tile_n = 512`（分别对应 `Wgate` 与 `Wup`）切块；融合计算后直接输出 `[512, 1024]`。
- **源码参考**：[vllm-project/tpu-inference · gmm_v2.py](https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/megablox/gmm_v2.py)

---

### Slide 24 · SparseCore 不规则收集-归约核函数（Ragged Gather-Reduce）

![Slide 24：SparseCore 2D 网格切分、前置压缩早退与两级分块归约核函数](/assets/slides/lec23-tpu-inference2/slide-24.jpg)

- **设计目标**：将稀疏的 GMM 输出 `[81920, 4096]` 压缩归约为稠密的 `[8192, 4096]`，将词元逆重排（un-shuffling）与加权求和卸载到 32 个 SparseCore 子核上执行。
- **二维网格拓扑**（2D Mesh Grid）：将工作负载按 `[16, 2]` 拓扑切分（每个子核处理 $5{,}120\text{ 行} \times 2{,}048\text{ 通道}$），避免局部 VMEM 溢出和寄存器溢写（register spills）。
- **前置紧致打包与提前退出**（Front-Packed Early Exit）：先在局部对有效掩码 `Valid Mask [81920]` 执行稳定 `argsort`，将所有有效行紧凑打包至数组前端，从而将外层循环上限收紧至 $\lceil \text{valid} / 64 \rceil$，直接跳过尾部空填充。
- **两级分块流水**（Two-Stage Tiling）：外层以 64 行宏块推进，内层通过 `(4, 16)` 网格（16 行 SIMD × 128 列条带）完成融合的权重缩放与累加归约。
- **右侧图示解析**：
  - 上半部：展示从 `GMM output [81920, 4096]` 经 `Indices [81920]` 与 `topk_weights [81920]`（每个 Token 对应 10 个专家权重）结合 `Valid Mask` 及其 `Arg Sort` 结果，将有效行加权归约写入 `output [8192, 4096]`（`Token 0` 至 `Token 8191`）。
  - 下半部：表格列出 32 个子核 `(0, 0)` 到 `(15, 1)` 各自负责的全局行区间（每 5,120 行一段）与列区间（`0..2047` 或 `2048..4095`）；右侧展示外层 64 行（4 × 16 行）与内层 `(4, 16)` 128 列块流水映射。

---

### Slide 25 · MoE 解码优化：专家权重流式传输（Expert Weight Streaming）

![Slide 25：低并发解码下消除词元重排的专家权重流式核函数设计](/assets/slides/lec23-tpu-inference2/slide-25.jpg)

- **低并发场景的优化契机**（Opportunity at Low Concurrency）：
  - 32 条解码序列 × Top-10 路由 = 仅 **320 个（词元，专家）配对**。
  - 在全部 512 个托管专家中，实际被激活的专家数量 $\le 320$；此时传统的词元排序、重排与收集（permute / gather）完全成为纯开销。
- **精简核函数执行流**（Streamlined Kernel Flow）：
  - **消除词元重排**（Eliminate Token Permute）：将全部激活直接常驻片上 `[320, 4096]`（零 gather / sort 开销）。
  - **仅流式加载活跃权重**（Stream Active Weights Only）：仅从 HBM 拉取被触发专家的权重（$W_{13}, W_2$），彻底跳过未激活的专家。
  - **片上 VMEM 归约**（On-Chip VMEM Reduction）：将矩阵投影与 Softmax 加权归约直接融合在局部片上内存中完成。
  - **单次 HBM 写回**（Single HBM Writeback）：仅将最终合并完成的序列状态 `[32, 4096]` 一次性刷回全局 HBM。

---

### Slide 26 · 融合 MoE 解码：EP 模式拓扑

![Slide 26：单主机 4 芯片 TP=8 Attention 与 EP=8 MoE 的融合解码执行拓扑](/assets/slides/lec23-tpu-inference2/slide-26.jpg)

本页展示了单主机 4 芯片（8 个 TPU 核心：`TPU 0` 至 `TPU 7`，红框标出 `TPU 0` 与 `TPU 1` 构成 `1 Chip`）在 **Attention TP=8 + MoE EP=8** 模式下的低延迟解码拓扑：

1. **请求分发**：单个请求（`Single Request`）同时广播至全部 8 个 TPU 核心。
2. **张量并行注意力**：每个核心负责 $1/8$ 注意力计算（`4 q_h, 1 kv_h`）。
3. **Attention All-Reduce**：跨 8 核执行全规约，汇聚完整注意力输出。
4. **专家并行融合 MoE**：每个核心托管 $1/8$ 专家（64 个专家，即 $1/8$ MoE），直接运行一体化的 **Fused GMM Up+Down** 核函数（零跨核 Token Permute）。
5. **MoE All-Reduce**：跨 8 核规约本地专家的部分和，直接汇总产出单条最终响应（`Single Response`）。

---

### Slide 27 · 融合 MoE 解码核函数微架构

![Slide 27：融合 MoE 解码核函数的三支柱架构与五阶段量化执行循环](/assets/slides/lec23-tpu-inference2/slide-27.jpg)

本页以三大核心支柱拆解融合 MoE 解码核函数的常驻暂存与量化执行流：

1. **常驻 VMEM 暂存**（Persistent VMEM Staging）：
   - **片上常驻批次**：针对 $M \le 256$ 的解码批次，将激活张量全程驻留于 VMEM。
   - **零词元 Gather/Ungather**：彻底避免动态路由重排与分支开销。
   - **动态 FP8 分块量化**：沿隐藏维 $K = 4096$ 切分为 8 个块（`kb 0` 至 `kb 7`），对输入激活 $X$ 实施分块 FP8 量化。
2. **异步权重环形 DMA**（Async Weight Ring DMA）：
   - **多缓冲环形队列**：采用深度为 3–6 槽位的多缓冲环隐藏 HBM 访存延迟。
   - **HBM 到 VMEM 双缓冲流式传输**：持续将活跃专家权重流式搬运至片上。
   - **异步预取流水线**：在执行当前专家 $j$（`Active j`）的同时，专家 $j+1$ 处于传输中（`In-Flight j+1`），专家 $j+2$ 进入排队预取（`Queued j+2`）。
3. **五阶段量化执行循环**（5-Stage Quantized Execution Loop）：
   - **全融合执行**：消除中间结果往返 VMEM/HBM 的读写开销；在零词元置换下原地完成缩放与掩码；通过直接远程 DMA（direct remote DMA）集成跨 Rank 输出归约。
   - **五阶段流水**：`1. Gate & Up MatMul` $\to$ `2. SwiGLU & Mask` $\to$ `3. Dynamic FP8 Cast` $\to$ `4. Down MatMul & Sum` $\to$ `5. Integrated Collective`。
- **关键架构创新总结**：零词元置换（Zero-Token Permutations）· 异步双缓冲（Asynchronous Double-Buffering）· 分块 FP8 量化（Blockwise FP8 Quantization）。

---

## 四、融合 Conv1D + GDN（Gated DeltaNet）核函数

### Slide 28 · 章节导引：Fused Conv + GDN

![Slide 28：Fused Conv + GDN 章节封面](/assets/slides/lec23-tpu-inference2/slide-28.jpg)

- 本节面向 Qwen 3.5 等混合架构中占比高达 75% 的线性注意力层（Gated DeltaNet，GDN），剖析如何将前置一维深度卷积（Conv1D）与 GDN 递推状态更新融合至同一片上 VMEM 核函数中。

---

### Slide 29 · 融合 Conv1D-GDN：混合序列执行机制

![Slide 29：融合 Conv1D-GDN 在单批次内混合处理 Decode、Prefill 与 Chunked Prefill](/assets/slides/lec23-tpu-inference2/slide-29.jpg)

- **片上 VMEM 融合**（In-VMEM Fusion）：将一维卷积后的激活直接保留在片上 VMEM 中传递给 GDN，彻底消除中间结果的 HBM 读写往返。
- **混合批处理**（Mixed Batching）：在同一次核函数调用中统一服务带状态的 Decode、全新的 Prefill 以及带状态的 Chunked Prefill 请求。
- **分批并行解码**（Batched Decode）：将多条单词元解码序列打包进同一个并行分块（例如每块 4 条序列），大幅提升硬件算力利用率。
- **逐序列预填充**（Per-Sequence Prefill）：以每块 64 词元的粒度逐条处理预填充流，采用闭式并行矩阵运算（closed-form parallel matrix math）高效推进。
- **状态管理**（State Management）：在卷积前拼入 3 个历史词元的卷积状态，并持续维护形状为 `[64, 128, 128]` 的循环状态矩阵 $S_t$；在跨块执行期间将状态保留于 VMEM 中传递，仅在最后一个分块完成时写回 HBM。
- **右侧图示解析**：展示了包含「3 条 Decode 序列 + 1 条 Prefill 序列（`T0..T1023`）+ 1 条 Chunked Prefill 序列（`T2048..T2072`）」的混合批次布局，每条序列各自关联 3 词元卷积历史状态 `[-3, -2, -1]`、GDN 循环状态 `[64, 128, 128]` 与输出 `[64, 128]`，并给出核心门控衰减与状态更新公式：
  $$g_t = -\exp(A_{\log})\cdot\text{softplus}(a + \text{dt\_bias})$$
  $$S_t = e^{g_t} S_{t-1} + b_t K_t^T (V_t - K_t S_{t-1})$$

---

### Slide 30 · 融合 Conv1D-GDN：分批解码执行优化

![Slide 30：4 序列打包的 Conv1D-GDN 分批向量化解码执行机制](/assets/slides/lec23-tpu-inference2/slide-30.jpg)

- **单周期 4 倍算力吞吐**（4× Compute per Cycle）：将 4 条解码序列堆叠为 `[4, 4, 1, 12288]` 张量以同时执行深度可分离乘加运算，将原本 75% 闲置的 ALU 转化为有效计算。
- **摊销权重复用**（Amortized Weight Reuse）：卷积权重只需广播一次即可同时服务全部 4 条序列，最大化寄存器复用并削减访存流量。
- **向量化状态滑窗**（Vectorized State Windowing）：在 VMEM 中并发地将 3 个历史词元 `[-3, -2, -1]` 与当前词元 `T0` 跨全部 4 条序列一次性拼接。
- **单操作缓存移位**（Single-Op Cache Shift）：通过切片 `lhs[:, 1:4]` 在单次向量写入中同步更新全部 4 条序列的 3 词元历史缓存 `[4, 3, 1, 12288]`。
- **零掩码激活**（Zero-Masking Activation）：在完全填满的 SIMD 子通道（sublanes）上直接执行逐元素 SiLU 激活，无需谓词掩码（predicated masking），结果直接送入后续 QKV 解混阶段。
- **右侧图示解析**：展示 `seq_tile_size = 4, chunk_size = 1` 下的两个并行程序块 `pid = 0`（4 条解码序列：`T1026, T2045, T516, T1027`）与 `pid = 1`（4 条解码序列：`T517, T2078, T890, T2096`），每个分块均打包 4 组 `Seq Conv States`、`Seq GDN States` 与输出张量。

---

### Slide 31 · 融合 Conv1D + GDN 解码核函数架构与算力切分

![Slide 31：融合 Conv1D + GDN 解码核函数的双缓冲流水与 MXU/VPU 算力划分](/assets/slides/lec23-tpu-inference2/slide-31.jpg)

- **异步双缓冲**（`emit_pipeline`）：将当前 4 序列分块的活跃计算与后台预取下一个 4 序列分块（`pid = 1`）状态的 DMA 传输完全重叠。
- **零 HBM 中转的 Conv1D 交接**：卷积输出激活直接在 VMEM 内移交给 GDN，消除中间 HBM 读写往返。
- **向量化分块预处理**：在向量处理单元（VPU）上对全部 4 条序列并发计算 Q/K 的 L2 归一化（`l2_norm`）以及衰减/更新门控（$\beta_t, g_t$）。
- **逐序列循环递推**（`seq_tile_size`）：进入 GDN 递推更新时改为逐条序列循环执行，从而将活跃工作集严格控制在单个 `[64, 128, 128]` 状态矩阵之内，避免 VMEM 溢出与寄存器溢写。
- **MXU 与 VPU 算力划分**（MXU & VPU Compute Partition）：
  - **状态更新方程**（将矩阵-向量乘映射到 MXU，逐元素衰减与外积累加映射到 VPU）：
    $$S_t^{[64,128,128]} = \underbrace{e^{g_t^{[64,1,1]}} \odot S_{t-1}^{[64,128,128]}}_{\text{VPU}} + \underbrace{K_t^{T\,[64,128,1]} \otimes \Bigl(\beta_t^{[64,1,1]} \odot \bigl(V_t^{[64,1,128]} - \overbrace{K_t^{[64,1,128]} S_{t-1}^{[64,128,128]}}^{\text{MXU}}\bigr)\Bigr)}_{\text{VPU}}$$
  - **输出投影方程**（完全由矩阵乘单元 MXU 执行）：
    $$O_t^{[64,128]} = \underbrace{Q_t^{[64,1,128]} S_t^{[64,128,128]}}_{\text{MXU}}$$

---

## 五、AgentX 智能体负载与 GLM-5.2 稀疏注意力架构

### Slide 32 · 章节导引：AgentX 智能体推理负载

![Slide 32：AgentX 推理负载章节封面](/assets/slides/lec23-tpu-inference2/slide-32.jpg)

- 本节转向新一代智能体编码负载（AgentX）与超大规模稀疏注意力模型 **GLM-5.2（744B）**，系统拆解其在 TPU 集群上的端到端异构执行架构。

---

### Slide 33 · AgentX 真实负载画像：单智能体 vs. 多智能体

![Slide 33：基于 393 个真实编程会话的 Single Agent 与 Multi Agent 负载特征](/assets/slides/lec23-tpu-inference2/slide-33.jpg)

基于 **393 个真实世界编程会话**（共计 **68K 次推理请求**）的统计分析：

- **单智能体模式**（Single Agent）：
  - **执行链路**：`Request (Prefill) → Decode → Tool / Pause → Next Turn`（0 个子智能体）。
  - **连续长会话线程**：不间断对话序列跨越 **7–225 轮**（turns）。
  - **极高前缀复用率**：KV Cache 命中率高达 **~98.7%**（每轮仅新增约 **1.6K** 预填充词元）。
  - **短解码输出**：每轮仅生成约 **440–530 个输出词元**（用于代码编辑、工具调用命令或测试执行）。
- **多智能体模式**（Multi Agent）：
  - **执行链路**：`Lead Forks → 1–10 Subagents Run Parallel Loops → Join & Return Diffs`。
  - **分支拓扑结构**：主控智能体（Lead）同时派生 **1–10 个并发子智能体**。
  - **共享根 KV 前缀**：各子智能体在 HBM 中共享 **90K–180K** 的代码仓库根上下文，带来约 **75% 的显存节省**。
  - **短生命周期子智能体**：子智能体仅运行 **5–20 轮**，返回代码差异（diffs）后立即终止释放资源。

---

### Slide 34 · GLM-5.2（744B）模型架构与 DeepSeek 稀疏注意力（DSA）

![Slide 34：GLM-5.2 744B 架构全景：MLA + DSA（IndexShare）与 256 专家 MoE](/assets/slides/lec23-tpu-inference2/slide-34.jpg)

本页引用 Sebastian Raschka 绘制的 **GLM-5.2（744B）** 完整架构图（[来源博文](https://sebastianraschka.com/blog/2026/glm-5-2-indexshare.html)）：

- **整体规模与资源节省**：
  - 总参数量 **744B**，词表大小 **155k**，词嵌入维度 **6,144**，支持高达 **1M tokens** 上下文长度。
  - 每个推理步仅激活 **8 个路由专家 + 1 个共享专家**，实际激活参数量仅 **40B**。
- **主干堆叠结构**（共 **78 个 Transformer 块**）：
  - 前 **3 层**采用隐藏维度为 **12,288** 的稠密 FFN，而非 MoE。
  - 其余 **75 层**采用 MoE 层（共 **256 个专家**，单专家输入维度 6,144，中间投影维度 2,048，采用 SwiGLU 结构：`Linear → SiLU ⊙ Linear → Linear`）。
  - 归一化与残差采用 Pre-RMSNorm（`RMSNorm 1`、`RMSNorm 2`、`Final RMSNorm`）与旋转位置编码（`RoPE`）。
- **核心注意力模块**：**Multi-head Latent Attention（MLA）+ DeepSeek Sparse Attention（DSA）with IndexShare**。
  - **左侧 DSA 稀疏掩码图示**：以序列 `"The model attends to past tokens"` 为例，当前词元 `"to"` 不再稠密关注全部前文，而是仅关注自身及被索引器选中的相关历史词元（`"The"`、`"attends"`、`"to"`，跳过 `"model"`），从而大幅削减长上下文注意力开销。

---

### Slide 35 · GLM-5.2 智能体词元吞吐量基准（InferenceX 实测）

![Slide 35：GLM-5.2/5.3 744B 在 TPU v7x 上的 Agentic 吞吐量与 P90 交互度曲线](/assets/slides/lec23-tpu-inference2/slide-35.jpg)

- **测试配置与图表指标**：
  - 展示 **GLM 5.2 / GLM 5.3 744B** 在 **TPU7x（vLLM，FP8 精度）** 上的智能体负载单芯片吞吐量（纵轴，`Token Throughput per Chip (tok/s/chip)`）对 P90 用户交互速率（横轴，`P90 Interactivity (tok/s/user)`）的帕累托曲线（SemiAnalysis InferenceX 官方预览）。
- **关键实测数据点**：
  - **峰值吞吐配置**（`conc 48`，`8 chips · TEP16/DCP16 · MTP`）：单芯片吞吐量高达 **17.7K tok/s/chip**，对应 P90 交互速度 **20.3 tok/s/user**。
  - **KV Cache 命中率表现**（`raiden → DRAM` 分层缓存）：总命中率达 **94.7%**（片上 HBM `Chip 92.4%` + 主机内存 `CPU 2.3%`，逼近理论上限 `97.2%`）。
  - **低延迟区间延展**：随着并发度下调，曲线平滑延伸至约 $60\text{ tok/s/user}$（约 10.6K tok/s/chip）、$214\text{ tok/s/user}$（约 4.0K tok/s/chip），直至最高超 **300 P90 tok/s/user**（约 2.7K tok/s/chip）。
- **数据来源**：[SemiAnalysis InferenceX: GLM-5.3](https://inferencex.semianalysis.com/infx/inference/glm-5-3)

---

### Slide 36 · TPU 上的 GLM-5.2：TopK Indexer + SparseMLA 两阶段流水线

![Slide 36：GLM-5.2 稀疏注意力的两阶段 TensorCore 与 SparseCore 异构执行流水线](/assets/slides/lec23-tpu-inference2/slide-36.jpg)

- **为何引入稀疏注意力？**（Why Sparse Attention?）
  - 不再对全部 KV 历史执行稠密注意力计算，而是让每个查询词元仅关注**自身以及最相关的 Top-$k$ 个历史词元**。
  - 在保持长上下文精度的同时，将注意力阶段的访存带宽与计算复杂度从 $O(N^2)$ 降至 $O(N \cdot k)$。
- **两阶段 TPU 异构执行流水线**（Two-Stage TPU Execution Pipeline）：
  - **阶段 1：TopK 索引器**（`streamindex_topk`）—— *筛选哪些 KV 词元真正重要*
    - **TensorCore（打分 Score）**：轻量级 Pallas 核函数计算压缩查询（compressed queries）与 FP8 KV 键之间的相关性分数。
    - **SparseCore（排序 Sort）**：利用基数排序（Radix sort）为每个查询词元筛选 Top-$k$ 索引——并通过词元分块（token chunking）与 TensorCore 打分实现**跨核心流水线重叠**（TC 与 SC 并行流水）。
  - **阶段 2：SparseMLA 注意力**（`sparse_ragged_paged_attention`）—— *仅在胜出词元上计算精确注意力*
    - **SparseCore（收集 Gather）**：仅从 HBM 中抓取非连续分布的 Top-$k$ 压缩潜向量 KV 页。
    - **TensorCore（注意力 Attend）**：在收集得到的 Top-$k$ 子集上运行稠密多头潜注意力（MLA）。

---

### Slide 37 · XProf 全景剖析：GLM-5.2 TopK Indexer + SparseMLA（Prefill）

![Slide 37：Prefill 阶段 TopK Indexer 与 SparseMLA 在 TensorCore 和 SparseCore 上的 XProf 协同轨迹](/assets/slides/lec23-tpu-inference2/slide-37.jpg)

本页以真实 XProf 轨迹直观验证 TensorCore（上方轨道）与 SparseCore（下方绿框 `SparseCore` 轨道）在两阶段间的跨引擎重叠：

- **左侧红框（`TopK Indexer` 阶段）**：
  - 上方 TensorCore 依次执行 `StreamIdxTC`（`jit(streamindex_topk)`）对各 256-token 块打分；
  - 下方 SparseCore 几乎同步铺满 `sc_topk` 基数选择块，与 TensorCore 下一块的打分完美交错重叠。
- **右侧蓝框（`SparseMLA` 阶段）**：
  - 先经 `jit(absorb_q)` 完成查询吸收投影，随即进入 `jit(sparse_ragged_paged_attention)`；
  - 下方 SparseCore 连续执行 `sc_native_sc...`（CSA 间接收集核函数）将离散 Top-$k$ KV 汇聚至暂存区，上方 TensorCore 紧随其后流水执行 `MLA-sparsecore` 稠密注意力块；
  - 最右侧收尾阶段通过 `distributed.all_reduce`（同时在 SparseCore 侧通过 `OFFLOAD_COLLECTIVE` 执行 `all-reduce` 卸载）完成分布式归约。

---

## 六、Top-K Indexer：TensorCore 打分与 SparseCore 基数选择

### Slide 38 · TopK Indexer：Prefill / 混合批次执行概览（4,096 词元）

![Slide 38：4096 词元切分为 16 个 256 词元块在 TC 与 SC 间流水线化的 TopK Indexer](/assets/slides/lec23-tpu-inference2/slide-38.jpg)

**在 TensorCore 与 SparseCore 之间流水执行 16 个 256 词元分块（16 Chunks）**：

- **输入与内存布局**（Inputs & Memory Layout）：
  - **查询张量**（`q`）：混合序列打包成的 4,096 个词元（`[4096, 32, 128]`，FP8，32 个查询头，头维度 128），切分为 **16 个 256 词元的分块**。
  - **索引键缓存**（`cache_kv`）：2,922 页 × 每页 256 词元，物理布局 `u8[2922, 33, 4, 256]`——每 32-bit 字打包 4 个 FP8 字节（$128 / 4 = 32$ 行存放键数据 + 1 行存放缩放因子 = 共 33 行）。
  - **页表**（`page_indices`）：最多 16 条序列 × 每序列最多 512 页 $\to$ 单序列最高支持 $512 \times 256 = 131{,}072$ 个上下文位置。
- **单块流水线执行**（Per-Chunk Execution，跨分块重叠）：
  - **TensorCore**（`StreamIdxTC`）：为每个查询词元计算最多 $131{,}072$（$1024 \times 128$）个相关性分数，并将 `[256, 1024, 128]` 写入 HBM。
  - **SparseCore**（`sc_topk`）：读取各查询对应的有效因果长度，筛选出 `top_k = 2,048` 个胜出索引——执行过程与下一分块的 TensorCore 打分完全重叠。
- **右上角 XProf 局部放大图**：箭头直指 `16 Chunks` 对应的 16 段交替执行的 `StreamIdxTC` 与 `sc_topk_dcp` 任务块。

---

### Slide 39 · 16 块 256 词元在 TensorCore 与 SparseCore 间的流水线图解

![Slide 39：TopK Indexer 的 HBM 内存布局与 TC/SC 时间线重叠架构图](/assets/slides/lec23-tpu-inference2/slide-39.jpg)

本页以左右双栏结构化图示完整呈现上一页机制：

- **左栏：1. 输入与 HBM 内存布局**：
  - `Queries (q): [4096, 32, 128] FP8` 位于 HBM，按顺序切分为 `Chunks 0–15`（每块 256 词元，32 头，头维 128）。
  - `K Cache (cache_kv): u8[2922, 33, 4, 256]` 位于 HBM，共 2,922 页 × 256 词元（32 行键 + 1 行缩放因子 = 33）。
  - `Page Table (page_indices): [16 seqs × 512 pages]` 位于 HBM，每条序列最高映射至 131,072 个位置。
- **右栏：2. 单块跨引擎流水线时间线**：
  - 顶部 **TensorCore（`StreamIdxTC`）** 轨道依次连续执行 `Score Chunk 0` $\to$ `Score Chunk 1` $\to$ `Score Chunk 2` $\cdots$，每块完成后将 `[256, 1024, 128]` 分数矩阵写入 HBM。
  - 底部 **SparseCore（`sc_topk`）** 轨道在 `Chunk 0` 分数落盘后立即启动 `Top-K Chunk 0`（读取有效因果长度并选出 `top_k = 2048` 个索引），与 TensorCore 的 `Score Chunk 1` 并行重叠；同理 `Top-K Chunk 1` 与 `Score Chunk 2` 并行重叠。

---

### Slide 40 · 深入 Pallas 打分核函数（`StreamIdxTC`）

![Slide 40：StreamIdxTC 的词元分块、序列感知平铺与 VMEM 环形缓冲流水线](/assets/slides/lec23-tpu-inference2/slide-40.jpg)

**TensorCore 上的分块、序列感知 `bq × bkv` 平铺与 VMEM 流水线设计**：

1. **词元分块**（Token Chunking，$4096 \to 16 \times 256$ tokens）：
   - 将整个批次切分为 16 个 256 词元块，每块仅需复用紧凑的 `[256, 1024, 128]` HBM 分数缓冲区（避免一次性为全部 4,096 词元分配巨型分数矩阵）。
   - 将第 $i$ 块的 **SparseCore Top-$k$** 与第 $i+1$ 块的 **TensorCore 打分**重叠执行。
2. **序列感知 `bq` 与 `bkv` 平铺**（Sequence-Aware Tiling，`bq_128`, `bkvp_4`）：
   - **禁止跨序列混合**：`bq` 查询块绝不跨越序列边界（对不足整块的尾部部分块采用 `BoundedSlice` 处理）。
   - **驻留 `bq`、流式扫过 `bkv`**：将一个 `bq = 128` 查询块固定驻留在 VMEM 中，同时流式扫描 `bkv = 4` 页（原文写作 `4 × 256 = 2048 tokens`，注：4 页 × 256 tokens/页实际为 1,024 tokens，见 Slide 41 图示与 Slide 42 示例）。
3. **VMEM 环形缓冲区流水线**（VMEM Ring-Buffer Pipelining）：
   - 采用多缓冲 VMEM 环形队列（`q/kv` 输入使用 `buffer_count = 3`，输出 `scores` 使用 `buffer_count = 2`）。
   - 将 HBM DMA 数据搬运与 MXU 打分计算 $\text{ReLU}(Q K^T) \cdot w \cdot \text{scale}$ 充分重叠。

---

### Slide 41 · Pallas 打分核函数（`StreamIdxTC`）流水线架构图

![Slide 41：StreamIdxTC 三大阶段微架构示意图](/assets/slides/lec23-tpu-inference2/slide-41.jpg)

本页以三栏视图精细刻画 `StreamIdxTC` 核函数的片上数据流：

1. **词元分块**（Token Chunking）：将 4,096 词元批次切分为 `Chunk 0 (256)` 至 `Chunk 15 (256)`，仅占用 **128 MB** HBM 分数缓冲区（$256 \times 131{,}072 \times 4\text{ B} = 128\text{ MiB}$）；下方时间线展示 TC 与 SC 错步重叠。
2. **序列感知 `bq × bkv` 平铺**：
   - 在单个 256-token 分块内，假设包含 `Seq A (160 tokens)` 与 `Seq B (96 tokens)`，两者之间有严格的 `Sequence Boundary (Do Not Cross)`：
     - `Seq A` 拆分为满块 `bq 0 (128 tokens)` 与截断块 `bq 1 (clamped 32 tokens)`；
     - `Seq B` 从新块 `bq 0 (96 tokens)` 独立起步。
   - 右侧 VMEM 中，当前 `bq = 128` 块固定驻留（Stationary / pinned），`bkv 0`、`bkv 1`、`bkv 2`（每块 4 页、1,024 词元）沿时间轴依次流式扫过。
3. **VMEM 环形缓冲区流水线**：
   - HBM 中的 `Q, K, V` 通过 DMA 送入片上 VMEM 的 **Triple Ring-Buffer**（`Slot 0`、`Slot 1`、`Slot 2`），TensorCore MXU 从中读取并计算 $\text{ReLU}(Q K^T) \cdot w \cdot \text{scale}$；
   - 计算出的分数写入 **Double Ring-Buffer**（`Slot 0`、`Slot 1`），由异步 DMA 写回 HBM 的 `Scores` 缓冲区。

---

### Slide 42 · 逐步走查：多序列分块与因果剪枝（Causal Pruning）

![Slide 42：Chunk 1 含双序列时的序列边界切分与因果未来块跳过实例](/assets/slides/lec23-tpu-inference2/slide-42.jpg)

**实例配置**：`Chunk 1`（256 词元），查询块大小 `bq = 128`，键块大小 `bkv = 1024` 词元。

- **Seq A**（`seq_len = 2100`，本块包含 180 个查询词元，位置 `1920..2099`）：
  - `bq 0`（128 词元，位置 `1920..2047`）：末尾恰好落在 `bkv 1` 边界（$2047 < 2048$） $\to$ 因果剪枝直接**跳过 `bkv 2`**（仅需 **2 步**）。
  - `bq 1`（52 词元，位置 `2048..2099`）：位置进入 `bkv 2` 范围 $\to$ 需依次扫过 `bkv 0, 1, 2`（共 **3 步**）。
- **Seq B**（`seq_len = 900`，本块包含 76 个查询词元，位置 `824..899`）：
  - 不与 Seq A 混排，直接开启全新的 `bq 0 × bkv 0`（仅需 **1 步**）。

**TensorCore 实际执行步骤表**（共 6 步，`p_id = 0..5`）：

| 步骤 `Step p_id` | 所属序列 `Seq` | 查询块 `bq_idx` | 键块 `bkv_idx` | TensorCore 执行动作（TensorCore Action） |
| :--- | :--- | :--- | :--- | :--- |
| `0–1` | `Seq A` | `0`（128 tok） | `0, 1` | 在 `bkv=0` 时缓存 `bq 0`；顺序扫过 `bkv 0..1`（跳过 `bkv 2`） |
| `2–4` | `Seq A` | `1`（52 tok） | `*0, 1, 2` | 在 `bkv=0` 时缓存 `bq 1`；顺序扫过 `bkv 0..2` |
| `5` | `Seq B` | `0`（76 tok） | `0` | 缓存 `Seq B` 的 `bq 0`；对 `bkv 0` 打分 |

---

### Slide 43 · 调度元数据与一维流水线执行

![Slide 43：将不规则序列任务展平为静态 SMEM 数组并以一维网格驱动 emit_pipeline](/assets/slides/lec23-tpu-inference2/slide-43.jpg)

**将不规则变长序列工作负载展平为静态 SMEM 数组**：

- **SMEM 静态调度表**（`MetadataRef`，跨所有 Transformer 层共享）：
  - `num_steps (s32[16])`：记录全部 16 个分块各自包含的有效 `(seq, bq, bkv)` 步骤总数。
  - `batch_tile_idx`, `bq_idx`, `bkv_idx (s32[8192])`：将全部 16 个分块的调度条目背靠背紧凑打包存放于定长静态数组中。
- **单块执行流程**（`chunk_idx = m`）：
  - **动态起始偏移计算**（Dynamic Offset）：对前面所有分块（`0` 到 `m - 1`）的步数求和，直接定位到第 `m` 块的起始槽位。
  - **一维网格驱动**（`pltpu.emit_pipeline`）：以 `grid = (num_steps[m],)` 启动一维流水线网格，每步在 `step_offset + p_id` 处查表读取 `(seq, bq, bkv)`——彻底消除跨序列填充以及因果未来块的无效计算。

---

### Slide 44 · 调度元数据与一维流水线执行图解（`StreamIdxTC`）

![Slide 44：SMEM 静态调度数组布局与动态偏移一维网格索引流程](/assets/slides/lec23-tpu-inference2/slide-44.jpg)

本页以左右双栏可视化展开 Slide 43 的一维调度机制：

- **左栏：1. SMEM 调度数组**（`MetadataRef`）：
  - 顶部 `num_steps[16]` 存放各分块步数（例如 `Chunk 0` 为 5 步、`Chunk 1` 为 6 步、`Chunk 2` 为 4 步，尾部空闲块如索引 15 为 0 步）。
  - 下方三条定长数组 `batch_tile_idx[8192]`、`bq_idx[8192]`、`bkv_idx[8192]` 按块顺序紧致排列 `Chunk 0 (5 steps)`、`Chunk 1 (6 steps)`、`Chunk 2 (4 steps)` $\cdots$，末尾未用空间填零（`unused padding (zeros)`）。
- **右栏：2. 单块执行**（`chunk_idx = m`）：
  - 先计算动态偏移：`step_offset = sum(num_steps[0 .. m-1])`，在全局 `Step Index` 轴上切出 `Chunk m` 对应区间；
  - 随后启动 `pltpu.emit_pipeline: grid = (num_steps[m],)`，从 `p_id = 0`、`p_id = 1` 直到 `p_id = num_steps[m] - 1`，每步按索引 `step_offset + p_id` 精确读取 `(seq, bq, bkv)` 坐标。

---

### Slide 45 · SparseCore 上的 Top-K 选择（`sc_topk_dcp_b256_n131072_k2048_d8`）

![Slide 45：将 B×N 分数行分发至 32 个 SparseCore 子核的自适应映射策略](/assets/slides/lec23-tpu-inference2/slide-45.jpg)

**将 `[B, N]` 分数矩阵行高效分发至 32 个 SparseCore 子核**：

1. **核函数输入与输出**（$B = 256, N = 131{,}072, k = 2{,}048$）：
   - **Scores**（`s32[33554432]`）：来自 TensorCore（`StreamIdxTC`）的展平 `[256, 131072]` 原始 FP32 分数比特流。
   - **Row Lengths**：每个查询词元对应的有效因果 KV 位置数量。
   - **Output Indices**（`s32[524288]`）：展平的 `[256, 2048]` 本地 Top-$k$ KV 位置索引（不足部分以 `-1` 填充），在 SparseCore 上异步计算产出。
2. **32 子核硬件并行度**：
   - 每颗 TPU 芯片配备 **2 个 SparseCore × 16 个子核 = 32 个并行执行单元**，将分数矩阵切分至全部 32 个子核以适配各子核本地暂存器（SPMEM）。
3. **自适应行到子核映射**（Adaptive Row-to-Subcore Mapping，每片 32k 元素）：
   - **短行**（$\le 32{,}768$）：按 **每子核 1 行** 分配（每波并行处理 32 行，共 8 波完成 256 行）。
   - **长行**（$> 32{,}768$）：单行拆分为最多 **4 个子核协同处理**（$131{,}072 = 4 \times 32{,}768$），协同构建共享基数直方图（shared radix histograms）以确定全局 Top-$k$ 阈值，随后各自输出胜出索引。

---

### Slide 46 · SparseCore Top-K 映射架构图

![Slide 46：32 子核并行执行单元与短行/长行自适应切片架构示意图](/assets/slides/lec23-tpu-inference2/slide-46.jpg)

本页以三栏图解呈现 Slide 45 的数据流与硬件映射：

1. **输入与输出**（`B=256, N=131072, k=2048`）：`Scores s32[33554432]` 与 `Row Lengths` 送入 `SparseCore (Processing)`，输出 `Output Indices s32[524288]`。
2. **32 子核硬件并行度**：展示单颗 `TPU Chip` 内的 `SparseCore 0`（`SC 0..15`）与 `SparseCore 1`（`SC 16..31`），每个子核直连本地 `Local SPMEM (Scratchpad Memory)`。
3. **自适应行到子核映射**（32k Slice）：
   - **Short Rows**（$\le 32{,}768$）：`Row 0 -> Subcore 0`、`Row 1 -> Subcore 1` $\cdots$ `Row 31 -> Subcore 31`（每波 32 行，共 8 波）。
   - **Long Rows**（$> 32{,}768$，最高至 131,072）：单行切为 4 个 32k 切片（`Slice 0..3`），分配给 `Subcore 0..3` 并汇聚到 `Shared Radix Histogram` 以求取全局 Top-K 阈值并输出索引。

---

### Slide 47 · 多子核基数 Top-K 选择（$N = 131{,}072$ 跨 4 子核协同）

![Slide 47：基于 32768 元素 SPMEM 切片的 4 趟 8-bit 基数选择算法](/assets/slides/lec23-tpu-inference2/slide-47.jpg)

**在 32,768 元素 SPMEM 切片上执行 4 趟 8-bit 基数选择（Radix Selection）**：

1. **4 子核切片**（$131{,}072 = 4 \times 32{,}768$）：
   - 每个子核的本地 SPMEM 可容纳最多 32,768（32k）个分数（128 KB），因此可将一整行 131,072 个元素均匀切分到 **4 个子核**上并行驻留。
2. **单调保序 `FP32 → uint32` 转换与字节直方图**（4 趟扫描）：
   - 将 IEEE 754 FP32 分数位转换为严格保序的无符号 32 位整数 `uint32`（正浮点数翻转符号位；负浮点数翻转全部 32 位）。
   - 在每一趟字节扫描中（从最高有效字节 MSB 到最低有效字节 LSB），提取满足当前前缀约束的分数之对应 8-bit 字节，在本地 SPMEM 中统计为 **256 桶直方图**。
3. **直方图归约与阈值收窄**（Histogram Reduction & Threshold Narrowing）：
   - 将 4 个子核的局部直方图相加合并为全局共享的 256 桶直方图，自顶向下（从桶 `255` 向桶 `0`）累计计数，直至累计数量跨过 $k = 2{,}048$，由此锁定边界桶并将下一趟扫描收窄至该前缀。
4. **Top-2048 索引输出**（Top-2048 Index Emission）：
   - 经过 4 趟精确锁定 32 位枢轴阈值（pivot threshold）后，每个子核并行扫描本地 32,768 个分数（全局位置为 $\text{slice\_id} \times 32{,}768 + \text{local\_idx}$），输出严格高于阈值的全部位置（以及补齐至 2,048 个的边界相等元素）。

---

### Slide 48 · 多子核基数 Top-K 算法四阶段流程图

![Slide 48：4 子核切片、保序字节直方图、全局归约收窄与 Top-2048 索引输出流程](/assets/slides/lec23-tpu-inference2/slide-48.jpg)

本页以四栏流水视图展示上述 4 步算法的数据变换：

1. **4 子核切片**：将 131,072 元素分数行切为 4 份 32,768 元素（每份 128 KB），加载至 `Subcore 0..3` 的本地 SPMEM。
2. **FP32 转 `uint32` 与字节直方图**：依次按 `Pass 1: Byte 3 → Pass 2: Byte 2 → Pass 3: Byte 1 → Pass 4: Byte 0`（MSB 到 LSB）过滤匹配当前前缀的元素并提取 8-bit 字节，在 4 个子核中分别维护 256 桶局部直方图。
3. **直方图归约与收窄**：将 4 份局部直方图求全局和得到 `Shared 256-Bucket Histogram`，从桶 255 向下累计扫描直至跨越 $k = 2{,}048$，锁定下一趟前缀/枢轴桶。
4. **Top-2048 索引输出**：将解析出的 32-bit `Pivot Threshold` 广播回 4 个子核，各子核扫描本地索引并计算全局偏移 `slice_id * 32768 + local_idx`，最终并行输出 2,048 个胜出 KV 索引。

---

### Slide 49 · SparseCore Top-K 执行流（`pl.kernel → wave_body → _run_step`）

![Slide 49：SparseCore Top-K 三层函数架构：网格波次、子核预取与单波选择](/assets/slides/lec23-tpu-inference2/slide-49.jpg)

- **核函数启动与波次网格**（Kernel Launch & Wave Grid，`pl.kernel`）：
  - **硬件网格**：将 $B = 256$ 行映射到 **32 个子核**（2 SparseCores × 16 subcores），每行分配 $p$ 个子核协同处理（每波并行处理 $32 / p$ 行）。
  - **波次计算公式**：
    $$\text{num\_waves} = \left\lceil \frac{B}{32 / p} \right\rceil$$
    - **短行**（$\le 32{,}768$，$p = 1$）：每波 32 行 $\to$ **8 波**（$256 / 32$）。
    - **满长行**（$N = 131{,}072$，$p = 4$）：切分为 32,768 元素切片，每波 8 行 $\to$ **32 波**（$256 / 8$）。
  - **长度感知切片**（Length-Aware Slicing）：严格依据每行的实际有效因果长度（`row_len`）进行切片，跳过尾部填充区域与空波次。
- **波次循环与逐子核预取**（Wave Loop & Per-Subcore Prefetching，`wave_body`）：
  - 迭代遍历 `num_waves`，将各子核负责的 32,768 元素切片加载至本地 VMEM（`slices_vmem`）。
  - **重叠 DMA 预取**：当每个子核正在当前切片上执行 Top-$k$ 选择时，后台同步预取**下一波分配给该子核的切片**至 VMEM。
- **单波选择执行**（Per-Wave Selection，`_run_step`）：
  - 将 FP32 分数转换为单调 `uint32` 比特并执行 **4 趟字节直方图搜索**（从 MSB 到 LSB；当 $p > 1$ 时通过 `VMEM_SHARED` 进行跨子核直方图求和），精确求解枢轴阈值。
  - 将高于枢轴的胜出位置（及补足至 $k$ 的边界平局位置）直接写回 HBM（不足部分填 `-1`）。

---

### Slide 50 · SparseCore Top-K 三层执行架构图

![Slide 50：pl.kernel 波次网格、wave_body 重叠预取与 _run_step 直方图搜索图解](/assets/slides/lec23-tpu-inference2/slide-50.jpg)

本页以三栏结构直观串联三个函数层级的控制流与内存流：

1. **`pl.kernel`**：展示 2×16 硬件子核网格映射 $B=256$ 行；对比短行（$p=1$，8 波）与满长行（$p=4$，32 波）的波次排布；底部展示 `Length-Aware Slicing` 按 `row_len` 剪枝尾部填充与空波次。
2. **`wave_body`**：上方展示各子核循环加载 32,768 元素切片至 `local VMEM (slices_vmem)`；下方刻画 `Overlapped DMA Prefetch`——当前切片处于活跃计算内存执行 Top-K 时，同步预取 `Next Wave's Slice`。
3. **`_run_step`**：从上到下依次为 `FP32 Score -> uint32 bits` 单调转换 $\to$ `4-Pass Byte Histogram Search (MSB -> LSB)` $\to$ `VMEM_SHARED (when p > 1)` 跨子核汇总 $\to$ `Find Pivot Threshold` $\to$ `Emit Winning Positions` 直写 HBM（`-1 padded`）。

---

## 七、分块 CSA Gather 与 TensorCore Sparse MLA 注意力

### Slide 51 · 分块 CSA Gather + Sparse MLA 执行流水线（8 块 × 512 词元）

![Slide 51：4096 词元分 8 块在 SparseCore 收集与 TensorCore FlashAttention 间重叠执行](/assets/slides/lec23-tpu-inference2/slide-51.jpg)

**将 SparseCore 上的不规则 KV 收集与 TensorCore 上的稠密 FlashAttention 流水线重叠**：

1. **8 分块流水线**（$4096\text{ Tokens} \to 8 \times 512\text{-Token Slices}$）：
   - 将 4,096 个查询词元切分为 **8 个分块**（每块 $512\text{ tokens} \times 2{,}048\text{ top-}k = 1{,}048{,}576$ 条 KV 项），既严格限制了 HBM 中转暂存区（staging buffer）体积，又使第 $i+1$ 块的 SparseCore 收集与第 $i$ 块的 TensorCore 注意力计算重叠执行。
2. **阶段 1 —— SparseCore 收集**（`sc_csa_gather → HBM Staging`）：
   - 在 32 个子核上启用 **4 条并行间接收集流**（`num_streams = 4`）以打满 HBM 带宽，并写出两个按 128 通道（lane）对齐的暂存缓冲区：
     - `nope_out`（`u32[1048576, 128]`）：448 个 FP8 NoPE 值 + 64 字节分块量化缩放因子（7 维分块量化）= 每项 512 字节，紧凑打包为 128 个 `u32` 字（每项占 1 行）。
     - `rope_out`（`u32[262144, 128]`）：打包存储的 BF16 RoPE 向量（词元沿通道 `0:64` 与 `64:128` 配对紧致排布 $\to$ 行数压缩为原来的 $1/4$，避免通道填充浪费）。
3. **阶段 2 —— TensorCore Sparse MLA**（`MLA-sparsecore ← HBM Staging`）：
   - 将暂存块以每批 16 个查询词元的粒度流式加载至 VMEM：
     - **解包与反量化**（Unpack & Dequantize）：将 NoPE 按位重解释（bitcast）为 FP8（`e4m3fn`）并应用 `e8m0` 缩放因子还原为 BF16；将打包的 RoPE 半字解包还原为 `(top_k, 64)`。
     - **FlashAttention-2 计算**：执行 $Q K^T$ $\to$ 在线 Softmax（合并 attention sinks 与 SWA 累加器） $\to$ $P V$，输出 `bf16[512, 32, 512]`。

---

### Slide 52 · 分块 CSA Gather + Sparse MLA 三阶段架构图

![Slide 52：8 分块重叠流水线、128 通道对齐暂存缓冲与 TensorCore 反量化 FlashAttention 图解](/assets/slides/lec23-tpu-inference2/slide-52.jpg)

本页以三栏视图完整呈现 Slide 51 的硬件协同与内存打包格式：

1. **8 分块流水线**：4,096 查询词元拆分为 8 块（每块 $512 \times 2{,}048 = 1{,}048{,}576$ 条 KV 项）；下方展示 `SparseCore (Chunk i+1)` 收集与 `TensorCore (Chunk i)` 注意力计算的错位重叠。
2. **阶段 1（`sc_csa_gather → HBM Staging`）**：32 个子核驱动 4 条并行间接收集流，分别写出 128-lane 对齐的 `nope_out (u32[1048576, 128])`（448 FP8 + 64 字节缩放因子 = 512 B 打包进 128 个 `u32` 字）与 `rope_out (u32[262144, 128])`（行数缩减 4 倍的紧凑 BF16 RoPE 打包行）。
3. **阶段 2（`MLA-sparsecore ← HBM`）**：以 16 个查询词元/批将暂存块流式送入 VMEM $\to$ `Unpack & Dequantize`（NoPE FP8 `e4m3fn` + `e8m0` scales 转 BF16，RoPE 解包至 `(top_k, 64)`） $\to$ `FlashAttention-2`（$Q K^T \to$ Online Softmax 融合 attention sinks + SWA 累加器 $\to P V$） $\to$ 产出 `bf16[512, 32, 512]`。

---

### Slide 53 · TPU SparseCore CSA Gather：两级流水线设计

![Slide 53：SparseCore CSA Gather 的 16 波外层流水、32 步内层间接收集与双输出优化](/assets/slides/lec23-tpu-inference2/slide-53.jpg)

- **外层流水线**（Outer Pipeline，16 波）：
  - 将 `(512, 2048)` 查询索引分发给 32 个子核，每子核每次负责 **1 个查询（2,048 个索引）**，共需 $512 / 32 = 16$ 波。
  - 通过 `valid_indices = active_queries × 2048` 边界守卫跳过尾部填充的无效查询。
- **内层流水线**（Inner Pipeline，32 步）：
  - 将单个查询的 2,048 个索引切分为 **128 个子块**（每子块 16 个通道），通过 **4 条 NoPE + 4 条 RoPE 并发 `pl.Indirect` 间接流**（每步抓取 $4 \times 16 = 64$ 个索引，共 $2048 / 64 = 32$ 步）拉取至双缓冲 VMEM。
- **输入 —— 展平二维分页 KV Cache**（5,844 页 × 128 tokens/页 = 748,032 行）：
  - `nope_cache: u32[748032, 128]` $\to$ 每条流每次收集 `16 × 128`（448 FP8 + 缩放因子 = 512 B/行）。
  - `rope_cache: u32[748032, 32]` $\to$ 每条流每次收集 `16 × 32`（64 BF16 = 128 B/行）。
- **输出写入策略**：
  - `nope_out: u32[1048576 (512×2048), 128]`：直接发起从 VMEM 到 HBM 的**直通异步 DMA**（`make_async_copy`，无需额外输出双缓冲）。
  - `rope_out: u32[262144 (512×2048)/4, 128]`：使用**双缓冲 VMEM**（`rope_o`）；在 NoPE DMA 传输进行的间隙，将 **4 个词元**（$4 \times 32 = 128$ 个 `u32` 字）打包进同一行（前 64 个 `u32` 字放 2 个词元，后 64 个 `u32` 字放另 2 个词元），随后刷回 HBM。

---

### Slide 54 · TPU SparseCore CSA Gather 两级流水线图解

![Slide 54：16 波外层并行、4 流间接收集与重叠 RoPE 打包写出架构图](/assets/slides/lec23-tpu-inference2/slide-54.jpg)

本页以三栏视图完整勾勒 `sc_csa_gather` 的片上流水机制：

1. **外层流水线（16 波）**：32 个子核网格并行消费 512 个查询（$512 / 32 = 16$ 波，每子核 1 查询 = 2,048 索引），底部由守卫条件 `valid_indices = active_queries × 2048` 跳过尾部填充查询。
2. **内层流水线（32 步）**：`4 NoPE Streams` 与 `4 RoPE Streams` 使用 `pl.Indirect(16)` 以每步 64 索引（共 128 个 16-lane 子块）并发灌入双缓冲 VMEM（`nope_g[0..3]` 与 `rope_g[0..3]`）。
3. **分页输入与 HBM 输出**：上方为展平 748,032 行的 `nope_cache: u32[748032, 128]`（512 B/行）与 `rope_cache: u32[748032, 32]`（128 B/行）；下方对比两种输出路径——`nope_out` 采用无输出缓冲的直通异步 DMA，`rope_out` 在双缓冲 `rope_o` 中按每行 4 词元打包后再刷回 HBM。

---

### Slide 55 · 为 SparseCore 准备物理 KV 收集偏移量

![Slide 55：将序列相对 topk_indices 翻译为二维展平物理行地址的映射流程](/assets/slides/lec23-tpu-inference2/slide-55.jpg)

- **为何需要地址翻译？**（逻辑到物理地址转换）
  - KV Cache 实际存储于分页 HBM 块中（`nope: [num_pages, tokens_per_page, 128]`，`rope: [num_pages, tokens_per_page, 32]`），而 SparseCore 将其视为展平的二维行缓冲区（`u32[748032, 128/32]`）。
  - Indexer 输出的是**序列内相对词元 ID**（`topk_indices: i32[num_tokens, 2048]`），因此在调用 `sc_csa_gather` 之前，必须将其映射为全局展平的物理行地址。
- **序列归属与逻辑页分解**（Sequence and Logical Page Decomposition）：
  - 借助查询长度前缀和 `cu_q_lens` 将每一行查询映射至其所属的序列 ID（`seq_id`）。
  - 将 `topk_indices` 整除与取模拆分为逻辑页号 `logical_page_id = topk // 128` 与页内词元偏移 `token_offset = topk % 128`。
- **物理页查表**（Physical Page Lookup）：
  - 通过页表查询 `page_table[seq_id, logical_page_id]` 将逻辑页号转换为物理页号 `physical_page_id`。
  - 计算最终展平物理行索引：
    $$\text{physical\_indices}\;\bigl(\texttt{i32[num\_tokens, 2048]}\bigr) = \text{physical\_page\_id} \times 128 + \text{token\_offset}$$

---

### Slide 56 · 物理收集偏移量制备流程图（`prepare_gather_indices`）

![Slide 56：prepare_gather_indices 的逻辑分解、页表查询、填充掩码与展平偏移输出图解](/assets/slides/lec23-tpu-inference2/slide-56.jpg)

本页以三栏视图展示 `prepare_gather_indices` 的三步转换：

1. **逻辑输入与分解**：由 `topk_indices: i32[num_tokens, 2048]` 与 `cu_q_lens: i32[max_seqs + 1]` 确定每个查询的 `seq_id`，并将相对词元索引拆分为 `logical_page = topk // 128` 与 `token_offset = topk % 128`。
2. **物理页查表**：查表 `page_table[seq_id, logical_page]` 得到 `physical_page_id`；同时由 `Padding Mask` 屏蔽所有 `-1` 填充槽位，防止非法越界寻址。
3. **展平 HBM 偏移与缓存访问**：合成 `physical_indices: i32[num_tokens, 2048] = physical_page_id * 128 + token_offset`，直接驱动 `sc_csa_gather` 访问 `nope_cache: u32[748032, 128]`（5,844 页 × 128 tokens/页）与 `rope_cache: u32[748032, 32]`。

---

### Slide 57 · TensorCore Sparse MLA 注意力核函数

![Slide 57：TensorCore Sparse MLA 的乒乓批处理、一对一打分与在线 Softmax 原地回写](/assets/slides/lec23-tpu-inference2/slide-57.jpg)

1. **乒乓双缓冲批处理**（Ping-Pong Batching，$512\text{ Queries} \to 32\text{ Steps of } 16$）：
   - 将 512 个查询词元（32 头 × 512 维）及其收集完毕的 2,048 条专属 KV 项（NoPE + RoPE）按每批 **16 个查询**流式送入，利用双缓冲 VMEM（Ping/Pong）将 HBM 预取、TensorCore 计算与输出写回三者完全重叠。
2. **一对一查询-键值打分**（1-to-1 Query–KV Scoring，8 块 × 256 键）：
   - 将每个查询专属的 2,048 条 KV 项切分为 **8 个分块**（每块 256 个键），逐块反量化 NoPE（448 FP8 + 7 组缩放因子）并解包 RoPE（64 BF16），计算合并注意力分数：
     $$S_{\text{tile}} = \left(Q_{\text{nope}} K_{\text{nope}}^T + Q_{\text{rope}} K_{\text{rope}}^T\right) \times \text{scale}$$
3. **在线 Softmax 与原地 HBM 写回**（Online Softmax & In-Place HBM Writeback）：
   - 跨全部 8 个 KV 分块持续维护运行期 Softmax 统计量 $(m, l)$，同时累加值投影 $P \cdot V_{\text{nope}}$（仅使用 448 维 NoPE，Value 中不包含 RoPE）。
   - 完成全部 8 块后执行归一化 $O / l$，并通过异步 DMA 将 `bf16[512, 32, 512]` **原地覆写**回输入张量 `q` 所在的 HBM 区域。

---

### Slide 58 · TensorCore Sparse MLA（1/3）：HBM 输入与 VMEM 双缓冲

![Slide 58：Sparse MLA 阶段 1/3——HBM 输入张量、32 步乒乓查询批处理与 KV 分块暂存](/assets/slides/lec23-tpu-inference2/slide-58.jpg)

本页详细拆解 `MLA-sparsecore` 的第一部分——内存布局与双缓冲机制：

1. **HBM 输入**（512 查询分块，来自 SparseCore Gather）：
   - `q: bf16[512, 32, 512]`（32 个 Q 头 × 512 维）；
   - `gathered_nope: u32[512, 2048, 128]`（每项 448 FP8 + 7 个 FP8 缩放因子 = 512 B/entry）；
   - `gathered_rope: u32[512, 512, 128]`（2,048 个键按 4 合 1 打包，每键 64 个 BF16）。
2. **查询批处理**（32 步，$512 / 16 = 32$ 网格步）：
   - 通过 `Ping` / `Pong` 双缓冲 VMEM 槽位维护 `bq_double_buf: bf16[2, 16, 32, 512]`：在加载当前 16 查询批次的同时，借助 `bo_double_buf`（原地别名覆写 `q`）排出上一批次的输出结果。
3. **KV 暂存与内层分块**（$2048 \to 8 \times 256$）：
   - 每个 16 查询批次在双缓冲 VMEM 中加载 `bkv_nope_double_buf: u8[2, 16, 8192, 128]` 与 `bkv_rope_double_buf: bf16[2, 16, 1024, 128]`；
   - 随后在内层注意力循环中拆分为 **8 个内层 KV 块**（每步处理 256 条 KV 项）。

---

### Slide 59 · TensorCore Sparse MLA（2/3）：解包反量化与一对一查询-键值注意力

![Slide 59：Sparse MLA 阶段 2/3——256-KV 分块解包反量化、1-to-1 配对与合并打分矩阵乘](/assets/slides/lec23-tpu-inference2/slide-59.jpg)

本页详细拆解 `MLA-sparsecore` 的第二部分——反量化与个性化打分：

1. **反量化与解包**（针对每个 256-KV 分块）：
   - **NoPE**：将 `u8` 重解释为 448 维 FP8 并结合 `e8m0/FP8` 缩放因子还原为 `K_nope & V_nope: bf16[16, 256, 448]`。
   - **RoPE**：将 4 合 1 打包半字解包还原为 `K_rope: bf16[16, 256, 64]`。
2. **一对一查询-键值配对**（1-to-1 Query–KV Pairing）：
   - 批次内第 $i$ 个查询 `q[i]`（$i = 0 \dots 15$，`bf16[32 heads, 512]`）仅与专属于自身的 256 键切片 `KV[i, tile]` 配对计算（各查询之间**不共享** KV 集合）。
   - 同时施加长度掩码，屏蔽无效填充槽位（`kv_idx >= kv_lens[i]`）。
3. **合并打分矩阵乘**（$Q K^T$）：
   - 分别计算 448 维的 $Q_{\text{nope}} K_{\text{nope}}^T$ 与 64 维的 $Q_{\text{rope}} K_{\text{rope}}^T$，相加后乘以缩放因子 `sm_scale`，产出单精度分数矩阵 `Scores S_tile: f32[16, 32 heads, 256 keys]`，随即送入 SWA 累加器与在线注意力暂存阶段。

---

### Slide 60 · TensorCore Sparse MLA（3/3）：FlashAttention 循环与最终输出回写

![Slide 60：Sparse MLA 阶段 3/3——在线 Softmax 递推、8 块 V_nope 累加与原地异步写回](/assets/slides/lec23-tpu-inference2/slide-60.jpg)

本页详细拆解 `MLA-sparsecore` 的第三部分——在线 Softmax 累加与回写：

1. **在线 Softmax 状态**（16 查询批次）：
   - 维护运行期最大值 `bm: f32[2, 16, 128]` 与运行期指数和 `bl: f32[2, 16, 128]`；每块更新方程为：
     $$m_{\text{new}} = \max\bigl(m_{\text{old}},\, \text{rowmax}(S_{\text{tile}})\bigr)$$
     $$P_{\text{tile}} = \exp(S_{\text{tile}} - m_{\text{new}})$$
     $$l_{\text{new}} = l_{\text{old}} \cdot \exp(m_{\text{old}} - m_{\text{new}}) + \text{rowsum}(P_{\text{tile}})$$
2. **跨 8 个 KV 分块累加输出**（$2048 / 256 = 8$ 步）：
   - 逐块重缩放历史累加器并并入当前块贡献：
     $$O_{\text{acc}} = O_{\text{acc}} \cdot \exp(m_{\text{old}} - m_{\text{new}}) + (P_{\text{tile}} V_{\text{nope}})$$
   - 图中特别强调：**Value 仅使用 448 维的 $V_{\text{nope}}$（V 中不含 RoPE 位置分量）**。
3. **归一化与 HBM 原地写回**：
   - 8 块循环结束后计算 $O_{\text{final}} = O_{\text{acc}} / l_{\text{final}}$；
   - 写入双缓冲输出 `bo_double_buf: bf16[2, 16, 32, 512]`，再通过乒乓重叠的异步 DMA **原地覆写** HBM 中的 `q[start_pos : end_pos]`。

---

## 八、分布式上下文并行（DCP）与延伸资源

### Slide 61 · 智能体长上下文中的上下文并行（DCP）

![Slide 61：分布式上下文并行（DCP）在长上下文智能体负载中的切分与协同机制](/assets/slides/lec23-tpu-inference2/slide-61.jpg)

- **为何需要 DCP？**（智能体超长上下文场景）
  - 动辄数十万至百万词元的智能体交互历史远超单设备 HBM 容量。
  - 将 **Indexer K-cache** 与 **NoPE/RoPE KV Cache** 一并沿序列维切分（shard）至多个 DCP 设备。
  - **查询（Queries）与索引器权重（indexer weights）** 在全部 DCP 设备上完整复制（replicated）。
- **分布式 Top-K 索引器**（Distributed Top-K Indexer）：
  - 各设备将复制的查询与本地 K 分片打分，提取本地 Top-$k$ 候选集。
  - 跨 DCP Rank 执行 **All-Gather** 交换候选分数。
  - 各设备在本地对全局候选分数执行过滤与合并（Filter/Merge），仅保留归属于本分片的全局 Top-$k$ 胜出项。
- **分布式 Sparse MLA 注意力**（Distributed Sparse MLA Attention）：
  - 各设备收集本地归属的 NoPE/RoPE 胜出项，独立计算局部注意力部分和以及局部 Softmax 统计量 $(m, l)$。
  - 跨 Rank 交换 $(m, l)$ 对各自的部分输出进行重缩放（rescale），最后执行跨 Rank **All-Reduce（Sum）** 精确还原全局注意力输出。

---

### Slide 62 · 上下文并行（DCP）：Top-K Indexer 与 Sparse MLA 协同图解

![Slide 62：DCP 缓存切分、分布式 Top-K 全局归并与分布式 MLA 重缩放规约架构图](/assets/slides/lec23-tpu-inference2/slide-62.jpg)

本页以三栏视图完整总结长上下文智能体负载在 DCP 集群中的端到端分布式协同：

1. **DCP 缓存切分**（DCP Cache Sharding）：`Rank 0..N` 各自持有 `Indexer K + NoPE/RoPE KV` 的局部上下文分片，底部 `Q & indexer_weights` 在所有 Rank 间完整复制。
2. **分布式 Top-K 索引器**（Distributed Top-K Indexer）：`Local Shard Top-K` $\to$ `All-Gather Candidate Scores` $\to$ `Global Merge -> Owned Local Top-K`（各分片仅保留属于自己的全局 Top-$k$ 索引）。
3. **分布式 Sparse MLA**（Distributed Sparse MLA）：`Local MLA (O_local, m, l)` $\to$ `All-Gather (m, l) & Rescale` $\to$ `All-Reduce (Sum) -> Final Output`。

---

### Slide 63 · 问答与开源延伸资源

![Slide 63：vLLM-TorchTPU 代码库、Qwen 3.5 / GLM-5.2 核函数路径与核心论文列表](/assets/slides/lec23-tpu-inference2/slide-63.jpg)

- **vLLM – TorchTPU 项目**：
  - 官方博客：[Introducing TorchTPU (PyTorch Blog)](https://pytorch.org/blog/introducing-torchtpu/)
  - 开源仓库：[vllm-project/vllm-torchtpu](https://github.com/vllm-project/vllm-torchtpu)
- **探索 Qwen 3.5 核心 TPU 核函数**：
  - 核函数总目录：[vllm-torchtpu/src/vllm_torchtpu/kernels](https://github.com/vllm-project/vllm-torchtpu/tree/main/src/vllm_torchtpu/kernels)
    - Ragged Paged Attention：[kernels/ragged_paged_attention](https://github.com/vllm-project/vllm-torchtpu/tree/glm-agentx/src/vllm_torchtpu/kernels/ragged_paged_attention)
    - Fused MoE：[kernels/fused_moe](https://github.com/vllm-project/vllm-torchtpu/tree/glm-agentx/src/vllm_torchtpu/kernels/fused_moe)
    - MegaBlox GMM：[kernels/megablox](https://github.com/vllm-project/vllm-torchtpu/tree/glm-agentx/src/vllm_torchtpu/kernels/megablox)
    - SparseCore 核函数：[kernels/sparse_core](https://github.com/vllm-project/vllm-torchtpu/tree/glm-agentx/src/vllm_torchtpu/kernels/sparse_core)
    - Gated DeltaNet（GDN）：[kernels/gdn](https://github.com/vllm-project/vllm-torchtpu/tree/glm-agentx/src/vllm_torchtpu/kernels/gdn)
- **探索 DCP GLM-5.2 核心核函数**：
  - 流式 Top-K 索引器：[deepseek_v4/streamindex_topk/streamindex_topk.py](https://github.com/vllm-project/vllm-torchtpu/blob/glm-agentx/src/vllm_torchtpu/kernels/deepseek_v4/streamindex_topk/streamindex_topk.py)
  - 稀疏 MLA 核函数：[mla/sparse](https://github.com/vllm-project/vllm-torchtpu/tree/glm-agentx/src/vllm_torchtpu/kernels/mla/sparse)
- **推荐论文阅读**：
  - [Ragged Page Attention - TPU (arXiv:2604.15464)](https://arxiv.org/abs/2604.15464)
  - [Fused MoE - TPU (arXiv:2611.17857v1)](https://arxiv.org/pdf/2611.17857v1)
