<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 在线服务与迭代级调度</div>
    <p>厘清离线推理与在线服务的本质分野，拆解 LLM Server 架构、重叠调度主循环，以及 ORCA 提出的 Continuous Batching 与 Selective Batching。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · KV Cache 显存墙与碎片根因</div>
    <p>量化推演单 Token KV 显存占用与 MoE 稀疏模型 32×–48× 批大小放大效应，揭示连续预分配导致 60%–80% 显存浪费的物理根源。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · PagedAttention 与源码剖析</div>
    <p>掌握非连续物理块表映射、引用计数驱动的写时复制（CoW）共享与整请求抢占恢复，并逐行精读 vLLM v0.1.7 的 Python 与 CUDA 核心源码。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 现代 vLLM 四大工程支柱</div>
    <p>深入异步调度与 Piecewise CUDA Graphs、DeepSeek V3.2 算子融合、DP/TP/EP/CP/PP 与 PD 分离混合部署（Kimi K2.5），以及混合架构动态内存池。</p>
  </div>
</div>

本讲改编自 vLLM 核心作者 **Woosuk Kwon** 的特邀课程，系统覆盖现代大语言模型推理引擎的理论基石与生产架构：前半程以 **ORCA**（OSDI 2022）与 **PagedAttention / vLLM**（SOSP 2023）为主线，解决迭代级动态批处理、KV Cache 虚拟分页显存管理、跨样本共享与抢占恢复问题，并深入 `vLLM v0.1.7` 源码；后半程切入现代生产级 vLLM 的四大性能支柱。前置注意力与架构压缩见 [Lecture 05 · 大语言模型架构](../lec05-llm-architecture/)、[Lecture 07 · 自回归生成与投机解码](../lec07-decoding/) 与 [Lecture 19 · FlashAttention 1–4](../lec19-flashattention/)；后续跨请求前缀缓存与阶段解耦见 [Lecture 21 · SGLang 与 RadixAttention](../lec21-sglang-serving/)、[Lecture 24 · Prefill-Decode 分离架构](../lec24-disaggregated-pd/) 与 [Lecture 29 · DistServe](../lec29-distserve-hao-zhang/)。

---

## 一、LLM 推理服务问题与调度引擎架构

### 1. 离线 Inference 与在线 Serving 的本质差异

尽管现代大语言模型运行在 NVIDIA H100 等顶级数据中心 GPU 上，单张卡实际能承载的在线请求速率往往仅有寥寥数个 QPS；对于包含长思维链推理的查询，单次响应甚至需要数分钟。与此同时，头部在线服务的并发体量已达到极高量级（典型生产规模：**2 亿 DAU**、日均 **25 亿条 Prompt**、峰值约 **30,000 reqs/s**）。

工程上必须严格区分**离线推理**（Inference）与**在线服务**（Serving）两类负载目标：

| 对比维度 | 离线推理（Inference） | 在线服务（Serving） |
| :--- | :--- | :--- |
| **执行模式** | 离线批量处理（Offline） | 在线实时交互（Online） |
| **用户与状态** | 单用户视角，无需维护跨请求会话状态 | 高并发多用户，必须维护 Session 数据与上下文 |
| **首要优化指标** | 吞吐量（Batch Throughput） | 延迟约束（TTFT / TPOT Latency）与吞吐联合帕累托最优 |

真实生产流量进一步衍生出三类典型服务交互模式，直接决定了显存与计算复用的设计空间：

1. **多用户单轮生成**（Multi-user Single Round Generation）：不同用户并发发送独立请求，但不同用户的 Prompt 之间可能存在完全相同或高度重合的前缀（如系统指令、公共模板）。
2. **多轮对话**（Multi-round Chat）：同一用户在多轮问答间交替输入新 Prompt，服务器必须权衡——是否将用户历史 KV Cache 持续驻留在 GPU 显存中等待下一轮到达，还是卸载至 CPU 内存或在下一轮重新计算？
3. **多路生成**（Multi-Generation / Parallel Sampling）：单次请求对同一条 Prompt（尤其是携带长 In-Context Examples 的 Prompt）要求生成多个候选回答（Answer 1 / 2 / 3）。若朴素执行三次独立推理，不仅重复计算前缀 Prefill，还会将前缀状态冗余存储三份。

<div class="intuition-box">
<div class="box-label">高效 LLM 推理服务器的五大系统目标</div>

1. **维护多用户会话**（Maintain multi-user sessions）；
2. **承载海量并发请求**（Handle massive user requests at one time）；
3. **支持超大参数模型与超长序列生成**（Enable Large Model and Long sequence generation）；
4. **联合优化吞吐与延迟**（Optimizing for Throughput and Latency）；
5. **协同利用 CPU/GPU 异构硬件**（Utilize heterogeneous devices）。

</div>

### 2. 自回归生成的串行依赖与现代 LLM Server 架构

自回归大模型的单次生成分为两个计算特征迥异的阶段：

- **Prefill（预填充阶段）**：一次性并行处理输入 Prompt 的全部 Token（例如 `"A red fox"` 通过 Embedding 与 $N$ 层 Transformer 并行前向），输出首个预测 Token（例如 `"sits"`）并生成初始上下文 KV 状态。
- **Decode（自回归解码阶段）**：每次仅将最新生成的单个 Token 送入网络，逐一产出 `"sits"` → `"on"` → `"a"` …，循环执行直至触发停止条件（达到最大序列长度如 1M tokens，或生成 `[EOS]` / `[EOT]` 等终止符）。

由于第 $t$ 步的输入严格依赖第 $t-1$ 步的采样输出，单条请求的 Decode 阶段存在不可消除的**串行数据依赖**（Sequential Dependency），无法在序列维度展开并行；单请求解码时 GPU 算术强度极低，必须通过**跨请求批处理**（Batching）把多条独立序列（如 `"Artificial Intelligence is the future"` 与 `"Alan Turing is a computer"`）合并执行，才能有效利用 GPU 的大规模并行算力。

现代主流推理框架（**vLLM** 与 **SGLang** 共享高度一致的系统分层）将整个在线服务拆解为前后端解耦的流水线架构：

```text
Client API (OpenAI-compatible API / Native generation API / Structured language frontend)
        │
        ▼
┌───────────────────────────────── LLM Server ─────────────────────────────────┐
│  FastAPI Server ──▶ Tokenizer ──▶ Request Queue ──▶ Scheduler               │
│                                                         │                    │
│                                                         ▼                    │
│                                                   Model Worker               │
│                                     [ Memory Pool │ KV Cache │ Attn Backend ]│
│                                                         │                    │
│  Client ◀───────── Streaming Response ◀────────── Detokenizer                │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 3. 请求调度器循环与批处理范式演进

调度器（Scheduler）在每次迭代中承担五项核心职责：① 接收新请求消息；② 流式返回模型输出；③ 检查停止条件；④ 重排请求并构建当前执行批次；⑤ 为运行批次与下一批次分配 KV Cache 显存。其基础逻辑可浓缩为一个五步主循环：

```python
while True:
    recv_reqs = recv_requests()
    process_input_requests(recv_reqs)
    batch = get_next_batch_to_run()
    result = run_batch(batch)
    process_batch_result(batch, result)
```

在真实生产调度器中（如 Slide 15 的 Overlap Schedule 实现），为隐藏 CPU 侧后处理与 GPU 侧前向计算之间的串行停顿，主循环采用**单步滞后重叠流水线**：在启动当前 `batch` 异步提交 GPU 计算的同时，CPU 立即取出上一轮 `result_queue.popleft()` 中的 `last_batch` 结果执行采样状态更新与输出流式回传（首轮通过 `ForwardMode.DUMMY_FIRST` 占位批次启动流水线，空闲时执行 `check_memory()` 自检并重置 `new_token_ratio`）。

```python
while True:
    recv_reqs = self.recv_requests()
    self.process_input_requests(recv_reqs)

    batch = self.get_next_batch_to_run()
    self.cur_batch = batch
    if batch:
        result = self.run_batch(batch)
        self.result_queue.append((batch.copy(), result))

    if self.last_batch is None:
        # 构造首步虚拟批次以启动重叠调度流水线，用于触发 sampling_info_done 事件
        tmp_batch = ScheduleBatch(
            reqs=None,
            forward_mode=ForwardMode.DUMMY_FIRST,
            next_batch_sampling_info=self.tp_worker.cur_sampling_info,
        )
        self.process_batch_result(tmp_batch, None)

    if self.last_batch:
        # 与当前 batch 的 GPU 计算并行，处理上一轮 batch 的计算结果
        tmp_batch, tmp_result = self.result_queue.popleft()
        tmp_batch.next_batch_sampling_info = (
            self.tp_worker.cur_sampling_info if batch else None
        )
        self.process_batch_result(tmp_batch, tmp_result)
    elif batch is None:
        # 服务端空闲时执行显存自检与状态重置
        self.check_memory()
        self.new_token_ratio = self.init_new_token_ratio

    self.last_batch = batch
```

然而，仅有调度循环还不够——不同请求的输入 Prompt 长度与输出生成长度差异悬殊，直接引发了批处理范式的两次关键跃迁：

1. **静态请求级批处理（Request-level Batching）的尾部气泡**：以 4 条请求 $S_1\text{–}S_4$ 为例（见下图 Slide 17），$S_3$ 在 $T_5$ 即生成 `END`、$S_1$ 在 $T_6$ 结束、$S_4$ 在 $T_7$ 结束，但朴素批处理必须等到最长的 $S_2$ 在 $T_8$ 完成后才能整体释放并接入下一批请求，导致大量时间步槽位空转，且先结束的用户被迫忍受额外延迟。
2. **连续批处理（Continuous Batching / Iteration-level Scheduling，ORCA, OSDI 2022）**：将调度粒度从「整批请求」细化到「**单次 Token 生成迭代**」。一旦某条请求在当前迭代产出 `END`（例如 $S_3$ 在 $T_5$ 结束），下一迭代 $T_6$ 立刻回收其槽位并插入新请求 $S_5$ 的 Prefill；同理 $S_1$ 于 $T_6$ 结束后在 $T_7$ 接入 $S_6$，$S_4$ 于 $T_7$ 结束后在 $T_8$ 接入 $S_7$（见下图 Slide 18）。
3. **选择性批处理（Selective Batching，ORCA, OSDI 2022）**：连续批处理会让同一个 Batch 中同时混杂处于 Decode 阶段的请求（各输入 1 个 Token，如 $x_{14}, x_{22}$）与处于 Prefill 阶段的请求（各输入多个 Token，如 $[x_{31}, x_{32}]$、$[x_{41}, x_{42}, x_{43}]$），它们的序列长度各不相同，无法直接拼成规则三维张量送入标准注意力层。ORCA 观察到：**除 Attention 外的所有算子（QKV 线性投影、Output 线性层、LayerNorm、GeLU、FFN）都是逐 Token 独立运算**，因此可以将全部输入 Token 展平拼接为一个二维张量（例如 $1+1+2+3 = 7$ 个 Token，形状 `[7, H]`）统一做 Batched GEMM；仅在进入 Attention 前通过 `Split` 按请求切分，交由专用 Attention Engine（如后文的 PagedAttention）结合各自不同长度的 KV Cache 分别计算，算完再 `Merge` 回 `[7, H]` 继续批处理后续层（见下图 Slide 19）。

![讲义 Slide 17：静态批处理必须等待批次内最长序列（S2）结束，产生严重空洞气泡](assets/slides/lec20-pagedattention/slide-17.jpg)

![讲义 Slide 18：ORCA 迭代级 Continuous Batching——任一请求结束即在下一迭代动态插入新请求](assets/slides/lec20-pagedattention/slide-18.jpg)

![讲义 Slide 19：ORCA Selective Batching——非 Attention 算子展平批处理，Attention 阶段拆分调用专用引擎](assets/slides/lec20-pagedattention/slide-19.jpg)

---

## 二、KV Cache 显存墙、MoE 并发放大与碎片根因

### 1. KV Cache 显存定量公式与吞吐瓶颈

传统前馈网络或 RNN/LSTM 推理只需保存当前层输出或定长隐状态；但在自回归 Transformer 中，每生成一个新 Token，第 $\ell$ 层的自注意力都必须与所有历史 Token 的 Key 和 Value 向量交互：

$$\text{Attn}(q_t, K_{1:t}, V_{1:t}) = \text{softmax}\!\left(\frac{q_t K_{1:t}^\top}{\sqrt{d_h}}\right) V_{1:t}$$

若不缓存历史状态，生成第 $t$ 个 Token 时就要重算前 $t-1$ 个 Token 在所有层的 $K, V$，时间复杂度飙升至 $O(t^2)$。因此推理引擎必须将每层的历史 Key 与 Value 常驻于 GPU HBM 中，构成 **KV Cache**。

<div class="formula-card">
<div class="box-label">核心方程 · 单 Token 与单请求 KV Cache 显存占用</div>

设模型有 $L$ 层 Transformer、每层 KV 注意力头数为 $n_{\text{kv}}$、单头维度为 $d_h$、每个数值元素占 $b$ 字节（FP16/BF16 取 $b=2$，FP32 取 $b=4$），因子 $2$ 对应 Key 与 Value 两份张量，则每新增 1 个 Token 消耗的 KV 显存为：

$$M_{\text{KV/tok}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot b$$

当采用标准多头注意力（MHA）时，$n_{\text{kv}} \cdot d_h = d_{\text{model}}$；当采用分组查询注意力（GQA，见 [L05](../lec05-llm-architecture/)）时，$n_{\text{kv}} < n_q$，显存按 $n_{\text{kv}}/n_q$ 比例缩减。对于总长度为 $S = S_{\text{prompt}} + S_{\text{gen}}$ 的单条请求，总 KV Cache 占用为：

$$M_{\text{KV/req}}(S) = S \cdot M_{\text{KV/tok}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot b \cdot S$$

</div>

<details class="problem-details">
<summary>展开核验：讲义 Slide 23 中 LLaMA3 70B（80 层、d=8192）的 2.5 MB/tok 与 20 GB/req 数值推导</summary>
<div class="details-body">

讲义第 23 页以 **LLaMA3 70B** 的层数 $L = 80$ 与隐藏维度 $d_{\text{model}} = 8192$ 展示 KV Cache 的庞大体量：

1. **按标准 MHA 全维度计算**：
   - 若以 **FP16/BF16（$b = 2$ 字节）** 存储：$M_{\text{KV/tok}} = 2 \times 80 \times 8192 \times 2 = 2{,}621{,}440\text{ bytes} = \mathbf{2.5\text{ MiB/tok}}$。
   - 若如幻灯片括号所写以 **FP32（$b = 4$ 字节）** 存储完整 MHA，则应为 $2 \times 80 \times 8192 \times 4 = 5.0\text{ MiB/tok}$（幻灯片中 `2.5 MB` 与 `FP32` 并列属于常见估算笔误：2.5 MiB 实际对应 **FP16 下的 MHA**，或单份 K/V 的 FP32 规模）。
   - 取 $M_{\text{KV/tok}} = 2.5\text{ MiB/tok}$，在上下文长度 $S = 8\text{K} = 8192$ tokens 下，**单条用户请求**即占用：
     $$M_{\text{KV/req}} = 2.5\text{ MiB} \times 8192 = 20{,}480\text{ MiB} = \mathbf{20\text{ GiB}}$$
2. **补充：真实 LLaMA 3 70B 启用 GQA 后的实际占用**：生产版 Llama 3 70B 采用 $n_q = 64, n_{\text{kv}} = 8, d_h = 128$（即 $8\times$ GQA 压缩），在 BF16（$b=2$）下：
   $$M_{\text{KV/tok}}^{\text{GQA}} = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\text{ bytes} = 320\text{ KiB/tok}$$
   此时 8K 上下文单请求占 $2.5\text{ GiB}$——但若上下文扩展至 128K，单请求仍高达 **40 GiB**，KV Cache 依然是决定并发上限的绝对瓶颈。

</div>
</details>

在单卡推理中，显存的绝大部分被静态模型权重占据，**剩余可用于 KV Cache 的显存容量直接框死了最大并发批大小，进而线性决定了系统吞吐上限**。以 2023 年典型配置 **13B LLM 部署在 NVIDIA A100-40GB** 为例（见下图 Slide 25）：

- **模型参数（FP16）**：占 **26 GB**（65%）；
- **KV Cache 可用空间**：占 **12 GB**（30%）；
- **激活与临时开销（Others）**：约 **2 GB**（5%）。

当 KV Cache 显存管理低效（高碎片）时，12 GB 空间仅能容纳 **Batch Size = 8** 条请求，系统吞吐被锁死在 **0.8 reqs/s**；一旦消除 KV Cache 浪费，同等 12 GB 显存可同时承载 **Batch Size = 40** 条请求，吞吐直接跃升至 **3.2 reqs/s**（**4×** 提升）。

![讲义 Slide 25：A100-40GB 部署 13B LLM 的显存分配与 KV 管理效率对并发批大小和吞吐的杠杆效应](assets/slides/lec20-pagedattention/slide-25.jpg)

### 2. 稀疏 MoE 架构对 KV Cache 需求的极端放大

进入 2025–2026 年的超大规模稀疏混合专家（MoE，详见 [Lecture 14 · 混合专家模型系统](../lec14-moe/)）时代，KV Cache 的容量矛盾进一步激化：

- **DeepSeek V3**：总专家数 $E = 256$，每 Token 激活 top-$k = 8$ 个专家，稀疏度达 **$E / k = 32\times$**；
- **Kimi K2**：总专家数 $E = 384$，每 Token 激活 top-$k = 8$ 个专家，稀疏度高达 **$E / k = 48\times$**。

这意味着在负载均衡的理想情况下，一个大小为 $B$ 的 Decode 批次进入 MoE FFN 层后，**每个专家实际仅分摊到 $B_{\text{expert}} = \frac{k}{E} B$ 个 Token**（仅占全批次的 $1/32$ 到 $1/48$）。为了使单个专家的线性层矩阵乘达到硬件算术强度临界点 $I^*$（从而打满 GPU Tensor Core 算力），MoE 模型所需的全局并发批大小必须比同等活跃参数量的稠密模型放大 **$E/k = 32\times\text{–}48\times$**：

$$B_{\text{MoE}}^* \approx \frac{E}{k} \cdot B_{\text{dense}}^* \implies M_{\text{KV, total}}^{\text{MoE}} = B_{\text{MoE}}^* \cdot S \cdot M_{\text{KV/tok}} \propto \frac{E}{k}$$

批大小放大数十倍，直接导致并发驻留的 KV Cache 空间需求成比例暴涨——这使得高效 KV Cache 显存管理从「重要优化」升级为 MoE 在线服务能否跑通高吞吐工作区的先决条件。

### 3. 连续预分配的三重显存浪费

为什么在 PagedAttention 出现之前，已有推理系统（包括引入 Continuous Batching 的 ORCA）依然存在严重的显存浪费？根本原因在于它们沿用了传统深度学习静态张量习惯：**为每条请求预先分配一块连续的显存空间，大小等于该请求可能达到的最大序列长度（`max_seq_len`）**。

这种连续预分配（Pre-allocated Contiguous KV）在自回归变长生成下必然导致两类结构性碎片：

1. **内部碎片**（Internal Fragmentation）：
   - **未知输出长度的过度预留**（Over-reservation）：例如请求 A 的 Prompt 仅 3 个 Token（`"Artificial Intelligence is"`），系统却不得不按其 `max_length`（如 2048）预留一整段连续 `<resv>` 槽位；即便请求最终只生成了 50 个 Token 就输出 `[EOS]`，剩余近 2000 个槽位在整个请求生命周期内都被白白锁定，其他请求无法使用。
   - **已预留但尚未生成的未来槽位**（Reserved slots）：即便假设拥有「先知（Oracle）」能精准预知每条请求最终恰好生成 500 个 Token，在刚生成第 10 个 Token 的时刻，后面 490 个连续槽位也必须提前锁死，平均一半生命周期内处于闲置状态。
2. **外部碎片**（External Fragmentation）：不同请求配置的最大长度各不相同，请求不断到达与完成释放后，连续地址空间被切得支离破碎，产生大量小于新请求所需连续长度的零散空洞，导致总体空闲显存充足却无法分配。

Slide 28 的实测剖析数据定量揭示了这一浪费的惊人程度（见下图）：

| 连续分配基线方案 | 策略含义 | 有效 KV 状态占比 | 内部碎片占比 | 外部碎片及其他占比 | 总浪费率 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Orca (Max)** | 按模型全局最大长度（如 2048）预分配连续空间 | **20.4%** | 70.6% | 8.9% | **79.6%** |
| **Orca (Pow2)** | 按大于等于真实长度的最小 2 的幂次预分配 | **26.8%** | 31.5% | 41.6% | **73.2%** |
| **Orca (Oracle)** | 理想化先知：精确预知输出长度并提前连续分配 | **38.2%** | 25.2% | 36.6% | **61.8%** |

![讲义 Slide 28：传统连续分配方案下 KV Cache 显存利用率实测——仅有 20%–40% 用于存储真实 Token 状态](assets/slides/lec20-pagedattention/slide-28.jpg)

<div class="takeaway">

**核心诊断**：在传统连续 KV 显存管理下，哪怕具备无法在现实中实现的「输出长度先知（Oracle）」，也仅有 **38.2%** 的 KV 显存用于存放真实 Token 状态；实际工程方案（Max / Pow2）的真实利用率更是低至 **20.4%–26.8%**。消除碎片的关键在于彻底打破「逻辑连续的序列必须存储在物理连续的显存」这一假设。

</div>

---

## 三、PagedAttention：KV Cache 分页虚拟化、共享与抢占

受操作系统**虚拟内存分页**（OS Virtual Memory Paging）启发，Kwon et al.（SOSP 2023）提出 **PagedAttention**：在 GPU 应用层对注意力机制的 KV Cache 实施显存分页与虚拟化管理。

### 1. KV Block 抽象、块表映射与按需分配流程

PagedAttention 的核心数据结构极其简洁：

- **KV Block（KV 块）**：将物理 KV 显存池预先划分为等大的固定尺寸内存块，每个块按从左到右的顺序存储连续 $B$ 个 Token 的 Key 和 Value 向量（$B$ 称为 **Block Size**，vLLM 默认 $B = 16$；下述演示图例取 $B = 4$）。
- **逻辑块与物理块分离**：每条请求看到的是一组连续编号的**逻辑 KV 块**（Logical KV Blocks：block 0, block 1, …），而真实数据存放在显存池中任意位置的**物理 KV 块**（Physical KV Blocks）内，物理地址无需相邻。
- **块表（Block Table）**：每个请求维护一张单级块表，记录「逻辑块号 → 物理块号（`Physical block number`）」的映射关系以及该块当前已填充槽位数（`# Filled`）。

沿讲义 Slides 31 & 34–38 的经典示例（Block Size $B = 4$），逐拍追踪请求 A 的完整生命周期：

```text
Step 0 — Prefill 输入 Prompt: "Alan Turing is a computer scientist" (6 tokens)
  逻辑块视图:
    Logical block 0: [Alan | Turing | is | a]           ──► Block Table[0] = (Phys 7, Filled=4)
    Logical block 1: [computer | scientist | _ | _]     ──► Block Table[1] = (Phys 1, Filled=2)
  ★ 此时仅分配 2 个物理块（Phys 7 与 Phys 1），不预留任何未来块！

Step 1 — Decode 生成 "and" (第 7 个 token)
  逻辑块 1 尚余 2 个空槽，直接原地写入 Phys 1 的第 3 个槽位:
    Logical block 1: [computer | scientist | and | _]   ──► Block Table[1] = (Phys 1, Filled=3)

Step 2 — Decode 生成 "mathematician" (第 8 个 token)
  写入 Phys 1 最后一个槽位，逻辑块 1 填满:
    Logical block 1: [computer | scientist | and | mathematician]
                                                        ──► Block Table[1] = (Phys 1, Filled=4)

Step 3 — Decode 生成 "renowned" (第 9 个 token)
  逻辑块 1 已满，按需从空闲链表分配一个新物理块（例如 Phys 5）并追加块表项:
    Logical block 2: [renowned | _ | _ | _]             ──► Block Table[2] = (Phys 5, Filled=1)
```

### 2. 碎片率定量推导与交互显存预算模拟

由于所有物理块尺寸严格一致且无需物理连续，PagedAttention 的显存浪费呈现出近乎最优的数学界：

<div class="formula-card">
<div class="box-label">核心推导 · PagedAttention 碎片上界与有效容量倍率</div>

1. **外部碎片严格为零**：任意物理块均可满足任意序列的新增块请求，分配粒度恒为 1 个 Block，彻底消除外部空洞。
2. **内部碎片仅发生在每条序列的最后一个块**：设序列最终长度为 $L$，块大小为 $B$，则该序列分配的物理块数为 $N_{\text{blk}} = \lceil L / B \rceil$，末块浪费槽位数为：
   $$W_{\text{int}}(L) = B \cdot \left\lceil \frac{L}{B} \right\rceil - L \in \{0, 1, \dots, B - 1\}$$
3. **期望碎片率**：当请求长度在模 $B$ 意义下近似均匀分布时，每条序列平均浪费 $\mathbb{E}[W_{\text{int}}] = \frac{B-1}{2} \approx \frac{B}{2}$ 个 Token 槽位。对于平均序列长度 $\bar{L}$，系统级显存浪费率仅为：
   $$\eta_{\text{waste}} \approx \frac{B / 2}{\bar{L}}$$
   代入讲义 Slide 39 典型规模（$\bar{L} \approx 1000$ tokens、$B \approx 10\text{–}16$ tokens），内部碎片率仅约 **$0.5\%\text{–}0.8\%$**（实际利用率超过 **96%–99%**），相对传统连续预分配的 20%–40% 利用率实现 **2.5×–5×** 的有效 KV 容量提升。

</div>

<div class="interactive-widget"><div data-widget="llmsys-kv-paged"></div></div>

**动手观察建议（操作上方模拟器）**：
- **实验 1（碎片率与序列长度的关系）**：保持可用 KV 显存 `32 GB`、KV Heads `8`（对应 Llama-3-8B 32 层 GQA 结构），将平均序列长度从 `512` 逐步拉升到 `16384`。观察顶部徽章中的内部碎片率如何遵循 $\frac{B/2}{\bar{L}} = \frac{8}{\bar{L}}$ 从 `1.56%` 骤降至 `0.05%`，同时单请求 KV 从 `64.0 MB` 增至 `2048.0 MB`，最大并发请求数相应从 `512` 压缩至 `16`。
- **实验 2（MHA vs. GQA 的并发杠杆）**：固定序列长度 `4096`、KV 显存 `32 GB`，将 `GQA KV Heads` 从 `32`（标准 MHA）拨回 `8`（4:1 GQA）乃至 `4`（8:1 GQA）。观察每 Token KV 开销与每 16-token Block 体积如何按比例缩减 4×–8×，从而将最大并发批大小从 `16` 直接解放到 `64` 甚至 `128`，直观感受架构级压缩（[L05](../lec05-llm-architecture/)）与系统级分页（本讲）的乘性协同。

### 3. 基于虚拟化块表的注意力计算与内核开销

在解码步计算自注意力时，PagedAttention 核函数执行两步操作：① 根据当前请求的 `block_table` 定位各个非连续物理块；② 将每个物理块读入寄存器/SRAM 后**即时执行点积与加权求和**（on the fly），避免先在 HBM 中把分散的 KV 块拷贝拼接成一块巨大的连续张量（即 **avoid materializing gathered keys and values**）。

讲义 Slide 33 给出了标准连续注意力与分页注意力的语义对照伪代码（注意生产 CUDA 内核不会显式执行 `key_cache[block_table]` 物化拷贝，且可与 [FlashAttention](../lec19-flashattention/) 的 Online Softmax 分块归约无缝结合）：

```python
# 1. 标准连续 KV Cache 注意力（依赖静态预分配 max_kv_len）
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


# 2. PagedAttention 语义伪代码（通过 block_table 索引全局非连续物理块池）
def paged_attn(
    query: torch.Tensor,        # [batch, 1, head_size]
    key_cache: torch.Tensor,    # [total_num_blocks, block_size, head_size]
    value_cache: torch.Tensor,  # [total_num_blocks, block_size, head_size]
    kv_len: int,
    block_table: torch.Tensor,  # [batch, num_blocks]
) -> torch.Tensor:              # [batch, 1, head_size]
    batch, _, head_size = query.shape
    key = key_cache[block_table]              # [batch, num_blocks, block_size, head_size]
    key = key.view(batch, -1, head_size)[:, :kv_len]
    value = value_cache[block_table]          # [batch, num_blocks, block_size, head_size]
    value = value.view(batch, -1, head_size)[:, :kv_len]
    scores = torch.einsum("bqd,bkd->bqk", query, key)
    scores = scores.softmax(dim=-1)
    return scores @ value
```

**间接寻址的代价与收益**：由于核函数需要通过 `block_table` 做一次表查找（memory indirection），单次 PagedAttention CUDA 内核延迟相比连续 KV 核函数会增加约 **5%–10%**。但这一微小算子开销换来了 **2.5×–5×** 的并发批大小提升，从端到端系统吞吐角度看收益呈压倒性正值。

### 4. 基于引用计数与写时复制（Copy-on-Write）的跨序列 KV 共享

虚拟分页带来的第二项重大红利是**零拷贝块共享**（KV Block Sharing）：不同序列只要逻辑块表指向同一个物理块编号，即可天然共享底层 KV 数据；每个物理块维护一个引用计数 `ref_count`，当某个序列试图修改共享块时，再按需触发**写时复制**（Copy-on-Write, CoW）。

#### （1）并行采样（Parallel Sampling）

设用户提交一条长 Prompt（例如 `"The future of cloud computing is likely to be characterized by several key trends"`）并要求同时采样 $K$ 条候选输出（Sample A / B / …）：

1. **Prompt Prefill 阶段**：所有 $K$ 条样本的逻辑块表均指向同一组 Prompt 物理块（例如 `"The future of cloud"`、`"comput-ing is likely to"`、`"be charac-terized by several"`、`"key trends"`），各物理块 `ref_count = K`，**前缀 KV 仅存一份**。
2. **Decode 分叉触发 CoW**：假设最后一个 Prompt 块 `["key", "trends", _, _]` 尚未填满（`ref_count = 2`）。当 Sample A 生成 `"that"` 时，检测到末块 `ref_count > 1`，于是分配一个新物理块、将原末块中的 `"key trends"` 拷贝过去并追加 `"that"`，同时将原块 `ref_count` 减为 1；随后 Sample B 生成 `"each"` 时，原块 `ref_count` 已降为 1，直接原地写入即可，无需再次拷贝！结果：**除最后一个未满的 Prompt 块外，其余全部 Prompt 物理块在所有样本间永久共享**。

#### （2）束搜索（Beam Search）

在 Beam Search（详见 [Lecture 07](../lec07-decoding/)）中，候选路径在每一步动态派生（fork）与剪枝淘汰（kill），共享关系形如一棵动态演化的**进程树**（Process Tree）。例如对 Prompt `"Alan Turing is a"` 展开 3 条束（Beam 0 / 1 / 2）：

- 早期块同时被 3 条束共享（`ref_count = 3`）；
- 中期分支（如 `"famous"` → `"British"`）可能被 2 条存活束共享（`ref_count = 2`）；
- 一旦某分支在 Top-$k$ 排序中被淘汰，仅需遍历其块表递减 `ref_count`，归零的物理块立刻回收到空闲池，存活分支不受任何影响——完全不需要像传统实现那样每步在 HBM 中搬移整段历史 KV 张量！

#### （3）共享节省率定量分析与实测数据

<div class="formula-card">
<div class="box-label">块共享显存节省率解析式（Parallel Sampling）</div>

设单条请求的 Prompt 长度为 $L_p$、每条样本平均输出长度为 $L_o$、并行采样数为 $K$（忽略末块常数项 $O(B)$）：
- **无共享**所需总块数近似为 $K(L_p + L_o)/B$；
- **共享 Prompt** 所需总块数近似为 $(L_p + K L_o)/B$；
- 因此显存节省比例为：
  $$\text{Memory Saving} = \frac{\text{\#blocks saved}}{\text{\#total blocks without sharing}} \approx \frac{(K - 1) L_p}{K (L_p + L_o)} = \left(1 - \frac{1}{K}\right)\frac{L_p}{L_p + L_o}$$

而在 Beam Search 中，不仅 Prompt 被共享，**解码过程中存活束共享的公共生成前缀也会叠加复用**，因此节省率远高于同等宽度下的 Parallel Sampling。

</div>

下表汇总 Slide 45 在 **OPT-13B + 1×A100-40GB + ShareGPT 数据集**上的实测显存节省比例（见下图）：

| 并行度 / 束宽（$K$） | Parallel Decoding 显存节省率 | Beam Search 显存节省率 |
| :---: | :---: | :---: |
| **$K = 2$** | **16.2%** | **44.3%** |
| **$K = 4$** | **25.7%** | **61.0%** |
| **$K = 6$** | **30.5%** | **66.3%** |

![讲义 Slide 45：OPT-13B 在 ShareGPT 上的块共享显存节省实测——Parallel Sampling 最高省 30.5%，Beam Search 最高省 66.3%](assets/slides/lec20-pagedattention/slide-45.jpg)

### 5. 显存耗尽与请求级抢占恢复（Preemption & Recovery）

由于不再按最大长度预分配，当多条并发请求同时变长、物理块池全部占满时（例如 Request A 与 Request B 占满所有物理块，下一步 Request B 生成 `"be"` 需要分配新块时无可用块），调度器必须触发**抢占**（Preemption）：临时释放部分请求的 KV Cache，确保剩余请求顺利完成并释放显存，随后再恢复被抢占的请求。

#### 两个核心设计原则

1. **整请求全有或全无（All-or-Nothing Request-level Preemption）**：自回归解码每一步都需要读取该请求的**全部历史 Token**，因此不能像操作系统那样只换出部分冷页面——一旦决定抢占某请求，必须将其所有物理块整体释放或换出。
2. **先来先服务防饥饿（FCFS Policy）**：按到达时间排序，优先抢占**最晚到达**（最新加入运行队列）的请求，确保早到请求优先完成。

#### 两种恢复机制：Swapping vs. Recomputation

| 恢复策略 | 工作机制 | 关键性能特征 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **Option 1：Swapping（换出至 CPU）** | 将被抢占请求的物理 KV 块通过 PCIe 拷贝至主机 CPU 内存，待 GPU 有空闲块后再换回 | **强依赖 Block Size**：块越小，零碎小包 PCIe 传输启动开销越高、有效带宽越低；总开销 = Swap out + Swap in | 多序列共享复杂状态（如 Beam Search，重算多条分叉路径成本高） |
| **Option 2：Recomputation（丢弃并重算）** | 直接丢弃被抢占请求的 KV 块，将其已生成文本拼接回原 Prompt 重新排队，恢复时作为一次 Prefill 并行重算全部 KV | **对 Block Size 不敏感且出人意料地快**：Prefill 阶段所有历史 Token 可在 GPU Tensor Core 上并行计算（计算受限），延迟近乎恒定 | 单序列请求（vLLM 默认主力策略：**FCFS + Recomputation**） |

![讲义 Slide 49：256 个 Token 的 Swap（换入+换出）与 Recomputation 延迟随 Block Size 的变化曲线](assets/slides/lec20-pagedattention/slide-49.jpg)

<details class="problem-details">
<summary>展开推导：为什么 Slide 49 曲线中 Swapping 与 Recomputation 恰好在 Block Size ≈ 16 处交叉？</summary>
<div class="details-body">

对总长度 $S = 256$ tokens 的请求建立两类恢复延迟的一阶物理模型：

1. **Swapping 往返延迟（PCIe 带宽 + 单次传输固定延迟）**：
   设单 Token KV 字节数为 $m = M_{\text{KV/tok}}$，块大小为 $B$，则共需发起 $N_{\text{blk}} = S / B$ 次独立块拷贝（往返合计 $2 S / B$ 次）。设 PCIe 有效持续带宽为 $\text{BW}_{\text{PCIe}}$，每次小块异步拷贝的固定驱动/启动开销为 $\alpha$，则：
   $$T_{\text{swap}}(B) \approx 2 \left( \frac{S \cdot m}{\text{BW}_{\text{PCIe}}} + \frac{S}{B} \cdot \alpha \right)$$
   - 当 $B = 1, 2, 4$ 时，第二项 $\frac{2S\alpha}{B}$ 主导延迟（Slide 49 中 $B=1$ 时 Swap in+out 高达 **~138 ms**，$B=2$ 为 ~90 ms，$B=4$ 为 ~61 ms）；
   - 当 $B \ge 32$ 时，固定启动开销被充分摊薄，曲线趋近 PCIe 持续带宽下限（Swap out ~16 ms + Swap in ~17 ms ≈ **33–35 ms**）。
2. **Recomputation 延迟（Prefill 并行矩阵乘）**：
   设模型每 Token 一次前向计算的 FLOPs 约为 $2\Phi$（$\Phi$ 为参数量），GPU 有效算力为 $P_{\text{eff}}$，则将 256 个历史 Token 并行重算一次的延迟几乎与 $B$ 无关：
   $$T_{\text{recomp}} \approx \frac{2 \Phi \cdot S}{P_{\text{eff}}}$$
   在 A100 跑 OPT-13B（$\Phi = 1.3\times 10^{10}$）下，$T_{\text{recomp}}$ 稳定在 **~38–40 ms** 水平线。
3. **交叉点决策**：两条曲线恰好在 **$B = 16$**（也正是 vLLM 默认 Block Size）附近相交（约 **40 ms**）。因此当 $B \le 16$ 时，Recomputation 既省去 CPU 内存占用与 PCIe 竞争，又比 Swapping 更快；当 $B \ge 32$ 且 PCIe 充裕时，Swapping 略具优势但需要额外维护主机端换出空间。

</div>
</details>

### 6. PagedAttention 与操作系统虚拟内存的精确对比

尽管 PagedAttention 借鉴了 OS 分页思想，但 GPU 推理工作负载的确定性与可重计算性使其系统设计比通用 OS 更轻巧：

| 对比维度 | 操作系统虚拟内存（OS Virtual Memory） | PagedAttention（GPU KV Cache） |
| :--- | :--- | :--- |
| **分页目的** | 固定大小 Page 映射物理页框，消除外部碎片 | 固定大小 KV Block 映射物理块，消除外部碎片并压低内部碎片 |
| **共享机制** | 跨进程共享只读代码/数据页 + Copy-on-Write | 跨样本/跨束共享 KV 块 + 引用计数与 Copy-on-Write |
| **页表层级** | 多级页表（如 x86-64 四级页表）+ 硬件 TLB 缓存 | **单级块表**（Single-level Block Table）：块表相比实际 KV 向量微不足道 |
| **缺页/抢占恢复** | 按单个冷页换出至磁盘 Swap 分区（无法凭空重算进程状态） | **整请求级抢占** + 支持**无状态重计算恢复**（Recomputation） |

### 7. 端到端吞吐基准结果（SOSP 2023）

在 **OPT-13B + 1×A100-40GB** 上对比 FasterTransformer（FT）、三种内存管理变体的 ORCA（Max / Pow2 / Oracle）与 vLLM，实验结果直观印证了「消除碎片 + 块共享 → 批大小倍增 → 吞吐跃升」的完整因果链：

#### （1）Greedy Decoding（ShareGPT 轨迹，Slide 51）

| 系统 | 平均并发批大小（# Batched Requests） | 端到端吞吐（req/s） | 相对 Orca (Pow2) 加速比 |
| :--- | :---: | :---: | :---: |
| **FasterTransformer (FT)** | — | 0.2 | 0.25× |
| **Orca (Max)** | 7.00 | 0.5 | 0.63× |
| **Orca (Pow2)** | 9.81 | 0.8 | 1.00× |
| **Orca (Oracle)** | 13.62 | 1.1 | 1.38× |
| **vLLM (PagedAttention)** | **30.42** | **1.9** | **2.4×**（相对 FT 达 **9.5×**） |

![讲义 Slide 51：OPT-13B 在 ShareGPT 轨迹上的贪心解码吞吐与平均并发批大小对比](assets/slides/lec20-pagedattention/slide-51.jpg)

#### （2）Beam Search（Alpaca 轨迹，Slide 52）

随着束宽增大，跨束共享的显存红利持续放大，vLLM 相对 Orca (Pow2) 的加速比从 **1.8×** 一路攀升至 **3.5×**：

| 解码设置 | Orca (Max) | Orca (Pow2) | Orca (Oracle) | **vLLM** | **vLLM vs. Orca (Pow2)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **No beam search** | 4.0 req/s | 16.0 req/s | 21.0 req/s | **28.0 req/s** | **1.8×** |
| **Beam width = 2** | 1.2 req/s | 7.0 req/s | 9.0 req/s | **17.0 req/s** | **2.4×** |
| **Beam width = 4** | 0.2 req/s | 3.0 req/s | 5.0 req/s | **9.5 req/s** | **3.2×** |
| **Beam width = 6** | 0.2 req/s | 2.0 req/s | 3.0 req/s | **7.0 req/s** | **3.5×** |

![讲义 Slide 52：OPT-13B 在 Alpaca 轨迹上不同束宽的吞吐对比——束宽越大，块共享带来的加速比越显著](assets/slides/lec20-pagedattention/slide-52.jpg)

---

## 四、vLLM v0.1.7 源码级精读（SOSP'23 对应实现）

本节对照讲义 Slides 53–61，逐模块拆解 SOSP 2023 论文背后的固定源码版本 **vLLM `v0.1.7`**（commit `90eb3f4`，Apache-2.0 协议）。全部核心机制分布在以下 5 个文件中：

| 核心概念 | 源码路径（`v0.1.7`） | 关键类 / 函数 |
| :--- | :--- | :--- |
| KV 块、块表与引用计数 | `vllm/block.py`、`vllm/core/block_manager.py` | `LogicalTokenBlock`、`PhysicalTokenBlock`、`BlockAllocator`、`BlockSpaceManager`、`append_slot`、`fork`、`free` |
| 调度准入与抢占恢复 | `vllm/core/scheduler.py` | `Scheduler` 准入循环、尾部抢占、`_preempt` |
| 基于块表的注意力计算 | `tests/kernels/test_attention.py`、`csrc/attention/attention_kernels.cu` | `ref_single_query_cached_kv_attention`、CUDA 核函数块查找 |

### 1. 逻辑块与物理块元数据：`vllm/block.py`（L9–63）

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

- `LogicalTokenBlock` 是序列侧的纯逻辑视图：维护 `block_size`（默认 **16 tokens**）个 `token_ids` 槽位与已填充计数 `num_tokens`，**本身不持有任何 KV 张量数据**。
- `PhysicalTokenBlock` 同样是轻量的 Python 元数据对象：仅记录所在设备 `device`（GPU 或 CPU）、对应到底层预分配 KV Cache 显存池的整型下标 `block_number`，以及驱动共享、释放与 CoW 的核心状态量 **`ref_count`**。

### 2. 物理块空闲链表分配器：`BlockAllocator`（`vllm/core/block_manager.py` L9–47）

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

- 引擎初始化时一次性测算剩余可用 GPU 显存，预创建全部物理块对象并压入普通列表 `free_blocks`（$O(1)$ 栈式弹出/归还）。
- `allocate()` 弹出一个物理块并将 `ref_count` 置 1；调度器总会先调用 `can_allocate()` 校验，因此这里的 OOM 异常属于安全护栏。
- `free()` 仅执行 `ref_count -= 1`（并检测 Double Free）；**唯有当最后一个共享者释放使 `ref_count == 0` 时，物理块才真正回收到 `free_blocks`**。

### 3. 块表管理、水位线准入与 CoW：`BlockSpaceManager`（`vllm/core/block_manager.py` L57–239）

#### （1）准入校验与 Prompt 块表初始化（L57–106）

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

- **水位线保护（Watermark）**：`can_allocate()` 要求分配完该 Prompt 后 GPU 仍至少保留 `watermark_blocks`（默认 **$\ge 1\%$** 的总物理块），为正在解码的序列预留缓冲，防止频繁触发抢占抖动。
- **序列组天然共享**：对于同一 `SequenceGroup` 内的多条并行采样序列，只分配一套 Prompt 物理块，直接设 `block.ref_count = seq_group.num_seqs()`，再给每条序列浅拷贝一份块表列表 `block_table.copy()`。

#### （2）逐解码步槽位追加与写时复制（L115–139）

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

`append_slot()` 在每个 Decode 步为序列的最新 Token 预留 KV 槽位，逻辑清晰地覆盖了全部三种状态分支：

1. **末块已满需要新块**（`len(block_table) < len(logical_blocks)`）：分配一个全新的物理块挂入块表，无需任何拷贝，返回 `None`。
2. **末块未满且独占**（`last_block.ref_count == 1`）：直接原地写入下一个空槽，返回 `None`。
3. **末块未满且共享**（`last_block.ref_count > 1`）：**触发 CoW**——分配新块 `new_block`，更新本序列块表末项，调用 `free(last_block)` 递减原块引用计数，并将 `(src_block_id, dst_block_id)` 对返回给调度器，由 Worker 在模型前向计算前批量执行 GPU 物理块拷贝。注意：若最初有 $K$ 条序列共享该末块，前 $K-1$ 条序列依次触发 CoW 拷贝，第 $K$ 条序列观测到 `ref_count == 1` 时直接原地写入，省去 1 次无谓拷贝！

#### （3）`fork()` 与 `free()`：驱动 Beam Search 动态树共享（L141–239）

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

`fork()` 仅浅拷贝父序列块表并对每个物理块执行 `ref_count += 1`，**零新显存分配**；Parallel Sampling 在 Prompt 后执行一次 `fork`，Beam Search 则在每一步解码后按得分对存活路径动态 `fork` 与 `free`。

### 4. 调度器准入与抢占：`vllm/core/scheduler.py`（L127–340）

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

def _preempt(...):
    if seq_group.get_max_num_running_seqs() == 1:
        preemption_mode = PreemptionMode.RECOMPUTE
    else:
        preemption_mode = PreemptionMode.SWAP
```

这段源码完整体现了 v0.1.7 调度器的四个设计决策：

1. **优先恢复换出请求**：仅当 `self.swapped` 队列为空时，才按 FCFS 从 `waiting` 队列准入新 Prompt（直至 `can_allocate()` 失败或触达单步 Token/序列预算上限）。
2. **最晚到达优先被抢占**：`self.running` 按到达时间从早到晚排列；为队首最老请求 `pop(0)` 追加槽位失败时，反复从队尾弹出最年轻的 `victim_seq_group = self.running.pop(-1)` 执行抢占，直至释放出足够物理块。
3. **自动选择恢复模式**：若被抢占请求组最多只有 1 条活跃序列，直接选用 `RECOMPUTE`（释放物理块并重新入队）；若包含多条共享块序列（如 Beam Search），则选用 `SWAP` 换出至 CPU 以避免丢弃复杂的分叉历史。
4. **v0.1.7 的阶段约束**：在此早期版本中，单次迭代要么执行全 Prefill（准入新请求），要么执行全 Decode；后续现代 vLLM 引入了 Chunked Prefill 以实现同批自由混排。

### 5. PyTorch 参考实现与 CUDA 核函数块查找

#### （1）PyTorch 单元测试参考实现（`tests/kernels/test_attention.py` L39–74）

```python
def ref_single_query_cached_kv_attention(...):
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

任意逻辑位置 $j \in [0, \text{context\_len})$ 对应的精确物理寻址公式一目了然：

$$\text{physical\_block} = \text{block\_table}\!\left[\lfloor j / B \rfloor\right], \qquad \text{slot\_offset} = j \bmod B$$

#### （2）生产 CUDA 核函数核心寻址片段（`csrc/attention/attention_kernels.cu` L142–170）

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

<div class="intuition-box">
<div class="box-label">CUDA 核函数底层访存精妙之处</div>

- **线程映射**：每个 `(head, sequence)` 分配一个 CUDA Thread Block；Block 内各 Warp 以跨步方式（`block_idx += NUM_WARPS`）并行遍历该序列的所有逻辑块。
- **极简间接层**：相比连续 KV 注意力内核，PagedAttention 仅多出 `physical_block_number = block_table[block_idx]` 这一条整型查表指令，物理块可离散存放在预分配显存池的任意位置。
- **16 字节向量化合并访存**：`k_cache` 布局专门按 `x = 16 / sizeof(scalar_t)`（FP16 下 `x = 8` 个元素）交错打包，使每个线程组单条向量访存指令恰好读取 **16 字节**（128-bit `LDG.E.128` 满宽合并加载），最大化压榨 HBM 带宽（参见 [Lecture 03 · GPU 性能加速](../lec03-gpu-acceleration/)）。

</div>

---

## 五、现代生产级 vLLM 引擎的四大优化支柱

经过数年演进，现代 vLLM 已从最初的 PagedAttention 原型成长为全栈高性能推理引擎。对外提供两种标准接口：

1. **离线批量 Python 接口（`LLM` 类）**：
   ```python
   from vllm import LLM

   prompts = ["Hello, my name is", "The capital of France is"]
   llm = LLM(model="Qwen/Qwen3-VL-8B-Instruct")
   outputs = llm.generate(prompts)
   ```
2. **在线 OpenAI 兼容服务器（FastAPI + Rust Router）**：
   ```bash
   # 启动服务端
   vllm serve Qwen/Qwen3-VL-8B-Instruct

   # 客户端调用
   curl http://localhost:8000/v1/completions \
     -H "Content-Type: application/json" \
     -d '{
       "model": "Qwen/Qwen3-VL-8B-Instruct",
       "prompt": "San Francisco is a",
       "max_tokens": 7,
       "temperature": 0
     }'
   ```

在多实例集群架构上（见下图 Slide 65），最顶层由 **vLLM Router (Rust)** 负责高吞吐路由分发，下挂多个单进程 Python **OpenAI API Server**（内部含 `Renderer`：Tokenizer / Multimodal Input Processor / Chat Template / Tool Parser 与 `AsyncLLM` Engine Client），再通过独立进程 **Engine Core**（Scheduler + KV Cache Manager + Executor）驱动底层多张 GPU 上的 **Worker**（Model + Sampler）。

![讲义 Slide 65：现代 vLLM 多层级系统总览——Rust Router、API Server、Engine Core 与 GPU Workers](assets/slides/lec20-pagedattention/slide-65.jpg)

整个引擎的性能工程围绕**四大核心支柱**展开：① 最小化 CPU 开销；② 高效 GPU 核函数；③ 模型并行与 PD 分离；④ 面向混合架构的动态内存管理。

---

### 支柱一：最小化 CPU 开销（Async Scheduling、GPU-Native Prep 与 Piecewise CUDA Graphs）

#### 1. 为什么 1 ms 的 CPU 开销在推理中是灾难？

在分布式训练中，单次迭代耗时通常在 **100 ms 至 1 s+**，1 ms 的 Python 调度开销占比不足 1%；但在 LLM 在线推理中，单次 Decode 迭代极快，仅需 **5–10 ms**（对应 100–200 tok/s）。若单步引入 $t_{\text{cpu}}$ 的主机侧同步开销，相对有效算力损失为：

$$\text{Perf Loss} = 1 - \frac{t_{\text{gpu}}}{t_{\text{gpu}} + t_{\text{cpu}}} = \frac{t_{\text{cpu}}}{t_{\text{gpu}} + t_{\text{cpu}}}$$

当 $t_{\text{gpu}} = 4\text{–}5\text{ ms}$ 时，**仅仅 1 ms 额外 CPU 开销就会直接砍掉约 17%–20% 的端到端吞吐**——而在 Python 代码中随手写几个循环、字典操作或零碎 PyTorch 算子，极易突破 1 ms。

vLLM 沿着请求全链路逐层削减 CPU 开销：

- **API Server / Router 层**：将高并发路由与热点入口从 Python 重写为 **Rust**。
- **Scheduler & KV Cache Manager 层**：引入 **异步调度**（Async Scheduling）与 **异步反分词**（Async De-tokenization）。
- **Worker 层**：引入 **GPU 原生输入准备**（GPU-Native Input Preparation）与 **分段 CUDA 图**（Piecewise CUDA Graphs）。

#### 2. 异步调度与 GPU 原生输入准备

- **同步调度 vs. 异步调度（Slides 70–71，参考 NanoFlow 思想）**：在同步调度下，CPU 必须等 GPU 完成 Step $N$、拷回采样结果后，才在关键路径上执行 `Schedule step N+1` 与 `Prepare step N+1`，期间 GPU 完全空转。vLLM 异步调度的核心思想是 **「提前一步调度并准备下一批次」**（schedule & prepare the next batch one step ahead）：当 GPU 正在执行 Step $N$ 时，CPU 并行完成 Step $N+1$ 的调度与元数据准备并直接入队，实现**零主机-设备同步（zero synchronization）**，确保 GPU 永不因等待 CPU 而停顿。

```text
同步调度（CPU 在关键路径阻塞 GPU）:
  CPU: [Sched N+1][Prep N+1]              [Sched N+2][Prep N+2]
  GPU:                      [Exec N+1]                         [Exec N+2]
       ◄──── GPU Idle ────►            ◄──── GPU Idle ────►

异步调度（CPU 提前一步重叠隐藏开销，零同步气泡）:
  CPU: [Sched N+1][Prep N+1][Sched N+2][Prep N+2][Sched N+3][Prep N+3]
  GPU: [   Exec N    ][   Exec N+1   ][   Exec N+2   ][   Exec N+3   ]
```

- **GPU-Native Input Preparation（Slide 72–73）**：批处理元数据、PagedAttention 块表索引和采样参数的簿记（bookkeeping）非常繁琐。早期实现依赖大量运行在 CPU 上的细碎 PyTorch 小算子，既慢又难维护；新版模型执行器（MRV2）将这些簿记全部替换为**自定义 Triton GPU 核函数**。这一改造还顺带打通了一个棘手组合——**Async Scheduling + Speculative Decoding（投机解码，见 [L07](../lec07-decoding/)）**：因为投机解码每步接受的草稿 Token 数量在 GPU 执行完**拒绝采样**（Rejection Sampling）后才知晓，把输入准备核函数下沉到 GPU 流中后，下轮 `prep` 核函数在 GPU 上紧接在 `Rejection sample` 之后直接读取采样结果，无需任何 CPU 同步即可在异步调度下满速运转。

#### 3. Full CUDA Graph vs. Piecewise CUDA Graphs（Slides 74–81）

在 PyTorch Eager 模式下，CPU 需要逐个向 GPU 发射 `Linear`、`GELU`、`Linear` 等大量微内核，Python/PyTorch 发射开销最高可占总延迟的 **50%**，在 GPU 时间线上留下密密麻麻的 Idle 缝隙。

- **Full CUDA Graph（全图捕获）**：将整层乃至整模型的全部算子捕获为一张静态 CUDA Graph，运行时 CPU 只需一次 Launch 即可触发整张图，几乎彻底消除 CPU 发射开销。但它的限制极为苛刻：**① 强迫输入/中间张量形状完全静态；② 执行期间严禁插入任何 CPU 操作**。
- **LLM 推理中的三类固有动态性**（Slide 76）直接撞碎了 Full CUDA Graph 的前提：
  1. **动态调度**：同一批次内可能任意混杂不同长度的 Prefill 与 Decode 请求；
  2. **运行时启发式内核**：例如 **Cascade Attention**（Ye et al.）需在运行时依据前缀共享树结构动态规划计算切分，无法在捕获期预先写死；
  3. **CPU Offloading**：推理过程可能需要 CPU 协同发起数据调度。

面对「退回 Eager 牺牲性能」还是「手写特化 GPU 内核牺牲工程简洁性」的两难，vLLM 提出了 **Piecewise CUDA Graphs（分段 CUDA 图）**：

<div class="intuition-box">
<div class="box-label">Piecewise CUDA Graphs 核心切分原则</div>

观察 Transformer 层的计算图结构，可以清晰地划分为两类算子：
- **逐 Token 无状态算子**（QKV 投影、O 投影、MLP0、MLP1 等）：规则、无状态、极易静态化；
- **动态有状态算子**（Attention）：形状随序列长度与前缀共享动态变化、依赖运行时启发式。

vLLM 借助 **`torch.compile` 自动切图**，在每个 Attention 算子前后断开计算图：将两端无状态算子分别捕获为 `CUDA Graph N-1`、`CUDA Graph N` 等静态图段高速执行，仅将中间的 Attention 算子保留在 **PyTorch Eager** 模式运行，从而在几乎零性能损失的前提下保留了对任意形状、现成高性能 Attention 核函数与运行时 CPU 操作的完全灵活性。

</div>

下表汇总 Slide 81 在 **NVIDIA H100 GPU（输入 4K、输出 50、Batch Size = 1）** 上的端到端实测延迟（见下图）：

| 模型配置 | Full CUDA Graph | **Piecewise CUDA Graphs** | PyTorch Eager | Piecewise vs. Eager 提速 | Piecewise vs. Full 差距 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Llama 3.2 1B** | 130 ms | **139 ms** | 193 ms | **+38.8% 更快**（延迟 −28.0%） | +6.9% 延迟 |
| **Llama 3.1 8B** | 459 ms | **468 ms** | 498 ms | **+6.4% 更快**（延迟 −6.0%） | +2.0% 延迟 |
| **Llama 3.1 70B (TP=4)** | 1162 ms | **1199 ms** | 1382 ms | **+15.3% 更快**（延迟 −13.2%） | +3.2% 延迟 |

总体规律：Piecewise CUDA Graphs 相比 Eager 提速 **6%–39%**；在 Batch=1 最坏情况下仅比 Full CUDA Graph 慢 **2%–7%**；当 **Batch Size $\ge 8$** 时，GPU 计算时间盖过 Attention 发射开销，两者差距进一步收敛至 **0%–2%**。

![讲义 Slide 81：H100 上 Full CUDA Graph、Piecewise CUDA Graphs 与 PyTorch Eager 的端到端延迟对比](assets/slides/lec20-pagedattention/slide-81.jpg)

---

### 支柱二：高效 GPU 核函数与 DeepSeek V3.2 算子融合实战

vLLM 对底层 GPU 算子采取分层解耦与激进融合并举的策略（Slides 82–86）：

- **插件化关键核函数抽象**：通过统一的 **`AttentionBackend`** 与 **`FusedMoE`** 抽象层，灵活接入 **FlashInfer**、DeepGeMM 等针对不同硬件与注意力变体极致调优的第三方算子库。
- **访存受限算子融合**：对 RMSNorm、RoPE、残差相加、量化打包等低算术强度算子，采用 `torch.compile` 自动融合代码生成或手写融合 CUDA/Triton 内核，大幅削减 HBM 中间结果读写次数与核函数发射次数。

以结构高度复杂的 **DeepSeek V3.2**（包含多头潜在注意力 **MLA** + 稀疏页面检索 **Indexer** + FP8/FP4 混合低比特量化）为例，其原始前向图包含超过 20 个碎片化算子（Slide 84），vLLM 将其系统性地折叠为 **5 组 Fused Kernels + 专用矩阵/注意力后端**（见下图 Slide 86）：

| 融合阶段 | 合并前的原始分散算子 | 融合后的执行单元 |
| :--- | :--- | :--- |
| **前置归一** | `AR + Add + RMS` | 保持融合 `AR + Add + RMS` |
| **Fused Kernel 1** | `Indexer W` + `QKV A Proj` + `Indexer K`（共享同一输入激活的三个投影） | **`Fused Linear 1`**（单次大 GEMM 复用输入加载） |
| **Fused Kernel 2** | `Q RMS` + `KV C RMS` + `KV RoPE` + `KV Quant FP8` + `MLA Cache` + `LayerNorm` + `RoPE` + `Quantize FP8` + `Indexer Cache` | **`Q RMS + KV RMS + RoPE + Quant + Index K LayerNorm`**（一次片上遍历完成全部逐元素变换与双缓存写入） |
| **Fused Kernel 3** | `Indexer Q Proj` + `Q B Proj` + `W_UK_T` | **`Fused Linear 2`** |
| **Fused Kernel 4** | `Indexer Q RoPE` + `Indexer Q FP8` + `Indexer W scale` + `Q RoPE` + `Cat` + `Q Quantize FP8` | **`Q RoPE + Index Q RoPE + Quant`** |
| **稀疏索引检索** | `Indexer MQA` | **`Indexer MQA (DeepGeMM)`** |
| **Fused Kernel 5** | `Logits Top K` + `Top K Page Indices` | **`Top K Selection + Gather Page Indices`** |
| **稀疏主注意力与输出** | `MLA` → `W_UV` → `Quantize FP4` → `O Proj` | **`Sparse MLA (FlashInfer)`** → `W_UV` → `FP4 Quantize` → `O Proj` |

![讲义 Slide 86：DeepSeek V3.2 注意力与稀疏索引路径的 5 组核心 Fused Kernel 折叠对照](assets/slides/lec20-pagedattention/slide-86.jpg)

---

### 支柱三：推理模型并行、上下文并行与 Prefill-Decode 混合部署

#### 1. 为什么单卡无法承载前沿大模型？

模型参数规模已远超单张最新 GPU 的 HBM 物理极限：例如 **Kimi K2.5** 拥有 **1T+ 参数**，即便量化后权重仍占 **600+ GB**，而单张 NVIDIA B200 的 HBM 容量为 **285 GB**，且显存还必须同时容纳前向激活与大规模 KV Cache。此外，多卡并行不仅是为了「装得下」，更是为了乘性扩展总 FLOPS 与总 HBM 带宽，同时降低单请求延迟并抬高集群吞吐。

#### 2. 五大推理并行范式全景对比

多卡推理的核心优化目标是**最小化通信开销**（注意节点内 **NVLink 1.8 TB/s** 与跨节点 **InfiniBand 50 GB/s** 之间存在 **36×** 的巨大带宽鸿沟）并**消除负载不均衡**。下表完整梳理讲义 Slides 89–90 的五类并行策略：

| 并行策略 | 切分对象与路由机制 | 对推理服务的优势（+） | 对推理服务的局限（−） | 关联讲义 |
| :--- | :--- | :--- | :--- | :---: |
| **DP（数据并行）** | 整套引擎完整复制；前置负载均衡器按当前负载、KV 占用与前缀缓存命中率路由请求 | 实例间**零通信**，横向线性扩吞吐 | 不节省单卡参数显存；不降低单请求延迟 | [L12](../lec12-data-parallel/) / [L15](../lec15-zero/) |
| **TP（张量并行）** | 线性层权重按行列切分，KV Cache 按注意力头切分 | 在高速互联下**显著降低单请求延迟** | 通信沉重（每层两次 AllReduce），强依赖节点内 NVLink；并行度受限于 KV 头数 $n_{\text{kv}}$ | [L13](../lec13-model-parallel/) |
| **EP（专家并行）** | 将 MoE 层不同专家分散至不同 GPU（Attention 层需另配并行方案，如 DP） | 核函数友好；通信量低于全层 TP | 仅适用于 MoE 层；易受热门专家路由倾斜导致负载不均 | [L14](../lec14-moe/) |
| **CP（上下文并行）** | 将 DP 延伸至单条超长序列的子序列维（如 Ring Attention），各卡分片间交换 $Q$ 或 $KV$ | 专为**超长上下文**设计；在多卡间均衡分摊庞大的 KV Cache | 不节省参数显存；在单请求采样阶段仅单卡活跃，需精心做多请求负载均衡 | 本讲（Slide 90） |
| **PP（流水线并行）** | 按 Transformer 层切分至多卡，流水线式接力执行 | 跨卡**通信量最低**（仅传层间激活） | 串行微批依赖导致**单请求延迟偏高**；阶段间易负载失衡 | [L13](../lec13-model-parallel/) |

#### 3. Prefill Disaggregation（PD 分离）与混合并行拓扑

由于 Prefill（计算受限）与 Decode（访存受限）对算力、带宽和最优并行度的要求截然不同，现代集群普遍引入 **Prefill-Decode 分离架构（PD Disaggregation，Slide 91）**：由路由层（**vLLM Router**、**NVIDIA Dynamo**、**llm-d**、**Ray Serve LLM**）将新请求先发往专门的 **Prefill Workers** 完成首轮计算，再通过 **NIXL** 高速网络库将生成的 KV Cache 零拷贝传输至 **Decode Workers** 持续自回归解码。PD 分离使 **TTFT** 与 **TPOT** 得以解耦独立管控，避免长 Prefill 插入干扰正在进行的 Decode 产生延迟毛刺（深度建模见 [L24](../lec24-disaggregated-pd/) 与 [L29](../lec29-distserve-hao-zhang/)）。

在生产集群中，五种基础并行与 PD 分离通常按模型架构组合为**混合并行（Mixed Parallelism，Slide 92）**：

- **超大规模稠密模型（如 Llama 3 405B）→ TP + PP**：节点内 8 张 GPU 借 NVLink 跑 `TP = 8`，跨主机借低通信量的 `PP` 接力（例如 Host 0 跑 `PP 0, TP 0..7`，Host 1 跑 `PP 1, TP 0..7`）。
- **超大规模 MoE 模型（如 DeepSeek V3）→ DP Attention + EP**：每张 GPU 维护独立的 `Attn Replica`（避免 TP 通信并避免复制多份 KV Cache），进入 MoE 层时跨全部主机与设备通过 All-to-All 路由执行 `EP`（如 16 张卡分布 `Expert 0..15`）。

![讲义 Slide 92：混合并行典型拓扑——左为稠密模型 TP+PP（Llama 3 405B），右为稀疏 MoE 的 DP Attention + EP（DeepSeek V3）](assets/slides/lec20-pagedattention/slide-92.jpg)

#### 4. 实战案例：Kimi K2.5（NVFP4）在 GB200 上的延迟-吞吐帕累托前沿（Slide 93）

以 **8K 输入 + 1K 输出** 负载在 NVIDIA **GB200** 集群上部署万亿级 MoE 模型 **Kimi K2.5（NVFP4 量化）** 为例，横轴为单用户交互速率 `Interactivity = 1 / P50 TPOT (tok/s/user)`，纵轴为单卡吞吐 `TPGS (tok/s/GPU)`，不同部署拓扑勾勒出清晰的帕累托前沿（见下图 Slide 93）：

| 优化目标工作点 | 部署并行与 PD 配置 | 集群卡数 | 典型指标落点 | 架构原理 |
| :--- | :--- | :---: | :--- | :--- |
| **极致低延迟（Low Latency）** | **`Non-PD, TEP 4`**（不分离 PD，4 卡张量+专家并行） | **4 GPUs** | 交互速率 **~108 tok/s/user**，单卡吞吐 ~1k tok/s/GPU | 消除跨节点 KV 传输与大集群 All-to-All 同步延迟，以小批大小优先压低 TPOT |
| **极致高吞吐（High Throughput）** | **PD 分离：`P: 10×DEP 4 GPUs` + `D: 1×DEP 24 GPUs`** | **64 GPUs**（40P + 24D） | 单卡吞吐 **~14k tok/s/GPU**，交互速率 ~17 tok/s/user | Prefill 拆成 10 个独立 4 卡小集群并行消化 8K 长输入；Decode 聚合成 24 卡超大 DEP 域以承载极大并发批大小、充分摊薄 384 专家权重读取开销 |

![讲义 Slide 93：Kimi K2.5 (NVFP4) 在 GB200 上（8K 输入 / 1K 输出）的 TPGS vs. 1/P50 TPOT 帕累托权衡](assets/slides/lec20-pagedattention/slide-93.jpg)

---

### 支柱四：面向混合架构的动态内存分配器（Hybrid Memory Allocator）

为高效支持超长上下文，2025–2026 年的新一代开源大模型广泛转向**混合层架构**（Hybrid Architecture = Full Attention + X，见下图 Slide 95）：

- **GPT-OSS**：交替堆叠 **Full Attention**（全注意力）与 **Sliding Window Attention**（滑动窗口注意力）；
- **Qwen 3.5**：大量堆叠线性复杂度状态空间/递归层 **Gated DeltaNet**，仅间隔插入少量 **Full Attention** 层。

混合架构给 KV Cache 显存管理带来了全新的挑战：**不同类型层的状态分配语义与增长模式截然不同**——Full Attention 层的缓存随序列长度线性增长（需要按 Token 增量申请，如 `"Allocate 1024 tokens"`），而 Gated DeltaNet 层的循环隐藏状态体积恒定、不随序列变长（需要按请求一次性申请，如 `"Allocate a sequence"`）。

- **静态划分（Static Partitioning）的弊端**：若预先把 GPU 显存死板地切分为「给 Full Attention 的固定区」和「给 Gated DeltaNet / SWA 的固定区」，面对短 Prompt 高并发（定长状态层先爆）或超长上下文低并发（全注意力层先爆）等负载波动时，必然出现一侧 OOM 而另一侧大量闲置的严重显存碎片。
- **vLLM 混合内存分配器（Slide 96）**：
  1. **共享显存池 + 动态分区（Dynamic Partitioning）**：Full Attention Allocator 与 Gated DeltaNet Allocator 共同面向底层同一个 **Shared Memory Pool for KV Cache** 动态按需申领与归还物理页，随实时请求分布弹性伸缩两类状态所占比例。
  2. **自适应块大小对齐（Block Size Adjustment）**：vLLM 自动调节不同层组的分配粒度（Block Sizes），使各层组单页字节数精确对齐并最小化跨层取整浪费，最终在**所有开源混合架构模型上将总显存浪费压低至 0%–12%**。

![讲义 Slide 95：GPT-OSS（SWA + Full Attn）与 Qwen 3.5（Gated DeltaNet + Full Attn）混合架构示意](assets/slides/lec20-pagedattention/slide-95.jpg)

---

## 六、全讲总结与工程自测

<div class="takeaway">

**核心知识闭环（Slide 97）**：
1. **Continuous Batching + Selective Batching（ORCA）**：将调度粒度细化至单次迭代，非注意力算子按 Token 展平批处理，彻底消除静态批处理的尾部等待气泡。
2. **PagedAttention（vLLM）**：以固定大小的非连续物理块 + 单级块表虚拟化 KV Cache，将浪费压缩到每条序列末块（$< B$ tokens），使并发批大小与吞吐提升 **2–4×**；结合 `ref_count` + **Copy-on-Write** 实现并行采样与 Beam Search 零拷贝共享（最高省 **66.3%** 显存）；显存满时通过**整请求抢占 + 重计算/换出**安全恢复。
3. **现代 vLLM 引擎四支柱**：通过 Rust Router、异步调度、GPU 原生准备与 Piecewise CUDA Graphs 隐藏 CPU 瓶颈；借 FlashInfer/DeepGeMM 与激进算子融合压榨 GPU 带宽；以 DP/TP/EP/CP/PP + PD 分离驾驭万亿参数 MoE 集群；用动态混合内存分配器统一管理 Full Attention + SWA / Gated DeltaNet。
4. **下一讲预告**：本讲中的共享主要发生在单请求的多个采样/束之间；跨不同用户请求的公共前缀（系统提示词、多轮历史、Agent 工具模板）如何自动复用？参见 [Lecture 21 · SGLang 与 RadixAttention](../lec21-sglang-serving/)。

</div>

### 工程自测题

<details class="problem-details">
<summary>自测题 1：为什么在 vLLM 的 `append_slot()` 中，当 $K$ 条并行采样序列共享同一个未满的末块时，只需要触发 $K-1$ 次 Copy-on-Write 物理拷贝，而不是 $K$ 次？</summary>
<div class="details-body">

对照 `vllm/core/block_manager.py` 的 `append_slot()` 源码逐条追踪：

1. 初始时该末块 `last_block` 的 `ref_count = K`。
2. 第 $1$ 条序列追加新 Token 时，观测到 `ref_count = K > 1` → 分配新块、替换块表末项、`free(last_block)` 使原块 `ref_count` 降至 $K-1$，返回 `(src, dst)` 执行第 1 次拷贝。
3. 同理，第 $2, \dots, K-1$ 条序列依次触发 CoW 拷贝，原块 `ref_count` 逐步递减至 $1$。
4. 轮到最后第 $K$ 条序列调用 `append_slot()` 时，它进入 `if last_block.ref_count == 1: return None` 分支——此时原物理块已变为它的独占块，直接原地追加写入即可，省去 1 次物理拷贝与 1 个物理块分配。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：既然 Full CUDA Graph 的延迟比 Piecewise CUDA Graphs 低 2%–7%，为什么现代生产级 vLLM 仍以 Piecewise CUDA Graphs 作为核心机制？</summary>
<div class="details-body">

根源在于**动态推理负载与静态图捕获之间的结构性冲突**，且高并发下性能差距近乎消失：

1. **三类无法静态化的运行时行为**：Continuous Batching + Chunked Prefill 导致单批次内 Prefill 与 Decode 任意混排；诸如 Cascade Attention 的高级内核依赖运行时前缀共享树做动态启发式调度；CPU Offloading 需要在前向过程中穿插 CPU 控制流。Full CUDA Graph 强制要求形状静态且禁止 CPU 操作，迫使工程团队要么放弃 CUDA Graph 退回慢 6%–39% 的 Eager 模式，要么为每种变体手写极复杂的特化 GPU 内核。
2. **高并发区间差距收敛至 0%–2%**：Slide 81 显示的 2%–7% 差距仅出现在 `Batch Size = 1` 的最坏工况；生产在线服务的典型批大小远大于 8，此时 GPU 核函数执行时间远长于单层 Attention 的 Eager 发射开销，Piecewise CUDA Graphs 仅慢 **0%–2%**，却换来了完整的框架灵活性与可维护性。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：在 Kimi K2.5（NVFP4，GB200）案例中，为什么追求「极致吞吐」时要把 64 张卡拆成 `P: 10×DEP 4` + `D: 1×DEP 24`，而追求「极致低延迟」时却选择 `Non-PD, TEP 4`？</summary>
<div class="details-body">

这直接由 **Prefill/Decode 的算术强度差异** 与 **MoE 稀疏度（48×）的专家批大小需求**共同决定：

1. **高吞吐点（64 GPUs，PD 分离）**：
   - **Prefill 实例（`10×DEP 4` = 40 卡）**：单条 8K 输入自带 8192 个 Token，本身就足以打满小规模集群的算力；拆分为 10 个独立的 4 卡小集群并行处理请求，可以最小化跨卡通信半径，同时获得极高 Prefill 吞吐。
   - **Decode 实例（`1×DEP 24` = 24 卡）**：Kimi 架构拥有数百个细粒度专家（稀疏度高达数十倍），每步 Decode 单条请求仅贡献 1 个 Token；聚合 24 张卡构成大 DEP 域，既能横向汇聚海量 KV Cache 容纳极大并发批大小，又能把每个专家分配到足够多的 Token 推高矩阵乘算术强度，将单卡吞吐推至 **~14k tok/s/GPU**。
2. **极低延迟点（4 GPUs，`Non-PD, TEP 4`）**：若首要目标是把单用户交互速度推高到 **>100 tok/s/user**（最小化 P50 TPOT），则必须使用小并发批大小并消除跨集群 PD KV 传输与大范围跨节点 All-to-All 通信；将模型浓缩在单个高速 NVLink 4 卡域内用 TEP 4 协同读取权重，能够将单步解码延迟压至物理下限。

</div>
</details>

<details class="problem-details">
<summary>自测题 4：为什么对于 Qwen 3.5（Gated DeltaNet + Full Attention）这类混合架构，简单静态切分两类显存池必然导致碎片？vLLM 如何化解？</summary>
<div class="details-body">

Full Attention 的显存需求与「并发请求数 $B \times$ 平均序列长度 $\bar{L}$」成正比，而 Gated DeltaNet 层的循环状态仅与「并发请求数 $B$」成正比、与 $\bar{L}$ 无关。两类层的显存占用比随实时工作负载的 $\bar{L}$ 剧烈漂移：

$$\frac{M_{\text{FullAttn}}}{M_{\text{DeltaNet}}} \propto \frac{B \cdot \bar{L}}{B} = \bar{L}$$

因此任何固定的静态比例切分都只对某一个特定序列长度 $\bar{L}_0$ 刚好填满；当线上请求变短时 DeltaNet 池先满而 Full Attention 池空置，请求变长时则反之。vLLM 的 **Hybrid Memory Allocator** 将所有层统一接入同一个共享物理内存池做**动态分区**，并通过自适应调整各层分配器的 Block Size 对齐物理页粒度，使两类状态随实时 $\bar{L}$ 自动此消彼长，将所有开源混合架构模型的显存浪费控制在 **0%–12%**。

</div>
</details>
