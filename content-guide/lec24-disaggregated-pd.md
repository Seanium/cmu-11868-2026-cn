<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 大规模推理指标与挑战</div>
    <p>区分训练与推理的系统形态，建立 Roofline 视角下的 Prefill / Decode 算子差异，并完成从原始 Throughput 到 SLO 约束下 Goodput 的指标跃迁。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · 共置瓶颈与 PD 分离解耦</div>
    <p>量化拆解 Continuous Batching 的阶段干扰、过度配置与并行策略耦合三大缺陷，推演 2P1D 简单分离即可实现约 2× 单卡 Goodput 的核心机理。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · DistServe 算法与源码增量</div>
    <p>掌握高/低跨节点带宽集群的 XPYD 放置求解、同层 NVLink 共节点传输优化、175B 模型 KV 传输定量算账，以及相对 vLLM 的双引擎架构增量。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 生产级分离系统与源码精读</div>
    <p>横向剖析 LMCache、DeepSeek-V3 异构并行、NVIDIA Dynamo（含 v0.4.1 委托与 Planner 源码）及 Mooncake 以 KV Cache 为中心的 RDMA 池化架构。</p>
  </div>
</div>

本讲改编自 **Vikram Sharma Mailthody**（NVIDIA）、**Hao Zhang**（UCSD）与 **Mingxing Zhang**（KVCache.AI）的特邀课程，系统阐述 **Prefill-Decode 分离推理架构**（Disaggregated Prefill and Decode）的理论根基、集群放置算法与工业界落地。前置在线调度与分页显存管理见 [Lecture 20 · PagedAttention 与 vLLM](../lec20-pagedattention/) 与 [Lecture 21 · SGLang 与 RadixAttention](../lec21-sglang-serving/)；延伸阅读分布式 KV 缓存与异构推理系统见 [Lecture 26 · LMCache](../lec26-lmcache/)、[Lecture 28 · Mooncake 与 KTransformers](../lec28-mooncake-ktransformers/) 及 [Lecture 29 · DistServe（特邀）](../lec29-distserve-hao-zhang/)。

---

## 一、大规模 LLM 推理服务：指标体系与扩展挑战

### 1. AI 推理与 AI 训练的系统分野

训练与推理虽然运行在同源 GPU 集群之上，但系统工作负载与架构约束截然不同（Slide 3）：

| 对比维度 | LLM 训练（Training） | LLM 推理（Inference） |
| :--- | :--- | :--- |
| **作业拓扑形态** | 中央协调器 / 主节点驱动的**单一巨型作业** | 大量**小型独立服务实例**，随实时流量**快速扩缩容**（含独立 P/D 实例） |
| **核心系统关注点** | 并行策略、故障容错与弹性恢复、弱/强扩展性、拓扑感知、数据预处理、优化器显存 | 在线动态批处理（Inflight Batching）、**KV Cache 优化**、量化、异构并行策略、用户自定义调度 |
| **核心性能目标** | 最大化硬件算力利用率（MFU）与端到端训练吞吐 | 在严格延迟 SLO 约束下最大化**单卡有效吞吐**（Goodput per GPU） |

在典型在线推理工作流中（Slide 4），模型输入由 **System Prompt** 与 **User Prompt** 拼接构成：

- **System Prompt** 规定模型的角色与输出约束规则，在单一用户的多轮会话乃至不同用户请求间高度共享；
- 完整输入提示词（`Input Prompt = System Prompt + User Prompt`）长度已普遍攀升至 **32K tokens** 量级，且工程趋势是写入更详尽的 Prompt Rules 以换取更高生成质量；
- 因此，**输入提示词处理（Prefill）占端到端推理总耗时的显著乃至主导比例**。

### 2. Prefill 与 Decode 的计算形态及 Roofline 推导

自回归语言模型的单次请求天然划分为两个数学与硬件行为截然相反的阶段（Slide 5）：

1. **Prefill 阶段（预填充）**：对长度为 $n$ 的输入序列 $x = (x_1, \dots, x_n)$ 一次性并行完成条件概率分解，并产出首个输出 Token（First Output Token）及全部历史 KV Cache：
   $$P(x) = P(x_1)\cdot P(x_2 \mid x_1)\cdots P(x_n \mid x_1, \dots, x_{n-1})$$
   其核心计算为**矩阵-矩阵乘法**（GEMM），属于**计算受限**（Compute-bound）型负载——**单条长请求的 Prefill 即可打满 GPU 的 Tensor Core 算力**。

2. **Decode 阶段（自回归解码）**：在第 $t$ 步仅输入上一个生成的 Token，逐个采样新 Token，存在不可并行化的严格数据依赖：
   $$P(x_{n+t+1} \mid x_1, \dots, x_{n+t})$$
   其线性投影核心为**矩阵-向量乘法**（GEMV），注意力算子每步仅计算单个 Query 对全部历史 KV 的点积，属于**显存带宽受限**（Memory-bound）型负载——**必须汇聚大量并发请求做批处理**，才能摊薄权重读取开销、逼近算力屋顶。

<div class="formula-card">
<div class="box-label">核心推导 · Prefill 与 Decode 的算术强度（Arithmetic Intensity）边界</div>

设稠密 Transformer 参数量为 $\Phi$，采用 FP16/BF16（每参数 $b_w = 2\text{ B}$）存储，批次内并发请求数为 $B$，平均输入长度为 $L_{\text{in}}$，当前历史序列长度为 $L$，单 Token 全层 KV Cache 字节数为 $m_{\text{kv}}$。忽略低阶偏置与归一化项：

- **Prefill 阶段**（一次性处理 $B \cdot L_{\text{in}}$ 个 Token，每个参数参与一次乘加 $2\text{ FLOPs}$）：
  $$\mathrm{FLOPs}_{\text{prefill}} \approx 2\Phi \cdot B L_{\text{in}} + 4 L_{\text{layer}} B L_{\text{in}}^2 d, \qquad \mathrm{Bytes}_{\text{prefill}} \approx 2\Phi + B L_{\text{in}} m_{\text{kv}}$$
  在常见序列长度下，线性层权重复用次数高达 $B L_{\text{in}}$，算术强度满足：
  $$\mathrm{AI}_{\text{prefill}} \approx \frac{2\Phi \cdot B L_{\text{in}}}{2\Phi} = B L_{\text{in}} \quad (\text{FLOP/Byte})$$
  即使 $B = 1$、$L_{\text{in}} = 1024$，也有 $\mathrm{AI}_{\text{prefill}} \approx 1024$，远高于 NVIDIA A100（$\approx 156\text{ FLOP/Byte}$）与 H100（$\approx 295\text{ FLOP/Byte}$）的 FP16 Roofline 拐点，彻底处于 **Compute-bound** 区间。

- **Decode 单步**（每条请求仅产出 $1$ 个 Token，但每步既要读完全部权重 $2\Phi$，又要扫描 $B$ 条序列的全部历史 KV Cache $B L m_{\text{kv}}$）：
  $$\mathrm{FLOPs}_{\text{decode}} \approx 2\Phi B + 4 L_{\text{layer}} B L d, \qquad \mathrm{Bytes}_{\text{decode}} \approx 2\Phi + B L m_{\text{kv}}$$
  当 $B$ 较小时，权重读取占主导，$\mathrm{AI}_{\text{decode}} \approx B \ll \mathrm{AI}^*$；即便增大 $B$ 使线性层脱离带宽瓶颈，Attention 算子本身的算术强度恒定受限于 FP16 访存比 $\frac{4 B L d}{2 \cdot 2 B L d} \approx 1\text{ FLOP/Byte}$（采用 GQA 且组大小为 $G$ 时提升至 $\approx G\text{ FLOP/Byte}$），依然强受限于 HBM 带宽。

</div>

### 3. 多样化 SLO 与从 Throughput 到 Goodput 的范式转移

业界共识是 **Good Model + Good System == Success**：优秀推理系统的核心任务是**突破推理的延迟-吞吐帕累托前沿**（Slide 6）。

在线服务延迟由两个正交指标刻画（Slide 7）：

- **TTFT**（Time to First Token）：请求提交到首字返回的等待延迟，直接受 **Prefill 速度与排队延迟**支配；
- **TPOT**（Time Per Output Token）：相邻两个输出 Token 的平均生成间隔，直接受 **Decode 单步延迟**支配。

不同应用场景对双 SLO 的松紧要求差异巨大（Slide 7，Credits: Junda Chen）：

| 应用场景 | TTFT 目标（首字延迟） | TPOT 目标（逐字间隔） | 系统约束特征 |
| :--- | :--- | :--- | :--- |
| **Chat（对话交互）** | 低（`< 1 s`） | 匹配人类阅读速率（`~100 ms`） | 双目标均相对温和，侧重吞吐与成本平衡 |
| **Search（搜索增强）** | 极低（`~200 ms`） | 匹配人类阅读速率（`~100 ms`） | **TTFT 极紧、TPOT 较松**的典型不对称负载 |
| **Program（代码补全）** | 极低（`~200 ms`） | 极低（`~50 ms`） | **双紧约束**，对任何阶段毛刺高度敏感 |

![讲义 Slide 7：Chat、Search 与 Program 三类在线场景的 TTFT / TPOT 差异化 SLO 需求](assets/slides/lec24-disaggregated-pd/slide-07.jpg)

传统推理框架（如早期 vLLM、HuggingFace TGI、DeepSpeed MII、TensorRT-LLM）普遍以原始吞吐（Throughput）作为优化与评测基准（例如 Slide 8 展示 vLLM 在 ShareGPT 上相比 HF 吞吐高 **24×**、相比 TGI 高 **3.5×**：LLaMA-13B A100-40GB 上 HF `6.4 req/min` vs. TGI `61.8 req/min`；LLaMA-7B A10G 上 HF `8.3 req/min` vs. TGI `50.4 req/min`）。然而从商业服务成本与用户体验出发，**高 Throughput 并不等价于高 Goodput**（Slides 9–12）：

- **Throughput** $= \#\text{Requests / sec}$，近似反映**单次完成请求的算力美元成本**（dollar per request）；
- **Goodput** $= \#\text{Requests / sec satisfying the SLO constraint}$，反映**单次达标有效请求的真实服务成本**（dollar per good request）。

<div class="intuition-box">
<div class="box-label">定量反例 · 为什么 10 rps 吞吐的系统 Goodput 只有 3 rps？（Slides 10–12）</div>

假设某高吞吐系统在 1 秒内完成了 10 条请求（`Throughput = 10 rps`），但在 `TTFT ≤ 200 ms` 且 `TPOT ≤ 50 ms` 的双红线约束下，逐条核验每条请求的实测延迟：多达 7 条请求因为批处理过大或新请求 Prefill 阻塞导致首字超时或解码卡顿，最终仅有 **3 条请求**同时满足两项 SLO——系统有效吞吐 **`Goodput = 3 rps`**，有效算力转化率仅 **30%**，用户端呈现糟糕的交互体验（Poor UX）。

</div>

![讲义 Slide 11：Throughput = 10 rps 与 SLO 过滤后 Goodput = 3 rps 的直观对比](assets/slides/lec24-disaggregated-pd/slide-11.jpg)

将 Goodput 严格形式化并按集群总 GPU 数量 $N$ 归一化，即得到大规模推理系统的核心优化目标函数：

$$\mathrm{Goodput}_{\text{per-GPU}} = \frac{1}{N} \max\left\{\lambda \;\middle|\; \mathrm{P}_{90}(\mathrm{TTFT}; \lambda) \le \tau_{\mathrm{TTFT}} \;\land\; \mathrm{P}_{90}(\mathrm{TPOT}; \lambda) \le \tau_{\mathrm{TPOT}}\right\}$$

其中 $\lambda$ 为请求到达率（reqs/s），$\mathrm{P}_{90}(\cdot)$ 表示 90 分位尾延迟（工程中也常取 $\mathrm{P}_{95}$ 或 $\mathrm{P}_{99}$），$\tau_{\mathrm{TTFT}}$ 与 $\tau_{\mathrm{TPOT}}$ 分别为应用给定的首字与逐字延迟红线。

### 4. 大规模 AI Factory 的部署约束与算力爆发

在生产级 AI Factory 规模下，推理服务面临六项叠加挑战（Slide 13）：

1. **动态并行策略需求**：必须随负载与模型变化调整并行方案以达标 SLA；
2. **高度异构的 ISL / OSL 分布**：线上同时混合短问答、多轮对话（Multi-turn）与长上下文 Agent 工作流；
3. **异构硬件池**：集群往往混布多代际、跨平台加速器；
4. **高可用与容错**：节点故障不可中断整体服务；
5. **多模型混部**：同一基础设施需同时托管多个不同尺寸与架构的模型；
6. **AI Factory 总拥有成本（TCO）主导一切**：必须联合优化 **Goodput**、**每瓦特吞吐（TPS/MW，功耗优化）** 与 **KV Cache 命中率**。

下表完整还原 **SemiAnalysis OCP'25** 对全球（不含中国）头部在线推理需求与算力基建的估算（Slide 13，2025 年算力基准按 DeepSeek R1 FP8 on H200 / SGLang、8K 输入 / 1K 输出、43 tok/s 交互速率测算）：

| 预测指标 | 单位 | 2025 | 2028 | 2030 | 互联网总盘参考 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 全球人口（不含中国） | M | 6,770 | 6,852 | 6,906 | 6,770 |
| WAU 渗透率 | % | 12.9% | 35.5% | 44.3% | 66.0% |
| 年末周活跃用户（WAU） | M | 875 | 2,435 | 3,061 | 4,468 |
| 月活跃用户（MAU） | M | 1,094 | 3,044 | 3,826 | 5,585 |
| ChatGPT 日均 Token 量 | Trillion Tok/Day | 71 | 303 | 477 | — |
| API 日均 Token 量 | Trillion Tok/Day | 12 | 237 | 482 | — |
| **所需 GPU 总数** | **GPUs** | **1,298,905** | **3,918,757** | **3,666,803** | — |
| **AI 数据中心电力容量** | **MW** | **1,370** | **8,794** | **12,009** | — |

与此同时，现代 LLM 部署在五个维度同时逼近物理极限（Slide 14）：**输入长度**冲向 1M+（RAG、视频理解、代码库）、**输出长度**因推理模型与 Agent 工作流激增、**模型参数**迈向 $O(100\text{B})\text{–}O(1\text{T})$、**用户规模与 UX 要求**直接挂钩商业变现，而**硬件供给、供电、机柜空间与散热**则构成刚性天花板。

---

## 二、共置架构的结构性瓶颈与 PD 分离解耦

传统推理系统（如基础 vLLM 与 ORCA）将 Prefill 与 Decode **共置**（Colocate）在同一组 GPU 实例上，依赖 Continuous Batching 在迭代级混排两种任务。这一设计虽然显著拉高了原始吞吐，却在 Goodput 维度埋下两大致命病根。

### 1. 病根一：Continuous Batching 引发严重的 P-D 双向干扰

当请求 $R_1$ 正在 GPU 上执行平滑的 Decode 步，而新请求 $R_2$ 突然到达并被立即合批执行 Prefill 时，单卡内部产生强烈的**资源争抢与同步阻塞**（Slides 17–18）：

- **Decode 侧遭受严重尾延迟毛刺**（Time wasted for decode）：原本几十毫秒即可产出一个 Token 的 $R_1$，被迫与 $R_2$ 的长 Prefill 绑定在同一前向步，该步 TPOT 瞬间飙升至整个 Prefill 耗时；
- **Prefill 侧同样受拖累**（Time wasted for prefill）：合批中的 Decode 序列抢占显存带宽与调度资源，拉长了 $R_2$ 的 TTFT；
- **多请求连发雪崩**（Slide 18）：当 $R_2, R_3, R_4$ 依次到达时，每一次新请求的 Prefill 都会周期性“打断”所有在途解码请求，在时间轴上撕裂出大块连续的浪费区间，使批次内全部请求的 TPOT 同步恶化。

![讲义 Slide 18：Continuous Batching 共置下多请求到达引发的连续 P-D 干扰停顿](assets/slides/lec24-disaggregated-pd/slide-18.jpg)

为在共置架构下强行把 TTFT 与 TPOT 压回红线（例如 `200 ms` / `50 ms`）以内，运维侧唯一手段是**暴力过度配置硬件资源**（Overprovisioning，Slide 19）：把原本 1 张 GPU 承担的流量摊薄到 **4× GPU** 以降低每卡并发与干扰概率，导致虽然换来了 Good UX，单请求硬件成本却飙升数倍。

### 2. 病根二：并行策略强制耦合（Coupled Parallelism）

即便完全忽略单卡干扰，共置架构也迫使 Prefill 与 Decode **共享同一套模型并行切分方案**（TP / PP / DP），而两阶段在不同 SLO 组合下的最优并行偏好截然相反（Slide 20）。

以「**TTFT 极紧（`≤ 200 ms`）、TPOT 较松（`≤ 300 ms`）**」的搜索/检索增强场景为例，两阶段对三种并行策略的偏好矩阵如下（完整对应 Slide 20）：

| 推理阶段 | PP（流水线并行） | TP（张量并行） | DP（数据并行） | 核心物理动因 |
| :--- | :---: | :---: | :---: | :--- |
| **Prefill** | 😐 不偏好 | ❤️ **强偏好** | ❤️ **强偏好** | 单请求已打满单卡算力；加 **TP** 直接多卡合力劈开大 GEMM、显著压低单请求 TTFT；加 **DP** 无通信线性扩吞吐；加 **PP** 不缩短单请求首字延迟且引入阶段切分与气泡 |
| **Decode** | ❤️ **强偏好** | 😐 不偏好 | 😐 不偏好 | 访存受限且 TPOT 预算充裕；加 **PP** 跨卡通信极轻、可极大扩展总显存池以容纳超高并发批大小，单卡 Goodput 最高；加 **TP** 在每层引入两次 AllReduce 延迟且通信开销占比高 |

{% details 展开数学推导：为什么 Prefill 偏好 TP 而 Decode（松 TPOT）偏好 PP？ %}

设模型共有 $L_{\text{layer}}$ 层，单层权重体积为 $W$，隐藏维为 $d$，单步批大小为 $B$，互联带宽为 $BW_{\text{net}}$，单次集合通信启动延迟为 $\alpha$，集群分配 $K$ 张 GPU：

1. **Prefill 阶段（单请求输入长度 $L_{\text{in}}$，目标是压缩 TTFT）**：
   - **使用 $K$-way TP**：每层矩阵乘计算时间缩放为 $T_{\text{comp}} / K$；每层 2 次 AllReduce 通信量各为 $2\frac{K-1}{K} L_{\text{in}} d \cdot 2\text{ B}$。在 NVLink 下，计算远大于通信，总 TTFT 近似按 $1/K$ 加速：
     $$\mathrm{TTFT}_{\text{TP}} \approx \frac{L_{\text{layer}} T_{\text{comp}}}{K} + 2 L_{\text{layer}} \left(\alpha + \frac{2(K-1)}{K} \frac{2 L_{\text{in}} d}{BW_{\text{nvlink}}}\right)$$
   - **使用 $K$-way PP**：单条请求必须串行流经 $K$ 个流水线阶段，总计算量与单卡执行相同，还要叠加 $K-1$ 次跨卡激活传输，**单请求 TTFT 几乎不下降反而略增**：
     $$\mathrm{TTFT}_{\text{PP}} \approx L_{\text{layer}} T_{\text{comp}} + (K-1)\left(\alpha + \frac{2 L_{\text{in}} d}{BW_{\text{net}}}\right)$$
   - 因此，当 TTFT 预算极紧时，Prefill 必须依赖 **TP** 降首字延迟，再用 **DP** 水平扩并发。

2. **Decode 阶段（单步每请求 $1$ Token，目标是在满足 $\mathrm{TPOT} \le \tau_{\mathrm{TPOT}}$ 下最大化吞吐）**：
   - **使用 $K$-way PP**：单条请求的逐字延迟由 $K$ 个阶段串联完成，故单步延迟略高；但因为每卡仅需存 $1/K$ 的模型权重，且每阶段仅需与下一阶段点对点传输 $2 B d$ 字节激活（**无 AllReduce 同步屏障**），系统可通过 $K$ 个微批次在流水线内并行流转，使全局有效并发批大小放大至 $K \cdot B_{\text{micro}}$，单位时间内的 Token 总吞吐近乎线性扩展。只要 $\mathrm{TPOT}_{\text{PP}} \le \tau_{\mathrm{TPOT}}$，**PP 往往比 TP 拥有更高的单卡通信效率与 Goodput**。
   - **使用 $K$-way TP**：虽然能把单步权重读取延迟降至 $1/K$（压低极限 TPOT），但每层 2 次 AllReduce 的同步延迟 $2 L_{\text{layer}} \alpha$ 在小 $B$ 下成为固定开销下限，且 $K$ 越大通信效率递减越明显——仅在 TPOT 极紧（如 `< 20–50 ms`）时才必须动用高 TP。

{% enddetails %}

### 3. 核心解法：PD 分离架构与 2P1D 的 2× 单卡 Goodput 实证

**Prefill-Decode 分离**（Disaggregation，Slides 23–24）将单一推理池物理拆分为独立的 **Prefill Worker 集群**与 **Decode Worker 集群**：

```text
Requests ──▶ Scheduler ──▶ Prefill Workers (优化 TTFT，独立并行度)
                                  │
                           KV Cache Transfer
                                  ▼
                           Decode Workers  (优化 TPOT，独立并行度) ──▶ Streaming Tokens
```

这一解耦立刻释放三项结构性红利：
1. **彻底消除 P-D 干扰**：长 Prefill 与连续 Decode 在不同 GPU 上物理隔离，零互相阻塞；
2. **双 SLO 目标独立解耦**：Prefill 实例专注压低 TTFT，Decode 实例专注稳住 TPOT；
3. **并行与硬件资源独立定制**：两阶段各自选用最优 $(tp, pp, dp)$、实例配比 $X:Y$ 甚至不同型号 GPU。

下面以讲义 Slides 25–27 的真实实测对比为例，完整拆解**为什么仅仅将共置改为最简单的 2P1D 分离，单卡 Goodput 就能直接翻倍**：

设定统一 SLO 红线：**`P90 TTFT ≤ 400 ms`** 且 **`P90 TPOT ≤ 40 ms`**。

| 部署方案 | GPU 分配 | 满足 `P90 TTFT ≤ 400 ms` 上限 | 满足 `P90 TPOT ≤ 40 ms` 上限 | 系统总 Goodput | **单卡 Goodput** | 相对加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Colocate（共置）** | 1 GPU（P+D 混跑） | 3.0 rps | **1.6 rps**（受干扰极早触顶） | $\min(3.0,\,1.6) = 1.6\text{ rps}$ | **1.60 rps/GPU** | 1.00× |
| **Disaggregate（2P1D）** | 2 GPU Prefill + 1 GPU Decode | 单 P 卡 5.6 rps × 2 = **11.2 rps** | 单 D 卡 **10.0 rps**（无干扰） | $\min(11.2,\,10.0) = 10.0\text{ rps}$ | **3.33 rps/GPU** | **2.08× (~2×)** |

![讲义 Slide 27：Colocate（1.6 rps/GPU）与简单 2P1D 分离（3.3 rps/GPU）在双 SLO 约束下的实测对比](assets/slides/lec24-disaggregated-pd/slide-27.jpg)

<div class="intuition-box">
<div class="box-label">核心洞察 · 2× 增益来自哪里？</div>

增益由两股力量叠加产生：① **去干扰效应**——单卡 Decode 摆脱长 Prefill 打断后，达标 `P90 TPOT ≤ 40 ms` 的并发能力从 `1.6 rps` 暴涨 **6.25×** 至 `10 rps`；单卡 Prefill 也从 `3 rps` 升至 `5.6 rps`；② **按需配比消除短板**——如果采用 1P1D，总 Goodput 会被 1 张 P 卡的 `5.6 rps` 卡死（单卡 `2.8 rps/GPU`），而配置 **2P1D** 后，Prefill 侧供给（`11.2 rps`）与 Decode 侧供给（`10 rps`）高度匹配，将 3 张卡全部推近瓶颈边缘，最终把单卡 Goodput 拉升至 `3.33 rps/GPU`。

</div>

### 4. 交互模拟：探索不同 ISL / OSL 负载下的 $X$P$Y$D 配比与稳态吞吐

下方的交互模拟器基于稳态流守恒模型估算集群最优 P:D 卡数配比：设单条请求的相对 GPU-秒消耗在 Prefill 侧（Compute-bound）为 $c_P = I / 6000\text{ GPU}\cdot\text{s}$，在 Decode 侧（批量 Memory-bound）为 $c_D = O / 1200\text{ GPU}\cdot\text{s}$，则在总卡数 $G$ 固定时，理想 Prefill 算力占比为 $r_P = \frac{c_P}{c_P + c_D}$，推荐分配 $G_P = \mathrm{round}(G \cdot r_P)$、$G_D = G - G_P$，稳态系统请求吞吐受短板制约：

$$\mathrm{Throughput}_{\text{steady}} = \min\left(\frac{G_P}{c_P},\; \frac{G_D}{c_D}\right)$$

<div class="interactive-widget"><div data-widget="llmsys-pd-disagg"></div></div>

**动手观察实验**：
1. **默认对话/RAG 场景**（`输入 2048`，`输出 512`，`16 GPUs`）：Prefill 与 Decode 算力比约 `44% / 56%`，推荐 `7P + 9D`，稳态吞吐约 `20.5 req/s`。
2. **长文档摘要 / 代码库分析场景**：将 `输入 Prompt 长度` 拉到 **`8192`**、`输出 Decode 长度` 压到 **`128`**——观察算力重心如何剧烈倒向 Prefill（占比超 `90%`），推荐配比切换为极端 Prefill 偏重型（如 `15P + 1D`）。
3. **长思维链（Reasoning / CoT）场景**：将 `输入 Prompt 长度` 设为 **`512`**、`输出 Decode 长度` 拉满到 **`2048`**——观察集群资源几乎全部需要向 Decode 倾斜，配比反转为 `1P + 15D`。
4. **离散取整效应**：在固定 `输入 2048 / 输出 512` 下把 `总 GPU 数量` 从 `4` 逐步调大至 `64`，观察小集群因整数卡数配比粒度粗导致的短板浪费如何随着规模扩大而收敛。

### 5. PD 分离引入的新挑战（Slide 28）

PD 分离并非免费午餐，它引入了两项核心工程挑战：

1. **跨实例 KV Cache 传输通信开销**：Prefill 计算完的整条上下文 KV Cache 必须快速送达对应的 Decode 实例，否则传输延迟将直接叠加进 TTFT 或拖慢首步 Decode；
2. **单卡 Goodput 优化空间高度复杂**：最优部署方案受**工作负载分布（ISL/OSL）**、**双 SLO 约束**、**并行策略组合**、**P/D 资源配比**与**集群互联网络带宽**五重因素联合制约，难以凭人工经验手调。

---

## 三、DistServe：Goodput 驱动的放置优化与核心实现

**DistServe**（Zhong et al., OSDI 2024）首次系统性地将 PD 分离抽象为 **$X$P$Y$D** 架构下的两大核心问题（Slide 30）：

- **P1 · Placement（放置求解）**：给定工作负载分布与 SLO 目标，求解最优的实例数 $(X, Y)$、各自并行策略以及物理集群映射，最大化 **Per-GPU Goodput**；
- **P2 · Communication（通信优化）**：最小化 $X$ 个 Prefill 实例与 $Y$ 个 Decode 实例之间的 KV Cache 传输开销。

### 1. Placement 的三层定义与两类集群放置算法

DistServe 将一个完整的 **Placement 方案**定义为三元组决策（Slide 31）：① Prefill / Decode 实例各自的**并行策略** $(tp_p, pp_p)$ 与 $(tp_d, pp_d)$；② 两类实例的**部署副本数** $X$ 与 $Y$；③ 各实例到**物理节点与 GPU 的拓扑映射**。根据跨节点网络带宽特征，DistServe 给出两套差异化放置算法（Slides 31–34）：

| 集群类型 | 硬件互联假设 | 关键系统洞察 | 算法流程与核心约束 |
| :--- | :--- | :--- | :--- |
| **高跨节点带宽集群**<br>（High Node-Affinity / IB，Slide 32） | 节点间具备高速网络（如 InfiniBand），跨节点 KV 传输不构成瓶颈 | Prefill 与 Decode 拓扑可完全**解耦独立优化** | ① 用离线仿真器（Simulator）结合硬件实测，遍历搜索不同 $(tp, pp)$ 配置在给定 SLO 下的单卡 Goodput；<br>② 分别锁定最优单实例配置 $(tp_p^*, pp_p^*)$ 与 $(tp_d^*, pp_d^*)$；<br>③ 通过水平复制（Replication）求解实例数 $X, Y$ 匹配总到达流量 |
| **低跨节点带宽集群**<br>（Low Node-Affinity / 节点内 NVLink，Slide 33） | 节点内 GPU 间通过高速 **NVLink** 互联，但跨节点网络带宽远低于 NVLink | **KV Cache 传输只发生在相同 Transformer 层之间**（第 $\ell$ 层 Prefill KV 只传给第 $\ell$ 层 Decode） | 在搜索并行配置时施加**同阶段共节点放置约束**：强制将 `Prefill.s_k` 与 `Decode.s_k` 放在同一物理节点内，使海量 KV 传输全部消化在节点内 **NVLink**，跨节点仅传极小的流水线层间激活 |

![讲义 Slide 34：低跨节点带宽集群的同阶段共节点放置示意——Node 0 聚合 Prefill.s0 与 Decode.s0 借 NVLink 传 KV，跨节点仅传流水线激活](assets/slides/lec24-disaggregated-pd/slide-34.jpg)

{% details 展开数学推导：为什么「同阶段共节点放置」能把跨节点通信量压缩一个数量级以上？ %}

设模型总层数为 $L_{\text{layer}}$，切分为 $P$ 个流水线阶段（每阶段含 $L_s = L_{\text{layer}} / P$ 层），单请求输入长度为 $L_{\text{in}}$，模型隐藏维度为 $d$，采用标准 MHA（$n_{\text{kv}} d_h = d$）与 FP16（每元素 $2\text{ B}$）：

1. **每阶段产生的 KV Cache 总字节数**（在节点内通过 NVLink 由 `Prefill.s_k` 传给 `Decode.s_k`）：
   $$V_{\text{KV, stage}} = 2\,(\text{K 与 V}) \times L_s \times L_{\text{in}} \times d \times 2\text{ B} = 4\, L_s L_{\text{in}} d \text{ Bytes}$$
2. **相邻流水线阶段之间的跨节点激活传输量**（由 `Node 0` 的 `s0` 传给 `Node 1` 的 `s1`）：
   - Prefill 侧仅传一次输入序列的隐藏状态：
     $$V_{\text{act, prefill}} = L_{\text{in}} \times d \times 2\text{ B} = 2\, L_{\text{in}} d \text{ Bytes}$$
   - Decode 侧每步仅传单个 Token 的隐藏状态：$V_{\text{act, decode-step}} = 2d\text{ Bytes}$。
3. **跨节点通信压缩比**（对比将整段 KV 跨节点发送 vs. 同阶段共节点只跨节点传激活）：
   $$\frac{V_{\text{KV, stage}}}{V_{\text{act, prefill}}} = \frac{4\, L_s L_{\text{in}} d}{2\, L_{\text{in}} d} = 2 L_s$$
   以 96 层模型做 2 阶段流水线（$L_s = 48$）为例，同阶段共节点放置直接将原本高达 $96\times$ 的跨节点流量牢牢锁在节点内 NVLink（600 GB/s 级）消化，跨节点链路仅需承载 **$1/96$** 的极薄激活流！即使采用 GQA（KV 头数缩减 $g$ 倍），压缩比仍达 $2 L_s / g$，依然具备数量级优势。

{% enddetails %}

### 2. KV Cache 传输究竟有多贵？175B 模型定量算账（Slide 35）

一个自然的担忧是：把整条序列的 KV Cache 从 Prefill GPU 搬到 Decode GPU，会不会抵消分离带来的收益？讲义 Slide 35 给出了在 **175B 模型（GPT-3 架构）+ A100 GPU** 下的关键结论：

- **即便仅使用 PCIe 互联，KV Cache 的传输耗时依然小于单步 Decode 的计算与访存时间**；
- **结合 NVLink 与 DistServe 同阶段共节点放置算法，传输开销进一步缩小到近乎可忽略**；
- 从序列长度缩放规律来看（Slide 35 时间轴）：长序列下 KV 体积虽线性增大，但单步 Decode 扫描全量 KV 的耗时同样拉长；短序列下 KV 体积同比缩小，两者始终保持“**KV 传输延迟 $\lesssim$ 1 个 Decode 步**”的安全区间。

<div class="formula-card">
<div class="box-label">定量验算 · 175B GPT-3 模型（$L=96, d=12288$, FP16）单请求 KV 传输耗时</div>

先算每 Token 的全模型 KV Cache 体积（MHA 架构，$n_{\text{kv}} d_h = d = 12288$）：

$$m_{\text{kv}} = 2 \times 96 \times 12288 \times 2\text{ B} = 4{,}718{,}592\text{ B} = 4.5\text{ MiB/token}$$

对一条 $L_{\text{in}} = 1024$ tokens 的长请求，全模型总 KV Cache 体积为：

$$V_{\text{KV}}(1024) = 1024 \times 4.5\text{ MiB} = 4.5\text{ GiB} \approx 4.83\text{ GB}$$

在 8 卡 A100-80GB（`TP = 8`）部署下，每张卡仅需发送 $1/8$ 的注意力头分片，即每卡传输 **$0.5625\text{ GiB} \approx 604\text{ MB}$**：

- **PCIe Gen4 x16**（有效单向带宽 $\approx 25\text{ GB/s}$）：$t_{\text{PCIe}} \approx \frac{0.604\text{ GB}}{25\text{ GB/s}} \approx \mathbf{24.2\text{ ms}}$；
- **NVLink 3.0**（单向聚合有效带宽 $\approx 250\text{ GB/s}$）：$t_{\text{NVLink}} \approx \frac{0.604\text{ GB}}{250\text{ GB/s}} \approx \mathbf{2.4\text{ ms}}$；
- **对照 175B 模型单步 Decode 耗时**：8 卡读取 350 GB 权重（每卡 43.75 GB，A100 HBM2e 有效带宽 ~1.5 TB/s）仅权重读取就需 $\approx \mathbf{29\text{ ms}}$，叠加多请求 KV 扫描与 AllReduce 后单步 Decode 通常在 **35–60 ms**。可见即使走 PCIe，KV 传输仍小于一个 Decode 步，而走 NVLink 仅占不到 1/10；进一步采用**逐层流水线异步发送**（第 $\ell$ 层 Prefill 刚算完即异步发送其 KV，同时 GPU 继续计算第 $\ell+1$ 层），几乎可将传输延迟完全隐藏在 Prefill 计算之后！

</div>

### 3. OSDI 2024 实测收益、与 Continuous Batching 的关系及产业演进

在 DistServe（OSDI 2024）端到端评测中（Slide 36），以 vanilla vLLM 的单卡 Goodput（满足双 SLO 的每秒每卡完成请求数）为 `1.0×` 基准，DistServe 在全场景实现 **2.0× – 4.48×** 跃升：

| 评测负载 | DistServe 相对 vanilla vLLM 单卡 Goodput 倍率 | 物理归因 |
| :--- | :---: | :--- |
| **Chatbot 1** | **3.4×** | 中等长度对话下，消除 P-D 干扰并按流量最优配比 $X:Y$ |
| **Chatbot 2** | **2.2×** | 相对温和的 SLO 约束，收益主要来自去干扰与独立批大小 |
| **Chatbot 3** | **2.0×** | 较低输入/输出比下的基础分离下界 |
| **Code Completion** | **3.2×** | 代码补全要求极紧 TTFT + 极紧 TPOT，共置干扰代价极大 |
| **Summarization** | **4.5×**（精确值 4.48×） | **长输入、短输出**使共置下的巨型 Prefill 彻底击穿在线 Decode 的 TPOT，分离消除干扰的边际收益最高 |

![讲义 Slide 36：DistServe 相对 vanilla vLLM 在五类基准负载上的单卡 Goodput 提升（2.0×–4.5×）](assets/slides/lec24-disaggregated-pd/slide-36.jpg)

需要厘清一个常见误区（Slide 37）：**从 Continuous Batching 到 PD 分离并不是架构上的“来回摇摆”**，两者正交且互补：
- **Continuous Batching** 解决的是单实例内的 **GPU 利用率与原始 Throughput**；
- **Disaggregation** 解决的是跨阶段的 **SLO 冲突与有效 Goodput**；
- Continuous Batching 的全部工程精华（Selective Batching 区分 Attention 与 MLP 批处理、已完成请求即时退出并无缝接入新请求）**完整保留在分离后的 Prefill 与 Decode 实例内部**。

从产业演进时间线看（Slides 38–39），PD 分离经历了典型的“学术前瞻 → 头部大厂静默落地 → 开源与官方标准全面普及”路径：
- **2023 年底**：UCSD（Hao Zhang 组）发表并开源 **DistServe**；微软同期发表未开源并发工作（Splitwise）；
- **2024 年**：开源社区集成节奏起初慢于 PagedAttention（小规模部署下未触及高并发干扰拐点），但 **ByteDance、Google** 等大型科技公司在大规模线上集群中已悄然用 PD 分离全面替代传统共置 Continuous Batching；
- **2025 年**：**DeepSeek-V3** 生产推理全面采用 PD 分离 + 异构并行；**NVIDIA GTC 2025 Keynote** 正式发布 **NVIDIA Dynamo**，将 PD 分离、GPU 资源规划、KV 感知路由与 NIXL 通信库确立为官方分布式推理标准栈。

### 4. DistServe 系统架构与相对 vLLM 的核心增量代码

DistServe 的系统架构由全局 **Controller**、一组独立的 **Prefill Instances** 与一组独立的 **Decoding Instances** 构成（Slide 40）：每个实例内部运行独立的多卡并行引擎，P 侧与 D 侧通过异步 **KV Cache Transfer** 通道解耦衔接。

![讲义 Slide 40：DistServe 总体架构——Controller 调度、独立 Prefill / Decoding 实例与跨实例 KV 传输](assets/slides/lec24-disaggregated-pd/slide-40.jpg)

对比单阶段共置的 vLLM，DistServe 的核心工程增量聚焦在**两类特化调度器/引擎**与**拉取式 KV 块迁移原语**（Slides 41–42）：

```python
# Slide 41: DistServe 相对 vLLM 的核心增量抽象（双阶段调度器与引擎）
class ContextStageScheduler(ABC):
    """
    Prefill（Context）阶段调度器抽象基类。
    仅维护等待队列并支持两个基础操作：
      - add_request: 将新到达请求加入等待队列
      - get_next_batch_and_pop: 取出下一批执行 Prefill 的请求并直接弹出队列
    由于每条请求仅经历一次 Context 阶段，其状态机远比 Decode 调度器简单。
    """

class ContextStageLLMEngine(SingleStageLLMEngine):
    def _get_scheduler(self) -> ContextStageScheduler:
        return get_context_stage_scheduler(
            self.sched_config,
            self.parallel_config,
            self.block_manager,
        )

class DecodingStageScheduler(ABC):
    """
    Decode 阶段调度器抽象基类。
    维护全部在途解码请求与运行时统计：
      - 每次迭代前由 LLMEngine 调用 get_next_batch() 获取 BatchedRequests
      - 每次迭代后调用 pop_finished_requests() 弹出已完成请求
    """

class DecodingStageLLMEngine(SingleStageLLMEngine):
    def _get_scheduler(self) -> DecodingStageScheduler:
        return get_decoding_stage_scheduler(
            self.sched_config,
            self.parallel_config,
            self.block_manager,
            self._migrate_blocks,   # 关键增量：注入 KV 块迁移回调
        )
```

其中最核心的数据交接逻辑位于 Decode 引擎侧的 **`_migrate_blocks`**（Slide 42，底层跨并行度通信优化借鉴自 MLSys'23 *On Optimizing the Communication of Model Parallelism*）：

```python
# Slide 42: Decode 实例主导的 Pull-based KV 块迁移协议
async def _migrate_blocks(
    self,
    migrating_req: MigratingRequest,
) -> None:
    """
    将单条请求从 Context(Prefill) 引擎迁移至 Decoding 引擎。
    由 Decoding 阶段调度器主动调用，严格执行三步协议：
      1. Allocate blocks on the decoding engine's side  （在 Decode 侧分配物理块）
      2. Transfer the blocks                             （执行跨实例 KV 块传输）
      3. Clear the blocks on the context engine's side   （释放 Prefill 侧源物理块）
    """
```

<div class="intuition-box">
<div class="box-label">工程设计精髓 · 为什么必须由 Decode 侧主导「拉取」（Pull），而不是 Prefill 侧直接「推送」（Push）？</div>

Decode 实例处于显存容量受限的高并发运行态：如果 Prefill 算完就盲目把海量 KV 推往 Decode，极易瞬间打爆 Decode GPU 的空闲物理块池，触发灾难性抢占或死锁。由 `DecodingStageScheduler` 在确认自身 `block_manager` 有足够空闲块后**先分配、再拉取、最后通知 Prefill 释放**，天然构成**显存反压控制（Backpressure）**，保证迁移过程绝不诱发 Decode 侧 OOM。

</div>

---

## 四、生产级 PD 分离系统全景与核心源码剖析

围绕 DistServe 确立的 PD 分离范式，2024–2026 年诞生了一批面向超大规模集群与长上下文的生产级系统（Slide 44）：**LMCache / CacheGen**、**DeepSeek-V3 Serving**、**NVIDIA Dynamo** 以及 **Mooncake**。

### 1. LMCache / CacheGen：压缩传输与持久化 KV 存储池（Slide 45）

基础 DistServe 仅做 Prefill → Decode 的点对点在线搬运，请求结束后 KV 即丢弃。**LMCache / CacheGen** 在 P-D 之间引入了两项关键扩展：
- **带压缩的网络传输**（CacheGen）：利用 KV 张量的跨层/跨 Token 分布特征执行高倍率压缩编码，大幅降低跨节点网络带宽占用；
- **分布式 KV Storage 池**：支持将热点前缀（系统提示词、RAG 文档块、多轮对话历史）以**无损或可控有损**方式持久化存入外置存储层级（CPU DRAM / NVMe SSD / 分布式存储），下次命中时直接取回免去重复 Prefill 计算（详见 [Lecture 26 · LMCache](../lec26-lmcache/)）。

### 2. DeepSeek-V3：PD 分离 + 极致异构专家并行（Slide 46）

对于超大规模稀疏 MoE 模型（DeepSeek-V3 拥有 256 个细粒度路由专家 + 共享专家，激活稀疏度极高），Prefill 与 Decode 对并行规模的需求存在悬殊鸿沟。DeepSeek-V3 生产推理通过 PD 分离实现了两套完全异构的并行拓扑（Slide 46）：

| 实例类型 | 并行拓扑配置 | 总卡数规模 / 单元 | 设计动机 |
| :--- | :--- | :---: | :--- |
| **Prefill 实例** | **`4 TP/SP + 8 DP`**，MoE 层 **`32 EP`** + **冗余专家**（Redundant Experts） | 32 GPUs（4 节点） | 较小部署单元即可打满单条长 Prompt 算力，降低跨节点 All-to-All 半径以压低 TTFT；引入冗余专家缓解热门路由专家的 Prefill 负载倾斜 |
| **Decode 实例** | **`4 TP/SP + 80 DP`**，MoE 层 **`320 EP`** | 320 GPUs（40 节点） | 将海量专家分散到 320 卡上，单卡仅常驻极少专家权重，腾出庞大显存空间承载超高并发批大小，把每个专家在单步收到的 Token 数推高以缓解 Memory-bound 瓶颈 |

![讲义 Slide 46：DeepSeek-V3 的 PD 分离异构并行拓扑——Prefill 32EP（含冗余专家）vs. Decode 320EP](assets/slides/lec24-disaggregated-pd/slide-46.jpg)

### 3. NVIDIA Dynamo：模块化架构与 v0.4.1 生产源码精读

**NVIDIA Dynamo** 是面向大规模分布式推理的模块化开源框架，以 **Disaggregated Serving** 为圆心，整合四大协同支柱（Slides 47–48）：① **Scheduling**（智能 KV 感知路由与在线规划）；② **Memory Management**（分布式多级 KV 缓存管理，避免重计算）；③ **Data Transfer**（**NIXL** 互联无关低延迟传输引擎）；④ **Event Plane**（实时全局指标同步）。

```text
User Requests ──▶ API Server (OpenAI / Llama Stack API)
                        │
                        ▼
                   Smart Router (KV Cache-Aware Routing + 插入/驱逐策略)
                   ▲          │                        ▲
        ┌──────────┘          ▼                        │
    Planner        ┌──────────────────────┐       Event Plane (实时指标同步)
(在线求解 X/Y) ──▶ │ Disaggregated Serving│            │
                   │ Prefill ──▶ Decode   │       KV Cache Manager (卸载管理)
                   └──────────┬───────────┘            │
                              ▼                        ▼
            NVIDIA Inference Transfer Engine (NIXL) ◀──┴──▶ Host Memory / Object Storage
```

![讲义 Slide 48：NVIDIA Dynamo 模块化分布式推理架构全景](assets/slides/lec24-disaggregated-pd/slide-48.jpg)

#### 源码精读一：Decode Worker 反向委托 Prefill（`handlers.py @ v0.4.1`）

下面逐行剖析 Dynamo v0.4.1 中 vLLM 后端的真实交接代码（`components/backends/vllm/src/dynamo/vllm/handlers.py`, lines 113–165，Slide 49）：

```python
async def generate(self, request):
    ...
    if self.can_prefill:
        # 1. 构造 Prefill 专用采样参数拷贝：仅生成 1 个 Token，并标记保留 KV 供远端解码
        prefill_sampling_params = deepcopy(sampling_params)
        ...
        prefill_sampling_params.extra_args["kv_transfer_params"] = {
            "do_remote_decode": True,
        }
        prefill_sampling_params.max_tokens = 1
        ...
        if self.prefill_worker_client is not None:
            # 2. 轮询发往 Prefill Worker；响应仅包含 KV 块位置元数据，不含 KV 张量本体
            prefill_response = await anext(
                await self.prefill_worker_client.round_robin(prefill_request)
            )
            ...
            # 3. 将远端 KV 块定位元数据挂载到当前 Decode 请求的采样参数中
            sampling_params.extra_args[
                "kv_transfer_params"
            ] = prefill_response.kv_transfer_params

    # 4. 本地 vLLM 依据 kv_transfer_params 通过 NIXL 零拷贝拉取 KV，随后流式执行 Decode
    async for tok in self.generate_tokens(prompt, sampling_params, request_id):
        yield tok
```

这段 20 行的核心代码体现了极佳的分布式控制面/数据面解耦设计：
1. **请求先抵达 Decode Worker，反向委托 Prefill**：当系统部署了独立 Prefill 池（`can_prefill` 为真）时，由 Decode Worker 发起 RPC 调用；若未启用分离或小请求走本地退化路径，直接跳过委托即可无缝回退至共置执行，同时 **KV 数据流方向始终保持 `P → D`**；
2. **`max_tokens = 1` + `do_remote_decode: True`**：强制 Prefill Worker 跑完输入提示词、吐出首 Token 后立即终止解码，并锁定对应物理块不立刻回收，等待远端拉取；
3. **控制面轻量、数据面零拷贝**：RPC 响应只传极小的 `kv_transfer_params`（源 Worker ID、远端物理块地址/元数据句柄），真正庞大的 KV 张量由底层 **NIXL** 走 GPU-to-GPU RDMA / NVLink 直接拉取。

#### 源码精读二：SLA Planner 在线求解 $X$ 与 $Y$（`planner_core.py @ v0.4.1`）

当线上流量与平均 ISL / OSL 随时间漂移时，Dynamo 的 **SLA Planner** 每隔一个调整周期 `adjustment_interval`（默认 **180 s**）在线重新求解所需 Prefill 引擎数 $X$ 与 Decode 引擎数 $Y$（`components/planner/src/dynamo/planner/utils/planner_core.py`, lines 266–297，Slide 50）：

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

<div class="formula-card">
<div class="box-label">源码公式与量纲校验 · Dynamo SLA Planner 在线扩缩容模型</div>

记每个引擎（Engine，即一份完整模型副本，例如 `TP = 4` 则占 4 GPUs）所占 GPU 数为 $g_P$ 与 $g_D$，未来 `adjustment_interval`（$\Delta T = 180\text{ s}$）内预测到达请求数为 $\hat{N}_{\text{req}}$，预测平均输入/输出长度为 $\widehat{\mathrm{ISL}}$、$\widehat{\mathrm{OSL}}$：

1. **Prefill 引擎数 $X$**（`next_num_p`）：
   $$X = \left\lceil \frac{\text{总输入 Token 速率 (input tok/s)}}{\text{单卡 Prefill 吞吐 } \theta_P(\widehat{\mathrm{ISL}})\text{ (tok/s/GPU)} \times g_P\text{ (GPUs/engine)}} \right\rceil$$
   - **源码命名陷阱（Slide 50 特别指出）**：变量 `pred_prefill_load_per_gpu` 虽然带有 `_per_gpu` 后缀，但其物理量纲实际上近似等于**整个 Prefill 集群的总输入 Token 速率**（input tokens/s）；
   - **单卡吞吐插值**：`prefill_interpolator.interpolate_thpt_per_gpu(next_isl)` 根据离线 Profiling 得到的“单卡 Prefill 吞吐 vs. ISL”查表插值获得；
   - **v0.4.1 局限**：`X` 的公式暂未引入显式 TTFT 队列延迟约束，仅确保 Prefill 集群供给速率 $\ge$ 输入到达速率，避免等待队列无限积压。

2. **Decode 引擎数 $Y$**（`next_num_d`）：
   $$Y = \left\lceil \frac{\hat{N}_{\text{req}} \cdot \widehat{\mathrm{OSL}} / \Delta T\text{ (output tok/s)}}{\theta_D(\tau_{\mathrm{TPOT}})\text{ (tok/s/GPU)} \times g_D\text{ (GPUs/engine)}} \right\rceil$$
   - 分子 $\frac{\hat{N}_{\text{req}} \cdot \widehat{\mathrm{OSL}}}{\Delta T}$ 精确等于下一周期预测的**总输出 Token 速率**（output tokens/s）；
   - 分母中的 `pred_decode_thpt_per_gpu` 即 $\theta_D(\tau_{\mathrm{TPOT}})$：同样来自离线 Profiling 曲线，**选取所有满足 TPOT 目标红线的工作点中单卡吞吐最高的那一个**。

</div>

### 4. Mooncake：以 KV Cache 为中心的分离架构与 Transfer Engine

由月之暗面（Kimi）与清华大学 KVCache.AI 团队联合提出的 **Mooncake**（Qin et al., FAST 2025，Slides 51–52）进一步将 PD 分离演进为**以分布式 KV Cache 池为中心的架构**（KVCache-centric Disaggregated Architecture）：

- **核心哲学**：**以更多存储换取更少计算**（Trading More Storage for Less Computation）——充分利用整个推理集群各节点上原本闲置的 **CPU DRAM 与 NVMe SSD** 组成统一的分布式 KVCache Pool，把长上下文前缀（多轮历史、长文档、Agent 轨迹）全局池化缓存，显著压低重复 Prefill 算力消耗，在生产环境中将 **Kimi 的整体吞吐提升了 75%**，同时严格保障 SLO；
- **三层解耦调度（Slide 51 架构图）**：
  - 全局 **KVCache-centric Conductor** 内置三大协同调度器：**Cache-aware Prefill Scheduler**（将请求路由到前缀缓存命中率最高且负载均衡的 P 实例）、**KVCache Balance Scheduler**（动态均衡各节点 DRAM/SSD 缓存水位）、**Load-balance Decoding Scheduler**（均衡 D 池解码压力）；
  - **Prefill Pool** 内部结合 **Chunked Prefill** 与 **PP/SP** 处理超长输入，写入 Paged KVCache 并异步刷入分布式 KVCache Pool；
  - **Decoding Pool** 经高速跨节点交换网络按需拉取对应 KV 块至本地 GPU 显存执行自回归解码。

![讲义 Slide 51：Mooncake 以分布式 KVCache Pool 为中心的 PD 分离架构](assets/slides/lec24-disaggregated-pd/slide-51.jpg)

支撑超长上下文高速迁移的底层基石是 **Mooncake Transfer Engine**（Slide 52）：

- **四大工程特性**：① **拓扑感知路径选择**（避开跨 NUMA / 跨 PCIe Switch 瓶颈）；② **多网卡聚合池化**（Multi-NIC Pooling，跨多张 RNIC 并行打流）；③ **统一多协议抽象**（底层覆盖 RDMA 的 RoCE / InfiniBand / eRDMA、TCP、CXL/SHM、NVMe-of 以及 libfabric [WIP]，上层暴露统一 `Batch Transfer Interface`）；④ **多语言 API**（C/C++、Python、Go、Rust）。
- **RDMA 实测极限性能**（以 **LLaMA3-70B @ 128K tokens** 为测试基准）：
  - **KV Cache 体积验算**：LLaMA3-70B 含 $L=80$ 层、GQA $n_{\text{kv}}=8$、$d_h=128$、FP16（$2\text{ B}$），则 128K（$131{,}072$）tokens 的 KV Cache 精确体积为：
    $$V_{\text{KV}} = 2 \times 80 \times 8 \times 128 \times 2 \times 131{,}072\text{ B} = 42{,}949{,}672{,}960\text{ B} = \mathbf{40.0\text{ GiB}}$$
  - **4 × 200 Gbps RoCE**：实测有效吞吐 **87 GB/s**（接近理论线速 100 GB/s 的 87%），相对 TCP 提速 **2.4×**、相对 Gloo 提速 **7.5×**，40 GB KV 传输耗时仅约 **460 ms**；
  - **8 × 400 Gbps RoCE**：实测有效吞吐 **190 GB/s**，相对 TCP 提速 **4.6×**、相对 Gloo 提速 **16.2×**，**40 GB 超长上下文 KV Cache 传输压低至约 210 ms**！

![讲义 Slide 52：Mooncake Transfer Engine 架构及 4×200G / 8×400G RoCE 下相对 TCP 与 Gloo 的延迟对比](assets/slides/lec24-disaggregated-pd/slide-52.jpg)

---

## 五、全讲总结与工程自测

### 1. 主流 PD 分离系统横向对比

| 系统 / 架构 | 核心定位与创新点 | KV 传输与存储机制 | 并行与配比策略 | 代表性实测收益 |
| :--- | :--- | :--- | :--- | :--- |
| **DistServe**（OSDI'24） | 提出 Goodput 驱动的 PD 分离与 $X$P$Y$D 放置求解算法 | Decode 侧 Pull-based `_migrate_blocks`；低带宽集群强制同阶段共节点走 NVLink | 离线仿真 + Profiling 独立求最优 $(tp, pp)$ 与副本比 $X:Y$ | 相对 vanilla vLLM 单卡 Goodput **2.0×–4.48×** |
| **LMCache / CacheGen** | 在 P-D 间叠加压缩传输与持久化 KV 存储层 | CacheGen 压缩网络传输 + 跨请求有损/无损 KV 存储检索 | 解耦在分离/非分离引擎之外的共享存储中枢 | 显著削减长前缀重复 Prefill 与跨节点带宽 |
| **DeepSeek-V3 Serving** | 面向超大规模稀疏 MoE 的极致异构并行分离 | 跨节点高速 RDMA / NVLink KV 迁移 | Prefill：`4 TP/SP + 8 DP + 32 EP`（含冗余专家）；Decode：`4 TP/SP + 80 DP + 320 EP` | 突破 256 专家 MoE 解码显存墙与路由倾斜 |
| **NVIDIA Dynamo** | 模块化官方分布式推理栈（含 Smart Router / Planner / NIXL） | Decode 反向委托 Prefill；控制面传元数据，数据面走 **NIXL** 零拷贝拉取 | SLA Planner 每 180 s 按预测 ISL/OSL 与 TPOT 曲线在线重算 $X, Y$ | 生产级弹性扩缩容与互联无关低延迟迁移 |
| **Mooncake**（FAST'25） | 以全球分布式 KVCache Pool 为中心的分离架构 | 集群闲置 CPU DRAM / SSD 全局池化 + **Transfer Engine**（多 NIC RDMA 池化） | Cache-aware Prefill + KVCache Balance + Decode 负载均衡三层调度 | Kimi 生产吞吐 **+75%**；8×400G RoCE 达 **190 GB/s** |

<div class="takeaway">

**核心知识闭环（Slide 53）**：
1. **指标升级**：在线推理的商业成本由 **Goodput per GPU**（满足 TTFT 与 TPOT 双 SLO 的单卡有效吞吐）决定，而非盲目拉高原始 Throughput。
2. **范式升级**：从共置 Continuous Batching 迈向 **Prefill-Decode 分离**，在保留实例内 Continuous Batching 优势的同时，彻底消除阶段干扰并解耦两阶段的并行策略与资源配比。
3. **工程闭环**：借助 **DistServe** 的拓扑感知放置与 Pull-based 块迁移、**NVIDIA Dynamo** 的 NIXL 零拷贝与 SLA Planner 在线扩缩容，以及 **Mooncake** 的分布式 KVCache 池化与多网卡 RDMA 引擎，PD 分离已实现 **2.0×–4.48×** 的单卡 Goodput 跃升并成为大规模生产推理的事实标准。

</div>

### 2. 工程自测题

<details class="problem-details">
<summary>自测题 1：沿用 Slide 25–27 的实测能力（单卡 Prefill-only = 5.6 rps，单卡 Decode-only = 10 rps），若集群共有 8 张 GPU，分别计算 4P4D、5P3D 与 6P2D 的总 Goodput 与单卡 Goodput，哪种配比最优？</summary>
<div class="details-body">

在忽略跨卡传输瓶颈的稳态流守恒下，系统总 Goodput 由两阶段供给的较小值决定：

- **4P4D**：$\min(4 \times 5.6,\; 4 \times 10) = \min(22.4,\; 40.0) = 22.4\text{ rps}$，单卡 Goodput $= 22.4 / 8 = \mathbf{2.80\text{ rps/GPU}}$（Decode 侧严重闲置）；
- **5P3D**：$\min(5 \times 5.6,\; 3 \times 10) = \min(28.0,\; 30.0) = 28.0\text{ rps}$，单卡 Goodput $= 28.0 / 8 = \mathbf{3.50\text{ rps/GPU}}$（两侧供给高度均衡，利用率达 $93.3\%$）；
- **6P2D**：$\min(6 \times 5.6,\; 2 \times 10) = \min(33.6,\; 20.0) = 20.0\text{ rps}$，单卡 Goodput $= 20.0 / 8 = \mathbf{2.50\text{ rps/GPU}}$（Decode 侧成为短板）。

因此 **5P3D 最优**（单卡 **3.50 rps/GPU**，甚至超过 2P1D 的 `3.33 rps/GPU`，因为理论连续最优比例为 $\frac{P}{D} = \frac{10}{5.6} \approx 1.786$，对应 8 卡中的 $5.13\text{P} : 2.87\text{D}$，5P3D 最接近该理想点）。这也解释了为何更大集群能更精细逼近理论极限单卡 Goodput $\frac{5.6 \times 10}{5.6 + 10} \approx 3.59\text{ rps/GPU}$。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：在 NVIDIA Dynamo v0.4.1 的 `handlers.py` 中，为什么请求先路由到 Decode Worker，再由 Decode Worker 反向委托给 Prefill Worker，而不是直接先发给 Prefill Worker？这一设计与 DistServe 的 `_migrate_blocks` 有何共通之处？</summary>
<div class="details-body">

两者共享同一条核心系统设计原则——**以 Decode 侧为主导实现显存反压与控制面/数据面解耦**：

1. **避免 Decode 侧显存溢出（Backpressure）**：Decode Worker 持有长生命周期的流式连接与高频增长的 Paged KV Cache；由它接管请求并在自身容量就绪时触发 Prefill 委托与 NIXL 拉取，天然防止上游 Prefill 无节制推送导致 Decode OOM。
2. **流式响应路径简洁与无缝退化**：用户的长连接（SSE / gRPC 流）只需锚定在最终持续产出数百上千个 Token 的 Decode Worker 上，避免请求在首字后切换后端连接；若 `can_prefill` 为假或遇到极短请求，跳过委托分支即可零改动退化为本地共置推理。
3. **控制面轻量、数据面直传**：委托 RPC 只返回 `kv_transfer_params` 位置元数据，实际 KV 张量直接经 NIXL 执行 GPU-to-GPU 传输，不经过 API 网关或控制面中转。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：对照 Dynamo v0.4.1 的 SLA Planner 代码（Slide 50），假设每套引擎 `TP = 4`（$g_P = g_D = 4$），未来 180 秒预计到达 9,000 条请求，平均 $\widehat{\mathrm{ISL}} = 4096$、$\widehat{\mathrm{OSL}} = 512$；离线 Profiling 测得该长度下 $\theta_P = 8000\text{ tok/s/GPU}$、达标 TPOT 下的 $\theta_D = 1200\text{ tok/s/GPU}$。求所需 Prefill 与 Decode 引擎数 $(X, Y)$ 及总 GPU 数，并指出 v0.4.1 公式在突发流量下的潜在缺陷。</summary>
<div class="details-body">

按 Slide 50 源码公式逐步代入计算：

1. **预测总流量速率**：
   - 平均请求到达率：$\lambda = \frac{9000}{180} = 50\text{ req/s}$；
   - 总输入 Token 速率：$R_{\text{in}} = 50 \times 4096 = 204{,}800\text{ tok/s}$；
   - 总输出 Token 速率：$R_{\text{out}} = 50 \times 512 = 25{,}600\text{ tok/s}$。
2. **求解引擎数与总卡数**：
   - $X = \left\lceil \frac{204{,}800}{8000 \times 4} \right\rceil = \left\lceil 6.4 \right\rceil = \mathbf{7}$ 个 Prefill 引擎（占 **28 GPUs**）；
   - $Y = \left\lceil \frac{25{,}600}{1200 \times 4} \right\rceil = \left\lceil 5.33 \right\rceil = \mathbf{6}$ 个 Decode 引擎（占 **24 GPUs**）；
   - 总计需要 $28 + 24 = \mathbf{52\text{ GPUs}}$。
3. **v0.4.1 公式的潜在缺陷**：`next_num_p` 仅满足**稳态吞吐守恒**（供给速率 $\ge$ 平均到达速率），未显式建模排队论（如 M/G/1 或 G/G/c）下的 **TTFT 尾延迟红线**。当利用率 $\rho = 6.4 / 7 \approx 91.4\%$ 处于高位且线上到达呈现泊松/突发脉冲时，即使均值不积压，瞬时排队延迟仍会剧烈膨胀并击穿 TTFT SLO；生产中通常需要引入排队延迟余量（或显式 TTFT 目标函数）对 $X$ 预留安全冗余。

</div>
</details>

<details class="problem-details">
<summary>自测题 4：Mooncake 提出「用存储换计算」，在 8×400 Gbps RoCE 上迁移 LLaMA3-70B 的 128K（40 GiB）KV Cache 需约 210 ms。什么条件下从远端 KVCache Pool 拉取比在本地 Prefill 重计算更划算？</summary>
<div class="details-body">

直接比较**远端拉取延迟** $T_{\text{transfer}}$ 与**本地 Prefill 重计算延迟** $T_{\text{recompute}}$：

1. **本地重计算耗时估算**：LLaMA3-70B（70B 参数，FP16）对 $128\text{K} = 131{,}072$ tokens 执行一次全量 Prefill，仅线性层计算量就高达：
   $$\mathrm{FLOPs} \approx 2 \times 70 \times 10^9 \times 131{,}072 \approx 1.835 \times 10^{16}\text{ FLOPs} = 18{,}350\text{ TFLOPs}$$
   （叠加 $O(L^2)$ 注意力项后总计算量更大）。即便在 8 卡 H100（按有效 FP16 算力 $8 \times 500 = 4000\text{ TFLOP/s}$ 估算）上全力重算，也至少需要：
   $$T_{\text{recompute}} > \frac{18{,}350}{4000} \approx \mathbf{4.6\text{ s}}$$
2. **对比远端 RDMA 拉取**：Mooncake Transfer Engine 在 8×400G RoCE 下以 190 GB/s 仅需 **$\approx 0.21\text{ s}$**，比本地重算快 **20× 以上**，且完全释放了 8 张昂贵 H100 的 Tensor Core 算力去服务真正的新请求。
3. **临界条件**：只要有效网络带宽 $BW_{\text{eff}}$ 满足 $\frac{V_{\text{KV}}}{BW_{\text{eff}}} < T_{\text{recompute}}$（等价于 $\text{每 Token 传输时间 } \frac{m_{\text{kv}}}{BW_{\text{eff}}} < \text{单 Token 重算时间 } \frac{2\Phi + 4 L_{\text{layer}} L d}{F_{\text{eff}}}$），远端拉取就在延迟与算力成本上实现**双赢**。对于采用 GQA/MLA 的大模型（$m_{\text{kv}}$ 极小）叠加长上下文（$L$ 大导致 $O(L^2)$ 重算陡增），「存储换计算」的收益随上下文增长呈超线性放大。

</div>
</details>
