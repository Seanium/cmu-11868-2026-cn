<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · KV Cache 经济学与分层存储</div>
    <p>从注意力计算复杂度由 $O(M^2)$ 降至 $O(Ms)$ 出发，定量推演单卡日产 15 TB KV 的体积膨胀、1.06% 缓存回本线与多级卸载演进。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · AI 原生数据、CacheBlend 与 CacheGen</div>
    <p>建立 KV Cache 作为「AI 原生数据」的三层抽象，剖析非前缀选择性重算融合（CacheBlend）与类视频比特流压缩（CacheGen）的数学机理。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · LMCache 独立服务与零拷贝架构</div>
    <p>对比进程内库与独立多进程服务（MP Process），拆解零拷贝 CPU 池、DP-EP 与 CPU+Disk 实测基准，以及面向科研的插件化扩展面。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 推理栈新分层与开源范式拐点</div>
    <p>对标经典计算机体系结构梳理 2026 LLM 推理分层，审视 OpenAI API 僵化风险、ML×Systems 有损协同，以及 AI Coding 冲击下的开源商业模式。</p>
  </div>
</div>

本讲源自芝加哥大学教授、**LMCache** 与 **TensorMesh** 创始人 **Junchen Jiang** 在 CMU 的特邀讲座 *KV Cache: A New AI Memory Abstraction*（2026 年 4 月 22 日）。讲者的研究与工程脉络直观映射了 KV Cache 成为 AI 基础设施核心抽象的全过程：**2017 年**（CMU，ML + Networking，获 CMU CS Dissertation Award）→ **2023 年 1 月**（芝加哥大学，开展 KV Cache 压缩、流式传输、融合与跨模型共享的首批系统研究）→ **2024 年 4 月**（推出首个开源 KV Cache 系统 **LMCache**，累计 8K GitHub Stars、日均 3K Docker 下载）→ **2025 年 1 月**（创立首家专注 KV Cache 优化的商业公司 **TensorMesh**，获 CoreWeave、AMD、NVIDIA、Laude Ventures、Valley Capitals 投资）。

前置注意力架构与单机分页/前缀缓存机制参见 [Lecture 05 · 大语言模型架构与预训练](../lec05-llm-architecture/)、[Lecture 19 · FlashAttention 1–4](../lec19-flashattention/)、[Lecture 20 · PagedAttention 与 vLLM](../lec20-pagedattention/) 及 [Lecture 21 · SGLang 与 RadixAttention](../lec21-sglang-serving/)；跨节点 Prefill-Decode 分离与异构内存池协同参见 [Lecture 24 · Prefill-Decode 分离架构](../lec24-disaggregated-pd/) 与 [Lecture 28 · Mooncake 与 KTransformers](../lec28-mooncake-ktransformers/)。

---

## 一、工业界视角：KV Cache 的计算经济学与多级存储演进

### 1. 复用 KV Cache 的复杂度跃迁与矩阵维度推导

在生产级 LLM 推理中，KV Cache 通过**避免冗余计算**（Avoid Redundant Computation）同步撬动三项核心指标：**降低请求延迟**（Reduce Request Latency）、**削减 GPU 算力成本**（Cut GPU Costs）与**提升服务可扩展性**（Better Scalability）。自 2025 年下半年至 2026 年初，Google Trends 上 **KV Cache** 的搜索热度已首次反超其所属的母概念 **Attention mechanism**——作为注意力机制的中间产物，KV Cache 正站上 AI 基础设施的中心舞台。

设当前请求的输入总长度为 $M = N + s$ 个 Token，其中前 $N$ 个 Token 为可复用的历史上下文（如系统提示词、多轮对话历史或检索文档），后 $s$ 个 Token 为新到达的用户查询（User Query），且通常满足 $N \gg s$。

<div class="formula-card">
<div class="box-label">核心推导 · 为什么前缀 KV 复用能把注意力计算量从 $O(M^2)$ 压缩到 $O(Ms)$？</div>

记单层模型隐藏维度为 $d = n_h \cdot d_h$（$n_h$ 为注意力头数，$d_h$ 为单头维度）。不考虑 KV 复用与启用前缀 KV 复用时，单层 Transformer 的主要矩阵乘计算量对比如下：

1. **无 KV Cache（全量 Prefill，总输入 $X \in \mathbb{R}^{M \times d}$）**：
   - QKV 线性投影与输出投影：$Q, K, V \in \mathbb{R}^{M \times d}$ 的投影计算量为 $8 M d^2$ FLOPs（FFN 为 $16 M d^2$，合计线性层约 $24 M d^2$）。
   - 自注意力矩阵乘：$S = Q K^\top \in \mathbb{R}^{M \times M}$ 与 $O = \text{softmax}(S) V \in \mathbb{R}^{M \times d}$ 的计算量合计为（因果掩码下有效计算减半，渐近量级不变）：
     $$\text{FLOPs}_{\text{attn}}^{\text{full}} = 2 \cdot (2 M^2 d) = 4 M^2 d = O(M^2 d)$$
2. **复用前缀 KV Cache（仅新查询 $X_{\text{new}} \in \mathbb{R}^{s \times d}$ 进入前向）**：
   - 仅需对新增的 $s$ 个 Token 做线性投影得到 $Q_{\text{new}}, K_{\text{new}}, V_{\text{new}} \in \mathbb{R}^{s \times d}$，并与 GPU 显存中已缓存的 $K_{\text{ctx}}, V_{\text{ctx}} \in \mathbb{R}^{N \times d}$ 拼接成 $K, V \in \mathbb{R}^{M \times d}$。线性层与 FFN 计算量按比例降至 $\frac{s}{M} \cdot 24 M d^2 = 24 s d^2$。
   - 自注意力只需计算新 Token 对全部 $M$ 个历史与当前 Token 的交互：$S_{\text{new}} = Q_{\text{new}} K^\top \in \mathbb{R}^{s \times M}$ 及 $O_{\text{new}} = \text{softmax}(S_{\text{new}}) V \in \mathbb{R}^{s \times d}$：
     $$\text{FLOPs}_{\text{attn}}^{\text{reuse}} = 2 \cdot (2 M s d) = 4 M s d = O(M s d)$$
3. **理论计算加速比**：
   $$\text{Speedup} = \frac{\text{FLOPs}_{\text{full}}}{\text{FLOPs}_{\text{reuse}}} = \frac{4 M^2 d + 24 M d^2}{4 M s d + 24 s d^2} = \frac{M}{s} = 1 + \frac{N}{s}$$
   当上下文 $N = 8{,}000$、新查询 $s = 100$ 时，忽略缓存读取开销的理论 Prefill 计算量骤降 **$81\times$**。

</div>

![讲义 Slide 5：复用前缀 KV Cache 将每层 Q-K-V 注意力计算复杂度从 O(M²) 压缩至 O(Ms)](assets/slides/lec26-lmcache/slide-05.jpg)

### 2. 单卡每日 15 TB 产出量与存储成本盈亏平衡推导

计算量虽然大幅下降，但 KV Cache 自身的数据体积极其庞大。讲义以单张 **AMD MI300X GPU** 部署 **DeepSeek-R1（FP16）** 为例，给出了单卡每日 KV Cache 产出量的精确估算：

$$\text{Daily KV Volume} = \underbrace{86{,}400}_{\text{秒/天}} \times \underbrace{2{,}625}_{\text{tokens/s}} \times \underbrace{68.6\text{ KB}}_{\text{KV/token}} \approx 1.556 \times 10^{10}\text{ KB} \approx \mathbf{15\text{ TB / 天 / GPU}}$$

<details class="problem-details">
<summary>展开验算：DeepSeek-R1（FP16）单 Token 约 68.6 KB 是如何由 MLA 架构精确算出来的？</summary>
<div class="details-body">

标准多头注意力（MHA）每 Token 需要缓存 $2 \cdot L \cdot n_h \cdot d_h \cdot b$ 字节；而 DeepSeek-R1 采用 **Multi-Head Latent Attention**（MLA，详见 [L05](../lec05-llm-architecture/)），每层仅缓存一条低秩联合压缩潜在向量 $c_t^{KV}$（维度 $d_c = 512$）与解耦 RoPE 键向量 $k_t^R$（维度 $d_R = 64$），共 $d_c + d_R = 576$ 个元素。DeepSeek-R1 共有 $L = 61$ 层 Transformer，FP16 下每元素占 $b = 2$ 字节：

$$M_{\text{KV/tok}}^{\text{R1}} = L \cdot (d_c + d_R) \cdot b = 61 \times (512 + 64) \times 2\text{ bytes} = 70{,}272\text{ bytes} = \frac{70{,}272}{1024}\text{ KiB} = \mathbf{68.625\text{ KiB}} \approx 68.6\text{ KB}$$

即便在 MLA 已经把单 Token KV 压缩至普通 GQA/MHA 模型的几分之一甚至十几分之一的前提下，单张 MI300X 每天仍产出 **15 TB** KV 数据——是单卡 192 GB HBM 容量的近 **80 倍**。

</div>
</details>

既然每天产生数十 TB 的 KV Cache，花钱把它们存下来到底划算吗？讲义（Slide 9）基于 TensorMesh 推理成本计算器（`tensormesh.ai/blog-posts/ai-inference-cost-calculator`）给出了直观的 **TCO 盈亏平衡分析**：

| 经济性参数 | 基准假设 / 计算结果 | 推导与工程含义 |
| :--- | :--- | :--- |
| **GPU 计算节点成本** | 8-GPU 节点，单卡 2 美元/小时（共 **16 美元/小时/节点**） | 运行大模型推理的主体算力开销 |
| **Tier-2 缓存存储成本** | 1 TB 二级存储，**0.15 美元/小时** | 相对 GPU 算力极其低廉（单价仅为节点算力的 $0.15 / 16 \approx 0.94\%$） |
| **盈亏平衡命中率（Break-even）** | **1.06%**（单条缓存 Prompt 每周仅需命中 **2–3 次**） | 计入索引与搬运分摊开销后，只要超 1.06% 请求命中即可覆盖存储成本 |
| **千节点 3 年毛节省（10% 命中）** | 约 **3,300 万美元** | 1,000 节点连续运行 3 年（$26{,}280$ 小时）省下的冗余预填充算力 |
| **千节点 3 年存储成本** | 约 **400 万美元**（精确值 $1000 \times 0.15 \times 26{,}280 \approx 394.2$ 万美元） | 仅占毛节省的约 12% |
| **千节点 3 年净收益（Net Savings）** | 约 **2,900 万美元** | 「以低价存储换高价算力」具有压倒性的 ROI |

### 3. 绝大多数 KV Cache 不在 GPU 显存中：多级存储演进与两大硬挑战

真实生产集群的监控数据（Slide 10）表明，随着业务运行时间从 Week 1 推进到 Week 5，活跃及历史 KV Cache 总量持续攀升，而 **GPU HBM 仅能容纳其中极小一部分（约 10% 量级），绝大多数 KV Cache 必须驻留在 GPU 之外**。工业界的 KV 存储层级在 2023–2025 年间经历了清晰的外溢路径：

1. **2023 年起**：仅存于 **GPU RAM（HBM）**（受限于单卡数十至百余 GB 容量）；
2. **2025 Q1**：卸载至主机 **CPU RAM（DRAM）**（TB 级容量，PCIe Gen5 带宽）；
3. **2025 Q3**：扩展至本地 **NVMe SSD 与内存池化（Memory Pooling）**（数十 TB 级容量，跨机池化）；
4. **2025 Q4**：进一步下沉至 **远端存储（Remote Storage，如 S3、跨云存储等）**（近无限容量、最低单价）。

![讲义 Slide 11：2023 至 2025 Q4 工业界 KV Cache 存储层级向 CPU RAM、SSD/内存池与远端对象存储演进](assets/slides/lec26-lmcache/slide-11.jpg)

由此催生了摆在工业界面前的**两大核心系统挑战**（Slide 12）：

- **容量墙**：如何在有限的 GPU/CPU RAM 中塞入更多 KV Cache，从而支撑尽可能大的并发批大小（Max Batch Size）？
- **带宽墙**：如何以更高吞吐、更低延迟在多级外部存储与 GPU HBM 之间搬运 KV Cache？

在进入下一节的压缩与卸载方案前，可以通过下方交互模拟器定量感受单卡 GPU 显存在长上下文与高并发下是如何迅速饱和的：

<div class="interactive-widget"><div data-widget="llmsys-kv-paged"></div></div>

**动手观察建议（操作上方模拟器）**：
- **饱和边界实验（验证为何必须卸载到 CPU/SSD）**：将 `可用 KV 显存 (GB)` 设为 `32 GB`、`GQA KV Heads` 设为 `8`（对应 32 层 Llama-3-8B 结构），将 `平均序列长度 (tokens)` 从 `4096` 拖动至 `16384` 与 `32768`。观察单请求 KV 体积从 `512.0 MB` 膨胀至 `4096.0 MB`（4 GB），单卡最大并发请求数从 `64` 骤降至 `8`；若服务 380 名并发多轮用户（后文实测场景），GPU 显存缺口高达数倍乃至数十倍。
- **架构与系统乘性对比**：将 `平均序列长度` 固定在 `8192`，把 `GQA KV Heads` 从 `32`（标准 MHA）拉低至 `8`（GQA）与 `2`（强压缩/类 MLA 量级），观察单 Token KV 开销从 `512 KB/tok` 降至 `32 KB/tok`，最大并发数提升 **16×**——但即便如此，跨会话、跨请求的长期上下文仍远超单机 HBM 上限，必须依赖外部多级缓存层。

---

## 二、学术前沿：作为「AI 原生数据」的 KV Cache、CacheBlend 与 CacheGen

### 1. 范式升维：KV Cache 不是普通张量，而是 AI 原生数据

过去基础设施工程师往往将 KV Cache 视作普通的二进制缓存块；Junchen Jiang 指出，KV Cache 本质上是全新的 **AI 原生数据（AI-Native Data）**，具有三个逐级递进的系统语义（Slide 14）：

| 语义层级 | KV Cache 的本质属性 | 由此解锁的系统优化空间 |
| :--- | :--- | :--- |
| **第一层：计算态** | LLM 的**中间计算状态**（Intermediate Compute States） | 直接复用以跳过冗余 Prefill 计算、降低请求 TTFT |
| **第二层：表征态** | LLM 对输入文本的**内部语义理解**（Internal Understanding） | 无需比特级无损保存，可在**保语义前提下进行有损近似与压缩** |
| **第三层：决策态** | **直接决定下一 Token 概率分布**的关键状态 | 可被主动编辑、融合或引导（Steering），**反向提升输出准确率** |

这种范式转变引爆了学术界的研究浪潮：**2025 年关于 KV Cache 的论文数量达到 2023 年的 40 倍**。讲义（Slide 16）将现有技术按成熟度划分为两大阵营：

- **已逐步落地的存储与管理层（KV Cache Storage & Management）**：PagedAttention、PD Disaggregation（PD 分离）、CPU/Remote Offloading、Distributed Management、App-aware Management；
- **尚未大规模产品化的高阶算法优化层（Advanced KV Cache Optimizations）**：**KV Cache Compression（压缩）**、**KV Cache Blending（非前缀融合）**、Error Correction（误差修正）、Semantic Cache Reuse（语义缓存复用）、Cross-model Cache Reuse（跨模型缓存复用）、Trainable KV Cache（可训练 KV 缓存）、KV Cache for Retrieval（面向检索的 KV 缓存）、Attention Steering（注意力引导）等。

![讲义 Slide 16：KV Cache 学术研究爆发图谱——工业界与多数开源引擎仍停留在存储管理层，高阶算法优化尚未落地](assets/slides/lec26-lmcache/slide-16.jpg)

下面重点剖析其中最具代表性、且率先具备生产转化潜力的两项工作：**CacheBlend**（非前缀融合）与 **CacheGen**（在线压缩）。

---

### 2. CacheBlend：打破前缀限制的非前缀 KV 融合（ACM EuroSys 2025）

#### 为什么前缀缓存（Prefix Caching）在 RAG 场景下失效？

vLLM Automatic Prefix Caching 与 [SGLang RadixAttention](../lec21-sglang-serving/) 严格要求多个请求共享**完全相同且位置靠前的 Token 前缀**。但在检索增强生成（RAG）或代码仓库补全中，每次查询动态召回 $k$ 个知识块（如 `[Chunk 1, Chunk 2, ..., Chunk k] + [Query]`），不同查询命中的文档组合与排列顺序千变万化——即便每个文档块（Chunk）的 KV Cache 早已单独预计算并存于外部存储，它们在拼接后大多处于**非前缀位置（Non-prefix reuse）**。

如果把独立预计算的 `KV(Chunk 1)` 与 `KV(Chunk 2)` 直接拼接送入 LLM，会出现致命的数学缺陷：**Chunk 2 对 Chunk 1 的跨块交叉注意力（Cross-Attention）彻底缺失**。原因在于，独立计算 `Chunk 2` 时，它的 Key/Value 是在没有 `Chunk 1` 作为前文、且从位置索引 $0$ 开始的上下文中生成的；直接拼接后，因果注意力下三角矩阵中对应 `(Query=Chunk 2, Key=Chunk 1)` 的整个左下角子块为空白，导致模型无法在深层整合两篇文档间的关联事实。

![讲义 Slide 19：直接拼接独立 KV Cache 会丢失 Chunk 2 对 Chunk 1 的跨块交叉注意力](assets/slides/lec26-lmcache/slide-19.jpg)

#### 核心洞察：逐层选择性重算（Selective Recompute）

在「计算开销 vs. 生成质量」平面上（Slide 21），存在两个极端：
- **直接拼接 KV（Direct Reuse）**：Prefill 计算量几乎为零，但生成质量因缺失跨块注意力而大幅崩塌；
- **全量重算（Full Prefill）**：生成质量最高，但完全放弃了非前缀文档的缓存收益。

**CacheBlend**（ACM EuroSys 2025）找到了帕累托前沿上的甜点区：**在每一层仅选择极少数关键 Token 重新计算并更新其 KV 状态，其余 Token 直接复用预计算 KV**，即可高质量恢复跨块交叉注意力，为 RAG 查询带来 **2–4× 的 Prefill 加速**且不损生成质量。

<div class="formula-card">
<div class="box-label">数学机理 · CacheBlend 高偏差 Token（HKVD）筛选与计算复杂度推导</div>

设拼接后的非前缀文本总长度为 $N$（例如由多个检索 Chunk 组成），网络共有 $L$ 层。对非前缀 Chunk 中的任意 Token $i$，记独立预计算的旧 KV 为 $(K_{\text{old}, i}^{(\ell)}, V_{\text{old}, i}^{(\ell)})$，在完整前文（含前面所有 Chunk）且校正相对位置编码（RoPE）后的真实 KV 为 $(K_{\text{true}, i}^{(\ell)}, V_{\text{true}, i}^{(\ell)})$。

1. **KV 偏差度量与跨层相关性**：定义第 $\ell$ 层 Token $i$ 的 KV 偏差（KV Deviation）为：
   $$\Delta_i^{(\ell)} = \left\| K_{\text{true}, i}^{(\ell)} - K_{\text{old}, i}^{(\ell)} \right\|_2^2 + \left\| V_{\text{true}, i}^{(\ell)} - V_{\text{old}, i}^{(\ell)} \right\|_2^2$$
   实证观察表明，**绝大部分 Token 的 $\Delta_i^{(\ell)}$ 非常小，跨块信息汇聚高度集中在少数高偏差 Token（HKVD, High KV Deviation tokens）上**；更重要的是，各层之间高偏差 Token 集合具有高度重合性（层间稀疏结构稳定）。
2. **浅层探测 + 逐层稀疏重算流水线**：
   - 在首层（Layer 0 / 浅层），对非前缀 Chunk 的全部 Token 执行一次重算以获得准确偏差排名，选出 Top-$r$ 比例（典型 $r \approx 10\%\text{–}20\%$）的 Token 集合 $\mathcal{S}_1$（$|\mathcal{S}_1| = r N$）。
   - 在后续各层 $\ell \ge 1$，**仅将 $\mathcal{S}_\ell$ 中的 Token 送入 QKV 投影、跨全部 $N$ 个历史 KV 的注意力计算以及 FFN 层**，用更新后的 $(K_{\text{new}, i}^{(\ell)}, V_{\text{new}, i}^{(\ell)})$ 覆盖旧缓存，其余 $(1-r)N$ 个 Token 原样保留旧 KV（也可随层数加深进一步收缩 $|\mathcal{S}_\ell|$）。
3. **计算量缩减与 I/O 重叠**：
   - 全量 Prefill 的总计算量约为 $L \cdot C_{\text{layer}}(N)$；
   - CacheBlend 的总计算量为首层探测加上后续 $(L-1)$ 层的 $r$ 比例稀疏计算：
     $$\text{FLOPs}_{\text{Blend}} \approx C_{\text{layer}}(N) + (L - 1) \cdot r \cdot C_{\text{layer}}(N) = \left(\frac{1}{L} + \frac{L-1}{L} r\right) \text{FLOPs}_{\text{Full}}$$
   - 当 $L = 32$、$r = 0.15$ 时，总计算量降至全量预填充的 $\frac{1}{32} + \frac{31}{32} \times 0.15 \approx \mathbf{17.7\%}$（超过 **$5.6\times$** 计算压缩）。同时，从磁盘/CPU 加载第 $\ell+1$ 层 KV Cache 的 I/O 可以与第 $\ell$ 层的选择性重算异步流水线重叠，在端到端 TTFT 上实现 **2–4× 加速**。

</div>

![讲义 Slide 22：全量预填充（左）与 CacheBlend 逐层选择性重算（右）的层间计算范围对比](assets/slides/lec26-lmcache/slide-22.jpg)

#### 实测结果：更低延迟，甚至更高的响应准确率

讲义展示了 CacheBlend 在两类典型任务上的实验表现：

1. **多跳问答 RAG 加速（Slide 23）**：
   - **实验配置**：数据集 `2WikiMQA`（每次检索 Top 6 个 Chunk，每块 512 tokens，共 3,072 context tokens；采样 1.5K 条查询）；模型 `Llama-70B`；硬件 `2× NVIDIA A40`；KV Cache 初始存于磁盘（Disk）。
   - **实测对比**：
     - **KV reuse（无重算）**：TTFT 最低（$< 1\text{ s}$），但 F1 得分崩塌至约 $0.10\text{–}0.15$；
     - **Full KV recompute / Caching prefix only**：F1 约 $0.35\text{–}0.40$，但 TTFT 高达 $2.5\text{–}3.2\text{ s}$（由于文档顺序变化，仅缓存前缀几乎无法命中后续 Chunk）；
     - **CacheBlend（选择性重算）**：保持与全量重算持平的高 F1 质量，同时将 TTFT 缩短 **3×**（降至约 $1\text{ s}$ 附近）。

![讲义 Slide 23：CacheBlend 在 2WikiMQA（Llama-70B, 2×A40）上兼顾无损 F1 质量与 3× TTFT 加速](assets/slides/lec26-lmcache/slide-23.jpg)

2. **超越速度——反向提升推理准确率（Slide 24）**：
   - **实验配置**：模型 `openai-gpt-oss-20b`，代码补全基准 `repobench-p_e`（300 样本，Chunk Size = 512，Chunk Num = 5），评估指标为以全量重算为 $1.00$ 的**归一化输出编辑相似度**（Normalized Edit Similarity Score）。
   - **反直觉现象**：当重算比例 $r = 0.0$（纯拼接）时，得分降至 $0.954$；仅重算 $r = 0.05$ 即跃升至 $1.037$；$r = 0.10$ 达到 $1.055$；在 **$r = 0.20\text{–}0.30$ 处达到峰值约 $1.069$（反超全量预填充近 7%）**，而当 $r = 1.0$ 退回全量预填充时，得分回落至 $1.000$。
   - **系统机理**：这直接印证了前文「KV Cache 是可直接操控输出准确率的 AI 原生数据」——在多文件代码补全中，部分检索片段包含干扰性上下文，全量跨块注意力反而会引入注意力稀释（Attention Dilution）；而选择性重算在保留核心跨块语义连接的同时，隐式屏蔽了次要噪声 Token 间的伪关联，起到了结构化稀疏正则化的效果。

![讲义 Slide 24：CacheBlend 在 RepoBench-p_e 代码补全任务上于 20%–30% 重算比例下取得高于全量预填充的编辑相似度](assets/slides/lec26-lmcache/slide-24.jpg)

---

### 3. CacheGen：类视频编码的在线 KV Cache 压缩（ACM SIGCOMM 2024）

当 KV Cache 跨网络（如远端对象存储、跨节点 RDMA/TCP 传输）或跨 PCIe/SSD 搬运时，传输延迟可能迅速抵消跳过 Prefill 带来的计算收益。即便对 KV 张量施加常规量化（例如 FP16 → INT8/INT4），它依然是一个庞大的规整三维张量（例如 1K tokens 在大模型上仍对应约 $10^9$ 量级元素），**在低带宽链路上仍然太大、传得太慢**。

**CacheGen**（ACM SIGCOMM 2024，Yuhan Liu 等）提出了一个打破常规张量思维的核心洞察（Slide 27）：

<div class="intuition-box">
<div class="box-label">CacheGen 核心洞察 · 脱离张量形态的流式编码</div>

在 GPU 上执行矩阵乘计算时，KV Cache 必须维持规整的张量布局；但**当目标是在网络链路或存储介质上缩减体积时，完全不需要保留 KV Cache 的张量形状**——可以像视频编解码器（H.264/HEVC）压缩连续视频帧那样，把量化后的 KV Cache 编码为极其紧凑的变长二进制码流（Compact Binary Representation），到达 GPU 端再高速并行解码还原为张量。

</div>

CacheGen 的在线压缩工作流包含三个可在 GPU 上高度并行、开销远小于 LLM 推理本身的核心阶段（Slide 28）：

1. **自适应量化（Adaptive Quantization）**：量化误差对不同层（Layer）、注意力头（Head）和 Token 位置的影响并不均等（例如浅层 KV 误差会逐层放大，敏感度显著高于深层）。因此按层/头/位置敏感度实施非均匀自适应比特分配，而非一刀切量化。
2. **统计变换与差分编码（Statistical Computation / Delta Encoding）**：利用相邻 Token 在同一特征通道上数值高度相近的局部相关性（类似视频的帧间预测 P-frame），将绝对量化值转换为相对局部锚点 Token（Anchor Token）的差值（Delta）：
   $$\Delta q_t = q_t - q_{\text{anchor}}$$
   差分后的残差数值高度集中在 $0$ 附近，大幅降低符号概率分布的香农熵。
3. **GPU 并行智能算术编码（Smart Arithmetic Coding）**：按上下文块统计离散符号的经验概率分布 $P(\Delta q)$，利用算术编码将符号序列打包为接近信息论下界的紧凑比特流（`001101001110010...`）。整个流水线针对 GPU SIMD/SIMT 架构做分块并行化设计，几乎不增加端到端延迟。

<div class="formula-card">
<div class="box-label">信息论推导 · 为什么「差分变换 + 算术编码」能突破纯量化的压缩上限？</div>

设某层 KV 经 $b$-bit 均匀量化后的离散符号为随机变量 $Q \in \{0, 1, \dots, 2^b - 1\}$。若以定长张量存储，每个元素固定消耗 $b$ 比特；而根据香农信源编码定理，算术编码对独立同分布符号流可逼近其香农熵下界：

$$R_{\text{AC}}(Q) \approx H(Q) = -\sum_{v} P(Q = v) \log_2 P(Q = v) \le b$$

进一步引入以锚点为条件的差分变换 $\Delta Q_t = Q_t - Q_{\text{anchor}}$。由于相邻 Token 的隐状态向量高度相关（条件方差远小于边缘方差），由信息论条件熵性质与差分编码增益可得：

$$H(\Delta Q_t) \approx H(Q_t \mid Q_{\text{anchor}}) \ll H(Q_t) \le b$$

因此总压缩倍率由两项乘积共同贡献：

$$\text{CR}_{\text{CacheGen}} = \underbrace{\frac{b_{\text{FP16}}}{\bar{b}_{\text{quant}}}}_{\text{自适应量化倍率}} \times \underbrace{\frac{\bar{b}_{\text{quant}}}{H(\Delta Q) + \epsilon_{\text{meta}}}}_{\text{差分 + 算术熵编码倍率}}$$

其中 $\epsilon_{\text{meta}}$ 为分块概率表与锚点元数据开销。正因叠加了第二项熵编码增益，**CacheGen 在 ACM SIGCOMM'24 实测中实现了 3–10× 的 KV 体积压缩与 2–8× 的 KV 传输加速**，且对底层推理引擎的改动极小。除 CacheGen 外，学术界常用的正交压缩手段还包括权衡精度的 **Token 驱逐（Token Dropping）**、纯低比特量化与多种比特级编码方案。

</div>

![讲义 Slide 28：CacheGen 三阶段 GPU 并行 KV Cache 压缩流水线——自适应量化、差分统计变换与算术编码](assets/slides/lec26-lmcache/slide-28.jpg)

---

## 三、为什么需要 LMCache：独立服务解耦、零拷贝共享与生产实测

### 1. 进程内库（In-Process Library）的三大死结与 MP 架构解耦

尽管学术界已经涌现了 CacheGen、CacheBlend、误差修正、语义复用等大量高阶优化，但工业界与绝大多数开源项目迟迟未能落地。根源在于：**此前几乎所有 KV Cache 工具都以「库（Library）」的形式直接运行在 vLLM / SGLang 推理引擎进程内部**（Slide 32），带来三个难以调和的工程痛点：

1. **直接干扰推理关键路径**：KV Cache 的卸载、压缩、网络收发与元数据管理与推理主循环共享进程资源（Python GIL、CPU 核、事件循环与显存分配器），造成显著的延迟抖动与 Decode 吞吐下降；
2. **推理引擎极难二次开发（Hard to hack）**：现代推理引擎代码库庞大且强耦合调度、算子与并行通信，研究团队与存储厂商很难在引擎内部安全植入复杂缓存逻辑；
3. **暴露接口极度受限**：引擎内置接口通常仅支持最基础的同步前缀查找/存取，无法承载压缩变换、非前缀融合、跨实例共享等高阶语义。

**LMCache** 给出的架构解法是**控制与存储解耦**（Slide 33）：将 KV Cache 管理从各个 vLLM/SGLang 进程中彻底剥离，运行为一个独立的 **LMCache MP Process（多进程独立 KV 缓存管理服务）**。推理引擎进程只需专注执行高效计算；研究算法、存储厂商后端与上层推理编排器则统一对接到 LMCache 独立服务层，实现多推理实例共享与异步卸载。

![讲义 Slide 33：LMCache 将 KV Cache 管理从推理引擎进程内剥离为独立的 LMCache MP Process 服务](assets/slides/lec26-lmcache/slide-33.jpg)

### 2. 零拷贝 CPU 内存池共享（Zero-Copy CPU Sharing）

独立进程架构带来的最立竿见影的底层收益之一，是**跨推理实例的零拷贝 CPU 共享**（Slide 36，Courtesy Yihua Cheng）。当同一节点上的推理实例 A（GPU A）产出的 KV Cache 需要被实例 B（GPU B）复用（例如多副本 DP 负载均衡或 PD 分离同机部署）时，三种架构的数据路径与内存拷贝次数截然不同：

| 共享方案 | 完整数据传输路径 | 必要 PCIe 传输 | 额外拷贝次数 | 带宽与延迟瓶颈 |
| :--- | :--- | :---: | :---: | :--- |
| **经由远端 KV 池** | `GPU A → Local CPU A → Remote pool → Local CPU B → GPU B` | 2 次 | **2 Extra copies** | 两次跨网络/远端中转，内存带宽放大 $2\times$ 以上 |
| **进程内本地直传** | `GPU A → Local CPU A → Local CPU B → GPU B` | 2 次 | **1 Extra copy** | 进程虚拟地址空间隔离，被迫执行 CPU-to-CPU 跨进程拷贝 |
| **LMCache MP 共享池** | `GPU A → LMCache MP CPU Pool → GPU B` | 2 次 | **0 Extra copies** | 多 vLLM 进程直接映射统一共享内存池，达到物理下界 |

![讲义 Slide 36：LMCache MP 共享 CPU 内存池消除跨进程与远端中转的额外拷贝，实现零拷贝跨实例共享](assets/slides/lec26-lmcache/slide-36.jpg)

### 3. 生产级基准实测：DP-EP 集群与单卡 CPU+Disk 卸载

讲义给出了两组在 AMD MI300 / MI300X 硬件上的多轮对话实测基准（Slides 37–38，Courtesy Shaoting Feng），将 **LMCache** 与传统的 **进程内卸载（In-Process Offload）** 进行了端到端对比。

#### 基准一：大规模 MoE 的 DP-EP 分布式服务

- **模型**：`Qwen3-235B-A22B-Instruct-2507-FP8`
- **负载**：380 并发用户多轮对话，单用户活跃 KV Cache 约 `0.4 GB`（总活跃工作集 $\approx 380 \times 0.4 = 152\text{ GB}$）
- **硬件与并行配置**：`DP = 4, EP = 4`，单机 `4× MI300` 节点

| 评估指标 | 统计口径 | LMCache | In-Process Offload | 性能提升 |
| :--- | :--- | :---: | :---: | :---: |
| **TTFT（首字延迟）** | Mean | **0.33 s** | 0.80 s | **2.4× 更快** |
| **TTFT（首字延迟）** | p99 | **0.52 s** | 1.58 s | **3.04× 更快** |
| **Decoding Speed（解码速度）** | Mean | **14.93 Tok/s** | 6.56 Tok/s | **2.27× 更高** |
| **Decoding Speed（解码速度）** | p99 | **17.4 Tok/s** | 12.6 Tok/s | **1.38× 更高** |

#### 基准二：单卡 CPU + Disk 多级卸载

- **模型**：`meta-llama/Llama-3.1-70B-Instruct`
- **负载**：19 并发用户多轮对话，单用户活跃 KV Cache 约 `1.6 GB`（总活跃工作集 $\approx 19 \times 1.6 = 30.4\text{ GB}$）
- **硬件与配置**：单卡 `1× MI300X GPU`，LMCache 开启 Disk Offloading vs. In-Process CPU Offload

| 评估指标 | 统计口径 | LMCache（CPU+Disk） | In-Process CPU Offload | 性能提升 |
| :--- | :--- | :---: | :---: | :---: |
| **TTFT（首字延迟）** | Mean | **0.15 s** | 1.63 s | **10.8× 更快** |
| **TTFT（首字延迟）** | p99 | **0.24 s** | 1.85 s | **7.71× 更快** |
| **Decoding Speed（解码速度）** | Mean | **25.59 Tok/s** | 11.64 Tok/s | **2.19× 更高** |
| **Decoding Speed（解码速度）** | p99 | **26.82 Tok/s** | 21.26 Tok/s | **1.26× 更高** |

<div class="intuition-box">
<div class="box-label">关键工程洞察 · 为什么 LMCache 不仅降 TTFT，还把 Decode 速度拉高 2.2× 以上？</div>

直觉上，KV 缓存复用似乎只影响 Prefill 阶段的 TTFT，但上述两组实测中 **Mean Decode Speed 均实现了 2.19×–2.27× 的翻倍跃升**。物理根因有二：
1. **消除主循环阻塞**：进程内卸载在同步或半异步搬运 GB 级 KV 张量时，会抢占推理引擎 Worker 的 CPU 线程、PCIe 队列与 CUDA Stream，直接拖慢连续批处理的每步迭代（ITL / TPOT）；而 LMCache MP 独立进程将内存管理与磁盘 I/O 彻底移出引擎主线程。
2. **减少 Prefill 抢占与跨 DP 冗余重算**：在 DP=4 场景下，共享 CPU 池让任意 DP 副本都能零拷贝命中其他副本生成的历史 KV；在单卡 70B 场景下，开启 Disk Offloading 避免了 CPU 内存容量不足导致的 KV 驱逐与高频全量重算，大幅降低了长 Prefill 对同批次 Decode 请求的排队干扰。

</div>

### 4. 开源事实标准、产业生态与面向科研的插件化架构

截至 2026 年初，LMCache 已成为事实上的开源 KV Cache 标准层（Slides 34–35），完整打通了 AI 基础设施上下游五个生态环：

| 生态维度 | 已集成 / 合作的主要项目与厂商（讲义 Slide 34–35） |
| :--- | :--- |
| **主流推理引擎** | **vLLM**、**SGLang**、**TensorRT-LLM** |
| **主流推理编排器** | **llm-d**（Red Hat）、**NVIDIA Dynamo**、**vLLM Production Stack**、**KServe** |
| **GPU / 算力芯片厂商** | **NVIDIA**、**AMD**、**Ascend（华为昇腾）** |
| **存储与内存厂商** | **Samsung**、**Dell**、**DDN**、**Redis**、**WEKA**、**IBM Storage**、**Valkey** 等 |
| **推理云与服务商** | **Google Cloud**、**AWS**、**BentoML**、**CoreWeave**、**Cohere** 等 |
| **活跃开源贡献者**（仅 2026 年 1–2 月） | Tencent、AWS、Samsung、IBM、WEKA、NVIDIA、AMD、Intel、Netflix、WorldFlow AI、XCENA、Valkey、Moreh、Novita、Mooncake、DaoCloud |

为了让学术界的新思想不再困于「魔改推理引擎」的泥潭，LMCache 进一步设计了**数据面（KV Cache Tensors）与控制面（Control/Config Messages）解耦的插件化研究扩展接口**（Slide 40）：

- **引擎连接与自定义注意力**：通过控制面接入 **Custom Attention Backend**（自定义注意力后端），支撑非标准注意力掩码或位置重校准逻辑；
- **多点压缩插件（Compression Plugins）**：支持三处挂载点——① 推理引擎与 LMCache 之间的 GPU 在线压缩插件；② LMCache 与远端存储之间的链路压缩插件；③ 直接对接远端存储执行异步后台压紧的 **Offline Compression Plugins**；
- **KV 变换与高阶优化插件（KV Cache Optimization Plugins）**：内置基于 vLLM / SGLang / HuggingFace 的 **Transformation Engine**，研究人员只需编写 Hook 即可插入 **Blending（融合）、Translation（跨模型翻译）、Training（可训练 KV）** 等逻辑；
- **可观测性与编排逻辑插件**：开放 **Observability Plugins**（监控采集）与 **Orchestration Logic Plugins**（自定义驱逐策略 Eviction Policy、语义匹配 Semantic Matching 等）；
- **异构存储插件（Storage Plugins）**：底层原生抽象 CPU、SSD、RDMA，并通过插件机制（如 **NVIDIA NIXL**）对接各类远端对象/分布式存储的 `Get/Put KV cache` 原语。

![讲义 Slide 40：LMCache 面向科研与生产的可扩展插件化架构（数据面张量流与控制面钩子解耦）](assets/slides/lec26-lmcache/slide-40.jpg)

---

## 四、系统反思与产业前瞻：新分层架构、ML×Systems 融合与开源拐点

### 1. 从 2023 到 2026：AI 推理系统的「经典计算机分层」

回溯三年演进历程（Slide 43），一个关键的认知反转清晰可见：
- **2023 年 1 月**：团队启动 KV Cache 压缩与存储研究；
- **2024 年初**：工业界普遍认为没必要把 KV Cache 存出 GPU，甚至连系统领域权威 Ion Stoica 在 2024 年 2 月也曾质疑：*「GPU 显存难道不够存所有活跃的 KV Cache 吗？」*（*"Isn't GPU RAM enough to store all active KV caches?"*）；
- **2024 年 4 月**：团队开源首个 KV Cache 库 **LMCache**（初衷仅仅是方便工业界试用实验室算法）；
- **2024 年末**：规模化落地时发现通用调度框架 Ray 与原生 Kubernetes 均无法适配 vLLM + 分布式 KV Cache 的状态感知路由需求；
- **2025 年 1 月**：发布首个基于 Kubernetes 的开源生产级推理编排器 **vLLM Production Stack**，随后被 Red Hat `llm-d` 与 NVIDIA `Dynamo` 工程团队用作性能基线参考。

至此，2023 年极其扁平的「用户 → HuggingFace Transformer」单层调用，已经在 2026 年演化出与**经典计算机体系结构**逐层同构的五层抽象（Slide 44），自上而下呈现从「高表达力但较慢（Expressive but slow）」向「高度特化且极快（Specialized but fast）」的梯度：

| 抽象分层角色 | 经典计算机体系结构 | 2026 LLM 推理系统栈 | 核心职责 |
| :--- | :--- | :--- | :--- |
| **高层程序（用户意图）** | User-space program | **Agent + LLM** | 编排复杂任务流与工具调用 |
| **接口边界（IR Boundary）** | System calls（系统调用） | **OpenAI API** | 应用与推理后端之间的契约 |
| **调度器（资源仲裁）** | Process scheduling（进程调度） | **Inference orchestrator**（vLLM Production Stack / llm-d / Dynamo） | 路由、扩缩容、KV 亲和调度 |
| **数据存储层（状态与内存）** | File system（文件系统） | **AI-native data store（LMCache）** | 跨层 KV 持久化、压缩、共享与变换 |
| **窄腰（Narrow Waist）** | Instruction set（x86 ISA） | **Tokens, KV cache, LLM** | 衔接软硬件优化的最小稳定抽象 |
| **底层处理器（执行基底）** | Processors（CPU/GPU） | **Inference engine（vLLM, SGLang）** | 极致吞吐的张量算子与批处理执行 |

![讲义 Slide 44：2026 LLM 推理系统栈与经典计算机分层架构的逐层对应关系](assets/slides/lec26-lmcache/slide-44.jpg)

### 2. 架构警钟：OpenAI API 会成为下一个僵化的「IPv4」吗？

在这套新分层中，一个隐蔽的系统瓶颈正在固化（Slides 45–46）：除了极少数全栈巨头外，绝大多数公司要么只做上层应用、要么只做底层推理服务。**OpenAI API 已经成为应用与推理后端之间事实上的「IP 层」**（GPT、Claude、Gemini、Fireworks、Together 等全线兼容）。

这一现状带来了与互联网 **IPv4 僵化（Ossification）** 高度相似的结构性危机：
- **语义黑盒**：在标准 OpenAI API 边界上，推理后端只能看到裸的输入/输出 Token 流，完全不知道应用层意图——例如哪些上下文片段将在后续请求中高频复用、哪些输出是一次性的永远不会被再次引用；
- **单边演进失败**：应用开发者极度看重在不同推理提供商之间一键切换的可移植性，因此抵制任何厂商私有扩展。讲义给出了一个鲜活例证：**Anthropic 曾尝试引入用户自定义缓存生存时间（Cache TTL）接口，但在一年后被迫回滚**。就像 IPv4 向 IPv6 迁移耗时数十年，网络层本身期待已久的诸多创新最终未能规模化落地一样，接口僵化正威胁着大量依赖应用提示的 KV Cache 研究成果的转化。

打破这一僵局仅存在**三种可能路径**（Slide 46）：
1. 所有主流推理后端达成行业标准共识，共同支持新扩展接口；
2. 应用侧自身遇到足够强烈的性能或成本痛点，主动驱动接口迁徙；
3. **系统的「窄腰（Narrow waist）」整体上移**——例如绝大多数应用收敛构建在某种统一开源 Agent 运行时（如 OpenClaw）之上，由上层统一承载上下文状态与缓存原语。

### 3. ML 与 Systems 的新型融合

过去十余年，传统 **MLSys** 遵循两条默认铁律，如今已被 LLM 时代双双打破（Slides 47–48）：

| 传统 MLSys 隐含假设 | LLM 时代的范式逆转 | 系统研究的新机遇与边界 |
| :--- | :--- | :--- |
| **假设 #1：严禁有损优化**（系统必须数学等价地忠实执行 ML 算法，不得改变输出） | **工业界已接受非确定性与轻微输出波动**（如 ChatGPT 对同一问题本就会采样出不同回答） | 释放有损 KV 压缩、语义级缓存复用、动态模型路由等空间；**关键前提（Caveat）**：不适用于严格事实查询（Factual queries）或严格格式敏感查询（Format-sensitive queries） |
| **假设 #2：ML 架构迭代太快**（为单一模型特化系统架构风险太高） | **Transformer 与 Attention 正在成为新一代「MapReduce」**，创新持续涌现但大多收敛在同一核心框架内 | 针对注意力与 KV Cache 的深度软硬协同具备长期复利；需理性审视「更强新模型是否会让局部技巧过时」的反方质疑 |

面向系统方向的研究生，讲者给出了一条非常具体的建议：**凡是希望深耕 LLM 基础设施的系统学生，至少应当彻底吃透一种主流 ML 模型架构的数学与计算细节**，而非将其视为黑盒张量图。

### 4. 「开源游戏」正在迎来历史拐点

讲座最后抛出了关于开源生态与开源商业模式的冷静审视（Slides 49–50）：

1. **开源权重模型 vs. 闭源模型（Slide 49）**：
   - **支撑开源追赶的力量**：高质量开源权重模型及其大部分训练配方已经进入公共领域；出于数据主权与供应链安全考量，**主权 AI（Sovereign AI）** 提供商更倾向押注开源生态而非商业闭源锁定。
   - **逆风阻力**：多家曾经拥抱开源的模型厂商已开始撤回或收紧开源政策；全球地缘政治正转向**技术孤立主义（Technology isolationism）**。
2. **「开源商业模式」为何可能不再奏效？（Slide 50）**：
   过去十年，大量基础软件独角兽遵循「先做现象级开源项目，再卖企业版/云托管」的路径，其成立依赖两条商业前提，但两者正在被 **AI Coding** 迅速瓦解：
   - **旧前提 #1「大型项目功能难以复刻，抄袭门槛高」** → 如今 AI 编程让功能复刻成本趋近于零（讲者举例：甚至有人在不了解内部细节的情况下，直接用 Vibe Coding 复现了一个 C 语言版本的 LMCache）；
   - **旧前提 #2「企业自研（Build）比采购（Buy）贵，因此愿意付费」** → 当下计算机专业毕业生供给过剩，工程师团队往往有强烈动机借助 AI Coding 自行魔改和定制开源项目以证明自身价值，进一步挤压商业化变现空间。

---

## 五、工程自测与深度推导

<details class="problem-details">
<summary>自测题 1：对比 Llama-3.1-70B（GQA）与 DeepSeek-R1（MLA）的每 Token KV 占用，并估算在 1× MI300X 基准下从 SSD 加载单用户 1.6 GB KV 所需带宽</summary>
<div class="details-body">

1. **Llama-3.1-70B（FP16/BF16）每 Token KV 计算**：
   Llama-3.1-70B 共有 $L = 80$ 层、采用 8:1 GQA（$n_{\text{kv}} = 8$）、单头维度 $d_h = 128$、$b = 2\text{ B}$：
   $$M_{\text{KV/tok}}^{\text{Llama70B}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot b = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\text{ bytes} = 320\text{ KiB/tok}$$
   对比前文验算的 DeepSeek-R1 MLA（$68.625\text{ KiB/tok}$），尽管 R1 总参数量高达 671B（近 10 倍于 Llama-70B），其单 Token KV 体积反而是 Llama-70B 的 **$1 / 4.66$**。
2. **反推基准二的单用户上下文长度**：
   在 Slide 38 基准中，Llama-3.1-70B 每位用户拥有约 $1.6\text{ GB} \approx 1.6 \times 1024^2\text{ KiB}$ KV Cache，对应上下文长度约：
   $$N \approx \frac{1.6 \times 1{,}048{,}576\text{ KiB}}{320\text{ KiB/tok}} \approx 5{,}243\text{ tokens}$$
3. **I/O 带宽边界检验**：
   基准二中 LMCache 的平均 TTFT 仅为 $0.15\text{ s}$。若每次都必须从单块普通 NVMe SSD（顺序读约 $5\text{–}7\text{ GB/s}$）冷读全部 $1.6\text{ GB}$，仅磁盘读就需要 $1.6 / 7 \approx 0.23\text{ s}$。能够压到 $0.15\text{ s}$ 说明：① 多级缓存中热用户命中 **CPU DRAM 池**（PCIe Gen5 x16 有效带宽约 $50\text{–}55\text{ GB/s}$，加载 $1.6\text{ GB}$ 仅需约 $30\text{ ms}$）；② 温/冷用户从 NVMe SSD 异步预取并与层计算重叠；③ 相比之下，进程内 CPU 卸载在 19 用户（共 $30.4\text{ GB}$ 活跃集）超出限定内存预算或受阻于主循环竞争时退化至重算/串行拷贝，导致 TTFT 飙升至 $1.63\text{ s}$。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：在 CacheBlend 合并两个独立预计算的 Chunk 时，为什么不能只做 HKVD 重算而不处理位置编码（RoPE）？</summary>
<div class="details-body">

独立预计算 `Chunk 1`（长度 $L_1$）与 `Chunk 2`（长度 $L_2$）时，两段文本的 Key 向量均默认从位置 $0$ 开始施加旋转位置编码（RoPE）：
- `Chunk 1` 的 Key 携带位置索引 $0, 1, \dots, L_1 - 1$；
- `Chunk 2` 的预计算 Key 携带的也是位置索引 $0, 1, \dots, L_2 - 1$，而非拼接后的真实位置 $L_1, L_1 + 1, \dots, L_1 + L_2 - 1$。

如果直接拼接，会导致两个严重冲突：① 位置索引重叠，后续 Query 无法区分哪个 Chunk 在前、哪个在后；② `Chunk 2` 与 `Chunk 1` 的相对距离 $p_j - p_i$ 失真。利用 RoPE 的线性旋转可叠加性（$R(\theta, p + \Delta p) = R(\theta, \Delta p) R(\theta, p)$），系统在加载复用 Key 时必须先对 `Chunk 2` 的未重算 Key 执行一次轻量级**位置偏移旋转**（移位 $\Delta p = L_1$，或缓存 RoPE 前的 Pre-RoPE Key 在加载时动态施加 RoPE），再结合 CacheBlend 对少数 HKVD Token 执行跨块重算，才能在数值上正确恢复拼接后的注意力分布。

</div>
</details>

<details class="problem-details">
<summary>自测题 3：横向对比 PagedAttention（L20）、RadixAttention（L21）、LMCache（L26）与 Mooncake（L28），它们在 KV Cache 栈中分别解决什么问题？</summary>
<div class="details-body">

| 系统 / 机制 | 所在层次 | 主要存储介质 | 复用语义 | 核心解决的瓶颈 |
| :--- | :--- | :--- | :--- | :--- |
| **PagedAttention（[L20](../lec20-pagedattention/)）** | 推理引擎内核 | 单机 GPU HBM | 块级写时复制（CoW） | 消除连续预分配导致的 60%–80% 显存内外碎片 |
| **RadixAttention（[L21](../lec21-sglang-serving/)）** | 推理引擎调度器 | 单机 GPU HBM（可扩展至主机内存） | **严格前缀匹配**（基数树 LRU） | 自动跨请求共享多轮对话、System Prompt 与树状采样前缀 |
| **LMCache（本讲）** | 独立 AI 原生数据存储层（MP Process） | GPU → CPU 共享池 → NVMe SSD → 远端对象存储 | 前缀复用 + **非前缀融合（CacheBlend）** + **流式压缩（CacheGen）** | 打破单机 HBM 容量墙，消除跨实例拷贝，为高阶 KV 算法提供插件化底座 |
| **Mooncake（[L28](../lec28-mooncake-ktransformers/)）** | 集群级分离式服务架构 | 跨节点分布式 DRAM/SSD 池 + RDMA | 以 KV Cache 为中心的全局调度 | PD 分离下的集群级 KV 池化、过载预测拒绝与高吞吐跨机传输 |

四者并非互斥替代，而是纵向互补：生产部署中通常以 vLLM/SGLang 负责底层 PagedAttention 与单卡计算，挂载 LMCache 独立服务（并可对接 Mooncake / NIXL 传输后端）实现跨节点、多级介质、带压缩与融合能力的全局 AI 内存层。

</div>
</details>

<div class="takeaway">

**全讲核心结论**：KV Cache 已从注意力机制的副产品演进为独立于计算引擎之外的 **AI 原生内存抽象**。单卡日产 15 TB 的体量与 1.06% 的极低存储回本线决定了「多级外部存储 + 高效复用」的必然性；**CacheBlend**（2–4× 加速且可反向提准）与 **CacheGen**（3–10× 压缩、2–8× 传输加速）展示了将 KV Cache 视作语义数据而非死板张量的巨大红利；**LMCache** 通过独立 MP 进程、零拷贝共享池与插件化接口把前沿研究带入生产（DP-EP 基准 TTFT 降 2.4×、CPU+Disk 基准 TTFT 降 10.8× 且 Decode 翻倍）。延伸阅读请衔接 [Lecture 24 · Prefill-Decode 分离架构](../lec24-disaggregated-pd/) 与 [Lecture 28 · Mooncake 与 KTransformers](../lec28-mooncake-ktransformers/)。

</div>
