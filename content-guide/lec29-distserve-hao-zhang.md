<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 推理服务与连续批处理</div>
    <p>厘清 Serving 与 Inference 的系统边界，从 Transformer 算子张量形状推导 Prefill/Decode 算术强度分歧，步进拆解 Continuous Batching 与选择性批处理机制。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · Goodput 指标与共置三大痛点</div>
    <p>基于 TTFT 与 TPOT 双 SLO 打破「高吞吐即高体验」误区，定量剖析共置架构下的双向阶段干扰、GPU 过度配置与并行策略强耦合问题。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · DistServe 放置算法与源码增量</div>
    <p>建立 $X\text{P}Y\text{D}$ 优化框架与高/低跨节点带宽集群放置求解，验算 175B 模型 KV 传输开销，精读相对 vLLM 的双引擎调度与异步块迁移源码。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 产业采纳史与前沿分离生态</div>
    <p>复盘 2023–2025 分离架构从学术界走向工业界默认底座的演进脉络，解析 LMCache/CacheGen、DeepSeek-V3 异构 MoE 并行与 NVIDIA Dynamo。</p>
  </div>
</div>

本讲源自加州大学圣地亚哥分校（UCSD）助理教授 **Hao Zhang** 的特邀课程 *Disaggregating Prefill and Decode for Goodput-Optimized LLM Serving*（对应 OSDI 2024 论文 **DistServe**）。课程以「批处理提升吞吐 → SLO 暴露共置干扰 → 分离架构优化 Goodput → 大规模工业演进」为主线，完整串联了现代大模型推理服务栈的关键跃迁。前置单机分页显存管理参见 [Lecture 20 · PagedAttention 与 vLLM](../lec20-pagedattention/)；同主题跨团队对比与源码扩展参见 [Lecture 24 · Prefill-Decode 分离架构](../lec24-disaggregated-pd/)；延伸的分布式 KV 缓存与异构内存池架构参见 [Lecture 26 · LMCache](../lec26-lmcache/) 与 [Lecture 28 · Mooncake 与 KTransformers](../lec28-mooncake-ktransformers/)。

---

## 一、LLM 推理服务基础：从自回归生成到高并发 Serving

### 1. 自回归推理流程与两阶段执行特征

在生产环境中，大语言模型支撑对话交互（Chatting）与业务运营（BizOps）等海量在线服务，其底层运行于大规模 GPU 集群之上（Slide 3）。单条请求的生成遵循标准的**自回归解码**（Autoregressive Decoding）流程（Slides 5–6）：输入提示词（例如 `"Artificial Intelligence is"`）依次流经 Layer $1 \dots N$ 后预测出第一个新 Token（`"the"`），随后将该 Token 拼接回序列继续生成下一个 Token（`"future"`），循环往复直至满足以下两个终止条件之一：

- 序列长度达到预设上限（例如 `2048 tokens`）；
- 生成特定的结束符（例如 `<|end of sequence|>`）。

从系统执行视角看，这一过程被严格切分为两个物理特性截然不同的阶段，并由 **KV Cache** 衔接（前序讲座由 Woosuk Kwon 讲授，详见 [Lecture 20](../lec20-pagedattention/)）：

1. **Prefill 阶段（预填充，第 $0$ 步迭代）**：一次性并行处理全部输入 Prompt Token，构建各层的 Key/Value 缓存并产出首个输出 Token；
2. **Decode 阶段（解码，第 $1, 2, \dots$ 步迭代）**：每步仅输入上一迭代生成的单个 Token，复读历史 KV Cache 计算注意力并追加新的 KV 条目，避免对前缀做重复计算。

### 2. Serving 与 Inference 的目标分化

讲义（Slides 7–8）明确区分了**离线推理**（Inference）与**在线服务**（Serving）的优化目标：

| 对比维度 | Inference（离线/单点推理） | Serving（在线多租户服务） |
| :--- | :--- | :--- |
| **流量形态** | 少量请求、低并发、离线批处理或单用户调用 | 海量并发请求、持续到达的在线流量 |
| **核心批大小** | $b \to 1$（极小批量） | **大批量**（large $b$） |
| **首要优化指标** | 极致单请求**延迟**（Latency） | 最低**单次查询美元成本**（cost-per-query） |

对于高并发 LLM Serving，降低美元成本在原始吞吐视角下等价于一连串递进目标（Slide 8）：

$$\min\ \text{\$ cost} \iff \max\ \text{Throughput} \iff \min\ \#\text{GPU used} \iff \max\ \text{GPU utilization}$$

正因如此，早期主流推理系统——包括 **vLLM**、**HuggingFace TGI**、**DeepSpeed MII** 与 **NVIDIA TensorRT-LLM**——均以**原始吞吐量**（Throughput）为核心竞逐指标（Slide 4）。例如 vLLM 基准数据显示，在 ShareGPT 流量分布下，单输出补全吞吐较 HuggingFace Transformers 提升 **`14×–24×`**（LLaMA-13B A100-40GB 上 HF 仅 `6.4 req/min`、TGI 为 `61.8 req/min`；LLaMA-7B A10G 上 HF 为 `8.3 req/min`、TGI 为 `50.4 req/min`），较 TGI 最高提升 **`3.5×`**（平均 `2.2×–2.5×`）。

![讲义 Slide 4：早期 LLM 推理框架（vLLM、TGI、DeepSpeed MII、NVIDIA）均以最大化原始吞吐量为首要目标](assets/slides/lec29-distserve-hao-zhang/slide-04.jpg)

### 3. Transformer 算子维度画像与批大小 $b$ 的 Roofline 推导

要理解为什么**批大小 $b$** 是 Serving 系统的胜负手，必须回到现代 Transformer 单层的张量维度与计算/访存/通信特征（Slides 9–11）：

- **注意力子层**：输入激活经 `RMSNorm` 输出 `(b, s, h)`；分别与权重 $W_Q, W_K, W_V \in \mathbb{R}^{(h, n, d)}$ 相乘得到 $Q, K, V \in \mathbb{R}^{(b, s, n, d)}$（其中 $h = n \cdot d$，$n$ 为头数，$d$ 为单头维度）；注意力得分矩阵 $\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)$ 形状为 `(b, n, s, s)`；乘以 $V$ 得到 `(b, s, n, d)`，再经输出投影 $W_{\text{Output}} \in \mathbb{R}^{(h, h)}$ 还原为 `(b, s, h)`；
- **FFN 子层（SwiGLU）**：经第二次 `RMSNorm` 后，激活 `(b, s, h)` 并行乘以 $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{(h, i)}$（$i$ 为中间维度）得到两个 `(b, s, i)` 张量，经 `SwiGLU` 逐元素融合后再乘以 $W_{\text{down}} \in \mathbb{R}^{(i, h)}$ 输出 `(b, s, h)`。

![讲义 Slide 10：Transformer 单层各算子张量形状与 Prefill/Decode 的计算、显存及通信特征](assets/slides/lec29-distserve-hao-zhang/slide-10.jpg)

由此得到推理三大硬件维度的核心差异：
- **计算（Compute）**：Prefill 阶段 $s$ 较大，由注意力矩阵乘与大型 **GEMM** 主导（几乎与训练前向一致）；Decode 阶段每步 $s = 1$，线性层 GEMM 退化为 **GEMV**（矩阵-向量乘）；
- **显存（Memory）**：新增随并发批大小 $b$ 与序列长度持续增长的 **KV Cache**；
- **通信（Communication）**：张量并行/流水线并行通信模式与训练前向基本一致。

<div class="formula-card">
<div class="box-label">核心推导 · 批大小 $b$ 如何改写线性层与注意力的算术强度（Roofline 边界）</div>

以标准线性层 $Y = XW$ 为例，其中 $X \in \mathbb{R}^{(b \cdot s) \times h}$、权重 $W \in \mathbb{R}^{h \times k}$，采用 FP16/BF16 存储（每元素占 $2$ 字节）。记有效 Token 总数为 $T = b \cdot s$：

1. **浮点计算量（FLOPs）**：每个输出元素需 $h$ 次乘加（$2h$ FLOPs），总计算量为：
   $$\mathrm{FLOPs}_{\text{linear}} = 2 \cdot T \cdot h \cdot k$$
2. **HBM 访存字节数（Bytes）**：读取输入 $X$（$2Th$）、读取权重 $W$（$2hk$）、写回输出 $Y$（$2Tk$）：
   $$\mathrm{Bytes}_{\text{linear}} = 2(Th + hk + Tk)$$
3. **算术强度（Arithmetic Intensity）**：分子分母同除以 $2Thk$，得到精确闭式解：
   $$\mathrm{AI}_{\text{linear}}(b, s) = \frac{Thk}{Th + hk + Tk} = \frac{1}{\frac{1}{k} + \frac{1}{b \cdot s} + \frac{1}{h}} \quad (\text{FLOP/Byte})$$

对比 **NVIDIA A100 SXM**（FP16 峰值 $312\text{ TFLOPS}$、HBM2e 带宽 $2.0\text{ TB/s}$，拐点 $\mathrm{AI}^*_{\text{A100}} \approx 156\text{ FLOP/Byte}$）与 **H100 SXM**（BF16 峰值 $989\text{ TFLOPS}$、HBM3 带宽 $3.35\text{ TB/s}$，拐点 $\mathrm{AI}^*_{\text{H100}} \approx 295\text{ FLOP/Byte}$）：

- **Prefill 阶段（$s \gg 1$）**：即使 $b = 1$、$s = 1024$、$h = k = 4096$，也有 $\mathrm{AI} = \frac{1}{1/4096 + 1/1024 + 1/4096} \approx \mathbf{683\text{ FLOP/Byte}} \gg \mathrm{AI}^*$，单条请求即彻底处于**计算受限区**（Compute-bound）；
- **Decode 阶段（$s = 1$）**：当 $b = 1$ 时，$h, k \gg 1$ 使得分母被 $\frac{1}{b} = 1$ 主导，$\mathrm{AI} \approx \mathbf{1\text{ FLOP/Byte}}$，算力利用率不足 $0.7\%$！只有将批大小 $b$ 拉高到接近硬件拐点（$b \gtrsim 156\text{–}300$），线性层才能脱离带宽墙；即便如此，Decode 阶段自注意力算子每步读取全部历史 KV Cache 仅做一次点积，MHA 下其自身算术强度恒定锁死在 $\approx 1\text{ FLOP/Byte}$（GQA 组大小为 $g$ 时为 $\approx g\text{ FLOP/Byte}$），永远强受限于显存带宽。

</div>

把批大小 $b$ 做大立即暴露了三大系统瓶颈（Slide 12）：
1. **Prefill 变长拼批难题**：不同请求的 Prompt 长度差异悬殊，直接补零（Padding）会浪费大量无效计算；
2. **Decode 未知输出长度难题**：不同请求生成的 Token 数量在启动前完全未知且差异极大；
3. **KV Cache 显存膨胀难题**：KV Cache 总容量随 $b$ 线性膨胀，极易成为限制最大并发批大小的硬天花板——其显存碎片解法正是 **PagedAttention**（见 [Lecture 20](../lec20-pagedattention/)）。

---

## 二、Continuous Batching：迭代级调度的机理与批处理拆解

### 1. 静态批处理（Static Batching）的算力空洞

在传统的请求级静态批处理（Static Batching）中，调度器一次取 $B$ 条请求打包送入 GPU，必须等待批次内**最后一条请求**生成 `<EOS>` 才统一返回并开启下一批（Slides 14–15）。如图所示，当 $S_1, S_2, S_3, S_4$ 分别在 $T_5, T_6, T_7, T_8$ 结束时，先结束的槽位在后续迭代步被迫空转，导致三大系统缺陷：

- 请求在不同迭代步完成，长尾请求拖累整个批次；
- 产生大量**空闲 GPU 周期**（Idle GPU cycles）；
- 队列中的新请求无法立即启动，排队延迟剧增。

![讲义 Slide 15：静态批处理下早结束请求留下的算力空洞与新请求阻塞](assets/slides/lec29-distserve-hao-zhang/slide-15.jpg)

### 2. Continuous Batching 逐迭代步进推演

**Orca**（OSDI 2022）提出的 **Continuous Batching**（连续批处理，亦称迭代级调度 Iteration-level Scheduling）将调度粒度从「请求级」下沉到「单次前向迭代级」：每完成一次前向迭代，立即弹出生成 `<EOS>` 的已完成请求，并立刻从 CPU 等待队列中补入新请求填满空槽（Slide 16）。图中 $S_3$ 在 $T_5$ 完成后，$T_6$ 立即塞入 $S_5$；$S_1$ 在 $T_6$ 完成后，$T_7$ 立即塞入 $S_6$；$S_4$ 在 $T_7$ 完成后，$T_8$ 立即塞入 $S_7$。

![讲义 Slide 16：Continuous Batching 在单次迭代边界即时弹出已完成请求并插入新请求](assets/slides/lec29-distserve-hao-zhang/slide-16.jpg)

下表完整还原讲义 Slides 17–27 中「最大批大小 `Max serving batch size = 3`」的逐迭代执行轨迹：

| 执行阶段 | CPU Request Pool（等待队列） | GPU Execution Engine（活跃批次，上限 3） | 关键调度动作与本轮产出 |
| :--- | :--- | :--- | :--- |
| **初始到达**（Slide 17） | `R1: optimizing ML systems`<br>`R2: LLM serving is` | （空） | 收到两条新请求 `R1`、`R2`，准备进入引擎 |
| **Iteration 1**（Slides 18–21） | 新到达 `R3: A man` | `R1`（Prefill，4 tokens）<br>`R2`（Prefill，3 tokens） | 完成 `R1`、`R2` 的 Prefill，分别产出 `"requires"` 与 `"critical."`；传统批处理此时无法插入 `R3` |
| **Iteration 2**（Slides 23–26） | 新到达 `R4: A dog is`、`R5: How are` | `R1`（Decode `"requires"` $\to$ `"ML"`）<br>`R2`（Decode `"critical."` $\to$ `<EOS>`）<br>`R3`（Prefill `"A man"`） | **迭代边界即时插入 `R3`** 凑满 3 槽；`R2` 在本轮生成 `<EOS>` 完成，立刻从 GPU 批次弹出 |
| **Iteration 3**（Slide 27） | 剩余 `R5: How are` 等待 | `R1`（Decode）<br>`R3`（Decode `"A man is"`）<br>`R4`（Prefill `"A dog is"`） | 立即补入 `R4` 填补 `R2` 腾出的槽位，GPU 持续满载运行 |

### 3. 核心实现细节：不同阶段、不同长度的请求如何拼批？

讲义在 Slides 19、21、24 连续三次抛出核心工程追问：**`Q: How to batch these?`**——尤其在 Iteration 2（Slide 24）中，活跃批次同时包含处于 **Prefill** 阶段的 `R3: "A man"`（多 Token 输入）和处于 **Decode** 阶段的 `R1: "ML"`、`R2: "<EOS>"`（单 Token 输入），张量维度根本无法直接拼成规则的三维矩阵 `(b, s, h)`。

![讲义 Slide 24：Iteration 2 中 Prefill 请求（R3）与 Decode 请求（R1、R2）在同一批次混合执行的拼批难题](assets/slides/lec29-distserve-hao-zhang/slide-24.jpg)

Orca 与现代推理引擎给出的解法是**选择性批处理**（Selective Batching）——这也是讲义 Slide 57 特别强调会延续到分离式架构中的关键洞见（**Batch attentions and MLPs differently**）：

1. **Non-Attention 算子（RMSNorm、QKV/Output 线性投影、SwiGLU FFN）**：全部是逐 Token 独立计算（Token-wise），没有任何跨 Token 依赖。引擎将批次内所有请求的当前输入 Token 直接**沿序列维展平拼接**（Ragged / Unpadded Concatenation）为一个二维矩阵 $X \in \mathbb{R}^{T_{\text{total}} \times h}$，其中：
   $$T_{\text{total}} = \sum_{i \in \mathcal{B}_{\text{prefill}}} s_i + |\mathcal{B}_{\text{decode}}|$$
   随后以单次大型 GEMM 统一算完，**零 Padding 浪费**；
2. **Attention 算子**：存在序列内部跨 Token 依赖且每条请求的历史 KV 长度各异，因此不能直接合并为规则矩阵，必须**按请求切分**分别执行（或通过可变长 `varlen` FlashAttention / PagedAttention 核函数在 GPU 上一次 Launch 并行处理各条序列的注意力），算完后再拼回二维矩阵进入后续线性层。

凭借迭代级槽位复用与选择性批处理，**Continuous Batching 可相比静态批处理实现高达 `10×` 的吞吐提升**（Slide 28）。然而，当系统指标从原始吞吐转向真实在线服务质量时，这种将 Prefill 与 Decode 强行绑在同一批次内的做法，暴露出了致命的结构性缺陷。

---

## 三、范式转向：从 Throughput 到 Goodput，以及共置架构的三大硬伤

### 1. 多样化延迟 SLO：TTFT 与 TPOT

在线 LLM 应用的交互体验由两项正交延迟指标决定（Slide 31）：

- **TTFT**（Time to First Token）：从请求到达至收到第一个输出 Token 的**初始响应时间**，主要由 Prefill 计算耗时与排队延迟决定；
- **TPOT**（Time Per Output Token）：生成过程中相邻两个输出 Token 之间的**平均时间间隔**，主要由单步 Decode 耗时决定。

不同业务场景对 TTFT 与 TPOT 的延迟预算截然不同，呈现显著的不对称性：

| 应用类型 | TTFT 约束特征 | TPOT 约束特征 | 讲义典型数值 |
| :--- | :--- | :--- | :--- |
| **Chatbot（在线对话）** | **极紧**：需要极快的初始响应 | **较松**：只需跟上人类阅读速度 | TPOT `P99 latency = 250 ms`（约 4 tok/s） |
| **Summarization（文档摘要 / 数据输出生成）** | **较松**：用户可容忍较长初始等待以消化长文 | **极紧**：需要高速流式输出或下游程序消费 | TPOT `P99 latency = 35 ms`（约 28.6 tok/s） |

![讲义 Slide 31：Chatbot 与 Summarization 两类典型应用截然相反的 TTFT 与 TPOT SLO 需求](assets/slides/lec29-distserve-hao-zhang/slide-31.jpg)

### 2. 为什么 High Throughput $\neq$ High Goodput？

原始吞吐（Throughput）只统计单位时间内完成的请求总数，完全无视单条请求是否超时。讲义 Slides 32–34 给出了极具冲击力的反例：

- 某高吞吐系统在 $1$ 秒内完成了 $10$ 条请求，表面看 **`Throughput = 10 rps`**；
- 施加真实线上 SLO 红线 **`TTFT ≤ 200 ms` 且 `TPOT ≤ 50 ms`** 逐条检验后，多达 $7$ 条请求因首字排队或解码卡顿超标，最终仅有 **$3$ 条请求**达标；
- 系统真实的**有效吞吐（Goodput）** 仅为 **`3 rps`**，有效算力转化率跌至 $30\%$，终端呈现极差的用户体验（Poor UX）。

![讲义 Slide 33：Throughput = 10 rps 的高吞吐系统在双 SLO 约束下 Goodput 跌至 3 rps](assets/slides/lec29-distserve-hao-zhang/slide-33.jpg)

<div class="formula-card">
<div class="box-label">目标函数形式化 · 集群单卡 Goodput（Goodput per GPU）</div>

定义在给定请求到达率 $\lambda$（reqs/s）、工作负载输入/输出长度分布 $\mathcal{D}$ 与双 SLO 阈值 $(\tau_{\text{TTFT}}, \tau_{\text{TPOT}})$ 下的集群归一化有效吞吐为：

$$\mathrm{Goodput}_{\text{per-GPU}} = \frac{1}{N_{\text{GPU}}} \max\left\{\lambda \;\middle|\; \mathrm{P}_q\!\left(\mathrm{TTFT}; \lambda, \mathcal{D}\right) \le \tau_{\text{TTFT}} \;\land\; \mathrm{P}_q\!\left(\mathrm{TPOT}; \lambda, \mathcal{D}\right) \le \tau_{\text{TPOT}}\right\}$$

其中 $\mathrm{P}_q(\cdot)$ 表示指定分位数的尾延迟（DistServe 论文与评测常取 $q = 90$ 或 $99$），$N_{\text{GPU}}$ 为集群总卡数。最大化 $\mathrm{Goodput}_{\text{per-GPU}}$ 严格等价于**在保证 SLA 达标的前提下最小化单条有效请求的硬件成本**。

</div>

### 3. Prefill 与 Decode 共置（Colocation）的三大结构性硬伤

以 vLLM 为代表的传统 Continuous Batching 架构默认采用**共置部署**（Colocation）——让同一批 GPU 既执行 Prefill 又执行 Decode。然而 Prefill 与 Decode 的底层硬件特性水火不容（Slide 36）：**Prefill 是计算受限型（Compute-bound）**，单条长 Prompt 即可打满 GPU Tensor Core；**Decode 是访存受限型（Memory-bound）**，必须汇总大量并发请求才能逼近算力屋顶。将两者强行共置，必然引发三大无法调和的系统痛点（Slides 37–42）。

![讲义 Slide 36：Prefill（计算受限）与 Decode（显存带宽受限）的本质分歧](assets/slides/lec29-distserve-hao-zhang/slide-36.jpg)

#### 硬伤一：Continuous Batching 引发双向阶段干扰（Interference）

当正在平稳执行 Decode 的请求 `R1` 与新到达执行 Prefill 的请求 `R2` 被合批到同一张 GPU 上执行时（Slide 37）：
- **对 Decode 的剧烈拖慢**（`Time wasted for decode`）：单步 Decode 本只需数毫秒到十几毫秒，但同一前向步必须等 `R2` 的海量输入 Token 完成 Prefill 后才能同步返回，导致 `R1` 的当前 Token 延迟被拉长数倍乃至十数倍，直接击穿 TPOT 红线；
- **对 Prefill 的附加开销**（`Time wasted for prefill`）：`R2` 的 Prefill 本身已打满算力，再混入 `R1` 等大批正在解码请求的 KV 访存与注意力计算，同样拉长了 `R2` 的首字延迟 TTFT。

当流量升高、`R2, R3, R4` 接连抵达并与 `R1` 混部在同一 GPU 时（Slide 38），每次新请求到来都会制造一轮全批次停顿，`R1` 的后续解码几乎步步受阻，干扰呈雪崩式放大；反之，若将 `R1` 与 `R2` 置于分离的 GPU 上，两条时间轴彻底互不干涉（No Interference）。

![讲义 Slide 37：单卡共置引发的 Decode/Prefill 双向时间浪费与分离架构无干扰时间轴对比](assets/slides/lec29-distserve-hao-zhang/slide-37.jpg)

![讲义 Slide 38：并发请求增多（R1–R4）时，共置式 Continuous Batching 的阶段干扰呈连锁放大](assets/slides/lec29-distserve-hao-zhang/slide-38.jpg)

{% details 展开数学推导：共置批处理下 TPOT 的膨胀公式，以及为什么 Chunked Prefill 只是折中？ %}

设单卡系统处于稳态，新请求按到达率 $\lambda$（reqs/s）到达，每条请求的平均 Prefill 耗时为 $t_P$，平均生成 $L_{\text{out}}$ 个输出 Token；无干扰时单步 Decode 耗时为 $t_D$。

1. **Prefill 优先共置下的有效 TPOT 推导**：
   在每段长度为 $T$ 的时间窗口内，共新到达约 $\lambda T$ 条请求，这些请求的 Prefill 共占用 GPU 时间 $\lambda T \cdot t_P$，剩余给 Decode 推进的时间仅为 $T (1 - \lambda t_P)$。因此 Decode 步骤实际能够执行的平均步频从 $1 / t_D$ 压缩为 $\frac{1 - \lambda t_P}{t_D}$，平均每步输出 Token 的有效延迟膨胀为：
   $$\mathrm{TPOT}_{\text{colocate}} \approx \frac{t_D}{1 - \lambda t_P} \quad (\text{要求 }\lambda t_P < 1)$$
   更严峻的是**尾延迟**（$\mathrm{P}_{90}$ / $\mathrm{P}_{99}$）：只要某一步 Decode 恰好与一条长 Prompt（例如 $t_P = 300\text{ ms}$）撞车，单步间隔瞬间从 $t_D = 20\text{ ms}$ 跳变至 $320\text{ ms}$（恶化 **$16\times$**），远超 `50 ms` TPOT 红线！
2. **为什么 Chunked Prefill（如 Sarathi-Serve）只能缓解而不能根除？**
   Chunked Prefill 将长 Prompt 切分成长度为 $C$ 的微块，每次只把 $C$ 个 Prefill Token 拼入 Decode 批次，试图把干扰打散。但这带来两项固有代价：① **Prefill 延迟与 KV 重读开销**：将长度为 $L_{\text{in}}$ 的 Prompt 切成 $K = \lceil L_{\text{in}} / C \rceil$ 块后，第 $k$ 块在计算自注意力时必须从 HBM **重复读取**前 $k-1$ 块的 KV Cache，总 KV 访存量按 $\sum_{k=1}^K (k-1)C = O(K L_{\text{in}})$ 膨胀，同时拉长了长请求的 TTFT；② **并行策略依然锁死**：同一 GPU 仍需同时适配 Prefill 与 Decode，无法解除下文的并行耦合矛盾。

{% enddetails %}

#### 硬伤二：为满足双 SLO 被迫过度配置资源（Overprovisioning）

在共置模式下，面对 `TTFT ≤ 200 ms` 与 `TPOT ≤ 50 ms` 双红线，1 张 GPU 虽然成本低但大量请求违约（Poor UX）；系统若想把两条延迟柱状图全部压入红线以内，唯一出路是大幅拉低单卡负载率——将算力从 **`1× GPU` 暴力堆到 `4× GPU`**（Slide 39），以极高的闲置硬件冗余（Higher cost）换取 Good UX。

![讲义 Slide 39：共置架构为同时满足 TTFT 与 TPOT 双 SLO，被迫将集群从 1 GPU 过度配置至 4 GPU](assets/slides/lec29-distserve-hao-zhang/slide-39.jpg)

#### 硬伤三：并行策略强耦合（Coupled Parallelism）

即使在「TTFT 极紧（`200 ms`）、TPOT 较松（`300 ms`）」的不对称场景下（Slide 40），Prefill 与 Decode 对三维并行策略（PP / TP / DP）的底层偏好也截然相反：

| 推理阶段 | PP（流水线并行） | TP（张量并行） | DP（数据并行 / 多副本） | 第一性原理解释 |
| :--- | :---: | :---: | :---: | :--- |
| **Prefill** | 😐 中性偏弱 | ❤️ **高度偏好** | ❤️ **高度偏好** | Prefill 为计算受限大 GEMM：增大 **TP** 可近线性按 $1/\text{TP}$ 切分单请求计算时间，直接压低 TTFT；增大 **DP** 可水平扩展并发处理能力；而 **PP** 无法缩短单条请求的串行层间路径，反而增加层间通信与首字延迟 |
| **Decode** | ❤️ **高度偏好** | 😐 中性偏弱 | 😐 中性偏弱 | Decode 为带宽受限小 GEMV：TP 每层需 $2$ 次 AllReduce，小张量下通信延迟占比高且受限于单机高速互联域；而 **PP** 阶段间仅传单个 Token 的极小激活（$2h$ Bytes），通信几乎可忽略，同时将每卡权重减至 $1/\text{PP}$，释放海量显存以扩大 Decode 批大小、逼近算力屋顶并满足较松的 TPOT |

![讲义 Slide 40：共置架构迫使 Prefill 与 Decode 共享同一套并行策略，但两者对 PP、TP、DP 的偏好截然相反](assets/slides/lec29-distserve-hao-zhang/slide-40.jpg)

共置架构强制 Prefill 与 Decode 共享同一套并行配置：若为了压低 TTFT 选择大 TP，Decode 就会承受高昂的 AllReduce 同步开销与低吞吐效率；若为了扩大 Decode 批大小选择 PP，Prefill 的 TTFT 就会全面超标。

---

## 四、Prefill-Decode 分离与 DistServe：算法建模与定量算账

### 1. 分离解耦的核心机理与 2P1D 实证

破局之道直指根源：**将 Prefill 与 Decode 物理分离至不同的 GPU 实例池**（Disaggregating Prefill and Decode，Slides 43–44）。分离架构瞬间带来三项结构性红利：

1. **彻底消除 Prefill-Decode 双向干扰**：Decode 实例不再被任何突发长 Prompt 阻塞，Prefill 实例不再受并发解码批量拖累；
2. **目标函数正交分解**：将复杂的双 SLO 联合约束自然解耦为两个独立的单目标优化——**Prefill 实例专攻 TTFT**，**Decode 实例专攻 TPOT**；
3. **独立并行与资源配比**：两阶段可分别选取最契合自身 Roofline 特征的并行拓扑（$(tp_p, pp_p)$ vs. $(tp_d, pp_d)$）与 GPU 卡数配比（$X$P$Y$D）。

讲义 Slides 45–47 在统一双 SLO（**`P90 TTFT ≤ 400 ms`** 且 **`P90 TPOT ≤ 40 ms`**）下，对比了单卡共置（Colocate）与最简 **2P1D** 分离方案的实测 Goodput：

| 部署架构 | GPU 分配 | 满足 `P90 TTFT ≤ 400 ms` 速率上限 | 满足 `P90 TPOT ≤ 40 ms` 速率上限 | 系统总 Goodput | **单卡 Goodput** | 增益倍数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Colocate（共置）** | 1 GPU（P+D 混跑） | `3.0 rps` | **`1.6 rps`**（被 Prefill 干扰早早打穿） | $\min(3.0,\,1.6) = 1.6\text{ rps}$ | **`1.60 rps/GPU`** | `1.00×` |
| **Disaggregate（2P1D）** | 2 GPU Prefill + 1 GPU Decode | 单卡 `5.6 rps` × 2 = **`11.2 rps`** | 单卡 **`10.0 rps`**（无干扰跃升 6.25×） | $\min(11.2,\,10.0) = 10.0\text{ rps}$ | **`3.33 rps/GPU`** | **`2.08×` (~2×)** |

![讲义 Slide 47：简单 2P1D 分离架构通过去干扰与按需配比，直接实现约 2× 的单卡 Goodput 提升](assets/slides/lec29-distserve-hao-zhang/slide-47.jpg)

{% details 展开数学推导：为什么 2P1D 优于 1P1D？最优配比 $X/Y$ 的闭式均衡条件 %}

记单张 Prefill-only GPU 在 `P90 TTFT ≤ 400 ms` 下的达标服务速率为 $r_P = 5.6\text{ rps/GPU}$，单张 Decode-only GPU 在 `P90 TPOT ≤ 40 ms` 下的达标服务速率为 $r_D = 10.0\text{ rps/GPU}$。对任意分配 $X$ 张 Prefill 卡与 $Y$ 张 Decode 卡（共 $X+Y$ 张卡）的稳态集群，系统总 Goodput 受两阶段流守恒的短板制约：

$$G_{\text{per-GPU}}(X, Y) = \frac{\min(X \cdot r_P,\; Y \cdot r_D)}{X + Y}$$

1. **为什么 1P1D 次优？**
   代入 $X=1, Y=1$：$G_{\text{per-GPU}}(1, 1) = \frac{\min(5.6,\,10.0)}{2} = \mathbf{2.80\text{ rps/GPU}}$。此时 Decode 卡有 $44\%$ 的达标余量被 Prefill 卡死。
2. **连续松弛下的理论最优配比与上界**：
   显然，当且仅当两阶段供给完全匹配即 $X \cdot r_P = Y \cdot r_D$ 时，每卡 Goodput 达到全局极大值：
   $$\frac{X^*}{Y^*} = \frac{r_D}{r_P}, \qquad G^*_{\text{per-GPU}} = \frac{r_P r_D}{r_P + r_D} = \frac{1}{\frac{1}{r_P} + \frac{1}{r_D}}$$
   代入 $r_P = 5.6, r_D = 10.0$，得理想配比 $\frac{X^*}{Y^*} = \frac{10.0}{5.6} \approx 1.79$，理论极值 $G^* = \frac{56}{15.6} \approx \mathbf{3.59\text{ rps/GPU}}$。在 3 卡离散约束下，整数配比 `2P1D`（$X/Y = 2.0$）最贴近 $1.79$，斩获 `3.33 rps/GPU`，已经兑现了理论极值的 $92.8\%$；若集群规模扩大至 14 卡，采用 `9P5D`（$X/Y = 1.8$）则可进一步逼近 `3.57 rps/GPU`。

{% enddetails %}

### 2. 交互模拟：探索不同输入/输出长度与集群规模下的 $X\text{P}Y\text{D}$ 配比

利用下方模拟器，基于稳态 GPU-秒消耗守恒（Prefill 计算受限消耗 $c_P \propto I$，Decode 批量访存受限消耗 $c_D \propto O$），直观观察输入 Prompt 长度、输出 Decode 长度与总卡数如何决定最优 $X\text{P}Y\text{D}$ 拓扑配比与稳态吞吐：

<div class="interactive-widget"><div data-widget="llmsys-pd-disagg"></div></div>

**动手观察建议（操作上方模拟器）**：
- **实验 1（长文档摘要 vs. 长思考链的极端相变）**：固定 `总 GPU 数量 = 16`。先将 `输入 Prompt 长度` 拉到 `8192`、`输出 Decode 长度` 压到 `128`（典型长文摘要/RAG），观察 Prefill 算力占比跃升至 `93%`、配比强烈倾向 `15P + 1D`；随后反向调整为 `输入 512`、`输出 2048`（典型推理/CoT 生成），观察算力重心彻底翻转至 Decode（占比 `95%`），配比变为 `1P + 15D`。
- **实验 2（小集群的离散配比短板）**：固定 `输入 2048`、`输出 512`（理论最优算力比 `44% / 56%`），将 `总 GPU 数量` 从 `4` 逐步滑到 `64`。对比 `4 GPU`（被迫取整为 `2P + 2D`，存在显著不均衡浪费）与 `32 GPU`（`14P + 18D`），体会为何 PD 分离在大规模集群中能更精准地贴近帕累托最优（呼应后文 2024 年大厂率先在超大规模集群落地分离架构的产业事实）。

### 3. DistServe 的两大核心问题与高/低带宽放置算法

PD 分离并非毫无代价，它引入了两项核心系统挑战（Slides 48, 50）：
- **P1 · Placement（集群放置求解）**：给定工作负载分布、双 SLO 约束、并行策略空间与网络带宽，联合求解最优的 $X\text{P}Y\text{D}$ 部署方案以最大化单卡 Goodput；
- **P2 · Communication（通信优化）**：最小化 $X$ 个 Prefill 实例与 $Y$ 个 Decode 实例之间的 KV Cache 传输延迟与带宽占用。

DistServe 将一个完整的 **Placement 决策**严格定义为三层元组（Slide 51）：① Prefill 与 Decode 实例各自的**并行策略**；② 两类实例的**部署数量** $(X, Y)$；③ 将所有实例映射到**物理集群节点与 GPU** 的拓扑方案。据此，DistServe 提供了三套核心算法：高带宽集群放置算法、低带宽集群放置算法，以及面向动态流量的在线调度优化（Online Scheduling Optimization）。

| 集群类型 | 硬件互联假设 | 关键系统观察 | 放置算法流程（Slides 52–54） |
| :--- | :--- | :--- | :--- |
| **高带宽集群**<br>（High Node-Affinity / High Bandwidth） | 节点间配备高速互联（如 **InfiniBand**），跨节点 KV 传输不构成瓶颈 | Prefill 实例与 Decode 实例的并行策略可完全**解耦独立优化** | 1. 使用**仿真器**（Simulation）定量评估每个候选并行配置在给定 SLO 下的单卡 Goodput；<br>2. 分别锁定 Prefill 与 Decode 的最优单实例并行配置；<br>3. 通过**水平复制**（Replication）按最优比例确定 $(X, Y)$ 以匹配线上总流量 |
| **低带宽集群**<br>（Low Node-Affinity / Low Bandwidth） | 节点内 GPU 间通过高速 **NVLink** 互联，但跨节点以太网带宽受限 | **KV Cache 传输只发生在相同的 Transformer 层之间**（第 $\ell$ 层 Prefill KV 仅需发给第 $\ell$ 层 Decode） | 在搜索并行与映射方案时施加**同阶段共节点约束**：强制将 `Prefill.s_k` 与 `Decode.s_k` 放置在同一物理节点内——海量同层 KV 传输全部通过节点内 **NVLink** 消化，跨节点链路仅传输极小的流水线阶段间激活张量 |

![讲义 Slide 54：低跨节点带宽集群的同阶段共节点放置示例——Node 0 内 Prefill.s0 与 Decode.s0 通过 NVLink 传 KV，跨节点仅传流水线激活](assets/slides/lec29-distserve-hao-zhang/slide-54.jpg)

{% details 展开数学推导：同阶段共节点放置如何把跨节点通信量压缩数十倍？ %}

设模型总层数为 $L$，沿流水线均分为 $P$ 个阶段（每阶段含 $L_s = L / P$ 层），隐藏维度为 $h$，采用标准 MHA 与 FP16（每元素 $2$ 字节），单条请求输入长度为 $s_{\text{in}}$：

1. **单个流水线阶段的 KV Cache 传输量**（由 `Prefill.s_k` 发往 `Decode.s_k`）：
   每层产生 $K$ 与 $V$ 两个形状为 $(s_{\text{in}}, h)$ 的张量，共 $L_s$ 层：
   $$V_{\text{KV, stage}} = 2 \times L_s \times s_{\text{in}} \times h \times 2\text{ B} = 4\, L_s s_{\text{in}} h \text{ Bytes}$$
2. **相邻流水线阶段间的激活传输量**（由 `Node k` 发往 `Node k+1`）：
   - Prefill 侧仅传输一次输出隐藏状态：$V_{\text{act, prefill}} = s_{\text{in}} \times h \times 2\text{ B} = 2\, s_{\text{in}} h \text{ Bytes}$；
   - Decode 侧每生成 1 个 Token 仅传单向量：$V_{\text{act, decode-step}} = 2 h \text{ Bytes}$。
3. **跨节点流量压缩比**：
   $$\frac{V_{\text{KV, stage}}}{V_{\text{act, prefill}}} = \frac{4\, L_s s_{\text{in}} h}{2\, s_{\text{in}} h} = \mathbf{2 L_s}$$
   以 96 层大模型做 $P = 2$ 阶段流水线（$L_s = 48$）为例，同阶段共节点放置将跨节点流量直接压缩 **$96\times$**！原本会堵死跨节点网卡的整段 KV Cache 被牢牢锁在节点内 600 GB/s 级 NVLink 上消化，跨节点链路仅需承载极其轻量的阶段间激活流。

{% enddetails %}

### 4. KV Cache 传输究竟有多贵？175B 模型定量验算

PD 分离最常遭受的质疑是「跨引擎搬运整条序列的 KV Cache 会不会拖垮端到端延迟」。讲义 Slide 55 给出了 **175B 模型 + A100 GPU** 下的明确结论：

- **即便仅通过 PCIe 传输，KV Cache 的传输延迟依然严格小于单个 Decode 步的执行耗时**；
- 结合 **NVLink 与 DistServe 放置算法**，通信开销进一步缩小至几乎可忽略；
- 无论长序列还是短序列，KV 传输体积与单步 Decode 的访存耗时同步缩放，始终保持「KV 传输时间 $<$ 单步 Decode 时间」的安全裕度。

![讲义 Slide 55：175B 模型在 A100 上长/短序列的 KV Cache 传输延迟均显著小于单个 Decode 步耗时](assets/slides/lec29-distserve-hao-zhang/slide-55.jpg)

<div class="formula-card">
<div class="box-label">定量验算 · 175B GPT-3（$L=96,\ h=12288$, FP16）单请求 KV 传输耗时 vs. 单步 Decode</div>

1. **单 Token 全模型 KV Cache 体积**（MHA，$n \cdot d = h = 12288$）：
   $$m_{\text{kv}} = 2\,(\text{K 与 V}) \times 96 \times 12288 \times 2\text{ B} = 4{,}718{,}592\text{ B} = \mathbf{4.5\text{ MiB/token}}$$
2. **输入长度 $s_{\text{in}} = 1024$ tokens 时的每卡发送量**（8 卡 A100 `TP = 8` 切分注意力头，每卡仅持 $1/8$ 分片）：
   $$V_{\text{KV, per-GPU}} = \frac{1024 \times 4.5\text{ MiB}}{8} = 576\text{ MiB} \approx \mathbf{0.604\text{ GB}}$$
3. **不同互联介质下的单请求传输延迟**：
   - **PCIe Gen4 x16**（有效单向带宽 $\approx 25\text{ GB/s}$）：$t_{\text{PCIe}} \approx \frac{0.604}{25} \approx \mathbf{24.2\text{ ms}}$；
   - **NVLink 3.0**（单向聚合有效带宽 $\approx 250\text{ GB/s}$）：$t_{\text{NVLink}} \approx \frac{0.604}{250} \approx \mathbf{2.4\text{ ms}}$。
4. **对照 175B 模型单步 Decode 耗时**：8 卡加载 $350\text{ GB}$ FP16 权重（每卡 $43.75\text{ GB}$，A100 HBM2e 有效带宽 $\approx 1.5\text{ TB/s}$），仅权重读取就需 $\frac{43.75}{1500} \approx \mathbf{29.2\text{ ms}}$；叠加批量 KV Cache 扫描与 192 次层内 AllReduce 后，单步 Decode 通常在 **`35–60 ms`**。可见即便退化到 PCIe，KV 传输仍快于一步 Decode；走 NVLink 时耗时仅占约 $5\%$，且若开启逐层异步流水线发送，传输可进一步与 Prefill 计算完全重叠隐藏。

</div>

### 5. 端到端评测数据与 Continuous Batching 的辩证关系

在多类真实在线工作负载评测中（Slide 56），DistServe 相比原生 **vanilla vLLM** 在满足严格 SLO 约束下的每卡 Goodput 全面实现 **`2.0× – 4.48×`** 的提升：

| 评测工作负载 | 相对 vanilla vLLM 的每卡 Goodput 加速比 | 增益驱动机理剖析 |
| :--- | :---: | :--- |
| **Chatbot1 / Chatbot2 / Chatbot3** | **`3.4×` / `2.2×` / `2.0×`**（区间 `2.0×–3.4×`） | 消除突发新对话 Prefill 对并发会话 TPOT 的毛刺冲击，分别调优 P/D 并行度 |
| **Code Completion（代码补全）** | **`3.2×`** | 上下文代码文件较长且补全需极低首字与逐字延迟，分离后显著缓解双紧约束冲突 |
| **Summarization（文档摘要）** | **`4.5×`**（精确值 **`4.48×`**） | 增益最大：超长输入 Prompt 的 Prefill 在共置模式下会毁灭性击穿紧 TPOT（35 ms）红线，物理分离彻底解放 Decode 实例 |

![讲义 Slide 56：DistServe 相比原生 vLLM 在五类在线基准上实现 2.0×–4.48× 每卡 Goodput 提升](assets/slides/lec29-distserve-hao-zhang/slide-56.jpg)

<div class="intuition-box">
<div class="box-label">系统辩证 · 从 Continuous Batching 到 Disaggregation 是在「来回折腾」吗？（Slide 57）</div>

表面上看，Continuous Batching 把 Prefill 和 Decode 混进同一个 Batch，而 Disaggregation 又把它们拆开，似乎在走回头路。实则两者处于**正交演进的不同维度**：

1. **优化目标升维**：Continuous Batching 旨在提升硬件利用率以最大化原始 **Throughput**；Disaggregation 旨在消除阶段干扰与并行耦合以最大化 SLO 约束下的 **Goodput**；
2. **核心机制继承而非抛弃**：Continuous Batching 的两大精髓在分离架构中完整保留——① 在每个独立引擎内部，依然对 **Attention 与 MLP 采取差异化选择性批处理**；② 在 Decode 实例池内部，依然持续执行 **Continuous Batching**（已完成请求立刻退出、新迁入请求即时补位），从而在无 Prefill 干扰的纯净环境中把 Decode 批大小推至极限。

</div>

---

## 五、DistServe 工程架构与相对 vLLM 的源码增量

### 1. 双引擎分离架构全景

DistServe 的分布式运行时由三类角色构成（Slide 60）：
- **Controller（中央控制器）**：接收上游所有在线请求，根据负载状态路由至对应 Prefill 实例，并协调后续向 Decode 实例的迁移配对；
- **Prefill Instance 池**：每个实例承载完整或分片的 LLM 模型与多 GPU 并行运行时，专职高速执行 Prefill 并产出首字与初始 KV Cache；
- **Decoding Instance 池**：接收经由高速 **`KV Cache Transfer`** 通道送达的 KV 块，专注执行高并发自回归 Decode 直至序列结束。

![讲义 Slide 60：DistServe 系统总体架构——Controller、独立 Prefill/Decode 实例池与 KV Cache 传输通道](assets/slides/lec29-distserve-hao-zhang/slide-60.jpg)

### 2. 关键组件精读：相对 vLLM 的代码增量（Delta from vLLM）

与单体架构的 vLLM 相比，DistServe 将单一的 `Scheduler` 与 `LLMEngine` 干净地拆解为两个单阶段专用类族（Slide 61）：

```python
class ContextStageScheduler(ABC):
    """
    ContextStageScheduler: The abstract class for a context scheduler.

    It should maintain all the requests in the current systems, and support two basic ops:
      - add_request: Add a newly arrived request into the waiting queue
      - get_next_batch_and_pop: Get the next batch for the context stage, and
        pop the requests in the batch from the waiting queue.

    This scheduler is much simpler than DecodingStageScheduler since one request
    will only be processed by one context stage.
    """

class ContextStageLLMEngine(SingleStageLLMEngine):
    def _get_scheduler(self) -> ContextStageScheduler:
        return get_context_stage_scheduler(
            self.sched_config,
            self.parallel_config,
            self.block_manager
        )
```

```python
class DecodingStageScheduler(ABC):
    """The abstract class for a decoding stage scheduler.
    It should maintain all the requests in the current systems and their
    runtime statistics which are needed for scheduling. Before each iteration
    begins, the LLMEngine will call get_next_batch() method to get a
    BatchedRequests object for the next iteration. After each iteration ends,
    the LLMEngine will call the pop_finished_requests() method to get the
    finished requests in the current iteration.
    """

class DecodingStageLLMEngine(SingleStageLLMEngine):
    def _get_scheduler(self) -> DecodingStageScheduler:
        return get_decoding_stage_scheduler(
            self.sched_config,
            self.parallel_config,
            self.block_manager,
            self._migrate_blocks
        )
```

![讲义 Slide 61：DistServe 相对 vLLM 的核心类增量——ContextStage 与 DecodingStage 调度器及引擎拆分](assets/slides/lec29-distserve-hao-zhang/slide-61.jpg)

仔细对比两段构造函数，可以精准捕捉 PD 分离在工程实现上的精妙之处：
- **`ContextStageScheduler` 极致精简**：每条请求在 Prefill 侧仅执行一次前向即交接离开，不存在跨迭代状态追踪、显存抢占（Preemption）或重算逻辑，仅需 `add_request` 与 `get_next_batch_and_pop` 两个原子操作；
- **`DecodingStageScheduler` 继承连续批处理循环并掌握迁移主权**：每轮迭代前调用 `get_next_batch()` 组批、迭代后调用 `pop_finished_requests()` 回收槽位，并且 **`DecodingStageLLMEngine` 额外向调度器注入了异步回调 `self._migrate_blocks`**。

### 3. 核心迁移原语：`Decode` 侧主动拉取的三步契约

KV Cache 迁移并非由 Prefill 实例盲目推送，而是由 **Decode 实例的调度器**在确认自身有空闲显存块与算力槽位后，异步调用 `_migrate_blocks` 主动拉取（Slide 62）：

```python
async def _migrate_blocks(
    self,
    migrating_req: MigratingRequest
) -> None:
    """
    Migrate one request from the context engine to the decoding engine

    This function will be called by the decoding stage scheduler

    This function performs the following steps:
    - Allocate blocks on the decoding engine's side
    - Transfer the blocks
    - Clear the blocks on the context engine's side
    """
```

![讲义 Slide 62：由 Decode 侧调度器驱动的异步 KV 块迁移三步契约（_migrate_blocks）](assets/slides/lec29-distserve-hao-zhang/slide-62.jpg)

这一「**接收端拉取（Receiver-driven Pull）+ 三步事务**」设计解决了两个分布式工程难题：
1. **天然背压（Backpressure）与防 OOM**：只有当 Decode 引擎的 `block_manager` 确认有足够空闲物理页时，才执行第 1 步分配目标块并触发第 2 步块传输；若 Decode 侧满载，新请求自然在迁移队列中排队缓冲，绝不会把 Decode 显存冲爆；传输完成后再执行第 3 步释放 Prefill 侧源块，保证显存零泄漏；
2. **异构并行切分间的张量重排与通信优化**：由于 Prefill 实例与 Decode 实例往往采用完全不同的并行配置（例如 Prefill 用 `TP=4, PP=1`，Decode 用 `TP=2, PP=2`），KV 块并非简单的 1 对 1 拷贝，而是涉及多卡间的分片重映射——DistServe 借鉴了 **MLSys 2023** 论文 *On Optimizing the Communication of Model Parallelism* 的通信编排算法，自动生成最小化拥塞的点对点张量重排传输计划。

---

## 六、分离范式的产业采纳史与新一代系统演进

### 1. 分离式推理的「曲折采纳史」（2023–2025）

讲义 Slides 58–59 回顾了 PD 分离从学术概念走向全行业基础设施标准的戏剧性轨迹：

| 时间节点 | 标志性事件 | 背后的系统经济学逻辑 |
| :--- | :--- | :--- |
| **2023 年底** | UCSD（Hao Zhang 团队）发表并开源 **DistServe**；同期 Microsoft 发表并发工作（Splitwise，未开源） | 首次将推理优化指标从 Throughput 扭转为双 SLO 下的 Goodput，确立 PD 分离理论框架 |
| **2024 年** | **开源慢热 vs. 巨头秘密切换**：开源社区集成进度慢于 Continuous Batching / PagedAttention（小集群、短序列基准下增益不如大集群显著）；但在 **ByteDance、Google** 等超大规模生产集群中悄然取代共置架构成为默认方案 | 小集群受离散整数配比约束且流量波动大；而在万卡级在线集群中，精细 P:D 配比与去干扰带来的数倍 TCO 节省立竿见影 |
| **2025 年初** | **DeepSeek-V3** 公开其生产推理系统：将 PD 分离与极端分化的异构 MoE 并行策略深度耦合 | 向全行业证明：对于超大稀疏 MoE 模型，PD 分离已不再只是锦上添花，而是解锁极致解码吞吐的架构前提 |
| **2025 年 GTC** | **NVIDIA GTC Keynote** 正式发布分布式推理服务库 **NVIDIA Dynamo** | 芯片巨头将 Disaggregated Inference、GPU Resource Allocation、KV Cache Routing 与 NIXL 通信库标准化为下一代 AI Factory 底座，获 Meta、Microsoft Azure、PyTorch、vLLM、Cohere、Perplexity、Fireworks AI、Together AI、VAST 等全生态支持 |

![讲义 Slide 59：2025 NVIDIA GTC Keynote 发布分布式推理服务库 NVIDIA Dynamo，标志着 PD 分离正式成为工业标准](assets/slides/lec29-distserve-hao-zhang/slide-59.jpg)

### 2. 基于分离架构的三大前沿系统与模型

在 DistServe 确立的 `Prefill Instance → KV Transfer → Decode Instance` 骨架之上，三大代表性系统将分离范式进一步推向纵深（Slides 64–67）：

#### （1）LMCache / CacheGen：压缩传输与可复用的外部 KV 存储层

原生 DistServe 中的 KV Cache 属于「用完即焚」的瞬态传输数据；**LMCache / CacheGen**（Slide 65，详参 [Lecture 26 · LMCache](../lec26-lmcache/)）在此基础上引入了独立的 **KV Storage** 层，扩展出两项关键能力：
- **带压缩的网络传输**（network transfer w/ compression）：利用 KV 张量在层间与相邻 Token 间的强相关性，在传输前进行类视频编码压缩，成倍降低跨节点带宽压力；
- **有损存储与跨请求检索**（KV cache can also be lossily stored and retrieved）：允许将高频上下文（如 System Prompt、RAG 知识库文档）以极低精度损失卸载至外部存储池，后续请求直接拉取复用，彻底跳过冗余 Prefill 计算。

![讲义 Slide 65：LMCache/CacheGen 在 PD 分离框架上引入压缩网络传输与可检索的独立 KV 存储层](assets/slides/lec29-distserve-hao-zhang/slide-65.jpg)

#### （2）DeepSeek-V3 Serving：面向超大 MoE 的极致异构并行分化

**DeepSeek-V3**（Slide 66）将 DistServe 提出的「P/D 并行策略解耦」发挥到了极致，针对 671B 总参数量（256 个路由专家）的稀疏 MoE 架构，为两阶段定制了规模相差 **10 倍** 的专属部署拓扑：

| 推理阶段 | 并行拓扑配置 | 单部署单元卡数 | 架构设计意图 |
| :--- | :--- | :---: | :--- |
| **Prefill 实例** | **`4 TP/SP + 8 DP`**，MoE 层 **`32 EP`** + **冗余专家**（redundant experts） | **32 GPUs** | 以适中规模的 32 卡单元兼顾高计算密度与低 TTFT；`4 TP/SP` 切分注意力与序列激活，`32 EP` 叠加高频热门专家的冗余副本消除路由热点倾斜 |
| **Decoding 实例** | **`4 TP/SP + DP 80`**，MoE 层 **`EP 320`** | **320 GPUs** | 铺开 320 卡超大专家并行域：每张卡仅需驻留极少数专家权重，极大削减单步 Decode 的 HBM 权重读取量，同时汇聚 `DP 80` 路超大全局并发批次，把访存受限的 MoE 解码硬生生推向高算术强度区间 |

![讲义 Slide 66：DeepSeek-V3 将 PD 分离与极端异构并行结合——Prefill 侧 32 卡单元对比 Decode 侧 320 卡超大 EP 单元](assets/slides/lec29-distserve-hao-zhang/slide-66.jpg)

{% details 展开定量拆解：为什么 DeepSeek-V3 必须依靠 PD 分离才能实现 EP32 与 EP320 的 10× 并行分化？ %}

DeepSeek-V3 每层 MoE 包含 $256$ 个路由专家（Routed Experts）与 $1$ 个共享专家，每个 Token 仅激活其中 $8$ 个路由专家：

1. **Prefill 侧（32 卡单元，`EP = 32`）**：每张卡平均承载 $256 / 32 = 8$ 个路由专家（加上每卡 1 个热门冗余专家，共 $9$ 个）。由于单条长输入序列包含数千个 Token，路由分摊到全部 256 个专家后每个专家都能凑足大批量 Token（高算术强度 GEMM），32 卡规模既能打满算力又将跨机 All-to-All 通信域锁在 4 台 8 卡机内，避免拖累 TTFT。
2. **Decode 侧（320 卡单元，`EP = 320`）**：单步每条请求仅产出 $1$ 个 Token，若仅用 32 卡，每张卡要读取 8–9 个专家权重，批大小又受单卡显存容量限制，极易卡死在 HBM 带宽墙上。铺开至 **320 卡**（$256$ 个原始专家 + $64$ 个动态冗余专家）后，**每张卡仅负责 $1$ 个路由专家**——单步权重读取量骤降约 **$8\times$**，同时 320 卡总显存池支撑海量并发 KV Cache（配合 MLA 压缩），通过 `DP 80` 汇聚极高并发请求喂饱每个专家的矩阵乘，实现极低单 Token 成本与稳定 TPOT。
3. **共置架构的死局**：若取消 PD 分离，要么把 Prefill 强拉到 320 卡承受灾难性的跨 40 机通信与调度开销，要么把 Decode 压缩回 32 卡损失绝大部分吞吐红利。PD 分离正是这一代超大规模 MoE 推理的绝对基石。

{% enddetails %}

#### （3）NVIDIA Dynamo：四位一体的工业级分离服务框架

**NVIDIA Dynamo**（Slide 67）将学术界探索出的分离式推理抽象为工业级生产框架，以中心的 **Disaggregated Serving（Decouple prefill and decode）** 为轴，整合三大核心子系统：

1. **Scheduling（调度与规划层）**：Smart routing and planning——实现 KV Cache 命中感知的智能请求路由，以及随线上流量分布动态调节 $X\text{P}Y\text{D}$ 配比的弹性规划；
2. **Memory Management（分层显存管理层）**：Avoid recomputation of KV Cache——打通 GPU HBM、主机 DRAM 与外存的多级 KV 缓存池化，最大化前缀复用；
3. **Data Transfer（异构低延迟传输层）**：Low latency transfer of any interconnect——通过底层统一通信库（如 NIXL）屏蔽 NVLink、InfiniBand/RoCE RDMA、PCIe 与存储介质差异，为跨节点分离推理提供极致低延迟的数据面。

![讲义 Slide 67：NVIDIA Dynamo 以分离式服务为核心，整合智能调度、分层显存管理与异构低延迟传输三大支柱](assets/slides/lec29-distserve-hao-zhang/slide-67.jpg)

---

## 七、核心总结与工程自检

<div class="takeaway">

**全讲核心脉络回顾（Slide 68）**：
1. **架构演进**：大模型在线推理服务正在从共置式的 **Continuous Batching** 全面迈向 **Prefill-Decode Disaggregation**；
2. **指标跃迁**：评价生产级推理引擎的核心标尺已从原始 **Throughput** 升级为严格双 SLO（TTFT & TPOT）约束下的 **Goodput per GPU**；
3. **定量收益**：通过消除 P/D 双向干扰、解耦并行策略并按需求解集群放置，DistServe 相对原生 vLLM 实现 **`2.0× – 4.48×`** 的单卡 Goodput 提升（摘要场景最高达 **`4.5×`**）；
4. **生态基石**：PD 分离已成为 LMCache 外部 KV 存储、DeepSeek-V3 超大规模异构 MoE 推理（`EP32` vs. `EP320`）以及 NVIDIA Dynamo 的共同底层架构范式。

</div>

{% details 自检 1：如果线上业务从「短问长答（如长思维链推理）」切换为「长文短答（如 32K 文档摘要）」，对共置系统和分离系统分别意味着什么？ %}

- **对共置系统（Colocate）**：长文输入（32K）使单次 Prefill 耗时 $t_P$ 飙升至数百毫秒甚至秒级。一旦与正在 Decode 的请求混部，TPOT 尾延迟瞬间被拉爆；为了守住 TPOT 红线，共置系统被迫把并发批大小压得极低，导致整个集群 GPU 利用率雪崩式下跌，需要数倍过度配置。
- **对分离系统（DistServe / Dynamo）**：只需通过控制器与在线规划器动态调整实例配比 $X\text{P}Y\text{D}$——将大量 GPU 节点从 Decode 池重新划拨至 Prefill 池（例如由偏重 D 的 `1P15D` 切换为偏重 P 的 `15P1D`），同时 Prefill 池保持高 TP 压低长文 TTFT，Decode 池继续以纯净无干扰环境守住低 TPOT 红线，单卡 Goodput 优势在长文短答场景反而达到最大（评测中 Summarization 达 **`4.5×`**）。

{% enddetails %}

{% details 自检 2：在缺乏 InfiniBand、节点间仅靠普通以太网互联的集群上部署 DistServe，为什么不能简单套用高带宽放置算法？应如何改造？ %}

- **失效原因**：高带宽算法把 Prefill 实例与 Decode 实例独立部署在不同物理节点上。以 175B 模型、1024 tokens 请求为例，整条序列的 KV Cache 高达 $4.5\text{ GiB}$；若通过普通 10–25 Gbps 跨节点以太网传输，单请求通信延迟可达数秒，不仅远超单步 Decode 耗时，甚至直接击穿 TTFT SLO。
- **DistServe 低带宽解法**：利用「**KV Cache 传输仅发生在相同 Transformer 层之间**」的物理特性，施加**同阶段共节点放置约束**——将 `Prefill.s_k` 与 `Decode.s_k` 绑定在同一台 8 卡机器内，让每层产出的海量 KV Cache 全部通过节点内高速 **NVLink** 传输，而跨节点以太网仅承载流水线阶段边界的隐藏状态激活（通信量压缩 $2 L_s$ 倍，在 96 层 2 阶段下直接降低 **$96\times$**）。

{% enddetails %}

{% details 自检 3：在 DistServe 源码设计中，为什么 `_migrate_blocks` 是注入给 `DecodingStageScheduler` 由 Decode 侧主动拉取，而不是由 `ContextStageScheduler` 在 Prefill 结束后主动推送？ %}

1. **端到端背压与显存安全**：Decode 实例同时承载成百上千条持续增长中的并发请求，其 Paged KV Cache 空闲块数量高度动态且易逼近上限。由 `DecodingStageScheduler` 掌握迁移触发权，可确保先在 Decode 侧 `block_manager` 原子预留出足够物理块（第 1 步），再发起传输（第 2 步），从根源上杜绝 Prefill 盲推导致的 Decode 侧显存 OOM 或频繁驱逐重算（Swapping / Recomputation）。
2. **解耦 Prefill 调度复杂度**：`ContextStageScheduler` 无需感知下游多个 Decode 实例的实时显存碎片与批调度细节，得以保持仅有 `add_request` 与 `get_next_batch_and_pop` 的极简无状态队列模型，把复杂的生命周期管理与运行时统计全部收敛在 Decode 侧。

{% enddetails %}
