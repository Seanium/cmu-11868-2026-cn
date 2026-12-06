<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 异构硬件三维经济学</div>
    <p>从长输入与长输出双拐点出发，拆解 H800、H20 与多通道 Xeon DDR5 在算力、带宽与容量单价上的分化，奠定异构解耦的物理第一性原理。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · Mooncake 以 KV 为中心的分离架构</div>
    <p>剖析 Kimi 生产级 PD 分离与分布式 KV Cache 池架构，推导 PB 级缓存带宽下界，拆解 RDMA Transfer Engine、HiCache Page-First 与 SGLang 96 卡实战。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · KTransformers 算术强度卸载与内核</div>
    <p>量化 MoE 路由专家的算术强度坍塌，深入 Intel AMX 8× 矩阵指令、多级分块 GEMM、CUDA Graph、NUMA 张量并行与 Expert Deferral 延迟执行。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 本地微调与多卡混合推理实战</div>
    <p>打通 KTransformers × LLaMA-Factory 的 671B/1T 本地 LoRA SFT 底层机制，以及 × SGLang 混合专家并行部署、OOM 调参和压测工作流。</p>
  </div>
</div>

本讲源自清华大学教授、**KVCache.AI** 发起人 **张明星（Mingxing Zhang）** 的特邀课程 *LLM Serving on Heterogeneous Hardware*（[github.com/kvcache-ai ↗](https://github.com/kvcache-ai)）。课程沿着「集群级异构」与「单机/小集群 CPU-GPU 异构」两条主线，系统拆解了 **Mooncake**（月之暗面 Kimi 底层分布式推理架构，USENIX FAST 2025 Best Paper）与 **KTransformers**（面向稀疏 MoE 的高性价比 CPU/GPU 混合推理与微调框架）的核心算法、硬件内核与生产落地配方。

前置 Transformer 与 MLA 架构见 [Lecture 05 · 大语言模型架构与预训练](../lec05-llm-architecture/)，MoE 路由与专家并行见 [Lecture 14 · 混合专家模型](../lec14-moe/)，LoRA 微调原理见 [Lecture 18 · 参数高效微调](../lec18-peft/)；单机与跨机推理栈延伸阅读见 [Lecture 20 · PagedAttention 与 vLLM](../lec20-pagedattention/)、[Lecture 21 · SGLang 与 RadixAttention](../lec21-sglang-serving/)、[Lecture 24 · Prefill-Decode 分离架构](../lec24-disaggregated-pd/) 及 [Lecture 26 · LMCache](../lec26-lmcache/)。

---

## 一、异构硬件 LLM 服务的物理动机与成本经济学

### 1. 在线 MaaS 负载的双重拐点：长输入与长输出

大语言模型已广泛渗透至知识问答、内容创作、代码生成与办公助手四类高频在线场景（Slide 2）。模型能力的持续跃迁遵循一条清晰规律，但同时直接把在线模型即服务（Model as a Service, MaaS）集群推入严重的过载困境（Slides 3–4）：

$$\text{More Data} + \text{Larger Model} + \text{Longer Context} = \text{Higher Intelligence} = \text{Higher Service Loads}$$

2024 年先后爆发的两个产品级拐点，从输入与输出两个正交维度击穿了传统同构 GPU 推理集群的容量上限：

- **长输入拐点（2024 年 3 月）**：月之暗面（Moonshot AI）旗下 **Kimi** 率先支持 **200 万汉字**超长上下文输入，迅速引爆国内应用流量。单条请求激活的 Prefill 计算量与 KV Cache 体积呈数量级飙升，即便连续数次扩容推理集群仍频繁出现服务不可用（Out of Service）。
- **长输出拐点（2024 年 12 月）**：**DeepSeek-V3/R1** 发布并凭长思维链推理风靡全球。海量长序列自回归 Decode 请求在显存容量与 HBM 带宽上同时承压，导致线上出现大规模限流（Throttling）。

### 2. Prefill、Decode 与前缀 KV Cache 复用机理

单条 LLM 推理请求的执行天然分为两个阶段（Slide 7），以输入 `"What day is it today?"` 生成 `Today → is → Friday → END` 为例：

1. **Prefill（第 1 次迭代）**：将全部输入 Token 一次性并行送入模型前向计算，生成首 Token（`Today`）并将所有输入 Token 的 Key/Value 状态写入 KV Cache。该阶段耗时决定 **TTFT**（Time To First Token，首字延迟）。
2. **Decode（第 2–4 次迭代）**：每次仅将最新生成的单个 Token（`Today`、`is`、`Friday`）送入模型，同时读取历史 KV Cache 并追加新生成 Token 的 KV，直至采样出 `END`。相邻输出 Token 的间隔决定 **TBT**（Time Between Tokens，亦称 TPOT）。

当不同请求共享相同前缀时，**Prefix Caching（前缀缓存复用）** 可直接跳过公共前缀的 Prefill 计算（Slide 8）：

- **Request I**：`"What day is it today"` → 无缓存命中，必须计算全部 **5 个 Token** 的注意力与前馈投影，并将每个 Token 的 KV 缓存留存；
- **Request II**：`"What day is it tomorrow"` → 命中前 4 个 Token（`"What day is it"`）的 KV Cache，Prefill 阶段仅需计算新增的 **1 个 Token**（`"tomorrow"`），有效计算量压缩为原来的 $1/5$。

### 3. 硬件三维性价比分化：为何同构集群必然浪费资源

LLM 推理的三大核心工作负载——**Prefill 计算**、**Decode 访存**与 **KV Cache 长期驻留**——分别受制于芯片的 **算力（FLOPS）**、**内存带宽（Bandwidth）** 与 **存储容量（Capacity）**。然而不同硬件在这三个维度上的单位美元成本存在悬殊分化（Slides 6, 9）：

![讲义 Slide 6：H800、H20 与 Xeon SPR + 8×DDR5-4800 在算力、带宽与容量三个维度的性价比分化](assets/slides/lec28-mooncake-ktransformers/slide-06.jpg)

| 硬件平台 | 内存容量与带宽 | 峰值算力 | 示意参考价（非真实市价） | 单位成本最优势维度 | 最佳适配推理负载 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA H800** | 80 GB VRAM，3.3 TB/s | ~1 PFLOPS | > \$10,000 | 综合均衡，尤其 **TFLOPS/\$** | **Prefill（计算密集）** |
| **NVIDIA H20** | 96 GB VRAM，4.0 TB/s | ~200 TFLOPS | ~\$50,000 | **Bandwidth/\$** | **Decode（带宽密集）** |
| **Xeon SPR + 8×DDR5-4800** | 8×64 GB = 512 GB DRAM，8×40 GB/s = 320 GB/s | < 20 TFLOPS | ~¥60,000 | **Capacity/\$** | **KV Cache / 稀疏专家存储** |

> 注：讲义原片明确标注价格数字仅为演示量级而非实时市场报价（原片 H800 与 H20 的示意标价存在数量级示意错位，工程采购中 H20 单卡实际显著低于 H800，从而呈现极高 `Bandwidth/$` 优势）。核心系统结论不随短期市价波动而改变。

<div class="formula-card">
<div class="box-label">核心推导 · 从三类硬件的 Roofline 拐点定量解释异构分工</div>

硬件的 Roofline 临界算术强度（Ridge Point）定义为峰值算力与内存带宽之比 $I^* = P_{\text{peak}} / \text{BW}$：

1. **H800（高算力型）**：
   $$I^*_{\text{H800}} \approx \frac{1000\text{ TFLOPS}}{3.3\text{ TB/s}} \approx \mathbf{303\text{ FLOP/Byte}}$$
   只有算术强度超过 $303$ 的负载才能打满 H800 的 Tensor Core。长序列 Prefill 的算术强度 $\mathrm{AI}_{\text{prefill}} \approx B L_{\text{in}} \gg 303$，能充分榨干 H800 的 PFLOPS 级算力；若拿 H800 跑中小批量 Decode（$\mathrm{AI}_{\text{decode}} \approx B \ll 303$），超过 80% 的昂贵计算单元将持续空转。

2. **H20（高带宽低算力型）**：
   $$I^*_{\text{H20}} \approx \frac{200\text{ TFLOPS}}{4.0\text{ TB/s}} = \mathbf{50\text{ FLOP/Byte}}$$
   H20 的 HBM 带宽（4.0 TB/s）甚至高于 H800，容量也更大（96 GB），而临界算术强度仅为 H800 的 $1/6$。这意味着 Decode 只需中等并发批大小 $B \approx 50$ 即可逼近算力-带宽双平衡点，避免了为闲置 FLOPS 买单。

3. **Xeon SPR + 8 通道 DDR5-4800（大容量低成本型）**：
   $$I^*_{\text{CPU}} < \frac{20\text{ TFLOPS}}{0.32\text{ TB/s}} = \mathbf{62.5\text{ FLOP/Byte}}$$
   其核心优势在于单节点 **512 GB 至数 TB** 的极低单价内存容量（单位 GB 价格比 GPU HBM 低一个数量级以上），专门承接溢出显存的海量历史 KV Cache（Mooncake）或极少被激活的稀疏 MoE 路由专家权重（KTransformers）。

</div>

---

## 二、Mooncake：以 KV Cache 为中心的分离式集群推理架构

### 1. 整体架构：三池解耦与 KVCache-centric Conductor

**Mooncake** 由月之暗面（Moonshot AI）与清华大学 KVCache.AI 联合研发（[github.com/kvcache-ai/Mooncake ↗](https://github.com/kvcache-ai/Mooncake)），是支撑 Kimi 线上大规模流量的核心推理服务平台（Slide 11）。其设计哲学可浓缩为三点：

1. **以分布式 KV Cache 池为中心的 P/D 分离架构**：将集群解耦为三个逻辑池——**Prefill Pool**、**Distributed KVCache Pool** 与 **Decoding Pool**，所有调度围绕 KV Cache 的分布与复用展开；
2. **以存储换算力（Trading more storage for less compute）**：充分利用集群内各节点原本闲置的 CPU DRAM、SSD 与 RDMA 网卡汇聚成全局共享 KV 池，将 Kimi 线上整体吞吐提升了 **75%**；
3. **严格保障延迟 SLO**：通过全局协调器同时守住首字延迟（TTFT）与逐字间隔（TBT）红线。

![讲义 Slide 11：Mooncake 以分布式 KV Cache 池为核心的分离式集群推理架构](assets/slides/lec28-mooncake-ktransformers/slide-11.jpg)

架构中的中央协调器 **KVCache-centric Conductor** 下设三大协同调度器，分别对接三个资源池：

| 调度与资源层 | 内部关键组件 | 核心职责与协作路径 |
| :--- | :--- | :--- |
| **Prefill Pool**<br>（受控于 Cache-aware Prefill Scheduler） | Local Chunked Prefill Scheduler、GPU/VRAM Paged KVCache、跨节点 PP/SP 并行 | 优先将请求路由至**缓存命中率最高且不过载**的 Prefill 节点；超长输入自动切分为 Chunk 并可跨多节点执行流水线/序列并行（PP/SP），计算完的新 KV 异步写入分布式池并传向 Decode 节点 |
| **Distributed KVCache Pool**<br>（受控于 KVCache Balance Scheduler） | 各节点 CPU/DRAM/SSD 组成的共享缓存层 + RDMA Inter-node KVCache Transfer | 统一管理跨节点 KV 块的缓存放置、副本复制与冷热驱逐，避免热门前缀集中在少数节点造成网卡热点 |
| **Decoding Pool**<br>（受控于 Load-balance Decoding Scheduler） | Local Scheduler、GPU/VRAM Paged KVCache | 从分布式池/Prefill 节点零拷贝拉取完整 KV Cache，按显存占用与请求负载均匀分配 Decode 实例，确保 TBT 稳定达标 |

### 2. 为何 PD 分离成为必然：对比 Chunked Prefill 与异构并行

在共置（Colocated）架构下，将 Prefill 与 Decode 塞入同一批次必然触发严重的阶段干扰（Slide 13）：

- **Decode 优先调度**：新到达的长 Prefill 被迫排队，TTFT 恶化且计算单元未充分饱和，MFU 偏低；
- **Prefill 优先调度**：一条长 Prefill 直接霸占整个迭代周期，正在解码的请求 TBT 剧烈抖动；
- **Chunked Prefill**（如 Sarathi-Serve, OSDI'24）：将长 Prefill 切块与 Decode 混批，显著缓和了 TBT 毛刺，但在长上下文与严格 TBT 红线（如 100 ms）下仍无法彻底消除跨阶段资源竞争与并行策略耦合；
- **P&D Disaggregation（分离式推理）**：将 Prefill 与 Decode 物理隔离，同时在 MFU–TBT 帕累托前沿上向「更高 MFU、更低 TBT」方向推进。

更关键的是，对于 **DeepSeek-V3/R1** 这类超大参数稀疏 MoE 模型，**Prefill 与 Decode 需要完全不同的并行部署策略**（Slide 15）：Prefill 侧计算密集，需要较小规模的专家并行（EP）以减少通信延迟并降低 TTFT；Decode 侧访存密集，需要大规模 EP 将专家摊薄到数十张卡上以增大单卡可用 KV 显存、推高并发批大小并最大化吞吐。因此，API Server 后端必须拆分为独立的 Prefill Service（含 Prefill Load Balancer 与专属 EP Load Balancer）和 Decode Service（含 Decode Load Balancer 与专属 EP Load Balancer），并在底部挂载可选的 External KVCache Storage。

![讲义 Slide 15：DeepSeek-V3/R1 等超大 MoE 模型要求 Prefill 与 Decode 采用完全独立的负载均衡与专家并行策略](assets/slides/lec28-mooncake-ktransformers/slide-15.jpg)

利用下方交互模拟器，定量验证输入/输出长度比如何决定 P:D 集群配比与稳态吞吐：

<div class="interactive-widget"><div data-widget="llmsys-pd-disagg"></div></div>

**动手观察建议（操作上方模拟器）**：
- **Kimi 长输入场景 vs. DeepSeek-R1 长输出场景**：固定 `总 GPU 数量` 为 `16`。先模拟 Kimi 长文档问答（`输入 Prompt 长度 = 8192`，`输出 Decode 长度 = 256`），观察 Prefill 算力占比飙升至 **86%**，推荐配比翻转至 **`14P : 2D`**；再模拟 DeepSeek-R1 长思维链推理（`输入 Prompt 长度 = 512`，`输出 Decode 长度 = 2048`），观察 Decode 算力占比跃升至 **95%**，推荐配比翻转为 **`1P : 15D`**。
- **对照 SGLang + Mooncake 真实 3P9D 集群**：将 `总 GPU 数量` 设为 `48`（或 `64`），设置典型的长生成对话比例（如 `输入 = 2048`、`输出 = 1024`），观察推荐配比逼近 **`1:2.5` 至 `1:3`**（对应后文 Slide 29 中 96 卡集群采用的 **3 Prefill 节点 + 9 Decode 节点**）。

### 3. 分布式 KV Cache 的容量墙与带宽墙

将 KV Cache 从单卡显存外扩至跨机存储池，会同时撞上**容量**与**带宽**两道硬墙（Slides 16–17）：

1. **数据体量跨数量级膨胀**：每个 Token 的 KV Cache 占用为 $2 \times \text{layers} \times d_{\text{kv}} \times b$（通常达数十至数百 KB）。模型权重从 10B+（GB 级）→ 100B+（数百 GB）→ TB 级模型（TB 级权重），但 TB 级模型的活跃 KV Cache 可达**数十 TB**，而全集群可复用的历史 KV Cache 规模更是高达 **数百 TB 至 PB 级**。
2. **局部缓存 vs. 全局缓存的命中率规律（Slide 17）**：缓存命中率随可用缓存容量近似单调增长。实测曲线显示，当单机缓存容量仅约 $3 \times 10^6$ tokens 时，各业务命中率远未见顶——Conversation 仅达其上限的 **41%**、Tool&Agent 达 **75%**、Synthetic 达 **46%**、综合负载（All）仅达 **48%**；只有将全局缓存扩展至 $10^7\text{–}10^8$ tokens（对应 PB 级跨机存储池），命中率才逼近饱和。

![讲义 Slide 17：不同业务场景下 KV Cache 命中率随缓存容量（tokens）的增长曲线，证明单机容量远远不足](assets/slides/lec28-mooncake-ktransformers/slide-17.jpg)

<div class="formula-card">
<div class="box-label">核心推导 · 为什么 128K LLaMA3-70B 的 KV Cache 是 40 GB，以及传输带宽下界</div>

以 Slide 25 给出的基准案例 **LLaMA3-70B（FP16/BF16，128K 上下文）** 为例，逐项核算其 KV Cache 体积与不阻塞 GPU 的带宽下界：

1. **单 Token KV Cache 字节数**：LLaMA3-70B 共有 $L = 80$ 层、采用 GQA（KV 头数 $n_{\text{kv}} = 8$，单头维度 $d_h = 128$，故等效 KV 隐藏维度 $d_{\text{kv}} = n_{\text{kv}} \cdot d_h = 1024$）、FP16 每元素 $b = 2\text{ bytes}$：
   $$M_{\text{KV/tok}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot b = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\text{ bytes} = \mathbf{320\text{ KiB/token}}$$

2. **128K 上下文总 KV 体积**：
   $$V_{128\text{K}} = 131{,}072\text{ tokens} \times 320\text{ KiB/token} = 41{,}943{,}040\text{ KiB} = \mathbf{40\text{ GiB}}$$
   （这精确印证了 Slide 25 中的基准体积 `40 GB KVCache (128k tokens, LLaMA3-70B)`。）

3. **避免 GPU Stall 的跨节点传输带宽下界**：
   设单次传输可容忍的预算延迟为 $T_{\text{budget}}$（例如要求在 $0.5\text{ s}$ 内完成传输以不拖垮 TTFT）。所需有效吞吐为：
   $$\text{BW}_{\text{req}} = \frac{40\text{ GiB}}{T_{\text{budget}}}$$
   - 若使用普通千兆/万兆以太网或单口 100 Gbps（理论上限 $12.5\text{ GB/s}$），搬运 40 GB 耗时超过 $3.2\text{ s}$，远超在线 TTFT SLO；
   - 若通过 **Mooncake Transfer Engine** 聚合 **4×200 Gbps RoCE**（实测 **87 GB/s**），传输耗时压缩至 $40 / 87 \approx \mathbf{0.46\text{ s}}$；在 **8×400 Gbps RoCE**（实测 **190 GB/s**）上仅需 $40 / 190 \approx \mathbf{0.21\text{ s}}$，从而完全隐藏在流水线与 SLO 预算之内。

</div>

### 4. Mooncake Store：三大核心支柱与分层抽象

为满足「存得多、传得快、用得简」三大目标，Mooncake 将底层存储与通信抽离为独立于具体推理引擎的 **Mooncake Store**（Slides 18–19, 24–27）。其四层外部集成架构如下：

```text
[ 上层引擎 ]  vLLM / SGLang 等推理引擎（Zero-copy Object Put/Get）  |  Megatron 训练（Memory Read/Write）
                                        ▼
[ 存储语义 ]  Managed Store（主从元数据管理）                        |  P2P Store（纯客户端对等模式）
                                        ▼
[ 传输引擎 ]  Mooncake Store BatchTransfer API  ──►  Mooncake Transfer Engine（多网卡 RDMA / GPUDirect）
                                        ▼
[ 物理介质 ]  Bare-metal Local Mem  |  Remote Mem  |  (Remote) SSD  |  Third-party Storage
```

其工程实现围绕三大核心能力展开：

1. **Transfer Fast（Mooncake Transfer Engine，Slide 25）**：
   - **拓扑感知路径选择（Topology-aware path selection）**：感知 PCIe Switch、NUMA 与网卡亲和性，避开跨 Socket UPI/QPI 瓶颈；
   - **多网卡池化（Multi-NIC pooling）**：将单机 4–8 张 RDMA 网卡聚合为统一高带宽管道，原生支持 **GPUDirect RDMA / Storage** 与端到端零拷贝；
   - **多协议统一接口与多语言 API**：屏蔽 TCP、RoCE/InfiniBand、NVLink 等底层传输差异。
   - **实测极速**：搬运 40 GB KVCache（128K tokens, LLaMA3-70B）在 4×200 Gbps RoCE 下达 **87 GB/s**，在 8×400 Gbps RoCE 下达 **190 GB/s**。

2. **Store More（弹性共享多级 KV Cache，Slide 26）**：
   - **全局共享**：一处写入（Store once）、全集群可读（Usable by all）；
   - **动态弹性扩缩容**：支持运行时动态增删存储节点，单节点 **500 GB 内存 + 8 张 RDMA 网卡**从拉起到注册就绪仅需 **< 80 秒**；
   - **推理专用内存分配器与多级卸载**：针对固定块长/变长 KV 对象优化的分配器减少碎片，并逐步支持将冷缓存从 DRAM 卸载至 SSD（WIP）。

3. **Easy to Use（丰富的零拷贝 API 与放置控制，Slide 27）**：
   - **四级读写原语**：单对象 `Put/Get` → `Batch Put/Get` → **（推荐）`(Batch) Zero-copy Put/Get`** → `(Batch and zero-copy) Put/Get from/into multi-parts`（适配离散页表直接聚合传输）；
   - **可编程放置策略**：支持配置副本数（`Replica number`）、软固定防淘汰（`With soft pin`）与偏好存储段（`Preferred segment`）。

```python
# Mooncake Store Python Hello World（完整还原自 Slide 27）
from mooncake.store import MooncakeDistributedStore

# 1. Create store instance
store = MooncakeDistributedStore()

# 2. Setup with all required parameters
store.setup(
    "localhost",                    # Your node's address
    "http://localhost:8080/metadata", # HTTP metadata server
    512 * 1024 * 1024,              # 512MB segment size
    128 * 1024 * 1024,              # 128MB local buffer
    "tcp",                          # Use TCP (or RDMA for production)
    "",                             # Leave empty; Mooncake auto-discovers NICs
    "localhost:50051"               # Master service
)

# 3. Store data
store.put("hello_key", b"Hello, Mooncake Store!")

# 4. Retrieve data
data = store.get("hello_key")
print(data.decode())  # Output: Hello, Mooncake Store!

# 5. Clean up
store.close()
```

### 5. 基准评测、开源生态与 SGLang / RL 深度融合

#### （1）核心指标评测：有效请求容量与 GPU 算力节省（Slides 20–21）

讲义将 **Effective Request Capacity（有效请求容量）** 定义为「满足给定延迟红线（TBT Threshold）的请求占比/吞吐能力」。在三类典型线上负载下，Mooncake 对比原生 vLLM、vLLM + Prefix Caching 与 vLLM + Chunked Prefill 均呈现压倒性优势：

![讲义 Slide 20：Conversation、Tool&Agent 与 Synthetic 三类负载下 Mooncake 相对 vLLM 变体的有效请求容量对比](assets/slides/lec28-mooncake-ktransformers/slide-20.jpg)

| 负载类型 | TBT 100 ms（Threshold I）增益 | TBT 200 ms（Threshold II）增益 | TBT 300 ms（Threshold III）增益 | 相对 Mooncake（1.0×）的 Prefill GPU 耗时倍数（vLLM / Prefix / Chunked） |
| :--- | :--- | :--- | :--- | :--- |
| **Conversation（多轮对话）** | **+498%** | **+157%** | **+59%** | `1.56×` / `1.43×` / `1.90×` |
| **Tool & Agent（工具调用）** | **+64%** | **+42%** | **+22%** | `2.12×` / `1.40×` / `2.68×` |
| **Synthetic（合成长上下文）** | **+62%** | **+40%** | **+28%** | `2.76×` / `2.59×` / `3.33×` |

得益于全局缓存命中率显著高于单机本地缓存，Mooncake 整体节省了 **29%–61% 的 GPU 计算成本**（Slide 21）。

#### （2）开源生态演进与主流引擎集成（Slides 22–23, 28–31）

Mooncake 从 2024 年 3 月扛住 Kimi 爆火流量起步，历经 2024 年 6 月技术报告引发行业热议、2024 年 11 月正式开源并落地阿里云与蚂蚁集团，于 2025 年 2 月斩获 **USENIX FAST 2025 Best Paper Award**，并成为全球主流推理基础设施的核心组件（Slides 22–23）：

- **NVIDIA Dynamo**：黄仁勋在 **GTC 2025 Keynote** 重点推出的分布式推理系统，其架构设计明确受到 Mooncake 启发并公开致谢；
- **vLLM**：全球部署最广泛的推理引擎之一，其分布式分离推理与 KV 传输构建在 Mooncake 之上；
- **SGLang**：xAI 推理引擎及 DeepSeek 开源推理核心底座，与 Mooncake 团队深度联合开发分布式架构。

在 **SGLang + HiCache + Mooncake** 的深度集成中，三项系统工程落地尤为关键（Slides 28–30）：

1. **HiCache 分层缓存与 Page-First Layout（Slide 28，Zhiqiang et al.）**：
   - 将 SGLang 原有的 `RadixTree` 扩展为 **`HiRadixTree`**，每个前缀节点维护 `[Token_ids]: {GPU_indices, CPU_indices, hit_count, ...}`，由 `Cache Controller` 统一调度 GPU HBM ↔ CPU DRAM ↔ External Storage（Mooncake）三级迁移；
   - **关键布局转换（Page-First Layout）**：GPU 显存中通常采用 **Layer-first** 排布（每一层连续存放 Page A, B, ...），便于单层 Attention 内核合并访存；但如果按 Layer-first 直接向主机内存或远端 RDMA 传输单个 Page，需要发起 $L$ 次（如 61–80 次）零碎小传输。HiCache 在主机侧转为 **Page-first Host Memory Pool**（同一个 Page A 的 Layer 0, Layer 1, ..., Layer $L-1$ 连续存放），从而将每个 Page 打包为一次大块连续 I/O 与 Mooncake 零拷贝交互。

![讲义 Slide 28：SGLang HiCache 架构（HiRadixTree + Cache Controller）及 GPU Layer-first 到 Host Page-first 的内存布局转换](assets/slides/lec28-mooncake-ktransformers/slide-28.jpg)

2. **96 卡 DeepSeek-V3/R1 大规模 EP + PD 分离实战（Slide 29）**：
   - SGLang 联合 Mooncake 提供了业界首个开源的 96 GPU DeepSeek-V3/R1 大规模专家并行 + PD 分离实现：采用 **3 个 Prefill 节点（EP32）+ 9 个 Decode 节点（EP72）**，结合 **DeepEP + EPLB（专家并行负载均衡）** 与 **Double Batch Overlap（双批计算通信重叠）**；
   - 性能几乎追平 DeepSeek 官方博客数据：单节点达 **52.3k input tokens/s**、**22.3k output tokens/s**，相比传统纯 TP16 部署输出吞吐最高提升 **5×**。

3. **蚂蚁集团多轮通用问答生产验证（Slide 30）**：
   - 在 DeepSeek-R1-671B PD 分离集群上评测 10 轮多轮对话：纯 GPU 缓存（GPU only）从第 2 轮起命中率暴跌至 20% 以下、第 4 轮后趋近于 0%；仅加本地主机内存（`+ L2`）在第 4 轮后同样迅速淘汰、Avg TTFT 飙升至 >4 s；接入 **`+ L3 Mooncake`** 后，10 轮对话命中率持续攀升并稳定在 **80%–88%**，Avg TTFT 平稳维持在 <0.8 s，**平均 TTFT 相比全量重算降低 84%**。

![讲义 Slide 30：蚂蚁集团在 DeepSeek-R1-671B 上对比 GPU only、+L2 与 +L3 Mooncake 的多轮 TTFT 与缓存命中率实测](assets/slides/lec28-mooncake-ktransformers/slide-30.jpg)

4. **拓展至强化学习（RL）后训练：Mooncake P2P Store（Slide 31）**：
   - 大模型 RL（如 GRPO/PPO）训练中，Trainer Workers（Megatron Sidecar）每完成一次梯度更新，就必须将百 GB 级 Policy 权重快速广播给 Rollout Workers（vLLM Sidecar），同时长轨迹采样常采用 **Partial Rollout**（按长度截断保存中间 KV 与轨迹至 Replay Buffer）；
   - 借助 Mooncake P2P Store 与开源 **`MoonshotAI/checkpoint-engine`**，通过共享内存、etcd 元数据协调与跨 Pod RDMA 直传，实现秒级 Checkpoint 权重同步与 KV 状态恢复。

---

## 三、本地异构推理的物理动机与 KTransformers 卸载策略

前两节讨论了数据中心多机集群如何利用 Mooncake 榨干闲置内存与 RDMA 带宽。当视角转向**单机或小规模本地工作站**部署 671B DeepSeek-V3/R1 或 1T Kimi-K2 时，另一场由模型架构引发的硬件拐点正在重塑系统设计（Slides 32–37）。

### 1. 开源模型全面 MoE 稀疏化与纯 GPU 部署墙

- **架构全面转向稀疏 MoE（Slides 33–34）**：开源大模型排行榜前 10 名已从早期「仅 2/10 为 MoE」迅速演变为「**10/10 全部为 MoE**」。MoE 将原本稠密的单一巨型 FFN 矩阵拆分为数百个小型专家矩阵（如 DeepSeek-V3 每层 256 个路由专家），每个 Token 仅动态激活其中 **6–8 个**。
- **纯 GPU 门槛失控（Slide 35）**：随着总参数量跃升至数百 B 乃至 1T，纯 GPU 方案即使仅做推理也从 1× RTX 4090 暴涨至 4× A100、8× H20，彻底超出了绝大多数科研实验室、中小企业与个人开发者的预算。

### 2. CPU DRAM 为何天然适配稀疏 MoE？

将一张数据中心 GPU（A100 80GB）与一台单路/双路服务器 CPU 内存子系统（Xeon SPR + 8×DDR5-4800）并置对比，即可看清两者的结构性互补（Slide 36）：

![讲义 Slide 36：NVIDIA A100 与 Xeon SPR + 8×DDR5-4800 的带宽单价与容量单价定量对比](assets/slides/lec28-mooncake-ktransformers/slide-36.jpg)

| 对比维度 | NVIDIA A100（80 GB） | Xeon SPR + 8×DDR5-4800（512 GB） | 倍数比与架构含义 |
| :--- | :--- | :--- | :--- |
| **硬件规格与示意价** | 80 GB VRAM，2 TB/s，> \$15,000 | 8×64 GB DRAM，8×40 GB/s = 320 GB/s，~\$8,000 | 单台 CPU 主机提供 **6.4×** 内存容量、成本仅约一半 |
| **带宽单价（Bandwidth Cost）** | **\$7.5 / (GB/s)** | \$25 / (GB/s) | GPU 带宽性价比领先约 **3.3×**，适合高频密集访存算子 |
| **容量单价（Capacity Cost）** | \$187 / GB | **\$15.6 / GB** | CPU DRAM 容量性价比领先约 **12×**，完美承接低激活率稀疏权重 |

### 3. 算术强度感知卸载策略（Arithmetic Intensity-Aware Offloading）

如果把整个模型都留在 GPU 会爆显存，如果全部卸载到 CPU 又会被 320 GB/s 带宽拖死。**KTransformers** 的破局钥匙是按算子的**算术强度（Arithmetic Intensity）与参数占比**精细划分驻留设备（Slide 37）。以 **DeepSeek-V3（671B，128K 上下文）** 为例：

| 算子类别 | 总占用体量（671B, 128K） | 算术强度等级 | 放置设备 | 卸载优先级 |
| :--- | :--- | :--- | :--- | :--- |
| **MLA Attention**（含 KV Cache） | **~5B**（128K Context） | **High（高）** | 单张 GPU | 最低（死守 GPU） |
| **Norm & Linear & Shared Experts** | **~17B** | **Medium（中）** | 单张 GPU | 次之（尽量留 GPU） |
| **Routed Experts（路由专家）** | **~654B**（占总参数 **97%+**） | **Low（低）** | **卸载至 CPU DRAM** | **最高（优先卸载）** |

严格卸载优先级序列为：

$$\text{Offload Priority}:\quad \mathbf{Routed\ Experts} \;>\; \mathbf{Shared\ Experts} \;>\; \mathbf{MLA\ Attention}$$

<div class="formula-card">
<div class="box-label">核心推导 · 为什么 Routed Experts 的算术强度比 Shared Experts 低数十倍？</div>

设当前前向批次（含并发请求或 Prefill 序列）总计包含 $T$ 个 Token，MoE 层共有 $E$ 个路由专家，每个 Token 激活 Top-$k$ 个路由专家，且路由器负载均衡。同时设模型隐藏维度为 $d$，单个专家权重矩阵（如 SwiGLU 的 Gate/Up/Down 三个矩阵）参数量为 $\phi_e$，每参数占 $b_w$ 字节：

1. **Shared Experts（或稠密 Linear）的算术强度**：
   全部 $T$ 个 Token 均流经同一个共享专家权重，每个权重元素被复用 $T$ 次：
   $$\mathrm{AI}_{\text{shared}} \approx \frac{2 \cdot \phi_e \cdot T}{\phi_e \cdot b_w} = \frac{2T}{b_w}$$
   当 $T = 128$、BF16（$b_w = 2$）时，$\mathrm{AI}_{\text{shared}} \approx 128\text{ FLOP/Byte}$；若在 Prefill 阶段 $T = 2048$，则高达 $2048\text{ FLOP/Byte}$，属于典型的高密度计算，放在 GPU 上收益极高。

2. **Routed Experts（路由专家）的算术强度坍塌**：
   全部 $T$ 个 Token 的路由总命中次数为 $k \cdot T$，均匀分摊到 $E$ 个专家上，**平均每个路由专家仅分到 $T_e = \frac{k}{E} T$ 个 Token**。因此单个路由专家矩阵的有效算术强度为：
   $$\mathrm{AI}_{\text{routed}} \approx \frac{2 \cdot \phi_e \cdot T_e}{\phi_e \cdot b_w} = \frac{k}{E} \cdot \frac{2T}{b_w} = \frac{k}{E} \cdot \mathrm{AI}_{\text{shared}}$$
   代入 DeepSeek-V3 参数（$E = 256,\; k = 8$），算术强度直接乘以衰减因子：
   $$\frac{k}{E} = \frac{8}{256} = \frac{1}{\mathbf{32}}$$
   - 在 Decode 阶段（小批量 $T = 1\text{–}8$），任意被选中的路由专家几乎只服务 **1 个 Token**（$\mathrm{AI}_{\text{routed}} \approx 1\text{ FLOP/Byte}$），彻底处于访存受限区，放在 GPU 上除了霸占 **654B 级天价显存**外毫无算力优势；
   - 将这 97% 体积的冷权重卸载到容量便宜 12× 的 CPU DRAM，同时把仅占 ~22B 空间却承载极高算术强度的 MLA Attention、Shared Experts 与线性投影全部留在单张消费级/单卡 GPU 上，正是异构硬件与稀疏模型架构的完美共振。

</div>

---

## 四、KTransformers 核心系统技术：Prefill 与 Decode 极致优化

确定「GPU 算密集 + CPU 算稀疏路由专家」的划分后，系统在 Prefill 与 Decode 两个阶段暴露出截然不同的工程瓶颈。KTransformers 针对性地构建了一整套端到端异构优化栈（Slide 39）：

| 推理阶段 | 核心系统瓶颈（Challenges） | KTransformers 关键解法（Solutions） |
| :--- | :--- | :--- |
| **Prefill（计算密集）** | CPU 成为大批量路由专家矩阵乘的绝对算力瓶颈 | **Intel AMX 高级矩阵扩展指令集** + 缓存分块感知（Tiling-aware）定制 GEMM 内核 |
| **Decode（延迟与带宽密集）** | ① CPU-GPU 协同与 Kernel 发射开销巨大<br>② 多路服务器跨 NUMA 内存访问延迟高<br>③ CPU 与 GPU 串行交替执行、无流水重叠 | ① **CUDA Graph** 全前向捕获消除发射墙<br>② **NUMA-aware Tensor Parallel** 本地化权重切片<br>③ **Expert Deferral（专家延迟执行）** 实现 CPU/GPU 并发 |

### 1. Prefill 优化：Intel AMX 指令集与多级分块 GEMM 内核

#### （1）Intel AMX 为何比 AVX-512 快精确 8 倍？（Slide 40）

传统 CPU 推理框架（如 Llama.cpp）依赖 SIMD 向量指令（AVX2 / AVX-512），而第四代及以上 Intel Xeon（Sapphire Rapids / Emerald Rapids）在每个物理核心内置了专用的二维矩阵加速引擎 **Intel AMX**（Advanced Matrix Extensions）：

![讲义 Slide 40：AVX-512 VNNI 与 Intel AMX 在 INT8 矩阵乘法上的每周期单核吞吐对比（256 vs. 2048 OPS/cycle/core）](assets/slides/lec28-mooncake-ktransformers/slide-40.jpg)

<div class="formula-card">
<div class="box-label">核心推导 · AVX-512 VNNI 与 Intel AMX 单核 INT8 峰值吞吐对比</div>

1. **AVX-512 VNNI（1D 向量点积）**：
   每条 FMA 向量指令处理长度为 $64$ 字节（即 64 个 INT8 元素）的行向量与列向量点积累加（$1 \times 64$ 乘以 $64 \times 1$），包含 $64$ 次乘法与 $64$ 次加法，共 $2 \times 64 = 128\text{ OPS/cycle/FMA}$。单核具备 2 个 512-bit FMA 执行单元，因此峰值吞吐为：
   $$P_{\text{AVX-512}} = 2 \times 128 = \mathbf{256\text{ OPS/cycle/core}}$$

2. **Intel AMX（2D Tile 矩阵乘加 `TDPBSSD`）**：
   AMX 提供 8 个二维 Tile 寄存器（每个最大 $16\text{ 行} \times 64\text{ 字节} = 1\text{ KB}$）。单条 Tile 矩阵乘指令直接将 $A \in \mathbb{Z}_8^{16 \times 64}$ 与 $B \in \mathbb{Z}_8^{64 \times 16}$ 相乘并累加至 $C \in \mathbb{Z}_{32}^{16 \times 16}$，总操作数为：
   $$\text{OPS}_{\text{inst}} = 2 \times 16 \times 16 \times 64 = \mathbf{32{,}768\text{ OPS}}$$
   该指令在 AMX 专用矩阵单元上的发射吞吐间隔为 **16 cycles/core**，故单核每周期峰值算力达到：
   $$P_{\text{AMX}} = \frac{32{,}768\text{ OPS}}{16\text{ cycles}} = \mathbf{2{,}048\text{ OPS/cycle/core}}$$

3. **理论加速比**：
   $$\frac{P_{\text{AMX}}}{P_{\text{AVX-512}}} = \frac{2{,}048}{256} = \mathbf{8\times}$$

</div>

#### （2）AMX Tiling-aware GEMM 内核与实测表现（Slides 41–42）

仅仅调用 PyTorch 原生 AMX 算子（如 Fiddler 所做）远不能发挥硬件极限——MoE 专家矩阵尺寸偏小、不同专家分到的 Token 数高度不均，且默认行主序布局会导致频繁的 L1/L2/L3 缓存缺失与 Tile 重排开销。KTransformers 手写了**面向缓存层级与 AMX Tile 尺寸对齐的 5 级分块 GEMM 内核**（Slide 41）：

- 将输入激活与专家权重预先按 AMX Tile 块（$16 \times 64$）重排（Offline Weight Repacking），通过细粒度 **Task Scheduler** 将不同专家的分块任务动态派发给 CPU 线程池；
- 嵌套 4 层缓存循环（Loop 1–4 分别匹配 DRAM → L3 → L2 → L1 及 8 个 AMX 寄存器 Tile `0–7` 的累加复用），最大化寄存器与各级 Cache 命中率；
- **单颗 Xeon 4 代 CPU 实测算子吞吐**：BF16 GEMM 突破 **20 TFLOPS**（峰值约 23 TFLOPS），INT8/INT4 GEMM 突破 **37 TOPS**（峰值超 45 TOPS）。

![讲义 Slide 41：KTransformers AMX 缓存分块感知 GEMM 调度与单颗 Xeon 4 代 CPU 的 BF16 / INT8-INT4 实测吞吐](assets/slides/lec28-mooncake-ktransformers/slide-41.jpg)

在端到端 Prefill 评测中（覆盖 DeepSeek-V3 BF16/INT4、DeepSeek-V2 BF16/INT8、Qwen2-MoE BF16/INT8 及 32–8192 Prompt 长度，Slide 42），KTransformers 取得跨越式领先：

- 相比未使用 AMX 内核的 **Llama.cpp** 快高达 **19.74×**；
- 相比使用次优 PyTorch 原生 AMX 内核的 **Fiddler** 快高达 **5.88×**（在 DeepSeek-V3 INT4 上 Prefill 速度超过 **500 tokens/s**，在 Qwen2 INT8 上接近 **2,500 tokens/s**）。

![讲义 Slide 42：KTransformers 在六组 MoE 模型与不同 Prompt 长度下的端到端 Prefill 速度对比](assets/slides/lec28-mooncake-ktransformers/slide-42.jpg)

### 2. Decode 优化三板斧：CUDA Graph、NUMA-TP 与 Expert Deferral

进入逐字生成的 Decode 阶段，算力不再是瓶颈，**发射延迟、跨 NUMA 带宽损耗与异构设备空等**成为决定 TBT 的三大杀手（Slides 43–47）。

#### （1）CUDA Graph 消除 CPU-GPU 协同发射墙（Slide 43）

- **痛点**：剖析显示，**Fiddler** 与 **Llama.cpp** 每解码生成**单个 Token** 就需要分别发射约 **7,000 个** 与 **3,000 个** CUDA Kernel；仅 CPU 端 Kernel Launch 调度开销就吞噬了总解码时间的 **73%**（Fiddler）与 **21%**（Llama.cpp）。
- **解法**：KTransformers 将完整前向计算路径捕获为 **CUDA Graph**，将数千次零碎 Kernel 发射合并为单次图提交；同时在框架层面精细改造控制流，**规避所有会破坏图连续性的 CPU 同步断点**（如隐式 Host-Device 同步、动态控制流分支）。

#### （2）NUMA-aware Tensor Parallel 消除跨节点内存墙（Slide 44）

- **痛点**：现代服务器普遍配备双路甚至四路 CPU，构成多个 **NUMA（非统一内存访问）节点**。若某 NUMA 节点上的 CPU 核心通过 UPI/xGMI 互联去读取另一 NUMA 节点内存中的专家权重，访问延迟剧增且有效内存带宽腰斩。
- **解法**：采用 **NUMA 感知张量并行**——在加载模型时即把每个专家的权重沿隐藏维切分，并强制绑定分配至对应 NUMA 节点的本地内存；推理时每个 NUMA 节点内的专属线程池只计算本地权重切片，仅在层末尾汇总极小体积的激活向量（几 KB 量级），几乎彻底消灭跨 NUMA 权重搬运。

#### （3）Expert Deferral（专家延迟执行）实现 CPU-GPU 并发流水（Slides 45–46）

即使把单层 CPU 计算压缩到极致，传统同步执行下 CPU 与 GPU 依然处于严格**串行交替**状态（Slide 45）：

```text
【传统串行交替执行】
GPU: [ Attn_L + Gate_L + Shared_L ] ········ Wait (闲置) ········ [ Sync ] [ Attn_{L+1} ... ]
CPU: ········ Idle (闲置) ········· [ Routed Experts a, b, c, d ] ········ Idle (闲置) ········

【KTransformers Expert Deferral 并发执行】
GPU: [ Attn_L + Gate_L + Shared_L ] ····· Wait (大幅缩短) ····· [ Sync ] [ Attn_{L+1} + Gate_{L+1} + Shared_{L+1} ]
CPU: [ 上层延迟专家 ]             [ 本层即时专家 a, b ]                [ 本层延迟专家 c, d ] ──► 合并至下一层残差流
```

**核心洞察**：Transformer 残差连接具有天然的加性特征（$h_{l+1} = h_l + \text{Attn}_l + \text{Shared}_l + \sum_{i=1}^k w_i E_i(h_l)$）。如果将当前层路由权重较低的 $d$ 个路由专家（如 $c, d$）的计算**推迟一个阶段**——让 GPU 拿到前 $k - d$ 个高权重即时专家（Immediate Experts，如 $a, b$）的结果后**立刻进入第 $l+1$ 层的 Attention / Gate / Shared 计算**，而 CPU 同时并行算完第 $l$ 层被推迟的 $d$ 个专家并加回残差流——原本在 GPU 计算期白白空转的 CPU 时间片被完全填满！

那么每层究竟应该推迟多少个专家（$d$）？Slide 46 从**解码加速比**与**模型精度损失**两个维度给出了精确的实验与理论边界：

![讲义 Slide 46：Expert Deferral 推迟专家数（0 至 8）对单层时间线加速比及 6 项权威基准精度的影响](assets/slides/lec28-mooncake-ktransformers/slide-46.jpg)

1. **考量一：解码加速比的饱和拐点（左图，每层激活 $k = 8$ 个专家）**：
   - `8 Immediate + 0 Deferred`：总耗时 ~2,800 μs（CPU 在前 ~680 μs 完全空闲）；
   - `6 Immediate + 2 Deferred`：耗时下降 **19%**（CPU 仍留有短暂间隙）；
   - **`5 Immediate + 3 Deferred`**：耗时下降 **26%**，此时延迟专家刚好完全填满 GPU Attention + Shared 的时间窗，**CPU 达到 100% 饱和**；
   - `4 Immediate + 4 Deferred`：耗时仍为下降 **26%**——继续推迟已无法带来任何额外加速（因为 CPU 算 8 个专家的总时间构成物理下界）。

2. **考量二：模型精度退化悬崖（右图热力表，Baseline Average = 66.4）**：

| 延迟专家数 $d$（保留即时专家 $8-d$） | Coding (68.8) | Data Analysis (57.8) | Inst. Following (82.6) | Language (46.3) | Math (71.7) | Reasoning (71.5) | **Average (66.4)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$d = 1$**（保留 7） | -0.1% | +0.2% | +0.3% | -0.0% | +0.2% | +0.4% | **+0.2%** |
| **$d = 2$**（保留 6） | +0.1% | +0.3% | -0.0% | -0.1% | +0.4% | -0.2% | **+0.1%** |
| **$d = 3$**（保留 5，最优饱和点） | +0.4% | +0.4% | +0.2% | +1.2% | +0.1% | -0.4% | **+0.2%** |
| **$d = 4$**（保留 4） | +1.1% | +0.0% | -0.2% | +1.0% | -0.1% | -0.3% | **+0.2%** |
| **$d = 5$**（保留 3） | +0.7% | +0.6% | +0.1% | +0.4% | -0.2% | -0.9% | **+0.1%** |
| **$d = 6$**（保留 2，安全底线） | -0.6% | +1.0% | -0.2% | +0.5% | -1.6% | -1.6% | **-0.5%** |
| **$d = 7$**（保留 1，精度崩塌） | -4.7% | +1.0% | -0.5% | +0.9% | -4.7% | -2.2% | **-1.9%** |
| **$d = 8$**（保留 0，严重失真） | **-11.2%** | -2.4% | -1.8% | +0.4% | **-13.4%** | **-9.4%** | **-6.7%** |

<div class="intuition-box">
<div class="box-label">工程黄金配置法则（Balanced Configuration）</div>

**仅推迟刚好足以打满 CPU 空闲窗口的最少专家数，同时每层严格保留至少 2 个非延迟（Immediate）专家以保护模型精度。** 在 $k = 8$ 的 DeepSeek-V3 上，取 $d = 2\text{–}3$ 既拿满了 CPU/GPU 并行的全部 26% 单层时间削减红利，又使 6 项综合精度波动维持在 `+0.1% ~ +0.2%` 的统计无损区间。

</div>

#### （4）Decode 端到端性能汇总（Slide 47）

在 BF16/FP16 与量化（INT4/INT8）六组模型评测中（Slide 47）：
- **全精度无损实现（未开启 Expert Deferral）**：比 **Llama.cpp** 快高达 **1.92×**，比 **Fiddler** 快高达 **4.09×**；
- **叠加 Expert Deferral**：再提供高达 **1.45×** 的额外加速（DeepSeek-V3 INT4 单卡+CPU 达 ~23 tokens/s，DeepSeek-V2 INT8 达 ~25 tokens/s，Qwen2 INT8 突破 **44 tokens/s**）。

![讲义 Slide 47：KTransformers 与 Llama.cpp、Fiddler 在 BF16/FP16 与量化模型上的端到端 Decode 速度对比](assets/slides/lec28-mooncake-ktransformers/slide-47.jpg)

### 3. 开源演进路线与下一代前沿：Sparse Attention

KTransformers 自 2024 年 7 月首次开源（单 GPU + 136 GB DRAM 跑通 DeepSeek-V2）以来迅速成长为 GitHub Top 0.01% 项目（**15K+ Stars**），并成为 **Qwen** 与 **Kimi K2** 等 SOTA 开源模型的官方首发合作伙伴（Slides 48–49）：
- **2024.08**：支持 1M 级超长上下文；
- **2025.02**：单 GPU + 382 GB DRAM 本地运行 671B DeepSeek-V3/R1；
- **2025.04–05**：支持多并发 Batch Size 与自研 AMX CPU 算子内核；
- **2025.10**：深度集成进 **LLaMA-Factory** 与 **SGLang** 等主流生态。

面向未来，讲义指出了架构稀疏化的第二波浪潮——**Sparse Attention（稀疏注意力，Slide 50）**：正如 FFN 从单一巨型矩阵演进为「数百个小专家、每次仅激活 6–8 个」的 Sparse MoE，超长上下文下的 Full Attention 也正演进为「将海量 KV Cache 划分为数百个小 Chunk、每次仅按需检索扫描少数关键 Chunk」的 Sparse Attention。这一架构演进将使 KV Cache 同样具备极低激活率特征，从而与 CPU/DRAM/SSD 异构存储形成新一轮软硬协同红利。

---

## 五、全栈实战：KTransformers × LLaMA-Factory 本地微调与 × SGLang 混合推理

课程最后一部分给出完整的工程实操路径：如何用**消费级 GPU（如 RTX 4090）+ 服务器 CPU** 在本地完成 **671B DeepSeek-V3/R1** 与 **1T Kimi-K2** 的 LoRA 微调与高并发混合推理（Slides 51–69）。

### 1. KTransformers × LLaMA-Factory：本地超大模型 LoRA SFT

通过将 KTransformers 作为高性能后端引擎无缝接入 **LLaMA-Factory**（[LLaMA-Factory Issue #9266 ↗](https://github.com/hiyouga/LLaMA-Factory/issues/9266)），单台带大内存的消费级多卡工作站即可开展百亿至万亿参数模型的 LoRA 监督微调（Slides 52–56）。

![讲义 Slide 54：KTransformers 对比 HuggingFace 与 Unsloth 在 14B DeepSeek-V2-Lite 与 671B DeepSeek-V3 LoRA SFT 上的吞吐与显存占用](assets/slides/lec28-mooncake-ktransformers/slide-54.jpg)

#### （1）LoRA SFT 端到端基准数据（Slides 54, 56, 63）

| 模型规模 | GPU 显存占用（对比基线） | CPU 内存占用 | 端到端训练吞吐 | 硬件部署门槛跃迁 |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSeek-V2-Lite-14B** | **5–6.08 GB**（比 HF 32.12 GB 直降 **82%**；Unsloth 9.64 GB） | 30 GB RAM | **227.6–530.38 token/s**（比 HF 303.58 快 **1.8×**） | 4090 级 → 普通 PC 级 |
| **Qwen3MoE-235B** | **16 GB VRAM** | 455 GB DRAM | **34.4 token/s**（`512×8 / 119`） | 单张消费级显卡可微调 |
| **DeepSeek-V3/R1-671B** | **70 GB VRAM**（仅为 HF 1,400 GB 的 **5%**；Unsloth 不支持） | 1.2 TB RAM | **40.35 token/s** | H100 多机集群 → 多张 **RTX 4090** |
| **Kimi-K2-1T（1000B）** | **81 GB VRAM** | 2.1 TB RAM（或 1.9 TB + 200 GB swap） | **35.6–36.55 token/s**（`512×8 / 115`） | 消费级多卡 + 大内存服务器即可微调 |

#### （2）KT-FT 三大底层关键技术（Slides 61–63）

1. **Part I · KT-Attention (`KTLinearLora`，Slide 61)**：
   传统 PEFT 注入 `Lora.Linear` 会覆盖或破坏 KTransformers 的定制算子替换。`KTLinearLora` 将 **`KT_inject`**（量化/加速权重加载与推理特性）与 **`LoRA_inject`**（低秩可训练适配器分支）融合在同一算子类中，保留 FlashAttention Backward 并完整纳入 PyTorch 自动微分计算图。

2. **Part II · KT-MoE 定制 CPU 反向传播（Slide 62）**：
   如果让 PyTorch 原生自动微分追踪数百个路由专家的细粒度计算图（`Torch-MoE`），图构建与调度开销会直接击穿性能。**`KT-MoE`** 将整个 MoE 层的反向传播封装为自定义算子在 CPU 侧直接执行（对 PyTorch 计算图隐身，不展开零碎子节点），原生支持 **AMX / llamafile**、**NUMA 本地化**与 **Forward Cache**（复用前向缓存以省去反传重算）。在 Intel Xeon Platinum 8488C + 2×RTX 4090（48 GB VRAM）上实测：
   - **Forward**：`9.53 TFLOPS`，`50.6 ms / 层`；
   - **Backward**：`11.09 TFLOPS`，`67.4 ms / 层`。

![讲义 Slide 62：KT-MoE 封装 CPU 反向传播与原生 Torch-MoE 庞大自动微分计算图的对比及实测耗时](assets/slides/lec28-mooncake-ktransformers/slide-62.jpg)

3. **Part III · KT-multi-GPU（`KTrainer` & `KAccelerate`，Slide 63）**：
   DeepSeek-V3-671B 的非路由层与 LoRA 状态仍需约 70 GB 显存，必须横跨 2–4 张 24 GB RTX 4090。但原生 `transformers.Trainer` 在启动时默认尝试启用 DataParallel 或把整个模型强行搬运到单张 `cuda:0`。为此 KTransformers 构造了专用子类：
   - **`KTrainer`**：强制采用 **ModelParallel**，禁用 DataParallel，严格保持 KT 规则定义的跨卡层放置；
   - **`KAccelerate`**：仅将标量 `loss` 汇集至 `cuda:0` 执行归约，其余模型权重与中间激活张量全程留在原所属多张 GPU 上。

#### （3）四步定制 KTransformers-FT 完整实操配方（Slides 57–60）

- **Step 1 · 模型权重转换（Slide 57）**：`model_name_or_path` **必须指向 BF16 格式模型**。原生 FP8 的 DeepSeek-V3-671B（约 689 GB）或原生 INT4 的 Kimi-K2 需先利用官方脚本转换为 BF16 后再交由 KT 加载微调（14B BF16 约 32 GB）。
- **Step 2 · LoRA 与训练超参配置（Slide 58）**：

```yaml
### method
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 8                     # 推荐范围 [4, 8, 16, 32]：越大显存越高，越适配大规模数据
lora_target: all                 # 指定微调目标层（如 QKVO + shared experts + FFN），少选可省显存

### train
per_device_train_batch_size: 1   # 显存吃紧时保持 1，配合增大 gradient_accumulation_steps=16
gradient_accumulation_steps: 8
learning_rate: 1.0e-4
num_train_epochs: 3.0            # 若过拟合：增加 lora_dropout: 0.1 并将 epochs 降至 2
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
ddp_timeout: 180000000
resume_from_checkpoint: null
```

- **Step 3 · 自定义数据集接入（Slide 59）**：
  1. 按 Alpaca JSON 格式准备数据（每条包含 `instruction`、`input`、`output` 字段）；
  2. 在 `LLaMA-Factory/data/dataset_info.json` 中注册数据集名称与文件路径；
  3. 在训练 YAML 中替换 `dataset` 名称，确保 `template` 严格匹配预训练基座（如 `deepseek` / `deepseek3`），通过 `cutoff_len: 2048` 截断超长文本，调试期将 `max_samples` 设为 `100`、全量训练设为 `None`。

- **Step 4 · `kt_optimize_rule` YAML 算子替换规则（Slide 60）**：
  KTransformers 通过 YAML 正则规则将原生模型子模块无缝替换为异构高性能算子，并灵活将不同层分配至不同 CUDA 设备：

```yaml
### ktransformers（LLaMA-Factory 主配置入口）
use_kt: true
kt_optimize_rule: examples/kt_optimize_rules/DeepSeek-V3-Chat-sft-amx-multi-gpu.yaml
cpu_infer: 32
chunk_size: 8192

### kt_optimize_rule YAML 片段（按正则将 0–29 层放 cuda:0，30–69 层放 cuda:1）
- match:
    name: "^model\\.layers\\.(0|[1-9]|[12][0-9])\\.mlp\\.experts$"
  replace:
    class: ktransformers.operators.experts.KTransformersExperts
    kwargs:
      prefill_device: "cuda:0"
      prefill_op: "KExpertsTorch"
      generate_device: "cpu"
      generate_op: "KSFTExpertsCPU"    # 支持 SFT 反向传播的专家并行算子
      out_device: "cuda:0"
      backend: "AMXInt8"               # 可选 "AMXInt8" / "AMXBF16" / "llamafile"（默认）
  recursive: False                     # 不再递归注入子模块

- match:
    name: "^model\\.layers\\.([3456][0-9])\\.mlp\\.experts$"
  replace:
    kwargs:
      out_device: "cuda:1"             # 后半段层绑定至第二张 GPU
```

下表汇总了 Slide 60 列出的部分 KTransformers 支持替换算子与可选后端：

| 匹配模块类型 | 替换类（Replace Class） | 可选底层后端（Backends） | 工程说明 |
| :--- | :--- | :--- | :--- |
| **Linear** | `KTransformersLinear` | `KLinearMarlin` / `KLinearTorch` / `KLinearCPUInfer` / `KLinearFP8` | 分别对应 Marlin GPU 量化核、PyTorch、llamafile CPU 与 Triton FP8 GEMM（需 GPU 原生支持 FP8） |
| **Experts** | `KTransformersExperts` | `KExpertsTorch` / `KExpertsMarlin` / `KExpertsCPU` / `KSFTExpertsCPU` | 覆盖 PyTorch、Marlin GPU 专家、llamafile/AMX CPU 推理及 SFT CPU 反传 |
| **Attention** | `KDeepseekV2Attention` | `KDeepseekV2Attention` | 针对 DeepSeek MLA 的吸收/融合高效实现 |
| **MoE / Model / RoPE** | `KMistralSparseMoEBlock` / `KDeepseekV2MoE` / `KDeepseekV2Model` / `KQwen2MoeModel` / `RotaryEmbedding` / `YarnRotaryEmbedding` | 对应架构定制实现 | 完整适配 DeepSeek-V2/V3、Qwen2/Qwen3 MoE 及 YaRN 长上下文位置编码 |

### 2. KTransformers × SGLang：多卡 CPU/GPU 混合推理引擎实战

单卡 + CPU 的原生 KTransformers 虽然大幅压低了门槛，但在并发数上升时，CPU 内存带宽依然构成瓶颈。将 KTransformers 集成进 **SGLang**（[SGLang Issue #11425 ↗](https://github.com/sgl-project/sglang/issues/11425)）后，系统升级为 **Multi-GPU Hybrid Serving Engine**（Slides 64, 66）：

- **双层混合加速架构**：GPU 间执行 **Multi-GPU Tensor Parallelism**，同时引入 **CPU/GPU Hybrid Expert Parallelism**——利用多张 GPU 富余的显存缓存**更多高频热专家**，直接削减落在 CPU 内存带宽瓶颈上的专家读取次数；
- **多卡并发扩展实测（Slide 66）**：在 **8× NVIDIA L20 GPU + 双路 Intel Xeon Gold 6454S** 上部署 **DeepSeek-V3（INT4）**（输入 128 tokens、输出 512 tokens）：
  - `Concurrency = 1`：1 GPU+CPU `24.9` → 2 GPU `25.2` → 4 GPU `28.7` → 8 GPU `31.5 tokens/s`；
  - `Concurrency = 8`：1 GPU+CPU `41.2` → 2 GPU `47.9` → 4 GPU `70.3` → 8 GPU **`150.3 tokens/s`**，8 卡配置相比 1 卡实现 **264% 吞吐增益**！

![讲义 Slide 66：原生单卡 KTransformers 解码加速对比与 SGLang + KTransformers 多卡混合推理吞吐扩展实测](assets/slides/lec28-mooncake-ktransformers/slide-66.jpg)

#### 生产部署与压测三步实操（Slides 67–69）

**Step 1 · 准备模型权重（Slide 67）**
- **方式一（直接下载预量化权重）**：从 ModelScope（`https://modelscope.cn/profile/ApproachingAI2024`）获取已转换好的 CPU/GPU 混合权重；
- **方式二（从 HuggingFace 自行转换）**：下载原始权重后，运行 `kt-kernel/scripts/convert_cpu_weights.py` 生成 AMX/CPU 友好布局的量化权重。

**Step 2 · 启动 SGLang + KTransformers 服务与参数调优（Slide 68）**

```bash
CUDA_VISIBLE_DEVICES=1,2 python -m sglang.launch_server \
  --host 0.0.0.0 \
  --port 8000 \
  --model /mnt/data/models/Qwen3-235B-A22B-Instruct-2507 \
  --kt-weight-path /mnt/data/models/Qwen3-235B-A22B-Instruct-2507-INT8 \
  --kt-method AMXINT8 \
  --kt-cpuinfer 64 \
  --kt-threadpool-count 2 \
  --kt-num-gpu-experts 1 \
  --kt-max-deferred-experts-per-token 2 \
  --mem-fraction-static 0.92 \
  --chunked-prefill-size 2048 \
  --served-model-name Qwen3-235B-A22B \
  --enable-mixed-chunk \
  --max-running-requests 4 \
  --max-total-tokens 512 \
  --tensor-parallel-size 2 \
  --enable-p2p-check \
  --disable-shared-experts-fusion
```

核心调优参数速查表（性能调优 vs. CUDA OOM 防护）：

| 参数类别 | CLI 标志 | 调优机理与工程建议 |
| :--- | :--- | :--- |
| **KT 性能 / 精度** | `--kt-method` | 追求更高吞吐选 `AMXINT4`，追求更高精度选 `AMXINT8`；非 AMX CPU 选 `LLAMAFILE` |
| **KT 性能 / 精度** | `--kt-cpuinfer` | 分配的 CPU 计算核数；核数越多，MoE CPU 侧吞吐越高 |
| **KT 性能 / 精度** | `--kt-threadpool-count` | 严格设为物理 **NUMA 节点数**（如双路服务器设 `2`），激活 NUMA 本地化切分 |
| **KT 性能 / 精度** | `--kt-num-gpu-experts` | 每层常驻 GPU 的热专家数；越多计算越快，但 GPU 显存占用线性增加 |
| **KT 性能 / 精度** | `--kt-max-deferred-experts-per-token` | 每 Token 最大延迟专家数（如 `2`），按前文法则平衡并发加速与精度 |
| **SGLang 防 OOM** | `--mem-fraction-static` | 静态显存预留比例；若发生 OOM，调小此值以收缩 KV Cache 显存池 |
| **SGLang 防 OOM** | `--chunked-prefill-size` | Prefill 阶段若 OOM，将其下调至 `2048` 或 `4096` 以降低峰值激活显存 |
| **SGLang 防 OOM** | `--max-running-requests` | Decode 阶段若 OOM，降低最大并发运行请求数 |
| **SGLang 防 OOM** | `--max-total-tokens` | 非超长 Prompt 场景可主动调低，限制并发 KV 总槽位数防 OOM |

**Step 3 · OpenAI 兼容接口调用与吞吐压测（Slide 69）**

服务拉起后自动暴露标准 OpenAI 兼容 `/v1/chat/completions` 接口，既可直接通过 HTTP POST 调用，也可使用 `sglang.bench_serving` 开展端到端延迟（E2E / TTFT / TPOT / ITL）与吞吐压测：

```python
import requests

server_host_address = "http://127.0.0.1:8000"
chat_completion_endpoint = f"{server_host_address}/v1/chat/completions"

request_headers = {"Content-Type": "application/json"}
request_payload = {
    "model": "Qwen3-235B-A22B",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Please introduce KTransformers."},
    ],
    "max_tokens": 256,
    "temperature": 0.7,
    "stream": False,
}

http_response = requests.post(chat_completion_endpoint, headers=request_headers, json=request_payload)
http_response.raise_for_status()
assistant_message_content = http_response.json()["choices"][0]["message"]["content"]
print(assistant_message_content)
```

```bash
# 使用 SGLang 内置压测脚本评估吞吐与分位尾延迟（Slide 69）
python -m sglang.bench_serving \
  --backend sglang \
  --host 127.0.0.1 \
  --port 30000 \
  --num-prompts 1000 \
  --model models/DeepSeek-R1-0528-GPU-weight
```

---

## 六、工程自测与深度推导

<details class="problem-details">
<summary>自测题 1：定量核算 Mooncake Transfer Engine 在 4×200 Gbps 与 8×400 Gbps RoCE 下的带宽利用率，并分析为何多网卡池化不可或缺</summary>
<div class="details-body">

1. **理论链路物理线速换算**（$1\text{ Byte} = 8\text{ bits}$）：
   - **4×200 Gbps RoCE**：总物理带宽为 $4 \times 200 / 8 = \mathbf{100\text{ GB/s}}$；Mooncake Transfer Engine 实测有效吞吐 **87 GB/s**，链路有效利用率高达 **$87\%$**（已逼近 RoCEv2 帧头、PFC 流控与 PCIe 协议开销下的硬件极限）。
   - **8×400 Gbps RoCE**：总物理带宽为 $8 \times 400 / 8 = \mathbf{400\text{ GB/s}}$；实测有效吞吐 **190 GB/s**，有效利用率约 **$47.5\%$**（此时瓶颈开始从单网口线速转向双路主机 PCIe Root Complex 与内存控制器聚合上限，仍足以在 $40 / 190 \approx 0.21\text{ s}$ 内完成 128K LLaMA3-70B 全量 KV 迁移）。
2. **为何必须做拓扑感知 + 多网卡池化**：
   - 传统单连接（Single QP / Single NIC）仅能吃到一张 200 Gbps 网卡的 $< 22\text{ GB/s}$，搬运 40 GB KV 需要近 $2\text{ s}$，直接击穿在线对话 TTFT SLO；
   - 如果不做拓扑感知路径选择，GPU 0 跨 CPU Socket 借道挂在另一个 NUMA 节点的网卡发包，会触发 UPI 互联拥塞，导致有效带宽暴跌 30%–50%。

</div>
</details>

<details class="problem-details">
<summary>自测题 2：推导 KTransformers Expert Deferral 的最优推迟专家数公式 $d^*$，并检验 Slide 46 中「↓26% 时间」的物理上限</summary>
<div class="details-body">

设单层激活路由专家总数为 $k$，GPU 执行单层 `Attention + Gate + Shared Experts + Send/Sync` 的有效总时间为 $t_G$，CPU 执行单个路由专家的平均耗时为 $t_E$。

1. **无延迟（$d = 0$）单层串行总耗时**：
   $$T(0) = t_G + k \cdot t_E$$
2. **推迟 $d$ 个专家后的稳态流水单层耗时**：
   进入稳态后，当 GPU 执行第 $l$ 层的 $t_G$ 时，CPU 并发执行第 $l-1$ 层遗留的 $d$ 个延迟专家（耗时 $d \cdot t_E$），两者取最大值 $\max(t_G,\; d \cdot t_E)$；随后 GPU 等待 CPU 完成本层的 $(k - d)$ 个即时专家（耗时 $(k - d) \cdot t_E$）。故单层总耗时为：
   $$T(d) = \max(t_G,\; d \cdot t_E) + (k - d) \cdot t_E$$
   展开分段形式：
   - **当 $d \cdot t_E \le t_G$（GPU 侧仍有空闲余量）**：$T(d) = t_G + (k - d) \cdot t_E$，每多推迟 1 个专家，单层时间严格减少 $t_E$；
   - **当 $d \cdot t_E \ge t_G$（CPU 已 100% 饱和）**：$T(d) = d \cdot t_E + (k - d) \cdot t_E = k \cdot t_E$，总耗时锁定在 CPU 算完 $k$ 个专家的物理下界，继续增大 $d$ 毫无加速收益反而损伤模型精度。
3. **最优安全推迟数公式**：
   结合「每层至少保留 2 个即时专家保护精度」的经验底线，得到闭式配置准则：
   $$d^* = \min\!\left(\left\lceil \frac{t_G}{t_E} \right\rceil,\; k - 2\right)$$
4. **代入 Slide 46 实测时间线验算**：
   图中 $k = 8$，无延迟总耗时 $T(0) \approx 2{,}800\text{ }\mu\text{s}$，其中 GPU 阶段 $t_G \approx 720\text{ }\mu\text{s}$（对应前 ~720 μs CPU 空白），CPU 算 8 个专家总计 $8 t_E \approx 2{,}080\text{ }\mu\text{s}$（单专家 $t_E \approx 260\text{ }\mu\text{s}$）。于是：
   - 理论饱和推迟数：$\lceil 720 / 260 \rceil = \mathbf{3}$；
   - $d = 2$ 时减少时间比例：$\frac{2 \times 260}{2800} = \mathbf{18.6\%} \approx 19\%$；
   - $d = 3$ 时达到饱和物理极限，减少时间比例：$\frac{720}{2800} = \mathbf{25.7\%} \approx 26\%$，且 $d = 4$ 仍恒为 $26\%$——与 Slide 46 实测曲线分毫不差！

</div>
</details>

<details class="problem-details">
<summary>自测题 3：面对不同硬件预算与业务规模，如何在 DistServe（L24）、LMCache（L26）、Mooncake（本讲）与 KTransformers（本讲）之间选型与组合？</summary>
<div class="details-body">

| 系统 | 核心异构维度 | 最佳适用规模与场景 | 与其他系统的组合关系 |
| :--- | :--- | :--- | :--- |
| **DistServe（[L24](../lec24-disaggregated-pd/)）** | 同构/异构 GPU 间的 **P/D 阶段与并行策略分离** | 中大规模在线集群，严格双 SLO（TTFT/TPOT）下的 Goodput 优化 | 奠定 PD 分离放置算法理论基础，与 Mooncake 共享分离范式 |
| **LMCache（[L26](../lec26-lmcache/)）** | 独立多进程 AI 原生 KV 内存层（含 **CacheBlend 非前缀融合**与 **CacheGen 压缩**） | RAG、多文档拼接与跨引擎 KV 共享场景 | 可与 vLLM/SGLang 组合，底层跨机传输可直接对接 Mooncake Transfer Engine |
| **Mooncake（本讲上篇）** | **集群级 GPU + 闲置 CPU DRAM/SSD + 多网卡 RDMA 池化** | 超大规模长上下文 MaaS（如 Kimi、DeepSeek-R1 96 卡 EP+PD 分离）与 RL 权重高速同步 | 作为 SGLang / vLLM / NVIDIA Dynamo 的分布式 KV 存储与 RDMA 传输底座 |
| **KTransformers（本讲下篇）** | **单机/小集群 消费级 GPU + 多路大内存 AMX CPU 混合计算** | 预算受限的本地部署、企业私有化推理与 671B/1T 稀疏 MoE 本地 LoRA 微调 | 向下提供 AMX/NUMA 算子核，向上无缝接入 **SGLang**（推理）与 **LLaMA-Factory**（微调） |

</div>
</details>

<div class="takeaway">

**全讲核心结论**：异构硬件 LLM 服务的本质是**将不同算术强度与访存特征的子负载精准映射到性价比最高的硬件维度**。在超大规模云端集群中，**Mooncake** 通过「以分布式 KV Cache 池为核心的 PD 分离 + 拓扑感知多网卡 RDMA 零拷贝传输」，以低价闲置内存换取昂贵 GPU 算力（Kimi 吞吐 +75%、有效请求容量最高 +498%、GPU 计算成本降 29%–61%、SGLang HiCache 多轮 TTFT 降 84%）；在本地与私有化稀疏 MoE 场景下，**KTransformers** 抓住路由专家算术强度坍塌（低至共享专家的 $1/32$）与 CPU DRAM 容量便宜 12× 的结构红利，凭借 **Intel AMX 分块 GEMM（Prefill 最高 19.74×）**、**CUDA Graph + NUMA-TP + Expert Deferral（Decode 最高 4.09× × 1.45×）**，以及与 **LLaMA-Factory / SGLang** 的深度融合，把 671B DeepSeek-V3/R1 与 1T Kimi-K2 的微调与推理门槛拉入了消费级 GPU + 服务器 CPU 时代。

</div>
