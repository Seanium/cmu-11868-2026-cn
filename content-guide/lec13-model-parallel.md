<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 单卡显存墙与并行全景</div>
    <p>量化 Qwen 3.5 9B 的 150 GB 训练显存账本与 2.8T 参数扩展趋势，界定数据切分与模型切分的系统边界。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · 流水线并行与气泡压缩</div>
    <p>从朴素层间切分演进至 GPipe 微批次、梯度检查点重计算、PipeDream-Flush 1F1B 与 Megatron 交错式 1F1B 调度。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · 张量并行与通信最小化</div>
    <p>通过先列后行的分块矩阵代数，消除 FFN 与 Self-Attention 中间同步，将每层通信压至前反向各 2 次 AllReduce。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 3D 混合并行集群法则</div>
    <p>依据 NVLink 与跨节点网络带宽差，建立「节点内 TP、跨节点 PP、外层 DP 扩展」的定量配置与气泡衰减模型。</p>
  </div>
</div>

本讲聚焦单卡显存无法容纳完整模型时的核心分布式技术——**流水线并行**（Pipeline Parallelism, PP）与**张量并行**（Tensor Parallelism, TP），覆盖 GPipe、PipeDream-Flush 1F1B、Megatron-LM 张量切分与 3D 混合并行，以及 `torch.distributed.pipelining` 工程实现。前序数据并行与集合通信基础见 [Lecture 12 · 分布式数据并行 DDP](../lec12-data-parallel/)，后续专家并行与显存分片见 [Lecture 14 · 混合专家模型系统（MoE）](../lec14-moe/) 与 [Lecture 15 · ZeRO 显存优化](../lec15-zero/)，配套多卡训练实验见 [Assignment 5 · 分布式训练与微调](../hw5-distributed/)。

---

## 一、单卡显存墙与模型并行全景

### 1. 大语言模型参数规模的指数级演进（2017–2026）

过去十年间，前沿语言模型的参数量从千万级跃升至万亿级，增速远超单张 GPU HBM 显存容量的硬件演进（单卡容量从 16–32 GB 仅提升至 H100 的 80 GB）。以下完整梳理讲义呈现的代表性模型规模轨迹：

| 发布年份 | 代表模型 | 近似参数量级 | 架构 / 系统里程碑 |
| :---: | :--- | :---: | :--- |
| 2017 | **Transformer** | ~65M | 自注意力替代循环结构，奠定并行序列建模基础 |
| 2018 | **GPT-1** | ~117M | 生成式预训练 Decoder-only 范式 |
| 2019 | **GPT-2** | 1.5B | 首次突破十亿级参数，单卡 FP32 训练开始吃紧 |
| 2020 | **GPT-3** | 175B | 百亿至千亿级稠密模型，强制引入跨节点模型并行 |
| 2021 | **Gopher** | 280B | 大规模稠密 Transformer 集群训练 |
| 2022 | **PaLM** | 540B | 跨数千 TPU Pod 的 Pathways 混合并行 |
| 2023 | **GPT-4** | ~1.8T | 迈入万亿级参数规模 |
| 2024 | **LLaMA 3.1 / DeepSeek-V3** | 405B / 671B | 开源百亿级稠密模型与大规模稀疏 MoE 架构 |
| 2025 | **Qwen3 / Kimi K2** | 235B / 1T | 开源生态全面步入万亿参数时代 |
| 2026 | **DeepSeek-V4-Pro / Kimi K3** | ~1.5T / **2.8T** | 参数量逼近 3 万亿，必须依赖多维并行协同训练 |

### 2. 训练显存账本：为什么单张 H100 放不下 9B 模型？

即使面对仅 **9B（$9 \times 10^9$）** 参数的中等规模模型，全参数混合精度训练所需的显存也远超参数本身的存储体积。以 **Qwen 3.5 9B** 在 16-bit 混合精度（BF16/FP16 + FP32 Adam）下训练为例：

| 显存组成部分 | 理论系数（参数量 $\Phi$） | Qwen 3.5 9B 实算值 | 占比 | 物理来源与精度要求 |
| :--- | :---: | :---: | :---: | :--- |
| **模型参数**（Parameters） | $2\Phi$ | **18 GB** | 12.0% | 16-bit（2 bytes/param）前向/反向计算副本 |
| **参数梯度**（Gradients） | $2\Phi$ | **18 GB** | 12.0% | 16-bit（2 bytes/param）反向传播梯度缓冲 |
| **优化器状态**（Optimizer States） | $12\Phi$ | **~108 GB** | **72.0%** | FP32 主权重（$4\Phi$）+ Adam 一阶矩 $m_t$（$4\Phi$）+ 二阶矩 $v_t$（$4\Phi$） |
| **中间激活值**（Activations） | 取决于 $B, s, L, h$ | **6 GB** | 4.0% | 全部层的前向激活缓存（8k 上下文长度、`batch = 1`） |
| **单卡总显存需求** | $16\Phi + M_{\text{act}}$ | **150 GB** | 100% | **单卡 H100 仅 80 GB HBM**（直接 OOM，缺口 70 GB） |

<div class="formula-card">
<div class="box-label">核心方程 · 混合精度 Adam 训练静态显存界</div>

设模型参数量为 $\Phi$，在标准 FP16/BF16 混合精度配合 FP32 Adam 优化器训练时，单副本模型（不计激活值与临时通信缓冲区）的静态显存占用为：

$$M_{\text{static}} = \underbrace{2\Phi}_{\text{16-bit 参数}} + \underbrace{2\Phi}_{\text{16-bit 梯度}} + \underbrace{4\Phi}_{\text{FP32 主权重}} + \underbrace{4\Phi}_{\text{Adam } m_t} + \underbrace{4\Phi}_{\text{Adam } v_t} = 16\Phi \text{ bytes}$$

代入 $\Phi = 9 \times 10^9$：$M_{\text{static}} = 16 \times 9 \text{ GB} = 144 \text{ GB}$，加上 8k 序列、`batch = 1` 的 `6 GB` 激活显存，总计 **`150 GB`**，接近两张 80 GB H100 的显存上限。

</div>

{% details 展开推导：为什么激活显存在长上下文与大 Batch 下会迅速成为第二座大山？ %}

虽然在 `batch = 1`、8k 上下文下 Qwen 3.5 9B 的激活仅占 6 GB，但激活显存与批大小 $B$ 呈严格线性关系，且未采用 FlashAttention 时的注意力分数矩阵还与序列长度 $s^2$ 成正比：

1. **线性层与归一化输入缓存**：单层 Transformer 需为反向矩阵乘与 LayerNorm 保存多个形状为 $[B, s, h]$ 或 $[B, s, 4h]$ 的中间张量，总计约 $O(B \cdot s \cdot h \cdot L)$；
2. **Batch 放大效应**：若为了打满 H100 Tensor Core 算力将单卡微批大小从 `batch = 1` 提升至 `batch = 8`，即便不考虑长序列二次项，激活显存也会同步膨胀至 $6 \times 8 = 48 \text{ GB}$；
3. **结论**：当模型规模进一步增长到 70B（静态显存 $16 \times 70 = 1120 \text{ GB}$）或 405B（静态显存 $6.48 \text{ TB}$）时，纯数据并行（DDP）由于每张卡都必须持有完整模型副本，彻底失效，必须将模型本身切分到多张 GPU 上。

{% enddetails %}

下方模拟器展示了混合精度 Adam 下静态显存的拆解及数据并行分片（ZeRO）的显存边界，可直观验证何时必须引入模型并行：

<div class="interactive-widget"><div data-widget="llmsys-zero-mem"></div></div>

**动手观察建议（操作上方模拟器）**：
- **复现讲义账本（Qwen 3.5 9B）**：将 $\Phi$ 调至 `9B`，ZeRO Stage 调至 `0 (DDP)`。单卡静态显存立即显示 `144.0 GB`（参数 `18.0` / 梯度 `18.0` / 优化器 `108.0 GB`），加上 6 GB 激活即精准对应讲义的 `150 GB`（超出单卡 80 GB H100）。
- **观察纯数据分片的边界（70B 模型）**：将 $\Phi$ 拉至 `70B`、卡数 $N_d = 8$。在 Stage 0 下单卡需 `1120 GB`；即使开启 ZeRO-2 分片优化器与梯度，单卡仍需 `262.5 GB`（仅权重一项即占 `140 GB`，单卡 H100 根本放不下）；即使切到 ZeRO-3 仍高达 `140 GB/卡` 且通信量暴涨至 `3.0Φ`。对于超大模型或低延迟/高算力密度需求，必须引入**流水线并行**（PP）与**张量并行**（TP）直接拆分模型计算图。

### 3. 可扩展分布式训练策略全景

面对单卡显存墙，分布式训练沿着**切分数据**与**切分模型**两条主轴展开：

```text
Scalable Distributed Training
├── Partition the Data（切分数据，每卡保有完整或分片状态，详见 L12 / L15）
│   ├── Data Parallel（数据并行 DDP / FSDP / ZeRO）
│   └── Parameter Server（参数服务器架构）
└── Partition the Model（切分模型，跨多卡分布前向 / 反向 / 更新计算）
    ├── Pipeline Parallel（流水线并行 PP：按层水平切分，本讲重点）
    ├── Tensor Parallel（张量并行 TP：按矩阵维度层内切分，本讲重点）
    └── Expert Parallel（专家并行 EP：MoE 稀疏专家切分，详见 L14）
```

**流水线并行**与**张量并行**在计算图切分维度上完全正交：

```text
【流水线并行：Distributed Layer-wise Computation】      【张量并行：Distributed Tensor Computation】

                  ┌────────┐                                     inputs      weights       outputs
                  │  loss  │                                     ┌──┬──┐   ┌──┬──┬──┐        ┌──┐
                  └──▲──┬──┘                                     └──┴──┘ · ├──┼──┼──┤   =    ├──┤
  dev 3, layer 3  [F3]──►[B3]                                       X      └──┴──┴──┘        ├──┤ Y
                    ▲     │                                                     A            └──┘
  dev 2, layer 2  [F2]──►[B2]                                               等价于按列切分：
                    ▲     │
  dev 1, layer 1  [F1]──►[B1]                                    ┌──┬──┐   ┌──┐┌──┐┌──┐      ┌──┐ Y1
                    ▲     │                                      └──┴──┘ · ├──┤├──┤├──┤ =    ├──┤ Y2
  dev 0, layer 0  [F0]──►[B0]                                       X      └──┘└──┘└──┘      └──┘ Y3
                    ▲     │                                                 A1  A2  A3
                  ┌─┴─────▼─┐                                              GPU0 GPU1 GPU2
                  │ update  │
                  └─────────┘
```

---

## 二、朴素流水线并行及其三大瓶颈

### 1. 层间切分原理与数据流

**朴素模型并行**（Naïve Model Parallel / Naïve Pipeline Parallel）是最直接的切分思路：将深度神经网络按**层**（Layer）顺序划分为 $K$ 个连续分区，分别放置到 $K$ 张 GPU 上。

- **每卡显存占用**：每张 GPU 仅存储分配给自己的那部分层的参数、梯度与中间激活值，单卡静态显存降至原来的 $1/K$。
- **跨卡通信**：相邻 GPU 之间通过点对点原语 `nccl send/recv`（或 `MPI Send/Recv`）在前向时传递分区边界的**输出激活张量**，在反向时回传边界的**输入梯度张量**。

以双卡 4 层网络为例，前向缓存（Cache）与反向梯度流如下：

```text
                    GPU 1                                             GPU 2
┌──────────────────────────────────────────┐       ┌───────────────────────────────────────────────┐
│ Input ─► [FWD1 (W1)] ─► [FWD2 (W2)] ─────┼─Send─►┼─► [FWD3 (W3)] ─► [FWD4 (W4)] ─┐               │
│              │              │            │       │        │              │       ▼               │
│           (Cache)        (Cache)         │       │     (Cache)        (Cache)  [Loss] ◄─ Target  │
│              ▼              ▼            │       │        ▼              ▼       │               │
│          [BWD1 (W1)] ◄─ [BWD2 (W2)] ◄────┼─Send──┼── [BWD3 (W3)] ◄─ [BWD4 (W4)] ◄┘               │
│              │              │            │       │        │              │                       │
│           W1.grad        W2.grad         │       │     W3.grad        W4.grad                    │
└──────────────────────────────────────────┘       └───────────────────────────────────────────────┘
```

### 2. PyTorch 朴素双卡模型并行代码示例

在 PyTorch 中，只需将不同子模块 `.to()` 到不同设备，并在 `forward` 中显式搬运中间张量，自动微分引擎就会在反向传播时自动插入对应的跨卡梯度拷贝（底层走 `nccl send/recv` 或 PCIe/NVLink P2P）：

```python
class ModelParallelResNet50(ResNet):
    def __init__(self, *args, **kwargs):
        super(ModelParallelResNet50, self).__init__(
            Bottleneck, [3, 4, 6, 3], num_classes=num_classes, *args, **kwargs)

        self.seq1 = nn.Sequential(
            self.conv1,
            self.bn1,
            self.relu,
            self.maxpool,

            self.layer1,
            self.layer2
        ).to('cuda:0')

        self.seq2 = nn.Sequential(
            self.layer3,
            self.layer4,
            self.avgpool,
        ).to('cuda:1')

        self.fc.to('cuda:1')

    def forward(self, x):
        # 在 seq1 输出处触发 cuda:0 -> cuda:1 的激活拷贝；反向时自动触发 cuda:1 -> cuda:0 梯度拷贝
        x = self.seq2(self.seq1(x).to('cuda:1'))
        return self.fc(x.view(x.size(0), -1))
```

### 3. 朴素流水线的时空图与三大硬伤

绘制 4 张 GPU（`dev0`–`dev3`）在单批次下的执行时间轴，可以清晰看到严重资源浪费：

```text
dev3 |                [F3][B3]                [update]
dev2 |           [F2]          [B2]           [update]
dev1 |      [F1]                    [B1]      [update]
dev0 | [F0]                              [B0] [update]
     └────────────────────────────────────────────────► time
                  ▲ 任意时刻仅 1 张 GPU 工作，其余 3 张空转
```

朴素流水线存在三个致命系统瓶颈：

1. **极低的 GPU 利用率（气泡占比高达 $\frac{K-1}{K}$）**：由于层间严格的串行数据依赖，任意时刻仅有 **1 张** GPU 在执行计算，其余 $K-1$ 张 GPU 处于完全空闲状态。当 $K=4$ 时，GPU 算力利用率上限仅为 **25%**；若扩展至 $K=8$，利用率暴跌至 **12.5%**。
2. **计算与通信无交错（No Interleaving）**：设备在通过 `nccl send/recv` 向下一张卡发送中间激活或回传梯度时，计算单元完全阻塞等待，网络传输延迟直接累加进关键路径。
3. **首卡激活显存滞留过长（High Memory Demand）**：`dev0`（第 1 张 GPU）必须保留整个 batch 的全部前向激活，直到该 batch 依次穿过所有下游设备并完成全部反向传播回到 `dev0` 之后才能释放。

---

## 三、GPipe 微批次流水线与梯度检查点

### 1. 核心思想：微批次切分（Micro-batching）

为打破朴素流水线的串行空转，**GPipe**（Huang et al., NeurIPS 2019）提出了一个简洁而关键的机制：**将单个 Mini-batch 切分为 $M$ 个更小的微批次（Micro-batches）**。

通常，单个 Mini-batch 的大小 $N$ 根据显存容量和单样本前反向开销设定（尽量填满显存并满足优化收敛需求），而每个微批次大小 $N/M$ 可以更小。设系统参数为：
- $K$：模型分区数（即流水线设备数）；
- $M$：微批次数量；
- $L$：模型总层数；
- $N$：Mini-batch 总样本数。

**GPipe 调度协议（All-Forward, All-Backward）**：
1. **全前向阶段**：每个设备完成第 $m$ 个微批次的本地前向计算 $F_{k, m}$ 后，**立即**将边界激活发送给下一设备 $k+1$，自身马上投入下一个微批次 $F_{k, m+1}$ 的前向计算。
2. **全反向阶段**：等待所有 $M$ 个微批次的前向传播全部完成后，从末卡开始依次对微批次执行反向传播 $B_{k, m}$（反向时重算本分区前向），并将微批次梯度**立即**回传给上一设备，本地累加各微批次的权重梯度。
3. **同步参数更新**：所有 $M$ 个微批次的反向梯度全部累加完毕后，各设备同步执行一次 `Update`。由于梯度严格基于同一版权重计算并累加，GPipe 在数学上与单卡大 Batch 同步 SGD **完全等价**（无梯度陈旧问题）。

下图展示 $K = 4, M = 4$ 时的 GPipe 时空调度图：

```text
dev3 |           [F3,0][F3,1][F3,2][F3,3][B3,3][B3,2][B3,1][B3,0]           [Update]
dev2 |       [F2,0][F2,1][F2,2][F2,3]       [B2,3][B2,2][B2,1][B2,0]        [Update]
dev1 |    [F1,0][F1,1][F1,2][F1,3]  ┌────────┐  [B1,3][B1,2][B1,1][B1,0]    [Update]
dev0 | [F0,0][F0,1][F0,2][F0,3]     │ Bubble │     [B0,3][B0,2][B0,1][B0,0] [Update]
     └───────────────────────────────────────────────────────────────────────────────► time step
```

### 2. GPipe 气泡开销与显存复杂度推导

<div class="formula-card">
<div class="box-label">核心方程 · GPipe 气泡占比与峰值激活显存</div>

- **气泡时间占比（Bubble Overhead）**：
  $$r_{\text{bubble}}^{\text{GPipe}} = \frac{K - 1}{M + K - 1} = O\!\left(\frac{K - 1}{M + K - 1}\right)$$
  当满足工程经验条件 **$M \ge 4 \times K$** 时，气泡占比严格低于 $\frac{K-1}{5K-1} < 20\%$，可视为可忽略开销。
- **通信开销**：仅在相邻分区边界传输激活张量与输入梯度张量。
- **峰值激活显存**（结合梯度检查点重计算）：
  $$O(N \times L) \longrightarrow O\!\left(N + \frac{L}{K} \times \frac{N}{M}\right)$$

</div>

{% details 展开推导：GPipe 气泡公式与 $M \ge 4K$ 阈值验证 %}

设所有 $K$ 个分区负载均衡，单个微批次在一个分区上的前向耗时为 $t_f$、反向耗时为 $t_b$（通常不含重计算时 $t_b \approx 2 t_f$，含重计算时 $t_b \approx 3 t_f$）：

1. **单次迭代的理想有效计算时间（单卡工作时长）**：
   每张卡都需要处理全部 $M$ 个微批次的前向和反向：
   $$T_{\text{comp}} = M \cdot (t_f + t_b)$$
2. **总墙钟时间（Wall-clock Time）**：
   观察 `dev0`（或总跨度）：
   - `dev0` 在第 $0$ 步启动 $F_{0,0}$；最后一个微批次 $F_{0,M-1}$ 在时刻 $M t_f$ 结束，再穿过剩余 $K-1$ 个分区到达末卡完成 $F_{K-1, M-1}$，耗时 $(M + K - 1) t_f$。
   - 紧接着反向阶段对称进行：末卡连续执行 $M$ 个微批次的反向，最后一个微批次的反向再传回 `dev0`，耗时 $(M + K - 1) t_b$。
   - 忽略通信与权重更新微秒级耗时，单步总耗时为：
     $$T_{\text{total}} = (M + K - 1)(t_f + t_b)$$
3. **单卡总空闲时间（Bubble Time）**：
   $$T_{\text{bubble}} = T_{\text{total}} - T_{\text{comp}} = (K - 1)(t_f + t_b)$$
4. **气泡占比（空闲时间 / 总墙钟时间）**：
   $$r_{\text{bubble}} = \frac{T_{\text{bubble}}}{T_{\text{total}}} = \frac{(K - 1)(t_f + t_b)}{(M + K - 1)(t_f + t_b)} = \frac{K - 1}{M + K - 1}$$
   > **注**：在 Megatron-LM 论文中，气泡常定义为「气泡时间 / 理想计算时间」，即 $\frac{T_{\text{bubble}}}{T_{\text{comp}}} = \frac{K - 1}{M}$。两者单调等价，当 $M = 4K$ 时：$\frac{K-1}{M+K-1} < 20\%$，且 $\frac{K-1}{M} < 25\%$。
5. **数值算例（$K = 4$）**：
   - 朴素流水线（$M = 1$）：$r_{\text{bubble}} = \frac{3}{1+3} = 75\%$（利用率仅 25%）；
   - GPipe（$M = 4$）：$r_{\text{bubble}} = \frac{3}{4+3} = 42.9\%$（利用率 57.1%）；
   - GPipe（$M = 16 = 4K$）：$r_{\text{bubble}} = \frac{3}{16+3} = 15.8\%$（利用率 84.2%）；
   - GPipe（$M = 32$）：$r_{\text{bubble}} = \frac{3}{32+3} = 8.6\%$（利用率 91.4%）。

{% enddetails %}

### 3. GPipe 实测吞吐扩展性（TPU 与无高速互联 GPU）

下表完整收录 GPipe 论文在不同分区数 $K$ 与微批次数 $M$ 下的归一化训练吞吐（Normalized Training Throughput，以 $K=2, M=1$ 或同组 $K=2$ 为基准）：

#### （1）TPU 集群实测吞吐

| 微批次数 $M$ | AmoebaNet ($K=2$) | AmoebaNet ($K=4$) | AmoebaNet ($K=8$) | Transformer ($K=2$) | Transformer ($K=4$) | Transformer ($K=8$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$M = 1$**（朴素切分） | 1.00 | 1.13 | 1.38 | 1.00 | 1.07 | 1.30 |
| **$M = 4$** | 1.07 | 1.26 | 1.72 | 1.70 | 3.20 | 4.80 |
| **$M = 32$** | 1.21 | 1.84 | **3.48** | 1.80 | 3.40 | **6.30** |

#### （2）无高速互联 GPU 集群实测吞吐（$M = 32$）

| 微批次数 $M$ | AmoebaNet ($K=2$) | AmoebaNet ($K=4$) | AmoebaNet ($K=8$) | Transformer ($K=2$) | Transformer ($K=4$) | Transformer ($K=8$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$M = 32$** | 1.00 | 1.70 | **2.70** | 1.00 | 1.80 | **3.30** |

<div class="intuition-box">
<div class="box-label">实验解读 · 为什么 Transformer 在流水线并行中扩展性远优于 AmoebaNet？</div>

对比上表数据，在 $K=8, M=32$ 下，Transformer 相比 $K=2, M=1$ 在 TPU 上取得 **6.3×** 吞吐增益（接近理论极限 $4\times$ 卡数扩展再叠加微批次消泡），而 AmoebaNet 仅达 **3.48×**；即使在**没有高速互联**（仅靠 PCIe）的 GPU 上，Transformer 从 2 卡扩到 8 卡仍取得 **3.3×** 加速（4× 卡数达到 82.5% 弱扩展效率）。原因在于两点：

1. **负载均衡度**：Transformer 由完全同构的 Decoder/Encoder Block 堆叠而成，按层均分极其容易平衡各 Stage 耗时；AmoebaNet 为神经架构搜索生成的异构卷积图，层间计算量差异大导致最慢 Stage 拖累整条流水线；
2. **极低的边界通信量**：Transformer 相邻层之间只需传递一个形状为 $[b, s, h]$ 的隐藏状态张量，相比层内高计算密度的 GEMM（$O(bsh^2)$），通信耗时占比极低，即便在低速互联上也不易成为瓶颈。

</div>

### 4. 压缩 PP 显存：梯度检查点（Gradient Checkpointing / Re-materialization）

在 GPipe 中，所有 $M$ 个微批次都在前向结束后才开始反向，若每张卡都保存其负责的 $L/K$ 层中每一层的完整中间激活，显存开销会随 $M$ 失控。**梯度检查点**（重计算，Re-materialization，Chen et al., 2016）以可控的额外计算换取显存的大幅下降：

- **前向传播**：每个加速器仅保存分区边界（或选定检查点）的输出激活，丢弃分区内部的中间激活；
- **反向传播**：当第 $k$ 个加速器需要反向求导时，以缓存的边界激活为输入，现场**重新计算**该分区的复合前向函数 $F_k$，恢复中间激活完成求导后立即释放。

对比 $n$ 层深度网络的三种反向传播策略（以单设备 $n$ 层链式计算图为例）：

```text
[1] Vanilla Backprop（保存全部中间激活）         [2] Memory-poor Backprop（仅存输入，逐层从头重算）
    ● ─► ○ ─► ○ ─► ○ ─► ○                              ● ─► ○ ─► ○ ─► ○ ─► ○
         │    │    │    │                                   │    │    │    │
         ▼    ▼    ▼    ▼                                   ▼    ▼    ▼    ▼
         ○ ◄─ ○ ◄─ ○ ◄─ ○ ◄─ ○                              ○ ◄─ ○ ◄─ ○ ◄─ ○ ◄─ ○
    显存: O(n),  计算: O(n)                            显存: O(1),  计算: O(n²)

[3] Gradient Checkpointing（每隔 √n 层缓存检查点 ◎）
    ● ─► ○ ─► ◎ ─► ○ ─► ○
         │    │    │    │
         ▼    ▼    ▼    ▼
         ○ ◄─ ○ ◄─ ○ ◄─ ○ ◄─ ○
    显存: O(√n), 计算: O(n)（约增加一次前向开销）
```

| 策略 | 激活显存复杂度 | 前向节点计算复杂度 | 工程特征 |
| :--- | :---: | :---: | :--- |
| **Vanilla Backprop**（标准反向） | $O(n)$ | $O(n)$ | 速度最快，但激活显存随深度线性爆炸 |
| **Memory-poor Backprop**（极致省显存） | $O(1)$ | $O(n^2)$ | 反向第 $k$ 层需从头重算前 $k$ 层，深度一大完全不可用 |
| **Gradient Checkpointing**（间隔 $\sqrt{n}$ 设点） | **$O(\sqrt{n})$** | **$O(n)$** | 亚线性显存，仅多付出约 1 次前向（整体约 33%）算力 |

> **讲义勘误提示**：原课程第 16 页幻灯片中 `Memory for activations: O(n)` 与 `Cash` 属于笔误，按每隔 $\sqrt{n}$ 层缓存检查点的策略（Chen et al., 2016），激活显存严格为 **$O(\sqrt{n})$**（而非 $O(n)$），且 `Cash` 应为 `Cache`。

{% details 展开推导：每隔 $\sqrt{n}$ 层设置检查点的最优性，以及 GPipe 峰值显存公式 $O(N + \frac{L}{K}\frac{N}{M})$ %}

#### （一）检查点间隔为何恰好取 $\sqrt{n}$？

设网络有 $n$ 层，每层激活体积为 1 单位、前向计算耗时为 1 单位。若每隔 $c$ 层放置一个检查点，整条链路被划分为 $n/c$ 个段：

1. **峰值激活显存**：
   - 全局必须常驻的检查点激活：$n/c$ 个；
   - 反向传播进入某一段时，需要从该段起点重算段内全部 $c$ 层的激活以供反向求导，瞬时占用 $c$ 个激活槽位；
   - 合并得总峰值显存：
     $$M(c) = \frac{n}{c} + c$$
   - 由均值不等式 $\frac{n}{c} + c \ge 2\sqrt{\frac{n}{c} \cdot c} = 2\sqrt{n}$，当且仅当 $\frac{n}{c} = c \implies c = \sqrt{n}$ 时取得全局最小显存：
     $$M_{\min} = 2\sqrt{n} = O(\sqrt{n})$$
2. **前向节点计算量**：
   - 原始前向传播遍历全部 $n$ 层：$n$ 次节点计算；
   - 反向传播过程中，每一段（共 $\sqrt{n}$ 段）仅需从本段检查点重算一次段内前向（每段 $\sqrt{n}$ 层）：$\sqrt{n} \times \sqrt{n} = n$ 次节点计算；
   - 总前向计算量为 $2n = O(n)$（若计入反向 $2n$，总计算量由 $3n$ 变为 $4n$，计算开销仅增加 $33\%$）。

#### （二）GPipe 结合分区重计算的峰值激活显存公式

设总样本数为 $N$（切成 $M$ 个微批次，每份含 $N/M$ 个样本），模型总层数为 $L$（均分到 $K$ 张卡，每卡 $L/K$ 层）：

- **无重计算、无流水线**：保存全部 $N$ 个样本在全部 $L$ 层的激活，显存为 $O(N \times L)$。
- **GPipe + 分区边界检查点**：
  1. **跨微批次边界缓存**：在全前向阶段结束时，所有 $M$ 个微批次都已完成前向但未反向，单卡必须保存全部 $M$ 个微批次在**本分区入口**（1 层边界）的激活张量，总体积为 $M \times \frac{N}{M} = O(N)$；
  2. **单微批次反向瞬时重计算缓存**：反向阶段每次仅处理 **1 个**微批次（大小 $N/M$），现场重算并临时保存该微批次在本分区内部 $L/K$ 层的全部激活，瞬时占用 $O\!\left(\frac{L}{K} \times \frac{N}{M}\right)$，该微批次反向结束后立刻释放复用；
  3. **两者叠加即得单卡峰值激活显存**：
     $$O(N \times L) \longrightarrow O\!\left(N + \frac{L}{K} \times \frac{N}{M}\right)$$

{% enddetails %}

---

## 四、进阶流水线调度：1F1B 与交错式分块（Interleaved 1F1B）

### 1. GPipe 的核心瓶颈：在途微批次过多导致激活爆显存

回顾 GPipe 的调度顺序，当 $K = 4, M = 8$ 且单次反向耗时为前向的 2 倍（$t_b = 2 t_f$）时，时间轴如下：

```text
Device 1 | 1 2 3 4 5 6 7 8                         [ 1 ][ 2 ][ 3 ][ 4 ][ 5 ][ 6 ][ 7 ][ 8 ] | 9 ...
Device 2 |   1 2 3 4 5 6 7 8                   [ 1 ][ 2 ][ 3 ][ 4 ][ 5 ][ 6 ][ 7 ][ 8 ]     |   9 ...
Device 3 |     1 2 3 4 5 6 7 8             [ 1 ][ 2 ][ 3 ][ 4 ][ 5 ][ 6 ][ 7 ][ 8 ]         |     9 ...
Device 4 |       1 2 3 4 5 6 7 8 [ 1 ][ 2 ][ 3 ][ 4 ][ 5 ][ 6 ][ 7 ][ 8 ]                   |       9 ...
         └──────────────────────────────────────────────────────────────────────────────────┴────────► Time
         (数字 1..8 为 Forward，[ 1 ]..[ 8 ] 为 2 倍宽度的 Backward，竖线处为参数同步更新)
```

因为 GPipe 坚持「所有微批次全部完成前向后，才开始反向」，在稳态切换点上，**在途微批次**（in-flight micro-batches，已完成前向但尚未完成反向）数量等于整个 $M$（本例为 **8**）。如果为了压缩气泡而将 $M$ 扩大到 32 或 64，所有 32–64 个微批次的激活都必须同时驻留在首卡显存中，极易 OOM。

### 2. PipeDream-Flush 1F1B（一前向一反向调度）

**PipeDream-Flush 1F1B**（Narayanan et al., SOSP 2019）提出了一个根本性改进：**尽早启动反向传播（Start backward as soon as possible）**，每完成一个微批次的反向就立刻释放其激活显存，随后再注入一个新的前向微批次。

调度流程分为三个明确阶段（以 $K=4, M=8, t_b=2t_f$ 为例）：

1. **Warmup（预热阶段）**：第 $s$ 号设备（$s \in \{0, \dots, K-1\}$）先连续执行 $K - s$ 个微批次的前向（`Device 1` 做 4 个，`Device 2` 做 3 个，`Device 3` 做 2 个，`Device 4` 做 1 个），使第 1 个微批次抵达末卡并立刻触发反向。
2. **1F1B Steady State（稳态交替阶段）**：每张卡严格按照「执行 1 次 Backward（立刻释放该微批次激活）$\to$ 执行 1 次 Forward（占用刚释放的显存槽位）」交替推进，使在途微批次数被牢牢锁死在常数上界。
3. **Cooldown（排空与同步刷新阶段）**：所有 $M$ 个微批次前向完毕后，各卡排空剩余在途微批次的反向传播，最后统一 Flush 并执行参数更新（保证与 GPipe 完全相同的同步 SGD 数学等价性）。

```text
Device 1 | 1 2 3 4         [ 1 ]5[ 2 ]6[ 3 ]7[ 4 ]8[ 5 ][ 6 ][ 7 ][ 8 ] | 9 10 11 12 ...
Device 2 |   1 2 3     [ 1 ]  [ 2 ]5[ 3 ]6[ 4 ]7[ 5 ]8[ 6 ][ 7 ][ 8 ]   |   9 10 11 ...
Device 3 |     1 2 3 [ 1 ] [ 2 ]  [ 3 ]5[ 4 ]6[ 5 ]7[ 6 ]8[ 7 ][ 8 ]    |     9 10 ...
Device 4 |       1 [ 1 ]2[ 2 ]3[ 3 ]4[ 4 ]5[ 5 ]6[ 6 ]7[ 7 ]8[ 8 ]      |       9 [ 9 ] ...
         └──────────────────────────────────────────────────────────────┴──────────────► Time
```

<div class="takeaway">
<div class="box-label">核心辨析 · 1F1B 究竟省了什么，没省什么？</div>

- **显著降低峰值激活显存**：在途微批次数从 GPipe 的 $M$ 骤降至**最多 $K$**（准确地说，第 $s$ 号设备最多缓存 $K - s$ 个在途微批次，首卡最多 $K$ 个，末卡仅 1 个）。在 $K=4, M=8$ 示例中，首卡峰值激活显存直接减半（**4 vs 8**）；当 $M = 32, K = 4$ 时，激活显存直接降为原来的 **$1/8$**，且**与微批次数 $M$ 解耦**。
- **气泡时间完全不变**：对比 GPipe 与 1F1B 的甘特图末尾同步线，两者的总迭代时间完全相等，气泡占比依然是 $\frac{K-1}{M+K-1}$。1F1B 的吞吐间接收益在于：由于省出了大量显存，工程师可以调大 $M$ 或减少重计算开销，从而间接压低气泡。

</div>

### 3. Megatron-LM 交错式 1F1B（Chunking & Interleaved Stages）

既然标准 1F1B 没有改变气泡占比 $\frac{K-1}{M+K-1}$，如何在不无限增大全局 Batch（增大 $M$）的前提下**直接削减流水线气泡**？**Megatron-LM**（Narayanan et al., SC 2021）提出了**层分块与虚拟阶段交错（Chunking Model Layers & Interleaving Stages）**。

核心操作：不再将连续的 $L/K$ 层一次性赋给某张 GPU，而是把模型切分为 $v \cdot K$ 个更小的**模型块（Model Chunks / Virtual Pipeline Stages）**，每张 GPU 负责 $v$ 个非连续的模型块，按轮询（Round-Robin）方式交错执行。

以讲义中 **4 台设备、16 层模型、$v = 2$ 分块**为例，映射关系如下：

| 设备 | Chunk 1（第一轮前向 / 第二轮反向） | Chunk 2（第二轮前向 / 第一轮反向） |
| :---: | :---: | :---: |
| **Device 1** | Layers `1, 2` | Layers `9, 10` |
| **Device 2** | Layers `3, 4` | Layers `11, 12` |
| **Device 3** | Layers `5, 6` | Layers `13, 14` |
| **Device 4** | Layers `7, 8` | Layers `15, 16` |

因为每个 Chunk 的层数缩减为原来的 $1/v$（这里为 $1/2$），单个 Chunk 的前向和反向耗时同步缩减为 $t_f/v$ 与 $t_b/v$。微批次 `1, 2, 3, 4` 穿过 4 张卡的 Chunk 1 仅需 $4 \times (t_f/2)$ 时间，即可立即折返 Device 1 开始执行 Chunk 2 的前向；在微批次 `1` 完成 Device 4 的 Chunk 2 前向后，反向传播提前一半时间启动，大幅填补中间空闲区。

<div class="formula-card">
<div class="box-label">核心方程 · Interleaved 1F1B 的气泡缩减与通信代价</div>

设设备数为 $K$、微批次数为 $M$（要求 $M$ 为 $K$ 的整数倍）、每张设备分配 $v$ 个交错模型块（Virtual Pipeline Size = $v$）：

- **气泡时间缩减 $v$ 倍**：
  $$T_{\text{bubble}}^{\text{Interleaved}} = \frac{(K - 1)(t_f + t_b)}{v}, \qquad \frac{T_{\text{bubble}}^{\text{Interleaved}}}{T_{\text{comp}}} = \frac{K - 1}{v \cdot M}$$
- **点对点通信总量增加 $v$ 倍**：模型跨设备边界从 $K - 1$ 处增加到 $v \cdot K - 1$ 处（含尾卡 Chunk 1 回传至首卡 Chunk 2 的跨节点边），每步 P2P 通信流量变为标准 1F1B 的 **$v\times$**。
- **峰值激活显存微增**：由于首卡需先完成 Chunk 1 的多批预热再等待 Chunk 2 反向回流，首卡峰值激活显存约为标准 1F1B 的 $1 + \frac{K - 1}{K \cdot v}$ 倍（在 $K=4, v=2$ 时约增加 $37.5\%$）。

</div>

{% details 展开推导：为什么 Interleaved 1F1B 能把气泡精确压低为 $1/v$？ %}

1. **单块耗时**：原来整张卡承担 $L/K$ 层，耗时 $(t_f, t_b)$；拆分为 $v$ 个等大 Chunk 后，单个 Chunk 承担 $L/(vK)$ 层，前向耗时 $t'_f = t_f / v$，反向耗时 $t'_b = t_b / v$。
2. **流水线填充延迟（Startup Latency）**：在微批次 `1` 抵达末卡执行完最后一个 Chunk 之前，每张卡上的启动阶梯步长由 $t_f$ 缩减为 $t_f / v$；具体到每张卡，在全部 $M$ 个微批次穿过 $v$ 个 Chunk 的过程中，首尾阶梯引入的不可填满气泡恰好为 $(K - 1)(t'_f + t'_b) = \frac{K - 1}{v}(t_f + t_b)$。
3. **有效计算总量不变**：每张卡仍需处理 $M$ 个微批次 $\times v$ 个 Chunk，总有效计算时间为 $M \cdot v \cdot (t'_f + t'_b) = M (t_f + t_b)$。
4. **气泡/计算比**：
   $$\frac{T_{\text{bubble}}^{\text{Interleaved}}}{T_{\text{comp}}} = \frac{\frac{K-1}{v}(t_f + t_b)}{M(t_f + t_b)} = \frac{K - 1}{v \cdot M}$$
   当 $v = 2$ 时气泡直接减半；代价是每个微批次必须经历 $v$ 轮环形设备流转，跨卡激活/梯度 P2P 传输次数扩大 $v$ 倍。因此在高带宽互联集群中，$v$ 通常取 2–4 并在计算与通信间寻找最佳平衡点。

{% enddetails %}

### 4. 四种流水线并行策略横向对比

| 调度策略 | 气泡 / 计算比（$\frac{T_{\text{bubble}}}{T_{\text{comp}}}$） | 首卡峰值在途微批次数 | P2P 通信量（相对基准） | 梯度同步语义 | 核心工程取舍 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Naïve PP**（朴素切分） | $K - 1$ | $1$（整批） | $1\times$ | 严格同步 | 实现最简，但 GPU 利用率仅 $1/K$ |
| **GPipe**（全前向全反向） | $\dfrac{K - 1}{M}$ | $M$ | $1\times$ | 严格同步 | 需设 $M \ge 4K$ 消泡，但激活显存随 $M$ 线性膨胀 |
| **PipeDream-Flush 1F1B** | $\dfrac{K - 1}{M}$ | **$K$** | $1\times$ | 严格同步 | **峰值激活显存与 $M$ 解耦**，气泡与 GPipe 持平 |
| **Interleaved 1F1B** | **$\dfrac{K - 1}{v \cdot M}$** | $\approx K\!\left(1 + \frac{K-1}{Kv}\right)$ | **$v\times$** | 严格同步 | 以 $v\times$ P2P 通信与少量额外显存换取气泡降为 $1/v$ |

---

## 五、流水线并行系统实现与 PyTorch 原生架构

### 1. 底层调度指令流剖析（ShallowSpeed 实现）

从工程角度看，流水线调度器本质上是一个为每个 Rank 生成有序原语指令队列（Instruction Schedule）的状态机。以下完整保留 `shallowspeed`（`https://github.com/siboehm/shallowspeed`）的 GPipe 调度实现：

```python
def minibatch_steps(self):
    yield [ZeroGrad()]

    # STAGE 1: First, we FWD all microbatches
    for microbatch_id in range(self.num_micro_batches):
        yield self.steps_FWD_microbatch(microbatch_id)

    # at this position, all microbatches are in flight and
    # memory demand is highest

    # STAGE 2: Then, we BWD all microbatches
    for microbatch_id in reversed(range(self.num_micro_batches)):
        yield from self.steps_BWD_microbatch(microbatch_id)

    # updating the weights is the last step of processing any batch
    yield [OptimizerStep()]
```

前向微批次指令生成（注意 `SendActivations()` 必须采用**非阻塞通信**）：

```python
def steps_FWD_microbatch(self, microbatch_id):
    cmds = []
    if self.is_first_stage:
        # first pipeline stage loads data from disk
        cmds.append(LoadMicroBatchInput(microbatch_id=microbatch_id))
    else:
        # all other stages receive activations from prev pipeline stage
        cmds.append(RecvActivations())

    cmds.append(Forward(microbatch_id=microbatch_id))

    if not self.is_last_stage:
        # all but the last pipeline stage send their output to next stage
        # 关键：必须为 non-blocking（异步 isend），避免阻塞本卡下一微批次前向
        cmds.append(SendActivations())
    return cmds
```

反向微批次指令生成（注意在最后一个反向微批次中交错重叠数据并行 AllReduce）：

```python
def steps_BWD_microbatch(self, microbatch_id):
    cmds = []
    if self.is_last_stage:
        # last pipeline stage loads data from disk
        cmds.append(LoadMicroBatchTarget(microbatch_id=microbatch_id))
    else:
        # all other stages wait to receive grad from prev stage
        cmds.append(RecvOutputGrad())

    # the first microBatch is the last one that goes through backward pass
    if self.is_first_microbatch(microbatch_id):
        # interleaved backprop and AllReduce during last microBatch of BWD
        cmds.append(BackwardGradAllReduce(microbatch_id=microbatch_id))
    else:
        cmds.append(BackwardGradAcc(microbatch_id=microbatch_id))

    if not self.is_first_stage:
        # all but first pipeline stage send their input grad to prev stage
        cmds.append(SendInputGrad())
    yield cmds
```

<div class="intuition-box">
<div class="box-label">工程关键细节 · 三处不可忽视的并发机制</div>

1. **为什么 `SendActivations()` 必须是非阻塞（Non-blocking）？** 若使用阻塞发送，当下游 Stage 正在执行自己的前向计算、尚未投递对应 `Recv` 时，上游发送方会被迫停顿，无法启动下一个微批次的 `Forward`；在 1F1B 中相邻双向同步发送甚至会直接触发通信死锁（Deadlock）。因此工业实现统一使用 `dist.isend` / `dist.irecv` 或 `dist.batch_isend_irecv`。
2. **为什么反向采用 `reversed(range(num_micro_batches))`？** 后进先出（LIFO）使得最后一个刚完成前向的微批次马上在末卡启动反向，缩短首尾切换延迟；同时第 `0` 号微批次成为最后一个执行反向的微批次。
3. **跨并行维度的通信重叠（`BackwardGradAllReduce`）**：当流水线并行与数据并行（DP）联用时，前 $M-1$ 个微批次仅在本地累加梯度（`BackwardGradAcc`，无需同步），直到最后一个微批次（`microbatch_id == 0`）反向时，才逐层触发梯度桶的 `AllReduce` 与反向计算重叠，彻底省去 $M-1$ 次冗余同步。

</div>

### 2. PyTorch 原生支持：`torch.distributed.pipelining`

PyTorch 官方提供了标准流水线并行库 `torch.distributed.pipelining`（文档：`https://pytorch.org/docs/main/distributed.pipelining.html`），将流水线构建解耦为**两个清晰阶段**：
1. **构建 `PipelineStage`**：支持手动切分模型（Manual Splitting）或基于图追踪的自动切分（Automatic Splitting）；
2. **绑定 `PipelineSchedule` 执行**：内置 `ScheduleGPipe`、`Schedule1F1B`、`ScheduleInterleaved1F1B` 等调度器，自动完成微批次切分与跨卡通信编排。

#### 第一步：编写可安全裁剪的 `Transformer` 模块

```python
class Transformer(nn.Module):
    def __init__(self, model_args: ModelArgs):
        super().__init__()
        self.tok_embeddings = nn.Embedding(...)
        # Using a ModuleDict lets us delete layers without affecting names,
        # ensuring checkpoints will correctly save and load.
        self.layers = torch.nn.ModuleDict()
        for layer_id in range(model_args.n_layers):
            self.layers[str(layer_id)] = TransformerBlock(...)
        self.output = nn.Linear(...)

    def forward(self, tokens: torch.Tensor):
        # Handling layers being 'None' at runtime enables easy pipeline splitting
        h = self.tok_embeddings(tokens) if self.tok_embeddings else tokens
        for layer in self.layers.values():
            h = layer(h, self.freqs_cis)
        h = self.norm(h) if self.norm else h
        output = self.output(h).float() if self.output else h
        return output
```

> **为什么用 `nn.ModuleDict` 而不是 `nn.ModuleList`？** 如果使用 `ModuleList` 删除前面的层（例如 Stage 1 删除第 `0` 层），后续层的索引会自动前移重编号（`layers.1` 变成 `layers.0`），导致分布式保存与加载 Checkpoint 时参数键名错位。使用以字符串层号为键的 `nn.ModuleDict`，删除任意层后保留层的参数名称保持绝对不变。

#### 第二步：利用 `meta` 设备零显存初始化并构建 `PipelineStage`

```python
from torch.distributed.pipelining import PipelineStage

with torch.device("meta"):
    assert num_stages == 2, "This is a simple 2-stage example"
    # we construct the entire model, then delete the parts we do not need for this stage
    # in practice, this can be done using a helper function that automatically divides up layers across stages.
    model = Transformer()
    if stage_index == 0:  # prepare the first stage model
        del model.layers["1"]
        model.norm = None
        model.output = None
    elif stage_index == 1:  # prepare the second stage model
        model.tok_embeddings = None
        del model.layers["0"]

stage = PipelineStage(model, stage_index, num_stages, device)
```

> **`with torch.device("meta"):` 的系统价值**：对于百亿/千亿参数模型，无法先在单张 GPU（甚至单机 CPU 内存）上实例化完整权重再删除多余层。`meta` 设备只追踪张量形状与数据类型、**分配 0 字节物理显存**；裁掉非本阶段子模块后，仅对保留的局部层物化（Materialize）到目标 GPU 显存中。

#### 第三步：绑定 `ScheduleGPipe` 自动微批次调度

```python
from torch.distributed.pipelining import ScheduleGPipe

# Create a schedule
schedule = ScheduleGPipe(stage, n_microbatches)

# Input data (whole batch)
x = torch.randn(batch_size, in_dim, device=device)

# Run the pipeline with input `x`; `x` will be divided into microbatches automatically
if rank == 0:
    schedule.step(x)
else:
    output = schedule.step()
```

---

## 六、张量并行（Tensor Parallelism · Megatron-LM）

当单层权重本身极其庞大，或者希望在单机多卡内消除流水线气泡、同时加速单个微批次的计算延迟时，就需要进入算子内部切分权重矩阵与激活计算——即 **张量并行（Tensor Parallelism, TP）**。

### 1. 分块矩阵乘法的两种基本切分方式

设矩阵乘法 $C = A \cdot B$，在 2 张 GPU 上有两种基本分块恒等式：

| 切分模式 | 矩阵切分形式 | 各卡局部计算 | 汇总所需集合通信 | 典型用途 |
| :--- | :--- | :--- | :---: | :--- |
| **列并行（Column Parallel）** | $A$ 复制，$B = [B_1, B_2]$ 按列切分 | GPU1 算 $C_1 = A B_1$<br>GPU2 算 $C_2 = A B_2$ | `AllGather`（若下游需要完整 $C$）；**若下游接逐元素激活或行并行，则无需通信** | FFN 第一层、Attention $W_Q, W_K, W_V$、Output Embedding |
| **行并行（Row Parallel）** | $A = [A_1, A_2]$ 按列切分，$B = \begin{bmatrix}B_1 \\ B_2\end{bmatrix}$ 按行切分 | GPU1 算 $C_1 = A_1 B_1$<br>GPU2 算 $C_2 = A_2 B_2$ | **`AllReduce`（Sum）** 得到 $C = C_1 + C_2$ | FFN 第二层、Attention 输出投影 $W_O$ |

以讲义第 28 页双卡列切分为例：

```text
单卡计算：        A (2×2)  ·  B (2×4)  =  C (2×4)

双卡列并行：      A (GPU1, GPU2 均有完整副本)
                  · [ B1 (GPU1, 2×2) | B2 (GPU2, 2×2) ]
                  = [ C1 (GPU1, 2×2) | C2 (GPU2, 2×2) ]  ──(AllGather)──►  C = [C1, C2] (GPU1, GPU2)
```

### 2. FFN（MLP）层的张量并行：为什么必须「先列并行，后行并行」？

标准 Transformer 的 MLP（FFN）包含两次大型线性变换（$H \to 4H \to H$）、一次 GeLU 非线性激活和一次 Dropout：

$$Y = \text{GeLU}(X A), \qquad Z = \text{Dropout}(Y B)$$

#### 反例：为什么不能对第一层 $A$ 采用行切分？

若按行切分 $A = \begin{bmatrix}A_1 \\ A_2\end{bmatrix}$ 并同步切分输入 $X = [X_1, X_2]$，则矩阵乘变为 $X A = X_1 A_1 + X_2 A_2$。由于 **GeLU 是非线性函数**，分配律不成立：

$$\text{GeLU}(X_1 A_1 + X_2 A_2) \neq \text{GeLU}(X_1 A_1) + \text{GeLU}(X_2 A_2)$$

因此，为了得到正确的 GeLU 输入，必须在第一层矩阵乘后**强行插入一次 `AllReduce`** 汇总 $X_1 A_1 + X_2 A_2$，才能执行 GeLU，白白多出一次昂贵的全局通信！

#### Megatron-LM 最优解：第一层列并行 $A = [A_1, A_2]$ + 第二层行并行 $B = \begin{bmatrix}B_1 \\ B_2\end{bmatrix}$

将第一层权重按**列**切分 $A = [A_1, A_2]$，第二层权重按**行**切分 $B = \begin{bmatrix}B_1 \\ B_2\end{bmatrix}$：

1. **输入分发（算子 $f$）**：各 GPU 均持有完整输入 $X$（前向 $f$ 为恒等映射）。
2. **第一层 + GeLU（零通信！）**：因为 GeLU 是**逐元素**（Elementwise）操作，对列拼接矩阵满足可交换性：
   $$[Y_1, Y_2] = \bigl[\text{GeLU}(X A_1),\; \text{GeLU}(X A_2)\bigr] = \text{GeLU}\bigl([X A_1, X A_2]\bigr)$$
   GPU1 独立计算 $Y_1 = \text{GeLU}(X A_1)$，GPU2 独立计算 $Y_2 = \text{GeLU}(X A_2)$，**不需要任何 AllReduce**！
3. **第二层局部乘积 + 输出汇总（算子 $g$）**：输出 $[Y_1, Y_2]$ 天然已经按列切分，恰好直接匹配第二层按行切分的权重 $B = \begin{bmatrix}B_1 \\ B_2\end{bmatrix}$：
   $$Z_{\text{pre}} = Y B = \begin{bmatrix} Y_1 & Y_2 \end{bmatrix} \begin{bmatrix} B_1 \\ B_2 \end{bmatrix} = Y_1 B_1 + Y_2 B_2$$
   GPU1 算 $Z_1 = Y_1 B_1$，GPU2 算 $Z_2 = Y_2 B_2$，最后经算子 $g$ 执行**仅 1 次 `AllReduce`**（Sum）得到完整 $Z_{\text{pre}}$，再经 Dropout 得到 $Z$。

```text
         ┌──► X ──► [ X A1 ] ──► [GeLU] ──► Y1 ──► [ Y1 B1 ] ──► Z1 ──┐   (GPU 1)
X ──► [f]                                                             ├──► [g] ──► [Dropout] ──► Z
         └──► X ──► [ X A2 ] ──► [GeLU] ──► Y2 ──► [ Y2 B2 ] ──► Z2 ──┘   (GPU 2)
               └─── Column-Parallel A ───┘    └─── Row-Parallel B ───┘
                    (中间无 AllReduce!)             (末尾 1 次 AllReduce)
```

<div class="formula-card">
<div class="box-label">核心机制 · 共轭通信算子 $f$ 与 $g$ 的前反向对称性</div>

Megatron-LM 用一对互为共轭的自定义自动微分算子 $f$ 和 $g$ 完整刻画前向与反向的全部张量并行同步：

| 算子 | 前向传播（Forward） | 反向传播（Backward） |
| :---: | :--- | :--- |
| **$f$**（入口） | **Identity**（恒等拷贝，0 通信） | **`AllReduce`（Sum）**（归约各卡对共享输入 $X$ 的梯度） |
| **$g$**（出口） | **`AllReduce`（Sum）**（汇总各卡局部矩阵乘结果） | **Identity**（恒等传递完整上游梯度，0 通信） |

</div>

{% details 展开推导：为什么反向传播中 $f$ 必须是 AllReduce、而 $g$ 必须是 Identity？ %}

设总损失函数为 $\mathcal{L}$，下游传回的完整输出梯度为 $\nabla Z = \frac{\partial \mathcal{L}}{\partial Z_{\text{pre}}}$（在所有 GPU 上相同），我们来显式求导：

1. **穿过算子 $g$（$Z_{\text{pre}} = \sum_{i=1}^{t} Z_i$）**：
   根据求和操作的导数法则：
   $$\frac{\partial \mathcal{L}}{\partial Z_i} = \frac{\partial \mathcal{L}}{\partial Z_{\text{pre}}} \cdot \frac{\partial Z_{\text{pre}}}{\partial Z_i} = \nabla Z \cdot I = \nabla Z$$
   可见每张 GPU 需要的局部输出梯度 $\nabla Z_i$ 就是完整的 $\nabla Z$，无需任何跨卡通信，故 **$g$ 的反向是 Identity**。
2. **穿过第二层行并行（$Z_i = Y_i B_i$）与 GeLU（$Y_i = \text{GeLU}(U_i)$，其中 $U_i = X A_i$）**：
   - GPU $i$ 本地独立计算权重梯度与局部隐藏梯度（0 通信）：
     $$\nabla B_i = Y_i^\top (\nabla Z), \qquad \nabla Y_i = (\nabla Z) B_i^\top, \qquad \nabla U_i = \nabla Y_i \odot \text{GeLU}'(U_i)$$
   - GPU $i$ 本地独立计算第一层权重梯度（0 通信）：
     $$\nabla A_i = X^\top (\nabla U_i)$$
   - GPU $i$ 算出本分片对共享输入 $X$ 的局部偏导贡献：
     $$(\nabla X)_i = (\nabla U_i) A_i^\top$$
3. **穿过算子 $f$（$X$ 被扇出复制到 $t$ 张卡）**：
   由多元链式法则，共享输入 $X$ 的完整梯度必须把所有并行分支的贡献相加：
   $$\nabla X = \sum_{i=1}^{t} (\nabla U_i) A_i^\top = \sum_{i=1}^{t} (\nabla X)_i$$
   因此必须在此处执行一次全局求和归约——即 **$f$ 的反向是 `AllReduce`（Sum）**！

{% enddetails %}

### 3. Multi-Head Self-Attention 层的张量并行

多头自注意力天然具备跨头独立性，正好复用与 FFN 完全相同的「**先列并行、后行并行**」模板：

1. **Q / K / V 投影按列（按注意力头）切分**：
   将 $W_Q, W_K, W_V$ 均按列均分到 $t$ 张 GPU 上，使每张 GPU 负责 $n_{\text{heads}} / t$ 个完整的注意力头，得到分片：
   $$Q = [Q_1, Q_2], \qquad K = [K_1, K_2], \qquad V = [V_1, V_2]$$
2. **头内注意力计算（零通信！）**：
   每个注意力头的点积注意力 $\text{Softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_k}}\right) V_i$ 完全独立于其他头，GPU1 和 GPU2 各自在本地完成 $Q_i, K_i, V_i$ 矩阵乘、Softmax、Attention Dropout 并输出 $Y_1, Y_2$，**无需 AllReduce**。
3. **输出投影 $B = W_O = \begin{bmatrix}B_1 \\ B_2\end{bmatrix}$ 按行切分**：
   每张 GPU 独立计算 $Z_i = Y_i B_i$，再通过算子 $g$ 执行 **1 次 `AllReduce`** 汇总后接 Dropout 输出 $Z$。

```text
         ┌──► X ──► [Q1, K1, V1] ──► [Attn + Softmax + Dropout] ──► Y1 ──► [Y1 B1] ──► Z1 ──┐ (GPU 1)
X ──► [f]                                                                                   ├──► [g] ──► [Dropout] ──► Z
         └──► X ──► [Q2, K2, V2] ──► [Attn + Softmax + Dropout] ──► Y2 ──► [Y2 B2] ──► Z2 ──┘ (GPU 2)
               └────────── 按列（按 Head）切分，零通信 ──────────┘    └── 行切分 W_O ──┘
```

> **约束条件**：张量并行度 $t$ 必须整除总注意力头数 $n_h$；对于采用分组查询注意力（GQA，详见 [Lecture 05 · LLM 架构](../lec05-llm-architecture/)）的现代模型，若 $t$ 超过 KV 头数 $n_{kv}$，则需在多张卡间复制部分 KV 头权重。

### 4. Embedding 层、融合交叉熵与非并行算子

#### （1）Input Embedding 与 Output Embedding（词表并行）

在大词表模型（如 $V = 50\text{k} \sim 150\text{k}$）中，嵌入矩阵 $E \in \mathbb{R}^{H \times V}$ 参数量巨大（且输入/输出嵌入常共享权重），也需跨 GPU 切分：

- **Input Embedding（输入嵌入层）**：
  将权重按列（沿词表维度 $V$）切分为 $E = [E_1, E_2]$（每张 GPU 保存 $V/t$ 个词元的嵌入向量）。给定输入 token 序列，每张卡仅查找属于自身词表区间的 token，区间外的位置掩码置零，随后执行 **1 次 `AllReduce`（Sum）** 即可合成完整的输入嵌入张量。
- **Output Embedding（输出线性层）与融合 Cross-Entropy**：
  采用同样的列切分权重 $E = [E_1, E_2]$，各卡并行执行矩阵乘得到局部词表 Logits：
  $$\text{GEMM: } [Y_1, Y_2] = [X E_1,\; X E_2]$$
  若直接将 $[Y_1, Y_2]$ 通过 `AllGather` 拼成完整词表 Logits 再算 Softmax + Cross-Entropy，通信张量尺寸高达 $[b, s, V]$（例如 $b=4, s=4096, V=128\text{k}$ 时单次 FP16 张量达 **4.2 GB**！）。
  **关键优化：将 Output Embedding 与 Cross-Entropy Loss 算子融合（Parallel Cross-Entropy）**。各卡仅在本地计算局部最大 logit、局部指数和与目标词元 logit，仅需跨卡归约极小的标量统计量（全局 $\max$、全局 $\sum \exp$ 与目标类概率/损失），将通信量从 $O(b \cdot s \cdot V)$ 骤降至 **$O(b \cdot s)$**（如需对外输出完整概率分布时再视情况执行 `AllGather`）。

#### （2）LayerNorm、Dropout 与残差连接

- **跨卡复制执行（Duplicate across GPUs）**：`LayerNorm`、非并行区的 `Dropout` 与残差连接（Residual Connections）本身参数量极小（仅 $O(h)$），切分不仅省不下多少参数显存，反而引入额外同步；因此在标准 Megatron-LM TP 中，这些算子在所有 TP GPU 上**直接复制执行**。
- **独立参数优化**：每个模型并行 Worker 只持有并独立更新属于自己的那一份权重切片（对应优化器状态也自动按 $1/t$ 切分，无需跨 TP 组做权重 AllReduce）。
- **Dropout 随机数种子一致性**：在复制区域（如残差连接前的 Dropout），所有 TP GPU 必须使用**相同的 RNG 种子**以确保各卡得到完全一致的激活；在并行分支内部（如 Attention Dropout），各卡使用**不同的 RNG 种子**以保证不同注意力头独立随机失活。

> **工程延伸（Sequence Parallelism）**：尽管 LayerNorm 与 Dropout 参数极小，但它们缓存的**激活张量** $[b, s, h]$ 在各卡上仍存在 $t$ 份冗余。Megatron-LM v3 通过在 LayerNorm/Dropout 区间沿序列维度 $s$ 切分激活，将前反向的 `AllReduce` 拆解为 `ReduceScatter`（进入 LayerNorm 前）+ `AllGather`（进入 Attention/FFN 前），在**总通信量严格不变**的前提下将这部分激活显存也降为 $1/t$。

### 5. 定量分析：单层 Transformer 的 TP 通信量与带宽门槛

{% details 展开推导：单层 Transformer 的 TP 通信总量与算通比（为什么 TP 必须留在单节点内？） %}

考虑单个 Transformer 层，微批大小 $b$、序列长度 $s$、隐藏维度 $h$、张量并行度 $t$、16-bit 精度（2 bytes/元素）：

1. **每层同步次数**：
   - 前向：Attention 出口 $g$（1 次 `AllReduce`）+ FFN 出口 $g$（1 次 `AllReduce`）= **2 次**；
   - 反向：FFN 入口 $f$（1 次 `AllReduce`）+ Attention 入口 $f$（1 次 `AllReduce`）= **2 次**；
   - 单层合计 **4 次 `AllReduce`**，每次同步的张量大小为 $S_{\text{tensor}} = 2 b s h \text{ bytes}$。
2. **单卡单层通信总量（Ring AllReduce）**：
   一次 Ring AllReduce 每卡收发总字节数为 $2\frac{t-1}{t} S_{\text{tensor}}$，因此单层总通信量为：
   $$V_{\text{TP, layer}} = 4 \times 2 \frac{t - 1}{t} \cdot (2 b s h) = 16 \frac{t - 1}{t} b s h \text{ bytes}$$
3. **对比单层计算量（前向 + 反向）**：
   单层 Transformer 矩阵乘总 FLOPs 约为 $24 b s h^2$（前向）$+ 48 b s h^2$（反向）$= 72 b s h^2$，均分到 $t$ 张卡上每卡为 $\frac{72 b s h^2}{t}$ FLOPs。
4. **每卡计算通信比（FLOPs / Byte）**：
   $$\frac{\text{FLOPs}_{\text{per GPU}}}{V_{\text{TP, layer}}} = \frac{72 b s h^2 / t}{16 \frac{t-1}{t} b s h} = \frac{4.5 h}{t - 1}$$
   观察关键结论：
   - 该比值与批大小 $b$、序列长度 $s$ **完全无关**（增大 batch 不能像 PP 那样摊薄 TP 通信占比！）；
   - 随着 $t$ 增大，每卡计算量按 $1/t$ 缩小而通信量趋于常数，算通比按 $1/(t-1)$ 急剧恶化；
   - **硬件代入校验**（取 $h = 8192, t = 8$）：算通比约为 $\frac{4.5 \times 8192}{7} \approx 5266 \text{ FLOPs/Byte}$。在 A100（~312 TFLOPS 算力）上要使通信不拖累计算，所需单卡互联带宽至少为 $\frac{312 \times 10^{12}}{5266} \approx 59 \text{ GB/s}$（在 H100 ~989 TFLOPS 上更需 **~188 GB/s**）。
   - 单节点内 NVLink/NVSwitch 双向带宽达 **600–900 GB/s**，完全可以支撑 TP；一旦跨越服务器节点，InfiniBand 单卡带宽骤降至 **25–50 GB/s**，TP 立即陷入严重通信瓶颈！

{% enddetails %}

---

## 七、3D 混合并行与集群配比法则（TP + PP + DP）

训练百亿至万亿参数模型时，单一并行维度无法同时满足显存容量、高硬件利用率与大规模扩展需求，生产集群普遍采用 **3D 混合并行**：将总计 $n$ 张 GPU 组织为三维网格：

$$n = t \times p \times d$$

其中 $t$ 为张量并行度（TP），$p$ 为流水线并行度（PP），$d$ 为数据并行度（DP）。

```text
  ┌──────────────── Pipeline MP Partition #1 (Node 0) ────────────────┐      ┌──────────────── Pipeline MP Partition #2 (Node 1) ────────────────┐
  │  ┌────────────── Tensor MP Partition #1 (GPU 0..3) ─────────────┐ │      │  ┌────────────── Tensor MP Partition #1 (GPU 0..3) ─────────────┐ │
  │  │  Transformer Layer #1 (上半张量分片: Attention + FFN)         │ │      │  │  Transformer Layer #2 (上半张量分片: Attention + FFN)         │ │
  │  └──────────────────────────────────────────────────────────────┘ │ ───► │  └──────────────────────────────────────────────────────────────┘ │
  │                       ↕  NVLink (节点内高速 AllReduce)             │ P2P  │                       ↕  NVLink (节点内高速 AllReduce)             │
  │  ┌────────────── Tensor MP Partition #2 (GPU 4..7) ─────────────┐ │ (IB) │  ┌────────────── Tensor MP Partition #2 (GPU 4..7) ─────────────┐ │
  │  │  Transformer Layer #1 (下半张量分片: Attention + FFN)         │ │      │  │  Transformer Layer #2 (下半张量分片: Attention + FFN)         │ │
  │  └──────────────────────────────────────────────────────────────┘ │      │  └──────────────────────────────────────────────────────────────┘ │
  └───────────────────────────────────────────────────────────────────┘      └───────────────────────────────────────────────────────────────────┘
```

Megatron-LM（Narayanan et al., SC 2021）通过理论建模与大规模集群实测，给出了两条指导工业界至今的黄金配置法则。

### 1. 法则一（Takeaway #1）：节点内用 TP，跨节点用 PP

<div class="takeaway">
<div class="box-label">Takeaway #1 · TP 与 PP 的硬件边界划分</div>

在由单机 $g$-GPU 服务器组成的集群中，**张量并行度 $t$ 应尽量限制在单机 GPU 数量 $g$ 以内（$t \le g$）**，充分利用节点内 NVLink/NVSwitch 高速互联；当单台服务器显存仍不足以容纳模型时，再通过**跨节点流水线并行 $p$** 扩展模型容量。简言之：**TP for in-node parallel computing, PP for cross-node scaling**。

</div>

下表还原 Megatron-LM 论文 Figure 13 在 **64 张 A100 GPU（8 节点 × 8 GPU/节点，即 $g=8$）** 上训练 **GPT-162.2B** 模型时，固定总模型并行度 $p \times t = 64$（$d = 1$）下不同 $(p, t)$ 配比的单卡实测算力吞吐（Achieved TFLOP/s per GPU）：

| 并行配置 $(p, t)$ | TP 是否跨节点？ | Batch Size = 32（TFLOP/s / GPU） | Batch Size = 128（TFLOP/s / GPU） | 性能瓶颈归因 |
| :---: | :---: | :---: | :---: | :--- |
| **$(2, 32)$** | 是（跨 4 节点） | ~103 | ~108 | 每层 4 次 AllReduce 穿越低速跨节点网络，通信严重阻塞 |
| **$(4, 16)$** | 是（跨 2 节点） | ~134 | ~146 | 跨节点 AllReduce 仍消耗可观带宽 |
| **$(8, 8)$** | **否（恰好 $t = g = 8$）** | **~140（最高）** | **~165（最高）** | **TP 全落单机 NVLink，PP 仅跨节点传小体积点对点激活** |
| **$(16, 4)$** | 否 | ~111 | ~162 | $p$ 翻倍导致流水线气泡增大（小 Batch=32 时退化极其明显） |
| **$(32, 2)$** | 否 | ~91 | ~148 | 流水线过深（32 级），气泡占比居高不下 |

### 2. 法则二（Takeaway #2）：最小化模型并行规模 $M = t \cdot p$，用 DP 水平扩展集群

<div class="takeaway">
<div class="box-label">Takeaway #2 · 模型并行与数据并行的协同缩放</div>

联合使用模型并行与数据并行时，应选取**刚好使模型参数与中间元数据装入显存的最小总模型并行度 $M = t \cdot p$**；在此基础上，应一律使用**数据并行**（$d$）将训练扩展到更多 GPU 上。

</div>

这一法则不仅能最小化跨卡同步开销，还蕴含一个反直觉但极为优美的数学结论：**在固定集群总卡数 $n$ 与全局批大小 $B$ 时，增大数据并行度 $d$（等价于减小流水线深度 $p$）反而会严格缩小流水线气泡！**

<div class="formula-card">
<div class="box-label">核心方程 · 3D 并行下流水线气泡随数据并行度 $d$ 的衰减规律</div>

设集群总 GPU 数为 $n = d \cdot p \cdot t$，全局批大小为 $B$，单个微批大小为 $b$，令总微批配额 $b' = B / b$。则每个数据并行副本分配到的微批次数为 $m = b' / d$，流水线深度为 $p = \frac{n}{t \cdot d}$。代入流水线气泡与计算时间比：

$$\text{Bubble}(d) = \frac{p - 1}{m} = \frac{\dfrac{n}{t \cdot d} - 1}{b' / d} = \frac{n / t - d}{b'}$$

</div>

{% details 展开推导：精准复现 Megatron-LM Figure 6 的四条曲线数据 %}

取张量并行度 $t = 1$（对应讲义第 36 页 Figure 6，横轴为数据并行度 $d$，纵轴为流水线气泡占比），公式化简为：

$$\text{Bubble}(d) = \frac{n - d}{b'}$$

逐一检验图中的四组曲线与关键数据点：

1. **曲线一（$n = 32,\; b' = 32$）**：
   - $d = 1$（全用 PP，$p = 32, m = 32$）：$\text{Bubble} = \frac{32 - 1}{32} = 0.969$（近乎一半总时间都在空转！）；
   - $d = 8$（$p = 4, m = 4$）：$\text{Bubble} = \frac{32 - 8}{32} = 0.750$；
   - $d = 16$（$p = 2, m = 2$）：$\text{Bubble} = \frac{32 - 16}{32} = 0.500$；
   - $d = 32$（纯 DP，$p = 1, m = 1$）：$\text{Bubble} = \frac{32 - 32}{32} = 0.000$（气泡归零）。
2. **曲线二（$n = 32,\; b' = 128$）**：
   - 全局批配额扩大 4 倍后，气泡整体压至 $1/4$：$d = 1 \to 0.242$，$d = 16 \to 0.125$，$d = 32 \to 0$。
3. **曲线三（$n = 128,\; b' = 128$）**：
   - $d = 1 \to 0.992$，$d = 32 \to 0.750$，$d = 64 \to 0.500$。
4. **曲线四（$n = 128,\; b' = 512$）**：
   - $d = 1 \to 0.248$，$d = 32 \to 0.188$，$d = 64 \to 0.125$。

**物理直觉**：当 $d$ 增大一倍时，虽然每个 DP 副本分到的微批次数 $m$ 减半（不利于消泡），但流水线级数 $p$ 也同时减半，而气泡分子是 **$p - 1$** 而不是 $p$！$p - 1$ 的缩减幅度严格大于 $p$ 的缩减幅度（尤其当 $p$ 较小时），因此分子除以分母后反而严格下降。唯一边界约束是必须满足 $m = b'/d \ge 1$（至少保证每副本有 1 个微批次），以及全局 Batch Size 受优化泛化上限约束。

{% enddetails %}

---

## 八、全讲总结、工程自检与延伸阅读

### 1. 并行维度全景速查表

| 维度 | 切分对象 | 主要通信原语 | 典型通信量级 | 节点部署层级 | 核心优化手段 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **流水线并行（PP）** | 模型层（水平切分） | 点对点 `Send / Recv` | 极小（仅边界激活 $O(bsh)$） | **跨节点**（InfiniBand） | 微批次（GPipe）、梯度检查点、1F1B、交错分块（Interleaved 1F1B） |
| **张量并行（TP）** | 权重矩阵与注意力头（层内切分） | 集合 `AllReduce` / `AllGather` | 极大（每层 4 次 $O(bsh)$） | **单节点内**（$t \le g$，NVLink） | 列并行+行并行配对、Vocab-Parallel + 融合 Cross-Entropy、Sequence Parallel |
| **数据并行（DP）** | 训练样本批次 | 集合 `AllReduce`（或 ZeRO `RS + AG`） | $O(\Phi)$（每步仅 1 次，可与反向重叠） | **最外层跨集群** | 梯度分桶重叠、ZeRO Stage 1/2/3 分片（详见 [L12](../lec12-data-parallel/) / [L15](../lec15-zero/)） |
| **专家并行（EP）** | MoE 稀疏专家子网 | 集合 `All-to-All` | 随 Top-$k$ 与 Token 数变化 | 节点内或高速多节点 | 容量因子与负载均衡（详见 [L14](../lec14-moe/)） |

### 2. 工程自检题（Quiz 演练）

{% details 自检题 1：为什么在 8 卡 80 GB H100 单机上训练 70B 参数模型时，不能仅靠 TP=8 或仅靠 DDP？应如何定量核算？ %}

**参考解析**：
1. **静态显存核算**：70B 模型在 16-bit 混合精度 + FP32 Adam 下静态显存为 $16 \times 70 = 1120 \text{ GB}$。
2. **仅用 DDP（$d=8$）**：每张卡仍需存放完整的 `1120 GB` 静态显存，远超 80 GB，直接 OOM。
3. **仅用 TP=8（$t=8$）**：将参数、梯度、优化器状态沿张量切分至 8 卡后，每卡静态显存降至 $1120 / 8 = 140 \text{ GB}$，依然超过 80 GB H100 上限（更不用说激活显存与临时通信缓冲区）。
4. **正确方案**：必须跨出单机（至少 2–4 台 8-GPU 节点），在节点内保持 $t = 8$（打满 NVLink），跨节点增加流水线并行 $p \ge 4$（此时单卡静态显存降至 $1120 / (8 \times 4) = 35 \text{ GB}$，留出 `45 GB` 给 1F1B 激活与框架开销）；或者配合 ZeRO-3 / FSDP 跨多节点分片。

{% enddetails %}

{% details 自检题 2：设 $K = 8$ 张卡运行流水线并行，全局微批次数 $M = 32$。分别计算 GPipe、1F1B 与 $v = 2$ 的 Interleaved 1F1B 的气泡/计算比与首卡峰值在途微批次数。 %}

**参考解析**：
1. **GPipe**：
   - 气泡/计算比：$\frac{K - 1}{M} = \frac{7}{32} \approx 21.9\%$（占总墙钟时间比例 $\frac{7}{32+7} = 17.9\%$）；
   - 首卡峰值在途微批次数：$M = 32$。
2. **PipeDream-Flush 1F1B**：
   - 气泡/计算比：与 GPipe 严格相同，仍为 $\frac{7}{32} \approx 21.9\%$；
   - 首卡峰值在途微批次数：$K = 8$（相比 GPipe 显存直接压缩至 **$1/4$**）。
3. **Interleaved 1F1B（$v = 2$）**：
   - 注意 $M = 32$ 满足是 $K = 8$ 整数倍的前提；
   - 气泡/计算比：$\frac{K - 1}{v \cdot M} = \frac{7}{2 \times 32} \approx 10.9\%$（气泡直接减半）；
   - 首卡峰值激活显存相对标准 1F1B 约增加 $1 + \frac{K-1}{Kv} = 1 + \frac{7}{16} = 1.4375\times$，同时 P2P 跨卡通信总量变为 $2\times$。

{% enddetails %}

{% details 自检题 3：在 Megatron-LM 的 FFN 张量并行中，若某工程师误将第一层权重按行切分、第二层权重按列切分，前向与反向总共会比标准方案多出多少次集合通信？ %}

**参考解析**：
- **标准方案（先列后行）**：前向 1 次 `AllReduce`（第二层出口 $g$），反向 1 次 `AllReduce`（第一层入口 $f$），共 **2 次集合通信**。
- **错误方案（先行后列）**：
  1. 第一层行并行输出后，由于 $\text{GeLU}(X_1 A_1 + X_2 A_2) \neq \text{GeLU}(X_1 A_1) + \text{GeLU}(X_2 A_2)$，前向必须在 GeLU 前执行 **1 次 `AllReduce`**（反过来反向在 GeLU 后需传完整梯度，而入口因输入已切分不需 AllReduce）；
  2. 第二层列并行输出后得到分片 $[Z_1, Z_2]$，为进入后续的 LayerNorm 与残差连接，前向出口必须再执行 **1 次 `AllGather`**（对应反向在第二层出口需执行 `ReduceScatter` 或 `AllReduce` 归约）；
  3. 合计前向 2 次、反向 2 次（共 4 次集合通信，且中间激活 $[B, s, 4h]$ 在 `AllReduce` 时维度比隐藏层 $h$ 大 **4 倍**！通信字节数暴增数倍）。

{% enddetails %}

{% details 自检题 4：为什么在 3D 混合并行中，固定总卡数 $n = 64$（8 节点 × 8 GPU）和全局批大小配额 $b' = 64$，将配置从 $(t=8, p=8, d=1)$ 调整为 $(t=8, p=4, d=2)$（前提是显存仍放得下）通常能显著提高端到端吞吐？ %}

**参考解析**：
代入 3D 流水线气泡公式 $\text{Bubble}(d) = \frac{n/t - d}{b'}$（这里 $n/t = 8, b' = 64$）：
- $(t=8, p=8, d=1)$：每个副本 $m = 64$，气泡/计算比 $= \frac{8 - 1}{64} = 10.94\%$；
- $(t=8, p=4, d=2)$：每个副本 $m = 32$，气泡/计算比 $= \frac{8 - 2}{64} = 9.38\%$，气泡下降；
- 进一步看如果 $b' = 16$（小全局 Batch 训练）：$d=1$ 时气泡高达 $7/16 = 43.75\%$，$d=2$ 时降至 $6/16 = 37.5\%$，$d=4$ 时降至 $4/16 = 25\%$！同时更小的 $p$ 减少了跨节点流水线边界数量，且外层 DP 梯度 AllReduce 可以在最后一个微批次反向时通过分桶与计算高度重叠。因此只要显存满足约束，应始终遵循 Takeaway #2：最小化 $M = t \cdot p$，最大化 $d$。

{% enddetails %}

### 3. 下一讲预习文献（Mixture-of-Experts 专家并行）

本讲聚焦稠密模型的层间（PP）与层内（TP）切分；当模型迈入万亿参数时代，条件计算与稀疏路由成为突破算力墙的关键。下一讲 [Lecture 14 · 混合专家模型系统（MoE）](../lec14-moe/) 将深入以下三篇核心论文：

1. **GShard**：Lepikhin et al., *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding*, ICLR 2021.
2. **Switch Transformers**：Fedus et al., *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*, JMLR 2022.
3. **DeepSeekMoE**：Dai et al., *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*, ACL 2024.
