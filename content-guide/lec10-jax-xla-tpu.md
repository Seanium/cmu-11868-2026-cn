<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · JAX 生态与 Flax NNX 分布式训练</div>
    <p>基于函数变换 <code>jit/grad/vmap</code> 与 Flax NNX/Optax/Orbax 构建 24 层 GPT-2，并对比 <code>(8, 1)</code> 数据并行与 <code>(4, 2)</code> 混合并行分片。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · TPU Ironwood 与 TensorCore 微架构</div>
    <p>拆解单芯 2307 TFLOPs BF16 算力、9216 芯片 3D Torus + OCS 集群，以及 VMEM、VPU、XLU 与 256×256 脉动阵列的底层机制。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · XLA 编译栈与 Attention 三核融合</div>
    <p>沿 Jaxpr → StableHLO → HLO 追踪编译优化，揭示 <code>T(8,128)</code> 布局对齐、“幽灵矩阵”重计算与 <code>copy-start/done</code> 异步隐藏延迟。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 512-bit VLIW 流水线与 SPMD 分片</div>
    <p>深入 LLO 512-bit VLIW 指令束的 6 级 Softmax 软件流水，对比编译器自动分片 GSPMD 与显式 <code>shard_map</code> 通信控制。</p>
  </div>
</div>

本讲由 Google CoreML Frameworks 团队的 **Srinath Mandalapu** 主讲，完整贯穿 Google AI 基础设施的四层垂直栈：**前端编程框架**（JAX / Flax NNX / Optax / Orbax）、**专用硬件微架构**（TPU Ironwood 与 TensorCore）、**全图编译器**（StableHLO / XLA HLO / LLO VLIW）以及 **大规模分布式并行**（GSPMD 与 `shard_map`）。配套内核编程见 [Lecture 11 · Pallas 与 Splash Attention](../lec11-pallas-splash-attention/)，TPU 推理系统见 [Lecture 22](../lec22-tpu-inference1/)、[Lecture 23](../lec23-tpu-inference2/) 与 [Assignment 7](../hw7-tpu-inference/)。

---

## 一、JAX AI 全栈生态与 Flax NNX 分布式 GPT-2 实战

### 1.1 JAX 核心哲学与可互操作组件栈

JAX 围绕 **函数式程序变换**（Functional Transformations）与 **XLA 全图编译** 构建，提供近似 NumPy 的声明式接口，并可在不修改业务代码的前提下无缝迁移至 CPU、GPU 与 TPU。其官方生态（[jaxstack.ai](https://jaxstack.ai/)）按职责解耦为五个核心模块：

| 生态组件 | 核心职责与定位 | 关键抽象 / 接口 |
| :--- | :--- | :--- |
| **JAX** | 加速器数值计算引擎与函数变换层 | `jax.numpy` (`jnp`)、`jax.random`、可组合变换 `jit()` / `grad()` / `vmap()` |
| **Flax NNX** | 面向 JAX 的 Pythonic 神经网络库 | 继承 `nnx.Module`，支持标准类属性、权重共享、`__init__` 定义层与 `__call__` 定义前向；原生作为 JAX **Pytree** 接入变换 |
| **Optax** | 梯度处理与优化算法库 | `optax.softmax_cross_entropy_with_integer_labels`、AdamW；通过 `nnx.Optimizer` 将优化器状态与模型参数统一封装 |
| **Orbax** | 分布式检查点持久化与异步恢复 | `orbax.PyTreeCheckpointer`，保留 `NamedSharding` 拓扑信息并支持跨 Mesh 配置加载 |
| **Grain** | 高吞吐、确定性数据加载管道 | 面向大规模 TPU/GPU 集群的高效输入流水线 |

<div class="intuition-box">
<div class="box-label">为什么 Flax NNX 替代了早期的无状态 Flax Linen？</div>

JAX 的 `jit`、`grad`、`vmap` 要求被变换的函数保持 **纯函数语义**（无隐式外部可变状态），传统方案必须把参数字典 `params` 与模型定义完全剥离传递。**Flax NNX** 在保留原生 Pytree 兼容性的同时恢复了 Python 原生面向对象语义：层实例保存在 `self` 属性中，权重共享只需普通的 Python 对象引用（如将输入词嵌入矩阵复用于输出投影），而 `nnx.jit` / `nnx.value_and_grad` / `nnx.state` 会在边界自动完成“对象状态 $\leftrightarrow$ 纯函数 Pytree”的拆分与写回。生产级参考可见 MaxText 的 [`gpt_oss.py`](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/MaxText/layers/gpt_oss.py)。

</div>

### 1.2 实战蓝图：24 层 GPT-2 架构与超参数配置

讲义以一个 24 层 GPT-2 语言模型（参照 Jay Alammar *The Illustrated GPT-2* 与 PyTorch GPT-2 基准实现）贯穿分布式训练设计。核心超参数如下：

| 配置项 | 取值 | 系统与架构含义 |
| :--- | :--- | :--- |
| `num_transformer_blocks` | `24` | 堆叠 24 个结构相同的 Pre-LN Transformer Block |
| `seqlen` | `1024` | 上下文序列长度 $S = 1024$ |
| `embed_dim` | `1024` | 隐藏层维度 $d_{\text{model}} = 1024$ |
| `num_heads` | `16` | 注意力头数 $H = 16$，单头维度 $d_{\text{head}} = 1024 / 16 = 64$ |
| `feed_forward_dim` | `4 * embed_dim` (`4096`) | MLP 中间层宽度 $d_{\text{ff}} = 4096$ |
| `batch_size` | `32` | 全局批大小 $B = 32$，每步处理 $32 \times 1024 = 32{,}768$ tokens |
| `dropout_rate` | `0.1` | 训练期 Dropout 比例 |
| `max_steps` | `600000 * 12 // batch_size` (`225,000`) | 总训练步数（对应约 $7.37\text{B}$ tokens） |
| `init_learning_rate` / `weight_decay` | `5e-4` / `1e-1` | AdamW 初始学习率与解耦权重衰减系数 |

模型在 Flax NNX 中拆分为三层模块：

1. **`TokenAndPositionEmbedding(nnx.Module)`**：分别查表获取词元嵌入与位置嵌入并相加：
   $$x = \text{Embed}_{\text{token}} + \text{Embed}_{\text{pos}}$$
2. **`TransformerBlock(nnx.Module)`**：采用 **Pre-LN** 结构（先归一化再进入子层，提高深层训练稳定性），由因果掩码多头注意力（Masked MHA）与两层 GELU 前馈网络（MLP）组成：
   $$x \leftarrow x + \text{Attention}\big(\text{LN}(x)\big), \qquad x \leftarrow x + \text{MLP}\big(\text{LN}(x)\big)$$
3. **`GPT2(nnx.Module)`**：依次堆叠 24 个 `TransformerBlock`，末端接 Final LayerNorm 与词表投影层，并采用 **权重绑定**（Weight Tying）——直接复用输入层的 Token Embedding 权重完成输出 logits 投影，显著减少词表参数量并起到正则化作用。

{% details 展开推导：该 24 层 GPT-2 配置的总参数量与静态显存估算 %}

设词表大小采用标准 GPT-2 的 $V = 50{,}257$，上下文长度 $S = 1024$，$d = 1024$，$d_{\text{ff}} = 4096$，$L = 24$：

1. **嵌入层参数**（采用权重绑定，输出投影不重复计入）：
   $$N_{\text{emb}} = V \cdot d + S \cdot d = 50{,}257 \times 1024 + 1024 \times 1024 \approx 52.51\text{M}$$
2. **单层 Transformer Block 参数**（含偏置与两处 LayerNorm）：
   - **Masked MHA**：$Q, K, V, O$ 四个 $d \times d$ 投影矩阵及其偏置，共 $4 d^2 + 4 d = 4 \times 1024^2 + 4096 \approx 4.198\text{M}$。
   - **MLP**：上投影 $[d, 4d]$ 与下投影 $[4d, d]$ 及偏置，共 $8 d^2 + 5 d = 8 \times 1024^2 + 5120 \approx 8.394\text{M}$。
   - **两个 LayerNorm**：共 $4 d = 4{,}096$。
   - 单层合计约 $12 d^2 + 13 d \approx 12.596\text{M}$；24 层合计 $24 \times 12.596\text{M} \approx 302.31\text{M}$。
3. **总参数量**：
   $$\Phi \approx 52.51\text{M} + 302.31\text{M} \approx \mathbf{354.8\text{M}}\text{（即经典的 GPT-2 Medium 规模）}$$

在混合精度 AdamW 训练下（每参数 16 字节：2B BF16 权重 + 2B 梯度 + 4B FP32 主权重 + 8B 一阶/二阶动量），静态状态约 $5.68\text{ GB}$；而当模型放大至百亿级时，单芯片 HBM 将无法容纳完整副本，必须引入模型轴分片。

{% enddetails %}

### 1.3 设备网格与参数分片：`(8, 1)` 纯数据并行 vs `(4, 2)` 混合并行

JAX 将分布式物理设备抽象为带命名轴的多维 **设备网格**（`Mesh`），通过 `PartitionSpec` (`P`) 声明张量各维如何映射到网格轴：

- **`None`**：该维度在对应网格轴上 **完整复制**（Replicated）。
- **`'model'` / `'batch'`**：该维度沿对应网格轴 **均匀切分**（Sharded）。

借助 `nnx.with_partitioning`，可以在参数初始化阶段直接把 `PartitionSpec` 绑定到变量元数据上。例如对权重矩阵 $W \in \mathbb{R}^{1024 \times 512}$ 指定 `kernel_init = nnx.with_partitioning(init_fn, P(None, 'model'))`：

```python
# 方案 A：8 路纯数据并行（DP=8, TP=1）
mesh_dp = Mesh(mesh_utils.create_device_mesh((8, 1)), ('batch', 'model'))

# 方案 B：4 路数据并行 × 2 路张量并行（DP=4, TP=2）
# （注：原始讲义第 10 页代码行误写为 (8, 1)，此处已按页面标题与拓扑修正为 (4, 2)）
mesh_hybrid = Mesh(mesh_utils.create_device_mesh((4, 2)), ('batch', 'model'))
```

下面以多头注意力层 `nnx.MultiHeadAttention`（$d_{\text{model}} = 1024$，$H = 16$，$d_{\text{head}} = 64$）为例对比两种网格配置的物理存储与集合通信差异：

```python
self.mha = nnx.MultiHeadAttention(
    num_heads=num_heads,
    in_features=embed_dim,
    kernel_init=nnx.with_partitioning(
        nnx.initializers.xavier_uniform(),
        NamedSharding(mesh, P(None, 'model')),
    ),
    bias_init=nnx.with_partitioning(
        nnx.initializers.zeros_init(),
        NamedSharding(mesh, P('model')),
    ),
)
```

| 对比维度 | 方案 A：`Mesh (8, 1)` 纯数据并行 | 方案 B：`Mesh (4, 2)` 混合张量/数据并行 |
| :--- | :--- | :--- |
| **并行策略** | 8 路 Data Parallel（`'model'` 轴大小为 1） | 4 路 Data Parallel $\times$ 2 路 Tensor Parallel |
| **全局批切分**（$B=32$） | 切成 8 份，每颗 TPU 处理 **4 条**独立样本 | 切成 4 份，每组 2 颗 TPU 协同处理 **8 条**样本 |
| **示例权重 `[1024, 512]`** | 每颗 TPU 完整存储 `[1024, 512]` | 沿列切分为 2 份，每颗 TPU 仅存 `[1024, 256]` |
| **MHA Q/K/V 权重与偏置**<br>`[1024, 16, 64]` / `[16, 64]` | 每颗 TPU 存储全部 **16 个头** | 沿头维度切分，每颗 TPU 仅存 **8 个头** |
| **MHA 输出投影与偏置**<br>`[16, 64, 1024]` / `[1024]` | 全量复制到 8 颗设备 | 权重沿输入头维度切分，2 卡合力完成输出投影 |
| **XLA 自动注入通信** | 反向传播沿 8 卡 `'batch'` 轴执行 **All-Reduce** 同步梯度 | **组内**（`'model'` 轴）：All-Gather / Reduce-Scatter 交换局部激活；<br>**组间**（`'batch'` 轴）：跨 4 个副本组执行 All-Reduce 同步梯度 |

### 1.4 端到端 JIT 训练步、训练循环与 Orbax 异步检查点

`@nnx.jit` 会将前向推理、损失计算、反向求导、跨卡梯度同步（All-Reduce）与优化器状态原地更新编译为 **单一 XLA 执行图**，消除 Python 调度开销并直接在 TPU HBM 上原地更新分片参数：

```python
@nnx.jit
def loss_fn(model, batch):
    logits = model(batch[0])
    loss = optax.softmax_cross_entropy_with_integer_labels(
        logits=logits,
        labels=batch[1],
    ).mean()
    return loss, logits

@nnx.jit
def train_step(
    model: nnx.Module,
    optimizer: nnx.Optimizer,
    metrics: nnx.MultiMetric,
    batch,
):
    grad_fn = nnx.value_and_grad(loss_fn, has_aux=True)
    (loss, logits), grads = grad_fn(model, batch)
    metrics.update(loss=loss, logits=logits, labels=batch[1])
    optimizer.update(grads)
```

外层训练循环使用 `jax.device_put` 按 `NamedSharding(mesh, P('batch', None))` 将每个 batch 精确分片下发至设备网格，并每隔 200 步汇总训练指标与执行验证集无梯度前向评估：

```python
while True:
    input_batch, target_batch = get_batch("train")
    train_step(
        model,
        optimizer,
        train_metrics,
        jax.device_put(
            (input_batch, target_batch),
            NamedSharding(mesh, P('batch', None)),
        ),
    )

    if step % 200 == 0:
        # 1. 拉取并记录训练损失
        train_loss = float(train_metrics.compute())
        metrics_history['train_loss'].append(train_loss)

        # 2. 验证集评估（仅调用 loss_fn，不触发反向传播）
        input_val_batch, target_val_batch = get_batch('val')
        loss, logits = loss_fn(
            model,
            jax.device_put(
                (input_val_batch, target_val_batch),
                NamedSharding(mesh, P('batch', None)),
            ),
        )
        val_metrics.update(val_loss=loss, logits=logits)
        val_loss = float(val_metrics.compute())
```

在长周期训练中，**Orbax** 通过 `PyTreeCheckpointer` 实现异步落盘与“零内存浪费”的抽象结构恢复：

```python
# --- 保存：提取保留 NamedSharding 信息的 Pytree 状态并异步落盘 ---
checkpointer = orbax.PyTreeCheckpointer()
train_state = nnx.state(model)
checkpointer.save(checkpoint_path, train_state)

# --- 恢复：先用 eval_shape 构建零显存抽象蓝图，再按目标 Mesh 映射加载 ---
model = nnx.eval_shape(lambda: create_model(rngs=nnx.Rngs(0)))
state = nnx.state(model)
checkpointer = orbax.PyTreeCheckpointer()
state = checkpointer.restore(checkpoint_path, item=state)
nnx.update(model, state)
```

`nnx.eval_shape` 仅做抽象形状推演而不分配物理 HBM，使 `checkpointer.restore` 能够将旧检查点直接重分片加载到 **不同拓扑的 TPU Mesh**（例如训练用 `(8, 1)`，推理恢复到 `(1, 4)`）中。

---

## 二、TPU Ironwood 芯片、3D Torus 互联与 TensorCore 微架构

理解 XLA 为何做出特定的布局、融合与调度决策，必须先看清底层 **TPU Ironwood** 的物理约束。

### 2.1 Ironwood 芯片规格与 9,216 芯片 Superpod 拓扑

| 层级与指标 | TPU Ironwood 规格 | 架构说明 |
| :--- | :--- | :--- |
| **单芯片计算核心** | **2 个 TensorCore** + **4 个 SparseCore** | TensorCore 承担稠密矩阵/向量计算；SparseCore 专攻稀疏嵌入查表与集合通信卸载 |
| **单芯片峰值算力** | **2,307 TFLOPs** (BF16) / **4,614 TFLOPs** (FP8) | FP8 算力为 BF16 的精确 2 倍 |
| **单芯片高带宽显存（HBM）** | **192 GiB** 容量，**7,380 GB/s** 带宽 | 约 $7.38\text{ TB/s}$ 内存带宽 |
| **片间互联（ICI）** | **1,200 GB/s** 双向带宽/芯片（$= \mathbf{9.6\text{ Tb/s}}$） | 每芯片直连 **6 个邻居**，构成三维正交环面 |
| **数据中心网络（DCN）** | **100 Gb/s** /芯片（$= 12.5\text{ GB/s}$） | 跨 Pod / 主机级外部网络，带宽远低于 ICI |
| **主机托盘（Host Tray）** | 1 台主机管理 **4 颗** Ironwood 芯片 | 机柜最小控制单元 |
| **基本物理单元（Cube）** | 单机柜 **64 颗芯片**（16 台主机），$4 \times 4 \times 4$ **3D Torus** | 三条独立轴提供高对分带宽与局部低延迟 |
| **Pod / Superpod 规模** | **Pod**：256 芯片；**Superpod**：**9,216 芯片** | 多 Cube 通过 **光路交换机（OCS）** 互联 |
| **Superpod 共享 HBM 总量** | **1.77 PB**（$9216 \times 192\text{ GiB}$） | 支持动态拓扑切片（如 64 / 128 / 512 芯片）与在线故障热切换 |

{% details 展开推导：Ironwood 带宽单位换算、Superpod 总 HBM 与集群总算力 %}

1. **ICI 字节带宽与比特带宽对应验证**：
   $$1{,}200\text{ GB/s} \times 8\text{ bits/Byte} = 9{,}600\text{ Gb/s} = 9.6\text{ Tb/s}$$
   这正是讲义第 18 页（`1200 GB/s`）与第 21 页（`9.6 Tb/s`）两个数值的精确等价关系。对比 DCN（$100\text{ Gb/s} = 12.5\text{ GB/s}$），片内 ICI 带宽是 DCN 的 **$96\times$**，因此分布式策略必须尽量将高通信量的张量并行与 All-Reduce 留在 ICI 3D Torus 域内。
2. **Superpod 共享 HBM 容量**：
   $$9{,}216 \times 192\text{ GiB} = 1{,}769{,}472\text{ GiB} = \frac{1{,}769{,}472}{1024^2}\text{ PiB} = 1.6875\text{ PiB}$$
   若按十进制 $1\text{ PB} = 10^{15}\text{ B}$ 或按 $1{,}769{,}472 \times 10^{-6}$ 近似记法，即为讲义所标注的 **1.77 PB**（严格十进制为 $1{,}769{,}472 \times 1.07374\times 10^9\text{ B} \approx 1.90\text{ PB}$；讲义采用 $1{,}769{,}472\text{ GiB} / 10^6 \approx 1.77\text{ PB}$ 口径）。
3. **Superpod 峰值总算力**：
   - BF16 总算力：$9{,}216 \times 2{,}307\text{ TFLOPs} \approx \mathbf{21.26\text{ EFLOPs}}$
   - FP8 总算力：$9{,}216 \times 4{,}614\text{ TFLOPs} \approx \mathbf{42.52\text{ EFLOPs}}$

{% enddetails %}

**光路交换机（OCS, Optical Circuit Switching）** 是 Ironwood 实现弹性扩展的核心：多个 $4\times 4\times 4$ Cube 通过全光开关互联，具备两项关键系统能力：

- **机柜级容错自愈**：当某个 Cube 或链路出现故障时，OCS 在光层直接绕过故障单元并接入备用 Cube，无需人工重连光纤。
- **无停机动态切片（Dynamic Slicing）**：可按作业需求在线重配置出 `64`（$4\times 4\times 4$）、`128`、`512`（$8\times 8\times 8$）等逻辑切片，同时保持完整的环面回绕连接。

### 2.2 HBM vs VMEM 存储层次、Roofline 拐点与计算–搬运流水线

在 TPU 上衡量算子瓶颈同样遵循 Roofline 模型（详见 [Lecture 03](../lec03-gpu-acceleration/)），其中 **算术强度**（Arithmetic Intensity）定义为浮点运算数与访存字节数之比 $I = \text{FLOPs} / \text{Bytes}$：

<div class="formula-card">
<div class="box-label">TPU Ironwood HBM 屋顶线拐点（Ridge Point）</div>

$$
I_{\text{ridge}}^{\text{BF16}} = \frac{2{,}307 \times 10^{12}\text{ FLOP/s}}{7{,}380 \times 10^{9}\text{ B/s}} \approx \mathbf{312.6\text{ FLOP/B}}, \qquad
I_{\text{ridge}}^{\text{FP8}} = \frac{4{,}614 \times 10^{12}\text{ FLOP/s}}{7{,}380 \times 10^{9}\text{ B/s}} \approx \mathbf{625.2\text{ FLOP/B}}
$$

</div>

这个极高的 HBM 拐点直接决定了 TPU 的存储层次设计：

| 存储层级 | 物理位置与容量 | 带宽特性与拐点效应 | 工程角色 |
| :--- | :--- | :--- | :--- |
| **HBM**（高带宽显存） | 片外堆叠，**10–100+ GiB**（Ironwood 为 **192 GiB**） | 带宽相对算力受限（BF16 需 $>312\text{ FLOP/B}$ 才能打满算力） | 存放模型权重、激活检查点、优化器状态与全局 KV Cache |
| **VMEM**（片上向量暂存器） | 紧邻 TensorCore 计算单元，约 **0.1 GiB** 级别 | 极高片上带宽，**算术强度仅需 10–20 FLOP/B 即可逼近峰值算力** | 充当软件显式管理的超高速工作区，消除 HBM 往返瓶颈 |

为了避免计算单元空等 HBM 数据，TPU 采用三阶段 **DMA–计算流水线**（Pipelining）：

$$\text{Stage 1: HBM} \xrightarrow{\text{异步 DMA}} \text{VMEM} \quad \Vert \quad \text{Stage 2: VPU / MXU 执行算子} \quad \Vert \quad \text{Stage 3: VMEM} \xrightarrow{\text{异步 DMA}} \text{HBM}$$

当流水线处于稳态时，第 $k+1$ 块的预取、第 $k$ 块的计算与第 $k-1$ 块的写回完全重叠，将 HBM 访问延迟隐藏在计算时间之下。

### 2.3 VRF 向量寄存器文件、压缩打包与 VPU 2D SIMD 架构

TensorCore 内部的数据流以 **二维向量寄存器**（VREG / Chunk）为原子单位：

- **VRF 物理组织**：共 **64 个 VREG**，每个 VREG 是一个 **$8\text{ sublanes} \times 128\text{ lanes}$** 的二维阵列，每个格子存放一个 32-bit Word。
- **单个 VREG 与总 VRF 容量推导**：
  $$\text{Size}(\text{VREG}) = 8 \times 128 \times 4\text{ B} = 4{,}096\text{ B} = \mathbf{4\text{ KiB}}, \qquad \text{Size}(\text{VRF}) = 64 \times 4\text{ KiB} = \mathbf{256\text{ KiB}}$$
- **压缩打包与动态行缩放**（Compressed Packing & Dynamic Row Scaling）：当数据类型位宽小于 32 bit（如 `bf16` 为 16 bit、`fp8/int8` 为 8 bit）时，硬件将相邻 sublane 的元素紧凑打包进同一个 32-bit Word 中。此时每个 VREG 的有效逻辑行数扩展为：
  $$R_{\text{logical}} = 8 \times \frac{32}{\text{bit\_width}}$$
  例如 `bf16` 打包后单个 VREG 的逻辑形状变为 $16 \times 128$（数据密度翻倍），`fp8` 变为 $32 \times 128$。

**VPU（Vector Processing Unit）** 与 VREG 几何一一对应，是一个 $8 \times 128 = 1{,}024$ 个执行站点（Sites）组成的 2D SIMD 锁步网格：

- **4-ALU 倍增器**：每个站点配备 **4 个独立浮点 ALU**，单周期可同时发射 4 条不同向量指令（合计 $4{,}096$ 次 FP32 运算/周期）：

```asm
{ // 单时钟周期内，VPU 的 4 个 ALU 并行执行 4 条独立 8x128 向量指令
  v2  = vadd.8x128.f32 v0, v1   // ALU 0: VREG 0 + VREG 1 -> VREG 2
  v5  = vsub.8x128.f32 v3, v4   // ALU 1: VREG 3 - VREG 4 -> VREG 5
  v8  = vmul.8x128.f32 v6, v7   // ALU 2: VREG 6 * VREG 7 -> VREG 8
  v11 = vmax.8x128.f32 v9, v10  // ALU 3: max(VREG 9, VREG 10) -> VREG 11
}
```

- **VPU 峰值算力推导**（设时钟频率 $2.2\text{ GHz}$，每 ALU 每周期支持 1 次 FMA $= 2\text{ FLOPs}$）：
  $$P_{\text{VPU}} = 1{,}024\text{ sites} \times 4\text{ ALUs} \times 2\text{ FLOPs/cycle} \times 2.2\text{ GHz} = 18{,}022.4\text{ GFLOP/s} \approx \mathbf{18.0\text{ TFLOPs}}$$

### 2.4 跨通道通信：`slane` vs `xlane` 归约与双 XLU 单元

VPU 的 128 条 Lane 彼此隔离：同一 Lane 内部的 8 个 Sublane 可直接通过旋转（rotate）与置换通信，但 **跨 Lane 移动数据必须经过专用的 XLU（Cross-Lane Unit）**。这对应两种基础向量归约原语：

<div class="compare-grid">
  <div class="compare-card">
    <h4>Sublane 归约（<code>slane</code>，纵向）</h4>
    <p>在同一条 Lane 内部跨全部 <strong>8 个 Sublane</strong> 纵向聚合（例如全 1 输入求和得 <code>8.0f</code>），最终有效结果落在 <strong>第 0 号 Sublane</strong>，其余 1–7 号 Sublane 为无效垃圾值。</p>
  </div>
  <div class="compare-card">
    <h4>Cross-Lane 归约（<code>xlane</code>，横向）</h4>
    <p>在同一行 Sublane 内跨全部 <strong>128 条 Lane</strong> 经 XLU 横向聚合（例如全 1 输入求和得 <code>128.0f</code>），结果在 SIMD 宽度上保持一致，供后续广播或逐元素运算使用。</p>
  </div>
</div>

**XLU（Cross-Lane Unit）** 提供三类独立于 MXU 的数据重排与归约硬件能力（TPU Ironwood 每个 TensorCore 配备 **两套**，在指令跟踪中记为 `XLU 0` 与 `XLU 1`）：

1. **硬件归约树（Reducer Unit, RU）**：通过二叉树（$\log_2 128 = 7$ 级折叠）跨 128 条 Lane 高速求解单一 Max / Min / Sum。
2. **数据重排（Transposes & Permutations）**：直接完成 $N \times M \to M \times N$ 转置与通道洗牌，不占用 MXU 算力。
3. **全交叉开关广播（$128 \times 128$ Crossbar）**：将任意单条 Lane 的标量值在极短延迟内广播至全部 128 条 Lane。

### 2.5 MXU 256×256 脉动阵列：权重驻留数据流与 $3N - 1$ 延迟证明

**MXU（Matrix Multiply Unit）** 是 TensorCore 的绝对算力引擎：

- **硬件规模**：$256 \times 256$ 二维处理单元（PE）网格，单 MXU 包含 **$65{,}536$ 个乘累加（MAC）单元**。
- **混合精度设计**：输入以 `bfloat16` 流动，内部累加全程采用 **FP32** 以保证大维度点积的数值稳定性。
- **物理互联优势**：中间部分和通过 PE 间的超短相邻连线逐拍传递，完全避免了每个乘加操作往返寄存器文件或 VMEM 的能量与带宽开销。
- **权重驻留（Weight-Stationary）数据流**：
  - 权重矩阵预加载并驻留在 $256 \times 256$ 网格的每个 PE 内；
  - 激活矩阵以 **对角错峰**（staggered diagonal）形态自顶向下垂直流入；
  - 部分和沿行水平推进并逐级累加，最终从边缘流出；
  - **极致数据复用**：每个激活元素横向/纵向跨越阵列被复用 **256 次**，每个输出部分和累计 **256 次** 乘加。

以讲义第 31–39 页的 **$3 \times 3$ 脉动阵列计算 $Y = W X$**（权重 $W \in \mathbb{R}^{3\times 3}$，批大小 3 的输入 $X \in \mathbb{R}^{3\times 3}$，其中输出元素定义为 $Y_{b, i} = \sum_{j=1}^{3} W_{i, j} X_{b, j}$）为例，逐时钟周期追踪数据波前：

| 时钟周期 $t$ | 本拍新进入网格边界的错峰输入 | 网格中正在推进的典型累加计算 | 本拍流出完成的最终结果 |
| :--- | :--- | :--- | :--- |
| **$t = 1$** | $X_{11} \to (1,1)$ | $W_{11}X_{11}$ | —（填充阶段 Fill） |
| **$t = 2$** | $X_{21} \to (1,1)$，$X_{12} \to (1,2)$ | $(1,2)$ 算 $W_{11}X_{11} + W_{12}X_{12}$；$(2,1)$ 算 $W_{21}X_{11}$ | — |
| **$t = 3$** | $X_{31} \to (1,1)$，$X_{22} \to (1,2)$，$X_{13} \to (1,3)$ | $(1,3)$ 算 $W_{11}X_{11}+W_{12}X_{12}+W_{13}X_{13}$；$(2,2)$ 算 $W_{21}X_{11}+W_{22}X_{12}$；$(3,1)$ 算 $W_{31}X_{11}$ | —（阵列首次到达对角满载） |
| **$t = 4$** | $X_{32} \to (1,2)$，$X_{23} \to (1,3)$ | 第 1 行算 $Y_{21}$；第 2 行算 $Y_{12}$；第 3 行算 $W_{31}X_{11}+W_{32}X_{12}$ | **$Y_{11}$** 流出 |
| **$t = 5$** | $X_{33} \to (1,3)$（最后一个输入进入） | 第 1 行算 $Y_{31}$；第 2 行算 $Y_{22}$；第 3 行算 $Y_{13}$ | **$Y_{21},\; Y_{12}$** 流出 |
| **$t = 6$** | —（排空阶段 Drain） | 第 2 行算 $Y_{32}$；第 3 行算 $Y_{23}$ | **$Y_{31},\; Y_{22},\; Y_{13}$** 流出 |
| **$t = 7$** | — | 第 3 行 $(3,3)$ 算完 $W_{31}X_{31}+W_{32}X_{32}+W_{33}X_{33}$ | **$Y_{32},\; Y_{23}$** 流出 |
| **$t = 8$** | — | 阵列全部排空 | **$Y_{33}$** 流出（共 $3\times 3 - 1 = \mathbf{8}$ 拍） |

<div class="formula-card">
<div class="box-label">MXU 脉动阵列延迟与流水线利用率定理</div>

对 $N \times N$ 脉动阵列执行一次 $N \times N$ 稠密矩阵乘法，从首个输入进入 $(1,1)$ 到最后一个输出 $Y_{N,N}$ 离开 $(N,N)$，所需精确时钟周期数为：

$$
T_{\text{MXU}}(N) = \mathbf{3N - 1}\text{ cycles}
$$

对于 TPU 的 $256 \times 256$ MXU，单块完整执行延迟为 $3 \times 256 - 1 = \mathbf{767\text{ cycles}}$。

</div>

{% details 展开证明：为什么 $N \times N$ 脉动阵列恰好耗时 $3N - 1$ 周期？以及如何摊薄排空开销？ %}

1. **单块 $N \times N$ 延迟推导**（以 PE $(r, c)$ 坐标 $r, c \in \{1,\dots,N\}$ 计）：
   - **进入偏移（Input Skew + Batch 序列）**：第 $b$ 个样本的第 $c$ 维特征 $X_{b, c}$ 必须在第 $t_{\text{in}}(b, c) = (b - 1) + (c - 1) + 1 = b + c - 1$ 拍进入第 $c$ 列顶部，才能与沿行横向推进的部分和精准相遇。最后一个样本的最后一维 $X_{N, N}$ 在第 $t_{\text{in}}(N, N) = 2N - 1$ 拍进入 $(1, N)$。
   - **纵向传递到最底行（Drain 传播）**：$X_{N, N}$ 从第 1 行向下传递至第 $N$ 行的 PE $(N, N)$ 需要 $N - 1$ 拍；在 $(N, N)$ 完成最后一次乘加后即产生 $Y_{N, N}$。
   - **总周期数**：
     $$T_{\text{total}} = (2N - 1) + (N - 1) + 1 = \mathbf{3N - 1}\text{ cycles}$$
     （注：当第 1 拍计为 $(1,1)$ 首次计算时，$N=3 \Rightarrow 3(3)-1 = 8$ 拍，与上表逐拍推演完全吻合；其中填充前导为 $N$ 拍、流式排空在优化后的 MXU 中随计算完成逐拍写出。）
2. **连续批处理摊薄（Pipeline Amortization）**：
   若权重保持驻留，连续泵入 $B$ 个批次向量（$B \gg N$），最后一个元素 $X_{B, N}$ 离开 $(N, N)$ 的时刻为 $B + 2N - 1$，因此有效 MAC 阵列的稳态利用率为：
   $$\eta(B, N) = \frac{B}{B + 2N - 1}$$
   当 $B = 256, N = 256$ 时，单块不重叠的利用率仅约 $33.4\%$；只有当编译器通过 **双缓冲权重切换** 与 **长序列 / 大批流式泵送** 保持 $B \gg 2N$ 时，MXU 利用率才趋近 $100\%$。

{% enddetails %}

### 2.6 TensorCore 指令流协同

在微架构控制路径上，TensorCore 采用严格的 **标量前端解耦 + 向量锁步后端** 设计：

1. **Core Sequencer（核心定序器）**：执行全部标量指令（循环计数、地址计算、分支控制、同步信号）。
2. **VIF（Vector Instruction FIFO）**：标量指令完成后，将向量指令排入 VIF 队列，实现标量与向量执行的解耦预取。
3. **VPU**：从 VIF 取指并在 128 条 Lane $\times$ 8 条 Sublane 上锁步执行（1,024 站点/周期）。
4. **MXU 与 XLU**：均由 **VPU 寄存器文件（VRF）直接喂数并回收结果**，三者在同一条确定性编译管线上协同运转。

---

## 三、XLA 编译流水线与中间表示（Jaxpr → StableHLO → HLO）

### 3.1 六级编译管线与成本分析实证

一段普通的 Python/JAX 代码要跑满 Ironwood 的 65,536 个 MAC 单元，必须经过 **六级 IR 降级管道**：

$$\text{Python / JAX (Tracing)} \longrightarrow \text{Jaxpr} \longrightarrow \text{StableHLO} \longrightarrow \text{HLO} \longrightarrow \text{Optimized HLO} \longrightarrow \text{LLO (TPU IR)} \longrightarrow \text{512-bit VLIW}$$

讲义以标准缩放点积注意力函数 `attention(mask, q, k, v)`（`mask: pred[1024, 1024]`，`q, k, v: f32[1024, 512]`）为贯通案例，展示了 JAX 内置的全链路 IR 检查与静态成本剖析 API：

```python
# 1. Tracing -> Jaxpr
attn_jaxpr = jax.make_jaxpr(attention)(mask, q, k, v)
print(attn_jaxpr)

# 2. Lowering -> StableHLO
attn_lowered = jax.jit(attention).lower(mask, q, k, v)
print(attn_lowered.as_text())

# 3. Export -> 未优化 HLO
hlo = attn_lowered.compiler_ir('hlo')
print(hlo.as_hlo_text())

# 4. Compile -> 优化后 HLO 与静态成本分析
attn_compiled = attn_lowered.compile()
print(attn_compiled.as_text())
print(attn_compiled.cost_analysis())
```

XLA 编译器返回的 `attn_compiled.cost_analysis()` 原始统计如下（讲义第 47 页）：

| 成本分析字段 | 原始返回值 | 物理与工程含义 |
| :--- | :--- | :--- |
| `flops` | `2,153,773,056.0` | 总浮点运算量 $\approx 2.154\text{ GFLOPs}$ |
| `bytes accessed` | `40,923,200.0` | 总访存字节数 $\approx 40.92\text{ MB}$（含输入 `0{}` 12.58 MB、`1{}` 6.30 MB、`2{}` 2.10 MB、`3{}` 4 KB 与输出 `out{}` 19.94 MB） |
| `transcendentals` | `2,097,152.0` | 超越函数（`exp`）调用次数 $= \mathbf{2 \times 1024^2}$ |
| `optimal_seconds` | `1.110233279177919e-05` | 理论最优执行时间 $\approx \mathbf{11.10\text{ }\mu\text{s}}$ |
| `utilization0{}..3{}` | `10.0, 3.0, 2.0, 1.0` | 各输入张量在计算图中的复用/访问权重 |
| `bytes accessedout{0}` / `out{1}` | `4,096.0` / `4,194,304.0` | 中间辅助向量 `f32[1024]`（4 KB）与 `f32[1024, 1024]` 矩阵（4 MB） |

{% details 展开核验：从 `cost_analysis()` 的两个数字反推出 XLA 启用了重计算！ %}

1. **精确核对 `flops`**：
   - 第一次矩阵乘 $S = Q K^\top$（$[1024, 512] \times [512, 1024]$）：$2 \times 1024 \times 1024 \times 512 = 1{,}073{,}741{,}824$ FLOPs。
   - 第二次矩阵乘 $O = P V$（$[1024, 1024] \times [1024, 512]$）：$2 \times 1024 \times 1024 \times 512 = 1{,}073{,}741{,}824$ FLOPs。
   - 两次 MatMul 合计 $2{,}147{,}483{,}648$ FLOPs，加上掩码选择、求最大值、减法、指数、求和、除法等 $O(1024^2)$ 逐元素运算（约 $6 \times 1024^2 = 6{,}291{,}456$ FLOPs），总计约 $2.1538 \times 10^9$ FLOPs，与 `2,153,773,056.0` 高度吻合。
2. **揭示 `transcendentals = 2,097,152` 的隐藏线索**：
   注意力矩阵 $Q K^\top$ 的尺寸为 $1024 \times 1024 = 1{,}048{,}576$ 个元素。如果 Softmax 只算一次指数函数，`transcendentals` 应当恰好等于 $1{,}048{,}576$。而编译器报告的数值是其 **精确 2 倍**（$2 \times 1{,}048{,}576 = 2{,}097{,}152$）——这正是第四节将详述的 **Rematerialization（重计算）** 的直接铁证：XLA 在 Kernel 2 算了一遍 `exp` 求分母和，随后丢弃 4 MB 中间结果，在 Kernel 3 里又现场重算了第二遍 `exp`！
3. **有效算术强度**：
   $$I_{\text{attn}} = \frac{2.1538 \times 10^9\text{ FLOPs}}{4.0923 \times 10^7\text{ Bytes}} \approx \mathbf{52.6\text{ FLOP/B}}$$
   该数值远低于 Ironwood HBM 拐点（$312.6\text{ FLOP/B}$），但高于 VMEM 拐点（$10\text{–}20\text{ FLOP/B}$）——因此能否将中间张量留在 VMEM 与 VREG 内，直接决定 Attention 是否从 Memory-Bound 跃升为 Compute-Bound。

{% enddetails %}

### 3.2 JAX Tracing、Jaxpr 与原语注册机制

当调用 `jax.jit` 或 `jax.make_jaxpr` 时，JAX 并不执行真实数值计算，而是向 Python 函数传入轻量的 **抽象追踪对象**（Abstract Tracer，仅携带 `shape` 与 `dtype`）：

- **记录计算流**：追踪器拦截所有 JAX 算子，将其按顺序记录为无副作用的函数式中间表示 **Jaxpr**（由 `add_p` 等基础原语组成）。
- **副作用隔离陷阱**：纯 Python 副作用（如 `print()`、`list.append()`、修改全局计数器）仅在 **首次 Tracing 阶段执行一次**，完全不会进入最终编译后的计算图。
- **原语注册机制**：JAX 在 [`jax/_src/lax/lax.py`](https://github.com/jax-ml/jax/blob/main/jax/_src/lax/lax.py) 中为每个基础原语注册两套正交规则：
  1. **变换规则**：定义该原语在 `grad`（JVP / 转置求导）与 `vmap`（批处理维度传播）下的语义；
  2. **StableHLO 降级规则**：定义如何将该原语翻译为硬件无关的 StableHLO 算子。

### 3.3 StableHLO：解决 $N \times M$ 生态适配困境

若让 $N$ 个前端框架（JAX、TensorFlow、PyTorch）分别直接对接 $M$ 种硬件后端（CPU、GPU、TPU），维护成本高达 $O(N \times M)$。**StableHLO** 作为带正式规范与序列化格式的硬件无关中间层，将其彻底解耦为 **$O(N + M)$**：

- **多前端汇聚**：JAX、TensorFlow、PyTorch 统一降级到 StableHLO；
- **多后端复用**：XLA 将 StableHLO 编译到 CPU / GPU / TPU；
- **向后兼容契约**：保证今日导出的 StableHLO 模型在未来版本的编译器上仍能稳定执行。

以下为 `attention(mask, q, k, v)` 降级生成的完整 StableHLO IR（讲义第 52 页）：

```mlir
module @jit_attention attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(
      %arg0: tensor<1024x1024xi1>,   // mask
      %arg1: tensor<1024x512xf32>,   // Q
      %arg2: tensor<1024x512xf32>,   // K
      %arg3: tensor<1024x512xf32>    // V
  ) -> (tensor<1024x512xf32> {jax.result_info = "result"}) {
    // 1. Q @ K^T：在维 1 上收缩
    %0 = stablehlo.dot_general %arg1, %arg2, contracting_dims = [1] x [1],
         precision = [DEFAULT, DEFAULT] : (tensor<1024x512xf32>, tensor<1024x512xf32>) -> tensor<1024x1024xf32>
    // 2. 应用因果/有效掩码：False 位置填充 -1e38
    %cst = stablehlo.constant dense<-9.99999968E+37> : tensor<f32>
    %1 = call @_where(%arg0, %0, %cst) : (tensor<1024x1024xi1>, tensor<1024x1024xf32>, tensor<f32>) -> tensor<1024x1024xf32>
    // 3. 按行求最大值（初始值 0xFF800000 为 IEEE 754 FP32 的 -inf）
    %cst_0 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %2 = stablehlo.reduce(%1 init: %cst_0) applies stablehlo.maximum across dimensions = [1] :
         (tensor<1024x1024xf32>, tensor<f32>) -> tensor<1024xf32>
    // 4. 广播最大值、平移并求指数
    %3 = stablehlo.broadcast_in_dim %2, dims = [0] : (tensor<1024xf32>) -> tensor<1024x1xf32>
    %4 = stablehlo.broadcast_in_dim %3, dims = [0, 1] : (tensor<1024x1xf32>) -> tensor<1024x1024xf32>
    %5 = stablehlo.subtract %1, %4 : tensor<1024x1024xf32>
    %6 = stablehlo.exponential %5 : tensor<1024x1024xf32>
    // 5. 按行求和并归一化
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %7 = stablehlo.reduce(%6 init: %cst_1) applies stablehlo.add across dimensions = [1] :
         (tensor<1024x1024xf32>, tensor<f32>) -> tensor<1024xf32>
    %8 = stablehlo.broadcast_in_dim %7, dims = [0] : (tensor<1024xf32>) -> tensor<1024x1xf32>
    %9 = stablehlo.broadcast_in_dim %8, dims = [0, 1] : (tensor<1024x1xf32>) -> tensor<1024x1024xf32>
    %10 = stablehlo.divide %6, %9 : tensor<1024x1024xf32>
    // 6. P @ V：在 LHS 维 1 与 RHS 维 0 上收缩
    %11 = stablehlo.dot_general %10, %arg3, contracting_dims = [1] x [0],
          precision = [DEFAULT, DEFAULT] : (tensor<1024x1024xf32>, tensor<1024x512xf32>) -> tensor<1024x512xf32>
    return %11 : tensor<1024x512xf32>
  }

  func.func private @_where(%arg0: tensor<1024x1024xi1>, %arg1: tensor<1024x1024xf32>, %arg2: tensor<f32>) -> tensor<1024x1024xf32> {
    %0 = stablehlo.convert %arg2 : tensor<f32>
    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1024x1024xf32>
    %2 = stablehlo.select %arg0, %arg1, %1 : tensor<1024x1024xi1>, tensor<1024x1024xf32>
    return %2 : tensor<1024x1024xf32>
  }
}
```

### 3.4 HLO 计算图、物理布局与 `T(8, 128)` 分块表示

StableHLO 随后转入 XLA 原生输入语言 **HLO（High Level Optimizer）**。HLO 具备四个便于深度编译优化的结构特征：

1. **纯函数式 DAG**：无强制执行顺序、无递归；无数据依赖的节点 $A$ 与 $B$ 可任意重排或并行，仅须早于依赖它们的节点 $C$。
2. **编译期静态形状**：所有张量维度在编译时完全确定，内存分配与生命周期可静态规划为零碎片静态缓冲区。
3. **精简正交指令集**：仅包含逐元素算子（Add/Multiply）、数组算子（Transpose/Dot）与集合通信原语（AllGather/ReduceScatter）。

{% details 展开查看：Attention 未优化初始 HLO 完整代码（讲义第 54 页） %}

```text
HloModule jit_attention, entry_computation_layout={(pred[1024,1024]{1,0},
  f32[1024,512]{1,0}, f32[1024,512]{1,0}, f32[1024,512]{1,0})->f32[1024,512]{1,0}}

_where.1 {
  Arg_0.1 = pred[1024,1024]{1,0} parameter(0)
  Arg_1.1 = f32[1024,1024]{1,0} parameter(1)
  Arg_2.1 = f32[] parameter(2)
  broadcast_in_dim.1 = f32[1024,1024]{1,0} broadcast(Arg_2.1), dimensions={}
  ROOT select_n.1 = f32[1024,1024]{1,0} select(Arg_0.1, Arg_1.1, broadcast_in_dim.1)
}

region_0.2 {
  reduce_max.3 = f32[] parameter(0)
  reduce_max.4 = f32[] parameter(1)
  ROOT reduce_max.5 = f32[] maximum(reduce_max.3, reduce_max.4)
}

region_1.3 {
  reduce_sum.3 = f32[] parameter(0)
  reduce_sum.4 = f32[] parameter(1)
  ROOT reduce_sum.5 = f32[] add(reduce_sum.3, reduce_sum.4)
}

ENTRY main.4 {
  mask.1 = pred[1024,1024]{1,0} parameter(0)
  q.1 = f32[1024,512]{1,0} parameter(1)
  k.1 = f32[1024,512]{1,0} parameter(2)
  dot_general.2 = f32[1024,1024]{1,0} dot(q.1, k.1), lhs_contracting_dims={1}, rhs_contracting_dims={1}
  constant.5 = f32[] constant(-1e+38)
  jit__where_.1 = f32[1024,1024]{1,0} call(mask.1, dot_general.2, constant.5), to_apply=_where.1
  constant.4 = f32[] constant(-inf)
  reduce_max.7 = f32[1024]{0} reduce(jit__where_.1, constant.4), dimensions={1}, to_apply=region_0.2
  broadcast_in_dim.4 = f32[1024,1]{1,0} reshape(reduce_max.7)
  sub.4 = f32[1024,1]{1,0} broadcast(broadcast_in_dim.4), dimensions={0,1}
  sub.5 = f32[1024]{0} reshape(sub.4)
  sub.6 = f32[1024,1024]{1,0} broadcast(sub.5), dimensions={0}
  sub.7 = f32[1024,1024]{1,0} subtract(jit__where_.1, sub.6)
  exp.1 = f32[1024,1024]{1,0} exponential(sub.7)
  constant.3 = f32[] constant(0)
  reduce_sum.7 = f32[1024]{0} reduce(exp.1, constant.3), dimensions={1}, to_apply=region_1.3
  broadcast_in_dim.5 = f32[1024,1]{1,0} reshape(reduce_sum.7)
  div.4 = f32[1024,1]{1,0} broadcast(broadcast_in_dim.5), dimensions={0,1}
  div.5 = f32[1024]{0} reshape(div.4)
  div.6 = f32[1024,1024]{1,0} broadcast(div.5), dimensions={0}
  div.7 = f32[1024,1024]{1,0} divide(exp.1, div.6)
  v.1 = f32[1024,512]{1,0} parameter(3)
  ROOT dot_general.3 = f32[1024,512]{1,0} dot(div.7, v.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
```

注意初始 HLO 中存在明显的冗余结构，例如 `reduce_max.7` 先 `reshape -> broadcast -> reshape -> broadcast` 才得到 `sub.6`，且全部张量默认停留在逻辑行主序 `{1,0}` 而未针对 TPU 寄存器网格分块。

{% enddetails %}

阅读 XLA HLO 必须掌握其 **物理布局与分块语法**，例如 `f32[1024,64]{1,0:T(128,8)}`：

| 语法片段 | 含义解析 |
| :--- | :--- |
| `f32` | 元素数据类型（32-bit float；`pred` 表示布尔掩码） |
| `[1024,64]` | 逻辑张量形状（第 0 维长度 1024，第 1 维长度 64） |
| `{1,0}` | **物理存储维序（Minor-to-Major）**：排在最前面的维度在内存中变化最快。<br>`{1,0}` 表示第 1 维（列）连续 $\to$ **行主序（Row-Major）**；`{0,1}` 表示第 0 维（行）连续 $\to$ **列主序（Column-Major）** |
| `:T(128,8)` / `:T(8,128)` | **硬件分块（Tiling）**：将大张量切分为匹配 TPU VREG（8 sublanes $\times$ 128 lanes）的连续小块；物理内存先遍历块网格，再在每个块内按行/列连续排布元素 |
| `S(1)` | 物理内存空间编号（`S(0)` = HBM，`S(1)` = VMEM，`S(2)` = 同步信号令牌） |

{% details 展开演示：`f32[3,5]{1,0:T(2,2)}` 在物理内存中的精确线性排布（讲义第 55 页） %}

给定 3 行 5 列的逻辑矩阵 $A_{r,c}$（$r \in \{0,1,2\},\; c \in \{0,1,2,3,4\}$），采用行主序 `{1,0}` 与 $2 \times 2$ 分块 `T(2,2)`：

1. **边缘补齐（Padding）**：行数 $3 \to \lceil 3/2 \rceil \times 2 = 4$，列数 $5 \to \lceil 5/2 \rceil \times 2 = 6$，共划分成 $2 \times 3 = 6$ 个 $2 \times 2$ 块（记填充空位为 `×`）：
   - 块 `(0,0)`：`[A00, A01; A10, A11]`
   - 块 `(0,1)`：`[A02, A03; A12, A13]`
   - 块 `(0,2)`：`[A04, ×  ; A14, ×  ]`
   - 块 `(1,0)`：`[A20, A21; ×  , ×  ]`
   - 块 `(1,1)`：`[A22, A23; ×  , ×  ]`
   - 块 `(1,2)`：`[A24, ×  ; ×  , ×  ]`
2. **物理线性地址序列**（先按行主序遍历 6 个块，每块内部再按行主序遍历 4 个元素）：
   $$\underbrace{A_{00}, A_{01}, A_{10}, A_{11}}_{\text{Tile }(0,0)},\; \underbrace{A_{02}, A_{03}, A_{12}, A_{13}}_{\text{Tile }(0,1)},\; \underbrace{A_{04}, \times, A_{14}, \times}_{\text{Tile }(0,2)},\; \underbrace{A_{20}, A_{21}, \times, \times}_{\text{Tile }(1,0)},\; \underbrace{A_{22}, A_{23}, \times, \times}_{\text{Tile }(1,1)},\; \underbrace{A_{24}, \times, \times, \times}_{\text{Tile }(1,2)}$$

这解释了为何 TPU 上张量维度若不是 8 或 128 的倍数会产生 **Padding 内存与算力浪费**——分块对齐直接决定 VREG 有效利用率。

{% enddetails %}

### 3.5 XLA 前端七大优化 Pass 与后端代码生成

XLA 编译器采用清晰的 **前后端分离架构**：

- **前端（HLO Transformer）**：在 HLO 图上依次运行一系列模块化 Pass（大量设备无关 Pass 跨 CPU/GPU/TPU 共享，辅以设备专用 Pass），输出优化后的 HLO 图。
- **后端（Machine Code Generator）**：不再修改图拓扑，而是通过目标芯片专属的 **Emitters** 将最终 HLO 直接翻译为目标机器指令（如 TPU LLO/VLIW 或 GPU PTX），并做 SSA 级细粒度调优。

前端核心的 **七类 HLO 优化 Pass** 按流水顺序协同发力：

| 阶段 | 优化 Pass | 核心作用 |
| :--- | :--- | :--- |
| 1 | **逻辑与代数化简**（Logic & Math） | 常量除以 $c$ 改写为乘以 $1/c$、常量折叠、死代码消除、合并冗余 `reshape/broadcast` |
| 2 | **结构精简**（Structural Refinement） | **Reshape Mover** 将布局/变形算子推向计算图边缘，让核心数学算子紧密相邻以具备融合条件 |
| 3 | **布局与分块**（Layout & Tiling） | 确定最优物理维序（`{1,0}` vs `{0,1}`），按 `T(8, 128)` 切块匹配 VREG 几何 |
| 4 | **核函数融合**（Kernel Fusion） | 将相邻算子（如 `vadd`/`vmul`/`exp`/`reduce`）合并为单个融合核，压低 VMEM/HBM 往返 |
| 5 | **缓冲与拷贝插入**（Buffer & Copy Insertion） | 静态分配内存缓冲区并插入显式拷贝指令处理存储层迁移或布局翻转 |
| 6 | **调度与延迟隐藏**（Scheduling & Latency Hiding） | 重排计算与异步通信/DMA 指令，最大化软硬件重叠 |
| 7 | **内存空间分配**（Memory Space Assignment） | 确定每个张量最终驻留在 `S(0)` HBM、`S(1)` VMEM 还是 CMEM |

---

## 四、Attention 端到端 XLA 优化剖析：布局对齐、三核融合、重计算与异步 DMA

将上述七类 Pass 施加到 Attention HLO 上，XLA 完成了一系列极具硬件洞察力的变换。

### 4.1 精简 Softmax 数据通路与物理布局对齐

首先，Logic & Math 与 Structural Refinement 将原本的 8 步数据通路（`dot` → `select` → `reduce_max` → `subtract` → `exp` → `reduce_sum` → `divide` → `dot`）中的冗余 reshape 全部折叠：

```text
/* 1. 冗余 reshape 被折叠为直接 1D -> 2D 广播 */
%sub.6        = f32[1024,1024] broadcast(%reduce_max.7), dimensions={0}
%sub.7        = f32[1024,1024] subtract(%logits, %sub.6)
/* 2. 核心数学算子紧密相邻，构成可融合 VPU 链 */
%exp.1        = f32[1024,1024] exponential(%sub.7)
%reduce_sum.7 = f32[1024]      reduce(%exp.1, %c0), dimensions={1}, to_apply=%add_region
%div.6        = f32[1024,1024] broadcast(%reduce_sum.7), dimensions={0}
%div.7        = f32[1024,1024] divide(%exp.1, %div.6)
```

随后，**布局与分块 Pass** 做出了一项极其关键的硬件决策——**在中间阶段主动切换至列主序 `{0,1:T(8,128)}`**（讲义第 59–60 页）：

1. **MXU 流出方向决定 Logits 布局**：输入 `%q.1` 与 `%k.1` 为行主序 `{1,0:T(8,128)}`，经过 MXU 收缩（HLO 中以广义卷积 `convolution` 表示）后，结果自然以 **列主序 `{0,1:T(8,128)}`** 纵向流出 MAC 阵列。
2. **掩码对齐拷贝**：输入的布尔掩码 `%mask.1` 默认为行主序 `{1,0:T(8,128)}`；XLA 插入一次显式 `%copy = pred[1024,1024]{0,1:T(8,128)} copy(%mask.1)` 将其翻转为列主序 `{0,1}`，使 `select(%copy, %convolution, %constant.5)` 的索引在 1,024 个 VPU ALU 上严格对齐，零步幅（zero striding）开销。
3. **Softmax 全链保持 `{0,1}`**：`reduce_max`、`broadcast`、`subtract`、`exponential`、`divide` 全程在 VREG 中以 `{0,1:T(8,128)}` 顺序横扫，达到峰值硬件带宽。
4. **末端投影自然恢复行主序**：最终加权求和 `ROOT %convolution.1 = f32[1024,512]{1,0:T(8,128)} convolution(%div.7, %v.1), dim_labels=bf_io->bf` 将列主序 `{0,1}` 的 Softmax 概率矩阵作为 LHS、行主序 `{1,0}` 的 `%v.1` 作为 RHS 送入 MXU，输出自然以行主序 `{1,0:T(8,128)}` 排出，完美衔接下游层。

### 4.2 三大融合核函数与“幽灵矩阵”重计算

XLA 最终将整个 Attention 压缩为 **3 个高度融合的核函数**，彻底消除了庞大中间张量的无效内存往返：

| 融合核名称与类型 | 融合算子链 | 主输入与输出 | 关键硬件收益 |
| :--- | :--- | :--- | :--- |
| **Kernel 1：Logit & Max Fusion**<br>`%fusion.5` (`kind=kOutput`, `%fused_computation.7`) | `convolution(Q, K)` $\to$ `select(Mask)` $\to$ `reduce_max` | **入**：`Q (1024×512)`, `K (1024×512)`, `Mask (1024×1024)`<br>**出**：双输出 Tuple：`Max Logits (1024)` + `Masked Logits (1024×1024)` | MXU 边吐出原始 logits，VPU 边做掩码并实时扫描行最大值，**不把未掩码 logits 写回 VMEM** |
| **Kernel 2：Softmax Denominator**<br>`%fusion.2` (`kind=kLoop`, `%fused_computation.3`) | `subtract(Max)` $\to$ `exp` $\to$ `reduce_sum` | **入**：`Masked Logits (1024×1024)`, `Max Logits (1024)`<br>**出**：`Sum of Exponentials (1024)` | $1024\times 1024$ 指数矩阵作为 **“幽灵矩阵”** 仅活在 VREG 内，累加后即丢弃，**省去 4 MB 写回** |
| **Kernel 3：Attention Output Fusion**<br>`ROOT %fusion` (`kind=kOutput`, `%fused_computation`) | 重算 `subtract` $\to$ `exp` $\to$ `divide(Sum)` $\to$ `convolution(P, V)` | **入**：`V (1024×512)`, `Masked Logits (1024×1024)`, `Max (1024)`, `Sum (1024)`<br>**出**：`Context Vector (1024×512)` | VPU 现场重算 Softmax 概率并逐块直喂 MXU 乘以 `V`，**Softmax 概率矩阵从未落盘到任何内存**，输出恢复 `{1,0}` 行主序 |

对应的优化后 HLO 融合骨架如下（讲义第 44–45、61–63 页）：

```text
// Kernel 1: 双输出融合（Max 向量 + 已掩码列主序 Logits）
%fusion.5 = (f32[1024]{0:T(1024)S(1)}, f32[1024,1024]{0,1:T(8,128)S(1)})
    fusion(pred[1024,1024]{0,1:T(8,128)(4,1)S(1)} %copy,
           f32[1024,512]{1,0:T(8,128)S(1)} %copy-done,
           f32[1024,512]{1,0:T(8,128)} %k.1),
    kind=kOutput, calls=%fused_computation.7

%get-tuple-element   = f32[1024]{0:T(1024)S(1)}           get-tuple-element(%fusion.5), index=0 // Max
%get-tuple-element.1 = f32[1024,1024]{0,1:T(8,128)S(1)}   get-tuple-element(%fusion.5), index=1 // Masked Logits

// Kernel 2: 仅输出 1D Sum 向量，丢弃 4MB 指数矩阵
%fusion.2 = f32[1024]{0:T(1024)S(1)}
    fusion(%get-tuple-element.1, %get-tuple-element),
    kind=kLoop, calls=%fused_computation.3

// Kernel 3: 现场重算 exp(x - max) / sum 并与 V 相乘
ROOT %fusion = f32[1024,512]{1,0:T(8,128)}
    fusion(%copy-done.1, %get-tuple-element.1, %fusion.2, %get-tuple-element),
    kind=kOutput, calls=%fused_computation
```

<div class="formula-card">
<div class="box-label">重计算（Rematerialization）的定量带宽账：Math is cheap; bandwidth is expensive</div>

若在 Kernel 2 结束后保存 $1024 \times 1024$ 的 FP32 指数矩阵供 Kernel 3 读取，产生的额外内存往返流量为：

$$
\text{Traffic}_{\text{save+load}} = \underbrace{1024 \times 1024 \times 4\text{ B}}_{\text{Kernel 2 写回 } 4\text{ MiB}} + \underbrace{1024 \times 1024 \times 4\text{ B}}_{\text{Kernel 3 读入 } 4\text{ MiB}} = \mathbf{8\text{ MiB}}
$$

相比之下，在 VPU 寄存器内就地重算一遍 $e^{x - \max}$ 的时钟周期代价远低于搬运 8 MiB 数据的带宽税。这与 GPU 端 FlashAttention 用重计算换 HBM IO 的第一性原理一脉相承（详见 [Lecture 19](../lec19-flashattention/)），但在这里是由 **XLA 编译器自动完成** 的。

</div>

### 4.3 显式内存分层 `S(n)` 与 `copy-start / copy-done` 异步预取

最终 HLO 通过 `S(n)` 显式标注物理存储层级，并用非阻塞 DMA 协议把权重/数据搬运彻底藏在计算后面（讲义第 66–67 页）：

- **`S(0)`（HBM）**：片外高带宽显存（原始输入权重如 `%v.1` 位于此处，默认省略 `S(0)`）。
- **`S(1)`（VMEM）**：紧邻 ALU 的片上超高速暂存器。
- **`S(2)`（Sync Token）**：专用硬件信号量寄存器（`u32[]{:S(2)}`），用于指示 DMA 何时搬运完毕。

```text
// 1. 非阻塞预取：立刻启动 DMA，将 V 从 S(0) HBM 搬向 S(1) VMEM，返回 S(2) 同步令牌
%copy-start.1 = (f32[1024,512]{1,0:T(8,128)S(1)},
                 f32[1024,512]{1,0:T(8,128)},
                 u32[]{:S(2)}) copy-start(%v.1)

// 2. 计算与搬运完全重叠：DMA 搬运 V 的同时，VPU 全速执行 Kernel 2（Softmax 分母求和）
%fusion.2 = f32[1024]{0:T(1024)S(1)}
    fusion(%get-tuple-element.1, %get-tuple-element),
    kind=kLoop, calls=%fused_computation.3

// 3. 轻量同步栅栏：等待 S(2) 信号量，确保 V 在 S(1) VMEM 就绪
%copy-done.1 = f32[1024,512]{1,0:T(8,128)S(1)} copy-done(%copy-start.1)

// 4. 直接消费片上 S(1) 中的 V，执行 Kernel 3
ROOT %fusion = f32[1024,512]{1,0:T(8,128)}
    fusion(%copy-done.1, %get-tuple-element.1, %fusion.2, %get-tuple-element),
    kind=kOutput, calls=%fused_computation
```

---

## 五、LLO 降级、512-bit VLIW 指令束与软件流水线

### 5.1 静态编译器调度哲学与 512-bit VLIW 槽位解剖

通过 HLO 优化后，XLA 的 TPU 后端将每个融合核降级为硬件专属的 **LLO（Low Level Operators）**，并最终打包为 **512-bit VLIW（Very Long Instruction Word）指令束** 下发给 TensorCore。

与 CPU/GPU 依赖昂贵的硬件乱序调度器或大规模 Warp 切换不同，TPU 将调度复杂度 **全部前移到 XLA 编译器**：由于所有硬件部件的延迟都是确定且已知的，XLA 在编译期把多条互不依赖的访存、标量、向量与矩阵指令塞进同一个 512-bit 指令束，每周期锁步发射以打满全部功能单元。

| VLIW 槽位类别 | 槽位配置 | 硬件职责与并行目标 |
| :--- | :--- | :--- |
| **逻辑与控制** | Scalar & Predicate 槽位 | 分支跳转、地址递增、`WAIT` 同步保护，消除数据冒险 |
| **向量算术** | **4 个 Vector ALU 槽位** | 驱动 VPU 128-way SIMD 执行逐元素浮点运算 |
| **矩阵乘法** | **Matrix Push / Pop 槽位** | 将数据“推入”MXU 脉动阵列，或将累加结果从 MRF“弹出”回 VREG |
| **内存流水线** | **3 个访存槽位**（**2 Vector Loads + 1 Vector Store**） | 典型束中重叠 2–3 条访存与 1 次矩阵收缩，保证加载永不阻塞计算 |
| **直接数据** | **6 个 Immediate 槽位** | 直接提供常量与内存偏移地址，省去额外字面量加载周期 |

### 5.2 Kernel 1 微观 LLO 拆解：双 MXU 切块、打包、流式累加与 VPU 归约

将 Kernel 1（`Q[1024, 512] × K^T[512, 1024] -> Logits[1024, 1024]` + Mask + Row Max）映射到物理 **$256 \times 256$ 脉动阵列**，XLA 执行四步精密的微架构编排（讲义第 74–79 页）：

1. **逻辑分块与双 MXU 分工**：
   - 将 $1024 \times 1024$ 输出划分为 **$4 \times 4$ 网格**，每块尺寸 $256 \times 256$。
   - **MXU0** 负责上半部分 512 行（$2 \times 4$ 块），**MXU1** 负责下半部分 512 行（$2 \times 4$ 块）。
   - 收缩维 $K = 512$ 超过单 MXU 高度 256，因此每个物理输出块需要 **两趟顺序累加**（Pass 1 索引 `0–255`，Pass 2 索引 `256–511`）。

2. **填充驻留权重 $K$（`[256, 256]` 块）**：
   - 一个 `[256, 256]` 块由 $32\text{ 纵向} \times 2\text{ 横向} = \mathbf{64}$ 个 `8x128` 块组成。
   - 先用 `vpack.c.bf16` 将 VMEM 读出的两个 FP32 寄存器降精度打包进一个 4 KiB VREG（密度翻倍），再配合硬件转置 `vmatpush1.bf16.xpose.msra.mxu0` 推入 MXU0，同时在同一 VLIW 束中重叠下一块 `vld` 加载：

```asm
0x15 : {
  %v1579_v4  = vpack.c.bf16 %v34239_v2, %v34235_v1      ;; // f32 -> bf16 打包，每 32-bit 槽装 2 个元素
  %v11218_v3 = vpack.c.bf16 %v34240_v3, %v34236_v12     ;; // 并行打包下一个 tile
}
0x17 : {
  %2091      = vmatprep.subr.bf16.mxu0 %v1579_v4        ;; // 配置 MXU0 [0-255] sublane 指针
  %v34243_v8 = vld [vmem:[%s57053_s1 + $0x10]]          ;; // 重叠：从 VMEM 预取下一块 Q-tile
}
0x18 : {
  %2093       = vmatpush1.bf16.xpose.msra.mxu0 %v1577_v9 ;; // 带硬件转置推入 MXU0 驻留区
  %v34247_v14 = vld [vmem:[%s57053_s1 + $0x18]]          ;; // 重叠：保持 VPU 加载管线满载
}
```

3. **流式泵入 $Q$ 与双趟 MRF 累加（$K = 512$）**：
   - **Pass 1（`0–255`）**：第一块 $K$ 驻留，第一块 $Q$ 以每周期一个 `8x128` tile 的速率泵过阵列，生成初始 FP32 部分和存于 **MRF（Matrix Result Folder）**。
   - **Pass 2（`256–511`）**：载入第二块 $K$，泵入对应 $Q$ 块并附加 **`.mubr` 修饰符**，将第二趟乘加直接累加到 MRF 已有 FP32 结果上。

   单块 $256 \times 256$ 输出（含 $K$ 维微块流转）的核心 LLO 指令计数如下（讲义第 78 页）：

   | LLO 指令 | 执行动作与数据流 | 单 $256\times 256$ 块执行次数 |
   | :--- | :--- | :--- |
   | `vmatpush` | 从 VMEM 加载 `Y[8, 128]` 块至 GSF/GMR（须在 `vmatmul` 启动前完成） | **64**（$32 \times 2$） |
   | `vmatmul` | 横向推入 `X[8, 128]` 驱动 MAC 阵列，沿 256 宽 $N$ 维广播并累加 `8×256` 输出条带 | **128** |
   | `vpopmrf` | 从 MRF 弹出最终累加的 `Z[8, 128]` 结果块，并立即以 `vadd.f32` 写入 VMEM | **128** |

4. **VPU 就地后处理（掩码 + 行最大值）**：
   结果刚从 MRF 弹出，VPU 在同一批指令束内紧接完成四步操作：
   - `vpop.f32.mrb`：从 MXU 结果文件夹取出 FP32 logit 块；
   - `vsel %vm, %v, -1e+38`：依据预加载向量掩码 `%vm` 将无效位置置为 $-10^{38}$；
   - `vmax.f32`：更新当前行的运行最大值；
   - `vrot.slane`：跨 8 个 Sublane 旋转归约，得到精确的行最大值。

### 5.3 Softmax 换底变换与 6 级 VLIW 软件流水线

TPU 硬件单元原生针对 **以 2 为底的指数指令 `vpow2.f32`** 做了极速电路优化。因此，XLA 将 Softmax 所需的自然指数 $e^{x}$ 改写为换底等价形式（讲义第 80 页）：

<div class="formula-card">
<div class="box-label">TPU 硬件原生 Softmax 换底公式</div>

$$
e^{x - m} = \left(2^{\log_2 e}\right)^{x - m} = 2^{(x - m)\,\log_2 e}, \qquad \log_2 e = \frac{1}{\ln 2} \approx \mathbf{1.442695}
$$

整个指数计算拆解为三步流水：① 平移 $x = \text{logit} - m$；② 缩放 $y = 1.442695 \cdot x$；③ 原生硬件指数 $2^y$（`vpow2.f32`）。

</div>

观察讲义第 81 页截取的 5 个连续 VLIW 周期（`0x11`–`0x15`）真实指令流：

```asm
0x11 : { %v16570_v34 = vpop.eup %16569 ;;
         %v15538_v51 = vld [vmem:[%s24331_s0 + $0x3c0] sm:$0xff] ;;
         %16589      = vpow2.f32 %v161_v43 ;;
         %v191_v53   = vmul.f32 1.442695, %v187_v44 ;;
         %v217_v54   = vsub.f32 %v15537_v46, %v18657_v2 }

0x12 : { %v16572_v36 = vpop.eup %16571 ;;
         %v15539_v56 = vld [vmem:[%s24331_s0 + $0x400] sm:$0xff] ;;
         %16591      = vpow2.f32 %v176_v48 ;;
         %v206_v58   = vmul.f32 1.442695, %v202_v49 ;;
         %v232_v59   = vsub.f32 %v15538_v51, %v18657_v2 }

0x13 : { %v16574_v39 = vpop.eup %16573 ;;
         %v31_v40    = vadd.f32 %v16572_v36, %v16570_v34 ;;
         %v15540_v61 = vld [vmem:[%s24331_s0 + $0x440] sm:$0xff] ;;
         %16593      = vpow2.f32 %v191_v53 ;;
         %v221_v63   = vmul.f32 1.442695, %v217_v54 ;;
         %v247_v0    = vsub.f32 %v15539_v56, %v18657_v2 }

0x14 : { %v16576_v42 = vpop.eup %16575 ;;
         %v15541_v3  = vld [vmem:[%s24331_s0 + $0x480] sm:$0xff] ;;
         %16595      = vpow2.f32 %v206_v58 ;;
         %v236_v5    = vmul.f32 1.442695, %v232_v59 ;;
         %v262_v6    = vsub.f32 %v15540_v61, %v18657_v2 }

0x15 : { %v46_v45    = vadd.f32 %v16574_v39, %v31_v40 ;;
         %v16578_v47 = vpop.eup %16577 ;;
         %v15542_v8  = vld [vmem:[%s24331_s0 + $0x4c0] sm:$0xff] ;;
         %16597      = vpow2.f32 %v221_v63 ;;
         %v251_v10   = vmul.f32 1.442695, %v247_v0 ;;
         %v277_v11   = vsub.f32 %v15541_v3, %v18657_v2 }
```

追踪寄存器依赖链（例如 `%v15538_v51` 在 `0x11` 由 `vld` 载入 $\to$ `0x12` 喂给 `vsub` 生成 `%v232_v59` $\to$ `0x14` 喂给 `vmul` 生成 `%v236_v5`），可以清晰看到 **单周期 `0x13` 同时在为 6 个不同数据块推进 6 个不同的 Softmax 流水阶段**：

| 指令束 `0x13` 中的并发操作 | 所属流水阶段 | 正在处理的数据块（Tile 相对编号） |
| :--- | :--- | :--- |
| `vld [vmem:[...+0x440]]` $\to$ `%v15540_v61` | Stage 1：VMEM 加载 | Tile $k + 3$ |
| `vsub.f32 %v15539_v56, %v18657_v2` $\to$ `%v247_v0` | Stage 2：减去行最大值 | Tile $k + 2$ |
| `vmul.f32 1.442695, %v217_v54` $\to$ `%v221_v63` | Stage 3：乘以 $\log_2 e$ | Tile $k + 1$ |
| `vpow2.f32 %v191_v53` $\to$ `%16593` | Stage 4：硬件以 2 为底求指数 | Tile $k$ |
| `vpop.eup %16573` $\to$ `%v16574_v39` | Stage 5：从扩展单元弹出指数结果 | Tile $k - 1$ |
| `vadd.f32 %v16572_v36, %v16570_v34` $\to$ `%v31_v40` | Stage 6：累加至 Softmax 分母和 | Tile $k - 2$ |

这就是 **软件流水线（Software Pipelining）** 的终极形态：每个时钟周期都能产出一个完整 tile 的处理吞吐，隐藏了 `vld`、ALU 与 `vpow2` 的多周期流水延迟。

### 5.4 Pacchetto：基于 Perfetto 的 LLO 可视化分析工具

面对成百上千条 VLIW 指令束，人工排查瓶颈极其困难。Google 提供的 **Pacchetto** 工具将 XLA 生成的 TPU LLO 指令束渲染为 **Perfetto** 交互时间轴，用于：

- 直观追踪数据在 HBM、VMEM 与计算核之间的流动；
- 量化分析 TensorCore 内部 **MXU**、**VPU ALU** 与 **XLU** 的逐周期利用率；
- 定位 **VRF 寄存器压力**（Register Pressure，64 个 VREG 是否发生溢出回写 VMEM）与流水气泡，是调优 FlashAttention / Splash Attention 等底层算子的核心利器。

---

## 六、分布式并行范式：GSPMD 自动分片 vs `shard_map` 显式 SPMD

当计算走出单芯片，扩展到 2D/3D Torus ICI 互联的多芯片集群时，JAX 提供从 **全自动编译器分片** 到 **全手动通信编排** 的两层抽象（参考 [JAX Scaling Book: Sharding](https://jax-ml.github.io/scaling-book/sharding/) 与 [`shard_map` 官方文档](https://docs.jax.dev/en/latest/notebooks/shard_map.html)）。

### 6.1 Mesh 拓扑、全局/局部形状与简写符号

设物理芯片排列为 $2 \times 2$ 网格（命名轴 `X` 大小 2、`Y` 大小 2），张量 $A$ 的全局形状为 $[I, J]$：

- **分片映射**：指定 `PartitionSpec('X', 'Y')` 时，每颗设备仅存储局部切片 $[I // 2,\; J // 2]$，单卡显存占用与局部计算延迟同步缩减为原来的 $1/4$。
- **简写记法（Abridged Notation）**：记作 $A[I_X,\; J_Y,\; K]$，表示维度 $I$ 沿轴 `X` 切分、维度 $J$ 沿轴 `Y` 切分、无下标维度 $K$ 在全网格复制（对应 `PartitionSpec('X', 'Y', None)`）。

<div class="interactive-widget" data-widget="llmsys-zero-mem"></div>

<div class="intuition-box">
<div class="box-label">动手观察：从纯复制 <code>(8, 1)</code> 到跨设备分片的显存边界</div>

在上方模拟器中，将参数量 $\Phi$ 调至 `7B`、`N_d = 8`：对比 `Stage 0`（纯复制，等同于前文 `Mesh (8, 1)`，单卡静态显存高达 **112 GB**，直接撑爆 80 GB 显存）与 `Stage 1 / 2 / 3`（将优化器状态、梯度、参数逐步沿网格分片，单卡降至 **14 GB**）。在 TPU 集群上，XLA 借助 GSPMD 可将 FSDP（类似 ZeRO-3）与张量并行统一到同一套 `Mesh + PartitionSpec` 声明下，而无需两套割裂框架。详见 [Lecture 12](../lec12-data-parallel/)、[Lecture 13](../lec13-model-parallel/) 与 [Lecture 15](../lec15-zero/)。

</div>

### 6.2 自动并行 GSPMD (`jax.jit`) vs 显式并行 `shard_map`

| 对比维度 | 自动并行：GSPMD (`jax.jit`) | 显式并行：`shard_map` |
| :--- | :--- | :--- |
| **编程视角** | **全局视角**：用户像写单卡代码一样对全局张量编写数学公式 | **分片局部视角**：用户直接编写每颗设备在局部切片上执行的逻辑 |
| **用户只需声明什么** | 仅需标注输入与输出的 `NamedSharding` / `PartitionSpec` | 除 `Mesh` 与 `in_specs`/`out_specs` 外，还需手写集合通信原语 |
| **通信插入方式** | XLA GSPMD 编译器自动切分整张计算图并推导注入 All-Reduce / All-Gather / Reduce-Scatter | 用户显式调用 `jax.lax.psum`、`jax.lax.all_gather`、`jax.lax.psum_scatter` 等 |
| **适用场景** | 绝大多数标准模型训练/推理，快速切换并行拓扑（如 `(8,1)` $\to$ `(4,2)`） | 需要精确控制通信–计算重叠、环形注意力、自定义集合流水线的高级内核 |

### 6.3 经典对照案例：行分片矩阵乘法（`LHS @ RHS`）

考虑讲义第 90–91 页的分布式矩阵乘法：`LHS` 形状 `(8192, 8192)`、`RHS` 形状 `(8192, 1024)`，输出 `out` 形状 `(8192, 1024)`。设网格轴 `'i'` 包含 $P$ 颗设备（图中示例 $P=2$），**三者均采用行分片 `P('i', None)`**：

- 每颗设备持有的局部左矩阵 `lhs_block`：形状 $(8192/P,\; 8192)$；
- 每颗设备持有的局部右矩阵 `rhs_block`：形状 $(8192/P,\; 1024)$；
- 目标局部输出 `out_block`：形状 $(8192/P,\; 1024)$。

**为什么必须在 `RHS` 上执行 All-Gather？**
局部矩阵乘需要用 `lhs_block` 的全部 $8192$ 列去点积 `RHS` 的全部 $8192$ 行，但 `RHS` 恰好沿收缩维度（第 0 维 `8192`）被切分在了 $P$ 颗设备上！因此，在本地乘法开始前，每颗设备必须通过 `all_gather` 沿轴 `'i'` 收集拼装出完整的 `full_rhs (8192, 1024)`，随后独立完成 `lhs_block @ full_rhs` 得到精确按 `P('i', None)` 分片的输出。

```python
from functools import partial
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding
from jax.experimental.shard_map import shard_map

# 写法 A：GSPMD 自动并行（XLA 依据输入/输出分片自动注入 RHS 的 All-Gather）
@partial(jax.jit, out_shardings=NamedSharding(mesh, P('i', None)))
def matmul_gspmd(lhs, rhs):
    return lhs @ rhs

# 写法 B：shard_map 显式控制（手动对局部 rhs_block 执行 all_gather）
@partial(
    shard_map,
    mesh=mesh,
    in_specs=(P('i', None), P('i', None)),
    out_specs=P('i', None),
)
def matmul_shard_map(lhs_block, rhs_block):
    # 沿 'i' 轴拼接全部设备上的 rhs_block -> 还原完整 (8192, 1024)
    full_rhs = jax.lax.all_gather(rhs_block, axis_name='i', tiled=True)
    return lhs_block @ full_rhs
```

{% details 展开推导：该矩阵乘法的单设备通信量与计算–通信比 %}

设数据类型为 FP32（4 Bytes/元素），设备数为 $P$，矩阵维度 $M = 8192, K = 8192, N = 1024$：

1. **单设备 All-Gather 接收数据量**（在环面 Ring All-Gather 下，每个设备发送/接收其余 $P-1$ 份切片）：
   $$V_{\text{comm}} = \frac{P - 1}{P} \cdot K \cdot N \cdot 4\text{ B} = \frac{P - 1}{P} \times 8192 \times 1024 \times 4\text{ B} = \frac{P - 1}{P} \times \mathbf{32\text{ MiB}}$$
   当 $P = 2$ 时，每卡通过 ICI 传输 $16\text{ MiB}$；以 Ironwood 单芯片 $1{,}200\text{ GB/s}$ 双向 ICI 估算，单向传输仅耗时约 $\sim 27\text{ }\mu\text{s}$。
2. **单设备本地浮点计算量**：
   $$F_{\text{local}} = 2 \cdot \frac{M}{P} \cdot K \cdot N = \frac{2 \times 8192 \times 8192 \times 1024}{P} = \frac{137.44\text{ GFLOPs}}{P}$$
3. **关键设计推论**：若改将 `RHS` 按 **列切分** `P(None, 'i')` 且 `LHS` 按 **列切分** `P(None, 'i')`（即 Megatron 行并行布局），则会产生局部部分和并触发 `Reduce-Scatter` 或 `All-Reduce`；当 $N \ll M$ 时，选择通信较小矩阵（本例中 `RHS` 仅 32 MiB，而 `LHS` 高达 256 MiB！）是降低跨卡通信时间的核心准则。

{% enddetails %}

---

## 七、动手实验指南与工程自检

### 7.1 讲义 5 项课后实战任务清单

原讲义第 92 页设计了 5 个递进式实践任务，直接对应本讲全部核心环节：

| 序号 | 实验名称 | 核心操作与观察要点 |
| :--- | :--- | :--- |
| **1** | **GPT 张量并行扩展** | 将 GPT-2 网格从 `(8, 1)` 切换为 `(4, 2)`，打印各层参数的 `sharding` 与局部 `shape`，验证大权重矩阵与 16 个注意力头被物理切分到 2 颗设备（每卡 8 个头）以压低单卡显存。 |
| **2** | **集合通信剖析** | 导出 `(8, 1)` 与 `(4, 2)` 两种配置编译后的 HLO 指令跟踪，定位 XLA 在混合并行下自动插入的 `all-gather`、`reduce-scatter` 与 `all-reduce` 节点及其 `replica_groups`。 |
| **3** | **Roofline 性能剖析** | 使用 **XProf** 或 **Pacchetto** 分析 Multi-Head Attention 模块，根据实测算术强度对比硬件拐点，判定其处于 **Compute-Bound**（受 MXU TFLOPs 限制）还是 **Memory-Bound**（受 HBM 带宽限制）。 |
| **4** | **HLO 优化审计** | 对比 `attn_lowered.compiler_ir('hlo')`（优化前）与 `attn_lowered.compile().as_text()`（优化后），核实冗余 `reshape/broadcast` 如何被折叠以及 Attention 如何收敛为 3 个融合核。 |
| **5** | **VLIW 指令束检查** | 深入检查 LLO 汇编中的 512-bit VLIW 束，验证编译器如何将 `vld` 内存加载、`vpack` 打包、`vmatpush`/`vmatmul` 矩阵计算与 `vsub/vmul/vpow2` 重叠打包以保持 65,536 个 MAC 单元饱和。 |

### 7.2 工程自检思考题

{% details 自检 1：为什么在 TPU Attention 中，XLA 宁愿多算一遍 1024×1024 的 `exp`（`transcendentals = 2,097,152`），也不愿把 Kernel 2 的结果存下来给 Kernel 3 用？ %}

**解析**：
一个 $1024 \times 1024$ 的 FP32 张量占 $4\text{ MiB}$。若将其物化存储，Kernel 2 需写入 $4\text{ MiB}$，Kernel 3 需再次读回 $4\text{ MiB}$，合计消耗 **$8\text{ MiB}$** 内存带宽，且挤占仅约 $0.1\text{ GiB}$ 级的宝贵 VMEM 空间。而在 TPU VPU 上，借助 `vpow2.f32` 原生指令与 6 级 VLIW 软件流水线，重算一次 $e^{x-m} = 2^{(x-m)\log_2 e}$ 几乎被隐藏在 `vld` 与 MXU 喂数周期内，周期开销显著低于 $8\text{ MiB}$ 访存税。

{% enddetails %}

{% details 自检 2：对一个 $256 \times 256$ 的 MXU，为什么在 `vmatpush` 之前要用 `vpack.c.bf16` 把两个 FP32 向量寄存器打包成一个？ %}

**解析**：
TPU 单个 VREG 的物理尺寸固定为 $8 \times 128$ 个 32-bit Word（4 KiB），但 MXU 的乘法输入精度为 `bfloat16`（16-bit）。通过 **Compressed Packing**（`vpack.c.bf16`），两个相邻 sublane 的 `bf16` 元素被紧凑装入同一个 32-bit Word，单个 VREG 的有效逻辑行数从 8 翻倍为 **16**（$16 \times 128$），从而使寄存器有效容量、VMEM 带宽利用率及推入 MXU 的数据密度同步翻倍，同时内部累加仍保留 FP32 精度。

{% enddetails %}

{% details 自检 3：什么时候应该坚持用 `jax.jit` (GSPMD)，什么时候必须下沉到 `shard_map`？ %}

**解析**：
- 优先使用 **`jax.jit` (GSPMD)**：当算子属于常规张量代数（标准 Transformer DDP / FSDP / TP 组合）时，只需声明 `Mesh` 与输入/输出 `PartitionSpec`，切换并行度（如 `(8,1)` $\to$ `(4,2)`）零代码改动，且 XLA 可跨层全局优化融合与通信放置。
- 下沉到 **`shard_map`**：当你需要绕过编译器启发式规则、手工编排精细的通信–计算重叠（如 Ring Attention 的异步 `ppermute` 环传、自定义 MoE All-to-All 调度，或与 [Lecture 11 · Pallas](../lec11-pallas-splash-attention/) 编写的底层 TPU 内核对接）时，必须通过 `shard_map` 获得对每个分片和每条集合通信指令的完全控制权。

{% enddetails %}

<div class="takeaway">
<div class="box-label">全章核心总结与架构坐标</div>

1. **编程与分布统一**：JAX + Flax NNX 通过纯函数变换与 Pytree 语义，将单卡代码与 `Mesh + PartitionSpec` 分布式切分解耦；只需切换 `(8, 1)` 与 `(4, 2)` 网格，XLA 即可自动在纯数据并行与混合张量/数据并行之间重构集合通信。
2. **硬件围绕数据复用与确定性构建**：TPU Ironwood 用 **256×256 权重驻留 MXU**、**8×128 VPU/VRF**、**双 XLU**、**片上 VMEM** 以及 **3D Torus + OCS**，将晶体管预算集中于矩阵吞吐，并把调度复杂度彻底移交静态编译器。
3. **编译栈榨干最后一滴硬件效率**：沿 Jaxpr → StableHLO → HLO → LLO → 512-bit VLIW 全链路，XLA 凭借 **列主序 `T(8,128)` 对齐**、**三核融合与“幽灵矩阵”重计算**、**`copy-start/done` 异步预取** 以及 **6 级 VLIW 软件流水线**，让高算术强度与低算术强度算子均逼近硬件屋顶线。

下一讲 [Lecture 11 · Pallas 内核编程与 Splash Attention](../lec11-pallas-splash-attention/) 将进一步下探到 JAX 生态的自定义 TPU 内核层，展示如何显式编写 VMEM/DMA 异步流水线与块稀疏注意力内核。

</div>
