本讲为卡内基梅隆大学（CMU）11-868 Fall 2026 特邀讲座，由 Google CoreML Frameworks 团队的 Srinath Mandalapu 主讲。内容贯通大语言模型在 Google AI 基础设施上的完整软硬件栈：从 JAX AI 软件栈（Flax NNX、Optax、Orbax）与分布式 GPT-2 训练实践出发，深入 TPU Ironwood 芯片及 Superpod 3D 环面（Torus）拓扑与 TensorCore 微架构（HBM/VMEM、VRF、VPU、XLU 与 MXU 脉动阵列），进而沿着 Python/JAX Tracing → Jaxpr → StableHLO → HLO 优化与算子融合 → LLO 与 512 位 VLIW 指令束打包的完整 XLA 编译链条剖析 Attention 核函数，最后系统对比基于 GSPMD 的自动并行与基于 `shard_map` 的显式并行机制。

## 课程封面与 JAX AI 软件栈（Slides 01–16）

### Slide 01 · 课程封面：JAX / TPU / XLA 导论

![Slide 01：JAX / TPU / XLA 导论封面](/assets/slides/lec10-jax-xla-tpu/slide-01.jpg)

- **讲义标题**：Introduction to JAX / TPU / XLA（JAX / TPU / XLA 导论）
- **主讲人**：Srinath Mandalapu
- **所属部门**：CoreML Frameworks - Google（Google 核心机器学习框架团队）

### Slide 02 · 章节导引：JAX AI Stack

![Slide 02：JAX AI Stack 章节封面](/assets/slides/lec10-jax-xla-tpu/slide-02.jpg)

本节开启全讲第一部分——**JAX AI Stack**（JAX 人工智能软件栈），重点介绍基于 JAX、Flax NNX、Optax、Orbax 构建与分布式训练大语言模型的完整工程范式。

### Slide 03 · JAX AI Stack 全景架构

![Slide 03：JAX AI Stack 分层全景图](/assets/slides/lec10-jax-xla-tpu/slide-03.jpg)

官方门户：[https://jaxstack.ai/](https://jaxstack.ai/)

架构图自底向上将 JAX AI Stack 划分为五个功能层次与两类横向支撑模块：

| 层级 / 模块类别 | 包含组件 | 定位与职责 |
| :--- | :--- | :--- |
| **硬件层**（Hardware） | `CPU`、`GPU`、`TPU` | 统一支持的异构计算后端 |
| **编译器层**（Compiler） | `XLA` | 面向多硬件后端的图优化与机器码生成引擎 |
| **JAX 核心栈**（JAX AI Stack libraries） | 底层 `JAX`；上层 `Flax`、`Optax`、`Orbax`、`Grain`、`Chex` | 函数式数值计算核心，及神经网络建模、优化器、检查点、数据加载与测试断言库 |
| **扩展库**（Additional libraries） | `Qwix`、`Tunix` | 面向模型量化与微调/对齐的扩展生态库 |
| **端到端方案库**（Solution libraries） | `MaxText`、`MaxDiffusion`、`Keras` | 面向大模型训练、扩散模型与高层 API 的开箱即用方案 |
| **推理库**（Inference libraries） | `vLLM TPU` | 面向 TPU 生产环境的高吞吐大语言模型推理引擎 |
| **工具与分析库**（Tooling & Util libraries） | `XProf`、`Metrax` | 性能剖析（Profiling）与评估指标统计工具 |

### Slide 04 · JAX 生态系统——高性能机器学习

![Slide 04：JAX 生态系统核心理念与组件栈](/assets/slides/lec10-jax-xla-tpu/slide-04.jpg)

**核心理念与引擎**（Core Philosophy & Engine）

- **函数式威力**（Functional Power）：通过可组合的函数变换（Function Transformations）释放极致性能。
- **XLA 引擎**（XLA Engine）：借助 XLA 编译器自动生成针对目标硬件高度优化的机器代码。
- **无缝可移植性**（Seamless Portability）：同一份代码可在 CPU、GPU 与 TPU 上以统一方式执行。

**互操作组件栈**（The Interoperable Stack）

- **JAX**：提供核心 NumPy 风格 API 与底层函数变换层。
- **Flax NNX 与 Optax**：分别专注于神经网络建模与梯度优化算法。
- **Orbax 与 Grain**：分别负责大规模分布式检查点（Checkpointing）管理与高效数据加载管道。

### Slide 05 · JAX：加速计算与自动并行

![Slide 05：JAX 加速数值计算与自动并行特性](/assets/slides/lec10-jax-xla-tpu/slide-05.jpg)

**加速数值计算**（Accelerated Numerical Computing）

- JAX 是建立在 NumPy 语法之上的高性能 Python 数值计算库，专为加速器（GPU / TPU）设计。
- 其核心能力来源于可自由组合的函数变换原语：
  - `jit()`、`grad()`、`vmap()`
- 这些变换能够面向任意数值计算领域，自动完成即时编译、自动微分与向量化批处理。

**无缝扩展与可移植性**（Seamless Scaling & Portability）

- JAX 具备硬件无关性，依托 XLA 编译器，代码无需修改即可运行在 CPU、GPU 和 TPU 上。
- 从单设备平滑扩展至超大规模 TPU Pod 仅需极少量样板代码。
- 用户只需声明数据分片（Data Sharding）策略，XLA 编译器便会自动统筹所有复杂的分布式并行切分与跨设备通信。

### Slide 06 · Flax NNX：Pythonic 神经网络开发范式

![Slide 06：Flax NNX 面向对象语义与 Pytree 集成](/assets/slides/lec10-jax-xla-tpu/slide-06.jpg)

**Pythonic 对象语义**（Pythonic Object Semantics）

- Flax NNX 是 Flax 生态中专为 JAX 打造的神经网络库。
- 采用标准 Python 面向对象语义（类、属性、方法），直观自然。
- 可直接通过标准 Python 对象引用实现权重共享（Weight Sharing）。
- 神经网络模块通过继承 `nnx.Module` 定义。

**一等 Pytree 集成**（First-Class Pytree Integration）

- 原生注册为 JAX Pytree，无缝融入整个 JAX 生态。
- 直接兼容 `jit`、`grad`、`vmap` 等核心 JAX 函数变换。
- 通过常规对象属性访问实现直观的状态管理。

**模块化与分层设计**（Modular and Layered Design）

- 在 `__init__` 中定义网络层，在 `__call__` 中编写前向计算逻辑。
- 内置 `nnx.Linear`、`nnx.Conv` 等标准层组件。
- 参考工业级实现：[MaxText `gpt_oss.py`](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/MaxText/layers/gpt_oss.py)

### Slide 07 · JAX、NNX 与 Optax——精简训练步实战

![Slide 07：JAX、NNX 与 Optax 协同训练步代码与分工](/assets/slides/lec10-jax-xla-tpu/slide-07.jpg)

**核心组件分工**（The Core Components - Simple Training Step）

- **JAX：计算引擎**（The Engine）：提供加速版 NumPy（`jnp`）、伪随机数接口 `jax.random`，以及 `@jit` 等核心函数变换，将 Python 代码编译至加速器执行。
- **Flax NNX：模型蓝图**（The Blueprint）：Pythonic 的模型构建库。`nnx.Module` 创建的有状态面向对象模型原生即为 JAX Pytree，大幅简化参数与状态管理。
- **Optax：优化器库**（The Optimizer）：专注于梯度处理与优化算法。`nnx.Optimizer` 将 Optax 优化器状态与模型参数整洁地绑定在一起。

**右侧完整代码示例**：

```python
# Define a simple model
class LinearModel(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs):
        self.linear = nnx.Linear(in_features=1, out_features=1, rngs=rngs)

    def __call__(self, x: jax.Array):
        return self.linear(x)

# Instantiate the model
key = jax.random.PRNGKey(0)
model = LinearModel(rngs=nnx.Rngs(key))

# Create an Optax optimizer
tx = optax.sgd(learning_rate=0.01)
optimizer = nnx.Optimizer(model, tx=tx, wrt=nnx.Param)

# Dummy data
x = jnp.array([[2.0]])
y = jnp.array([[4.0]])

# Training step function
@nnx.jit
def train_step(model, optimizer, x, y):
    def loss_fn(model):
        y_pred = model(x)
        return jnp.mean((y_pred - y) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss, model

# Training loop
num_steps = 10
for i in range(num_steps):
    loss, model = train_step(model, optimizer, x, y)
    print(f"Step {i+1}, Loss: {loss}")

print("Trained model output:", model(x))
```

### Slide 08 · 基于 JAX 构建 Transformer（GPT-2）

![Slide 08：使用 JAX 构建 GPT-2 的架构示意与超参数配置](/assets/slides/lec10-jax-xla-tpu/slide-08.jpg)

**参考资料与实践入口**

- Build a Transformer with JAX（JAX 官方 Transformer 教程）
- `GPT2_transformers_workshop_I...`（GPT-2 Transformer 实战工作坊）
- *The Illustrated GPT-2 (Visualizing Transformer Language Models)* – Jay Alammar
- PyTorch GPT-2 参考实现

**GPT-2 模型与训练超参数配置**

```python
num_transformer_blocks = 24
seqlen = 1024
embed_dim = 1024
num_heads = 16
feed_forward_dim = 4 * embed_dim

batch_size = 32
dropout_rate = 0.1
max_steps = 600000 * 12 // batch_size
init_learning_rate = 5e-4
weight_decay = 1e-1
```

**右侧结构图说明**：自底向上展示 `GPT 2 Model` 的数据流——分词后的文本（`Tokenized Text`）依次经过 `Token Embedding`、叠加 `Positional Embedding`，进入重复堆叠的 `Transformer Block`（图示标注 `12 X`，本讲配置为 24 层；内部包含 `Multi-Head Attention`、`Layer Normalization` 与 `Feed Forward NN`），最后通过 `Output Layer` 输出与输入分词文本维度对应的预测序列。

### Slide 09 · 分布式训练——8 路数据并行

![Slide 09：8 路纯数据并行网格配置示意图](/assets/slides/lec10-jax-xla-tpu/slide-09.jpg)

**设备网格配置**：`(8, 1) -> ('batch', 'model')`

```python
mesh = Mesh(mesh_utils.create_device_mesh((8, 1)), ('batch', 'model'))
```

右侧拓扑图将 8 块 TPU 设备沿 `batch` 轴排成 $8 \times 1$ 的一维阵列，`model` 轴长度为 1。

- **数据分片**（Data Sharding）：全局批次（例如 32 个样本）沿 `batch` 轴切分为 8 份，每块 TPU 设备独立接收 **4 个不重复的样本**。
- **参数复制**（Parameter Replication）：由于 `model` 轴大小为 1，完整的模型状态在全部 8 块设备上**全量复制**（镜像存储）。
- **梯度聚合**（Gradient Aggregation）：在反向传播期间，`@nnx.jit` 自动插入 **All-Reduce** 集合通信算子，在优化器更新前将 8 块设备上的梯度求和并取平均，确保所有副本参数保持严格同步。

### Slide 10 · 分布式训练——张量并行与数据并行混合

![Slide 10：4x2 混合张量并行与数据并行网格配置示意图](/assets/slides/lec10-jax-xla-tpu/slide-10.jpg)

**设备网格配置**：`(4, 2) -> ('batch', 'model')`

```python
mesh = Mesh(mesh_utils.create_device_mesh((8, 1)), ('batch', 'model'))
# 注：原幻灯片代码行仍沿用了上页的 (8, 1)，结合本页标题与右上角 4×2 网格图，实际对应应为 create_device_mesh((4, 2))
```

右上角拓扑图将 8 块 TPU 设备组织为 4 行（`batch` 轴）× 2 列（`model` 轴）的二维网格。

- **模型分片 / 张量并行**（Model Sharding / Tensor Parallel）：`model` 轴大小现为 2。大型权重矩阵（如 MLP 权重核）被切分到 **2 块设备**上，从而支持训练超出单颗 TPU 核心显存容量的更大模型。
- **数据分片**（Data Sharding）：输入批次沿 `batch` 轴切分为 4 份。
- **副本分组**（The Replica Group）：每一份独立的数据分片由一组 2 块设备协同处理。组内两卡对模型权重进行切分，4 个组之间处理互不相同的数据分片。
- **通信模式**（Communication）：
  - **组内通信**（Intra-group）：同一模型并行组内的设备通过 **All-Gather / Reduce-Scatter** 交换部分激活值，以计算出完整的层输出。
  - **组间通信**（Inter-group）：跨 4 组数据并行副本聚合同步梯度。

### Slide 11 · 高层 GPT-2 架构与模块划分

![Slide 11：高层 GPT-2 架构与 Flax NNX 模块划分](/assets/slides/lec10-jax-xla-tpu/slide-11.jpg)

**嵌入层**：`TokenAndPositionEmbedding(nnx.Module)`

- 融合可学习的**词元嵌入**（Token Embeddings）与表征序列顺序的**位置嵌入**（Position Embeddings）。
- 将输入 token 映射为向量并逐元素相加：

$$x = \mathrm{Embed}_{\text{token}} + \mathrm{Embed}_{\text{pos}}$$

**Transformer 块**：`TransformerBlock(nnx.Module)`

- 采用 Pre-LN 结构，在子层**之前**施加层归一化以提升训练稳定性。
- **掩码多头注意力**（Masked Multi-Head Attention）：通过因果掩码使模型仅关注当前及历史 token，屏蔽未来位置。
- **前馈网络**（Feed-Forward Network, MLP）：由两层线性变换与 **GELU** 激活函数构成非线性映射。
- 残差连接公式依次为（注：原幻灯片中 `LN}` 为笔误，即标准 Pre-LN 写法）：

$$x = x + \mathrm{Attention}(\mathrm{LN}(x)), \qquad x = x + \mathrm{MLP}(\mathrm{LN}(x))$$

**GPT 模型容器**：`GPT2(nnx.Module)`

- 堆叠 $N$ 个结构相同的 Transformer Block（例如 24 层）。
- 末尾接一层最终的 `LayerNorm`，再通过线性投影映射到词表维度。
- 复用输入层的 **Token Embedding** 权重作为最终输出投影矩阵（权重绑定 / Weight Tying），既减少总参数量，又起到正则化作用。

### Slide 12 · 使用 `nnx.with_partitioning` 进行参数分片

![Slide 12：使用 nnx.with_partitioning 在两种网格下进行参数分片](/assets/slides/lec10-jax-xla-tpu/slide-12.jpg)

`nnx.with_partitioning` 用于包装标准参数初始化器，在变量创建的瞬间即为其绑定 `PartitionSpec`（简写为 `P`），从而定义张量各维度如何分布到硬件 `Mesh` 的具名轴上：

- `None`：该维度在对应轴上的所有设备间**复制**（Replicated）。
- `'model'`：该维度沿 `'model'` 轴在多设备间**分片切分**（Sharded / Split）。

**示例：权重矩阵 `[1024, 512]`**

- **配置写法**：`kernel_init = nnx.with_partitioning(init_fn, P(None, 'model'))`
- **逻辑形状**：1024（行）× 512（列）

| 对比维度 | 场景 A：`batch: 8, model: 1`（权重形状 `[1024, 512]`） | 场景 B：`batch: 4, model: 2`（权重形状 `[1024, 512]`） |
| :--- | :--- | :--- |
| **物理切分** | **全量复制**（Full Replication）：将 512 列映射到大小为 1 的 `'model'` 轴，每块 TPU 均保存完整的 `1024×512` 矩阵 | **张量并行**（Tensor Parallelism）：将 512 列映射到大小为 2 的 `'model'` 轴，物理切分权重，每块设备仅存储 **256 列** |
| **集合通信** | **自动同步**（Automatic Sync）：JAX 检测到参数在 8 设备的 `'batch'` 轴上复制，反向传播时自动触发 **All-Reduce** 同步梯度 | **混合通信**（Hybrid Communication）：沿 `'model'` 轴执行 **All-Gather** 重建激活值，同时沿 `'batch'` 轴执行 **All-Reduce** 同步梯度 |

### Slide 13 · 多头注意力（MHA）参数分片对比：`[8, 1]` 与 `[4, 2]` 网格

![Slide 13：MHA 参数形状与 (8, 1) 对比 (4, 2) 网格分片策略](/assets/slides/lec10-jax-xla-tpu/slide-13.jpg)

**模型配置**：$d_{\text{model}} = 1024$，注意力头数 $\text{Heads} = 16$，单头维度 $d_{\text{head}} = 64$。

**权重与偏置张量形状**：

| 子层 | 权重形状（Weight Shape） | 偏置形状（Bias Shape） |
| :--- | :--- | :--- |
| Q, K, V 投影（Q,K,V Projections） | `[1024, 16, 64]` | `[16, 64]` |
| 输出投影（Output Projection） | `[16, 64, 1024]` | `[1024]` |

**Flax NNX 分片定义代码**：

```python
self.mha = nnx.MultiHeadAttention(
    num_heads=num_heads,
    in_features=embed_dim,
    kernel_init=nnx.with_partitioning(
        nnx.initializers.xavier_uniform(),
        NamedSharding(mesh, P(None, 'model'))),
    bias_init=nnx.with_partitioning(
        nnx.initializers.zeros_init(),
        NamedSharding(mesh, P('model'))),
    ...
)
```

**两种网格场景对比**：

| 特性（Feature） | 场景 A：Mesh `(8, 1)` | 场景 B：Mesh `(4, 2)` |
| :--- | :--- | :--- |
| **并行策略**（Strategy） | 纯数据并行（Pure Data Parallelism） | 混合张量/数据并行（Hybrid Tensor/Data Parallelism） |
| **分片方式**（Sharding） | `'model'` 轴大小为 1 → 全量复制 | `'model'` 轴大小为 2 → 张量并行 |
| **显存存储**（Storage） | 每块 TPU 存储全部 16 个注意力头 | 每块 TPU 仅存储 8 个注意力头 |
| **通信模式**（Communication） | 沿 8 设备的 `'batch'` 轴执行 All-Reduce 同步梯度 | 沿 `'model'` 轴执行 All-Gather（汇总输出）+ 沿 4 组 `'batch'` 副本执行 All-Reduce |

### Slide 14 · JIT 优化的训练步（`train_step`）

![Slide 14：基于 @nnx.jit 的端到端训练步代码与机制解析](/assets/slides/lec10-jax-xla-tpu/slide-14.jpg)

- **`@nnx.jit` 编译**：整个 `train_step` 被编译为**单一 XLA 计算图**，将前向传播、反向传播与优化器更新融合为一个高性能 TPU 执行单元。
- **函数式求导**（Functional Gradients）：调用 `nnx.value_and_grad` 捕获模型状态，在一次统一调用中完成下一个 token 预测损失计算并生成梯度 Pytree。
- **内建集合通信**（Integrated Communication）：由于参数已标记 `NamedSharding`，JIT 编译器自动注入 **All-Reduce** 算子，在 8 设备网格上完成梯度聚合。
- **原地状态更新**（In-Place Updates）：`optimizer.update(grads)` 执行 AdamW 权重衰减与动量更新，直接在 TPU HBM 上就地更新分片后的模型状态。

**右侧完整代码**（保留原幻灯片拼写细节）：

```python
@nnx.jit
def loss_fn(model, batch):
    logits = model(batch[0])
    loss = optax.softmax_cross_entropy_with_integer_labels(
        logits=logits,
        labels=batch[1]).mean()
    return loss, logits

@nnx.jit
def train_step(model: nnx.Module,
               optimizer: nnx.Optimizer,
               metrics: nnx.MultiMetric, batch):
    grad_fn = nnx.value_and_grad(loss_fn, has_aux=True)
    (loss, logits), grads = grad_fn(model, batch)
    metrics.update(loss=loss, logits=logits, lables=batch[1])
    optimizer.update(grads)
```

### Slide 15 · 完整训练循环与周期性评估

![Slide 15：分布式数据分发、训练循环与评估代码](/assets/slides/lec10-jax-xla-tpu/slide-15.jpg)

- **分片数据加载**（Sharded Data Fetching）：获取批次数据后，通过 `jax.device_put` 搭配 `NamedSharding(mesh, P('batch', None))` 分发至 8 设备网格，确保每块 TPU 获得 32 样本批次中的唯一切片。
- **执行触发**（Execution Trigger）：每次迭代调用 `train_step`，执行 JIT 编译后的前向/反向传播，并原地更新复制或分片存储的模型权重。
- **周期性指标记录**（Periodic Metric Logging）：每 200 步拉取累积的 `train_metrics` 记录训练损失，实时监控收敛趋势。
- **验证评估阶段**（Evaluation Phase）：取独立的 `val_data` 批次传入 `loss_fn`（不执行梯度更新），用于监测模型在未见 token 上的泛化能力并防范过拟合。

**右侧完整代码**：

```python
while True:
    input_batch, target_batch = get_batch("train")
    train_step(
        model,
        optimizer, train_metrics,
        jax.device_put(
            (input_batch, target_batch),
            NamedSharding(mesh, P('batch', None)))
    )

    if step % 200 == 0:
        # Train metrics
        train_loss = float(train_metrics.compute())
        metrics_history['train_loss'].append(train_loss)
        # Eval step
        input_val_batch, target_val_batch = get_batch('val')
        loss, logits = loss_fn(
            model,
            jax.device_put(
                (input_val_batch, target_val_batch),
                NamedSharding(mesh, P('batch', None)))
        )
        val_metrics.update(val_loss=loss, logits=logits)
        val_loss = float(val_metrics.compute())
```

### Slide 16 · 基于 Orbax 的检查点管理

![Slide 16：使用 Orbax PyTreeCheckpointer 保存与恢复分片模型状态](/assets/slides/lec10-jax-xla-tpu/slide-16.jpg)

- **状态捕获**（State Capture）：`nnx.state(model)` 将模型参数与元数据提取为 Pytree，并完整保留训练期间使用的 `NamedSharding` 规则。
- **Orbax 异步保存**（Orbax Saving）：`PyTreeCheckpointer` 异步将分片存储在 TPU 显存中的权重写入磁盘，避免在保存期间显著阻塞训练循环。
- **抽象恢复**（Abstract Restoration）：`nnx.eval_shape` 在不分配真实物理显存的前提下，构造出低内存开销的模型「蓝图」，预先定义预期的状态结构。
- **状态加载**（State Loading）：`checkpointer.restore` 将磁盘中的权重映射回目标状态 Pytree，并支持跨不同 TPU 网格配置兼容加载。
- **模型更新**（Model Update）：`nnx.update(model, state)` 将恢复的权重写回模型实例，即可立即继续训练或开展文本生成。

**保存与恢复代码示例**：

```python
# 保存检查点
checkpointer = orbax.PyTreeCheckpointer()
train_state = nnx.state(model)
checkpointer.save(checkpoint_path, train_state)

# 恢复检查点
model = nnx.eval_shape(lambda: create_model(rngs=nnx.Rngs(0)))
state = nnx.state(model)
checkpointer = orbax.PyTreeCheckpointer()
state = checkpointer.restore(checkpoint_path, item=state)
nnx.update(model, state)
```

## TPU Ironwood 架构与 TensorCore 微架构（Slides 17–41）

### Slide 17 · 章节导引：TPU Ironwood

![Slide 17：TPU Ironwood 章节封面](/assets/slides/lec10-jax-xla-tpu/slide-17.jpg)

本节进入全讲第二部分——**TPU Ironwood**，系统拆解 Google 新一代 Ironwood TPU 芯片的硬件规格、3D Torus 与光电路交换（OCS）Superpod 扩展架构，以及 TensorCore 内部核心执行单元与存储层次。

### Slide 18 · TPU Ironwood 芯片与集群硬件架构

![Slide 18：TPU Ironwood 芯片内部架构框图、四芯片托盘实拍与关键规格](/assets/slides/lec10-jax-xla-tpu/slide-18.jpg)

- 每颗 Ironwood TPU 芯片包含 **2 个 TensorCore**（张量核心）与 **4 个 SparseCore**（稀疏计算核心）。
- 每个宿主机节点（Host Node）管理单个托盘（Tray），托盘上搭载 **4 颗 Ironwood 芯片**（右下角实拍图展示了 4 颗芯片并排集成于同一主板托盘及高速光模块连接器）。

**芯片内部框图剖析**（左侧）：

- **高性能向量/矩阵计算区**（红框）：2 个对称的 `TensorCore`，每个内部含 `TCS`（TensorCore Sequencer）、`VPU + Vmem`、2 个 `XLU`（跨通道单元）以及 2 个 `MXU`（矩阵乘法单元）。
- **稀疏计算引擎**（紫框）：4 个 `SparseCore`（左右各 2 个），直接连接内存/DMA 子系统以加速嵌入查表等稀疏负载。
- **最新一代 HBM 子系统**（绿框）：8 组 `HBM3E Stack` 及其对应的 8 个 `HBM3 Ctrl` 控制器。
- **高速片间互联区**（蓝框，`Fast, Scale-up (9216 chips) Interconnect`）：集成 `ICI Router`、`6× Link stack` 以及 `6× 112G SerDes octals + PCS` 串并转换芯粒。
- **主机与管理接口**：左侧通过 `PCIe Gen5 x16` 连接 `Host`，通过 `PCIe Gen2 x1` 连接 `gBMC` 与 `Chip Manager`。

**核心硬件指标**：

| 指标维度 | Ironwood 规格参数 |
| :--- | :--- |
| **集群规模**（Scale） | 单 Pod 高达 **9,216 颗芯片** |
| **单芯片峰值算力**（Peak Compute） | **2,307 TFLOPs**（BF16）/ **4,614 TFLOPs**（FP8） |
| **单芯片高带宽内存**（Memory） | **192 GiB** HBM 容量，**7,380 GB/s** 内存带宽 |
| **片间互联**（ICI） | 单芯片 **1,200 GB/s**（字节/秒）双向带宽 |
| **数据中心网络**（DCN） | 单芯片 **100 Gb/s**（比特/秒）带宽 |

### Slide 19 · Ironwood 扩展体系：从 3D Torus Cube 到 Superpod

![Slide 19：Ironwood 3D Torus 立方体单元与 OCS 光交换扩展架构](/assets/slides/lec10-jax-xla-tpu/slide-19.jpg)

**基础构建单元：3D 环面立方体**（3D Torus Cube）

- **结构**（Structure）：单个「立方体（Cube）」即为一个包含 **64 颗 Ironwood 芯片**（16 台宿主机）的机柜，呈 $4 \times 4 \times 4$ 拓扑。
- **连接方式**（Connectivity）：每颗芯片通过高速 **ICI**（Inter-Chip Interconnect）直连 6 个相邻芯片（三维各 ±1 方向）。
- **网络拓扑**（Topology）：这些链路构成 **3D Torus**（三维环面），右侧 `4x4x4 Slice` 示意图展示了三轴边界的回绕连接（Wrap-around connections，红、蓝、绿三组环形箭头），提供三条正交轴向的超高并行带宽。

**超大规模扩展：光电路交换**（Optical Circuit Switching, OCS）

- **模块化扩展**（Modular Scaling）：多个立方体经由 **OCS 光交换网络**互联，组装成 **Pod**（256 芯片）或 **Superpod**（9,216+ 芯片）。
- **机柜级容错韧性**（Inter-Cube Resilience）：当某个立方体或链路发生故障时，OCS 可在光层直接旁路故障单元并切换至备用节点。
- **动态逻辑切片**（Dynamic Slicing）：可重构 OCS 支持在不中断整机系统的情况下，按需划分精确的逻辑拓扑切片（如 `4x4x4` 或 `8x8x8`）。

### Slide 20 · 弹性拓扑切片：64 / 128 / 512 芯片配置

![Slide 20：Ironwood 4x4x4、4x8x4 与 8x8x8 弹性拓扑切片示意图](/assets/slides/lec10-jax-xla-tpu/slide-20.jpg)

图示通过 OCS 光路重配，将基础 64 芯片 3D Torus 立方体灵活拼接为不同规模的逻辑环面切片，并在外围始终维持完整的三轴回绕连接（Wrap-around connections）：

- **`4x4x4 Slice`（64 芯片）**：单个 $4 \times 4 \times 4$ 立方体机柜，三个轴向均自带闭环回绕连接。
- **`4x8x4 Slice`（128 芯片）**：将 2 个立方体沿纵轴（蓝线）级联，外层重新闭合为 $4 \times 8 \times 4$ 3D 环面。
- **`8x8x8 Slice`（512 芯片）**：将 $2 \times 2 \times 2 = 8$ 个立方体沿三轴（红、蓝、绿链路）互连，组成统一编址的 $8 \times 8 \times 8$ 超大 3D 环面。

### Slide 21 · Ironwood Superpod 集群规模

![Slide 21：Ironwood Superpod 机房实景与聚合规格](/assets/slides/lec10-jax-xla-tpu/slide-21.jpg)

图示为部署在数据中心的 Ironwood Superpod 集群实景，多排液冷机柜顶部由密集的光纤束汇入 OCS 光交换系统：

- **1.77 PB 共享 HBM 容量**：$9216 \times 192\text{ GiB/chip}$。
- **9.6 Tb/s ICI 网络速率**（即单芯片 1,200 GB/s 双向带宽对应的比特速率）。
- 多个立方体通过 OCS 网络互连，可构建「Pod」（256 芯片）或「Superpod」（9,216+ 芯片）。

### Slide 22 · TPU TensorCore 抽象布局

![Slide 22：TPU TensorCore 抽象硬件布局图](/assets/slides/lec10-jax-xla-tpu/slide-22.jpg)

图示给出了单个 TPU TensorCore 与片外 HBM 之间的抽象架构组成及各核心模块职责：

- **标量单元**（Scalar Unit）与 **SMEM**（标量内存）：标量单元类似于轻量级 CPU，负责控制流管理并向 VPU 和 MXU「派发（dispatching）」指令；通过 `Smem` 与 HBM 交互。
- **向量处理单元**（Vector Unit, VPU）与 **VMEM**（向量内存）：VPU 负责执行逐元素运算（如激活函数、归一化等），同时承担将数据从片上 `Vmem` 加载送入 MXU 的职责。
- **矩阵乘法单元**（Matrix Multiply Unit, MXU）：专职执行大规模矩阵乘法，是整颗芯片 FLOP/s 峰值算力的核心驱动力。
- **高带宽内存**（High Bandwidth Memory, HBM）：存放模型权重、激活值、优化器状态与新输入批次数据等大体积张量。
- **HBM 带宽**（红色双向箭头）：决定了数据在 HBM 与片上计算单元（VMEM / VPU / MXU）之间往返传输的速率上限。

### Slide 23 · 存储性能剖析：HBM 与 VMEM 对比

![Slide 23：HBM 与 VMEM 容量带宽量级及计算访存比分析](/assets/slides/lec10-jax-xla-tpu/slide-23.jpg)

右上角硬件链路图定量标注了 TPU 各层存储容量与带宽/算力的数量级关系：

$$\text{HBM } O(10\text{–}100)\text{ GiB} \xrightarrow{O(1000)\text{ GiB/s}} \text{VMEM } O(0.1)\text{ GiB} \xrightarrow{O(10000)\text{ GiB/s}} \begin{cases}\text{VPU: } O(1\text{–}10)\text{ TFLOP/s（向量运算）}\\\text{MXU: } O(100\text{–}1000)\text{ TFLOP/s（矩阵乘法）}\end{cases}$$

- **算术强度定义**（Arithmetic Intensity Defined）：指数学计算量（FLOPs）与从内存搬运的数据字节数（Bytes）之比。
- **访存受限与计算受限**（Memory-Bound vs. Compute-Bound）：低算术强度任务大部分时间在等待数据到达（访存受限）；高算术强度任务则能让计算硬件始终满载运转（计算受限）。
- **VMEM 的速度优势**（The VMEM Speed Advantage）：VMEM 提供远高于 HBM 的带宽（高出一个数量级），充当紧邻执行单元的「高速专用车道」。
- **低算术强度下亦可达峰值效率**（Peak Efficiency at Low Intensity）：由于 VMEM 中数据流转极快，即便算术强度仅为 **10–20** 的数据密集型算法，也能在片上达到硬件峰值 FLOPs。
- **容量权衡**（Capacity Trade-off）：VMEM 以容量换速度，提供约 **0.1 GiB** 片上存储，而 HBM 则提供 **10–100 GiB** 级别的大容量空间。

### Slide 24 · TPU 中的流水线执行（以加法为例）

![Slide 24：TPU 数据搬运与计算的流水线重叠机制示意](/assets/slides/lec10-jax-xla-tpu/slide-24.jpg)

右侧架构图 `Pipelining - Addition` 展示了两条并行数据通道：左侧为 `HBM ↔ VMEM ↔ VREGs ↔ Vector / MXU`（红色与绿色数据块分批从 HBM 搬入 VMEM 双缓冲区再进入向量寄存器运算）；右侧为控制通道 `HBM ↔ SMEM ↔ SREGs ↔ Scalar`。

- **以并行换效率**（Efficiency through Parallelism）：TPU 利用流水线机制将数据搬运与算术计算在时间上重叠，彻底消除计算单元的空闲等待。
- **VPU 与 MXU 的分工**（VPU vs. MXU Roles）：**MXU**（矩阵执行单元）负责大规模矩阵乘法，而 **VPU**（向量处理单元）负责加法、激活函数等逐元素操作。
- **流式数据路径**（Streamlined Data Flow）：高带宽内存（HBM）将数据拷贝至向量内存（**VMEM**），VPU/MXU 从中读取并执行运算，结果再流式写回 HBM。
- **消除瓶颈**（Bottleneck Reduction）：持续的流水线重叠令执行单元保持饱和，避免在复杂机器学习工作负载中陷入访存停顿。

### Slide 25 · TensorCore 向量寄存器堆（VRF）

![Slide 25：TensorCore 向量寄存器堆（VRF）64×8×128 物理网格结构](/assets/slides/lec10-jax-xla-tpu/slide-25.jpg)

右侧结构图清晰标注了 `Vreg_0` 至 `Vreg_63` 的三维组织方式：纵向按子通道 `S[0]`–`S[7]` 排列，横向跨越 `L[0]`–`L[127]` 共 128 个通道；每个交叉格为一个 32-bit `Word`，内部可打包多个同类型 `Elements`。

- **网格结构**（Grid Structure）：组织为 **64 个 Vreg × 8 个子通道（sublanes）× 128 个通道（lanes）** 的 32 位字（Word）阵列。
- **Vreg（Chunk 块）**：单个 $8 \times 128$ 阵列构成 TPU 一切向量数据处理的原子基本单元。
- **字与元素**（Word & Element）：每个 32 位字可容纳一个或多个相同数据类型的元素（例如 1 个 `fp32`、2 个 `bf16` 或 4 个 `int8`）。
- **通道与子通道**（Lanes & Sublanes）：每个 Vreg 内的 **128 条垂直通道与 8 条水平子通道**与 VPU 的物理计算网格一一对应。
- **逻辑行**（Logical Rows）：尽管物理上只有 8 条子通道，但将多个低精度元素打包进同一个 32 位字后，可成倍增加单个 Vreg 的有效逻辑行数。

### Slide 26 · 压缩打包（Compressed Packing）与动态行扩展

![Slide 26：32 位字内 2xB16 压缩打包与 16 逻辑行动态扩展示意](/assets/slides/lec10-jax-xla-tpu/slide-26.jpg)

**压缩打包**（Compressed Packing）

- 将来自相邻子通道的数据元素按顺序紧凑塞入单个 32 位字（Word）中，以提高寄存器与访存数据密度。

**动态行扩展**（Dynamic Row Scaling）

- 在该打包格式下，向量指令将视单个 Vreg 拥有更多逻辑行，总逻辑行数等于 $8 \times (\text{每 32 位字包含的元素数})$。
- **右侧图示解析**：以 `Word - V{2xB16}`（每 32 位字打包 2 个 16 位元素 `E[0]` 与 `E[1]`）为例，单个 `Vreg_0` 的 8 个物理子通道 `S[0]`–`S[7]` 扩展映射为 16 个逻辑行 `R[0]`–`R[15]`，其中每个子通道 `S[k]` 的第 `L[j]` 通道字内依次存放 `A[2k, j]` 与 `A[2k+1, j]`（共覆盖 $16 \times 128$ 个 16 位元素）。

### Slide 27 · VPU：二维 SIMD 向量架构

![Slide 27：VPU 二维 SIMD 网格、4-ALU 并发指令块与峰值算力计算](/assets/slides/lec10-jax-xla-tpu/slide-27.jpg)

- **二维 SIMD 网格执行**（2D SIMD Grid Execution）
  - VPU 以 $8 \times 128$ 的 **1,024 个计算站点（sites）** 构成二维网格，全部站点以锁步（lock-step）方式执行同一条指令，提供极高的并行吞吐。
- **四 ALU 倍增器**（The 4-ALU Multiplier）
  - 每个站点内置 **4 个独立浮点 ALU**，允许 TPU 在单个周期内同时发射 4 条不同向量运算（如 `vadd` / `vsub` / `vmul` / `vmax`），合计单周期可执行 **4,096 次 f32 运算**。
- **原子数据处理**（Atomic Data Processing）
  - 所有向量指令均以 VREG（$8 \times 128$ 的 32 位字阵列，即 Chunk）作为输入与输出的基本数据流单位。
- **通信约束**（Communication Constraints）
  - 同一通道内的 8 个子通道之间可通过旋转（rotates）与置换（permutations）直接交换数据；但若需跨越不同通道（lanes）搬运数据，则必须借助跨通道单元 **XLU**。

**单时钟周期四 ALU 并发执行示例**：

```text
{ # In one clock cycle, the VPU can execute a block of instructions like this
  v2  = vadd.8x128.f32 v0, v1   // ALU 0: Adds VREG 0 and 1, stores in VREG 2
  v5  = vsub.8x128.f32 v3, v4   // ALU 1: Subtracts VREG 4 from 3, stores in VREG 5
  v8  = vmul.8x128.f32 v6, v7   // ALU 2: Multiplies VREG 6 and 7, stores in VREG 8
  v11 = vmax.8x128.f32 v9, v10  // ALU 3: Finds max of VREG 9 and 10, stores in VREG 11
}
```

**VPU 峰值算力计算**：

$$\text{VPU Peak FLOPs} = 1024\text{ sites} \times 4\text{ ALUs} \times 2\text{ FLOPs/cycle} \times 2.2\text{ GHz} = 18.0\text{ TFLOPs}$$

### Slide 28 · 向量寄存器归约：`xlane` 与 `slane` 对比

![Slide 28：VslaneSumF32 纵向子通道归约与 VxlaneSumF32 横向跨通道归约对比图](/assets/slides/lec10-jax-xla-tpu/slide-28.jpg)

- **子通道归约**（Sublane Reduction, `slane`）：在单个通道内沿纵向聚合全部 8 个子通道的数值，将结果（例如全 1 输入之和 `8.0f`）写入第 0 号子通道，其余 7 个子通道保留为无效值（图中标为 `X`，即 `"garbage"`）。
- **跨通道归约**（Cross-Lane Reduction, `xlane`）：在单个子通道内沿横向聚合全部 128 个通道的数值，在整条 SIMD 宽度上产出一致的归约和（例如 `128.0f`）。
- **Softmax 中的应用**（Softmax Utility）：在 LLO 执行流水线中组合使用这两种原语，以高效完成按行归约操作——例如在向量寄存器上求每行最大值或计算指数和。
- **右侧图示解读**：输入为一个全 `1` 的 $8 \times 128$ 向量寄存器。向右经 `VxlaneSumF32` 归约后，每行 128 个位置全部变为 `128`；向下经 `VslaneSumF32` 归约后，仅首行 128 个位置变为 `8`，下方 7 行均为 `X`。

### Slide 29 · 跨通道单元（XLU）

![Slide 29：XLU 跨通道单元功能特性及 TensorCore 内双 XLU 拓扑图](/assets/slides/lec10-jax-xla-tpu/slide-29.jpg)

- **跨通道通信**（Lane Communication）：专为 TPU 128 条并行 SIMD 通道之间的数据搬运而设的硬件单元，补齐了标准 VPU 无法直接跨通道通信的短板。
- **水平归约**（Horizontal Reductions）：内置归约器（Reducer Unit, RU），通过二叉树折叠（binary tree folding）跨 128 通道高效求取单个 `Max`、`Min` 或 `Sum`。
- **数据重排**（Data Reshaping）：无需占用 MXU 即可硬件加速矩阵转置（$N \times M \to M \times N$）与通道置换（Permutations）。
- **高速广播**（High-Speed Broadcasts）：内置 $128 \times 128$ 交叉开关（crossbar），可将某一通道的标量值瞬间「喷射」广播至其余全部通道。
- **TPU Ironwood 双 XLU 配置**（TPU Ironwood Dual Units）：右侧 `TensorCore` 框图显示 `VPU + Vmem` 左右两侧对称连接两颗 `XLU` 与两颗 `MXU`（上方由 `TCS` 控制），在指令轨迹中分别标识为 **XLU 0** 与 **XLU 1**。

### Slide 30 · 矩阵乘法单元（MXU）架构原理

![Slide 30：MXU 256×256 脉动阵列架构与 3×3 权重静止数据流示意](/assets/slides/lec10-jax-xla-tpu/slide-30.jpg)

- **阵列规模**（Grid Scale）：由 **$256 \times 256$** 二维处理单元（PE）网格组成，总计 **65,536 个乘加器（MAC）**。
- **计算精度**（Precision）：输入以 **bfloat16** 格式送入，所有部分和累加均在 **FP32** 下完成，兼顾高吞吐与数值稳定性。
- **物理互连**（Physical Connectivity）：中间结果通过超短片上导线直接在相邻 MAC 单元间传递，彻底省去往返内存的高昂能耗开销。
- **权重静止流**（Weight-Stationary Flow）：矩阵 $B$（图示中为 $W$）的权重预先驻留加载于网格各 PE 中；激活值（$A$ / 图示中为 $X$）按对角线交错排布（staggered diagonal pattern），**自顶向下垂直流入**阵列。
- **水平累加**（Horizontal Accumulation）：部分和**沿行方向自左向右水平流动**，途经每个 PE 时完成乘加累加，最终从右侧流出。
- **极致数据复用**（Massive Data Reuse）：每个激活值被复用 256 次，每条部分和路径累计完成 256 次乘加运算，从而最大化计算访存比与硬件能效。
- **右侧图示**：以 $3 \times 3$ 脉动阵列（权重 $W$ 为 $3 \times 3$ 矩阵）为例，上方输入元素按斜阶梯排列（左列 $X_{11}, X_{21}, X_{31}$，中列延迟 1 拍 $X_{12}, X_{22}, X_{32}$，右列延迟 2 拍 $X_{13}, X_{23}, X_{33}$），底部箭头指示水平向右的 `accumulation` 累加方向。

### Slide 31 · 脉动阵列演示（初始态）：计算 $y = Wx$

![Slide 31：3×3 脉动阵列计算 y = Wx 的初始状态（周期 0）](/assets/slides/lec10-jax-xla-tpu/slide-31.jpg)

本页开启 9 页连续动画序列（Slides 31–39），逐周期演示在 **$3 \times 3$ 脉动阵列**上计算 $y = Wx$（其中权重 $W$ 为 $3 \times 3$ 矩阵，输入批次大小 $\text{Batch-size}(x) = 3$）的完整执行过程。

- **当前状态（初始态，周期 0）**：
  - 9 个权重元素 $W_{11} \dots W_{33}$ 已预先驻留于 MXU 的 $3 \times 3$ 单元中。
  - 输入矩阵 $X$ 的 3 个样本列向量已在阵列上方完成对角错位对齐，最底端先锋元素 $X_{11}$ 即将进入左上角单元 $W_{11}$。
  - 尚无输出产生。

### Slide 32 · 脉动阵列演示（周期 1）：首个元素进入阵列

![Slide 32：3×3 脉动阵列周期 1——X11 进入 W11 单元](/assets/slides/lec10-jax-xla-tpu/slide-32.jpg)

- **活跃单元（1 个）**：
  - 位置 $(1, 1)$：首个激活值 $X_{11}$ 进入左上角 PE，与驻留权重 $W_{11}$ 相乘，产生部分和 $W_{11}X_{11}$。
- **阵列状态**：其余 8 个 PE 仍处于空闲等待状态；上方输入队列整体下移一格，$X_{21}$ 与 $X_{12}$ 就绪等待下一拍进入。

### Slide 33 · 脉动阵列演示（周期 2）：激活向下与部分和向右传播

![Slide 33：3×3 脉动阵列周期 2——部分和右传与激活下传](/assets/slides/lec10-jax-xla-tpu/slide-33.jpg)

- **活跃单元（3 个）**：
  - 位置 $(1, 1)$：接收新输入 $X_{21}$，计算 $W_{11}X_{21}$。
  - 位置 $(1, 2)$（黄色高亮）：接收左侧传来的部分和 $W_{11}X_{11}$ 与上方落入的 $X_{12}$，累加得到 $W_{12}X_{12} + W_{11}X_{11}$。
  - 位置 $(2, 1)$：接收上方传下的 $X_{11}$，与 $W_{21}$ 相乘得到 $W_{21}X_{11}$。
- **计算前沿**：激活波前沿斜对角线向右下扩展。

### Slide 34 · 脉动阵列演示（周期 3）：首行完成首轮乘加推进

![Slide 34：3×3 脉动阵列周期 3——6 个 PE 并发计算](/assets/slides/lec10-jax-xla-tpu/slide-34.jpg)

- **活跃单元（6 个）**：
  - 第 1 行：$(1, 1)$ 计算 $W_{11}X_{31}$；$(1, 2)$ 累加 $W_{12}X_{22} + W_{11}X_{21}$；$(1, 3)$ 累加 $W_{13}X_{13} + (W_{12}X_{12} + W_{11}X_{11})$。
  - 第 2 行：$(2, 1)$ 计算 $W_{21}X_{21}$；$(2, 2)$ 累加 $W_{22}X_{12} + W_{21}X_{11}$。
  - 第 3 行：$(3, 1)$ 计算 $W_{31}X_{11}$。
- 此时首行右侧单元 $(1, 3)$ 即将完成第一个完整点积结果的输出。

### Slide 35 · 脉动阵列演示（周期 4）：首个完整输出 $Y_{11}$ 流出

![Slide 35：3×3 脉动阵列周期 4——Y11 流出阵列](/assets/slides/lec10-jax-xla-tpu/slide-35.jpg)

- **新流出输出**：第 1 行右端正式吐出首个完整结果：
  $$Y_{11} = W_{11}X_{11} + W_{12}X_{12} + W_{13}X_{13}$$
- **阵列内活跃单元（7 个）**：
  - 第 1 行：$(1, 1)$ 已完成全部 3 个样本的左列输入并转为空闲；$(1, 2)$ 计算 $W_{12}X_{32} + W_{11}X_{31}$；$(1, 3)$ 计算 $W_{13}X_{23} + \dots$
  - 第 2 行：$(2, 1)$ 计算 $W_{21}X_{31}$；$(2, 2)$ 计算 $W_{22}X_{22} + W_{21}X_{21}$；$(2, 3)$ 计算 $W_{23}X_{13} + \dots$
  - 第 3 行：$(3, 1)$ 计算 $W_{31}X_{21}$；$(3, 2)$ 计算 $W_{32}X_{12} + W_{31}X_{11}$。
- 上方仅剩最后一个输入元素 $X_{33}$ 即将进入第 3 列。

### Slide 36 · 脉动阵列演示（周期 5）：输出 $Y_{21}$ 与 $Y_{12}$ 流出

![Slide 36：3×3 脉动阵列周期 5——Y21 与 Y12 同步流出](/assets/slides/lec10-jax-xla-tpu/slide-36.jpg)

- **新流出输出（2 个）**：
  - 第 1 行流出：$Y_{21} = W_{11}X_{21} + W_{12}X_{22} + W_{13}X_{23}$
  - 第 2 行流出：$Y_{12} = W_{21}X_{11} + W_{22}X_{12} + W_{23}X_{13}$
- **阵列内活跃单元（6 个）**：所有输入均已进入阵列，进入排空前半段。
  - $(1, 3)$ 计算 $W_{13}X_{33} + \dots$；$(2, 2)$ 计算 $W_{22}X_{32} + W_{21}X_{31}$；$(2, 3)$ 计算 $W_{23}X_{23} + \dots$；$(3, 1)$ 计算 $W_{31}X_{31}$；$(3, 2)$ 计算 $W_{32}X_{22} + W_{31}X_{21}$；$(3, 3)$ 计算 $W_{33}X_{13} + \dots$

### Slide 37 · 脉动阵列演示（周期 6）：输出 $Y_{31}$、$Y_{22}$ 与 $Y_{13}$ 流出

![Slide 37：3×3 脉动阵列周期 6——Y31、Y22、Y13 三路齐出](/assets/slides/lec10-jax-xla-tpu/slide-37.jpg)

- **新流出输出（3 个，达到峰值输出并行度）**：
  - 第 1 行流出：$Y_{31} = W_{11}X_{31} + W_{12}X_{32} + W_{13}X_{33}$
  - 第 2 行流出：$Y_{22} = W_{21}X_{21} + W_{22}X_{22} + W_{23}X_{23}$
  - 第 3 行流出：$Y_{13} = W_{31}X_{11} + W_{32}X_{12} + W_{33}X_{13}$
- **阵列内剩余活跃单元（3 个）**：
  - $(2, 3)$ 计算 $W_{23}X_{33} + \dots$；$(3, 2)$ 计算 $W_{32}X_{32} + W_{31}X_{31}$；$(3, 3)$ 计算 $W_{33}X_{23} + \dots$

### Slide 38 · 脉动阵列演示（周期 7）：排空阶段，输出 $Y_{32}$ 与 $Y_{23}$

![Slide 38：3×3 脉动阵列周期 7——Y32 与 Y23 流出](/assets/slides/lec10-jax-xla-tpu/slide-38.jpg)

- **新流出输出（2 个）**：
  - 第 2 行流出：$Y_{32} = W_{21}X_{31} + W_{22}X_{32} + W_{23}X_{33}$
  - 第 3 行流出：$Y_{23} = W_{31}X_{21} + W_{32}X_{22} + W_{33}X_{23}$
- **阵列内最后活跃单元（1 个）**：仅剩右下角 $(3, 3)$ 执行最后的累加 $W_{33}X_{33} + \dots$。（注：本页及下一页原图上方绿色框中 $Y_{31}$ 的右侧公式因复制笔误印成了 $W_{11}X_{11}+W_{12}X_{12}+W_{13}X_{13}$，正确表达式见 Slide 37 中的 $W_{11}X_{31}+W_{12}X_{32}+W_{13}X_{33}$。）

### Slide 39 · 脉动阵列演示（周期 8）：最终输出 $Y_{33}$ 完成排空

![Slide 39：3×3 脉动阵列周期 8——最终结果 Y33 流出，阵列全部排空](/assets/slides/lec10-jax-xla-tpu/slide-39.jpg)

- **最终流出输出**：第 3 行右端输出最后一个矩阵元素：
  $$Y_{33} = W_{31}X_{31} + W_{32}X_{32} + W_{33}X_{33}$$
- **阵列状态**：全部 9 个 PE 归于空闲，9 个输出元素 $Y_{11} \dots Y_{33}$ 全部计算完成。对于 $N = 3$ 的方阵，整个矩阵乘恰好耗时 $3N - 1 = 8$ 个时钟周期（对应 Slides 32–39）。

### Slide 40 · MXU 延迟模型：$3N - 1$ 周期推导

![Slide 40：MXU 脉动阵列 3N - 1 周期填充与排空延迟分析](/assets/slides/lec10-jax-xla-tpu/slide-40.jpg)

对于 $N \times N$ 规模的脉动阵列，完成一次稠密方阵乘法所需的时钟周期数精确为 **$3N - 1$ 个周期**。

- **填充阶段**（The "Fill" Phase）：首个激活值从阵列左上角进入并传遍至右下角需要 $N$ 个周期（对角错位加阵列传播共需将流水线完全「预热」填满）。
- **排空阶段**（The "Drain" Phase）：当最后一个激活值进入首行后，仍需继续向下穿透剩余各行以完成最终累加。在经过优化的 TPU MXU 中，各个输出元素一旦计算完成便立即流式吐出，无需等待整批全部结束。

### Slide 41 · TensorCore 指令执行流

![Slide 41：TensorCore 从 Core Sequencer、VIF 到 VPU、MXU、XLU 的指令执行流](/assets/slides/lec10-jax-xla-tpu/slide-41.jpg)

图示呈现了 TPU TensorCore 内部的标量-向量解耦控制流与数据馈送路径：

1. **核心定序器**（Core Sequencer）：所有标量指令均由 Core Sequencer 完整执行。
2. **向量指令先进先出队列**（VIF, Vector Instruction FIFO）：标量指令完成后，生成的向量指令被推入 VIF 队列排队等待发射。
3. **128 通道锁步向量执行**（VPU）：向量指令由 VPU 全部 **128 条通道以锁步方式并行执行**（图中示意仅画出 64 条通道）。每条通道含 **8 条子通道**，因此 VPU 每周期可处理 $128 \times 8 = 1024$ 路基本 FPU 站点运算（配合每站点 4 ALU 即达 4,096 ops/cycle）。
4. **矩阵与跨通道单元馈送**：**MXU 与 XLU 均由 VPU 直接馈送数据**并接收回传结果，形成以 VPU/VRF 为枢纽的计算闭环。

## XLA 编译流水线与 Attention 算子融合优化（Slides 42–68）

### Slide 42 · 章节导引：XLA Compilation

![Slide 42：XLA Compilation 章节封面](/assets/slides/lec10-jax-xla-tpu/slide-42.jpg)

本节进入全讲第三部分——**XLA Compilation**（XLA 编译器深度剖析），以标准单头简化 Attention 核函数为贯穿案例，从高层 Python 代码一直追踪到 XProf 性能剖析、Jaxpr、StableHLO、HLO 优化遍与三大融合核函数。

### Slide 43 · 基础 Attention 实现与 XProf 执行时间线

![Slide 43：简化版 Attention 的 JAX 代码实现与 TPU XProf 执行时间线](/assets/slides/lec10-jax-xla-tpu/slide-43.jpg)

**输入构造与 JIT 触发**（左框代码）：

```python
# Create inputs
key = jax.random.PRNGKey(0)
kq, kk, kv = jax.random.split(key, 3)

s, d = 1024, 512
q = jax.random.normal(kq, (s, d), dtype=jnp.float32)
k = jax.random.normal(kk, (s, d), dtype=jnp.float32)
v = jax.random.normal(kv, (s, d), dtype=jnp.float32)

# Boolean mask
mask = jnp.tril(jnp.ones((s, s), dtype=jnp.bool_))

# JIT and execute
apply_attn = jax.jit(attention)
output = apply_attn(mask, q, k, v)
```

**简化版因果注意力实现**（右框代码）：

```python
import jax
import jax.numpy as jnp

# Simplified Attention
def attention(mask, q, k, v, mask_val=-1e38):

    # Q @ K^T
    with jax.named_scope("attention_logits"):
        logits = jnp.einsum("sd,td->st", q, k)
        logits = jnp.where(mask, logits, mask_val)

    # Softmax
    with jax.named_scope("attention_softmax"):
        m = jnp.max(logits, axis=-1, keepdims=True)
        s = jnp.exp(logits - m)
        l = jnp.sum(s, axis=-1, keepdims=True)
        probs = s / l

    # S @ V
    with jax.named_scope("attention_output"):
        out = jnp.einsum("st,td->sd", probs, v)

    return out
```

**底部 XProf Trace 时间线解读**（设备 `/device:TPU:0`）：

- 整个 `jit_attention` 在一次前置 `copy`（掩码布局转换）之后，核心计算仅耗时 **7.411 μs**。
- XLA 自动将全部操作融合为 3 个核心算子与 1 个异步等待节点，依次排布于时间线上：
  1. `fusion.5`（对应 `attention_logits` / `sd,td->st` / `dot_general`）；
  2. `fusion.2`（对应 `attention_softmax` / `reduce_sum`）；
  3. `copy-done.1`（等待异步 DMA 将 $V$ 搬入 VMEM）；
  4. `fusion`（对应 `attention_output` / `st,td->sd` / `dot_general`）。

### Slide 44 · 融合算子剖析 1：Attention Logits Fusion（`%fusion.5`）

![Slide 44：Attention Logits Fusion（%fusion.5）HLO 图、性能剖析与硬件利用率时间线](/assets/slides/lec10-jax-xla-tpu/slide-44.jpg)

**XLA 融合调用表达式**：

```text
%fusion.5 = (f32[1024]{0:T(1024)S(1)}, f32[1024,1024]{0,1:T(8,128)S(1)})
  fusion(pred[1024,1024]{0,1:T(8,128)(4,1)S(1)} %copy,
         f32[1024,512]{1,0:T(8,128)S(1)} %copy-done,
         f32[1024,512]{1,0:T(8,128)} %k.1),
  kind=kOutput, calls=%fused_computation.7
```

**内部融合计算体**（`fused_computation.7`）：依次接收参数 `param_0.20`（掩码）、`param_1.22`（$Q$）、`param_2.14`（$K$），经内层 `bitcast` 融合后调用 `convolution.3.clone.1`（`dim_labels=bf_oi->bf`）在 MXU 上完成 $QK^T$，紧接着广播 `-1e+38` 并通过 `select_n.2.clone.1` 施加因果掩码，再以 `-inf` 为初值执行 `reduce_max.0`（沿维度 1 归约），最后以元组形式同时输出 1D 行最大值 `f32[1024]` 与 2D 掩码后 logits `f32[1024,1024]`（均驻留于片上 VMEM 空间 `S(1)`）。

**XProf 实测性能指标与单 TensorCore 硬件天花板**：

| 性能指标 | `%fusion.5` 实测值 | 单 TensorCore 峰值上限 | 利用率 |
| :--- | :--- | :--- | :--- |
| 平均耗时（Total Time Avg） | **3.04 μs** | — | — |
| 算力速率（FLOP rate / bf16 normalized） | **354.22 TFLOP/s** | 1,028.75 TFLOP/s | **34.43%** |
| HBM 带宽（per core） | **690.49 GB/s** | 3,433 GiB/s | **18.73%** |
| 片上 VMEM 读带宽（per core） | **1.04 TB/s** | 27,180 GiB/s | **3.55%** |
| 片上 VMEM 写带宽（per core） | **1.38 TB/s** | 19,932 GiB/s | **6.46%** |

**底部硬件利用率轨迹**：显示在 `%fusion.5` 执行期间，`MXU`（红色长条）高度持续饱和，同时 `XLU`（橙色）、`Vector ALU`（蓝色）与 `Vector EUP`（黄绿色）协同运行掩码选择与最大值归约，`Load/Store` 负责流水线数据存取。

### Slide 45 · 融合算子剖析 2：Softmax Fusion（`%fusion.2`）

![Slide 45：Softmax Fusion（%fusion.2）HLO 图、性能剖析与 VPU 利用率时间线](/assets/slides/lec10-jax-xla-tpu/slide-45.jpg)

**XLA 融合调用表达式**：

```text
%fusion.2 = f32[1024]{0:T(1024)S(1)}
  fusion(f32[1024,1024]{0,1:T(8,128)S(1)} %get-tuple-element.1,
         f32[1024]{0:T(1024)S(1)} %get-tuple-element),
  kind=kLoop, calls=%fused_computation.3
```

**内部融合计算体**（`fused_computation.3`）：读取 `%fusion.5` 输出元组中的掩码后 logits（`param_0.17`）与行最大值向量（`param_1.19`），将最大值沿维度 0 广播（`sub.14`），执行逐元素减法 `sub.9` 与指数运算 `exp.6`，最后以 `0` 为初值沿维度 1 执行求和归约 `reduce_sum.0`，仅输出 `f32[1024]` 的 Softmax 分母向量（存放于 `S(1)` VMEM）。

**XProf 实测性能指标**：

- **平均耗时**：**636.25 ns**
- **FLOP 速率**：**3.29 TFLOP/s**（FLOPS 利用率仅 **0.32%**）
- **HBM 带宽**：**0.00 B/s**（全流程完全在片上 VMEM/VREG 内完成，零 HBM 访问！）
- **片上读带宽**：**6.60 TB/s**（利用率 **22.61%**）
- **片上写带宽**：**6.44 GB/s**（利用率 **0.03%**，因仅写回 4 KB 的 1D 求和向量）

**底部硬件利用率轨迹**（红框）：`MXU` 与 `XLU` 完全空闲，工作负载全部由 `Vector ALU`（减法/加法）与 `Vector EUP`（扩展超越函数单元，执行指数运算）密集承担。

### Slide 46 · 融合算子剖析 3：Attention Output Fusion（`%fusion`）

![Slide 46：Attention Output Fusion（%fusion）重计算 HLO 图、性能指标与硬件利用率轨迹](/assets/slides/lec10-jax-xla-tpu/slide-46.jpg)

**左侧 HLO 图结构剖析**：外层为输出融合 `fusion`（`kind=kOutput`），包含四个输入：

- `Parameter 0`：$V$ 矩阵 `f32[1024,512]{1,0:T(8,128)S(1)}`（经 `fusion.7` 内 `bitcast.1` 送入 `convolution.2` 右操作数）。
- `Parameter 1`：来自 `fusion.5` 的掩码后 logits `f32[1024,1024]{0,1:T(8,128)S(1)}`。
- `Parameter 2`：来自 `fusion.2` 的 1D 指数和向量 `f32[1024]`。
- `Parameter 3`：来自 `fusion.5` 的 1D 行最大值向量 `f32[1024]`。
- **内嵌重计算循环融合**（`fusion.1`, `kind=kLoop`）：现场广播行最大值（`sub.13`）→ 相减（`sub.3`）→ 重算指数（`exp.4`）→ 广播指数和（`div.9`）→ 归一化除法（`div.1`），随后将得到的注意力权重直接流式喂入 `convolution.2`（`dim_labels=bf_io->bf`）与 $V$ 相乘，输出最终上下文矩阵 `f32[1024,512]{1,0:T(8,128)}`。

**XProf 实测性能指标**：

- **平均耗时**：**2.91 μs**
- **FLOP 速率**：**370.17 TFLOP/s**（FLOPS 利用率 **35.98%**）
- **HBM 带宽**：**721.57 GB/s**（利用率 **19.58%**）
- **片上读带宽**：**2.17 TB/s**（利用率 **7.43%**）

**底部硬件利用率轨迹**：`Vector ALU`、`Vector EUP` 与 `XLU` 先行启动重计算 Softmax 概率分块，随即与高度饱和的 `MXU`（红色长条）完全流水线重叠执行最终加权投影。

### Slide 47 · JAX 到 TPU 的端到端编译流水线与成本分析

![Slide 47：JAX 到 TPU 的三阶段编译流水线、调试 API 与 cost_analysis 输出](/assets/slides/lec10-jax-xla-tpu/slide-47.jpg)

**三级编译降级流水线**：

- `Python/JAX (Tracing)` → `JAX Expression`（Jaxpr）→ `Stable HLO`
- `Stable HLO` → `HLO` → `HLO Optimized`
- `HLO Optimized` → `LLO`（TPU 专用中间表示）→ `VLIW`（超长指令字机器码）

**开发者逐层检视中间表示的 API**：

```python
# 1. 查看追踪生成的 Jaxpr
attn_jaxpr = jax.make_jaxpr(attention)(mask, q, k, v)
print(attn_jaxpr)

# 2. 查看降级后的 StableHLO
attn_lowered = jax.jit(attention).lower(mask, q, k, v)
print(attn_lowered.as_text())

# 3. 查看未优化的 HLO
hlo = attn_lowered.compiler_ir('hlo')
print(hlo.as_hlo_text())

# 4. 查看编译优化后的 HLO
optimized_hlo = attn_lowered.compile()
print(optimized_hlo.as_text())
```

**编译期成本分析输出**（`attn_compiled.cost_analysis()`）：

```python
{
  'bytes accessed': 40923200.0,
  'transcendentals': 2097152.0,
  'bytes accessed0{}': 12582976.0,
  'bytes accessed2{}': 2101248.0,
  'utilization0{}': 10.0,
  'utilization1{}': 3.0,
  'optimal_seconds': 1.110233279177919e-05,
  'bytes accessedout{}': 19939328.0,
  'bytes accessedout{0}': 4096.0,
  'bytes accessed1{}': 6295552.0,
  'utilization2{}': 2.0,
  'bytes accessedout{1}': 4194304.0,
  'flops': 2153773056.0,
  'bytes accessed3{}': 4096.0,
  'utilization3{}': 1.0
}
```

右侧同步附有前述 `attention(mask, q, k, v, mask_val=-1e38)` 源码，便于对照 `transcendentals = 2,097,152`（即两次 $1024 \times 1024$ 指数运算，印证了 Softmax 重计算！）与总 `flops ≈ 2.154 GFLOPs`。

### Slide 48 · JAX 追踪（Tracing）：捕获计算图

![Slide 48：JAX Tracing 抽象执行、Jaxpr 记录与副作用隔离机制](/assets/slides/lec10-jax-xla-tpu/slide-48.jpg)

- **抽象执行**（Abstract Execution）：追踪阶段不执行任何真实数学运算或数据处理；JAX 使用「抽象」追踪器对象（Tracer Objects，仅携带形状与数据类型）替代真实数组来运行 Python 代码。
- **记录操作流**（Recording the Flow）：每一个原语操作及其产生的中间变量都会被顺序记录下来，形成 **JAXpr**（JAX expression）。
- **计算图重建**（Graph Reconstruction）：记录的指令序列用于重建完整的操作计算图（Operation Graph），供后续 XLA 编译器优化并降级至目标硬件。
- **副作用隔离**（Side-Effect Isolation）：纯 Python 副作用——例如 `print()` 打印或列表 `append` 操作——仅在首次追踪时执行一次，并被**排除**在最终编译生成的计算图之外。

### Slide 49 · 从 Python/JAX 追踪到 JAX 表达式（Jaxpr）

![Slide 49：Attention 函数经 jax.make_jaxpr 追踪生成的完整 Jaxpr 表达式](/assets/slides/lec10-jax-xla-tpu/slide-49.jpg)

调用 `attn_jaxpr = jax.make_jaxpr(attention)(mask, q, k, v)` 后，左侧 Python 源码被完整追踪转换为右侧函数式、静态类型的 `Jaxpr`：

```text
{ lambda ; a:bool[1024,1024] b:f32[1024,512] c:f32[1024,512] d:f32[1024,512]. let
    e:f32[1024,1024] = dot_general[
      dimension_numbers=(([1], [1]), ([], []))
      preferred_element_type=float32
    ] b c
    f:f32[1024,1024] = jit[
      name=_where
      jaxpr={ lambda ; a:bool[1024,1024] e:f32[1024,1024] g:f32[]. let
          h:f32[] = convert_element_type[new_dtype=float32 weak_type=False] g
          i:f32[1024,1024] = broadcast_in_dim[
            broadcast_dimensions=()
            shape=(1024, 1024)
            sharding=None
          ] h
          f:f32[1024,1024] = select_n a i e
        in (f,) }
    ] a e -1e+38:f32[]
    j:f32[1024] = reduce_max[axes=(1,)] f
    k:f32[1024,1] = broadcast_in_dim[
      broadcast_dimensions=(0,)
      shape=(1024, 1)
      sharding=None
    ] j
    l:f32[1024,1024] = sub f k
    m:f32[1024,1024] = exp l
    n:f32[1024] = reduce_sum[axes=(1,) out_sharding=None] m
    o:f32[1024,1] = broadcast_in_dim[
      broadcast_dimensions=(0,)
      shape=(1024, 1)
      sharding=None
    ] n
    p:f32[1024,1024] = div m o
    q:f32[1024,512] = dot_general[
      dimension_numbers=(([1], [0]), ([], []))
      preferred_element_type=float32
    ] p d
  in (q,) }
```

### Slide 50 · JAX 降级（Lowering）与原语注册机制

![Slide 50：Jaxpr 框架中间表示与原语变换/StableHLO 降级注册源码](/assets/slides/lec10-jax-xla-tpu/slide-50.jpg)

**JAX 中间表示**（The JAX Intermediate Representation, Jaxpr）

- JAX 通过追踪 Python 函数生成 **Jaxpr**（JAX 表达式）。
- Jaxpr 是 JAX 的内部 IR，以函数式形式表达各类 JAX 原语操作（如 `add_p`）。
- **为何需要框架层 IR？** 它为 `grad`、`vmap` 等核心 JAX 变换提供稳定的操作目标——这些变换全部直接定义并作用于 Jaxpr 之上。

**变换与降级注册**（Transformation & Registration）

- 每个 JAX 原语都需要为以下两类能力注册专用处理函数：
  - **StableHLO 降级**（StableHLO Lowering）：将原语翻译为硬件无关的 StableHLO IR。
  - **函数变换规则**（Transformations）：定义该原语在 `grad`（自动微分）与 `vmap`（批向量化）下的行为逻辑。

**源码参考**（[jax/_src/lax/lax.py](https://github.com/jax-ml/jax/blob/main/jax/_src/lax/lax.py)）：

```python
# Defining the primitive as a functional JAX operation
add_p: Primitive = naryop(input_dtype, [_num, _num], 'add',
                          unreduced_rule=_add_unreduced_rule)

# Registering transformation rules (grad/vmap)
ad.primitive_jvps[add_p] = _add_jvp
ad.primitive_transposes[add_p] = _add_transpose

# Registering the hardware lowering to StableHLO
mlir.register_lowering(add_p, partial(_nary_lower_hlo, hlo.add))
```

### Slide 51 · 为什么需要 StableHLO？

![Slide 51：StableHLO 解耦多框架与多硬件架构示意图](/assets/slides/lec10-jax-xla-tpu/slide-51.jpg)

右上角架构图展示了 **OpenXLA / StableHLO** 作为中枢层，左侧汇集 `TensorFlow`、`JAX`、`PyTorch`，右侧统一面向 `CPU`、`GPU`、`xPU`：

- **将机器学习框架与硬件彻底解耦**（Decouples machine learning frameworks from hardware）：
  - 通过隔离上层框架与底层硬件直接适配，一举解决 $N \times M$ 组合爆炸难题（将 $N \times M$ 缩减为 $N + M$）。
- **多框架统一降级至 StableHLO**（Multiple ML frameworks lower to StableHLO）：
  - 支持 JAX、TensorFlow 与 PyTorch 等主流框架。
- **硬件无关性**（StableHLO is hardware agnostic）：
  - 拥有正式的语言规范（spec）与序列化格式（serialization format）。
  - 由 XLA 编译器统一编译至 CPU、TPU、GPU 等目标硬件。
- **向后兼容性**（Backward Compatibility）：
  - 提供持久稳定的「版本契约」，确保今天导出的模型在未来编译器持续升级后仍能可靠运行。

### Slide 52 · 从 JAX 表达式到 StableHLO IR

![Slide 52：Attention 降级生成的完整 StableHLO MLIR 代码](/assets/slides/lec10-jax-xla-tpu/slide-52.jpg)

由 Jaxpr 降级生成的完整 `StableHLO` 模块（含主函数 `@main` 与私有子函数 `@_where`）：

```mlir
module @jit_attention attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(
      %arg0: tensor<1024x1024xi1>,
      %arg1: tensor<1024x512xf32>,
      %arg2: tensor<1024x512xf32>,
      %arg3: tensor<1024x512xf32>) -> (tensor<1024x512xf32> {jax.result_info = "result"}) {
    %0 = stablehlo.dot_general %arg1, %arg2, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] :
         (tensor<1024x512xf32>, tensor<1024x512xf32>) -> tensor<1024x1024xf32>
    %cst = stablehlo.constant dense<-9.99999968E+37> : tensor<f32>
    %1 = call @_where(%arg0, %0, %cst) :
         (tensor<1024x1024xi1>, tensor<1024x1024xf32>, tensor<f32>) -> tensor<1024x1024xf32>
    %cst_0 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %2 = stablehlo.reduce(%1 init: %cst_0) applies stablehlo.maximum across dimensions = [1] :
         (tensor<1024x1024xf32>, tensor<f32>) -> tensor<1024xf32>
    %3 = stablehlo.broadcast_in_dim %2, dims = [0] : (tensor<1024xf32>) -> tensor<1024x1xf32>
    %4 = stablehlo.broadcast_in_dim %3, dims = [0, 1] : (tensor<1024x1xf32>) -> tensor<1024x1024xf32>
    %5 = stablehlo.subtract %1, %4 : tensor<1024x1024xf32>
    %6 = stablehlo.exponential %5 : tensor<1024x1024xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %7 = stablehlo.reduce(%6 init: %cst_1) applies stablehlo.add across dimensions = [1] :
         (tensor<1024x1024xf32>, tensor<f32>) -> tensor<1024xf32>
    %8 = stablehlo.broadcast_in_dim %7, dims = [0] : (tensor<1024xf32>) -> tensor<1024x1xf32>
    %9 = stablehlo.broadcast_in_dim %8, dims = [0, 1] : (tensor<1024x1xf32>) -> tensor<1024x1024xf32>
    %10 = stablehlo.divide %6, %9 : tensor<1024x1024xf32>
    %11 = stablehlo.dot_general %10, %arg3, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] :
          (tensor<1024x1024xf32>, tensor<1024x512xf32>) -> tensor<1024x512xf32>
    return %11 : tensor<1024x512xf32>
  }

  func.func private @_where(
      %arg0: tensor<1024x1024xi1>,
      %arg1: tensor<1024x1024xf32>,
      %arg2: tensor<f32>) -> tensor<1024x1024xf32> {
    %0 = stablehlo.convert %arg2 : tensor<f32>
    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1024x1024xf32>
    %2 = stablehlo.select %arg0, %arg1, %1 : tensor<1024x1024xi1>, tensor<1024x1024xf32>
    return %2 : tensor<1024x1024xf32>
  }
}
```

### Slide 53 · HLO（高级优化器）设计特性

![Slide 53：XLA HLO 有向无环图与编译期静态形状设计特性](/assets/slides/lec10-jax-xla-tpu/slide-53.jpg)

- **XLA 的输入语言**（Input language for XLA）：
  - XLA 全称 **Accelerated Linear Algebra**（加速线性代数）。
- **计算操作的有向无环图**（DAG）：以节点表示算子、边表示数据依赖。
- **无隐式顺序与无递归**（No ordering or recursion）：所有计算完全通过显式数据依赖链接。
  - 绝大多数指令均为无副作用的纯函数操作。
  - 示例：计算 A、计算 B、再基于 A 和 B 计算 C 时，A 与 B 可按任意顺序或完全并行执行，只需在 C 之前完成即可。
- **编译期已知全部数组维度**（All array dimensions are known at compile time）：
  - 使得全局内存占用与缓冲区复用方案可在编译期静态确定。
  - 大幅简化底层机器码生成。
- **精简受限的操作码集合**（Limited opcodes）：
  - **逐元素运算**（Elementwise）：`Add`、`Multiply` 等。
  - **数组运算**（Array）：`Transpose`、`Dot` 等。
  - **集合通信**（Collectives）：`AllGather`、`ReduceScatter` 等。

### Slide 54 · 从 StableHLO 到 HLO IR

![Slide 54：由 StableHLO 转换得到的未优化 HloModule jit_attention 完整代码](/assets/slides/lec10-jax-xla-tpu/slide-54.jpg)

由 StableHLO 直接翻译得到的未优化 `HloModule jit_attention`（包含子计算 `_where.1`、归约子计算 `region_0.2` / `region_1.3` 与入口计算 `ENTRY main.4`）：

```text
HloModule jit_attention,
  entry_computation_layout={(pred[1024,1024]{1,0}, f32[1024,512]{1,0},
                             f32[1024,512]{1,0}, f32[1024,512]{1,0})->f32[1024,512]{1,0}}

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
  dot_general.2 = f32[1024,1024]{1,0} dot(q.1, k.1),
    lhs_contracting_dims={1}, rhs_contracting_dims={1}
  constant.5 = f32[] constant(-1e+38)
  jit__where_.1 = f32[1024,1024]{1,0} call(mask.1, dot_general.2, constant.5),
    to_apply=_where.1
  constant.4 = f32[] constant(-inf)
  reduce_max.7 = f32[1024]{0} reduce(jit__where_.1, constant.4),
    dimensions={1}, to_apply=region_0.2
  broadcast_in_dim.4 = f32[1024,1]{1,0} reshape(reduce_max.7)
  sub.4 = f32[1024,1]{1,0} broadcast(broadcast_in_dim.4), dimensions={0,1}
  sub.5 = f32[1024]{0} reshape(sub.4)
  sub.6 = f32[1024,1024]{1,0} broadcast(sub.5), dimensions={0}
  sub.7 = f32[1024,1024]{1,0} subtract(jit__where_.1, sub.6)
  exp.1 = f32[1024,1024]{1,0} exponential(sub.7)
  constant.3 = f32[] constant(0)
  reduce_sum.7 = f32[1024]{0} reduce(exp.1, constant.3),
    dimensions={1}, to_apply=region_1.3
  broadcast_in_dim.5 = f32[1024,1]{1,0} reshape(reduce_sum.7)
  div.4 = f32[1024,1]{1,0} broadcast(broadcast_in_dim.5), dimensions={0,1}
  div.5 = f32[1024]{0} reshape(div.4)
  div.6 = f32[1024,1024]{1,0} broadcast(div.5), dimensions={0}
  div.7 = f32[1024,1024]{1,0} divide(exp.1, div.6)
  v.1 = f32[1024,512]{1,0} parameter(3)
  ROOT dot_general.3 = f32[1024,512]{1,0} dot(div.7, v.1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
```

### Slide 55 · XLA 形状（Shape）、内存布局与分块（Tiling）

![Slide 55：XLA Shape 语法解剖与 f32(3,5) 线性内存分块排布示意](/assets/slides/lec10-jax-xla-tpu/slide-55.jpg)

- **形状基础**（Shape Basics）：每个数组由元素数据类型（Element Type）与固定维度（Dimensions）共同定义，在编译期预先确定以实现高效内存分配。
- **内存布局：从次维到主维**（Memory Layout, Minor-to-Major）：花括号中的维度顺序定义了物理存储中从变化最快（minor，相邻连续）到变化最慢（major）的排列次序。
- **硬件分块（缓存与寄存器效率）**（Tiling, Cache Efficiency）：
  - 将大数组划分为固定尺寸的小块（Tiles），以适配片上高速内存与寄存器几何形态。
  - XLA 先按块网格顺序遍历各个 Tile，再在每个 Tile 内部顺序排布元素。

**语法拆解示例**：`f32[1024,64]{1,0:T(128,8)}`

- `f32`：元素类型（Element Type）
- `[1024,64]`：逻辑维度（Dimensions）
- `{1,0}`：维度顺序（Dimension Order，1 为 minor 维度，即行主序）
- `T(128,8)`：分块尺寸（Tiling）

**具体排布示例**（右下角图）：`f32[3,5]{1,0:T(2,2)}` 将 $3 \times 5$ 矩阵划分为 $2 \times 3 = 6$ 个 $2 \times 2$ 分块（不足处用空白 padding 补齐），线性内存中的连续存放顺序为：

`(0,0), (0,1), (1,0), (1,1) | (0,2), (0,3), (1,2), (1,3) | (0,4), [pad], (1,4), [pad] | (2,0), (2,1), [pad], [pad] | (2,2), (2,3), [pad], [pad] | (2,4), [pad], [pad], [pad]`

### Slide 56 · XLA 编译器架构：前端与后端

![Slide 56：XLA 编译器前端（HLO 图变换）与后端（机器码生成）架构分工](/assets/slides/lec10-jax-xla-tpu/slide-56.jpg)

**前端：HLO 变换器**（The Frontend / HLO Transformer）

- **图优化**（Graph Optimization）：完全在 HLO 计算图上操作，将用户输入的原始 HLO 变换为就绪于代码生成的高效优化图。
- **模块化优化遍**（Modular Passes）：由一系列硬件无关与硬件相关的图变换遍（Passes）串联而成。
- **共享代码库**（Shared Codebase）：虽然各类设备拥有各自的编译流水线前端配置，但绝大多数图优化逻辑在所有硬件目标间共享复用。

**后端：机器码生成器**（The Backend / Machine Code Generator）

- **直接翻译**（Direct Translation）：直接依据最终优化完成的 HLO 图生成目标机器码，不再对图结构本身作进一步改动。
- **硬件深度定制**（Hardware-Specific）：面向特定芯片（TPU、GPU、CPU）专门定制，借助各类「发射器（emitters）」为每个算子追加对应机器指令。
- **细粒度调优**（Fine-Grained Tuning）：该阶段聚焦单条机器指令与 SSA（静态单赋值）层面的微观优化，榨干底层硬件的每一分性能。

### Slide 57 · HLO 核心优化遍（Optimization Passes）

![Slide 57：XLA HLO 七大核心优化遍概览](/assets/slides/lec10-jax-xla-tpu/slide-57.jpg)

- **逻辑与代数化简**（Logic & Math）：执行算术化简（例如将除以常量改写为乘以倒数）、编译期常量折叠以及死代码消除，精简计算图规模。
- **结构精炼**（Structural Refinement）：通过 `Reshape Mover` 等遍将形状/布局变换推向计算图边缘，使核心算术算子紧密相邻，便于后续融合为高速循环。
- **布局与分块**（Layout & Tiling）：决定张量在内存中的物理维度顺序，并将大型张量切分为匹配 VREG 硬件结构的 **$128 \times 8$ Chunks**。
- **算子融合**（Kernel Fusion）：将多个独立算子（如 `vadd` 与 `vmul`）合并为单一融合核函数，大幅削减片上 VMEM 访存流量。
- **缓冲区分配与拷贝插入**（Buffer & Copy Insertion）：分配物理内存缓冲区，并插入显式 `copy` 指令管理不同存储层级间的数据搬运。
- **指令调度与延迟隐藏**（Scheduling & Latency Hiding）：重排指令次序并统筹异步操作，将访存延迟隐藏于计算执行背后。
- **内存空间分配**（Memory Space Assignment）：在生成最终机器码之前，确定每个张量在 VMEM 或 CMEM 中的最终物理落位。

### Slide 58 · 精简后的 HLO：Softmax 数据路径

![Slide 58：代数化简与结构精炼后的 Softmax 连续 HLO 数据路径](/assets/slides/lec10-jax-xla-tpu/slide-58.jpg)

右上角列出简化 Attention 的 8 步逻辑链条：
1. `dot`：计算 Logits；
2. `select`：施加因果掩码；
3. `reduce`：求最大值（数值稳定性）；
4. `Subtract`：平移相减；
5. `exp`：指数运算；
6. `reduce`：求和归约；
7. `divide`：归一化除法；
8. `dot`：最终加权求和。

经过「逻辑与代数化简」及「结构精炼」后，原先冗余的 `reshape -> broadcast -> reshape -> broadcast` 链条被彻底消除，形成可直接融合为单一 VPU 核函数的紧凑 HLO 序列：

```text
/* 1. Logic & Math: Redundant reshapes collapsed into a direct broadcast */
%sub.6 = f32[1024,1024] broadcast(%reduce_max.7), dimensions={0}
%sub.7 = f32[1024,1024] subtract(%logits, %sub.6)

/* 2. Structural Refinement: Core math ops sit together, ready for fusion */
%exp.1 = f32[1024,1024] exponential(%sub.7)

/* 3. Logic & Math: 1D reduction result broadcasted directly back to 2D matrix */
%reduce_sum.7 = f32[1024] reduce(%exp.1, %c0), dimensions={1}, to_apply=%add_region
%div.6 = f32[1024,1024] broadcast(%reduce_sum.7), dimensions={0}

/* 4. Structural Refinement: Contiguous chain ready to be a single VPU kernel */
%div.7 = f32[1024,1024] divide(%exp.1, %div.6)
```

### Slide 59 · 物理布局与分块变换（一）：MXU 与掩码对齐

![Slide 59：物理布局与 T(8,128) 分块变换——MXU 列主序排出与掩码对齐](/assets/slides/lec10-jax-xla-tpu/slide-59.jpg)

- **映射至硬件网格**（Mapping to the Hardware Grid）：编译器将逻辑张量维度映射到 TPU 核心的物理几何形态。借助 `T(8,128)` 分块标注，将 `1024×1024` 数据切分为原生 **8 子通道 × 128 通道**硬件网格。

```text
/* MXU Operation: Row-Major LHS fed to systolic grid */
%q.1 = f32[1024,512]{1,0:T(8,128)} parameter(1)
%k.1 = f32[1024,512]{1,0:T(8,128)} parameter(2)
/* Result drains vertically out of MACs in Column-Major {0,1} */
%convolution = f32[1024,1024]{0,1:T(8,128)} convolution(%q.1, %k.1)
```

- **物理布局对齐**（Physical Layout Alignment）：`copy` 指令承担关键的布局变换任务（如从行主序 `{1,0}` 转为列主序 `{0,1}`），确保掩码（Mask）与 Logits 在物理内存中完全对齐，使 VPU 得以无数据重排停顿地执行逐元素 `select`。

```text
/* Logical Mask is usually Row-Major {1,0} */
%mask.1 = pred[1024,1024]{1,0:T(8,128)} parameter(0)
/* Copy flips it to Column-Major {0,1} to align with Logits */
%copy = pred[1024,1024]{0,1:T(8,128)} copy(%mask.1)
/* Now indices match perfectly for the 1024 VPU ALUs */
%select_n.0 = f32[1024,1024]{0,1:T(8,128)} select(%copy, %convolution, %constant.5)
```

### Slide 60 · 物理布局与分块变换（二）：Softmax 向量链与输出投影

![Slide 60：Softmax 全程列主序保持与最终 MXU 行主序恢复](/assets/slides/lec10-jax-xla-tpu/slide-60.jpg)

- **Softmax 数据路径（VPU 链）**（Softmax Data Path / VPU Chain）：在整个数值稳定化与归一化阶段，中间数据全程以列主序 `{0,1}` 保存在 VREG 中，避免任何转置开销。

```text
/* Find Max per column -> Result is 1D Vector */
%reduce_max.7 = f32[1024]{0:T(1024)} reduce(%select_n.0, ...)
/* Broadcast 1D Max across the 2D matrix (still Column-Major) */
%sub.6 = f32[1024,1024]{0,1:T(8,128)} broadcast(%reduce_max.7), dimensions={0}
/* Element-wise math chain: All {0,1} */
%sub.7 = f32[1024,1024]{0,1:T(8,128)} subtract(%select_n.0, %sub.6)
%exp.1 = f32[1024,1024]{0,1:T(8,128)} exponential(%sub.7)
%div.7 = f32[1024,1024]{0,1:T(8,128)} divide(%exp.1, %div.6)
```

- **最终加权求和（MXU 入口）**（Final Weighted Sum / MXU Intake）：VPU 产出的 Softmax 概率直接作为左操作数（LHS）送入最终矩阵投影。

```text
/* Softmax weights come from VPU in Column-Major {0,1} */
/* Values (V) are fed in Row-Major {1,0} */
%v.1 = f32[1024,512]{1,0:T(8,128)} parameter(3)
/* Interpretation: MXU treats div.7 as a Column-Major LHS (bf_io) */
ROOT %convolution.1 = f32[1024,512]{1,0:T(8,128)} convolution(%div.7, %v.1), dim_labels=bf_io->bf
```

### Slide 61 · 融合核函数 1：Logit 生成与稳定性最大值计算

![Slide 61：融合核函数 1（%fusion.5）的双输出元组设计与零原始矩阵写回优化](/assets/slides/lec10-jax-xla-tpu/slide-61.jpg)

- 将 `convolution`（$Q \times K^T$）→ `select`（Mask）→ `reduce_max` 融合为同一个执行块。
- **硬件协同**（Hardware Interaction）：MXU 脉动阵列将算出的原始 logits 直接流式送入 VPU ALU，ALU 立刻将掩码与流入数据「拉链式对齐（zip）」并实时扫描当前行最大值。
- **双输出元组**（The Output Tuple）：一次融合同时产出两项结果以最小化内存流量：
  - **1D 向量 `f32[1024]`**：每行最大值，供后续指数阶段稳定数值使用。
  - **2D 矩阵 `f32[1024,1024]`**：掩码后的 Logits，已按 `T(8,128)` 物理分块并保持列主序对齐，直接服务下一核函数。
- **优化收益**（Optimization Result）：原始 logits 在生成瞬间即被消费，无需将庞大的未掩码中间矩阵写回 VMEM 即可同步求得数值稳定所需的最大值。

```text
%fusion.5 = (f32[1024]{0:T(1024)}, f32[1024,1024]{0,1:T(8,128)})
  fusion(%copy, %q.1, %k.1), kind=kOutput, calls=%fused_computation.7, metadata={...}
```

### Slide 62 · 融合核函数 2：指数运算与求和归约循环

![Slide 62：融合核函数 2（%fusion.2）的寄存器驻留指数求和循环](/assets/slides/lec10-jax-xla-tpu/slide-62.jpg)

- **串联算子**（Chained Ops）：`subtract`（减最大值）→ `exponential`（指数）→ `reduce_sum`（求和归约）。
- **硬件协同**（Hardware Interaction）：构成紧凑循环——VPU 从 VMEM 拉取掩码后 Logits 与 1D 最大值向量，执行「平移-指数」计算并立即累加至运行总和。
- **VREG 寄存器优势**（The VREG Advantage）：`1024×1024` 规模的指数运算结果在仍驻留于向量寄存器（VREGs）时即被 `reduce_sum` 消费完毕。
- **优化收益**（Optimization Result）：庞大的中间指数矩阵**从未落盘写入 VMEM**；编译器让数据流经 ALU，最终仅写出极小的 1D 求和向量。

```text
%get-tuple-element.1 = f32[1024,1024]{0,1:T(8,128)} get-tuple-element(%fusion.5), index=1 // Masked Logits
%get-tuple-element   = f32[1024]{0:T(1024)}         get-tuple-element(%fusion.5), index=0 // Maximums
%fusion.2 = f32[1024]{0:T(1024)} fusion(%get-tuple-element.1, %get-tuple-element),
            kind=kLoop, calls=%fused_computation.3
```

### Slide 63 · 通过重计算（Rematerialization）换取峰值性能

![Slide 63：重计算策略的访存与计算权衡（Math is cheap; bandwidth is expensive）](/assets/slides/lec10-jax-xla-tpu/slide-63.jpg)

为逼近硬件峰值 TFLOPs，XLA 编译器优先以 ALU 算术计算替代昂贵的内存数据搬运：不再保存庞大的 Softmax 矩阵，而是在需要时实时「重计算（Rematerialize）」。

**「内存 vs. 计算」权衡**（The "Memory vs. Math" Trade-off）

- **内存瓶颈**（The Memory Bottleneck）：若在核函数 2 之后将 `1024×1024` 的 FP32 指数矩阵存入 VMEM，将产生 **4 MB 写入 + 4 MB 读回**（核函数 3 消费），合计 **8 MB 带宽税**，拖慢整条流水线。
- **ALU 效率优势**（The ALU Efficiency）：在 VPU 中重新计算 $\exp(x - \max)$ 所需的时钟周期数远低于从内存往返搬运 8 MB 数据的延迟。
- 核心工程准则：**计算很便宜，带宽很昂贵**（Math is cheap; bandwidth is expensive）。

```text
// Masked Logits
%get-tuple-element.1 = f32[1024,1024]{0,1:T(8,128)} get-tuple-element(%fusion.5), index=1
// Maximums
%get-tuple-element   = f32[1024]{0:T(1024)}         get-tuple-element(%fusion.5), index=0
// Sum
%fusion.2 = f32[1024]{0:T(1024)} fusion(%get-tuple-element.1, %get-tuple-element)

ROOT %fusion = f32[1024,512]{1,0:T(8,128)}
  fusion(%v.1, %get-tuple-element.1, %fusion.2, %get-tuple-element), kind=kOutput
```

### Slide 64 · 融合核函数 3：Attention 输出投影融合

![Slide 64：融合核函数 3（%fusion）的片上重计算、VPU-MXU 握手与布局恢复](/assets/slides/lec10-jax-xla-tpu/slide-64.jpg)

**重计算与归一化逻辑**（Recompute & Normalization Logic）

- **输入数据流**（Input Streams）：核函数 3 拉取原始掩码后 Logits（来自核函数 1）以及 1D 最大值向量与指数和向量（来自核函数 1 与 2）。
- **VREG 内执行**（VREG Execution）：VPU 纯粹在向量寄存器内部重新执行减法与指数运算。
- **核间握手**（The Handshake）：每当 VPU 完成一个数据分块的最终除法归一化，便立刻将注意力权重流式送入 MXU 脉动阵列。

**最终加权投影**（Final Weighted Projection）

- **硬件协同**（Hardware Interaction）：MXU 直接从 VPU 寄存器消费权重并与 Value（$V$）矩阵相乘，使 `1024×1024` 的 Softmax 概率矩阵**仅存在于芯片内部互连导线上**，从未在物理内存中实体化存储。
- **布局恢复**（Layout Restoration）：虽然注意力权重以列主序 `{0,1}` 参与计算以契合 VPU，但 MXU 排出的最终输出自动恢复为行主序 `{1,0}`，无缝衔接模型后续各层。

### Slide 65 · Attention 编译优化的核心架构决策

![Slide 65：XLA 优化 Attention 的三大核心架构决策总结](/assets/slides/lec10-jax-xla-tpu/slide-65.jpg)

- **布局选择**（Layout Selection）：编译器强制采用列主序（`{0,1}`）搭配 `8×128` 硬件分块，确保 VPU 可以零跨步开销地横扫向量寄存器，以峰值硬件带宽完成高速 `reduce_max` 与 `reduce_sum`。
- **核函数 1 与 2——「幽灵矩阵」**（Fusion 1 & 2, The "Ghost Matrix"）：通过算子融合仅向 VMEM 输出 1D 向量（最大值与求和结果）。庞大的 `1024×1024` 指数矩阵仅短暂存在于寄存器中，求和后即被丢弃，彻底免除 4 MB 内存回写。
- **重计算**（Rematerialization）：核函数 3 在本地重新计算 Softmax 概率公式 $e^{x - \max} / \text{sum}$，而非读取预先落盘的权重。通过用高速 ALU 运算置换缓慢的 **8 MB 内存访问（写 + 读）**，编译器释放了宝贵带宽并维持更高的实际 TFLOPs。

### Slide 66 · 物理数据搬运与显式内存分层（`S(0)` / `S(1)` / `S(2)`）

![Slide 66：HLO 中的显式内存空间标注 S(0)、S(1)、S(2) 与 copy-start 异步 DMA](/assets/slides/lec10-jax-xla-tpu/slide-66.jpg)

**显式内存分层**（Explicit Memory Tiering, `S(n)`）：在最终 HLO 中，编译器为张量打上显式内存空间标记，以规定其在芯片上的物理驻留位置：

- **`S(0)`（HBM）**：片外高带宽内存，模型权重与大张量初始存放于此。
- **`S(1)`（VMEM）**：片上向量内存，紧邻 ALU 的超高速、低延迟片上存储。
- **`S(2)`（同步信号令牌 / Sync Tokens）**：专用硬件信号量寄存器，用于 DMA 与计算单元之间的精确同步。

`copy-start` 指令触发异步 DMA 传输，将 Value（$V$）矩阵从慢速 `S(0)`（HBM）搬运至高速 `S(1)`（VMEM），同时返回一个微小的 `S(2)` 同步令牌，在数据完全就绪时通知 ALU 启动计算：

```text
%copy-start.1 = (f32[1024,512]{1,0:T(8,128)S(1)}, f32[1024,512]{1,0:T(8,128)}, u32[]{:S(2)})
                copy-start(%v.1)
```

### Slide 67 · 异步调度与延迟隐藏（`copy-start` / `copy-done`）

![Slide 67：利用 copy-start 与 copy-done 协议重叠 DMA 预取与 Softmax 计算](/assets/slides/lec10-jax-xla-tpu/slide-67.jpg)

编译器依托 `copy-start` / `copy-done` 协议，将慢速跨层级访存与高速片上计算精确重叠以隐藏延迟：

- **非阻塞预取**（Non-Blocking Prefetch）：`copy-start` 启动将权重（如 $V$ 矩阵）从 HBM 搬入 VMEM 的 DMA 传输；关键在于 ALU 无需阻塞等待其完成。
- **执行重叠**（Execution Overlap）：当 DMA 控制器在后台为下一个核函数搬运数据时，ALU 正并行执行当前核函数（例如在搬运 $V$ 的同时，VPU 正在执行 `%fusion.2` 的指数求和归约）。
- **轻量屏障同步**（Barrier Synchronization）：`copy-done` 充当轻量级同步屏障，确保 ALU 仅在目标缓冲区 `S(1)` 完全填充就绪后才开始执行最终输出融合。

```text
%copy-start.1 = (f32[1024,512]{1,0:T(8,128)S(1)}, f32[1024,512]{1,0:T(8,128)}, u32[]{:S(2)}) copy-start(%v.1)
%fusion.2     = f32[1024]{0:T(1024)S(1)} fusion(%get-tuple-element.1, %get-tuple-element),
                kind=kLoop, calls=%fused_computation.3
%copy-done.1  = f32[1024,512]{1,0:T(8,128)S(1)} copy-done(%copy-start.1)
ROOT %fusion  = f32[1024,512]{1,0:T(8,128)} fusion(%copy-done.1, %get-tuple-element.1, %fusion.2, %get-tuple-element),
                kind=kOutput, calls=%fused_computation // Attention Output Fusion
```

### Slide 68 · Attention 三个 XLA 融合核函数全景汇总

![Slide 68：Attention 三个 XLA 融合核函数的计算步骤与输入输出汇总表](/assets/slides/lec10-jax-xla-tpu/slide-68.jpg)

| 融合核函数名称（Fusion Name） | 描述与核心步骤（Description & Key Steps） | 主要输入与输出（Primary Inputs & Outputs） |
| :--- | :--- | :--- |
| **Logit & Max Fusion**<br>（`%fused_computation.7`） | **Logit 生成与最大值**：执行首次矩阵收缩（$Q \times K^T$），施加注意力掩码，并立即求取每行最大值以备数值稳定化 | **输入**：$Q$ (`1024×512`)、$K$ (`1024×512`)、Mask (`1024×1024`)<br>**输出**：Max Logits (`1024`)、Masked Logits (`1024×1024`) |
| **Softmax Denominator**<br>（`%fused_computation.3`） | **指数与归约**：用 logits 减去行最大值，调用硬件原生以 2 为底的指数运算计算 $e^{x-\max}$，再经求和归约生成 Softmax 分母 | **输入**：Masked Logits (`1024×1024`)、Max Logits (`1024`)<br>**输出**：指数和 Sum of Exponentials (`1024`) |
| **Attention Output**<br>（`%fused_computation`） | **重计算与投影**：重新计算 $e^{x-\max}$ 并除以指数和得到注意力概率，结果直接送入 MXU 完成最终 $PV$ 矩阵收缩 | **输入**：Value $V$ (`1024×512`)、Masked Logits (`1024×1024`)、Max Logits (`1024`)、Sum of Exponentials (`1024`)<br>**输出**：上下文向量 Context Vector (`1024×512`) |

## LLO 降级、VLIW 指令打包与底层性能分析（Slides 69–83）

### Slide 69 · LLO 降级：通往硬件的最后桥梁

![Slide 69：XLA TPU 后端将 HLO 降级为 LLO 与 512 位 VLIW 指令束](/assets/slides/lec10-jax-xla-tpu/slide-69.jpg)

**通往硬件的最后桥梁**（The Final Bridge to Hardware）：完成 HLO 图级优化后，XLA 的 TPU 后端将每个融合核函数降级为 **LLO**（Low Level Operators，低层算子）——一种直接映射到 TensorCore 物理执行单元的硬件专用中间表示。

**硬件映射与资源划分**（Hardware Mapping & Resource Partitioning）

- **专用执行单元**（Specialized Units）：LLO 指令精确寻址至 **MXU**（矩阵乘法单元）、**VPU**（向量处理单元）与 **XLU**（跨通道单元）。

**VLIW：「超长指令字」指令束**（The "Very Long Instruction Word" Bundle）

- 编译器的首要目标是让所有功能单元持续**饱和**。它将多条互不依赖的 LLO 操作紧凑打包进单个 **512 位 VLIW 指令束（Bundle）**，驱动各子系统锁步并行执行。

### Slide 70 · TPU 执行核心：VLIW 超长指令字编排

![Slide 70：TPU TensorCore 基于编译器静态调度的 VLIW 并行执行范式](/assets/slides/lec10-jax-xla-tpu/slide-70.jpg)

TPU TensorCore 通过将指令调度重担完全卸载给 **XLA 编译器**，借助 **VLIW（超长指令字）指令束**驱动多单元并发，从而实现极致能效。

**VLIW 编排机制**（The VLIW Orchestration）

- **并行发射**（Parallel Launch）：将多条相互独立的操作打包进单个 **512 位指令束**，单拍内同时发射至各个硬件子系统。
- **编译器驱动调度**（Compiler-Driven Scheduling）：把复杂的调度逻辑从芯片硬件（乱序发射电路）转移到 XLA 编译器，由编译器在编译期精确编排每个时钟周期内多单元的并发工作。
- **确定性控制**（Deterministic Control）：XLA 依据精确固定的硬件流水线延迟来排布指令束序列，既保持极高且稳定的硬件利用率，又彻底省去动态硬件调度带来的面积与功耗代价。

### Slide 71 · LLO 指令束（Bundle）的核心特性

![Slide 71：LLO 指令束作为最终执行单元的延迟隐藏与高密度打包原则](/assets/slides/lec10-jax-xla-tpu/slide-71.jpg)

- **最终执行单元**（Final Execution Unit）：XLA 下发给 TensorCore 的终极紧凑打包指令格式。
- **延迟隐藏**（Latency Hiding）：专为确保**数据搬运**（Loads）永远不会阻塞**算术计算**（Operations）而设计。
- **高密度打包**（High-Density Packing）：典型情况下将 **2–3 条内存加载指令**与单次矩阵收缩操作重叠打包在同一指令束中，使全部 **65,536 个 MAC 单元**（$256 \times 256$）保持满载运转。

### Slide 72 · VLIW 指令束的槽位解剖

![Slide 72：单个 VLIW 指令束内部五类功能槽位详细解剖](/assets/slides/lec10-jax-xla-tpu/slide-72.jpg)

单个 VLIW 指令束由多类专用槽位（Slots）组成，直接一对一映射到并行硬件功能单元：

- **逻辑与控制（标量与谓词槽位）**（Logic & Control: Scalar & Predicate Slots）：通过跳转管理程序控制流，并执行 `WAIT` 等同步保护指令以消除数据冒险。
- **向量处理（4 个向量 ALU 槽位）**（Vector Processing: 4 Vector ALU Slots）：驱动 **VPU** 在 128 路 SIMD 通道上并行执行逐元素算术运算。
- **矩阵乘法（矩阵推入/弹出槽位）**（Matrix Multiplication: Matrix Push/Pop Slots）：专用槽位负责将数据「推入（push）」MXU 脉动阵列，并将算完的结果「弹出（pop）」回向量寄存器。
- **内存流水线（3 个访存槽位）**（Memory Pipelining: 3 Slots）：包含 **2 个向量加载（Vector Loads）** 与 **1 个向量存储（Vector Store）**，使核心在不打断当前计算的前提下持续在内存与寄存器间搬运数据。
- **直接数据供给（6 个立即数槽位）**（Direct Data: 6 Immediate Slots）：直接向各功能单元提供原始常量与内存地址，省去额外加载字面量的周期。

### Slide 73 · VLIW 指令束结构示例

![Slide 73：VLIW 指令束五类槽位典型指令排布图解](/assets/slides/lec10-jax-xla-tpu/slide-73.jpg)

图示以左右两张互补视图直观展示了单个 VLIW 指令束中并排填充的五类槽位及典型指令示例：

| 槽位类别 | 图示槽位内容（左图） | 代表指令与操作数（右图） |
| :--- | :--- | :--- |
| **Scalar（标量，2 槽）** | `ADD`、`JMP` | `ADD`, `SUB`, `JMP`, `RET` |
| **Vector（向量，4 槽）** | `V_ADD`、`V_MUL`、`V_LOAD`、`V_STORE` | `VLOAD`, `VSTORE`, `V_ADD`, `V_MUL`, `V_EXP`, `V_REDUCE` |
| **Matrix（矩阵，2 槽）** | `PUSH`、`POP` | `PUSH`, `POP` |
| **Misc. / Miscellaneous（杂项/同步，1 槽）** | `WAIT_DMA` | `WAIT_DMA`, `WAIT_MXU`, `DMA_HBM_TO_VMEM` |
| **Immediate（立即数，6 槽）** | `HBM_ADDR_A`、`VMEM_ADDR_C`、`8192B`、`...` | `HBM_ADDR_A`, `VMEM_ADDR_C`, `8192B` |

### Slide 74 · Logit 与 Max 融合核函数（`%fused_computation.7`）底层目标

![Slide 74：Logit 与 Max 融合核函数（%fused_computation.7）输入输出与设计目标](/assets/slides/lec10-jax-xla-tpu/slide-74.jpg)

**目标**（Objective）：剖析 `%fused_computation.7` 从高层 HLO 定义到底层 LLO 硬件执行的映射全过程。

- **融合意图**（Fusion Purpose）：在单次融合遍中一并完成初始矩阵乘、掩码施加与行最大值计算，最大限度减少 VMEM 访存流量。
- **输入张量**（Inputs）：
  - Query ($Q$)：`1024×512`
  - Key ($K$)：`1024×512`（收缩时作为 $K^T$，形状 `512×1024`）
  - Mask：`1024×1024`
- **输出张量**（Outputs）：
  - Masked Logits：`1024×1024`
  - Max Logits：`1024`（每行一个最大值，用于 Softmax 数值稳定）
- **融合收益**（Fused Benefit）：在结果从 MXU 弹出（Pop）后立即计算行最大值，TPU 避免了将 `1024×1024` 中间结果先写回 HBM 再为 Softmax 重新读回的冗余往返。

### Slide 75 · 逻辑矩阵分解与双 MXU 硬件映射

![Slide 75：1024×1024 Logits 矩阵分解为 4×4 物理块并双 MXU 并行映射示意图](/assets/slides/lec10-jax-xla-tpu/slide-75.jpg)

- 将 `1024×1024` 的逻辑输出矩阵映射到 **$256 \times 256$** 的物理脉动阵列上。
- 逻辑 `1024×1024` 结果矩阵被划分为 **$4 \times 4$ 网格**，共 16 个 `[256, 256]` 物理块。
- **双 MXU 协同策略**（Dual MXU Strategy）：
  - **MXU 0**：负责计算上半部分 **512 行**（$2 \times 4$ 个 `[256, 256]` 块）。
  - **MXU 1**：负责计算下半部分 **512 行**（$2 \times 4$ 个 `[256, 256]` 块）。
- **收缩维累加**（Contracting Summation）：由于内积收缩维度 $K = 512 = 256 \times 2$，每个 `[256, 256]` 输出物理块需要经过**两次连续遍历**并在矩阵结果寄存器中完成内部累加。
- **底部矩阵分块图**：直观给出 `Q[1024, 512]`（拆为上/下各 $2 \times 2$ 个 `[256, 256]` 块）`@` `K^T[512, 1024]`（$2 \times 4$ 个 `[256, 256]` 块）`=` `Logits[1024, 1024]`（上/下各 $2 \times 4$ 个 `[256, 256]` 块），虚线上下分别由 **MXU 0** 与 **MXU 1** 并行承接。

### Slide 76 · 填充脉动阵列：MXU 静态权重 $K$ 加载阶段

![Slide 76：将 256×256 Key 权重块经 vpack、vmatprep 与 vmatpush1 加载进 MXU 静态寄存器](/assets/slides/lec10-jax-xla-tpu/slide-76.jpg)

本页演示如何通过 LLO 指令将单个物理 `[256, 256]` Key（$K$）分块加载至 MXU 权重静态缓冲区：

- **物理分块上下文**（Physical Block Context）：编译器从逻辑 $K$ 矩阵中切出一个 `[256, 256]` 切片，将其「钉驻（pin）」于脉动阵列的静态权重寄存器中。
- **分块与压缩打包**（Tiling & Packing）：该物理块由 64 个 $8 \times 128$ 小块组成（按 32×2 步推入）。从 VMEM 读出的 32 位 `f32` 数据通过 `vpack` 降精度并打包为 `bf16`，使每个 4 KB 向量寄存器的数据密度翻倍。
- **64 次推入序列**（The 64-Push Sequence）：为完全填满 256 宽 × 256 高的物理网格，编译器依次执行 32 步垂直推入 × 2 步水平推入（$32 \times 2 = 64$ 次 `push`）。

**实际 LLO VLIW 指令束片段**（可见 `vpack`、`vmatprep`、`vmatpush1` 与 `vld` 预取下一块 $Q$ 完美重叠）：

```text
0x15 : {
  %v1579_v4  = vpack.c.bf16 %v34239_v2, %v34235_v1  ;; // Cast f32 -> bf16 and pack 2 per slot
  %v11218_v3 = vpack.c.bf16 %v34240_v3, %v34236_v12 ;; // Parallel pack for the next tile
}
0x17 : {
  %2091      = vmatprep.subr.bf16.mxu0 %v1579_v4    ;; // Set sublane pointers for MXU0 [0-255 range]
  %v34243_v8 = vld [vmem:[%s57053_s1 + $0x10]]      ;; // Overlap: Load next Q-tile from VMEM
}
0x18 : {
  %2093       = vmatpush1.bf16.xpose.msra.mxu0 %v1577_v9 ;; // Push to MXU0 with Hardware Transpose
  %v34247_v14 = vld [vmem:[%s57053_s1 + $0x18]]          ;; // Overlap: Keep the VPU pipeline full
}
```

### Slide 77 · 流式计算与双遍累加（活跃计算阶段）

![Slide 77：Query 分块流式穿过静态 Key 网格及 K=512 两遍累加机制](/assets/slides/lec10-jax-xla-tpu/slide-77.jpg)

**目标**（Objective）：将 Query（$Q$）分块流式泵入脉动阵列，针对静态驻留的 Key（$K$）块累加完成宽度为 512 的内积运算。

- **流式遍历**（The Streaming Pass）：Query 块以每周期一个 `8×128` 分块的速率被「泵入（pumped）」静态 Key 网格（`256×256`）。为覆盖单个物理 `256×256` 块的完整高度与宽度，硬件依次流式送入 **32 垂直 × 2 水平**个分块。
- **两遍累加（$K = 512$）**（Two-Pass Accumulation）：
  - **第 1 遍（索引 0–255）**：$K$ 的第一个物理块静态驻留于阵列；$Q$ 的第一个对应块流式穿过阵列，在矩阵结果折叠器（MRF, Matrix Result Folder）中生成初始部分和。
  - **第 2 遍（索引 256–511）**：加载 $K$ 的第二个物理块；对应的 $Q$ 分块携带 `.mubr` 修饰符流式穿过阵列，直接将新乘积累加至 MRF 中已有的 32 位结果上。

### Slide 78 · MXU 微观分块与编译器指令统计（256×256 块）

![Slide 78：256×256 矩阵块上的 vmatpush、vmatmul、vpopmrf 微观分块图解与指令计数表](/assets/slides/lec10-jax-xla-tpu/slide-78.jpg)

**顶部微观分块图解**：左侧展示了 `[256, 256]` 左操作数（LHS）按 `[8, 128]` 块划分为 32 行 × 2 列并向右 `STREAMING` 送入 MXU（`vmatmul`）；中间展示了增益矩阵寄存器（**GMR**, Gain Matrix Register），存放 `[256, 256]` 右操作数矩阵，需由 $32 \times 2 = 64$ 条 `vmatpush` 指令预先加载完成；右侧展示了结果块通过 `vpop mrf` 以 `[8, 128]` 为单位从 MRF 弹出回向量寄存器。

**单个 `256×256` 块的编译器指令流与次数统计**：

| 指令（Instruction） | 动作与数据流（Action & Flow） | 256×256 块执行次数（Count） |
| :--- | :--- | :--- |
| `vmatpush` | 将 `Y[8,128]` 块从 VMem 加载至 GSF/GMR。该组 `64 (32 × 2)` 条指令序列必须在 `vmatmul` 启动前完成 | **64** |
| `vmatmul` | 将 `X[8,128]` 块水平推入以驱动 MAC 阵列。指令沿 MXU 完整的 256 宽 $N$ 维展宽广播，针对 $K=128$ 切片为整条 `8×256` 输出带累加部分和 | **128** |
| `vpopmrf` | 从 MRF 取回最终累加完成的 `Z[8,128]` 输出块，随即在 VMem 数组中执行 `vadd.f32` 累加 | **128** |

### Slide 79 · VPU 后处理：弹出、掩码与行最大值归约

![Slide 79：从 MRF 弹出 logits 并在同一指令束内完成并行掩码与行最大值归约](/assets/slides/lec10-jax-xla-tpu/slide-79.jpg)

**目标**（Objective）：从矩阵单元提取计算完成的 logits，并并行执行行最大值归约。

- **结果弹出**（Result Pop）：将计算完成的 32 位浮点 logits 从 MXU 结果折叠器（MRF）弹出至 VPU 向量寄存器。
- **并行掩码**（Parallel Masking）：VPU 在同一个 VLIW 指令束内同时施加注意力掩码（将无效位置置为 `-1e+38`）并更新行最大值。
- **核心 LLO IR 指令亮点**（LLO IR Highlights）：
  - `vpop.f32.mrb`：从矩阵单元提取累加完成的 `f32` 数据块。
  - `vsel %vm, %v, -1e+38`：依据预加载的向量掩码寄存器 `%vm` 执行逐元素掩码选择。
  - `vmax.f32`：持续更新用于 Softmax 数值稳定化的当前行最大值。
  - `vrot.slane`：在 8 条子通道之间旋转归约，最终求得真正的逐行最大值。

### Slide 80 · Softmax 融合流水线：以 2 为底的硬件指数变换

![Slide 80：TPU 原生 vpow2.f32 换底公式及 Softmax 六阶段指令流水表](/assets/slides/lec10-jax-xla-tpu/slide-80.jpg)

TPU 硬件原生针对**以 2 为底的指数运算**（`vpow2.f32`）进行了深度优化。为计算 Softmax 所需的自然指数 $e^x$，XLA 编译器在底层执行换底数学变换：

$$e^x = 2^{x \log_2(e)}, \qquad \log_2(e) \approx 1.442695$$

Softmax 数学流水线划分为三个清晰的计算阶段：

1. **减法平移**（Subtraction）：$x = \text{logit} - \max$（保障数值稳定性）。
2. **常量缩放**（Scaling）：$y = x \cdot 1.442695$。
3. **硬件指数**（Exponentiation）：$\text{result} = 2^y$。

**右下角六阶段指令周期映射表**：

| 周期阶段（Cycle Phase） | LLO 指令（Instruction） | 功能说明（Purpose） |
| :--- | :--- | :--- |
| Input | `vld` | 从 VMEM 拉取 logit 数据块 |
| Shift | `vsub` | 执行 $\text{logit} - \max$（数值稳定化） |
| Scale | `vmul` | 乘以常量 `1.442695`（即 $\log_2 e$） |
| Math | `vpow2` | 在硬件超越函数单元中计算 $2^y$ |
| Collect | `vpop.eup` | 从扩展执行单元流水线（EUP）取回指数结果 |
| Reduce | `vadd` | 累加至 Softmax 分母求和寄存器 |

### Slide 81 · 运行中的 VLIW 流水线：单周期六级并发实例

![Slide 81：连续 5 个 VLIW 指令束（0x11–0x15）在单周期内并发推进六个 Softmax 阶段](/assets/slides/lec10-jax-xla-tpu/slide-81.jpg)

以下为 Softmax 融合核函数主循环中连续 5 个时钟周期（地址 `0x11` 至 `0x15`）的真实 LLO VLIW 指令束代码：

```text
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

**软件流水线解读**：在单个时钟周期内（例如指令束 `0x13`），TPU 并非只执行一项任务，而是通过深度软件流水线（Software Pipelining）**同时推进 6 个不同数据分块的 6 个不同 Softmax 阶段**——加载块 $t$（`vld`）、减去块 $t-1$ 的最大值（`vsub`）、缩放块 $t-2$（`vmul`）、发射块 $t-3$ 的 $2^y$（`vpow2`）、弹出块 $t-4$ 的 EUP 结果（`vpop.eup`）以及累加块 $t-5$ 至分母总和（`vadd`）。

### Slide 82 · Pacchetto LLO 指令束可视化工具

![Slide 82：Pacchetto LLO 指令束可视化分析工具的核心功能与定位](/assets/slides/lec10-jax-xla-tpu/slide-82.jpg)

- **工具定位**（What it is）：**Pacchetto** 是一款专为分析 XLA 面向 TPU 生成的 **LLO（Low-Level Optimizer）** 指令束而打造的可视化剖析工具，依托 Perfetto 轨迹查看器呈现极其精细的模型底层执行时间线。
- **数据流观测**（Data Flow）：直观展示数据如何在 TPU 各级内存与计算核心之间流转。
- **资源利用率分析**（Resource Utilization）：精确量化 TensorCore 关键硬件资源——包括 **MXU**（矩阵运算单元）与 **ALU**（算术逻辑单元）——的逐周期利用率，同时清晰暴露**向量寄存器压力**（Register Pressure）。
- **核心应用场景**（Key Use Case）：擅长定位高度复杂的底层手写或编译核函数（如 **Flash Attention**）中的微观性能瓶颈。

### Slide 83 · Attention 的 Pacchetto 硬件执行轨迹剖析

![Slide 83：Attention 核函数在 Pacchetto（Perfetto 界面）中的逐单元利用率与寄存器压力时间线](/assets/slides/lec10-jax-xla-tpu/slide-83.jpg)

截图展示了 Attention 核函数在 Pacchetto 中的完整硬件级执行剖面，自上而下分为三大轨道组：

1. **全局事件轨道**（Global Track Events）：
   - `Vector Register Pressure`（上限约 64 个 Vreg，图中峰值接近 65）：全程保持较高但可控的寄存器占用，确保高并行流水线且尽量减少溢出。
2. **硬件单元利用率轨道**（Unit Utilization，满刻度 100）：
   - `EUP`、`MXU`、`SALU`、`VALU`、`VLOAD`、`VLOAD:FILL`、`VSTORE`、`VSTORE:SPILL`、`XLU`。
   - 从波形可见：**`MXU`** 在整段主计算期间几乎持续维持 100% 满载；**`VALU`** 与 **`VSTORE`** 在中段与尾段出现两段密集高平台（对应弹出掩码与行最大值规约/写回阶段）；左侧初始阶段出现短暂 `VLOAD` 与 `vpack` 峰值（对应权重预装与数据打包）；**`VSTORE:SPILL` 与 `VLOAD:FILL`** 仅在局部寄存器紧张瞬间出现轻微毛刺，说明整体寄存器分配相当健康。
3. **ALU 指令细分类统计**（`alu`）：
   - 包括 `Instructions` 彩色逐周期指令条带，以及 `all`、`vcvt`、`vmax`、`vmul`、`vpack`、`vrng` 吞吐曲线——前段可见持续的 `vpack` 打包活动，中段与尾段可见与 `VALU` 平台完全吻合的 `vmax` 峰值脉冲。

## 分布式分片、GSPMD 与 shard_map 显式并行（Slides 84–93）

### Slide 84 · 章节导引：Sharding, JIT & `shard_map`

![Slide 84：Sharding, JIT & shard_map 章节封面](/assets/slides/lec10-jax-xla-tpu/slide-84.jpg)

本节进入全讲第四部分——**Sharding, JIT & `shard_map`**，系统阐释多芯片 TPU 集群上的张量分片抽象、基于 GSPMD 的编译器全自动并行以及基于 `shard_map` 的显式手控 SPMD 并行。

### Slide 85 · TPU 互联网络：ICI 与环面（Torus）拓扑

![Slide 85：TPU ICI 高速片间互联与 2D/3D 环面（Torus）网络拓扑示意图](/assets/slides/lec10-jax-xla-tpu/slide-85.jpg)

- **片间互联**（Inter-Chip Interconnect, ICI）：TPU 集群采用专用高速 **ICI** 链路直连各颗芯片，支撑超大规模分布式计算的线性扩展。
- **环面网络拓扑**（Torus Network Topology）：芯片间构成二维或三维 **Torus**（环面）网格结构——每颗 TPU 芯片与最近邻芯片直接相连，且网格边界通过回绕链路首尾相接，从而大幅缩短通信跳数与延迟。
- **右侧图示说明**：
  - 上方展示多台 TPUv4 机柜实拍及对应的 $4 \times 4 \times 4$ 立方体互联示意，图注标明：「每个机柜对应 $4 \times 4 \times 4$ 颗 TPUv4 芯片，可通过光互联灵活配置为任意 $4i \times 4j \times 4k$ 环面拓扑」。
  - 下方展示 $4 \times 4$ 二维环面网络，红色双向回绕箭头将每一行与每一列的首尾芯片闭合为环（左上角 $2 \times 2$ 橙色芯片块示意单宿主机局部拓扑）。

### Slide 86 · 数组分片：跨设备分布张量

![Slide 86：全局张量 A(I, J) 按 A(I_X, J_Y) 切分至 2×2 TPU 设备网格示意](/assets/slides/lec10-jax-xla-tpu/slide-86.jpg)

- **设备网格划分**（Device Mesh Partitioning）：将全局数组 $A$ 沿预先定义的硬件拓扑网格（**Mesh**，通常为二维或三维设备阵列）切分。
- **全局形状 vs. 局部形状**（Global vs. Local Shape）：原始**全局形状** `[I, J]` 分别按对应网格轴长度均匀整除，得到每块设备本地存储的**局部形状** `[I // 2, J // 2]`。
- **分片记号**（Sharding Annotation）：记号 $A[I_X, J_Y]$ 表示张量第 0 维 $I$ 沿网格轴 $X$ 分片、第 1 维 $J$ 沿网格轴 $Y$ 分片。
- **并行计算**（Parallel Compute）：每块设备仅针对其本地张量切片执行计算，显著降低单设备显存占用与执行延迟。
- **右侧图示**：全局矩阵 `A[I, J]` 在 `mesh: {X: 2, Y: 2}` 上按 `A[I_X, J_Y]` 切分后，分别落入 `TPU 0`、`TPU 1`、`TPU 2`、`TPU 3` 四个子块。
- 参考扩展阅读：[JAX Scaling Book — Sharding](https://jax-ml.github.io/scaling-book/sharding/)

### Slide 87 · 定义分布式布局：设备网格（Mesh）与分片规范（Spec）

![Slide 87：Mesh 与 PartitionSpec 定义及 2×2 网格上 9 种二维分片模式可视化](/assets/slides/lec10-jax-xla-tpu/slide-87.jpg)

- **设备网格**（Device Mesh）：定义物理硬件拓扑，为设备阵列的各条轴赋予逻辑名称（如 `X`、`Y`，例如 $2 \times 4$ TPU 集群）。
- **分片规范**（Sharding Specification, Spec）：将网格轴名映射到特定张量的各个维度上，明确每个维度沿哪条网格轴分片（如 `'X'`、`'Y'`），或设为 `None` 表示全量复制。
- **简写记号**（Abridged Notation）：紧凑写法 $A[I_X, J_Y, K]$ 表示数组维度 $I$ 沿网格轴 $X$ 切分、维度 $J$ 沿轴 $Y$ 切分、而维度 $K$ 在所有设备上完全复制（注：原幻灯片正文「dimension II」为 `I` 的排版笔误）。
- **右侧 9 种二维分片全景图**（在 $2 \times 2$ 网格 $\{X, Y\}$ 上对二维矩阵 $(I, J)$ 的全部切分与复制组合）：
  - 第 1 行：`(I, J)` 全量复制；`(I_x, J)` 沿 $X$ 切分 $I$（$Y$ 轴复制）；`(I, J_x)` 沿 $X$ 切分 $J$（$Y$ 轴复制）。
  - 第 2 行：`(I_y, J)` 沿 $Y$ 切分 $I$；`(I_{xy}, J)` 将 $I$ 同时跨 $X, Y$ 两轴 4 路切分；`(I_y, J_x)` 沿 $Y$ 切分 $I$、沿 $X$ 切分 $J$。
  - 第 3 行：`(I, J_y)` 沿 $Y$ 切分 $J$；`(I_x, J_y)` 沿 $X$ 切分 $I$、沿 $Y$ 切分 $J$；`(I, J_{xy})` 将 $J$ 同时跨 $X, Y$ 两轴 4 路切分。
- 参考扩展阅读：[JAX Scaling Book — Sharding](https://jax-ml.github.io/scaling-book/sharding/)

### Slide 88 · 基于 GSPMD 的自动并行化

![Slide 88：JAX JIT 借助 XLA GSPMD 后端实现编译器驱动的自动并行化](/assets/slides/lec10-jax-xla-tpu/slide-88.jpg)

- **JIT 编排**（JIT Orchestration）：JAX 的即时编译（JIT）可通过 **GSPMD**（General Single-Program, Multiple-Data）后端自动编排分布式并行执行。
- **仅需用户标注分片**（User Annotation Required）：GSPMD 只需用户为关键输入/输出张量声明期望的分片（布局）标注即可。
- **编译器驱动并行**（Compiler-Driven Parallelism）：给定分片规范后，XLA 编译器自动完成整张计算图的分布式切分传播，并在必要处自动插入跨设备集合通信原语（如 **All-Reduce** 或 **All-Gather**）。
- **高层抽象**（High-Level Abstraction）：提供以全局张量视角编写代码的编译器自动并行体验，与底层显式手动控制原语 `shard_map` 形成鲜明互补。

### Slide 89 · 基于 `shard_map` 的显式并行化

![Slide 89：使用 jax.shard_map 进行显式细粒度 SPMD 并行与集合通信控制](/assets/slides/lec10-jax-xla-tpu/slide-89.jpg)

- **手动精细控制**（Manual Control）：`shard_map` 提供显式、手动的 **SPMD**（单程序多数据）并行控制能力，赋予开发者对单卡局部计算与跨卡通信的细粒度掌控。
- **拓扑定义**（Topology Definition）：依托 `jax.sharding.Mesh` 为物理设备（CPU / GPU / TPU）定义带具名轴（如 `'data'`、`'model'`）的逻辑拓扑。
- **分片规范**（Sharding Specification）：使用 `jax.sharding.PartitionSpec` 精确描述输入/输出张量各维度如何在 Mesh 轴上切分或复制。
- **显式通信要求**（Communication Requirement）：与 GSPMD 不同，`shard_map` 函数体内操作的是**局部切片**，需要开发者显式调用跨设备集合通信原语（例如用 `jax.lax.psum` 归约部分和，或用 `jax.lax.all_gather` 汇聚完整分块）。
- 官方文档参考：[JAX `shard_map` 教程](https://docs.jax.dev/en/latest/notebooks/shard_map.html)

### Slide 90 · `shard_map` 矩阵乘法实战示例

![Slide 90：4 块 TPU 上行分片矩阵乘法（All-Gather RHS）的 shard_map 完整代码与数据切分图](/assets/slides/lec10-jax-xla-tpu/slide-90.jpg)

- **分片方式**（Partitioning）：左操作数 `LHS (8192, 8192)` 与右操作数 `RHS (8192, 1024)` 均按行切分，规格为 `P('i', None)`（分布在 4 块 TPU：`TPU 0`–`TPU 3` 上）。
- **显式通信**（Communication）：对局部 `rhs_block` 调用 `jax.lax.all_gather(..., 'i', tiled=True)`，使每块设备都收集到**完整的 RHS 矩阵** `(8192, 1024)`，从而具备执行本地矩阵乘的条件。
- **局部计算**（Computation）：每块设备各自执行稠密矩阵乘 `lhs_block @ rhs`，计算出最终输出 `out (8192, 1024)` 对应的行分片，输出同样保持 `P('i', None)` 分片格局（注：原幻灯片文字中 `hs_block` 为 `lhs_block` 的笔误）。

**右侧完整代码**：

```python
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
from jax.sharding import NamedSharding

mesh = Mesh(jax.devices()[:4], ('i',))
jax.set_mesh(mesh)

def device_put(x, pspec):
    return jax.device_put(x, NamedSharding(mesh, pspec))

lhs_spec = P('i', None)
lhs = device_put(jax.random.normal(jax.random.key(0), (8192, 8192)), lhs_spec)

rhs_spec = P('i', None)
rhs = device_put(jax.random.normal(jax.random.key(1), (8192, 1024)), rhs_spec)

@jax.jit
@jax.shard_map(mesh=mesh, in_specs=(lhs_spec, rhs_spec),
               out_specs=rhs_spec)
def matmul_allgather(lhs_block, rhs_block):
    rhs = jax.lax.all_gather(rhs_block, 'i', tiled=True)
    return lhs_block @ rhs

out = matmul_allgather(lhs, rhs)
```

### Slide 91 · 自动 JIT 与显式 `shard_map` 执行轨迹对比

![Slide 91：jax.shard_map 显式 All-Gather 与 jax.jit GSPMD 自动注入 All-Gather 的代码及 XProf Trace 对比](/assets/slides/lec10-jax-xla-tpu/slide-91.jpg)

- **XLA 编译器自动通信注入**：在下方红框的纯 `@jax.jit` 版本（仅标注 `in_shardings` 与 `out_shardings`，函数体只写 `return lhs @ rhs`）中，XLA 编译器自动推导出必须在右操作数 `RHS` 上插入 **All-Gather**，因为给定的输入与输出行分片约束要求每块设备都持有完整 `RHS` 矩阵才能正确算出各自的输出行切片。
- **左下角 XProf Trace 验证**（仅展示 `TPU:0` 与 `TPU:1` 两块设备）：在两块 TPU 的时间线上均清晰可见完全一致的执行序列——先执行 `all-gather.2` 集合通信，随后立即执行 `fusion`（`dot_general` 矩阵乘）。

**右侧两种等价写法的并排对比代码**：

```python
# 写法一（蓝框）：显式 shard_map + 手动 all_gather
@jax.jit
@jax.shard_map(mesh=mesh, in_specs=(lhs_spec, rhs_spec),
               out_specs=rhs_spec)
def matmul_allgather(lhs_block, rhs_block):
    rhs = jax.lax.all_gather(rhs_block, 'i', tiled=True)
    return lhs_block @ rhs

out = matmul_allgather(lhs, rhs)

# 写法二（红框）：声明式 jax.jit + GSPMD 自动注入 all_gather
@jax.jit(in_shardings=(NamedSharding(mesh, lhs_spec),
                       NamedSharding(mesh, rhs_spec)),
         out_shardings=NamedSharding(mesh, rhs_spec))
def matmul_distributed(lhs, rhs):
    return lhs @ rhs

out = matmul_distributed(lhs, rhs)
```

### Slide 92 · 课后工程实践习题

![Slide 92：五项覆盖分布式并行、Roofline 剖析与 HLO/VLIW 审计的课后实践习题](/assets/slides/lec10-jax-xla-tpu/slide-92.jpg)

1. **GPT 张量并行扩展**（GPT Tensor Parallel Scaling）：将设备网格从 `(8, 1)` 切换至 `(4, 2)` 配置，观测大型权重矩阵如何在两块设备间物理切分并有效降低单卡显存占用。
2. **集合通信分析**（Collective Analysis）：查阅 XLA 指令执行轨迹，剖析混合数据/模型并行模式下编译器自动注入的 **All-Gather** 与 **Reduce-Scatter** 集合通信操作。
3. **Roofline 性能剖析**（Roofline Profiling）：使用 **XProf** 或 **Pacchetto** 判定多头注意力（MHA）模块处于**计算受限**（受限于 MXU TFLOPs）还是**访存受限**（受限于 HBM 带宽）。
4. **HLO 优化审计**（HLO Optimization Audit）：检查优化后的 HLO 计算图，观察编译器如何消除冗余的 `reshape` 操作并将零散算子融合成高速融合核函数。
5. **VLIW 指令束剖析**（VLIW Bundle Inspection）：分析底层 LLO 指令序列，观察编译器如何将内存加载指令与矩阵运算紧凑打包进 512 位指令束，使全部 **65,536 个 MAC 单元**持续饱和。

### Slide 93 · 问答环节（Questions?）

![Slide 93：问答环节结束页](/assets/slides/lec10-jax-xla-tpu/slide-93.jpg)

本讲全部内容至此结束，进入现场问答与交流环节（**Questions?**）。下一讲 [Lecture 11：Pallas 内核编程与 Splash Attention](../lec11-pallas-splash-attention/) 将在同一 TPU 微架构基础上进一步展开手写底层 TPU 核函数与块稀疏注意力优化实践。
