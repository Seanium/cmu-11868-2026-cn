<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 超越 XLA 融合与自定义内核动机</div>
    <p>量化拆解 TPU Ironwood 上 XLA 三核融合的 HBM 内存墙与 VPU 算力塌陷，厘清 Pallas 在训练（Splash / Ring / MoE）与推理（PagedAttention）中的工程定位。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · Pallas 编程模型、3D 分块与手动流水</div>
    <p>贯穿 HBM / VMEM / SMEM / SEMAPHORE 四级存储、<code>Grid + BlockSpec</code>、1D→2D→3D 矩阵乘演化、Roofline 屋顶线推导、Mosaic→LLO 编译链与异步 DMA 双缓冲。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · TPU 上的 Flash Attention 微架构调优</div>
    <p>严格推导 Online Softmax 与延迟归一化，借助 Pacchetto LLO Trace 定位寄存器溢出，结合双 256×256 MXU、微块切分与最大 Logit 估计将 MFU 从 33.4% 推至 50.3%。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · Splash Attention 块稀疏注意力全剖析</div>
    <p>解析 <code>MaskInfo</code> 稀疏映射压缩与 SMEM 预取、Segment ID 联合掩码、<code>bounds_start/end</code> 状态机、Logit Soft Cap、128-lane 向量对齐与五步实战调优。</p>
  </div>
</div>

本讲由 Google CoreML Frameworks 团队的 **Srinath Mandalapu** 主讲，紧接 [Lecture 10 · JAX、XLA 编译栈与 TPU 架构](../lec10-jax-xla-tpu/)，继续下探到 TPU 自定义内核层：**Pallas** 编程语言与 **Splash Attention**（Sparse + Flash Attention）。内容聚焦如何绕过通用 HLO 编译器的抽象天花板，直接编排 TPU 的片上存储层次、异步 DMA 流水线与块稀疏注意力执行。相关 GPU 侧对照见 [Lecture 19 · FlashAttention 1–4](../lec19-flashattention/) 与 [Lecture 20 · PagedAttention / vLLM](../lec20-pagedattention/)，TPU 端到端推理优化见 [Lecture 22](../lec22-tpu-inference1/) 与 [Lecture 23](../lec23-tpu-inference2/)。

---

## 一、超越 XLA 自动融合：为什么需要自定义 Pallas 内核？

### 1.1 标准注意力机制与 XLA 三核融合的实测剖析

标准缩放点积注意力定义为：

$$O = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

在自回归解码器中，还需在 Softmax 之前施加 **因果掩码**（Causal Mask）：若查询位置 $i$ 与键位置 $j$ 满足 $\text{mask}[i, j] = 0$（即 $j > i$，未来 token），则将对应相似度置为 $(QK^\top)[i, j] = -\infty$；训练期还会对 Softmax 概率施加 Dropout 正则化：

$$O = \text{dropout}\!\left(\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right),\, p\right) V$$

在 **TPU Ironwood** 上，单个 TensorCore 的关键硬件规格如下（换算采用 $1\text{ GiB} = 2^{30}\text{ B} \approx 1.07374\text{ GB}$）：

| 硬件指标（TPU Ironwood 单 TensorCore） | 峰值数值 | 工程含义 |
| :--- | :--- | :--- |
| **峰值算力**（Peak FLOP Rate） | **1028.75 TFLOP/s** | 由双 $256 \times 256$ MXU 脉动阵列主导 |
| **HBM 峰值带宽**（Peak HBM BW） | **3433 GiB/s**（$\approx 3685.5\text{ GB/s}$） | 片外高带宽显存，容量大（$10\text{–}100\text{ GiB}$）但带宽受限 |
| **VMEM 读取带宽**（Peak VMEM Read BW） | **27180 GiB/s**（$\approx 29.18\text{ TB/s}$） | 约为 HBM 带宽的 **7.9 倍**，直接紧邻向量/矩阵单元 |
| **VMEM 写入带宽**（Peak VMEM Write BW） | **19932 GiB/s**（$\approx 21.40\text{ TB/s}$） | 片上 SRAM，容量仅约 $0.1\text{ GiB}$ 级（单核局部常限 $32\text{ MiB}$ 级） |

当我们使用标准 `jax.jit` 编译一个较小规模的注意力计算（$Q, K, V \in \mathbb{R}^{1024 \times 512}$，$\text{Mask} \in \{0,1\}^{1024 \times 1024}$）时，XLA 会自动将其融合为 **三个独立的融合核**（Fusion）：

| 指标 | Fusion 1：Logit 与最大值<br>`%fused_computation.7` | Fusion 2：Softmax 分母<br>`%fused_computation.3` | Fusion 3：注意力输出<br>`%fused_computation` |
| :--- | :--- | :--- | :--- |
| **核心计算任务** | $Q \times K^\top$、施加 Mask、行最大值 Row-Max | $e^{x - \max}$（硬件原生 base-2 指数）与行求和 Row-Sum | 重算 $e^{x-\max}$、除以分母得 $P$、执行 $P \times V$ 投影 |
| **主要输入** | $Q\,[1024, 512]$、$K\,[1024, 512]$、$\text{Mask}\,[1024, 1024]$ | Masked Logits $[1024, 1024]$、Max Logits $[1024]$ | $V\,[1024, 512]$、Masked Logits、Max Logits、Sum |
| **主要输出** | Max Logits $[1024]$、Masked Logits $[1024, 1024]$ | Sum of Exponentials $[1024]$ | Context Vector $[1024, 512]$ |
| **计算量（FLOPs）** | $2 \times 1024 \times 512 \times 1024 \approx 1.074\text{ GFLOPs}$ | 逐元素指数与归约（极少） | $2 \times 1024 \times 1024 \times 512 \approx 1.074\text{ GFLOPs}$ |
| **平均执行时间** | **3.04 μs** | **636.25 ns** | **2.92 μs** |
| **FLOPs 利用率** | **34.45%**（354.36 TFLOP/s） | **0.32%**（3.29 TFLOP/s） | **35.82%**（368.49 TFLOP/s） |
| **HBM 带宽利用率** | 18.74% | **0.00%**（完全驻留片上 VMEM） | 19.49% |
| **片上 VMEM 读利用率** | 3.55% | **22.61%**（$\approx 6.60\text{ TB/s}$） | 7.39% |

<div class="intuition-box">
<div class="box-label">从这组 Profiler 数据读出 XLA 自动融合的四重局限</div>

1. **短序列尚可片上驻留，长序列立即撞上 HBM 内存墙**：在 $1024 \times 1024$ 下，Logit 矩阵仅占 $4\text{ MiB}$，XLA 得以在 Fusion 2 中实现 `0.00%` HBM 访存；但当序列长度扩展至 $4096+$ 并叠加 128 个注意力头后，$O(S^2)$ 矩阵瞬间暴涨至数 GiB，远远超出 VMEM 容量，迫使 Fusion 1/2/3 之间反复读写 HBM。
2. **向量单元空转拖垮 MXU 利用率**：在 Fusion 2 执行指数与行求和期间，所有计算移交 **向量处理单元**（VPU），此时 **矩阵执行单元**（MXU）完全闲置，FLOPs 利用率暴跌至 `0.32%`，而片上读带宽飙升至 `6.60 TB/s`（$27180\text{ GiB/s} \times 1.07374 \times 22.61\% \approx 6.60\text{ TB/s}$）。即便在 Fusion 1 和 Fusion 3 中，MXU 利用率也仅徘徊在 `~35%`。
3. **缺少循环级控制，无法自动合成 Online Softmax**：XLA 的通用 HLO 融合无法自动推导出跨分块维护递推统计量的 Online Softmax 算法，只能先物化完整注意力分数再归约。
4. **Pallas 的破局点 —— 绕过 HLO，经由 LLO 掌握时间调度权**：Pallas 将内核直接下沉为 `Pallas Custom Call → MLIR (Mosaic) → LLO`，彻底绕过 HLO 的全局重排，防止编译器撤销或打乱工程师手工编排的分块与流水；同时 **用户负责时间流**（Temporal Flow，控制何时搬运与计算），**编译器后端负责空间布局**（Spatial Layout，如硬件原生的 `T(8, 128)` 物理平铺）。

</div>

### 1.2 Pallas 内核在 LLM 训练与推理中的四大核心战场

| 阶段 | 代表性 Pallas 内核 | 解决的 XLA 痛点与核心机制 |
| :--- | :--- | :--- |
| **LLM 训练** | **Splash Attention**（融合 + 稀疏） | 将 $QK^\top \to \text{Mask/Softmax} \to PV$ 融合成单核消除 HBM 往返；利用块级稀疏感知跳过全零掩码与填充区域，提升长上下文吞吐。 |
| **LLM 训练** | **Ring Attention**（分布式长上下文） | 在设备网格间以环形流水传递 KV 分块，突破单节点 TPU HBM 容量上限，支撑超长序列训练。 |
| **LLM 训练** | **MoE 优化**（Ragged All-to-All 与 GMM） | 用不规则全交换（Ragged All-to-All）处理各专家不等长的 token 路由，并用 **分组矩阵乘法**（GMM）单次并行执行多个专家，彻底消除填充浪费与 Token Dropping。 |
| **LLM 推理** | **Paged Attention**（分页内存映射） | 将 KV Cache 划分为固定大小的物理页，允许不规则（ragged）批次的逻辑序列以非连续方式存入全局页池，逼近 100% 显存利用率；由于标准 XLA 无法遍历非连续页表，Pallas 内核手工编排 **指针间接寻址**（Page Indirection），让 TPU 满速加载碎片化页面。 |

---

## 二、Pallas 内核编程核心与 TPU 存储/执行模型

### 2.1 TPU 存储层次、算术强度与四大 Pallas 内存空间

硬件性能的本质取决于 **算术强度**（Arithmetic Intensity, AI）与存储带宽的匹配：

$$\text{Arithmetic Intensity} = \frac{\text{总浮点运算量（FLOPs）}}{\text{搬运的数据字节数（Bytes）}}$$

- **计算受限**（Compute-Bound）：当算子算术强度高于硬件屋顶线拐点时，MXU 满载运行，执行时间由峰值算力决定。
- **访存受限**（Memory-Bound）：当算术强度低于拐点时，MXU 大量空转等待数据从内存搬入。

由于 **VMEM** 的带宽接近 HBM 的 8 倍，哪怕是算术强度仅 `10–20 FLOPs/Byte` 的访存密集算子，只要工作集能常驻 VMEM，就足以打满峰值 FLOPs。代价在于 VMEM 容量极小（约 $0.1\text{ GiB}$ 级，相比 HBM 的 $10\text{–}100\text{ GiB}$ 小三个数量级）。Pallas 通过四个显式内存空间枚举暴露 TPU 的完整片上层次：

| Pallas 枚举 | 对应 TPU 物理内存空间 | 职责与适用数据 |
| :--- | :--- | :--- |
| `pltpu.MemorySpace.HBM` | HBM（默认，或由编译器回退至 VMEM） | 大容量片外显存，存放全局输入/输出张量与大权重矩阵 |
| `pltpu.MemorySpace.VMEM` | 向量内存（Vector Memory） | 紧邻 VPU/MXU 的高速片上 SRAM，用于存放当前正在计算的矩阵/向量分块及局部累加器 |
| `pltpu.MemorySpace.SMEM` | 标量内存（Scalar Memory） | 紧邻标量处理单元（Scalar Unit）的高速 SRAM，存放循环索引、双缓冲下标、稀疏元数据表等小标量与控制流数据 |
| `pltpu.MemorySpace.SEMAPHORE` | 信号量内存（Semaphore Memory） | 极小的专用 SRAM 区域，用于 DMA 异步传输完成信号以及跨核心同步与加锁 |

### 2.2 从朴素内核到 VMEM OOM，再到异步流水线 API

Pallas 提供 Pythonic 数组抽象：编写单个核函数，操作的是已搬入 VMEM 的引用（`Ref`），再经由 `pl.pallas_call` 统一调度。先看最简单的矩阵加法内核：

```python
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

def add_matrices_kernel(x_vmem_ref, y_vmem_ref, z_vmem_ref):
  # 从 VMEM 加载分块到向量寄存器（VREGs）
  x_regs = x_vmem_ref[:, :]
  y_regs = y_vmem_ref[:, :]
  # 在 VPU 上执行向量加法
  z_regs = x_regs + y_regs
  # 将结果从寄存器写回 VMEM
  z_vmem_ref[:, :] = z_regs

def add_matrices(x: jax.Array, y: jax.Array) -> jax.Array:
  # pallas_call 会自动在 VMEM 分配缓冲区，完成 HBM -> VMEM 与 VMEM -> HBM 拷贝
  z = pl.pallas_call(
      add_matrices_kernel,
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
  )(x, y)
  return z

x, y = jnp.ones((512, 512)), jnp.ones((512, 512))
add_matrices(x, y)
```

**VMEM OOM 的直接根因**：不带 `BlockSpec` 的 `pallas_call` 会试图一次性把整张输入与输出张量全部塞进 VMEM。如果将矩阵放大到 `2048 × 2048`（FP32，每张矩阵 $2048 \times 2048 \times 4\text{ B} = 16\text{ MiB}$），则输入 `x`、`y` 与输出 `z` 合计占用 $3 \times 16\text{ MiB} = \mathbf{48\text{ MiB}}$，立刻超过单核 `32.00 MiB` 的作用域 VMEM 上限，抛出如下运行时错误：

```text
XlaRuntimeError: RESOURCE_EXHAUSTED: Ran out of memory in memory space vmem while allocating on stack
for %tpu_custom_call.1 = f32[2048,2048]{1,0:T(8,128)} custom-call(%args_0_.1, %args_1_.1)...
Scoped allocation with size 48.01M and limit 32.00M exceeded scoped vmem limit by 16.01M.
```

为了突破 VMEM 容量上限并隐藏缓慢的 HBM 延迟，Pallas 引入 **分块与软件流水线**（Tiling + Software Pipelining），通过 **乒乓双缓冲**（Ping-Pong Buffering）让数据搬运与计算完全重叠：

1. 预分配输出缓冲区与双份 VMEM 临时缓冲槽（槽 0：`x0, y0, z0`；槽 1：`x1, y1, z1`）。
2. 从 HBM 异步拷贝 `x0, y0` 到 VMEM；完成后立即启动 `x1, y1` 的后台预取。
3. 同时将 `x0, y0` 加载进 VREGs，由 VPU 计算 `z0 = x0 + y0` 并写回 VMEM，再启动 `z0` 写回 HBM。
4. 等待 `x1, y1` 就绪后无缝切换至槽 1 计算，保证计算单元几乎零空等。

Pallas 将上述流水机制封装为四个正交原语：

| 组件 | 在流水线中的角色 | 核心机制 |
| :--- | :--- | :--- |
| **`Grid`** | 定义流水线迭代空间 | 以元组 `(N, M, ...)` 声明嵌套循环边界，共调用核函数 $\prod \text{grid}$ 次；TPU 按字典序遍历该网格并可跨核并行。 |
| **`pl.BlockSpec`** | 声明 HBM $\leftrightarrow$ VMEM 切片映射 | 通过 `block_shape` 与 `index_map` 指定每个网格坐标对应的全局张量块，Pallas 自动据此生成异步 DMA 预取与写回。 |
| **`Kernel`** | 定义单块计算逻辑 | 直接在 VMEM 缓冲区上运算，可通过 `pl.program_id(axis)` 获取当前所处的网格坐标。 |
| **`pl.pallas_call`** | 流水线总编排器 | 绑定 Kernel、Grid 与 BlockSpec，像高性能嵌套循环调度器一样自动生成 HBM$\leftrightarrow$VMEM 异步重叠流水；若相邻迭代的 `in_specs` / `out_specs` 指向同一块，**直接复用 VMEM 缓冲区**避免冗余拷贝。 |

改写为带流水线的分块加法内核仅需增加几行声明：

```python
def add_matrices_pipelined_param(
    x: jax.Array, y: jax.Array, *, bm: int = 256, bn: int = 256
) -> jax.Array:
  m, n = x.shape
  block_spec = pl.BlockSpec((bm, bn), lambda i, j: (i, j))
  return pl.pallas_call(
      add_matrices_kernel,
      out_shape=x,
      in_specs=[block_spec, block_spec],
      out_specs=block_spec,
      grid=(m // bm, n // bn),
  )(x, y)
```

此外，若输出可直接覆盖某个输入（例如原地累加 `out[...] = out[...] + x[...]`），可通过 **输入输出别名**（Input-Output Aliasing，如 `input_output_aliases={2: 0}` 将输出 0 映射到输入 2 的 HBM 缓冲区）指示 XLA 复用原内存，实现真正的 **零拷贝原地更新**（Zero-Copy In-Place Update），削减 HBM 占用与带宽消耗。

### 2.3 两级分块、物理布局 `T(8, 128)` 与 VPU 三级流水

TPU 上的高效算子天然采用 **两级分块策略**（Two-Level Tiling），在用户与编译器之间划清职责边界：

$$\text{HBM} \xleftrightarrow[\text{DMA（用户控制，如 }1024\times 1024\text{）}]{\text{宏分块 Macro-Tiling}} \text{VMEM} \xleftrightarrow[\text{Vector Load/Store（编译器自动，}8\times 128\text{）}]{\text{微分块 Micro-Tiling}} \text{VREGs} \longrightarrow \text{VPU / MXU}$$

- **宏分块**（Macro-Tiling，Pallas / 用户层）：面向 HBM $\leftrightarrow$ VMEM 边界，选择大块（如 `1024 × 1024`）以摊销高延迟的 DMA 启动开销，并用 Pallas 流水线隐藏访存延迟。
- **微分块**（Micro-Tiling，MLIR / 硬件后端层）：面向 VMEM $\leftrightarrow$ VPU 边界。MLIR 编译器用高层的 `vector.load` 将大宏块视作统一对象，后端再将其自动拆解为 TPU 物理原生尺寸 **`8 × 128`**（对应物理布局 `T(8, 128)`）的微指令循环；对非对齐边界自动做 **统一零填充**（Uniform Padding），避免硬件中代价高昂的 `if-else` 控制流分支。

在 VPU 内部，向量加法 `O = X + Y` 按 `8 × 128` 分块执行 **三级软件流水**：

- **`VLOAD`**（Chunk $N+1$）：从 VMEM 预取下一微块的 $X, Y$ 至向量寄存器 VREGs。
- **`VALU`**（Chunk $N$）：在向量算术逻辑单元上对当前微块执行 `X + Y`。
- **`VSTORE`**（Chunk $N-1$）：将上一微块算完的结果 $O$ 从 VREGs 写回 VMEM。

{% details 展开推导：为什么向量加法 O = X + Y 在 VMEM 上依然严重受限于访存带宽？ %}

对单精度浮点（FP32，每元素 4 Bytes）逐元素加法 $O_i = X_i + Y_i$，每个输出元素需要：
- **计算量**：1 次浮点加法 $= 1\text{ FLOP}$；
- **VMEM 访存量**：读取 $X_i$（4 B）+ 读取 $Y_i$（4 B）+ 写入 $O_i$（4 B）$= 12\text{ Bytes}$（两读一写）。

因此其操作强度（Operational Intensity）仅为：

$$\text{OI}_{\text{add}} = \frac{1\text{ FLOP}}{12\text{ Bytes}} \approx 0.0833\text{ FLOPs/Byte}$$

对照 TPU Ironwood 的 VMEM 带宽与算力，哪怕数据全部驻留在片上 VMEM，极低的算术强度也会导致 `VLOAD` 和 `VSTORE` 单元利用率直接打满至 **100%**，反过来让 `VALU` 处于“饥饿”状态，利用率被压低在 **30%–50%**。这从第一性原理说明了为什么逐元素算子必须与矩阵乘法融合，绝不能单独落盘。

{% enddetails %}

### 2.4 分块矩阵乘法演进：1D $\to$ 2D $\to$ 3D Grid 与 MegaCore

将大矩阵乘法 $Z = X \cdot Y$（形状 $(m, k) \times (k, n) \to (m, n)$）分解为分块计算的标准嵌套顺序是：**外层遍历输出行块 $M$**、**中层遍历输出列块 $N$**、**内层遍历规约累加轴 $K$**，从而使当前输出块 $Z_{i,j}$ 在整个 $K$ 轴累加周期内始终驻留高速 VMEM：

```python
def block_matmul(x, y, *, bm=256, bk=256, bn=256):
  m, k = x.shape
  _, n = y.shape
  z = np.zeros((m, n), dtype=x.dtype)
  for m_i in range(m // bm):
    for n_i in range(n // bn):
      for k_i in range(k // bk):
        m_s = slice(m_i * bm, (m_i + 1) * bm)
        k_s = slice(k_i * bk, (k_i + 1) * bk)
        n_s = slice(n_i * bn, (n_i + 1) * bn)
        z[m_s, n_s] += np.matmul(x[m_s, k_s], y[k_s, n_s])
  return z
```

在 Pallas 中，将这一思想映射到硬件网格经历了三级演进：

| 网格维度 | Grid 定义 | 切分轴 | 优势 | 致命瓶颈 |
| :--- | :--- | :--- | :--- | :--- |
| **1D Grid** | `grid=(num_blocks,)` | 仅切分规约轴 $K$ | 写法最简，演示 `out_ref` 跨迭代复用的累加语义 | 整个输出矩阵 $Z(M, N)$ 必须常驻 VMEM（大矩阵直接 OOM）；输出平面 $(M, N)$ **零并行度**，无法分发到多个 TensorCore。 |
| **2D Grid** | `grid=(m//bm, n//bn)`（如 `(2, 2)`） | 切分输出平面 $M, N$ | 4 个独立输出块可跨核并行计算，大幅提升并行度 | 假设整条共享规约维度 $K$（整行条带 $X_{i,\text{full}}$ 与整列条带 $Y_{\text{full},j}$）能一次装进 VMEM；大 $K$ 场景立即 **VMEM 溢出**。 |
| **3D Grid（标准可扩展方案）** | `grid=(m//bm, n//bn, k//bk)` | 同时切分 $M, N, K$ 三维 | **满载输出并行 + VMEM 安全容量 + 单次最终写回 HBM**；配合 `dimension_semantics=("parallel", "parallel", "arbitrary")` 自动调度至多核 MegaCore | 需在 `pl.program_id(2) == 0` 时显式零初始化输出累加器，并合理调优 $(b_m, b_n, b_k)$ 平衡开销与容量。 |

下面给出讲义中完整的 **1D Grid** 教学示例与生产标准的 **3D Grid** Pallas 矩阵乘实现：

```python
# 1D Grid 示例：仅切分规约维度 K（教学对照）
def pallas_matmul_1d(x, y):
  def kernel(x_ref, y_ref, out_ref):
    # x_ref: [m, k // num_blocks], y_ref: [k // num_blocks, n], out_ref: [m, n]
    out_ref[...] = out_ref[...] + jnp.dot(x_ref[...], y_ref[...])

  m, k, n = x.shape[0], x.shape[1], y.shape[1]
  num_blocks = 4
  return pl.pallas_call(
      kernel,
      grid=(num_blocks,),
      in_specs=[
          pl.BlockSpec(index_map=lambda i: (0, i), block_shape=(m, k // num_blocks)),
          pl.BlockSpec(index_map=lambda i: (i, 0), block_shape=(k // num_blocks, n)),
      ],
      out_shape=jax.ShapeDtypeStruct(shape=(m, n), dtype=x.dtype),
      out_specs=pl.BlockSpec(index_map=lambda i: (0, 0), block_shape=(m, n)),
  )(x, y)
```

```python
# 3D Grid 生产级实现：M/N 并行分布，K 轴核内串行累加
from jax.experimental.pallas import tpu as pltpu

def matmul_kernel(x_ref, y_ref, z_ref):
  @pl.when(pl.program_id(2) == 0)
  def _():
    # 仅在 K 循环首步清零 VMEM 中的局部累加器
    z_ref[...] = jnp.zeros_like(z_ref)
  z_ref[...] += x_ref[...] @ y_ref[...]

def matmul_3d(x: jax.Array, y: jax.Array, *, bm: int = 128, bk: int = 128, bn: int = 128):
  m, k = x.shape
  _, n = y.shape
  return pl.pallas_call(
      matmul_kernel,
      out_shape=jax.ShapeDtypeStruct((m, n), x.dtype),
      in_specs=[
          pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
          pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
      ],
      out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
      grid=(m // bm, n // bn, k // bk),
      compiler_params=pltpu.TPUCompilerParams(
          dimension_semantics=("parallel", "parallel", "arbitrary")
      ),
  )(x, y)
```

注意 `out_specs` 的 `index_map` 为 `lambda i, j, k: (i, j)` —— 不依赖最内层轴 `k`。Pallas 调度器检测到相邻 `k` 迭代指向同一个输出块 `(i, j)` 后，会将其持续驻留在当前核心的 VMEM 中，**直到整个 $K$ 轴遍历结束才执行唯一一次 HBM 写回**，彻底避免中间部分和的反复落盘。

### 2.5 Roofline 性能建模与 TPU Ironwood 算术强度推导

<div class="formula-card">
<div class="box-label">矩阵乘法的 Roofline 拐点与 Ironwood 计算受限临界尺寸</div>

对 FP32（每元素 4 Bytes）矩阵乘法 $(m, k) \times (k, n)$：
- **总计算量**：$\text{FLOPs} = 2 m k n$，呈立方增长 $O(N^3)$；
- **理论最小 HBM 读写量**：$\text{Bytes} = (m k + k n + m n) \times 4$，呈平方增长 $O(N^2)$。

**1. Ironwood 单核硬件屋顶线拐点（Ridge Point）**：
$$\text{BW}_{\text{HBM}} = 3433\text{ GiB/s} \times 1.07374 \approx 3685.5\text{ GB/s}$$
$$\text{AI}_{\text{Ironwood}} = \frac{\text{Peak FLOP/s}}{\text{BW}_{\text{HBM}}} = \frac{1028.75 \times 10^{12}\text{ FLOP/s}}{3685.5 \times 10^{9}\text{ B/s}} \approx \mathbf{279.16\text{ FLOPs/Byte}}$$

**2. 方阵（$M = K = N$，FP32）的算术强度与临界维度**：
$$\text{AI}_{\text{matmul}}(M) = \frac{2 M^3}{(M^2 + M^2 + M^2) \times 4} = \frac{2 M^3}{12 M^2} = \frac{M}{6}\text{ FLOPs/Byte}$$
欲达到计算受限（$\text{AI}_{\text{matmul}} > \text{AI}_{\text{Ironwood}}$），必须满足：
$$\frac{M}{6} > 279.16 \implies M > 279.16 \times 6 \approx \mathbf{1675}\text{（讲义取整写为 }M > 1674\text{）}$$

</div>

{% details 展开核验：实测矩阵 (4096, 7168) × (7168, 18432) 的算术强度与 XLA 基准 %}

1. **总计算量**：
   $$\text{FLOPs} = 2 \times 4096 \times 7168 \times 18432 \approx 1.0823 \times 10^{12}\text{ FLOPs}\text{（讲义按 }1.087\text{ TFLOPs 计）}$$
2. **最小 FP32 访存量**：
   $$\text{Bytes}_{\text{FP32}} = (4096 \times 7168 + 7168 \times 18432 + 4096 \times 18432) \times 4\text{ B} = 236{,}978{,}176 \times 4\text{ B} \approx 0.948\text{ GB}$$
   其算术强度 $\text{AI} \approx \frac{1082.3\text{ GFLOPs}}{0.948\text{ GB}} \approx \mathbf{1141.8\text{ FLOPs/Byte}} \gg 279.16$（若是 BF16 则翻倍至 $\sim 2284\text{ FLOPs/Byte}$），处于典型的深度 **Compute-Bound** 区间。
3. **标准 `jnp.dot`（`dot_general`）在 Ironwood 上的实测基准**：
   - 执行耗时：`1.45 ms`
   - 实测算力：$1.087\text{ TFLOPs} / 1.45\text{ ms} = \mathbf{748.46\text{ TFLOP/s}}$，FLOPs 利用率达 **72.75%**（$748.46 / 1028.75$）
   - 实测 HBM 带宽：`655.51 GB/s`，仅占峰值带宽的 **17.78%**（$655.51 / 3685.5$）—— 计算完全成为主导瓶颈，HBM 远未饱和。

{% enddetails %}

### 2.6 Pallas 五级编译栈：从 Python 到 Mosaic MLIR 与 LLO VLIW

理解 Pallas 性能调优，必须看清它如何绕过通用 HLO 融合直抵硬件指令束：

```text
1. JAX + Pallas Python (matmul_kernel + pl.pallas_call)
         │  Tracing & Lowering
         ▼
2. XLA HLO (%pallas_kernel = custom-call(..., custom_call_target="tpu_custom_call"))
         │  backend_config 内嵌 base64 编码的 Mosaic IR，标注 needs_layout_passes=true
         ▼
3. Mosaic IR (MLIR 方言，memref<512x1024xbf16, #tpu.memory_space<vmem>>)
         │  保留显式 dimension_semantics=[parallel, parallel, arbitrary]、iteration_bounds 与 window_params
         ▼
4. Mosaic LLO (注入物理硬件平铺约束 #tpu.tiled<(8,128)(2,1),[8,1]>)
         │  指令选择、寄存器分配与 VLIW 打包
         ▼
5. XLA:LLO Bundles & TPU ISA (0x69 / 0x6a 周期指令束，同一时钟周期并行多条硬件指令)
```

在 HLO 阶段，Pallas 内核对 XLA 而言是一个黑盒 `tpu_custom_call`，其函数体经 base64 编码封装在 `custom_call_config.body` 中。随后 Mosaic 后端将其解码为 MLIR 方言，将用户的 VMEM `memref` 精确对齐至硬件物理布局 `#tpu.tiled<(8,128)(2,1),[8,1]>`，最终下沉为由 `compiler-scheduling-barrier` 与并行指令槽组成的 LLO VLIW 指令束。

### 2.7 调优三板斧：Tile 尺寸、算子融合与手动 DMA 双缓冲

#### （1）Tile 尺寸对性能的决定性影响

在同一大矩阵 `(4096, 7168) @ (7168, 18432)`（总计算量 `1.087 TFLOPs`，IronwoodFish 峰值 `1028.75 TFLOP/s`）上，仅改变分块大小就带来 **2.75 倍** 加速：

| 实验配置 | Tile 尺寸 `(bm, bk, bn)` | 耗时 | 实测算力 | FLOPs 利用率 | Pallas Grid | 总核调用次数 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Run 1（次优）** | `(512, 512, 512)` | `4.63 ms` | `233.6 TFLOP/s` | **22.72%** | `(8, 36, 14)` | **4,032 次** |
| **Run 2（优化）** | `(1024, 1024, 1024)` | `1.68 ms` | `644.6 TFLOP/s` | **62.70%** | `(4, 18, 7)` | **504 次** |

**调优第一定律**：在不超过 TensorCore VMEM 容量上限的前提下，**尽可能增大 `(bm, bn, bk)` 以缩小执行网格尺寸**。网格次数从 `4,032` 降至 `504`（缩减 8 倍），大幅摊薄了指令启动与 DMA 调度开销，同时让每次加载的块拥有足够长的 MXU 计算窗口来完全隐藏 HBM 访存延迟（通过 `VLOAD/VSTORE` 重叠使 MXU 进入持续计算受限稳态）。

#### （2）核内算子融合（Matmul + Activation）

如果不融合，`Matmul → ReLU → Add` 需要把巨大的中间矩阵 $Z$ 完整写回 HBM，再为 ReLU 重新读回 HBM——一次无谓的内存墙往返往往比 ReLU 计算本身慢一个数量级。在 Pallas 3D 矩阵乘内核中，`z_ref` 本就作为局部累加器常驻 VMEM；当 $K$ 轴最后一步累加完成时，直接在 VMEM 上对 `z_ref` **原地执行激活函数**，再做唯一一次最终写回 HBM，把整条算子链的 HBM 流量压到理论下限。

#### （3）隐式流水 vs 手动异步 DMA 与显式流水线（`pltpu.emit_pipeline`）

虽然 `pl.pallas_call` 会自动在内核边界执行双缓冲流水，但在追求极限利用率、需要 **三槽/四槽环形缓冲**（Circular Buffer）、非标准分块或严格防驱逐局部性时，需要切入手动 DMA 编排：

- **接口改造**：将 `x_hbm_ref, y_hbm_ref` 以 HBM 引用直接传入内核，内核内用 `pl.ds(start, size)` 手动切片；在 `scratch_shapes` 中为 $X, Y$ 各分配两份 VMEM 缓冲区；并通过 **SMEM** 传入标量 `buffer_index` 交替切换缓冲槽。
- **反面教材 —— 同步串行 DMA 的代价**：若在循环中刚调用 `copy.start()` 就紧接着调用 `copy.wait()`，MXU 将在漫长的 HBM 搬运期间彻底空等。在 `(4096, 7168) @ (7168, 18432)`（`1024³` 分块）测试中，这种无重叠写法直接沦为严重访存受限，利用率暴跌至 **23.4%**（浪费超过 76% 算力）。
- **正确范式 —— 异步 I/O 与计算四步重叠**：
  1. **尽早触发下一块预取**：循环伊始即对另一缓冲槽调用 `copy_next.start()`，最大化重叠窗口。
  2. **按需等待当前块**：调用 `copy_x.wait()` 与 `copy_y.wait()`，仅在当前块尚未到达时暂停。
  3. **本地满速计算**：对已就绪的本地 VMEM 缓冲执行 `jnp.matmul()`，同时 DMA 引擎在后台搬运下一块。
  4. **单次最终写回**：整个 3D 循环结束后，仅将累加器 `out_ref` 从 VMEM 写回 HBM 一次。

| 流水线模式 | 对应 API | 核心特点与适用边界 |
| :--- | :--- | :--- |
| **隐式流水**（Implicit Pipelining） | `pl.pallas_call` + `BlockSpec` | 自动管理核边界的 HBM$\leftrightarrow$VMEM 搬运、DMA `wait` 信号与缓冲状态切换；代码简洁，覆盖大多数规整分块算子。 |
| **显式流水**（Explicit Pipelining） | `pltpu.emit_pipeline` / `pl.make_async_copy` | 将编排权移入核函数体内，允许在计算进行中手工触发异步搬运、构造深度多缓冲与稀疏/条件预取策略。 |

---

## 三、TPU 上的 Flash Attention：算法推导与微架构级调优

Google 开源的高性能加速器内核库 **Tokamax**（[`github.com/openxla/tokamax`](https://github.com/openxla/tokamax)）基于 JAX 与 Pallas 为 NVIDIA GPU 和 Google TPU 提供生产级内核及自动调优工具，其中就包含本讲的核心实现 [`splash_attention`](https://github.com/openxla/tokamax/tree/main/tokamax/_src/ops/experimental/tpu/splash_attention)；而推理侧的 Ragged Paged Attention 实现可见 [`vllm-project/tpu-inference`](https://github.com/vllm-project/tpu-inference/tree/main/tpu_inference/kernels/ragged_paged_attention/v3)。

### 3.1 DeepSeek-V3 尺度下的 XLA 三核崩塌

考察一个典型的 **DeepSeek-V3 风格多头注意力** 工作负载（非对称 $Q/K$ 与 $V$ 头维度）：
- 批大小 $B = 8$，序列长度 $S = 4096$，注意力头数 $H = 128$
- Query/Key 头维度 $d_{qk} = 192$，Value 头维度 $d_v = 128$

总理论计算量（忽略占比极小的 Softmax）：
- $QK^\top$：$2 \times 8 \times 128 \times 4096 \times 192 \times 4096 \approx \mathbf{6.59\text{ TFLOPs}}$（精确值 $6.597\text{ TFLOPs}$）
- $PV$：$2 \times 8 \times 128 \times 4096 \times 4096 \times 128 \approx \mathbf{4.39\text{ TFLOPs}}$（精确值 $4.398\text{ TFLOPs}$）
- **合计**：**10.98 TFLOPs**（精确值 $10.995\text{ TFLOPs}$）。

在单样本（`[128, 4096, 192]`）维度下，完整 Logit 矩阵 `[128, 4096, 4096]` 仅 FP32 就高达 $128 \times 4096^2 \times 4\text{ B} = \mathbf{8\text{ GiB}}$（8 样本批处理更达 `64 GiB`），彻底溢出片上 VMEM。此时 XLA 编译出的三个融合核在 Ironwood 上的实测数据如下：

| XLA 融合核 | 主要输出与形状 | 平均耗时 | FLOPs 利用率 | HBM 带宽利用率 | 瓶颈诊断 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fusion 1：Logits & Max**<br>`%select_reduce_fusion` | $M\,[128, 4096]$<br>$L\,[128, 4096, 4096]$ | **3.34 ms** | **24.10%** | **76.23%** | 必须把 8 GiB 的 $L$ 矩阵与 $M$ 写回 HBM |
| **Fusion 2：Softmax 分母**<br>`%fusion.2` | $L_{\text{sum}}\,[128, 4096]$ | **3.29 ms** | **0.19%** | **70.82%** | 重读整个 8 GiB $L$ 矩阵与 Mask，算力彻底归零 |
| **Fusion 3：Softmax & 输出**<br>`ROOT %fusion` | $P\,[128, 4096, 4096]$<br>$O\,[128, 4096, 192]$ | **3.68 ms** | **21.97%** | **69.30%** | 再次从 HBM 读回 $L, M, L_{\text{sum}}$ 重算概率并做 $PV$ |

**总耗时高达 `10.31 ms`，三阶段 HBM 带宽全部飙至 70%–76%，而 FLOPs 利用率不足 25%！** 症结完全在三点：（1）在 HBM 中物化 $O(S^2) > 8\text{ GB}$ 的巨大 Logit/概率矩阵；（2）跨三核产生多次 HBM 往返读写；（3）连较小的归一化统计量 $M$ 与 $L_{\text{sum}}$ 也被多余地落盘再回读。

### 3.2 分块 Online Softmax 与延迟归一化：完整数学推导

Flash Attention（[Dao et al., 2022](https://arxiv.org/abs/2205.14135)）的核心是用 **分块 + Online Softmax** 将 $QK^\top \to \text{Softmax} \to PV$ 熔铸为单次片上流水，**永远不在 HBM 中物化 $N \times N$ 注意力矩阵**。外层固定一个 Query 块 $Q_i \in \mathbb{R}^{b_r \times d_{qk}}$，内层依次流过全部 Key/Value 块 $K_j \in \mathbb{R}^{b_c \times d_{qk}}$、$V_j \in \mathbb{R}^{b_c \times d_v}$，并在 VMEM 中增量维护三组运行统计量：行最大值 $m$、指数和分母 $\ell$ 与 **未归一化输出累加器** $\tilde{O}$。

<div class="formula-card">
<div class="box-label">Blockwise Online Softmax 与延迟归一化（Delayed Normalization）递推方程</div>

初始化（在首个 KV 块之前）：$m^{(0)} = -\infty$，$\ell^{(0)} = 0$，$\tilde{O}^{(0)} = \mathbf{0}$。对第 $t = 1, \dots, T_c$ 个 KV 分块 $(K_t, V_t)$：

1. **计算局部相似度与行最大值**：
   $$S^{(t)} = Q_i K_t^\top \in \mathbb{R}^{b_r \times b_c}, \qquad m_{\text{curr}} = \max_{\text{col}}\!\big(S^{(t)}\big), \qquad m^{(t)} = \max\!\big(m^{(t-1)},\, m_{\text{curr}}\big)$$
2. **计算动态重缩放因子 $\alpha$**（衡量参考最大值基准的平移量）：
   $$\alpha^{(t)} = \exp\!\big(m^{(t-1)} - m^{(t)}\big) \in (0, 1]$$
3. **计算当前块未归一化指数权重与局部和**：
   $$\tilde{P}^{(t)} = \exp\!\big(S^{(t)} - m^{(t)}\big), \qquad \ell_{\text{curr}} = \sum_{\text{col}} \tilde{P}^{(t)}$$
4. **仅用乘加更新运行分母与未归一化输出**（循环内零除法！）：
   $$\ell^{(t)} = \alpha^{(t)} \cdot \ell^{(t-1)} + \ell_{\text{curr}}, \qquad \tilde{O}^{(t)} = \alpha^{(t)} \cdot \tilde{O}^{(t-1)} + \tilde{P}^{(t)} V_t$$
5. **延迟归一化**（仅在所有 $T_c$ 个 KV 块遍历完毕后执行 **唯一一次除法**）：
   $$O_i = \frac{\tilde{O}^{(T_c)}}{\ell^{(T_c)}}, \qquad L_i = m^{(T_c)} + \log \ell^{(T_c)}\text{（保存 LogSumExp 供反向传播使用）}$$

</div>

{% details 展开证明：归纳验证延迟归一化在任意 KV 分块数下与全局 Safe Softmax 数学完全等价 %}

我们要证明对任意步数 $t \ge 1$，循环不变量始终成立：

$$m^{(t)} = \max_{1 \le u \le t} m_{\text{curr}}^{(u)}, \qquad \ell^{(t)} = \sum_{u=1}^{t} \sum_{j \in \text{block } u} e^{S_{:,j} - m^{(t)}}, \qquad \tilde{O}^{(t)} = \sum_{u=1}^{t} \sum_{j \in \text{block } u} e^{S_{:,j} - m^{(t)}} V_j$$

**归纳基础（$t = 1$）**：
$m^{(0)} = -\infty \implies m^{(1)} = m_{\text{curr}}^{(1)}$，$\alpha^{(1)} = e^{-\infty - m^{(1)}} = 0$，于是 $\ell^{(1)} = \sum_{j \in \text{block } 1} e^{S_{:,j} - m^{(1)}}$，$\tilde{O}^{(1)} = \sum_{j \in \text{block } 1} e^{S_{:,j} - m^{(1)}} V_j$，显然成立。

**归纳递推（假设第 $t-1$ 步成立，证第 $t$ 步）**：
将 $\alpha^{(t)} = e^{m^{(t-1)} - m^{(t)}}$ 代入 $\ell^{(t)}$ 与 $\tilde{O}^{(t)}$ 的更新式：

$$\begin{aligned}
\ell^{(t)} &= e^{m^{(t-1)} - m^{(t)}} \sum_{u=1}^{t-1} \sum_{j \in \text{block } u} e^{S_{:,j} - m^{(t-1)}} + \sum_{j \in \text{block } t} e^{S_{:,j} - m^{(t)}} \\
&= \sum_{u=1}^{t-1} \sum_{j \in \text{block } u} e^{(S_{:,j} - m^{(t-1)}) + (m^{(t-1)} - m^{(t)})} + \sum_{j \in \text{block } t} e^{S_{:,j} - m^{(t)}} \\
&= \sum_{u=1}^{t} \sum_{j \in \text{block } u} e^{S_{:,j} - m^{(t)}}
\end{aligned}$$

同理对输出累加器 $\tilde{O}^{(t)}$，因子 $e^{m^{(t-1)} - m^{(t)}}$ 恰好将历史所有项的指数基准从 $m^{(t-1)}$ 统一平移至新的全局最大值 $m^{(t)}$：

$$\tilde{O}^{(t)} = \sum_{u=1}^{t} \sum_{j \in \text{block } u} e^{S_{:,j} - m^{(t)}} V_j$$

**最终归一化（$t = T_c$）**：此时 $m^{(T_c)} = m_{\text{global}}$，将 $\tilde{O}^{(T_c)}$ 除以 $\ell^{(T_c)}$：

$$O_i = \frac{\tilde{O}^{(T_c)}}{\ell^{(T_c)}} = \frac{\sum_{j=1}^{S} e^{S_{:,j} - m_{\text{global}}} V_j}{\sum_{j=1}^{S} e^{S_{:,j} - m_{\text{global}}}} = \text{softmax}(S_{i,:})\, V$$

**工程收益**：在原始 FlashAttention-1 中每步都维护已归一化输出 $O^{(t)}$（需在每步乘以 $\ell^{(t-1)}/\ell^{(t)}$ 做昂贵的浮点除法）；**延迟归一化**（也是 FlashAttention-2 与 TPU Pallas Flash/Splash Attention 的核心改进）将内层循环简化为纯乘加运算 `alpha * o_prev + o_curr`，仅在循环结束写回 HBM 前做一次除法，显著释放 VPU 吞吐。

{% enddetails %}

### 3.3 多头注意力（MHA）与分组查询注意力（GQA）的显存视角

现代大模型一方面依赖 **多头注意力**（MHA）在多个独立表征子空间并行建模（如 DeepSeek-V3 采用 $H = 128$ 头，`q, k: bf16[8, 128, 4096, 192]`，`v: bf16[8, 128, 4096, 128]`）；另一方面在推理期广泛采用 **分组查询注意力**（GQA）让多个 Query 头共享同一组 Key/Value 投影，大幅压缩 HBM 中的 KV Cache 体积与访存带宽压力。结合前文 Pallas 在推理侧支撑的 **PagedAttention** 分页机制，你可以用下方交互模拟器直观观察 KV 头数与序列长度如何决定显存预算与并发批大小：

<div class="interactive-widget" data-widget="llmsys-kv-paged"></div>

<div class="intuition-box">
<div class="box-label">动手观察：GQA 与 PagedAttention 如何协同缓解 KV 内存墙</div>

尝试拖动上方滑块对比两组配置：（1）将 `GQA KV Heads` 从 `32`（近似标准 MHA）下调至 `8`（Llama-3-8B GQA 配置），观察每 Token KV 占用直接降至 **1/4**，最大并发请求数同步翻 4 倍；（2）将 `平均序列长度` 拉升至 `16384` 或 `32768`，观察单请求 KV Cache 迅速膨胀至数 GB，此时若没有分页（PagedAttention）消除连续预留碎片、没有 Pallas 指针间接寻址高速读页，推理系统将瞬间撞上显存与带宽双重天花板。

</div>

### 3.4 朴素 Pallas MHA 基准与 Pacchetto LLO 瓶颈诊断

将上述单样本 DeepSeek-V3 MHA（`q/k: [128, 4096, 192]`，`v: [128, 4096, 128]`）用 Pallas 写成 3D Grid 分块核函数，取 `br = 1024, bc = 2048`：

$$\text{grid} = \left(\text{heads},\; \frac{\text{seq\_len}}{b_r},\; \frac{\text{seq\_len}}{b_c}\right) = \left(128,\; \frac{4096}{1024},\; \frac{4096}{2048}\right) = (128,\, 4,\, 2)$$

该朴素 Pallas 内核的基准耗时为 **4.0 ms**（实测精确值 `4.03 ms`），已比 XLA 三核融合（`10.31 ms`）快了 **2.56 倍**。计算其 **MFU（模型算力利用率）**：

- 单头 $QK^\top$ 计算量：$2 \times 4096 \times 192 \times 4096 = 6.442\text{ GFLOPs}$（注：原始讲义第 71 页笔误将单头量级标为 `6.43 TFLOPs`，后续乘以 128 头后单位按 `GFLOPs` 汇总得 `1373.4 GFLOPs = 1.3734 TFLOPs`，最终算力比率完全自洽）
- 单头 $SV$ 计算量：$2 \times 4096 \times 4096 \times 128 = 4.295\text{ GFLOPs}$
- 128 头总计：$128 \times (6.442 + 4.295)\text{ GFLOPs} \approx \mathbf{1.374\text{ TFLOPs}}$
- 实测算力：$1.3734\text{ TFLOPs} / 4.0\text{ ms} = \mathbf{343.35\text{ TFLOP/s}}$，对应 Ironwood 单核 MFU $= 343.35 / 1028.75 \approx \mathbf{33.37\%}$。

**为什么还只有 33%？** 这正是 **Pacchetto**（Google 的 TPU LLO 指令束可视化分析工具，将 LLO Bundle 映射到 Perfetto 时间轴）发挥威力的地方。阅读 Pacchetto Trace 需紧盯三大硬件轨道：

| Trace 轨道位置 | 功能单元（FU） | 关键 LLO 指令 | 典型峰值刻度 | 核心职责与判读要点 |
| :--- | :--- | :--- | :--- | :--- |
| **顶部：ALU** | 向量/标量单元（VPU / XLU） | `vmax`, `vpack`, `vadd`, `vmov` | $\approx 350\text{ OPC}$ | 执行 Softmax 归约、指数、激活函数与数据打包格式化。 |
| **中部：MXU/XLU/EUP** | 矩阵乘法单元与控制流水 | `vmatmul`, `vmatprep`, `vpop`, `vmatpush` | $\approx 400\text{ OPC}$ | 执行 $QK^\top$ 与 $SV$ 核心矩阵乘；理想状态应看到 `vmatmul.mxu0` 与 `vmatmul.mxu1` 同周期水平并发，且下一轮 `vmatprep`/`vmatpush` 严密重叠在当前 `vmatmul` 之上。 |
| **底部：VLD/VST** | 加载/存储单元（LSU） | `vld`, `vst`, `VSTORE.SPILL` | — | 负责 VMEM $\leftrightarrow$ 寄存器文件（VRF）搬运；若计算条带因成簇 `vld/vst` 出现断层，说明遭遇带宽或寄存器瓶颈。 |

打开朴素 MHA 内核的 Pacchetto Trace，五大硬件病灶一览无余：
1. **MXU 间歇性停顿**（Sporadic MXU Stalls）：矩阵单元高频出现空白间隙，说明前端供数饥饿。
2. **向量寄存器 100% 饱和与高频溢出**（`VSTORE.SPILL`）：巨大的 `[1024, 2048]` 中间 $QK^\top$ 分块撑爆了片上向量寄存器文件，迫使编译器频繁插入代价极高的 `VSTORE.SPILL` 指令把临时值挤回慢速 VMEM 再重新加载。
3. **访存碎片化**：`VLOAD/VSTORE` 呈零散断续分布，计算引擎频繁停等访存。
4. **VALU 未能有效隐藏**：Softmax 的向量计算未与 MXU 矩阵乘充分重叠。
5. **缺少稳态高利用率**：仅见短暂波峰，无法维持持续的高 MFU 稳态。

### 3.5 四级微架构精调：从 33.4% 到 50.3% MFU

为了榨干 TPU Ironwood 的硬件潜力，需要结合底层微架构实施四步系统级优化：

#### 优化一：理解双 `256 × 256` MXU 行并行与隐式零填充（192 $\to$ 256）

TPU Ironwood 单核内置 **两套 `[256, 256]` MXU**（MXU 0 与 MXU 1）。处理一个 $Q \in [1024, 192]$ 与 $K^\top \in [192, 2048]$ 的分块乘积时，输出矩阵 $[1024, 2048]$ 被切分为 $4 \times 8 = 32$ 个 `[256, 256]` 硬件瓦片，按 **Q 行维度均分** 以最大化局部性：
- **MXU 0** 负责 $Q$ 的前 512 行（16 个输出瓦片）；
- **MXU 1** 负责 $Q$ 的后 512 行（16 个输出瓦片），两套 MXU 同步流式遍历 $K^\top$ 的 8 个列块（$j = 0 \dots 7$）。

针对 DeepSeek-V3 非 256 整数倍的 $d_{qk} = 192$，LLO 自动执行 **隐式零填充**（Implicit Zero Padding）：
- 一个 `[256, 256]` 的 **增益矩阵寄存器**（Gain Matrix Register, GMR）若全满需要 $32 \times 2 = 64$ 条 `vmatpush` 指令（每条推入一个 `[8, 128]` 向量寄存器块）。
- 由于 $192 = \frac{3}{4} \times 256$，LLO 只需发射 **48 条显式 `vmatpush`** 载入有效权重，剩余 $1/4$ 由 `vmatprep` 硬件指令自动隐式清零，直接省去 **16 条冗余推送指令**！计算完成后，再由 `vpop mrf` 从矩阵结果文件（MRF）弹出至向量寄存器。

#### 优化二：MXU/VALU 零内存寄存器直连流水与 `named_scope` 隐式屏障陷阱

最理想的 Softmax 融合应当让数据 **完全经由寄存器在 MXU 与 VALU 之间流转**，绕开慢速 VMEM：

| 流水阶段 | 核心数学操作 | 硬件单元接力 | 典型 LLO 指令流 | 融合效果 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Softmax 分子准备** | $qk = QK^\top \to M_{\text{curr}}, S_{\text{curr}}$ | MXU $\to$ VALU/XLU | `vmatmul` $\to$ `vpop` $\to$ `vmax` $\to$ `vsub/vexp` | MXU 刚弹出首块 $QK^\top$ 瓦片，VALU 立即求最大值与指数，不等整块算完 |
| **2. 分母 L 项更新** | $\alpha = \exp(M_{\text{prev}} - M_{\text{next}})$<br>$\ell_{\text{next}} = \ell_{\text{curr}} + \alpha \cdot \ell_{\text{prev}}$ | VALU/XLU (+ SALU) | `vsub` $\to$ `vexp` $\to$ `vmul` $\to$ `vadd` | 纯向量/标量运算，与主干 MXU/IO 流程并行隐藏 |
| **3. 输出累加** | $O_{\text{curr}} = S_{\text{curr}} \cdot V$<br>$O_{\text{ref}} \leftarrow \alpha O_{\text{ref}} + O_{\text{curr}}$ | VALU $\to$ MXU $\to$ VALU | `vpack` $\to$ `vmatmul` $\to$ `vpop` $\to$ `vmul` $\to$ `vadd` | VALU 算出的概率立即打包送入 MXU 做 $SV$，结果随即回流 VALU 累加 |

<div class="intuition-box">
<div class="box-label">工程避坑：务必在压测与生产中移除调试用的 <code>jax.named_scope</code></div>

Pacchetto 剖析显示，如果在内核内用 `named_scope` 分别包裹 `QK^T`、`Softmax` 和 `SV` 三个阶段，编译器会将其视为 **强制隐式同步屏障**（Implicit Barrier）：MXU 被迫把整块巨大的 `qk^T` 先全部落盘至慢速 VMEM，再由 VALU 重新读回，彻底破坏了三阶段寄存器直连流水。**仅在定位阶段边界时临时开启 `named_scope`，性能评测时必须移除。**

</div>

#### 优化三：增大外层 I/O 分块 + 内层微块切分（Micro-Tiling `bkv_compute`）

- **调大外层 I/O 分块 $(b_r, b_c)$**：将 `br` 从 `1024` 提升至 `2048`（保持 `bc = 2048`），网格从 `(128, 4, 2)` 减半为 `(128, 2, 2)`，吞吐量从 `343.35` 跃升至 **`408.75 TFLOP/s`**（**+19%**），证实原内核受限于过小的 Q-block；若继续拉大到 `(4096, 4096)` 则超出 VMEM 上限报 OOM。
- **内层微块切分**（`bkv_compute`）：为了兼得“大外块的高 HBM 并发”与“小中间结果的零寄存器溢出”，在内核循环体内将 `[1024, 2048]` 的 $QK^\top$ 计算进一步切分为两段 `[1024, 1024]`（即 $[1024, 192] @ [192, 1024]$，对应 `bkv_compute = 1024` 或 2 次微迭代）。虽然付出极小的标量循环开销，却让中间矩阵完整装入片上向量寄存器，彻底消灭 `VSTORE.SPILL` 停顿。

#### 优化四：最大 Logit 估计（Max Logit Estimate, MLE）绕过 `vmax` 归约

在 Online Softmax 的关键路径上，每块都要执行向量归约 `vmax`（`jnp.maximum`）寻找精确行最大值 $m_{\text{next}}$，这会占用大量 VALU 周期并形成跨列数据依赖。**MLE 策略** 用一个预先确定的安全常数 $c = \text{max\_logit\_estimate}$（例如 `70`）直接替代动态计算的 $m_{\text{next}}$：

$$s_{\text{curr}} = \exp(qk - c), \qquad \ell \leftarrow \ell + \sum_{\text{col}} s_{\text{curr}}, \qquad \tilde{O} \leftarrow \tilde{O} + s_{\text{curr}} V$$

{% details 展开推导：为什么用常数 c 替代行最大值 m_next 依然能得到精确 Softmax？何时失效？ %}

1. **数学不变性**：只要所有 $x_j - c$ 既不发生 FP32 上溢（$x_j - c \lesssim 88.7$，因为 $\ln(\text{FLT\_MAX}) \approx 88.72$），也不发生全行下溢导致分母归零（即 $\max_j x_j - c$ 不至于过负，如 $> -80$），常数平移在分子分母间完全约去：
   $$\frac{e^{x_k - c}}{\sum_j e^{x_j - c}} = \frac{e^{-c} e^{x_k}}{e^{-c} \sum_j e^{x_j}} = \frac{e^{x_k}}{\sum_j e^{x_j}}$$
   更妙的是，由于基准 $c$ 跨所有 KV 块恒定不变，动态重缩放因子 $\alpha = \exp(c - c) = 1$！不仅省去了 `vmax` 归约，连每步对 $\ell_{\text{prev}}$ 和 $\tilde{O}_{\text{prev}}$ 的 $\alpha$ 重缩放乘法也一并消除，彻底解放 VALU。
2. **数值安全边界**：如果某些异常 token 产生极大 Logit（例如配合无 Soft Cap 的长程注意力出现 $x_j > c + 88$），则 $e^{x_j - c}$ 会溢出为 `inf` 导致 `NaN`；若所有 Logit 远小于 $c$（如 $x_j \ll c - 88$），则全行下溢为 `0/0 = NaN`。因此在结合 **Logit Soft Cap**（如将 Logit 软截断到 $[-50, 50]$）或已知上界的模型中启用 MLE（如设 $c = 50\text{–}70$）既绝对安全又收益巨大。

{% enddetails %}

#### 渐进调优全记录（Ironwood 单核，峰值 `1028.75 TFLOP/s`）

| 调优阶段 | 分块尺寸 `(br, bc)` | Grid | 执行耗时 | 实测算力 | MFU 利用率 | 相对基准加速 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| XLA 三核融合基准 | 自动融合 | — | `10.31 ms` | `~133 TFLOP/s` | `~13%` | `0.39×` |
| Pallas 基准 | `(1024, 2048)` | `(128, 4, 2)` | `4.03 ms` | `343.35 TFLOP/s` | **33.37%** | `1.00×` |
| + 调优 Q 分块尺寸 | `(2048, 2048)` | `(128, 2, 2)` | `3.36 ms` | `408.75 TFLOP/s` | **39.73%** | `1.20×` |
| **+ 最大 Logit 估计（MLE）** | **`(2048, 2048)` (MLE)** | **`(128, 2, 2)`** | **`2.64 ms`** | **`520.23 TFLOP/s`** | **50.27%** | **`1.53×`** |
| 过大尺寸（OOM 边界） | `(4096, 4096)` | N/A | N/A | N/A | Memory Limit Exceeded | — |

---

## 四、Splash Attention：块稀疏与 Flash 的终极融合

**Splash Attention = Sparse + Flash Attention**。在因果解码、滑动窗口局部注意力（Local Attention）以及多文档打包（Sequence Packing / Segment IDs）等真实场景中，注意力矩阵的大片区域被掩码置零。普通 Flash Attention 仍会傻傻地把这些全零块搬进 VMEM、送入 MXU 算完再乘以 0；**Splash Attention** 则通过编译期/预处理期构造的 **稀疏执行地图**（`MaskInfo`），让硬件彻底跳过空块，将逻辑稀疏转化为真实的物理加速与功耗下降。

### 4.1 块级稀疏分类与 `MaskInfo` 预处理压缩机制

将二维注意力掩码按 `(bq, bkv)` 划分为网格后，每个块只可能落入三种状态之一：

- **`0`（All-Zero / 全零块）**：整块全被掩码屏蔽 $\to$ **彻底跳过**，零 HBM 加载、零 MXU 计算。
- **`1`（Partial Mask / 部分掩码块）**：跨越掩码边界（如因果主对角线块）$\to$ 正常计算，并施加精细的逐元素掩码。
- **`2`（Full Attention / 全有效块）**：块内全部元素有效（如严格下三角块）$\to$ 直接计算，**完全跳过掩码加载与 `jnp.where` 操作**。

以讲义中的标准示例拆解：**`seq_len = 4096`，分块 `[bq, bkv] = [1024, 2048]`**，整张因果掩码被切分为 $4 \times 2 = 8$ 个宏块：

```text
                KV 块列索引 j
              j = 0        j = 1
            [0..2047]   [2048..4095]
         ┌─────────────┬─────────────┐
  i = 0  │  1 (部分:0)  │  0 (全零跳过) │   Q: [0..1023]
  i = 1  │  1 (部分:1)  │  0 (全零跳过) │   Q: [1024..2047]
  i = 2  │  2 (全有效)  │  1 (部分:0)  │   Q: [2048..3071]
  i = 3  │  2 (全有效)  │  1 (部分:1)  │   Q: [3072..4095]
         └─────────────┴─────────────┘
```

仔细观察这 4 个部分掩码块 `(0,0), (1,0), (2,1), (3,1)`：
- 块 `(0,0)` 与块 `(2,1)` 的有效区域完全一致（都是左半 1024 列为下三角、右半 1024 列全零）—— 归为 **唯一模式 Pattern 0**！
- 块 `(1,0)` 与块 `(3,1)` 的有效区域完全一致（都是左半 1024 列全 1、右半 1024 列为下三角）—— 归为 **唯一模式 Pattern 1**！

因此，预处理函数一次性完成 **剪枝 + 模式去重压缩 + 预取路由生成**，产出驻留在高速 **SMEM** 中的 `MaskInfo` 紧凑元数据（末尾补 `0` 对齐静态长度 8）：

| 元数据数组名 | 示例数值 / 形状 | 存储位置 | 核心作用 |
| :--- | :--- | :--- | :--- |
| `num_active_blocks` | `6`（8 块中跳过 2 块） | SMEM | 动态决定网格长度，仅对活跃块发射执行线程 |
| `block_mask` | `[1, 1, 2, 1, 2, 1, 0, 0]` | SMEM | 指示每个活跃块是 `1`（需要掩码）还是 `2`（全有效，免掩码） |
| `active_rows` | `[0, 1, 2, 2, 3, 3, 0, 0]` | SMEM | 每个活跃块对应的 Q 轴块行坐标 $i$ |
| `active_cols` | `[0, 0, 0, 1, 0, 1, 0, 0]` | SMEM | 每个活跃块对应的 KV 轴块列坐标 $j$ |
| `mask_next` | `[0, 1, 0, 0, 1, 1, 0, 0]` | SMEM | **零延迟预取核心**：提前告知硬件下一个活跃块需要载入哪一份唯一掩码模式，使其在当前计算飞行中异步预取 |
| `partial_mask_blocks` | 形状 `(2, 1024, 2048)` | HBM $\to$ VMEM | 仅存 **2 份去重后的原始掩码模式**，大幅压缩掩码显存占用与带宽 |

### 4.2 Tokamax Splash Attention 调用接口与小序列块尺寸权衡

在 Tokamax 中调用 Splash Attention 仅需构造静态掩码并指定三级分块参数 `SplashConfig`：

```python
import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_kernel as splash
from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_mask as mask_lib

(bs, q_heads, kv_heads) = (8, 128, 128)
(q_seq_len, kv_seq_len) = (4096, 4096)
(qk_head_dim, v_head_dim) = (192, 128)

# 1. 构造因果掩码，make_splash_mha 会在追踪期静态预计算 MaskInfo（本例仅 6/8 活跃块）
mask = mask_lib.make_causal_mask((q_seq_len, kv_seq_len))
config = splash.SplashConfig(
    block_q=1024,
    block_kv=2048,
    block_kv_compute=256,
)
attn_fn = splash.make_splash_mha(mask, is_mqa=False, q_seq_shards=1, config=config)
attn_fn = jax.vmap(attn_fn, in_axes=(0, 0, 0))

# 2. 生成输入并执行（内核内部借 mask_next 零延迟预取掩码元数据）
key, k1, k2, k3 = jax.random.split(jax.random.key(42), 4)
q = jax.random.uniform(k1, (bs, q_heads, q_seq_len, qk_head_dim), dtype=jnp.float32)
k = jax.random.uniform(k2, (bs, kv_heads, kv_seq_len, qk_head_dim), dtype=jnp.float32)
v = jax.random.uniform(k3, (bs, kv_heads, kv_seq_len, v_head_dim), dtype=jnp.float32)
o = attn_fn(q, k, v).block_until_ready()
```

#### 短序列下的因果掩码“甜蜜点”权衡（MFU vs 稀疏剪枝效率）

在较小序列长度（如 $S = 4096$）上启用因果块稀疏，会出现一对尖锐的硬件矛盾：
- **大块**（如 `block_q = block_kv = 2048`）：足以打满 Ironwood 巨大的双 `256 × 256` MXU，硬件 MFU 高，但对角线部分块内的“无效零填充区域”占比极大，做了大量无用功。
- **小块**（如 `512`）：能更精细地贴合下三角边界、跳过更多全零块，但每个块的计算量过小，导致调度与访存开销反客为主，MFU 塌陷甚至退化为访存受限。

{% details 展开推导：因果块稀疏的无效填充比例（Fill-in Overhead）定量公式 %}

设序列长度为 $S$，采用正方形分块 $B_q = B_{kv} = B$，沿每条轴共切分 $n = S / B$ 个块：

1. **理论最小因果有效元素数**：下三角面积 $A_{\text{true}} = \frac{1}{2} S^2$（忽略对角线 $O(S)$ 项）。
2. **块稀疏实际需要计算的活跃块数**：对角线及下三角共 $\frac{n(n+1)}{2}$ 个块，覆盖总面积：
   $$A_{\text{computed}} = \frac{n(n+1)}{2} B^2 = \frac{1}{2} S^2 + \frac{1}{2} S B = A_{\text{true}} \left(1 + \frac{B}{S}\right)$$
3. **无效填充计算占比**（算了之后被掩码置零的元素占实际计算总量的比例）：
   $$\text{Waste Ratio} = \frac{A_{\text{computed}} - A_{\text{true}}}{A_{\text{computed}}} = \frac{B}{S + B}$$

代入 $S = 4096$ 对比：
- 若 $B = 2048$（$n = 2$）：活跃块 $3/4 = 75\%$，相对真实因果计算多做了 **+50%** 无效功（Waste Ratio $= 33.3\%$）。
- 若 $B = 512$（$n = 8$）：活跃块 $36/64 = 56.25\%$，额外计算降至 **+12.5%**（Waste Ratio $= 11.1\%$），但单块面积缩小 16 倍导致 MFU 显著下跌。
- 若 $S = 131{,}072$（128K 长上下文）：即使取超大块 $B = 2048$，额外计算也仅 $B/S = 1.56\%$！因此 **序列越长，大块既享高 MFU 又享近乎完美的稀疏跳过收益**。

{% enddetails %}

### 4.3 Segment IDs 与复合联合掩码（Joint Masking）

在大模型预训练中，为避免短文档填充浪费，通常把多条独立样本首尾拼接成一条定长的 **打包序列**（Packed Sequence），并为每个 token 分配 1D 整数标识 `q_segment_ids` 与 `kv_segment_ids`：

- **身份隔离规则**：查询 $i$ 仅允许关注满足 `q_segment_ids[i] == kv_segment_ids[j]` 的键 $j$，彻底杜绝跨样本信息泄漏。
- **块对角稀疏**（Block-Diagonal Sparsity）：天然在注意力矩阵中形成沿主对角线排布的独立子块，非对角区域整块跳过。
- **复合联合掩码**：通过按位逻辑与（`functools.reduce(jnp.logical_and, masks)`）将 **静态掩码**（如因果/填充）、**动态位置掩码**（如局部滑动窗口）与 **Segment ID 掩码** 统一融合：
  $$M_{\text{joint}}[i, j] = M_{\text{static}}[i, j] \;\land\; M_{\text{dynamic}}(q_{\text{seq}}[i],\, k_{\text{seq}}[j]) \;\land\; \mathbb{I}\!\big(\text{seg}_q[i] = \text{seg}_{kv}[j]\big)$$
  例如 `Local + Segment` 联合掩码会制造极高密度的稀疏对角带，全部烘焙进同一份 `MaskInfo` 稀疏地图中，硬件无需多次求值。

### 4.4 Splash Attention `pallas_call` 架构、地址映射与状态机控制流

Splash Attention 的内核调用精确划分了 **SMEM 标量预取**、**VMEM 张量流** 与 **HBM 残差输出**：

- **并行执行网格**：`grid = (num_q_heads, num_active_blocks)` —— 第一维跨注意力头并行，第二维把稀疏二维块坐标展平为一维线性编号 `grid_idx`（仅遍历 `fwd_mask_info.num_active_blocks[0]` 个活跃块）。
- **6 项 SMEM 预取元数据**（`num_scalar_prefetch = 6`）：在计算线程启动前主动预取至极速 SMEM，包含 `active_rows`、`active_cols`、`mask_next`、`bounds_start`、`bounds_end`、`block_mask`。
- **VMEM 输入张量**：`q`、`k`、`v`、`q_segment_ids`、`kv_segment_ids`、`partial_mask_blocks` 以及 **`q_sequence`**（保存当前 Q 块的全局绝对位置索引；例如全长 $L = 8192$、起始于 2048 的块内存储 `2048, 2049, ..., 4095`，供动态局部/因果掩码实时计算）。
- **线性到二维坐标解包（`_unravel`）**：每个 `BlockSpec` 的 `index_map` 接收 `(h, grid_idx, rows_ref, cols_ref, *refs)`，先查 SMEM 表读出二维块坐标 $i = \text{rows\_ref}[\text{grid\_idx}]$、$j = \text{cols\_ref}[\text{grid\_idx}]$：
  - `q_index_map` 仅用 `(h, i)` 定位 Q 块（忽略 $j$，同一 Q 行遍历多个 KV 列时直接复用 VMEM 里的 Q 块！）；
  - `k_index_map`、`v_index_map` 用 `(h_kv, j)` 定位 K/V 块（天然兼容 MQA/GQA 的 `h_kv` 映射）；
  - `mask_index_map` 查 `mask_next[grid_idx]` 取回对应的 `[bq, bkv]` 压缩局部掩码切片。
- **VMEM 临时累加器与 HBM 残差输出**：
  - VMEM Scratch 缓冲区：`o_scratch`、`m_scratch`、`l_scratch` 跨同一 Q 行的多个 KV 块维持状态。
  - HBM 输出：最终归一化输出 `O`（形状 `(Head, S, d_v)`），以及供反向传播数值稳定重算使用的两份残差 **`LogSumExp`**（$L$ 残差）与 **`MaxLogits`**（$M$ 残差）。

#### `bounds_start` 与 `bounds_end` 驱动的稀疏行生命周期状态机

由于活跃块被压缩成了线性序列 `grid_idx`，同一 Q 块行可能对应 1 个、2 个或任意多个活跃 KV 块。内核如何知道何时清零 VMEM 累加器、何时归一化并写回 HBM？答案正是预计算好的两个布尔数组 `bounds_start` 和 `bounds_end`！对照前文 4×2 因果分块示例（6 个活跃块，索引 `0..5`）：

| `grid_idx` | `0` | `1` | `2` | `3` | `4` | `5` | `6`（填充） | `7`（填充） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`active_rows`（Q 块行）** | `0` | `1` | `2` | `2` | `3` | `3` | `0` | `0` |
| **`active_cols`（KV 块列）** | `0` | `0` | `0` | `1` | `0` | `1` | `0` | `0` |
| **`bounds_start`（触发初始化）** | **T** | **T** | **T** | F | **T** | F | T | F |
| **`bounds_end`（触发归一化写回）** | **T** | **T** | F | **T** | F | **T** | F | T |
| **`block_mask`（1=部分 / 2=全有效）** | `1` | `1` | `2` | `1` | `2` | `1` | `0` | `0` |

内核控制流因此收敛为极其干净的三段式结构：
1. **初始化（Init）**：`@pl.when(should_initialize)`（由 `bounds_start[grid_idx]` 触发）在 VMEM 中初始化 `O, L, M` 临时累加器（如 Row 0 在 `0`、Row 1 在 `1`、Row 2 在 `2`、Row 3 在 `4` 触发）。
2. **累加循环（Accumulation Loop）**：根据 `block_mask_ref[grid_idx]` 分流 —— 若为 `2`（`should_not_mask = True`）直接做无掩码高速累加；若为 `1`（`should_not_mask = False`）则施加逐元素掩码后再累加（如 Row 2 在 `grid_idx=2` 免掩码、`grid_idx=3` 施加掩码）。
3. **最终写回（Final Write）**：`@pl.when(should_write)`（由 `bounds_end[grid_idx]` 触发）执行唯一一次延迟归一化除法，将完成的 `O`、`logsumexp` 和 `max_logits` 从 VMEM 写回 HBM（Row 0/1 立即结束写回，Row 2 在 `3` 写回，Row 3 在 `5` 写回）。

### 4.5 Splash Attention 七步内核主体与 Logit Soft Capping

下面完整呈现 Splash Attention 累加循环内部的 **七步核心代码**（含掩码联合与 Logit 软截断）：

```python
# 1. Logits 计算（MXU，累加器保持 FP32 精度）
qk = jax.lax.dot_general(q, k, qk_dims, preferred_element_type=jnp.float32)

# 2. 软截断与联合掩码（可选 Soft Cap + 静态/动态/Segment ID 三合一掩码）
#    cap_logits(qk):
#      logits = jnp.tanh(qk / attn_logits_soft_cap) * attn_logits_soft_cap
#    mask = functools.reduce(jnp.logical_and, masks)
#    qk = jnp.where(mask, cap_logits(qk), mask_value)
qk = apply_mask_and_soft_cap(qk)

# 3. 更新行最大 Logit（若开启 MLE 则直接以常数替代此步）
m_curr = qk.max(axis=-1)[:, None]
m_next = jnp.maximum(m_prev, m_curr)

# 4. 稳定化指数分子与当前块局部和（借助 pltpu.repeat 对齐硬件 lane 广播）
s_curr = jnp.exp(qk - pltpu.repeat(m_next, bkv_repeats, axis=1))
l_curr = jax.lax.broadcast_in_dim(s_curr.sum(axis=-1), l_prev.shape, (0,))

# 5. 计算重缩放系数 alpha 并更新运行分母
alpha = jnp.exp(m_prev - m_next)
l_next = l_curr + alpha * l_prev

# 6. 当前分块加权值投影（MXU 执行 S_curr @ V）
o_curr = jax.lax.dot_general(s_curr, v, sv_dims)

# 7. 输出累加器动态重缩放与原地更新（无除法！）
alpha_o = pltpu.repeat(alpha, head_dim_v_repeats, axis=1)[..., :o_scratch_ref.shape[-1]]
o_scratch_ref[:] = alpha_o * o_scratch_ref[:] + o_curr
```

其中 **Logit Soft Capping**（广泛应用于 Gemma-2 等模型，防止注意力 Logit 爆炸并稳定训练）：

$$\text{cap}(x) = c \cdot \tanh\!\left(\frac{x}{c}\right)$$

具有两个优良数学性质：（1）当 $|x| \ll c$ 时，由泰勒展开 $\tanh(u) \approx u$ 知 $\text{cap}(x) \approx x$，保持线性保真；（2）当 $|x| \to \infty$ 时平滑饱和至 $\pm c$，不仅抑制梯度震荡，更为前文 **Max Logit Estimate（MLE）** 提供了严格可证明的数学上界（取 `max_logit_const` $\ge c$ 即可确保绝不溢出！）。

### 4.6 DeepSeek-V3 实战张量解剖、128-Lane 向量对齐与全套优化全景

在 DeepSeek-V3 尺度（`bs=8, heads=128, seq_len=4096, d_qk=192, d_v=128`）上配置 `block_q = 2048, block_kv = 2048, block_kv_compute = 2048`（沿 4096 序列仅划分 2×2 共 4 块），导出的 Custom Call 关键张量形状揭示了一个极易被忽视的硬件级巧思：

- `q`: `bf16[8, 128, 4096, 192]`，`k`: `bf16[8, 128, 4096, 192]`，`v`: `bf16[8, 128, 4096, 128]`
- `block_mask`: `s8[4]`，`mask_next`: `s8[4]`（仅 4 字节级元数据！）
- **`Logsumexp`: `f32[8, 128, 4096, 128]`** —— 为什么本该是标量向量 `[8, 128, 4096]` 的 `Logsumexp` 多出了一个尾维度 **`128`**？

<div class="intuition-box">
<div class="box-label">硬件向量对齐（Hardware Vector Alignment）：从 <code>(bq,)</code> 填充到 <code>(bq, 128)</code></div>

TPU 向量内存总线与 VREG 的物理宽度是 **`NUM_LANES = 128`**（每个寄存器为 $8 \times 128$）。如果把每行一个标量的统计量 $M, L$ 按紧凑形状 `(bq,)` 存储，读写时无法对齐 128-lane 向量总线，会退化成大量低效的标量访存与跨 lane 重排；将其填充广播为 `(bq, 128)` 后，就能用 **单条对齐的向量访存指令** 整行吞吐，并且在计算 `qk - m_next` 时直接通过高效的 `pltpu.repeat` 复制匹配，以微小的 VMEM 空间换取显著的带宽与指令效率提升。

</div>

汇总 Splash Attention 的 **七大系统级优化技术全景**：

| 优化类别 | 技术名称 | 核心工程目的 |
| :--- | :--- | :--- |
| **I/O 与分块** | 块级流水计算（Block-Wise Processing） | 以 `(bq, bkv)` 分块计算 $Q \times KV$，绝不在 HBM 中物化 $O(S^2)$ 完整注意力矩阵 |
| **I/O 与分块** | 外块调优 + 微块切分（Micro-Tiling） | 将 `bq, bkv` 推至 VMEM 上限以拉满 HBM 并发，再以 `bkv_compute` 细分子块确保中间结果完全驻留向量寄存器、消除 `VSTORE.SPILL` |
| **稀疏加速** | 稀疏执行地图（`MaskInfo`） | 一次预处理生成驻留 SMEM 的 `active_rows / cols / block_mask / mask_next`，跳过全部全零块并零延迟预取压缩局部掩码 |
| **稀疏加速** | 联合掩码（Joint Masking） | 通过逻辑与将因果、动态滑动窗口与 Segment ID 合并为单一稀疏执行路径，防跨样本泄漏并叠加稀疏度 |
| **数值稳定与算术** | Online Softmax 与延迟归一化 | 跨分块维护 `M, L` 残差并以 $\alpha$ 动态重缩放，将昂贵除法推迟到全行结束时执行一次 |
| **数值稳定与算术** | 最大 Logit 估计（MLE） | 用安全常数替代动态行最大值归约 `vmax`，从关键路径移除复杂向量归约指令，大幅拉高 VALU/MXU 吞吐 |
| **硬件对齐** | 128-Lane 向量总线对齐 | 将标量累加缓冲 `M, L` 从 `(bq,)` 填充为 `(bq, 128)` 对齐 `NUM_LANES`，将零散标量读写转为单次高速向量事务 |

反观未调优的 Splash Attention Pacchetto Trace（`seq_len = 4096, bq = 1024, bkv = 1024, bkv_compute = 1024`）：MXU 条带中依然存在明显空隙、无法维持 100% 稳态饱和，根因仍是 `bkv_compute = 1024` 叠加多组掩码状态导致向量寄存器压力过高，引发间歇性 `VLOAD:FILL` 与致命的 `VSTORE:SPILL`——这也正是下一节五项实战优化实验要逐一攻克的目标。

---

## 五、五步实战调优指南与工程自检

### 5.1 讲义 5 项进阶调优实验清单

| 步骤 | 调优开关 / 参数 | 硬件层机制与预期观测 |
| :--- | :--- | :--- |
| **1** | **外块 + 微块黄金配比**：`bq = 2048, bkv = 2048, bkv_compute = 512` | 大外块保 HBM$\leftrightarrow$VMEM 吞吐与小网格，小计算块 `512` 释放 VRF 寄存器压力，检查 Pacchetto Trace 中 `VSTORE:SPILL` 显著消退、MXU 稳态条带趋于连续。 |
| **2** | **开启算术简化（MLE）**：设置 `max_logit_const = 70` | 绕过内层循环的动态 `vmax` 向量归约与 $\alpha$ 重缩放，观察 VALU 压力大幅下降、端到端 MFU 跃升。 |
| **3** | **启用以 2 为底指数**：设置 `use_base2_exp = True` | 用硬件原生单周期/低延迟指令 `exp2`（`vpow2`）替代自然指数 `exp`（利用恒等式 $e^x = 2^{x \log_2 e}$，将常数 $\log_2 e \approx 1.442695$ 预先合并进 $Q$ 的缩放系数 $1/\sqrt{d_k}$ 中零成本执行！），加速内核中执行最频繁的非线性算子。 |
| **4** | **以算代存的稀疏权衡**：禁用 `partial_mask_blocks` 传输，改用位置索引动态生成掩码 | 不再从 HBM 搬运巨大的 `[num_patterns, bq, bkv]` 掩码张量，改由 `q_sequence` / `k_sequence` 在 VALU 上实时比较生成因果/局部掩码，用富余的向量算力换取宝贵的 HBM/VMEM 带宽。 |
| **5** | **长序列扩展验证**：在 `16K`、`32K`、`128K` 序列长度下剖析性能 | 验证随着序列拉长，大块因果填充浪费率 $B/(S+B)$ 趋近于 0，Splash Attention 的稀疏剪枝收益与稳态 MFU 随长度单调攀升。 |

### 5.2 工程自检思考题

{% details 自检 1：为什么在 Splash Attention 里开启 `use_base2_exp = True` 能近乎免费地加速指数运算？ %}

**解析**：
TPU VPU 的超越函数扩展单元（EUP）原生支持以 2 为底的指数指令 `vpow2.f32`，计算自然指数 $e^x$ 实际上要拆成 `vmul(x, log2(e))` + `vpow2`。在注意力计算中，$QK^\top$ 本来就需要乘以缩放因子 $s = 1/\sqrt{d_k}$；开启 `use_base2_exp = True` 后，只需在内核入口将缩放因子预先合并为 $s' = \frac{\log_2 e}{\sqrt{d_k}}$（直接乘在维度小得多的 $Q$ 矩阵上，成本几乎为零），内层 $b_q \times b_{kv}$ 矩阵上就可以直接发射单条 `vpow2` 指令，省去对整个二维分数块执行百万次额外乘法！

{% enddetails %}

{% details 自检 2：在 3D 矩阵乘与 Splash Attention 中，如何判断何时该把 `bkv_compute` 调小，何时该把 `bq / bkv` 调大？ %}

**解析**：
两类尺寸分别控制 **两层不同的硬件存储边界**：
- **`bq, bkv`（外层 I/O 宏块）** 控制 **HBM $\leftrightarrow$ VMEM** 的 DMA 并发与网格总迭代次数。如果 Pacchetto / XProf 显示核调用开销大、DMA 延迟藏不住，且 VMEM 仍有富余空间，就应 **调大 `bq, bkv`** 直至逼近 VMEM 上限（但避免 OOM）。
- **`bkv_compute`（内层计算微块）** 控制 **VMEM $\leftrightarrow$ VRF（向量寄存器）** 的瞬时工作集。一旦在 Pacchetto Trace 中看到频繁的 `VSTORE.SPILL` 与 `VLOAD:FILL`（寄存器压力达 100%）导致 MXU 出现断层气泡，就应 **保持外层大块不变，单独调小 `bkv_compute`**（如从 `2048` 降至 `1024` 或 `512`），消除溢出而不牺牲 HBM 搬运效率。

{% enddetails %}

{% details 自检 3：为什么 `MaskInfo` 要放进 SMEM 而不是 HBM 或 VMEM，且 `mask_next` 为什么能实现“零延迟预取”？ %}

**解析**：
1. `active_rows`、`active_cols`、`block_mask`、`mask_next`、`bounds_start`、`bounds_end` 均是长度等于活跃块数的极小 1D 标量控制数组，且每轮迭代开始前都要由标量单元读取来计算 `index_map` 地址与控制分支；通过 `num_scalar_prefetch=6` 提前常驻 **SMEM**（标量专属 SRAM），标量单元可在极低延迟下直接取址，完全不抢占 HBM 或 VMEM 通道。
2. 在异步流水线里，当硬件正在计算当前活跃块 `grid_idx` 时，DMA 引擎必须已经知道 **下一个** 活跃块所需的局部掩码是哪一份模式。`mask_next` 提前把这一查表结果编成线性序列存好，让 `mask_index_map` 在当前计算进行的同时就能触发下一块 `partial_mask_blocks` 的异步预取，从而将掩码加载延迟彻底隐藏在 MXU 计算周期之内。

{% enddetails %}

### 5.3 延伸阅读与开源代码索引

- **FlashAttention 系列论文**：FlashAttention-1（[arXiv:2205.14135](https://arxiv.org/abs/2205.14135)）、FlashAttention-2、FlashAttention-3（GPU 侧深度解析见 [Lecture 19](../lec19-flashattention/)）。
- **图示参考**：[FlashAttention 算法与 IO 剖析博客](https://insujang.github.io/2024-01-21/flash-attention/)。
- **生产级 Pallas 内核源码**：
  - [OpenXLA Tokamax 主仓库](https://github.com/openxla/tokamax)
  - [TPU Splash Attention Pallas 实现](https://github.com/openxla/tokamax/tree/main/tokamax/_src/ops/experimental/tpu/splash_attention)
  - [vLLM TPU-Inference Ragged Paged Attention v3](https://github.com/vllm-project/tpu-inference/tree/main/tpu_inference/kernels/ragged_paged_attention/v3)

<div class="takeaway">
<div class="box-label">全章核心总结与工程坐标</div>

1. **打破 XLA 抽象天花板**：标准 XLA 融合在长序列多头注意力下被迫将 $O(S^2)$ 矩阵反复落盘 HBM（70%+ 带宽饱和、不足 25% FLOPs）；Pallas 绕过 HLO 经 `Mosaic MLIR → LLO` 下沉，把时间流调度与 VMEM 驻留权交还工程师，同时把 `T(8, 128)` 空间布局留给后端。
2. **两级分块与异步流水是 TPU 高效内核的基石**：`Grid + BlockSpec` 管理 HBM$\leftrightarrow$VMEM 宏分块与乒乓双缓冲（必要时以 `pltpu.emit_pipeline` / 手动 DMA 精细重叠）；增大宏块缩小网格可带来数倍加速（`512³ → 1024³` 提速 2.75×），而无重叠的同步 DMA 会将利用率打回 23.4%。
3. **微架构级协同调优决定 MFU 上限**：结合分块 Online Softmax、延迟归一化、外块调优（`2048×2048`）、内层微块切分（`bkv_compute` 消灭 `VSTORE.SPILL`）、寄存器直连流水（压测去 `named_scope`）以及 Max Logit Estimate（绕过 `vmax`），可将 TPU Ironwood 注意力 MFU 从 XLA 的 ~13% 一路拉升至 **50.27%**。
4. **Splash Attention 将结构稀疏转化为物理加速**：通过一次预处理的 SMEM 稀疏地图 `MaskInfo`（剪枝全零块 + 去重局部掩码 + `mask_next` 零延迟预取）、Segment ID 联合掩码、`bounds_start/end` 稀疏行状态机以及 128-lane 向量对齐，在长上下文与打包序列场景中同时兑现高算力密度与稀疏跳过收益。

</div>
