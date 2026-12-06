<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 计算访存比与 Roofline 瓶颈</div>
    <p>量化 A100 上朴素矩阵乘法的 0.25 FLOP/B 访存瓶颈，建立算术强度与硬件带宽的定量模型。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · 共享内存分块（Tiling）</div>
    <p>利用片上 Shared Memory 将全局访存量降低 $T$ 倍，并通过双阶段同步与资源占用分析确定最优分块。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · 访存并行与 Bank 冲突消除</div>
    <p>剖析 DRAM Burst 合并访存机制，以矩阵转置为例演示共享内存中转与 <code>+1</code> 填充消除 32-way Bank 冲突。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · 稀疏矩阵 CSR 与 cuBLAS</div>
    <p>掌握 CSR 格式下的 SpMV CUDA 核函数及其瓶颈，以及生产级线性代数库 cuBLAS 的核心 API 与列主序约定。</p>
  </div>
</div>

本讲聚焦 GPU 算子性能优化的四项核心技术：**分块计算**（Tiling）、**内存并行性优化**（Memory Parallelism）、**稀疏矩阵乘法**（Sparse Matrix Multiplication）以及 **cuBLAS** 高性能线性代数库。前序基础见 [Lecture 02 · GPU 编程基础](../lec02-gpu-programming/)，配套编码实战见 [Assignment 1 · CUDA 编程](../hw1-cuda/)。

---

## 一、为什么 GPU 算子常受限于显存带宽？

GPU 具备极高的峰值浮点算力，但实际吞吐量往往并非由计算单元决定，而是受制于从全局显存（Global Memory / HBM）搬运数据的速率。以 **NVIDIA A100 80G PCIe** 为基准，其核心硬件指标如下：

| 硬件指标（A100 80G PCIe） | 峰值规格 | 换算基准 |
| :--- | :--- | :--- |
| FP32 峰值算力 | 19.5 TFLOPS | $19{,}500\text{ GFLOP/s}$ |
| Tensor Float 32（TF32）峰值算力 | 156 TFLOPS | $156{,}000\text{ GFLOP/s}$ |
| 全局显存带宽（Global Memory Bandwidth） | 1,935 GB/s | $1.935\text{ TB/s}$ |

### 1. 计算访存比（CGMA）与 Roofline 模型

衡量一个核函数是受限于算力还是显存带宽的核心指标是 **计算访存比**（Compute-to-Global-Memory-Access Ratio，简称 CGMA，亦称算术强度 Arithmetic Intensity）：

<div class="formula-card">
<div class="box-label">核心指标 · 计算访存比与 Roofline 上界</div>

$$
\text{CGMA} = \frac{\text{总浮点运算次数（FLOPs）}}{\text{全局显存读写总字节数（Bytes）}} \quad [\text{FLOP/B}]
$$

$$
P_{\text{attainable}} = \min\!\left(P_{\text{peak}},\; \text{BW}_{\text{mem}} \times \text{CGMA}\right)
$$

当 $\text{CGMA} < I_{\text{ridge}} = \dfrac{P_{\text{peak}}}{\text{BW}_{\text{mem}}}$ 时，程序处于 **访存受限区间**（Memory-Bound）；只有当 $\text{CGMA} \ge I_{\text{ridge}}$ 时，程序才可能进入 **计算受限区间**（Compute-Bound）。

</div>

{% details 展开推导：A100 80G PCIe 的 Roofline 拐点（Ridge Point）计算 %}

硬件拐点 $I_{\text{ridge}}$ 表示每从全局显存搬运 1 字节数据，至少需要完成多少次浮点运算才能喂饱计算单元：

1. **FP32 标量算力拐点**：
   $$
   I_{\text{ridge}}^{\text{FP32}} = \frac{19.5 \times 10^{12}\text{ FLOP/s}}{1935 \times 10^{9}\text{ B/s}} = \frac{19500}{1935} \approx 10.08\text{ FLOP/B}
   $$
2. **TF32 Tensor Core 算力拐点**：
   $$
   I_{\text{ridge}}^{\text{TF32}} = \frac{156 \times 10^{12}\text{ FLOP/s}}{1935 \times 10^{9}\text{ B/s}} = \frac{156000}{1935} \approx 80.62\text{ FLOP/B}
   $$

这意味着在 A100 PCIe 上，一个 FP32 核函数的 CGMA 若低于 $10.08\text{ FLOP/B}$，无论指令调度多么完美，其有效算力都不可能打满 19.5 TFLOPS；若目标是 TF32 Tensor Core，则需达到 $80.62\text{ FLOP/B}$ 以上。

{% enddetails %}

### 2. 案例诊断：朴素矩阵乘法（Naive MatMul）

考虑两个 $N \times N$ 单精度浮点矩阵相乘 $C = A \times B$（课件中结果矩阵亦记作 $P$）。采用最直接的 2D 网格映射，每个线程独立计算输出矩阵的一个元素，例如使用 $2 \times 2$ 个线程块、每块 $2 \times 2$ 个线程覆盖 $4 \times 4$ 的输出矩阵：

```cuda
dim3 dimBlock(2, 2);
dim3 dimGrid(2, 2);
```

对应的朴素 CUDA 核函数实现如下：

```cuda
__global__ void MatMulKernel(float *a, float *b, float *c, int N) {
    // Compute each thread's global row and col index -> output: (i, j)
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || col >= N) return;

    float Pvalue = 0.0;
    for (int k = 0; k < N; k++) {
        Pvalue += a[row * N + k] * b[k * N + col];
    }
    c[row * N + col] = Pvalue;
}
```

逐行审视内层循环 `Pvalue += a[row * N + k] * b[k * N + col];` 的单次迭代开销：

- **浮点运算**：1 次 FP32 乘法 + 1 次 FP32 加法 = **2 FLOPs**。
- **全局显存读取**：读取 `a[row * N + k]`（4 B）和 `b[k * N + col]`（4 B）= **8 Bytes**。
- **计算访存比**：
  $$
  \text{CGMA}_{\text{naive}} = \frac{2\text{ FLOPs}}{2 \times 4\text{ Bytes}} = 0.25\text{ FLOP/B}
  $$

将这一数值代入 A100 80G PCIe 的显存带宽上界，即可得出朴素实现的理论性能天花板：

$$
P_{\text{naive}} = 1935\text{ GB/s} \times 0.25\text{ FLOP/B} = 483.75\text{ GFLOP/s}
$$

- 仅占 A100 FP32 峰值算力（19.5 TFLOPS）的 **2.48%**（$483.75 / 19500 \approx 2.48\%$）。
- 仅占 A100 TF32 峰值算力（156 TFLOPS）的 **0.3%**（$483.75 / 156000 \approx 0.31\%$）。

{% details 展开推导：计入结果写回后的全局精确 CGMA %}

对完整的 $N \times N$ 矩阵乘法：
- **总计算量**：输出有 $N^2$ 个元素，每个元素执行 $N$ 次乘加，共 $2N^3$ 次浮点运算。
- **总全局显存访存量**（不计 L1/L2 缓存命中）：每个线程读 $2N$ 个 `float`（$8N$ 字节）并写回 1 个 `float`（4 字节），全部 $N^2$ 个线程合计读写 $8N^3 + 4N^2$ 字节。
- **精确 CGMA**：
  $$
  \text{CGMA}_{\text{exact}}(N) = \frac{2N^3}{8N^3 + 4N^2} = \frac{1}{4 + 2/N} \xrightarrow{N \to \infty} 0.25\text{ FLOP/B}
  $$

当 $N$ 较大时，最终写回 $C$ 的 $4N^2$ 字节可忽略不计，全局 CGMA 严格收敛至 $0.25\text{ FLOP/B}$。

{% enddetails %}

### 3. 硬件根源：存储层次与指令延迟鸿沟

朴素核函数算力利用率不足 2.5% 的底层原因，在于 GPU 内部不同存储层级的访问延迟相差两个数量级：

| 存储层级 | 硬件位置 | 典型访问延迟 | 说明 |
| :--- | :--- | :--- | :--- |
| **寄存器**（Registers） | SM 片上 | $\approx 1$ cycle | 速度最快，线程私有 |
| **共享内存**（Shared Memory） | SM 片上 | $\approx 5$ cycles | 线程块内共享，软件可显式控制 |
| **L1 缓存 / 常量缓存**（L1 / Constant Cache） | SM 片上 | $\approx 5$ cycles | 硬件自动管理（常量缓存针对只读广播优化） |
| **L2 缓存**（L2 Cache） | 跨 SM 芯片共享 | 数十至上百 cycles | 所有 SM 共享的片上缓存层 |
| **全局显存**（Global Memory / HBM） | 片外显存 | $\approx 500$ cycles | 容量大（如 80 GB），延迟最高 |

从 PTX 汇编视角观察一行最简单的向量加法 `C[i] = A[i] + B[i];`：

```ptx
ld.global.f32 %f1, [%rd1];   // 读取 A[i]：约 500 cycles
ld.global.f32 %f2, [%rd2];   // 读取 B[i]：约 500 cycles
add.f32       %f3, %f1, %f2; // 执行 FP32 加法：约 1 cycle
st.global.f32 [%rd3], %f3;   // 写回 C[i]
```

两次全局显存加载各自消耗约 500 个时钟周期，而真正的浮点加法仅耗时约 1 个时钟周期。数据搬运耗时远超算术运算本身。

### 4. CUDA 设备内存模型与变量声明规范

CUDA 将上述硬件存储层级抽象为五类变量作用域与生命周期模型：

| CUDA 变量声明 | 存储位置（Memory） | 作用域（Scope） | 生命周期（Lifetime） | 典型用途 |
| :--- | :--- | :--- | :--- | :--- |
| `int var;` | Register（寄存器） | Thread（单线程） | Grid（核函数执行期） | 循环计数器、累加器 `Pvalue` |
| `int varArr[N];` | Local（局部内存） | Thread（单线程） | Grid（核函数执行期） | 寄存器溢出或动态索引的私有数组（物理位于全局显存/缓存） |
| `__device__ __shared__ int SharedVar;` | Shared（共享内存） | Block（线程块） | Grid（线程块执行期） | 分块缓存 `As`/`Bs`、块内数据交换 |
| `__device__ int GlobalVar;` | Global（全局内存） | Grid（全网格） | Application（整个应用） | 输入/输出张量与模型权重 |
| `__device__ __constant__ int constVar;` | Constant（常量内存） | Grid（全网格） | Application（整个应用） | 只读超参数与卷积核等全网格广播数据 |

> 注：在核函数内部声明共享内存时，`__shared__` 已隐含设备端属性，通常简写为 `__shared__ float As[...]`。

---

## 二、核心加速技术一：共享内存分块（Tiling）

观察 $C = A \times B$ 的访存模式可以发现巨大的 **数据复用机会**（Data Reuse）：计算输出矩阵 $C$ 同一行的 $N$ 个线程，全部重复读取了 $A$ 的同一行；计算 $C$ 同一列的 $N$ 个线程，全部重复读取了 $B$ 的同一列。朴素实现中，每个线程各自从延迟高达 500 cycles 的全局显存重复拉取这些完全相同的数据。

### 1. 分块矩阵乘法的分阶段执行机制

**分块**（Tiling）的核心思想是将矩阵划分为边长为 $T = \text{TILE\_WIDTH}$ 的子块（Tile），让一个 $T \times T$ 的线程块协同完成对应 $T \times T$ 输出子块的计算，将内积维度 $N$ 切分为 $N / T$ 个连续阶段（Phase）：

1. **阶段加载（Load Tile）**：线程块内所有 $T \times T$ 个线程并发协作，每个线程从全局显存加载 1 个 $A$ 子块元素到共享内存 `As`，加载 1 个 $B$ 子块元素到共享内存 `Bs`。
2. **加载后同步（Barrier 1）**：调用 `__syncthreads()`，确保整个线程块所需的 `As` 与 `Bs` 元素全部写入共享内存，避免 **写后读（RAW）数据竞争**。
3. **块内乘积累加（Compute Partial Sum）**：每个线程仅访问片上共享内存（约 5 cycles），执行长度 $T$ 的点积并将结果累加到线程私有寄存器 `Cvalue` 中。
4. **计算后同步（Barrier 2）**：再次调用 `__syncthreads()`，确保所有线程都已读完当前 `As` 与 `Bs`，防止跑得快的线程进入下一阶段覆盖共享内存，避免 **读后写（WAR）数据竞争**。
5. **沿 $k$ 维滑窗迭代**：重复步骤 1–4 共 $N / T$ 次，最后每个线程将寄存器中的最终结果 `Cvalue` 一次性写回全局显存 `d_C`。

<div class="intuition-box">
<div class="box-label">工程关键点 · 为什么循环内必须有两次 __syncthreads()？</div>

- **第一次同步（加载之后、计算之前）**：防止线程 $u$ 开始读取 `As[ty][k]` 时，负责加载该元素的线程 $v$ 尚未完成全局内存读取（RAW 冒险）。
- **第二次同步（计算之后、下一轮加载之前）**：防止已算完当前子块的线程 $u$ 提前进入下一轮 `ph + 1` 并覆写 `As`/`Bs`，导致滞后的线程 $v$ 在当前轮次读到下一轮的新数据（WAR 冒险）。

去掉任意一个 `__syncthreads()` 都会导致竞态错误。

</div>

### 2. 分块矩阵乘法完整 CUDA 实现

以下为课程直播编码示范的核心内核（参考仓库代码：`cuda_acceleration_demo/matmul_tile.cu`，[GitHub 源码](https://github.com/llmsystem/llmsys_code_examples/blob/main/cuda_acceleration_demo/matmul_tile.cu)）：

```cuda
#define TILE_WIDTH 2

__global__ void MatMulTiledKernel(float* d_A, float* d_B, float* d_C, int N) {
    __shared__ float As[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Bs[TILE_WIDTH][TILE_WIDTH];

    // Determine the row and col of the C element to be calculated for the thread
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float Cvalue = 0;

    for (int ph = 0; ph < N / TILE_WIDTH; ++ph) {
        // 协同加载当前阶段的 Tile 到共享内存
        As[threadIdx.y][threadIdx.x] = d_A[row * N + ph * TILE_WIDTH + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = d_B[(ph * TILE_WIDTH + threadIdx.y) * N + col];
        __syncthreads();

        // 在片上共享内存中完成局部乘积累加
        for (int k = 0; k < TILE_WIDTH; ++k) {
            Cvalue += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }

    d_C[row * N + col] = Cvalue;
}
```

> **工程边界说明**：上述教学代码假设 $N$ 能被 `TILE_WIDTH` 整除（且演示时设 `TILE_WIDTH = 2`）。在通用生产内核中，循环上界应写作 `(N + TILE_WIDTH - 1) / TILE_WIDTH`，并在加载 `As`/`Bs` 时对越界坐标填 `0.0f`，写回 `d_C` 前检查 `row < N && col < N`。

### 3. 分块带来的计算访存比提升推导

<div class="formula-card">
<div class="box-label">核心定理 · Tiling 的流量压缩与 CGMA 放大公式</div>

设分块边长为 $T = \text{TILE\_WIDTH}$，则单阶段内整个线程块执行：
- **全局显存读取量**：加载 `As`（$T^2$ 个 `float`）和 `Bs`（$T^2$ 个 `float`），共 $2T^2 \times 4 = 8T^2\text{ Bytes}$。
- **浮点运算量**：$T^2$ 个线程各执行 $T$ 次乘加（$2T$ FLOPs），共 $2T^3\text{ FLOPs}$。

因此，分块后的计算访存比严格放大了 $T$ 倍：

$$
\text{CGMA}_{\text{tiled}} = \frac{2T^3\text{ FLOPs}}{8T^2\text{ Bytes}} = 0.25\,T \quad [\text{FLOP/B}]
$$

</div>

{% details 展开推导：需要多大的 TILE_WIDTH 才能脱离 A100 显存瓶颈？ %}

1. **全局总访存对比**：输出矩阵共有 $(N/T)^2$ 个线程块，每个线程块经历 $N/T$ 个阶段，每阶段读取 $8T^2$ 字节：
   $$
   \text{Total Global Reads}_{\text{tiled}} = \left(\frac{N}{T}\right)^2 \cdot \frac{N}{T} \cdot 8T^2 = \frac{8N^3}{T}\text{ Bytes}
   $$
   相比朴素版本的 $8N^3$ 字节，全局显存读取量精确缩减为原来的 $1/T$。

2. **A100 80G PCIe 达峰所需分块尺寸**：
   - 令 $0.25T \ge I_{\text{ridge}}^{\text{FP32}} \approx 10.08 \implies T \ge 40.3$。
   - 若取常见线程块上限 $T = 32$（每块 $32 \times 32 = 1024$ 线程），则：
     $$
     \text{CGMA}_{T=32} = 0.25 \times 32 = 8\text{ FLOP/B}
     $$
     此时带宽上界吞吐跃升至 $1935 \times 8 = 15.48\text{ TFLOPS}$（达到 FP32 峰值的 **79.4%**，相比朴素版本的 2.48% 提升 **32 倍**）。
   - 若要进一步跨越 FP32（10.08 FLOP/B）甚至 TF32（80.62 FLOP/B）拐点，单纯扩大单线程负责 1 个元素的 2D 线程块已触及每块最大 1024 线程的硬件限制，工程上需结合 **线程粗化**（Thread Coarsening / Register Tiling，每线程计算 $m_r \times n_r$ 微子块）与 Tensor Core 矩阵指令。

{% enddetails %}

---

## 三、硬件资源限制与占用率权衡（Memory Restrictions）

能否无限制增大 `TILE_WIDTH` 来换取更高的 CGMA？答案是否定的。每个流式多处理器（SM）上的 **寄存器文件**（Register File）与 **共享内存**（Shared Memory）容量严格有限，决定了并发驻留线程块数量（Occupancy）。

### 1. NVIDIA A100 与 H100 片上资源对比

| 硬件参数 | NVIDIA H100 | NVIDIA A100 | 架构演进意义 |
| :--- | :--- | :--- | :--- |
| FP32 峰值算力 | 67 TFLOPS | 19.5 TFLOPS | FP32 吞吐提升约 $3.44\times$ |
| 显存规格 | 80 GB HBM3 | 80 GB HBM2e | HBM 代际升级 |
| 显存带宽 | 3.35 TB/s | 2 TB/s（注：SXM4 约 2 TB/s，PCIe 为 1,935 GB/s） | 带宽提升约 $1.68\times$ |
| SM 数量 | 132 | 104（注：课件标注值；完整 GA100 SXM4 商用 SKU 为 108） | 并行计算阵列扩大 |
| 单 SM 共享内存 | 256 KB（含 L1 统一片上缓存池） | 192 KB（含 L1 统一片上缓存池） | 支持更大 Tile 与更深流水线 |
| 单 SM 寄存器数量 | 64K（65,536 个 32-bit 寄存器） | 64K（65,536 个 32-bit 寄存器） | 单 SM 寄存器总量保持 256 KB |

> 注意 H100 的算力增幅（$3.44\times$）显著快于显存带宽增幅（$1.68\times$），其 FP32 Roofline 拐点进一步攀升至 $67000 / 3350 = 20.0\text{ FLOP/B}$，这意味着在更新代际的 GPU 上，数据复用与片上分块优化愈发关键。

### 2. 寄存器预算与共享内存预算定量分析

一个 SM 上的并发驻留线程块数 $B_{\text{active}}$ 同时受限于三类硬性配额：

<div class="formula-card">
<div class="box-label">占用率约束 · SM 并发块数上界公式</div>

$$
B_{\text{active}} = \min\!\left(B_{\text{max/SM}},\; \left\lfloor \frac{T_{\text{max/SM}}}{T_{\text{block}}} \right\rfloor,\; \left\lfloor \frac{R_{\text{SM}}}{R_{\text{thread}} \cdot T_{\text{block}}} \right\rfloor,\; \left\lfloor \frac{M_{\text{SM}}}{M_{\text{block}}} \right\rfloor\right)
$$

</div>

结合讲义给出的典型数值进行核算：

1. **寄存器约束示例**：
   - 假设某分区/调度配额下，1,024 个并发线程共享 16,384 个 32-bit 寄存器，则平均每个线程最多只能分配：
     $$
     \frac{16{,}384}{1{,}024} = 16\text{ registers/thread}
     $$
   - 若单线程使用的寄存器超过该阈值，编译器要么将多余变量 **溢出**（Register Spilling）至极慢的 Local Memory，要么迫使 SM 减少同时驻留的活跃线程块数量（降低 Occupancy，削弱延迟隐藏能力）。
2. **共享内存约束示例**：
   - 在 A100 上，单 SM 共享内存总量上限为 **192 KB**（每个块最多可配置使用该配额上限）。
   - 对于 `TILE_WIDTH = 32` 的单精度分块矩阵乘：
     - `As` 占用：$32 \times 32 \times 4\text{ B} = 4{,}096\text{ B} = \mathbf{4\text{ KB}}$
     - `Bs` 占用：$32 \times 32 \times 4\text{ B} = 4{,}096\text{ B} = \mathbf{4\text{ KB}}$
     - 单个线程块总共享内存消耗仅 **8 KB**。
   - 仅从共享内存角度，单 SM 可容纳 $\lfloor 192 / 8 \rfloor = 24$ 个线程块；但因每个 $32 \times 32$ 线程块含 1,024 个线程，而 A100 单 SM 最大驻留线程数为 2,048，因此实际并发驻留上限由线程槽位决定，为 **2 个线程块**（共 2,048 线程，仅消耗 16 KB 共享内存）。

---

## 四、核心加速技术二：访存并行、合并访问与 Bank 冲突消除

提高算术强度只是第一维度；即使总访存字节数相同，**访存的物理地址分布模式** 仍可能导致数倍至数十倍的实测带宽差距。

### 1. DRAM Burst 与 Warp 合并访存（Coalesced Memory Access）

GPU 全局显存按固定粒度的缓存扇区 / 突发传输单元组织（每次访问以 **32 字节** 为基本扇区粒度，对应 8 个连续 FP32 浮点数），同时 C 与 CUDA 均采用 **行主序**（Row-Major）在内存中展平多维数组：

- **合并访存**（Coalesced Access，快）：当同一个 Warp（32 个线程）在同一条内存指令中访问一段 **地址连续** 的内存区域时，内存控制器会将这些请求合并为最少次数的 32 字节（或 128 字节缓存行）突发传输（DRAM Burst），单次访存事务即可服务多个线程，总线利用率接近 100%。
- **非合并访存**（Uncoalesced Access，慢）：如果同一 Warp 内相邻线程访问的地址相距 32 字节及以上（例如跨列访问矩阵），即使每个线程只取 4 字节，硬件仍必须为不同扇区发起多次独立的 32 字节事务——两个线程相隔 32 字节就需要两次独立加载，大量读入总线的数据被直接丢弃，有效带宽暴跌至 $1/8$（甚至按 128 B 缓存行衡量跌至 $1/32$）。

### 2. 经典实战：矩阵转置（Matrix Transpose）的三步演进

以 $m \times m$ 方阵转置 $C = A^T$（即 $C[j, i] = A[i, j]$）为例，行主序下标映射宏定义为：

```cuda
/* macro to index a 1D memory array with 2D indices in row-major order */
/* ld is the leading dimension, i.e. the number of columns in the matrix */
#define INDX( row, col, ld ) ( ( (row) * (ld) ) + (col) )
```

对于二维网格中的任意线程 `(blockIdx.x, blockIdx.y, threadIdx.x, threadIdx.y)`：
- **当前行号**（上方已有行数）：$\text{myRow} = \text{blockDim.y} \cdot \text{blockIdx.y} + \text{threadIdx.y}$
- **当前列号**（左侧已有列数）：$\text{myCol} = \text{blockDim.x} \cdot \text{blockIdx.x} + \text{threadIdx.x}$
- **原矩阵一维位置**：$\text{myRow} \times m + \text{myCol}$
- **转置矩阵一维位置**：$\text{myCol} \times m + \text{myRow}$

#### 版本 1：朴素转置（读合并，写非合并）

```cuda
__global__ void naive_cuda_transpose(int m, float *a, float *c) {
    int myCol = blockDim.x * blockIdx.x + threadIdx.x;
    int myRow = blockDim.y * blockIdx.y + threadIdx.y;
    if (myRow < m && myCol < m) {
        c[INDX(myCol, myRow, m)] = a[INDX(myRow, myCol, m)];
    } /* end if */
    return;
}
```

**访存诊断**：CUDA 将线程块内线性 ID 映射为 `tid = threadIdx.y * blockDim.x + threadIdx.x`，因此同一 Warp 内相邻线程的 `threadIdx.x` 连续递增而 `threadIdx.y` 保持不变：
- **读取 `a[myRow * m + myCol]`**：相邻线程访问地址步长为 $1$（4 字节），**合并访存**。
- **写入 `c[myCol * m + myRow]`**：相邻线程的 `myCol` 递增 1，导致写入地址步长为 $m$（$4m$ 字节），**严重非合并访存**。

#### 版本 2：共享内存中转（全局读写全合并，但存在 Bank 冲突）

消除写非合并的关键思路是 **将转置动作留在片上共享内存完成**：先让线程块以合并方式将 $A$ 的子块读入共享内存，同步后重新映射线程坐标，再以合并方式写出到 $C$ 的转置子块位置。

```cuda
__global__ void smem_cuda_transpose(int m, float *a, float *c) {
    __shared__ float smemArray[THREADS_PER_BLOCK_X][THREADS_PER_BLOCK_Y];
    const int tileCol = blockDim.x * blockIdx.x;
    const int tileRow = blockDim.y * blockIdx.y;

    // 1. 全局读合并；共享内存按列写入 -> 存在 Bank 冲突！
    smemArray[threadIdx.x][threadIdx.y] =
        a[INDX(tileRow + threadIdx.y, tileCol + threadIdx.x, m)];
    __syncthreads();

    // 2. 共享内存按行读取（无冲突）；全局写合并
    c[INDX(tileCol + threadIdx.y, tileRow + threadIdx.x, m)] =
        smemArray[threadIdx.y][threadIdx.x];
    return;
}
```

{% details 展开证明：为什么版本 2 同时保证数学转置正确性与全局读写全合并？ %}

记 $tx = \text{threadIdx.x}$，$ty = \text{threadIdx.y}$，线程块左上角坐标为 $(R, K) = (\text{tileRow}, \text{tileCol})$：

1. **写入共享内存**：线程 $(tx, ty)$ 执行
   $$
   \text{smemArray}[tx][ty] \leftarrow A[R + ty,\; K + tx]
   $$
   注意在此步中，$a$ 的列坐标是 $K + tx$，随 $tx$ 连续变化（步长 1），故 **全局读合并**。
2. **从共享内存写出到 $C$**：`__syncthreads()` 后，线程 $(tx, ty)$ 执行
   $$
   C[K + ty,\; R + tx] \leftarrow \text{smemArray}[ty][tx]
   $$
   把第一步的赋值关系中变量名 $(tx, ty)$ 对调代入右边，立得：
   $$
   \text{smemArray}[ty][tx] = A[R + tx,\; K + ty]
   $$
   因此：
   $$
   C[K + ty,\; R + tx] = A[R + tx,\; K + ty]
   $$
   令行号 $r' = K + ty$、列号 $c' = R + tx$，即精确满足 $C[r', c'] = A[c', r']$，完整实现了转置！同时 $c$ 的列坐标为 $R + tx$，随 $tx$ 步长为 1，故 **全局写同样完全合并**。

{% enddetails %}

#### 3. 共享内存 Bank 冲突机制与 `+1` 填充（Padding）解法

片上 Shared Memory 并非一整块单端口存储，而是由 **32 个独立的存储体（Bank）** 并行组成，每个 Bank 的宽度为 **4 字节（32 bits）**，连续的 32-bit 字按轮询方式依次映射到 Bank $0, 1, \dots, 31$：

$$
\text{BankID}(\text{word\_index}) = \text{word\_index} \bmod 32
$$

- **无冲突（No Bank Conflict）**：一个 Warp 的 32 个线程访问 32 个互不相同的 Bank（或访问同一个 Bank 中的 **完全同一地址**，触发硬件广播），所有请求在单周期并行完成。
- **Bank 冲突（Bank Conflict）**：若同一 Warp 中有 $k$ 个线程同时访问 **同一个 Bank 里的不同地址**，硬件被迫将这 $k$ 次访问串行化为 $k$ 个事务，共享内存吞吐降至 $1/k$。

假设块维度为常见的 $32 \times 32$（`THREADS_PER_BLOCK_X = THREADS_PER_BLOCK_Y = 32`），审查版本 2 中两次共享内存访问的 Bank 映射：

<div class="compare-grid">
  <div class="compare-card">
    <h4>写入 smemArray[tx][ty]：32-way 冲突</h4>
    <p>展平字索引 $k = 32 \cdot tx + ty$。由于 $32 \equiv 0 \pmod{32}$，有：</p>
    <p>$$k \bmod 32 = ty$$</p>
    <p>同一 Warp 内 $ty$ 固定、$tx \in \{0,\dots,31\}$，32 个线程全部撞向 <strong>同一个 Bank</strong> <code>ty</code> 的 32 个不同地址，触发最严重的 <strong>32-way Bank 冲突</strong>。</p>
  </div>
  <div class="compare-card">
    <h4>读取 smemArray[ty][tx]：零冲突</h4>
    <p>展平字索引 $k = 32 \cdot ty + tx$，取模得：</p>
    <p>$$k \bmod 32 = tx$$</p>
    <p>随 $tx$ 遍历 $0\dots 31$，32 个线程精确一对一命中 32 个不同 Bank，<strong>无 Bank 冲突</strong>。</p>
  </div>
</div>

#### 版本 3：列宽 `+1` 填充（全局全合并 + 零 Bank 冲突）

只需将共享内存声明的第二维增加 1 个冗余列（Padding）：

```cuda
__global__ void smem_cuda_transpose(int m, float *a, float *c) {
    // 关键改动：第二维 +1 填充，打破 32 的倍数字节对齐
    __shared__ float smemArray[THREADS_PER_BLOCK_X][THREADS_PER_BLOCK_Y + 1];
    const int tileCol = blockDim.x * blockIdx.x;
    const int tileRow = blockDim.y * blockIdx.y;

    // 全局读合并 + 共享内存无 Bank 冲突
    smemArray[threadIdx.x][threadIdx.y] =
        a[INDX(tileRow + threadIdx.y, tileCol + threadIdx.x, m)];
    __syncthreads();

    // 共享内存无 Bank 冲突 + 全局写合并
    c[INDX(tileCol + threadIdx.y, tileRow + threadIdx.x, m)] =
        smemArray[threadIdx.y][threadIdx.x];
    return;
}
```

<div class="formula-card">
<div class="box-label">数论证明 · 为什么 +1 填充能彻底消除 Bank 冲突？</div>

声明 `smemArray[32][33]` 后，每行跨度（Stride）由 $32$ 变为 $33$：

1. **按列写入 `smemArray[tx][ty]`**：
   $$
   \text{BankID} = (33 \cdot tx + ty) \bmod 32 = \bigl((32 + 1)\cdot tx + ty\bigr) \bmod 32 = (tx + ty) \bmod 32
   $$
   由于 $\gcd(33, 32) = 1$，当 $ty$ 固定、$tx$ 遍历 $\{0, 1, \dots, 31\}$ 时，$(tx + ty) \bmod 32$ 构成 $\{0, 1, \dots, 31\}$ 上的 **双射（一一映射）**——32 个线程访问 32 个互不相同的 Bank，**零冲突**。

2. **按行读取 `smemArray[ty][tx]`**：
   $$
   \text{BankID} = (33 \cdot ty + tx) \bmod 32 = (ty + tx) \bmod 32
   $$
   同样随 $tx$ 遍历全部 32 个不同 Bank，**零冲突**。仅多付出 $32 \times 4 = 128\text{ B}$（约 3.1%）的片上共享内存，即彻底消除了 32 倍的串行惩罚。

</div>

| 矩阵转置版本 | 全局内存读 | 全局内存写 | 共享内存写 | 共享内存读 |
| :--- | :--- | :--- | :--- | :--- |
| 版本 1：`naive_cuda_transpose` | 合并 | **非合并**（步长 $m$） | — | — |
| 版本 2：`smem[32][32]` | 合并 | 合并 | **32-way Bank 冲突** | 无冲突 |
| 版本 3：`smem[32][33]`（+1 填充） | **合并** | **合并** | **无冲突** | **无冲突** |

---

## 五、核心加速技术三：稀疏矩阵压缩（CSR）与 GPU SpMV

当矩阵中绝大多数元素为零（如剪枝权重、图邻接矩阵、块稀疏注意力掩码）时，采用稠密格式存储和计算会浪费大量显存带宽与算力。压缩稀疏行（Compressed Sparse Row，**CSR**）是最标准的稀疏矩阵表示格式。

### 1. CSR 压缩稀疏行表示法

对于一个 $m \times n$、包含 $\text{nnz}$ 个非零元素的稀疏矩阵 $A$，CSR 仅使用三个一维数组即可无损重构矩阵：

- **`data`（长度 $\text{nnz}$）**：按行主序连续存储所有非零元素的值。
- **`col_index`（长度 $\text{nnz}$）**：与 `data` 一一对应，记录每个非零元素所在的列索引。
- **`row_ptr`（长度 $m + 1$）**：`row_ptr[r]` 指向第 $r$ 行第一个非零元素在 `data` 中的起始偏移，`row_ptr[r + 1]` 为结束位置（左闭右开区间 `[row_ptr[r], row_ptr[r+1])`），其中 `row_ptr[0] = 0` 且 `row_ptr[m] = nnz`。

{% details 展开示例：4×4 稀疏矩阵的 CSR 编码与压缩率推导 %}

考虑如下 $4 \times 4$ 稀疏矩阵（共 $\text{nnz} = 7$ 个非零元素）：
$$
A = \begin{pmatrix}
1 & 0 & 7 & 0 \\
0 & 2 & 0 & 0 \\
5 & 0 & 3 & 9 \\
0 & 0 & 0 & 4
\end{pmatrix}
$$

对应的 CSR 三个数组为：
- `data`      $= [1,\; 7,\; 2,\; 5,\; 3,\; 9,\; 4]$
- `col_index` $= [0,\; 2,\; 1,\; 0,\; 2,\; 3,\; 3]$
- `row_ptr`   $= [0,\; 2,\; 3,\; 6,\; 7]$

**存储节省条件**（假设 `float` 与 `int` 均为 4 字节）：
- 稠密存储：$4mn$ 字节。
- CSR 存储：$4 \cdot \text{nnz} + 4 \cdot \text{nnz} + 4(m + 1) = 8\,\text{nnz} + 4(m + 1)$ 字节。
- 当 $\text{nnz} / (mn) < 0.5 - \dfrac{m+1}{2mn} \approx 50\%$（即零元素比例超过 50%）时，CSR 即可严格节省显存空间。

{% enddetails %}

### 2. 稀疏矩阵-向量乘法（SpMV）：从 CPU 串行到 CUDA 并行

计算 $y \leftarrow y + A x$ 时，CPU 串行版本遍历每一行，并在 `[row_start, row_end)` 区间内完成稀疏点积：

```c
for (int row = 0; row < n; row++) {
    float dot = 0;
    int row_start = row_ptr[row];
    int row_end = row_ptr[row + 1];
    for (int el = row_start; el < row_end; el++) {
        dot += x[col_index[el]] * data[el];
    }
    y[row] += dot;
}
```

将外层行循环映射到 GPU 线程（**CSR-Scalar** 策略：每个线程负责计算输出向量 $y$ 的一个分量），即可得到基础的 CUDA SpMV 核函数：

```cuda
__global__ void SpMVCSRKernel(float *data, int *col_index, int *row_ptr,
                              float *x, float *y, int num_rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0;
        int row_start = row_ptr[row];
        int row_end = row_ptr[row + 1];
        for (int elem = row_start; elem < row_end; elem++) {
            dot += x[col_index[elem]] * data[elem];
        }
        y[row] += dot;
    }
}
```

### 3. CSR-Scalar GPU 核函数的三大性能瓶颈

相比规则的稠密分块矩阵乘，直接逐行分配单线程的 `SpMVCSRKernel` 在硬件层面面临三个固有挑战：

1. **极低的计算访存比（严格 Memory-Bound）**：每处理一个非零元素仅执行 2 次 FLOPs（1 乘 + 1 加），却需从显存读取 `data[elem]`（4 B）、`col_index[elem]`（4 B）以及间接寻址的 `x[col_index[elem]]`（缓存未命中时 4 B）。即便 `x` 完全命中缓存，其算术强度上限也仅 $2 / 8 = 0.25\text{ FLOP/B}$；若 `x` 发生缓存缺失则进一步跌至 $2 / 12 \approx 0.167\text{ FLOP/B}$。
2. **全局访存非合并**：同一 Warp 中的相邻线程处理不同行，它们在第 `elem` 步读取的 `data[elem]` 与 `col_index[elem]` 在内存中相隔整行的非零元数量，无法合并成连续的 DRAM Burst 事务。
3. **Warp 分化与负载不均（Warp Divergence）**：若矩阵各行非零元素数量差异悬殊（例如图计算中的幂律分布），同一 Warp 内行长较短的线程完成循环后只能空等最长行执行完毕，SM 计算槽位严重空转。

<div class="intuition-box">
<div class="box-label">工程进阶方向 · 生产级 SpMV 如何破解上述瓶颈？</div>

在 cuSPARSE 等工业库中，通常采用三类改进：
- **CSR-Vector**：不再是 1 个线程算 1 行，而是分配整组 Warp（或 Sub-Warp）协同扫描同一行的连续 `data`/`col_index`，恢复合并访存后通过 Warp Shuffle 归约求和。
- **ELLPACK / Hybrid（ELL+COO）与 2:4 结构化稀疏**：通过补齐或分离极长离群行来消除分支分化；现代 NVIDIA GPU（Ampere/Hopper）的 Tensor Core 还提供硬件级 2:4 半结构化稀疏加速。
- **Merge-based SpMV**：沿行偏移与非零元总数构建二维合并路径，确保每个线程承担严格相等的工作量，彻底消除长尾行引起的负载不均。

</div>

---

## 六、核心加速技术四：cuBLAS 生产级线性代数库

手写共享内存分块虽然能将性能大幅提升，但要榨干现代 GPU 的 Tensor Core、异步拷贝（`cp.async` / TMA）、双缓冲流水线与寄存器级指令排布，维护成本极高。在绝大多数深度学习框架与大模型系统中，通用矩阵乘法（GEMM）直接委托给 NVIDIA 官方的 **cuBLAS**（CUDA Basic Linear Algebra Subroutine library）——一个专注向量、矩阵-向量与矩阵-矩阵运算的轻量级高性能库。

### 1. 上下文生命周期管理

调用任何 cuBLAS 计算 API 之前必须创建句柄，结束后必须显式销毁以释放设备端关联资源：

```c
// 调用计算接口前必须初始化句柄
cublasStatus_t cublasCreate(cublasHandle_t *handle);

// 使用完毕后必须销毁句柄
cublasStatus_t cublasDestroy(cublasHandle_t handle);
```

### 2. 三大核心计算级别与 API 签名

BLAS 接口按计算复杂度与算术强度分为三个层级（前缀 `S` 表示单精度 `float`，`D` 为 `double`，`H` 为 `FP16`）：

#### Level 1 · 向量点积（$O(n)$ 计算，$O(n)$ 访存）

计算两个单精度向量的内积 $\text{result} = \sum_{i=0}^{n-1} x[i \cdot \text{incx}] \cdot y[i \cdot \text{incy}]$：

```c
cublasStatus_t cublasSdot(
    cublasHandle_t handle, int n,
    const float *x, int incx,
    const float *y, int incy,
    float *result
);
```

#### Level 2 · 矩阵-向量乘加 GEMV（$O(mn)$ 计算，$O(mn)$ 访存）

计算 $y = \alpha\,\text{op}(A)\,x + \beta\,y$（与大模型 Decode 阶段 Batch Size = 1 的权重矩阵乘高度对应）：

```c
cublasStatus_t cublasSgemv(
    cublasHandle_t handle,
    cublasOperation_t trans,
    int m, int n,
    const float *alpha,
    const float *A, int lda,
    const float *x, int incx,
    const float *beta,
    float *y, int incy
);
```

#### Level 3 · 矩阵-矩阵乘加 GEMM（$O(mnk)$ 计算，$O(mk + kn + mn)$ 访存）

计算 $C = \alpha\,\text{op}(A)\,\text{op}(B) + \beta\,C$（大模型 Prefill 与训练的核心算子，具备高算术强度）：

```c
cublasStatus_t cublasSgemm(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const float *alpha,
    const float *A, int lda,
    const float *B, int ldb,
    const float *beta,
    float *C, int ldc
);
```

| BLAS 层级 | 代表 API | 运算公式 | 计算量 / 访存量阶数 | 典型瓶颈特征 |
| :--- | :--- | :--- | :--- | :--- |
| Level 1 | `cublasSdot` | $r = x^T y$ | $O(n) / O(n)$ | 极度 Memory-Bound |
| Level 2 | `cublasSgemv` | $y = \alpha A x + \beta y$ | $O(mn) / O(mn)$ | Memory-Bound（如 $B=1$ 自回归解码） |
| Level 3 | `cublasSgemm` | $C = \alpha A B + \beta C$ | $O(mnk) / O(mk + kn + mn)$ | Compute-Bound（当 $m,n,k$ 足够大时） |

{% details 工程避坑：在 C/C++ 行主序内存中无拷贝调用列主序 cuBLAS GEMM %}

cuBLAS 沿袭 Fortran BLAS 传统，默认所有矩阵按 **列主序**（Column-Major）存储，其中 `lda`/`ldb`/`ldc` 表示矩阵在内存中的主维跨度（Leading Dimension，列主序下即行数）。而 C/C++ 与 PyTorch 张量默认为 **行主序**（Row-Major）。

**数学恒等式（零拷贝技巧）**：一个行主序存储的 $m \times k$ 矩阵 $A_{\text{row}}$，其底层一维内存字节序列与列主序存储的 $k \times m$ 矩阵 $A_{\text{col}}^T$ **完全一致**。因此，若要在行主序下计算 $C_{m \times n} = A_{m \times k} B_{k \times n}$，只需利用矩阵转置律：

$$
C^T = (A B)^T = B^T A^T
$$

直接以列主序视角调用 `cublasSgemm` 计算 $C_{\text{col}}^T = B_{\text{col}}^T \cdot A_{\text{col}}^T$：
- 交换参数中 $A$ 与 $B$ 的传入顺序（先传 `B`，后传 `A`）；
- 将维度参数 `(m, n, k)` 对应传入 `(n, m, k)`，主维分别传 `ldb = n`、`lda = k`、`ldc = n`；
- 运算标志保持 `CUBLAS_OP_N, CUBLAS_OP_N`。

最终写入指针 `C` 的列主序结果 $C^T$，在行主序视角下即为所求的 $C = A B$，全程零转置拷贝开销。

{% enddetails %}

---

## 七、全讲总结与核心参考

<div class="takeaway">

**GPU 加速四支柱速览**

1. **分块计算（Tiling）**：借助片上 Shared Memory 复用输入子块，将矩阵乘法的计算访存比从 $0.25\text{ FLOP/B}$ 提升 $T$ 倍至 $0.25T\text{ FLOP/B}$，但分块规模受限于 SM 的寄存器配额、共享内存容量与线程上限。
2. **访存并行优化**：通过保证 Warp 内相邻线程访问连续地址触发 32 字节 DRAM Burst **合并访存**；在共享内存转置等场景下，利用 `+1` 列填充打破 32-Bank 模对齐，消除 **Bank 冲突**。
3. **稀疏矩阵表示与计算**：采用 **CSR**（`data`、`col_index`、`row_ptr`）压缩存储非零元素并实现 GPU SpMV，同时需关注其低 CGMA、非合并访存与长尾行分化问题。
4. **cuBLAS 库调用**：优先使用 `cublasSdot` / `cublasSgemv` / `cublasSgemm`（及混合精度 Tensor Core 接口）替代手写通用线性代数核函数，并将工程精力聚焦于框架无法覆盖的算子融合（参见 [Lecture 08 · Transformer GPU 加速](../lec08-transformer-acc/) 与 [Lecture 19 · FlashAttention 1–4](../lec19-flashattention/)）。

</div>

### 课程推荐参考资料

- **核心教材**：*Programming Massively Parallel Processors (4th Edition)* — 第 5 章（Memory Architecture and Data Locality）与第 6 章（Performance Considerations），[O'Reilly 教材链接](https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/?sso_link=yes&sso_link_from=cmu-edu)。
- **官方文档**：[NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide)。
- **课堂代码**：[tiled matrix multiplication (`matmul_tile.cu`)](https://github.com/llmsystem/llmsys_code_examples/blob/main/cuda_acceleration_demo/matmul_tile.cu)。

---

## 八、课后工程自测（Quiz）

{% details 自测题 1：在 H100 上运行朴素 FP32 矩阵乘法，理论最高算力利用率是多少？ %}

**计算过程**：
- 朴素矩阵乘法的计算访存比固定为 $\text{CGMA} = 0.25\text{ FLOP/B}$。
- 查表知 NVIDIA H100 显存带宽为 $3.35\text{ TB/s} = 3350\text{ GB/s}$，FP32 峰值算力为 $67\text{ TFLOPS} = 67000\text{ GFLOPS}$。
- 带宽限制下的最大吞吐量：
  $$
  P = 3350 \times 0.25 = 837.5\text{ GFLOPS}
  $$
- 占 FP32 峰值算力比例：
  $$
  \frac{837.5}{67000} \approx \mathbf{1.25\%}
  $$

**结论**：H100 的峰值算力相比 A100 翻了 3.4 倍，但朴素矩阵乘法的利用率反而从 2.48% 进一步跌至 1.25%，印证了算力-带宽剪刀差持续扩大的趋势。

{% enddetails %}

{% details 自测题 2：如果将分块矩阵乘法中 `TILE_WIDTH` 改为 64，会发生什么问题？ %}

从两个硬件硬约束审查：
1. **每块最大线程数超限**：若仍保持每线程计算 1 个输出元素，则需要 $64 \times 64 = 4096$ 个线程/块，远超 CUDA 架构单线程块最大 **1,024 线程** 的硬限制，核函数启动（Kernel Launch）将直接报错失败。
2. **共享内存开销翻 4 倍**：`As` 与 `Bs` 各自需要 $64 \times 64 \times 4 = 16\text{ KB}$，单块合计 $32\text{ KB}$。

因此，要实现 64×64 乃至 128×128 的大 Tile，必须采用 **线程粗化**（例如用 $16 \times 16 = 256$ 个线程，每个线程在寄存器中负责计算 $4 \times 4$ 或 $8 \times 8$ 的输出微子块），而非简单扩大 `dimBlock`。

{% enddetails %}

{% details 自测题 3：在 32×32 共享内存转置中，若将列宽改为 +2 填充（smemArray[32][34]），能否完全消除 Bank 冲突？ %}

**不能完全消除，仍存在 2-way Bank 冲突。**

**数论验证**：列宽为 $34$ 时，写入 `smemArray[tx][ty]` 的 Bank 映射为：
$$
\text{BankID} = (34 \cdot tx + ty) \bmod 32 = (2 \cdot tx + ty) \bmod 32
$$
因为 $\gcd(34, 32) = 2 \neq 1$，当 $tx$ 与 $tx + 16$ 取值不同时：
$$
2(tx + 16) + ty = 2tx + ty + 32 \equiv 2tx + ty \pmod{32}
$$
线程 $tx$ 与线程 $tx + 16$ 必然撞向同一个 Bank（不同地址），产生 **2-way Bank 冲突**。只有当填充后的跨度 $S$ 满足 **$\gcd(S, 32) = 1$**（即 $S$ 为奇数，最小开销为 $+1$）时，才能彻底消除冲突。

{% enddetails %}

{% details 自测题 4：为什么 MatMulTiledKernel 的内层循环里 `As[threadIdx.y][k]` 不会产生共享内存 Bank 冲突？ %}

在计算阶段 `for (int k = 0; k < TILE_WIDTH; ++k)` 的固定迭代 `k` 中：
- **`As[threadIdx.y][k]`**：同一个 Warp 内的 32 个线程具有 **完全相同的 `threadIdx.y` 和 `k`**，它们读取的是同一个 Bank 中的 **完全相同的内存地址**。GPU 共享内存硬件对此执行 **广播**（Broadcast），单周期内同时分发给全部 32 个线程，**无 Bank 冲突**。
- **`Bs[k][threadIdx.x]`**：`k` 固定而 `threadIdx.x` 遍历 $0 \dots 31$，32 个线程访问连续的 32 个不同 Bank，同样 **无 Bank 冲突**。

因此，与需要转置按列读写的矩阵转置不同，分块矩阵乘法即使不对 `As`/`Bs` 做 `+1` 填充，内层乘加循环也不存在 Bank 冲突。

{% enddetails %}
