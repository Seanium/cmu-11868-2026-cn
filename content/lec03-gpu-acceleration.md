## 一、课程概览与参考资料

### Slide 01 · GPU 性能加速（课程封面）

![Slide 01：GPU 性能加速课程封面](/assets/slides/lec03-gpu-acceleration/slide-01.jpg)

- **课程主题**：GPU Acceleration（GPU 性能加速）
- **主讲人**：Lei Li（李磊）
- **开课院系**：卡内基梅隆大学计算机科学学院语言技术研究所（Language Technologies Institute, School of Computer Science, Carnegie Mellon University）
- **课程系列**：LLM Systems（大语言模型系统）

---

### Slide 02 · 推荐教材与官方文档

![Slide 02：推荐教材与 CUDA 编程指南](/assets/slides/lec03-gpu-acceleration/slide-02.jpg)

本讲核心参考教材与 NVIDIA 官方技术文档如下：

- **《Programming Massively Parallel Processors》（第 4 版）**（作者：Wen-mei W. Hwu、David B. Kirk、Izzat El Hajj，Morgan Kaufmann 出版；页面左侧展示该书封面）
  - CMU 校内 O'Reilly 在线访问链接：https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/?sso_link=yes&sso_link_from=cmu-edu
- **CUDA Programming Guide（NVIDIA 官方 CUDA 编程指南）**
  - 官方文档链接：https://docs.nvidia.com/cuda/cuda-programming-guide

---

### Slide 03 · 本讲提纲：GPU 加速技术

![Slide 03：GPU 加速技术提纲](/assets/slides/lec03-gpu-acceleration/slide-03.jpg)

**提纲：GPU 加速技术**（Outline: GPU Acceleration techniques）

- **分块计算**（Tiling，对应教材第 5 章）
- **内存并行性**（Memory parallelism，对应教材第 5 章与第 6 章）
- **稀疏矩阵乘法**（Sparse Matrix Multiplication）
- **cuBLAS** 高性能线性代数库

---

## 二、访存瓶颈、CUDA 内存层次与矩阵乘法分块（Tiling）

### Slide 04 · 内存访问效率至关重要

![Slide 04：内存访问效率与计算访存比](/assets/slides/lec03-gpu-acceleration/slide-04.jpg)

以 **NVIDIA A100 80G PCIe** 为例，其核心算力与显存带宽规格如下：

| A100 80G PCIe 硬件指标 | 参数规格 |
| :--- | :--- |
| **FP32 峰值算力** | 19.5 TFLOPS |
| **Tensor Float 32（TF32）峰值算力** | 156 TFLOPS |
| **GPU 显存带宽**（GPU Memory Bandwidth） | 1,935 GB/s |

- **每秒实际能执行多少次 FP32 运算？**
  - 实际吞吐不仅取决于计算单元峰值，还可能受限于显存的加载与存储（memory load/store）速率。
- **计算访存比**（Compute-to-global-memory-access-ratio，亦称算术强度 / Operational Intensity）
  - 定义为：每从 GPU 全局内存（Global Memory）访问 1 字节（Byte）数据所执行的浮点运算次数（FLOPs），单位为 $\text{FLOP/B}$。

---

### Slide 05 · 矩阵乘法中的线程映射与访存

![Slide 05：矩阵乘法网格划分与线程映射](/assets/slides/lec03-gpu-acceleration/slide-05.jpg)

- **网格结构**（Grid）
  - 包含 4 个线程块，呈 $2 \times 2$ 排布；
  - 每个线程块包含 4 个线程，呈 $2 \times 2$ 排布。
- **计算职责假设**：每个线程负责计算结果矩阵 $P$ 中的一个输出元素。

对应的 CUDA 启动配置如下：

```cuda
dim3 dimBlock(2, 2);
dim3 dimGrid(2, 2);
```

**右侧示意图解析**：设定 `BLOCK_WIDTH = 2`，将 $4 \times 4$ 的输出矩阵 $P$（元素从 $P_{0,0}$ 到 $P_{3,3}$）划分为 4 个 $2 \times 2$ 子块，分别对应 `Block(0,0)`、`Block(0,1)`、`Block(1,0)` 和 `Block(1,1)`。在左上角的 `Block(0,0)` 中，4 个线程分别映射到 4 个输出元素：

- `Thread(0,0)` $\to P_{0,0}$
- `Thread(0,1)` $\to P_{0,1}$
- `Thread(1,0)` $\to P_{1,0}$
- `Thread(1,1)` $\to P_{1,1}$

---

### Slide 06 · 示例：朴素矩阵乘法核函数与算术强度分析

![Slide 06：朴素矩阵乘法核函数与算术强度计算](/assets/slides/lec03-gpu-acceleration/slide-06.jpg)

```cuda
__global__ void MatMulKernel(float *a, float *b, float *c, int N) {
    // 计算每个线程对应的全局行索引与列索引 -> 输出位置: (i, j)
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

**右侧性能标注解析**（针对内层循环中的 `Pvalue += a[row * N + k] * b[k * N + col];`）：

- **计算量**：每次迭代执行 1 次 FP32 乘法与 1 次 FP32 加法，共 $2\text{ FLOPs}$。
- **全局内存访存量**：每次迭代需从全局内存读取 2 个 FP32 元素（`a[row * N + k]` 与 `b[k * N + col]`），每个 FP32 占 $4\text{ B}$，共访问 $2 \times 4 = 8\text{ B}$。
- **计算访存比**（Compute-to-global-memory-access ratio）：

$$\frac{2\text{ FLOPs}}{2 \times 4\text{ B}} = 0.25\text{ FLOP/B}$$

---

### Slide 07 · A100 上的实际峰值算力受限分析

![Slide 07：A100 访存受限算力上限测算](/assets/slides/lec03-gpu-acceleration/slide-07.jpg)

对照 **A100 80G PCIe** 的硬件指标（FP32 峰值 $19.5\text{ TFLOPS}$、Tensor Float 32 峰值 $156\text{ TFLOPS}$、显存带宽 $1,935\text{ GB/s}$）：

- **在访存带宽约束下，朴素矩阵乘法最多能达到多少计算吞吐？**
  - 可实现算力上限：$1,935\text{ GB/s} \times 0.25\text{ FLOP/B} = 483.75\text{ GFLOPS}$
  - 仅占 FP32 峰值算力的：$\frac{483.75\text{ GFLOPS}}{19,500\text{ GFLOPS}} \approx 2.48\%$
  - 仅占 Tensor FP32（TF32）峰值算力的：$\frac{483.75\text{ GFLOPS}}{156,000\text{ GFLOPS}} \approx 0.3\%$
- **访存受限程序**（Memory-bound program）
  - 程序的整体计算吞吐并非受限于算术逻辑单元，而是受限于数据从全局显存传输到计算核心的速率。

---

### Slide 08 · GPU 存储层次与访问延迟对比

![Slide 08：GPU 多级存储架构与访问延迟](/assets/slides/lec03-gpu-acceleration/slide-08.jpg)

**架构图详解**：GPU 芯片由多个流多处理器（SM，Streaming Multiprocessor）组成，片下连接所有 SM 共享的二级缓存与全局内存。每一级存储的位置与典型访问延迟如下：

| 存储层级 | 硬件归属位置 | 典型访问延迟 |
| :--- | :--- | :--- |
| **寄存器**（Registers） | 位于每个 SM 内部，控制单元（Control）下方、计算核心（Core）阵列上方 | $\approx 1\text{ cycle}$ |
| **常量缓存**（Constant Cache） | 位于每个 SM 内部，计算核心阵列下方 | $\approx 5\text{ cycles}$ |
| **共享内存 / L1 缓存**（Shared Memory / L1 Cache） | 位于每个 SM 内部（片上高速 SRAM 划分共用） | $\approx 5\text{ cycles}$ |
| **L2 缓存**（L2 Cache） | 跨所有 SM 共享的片上二级缓存 | 介于片上缓存与全局内存之间 |
| **全局内存**（Global Memory） | 跨所有 SM 共享的片外高带宽显存（HBM） | $\approx 500\text{ cycles}$ |

图示直观表明：片上寄存器和共享内存的访问延迟仅约 1 至 5 个时钟周期，而访问片外全局内存的延迟高达约 500 个时钟周期，二者相差两个数量级。

---

### Slide 09 · 数据加载与实际计算的开销对比

![Slide 09：向量加法 PTX 指令延迟对比](/assets/slides/lec03-gpu-acceleration/slide-09.jpg)

考虑最简单的逐元素加法语句：

```cuda
C[i] = A[i] + B[i];
```

其对应的 GPU 底层 PTX 指令与各自延迟如下：

```ptx
ld.global.f32 %f1, [%rd1];    // 加载 A[i]         —— 约 500 cycles
ld.global.f32 %f2, [%rd2];    // 加载 B[i]         —— 约 500 cycles

add.f32 %f3, %f1, %f2;        // 执行 FP32 加法    —— 约 1 cycle

st.global.f32 [%rd3], %f3;    // 将结果写回 C[i]
```

- **核心结论**：加载数据所耗费的时间远远超过实际计算本身！（Loading data takes more time than actual computation!）

---

### Slide 10 · CUDA 设备内存模型

![Slide 10：CUDA 设备内存模型架构图](/assets/slides/lec03-gpu-acceleration/slide-10.jpg)

**左侧权限说明**：

- **设备端代码**（Device code）可以：
  - 读写每个线程私有的**寄存器**（per-thread registers）
  - 读写每个线程私有的**本地内存**（per-thread local memory）
  - 读写每个线程块共享的**共享内存**（per-block shared memory）
  - 读写整个网格共享的**全局内存**（per-grid global memory）
  - 只读整个网格共享的**常量内存**（per-grid constant memory）
- **主机端代码**（Host code）可以：
  - 向/从整个网格共享的**全局内存**（global memory）与**常量内存**（constant memory）传输数据。

**右侧架构图详解**：主机（Host）通过双向总线与设备端网格（Grid）底部的全局内存和常量内存相连。网格内部包含多个线程块，如 `Block (0, 0)` 与 `Block (0, 1)`；每个线程块内部拥有一块供块内所有线程共同读写的共享内存（Shared Memory），而块内每个线程，如 `Thread (0, 0)` 与 `Thread (1, 0)`，各自拥有独立的寄存器（Registers），并同时具备读写共享内存、读写全局内存以及只读常量内存的数据通路。

---

### Slide 11 · CUDA 设备内存的变量声明与作用域

![Slide 11：CUDA 变量声明、存储位置、作用域与生命周期对照表](/assets/slides/lec03-gpu-acceleration/slide-11.jpg)

| 变量声明（Variable declaration） | 存储位置（Memory） | 作用域（Scope） | 生命周期（Lifetime） |
| :--- | :--- | :--- | :--- |
| `int var;` | 寄存器（Register） | 线程（Thread） | 网格（Grid） |
| `int varArr[N];` | 本地内存（Local） | 线程（Thread） | 网格（Grid） |
| `__device__ __shared__ int SharedVar;` | 共享内存（Shared） | 线程块（Block） | 网格（Grid） |
| `__device__ int GlobalVar;` | 全局内存（Global） | 网格（Grid） | 应用程序（Application） |
| `__device__ __constant__ int constVar;` | 常量内存（Constant） | 网格（Grid） | 应用程序（Application） |

> 注：表格忠实还原原幻灯片内容；在实际 CUDA 运行时语义中，线程级变量（Register / Local）的生命周期绑定至单个线程执行结束，线程块级变量（Shared）的生命周期绑定至所属线程块执行结束，均在对应 Grid 启动与退出区间内存在。

---

### Slide 12 · 加速机会：复用已加载的矩阵 A 行数据

![Slide 12：线程块内复用矩阵 A 行数据示意图](/assets/slides/lec03-gpu-acceleration/slide-12.jpg)

- **核心思路**：复用已加载的数据（Opportunity to speedup: Reuse loaded data）。
- **右侧要点**：同一线程块内的不同线程可能会使用相同的数据（threads in the thread block may use the same data）。
- **图示详解**：考虑规模为 $N \times N$（图中 $N = 8$）的矩阵乘法 $C = A \times B$，输出矩阵 $C$ 被粗黑线划分为 $2 \times 2$ 个线程块，每个线程块负责计算 $4 \times 4$ 的子矩阵。
  - 图中左上角线程块的第 1 行（红色高亮的 4 个输出元素）在计算点积时，**全部需要读取矩阵 $A$ 的完整第 1 行**（蓝色高亮的 8 个元素）。
  - 如果每个线程各自从全局内存重复读取，同一行元素会被重复加载 4 次；若将其缓存到块内共享内存，即可实现数据复用。

---

### Slide 13 · 加速机会：复用已加载的矩阵 B 列数据

![Slide 13：线程块内复用矩阵 B 列数据示意图](/assets/slides/lec03-gpu-acceleration/slide-13.jpg)

- **核心思路**：复用已加载的数据（Opportunity to speedup: Reuse loaded data）。
- **右侧要点**：同一线程块内的不同线程可能会使用相同的数据（threads in the thread block may use the same data）。
- **图示详解**：在同一 $N \times N$ 矩阵乘法 $C = A \times B$ 中，考察左上角线程块的第 2 列（红色高亮的 4 个输出元素）：
  - 这 4 个线程在计算点积时，**全部需要读取矩阵 $B$ 的完整第 2 列**（绿色高亮的 8 个元素）。
  - 结合 Slide 12 与 Slide 13 可知，一个 $T \times T$ 的线程块在计算输出子块时，对 $A$ 的每一行和 $B$ 的每一列都会复用 $T$ 次。

---

### Slide 14 · 矩阵乘法分块（Tiling）：第 1 步加载首个数据块

![Slide 14：分块矩阵乘法第 1 步加载首个 Tile](/assets/slides/lec03-gpu-acceleration/slide-14.jpg)

**第 1 步（并行执行）**（Step 1, simultaneously）：

- 将每个输入矩阵（$A$ 与 $B$）的第 1 个分块（Tile）加载到共享内存（Shared Memory）中；
- 线程块中的每个线程各负责加载 1 个元素（即分别从 $A$ 的左上角蓝色 $4 \times 4$ 子块和 $B$ 的左上角绿色 $4 \times 4$ 子块各搬运 1 个元素）；
- 调用 `__syncthreads()` 进行块内线程屏障同步，等待全部加载完成。

**左侧图示解析**：输出矩阵 $C$ 左上角 $4 \times 4$ 红色区域对应当前线程块；当前阶段同步加载 $A$ 的第 1 块蓝色 $4 \times 4$ 子矩阵与 $B$ 的第 1 块绿色 $4 \times 4$ 子矩阵。

---

### Slide 15 · 矩阵乘法分块（Tiling）：第 2 步计算首个部分和

![Slide 15：分块矩阵乘法第 2 步基于共享内存计算部分和](/assets/slides/lec03-gpu-acceleration/slide-15.jpg)

**第 2 步**（Step 2）：

- 线程块中的每个线程仅使用共享内存中的当前分块 $A_{\text{tile}}$（蓝色 $4 \times 4$）与 $B_{\text{tile}}$（绿色 $4 \times 4$，原图拼写为 `Btitle`）来计算对应的部分和（partial sum）；
- 所有线程再次调用 `__syncthreads()` 相互等待计算完成，避免较快的线程提前进入下一阶段覆盖共享内存中尚在被其他线程读取的数据。

**左侧图示解析**：矩阵 $A$ 与 $B$ 的其余全局内存区域被隐去，表明本阶段所有数据读取均完全在片上共享内存中的 $A_{\text{tile}}$ 与 $B_{\text{tile}}$ 内完成，无需访问全局内存。

---

### Slide 16 · 矩阵乘法分块（Tiling）：第 3 步加载下一个数据块

![Slide 16：分块矩阵乘法第 3 步加载下一组 Tile](/assets/slides/lec03-gpu-acceleration/slide-16.jpg)

**第 3 步（并行执行）**（Step 3, simultaneously）：

- 将每个输入矩阵沿归约维度前进后的下一个分块加载到共享内存中；
- 线程块中的每个线程再次各负责加载 1 个元素（同时需配合 `__syncthreads()` 等待加载完成）。

**左侧图示解析**：相对于第 1 步，蓝色分块在矩阵 $A$ 中向右滑动一格（行区间不变，列区间移至右侧 $4 \times 4$），绿色分块在矩阵 $B$ 中向下滑动一格（列区间不变，行区间移至下方 $4 \times 4$），两者覆盖共享内存中的旧分块，为红色 $C$ 子块累加后续乘积项。

---

### Slide 17 · 矩阵乘法分块（Tiling）：第 4 步累加更新部分和

![Slide 17：分块矩阵乘法第 4 步更新部分和](/assets/slides/lec03-gpu-acceleration/slide-17.jpg)

**第 4 步**（Step 4）：

- 线程块中的每个线程利用共享内存中新加载的 $A_{\text{tile}}$ 与 $B_{\text{tile}}$（原图标注为 `Btitle`）继续做乘加运算，累加更新各自维护的部分和；
- 块内线程相互等待全部计算完成（`__syncthreads()`）。

**左侧图示解析**：此时共享内存驻留的是沿 $K$ 维推进后的第二组 $4 \times 4$ 子块，计算完全发生在片上 SRAM 与寄存器之间。

---

### Slide 18 · 矩阵乘法分块（Tiling）：第 5、6、7、8 步持续迭代

![Slide 18：分块矩阵乘法后续分块循环迭代](/assets/slides/lec03-gpu-acceleration/slide-18.jpg)

**第 5、6、7、8……步**（Step 5, 6, 7, 8 ...）：

- 对更长公共维度上的后续分块不断重复「加载至共享内存 $\to$ 同步 $\to$ 计算累加部分和 $\to$ 同步」的循环，直至遍历完所有 $N / \text{TILE\_WIDTH}$ 个分块阶段，最后将最终累加结果写回全局内存中的 $C$。

**访存收益总结**：当分块边长为 $T$ 时，全局内存访问总量减少为朴素实现的 $\frac{1}{T}$，计算访存比提升 $T$ 倍（由 $0.25\text{ FLOP/B}$ 提升至 $0.25T\text{ FLOP/B}$）。

---

## 三、内存并行性、合并访存与共享内存 Bank Conflict

### Slide 19 · 提纲进度：内存并行性

![Slide 19：提纲切换至内存并行性](/assets/slides/lec03-gpu-acceleration/slide-19.jpg)

**提纲：GPU 加速技术**（当前红色箭头指向第 2 项）：

- 分块计算（Tiling，Chap 5）
- **$\Rightarrow$ 内存并行性**（Memory parallelism，Chap 5 & 6）
- 稀疏矩阵乘法（Sparse Matrix Multiplication）
- cuBLAS

---

### Slide 20 · 片上存储资源限制（H100 vs. A100）

![Slide 20：H100 与 A100 的片上资源限制对比](/assets/slides/lec03-gpu-acceleration/slide-20.jpg)

**内存与片上资源限制**（Memory Restriction）：下表对比了 NVIDIA H100 与 A100 的关键规格，其中底部红框重点圈出了单个 SM 的共享内存与寄存器容量上限：

| 硬件指标（GPU） | NVIDIA H100 | NVIDIA A100 |
| :--- | :--- | :--- |
| **FP32 峰值算力** | 67 teraFLOPS | 19.5 teraFLOPS |
| **显存容量与类型**（Memory） | 80GB HBM3 | 80GB HBM2e |
| **显存带宽**（Memory Bandwidth） | 3.35 TB/s | 2 TB/s |
| **流多处理器数量**（SMs） | 132 | 104 |
| **每 SM 共享内存容量**（Shared memory per SM） | **256K** | **192K** |
| **每 SM 寄存器数量**（Registers per SM） | **64K** | **64K** |

> 注：上表数值完全忠实于原幻灯片（如 A100 栏按原页标注为 104 个 SM，实际 A100 芯片启用 108 个 SM）。红框强调：SM 内的共享内存（192 KB / 256 KB）与 32 位寄存器文件（64K 个）是有限且被驻留在该 SM 上的所有线程块共同切分的稀缺资源。

---

### Slide 21 · 线程寄存器配额与分块共享内存占用测算

![Slide 21：寄存器配额与 32x32 分块共享内存开销测算](/assets/slides/lec03-gpu-acceleration/slide-21.jpg)

左侧复用 CUDA 设备内存层次图（展示 Grid、Block、Shared Memory、Registers 与 Thread 归属关系），右侧给出具体的资源受限计算示例：

- **寄存器配额约束**：若某个 SM / 分区分配了 1,024 个线程与 16,384 个寄存器，则：
  - 每个线程最多只能使用 $\frac{16,384}{1,024} = 16$ 个寄存器。
- **共享内存上限**：每个线程块最多可使用 192 KB 的共享内存（以 A100 级别为例，受硬件配置上限约束）。
- **分块共享内存占用示例**（Tiled memory，假设 FP32 每元素 4 字节、分块尺寸为 $32 \times 32$）：
  - `As`：$32 \times 32 \times 4\text{ B} = 4\text{ KB}$
  - `Bs`：$32 \times 32 \times 4\text{ B} = 4\text{ KB}$

单块共占用 $8\text{ KB}$ 共享内存，因此在共享内存维度上同一 SM 可同时驻留多个线程块以提高占用率（Occupancy），隐藏访存延迟。

---

### Slide 22 · 空间局部性与 DRAM 突发传输组织

![Slide 22：行主序内存布局与 DRAM 突发传输](/assets/slides/lec03-gpu-acceleration/slide-22.jpg)

**局部性与突发传输组织**（Locality / Bursts Organization）：

- 硬件每次访存事务以 **32 字节**（32-byte）为粒度进行访问；
- 同一个线程束（Warp）内的连续内存访问会被硬件**合并**（coalesced）为一次或极少数几次内存事务；
- C 语言与 CUDA 采用**行主序**（Row-major format）存储多维数组；
- 行主序布局使得沿行方向的连续访存能够触发 **DRAM 突发传输**（DRAM burst），吞吐远高于离散的逐个独立访问。

**左侧图示解析**：一个 $4 \times 4$ 的二维矩阵 $M$ 按行着四色——第 0 行黄色（$M_{0,0}\sim M_{0,3}$）、第 1 行棕色（$M_{1,0}\sim M_{1,3}$）、第 2 行深蓝色（$M_{2,0}\sim M_{2,3}$）、第 3 行绿色（$M_{3,0}\sim M_{3,3}$）。在线性化的一维内存地址空间中，各行依次首尾相接、按地址递增顺序连续排列（Linearized order in increasing address）。

---

### Slide 23 · 合并内存访问（高效）

![Slide 23：合并内存访问示意图](/assets/slides/lec03-gpu-acceleration/slide-23.jpg)

**合并内存访问（快）**（Coalesced Memory Access (fast)）：

- **图示解析**：内存地址轴按 32 字节（32B）扇区划分（图中标注了 `0`、`128`、`160`、`192`、`224`、`256`、`384`、`512`）。同一 Warp 内各个线程请求的访存地址（顶部黑色向下箭头）紧密连续，全部落在 `128` 至 `256` 这 4 个连续的绿色 32B 扇区（合计 128B 缓存行）内。
- **核心优势**：单次（或最少次数的）内存加载事务即可同时满足 Warp 内多个线程的数据需求（one memory load to serve multiple threads in a warp），显存带宽利用率达到最优。

---

### Slide 24 · 非合并内存访问（低效）

![Slide 24：非合并内存访问示意图](/assets/slides/lec03-gpu-acceleration/slide-24.jpg)

**非合并内存访问（慢）**（Uncoalesced Memory Access (slow)，原图标题拼作 `Acess`）：

- **图示解析**：同一 Warp 内相邻线程请求的地址彼此间隔 32 字节（箭头分别指向 `128`、`160`、`192`、`224`、`256`……横跨至 `512`），绿色高亮区域覆盖了大量并未被使用的字节。
- **性能瓶颈**：地址相隔 32 字节时，仅服务两个线程就需要发起两次独立的内存加载事务（32 bytes apart, need two loads for two threads!）。每次 32B 突发传输中仅极少数有效字节被利用，带宽严重浪费。

---

### Slide 25 · 矩阵转置示例

![Slide 25：矩阵转置坐标映射示意图](/assets/slides/lec03-gpu-acceleration/slide-25.jpg)

**矩阵转置示例**（Matrix Transpose Example）：

- **图示解析**：左侧为原始矩阵（行、列索引均从 $0, 1, 2, 3, 4, \dots, N$ 标注），右侧为转置后的矩阵。
- 图中绿色高亮方格直观展示了转置规则：原矩阵中位于第 4 行、第 1 列的元素 $(4, 1)$，经过转置箭头后被写入目标矩阵的第 1 行、第 4 列位置 $(1, 4)$，即满足 $C[j, i] = A[i, j]$。

---

### Slide 26 · 矩阵转置的朴素 CUDA 实现

![Slide 26：朴素矩阵转置 CUDA 核函数代码](/assets/slides/lec03-gpu-acceleration/slide-26.jpg)

**矩阵转置的朴素实现**（Naïve Implementation of Matrix Transpose）：

```cuda
/* macro to index a 1D memory array with 2D indices in row-major order */
/* ld is the leading dimension, i.e. the number of columns in the matrix */
#define INDX( row, col, ld ) ( ( (row) * (ld) ) + (col) )

__global__ void naive_cuda_transpose(int m, float *a, float *c ) {
    int myCol = blockDim.x * blockIdx.x + threadIdx.x;
    int myRow = blockDim.y * blockIdx.y + threadIdx.y;
    if( myRow < m && myCol < m ) {
        c[INDX( myCol, myRow, m )] = a[INDX( myRow, myCol, m )];
    } /* end if */
    return;
}
```

- **宏定义说明**：`INDX(row, col, ld)` 用于以行主序将二维索引 `(row, col)` 映射到一维数组下标，其中 `ld` 为主维度（leading dimension），即矩阵的列数。
- 每个线程计算自身的全局列号 `myCol` 与全局行号 `myRow`，在边界检查 `myRow < m && myCol < m` 通过后，直接将 `a[myRow, myCol]` 赋值给 `c[myCol, myRow]`。

---

### Slide 27 · 二维线程索引到原数组与转置数组的映射推导

![Slide 27：原数组与转置数组的一维下标映射图解](/assets/slides/lec03-gpu-acceleration/slide-27.jpg)

**左侧网格图示**：整个矩阵按 `blockIdx.x`（横向）与 `blockIdx.y`（纵向）划分网格，深灰色方块表示某一特定线程，其块内坐标为 `(threadIdx.x, threadIdx.y)`（红色箭头指向该元素）。

**右侧索引推导与箭头对应关系**：

1. **当前元素上方有多少行？**（how many rows before?）
   - `row = blockDim.y * blockIdx.y + threadIdx.y`
2. **当前元素左侧有多少列？**（how many columns before?）
   - `col = blockDim.x * blockIdx.x + threadIdx.x`
3. **在原始数据数组中的一维位置**（pos in original data array?，图中红色箭头填入）：
   - `[blockDim.y * blockIdx.y + threadIdx.y] * #cols + [blockDim.x * blockIdx.x + threadIdx.x]`
4. **在转置后数组中的一维位置**（pos in transposed array?，图中紫色箭头交换行列填入）：
   - `[blockDim.x * blockIdx.x + threadIdx.x] * #cols + [blockDim.y * blockIdx.y + threadIdx.y]`

---

### Slide 28 · 思考：朴素转置的内存访问是否合并？

![Slide 28：分析朴素矩阵转置的合并访存问题](/assets/slides/lec03-gpu-acceleration/slide-28.jpg)

**核心问题：内存访问是合并的吗？**（Is memory access coalesced?）

对照朴素转置核函数的核心赋值语句：

```cuda
/* macro to index a 1D memory array with 2D indices in row-major order */
/* ld is the leading dimension, i.e. the number of columns in the matrix */
#define INDX( row, col, ld ) ( ( (row) * (ld) ) + (col) )

__global__ void naive_cuda_transpose(int m, float *a, float *c ) {
    int myCol = blockDim.x * blockIdx.x + threadIdx.x;
    int myRow = blockDim.y * blockIdx.y + threadIdx.y;
    if( myRow < m && myCol < m ) {
        c[INDX( myCol, myRow, m )] = a[INDX( myRow, myCol, m )];
    } /* end if */
    return;
}
```

**访存模式诊断**：在 CUDA 中，同一 Warp 内连续线程的 `threadIdx.x` 连续递增（`0, 1, 2, ...`），而 `threadIdx.y` 保持不变。

- **读取 `a[INDX(myRow, myCol, m)]`**：展开为 `a[myRow * m + myCol]`。随 `threadIdx.x` 加 1，访存地址步长为 1 个元素（4 字节）——**读操作是合并的（Coalesced）**。
- **写入 `c[INDX(myCol, myRow, m)]`**：展开为 `c[myCol * m + myRow]`。随 `threadIdx.x` 加 1，访存地址步长为 $m$ 个元素（跨行大步长）——**写操作是非合并的（Uncoalesced）**，导致严重的全局内存写入性能退化。

---

### Slide 29 · 提升访存效率的关键思路：引入共享内存

![Slide 29：利用共享内存中转实现转置的合并读写](/assets/slides/lec03-gpu-acceleration/slide-29.jpg)

**提升内存效率的关键思路：使用共享内存**（Key idea to improve memory efficiency: Use Shared memory）

**图示解析**：

1. **合并读取入片上**：线程块首先以**行主序合并读取**的方式，将全局内存中输入矩阵 `a` 的当前数据块（左下角深灰色方块，由 `blockIdx.x`、`blockIdx.y` 及 `threadIdx.x`、`threadIdx.y` 定位）搬运至片上**共享内存**（右侧浅蓝色方块 `shared mem`，下方粗箭头指向共享内存）。
2. **块内转置与合并写出**：在高速片上共享内存中完成局部坐标转置后，再调整线程与目标块元素的对应关系，以**行主序合并写入**的方式将整个转置后的子块写回全局内存目标矩阵 `c` 的转置块位置（上方粗箭头指向右上角浅灰色方块）。

由此，全局内存的读与写**双方均实现合并访存**，而跨行重排仅在极低延迟的片上共享内存内部发生。

---

### Slide 30 · 基于共享内存的合并访存矩阵转置实现

![Slide 30：合并访存的共享内存矩阵转置代码](/assets/slides/lec03-gpu-acceleration/slide-30.jpg)

**矩阵转置（合并访存版本）**（Matrix Transpose (coalesced)）：

```cuda
__global__ void smem_cuda_transpose(int m, float *a, float *c ) {
    __shared__ float smemArray[THREADS_PER_BLOCK_X][THREADS_PER_BLOCK_Y];
    const int tileCol = blockDim.x * blockIdx.x;
    const int tileRow = blockDim.y * blockIdx.y;

    smemArray[threadIdx.x][threadIdx.y] = a[INDX( tileRow + threadIdx.y, tileCol + threadIdx.x, m )];

    __syncthreads();

    c[INDX( tileCol + threadIdx.y, tileRow + threadIdx.x, m )] = smemArray[threadIdx.y][threadIdx.x];
    return;
}
```

**合并访存验证**（同一 Warp 内 `threadIdx.x` 连续变化，`threadIdx.y` 固定）：

- **全局读** `a[INDX(tileRow + threadIdx.y, tileCol + threadIdx.x, m)]`：列索引随 `threadIdx.x` 步长为 1 递增 $\implies$ **合并读取**；写入共享内存时交换维度存入 `smemArray[threadIdx.x][threadIdx.y]`，完成片上转置。
- **同步屏障** `__syncthreads()`：确保整个线程块的数据全部写入共享内存。
- **全局写** `c[INDX(tileCol + threadIdx.y, tileRow + threadIdx.x, m)]`：注意此时目标块的基址交换为行 `tileCol`、列 `tileRow`，但块内行偏移依然绑定 `threadIdx.y`、列偏移依然绑定 `threadIdx.x`，因此目标写入地址同样随 `threadIdx.x` 步长为 1 递增 $\implies$ **合并写入**；而读共享内存按 `smemArray[threadIdx.y][threadIdx.x]` 取出已转置好的元素。

---

### Slide 31 · 共享内存存储体冲突（Bank Conflict）

![Slide 31：共享内存 32 个存储体与 Bank Conflict 对比图](/assets/slides/lec03-gpu-acceleration/slide-31.jpg)

**共享内存存储体冲突**（Shared Memory Bank Conflict）：

- 共享内存被划分为 **32 个存储体**（32 banks），每个存储体宽 **4 字节（32 位）**；
- 如果同一 Warp 内的多个线程同时访问**同一个存储体中的不同元素**，这些访问将被硬件**串行化**执行（access to same bank's different element will be sequential），造成性能下降。

**左右对比图详解**（图中方格的**背景颜色**代表所属的共享内存 Bank 编号 `0..31`，方格内的**数字 `0, 1, 2, ..., 31`** 代表访问该元素的 **Warp 索引**，即 `Warp index`；假设共享内存数组为 $32 \times 32$）：

- **左图：`smemArray[threadIdx.x][threadIdx.y]` —— 存在 Bank Conflict，速度慢**（Bank Conflict, slower）
  - 同一 Warp（例如编号为 `0` 的 Warp，固定 `threadIdx.y = 0`，`threadIdx.x` 取遍 `0..31`）纵向访问最左侧整列，这一列 32 个元素全部呈现浅绿色——全部落在 **Bank 0**！
  - 结果触发 **32 路存储体冲突**，硬件被迫分 32 个串行周期完成该次访问。
- **右图：`smemArray[threadIdx.y][threadIdx.x]` —— 无 Bank Conflict，速度快**（No Bank Conflict, faster）
  - 同一 Warp（编号为 `0` 的 Warp）横向访问最上方整行，32 个元素呈现 32 种不同颜色，分别均匀落在 **Bank 0 至 Bank 31**。
  - 所有 32 个线程在单次事务内完全并行完成访问，零冲突。

---

### Slide 32 · 定位共享内存转置代码中的 Bank Conflict

![Slide 32：共享内存转置代码中的 Bank Conflict 定位](/assets/slides/lec03-gpu-acceleration/slide-32.jpg)

**矩阵转置（合并访存，但仍含 Bank Conflict）**（Matrix Transpose (coalesced)）：

```cuda
__global__ void smem_cuda_transpose(int m, float *a, float *c ) {
    __shared__ float smemArray[THREADS_PER_BLOCK_X][THREADS_PER_BLOCK_Y];
    const int tileCol = blockDim.x * blockIdx.x;
    const int tileRow = blockDim.y * blockIdx.y;

    smemArray[threadIdx.x][threadIdx.y] = a[INDX( tileRow + threadIdx.y, tileCol + threadIdx.x, m )];
    // ↑ 此处写入 smemArray[threadIdx.x][threadIdx.y] 发生 bank conflict

    __syncthreads();

    c[INDX( tileCol + threadIdx.y, tileRow + threadIdx.x, m )] = smemArray[threadIdx.y][threadIdx.x];
    // ↑ 此处读取 smemArray[threadIdx.y][threadIdx.x] 无 bank conflict（no bank conflict）
    return;
}
```

原图在两行核心语句下方分别标注了诊断结果：

- 第一条共享内存写入语句（按列写 `smemArray[threadIdx.x][threadIdx.y]`）：**存在存储体冲突**（bank conflict）；
- 第二条共享内存读取语句（按行读 `smemArray[threadIdx.y][threadIdx.x]`）：**无存储体冲突**（no bank conflict）。

---

### Slide 33 · 消除 Bank Conflict：共享内存数组填充（+1 Padding）

![Slide 33：通过列宽加 1 填充消除 Bank Conflict 的转置代码](/assets/slides/lec03-gpu-acceleration/slide-33.jpg)

**矩阵转置（合并访存且无存储体冲突）**（Matrix Transpose (coalesced, no bank conflict)）：

仅需将共享内存二维数组的第二维大小从 `THREADS_PER_BLOCK_Y` 修改为 **`THREADS_PER_BLOCK_Y+1`**（原图中以红色粗体高亮）：

```cuda
__global__ void smem_cuda_transpose(int m, float *a, float *c ) {
    __shared__ float smemArray[THREADS_PER_BLOCK_X][THREADS_PER_BLOCK_Y+1];
    const int tileCol = blockDim.x * blockIdx.x;
    const int tileRow = blockDim.y * blockIdx.y;

    smemArray[threadIdx.x][threadIdx.y] = a[INDX( tileRow + threadIdx.y, tileCol + threadIdx.x, m )];
    // ↑ no bank conflict（无存储体冲突）

    __syncthreads();

    c[INDX( tileCol + threadIdx.y, tileRow + threadIdx.x, m )] = smemArray[threadIdx.y][threadIdx.x];
    // ↑ no bank conflict（无存储体冲突）
    return;
}
```

增加 1 列填充（Padding）后，两处共享内存访问全部变为 **no bank conflict**，同时保持全局内存的合并读与合并写。

---

### Slide 34 · 填充后的全新存储体映射结构

![Slide 34：列宽加 1 填充后的新共享内存 Bank 布局](/assets/slides/lec03-gpu-acceleration/slide-34.jpg)

**全新存储体结构**（New Bank Structure）：

**左右对比图详解**：数组宽度由 32 列扩展为 33 列（最右侧多出一列未存储数据的填充列），每一行的起始 Bank 编号相对上一行依次错开 1 位（因为 $33 \equiv 1 \pmod{32}$），相邻行的同列元素背景颜色逐行斜移：

- **左图：`smemArray[threadIdx.x][threadIdx.y]`**
  - Warp 0 纵向访问最左侧第 0 列，各行元素分别落在 Bank 0、Bank 1、Bank 2、$\dots$、Bank 31（32 种不同颜色）$\implies$ **完全无冲突**。
- **右图：`smemArray[threadIdx.y][threadIdx.x]`**
  - Warp 0 横向访问最上方第 0 行，32 个元素依然依次落在 Bank 0 至 Bank 31（32 种不同颜色）$\implies$ **同样无冲突**。
- **底部结论**：无存储体冲突，执行更快（No Bank Conflict, faster）。

---

## 四、实时编码：分块矩阵乘法 CUDA 核函数

### Slide 35 · 实时编码环节：分块矩阵乘法

![Slide 35：实时编码任务与代码仓库链接](/assets/slides/lec03-gpu-acceleration/slide-35.jpg)

**实时编码环节：分块矩阵乘法**（Live Coding Session: Tiled Matrix Multiplication）

- **编程任务**：实现一个基于共享内存分块的矩阵乘法 CUDA 核函数（Implement a kernel for tiled matrix multiplication）。
- **课程示例代码链接**：https://github.com/llmsystem/llmsys_code_examples/blob/main/cuda_acceleration_demo/matmul_tile.cu

---

### Slide 36 · 分块矩阵乘法 CUDA 完整核函数

![Slide 36：MatMulTiledKernel 完整实现代码](/assets/slides/lec03-gpu-acceleration/slide-36.jpg)

**分块矩阵乘法**（Tiled Matrix Multiplication）：

```cuda
#define TILE_WIDTH 2
__global__ void MatMulTiledKernel(float* d_A, float* d_B, float* d_C, int N) {
    __shared__ float As[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Bs[TILE_WIDTH][TILE_WIDTH];

    // Determine the row and col of the P element to be calculated for the thread
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float Cvalue = 0;
    for(int ph = 0; ph < N/TILE_WIDTH; ++ph) {
        As[threadIdx.y][threadIdx.x] = d_A[row * N + ph * TILE_WIDTH + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = d_B[(ph * TILE_WIDTH + threadIdx.y) * N + col];
        __syncthreads();
        for(int k = 0; k < TILE_WIDTH; ++k) {
            Cvalue += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }
    d_C[row * N + col] = Cvalue;
}
```

**代码逐段解析**：

1. **片上缓冲区声明**：在共享内存中为当前线程块分配两个 `TILE_WIDTH × TILE_WIDTH` 的二维数组 `As` 与 `Bs`（演示代码将 `TILE_WIDTH` 设为 2，实际部署时通常取 16 或 32）。
2. **输出坐标与累加器**：每个线程定位自己负责的输出元素 `(row, col)`，并在私有寄存器中初始化累加变量 `Cvalue = 0`。
3. **分阶段滑动循环**（`ph` 从 `0` 到 `N / TILE_WIDTH - 1`）：
   - **协同加载**：每个线程以合并访存的方式从全局内存 `d_A` 与 `d_B` 各加载 1 个元素写入 `As[threadIdx.y][threadIdx.x]` 与 `Bs[threadIdx.y][threadIdx.x]`；
   - **第一次 `__syncthreads()`**：保证整个分块完全载入共享内存后再开始计算；
   - **片上乘加计算**：内层循环 `k` 遍历 `0` 至 `TILE_WIDTH - 1`，直接从高速共享内存读取 `As` 和 `Bs` 累加到寄存器 `Cvalue`；
   - **第二次 `__syncthreads()`**：保证块内所有线程都已完成当前分块的计算，再进入下一轮 `ph` 覆写共享内存。
4. **结果写回**：全部阶段结束后，仅执行 1 次全局内存写入 `d_C[row * N + col] = Cvalue`。

---

## 五、稀疏矩阵存储（CSR）与稀疏矩阵-向量乘法（SpMV）

### Slide 37 · 提纲进度：稀疏矩阵乘法

![Slide 37：提纲切换至稀疏矩阵乘法](/assets/slides/lec03-gpu-acceleration/slide-37.jpg)

**提纲：GPU 加速技术**（当前红色箭头指向第 3 项）：

- 分块计算（Tiling，Chap 5）
- 内存并行性（Memory parallelism，Chap 5 & 6）
- **$\Rightarrow$ 稀疏矩阵乘法**（Sparse Matrix Multiplication）
- cuBLAS

---

### Slide 38 · 稀疏矩阵压缩行存储格式（CSR）

![Slide 38：稀疏矩阵 CSR 格式图解](/assets/slides/lec03-gpu-acceleration/slide-38.jpg)

**稀疏矩阵 —— CSR 格式**（Sparse Matrix - CSR / Compressed Sparse Row）

**左侧稀疏矩阵示例**（$4 \times 4$ 矩阵，空白格为零元素，按行着 4 种颜色标出 7 个非零元素）：

| 行 \ 列 | 0 | 1 | 2 | 3 |
| :--- | :---: | :---: | :---: | :---: |
| **第 0 行（橙色）** | $a$ | $0$ | $b$ | $c$ |
| **第 1 行（黄色）** | $0$ | $d$ | $0$ | $0$ |
| **第 2 行（蓝色）** | $0$ | $0$ | $e$ | $f$ |
| **第 3 行（绿色）** | $0$ | $0$ | $0$ | $g$ |

**右侧 CSR 三数组表示**（Compressed Sparse Row）：

- **行指针数组**（Row pointers，长度 $n + 1 = 5$）：`[0, 3, 4, 6, 7]`
  - 记录每一行的非零元素在 `Data` 与 `Column offsets` 中的起始下标，末尾哨兵值 `7` 等于总非零元素个数（NNZ）。例如第 0 行对应区间 `[0, 3)`（3 个元素），第 1 行对应 `[3, 4)`（1 个元素），第 2 行对应 `[4, 6)`（2 个元素），第 3 行对应 `[6, 7)`（1 个元素）。
- **列偏移 / 列索引数组**（Column offsets，长度 7）：`[0, 2, 3, 1, 2, 3, 3]`
  - 按行优先顺序存储每个非零元素所在的列号。
- **非零元素值数组**（Data，长度 7）：`[a, b, c, d, e, f, g]`
  - 按行优先顺序紧密存储全部非零数值，彻底省去对零元素的存储与计算。

---

### Slide 39 · 稀疏矩阵-向量乘法（SpMV）串行算法与数据结构实例

![Slide 39：稀疏矩阵-向量乘法图解与串行代码](/assets/slides/lec03-gpu-acceleration/slide-39.jpg)

**稀疏矩阵-向量乘法**（Sparse Matrix-Vector Multiplication，$Y \leftarrow A \times X + Y$）

**左侧上方计算示意**：一个 $4 \times 4$ 稀疏矩阵 $A$（灰色方块标出非零位置：第 0 行在列 0、2；第 1 行为全零行；第 2 行在列 1、2、3；第 3 行在列 0、3）与长度为 4 的向量 $X$ 相乘，再加上向量 $Y$，得到更新后的结果向量 $Y$。

**左侧下方对应的 CSR 数组实例**（箭头清晰标出 `row_ptr` 各项指向 `data` 数组的起始位置，末尾 `7` 指向数组尾部的虚线哨兵位）：

- `row_ptr`：`[0, 2, 2, 5, 7]`（注意第 1 行的起始与结束指针均为 `2`，表明第 1 行没有非零元素）
- `data`：`[3, 1, 2, 4, 1, 1, 1]`
- `col_index`：`[0, 2, 1, 2, 3, 0, 3]`

**右侧串行 C 代码实现**：

```c
for(int row = 0; row < n; row++) {
    float dot = 0;
    int row_start = row_ptr[row];
    int row_end = row_ptr[row + 1];
    for(int el = row_start; el < row_end; el++)
    {
        dot += x[col_index[el]] * data[el];
    }
    y[row] += dot;
}
```

---

### Slide 40 · 稀疏矩阵-向量乘法（SpMV）CUDA 并行核函数

![Slide 40：基于 CSR 的 SpMV CUDA 核函数实现](/assets/slides/lec03-gpu-acceleration/slide-40.jpg)

**稀疏矩阵-向量乘法（CUDA 并行实现）**（Sparse Matrix-Vector Multiplication）：

```cuda
__global__ void SpMVCSRKernel(float *data, int *col_index, int *row_ptr, float *x, float *y, int num_rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if(row < num_rows) {
        float dot = 0;
        int row_start = row_ptr[row];
        int row_end = row_ptr[row + 1];
        for(int elem = row_start; elem < row_end; elem++) {
            dot += x[col_index[elem]] * data[elem];
        }
        y[row] += dot;
    }
}
```

**并行映射说明**：将外层遍历矩阵各行的循环直接并行化，每个 CUDA 线程独立负责计算稀疏矩阵中某一行 `row = blockIdx.x * blockDim.x + threadIdx.x` 与向量 `x` 的稀疏点积。通过 `row_ptr[row]` 与 `row_ptr[row + 1]` 定位该行非零元素区间，累加结果至局部变量 `dot`，最终累加写回 `y[row]`。

---

## 六、cuBLAS 高性能基础线性代数库

### Slide 41 · 提纲进度：cuBLAS

![Slide 41：提纲切换至 cuBLAS](/assets/slides/lec03-gpu-acceleration/slide-41.jpg)

**提纲：GPU 加速技术**（当前红色箭头指向第 4 项）：

- 分块计算（Tiling，Chap 5）
- 内存并行性（Memory parallelism，Chap 5 & 6）
- 稀疏矩阵乘法（Sparse Matrix Multiplication）
- **$\Rightarrow$ cuBLAS**

---

### Slide 42 · cuBLAS 简介

![Slide 42：cuBLAS 概念与定位](/assets/slides/lec03-gpu-acceleration/slide-42.jpg)

**cuBLAS** 概述：

- **全称**：CUDA 基础线性代数子程序库（CUDA Basic Linear Algebra Subroutine library）；
- **核心定位**：一个轻量级高性能计算库，专门针对通用矩阵-矩阵乘法（GEneral Matrix-to-matrix Multiply，GEMM）及各类标准线性代数运算进行了深度硬件优化。

---

### Slide 43 · cuBLAS 核心 API：上下文管理与向量点积

![Slide 43：cuBLAS 句柄生命周期管理与向量点积 API](/assets/slides/lec03-gpu-acceleration/slide-43.jpg)

**cuBLAS APIs（初始化、销毁与 Level-1 向量点积）**：

- **调用前必须执行**（创建并初始化 cuBLAS 上下文句柄）：

```cuda
cublasStatus_t cublasCreate(cublasHandle_t *handle)
```

- **使用完毕后必须执行**（释放 cuBLAS 上下文句柄及关联硬件资源）：

```cuda
cublasStatus_t cublasDestroy(cublasHandle_t handle)
```

- **单精度浮点向量点积**（float vector dot product）：

```cuda
cublasStatus_t cublasSdot (cublasHandle_t handle, int n,
    const float *x, int incx,
    const float *y, int incy,
    float *result)
```

其中 `n` 为向量元素个数，`incx` 与 `incy` 分别为向量 `x` 和 `y` 的存储步长（stride），`result` 指向输出点积标量。

---

### Slide 44 · cuBLAS 核心 API：矩阵-向量乘法（cublasSgemv）

![Slide 44：cuBLAS 单精度矩阵-向量乘法 cublasSgemv API](/assets/slides/lec03-gpu-acceleration/slide-44.jpg)

**cuBLAS APIs（Level-2 矩阵-向量乘法）**：

- **矩阵-向量乘积**（Matrix vector product）：

$$y = \alpha A \cdot x + \beta y$$

对应的函数签名如下：

```cuda
cublasStatus_t cublasSgemv(cublasHandle_t handle,
    cublasOperation_t trans,
    int m, int n,
    const float *alpha,
    const float *A, int lda,
    const float *x, int incx,
    const float *beta,
    float *y, int incy)
```

其中 `trans` 指定是否对矩阵 `A` 进行转置，`m`、`n` 为矩阵 `A` 的行数与列数，`lda` 为矩阵 `A` 的主维度（leading dimension），`alpha` 与 `beta` 为标量系数指针，`incx`、`incy` 分别为向量 `x`、`y` 的步长。

---

### Slide 45 · cuBLAS 核心 API：矩阵-矩阵乘法（cublasSgemm）

![Slide 45：cuBLAS 单精度通用矩阵乘法 cublasSgemm API](/assets/slides/lec03-gpu-acceleration/slide-45.jpg)

**cuBLAS APIs（Level-3 通用矩阵乘法 GEMM）**：

- **矩阵-矩阵乘法**（Matrix matrix multiplication）：

$$C = \alpha A \cdot B + \beta C$$

对应的函数签名如下：

```cuda
cublasStatus_t cublasSgemm(cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k, const float *alpha,
    const float *A, int lda,
    const float *B, int ldb,
    const float *beta,
    float *C, int ldc)
```

其中 `transa` 与 `transb` 分别指定是否对矩阵 `A`、`B` 进行转置，`m`、`n`、`k` 定义乘法维度（输出矩阵 $C$ 为 $m \times n$，内积公共维度为 $k$），`lda`、`ldb`、`ldc` 分别为矩阵 `A`、`B`、`C` 的主维度，`alpha` 与 `beta` 为缩放系数指针。

---

## 七、课程总结与随堂测验

### Slide 46 · GPU 加速技术总结

![Slide 46：GPU 加速核心技术总结](/assets/slides/lec03-gpu-acceleration/slide-46.jpg)

**GPU 加速总结**（Summary of GPU Acceleration）：

- **面向高效矩阵计算的分块技术**（Tiling for efficient matrix computation）：借助片上共享内存复用数据、显著提高计算访存比；
- **合并内存访问**（Coalesced memory access）：对齐线程束访存模式以充分利用 DRAM 突发传输，并结合共享内存填充消除 Bank Conflict；
- **稀疏矩阵表示与乘法**（Sparse matrix representation and multiplication）：采用 CSR 压缩格式高效存储非零元素并实现并行 SpMV；
- **cuBLAS**：
  - 开箱即用的高性能向量运算、矩阵-向量乘法与矩阵-矩阵乘法（readily available vector, matrix-vector, matrix-matrix operations）。

---

### Slide 47 · 随堂测验

![Slide 47：随堂测验封面页](/assets/slides/lec03-gpu-acceleration/slide-47.jpg)

- **随堂测验**（Quiz）：本页为课堂现场随堂测验环节过渡页，用于检验学生对本讲分块计算、计算访存比、合并访存、共享内存 Bank Conflict 及 CSR 稀疏矩阵乘法的掌握情况。
