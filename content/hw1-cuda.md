本作业要求在 CUDA C++ 中实现面向张量运算的高性能核函数（CUDA Kernel），并通过 CUDA 后端将其集成到 MiniTorch 框架的 Python 接口中。核心训练目标聚焦于并行计算编程模型与 GPU 加速技术。

相关前置课程与后续拓展内容可参考 [Lecture 02：GPU 编程基础](../lec02-gpu-programming/)、[Lecture 03：GPU 性能加速](../lec03-gpu-acceleration/) 与 [Lecture 04：深度学习框架与自动微分](../lec04-dlframework/)。

### 题目与分值总览

| 题目 | 任务内容 | 涉及文件 | 测试命令过滤器 | 分值 |
| :--- | :--- | :--- | :--- | :---: |
| **Problem 1** | 逐元素映射算子 `mapKernel` 实现与集成 | `src/combine.cu` | `-k "cuda_one_args"` | 15 分 |
| **Problem 2** | 逐元素二元算子 `zipKernel`（20 分）与 Python 集成（5 分） | `src/combine.cu`、`minitorch/cuda_kernel_ops.py` | `-k "cuda_two_args"` | 25 分 |
| **Problem 3** | 沿指定维度归约算子 `reduceKernel`（20 分）与 Python 集成（5 分） | `src/combine.cu`、`minitorch/cuda_kernel_ops.py` | `-k "cuda_reduce"` | 25 分 |
| **Problem 4** | 矩阵乘法算子 `MatrixMultiplyKernel`（25 分）与 Python 集成（5 分） | `src/combine.cu`、`minitorch/cuda_kernel_ops.py` | `-k "cuda_matmul"` | 30 分 |
| **Problem 5** | 全量 CUDA 综合集成测试 | 全部实现文件 | `-k "cuda"` | 5 分 |
| **总计** | | | | **100 分** |

## 环境配置（Environment Setup）

初始代码仓库地址为 [llmsystem/llmsys_hw1.git](https://github.com/llmsystem/llmsys_hw1.git)。

### 先决条件与计算资源

完成本作业需要一台配备 NVIDIA GPU 的机器：

- **课程官网推荐方式（PSC 集群）**：建议使用学校为本课程提供的 **PSC 账户**（Pittsburgh Supercomputing Center）登录带 GPU 的计算节点或虚拟机（课程配套提供了登录指南）。你也可以自行使用 AWS 额度或其他云服务商提供的 GPU 实例，但课程组**不保证**对这些第三方环境提供技术支持。
- **代码仓库说明的备选方式**：也可以先在免费的 Google Colab（类似 Jupyter Notebook 且提供 GPU 运行时）中开发与调试，或后续使用 AWS 额度与 PSC 账户访问配备更高规格 GPU 的虚拟机。

### 配置 Python 虚拟环境与安装依赖

请确保使用 **Python 3.12 及以上版本**，可通过以下命令检查当前环境版本：

```bash
python --version
python3 --version
```

强烈建议为作业创建独立的虚拟环境，使作业所需的依赖包与系统环境隔离。课程官网推荐使用轻量、易用且可直接指定 Python 版本的 [uv](https://docs.astral.sh/uv/)；仓库文档中亦给出了标准 `venv` 或 `anaconda` 的等价流程，两种方式任选其一即可。

#### 方式一：使用 `uv`（Fall 2026 课程官网推荐）

1. 创建并激活 Python 3.12 虚拟环境：

```bash
uv venv --python=3.12
source .venv/bin/activate
```

2. 克隆初始代码仓库并安装依赖：

```bash
# EXAMPLE WORKFLOW
git clone https://github.com/llmsystem/llmsys_hw1.git
cd llmsys_hw1
# If you are using PSC,
# Please request a compute node with a GPU and load the CUDA module before installing packages:
# module load anaconda3/2024.10-1
# module load cuda/12.4.0
uv pip install -r requirements.txt
uv pip install -Ue .
```

#### 方式二：使用 `venv` / `anaconda`（仓库 README 流程）

1. 创建并激活虚拟环境：

```bash
python -m venv venv
source venv/bin/activate
```

2. 克隆初始代码仓库并安装依赖：

```bash
git clone https://github.com/llmsystem/llmsys_hw1.git
cd llmsys_hw1
# If you are using PSC,
# please load the CUDA module before installing packages:
# module load cuda/12.6.0
python -m pip install -r requirements.txt
python -m pip install -Ue .
```

### 验证安装与准备编译目录

运行以下命令验证 `minitorch` 是否已正确安装：

```bash
python -c "import minitorch; print('Success: minitorch is installed correctly');" 2>/dev/null || echo "Error: Failed to import minitorch. Please check your installation."
```

随后创建用于存放已编译 CUDA 动态库的目录：

```bash
mkdir minitorch/cuda_kernels
```

## 代码目录结构（Code Files Layout）

本作业核心修改集中在以下两个文件：

```text
minitorch/                  # The minitorch source code
    cuda_kernel_ops.py      # Connects Tensor backend with the CUDA kernels
                              (integrated with each problem)
src/
    combine.cu              # CUDA kernels implementation (Problems 1-4)
```

## Problem 1：Map 算子 CUDA 核函数与集成（15 分）

本任务要求实现逐元素映射（element-wise map）运算的 CUDA 核函数，并将其与 MiniTorch 框架集成。Map 运算对输入张量的每一个元素应用一个一元函数，生成与输入形状相同的新张量。例如，对张量 `[1, 2, 3]` 应用 $f(x) = x^2$ 将得到 `[1, 4, 9]`。

> **提示（Note）**：请务必结合课堂讲义中的 CUDA 编程示例以及官方提供的 [CUDA 加速示例仓库（cuda_acceleration_demo）](https://github.com/llmsystem/llmsys_code_examples/tree/main/cuda_acceleration_demo) 进行对照学习。

需要填写代码的位置均以 `BEGIN HW1_1` 和 `END HW1_1` 标记。

请在 `src/combine.cu` 中实现用于逐元素映射运算的 CUDA 核函数 `mapKernel`：

```cpp
__global__ void mapKernel(scalar_t* out, ...){
    ...
}
```

### 实现提示（Hints）

- 每个线程负责处理输出张量中的**一个元素**。
- 利用线程索引（`threadIdx`）与线程块索引（`blockIdx`）计算全局线程 ID。
- 务必做好边界检查（bounds checking），避免越界显存访问。
- 正确处理多维张量基于步长（stride）的索引映射。

### 数据布局与步长（Data Layout and Strides）

在内存中表示多维张量时，框架采用**步长格式**（strides format）。通常在一维数组中表示二维矩阵会使用行主序（row-major）布局：

```text
A[i, j] = Adata[i * cols + j]
```

而在通用的步长格式下，元素地址由各维度的索引与对应步长的内积决定：

```text
A[i, j] = Adata[i * strides[0] + j * strides[1]]
```

具体示例如下：

```cpp
Adata = [1, 2, 3, 4, 5, 6, 7, 8]
A = [[1, 2, 3, 4], [5, 6, 7, 8]]
# To access (1, 2)
# Row major format
rows, cols = 2, 4
A[1][2] == Adata[1 * cols + 2]
# Strides format
strides = (4, 1)
A[1][2] = Adata[1 * strides[0] + 2 * strides[1]]
```

### 编译与测试（Testing and Compilation）

1. **重新编译 CUDA 核函数**：

   > **注意（Note）**：每次修改 `src/combine.cu` 后，都必须重新编译共享库 `combine.so`。

   ```bash
   nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
   ```

2. **运行单元测试**：

   ```bash
   python -m pytest -l -v -k "cuda_one_args"    # for map
   ```

   如果运行过程中遇到 *Fatal Error*，说明你的 CUDA 实现存在缺陷（如非法访存或越界）。可以在 CUDA 核函数中插入 `printf` 打印语句，输出中间变量的值以辅助定位问题。

## Problem 2：Zip 算子 CUDA 核函数与集成（25 分）

本任务要求实现逐元素二元运算（element-wise zip）的 CUDA 核函数，并将其集成到 MiniTorch 框架中。Zip 运算对两个输入张量的对应元素应用一个二元函数，生成相同（或广播后）形状的新张量。例如，对张量 `[1, 2, 3]` 与 `[4, 5, 6]` 应用加法 $f(x, y) = x + y$，将得到 `[5, 7, 9]`。

### Part A：实现 `zipKernel`（20 分）

需要填写代码的位置以 `BEGIN HW1_2` 和 `END HW1_2` 标记。

请在 `src/combine.cu` 中实现逐元素二元运算的 CUDA 核函数 `zipKernel`：

```cpp
__global__ void zipKernel(scalar_t* out, ...){
    ...
}
```

#### 实现提示（Hints）

- 每个线程分别从两个输入张量中各读取一个对应元素并进行计算。
- 两个输入张量可能具有相同的形状，也可能是**可广播的**（broadcastable），需在索引转换时正确处理广播逻辑。
- 分别为两个输入张量处理基于步长（stride）的索引计算。
- 确保完善的线程边界检查。

### Part B：集成 Zip 算子（5 分）

需要填写代码的位置同样以 `BEGIN HW1_2` 和 `END HW1_2` 标记。

请在 `minitorch/cuda_kernel_ops.py` 中实现 `CudaKernelOps.zip` 静态方法：

```python
class CudaKernelOps(TensorOps):
    @staticmethod
    def zip(fn: Callable[[float, float], float]) -> Callable[[Tensor, Tensor], Tensor]:
        ...
```

### 编译与测试（Testing and Compilation）

重新编译共享库并运行 `zip` 相关测试：

```bash
nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
python -m pytest -l -v -k "cuda_two_args"    # for zip
```

## Problem 3：Reduce 算子 CUDA 核函数与集成（25 分）

本任务要求实现归约（reduction）运算的 CUDA 核函数，并将其集成到框架中。归约运算使用二元函数沿张量的指定维度聚合元素，生成维度降低（或该维长度为 1）的新张量。例如，对张量 `[[1, 2, 3], [4, 5, 6]]` 沿维度 `1` 求和，将得到 `[6, 15]`。

### Part A：实现 `reduceKernel`（20 分）

需要填写代码的位置以 `BEGIN HW1_3` 和 `END HW1_3` 标记。

请在 `src/combine.cu` 中实现沿指定维度聚合元素的 CUDA 核函数 `reduceKernel`：

```cpp
__global__ void reduceKernel(scalar_t* out, ...){
    ...
}
```

#### 实现提示——基础归约（Hints - Basic Reduction）

并行化归约算子的一种直观方法是：让输出张量中的每一个归约结果元素分别由一个独立的线程块（block）负责计算。`ReduceSum` 的基本思路如图 1 所示。在每个线程块内部，关键在于根据 `reduce_dim` 与输入张量的 `strides` 准确计算沿待归约维度的内存跨步（step）。

```text
输入张量（沿 dim=1 归约）                  线程块分配与输出
┌─────┬─────┬─────┐
│  1  │  2  │  3  │  ─── Block 0 (按 stride[reduce_dim] 遍历累加) ──▶ out[0] = 6
├─────┼─────┼─────┤
│  4  │  5  │  6  │  ─── Block 1 (按 stride[reduce_dim] 遍历累加) ──▶ out[1] = 15
└─────┴─────┴─────┘
```

*图 1（Figure 1）：归约加法（ReduceSum）的基本并行思路（对应原作业文档 `hw1/reduce.jpg`）。*

#### 实现提示——优化归约（Hints - Optimized Reduction，可选）

你也可以进一步优化单次归约运算内部的并行度：让同一个线程块内的线程先将数据加载到**共享内存**（shared memory）中，再通过**树形并行归约**（tree-based parallel reduction）逐层合并结果，如图 2 所示。下面是一个针对 `ReduceSum` 的简化优化版本伪代码<sup>[1]</sup>。

在本作业的实际实现中，你需要进一步思考：

1. 如何将这一范式推广到 `ReduceMultiply`（连乘归约）和 `ReduceMax`（最大值归约）等其他归约运算，并正确设置初始恒等元（identity value）。
2. 由于多维张量在底层以连续一维数组存储，如何准确沿任意指定轴执行归约——此时必须借助辅助函数 `to_index` 与 `index_to_position` 来完成多维坐标与一维存储偏移之间的换算。

官方提供的树形归约参考伪代码如下：

```cpp
__global__ void reduce0(int *g_idata, int *g_odata) {
    __shared__ int sdata[];
    int pos = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = g_idata[i];
    __syncthreads();
    for(int s = 1; s < blockDim.x; s *= 2) {
        if (tid % (2 * s) == 0) {
            sdata[tid] += sdata[tid+s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        g_odata[blockIdx.x] = sdata[0];
    }
}
```

> **实现注记**：上述原版伪代码第 3 行将块内线程索引命名为 `pos`，后续代码沿用了 NVIDIA 文档中的 `tid`（二者等价，均为 `threadIdx.x`）；编写实际代码时请统一变量名并处理非 2 的幂次长度的边界情况。

```text
Shared Memory sdata[]:
初始加载:  [x0]  [x1]  [x2]  [x3]  [x4]  [x5]  [x6]  [x7]
             │  ╱        │  ╱        │  ╱        │  ╱
s = 1:    [x0+1]      [x2+3]      [x4+5]      [x6+7]      (__syncthreads)
             │    ───────╱           │    ───────╱
s = 2:    [x0..3]                 [x4..7]                 (__syncthreads)
             │    ───────────────────╱
s = 4:    [x0..7] ──▶ tid == 0 写回 g_odata[blockIdx.x]
```

*图 2（Figure 2）：基于共享内存的树形并行归约示意图<sup>[1]</sup>（对应原作业文档 `hw1/reduction.png`）。*

### Part B：集成 Reduce 算子（5 分）

需要填写代码的位置以 `BEGIN HW1_3` 和 `END HW1_3` 标记。

请在 `minitorch/cuda_kernel_ops.py` 中实现 `CudaKernelOps.reduce` 静态方法：

```python
class CudaKernelOps(TensorOps):
    @staticmethod
    def reduce(
        fn: Callable[[float, float], float], reduce_value: float = 0.0
    ) -> Callable[[Tensor, int], Tensor]:
        ...
```

### 编译与测试（Testing and Compilation）

重新编译共享库并运行 `reduce` 相关测试：

```bash
nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
python -m pytest -l -v -k "cuda_reduce" # for reduce
```

## Problem 4：矩阵乘法 CUDA 核函数与集成（30 分）

本任务要求实现矩阵乘法（Matrix Multiplication）的 CUDA 核函数，并将其集成到 MiniTorch 框架中。矩阵乘法是深度学习中最核心的算子之一，同时蕴含极大的并行与访存优化空间。

### Part A：实现 `MatrixMultiplyKernel`（25 分）

需要填写代码的位置以 `BEGIN HW1_4` 和 `END HW1_4` 标记。

请在 `src/combine.cu` 中实现矩阵乘法 CUDA 核函数 `MatrixMultiplyKernel`：

```cpp
__global__ void MatrixMultiplyKernel(scalar_t* out, ...) {
    ...
}
```

#### 实现提示——简单并行化（Hints - Simple Parallelization）

矩阵乘法的一种直接并行方式是：为输出矩阵中的每一个元素分配一个独立线程，由该线程完成对应行与列的内积累加，如图 3 所示。更多细节可参阅教材 [Programming Massively Parallel Processors, 4th Ed](https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/?sso_link=yes&sso_link_from=cmu-edu) 中的 *Matrix Multiplication* 章节（课程网页标注为第 4.3 节，仓库文档标注为第 3.4 节）。

官方提供的简单并行化参考伪代码如下（课程网页版将输出矩阵写作 `out[row][col] = sum;`，与形参 `C` 含义相同）：

```cpp
__global__ void mm(float A[N][N], float B[N][N], float C[N][N]) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int row = idx / N;
    int col = idx % N;
    if (row < N && col < N) {
        float sum = 0.0;
        for (int k = 0; k < N; k++) {
            sum += A[row][k] * B[k][col];
        }
        C[row][col] = sum;
    }
}
```

```text
     A (N × K)                  B (K × N)                   C (N × N)
┌─────────────────┐        ┌───────┬───┬───────┐       ┌───────┬───┬───────┐
│                 │        │       │col│       │       │       │   │       │
├─────────────────┤        │       │ ↓ │       │       │       │   │       │
│  row ─────────▶ │   ×    │       │ B │       │   =   │   ────┼─▶*│       │ (row, col)
├─────────────────┤        │       │ ↓ │       │       │       │   │       │ 由单个线程计算
│                 │        │       │   │       │       │       │   │       │
└─────────────────┘        └───────┴───┴───────┘       └───────┴───┴───────┘
```

*图 3（Figure 3）：每个线程独立计算输出矩阵单个元素的简单并行化策略（对应原作业文档 `hw1/simple_parallel.png`）。*

#### 实现提示——共享内存分块优化（Hints - Shared Memory Tiling，可选）

更高效的矩阵乘法加速方式是结合**共享内存分块**（shared memory tiling），如图 4 所示。仅使用单个线程反复从全局内存读取整行与整列来计算单个输出元素，会带来沉重的全局访存带宽消耗。通过为每个线程块分配一块形状为 `[S, S]` 的输出子块，块内线程协作将输入子块加载至块级共享内存并并行计算；每个线程在块内计算规模为 `[Si, L] × [L, Si]` 的局部乘加，从而在线程块内部复用共享内存中的数据。更多细节可参阅教材 [Programming Massively Parallel Processors, 4th Ed](https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/?sso_link=yes&sso_link_from=cmu-edu) 第 5.4 节 *A Tiled Matrix Multiplication Kernel*。

官方提供的分块矩阵乘法参考伪代码如下：

```cpp
__global__ void mm(float A[N][N], float B[N][N], float C[N][N]) {
    __shared__ float sA[S][L], sB[L][S];
    float tC[S][S] = [0];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    for (int ks = 0; ks < N; ks += L) {
        sA[:, :] = A[i:i+S, ks:ks+L];
        sB[:, :] = B[ks:ks+L, j:j+S]
        __syncthreads();
        for (int ki = 0; ki < L; ++ki) {
            tC[:] += sA[:][ki] * sB[ki][:];
        }
        __syncthreads();
    }
    C[i][j] = tC[:];
}
```

```text
沿 K 维以步长 L 滑动分块（ks = 0, L, 2L, ...）：
  Global A[i:i+S, ks:ks+L] ──▶ __shared__ sA[S][L] ──┐
                                                      ├─▶ __syncthreads() ─▶ 块内寄存器累加 tC += sA · sB ─▶ __syncthreads()
  Global B[ks:ks+L, j:j+S] ──▶ __shared__ sB[L][S] ──┘
全部 K 维分块遍历完成后，将局部累加结果写回 Global C 对应输出子块 [S, S]。
```

*图 4（Figure 4）：基于共享内存分块的线程块级并行矩阵乘法（对应原作业文档 `hw1/block_level_parallel.png`）。*

### Part B：集成矩阵乘法算子（5 分）

需要填写代码的位置以 `BEGIN HW1_4` 和 `END HW1_4` 标记。

请在 `minitorch/cuda_kernel_ops.py` 中实现 `CudaKernelOps.matrix_multiply` 静态方法：

```python
class CudaKernelOps(TensorOps):
    @staticmethod
    def matrix_multiply(a: Tensor, b: Tensor) -> Tensor:
        ...
```

### 编译与测试（Testing and Compilation）

重新编译共享库并运行矩阵乘法相关测试：

```bash
nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
python -m pytest -l -v -k "cuda_matmul" # for matrix multiplication
```

## Problem 5：最终集成测试（Final Integration Test，5 分）

正确完成上述全部核函数与 Python 后端集成后，你的代码应能通过全部 CUDA 测试用例：

```bash
python -m pytest -l -v -k "cuda"
```

> **提示（Note）**：本集成测试包含比单个题目测试更全面、更严格的测试用例。如果前面各题的单独测试均已通过，但在此处失败，请重新检查各项算子的边界条件、广播逻辑与步长处理实现。

## 提交要求（Submission）

请将整个 `llmsys_hw1` 目录打包为 `.zip` 压缩文件并提交至 Canvas。助教评分系统将自动重新编译你的代码，并使用隐藏测试集（private test cases）进行评测。

## 常见问题解答（FAQs）

1. **我确信自己的 CUDA 代码逻辑正确，但仍未通过测试，应该怎么办？**
   请务必确认每次修改 `src/combine.cu` 后都重新执行了 `nvcc` 编译命令以更新 `combine.so`。如果你使用的是 Google Colab，还可以尝试重启 Colab 内核（Restart Kernel），以重新加载最新编译的动态链接库。

2. **我的 CUDA 核函数出现了内存访问错误（memory access errors），应当排查哪些地方？**
   常见原因包括：（1）未正确检查线程越界条件；（2）步长（stride）索引计算有误；（3）共享内存访问存在数据竞争（race conditions）。请确保添加完备的边界判断，并在读写共享内存的阶段正确放置 `__syncthreads()` 同步屏障。

3. **我的矩阵乘法核函数运行速度非常慢，该如何优化？**
   建议实现基于共享内存的分块（tiled）版本。让每个线程单独从全局内存读取整行与整列来计算一个输出元素的朴素实现，其内存访问模式效率较低；分块版本通过在共享内存中复用数据，可显著降低全局显存访存次数并大幅提升性能。

4. **如何调试 CUDA 核函数？**
   CUDA 核函数调试通常较具挑战性。建议从最简单的小规模测试用例入手，先补全边界检查，并在核函数内部使用 `printf` 输出关键索引与中间计算值（注意 `printf` 会影响运行性能，调试完成后应移除）。同时，确保宿主机（host）端代码正确检查了 CUDA API 调用与核函数启动的返回错误码。

5. **我对基于步长的索引（stride-based indexing）理解仍有困难，能否再解释一下？**
   步长机制使多维数组能够灵活地映射到一维线性内存。每个维度都对应一个步长值，表示在该维度上坐标前进 1 格时，底层线性数组中需要跳过的元素个数。建议先用简单的二维矩阵示例手算验证（例如转置、切片或广播后的 stride），熟练后再推广到三维及更高维张量。

6. **我应该在写完每个 CUDA 核函数后立即完成对应的 Python 集成部分吗？**
   是的。本作业之所以采用“核函数 + 集成”按题成对组织的结构，正是为了让你在写完每个核函数后能够立即通过 Python 后端调用并运行对应的 `pytest` 单元测试，实现逐题验证。

## 参考资料与注释

1. <a id="fn-1"></a> Mark Harris (NVIDIA), *Optimizing Parallel Reduction in CUDA*: [https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)
