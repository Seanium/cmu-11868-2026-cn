<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 张量步长与跨层桥接</div>
    <p>打通 Python <code>CudaKernelOps</code> 到 C++/CUDA <code>combine.so</code> 的调用链路，掌握多维张量 <code>strides</code> 与广播寻址数学。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 逐元素核 Map &amp; Zip</div>
    <p>实现 <code>mapKernel</code> 与 <code>zipKernel</code>，覆盖 1D 网格映射、越界保护与任意维度步长广播。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. 轴向并行归约 Reduce</div>
    <p>从基础单输出步进归约出发，进阶共享内存树形并行归约、连续寻址消冲突与泛化幺元设计。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 矩阵乘与共享内存分块</div>
    <p>实现支持 3D Batch 广播的 <code>MatrixMultiplyKernel</code>，推导 Shared Memory Tiling 如何将 HBM 访存压缩 $T$ 倍。</p>
  </div>
</div>

本实战指南对应 CMU 11-868 **Assignment 1: CUDA Programming**（满分 100 分）。作业目标是在 **MiniTorch** 框架中从零编写底层 CUDA C++ 算子核函数（`src/combine.cu`），并通过 Python 后端接口（`minitorch/cuda_kernel_ops.py`）完成端到端集成。先修硬件与执行模型详见 [Lecture 02：GPU 编程基础](../lec02-gpu-programming/) 与 [Lecture 03：GPU 性能加速](../lec03-gpu-acceleration/)，后续框架自动微分与 Transformer 融合核衔接见 [Assignment 2：MiniTorch 框架](../hw2-minitorch/) 与 [Assignment 4：Transformer 融合核](../hw4-transformer-cuda/)。

---

## 1. 任务全景、分值结构与环境搭建

### 1.1 五大任务与评分权重

本次作业采用「实现 CUDA Kernel → 立即对接 Python 后端 → 针对性 `pytest` 单元测试」的增量开发闭环，总分 100 分分配如下：

| 题目 | 核心交付物 | 源码定位标记 | 分值 | 对应测试命令 |
| :--- | :--- | :--- | :---: | :--- |
| **Problem 1: Map** | `src/combine.cu` 中实现 `mapKernel`（含步长寻址）并验证集成 | `BEGIN HW1_1` / `END HW1_1` | **15** | `pytest -l -v -k "cuda_one_args"` |
| **Problem 2: Zip** | Part A: `zipKernel`（20 分） + Part B: `CudaKernelOps.zip`（5 分） | `BEGIN HW1_2` / `END HW1_2` | **25** | `pytest -l -v -k "cuda_two_args"` |
| **Problem 3: Reduce** | Part A: `reduceKernel`（20 分） + Part B: `CudaKernelOps.reduce`（5 分） | `BEGIN HW1_3` / `END HW1_3` | **25** | `pytest -l -v -k "cuda_reduce"` |
| **Problem 4: MatMul** | Part A: `MatrixMultiplyKernel`（25 分） + Part B: `CudaKernelOps.matrix_multiply`（5 分） | `BEGIN HW1_4` / `END HW1_4` | **30** | `pytest -l -v -k "cuda_matmul"` |
| **Problem 5: Integration** | 完整端到端 CUDA 测试套件（含多维视图、广播与边界用例） | 全部已完成代码 | **5** | `pytest -l -v -k "cuda"` |

### 1.2 硬件前置与环境配置

作业必须在配备 NVIDIA GPU 与 `nvcc` 工具链的环境中运行。可选计算资源包括：

- **PSC（Pittsburgh Supercomputing Center）计算节点（课程推荐）**：使用课程提供的 PSC 账号申请 GPU 节点，安装依赖前先加载 Anaconda 与 CUDA 模块。
- **Google Colab / AWS 等云端 GPU**：Colab 免费 GPU 环境可直接运行（需注意每次重新编译共享库后如遇缓存需重启运行时内核）；也可使用 AWS Credits 或其他 GPU 云主机（课程不保证第三方云环境的技术支持）。

完整初始化流程（要求 Python 3.12+，优先使用轻量的 `uv` 或标准 `venv` / `anaconda` 隔离环境）：

```bash
# 1. 检查 Python 版本（需 3.12+）
python --version
python3 --version

# 2. 创建并激活虚拟环境（课程推荐 uv）
uv venv --python=3.12
source .venv/bin/activate
# 若使用标准 venv：
# python -m venv venv && source venv/bin/activate

# 3. 克隆起始代码仓
git clone https://github.com/llmsystem/llmsys_hw1.git
cd llmsys_hw1

# 4. 若在 PSC 上运行，请先申请 GPU 计算节点并加载模块：
# module load anaconda3/2024.10-1
# module load cuda/12.4.0    # 视集群环境亦可能为 cuda/12.6.0

# 5. 安装依赖并以可编辑模式安装 minitorch
uv pip install -r requirements.txt
uv pip install -Ue .
# （若使用 pip，将 uv pip 替换为 python -m pip）

# 6. 验证 minitorch 导入正常
python -c "import minitorch; print('Success: minitorch is installed correctly');" 2>/dev/null \
  || echo "Error: Failed to import minitorch. Please check your installation."

# 7. 创建编译产物目录（必须提前创建，否则 nvcc 输出报错）
mkdir -p minitorch/cuda_kernels
```

### 1.3 代码目录结构与编译命令

```text
llmsys_hw1/
├── minitorch/
│   ├── cuda_kernel_ops.py      # Python 侧 CUDA 后端封装（Problems 1–4 集成部分）
│   └── cuda_kernels/
│       └── combine.so          # nvcc 编译生成的共享动态库
└── src/
    └── combine.cu              # CUDA C++ 核函数与 Host 启动器（Problems 1–4 核函数部分）
```

<div class="intuition-box">
<div class="box-label">核心工程纪律 · 改完必重编</div>

Python 运行时通过 `ctypes` 动态加载 `minitorch/cuda_kernels/combine.so`。**每次修改 `src/combine.cu` 后都必须重新执行下述 `nvcc` 编译命令**，否则 `pytest` 运行的仍是旧版二进制核函数：

```bash
nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
```

参考示例仓库：[llmsys_code_examples / cuda_acceleration_demo](https://github.com/llmsystem/llmsys_code_examples/tree/main/cuda_acceleration_demo)。

</div>

---

## 2. 系统架构剖析：MiniTorch CUDA 后端与张量步长数学

动手写第一个核函数之前，先厘清两件底层机制：**Python 到 GPU 核函数的跨语言调用栈**，以及 **多维张量的步长（Stride）与广播寻址体系**。作业中 80% 的非法访存与结果错位都源自这两层理解偏差。

### 2.1 Python ↔ C++/CUDA 跨层调用架构

```text
Python 层 (minitorch/cuda_kernel_ops.py)
  │  提取 Tensor 的 _storage (一维 NumPy 数组), _shape, _strides, size, dims
  │  将 Python 算子函数 (add/mul/neg/...) 映射为整数枚举 fn_id
  ▼  ctypes FFI 调用 (lib.tensorMap / tensorZip / tensorReduce / tensorMatrixMultiply)
Host C++ 启动器 (src/combine.cu 中的 extern "C" 函数)
  │  1. cudaMalloc 分配设备端数组 (d_out, d_in, d_shape, d_strides)
  │  2. cudaMemcpy (HostToDevice) 搬运输入数据与元信息
  │  3. 计算 gridDim / blockDim，异步发射 <<<grid, block>>> 核函数
  │  4. cudaDeviceSynchronize() + cudaGetLastError() 捕获核函数错误
  │  5. cudaMemcpy (DeviceToHost) 拷回 d_out，随后 cudaFree 释放显存
  ▼
Device GPU 核函数 (__global__ mapKernel / zipKernel / reduceKernel / MatrixMultiplyKernel)
     数千个 CUDA 线程并行执行：计算逻辑坐标 → 广播映射 → 步长物理偏移 → 读写全局显存
```

### 2.2 步长（Strides）内存布局与多维寻址推导

在 GPU 显存中，任何高维张量本质上都存储为一段**一维线性缓冲区**（`Adata`）。

对于 2D 矩阵，传统的行主序（Row-Major）定位公式为：

$$A[i, j] = \text{Adata}[i \cdot \text{cols} + j]$$

而在 **步长格式（Strides Format）** 下，每一维携带独立的跳跃步长 $\text{strides}[d]$：

$$A[i, j] = \text{Adata}[i \cdot \text{strides}[0] + j \cdot \text{strides}[1]]$$

以原始题面中的 $2 \times 4$ 矩阵为例：

```python
Adata = [1, 2, 3, 4, 5, 6, 7, 8]
A     = [[1, 2, 3, 4],
         [5, 6, 7, 8]]

# 访问元素 (1, 2)，其值为 7：
# 1) 行主序格式：rows, cols = 2, 4
A[1][2] == Adata[1 * cols + 2]                  # Adata[6] == 7

# 2) 步长格式：strides = (4, 1)
A[1][2] == Adata[1 * strides[0] + 2 * strides[1]]  # Adata[1*4 + 2*1] == 7
```

**为什么必须使用 Strides 而非假设行主序？** 因为深度学习框架中的 `transpose()`、`permute()`、`slice()` 等视图变换都是**零拷贝**（Zero-Copy）操作——它们不移动底层 `Adata`，只修改 `shape` 与 `strides`。例如将上例矩阵转置为 $4 \times 2$ 后，`Adata` 完全不变，只需将 `shape` 改为 `(4, 2)`、`strides` 改为 `(1, 4)`，公式 `i * strides[0] + j * strides[1]` 依然精确命中目标元素。

<div class="formula-card">
<div class="box-label">核心数学 · 任意 $D$ 维张量的三大寻址原语</div>

设张量形状为 $\mathbf{S} = (S_0, S_1, \dots, S_{D-1})$，步长为 $\mathbf{t} = (t_0, t_1, \dots, t_{D-1})$，总元素数为 $N = \prod_{d=0}^{D-1} S_d$。

1. **一维序号转多维逻辑坐标 `to_index(ordinal, shape, out_index)`**：
   对于逻辑序号 $p \in \{0, 1, \dots, N-1\}$，将其按混合基数（Mixed-Radix）从最后一维 $d = D-1$ 向第 $0$ 维逐位分解：

   $$i_d = \left\lfloor \frac{p}{\prod_{k=d+1}^{D-1} S_k} \right\rfloor \bmod S_d$$

   等价于倒序迭代（令 $r \leftarrow p$）：对 $d = D-1, D-2, \dots, 0$ 依次执行 $i_d = r \bmod S_d,\; r \leftarrow \lfloor r / S_d \rfloor$。

2. **多维逻辑坐标转一维物理偏移 `index_to_position(index, strides)`**：
   坐标向量与步长向量做内积：

   $$\text{pos}(\mathbf{i}) = \sum_{d=0}^{D-1} i_d \cdot t_d$$

3. **广播坐标映射 `broadcast_index(big_index, big_shape, shape, out_index)`**：
   设输出张量维度为 $D_{\text{out}}$，输入张量维度为 $D_{\text{in}} \le D_{\text{out}}$，维数偏移 $\Delta = D_{\text{out}} - D_{\text{in}}$。按**右对齐**规则，对输入张量每一维 $d \in \{0, \dots, D_{\text{in}}-1\}$：

   $$i^{\text{in}}_d = \begin{cases} 0, & \text{if } S^{\text{in}}_d = 1 \text{（广播维，始终读取索引 0）} \\ i^{\text{out}}_{d + \Delta}, & \text{if } S^{\text{in}}_d = S^{\text{out}}_{d + \Delta} \end{cases}$$

</div>

{% details 展开推导：三维非连续张量 + 广播寻址的完整手工追踪 %}

设输出张量 `out` 形状为 $\mathbf{S}^{\text{out}} = (2, 3, 4)$（共 $24$ 个元素，连续步长 $(12, 4, 1)$），输入张量 `a` 形状为 $\mathbf{S}^{\text{in}} = (3, 1)$，由原始数据经转置后得到非连续步长 $\mathbf{t}^{\text{in}} = (2, 1)$。追踪全局线程号 `gid = 17` 的完整访存路径：

1. **步骤 1：`to_index(17, (2, 3, 4))`**（从 $d=2$ 倒推到 $d=0$）：
   - $d = 2$：$i_2 = 17 \bmod 4 = 1$，$r = \lfloor 17 / 4 \rfloor = 4$
   - $d = 1$：$i_1 = 4 \bmod 3 = 1$，$r = \lfloor 4 / 3 \rfloor = 1$
   - $d = 0$：$i_0 = 1 \bmod 2 = 1$，$r = \lfloor 1 / 2 \rfloor = 0$
   - 得逻辑坐标 $\mathbf{i}^{\text{out}} = (1, 1, 1)$。
2. **步骤 2：计算输出物理偏移 `index_to_position((1, 1, 1), (12, 4, 1))`**：
   $$\text{pos}_{\text{out}} = 1 \times 12 + 1 \times 4 + 1 \times 1 = 17$$
3. **步骤 3：右对齐广播 `broadcast_index((1, 1, 1), (2, 3, 4), (3, 1))`**：
   - 维数偏移 $\Delta = 3 - 2 = 1$。
   - $d = 0$：对应输出维 $d + \Delta = 1$，$S^{\text{in}}_0 = 3 \ne 1 \implies i^{\text{in}}_0 = i^{\text{out}}_1 = 1$。
   - $d = 1$：对应输出维 $d + \Delta = 2$，$S^{\text{in}}_1 = 1 \implies i^{\text{in}}_1 = 0$（触发广播钳位）。
   - 得输入坐标 $\mathbf{i}^{\text{in}} = (1, 0)$。
4. **步骤 4：计算输入物理偏移 `index_to_position((1, 0), (2, 1))`**：
   $$\text{pos}_{\text{in}} = 1 \times 2 + 0 \times 1 = 2$$

因此，线程 17 从 `in_storage[2]` 读取数据，施加一元算子后写入 `out_storage[17]`。整套链路不依赖任何行主序假设，天然兼容转置、切片与任意合法广播。

{% enddetails %}

---

## 3. Problem 1：Map 逐元素一元算子（15 分）

### 3.1 任务定义与核函数契约

**Map 操作**对输入张量的每个元素施加一元函数 $f(x)$，生成对应形状的输出张量。例如对 `[1, 2, 3]` 施加 $f(x) = x^2$ 得到 `[1, 4, 9]`。在 `src/combine.cu` 中定位 `BEGIN HW1_1` 至 `END HW1_1` 并实现：

```cpp
__global__ void mapKernel(
    scalar_t* out,
    int* out_shape,
    int* out_strides,
    int out_size,
    scalar_t* in_storage,
    int* in_shape,
    int* in_strides,
    int shape_size,
    int fn_id
) {
    ...
}
```

### 3.2 设计要点与并行映射

1. **一线程一输出元素（1D Grid-Block 映射）**：
   $$\text{gid} = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$$
   由于 `gridDim.x = (out_size + blockDim.x - 1) / blockDim.x` 向上取整，最后一个 Block 末尾的线程往往超出有效范围，因此**首行必须做越界拦截** `if (gid < out_size)`。
2. **局部寄存器坐标缓冲区**：在每个线程栈上声明定长数组 `int out_index[MAX_DIMS];` 与 `int in_index[MAX_DIMS];`（注意确认 `src/combine.cu` 中 `MAX_DIMS` 宏定义与辅助函数 `to_index`、`broadcast_index`、`index_to_position` 的参数签名）。
3. **支持隐式广播的通用路径**：MiniTorch 的 `map` 可能接收一个已经预分配的更大形状的 `out` 张量（例如 `in` 形状为 `(1, 4)`、`out` 形状为 `(3, 4)`）。因此即使是一元操作，通过 `to_index` → `broadcast_index` → `index_to_position` 也能一次性覆盖连续张量、转置视图与广播赋值三种场景。
4. **访存合并特性（Memory Coalescing）**：当 `out` 为行主序连续存储时，同一 Warp 内相邻 32 个线程的 `gid` 连续递增，对应的 `out_pos` 也连续递增，写操作合并为极少数 128B 缓存行事务；对于纯逐元素算子，算术强度极低（通常 $< 0.5\text{ FLOP/byte}$），完全受限于 HBM 带宽，保证连续合并访问与避免多余分支是最高优先级。

{% details 参考实现模式：Problem 1 `mapKernel` 核心骨架 %}

```cpp
// BEGIN HW1_1
int gid = blockIdx.x * blockDim.x + threadIdx.x;
if (gid < out_size) {
    int out_index[MAX_DIMS];
    int in_index[MAX_DIMS];

    // 1. 将 1D 线程号转换为输出张量的多维逻辑坐标
    to_index(gid, out_shape, out_index, shape_size);

    // 2. 映射到输入张量坐标（兼容广播与相同形状）
    broadcast_index(out_index, out_shape, in_shape, in_index, shape_size, in_dims);

    // 3. 按各自步长计算底层一维显存偏移
    int out_pos = index_to_position(out_index, out_strides, shape_size);
    int in_pos  = index_to_position(in_index,  in_strides,  in_dims);

    // 4. 调用设备端一元算子分发表并写回
    out[out_pos] = fn(fn_id, in_storage[in_pos]);
}
// END HW1_1
```

> **适配核对**：请务必以 `src/combine.cu` 中已提供的辅助函数真实形参顺序为准（例如部分版本 `mapKernel` 中 `in` 与 `out` 共享同一维度数 `shape_size`，此时 `broadcast_index` 传相同维数或直接用 `in_index` 对齐即可）。

{% enddetails %}

### 3.3 编译与单元测试

```bash
nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
python -m pytest -l -v -k "cuda_one_args"
```

若运行中出现 **Fatal Error**，通常意味着 GPU 核函数触发了非法显存读写或断言崩溃，可在核函数内临时插入受控的 `printf`（如 `if (gid == 0) printf("...\n", ...);`）打印中间坐标与偏移量排查。

---

## 4. Problem 2：Zip 逐元素二元算子与广播集成（25 分）

### 4.1 Part A：`zipKernel` 设计与实现（20 分）

**Zip 操作**对两个输入张量 `a` 和 `b` 的对应元素施加二元函数 $f(x, y)$（如加法 `[1, 2, 3] + [4, 5, 6] = [5, 7, 9]`）。关键难点在于：**`a` 和 `b` 的形状与维度数可能互不相同，只要满足广播兼容规则即可**（例如 `(4, 1, 3)` 与 `(2, 3)` 广播至 `(4, 2, 3)`）。

在 `src/combine.cu` 的 `BEGIN HW1_2` / `END HW1_2` 区域内，每个线程按以下四步流水线执行：

```text
线程 gid (0 <= gid < out_size)
   │
   ├──► to_index(gid, out_shape) ──► out_index
   │                                    │
   │        ┌───────────────────────────┼───────────────────────────┐
   │        ▼                           ▼                           ▼
   │  broadcast_index(a)         broadcast_index(b)        index_to_position(out)
   │        │                           │                           │
   │        ▼                           ▼                           ▼
   │  index_to_position(a)       index_to_position(b)            out_pos
   │        │                           │                           │
   │        ▼                           ▼                           │
   │     a[a_pos]                    b[b_pos]                       │
   │        └───────────► fn(fn_id, x, y) ──────────────────────────► out[out_pos]
```

**四个不可遗漏的细节**：
- **维度数分别传入**：`a_shape_size`、`b_shape_size` 与 `out_shape_size` 可能完全不同（如标量/1D 向量加 3D 矩阵），调用 `broadcast_index` 与 `index_to_position` 时绝不能混用维度参数。
- **步长数组各自独立**：即使 `a` 和 `b` 形状相同，其中一个可能是转置后的非连续视图，必须分别使用 `a_strides` 和 `b_strides`。
- **越界检查**：同样用 `if (gid < out_size)` 守卫整个核函数体。
- **参数顺序不可颠倒**：对于非交换二元运算（减法 `sub`、除法 `div`、小于比较 `lt`），`fn(fn_id, a[a_pos], b[b_pos])` 中 `a` 与 `b` 的先后顺序决定语义正确性。

### 4.2 Part B：Python 侧 `CudaKernelOps.zip` 集成（5 分）

在 `minitorch/cuda_kernel_ops.py` 的 `BEGIN HW1_2` / `END HW1_2` 区域实现：

```python
class CudaKernelOps(TensorOps):
    @staticmethod
    def zip(fn: Callable[[float, float], float]) -> Callable[[Tensor, Tensor], Tensor]:
        ...
```

集成层需要准确完成五项桥接工作：
1. **函数句柄查表**：通过 `fn_map[fn]` 获取与 `src/combine.cu` 中 `switch(fn_id)` 一致的整数 ID。
2. **输出形状广播与显存预分配**：当内部闭包 `ret(a: Tensor, b: Tensor) -> Tensor` 被调用时，若 `a.shape != b.shape`，通过 `shape_broadcast(a.shape, b.shape)` 计算目标 `out_shape`，再调用 `out = a.zeros(out_shape)` 构造输出张量。
3. **声明 `ctypes` 参数类型（`argtypes`）**：确保 C 函数指针接收的数组类型与 `combine.cu` 中 `extern "C" void tensorZip(...)` 的形参列表逐一对应（`scalar_t*` 对应 `np.float32` 或 `np.float64`，形状与步长对应 `np.int32`）。
4. **类型与连续性转换**：将 `shape` 和 `strides` 转为 `np.array(..., dtype=np.int32)`，并传入底层一维存储数组 `out._tensor._storage`、`a._tensor._storage`、`b._tensor._storage` 以及各张量的 `size` 与 `len(shape)`。
5. **返回输出张量**：调用 `lib.tensorZip(...)` 后返回 `out`。

{% details 参考实现模式：Problem 2 `zipKernel` 与 `CudaKernelOps.zip` %}

**CUDA 核函数（`src/combine.cu`）**：

```cpp
// BEGIN HW1_2
int gid = blockIdx.x * blockDim.x + threadIdx.x;
if (gid < out_size) {
    int out_index[MAX_DIMS];
    int a_index[MAX_DIMS];
    int b_index[MAX_DIMS];

    to_index(gid, out_shape, out_index, out_shape_size);
    broadcast_index(out_index, out_shape, a_shape, a_index, out_shape_size, a_shape_size);
    broadcast_index(out_index, out_shape, b_shape, b_index, out_shape_size, b_shape_size);

    int out_pos = index_to_position(out_index, out_strides, out_shape_size);
    int a_pos   = index_to_position(a_index,   a_strides,   a_shape_size);
    int b_pos   = index_to_position(b_index,   b_strides,   b_shape_size);

    out[out_pos] = fn(fn_id, a_storage[a_pos], b_storage[b_pos]);
}
// END HW1_2
```

**Python 后端集成（`minitorch/cuda_kernel_ops.py`）**：

```python
# BEGIN HW1_2
fn_id = fn_map[fn]

def ret(a: Tensor, b: Tensor) -> Tensor:
    c_shape = shape_broadcast(a.shape, b.shape)
    out = a.zeros(c_shape)

    # 参照同文件中 map() 的 lib.tensorMap 绑定模式配置 lib.tensorZip.argtypes
    lib.tensorZip.argtypes = [
        np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags="C_CONTIGUOUS"),  # out_storage
        np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),  # out_shape
        np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),  # out_strides
        ctypes.c_int,                                                           # out_size
        ctypes.c_int,                                                           # out_shape_size
        np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags="C_CONTIGUOUS"),  # a_storage
        np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),  # a_shape
        np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),  # a_strides
        ctypes.c_int,                                                           # a_shape_size
        np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags="C_CONTIGUOUS"),  # b_storage
        np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),  # b_shape
        np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),  # b_strides
        ctypes.c_int,                                                           # b_shape_size
        ctypes.c_int,                                                           # fn_id
    ]
    lib.tensorZip.restype = None

    lib.tensorZip(
        out._tensor._storage,
        out._tensor._shape.astype(np.int32),
        out._tensor._strides.astype(np.int32),
        out.size,
        len(out.shape),
        a._tensor._storage,
        a._tensor._shape.astype(np.int32),
        a._tensor._strides.astype(np.int32),
        len(a.shape),
        b._tensor._storage,
        b._tensor._shape.astype(np.int32),
        b._tensor._strides.astype(np.int32),
        len(b.shape),
        fn_id,
    )
    return out

return ret
# END HW1_2
```

> **重要提醒**：`lib.tensorZip` 的形参个数与先后顺序必须与 `src/combine.cu` 中 `extern "C" void tensorZip(...)` 的实际声明**逐参数完全一致**（例如部分起始代码把 `a_size` / `b_size` 也作为参数传入），编码前请先核对 `src/combine.cu` 底部对应 C 接口签名。

{% enddetails %}

### 4.3 编译与单元测试

```bash
nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
python -m pytest -l -v -k "cuda_two_args"
```

---

## 5. Problem 3：Reduce 轴向归约与共享内存并行树（25 分）

### 5.1 任务定义与轴向降维语义

**Reduce 操作**沿指定维度 `reduce_dim` 使用二元结合算子（如求和 `add`、连乘 `mul`、最大值 `max`）聚合所有元素。例如将形状为 `(2, 3)` 的张量 `[[1, 2, 3], [4, 5, 6]]` 沿维度 `1` 求和，得到 `[6, 15]`（在 MiniTorch 的保持维度约定下，输出形状为 `(2, 1)`，即 `out_shape[reduce_dim] = 1`）。

- **Part A（20 分）**：在 `src/combine.cu`（`BEGIN HW1_3` / `END HW1_3`）实现 `reduceKernel`。
- **Part B（5 分）**：在 `minitorch/cuda_kernel_ops.py`（`BEGIN HW1_3` / `END HW1_3`）实现：

```python
class CudaKernelOps(TensorOps):
    @staticmethod
    def reduce(
        fn: Callable[[float, float], float], reduce_value: float = 0.0
    ) -> Callable[[Tensor, int], Tensor]:
        ...
```

### 5.2 方案一：基础按输出并行归约（Basic Reduction）

最直观的并行粒度是**输出元素级并行**：输出张量共有 `out_size` 个元素，每个输出元素由独立的执行单元（单线程或单 Block）负责，沿 `reduce_dim` 顺序累加 `reduce_size = a_shape[reduce_dim]` 个元素（对应题面 Figure 1）。

```text
输入张量 A (shape = [2, 3], strides = [3, 1], reduce_dim = 1)
  线性显存 Adata: [ 1,  2,  3, | 4,  5,  6 ]
                    ▲   ▲   ▲    ▲   ▲   ▲
                    └───┼───┘    └───┼───┘
             step = a_strides[1] = 1
                        │            │
                 输出元素 0    输出元素 1
                   out[0]=6     out[1]=15
```

**步进寻址的数学化简**：
设某输出元素的逻辑坐标为 $\mathbf{i}^{\text{out}} = (i_0, \dots, i_{r-1}, 0, i_{r+1}, \dots, i_{D-1})$（因为 `out_shape[r] == 1`，第 $r = \text{reduce\_dim}$ 维坐标恒为 $0$）。那么被归约的第 $k$ 个输入元素（$k \in \{0, \dots, S^A_r - 1\}$）的物理地址满足线性递增关系：

$$\text{pos}_A(k) = \sum_{d \ne r} i^{\text{out}}_d \cdot t^A_d + k \cdot t^A_r = \underbrace{\text{index\_to\_position}(\mathbf{i}^{\text{out}}, \mathbf{t}^A)}_{\text{a\_base}} + k \cdot t^A_r$$

这意味着**只需在循环外调用一次 `to_index` 与 `index_to_position`**，循环内部每次只需将地址递增固定步长 `step = a_strides[reduce_dim]`，避免在归约内循环里重复做整除和取模运算。

### 5.3 方案二：共享内存树形并行归约（Optimized Reduction，可选进阶）

当输出元素很少但 `reduce_size` 极大时（例如将长度为 $10^6$ 的 1D 向量归约为单个标量，`out_size == 1`），基础方案只启用 1 个线程，GPU 算力利用率近乎为零。优化方案采用 **每 Block 负责 1 个输出元素 + Block 内线程共享内存树形归约**（参考 Mark Harris 的 NVIDIA 经典白皮书 [Optimizing Parallel Reduction in CUDA](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)，对应题面 Figure 2）。

#### 题面基准伪代码（`reduce0`）与潜在缺陷分析

题面给出的入门树形归约伪代码如下（注：原伪代码第 3 行声明了 `pos` 而下文使用 `tid`，实际编写时应统一为 `int tid = threadIdx.x;`）：

```cpp
__global__ void reduce0(int *g_idata, int *g_odata) {
    __shared__ int sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = g_idata[i];
    __syncthreads();
    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid % (2 * s) == 0) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        g_odata[blockIdx.x] = sdata[0];
    }
}
```

```text
树形并行归约对比（以 8 线程为例，步数均为 log2(8) = 3）：

[A] 交错寻址 reduce0 (s = 1 → 2 → 4)：存在 Warp 分支发散 + Bank 冲突 + 取模开销
    s=1:  T0(0+1)   --    T2(2+3)   --    T4(4+5)   --    T6(6+7)   --
    s=2:  T0(0+2)   --      --      --    T4(4+6)   --      --      --
    s=4:  T0(0+4)   --      --      --      --      --      --      --

[B] 连续寻址 Sequential Addressing (s = 4 → 2 → 1)：无 Bank 冲突，活跃线程紧凑集中
    s=4:  T0(0+4)  T1(1+5)  T2(2+6)  T3(3+7)  |  T4..T7 整个半区休眠
    s=2:  T0(0+2)  T1(1+3)  |  T2..T7 休眠
    s=1:  T0(0+1)  |  T1..T7 休眠
```

<div class="formula-card">
<div class="box-label">性能对比 · 交错寻址 `reduce0` vs 连续寻址 `Sequential Addressing`</div>

设 Block 内线程数 $B = \text{blockDim.x}$（取 2 的幂，如 $256$ 或 $512$），归约轴长度为 $R = S^A_{\text{reduce\_dim}}$：

1. **同步步数复杂度**：相比单线程串行的 $O(R)$，每个线程先以步长 $B$ 在寄存器中完成 $\lceil R/B \rceil$ 次串行预聚合，再在共享内存中执行 $\log_2 B$ 轮同步树归约，总时间步降至：
   $$T_{\text{tree}} = O\!\left(\frac{R}{B} + \log_2 B\right)$$
2. **为什么必须将 `s = 1..B/2` 改为倒序连续寻址 `s = B/2 .. 1`**：
   - **消除取模代价**：`tid % (2 * s) == 0` 在 GPU 上编译为昂贵的整数除法序列，改为 `tid < s` 仅需单条整数比较指令。
   - **压缩 Warp 发散（Warp Divergence）**：在 `reduce0` 中，哪怕 `s = 1`，每个 32 线程 Warp 内都有一半偶数线程工作、一半奇数线程空转；连续寻址下，当 $s \ge 32$ 时，前 $s/32$ 个 Warp **100% 满载执行**，其余 Warp 整组跳过，完全无分支发散。
   - **消除共享内存 Bank 冲突**：`sdata[tid]` 与 `sdata[tid + s]` 在相邻线程间步长为 1，32 个线程恰好分别命中 32 个不同 Bank，实现 0 冲突满带宽访问。

</div>

#### 从 `ReduceSum` 泛化到多维张量与 `ReduceMultiply` / `ReduceMax` 的三大关键细节

1. **初始值（幺元 Identity Value）陷阱**：
   - `ReduceSum` 的幺元为 $0.0$；`ReduceMultiply` 的幺元为 $1.0$；`ReduceMax` 的幺元应为 $-\infty$（若输入全为负数，错误地用 `0.0` 填充越界共享内存槽位会导致结果错误地变成 `0.0`！）。
   - **安全做法**：MiniTorch 已将算子对应的初始值通过 `reduce_value` 参数传入，但为了对任意 `reduce_value`（含 `max` 等未传 $-\infty$ 的边界场景）保持绝对稳健，在树形归约阶段对越界线程 `tid >= reduce_size` 填入 `reduce_value`（或仅在 `tid + s < active_len` 时合并）；若 `reduce_size > 0`，先让每个有效线程读取其负责的第一个元素初始化局部累加器 `acc`，再对后续跨步元素调用 `fn(fn_id, acc, val)`。
2. **任意非 2 的幂长度 $R$ 与 $R > B$ 兼容**：
   - 当 $R > B$ 时，用跨步循环（Block-Stride Loop）让每个线程 `tid` 依次吞并 $k = \text{tid},\; \text{tid} + B,\; \text{tid} + 2B, \dots < R$ 处的输入元素，先在寄存器累加完毕，最后仅写入一次 `sdata[tid]`。
   - 当 $R < B$ 时，对 `tid >= R` 的空闲线程，向 `sdata[tid]` 写入幺元 `reduce_value`（或通过有效边界守卫），保证后续 `for (int s = blockDim.x / 2; s > 0; s >>= 1)` 对任意 $R$ 均无需特殊分支。
3. **多维轴向定位**：
   - `blockIdx.x` 对应输出张量的一维序号 `out_ordinal`（共发射 `gridDim.x = out_size` 个 Block，每 Block 含 `blockDim.x` 个线程）。
   - 先由 `to_index(blockIdx.x, out_shape, out_index, out_dims)` 得到该 Block 的输出坐标，计算 `a_base = index_to_position(out_index, a_strides, a_dims)` 与 `step = a_strides[reduce_dim]`，随后线程 `tid` 访问 `a_storage[a_base + k * step]`。

{% details 参考实现模式：Problem 3 基础版 / 共享内存优化版 `reduceKernel` 与 `CudaKernelOps.reduce` %}

**方案 A：基础版 `reduceKernel`（每线程一个输出，简洁稳定、易于首轮通过测试）**：

```cpp
// 注意：需与 Host 端 <<<grid, block>>> 启动配置一致！
// 若 Host 端发射 grid = (out_size + BASE_THREAD_NUM - 1) / BASE_THREAD_NUM, block = BASE_THREAD_NUM：
int gid = blockIdx.x * blockDim.x + threadIdx.x;
if (gid < out_size) {
    int out_index[MAX_DIMS];
    to_index(gid, out_shape, out_index, out_shape_size);

    int out_pos = index_to_position(out_index, out_strides, out_shape_size);
    int a_base  = index_to_position(out_index, a_strides,   a_shape_size);
    int reduce_size = a_shape[reduce_dim];
    int reduce_step = a_strides[reduce_dim];

    scalar_t acc = reduce_value;
    for (int k = 0; k < reduce_size; ++k) {
        acc = fn(fn_id, acc, a_storage[a_base + k * reduce_step]);
    }
    out[out_pos] = acc;
}
```

**方案 B：共享内存连续寻址树形归约（每 Block 负责 1 个输出元素，Host 端需发射 `gridDim.x = out_size`、`blockDim.x = 256` 等 2 的幂）**：

```cpp
// 假设 Host 端启动配置为 <<<out_size, THREADS_PER_BLOCK>>>（THREADS_PER_BLOCK 为 2 的幂）
extern __shared__ scalar_t sdata[];   // 或静态声明 __shared__ scalar_t sdata[THREADS_PER_BLOCK];
int out_ord = blockIdx.x;
int tid     = threadIdx.x;

if (out_ord < out_size) {
    int out_index[MAX_DIMS];
    to_index(out_ord, out_shape, out_index, out_shape_size);

    int a_base      = index_to_position(out_index, a_strides, a_shape_size);
    int reduce_size = a_shape[reduce_dim];
    int reduce_step = a_strides[reduce_dim];

    // 1. Block-stride 寄存器预归约（支持任意 reduce_size，含 reduce_size > blockDim.x）
    scalar_t acc = reduce_value;
    for (int k = tid; k < reduce_size; k += blockDim.x) {
        acc = fn(fn_id, acc, a_storage[a_base + k * reduce_step]);
    }
    sdata[tid] = acc;
    __syncthreads();

    // 2. 共享内存连续寻址树形归约（零 Bank 冲突）
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fn(fn_id, sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // 3. 线程 0 写回最终归约结果
    if (tid == 0) {
        int out_pos = index_to_position(out_index, out_strides, out_shape_size);
        out[out_pos] = sdata[0];
    }
}
```

> **Host-Device 配置一致性检查**：编写前请务必打开 `src/combine.cu` 中 `tensorReduce(...)` 的启动器代码！若默认启动器写的是 `grid = (out_size + block - 1) / block`（即每线程对应一个输出），采用方案 B 时**必须同步修改启动器的 `gridDim` 为 `out_size`**（以及若用 `extern __shared__`，需传入第三项共享内存字节数参数 `<<<out_size, blockDim, blockDim * sizeof(scalar_t)>>>`）。

**Python 后端集成（`minitorch/cuda_kernel_ops.py`）**：

```python
# BEGIN HW1_3
fn_id = fn_map[fn]

def ret(a: Tensor, dim: int) -> Tensor:
    out_shape = list(a.shape)
    out_shape[dim] = 1
    out = a.zeros(tuple(out_shape))

    # 绑定并调用 lib.tensorReduce(...)
    # 关键参数：out storage/shape/strides/size/dims, a storage/shape/strides/dims,
    #           reduce_dim=dim, reduce_value=float(reduce_value), fn_id=fn_id
    ...
    return out

return ret
# END HW1_3
```

{% enddetails %}

### 5.4 编译与单元测试

```bash
nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
python -m pytest -l -v -k "cuda_reduce"
```

---

## 6. Problem 4：矩阵乘法与共享内存分块优化（30 分）

矩阵乘法（GEMM）占据了大语言模型前向与反向计算 90% 以上的 FLOPs，也是本次作业权重最高（30 分）、最具系统优化深度的核心题目。

- **Part A（25 分）**：在 `src/combine.cu`（`BEGIN HW1_4` / `END HW1_4`）实现 `MatrixMultiplyKernel`。
- **Part B（5 分）**：在 `minitorch/cuda_kernel_ops.py`（`BEGIN HW1_4` / `END HW1_4`）实现 `CudaKernelOps.matrix_multiply(a: Tensor, b: Tensor) -> Tensor`。

### 6.1 方案一：朴素并行矩阵乘（Simple Parallelization）

参考 *Programming Massively Parallel Processors (4th Ed.)* 第 3.4 / 4.3 节，每个线程独立计算输出矩阵 $C$ 中的一个标量元素 $C[\text{row}][\text{col}] = \sum_{k=0}^{K-1} A[\text{row}][k] \cdot B[k][\text{col}]$（对应题面 Figure 3）：

```text
          B (K × N)
          ┌───┬───┬───┐
          │   │col│   │
          │   │ ▼ │   │
          └───┴───┴───┘
A (M × K)        C (M × N)
┌───────┐ ┌───┬───┬───┐
│row ──►│ │   │ ● │   │  ← 单个线程 (row, col) 读取整行 A[row,:] 与整列 B[:,col]
└───────┘ └───┴───┴───┘    执行 K 次乘加后写入 C[row, col]
```

题面给出的 2D 方阵基准伪代码：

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

#### 从 2D 方阵推广到 MiniTorch 的 3D 批量步长矩阵乘

MiniTorch 测试中矩阵形状并非方阵，且支持 **3D 批量矩阵乘（Batched MatMul）与 Batch 维度广播**：
- 输入 $A$ 形状 $(B_A, M, K)$，步长 $(s^A_0, s^A_1, s^A_2)$；
- 输入 $B$ 形状 $(B_B, K, N)$，步长 $(s^B_0, s^B_1, s^B_2)$；
- 输出 $C$ 形状 $(B_{\text{out}}, M, N)$，其中 $B_{\text{out}} = \max(B_A, B_B)$，步长 $(s^C_0, s^C_1, s^C_2)$。

因此必须注意三项推广要点：
1. **Batch 维度广播步长**：当 $B_A = 1$ 而 $B_{\text{out}} > 1$ 时，$A$ 在 Batch 维不能前进，即有效 Batch 步长为：
   $$s^A_{\text{batch}} = \begin{cases} s^A_0, & B_A > 1 \\ 0, & B_A = 1 \end{cases}, \qquad s^B_{\text{batch}} = \begin{cases} s^B_0, & B_B > 1 \\ 0, & B_B = 1 \end{cases}$$
2. **2D/3D 线程坐标映射方向（合并访存关键）**：令 `int batch = blockIdx.z;`，`int row = blockIdx.y * blockDim.y + threadIdx.y;`，`int col = blockIdx.x * blockDim.x + threadIdx.x;`。
   - **为什么必须让 `x` 对应 `col`、`y` 对应 `row`？** 因为 CUDA 中同一 Warp 的 32 个线程沿 `threadIdx.x` 连续排列。当 `col` 随 `threadIdx.x` 递增时，同 Warp 线程在同一轮 `k` 并发读取的 `B[batch, k, col]`（以及最终写回的 `C[batch, row, col]`）在行主序内存中地址相邻，实现**全局内存完全合并访存**；同时同 Warp 线程读取的 `A[batch, row, k]` 地址相同，触发硬件广播（Broadcast）。若把 `row`/`col` 写反，对 `B` 和 `C` 的读写都会退化为跨行大步幅访问，带宽暴跌数倍。
3. **非连续视图步长地址**：
   $$\text{addr}_A(\text{batch}, i, k) = \text{batch} \cdot s^A_{\text{batch}} + i \cdot s^A_1 + k \cdot s^A_2$$
   $$\text{addr}_B(\text{batch}, k, j) = \text{batch} \cdot s^B_{\text{batch}} + k \cdot s^B_1 + j \cdot s^B_2$$
   $$\text{addr}_C(\text{batch}, i, j) = \text{batch} \cdot s^C_0 + i \cdot s^C_1 + j \cdot s^C_2$$

### 6.2 方案二：共享内存分块加速（Shared Memory Tiling，可选进阶）

朴素矩阵乘为什么极慢？根源在于每个元素从低速片外显存（HBM）被重复读取了 $O(N)$ 次。参考 PMPP (4th Ed.) 第 5.4 节，**Shared Memory Tiling** 将输出矩阵 $C$ 划分为若干 $[S, S]$ 的子块分配给各 Thread Block，沿公共维度 $K$ 以步长 $L$ 滑动窗口（通常取方阵分块 $S = L = T$，例如 $T = 32$），每阶段由整个 Block 协作将 $A$ 的 $[S, L]$ 子块和 $B$ 的 $[L, S]$ 子块载入高速片上共享内存 `sA`、`sB`，随后在片上反复复用完成局部乘加（对应题面 Figure 4）：

```text
沿 K 维度分 Phase 滑动（每阶段宽度 L，共 ceil(K / L) 个阶段）：

   A (M × K)                           B (K × N)
┌─────┬─────┬─────┐                 ┌─────┬─────┬─────┐
│     │     │     │                 │     │ sB  │     │  ← 阶段 ph: Block 协作载入
├─────┼─────┼─────┤                 │     │[L,S]│     │    sA[S][L] 与 sB[L][S] 到
│     │ sA  │     │  ──► 片上乘加 ◄──┼─────┼─────┼─────┤    Shared Memory，__syncthreads()
│     │[S,L]│     │      累计进      │     │     │     │    后片上循环 L 次乘加，再
├─────┼─────┼─────┤     寄存器 tC    └─────┴─────┴─────┘    __syncthreads() 进下一阶段
│     │     │     │
└─────┴─────┴─────┘
```

题面给出的分块概念伪代码（注：原伪代码使用类 Python 切片记法描述数据搬运，且内层循环增量存在 `++kk` 笔误、矩阵 `B` 切片索引应为 `B[ks:ks+L, j:j+S]`，实际 C++ 实现请参照下方可编译参考模式）：

```cpp
__global__ void mm(float A[N][N], float B[N][N], float C[N][N]) {
    __shared__ float sA[S][L], sB[L][S];
    float tC[S][S] = {0};
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    for (int ks = 0; ks < N; ks += L) {
        sA[:, :] = A[i:i+S, ks:ks+L];
        sB[:, :] = B[ks:ks+L, j:j+S];
        __syncthreads();
        for (int ki = 0; ki < L; ++ki) {
            tC[:] += sA[:][ki] * sB[ki][:];
        }
        __syncthreads();
    }
    C[i][j] = tC[:];
}
```

<div class="formula-card">
<div class="box-label">定量推导 · 分块矩阵乘的全局显存流量压缩与算术强度（CGMA）</div>

考虑 $A \in \mathbb{R}^{M \times K}$ 与 $B \in \mathbb{R}^{K \times N}$ 的 FP32（每元素 $4$ 字节）矩阵乘，总浮点运算量固定为 $\text{FLOPs} = 2 M N K$：

1. **朴素并行版本（无片上复用）**：
   - 每个输出元素由独立线程读取 $K$ 个 $A$ 元素与 $K$ 个 $B$ 元素，并写回 $1$ 个 $C$ 元素。
   - 总全局显存字节流量：
     $$\text{Bytes}_{\text{naive}} = 4 \cdot (2 M N K + M N) \approx 8 M N K$$
   - 算术强度（Arithmetic Intensity）：
     $$I_{\text{naive}} = \frac{2 M N K}{8 M N K} = 0.25\text{ FLOP/byte}$$
   - 在现代 GPU 上（FP32 Roofline 临界点通常在 $10\text{–}30\text{ FLOP/byte}$），算力利用率被 HBM 带宽死死压制在不足 $3\%$。

2. **共享内存分块版本（块大小 $T \times T$，每线程计算 1 个输出元素）**：
   - 输出矩阵被划分为 $\frac{M}{T} \times \frac{N}{T}$ 个 Block，每个 Block 执行 $\frac{K}{T}$ 个阶段。
   - 每阶段每个 Block 从 HBM 仅加载 $T^2$ 个 $A$ 元素和 $T^2$ 个 $B$ 元素（合计 $2 T^2$ 个元素），却在片上完成 $2 T^3$ 次浮点运算——**每个载入的标量在 Shared Memory 中被复用了 $T$ 次**。
   - 总全局显存字节流量：
     $$\text{Bytes}_{\text{tiled}} = 4 \cdot \left(\frac{MN}{T^2} \cdot \frac{K}{T} \cdot 2 T^2 + M N\right) = 4 \cdot \left(\frac{2 M N K}{T} + M N\right) \approx \frac{8 M N K}{T}$$
   - 新算术强度：
     $$I_{\text{tiled}} = \frac{2 M N K}{8 M N K / T} = \frac{T}{4}\text{ FLOP/byte}$$
   - 当 $T = 32$ 时，HBM 全局访存量骤降 **$32\times$**，算术强度从 $0.25$ 跃升至 **$8.0\text{ FLOP/byte}$**（若进一步结合寄存器微块如每线程计算 $S_i \times S_i$ 子块，还可叠加寄存器级复用倍增算术强度）。

</div>

#### 分块实现的两个致命工程陷阱

1. **严禁在 `__syncthreads()` 之前 `return`（GPU 死锁陷阱）**：
   当 $M$ 或 $N$ 不是 `TILE`（例如 $32$）的整数倍时，边界 Block 中存在 `row >= M || col >= N` 的越界线程。如果写成 `if (row >= M || col >= N) return;` 再进入 `for` 循环调用 `__syncthreads()`，合法线程将无限等待已退出的越界线程，导致整个 GPU 挂死超时！
   - **正确写法**：让 Block 内**所有线程**都参与循环并执行两次 `__syncthreads()`；载入共享内存时对越界位置**补零（`0.0`）**，最终写回 `out[...]` 时再用 `if (row < M && col < N)` 守卫。
2. **两次 `__syncthreads()` 缺一不可**：
   - **第一次同步**（加载后、计算前）：确保全 Block 所有线程已将本阶段 `sA` 和 `sB` 写完，防止快线程读到未写入的脏数据（RAW 冒险）。
   - **第二次同步**（计算后、进入下一阶段前）：确保全 Block 所有线程已用完当前 `sA` 和 `sB`，防止快线程率先进入下一轮 `ph + 1` 覆写慢线程仍在读取的共享内存（WAR 冒险）。

### 6.3 Part B：Python 侧 `CudaKernelOps.matrix_multiply` 集成（5 分）

在 `minitorch/cuda_kernel_ops.py` 的 `BEGIN HW1_4` / `END HW1_4` 区域中，除了绑定 `lib.tensorMatrixMultiply` 之外，必须特别处理 **2D 与 3D 统一规范化**：

1. 检查是否双方均为 2D 矩阵：`both_2d = (len(a.shape) == 2 and len(b.shape) == 2)`。
2. 若任一输入为 2D，先通过 `.view(1, a.shape[0], a.shape[1])`（零拷贝视图）将其提升为 3D 张量，使底层 `MatrixMultiplyKernel` 始终面对统一的 3D 形状 `(B, M, K)` 与 `(B, K, N)`。
3. 使用 `ls = list(shape_broadcast(a.shape[:-2], b.shape[:-2]))` 广播批维度，拼接 `[a.shape[-2], b.shape[-1]]` 得到输出形状，分配 `out = a.zeros(tuple(ls))`。
4. 调用 `lib.tensorMatrixMultiply(...)` 完成计算。
5. 若 `both_2d` 为真，调用 `out = out.view(out.shape[1], out.shape[2])` 还原为 2D 张量后返回。

{% details 参考实现模式：Problem 4 共享内存分块 `MatrixMultiplyKernel` 与 `CudaKernelOps.matrix_multiply` %}

**共享内存分块 `MatrixMultiplyKernel`（`src/combine.cu`，以 `TILE = 32` 为例）**：

```cpp
// BEGIN HW1_4
// 假设 Host 端以 dim3 block(TILE, TILE),
// dim3 grid((out_shape[2] + TILE - 1) / TILE, (out_shape[1] + TILE - 1) / TILE, out_shape[0]) 启动
const int TILE = 32;
__shared__ scalar_t sA[TILE][TILE];
__shared__ scalar_t sB[TILE][TILE];

int batch = blockIdx.z;
int tx = threadIdx.x;
int ty = threadIdx.y;
int row = blockIdx.y * TILE + ty;  // 对应 M 维 (out_shape[1])
int col = blockIdx.x * TILE + tx;  // 对应 N 维 (out_shape[2])

int M = out_shape[1];
int N = out_shape[2];
int K = a_shape[2];                // == b_shape[1]

int a_batch_stride = (a_shape[0] > 1) ? a_strides[0] : 0;
int b_batch_stride = (b_shape[0] > 1) ? b_strides[0] : 0;

scalar_t acc = 0.0;
int num_tiles = (K + TILE - 1) / TILE;

for (int ph = 0; ph < num_tiles; ++ph) {
    int a_col = ph * TILE + tx;
    int b_row = ph * TILE + ty;

    // 1. 协作加载分块，越界自动补零（绝不提前 return）
    if (row < M && a_col < K) {
        sA[ty][tx] = a_storage[batch * a_batch_stride + row * a_strides[1] + a_col * a_strides[2]];
    } else {
        sA[ty][tx] = 0.0;
    }

    if (b_row < K && col < N) {
        sB[ty][tx] = b_storage[batch * b_batch_stride + b_row * b_strides[1] + col * b_strides[2]];
    } else {
        sB[ty][tx] = 0.0;
    }

    __syncthreads();  // 屏障 1：等待全 Block 加载完成

    // 2. 片上高速乘加
    #pragma unroll
    for (int k = 0; k < TILE; ++k) {
        acc += sA[ty][k] * sB[k][tx];
    }

    __syncthreads();  // 屏障 2：等待全 Block 算完后再覆写 sA/sB
}

// 3. 仅合法输出坐标写回全局显存
if (row < M && col < N) {
    int out_pos = batch * out_strides[0] + row * out_strides[1] + col * out_strides[2];
    out[out_pos] = acc;
}
// END HW1_4
```

> **网格配置提示**：若 `src/combine.cu` 中默认的 Host 启动器 `tensorMatrixMultiply` 使用了不同维度的 `blockDim`（例如 `block(32, 32)` 或 `grid(ceil(M/T), ceil(N/T), B)`，注意 `blockIdx.x` 与 `blockIdx.y` 分别对应 `M` 还是 `N`！），请务必使核函数中的 `row`/`col` 映射与启动器的 `gridDim.x`/`gridDim.y` 定义**严格匹配**。同时注意 `scalar_t` 若为 `double`（8 字节），`2 * 32 * 32 * 8 = 16 KB`，依然远小于 48 KB 单 Block 共享内存上限。

**Python 后端集成（`minitorch/cuda_kernel_ops.py`）**：

```python
# BEGIN HW1_4
both_2d = False
if len(a.shape) == 2:
    a = a.contiguous().view(1, a.shape[0], a.shape[1])
    both_2d = True
if len(b.shape) == 2:
    b = b.contiguous().view(1, b.shape[0], b.shape[1])
    both_2d = both_2d and True
else:
    both_2d = False

ls = list(shape_broadcast(a.shape[:-2], b.shape[:-2]))
ls.append(a.shape[-2])
ls.append(b.shape[-1])
assert a.shape[-1] == b.shape[-2]
out = a.zeros(tuple(ls))

# 绑定并调用 lib.tensorMatrixMultiply(out_storage, out_shape, out_strides,
#                                      a_storage, a_shape, a_strides,
#                                      b_storage, b_shape, b_strides)
...

if both_2d:
    out = out.view(out.shape[1], out.shape[2])
return out
# END HW1_4
```

{% enddetails %}

### 6.4 编译与单元测试

```bash
nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
python -m pytest -l -v -k "cuda_matmul"
```

---

## 7. Problem 5：端到端集成测试与提交规范（5 分）

完成前四个算子的核函数与 Python 集成后，运行完整 CUDA 测试套件：

```bash
nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
python -m pytest -l -v -k "cuda"
```

**为什么单题全过却可能在总测失败？** 端到端集成测试包含比单题测试更复杂的组合场景——例如链式算子调用、多次转置/切片后的非连续高维张量、跨维度广播边界（如 `(1, 1, 1)` 与 `(3, 4, 5)`）以及反向传播中的梯度归约。若在总测暴露失败，请重点核查 `strides` 计算、维度广播顺序及 `both_2d` 形状恢复逻辑。

### 提交清单

- 将整个 `llmsys_hw1` 目录打包为 `.zip` 文件上传至 **Canvas**。
- 评测系统会自动重新编译 `src/combine.cu` 并运行私有测试集（Private Test Cases），提交前请确认：
  1. `nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC` 零报错编译；
  2. 所有调试用的 `printf` 已删除（大量设备端打印不仅拖慢性能，还会导致私有大张量用例超时）；
  3. 代码中不存在写死本地绝对路径或修改测试框架文件的痕迹。

---

## 8. CUDA 调试手册与高频避坑指南（FAQ 精解）

### 8.1 高频 Bug 诊断速查表

| 故障现象 | 最常见根因 | 定向定位与修复方案 |
| :--- | :--- | :--- |
| 修改代码后测试行为毫无变化 | 忘记重新 `nvcc` 编译 `combine.so`，或 Colab 内核缓存了旧 `.so` | 每次改完重跑 `nvcc ... combine.so`；Colab 中重启 Runtime |
| `Fatal Error` / `illegal memory access` | 缺少 `gid < out_size` 越界检查；`strides` 索引写错；Batch=1 时未将 Batch 步长置 0 | 运行 `CUDA_LAUNCH_BLOCKING=1 compute-sanitizer --tool memcheck python -m pytest -k ...` 直接定位到精确代码行 |
| 矩阵乘在非 32 倍数维度挂死/超时 | 越界线程在 `__syncthreads()` 前执行了 `return`，造成 Block 死锁 | 移除循环前的 `return`，改为加载补零 + 末尾写回守卫 |
| 矩阵乘数值偶发抖动或全错 | 分块循环漏写了第二个 `__syncthreads()` 引发 WAR 竞争；或 `grid.x`/`grid.y` 与 `row`/`col` 互换 | 补齐双屏障并逐项核对 `tensorMatrixMultiply` 的 `dim3` 顺序 |
| `ReduceMultiply` 全为 0 或 `ReduceMax` 负数变 0 | 累加初值硬编码为 `0.0`，未使用 `reduce_value` 幺元 | 统一初始化为传入的 `reduce_value`，越界槽位同样填充 `reduce_value` |
| `zip`/`map` 数值乱码或段错误 | `ctypes` 中 `argtypes` 顺序、数量或 `dtype`（`float32`/`float64`、`int32`/`int64`）与 `combine.cu` 不一致 | 将 `cuda_kernel_ops.py` 的 `argtypes` 与 `combine.cu` 的 `extern "C"` 签名逐参数对齐 |

### 8.2 官方 FAQ 工程解答

1. **代码看起来没错，但测试用例始终不通过？**
   首先确认每次修改 `src/combine.cu` 后都重新编译了 `minitorch/cuda_kernels/combine.so`；若使用 Google Colab，由于 `ctypes.CDLL` 会在 Python 进程生命周期内缓存已加载的动态库，建议重启 Colab 内核以彻底刷新。
2. **核函数报显存访问错误（Memory Access Error），应优先检查什么？**
   按优先级排查三项：（1）线程越界检查是否遗漏；（2）多维步长 `strides` 与广播偏移计算是否越界；（3）共享内存读写是否存在竞态条件（是否缺少 `__syncthreads()` 屏障）。
3. **矩阵乘法核函数运行很慢如何优化？**
   朴素版本（每线程独立计算一个输出元素）每次内循环都要重复访问全局显存，带宽利用率极低。切换为 Shared Memory Tiling 分块版本（块大小 $32 \times 32$），利用片上共享内存将数据复用 $32\times$，并确保 `threadIdx.x` 对应列维度以保证合并访存。
4. **如何高效调试 CUDA 核函数？**
   先用极小尺寸张量（如 $2 \times 2$、$3 \times 4$）构造确定性用例；确认 Host 侧启动器完整检查 `cudaGetLastError()` 与 `cudaDeviceSynchronize()`；在核函数内用条件过滤的 `printf`（如 `if (blockIdx.x == 0 && threadIdx.x < 4)`）输出坐标与偏移值；必要时借助 `compute-sanitizer` 捕捉越界与未同步竞争。
5. **多维步长索引（Stride-based Indexing）仍然容易混淆怎么办？**
   先在纸上用 $2 \times 4$ 矩阵（行主序 `strides=(4, 1)` 与转置后 `strides=(1, 4)`）手算 `to_index` 与 `index_to_position`，验证无误后再推广到 3D 张量与维度不等的广播场景。
6. **应该写完一个核函数就立刻做对应的 Python 集成吗？**
   **是的**。作业特意将集成拆入每道题的 Part B，写完一个算子立刻集成即可立即跑通对应的 `pytest` 子集，避免把 4 个核函数的 Bug 全部堆积到最后难以隔离。

<div class="takeaway">

**HW1 核心工程 takeaway**

1. **所有张量算子的第一公民是 `strides`**：永远不要假设输入张量行主序连续；`to_index` + `broadcast_index` + `index_to_position` 构成了任意视图与广播算子的统一寻址基石。
2. **同步屏障是硬件级硬约束**：共享内存归约与分块矩阵乘中，Block 内所有线程必须无条件一致抵达每个 `__syncthreads()`，越界处理只能通过数据补零/写回守卫完成。
3. **从正确性到带宽效率的阶跃**：`map`/`zip` 的性能核心是合并访存；`reduce` 的优化核心是连续寻址消除 Warp 发散与 Bank 冲突；`matmul` 的优化核心是 Shared Memory Tiling 将算术强度提升 $T$ 倍。

</div>

---

## 9. 工程自测题（点击展开解析）

{% details 自测题 1：为什么 `mapKernel` 看似只接收一个输入张量，却仍建议调用 `broadcast_index`？ %}

在 MiniTorch 框架中，`map` 的底层调用约定允许将较小形状的输入张量 `in` 映射并写入预先按广播后形状分配的 `out` 张量（例如标量或低维张量通过 `expand`/隐式广播扩展到目标形状）。如果只把 `out_index` 直接传给 `index_to_position(out_index, in_strides)`，当 `in.shape` 与 `out.shape` 不一致时（尤其是某维为 1 或维度数少于 `out`）就会立刻越界或读错数据。加上 `broadcast_index` 几乎没有额外显存访问开销，却能保证 100% 语义完备。

{% enddetails %}

{% details 自测题 2：在共享内存树形归约中，若 `blockDim.x = 256` 而 `reduce_size = 600`，单次加载会漏掉后 344 个元素，如何用一次核函数启动完整处理？ %}

引入 **Block-Stride 寄存器预归约循环**：让每个线程 `tid` 在写入共享内存 `sdata[tid]` 之前，以步长 `blockDim.x` 遍历所有满足 `k = tid, tid + 256, tid + 512, ... < 600` 的元素并累加进线程私有寄存器 `acc`。

- `tid = 0..87` 各累加 3 个元素（如 `tid=0` 处理索引 `0, 256, 512`）；
- `tid = 88..255` 各累加 2 个元素；
- 随后 256 个线程将各自的局部 `acc` 写入 `sdata[tid]`，再经过 $\log_2 256 = 8$ 轮共享内存树归约即得精确总结果。整个过程仅需一次 Kernel 启动，无需多轮全局显存中间缓冲。

{% enddetails %}

{% details 自测题 3：在 $M = 50, N = 50, K = 50$ 上运行 `TILE = 32` 的分块矩阵乘，为什么在核函数开头写 `if (row >= M || col >= N) return;` 会导致 GPU 卡死？ %}

对于 `TILE = 32`，网格在行、列方向各启动 $\lceil 50 / 32 \rceil = 2$ 个 Block。右下角 Block `(blockIdx.y=1, blockIdx.x=1)` 中：
- `ty < 18 && tx < 18` 的 $324$ 个线程满足 `row < 50 && col < 50`，它们会进入 `for (ph = 0; ph < 2; ++ph)` 循环并在 `__syncthreads()` 处阻塞等待；
- 其余 $1024 - 324 = 700$ 个线程直接 `return` 退出了核函数，永远不会抵达屏障。

CUDA 的 `__syncthreads()` 要求**整个 Thread Block 内的全部活跃线程（按硬件静态 Warp 集合计）一致到达同一屏障点**，部分线程提前退出属于未定义行为，在绝大多数 GPU 架构上直接造成永久死锁。

{% enddetails %}

{% details 自测题 4：将 `MatrixMultiplyKernel` 的线程映射从 `row = y, col = x` 误写为 `row = x, col = y`，结果依然正确但耗时翻倍，硬件层面发生了什么？ %}

在 CUDA SIMT 模型中，单个 Warp 包含 32 个 `threadIdx.x` 连续、`threadIdx.y` 相同的线程：
- **正确映射（`col` 随 `threadIdx.x` 变化）**：同一 Warp 读取 `B[k, col..col+31]` 与写回 `C[row, col..col+31]` 在行主序内存中地址完全连续，合并为 1 条 128 字节缓存行事务；读取 `A[row, k]` 时 32 个线程访问同一地址，硬件单次读出并广播给全 Warp。
- **错误映射（`row` 随 `threadIdx.x` 变化）**：同一 Warp 内 32 个线程在同一时刻读取的 `A[row..row+31, k]` 与写回的 `C[row..row+31, col]` 彼此相隔 $K$（或 $N$）个元素，无法合并，最坏情况下每条内存指令分裂为 32 次独立显存事务，有效 HBM 带宽利用率暴跌至原来的 $1/32$。

{% enddetails %}
