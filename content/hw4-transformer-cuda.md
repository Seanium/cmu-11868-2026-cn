本作业在 [Assignment 1](../hw1-cuda/) 与 [Assignment 2](../hw2-minitorch/) 的基础上进一步扩展，通过编写自定义 CUDA 核函数（CUDA Kernel）加速 Transformer 模型的训练与推理。核心任务聚焦于优化 **Softmax** 与 **LayerNorm** 中的批量归约（Batch Reduction）操作。

本作业的 CUDA 优化方法源自 [LightSeq](https://arxiv.org/abs/2010.13887) 与 [LightSeq2](https://arxiv.org/abs/2110.05722) 两篇论文。**强烈建议**在完成作业期间结合这两篇论文以及配套课程讲义 [Lecture 08：GPU 上的 Transformer 加速（LightSeq / LightSeq2）](../lec08-transformer-acc/) 进行研读。在动手编写 CUDA 代码之前，请务必完整通读本文档并理解每个核函数（Kernel）的底层执行逻辑。

### 题目与评测总览

| 题目 | 任务内容 | 核心文件 | 验证命令 | 参考加速比 | 分值 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Problem 1.1** | 融合注意力 Softmax 前向传播核函数与框架绑定 | `src/softmax_kernel.cu`、`minitorch/cuda_kernel_ops.py`、`minitorch/tensor_functions.py` | `python -m kernel_tests.test_softmax_fw` | 约 6.5× | 20 分 |
| **Problem 1.2** | Softmax 反向传播核函数、模板分派与框架绑定 | `src/softmax_kernel.cu`、`minitorch/cuda_kernel_ops.py`、`minitorch/tensor_functions.py` | `python -m kernel_tests.test_softmax_bw` | 约 5.5× | 20 分 |
| **Problem 2.1** | 基于 `float4` 向量化与并行归约的 LayerNorm 前向核函数 | `src/layernorm_kernel.cu`、`minitorch/cuda_kernel_ops.py`、`minitorch/tensor_functions.py` | `python -m kernel_tests.test_layernorm_fw` | 约 15.8× | 20 分 |
| **Problem 2.2** | LayerNorm 反向传播（输入梯度与参数梯度）核函数与绑定 | `src/layernorm_kernel.cu`、`minitorch/cuda_kernel_ops.py`、`minitorch/tensor_functions.py` | `python -m kernel_tests.test_layernorm_bw` | 约 3.7× | 20 分 |
| **Problem 3** | 在 Transformer 模型中接入融合核函数并对比单轮训练耗时 | `minitorch/modules_transfomer.py` | `python -m project.run_machine_translation --use-fused-kernel True/False` | 约 1.1× | 20 分 |
| **总计** | | | | | **100 分** |

## 环境与代码配置（Setting up the Code）

初始代码仓库由 [llmsys_hw4](https://github.com/llmsystem/llmsys_hw4) 提供（公开仓库说明标识为 `llmsys_f25_hw4`，即 CMU 11-868 LLM Systems 的 Assignment 4 初始代码库）。你需要将其与此前作业的实现进行合并，建议按以下四个步骤完成配置。

### 步骤 1：安装依赖（Step 1: Install Requirements）

运行以下命令配置环境、安装依赖包并以可编辑模式安装 MiniTorch：

```bash
# instruction on psc
module load cuda/12.4

# Please ensure you are using python 3.12+ (conda or uv are the best options to have that on PSC)
uv venv --python=3.12
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -Ue .
```

### 步骤 2：复制并编译 CUDA 核函数（Step 2: Copy and Compile CUDA Kernels）

从 [Assignment 3](../hw3-transformer/) 复制 CUDA 核函数文件 `combine.cu` 并执行编译：

```bash
# From Assignment 3 to the current directory
cp <path_to_assignment_3>/combine.cu src/combine.cu

# Compile the CUDA kernels
bash compile_cuda.sh
```

### 步骤 3：从 Assignment 3 复制文件（Step 3: Copy Files from Assignment 3）

将 [Assignment 3](../hw3-transformer/) 中的 `autodiff.py` 复制到指定位置：

```bash
cp <path_to_assignment_3>/autodiff.py minitorch/autodiff.py
```

> **复制与粘贴提示（Hints for Copying and Pasting）**：复制 `backpropagate()` 函数时，请务必仔细核对你此前的实现。在 `backpropagate()` 中累加梯度之前，建议为梯度先设置默认值 `0.0`；推荐在 `for` 循环外部就将每个 `unique_id` 对应的导数映射表（derivatives map）条目初始化为 `0.0`。

### 步骤 4：按需增量补充函数（Step 4: Incrementally Add Functions）

在完成本作业的过程中，继续按需从 Assignment 3 复制其他若干函数。对于以下文件，**仅复制你在 Assignment 3 中修改过的函数**：

- `minitorch/nn.py`
- `minitorch/modules_basic.py`
- `minitorch/modules_transfomer.py`

## 问题 1：Softmax 优化（40 分）

### 问题 1.1：Softmax 前向传播（20 分）

在本部分中，你需要为注意力机制（Attention Mechanism）实现一个融合（Fused）Softmax 核函数。

对于向量 $\mathbf{x}$，Softmax 函数定义为：

$$\text{softmax}(\mathbf{x})_i = \frac{e^{x_i}}{\sum_{j} e^{x_j}}$$

其中 $x_i$ 表示向量 $\mathbf{x}$ 的第 $i$ 个元素。

该核函数同时融合了注意力机制的相关逻辑，重点涵盖对注意力掩码（Attention Mask）的处理——注意力掩码用于控制模型将注意力聚焦于输入序列的特定部分。

#### 实现步骤（Instructions）

1. **实现 CUDA 核函数（Implement the CUDA Kernel）**

   在 `src/softmax_kernel.cu` 中编写 Softmax 的 CUDA 核函数：

   ```cpp
   template <typename T, int block_dim, int ele_per_thread>
   __global__ void ker_attn_softmax(T *inp, ...) {
       ...
   }

   template <typename T, int block_dim, int ele_per_thread>
   __global__ void ker_attn_softmax_lt32(T *inp, ...) {
       ...
   }
   ```

   - `ker_attn_softmax_lt32` 已经实现完毕，适用于长度小于 32 的短序列，无需块级并行（Block-Level Parallelism）。
   - 请仔细阅读已提供的 `ker_attn_softmax_lt32` 实现，并以其为参考完成 `ker_attn_softmax`。

2. **编译 CUDA 文件（Compile the CUDA File）**

   使用以下命令将源码编译为共享库：

   ```bash
   nvcc -o minitorch/cuda_kernels/softmax_kernel.so --shared src/softmax_kernel.cu -Xcompiler -fPIC
   ```

3. **将核函数绑定到 MiniTorch（Bind the Kernel to miniTorch）**

   在 `minitorch/cuda_kernel_ops.py` 中传入 CUDA 流（CUDA Stream）完成核函数绑定：

   ```python
   class CudaKernelOps(TensorOps):
       @staticmethod
       def attn_softmax_fw(inp: Tensor, mask: Tensor):
           ...
   ```

   在 `minitorch/tensor_functions.py` 中定义 Softmax 的前向传播函数：

   ```python
   class Attn_Softmax(Function):
       @staticmethod
       def forward(ctx: Context, inp: Tensor, mask: Tensor) -> Tensor:
           ...
   ```

4. **测试实现（Test the Implementation）**

   运行提供的测试脚本，确保实现通过正确性校验并达到约 **6.5×** 的平均加速比：

   ```bash
   python -m kernel_tests.test_softmax_fw
   ```

#### 理解 Softmax 前向核函数（Understanding Softmax Forward Kernels）

`ker_attn_softmax_lt32` 与 `ker_attn_softmax` 分别针对不同输入规模进行了专门优化：

- **`ker_attn_softmax_lt32`**
  - 使用线程束级原语（Warp-Level Primitives）执行归约。
  - 适用于较小的输入尺寸（序列长度 `< 32`）。
  - 无需块内全局同步即可完成高效并行归约。
- **`ker_attn_softmax`**
  - 采用线程块级归约（Block-Level Reduction）技术。
  - 适用于较大尺寸的输入序列。
  - 包含两个阶段的归约（求最大值 max 与求和 sum），随后结合线程块同步执行归一化计算。

#### 算法步骤（Algorithmic Steps）

两个核函数中的 Softmax 计算均由以下三个核心步骤组成：

1. **计算最大值（Compute Max）**：找出用于归一化的最大值，防止指数运算发生数值溢出（Numerical Overflow）。
2. **计算指数与求和（Compute Exponentials and Sum）**：计算平移后数值的指数并求和，作为最终归一化的分母。
3. **计算最终结果（Compute Final Result）**：将各指数值除以总和得到 Softmax 概率分布，并利用 CUB 库的 `BlockStore` 最小化显存访存事务（Memory Transactions）。

#### 用于归一化的最大值计算（Computing the Maximum Value for Normalization）

两个核函数计算最大值的方式一致，请重点研读 `ker_attn_softmax_lt32` 中的对应实现。

**计算最大值的具体步骤（Steps to Compute the Maximum Value）：**

- **线程局部最大值（Thread Local Max）**：每个线程独立计算局部最大值：
  - 中间数值与注意力掩码调整结果保存在数组 `val[token_per_reduce][ele_per_thread]` 中。
  - 线程局部最大值记录在 `l_max[token_per_reduce]` 中，初始值设为 `REDUCE_FLOAT_INF_NEG`。
- **未来 Token 掩码（Future Token Masking）**：若开启了未来 Token 掩码（因果掩码），则将对应位置的值置为 `REDUCE_FLOAT_INF_NEG`，使其不参与最大值统计。
- **注意力掩码调整（Attention Mask Adjustment）**：将输入值加上对应的注意力掩码值。
- **迭代更新（Iterative Updates）**：调用 `fmaxf` 迭代更新线程局部最大值。

**用于全局最大值的块级归约（Block-Level Reduction for Global Max）：**

- **`ker_attn_softmax_lt32`**：调用自定义的 `warpReduce` 函数执行线程束级（Warp-Level）归约。
- **`ker_attn_softmax`**：借助 CUB 库的 `BlockLoad` 与共享内存（Shared Memory）同步机制执行线程块级（Block-Wide）归约。

### 问题 1.2：Softmax 反向传播（20 分）

向量 $\mathbf{x}$ 的 Softmax 函数梯度公式为：

$$\frac{\partial \text{softmax}(\mathbf{x})_i}{\partial x_j} = \text{softmax}(\mathbf{x})_i (\delta_{ij} - \text{softmax}(\mathbf{x})_j)$$

其中 $\delta_{ij}$ 为克罗内克 $\delta$ 函数（Kronecker delta）。

#### 实现步骤

1. **实现 `launch_attn_softmax_bw` 启动函数**

   在 `src/softmax_kernel.cu` 中实现 `launch_attn_softmax_bw`：

   ```cpp
   void launch_attn_softmax_bw(float *out_grad, const float *soft_outp, int rows,
                               int softmax_len, cudaStream_t stream)
   ```

   正如课堂所讲，我们可以利用 C++ 模板在编译期调优核函数参数。实现 `launch_attn_softmax_bw` 时，应根据集合 `{32, 64, 128, 256, 384, 512, 768, 1024, 2048}` 中的不同最大序列长度，计算并实例化 `ker_attn_softmax_bw` 的模板参数 `ITERATIONS`。

   > **提示（Hint）**：可参考 `launch_attn_softmax` 中使用模板分派的写法。

   ```cpp
   template <typename T, int ITERATIONS>
   __global__ void ker_attn_softmax_bw(T *grad, ...) {
       ...
   }
   ```

2. **编译 CUDA 文件**

   ```bash
   nvcc -o minitorch/cuda_kernels/softmax_kernel.so --shared src/softmax_kernel.cu -Xcompiler -fPIC
   ```

3. **在 MiniTorch 中绑定核函数**

   在 `minitorch/cuda_kernel_ops.py` 中完成绑定。

   > **提示（Hint）**：你需要向底层函数传递 CUDA 流，定义方式如下：
   >
   > ```python
   > stream_1 = torch.cuda.current_stream().cuda_stream
   > ```

   ```python
   class CudaKernelOps(TensorOps):
       @staticmethod
       def attn_softmax_bw(out_grad: Tensor, soft_inp: Tensor):
           ...
   ```

   并在 `minitorch/tensor_functions.py` 中补全 `Attn_Softmax.backward`：

   ```python
   class Attn_Softmax(Function):
       @staticmethod
       def backward(ctx: Context, out_grad: Tensor) -> Tensor:
           ...
   ```

4. **运行测试并观察加速比**

   通过单元测试后，在默认最大序列长度集合 `{32, 64, 128, 256, 384, 512, 768, 1024, 2048}` 下，预期可获得约 **5.5×** 的平均加速比。你可以自行尝试其他最大长度配置以冲击更高加速比，但额外配置不纳入评分范围。

   ```bash
   python -m kernel_tests.test_softmax_bw
   ```

#### 理解 Softmax 反向核函数（Understanding Softmax Backward Kernel）

`ker_attn_softmax_bw` 是用于计算自注意力机制中 Softmax 反向传播的 CUDA 核函数，主要包含三个阶段：

1. **初始化（Initialization）**
   - 核函数针对上游梯度与 Softmax 前向输出中的每个元素执行反向传播计算。
   - 根据批次大小（Batch Size）、注意力头数（Number of Heads）与序列长度（Sequence Length）配置网格（Grid）与线程块（Block）维度。
2. **梯度局部累加（Gradient Calculation）**
   - 沿 Softmax 长度维度迭代，每个线程负责处理其中一部分元素。
   - 将上游梯度与输入数据（即 Softmax 前向传播输出）加载到寄存器（Registers）中。
   - 每个线程计算局部求和（Local Sum），这是 Softmax 梯度公式中的核心项。
3. **最终梯度计算（Gradient Computation）**
   - 利用线程束洗牌操作（Warp Shuffle Operations）在 Warp 内共享并汇总局部和。
   - 结合前向输出与汇总后的总和，计算每个元素的最终输入梯度。

## 问题 2：LayerNorm 优化（40 分）

### 问题 2.1：LayerNorm 前向传播（20 分）

层归一化（LayerNorm）对输入向量 $\boldsymbol{x}$ 执行如下归一化变换：

$$\boldsymbol{y}_{i} = \boldsymbol{\gamma}_{i} \cdot \frac{\boldsymbol{x}_{i} - \mu(\boldsymbol{x})}{\sigma(\boldsymbol{x})} + \boldsymbol{\beta}_{i}$$

其中 $\mu(\boldsymbol{x})$ 和 $\sigma(\boldsymbol{x})$ 分别为 $\boldsymbol{x}$ 的均值和标准差，$\boldsymbol{\gamma}$ 和 $\boldsymbol{\beta}$ 为 LayerNorm 中可学习的仿射变换（Affine Transform）参数。

注意到上述公式原本需要两次串行归约（先求均值，再求标准差），两者存在数据依赖而无法并行计算。通过将标准差改写为如下等价形式，可以实现显著加速：

$$\sigma(\boldsymbol{x}) = \sqrt{\mu(\boldsymbol{x}^{2}) - \mu(\boldsymbol{x})^{2} + \epsilon}$$

其中 $\epsilon = 1 \times 10^{-8}$ 是加在方差上的极小常数，用于保障数值稳定性（Numerical Stability）。该改写使得 $\boldsymbol{x}$ 的均值与 $\boldsymbol{x}^{2}$ 的均值可以**并发执行归约计算**。

#### 实现步骤（Steps）

1. **实现 LayerNorm 前向 CUDA 核函数**

   在 `src/layernorm_kernel.cu` 中实现 `ker_layer_norm`：

   ```cpp
   template <typename T>
   __global__ void ker_layer_norm(T *ln_res, ...) {
       ...
   }
   ```

2. **编译 CUDA 文件**

   ```bash
   nvcc -o minitorch/cuda_kernels/layernorm_kernel.so --shared src/layernorm_kernel.cu -Xcompiler -fPIC
   ```

3. **在 MiniTorch 中绑定核函数**

   在 `minitorch/cuda_kernel_ops.py` 中完成绑定。

   > **提示（Hint）**：需将 CUDA 流传入核函数，定义方式如下：
   >
   > ```python
   > stream_1 = torch.cuda.current_stream().cuda_stream
   > ```

   ```python
   class CudaKernelOps(TensorOps):
       @staticmethod
       def layernorm_fw(inp: Tensor, gamma: Tensor, beta: Tensor):
           ...
   ```

   并在 `minitorch/tensor_functions.py` 中实现 `LayerNorm.forward`：

   ```python
   class LayerNorm(Function):
       @staticmethod
       def forward(ctx: Context, ...) -> Tensor:
           ...
           return out
   ```

4. **运行测试并验证加速比**

   通过单元测试并观察约 **15.8×** 的平均加速比：

   ```bash
   python -m kernel_tests.test_layernorm_fw
   ```

#### 理解 LayerNorm 前向核函数（Understanding LayerNorm Forward Kernels）

在此核函数中，我们使用 `float4` 向量化数据类型来加速计算。该方法通过单条指令同时处理多个数据元素，充分利用 GPU 固有的 SIMD（Single Instruction, Multiple Data，单指令多数据）并行能力，在处理大规模数据时可显著提升内存吞吐与计算性能。

在 CUDA 编程中使用 `float4` 时，需要借助 `reinterpret_cast` 完成指针类型转换。例如，在 `src/layernorm_kernel.cu` 的第 1 步中计算 $\boldsymbol{x}$ 的和时：

- 使用 `reinterpret_cast` 将 `float` 数组 `inp` 转换为 `float4` 向量指针 `inp_f4`。
- 线程块内的每个线程对其分配到的 `inp_f4` 元素计算局部和 `l_sum`。

#### 算法步骤（Algorithmic Steps）

1. **计算 $\boldsymbol{x}$ 与 $\boldsymbol{x}^{2}$ 的和**：使用 `reinterpret_cast` 强转为 `float4` 以加速访存与累加。
2. **执行块级归约（Perform reduction）**：调用 `blockReduce` 计算归约总和，并在方差中加上平滑项 $\epsilon$（`LN_EPSILON`）。
3. **计算 LayerNorm 输出结果（Compute the LayerNorm result）**：再次使用 `reinterpret_cast` 强转为 `float4` 完成向量化缩放、平移与写回。

### 问题 2.2：LayerNorm 反向传播（20 分）

令归一化后的中间特征为 $\hat{\boldsymbol{x}}_{i} = \frac{\boldsymbol{x}_{i} - \mu(\boldsymbol{x})}{\sigma(\boldsymbol{x})}$，则输入 $\boldsymbol{x}_{i}$ 的最终梯度可改写为：

$$\nabla \boldsymbol{x}_{i} = \frac{\nabla \boldsymbol{y}_{i} \boldsymbol{\gamma}_{i}}{\sigma(\boldsymbol{x})} - \frac{1}{m \sigma(\boldsymbol{x})} \left( \sum_{j} \nabla \boldsymbol{y}_{j} \boldsymbol{\gamma}_{j} + \hat{\boldsymbol{x}}_{i} \sum_{j} \nabla \boldsymbol{y}_{j} \boldsymbol{\gamma}_{j} \hat{\boldsymbol{x}}_{j} \right)$$

其中 $m$ 是向量 $\boldsymbol{x}$ 的维度，$\nabla \boldsymbol{x}$ 和 $\nabla \boldsymbol{y}$ 分别为输入梯度与输出梯度。通过**并发执行**括号内的两项批量归约操作，可以有效加速反向传播计算。

参数 $\boldsymbol{\gamma}_{i}$ 与 $\boldsymbol{\beta}_{i}$ 的梯度表达式为：

$$\nabla \boldsymbol{\gamma}_{i} = \sum_{j} \nabla \boldsymbol{y}_{j} \hat{\boldsymbol{x}}_{j}, \quad \nabla \boldsymbol{\beta}_{i} = \sum_{j} \nabla \boldsymbol{y}_{j}$$

#### 实现步骤（Steps to Implement）

1. **实现 LayerNorm 反向传播 CUDA 核函数**

   在 `src/layernorm_kernel.cu` 中分别实现计算输入梯度与参数梯度的两个核函数：

   ```cpp
   template <typename T>
   __global__ void ker_ln_bw_dinp(T *inp_grad, ...) {
       ...
   }

   template <typename T>
   __global__ void ker_ln_bw_dgamma_dbetta(T *gamma_grad, ...) {
       ...
   }
   ```

2. **编译 CUDA 文件**

   ```bash
   nvcc -o minitorch/cuda_kernels/layernorm_kernel.so --shared src/layernorm_kernel.cu -Xcompiler -fPIC
   ```

3. **在 MiniTorch 中绑定核函数**

   在 `minitorch/cuda_kernel_ops.py` 中完成绑定。

   > **提示（Hint）**：同样需要将 CUDA 流传入函数，定义方式如下：
   >
   > ```python
   > stream_1 = torch.cuda.current_stream().cuda_stream
   > ```

   示例接口签名如下：

   ```python
   class CudaKernelOps(TensorOps):
       @staticmethod
       def layernorm_bw(out_grad: Tensor, ...):
           ...
   ```

   随后在 `minitorch/tensor_functions.py` 中集成反向传播逻辑：

   ```python
   class LayerNorm(Function):
       @staticmethod
       def backward(ctx: Context, out_grad: Tensor) -> Tensor:
           ...
   ```

4. **运行测试并验证加速比**

   通过测试后，预期可观察到约 **3.7×** 的平均加速比：

   ```bash
   python -m kernel_tests.test_layernorm_bw
   ```

#### 理解 LayerNorm 反向核函数（Understanding LayerNorm Backward Kernels）

##### 输入梯度（Input Gradients）

- **初始化（Initialization）**：每个线程负责计算 `inp_grad` 数组中特定位置的元素。
- **算法步骤（Algorithmic Steps）**：
  1. 使用 `reinterpret_cast` 强转为 `float4` 加速计算 $\nabla \boldsymbol{y}_{i} \boldsymbol{\gamma}_{i}$。
  2. 使用 `reinterpret_cast` 强转为 `float4` 加速计算 $\hat{\boldsymbol{x}}_{i}$。
  3. 调用 `blockReduce` 对 $\nabla \boldsymbol{y}_{i} \boldsymbol{\gamma}_{i}$ 与 $\nabla \boldsymbol{y}_{i} \boldsymbol{\gamma}_{i} \hat{\boldsymbol{x}}_{i}$ 并发执行归约求和。
  4. 计算并写回最终的输入梯度。

##### Gamma 与 Beta 参数梯度（Gamma and Beta Gradients）

- **初始化（Initialization）**
  - 声明共享内存数组 `betta_buffer` 和 `gamma_buffer`，用于在线程块内部暂存中间结果。
  - 使用 CUDA 协作组（Cooperative Groups）中的线程块对象 `cg::thread_block` 与线程块分片 `cg::thread_block_tile` 组织线程协作。
- **按行循环（Loop Over Rows）**
  - 沿 `y` 维度的线程遍历输入行，根据给定输入（`out_grad`、`inp`、`means`、`vars`）计算每一行的部分梯度（Partial Gradients）。
- **共享内存存储（Shared Memory Storage）**
  - 将计算得到的部分梯度值以分块（Tiled）布局写入共享内存数组 `betta_buffer` 与 `gamma_buffer`。
- **线程块内归约（Reduction within Thread Block）**
  - 线程协同工作，沿 `threadIdx.y` 方向使用 `g.shfl_down`（向下洗牌，Shuffle Down）原语对 `betta_buffer` 和 `gamma_buffer` 执行归约。
  - 这种归约方式能够有效避免共享内存存储体冲突（Bank Conflicts），并提升线程束级并行度（Warp-Level Parallelism）。
- **最终结果写回（Final Result Assignment）**
  - 将最终归约结果写入全局输出数组（`gamma_grad` 与 `betta_grad`）的对应位置。

**算法步骤（Algorithmic Steps）：**

1. 遍历 `inp` 的所有行，累加计算部分梯度。
2. 将部分梯度存入共享内存数组。
3. 使用 `g.shfl_down` 对共享内存数组执行归约求和。
4. 将最终结果写回全局输出数组的正确位置。

> **关于 `g.shfl_down` 的进一步提示**：
>
> 请阅读 NVIDIA 官方技术博客中的相关段落：[Cooperative Groups: Flexible CUDA Thread Programming（`thread_block_tile::shfl_down()` 章节）](https://developer.nvidia.com/blog/cooperative-groups/#:~:text=Using%20thread_block_tile%3A%3Ashfl_down()%20to%20simplify%20our%20warp%2Dlevel%20reduction%20does%20benefit%20our%20code%3A%20it%20simplifies%20it%20and%20eliminates%20the%20need%20for%20shared%20memory.)。
>
> 高亮部分清晰阐述了 `g.shfl_down` 的核心机制：在常规实现中，线程块内的所有线程通常需要先将数据全部加载至共享内存，再协同完成归约（例如你在 [HW1](../hw1-cuda/) 中实现的 `reduce` 函数）。而 `g.shfl_down` 允许线程在 Warp 内部直接通过寄存器交换数据完成归约，无需额外占用共享内存，从而带来更高的执行效率。

## 问题 3：在 Transformer 中集成融合核函数（20 分）

至此，优化后的 CUDA 核函数已绑定至 MiniTorch 库。接下来需要将其集成到你在 [Assignment 3](../hw3-transformer/) 中构建的 Transformer 模型中。

1. **替换模型中的 Softmax 与 LayerNorm 算子**

   在 `minitorch/modules_transfomer.py` 中，将 `MultiHeadAttention`、`TransformerLayer` 与 `DecoderLM` 中的原生 Softmax 和 LayerNorm 操作替换为你加速后的融合核函数实现。

2. **对比端到端单轮训练耗时**

   分别在关闭和开启融合核函数的情况下训练 Transformer 一个 Epoch，并记录各自的运行时间：

   ```bash
   python -m project.run_machine_translation --use-fused-kernel False
   python -m project.run_machine_translation --use-fused-kernel True
   ```

   根据阿姆达尔定律（Amdahl's Law），由于本次仅加速了 Softmax 与 LayerNorm 两类算子，端到端训练的整体提速幅度不会非常悬殊；即便如此，你仍应观察到约 **1.1×** 的平均端到端加速比。

## 提交要求（Submission）

请将整个 `llmsys_hw4` 文件夹打包为 ZIP 压缩包提交至 Canvas，并附上一张终端运行截图，清晰展示使用与不使用自定义融合核函数时单轮（Single Epoch）训练的运行时间对比。

在包含 `llmsys_hw4` 目录的上一级目录中，运行以下命令创建提交压缩包：

```bash
zip -r llmsys_hw4.zip llmsys_hw4 -x '*/.*'
```

该命令会自动排除所有隐藏文件与隐藏目录，包括 `.venv`、`.git` 及其全部内容。
