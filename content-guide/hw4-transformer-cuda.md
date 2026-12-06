<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. Softmax 融合前向与反向</div>
    <p>基于 LightSeq 模板调度与 Warp/Block 归约，手写带掩码的 <code>ker_attn_softmax</code>（6.5×）与 <code>ker_attn_softmax_bw</code>（5.5×）。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. LayerNorm 单次同步前向</div>
    <p>利用二阶矩重写消除第二次块同步，配合 <code>float4</code> 128-bit 向量化访存实现 <code>ker_layer_norm</code>（15.8×）。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. LayerNorm 双核反向传播</div>
    <p>拆分 <code>ker_ln_bw_dinp</code>（特征维归约）与 <code>ker_ln_bw_dgamma_dbetta</code>（行维 Cooperative Groups Shuffle 归约），达成 3.7× 加速。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. Transformer 集成与阿姆达尔定律</div>
    <p>将融合核接入 <code>MultiHeadAttention</code>、<code>TransformerLayer</code> 与 <code>DecoderLM</code>，实测单 Epoch 1.1× 提速并量化全栈瓶颈。</p>
  </div>
</div>

本实战指南对应 CMU 11-868 **Assignment 4: Transformer CUDA Acceleration**（满分 100 分，起始仓库 `llmsys_hw4`）。本作业延续 [HW1 · CUDA 编程](../hw1-cuda/)、[HW2 · MiniTorch 框架](../hw2-minitorch/) 与 [HW3 · Transformer 构建](../hw3-transformer/) 的工程链路，依据 **LightSeq** 与 **LightSeq2** 论文及 [Lecture 08 · Transformer 加速](../lec08-transformer-acc/) 的核心思想，为 Transformer 中受限于显存带宽与线程同步开销的 **Softmax** 与 **LayerNorm** 归约算子编写前向/反向融合 CUDA 核函数，并通过 CUDA Stream 绑定到 MiniTorch 后端完成端到端训练加速。

---

## 1. 任务全景、代码迁移与编译流水线

### 1.1 题目结构、交付文件与目标加速比

| 题目 | 分值 | 核心 CUDA 核函数 | Python 绑定与框架集成 | 测试命令 | 基准目标加速比 |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **Problem 1.1：Softmax Forward** | 20 | `src/softmax_kernel.cu`：`ker_attn_softmax` | `CudaKernelOps.attn_softmax_fw` / `Attn_Softmax.forward` | `python -m kernel_tests.test_softmax_fw` | **~6.5×** |
| **Problem 1.2：Softmax Backward** | 20 | `src/softmax_kernel.cu`：`launch_attn_softmax_bw`、`ker_attn_softmax_bw` | `CudaKernelOps.attn_softmax_bw` / `Attn_Softmax.backward` | `python -m kernel_tests.test_softmax_bw` | **~5.5×** |
| **Problem 2.1：LayerNorm Forward** | 20 | `src/layernorm_kernel.cu`：`ker_layer_norm` | `CudaKernelOps.layernorm_fw` / `LayerNorm.forward` | `python -m kernel_tests.test_layernorm_fw` | **~15.8×** |
| **Problem 2.2：LayerNorm Backward** | 20 | `src/layernorm_kernel.cu`：`ker_ln_bw_dinp`、`ker_ln_bw_dgamma_dbetta` | `CudaKernelOps.layernorm_bw` / `LayerNorm.backward` | `python -m kernel_tests.test_layernorm_bw` | **~3.7×** |
| **Problem 3：Transformer 端到端集成** | 20 | 复用上述共享库 | `minitorch/modules_transfomer.py`（`MultiHeadAttention`、`TransformerLayer`、`DecoderLM`） | `python -m project.run_machine_translation --use-fused-kernel True/False` | **~1.1×** |

### 1.2 四步初始化与 HW3 代码迁移

在编写任何新 CUDA 代码前，需将 `llmsys_hw4` 起始仓库与前序作业代码干净合并。严格按照以下四步执行：

**Step 1：加载 CUDA 工具链并安装 Python 3.12+ 依赖**

在 PSC（Pittsburgh Supercomputing Center）计算节点上需先加载 `cuda/12.4`，并确保使用 Python 3.12+（推荐 `uv` 或 `conda`）：

```bash
# PSC 集群环境加载 CUDA 12.4
module load cuda/12.4

# 使用 uv 创建 Python 3.12 虚拟环境（亦可使用 conda）
uv venv --python=3.12
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -Ue .
```

**Step 2：迁移并编译 HW3 的基础 CUDA 核函数**

将 Assignment 3 中的 `combine.cu` 复制到 `src/combine.cu` 并执行编译脚本：

```bash
cp <path_to_assignment_3>/combine.cu src/combine.cu
bash compile_cuda.sh
```

**Step 3：迁移 `autodiff.py` 并复核梯度累积初始化**

```bash
cp <path_to_assignment_3>/autodiff.py minitorch/autodiff.py
```

<div class="intuition-box">
<div class="box-label">迁移关键提示 · backpropagate() 零初始化防漏</div>

复制 `minitorch/autodiff.py` 时务必逐行检查 `backpropagate()` 实现：在进入循环累积梯度前，**为每个节点的 `unique_id` 在 `for` 循环外部预设默认初值 `0.0`**（或使用初始化后的字典映射）。在 HW4 接入自定义融合 `Function`（如返回三元组梯度的 `LayerNorm.backward`）后，若部分分支存在多路径汇聚或隐式共享参数，未初始化的键会直接触发 `KeyError` 或梯度丢项。

</div>

**Step 4：增量移植 HW3 修改过的函数（严禁整文件覆盖）**

`llmsys_hw4` 仓库中以下三个文件已包含 HW4 新增的融合开关（如 `use_fused_kernel`）与接口脚手架。**只将你在 Assignment 3 中亲自实现/修改的函数片段复制到对应位置**，切勿直接 `cp` 覆盖整个文件：

- `minitorch/nn.py`
- `minitorch/modules_basic.py`
- `minitorch/modules_transfomer.py`（注意官方仓库文件名的精确拼写为 `modules_transfomer.py`，缺少字母 `r`，导入与排查路径时请勿写错）

### 1.3 HW4 系统调用栈与共享库架构

与 HW1 只通过单个 `combine.so` 执行独立逐元素/归约算子不同，HW4 引入了**独立编译的融合算子共享库**与 **PyTorch CUDA Stream 同步机制**：

```text
Transformer 模型层 (minitorch/modules_transfomer.py)
  │  use_fused_kernel=True → 调用 attn_softmax / layernorm 融合算子
  ▼
自动微分计算图层 (minitorch/tensor_functions.py)
  │  Attn_Softmax (Function): forward 保存 softmax 输出，backward 调用融合反向核
  │  LayerNorm    (Function): forward 保存 inp/gamma/means/vars，backward 返回 (dx, dgamma, dbeta)
  ▼
CUDA 后端绑定层 (minitorch/cuda_kernel_ops.py :: CudaKernelOps)
  │  获取当前流: stream_1 = torch.cuda.current_stream().cuda_stream
  │  通过 ctypes 将设备/主机指针、张量维度与 stream_1 传入 C 接口
  ▼
编译产出的共享库 (minitorch/cuda_kernels/*.so)
  ├── combine.so           ◀── src/combine.cu           (基础 Map/Zip/Reduce/MatMul)
  ├── softmax_kernel.so    ◀── src/softmax_kernel.cu    (Problem 1.1 & 1.2)
  └── layernorm_kernel.so  ◀── src/layernorm_kernel.cu  (Problem 2.1 & 2.2)
```

**核心系统动因：为什么未融合版本慢 5×～15×？**

在未融合的 MiniTorch 实现中，单次 Softmax 需要依次启动 `Add(mask)` → `Max(reduce)` → `Sub` → `Exp` → `Sum(reduce)` → `Div` 共 6 个独立 CUDA Kernel；单次 LayerNorm 同样拆分出 7～8 个独立 Kernel。这些算子的**算术强度（Arithmetic Intensity）均小于 1 FLOP/Byte**，完全受限于 HBM 显存带宽（Memory-Bound）：
1. 每个中间张量都必须完整写回全局显存（HBM）再被下一个核函数重新读出；
2. 每次小核函数启动都会承受微秒级的 Host Dispatch 与 Python/ctypes 调度开销。

融合 CUDA Kernel 将整条流水线的中间量**全部锁定在片上寄存器（Registers）与共享内存（Shared Memory）中**，对 HBM 仅做极少次数的合并读写，这正是单个算子能够获得 **3.7×～15.8×** 加速的物理根源。

---

## 2. Problem 1：Softmax 融合优化（40 分）

### 2.1 Problem 1.1：Softmax Forward（20 分）

#### 数学定义与数值稳定形式

对长度为 $L = \text{to\_len}$ 的单行注意力分数向量 $\mathbf{x} = (x_1, \dots, x_L)$，Softmax 定义为：

$$
\text{softmax}(\mathbf{x})_i = \frac{e^{x_i}}{\sum_{j=1}^{L} e^{x_j}}
$$

直接计算 $e^{x_i}$ 在 FP32 下当 $x_i > 88.7$ 时即会溢出为 `Inf`，进而产生 `NaN`。融合核函数在加入注意力掩码（Attention Mask）与可选未来词元掩码（Future Token Masking）的同时，先沿行提取最大值 $m = \max_j \tilde{x}_j$，执行平移不变的 Safe Softmax：

<div class="formula-card">
<div class="box-label">带掩码的 Safe Softmax 三阶段公式</div>

设第 $q$ 行第 $k$ 列的原始注意力分数为 $x_{q,k}$，填充掩码为 $M_{k}$（有效位置为 $0$，填充位置为极大负数如 $-10^9$），是否开启因果掩码为 `mask_future`：

1. **掩码修正与行最大值归约**：
   $$
   \tilde{x}_{q,k} = \begin{cases} -\infty, & \text{if } \text{mask\_future} \land (k > q) \\ x_{q,k} + M_k, & \text{otherwise} \end{cases}, \qquad m_q = \max_{0 \le k < L} \tilde{x}_{q,k}
   $$
2. **平移指数与归一化分母归约**：
   $$
   e_{q,k} = \exp(\tilde{x}_{q,k} - m_q), \qquad Z_q = \sum_{k=0}^{L-1} e_{q,k}
   $$
3. **概率归一化写回**：
   $$
   y_{q,k} = \frac{e_{q,k}}{Z_q}
   $$

</div>

{% details 展开推导：为什么减去行最大值不改变 Softmax 输出，且保证指数严格落在 (0, 1]？ %}

对任意常数 $c \in \mathbb{R}$：

$$
\frac{e^{\tilde{x}_i - c}}{\sum_{j=1}^{L} e^{\tilde{x}_j - c}}
= \frac{e^{-c} e^{\tilde{x}_i}}{e^{-c} \sum_{j=1}^{L} e^{\tilde{x}_j}}
= \frac{e^{\tilde{x}_i}}{\sum_{j=1}^{L} e^{\tilde{x}_j}}
$$

取 $c = m_q = \max_j \tilde{x}_j$ 时：
- 对任意 $j$ 均有 $\tilde{x}_j - m_q \le 0$，因此 $0 \le e^{\tilde{x}_j - m_q} \le 1$，彻底杜绝指数上溢；
- 至少存在一个索引 $j^*$ 满足 $\tilde{x}_{j^*} - m_q = 0 \implies e^{\tilde{x}_{j^*} - m_q} = 1$，因此分母严格满足 $1 \le Z_q \le L$，彻底杜绝下溢导致的除零 `NaN`（除非整行全被掩码为 $-\infty$，实际实现通常对分母附加极小常数 `1e-6f` 或确保至少有一个有效位置）。

{% enddetails %}

#### 双路径模板核架构：`ker_attn_softmax_lt32` vs `ker_attn_softmax`

在 `src/softmax_kernel.cu` 中，LightSeq 按序列长度 `to_len` 将前向 Softmax 划分为两条编译期特化路径：

```cuda
template <typename T, int block_dim, int ele_per_thread>
__global__ void ker_attn_softmax(T *inp, ...);

template <typename T, int block_dim, int ele_per_thread>
__global__ void ker_attn_softmax_lt32(T *inp, ...);
```

作业已提供 `ker_attn_softmax_lt32` 的完整参考实现，要求对照其逻辑完成通用大尺寸核函数 `ker_attn_softmax`：

| 对比维度 | `ker_attn_softmax_lt32`（已提供参考） | `ker_attn_softmax`（需独立实现） |
| :--- | :--- | :--- |
| **适用序列长度** | 短序列（`< 32` 或单 Warp 可覆盖长度） | 较长序列（跨多个 Warp，需 Block 级并行） |
| **归约硬件原语** | 自定义 `warpReduce`（Warp Shuffle，寄存器直连） | CUB 块级归约（`blockReduce` + Shared Memory 跨 Warp 同步） |
| **访存合并手段** | 线程直接从全局显存加载到寄存器数组 | 结合 CUB `BlockLoad` / `BlockStore` 优化全局显存事务合并 |
| **同步屏障开销** | 无需 `__syncthreads()`（Warp 内锁步执行） | 两阶段归约（Max 与 Sum）各需一次块级归约与 Shared Memory 广播同步 |

#### `ker_attn_softmax` 三阶段执行流水线详解

两个核函数在**线程局部最大值阶段**采用完全一致的数据布局与掩码逻辑，差异集中在随后的跨线程归约与写回方式：

1. **阶段一：计算行最大值（Compute Max）**
   - **线程局部寄存器数组**：声明 `val[token_per_reduce][ele_per_thread]` 暂存当前线程负责的若干行、每行 `ele_per_thread` 个修正后的元素；声明 `l_max[token_per_reduce]` 并初始化为 `REDUCE_FLOAT_INF_NEG`（负无穷常量）。
   - **未来词元掩码（Future Token Masking）**：当 `mask_future` 为真且列索引大于当前行索引（或越界超出 `to_len`）时，将该元素设为 `REDUCE_FLOAT_INF_NEG`，使其完全退出最大值竞争，并在后续指数阶段产生 `0`。
   - **注意力掩码叠加（Attention Mask Adjustment）**：对有效元素叠加上对应位置的 `attn_mask` 值。
   - **局部迭代更新**：在线程私有循环内调用 `fmaxf(l_max[i], val[i][j])` 求出线程局部最大值。
   - **块级全局最大值归约**：调用块级归约（如 `blockReduce<ReduceType::kMax, token_per_reduce>(l_max)`）将所有线程的 `l_max` 归约为全行最大值；由线程 0 写入 `__shared__ float s_max[token_per_reduce]`，执行 `__syncthreads()` 广播给 Block 内全体线程。

2. **阶段二：计算平移指数与局部/全局和（Compute Exponentials and Sum）**
   - 每个线程用广播得到的 `s_max[i]` 对寄存器中缓存的 `val[i][j]` 原地更新：`val[i][j] = __expf(val[i][j] - s_max[i])`（对被掩码或越界槽位确保贡献为 `0.0f`），并累加至线程局部和 `l_sum[i]`。
   - 调用块级求和归约 `blockReduce<ReduceType::kSum, token_per_reduce>(l_sum)`，由线程 0 将归一化倒数（如 `__fdividef(1.0f, l_sum[i] + 1e-6f)` 或 `l_sum[i]`）写入 `__shared__ float s_sum[token_per_reduce]`，再执行 `__syncthreads()` 广播。

3. **阶段三：归一化与合并写回（Compute Final Result）**
   - 每个线程将寄存器中的 `val[i][j]` 除以 `s_sum[i]`（或乘以预先计算好的倒数），完成原地归一化。
   - 利用 CUB 库的 `BlockStore`（如 `cub::BlockStore<float, block_dim, ele_per_thread, cub::BLOCK_STORE_VECTORIZE>` 或 `BLOCK_STORE_TRANSPOSE` / `BLOCK_STORE_STRIPED` 按原代码 `BlockLoad` 配对）将结果合并写回 `inp`，最小化全局显存写事务数。

<div class="intuition-box">
<div class="box-label">关键工程细节 · BlockLoad 与 BlockStore 的线程映射一致性</div>

在使用 CUB 的 `BlockLoad` 与 `BlockStore` 时，**必须保证 `BlockLoad` 和 `BlockStore` 使用相同的分块映射模式**（例如同为 `BLOCK_LOAD_DIRECT` / `BLOCK_STORE_DIRECT` 或同为 `STRIPED` / `TRANSPOSE`），并且列索引 `col_id` 的计算公式必须与该映射模式严格匹配！如果加载采用 Blocked 布局（线程 `tid` 持有 `[tid * E, (tid + 1) * E)`），但计算掩码时误用 Striped 索引 `tid + j * block_dim`，就会导致注意力掩码错位、因果遮挡失效。

</div>

#### 编译、MiniTorch 绑定与验收

```bash
# 编译 Softmax 核函数为共享库
nvcc -o minitorch/cuda_kernels/softmax_kernel.so --shared src/softmax_kernel.cu -Xcompiler -fPIC
```

完成以下两处 Python 胶水代码绑定：
- `minitorch/cuda_kernel_ops.py`：在 `CudaKernelOps(TensorOps)` 中实现 `@staticmethod def attn_softmax_fw(inp: Tensor, mask: Tensor)`，显式获取并传入 CUDA Stream：`stream_1 = torch.cuda.current_stream().cuda_stream`。
- `minitorch/tensor_functions.py`：在 `Attn_Softmax(Function)` 中实现 `@staticmethod def forward(ctx: Context, inp: Tensor, mask: Tensor) -> Tensor`，调用 `inp.f.attn_softmax_fw(inp, mask)`，并**将前向输出 `out` 保存到 `ctx.save_for_backward(out)`** 供 Problem 1.2 反向传播复用。

运行单元测试，验证精度完全通过且平均加速比达到 **~6.5×**：

```bash
python -m kernel_tests.test_softmax_fw
```

{% details 展开参考模式：ker_attn_softmax 核心结构与 MiniTorch 前向绑定模板 %}

**1. `src/softmax_kernel.cu` 中 `ker_attn_softmax` 核心执行骨架**：

```cuda
template <typename T, int block_dim, int ele_per_thread>
__global__ void ker_attn_softmax(T *inp, const T *attn_mask, int from_len,
                                 int to_len, bool mask_future) {
  int batch_id = blockIdx.y;
  int head_id = blockIdx.z;
  const int nhead = gridDim.z;
  const int token_per_reduce = 1;

  typedef cub::BlockLoad<T, block_dim, ele_per_thread,
                         cub::BLOCK_LOAD_VECTORIZE>
      BlockLoad;
  __shared__ typename BlockLoad::TempStorage ts_load;
  typedef cub::BlockStore<T, block_dim, ele_per_thread,
                          cub::BLOCK_STORE_VECTORIZE>
      BlockStore;
  __shared__ typename BlockStore::TempStorage ts_store;

  T mval[ele_per_thread];
  if (attn_mask) {
    attn_mask += batch_id * to_len;
    BlockLoad(ts_load).Load(attn_mask, mval, to_len, REDUCE_FLOAT_INF_NEG);
  }

  inp += flat_3dim(batch_id, head_id, 0, nhead, from_len * to_len);
  for (int token_id = blockIdx.x; token_id < from_len; token_id += gridDim.x) {
    T inp_val[token_per_reduce][ele_per_thread];
    BlockLoad(ts_load).Load(inp + token_id * to_len, inp_val[0], to_len,
                            REDUCE_FLOAT_INF_NEG);

    // Step 1: 掩码修正与线程局部最大值
    float val[token_per_reduce][ele_per_thread];
    float l_max[token_per_reduce];
    l_max[0] = REDUCE_FLOAT_INF_NEG;
    for (int i = 0; i < ele_per_thread; i++) {
      int col_id = threadIdx.x * ele_per_thread + i;
      float temp_val;
      if (col_id >= to_len || (mask_future && col_id > token_id)) {
        temp_val = REDUCE_FLOAT_INF_NEG;
      } else {
        temp_val = (float)inp_val[0][i];
        if (attn_mask) {
          temp_val += (float)mval[i];
        }
      }
      val[0][i] = temp_val;
      l_max[0] = fmaxf(l_max[0], temp_val);
    }

    // 块级最大值归约与广播
    blockReduce<ReduceType::kMax, token_per_reduce>(l_max);
    __shared__ float s_max[token_per_reduce];
    if (threadIdx.x == 0) {
      s_max[0] = l_max[0];
    }
    __syncthreads();

    // Step 2: 计算平移指数与块级求和
    float l_sum[token_per_reduce];
    l_sum[0] = 0.0f;
    for (int i = 0; i < ele_per_thread; i++) {
      int col_id = threadIdx.x * ele_per_thread + i;
      if (col_id < to_len && !(mask_future && col_id > token_id)) {
        val[0][i] = __expf(val[0][i] - s_max[0]);
      } else {
        val[0][i] = 0.0f;
      }
      l_sum[0] += val[0][i];
    }
    blockReduce<ReduceType::kSum, token_per_reduce>(l_sum);

    __shared__ float s_sum[token_per_reduce];
    if (threadIdx.x == 0) {
      s_sum[0] = __fdividef(1.0f, l_sum[0] + 1e-6f);
    }
    __syncthreads();

    // Step 3: 归一化并通过 BlockStore 写回
    for (int i = 0; i < ele_per_thread; i++) {
      inp_val[0][i] = (T)(val[0][i] * s_sum[0]);
    }
    BlockStore(ts_store).Store(inp + token_id * to_len, inp_val[0], to_len);
  }
}
```

> **注意**：`ts_load` 与 `ts_store` 若共用 `__shared__ union` 可节省共享内存；循环多行复用 `ts_load` / `ts_store` 前若存在同一 Block 的重用，务必在必要处通过 `__syncthreads()` 避免上一次 `Store` 未读完共享内存就被下一轮 `Load` 覆写。同时请核对起始代码中 `ker_attn_softmax_lt32` 的真实参数列表（如 `is_causal` / `mask_future` / `attn_mask` 形状）并保持 100% 一致。

**2. `minitorch/cuda_kernel_ops.py` 与 `minitorch/tensor_functions.py` 绑定模式**：

```python
# minitorch/cuda_kernel_ops.py
class CudaKernelOps(TensorOps):
    @staticmethod
    def attn_softmax_fw(inp: Tensor, mask: Tensor):
        batch_size, nhead, from_len, to_len = inp.shape
        is_dec_self_attn = False
        stream = torch.cuda.current_stream().cuda_stream

        lib_softmax.launch_attn_softmax.argtypes = [
            np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=datatype, ndim=1, flags="C_CONTIGUOUS"),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_bool,
            ctypes.c_void_p,
        ]
        lib_softmax.launch_attn_softmax.restype = None

        # 避免原地覆写破坏外部引用，先拷贝一份连续输出缓冲
        out = inp.contiguous()._tensor._storage.copy()
        mask_storage = mask.contiguous()._tensor._storage
        lib_softmax.launch_attn_softmax(
            out, mask_storage, batch_size, nhead, from_len, to_len,
            is_dec_self_attn, stream
        )
        return Tensor.make(out, inp.shape, backend=inp.backend)
```

```python
# minitorch/tensor_functions.py
class Attn_Softmax(Function):
    @staticmethod
    def forward(ctx: Context, inp: Tensor, mask: Tensor) -> Tensor:
        out = inp.f.attn_softmax_fw(inp, mask)
        ctx.save_for_backward(out)
        return out
```

{% enddetails %}

---

### 2.2 Problem 1.2：Softmax Backward（20 分）

#### Jacobian 与向量-雅可比积（VJP）的 $O(L^2) \to O(L)$ 化简

记前向输出向量为 $\mathbf{y} = \text{softmax}(\mathbf{x}) \in \mathbb{R}^L$，上游回传梯度为 $\nabla \mathbf{y} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}} \in \mathbb{R}^L$。Softmax 的 Jacobian 矩阵元素为：

$$
\frac{\partial y_i}{\partial x_j} = y_i (\delta_{ij} - y_j)
$$

其中 $\delta_{ij}$ 为 Kronecker delta（当 $i = j$ 时为 $1$，否则为 $0$）。若显式构造 $L \times L$ 的 Jacobian 矩阵再做矩阵-向量乘法，时间和空间复杂度均为 $O(L^2)$；而在反向核函数中，我们直接展开链式法则，将其化简为**单次行内点积归约 + 逐元素乘减**：

<div class="formula-card">
<div class="box-label">Softmax 反向 VJP 闭式（单次 Warp 归约）</div>

$$
\nabla x_j = y_j \left(\nabla y_j - \sum_{i=1}^{L} \nabla y_i \, y_i\right) = y_j \bigl(\nabla y_j - \langle \nabla \mathbf{y}, \mathbf{y} \rangle\bigr)
$$

- **只需保存前向输出 $\mathbf{y}$**：反向计算完全不依赖原始输入 $\mathbf{x}$ 或掩码 `mask`（被掩码位置的 $y_i = 0$ 自动将对应梯度项清零）；
- **仅需 1 次归约**：全行先并行求内积标量 $s = \sum_{i=1}^{L} \nabla y_i \, y_i$，再逐元素原地更新 `grad[j] = y_j * (grad[j] - s)`。

</div>

{% details 展开推导：从 Softmax 偏导数到 VJP 线性复杂度公式的完整代数步骤 %}

**第一步：验证 Jacobian 偏导公式**

由 $y_i = \dfrac{e^{x_i}}{Z}$，其中 $Z = \sum_k e^{x_k}$ 且 $\dfrac{\partial Z}{\partial x_j} = e^{x_j}$：

1. 当 $i = j$ 时（商的求导法则）：
   $$
   \frac{\partial y_i}{\partial x_i}
   = \frac{e^{x_i} Z - e^{x_i} e^{x_i}}{Z^2}
   = \frac{e^{x_i}}{Z}\left(1 - \frac{e^{x_i}}{Z}\right)
   = y_i (1 - y_i)
   $$
2. 当 $i \neq j$ 时：
   $$
   \frac{\partial y_i}{\partial x_j}
   = \frac{0 \cdot Z - e^{x_i} e^{x_j}}{Z^2}
   = - y_i y_j
   $$

合并两种情形即得 $\dfrac{\partial y_i}{\partial x_j} = y_i(\delta_{ij} - y_j)$。

**第二步：展开向量-雅可比积（VJP）**

根据多元链式法则，对每个输入分量 $x_j$：

$$
\begin{aligned}
\nabla x_j
= \frac{\partial \mathcal{L}}{\partial x_j}
&= \sum_{i=1}^{L} \frac{\partial \mathcal{L}}{\partial y_i} \frac{\partial y_i}{\partial x_j} \\
&= \sum_{i=1}^{L} \nabla y_i \cdot y_i (\delta_{ij} - y_j) \\
&= \underbrace{\sum_{i=1}^{L} \nabla y_i \, y_i \, \delta_{ij}}_{\text{仅 } i = j \text{ 项非零}} - y_j \sum_{i=1}^{L} \nabla y_i \, y_i \\
&= \nabla y_j \, y_j - y_j \sum_{i=1}^{L} \nabla y_i \, y_i \\
&= y_j \left(\nabla y_j - \sum_{i=1}^{L} \nabla y_i \, y_i\right)
\end{aligned}
$$

**边界核验**：若第 $k$ 个词元在前向被 Mask 掉，则 $y_k = 0$。代入上式可得：
1. 其在内积项中的贡献为 $\nabla y_k \cdot 0 = 0$；
2. 回传到该位置的梯度 $\nabla x_k = 0 \cdot (\nabla y_k - s) = 0$。

因此反向核无需再次传入 `attn_mask` 或 `mask_future`，仅凭前向输出 `soft_outp` 即可精确保持掩码语义。

{% enddetails %}

#### 模板参数 `ITERATIONS` 与编译期序列长度分发

反向核函数与启动器签名如下（位于 `src/softmax_kernel.cu`）：

```cuda
template <typename T, int ITERATIONS>
__global__ void ker_attn_softmax_bw(T *grad, const T *inp, int softmax_length);

void launch_attn_softmax_bw(float *out_grad, const float *soft_outp,
                            int rows, int softmax_len, cudaStream_t stream);
```

本核函数采用 **1 个 Warp（32 线程）负责 1 行**（或按 `blockDim.y` 打包多行）的寄存器驻留策略：
- **模板参数 `ITERATIONS`**：表示单 Warp 内每个线程需要迭代处理的元素个数。对给定的最大序列长度档位 `MAX_LEN`，每线程最多处理 `ITERATIONS = MAX_LEN / WARP_SIZE`（即 `MAX_LEN / 32`）个元素。
- **默认分级档位**：作业要求在 `launch_attn_softmax_bw` 中参照 `launch_attn_softmax` 的模板分发方式，覆盖以下 9 个最大序列长度档位：
  $$
  \text{softmax\_len} \in \{32,\; 64,\; 128,\; 256,\; 384,\; 512,\; 768,\; 1024,\; 2048\}
  $$
  对应的 `ITERATIONS` 编译期常量依次为 `{1, 2, 4, 8, 12, 16, 24, 32, 64}`（若允许单线程每次加载 2 或 4 个元素，需按起始代码内 `ker_attn_softmax_bw` 的步长约定严格匹配，如 `WARP_SIZE = 32` 时 `ITERATIONS = max_len / 32`）。

> **性能调优提示**：使用默认 9 档配置即可获得约 **5.5×** 平均加速比；你可以自行实验更细粒度的档位划分以获取更高加速比（额外档位不计入评分）。

#### `ker_attn_softmax_bw` 三步硬件执行机制

1. **初始化（Initialization）**：
   - 根据 `rows = batch_size * nhead * from_len` 和 `softmax_len = to_len` 配置 `gridDim` 与 `blockDim`（典型配置为 `dim3 block_dim(WARP_SIZE, warps_per_block)` 与 `dim3 grid_dim((rows + warps_per_block - 1) / warps_per_block)`，使每个 Warp 独立处理一行，无跨 Warp 同步）。
   - 计算当前 Warp 负责的行号 `row_idx`，越界行直接返回（因为不涉及跨 Warp `__syncthreads()`，单 Warp 越界返回安全）。
2. **局部点积计算（Gradient Calculation）**：
   - 以 `#pragma unroll` 展开长度为 `ITERATIONS` 的循环，将当前线程负责的 `grad_reg[i]`（来自 `out_grad`）与 `inp_reg[i]`（来自 `soft_outp`）**一次性载入私有寄存器**，避免写回阶段第二次读取全局显存。
   - 累加线程局部点积：`sum += grad_reg[i] * inp_reg[i]`。
3. **Warp Shuffle 归约与原地写回（Gradient Computation）**：
   - 在 Warp 内使用 `__shfl_xor_sync(0xffffffff, sum, offset)`（蝴蝶形规约，`offset = 16, 8, 4, 2, 1`）将全行点积 `sum` 同步广播到 Warp 内全部 32 个线程，全程**零共享内存占用、零块级屏障**。
   - 遍历寄存器数组，原地计算 `grad[offset] = inp_reg[i] * (grad_reg[i] - sum)` 并写回 `out_grad`。

#### 编译、绑定与测试

```bash
nvcc -o minitorch/cuda_kernels/softmax_kernel.so --shared src/softmax_kernel.cu -Xcompiler -fPIC
```

- 在 `minitorch/cuda_kernel_ops.py` 实现 `CudaKernelOps.attn_softmax_bw(out_grad: Tensor, soft_inp: Tensor)`，传入 `stream_1 = torch.cuda.current_stream().cuda_stream`。
- 在 `minitorch/tensor_functions.py` 实现 `Attn_Softmax.backward(ctx: Context, out_grad: Tensor) -> Tuple[Tensor, Tensor]`（注意 `forward` 接收 `(inp, mask)` 两个参数，若 `mask` 也作为 `Tensor` 参与计算图，请核对 MiniTorch 测试对 `backward` 返回值的个数要求：返回 `inp_grad` 还是 `(inp_grad, zeros_like(mask))`）。

```bash
python -m kernel_tests.test_softmax_bw
```

验收标准：全部精度用例通过，平均加速比约 **5.5×**。

{% details 展开参考模式：launch_attn_softmax_bw 模板分发与 ker_attn_softmax_bw 核函数 %}

```cuda
// src/softmax_kernel.cu
template <typename T, int ITERATIONS>
__global__ void ker_attn_softmax_bw(T *grad, const T *inp, int softmax_length) {
  int batch_idx = blockIdx.x * blockDim.y + threadIdx.y;
  int offset = batch_idx * softmax_length + threadIdx.x;

  grad += offset;
  inp += offset;

  T grad_reg[ITERATIONS];
  T inp_reg[ITERATIONS];
  float sum = 0.0f;

#pragma unroll
  for (int i = 0; i < ITERATIONS; ++i) {
    int curr_idx = threadIdx.x + i * WARP_SIZE;
    if (curr_idx < softmax_length) {
      grad_reg[i] = grad[i * WARP_SIZE];
      inp_reg[i] = inp[i * WARP_SIZE];
      sum += (float)grad_reg[i] * (float)inp_reg[i];
    }
  }

  // Warp 级蝴蝶规约（每个 lane 最终都拿到整行点积 sum）
  cg::thread_block b = cg::this_thread_block();
  cg::thread_block_tile<WARP_SIZE> g = cg::tiled_partition<WARP_SIZE>(b);
  sum = warpReduceSum(sum); // 等价于 5 轮 __shfl_xor_sync(0xffffffff, sum, mask)

#pragma unroll
  for (int i = 0; i < ITERATIONS; ++i) {
    int curr_idx = threadIdx.x + i * WARP_SIZE;
    if (curr_idx < softmax_length) {
      grad[i * WARP_SIZE] = (T)((float)inp_reg[i] * ((float)grad_reg[i] - sum));
    }
  }
}

void launch_attn_softmax_bw(float *out_grad, const float *soft_outp,
                            int rows, int softmax_len, cudaStream_t stream) {
  const int warps_per_block = 4;
  dim3 grid_dim((rows + warps_per_block - 1) / warps_per_block);
  dim3 block_dim(WARP_SIZE, warps_per_block);

  // 注意：若起始代码中 ker_attn_softmax_bw 没有越界 rows 检查，
  // 必须确认 rows 是 warps_per_block 的倍数或在核函数开头加入 if (batch_idx >= rows) return;
  if (softmax_len <= 32) {
    ker_attn_softmax_bw<float, 1><<<grid_dim, block_dim, 0, stream>>>(
        out_grad, soft_outp, softmax_len);
  } else if (softmax_len <= 64) {
    ker_attn_softmax_bw<float, 2><<<grid_dim, block_dim, 0, stream>>>(
        out_grad, soft_outp, softmax_len);
  } else if (softmax_len <= 128) {
    ker_attn_softmax_bw<float, 4><<<grid_dim, block_dim, 0, stream>>>(
        out_grad, soft_outp, softmax_len);
  } else if (softmax_len <= 256) {
    ker_attn_softmax_bw<float, 8><<<grid_dim, block_dim, 0, stream>>>(
        out_grad, soft_outp, softmax_len);
  } else if (softmax_len <= 384) {
    ker_attn_softmax_bw<float, 12><<<grid_dim, block_dim, 0, stream>>>(
        out_grad, soft_outp, softmax_len);
  } else if (softmax_len <= 512) {
    ker_attn_softmax_bw<float, 16><<<grid_dim, block_dim, 0, stream>>>(
        out_grad, soft_outp, softmax_len);
  } else if (softmax_len <= 768) {
    ker_attn_softmax_bw<float, 24><<<grid_dim, block_dim, 0, stream>>>(
        out_grad, soft_outp, softmax_len);
  } else if (softmax_len <= 1024) {
    ker_attn_softmax_bw<float, 32><<<grid_dim, block_dim, 0, stream>>>(
        out_grad, soft_outp, softmax_len);
  } else if (softmax_len <= 2048) {
    ker_attn_softmax_bw<float, 64><<<grid_dim, block_dim, 0, stream>>>(
        out_grad, soft_outp, softmax_len);
  } else {
    throw std::runtime_error(
        "Sequence length greater than 2048 is currently not supported");
  }
}
```

> **安全检查**：如果输入 `rows` 不能被 `warps_per_block` 整除（例如 `batch_size=1, nhead=1, from_len=7`），务必向核函数传递 `rows` 并在开头添加 `if (batch_idx >= rows) return;`，否则末尾 Block 的多余 Warp 会发生越界写！

{% enddetails %}

#### 系统延伸：为什么序列长度从 32 扩到 2048 会触发内存拐点？

在 HW4 的训练场景下，Softmax 需要对形状为 $[B, H, L, L]$ 的完整注意力分数矩阵逐行归约，显存占用与计算量随 $L$ 呈 $O(L^2)$ 增长——这也是为何 `launch_attn_softmax_bw` 必须在 `softmax_len = 2048` 处截断，否则单线程寄存器数组 `grad_reg[64]` + `inp_reg[64]` 将瞬间触及每线程 255 个寄存器的硬件上限并溢出到慢速 Local Memory（这正是 [Lecture 19 · FlashAttention](../lec19-flashattention/) 引入分块在线 Softmax 的根本原因）。而在推理 Decode 阶段，历史 Token 的 Key/Value 被持久化为线性增长的 **KV Cache**。拖动下方模拟器，观察当序列长度 `L` 从 `512` 推升至 `32768` 时，单请求 KV 显存与并发批大小的剧烈拐点：

<div class="interactive-widget" data-widget="llmsys-kv-paged"></div>

- **动手实验 1**：保持可用显存 `32 GB`、KV Heads `8`，将序列长度从 `512` 拖动到 `16384`，观察最大并发批大小如何从数百骤降至个位数。
- **动手实验 2**：将 GQA KV Heads 从 `32`（MHA）下调至 `8`（Llama-8B GQA），观察单 Token KV 开销立即压缩为原来的 $1/4$，并发容量直接翻 4 倍。

---

## 3. Problem 2：LayerNorm 融合优化（40 分）

### 3.1 Problem 2.1：LayerNorm Forward（20 分）

#### 二阶矩代数重写：将两次串行归约合并为单次同步

对输入隐藏向量 $\mathbf{x} \in \mathbb{R}^{m}$（$m = \text{hidden\_dim}$），LayerNorm 定义为：

$$
y_i = \gamma_i \cdot \frac{x_i - \mu(\mathbf{x})}{\sigma(\mathbf{x})} + \beta_i
$$

其中 $\gamma, \beta \in \mathbb{R}^m$ 为可学习的缩放和平移参数。朴素实现必须先归约均值 $\mu(\mathbf{x}) = \frac{1}{m}\sum_{i=1}^m x_i$（同步 1），再用 $\mu(\mathbf{x})$ 归约方差 $\frac{1}{m}\sum_{i=1}^m (x_i - \mu(\mathbf{x}))^2$（同步 2），两次归约存在严格数据依赖且需两遍读取输入。

LightSeq2 通过方差二阶矩恒等式打破该依赖：

<div class="formula-card">
<div class="box-label">LayerNorm 前向单遍同步公式</div>

$$
\sigma(\mathbf{x}) = \sqrt{\mu(\mathbf{x}^2) - \mu(\mathbf{x})^2 + \epsilon}, \qquad \epsilon = 1 \times 10^{-8}
$$

在单次遍历中同时累加一阶和 $S_1 = \sum_{i=1}^m x_i$ 与二阶和 $S_2 = \sum_{i=1}^m x_i^2$，打包成长度为 2 的数组 `l_sum[2]` 传入**单次** `blockReduce`，同步开销直接减半，且消除一遍 HBM 重复读。

</div>

{% details 展开推导：方差二阶矩恒等式与灾难性相消注记 %}

**1. 代数展开**：

$$
\begin{aligned}
\text{Var}(\mathbf{x})
= \frac{1}{m}\sum_{i=1}^{m}\bigl(x_i - \mu(\mathbf{x})\bigr)^2
&= \frac{1}{m}\sum_{i=1}^{m}\bigl(x_i^2 - 2\mu(\mathbf{x}) x_i + \mu(\mathbf{x})^2\bigr) \\
&= \frac{1}{m}\sum_{i=1}^{m} x_i^2 - 2\mu(\mathbf{x})\cdot\underbrace{\frac{1}{m}\sum_{i=1}^{m} x_i}_{\mu(\mathbf{x})} + \mu(\mathbf{x})^2 \\
&= \mu(\mathbf{x}^2) - 2\mu(\mathbf{x})^2 + \mu(\mathbf{x})^2 \\
&= \mu(\mathbf{x}^2) - \mu(\mathbf{x})^2
\end{aligned}
$$

加入数值稳定项 $\epsilon = \text{LN\_EPSILON} = 10^{-8}$ 后得到 $\sigma(\mathbf{x}) = \sqrt{\mu(\mathbf{x}^2) - \mu(\mathbf{x})^2 + \epsilon}$。

**2. 精度边界提示**：当 $|\mu(\mathbf{x})| \gg \sigma(\mathbf{x})$ 时，$\mu(\mathbf{x}^2)$ 与 $\mu(\mathbf{x})^2$ 两个大数相减可能发生浮点**灾难性相消**（Catastrophic Cancellation）。因此在 CUDA 核函数内，`l_sum[0]`、`l_sum[1]`、`s_mean` 与 `s_var` 必须全程使用 **FP32** 累加（即使输入张量未来切换为 FP16），且在开方前确保加了 `LN_EPSILON`（必要时对 `mean_sq - mean * mean` 做非负保护 `fmaxf(..., 0.0f)`）。

{% enddetails %}

#### `float4` 128-bit 向量化访存与 `reinterpret_cast`

`ker_layer_norm` 之所以能跑出高达 **15.8×** 的加速比，除了单次同步外，另一核心武器是 **SIMD 向量化访存（`float4`）**：

- **硬件收益**：NVIDIA GPU 的单条全局显存加载指令最宽支持 128-bit（`LDG.E.128`），等价于 1 条指令同时读取 4 个连续的 `float`（16 字节）。相比逐个读取 `float`（32-bit `LDG.E`），`float4` 将内存指令发射数压缩为 **1/4**，大幅提升指令发射槽效率与 L2/HBM 带宽利用率。
- **使用规范**：借助 C++ `reinterpret_cast<const float4 *>(inp)` 将一维 `float*` 转换为 `float4*` 指针（行步长随之除以 4，即 `hidden_dim_f4 = hidden_dim >> 2`），通过成员 `.x, .y, .z, .w` 分别展开计算。

#### `ker_layer_norm` 三步执行流程

```cuda
template <typename T>
__global__ void ker_layer_norm(T *ln_res, T *vars, T *means, const T *inp,
                               const T *scale, const T *bias, int hidden_size);
```

1. **Step 1：并行累加 $\sum x$ 与 $\sum x^2$**：
   - 将 `inp` 指针通过 `reinterpret_cast<const float4 *>` 转换为 `inp_f4`，定位到当前行 `blockIdx.x * hidden_size`（按 `float4` 计索引步长为 `hidden_size`，注意确认传入的 `hidden_size` 是以 `float` 计还是以 `float4` 计！）。
   - 每个线程以步长 `blockDim.x` 遍历所属的 `float4` 槽位，分别将 `.x, .y, .z, .w` 的一次项与平方项累加至 `l_sum[0]` 和 `l_sum[1]`。
2. **Step 2：单次块级归约与保存统计量**：
   - 调用 `blockReduce<ReduceType::kSum, 2>(l_sum)` 同时完成两个标量的 Block 级求和。
   - 在 `if (threadIdx.x == 0)` 分支中计算：
     - `s_mean = __fdividef(l_sum[0], hidden_dim)`；
     - `s_var = __fdividef(l_sum[1], hidden_dim) - s_mean * s_mean + LN_EPSILON`（注意核对起始代码约定：`vars[blockIdx.x]` 存的是**方差 $\sigma^2 + \epsilon$**、**标准差 $\sigma$** 还是**标准差倒数 $1/\sigma$**，该约定必须与 Problem 2.2 反向核完全一致！）；
     - 将 `s_mean` 写入 `means[blockIdx.x]`、`s_var` 写入 `vars[blockIdx.x]`（供反向传播复用），随后 `__syncthreads()` 广播。
3. **Step 3：向量化归一化写回**：
   - 将 `ln_res`、`scale`（$\gamma$）、`bias`（$\beta$）均通过 `reinterpret_cast` 转为 `float4*`。
   - 对每个 `float4` 分量计算 `res.c = (val.c - s_mean) * inv_std * gamma.c + beta.c`，直接以 128-bit 事务写回 `ln_res_f4[idx]`。

#### 编译、绑定与测试

```bash
nvcc -o minitorch/cuda_kernels/layernorm_kernel.so --shared src/layernorm_kernel.cu -Xcompiler -fPIC
```

- `minitorch/cuda_kernel_ops.py`：实现 `CudaKernelOps.layernorm_fw(inp: Tensor, gamma: Tensor, beta: Tensor)`，使用 `stream_1 = torch.cuda.current_stream().cuda_stream` 调用启动器，返回 `(out, vars, means)` 或按框架约定透传统计量。
- `minitorch/tensor_functions.py`：实现 `LayerNorm.forward(ctx: Context, inp: Tensor, gamma: Tensor, beta: Tensor) -> Tensor`，在 `ctx.save_for_backward(...)` 中保存反向所需张量（如 `inp, gamma, vars, means`），返回 `out`。

```bash
python -m kernel_tests.test_layernorm_fw
```

验收标准：精度全过，平均加速比约 **15.8×**。

{% details 展开参考模式：ker_layer_norm（float4 向量化单次同步实现） %}

```cuda
// src/layernorm_kernel.cu
template <typename T>
__global__ void ker_layer_norm(T *ln_res, T *vars, T *means, const T *inp,
                               const T *scale, const T *bias, int hidden_size) {
  // 注：若启动器传入的 hidden_size 已是 float4 个数（hidden_dim / 4），
  // 则实际 float 维度为 hidden_dim = hidden_size * 4；请以起始代码注释为准！
  float l_sum[2] = {0.0f, 0.0f};
  const float4 *inp_f4 = reinterpret_cast<const float4 *>(inp) + blockIdx.x * hidden_size;

  // Step 1: 向量化计算 sum(x) 与 sum(x^2)
  for (uint idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
    float4 val = inp_f4[idx];
    l_sum[0] += val.x + val.y + val.z + val.w;
    l_sum[1] += val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w;
  }

  // Step 2: 单次块级归约，计算并缓存 mean 与 var
  blockReduce<ReduceType::kSum, 2>(l_sum);

  __shared__ float s_mean, s_var;
  if (threadIdx.x == 0) {
    float mean_dim = float(hidden_size) * 4.0f;
    s_mean = __fdividef(l_sum[0], mean_dim);
    // 存入方差 var = E[x^2] - (E[x])^2 + eps，计算归一化时取 rsqrtf(s_var)
    s_var = __fdividef(l_sum[1], mean_dim) - s_mean * s_mean + LN_EPSILON;
    means[blockIdx.x] = s_mean;
    vars[blockIdx.x] = s_var;
  }
  __syncthreads();

  // Step 3: float4 向量化仿射变换并写回
  float inv_std = rsqrtf(s_var);
  float4 *out_f4 = reinterpret_cast<float4 *>(ln_res) + blockIdx.x * hidden_size;
  const float4 *scale_f4 = reinterpret_cast<const float4 *>(scale);
  const float4 *bias_f4 = reinterpret_cast<const float4 *>(bias);

  for (uint idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
    float4 val = inp_f4[idx];
    float4 g = scale_f4[idx];
    float4 b = bias_f4[idx];
    float4 res;
    res.x = (val.x - s_mean) * inv_std * g.x + b.x;
    res.y = (val.y - s_mean) * inv_std * g.y + b.y;
    res.z = (val.z - s_mean) * inv_std * g.z + b.z;
    res.w = (val.w - s_mean) * inv_std * g.w + b.w;
    out_f4[idx] = res;
  }
}
```

{% enddetails %}

---

### 3.2 Problem 2.2：LayerNorm Backward（20 分）

#### 正交双轴归约结构：为什么必须拆成两个独立 CUDA 核？

设输入批次展平后的二维矩阵为 $X \in \mathbb{R}^{N \times m}$（$N$ 为总行数 `rows = batch_size * seq_len`，$m$ 为隐藏维度 `hidden_dim`），标准化激活为 $\hat{x}_{r,i} = \frac{x_{r,i} - \mu_r}{\sigma_r}$。观察输入梯度与参数梯度的求和维度：

<div class="formula-card">
<div class="box-label">LayerNorm 反向传播双轴梯度公式</div>

1. **输入梯度 $\nabla \mathbf{x}$（沿特征维 $j \in \{1, \dots, m\}$ 逐行并行归约）**：
   $$
   \nabla x_{r,i} = \frac{\nabla y_{r,i}\,\gamma_i}{\sigma_r} - \frac{1}{m\,\sigma_r}\left(\sum_{j=1}^{m} \nabla y_{r,j}\,\gamma_j + \hat{x}_{r,i}\sum_{j=1}^{m} \nabla y_{r,j}\,\gamma_j\,\hat{x}_{r,j}\right)
   $$
   括号内两个特征维求和项相互独立，可打包进**单次** `blockReduce<ReduceType::kSum, 2>` 并行归约。

2. **参数梯度 $\nabla \boldsymbol{\gamma}, \nabla \boldsymbol{\beta}$（沿样本行维 $r \in \{1, \dots, N\}$ 逐列归约）**：
   $$
   \nabla \gamma_i = \sum_{r=1}^{N} \nabla y_{r,i}\,\hat{x}_{r,i}, \qquad \nabla \beta_i = \sum_{r=1}^{N} \nabla y_{r,i}
   $$

</div>

> **极易混淆的下标辨析**：作业题面将两个参数梯度简记为 $\nabla\gamma_i = \sum_j \nabla y_j \hat{x}_j$ 与 $\nabla\beta_i = \sum_j \nabla y_j$，此处的求和指标 $j$ 遍历的是**批次行维（所有 $N$ 个 Token 行）**，而非特征维 $m$！正因为 $\nabla \mathbf{x}$ 是**横向归约**（行间完全独立，1 Block 管 1 行），而 $\nabla \boldsymbol{\gamma}, \nabla \boldsymbol{\beta}$ 是**纵向归约**（跨行累加同一列，列间完全独立），LightSeq2 将 LayerNorm 反向拆分为两个各司其职的核函数：
> - `ker_ln_bw_dinp`：负责横向归约计算 `inp_grad`；
> - `ker_ln_bw_dgamma_dbetta`：负责纵向归约计算 `gamma_grad` 与 `betta_grad`（注意起始代码拼写为 `dbetta` / `betta_buffer` / `betta_grad`）。

{% details 展开推导：LayerNorm 反向链式法则全步骤（含与 Lecture 08 形式的等价证明） %}

固定某一行 $r$，简写 $\mu = \frac{1}{m}\sum_{j=1}^m x_j$，$\sigma^2 = \frac{1}{m}\sum_{j=1}^m (x_j - \mu)^2 + \epsilon$，$\hat{x}_j = \frac{x_j - \mu}{\sigma}$，$y_j = \gamma_j \hat{x}_j + \beta_j$。

**1. 对参数 $\gamma_i, \beta_i$ 求偏导**：

单行对 $\gamma_i, \beta_i$ 的贡献分别为 $\frac{\partial \mathcal{L}_r}{\partial \gamma_i} = \nabla y_{r,i}\hat{x}_{r,i}$ 与 $\frac{\partial \mathcal{L}_r}{\partial \beta_i} = \nabla y_{r,i}$。由于所有 $N$ 行共享同一组参数向量 $(\boldsymbol{\gamma}, \boldsymbol{\beta})$，由多变量链式法则对所有行求和即得：

$$
\nabla \gamma_i = \sum_{r=1}^{N} \nabla y_{r,i}\,\hat{x}_{r,i}, \qquad \nabla \beta_i = \sum_{r=1}^{N} \nabla y_{r,i}
$$

**2. 对输入 $x_i$ 求偏导**：

- 首先对标准化量 $\hat{x}_j$ 求导：
  $$
  \frac{\partial \mathcal{L}}{\partial \hat{x}_j} = \nabla y_j \gamma_j
  $$
- 接着对标准差 $\sigma$（或方差 $\sigma^2$）求导，利用 $\frac{\partial \hat{x}_j}{\partial \sigma^2} = -\frac{1}{2}(x_j - \mu)(\sigma^2)^{-3/2} = -\frac{\hat{x}_j}{2\sigma^2}$：
  $$
  \frac{\partial \mathcal{L}}{\partial \sigma^2}
  = \sum_{j=1}^{m} \frac{\partial \mathcal{L}}{\partial \hat{x}_j}\frac{\partial \hat{x}_j}{\partial \sigma^2}
  = -\frac{1}{2\sigma^2}\sum_{j=1}^{m} \nabla y_j \gamma_j \hat{x}_j
  $$
- 再对均值 $\mu$ 求导。注意 $\frac{\partial \sigma^2}{\partial \mu} = -\frac{2}{m}\sum_{j=1}^m (x_j - \mu) = 0$，因此均值仅通过 $\hat{x}_j$ 的分子影响损失：
  $$
  \frac{\partial \mathcal{L}}{\partial \mu}
  = \sum_{j=1}^{m} \frac{\partial \mathcal{L}}{\partial \hat{x}_j}\left(-\frac{1}{\sigma}\right)
  = -\frac{1}{\sigma}\sum_{j=1}^{m} \nabla y_j \gamma_j
  $$
- 最后汇总 $x_i$ 经由 $\hat{x}_i$、$\sigma^2$、$\mu$ 三条路径的全导数：
  $$
  \begin{aligned}
  \nabla x_i
  &= \frac{\partial \mathcal{L}}{\partial \hat{x}_i}\frac{\partial \hat{x}_i}{\partial x_i}
   + \frac{\partial \mathcal{L}}{\partial \sigma^2}\frac{\partial \sigma^2}{\partial x_i}
   + \frac{\partial \mathcal{L}}{\partial \mu}\frac{\partial \mu}{\partial x_i} \\
  &= (\nabla y_i \gamma_i)\frac{1}{\sigma}
   + \left(-\frac{1}{2\sigma^2}\sum_{j=1}^m \nabla y_j \gamma_j \hat{x}_j\right)\frac{2(x_i - \mu)}{m}
   + \left(-\frac{1}{\sigma}\sum_{j=1}^m \nabla y_j \gamma_j\right)\frac{1}{m} \\
  &= \frac{\nabla y_i \gamma_i}{\sigma}
   - \frac{1}{m\sigma}\left(\sum_{j=1}^{m}\nabla y_j \gamma_j + \hat{x}_i \sum_{j=1}^{m}\nabla y_j \gamma_j \hat{x}_j\right)
  \end{aligned}
  $$

**3. 与 Lecture 08 重排形式的等价性**：将 $\hat{x}_i = (x_i - \mu)/\sigma$ 与 $\hat{x}_j = (x_j - \mu)/\sigma$ 代入上式并按 $\sum_j \nabla y_j \gamma_j$ 和 $\sum_j \nabla y_j \gamma_j x_j$ 重新分组，即可得到 [Lecture 08 · Transformer 加速](../lec08-transformer-acc/) 中的 $(\alpha_i, \beta_i)$ 形式；而 HW4 的 `ker_ln_bw_dinp` 直接在寄存器内算出 `x_hat` 与 `dy_gamma` 后对括号内两项执行并发 `blockReduce`，数值完全等价且逻辑更直接。

{% enddetails %}

#### 核函数一：`ker_ln_bw_dinp`（特征维 `float4` 并发归约）

```cuda
template <typename T>
__global__ void ker_ln_bw_dinp(T *inp_grad, const T *out_grad, const T *inp,
                               const T *gamma, const T *vars, const T *means,
                               int hidden_dim);
```

每个 Block 处理一行（`blockIdx.x`），每个线程以 `float4` 向量化方式完成四步流水线：

1. **Step 1**：利用 `reinterpret_cast<const float4 *>` 加载 `out_grad` 与 `gamma`，计算 $\nabla y_i \gamma_i$ 并暂存到寄存器 `float4 dy_gamma`。
2. **Step 2**：利用 `reinterpret_cast<const float4 *>` 加载 `inp`，结合前向保存的 `means[blockIdx.x]` 与 `rsqrtf(vars[blockIdx.x])`，计算 $\hat{x}_i = (x_i - \mu) \cdot \text{inv\_std}$ 并暂存到寄存器 `float4 x_hat`。
3. **Step 3**：在线程局部累加 `l_sum[0] += sum4(dy_gamma)` 与 `l_sum[1] += sum4(dy_gamma * x_hat)`，随后调用单次 `blockReduce<ReduceType::kSum, 2>(l_sum)`，由线程 0 存入 `__shared__ float s_sum[2]` 并 `__syncthreads()` 广播。
4. **Step 4**：复用寄存器中的 `dy_gamma` 与 `x_hat`（无需二次访问全局显存！），套用公式计算每个分量的最终梯度：
   $$
   \nabla x_i = \left(\text{dy\_gamma}_i - \frac{s_0 + \hat{x}_i \cdot s_1}{m}\right) \cdot \frac{1}{\sigma}
   $$
   通过 `reinterpret_cast<float4 *>(inp_grad)` 向量化写回。

#### 核函数二：`ker_ln_bw_dgamma_dbetta`（Cooperative Groups 二维分块 + `shfl_down` 归约）

```cuda
template <typename T>
__global__ void ker_ln_bw_dgamma_dbetta(T *gamma_grad, T *betta_grad,
                                        const T *out_grad, const T *inp,
                                        const T *means, const T *vars,
                                        int rows, int width);
```

纵向归约面临一个经典 GPU 访存矛盾：
- 为了让同一 Warp 的 32 个线程在读取 `out_grad[r, c]` 与 `inp[r, c]` 时实现**全局显存合并访存（Coalesced Access）**，`threadIdx.x` 必须映射到列方向（`width`），`threadIdx.y` 映射到行方向（`rows`）；
- 然而求和归约需要沿着**列相同、行不同**（即沿 `threadIdx.y` 方向）进行！同一列的线程分属不同的 Warp，无法直接互相 Shuffle。

LightSeq2 利用 **2D 线程块 + Shared Memory 局部转置 + Cooperative Groups `g.shfl_down()`** 优雅化解该矛盾：

```text
Block 维度: (TILE_DIM=32, TILE_DIM=32) 或 (32, block_y)
  ├── 阶段 A (Loop Over Rows):
  │     列号 col = blockIdx.x * TILE_DIM + threadIdx.x  ◀── 同 Warp 内 threadIdx.x 连续 → 100% 合并访存！
  │     每个线程沿行以步长 blockDim.y 累加局部 dgamma_sum, dbeta_sum
  │
  ├── 阶段 B (Shared Memory Tiled Transpose):
  │     写入共享内存: gamma_buffer[threadIdx.y][threadIdx.x] = dgamma_sum
  │                   betta_buffer[threadIdx.y][threadIdx.x] = dbeta_sum
  │     __syncthreads()
  │     转置读入寄存器: val_g = gamma_buffer[threadIdx.x][threadIdx.y]  ◀── 同一列的元素落入同一 Warp！
  │                    val_b = betta_buffer[threadIdx.x][threadIdx.y]
  │
  ├── 阶段 C (Warp Shuffle Reduction via Cooperative Groups):
  │     cg::thread_block b = cg::this_thread_block();
  │     cg::thread_block_tile<TILE_DIM> g = cg::tiled_partition<TILE_DIM>(b);
  │     for (int offset = TILE_DIM / 2; offset > 0; offset >>= 1) {
  │         val_g += g.shfl_down(val_g, offset);
  │         val_b += g.shfl_down(val_b, offset);
  │     }
  │
  └── 阶段 D (Write Back):
        if (threadIdx.x == 0 && write_col < width) {
            gamma_grad[write_col] = val_g;
            betta_grad[write_col] = val_b;
        }
```

<div class="intuition-box">
<div class="box-label">为什么用 g.shfl_down() 且共享内存要开 [TILE_DIM][TILE_DIM + 1]？</div>

1. **消除树形共享内存归约开销**：对照 [HW1 · CUDA 编程](../hw1-cuda/) 中使用共享内存逐轮折半并频繁 `__syncthreads()` 的归约方式，Cooperative Groups 的 `thread_block_tile::shfl_down()` 直接通过 Warp 内部寄存器交换总线完成 5 轮归约（偏移 `16 → 8 → 4 → 2 → 1`），**无需额外的共享内存读写与块级同步屏障**（参见 [NVIDIA Cooperative Groups 官方博客](https://developer.nvidia.com/blog/cooperative-groups/)）。
2. **消除共享内存 Bank 冲突**：在阶段 B 执行 `gamma_buffer[threadIdx.x][threadIdx.y]` 按列读取时，若共享内存声明为 `[32][32]`，同 Warp 内 32 个线程访问同一列的相邻行，地址间隔恰好为 `32 * 4 = 128` 字节，全部撞上同一个 Memory Bank，引发 **32-way Bank Conflict**！将第二维多填充 1 个元素声明为 `__shared__ float gamma_buffer[TILE_DIM][TILE_DIM + 1]`，相邻行地址偏移变为 33 个 Bank，彻底实现 **0 Bank Conflict**。

</div>

#### 编译、绑定与测试

```bash
nvcc -o minitorch/cuda_kernels/layernorm_kernel.so --shared src/layernorm_kernel.cu -Xcompiler -fPIC
```

- `minitorch/cuda_kernel_ops.py`：实现 `CudaKernelOps.layernorm_bw(out_grad: Tensor, inp: Tensor, gamma: Tensor, beta: Tensor, vars: Tensor, means: Tensor)`（具体参数表以起始代码为准），传入 `stream_1 = torch.cuda.current_stream().cuda_stream`。
- `minitorch/tensor_functions.py`：实现 `LayerNorm.backward(ctx: Context, out_grad: Tensor) -> Tuple[Tensor, Tensor, Tensor]`，解包 `ctx.saved_values` 并返回 `(inp_grad, gamma_grad, beta_grad)`。

```bash
python -m kernel_tests.test_layernorm_bw
```

验收标准：精度全过，平均加速比约 **3.7×**。

{% details 展开参考模式：ker_ln_bw_dinp 与 ker_ln_bw_dgamma_dbetta 核心代码 %}

**1. `ker_ln_bw_dinp`（特征维单次同步反向输入梯度核）**：

```cuda
template <typename T>
__global__ void ker_ln_bw_dinp(T *inp_grad, const T *out_grad, const T *inp,
                               const T *gamma, const T *vars, const T *means,
                               int hidden_dim) {
  // 假设 hidden_dim 已按 float4 计（即原始特征维 / 4）；若传入原始维度，请除以 4
  const int row = blockIdx.x;
  const float mean = (float)means[row];
  const float inv_std = rsqrtf((float)vars[row]); // 若 vars 存的已是 std 或 inv_std 请对应调整

  const float4 *out_grad_f4 = reinterpret_cast<const float4 *>(out_grad) + row * hidden_dim;
  const float4 *inp_f4 = reinterpret_cast<const float4 *>(inp) + row * hidden_dim;
  const float4 *gamma_f4 = reinterpret_cast<const float4 *>(gamma);
  float4 *inp_grad_f4 = reinterpret_cast<float4 *>(inp_grad) + row * hidden_dim;

  // 若每个线程仅处理 1 个 float4（即 blockDim.x >= hidden_dim），可直接驻留寄存器；
  // 若 blockDim.x < hidden_dim，可用循环先归约再循环写回。
  float l_sum[2] = {0.0f, 0.0f};
  for (int idx = threadIdx.x; idx < hidden_dim; idx += blockDim.x) {
    float4 dy = out_grad_f4[idx];
    float4 x = inp_f4[idx];
    float4 g = gamma_f4[idx];

    float4 dy_g = {dy.x * g.x, dy.y * g.y, dy.z * g.z, dy.w * g.w};
    float4 x_hat = {(x.x - mean) * inv_std, (x.y - mean) * inv_std,
                    (x.z - mean) * inv_std, (x.w - mean) * inv_std};

    l_sum[0] += dy_g.x + dy_g.y + dy_g.z + dy_g.w;
    l_sum[1] += dy_g.x * x_hat.x + dy_g.y * x_hat.y +
                dy_g.z * x_hat.z + dy_g.w * x_hat.w;
  }

  blockReduce<ReduceType::kSum, 2>(l_sum);

  __shared__ float s_sum[2];
  if (threadIdx.x == 0) {
    float inv_m = 1.0f / (float(hidden_dim) * 4.0f);
    s_sum[0] = l_sum[0] * inv_m;
    s_sum[1] = l_sum[1] * inv_m;
  }
  __syncthreads();

  for (int idx = threadIdx.x; idx < hidden_dim; idx += blockDim.x) {
    float4 dy = out_grad_f4[idx];
    float4 x = inp_f4[idx];
    float4 g = gamma_f4[idx];

    float4 dx;
    dx.x = (dy.x * g.x - s_sum[0] - (x.x - mean) * inv_std * s_sum[1]) * inv_std;
    dx.y = (dy.y * g.y - s_sum[0] - (x.y - mean) * inv_std * s_sum[1]) * inv_std;
    dx.z = (dy.z * g.z - s_sum[0] - (x.z - mean) * inv_std * s_sum[1]) * inv_std;
    dx.w = (dy.w * g.w - s_sum[0] - (x.w - mean) * inv_std * s_sum[1]) * inv_std;
    inp_grad_f4[idx] = dx;
  }
}
```

**2. `ker_ln_bw_dgamma_dbetta`（Cooperative Groups 分块转置 + `shfl_down` 核）**：

```cuda
template <typename T>
__global__ void ker_ln_bw_dgamma_dbetta(T *gamma_grad, T *betta_grad,
                                        const T *out_grad, const T *inp,
                                        const T *means, const T *vars,
                                        int rows, int width) {
  __shared__ float betta_buffer[TILE_DIM][TILE_DIM + 1];
  __shared__ float gamma_buffer[TILE_DIM][TILE_DIM + 1];

  cg::thread_block b = cg::this_thread_block();
  cg::thread_block_tile<TILE_DIM> g = cg::tiled_partition<TILE_DIM>(b);

  int idx = blockDim.x * blockIdx.x + threadIdx.x;
  int offset = threadIdx.y * width + idx;
  int y_stride = width * TILE_DIM;

  // Step 1: 沿行方向累加当前列的局部梯度
  float dgamma_sum = 0.0f;
  float dbetta_sum = 0.0f;
  if (idx < width) {
    for (int r = threadIdx.y; r < rows; r += TILE_DIM) {
      float dy = (float)out_grad[offset];
      float x = (float)inp[offset];
      float x_hat = (x - (float)means[r]) * rsqrtf((float)vars[r]);
      dbetta_sum += dy;
      dgamma_sum += dy * x_hat;
      offset += y_stride;
    }
  }

  // Step 2: 写入共享内存（+1 Padding 消除转置读 Bank 冲突）
  betta_buffer[threadIdx.y][threadIdx.x] = dbetta_sum;
  gamma_buffer[threadIdx.y][threadIdx.x] = dgamma_sum;
  __syncthreads();

  // Step 3: 转置加载到同 Warp 寄存器，并用 g.shfl_down 沿原 y 方向归约
  float s1 = betta_buffer[threadIdx.x][threadIdx.y];
  float s2 = gamma_buffer[threadIdx.x][threadIdx.y];
  __syncthreads();

  for (int i = 1; i < TILE_DIM; i <<= 1) {
    s1 += g.shfl_down(s1, i);
    s2 += g.shfl_down(s2, i);
  }

  // Step 4: Warp 的 lane 0 写回对应列位置（注意转置后列索引对应 threadIdx.y！）
  int pos = blockIdx.x * TILE_DIM + threadIdx.y;
  if (threadIdx.x == 0 && pos < width) {
    betta_grad[pos] = (T)s1;
    gamma_grad[pos] = (T)s2;
  }
}
```

> **最易踩坑点**：注意 Step 4 的写回列号是 `pos = blockIdx.x * TILE_DIM + threadIdx.y`，而不是 `+ threadIdx.x`！因为 Step 3 已经将共享内存按 `[threadIdx.x][threadIdx.y]` 转置：此时每个 Warp（固定 `threadIdx.y`）汇总的是原第 `threadIdx.y` 列在 32 个行桶上的部分和，归约完成后结果落在 `threadIdx.x == 0` 线程中。

{% enddetails %}

---

## 4. Problem 3：Transformer 端到端集成与阿姆达尔定律分析（20 分）

### 4.1 在 `minitorch/modules_transfomer.py` 中接入融合算子

完成 Problem 1 与 Problem 2 的单测后，在 `minitorch/modules_transfomer.py` 中依据 `self.use_fused_kernel` 开关，替换以下三个核心模块里的 Softmax 与 LayerNorm 调用：

| 模块类 | 需替换的算子位置 | 未融合路径（`use_fused_kernel=False`） | 融合路径（`use_fused_kernel=True`） |
| :--- | :--- | :--- | :--- |
| **`MultiHeadAttention`** | 注意力权重归一化 | `softmax(scores + mask, dim=3)` | `scores.attn_softmax(mask)`（或 `Attn_Softmax.apply(scores, mask)`，注意掩码不再提前相加以免叠加两次！） |
| **`TransformerLayer`** | 注意力子层与前馈子层的 LayerNorm（`ln_1` / `ln_2`） | `LayerNorm1d(...)`（基于基础张量原语拼装） | 调用融合 `layernorm(x, weight, bias)`（或 `LayerNorm.apply` / 内部根据 `use_fused_kernel` 分发） |
| **`DecoderLM`** | 输出头前的最终 LayerNorm（`ln_f` / `lm_head` 前） | 基础 `LayerNorm1d` | 透传 `use_fused_kernel` 至各层 `TransformerLayer` 及最终 LayerNorm |

<div class="intuition-box">
<div class="box-label">接入必查项 · 严防注意力掩码“双重叠加”</div>

在未融合的 `MultiHeadAttention` 中，常见写法是先算 `scores = scores + mask` 再调 `softmax(scores, dim=3)`。切换到融合核 `attn_softmax(scores, mask)` 时，**掩码加法已经融合在 `ker_attn_softmax` 内部**！若保留了外部的 `scores + mask` 再传入 `mask`，虽然填充位 `-1e9 + -1e9` 仍是极大负数，但在使用 `causal_mask` 叠加 `padding_mask` 或半精度下极易溢出或行为异常；务必确认传入 `attn_softmax` 的 `mask` 与核函数预期形状（如 `[batch_size, 1, 1, seq_len]` 或 `[batch_size, seq_len]`）精确匹配。

</div>

### 4.2 端到端训练基准对比命令

使用机器翻译训练脚本分别跑完 1 个 Epoch，记录两次运行的端到端耗时：

```bash
# 基线：禁用融合核（未融合 MiniTorch 原语）
python -m project.run_machine_translation --use-fused-kernel False

# 加速版：启用手写融合 Softmax 与 LayerNorm CUDA 核
python -m project.run_machine_translation --use-fused-kernel True
```

验收标准：
- 两次训练的 Loss 下降曲线与最终验证指标在浮点舍入误差内保持一致；
- 启用融合核后单 Epoch 训练总耗时平均提速约 **1.1×**。

### 4.3 阿姆达尔定律（Amdahl's Law）定量拆解：为何 15.8× 单核提速只带来 1.1× 整网提速？

许多初次手写底层核函数的工程师看到单算子提速 5.5×～15.8×、整网却只有 ~1.1× 时会怀疑是不是哪里没生效。直接用**阿姆达尔定律**算一笔账，答案一目了然：

<div class="formula-card">
<div class="box-label">阿姆达尔定律（Amdahl's Law）整网加速上界</div>

若被优化算子（Softmax + LayerNorm 前反向）在原始单步训练总耗时中占比为 $p$，其综合平均加速比为 $s$，则端到端整体加速比为：

$$
S_{\text{total}} = \frac{1}{(1 - p) + \dfrac{p}{s}}
$$

代入 HW4 的典型实测比例：在 MiniTorch Transformer 训练中，Softmax 与 LayerNorm 合计约占总步时的 $p \approx 10\% \sim 12\%$（其余 $88\% \sim 90\%$ 消耗在 QKV/Output/FFN/LM-Head 矩阵乘法 GEMM、逐元素激活、Python 自动微分图构建及 Host-Device 拷贝上）。即使将 Softmax 与 LayerNorm 的综合加速比推至 $s \approx 8\times$：

$$
S_{\text{total}} = \frac{1}{(1 - 0.11) + \dfrac{0.11}{8}} = \frac{1}{0.89 + 0.01375} \approx 1.106\times
$$

即便将其加速到无穷快（$s \to \infty$，耗时归零），整网加速比的理论天花板也仅为 $\frac{1}{1 - 0.11} \approx 1.12\times$。

</div>

这正是真实 LLM 系统工程的第一个重要拐点：
1. **单卡算子优化阶段（HW1 / HW4 / Lecture 08）**：先通过融合 Softmax、LayerNorm、Bias-GELU-Dropout、CrossEntropy 把全部 Memory-Bound 小算子的带宽与核启动碎片压扁，让 GPU 计算时间重新聚焦到高算术强度的 GEMM（Tensor Core）上；
2. **多卡与显存扩展阶段（HW5 / Lecture 12–15）**：当单卡算子接近硬件极限、模型参数量 $\Phi$ 继续放大至 7B–70B 时，瓶颈随即转移至单卡显存容量上限（混合精度 Adam 仅静态参数、梯度与优化器状态即占用 $16\Phi$ 字节）与跨卡通信。

借助下方交互式显存账本，观察脱离 MiniTorch 教学模型进入真实 7B–70B 训练后，静态显存如何迅速越过单卡 80 GB 边界，以及为何下一步必须迈入 [HW5 · 分布式训练与微调](../hw5-distributed/) 与 [Lecture 15 · ZeRO 显存优化](../lec15-zero/)：

<div class="interactive-widget" data-widget="llmsys-zero-mem"></div>

- **动手实验 1**：将参数量设为 `7B`、`ZeRO Stage = 0 (DDP)`，查看静态显存总计（`112.0 GB`），感受即使单卡内核再快，80 GB H100 也无法在不分片的情况下放下混合精度 Adam 状态。
- **动手实验 2**：将参数量拉升至 `70B`、`N_d = 64`，对比 `ZeRO-1 → ZeRO-2 → ZeRO-3` 单卡显存的逐级下降与每步集合通信量从 `2.0Φ` 增至 `3.0Φ` 的权衡。

---

## 5. 提交清单与高频避坑排错手册

### 5.1 Canvas 提交规范

提交前务必完成以下两项准备：
1. **终端对比截图**：清晰截屏展示 `--use-fused-kernel False` 与 `--use-fused-kernel True` 各跑完 1 个 Epoch 的运行时间对比，一并按 Canvas 要求提交。
2. **干净打包仓库**：退回到包含 `llmsys_hw4` 文件夹的**父级目录**，运行官方指定命令打包（自动排除 `.venv`、`.git` 等隐藏文件与目录）：

```bash
zip -r llmsys_hw4.zip llmsys_hw4 -x '*/.*'
```

### 5.2 HW4 高频 Bug 诊断速查表

| 故障现象 | 根因定位 | 修复方案 |
| :--- | :--- | :--- |
| `AttributeError` 或修改融合路径毫无效果 | 误将 HW3 整个 `modules_transfomer.py` 覆盖，抹掉了 `use_fused_kernel` 逻辑；或改完 `.cu` 未重编译 `.so` | 只增量迁移 HW3 函数；每次改 `.cu` 后重跑对应 `nvcc ... --shared ... -Xcompiler -fPIC` |
| `KeyError` 或反向梯度缺失/减半 | `minitorch/autodiff.py` 的 `backpropagate()` 未在循环外将所有 `unique_id` 梯度初始化为 `0.0` | 在 `for` 循环外预先构建默认值为 `0.0` 的梯度字典再执行 `+=` 累加 |
| Softmax 前向在 `mask_future=True` 或长序列下数值漂移 | `ker_attn_softmax` 中 `BlockLoad` 与 `BlockStore` 的模板模式不一致，或 `col_id` 计算公式与加载模式错配 | 统一使用 `BLOCK_LOAD_VECTORIZE` / `BLOCK_STORE_VECTORIZE` 并核对 `col_id = threadIdx.x * ele_per_thread + i` |
| Softmax 反向在非 4 倍数行数报 `illegal memory access` | `launch_attn_softmax_bw` 启动的末尾 Block 中存在 `batch_idx >= rows` 的多余 Warp 未做越界拦截 | 向 `ker_attn_softmax_bw` 传入 `rows` 并在核函数最开头加上 `if (batch_idx >= rows) return;` |
| LayerNorm 前向输出全 `NaN` 或放大 $\sigma$ 倍 | 1. 传给 `ker_layer_norm` 的 `hidden_size` 是 `float` 个数还是 `float4` 个数未对齐；2. `vars` 存方差还是标准差倒数在前反向之间不统一 | 明确约定 `vars[row]` 存储内容（如 $\sigma^2 + \epsilon$），前向写与反向读统一套用 `rsqrtf(vars[row])` |
| LayerNorm 反向 `gamma_grad` / `betta_grad` 数值错位或归零 | `ker_ln_bw_dgamma_dbetta` 转置后写回索引误写成 `blockIdx.x * TILE_DIM + threadIdx.x`；或共享内存缺少转置前的 `__syncthreads()` | 写回前确保两次屏障完整，且 `if (threadIdx.x == 0)` 分支写回列号为 `blockIdx.x * TILE_DIM + threadIdx.y` |
| `ctypes` 调用随机段错误或同步错乱 | 未向启动器传入 `torch.cuda.current_stream().cuda_stream`，或 `argtypes` 中把 `cudaStream_t` 错配为 32 位 `c_int`（在 64 位系统截断指针） | `argtypes` 中流参数严格声明为 `ctypes.c_void_p`，指针参数传入 `contiguous()` 后的连续内存 |
| LayerNorm `float4` 核在特定隐藏维崩溃 | `hidden_dim` 不是 4 的倍数或张量内存首地址未 16 字节对齐（非连续切片张量） | Python 绑定层先调用 `.contiguous()` 确保基址对齐；确认测试输入满足 `hidden_dim % 4 == 0` |
| 整网融合模式 Loss 发散而单测全过 | `MultiHeadAttention` 中外部已执行 `scores + mask`，又把 `mask` 传给 `attn_softmax(scores, mask)` 造成重复叠加或形状错位 | 核对融合分支下只由 `attn_softmax` 内部执行一次掩码叠加，并确保 `mask` 维度与 `launch_attn_softmax` 一致 |

<div class="takeaway">

**HW4 核心工程 takeaway**

1. **融合的本质是消灭 HBM 往返**：Softmax 与 LayerNorm 均属低算术强度归约算子，把中间结果锁死在寄存器和 Shared Memory 中，单核即可收获 **3.7×～15.8×** 加速。
2. **算法与硬件协同设计**：二阶矩重写（$\sigma = \sqrt{\mu(x^2) - \mu(x)^2 + \epsilon}$）与反向并发归约直接砍半同步屏障；`float4` 128-bit 向量化、编译期模板展开与 Cooperative Groups `shfl_down` 共同榨干 SM 带宽与寄存器吞吐。
3. **用阿姆达尔定律指导优化优先级**：整网 1.1× 的实测结果直观验证了「优化占比 11% 的算子无法突破 1.12× 整网天花板」——系统优化必须始终由性能剖析（Profiling）驱动，瞄准主路径大头（GEMM、通信与显存墙）。

</div>

---

## 6. 工程自测题（点击展开解析）

{% details 自测题 1：为什么 Softmax 反向核 `ker_attn_softmax_bw` 只需传入前向输出 `soft_outp` 与上游梯度 `out_grad`，而完全不需要 `attn_mask` 和原始输入 `inp`？ %}

由 Softmax VJP 闭式 $\nabla x_j = y_j (\nabla y_j - \sum_i \nabla y_i y_i)$ 可知，梯度公式中仅出现前向概率 $y_i = \text{softmax}(\mathbf{x})_i$ 与上游梯度 $\nabla y_i$，原始 logits $x_i$ 与缩放最大值 $m_q$ 已完全吸收在 $y_i$ 中。同时，所有在前向被 Padding Mask 或 Future Mask 遮挡的位置均满足 $y_k = 0$，既不向点积和 $\sum_i \nabla y_i y_i$ 贡献任何非零值，又保证自身回传梯度 $\nabla x_k = 0 \cdot (\nabla y_k - s) = 0$。省去 `inp` 与 `mask` 不仅节省了 `ctx.save_for_backward` 的显存开销，也减少了反向核的全局显存读流量。

{% enddetails %}

{% details 自测题 2：在 `ker_layer_norm` 中，如果把 `reinterpret_cast<const float4 *>` 换成普通逐元素 `float` 循环，逻辑完全正确，为什么实测加速比会明显跌落？ %}

LayerNorm 是典型的 **Memory-Bound** 算子，瓶颈在指令发射与 HBM/L2 访存吞吐而非 FP32 算术单元。
- 使用普通 `float` 加载时，每读 4 个浮点数需要发射 4 条 32-bit `LDG.E` 指令与 4 次地址计算；
- 使用 `float4` 时，编译器生成单条 128-bit 向量访存指令 `LDG.E.128`（写回为 `STG.E.128`），在 1 个 Warp（32 线程）内单条指令即可搬运 $32 \times 16 = 512$ 字节（4 条完整缓存行），访存指令数降为 $1/4$，显著降低 Warp 调度停顿并更充分地打满显存总线带宽。

{% enddetails %}

{% details 自测题 3：为什么 `ker_ln_bw_dgamma_dbetta` 不能像 `ker_ln_bw_dinp` 那样直接让每个 Block 负责一行并用 `atomicAdd` 累加到全局 `gamma_grad`？ %}

若让每个 Block 负责一行（共 $N$ 个 Block）再对长度为 $m$ 的全局 `gamma_grad` / `betta_grad` 执行 `atomicAdd`，当 $N$ 较大（如 `batch_size * seq_len = 4096`）时，4096 个 Block 会在同一时刻疯狂争抢同一批 $m$ 个全局显存地址的原子锁，导致 L2 原子单元严重串行化排队，性能退化一个数量级；同时浮点 `atomicAdd` 执行顺序不确定，还会引入非确定性舍入误差。而二维分块 + 共享内存转置 + `g.shfl_down` 方案在无原子争抢的前提下同时保证了全局显存 100% 合并读与无 Bank 冲突归约，写回全局显存每列仅发生 1 次普通写事务。

{% enddetails %}

{% details 自测题 4：在 `ker_ln_bw_dgamma_dbetta` 中，既然已经用 `g.shfl_down()` 完成了无共享内存归约，为什么核函数开头仍然声明了共享内存 `betta_buffer` 与 `gamma_buffer`？ %}

两个组件解决的是**不同维度上的硬件约束**：
1. **共享内存 `betta_buffer` / `gamma_buffer` 用于跨 Warp 局部转置**：为了实现全局显存的合并读取，每个 Warp 的 32 个线程读取的是**同一行、不同列**的数据；要沿同一列（跨越不同 `threadIdx.y`，即跨越不同 Warp）求和，必须先通过共享内存完成一次块内 $32 \times 32$ 矩阵转置，把原本分散在不同 Warp 的同一列数据聚集到**同一个 Warp** 的 32 个线程寄存器中。
2. **`g.shfl_down()` 用于转置后的 Warp 内归约**：一旦同一列的 32 个部分和进入同一个 Warp，就不再需要再借助共享内存做 5 轮树形折半读写与 `__syncthreads()`，直接用 `g.shfl_down()` 在寄存器总线内 5 步完成归约即可。

{% enddetails %}
