<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 非 GEMM 算子融合</div>
    <p>将 Embedding、Criterion、Bias+Dropout+Residual 与跨层 Cross-Attention 合并，削减 3–5 μs 核启动开销与 HBM 往返流量。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · 代数重写与归约同步优化</div>
    <p>通过二阶矩重写与梯度项重排，将 LayerNorm 前反向同步减半；基于 C++ 模板按序列长度动态定制 Softmax 线程布局。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · 混合精度更新与显存复用</div>
    <p>以连续 Workspace 实现单核 FP16 存储 / FP32 计算参数更新；静态分析反向生命周期，给出自注意力最小显存界。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · HARS 分层自回归解码</div>
    <p>以并行分组极值召回（Retrieve）加小规模精排（Re-rank）替代 $k \times V$ 全局排序，将推理 GEMM 占比推升至 87%。</p>
  </div>
</div>

本讲以 **LightSeq**（NAACL 2021）与 **LightSeq2**（SC 2022）为主线，拆解单卡可容纳中等规模模型（`< GPU memory`）在 GPU 上的 Transformer 训练与推理全栈优化。前序 CUDA 存储层次与分块优化见 [Lecture 03 · GPU 性能加速](../lec03-gpu-acceleration/)，自回归解码基础见 [Lecture 07 · 生成与投机解码](../lec07-decoding/)，配套融合算子手写实验见 [Assignment 4 · Transformer 融合核](../hw4-transformer-cuda/)。

---

## 一、Transformer 加速问题与主流库全景

### 1. 通用架构地位与训练成本瓶颈

Transformer 已成为跨模态任务的统一骨干架构，广泛覆盖：

- **语言模型**：BERT、T5、GPT-3 / GPT-4；
- **视觉-语言对齐**：CLIP（Natural Language Supervision for Vision）；
- **图像分类**：Vision Transformer（ViT）、Swin-Transformer；
- **语音识别**：wav2vec、HuBERT；
- **文生图生成**：Stable Diffusion。

模型规模的膨胀带来高昂的算力与能源代价：训练一次 **GPT-3** 的碳足迹相当于一辆汽车持续行驶 **146 年**（146 Car Years $\text{CO}_2$）。在标准 Encoder-Decoder 结构下（如中译英机器翻译任务，输入经 Token Embedding 查表后通过多层 `MHA + FFN` 编码，解码端自回归输出经 `Softmax` 预测下一词元），一次数据并行训练迭代由四个阶段串联而成：

```text
Data Shards ──▶ Model Replicas (Samples)
  ──▶ [1] Forward (前向传播)
  ──▶ [2] Backward (反向传播计算梯度)
  ──▶ [3] Gradients Synchronization (多卡梯度同步聚合)
  ──▶ [4] Update Parameters (优化器参数更新)
```

在多卡分布式并行之前（详见 [Lecture 12 · 分布式数据并行 DDP](../lec12-data-parallel/) 与 [Lecture 15 · ZeRO 显存优化](../lec15-zero/)），单卡计算效率是整个训练与推理系统的吞吐底座。本讲重点讨论当完整模型可放入单块 GPU 显存时的核心加速技术，主要参考三项工业级系统工作：

- **LightSeq**：*LightSeq: A High Performance Inference Library for Transformers*（Wang et al., NAACL 2021）；
- **LightSeq2**：*LightSeq2: Accelerated Training for Transformer-based Models on GPUs*（Wang et al., SC 2022）；
- **TurboTransformers**：*An Efficient GPU Serving System For Transformer Models*（Fang et al., PPoPP 2021）。

### 2. 主流 Transformer 加速库能力对比

下表对比了四种代表性 GPU Transformer 加速库对完整架构、训练/推理阶段以及主流框架的支持情况（原 FasterTransformer 已演进为 TensorRT-LLM，仅面向推理场景）：

| 加速库 | 完整 Transformer | 训练（Training） | 推理（Inference） | PyTorch | TensorFlow |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TensorRT-LLM**（原 FasterTransformer） | ✔ | ✘ | ✔ | ✔ | ✔ |
| **TurboTransformers** | ✔ | ✘ | ✔ | ✔ | ? |
| **DeepSpeed** | ✔\* | ✔ | ✔ | ✔ | ✘ |
| **LightSeq / LightSeq2** | ✔ | ✔ | ✔ | ✔ | ✔ |

> 注：\* DeepSpeed 于 2022 年 10 月起实现了完整的 Transformer Kernel 支持。

### 3. LightSeq / LightSeq2 四维优化总览

Transformer 的核心矩阵乘法（GEMM）已由 NVIDIA **cuBLAS** 高度优化，逼近 Tensor Core 算力上限；真正的单卡性能瓶颈隐藏在大量细碎的非 GEMM 算子、归约同步屏障、混合精度拷贝以及峰值显存冗余中。LightSeq / LightSeq2 沿四条正交路径系统性消除这些开销：

| 优化维度 | 核心手段 | 消除的硬件瓶颈 |
| :--- | :--- | :--- |
| **计算图与算子融合** | 合并非 GEMM 逐元素/归约核；跨层批处理 Cross-Attention | Kernel Launch 延迟、中间张量 HBM 往返访存 |
| **依赖归约重写** | 数学恒等式改写 LayerNorm 前/反向；模板特化 Softmax 布局 | 串行归约导致的多重 `__syncthreads()` 线程同步 |
| **混合精度优化器** | 连续显存 Workspace、FP16 存储 + 寄存器 FP32 更新 | FP16/FP32 参数与梯度冗余拷贝、逐参数小核启动 |
| **动态显存复用** | 静态生命周期分析、反向传播槽位复用、推理跨层共享 | 峰值显存占用过高限制最大 Batch Size |

---

## 二、技术一：非 GEMM 算子融合（Kernel Fusion）

### 1. 硬件动机与定量收益

在 GPU 上启动并结束一个独立 CUDA 核函数（Kernel Launch & Teardown），即便算术工作量极小，也会产生约 **3–5 μs**（约 **4,000 个时钟周期**）的固定调度开销。更致命的是，两个独立核函数之间无法通过片上寄存器或 Shared Memory 传递数据，前一个核函数必须将中间结果写回高延迟的片外 HBM，后一个核函数再从 HBM 重新读取。

以最基础的三矩阵相加 $E = A + B + D$ 为例，对比未融合与融合实现：

| 实现方式 | 伪代码 | Kernel 启动次数 | 全局显存读取（Load） | 全局显存写入（Store） | 矩阵加法次数 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **未融合**（两次独立核） | `C = MatAdd(A, B); E = MatAdd(C, D);` | 2 | **4**（读 `A, B, C, D`） | **2**（写 `C, E`） | 2 |
| **融合**（单次自定义核） | `E = TriMatAdd(A, B, D);` | **1** | **3**（读 `A, B, D`） | **1**（写 `E`） | 2 |

{% details 展开推导：融合三矩阵加法的显存带宽与算术强度增益 %}

设每个矩阵包含 $M$ 个元素、每元素占 $b$ 字节（如 FP16 下 $b = 2$，FP32 下 $b = 4$）：

1. **总浮点运算量**：两次逐元素加法共 $2M\text{ FLOPs}$，融合前后不变。
2. **未融合总 HBM 访存量**：
   - 第一个核读 $A, B$ 并写 $C$：$3Mb$ 字节；
   - 第二个核读 $C, D$ 并写 $E$：$3Mb$ 字节；
   - 合计 $6Mb$ 字节，计算访存比（CGMA）为：
     $$
     \text{CGMA}_{\text{unfused}} = \frac{2M}{6Mb} = \frac{1}{3b}
     $$
3. **融合后总 HBM 访存量**：
   - 中间结果 $C = A + B$ 全程驻留在线程私有寄存器中，仅读 $A, B, D$ 并写回 $E$，合计 $4Mb$ 字节；
   - 计算访存比提升为：
     $$
     \text{CGMA}_{\text{fused}} = \frac{2M}{4Mb} = \frac{1}{2b}
     $$
4. **净收益**：在 Memory-Bound 区间下，总访存流量降低 $\frac{6 - 4}{6} = \mathbf{33.3\%}$，理论访存受限吞吐提升 $\frac{6}{4} = \mathbf{1.5\times}$，同时消除一次 3–5 μs 的 Kernel 启动开销。

{% enddetails %}

### 2. Transformer 计算图的算子分类与融合边界

将标准 Transformer 层（含 Self-Attention、FFN 与输出层 Criterion）展开为完整算子链，LightSeq2 将所有计算划分为三类核函数：**cuBLAS GEMM** 负责密集矩阵乘法，**Custom Reduce** 与 **Custom Elementwise** 负责将其间所有非 GEMM 细粒度操作融合打包：

| 模块 | 算子链步骤 | 执行核类型 |
| :--- | :--- | :--- |
| **输入层** | `Embedding`（查词表 + 缩放 + 位置编码 + Dropout） | Custom Elementwise |
| **Self-Attention** | `LayerNorm` | Custom Reduce |
| **Self-Attention** | $Q, K, V = Y \cdot (W_Q, W_K, W_V)$ | cuBLAS GEMM |
| **Self-Attention** | `Bias adding & Reshape Q, K, V` | Custom Elementwise |
| **Self-Attention** | $S = Q \cdot K^T / \sqrt{d_K}$ | cuBLAS GEMM |
| **Self-Attention** | `Softmax` | Custom Reduce |
| **Self-Attention** | `Dropout` | Custom Elementwise |
| **Self-Attention** | $Y = S \cdot V$ | cuBLAS GEMM |
| **Self-Attention** | `Reshape Y` | Custom Elementwise |
| **Self-Attention** | $Y = Y \cdot W_{\text{out}}$ | cuBLAS GEMM |
| **Self-Attention** | `Bias adding & Dropout & Residual` | Custom Elementwise |
| **FFN** | `LayerNorm` | Custom Reduce |
| **FFN** | $Y = Y \cdot W_1$ | cuBLAS GEMM |
| **FFN** | `Bias adding & ReLU & Dropout` | Custom Elementwise |
| **FFN** | $Y = Y \cdot W_2$ | cuBLAS GEMM |
| **FFN** | `Bias adding & Dropout & Residual` | Custom Elementwise |
| **Criterion（输出损失）** | $Y = Y \cdot W_{\text{emb}}$ | cuBLAS GEMM |
| **Criterion（输出损失）** | `Softmax` + `Cross Entropy` | Custom Reduce |

<div class="intuition-box">
<div class="box-label">系统边界原则 · 为什么不把 Elementwise 融进 cuBLAS GEMM？</div>

cuBLAS 闭源 GEMM 内部使用手工调优的 SASS 汇编与复杂的 Tensor Core 分块流水线（仅支持少量内置 Epilogue 如 Bias+ReLU）。将 GEMM 留给 cuBLAS、同时将任意相邻的非 GEMM 算子链完全融合为定制 CUDA Kernel，是工程复杂度与端到端性能的最佳平衡点。

</div>

### 3. 案例一：融合 Embedding 前向与反向算子

#### 前向算子（5 次核启动 → 1 次核启动）

标准 Transformer 嵌入层对词元索引 $w$ 与位置索引 $p$ 依次执行词表查表 $E_w$、常数缩放 $s$、位置编码查表 $P_p$、相加以及 Dropout：

<div class="formula-card">
<div class="box-label">融合 Embedding 前向与反向公式</div>

- **前向**：$y = \text{Dropout}(s \cdot E_w + P_p)$，记录二值掩码 $\text{Mask}$；由 **5 次** CUDA Kernel 启动合并为 **1 次**。
- **反向**：$\nabla E = \text{ReduceSum}(s \cdot \nabla y \odot \text{Mask})$，聚合同一词元在批次内多次出现的梯度；由 **3 次** CUDA Kernel 启动合并为 **1 次**。

</div>

以下为 LightSeq `embedding_kernels.cu` 中的前向核函数核心实现，重点观察四项 CUDA 工程细节：**`float4` 128-bit 向量化访存**、`curand_uniform4` 同步生成四个随机数、Padding 词元短路置零、以及可选的伪量化裁剪掩码合并：

```cuda
// 来源：bytedance/lightseq/csrc/kernels/cuda/embedding_kernels.cu
template <>
__global__ void lookup_scale_pos_dropout<float>(
    float *output, const int *input, const int *tokens_position,
    const float *embeddings, const float *pos_embeddings, const float *clip_max,
    uint8_t *dropout_mask, int seq_len, int embedding_dim, int padding_idx,
    float dropout_ratio, float emb_scale, int step, int seed) {
  int batch_id = blockIdx.x;
  int seq_id = blockIdx.y * blockDim.x + threadIdx.x;
  if (seq_id >= seq_len) return;

  int target_pos = batch_id * seq_len + seq_id;
  int start = target_pos * embedding_dim + threadIdx.y;
  int end = (target_pos + 1) * embedding_dim;
  int tid = input[target_pos];
  int token_pos_id = tokens_position[target_pos];

  // 1. 强转为 float4 / uint32_t，以 128-bit 单事务合并访存（embedding_dim 已除以 4）
  float4 *output4 = reinterpret_cast<float4 *>(output);
  const float4 *embeddings4 = reinterpret_cast<const float4 *>(embeddings);
  const float4 *pos_embeddings4 = reinterpret_cast<const float4 *>(pos_embeddings);
  uint32_t *dropout_mask4 = reinterpret_cast<uint32_t *>(dropout_mask);

  // Padding 词元无需计算 Dropout Mask，直接写零返回
  if (tid == padding_idx) {
    float4 zero4 = {0.f, 0.f, 0.f, 0.f};
    for (uint i = start; i < end; i += blockDim.y) {
      output4[i] = zero4;
    }
    return;
  }

  const float dropout_scale = 1.f / (1.f - dropout_ratio);
  float clip_max_val;
  if (clip_max) clip_max_val = clip_max[0];
  curandStatePhilox4_32_10_t state;

  for (uint i = start; i < end; i += blockDim.y) {
    // 2. 生成 4 路均匀随机数并构造 Dropout Mask
    curand_init(seed, i, 0, &state);
    float4 rand4 = curand_uniform4(&state);
    uint8_t m[4];
    m[0] = (uint8_t)(rand4.x > dropout_ratio);
    m[1] = (uint8_t)(rand4.y > dropout_ratio);
    m[2] = (uint8_t)(rand4.z > dropout_ratio);
    m[3] = (uint8_t)(rand4.w > dropout_ratio);

    // 3. 词嵌入与位置嵌入查表（step 仅在自回归推理时非零）
    int offset = i - target_pos * embedding_dim;
    float4 e4 = embeddings4[tid * embedding_dim + offset];
    float4 pe4 = pos_embeddings4[(token_pos_id + step) * embedding_dim + offset];
    float4 res4;

    // 4. 计算 Dropout 缩放系数并融合 Scale + PosAdd + Dropout
    float scale_mask[4];
    scale_mask[0] = dropout_scale * m[0];
    scale_mask[1] = dropout_scale * m[1];
    scale_mask[2] = dropout_scale * m[2];
    scale_mask[3] = dropout_scale * m[3];

    uint8_t clip_mask[4];
    if (clip_max) {
      e4.x = fake_quantize(e4.x, clip_max_val, clip_mask[0], 2);
      e4.y = fake_quantize(e4.y, clip_max_val, clip_mask[1], 2);
      e4.z = fake_quantize(e4.z, clip_max_val, clip_mask[2], 2);
      e4.w = fake_quantize(e4.w, clip_max_val, clip_mask[3], 2);
    }

    res4.x = (emb_scale * e4.x + pe4.x) * scale_mask[0];
    res4.y = (emb_scale * e4.y + pe4.y) * scale_mask[1];
    res4.z = (emb_scale * e4.z + pe4.z) * scale_mask[2];
    res4.w = (emb_scale * e4.w + pe4.w) * scale_mask[3];

    output4[i] = res4;
    uint32_t *m4 = reinterpret_cast<uint32_t *>(m);
    if (clip_max) {
      m4[0] = m4[0] | reinterpret_cast<uint32_t *>(clip_mask)[0];
    }
    dropout_mask4[i] = m4[0];
  }
}
```

#### 反向算子（3 次核启动 → 1 次核启动）

反向传播需要在同一核函数内依次完成：读取前向保存的 `dropout_mask` 与上游梯度 `grad_output`、乘以 `emb_scale` 与 Inverted Dropout 缩放系数 `1 / (1 - dropout_ratio)`、用 `atomicAdd` 将同一词元在批次不同位置产生的梯度归约累加至词表梯度矩阵 `grad_embeddings`，以及使用线程块内 `__shared__` 变量聚合可选的量化裁剪阈值梯度 `grad_clip_max`：

```cuda
// 来源：bytedance/lightseq/csrc/kernels/cuda/embedding_kernels.cu
template <>
__global__ void d_lookup_scale_pos_dropout<float>(
    float *grad_embeddings, float *grad_clip_max, const float *grad_output,
    const int *input, const uint8_t *dropout_mask, int seq_len,
    int embedding_dim, int padding_idx, float dropout_ratio, float emb_scale) {
  int batch_id = blockIdx.x;
  int seq_id = blockIdx.y * blockDim.x + threadIdx.x;
  if (seq_id >= seq_len) return;

  int target_pos = batch_id * seq_len + seq_id;
  int start = target_pos * embedding_dim + threadIdx.y;
  int end = (target_pos + 1) * embedding_dim;
  int tid = input[target_pos];
  if (tid == padding_idx) return;

  const float scale = 1.f / (1.f - dropout_ratio);
  const float4 *grad_output4 = reinterpret_cast<const float4 *>(grad_output);
  const uint32_t *dropout_mask4 = reinterpret_cast<const uint32_t *>(dropout_mask);
  float thread_cmax_grad = 0;
  float temp_cmax_grad = 0;

  for (uint i = start; i < end; i += blockDim.y) {
    // 1. 向量化读取上游梯度与压缩 Mask，同时应用 Dropout Mask 与 Scale
    float4 go4 = grad_output4[i];
    uint32_t m4 = dropout_mask4[i];
    uint8_t *m4_ptr = reinterpret_cast<uint8_t *>(&m4);
    float4 res4;
    res4.x = emb_scale * go4.x * (m4_ptr[0] & 1) * scale;
    res4.y = emb_scale * go4.y * (m4_ptr[1] & 1) * scale;
    res4.z = emb_scale * go4.z * (m4_ptr[2] & 1) * scale;
    res4.w = emb_scale * go4.w * (m4_ptr[3] & 1) * scale;

    // 2. 梯度裁剪反向（可选量化训练路径）
    int offset = i - target_pos * embedding_dim;
    int idx = (tid * (embedding_dim) + offset) << 2;
    clip_bwd(res4.x, temp_cmax_grad, res4.x, m4_ptr[0], 2);
    thread_cmax_grad += temp_cmax_grad;
    clip_bwd(res4.y, temp_cmax_grad, res4.y, m4_ptr[1], 2);
    thread_cmax_grad += temp_cmax_grad;
    clip_bwd(res4.z, temp_cmax_grad, res4.z, m4_ptr[2], 2);
    thread_cmax_grad += temp_cmax_grad;
    clip_bwd(res4.w, temp_cmax_grad, res4.w, m4_ptr[3], 2);
    thread_cmax_grad += temp_cmax_grad;

    // 3. 原子加归约（Reduce Sum）同一词元在批次中多次出现的梯度
    atomicAdd(grad_embeddings + idx, res4.x);
    atomicAdd(grad_embeddings + idx + 1, res4.y);
    atomicAdd(grad_embeddings + idx + 2, res4.z);
    atomicAdd(grad_embeddings + idx + 3, res4.w);
  }

  // 4. 块内共享内存两级归约，减少对全局显存 grad_clip_max[0] 的原子竞争
  if (grad_clip_max) {
    __shared__ float block_cmax_grad;
    if (threadIdx.x == 0 && threadIdx.y == 0) block_cmax_grad = 0;
    __syncthreads();
    if (thread_cmax_grad != 0) atomicAdd(&block_cmax_grad, thread_cmax_grad);
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0 && block_cmax_grad != 0) {
      atomicAdd(&grad_clip_max[0], block_cmax_grad);
    }
  }
}
```

### 4. 案例二：融合 Criterion（标签平滑交叉熵）算子

在大词表序列模型（词表大小 $V$ 常达 $3 \times 10^4 \sim 10^5$）的末端，若将 `Softmax` 与 `Cross-Entropy` 拆为独立算子，仅单个批次的词表概率张量 `[B, L, V]` 就会带来巨额 HBM 读写。设平滑系数 $0 < \alpha < 1$，真实词元索引为 $k$，one-hot 向量为 $y$，则标签平滑（Label Smoothing）目标分布、预测概率与交叉熵损失定义为：

<div class="formula-card">
<div class="box-label">Label-Smoothed Cross-Entropy 前向与融合反向</div>

$$
p = (1 - \alpha) y + \frac{\alpha}{V} \cdot \mathbf{1}, \qquad q = \text{Softmax}(h), \qquad \mathcal{L} = -\sum_{i=1}^{V} p_i \log(q_i)
$$

通过代数化简 Softmax 雅可比矩阵，损失对未归一化 logits 向量 $h$ 的梯度退化为极简的**纯逐元素减法**：

$$
\nabla h = g = q - p, \quad \text{即} \quad \nabla h_i = \begin{cases} q_i - 1 + \alpha - \dfrac{\alpha}{V}, & i = k \text{（真实词元）} \\ q_i - \dfrac{\alpha}{V}, & i \neq k \end{cases}
$$

</div>

{% details 展开推导：Label-Smoothed Cross-Entropy 反向梯度 $\nabla h = q - p$ 的完整代数步骤 %}

1. **Softmax 雅可比矩阵**：由 $q_i = \dfrac{e^{h_i}}{\sum_m e^{h_m}}$，对其求偏导得：
   $$
   \frac{\partial q_j}{\partial h_i} = \begin{cases} q_i (1 - q_i), & j = i \\ -q_j q_i, & j \neq i \end{cases}
   $$
   两边同除以 $q_j$，得到极其整洁的比率形式：
   $$
   \frac{1}{q_j}\frac{\partial q_j}{\partial h_i} = \delta_{ij} - q_i
   $$
   其中 $\delta_{ij}$ 为 Kronecker 符号（$j=i$ 时为 $1$，否则为 $0$）。

2. **情形 A：当 $i = k$（真实词元索引）时**：
   将损失按 $j \neq k$ 与 $j = k$ 拆开求导：
   $$
   \begin{aligned}
   \nabla h_k = \frac{\partial \mathcal{L}}{\partial h_k}
   &= -\frac{\alpha}{V}\sum_{j \neq k}\frac{1}{q_j}\frac{\partial q_j}{\partial h_k} - \left(1 - \alpha + \frac{\alpha}{V}\right)\frac{1}{q_k}\frac{\partial q_k}{\partial h_k} \\
   &= -\frac{\alpha}{V}\sum_{j \neq k}(-q_k) - \left(1 - \alpha + \frac{\alpha}{V}\right)(1 - q_k) \\
   &= \frac{\alpha}{V}(V - 1)q_k - \left(1 - \alpha + \frac{\alpha}{V}\right) + \left(1 - \alpha + \frac{\alpha}{V}\right)q_k \\
   &= \left[\alpha - \frac{\alpha}{V} + 1 - \alpha + \frac{\alpha}{V}\right] q_k - \left(1 - \alpha + \frac{\alpha}{V}\right) \\
   &= q_k - 1 + \alpha - \frac{\alpha}{V} = q_k - p_k
   \end{aligned}
   $$

3. **情形 B：当 $i \neq k$（非真实词元）时**：
   将求和拆分为 $j \notin \{k, i\}$、$j = i$、$j = k$ 三项：
   $$
   \begin{aligned}
   \nabla h_i = \frac{\partial \mathcal{L}}{\partial h_i}
   &= -\frac{\alpha}{V}\sum_{j \neq k, j \neq i}\frac{1}{q_j}\frac{\partial q_j}{\partial h_i}
      - \frac{\alpha}{V}\frac{1}{q_i}\frac{\partial q_i}{\partial h_i}
      - \left(1 - \alpha + \frac{\alpha}{V}\right)\frac{1}{q_k}\frac{\partial q_k}{\partial h_i} \\
   &= -\frac{\alpha}{V}(V - 2)(-q_i) - \frac{\alpha}{V}(1 - q_i) - \left(1 - \alpha + \frac{\alpha}{V}\right)(-q_i) \\
   &= \left[\alpha - \frac{2\alpha}{V} + \frac{\alpha}{V} + 1 - \alpha + \frac{\alpha}{V}\right] q_i - \frac{\alpha}{V} \\
   &= q_i - \frac{\alpha}{V} = q_i - p_i
   \end{aligned}
   $$

4. **统一结论与融合工程价值**：综合两种情形，$\nabla h = q - p$ 对任意分布 $p$（满足 $\sum_j p_j = 1$）恒成立。因此，前向只需融合 **Softmax + Log + 内积** 直接输出标量 $\mathcal{L}$（并可就地保留 $q$ 或直接计算梯度），反向无需再执行任何 Softmax 归约，彻底降维为一次 **O(1) 同步、纯逐元素减法**的核函数。

{% enddetails %}

### 5. 案例三：跨层批处理交叉注意力（Layer-Batched Cross Attention）

在 Encoder-Decoder 架构的解码器中，第 $1, 2, \dots, L$ 层 Decoder 的 Cross-Attention 子层都需要对**完全相同的 Encoder 最终输出张量** $x$ 乘以各自的 $K/V$ 投影权重 $W_1, W_2, \dots, W_L$：

```text
原始实现（L 次小 GEMM，重复读取 x 共 L 次）：
  x ──▶ x · W_1 ──▶ Decoder Layer 1
  x ──▶ x · W_2 ──▶ Decoder Layer 2
  ...
  x ──▶ x · W_L ──▶ Decoder Layer L

LightSeq2（Layer-Batched One Big GEMM，仅读取 x 一次）：
  x ──▶ x · [W_1, W_2, ..., W_L] ──▶ Split ──▶ (y_1, y_2, ..., y_L) 分发至各 Decoder Layer
```

将 $L$ 个权重矩阵拼接为大矩阵 $[W_1, \dots, W_L]$ 执行 **One Big GEMM**：
1. **消除冗余访存**：输入激活 $x$ 从全局显存中仅需读取 1 次（减少 $L - 1$ 次 HBM 读取）；
2. **提升 GEMM 计算效率**：更大的输出通道维度 $N$ 显著提高 cuBLAS 分块矩阵乘的算术强度与 SM 占用率，避免小矩阵下的波次尾部效应（Wave Quantization）。

---

## 三、技术二：代数重写降低线程同步开销

归约（Reduction）是 LayerNorm 与 Softmax 的共同核心。当一个归约量依赖另一个归约量的结果时，CUDA 线程块内部必须插入多次 `__syncthreads()` 同步屏障，并反复读取输入张量。LightSeq2 通过**数学恒等式重写**消除归约之间的数据依赖，使多个归约能在单次遍历与单次同步中并行完成。

### 1. LayerNorm 前向：二阶矩重写消除第二次同步

LayerNorm 对隐藏维向量 $x \in \mathbb{R}^N$ 执行零均值、单位方差缩放与仿射变换：

$$
y_i = w_i \frac{x_i - \mu(x)}{\sigma(x)} + b_i
$$

- **原始计算路径（2 次线程同步）**：先归约均值 $\mu(x) = \frac{1}{N}\sum_i x_i$（**同步 1**），再以 $\mu(x)$ 为输入归约标准差 $\sigma(x) = \sqrt{\frac{1}{N}\sum_i (x_i - \mu(x))^2}$（**同步 2**）。两次归约存在严格的先后依赖。
- **代数重写路径（1 次线程同步）**：利用方差展开恒等式：

<div class="formula-card">
<div class="box-label">LayerNorm 前向方差重写（2 次同步 → 1 次同步）</div>

$$
\sigma(x) = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\bigl(x_i - \mu(x)\bigr)^2} = \sqrt{\mu(x^2) - \mu(x)^2}
$$

- **并行归约**：在单次遍历中同时累加 $\sum x_i$ 与 $\sum x_i^2$，打包进**唯一一次**线程块归约同步同时产出 $\mu(x)$ 与 $\mu(x^2)$；
- **混合精度规范**：输入/输出张量以 **FP16 存储**（节省带宽），均值与二阶矩归约严格在 **FP32 下计算**（防止平方和溢出或精度损失）。

</div>

{% details 展开推导：方差恒等式验证与数值稳定性工程注记 %}

**1. 代数验证**：
$$
\begin{aligned}
\frac{1}{N}\sum_{i=1}^{N}\bigl(x_i - \mu(x)\bigr)^2
&= \frac{1}{N}\sum_{i=1}^{N}\bigl(x_i^2 - 2 x_i \mu(x) + \mu(x)^2\bigr) \\
&= \frac{1}{N}\sum_{i=1}^{N} x_i^2 - 2\mu(x)\left(\frac{1}{N}\sum_{i=1}^{N} x_i\right) + \mu(x)^2 \\
&= \mu(x^2) - 2\mu(x)^2 + \mu(x)^2 = \mu(x^2) - \mu(x)^2
\end{aligned}
$$
实际实现中通常在根号内加极小常数 $\epsilon$（如 $10^{-5}$ 或 $10^{-6}$）：$\sigma(x) = \sqrt{\mu(x^2) - \mu(x)^2 + \epsilon}$。

**2. 数值稳定性注记**：公式 $\mu(x^2) - \mu(x)^2$ 在 $\mu(x) \gg \sigma(x)$ 且使用低精度浮点时会发生**灾难性相消**（Catastrophic Cancellation），甚至因舍入误差出现微小的负方差。这正是 LightSeq2 明确规定 **Calculation: FP32, Storage: FP16** 的根本原因；在极端大均值输入下，也可结合平移中心化或单遍 Welford 在线算法避免相消。

{% enddetails %}

### 2. LayerNorm 反向：消除 $\hat{x}_j$ 依赖的单次同步重排

设隐藏维度为 $m$，标准化后的中间量为 $\hat{x}_i = \frac{x_i - \mu(x)}{\sigma(x)}$，上游梯度为 $\nabla y$。标准链式法则给出的输入梯度包含两个依赖 $\hat{x}_j$ 的求和项：

$$
\nabla x_i = \frac{w_i \nabla y_i}{\sigma(x)} - \frac{1}{m \sigma(x)}\left(\sum_{j=1}^{m} \nabla y_j w_j + \hat{x}_i \sum_{j=1}^{m} \nabla y_j w_j \hat{x}_j\right)
$$

若直接实现，需先加载或重算 $\hat{x}_j$ 再做归约。将 $\hat{x}_i = \frac{x_i - \mu(x)}{\sigma(x)}$ 与 $\hat{x}_j = \frac{x_j - \mu(x)}{\sigma(x)}$ 代入并按与 $j$ 相关的归约项重新合并同类项，即可将两个归约解耦为仅依赖原始输入 $x$、权重 $w$ 和上游梯度 $\nabla y$ 的**并行内积**：

<div class="formula-card">
<div class="box-label">LayerNorm 反向重排公式（单次线程同步并行归约）</div>

$$
\nabla x_i = \frac{w_i \nabla y_i}{\sigma(x)} + \alpha_i \cdot \sum_{j=1}^{m} w_j \nabla y_j + \beta_i \cdot \sum_{j=1}^{m} w_j \nabla y_j x_j
$$

其中逐元素系数为：

$$
\alpha_i = \frac{\bigl[x_i - \mu(x)\bigr]\mu(x) - \sigma(x)^2}{m\,\sigma(x)^3}, \qquad \beta_i = \frac{\mu(x) - x_i}{m\,\sigma(x)^3}
$$

数据流清晰分为两步：**仅需 1 次线程同步**并行归约两个内积 $C_1 = \sum_j w_j \nabla y_j$ 与 $C_2 = \sum_j w_j \nabla y_j x_j$，随后通过一次纯逐元素算子结合前向保存的 $\mu(x), \sigma(x)$ 与原始 $x$ 直接算出 $\nabla x$。

</div>

{% details 展开推导：LayerNorm 反向传播从链式法则到重排系数的完整步骤（含原课件勘误） %}

**第一步：从前向公式推导标准梯度**

前向计算为：
$$
\mu = \frac{1}{m}\sum_{j=1}^{m} x_j, \qquad \sigma^2 = \frac{1}{m}\sum_{j=1}^{m}(x_j - \mu)^2, \qquad \hat{x}_j = \frac{x_j - \mu}{\sigma}, \qquad y_j = w_j \hat{x}_j + b_j
$$

由链式法则逐层反传：
1. 对 $\hat{x}_j$ 求导：$\dfrac{\partial \mathcal{L}}{\partial \hat{x}_j} = \nabla y_j w_j$。
2. 对方差 $\sigma^2$ 求导：
   $$
   \frac{\partial \mathcal{L}}{\partial \sigma^2} = \sum_{j=1}^{m} \frac{\partial \mathcal{L}}{\partial \hat{x}_j}\frac{\partial \hat{x}_j}{\partial \sigma^2} = -\frac{1}{2\sigma^3}\sum_{j=1}^{m} \nabla y_j w_j (x_j - \mu) = -\frac{1}{2\sigma^2}\sum_{j=1}^{m} \nabla y_j w_j \hat{x}_j
   $$
3. 对均值 $\mu$ 求导（注意 $\sigma^2$ 对 $\mu$ 的偏导为 $-\frac{2}{m}\sum_j(x_j - \mu) = 0$）：
   $$
   \frac{\partial \mathcal{L}}{\partial \mu} = \sum_{j=1}^{m} \frac{\partial \mathcal{L}}{\partial \hat{x}_j}\left(-\frac{1}{\sigma}\right) = -\frac{1}{\sigma}\sum_{j=1}^{m} \nabla y_j w_j
   $$
4. 汇总对 $x_i$ 的全导数：
   $$
   \begin{aligned}
   \nabla x_i
   &= \frac{\partial \mathcal{L}}{\partial \hat{x}_i}\frac{1}{\sigma} + \frac{\partial \mathcal{L}}{\partial \sigma^2}\frac{2(x_i - \mu)}{m} + \frac{\partial \mathcal{L}}{\partial \mu}\frac{1}{m} \\
   &= \frac{w_i \nabla y_i}{\sigma} - \frac{1}{m\sigma}\left(\sum_{j=1}^{m} \nabla y_j w_j + \hat{x}_i \sum_{j=1}^{m} \nabla y_j w_j \hat{x}_j\right)
   \end{aligned}
   $$

**第二步：代数重排以消除对 $\hat{x}_j$ 的依赖**

将 $\hat{x}_i = \dfrac{x_i - \mu}{\sigma}$ 与 $\hat{x}_j = \dfrac{x_j - \mu}{\sigma}$ 代入上式：
$$
\begin{aligned}
\nabla x_i
&= \frac{w_i \nabla y_i}{\sigma} - \frac{1}{m\sigma}\sum_j w_j \nabla y_j - \frac{x_i - \mu}{m\sigma^3}\sum_j w_j \nabla y_j (x_j - \mu) \\
&= \frac{w_i \nabla y_i}{\sigma} - \frac{\sigma^2}{m\sigma^3}\sum_j w_j \nabla y_j + \frac{(x_i - \mu)\mu}{m\sigma^3}\sum_j w_j \nabla y_j - \frac{x_i - \mu}{m\sigma^3}\sum_j w_j \nabla y_j x_j \\
&= \frac{w_i \nabla y_i}{\sigma} + \underbrace{\frac{(x_i - \mu)\mu - \sigma^2}{m\sigma^3}}_{\alpha_i}\sum_j w_j \nabla y_j + \underbrace{\frac{\mu - x_i}{m\sigma^3}}_{\beta_i}\sum_j w_j \nabla y_j x_j
\end{aligned}
$$

**工程勘误提示**：原课程第 22 页幻灯片将 $\alpha$ 排印为 $\frac{[x_i - \mu(x)]\mu(x) - \sigma(x)}{m\sigma(x)^3}$，分子遗漏了 $\sigma(x)$ 的平方。通过量纲检验即可立即发现：$[x_i - \mu]\mu$ 的量纲为 $[x]^2$，而 $\frac{1}{m\sigma} = \frac{\sigma^2}{m\sigma^3}$，因此分子第二项严格应为 $-\sigma(x)^2$。在 [Assignment 4 · Transformer 融合核](../hw4-transformer-cuda/) 中编写反向 CUDA 核时务必使用精确公式。

{% enddetails %}

### 3. Softmax 前向归约与形状自适应 CUDA 模板调度

自注意力中的 Softmax 沿 Key 维度对形状为 `[batch_size, nhead, from_len, to_len]` 的注意力分数矩阵做**逐行归一化**（Row-Wise Normalization）。为避免 $e^{x_i}$ 上溢为 `Inf`，标准实现采用数值稳定的 Safe Softmax：

$$
x^* = \max_j x_j, \qquad Z = \sum_i e^{x_i - x^*}, \qquad y_i = \frac{e^{x_i - x^*}}{Z}
$$

由于分母 $Z$ 依赖最大值 $x^*$，朴素 Safe Softmax 必须经历 **2 次线程同步**（先归约行最大值 `Max`，再归约偏移指数和 `Add & SumExp`，最后逐元素执行 `Exp & Divide`）。（注：后续 FlashAttention 通过维护动态缩放因子的 **Online Softmax** 将其进一步压缩为单遍归约，详见 [Lecture 19 · FlashAttention 1–4](../lec19-flashattention/)。）

在 LightSeq2 中，行长度 `to_len` 跨度极大，固定的线程块配置会导致严重硬件浪费（例如短序列下大量线程空转，或长序列下寄存器溢出）。因此，LightSeq2 根据输入张量形状，使用 **C++ 模板参数**在编译期展开最优的线程/Warp 映射策略：

- **短序列（`to_len <= 32`）**：单行长度不超过一个 Warp（32 线程）。直接将一整行映射到一个 Warp 的 0–31 号线程，**每线程处理 1 个元素**，归约全程使用 Warp Shuffle 指令完成，无需 Shared Memory 与块级同步。
- **中等序列（`32 < to_len <= 64`）**：仍由 1 个 Warp 负责一行，但**每线程处理 2 个元素**（`ele_per_thread = 2`），数据常驻线程寄存器，避免为跨越 32 线程边界而强行引入多 Warp 同步。
- **更长序列（`64 < to_len <= 1024`）**：按 2 的幂次逐级扩大 `block_dim`（64、128、256、512）与 `grid_dim.x`（16、32、64、128），保持每线程 2 元素与最高硬件占用率。

以下为 LightSeq `softmax_kernels.cu` 中的模板定义与启动分发代码：

```cuda
// 来源：bytedance/lightseq/csrc/kernels/cuda/softmax_kernels.cu
template <typename T, int block_dim, int ele_per_thread>
__global__ void ker_attn_softmax(T *inp, const T *attn_mask, int from_len,
                                 int to_len, bool mask_future);

template <typename T, int block_dim, int ele_per_thread>
__global__ void ker_attn_softmax_lt32(T *inp, const T *attn_mask, int from_len,
                                      int to_len, bool mask_future);

template <>
void launch_attn_softmax<float>(float *inp, const float *attn_mask,
                                int batch_size, int nhead, int from_len,
                                int to_len, bool mask_future,
                                cudaStream_t stream) {
  dim3 grid_dim(1, batch_size, nhead);
  if (to_len <= 32) {
    ker_attn_softmax_lt32<float, 32, 1><<<grid_dim, 32, 0, stream>>>(
        inp, attn_mask, from_len, to_len, mask_future);
  } else if (to_len <= 64) {
    ker_attn_softmax_lt32<float, 32, 2><<<grid_dim, 32, 0, stream>>>(
        inp, attn_mask, from_len, to_len, mask_future);
  } else if (to_len <= 128) {
    grid_dim.x = 16;
    ker_attn_softmax<float, 64, 2><<<grid_dim, 64, 0, stream>>>(
        inp, attn_mask, from_len, to_len, mask_future);
  } else if (to_len <= 256) {
    grid_dim.x = 32;
    ker_attn_softmax<float, 128, 2><<<grid_dim, 128, 0, stream>>>(
        inp, attn_mask, from_len, to_len, mask_future);
  } else if (to_len <= 512) {
    grid_dim.x = 64;
    ker_attn_softmax<float, 256, 2><<<grid_dim, 256, 0, stream>>>(
        inp, attn_mask, from_len, to_len, mask_future);
  } else if (to_len <= 1024) {
    grid_dim.x = 128;
    ker_attn_softmax<float, 512, 2><<<grid_dim, 512, 0, stream>>>(
        inp, attn_mask, from_len, to_len, mask_future);
  } else {
    throw std::runtime_error(
        "Sequence length greater than 512 is currently not supported");
  }
}
```

> 注：以上模板分发机制中，`block_dim` 与 `ele_per_thread` 作为编译期常量，使编译器（nvcc）能够完全展开线程内循环并将中间值严格绑定到寄存器中。

---

## 四、技术三：细粒度混合精度计算与连续空间优化器

### 1. 低精度硬件红利与精度底线

现代 GPU 原生支持半精度 **FP16**（以及 H100 上的 **FP8**），为 Transformer 训练带来三重硬件收益：
1. **显存占用减半**：模型权重与激活占用的显存大幅下降，可直接扩大 Batch Size 提升吞吐；
2. **有效访存翻倍**：在相同物理显存带宽（GB/s）下，单位时间从 HBM 搬运到 SM 的元素数量翻倍；
3. **峰值算力跃升**：借助 Tensor Core，FP16 矩阵乘理论峰值 FLOPS 最高可达 FP32 的 **8 倍**。

然而，并非训练链路的所有数据都可无脑降为低精度：
- **前向与反向计算**：可使用 FP16 或 FP8；
- **优化器参数更新（Optimizer / Trainer）**：必须使用 **FP32** 精度。因为学习率与梯度乘积往往处于 $10^{-5} \sim 10^{-7}$ 量级，若直接在 FP16 下与较大权重相加会发生**下溢抹零**（Swamping），导致训练停滞不收敛。

### 2. 传统 Apex 方案 vs LightSeq2 连续空间更新

NVIDIA **Apex** 提供了通用的自动混合精度（AMP），但针对大模型训练的细粒度显存与核启动仍存在显著冗余：

| 对比维度 | 传统方案（Original / Fairseq + Apex） | LightSeq2 加速优化器方案 |
| :--- | :--- | :--- |
| **张量显存布局** | 各层参数 $p_1, p_2, p_3$ 与梯度 $g_1, g_2, g_3$ 碎片化分散存储 | 所有参数 `link` 至一块**连续 Workspace**，所有梯度 `link` 至另一块连续 Workspace |
| **精度转换拷贝** | 每步需额外维护 FP32 主副本 $p'_i$ 与梯度副本 $g'_i$，执行 `FP16 → FP32` 与 `FP32 → FP16` 显式内存拷贝 | **零冗余拷贝**：存储精度为 FP16（虚线部分无独立冗余副本），在核函数寄存器内即时转为 **FP32 计算**后写回 |
| **Kernel 启动次数** | 对每个参数张量逐一启动优化器核函数（数百次小核启动） | 跨越连续空间，**仅需 1 次 CUDA Kernel 启动**完成全模型参数更新 |

```text
Original (Apex):
  [p1, p2, p3 (FP16)] ──(copy 16→32)──▶ [p'1, p'2, p'3 (FP32)] ──┐
                                                                  ├──▶ Update (FP32, 多次 Kernel) ──(copy 32→16)──▶ 更新回 p_i
  [g1, g2, g3 (FP16)] ──(copy 16→32)──▶ [g'1, g'2, g'3 (FP32)] ──┘

LightSeq2:
  [Continuous Workspace: p1 | p2 | p3 (FP16)] ──┐
                                                 ├──▶ 1 次融合 Kernel (寄存器内 FP32 计算, 显存 FP16 存储)
  [Continuous Workspace: g1 | g2 | g3 (FP16)] ──┘
```

借助下方的混合精度显存交互模拟器，可将 **ZeRO Stage** 调至 `0 (DDP)` 观察单卡标准混合精度 Adam 训练时，参数（`2Φ`）、梯度（`2Φ`）与 FP32 优化器状态（`12Φ`，含 FP32 主权重、一阶矩 $m$ 与二阶矩 $v$）的显存占比。拖动模型参数量 $\Phi$ 观察单卡 80 GB 显存边界，即可直观理解为何优化器状态与精度拷贝主导单卡显存，以及后续需要 [Lecture 15 · ZeRO 显存优化](../lec15-zero/) 进一步切分它们：

<div class="interactive-widget" data-widget="llmsys-zero-mem"></div>

---

## 五、技术四：动态显存复用（Memory Reuse）

标准深度学习框架（如 PyTorch）按算子执行顺序动态申请和缓存中间激活与梯度显存，容易在长序列与深层网络中产生高额峰值占用与显存碎片。由于 Transformer 计算图结构完全静态，LightSeq2 在执行前对每个中间张量做**生命周期分析**，一旦某张量不再被后续算子引用，立即将其显存槽位原址复用于后续张量。

### 1. Self-Attention 反向传播显存轨迹逐拍拆解

记批大小为 $B$、序列长度为 $L$、隐藏层维度为 $H$、注意力头数为 $N$（单头维度 $d_h = H / N$）。一个标准隐藏状态张量占 $BLH$ 元素，注意力分数矩阵占 $BL^2 N$ 元素。

下表完整追踪 Self-Attention 反向传播全部 10 个步骤的显存槽位分配与复用路径（4 个预分配连续缓冲槽位记为 `Slot 1`、`Slot 2`、`Slot 3` 各占 $BLH$，以及 `Slot 4` 占 $\max\{BL^2 N, 3BLH\}$）：

| 步骤 | 反向传播算子 | 新生成张量与大小 | 显存复用策略 |
| :---: | :--- | :--- | :--- |
| 1 | $\nabla Y = \nabla\text{Dropout}(\nabla\text{out})$ | $\nabla Y$（$BLH$） | 写入 `Slot 1`（原输入 $\nabla\text{out}$ 暂驻 `Slot 2`） |
| 2 | $\nabla Z = \nabla Y^T W_{\text{out}}$ | $\nabla Z$（$BLH$） | $\nabla\text{out}$ 此时不再参与主路径，**复用** `Slot 2` 存 $\nabla Z$（注：见下方残差注记） |
| 3 | $\nabla Y = \text{Reshape}(\nabla Z)$ | $\nabla Y$（$BLH$） | 旧 $\nabla Y$ 已失效，**复用** `Slot 1` 存新 $\nabla Y$ |
| 4 | $\nabla S = \nabla Y V^T,\; \nabla V = S^T \nabla Y$ | $\nabla V$（$BLH$），$\nabla S$（$BL^2 N$） | $\nabla V$ 写入 `Slot 3`，$\nabla S$ 写入 `Slot 4` |
| 5 | $\nabla S = \nabla\text{Dropout}(\nabla S)$ | $\nabla S$（$BL^2 N$） | `Slot 4` **原地复用**（In-place） |
| 6 | $\nabla S = \nabla\text{Softmax}(\nabla S)$ | $\nabla S$（$BL^2 N$） | `Slot 4` **原地复用** |
| 7 | $\nabla K = Q^T \nabla S,\; \nabla Q = \nabla S^T K$ | $\nabla K$（$BLH$），$\nabla Q$（$BLH$） | 旧 $\nabla Y$ 已释放，**复用** `Slot 1` 存 $\nabla K$、`Slot 2` 存 $\nabla Q$ |
| 8 | $\nabla\tilde{Q}, \nabla\tilde{K}, \nabla\tilde{V} = \text{Reshape}(\nabla Q, \nabla K, \nabla V)$ | 三者合计 **$3BLH$** | **峰值显存瓶颈**：$\nabla K, \nabla Q, \nabla V$ 占满 `Slot 1–3`；$\nabla S$ 已结束生命周期，**复用** `Slot 4` 存放重排后的 $\nabla\tilde{K}, \nabla\tilde{Q}, \nabla\tilde{V}$ |
| 9 | $\nabla Y = \nabla\tilde{Q}^T W_Q + \nabla\tilde{K}^T W_K + \nabla\tilde{V}^T W_V$ | $\nabla Y$（$BLH$） | 复用 `Slot 1` 存 $\nabla Y$，释放 `Slot 2–4` |
| 10 | $\nabla\text{in} = \nabla\text{LayerNorm}(\nabla Y) + \nabla\text{out}$ | $\nabla\text{in}$（$BLH$） | 复用 `Slot 1` 输出最终输入梯度 $\nabla\text{in}$ |

### 2. 最小显存分配下界与瓶颈拐点

综合步骤 4（需同时存活 $\nabla Y, \nabla V, \nabla S$）与步骤 8（需同时存活 $\nabla K, \nabla Q, \nabla V$ 与 $\nabla\tilde{K}, \nabla\tilde{Q}, \nabla\tilde{V}$），整个 Self-Attention 反向传播的最小静态显存池分配量由以下闭式决定：

<div class="formula-card">
<div class="box-label">Self-Attention 反向最小静态显存界</div>

$$
M_{\min} = \underbrace{BLH}_{\text{Slot 1}} + \underbrace{BLH}_{\text{Slot 2}} + \underbrace{BLH}_{\text{Slot 3}} + \underbrace{\max\!\left\{B L^2 N,\; 3 B L H\right\}}_{\text{Slot 4}} = 3 B L H + \max\!\left\{B L^2 N,\; 3 B L H\right\}
$$

</div>

{% details 展开分析：长度拐点推导与两处工程细节勘误 %}

1. **序列长度拐点推导**：
   比较 `Slot 4` 中两项的大小，代入 $H = N \cdot d_h$（$d_h$ 为单头维度）：
   $$
   B L^2 N > 3 B L H \iff L^2 N > 3 L N d_h \iff L > 3 d_h
   $$
   - **短序列区间（$L \le 3 d_h$）**：例如典型单头维度 $d_h = 64$ 时 $L \le 192$（或 $d_h = 128$ 时 $L \le 384$），峰值显存由步骤 8 的 QKV 梯度重排主导，$M_{\min} = 6 B L H$，呈线性增长。
   - **长序列区间（$L > 3 d_h$）**：峰值显存转为由注意力矩阵 $\nabla S$ 主导，$M_{\min} = 3 B L H + B L^2 N$，随序列长度 $L$ 呈**二次方膨胀**——这也正是后续 FlashAttention 放弃显式物化 $B \times N \times L \times L$ 矩阵的核心原因。

2. **两处严谨工程注记**：
   - **维度符号核对**：原课件第 30 页右侧红色注释曾误写为 `attentions: B × L^2 × H`，但该页底部最小显存分配公式精确写作 `max{BL^2 N, 3BLH}`，因为多头注意力分数矩阵维度是 `[B, N, L, L]`，元素数严格为 $B L^2 N$。
   - **残差梯度 $\nabla\text{out}$ 的保活**：步骤 10 执行残差相加 $\nabla\text{in} = \nabla\text{LayerNorm}(\nabla Y) + \nabla\text{out}$。若 $\nabla\text{out}$ 仅保存在上一层的输出梯度缓冲中（属于调用方外部张量），则本层内部工作池可在步骤 2 立即复用临时槽位；若不允许额外外部引用，则需将 $\nabla\text{out}$ 的只读指针保留至步骤 10 结束后再释放。

{% enddetails %}

---

## 六、训练加速实测分析（LightSeq2 Benchmarks）

LightSeq2 在机器翻译（Encoder-Decoder）、自回归语言模型（Decoder-only）、文本理解（Encoder-only）与视觉（ViT）四类典型任务上验证了加速与显存节省效果。

### 1. 机器翻译（WMT14 En-De）：1.4–3.5× 加速与分阶段拆解

**实验配置**：WMT14 英德翻译数据集，Transformer（6e6d / 12e12d / 24e24d），单机 8×V100 与 8×A100，基线为 Fairseq（PyTorch）与 Fairseq + Apex。

| 硬件平台 | 相对 Fairseq 加速比 | 关键观察 |
| :--- | :---: | :--- |
| **8× NVIDIA V100** | **1.4–2.8×** | Fairseq + Apex 仅提供约 1.1–1.3× 加速；LightSeq2 显著领先 |
| **8× NVIDIA A100** | **1.5–3.5×** | **A100 上的加速比高于 V100**，且模型越大加速比越高（24e24d 最高达 3.5×） |

#### 性能规律的硬件根因（Amdahl 定律视角）

1. **为何 A100 加速比反而高于 V100？** A100 具备更强的第三代 Tensor Core，使 GEMM 执行时间大幅压缩；在总步长中，原本被 GEMM 掩盖的非 GEMM 算子与 Kernel Launch 延迟占比显著抬升。LightSeq2 专门消除的正是这一部分瓶颈，因此在越强算力的 GPU 上收益反而越大。
2. **为何模型层数增加加速比上升，而 Batch Token Size 增大时加速比下降？**
   - 当 Batch Token Size 较小（如 512）时，单次 GEMM 矩阵规模小、耗时短，Kernel 启动与非 GEMM 访存占比极高，融合优化可获 **2.4–3.5×** 收益；
   - 当 Batch Token Size 增大至 4096–15000 时，GEMM 的 $O(M N K)$ 计算量相对非 GEMM 的 $O(MN)$ 访存量占比提高，端到端加速比回落至 **1.4–1.7×** 区间（仍保持显著净收益）。

#### GPU Timeline Profiling 与单算子加速拆解

在 NVIDIA Nsight / Profiler 时间轴对比中，同一训练步的端到端耗时从 **Fairseq 的 457 ms** 压缩至 **LightSeq2 的 214 ms**（端到端提速 **2.14×**），其中 `encoder fw`、`decoder fw`、`output projection`、`decoder bw`、`encoder bw` 与 `optimize` 六个区间的空隙与长尾均显著收敛。

WMT14 任务下的单算子与阶段拆解结果如下：

| 算子 / 模块 | LightSeq2 相对 Fairseq 加速比 | 对应优化技术 |
| :--- | :---: | :--- |
| **LayerNorm** | **4×** | 前向二阶矩单次同步 + 反向内积重排 |
| **Softmax** | **2.5–3.4×** | 形状自适应 C++ 模板 + Warp 级寄存器归约 |
| **Dropout** | **1.1–2.5×** | 与相邻 Bias / Residual / Activation 融合消去 HBM 往返 |
| **Trainer（优化器）** | **2.3×** | 连续显存 Workspace + 单核 FP32 计算/FP16 存储 |

- **阶段耗时变化**（柱状图实测对比）：Forward 由约 **48 ms** 降至 **13 ms**，Backward 由约 **71 ms** 降至 **37 ms**，Synchronize 由约 **3 ms** 降至 **2.5 ms**，Update 由约 **62 ms** 降至 **19 ms**。

#### 多机扩展性与显存节省

- **多机多卡扩展性**（1 至 5 个节点，每节点 8×A100，即 8 卡至 40 卡；以及 24e24d 至 60e60d 深层模型）：端到端加速比为 **1.12–1.41×**。随节点数从 $1\times 8$ 增至 $5\times 8$，跨节点梯度通信占比上升，单卡计算加速比按 Amdahl 定律温和收敛至约 1.14×。
- **训练显存节省**：在 40 分钟连续训练监控中，**Transformer Base** 显存占用从约 **17 GB** 降至 **10.5 GB**，**Transformer Large** 从约 **23 GB** 降至 **16.5 GB**，均稳定节省约 **6 GB** 显存。

### 2. 跨模型架构基准汇总（GPT-2 / BERT / ViT）

| 任务与数据集 | 模型架构 | 硬件配置 | 对比基线 | LightSeq2 加速比 | 核心差异与趋势 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **语言建模**（WikiText） | **GPT-2 Large**（Decoder-only） | 1 机 8×V100 / A100 | Hugging Face (PyTorch) | V100: **1.7–1.8×**<br>A100: **1.6–1.9×** | Batch Size 8 → 24 下加速比持续走高 |
| **复述识别**（MRPC） | **BERT-Base / Large**（Encoder-only） | 1 机 8×V100 | Hugging Face & DeepSpeed (Kernel Fusion) | 相对 DeepSpeed：**1.28–1.44×**<br>（相对 HF 约 **1.58–1.65×**） | DeepSpeed 未融合 Criterion / Embedding / Trainer，LightSeq2 三项全覆盖 |
| **图像分类**（CIFAR-10） | **ViT-Base / Large**（Patch Encoder） | 1 机 8×V100 | Hugging Face (PyTorch) | **1.2–1.7×** | Batch Size（16 → 256，即 Patch 数）增大，GEMM 占比提高，加速比下降 |

关于 BERT 上 **LightSeq2 领先 DeepSpeed（BERT-Base 1.44×、BERT-Large 1.28×）** 的根本原因，可由二者融合覆盖面直接看出：

| 加速库 | 融合 Criterion | 融合 Embedding | 融合 Trainer（优化器） |
| :--- | :---: | :---: | :---: |
| **DeepSpeed** | ✘ | ✘ | ✘ |
| **LightSeq2** | ✔ | ✔ | ✔ |

---

## 七、Transformer 高速推理与 HARS 分层自回归搜索

相比训练阶段，自回归推理具有截然不同的系统特征：
1. **无反向传播需求**：不需要缓存前向中间激活与梯度（等价于 `with torch.no_grad()`），**所有层可共享同一套临时张量显存池**；
2. **全面 FP16 计算**：主体计算优先采用半精度 FP16；
3. **向量化访存**：广泛使用 CUDA `float4` 与 `half2` 类型打包读写，充分打满 HBM 带宽；
4. **解码搜索成为新瓶颈**：每生成一个词元都要在庞大词表上执行 Beam Search 候选筛选。

### 1. Beam Search 的计算与排序瓶颈

Beam Search 试图近似求解最优输出序列 $\arg\max_Y P(Y \mid X)$：从空集 $S$ 出发，每步保留当前得分最高的 $k$ 条部分序列（Beam Size = $k$），各自执行一次前向解码展开全部 $V$ 个词表候选，再从 $k \times V$ 条扩展序列中选出新的 Top-$k$。典型框架实现如下：

```python
# 1. 计算下一词元对数概率，形状：[batch_size, beam_size, vocab_size]
log_token_prob = tf.nn.log_softmax(logit)
log_seq_prob += log_token_prob
log_seq_prob = tf.reshape(log_seq_prob, [-1, beam_size * vocab_size])

# 2. 对每条样本的 beam_size * vocab_size 个候选做 Top-K 排序
topk_log_probs, topk_indices = tf.nn.top_k(log_seq_prob, k=K)

# 3. 依据胜出 beam 编号重排刷新解码器 KV Cache
refresh_cache(cache, topk_indices)
```

每解码一步需要执行两项高成本操作：对词表做 `Softmax` 计算条件概率，以及对 **$k \times V$ 个元素执行全局 Top-$k$ 排序**。当词表大小 $V$ 达到数万至十万级时，通用排序算法在 GPU 上同步密集、分支分化严重，成为低延迟推理的主要瓶颈。

### 2. HARS：分层自回归搜索（Hierarchical Auto-Regressive Search）

LightSeq 提出 **HARS**（分层自回归搜索），核心思想是将昂贵的全局排序转化为 **「粗召回（Retrieve）+ 精排序（Re-rank）」** 两阶段流水线，把串行排序转化为 GPU 极度擅长的并行归约与并行过滤：

<div class="formula-card">
<div class="box-label">HARS 两阶段算法流程（Beam Size = $k$，词表大小 = $V$）</div>

**阶段一：Retrieve（并行粗召回）**
1. **分组**：在每个 beam 内，将 $V$ 个 logits 划分为 $k$ 个互不相交的子组 $G_1, G_2, \dots, G_k$；
2. **组内求最大值**：并行计算每个子组的最大值 $m_i = \max_{x \in G_i} x$（共 $k$ 个极大值）；
3. **求粗略第 $k$ 大阈值**：对每个 beam，计算所有组最大值的最小值作为**粗略 Top-$k$ 阈值**（Rough Top-$k$th Logit）：
   $$
   \mathcal{R} = \min_{1 \le i \le k} m_i
   $$
4. **并行过滤写回**：选出该 beam 内所有不小于阈值 $\mathcal{R}$ 的候选 logits（$x \ge \mathcal{R}$），写入紧凑的 GPU 候选缓冲池。

**阶段二：Re-rank（小规模精排序）**
5. 仅对过滤后残存的极少量候选 logits 执行排序，直接提取精确全局 Top-$k$。

</div>

{% details 展开证明：为什么 HARS 剪枝对精确 Top-k 是 100% 数学无损的？ %}

**定理（鸽巢原理无损剪枝）**：在任一 beam 的 $V$ 个候选值中，无论将其任意划分为 $k$ 个互不相交的非空子组 $G_1, \dots, G_k$，定义 $m_i = \max_{x \in G_i} x$ 与 $\mathcal{R} = \min_{1 \le i \le k} m_i$，则该 beam 的真实第 $k$ 大元素 $x_{(k)}$ 必满足 $x_{(k)} \ge \mathcal{R}$。

**证明**：
1. 对每一个组 $i \in \{1, \dots, k\}$，由 $\mathcal{R}$ 的定义有 $m_i \ge \mathcal{R}$；
2. 因为 $G_1, \dots, G_k$ 两两互斥，每个组中取到最大值 $m_i$ 的位置互不相同；
3. 因此，该 beam 内**至少存在 $k$ 个不同位置的元素**，其取值均大于或等于 $\mathcal{R}$；
4. 这意味着任意严格小于 $\mathcal{R}$ 的元素，其前方至少已有 $k$ 个大于等于 $\mathcal{R}$ 的更优候选，绝无可能进入本 beam 的 Top-$k$，从而更不可能进入全部 $k$ 个 beam 合并后的全局 Top-$k$！

**结论**：保留所有 $x \ge \mathcal{R}$ 的候选元素（若仅做严格大于 `>` 则会漏掉恰好等于 $\mathcal{R}$ 的边界值，如后文示例中的 `4` 与 `7` 均被保留），能在保证 **精确 Top-$k$ 零误差** 的前提下，剪除绝大部分低分长尾词元。在实际语言模型的长尾 logit 分布下，每步保留的候选数通常仅为 $O(k)$ 量级，排序规模缩小上千倍。

{% enddetails %}

### 3. HARS 完整手算演练（$k = 2,\; V = 8$）

给定 Beam Size $k = 2$、词表大小 $V = 8$ 时的 16 个原始 logits（2 行 × 8 列）：

| Beam | idx 0 | idx 1 | idx 2 | idx 3 | idx 4 | idx 5 | idx 6 | idx 7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Beam-0** | 2 | 4 | 2 | 4 | 3 | 5 | 1 | 2 |
| **Beam-1** | 1 | 3 | 7 | 4 | 1 | 5 | 8 | 6 |

- **传统直接排序**：需将全部 16 个元素排为 `[1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 7, 8]` 后取前 2 个。
- **HARS 分步执行**：
  1. **分为 $k = 2$ 组**：
     - Beam-0：组 A（位置 `{0, 1, 4, 6}`）= `{2, 4, 3, 1}`；组 B（位置 `{2, 3, 5, 7}`）= `{2, 4, 5, 2}`。
     - Beam-1：组 A（位置 `{0, 3, 4, 6}`）= `{1, 4, 1, 8}`；组 B（位置 `{1, 2, 5, 7}`）= `{3, 7, 5, 6}`。
  2. **并行求每组最大值 $m_i$**：
     - Beam-0：$m_A = \mathbf{4},\; m_B = \mathbf{5}$。
     - Beam-1：$m_A = \mathbf{8},\; m_B = \mathbf{7}$。
  3. **求每个 Beam 的阈值 $\mathcal{R} = \min(m_A, m_B)$**：
     - Beam-0：$\mathcal{R}_0 = \min(4, 5) = \mathbf{4}$。
     - Beam-1：$\mathcal{R}_1 = \min(8, 7) = \mathbf{7}$。
  4. **按阈值过滤（保留 $\ge \mathcal{R}$ 的候选）**：
     - Beam-0 选出 `{4, 4, 5}`（位置 1, 3, 5）；
     - Beam-1 选出 `{7, 8}`（位置 2, 6）。
  5. **精排（Re-rank）**：仅对 **5 个候选** `[4, 4, 5, 7, 8]` 排序（工作量由 16 降至 5），即得精确 Top-2 为 `{8, 7}`。

### 4. 推理 GPU 占用率重构与端到端加速

融合算子、消除精度转换以及 HARS 解码共同彻底改写了推理阶段的 GPU Kernel 时间分布：

| 原始推理基线 Kernel 占比 | 占比 | LightSeq 推理 Kernel 占比 | 占比 |
| :--- | :---: | :--- | :---: |
| **Cast（数据类型转换）** | **39.7%** | **GEMM（核心矩阵乘）** | **87.0%** |
| **Others（细碎辅助核）** | **30.1%** | **Cache Refreshing（KV 重排）** | **6.4%** |
| **GEMM（核心矩阵乘）** | **24.5%** | **Layer Normalization** | **3.6%** |
| **Top-k（Beam 排序）** | **3.2%** | **HARS（分层搜索）** | **2.9%** |
| **Element-wise Sum** | **2.5%** | **Others** | **0.1%** |

<div class="intuition-box">
<div class="box-label">核心洞察 · 把 GPU 算力还给矩阵乘法</div>

优化前，近 **75.5%** 的 GPU 时间被浪费在类型转换（Cast 39.7%）与零散非计算核（Others 30.1%）上，核心 GEMM 仅占 24.5%。经过 LightSeq 优化后，GEMM 占比跃升至 **87.0%**，杂项核压缩至仅 **0.1%**，标志着系统已逼近硬件理论吞吐天花板。

</div>

在端到端推理基准测试中（对比 TensorFlow、PyTorch 与 FasterTransformer）：
- **机器翻译推理**：最高获得 **14× 加速**；当批大小增大至 `(32, 32)`、`(64, 32)`、`(128, 32)`、`(128, 64)` 等大 Batch 场景时，LightSeq 全面超越 FasterTransformer（小 Batch `(1, 32)` / `(1, 64)` 下 FasterTransformer 约 15–16×，大 Batch 下 LightSeq 优势显著扩大）。
- **GPT-2 推理**：最高获得 **6× 加速**，在 `(1, 32)` 至 `(128, 32)` 的绝大多数配置下均领先 FasterTransformer 与 TensorFlow。

---

## 八、LightSeq 软件架构、工程集成与广义加速版图

### 1. 四层分层架构

LightSeq 采用自底向上的模块化分层设计，同时暴露内部定制接口与高层开箱即用 API（开源地址：`https://github.com/bytedance/lightseq`）：

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  LightSeq Model Zoo (Public APIs)                                       │
│    Transformer  |  BERT  |  ViT  |  GPT2  |  Model Translator  | ...    │
├─────────────────────────────────────────────────────────────────────────┤
│  Python API (Public APIs)                                               │
│    Encoder  |  Decoder  |  Softmax  |  Embedding  |  Trainer  | ...     │
├─────────────────────────────────────────────────────────────────────────┤
│  C++ Operator (Internal APIs)                                           │
│    Encoder  |  Decoder  |  Softmax  |  Embedding  |  Trainer  | ...     │
├─────────────────────────────────────────────────────────────────────────┤
│  CUDA Kernel Layer                                                      │
│    LightSeq2 Kernels (Softmax FW/BW, Dropout BW, ...) + 3rd Party       │
│                                                         (cuBLAS, CUB)   │
└─────────────────────────────────────────────────────────────────────────┘
```

### 2. 无缝集成代码示例

#### 场景 A：三步替换 HuggingFace BERT 编码器层

```python
# Step 1: 导入 LightSeq 训练层
from lightseq.training import LSTransformerEncoderLayer

# Step 2: 定义配置并实例化 LightSeq2 编码器层
config = LSTransformerEncoderLayer.get_config(
    model="bert-base",
    max_batch_tokens=4096,
    max_seq_len=512,
    fp16=True,
    local_rank=0,
)
ls_layer = LSTransformerEncoderLayer(config)

# Step 3: 直接替换 HuggingFace 模型中的第 0 层
bert_model.layer[0] = ls_layer
```

#### 场景 B：Fairseq 与 DeepSpeed 联合训练

LightSeq 完整加速了 Fairseq 中的 Transformer Embedding / Encoder / Decoder、Adam 优化器与 Cross-Entropy 损失，且完全兼容 Fairseq 的 KV Cache / Reorder 机制以及 Apex 和 DeepSpeed：

```bash
# 方式 1：使用 lightseq-train 直接替换 Fairseq 组件（统一加 ls_ 前缀）
lightseq-train DATA_SET \
    --task translation \
    --arch ls_transformer_wmt_en_de_big_t2t \
    --optimizer ls_adam \
    --criterion ls_label_smoothed_cross_entropy \
    --OTHER_PARAMS

# 方式 2：与 DeepSpeed 组合运行（注意 --user-dir 为标准双短横线）
deepspeed ds_fairseq.py DATA_SET \
    --user-dir fs_modules \
    --deepspeed_config deepspeed_config.json \
    --task translation \
    --arch ls_transformer_wmt_en_de_big_t2t \
    --optimizer ls_adam \
    --criterion ls_label_smoothed_cross_entropy \
    --OTHER_PARAMS
```

### 3. 广义 Transformer 加速范式与下节衔接

除本讲聚焦的底层 GPU 核函数与显存系统优化外，Transformer 加速还包括三条互补的技术路线：

| 加速路线 | 代表方法 | 核心机制 |
| :--- | :--- | :--- |
| **替代模型结构** | Linformer、Reformer | 以低秩投影或局部敏感哈希将注意力从 $O(L^2)$ 降至近似线性 |
| **高效训练策略** | Shallow-to-Deep、Layer Dropout | 训练初期仅训练浅层或随机跳过网络层，减少前期有效计算量 |
| **高效计算与硬件协同** | LAMB 优化器、模型量化（Quantization）、专用硬件优化 | 支撑超大 Batch 收敛、压缩权重/激活位宽（详见 [L16 · 模型量化基础](../lec16-quantization1/)） |

- **下节延伸阅读**：当模型或数据规模突破单卡边界时，需要结合多卡并行系统。推荐预习 *PyTorch Distributed: Experiences on Accelerating Data Parallel Training* 与 *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel*，对应后续 [Lecture 12 · 分布式数据并行 DDP](../lec12-data-parallel/) 与 [Lecture 15 · ZeRO 显存优化](../lec15-zero/)。

---

## 九、全讲总结与课后工程自测

<div class="takeaway">

**Transformer GPU 加速四维速查卡**

1. **融合一切非 GEMM 算子**：保留 cuBLAS 执行密集矩阵乘，将 Embedding（5→1 核前向、3→1 核反向）、Criterion（反向简化为纯逐元素 $q - p$）、Bias/Dropout/Residual 及跨层 Cross-Attention 合并，消除 3–5 μs 启动开销与 HBM 中间写回。
2. **代数重写削减同步屏障**：LayerNorm 前向用 $\sqrt{\mu(x^2) - \mu(x)^2}$ 将 2 次同步减为 1 次（FP16 存储 + FP32 计算），反向通过重排并行归约 $\sum w_j \nabla y_j$ 与 $\sum w_j \nabla y_j x_j$；Softmax 借助 C++ 模板按 `to_len` 动态特化 Warp 与每线程元素数。
3. **混合精度更新与静态显存复用**：将模型参数与梯度各自链接至连续 Workspace，单次核启动在寄存器内以 FP32 更新并回写 FP16；自注意力反向传播通过槽位复用将最小工作显存收敛至 $3BLH + \max\{BL^2 N, 3BLH\}$，训练稳定节省约 6 GB 显存。
4. **HARS 加速大词表解码**：通过「分组极大值 → 取最小组极值作阈值 $\mathcal{R}$ → 过滤 $x \ge \mathcal{R}$ → 小规模精排」将全局排序转化为并行归约与过滤，实现精确 Top-$k$ 无损剪枝，将推理 GEMM 占比从 24.5% 推升至 87.0%。

</div>

{% details 自测题 1：为什么 LightSeq2 在 A100 上的机器翻译训练加速比（1.5–3.5×）反而高于 V100（1.4–2.8×）？ %}

设单步训练总时间为 $T = T_{\text{GEMM}} + T_{\text{non-GEMM}}$。假设 LightSeq2 主要将非 GEMM 耗时（含 Kernel Launch、LayerNorm、Softmax、Dropout 与优化器拷贝）压缩为原来的 $1/s$（例如 $s \approx 3$），而 GEMM 仍调用高度优化的 cuBLAS 耗时基本不变。

由 Amdahl 定律，端到端加速比为：
$$
S_{\text{e2e}} = \frac{T_{\text{GEMM}} + T_{\text{non-GEMM}}}{T_{\text{GEMM}} + T_{\text{non-GEMM}} / s} = \frac{1}{(1 - f) + f / s}
$$
其中 $f = \dfrac{T_{\text{non-GEMM}}}{T_{\text{GEMM}} + T_{\text{non-GEMM}}}$ 为非 GEMM 耗时占比。

A100 的 Tensor Core 算力相比 V100 提升幅度远大于内存延迟与核启动速度的提升，导致 A100 上 $T_{\text{GEMM}}$ 大幅缩水，从而使非 GEMM 占比 $f_{\text{A100}} > f_{\text{V100}}$。因为 $S_{\text{e2e}}$ 随 $f$ 单调递增，优化非 GEMM 算子在更快的 GPU 上反而释放出更高的端到端加速比。

{% enddetails %}

{% details 自测题 2：在 Self-Attention 反向显存复用分析中，当模型参数为 $H = 1024, N = 16$（即 $d_h = 64$），序列长度 $L$ 超过多少时，峰值显存瓶颈会从 QKV Reshape 切换到注意力矩阵 $\nabla S$？ %}

由最小显存分配公式 $M_{\min} = 3 B L H + \max\{B L^2 N,\; 3 B L H\}$，切换拐点满足：
$$
B L^2 N = 3 B L H \implies L = \frac{3 H}{N} = 3 d_h
$$
代入 $d_h = 64$ 得：
$$
L = 3 \times 64 = \mathbf{192}
$$
- 当 $L \le 192$ 时，`Slot 4` 大小为 $3 B L H$，峰值瓶颈是步骤 8 的 $\nabla\tilde{Q}, \nabla\tilde{K}, \nabla\tilde{V}$ 重排，总池大小为 $6 B L H$；
- 当 $L > 192$ 时，`Slot 4` 大小为 $B L^2 N$，峰值瓶颈转为步骤 4–7 的注意力矩阵 $\nabla S$，总池大小按 $L^2$ 急剧增长。

{% enddetails %}

{% details 自测题 3：HARS 算法在最坏情况下（Adversarial Input）需要精排多少个元素？为何在真实 LLM 解码中几乎不会触发最坏情况？ %}

**1. 理论最坏情况**：
若单个 beam 内所有 $V$ 个 logits 全部相等（例如全为常数 $c$），则每个分组最大值 $m_i = c$，阈值 $\mathcal{R} = c$，满足 $x \ge \mathcal{R}$ 的元素将包含全部 $V$ 个词元，导致 $k$ 个 beam 合计 $k \times V$ 个元素全部进入 Re-rank 阶段。即使在元素互异的情况下，若最大的 $V - k + 1$ 个元素全被分在同一个组，而其余 $k - 1$ 组里包含最小的若干元素，最坏也可能有 $O(V)$ 个元素大于等于 $\mathcal{R}$。

**2. 真实解码中为何极其高效**：
- 经过训练的语言模型输出分布呈**高度尖峰长尾**（极少数高概率词元集中于头部，绝大多数词元的 logit 极低）；
- 词表按词元 ID 分组近似于随机打散，头部高分词元落入不同组概率极高，使得最小组最大值 $\mathcal{R}$ 非常接近真实第 $k$ 大值；
- 因此超过 $\mathcal{R}$ 的候选数量通常仅有 $O(k)$ 到数十个，相比 $k \times V$（数万至数十万）缩减数个数量级。

{% enddetails %}

{% details 自测题 4：如果在 LayerNorm 前向重写中直接用 FP16 计算 $\mu(x^2) - \mu(x)^2$，会发生哪两种致命数值错误？ %}

1. **二阶矩上溢（Overflow）**：FP16 的最大可表示正数仅为 **65,504**。只要个别激活值 $|x_i| > 256$，计算 $x_i^2$ 就会直接溢出为 `Inf`；即便单个 $x_i^2$ 未溢出，沿隐藏维累加 $\sum_{i=1}^{H} x_i^2$（如 $H = 4096$）也极易在求均值前就触发 `Inf`，导致方差和输出全变为 `NaN`。
2. **灾难性相消（Catastrophic Cancellation）**：FP16 仅有 10 位有效尾数（约 3 位十进制有效数字）。当输入分布均值较大而方差较小时，$\mu(x^2)$ 与 $\mu(x)^2$ 的前 3 位有效数字完全相同，相减后有效精度彻底归零，甚至产生负方差导致 $\sqrt{\cdot}$ 报错 `NaN`。

因此，必须严格遵循 LightSeq2 的设计原则：**张量存储用 FP16（省显存、省带宽），归约累加与方差计算一律提升至 FP32 寄存器中完成**。

{% enddetails %}
