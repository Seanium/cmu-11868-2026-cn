<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 数值稳定损失算子</div>
    <p>在 <code>minitorch/nn.py</code> 实现 <code>logsumexp</code> 与 <code>softmax_loss</code>，掌握最大值平移技巧与交叉熵梯度化简。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 基础神经网络模块</div>
    <p>在 <code>minitorch/modules_basic.py</code> 构建支持多维张量与 GPU 后端的 <code>Linear</code>、<code>Dropout</code>、<code>LayerNorm1d</code> 与 <code>Embedding</code>。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. GPT-2 解码器架构</div>
    <p>在 <code>minitorch/transformer.py</code> 端到端拼装 <code>MultiHeadAttention</code>、Pre-LN <code>TransformerLayer</code> 与 <code>DecoderLM</code>。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. IWSLT14 翻译训练与解码</div>
    <p>在 <code>project/run_machine_translation.py</code> 实现自回归 <code>generate</code>，在德英翻译任务上收敛至 BLEU $20 \pm 2$。</p>
  </div>
</div>

<div class="takeaway">

**本作业核心定位**：Assignment 3 承接 [HW1 · CUDA 编程](../hw1-cuda/) 的四个基础 GPU 核函数与 [HW2 · MiniTorch 框架](../hw2-minitorch/) 的动态自动微分引擎，并结合 [L05 · LLM 架构与预训练](../lec05-llm-architecture/)、[L06 · 分词与词嵌入](../lec06-tokenization/) 与 [L07 · 生成与投机解码](../lec07-decoding/) 的核心理论，在 **MiniTorch** 上从零构建完整的 **GPT-2 Decoder-only Transformer**，并在 **IWSLT14 德英（De-En）机器翻译**任务上完成训练与评估。本作业产出的纯 MiniTorch 算子级 Transformer 将成为 [HW4 · Transformer 融合核](../hw4-transformer-cuda/) 的性能基线。

**时间预算预警**：Problem 4 的机器翻译端到端训练**至少需要 10 小时**（在 PSC 集群 V100 上单个 Epoch 约需 1 小时，达到目标 BLEU $\approx 20$ 约需 10 个 Epoch）。请务必尽早跑通前 3 题单元测试并启动训练任务。

</div>

---

## 1. 任务全景、代码迁移与 FP32 后端变更

### 1.1 四大任务与评分权重

整个作业基于 `llmsystem/llmsys_hw3` 起始仓库展开，满分 100 分，核心编码集中在 4 个源码文件的标记区间内：

| 题目 | 分值 | 目标文件 | 代码标记区间 | 核心交付物与对应 `pytest` 验收命令 |
| :--- | :---: | :--- | :--- | :--- |
| **Problem 1：张量函数** | 20 | `minitorch/nn.py` | `BEGIN ASSIGN3_1` ～ `END ASSIGN3_1` | `logsumexp`、`softmax_loss`；测试 `-k "test_logsumexp_student"`、`-k "test_softmax_loss_student"` |
| **Problem 2：基础模块** | 20 | `minitorch/modules_basic.py` | `BEGIN ASSIGN3_2` ～ `END ASSIGN3_2` | `Linear`、`Dropout`、`LayerNorm1d`、`Embedding`；测试 `linear` / `dropout` / `layernorm` / `embedding` |
| **Problem 3：GPT-2 模型** | 40 | `minitorch/transformer.py` | `BEGIN ASSIGN3_3` ～ `END ASSIGN3_3` | `MultiHeadAttention`、`TransformerLayer`（Pre-LN）、`DecoderLM`（`FeedForward` 已内置） |
| **Problem 4：翻译流水线** | 20 | `project/run_machine_translation.py` | `BEGIN ASSIGN3_4` ～ `END ASSIGN3_4` | 实现逐样本贪心自回归解码 `generate`，在 IWSLT14 De-En 上达到 BLEU $20 \pm 2$ |

### 1.2 环境初始化与四步代码配置

要求系统已安装 **Python 3.12+**。请严格按以下顺序配置环境并迁移前序作业代码：

**Step 1：克隆仓库并安装依赖**

```bash
git clone https://github.com/llmsystem/llmsys_hw3.git
cd llmsys_hw3

# 加载 CUDA 模块（PSC 集群环境）
module load cuda/12.4.0

# 创建并激活 Python 3.12 虚拟环境
uv venv --python=3.12
source .venv/bin/activate

# 先安装扩展依赖，再安装主依赖，最后以可编辑模式安装 minitorch
uv pip install -r requirements.extra.txt
uv pip install -r requirements.txt
uv pip install -e .
```

**Step 2：从 Assignment 2 复制核心文件**

将 HW2 中已通过验证的两个文件复制到 HW3 对应位置（注意情感分析脚本的目标文件名后缀多了 `_linear`）：

```bash
cp <path_to_llmsys_hw2>/minitorch/autodiff.py minitorch/autodiff.py
cp <path_to_llmsys_hw2>/project/run_sentiment.py project/run_sentiment_linear.py
```

**Step 3：仅从 Assignment 1 迁移四个 CUDA 核函数体**

从 `llmsys_hw1/src/combine.cu` 中**仅提取并复制以下四个核函数的实现体**到 `llmsys_hw3/src/combine.cu` 的对应空位，**严禁直接整文件覆盖 `src/combine.cu`**：

- `MatrixMultiplyKernel`
- `mapKernel`
- `zipKernel`
- `reduceKernel`

<div class="intuition-box">
<div class="box-label">系统架构变更：为什么严禁整文件覆盖 combine.cu？</div>

相比 HW1 / HW2，HW3 对 MiniTorch 的底层 CUDA 后端做了两项关键重构：

1. **显存生命周期下沉至 C++/CUDA 层**：GPU 显存的分配（`cudaMalloc`）、释放（`cudaFree`）以及 Host-to-Device / Device-to-Host 数据拷贝已从 Python 侧的 `cuda_kernel_ops.py` 整体迁移进 `src/combine.cu`。直接覆盖旧版 `combine.cu` 会破坏全部 FFI 符号签名与显存管理逻辑。
2. **存储精度从 FP64 降为 FP32**：`Tensor._tensor._storage` 的底层数据类型已从 `numpy.float64` 切换为 **`numpy.float32`**。
   - **硬件收益**：所有张量存储与全局显存（HBM）带宽开销直接减半，且在 V100 / 消费级 GPU 上 FP32 算力远高于 FP64（通常相差 2×～32×），使 10 小时内完成 Transformer 翻译训练成为可能。
   - **迁移排雷**：复制 HW1 的四个核函数时，务必检查函数体内部是否硬编码了 `double`（例如临时累加器或常量 `double acc = 0.0` / Shared Memory 数组 `double a_shared[...]`），必须与 `llmsys_hw3/src/combine.cu` 的 `float` 模板/签名保持一致，否则编译报错或触发精度/对齐异常。

</div>

**Step 4（原文档标注 Step 5）：编译 CUDA 核函数**

```bash
bash compile_cuda.sh
```

> 每次修改 `src/combine.cu` 后都必须重新执行 `bash compile_cuda.sh`，确保共享库与当前源码同步。

### 1.3 HW3 端到端系统调用栈

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Layer 4 · 训练与自回归评测层 (project/run_machine_translation.py)           │
│   IWSLT14 De-En Tokenizer · collate_batch · loss_fn · generate (Argmax)    │
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 3 · GPT-2 解码器架构层 (minitorch/transformer.py)                     │
│   DecoderLM ─▶ L × TransformerLayer(Pre-LN) ─▶ MultiHeadAttention + FFN   │
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 2 · 基础算子与神经网络层 (minitorch/nn.py & modules_basic.py)         │
│   logsumexp · softmax_loss · Linear · Dropout · LayerNorm1d · Embedding    │
├────────────────────────────────────────────────────────────────────────────┤
│ Layer 1 · 自动微分与 FP32 CUDA 后端 (autodiff.py + src/combine.cu)         │
│   topological_sort · backpropagate · FP32 map / zip / reduce / tiled matmul│
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Problem 1：数值稳定张量函数（20 分）

目标文件：`minitorch/nn.py`（区间 `BEGIN ASSIGN3_1` ～ `END ASSIGN3_1`），实现 `logsumexp` 与 `softmax_loss`。

### 2.1 `logsumexp`：FP32 数值溢出分析与平移推导

给定张量 $z \in \mathbb{R}^{d_0 \times \dots \times d_k}$ 及归约维度 `dim`，`logsumexp` 沿 `dim` 计算：

$$\operatorname{LSE}(z) = \log\left(\sum_{i=1}^{C} \exp(z_i)\right)$$

<div class="formula-card">
<div class="box-label">核心数学推导 · Log-Sum-Exp 平移不变性与反向梯度</div>

**1. 为什么朴素实现会在 FP32 下立即崩溃？**

IEEE 754 `float32` 的最大有限正数为 $3.4028 \times 10^{38}$。只要任意一个 logit 满足 $z_i > \ln(3.4028 \times 10^{38}) \approx 88.72$，$\exp(z_i)$ 就会上溢为 `+inf`，进而使 $\log(+\infty) = +\infty$；反之若所有 $z_i < -104$，所有 $\exp(z_i)$ 在 FP32 中下溢为 `0.0`，导致 $\log(0) = -\infty$，整个 batch 梯度瞬间变为 `NaN`。

**2. 最大值平移等价变换**

记沿归约维度 `dim` 的最大值为 $m = \max_{1 \le i \le C} z_i$。提取公共因子 $e^m$：

$$\begin{aligned}
\log\left(\sum_{i=1}^{C} e^{z_i}\right)
&= \log\left(e^{m} \sum_{i=1}^{C} e^{z_i - m}\right) \\
&= \log(e^{m}) + \log\left(\sum_{i=1}^{C} e^{z_i - m}\right) \\
&= m + \log\left(\sum_{i=1}^{C} e^{z_i - m}\right)
\end{aligned}$$

由于对所有 $i$ 都有 $z_i - m \le 0$，且至少存在一个下标 $i^*$ 使得 $z_{i^*} - m = 0$，因此每一项满足 $0 < e^{z_i - m} \le 1$，求和项严格落在区间 $[1, C]$ 内。无论 $z_i$ 量级为 $+10^4$ 还是 $-10^4$，既不会指数上溢，也不会对数下溢。

**3. 反向传播（VJP）对 $m$ 的求导为什么无需特殊截断？**

对任意分量 $z_j$ 求偏导（设 $p_i = \frac{e^{z_i - m}}{\sum_r e^{z_r - m}} = \operatorname{softmax}(z)_i$）：

$$\begin{aligned}
\frac{\partial \operatorname{LSE}(z)}{\partial z_j}
&= \frac{\partial m}{\partial z_j} + \frac{\sum_{i=1}^{C} e^{z_i - m}\left(\delta_{ij} - \frac{\partial m}{\partial z_j}\right)}{\sum_{r=1}^{C} e^{z_r - m}} \\
&= \frac{\partial m}{\partial z_j} + p_j - \frac{\partial m}{\partial z_j}\underbrace{\sum_{i=1}^{C} p_i}_{=\,1}
= p_j = \operatorname{softmax}(z)_j
\end{aligned}$$

$\frac{\partial m}{\partial z_j}$ 在代数上精确抵消！因此在 MiniTorch 中直接复用已有张量算子 `max(input, dim)`、减法、`.exp()`、`.sum(dim)` 与 `.log()` 组合实现，自动微分得到的梯度天然等于 $\operatorname{softmax}(z)$。

</div>

### 2.2 `softmax_loss`：交叉熵化简与形状契约

`softmax_loss(logits, target)` 将 Softmax 与负对数似然（Negative Log-Likelihood / Cross-Entropy）合并为单个数值稳定表达式。

**输入/输出张量契约**：
- `logits`：形状为 `(minibatch, C)`，每行表示一个样本未经 Softmax 的原始分类得分 $z \in \mathbb{R}^C$；
- `target`：形状为 `(minibatch,)`，每个元素为样本真实类别下标 $y \in \{0, \dots, C-1\}$；
- **返回值**：**不执行 batch 归约**（等价于 PyTorch `reduction='none'`，即不能求 mean 或 sum），输出形状必须严格为 **`(minibatch,)`**。

<div class="formula-card">
<div class="box-label">核心数学推导 · Softmax + Cross-Entropy 融合公式与梯度</div>

对于单个样本的原始得分向量 $z \in \mathbb{R}^C$ 与真实标签 $y$，其预测概率为 $p_y = \frac{\exp(z_y)}{\sum_{i=1}^{C} \exp(z_i)}$。负对数似然损失展开为：

$$\begin{aligned}
\ell(z, y) &= -\log p_y \\
&= -\log \left(\frac{\exp(z_y)}{\sum_{i=1}^{C} \exp(z_i)}\right) \\
&= -\log(\exp(z_y)) + \log\left(\sum_{i=1}^{C} \exp(z_i)\right) \\
&= \log\left(\sum_{i=1}^{C} \exp(z_i)\right) - z_y \\
&= \operatorname{LSE}(z) - \sum_{i=1}^{C} \mathbb{I}[i = y] \cdot z_i
\end{aligned}$$

其中 $\mathbb{I}[i = y]$ 即由 `one_hot(target, num_classes=C)` 构造的独热向量。对 $z_j$ 求偏导可得极其简洁的梯度形式：

$$\frac{\partial \ell(z, y)}{\partial z_j} = \frac{\partial \operatorname{LSE}(z)}{\partial z_j} - \mathbb{I}[j = y] = \operatorname{softmax}(z)_j - \mathbb{I}[j = y]$$

</div>

**工程实现细节与常见陷阱**：
1. **避免对归约轴做错维度**：`logits` 形状为 `(B, C)`，类别维度是 `dim=1`。`logsumexp(logits, dim=1)` 在 MiniTorch 中返回保留维度的 `(B, 1)`，`(logits * one_hot(target, C)).sum(dim=1)` 同样返回 `(B, 1)`。
2. **输出维度压平**：相减后必须调用 `.view(minibatch)` 将 `(B, 1)` 转为 `(B,)`，否则与单元测试期望形状 `(minibatch,)` 不匹配。
3. **不手工做 `softmax` 再取 `.log()`**：先算 `softmax` 再 `log` 会在小概率处出现 $\log(0) = -\infty$，且多一次 exp/div 访存；官方参考实现仅需 **3 行**，直接组合 `logsumexp`、`one_hot` 与 `.sum(dim=1)`。

{% details 参考实现模式：Problem 1（minitorch/nn.py） %}

```python
def logsumexp(input: Tensor, dim: int) -> Tensor:
    # 沿归约轴取最大值，输出保持维度（例如 (B, C) -> (B, 1)），可直接广播相减
    max_val = max(input, dim)
    shifted = input - max_val
    return shifted.exp().sum(dim).log() + max_val


def softmax_loss(logits: Tensor, target: Tensor) -> Tensor:
    batch_size, num_classes = logits.shape
    lse = logsumexp(logits, dim=1)                                       # (B, 1)
    target_logits = (logits * one_hot(target, num_classes)).sum(dim=1)   # (B, 1)
    return (lse - target_logits).view(batch_size)                        # (B,)
```

> **边界核对**：若 `minitorch/nn.py` 中 `max` 函数的参数名或导入方式为 `minitorch.nn.max` / `max(input, dim)`，请以起始代码上下文中已定义的 `max` 函数为准；同时确保 `logsumexp` 在 `dim` 为负索引（如 `dim=-1`）时也能正确归一化（若 `max` / `sum` 不支持负轴，可先加 `if dim < 0: dim += len(input.shape)`）。

{% enddetails %}

**单元测试验证**：

```bash
python -m pytest -l -v -k "test_logsumexp_student"
python -m pytest -l -v -k "test_softmax_loss_student"
```

---

## 3. Problem 2：基础神经网络模块（20 分）

目标文件：`minitorch/modules_basic.py`（区间 `BEGIN ASSIGN3_2` ～ `END ASSIGN3_2`），依次实现 `Linear`、`Dropout`、`LayerNorm1d` 与 `Embedding` 四个 `Module` 子类。

| 模块 | 输入形状 | 输出形状 | 核心参数（`Parameter`） | 关键实现约束 |
| :--- | :--- | :--- | :--- | :--- |
| `Linear` | `(..., in_size)`（2D 或 3D） | `(..., out_size)` | `weights: (in_size, out_size)`；可选 `bias: (out_size,)` | 新增 `backend` 参数；必须兼容 3D `(B, S, D)` 输入 |
| `Dropout` | 任意形状 `x.shape` | 与输入相同 | 无 | `self.training == False` 时恒等透传；训练时**必须用 `np.random.binomial`** |
| `LayerNorm1d` | `(B, D)`（2D） | `(B, D)` | `weights` ($\gamma$, 初始化全 1)、`bias` ($\beta$, 初始化全 0) | 沿最后一维计算有偏方差（除 $D$），加 $\epsilon$ 后开方 |
| `Embedding` | `(B, S)` 整数索引 | `(B, S, D)` | `weights: (num_embeddings, embedding_dim)` | 通过 `one_hot` + 矩阵乘查表 |

### 3.1 `Linear`：适配 `backend` 与高维张量展平

从 HW2 迁移 `Linear` 时，有两个必须适配的接口变化：
1. **显式传递 `backend`**：所有参数初始化（`weights`、`bias`）都必须通过 `minitorch.tensor(..., backend=backend)` 或 `rand(..., backend=backend)` 绑定到传入的 `backend`（例如 `CudaKernelOps`），否则参数默认落在 CPU 后端，与 GPU 输入张量做矩阵乘时会报后端不匹配错误。
2. **兼容 3D 输入 `(B, S, D_in)`**：HW2 的情感分类 MLP 只输入 2D `(B, D_in)`，但在 HW3 的 Transformer 中，`q_projection`、`k_projection`、`v_projection`、`out_projection`、`FeedForward` 和 `lm_head` 接收的都是 3D 张量 `(B, S, D_in)`。
   - **最佳实践**：若 `len(x.shape) == 3`，先将 `x` 展平为 `(B * S, D_in)`，执行 2D 矩阵乘 `x_2d @ weights + bias`（直接命中 HW1 的共享内存分块 `MatrixMultiplyKernel`，避免 3D×2D 广播步长坑），再 `.view(B, S, out_size)` 恢复三维形状。
   - 参数初始化范围通常遵循起始代码注释中的均匀分布 $\mathcal{U}\left(-\frac{1}{\sqrt{d_{\text{in}}}}, \frac{1}{\sqrt{d_{\text{in}}}}\right)$（`bias=True` 时偏置同样按此范围或全 0 初始化，务必先核对 `modules_basic.py` 内的 docstring 约定）。

### 3.2 `Dropout`：反向缩放（Inverted Dropout）与随机种子对齐

Dropout 在训练阶段以概率 $p$ 随机将每个神经元置零。为保证推理阶段无需乘以 $(1 - p)$，现代深度学习框架均采用 **Inverted Dropout**：

$$y_i = \begin{cases} \dfrac{m_i}{1 - p} \cdot x_i, & \text{if } \texttt{self.training} \text{ and } p > 0 \\[6pt] x_i, & \text{otherwise} \end{cases}, \qquad m_i \sim \operatorname{Bernoulli}(1 - p)$$

验证期望不变性（无偏估计）：

$$\mathbb{E}[y_i] = \frac{\mathbb{E}[m_i]}{1 - p} \cdot x_i = \frac{1 - p}{1 - p} \cdot x_i = x_i$$

<div class="intuition-box">
<div class="box-label">自动评测强约束：必须使用 np.random.binomial</div>

单元测试为了确定性地比对你的输出与参考实现，固定了 NumPy 的全局随机种子。官方明确要求：**必须调用 `np.random.binomial(1, 1 - self.p_dropout, size=x.shape)`** 来生成 0/1 掩码，而不能使用 `np.random.rand(...) > p` 或 `minitorch.rand(...)`，因为不同随机数生成器消耗 PRNG 状态的序列不同，会导致掩码逐位错开而测试失败！

另外需处理边界条件：当 `not self.training` 或 `self.p_dropout == 0` 时直接返回 `x`（切勿在 `eval` 模式下仍然消耗随机数或置零）。

</div>

### 3.3 `LayerNorm1d`：特征维归一化与梯度稳定性

给定 2D 张量 $X \in \mathbb{R}^{B \times D}$，`LayerNorm1d` 沿每个样本自身的特征维 $D$ 独立标准化，再施加可学习的逐通道仿射变换 $\gamma, \beta \in \mathbb{R}^{D}$：

<div class="formula-card">
<div class="box-label">核心数学定义 · LayerNorm1d 前向计算与有偏方差约定</div>

对第 $b$ 个样本的行向量 $x \in \mathbb{R}^D$：

$$\mu_b = \frac{1}{D}\sum_{j=1}^{D} x_{b,j}, \qquad \sigma_b^2 = \frac{1}{D}\sum_{j=1}^{D} (x_{b,j} - \mu_b)^2$$

$$\hat{x}_{b,j} = \frac{x_{b,j} - \mu_b}{\sqrt{\sigma_b^2 + \epsilon}}, \qquad y_{b,j} = \gamma_j \cdot \hat{x}_{b,j} + \beta_j$$

**两个高频扣分点**：
1. **分母是 $D$ 而不是 $D - 1$**：PyTorch 的 `nn.LayerNorm` 与 MiniTorch 均采用**有偏方差**（`unbiased=False`），即直接用均值算子 `((x - mean) ** 2).mean(dim=1)`（或确认 `x.var(dim=1)` 在 MiniTorch 中为有偏实现）。
2. **$\epsilon$ 的位置**：在开方内部 $\sqrt{\sigma_b^2 + \epsilon}$ 还是外部 $\sqrt{\sigma_b^2} + \epsilon$ 会导致数值和梯度细微差异。PyTorch 标准定义是 $\sqrt{\sigma_b^2 + \epsilon}$（`((var + self.eps) ** 0.5)`），请同时对照起始代码中的注释确认。

</div>

### 3.4 `Embedding`：从独热矩阵乘到工业级 Gather/Scatter 对比

`Embedding(num_embeddings, embedding_dim, backend)` 维护一个词嵌入查找表 $W \in \mathbb{R}^{V \times D}$。给定整数 token ID 张量 $X \in \{0, \dots, V-1\}^{B \times S}$，数学上等价于将每个索引转为 $V$ 维独热行向量再右乘 $W$：

$$E = \operatorname{OneHot}(X) \cdot W \in \mathbb{R}^{B \times S \times D}$$

在 MiniTorch 中，具体实现步骤为：
1. 调用 `one_hot(x, self.num_embeddings)` 得到形状 `(B, S, V)`；
2. `.view(B * S, V)` 展平为二维矩阵；
3. 与权重 `self.weights.value`（形状 `(V, D)`）执行矩阵乘 `@`，得到 `(B * S, D)`；
4. `.view(B, S, D)` 还原为三维嵌入张量。

| 维度 | MiniTorch 实现（`one_hot @ W`） | 生产框架实现（PyTorch / CUDA `Gather` + `ScatterAdd`） |
| :--- | :--- | :--- |
| **前向时间复杂度** | $O(B \cdot S \cdot V \cdot D)$（存在大量乘零无效计算） | $O(B \cdot S \cdot D)$（按索引直接寻址拷贝行向量） |
| **前向峰值显存** | 需物化 `(B, S, V)` 稠密独热张量（大词表极易 OOM） | $O(B \cdot S \cdot D)$，零独热张量开销 |
| **反向梯度传播** | 自动复用 `MatMul.backward`（`one_hot^T @ grad_out`） | 稀疏梯度聚合（`atomicAdd` / 分段归约至对应行） |
| **设计取舍** | 零新增底层 CUDA 核函数，快速打通自动微分闭环 | 极致显存与带宽效率（详见 [L06 · 分词与词嵌入](../lec06-tokenization/)） |

{% details 参考实现模式：Problem 2（minitorch/modules_basic.py） %}

```python
class Linear(Module):
    def __init__(self, in_size: int, out_size: int, bias: bool, backend: TensorBackend):
        super().__init__()
        self.out_size = out_size
        self.in_size = in_size
        bound = 1.0 / np.sqrt(in_size)
        w = rand((in_size, out_size), backend=backend) * (2 * bound) - bound
        self.weights = Parameter(w)
        if bias:
            b = rand((out_size,), backend=backend) * (2 * bound) - bound
            self.bias = Parameter(b)
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        orig_shape = x.shape
        if len(orig_shape) == 3:
            b, s, d = orig_shape
            out = x.contiguous().view(b * s, d) @ self.weights.value
            if self.bias is not None:
                out = out + self.bias.value
            return out.view(b, s, self.out_size)
        out = x @ self.weights.value
        if self.bias is not None:
            out = out + self.bias.value
        return out


class Dropout(Module):
    def __init__(self, p_dropout: float = 0.1):
        super().__init__()
        self.p_dropout = p_dropout

    def forward(self, x: Tensor) -> Tensor:
        if (not self.training) or self.p_dropout == 0.0:
            return x
        keep_prob = 1.0 - self.p_dropout
        mask = np.random.binomial(1, keep_prob, size=x.shape)
        mask_tensor = tensor_from_numpy(mask.astype(np.float32), backend=x.backend)
        return (x * mask_tensor) / keep_prob


class LayerNorm1d(Module):
    def __init__(self, dim: int, eps: float, backend: TensorBackend):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weights = Parameter(ones((dim,), backend=backend))
        self.bias = Parameter(zeros((dim,), backend=backend))

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch_size, dim)
        mean = x.mean(dim=1)                              # (batch_size, 1)
        diff = x - mean                                   # (batch_size, dim)
        var = (diff * diff).mean(dim=1)                   # (batch_size, 1)，有偏方差
        x_norm = diff / ((var + self.eps) ** 0.5)         # (batch_size, dim)
        return x_norm * self.weights.value + self.bias.value


class Embedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, backend: TensorBackend):
        super().__init__()
        self.backend = backend
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weights = Parameter(rand((num_embeddings, embedding_dim), backend=backend))

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch_size, seq_len)
        batch_size, seq_len = x.shape
        oh = one_hot(x, self.num_embeddings)              # (batch_size, seq_len, num_embeddings)
        out = oh.view(batch_size * seq_len, self.num_embeddings) @ self.weights.value
        return out.view(batch_size, seq_len, self.embedding_dim)
```

> **核对提示**：`Embedding` 权重初始化分布（均匀分布 `rand` 还是正态/缩放）以及 `Linear` 是否有 `bias=True` 默认值，请以 `minitorch/modules_basic.py` 起始代码中的类签名与注释为准；`tensor_from_numpy` 与 `tensor` 需确保传入 `backend=x.backend`。

{% enddetails %}

**单元测试验证**：

```bash
python -m pytest -l -v -k "test_linear_student"
python -m pytest -l -v -k "test_dropout_student"
python -m pytest -l -v -k "test_layernorm_student"
python -m pytest -l -v -k "test_embedding_student"
```

---

## 4. Problem 3：GPT-2 Decoder-only Transformer 构建（40 分）

目标文件：`minitorch/transformer.py`（区间 `BEGIN ASSIGN3_3` ～ `END ASSIGN3_3`）。本部分复现论文 *Language Models are Unsupervised Multitask Learners*（GPT-2）的核心架构，由四个模块自底向上组装：`MultiHeadAttention`、`FeedForward`（官方已实现）、`TransformerLayer`（Pre-LN 变体）与 `DecoderLM`。

### 4.1 `MultiHeadAttention`：张量变形轨迹与缩放点积推导

记输入张量为 $X \in \mathbb{R}^{B \times S \times D}$，其中 $B$ 为批大小（batch size）、$S$ 为序列长度（sequence length）、$D$ 为隐藏维度（hidden dimension）、$h$ 为注意力头数、$D_h = D / h$ 为单头维度。

#### 阶段一：`project_to_query_key_value(x)` 形状流转

```text
输入 X: (B, S, D)
   │
   ├── q_projection(X) ──▶ (B, S, D) ──▶ view(B, S, h, D_h) ──▶ permute(0, 2, 1, 3) ──▶ Q:   (B, h, S, D_h)
   ├── k_projection(X) ──▶ (B, S, D) ──▶ view(B, S, h, D_h) ──▶ permute(0, 2, 3, 1) ──▶ K^T: (B, h, D_h, S)
   └── v_projection(X) ──▶ (B, S, D) ──▶ view(B, S, h, D_h) ──▶ permute(0, 2, 1, 3) ──▶ V:   (B, h, S, D_h)
```

> 注：概念上也可用单个 $D \to 3D$ 的融合线性层输出再切分为 $(Q, K, V)$（现代推理引擎常用此法减少一次输入读取与 Kernel 启动开销）；本作业按起始代码提供的独立 `q_projection` / `k_projection` / `v_projection` 实现即可。注意 $K$ 必须在最后两维执行转置，直接返回 $K^T \in \mathbb{R}^{B \times h \times D_h \times S}$。

#### 阶段二：`self_attention(q, kT, v)` 数学原理与因果掩码

对每个批次、每个注意力头 $i \in \{1, \dots, h\}$，利用 MiniTorch 已提供的批量矩阵乘法（支持 4D `(B, h, *, *)` 广播矩阵乘）并行计算：

$$\operatorname{Attn}(Q_i, K_i, V_i) = \operatorname{softmax}\left(\frac{Q_i K_i^T}{\sqrt{D_h}} + M\right) V_i$$

<div class="formula-card">
<div class="box-label">核心数学推导 · 为什么点积必须除以 $\sqrt{D_h}$？</div>

假设查询向量 $q \in \mathbb{R}^{D_h}$ 与键向量 $k \in \mathbb{R}^{D_h}$ 的各分量独立同分布，满足零均值、单位方差：$\mathbb{E}[q_r] = \mathbb{E}[k_r] = 0$，$\operatorname{Var}(q_r) = \operatorname{Var}(k_r) = 1$。计算内积 $s = q^\top k = \sum_{r=1}^{D_h} q_r k_r$ 的一二阶矩：

$$\mathbb{E}[s] = \sum_{r=1}^{D_h} \mathbb{E}[q_r]\,\mathbb{E}[k_r] = 0$$

$$\operatorname{Var}(s) = \sum_{r=1}^{D_h} \operatorname{Var}(q_r k_r) = \sum_{r=1}^{D_h} \left(\mathbb{E}[q_r^2]\mathbb{E}[k_r^2] - (\mathbb{E}[q_r]\mathbb{E}[k_r])^2\right) = \sum_{r=1}^{D_h} 1 = D_h$$

当 $D_h$ 较大（如 64 或 128）时，未缩放的内积标准差为 $\sqrt{D_h} \in [8, 11.3]$，导致 Softmax 输入出现极大/极小极端值，概率分布迅速坍缩为近乎 one-hot 脉冲。由 Softmax 雅可比矩阵 $\frac{\partial p_i}{\partial s_j} = p_i(\delta_{ij} - p_j)$ 可知，当 $p \to \{0, 1\}$ 时梯度趋近于 $0$（梯度消失）。除以 $\sqrt{D_h}$ 后：

$$\operatorname{Var}\left(\frac{q^\top k}{\sqrt{D_h}}\right) = \frac{1}{D_h} \operatorname{Var}(q^\top k) = 1$$

从而将注意力打分稳定在 Softmax 梯度响应最灵敏的线性区间内。

</div>

**因果掩码（Causal Mask）$M \in \mathbb{R}^{S \times S}$**：

为防止自回归语言模型在预测位置 $t$ 时偷看未来位置 $j > t$ 的信息，掩码矩阵定义为上三角屏蔽矩阵：

$$M_{t, j} = \begin{cases} 0, & j \le t \quad (\text{允许关注当前及历史 token}) \\ -\infty \text{（工程实现常用极大负数，如 } -\texttt{np.finfo(np.float32).max} \text{ 或 } -10^9\text{）}, & j > t \quad (\text{屏蔽未来 token}) \end{cases}$$

相加后经 Softmax 计算，$\exp(s_{t,j} + M_{t,j}) \to 0$（对 $j > t$），确保输出第 $t$ 行仅是 $V_{0 \dots t}$ 的凸组合。在维度对齐时，将 $M$ 广播为 `(1, 1, S, S)` 与打分张量 `(B, h, S, S)` 相加，并在 Softmax 维度 **`dim=3`**（沿 Key 序列轴归一化）执行计算。

#### 阶段三：多头拼接与输出投影（警惕 `.contiguous()` 陷阱！）

拿到注意力输出 $A \in \mathbb{R}^{B \times h \times S \times D_h}$ 后：
1. 重排维度：`A = A.permute(0, 2, 1, 3)` $\to$ `(B, S, h, D_h)`；
2. **强制内存连续化后再合并头维度**：`A = A.contiguous().view(B, S, D)`；
3. 通过输出线性层：`out = self.out_projection(A)` $\to$ `(B, S, D)`。

<div class="intuition-box">
<div class="box-label">高发内存步长陷阱：permute 后直接调用 view 必然出错</div>

`permute(0, 2, 1, 3)` 仅交换了张量的 `shape` 与 `strides` 元数据，**不会搬运底层 `_storage` 数据**，返回的视图张量在物理内存上是非连续（non-contiguous）的。在 MiniTorch 中直接对非连续张量调用 `.view(B, S, D)` 会直接触发断言失败或产生错乱的步长映射。**每次 `permute` 之后、下一次 `view` 之前，都必须调用 `.contiguous()`**，将多头数据重排为紧密连续布局。

</div>

### 4.2 `FeedForward`（已提供）与 `TransformerLayer`（Pre-LN）

起始代码已为你实现两层线性映射夹激活函数的 `FeedForward` 模块：

$$\operatorname{FFN}(x) = W_2 \cdot \operatorname{Act}(W_1 x + b_1) + b_2$$

在 `TransformerLayer` 中，GPT-2 采用 **Pre-LN（前置层归一化）** 架构（参考 Xiong et al., *On Layer Normalization in the Transformer Architecture*, ICML 2020），而非原始 2017 Transformer 论文的 Post-LN：

```text
(a) Post-LN (原始 Transformer 2017)           (b) Pre-LN (GPT-2 / 本作业要求实现)

        x ──────────────┐                             x ────────────────────────┐
        │               │                             │                         │
        ▼               │                             ▼                         │
   [MultiHeadAttn]      │                        [LayerNorm 1]                  │
        │               │                             │                         │
        ▼               │                             ▼                         │
      ( + ) ◀───────────┘                       [MultiHeadAttn]                 │
        │                                             │                         │
        ▼                                             ▼                         │
   [LayerNorm 1]                                    ( + ) ◀─────────────────────┘
        │                                             │  ◀── h（干净残差主干）
        ├───────────────┐                             ├─────────────────────────┐
        ▼               │                             ▼                         │
   [FeedForward]        │                        [LayerNorm 2]                  │
        │               │                             │                         │
        ▼               │                             ▼                         │
      ( + ) ◀───────────┘                        [FeedForward]                  │
        │                                             │                         │
        ▼                                             ▼                         │
   [LayerNorm 2]                                    ( + ) ◀─────────────────────┘
        │                                             │
        ▼                                             ▼
        y                                             y
```

<div class="formula-card">
<div class="box-label">系统级对比 · Pre-LN 为什么显著优于 Post-LN 的梯度流？</div>

写下 Pre-LN 单层的前向方程：

$$h = x + \operatorname{MHA}(\operatorname{LN}_1(x)), \qquad y = h + \operatorname{FFN}(\operatorname{LN}_2(h))$$

将 $L$ 层堆叠展开，从输入嵌入 $H^{(0)}$ 到顶层输出 $H^{(L)}$ 构成一条**完全不经过任何 LayerNorm 雅可比缩放的恒等残差直通车**：

$$H^{(L)} = H^{(0)} + \sum_{\ell=1}^{L} \operatorname{MHA}_\ell\!\left(\operatorname{LN}_1^{(\ell)}(H^{(\ell-1)})\right) + \sum_{\ell=1}^{L} \operatorname{FFN}_\ell\!\left(\operatorname{LN}_2^{(\ell)}(h^{(\ell)})\right)$$

反向传播时，顶层损失 $\mathcal{L}$ 对底层 $H^{(0)}$ 的梯度包含直达的单位矩阵项 $I$：

$$\frac{\partial \mathcal{L}}{\partial H^{(0)}} = \frac{\partial \mathcal{L}}{\partial H^{(L)}} \left(I + \frac{\partial}{\partial H^{(0)}}\sum_{\ell=1}^{L}\big(\operatorname{MHA}_\ell + \operatorname{FFN}_\ell\big)\right)$$

相反，Post-LN 在残差相加之后再过 LayerNorm，其反向梯度必须连乘 $L$ 个 LayerNorm 雅可比矩阵，在初始化阶段易引发顶层梯度爆炸、底层梯度不稳，高度依赖精细的 Learning Rate Warmup；Pre-LN 即使不做 Warmup 也能稳定收敛，因此成为 GPT-2 / LLaMA 等现代 LLM 的标准范式。

**Pre-LN 的必然代价**：由于残差主干本身未经归一化，在输出进入最终线性分类头 `lm_head` 之前，**必须在 `DecoderLM` 顶部额外加一层最终 `LayerNorm`**（`ln_f`）来重新校准隐藏态方差。

</div>

**`TransformerLayer` 中的 2D/3D 形状桥接**：`LayerNorm1d` 接收的是 2D 张量 `(N, D)`，而层内隐状态为 3D `(B, S, D)`。调用 `ln_1` 与 `ln_2` 时，必须按如下模式包装：

```python
x_norm = self.ln_1(x.view(B * S, D)).view(B, S, D)
```

### 4.3 `DecoderLM`：完整 GPT-2 前向流水线

给定输入 token 索引张量 $X \in \mathbb{Z}^{B \times S}$，`DecoderLM` 严格执行以下 5 步前向数据流：

1. **词嵌入查表**：`tok_emb = self.token_embeddings(idx)` $\to$ `(B, S, D)`；
2. **位置嵌入查表**：构造位置索引张量 `pos = [0, 1, ..., S - 1]`（形状 `(1, S)`，绑定到 `idx.backend`），查表得 `pos_emb = self.position_embeddings(pos)` $\to$ `(1, S, D)`；
3. **嵌入相加与 Dropout**（Jurafsky & Martin, Chapter 10.1.3）：`x = self.dropout(tok_emb + pos_emb)` $\to$ `(B, S, D)`（利用广播将 `(1, S, D)` 加至 batch 中所有样本）；
4. **串行通过 $L$ 层 Pre-LN TransformerLayer**：`for layer in self.t_layers: x = layer(x)` $\to$ `(B, S, D)`；
5. **最终层归一化与词表投影**：`x = self.ln(x.view(B * S, D)).view(B, S, D)`，再经 `logits = self.lm_head(x)` 映射至 `(B, S, V)`，用于后续交叉熵损失计算或自回归解码。

{% details 参考实现模式：Problem 3（minitorch/transformer.py） %}

```python
class MultiHeadAttention(Module):
    # ... __init__ 与 create_causal_mask 以起始代码为准 ...

    def project_to_query_key_value(self, x: Tensor):
        batch_size, seq_len, n_embd = x.shape
        # (B, S, D) -> (B, S, h, D_h) -> (B, h, S, D_h)
        q = self.q_projection(x).view(batch_size, seq_len, self.n_head, self.attn_hidden_dim).permute(0, 2, 1, 3)
        v = self.v_projection(x).view(batch_size, seq_len, self.n_head, self.attn_hidden_dim).permute(0, 2, 1, 3)
        # K 需转置最后两维 -> (B, h, D_h, S)
        kT = self.k_projection(x).view(batch_size, seq_len, self.n_head, self.attn_hidden_dim).permute(0, 2, 3, 1)
        return q, kT, v

    def self_attention(self, q: Tensor, kT: Tensor, v: Tensor) -> Tensor:
        batch_size, num_head, queries_len, q_dim = q.shape
        _, _, k_dim, _ = kT.shape
        _, _, _, v_dim = v.shape
        assert q_dim == k_dim == v_dim

        # 缩放点积：(B, h, S, D_h) @ (B, h, D_h, S) -> (B, h, S, S)
        scores = (q @ kT) / (q_dim ** 0.5)
        if self.causal:
            mask = self.create_causal_mask(queries_len)   # (1, 1, S, S)
            scores = scores + mask

        attn_probs = softmax(scores, dim=3)
        attn_probs = self.dropout(attn_probs)
        # (B, h, S, S) @ (B, h, S, D_h) -> (B, h, S, D_h)
        out = attn_probs @ v
        # 合并多头：(B, h, S, D_h) -> (B, S, h, D_h) -> contiguous -> (B, S, D)
        out = out.permute(0, 2, 1, 3).contiguous().view(batch_size, queries_len, self.n_embd)
        return out

    def forward(self, x: Tensor) -> Tensor:
        q, kT, v = self.project_to_query_key_value(x)
        attn_out = self.self_attention(q, kT, v)
        return self.out_projection(attn_out)


class TransformerLayer(Module):
    def forward(self, x: Tensor) -> Tensor:
        batch_size, seq_len, n_embd = x.shape
        # Pre-LN + MultiHeadAttention + Residual
        x_ln1 = self.ln_1(x.view(batch_size * seq_len, n_embd)).view(batch_size, seq_len, n_embd)
        x = x + self.attention(x_ln1)
        # Pre-LN + FeedForward + Residual
        x_ln2 = self.ln_2(x.view(batch_size * seq_len, n_embd)).view(batch_size, seq_len, n_embd)
        x = x + self.ff(x_ln2)
        return x


class DecoderLM(Module):
    def forward(self, idx: Tensor) -> Tensor:
        batch_size, seq_len = idx.shape
        tok_emb = self.token_embeddings(idx)                                    # (B, S, D)
        pos_ids = tensor_from_numpy(
            np.arange(seq_len, dtype=np.int64).reshape(1, seq_len),
            backend=idx.backend,
        )
        pos_emb = self.position_embeddings(pos_ids)                             # (1, S, D)
        x = self.dropout(tok_emb + pos_emb)                                     # (B, S, D)

        for layer in self.t_layers:
            x = layer(x)

        x = self.ln(x.view(batch_size * seq_len, self.n_embd)).view(batch_size, seq_len, self.n_embd)
        logits = self.lm_head(x)                                                # (B, S, V)
        return logits
```

> **实现核对清单**：请核对起始代码中 `MultiHeadAttention.forward` 是否把 `out_projection` 放在 `self_attention` 内部还是 `forward` 内部、`TransformerLayer` 是否有子层后额外 `dropout`、`DecoderLM` 的层列表属性名是 `t_layers` 还是 `t_layer_1..4`（MiniTorch 的 `Module` 不会自动递归注册 Python `list` 中的子模块，除非起始代码显式将每层挂为 `self.t_layer_1` 等属性或封装了注册逻辑！如果强行改成普通 Python list 会导致优化器搜不到参数）。

{% enddetails %}

**单元测试验证**：

```bash
python -m pytest -l -v -k "test_multihead_attention_student"
python -m pytest -l -v -k "test_transformer_layer_1_student"
python -m pytest -l -v -k "test_transformer_layer_2_student"
python -m pytest -l -v -k "test_decoder_lm_student"
```

### 4.4 从作业级 GPT-2 到生产级 LLM：参数量与显存账本缩放

你刚写完的 `DecoderLM` 的参数总量（不含偏置与 LayerNorm 的微小项）可精确写为：

$$\Phi \approx \underbrace{V \cdot D}_{\text{Token Emb}} + \underbrace{S_{\max} \cdot D}_{\text{Pos Emb}} + \underbrace{L \cdot (4 D^2 + 8 D^2)}_{L \text{ 层 MHA } (4D^2) + \text{ FFN } (8D^2)} + \underbrace{V \cdot D}_{\text{LM Head（未共享权重时）}}$$

- **HW3 默认配置**（$V=10{,}000, D=256, L=4, S_{\max} \approx 200$）：Transformer 主干 $12 L D^2 \approx 3.15\text{M}$，词嵌入与输出头共 $2 V D \approx 5.12\text{M}$，总计仅约 **8.3M 参数**（FP32 权重约 33 MB），单张 V100 即可轻松放下。
- **扩展到 7B–70B 现代 LLM**：当隐藏维 $D$ 扩大到 4096～8192、层数 $L$ 增至 32～80 时，$12 L D^2$ 彻底主导参数量，混合精度训练的静态显存账本（$2\Phi$ 参数 + $2\Phi$ 梯度 + $12\Phi$ Adam 优化器状态 $= 16\Phi$ 字节）迅速突破单卡 80 GB 上限，这也是 [L15 · ZeRO 显存优化](../lec15-zero/) 的出发点。

拖动下方交互模拟器，对比模型参数量与 ZeRO 分片阶段如何改变单卡静态显存压力：

<div class="interactive-widget" data-widget="llmsys-zero-mem"></div>

- **动手实验 1**：将参数量从 `1B` 拖到 `7B`、`N_d = 8`、`ZeRO Stage = 0 (DDP)`，观察单卡静态显存如何从 `16.0 GB` 飙升至 `112.0 GB`（超出 80 GB H100）。
- **动手实验 2**：保持 `70B` 与 `N_d = 16`，依次切换 `ZeRO Stage` 从 `1 → 2 → 3`，观察单卡静态显存何时回落至 80 GB 以内，同时注意 Stage 3 的通信代价从 `2.0Φ` 增至 `3.0Φ`。

---

## 5. Problem 4：IWSLT14 机器翻译流水线与自回归解码（20 分）

目标文件：`project/run_machine_translation.py`（区间 `BEGIN ASSIGN3_4` ～ `END ASSIGN3_4`）。本任务使用你实现的 GPT-2 Decoder-only 模型，在 **IWSLT14 德英（De-En）** 数据集上执行序列到序列机器翻译。

### 5.1 用 Decoder-only 模型做机器翻译的数据拼接范式

传统机器翻译采用 Encoder-Decoder 架构，而在 GPT-2 这类纯解码器架构下，训练样本通过**拼接源句与目标句**转化为标准因果语言建模（Causal LM）：

```text
输入序列:  [src_tok_1, src_tok_2, ..., src_tok_m, <eos_src>, tgt_tok_1, tgt_tok_2, ..., tgt_tok_n, <eos_tgt>, <pad>...]
预测目标:  [src_tok_2, ...,            <eos_src>, tgt_tok_1, tgt_tok_2, ...,           <eos_tgt>, <pad>, ...]
损失掩码:  [   0,      ...,               0,         1,         1,      ...,              1,         0,   ...]
```

> **强烈建议**：动手实现 `generate` 之前，务必先通读 `project/run_machine_translation.py` 中的 **`collate_batch`** 和 **`loss_fn`** 两个函数！你必须保证 `generate` 构造源句前缀时使用的**特殊分隔符（BOS/EOS/语言标签）和截断逻辑**与 `collate_batch` 训练时的格式**逐 token 完全一致**，否则模型看到的输入分布与训练分布脱节，生成结果全是乱码（BLEU 趋近于 0）。

### 5.2 `generate` 函数接口契约与贪心自回归循环

函数签名如下：

```python
def generate(
    model,
    examples,
    src_key,
    tgt_key,
    tokenizer,
    model_max_length,
    backend,
    desc,
):
    ...
```

| 参数 | 含义与工程要点 |
| :--- | :--- |
| `model` | 已构建或训练好的 `DecoderLM` 实例；生成前务必调用 `model.eval()` 关闭 Dropout |
| `examples` | 包含源语言文本的数据集样本列表；**本函数按逐样本（one-by-one，非 batched）方式执行解码** |
| `src_key` | 从 `example` 字典读取源句（德语）的键名 |
| `tgt_key` | 从 `example` 字典读取目标句（英语）的键名（或用于构造对应语言提示符） |
| `tokenizer` | 负责 `encode` / `decode` 文本与查询特殊 token ID（如 `eos_token_id`）的分词器 |
| `model_max_length` | 模型允许处理的最大总序列长度（源句 + 已生成目标句长度不得超过此上限，否则位置嵌入越界！） |
| `backend` | MiniTorch 张量后端（如 `CudaKernelOps`） |
| `desc` | 进度条（`tqdm`）显示用的描述字符串 |
| **返回值** | `list[str]`：与 `examples` 一一对应的生成目标语言译文字符串列表 |

**Argmax 贪心自回归解码步骤拆解**：
1. 切换评估模式：`model.eval()`；初始化结果列表 `gen_sents = []`。
2. 遍历 `examples`（外层套 `tqdm(..., desc=desc)`）：
   - 按 `collate_batch` 的格式编码源句前缀 `input_ids`（包含对应的起始/分隔特殊 token），并确保不超过 `model_max_length - 1`；记录目标句起始偏移 `prompt_len = len(input_ids)`。
   - 当 `len(input_ids) < model_max_length` 时循环：
     1. 构造形状为 `(1, len(input_ids))` 的 MiniTorch 张量（指定 `backend=backend`）；
     2. 前向传播 `logits = model(input_tensor)`，输出形状 `(1, cur_len, V)`；
     3. 提取最后一个时间步 `cur_len - 1` 的词表分布 `last_logits`（形状 `(V,)`），用 `argmax` 选出得分最高的下一个 token ID `next_token_id`；
     4. 若 `next_token_id` 等于终止符（`<eos>`），立即 `break`；否则将其追加到 `input_ids`。
   - 仅截取新生成的目标段 `input_ids[prompt_len:]`，经 `tokenizer.decode(...)` 解码并去掉特殊符号后追加到 `gen_sents`。
3. 返回 `gen_sents`。

{% details 参考实现模式：Problem 4（project/run_machine_translation.py） %}

```python
def generate(
    model,
    examples,
    src_key,
    tgt_key,
    tokenizer,
    model_max_length,
    backend,
    desc,
):
    model.eval()
    gen_sents = []
    eos_id = tokenizer.vocab["<eos>"]  # 若 tokenizer 提供 eos_token_id 属性，以实际接口为准

    for example in tqdm.tqdm(examples, desc=desc):
        # 1. 按与 collate_batch 完全一致的格式构造源句前缀 token 序列
        token_ids = tokenizer(f"{example[src_key]}<eos_{src_key}>")["input_ids"]
        # 防止超长源句直接占满或超出 model_max_length
        if len(token_ids) >= model_max_length:
            token_ids = token_ids[: model_max_length - 1]
        prompt_len = len(token_ids)

        # 2. 逐 token 贪心自回归解码（无 KV Cache）
        while len(token_ids) < model_max_length:
            x = minitorch.tensor_from_numpy(
                np.array([token_ids], dtype=np.int64),
                backend=backend,
            )
            logits = model(x)  # (1, cur_len, vocab_size)
            # 取出最后一个时间步 logits 并求 argmax
            logits_np = logits.to_numpy()[0, -1, :]
            next_token = int(np.argmax(logits_np))

            if next_token == eos_id:
                break
            token_ids.append(next_token)

        # 3. 仅解码目标句部分，剔除源句前缀与特殊标记
        gen_text = tokenizer.decode(token_ids[prompt_len:])
        gen_sents.append(gen_text)

    return gen_sents
```

> **务必对照起始代码检查两处细节**：
> 1. 源句与目标句之间的分隔符标记名称（例如 `<eos_de>`、`</s>` 或 `tokenizer.encode(src) + [sep_id]`）必须严格以 `run_machine_translation.py` 中 `collate_batch` 的实际拼接逻辑为准；
> 2. 结束条件可能是 `next_token == eos_tgt_id`（目标语言专属结束符），不要硬编码错误的 token ID，否则循环会一直跑到 `model_max_length` 才停，速度暴跌且 BLEU 大幅受损。

{% enddetails %}

### 5.3 系统性能透视：为什么无 KV Cache 的自回归生成这么慢？

观察上面 `generate` 中的 `while` 循环：当源句长度为 $S_p$、待生成译文长度为 $S_g$ 时，每生成第 $t$ 个新 token（$t = 1, \dots, S_g$），MiniTorch 都要把长度为 $S_p + t$ 的完整前缀重新送入全部 $L$ 层 Transformer 从头算一遍注意力。

- **无 KV Cache 总计算量**（HW3 现状）：
  $$\text{FLOPs}_{\text{no-cache}} \propto \sum_{t=1}^{S_g} (S_p + t)^2 = O\!\left(S_g (S_p + S_g)^2\right)$$
  每步都要重复计算前 $S_p + t - 1$ 个历史 token 的 $K, V$ 投影与注意力矩阵！
- **引入 KV Cache 后**（[L07 · 生成与投机解码](../lec07-decoding/) 与 [L20 · PagedAttention/vLLM](../lec20-pagedattention/)）：将每层历史 token 的 $K, V$ 缓存于 HBM，每步仅对新 token 做 $1 \times (S_p + t)$ 的向量-矩阵注意力，计算量降为 $O(S_g (S_p + S_g))$，但系统瓶颈随之从计算受限（Compute-bound）转化为 **KV Cache 显存容量与带宽受限（Memory-bound）**。

在下方 PagedAttention 交互模拟器中体验 KV Cache 显存随序列长度和 KV Head 数量的缩放规律：

<div class="interactive-widget" data-widget="llmsys-kv-paged"></div>

- **动手实验 1**：将 `GQA KV Heads` 从 `32`（类似 GPT-2 的标准 MHA）拖到 `8`（Llama-8B 的 4:1 GQA），观察每 Token KV 开销如何直接缩减 **4 倍**、最大并发请求数翻 4 倍。
- **动手实验 2**：将平均序列长度从 `4096` 拖至 `16384`，观察单个请求的 KV Cache 体积与最大并发批大小的反比关系，理解长上下文推理为何离不开分页显存管理。

### 5.4 运行训练、基准性能与超参调优

完成全部编码后，执行端到端训练与评测命令：

```bash
python project/run_machine_translation.py
```

- **默认输出路径**：`./workdir_vocab10000_lr0.02_embd256`（自动保存生成译文与每个 Epoch 的 BLEU 分数）。
- **官方参考收敛曲线与耗时**：

| 训练进度 | 参考 BLEU 分数 | 参考硬件耗时（PSC V100） |
| :--- | :---: | :---: |
| **Epoch 1** | $\approx 7$ | 约 1 小时 |
| **Epoch 10** | $\approx 20$ | 约 10 小时 |
| **满分验收线** | **$20 \pm 2$** | 建议通过 `sbatch` 提交后台作业防断连 |

<div class="intuition-box">
<div class="box-label">超参调优与 NaN 防护提示</div>

官方特别提醒：**默认超参并不保证一定取得理想效果（例如可能出现梯度爆炸导致的 `NaN`）**。若首个 Epoch 的 loss 发散或 BLEU 停滞，可在以下 6 个超参维度进行针对性调整：

- **Learning rate**（学习率）：出现 `NaN` 时首选将 `lr` 降低（如从 `0.02` 降至 `0.01` 或 `0.005`）；
- **Vocabulary size**（词表大小）：过大时 `Embedding` 的 `one_hot @ W` 显存与时间开销按 $O(V)$ 线性膨胀；
- **Embedding dimension**（隐藏维度）：平衡表达力与单 Epoch 耗时；
- **Number of transformer layers**（层数）与 **Number of heads**（注意力头数）（注意保持 $D \bmod h == 0$）；
- **Dropout rate**（丢弃率）：防止在 IWSLT14 中小规模语料上过拟合。

</div>

---

## 6. 提交规范与官方 FAQ 深度排错手册

### 6.1 Canvas 提交清单与打包建议

将整个 `llmsys_hw3` 目录打包为 `.zip` 上传至 Canvas，必须包含以下三部分内容：

1. **完整代码库**：所有源码及编译后的 CUDA 核函数（确认 `minitorch/autodiff.py`、`src/combine.cu`、`minitorch/nn.py`、`minitorch/modules_basic.py`、`minitorch/transformer.py`、`project/run_machine_translation.py` 均为最终通过版本）。
2. **最佳结果目录**：格式为 `workdir_vocab10000_lr0.02_embd256`（若调整了超参，目录名会对应变化；只需保留成绩最好的**一个**结果目录）。
3. **训练进度证明**：
   - 若交互式终端运行：附一张训练日志末尾几行的截图，需包含你的命令行提示符（例如 `[<access-id>@<hostname> llmsys_hw3] $`）；
   - 若使用 `sbatch` 提交集群任务：直接提交对应的 Slurm 输出日志文件（例如 `slurm-*.out`）即可，无需截图。

**评分构成**：代码将由私有测试用例编译评测，综合以下两项给分：（i）MiniTorch 实现的私有单元测试通过情况；（ii）IWSLT14 评测结果。通过全部测试用例且 BLEU 达到 **$20 \pm 2$** 即可获满分。

> **减重技巧**：打包前可以安全删除 `tests/data/` 目录下的测试数据文件，以显著减小 `.zip` 体积；同时建议剔除 `.venv/` 与 `__pycache__/`。

### 6.2 官方 FAQ 全量排错指南

#### Q1：`Aborted (core dumped)` —— `nvcc`、NVIDIA 驱动与 PyTorch 版本不兼容

**根因**：运行 PyTorch（用于测试比对或训练依赖）时崩溃，通常由两类不匹配引起：（1）当前加载的 `nvcc` 版本高于节点 NVIDIA 驱动支持的最高 CUDA 版本；（2）安装的 PyTorch 轮子针对的 CUDA 版本与当前环境不一致。

**官方四步解决方案（降级并对齐至 CUDA 12.1）**：

```bash
# 1. 卸载现有 PyTorch 全家桶
pip uninstall torch torchvision torchaudio -y

# 2. 清空模块并加载 CUDA 12.1，检查编译器与驱动版本
module purge
module load cuda-12.1
nvcc --version
nvidia-smi

# 3. 安装对应 CUDA 12.1 的 PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**第 4 步：运行校验脚本确认 CUDA 可用**

```python
import torch
print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())
print("CUDA Version:", torch.version.cuda)
```

若 `torch.cuda.is_available()` 返回 `False`，需重新核对 `nvidia-smi` 显示的驱动支持最高 CUDA 版本并匹配相应 wheel。

#### Q2：`OSError: [Errno 122] Disk quota exceeded` —— PSC 主目录配额耗尽

**根因**：PSC 的个人 `$HOME` 目录配额极小，克隆仓库、安装 Python 虚拟环境及下载数据集缓存很快就会撑爆配额。登录 PSC 时的 Resource Panel 会显示你专属的大容量 Ocean 存储路径（例如 `/ocean/projects/cis260009p/<access-id>/`）。

**解决方案**：将 Ocean 存储软链接到主目录下的 `~/workspace`，并将项目、虚拟环境与缓存全部迁入该目录：

```bash
ln -s /ocean/projects/cis260009p/<access-id>/ ~/workspace

# 推荐同时将 uv/pip/HuggingFace 缓存重定向到 Ocean 存储，彻底根治配额不足：
export UV_CACHE_DIR=~/workspace/.cache/uv
export PIP_CACHE_DIR=~/workspace/.cache/pip
export HF_HOME=~/workspace/.cache/huggingface
```

#### Q3：Problem 3 前向测试全过（如 `test_decoder_lm_student`），但注意力与 TransformerLayer 梯度断言失败！

**症状**：`test_decoder_lm_student` 前向通过，但在 `test_multihead_attention_student`、`test_transformer_layer_1_student`、`test_transformer_layer_2_student` 中遭遇梯度校验失败。

<div class="intuition-box">
<div class="box-label">深层根因定位：检查 HW2 复制过来的 minitorch/autodiff.py！</div>

官方文档指出：这类「前向全对、多分支反向全错」几乎总是因为 `minitorch/autodiff.py` 中 `backpropagate` 的梯度字典更新写法存在隐患——**在用 `p_deriv` 更新 `deriv_dict` 时，需要显式地加上 `0.0`**。

**为什么加 `0.0` 能救命？**

在 Transformer 中，同一份隐藏状态 $X$ 会同时分叉流向多条路径（残差直连 + `q_projection` + `k_projection` + `v_projection`，构成密集的菱形计算图）。如果你的 `backpropagate` 写成：

```python
# 存在隐患的写法：首次写入直接绑定对象引用，或依赖原地修改
if parent.unique_id not in deriv_dict:
    deriv_dict[parent.unique_id] = p_deriv
else:
    deriv_dict[parent.unique_id] += p_deriv   # 若 += 触发原地修改，会污染共享底层 buffer！
```

当 `p_deriv` 是某个上游共享张量或视图时，后续分支的 `+=` 会直接污染原张量。改为显式非原地加法（初始化为 `0.0` 并使用 `deriv_dict[uid] = deriv_dict[uid] + p_deriv`）：

```python
# 安全写法：强制分配独立梯度张量，杜绝别名污染与标量/张量类型错位
deriv_dict[parent.unique_id] = deriv_dict.get(parent.unique_id, 0.0) + p_deriv
```

这会强制生成新张量执行累加，彻底消除多分支残差网络中的梯度串扰。

</div>

---

## 7. 工程自检 Q&A

{% details 自检 1：如果忘记在 MultiHeadAttention 中给未来位置加因果掩码 M，训练和推理分别会出现什么现象？ %}

**解析**：
1. **训练阶段（虚假完美收敛）**：由于 `DecoderLM` 的训练目标是给定位置 $0 \dots t$ 预测位置 $t+1$，如果缺少因果掩码，第 $t$ 个位置的注意力头可以直接 attend 到第 $t+1$ 个位置的 token，模型只需学会「把右邻 token 恒等拷贝过来」就能让训练 loss 迅速暴跌至接近 `0`。
2. **推理阶段（灾难性崩塌）**：在 `generate` 自回归解码时，未来 token 根本还不存在，模型失去了「偷看右邻」的捷径，生成结果瞬间退化为无意义重复片段，验证集 BLEU 惨不忍睹（往往 $< 2$）。因此看到「训练 loss 极低但验证 BLEU 极差」时，第一检查项就是因果掩码的符号与广播维度是否正确。

{% enddetails %}

{% details 自检 2：为什么在 Pre-LN Transformer 架构的 DecoderLM 顶部必须多加一层最终 LayerNorm（ln_f），而 Post-LN 不需要？ %}

**解析**：
在 Post-LN 中，每一层输出前都经过 `LayerNorm`，因此第 $L$ 层的输出自然满足零均值、单位方差的归一化分布，可以直接送入 `lm_head`。但在 Pre-LN 中，`LayerNorm` 仅作用在进入子层（MHA / FFN）的分支上，**残差主干 $H^{(L)} = H^{(0)} + \sum_\ell (\Delta_{\text{MHA}}^{(\ell)} + \Delta_{\text{FFN}}^{(\ell)})$ 从未经过归一化**。随着层数 $L$ 增加，残差主干的激活方差会按 $O(L)$ 累积放大。若不经顶部 `ln_f` 重新归一化就直接乘以 `lm_head`，输出的 logits 幅度会随深度失控，触发 Softmax 饱和与训练不稳定。

{% enddetails %}

{% details 自检 3：为什么 HW3 将 Tensor 底层存储从 float64 切到 float32 后，仍需要 HW4 的 CUDA 融合核来进一步加速？ %}

**解析**：
HW3 虽然通过 FP32 将显存占用与访存量减半，但每个复合算子（如 `LayerNorm1d`、`softmax`、`logsumexp`）都是用多个细粒度 MiniTorch 原语（`mean`、`sub`、`mul`、`exp`、`sum`、`div`）拼装而成：
1. **反复往返全局显存（HBM）**：例如单次 `LayerNorm1d` 需要启动 6～8 个独立 CUDA Kernel，每个中间张量都要先写回 HBM 再被下一个 Kernel 读出，算术强度极低，完全卡死在 HBM 带宽墙上；
2. **高昂的 Python/FFI 调度开销**：每次小算子调用都要跨越 Python $\to$ `ctypes` $\to$ `cudaMalloc` / `cudaMemcpy` / `cudaFree` 链路。
[HW4 · Transformer 融合核](../hw4-transformer-cuda/) 与 [L08 · Transformer GPU 加速](../lec08-transformer-acc/) 正是通过手写融合 Softmax 与融合 LayerNorm CUDA Kernel，将整条算子链压缩在单次片上寄存器 / Shared Memory 扫描内完成，从而带来数量级的端到端加速。

{% enddetails %}
