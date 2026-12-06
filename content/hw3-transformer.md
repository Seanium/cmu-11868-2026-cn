本作业在 MiniTorch 框架中继续扩展核心神经网络模块，目标是从零实现一个仅解码器（Decoder-only）的 Transformer 架构（GPT-2），并在 IWSLT14 德英（German-English）机器翻译任务上完成模型训练与性能评测。

> **时间预警**：问题 4 的完整训练流程可能需要至少 **10 小时**，请务必提前预留充足的计算与调试时间。
>
> 配套理论基础详见 [Lecture 05：大语言模型架构与预训练](../lec05-llm-architecture/)、[Lecture 06：分词与嵌入系统](../lec06-tokenization/) 与 [Lecture 07：自回归生成与投机解码](../lec07-decoding/)；前置算子与自动微分框架依赖详见 [Assignment 1：CUDA 编程](../hw1-cuda/) 与 [Assignment 2：MiniTorch 框架](../hw2-minitorch/)。

### 题目与分值总览

| 题目模块 | 分值 | 目标文件 | 代码填充标记 | 核心任务与验证命令 |
| :--- | :---: | :--- | :--- | :--- |
| 问题 1：张量算子函数 | 20 分 | `minitorch/nn.py` | `BEGIN ASSIGN3_1` – `END ASSIGN3_1` | 实现 `logsumexp`、`softmax_loss`；`pytest -k "test_logsumexp_student"` 等 |
| 问题 2：基础网络模块 | 20 分 | `minitorch/modules_basic.py` | `BEGIN ASSIGN3_2` – `END ASSIGN3_2` | 实现 `Linear`、`Dropout`、`LayerNorm1d`、`Embedding` |
| 问题 3：Decoder-only Transformer 模型 | 40 分 | `minitorch/transformer.py` | `BEGIN ASSIGN3_3` – `END ASSIGN3_3` | 实现 `MultiHeadAttention`、`TransformerLayer`、`DecoderLM` |
| 问题 4：机器翻译流水线 | 20 分 | `project/run_machine_translation.py` | `BEGIN ASSIGN3_4` – `END ASSIGN3_4` | 实现 `generate` 并在 IWSLT14（De-En）训练至 BLEU 约 $20 \pm 2$ |
| **总计** | **100 分** | | | 私有 MiniTorch 单元测试 + IWSLT 机器翻译评估结果 |

## 作业环境配置（Homework Setup）

本作业的初始代码仓库位于 [llmsystem/llmsys_hw3](https://github.com/llmsystem/llmsys_hw3.git)（`llmsys_hw3`）。

### 代码配置步骤（Setting up Your Code）

#### 步骤 1：安装依赖（Step 1: Install Requirements）

请确保本地或计算节点已安装 **Python 3.12+**，并依次运行以下命令克隆仓库、加载 CUDA 模块、配置虚拟环境并安装全部依赖：

```bash
git clone https://github.com/llmsystem/llmsys_hw3.git
cd llmsys_hw3

# load the CUDA module
module load cuda/12.4.0

# create a virtual environment and activate it
uv venv --python=3.12
source .venv/bin/activate

# install the requirements
uv pip install -r requirements.extra.txt
uv pip install -r requirements.txt

# install miniTorch in editable mode
uv pip install -e .
```

#### 步骤 2：从 Assignment 1 与 Assignment 2 复制文件（Step 2: Copy Files from Assignment 1 & 2）

将此前作业中已完成的文件复制到本仓库的指定路径：

- `llmsys_hw2/minitorch/autodiff.py` → `minitorch/autodiff.py`
- `llmsys_hw2/project/run_sentiment.py` → `project/run_sentiment_linear.py`

> **注意**：情感分类脚本在目标路径中的文件名后缀略有不同，增加了 `"_linear"` 后缀。

#### 步骤 3：从 Assignment 1 复制核函数实现（Step 3: Copy Functions from Assignment 1）

从 `llmsys_hw1/src/combine.cu` 中**仅提取并迁移**以下四个核函数的实现到本仓库的 `src/combine.cu` 中，切勿直接覆盖整个文件：

- `MatrixMultiplyKernel`
- `mapKernel`
- `zipKernel`
- `reduceKernel`

**为何仅复制函数体而非整文件覆盖**：相较于 Assignment 2，本作业对 `combine.cu` 与 `cuda_kernel_ops.py` 进行了以下底层改动：

1. GPU 显存的分配、释放以及内存拷贝操作（包括主机到设备 Host-to-Device 与设备到主机 Device-to-Host 传输）已从 `cuda_kernel_ops.py` 迁移至 `combine.cu`。
2. `Tensor._tensor._storage` 的底层数据类型已从 `numpy.float64` 更改为 `numpy.float32`。

#### 步骤 5：编译 CUDA 核函数（Step 5: Compile CUDA Kernels）

> **编号说明**：官方作业文档此处章节编号由 Step 3 直接跳至 Step 5，以下沿用原文档编号。

运行编译脚本以构建 CUDA 核函数共享库：

```bash
bash compile_cuda.sh
```

## 实现 Decoder-only Transformer 模型（Implementing a Decoder-only Transformer Model）

你将在 `minitorch/transformer.py`（原文档此处偶见笔误 `minitorch/transformer.py.py`）中实现一个 Decoder-only Transformer 模型。在此之前，你需要先在 `minitorch/modules_basic.py` 中实现一系列基础神经网络模块，实现方式与 Assignment 2 中的 `Linear` 模块类似。

本作业复现论文 *Language Models are Unsupervised Multitask Learners* 中所描述的 **GPT-2** 架构。动手编码前，请仔细阅读下述各题的实现细节要求。

## 问题 1：实现张量算子函数（20 分）

你需要在 `minitorch/nn.py` 中实现以下两个函数（代码区域以 `BEGIN ASSIGN3_1` 与 `END ASSIGN3_1` 标注）：

- `logsumexp`
- `softmax_loss`

Softmax 损失（Softmax + Cross-Entropy，交叉熵损失）的数学公式如下：

$$\ell(z, y) = \log\left(\sum_{i=1}^k \exp(z_i)\right) - z_y$$

更多推导与数值稳定性细节请参阅课程讲义幻灯片。

### Softmax 损失函数（Softmax Loss Function）

`softmax_loss` 函数的输入参数包括：

- `logits`：形状为 `(minibatch, C)` 的张量，其中每一行代表一个样本在经过 Softmax 之前的原始对数几率（Raw Logits）。
- `target`：形状为 `(minibatch,)` 的张量，其中每个元素对应一个样本的真实类别索引。

你应当组合使用 `logsumexp`、`one_hot` 以及其他张量算子来高效计算该损失（官方参考实现仅需 3 行代码）。

> **注意**：该函数无需额外设置 `reduction=None`，应直接返回未做批次归约的逐样本损失，最终输出张量的形状必须为 `(minibatch,)`。

### 验证实现（Check implementation）

正确实现上述函数后，你应当能够通过标记为 `logsumexp` 与 `softmax_loss` 的单元测试：

```bash
python -m pytest -l -v -k "test_logsumexp_student"
python -m pytest -l -v -k "test_softmax_loss_student"
```

## 问题 2：实现基础模块（20 分）

你需要在 `minitorch/modules_basic.py` 中实现以下四个模块（代码区域以 `BEGIN ASSIGN3_2` 与 `END ASSIGN3_2` 标注）：

- `Linear`：可复用你在 Assignment 2 中的实现，但需要稍作适配以支持新增的 `backend` 参数。
- `Dropout`：对输入张量施加 Dropout 正则化。
  - **注意**：当 `self.training` 标志为 `False` 时，不得将输入张量中的任何元素置零。为了与自动评测系统（Autograder）的随机数种子保持一致，请务必使用 `np.random.binomial` 生成掩码（Mask）。
- `LayerNorm1d`：对二维张量执行层归一化（Layer Normalization）。
- `Embedding`：将固定词表大小的独热（One-hot）词向量索引映射为稠密词嵌入向量（Embeddings）。

### 验证实现（Check implementation）

正确实现上述模块后，你应当能够通过标记为 `linear`、`dropout`、`layernorm` 与 `embedding` 的单元测试：

```bash
python -m pytest -l -v -k "test_linear_student"
python -m pytest -l -v -k "test_dropout_student"
python -m pytest -l -v -k "test_layernorm_student"
python -m pytest -l -v -k "test_embedding_student"
```

## 问题 3：实现 Decoder-only Transformer 语言模型（40 分）

最后，你将在 `minitorch/transformer.py` 中结合前述算子与模块，利用以下四个组件完成 GPT-2 架构的实现（代码区域以 `BEGIN ASSIGN3_3` 与 `END ASSIGN3_3` 标注）：

- `MultiHeadAttention`：实现带因果掩码的多头自注意力（Masked Multi-Head Attention）。
- `FeedForward`：实现前馈神经网络（Feed-Forward Network）运算。**【框架已为你预先实现】**
- `TransformerLayer`：实现采用 Pre-LN 架构的单层 Transformer。
- `DecoderLM`：整合词嵌入、位置编码与多层 Transformer，构成完整的解码器语言模型。

### MultiHeadAttention

GPT-2 采用多头注意力机制（Multi-Head Attention），即从输入 $X$ 线性投影得到的每个 $K, Q, V$ 张量都会被拆分为 $h$ 个注意力头（Heads）。自注意力运算在每个批次（Batch）和每个注意力头上并行执行，随后将输出结果重塑（Reshape）回目标维度，并最终通过输出投影层（Output Projection Layer）。

#### 在 `project_to_query_key_value` 中将 $X$ 投影为 $Q, K^T, V$

在 `project_to_query_key_value` 函数中，通过将输入张量 $X \in \mathbb{R}^{B \times S \times D}$ 进行线性投影生成 $K, Q, V$ 矩阵，其中 $B$ 表示批大小（Batch Size），$S$ 表示序列长度（Sequence Length），$D$ 表示隐藏层维度（Hidden Dimension）。形式化地，设 $h$ 为注意力头数，$D$ 为输入维度，$D_h$ 为每个注意力头的维度，满足 $D = h \times D_h$：

1. 将 $X \in \mathbb{R}^{B \times S \times D}$ 投影得到 $Q, K, V \in \mathbb{R}^{B \times S \times D}$（提示：实际上也可以通过单个线性层完成投影，再将输出切分为三份）。
2. 将 $Q \in \mathbb{R}^{B \times S \times (h \times D_h)}$ 展开（Unravel / Reshape）为 $Q \in \mathbb{R}^{B \times S \times h \times D_h}$。
3. 将 $Q \in \mathbb{R}^{B \times S \times h \times D_h}$ 维度重排（Permute）为 $Q \in \mathbb{R}^{B \times h \times S \times D_h}$。

> **注意**：对矩阵 $V$ 执行相同的展开与维度重排操作；对于矩阵 $K$，请特别注意额外对其最后两个维度进行转置，以得到 $K^T \in \mathbb{R}^{B \times h \times D_h \times S}$。

#### 计算自注意力（Computing Self-Attention）

设 $Q_i, K_i, V_i$ 分别表示第 $i$ 个注意力头的查询（Queries）、键（Keys）和值（Values）。你需要使用框架已为你实现的批量矩阵乘法（Batched Matrix Multiplication），跨每个批次和每个注意力头计算：

$$\text{softmax}\left(\dfrac{Q_i K_i^T}{\sqrt{D_h}} + M\right) V_i$$

其中 $M$ 为因果掩码（Causal Mask），用于阻止 Transformer 关注序列中未来位置的 Token——这对自回归语言模型（Auto-regressive Language Model）至关重要。

在返回最终结果之前，设 $A \in \mathbb{R}^{B \times h \times S \times D_h}$ 表示自注意力计算的输出张量，你需要依次执行以下变换：

1. 将 $A$ 维度重排（Permute）为 $A \in \mathbb{R}^{B \times S \times h \times D_h}$。
2. 将 $A$ 重塑（Reshape）为 $A \in \mathbb{R}^{B \times S \times D}$。
3. 最后，将自注意力输出送入输出投影层（Out Projection Layer）。

### FeedForward

课程框架已为你实现 `FeedForward` 模块。该模块由两个线性层以及夹在中间的激活函数构成，你可以直接阅读源码实现作为参考。

### TransformerLayer

将 `MultiHeadAttention` 与 `FeedForward` 模块组合为单个 Transformer 层。GPT-2 采用的是 **Pre-LN 架构**（Pre-Layer Normalization，前置层归一化）。请严格遵循如下 Pre-LN 变体结构实现（对应论文 *On Layer Normalization in the Transformer Architecture* 中的架构对比图）：

- **(a) Post-LN Transformer 层**（传统原始 Transformer，本作业不采用）：
  $$x' = \text{LayerNorm}\big(x + \text{MultiHeadAttention}(x)\big), \qquad y = \text{LayerNorm}\big(x' + \text{FeedForward}(x')\big)$$
- **(b) Pre-LN Transformer 层**（GPT-2 采用，本作业须实现此变体）：
  $$x' = x + \text{MultiHeadAttention}\big(\text{LayerNorm}(x)\big), \qquad y = x' + \text{FeedForward}\big(\text{LayerNorm}(x')\big)$$

关于 Post-LN 与 Pre-LN 的梯度动力学差异与更多细节，请参阅论文 *On Layer Normalization in the Transformer Architecture*。

### DecoderLM

整合上述所有组件，构建完整的解码器语言模型（原作业网页附有 Transformer Decoder 架构示意图）。给定形状为 $(\text{batch size}, \text{sequence length})$ 的输入张量 $X$，前向传播依次执行以下五个步骤：

1. 获取输入 $X$ 对应的词嵌入（Token Embeddings）与位置嵌入（Positional Embeddings）。
2. 将两种嵌入逐元素相加（参见 *Jurafsky and Martin, Chapter 10.1.3*），并送入一个 Dropout 层。
3. 将得到的形状为 $(\text{batch size}, \text{sequence length}, \text{embedding dimension})$ 的张量依次送入所有 Transformer 层（`TransformerLayer`）。
4. 对最后一层 Transformer 的输出应用一个最终的 `LayerNorm`。
5. 使用最终的线性层（Linear Layer）将隐藏层维度映射至词表大小（Vocabulary Size），以便后续执行推理生成或损失计算。

### 验证实现（Check implementation）

正确实现上述组件后，你应当能够通过标记为 `multihead`、`transformerlayer` 与 `decoderlm` 的单元测试：

```bash
python -m pytest -l -v -k "test_multihead_attention_student"
python -m pytest -l -v -k "test_transformer_layer_1_student"
python -m pytest -l -v -k "test_transformer_layer_2_student"
python -m pytest -l -v -k "test_decoder_lm_student"
```

## 问题 4：机器翻译流水线（20 分）

在 IWSLT（德语到英语，De-En）数据集上实现机器翻译的训练与推理流水线。你需要在 `project/run_machine_translation.py` 中实现以下函数（代码区域以 `BEGIN ASSIGN3_4` 与 `END ASSIGN3_4` 标注）：

### 1. `generate`

基于贪心解码（Argmax Decoding），使用模型为给定的源语言序列生成对应的目标语言序列。注意：该函数逐条（one-by-one）处理样本，而非以批量（Batched）方式执行生成。

```python
def generate(model, examples, src_key, tgt_key, tokenizer, model_max_length, backend, desc):
    ...
```

#### 参数（Parameters）

- `model`：用于序列生成的语言模型。
- `examples`：包含源语言序列的数据集样本集合。
- `src_key`：用于在样本字典中读取源语言文本的键名。
- `tgt_key`：用于在样本字典中读取目标语言文本的键名。
- `tokenizer`：用于对文本进行编码与解码的分词器。
- `model_max_length`：模型所支持的最大序列长度。
- `backend`：MiniTorch 张量所使用的计算后端。
- `desc`：生成过程的描述文本（用于进度条显示）。

#### 返回值（Returns）

- 一个文本字符串列表，每一项对应生成出的目标语言序列。

#### 说明（Note）

建议仔细阅读同一文件中的 `collate_batch` 与 `loss_fn` 函数，以完整理解该训练流水线中的数据预处理、批次整理与损失计算步骤。

### 性能测试（Test Performance）

补全所有待实现代码块后，运行以下命令启动训练与评估：

```bash
python project/run_machine_translation.py
```

模型翻译输出与 BLEU 分数将自动保存在 `./workdir_vocab10000_lr0.02_embd256` 目录中。正常情况下，第 1 个 Epoch 的 BLEU 分数应在 **7** 左右，训练 10 个 Epoch 后应达到 **20** 左右。在 PSC 集群的 V100 GPU 上，每个 Epoch 约耗时 **1 小时**。

你可以自由调整以下超参数以获得更优性能：

- 学习率（Learning rate）
- 词表大小（Vocabulary size）
- 词嵌入维度（Embedding dimension）
- Transformer 层数（Number of transformer layers）
- 注意力头数（Number of heads）
- Dropout 比率（Dropout rate）

> **注意**：默认超参数配置**并不保证**一定能获得良好效果（例如可能出现 `nan` 梯度爆炸/数值溢出），你可能需要根据实际训练表现自行调优超参数。

### 参考性能（Reference Performance）

官方参考运行结果（原作业页面附有训练日志与指标截图）：使用合理配置在 IWSLT14（De-En）上训练 10 个 Epoch 后，验证/评估 BLEU 分数可稳定收敛至 **20 左右**（首轮 Epoch 约 7，PSC V100 单卡每 Epoch 耗时约 1 小时）。

## 提交要求与评分标准（Submission）

请将整个 `llmsys_hw3` 目录打包为 `.zip` 压缩文件并提交至 Canvas。压缩包内须包含以下全部内容：

1. **完整代码库**（The full codebase）。
2. **训练结果目录**，格式类似 `workdir_vocab10000_lr0.02_embd256`（若你调整过超参数，目录名称可能会略有不同）。只需提交**表现最优的那一个**结果目录即可。
3. **训练进度截图**：无需截取完整训练日志，只需包含最后几行训练输出以及你的 Shell 提示符（例如 `[<access-id>@<hostname> llmsys_hw3] $`）。如果你使用 `sbatch` 提交后台训练任务，则可直接提交 Slurm 输出日志文件（例如 `slurm-*.out`）作为替代。

**评分标准**：提交的代码将被自动编译，并依据以下两部分进行评分：

1. 针对 MiniTorch 框架实现的私有测试用例（Private Test Cases）；
2. 在 IWSLT 数据集上的机器翻译评估结果（Eval Results）。

通过全部测试用例且 BLEU 分数达到 $20 \pm 2$ 即可获得满分。

> **节省提交空间提示**：打包提交前，你可以删除 `tests/data/` 目录下的文件以减小压缩包体积。

## 常见问题（FAQ）

### Q1：运行 PyTorch 时出现 `Aborted (core dumped)`（`nvcc` 与 NVIDIA 驱动不兼容）

如果在运行 PyTorch 时遇到 `"Aborted (core dumped)"` 错误，通常是因为 `nvcc` 版本与 PyTorch 所使用的 NVIDIA 驱动版本不兼容。该问题常见于以下两种情况：

- `nvcc`（CUDA 编译器）版本高于当前 NVIDIA 驱动所支持的最高 CUDA 版本；
- 当前安装的 PyTorch 预编译版本所针对的 CUDA 版本与系统已安装的 CUDA 版本不匹配。

要解决该问题，需将 CUDA 降级至当前 NVIDIA 驱动支持的最高版本，并安装与之匹配的 PyTorch 版本。

#### 解决方案：降级 CUDA 以避免 Core Dump 错误

可行方案之一是切换至 **CUDA 12.1**（具备完善的 PyTorch 兼容构建包）：

1. **卸载所有现有 PyTorch 版本**

```bash
pip uninstall torch torchvision torchaudio -y
```

2. **加载 CUDA 12.1 模块**

由于系统中已预装 CUDA 12.1，运行以下命令切换环境模块：

```bash
module purge
module load cuda-12.1
```

验证当前 CUDA 编译器与驱动版本：

```bash
nvcc --version
nvidia-smi
```

3. **安装对应 CUDA 12.1 的 PyTorch**

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

4. **验证安装结果**

运行以下 Python 脚本检查 CUDA 是否正常可用：

```python
import torch
print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())
print("CUDA Version:", torch.version.cuda)
```

如果 `torch.cuda.is_available()` 返回 `False`，请重新检查 CUDA 模块加载与安装配置。

### Q2：`OSError: [Errno 122] Disk quota exceeded`

登录 PSC 集群后，终端显示的资源面板（Resource Panel）会列出集群为你分配的计算与磁盘配额（由全体选课学生共享存储池）。

例如，你的 Ocean 存储默认目录路径为 `/ocean/projects/cis260009p/<access-id>/`。你可以通过以下命令将 Ocean 存储目录软链接到自己的主目录下：

```bash
ln -s /ocean/projects/cis260009p/<access-id>/ ~/workspace
```

该命令会创建一个名为 `workspace` 的符号链接（Symbolic Link）指向你的 Ocean 存储目录。此后存放在 `~/workspace` 中的所有文件都将实际写入 Ocean 存储空间，避免触发主目录磁盘配额上限。

### Q3：问题 3 中前向传播测试通过，但梯度断言失败

如果你顺利通过了 `test_decoder_lm_student` 测试，但在 `test_multihead_attention_student`、`test_transformer_layer_1_student` 与 `test_transformer_layer_2_student` 中未能通过梯度断言（Gradient Assertions），很可能是 `autodiff.py` 中的梯度累加计算方法存在问题。

请仔细检查 `autodiff.py` 中的 `backpropagate` 函数：在用 `p_deriv` 更新 `deriv_dict` 时，可能需要显式地向 `deriv_dict` 中累加 `0.0`（以正确处理初始化或张量原地/拷贝语义问题）。
