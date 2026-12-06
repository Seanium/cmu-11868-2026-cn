本作业的目标是实现一个基础深度学习框架 **MiniTorch**，使其能够对张量（Tensor）执行带有自动微分（Automatic Differentiation）及必要算子的运算。在本作业中，我们将构建一个用于句子情感分类任务的前馈神经网络（Feedforward Neural Network），并使用 Python 完成自动微分框架、基础神经网络架构以及训练与评估算法的实现。

> 配套理论基础详见 [Lecture 04：深度学习框架与自动微分](../lec04-dlframework/)，前置 CUDA 核函数依赖详见 [Assignment 1：CUDA 并行核函数编程](../hw1-cuda/)。

| 题目模块 | 分值 | 目标文件 | 代码填充标记 | 验证命令 |
| :--- | :--- | :--- | :--- | :--- |
| 问题 1：自动微分 | 40 分 | `minitorch/autodiff.py` | `BEGIN HW2_1` – `END HW2_1` | `python -m pytest -l -v -k "autodiff"` |
| 问题 2：神经网络架构 | 30 分 | `project/run_sentiment.py` | `BEGIN HW2_2` – `END HW2_2` | `python -m pytest -l -v -k "linear"` / `"network"` |
| 问题 3：训练与评估 | 30 分 | `project/run_sentiment.py` | `BEGIN HW2_3` – `END HW2_3` | `bash run_sentiment.sh`（验证集准确率 $\ge 75\%$） |

## 环境配置（Environment Setup）

初始代码仓库位于 [llmsystem/llmsys_hw2](https://github.com/llmsystem/llmsys_hw2)（`llmsystem/llmsys_hw2.git`）。

请先检查本地 Python 版本（要求 **Python 3.12+**），运行以下任一命令：

```bash
python --version
python3 --version
```

强烈建议配置独立的虚拟环境（Virtual Environment）。虚拟环境可以仅安装本作业所需的依赖包，而不影响系统的其他环境。课程推荐使用 `uv`——它轻量且易于使用（详见 [uv 入门教程](https://docs.astral.sh/uv/getting-started)），并支持为环境指定精确的 Python 版本。

运行以下命令创建并激活虚拟环境（提供 `uv` 与 `conda` 两种方案）：

```bash
# uv guideline
uv venv --python=3.12
source .venv/bin/activate

# If you use conda, 
# please load conda module before creating a new env
# module load anaconda3/2024.10-1
# replace <env_name> with the name of your env
conda create -n <env_name> python=3.12
conda activate <env_name>
```

随后从 Git 仓库克隆初始代码并安装依赖包（若在 PSC 集群上运行，请在安装依赖前先加载 CUDA 模块 `module load cuda/12.4.0`）：

```bash
git clone https://github.com/llmsystem/llmsys_hw2.git
cd llmsys_hw2
# If you are using PSC, 
# please load the CUDA module before installing packages:
# module load cuda/12.4.0

# uv guideline
uv pip install -r requirements.txt
uv pip install -Ue .

# conda guideline
pip install -r requirements.txt
pip install -Ue .
```

运行以下命令确认环境与 `minitorch` 已正确安装：

```bash
python -c "import minitorch; print('Success: minitorch is installed correctly');" 2>/dev/null || echo "Error: Failed to import minitorch. Please check your installation."
```

## 代码目录结构（Code Files Layout）

本作业涉及的核心代码目录布局如下：

```text
minitorch/                  # The minitorch source code
    autodiff.py             # Automatic differentiation implementation
                              (problem 1)
project/
    run_sentiment.py        # Network and training codes for training for
                              the sentence sentiment classification task 
                              (problem 2 & problem 3)
```

## 复制并编译 CUDA 内核代码（Copy Kernel Code）

在开始 HW2 之前，请确保你已将在 [Assignment 1（HW1）](../hw1-cuda/) 中完成的 `src/combine.cu` 复制到 HW2 仓库的对应路径下。完成复制后，运行以下命令编译 CUDA 核函数共享库：

```bash
mkdir -p minitorch/cuda_kernels 
nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
```

你也可以运行仓库提供的迁移脚本自动完成上述复制与编译流程：

```bash
python migrate_kernel.py --hw1-dir <hw1 path> --hw2-dir <hw2 path>
```

## 问题 1：自动微分（40 分）

本部分要求实现自动微分引擎。框架已在 `minitorch.Function.backward` 调用中为内部 Python 算子提供了导数运算实现。你的任务是编写自动微分所需的两个核心函数：`topological_sort` 与 `backpropagate`，从而实现计算图（Computation Graph）遍历及沿图反向计算梯度。

请在 `minitorch/autodiff.py` 中补全以下函数。需要填写代码的位置已使用 `BEGIN HW2_1` 与 `END HW2_1` 标注。

> **注意**：动手实现前，请务必查阅 `class Variable(Protocol)` 中定义的所有接口方法！

### 1. 实现拓扑排序（Implement topological sort）

实现计算图的逆拓扑序（Reversed Topological Order）计算。

**提示**：

- 确保以后序深度优先搜索（Post-order Depth-First Search）的方式遍历计算图。
- 当当前节点的所有子节点（上游依赖节点）均已访问完毕后，将当前节点插入结果序列列表的最前端。

```python
def topological_sort(variable: Variable) -> Iterable[Variable]:
    """
    Computes the topological order of the computation graph.
    """
    ...
```

### 2. 实现反向传播（Implement backpropagate）

在计算图上执行反向传播（Backpropagation），以计算各个叶子节点（Leaf Nodes）的导数。

**提示**：

- 按照拓扑排序得到的顺序遍历计算图节点。
- 若当前节点为叶子节点，则应将其导数累加（Accumulate）到该节点上。
- 否则，通过链式法则（Chain Rule）将导数继续向前驱节点传播。

```python
def backpropagate(variable: Variable, deriv: Any) -> None:
    """
    Runs backpropagation on the computation graph in order to
    compute derivatives for the leave nodes.
    """
    ...
```

### 3. 验证实现（Check implementation）

正确完成上述函数后，你应当能够通过所有标记为 `autodiff` 的单元测试：

```bash
python -m pytest -l -v -k "autodiff"
```

## 问题 2：神经网络架构（30 分）

本部分要求实现神经网络架构。请在 `project/` 目录下的 `run_sentiment.py` 中补全以下类与方法。需要填写代码的位置已使用 `BEGIN HW2_2` 与 `END HW2_2` 标注。

### 1. 实现线性层（Implement Linear layer）

实现线性层（Linear Layer），其中权重（Weights）采用二维矩阵表示，偏置（Bias）采用一维向量表示。你需要同时实现 `Linear` 类的初始化函数 `__init__` 与前向传播函数 `forward`。编写代码前请仔细阅读源码中的注释。

**提示**：

- 请务必使用 `RParam` 函数来初始化参数。
- 可以使用 `minitorch.tensor` 的 `view` 方法进行张量形状重塑（Reshape）。

```python
class Linear(minitorch.Module):
    def __init__(self, in_size, out_size):
        ...
    def forward(self, x):
        ...
```

### 2. 实现 Network 类（Implement Network class）

实现用于训练的完整神经网络。你需要同时实现 `Network` 类的初始化函数 `__init__` 与前向传播函数 `forward`。编写代码前请仔细阅读源码中的注释。

该多层感知机（MLP）用于 SST-2 句子情感分类任务，前向计算须严格遵循以下四个步骤：

1. 沿句子长度维度（Sentence Length）对词向量求平均。
2. 经过一个映射到 `hidden_dim` 的 `Linear` 线性层，随后依次应用 `ReLU` 激活与 `Dropout`。
3. 经过一个映射到类别数 $C$（Number of Classes）的 `Linear` 线性层。
4. 应用 `sigmoid` 激活函数输出预测概率。

**提示**：

- 可以使用 `minitorch.nn.dropout` 实现 Dropout，使用 `minitorch.tensor.relu` 实现 ReLU。

```python
class Network(minitorch.Module):
    """
    Implement a MLP for SST-2 sentence sentiment classification.
    
    This model should implement the following procedure:
    
    1. Average over the sentence length.
    2. Apply a Linear layer to hidden_dim followed by a ReLU and Dropout.
    3. Apply a Linear to size C (number of classes).
    4. Apply a sigmoid.
    """
    def __init__(
        self,
        embedding_dim=50,
        hidden_dim=32,
        dropout_prob=0.5,
    ):
        ...
    
    def forward(self, embeddings):
        """
        embeddings tensor: [batch x sentence length x embedding dim]
        """
        ...
```

### 3. 验证实现（Check implementation）

正确完成上述类与方法后，你应当能够通过所有标记为 `linear` 与 `network` 的单元测试：

```bash
python -m pytest -l -v -k "linear"
python -m pytest -l -v -k "network"
```

## 问题 3：训练与评估（30 分）

本部分要求编写模型训练与评估代码，并在句子情感分类任务上训练上述简单 MLP 模型。需要填写代码的位置已使用 `BEGIN HW2_3` 与 `END HW2_3` 标注。

### 1. 实现交叉熵损失函数（Implement cross entropy loss function）

实现用于情感分类任务的二元交叉熵损失函数（Binary Cross Entropy Loss），用于计算模型预测输出 `out` 与真实标签 `y` 之间的损失值。编写代码前请仔细阅读源码中的注释。

对于批量大小为 $N$、模型预测概率为 $\hat{y}_i \in (0, 1)$、真实二元标签为 $y_i \in \{0, 1\}$ 的样本，二元交叉熵损失定义为：

$$\mathcal{L}(\hat{y}, y) = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \log(\hat{y}_i) + (1 - y_i)\log(1 - \hat{y}_i) \Big]$$

课程作业网页给出的函数签名为：

```python
def binary_cross_entropy_loss(out, y):
    ...
```

> **版本提示**：仓库初始 README（`llmsys_hw2.md`）中该函数写作 `cross_entropy_loss(out, y)`。实际编写时请直接以克隆得到的 `project/run_sentiment.py` 中 `BEGIN HW2_3` 与 `END HW2_3` 之间的现有函数名为准，切勿随意修改函数签名。

```python
def cross_entropy_loss(out, y):
    ...
```

### 2. 实现训练循环（Implement training loop）

补全模型训练（Training）与验证（Validation）循环逻辑。编写代码前请仔细阅读源码中的注释。此外，强烈建议调用框架提供的 `default_log_fn` 函数来打印验证集准确率——自动评测脚本将解析这些输出用于评分。

```python
class SentenceSentimentTrain:
    '''
    The trainer class of sentence sentiment classification
    '''
    ...
    def train(self, data_train, ...):
        ...
```

### 3. 训练网络（Training the network）

在 **SST-2**（Stanford Sentiment Treebank，斯坦福情感树库）数据集上训练该神经网络，并记录你的训练与验证结果：

```bash
bash run_sentiment.sh
```

你的模型应当能够达到 **大于或等于 75%** 的最佳验证集准确率（Best Validation Accuracy）。首次运行训练前，脚本需要下载 GloVe 词嵌入文件，这可能会花费一定时间，请耐心等待。

## 提交要求与评分方式（Submission）

请将整个 `llmsys_hw2` 目录打包为 `.zip` 压缩文件并提交至 Canvas。为避免上传文件体积过大，打包时请排除与源代码无关的文件与目录，例如 `.venv`、`.git` 以及 Python 缓存文件（如 `__pycache__`）等。

提交的代码将被自动编译，并使用私有测试用例（Private Test Cases）进行自动评测与评分。

## 常见问题（FAQs）

1. **无法达到 75% 的准确率，我该怎么办？**

   我们在 `run_sentiment.py` 中已经为你提供了一组默认超参数，但你也可以自由尝试其他配置（例如改用 SGD 优化器或调整学习率）。如果调优后仍然无法突破 75% 的验证集准确率，请前往助教答疑时间（Office Hours），我们可以一起排查调试。

2. **我的自动微分实现看起来没有问题，但测试未通过，我该怎么办？**

   请确保你彻底理解 `Variable` 协议（`class Variable(Protocol)`）以及计算图的数据结构。重点检查 `topological_sort` 中的节点顺序是否满足逆拓扑序要求，并确认在 `backpropagate` 中对叶子节点的梯度累加处理是否正确。

3. **训练耗时非常长，这正常吗？**

   在 CPU 上进行训练确实需要一定时间，尤其是第一个 Epoch。但如果耗时异常过长（每个 Epoch 超过 30 分钟），请检查代码实现中是否存在潜在的性能瓶颈或低效运算，或前往答疑时间寻求帮助。
