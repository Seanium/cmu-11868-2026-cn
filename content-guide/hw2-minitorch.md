<div class="takeaway">

**本作业核心定位**：Assignment 2 承接 [HW1 · CUDA 编程](../hw1-cuda/) 的底层并行核函数与 [L04 · 深度学习框架与自动微分](../lec04-dlframework/) 的计算图理论，要求在 **MiniTorch** 框架中端到端打通三层系统能力：**基于反向拓扑序的自动微分引擎**（40 分）、**面向文本情感分类的神经网络模块**（30 分）以及**二元交叉熵与训练验证闭环**（30 分），并在 SST-2 数据集上达到 **$\ge 75\%$** 的最佳验证准确率。本作业完成的自动微分与 `Module` 基础设施将直接支撑 [HW3 · Transformer 构建](../hw3-transformer/) 与 [HW4 · Transformer 融合核](../hw4-transformer-cuda/)。

</div>

## 1. 任务全景、环境搭建与架构分层

### 1.1 分值结构与代码修改范围

整个作业围绕 `llmsystem/llmsys_hw2` 仓库展开，核心修改仅集中在两个源码文件的三组标记区间内：

| 模块 | 分值 | 目标文件 | 代码标记区间 | 核心交付与验收标准 |
| :--- | :---: | :--- | :--- | :--- |
| **Problem 1：自动微分引擎** | 40 | `minitorch/autodiff.py` | `BEGIN HW2_1` ～ `END HW2_1` | 实现 `topological_sort` 与 `backpropagate`，通过 `pytest -k "autodiff"` |
| **Problem 2：神经网络架构** | 30 | `project/run_sentiment.py` | `BEGIN HW2_2` ～ `END HW2_2` | 实现 `Linear` 与 `Network`，通过 `pytest -k "linear"` 与 `pytest -k "network"` |
| **Problem 3：训练与评估闭环** | 30 | `project/run_sentiment.py` | `BEGIN HW2_3` ～ `END HW2_3` | 实现二元交叉熵损失与 `SentenceSentimentTrain.train`，SST-2 最佳验证准确率 $\ge 75\%$ |

仓库核心目录布局如下：

```text
minitorch/                  # MiniTorch 框架核心源码
    autodiff.py             # 自动微分引擎实现（Problem 1）
project/
    run_sentiment.py        # 句子情感分类网络定义与训练循环（Problem 2 & Problem 3）
```

### 1.2 开发环境配置与 HW1 CUDA 核函数迁移

作业要求 **Python 3.12+**，建议通过轻量级包管理器 `uv`（[官方入门文档](https://docs.astral.sh/uv/getting-started)）或 `conda` 隔离依赖环境。

**步骤一：检查 Python 版本并创建虚拟环境**

```bash
# 检查系统 Python 版本（需 Python 3.12+）
python --version
python3 --version

# 方案 A（推荐）：使用 uv 创建 Python 3.12 环境
uv venv --python=3.12
source .venv/bin/activate

# 方案 B：使用 conda（若在 PSC 集群，先执行 module load anaconda3/2024.10-1）
conda create -n <env_name> python=3.12
conda activate <env_name>
```

**步骤二：克隆初始仓库并可编辑安装**

```bash
git clone https://github.com/llmsystem/llmsys_hw2.git
cd llmsys_hw2

# 若在 PSC 集群运行，安装包前请先加载 CUDA 模块：
# module load cuda/12.4.0

# 使用 uv 安装依赖与本地包
uv pip install -r requirements.txt
uv pip install -Ue .

# 若使用 conda 环境，则运行：
# pip install -r requirements.txt
# pip install -Ue .
```

**步骤三：验证 MiniTorch 导入状态**

```bash
python -c "import minitorch; print('Success: minitorch is installed correctly');" 2>/dev/null \
  || echo "Error: Failed to import minitorch. Please check your installation."
```

**步骤四：迁移并编译 HW1 的 CUDA 核函数**

在开始编码前，必须将 [HW1 · CUDA 编程](../hw1-cuda/) 中完成的 `src/combine.cu` 迁移至 HW2 对应路径并编译为共享库 `minitorch/cuda_kernels/combine.so`（否则 GPU 后端无法加载，只能退化到慢速 CPU 执行）：

```bash
# 手动复制 src/combine.cu 到当前仓库后编译
mkdir -p minitorch/cuda_kernels
nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC

# 或直接运行仓库提供的自动迁移脚本
python migrate_kernel.py --hw1-dir <hw1 path> --hw2-dir <hw2 path>
```

### 1.3 MiniTorch 四层系统架构拆解

在动手写代码之前，必须先厘清 MiniTorch 从用户训练脚本到底层 CUDA 共享库的完整调用栈。各层职责严格解耦：

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Layer 4 · 训练调度层 (project/run_sentiment.py)                         │
│   SentenceSentimentTrain · binary_cross_entropy_loss · Optimizer (SGD) │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 3 · 模型抽象层 (minitorch.Module / Parameter / nn)                │
│   Linear · Network · RParam · dropout · train()/eval() 状态切换         │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 2 · 动态计算图与自动微分层 (minitorch/autodiff.py & tensor_functions) │
│   Variable Protocol · History(last_fn, ctx, inputs) · topological_sort  │
│   backpropagate · Function.apply / Function.backward / chain_rule       │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 1 · 张量存储与硬件后端层 (TensorData / CudaKernelOps)              │
│   Shape / Stride 视图 · 广播索引 · minitorch/cuda_kernels/combine.so    │
└─────────────────────────────────────────────────────────────────────────┘
```

<div class="intuition-box">
<div class="box-label">系统视角：为什么必须先读懂 Variable(Protocol)？</div>

MiniTorch 采用 **Define-by-Run（动态计算图）** 范式，与 PyTorch 的核心设计一致：

- **前向录制**：每执行一个张量算子（如 `Add`、`MatMul`、`ReLU`），`Function.apply` 一方面调用底层后端计算输出数值，另一方面创建新的 `Tensor` 并在其 `history` 字段记录 `(last_fn, ctx, inputs)`，同时将反向所需的中间张量存入 `ctx.saved_values`。
- **反向解耦**：`autodiff.py` 中的 `topological_sort` 与 `backpropagate` 并不直接依赖 `Tensor` 的具体实现，而是只针对抽象协议 `class Variable(Protocol)` 编程（从而同时兼容标量 `Scalar` 与多维 `Tensor`）。

</div>

`Variable(Protocol)` 将计算图中的所有节点划分为三类互斥角色，反向传播引擎的一切分支逻辑都取决于对这三类节点的精准区分：

| 节点类别 | 判定条件 | `history` 状态 | `parents` | 在反向传播中的行为 |
| :--- | :--- | :--- | :--- | :--- |
| **常量节点**（Constant） | `var.is_constant() == True` | `None` | 空 | **完全跳过**：既不进入拓扑序，也不接收或传播梯度 |
| **叶节点**（Leaf Variable） | `var.is_leaf() == True` | `History(last_fn=None)` | 空 | **梯度终点**：调用 `var.accumulate_derivative(d)` 累加到 `var.grad` |
| **中间节点**（Intermediate） | 两者均为 `False` | `History(last_fn=Op, ctx, inputs)` | 上游输入 `inputs` | **梯度中继**：调用 `var.chain_rule(d)` 计算各输入节点的 VJP 并向上游累加 |

下表汇总了 `Variable(Protocol)` 在 `autodiff.py` 中暴露的六个核心契约接口：

| 属性 / 方法 | 签名与返回值 | 系统语义与工程注意事项 |
| :--- | :--- | :--- |
| `unique_id` | `int` | 节点在进程内的唯一整数标识符；**必须用作 `set`/`dict` 的键** |
| `is_leaf()` | `bool` | 是否为用户创建的可微叶子节点（如模型权重 `Parameter` 或输入张量） |
| `is_constant()` | `bool` | 是否为无求导历史的常量节点（如 Python 标量转换来的常量或已 detach 张量） |
| `parents` | `Iterable[Variable]` | 生成当前节点的算子所依赖的上游输入节点列表（反向遍历的“出边”） |
| `chain_rule(d_output)` | `Iterable[Tuple[Variable, Any]]` | 调用 `last_fn.backward(ctx, d_output)`，并自动处理广播归约，返回 `(parent, d_parent)` 序列 |
| `accumulate_derivative(x)` | `None` | 仅对叶节点合法：将最终梯度 `x` 累加至 `self.grad`（首次为赋值，后续为叠加） |

---

## 2. Problem 1：自动微分引擎（40 分）

本部分所有代码填写在 `minitorch/autodiff.py` 的 `BEGIN HW2_1` 与 `END HW2_1` 之间。框架已经为所有内置张量算子实现了局部导数 `minitorch.Function.backward`（由 `Variable.chain_rule` 封装调用），我们需要构建驱动整个 DAG 反向求导的两个核心原语：`topological_sort` 与 `backpropagate`。

### 2.1 任务一：`topological_sort`（逆拓扑排序）

```python
def topological_sort(variable: Variable) -> Iterable[Variable]:
    """
    Computes the topological order of the computation graph.
    """
    ...
```

#### 数学定义与方向辨析

设前向计算图为有向无环图 $G = (V, E)$。若算子以节点 $u$ 为输入计算出节点 $v$，则前向数据流存在有向边 $u \to v$，而在 MiniTorch 的动态图存储结构中，节点 $v$ 通过指针保存其上游依赖 $u \in \text{parents}(v)$——即内存指针的方向天然是**从输出指向输入**的反向边 $v \to u$。

反向传播要求：**在调用任意节点 $u$ 的 `chain_rule` 之前，所有以 $u$ 为输入的下游节点 $v$ 都必须已经完成反向传播并将其梯度贡献累加到 $\bar{u}$ 中**。形式化地，我们需要求一个节点序列 $(v_1, v_2, \dots, v_m)$，满足：

<div class="formula-card">
<div class="box-label">逆拓扑序的不变式约束</div>

$$
\forall (u \to v) \in E_{\text{forward}} \quad \Longleftrightarrow \quad u \in \text{parents}(v) \quad \Longrightarrow \quad \text{pos}(v) < \text{pos}(u)
$$

即：**目标输出节点 `variable` 排在最前面（索引 0），所有上游父节点排在依赖它的子节点之后，叶节点排在最末尾**。

</div>

#### 为什么后序 DFS + 头插（或反转）严格满足该约束？

官方提示给出了两条关键实现线索：
1. 以**后序深度优先搜索**（Post-order DFS）遍历计算图；
2. 当当前节点的所有依赖节点（`parents`）都访问完毕后，将当前节点插入结果列表的**最前端**（或者追加到列表末尾，全部递归结束后整体反转）。

{% details 展开证明：后序 DFS + 反转（或头插）的正确性与复杂度分析 %}

**正确性证明**：
考虑任意一条前向依赖边 $u \to v$（即 $u \in \text{parents}(v)$）。在以 `parents` 为邻接表的 DFS 过程中，考察 `dfs(v)` 与 `dfs(u)` 的完成时刻（即执行 `order.append(node)` 的时刻）：

- **情形 1**：当 `dfs(v)` 检查邻接节点 $u$ 时，$u$ 尚未访问。则 `dfs(v)` 会先递归调用 `dfs(u)`，必须等待 `dfs(u)` 完全返回（即 $u$ 已先加入后序列表）之后，`dfs(v)` 才会将 $v$ 加入后序列表。因此在后序列表中 $u$ 严格先于 $v$。
- **情形 2**：当 `dfs(v)` 检查 $u$ 时，$u$ 已被访问。由于计算图是 **DAG（无环图）**，$u$ 不可能是 $v$ 的正在递归栈上的祖先（否则存在环 $u \to \dots \to v \to u$，矛盾）。因此 `dfs(u)` 必然已经完成返回，即 $u$ 已先于 $v$ 加入后序列表。

综上，在后序列表 `post_order` 中，对任意前向边 $u \to v$ 均有 $u$ 在 $v$ 之前。将 `post_order` 反转（或在完成时用 `deque.appendleft` 插入队首）后，必有 $v$ 严格排在 $u$ 之前，即 $\text{pos}(v) < \text{pos}(u)$。

**时间复杂度对比**：
- 使用 Python `list.insert(0, var)`：每次头插需移动全部已有元素，总复杂度退化为 $O(|V|^2 + |E|)$；
- 使用 `list.append(var)` 并在最后执行 `order.reverse()`（或使用 `collections.deque.appendleft`）：单次插入 $O(1)$，总时间复杂度严格为 **$O(|V| + |E|)$**，空间复杂度 $O(|V|)$。

{% enddetails %}

#### 关键工程约束：为什么必须用 `unique_id` 去重且过滤常量？

1. **禁止直接将 `Variable` / `Tensor` 放入 `set` 或作为 `dict` 键**：MiniTorch 的 `Tensor` 重载了 `__eq__` 运算符以支持逐元素张量比较（返回值为 `Tensor` 而非 `bool`），在 Python 中覆写 `__eq__` 会使类默认不可哈希（`__hash__ = None`）。因此 `visited` 集合与梯度字典必须以 `var.unique_id`（整数）作为键。
2. **跳过常量节点**：若 `var.is_constant()` 为 `True`，该节点没有求导历史（`history is None`）也没有 `parents`，既不需要递归访问，也不应出现在拓扑序中。

### 2.2 任务二：`backpropagate`（反向传播引擎）

```python
def backpropagate(variable: Variable, deriv: Any) -> None:
    """
    Runs backpropagation on the computation graph in order to
    compute derivatives for the leave nodes.
    """
    ...
```

#### 多元链式法则与伴随量（Adjoint）推导

设标量损失节点为 $L = v_1$，初始上游梯度为 `deriv`（对于标量损失通常为全 1 张量，记作 $\bar{v}_1 = \frac{\partial L}{\partial v_1} = \text{deriv}$）。对于图中任意节点 $v_i$，记其在前向图中的全部直接下游消费者集合为 $\text{succ}(v_i) = \{v_j \mid v_i \in \text{parents}(v_j)\}$。

根据多元微积分链式法则，损失 $L$ 关于节点 $v_i$ 的总梯度（伴随量 $\bar{v}_i$）等于所有经过 $v_i$ 的下游分支回传梯度之和：

<div class="formula-card">
<div class="box-label">反向模式自动微分核心递推式（VJP 累加）</div>

$$
\bar{v}_i \triangleq \frac{\partial L}{\partial v_i}
= \sum_{v_j \in \text{succ}(v_i)} \left(\frac{\partial v_j}{\partial v_i}\right)^T \bar{v}_j
= \sum_{v_j \in \text{succ}(v_i)} \text{VJP}_{f_j}^{(i)}\bigl(\bar{v}_j\bigr)
$$

其中 $\text{VJP}_{f_j}^{(i)}(\bar{v}_j)$ 正是 MiniTorch 中 `v_j.chain_rule(d_j)` 为父节点 $v_i$ 产出的局部梯度项 `d_parent`。

</div>

当 `backpropagate` 严格按照 `topological_sort(variable)` 返回的逆拓扑序遍历每个节点 `node` 时，每一步只需维护一张梯度累积表 `derivs: dict[int, Any]`（初始写入 `{variable.unique_id: deriv}`）：

1. 从 `derivs` 取出当前节点已收集完整的总上游梯度 `d = derivs[node.unique_id]`（由于逆拓扑序保证，所有 $v_j \in \text{succ}(\text{node})$ 已处理完毕，此时 `d` 必为完整伴随量 $\overline{\text{node}}$）；
2. **叶节点分支**（`node.is_leaf()`）：直接调用 `node.accumulate_derivative(d)`，将梯度写入叶子张量的 `.grad` 属性；
3. **非叶节点分支**：调用 `node.chain_rule(d)` 遍历所有 `(parent, d_parent)`，对非恒定父节点（`not parent.is_constant()`）执行梯度累加：
   - 若 `parent.unique_id` 已在 `derivs` 中，则累加 `derivs[parent.unique_id] = derivs[parent.unique_id] + d_parent`；
   - 否则初始化 `derivs[parent.unique_id] = d_parent`。

{% details 展开手推：菱形计算图（Diamond DAG）的拓扑序与梯度累加全流程 %}

考察包含分支复用与汇聚的计算图：

$$
a = x \cdot w, \qquad b = a + x, \qquad L = a \cdot b
$$

其中叶节点为 $x = 2,\; w = 3$。前向求值依次得到：
- $a = 2 \times 3 = 6$
- $b = 6 + 2 = 8$
- $L = 6 \times 8 = 48$

前向依赖边为 $x \to a$、$w \to a$、$a \to b$、$x \to b$、$a \to L$、$b \to L$。可见 $x$ 和 $a$ 均有**两条出边**，构成嵌套菱形结构。

**第一步：`topological_sort(L)`**

从 $L$ 沿 `parents` 做后序 DFS：
- 访问顺序：$L \to a \to x$（完成 $x$）$\to w$（完成 $w$，完成 $a$）$\to b$（$a, x$ 均已访问，完成 $b$）$\to$ 完成 $L$。
- 后序列表：`[x, w, a, b, L]`。
- 反转得到逆拓扑序：**`[L, b, a, w, x]`**。
- 验证约束：$L$ 在 $a, b$ 之前，$b$ 在 $a, x$ 之前，$a$ 在 $w, x$ 之前——全部满足。

**第二步：`backpropagate(L, 1.0)` 逐节点追踪 `derivs` 表**

| 当前遍历节点 | 节点类型 | 读取 `d` | `chain_rule(d)` 输出 / 叶子操作 | 更新后的 `derivs` 状态 |
| :--- | :--- | :---: | :--- | :--- |
| `L` | 中间节点 | $\bar{L} = 1$ | `(a, b·1 = 8)`, `(b, a·1 = 6)` | `{L:1, a:8, b:6}` |
| `b` | 中间节点 | $\bar{b} = 6$ | `(a, 1·6 = 6)`, `(x, 1·6 = 6)` | `{L:1, a:8+6=14, b:6, x:6}` |
| `a` | 中间节点 | $\bar{a} = 14$ | `(x, w·14 = 42)`, `(w, x·14 = 28)` | `{..., x:6+42=48, w:28}` |
| `w` | 叶节点 | $\bar{w} = 28$ | `w.accumulate_derivative(28)` | `w.grad = 28` |
| `x` | 叶节点 | $\bar{x} = 48$ | `x.accumulate_derivative(48)` | `x.grad = 48` |

**解析验证**：展开 $L(x, w) = (xw)(xw + x) = x^2 w^2 + x^2 w$，直接求偏导：
- $\frac{\partial L}{\partial x} = 2 x w^2 + 2 x w = 2(2)(9) + 2(2)(3) = 36 + 12 = 48$（与 `x.grad` 一致）；
- $\frac{\partial L}{\partial w} = 2 x^2 w + x^2 = 2(4)(3) + 4 = 28$（与 `w.grad` 一致）。

注意关键点：如果遍历顺序错把 `a` 放在 `b` 之前，则在执行 `a.chain_rule` 时 $\bar{a}$ 只有来自 $L$ 的 $8$，漏掉了来自 $b$ 的 $6$，导致 $\bar{w} = 16$、$\bar{x} = 30$ 全部算错；如果在更新 `derivs[a]` 或 `derivs[x]` 时用了覆盖 `=` 而非累加 `+`，同样会丢失另一条路径的梯度。

{% enddetails %}

### 2.3 Problem 1 验收测试与高频踩坑清单

完成 `minitorch/autodiff.py` 后，运行官方单元测试：

```bash
python -m pytest -l -v -k "autodiff"
```

| 踩坑现象 | 根因定位 | 修复方案 |
| :--- | :--- | :--- |
| `TypeError: unhashable type: 'Tensor'` 或 `ValueError: truth value is ambiguous` | 直接把 `Variable`/`Tensor` 实例放进了 `visited` 集合或 `derivs` 字典的键中 | 全部改用 `var.unique_id` 作为集合元素与字典键 |
| `AttributeError: 'NoneType' object has no attribute 'last_fn'` | 未过滤常量节点，对 `is_constant() == True` 的节点调用了 `chain_rule` 或访问 `parents` | 在 `dfs` 入口与 `chain_rule` 累加循环中均检查 `if var.is_constant(): return / continue` |
| 简单链式图通过，但多分支/复用变量测试（如 $x^2 = x \cdot x$）梯度偏小一半 | 在 `derivs` 更新时写成了覆盖赋值 `=`，或同一算子的两个输入指向同一个变量（如 `Mul(x, x)`）时覆盖了前一个返回项 | 使用累加：`derivs[uid] = derivs[uid] + d_p`（且优先使用非原地 `+` 而非 `+=` 防止底层张量别名污染） |
| `KeyError` 找不到 `node.unique_id` | `topological_sort` 返回了正向拓扑序而非逆拓扑序，导致先访问叶节点再访问输出节点 | 确保输出节点 `variable` 位于返回序列的索引 `0`（post-order DFS 后反转或 `deque.appendleft`） |
| 单节点测试（`variable` 本身就是叶节点）未写入 `.grad` | 在进入循环前跳过 `variable` 或假设 `variable` 必为中间节点 | 将 `variable` 正常纳入 `topological_sort` 并在统一循环中判断 `if node.is_leaf():` |
| `backpropagate` 运行极慢、大图中近乎卡死 | `topological_sort` 忘记在 `dfs` 中维护 `visited`，导致菱形图产生指数级重复遍历 $O(2^N)$ | 在进入 `dfs(var)` 时立即检查 `var.unique_id in visited` 并在返回前/进入时标记已访问 |

{% details 参考实现模式：minitorch/autodiff.py (BEGIN HW2_1 ～ END HW2_1) %}

```python
def topological_sort(variable: Variable) -> Iterable[Variable]:
    """
    Computes the reversed topological order of the computation graph.
    """
    order: list[Variable] = []
    visited: set[int] = set()

    def visit(var: Variable) -> None:
        if var.unique_id in visited or var.is_constant():
            return
        visited.add(var.unique_id)
        if not var.is_leaf():
            for parent in var.parents:
                if not parent.is_constant():
                    visit(parent)
        order.append(var)

    visit(variable)
    order.reverse()
    return order


def backpropagate(variable: Variable, deriv: Any) -> None:
    """
    Runs backpropagation on the computation graph in order to
    compute derivatives for the leaf nodes.
    """
    queue = topological_sort(variable)
    derivs: dict[int, Any] = {variable.unique_id: deriv}

    for node in queue:
        d_out = derivs[node.unique_id]
        if node.is_leaf():
            node.accumulate_derivative(d_out)
        else:
            for parent, d_parent in node.chain_rule(d_out):
                if parent.is_constant():
                    continue
                uid = parent.unique_id
                if uid in derivs:
                    derivs[uid] = derivs[uid] + d_parent
                else:
                    derivs[uid] = d_parent
```

**实现细节说明**：
- `visit` 在递归 `parents` 之前加入 `visited`（DAG 无环，提前标记可立即剪枝所有汇聚路径）；若希望兼顾环检测，也可采用经典三色标记（未访问 / 栈中 / 已完成）。
- 使用 `derivs[uid] = derivs[uid] + d_parent` 而非 `+=`，避免上游某个共享张量被原地修改引发难以察觉的数值污染。

{% enddetails %}

---

## 3. Problem 2：神经网络架构（30 分）

本部分代码位于 `project/run_sentiment.py` 的 `BEGIN HW2_2` 与 `END HW2_2` 之间，目标是构建面向 **SST-2 句子情感二分类**的词袋平均多层感知机（CBOW-style MLP），包含 `Linear` 全连接层与 `Network` 完整模型两个类。

### 3.1 任务一：`Linear` 全连接层

```python
class Linear(minitorch.Module):
    def __init__(self, in_size, out_size):
        ...
    def forward(self, x):
        ...
```

#### 数学定义、参数封装与初始化方差推导

`Linear` 层维护二维权重矩阵 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ 与一维偏置向量 $b \in \mathbb{R}^{d_{\text{out}}}$。对批量输入 $X \in \mathbb{R}^{B \times d_{\text{in}}}$（或任意高维前缀形状 $[d_1, \dots, d_{k-1}, d_{\text{in}}]$），前向仿射变换及对应的反向 VJP 为：

<div class="formula-card">
<div class="box-label">Linear 层前向计算与反向梯度</div>

$$
Y = X W + \mathbf{1}_B b^T \in \mathbb{R}^{B \times d_{\text{out}}}
$$

$$
\frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^T, \qquad
\frac{\partial \mathcal{L}}{\partial W} = X^T \frac{\partial \mathcal{L}}{\partial Y}, \qquad
\frac{\partial \mathcal{L}}{\partial b} = \sum_{i=1}^{B} \left(\frac{\partial \mathcal{L}}{\partial Y}\right)_{i,:}
$$

</div>

在 MiniTorch 中编写 `Linear` 必须特别注意三点框架机制：

1. **必须使用 `RParam` 注册参数**：
   - `minitorch.Module` 通过重载 `__setattr__` 自动拦截所有 `minitorch.Parameter` 类型的实例属性并登记到 `self._parameters`；后续优化器依赖 `model.parameters()` 收集所有可训练张量。
   - `run_sentiment.py` 提供的辅助函数 `RParam(*shape)` 会生成满足均匀分布的随机张量并包装为 `minitorch.Parameter`（同时确保 `requires_grad` / 叶节点身份正确）。
   - **取张量值必须访问 `.value`**：在 MiniTorch 中，`Parameter` 是包装类而非 `Tensor` 子类，因此在 `forward` 中做矩阵乘法与加法时，必须取 `self.weights.value` 与 `self.bias.value`。

2. **使用 `view` 兼容多维输入与广播**：
   - 官方提示指出可以使用 `minitorch.tensor` 的 `view` 方法重塑维度。
   - 若输入 `x` 形状为 `[B, in_size]`，可直接 `x @ self.weights.value + self.bias.value`（或显式将 `bias` reshape 为 `(1, out_size)`，或在 `in_size × out_size` 广播乘法上规约，但使用 `@` 矩阵乘能直接调用 HW1 的 CUDA Tiled MatMul 核函数，性能高出数个量级）。
   - 若输入 `x` 为高维张量 `[d_1, ..., d_{k-1}, in_size]`（例如 3D `[B, L, in_size]`），应先通过 `x.view(-1, in_size)` 展平前导维（若非连续则先 `.contiguous()`），执行 2D 矩阵乘后再加上偏置并 `view(*leading_dims, out_size)` 还原形状。

{% details 展开推导：Linear 层权重初始化尺度（方差守恒分析） %}

为什么 `Linear` 层的权重不能全部初始化为 `0`，也不能随意采用 $\mathcal{U}(-1, 1)$ 而不按输入维度缩放？

1. **全零初始化导致对称性破缺失效**：若 $W = 0, b = 0$，则隐藏层所有神经元输出恒为 $0$，反向传播 $\frac{\partial \mathcal{L}}{\partial W_{ij}} = x_i \frac{\partial \mathcal{L}}{\partial y_j}$ 对所有隐藏单元 $j$ 完全相同，所有神经元在训练全程保持完全一致，网络退化为单神经元模型。
2. **输入维度方差放大推导**：设输入各分量独立同分布，满足 $\mathbb{E}[x_i] = 0,\; \operatorname{Var}(x_i) = \sigma_x^2$；权重各分量独立采样自零均值分布 $\mathbb{E}[W_{ij}] = 0,\; \operatorname{Var}(W_{ij}) = \sigma_W^2$，且 $W$ 与 $x$ 独立。考察线性输出分量 $y_j = \sum_{i=1}^{d_{\text{in}}} x_i W_{ij}$ 的方差：

$$
\begin{aligned}
\operatorname{Var}(y_j)
&= \sum_{i=1}^{d_{\text{in}}} \operatorname{Var}(x_i W_{ij}) \\
&= \sum_{i=1}^{d_{\text{in}}} \Bigl( \mathbb{E}[x_i^2]\mathbb{E}[W_{ij}^2] - \mathbb{E}[x_i]^2 \mathbb{E}[W_{ij}]^2 \Bigr) \\
&= d_{\text{in}} \cdot \sigma_x^2 \cdot \sigma_W^2
\end{aligned}
$$

要使前向信号方差跨层稳定（$\operatorname{Var}(y_j) = \operatorname{Var}(x_i)$），需满足 $\sigma_W^2 = \frac{1}{d_{\text{in}}}$（对应 ReLU 时因截断一半负值，He 初始化取 $\sigma_W^2 = \frac{2}{d_{\text{in}}}$；若兼顾前向与反向方差平衡，Xavier 初始化取 $\sigma_W^2 = \frac{2}{d_{\text{in}} + d_{\text{out}}}$）。

对于均匀分布 $W_{ij} \sim \mathcal{U}(-a, a)$，其方差为 $\operatorname{Var}(W_{ij}) = \frac{(2a)^2}{12} = \frac{a^2}{3}$。令 $\frac{a^2}{3} = \frac{1}{d_{\text{in}}}$（或直接按经验界 $a = \frac{1}{\sqrt{d_{\text{in}}}}$，与 PyTorch `nn.Linear` 默认的 `kaiming_uniform_` 边界 $\pm 1/\sqrt{d_{\text{in}}}$ 一致），可有效避免初始 logits 过大导致 Sigmoid 饱和、梯度趋近于零。

{% enddetails %}

### 3.2 任务二：`Network` 句子情感分类模型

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

#### 前向数据流与张量形状演变表

输入 `embeddings` 来自预训练 GloVe 词向量查表后的三维批量张量 $[B, L, E]$（默认 $E = 50$，隐藏层宽度 $H = 32$，Dropout 丢弃率 $p = 0.5$，二分类经 Sigmoid 输出单个概率值因此最终线性层输出维度 $C = 1$）：

| 阶段 | 操作与 MiniTorch API | 输入形状 | 输出形状 | 关键细节与注意事项 |
| :--- | :--- | :--- | :--- | :--- |
| **Step 1：句长均值池化** | `embeddings.mean(dim=1).view(batch, embedding_dim)` | `[B, L, E]` | `[B, E]` | MiniTorch 的 `mean(dim=1)` 会保留长度为 1 的归约轴（输出 `[B, 1, E]`），**必须用 `.view(batch, embedding_dim)` 压平为 2D** |
| **Step 2a：首层线性投影** | `self.linear1(x)` | `[B, E]` | `[B, H]` | 将句向量从 50 维投影至 32 维隐藏表示 |
| **Step 2b：ReLU 激活** | `x.relu()` | `[B, H]` | `[B, H]` | 逐元素 $\max(0, x)$；官方提示使用 `minitorch.tensor.relu`（即张量方法 `.relu()`） |
| **Step 2c：Dropout 正则化** | `minitorch.nn.dropout(x, rate=self.dropout_prob, ignore=not self.training)` | `[B, H]` | `[B, H]` | **关键**：验证/推理期（`self.training == False`）必须传入 `ignore=True` 关闭 Dropout |
| **Step 3：分类头线性投影** | `self.linear2(x)` | `[B, H]` | `[B, 1]` | 映射到二分类 logit（`out_size = 1`） |
| **Step 4：Sigmoid 概率输出** | `x.sigmoid().view(batch)` | `[B, 1]` | `[B]` | 映射到 $(0, 1)$ 概率区间；**须按 `run_sentiment.py` 测试与标签 `y` 的形状要求对齐为 `[B]` 或 `[B, 1]`** |

{% details 展开推导：Inverted Dropout 的无偏期望性质与 train/eval 切换机制 %}

设隐藏层激活向量为 $h \in \mathbb{R}^H$，丢弃概率为 $p \in [0, 1)$（本题默认 $p = 0.5$）。**Inverted Dropout** 在训练阶段独立采样伯努利掩码 $m_j \sim \text{Bernoulli}(1 - p)$，并执行放大缩放：

$$
\tilde{h}_j = \frac{m_j}{1 - p} \cdot h_j
$$

计算训练期随机输出的期望：

$$
\mathbb{E}_{m}[\tilde{h}_j] = \frac{\mathbb{E}[m_j]}{1 - p} \cdot h_j = \frac{1 - p}{1 - p} \cdot h_j = h_j
$$

因此，在测试/验证阶段（`model.eval()` 设置 `self.training = False`）只需直接透传 $\tilde{h}_{\text{eval}} = h$，无需乘以任何额外缩放因子，激活幅值与训练期期望严格对齐。

若在代码中忘记传 `ignore=not self.training`（导致验证时仍随机丢弃 50% 的神经元），验证准确率将出现剧烈抖动并显著偏低，常常卡在 70% 以下无法达标。

{% enddetails %}

### 3.3 Problem 2 验收测试与高频踩坑清单

完成 `Linear` 与 `Network` 后，分别运行两组单元测试：

```bash
python -m pytest -l -v -k "linear"
python -m pytest -l -v -k "network"
```

| 踩坑现象 | 根因定位 | 修复方案 |
| :--- | :--- | :--- |
| `model.parameters()` 返回空列表，训练时 Loss 完全不动 | `Linear.__init__` 或 `Network.__init__` 忘记调用 `super().__init__()`，或未用 `RParam` / `Parameter` 封装权重 | 所有 `minitorch.Module` 子类的 `__init__` 首行必须调用 `super().__init__()`；权重/偏置必须经 `RParam` 创建 |
| `AttributeError: 'Parameter' object has no attribute 'view'` 或矩阵乘报类型错 | 直接拿 `self.weights`（`Parameter` 容器）参与运算 | 改为 `self.weights.value` 与 `self.bias.value` |
| `Linear` 输入维度报错或输出多出一个 size-1 维度 | `embeddings.mean(dim=1)` 返回 `[B, 1, E]` 而未调用 `.view(B, E)` | 在平均池化后立即重塑为 `[B, E]`，且 `Linear.forward` 内部按需兼容 2D/高维输入 |
| `pytest -k "network"` 在 eval 模式下结果非确定性或准确率骤降 | `minitorch.nn.dropout` 未绑定 `ignore=not self.training` | 显式传入 `ignore=not self.training` |
| 输出形状 `[B, 1]` 与一维标签 `[B]` 运算触发灾难性广播 | `(B, 1) * (B,)` 遵循 NumPy 广播规则会静默扩张成 `(B, B)` 矩阵而不报错 | 在 `Network.forward` 末尾 `.view(batch)`（或在损失函数内统一对齐形状），并在写完后断言 `out.shape == y.shape` |

{% details 参考实现模式：Linear 与 Network (BEGIN HW2_2 ～ END HW2_2) %}

> **提示**：请以你克隆仓库的 `project/run_sentiment.py` 中实际注释要求（例如 `RParam` 签名、缩放因子以及最终输出维度是 `[batch]` 还是 `[batch, 1]`）为准，以下展示标准实现结构。

```python
class Linear(minitorch.Module):
    def __init__(self, in_size, out_size):
        super().__init__()
        self.weights = RParam(in_size, out_size)
        self.bias = RParam(out_size)
        self.out_size = out_size

    def forward(self, x):
        # 兼容 2D [B, in_size] 与任意高维 [..., in_size]
        orig_shape = x.shape
        in_size = orig_shape[-1]
        batch_dims = orig_shape[:-1]
        flat_batch = 1
        for d in batch_dims:
            flat_batch *= d

        x_2d = x.contiguous().view(flat_batch, in_size)
        out_2d = x_2d @ self.weights.value + self.bias.value
        return out_2d.view(*batch_dims, self.out_size)


class Network(minitorch.Module):
    def __init__(
        self,
        embedding_dim=50,
        hidden_dim=32,
        dropout_prob=0.5,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.dropout_prob = dropout_prob
        self.linear1 = Linear(embedding_dim, hidden_dim)
        self.linear2 = Linear(hidden_dim, 1)

    def forward(self, embeddings):
        # embeddings: [batch, sentence_length, embedding_dim]
        batch = embeddings.shape[0]
        # 1. 沿句长维求平均并压缩冗余维 -> [batch, embedding_dim]
        x = embeddings.mean(dim=1).view(batch, self.embedding_dim)
        # 2. Linear -> ReLU -> Dropout
        x = self.linear1(x).relu()
        x = minitorch.nn.dropout(x, rate=self.dropout_prob, ignore=not self.training)
        # 3. Linear -> Sigmoid（根据 run_sentiment.py 注释对齐为 [batch]）
        x = self.linear2(x).sigmoid().view(batch)
        return x
```

{% enddetails %}

---

## 4. Problem 3：训练与评估闭环（30 分）

本部分代码位于 `project/run_sentiment.py` 的 `BEGIN HW2_3` 与 `END HW2_3` 之间。注意两份官方材料中损失函数签名略有命名差异（课程网页为 `binary_cross_entropy_loss(out, y)`，仓库 README 为 `cross_entropy_loss(out, y)`），实现时请严格沿用本地 `project/run_sentiment.py` 中已给出的函数签名。

### 4.1 任务一：二元交叉熵损失（Binary Cross-Entropy Loss）

```python
def binary_cross_entropy_loss(out, y):
    ...
```

#### 从伯努利极大似然到稳定梯度推导

由于 `Network.forward` 末端已经应用了 Sigmoid，其输出 $\hat{y}_i = \sigma(z_i) \in (0, 1)$ 表示第 $i$ 个句子属于正面情感（$y_i = 1$）的预测概率。给定批量标签 $y_i \in \{0, 1\}$，假设各样本条件独立服从伯努利分布：

$$
P(y_i \mid x_i; \theta) = \hat{y}_i^{y_i} (1 - \hat{y}_i)^{1 - y_i}
$$

最小化负对数似然（Negative Log-Likelihood）的批量均值，即得到**二元交叉熵损失**：

<div class="formula-card">
<div class="box-label">二元交叉熵损失（带数值稳定项）</div>

$$
\mathcal{L}_{\text{BCE}}(\hat{y}, y) = -\frac{1}{B} \sum_{i=1}^{B} \Bigl[ y_i \log(\hat{y}_i + \varepsilon) + (1 - y_i) \log(1 - \hat{y}_i + \varepsilon) \Bigr]
$$

其中 $\varepsilon$ 为极小正数（如 `1e-7` 或 `1e-12`），防止浮点下溢导致 $\log(0) = -\infty$ 及 $0 \times (-\infty) = \text{NaN}$。

</div>

{% details 展开推导：BCE 与 Sigmoid 组合时的梯度对消现象 %}

设单样本损失为 $\ell_i = -\bigl[ y_i \log \hat{y}_i + (1 - y_i) \log(1 - \hat{y}_i) \bigr]$，其中 $\hat{y}_i = \sigma(z_i) = \frac{1}{1 + e^{-z_i}}$。

**第一步：损失对预测概率 $\hat{y}_i$ 求导**

$$
\frac{\partial \ell_i}{\partial \hat{y}_i}
= -\frac{y_i}{\hat{y}_i} + \frac{1 - y_i}{1 - \hat{y}_i}
= \frac{-y_i(1 - \hat{y}_i) + (1 - y_i)\hat{y}_i}{\hat{y}_i(1 - \hat{y}_i)}
= \frac{\hat{y}_i - y_i}{\hat{y}_i(1 - \hat{y}_i)}
$$

**第二步：利用 Sigmoid 导数 $\sigma'(z_i) = \sigma(z_i)(1 - \sigma(z_i)) = \hat{y}_i(1 - \hat{y}_i)$ 应用链式法则**

$$
\frac{\partial \ell_i}{\partial z_i}
= \frac{\partial \ell_i}{\partial \hat{y}_i} \cdot \frac{\partial \hat{y}_i}{\partial z_i}
= \frac{\hat{y}_i - y_i}{\hat{y}_i(1 - \hat{y}_i)} \cdot \hat{y}_i(1 - \hat{y}_i)
= \hat{y}_i - y_i
$$

**工程意义**：
1. 分子分母中的 $\hat{y}_i(1 - \hat{y}_i)$ 精确对消——这意味着即使模型预测严重自信且错误（如 $y_i = 1, \hat{y}_i \approx 10^{-4}$），对 logit $z_i$ 的梯度依然保持接近 $-1$ 的强纠错信号，而不会像 MSE + Sigmoid 那样陷入梯度消失；
2. 但在 MiniTorch 中 Sigmoid 与 BCE 是**拆分为两个独立算子**执行的，反向传播会先算出 $\frac{\partial \ell_i}{\partial \hat{y}_i}$ 再乘以 $\hat{y}_i(1 - \hat{y}_i)$。如果前向 $\hat{y}_i$ 精确触碰 `0.0` 或 `1.0`，中间梯度 $\frac{1}{\hat{y}_i}$ 会先出现 `inf` 再乘以 `0` 产生 `NaN`。因此加上微小稳定偏置 $\varepsilon$（或检查 MiniTorch 内置 `log_back` 是否已内置 `EPS = 1e-6`）对防止训练中途 `NaN` 至关重要。

{% enddetails %}

**实现时的两个关键点**：
- **用 MiniTorch 张量算子表达**：不可用 `math.log` 或 `numpy.log`（会断开计算图导致 `loss.backward()` 无法回传梯度），必须使用张量方法 `out.log()`、`(-out + 1.0).log()`（或 `(1.0 - out).log()`，注意 MiniTorch 若未重载反向减法 `__rsub__`，写成 `(-out + 1.0)` 或 `minitorch.tensor([1.0]) - out` 最稳妥）。
- **按批量取平均**：对逐样本损失求和后除以 `B`（即 `.mean()`），使梯度量级与 `batch_size` 解耦，学习率超参在切换不同批大小时无需重新大幅调参。

### 4.2 任务二：`SentenceSentimentTrain.train` 训练与验证循环

```python
class SentenceSentimentTrain:
    '''
    The trainer class of sentence sentiment classification
    '''
    ...
    def train(self, data_train, ...):
        ...
```

每个 Epoch 的执行必须严格遵循**训练阶段 → 验证阶段 → 指标记录**三段式状态机，每一步的先后顺序都具有不可互换的系统约束：

```text
for epoch in range(1, max_epochs + 1):
    ┌─── Phase A: Training ───────────────────────────────────────────────┐
    │ 1. self.model.train()           # 开启 Dropout                       │
    │ 2. for each mini-batch (X, y):                                       │
    │      a. optim.zero_grad()       # 清空上一 batch 残留的 leaf.grad    │
    │      b. out = self.model.forward(X)                                  │
    │      c. loss = binary_cross_entropy_loss(out, y)                     │
    │      d. loss.backward()         # 触发 backpropagate(loss, 1.0)      │
    │      e. optim.step()            # 参数更新 θ ← θ - η · grad          │
    │      f. 累计 batch loss 与训练集正确样本数（out > 0.5 与 y 对比）      │
    └──────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
    ┌─── Phase B: Validation ─────────────────────────────────────────────┐
    │ 1. self.model.eval()            # 关闭 Dropout，保证确定性评估       │
    │ 2. for each val mini-batch (X_val, y_val):                           │
    │      a. out_val = self.model.forward(X_val)  # 仅前向，不 backward   │
    │      b. 累计验证集正确样本数与总样本数                                │
    │ 3. val_acc = val_correct / val_total                                 │
    └──────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
    ┌─── Phase C: Logging (Autograder Hook) ──────────────────────────────┐
    │ 调用 log_fn(...) / default_log_fn(...) 打印 epoch、loss 与验证准确率  │
    │ ⚠️ 官方明确说明：default_log_fn 的日志输出将被自动评分脚本解析！       │
    └──────────────────────────────────────────────────────────────────────┘
```

<div class="intuition-box">
<div class="box-label">工程细节：为什么不能在每个 Batch 结束后忘记 zero_grad()？</div>

回看 Problem 1 的 `accumulate_derivative` 语义：叶节点梯度默认执行**累加**（`self.grad = self.grad + x`），这原本是为了支持梯度累积（Gradient Accumulation）与多路径汇聚。如果在训练循环的下一个 batch 开始前未调用 `optim.zero_grad()`，新 batch 的梯度会直接叠加在历史上所有 batch 的梯度总和上，相当于引入了无衰减的极端动量，导致参数迅速发散、Loss 震荡甚至溢出为 `NaN`。

</div>

### 4.3 任务三：在 SST-2 上训练并达标

完成 Problem 3 编码后，执行训练脚本：

```bash
bash run_sentiment.sh
```

- **首次运行提示**：脚本会自动下载预训练 **GloVe** 词向量文件，首次下载与加载耗时较长，属正常现象。
- **验收基准**：在 SST-2（Stanford Sentiment Treebank）验证集上取得 **最佳验证准确率 $\ge 75\%$**，并确保 `default_log_fn` 完整输出训练与验证日志。

{% details 参考实现模式：二元交叉熵与训练循环骨架 (BEGIN HW2_3 ～ END HW2_3) %}

> **提示**：请对照你仓库中 `project/run_sentiment.py` 的具体参数名（如 `data_train`、`data_val`、`learning_rate`、`batch_size`、`max_epochs`、`log_fn` 及辅助函数 `get_predictions_array` / `get_accuracy`）做字段对齐。

```python
def binary_cross_entropy_loss(out, y):
    """
    out: Sigmoid 后的预测概率张量，形状 [B]
    y:   二分类标签张量 (0.0 或 1.0)，形状 [B]
    """
    eps = 1e-7
    ones = minitorch.tensor([1.0], backend=out.backend)
    loss_pos = y * (out + eps).log()
    loss_neg = (ones - y) * (ones - out + eps).log()
    return -(loss_pos + loss_neg).mean()
```

```python
# SentenceSentimentTrain.train 核心步骤骨架
optim = minitorch.SGD(self.model.parameters(), learning_rate)

for epoch in range(1, max_epochs + 1):
    total_loss = 0.0
    train_predictions = []
    self.model.train()

    for batch_idx, example_num in enumerate(range(0, n_training_samples, batch_size)):
        # 构造当前 batch 张量 X, y（与 starter code 数据切片保持一致）
        X = minitorch.tensor(X_train[example_num : example_num + batch_size], backend=self.backend)
        y = minitorch.tensor(y_train[example_num : example_num + batch_size], backend=self.backend)

        # 1. 清空历史梯度
        optim.zero_grad()
        # 2. 前向预测与损失计算
        out = self.model.forward(X)
        loss = binary_cross_entropy_loss(out, y)
        # 3. 反向传播与参数更新
        loss.backward()
        optim.step()

        total_loss += loss.item()
        train_predictions += get_predictions_array(y, out)

    # 验证阶段：关闭 Dropout，不执行反向传播与参数更新
    self.model.eval()
    val_predictions = []
    for example_num in range(0, n_val_samples, batch_size):
        X_val_b = minitorch.tensor(X_val[example_num : example_num + batch_size], backend=self.backend)
        y_val_b = minitorch.tensor(y_val[example_num : example_num + batch_size], backend=self.backend)
        out_val = self.model.forward(X_val_b)
        val_predictions += get_predictions_array(y_val_b, out_val)

    train_acc = get_accuracy(train_predictions)
    val_acc = get_accuracy(val_predictions)
    log_fn(epoch, total_loss, train_acc, val_acc, ...)
```

{% enddetails %}

---

## 5. 从 MiniTorch 到大模型系统：梯度账本与内存缩放

你在 HW2 中亲手实现的三个数据结构——**模型参数**（`RParam` / `Parameter`）、**叶节点累积梯度**（`accumulate_derivative` 写入的 `.grad`）以及**优化器状态**（`SGD` / `Adam`）——在 SST-2 情感分类 MLP 中微不足道：

- 参数量 $\Phi = (50 \times 32 + 32) + (32 \times 1 + 1) = 1{,}665$ 个浮点数，FP32 权重加梯度仅占约 **13 KB**。

但当模型规模放大 7 个数量级、进入 7B–70B 参数的大语言模型混合精度训练（配合 Adam 优化器）时，这套完全相同的自动微分三元组会立刻主导 GPU 显存预算：
- **模型参数**（BF16/FP16）：$2\Phi$ 字节；
- **反向传播累积的叶节点梯度**（BF16/FP16）：$2\Phi$ 字节；
- **Adam 优化器状态**（FP32 主副本权重 + 一阶动量 $m$ + 二阶动量 $v$）：$12\Phi$ 字节；
- **静态显存合计**：$16\Phi$ 字节（尚未计入前向计算图 `Context.saved_values` 缓存的激活显存）。

正是为了打破这 $16\Phi$ 静态显存墙，后续课程 [L15 · ZeRO 显存优化](../lec15-zero/) 与 [HW5 · 分布式训练与微调](../hw5-distributed/) 引入了 ZeRO-1/2/3 分片策略。拖动下方交互模拟器观察这三类状态在大模型规模下的显存占比变化：

<div class="interactive-widget" data-widget="llmsys-zero-mem"></div>

- **动手实验 1**：将参数量设为 `7B`、`N_d = 8`、`ZeRO Stage = 0 (DDP)`，观察优化器状态（`84.0 GB`）如何单独撑爆单张 80 GB H100——即使参数与梯度各自仅占 `14.0 GB`。
- **动手实验 2**：依次将 `ZeRO Stage` 从 `0` 切到 `1 → 2 → 3`，观察单卡显存如何分阶段切分优化器状态、叶节点梯度与模型参数，同时注意 Stage 3 的通信量从 `2.0Φ` 上升到 `3.0Φ`。

---

## 6. 提交规范、官方 FAQ 与排错手册

### 6.1 提交打包清单

将整个 `llmsys_hw2` 目录打包为 `.zip` 文件上传至 Canvas。代码将由私有测试用例自动编译与评测。打包前请务必清理无关的大体积目录与缓存文件，避免上传包体过大：

- **必须排除**：`.venv/`、`.git/`、`__pycache__/`、`*.pyc`、`.pytest_cache/` 以及本地下载的巨型词向量缓存（若不在仓库要求提交清单内）；
- **必须保留**：已修改的 `minitorch/autodiff.py`、`project/run_sentiment.py`、迁移自 HW1 的 `src/combine.cu` 与编译产出（按课程仓库要求检查），以及 `default_log_fn` 对应的训练评测逻辑。

### 6.2 官方 FAQ 深度排错指南

以下完整涵盖课程官网与仓库 README 中的全部三项高频问答，并补充系统级定位路径：

**Q1：验证集准确率达不到 75% 怎么办？**

官方建议优先基于 `run_sentiment.py` 提供的默认超参检查，也允许探索其他训练配置（如切换 SGD 或调整学习率）；若仍无法突破 75%，可前往 Office Hours 共同调试。在调参之前，请按以下顺序逐项排查**逻辑缺陷**（这些 Bug 会导致无论怎么调超参都卡在 50%～70%）：

1. **Dropout 在验证时未关闭**：检查是否遗漏 `self.model.eval()`，或 `minitorch.nn.dropout` 未传 `ignore=not self.training`。
2. **形状广播污染**：在 `binary_cross_entropy_loss` 中打印 `out.shape` 和 `y.shape`，确认两者完全一致（如均为 `(B,)`），绝不能出现 `(B, 1)` 与 `(B,)` 混算。
3. **梯度未清零或未更新**：确认每个 batch 都调用了 `optim.zero_grad()`、`loss.backward()`、`optim.step()`，且 `list(self.model.parameters())` 非空（包含 4 个参数张量：`linear1.weights`、`linear1.bias`、`linear2.weights`、`linear2.bias`）。
4. **句向量池化维度错误**：确认是对 `dim=1`（sentence length）求均值，而不是 `dim=0`（batch）或 `dim=2`（embedding dim）。

**Q2：自动微分代码看起来逻辑没问题，但 `pytest -k "autodiff"` 依然失败？**

官方提示重点检查 `Variable` 协议与计算图结构，特别是拓扑排序的操作顺序以及反向传播对叶节点的处理。请对照以下检查点定位：

1. 使用 `pytest -l -v -k "autodiff"` 查看具体失败用例名称（`topological_sort` 用例 vs `backpropagate` 用例 vs 多路径菱形图用例）。
2. 检查 `topological_sort` 首元素是否为 `variable` 本身（逆拓扑序，而非正向序）。
3. 检查 `backpropagate` 是否把 `is_constant()` 节点过滤掉、对 `is_leaf()` 节点调用了 `accumulate_derivative`、对共享父节点使用**加法累加**而非赋值覆盖。
4. 检查当 `variable` 自身就是叶节点时，是否仍正确调用了 `variable.accumulate_derivative(deriv)`。

**Q3：训练运行非常慢，这正常吗？**

官方说明：在 CPU 上训练确实需要一定时间（尤其是第一个 Epoch，包含首次下载 GloVe 词向量与数据预处理）；但如果单 Epoch 耗时异常过长（**超过 30 分钟**），则说明实现存在明显性能缺陷，需要排查：

1. **是否启用了 HW1 的 CUDA 后端**：确认已成功编译 `minitorch/cuda_kernels/combine.so` 并在 `run_sentiment.sh` 中选择了 CUDA 后端（而非默认慢速 Python/CPU 后端）。
2. **`topological_sort` 是否缺少 `visited` 去重**：漏加 `visited` 会使深层或多分支计算图的 DFS 节点访问量呈指数级膨胀。
3. **`Linear.forward` 是否使用了低效实现**：确保使用矩阵乘法 `@`（调用分块 CUDA MatMul 核函数），而非高维广播逐元素相乘后再归约（广播乘法会分配 $O(B \cdot d_{\text{in}} \cdot d_{\text{out}})$ 临时显存并触发严重带宽瓶颈）。
4. **验证或损失计算中是否存在逐样本 Python 循环**：所有前向、损失与预测统计都应按 mini-batch 向量化执行。

---

## 7. 工程自检 Q&A

{% details 自检 1：为什么 MiniTorch 的 backpropagate 必须按逆拓扑序执行，而不能直接从输出节点做递归 DFS 反向传播？ %}

**解析**：若直接从输出节点做朴素递归反向传播（不先做逆拓扑排序），一旦计算图存在分支汇聚（例如残差连接 $y = f(x) + x$ 或标量平方 $y = x \cdot x$），递归会沿每条路径独立向下游传播至共享祖先节点 $x$：
1. 若某层网络有 $L$ 个串联残差块，共享输入到输出的路径数量达到 $2^L$ 条，朴素递归会对浅层算子重复执行 $O(2^L)$ 次 `chain_rule`，导致反向耗时指数级爆炸；
2. 先通过 `topological_sort` 求逆拓扑序，再按线性序列遍历并借助 `derivs` 字典汇聚上游梯度，保证每个节点与每条边在整个反向过程中**恰好访问一次**，时间复杂度严格收敛到 $O(|V| + |E|)$。

{% enddetails %}

{% details 自检 2：如果 Network.forward 输出形状是 (B, 1)，而标签 y 形状是 (B,)，直接计算 y * out.log() 会发生什么系统灾难？ %}

**解析**：MiniTorch 遵循 NumPy 广播规则：从最右侧维度对齐比较，`(B, 1)` 与 `(B,)` 会先将后者补齐为 `(1, B)`，再共同广播为 **`(B, B)` 二维矩阵**。矩阵第 $(i, j)$ 项实际计算的是第 $j$ 个样本的标签 $y_j$ 与第 $i$ 个样本的预测概率 $\hat{y}_i$ 的交叉熵，然后 `.mean()` 将这 $B^2$ 个错配对全部平均为一个看似合法的标量！整个过程**不会抛出任何运行时异常**，但对角线以外的 $B(B-1)$ 个错误配对会彻底淹没正确梯度，导致模型准确率恒定徘徊在 50% 随机猜测水平。

{% enddetails %}

{% details 自检 3：在 Linear.forward 中，先做 x @ W + b 与先通过广播扩张 x.view(B, in, 1) * W.view(1, in, out) 再沿 in 维求和相比，数学结果相同，为什么系统性能天差地别？ %}

**解析**：两者数学上都计算 $Y_{b, o} = \sum_{k=1}^{d_{\text{in}}} X_{b, k} W_{k, o} + b_o$，但在显存与硬件利用率上相差数个数量级：
- **广播相乘 + 归约**：会显式物化一个尺寸为 $B \times d_{\text{in}} \times d_{\text{out}}$ 的三维中间张量，前向不仅要向全局显存（HBM）写出该巨大张量再读回做 `sum`，反向还需在 `Context` 中保留中间结果，显存占用从 $O(B d_{\text{in}} + d_{\text{in}} d_{\text{out}})$ 暴涨至 $O(B d_{\text{in}} d_{\text{out}})$；
- **矩阵乘 `@`**：直接派发至 HW1 编写的共享内存分块（Shared Memory Tiling）CUDA MatMul 核函数，中间乘加完全在片上寄存器与 Shared Memory 中完成累加，不物化三维中间张量，计算访存比提升一个量级以上。

{% enddetails %}

{% details 自检 4：MiniTorch 的 History / Context 机制与 PyTorch 的 autograd 有何结构对应关系？为什么验证阶段不需要反向图？ %}

**解析**：两者在核心数据结构上一一对应：

| MiniTorch 抽象 | PyTorch 对应组件 | 作用 |
| :--- | :--- | :--- |
| `Tensor.history.last_fn` | `Tensor.grad_fn` | 指向创建当前张量的算子反向函数节点 |
| `Tensor.history.inputs` | `grad_fn.next_functions` | 反向遍历计算图时的上游父节点边表 |
| `Context.saved_values` | `ctx.saved_tensors` | 缓存反向 VJP 必需的前向输入/输出张量 |
| `Variable.accumulate_derivative` | `AccumulateGrad` 节点 | 将总梯度累加到叶节点的 `.grad` 缓冲区 |

在验证/推理阶段无需更新权重，不需要执行 `loss.backward()`。在 PyTorch 中通过 `with torch.no_grad():` 可彻底关闭 `grad_fn` 录制与 `saved_tensors` 缓存，从而在每层前向结束后立即释放中间激活显存；在 MiniTorch 中虽未要求手动开启 `no_grad` 上下文，但在验证循环中切勿调用 `loss.backward()` 或 `optim.step()`，并且每次 mini-batch 结束后局部变量 `out_val` 离开作用域，其挂载的临时计算图即可被 Python 垃圾回收释放。

{% enddetails %}
