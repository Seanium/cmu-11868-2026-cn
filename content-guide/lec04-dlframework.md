<div class="takeaway">

**本讲核心脉络**：前两讲解决了单个算子在 GPU 上的高性能执行问题（见 [L03 · GPU 性能加速](../lec03-gpu-acceleration/) 中的分块矩阵乘 Tiling、合并访存、稀疏矩阵计算与 cuBLAS）。本讲向上跨越一个系统抽象层，回答深度学习框架的核心工程问题：**如何将任意神经网络表示为计算图（Computation Graph），如何通过反向模式自动微分（Reverse-Mode Autodiff）自动生成梯度图，以及如何用延迟执行引擎在 CPU/GPU 上统一调度求解**。本讲的 `backward_pass` 与 VJP 机制直接对应 [HW2 · MiniTorch 框架](../hw2-minitorch/) 的核心实现。

</div>

## 1. 神经网络学习问题与梯度下降

深度学习框架服务的根本计算任务是**带参数函数的迭代优化**。以一个面向文本情感分类（如输入句子 `"It is a good movie"`）的前馈神经网络为例，其前向数据流由五类基础算子串联而成：

```text
"It is a good movie"
  ──▶ Embedding (lookup table)
  ──▶ Linear
  ──▶ ReLU
  ──▶ Linear
  ──▶ Average Pooling
  ──▶ Softmax ──▶ 类别概率分布
```

| 层类型 | 数学操作 | 含可学习参数 | 作用与张量语义 |
| :--- | :--- | :---: | :--- |
| **Embedding** | 查表 $E[t_i] \in \mathbb{R}^d$ | 是 | 将离散词元索引映射为稠密向量序列 |
| **Linear** | $y = W x + b$ | 是 | 仿射变换，完成特征空间的线性投影 |
| **ReLU** | $\max(0, x)$ | 否 | 逐元素非线性激活，引入分段线性表达力 |
| **Average Pooling** | $\frac{1}{L}\sum_{i=1}^{L} h_i$ | 否 | 沿序列维归约，将变长序列聚合为定长向量 |
| **Softmax** | $\text{softmax}(z)_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$ | 否 | 将实数 logits 归一化为概率单纯形上的分布 |

### 1.1 学习问题的形式化与交叉熵损失

给定训练集 $D = \{(x_n, y_n)\}_{n=1}^N$（其中输入 $x_n$ 与标签 $y_n$ 均可为向量）以及固定的网络拓扑结构，训练目标是在参数空间中寻找最优参数 $\theta$，使模型输出 $f(x_n; \theta)$ 尽可能逼近真实标签 $y_n$。对于多分类任务，标准目标函数为经验**交叉熵损失**（Cross-Entropy Loss）：

<div class="formula-card">
<div class="box-label">分类任务的交叉熵损失</div>

$$
\mathcal{L}(\theta) = \frac{1}{N} \sum_{n=1}^{N} -\log f(x_n)_{y_n}
$$

其中 $f(x_n)_{y_n} \in (0, 1)$ 是模型对第 $n$ 个样本的真实类别 $y_n$ 所预测的概率。

</div>

在工程实现中，PyTorch 的 `nn.CrossEntropyLoss` 并不要求用户先计算 `Softmax` 再取对数，而是**直接接收未归一化的 logits**，在内部将其融合为 LogSoftmax 与负对数似然（Negative Log-Likelihood）。

{% details 展开推导：为什么 CrossEntropyLoss 直接作用于 logits 而不是先算 Softmax？ %}

设单样本的网络输出 logits 为 $z \in \mathbb{R}^C$，真实类别索引为 $y$。若拆分为两步：

1. 先算 $p_k = \frac{\exp(z_k)}{\sum_j \exp(z_j)}$；
2. 再算 $\ell = -\log p_y$。

当 logits 存在较大正值（如 $z_k = 100$，在 FP16 下 $e^{100}$ 直接上溢为 `inf`）或较大负值（所有 $e^{z_j}$ 下溢为 `0`，导致 `0/0 = NaN` 或 $\log(0) = -\infty$）时，数值立即崩溃。

直接对 logits 融合计算时，利用 **Log-Sum-Exp 恒等平移技巧**，令 $m = \max_j z_j$：

$$
\begin{aligned}
\ell(z, y) &= -\log \frac{\exp(z_y)}{\sum_{j=1}^{C} \exp(z_j)} \\
&= -z_y + \log \sum_{j=1}^{C} \exp(z_j) \\
&= -(z_y - m) + \log \sum_{j=1}^{C} \exp(z_j - m)
\end{aligned}
$$

由于 $z_j - m \le 0$ 且至少有一项等于 $0$，于是 $\exp(z_j - m) \in (0, 1]$，求和结果严格落在 $[1, C]$ 之间，彻底消除上溢与 $\log(0)$ 下溢。

此外，融合后反向传播的梯度也极其简洁：

$$
\frac{\partial \ell}{\partial z_k} = -\mathbb{I}(k = y) + \frac{\exp(z_k - m)}{\sum_j \exp(z_j - m)} = p_k - \mathbb{I}(k = y)
$$

直接省去了先求 $\log$ 导数 $\frac{1}{p_y}$ 再与 Softmax Jacobian 相乘所带来的大数除小数误差与多余访存。

{% enddetails %}

在 PyTorch 中，一次前向求损与反向求梯只需三行代码：

```python
loss = nn.CrossEntropyLoss()
output = loss(input_logits, target_labels)
grads = output.backward()
```

这三行代码背后隐藏了本讲要拆解的两个核心系统问题：
1. `output.backward()` 在底层究竟执行了什么算法？
2. 这套机制为何能对**任意深度、任意分支拓扑**的神经网络通用？

### 1.2 从一阶泰勒展开到（随机）梯度下降

考虑通用的无约束函数最小化问题 $\min_{x} f(x)$，其中 $f: \mathbb{R}^d \to \mathbb{R}$。迭代优化算法按如下形式逐步更新变量：

$$
x_{t+1} \leftarrow x_t + \Delta x, \qquad \text{目标：} f(x_{t+1}) \ll f(x_t)
$$

<div class="formula-card">
<div class="box-label">一阶近似与梯度下降更新律</div>

$$
f(x_t + \Delta x) \approx f(x_t) + \Delta x^T \nabla f|_{x_t}
\quad \Longrightarrow \quad
x_{t+1} = x_t - \eta \nabla f|_{x_t}
$$

其中 $\eta > 0$ 为控制更新步长的超参数，即**学习率**（Learning Rate）。

</div>

{% details 展开推导：为什么负梯度方向是局部最速下降方向？ %}

将可微标量函数 $f(x)$ 在 $x_t$ 处作一阶泰勒展开：

$$
f(x_t + \Delta x) = f(x_t) + \Delta x^T \nabla f|_{x_t} + o(\|\Delta x\|_2)
$$

当步长 $\|\Delta x\|_2 = \epsilon$ 足够小、高阶余项可忽略时，要使 $f(x_t + \Delta x)$ 下降最多，等价于最小化内积 $\Delta x^T \nabla f|_{x_t}$。由 **Cauchy-Schwarz 不等式**：

$$
\Delta x^T \nabla f|_{x_t} \ge -\|\Delta x\|_2 \cdot \|\nabla f|_{x_t}\|_2 = -\epsilon \|\nabla f|_{x_t}\|_2
$$

等号成立的充要条件是 $\Delta x$ 与 $\nabla f|_{x_t}$ 方向严格相反，即存在标量 $\eta > 0$ 使得 $\Delta x = -\eta \nabla f|_{x_t}$。代入迭代式即得标准梯度下降更新规则 $x_{t+1} = x_t - \eta \nabla f|_{x_t}$。

{% enddetails %}

将上述更新律应用到带小批量（Mini-Batch）采样的神经网络训练中，即得到**随机梯度下降**（SGD）算法：

```text
Algorithm: (Stochastic) Gradient Descent
Input:  训练集 D, 学习率 eta, 最大轮数 maxEpoch
Output: 优化后的参数 θ

1. 初始化参数 θ ← θ_0
2. for epoch = 1 to maxEpoch (或直到收敛):
3.     for each batch (大小为 N) in D:
4.         total_g ← 0
5.         for each sample (x, y) in batch:
6.             计算单样本误差 err(f(x; θ), y)
7.             计算参数梯度 g = ∂err(θ) / ∂θ
8.             total_g ← total_g + g
9.         θ ← θ - eta * (total_g / N)
```

在整个训练循环中，第 7 步——对任意网络结构计算损失函数关于每个参数 $w_i$ 的偏导数 $\frac{\partial \ell}{\partial w_i}$——是所有深度学习框架必须自动化的核心原语。

---

## 2. 计算图与拓扑排序求值

要对任意网络统一地执行前向求值与反向求导，框架首先需要将程序代码抽象为**计算图**（Computation Graph），即一种有向无环图（DAG）。

### 2.1 计算图的图论表示

计算图由两类元素构成：
- **节点（Node）**：表示变量（输入数据、模型参数、中间激活）或数学算子（Operation）；
- **有向边（Directed Edge）**：连接节点，指明算子所需的输入依赖流向。

例如，一个两层带交叉熵损失的网络片段可表示为如下 DAG：

```text
  x_1 ──┐
        ├──(*)──▶ h_2 ──(relu)──▶ h_3 ──┐
  w_1 ──┘                               ├──(*)──▶ h_4 ──┐
                                  w_2 ──┘               ├──(CEloss)──▶ o_5
                                                  y_1 ──┘
```

再看一个包含**多分支复用**（Fan-out）的标量函数示例：

$$
f(x_1, x_2) = x_1 + \exp(1.5 \cdot x_1 + 2.0 \cdot x_2), \qquad \text{取 } x_1 = 3,\; x_2 = 0.5
$$

将其拆解为原子运算后，节点依赖关系如下（注意 $x_1$ 有两条出边，分别流向 $x_3$ 和 $x_7$）：

```text
  x_1 ──────────┬──▶ (*) ──▶ x_3 ──┐
  w_1 (= 1.5) ──┘                  ├──▶ (+) ──▶ x_5 ──(exp)──▶ x_6 ──┐
  x_2 ──────────┐                  │                                  ├──▶ (+) ──▶ x_7
  w_2 (= 2.0) ──┴──▶ (*) ──▶ x_4 ──┘                                  │
  x_1 (同一节点直连边) ───────────────────────────────────────────────┘
```

### 2.2 拓扑排序与前向执行

在计算图上执行前向求值必须遵循两步：
1. **拓扑排序（Topological Sort）**：对所有节点排序，保证任意算子排在其全部输入节点之后；
2. **按序求值**：沿拓扑序依次调用每个节点的算子逻辑计算输出值。

讲义给出了两种等价的拓扑排序实现思路：

- **入度队列法（Kahn 风格，Slide 16）**：将全部节点放入未处理队列；循环查找“没有任何来自未处理节点的入边”的节点，计算其值，并将其从未处理队列移至已处理队列。
- **深度优先后序法（DFS Post-Order，Slide 48）**：从目标输出节点反向沿 `input_nodes` 递归遍历；若节点是 `Operation`，先递归访问其全部前置输入节点，最后再将当前节点追加到结果列表。

```python
def topological_sort(target_node):
    """基于 DFS 后序遍历生成前向求值的拓扑序。"""
    visited = set()
    topo_order = []

    def dfs(node):
        if node in visited:
            return
        visited.add(node)
        if isinstance(node, Operation):
            for inp in node.input_nodes:
                dfs(inp)
        topo_order.append(node)

    dfs(target_node)
    return topo_order
```

两种方法的时间复杂度均为 $O(|V| + |E|)$。对上述示例 $f = x_1 + \exp(1.5 x_1 + 2.0 x_2)$ 在 $x_1 = 3, x_2 = 0.5$ 处按拓扑序逐步求值：

| 拓扑序号 | 节点 | 算子表达式 | 代入数值 | 前向输出值 |
| :---: | :---: | :--- | :--- | :---: |
| 1 | $x_1, w_1, x_2, w_2$ | 叶子输入 / 参数 | $3,\; 1.5,\; 0.5,\; 2.0$ | $3,\; 1.5,\; 0.5,\; 2.0$ |
| 2 | $x_3$ | $x_1 \cdot w_1$ | $3 \times 1.5$ | $4.5$ |
| 3 | $x_4$ | $x_2 \cdot w_2$ | $0.5 \times 2.0$ | $1.0$ |
| 4 | $x_5$ | $x_3 + x_4$ | $4.5 + 1.0$ | $5.5$ |
| 5 | $x_6$ | $\exp(x_5)$ | $e^{5.5}$ | $\approx 244.6919$ |
| 6 | $x_7$ | $x_1 + x_6$ | $3 + e^{5.5}$ | $\approx 247.6919$ |

---

## 3. 自动微分（Auto Differentiation）核心原理

在计算图中，**可训练参数与输入数据一样都是图节点**。求取标量损失关于所有参数的梯度，本质上是沿计算图逆向应用链式法则（Chain Rule）：

$$
\frac{dy(z)}{dx} = \frac{dy(z)}{dz} \cdot \frac{dz}{dx}
$$

### 3.1 伴随量与多出边梯度累加规则

对计算图的最终标量输出 $y$（上例中 $y = x_7$），为图中每个节点 $x_i$ 定义其**伴随量**（Adjoint，即上游梯度）：

$$
\bar{x}_i \triangleq \frac{\partial y}{\partial x_i}
$$

当一个节点 $x$ 拥有多条出边（例如同时作为下游节点 $y$ 和 $z$ 的输入）时，由多元微积分全微分链式法则，该节点接收到的总梯度等于**所有下游路径传回的局部梯度之和**：

<div class="formula-card">
<div class="box-label">多出边（Fan-out）节点的梯度累加规则</div>

$$
\bar{x} = \bar{y} \cdot \frac{\partial y}{\partial x} + \bar{z} \cdot \frac{\partial z}{\partial x}
$$

在工程实现中，只要某个张量在前向图中被复用多次（如残差连接 `x + f(x)`、权重量共享、RNN 循环权重），反向传播时对该节点的梯度缓冲**必须累加（`+=`）而非覆盖（`=`）**。

</div>

继续以 $y = x_7 = x_1 + \exp(w_1 x_1 + w_2 x_2)$（$x_1 = 3, x_2 = 0.5, w_1 = 1.5, w_2 = 2.0$）为例，按**逆拓扑序**从输出端 $x_7$ 反向推进至全部叶子节点：

| 逆拓扑步 | 伴随量 | 链式法则展开 | 局部简化式 | 数值结果（$e^{5.5} \approx 244.6919$） |
| :---: | :---: | :--- | :--- | :---: |
| 1 | $\bar{x}_7$ | $\frac{\partial y}{\partial x_7}$ | $1$ | $1$ |
| 2 | $\bar{x}_6$ | $\bar{x}_7 \cdot \frac{\partial x_7}{\partial x_6}$ | $\bar{x}_7 \cdot 1 = 1$ | $1$ |
| 3 | $\bar{x}_5$ | $\bar{x}_6 \cdot \frac{\partial x_6}{\partial x_5}$ | $\bar{x}_6 \cdot \exp(x_5)$ | $e^{5.5} \approx 244.6919$ |
| 4 | $\bar{x}_4$ | $\bar{x}_5 \cdot \frac{\partial x_5}{\partial x_4}$ | $\bar{x}_5 \cdot 1 = \bar{x}_5$ | $e^{5.5} \approx 244.6919$ |
| 5 | $\bar{x}_3$ | $\bar{x}_5 \cdot \frac{\partial x_5}{\partial x_3}$ | $\bar{x}_5 \cdot 1 = \bar{x}_5$ | $e^{5.5} \approx 244.6919$ |
| 6 | $\bar{w}_2$ | $\bar{x}_4 \cdot \frac{\partial x_4}{\partial w_2}$ | $\bar{x}_4 \cdot x_2$ | $0.5 e^{5.5} \approx 122.3460$ |
| 7 | $\bar{x}_2$ | $\bar{x}_4 \cdot \frac{\partial x_4}{\partial x_2}$ | $\bar{x}_4 \cdot w_2$ | $2.0 e^{5.5} \approx 489.3839$ |
| 8 | $\bar{w}_1$ | $\bar{x}_3 \cdot \frac{\partial x_3}{\partial w_1}$ | $\bar{x}_3 \cdot x_1$ | $3.0 e^{5.5} \approx 734.0758$ |
| 9 | $\bar{x}_1$ | $\bar{x}_7 \cdot \frac{\partial x_7}{\partial x_1} + \bar{x}_3 \cdot \frac{\partial x_3}{\partial x_1}$ | $\bar{x}_7 \cdot 1 + \bar{x}_3 \cdot w_1$ | $1 + 1.5 e^{5.5} \approx 368.0379$ |

{% details 验算：用直接解析求导核对上述伴随结果 %}

对原函数 $y = x_1 + \exp(w_1 x_1 + w_2 x_2)$ 直接求各偏导：
- $\frac{\partial y}{\partial x_1} = 1 + w_1 \exp(w_1 x_1 + w_2 x_2) = 1 + 1.5 e^{5.5} \approx 368.0379$；
- $\frac{\partial y}{\partial x_2} = w_2 \exp(w_1 x_1 + w_2 x_2) = 2.0 e^{5.5} \approx 489.3839$；
- $\frac{\partial y}{\partial w_1} = x_1 \exp(w_1 x_1 + w_2 x_2) = 3.0 e^{5.5} \approx 734.0758$；
- $\frac{\partial y}{\partial w_2} = x_2 \exp(w_1 x_1 + w_2 x_2) = 0.5 e^{5.5} \approx 122.3460$。

与逆拓扑序伴随计算逐项一致。值得注意的是：所有节点仅需**一次**反向遍历即可同时得到全部 4 个输入的偏导，而局部中间值 $\exp(x_5)$ 被 $\bar{w}_1, \bar{x}_1, \bar{w}_2, \bar{x}_2$ 完全复用，无需重复计算。

{% enddetails %}

### 3.2 向量推广：Jacobian 与向量雅可比积（VJP）

真实神经网络中的节点不是标量而是高维向量或张量。设节点映射 $y = g(x)$，其中输入 $x \in \mathbb{R}^n$、输出 $y \in \mathbb{R}^m$。定义其 **Jacobian 矩阵** $J \in \mathbb{R}^{m \times n}$（采用分子布局：行固定 $y$ 索引、遍历 $x$ 索引；列固定 $x$ 索引、遍历 $y$ 索引）：

$$
J = \frac{\partial y}{\partial x} =
\begin{bmatrix}
\dfrac{\partial y_1}{\partial x_1} & \dfrac{\partial y_1}{\partial x_2} & \cdots & \dfrac{\partial y_1}{\partial x_n} \\[8pt]
\dfrac{\partial y_2}{\partial x_1} & \dfrac{\partial y_2}{\partial x_2} & \cdots & \dfrac{\partial y_2}{\partial x_n} \\[6pt]
\vdots & \vdots & \ddots & \vdots \\[4pt]
\dfrac{\partial y_m}{\partial x_1} & \dfrac{\partial y_m}{\partial x_2} & \cdots & \dfrac{\partial y_m}{\partial x_n}
\end{bmatrix}
$$

已知最终标量损失 $L$ 关于向量 $y$ 的梯度 $\bar{y} = \frac{\partial L}{\partial y} \in \mathbb{R}^m$，则损失关于 $x$ 的梯度 $\bar{x} \in \mathbb{R}^n$ 满足**向量雅可比积（Vector-Jacobian Product, VJP）**：

<div class="formula-card">
<div class="box-label">向量雅可比积（VJP）核心公式</div>

$$
\bar{x} = J^T \bar{y}
$$

对于线性层 $y = W x$（$W \in \mathbb{R}^{m \times n}$），有 $J = \frac{\partial y}{\partial x} = W$，直接给出：

$$
\bar{x} = W^T \bar{y}, \qquad \bar{W} = \bar{y} x^T
$$

</div>

{% details 展开推导：VJP 公式与矩阵乘法的参数梯度（含 Batch 维度） %}

**1. 证明 $\bar{x} = J^T \bar{y}$**：

考察 $x$ 的第 $j$ 个分量 $x_j$，它通过 $y$ 的全部 $m$ 个分量影响标量损失 $L$。由多元链式法则：

$$
\bar{x}_j = \frac{\partial L}{\partial x_j} = \sum_{i=1}^{m} \frac{\partial L}{\partial y_i} \frac{\partial y_i}{\partial x_j} = \sum_{i=1}^{m} J_{ij} \bar{y}_i = \sum_{i=1}^{m} (J^T)_{ji} \bar{y}_i = (J^T \bar{y})_j
$$

写成向量形式即 $\bar{x} = J^T \bar{y}$。

**2. 推导 $y = W x$ 的输入梯度与权重梯度**：

写出分量形式 $y_i = \sum_{k=1}^{n} W_{ik} x_k$：
- 对 $x_j$ 求偏导：$J_{ij} = \frac{\partial y_i}{\partial x_j} = W_{ij}$，故 $J = W$，从而 $\bar{x} = W^T \bar{y}$；
- 对 $W_{ij}$ 求偏导：$W_{ij}$ 仅出现在第 $i$ 个输出分量 $y_i$ 中，且系数为 $x_j$，因此：

$$
\bar{W}_{ij} = \frac{\partial L}{\partial y_i} \frac{\partial y_i}{\partial W_{ij}} = \bar{y}_i x_j \implies \bar{W} = \bar{y} x^T
$$

**3. 推广至 Batch 矩阵乘 $Y = X W$（$X \in \mathbb{R}^{B \times D_{\text{in}}},\; W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}},\; Y \in \mathbb{R}^{B \times D_{\text{out}}}$）**：

由 $Y_{bk} = \sum_{d=1}^{D_{\text{in}}} X_{bd} W_{dk}$：
- $\bar{X}_{bd} = \sum_{k} \bar{Y}_{bk} W_{dk} = (\bar{Y} W^T)_{bd} \implies \bar{X} = \bar{Y} W^T$；
- $\bar{W}_{dk} = \sum_{b} \bar{Y}_{bk} X_{bd} = (X^T \bar{Y})_{dk} \implies \bar{W} = X^T \bar{Y}$。

{% enddetails %}

<div class="intuition-box">
<div class="box-label">系统洞察：为什么深度学习框架不显式构造 Jacobian，且必须用反向模式？</div>

1. **算子级免物化**：对于逐元素算子（如 $y = \text{ReLU}(x)$，$x \in \mathbb{R}^n$），其 Jacobian 是 $n \times n$ 的对角阵。若 $n = 10^6$，显式存储 $J$ 需 $10^{12}$ 个浮点数（4 TB）；而 VJP 算子只需执行逐元素掩码乘 $\bar{x} = \bar{y} \odot \mathbb{I}(x > 0)$，空间和时间复杂度均为 $O(n)$。
2. **输入输出维度极度不对称**：现代 LLM 的参数维度 $D_{\text{in}}$ 在 $10^9 \sim 10^{12}$ 量级，而损失函数输出维度 $D_{\text{out}} = 1$。反向模式（Reverse-Mode AD，即逐层计算 VJP）只需**一次**反向遍历即可求出全部 $D_{\text{in}}$ 个偏导，代价与前向传播同阶（约 $2\times$ 前向 FLOPs）；而前向模式（Forward-Mode AD，计算 Jacobian-Vector Product, JVP）每求一个参数方向的导数都需完整跑一次前向，总代价正比于 $D_{\text{in}}$，在神经网络训练中完全不可行。

</div>

### 3.3 将自动微分本身构建为计算图

自动微分（Auto Differentiation）与“针对单个样本手写反向数值循环”的关键区别在于：**框架把反向梯度计算本身也构造为一张计算图（Backward Graph）**，与前向计算图相连，从而对任意输入数据和任意损失函数通用。

回到 $y = x_1 + \exp(w_1 x_1 + w_2 x_2)$ 的例子（Slide 27），完整的**前向图 + 反向伴随图**连接关系如下：

```text
   [前向计算图]                                    [反向伴随计算图]
  x_1 ──────┬──▶ (*) ──▶ x_3 ──┐                  x̄_1 ◀──(+)── x̄_{1→3} ◀──(*)── x̄_3 ◀──(id)──┐
  w_1=1.5 ──┘       │          │                   ▲       ▲                 │                 │
                    │          ├──(+)──▶ x_5       │       └─(引入前向 w_1)  └──(*)──▶ w̄_1     │
  x_2 ──────┬──▶ (*) ──▶ x_4 ──┘          │        │                             ▲             │
  w_2=2.0 ──┘                             │        │                    (引入前向 x_1)         │
                                      (exp)        │                                           ├── x̄_5
                                          ▼        │              x̄_2 ◀──(*)── x̄_4 ◀──(id)─────┘    ▲
                                         x_6       │                      ▲     │                   │
                                          │        │             (引入前向 w_2)  └──(*)──▶ w̄_2      (*)
                                         (+) ◀── x_1                              ▲                 │  ▲
                                          │        │                     (引入前向 x_2)             │  │
                                          ▼        │                                                │  x̄_{5→6} = exp(x_5)
                                         x_7       └──────────────────(来自 x̄_7 = 1 的直连边)───────┼──▲ (引入前向 x_5)
                                                                                                    │
                                                                                         x̄_6 ◀──(id)┴── x̄_7 = 1
```

这张双图结构揭示了两个极重要的系统特性：
1. **跨图数据依赖（激活显存来源）**：反向图中的乘/指数算子必须读取前向图的节点值（如 $x_1, x_2, x_5, w_1, w_2$）。这意味着前向传播结束后，不能立即释放中间激活张量，必须将其驻留在显存中直到反向传播消费完毕——这正是大模型训练激活显存爆炸以及后续 [L15 · ZeRO 与激活重计算](../lec15-zero/) 优化的直接根源。
2. **统一的图优化与高阶求导**：由于反向图本身也是由基本算子（`+`, `*`, `exp`, `id`）组成的 DAG，框架可以复用同一套调度器、算子融合编译器甚至再次对其构造反向图来求二阶导数（Hessian-Vector Product）。

### 3.4 核心引擎实现剖析（面向 HW2）

以下三段核心代码（源自讲义 Slides 28–30，基于 HIPS Autograd 架构）完整展示了如何用约 50 行 Python 实现一个支持动态构图、多出边累加和任意函数求导的自动微分引擎。

#### （1）反向传播核心：`backward_pass` 与 `add_outgrads`

```python
def backward_pass(g, end_node):
    """反向传播：从终点节点按逆拓扑序遍历计算图，计算局部 VJP 并累加梯度。"""
    outgrads = {end_node: g}
    for node in toposort(end_node):
        outgrad = outgrads.pop(node)
        fun, value, args, kwargs, argnums = node.recipe
        for argnum, parent in zip(argnums, node.parents):
            # 查找当前原语算子 fun 关于第 argnum 个参数的 VJP 函数
            vjp = primitive_vjps[fun][argnum]

            # 计算经由当前节点传回给 parent 节点的梯度贡献
            parent_grad = vjp(outgrad, value, *args, **kwargs)

            # 累加至 parent 的梯度字典中（处理多出边 fan-out 汇聚）
            outgrads[parent] = add_outgrads(outgrads.get(parent), parent_grad)
    return outgrad


def add_outgrads(prev_g, g):
    """将多条下游路径回传的梯度贡献相加。"""
    if prev_g is None:
        return g
    return prev_g + g
```

逐行剖析其关键设计细节：
- **`toposort(end_node)` 的方向**：此处返回的是从 `end_node` 出发、沿 `parents` 方向拓扑排序后的序列（即前向计算图的**逆拓扑序**），保证访问任何 `node` 时，其所有子节点回传的梯度都已经全部累加进 `outgrads[node]`。
- **`outgrads.pop(node)`**：取出当前节点聚合完毕的总上游梯度 `outgrad`，同时从字典中弹出该项，尽早释放中间梯度张量的内存。
- **`node.recipe`**：前向执行时记录的“算子配方”，包含原语函数 `fun`、前向输出 `value`、输入参数 `args`/`kwargs` 及可微参数的位置索引 `argnums`。
- **循环结束时的 `return outgrad`**：由于 `start_node`（待求导的自变量根节点）没有父节点且排在逆拓扑序最末尾，循环最后一次弹出的 `outgrad` 恰好就是最终目标梯度。

#### （2）构图与高阶函数变换：`make_vjp` 与 `grad`

```python
def make_vjp(fun, x):
    """构造单参函数 fun 在点 x 处的向量-雅可比积（VJP）闭包函数。"""
    start_node = Node.new_root()
    end_value, end_node = trace(start_node, fun, x)
    if end_node is None:
        # 输出与输入 x 无计算依赖，梯度恒为零张量
        def vjp(g):
            return np.zeros_like(x)
    else:
        def vjp(g):
            return backward_pass(g, end_node)
    return vjp, end_value


def grad(fun, argnum=0):
    """函数变换：给定 fun，返回计算其关于第 argnum 个参数梯度的新函数。"""
    def gradfun(*args, **kwargs):
        # 固定其他参数，构造仅对第 argnum 个参数求导的单参函数
        unary_fun = lambda x: fun(*subval(args, argnum, x), **kwargs)

        # 前向追踪构造 VJP，并以全 1 张量作为标量输出的初始上游梯度
        vjp, ans = make_vjp(unary_fun, args[argnum])
        return vjp(np.ones_like(ans))
    return gradfun
```

注意这种**函数式变换**（Functional Transformation）设计的优雅之处：`grad(fun)` 接收一个函数并返回另一个函数（这正是后来 JAX `jax.grad` 的直接思想源头，见 [L10 · JAX、XLA 与 TPU](../lec10-jax-xla-tpu/)）。`trace` 负责将 `x` 包装为 `Box` 节点并在前向执行原语算子时动态拦截、录制 `node.recipe` 与 `node.parents`。

#### （3）端到端应用示例：多层神经网络分类器

```python
def neural_net_predict(params, inputs):
    """分类用多层前馈神经网络。
    params: (W, b) 元组列表；inputs: (N x D) 输入矩阵。
    返回归一化后的各类别对数概率（LogSoftmax）。
    """
    for W, b in params:
        outputs = np.dot(inputs, W) + b
        inputs = np.tanh(outputs)
    return outputs - logsumexp(outputs, axis=1, keepdims=True)


def log_posterior(params, inputs, targets, L2_reg):
    log_prior = -L2_reg * l2_norm(params)
    log_lik = np.sum(neural_net_predict(params, inputs) * targets)
    return log_prior + log_lik


# 定义小批量训练目标（负对数后验 = 交叉熵损失 + L2 正则项）
def objective(params, iter):
    idx = batch_indices(iter)
    return -log_posterior(params, train_images[idx], train_labels[idx], L2_reg)


# 一行代码自动生成参数梯度函数（默认对第 0 个参数 params 求导）
objective_grad = grad(objective)
```

### 3.5 梯度正确性验证：中心有限差分法

自己实现框架或自定义算子的 `backward`（尤其是写 CUDA 反向核函数，如 [HW2](../hw2-minitorch/) 与 [HW4](../hw4-transformer-cuda/)）时，必须通过**数值有限差分**（Finite Differences）来验证解析梯度是否准确：

<div class="formula-card">
<div class="box-label">中心差分梯度检验公式</div>

$$
\frac{\partial f(x_1, x_2)}{\partial x_1} \approx \frac{f(x_1 + h, x_2) - f(x_1 - h, x_2)}{2h}
$$

工程执行三要点：
1. **必须使用双精度浮点数（`fp64`）**；
2. **选取微小步长** $h = 10^{-6}$（`0.000001`）；
3. **对每个待检坐标执行两次前向计算**（$x_1 + h$ 与 $x_1 - h$）。

</div>

{% details 展开推导：为什么用中心差分而不是单边差分？为什么必须用 fp64？ %}

**1. 截断误差阶数对比**：

对 $f(x \pm h)$ 在 $x$ 处作三阶泰勒展开：

$$
f(x + h) = f(x) + h f'(x) + \frac{h^2}{2} f''(x) + \frac{h^3}{6} f'''(x) + O(h^4)
$$

$$
f(x - h) = f(x) - h f'(x) + \frac{h^2}{2} f''(x) - \frac{h^3}{6} f'''(x) + O(h^4)
$$

- **单边前向差分**：$\frac{f(x+h) - f(x)}{h} = f'(x) + \frac{h}{2} f''(x) + O(h^2)$，截断误差为 $O(h)$；
- **中心差分**：两式相减后偶数阶项 $\frac{h^2}{2} f''(x)$ 严格抵消：

$$
\frac{f(x+h) - f(x-h)}{2h} = f'(x) + \frac{h^2}{6} f'''(x) + O(h^4)
$$

截断误差降为 $O(h^2)$。当 $h = 10^{-6}$ 时，中心差分截断误差仅约 $10^{-12}$，比单边差分（约 $10^{-6}$）高出 6 个数量级。

**2. 浮点舍入误差与 fp64 的必要性**：

分子 $f(x+h) - f(x-h)$ 涉及两个相近大数的减法（灾难性抵消），引入的舍入误差量级约为 $\frac{\epsilon_{\text{mach}} |f(x)|}{h}$。总误差为截断误差与舍入误差之和：

$$
E(h) \approx C_1 h^2 + C_2 \frac{\epsilon_{\text{mach}}}{h}
$$

- 在 **FP32** 中，$\epsilon_{\text{mach}} \approx 1.19 \times 10^{-7}$。若取 $h = 10^{-6}$，舍入误差高达 $\frac{10^{-7}}{10^{-6}} \sim 0.1$，梯度检验完全失效；
- 在 **FP64** 中，$\epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$。求导令 $E'(h) = 0$ 得最优步长 $h^* \sim \epsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}$，取 $h = 10^{-6}$ 时舍入误差仅约 $10^{-10}$，总误差可稳定控制在 $10^{-9}$ 以下。

此外，对 $d$ 维参数向量检验全部偏导需要 $2d$ 次前向传播，计算复杂度为 $O(d \cdot T_{\text{fwd}})$，因此有限差分只能用于小张量单元测试（如 `torch.autograd.gradcheck`），绝不能用于训练过程。

{% enddetails %}

### 3.6 课堂 Quiz 演练：Sigmoid 复合计算图求导

讲义 Slide 32 给出了如下计算图（无任何额外提示，要求识别函数并推导伴随梯度）：

```text
  x_1 ──┐
        ├──(*)──▶ x_2 ──(-)──▶ x_3 ──(exp)──▶ x_4 ──┐
    w ──┘                                           ├──(+)──▶ x_6 ──(1/x)──▶ x_7
                                        x_5 (= 1) ──┘
```

{% details 点击展开：Quiz 完整前向识别与逆拓扑伴随推导 %}

**第一步：前向表达式还原**

按拓扑序写出每个节点：
- $x_2 = w x_1$
- $x_3 = -x_2 = -w x_1$
- $x_4 = \exp(x_3) = e^{-w x_1}$
- $x_6 = x_5 + x_4 = 1 + e^{-w x_1}$
- $x_7 = \frac{1}{x_6} = \frac{1}{1 + e^{-w x_1}} = \sigma(w x_1)$

该计算图正是单个神经元的 **Sigmoid 激活函数**。

**第二步：按逆拓扑序计算各节点伴随量**

设 $\bar{x}_i = \frac{\partial x_7}{\partial x_i}$：

1. $\bar{x}_7 = 1$
2. $\bar{x}_6 = \bar{x}_7 \cdot \frac{d(x_6^{-1})}{dx_6} = -\frac{1}{x_6^2} = -x_7^2$
3. $\bar{x}_4 = \bar{x}_6 \cdot \frac{\partial (1 + x_4)}{\partial x_4} = \bar{x}_6 = -\frac{1}{x_6^2}$（同时常量节点 $\bar{x}_5 = \bar{x}_6$）
4. $\bar{x}_3 = \bar{x}_4 \cdot \exp(x_3) = -\frac{x_4}{x_6^2}$
5. $\bar{x}_2 = \bar{x}_3 \cdot (-1) = \frac{x_4}{x_6^2}$
6. 对叶子节点 $w$ 和 $x_1$：
   - $\bar{w} = \bar{x}_2 \cdot x_1 = \frac{x_4}{x_6^2} \cdot x_1$
   - $\bar{x}_1 = \bar{x}_2 \cdot w = \frac{x_4}{x_6^2} \cdot w$

**第三步：代数化简（验证 Sigmoid 经典导数公式）**

注意到 $x_4 = x_6 - 1$ 且 $x_7 = \frac{1}{x_6}$，因此：

$$
\frac{x_4}{x_6^2} = \frac{x_6 - 1}{x_6^2} = \frac{1}{x_6} \left(1 - \frac{1}{x_6}\right) = x_7 (1 - x_7) = \sigma(w x_1)\bigl(1 - \sigma(w x_1)\bigr)
$$

从而得到：

$$
\bar{w} = \sigma(w x_1)\bigl(1 - \sigma(w x_1)\bigr) x_1, \qquad
\bar{x}_1 = \sigma(w x_1)\bigl(1 - \sigma(w x_1)\bigr) w
$$

**工程启示**：若将整个 Sigmoid 封装为单个融合算子（Fused Op），反向传播只需缓存输出 $x_7$（1 个张量），而不必像细粒度拆解那样缓存 $x_2, x_3, x_4, x_6$ 四个中间张量，大幅降低显存占用与 HBM 读写带宽。

{% enddetails %}

---

## 4. 深度学习框架架构设计与实现

将计算图、自动微分与底层硬件核函数（CUDA/cuBLAS/TPU）整合为一个可扩展的编程系统，即构成现代深度学习框架。

### 4.1 设计目标与主流框架全景对比

面向深度学习与大语言模型的框架需同时满足三项系统目标：

1. **强表达力（Expressive）**：能够清晰描述任意拓扑的神经网络，并允许开发者注册自定义算子与网络层；
2. **高生产力（Productive）**：屏蔽底层硬件编程细节（无需手工编写 CUDA 核函数）与繁琐的微积分推导（内置自动微分）；
3. **高效可扩展（Efficient）**：在大规模训练与推理场景下自动实现硬件加速，并平滑扩展至海量数据与超大模型规模。

下表汇总了四类代表性数值与深度学习框架的系统特性对比（源自讲义 Slide 35）：

| 对比维度 | PyTorch | TensorFlow | JAX | NumPy |
| :--- | :--- | :--- | :--- | :--- |
| **核心定位** | 深度学习 | 深度学习 | 数值计算与机器学习 | 通用数值计算 |
| **编程范式** | 动态图（Eager Execution） | 静态图（Graph Mode，亦支持 Eager） | 函数式程序变换（Functional Transformations） | 过程式（Procedural） |
| **自动微分** | 动态计算图（Define-by-Run） | 静态计算图（Define-and-Run） | 基于函数变换（`grad` / `jit`） | 不支持 |
| **硬件支持** | CPU、GPU、TPU | CPU、GPU、TPU | CPU、GPU、TPU | 仅 CPU |
| **易用性** | 高度 Pythonic，直观易调试 | 存在一定学习曲线 | Pythonic 且具函数式纯净性 | 极易上手，原生 Python |
| **生态系统** | PyTorch Lightning、TorchVision 等 | TensorBoard、TensorFlow Extended (TFX) | 与 NumPy 接口无缝融合 | 无专用深度学习生态 |
| **并行机制** | 多 GPU：`DataParallel` / `DDP` | 多 GPU/TPU：`tf.distribute` | 多 GPU/TPU：`pmap`（及现代 `shard_map`/SPMD） | 无内置分布式并行 |

<div class="intuition-box">
<div class="box-label">系统权衡：动态图与静态图的收敛趋势</div>

- **静态图（Define-and-Run，如 TF v1 / XLA）**：先完整构造符号图再执行，编译器握有全局拓扑视图，易于做算子融合（Kernel Fusion）、死代码消除与静态显存规划；代价是控制流表达受限、调试难以使用原生 Python 断点。
- **动态图（Define-by-Run，如 PyTorch Eager）**：前向执行的同时动态录制计算图，天然兼容 Python `if`/`for` 与交互式调试；代价是逐算子派发存在 Python 解释器调度开销，且难以跨算子融合。
- **现代融合方案**：PyTorch 2.x 通过 `torch.compile`（TorchDynamo + Inductor）在保留动态图开发体验的同时，按需捕获子图进行静态编译优化；JAX 则通过 `@jax.jit` 将纯 Python 函数追踪为 XLA HLO 静态图执行。

</div>

### 4.2 延迟执行范式与核心组件（Mini-TensorFlow 架构）

经典数据流图框架采用**两阶段延迟执行**（Deferred Execution）原则：
1. **定义阶段（Define）**：用占位符、变量、常量与算子构造符号计算图，此时不触发实际数值计算；
2. **执行阶段（Execute）**：在执行会话（Session）中将计算图优化并下发至指定设备（CPU/GPU）运行。

#### 统一数据抽象：Tensor

所有数据（标量、向量、矩阵及高维批量特征）均统一表示为多维数组 **Tensor**，携带形状 `shape` 与数据类型 `dtype` 元信息：

```python
# TensorFlow
tf.constant([[1, 2], [3, 4]])  # shape=(2, 2), dtype=int32
# tf.Tensor([[2 3] [4 5]], shape=(2, 2), dtype=int32)

# PyTorch
torch.tensor([[1., 2.], [3., 4.]])
```

#### 四类计算图节点

以单层全连接激活 $h = \text{ReLU}(W x + b)$ 为例（注意代码中行向量习惯写作 `matmul(x, W) + b`）：

```python
import tensorflow as tf

b = tf.Variable(tf.zeros((100,)))
W = tf.Variable(tf.random_uniform((784, 100), -1, 1))
x = tf.placeholder(tf.float32, (1, 784))
h = tf.nn.relu(tf.matmul(x, W) + b)
```

对应的四类节点职责如下：

| 节点类型 | 生命周期与状态性 | 典型用途 | TensorFlow / PyTorch 对应接口 |
| :--- | :--- | :--- | :--- |
| **Placeholder** | 无状态，仅声明形状与类型，运行时由 `feed_dict` 注入 | 输入样本 `x`、训练标签 `y` | TF v1 `tf.placeholder`（TF v2 Eager 无需显式声明） |
| **Variable** | **有状态**，跨多次图执行持久保存并原地更新数值 | 神经网络权重 `W`、偏置 `b` | `tf.Variable(initial_value, trainable, name)` / `nn.Parameter` |
| **Constant** | 不可变静态数据 | 固定超参、常量系数（如 `15`, `5`） | `tf.constant` / 常量 `torch.tensor` |
| **Operation** | 接收若干输入节点，封装 `forward` 与 `backward` | `MatMul`、`Add`、`ReLU`、`CrossEntropy` | `tf.linalg.matmul` / `torch.matmul`、`tf.math.add` / `torch.add`、`tf.nn.relu` / `torch.nn.ReLU` |

其中，`ReLU` 算子逐元素定义为：

$$
\text{ReLU}(x) = \begin{cases} 0, & x \le 0 \\ x, & x > 0 \end{cases}
$$

每个自定义 `Operation` 子类必须明确定义输入依赖以及 `forward` / `backward` 两个方法（在讲义 Slide 43 骨架基础上补全反向实现）：

```python
class AddOperation(Operation):
    """定义加法算子 a + b。"""
    def __init__(self, a, b):
        # a, b 为上游输入节点
        super().__init__([a, b])

    def forward(self, a, b):
        # 前向求值
        return a + b

    def backward(self, upstream_grad):
        # ∂(a+b)/∂a = 1, ∂(a+b)/∂b = 1，直接透传上游梯度
        return [upstream_grad, upstream_grad]
```

#### 将损失与优化器纳入同一张计算图

在统一的数据流图框架中，损失函数与优化器更新步同样被表达为图节点：

```python
# 1. 定义标签占位符与交叉熵损失节点
prediction = tf.nn.softmax(...)                     # 网络输出的类别概率
label = tf.placeholder(tf.float32, [100, 10])
cross_entropy = -tf.reduce_sum(label * tf.log(prediction), axis=1)

# 2. 优化器将自动微分梯度算子与参数更新算子挂载到计算图
train_step = tf.train.GradientDescentOptimizer(0.5).minimize(cross_entropy)
```

调用 `.minimize(cross_entropy)` 时，框架会从 `cross_entropy` 节点反向追踪所有 `trainable=True` 的 `Variable` 节点，自动挂载对应的 VJP 梯度节点，并追加原地更新算子 `AssignSub(var, lr * grad)`，返回一个代表完整训练步的 `train_step` 节点。

#### Session：设备绑定与图执行引擎

在静态图框架（如 TF v1）中，`Session` 是计算图与底层硬件执行上下文（CPU / GPU）的绑定环境。以下示例清晰展示了两阶段执行（Slide 47）：

```python
import tensorflow as tf

with tf.Session() as sess:
    # Phase 1: 构造静态计算图（仅登记节点与边，不执行算术运算）
    a = tf.constant(15, name="a")
    b = tf.constant(5, name="b")
    prod = tf.multiply(a, b, name="Multiply")
    sum = tf.add(a, b, name="Add")
    res = tf.divide(prod, sum, name="Divide")

    # Phase 2: 在 Session 中运行目标节点（输出 75 / 20 = 3.75）
    out = sess.run(res)
    print(out)
```

根据讲义 Slides 48–49 的规范，从零实现一个 `Session.run` 执行引擎只需串联两步：**从目标操作节点出发做拓扑排序**，然后**按节点类型分派求值**：

```python
class Session:
    def run(self, operation, feed_dict=None):
        """在指定数据注入字典 feed_dict 下执行计算图，返回 operation 的求值结果。"""
        feed_dict = feed_dict or {}

        # 1. 从终点 operation 出发获取合法前向拓扑序
        nodes_postorder = topological_sort(operation)

        # 2. 按拓扑序依次计算每个节点的输出值
        for node in nodes_postorder:
            if isinstance(node, Placeholder):
                # 占位符节点：从 feed_dict 取出外部喂入的实际数组
                node.output = feed_dict[node]
            elif isinstance(node, (Variable, Constant)):
                # 变量或常量节点：直接读取自身存储的数值
                node.output = node.value
            elif isinstance(node, Operation):
                # 算子节点：收集各输入节点的前向输出，调用 forward 计算
                inputs = [inp.output for inp in node.input_nodes]
                node.output = node.forward(*inputs)

        return operation.output
```

### 4.3 动手实践资源

课程配套提供了从零搭建 `mini_tensorflow` 计算图与自动微分的交互式 Notebook，建议结合本讲内容与 [HW2 · MiniTorch 框架](../hw2-minitorch/) 同步完成：

- **代码仓库目录**：[llmsys_code_examples/mini_tensorflow](https://github.com/llmsystem/llmsys_code_examples/tree/main/mini_tensorflow)
- **动手填空版 Notebook**：[mini_tensorflow.ipynb](https://github.com/llmsystem/llmsys_code_examples/blob/main/mini_tensorflow/mini_tensorflow.ipynb)
- **完整参考实现 Notebook**：[mini_tensorflow_full.ipynb](https://github.com/llmsystem/llmsys_code_examples/blob/main/mini_tensorflow/mini_tensorflow_full.ipynb)

---

## 5. 核心总结、延伸阅读与工程自检

<div class="takeaway">

**全讲核心要点回溯**：
1. **学习算法**：神经网络参数学习归结为通过一阶梯度下降（SGD）最小化损失函数（分类任务常用融合 logits 的 Cross-Entropy）。
2. **计算图**：将任意网络表达为由 Placeholder、Variable、Constant、Operation 组成的有向无环图，前向计算即沿拓扑序遍历求值。
3. **自动微分**：利用逆拓扑序与算子级 VJP（$\bar{x} = J^T \bar{y}$）构造反向伴随图，多出边节点梯度必须累加；梯度实现需在 `fp64` 下用中心有限差分检验。
4. **框架工程**：通过“符号构图 + 延迟执行/动态追踪 + 硬件后端调度”的三层解耦，同时满足表达力、开发生产力与大规模硬件加速效率。

</div>

### 延伸阅读与下讲预习

**本讲延伸阅读（Additional Reading）**：
- Atilim Gunes Baydin et al., *Automatic Differentiation in Machine Learning: a Survey*, [arXiv:1502.05767](https://arxiv.org/abs/1502.05767)
- Mathieu Blondel & Vincent Roulet, *The Elements of Differentiable Programming* (Book), [arXiv:2403.14606](https://arxiv.org/abs/2403.14606)
- Martín Abadi et al., *TensorFlow: A System for Large-Scale Machine Learning*, OSDI 2016

**下一讲预习文献（衔接 [L05 · LLM 架构与预训练](../lec05-llm-architecture/)）**：
- Ashish Vaswani et al., *Attention Is All You Need*, NeurIPS 2017
- Tom B. Brown et al., *Language Models are Few-Shot Learners* (GPT-3), NeurIPS 2020
- DeepSeek-AI, *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*, 2024

### 工程自检 Q&A

{% details 自检 1：在 backward_pass 中，为什么必须按逆拓扑序遍历，而不能按普通的 BFS/DFS 顺序反向遍历？ %}

**解析**：当计算图中存在**菱形结构或多路径汇聚**（如本讲例子中的 $x_1$ 同时经直连边流向 $x_7$、经长路径 $x_3 \to x_5 \to x_6$ 流向 $x_7$，或 Transformer 中的残差分支）时，普通 BFS/DFS 可能在某条较长路径尚未回传梯度之前，就提前访问了共享祖先节点 $x_1$ 并将其不完整的 `outgrad` 继续向上游传播，导致梯度漏算或同一祖先节点被重复遍历引发指数级计算爆炸。严格按**逆拓扑序**遍历能保证：处理任意节点 `node` 时，其所有下游消费者均已处理完毕，`outgrads[node]` 中的梯度已是所有出边贡献的完整总和，每个节点和每条边恰好仅访问一次，总复杂度严格维持在 $O(|V| + |E|)$。

{% enddetails %}

{% details 自检 2：对矩阵乘法 $Y = X W$（$X \in \mathbb{R}^{B \times d}, W \in \mathbb{R}^{d \times k}$），一次前向传播与一次完整反向传播的 FLOPs 比例是多少？ %}

**解析**：
- **前向传播**：计算 $Y = X W$，需 $2 B d k$ 次浮点乘加（FLOPs）；
- **反向传播**：需计算两个矩阵乘法：
  1. 对激活的梯度 $\bar{X} = \bar{Y} W^T$（维度 $[B, k] \times [k, d]$），需 $2 B d k$ FLOPs；
  2. 对权重的梯度 $\bar{W} = X^T \bar{Y}$（维度 $[d, B] \times [B, k]$），需 $2 B d k$ FLOPs。

因此线性层反向传播的计算量恰好是前向传播的 **2 倍**，一次完整前向 + 反向训练步的总计算量约为前向的 **3 倍**（这也是大模型训练经典估算公式 $6 \Phi D$ 的由来：前向 $2\Phi$ + 反向 $4\Phi$ per token）。

{% enddetails %}

{% details 自检 3：在训练期为什么要缓存前向激活值，而推理期（如 torch.no_grad()）可以不缓存？ %}

**解析**：观察第 3.3 节的双图连接关系即可发现，反向图中几乎所有非线性算子与双线性算子的局部导数都依赖前向输入或输出值（例如 $\text{MatMul}$ 需缓存输入 $X$ 与权重 $W$，$\exp(x_5)$ 需缓存 $x_5$ 或 $x_6$，$\text{ReLU}(x)$ 需缓存 $x > 0$ 的布尔掩码）。只有在训练阶段执行 `backward()` 时才需要消费这些跨图依赖；推理阶段（`torch.no_grad()`）不需要构造反向伴随图，因此无需录制 `node.recipe` 与父节点引用，每算完一层即可立即回收上一层的中间激活显存。

{% enddetails %}
