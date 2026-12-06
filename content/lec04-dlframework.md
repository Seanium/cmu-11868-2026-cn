## 一、课程导览与前置回顾

### Slide 01 · 深度学习框架与自动微分

![Slide 01：深度学习框架与自动微分](/assets/slides/lec04-dlframework/slide-01.jpg)

**深度学习框架与自动微分**（Deep Learning Framework and Auto Differentiation）

- 主讲人：Lei Li（李磊）
- 所属机构：卡内基梅隆大学计算机科学学院（Carnegie Mellon University, School of Computer Science）语言技术研究所（Language Technologies Institute, LTI）
- 课程标识：LLM Systems（大语言模型系统，CMU 11-868）

---

### Slide 02 · 课程日程与作业通知

![Slide 02：课程日程与作业通知](/assets/slides/lec04-dlframework/slide-02.jpg)

本页同步课程近期重要时间节点：

- **HW1 延期**：[Assignment 1（CUDA 编程）](../hw1-cuda/) 截止时间顺延至 9 月 4 日午夜。
- **HW2 发布**：[Assignment 2（MiniTorch 框架）](../hw2-minitorch/) 于当日发布，截止时间仍为 9 月 9 日。
- **课程项目组队**：项目组队截止日期为 9 月 16 日，需在 Canvas 平台提交分组名单。

---

### Slide 03 · 上节回顾：GPU 性能加速

![Slide 03：上节回顾 GPU 性能加速](/assets/slides/lec04-dlframework/slide-03.jpg)

回顾上一讲 [Lecture 03（GPU 性能加速）](../lec03-gpu-acceleration/) 的四项核心主题：

- **分块计算（Tiling）**：利用片上 Shared Memory 对矩阵分块，提升矩阵计算的数据复用率与访存效率。
- **合并内存访问（Coalesced Memory Access）**：使同一 Warp 内相邻线程访问连续全局显存地址，减少显存事务开销。
- **稀疏矩阵表示与乘法**：针对稀疏结构采用压缩存储格式并优化稀疏矩阵乘法计算。
- **cuBLAS**：NVIDIA 官方高度优化的基础线性代数加速库。

---

### Slide 04 · 本讲议程（一）：神经网络学习算法

![Slide 04：本讲议程 神经网络学习算法](/assets/slides/lec04-dlframework/slide-04.jpg)

本讲内容按四个递进模块展开，当前红色箭头指向第一部分：

- $\Rightarrow$ **神经网络学习算法**（Learning algorithm for Neural Network）
- 计算图（Computation Graph）
- 自动微分（Auto Differentiation）
- 综合实践：实现一个深度学习框架（Put Together: Implementing a Deep Learning Framework）

---

## 二、神经网络学习算法与梯度下降

### Slide 05 · 简单前馈神经网络

![Slide 05：简单前馈神经网络](/assets/slides/lec04-dlframework/slide-05.jpg)

左侧列举典型神经网络的基础层类型：

- 神经网络层（Neural network layers）
  - **Embedding（查找表，lookup table）**：将离散词元映射为稠密向量表示。
  - **Linear**：线性变换层（全连接层）。
  - **ReLU**：非线性激活层。
  - **Average pooling**：平均池化层。
  - **Softmax**：将未归一化得分映射为类别概率分布。

右侧结构图展示了一个文本分类前馈网络自底向上的数据流：输入句子 `"It is a good movie"` 依次经过 `Embedding` $\to$ `Linear` $\to$ `ReLU` $\to$ `Linear` $\to$ `Avg`（平均池化） $\to$ `Softmax` 输出预测概率。

---

### Slide 06 · 学习问题的形式化定义

![Slide 06：学习问题的形式化定义](/assets/slides/lec04-dlframework/slide-06.jpg)

- 给定由输入-输出对组成的训练集：

$$D = \{(x_n, y_n)\}_{n=1}^{N}$$

  - 其中 $x_n$ 和 $y_n$ 都可以是向量。
- **优化目标**：寻找一组模型参数，使模型对每个训练输入都产生最准确的输出（或其紧密近似）。
- **神经网络参数学习正是这一问题的具体实例**：在网络拓扑架构预先给定的前提下，通过数据求解所有可学习参数。

右侧示意图刻画了一个多层全连接神经网络的映射结构：底部输入向量 $\mathbf{x}$ 经由多条带权有向边逐层连接至隐层神经元，最终汇聚至顶部输出 $y$。

---

### Slide 07 · 分类任务的训练损失

![Slide 07：分类任务的训练损失](/assets/slides/lec04-dlframework/slide-07.jpg)

- $(x_n, y_n)$ 为用于训练的数据与标签对。
- **交叉熵损失（Cross entropy）**：

$$\mathcal{L}(\theta) = \frac{1}{N} \sum_{n=1}^{N} -\log f(x_n)_{y_n}$$

  其中 $f(x_n)_{y_n}$ 表示模型对样本 $x_n$ 预测出的真实类别 $y_n$ 对应的概率。
- **PyTorch 中 `CrossEntropyLoss` 的工程实现**：
  - 直接在 **logits**（未归一化的原始输出分数）上计算负对数似然（Negative Log-Likelihood），而非先显式计算 Softmax 再取对数（即融合 `LogSoftmax` 与 `NLLLoss`，既避免指数上溢/下溢，又提升数值稳定性）。

---

### Slide 08 · 本讲核心问题：以 PyTorch 为例

![Slide 08：本讲核心问题 以 PyTorch 为例](/assets/slides/lec04-dlframework/slide-08.jpg)

以三行典型 PyTorch 训练代码切入核心机制：

```python
loss = nn.CrossEntropyLoss()
output = loss(input_logits, target_labels)
grads = output.backward()
```

右侧红色箭头指向 `output.backward()`，引出本讲必须回答的两个底层系统问题：

- `backward()` 内部究竟是如何实现的？
- 它为何能够通用地作用于**任意结构**的神经网络？

---

### Slide 09 · 通用迭代优化算法

![Slide 09：通用迭代优化算法](/assets/slides/lec04-dlframework/slide-09.jpg)

- 考虑一般的函数最小化问题，其中 $x$ 为待求未知变量：

$$\min_{x} f(x), \quad \text{where } f : \mathbb{R}^d \to \mathbb{R}$$

- **迭代更新算法（Iterative update algorithm）**：

$$x_{t+1} \leftarrow x_t + \Delta$$

- 目标是使更新后的函数值显著下降：$f(x_{t+1}) \ll f(x_t)$。
- **核心问题**：如何确定每一步的更新量 $\Delta$？

---

### Slide 10 · 梯度下降法

![Slide 10：梯度下降法](/assets/slides/lec04-dlframework/slide-10.jpg)

对目标函数在 $x_t$ 处进行一阶泰勒展开近似：

$$f(x_t + \Delta x) \approx f(x_t) + \Delta x^T \nabla f\big|_{x_t}$$

- 为使线性增量项 $\Delta x^T \nabla f\big|_{x_t}$ 尽可能小：
  - 需令 $\Delta x$ 取梯度 $\nabla f\big|_{x_t}$ 的反方向，即 $\Delta x = -\nabla f\big|_{x_t}$。
- **梯度下降更新规则（Update rule）**：

$$x_{t+1} = x_t - \eta \nabla f\big|_{x_t}$$

- 其中 $\eta$ 是用于控制更新步长的超参数，即**学习率**（learning rate）。

---

### Slide 11 · 随机梯度下降算法伪代码

![Slide 11：随机梯度下降算法伪代码](/assets/slides/lec04-dlframework/slide-11.jpg)

**（随机）梯度下降算法（(Stochastic) Gradient Descent Algorithm）**：

设定学习率 `eta`，按如下步骤迭代更新参数 $\theta$：

1. 初始化模型参数：$\theta \leftarrow \theta_0$。
2. `for epoch = 1 to maxEpoch or until converg:`（遍历训练轮次直至达到上限或收敛）
3. 　`for each batch in the data:`（遍历数据中的每一个批次）
4. 　　`total_g = 0`（初始化当前批次的累积梯度）
5. 　　`for each data (x, y) in data batch:`（遍历当前批次中的每条样本 $(x, y)$）
6. 　　　计算样本误差 $\text{err}(f(x; \theta) - y)$
7. 　　　计算该样本关于参数的梯度：

$$g = \frac{\partial \text{err}(\theta)}{\partial \theta}$$

8. 　　　`total_g += g`（累加梯度）
9. 　　更新参数：$\theta = \theta - \text{eta} \times \text{total\_g} / N$（其中 $N$ 为批次大小）

---

### Slide 12 · 核心挑战：如何计算任意网络中每个参数的梯度

![Slide 12：计算任意网络中每个参数的梯度](/assets/slides/lec04-dlframework/slide-12.jpg)

如何在结构任意复杂的神经网络中计算每一个参数的梯度？

- **目标**：为网络中的每一个参数 $w_i$ 计算损失函数对其的偏导数 $\dfrac{\partial l}{\partial w_i}$。
- 整个过程包含两个阶段：
  - **前向计算**（Forward computation）
  - **反向传播**（Backpropagation）

右侧再次给出 Slide 05 的前馈网络示意图（`"It is a good movie"` $\to$ `Embedding` $\to$ `Linear` $\to$ `ReLU` $\to$ `Linear` $\to$ `Avg` $\to$ `Softmax`），说明无论网络层如何堆叠组合，框架都需要统一机制完成上述两个阶段。

---

## 三、计算图与拓扑排序

### Slide 13 · 本讲议程（二）：计算图

![Slide 13：本讲议程 计算图](/assets/slides/lec04-dlframework/slide-13.jpg)

课程推进至第二部分（红色箭头指向第二项）：

- 神经网络学习算法（Learning algorithm for Neural Network）
- $\Rightarrow$ **计算图**（Computation Graph）
- 自动微分（Auto Differentiation）
- 综合实践：实现一个深度学习框架（Put Together: Implementing a Deep Learning Framework）

---

### Slide 14 · 计算图的定义与结构

![Slide 14：计算图的定义与结构](/assets/slides/lec04-dlframework/slide-14.jpg)

- 神经网络上的所有数学计算都可以用**计算图**（Computation Graph）来定义。
- **节点（Node）**：每个节点代表一个变量（输入、参数或中间结果）或一项算子操作（Operation）。
- **有向边（Directed Edge）**：连接各个节点，指明算子所需的输入值来源及数据依赖方向。

底部示例图展示了一个两层感知机配合交叉熵损失的计算图结构：

- 输入 $x_1$ 与参数 $w_1$ 经乘法算子 `*` 流入节点 $h_2$（即 $h_2 = x_1 \cdot w_1$）。
- 节点 $h_2$ 经激活算子 `relu(.)` 流入节点 $h_3$（即 $h_3 = \text{relu}(h_2)$）。
- 节点 $h_3$ 与参数 $w_2$ 经乘法算子 `*` 流入节点 $h_4$（即 $h_4 = h_3 \cdot w_2$）。
- 节点 $h_4$ 与真实标签 $y_1$ 经交叉熵损失算子 `CEloss` 流入最终输出节点 $o_5$（即 $o_5 = \text{CEloss}(h_4, y_1)$）。

---

### Slide 15 · 计算图求值示例

![Slide 15：计算图求值示例](/assets/slides/lec04-dlframework/slide-15.jpg)

以标量函数 $f = x_1 + \exp(1.5 \cdot x_1 + 2.0 \cdot x_2)$ 在 $x_1 = 3,\ x_2 = 0.5$ 处的求值为例。

左侧计算图将该表达式拆解为有向无环图（DAG）中的基本节点：

- 顶层叶节点：输入变量 $x_1$、常量 $1.5$、输入变量 $x_2$、常量 $2.0$。
- $x_3 = x_1 \times 1.5$（由 $x_1$ 与 $1.5$ 经 `*` 算子指向 $x_3$）。
- $x_4 = x_2 \times 2.0$（由 $x_2$ 与 $2.0$ 经 `*` 算子指向 $x_4$）。
- $x_5 = x_3 + x_4$（由 $x_3$ 与 $x_4$ 经 `+` 算子指向 $x_5$）。
- $x_6 = \exp(x_5)$（由 $x_5$ 经 `exp(.)` 算子指向 $x_6$）。
- $x_7 = x_1 + x_6$（由 $x_1$ 经一条跨层直连边与 $x_6$ 共同经 `+` 算子指向 $x_7$）。

右侧给出在计算图上执行求值的标准两步流程：

1. 对图中所有节点执行**拓扑排序**（Topological sorting of all nodes）。
2. 按拓扑序，依据每个节点的输入依次计算其数值。

---

### Slide 16 · 拓扑排序算法

![Slide 16：拓扑排序算法](/assets/slides/lec04-dlframework/slide-16.jpg)

左侧沿用 Slide 15 的计算图，右侧给出基于入度的迭代式拓扑排序（Kahn 算法）与求值流程：

- 将所有节点放入**未处理队列**（un-processed queue）。
- 重复执行以下操作，直至队列为空：
  - 寻找一个**没有任何来自未处理节点的入边**（即所有前驱依赖均已就绪）的节点；
    - 根据其对应的算子计算该节点的输出值；
    - 将该节点从未处理队列中移除，并加入**已处理队列**（processed queue）。

以左图为例，一种合法的拓扑求值序列为：$x_1,\ 1.5,\ x_2,\ 2.0 \to x_3,\ x_4 \to x_5 \to x_6 \to x_7$。

---

## 四、自动微分、向量雅可比积与工程实现

### Slide 17 · 本讲议程（三）：自动微分

![Slide 17：本讲议程 自动微分](/assets/slides/lec04-dlframework/slide-17.jpg)

课程推进至第三部分（红色箭头指向第三项）：

- 神经网络学习算法（Learning algorithm for Neural Network）
- 计算图（Computation Graph）
- $\Rightarrow$ **自动微分**（Auto Differentiation）
- 综合实践：实现一个深度学习框架（Put Together: Implementing a Deep Learning Framework）

---

### Slide 18 · 梯度计算与链式法则

![Slide 18：梯度计算与链式法则](/assets/slides/lec04-dlframework/slide-18.jpg)

- 训练神经网络需要计算损失函数关于各个参数的梯度。
- 模型参数同样属于变量，在计算图中统一表示为节点。
- **链式法则（Chain rule）直接导出反向传播（Backpropagation）**：

$$\frac{dy(z)}{dx} = \frac{dy(z)}{dz} \cdot \frac{dz}{dx}$$

---

### Slide 19 · 反向求导示例：符号与计算图设定

![Slide 19：反向求导示例 符号与计算图设定](/assets/slides/lec04-dlframework/slide-19.jpg)

继续以 $y = x_1 + \exp(1.5 \cdot x_1 + 2.0 \cdot x_2)$（其中 $x_1 = 3,\ x_2 = 0.5$）为例，演示如何计算各节点偏导数 $\dfrac{\partial y}{\partial x_i}$。

- **伴随变量（Adjoint）定义**：

$$\overline{x_i} = \frac{\partial y}{\partial x_i}$$

- 左侧计算图将先前的常量节点显式记为参数节点 $w_1 = 1.5$ 与 $w_2 = 2.0$，其余拓扑完全一致：$x_3 = w_1 x_1$，$x_4 = w_2 x_2$，$x_5 = x_3 + x_4$，$x_6 = \exp(x_5)$，$x_7 = x_1 + x_6$（输出 $y = x_7$）。

---

### Slide 20 · 反向求导示例：逐节点推导伴随梯度

![Slide 20：反向求导示例 逐节点推导伴随梯度](/assets/slides/lec04-dlframework/slide-20.jpg)

在 Slide 19 的计算图上，从输出节点 $x_7$ 沿逆拓扑序自底向上逐一应用链式法则：

$$\begin{aligned}
\overline{x_7} &= 1 \\
\overline{x_6} &= 1 \\
\overline{x_5} &= \frac{\partial y}{\partial x_6} \cdot \frac{\partial x_6}{\partial x_5} = \overline{x_6} \cdot \exp(x_5) \\
\overline{x_4} &= \frac{\partial y}{\partial x_5} \cdot \frac{\partial x_5}{\partial x_4} = \overline{x_5} \\
\overline{x_3} &= \frac{\partial y}{\partial x_5} \cdot \frac{\partial x_5}{\partial x_3} = \overline{x_5} \\
\overline{w_2} &= \frac{\partial y}{\partial x_4} \cdot \frac{\partial x_4}{\partial w_2} = \overline{x_4} \cdot x_2
\end{aligned}$$

观察可见：计算 $\overline{x_5}$ 需复用前向值 $x_5$，计算 $\overline{w_2}$ 需复用前向值 $x_2$；但对于拥有两条出边的节点 $x_1$（同时指向 $x_3$ 和 $x_7$），需要下一页的多分支梯度累加规则。

---

### Slide 21 · 多出边节点的梯度累加规则

![Slide 21：多出边节点的梯度累加规则](/assets/slides/lec04-dlframework/slide-21.jpg)

**具有多条出边的节点（Node with multiple outgoing edges）**：

左侧图结构展示节点 $x$ 同时拥有两条出边，分别指向节点 $y$ 与节点 $z$，随后 $y$ 和 $z$ 各自向下游汇入最终输出。

依据多元微积分全微分链式法则，$x$ 的伴随梯度等于其所有下游后继分支回传梯度之和：

$$\overline{x} = \overline{y} \cdot \frac{\partial y}{\partial x} + \overline{z} \cdot \frac{\partial z}{\partial x}$$

在前一页示例中，这意味着 $\overline{x_1} = \overline{x_7} \cdot 1 + \overline{x_3} \cdot w_1$。

---

### Slide 22 · 向量的偏导数与雅可比矩阵

![Slide 22：向量的偏导数与雅可比矩阵](/assets/slides/lec04-dlframework/slide-22.jpg)

当计算图中的节点从标量推广为向量时，向量函数 $y(x)$ 对向量 $x$ 的一阶偏导数组成**雅可比矩阵**（Jacobian）：

$$J = \frac{\partial y}{\partial x} = \begin{pmatrix} \dfrac{\partial y_1}{\partial x_1} & \dfrac{\partial y_1}{\partial x_2} \\ \dfrac{\partial y_2}{\partial x_1} & \dfrac{\partial y_2}{\partial x_2} \end{pmatrix}$$

矩阵行列索引约定（分子布局，Numerator Layout）：

- **行（row）**：固定输出分量 $y$ 的下标，遍历输入分量 $x$ 的下标。
- **列（col）**：固定输入分量 $x$ 的下标，遍历输出分量 $y$ 的下标。

---

### Slide 23 · 向量雅可比积（VJP）

![Slide 23：向量雅可比积](/assets/slides/lec04-dlframework/slide-23.jpg)

延续雅可比矩阵定义：

$$J = \frac{\partial y}{\partial x} = \begin{pmatrix} \dfrac{\partial y_1}{\partial x_1} & \dfrac{\partial y_1}{\partial x_2} \\ \dfrac{\partial y_2}{\partial x_1} & \dfrac{\partial y_2}{\partial x_2} \end{pmatrix}$$

- 在反向传播中，每个向量节点（设最终标量损失为 $L$，伴随向量 $\overline{y} = \frac{\partial L}{\partial y}$、$\overline{x} = \frac{\partial L}{\partial x}$）的梯度通过**向量雅可比积**（Vector-Jacobian Product, VJP）计算：

$$\overline{x} = J^T \overline{y}$$

工程上无需显式物化庞大的完整雅可比矩阵 $J$，只需为每个基础算子直接实现映射 $\overline{y} \mapsto J^T \overline{y}$ 的 VJP 函数，即可在极低显存和计算复杂度下完成反向求导。

---

### Slide 24 · 线性变换的 VJP 示例

![Slide 24：线性变换的 VJP 示例](/assets/slides/lec04-dlframework/slide-24.jpg)

以最常见的矩阵-向量线性变换为例：

- 前向运算：

$$y = Wx$$

- 因其雅可比矩阵为 $J = \dfrac{\partial y}{\partial x} = W$，代入 $\overline{x} = J^T \overline{y}$ 即得关于输入 $x$ 的反向梯度：

$$\overline{x} = W^T \overline{y}$$

---

### Slide 25 · 自动微分的核心思想

![Slide 25：自动微分的核心思想](/assets/slides/lec04-dlframework/slide-25.jpg)

- 与其针对每条数据样本按反向路径手工逐一推导并显式计算导数，
- **自动微分（Auto Differentiation）** 的做法是：**为计算图中的每一个节点构造一张专门用于梯度计算的反向计算图**。
- 这张构造出的梯度计算图与具体数值解耦，可通用于**任意输入数据**（以及任意最终输出或损失函数）。

---

### Slide 26 · 自动微分图构造示例：前向计算图准备

![Slide 26：自动微分图构造示例 前向计算图准备](/assets/slides/lec04-dlframework/slide-26.jpg)

本页为构造自动微分反向图的前置铺垫，再次给出函数 $y = x_1 + \exp(1.5 \cdot x_1 + 2.0 \cdot x_2)$（$x_1 = 3,\ x_2 = 0.5$）的前向计算图，以及求导目标 $\dfrac{\partial y}{\partial x_i}$ 与伴随符号定义 $\overline{x_i} = \dfrac{\partial y}{\partial x_i}$。左侧保留完整前向 DAG，右侧留白以便在下一页展开对应的橙色反向自动微分图。

---

### Slide 27 · 自动微分图构造示例：完整前向与反向计算图

![Slide 27：自动微分图构造示例 完整前向与反向计算图](/assets/slides/lec04-dlframework/slide-27.jpg)

本页完整展示了将反向传播显式构建为**扩展计算图**（左侧黑色为前向计算图，右侧橙色为伴随梯度计算图）的结果，图中每一条橙色有向边都对应一项基础算子或跨图激活值引用：

- **起点初始化**：底部节点 $\overline{x_7} = 1$。
- **反传至 $\overline{x_6}$**：经恒等算子 `id` 得到 $\overline{x_6} = \overline{x_7}$。
- **反传至 $\overline{x_5}$**：前向节点 $x_5$ 经跨图边与 `exp(.)` 算子计算局部导数节点 $\overline{x_{5\to 6}} = \exp(x_5)$，再与 $\overline{x_6}$ 经乘法算子 `*` 汇入 $\overline{x_5}$。
- **反传至 $\overline{x_3}$ 与 $\overline{x_4}$**：加法节点 $x_5 = x_3 + x_4$ 的局部导数均为 1，故 $\overline{x_5}$ 分别经两个恒等算子 `id` 直接分流至 $\overline{x_3}$ 和 $\overline{x_4}$。
- **反传至 $\overline{w_2}$ 与 $\overline{x_2}$**：前向节点 $x_2$ 通过顶部跨图橙边与 $\overline{x_4}$ 相乘（`*`）得到 $\overline{w_2}$；前向节点 $w_2$ 通过顶部跨图橙边与 $\overline{x_4}$ 相乘（`*`）得到 $\overline{x_2}$。
- **反传至 $\overline{w_1}$ 与 $\overline{x_{1\to 3}}$**：前向节点 $x_1$ 通过顶部跨图橙边与 $\overline{x_3}$ 相乘（`*`）得到 $\overline{w_1}$；前向节点 $w_1$ 通过中部跨图橙边与 $\overline{x_3}$ 相乘（`*`）得到中间梯度节点 $\overline{x_{1\to 3}}$。
- **多路径汇聚至 $\overline{x_1}$**：来自直接跳跃路径的 $\overline{x_7}$ 与来自乘法路径的 $\overline{x_{1\to 3}}$ 经加法算子 `+` 合并，输出最终梯度 $\overline{x_1}$。

---

### Slide 28 · 反向传播的代码实现（HW2 关键）

![Slide 28：反向传播的代码实现](/assets/slides/lec04-dlframework/slide-28.jpg)

本页给出类似 HIPS Autograd 风格的反向传播核心实现（明确标注为 [HW2](../hw2-minitorch/) 的关键参考）：

```python
def backward_pass(g, end_node):
    """Backpropagation.

    Traverse computation graph backwards in topological order from the end node.
    For each node, compute local gradient contribution and accumulate.
    """
    outgrads = {end_node: g}
    for node in toposort(end_node):
        outgrad = outgrads.pop(node)
        fun, value, args, kwargs, argnums = node.recipe
        for argnum, parent in zip(argnums, node.parents):
            # Lookup vector-Jacobian product (gradient) function for this
            # function/argument.
            vjp = primitive_vjps[fun][argnum]

            # Compute vector-Jacobian product (gradient) contribution due to
            # parent node's use in this function.
            parent_grad = vjp(outgrad, value, *args, **kwargs)

            # Save vector-Jacobian product (gradient) for upstream nodes.
            # Sum contributions with all others also using parent's output.
            outgrads[parent] = add_outgrads(outgrads.get(parent), parent_grad)
    return outgrad


def add_outgrads(prev_g, g):
    """Add gradient contributions together."""
    if prev_g is None:
        return g
    return prev_g + g
```

**代码机制解析**：

- `outgrads` 字典以节点为键保存其上游累积梯度，初始填入终节点 `end_node` 的初始梯度 `g`（通常为 1）。
- `toposort(end_node)` 从输出节点出发生成逆拓扑序；每次弹出当前节点的 `outgrad`，解包该节点在前向追踪时记录的配方 `node.recipe`（算子函数 `fun`、输出值 `value`、位置参数 `args`、关键字参数 `kwargs` 及求导参数索引 `argnums`）。
- 遍历该节点的每个父节点 `parent`，从全局注册表 `primitive_vjps[fun][argnum]` 查表获取对应 VJP 函数，计算该父节点的局部梯度贡献 `parent_grad`，并通过 `add_outgrads` 累加进 `outgrads[parent]`，自然处理多出边分支的梯度求和。

---

### Slide 29 · 构造自动微分图：`make_vjp` 与 `grad`

![Slide 29：构造自动微分图 make_vjp 与 grad](/assets/slides/lec04-dlframework/slide-29.jpg)

本页展示了如何基于前向追踪（`trace`）与 `backward_pass` 封装出通用的 VJP 构造器 `make_vjp` 和高阶函数变换 `grad`：

```python
def make_vjp(fun, x):
    """Make function for vector-Jacobian product.

    Args:
      fun: single-arg function. Jacobian derived from this.
      x: ndarray. Point to differentiate about.

    Returns:
      vjp: single-arg function. vector -> vector-Jacobian[fun, x] product.
      end_value: end_value = fun(start_node)
    """
    start_node = Node.new_root()
    end_value, end_node = trace(start_node, fun, x)
    if end_node is None:
        def vjp(g): return np.zeros_like(x)
    else:
        def vjp(g): return backward_pass(g, end_node)
    return vjp, end_value


def grad(fun, argnum=0):
    """Constructs gradient function.

    Given a function fun(x), returns a function fun'(x) that returns the
    gradient of fun(x) wrt x.

    Args:
      fun: single-argument function. ndarray -> ndarray.
      argnum: integer. Index of argument to take derivative wrt.

    Returns:
      gradfun: function that takes same args as fun(), but returns the gradient
        wrt to fun()'s argnum-th argument.
    """
    def gradfun(*args, **kwargs):
        # Replace args[argnum] with x. Define a single-argument function to
        # compute derivative wrt.
        unary_fun = lambda x: fun(*subval(args, argnum, x), **kwargs)

        # Construct vector-Jacobian product
        vjp, ans = make_vjp(unary_fun, args[argnum])
        return vjp(np.ones_like(ans))
    return gradfun
```

**代码机制解析**：

- `make_vjp(fun, x)` 创建计算图根节点 `start_node`，调用 `trace` 跟踪 `fun(x)` 的执行并记录前向计算图，返回前向结果 `end_value` 与闭包函数 `vjp(g)`。若输出与输入无关（`end_node is None`），直接返回全零张量；否则在调用 `vjp(g)` 时执行 `backward_pass(g, end_node)`。
- `grad(fun, argnum=0)` 将多参函数固定其余参数、转化为关于第 `argnum` 个参数的一元函数 `unary_fun`，构造其 VJP 后传入全 1 种子梯度 `np.ones_like(ans)`，即可返回 `fun` 关于该参数的完整梯度函数 `gradfun`。

---

### Slide 30 · 使用 AutoGrad 训练神经网络

![Slide 30：使用 AutoGrad 训练神经网络](/assets/slides/lec04-dlframework/slide-30.jpg)

本页以完整分类神经网络为例，演示用户如何用一行 `grad(objective)` 直接获得整个模型的梯度函数：

```python
# Define training objective
def objective(params, iter):
    idx = batch_indices(iter)
    return -log_posterior(params, train_images[idx], train_labels[idx], L2_reg)

# Get gradient of objective using autograd.
objective_grad = grad(objective)

def neural_net_predict(params, inputs):
    """Implements a deep neural network for classification.
       params is a list of (weights, bias) tuples.
       inputs is an (N x D) matrix.
       returns normalized class log-probabilities."""
    for W, b in params:
        outputs = np.dot(inputs, W) + b
        inputs = np.tanh(outputs)
    return outputs - logsumexp(outputs, axis=1, keepdims=True)

def log_posterior(params, inputs, targets, L2_reg):
    log_prior = -L2_reg * l2_norm(params)
    log_lik = np.sum(neural_net_predict(params, inputs) * targets)
    return log_prior + log_lik
```

**代码要点**：

- `neural_net_predict` 接收 `(W, b)` 元组列表 `params` 与形状为 $N \times D$ 的输入矩阵 `inputs`，逐层执行线性变换与 `tanh` 激活，最终通过 `outputs - logsumexp(...)` 输出归一化对数类别概率。
- `log_posterior` 合并高斯先验对应的 $L_2$ 正则项 `log_prior` 与对数似然项 `log_lik`；训练目标 `objective` 取其负值。
- 调用 `grad(objective)` 默认对第 0 个参数 `params` 自动求导，用户完全无需手写任何反向传播公式。

---

### Slide 31 · 梯度正确性校验：有限差分法

![Slide 31：梯度正确性校验 有限差分法](/assets/slides/lec04-dlframework/slide-31.jpg)

- 使用**中心有限差分**（Finite Differences）校验自动微分算子实现的梯度是否正确：

$$\frac{\partial f(x_1, x_2)}{\partial x_1} \approx \frac{f(x_1 + h, x_2) - f(x_1 - h, x_2)}{2h}$$

- **高度注意数值精度（Care the precision!）**：
  - 使用**双精度浮点数**（`fp64`），避免单精度舍入误差掩盖梯度错误。
  - 选取极小扰动步长，例如 $h = 0.000001$（即 $10^{-6}$）。
  - 对每个待测变量分量，沿计算图执行两次前向传播（分别输入 $+h$ 与 $-h$）求得数值差分，再与解析/自动微分梯度比对。

---

### Slide 32 · 课堂测验：计算图求导练习

![Slide 32：课堂测验 计算图求导练习](/assets/slides/lec04-dlframework/slide-32.jpg)

本页给出一道课堂测验（Quiz），左侧计算图展示了一个由基本算子构成的标量函数：

- 顶层叶节点：输入 $x_1$ 与参数 $w$。
- $x_2 = x_1 \cdot w$（算子 `*`）。
- $x_3 = -x_2$（算子 `-`，取相反数）。
- $x_4 = \exp(x_3)$（算子 `exp(.)`）。
- 常量叶节点：$x_5 = 1$。
- $x_6 = x_5 + x_4 = 1 + \exp(-w x_1)$（算子 `+`）。
- $x_7 = 1 / x_6 = \dfrac{1}{1 + \exp(-w x_1)} = \sigma(w x_1)$（算子 `1/x`，即 Sigmoid 函数）。

**测验要求**：仿照 Slide 20 与 Slide 27 的方法，从 $\overline{x_7} = 1$ 沿逆拓扑序构造该图的反向伴随计算图，并逐节点求解 $\overline{x_6}, \overline{x_4}, \overline{x_3}, \overline{x_2}, \overline{w}, \overline{x_1}$（最终可化简验证 $\overline{w} = x_7(1 - x_7) x_1$ 与 $\overline{x_1} = x_7(1 - x_7) w$）。

---

## 五、深度学习框架架构设计与 Mini-TensorFlow 实现

### Slide 33 · 本讲议程（四）：实现一个深度学习框架

![Slide 33：本讲议程 实现一个深度学习框架](/assets/slides/lec04-dlframework/slide-33.jpg)

课程推进至第四部分（红色箭头指向第四项）：

- 神经网络学习算法（Learning algorithm for Neural Network）
- 计算图（Computation Graph）
- 自动微分（Auto Differentiation）
- $\Rightarrow$ **综合实践：实现一个深度学习框架**（Put Together: Implementing a Deep Learning Framework）

---

### Slide 34 · 深度学习框架（含 LLM）的三大设计目标

![Slide 34：深度学习框架的设计目标](/assets/slides/lec04-dlframework/slide-34.jpg)

现代深度学习与大语言模型框架（Deep Learning Frameworks, also for LLMs）需同时满足三项核心目标：

- **强表达能力（Expressive）**：能够灵活描述任意神经网络架构。
  - 支持未来扩展自定义算子与网络层（custom operators/layers）。
- **高开发效率（Productive for ML engineers）**：大幅降低算法工程师的研发门槛。
  - 隐藏底层硬件细节（无需手写 CUDA 核函数）。
  - 内置自动微分（无需手工推导并编写梯度计算代码）。
- **大规模训练与推理的高效性（Efficient in large-scale training and inference）**：
  - 自动随数据规模与模型规模进行扩展（scale to data and model size）。
  - 自动利用底层硬件加速（GPU/TPU 等）。

---

### Slide 35 · 主流框架横向对比：PyTorch、TensorFlow、JAX 与 NumPy

![Slide 35：主流框架横向对比](/assets/slides/lec04-dlframework/slide-35.jpg)

本页以对照表总结四大科学计算与深度学习框架的核心特征：

| 对比维度（Aspect） | PyTorch | TensorFlow | JAX | NumPy |
| :--- | :--- | :--- | :--- | :--- |
| **主要用途（Primary Use）** | 深度学习（Deep learning） | 深度学习（Deep learning） | 数值计算与机器学习计算（numerical and ML computing） | 数值计算（numerical computing） |
| **编程范式（Programming Paradigm）** | 动态图 / 即时执行（Dynamic, eager execution） | 静态图模式，亦支持即时执行（Static Graph mode, or Eager） | 函数式变换（Functional transformations） | 过程式编程（Procedural） |
| **自动微分（Autograd）** | 动态计算图（dynamic comp graph） | 静态计算图（static comp graph） | 基于函数式变换 `grad`/`jit`（Functional-based with grad/jit） | 不支持（Not available） |
| **硬件支持（Hardware Support）** | CPU, GPU, TPU | CPU, GPU, TPU | CPU, GPU, TPU | 仅支持 CPU（CPU only） |
| **易用性（Ease of Use）** | 符合 Python 习惯（Pythonic） | 存在一定学习曲线（a bit learning curve） | 符合 Python 习惯且偏向函数式（Pythonic and functional） | 极易上手，原生 Python 风格（Very easy, native python） |
| **生态工具（Ecosystem）** | PyTorch Lightning, TorchVision | TensorBoard, TensorFlow Extended | 与 NumPy 深度集成（integrates with NumPy） | 无（NA） |
| **并行能力（Parallelism）** | 通过 `DataParallel` 或 `DDP` 支持多 GPU | 通过 `tf.distribute` 支持多 GPU/TPU | 通过 `pmap` 支持多 GPU/TPU | 无内置并行（No parallelism） |

---

### Slide 36 · 深度学习框架设计原则

![Slide 36：深度学习框架设计原则](/assets/slides/lec04-dlframework/slide-36.jpg)

- **由基础原语算子构成的数据流图（Dataflow graphs / computation graph of primitive operators）**。
- **延迟执行（Deferred execution），严格划分为两个阶段**：
  1. **定义阶段**：编写符号化程序，即构造包含占位符（placeholders）的符号数据流图，本质上是在内存中构建计算图拓扑结构。
  2. **执行阶段**：对计算图进行优化，并在可用硬件设备集合上实际调度执行优化后的程序。

---

### Slide 37 · 框架核心组件（以 TensorFlow 为蓝本）

![Slide 37：框架核心组件](/assets/slides/lec04-dlframework/slide-37.jpg)

遵循 TensorFlow 的经典设计，一个最小完备框架包含两大核心抽象：

- **计算图（Computation Graph）**，由四类节点组成：
  - **Placeholder（占位符）**：用于承接外部输入数据（以张量/多维数组形式传入）。
  - **Variable（变量）**：用于存储可训练的神经网络参数。
  - **Constant（常量）**：存储静态不变的数据。
  - **Operation（算子）**：执行神经网络各层的数学运算，其输入可以是上述任意节点，计算结果保存在输出中。
    - 每个算子节点必须同时定义 `forward`（前向计算）和 `backward`（反向求导）两个方法。
- **会话（Session）**：图的运行与执行环境。
  - 通过对图节点进行**拓扑排序**来驱动整个计算图的求值执行。

---

### Slide 38 · 张量表示：一切数据皆为 Tensor

![Slide 38：张量表示](/assets/slides/lec04-dlframework/slide-38.jpg)

- **张量（Tensor）** 是多维数组（multi-dimensional array），是对向量（一维）和矩阵（二维）的高维推广。

TensorFlow 示例：

```python
tf.constant([[1, 2], [3, 4]])
# 是一个元素类型为 int32 的 2x2 张量
```

张量对象打印形态示例：

```text
tf.Tensor([[2 3] [4 5]], shape=(2, 2), dtype=int32)
```

PyTorch 示例：

```python
torch.tensor([[1., 2.], [3., 4.]])
```

---

### Slide 39 · TensorFlow 计算图构建示例

![Slide 39：TensorFlow 计算图构建示例](/assets/slides/lec04-dlframework/slide-39.jpg)

以单层感知机前向公式 $h = \text{ReLU}(Wx + b)$ 为例（代码中采用行向量右乘形式 `tf.matmul(x, W) + b`）：

```python
import tensorflow as tf

b = tf.Variable(tf.zeros((100,)))
W = tf.Variable(tf.random_uniform((784, 100), -1, 1))
x = tf.placeholder(tf.float32, (1, 784))
h = tf.nn.relu(tf.matmul(x, W) + b)
```

右侧数据流图清晰呈现了节点配色与连接关系：

- 浅蓝圆形节点表示变量 `b` 与 `W`；浅绿圆形节点表示输入占位符 `x`；浅紫圆角矩形表示算子节点 `MatMul`、`Add` 与 `ReLU`。
- 数据流向：`W` 与 `x` 输入 `MatMul` $\to$ `MatMul` 输出与 `b` 输入 `Add` $\to$ `Add` 输出进入 `ReLU`。

---

### Slide 40 · 占位符节点 Placeholder（TensorFlow v1）

![Slide 40：占位符节点 Placeholder](/assets/slides/lec04-dlframework/slide-40.jpg)

针对 $h = \text{ReLU}(Wx + b)$ 中的输入节点（右侧图高亮标出绿色圆形节点 `x`，其余节点置灰）：

```python
x = tf.placeholder(tf.float32, (1, 784))
```

- 用于表示外部输入特征、训练标签（Inputs, Labels, ...）等运行时传入数据。
- 其具体数值在**图执行阶段**（execution time）通过外部馈送注入。
- 注：在 TensorFlow v2 的默认 Eager 模式下，已无需显式定义 `Placeholder`。

---

### Slide 41 · 变量节点 Variable

![Slide 41：变量节点 Variable](/assets/slides/lec04-dlframework/slide-41.jpg)

针对 $h = \text{ReLU}(Wx + b)$ 中的参数节点（右侧图高亮标出蓝色圆形节点 `b` 和 `W`，其余节点置灰）：

```python
b = tf.Variable(tf.zeros((100,)))
tf.Variable(initial_value=None, trainable=None, name=None)
```

- **变量（Variables）** 是**有状态节点**（stateful nodes），每次执行时输出其当前存储的数值。
- 变量的状态在计算图的**多次执行之间保持持久化**（retained across multiple executions of a graph）。
- 在深度学习中，变量节点主要用来存放模型的可学习参数（权重与偏置）。

---

### Slide 42 · 算子节点 Operation

![Slide 42：算子节点 Operation](/assets/slides/lec04-dlframework/slide-42.jpg)

针对 $h = \text{ReLU}(Wx + b)$ 中的运算节点（右侧图高亮标出紫色矩形节点 `MatMul`、`Add` 和 `ReLU`，叶节点置灰）：

**TensorFlow 对应算子**：

- `tf.linalg.matmul(a, b)`：执行两个矩阵的乘法。
- `tf.math.add(a, b)`：执行逐元素加法（Add elementwise）。
- `tf.nn.relu(a)`：执行逐元素线性整流激活函数：

$$\text{ReLU}(x) = \begin{cases} 0, & x \le 0 \\ x, & x > 0 \end{cases}$$

**PyTorch 对应算子**：

- `torch.matmul(a, b)`
- `torch.add(a, b)`
- `torch.nn.ReLU(a)`

---

### Slide 43 · 实现算子节点

![Slide 43：实现算子节点](/assets/slides/lec04-dlframework/slide-43.jpg)

- 实现一个自定义算子节点，核心是声明其**输入节点列表**（`input_nodes`）以及对应的 **`forward` / `backward` 函数**。

以加法算子 `AddOperation` 为例：

```python
class AddOperation(Operation):
    # define Add operation a+b
    def __init__(self, a, b):
        # a, b are input nodes.
        super().__init__([a, b])

    def forward(self, a, b): # calculating the result of op
        return a + b

    def backward(self, upstream_grad):
        ...
```

---

### Slide 44 · 将损失函数定义为图节点

![Slide 44：将损失函数定义为图节点](/assets/slides/lec04-dlframework/slide-44.jpg)

- 使用 `placeholder` 表示样本的真实标签（labels）。
- 基于真实标签节点 `label` 与网络输出预测节点 `prediction` 构造损失函数节点：

```python
prediction = tf.nn.softmax(...) # Output of neural network
label = tf.placeholder(tf.float32, [100, 10])

cross_entropy = -tf.reduce_sum(label * tf.log(prediction), axis=1)
```

---

### Slide 45 · 优化器与图内梯度计算

![Slide 45：优化器与图内梯度计算](/assets/slides/lec04-dlframework/slide-45.jpg)

```python
train_step = tf.train.GradientDescentOptimizer(0.5).minimize(cross_entropy)
```

- `tf.train.GradientDescentOptimizer` 是一个优化器（Optimizer）对象。
- 调用 `tf.train.GradientDescentOptimizer(lr).minimize(cross_entropy)` 会直接向计算图中**追加优化更新算子**（optimization operation）。
- TensorFlow 计算图中的每个前向节点都关联有对应的梯度算子（attached gradient operations）。
- 损失函数关于所有可训练参数的梯度，由前文介绍的**自动微分**（Auto Differentiation）机制自动在图中构建并计算完成。

---

### Slide 46 · 会话执行环境 Session

![Slide 46：会话执行环境 Session](/assets/slides/lec04-dlframework/slide-46.jpg)

- 在 TensorFlow v1 中，需要通过 **Session（会话）** 来部署并运行构建好的计算图：Session 是计算图到特定执行上下文（execution context，例如 CPU 或 GPU）的绑定抽象。

```python
with tf.Session() as s:
    ...
    s.run()
```

右侧示意图展示左侧封装好的计算图（`W`、`x`、`b`、`MatMul`、`Add`、`ReLU`）通过 Session 抽象分别绑定并调度至右侧的 **CPU** 或 **GPU** 执行设备。

---

### Slide 47 · TensorFlow v1 两阶段执行完整代码示例

![Slide 47：TensorFlow v1 两阶段执行完整代码示例](/assets/slides/lec04-dlframework/slide-47.jpg)

本页通过一段完整的 TensorFlow v1 代码清晰演示延迟执行的两个阶段——先建图、后执行：

```python
import tensorflow as tf

with tf.Session() as sess:
    # Phase 1: constructing the graph
    a = tf.constant(15, name="a")
    b = tf.constant(5, name="b")
    prod = tf.multiply(a, b, name="Multiply")
    sum = tf.add(a, b, name="Add")
    res = tf.divide(prod, sum, name="Divide")

    # Phase 2: running the session
    out = sess.run(res)
    print(out)
```

- **Phase 1（构图阶段）**：创建常量 `a = 15`、`b = 5` 及乘法、加法、除法三个算子节点，此时尚未执行任何实际数值计算。
- **Phase 2（执行阶段）**：调用 `sess.run(res)` 触发拓扑求值，计算 $(15 \times 5) / (15 + 5) = 75 / 20 = 3.75$ 并打印输出。

---

### Slide 48 · 递归实现拓扑排序

![Slide 48：递归实现拓扑排序](/assets/slides/lec04-dlframework/slide-48.jpg)

给出在简易框架中实现后序深度优先（DFS）拓扑排序的编程思路：

- 针对每一个 `Operation` 节点（通过 Python 的 `isinstance` 检查节点类型）：
  - 递归查找其所有入边依赖节点（`input_nodes`），**优先访问所有输入节点**，再将当前节点追加到已访问节点列表（`visited`）中。

该递归后序遍历天然保证：任何算子在列表中的位置必然晚于它的全部输入节点，直接形成合法的前向执行序。

---

### Slide 49 · 实现执行会话 Session

![Slide 49：实现执行会话 Session](/assets/slides/lec04-dlframework/slide-49.jpg)

给出 `Session.run(operation, feed_dict)` 的完整实现逻辑：

- 从目标最终算子节点出发，对计算图执行**拓扑排序**。
- 通过字典 `feed_dict` 注入外部输入数据，该字典将每个 `Placeholder` 节点映射到实际的数值数组。
- 按拓扑序依次计算每个节点的值：
  - 若节点为 **Placeholder**：直接从 `feed_dict` 中读取对应数值；
  - 若节点为 **Variable** 或 **Constant**：直接使用节点自身保存的值（`node.value`）；
  - 若节点为 **Operation**：取出该节点各 `input_nodes` 的已算输出值，调用其 `forward` 方法计算并缓存当前节点输出。

---

### Slide 50 · 代码实践：实现 Mini-TensorFlow 计算图

![Slide 50：代码实践 实现 Mini-TensorFlow 计算图](/assets/slides/lec04-dlframework/slide-50.jpg)

课上编程练习（Code Practice: Implement Computation Graph）仓库与 Notebook 链接：

- 项目目录：<https://github.com/llmsystem/llmsys_code_examples/tree/main/mini_tensorflow>
- 请按指引补全练习 Notebook 中的代码：<https://github.com/llmsystem/llmsys_code_examples/blob/main/mini_tensorflow/mini_tensorflow.ipynb>
- 完整参考实现：<https://github.com/llmsystem/llmsys_code_examples/blob/main/mini_tensorflow/mini_tensorflow_full.ipynb>

---

## 六、课程总结、延伸阅读与课堂测验

### Slide 51 · 本讲核心要点总结

![Slide 51：本讲核心要点总结](/assets/slides/lec04-dlframework/slide-51.jpg)

- **神经网络参数学习**本质上依赖损失函数关于参数的**梯度计算**。
- **计算图（Computation Graph）**：
  - 执行前向计算的核心机制是沿有向无环图（DAG）执行**拓扑遍历**（topological traversal）。
- **自动微分（Auto Differentiation）**：
  - 核心机制是构造用于梯度计算的**反向计算图**（backward computation graph）。
- **系统整合：深度学习框架（Deep Learning Framework）的两大阶段**：
  1. **定义程序**：使用 Placeholder、Variable 与 Operation 节点构建符号计算图。
  2. **执行程序**：在一组可用硬件设备上执行（经优化的）计算图。

---

### Slide 52 · 延伸阅读

![Slide 52：延伸阅读](/assets/slides/lec04-dlframework/slide-52.jpg)

推荐深入阅读的自动微分与深度学习系统经典文献：

- **自动微分综述**（Auto Diff survey）：Baydin et al., *Automatic Differentiation in Machine Learning: a Survey*, <https://arxiv.org/abs/1502.05767>
- **可微编程专著**：*The Elements of Differentiable Programming* (Book), <https://arxiv.org/abs/2403.14606>
- **TensorFlow 系统论文**：Abadi et al., *TensorFlow: A System for Large-Scale Machine Learning*, OSDI 2016.

---

### Slide 53 · 下节课前预习文献

![Slide 53：下节课前预习文献](/assets/slides/lec04-dlframework/slide-53.jpg)

下一讲 [Lecture 05（LLM 架构与预训练）](../lec05-llm-architecture/) 课前必读论文：

- *Attention Is All You Need*. Vaswani et al., NeurIPS 2017.
- *DeepSeek-V2*. 2024.
- *GPT-3* (*Language Models are Few-Shot Learners*). 2020.

---

### Slide 54 · 课堂测验

![Slide 54：课堂测验](/assets/slides/lec04-dlframework/slide-54.jpg)

**Quiz（课堂测验）**：本页为课程结束后的随堂测验提示页，用于巩固本讲关于计算图拓扑排序、反向模式自动微分与 VJP 梯度计算的掌握情况。
