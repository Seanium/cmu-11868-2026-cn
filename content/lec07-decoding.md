## 一、课程导览与前置回顾

### Slide 01 · 大语言模型解码

![Slide 01：大语言模型解码](/assets/slides/lec07-decoding/slide-01.jpg)

**大语言模型解码**（LLM Decoding）

- 主讲人：Lei Li（李磊）
- 所属机构：卡内基梅隆大学计算机科学学院（Carnegie Mellon University, School of Computer Science）语言技术研究所（Language Technologies Institute, LTI）
- 课程标识：LLM Systems（大语言模型系统，CMU 11-868）

---

### Slide 02 · 上节回顾：分词系统

![Slide 02：上节回顾 分词系统](/assets/slides/lec07-decoding/slide-02.jpg)

回顾上一讲 [Lecture 06（分词与词嵌入）](../lec06-tokenization/) 的五项核心主题（Recap about Tokenization）：

- **子词分词：字节对编码（Subword tokenization: Byte-Pair-Encoding, BPE）**
  - 通过迭代合并出现频次最高的相邻词元对（iteratively merging most frequent pairs of tokens）构建词表。
- **信息论最优词表（Information-theoretic vocabulary, VOLT）**
  - 通过求解带熵约束的最优传输问题（solving entropy constrained optimal transport problem）寻找最优词表规模与切分方案。
- **基于正则表达式的预分词（Pre-tokenization through regex）**
- **数值与数字处理（Number treatment）**
- **词表共享对多语言性能的影响（Vocab sharing impact multilingual performance）**
  - 如何解决处于停滞象限（stagnant quadrant）的语言的性能瓶颈。

---

### Slide 03 · 本讲议程总览

![Slide 03：本讲议程总览](/assets/slides/lec07-decoding/slide-03.jpg)

本讲内容按四个核心模块递进展开（Outline）：

- **序列解码概览**（Sequence Decoding overview）
- **束搜索算法**（Beam search algorithm）
- **加速生成：投机解码**（Accelerating Generation: Speculative Decoding）
- **进阶优化：EAGLE 投机解码**（Further Improvement: EAGLE speculative decoding）

---

## 二、序列解码概览与采样方法

### Slide 04 · 序列解码问题定义

![Slide 04：序列解码问题定义](/assets/slides/lec07-decoding/slide-04.jpg)

序列解码（Sequence Decoding）的核心优化目标是在给定输入 $x$ 时，寻找条件概率最大的输出序列 $y$：

$$\operatorname*{argmax}_{y} P(y \mid x) = f_{\theta}(x, y)$$

- **朴素解法**：对所有可能序列执行穷举搜索（exhaustive search over all sequences）
  - 计算代价极其高昂，时间复杂度为 $O(V^N)$（其中 $V$ 为词表大小，$N$ 为输出序列长度）。
- **贪心（最大化）解码**（Greedy / max decoding）
- **随机采样**（Sampling）
- **束搜索**（Beam search）
  - 本质上是一种**近似动态规划**（approximate dynamic programming）算法。

---

### Slide 05 · 自回归 Transformer 解码器与贪心解码流程

![Slide 05：自回归 Transformer 解码器与贪心解码流程](/assets/slides/lec07-decoding/slide-05.jpg)

本页以完整结构图展示基于 Transformer 解码器的自回归贪心生成闭环：

1. **输入前缀**：底端输入提示序列 `Input: A long time ago in a galaxy`。
2. **解码器主体前向传播（虚线框内自底向上）**：
   - `Token Embedding + Pos Embedding`：词元嵌入与位置编码相加。
   - 多层堆叠的解码器模块（图中示意两层）：每层包含带残差连接的 `Multihead Attention (masked)`（因果掩码多头注意力）与带残差连接的 `Feed Forward Network`（前馈网络）。
   - `Linear`：线性投影层，将最终隐藏状态映射至词表维度，输出未归一化得分 `logits`（图中绘出多列彩色特征向量）。
   - `Softmax`：将当前最新位置对应的 `logits` 归一化为词表上的概率分布（`Token Probabilities` 柱状图）。
3. **贪心解码决策（Greedy Decoding）**：
   - 从概率分布中直接选取概率最高的下一个词元（choose next token with highest prob.）。
4. **终止条件判断（`[EOS]?` 菱形框）**：
   - 若生成词元为结束符 `[EOS]`（`yes` 分支）：终止循环并输出完整序列（`output`）。
   - 若尚未到达 `[EOS]`（`no` 分支）：将新生成的词元拼接到输入序列末尾，反馈回解码器底端继续下一步生成。

---

### Slide 06 · 最大化解码（贪心解码）

![Slide 06：最大化解码 贪心解码](/assets/slides/lec07-decoding/slide-06.jpg)

**最大化解码**（Max Decoding）的逐词决策规则：

- 在每一个生成步，直接选取使当前条件概率最大的下一个词元：

$$\max p(x_t \mid x_{1 \dots t-1})$$

- 由于 Softmax 变换严格单调递增，最大化概率**等价于直接最大化 logits**，推理阶段无需执行 Softmax 归一化计算（equivalent to maximizing logits, no need to normalize）。

---

### Slide 07 · 随机采样与温度缩放

![Slide 07：随机采样与温度缩放](/assets/slides/lec07-decoding/slide-07.jpg)

**随机采样**（Sampling）以按分布抽样替代确定性求极值：

- 不再求解 $\operatorname*{argmax}_{y} P(y \mid x) = f_{\theta}(x, y)$。
- 改为直接从条件分布 $P(Y \mid X)$ 中采样生成译文或续写序列 $Y$：
  - **基础采样**：每一步直接从当前步概率分布中抽样：

$$P(y_t \mid x, y_{0:t-1}) = \operatorname{Softmax}(h)$$

  - **温度采样（Temperature sampling）**：引入温度超参数 $T$ 缩放 logits 以调控分布平滑度：

$$P(y_t \mid x, y_{0:t-1}) = \operatorname{Softmax}(h / T)$$

- **核心工程问题（Q）**：如何高效地从离散概率分布中生成随机样本（how to generate samples from a discrete distribution）？

---

### Slide 08 · 离散概率分布采样算法与复杂度

![Slide 08：离散概率分布采样算法与复杂度](/assets/slides/lec07-decoding/slide-08.jpg)

**离散采样**（Discrete Sampling）问题：给定 $k$ 个类别及其概率 $p_1, p_2, \dots, p_k$，从中独立采样 $n$ 个值 $x$。

三种经典采样算法的时间复杂度对比：

- **直接采样**（Direct sampling）：$O(nk)$，每次采样线性扫描累积概率。
- **二分查找采样**（Binary Search）：$O(k + n \log k)$，先以 $O(k)$ 构造前缀累积分布函数（CDF），每次采样用 $O(\log k)$ 二分查找定位。
- **别名采样**（Alias sampling）：$O(k \log k + n)$，经预处理构建别名表后，单次采样仅需 $O(1)$ 常数时间。

PyTorch 中的标准调用方式：

```python
probs = torch.softmax(logits, dim=-1)
next_token = torch.multinomial(probs, num_samples=1)
```

---

### Slide 09 · 基于 Gumbel-Max 技巧的快速采样

![Slide 09：基于 Gumbel-Max 技巧的快速采样](/assets/slides/lec07-decoding/slide-09.jpg)

**Gumbel-Max 快速采样技巧**（Fast Sampling with Gumbel Max Trick）：

- 从分类分布 $\operatorname{Categorical}(\operatorname{Softmax}(h))$ 中采样，在数学上严格等价于以下三步操作：

$$z \sim \operatorname{Uniform}(0, 1)$$

$$x = h - \log(-\log z)$$

$$\operatorname*{argmax} x$$

- **理论依据（Theory）**：加入噪声后的变量 $x$ 服从 Gumbel 分布，且其最大值索引 $\operatorname*{argmax} x$ 精确服从参数为归一化指数概率的分类分布：

$$\operatorname*{argmax} x \sim \operatorname{Categorical}\!\left(\frac{\exp h_i}{\sum_{j=1}^{k} \exp h_j}\right)$$

> 注：原页幻灯片底部公式分母排版误漏了指数符号，写作 $\frac{\exp h_i}{\sum_{j=1}^{k} h_j}$；严格数学形式应为 $\frac{\exp h_i}{\sum_{j=1}^{k} \exp h_j}$。

**页脚参考文献**：

- Tim Vieira 博客：<https://timvieira.github.io/blog/post/2014/08/01/gumbel-max-trick-and-weighted-reservoir-sampling/>
- Kool et al., *Stochastic Beams and Where to Find Them: The Gumbel-Top-k Trick for Sampling Sequences Without Replacement*, ICML 2019.

---

### Slide 10 · GumbelSampler 代码实现

![Slide 10：GumbelSampler 代码实现](/assets/slides/lec07-decoding/slide-10.jpg)

利用 Gumbel-Max 技巧跳过显式 Softmax 归一化的 PyTorch 采样器示例：

```python
class GumbelSampler:
    def __init__(self, batch_size, vocab_size, device):
        self.batch_size = batch_size
        self.vocab_size = vocab_size  # Pre-compute noise
        self.noise = self._prepare_gumbel_noise(device)

    def _prepare_gumbel_noise(self, device):
        # Generate noise tensor once
        uniform_noise = torch.rand(self.batch_size, self.vocab_size, device=device)
        return -torch.log(-torch.log(uniform_noise))

    def sample(self, logits):
        # Direct sampling without softmax
        return torch.argmax(logits + self.noise, dim=-1)
```

代码逻辑要点：

- `_prepare_gumbel_noise` 在目标设备（`device`）上生成形状为 `(batch_size, vocab_size)` 的均匀随机张量，并变换为标准 Gumbel 噪声 $-\log(-\log U)$。
- `sample` 直接将 `logits` 与 Gumbel 噪声相加后在词表维度（`dim=-1`）取 `torch.argmax`，无需计算全局 Softmax 归一化常数。

---

### Slide 11 · 提升采样生成质量的核心策略

![Slide 11：提升采样生成质量的核心策略](/assets/slides/lec07-decoding/slide-11.jpg)

为了抑制长尾低概率词元带来的语义漂移与胡言乱语，工程上常用三种截断与调节手段（Improving Quality in Sampling）：

- **Top-k 采样**（Top-k sampling）
  - 仅保留概率最高的 $k$ 个候选词元并在其中采样，直接丢弃其余长尾词元（discard the remaining）。
- **Top-p 采样 / 核采样**（Top-p sampling）
  - 按概率从高到低累计，选取累计概率刚超过超参数阈值 $p$ 的最小词元集合作为采样候选池（selects top tokens whose cumulative probability exceeds a hyperparameter $p$）。
- **调节温度参数 $T$**（Controlling temperature $T$）
  - $T < 1$ 使分布更尖锐、输出更保守确定；$T > 1$ 使分布更平坦、输出更具多样性。

---

## 三、束搜索算法（Beam Search）

### Slide 12 · 本讲议程（二）：束搜索算法

![Slide 12：本讲议程 束搜索算法](/assets/slides/lec07-decoding/slide-12.jpg)

红色箭头指向本讲第二部分：

- 序列解码概览（Sequence Decoding overview）
- $\Rightarrow$ **束搜索算法**（Beam search algorithm）
- 加速生成：投机解码（Accelerating Generation: Speculative Decoding）
- 进阶优化：EAGLE 投机解码（Further Improvement: EAGLE speculative decoding）

---

### Slide 13 · 束搜索算法核心流程

![Slide 13：束搜索算法核心流程](/assets/slides/lec07-decoding/slide-13.jpg)

**束搜索**（Beam Search）旨在寻找序列最优解码问题 $\operatorname*{argmax}_{y} P(y \mid x) = f_{\theta}(x, y)$ 的高质量近似解，执行步骤如下：

1. 从空的候选集合 $S$ 开始初始化（start with empty candidate set $S$）。
2. 在每一步解码中，仅保留得分最高的 $k$ 条部分序列（at each step, keep $k$ best partial sequences）。
3. 对这 $k$ 条部分序列各执行一次前向生成展开（expand them with one more forward generation）。
4. 汇总所有新生成的部分序列候选，从中筛选出全局前 $k$ 优（top-$k$）结果更新集合 $S$（collect new partial results and keep top-$k \to S$）。

---

### Slide 14 · 束搜索逐步展开示例（k = 2）

![Slide 14：束搜索逐步展开示例](/assets/slides/lec07-decoding/slide-14.jpg)

本页以束宽 $k = 2$ 的完整展开图演示三步解码过程（输入起始符 `<BOS>`）：

1. **第 1 步（`decoder input: <BOS>`）**：
   - 经网络前向计算（`forward by network`）得到词表候选概率：`I`（0.4）、`We`（0.3）、`He`（0.1）、`She`（0.1）、`They`（0.01）。
   - 执行 `top-k` 筛选（$k = 2$），保留两条序列：`I`（0.4）与 `We`（0.3）。
2. **第 2 步（分别展开 `I` 与 `We`）**：
   - 分支 `I`（0.4）经网络前向预测：`like`（0.4）、`love`（0.4）、`am`（0.1）、`hate`（0.01）、`want`（0.01）$\to$ 局部前 2 条累积概率为 `I like`（$0.4 \times 0.4 = 0.16$）、`I love`（$0.4 \times 0.4 = 0.16$）。
   - 分支 `We`（0.3）经网络前向预测：`like`（0.4）、`do`（0.3）、`are`（0.2）、`can`（0.01）、`say`（0.01）$\to$ 局部前 2 条累积概率为 `We like`（$0.3 \times 0.4 = 0.12$）、`We do`（$0.3 \times 0.3 = 0.09$）。
   - 汇总入全局 `top-k` 比较框，淘汰 `We like` 与 `We do`，保留 `I like`（0.16）与 `I love`（0.16）。
3. **第 3 步（分别展开 `I like` 与 `I love`）**：
   - 分支 `I like`（0.16）经网络前向预测：`singing`（0.6）、`song`（0.2）、`shouting`（0.01）、`going`（0.01）、`dancing`（0.01）$\to$ 局部前 2 条累积概率为 `I like singing`（$0.16 \times 0.6 = 0.096$）、`I like song`（$0.16 \times 0.2 = 0.032$）。
   - 分支 `I love`（0.16）经网络前向预测：`singing`（0.5）、`dancing`（0.3）、`you`（0.11）、`going`（0.01）、`it`（0.01）$\to$ 局部前 2 条累积概率为 `I love singing`（$0.16 \times 0.5 = 0.08$）、`I love dancing`（$0.16 \times 0.3 = 0.048$）。
   - 送入最终 `top-k` 筛选框，在 4 条候选中得分最高的 2 条序列为 `I like singing`（0.096）与 `I love singing`（0.08）。

---

### Slide 15 · 束搜索伪代码实现

![Slide 15：束搜索伪代码实现](/assets/slides/lec07-decoding/slide-15.jpg)

使用最小堆优先队列（`PriorityQueue`，固定容量为束宽 $k$）维护对数概率累积得分的束搜索伪代码：

```python
best_scores = []
add {[0], 0.0} to best_scores  # 0 is for beginning of sentence token
for i in 1 to max_length:
    new_seqs = PriorityQueue()
    for (candidate, s) in best_scores:
        if candidate[-1] is EOS:
            prob = all -inf
            prob[EOS] = 0
        else:
            prob = using model to take candidate and compute next token probabilities (logp)
        pick top k scores from prob, and their index
        for each score, index in the top-k of prob:
            new_candidate = candidate.append(index)
            new_score = s + score
            if not new_seqs.full():
                add (new_candidate, new_score) to new_seqs
            else:
                if new_seqs.queue[0][1] < new_score:
                    new_seqs.get()  # pop the one with lowest score
                    add (new_candidate, new_score) to new_seqs
```

实现细节说明：

- 采用对数概率（`logp`）累加（`s + score`）替代概率连乘，避免长序列下溢问题。
- 若候选序列已以 `EOS` 结尾，则将其余词元对数概率置为 $-\infty$、仅将 `prob[EOS]` 置为 `0`，从而在后续步中保持其累积总分不变。
- 当优先队列已满且新候选得分高于堆顶最低分 `new_seqs.queue[0][1]` 时，弹出最低分项并压入新候选；每步结束后用 `new_seqs` 更新 `best_scores`。

---

### Slide 16 · 束搜索剪枝策略

![Slide 16：束搜索剪枝策略](/assets/slides/lec07-decoding/slide-16.jpg)

**束搜索剪枝**（Pruning for Beam Search）通过在展开过程中提前丢弃明显劣质的候选分支，进一步降低搜索计算量：

- **相对阈值剪枝**（Relative threshold pruning）
  - 剔除得分远低于当前最优候选的分支（prune candidates with too low score from the top one）。
  - 给定相对剪枝阈值 $rp$ 与当前活跃候选列表 $C$，若候选 $\text{cand} \in C$ 满足下式则予以丢弃：

$$\operatorname{score}(\text{cand}) \le rp \times \max_{c \in C}\{\operatorname{score}(c)\}$$

- **绝对阈值剪枝**（Absolute threshold pruning）
  - 当候选得分与当前最高分之差达到或超过绝对阈值 $ap$ 时予以丢弃：

$$\operatorname{score}(\text{cand}) \le \max_{c \in C}\{\operatorname{score}(c)\} - ap$$

- **局部相对阈值剪枝**（Relative local threshold pruning）

**页脚参考文献**：Freitag & Al-Onaizan, *Beam Search Strategies for Neural Machine Translation*, 2017.

---

### Slide 17 · 结合随机采样与束搜索

![Slide 17：结合随机采样与束搜索](/assets/slides/lec07-decoding/slide-17.jpg)

**采样与束搜索混合策略**（Combine Sample and Beam Search）：

- 对序列最开始的若干个词元采用**随机采样**（Sample the first tokens）。
- 随后对后续词元切换为**束搜索**继续生成（continue beam search for the later）。
- **动机（why?）**：
  - 显著提升生成序列的**多样性**（to improve sequence diversity），避免纯束搜索陷入千篇一律的高频前缀模板，同时保留后半段生成的全局连贯性与高质量。

---

### Slide 18 · 束搜索代码示例

![Slide 18：束搜索代码示例](/assets/slides/lec07-decoding/slide-18.jpg)

本节配套的束搜索实战代码 Notebook（Beam Search Code example）：

- <https://github.com/llmsystem/llmsys_code_examples/blob/main/decoding/decoding.ipynb>

---

## 四、加速生成：投机解码（Speculative Decoding）

### Slide 19 · 本讲议程（三）：投机解码

![Slide 19：本讲议程 投机解码](/assets/slides/lec07-decoding/slide-19.jpg)

红色箭头指向本讲第三部分：

- 序列解码概览（Sequence Decoding overview）
- 束搜索算法（Beam search algorithm）
- $\Rightarrow$ **加速生成：投机解码**（Accelerating Generation: Speculative Decoding）
- 进阶优化：EAGLE 投机解码（Further Improvement: EAGLE speculative decoding）

---

### Slide 20 · 大语言模型自回归解码的性能瓶颈

![Slide 20：大语言模型自回归解码的性能瓶颈](/assets/slides/lec07-decoding/slide-20.jpg)

**大语言模型自回归解码速度极慢**（LLM Autoregressive Decoding is slow）：

- 必须以**严格串行**（sequential）方式一次仅生成一个词元，而单个词元的生成延迟可达数百毫秒（100s of milliseconds）。

下方流程图展示了标准自回归串行依赖链：

1. 输入 `Once upon` 经 LLM 前向传播，生成单个词元 `a`；
2. 将 `a` 拼接至前缀得到 `Once upon a`，再次完整运行 LLM 前向传播，生成 `time`；
3. 将 `time` 拼接至前缀得到 `Once upon a time`，第三次运行 LLM，生成 `there`，并依此逐步串行推进。

**页脚来源**：<https://medium.com/ai-science/speculative-decoding-make-llm-inference-faster-c004501af120>

---

### Slide 21 · 投机解码技术演进全景

![Slide 21：投机解码技术演进全景](/assets/slides/lec07-decoding/slide-21.jpg)

**基于投机解码加速生成**（Accelerating with Speculative Decoding）：

- 广泛应用于降低大语言模型推理延迟（Commonly used to reduce latency in LLMs inference applications）。

下方时间轴完整梳理了 2018 至 2023 年投机解码代表性工作的发展脉络：

| 时间节点 | 代表方法与研究机构 | 核心贡献 |
| :--- | :--- | :--- |
| **2018** | **Blockwise Decoding**（Google / UC Berkeley） | 首次提出基于专用草稿头（specialized drafting heads）的「起草-验证（draft-then-verify）」范式 |
| **2021** | **Aggressive Decoding**（Microsoft / Tsinghua） | 面向机器翻译的激进并行草稿验证解码 |
| **2022.03** | **Speculative Decoding**（Microsoft / Tsinghua） | 提出「Speculative Decoding」概念，采用独立非自回归语言模型（Non-Auto LM）作为起草器 |
| **2022.11** | **Speculative Decoding**（Google） | 使用现成小模型（off-the-shelf small LMs）起草，并支持核采样（nucleus sampling） |
| **2023.02** | **Speculative Sampling**（DeepMind） | 同期工作，将投机范式引入大语言模型推理并支持核采样 |
| **~2023.04** | **BiLD**（UC Berkeley）、**LLMA**（Microsoft） | 大小模型协同回退与基于参考文本检索匹配的投机加速 |
| **2023.05** | **Assistant Generation**（Hugging Face）、**SpecInfer**、**Parallel Decoding** | 开源生态集成、基于树状验证的多草稿并行推理 |
| **2023.08** | **PPD**、**StagedSpec**（Stanford）、**SpecTr**（Google） | 分阶段多级投机与最优传输多候选验证 |
| **2023.09** | **LLMCad**、**Draft & Verify**、**Medusa**（Princeton / UIUC） | 端侧协同解码、自投机跳过层验证与多头并行预测 |

**页脚来源**：<https://aclanthology.org/2024.findings-acl.456.pdf>

---

### Slide 22 · 投机解码动画步骤（1）：初始前缀送入草稿模型

![Slide 22：投机解码动画步骤 1 初始前缀送入草稿模型](/assets/slides/lec07-decoding/slide-22.jpg)

**投机解码**（Speculative Decoding）核心思想：

- 使用一个轻量级小模型（**草稿模型，draft model**）连续生成 $N$ 个「草稿词元（drafty tokens）」，再调用大参数量模型（**目标模型，target model**）对其进行一次性验证。
- 数学表示：由草稿模型自回归采样出长度为 $k$ 的草稿序列：

$$y_{1:k} = (y_1, y_2, \dots, y_k) \sim f_{\text{draft}}(\cdot \mid x)$$

**右侧动画图解（第 1 帧）**：界面上方为大尺寸 `Target model (big)`，下方为小尺寸 `Draft model (small)`，右侧标注当前处于 `Autoregressive generation`（自回归生成）阶段；首个绿色已确认前缀词元（prompt token）通过向上箭头输入草稿模型。

**页脚参考文献**：Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023.

---

### Slide 23 · 投机解码动画步骤（2）：生成第 1 个草稿词元

![Slide 23：投机解码动画步骤 2 生成第 1 个草稿词元](/assets/slides/lec07-decoding/slide-23.jpg)

延续上一页核心定义：使用小草稿模型生成 $N$ 个草稿词元，再由大目标模型验证；草稿分布写作 $y_{1:k} = (y_1, y_2, \dots, y_k) \sim f_{\text{draft}}(\cdot \mid x)$。

**右侧动画图解（第 2 帧）**：绿色初始词元经过小尺寸 `Draft model (small)` 前向推理后，在其上方输出第 1 个橙色草稿词元 $y_1$。

**页脚来源**：<https://aclanthology.org/2024.findings-acl.456.pdf>

---

### Slide 24 · 投机解码动画步骤（3）：第 1 个草稿词元回馈为输入

![Slide 24：投机解码动画步骤 3 第 1 个草稿词元回馈为输入](/assets/slides/lec07-decoding/slide-24.jpg)

延续核心定义：$y_{1:k} = (y_1, y_2, \dots, y_k) \sim f_{\text{draft}}(\cdot \mid x)$。

**右侧动画图解（第 3 帧）**：草稿模型处于自回归生成循环中——第 1 个橙色草稿词元通过斜向灰色虚线箭头回传至草稿模型输入端，拼接在绿色前缀词元之后，作为下一步的输入。

**页脚来源**：<https://aclanthology.org/2024.findings-acl.456.pdf>

---

### Slide 25 · 投机解码动画步骤（4）：生成并回馈第 2 个草稿词元

![Slide 25：投机解码动画步骤 4 生成并回馈第 2 个草稿词元](/assets/slides/lec07-decoding/slide-25.jpg)

延续核心定义：$y_{1:k} = (y_1, y_2, \dots, y_k) \sim f_{\text{draft}}(\cdot \mid x)$。

**右侧动画图解（第 4 帧）**：`Draft model (small)` 基于第 1 个草稿词元前向推理出第 2 个橙色草稿词元 $y_2$，并通过虚线箭头将其再次回馈至草稿模型输入端，准备生成第 3 个草稿词元。

**页脚来源**：<https://aclanthology.org/2024.findings-acl.456.pdf>

---

### Slide 26 · 投机解码动画步骤（5）：生成并回馈第 3 个草稿词元

![Slide 26：投机解码动画步骤 5 生成并回馈第 3 个草稿词元](/assets/slides/lec07-decoding/slide-26.jpg)

延续核心定义：$y_{1:k} = (y_1, y_2, \dots, y_k) \sim f_{\text{draft}}(\cdot \mid x)$。

**右侧动画图解（第 5 帧）**：草稿模型继续串行自回归推演，生成第 3 个橙色草稿词元 $y_3$，同样经由虚线箭头回传至底端输入序列作为第 4 个输入槽位。

**页脚来源**：<https://aclanthology.org/2024.findings-acl.456.pdf>

---

### Slide 27 · 投机解码动画步骤（6）：生成并回馈第 4 个草稿词元

![Slide 27：投机解码动画步骤 6 生成并回馈第 4 个草稿词元](/assets/slides/lec07-decoding/slide-27.jpg)

延续核心定义：使用小草稿模型生成 $N$ 个草稿词元，再由大目标模型验证；$y_{1:k} = (y_1, y_2, \dots, y_k) \sim f_{\text{draft}}(\cdot \mid x)$。

**右侧动画图解（第 6 帧）**：草稿模型输出第 4 个橙色草稿词元 $y_4$，并经由虚线箭头反馈到底端输入序列末尾，作为第 5 个输入位置。

**页脚来源**：<https://aclanthology.org/2024.findings-acl.456.pdf>

---

### Slide 28 · 投机解码动画步骤（7）：生成第 5 个草稿词元

![Slide 28：投机解码动画步骤 7 生成第 5 个草稿词元](/assets/slides/lec07-decoding/slide-28.jpg)

延续核心定义：$y_{1:k} = (y_1, y_2, \dots, y_k) \sim f_{\text{draft}}(\cdot \mid x)$。

**右侧动画图解（第 7 帧）**：草稿模型完成第 5 步自回归推理，输出第 5 个橙色草稿词元 $y_5$。至此，草稿模型已快速生成整段候选草稿序列（图中共 5 个橙色草稿词元）。

**页脚来源**：<https://aclanthology.org/2024.findings-acl.456.pdf>

---

### Slide 29 · 投机解码动画步骤（8）：汇总 N 个草稿词元

![Slide 29：投机解码动画步骤 8 汇总 N 个草稿词元](/assets/slides/lec07-decoding/slide-29.jpg)

延续核心定义：$y_{1:k} = (y_1, y_2, \dots, y_k) \sim f_{\text{draft}}(\cdot \mid x)$。

**右侧动画图解（第 8 帧）**：草稿阶段结束，图中在 5 个橙色候选词元上方标出 **`N "drafty" tokens`**（$N$ 个草稿词元），准备将整批候选词元一次性送入上方的 `Target model (big)` 进行验证。

**页脚来源**：<https://aclanthology.org/2024.findings-acl.456.pdf>

---

### Slide 30 · 投机解码动画步骤（9）：目标模型并行验证

![Slide 30：投机解码动画步骤 9 目标模型并行验证](/assets/slides/lec07-decoding/slide-30.jpg)

延续核心定义：$y_{1:k} = (y_1, y_2, \dots, y_k) \sim f_{\text{draft}}(\cdot \mid x)$。

**右侧动画图解（第 9 帧）**：上方标出 **`Parallel validation of tokens (fast)`**（词元的并行验证，速度极快）。图中 5 个橙色草稿词元通过 5 条并行向上的箭头，在**单次前向传播**内同时输入大尺寸 `Target model (big)` 接受并行打分与校验。

**页脚来源**：<https://aclanthology.org/2024.findings-acl.456.pdf>

---

### Slide 31 · 草稿词元的验证与接受准则

![Slide 31：草稿词元的验证与接受准则](/assets/slides/lec07-decoding/slide-31.jpg)

本页给出投机解码中验证草稿词元有效性的判定规则（教学简化版 Top-K 准则）：

- 若某个草稿词元落在目标大语言模型（target LLM）的 **top-k** 预测结果之中，则视该词元为有效。
- 目标模型在其自身条件概率分布 $f_{\text{target}}(\cdot \mid x, y_{1:i-1})$ 下，计算每一个草稿词元的条件概率。
- **接受条件**：当且仅当满足下式时接受该草稿词元 $y_i$：

$$y_i \in \operatorname{TopK}\!\left(f_{\text{target}}(\cdot \mid x, y_{1:i-1})\right)$$

**页脚参考文献**：Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023.

---

### Slide 32 · 投机解码验证示例：全部接受

![Slide 32：投机解码验证示例 全部接受](/assets/slides/lec07-decoding/slide-32.jpg)

- 目标模型仅在候选词元位于其 top-k 预测集合内时予以接受（Target model accepts each token only if it lies in the top-k predictions）：

$$\text{Accept if } y_i \in \operatorname{TopK}\!\left(f_{\text{target}}(\cdot \mid x, y_{1:i-1})\right)$$

**右侧动画图解**：5 个橙色草稿词元并行通过 `Target model (big)` 后，顶部输出的 5 个词元全部显示为**绿色**，表示全部 $N = 5$ 个草稿词元均通过验证并被接受，相当于用大模型的 1 次前向计算获得了 5 个有效词元。

**页脚参考文献**：Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023.

---

### Slide 33 · 投机解码验证示例：中途拒绝与后续作废

![Slide 33：投机解码验证示例 中途拒绝与后续作废](/assets/slides/lec07-decoding/slide-33.jpg)

- 若某个草稿词元被拒绝，目标模型将从最后一个被接受的词元处开始，改为自行生成（If a drafty token is rejected, the target model will start generating on its own starting from the last accepted token）。

**右侧动画图解**：并行验证 5 个橙色草稿词元后，目标模型顶部输出显示：

- 第 1、2 个词元为**绿色**（验证通过并接受）；
- 第 3 个词元为**红色**（验证未通过，被拒绝）；
- 由于第 3 个草稿词元出错，基于错误前缀预测出的第 4、5 个草稿词元随之失效，图中以两个红色 `×` 标记将其作废丢弃。

**页脚参考文献**：Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023.

---

### Slide 34 · 投机解码验证示例：拒绝后的目标模型纠正与续写

![Slide 34：投机解码验证示例 拒绝后的目标模型纠正与续写](/assets/slides/lec07-decoding/slide-34.jpg)

- 若某个草稿词元被拒绝，目标模型将从最后一个有效词元处开始自行生成（If a drafty token is rejected, the target model will start generating on its own starting from the last good token）。

**右侧动画图解**：前 2 个草稿词元被接受后，第 3 个位置由 `Target model (big)` 自身输出的正确绿色词元替代；随后该正确词元通过斜向虚线箭头回传至目标模型输入端，由目标模型自回归依次续写出第 4、5 个绿色有效词元（或在下一轮重新启动草稿模型起草）。

**页脚参考文献**：Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023.

---

### Slide 35 · 投机解码为何能实现加速

![Slide 35：投机解码为何能实现加速](/assets/slides/lec07-decoding/slide-35.jpg)

**投机解码为什么更快？**（Why is Speculative Decoding faster?）

- 相较于逐词串行解码，投机解码之所以能够获得显著加速，核心原因在于：**验证一批词元的速度远快于从头逐个生成它们**（it is faster to validate tokens than to generate them from scratch）。

---

### Slide 36 · 对比基准：串行生成 N 个词元需要 N 次前向传播

![Slide 36：对比基准 串行生成 N 个词元需要 N 次前向传播](/assets/slides/lec07-decoding/slide-36.jpg)

**为什么更快？（对比常规自回归解码）**：

- 在常规自回归模式下，要生成 $N$ 个词元，必须串行执行 **$N$ 次完整的大模型前向传播**（To generate $N$ tokens, you need to run $N$ forward passes in an autoregressive way）。
- 下方示意图再次展示 `Once upon` $\to$ `a` $\to$ `Once upon a` $\to$ `time` $\to$ `Once upon a time` $\to$ `there` 的串行依赖链：每步仅处理单个新词元，受限于显存带宽（memory-bandwidth bound），GPU 矩阵计算单元利用率极低。

**页脚来源**：<https://medium.com/ai-science/speculative-decoding-make-llm-inference-faster-c004501af120>

---

### Slide 37 · 因果注意力机制实现单次前向并行验证

![Slide 37：因果注意力机制实现单次前向并行验证](/assets/slides/lec07-decoding/slide-37.jpg)

**为什么更快？（因果注意力的并行验证优势）**：

- 在投机解码的验证阶段，目标模型需要计算的是每个候选词元在给定全部前置词元条件下的似然概率（likelihood of a token given the previous ones）。
- 借助 Transformer 解码器内置的**因果掩码多头注意力**（causal attention / `Masked Multi-Head Attention`），模型在**单次前向传播**（a single forward pass）中即可同时并行算出全部 $N$ 个草稿词元的条件概率分布，充分利用 GPU 并行算力且只需加载一次模型权重。

**右侧结构图**：经典 Transformer 解码器堆栈结构——`Outputs (shifted right)` $\to$ `Output Embedding` + `Positional Encoding` $\to$ $N\times$（`Masked Multi-Head Attention` + `Add & Norm` $\to$ `Multi-Head Attention` + `Add & Norm` $\to$ `Feed Forward` + `Add & Norm`）$\to$ `Linear` $\to$ `Softmax` $\to$ `Output Probabilities`。

---

### Slide 38 · 投机解码的生成质量与性能保证

![Slide 38：投机解码的生成质量与性能保证](/assets/slides/lec07-decoding/slide-38.jpg)

**投机解码性能分析**（Speculative Decoding Performance）：

- 通过对每个草稿词元执行 TopK 验证，可以确保最终生成的序列不会明显偏离目标模型的原始分布与生成结果（cannot deviate too much from the target model's result）。
- 目标模型与草稿模型之间的任何词元分布失配（mismatch in token distribution），都会在验证拒绝时通过**目标模型亲自生成剩余词元**的方式得到及时纠正。

---

### Slide 39 · 实验评测：投机解码保持甚至提升文本生成质量

![Slide 39：实验评测 投机解码保持甚至提升文本生成质量](/assets/slides/lec07-decoding/slide-39.jpg)

**投机解码生成高质量文本**（Speculative Decoding generates good text）

本页引用 EMNLP 2023 Findings 论文在四组机器翻译基准（`EN→DE`、`DE→EN`、`EN→RO`、`RO→EN`）上对比不同解码方法的**加速比**（Speed）与**翻译质量**（BLEU）：

| 模型与解码配置 | EN→DE Speed | EN→DE BLEU | DE→EN Speed | DE→EN BLEU | EN→RO Speed | EN→RO BLEU | RO→EN Speed | RO→EN BLEU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Transformer-base ($b=5$) | 1.0× | 28.89 | 1.0× | 32.53 | 1.0× | 34.96 | 1.0× | 34.86 |
| Transformer-base ($b=1$) | 1.1× | 28.73 | 1.1× | 32.18 | 1.1× | 34.83 | 1.1× | 34.65 |
| Blockwise Decoding ($k=10$) | 1.9× | 28.73 | 2.0× | 32.18 | 1.4× | 34.83 | 1.4× | 34.65 |
| Blockwise Decoding ($k=25$) | 1.6× | 28.73 | 1.7× | 32.18 | 1.2× | 34.83 | 1.2× | 34.65 |
| SpecDec ($k=10$) | 4.2× | 28.90 | 4.6× | **32.61** | 3.9× | 35.29 | 4.1× | 34.88 |
| SpecDec ($k=25$) | **5.1×** | **28.93** | **5.5×** | 32.55 | **4.6×** | **35.45** | **4.8×** | **35.03** |
| 12+2 Transformer-base ($b=5$) | 1.0× | **29.13** | 1.0× | 32.45 | 1.0× | 34.93 | 1.0× | 34.80 |
| 12+2 Transformer-base ($b=1$) | 1.1× | 28.99 | 1.1× | 32.08 | 1.1× | 34.79 | 1.1× | 34.55 |
| Blockwise Decoding ($k=10$) | 1.6× | 28.99 | 1.7× | 32.08 | 1.2× | 34.79 | 1.2× | 34.55 |
| Blockwise Decoding ($k=25$) | 1.4× | 28.99 | 1.5× | 32.08 | 1.1× | 34.79 | 1.1× | 34.55 |
| SpecDec ($k=10$) | 2.7× | 29.08 | 3.0× | 32.40 | 2.3× | **35.12** | 2.4× | 34.85 |
| SpecDec ($k=25$) | **3.0×** | **29.13** | **3.3×** | **32.48** | **2.5×** | 35.07 | **2.6×** | **34.91** |

核心结论：在标准 Transformer-base 上，`SpecDec (k=25)` 实现 **4.6× 至 5.5×** 推理加速，且 BLEU 得分与甚至优于束宽 $b=5$ 的自回归基线；在深编码器浅解码器（12+2）架构下仍稳定取得 **2.5× 至 3.3×** 加速且 BLEU 几乎无损。

**页脚来源**：<https://aclanthology.org/2023.findings-emnlp.257.pdf>

---

### Slide 40 · 实验评测：延迟-吞吐量帕累托曲线优势

![Slide 40：实验评测 延迟-吞吐量帕累托曲线优势](/assets/slides/lec07-decoding/slide-40.jpg)

**投机解码显著更快**（Speculative Decoding is faster）

**图 5（Figure 5）**：在 WMT14 EN→DE 数据集上，常规自回归解码（`AR`，蓝线）与投机解码（`SpecDec`，橙线）随批大小（batch size）变化的「单批延迟（Latency per batch, ms）— 吞吐量（Throughput, samples/s）」对比曲线：

- **常规自回归（AR，蓝线）**：批大小依次取 1、4、8、16、32、64 时，单批延迟从约 220 ms 陡增至约 710 ms，而最大吞吐量在 batch=64 时仅约 90 samples/s。
- **投机解码（SpecDec，橙线）**：批大小取 1、4、8、16、32 时，单批延迟始终平缓维持在约 45 ms 至 135 ms 之间，而吞吐量在 batch=32 时飙升至约 **240 samples/s**，在所有批大小下均实现更低延迟与数倍吞吐量提升。

**页脚来源**：<https://aclanthology.org/2023.findings-emnlp.257.pdf>

---

### Slide 41 · 如何选择草稿长度 N

![Slide 41：如何选择草稿长度 N](/assets/slides/lec07-decoding/slide-41.jpg)

**如何选择草稿词元数量 $N$？**（How to choose $N$?）

- $N$ 的选择本质上是一场**系统级权衡**（tradeoff）：
- **大 $N$ 的优势（Pros of a big $N$）**：
  - 理论上每次目标模型验证可一次确认更多词元，从而获得更高的潜在加速比（can theoretically achieve more speed up）。
- **大 $N$ 的劣势（Cons of a big $N$）**：
  - 草稿序列越长，中途出现词元被拒绝的概率越高（higher chances of getting a rejected token）；
  - 一旦发生拒绝，浪费的前期起草计算代价更大（higher cost of a rejection）；
  - 需要在词表维度上对更多位置同时计算 Softmax，可能引发显存瓶颈（potential memory bottlenecks）；
  - 对聊天机器人（chat bots）等实时交互应用，单轮起草与验证周期拉长会导致更长的流式输出停顿（longer stall times）。
- **工程常用经验值**：实践中最流行的选择为 **$N = 4$** 或 **$N = 8$**（Popular choices are $N = 4, 8$）。

---

### Slide 42 · 草稿模型与目标模型的对齐考量

![Slide 42：草稿模型与目标模型的对齐考量](/assets/slides/lec07-decoding/slide-42.jpg)

**模型对齐考量**（Alignment considerations）：

- 当草稿模型生成词元的拒绝率（rejection rate）较低时，称该草稿模型与目标模型**良好对齐**（well aligned）。
- **良好对齐是性能成败的关键**：因为一旦发生拒绝，原本的投机加速收益就会被回退与重算开销抵消（the speedup is canceled when a rejection happens）。
- **工程最佳实践**：通常选取**同一模型家族**（same family）中不同参数量级的模型构成「草稿-目标」配对（例如同系列的 7B 与 70B 模型，共享词表与相似训练分布），往往能取得优异的接受率与加速效果。

---

## 五、进阶优化：EAGLE 投机解码

### Slide 43 · 本讲议程（四）：EAGLE 投机解码

![Slide 43：本讲议程 EAGLE 投机解码](/assets/slides/lec07-decoding/slide-43.jpg)

红色箭头指向本讲第四部分：

- 序列解码概览（Sequence Decoding overview）
- 束搜索算法（Beam search algorithm）
- 加速生成：投机解码（Accelerating Generation: Speculative Decoding）
- $\Rightarrow$ **进阶优化：EAGLE 投机解码**（Further Improvement: EAGLE speculative decoding）

---

### Slide 44 · 改进投机解码：从词元级预测转向特征级预测

![Slide 44：改进投机解码 从词元级预测转向特征级预测](/assets/slides/lec07-decoding/slide-44.jpg)

**改进投机解码**（Improving Speculative Decoding）：

- **传统投机解码（Vanilla speculative decoding）**：采用一个独立的小语言模型作为草稿模型，直接在离散词表空间预测下一个词元（predicts the next token）。
- **核心洞察（Observation）**：相较于直接预测离散的下一个词元，预测大语言模型**最终层的连续特征向量**（final layer feature，即进入 LM Head 之前的隐藏状态）规律性更强、**更容易预测**（simpler to predict than next token）。
- **EAGLE 的核心方案**：使用极轻量的预测模型，直接自回归预测目标 LLM 下一步的最终层特征（directly predicts the next LLM final layer feature with a small model）。

**右侧结构图解**：输入序列 `How`、`can`、`I` 经 `Embedding` 生成词元嵌入 $e_{\text{How}}, e_{\text{can}}, e_{\text{I}}$（下方红框标出），经过 `Transformer` 主干得到最终层特征 $f_{\text{How}}, f_{\text{can}}, f_{\text{I}}$（上方红框标出），再送入 `LM Head` 与 `Sampling` 输出下一词元 `can`、`I`、`help`。EAGLE 正是在两个红框所标识的连续表征层面展开特征外推。

---

### Slide 45 · EAGLE 整体架构与树状草稿生成

![Slide 45：EAGLE 整体架构与树状草稿生成](/assets/slides/lec07-decoding/slide-45.jpg)

**EAGLE 整体架构概览**（EAGLE Overview）由左、中、右三部分联动构成：

1. **左侧（原始目标 LLM 前向计算）**：
   - 给定前缀 `How`、`can`，依次通过 `Embedding` 得到 $e_{\text{How}}, e_{\text{can}}$，经过完整 `Transformer` 主干输出最终层特征 $f_{\text{How}}, f_{\text{can}}$，再经 `LM Head` 与 `Sampling` 预测出 `can` 与 `I`。
2. **中间（EAGLE 轻量级草稿头，单层 Transformer）**：
   - **完全复用目标 LLM 冻结的 `Embedding` 层与 `LM Head` 层**，中间仅部署一个极轻量的 **`Single Transformer Layer`**（黄色模块）。
   - **错位拼接输入（前一步特征 + 当前步词嵌入）**：将目标模型提取的上下文特征与右移一位的词嵌入配对输入单层 Transformer——即 $(f_{\text{How}}, e_{\text{can}})$ 与 $(f_{\text{can}}, e_{\text{I}})$，预测出下一步最终层特征 $f_{\text{I}}$；将其送入复用 `LM Head` 与 `Sampling` 得到分支候选词元 `make` / `help`。
   - **树状并行扩展**：将预测特征 $f_{\text{I}}$ 分别与候选词嵌入 $e_{\text{make}}$ 和 $e_{\text{help}}$ 拼接，再次送入单层 Transformer，并行预测出后续特征 $f_{\text{make}}$ 与 $f_{\text{help}}$，经 `LM Head` 与 `Sampling` 分别采样出子分支 `a` / `our` 与 `with` / `you`（图中红框标示草稿头新生成的特征与词元）。
3. **右侧（生成的草稿词元树）**：
   - 以已确认前缀 `How can` $\to$ `I` 为主干，向下分叉出虚线框候选树：`make` 节点下挂 `a` 与 `our`，`help` 节点下挂 `with` 与 `you`，共构成一棵可一次性送入目标模型验证的多分支候选树。

---

### Slide 46 · 为何需要同时输入词嵌入与最终层特征

![Slide 46：为何需要同时输入词嵌入与最终层特征](/assets/slides/lec07-decoding/slide-46.jpg)

**EAGLE 设计关键：词嵌入 + 最终层特征**（EAGLE: Word Embedding + Final Layer Feature）

- **随机采样结果会剧烈改变后续的最终层特征**（The sampled token affects the final layer feature a lot）：如果草稿模型仅依赖历史隐藏特征 $f_1, \dots, f_i$ 而不知道上一步实际采样落定了哪个离散词元，特征外推就会面临严重的不确定性与歧义。
- **反例示意**：「`begin`」不可能出现在「`I am`」之后（`"begin" cannot appear after "I am"`）。

**下方转移图解**：

- 在前缀 `I` 之后，模型可能采样出 `am` 或 `always`；
- 若采样出 `am`，合理后续为 `excited` 或 `ready`，指向 `begin` 的路径被红色虚线与红叉 `×` 禁止；
- 若采样出 `always`，合理后续则为 `begin` 或 `look`。
- 因此，EAGLE 必须将**右移一位的词元嵌入**与**最终层特征**拼接输入，以显式消除采样随机性带来的分支歧义。

---

### Slide 47 · 基于树状注意力的扁平化高效实现

![Slide 47：基于树状注意力的扁平化高效实现](/assets/slides/lec07-decoding/slide-47.jpg)

**基于树状注意力的高效实现**（Efficient Implementation with Tree Attention）：

- 将整棵草稿词元树的所有节点**展平为一维输入序列**，并配合构造**树状注意力掩码**（tree shaped attention mask），使目标大语言模型在**单次前向传播**内即可同时并行验证整棵候选树的所有分支路径（Drafted tokens are flattened on input with tree shaped attention mask）。

**左侧草稿树**：`How can` $\to$ `I` $\to$ `{make -> {a, our}, help -> {with, you}}`。

**右侧 9×9 树状注意力掩码矩阵**（展平序列为 `[How, can, I, make, help, a, our, with, you]`，`1` 表示允许关注，空白表示屏蔽）：

| Query \ Key | How | can | I | make | help | a | our | with | you |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **How** | 1 | | | | | | | | |
| **can** | 1 | 1 | | | | | | | |
| **I** | 1 | 1 | 1 | | | | | | |
| **make** | 1 | 1 | 1 | 1 | | | | | |
| **help** | 1 | 1 | 1 | | 1 | | | | |
| **a** | 1 | 1 | 1 | 1 | | 1 | | | |
| **our** | 1 | 1 | 1 | 1 | | | 1 | | |
| **with** | 1 | 1 | 1 | | 1 | | | 1 | |
| **you** | 1 | 1 | 1 | | 1 | | | | 1 |

矩阵规则清晰体现树祖先可见性：例如 `help` 仅关注公共祖先 `How, can, I` 与自身，不关注兄弟节点 `make`；叶节点 `with` 与 `you` 仅关注路径 `How, can, I, help` 与自身，彻底隔离无关分支干扰。

---

### Slide 48 · EAGLE 训练目标（一）：特征回归损失

![Slide 48：EAGLE 训练目标 特征回归损失](/assets/slides/lec07-decoding/slide-48.jpg)

**EAGLE 训练方法**（EAGLE Training）：

- 采用自回归训练范式，同时结合针对最终层特征的**平滑 L1 回归损失**（smooth L1 loss on final layer feature）与针对词元概率分布的**交叉熵分类损失**（cross entropy loss on token distribution）。
- 总损失函数定义为两项加权之和：

$$L = L_{\text{reg}} + w_{\text{cls}} L_{\text{cls}}$$

- 其中特征回归损失 $L_{\text{reg}}$ 约束草稿模型预测特征逼近目标 LLM 真实的最终层特征 $f_{i+1}$：

$$L_{\text{reg}} = \operatorname{Smooth\ L1}\!\left(f_{i+1},\ \operatorname{Draft\_Model}(T_{2:i+1}, F_{1:i})\right)$$

- 符号定义：$T_{2:i+1}$ 为右移一位的词元嵌入序列，$F_{1:i} = (f_1, \dots, f_i)$ 为目标 LLM 的历史最终层特征序列。

---

### Slide 49 · EAGLE 训练目标（二）：词元分布交叉熵损失

![Slide 49：EAGLE 训练目标 词元分布交叉熵损失](/assets/slides/lec07-decoding/slide-49.jpg)

继续完善 EAGLE 联合训练目标 $L = L_{\text{reg}} + w_{\text{cls}} L_{\text{cls}}$ 中的分类损失项 $L_{\text{cls}}$：

- 将目标 LLM 真实最终层特征 $f_{i+1}$ 输入冻结的 `LM_head` 并经 Softmax 得到真实下一词元分布：

$$p_{i+2} = \operatorname{Softmax}\!\left(\operatorname{LM\_head}(f_{i+1})\right)$$

- 将草稿模型预测出的最终层特征 $\hat{f}_{i+1}$ 输入同一个冻结的 `LM_head` 并经 Softmax 得到预测词元分布：

$$\hat{p}_{i+2} = \operatorname{Softmax}\!\left(\operatorname{LM\_head}(\hat{f}_{i+1})\right)$$

- 通过两者的交叉熵损失直接对齐输出词元分布（知识蒸馏式分布匹配）：

$$L_{\text{cls}} = \operatorname{Cross\_Entropy}\!\left(p_{i+2},\ \hat{p}_{i+2}\right)$$

---

### Slide 50 · MT-Bench 评测：EAGLE 实现近 3 倍无损加速

![Slide 50：MT-Bench 评测 EAGLE 实现近 3 倍无损加速](/assets/slides/lec07-decoding/slide-50.jpg)

**在 MT-Bench 上实现大幅提速**（Much Faster Decoding on MT-Bench）

柱状图对比了六种解码方案（`EAGLE`、`Medusa`、`Lookahead`、`Speculative sampling`、`DistillSpec`、`Vanilla`）在六个主流开源大模型上的相对加速比（Speedup，以标准自回归 `Vanilla = 1.00x` 为基准）：

| 目标模型 | EAGLE | Medusa | Lookahead | Speculative sampling | DistillSpec | Vanilla |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vicuna 7B** | **2.90×** | 1.97× | — | N/A | — | 1.00× |
| **Vicuna 13B** | **3.07×** | 1.92× | — | N/A | — | 1.00× |
| **Vicuna 33B** | **2.95×** | 1.94× | — | 1.12× | 1.27× | 1.00× |
| **LLaMA2-Chat 7B** | **2.78×** | — | 1.64× | N/A | — | 1.00× |
| **LLaMA2-Chat 13B** | **3.03×** | — | 1.51× | N/A | — | 1.00× |
| **LLaMA2-Chat 70B** | **3.01×** | — | 1.45× | 1.88× | 2.13× | 1.00× |

评测亮点：在全部六个从 7B 到 70B 的模型上，EAGLE 均取得 **2.78× 至 3.07×** 的推理加速，全面大幅领先 Medusa、Lookahead、传统 Speculative sampling 以及 DistillSpec；尤其在 7B/13B 缺乏现成更小同系列草稿模型（传统投机采样标为 `N/A`）的场景下，EAGLE 依然稳定达到约 **3×** 加速。

---

### Slide 51 · EAGLE 后续演进：EAGLE-2 与 EAGLE-3

![Slide 51：EAGLE 后续演进 EAGLE-2 与 EAGLE-3](/assets/slides/lec07-decoding/slide-51.jpg)

**EAGLE 的进一步演进**（Further Improvement on EAGLE）：

- **EAGLE-2**：在草稿树构建与验证过程中动态剪枝低置信度的候选词元（prunes the tokens in tree with low confidence），提升草稿树有效命中率。
- **EAGLE-3**：将该方法进一步扩展至更大规模的训练数据（scales the method to larger training data），并持续提升长距离草稿预测能力。
- 欢迎查阅相关原论文深入学习（Feel free to check the papers!）。

---

## 六、课程总结、代码演示与课堂测验

### Slide 52 · 本讲核心要点总结

![Slide 52：本讲核心要点总结](/assets/slides/lec07-decoding/slide-52.jpg)

**总结**（Summary）：

- **束搜索解码**（Beam Search decoding）：通过近似动态规划维护由 $k$ 条部分序列组成的搜索束（a beam of partial sequences）。
- **投机解码**（Speculative decoding）：显著加快大语言模型的解码生成阶段
  - 核心思想：使用轻量草稿模型（draft model）快速生成候选词元，再调用目标模型（target model）对其进行验证。
  - 加速根源：单次前向并行验证一批词元的速度远快于串行逐个生成词元（validating tokens is faster than generating them）。
- **EAGLE**：复用原始语言模型的词嵌入层（embedding）与输出头（LM head），仅用单个轻量级 Transformer 层预测目标模型最终层特征以完成草稿预测
  - 工程上借助**树状注意力掩码**（tree attention mask）实现多分支草稿的高效并行验证。

---

### Slide 53 · 投机解码与 EAGLE 实战演示代码

![Slide 53：投机解码与 EAGLE 实战演示代码](/assets/slides/lec07-decoding/slide-53.jpg)

本讲配套的投机解码与 EAGLE 演示代码链接（Demo）：

- 投机解码演示 Notebook：<https://github.com/llmsystem/llmsys_code_examples/blob/main/speculative_decoding/Speculative_decoding_demo.ipynb>
- EAGLE 推理演示脚本：<https://github.com/llmsystem/llmsys_code_examples/blob/main/speculative_decoding/EAGLE/demo.py>

---

### Slide 54 · 课堂测验

![Slide 54：课堂测验](/assets/slides/lec07-decoding/slide-54.jpg)

**Quiz（课堂测验）**：本页为课程结束后的随堂测验提示页，用于巩固本讲关于贪心解码与采样（含 Gumbel-Max 技巧）、束搜索与剪枝策略、投机解码并行验证机制以及 EAGLE 特征级预测与树状注意力掩码的掌握情况。
