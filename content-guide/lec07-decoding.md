大语言模型在完成分词与前向架构设计后，最终产出文本的质量与端到端延迟取决于**解码**（Decoding）阶段。本讲沿着「**搜索与采样算法 → 近似动态规划 → 硬件瓶颈突破 → 特征级树状加速**」四级主线展开：先从数学与复杂度层面梳理贪心、采样、Gumbel-Max 与束搜索（Beam Search），再从 GPU 内存墙与因果注意力并行性出发，系统剖析投机解码（Speculative Decoding）及其前沿演进 EAGLE。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 序列解码与高效采样</div>
    <p>形式化解码目标与 $O(V^N)$ 组合爆炸，掌握温度、Top-k/Top-p 截断以及绕过 Softmax 的 Gumbel-Max 技巧。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 束搜索与剪枝优化</div>
    <p>以近似动态规划维护 top-$k$ 局部假设，结合对数概率、最小堆、EOS 吸收态与阈值剪枝在质量与算力间取得平衡。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. 投机解码与无损加速</div>
    <p>利用小模型起草、大模型单步因果并行验证的机制打破内存带宽瓶颈，严格推导无损拒绝采样与加速比公式。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. EAGLE 特征级与树注意力</div>
    <p>在末层隐状态空间做单层 Transformer 自回归，通过「移位词嵌入 + 特征」消除采样不确定性并用树状掩码一次验证多路分支。</p>
  </div>
</div>

<div class="intuition-box">
<div class="box-label">前序知识衔接 · 分词层回顾（承接 Lecture 06）</div>

在进入解码算法前，回顾 [Lecture 06 · 分词与词嵌入](../lec06-tokenization/) 为解码器提供的输入输出接口：

- **子词切分（BPE）**：通过迭代合并语料中出现频次最高的相邻 token 对构建词表；
- **信息论最优词表（VOLT）**：将词表构建建模为带熵约束的最优传输问题（Entropy-Constrained Optimal Transport）；
- **正则表达式预分词（Pre-tokenization）**：在子词合并前切分标点、空白与语义边界，防止跨词无意义合并；
- **数字切分策略（Number Treatment）**：避免长数字被拆分为不规则片段，保障算术与结构化推理的一致性；
- **多语言词表共享（Vocab Sharing）**：分析跨语种共享词表对不同语系性能的影响，以及如何改善处于停滞象限（Stagnant Quadrant 2）的低资源语言表现。

词表规模 $V$ 一旦确定，解码层每一步的 logits 维度即锁定为 $\mathbb{R}^V$，直接决定采样复杂度、束搜索分支因子与投机解码验证时的 Softmax 显存开销。

</div>

---

## 1. 序列解码基础：从精确搜索到随机采样

### 1.1 解码问题的形式化与 $O(V^N)$ 组合爆炸

给定输入上下文 $x$（如提示词或源语言句子）与参数为 $\theta$ 的自回归语言模型，序列解码的核心优化目标是寻找使条件联合概率最大的输出序列 $y = (y_1, y_2, \dots, y_N)$：

<div class="formula-card">
<div class="box-label">核心优化目标 · 最大后验序列解码（MAP Decoding）</div>

$$
\hat{y} = \arg\max_{y} P_\theta(y \mid x) = \arg\max_{y_1, \dots, y_N} \prod_{t=1}^{N} P_\theta(y_t \mid x, y_{<t}) = \arg\max_{y} f_\theta(x, y)
$$

其中 $V$ 为词表大小（现代 LLM 通常在 $32{,}000 \sim 256{,}000$ 之间），$N$ 为目标序列长度。

</div>

若采用朴素的**穷举搜索（Exhaustive Search）**遍历所有可能序列，总搜索空间规模高达 $O(V^N)$。即便仅取 $V = 50{,}000$、$N = 20$，候选序列数已达 $50{,}000^{20} \approx 9.5 \times 10^{93}$，远超任何物理算力可承受的范围。因此，实际系统必须在**计算可控性**、**似然质量**与**输出多样性**之间做结构化权衡，衍生出三类基础范式：

| 解码范式 | 核心策略 | 单步决策机制 | 确定性 | 典型适用场景 |
| :--- | :--- | :--- | :---: | :--- |
| **贪心解码（Greedy / Max）** | 每步局部最优 | $\arg\max_v h_v$ | 是 | 数学/代码推理（pass@1）、确定性抽取 |
| **随机采样（Sampling）** | 按条件分布抽样 | $y_t \sim \text{Softmax}(h/T)$ 叠加 Top-k/Top-p | 否 | 开放对话、创意写作、多路径采样（Self-Consistency） |
| **束搜索（Beam Search）** | 近似动态规划 | 维护得分最高的 $k$ 条前缀路径 | 是 | 机器翻译（NMT）、语音识别（ASR）、摘要生成 |

### 1.2 自回归解码回路与贪心解码（Greedy / Max Decoding）

以输入序列 `"A long time ago in a galaxy"` 为例，Decoder-only Transformer 的单步自回归前向链路如下：

```text
Input: "A long time ago in a galaxy"
  ──▶ Token Embedding + Pos Embedding
  ──▶ [ Masked Multi-Head Attention (含残差) ──▶ Feed Forward Network (含残差) ] × L 层
  ──▶ Linear (LM Head: R^d → R^V) ──▶ logits h ∈ R^V
  ──▶ Softmax ──▶ Token Probabilities P(y_t | x, y_{<t})
  ──▶ Greedy Decoding: 选最高概率 token
  ──▶ 是否为 [EOS] ?
        ├── yes ──▶ 终止并输出完整序列
        └── no  ──▶ 追加至输入序列末尾，进入下一轮前向传播
```

在**贪心解码**（又称最大解码，Max Decoding）中，每一步仅选择当前条件概率最大的词元：

$$
y_t = \arg\max_{v \in \{1, \dots, V\}} P_\theta(y_t = v \mid x, y_{1:t-1}) = \arg\max_{v \in \{1, \dots, V\}} h_v
$$

**关键工程优化**：由于 Softmax 分母 $Z = \sum_{j=1}^V \exp(h_j) > 0$ 对所有词表索引 $v$ 均为同一正常数，且指数函数 $\exp(\cdot)$ 严格单调递增，最大化概率与**直接最大化未归一化 logits**完全等价：

$$
\arg\max_v \frac{\exp(h_v)}{\sum_{j=1}^V \exp(h_j)} = \arg\max_v \exp(h_v) = \arg\max_v h_v
$$

因此，在纯贪心解码模式下，推理引擎**完全无需计算 Softmax 归一化**，可直接对 LM Head 输出的 logits 张量做一次 `argmax` 归约，省去一次对长度 $V$ 向量的指数运算与全局求和访存。

### 1.3 随机采样、温度控制与分布截断（Top-k / Top-p）

贪心解码容易陷入局部高概率陷阱并产生重复退化。**随机采样**（Sampling）放弃寻找全局 $\arg\max_y P(y \mid x)$，改为直接从模型定义的条件分布中逐词抽取样本 $Y \sim P(Y \mid X)$：

<div class="formula-card">
<div class="box-label">温度采样（Temperature Sampling）</div>

$$
P_T(y_t = i \mid x, y_{0:t-1}) = \text{Softmax}\!\left(\frac{h}{T}\right)_i = \frac{\exp(h_i / T)}{\sum_{j=1}^{V} \exp(h_j / T)}, \qquad T > 0
$$

</div>

在真实长尾词表（$V \sim 10^5$）上，即使单个低概率词元概率只有 $10^{-5}$，数万个不合语境的长尾词累计概率仍可能高达 $10\% \sim 20\%$，导致采样输出突然跑偏。为此，系统通常在采样前执行**支撑集截断**（Truncation）并重新归一化：

- **Top-$k$ 采样**：仅保留 logits 最大的前 $k$ 个候选词元，将其余 $V - k$ 个词元概率置零后重新归一化采样。缺点是阈值 $k$ 静态固定：当分布极其尖锐（只有一个正确答案）时，$k$ 过大仍会引入噪声；当分布平坦（开放续写）时，$k$ 过小又会扼杀合理表达。
- **Top-$p$ 采样（Nucleus Sampling，核采样）**：将词元按概率降序排列 $p_{(1)} \ge p_{(2)} \ge \dots \ge p_{(V)}$，动态选取满足累积概率首次超过超参数 $p \in (0, 1]$ 的最小候选集 $V^{(p)}$：

$$
V^{(p)} = \arg\min_{S \subseteq \{1,\dots,V\}} |S| \quad \text{s.t.} \quad \sum_{v \in S} P(v \mid x, y_{<t}) \ge p
$$

  当模型高度确信时 $|V^{(p)}|$ 自动收缩为 $1 \sim 3$；当语境开放时 $|V^{(p)}|$ 自动扩张，动态适配分布熵。
- **温度 $T$ 调节**：在截断前（或截断后，取决于推理框架约定）缩放 logits 分布的尖锐程度。

{% details 展开推导：温度 $T$ 的极限行为与分布熵的单调性证明 %}

设 logits 向量为 $h = (h_1, \dots, h_V)$，最大值为 $h_{\max} = \max_j h_j$，设达到最大值的索引集合为 $\mathcal{M} = \{i : h_i = h_{\max}\}$。将分子分母同除以 $\exp(h_{\max}/T)$：

$$
p_i(T) = \frac{\exp\!\left(\frac{h_i - h_{\max}}{T}\right)}{\sum_{j=1}^{V} \exp\!\left(\frac{h_j - h_{\max}}{T}\right)}
$$

1. **低温极限（$T \to 0^+$）**：对所有 $i \notin \mathcal{M}$，有 $h_i - h_{\max} < 0$，故 $\frac{h_i - h_{\max}}{T} \to -\infty$，对应指数项趋于 $0$；对 $i \in \mathcal{M}$，指数项恒为 $1$。因此：
   $$
   \lim_{T \to 0^+} p_i(T) = \begin{cases} 1 / |\mathcal{M}|, & i \in \mathcal{M} \\ 0, & i \notin \mathcal{M} \end{cases}
   $$
   当最大值唯一时，温度采样严格退化为**贪心解码**。
2. **高温极限（$T \to +\infty$）**：对所有 $i$，有 $\frac{h_i - h_{\max}}{T} \to 0$，指数项均趋于 $1$，故 $p_i(T) \to \frac{1}{V}$，退化为**词表上的均匀随机分布**。
3. **熵的单调性证明**：令逆温度 $\beta = 1/T > 0$，配分函数 $Z(\beta) = \sum_j e^{\beta h_j}$。分布香农熵为：
   $$
   H(\beta) = -\sum_i p_i \ln p_i = \ln Z(\beta) - \beta \sum_i p_i h_i = \ln Z(\beta) - \beta \mathbb{E}_p[h]
   $$
   对 $\beta$ 求导（利用 $\frac{d}{d\beta}\ln Z(\beta) = \mathbb{E}_p[h]$ 以及 $\frac{d}{d\beta}\mathbb{E}_p[h] = \text{Var}_p(h)$）：
   $$
   \frac{dH}{d\beta} = \mathbb{E}_p[h] - \mathbb{E}_p[h] - \beta \text{Var}_p(h) = -\beta \text{Var}_p(h) \le 0
   $$
   由链式法则 $\frac{dH}{dT} = \frac{dH}{d\beta}\cdot\left(-\frac{1}{T^2}\right) = \frac{1}{T^3}\text{Var}_p(h) \ge 0$。只要 logits 不全相等，$\text{Var}_p(h) > 0$，分布熵随温度 $T$ **严格单调递增**。

{% enddetails %}

### 1.4 离散分布高效采样与 Gumbel-Max 技巧

给定 $k$ 个类别的离散概率分布 $(p_1, p_2, \dots, p_k)$，如何独立抽取 $n$ 个样本？经典离散采样算法在预处理与单次抽样之间存在明确的时间复杂度阶梯：

| 算法 | 核心机制 | 总时间复杂度（采样 $n$ 次） | 空间与适用特性 |
| :--- | :--- | :---: | :--- |
| **直接线性扫描（Direct Sampling）** | 生成 $u \sim U(0,1)$，逐项累加 $p_i$ 直到前缀和 $\ge u$ | $O(nk)$ | $O(1)$ 额外空间，大词表 $k = V$ 时慢 |
| **前缀和 + 二分查找（Binary Search）** | 预处理 CDF 数组 $C_i = \sum_{j \le i} p_j$（$O(k)$），每次二分查找 $u$ | $O(k + n \log k)$ | PyTorch `torch.multinomial` 的典型基础思路 |
| **别名法（Alias Sampling）** | 将分布切分为 $k$ 个面积均为 $1/k$ 的双色桶（含概率表与别名表） | $O(k \log k + n)$（队列构造可达 $O(k + n)$） | 单次抽样 $O(1)$，适合固定分布重复抽样（如静态负采样）；但 LLM 每步 logits 都在变化，$n=1$ 时建表开销难以摊销 |

在 PyTorch 中，标准离散采样写法需要先做 Softmax 归一化，再调用多项分布采样：

```python
probs = torch.softmax(logits, dim=-1)
next_token = torch.multinomial(probs, num_samples=1)
```

上述写法包含两次显式的全词表规约/同步开销（Softmax 求最大值与指数和 + multinomial 计算前缀和与查找）。若想在 GPU 上**彻底绕过 Softmax 归一化直接采样**，可采用 **Gumbel-Max 技巧（Gumbel-Max Trick）**：

<div class="formula-card">
<div class="box-label">Gumbel-Max 采样等价定理</div>

对未归一化 logits 向量 $h = (h_1, \dots, h_k) \in \mathbb{R}^k$，独立采样 $z_i \sim \text{Uniform}(0, 1)$，构造带标准 Gumbel 噪声的扰动变量：

$$
g_i = -\log(-\log z_i), \qquad x_i = h_i + g_i = h_i - \log(-\log z_i)
$$

则最大值索引严格服从目标分类分布：

$$
\arg\max_{i \in \{1,\dots,k\}} x_i \;\sim\; \text{Categorical}\!\left(\frac{\exp(h_1)}{\sum_{j=1}^k \exp(h_j)}, \dots, \frac{\exp(h_k)}{\sum_{j=1}^k \exp(h_j)}\right)
$$

> 注：原讲义第 9 页分母印刷漏写了 $\exp(\cdot)$（写作 $\sum_{j=1}^k h_j$），严格数学形式应为 $\sum_{j=1}^k \exp(h_j)$。

</div>

{% details 展开证明：为什么 argmax(h_i - log(-log z_i)) 严格等于 Categorical(Softmax(h))？ %}

分三步完成严格证明：

**第一步：确认 $g_i = -\log(-\log z_i)$ 服从标准 $\text{Gumbel}(0, 1)$ 分布。**
对任意实数 $t \in \mathbb{R}$，其累积分布函数（CDF）为：

$$
\begin{aligned}
F_G(t) &= P\big(-\log(-\log z_i) \le t\big) \\
&= P\big(-\log z_i \ge e^{-t}\big) \\
&= P\big(z_i \le e^{-e^{-t}}\big) = \exp(-e^{-t})
\end{aligned}
$$

对 $t$ 求导得概率密度函数（PDF）：$f_G(t) = \exp\big(-(t + e^{-t})\big)$。

**第二步：计算平移变量 $x_i = h_i + g_i$ 的 CDF 与 PDF。**

$$
F_i(t) = P(h_i + g_i \le t) = \exp\!\big(-e^{-(t - h_i)}\big), \qquad f_i(t) = \exp\!\big(-(t - h_i) - e^{-(t - h_i)}\big)
$$

**第三步：积分求解索引 $m$ 胜出的概率 $P(\arg\max_i x_i = m)$。**
由于 $x_1, \dots, x_k$ 相互独立，固定 $x_m = t$，其余所有 $j \ne m$ 均小于 $t$ 的联合概率密度在 $t \in (-\infty, +\infty)$ 上积分：

$$
\begin{aligned}
P\big(x_m > \max_{j \ne m} x_j\big) &= \int_{-\infty}^{+\infty} f_m(t) \prod_{j \ne m} F_j(t) \, dt \\
&= \int_{-\infty}^{+\infty} e^{-(t - h_m)} e^{-e^{-(t - h_m)}} \prod_{j \ne m} e^{-e^{-(t - h_j)}} \, dt \\
&= \int_{-\infty}^{+\infty} e^{h_m} e^{-t} \exp\!\left(-e^{-t} \sum_{j=1}^{k} e^{h_j}\right) dt
\end{aligned}
$$

令 $Z = \sum_{j=1}^{k} e^{h_j}$，作变量代换 $u = e^{-t} \in (0, +\infty)$，则 $du = -e^{-t} dt$：

$$
\begin{aligned}
P\big(\arg\max_i x_i = m\big) &= e^{h_m} \int_{0}^{+\infty} e^{-Z u} \, du \\
&= e^{h_m} \left[ -\frac{1}{Z} e^{-Z u} \right]_{0}^{+\infty} = \frac{\exp(h_m)}{\sum_{j=1}^{k} \exp(h_j)} = \text{Softmax}(h)_m
\end{aligned}
$$

证毕。此外，Gumbel-Max 技巧还可自然推广为 **Gumbel-Top-$k$ 技巧**（Kool et al., ICML 2019, *Stochastic Beams and Where to Find Them*），用于在不放回抽样下直接抽取 $k$ 条高质量随机序列，实现随机束搜索（Stochastic Beam Search）。（延伸阅读：Tim Vieira, [Gumbel-Max Trick and Weighted Reservoir Sampling](https://timvieira.github.io/blog/post/2014/08/01/gumbel-max-trick-and-weighted-reservoir-sampling/)）

{% enddetails %}

讲义给出的 `GumbelSampler` 核心实现如下（完全省去了 `torch.softmax` 与 `torch.multinomial`）：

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

<div class="intuition-box">
<div class="box-label">生产级工程避坑：GumbelSampler 的两处隐蔽陷阱</div>

讲义代码清晰展示了核心机制，但直接投入生产推理引擎时需修正两个工程细节：

1. **数值边界保护**：`torch.rand` 采样区间为 $[0, 1)$，一旦恰好抽到 `0.0`，`-torch.log(0.0)` 会产生 `inf`，进而使 `-torch.log(inf)` 为 `-inf` 或引发 `NaN`。工程中应夹紧下界（如 `uniform_noise.clamp_(min=1e-10)`），或改用数值等价的**指数竞争法（Exponential Race）**：抽样 $E_i \sim \text{Exp}(1)$（`torch.empty_like(logits).exponential_()`），只需算 $\arg\max_i (h_i - \log E_i)$ 或在概率空间算 $\arg\max_i (p_i / E_i)$，少一次 `log` 调用。
2. **跨时间步独立性**：在自回归多步循环中，**绝不能在每个时间步复用同一个 `self.noise` 缓存**，否则同一位置上的词元每步都会叠加完全相同的随机偏置，破坏各步条件采样的统计独立性；正确做法是在每步（或异步流中预生成独立噪声缓冲区）重新生成噪声。

</div>

---

## 2. 束搜索（Beam Search）：近似动态规划与剪枝策略

贪心解码每一步只保留 1 个分支，一旦当前局部高概率词元在后续导致死胡同便无法回溯；穷举搜索保留全部 $V^t$ 条路径则指数爆炸。**束搜索（Beam Search）**处于二者之间，本质上是一种**带固定宽度限制的近似动态规划（Approximate Dynamic Programming）**。

### 2.1 算法流程与 $k = 2$ 完整推演

设束宽（Beam Size）为 $k$，算法按以下四步循环推进：

1. 初始化候选集合 $S = \{(\text{<BOS>}, 0.0)\}$；
2. 每步仅保留当前累计得分最高的 $k$ 条局部前缀序列；
3. 将这 $k$ 条前缀并行送入模型前向传播，各扩展出下一词元分布（共产生 $k \times V$ 个候选，可先在每条分支内取局部 top-$k$ 缩减为 $k^2$ 个候选）；
4. 从合并后的候选池中筛选全局得分最高的 $k$ 条路径，覆盖更新为新的 $S$。

![讲义 Slide 14：束宽 k=2 的 Beam Search 完整展开过程](assets/slides/lec07-decoding/slide-14.jpg)

下面将讲义第 14 页的逐步展开整理为精确的数值追踪表（$k = 2$，起始输入 `<BOS>`）：

| 时间步 | 待扩展前缀（累计概率） | 前向输出下一词条件概率（前 5 项） | 局部 top-2 扩展结果（联合概率） | 全局保留 top-2 束集合 $S$ |
| :---: | :--- | :--- | :--- | :--- |
| **Step 1** | `<BOS>` ($1.0$) | `I` (0.4), `We` (0.3), `He` (0.1), `She` (0.1), `They` (0.01) | `I` ($0.4$), `We` ($0.3$) | `I` ($0.4$), `We` ($0.3$) |
| **Step 2** | `I` ($0.4$) | `like` (0.4), `love` (0.4), `am` (0.1), `hate` (0.01), `want` (0.01) | `I like` ($0.4 \times 0.4 = 0.16$)<br>`I love` ($0.4 \times 0.4 = 0.16$) | **`I like` ($0.16$)**<br>**`I love` ($0.16$)**<br>（`We` 分支被整体淘汰） |
| **Step 2** | `We` ($0.3$) | `like` (0.4), `do` (0.3), `are` (0.2), `can` (0.01), `say` (0.01) | `We like` ($0.3 \times 0.4 = 0.12$)<br>`We do` ($0.3 \times 0.3 = 0.09$) | — |
| **Step 3** | `I like` ($0.16$) | `singing` (0.6), `song` (0.2), `shouting` (0.01), `going` (0.01), `dancing` (0.01) | `I like singing` ($0.16 \times 0.6 = 0.096$)<br>`I like song` ($0.16 \times 0.2 = 0.032$) | **`I like singing` ($0.096$)**<br>**`I love singing` ($0.080$)** |
| **Step 3** | `I love` ($0.16$) | `singing` (0.5), `dancing` (0.3), `you` (0.11), `going` (0.01), `it` (0.01) | `I love singing` ($0.16 \times 0.5 = 0.080$)<br>`I love dancing` ($0.16 \times 0.3 = 0.048$) | — |

从上述推演可以直观看到束搜索的**前瞻纠偏能力**：在 Step 2 中，`I like` 与 `I love` 并列 0.16；而在实际任务中，即便 Step 1 的次优前缀（如 `We`）起初落后，只要后续出现极高条件概率词元，它仍可能在 Step 2 反超 Step 1 的贪心前缀。

### 2.2 工程实现：对数概率、最小堆与 `EOS` 吸收态

在实际代码中直接连乘 $N$ 个 $(0, 1)$ 区间内的概率会迅速触发浮点下溢（例如 $0.1^{100} = 10^{-100}$，在 FP16 下当 $t \approx 8$ 就已归零）。因此工程实现统一在**对数概率空间**（Log-Probability Space）做加法，并用容量为 $k$ 的最小堆（`PriorityQueue`）维护全局 top-$k$：

```python
best_scores = []
add {[0], 0.0} to best_scores  # 0 is for beginning of sentence token

for i in 1 to max_length:
    new_seqs = PriorityQueue()  # 固定容量为 k 的最小堆，堆顶为当前最差分数
    for (candidate, s) in best_scores:
        if candidate[-1] is EOS:
            prob = all -inf
            prob[EOS] = 0       # 冻结已完成序列的分数，仅允许继续追加 EOS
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
    best_scores = new_seqs
```

代码中包含三处关键系统设计：

1. **为何每条分支只取局部 top-$k$？** 数学上，全局 top-$k$ 绝不可能包含某条分支内的第 $k+1$ 名（因为该分支内已有 $k$ 个更优扩展）。因此候选池规模从 $O(kV)$ 压缩至 $O(k^2)$，且堆维护复杂度仅为 $O(k^2 \log k)$。
2. **`EOS` 吸收态处理**：若某条候选序列已生成结束符 `EOS`，但其他分支尚未结束，将 `prob` 全部置为 $-\infty$、仅设 `prob[EOS] = 0`（因为 $\log 1 = 0$），既保证该路径继续留在同批次张量形状中参与排序，又防止其累计对数分数继续下降。
3. **批处理并行前向**：在 GPU 上并不会按伪代码逐条 `for candidate` 串行前向，而是将 $k$ 条分支打包为 batch size $= k$ 的张量一次前向（共享公共前缀的 KV Cache，参见 [Lecture 20 · PagedAttention](../lec20-pagedattention/) 的 Copy-on-Write 机制）。

{% details 展开分析：对数概率求和的长度偏置（Length Bias）与长度惩罚 %}

因为所有词元概率 $p(y_t \mid x, y_{<t}) \in (0, 1]$，每多生成一个词元，对数得分就会叠加一个**非正数** $\log p \le 0$。这会导致未经修正的束搜索系统性偏好更短的序列（提前生成 `EOS`）。

生产系统（如 Google NMT / Hugging Face `generate`）通常采用**长度归一化得分**（Length Penalty）比较不同长度的已完成假设：

$$
\text{Score}_{\text{norm}}(y) = \frac{1}{\text{LP}(y)} \sum_{t=1}^{|y|} \log P_\theta(y_t \mid x, y_{<t}), \qquad \text{LP}(y) = \left(\frac{5 + |y|}{5 + 1}\right)^{\alpha}
$$

其中 $\alpha > 0$（常见取 $0.6 \sim 1.0$）：$\alpha = 0$ 退化为无归一化，$\alpha = 1$ 近似按长度取平均对数似然，从而公平比较长短候选句。

{% enddetails %}

### 2.3 束搜索剪枝策略与多样性增强

经典束搜索在每一步固定扩展全部 $k$ 个分支，当某条领先路径已具有压倒性优势时，继续为明显落后的分支执行矩阵乘法纯属算力浪费。Freitag & Al-Onaizan（2017, *Beam Search Strategies for Neural Machine Translation*）提出了三类**动态剪枝（Pruning）策略**，在几乎不损 BLEU 的前提下收缩有效束宽：

| 剪枝策略 | 淘汰判定条件（设当前活跃候选集为 $C$） | 物理与数学含义 |
| :--- | :--- | :--- |
| **相对阈值剪枝（Relative Threshold Pruning）** | 概率空间：$\text{score}(\text{cand}) \le r_p \cdot \max_{c \in C}\{\text{score}(c)\}$（$0 < r_p < 1$） | 淘汰累计概率低于当前最优候选 $r_p$ 倍的弱分支；等价于对数空间 $\log \text{score}(\text{cand}) \le \max \log \text{score}(c) + \log r_p$ |
| **绝对阈值剪枝（Absolute Threshold Pruning）** | 对数概率空间：$\text{score}(\text{cand}) \le \max_{c \in C}\{\text{score}(c)\} - a_p$（$a_p > 0$） | 淘汰累计对数得分落后最优候选超过绝对间隔 $a_p$ 的分支（等价于概率比低于 $e^{-a_p}$） |
| **局部相对阈值剪枝（Relative Local Threshold Pruning）** | 将相对阈值仅作用于**当前单步**的词元得分 $p(y_t \mid \cdot) \le r_l \cdot \max_v p(v \mid \cdot)$ | 不看历史累计分，直接裁掉当前步概率远低于单步最优词元的低置信扩展，避免“好前缀带出离谱后缀” |

此外，束搜索生成的 $k$ 条最终序列往往高度同质化（仅在句尾若干词存在差异）。讲义指出一种简单有效的混合策略——**结合采样与束搜索（Combine Sample and Beam Search）**：

- **前若干步采用随机采样**（决定句首切入角度与高层语义走向）；
- **后续步骤切换回束搜索**（保证局部语法流畅度与高似然收束）。

该方法在几乎不增加推理复杂度的前提下，显著提升了生成序列的多样性（亦可结合第 1.4 节的 Gumbel-Top-$k$ 随机束搜索实现无放回多样化生成）。本节配套代码可参考官方 Notebook：[decoding.ipynb ↗](https://github.com/llmsystem/llmsys_code_examples/blob/main/decoding/decoding.ipynb)。

---

## 3. 投机解码（Speculative Decoding）：用并行验证突破自回归内存墙

### 3.1 为什么自回归解码极慢？硬件 Roofline 视角

自回归生成要求逐词串行执行：为了生成 `"Once upon a time there ..."`，模型必须先输入 `"Once upon"` 前向一次得到 `"a"`，再拼接成 `"Once upon a"` 前向一次得到 `"time"`，如此往复。对于百亿至千亿参数的大模型，**每个 token 的生成延迟可达数十至数百毫秒**；生成 $N$ 个 token 必须串行执行 $N$ 次完整的 target LLM 前向传播。

但硬件层面的根源并不仅仅是「串行步数多」，更在于**单步自回归解码严重受限于 HBM 显存带宽（Memory-Bandwidth Bound）**：

<div class="formula-card">
<div class="box-label">算术强度对比 · 自回归单步生成（B=1）vs. 并行验证 N 个草稿 Token</div>

设模型稠密参数量为 $\Phi$，采用 BF16/FP16（每参数 2 Bytes）。线性投影层的总权重体积为 $2\Phi\text{ Bytes}$：

- **生成 1 个 token**：需从 HBM 完整读取 $2\Phi\text{ Bytes}$ 权重，仅执行约 $2\Phi\text{ FLOPs}$ 矩阵–向量乘（GEMV），算术强度为：
  $$
  I_{\text{decode}}(1) \approx \frac{2\Phi\text{ FLOPs}}{2\Phi\text{ Bytes}} = 1\;\text{FLOP/Byte}
  $$
- **单步并行验证 $N$ 个草稿 token**：权重同样只从 HBM 读取**一次**（$2\Phi\text{ Bytes}$），矩阵–矩阵乘（GEMM）执行约 $2N\Phi\text{ FLOPs}$，算术强度提升为：
  $$
  I_{\text{verify}}(N) \approx \frac{2N\Phi\text{ FLOPs}}{2\Phi\text{ Bytes}} = N\;\text{FLOPs/Byte}
  $$

以 NVIDIA H100 SXM 为例（FP16 Tensor Core 峰值算力 $\approx 989\text{ TFLOPS}$，HBM3 带宽 $\approx 3.35\text{ TB/s}$），硬件 Roofline 拐点高达：

$$
I_{\text{ridge}} = \frac{989\text{ TFLOPS}}{3.35\text{ TB/s}} \approx 295\;\text{FLOPs/Byte}
$$

当 $N = 4 \sim 8 \ll 295$ 时，并行验证 $N$ 个 token 仍然处于内存带宽受限区——**验证 $N$ 个 token 的墙钟时间（Wall-Clock Time）几乎与生成 1 个 token 相同！**

</div>

#### 动手实验：定量感受单流自回归解码的 HBM 带宽天花板

使用下方模拟器验证上述 Roofline 结论：在 `B=1` 单流解码下，即使忽略注意力 KV Cache 读取与 kernel 启动延迟，仅搬运权重就锁死了生成速率上限。

- **观察 1（FP16 70B 的物理延迟底线）**：将参数量设为 `70B`、位宽设为 `16-bit`，观察单张 H100 的理论极限仅约 `23.9 tok/s`（单 token 至少 ~`42 ms`）；此时 GPU 超过 99% 的 Tensor Core 算力处于空闲状态。
- **观察 2（投机解码 vs. 量化压缩的互补性）**：将位宽降至 `4-bit`（Group Size = 128），单步带宽上限提升至 ~`90+ tok/s`。思考：如果在 4-bit 量化权重之上再叠加投机解码（一次前向并行验证 $N=4\sim 8$ 个草稿 token），为何仍能获得近乎正交的额外加速？（更多量化细节见 [Lecture 16 · 模型量化基础](../lec16-quantization1/)）

<div class="interactive-widget" data-widget="llmsys-quant-sim"></div>

### 3.2 投机解码演进脉络与 Draft-then-Verify 核心机制

为了把自回归解码中闲置的 GPU 并行算力变现为延迟下降，学术界与工业界自 2018 年起演化出一套完整的 **Draft-then-Verify**（起草–验证）技术谱系（引自 ACL 2024 Findings 综述）：

| 时间 | 代表工作 | 核心创新 |
| :--- | :--- | :--- |
| **2018** | **Blockwise Decoding**（Google, Stern et al.） | 首次提出 Draft-then-Verify 范式，使用专门训练的多步预测头并行起草 |
| **2021** | **Aggressive Decoding**（Microsoft / PKU） | 面向机器翻译的激进并行草稿解码 |
| **2022.03** | **Speculative Decoding**（Xia et al., EMNLP 2023） | 正式提出「投机解码」概念，采用独立非自回归小模型（NAT）作为草稿器 |
| **2022.11** | **Speculative Decoding**（Google, Leviathan et al., ICML 2023） | 使用现成小型自回归 LM 起草，并提出**严格无损**的随机核采样验证算法 |
| **2023.02** | **Speculative Sampling**（DeepMind, Chen et al.） | 同期独立将无损拒绝采样应用于大规模 LLM 推理加速 |
| **2023.04–09** | **BiLD / LLMA / SpecInfer / Assistant Generation / SpecTr / Medusa / Draft & Verify** | 树状验证（SpecInfer）、免独立草稿模型的多头起草（Medusa）、多草稿最优传输（SpecTr）与分层投机（StagedSpec）全面开花 |

标准投机解码（Leviathan et al., ICML 2023）包含两个协同模型与三步执行闭环：

- **草稿模型（Draft Model，$f_{\text{draft}}$）**：参数量远小于目标模型（例如 7B/70B 或 1B/70B），单步前向极快。
- **目标模型（Target Model，$f_{\text{target}}$）**：最终需要保障输出质量的超大 LLM。

**单轮执行闭环（设草稿步数为 $N$，或记作 $k$）**：

1. **快速起草（Autoregressive Drafting）**：草稿模型从当前已确认前缀 $x$ 出发，连续自回归生成 $N$ 个候选词元：
   $$
   y_{1:N} = (y_1, y_2, \dots, y_N) \sim f_{\text{draft}}(\cdot \mid x)
   $$
2. **单步并行验证（Parallel Validation）**：将前缀 $x$ 与 $N$ 个草稿词元一并送入目标模型。借助 **因果注意力掩码（Causal Attention Mask）**，目标模型在**一次前向传播**中即可同时算出所有 $N+1$ 个位置的真实条件分布：
   $$
   f_{\text{target}}(\cdot \mid x),\; f_{\text{target}}(\cdot \mid x, y_1),\; \dots,\; f_{\text{target}}(\cdot \mid x, y_{1:N})
   $$
3. **校验接受与回退修正（Accept / Reject & Recover）**：从左至右逐位检验 $y_1, \dots, y_N$：
   - **全部通过**：一次接受全部 $N$ 个草稿词元，且白嫖目标模型在最后一个位置 $f_{\text{target}}(\cdot \mid x, y_{1:N})$ 算出的第 $N+1$ 个**额外奖励词元（Bonus Token）**——一轮前向最多推进 $N+1$ 个词元；
   - **在第 $r$ 位拒绝**：保留前 $r-1$ 个已接受词元 $y_{1:r-1}$，丢弃 $y_r, \dots, y_N$ 及对应的草稿/目标 KV Cache 尾部，并直接利用目标模型在位置 $r$ 已算好的分布 $f_{\text{target}}(\cdot \mid x, y_{1:r-1})$ 生成正确的第 $r$ 个词元，随后进入下一轮起草。因此，**即使第 1 个草稿词就被拒绝，每轮也至少推进 1 个词元**，保证严格收敛。

### 3.3 验证准则：Top-K 宽松校验 vs. 严格无损拒绝采样

投机解码的验证准则分为两类——讲义先以直观的 **Top-K 校验**引出思想，而工业界 LLM 部署（保证输出分布与单跑大模型完全一致）普遍采用 **修正拒绝采样（Modified Rejection Sampling）**：

<div class="compare-grid">
  <div class="compare-card">
    <h4>1. Top-K 校验（讲义 Slides 31–32 / SpecDec）</h4>
    <p>若草稿词元落在目标模型当前步预测的 Top-K 集合内即接受：</p>
    <p>$$y_i \in \text{TopK}\!\left(f_{\text{target}}(\cdot \mid x, y_{1:i-1})\right)$$</p>
    <p>当 $K=1$ 时退化为严格贪心匹配（与目标模型贪心解码逐词完全一致）；当 $K > 1$（宽松校验）时接受率更高、速度更快，但输出分布允许略微偏离目标模型（如翻译任务中 BLEU 甚至可能微升）。</p>
  </div>
  <div class="compare-card">
    <h4>2. 严格无损投机采样（Leviathan et al. ICML 2023）</h4>
    <p>记目标分布 $p(y) = f_{\text{target}}(y \mid x, y_{<i})$，草稿分布 $q(y) = f_{\text{draft}}(y \mid x, y_{<i})$。对草稿词 $y_i \sim q$：</p>
    <p>• 以概率 $\min\!\left(1, \frac{p(y_i)}{q(y_i)}\right)$ <strong>接受</strong>；</p>
    <p>• 若<strong>拒绝</strong>，则从残差分布 $p'(y) = \text{norm}\big(\max(0, p(y) - q(y))\big)$ 重新采样。</p>
    <p>数学保证：最终输出的边缘分布<strong>严格等于 $p(y)$</strong>，零质量损失！</p>
  </div>
</div>

{% details 展开证明：为什么修正拒绝采样能保证输出分布严格等于目标模型 p(y)？ %}

固定任意位置前缀，简记目标模型概率为 $p(y)$，草稿模型概率为 $q(y)$（满足 $\sum_y p(y) = \sum_y q(y) = 1$）。记草稿生成的随机变量为 $Y_{\text{draft}} \sim q$，最终输出的随机变量为 $Y$。

**第一步：计算单步总接受率 $\beta$。**

$$
\beta = \sum_{y} q(y) \cdot \min\!\left(1, \frac{p(y)}{q(y)}\right) = \sum_{y} \min\big(q(y), p(y)\big)
$$

因此总拒绝概率为：

$$
1 - \beta = 1 - \sum_{y} \min\big(q(y), p(y)\big) = \sum_{y} \Big(p(y) - \min\big(q(y), p(y)\big)\Big) = \sum_{y} \max\big(0, p(y) - q(y)\big)
$$

**第二步：验证残差分布 $p'(y)$ 的归一化因子恰好等于 $1 - \beta$。**

$$
p'(y) = \frac{\max\big(0, p(y) - q(y)\big)}{\sum_{z} \max\big(0, p(z) - q(z)\big)} = \frac{\max\big(0, p(y) - q(y)\big)}{1 - \beta}
$$

**第三步：由全概率公式计算输出特定词元 $y$ 的边缘概率 $P(Y = y)$。**
输出 $y$ 只有两种互斥途径：（a）草稿选中 $y$ 且被接受；（b）草稿（无论选中何词）被拒绝，随后残差重采样选中 $y$：

$$
\begin{aligned}
P(Y = y) &= P(Y_{\text{draft}} = y \text{ 且接受}) + P(\text{拒绝}) \cdot p'(y) \\
&= q(y) \min\!\left(1, \frac{p(y)}{q(y)}\right) + (1 - \beta) \cdot \frac{\max\big(0, p(y) - q(y)\big)}{1 - \beta} \\
&= \min\big(q(y), p(y)\big) + \max\big(0, p(y) - q(y)\big) \\
&= p(y)
\end{aligned}
$$

最后一行的恒等式对任意实数 $p, q$ 均成立：若 $p \le q$，左边 $= p + 0 = p$；若 $p > q$，左边 $= q + (p - q) = p$。

由数学归纳法沿序列时间步递推，整条输出序列的联合分布与直接从目标模型 $f_{\text{target}}$ 采样**逐比特统计等价**。同时可以看出，单步接受率 $\beta = 1 - D_{\text{TV}}(p, q)$，其中 $D_{\text{TV}}(p, q) = \frac{1}{2}\sum_y |p(y) - q(y)|$ 正是两个分布的**总变差距离（Total Variation Distance）**——草稿模型与目标模型对齐越好，$D_{\text{TV}}$ 越小，接受率越高。

{% enddetails %}

### 3.4 性能建模、草稿长度 $N$ 权衡与模型对齐

在工程部署中，如何选择草稿步数 $N$ 以及如何挑选草稿模型，取决于**期望接受长度**与**草稿相对开销**之间的定量博弈。

<div class="formula-card">
<div class="box-label">定量性能模型 · 期望推进词数与端到端理论加速比</div>

设草稿词元在每一步的平均独立接受率为 $\alpha \in (0, 1)$，草稿模型单步前向耗时与目标模型单步验证耗时的比值为 $c = T_{\text{draft}} / T_{\text{target}}$。则：

1. **单轮期望生成的有效词元数**（含接受的草稿词 + 1 个修正词或奖励词）：
   $$
   \mathbb{E}[\tau] = \frac{1 - \alpha^{N+1}}{1 - \alpha}
   $$
2. **单轮总耗时**（忽略小 $N$ 时并行验证相对单步生成的微小增量）：$T_{\text{round}} \approx (c N + 1) T_{\text{target}}$。
3. **相对纯目标模型自回归解码的期望墙钟加速比**：
   $$
   \text{Speedup}(\alpha, N, c) = \frac{\mathbb{E}[\tau] \cdot T_{\text{target}}}{(c N + 1) T_{\text{target}}} = \frac{1 - \alpha^{N+1}}{(1 - \alpha)(c N + 1)}
   $$

</div>

{% details 展开推导：期望推进词数 $\mathbb{E}[\tau] = \frac{1 - \alpha^{N+1}}{1 - \alpha}$ 的截断几何分布计算 %}

一轮验证结束后，推进的有效词元数 $\tau$ 取值范围为 $\{1, 2, \dots, N+1\}$：

- $\tau = k$（$1 \le k \le N$）：意味着前 $k-1$ 个草稿词被接受、第 $k$ 个被拒绝（随后目标模型生成第 $k$ 个修正词），概率为 $P(\tau = k) = \alpha^{k-1}(1 - \alpha)$；
- $\tau = N+1$：意味着全部 $N$ 个草稿词被接受，额外获得第 $N+1$ 个奖励词，概率为 $P(\tau = N+1) = \alpha^N$。

利用尾部概率求和公式 $\mathbb{E}[\tau] = \sum_{k=1}^{N+1} P(\tau \ge k)$（这里 $P(\tau \ge k) = \alpha^{k-1}$，表示至少前 $k-1$ 个草稿词全部通过）：

$$
\mathbb{E}[\tau] = \sum_{k=1}^{N+1} \alpha^{k-1} = 1 + \alpha + \alpha^2 + \dots + \alpha^N = \frac{1 - \alpha^{N+1}}{1 - \alpha}
$$

**数值直觉**：若 $\alpha = 0.8$、$c = 0.05$（草稿模型比大模型快 20 倍）：
- $N = 4$：$\mathbb{E}[\tau] = \frac{1 - 0.8^5}{0.2} = 3.36$，加速比 $= \frac{3.36}{0.2 + 1} = \mathbf{2.80\times}$；
- $N = 8$：$\mathbb{E}[\tau] = \frac{1 - 0.8^9}{0.2} = 4.33$，加速比 $= \frac{4.33}{0.4 + 1} = \mathbf{3.09\times}$；
- $N = 20$：$\mathbb{E}[\tau] \approx 4.95$，但草稿串行耗时涨到 $cN = 1.0$，加速比反而跌回 $\frac{4.95}{2.0} = \mathbf{2.48\times}$！

{% enddetails %}

上述公式精确解释了讲义总结的两大工程权衡：

1. **如何选择草稿步数 $N$？**
   - **大 $N$ 的收益**：理论上界 $\lim_{N\to\infty}\mathbb{E}[\tau] = \frac{1}{1-\alpha}$，能充分释放高接受率场景的并行验证红利。
   - **大 $N$ 的代价**：遇到至少一次拒绝的概率 $1 - \alpha^N$ 迅速逼近 1，导致拒绝后的无效计算开销增大；同时单次并行验证需要在大词表 $V$ 上同时计算 $N+1$ 组 Softmax（触发 logits 张量 $(B, N+1, V)$ 的显存瓶颈）；并且过大的 $N$ 会拉长草稿起草的停顿周期，损害聊天机器人等流式应用的实时交互平滑度。
   - **经验甜点**：工业界最常用的草稿长度为 **$N = 4$ 或 $N = 8$**。
2. **草稿–目标对齐（Alignment Considerations）**：
   - 当草稿模型的拒绝率低（$\alpha$ 逼近 1）时，称二者**对齐良好（Well-Aligned）**。一旦频繁拒绝，起草成本无法摊销，加速效果将被直接抵消甚至负优化。
   - **同家族配对**（Same-Family Draft–Target Pairs）是最佳实践（例如相同分词器、架构与对齐训练流程的大/小尺寸模型），可最大限度缩小 $D_{\text{TV}}(p, q)$。

### 3.5 实验验证：生成质量与延迟–吞吐双赢

讲义第 39–40 页引用了 Xia et al.（EMNLP 2023 Findings, [Speculative Decoding](https://aclanthology.org/2023.findings-emnlp.257.pdf)）在 WMT 机器翻译四项基准上的系统实测，验证了投机解码在**不损 BLEU 甚至微幅提升**的前提下大幅提速。

**表：Transformer-base 与 12+2 Transformer-base 在四个翻译方向上的速度与 BLEU 对比（讲义 Slide 39 全量数据）**

| 模型与解码方法 | EN→DE Speed | EN→DE BLEU | DE→EN Speed | DE→EN BLEU | EN→RO Speed | EN→RO BLEU | RO→EN Speed | RO→EN BLEU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Transformer-base (b=5)` | 1.0× | 28.89 | 1.0× | 32.53 | 1.0× | 34.96 | 1.0× | 34.86 |
| `Transformer-base (b=1)` | 1.1× | 28.73 | 1.1× | 32.18 | 1.1× | 34.83 | 1.1× | 34.65 |
| `Blockwise Decoding (k=10)` | 1.9× | 28.73 | 2.0× | 32.18 | 1.4× | 34.83 | 1.4× | 34.65 |
| `Blockwise Decoding (k=25)` | 1.6× | 28.73 | 1.7× | 32.18 | 1.2× | 34.83 | 1.2× | 34.65 |
| `SpecDec (k=10)` | 4.2× | 28.90 | 4.6× | **32.61** | 3.9× | 35.29 | 4.1× | 34.88 |
| `SpecDec (k=25)` | **5.1×** | **28.93** | **5.5×** | 32.55 | **4.6×** | **35.45** | **4.8×** | **35.03** |
| `12+2 Transformer-base (b=5)` | 1.0× | **29.13** | 1.0× | 32.45 | 1.0× | 34.93 | 1.0× | 34.80 |
| `12+2 Transformer-base (b=1)` | 1.1× | 28.99 | 1.1× | 32.08 | 1.1× | 34.79 | 1.1× | 34.55 |
| `Blockwise Decoding (k=10)` | 1.6× | 28.99 | 1.7× | 32.08 | 1.2× | 34.79 | 1.2× | 34.55 |
| `Blockwise Decoding (k=25)` | 1.4× | 28.99 | 1.5× | 32.08 | 1.1× | 34.79 | 1.1× | 34.55 |
| `SpecDec (k=10)` | 2.7× | 29.08 | 3.0× | 32.40 | 2.3× | **35.12** | 2.4× | 34.85 |
| `SpecDec (k=25)` | **3.0×** | **29.13** | **3.3×** | **32.48** | **2.5×** | 35.07 | **2.6×** | **34.91** |

**关键数据解读**：
- 在标准 `Transformer-base`（6+6 层）上，`SpecDec (k=25)` 取得 **4.6×–5.5×** 加速，且全部四个语向 BLEU 均超越甚至略高于 `b=5` 束搜索基线（例如 EN→RO 从 34.96 升至 35.45）。
- 在深编码器–浅解码器架构 `12+2 Transformer-base` 上，由于原解码器本身已极浅，投机解码的相对加速比收缩至 **2.5×–3.3×**，但依然大幅领先 Blockwise Decoding（1.1×–1.7×）。

![讲义 Slide 40：WMT14 EN→DE 不同批大小下的延迟–吞吐曲线对比（AR vs. SpecDec）](assets/slides/lec07-decoding/slide-40.jpg)

如上图（Figure 5）所示，在不同批大小（Batch Size = 1, 4, 8, 16, 32, 64）下：
- **标准自回归（AR）**：批大小从 1 增至 64 时，吞吐量仅从 ~5 samples/s 升至 ~90 samples/s，而单批延迟从 ~220 ms 急剧恶化至 ~710 ms；
- **投机解码（SpecDec）**：批大小从 1 增至 32 时，单批延迟始终维持在 ~45 ms 到 ~135 ms 之间，而系统吞吐量一路攀升至 **~240 samples/s**——在相同批大小下实现了**延迟压降 4–5 倍且吞吐翻倍以上**的帕累托最优突破。

---

## 4. 前沿进阶：EAGLE 特征级投机解码与树状注意力

标准投机解码在工业落地时面临两大痛点：（1）并非所有目标大模型都有现成且对齐良好的同家族小模型（例如 LLaMA2-7B / Vicuna-7B 本身已是家族最小尺寸）；（2）独立小模型在离散 token 空间做自回归，很难精准拟合大模型的深层语义表征，导致接受率存在天花板。**EAGLE（Extrapolation Algorithm for Greater Language-model Efficiency）**通过将起草过程搬到**特征空间**并引入**树状注意力**，一举破解了这两个瓶颈。

### 4.1 核心洞察：为什么预测「末层特征」比预测「下一词元」更简单？

回顾一个标准 LLM 处理输入 `How`, `can`, `I` 的前向过程：

```text
Token:      How      can      I
             │        │       │
          [Embedding (目标模型冻结)]
             │        │       │
Embedding: e_How    e_can    e_I
             │        │       │
          [Transformer 主干 (L 层，极重)]
             │        │       │
末层特征:   f_How    f_can    f_I        ◀── EAGLE 直接在此连续隐空间自回归预测！
             │        │       │
          [LM Head (目标模型冻结)]
             │        │       │
          [Sampling]
             │        │       │
输出词元:    can       I     help
```

EAGLE 的第一性观察在于：**目标 LLM 最后一个 Transformer 层输出的连续特征向量 $f_t$（LM Head 之前）比离散的下一个 token 更具规律性、更容易预测**。原因有二：

1. **信息密度与平滑性**：离散 token 只是经过 `LM Head` 投影并 `Sampling` 坍缩后的单个 ID，丢失了大量语义上下文与概率分布结构；而连续隐状态 $f_t \in \mathbb{R}^d$ 保留了目标模型深层网络提炼出的完整语义流形。
2. **零独立草稿模型依赖**：EAGLE 直接**复用目标模型已冻结的 `Embedding` 层与 `LM Head`**，中间仅需训练一个极其轻量的**单层 Transformer**（Single Transformer Layer）作为草稿头，参数量极小且天然与任意目标模型共享词表和语义空间。

### 4.2 EAGLE 架构与「移位词嵌入 + 末层特征」融合机制

如果草稿头仅仅依靠历史特征序列 $(f_1, f_2, \dots, f_i)$ 预测下一个特征 $f_{i+1}$，会出现一个致命缺陷——**采样不确定性（Sampling Uncertainty）**。

以讲义第 46 页的例子说明：给定前缀 `"I"`，目标模型产生的特征 $f_I$ 同时赋予 `"am"` 和 `"always"` 较高概率，但在实际采样时只会掷骰子选中其中一个分支：

```text
        ┌──▶ "am"     ──▶ "excited" / "ready"    (× "begin" 语法非法，绝不能出现！)
"I" ────┤
        └──▶ "always" ──▶ "begin"   / "look"
```

如果草稿模型只看到 $f_I$ 而不知道这一步究竟采样出了 `"am"` 还是 `"always"`，就无法判断下一步的特征究竟该导向 `"excited/ready"` 还是 `"begin/look"`。

**EAGLE 的精妙解法**：将**后移一位的已采样词元嵌入（Shifted Token Embedding）**与**前一步的末层特征**拼接（经线性降维后）共同输入单层 Transformer：

$$
\hat{f}_{i+1} = \text{Draft\_Model}\!\left(T_{2:i+1},\; F_{1:i}\right), \qquad \text{其中 } T_{2:i+1} = (e_2, \dots, e_{i+1}),\; F_{1:i} = (f_1, \dots, f_i)
$$

![讲义 Slide 45：EAGLE 特征级自回归与多分支草稿树生成总览](assets/slides/lec07-decoding/slide-45.jpg)

对照上图追踪 `"How can"` 之后的完整起草流：
1. 目标模型已完成 `"How"`, `"can"` 的前向计算，产出精确末层特征 $f_{\text{How}}, f_{\text{can}}$，并采样出 `"can"`, `"I"`；
2. **第 1 步特征起草**：EAGLE 单层 Transformer 接收配对输入 $(f_{\text{How}}, e_{\text{can}})$ 与 $(f_{\text{can}}, e_I)$，输出预测特征 $\hat{f}_I$；将 $\hat{f}_I$ 送入冻结的 `LM Head + Sampling`，不仅采样 1 个词，而是扩展出多个高概率候选分支——例如 `"make"` 与 `"help"`；
3. **第 2 步树状扩展**：将刚预测出的特征 $\hat{f}_I$ 分别与两个候选词嵌入配对——$(\hat{f}_I, e_{\text{make}})$ 产出 $\hat{f}_{\text{make}}$ 进而采样出 `"a"` / `"our"`；$(\hat{f}_I, e_{\text{help}})$ 产出 $\hat{f}_{\text{help}}$ 进而采样出 `"with"` / `"you"`；
4. 由此在极低算力开销下构建出一棵**多路候选草稿树（Draft Tree）**，大幅提高至少有一条长路径命中目标模型分布的概率。

### 4.3 高效并行验证：树状注意力掩码（Tree Attention）

生成包含多条分支的草稿树后，如何让目标 LLM 在**仅仅一次前向传播**中同时验证树上所有候选路径，且保证兄弟分支之间互不干扰？答案是 **Tree Attention（树状注意力）**：将二维草稿树按层序（或拓扑序）**展平为一维 token 序列**，并构造对应的**树状因果注意力掩码**。

![讲义 Slide 47：将草稿树展平为一维序列并施加 Tree Attention 掩码](assets/slides/lec07-decoding/slide-47.jpg)

以讲义第 47 页的草稿树为例，展平序列为 `[How, can, I, make, help, a, our, with, you]`（共 9 个 token），每个节点**只能关注自身及其在树上的祖先节点**，严禁跨分支关注兄弟节点（如 `help` 不能看到 `make`，`with` 只能看到 `How, can, I, help, with` 而不能看到 `make, a, our`）：

| Query \ Key | `How` (0) | `can` (1) | `I` (2) | `make` (3) | `help` (4) | `a` (5) | `our` (6) | `with` (7) | `you` (8) | 对应真实树路径 | 逻辑 `pos_id` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`How` (0)** | **1** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | `How` | 0 |
| **`can` (1)** | **1** | **1** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | `How can` | 1 |
| **`I` (2)** | **1** | **1** | **1** | 0 | 0 | 0 | 0 | 0 | 0 | `How can I` | 2 |
| **`make` (3)** | **1** | **1** | **1** | **1** | 0 | 0 | 0 | 0 | 0 | `How can I make` | **3** |
| **`help` (4)** | **1** | **1** | **1** | 0 | **1** | 0 | 0 | 0 | 0 | `How can I help` | **3** |
| **`a` (5)** | **1** | **1** | **1** | **1** | 0 | **1** | 0 | 0 | 0 | `How can I make a` | **4** |
| **`our` (6)** | **1** | **1** | **1** | **1** | 0 | 0 | **1** | 0 | 0 | `How can I make our` | **4** |
| **`with` (7)** | **1** | **1** | **1** | 0 | **1** | 0 | 0 | **1** | 0 | `How can I help with` | **4** |
| **`you` (8)** | **1** | **1** | **1** | 0 | **1** | 0 | 0 | 0 | **1** | `How can I help you` | **4** |

<div class="intuition-box">
<div class="box-label">底层实现关键细节：树状验证中的位置编码（Position IDs）</div>

仔细观察上表最右侧的 `pos_id` 列：展平后 `help` 位于数组索引 4，但在逻辑句子 `"How can I help"` 中它是第 4 个词（0-indexed 为 `pos_id = 3`），与兄弟节点 `make` 共享相同的 `pos_id = 3`；同理，第三层全部叶子节点 `a / our / with / you` 都必须被赋予 **`pos_id = 4`**，而不是展平下标 `5, 6, 7, 8`！

若直接按展平数组下标施加 RoPE 旋转位置编码，目标模型看到的相对距离会彻底错乱，导致树状验证的 logits 与真实串行前向完全不一致。

</div>

### 4.4 EAGLE 训练目标、MT-Bench 实测与后续演进（EAGLE-2 / EAGLE-3）

EAGLE 仅训练轻量级的草稿模型（单层 Transformer + 特征拼接映射层），**目标 LLM 的所有权重（Embedding、Transformer 主干、LM Head）完全冻结**。训练采用自回归联合损失，同时约束**特征回归精度**与**词表分布对齐度**：

<div class="formula-card">
<div class="box-label">EAGLE 联合训练损失函数（Slides 48–49）</div>

$$
\mathcal{L} = \mathcal{L}_{\text{reg}} + w_{\text{cls}} \mathcal{L}_{\text{cls}}
$$

1. **特征级回归损失（Smooth L1 Loss）**：直接拉近预测末层特征 $\hat{f}_{i+1}$ 与目标模型真实末层特征 $f_{i+1}$：
   $$
   \hat{f}_{i+1} = \text{Draft\_Model}(T_{2:i+1}, F_{1:i}), \qquad \mathcal{L}_{\text{reg}} = \text{Smooth L1}\big(f_{i+1},\; \hat{f}_{i+1}\big)
   $$
2. **分布级分类损失（Soft Cross-Entropy Loss）**：将真实特征与预测特征分别送入冻结的 `LM Head` 计算词表概率分布，令二者分布对齐：
   $$
   p_{i+2} = \text{Softmax}\big(\text{LM\_head}(f_{i+1})\big), \qquad \hat{p}_{i+2} = \text{Softmax}\big(\text{LM\_head}(\hat{f}_{i+1})\big)
   $$
   $$
   \mathcal{L}_{\text{cls}} = \text{Cross\_Entropy}\big(p_{i+2},\; \hat{p}_{i+2}\big) = -\sum_{v=1}^{V} p_{i+2}(v) \log \hat{p}_{i+2}(v)
   $$

</div>

{% details 展开推导：Smooth L1 损失形式与软交叉熵的 KL 散度等价性 %}

1. **为什么特征回归选用 Smooth L1（Huber）而非纯 L2（MSE）？**
   记特征误差分量 $e = f_{i+1} - \hat{f}_{i+1}$，Smooth L1 定义为：
   $$
   \text{Smooth L1}_\delta(e) = \begin{cases} \frac{1}{2\delta} e^2, & |e| < \delta \\ |e| - \frac{1}{2}\delta, & |e| \ge \delta \end{cases}
   $$
   LLM 末层隐藏状态往往存在幅度极大的离群通道（Outlier Features，详见 [Lecture 16 · 模型量化基础](../lec16-quantization1/)）。纯 L2 损失的梯度为 $2e$，会被少数离群通道主导甚至引发梯度爆炸；Smooth L1 在小误差区保持二阶平滑收敛，在大误差区梯度截断为常数 $\pm 1$，对离群值天然鲁棒。
2. **为什么 $\mathcal{L}_{\text{cls}}$ 本质是在最小化前向 KL 散度？**
   展开目标分布 $p_{i+2}$ 与草稿分布 $\hat{p}_{i+2}$ 之间的 KL 散度：
   $$
   D_{\text{KL}}\big(p_{i+2} \,\|\, \hat{p}_{i+2}\big) = \sum_{v=1}^{V} p_{i+2}(v) \log \frac{p_{i+2}(v)}{\hat{p}_{i+2}(v)} = \underbrace{-\sum_{v=1}^{V} p_{i+2}(v) \log \hat{p}_{i+2}(v)}_{\mathcal{L}_{\text{cls}}} - \underbrace{H(p_{i+2})}_{\text{常量（目标模型冻结）}}
   $$
   因为目标模型冻结，$p_{i+2}$ 及其香农熵 $H(p_{i+2})$ 对草稿模型参数梯度为零，故最小化软标签交叉熵 $\mathcal{L}_{\text{cls}}$ 严格等价于最小化 $D_{\text{KL}}(p_{i+2} \| \hat{p}_{i+2})$。结合第 3.3 节 Pinsker 不等式 $D_{\text{TV}}(p, q) \le \sqrt{\frac{1}{2} D_{\text{KL}}(p \| q)}$，压低 $\mathcal{L}_{\text{cls}}$ 直接给出单步接受率 $\beta = 1 - D_{\text{TV}}(p, q)$ 的下界保障！

{% enddetails %}

![讲义 Slide 50：MT-Bench 上 EAGLE 与主流加速方法的端到端加速比对比](assets/slides/lec07-decoding/slide-50.jpg)

**表：MT-Bench 基准六款主流模型上的解码加速比全量对比（讲义 Slide 50 数据）**

| 目标模型 | Vanilla | Lookahead | Medusa | Speculative Sampling | DistillSpec | **EAGLE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vicuna 7B** | 1.00× | — | 1.97× | N/A | — | **2.90×** |
| **Vicuna 13B** | 1.00× | — | 1.92× | N/A | — | **3.07×** |
| **Vicuna 33B** | 1.00× | — | 1.94× | 1.12× | 1.27× | **2.95×** |
| **LLaMA2-Chat 7B** | 1.00× | 1.64× | — | N/A | — | **2.78×** |
| **LLaMA2-Chat 13B** | 1.00× | 1.51× | — | N/A | — | **3.03×** |
| **LLaMA2-Chat 70B** | 1.00× | 1.45× | — | 1.88× | 2.13× | **3.01×** |

从实测数据可提炼两条核心系统结论：
- **跨规模稳定 ~3× 无损提速**：从 7B 到 70B，EAGLE 均稳定实现 **2.78×–3.07×** 加速，大幅领先 Lookahead（1.45×–1.64×）、Medusa（1.92×–1.97×）与 DistillSpec（1.27×–2.13×）。
- **无小模型依赖优势**：在 7B / 13B 模型上，经典 Speculative Sampling 因缺乏更小的同家族草稿模型而标记为 `N/A`；EAGLE 仅需附加轻量单层草稿头即可通用部署。

**后续演进（Slide 51）**：
- **EAGLE-2**：针对初代 EAGLE 静态固定树拓扑的算力浪费问题，利用草稿模型置信度对接受率的强相关性，**动态剪枝草稿树中的低置信度分支**，在同等验证 token 预算下构造上下文自适应草稿树，进一步提升接受长度。
- **EAGLE-3**：将方法扩展到**更大规模训练数据**（并在架构上突破纯末层特征回归瓶颈，融合目标模型多层隐状态直接预测词元并引入训练期多步自回归模拟），将大模型的无损投机加速推向更高上限。

---

## 5. 本讲收束、配套代码与工程自测

<div class="takeaway">

**本讲核心收束**
- **基础解码与高效采样**：穷举解码复杂度为 $O(V^N)$。贪心解码可直接对 logits 取 `argmax` 跳过 Softmax；随机采样借助温度 $T$ 与 Top-k / Top-p 截断平衡质量与多样性，并可通过 **Gumbel-Max 技巧**绕过显式 Softmax 归一化直接完成离散抽样。
- **束搜索（Beam Search）**：以近似动态规划维护 top-$k$ 局部序列，工程上通过对数概率防下溢、最小堆降排序复杂度、`EOS` 吸收态对齐批形状，并可叠加相对/绝对/局部剪枝或「先采样后束搜索」提升效率与多样性。
- **投机解码（Speculative Decoding）**：直击自回归单步生成受限于 HBM 带宽的物理瓶颈，用小模型快速起草 $N$ 个 token、大模型通过因果注意力在**单次前向**并行验证；配合修正拒绝采样实现数学严格无损加速（常用 $N = 4, 8$，同家族模型对齐最关键）。
- **EAGLE 特征级加速**：复用目标模型冻结的 `Embedding` 与 `LM Head`，以单层 Transformer 融合「移位词嵌入 + 末层特征」在连续特征空间自回归起草，并通过 **Tree Attention 掩码**一次前向并行验证整棵草稿树，在 MT-Bench 上实现稳定的 **2.8×–3.1×** 无损加速。

</div>

### 课程官方代码 Demo（Slides 18 & 53）

- 束搜索实现：[decoding/decoding.ipynb ↗](https://github.com/llmsystem/llmsys_code_examples/blob/main/decoding/decoding.ipynb)
- 基础投机解码演示：[speculative_decoding/Speculative_decoding_demo.ipynb ↗](https://github.com/llmsystem/llmsys_code_examples/blob/main/speculative_decoding/Speculative_decoding_demo.ipynb)
- EAGLE 推理演示：[speculative_decoding/EAGLE/demo.py ↗](https://github.com/llmsystem/llmsys_code_examples/blob/main/speculative_decoding/EAGLE/demo.py)

### 工程自测题（呼应 Slide 54 Quiz）

{% details 自测 1：为什么 Gumbel-Max 技巧能加速 GPU 采样？在多步自回归循环中直接复用类属性 self.noise 有何后果？ %}

**解答**：
1. **加速机制**：标准 `softmax + multinomial` 需要先对词表维做一次求最大值与指数和的全局归约（Softmax），再构造前缀和（CDF）并二分查找采样；Gumbel-Max 只需逐元素叠加 Gumbel 噪声后执行一次 `argmax` 归约，完全省去 Softmax 归一化与 CDF 构造，显著减少全局显存读写与同步次数。
2. **复用噪声的后果**：若 `self.noise` 仅在 `__init__` 生成一次并在所有解码步重复使用，会导致各时间步采样丧失统计独立性——同一词元索引 $v$ 在每一步都获得固定的正向或负向随机偏置，模型会系统性地反复偏爱噪声值偏大的特定词元，产生严重的采样偏差与重复退化。正确做法是每步生成独立随机噪声，并对均匀随机数做下界截断防止 `log(0)`。

{% enddetails %}

{% details 自测 2：定量计算投机解码的最优草稿长度 N 与负加速临界点 %}

**问题**：设草稿模型与目标模型的平均单步接受率 $\alpha = 0.75$，草稿模型单步耗时与目标模型单步验证耗时的比值 $c = 0.1$。分别计算 $N = 4$、$N = 8$、$N = 16$ 时的理论加速比；若换用对齐极差的小模型导致 $\alpha = 0.2$（$c = 0.1, N = 4$），投机解码是加速还是减速？

**解答**：
代入加速比公式 $S(\alpha, N, c) = \frac{1 - \alpha^{N+1}}{(1 - \alpha)(c N + 1)}$：

1. **$\alpha = 0.75, c = 0.1$**：
   - $N = 4$：$\mathbb{E}[\tau] = \frac{1 - 0.75^5}{0.25} \approx 3.051$，$S = \frac{3.051}{0.4 + 1} \approx \mathbf{2.18\times}$；
   - $N = 8$：$\mathbb{E}[\tau] = \frac{1 - 0.75^9}{0.25} \approx 3.700$，$S = \frac{3.700}{0.8 + 1} \approx \mathbf{2.06\times}$；
   - $N = 16$：$\mathbb{E}[\tau] \approx 3.970$，$S = \frac{3.970}{1.6 + 1} \approx \mathbf{1.53\times}$。
   可见当 $c = 0.1$ 时，**$N = 4$ 已经优于 $N = 8$**，继续增大 $N$ 只会白白增加串行起草时间。
2. **低对齐情形（$\alpha = 0.2, c = 0.1, N = 4$）**：
   - $\mathbb{E}[\tau] = \frac{1 - 0.2^5}{0.8} \approx 1.250$，$S = \frac{1.250}{0.4 + 1} \approx \mathbf{0.89\times} < 1$。
   - **结论**：发生**负加速（减速 11%）**。这验证了讲义第 42 页的核心结论——草稿模型与目标模型的分布对齐度 $\alpha$ 直接决定投机解码的生死。

{% enddetails %}

{% details 自测 3：在大批大小（Large Batch Size）在线服务中，投机解码的加速比为什么会逐渐衰减？ %}

**解答**：
回到第 3.1 节的 Roofline 模型：投机解码的加速红利来源于单流或小批解码（$B$ 很小）时 GPU 处于严重的 **Memory-Bandwidth Bound**，此时将验证长度从 $1$ 扩充到 $N$，算术强度从 $B$ 升至 $BN$，只要 $BN \ll I_{\text{ridge}}$（H100 约 295），验证耗时几乎不变。

但在极高并发批处理下（例如 $B = 128$），单步自回归本身已经接近甚至超过 GPU 算力拐点（**Compute-Bound**）。此时若再并行验证 $N = 5$ 个草稿词元，总处理词元数达 $BN = 640$，目标模型的单次前向验证耗时将几乎按 $N$ 倍线性膨胀（不再近似等于 $T_{\text{target}}$），同时起草模型还消耗额外算力与显存带宽，导致整体吞吐与延迟优势大幅缩水甚至倒挂。因此生产引擎（如 vLLM / SGLang）通常根据实时并发批大小动态开启或关闭投机解码。

{% enddetails %}

{% details 自测 4：EAGLE 的 Tree Attention 中，如果给草稿树节点分配了错误的顺序 position_ids，为什么会破坏无损性？ %}

**解答**：
在现代 LLM（如 LLaMA / Vicuna）中，注意力分数依赖 **RoPE（旋转位置编码）**编码 Query 与 Key 之间的**相对位置差 $m - n$**。

以第 4.3 节的展平序列 `[How, can, I, make, help, a, our, with, you]` 为例：
- 在真实句子 `"How can I help you"` 中，`help` 位于位置 3，`you` 位于位置 4，`you` 与 `I`（位置 2）的相对距离为 $4 - 2 = 2$。
- 若错误地直接使用展平下标作为 `position_ids`，`help` 会拿到位置 4，`you` 会拿到位置 8，导致目标模型计算的 `you` 与 `I` 的相对距离错变成 $8 - 2 = 6$！
- 这会使目标模型在前向验证时算出的条件分布 $\tilde{f}_{\text{target}}(\cdot \mid \text{How can I help})$ **不再等于**真实串行生成时的 $f_{\text{target}}(\cdot \mid \text{How can I help})$，从而彻底破坏投机解码的分布无损保证并引发严重的语义崩坏。因此 Tree Attention 必须同时传入**自定义树状注意力掩码**与**按树深度计算的 `position_ids`**。

{% enddetails %}

<div class="next-section">
下一讲预告：深入 GPU 上的 Transformer 算子融合与推理/训练加速引擎 → <a href="../lec08-transformer-acc/">Lecture 08：GPU 上的 Transformer 加速（LightSeq / LightSeq2）</a>
</div>
