本讲建立 **CMU 11-868 / 11-968**（Large Language Model Systems）的全局坐标：先明确课程的工程定位与修读要求，再梳理大语言模型从能力涌现到万亿级规模的演进脉络，随后夯实语言模型的概率论、架构分类、训练目标与评测数学基础，最后落脚到大模型系统的核心瓶颈——抽象层次、计算与数据搬运博弈，以及 **Model–Algorithm–System Co-Design**。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 课程定位与工程目标</div>
    <p>从零构建 MiniTorch 与 CUDA/C++ 算子，掌握训练与推理 100B–1T 级模型所需的底层系统工程与资源估算方法。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 能力边界与规模演进</div>
    <p>参数规模跨越 5 个数量级，现代 LLM 呈现出通用性（Generalist）、指令可操控性（Instructibility）与智能体化（Agentic）三大特征。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. 语言模型数学基础</div>
    <p>自回归链式法则、三大架构对比、Pre-training / SFT / RL 三阶段范式、交叉熵损失与困惑度（PPL）的严格信息论含义。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 系统瓶颈与协同设计</div>
    <p>算力提升远远不够：参数/梯度通信、批处理算术强度与长上下文显存压力，倒逼架构、算法、软件与硬件的四层联合优化。</p>
  </div>
</div>

---

## 1. 课程全貌、工程目标与修读规范

### 1.1 授课团队与研究脉络

本课程由卡内基梅隆大学（CMU）**Lei Li 教授**主讲。其学术与工业履历横跨基础研究与超大规模在线系统部署：

- **学术与工业路径**：2011 年获 CMU（SCS / CSD）博士学位 → 2014 年 UC Berkeley（EECS）博士后 → 2016 年任百度深度学习研究院（Institute of Deep Learning）首席科学家 → 2021 年任字节跳动人工智能实验室（AI Lab）创始主任 → 2023 年任计算机科学系助理教授。
- **核心研究方向**：大语言模型（安全、智能体、对齐）、机器翻译、AI 药物发现。
- **代表性系统与学术工作**：
  - **十亿级用户线上系统**：主导研发字节跳动机器翻译系统 **VolcTrans** 与智能写作系统 **Xiaomingbot**，部署于今日头条、抖音、TikTok 与飞书（Lark）。
  - **深度学习系统**：**LightSeq**（Transformer 高性能 GPU 加速库，详见 [Lecture 08](../lec08-transformer-acc/)）。
  - **机器翻译与语言模型**：LegoMT、**VOLT**（ACL 2021 Best Paper，详见 [Lecture 06](../lec06-tokenization/)）、mRASP、GLAT、WACO、InstructScore；LLM 方向代表作包括 SALAM、LLaMAX、OSCA、Ginsew。
  - **AI 智能体与科学计算**：TreeDebator、SusVibes、HardTests、ALGO、ToolDec、TusoAI、spatiAlytica；药物发现（MARS）与蛋白质设计（EnzyGen、PPDiff）。

### 1.2 核心学习目标与课程边界

本课程围绕三个递进层次展开：

1. **系统原理与容量建模**：理解现代 LLM 系统的核心技术栈，能够定量回答核心工程问题——*训练一个 100B 到 1T 参数规模的模型，究竟需要多少算力、显存与互联资源？*
2. **全栈系统工程实现**：亲手编写大模型系统的关键底层组件，包括 **高速 CUDA 核函数**、**可扩展分布式训练系统**、**高效推理引擎** 与 **服务化显存管理**。
3. **前沿系统创新**：从硬件约束与算法演进的交叉点发现瓶颈，提出并验证新的 LLM 系统研究方案。

<div class="intuition-box">
<div class="box-label">课程选课边界（什么时候不该选这门课？）</div>

- 若目标是学习深度学习模型搭建以及 TensorFlow / PyTorch 框架使用 → 请选修 **11-685 / 11-785**。
- 若仅关注如何调用、提示或应用现有 LLM，而对底层硬件、内核与分布式系统不感兴趣 → 请选修 **11-667**。
- 本课程包含高强度的底层系统编码（Python + C++/CUDA），无法按时出勤或按期完成编程作业的同学建议尽早调整选课计划。

</div>

### 1.3 先修要求、作业体系与算力政策

| 维度 | 具体规范与执行要求 |
| :--- | :--- |
| **先修基础** | 扎实的数学基础（线性代数、微积分、概率与统计）；熟练掌握 Python 以及 C / C++ / Java 之一（相当于 CMU 15-122）；有机器学习背景更佳，但非强制。 |
| **编程作业（Assignments）** | 全部为**个人独立完成（严禁使用 AI 辅助写代码）**。通过系列作业（[HW1](../hw1-cuda/)–[HW7](../hw7-tpu-inference/)）从零实现 **MiniTorch** 核心组件并训练 Transformer 语言模型，需编写 Python 与 C++/CUDA 代码（CUDA 经验有帮助但非前置要求）。 |
| **课程项目（Project）** | 2–3 人组队，双轨任选：① **系统实现轨**：在 MiniTorch 中复现一篇 LLM 系统论文的新组件（禁止直接调用外部 PyTorch / TensorFlow 实现）；② **研究探索轨**：解决 LLM 系统中的开放挑战，目标直指顶会发表。需提交开题报告（Proposal）、中期报告（Mid-term）、期末报告（Final Report，须包含问题描述、方法、数据、评测指标、算力与资源、初步实验结果）及课堂海报展示（推荐附带实时 Demo）。 |
| **算力资源** | ① **GPU**：匹兹堡超算中心 **PSC Bridges-2** 免费算力额度（由 PSC 统一调度，无硬性 SLA 保障；**作业排队未跑完不予延期**，除非 PSC 连续宕机超过 24 小时；禁止滥用；11–12 月需提前防备机房维护停机）。② **TPU**：由 Google 提供的 Cloud TPU 资源（见 [Lecture 10](../lec10-jax-xla-tpu/) 与 [HW7](../hw7-tpu-inference/)）。 |
| **迟交政策（Late Policy）** | 每迟交一天扣除 **30%** 成绩；**期末项目最终报告严禁迟交（0 宽限日）**。助教与答疑时间（Office Hours）见课程官网。 |

---

## 2. 大语言模型的能力演进与规模爆发

### 2.1 二十六年演进时间线与参数规模跃迁

神经语言模型从 2000 年起步，在 2017 年 Transformer 架构确立后进入指数级扩展通道。讲义梳理了从千万级到十万亿级（$10^4\text{B}$）的典型里程碑：

| 阶段与年份 | 代表模型 / 里程碑 | 规模与范式特征 |
| :--- | :--- | :--- |
| **2000** | 神经网络语言模型（NN LM） | 以稠密词向量与前馈神经网络替代离散 N-gram 计数，奠定神经语言建模基础。 |
| **2017–2018** | **Transformer**、**GPT-1**、**BERT** | 自注意力取代循环结构实现并行训练；预训练+微调范式确立（0.1B–0.3B 级）。 |
| **2019–2020** | **GPT-2**、**GPT-3** | 参数跃升至 1.5B → 175B，在 300B tokens 上预训练，涌现出零样本/少样本 **上下文学习（ICL）**。 |
| **2021–2022** | **Gopher**、**PaLM**、**ChatGPT** | 模型规模突破 540B；指令微调与人类反馈强化学习（RLHF）推动自然语言交互普及。 |
| **2023–2024** | **GPT-4**、**LLaMA 3.1**、**DeepSeek-V3** | 参数迈入 400B–1T+ 区间，稀疏混合专家（MoE）与长上下文成为主流架构选择。 |
| **2025–2026** | **DeepSeek-R1**、**Qwen3**、**Kimi K2**、**DeepSeek-V4-Pro**、**Kimi K3** | 强化学习推理（Reasoning Scaling）全面爆发，前沿模型总参数量向 **1,000B–10,000B** 演进，训练语料达数十万亿 tokens。 |

参数规模在十年间跨越 **5 个以上数量级**（从 $0.1\text{B}$ 到 $10{,}000\text{B}$），这直接决定了系统设计的根本矛盾：单卡显存容量与算力增速远低于模型与语料的膨胀速度。

### 2.2 能力谱系与典型案例拆解

现代大语言模型将传统上高度割裂的 NLP 与推理任务（翻译、邮件润色、摘要、日常问答、数学计算、代码编写）统一到单一模型接口之下。讲义通过 7 组递进案例展示了 LLM 的能力边界：

| 能力维度 | 讲义代表案例 | 关键技术观察 |
| :--- | :--- | :--- |
| **指令遵循与文案生成** | 输入 CMU 课程官网 URL（`llmsystem.github.io/llmsystem2026fall/`），要求生成传播性推文 | 无需固定模板，直接解析自然语言约束（受众、地点、话题标签）并整合外部上下文。 |
| **语境敏感翻译** | **Google MT** 对比 **ChatGPT / GPT-4** | 传统神经机器翻译容易逐句直译；LLM 借助长上下文与世界知识更准确地保留语用风格与隐含语义。 |
| **低成本个性化微调** | **WhatsApp-Llama**（`github.com/Ads-cmu/WhatsApp-Llama`） | 仅需约 **10 段个人聊天记录**、微调数小时，即可让开源底座模型精准复刻特定用户的说话习惯。 |
| **少样本上下文学习（ICL）** | **尤达（Yoda）倒装风格改写**：给出 2 个示例（`You have much to learn.` $\to$ `Much to learn, you still have.`；`I would say you have found someone, hmmm?` $\to$ `Found someone, you have, I would say, hmmm?`），推理新句 `You should not drive that fast.` $\to$ `Drive that fast, you should not.` | **推理期零权重更新**：模型仅凭 Prompt 中的少量示范即可归纳句法变换规则并泛化。 |
| **常识消歧与分步数学推理** | ① Winograd 填空：*“Steven was disgusted that Robert chose to cook pork for dinner, because `_` was a vegetarian.”* $\to$ 正确指代 **Steven**。<br>② Roger 网球题：初始 4 个，再买 2 罐（每罐 3 个）$\to$ 分步展开 $2 \times 3 = 6$、$4 + 6 = 10$。 | 将隐含的常识因果关系与多步算术显式化为中间推理链（Chain-of-Thought），显著降低一步直出的逻辑错误率。 |
| **算法代码生成** | 给定 0-indexed 数组 `mountain`，编写 Python 函数找出所有严格大于左右邻居的峰值下标 | 直接输出结构清晰、边界条件正确（遍历 `range(1, len(mountain) - 1)`）的可执行代码。 |
| **跨模态与视觉创作** | 提示生成 *“一只羊驼攀爬 CMU 校园地标 Walking to the Sky 雕塑”* 及课程封面插图 | 文本语义理解已与视觉生成系统无缝对接，扩展为多模态交互入口。 |

其中，讲义重点剖析了两个标志性的工程级能力案例——**沃顿商学院 MBA 运筹学瓶颈分析（结合代码执行工具验证）**与**算法代码生成**：

- **案例 A：复杂运筹推理与代码解释器协同**（Christian Terwiesch, *Would ChatGPT3 Get a Wharton MBA?*, 2023）
  ChatGPT 在沃顿商学院 MBA 运营管理期末考试中取得了 **B- 至 B** 的成绩。在 **Circored 直接还原铁（DRI）生产工艺**考题中，铁矿粉依次流经 7 道串行工序：
  1. 预热器（Pre-Heater）：$60\text{ 吨/小时}$
  2. 锁斗（Lock Hoppers）：$55\text{ 吨/小时}$
  3. 第一反应器（First Reactor）：容积 $14\text{ 吨}$，停留时间 $15\text{ 分钟} = 0.25\text{ 小时}$，吞吐率为 $\dfrac{14}{0.25} = 56\text{ 吨/小时}$
  4. 第二反应器（Second Reactor）：容积 $200\text{ 吨}$，停留时间 $4\text{ 小时}$，吞吐率为 $\dfrac{200}{4} = 50\text{ 吨/小时}$
  5. 闪蒸加热器（Flash Heater）：$62.5\text{ 吨/小时}$
  6. 卸料系统（Discharge）：$59\text{ 吨/小时}$
  7. 压块机（Briquetting）：3 台并行，每台 $27.5\text{ 吨/小时}$，合计 $3 \times 27.5 = 82.5\text{ 吨/小时}$

  串行流水线的全局产能由最慢环节决定，即 $C_{\text{system}} = \min_i C_i = 50\text{ 吨/小时}$，瓶颈为 **第二反应器**。更关键的是，现代 LLM 不再依赖纯概率采样硬算浮点数，而是**主动生成并调用 Python 执行引擎完成确定性校验**：

```python
# Capacities of each step in tons per hour
pre_heater = 60
lock_hoppers = 55
first_reactor = 14 / 0.25
second_reactor = 200 / 4
flash_heater = 62.5
discharge = 59
briquetting = 3 * 27.5

# Identifying the bottleneck (the smallest capacity) and overall process capacity
capacities = {
    "Pre-Heater": pre_heater,
    "Lock Hoppers": lock_hoppers,
    "First Reactor": first_reactor,
    "Second Reactor": second_reactor,
    "Flash Heater": flash_heater,
    "Discharge": discharge,
    "Briquetting": briquetting,
}
bottleneck_step = min(capacities, key=capacities.get)
bottleneck_capacity = capacities[bottleneck_step]
(bottleneck_step, bottleneck_capacity)  # ('Second Reactor', 50.0)
```

- **案例 B：数组峰值查找算法生成**（Page 27）

```python
def find_peaks(mountain):
    peaks = []
    for i in range(1, len(mountain) - 1):
        if mountain[i] > mountain[i - 1] and mountain[i] > mountain[i + 1]:
            peaks.append(i)
    return peaks
```

<div class="intuition-box">
<div class="box-label">为什么 ChatGPT 改写了 AI 版图？现代 LLM 的三大本质特征</div>

1. **驱动 ChatGPT 范式跃迁的三要素**：在海量无标注原始文本上预训练（如 GPT-3 的 300B tokens）叠加极少量高杠杆人类反馈；**指令遵循**（Instruction Following）让自然语言成为统一操作界面；**上下文学习**（In-Context Learning）让模型在推理期凭少量示例泛化至多类任务。
2. **现代 LLM 的三大系统级定位**：
   - **通用性（Generalist）**：将任意 AI 任务统一建模为基于 Token 的序列生成。
   - **可指令化（Instructibility）**：可交互系统，接受非固定格式的开放自然语言指令。
   - **智能体化（Agentic）**：能够调用外部工具（如上述 Python 引擎）、执行环境动作并吸收反馈闭环迭代。

</div>

---

## 3. 语言模型的数学基础与架构分类

### 3.1 下一词元概率建模与概率链式法则

从数学本质上看，生成式语言模型的核心任务只有一个：**给定提示词 $x$ 与已生成的前缀序列 $y_{1:t-1}$，预测下一个词元（Token） $y_t$ 在词表 $\mathcal{V}$ 上的条件概率分布**：

$$
P(y_t \mid x, y_{1:t-1})
$$

例如，面对不同上文，模型将概率质量集中在符合世界知识与语言习惯的候选项上：
- 上文 `"Santa Barbara has very nice ____"` $\implies$ `beach` ($0.5$)、`weather` ($0.4$)、`snow` ($0.01$)。
- 上文 `"Pittsburgh is a city of ____"` $\implies$ `bridges` ($0.6$)、`corn` ($0.02$)。

整段文本的联合概率通过**概率链式法则**（Chain Rule of Probability）精确分解为逐步条件概率的连乘。以 `"Pittsburgh is a city of bridges"` 为例：

$$
\begin{aligned}
P(\text{"Pittsburgh is a city of bridges"})
&= P(\text{"Pittsburgh"}) \cdot P(\text{"is"} \mid \text{"Pittsburgh"}) \cdot P(\text{"a"} \mid \text{"Pittsburgh is"}) \\
&\quad \cdot P(\text{"city"} \mid \text{"Pittsburgh is a"}) \cdot P(\text{"of"} \mid \dots) \cdot P(\text{"bridges"} \mid \dots)
\end{aligned}
$$

<div class="formula-card">
<div class="box-label">核心公式 · 自回归序列联合概率分解</div>

对于长度为 $T$ 的词元序列 $x_{1:T} = (x_1, x_2, \dots, x_T)$，约定起始符 $x_0 = \text{[BOS]}$，其联合概率严格满足：

$$
P(x_{1:T}) = \prod_{t=1}^{T} P(x_t \mid x_{<t}) = \prod_{t=0}^{T-1} P(x_{t+1} \mid x_{0:t})
$$

该条件分布 $P_\theta(x_t \mid x_{<t})$ 由深度神经网络参数化——历史上涵盖 RNN、CNN，而现代大语言模型普遍采用 **Transformer** 架构。

</div>

> **符号索引说明**：讲义第 31 页简写为 $\prod_{t=1}^{T} P(x_{t+1} \mid x_{1..t})$，与第 36 页因果语言模型写法 $\prod_{n=1}^{N} P(x_n \mid x_{1..n-1})$ 实质等价，差别仅在于是否将起始符 `[BOS]` 计为 $x_1$。工程实现中，输入序列取 `tokens[:-1]`（以 `[BOS]` 开头），预测目标左移一位取 `tokens[1:]`。

### 3.2 三大语言模型架构分类

按照注意力可见范围与生成方向，语言模型分为三大范式：

<div class="compare-grid">
  <div class="compare-card">
    <h4>1. Encoder-only（仅编码器）</h4>
    <p><strong>代表模型</strong>：BERT、NAT、REDER（可逆双工模型）</p>
    <p><strong>数学目标</strong>：掩码预测 $P(x_{\text{mask}} \mid x_{\setminus \text{mask}})$，非自回归（Non-autoregressive）双向编码。</p>
    <p><strong>典型示例</strong>：输入 <code>[CLS] John visited [MASK] yesterday and really [MASK] all it [SEP] I like Madonna.</code>，并行预测句子关系 <code>NotNext</code> 与掩码词 <code>Pittsburgh</code>、<code>like</code>。</p>
    <p><strong>定位</strong>：擅长表征学习与分类/检索；虽可扩展至 NAT/REDER 生成，但通用开放生成能力弱于因果架构。</p>
  </div>
  <div class="compare-card">
    <h4>2. Encoder-Decoder（编码器-解码器）</h4>
    <p><strong>代表模型</strong>：原始 Transformer、T5、BART</p>
    <p><strong>数学目标</strong>：条件序列到序列建模 $P(Y \mid X)$。</p>
    <p><strong>组件选择</strong>：编码器可选 Bi-LSTM、Transformer、CNN；解码器可选 LSTM、Transformer、非自回归 Transformer 或 CNN。</p>
    <p><strong>典型示例</strong>：机器翻译 <code>Zh: 我喜欢唱歌和跳舞。</code> $\to$ <code>En: I like singing and dancing.</code></p>
    <p><strong>定位</strong>：天然适配输入输出边界明确的转换任务，但编码/解码双模块增加了大规模扩展时的参数分配与部署复杂度。</p>
  </div>
  <div class="compare-card">
    <h4>3. Decoder-only（仅解码器 / 因果模型）</h4>
    <p><strong>代表模型</strong>：GPT 系列、LLaMA、DeepSeek、Qwen、Kimi</p>
    <p><strong>数学目标</strong>：因果自回归 $P(X) = \prod_{n=1}^{N} P(x_n \mid x_{1..n-1})$。</p>
    <p><strong>组件选择</strong>：因果掩码 Transformer（主流）或单向 LSTM。</p>
    <p><strong>典型示例</strong>：<code>[BOS] Pgh is a city of</code> $\to$ 逐词左移预测 <code>Pgh is a city of bridges</code>。</p>
    <p><strong>定位</strong>：现代 LLM 的绝对主流架构。</p>
  </div>
</div>

**从系统与扩展第一性原理看，为什么 Decoder-only 胜出？**
1. **训练样本效率最大化**：一次前向传播中，序列内所有 $N$ 个位置同时产生监督梯度（而 BERT 类 MLM 仅约 15% 的掩码位置贡献损失）。
2. **输入与生成架构统一**：无须维护独立的 Encoder 权重与 Cross-Attention 模块，计算图高度规整，天然适配张量并行（TP）与流水线并行（PP）的均匀切分。
3. **推理期前缀 KV Cache 无缝复用**：因果下三角掩码保证历史 Token 的 Key/Value 状态不随新 Token 生成而改变，可直接缓存复用（详见 [Lecture 07](../lec07-decoding/) 与 [Lecture 20](../lec20-pagedattention/)）。

### 3.3 三阶段训练范式与交叉熵目标

现代大语言模型的完整学习流水线包含三个阶段：

1. **预训练（Pre-training）**：在海量原始文本语料（网页抓取规模可达 **33T tokens**，同时高度依赖高质量数据源配比，如 Wikipedia、书籍、过滤后的 Reddit 讨论）上执行下一词元预测。此阶段集中了核心架构创新，如 **Sparse Attention**、**Mixture of Experts（MoE）**、**RoPE（旋转位置编码）** 等（详见 [Lecture 05](../lec05-llm-architecture/) 与 [Lecture 14](../lec14-moe/)）。
2. **监督微调（Supervised Fine-Tuning, SFT）**：使用高质量“指令–回答”示范数据（例如 `Question: Why is the sky blue?` $\to$ 结构化解答），激发模型的对话与指令遵循行为。
3. **强化学习对齐（RL / RLHF）**：利用人类或可验证的偏好数据（对比优质回答 `"The sky appears blue because..."` 与低质/偏题回答 `"The sky is not always blue..."`），进一步对齐安全性、有用性与复杂推理能力（详见 [HW6](../hw6-rlhf/)）。

<div class="formula-card">
<div class="box-label">核心公式 · 交叉熵训练目标（Cross-Entropy Loss）与困惑度（Perplexity）</div>

给定训练序列 $x = (x_1, \dots, x_N)$，模型参数为 $\theta$，下一词元预测的**平均交叉熵损失**定义为：

$$
\mathcal{L}_{\text{CE}}(\theta) = -\frac{1}{N} \sum_{n=1}^{N} \log P_\theta(x_n \mid x_{<n})
$$

衡量开放式语言模型拟合优度的核心内在指标为**困惑度（Perplexity, PPL）**：

$$
\text{PPL} = \exp\left( -\frac{1}{N} \sum_{n=1}^{N} \log P_{\text{LM}}(x_n \mid x_{<n}) \right) = \exp\left(\mathcal{L}_{\text{CE}}\right)
$$

</div>

{% details 数学推导：从最大似然、KL 散度到 Softmax 交叉熵梯度与困惑度本质 %}

**1. 为什么最小化交叉熵等价于最大似然估计（MLE）与最小化 KL 散度？**

设真实数据分布为 $P_{\text{data}}$，模型在每个位置 $n$ 处对词表 $\mathcal{V}$ 输出分布 $P_\theta(\cdot \mid x_{<n})$，真实标签对应的 one-hot 经验分布为 $q_n(v) = \mathbb{I}[v = x_n]$。根据交叉熵定义：

$$
H(q_n, P_\theta) = -\sum_{v \in \mathcal{V}} q_n(v) \log P_\theta(v \mid x_{<n}) = -\log P_\theta(x_n \mid x_{<n})
$$

对长度为 $N$ 的序列取平均，即得序列的归一化负对数似然（NLL）：

$$
\mathcal{L}_{\text{CE}}(\theta) = -\frac{1}{N} \sum_{n=1}^{N} \log P_\theta(x_n \mid x_{<n}) = -\frac{1}{N} \log \prod_{n=1}^{N} P_\theta(x_n \mid x_{<n}) = -\frac{1}{N} \log P_\theta(x_{1:N})
$$

同时，由于 $H(P_{\text{data}}, P_\theta) = H(P_{\text{data}}) + D_{\text{KL}}(P_{\text{data}} \,\|\, P_\theta)$，而数据本身的熵 $H(P_{\text{data}})$ 与参数 $\theta$ 无关，因此：

$$
\arg\min_\theta \mathcal{L}_{\text{CE}}(\theta) = \arg\max_\theta \log P_\theta(x_{1:N}) = \arg\min_\theta D_{\text{KL}}(P_{\text{data}} \,\|\, P_\theta)
$$

**2. 数值稳定的 Log-Softmax 与反向传播梯度（CUDA 核函数设计基础）**

设位置 $n$ 的输出 Logits 为向量 $z \in \mathbb{R}^{|\mathcal{V}|}$，真实词元索引为 $y = x_n$。令 $m = \max_j z_j$ 防止指数溢出，单步损失为：

$$
\ell_n = -\log \frac{e^{z_y}}{\sum_{j=1}^{|\mathcal{V}|} e^{z_j}} = -(z_y - m) + \log \sum_{j=1}^{|\mathcal{V}|} e^{z_j - m}
$$

对任意词表维 $k \in \{1, \dots, |\mathcal{V}|\}$ 求偏导：

$$
\frac{\partial \ell_n}{\partial z_k} = -\mathbb{I}[k = y] + \frac{e^{z_k - m}}{\sum_{j} e^{z_j - m}} = P_\theta(k \mid x_{<n}) - \mathbb{I}[k = y]
$$

可见交叉熵对 Logits 的梯度极其简洁——**就是预测概率减去真实标签的 one-hot 向量**。在 [Lecture 08](../lec08-transformer-acc/) 与 [HW4](../hw4-transformer-cuda/) 中，将 Log-Softmax 与交叉熵融合为单个 CUDA Kernel，正是为了避免把维度高达 $N \times |\mathcal{V}|$（如 $4096 \times 128{,}000$）的中间概率矩阵写回 HBM。

**3. 困惑度（PPL）的代数等价形式与物理直觉**

将指数代入困惑度定义：

$$
\text{PPL} = \exp\left(-\frac{1}{N}\sum_{n=1}^{N}\log P_{\text{LM}}(x_n \mid x_{<n})\right) = \left(\prod_{n=1}^{N} P_{\text{LM}}(x_n \mid x_{<n})\right)^{-\frac{1}{N}} = \left(\frac{1}{P_{\text{LM}}(x_{1:N})}\right)^{\frac{1}{N}}
$$

- **几何平均倒数**：若模型在每一步都给正确词元分配概率 $p$，则 $\text{PPL} = 1/p$。
- **等效分支因子**：若模型在 $K$ 个等可能候选词元之间完全犹豫（每个概率 $1/K$），则 $\text{PPL} = K$。因此 $\text{PPL} = 10$ 意味着模型平均每一步的预测不确定度等价于从 10 个等概率词元中随机掷骰子；**PPL 越低，语言建模能力越强**（完美预测时 $\text{PPL} = 1$）。

{% enddetails %}

### 3.4 评测指标体系与 Scaling Laws

评估大语言模型需要跨越三个层次——内在语言建模质量、有参考文本的生成相似度、以及真实下游任务表现：

| 评测层次 | 适用场景 / 任务 | 核心指标 | 特点与说明 |
| :--- | :--- | :--- | :--- |
| **内在指标** | 开放式语言建模 | **Perplexity (PPL)** | 直接由交叉熵指数化得到，与具体词表分词粒度相关（跨分词器不可直接横向比较）。 |
| **有参考指标（经典）** | 翻译、摘要 | **BLEU**、**ROUGE** | 基于表面 n-gram 精确匹配，经典高效但难以捕捉同义改写。 |
| **有参考指标（模型化）** | 机器翻译、生成质量评估 | **COMET**、**BLEURT**、**SEScore2**、**InstructScore**（Xu et al., 2023） | 神经评测模型与人类判断相关性更高；InstructScore 进一步提供可解释的错误归因。 |
| **下游任务指标** | 命名实体识别（NER） | **F1 Score** | 兼顾精确率与召回率。 |
| **下游任务指标** | 问答（QA） | **Accuracy / Matching Rate** | 精确匹配率或选项准确率。 |
| **下游任务指标** | 代码生成 | **pass@k** | 生成 $k$ 个样本中至少有一个通过全部单元测试的概率。 |
| **下游任务指标** | 信息检索（Retrieval） | **NDCG** | 衡量排序列表靠前位置的相关性质量。 |
| **下游任务指标** | 摘要（Summarization） | **ROUGE** | 衡量信息召回覆盖度。 |
| **下游任务指标** | 机器翻译（Translation） | **COMET / SEScore2 / BLEU** | 综合表面匹配与语义保真度。 |
| **下游任务指标** | 智能体任务（Agent） | **模拟环境任务成功率（Success Rate）** | 端到端评估工具调用、规划与多步执行闭环。 |

**规模定律（Scaling Laws）的系统启示**：讲义以 GPT-3（300B tokens 训练）为例指出——**模型参数量（$N$）与训练数据量（$D$）同样关键**。二者协同扩大时，测试集交叉熵损失与困惑度沿幂律平滑下降：

$$
L(N, D) \approx E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \qquad C_{\text{train}} \approx 6 N D \text{ (FLOPs)}
$$

这一经验定律给 LLM 系统确立了不可逆的刚性需求：只要算力与数据预算允许，模型和语料规模就会持续向万亿级推进，从而将“如何高效训练与服务超大模型”推向计算机系统的最前沿。

---

## 4. 大模型系统的核心挑战与全栈抽象

### 4.1 核心系统问题与计算图拆解

讲义用一句话定义了大语言模型系统的根本命题：

> **以更少的硬件资源（GPU / 显存 / 功耗），更快地完成更大规模 LLM 在更大数据集上的训练与推理。**

拆解到计算本质，所有复杂的 Transformer 模型最终都会向下归约为有限的**网络层**与**底层原语算子**：

- **常见神经网络层**：Multi-head Attention、LayerNorm、Dropout、Linear（全连接投影）、非线性激活（Tanh、ReLU、GELU）、Softmax。
- **底层硬件原语**：
  1. **矩阵/张量乘法（GEMM / MatMul）**：占满绝大部分 FLOPs；
  2. **归约（Reduction）**：求和、均值、最大值（如 LayerNorm、Softmax）；
  3. **逐元素映射（Map）**：激活函数、残差相加、Dropout；
  4. **内存搬运（Memory Movement）**：转置、拼接、重排、跨层读写与跨卡通信。

<div class="formula-card">
<div class="box-label">复杂度拆解 · 为什么“大模型 + 长上下文”必然引爆 TFLOPS 与显存压力？</div>

考虑单层 Decoder（隐藏维度 $d$、序列长度 $L$、批大小 $B$、FFN 扩展比通常为 $4d$）：

- **线性投影与 FFN 层计算量**：包含 $Q,K,V,O$ 四个 $d \times d$ 投影与 FFN 两层 $d \times 4d$ 投影，总前向浮点运算量为
  $$
  \text{FLOPs}_{\text{Linear}} = 2 B L \cdot \left(4 d^2 + 8 d^2\right) = 24 B L d^2 = O(B L d^2)
  $$
- **自注意力核心计算量**（$QK^\top$ 与 $\text{Attn}\cdot V$）：
  $$
  \text{FLOPs}_{\text{Attn}} = 2 \cdot 2 B L^2 d = 4 B L^2 d = O(B L^2 d)
  $$

当模型变宽（$d$ 增大），线性层计算按 $d^2$ 增长；当上下文变长（$L$ 增大，且 $L > 6d$ 时），注意力计算按 **$L^2$ 二次方爆炸**，同时注意力得分矩阵或 KV Cache 的显存开销急剧攀升。两者共同构成 $\text{更大模型 / 更长上下文} \to \text{更大规模矩阵运算} \to \text{更强 TFLOPS 与显存需求}$ 的传导链。

</div>

### 4.2 三层系统抽象与编程模型

面对跨越底层芯片到千卡集群的复杂度，LLM 系统必须构建清晰的**分层抽象（Right Abstraction）**——优秀的抽象能把底层细节（性能调优、硬件容错、并行切分）屏蔽在恰当的边界之内，同时支撑上层丰富多样的应用迭代：

| 抽象层级 | 系统职责与编程模型 | 核心技术挑战与代表组件 | 对应课程章节 |
| :--- | :--- | :--- | :--- |
| **底层：算子与编译器层** | 面向数据块的底层计算，构建 GPU/TPU Kernel 与编译器 | 高速 CUDA/TPU 核函数、算子融合、数据与模型压缩（量化/稀疏）、指令级硬件加速 | [L02](../lec02-gpu-programming/)、[L03](../lec03-gpu-acceleration/)、[L08](../lec08-transformer-acc/)、[L11](../lec11-pallas-splash-attention/)、[L16–L17](../lec16-quantization1/)、[L19](../lec19-flashattention/) |
| **中层：深度学习框架与运行时** | 模型训练与推理软件、流式数据流（Streaming Dataflow） | 易用的模型定义与修改接口、自动微分（Autodiff）、高效开发新 ML 算法、显存池与 KV 调度 | [L04](../lec04-dlframework/)、[L10](../lec10-jax-xla-tpu/)、[L20](../lec20-pagedattention/)、[L21](../lec21-sglang-serving/) |
| **顶层：分布式系统与应用栈** | 超大规模并行扩展；将模型集成进生产产品并持续监控迭代质量 | 面向超大模型、超大语料与超长上下文的切分（Partitioning）、调度（Scheduling）、集合通信（Comm）与服务网关 | [L12](../lec12-data-parallel/)、[L13](../lec13-model-parallel/)、[L14](../lec14-moe/)、[L15](../lec15-zero/)、[L24](../lec24-disaggregated-pd/)、[L30](../lec30-app-stack-serving/) |

在横向扩展维度上，系统必须同时应对 **Model（模型）**、**Data（数据）** 与 **Device（设备）** 三重扩张，实现**更快计算、更快数据搬运、更快设备间通信协调**三大物理加速，并在 **Programming Model（编程模型）**、**Latency/Throughput（延迟与吞吐）**、**Reliability（集群可靠性）** 和 **Security（安全性）** 四个维度间做出权衡。

### 4.3 计算与数据搬运的博弈（Computation vs. Data Transfer）

讲义第 51 页指出了 LLM 系统最容易被初学者忽略的第一铁律：**仅仅让计算变快远远不够，数据搬运（Data Transfer）往往才是决定端到端耗时的新瓶颈。** 具体体现在三个场景：

1. **训练期跨设备参数与梯度通信**：大模型的参数量 $\Phi$ 动辄百亿至万亿，在多卡/多节点间同步参数与梯度（AllReduce / AllGather / ReduceScatter）的耗时极易超过 GPU 矩阵乘计算本身。
2. **推理期单序列与批处理的访存鸿沟**：单序列自回归解码（Batch $= 1$）每生成一个 Token 就必须把整份模型权重从 HBM 搬进片上 SRAM，计算密度极低；只有通过合理批处理（Batching）或权重量化，才能拉高算术强度。
3. **长上下文工作显存（Working Memory）压力**：长序列场景下，中间激活值（训练期）与 KV Cache（推理期）会迅速耗尽单卡 HBM 容量。

<div class="formula-card">
<div class="box-label">定量模型 · 训练静态显存账本与推理算术强度（Roofline 视角）</div>

**1. 混合精度 Adam 训练的静态显存账本**（参数量为 $\Phi$）：
- FP16/BF16 模型权重：$2\Phi\text{ Bytes}$
- FP16/BF16 梯度：$2\Phi\text{ Bytes}$
- FP32 优化器状态（主权重副本 $4\Phi$ + 一阶动量 $m$ 占 $4\Phi$ + 二阶动量 $v$ 占 $4\Phi$）：$12\Phi\text{ Bytes}$
- **单副本总计**：
  $$
  M_{\text{static}} = (2 + 2 + 12)\Phi = 16\Phi\text{ Bytes}
  $$
  因此仅存放静态状态（尚未计入前向激活值！），一个 70B 模型就需要 $16 \times 70 = 1120\text{ GB}$ 显存，远超单张 80GB H100。

**2. 线性层推理的算术强度（Arithmetic Intensity）**：
设权重矩阵 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$，每个参数占 $b$ 字节（FP16 时 $b=2$，INT4 时 $b=0.5$），输入批大小为 $B$ 个 Token。单次矩阵乘的浮点运算量为 $2 B d_{\text{in}} d_{\text{out}}$，从 HBM 读写的数据量为 $b (B d_{\text{in}} + d_{\text{in}} d_{\text{out}} + B d_{\text{out}})$。当 $B \ll d_{\text{in}}, d_{\text{out}}$ 时，权重搬运占主导：

$$
I(B) = \frac{\text{FLOPs}}{\text{Bytes}} = \frac{2 B d_{\text{in}} d_{\text{out}}}{b\left(B d_{\text{in}} + d_{\text{in}} d_{\text{out}} + B d_{\text{out}}\right)} \approx \frac{2B}{b} \quad (\text{FLOPs/Byte})
$$

在单序列解码（$B=1$，FP16 $b=2$）下，$I(1) \approx 1\text{ FLOP/Byte}$，远低于 H100 的算力带宽拐点（$\frac{989\text{ TFLOPS}}{3.35\text{ TB/s}} \approx 295\text{ FLOPs/Byte}$），GPU 超过 99% 的算力处于**等数据搬运的空转状态**。

</div>

#### 动手实验 1：估算百亿级模型的训练显存与 ZeRO 分片开销

回扣讲义第 15 页的核心发问（*训练超大规模模型到底需要多少显存与卡数？*）。拖动下方模拟器参数，观察混合精度 Adam 下静态显存如何随参数量 $\Phi$、数据并行卡数 $N_d$ 与 ZeRO 分片阶段发生相变：

- **观察 1（单卡显存墙）**：保持 `ZeRO Stage = 0 (DDP)`、$N_d = 8$，将模型参数量从 `1B` 拖到 `7B`——为何仅 7B 模型的静态显存就达到 `112.0 GB`，直接击穿单卡 80GB H100？
- **观察 2（通信换显存）**：将参数量调至 `70B`、$N_d = 32$，依次切换 `Stage 0` $\to$ `Stage 1` $\to$ `Stage 2` $\to$ `Stage 3`，观察参数/梯度/优化器三部分显存如何逐级摊薄，以及 `Stage 3` 为何付出从 $2.0\Phi$ 升至 $3.0\Phi$ 的集合通信代价。

<div class="interactive-widget" data-widget="llmsys-zero-mem"></div>

#### 动手实验 2：量化压缩如何突破单序列解码的“内存墙”

结合讲义第 47 页（模型压缩）与第 51 页（计算 vs. 数据搬运），在下方模拟器中体验 **HBM 带宽上限如何决定单流解码速度**：

- **观察 1（FP16 vs. 4-bit 相变）**：设模型为 `70B`，将权重位宽从 `16-bit` 降为 `4-bit`（Group Size = 128），观察单张 H100（3.35 TB/s HBM3）的 $B=1$ 理论解码极限如何从 ~`23.9 tok/s` 跃升至 ~`90+ tok/s`，并留意分组缩放因子带来的有效位宽开销。
- **观察 2（极端压缩边界）**：固定 `4-bit`，将 Group Size 从 `32` 拉大到 `256`，对比元数据开销变化；思考量化位宽继续降至 `2-bit` 时系统吞吐与模型困惑度之间的权衡（详见 [Lecture 16](../lec16-quantization1/) 与 [Lecture 17](../lec17-quantization2/)）。

<div class="interactive-widget" data-widget="llmsys-quant-sim"></div>

### 4.4 模型–算法–系统协同设计（Co-Design）与全课路线图

单纯优化某一层很快会触及物理天花板。讲义提出的核心方法论是：**Scaling is all you need — 既要能 Scale Up（向千卡万亿扩展），也要能 Scale Down（向低比特低延迟压缩）**，而这一切必须依赖四个层面的联合协同设计：

| 协同设计层级 | 核心设计手段 | 本课程对应深潜章节 |
| :--- | :--- | :--- |
| **1. 模型架构（Model Architecture）** | GQA / MLA 压缩 KV Cache、MoE 稀疏激活、Sparse Attention、RoPE | [L05 LLM 架构](../lec05-llm-architecture/)、[L06 分词与嵌入](../lec06-tokenization/)、[L14 MoE 系统](../lec14-moe/) |
| **2. 训练与推理算法（Algorithms）** | Online Softmax 分块注意力（FlashAttention）、投机解码、二阶量化（GPTQ）、低秩微调（LoRA / QLoRA） | [L07 解码与投机解码](../lec07-decoding/)、[L16–L17 量化](../lec16-quantization1/)、[L18 PEFT](../lec18-peft/)、[L19 FlashAttention](../lec19-flashattention/) |
| **3. 软件优化（Software Optimization）** | 切分（DDP/TP/PP/ZeRO）、流水线调度、分页 KV 显存管理、前缀复用、PD 分离与通信延迟隐藏 | [L04 框架与自动微分](../lec04-dlframework/)、[L12–L15 分布式训练与 ZeRO](../lec12-data-parallel/)、[L20–L29 推理服务集群](../lec20-pagedattention/) |
| **4. 硬件加速（Hardware Acceleration）** | CUDA Warp / Shared Memory 优化、Tensor Core / WGMMA、TPU 脉动阵列（MXU）与 Pallas/XLA 编译 | [L02–L03 GPU 编程与加速](../lec02-gpu-programming/)、[L08 LightSeq](../lec08-transformer-acc/)、[L10–L11 JAX/TPU/Pallas](../lec10-jax-xla-tpu/)、[L22–L23 TPU 推理](../lec22-tpu-inference1/) |

---

## 5. 工程自测与课后延伸

{% details 自测 1：估算训练一个 100B 与 1T 模型的最小静态显存与卡数（呼应 Slide 15） %}

**问题**：采用标准混合精度（BF16 参数与梯度 + FP32 Adam 优化器状态），不计前向激活值显存时，训练一个 **100B** 和一个 **1T（1,000B）** 稠密模型，最少分别需要多少总显存？若单张 GPU 可用显存为 80 GB（保守按 60 GB 用于静态状态、预留 20 GB 给激活与通信缓冲区），最少需要多少张 GPU？

**解答**：
1. 根据静态显存公式 $M_{\text{static}} = 16\Phi\text{ Bytes}$：
   - **100B 模型**：$16 \times 100\text{ GB} = 1{,}600\text{ GB} \approx 1.6\text{ TB}$。按单卡 60 GB 静态预算，至少需要 $\lceil 1600 / 60 \rceil = \mathbf{27}$ 张 80GB GPU（工程上通常取 2 的幂次，即 **32 张**，如 4 台 8 卡节点）。
   - **1T 模型**：$16 \times 1000\text{ GB} = 16{,}000\text{ GB} \approx 16\text{ TB}$。按单卡 60 GB 静态预算，至少需要 $\lceil 16000 / 60 \rceil = \mathbf{267}$ 张 80GB GPU（工程上通常至少 **512 张**以同时满足大 Batch 吞吐与激活空间）。
2. 这解释了为何单机 8 卡（640 GB）甚至放不下 100B 模型的静态训练状态，必须结合 ZeRO、张量并行与流水线并行。

{% enddetails %}

{% details 自测 2：交叉熵损失与困惑度的数值直觉校验 %}

**问题**：假设某 LLM 词表大小 $|\mathcal{V}| = 128{,}000$，使用自然对数（$\ln$）计算交叉熵损失。
1. 随机初始化尚未训练时，交叉熵损失 $\mathcal{L}_{\text{CE}}$ 与困惑度 $\text{PPL}$ 理论上分别是多少？
2. 当预训练收敛至 $\mathcal{L}_{\text{CE}} = 2.0$ 时，模型的困惑度是多少？其对应的“等效平均正确词元预测概率”是多少？

**解答**：
1. 随机初始化时，模型对词表中每个词元近似均匀分布，即 $P(x_n \mid x_{<n}) \approx \frac{1}{128{,}000}$：
   - $\mathcal{L}_{\text{CE}} \approx -\ln\left(\frac{1}{128{,}000}\right) = \ln(128{,}000) \approx \mathbf{11.76}$。
   - $\text{PPL} = e^{11.76} = \mathbf{128{,}000}$（在 12.8 万个词元中完全盲猜）。
   （工程实践技巧：启动预训练第 0 步时，检查初始 Loss 是否贴近 $\ln(|\mathcal{V}|)$，是验证词表、掩码和 Loss 实现是否无 Bug 的最快手段！）
2. 当 $\mathcal{L}_{\text{CE}} = 2.0$ 时：
   - $\text{PPL} = e^{2.0} \approx \mathbf{7.39}$。
   - 等效几何平均正确词元概率为 $p_{\text{geo}} = 1 / \text{PPL} = e^{-2.0} \approx \mathbf{13.5\%}$，即每一步的不确定度已从 12.8 万个候选收窄至约 7.4 个候选。

{% enddetails %}

{% details 自测 3：计算 H100 上 FP16 线性层的 Roofline 临界批大小（呼应 Slide 51） %}

**问题**：NVIDIA H100 SXM 的 FP16 Tensor Core 峰值算力为 $989\text{ TFLOPS}$，HBM3 带宽为 $3.35\text{ TB/s}$。对于大模型中的大型 FP16 线性层（$b = 2\text{ Bytes}$，$d_{\text{in}}, d_{\text{out}} \gg B$），批大小 $B$ 至少达到多少，才能从 **Memory-bound（访存受限）** 过渡到 **Compute-bound（算力受限）**？若将权重量化为 4-bit（$b = 0.5\text{ Bytes}$）而计算仍用 FP16 Tensor Core，该临界批大小如何变化？

**解答**：
1. 硬件脊点（Ridge Point）算术强度为：
   $$
   I_{\text{ridge}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ Byte/s}} \approx 295.2\text{ FLOPs/Byte}
   $$
2. 令线性层算术强度 $I(B) \approx \frac{2B}{b} = I_{\text{ridge}}$：
   - **FP16（$b = 2$）**：$B_{\text{crit}} \approx \frac{2 \times 295.2}{2} \approx \mathbf{295\text{ tokens}}$。
   - **W4A16 量化（$b = 0.5$）**：$B_{\text{crit}} \approx \frac{0.5 \times 295.2}{2} \approx \mathbf{74\text{ tokens}}$。
3. **系统结论**：在 $B < 74$ 的低并发解码区间，4-bit 权重量化可带来接近 $4\times$ 的实测提速；但一旦批大小超过 $295$（如长 Prompt 的 Prefill 阶段或极高并发 Batch），系统进入 Compute-bound，仅做权重量化（W4A16）便无法再显著加速矩阵乘本身，必须改用 FP8 / INT8 Tensor Core 低精度计算指令。

{% enddetails %}

<div class="takeaway">

**本讲核心收束**
- **数学统一性**：现代 LLM 以 Decoder-only 自回归链式法则 $\prod_t P_\theta(x_t \mid x_{<t})$ 为核心，通过 Pre-training（交叉熵最小化）+ SFT + RL 构建具备通用性、可指令化与智能体能力的基座。
- **物理第一瓶颈**：随着模型与上下文同步扩张，**数据搬运**（HBM 带宽、跨卡通信、KV 工作显存）往往比纯 FLOPs 更早成为系统瓶颈。
- **工程方法论**：通过“算子与编译器 $\to$ 框架与运行时 $\to$ 分布式与服务栈”三层清晰抽象，贯彻 **Model–Algorithm–System Co-Design**，才能实现可同时 Scale Up 与 Scale Down 的现代 LLM 系统。

</div>

### 课后指定阅读

- Wen-mei W. Hwu, David B. Kirk, Izzat El Hajj, *Programming Massively Parallel Processors: A Hands-on Approach*（4th Edition）, **Chapters 2, 3, 4**（[O'Reilly 电子书入口 ↗](https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/?sso_link=yes&sso_link_from=cmu-edu)，CMU 校内账号免费访问）。

<div class="next-section">
下一讲预告：深入 GPU 硬件微架构与 CUDA 并行编程基础 → <a href="../lec02-gpu-programming/">Lecture 02：GPU 编程基础（Inside a GPU & GPU Programming）</a>
</div>
