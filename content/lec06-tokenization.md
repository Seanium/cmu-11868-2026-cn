## 一、课程导览与前置回顾

### Slide 01 · 分词与词嵌入

![Slide 01：分词与词嵌入](/assets/slides/lec06-tokenization/slide-01.jpg)

**分词与词嵌入**（Tokenization and Embedding）

- **主讲人**：Lei Li（李磊）
- **所属机构**：卡内基梅隆大学计算机科学学院（Carnegie Mellon University, School of Computer Science）语言技术研究所（Language Technologies Institute, LTI）
- **课程标识**：LLM Systems（大语言模型系统，CMU 11-868）

---

### Slide 02 · 上节回顾：Transformer 与 LLM 核心架构组件

![Slide 02：上节回顾 Transformer 与 LLM 核心架构组件](/assets/slides/lec06-tokenization/slide-02.jpg)

回顾上一讲 [Lecture 05（大语言模型架构与预训练）](../lec05-llm-architecture/) 中的 Transformer 与大语言模型核心架构组件：

- **位置编码**（Positional Embedding）：用于区分不同位置上的词元（Token）。
- **多头注意力机制**（Multihead Attention）。
- **残差连接**（Residual Connection）。
- **层归一化**（Layer Norm）。
- **前馈网络与 SwishGLU**（FFN and SwishGLU）。
- **旋转位置编码**（RoPE）。

---

### Slide 03 · 上节回顾：训练技巧、预训练与指令微调

![Slide 03：上节回顾 训练技巧、预训练与指令微调](/assets/slides/lec06-tokenization/slide-03.jpg)

继续回顾大语言模型训练范式与关键技术：

- **训练技巧**（Training Technique）：
  - Dropout（随机失活）
  - Label Smoothing（标签平滑）
  - 优化算法（Optimization Algorithm）
- **预训练**（Pretraining）：随机跨度掩码恢复（Mask-labeled recovery of random spans）与下一词元预测（Next token prediction）。
- **基于指令模板的多任务有监督微调**（Multitask supervised fine-tuning with instruction templates）：
  - 代表工作：T5、InstructGPT（原页拼写为 InsturctGPT）。

---

### Slide 04 · 本讲议程总览

![Slide 04：本讲议程总览](/assets/slides/lec06-tokenization/slide-04.jpg)

本讲围绕以下五个核心模块展开：

- **子词分词：字节对编码**（Subword tokenization: Byte-Pair-Encoding）
  - 代码走查（Code walk through）
- **基于信息论的词表学习**（Information-theoretic vocabulary, VOLT）
- **大语言模型中的工程实践考量**（Practical Considerations in LLM）
- **词表共享及其对多语言性能的影响**（Vocabulary sharing and impact on multilingual performance）
- **无分词器模型**（Tokenizer-free model, BLT）

---

## 二、分词基础与子词分词（BPE）

### Slide 05 · 分词器与嵌入表查找流程

![Slide 05：分词器与嵌入表查找流程](/assets/slides/lec06-tokenization/slide-05.jpg)

**分词器——将文本切分为基本单元**（Tokenizer – split text into basic units）

页面示意图展示了原始文本进入语言模型的两阶段前端流水线：

1. **输入文本**：`Many words don’t map to one token: indivisible.`（许多单词并不会映射到单个词元，例如 `indivisible`）。
2. **分词阶段**（tokenizer）：
   - 分词器将句子切分为 13 个带边界信息的子词片段（按色块区分）：`Many` | ` words` | ` don` | `'t` | ` map` | ` to` | ` one` | ` token` | `:` | ` ind` | `iv` | `isible` | `.`（可见 `don't` 被切分为 ` don` 与 `'t`，`indivisible` 被切分为 ` ind`、`iv`、`isible` 三个子词）。
   - 每个片段映射为词表中的整数索引序列：

```text
[7085, 2456, 836, 470, 3975, 284, 530, 11241, 25, 773, 452, 12843, 13]
```

3. **嵌入表查找**（embedding table lookup）：依据词元 ID 从嵌入矩阵中取出对应的稠密浮点向量列（图中示例各列向量如 `[2.3, 4.5, ..., 3.8]`、`[-3.2, 5.9, ..., 1.2]`、`[8.3, 4.5, ..., 3.8]` 等），构成后续 Transformer 层的连续输入表示。

---

### Slide 06 · 简单分词：词级分词

![Slide 06：简单分词 词级分词](/assets/slides/lec06-tokenization/slide-06.jpg)

**简单分词——词级分词**（Simple Tokenization – Word-level）

- **词级分词**（Word-level Tokenization）：
  - 按空格和标点符号进行切分。
  - 适用于英语、法语、德语、西班牙语等自带显式词间空格的语言。
  - **特殊处理**：将数字统一替换为特殊词元 `[number]`。
  - **词表规模如何确定**：按词频截断（Cut-off by frequency），其余低频词统一替换为未知词元 `[UNK]`。

页面中部示例展示了句子 `The most eager is Oregon which is enlisting 5,000 drivers in the country’s biggest experiment.` 的词级切分结果（每个蓝底框为一个独立词元）：

```text
[The] [most] [eager] [is] [Oregon] [which] [is] [enlisting] [5,000] [drivers] [in] [the] [country] [’s] [biggest] [experiment] [.]
```

---

### Slide 07 · 词表构建的极简代码示例

![Slide 07：词表构建的极简代码示例](/assets/slides/lec06-tokenization/slide-07.jpg)

**词表——简单示例**（Vocabulary – simple example）

以下 Python 代码展示了按空格切分语料并统计词频字典的最简实现：

```python
from collections import defaultdict

def build_word_dict(file_path):
    word_dict = defaultdict(int)
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            words = line.split()  # Split by spaces
            for word in words:
                word_dict[word] += 1

    return word_dict
```

---

### Slide 08 · 什么是“词”：边界切分的语言学难题

![Slide 08：什么是词 边界切分的语言学难题](/assets/slides/lec06-tokenization/slide-08.jpg)

**什么是词**（What is a word?）

提问：下面这句话中究竟包含多少个词（How many words?）？

> `Bob’s handyman is a do-it-yourself kinda guy, isn’t he?`

图中用箭头标注了英语句子中导致词边界模糊的四类典型语言学现象：

- **附着词素**（Clitic）：指向 `Bob’s` 中的所有格后缀 `’s`。
- **名词-名词复合词**（noun-noun compound）：分别指向 `handyman` 中的 `handy` 与 `man` 两部分。
- **多词表达**（multi-word expression）：分别指向连字符短语 `do-it-yourself` 中的 `do`、`it`、`yourself`。
- **缩略形式**（contraction）：同时指向口语缩略词 `kinda`（kind of）与否定缩略词 `isn’t`（is not）。

---

### Slide 09 · 正字法词定义与无空格语言切分

![Slide 09：正字法词定义与无空格语言切分](/assets/slides/lec06-tokenization/slide-09.jpg)

**词的定义与跨语言边界挑战**（Words）

- **正字法定义**（Orthographic definition）：
  - 书面语中由空白字符（white spaces）分隔的字符串。
  - 口语中对应书面词、由停顿分隔的语音单元。
  - **存在的问题**：面对 `Bob’s handy man is a do-it-yourself kinda guy, isn’t he?` 这类包含附着词素、复合词写法变体（`handy man` 与 `handyman`）、连字符多词表达与缩略词的句子时，单纯按空格切分难以保持一致性。
- **不使用空格的语言如何处理**（What about languages that do not use white spaces?）：
  - 中文例句（图中通过不同颜色标出了各个语义词的切分边界）：
    - 原句：`他` | `昨天` | `晚上` | `去` | `看` | `了` | `消失` | `的` | `她`（连续书写为“他昨天晚上去看了消失的她”）
    - 对应英文释义：`he yesterday night watched lost in stars`

---

### Slide 10 · 词级分词的优缺点

![Slide 10：词级分词的优缺点](/assets/slides/lec06-tokenization/slide-10.jpg)

**词级分词的优缺点**（Pros and Cons of Word-level Tokenization）

- **优点**：实现简单（Easy to implement）。
- **缺点**：
  - **未登录词（OOV）或未知词元问题**：例如新词 `Covid` 在既有词表中不存在。
  - **参数规模与未登录词概率之间的权衡**：
    - **较小词表**：需要学习的嵌入层和输出层参数更少，生成时从更小字典中选择词元更容易，但 OOV 比例更高。
    - **较大词表**：需要学习的参数更多，生成难度增大，但 OOV 比例更低。
  - **难以处理连续书写文字的语言**：如日语、中文、韩语、高棉语（Khmer）等，必须额外依赖独立的分词工具（通常还需要借助神经网络模型完成分词）。

---

### Slide 11 · 字符级分词

![Slide 11：字符级分词](/assets/slides/lec06-tokenization/slide-11.jpg)

**字符级分词**（Character-level Tokenization）

页面顶部绿底框图展示了句子按单字符逐个切分后的序列：

```text
[T] [h] [e] [m] [o] [s] [t] [e] [a] [g] [e] [r] [i] [s] [O] [r] [e] [g] [...]
```

- **基本机制**：每个字母和标点符号都作为一个独立的词元（Each letter and punctuation is a token）。
- **优点**（Pros）：
  - 词表规模极小（部分语言除外，例如汉字数量庞大的中文）。
  - 不存在未登录词（No Out-of-Vocabulary token）。
- **缺点**（Cons）：
  - 单个句子会被展开为极长的序列，显著增加序列建模的计算开销。
  - 单个字符词元本身不承载完整的语义信息（Tokens do not represent semantic meaning）。

---

### Slide 12 · 子词级分词与 BPE 思想

![Slide 12：子词级分词与 BPE 思想](/assets/slides/lec06-tokenization/slide-12.jpg)

**子词级分词**（Subword-level Tokenization）

页面顶部橙底框图展示了同一例句的子词级切分结果，高频词保持完整，派生词与较长词拆分为子词组合：

```text
[The] [most] [eager] [is] [Oregon] [which] [is] [en] [listing] [5,000] [driver] [s] [in] [the] [country] [’s] [big] [g] [est] [experiment] [.]
```

- **目标**（Goal）：
  - 保持适中规模的词表（moderate size vocabulary）。
  - 消除未登录词（no OOV）。
- **核心思想**（Idea）：
  - 用子词序列来表示罕见词或未登录词（represent rare words / OOV by sequence of subwords）。
- **字节对编码**（Byte Pair Encoding, BPE）：
  - 切分出的子词不一定具有语言学上的语义含义（如上例中的 `big` + `g` + `est`）。
  - 最初源于数据压缩算法。

> 参考文献：Philip Gage. *A New Algorithm for Data Compression*, 1994.

---

### Slide 13 · 面向文本的 BPE 词表构建算法

![Slide 13：面向文本的 BPE 词表构建算法](/assets/slides/lec06-tokenization/slide-13.jpg)

**面向文本的字节对编码（BPE）——构建词表**（Byte Pair Encoding (BPE) for Text: Building Vocabulary）

1. **初始化词表**：将所有单字符作为初始词元加入词表（同时加入词尾标记符号 end-of-word symbol），并统计语料中各词的出现频次。
2. **循环迭代直到词表规模达到预设容量**：
   1. 统计语料中所有相邻词元对（successive pairs of tokens）的出现频次；
   2. 对频次排序并选出出现最频繁的词元对；
   3. 将该词元对合并为一个新的词元，并加入词表。
3. **输出最终词表**（Output final vocabulary）。

> 参考文献：Rico Sennrich et al. *Neural Machine Translation of Rare Words with Subword Units*. 2016.

---

### Slide 14 · BPE 合并过程分步示例

![Slide 14：BPE 合并过程分步示例](/assets/slides/lec06-tokenization/slide-14.jpg)

**字节对编码分词过程演示**（Byte-Pair-Encoding Tokenization）

核心步骤概述：
1. 从单字符出发（starting from chars）；
2. 反复合并最高频的相邻词元对以生成新词元（repeatedly merge most frequent pairs to form new tokens）；
3. 直至词表达到固定规模（until reaching a fixed size）。

图中以包含 4 个词的微型语料为例演示了前 4 轮合并过程：

| 原始单词（raw word） | 频次（freq.） |
| :--- | :--- |
| `cat` | 90 |
| `catch` | 50 |
| `rat` | 80 |
| `rattle` | 40 |

从初始字符词表 $\{a, c, e, h, l, t\}$（注：语料还含字符 `r`，图中简写列出了主体字符）出发，词表按合并频次由高到低逐步扩展：

1. **初始词表**：`{a, c, e, h, l, t}`（及 `r`）
2. **第 1 步** `merge('a', 't')`（总频次 $90 + 50 + 80 + 40 = 260$）：新增 `at`，词表变为 `{a, c, e, h, l, t, at}`。
3. **第 2 步** `merge('c', 'at')`（总频次 $90 + 50 = 140$）：新增 `cat`，词表变为 `{a, c, e, h, l, t, at, cat}`。
4. **第 3 步** `merge('r', 'at')`（总频次 $80 + 40 = 120$）：新增 `rat`，词表变为 `{a, c, e, h, l, t, at, cat, rat}`。
5. **第 4 步** `merge('cat', 'c')`（频次 $50$，源于 `catch`）：新增 `catc`，词表变为 `{a, c, e, h, l, t, at, cat, rat, catc}`。

> 参考文献：*Neural Machine Translation of Rare Words with Subword Units*. Sennrich et al., ACL 2016.

---

### Slide 15 · BPE 编码分词推理流程

![Slide 15：BPE 编码分词推理流程](/assets/slides/lec06-tokenization/slide-15.jpg)

**BPE 分词编码**（BPE Tokenization）

利用已构建的 BPE 词表对输入文本执行切分的贪心流程：

- 先按空格或其他分隔符对文本进行预切分（Split text by space or other delimiters）。
- 循环执行以下操作：
  - 贪心查找能够匹配 BPE 词典的最长前缀（greedy find the longest prefix that matches a token in BPE dictionary）；
  - 将匹配前缀切分出来，继续处理剩余部分，直至整个文本切分完毕（split and process the remaining parts until no more text left）。

---

### Slide 16 · 代码示例仓库链接

![Slide 16：代码示例仓库链接](/assets/slides/lec06-tokenization/slide-16.jpg)

**代码示例**（Code Example）

本讲 BPE 分词代码走查对应的官方 Jupyter Notebook 示例位于：

- [llmsys_code_examples/tokenization/tokenization.ipynb](https://github.com/llmsystem/llmsys_code_examples/blob/main/tokenization/tokenization.ipynb)

---

## 三、基于信息论的词表学习（VOLT）

### Slide 17 · 本讲议程（二）：信息论词表学习（VOLT）

![Slide 17：本讲议程 信息论词表学习 VOLT](/assets/slides/lec06-tokenization/slide-17.jpg)

本讲进入第二部分（红色箭头指向当前议题）：

- Subword tokenization: Byte-Pair-Encoding（Code walk through）
- $\Rightarrow$ **基于信息论的词表学习**（Information-theoretic vocabulary, VOLT）
- Practical Considerations in LLM
- Vocabulary sharing and impact on multilingual performance
- Tokenizer-free model (BLT)

---

### Slide 18 · 词表质量度量指标

![Slide 18：词表质量度量指标](/assets/slides/lec06-tokenization/slide-18.jpg)

**如何度量词表质量**（Measuring Vocabulary）

衡量一个词表对语料的压缩与表达能力，常用三类量化指标：

- **压缩率指标**（Compression）：
  - **每词元平均字节数**（average number of bytes per token, BPT）：

$$BPT = \frac{\#\text{ utf8 bytes}}{\#\text{tokens}}$$

  - **归一化序列长度**（normalized sequence length, NSL），通常以 LLaMA 分词器的输出词元数作为基准：

$$NSL = \frac{\#\text{tokens}}{\#\text{tokens in LLaMA}}$$

  - **归一化熵**（normalized entropy）：见下一页详解。

---

### Slide 19 · 寻找最优词表：规模与归一化熵的权衡

![Slide 19：寻找最优词表 规模与归一化熵的权衡](/assets/slides/lec06-tokenization/slide-19.jpg)

**寻找最优词表**（Find Optimal Vocabulary）

子词层面存在大量可能的候选词表（Numerous possible vocabularies at the sub-word level）。页面对比了三种不同规模的候选词表：

- **1k 词元词表**（Vocab 1k tokens）：下方标注笑脸与 **Size**，表示它在**词表规模与参数开销**维度最优。
- **10k 词元词表**（Vocab 10k tokens）：介于两者之间的折中规模。
- **30k 词元词表**（Vocab 30k tokens）：上方标注笑脸与 **Normalized Entropy**，表示它在**归一化熵**（压缩与低歧义性）维度更优。

核心问题：
- 哪一个词表能带来更好的自然语言生成（NLG）与机器翻译（MT）性能？
- 传统方法（**BPE-Search**）必须对不同候选词表反复执行完整的模型训练与测试，计算代价极高。

> 参考文献：Xu, Zhou, Gan, Zheng, Li. *Vocabulary Learning via Optimal Transport for Neural Machine Translation*. ACL 2021a.

---

### Slide 20 · VOLT：利用归一化熵学习词表

![Slide 20：VOLT 利用归一化熵学习词表](/assets/slides/lec06-tokenization/slide-20.jpg)

**VOLT：利用熵学习词表**（VOLT: Using entropy to learn vocabulary）

- **归一化熵**（Normalized Entropy）定义为：

$$\mathcal{H}(v) = -\frac{1}{l_v} \sum_{i \in v} P(i) \log P(i)$$

  - 其中 $P(i)$ 表示词元 $i$ 在语料中的出现概率（token prob.）；
  - $l_v$ 表示词表 $v$ 中所有词元的平均字符长度（average number of chars for $v$'s all tokens）。

- **物理含义**：衡量**每字符语义信息量**（semantic-information-per-char）。
  - 数值越小越理想：歧义性更低，模型更容易生成（Smaller is favorable. Less ambiguity and easy to generate）。

页面下方以同一份文本的两种分词统计对比说明（右侧词表旁标注笑脸表示更优）：

| 方案 A：字符级词表（$\mathcal{H}(v) = 1.37$） | 频次（count） | 方案 B：合并子词词表（$\mathcal{H}(v) = 0.14$） | 频次（count） |
| :--- | :--- | :--- | :--- |
| `a` | 200 | `a` | 100 |
| `e` | 90 | `aes` | 90 |
| `c` | 30 | `cat` | 30 |
| `t` | 30 | — | — |
| `s` | 90 | — | — |

对比可见，将高频共现字符组合为子词 `aes` 和 `cat` 后，词元平均长度 $l_v$ 增大且分布更集中，归一化熵从 $1.37$ 大幅降至 $0.14$。

---

### Slide 21 · MUV：新增词元的信息边际效用

![Slide 21：MUV 新增词元的信息边际效用](/assets/slides/lec06-tokenization/slide-21.jpg)

**MUV：增加词元的信息效用**（MUV: Utility of Information for Adding Tokens）

借鉴经济学中的边际效用概念，VOLT 将词表优化建模为收益与成本的权衡：

- **价值**（Value）：归一化熵（Normalized Entropy，图中以钻石图标表示）。
- **成本**（Cost）：词表规模（Size，图中以钱袋图标表示）。
- **词表信息边际效用**（Marginal Utility of information for Vocabulary, MUV）：

$$M_{v_k \to v_{k+m}} = -\frac{H(v_k) - H(v_{k+m})}{m}$$

  - 本质上是归一化熵关于词表规模的**负梯度**（Negative gradients of normalized entropy to size，注：按公式符号约定衡量扩大词表带来熵下降的速率）。
  - 直观含义：衡量每新增一个词元所带来的信息收益（How much value each token brings）。

> 参考文献：Xu, Zhou, Gan, Zheng, Lei Li. *Vocabulary Learning via Optimal Transport for Neural Machine Translation*. ACL 2021a.

---

### Slide 22 · MUV 是机器翻译性能的良好指示器

![Slide 22：MUV 是机器翻译性能的良好指示器](/assets/slides/lec06-tokenization/slide-22.jpg)

**MUV 是衡量机器翻译性能的优良指示器**（MUV is good indicator for MT performance）

- **MUV 曲线上的性价比最优点**（Cost-effective point in MUV curve）：
  - 最大 MUV 对应的词表规模往往取得最高的 BLEU 分数（maximum MUV $\Rightarrow$ best BLEU）。

页面下方以世界语（Eo）机器翻译数据集的两幅关联曲线图进行实证：

- **左图**（Entropy 与 BLEU 随词表规模 Size 的变化）：
  - 横轴为词表规模（约 $3000$ 至 $9000$），左纵轴为归一化熵 Entropy（红色三角实线，随词表增大从约 $3.95$ 单调下降至 $3.63$），右纵轴为翻译指标 BLEU（蓝色圆点实线，呈先升后降的倒 U 形，在词表规模约 $5000$ 处达到最高点约 $29.6$，并在 $7500$ 之后急剧跌至 $27.2$）。
  - 图中在规模约 $5000$ 的熵曲线位置标有红色五角星，在对应的 BLEU 峰值处标有红圈。
- **右图**（MUV 随词表规模 Vocabulary 的变化）：
  - 横轴为词表规模，纵轴为 MUV（量级 $10^{-5}$，绿色三角虚线）。MUV 从规模约 $3200$ 时的 $1.4 \times 10^{-5}$ 快速上升，在约 $5000$–$5700$ 区间达到全局最大值约 $5.5 \times 10^{-5}$（红圈标出），随后回落。
  - 一条灰色虚线箭头直接连接右图 MUV 最高点与左图 BLEU 最高点，直观印证了 **MUV 极大值点与最优翻译质量高度重合**。

> 参考文献：Xu, Zhou, Gan, Zheng, Lei Li. *Vocabulary Learning via Optimal Transport for Neural Machine Translation*. ACL 2021a.

---

### Slide 23 · MUV 与 BLEU 的跨任务相关性验证

![Slide 23：MUV 与 BLEU 的跨任务相关性验证](/assets/slides/lec06-tokenization/slide-23.jpg)

**MUV 指示机器翻译性能**（MUV Indicates MT Performance）

- 在多达三分之二的翻译任务中，MUV 与 BLEU 之间存在显著正相关（MUV and BLEU are correlated on two-thirds of tasks）。
- MUV 是一种无需反复训练模型即可快速筛选词表的**良好粗粒度评估指标**（A good coarse-grained evaluation metric）。

页面两幅实验图进一步支撑该结论：

- **左图**（跨任务 Spearman 相关性直方图与核密度曲线）：横轴为 Spearman 相关系数（从 $-0.75$ 到 $1.00$），纵轴为任务计数（Count，$0$ 到 $12$）。分布明显向右偏斜，绝大多数任务落在正相关区间，其中 $[0.75, 1.00]$ 区间任务数最高（达 12 个）。
- **右图**（MUV 与 BLEU 叠加对比曲线）：在同一横轴（Vocabulary 规模 $4000$–$8000$）下直接叠绘 MUV（绿色虚线，左轴 $10^{-5}$ 量级）与 BLEU（蓝色虚线，右轴 $27.5$–$29.5$），可见两条曲线的上升、峰值平台与下降趋势高度同步。

> 参考文献：Xu, Zhou, Gan, Zheng, Lei Li. *Vocabulary Learning via Optimal Transport for Neural Machine Translation*. ACL 2021a.

---

### Slide 24 · VOLT：通过最优传输构建词表

![Slide 24：VOLT 通过最优传输构建词表](/assets/slides/lec06-tokenization/slide-24.jpg)

**VOLT：通过传输过程构建词表**（VOLT: Vocabulary Building via Transportation）

页面上方流程图完整呈现了将语料字符分布“传输”到子词词表分布的建模思想：

1. **语料到字符词表**（Corpus $\to$ Char Vocab）：统计原始语料中各字符频次 $\#\text{chr}$，例如 `a: 200`、`b: 100`、`c: 100`。
2. **枚举可行组合构成传输矩阵**（Enumerating possible compositions $\to$ Transport Matrices）：列维度为所有候选词元（all candidate tokens，例如 100k 规模，图中示意为 `a, b, c, ab, bc, ac, abc, ...`），行维度为字符集 `{a, b, c}`。矩阵元素表示将某字符的出现次数分配给某个候选词元的传输量（例如图中将 `a` 的 200 次拆分为 160 次给 `a`、40 次给 `ac`；`b` 的 100 次全给 `b`；`c` 的 100 次拆分为 60 次给 `c`、40 次给 `ac`）。
3. **求解最优组合得到目标词表**（Finding the optimal composition $\to$ Token Vocab）：汇总每列得到的目标词元频次 $\#\text{tok}$ 为 `a: 160`、`b: 100`、`c: 60`、`ac: 40`。

页面下方给出优化目标的转化：
- 将字符出现频次传输至词元出现频次（Transport character occurrences to token occurrences）。
- 最大化词表的 MUV：

$$\max\; -\big(H(V_{t+1}) - H(V_t)\big)$$

- 转为最大化其下界，从而归约为**最优传输问题**（Optimal Transport）：

$$\max_t \big(\max H(V_t) - \max H(V_{t+1})\big)$$

> 参考文献：Xu, Zhou, Gan, Zheng, Lei Li. *Vocabulary Learning via Optimal Transport for Neural Machine Translation*. ACL 2021a.

---

### Slide 25 · 将 MUV 优化归约为最优传输问题

![Slide 25：将 MUV 优化归约为最优传输问题](/assets/slides/lec06-tokenization/slide-25.jpg)

**将 MUV 优化归约为最优传输**（Reducing MUV Optimization to OT）

- **具有最大 MUV 的词表**：
  - 对应规模为 $t$ 的词表与更小规模（$< t$）词表之间**每字符信息量**（IPC, Information Per Character）的最大差值。
  - 原始优化目标：

$$\max\; -\big(H(V_{t+1}) - H(V_t)\big)$$

- **直接求解不可行**（Intractable），因此转而最大化其下界（maximize lower-bound）：

$$\max_t \big(\max H(V_t) - \max H(V_{t+1})\big)$$

- **关键归约**：在给定规模下求解内层的最大化熵问题 $\max_v H(v)$ 等价于求解一个**最优传输**（Optimal Transport）问题。

> 参考文献：Xu, Zhou, Gan, Zheng, Li. *Vocabulary Learning via Optimal Transport for Neural Machine Translation*. ACL 2021.

---

### Slide 26 · VOLT 求解最优词表的熵正则化最优传输建模

![Slide 26：VOLT 求解最优词表的熵正则化最优传输建模](/assets/slides/lec06-tokenization/slide-26.jpg)

**VOLT：求解最优词表**（VOLT: Finding the Optimal Vocabulary）

- **熵正则化最优传输**（Entropy-regularized Optimal Transport）形式化问题如下：

$$\min_{P \in \mathbb{R}^{m \times n}} \langle D, P \rangle - H(P)$$

约束条件（subject to）：

$$\forall i \in \mathrm{Char},\quad \sum_{j \in V_n} P_{i,j} = \hat{P}(i)$$

$$\forall j \in V_n,\quad \left| \sum_{i \in \mathrm{Char}} P_{i,j} - \hat{P}(j) \right| = \epsilon$$

- **求解算法**：采用 **Sinkhorn 算法**（Sinkhorn's algorithm，源自 Sinkhorn 1967）高效迭代求解上述熵正则化最优传输矩阵 $P$。

右侧图示具体给出了传输矩阵 $P$ 与代价矩阵 $D$ 的构造（行表示字符 `Char` $\{a, b, c\}$，列表示候选词元 `Tok` $\{a, ab, bc\}$）：

- **传输矩阵** $P$：

| Char \ Tok | `a` | `ab` | `bc` |
| :--- | :--- | :--- | :--- |
| `a` | $P_{a,a}$ | $P_{a,ab}$ | $P_{a,bc}$ |
| `b` | $P_{b,a}$ | $P_{b,ab}$ | $P_{b,bc}$ |
| `c` | $P_{c,a}$ | $P_{c,ab}$ | $P_{c,bc}$ |

- **代价矩阵** $D$（当字符 $i$ 不属于词元 $j$ 时，传输代价设为 $\infty$ 以禁止非法传输；当字符 $i$ 属于长度为 $L$ 的词元 $j$ 时，代价与 $\ln L$ 相关）：

| Char \ Tok | `a` | `ab` | `bc` |
| :--- | :--- | :--- | :--- |
| `a` | $0$ | $\ln 2$ | $\infty$ |
| `b` | $\infty$ | $\ln 2$ | $\ln 2$ |
| `c` | $\infty$ | $\infty$ | $\ln 2$ |

> 参考文献：Xu, Zhou, Gan, Zheng, Lei Li. *Vocabulary Learning via Optimal Transport for Neural Machine Translation*. ACL 2021a.

---

### Slide 27 · 基于 VOLT 词表的编码与解码流程

![Slide 27：基于 VOLT 词表的编码与解码流程](/assets/slides/lec06-tokenization/slide-27.jpg)

**VOLT 的编码与解码**（Encoding and Decoding with VOLT）

- VOLT 使用与 BPE 类似的**贪心策略**，基于构建好的子词词表对文本进行编码。
- 词表中完整包含所有基础字符（basic characters）：
  - 编码文本时，首先将句子切分为字符级词元序列；
  - 随后，只要两个相邻词元合并后的结果存在于 OT 求解得到的词表中，就将它们合并为一个词元；
  - 重复该合并过程，直到没有任何相邻词元可以继续合并为止；
  - 词表外的词元会自动拆分为更小的词元（直至回退到基础字符），从而避免 OOV。

---

## 四、LLM 分词的工程实践考量

### Slide 28 · 本讲议程（三）：LLM 分词的工程实践

![Slide 28：本讲议程 LLM 分词的工程实践](/assets/slides/lec06-tokenization/slide-28.jpg)

本讲进入第三部分（红色箭头指向当前议题）：

- Subword tokenization: Byte-Pair-Encoding（Code walk through）
- Information-theoretic vocabulary (VOLT)
- $\Rightarrow$ **大语言模型分词的工程实践考量**（Practical Considerations in LLM Tokenization）
- Vocabulary sharing and impact on multilingual performance
- Tokenizer-free model (BLT)

---

### Slide 29 · 大语言模型分词的五大实践议题

![Slide 29：大语言模型分词的五大实践议题](/assets/slides/lec06-tokenization/slide-29.jpg)

**LLM 中的工程实践考量**（Practical Consideration in LLMs）

构建现代大语言模型分词系统时，需要系统性地权衡以下五个工程维度：

- **数据去重**（deduplication）
- **SentencePiece 与现代子词分词工具**（sentencepiece）
- **编程语言代码处理**（Code / programming languages）
- **数字与数学表达处理**（Numbers）
- **多语言支持**（multilingual）

---

### Slide 30 · 预训练语料去重与过滤（以 LLaMA 3 为例）

![Slide 30：预训练语料去重与过滤](/assets/slides/lec06-tokenization/slide-30.jpg)

**语料去重与过滤**（Corpus Deduplication and Filtering）

分词器词表分布与预训练数据质量高度耦合，以 LLaMA 3 的语料预处理管线为例：

- **LLaMA 3 的三级去重策略**：
  - **URL 级去重**（url level dedup）；
  - **文档级去重**：使用 MinHash 算法检测并移除近似重复文档（document level dedup using minHash）；
  - **行级去重**：每 3000 万（30M）篇文档计算一次 64 位 SHA-1 哈希值，用于清除网页模板样板文本（boilerplate），例如导航菜单、Cookie 警告横幅、联系信息等。
- **质量过滤**（Filter）：
  - 过滤单行内出现大量 n-gram 重复的文本；
  - 基于敏感词/脏话计数（“dirty word” counting）进行过滤；
  - 过滤词元分布与整体语料分布的 KL 散度（KL divergence）过大的异常文档。

---

### Slide 31 · 现代子词分词方法：BBPE、WordPiece 与 SentencePiece

![Slide 31：现代子词分词方法 BBPE、WordPiece 与 SentencePiece](/assets/slides/lec06-tokenization/slide-31.jpg)

**现代子词分词**（Modern Subword Tokenization）

主流大语言模型广泛采用以下三类改进子词分词方案：

- **BBPE**（字节级 BPE，Byte-level BPE）：面向所有语言通用（universal for all languages）
  - 将任意语言的文本统一视为 Unicode 字节（UTF-8 字节）序列，彻底消除未知字符问题。
- **WordPiece**：
  - 与 BPE 类似，但合并准则不是选取频次最高的相邻词元对，而是在能够最大化条件概率 $p(b \mid a)$（实质上衡量互信息增益）时合并词元 $a$ 与 $b$。
- **SentencePiece**：
  - 以统一且无损的方式处理空格和标点符号；
  - 直接在原始句子上操作，将普通空格 `' '` 替换为特殊元符号 `▁`（Unicode 编码 `U+2581`）；
  - 随后拆分为字符并执行 BPE（或 Unigram）算法，从而保证编码与解码完全可逆且语言无关。

> 参考文献：Kudo and Richardson, *SentencePiece*, 2018.

---

### Slide 32 · 代码处理：基于正则表达式的预分词

![Slide 32：代码处理 基于正则表达式的预分词](/assets/slides/lec06-tokenization/slide-32.jpg)

**处理代码：预分词**（Handling Code: Pre-tokenization）

在执行 BPE 合并之前，现代分词器会先用**正则表达式**（regular expression）对输入序列进行预切分（Using regular expression to split the sequences），以控制跨字符类别的合并边界。

页面展示了 **GPT-4** 使用的分段正则表达式及其各分支的语义标注：

```regex
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

图中自左向右以不同颜色标出了 7 个正则分支的职责：

1. `(?i:'s|'t|'re|'ve|'m|'ll|'d)`：**英语缩略词后缀**（English contractions），不区分大小写。
2. `[^\r\n\p{L}\p{N}]?\p{L}+`：**单词及带单前缀符号的标识符**（Words）——允许字母序列前附带至多一个非换行/非字母/非数字字符。
3. `\p{N}{1,3}`：**数字块**（Digits），强制按 1 至 3 位数字切分，避免长数字碎片化或无限膨胀。
4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`：**非字母数字字符**（Non-alphanumeric），如标点符号与运算符序列（可带可选前导空格与尾随换行）。
5. `\s*[\r\n]+`：**换行符**（Line breaks）。
6. `\s+(?!\S)`：**尾随空白符**（Trailing whitespace），常用于保留代码缩进结构。
7. `\s+`：**普通空白符**（whitespace）。

- **代码场景示例**：由于第 2 分支允许单个前导非字母字符与后续字母一起进入预分词块，像 Python 中的方法调用 `.append` 可以整体合并为**单个词元**（`.append => a single token`），大幅提升代码压缩效率。

> 参考文献：Dagan et al. *Getting the most out of your tokenizer for pre-training and domain adaptation*. ICML 2024.

---

### Slide 33 · 数值处理：以 xVal 赋能 LLM 数学与科学计算

![Slide 33：数值处理 以 xVal 赋能 LLM 数学与科学计算](/assets/slides/lec06-tokenization/slide-33.jpg)

**处理数字：赋予大语言模型数学计算能力**（Handling numbers: Enable math in LLM）

常规子词分词会将浮点数切碎为多个离散符号，丢失数值的连续几何结构。页面展示了 **xVal**（连续数值分词方案）的编码与解码完整架构：

- **左侧：编码流程**（Encoding）
  - 以科学文本 `5 trials at pH 7.4` 为例：
  - 将输入拆分为并行的文本流 $x_{\text{text}}$ 与数值流 $x_{\text{num}}$：
    - $x_{\text{text}} = [\text{[NUM]},\; \text{trials},\; \text{at},\; \text{pH},\; \text{[NUM]}]$
    - $x_{\text{num}} = [5,\; -,\; -,\; -,\; 7.4]$
  - 查表映射为离散词元 ID 序列：`token = [[1], [320], [5], [9720], [1]]`（其中 `[NUM]` 对应的固定 ID 为 `1`）。
  - 构造最终输入嵌入 $h_{\text{emb}}$：普通文本词元直接使用其标准嵌入向量；而数值位置的 `[NUM]` 嵌入向量则会与对应的连续实数值（`5.0` 与 `7.4`）做**标量逐元素相乘**（$\odot$），从而将连续数值大小直接编码进向量幅值中。
  - **与传统文本数字编码的对比**（Comparison to text-based encoding，图中底部灰框）：
    - 传统方案将 `5` 和 `7.4` 展开为科学计数法字符序列：$x_{\text{text}} = [\text{+}, \text{500}, \text{e-2}, \text{trials}, \text{at}, \text{pH}, \text{+}, \text{740}, \text{e-2}]$，对应 9 个离散词元 `[[82], [9283], [402], [320], [5], [9720], [82], [9523], [402]]`，序列显著拉长且破坏了数值连续性。

- **右侧：解码流程**（Decoding）
  - 经过 $N$ 层 `Transformer Block` 后，隐藏状态并行送入两个输出头：
    - **词元预测头**（Token Head）：输出词表 Logits，负责预测常规词元（如 `at`）或特殊占位符 `[NUM]`；
    - **数值回归头**（Number Head）：直接回归连续实数（如图中预测出 `7.5`）。
  - 当 Token Head 选中 `[NUM]` 时，图中开关（switch）闭合，将 Number Head 输出的连续数值 `7.5` 填入输出序列，生成 `5 trials at pH 7.4 to 7.5`。

> 参考文献：*xVal: A Continuous Numerical Tokenization for Scientific Language Models*. Golkar et al., 2023.

---

### Slide 34 · LLaMA 3 的多语言词表扩容

![Slide 34：LLaMA 3 的多语言词表扩容](/assets/slides/lec06-tokenization/slide-34.jpg)

**LLaMA 3 的多语言词表**（LLaMA3's multilingual vocabulary）

- **词表规模演进**：从 LLaMA 2 的 **32k** 词元大幅扩展至 LLaMA 3.1 的 **128k** 词元（`32k (LLaMA 2) -> 128k tokens (LLaMA 3.1)`）：
  - 其中 **100k** 词元源自 OpenAI 的 `tiktoken` 词表（从原 200k 词表中选取）；
  - 额外 **28k** 词元专门分配给多语言支持（allocated to multilingual）。

页面下方两幅柱状图对比了 LLaMA 2（左图 `llama2-vocab`）与 LLaMA 3（右图 `llama3-vocab`）词表中按语言划分的子词数量分布（纵轴为 Total Subwords，横轴按语种从高到低排列）：

- **左图**（LLaMA 2）：纵轴上限为 4000，英语（`en`）独占约 3800 个子词，法语（`fr`）、德语（`de`）紧随其后；而位于长尾的非拉丁语系语言（如简体中文 `zh-cn`、日语 `ja`、阿拉伯语 `ar`、印地语 `hi`、泰语 `th`、泰卢固语 `te` 等）几乎跌落至接近零的水平。
- **右图**（LLaMA 3）：纵轴上限扩大近 5 倍至约 18500，英语子词增至约 18500 个，法、德等欧洲语言提升至 5000–6500 个，同时原先几乎为零的中、日、阿、印、泰等多种非拉丁语言也获得了数千级子词配额，显著缓解了长尾语言的过度切分问题。

> 图表来源：[Exploring Multilingual Aspects and Tokenization](https://www.icodeformybhasa.com/p/exploring-multilingual-aspects-and)

---

### Slide 35 · 多语言词表的构建策略

![Slide 35：多语言词表的构建策略](/assets/slides/lec06-tokenization/slide-35.jpg)

**如何构建多语言词表**（How to construct multilingual vocabulary?）

实践中构建多语言共享词表主要有三种代表性策略：

1. **联合语料直接训练 BPE**：将多种语言的文档按比例混合（例如 LLaMA 3 涵盖 176 种语言，非英语多语言数据约占总文本的 8%），随后在合并后的联合语料上运行 BPE。
2. **分语言等量获取后合并**：为每种语言分别训练并提取相同数量的 BPE 词元，再将各语言词表取并集合并。
3. **基于平均对数概率均衡容量分配**：通过平衡各语言的平均对数概率（average log probability, ALP）来按需分配每种语言的词表容量，避免资源丰富的语言过度挤占低资源语言空间。

> 参考文献：
> - Zheng et al. *Allocating large vocabulary capacity for crosslingual language model pre-training*. EMNLP 2021.
> - Liang et al. *XLM-V: Overcoming the Vocabulary Bottleneck in Multilingual Masked Language Models*. EMNLP 2023.

---

### Slide 36 · 在线分词演示工具

![Slide 36：在线分词演示工具](/assets/slides/lec06-tokenization/slide-36.jpg)

**课堂演示工具**（Demo）

本页提供两个交互式在线分词器可视化演示网站，用于直观对比 LLaMA 与 GPT 系列分词器在不同语言、数字及代码上的切分结果：

- LLaMA 分词器交互演示：[https://belladoreai.github.io/llama-tokenizer-js/example-demo/build/](https://belladoreai.github.io/llama-tokenizer-js/example-demo/build/)
- GPT 免费在线分词器：[https://koala.sh/tools/free-gpt-tokenizer](https://koala.sh/tools/free-gpt-tokenizer)

---

## 五、词表共享与多语言性能影响

### Slide 37 · 本讲议程（四）：词表共享与多语言性能

![Slide 37：本讲议程 词表共享与多语言性能](/assets/slides/lec06-tokenization/slide-37.jpg)

本讲进入第四部分（红色箭头指向当前议题）：

- Subword tokenization: Byte-Pair-Encoding（Code walk through）
- Information-theoretic vocabulary (VOLT)
- Practical Considerations in LLM
- $\Rightarrow$ **词表共享及其对多语言性能的影响**（Vocabulary sharing and impact on multilingual performance）
- Tokenizer-free model (BLT)

---

### Slide 38 · 跨语言词表共享现象示例

![Slide 38：跨语言词表共享现象示例](/assets/slides/lec06-tokenization/slide-38.jpg)

**词表共享**（Vocabulary Sharing）

同源或共享拉丁字母的欧洲语言在拼写上存在高度重叠，天然共享大量子词词元。页面以“电视”一词在八种语言中的拼写为例：

| 语言 | 拼写形式 | 语言 | 拼写形式 |
| :--- | :--- | :--- | :--- |
| **英语**（English） | `television` | **西班牙语**（Spanish） | `televisión` |
| **法语**（French） | `television` | **意大利语**（Italian） | `television` |
| **荷兰语**（Dutch） | `televisie` | **葡萄牙语**（Portuguese） | `televisão` |
| **瑞典语**（Swedish） | `television` | **芬兰语**（Finnish） | `televisio` |

---

### Slide 39 · LLM 词嵌入微调实验设置

![Slide 39：LLM 词嵌入微调实验设置](/assets/slides/lec06-tokenization/slide-39.jpg)

**大语言模型的嵌入微调实验**（Embedding Finetuning for LLM）

为探究词表共享如何影响大语言模型的多语言迁移能力，实验设计如下：

- 使用 1 万（10k）条双语平行语料构建小型指令微调数据集（instruction-finetuning dataset）。
- 在该数据集上微调 **LLaMA-7B** 模型。
- 分别评估微调后的两类翻译性能：
  - **有监督双语方向**（bilingual）：训练数据直接覆盖的目标翻译方向；
  - **其余所有方向**（multilingual）：未在本次微调数据中出现的其他跨语言翻译方向。

> 参考文献：*How Vocabulary Sharing Facilitates Multilingualism in LLaMA?* Yuan et al., ACL 2024.

---

### Slide 40 · 嵌入微调对双语与多语言翻译的四象限影响

![Slide 40：嵌入微调对双语与多语言翻译的四象限影响](/assets/slides/lec06-tokenization/slide-40.jpg)

**嵌入微调是否同时提升双语与多语言翻译性能**（Does embedding FT promote bilingual & multilingual translation performance?）

实验结果按微调前后**双语方向**与**多语言方向**的性能涨跌划分为四个象限（表中高亮标出了反直觉的“利他象限”）：

| 象限（Quadrant） | 双语性能（Bilingual） | 多语言性能（Multilingual） | 代表语言（Case Languages） |
| :--- | :---: | :---: | :--- |
| **互惠象限**（Reciprocal） | $\uparrow$ | $\uparrow$ | `cs`（捷克语）、`da`（丹麦语）、`fr`（法语）、`de`（德语） |
| **利他象限**（Altruistic，原表黄色高亮） | $\downarrow$ | $\uparrow$ | `ar`（阿拉伯语）、`vi`（越南语）、`zh`（中文）、`ko`（韩语） |
| **停滞象限**（Stagnant） | $\downarrow$ | $\downarrow$ | `km`（高棉语，原表写作 `Km`）、`lo`（老挝语）、`gu`（古吉拉特语）、`te`（泰卢固语） |
| **利己象限**（Selfish） | $\uparrow$ | $\downarrow$ | `hi`（印地语） |

> 参考文献：*How Vocabulary Sharing Facilitates Multilingualism in LLaMA?* Yuan et al., ACL 2024.

---

### Slide 41 · 双语微调象限分布散点图与核心发现

![Slide 41：双语微调象限分布散点图与核心发现](/assets/slides/lec06-tokenization/slide-41.jpg)

**在双语数据上微调并不总能给有监督方向带来收益**（Fine-tuning on bilingual data does not always bring benefits to supervised direction!）

右侧散点图以二维坐标直观展示了各语种在微调后的性能变化分布：

- **横轴**：双语方向性能变化（Bilingual Performance，范围约 $-25$ 至 $+20$）。
- **纵轴**：多语言方向性能变化（Multilingual Performance，范围约 $-2.0$ 至 $+2.7$）。
- **图例区分**：深蓝色点表示**印欧语系语言**（Indo-European），浅橙色点表示**非印欧语系语言**（Non Indo-European）。
- **象限分布特征**：
  - **第一象限**（Reciprocal Quadrant，右上）：绝大多数为印欧语系语言（蓝点集中），由于与英语共享大量拉丁子词，微调实现双语与多语言双赢。
  - **第二象限**（Altruistic Quadrant，左上）：聚集了 `ar`、`vi`、`zh`、`ko` 等非印欧语系语言（橙点为主），有监督方向自身反而轻微下降，但跨语言泛化（多语言性能）明显上升。
  - **第三象限**（Stagnant Quadrant，左下）：聚集了大量非印欧低资源语言（如高棉语、老挝语等），双语与多语言性能双双下滑。
  - **第四象限**（Selfish Quadrant，右下）：仅有极少数点（如印地语 `hi`），双语提升而多语言下降。

> 参考文献：*How Vocabulary Sharing Facilitates Multilingualism in LLaMA?* Yuan et al., ACL 2024.

---

### Slide 42 · 停滞象限的成因：BBPE 过度切分与缩短策略

![Slide 42：停滞象限的成因 BBPE 过度切分与缩短策略](/assets/slides/lec06-tokenization/slide-42.jpg)

**停滞象限——过度切分问题**（Stagnant Quadrant – Over-tokenization）

- **根因分析**：对于词表覆盖不足的语言，字节级 BPE（Byte-BPE / BBPE）会回退到原始 UTF-8 字节层，生成的字节级词元序列长度远超原始字符数。
- **典型示例**：单个汉字 **饕** `[tāo]`（意为 gluttonous）在 LLaMA 分词器下被切分为三个字节级词元：`[227, 234, 260]`。
- **改进启示**（Implication for improvement）：
  - **序列缩短**（shortening）：由于同一 Unicode 区段的字符共享相同的 UTF-8 字节前缀（如 `227`），可以移除该公共前缀 `227`，在不破坏区分度的前提下直接缩短词元序列长度。

> 参考文献：*How Vocabulary Sharing Facilitates Multilingualism in LLaMA?* Yuan et al., ACL 2024.

---

### Slide 43 · 停滞象限改进对比：词表扩展与前缀缩短

![Slide 43：停滞象限改进对比 词表扩展与前缀缩短](/assets/slides/lec06-tokenization/slide-43.jpg)

**停滞象限改进方案对比：扩展词表 vs. 序列缩短**（Stagnant Quadrant: expanding vocab $\downarrow$ / shortening $\uparrow$）

页面标题用向下的大拇指标注了**词表扩展**（expanding vocab）效果不佳，用向上的大拇指肯定了**序列缩短**（shortening）的有效性。

柱状图对比了三种方法在四个停滞象限翻译方向（`en→km`、`en→lo`、`en→gu`、`en→te`）上的性能得分（纵轴 0–22）：

| 翻译方向 | Full Tuning（橙柱） | Extend Vocab（蓝柱） | Shorten（紫柱） |
| :--- | :---: | :---: | :---: |
| `en→km`（英译高棉语） | ~10.1 | ~11.8 | **~12.6** |
| `en→lo`（英译老挝语） | ~7.1 | ~7.0 | **~9.2** |
| `en→gu`（英译古吉拉特语） | ~10.0 | ~0.5（显著崩溃） | **~11.3** |
| `en→te`（英译泰卢固语） | ~17.3 | ~7.3（大幅下降） | **~21.5** |

核心结论：在小规模微调数据下强行扩展词表（Extend Vocab）会引入大量未充分训练的新嵌入向量，在 `en→gu` 与 `en→te` 上反而导致性能暴跌；而直接去除公共字节前缀的 **Shorten** 策略无需新增词表参数即可稳定超越 Full Tuning 与 Extend Vocab，在全部四个方向上均取得最高分数。

> 参考文献：*How Vocabulary Sharing Facilitates Multilingualism in LLaMA?* Yuan et al., ACL 2024.

---

## 六、无分词器模型与课程总结

### Slide 44 · 无分词器模型：字节潜变量 Transformer（BLT）

![Slide 44：无分词器模型 字节潜变量 Transformer BLT](/assets/slides/lec06-tokenization/slide-44.jpg)

**无分词器模型——字节潜变量 Transformer**（Tokenizer-free Model – Byte Latent Transformer, BLT）

页面架构图自底向上展示了 BLT 彻底摒弃静态词表分词器、直接基于原始字节流进行动态分块（Patching）的五步推理流水线（输入字节流为 `<s> B e t t e r _ t h a n _ B P E`，输出下一字节预测为 `B e t t e r _ t h a n _ B P E !`）：

1. **字节级小型 Transformer 编码字节流**（1. Byte-Level Small Transformer Encodes Byte Stream）：
   - 底部轻量级 **Local Encoder** 直接读取原始字节序列，并结合图中最底部的小型语言模型熵曲线（纵轴为预测熵 $H$，橙色虚线为阈值 $\theta$）动态定位高熵边界（即信息量突增处，作为新 Patch 的起点）。
2. **基于熵的跨注意力字节分组为 Patch**（2. Entropy-Based Grouping of Bytes Into Patches via Cross-Attn）：
   - 根据熵阈值 $\theta$ 将变长的连续字节（图中示意为 4 组变长字节块）通过交叉注意力（Cross-Attention）汇聚为紧凑的潜变量 Patch 向量序列。
3. **大型潜变量 Transformer 预测下一个 Patch**（3. Large Latent Transformer Predicts Next Patch）：
   - 主体计算量集中在大规模全局 **Latent Transformer** 上，它在压缩后的 Patch 级别执行自回归序列建模，动态将算力分配给高信息密度区域。
4. **通过跨注意力将 Patch 解包回字节序列**（4. Unpatching to Byte Sequence via Cross-Attn）：
   - 将 Latent Transformer 输出的 Patch 表示，结合来自 Local Encoder 左侧残差捷径传递的字节级隐藏状态，经由交叉注意力还原为逐字节表示。
5. **字节级小型 Transformer 执行下一字节预测**（5. Small Byte-Level Transformer Makes Next-Byte Prediction）：
   - 顶部轻量级 **Local Decoder** 基于还原后的字节表示逐字节解码生成最终文本。

> 参考文献：Pagnoni et al. *Byte Latent Transformer: Patches Scale Better Than Tokens*. 2024.

---

### Slide 45 · 本讲总结

![Slide 45：本讲总结](/assets/slides/lec06-tokenization/slide-45.jpg)

**总结**（Summary）

- **子词分词：字节对编码**（BPE）：
  - 迭代合并语料中出现频次最高的相邻词元对。
- **基于信息论的词表学习**（VOLT）：
  - 通过求解熵约束最优传输问题自动寻找最优词表。
- **基于正则表达式的预分词**（Pre-tokenization through regex）：
  - 规范代码、缩略词、空白与数字的切分边界。
- **数值处理**（Number treatment）：
  - 通过专用数字切分或连续数值编码（如 xVal）支撑 LLM 的数学与科学推理能力。
- **词表共享对多语言性能的影响**：
  - 理解四象限迁移行为，并掌握解决停滞象限（Stagnant Quadrant）语言过度切分问题的方法（如前缀缩短策略）。

---

### Slide 46 · 随堂测验

![Slide 46：随堂测验](/assets/slides/lec06-tokenization/slide-46.jpg)

**随堂测验**（Quiz）

本页为课堂现场测验环节提示页，用于即时检验本讲关于 BPE、VOLT、预分词与多语言词表共享的核心概念掌握情况。
