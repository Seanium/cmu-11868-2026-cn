分词（Tokenization）是大语言模型从离散符号世界进入连续张量计算的第一道编译层，直接决定模型的**有效上下文容量**、**注意力二次方算力开销**、**KV Cache 显存占用**以及**跨语言与数理代码性能上限**。承接 [Lecture 05](../lec05-llm-architecture/) 对 Transformer 核心组件（位置编码、多头注意力、残差连接、LayerNorm、FFN 与 SwiGLU、RoPE）、训练正则与优化（Dropout、Label Smoothing、优化算法）、预训练目标（随机跨度掩码恢复与下一词元预测）及多任务指令微调（T5、InstructGPT）的讨论，本讲沿五条主线系统展开：**BPE 与现代子词分词**、**信息论最优词表（VOLT）**、**工业级 LLM 分词工程**、**跨语言词表共享与停滞象限优化**，以及**无分词器字节潜空间架构（BLT）**。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 分词粒度与 BPE 核心机制</div>
    <p>拆解词级、字符级与子词级分词的边界权衡，完整推演 BPE 频次合并、BBPE、WordPiece 与 SentencePiece 的算法差异与系统代价。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 信息论词表学习（VOLT）</div>
    <p>用归一化熵与边际信息效用（MUV）摆脱暴力 BPE-Search，将词表搜索规约为熵正则最优传输（OT）与 Sinkhorn 矩阵缩放。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. 工业级数据与特化分词工程</div>
    <p>覆盖 LLaMA 3 三级去重过滤、GPT-4 代码正则预分词、xVal 连续数值编码，以及 32k 到 128k 多语言词表容量分配策略。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 跨语言共享与无分词器前沿</div>
    <p>剖析双语微调四象限现象与 UTF-8 字节前缀缩短（Shortening）方案，并进入动态熵分块的 Byte Latent Transformer（BLT）。</p>
  </div>
</div>

---

## 1. 分词与嵌入数据流：粒度演进与系统开销

### 1.1 从原始字符串到稠密嵌入向量

语言模型无法直接对变长 UTF-8 字符串执行矩阵运算。完整的前端流水线由**分词器**（Tokenizer）与**嵌入查表**（Embedding Table Lookup）两级串联组成。以讲义示例句子 `Many words don't map to one token: indivisible.` 为例：

```text
原始文本:   Many words don't map to one token: indivisible.
              │
              ▼  Tokenizer（子词切分 + 词表 ID 映射）
子词序列:  [Many][ words][ don]['t][ map][ to][ one][ token][:][ ind][iv][isible][.]
Token ID:  [7085,  2456,   836, 470, 3975, 284, 530,  11241,  25, 773, 452, 12843, 13]
              │
              ▼  Embedding Table Lookup（按行索引 E ∈ R^{|V| × d}）
稠密矩阵:  H_0 = [e_7085, e_2456, e_836, ..., e_13]^T  ∈ R^{13 × d}
           例：e_7085 = [2.3, 4.5, ..., 3.8]^T, e_2456 = [-3.2, 5.9, ..., 1.2]^T
```

两个关键观察直接决定了后续所有设计：
1. **词与词元并非一一对应**：常见词（`Many`、` words`）映射为单个 Token，缩约词被拆分（` don` + `'t`），低频长词 `indivisible` 则被拆为 ` ind`、`iv`、`isible` 三个子词，整句共生成 **13 个 Token**。
2. **前导空格附着在词元内**：现代分词器通常将单词前的空格与词干合并为一个 Token（例如 ` words` 对应 `2456`），避免空格单独占用序列长度。

### 1.2 词级、字符级与子词级分词的根本权衡

#### 词级分词（Word-level Tokenization）

最直接的做法是按空格和标点切分文本，这在英语、法语、德语、西班牙语等拉丁语系中看似可行。以例句：

> `The most eager is Oregon which is enlisting 5,000 drivers in the country’s biggest experiment.`

按词级切分为 17 个单元：`The | most | eager | is | Oregon | which | is | enlisting | 5,000 | drivers | in | the | country | ’s | biggest | experiment | .`。传统流水线还常对数字统一替换为占位符 `[number]`，并按词频截断词表，将截断阈值以下的低频词统一映射为 `[UNK]`（Unknown Token）。构建基础词频字典的最小实现如下：

```python
from collections import defaultdict

def build_word_dict(file_path):
    word_dict = defaultdict(int)
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            words = line.split()  # 按空白符切分
            for word in words:
                word_dict[word] += 1
    return word_dict
```

然而，一旦离开简单示例，词级分词会同时遭遇**语言学定义模糊**、**OOV 爆炸**与**无空格书写系统失效**三重瓶颈：

- **“词”的正字法边界极不稳定**：正字法将词定义为“书面以空格分隔、口语以停顿分隔的单位”，但仅一句 `Bob’s handyman is a do-it-yourself kinda guy, isn’t he?` 就集中暴露了四类歧义：
  - **附着语素（Clitic）**：`Bob’s` 中的 `'s` 应算独立词还是词尾？
  - **名词复合词（Noun-noun compound）**：`handyman` 与 `handy man` 写法不统一。
  - **多词表达（Multi-word expression）**：`do-it-yourself` 究竟算 1 个词还是 3 个词？
  - **口语缩约（Contraction）**：`kinda`（kind of）与 `isn’t`（is not）将两个语法词压缩为一个拼写块。
- **连续书写语言无法按空格切分**：中文、日文、韩文、高棉语（Khmer）等不使用词间空格。例如中文句子 `他昨天晚上去看了消失的她`（对应英文语义 *he yesterday night watched lost in stars*），词级分词必须额外维护独立分词工具（通常是专门的神经网络分词器），破坏了端到端跨语言统一性。
- **OOV 与词表规模的死锁**：语料外新词（如 `Covid`）落入 `[UNK]` 会导致语义彻底丢失。试图扩大词表以减少 OOV，又会直接扩大嵌入表与 Softmax 输出层参数量，增加每次解码从大词表中选词的分类难度。

#### 字符级分词（Character-level Tokenization）

将每个字母与标点作为一个 Token（`T | h | e | m | o | s | t | e | a | g | e | r | i | s | O | r | e | g | ...`）：

- **优势**：字母表语言词表极小（几十到数百个符号，但汉字等表意文字仍需数万字符），几乎不存在 OOV。
- **致命代价**：序列长度膨胀 $4\times$–$6\times$。由于标准自注意力计算复杂度为 $O(L^2)$、KV Cache 显存占用为 $O(L)$，序列变长 $5\times$ 会令注意力 FLOPs 暴涨 **$25\times$**；同时单个字母本身不承载稳定语义，浅层网络必须消耗大量容量先重新拼出词形。

#### 子词级分词（Subword-level Tokenization）

子词分词在词级与字符级之间取得帕累托最优：**保持适中的词表规模，同时完全消除 OOV**——高频词保留为完整词元，生僻词与新词自动拆解为高频子词序列。例如上述例句在子词分词下切分为：

> `The | most | eager | is | Oregon | which | is | en | listing | 5,000 | driver | s | in | the | country | ’s | big | g | est | experiment | .`

注意 `enlisting` 被拆成 `en + listing`、`biggest` 被拆成 `big + g + est`：算法以统计压缩率为第一原则，**切分出的子词并不必然对应语言学词素**。其中最具代表性的算法 **Byte Pair Encoding（BPE）** 最早由 Philip Gage（1994）作为通用数据压缩算法提出，后由 Sennrich et al.（ACL 2016）引入神经机器翻译。

| 分词粒度 | 词表规模 $|\mathcal{V}|$ | OOV 风险 | 序列长度 $L$ | 单 Token 语义密度 | 跨无空格语言适配性 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Word-level（词级）** | 极大（$10^5$–$10^6$+） | 高（需 `[UNK]`） | 最短 | 高 | 差（依赖外部分词器） |
| **Character-level（字符级）** | 极小（拉丁 $\sim 10^2$；CJK $\sim 10^4$） | 极低 | 最长（$4\times$–$6\times$ 膨胀） | 极低 | 中（汉字字符集仍大） |
| **Subword / BBPE（子词/字节级）** | 适中（$32\text{k}$–$256\text{k}$） | **零 OOV**（BBPE 兜底 256 字节） | 较短（高压缩率） | 中高 | **优**（统一 UTF-8 字节流） |

### 1.3 大词表对嵌入层参数、Logits 显存与 KV Cache 的系统影响

现代 LLM 的词表规模正从 LLaMA 2 的 $32{,}000$ 快速扩张至 LLaMA 3 的 $128{,}256$、Qwen / Gemma 的 $150\text{k}$–$256\text{k}$。在 LLM 系统工程中，词表大小 $|\mathcal{V}|$ 与分词压缩率直接耦合到 GPU 显存账本与吞吐上限：

<div class="formula-card">
<div class="box-label">大词表系统代价定量模型</div>

设词表大小为 $|\mathcal{V}|$，隐藏维度为 $d$，输入批大小与序列长度为 $B \times L$。

1. **输入嵌入与输出头（LM Head）参数量**：
   - 输入嵌入矩阵 $E \in \mathbb{R}^{|\mathcal{V}| \times d}$ 占 $|\mathcal{V}| d$ 个参数；
   - 若输入/输出权重共享（Weight Tying，常见于 1B–3B 小模型），总参数为 $|\mathcal{V}| d$；若解绑（Untied，如 LLaMA 3 8B/70B），总参数为 $2 |\mathcal{V}| d$。
   - **实例对比（$d = 4096$，BF16 权重占 2 Bytes/param）**：
     - $|\mathcal{V}| = 32{,}000$（LLaMA-2 7B 规模）：$2 \times 32{,}000 \times 4096 \approx 262\text{M}$ 参数（权重占 $0.52\text{ GB}$，约占 7B 总参数 $3.7\%$）。
     - $|\mathcal{V}| = 128{,}256$（LLaMA-3 8B 规模）：$2 \times 128{,}256 \times 4096 \approx \mathbf{1.05\text{B}}$ 参数（权重占 $2.10\text{ GB}$，约占 8B 总参数 **$13.1\%$**）。

2. **训练期输出 Logits 激活显存峰值**：
   前向计算 $Z = H W_{\text{lm}} \in \mathbb{R}^{B \times L \times |\mathcal{V}|}$ 并在 FP32 下执行 Cross-Entropy Softmax，仅单一 Logits 张量就消耗：
   $$
   M_{\text{logits}} = 4 \cdot B \cdot L \cdot |\mathcal{V}| \text{ Bytes}
   $$
   当 $B=4, L=8192, |\mathcal{V}|=128{,}256$ 时，仅 Logits 张量本身即高达 **$16.8\text{ GB}$**（若保留梯度与 Softmax 概率副本则翻倍），这正是现代训练框架必须采用 **Chunked Cross-Entropy / Fused Linear Cross-Entropy** 算子的直接原因。

3. **推理期压缩率对 KV Cache 与生成延迟的杠杆效应**：
   若高压缩率大词表将同段文本的 Token 数从 $L_{\text{old}}$ 压缩至 $L_{\text{new}} = \alpha L_{\text{old}}$（如中文/代码场景下 $\alpha \in [0.4, 0.7]$）：
   - **KV Cache 显存**同比降至 $\alpha$ 倍，**最大并发批大小**提升至 $1/\alpha$ 倍；
   - **自回归解码总步数**降至 $\alpha$ 倍，端到端生成延迟大幅缩短，通常远超单步 LM Head 投影增加的微小延迟。

</div>

#### 动手实验：观察分词压缩率（序列长度膨胀）如何压垮推理并发批大小

当分词器在非英语或代码文本上出现**过度切分**（Over-tokenization）时，语义完全相同的 Prompt 会生成 $2\times$ 甚至 $4\times$ 的 Token 序列。拖动下方 PagedAttention 显存预算模拟器的 `平均序列长度 (tokens)`，定量感受分词压缩率对线上推理系统的直接冲击：

- **观察 1（LLaMA 3 vs. LLaMA 2 词表压缩差异）**：固定 `可用 KV 显存 = 32 GB`、`GQA KV Heads = 8`（LLaMA-8B 配置），将 `平均序列长度` 从 `4096` 拉升至 `8192`（模拟中/阿/韩文在 32k 小词表下约 $2\times$ 的 Token 膨胀），观察单请求 KV Cache 如何从 `512.0 MB` 翻倍至 `1024.0 MB`，系统**最大并发请求数**直接腰斩（`64` $\to$ `32`）。
- **观察 2（极端字节回退惩罚）**：继续将长度拖至 `12288`–`16384`（模拟高棉语、泰卢固语等在 Byte-BPE 下每字符拆为 3 个字节 Token 的场景），观察并发吞吐如何断崖式跌至 `16`–`21` 路并发。

<div class="interactive-widget" data-widget="llmsys-kv-paged"></div>

---

## 2. 字节对编码（BPE）与现代子词分词体系

### 2.1 BPE 词表构建算法与完整手工推演

**Byte Pair Encoding（BPE）** 的词表训练是一个自底向上的贪心迭代压缩过程（Sennrich et al., ACL 2016）：

1. **初始化**：将语料中所有基础字符作为初始词表（传统词内 BPE 还会附加词尾符号，如 `</w>`，以区分词尾子词与词中子词），并统计每个原始词的频次。
2. **迭代合并**（直至词表达到预设容量 $K$）：
   - 统计当前切分状态下，语料中所有**相邻词元对**（Successive Pairs）的总出现频次；
   - 按频次排序并选出出现最频繁的一对 $(a, b)$；
   - 将 $(a, b)$ 合并为新词元 $ab$ 加入词表，并在语料中将所有相邻的 $(a, b)$ 替换为 $ab$。
3. **输出**：返回最终词表与按时间顺序记录的合并规则列表（Merge Table）。

下面完整推演讲义中的经典微语料算例：`cat`（90）、`catch`（50）、`rat`（80）、`rattle`（40）。初始字符集包含语料中的全部字符 `{a, c, e, h, l, r, t}`（注：讲义示意图列出了 `a, c, e, h, l, t` 六个字符，`r` 同样参与 `rat`/`rattle` 的合并）。

| 轮次 | 当前语料切分状态（词频） | 相邻词元对频次统计 | 本轮最高频合并 | 新增词元 |
| :--- | :--- | :--- | :--- | :--- |
| **Init** | `c a t` (90), `c a t c h` (50), `r a t` (80), `r a t t l e` (40) | `('a','t')`: $90+50+80+40=\mathbf{260}$<br>`('c','a')`: $90+50=140$；`('r','a')`: $80+40=120$<br>`('t','c')`: $50$；`('c','h')`: $50$；`('t','t')`: $40$；`('t','l')`: $40$；`('l','e')`: $40$ | `merge('a', 't')` | **`at`** |
| **Step 1** | `c at` (90), `c at c h` (50), `r at` (80), `r at t l e` (40) | `('c','at')`: $90+50=\mathbf{140}$<br>`('r','at')`: $80+40=120$<br>`('at','c')`: $50$；`('c','h')`: $50$；`('at','t')`: $40$；`('t','l')`: $40$；`('l','e')`: $40$ | `merge('c', 'at')` | **`cat`** |
| **Step 2** | `cat` (90), `cat c h` (50), `r at` (80), `r at t l e` (40) | `('r','at')`: $80+40=\mathbf{120}$<br>`('cat','c')`: $50$；`('c','h')`: $50$；`('at','t')`: $40$；`('t','l')`: $40$；`('l','e')`: $40$ | `merge('r', 'at')` | **`rat`** |
| **Step 3** | `cat` (90), `cat c h` (50), `rat` (80), `rat t l e` (40) | `('cat','c')`: $\mathbf{50}$；`('c','h')`: $50$<br>`('rat','t')`: $40$；`('t','l')`: $40$；`('l','e')`: $40$ | `merge('cat', 'c')` | **`catc`** |
| **Step 4 后** | `cat` (90), `catc h` (50), `rat` (80), `rat t l e` (40) | 词表扩展为 `{a, c, e, h, l, r, t, at, cat, rat, catc}` | 继续循环直至达到固定词表大小 | — |

注意第 3 轮中 `('cat', 'c')` 与 `('c', 'h')` 同为 50 次，工程实现会依据确定性破平规则（例如按字典序或扫描出现顺序）稳定择一，本例选出 `('cat', 'c')` 生成 `catc`。

### 2.2 BPE 推理期编码策略：贪心最长前缀 vs. 合并序回放

训练好 BPE 词表后，对新输入文本执行编码（Tokenization）时，讲义给出的基础流程为：
1. 先按空格或其他分隔符对文本做预切分；
2. 对每个片段循环执行：**贪心匹配词表中最长的合法前缀（Greedy Longest-Prefix Match）**，切下该词元并继续处理剩余子串，直至文本耗尽。

<div class="intuition-box">
<div class="box-label">工程实现辨析：Longest-Prefix vs. Merge-Rank Replay</div>

- **最长前缀匹配**实现极简，仅需 Trie 树或哈希集合，在单次前向扫描中即可完成（常用于 WordPiece 与 VOLT 推理）。
- **标准生产级 BPE**（如 OpenAI `tiktoken`、HuggingFace `tokenizers`）则保存训练阶段产生的有序 `merge_ranks` 表：编码时先将片段拆为初始字节/字符，每一步查找当前序列中 **rank 最小（即训练时最早被合并）** 的相邻词元对进行合并，直至不存在合法合并对。按 `merge_ranks` 回放可保证推理期切分结果与训练语料分布严格一致，避免最长前缀跨边界“吃掉”高优先级子词。

</div>

课程官方 BPE 代码演练见 [llmsys_code_examples / tokenization.ipynb ↗](https://github.com/llmsystem/llmsys_code_examples/blob/main/tokenization/tokenization.ipynb)；直观对比不同模型分词切分效果可打开在线工具 [LLaMA Tokenizer Demo ↗](https://belladoreai.github.io/llama-tokenizer-js/example-demo/build/) 与 [Free GPT Tokenizer ↗](https://koala.sh/tools/free-gpt-tokenizer)。

### 2.3 现代三大子词体系：BBPE、WordPiece 与 SentencePiece

传统字符级 BPE 在面对全球 14 万+ Unicode 字符（中日韩汉字、表情符号、生僻符号）时，仅初始化基础字符表就需要数万个槽位。现代 LLM 演进出了三大核心工程变体：

| 方案 | 基础输入单元 | 合并/学习准则 | 空格与标点处理 | 典型代表模型 |
| :--- | :--- | :--- | :--- | :--- |
| **BBPE（Byte-level BPE）** | UTF-8 原始字节流（基础词表恒为 **256 个字节**） | 最高相邻对频次 $\arg\max_{(a,b)} \text{count}(a, b)$ | 通常结合正则预分词（保留前导空格） | GPT-2/3/4、LLaMA 3、Qwen、DeepSeek |
| **WordPiece** | 字符（含非词首前缀标识 `##`） | 最大化似然增益 / 条件关联（见下方推导） | 依赖语言相关预分词器 | BERT、DistilBERT、Electra |
| **SentencePiece**（Kudo & Richardson, 2018） | 原始未预分词 Unicode 字符或字节 | 支持 **BPE** 或 **Unigram LM** 两种后端 | 将空格 `' '` 统一替换为元符号 **`▁`（`U+2581`）**，全语言一致且严格可逆 | T5、LLaMA 1/2、XLNet、Gemma |

<div class="formula-card">
<div class="box-label">数学展开：WordPiece 合并准则与条件概率 / 似然增益的等价性</div>

讲义指出 WordPiece 不同于 BPE 按绝对频次合并，而是偏好合并使条件关联 $p(b \mid a)$（及其对称归一形式）最大的词元对 $(a, b)$。从一元语言模型（Unigram LM）对数似然最大化的第一性原理推导如下：

设语料总词元数为 $N$，将独立词元 $a$ 与 $b$ 合并为新词元 $ab$ 后，语料总词元数减少 $c(ab)$，一元模型对数似然的变化量近似正比于点互信息（PMI）：

$$
\Delta \mathcal{L}(a, b) \propto \ln \frac{P(ab)}{P(a) P(b)} = \ln \frac{P(b \mid a)}{P(b)}
$$

在工程实现中，WordPiece 直接以归一化共现比值作为合并得分：

$$
\text{score}(a, b) = \frac{\text{count}(ab)}{\text{count}(a) \cdot \text{count}(b)} \propto \frac{P(ab)}{P(a) P(b)} = \frac{P(b \mid a)}{P(b)}
$$

**核心差异**：若 `the` 和 `a` 各自极高频，即便 `the` 后偶现某个词的总频次不低，分母 $\text{count}(a)\cdot\text{count}(b)$ 也会抑制无意义的偶然拼接；相反，对高度绑定的固定词根（如 `un` + `believable`、`qu` + `it`），$P(b \mid a)$ 极大，WordPiece 会优先将其合并。

</div>

**SentencePiece 的无损可逆设计**：传统预分词会丢弃原始空格数量与位置，导致中文与英文混排时解码还原困难。SentencePiece 直接吃入原始字符串（Raw Sentence），第一步把所有 ASCII 空格 `' '` 映射为 Unicode 下八分之一方块符号 `▁`（`U+2581`），例如 `Hello world.` $\to$ `▁Hello▁world.`，随后将其视作普通字符执行 BPE 或 Unigram 切分。解码时只需将所有子词直接拼接，再把 `▁` 替换回空格，即可实现 **100% 语言无关的无损还原（Lossless Detokenization）**。

---

## 3. 信息论最优词表学习：VOLT 与最优传输

### 3.1 词表质量的三大定量度量

给定同一份语料，不同分词器与词表规模（1k、10k、30k、128k）会切出截然不同的子词集合。如何不靠盲猜评价词表优劣？讲义定义了三个核心指标：

1. **每词元平均字节数（Bytes per Token, BPT）**：衡量绝对压缩率，越大代表同样信息量消耗的 Token 越少：
   $$
   \text{BPT} = \frac{\#\text{UTF-8 bytes}}{\#\text{tokens}}
   $$
2. **归一化序列长度（Normalized Sequence Length, NSL）**：以基准分词器（如 LLaMA）的序列长度为分母，衡量相对压缩收益，越小越紧凑：
   $$
   \text{NSL} = \frac{\#\text{tokens}}{\#\text{tokens in LLaMA}}
   $$
3. **归一化熵（Normalized Entropy / Information per Character, IPC）**：由 **VOLT**（Xu, Zhou, Gan, Zheng, Li, *Vocabulary Learning via Optimal Transport for Neural Machine Translation*, ACL 2021）提出，衡量**每个字符承载的平均语义不确定度**：
   $$
   \mathcal{H}(v) = -\frac{1}{l_v} \sum_{i \in v} P(i) \log P(i)
   $$
   其中 $P(i)$ 是词元 $i$ 在语料上的经验出现概率，$l_v$ 是词表 $v$ 中词元的平均字符长度。**$\mathcal{H}(v)$ 越小越好**：它意味着单位字符的歧义更低、序列预测更容易生成。

{% details 展开推导：讲义 Slide 20 归一化熵双词表算例的逐项手算校验 %}

讲义给出了同一字符流在两种不同词表下的词元频次分布：

- **词表 $v_1$（字符级）**：`a: 200`、`e: 90`、`c: 30`、`t: 30`、`s: 90`。
  1. 总词元数 $N_1 = 200 + 90 + 30 + 30 + 90 = 440$，各词元概率：
     $$
     P(a) = \frac{200}{440} \approx 0.4545, \quad P(e) = P(s) = \frac{90}{440} \approx 0.2045, \quad P(c) = P(t) = \frac{30}{440} \approx 0.0682
     $$
  2. 计算词元香农熵（采用自然对数 $\ln$，单位 nats）：
     $$
     H(v_1) = -\left[0.4545\ln(0.4545) + 2 \times 0.2045\ln(0.2045) + 2 \times 0.0682\ln(0.0682)\right]
     $$
     $$
     = 0.3584 + 0.6494 + 0.3662 = \mathbf{1.374}
     $$
  3. 因每个字符长度均为 $1$，平均字符长度 $l_{v_1} = 1$，故归一化熵：
     $$
     \mathcal{H}(v_1) = \frac{1.374}{1} \approx \mathbf{1.37} \quad (\text{与讲义数值完全吻合})
     $$

- **词表 $v_2$（合并高频子词后）**：`a: 100`、`aes: 90`、`cat: 30`。
  1. 总词元数 $N_2 = 100 + 90 + 30 = 220$，概率分布为：
     $$
     P(a) = \frac{100}{220} \approx 0.4545, \quad P(\text{aes}) = \frac{90}{220} \approx 0.4091, \quad P(\text{cat}) = \frac{30}{220} \approx 0.1364
     $$
  2. 词元香农熵显著收窄：
     $$
     H(v_2) = -\left[0.4545\ln(0.4545) + 0.4091\ln(0.4091) + 0.1364\ln(0.1364)\right] \approx 0.996
     $$
  3. 同时平均字符长度 $l_{v_2}$ 显著拉大（按语料出现加权为 $\frac{100\times 1 + 90\times 3 + 30\times 3}{220} = 2.091$；按词表类型算术平均为 $\frac{1+3+3}{3} = 2.333$）。
  4. **双重压降机制**：分子香农熵从 $1.374$ 降至 $0.996$，分母平均词长 $l_v$ 从 $1$ 增至 $>2$，归一化熵 $\mathcal{H}(v_2)$ 暴降至 $\approx 0.43\text{–}0.48$（注：讲义 Slide 20 标注的 `0.14` 为示意性极小值，核心旨在强调合并高频共现模式对每字符熵的剧烈压缩效应）。

{% enddetails %}

### 3.2 边际信息效用（MUV）：无需反复重训的词表选型准则

如果只看归一化熵 $\mathcal{H}(v)$，不断扩大词表规模（1k $\to$ 10k $\to$ 30k $\to$ 整句词表）会让 $\mathcal{H}(v)$ 单调下降，但无限扩表会导致低频长尾词数据稀疏、嵌入矩阵过拟合，下游翻译/生成质量反而先升后降。传统做法 **BPE-Search** 不得不枚举多个词表大小并反复完整训练与评测模型，算力开销极高。

VOLT 引入经济学中的边际效用思想，将**归一化熵的下降**视为收益（Value），将**词表规模增量**视为成本（Cost），定义**词表边际信息效用（Marginal Utility of Information for Vocabulary, MUV）**：

<div class="formula-card">
<div class="box-label">MUV 严格定义与符号校准</div>

当词表从规模 $k$ 扩展 $m$ 个词元至规模 $k+m$ 时，单位新增词元带来的归一化熵降幅（即归一化熵对词表规模的**负梯度**）为：

$$
M_{v_k \to v_{k+m}} = -\frac{\mathcal{H}(v_{k+m}) - \mathcal{H}(v_k)}{m} = \frac{\mathcal{H}(v_k) - \mathcal{H}(v_{k+m})}{m}
$$

- **符号说明**：随着词表扩大，归一化熵单调递减（$\mathcal{H}(v_{k+m}) < \mathcal{H}(v_k)$），因此负梯度 $M_{v_k \to v_{k+m}} > 0$（注：讲义 Slide 21 公式分子顺序与前置负号有笔误，而 Slide 24–25 给出的 $\max -(\mathcal{H}(V_{t+1}) - \mathcal{H}(V_t))$ 为精确表达）。
- **物理含义**：衡量平均每多付出 1 个词表槽位（及其对应的嵌入/输出头参数），能为语料换取多少每字符信息熵的削减。

</div>

**实验验证（Xu et al., ACL 2021）**：
- **Eo 翻译任务曲线对照**：当词表规模从 $3{,}000$ 扩至 $10{,}000$ 时，归一化熵 $\mathcal{H}(v)$ 从 `3.95` 单调平滑下降至 `3.63`，无法直接指示最优停机点；而下游 **BLEU 分数**先从 `~27.6`（3k）攀升至峰值 **`~29.6`**（约 **5k** 词表），随后在超过 6.5k 后急剧滑落至 `~27.2`（7.5k）。与此同时，完全不需训练神经网络即可计算的 **MUV 曲线**在约 **5k–5.7k** 处精准达到全局最大值（$\approx 5.4 \times 10^{-5}$），与最高 BLEU 拐点高度对齐。
- **跨任务统计相关性**：在数十组机器翻译基准评测中，**三分之二（2/3）的任务**上 MUV 与 BLEU 呈正相关，Spearman 秩相关系数直方图显著右偏并集中于 `[0.50, 1.00]` 区间，证明 MUV 是极佳的粗粒度无训练评测代理指标。

### 3.3 将 MUV 最大化规约为熵正则最优传输（Optimal Transport）

直接搜索离散词表集合来最大化 MUV：
$$
\max_{t,\ V_t,\ V_{t+1}} -\big(\mathcal{H}(V_{t+1}) - \mathcal{H}(V_t)\big) = \max_{t,\ V_t,\ V_{t+1}} \big(\mathcal{H}(V_t) - \mathcal{H}(V_{t+1})\big)
$$
在组合空间上属于 NP-hard 不可解问题（候选子词池可达 100k 以上）。VOLT 通过**下界松弛**将其解耦为逐规模独立子问题：

$$
\max_{t} \Big( \max_{V_t} \mathcal{H}(V_t) - \max_{V_{t+1}} \mathcal{H}(V_{t+1}) \Big)
$$

核心计算瓶颈随之转化为：**给定目标规模（或候选词元集合 $V_n$），如何求解 $\max_v \mathcal{H}(v)$？**

VOLT 的关键洞察是将“字符切分并组合为子词”建模为**最优传输（Optimal Transport, OT）**——将语料中每个字符的概率质量（Character Occurrences），沿着传输矩阵 $P \in \mathbb{R}_+^{m \times n}$ 搬运到候选词元集合 $V_n$（如 100k 个候选子词）上：

```text
语料字符统计 (#chr)          传输矩阵 P (Char → Candidate Tokens)           输出词表统计 (#tok)
┌───┬─────┐                 a    b    c   ab   bc   ac  abc  ...           ┌────┬─────┐
│ a │ 200 │ ──枚举组合──▶  a [160   0    0    0    0   40    0    0] ──▶   │ a  │ 160 │
│ b │ 100 │                b [  0 100    0    0    0    0    0    0]       │ b  │ 100 │
│ c │ 100 │                c [  0   0   60    0    0   40    0    0]       │ c  │  60 │
└───┴─────┘                                                                │ ac │  40 │
                                                                           └────┴─────┘
```

上例中，字符 `a` 的 200 次出现被拆运为 160 次独立词元 `a` 与 40 次组合词元 `ac`；字符 `c` 的 100 次出现则拆运为 60 次 `c` 与 40 次 `ac`。由此写出 VOLT 的**熵正则最优传输优化问题**：

<div class="formula-card">
<div class="box-label">VOLT 熵正则最优传输公式与代价矩阵构造</div>

设字符集大小为 $m$，候选词元集 $V_n$ 大小为 $n$，字符经验分布为 $\hat{P}(i)$，候选词元经验分布为 $\hat{P}(j)$。优化传输矩阵 $P \in \mathbb{R}_+^{m \times n}$：

$$
\min_{P \in \mathbb{R}_+^{m \times n}} \langle D, P \rangle - H(P)
$$

满足边缘分布约束：

$$
\forall i \in \text{Char}, \quad \sum_{j \in V_n} P_{i,j} = \hat{P}(i)
$$

$$
\forall j \in V_n, \quad \left| \sum_{i \in \text{Char}} P_{i,j} - \hat{P}(j) \right| \le \epsilon
$$

其中内积 $\langle D, P \rangle = \sum_{i,j} D_{i,j} P_{i,j}$，矩阵香农熵 $H(P) = -\sum_{i,j} P_{i,j} \ln P_{i,j}$。代价矩阵 $D$ 按字符包含关系与词元长度 $|j|$ 定义：

$$
D_{i,j} = \begin{cases}
\ln |j|, & \text{若字符 } i \text{ 包含于词元 } j \text{ 中} \\
+\infty, & \text{否则}
\end{cases}
$$

对于字符集 `{a, b, c}` 与候选词元 `{a, ab, bc}`，代价矩阵 $D$ 为：

$$
D = \begin{pmatrix}
0 & \ln 2 & +\infty \\
+\infty & \ln 2 & \ln 2 \\
+\infty & +\infty & \ln 2
\end{pmatrix}
\quad
\begin{array}{l}
\leftarrow a \text{（长度 } |a|=1 \Rightarrow \ln 1 = 0 \text{）}\\
\leftarrow b \text{（仅出现在 } ab, bc \text{ 中，长度均为 2）}\\
\leftarrow c \text{（仅出现在 } bc \text{ 中）}
\end{array}
$$

</div>

{% details 展开推导：为何 $D_{i,j} = \ln|j|$ 对应归一化熵，以及 Sinkhorn 算法如何迭代求解？ %}

**1. 目标函数与 Gibbs 核的物理意义**：
将熵正则项展开：
$$
\mathcal{J}(P) = \sum_{i,j} P_{i,j} D_{i,j} + \sum_{i,j} P_{i,j} \ln P_{i,j} = \sum_{i,j} P_{i,j} \ln \frac{P_{i,j}}{e^{-D_{i,j}}}
$$
定义 Gibbs 核矩阵 $K_{i,j} = e^{-D_{i,j}}$：
- 当字符 $i \notin j$ 时，$D_{i,j} = +\infty \implies K_{i,j} = 0$，**强制禁止非法搬运**（例如字符 `a` 绝不会被传输到词元 `bc`）；
- 当字符 $i \in j$ 时，$K_{i,j} = e^{-\ln |j|} = \frac{1}{|j|}$，将词元长度倒数自然嵌入传输权重，平衡词长增长与分布熵。

**2. 拉格朗日乘子与 Sinkhorn–Knopp（1967）矩阵缩放推导**：
忽略松弛边界 $\epsilon \to 0$ 时的等式边缘约束，令 $\mathbf{r} = [\hat{P}(i)]_{i=1}^m$、$\mathbf{c} = [\hat{P}(j)]_{j=1}^n$，构造拉格朗日函数：
$$
\mathcal{L}(P, \boldsymbol{\alpha}, \boldsymbol{\beta}) = \sum_{i,j} P_{i,j} D_{i,j} + \sum_{i,j} P_{i,j} \ln P_{i,j} + \sum_i \alpha_i \left(\sum_j P_{i,j} - r_i\right) + \sum_j \beta_j \left(\sum_i P_{i,j} - c_j\right)
$$
对 $P_{i,j}$ 求偏导并令其为 $0$：
$$
\frac{\partial \mathcal{L}}{\partial P_{i,j}} = D_{i,j} + \ln P_{i,j} + 1 + \alpha_i + \beta_j = 0
$$
解得最优传输矩阵具有严格的双对角缩放形式：
$$
P^*_{i,j} = \underbrace{e^{-1/2 - \alpha_i}}_{u_i} \cdot \underbrace{e^{-D_{i,j}}}_{K_{i,j}} \cdot \underbrace{e^{-1/2 - \beta_j}}_{v_j} \iff P^* = \operatorname{diag}(\mathbf{u})\, K\, \operatorname{diag}(\mathbf{v})
$$
代入行和与列和约束 $\operatorname{diag}(\mathbf{u}) K \mathbf{v} = \mathbf{r}$ 与 $\operatorname{diag}(\mathbf{v}) K^\top \mathbf{u} = \mathbf{c}$，即得 **Sinkhorn 迭代算法**（每步仅需矩阵-向量乘，极易在 GPU 上并行，通常数十步收敛）：
$$
\mathbf{u}^{(t+1)} = \mathbf{r} \oslash \big(K \mathbf{v}^{(t)}\big), \qquad \mathbf{v}^{(t+1)} = \mathbf{c} \oslash \big(K^\top \mathbf{u}^{(t+1)}\big)
$$
解出 $P^*$ 后，保留累计传输概率质量显著大于零的候选词元，即可构成当前规模下的最优词表；再在不同候选规模间计算 MUV，即可一步选出兼具高压缩率与高下游 BLEU 的最优词表。

{% enddetails %}

**VOLT 的编码与解码执行流程**：
1. 最终词表强制包含所有基础字符，确保零 OOV；
2. 编码时先将输入句子拆解为字符级序列；
3. 采用与 BPE 类似的贪心策略：若当前相邻的两个词元合并后存在于 OT 求得的词表中，则将其合并为一个词元；
4. 不断重复合并直至无法继续合并；任何词表外生僻词会自动退化为更小粒度的合法子词或基础字符。

---

## 4. 工业级 LLM 分词与语料工程实践

将学术算法落地到万亿词元级预训练（如 GPT-4、LLaMA 3）时，单纯跑一遍 BPE 远远不够。工程实践围绕五个关键环节展开：**语料去重过滤**、**SentencePiece/BBPE 选型**、**代码预分词正则**、**数值专门化编码**与**多语言词表扩容**。

### 4.1 预训练语料去重与统计过滤（LLaMA 3 实践）

分词器词表与预训练模型本身都极易受到重复网页模板与垃圾文本的污染（若某个 Cookie 声明重复千万次，BPE 会把整段无意义模板合并进宝贵的词表槽位）。LLaMA 3 建立了三级去重与三类过滤管线：

| 处理阶段 | 具体机制 | 工程目标与数学原理 |
| :--- | :--- | :--- |
| **URL 级去重** | 规范化 URL 哈希去重 | 剔除重复抓取的相同网页镜像，成本最低。 |
| **文档级去重** | **MinHash** 近似去重 | 估算文档集合的 Jaccard 相似度 $J(A, B) = \frac{|A \cap B|}{|A \cup B|}$，以 $O(1)$ 签名比较剔除改写/转载的近似重复文档。 |
| **行级去重** | 每 **3,000 万（30M）** 篇文档窗口内计算 **64-bit SHA-1** 哈希 | 精准移除跨网页高频出现的固定模板（Boilerplate），例如导航菜单、Cookie 警告、页脚联系方式。 |
| **行内重复过滤** | 检测单行内高频 $n$-gram 重复 | 清除爬虫故障、SEO 关键词堆砌与退化重复序列。 |
| **脏词计数过滤** | “Dirty word” 词典频次阈值 | 过滤低质量、色情或高毒性网页文本。 |
| **KL 散度分布过滤** | 计算文档词元分布与语料全局分布的 $D_{\text{KL}}(P_{\text{doc}} \| P_{\text{corpus}})$ | 剔除词元统计分布显著偏离自然语言的异常文档（如乱码、十六进制转储、自动生成垃圾页）。 |

{% details 展开推导：MinHash 为什么能在 $O(1)$ 哈希碰撞中精确估计 Jaccard 相似度？ %}

将文档 $A$、$B$ 分别转化为 $k$-shingles（连续 $k$ 词元片段）集合。对全集元素施加一个均匀随机置换 $\pi$，定义最小哈希签名 $h_\pi(A) = \min_{x \in A} \pi(x)$。

考察并集 $A \cup B$ 中在置换 $\pi$ 下排在最前面的唯一元素 $x^* = \arg\min_{x \in A \cup B} \pi(x)$：
- 由于 $\pi$ 均匀随机，$A \cup B$ 中每个元素成为 $x^*$ 的概率均等；
- $h_\pi(A) = h_\pi(B)$ 成立，**当且仅当** $x^*$ 同时属于 $A$ 和 $B$（即 $x^* \in A \cap B$）。

因此单次哈希碰撞概率严格等于 Jaccard 相似度：
$$
\Pr\big[h_\pi(A) = h_\pi(B)\big] = \frac{|A \cap B|}{|A \cup B|} = J(A, B)
$$
工程上使用 $k$ 个独立哈希函数生成长度为 $k$ 的签名向量，再结合 LSH（局部敏感哈希）分带（Banding），即可在百亿文档规模上以近线性复杂度完成文档级去重。

{% enddetails %}

### 4.2 代码处理：正则表达式预分词（Pre-tokenization）

如果在原始文本上直接做无约束 BPE，标点符号会与单词任意粘连（如 `dog.`、`dog,`、`dog!` 各自占用独立词表项），导致词表严重碎片化。现代分词器（GPT-4、LLaMA 3）在运行 BPE **之前**，会先使用精心设计的**正则表达式**将文本切分为独立片段（Pre-tokens），禁止 BPE 跨越预分词边界合并（Dagan et al., ICML 2024）。

以下是讲义展示的 **GPT-4（`cl100k_base`）预分词正则表达式**的完整 7 分支拆解：

```regex
(?i:'s|'t|'re|'ve|'m|'ll|'d)
| [^\r\n\p{L}\p{N}]?\p{L}+
| \p{N}{1,3}
|  ?[^\s\p{L}\p{N}]+[\r\n]*
| \s*[\r\n]+
| \s+(?!\S)
| \s+
```

| 正则分支 | 匹配目标 | 工程设计意图与代码场景效应 |
| :--- | :--- | :--- |
| `(?i:'s\|'t\|'re\|'ve\|'m\|'ll\|'d)` | 英文缩约词（忽略大小写） | 稳定分离词干与英语常见缩约后缀，防止 `'t` 与不同动词产生组合爆炸。 |
| `[^\r\n\p{L}\p{N}]?\p{L}+` | 单词（允许携带 1 个非换行/非字母/非数字前缀） | 不仅能将英文前导空格并入词首，还能让代码中的方法调用 **`.append`** 整体保留为**单个 Token**，大幅提升 Python/JS 代码压缩率。 |
| `\p{N}{1,3}` | **1 到 3 位数字块** | 强制截断长数字（如 `1234567` 拆为 `123` + `456` + `7`），防止高频年份/编号占满词表并改善数值对齐（LLaMA 3 进一步在部分变体中探讨过单数字切分对算术的增益）。 |
| ` ?[^\s\p{L}\p{N}]+[\r\n]*` | 标点与运算符组合（可选前导空格及尾随换行） | 让编程语言中的多字符运算符（如 `!=`、`->`、`==`、`});\n`）聚合成紧凑词元。 |
| `\s*[\r\n]+` | 换行块 | 保留代码段落与行尾结构边界。 |
| `\s+(?!\S)` | 尾随空白与缩进块（负向前瞻） | 将 Python 等缩进敏感语言中的 4 空格、8 空格连续缩进合并为单个词元，显著缩短代码序列长度。 |
| `\s+` | 其余空白字符 | 兜底匹配未归入上述分支的孤立空白符。 |

### 4.3 数值处理：面向科学计算的连续数值编码（xVal）

标准 BPE 对科学计算与数学推理极为不友好：一方面，数值相近的 `7.4` 与 `7.5` 在离散词表中是毫无几何邻近关系的独立 ID；另一方面，科学计数法文本会被拆成冗长碎片。以讲义示例 `5 trials at pH 7.4` 为例：

- **传统文本科学计数法编码**：展开为 `['+', '500', 'e-2', 'trials', 'at', 'pH', '+', '740', 'e-2']`，映射为 **9 个离散 Token ID** `[82, 9283, 402, 320, 5, 9720, 82, 9523, 402]`。
- **xVal 连续数值分词（Golkar et al., 2023）**：彻底解耦“数值语法位置”与“连续标量幅值”，将上述句子压缩至 **5 个 Token**：

```text
【Encoding 编码端】
输入文本:   5 trials at pH 7.4
x_text:    [ [NUM],  trials,  at,   pH,    [NUM] ]   ──▶ Token ID: [1, 320, 5, 9720, 1]
x_num:     [  5.0,     -,      -,    -,     7.4  ]
h_emb:     [ 5.0·e_[NUM], e_320, e_5, e_9720, 7.4·e_[NUM] ]   (标量逐元素缩放嵌入向量)

【Decoding 解码端】
Transformer Block × N 输出隐状态 h_t
   ├──▶ Token Head  ──▶ 词表 Logits（交叉熵损失）──▶ 若预测出 [NUM] ──┐
   └──▶ Number Head ──▶ 连续标量回归（如 7.5，MSE 损失）──────────────┴─▶ 开关路由输出: 7.5
```

**数学与工程优势**：在输入端，$h_{\text{emb}, t} = x_{\text{num}, t} \odot e_{\text{[NUM]}}$ 赋予模型原生的**连续数值拓扑结构**（$7.4$ 与 $7.5$ 的输入向量天然线性邻近，支持零样本数值插值）；在输出端，通过 Token Head 预测 `[NUM]` 触发门控开关，转由 Number Head 直接回归浮点数，大幅缩减序列长度并消除逐位数字采样错误。

### 4.4 多语言词表构建与 LLaMA 2 $\to$ LLaMA 3 词表跃迁

早期开源底座模型普遍存在严重的**英语中心词表瓶颈**。从 **LLaMA 2（32k）** 升级到 **LLaMA 3 / 3.1（128k）** 是工业界扩容多语言词表的标志性案例：

- **词表构成**：总规模从 32k 增至 **128k**（具体为 $128{,}256$），其中 **100k** 复用自 OpenAI 的 `tiktoken` 体系（讲义注：源自 200k 体系子集 / `cl100k` 规模基座），另外新增 **28k** 专门分配给非英语多语言子词。
- **跨语言子词分布对比（`llama2-vocab` vs. `llama3-vocab`）**：
  - 在 LLaMA 2（32k）词表中，英语占据约 3,800 个专属子词，法/德/意各占 1,700–2,200 个，而中文（`zh-cn`）、阿拉伯语（`ar`）、印地语（`hi`）、孟加拉语（`bn`）、泰卢固语（`te`）、古吉拉特语（`gu`）几乎为 **0**，只能退回低效的字节回退；
  - 扩容至 LLaMA 3（128k）后，英语升至约 18,500 个子词，法/德升至 6,000–6,500 个，同时越/俄/阿/印/中/泰/韩/日等中低资源语言均获得了数千个专属子词（但极长尾书写系统如 `zh-tw`、`he`、`ta`、`ml`、`pa` 依然偏少）。

工业界与学术界总结了三种主流**多语言词表构建策略**：

1. **联合语料直接跑 BPE（Joint BPE）**：合并多语种文档（LLaMA 3 覆盖 **176 种语言**，非英语语料约占总文本的 **8%**），直接在混合语料上运行 BPE。实现最简单，但高资源语言（英语）仍会按原始语料占比抢占大量槽位。
2. **逐语种等额采样再合并（Equal Allocation & Merge）**：为每种语言单独训练出相同数量的 BPE 子词，再取并集合并。能保护低资源语言，但忽略了不同语言形态复杂度与字符集大小的天然差异（例如英语与形态极其丰富的芬兰语/土耳其语或表意文字中文所需容量并不相等）。
3. **平衡平均对数概率容量分配（Balancing Average Log Probability, ALP）**：由 Zheng et al.（EMNLP 2021）与 **XLM-V**（Liang et al., EMNLP 2023）提出。通过迭代优化各语种的词表配额，使不同语言在各自语料上的**平均对数概率（ALP）达到均衡**，避免高资源语言过度分配、低资源或异构文字语言陷入词表瓶颈。

---

## 5. 词表共享与跨语言嵌入微调的“四象限”效应

### 5.1 词表共享的直觉与反直觉发现

在拉丁语系中，大量同源词（Cognates）在多种语言间天然共享相同或高度重叠的子词前缀与词干，例如：

| 语种 | 拼写形式 | 共享特征 |
| :--- | :--- | :--- |
| English / French / Italian / Swedish | `television` | **100% 词元共享**，单次梯度更新直接跨语种同步生效 |
| Spanish / Dutch / Portuguese / Finnish | `televisión` / `televisie` / `televisão` / `televisio` | 共享 `televis` 核心子词词干 |

为了定量检验“仅用少量双语数据微调模型嵌入与参数，如何通过词表共享影响多语言能力”，Yuan et al.（ACL 2024，*How Vocabulary Sharing Facilitates Multilingualism in LLaMA?*）设计了一项精巧的对照实验：
- **实验设置**：构造仅包含 **10k 双语平行句对**的轻量指令微调数据集，微调 **LLaMA-7B**；
- **评测维度**：同时测量模型在**被监督的双语翻译方向**（Bilingual）与**其余所有未见语言翻译方向**（Multilingual）上的性能变化。

实验揭示了一个极具冲击力的反直觉现象：**在双语平行数据上微调，并不总是能提升被监督方向本身的性能！** 不同语言清晰地落入四个性能象限：

| 象限名称 | 双语监督方向（Bilingual） | 其他多语言方向（Multilingual） | 代表语言（ISO 代码） | 现象机制解析 |
| :--- | :---: | :---: | :--- | :--- |
| **Reciprocal（互惠象限）** | **$\uparrow$** | **$\uparrow$** | `cs`（捷克）、`da`（丹麦）、`fr`（法）、`de`（德） | 均属拉丁字母印欧语系，与英语高度共享词表子词，微调同时增强目标方向并正向迁移至其他语种。 |
| **Altruistic（利他象限）** | **$\downarrow$** | **$\uparrow$** | `ar`（阿）、`vi`（越）、`zh`（中）、`ko`（韩） | 非印欧语系或高频共享子词结构差异大；微调激发了跨语言翻译指令对齐（利他提升其他语种），却对自身监督方向产生负向干扰。 |
| **Stagnant（停滞象限）** | **$\downarrow$** | **$\downarrow$** | `km`（高棉）、`lo`（老挝）、`gu`（古吉拉特）、`te`（泰卢固） | 严重缺乏原生子词，被迫退回 UTF-8 字节级过度切分，双语与多语言性能双双恶化（散点图左下角双语跌幅可达 `-20`）。 |
| **Selfish（利己象限）** | **$\uparrow$** | **$\downarrow$** | `hi`（印地语） | 天城文独立字符脚本与其他拉丁语种共享极少，微调仅优化了自身方向而挤压了其他语种表征。 |

### 5.2 停滞象限的根因：BBPE 过度切分与前缀缩短（Shortening）破局

为何高棉语（`km`）、老挝语（`lo`）、古吉拉特语（`gu`）、泰卢固语（`te`）会陷入双输的 **Stagnant（停滞象限）**？根本原因在于 **Byte-BPE（BBPE）的过度切分（Over-tokenization）**：

- UTF-8 编码对非拉丁 Unicode 字符（如 CJK 汉字与南亚/东南亚文字）通常采用 **3 字节编码**。一旦词表中缺少该语言子词，BBPE 就会把**单个字符拆成 3 个字节 Token**，导致 Token 序列长度甚至**超过原始字符数**。
- 讲义实例：生僻汉字 **`饕` `[tāo]`（gluttonous）** 在 BBPE 下被拆成 3 个独立字节词元 **`[227, 234, 260]`**。
- 更关键的是，同一语言文字在 Unicode 码表上往往集中在连续区段，因此该语言几乎所有字符的 UTF-8 编码都携带**完全相同的首字节前缀**（例如示例中冗余的公共前缀 `227`）。这些高频固定前缀不携带任何区分信息，却凭空浪费了 $33\%$ 的序列长度与注意力上下文窗口！

<div class="intuition-box">
<div class="box-label">工程直觉：为什么在 10k 小数据微调下，“扩词表（Extend Vocab）”反而惨败于“前缀缩短（Shortening）”？</div>

面对停滞象限的过度切分，最常见的直觉是给 LLaMA 扩充目标语种词表（**Extend Vocab**）。然而 Yuan et al.（ACL 2024）的实测柱状图给出了截然相反的结果：

| 翻译方向 | Full Tuning（基线全量微调） | Extend Vocab（扩充词表） | **Shorten（移除公共字节前缀）** |
| :--- | :---: | :---: | :---: |
| **`en → km`（高棉语）** | `~10.1` | `~11.8` | **`~12.6`** |
| **`en → lo`（老挝语）** | `~7.1` | `~7.0` | **`~9.2`** |
| **`en → gu`（古吉拉特语）** | `~10.0` | **`~0.5`（灾难性崩溃）** | **`~11.3`** |
| **`en → te`（泰卢固语）** | `~17.3` | `~7.3`（严重退化） | **`~21.5`** |

**底层原因**：
1. **扩词表的冷启动欠拟合**：新增数千个子词会在输入嵌入矩阵 $E$ 与输出层 $W_{\text{lm}}$ 引入海量随机初始化参数；仅有 10k 平行微调数据时，每个新词元仅出现数次，根本无法学出对齐的语义表示，甚至导致 `en→gu` 崩溃至 `0.5`。
2. **Shortening 的零参数压缩红利**：只需在编码前剥离该语种单字符共有且可逆还原的冗余 UTF-8 首字节前缀（如去掉 `227`），**不新增任何未训练词表参数**，完全复用模型原有的字节嵌入权重，同时立竿见影地将目标语种序列长度缩短约 **$1/3$**，在全部四个停滞语种上显著超越 Full Tuning 与 Extend Vocab。

</div>

---

## 6. 无分词器前沿范式：Byte Latent Transformer（BLT）

从 BPE、VOLT 到正则预分词、xVal 与 Shortening，上述工程方案本质上都是在为**静态启发式分词器**（Static Tokenizer）打补丁。静态词表存在三大固有缺陷：对拼写噪声与大小写极度敏感、算力按“固定词元”而非“信息复杂度”分配（简单高频词尾与关键逻辑转折词消耗同样一层 Transformer FLOPs）、以及难以彻底消除跨语言词表不公。

Meta 提出的 **Byte Latent Transformer（BLT）**（Pagnoni et al., 2024, *Byte Latent Transformer: Patches Scale Better Than Tokens*）彻底取消了固定分词器，直接以原始字节流为输入，通过**基于信息熵的动态分块**（Entropy-Based Dynamic Patching）在潜空间实现与 BPE 媲美甚至更优的扩展定律（Scaling Law）。

### 6.1 BLT 五阶段架构数据流拆解

以讲义示例序列 `<s> Better_than_BPE` 预测下一字节序列 `Better_than_BPE!` 为例，BLT 的前向计算分为严密的五个阶段：

```text
输出预测:   B  e  t  t  e  r  _  t  h  a  n  _  B  P  E  !
            ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲
     ┌────────────────────────────────────────────────────────┐
     │  5. Local Decoder（轻量字节级 Transformer：Next-Byte） │
     └────────────────────────────────────────────────────────┘
                                ▲
     ┌────────────────────────────────────────────────────────┐
     │  4. Unpatching：Cross-Attn 解包 + Encoder 字节残差跳连 │
     └────────────────────────────────────────────────────────┘
                      ▲         ▲         ▲         ▲
                 [Patch 1]  [Patch 2]  [Patch 3]  [Patch 4]
                      ▲         ▲         ▲         ▲
     ┌────────────────────────────────────────────────────────┐
     │  3. Large Latent Transformer（主体算力：预测下一 Patch）│
     └────────────────────────────────────────────────────────┘
                      ▲         ▲         ▲         ▲
     ┌────────────────────────────────────────────────────────┐
     │  2. Entropy-Based Patching：依据字节熵 H > θ 动态分组  │
     │     并通过 Cross-Attention 将变长字节池化为 Patch 向量 │
     └────────────────────────────────────────────────────────┘
            ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲  ▲
     ┌────────────────────────────────────────────────────────┐
     │  1. Local Encoder（轻量字节级 Transformer 编码字节流） │
     └────────────────────────────────────────────────────────┘
输入字节:  <s> B  e  t  t  e  r  _  t  h  a  n  _  B  P  E
熵曲线 H:   ●──●──╲___________╱●╲________╱●──╲_______   (虚线为阈值 θ，高熵点 ● 切分新 Patch)
```

| 阶段 | 组件与算力占比 | 核心操作 |
| :--- | :--- | :--- |
| **Step 1** | **Local Encoder**（轻量字节级 Transformer） | 直接对原始输入字节流进行局部编码，提取字节级 $n$-gram 与字符形态特征，计算开销远小于主干网络。 |
| **Step 2** | **动态熵分块 + Cross-Attention Pooling** | 使用一个极小的字节级熵估计模型计算每个位置的下一字节预测熵 $H(x_i \mid x_{<i})$。当熵超过全局阈值 $\theta$（或发生局部显著跃升，如图中每个新词起始字节 `B`、`t`、`B` 处）时切开新边界；高可预测后缀（如 `etter_`、`han_`）被合并进同一长 Patch，再通过 Cross-Attention 汇聚为定维潜向量。 |
| **Step 3** | **Large Latent Transformer**（核心重载主干） | 承担模型绝大部分参数与 FLOPs，在压缩后的 **Patch 序列**上执行深度全局自注意力并预测下一 Patch 表示。 |
| **Step 4** | **Unpatching via Cross-Attention** | 将主干输出的 Patch 潜向量，与来自 Step 1 Local Encoder 的字节级残差跳连（Skip Connection）结合，通过 Cross-Attention 解包还原为逐字节隐藏状态。 |
| **Step 5** | **Local Decoder**（轻量字节级 Transformer） | 基于还原的字节级上下文，在固定 256 维字节输出空间上执行轻量级的下一字节自回归预测（Next-Byte Prediction）。 |

<div class="intuition-box">
<div class="box-label">系统算力视角：为什么“动态 Patch”比“静态 BPE Token”更具扩展优势？</div>

1. **按信息密度动态分配 FLOPs**：在传统 BPE 中，无论模型是在生成极易预测的固定搭配后缀，还是在推理复杂的逻辑转折点，主干 Transformer 都必须为每个 Token 付出完全相同的算力。BLT 通过字节熵阈值 $\theta$，将低熵平庸片段打包为更长的 Patch（减少主干步数），把最昂贵的 Latent Transformer FLOPs 精准集中到高熵信息拐点。
2. **彻底消除大词表 LM Head 瓶颈与跨语言偏见**：输出层词表固定缩回 **256 个字节**，不再有 128k–256k 词表带来的 GB 级 Logits 激活爆炸，也不再有静态词表对非拉丁语种的歧视或字符级拼写鲁棒性缺陷。

</div>

---

## 7. 工程自测与推导校验

{% details 自测 1：手工推演 BPE 合并与词表压缩率（BPT）计算 %}

**问题**：给定微语料及其词频：`low: 50`、`lower: 20`、`newest: 60`、`widest: 30`（每个词末尾附加独立词尾标记 `</w>`）。
1. 列出前 3 轮 BPE 合并的具体词元对与频次。
2. 假设某段纯中文 UTF-8 文本共 $3{,}000$ 个汉字（每个汉字占 3 字节，共 $9{,}000$ UTF-8 字节）。分词器 A 将其切分为 $4{,}500$ 个 Token，分词器 B 将其切分为 $2{,}250$ 个 Token。分别计算两者的 $\text{BPT}$，并若以分词器 A 为基准计算分词器 B 的 $\text{NSL}$。

**解答**：
1. 初始切分：`l o w </w>` (50)、`l o w e r </w>` (20)、`n e w e s t </w>` (60)、`w i d e s t </w>` (30)。
   - **第 1 轮**：`('e','s')`: $60+30=90$；`('s','t')`: $60+30=90$；`('t','</w>')`: $60+30=90$；`('l','o')`: $70$；`('o','w')`: $70$。合并最高频之一（如 **`merge('e', 's')` $\to$ `es`**，频次 90）。
   - **第 2 轮**：`('es','t')`: $90$；`('t','</w>')`: $90$。合并 **`merge('es', 't')` $\to$ `est`**（频次 90）。
   - **第 3 轮**：`('est','</w>')`: $90$；`('l','o')`: $70$；`('o','w')`: $70$。合并 **`merge('est', '</w>')` $\to$ `est</w>`**（频次 90）。
2. 压缩率与相对序列长度：
   - $\text{BPT}_A = \frac{9{,}000}{4{,}500} = \mathbf{2.0\text{ Bytes/token}}$（平均每个汉字消耗 $1.5$ 个 Token）；
   - $\text{BPT}_B = \frac{9{,}000}{2{,}250} = \mathbf{4.0\text{ Bytes/token}}$（平均 $1$ 个 Token 覆盖 $1.33$ 个汉字）；
   - 以 A 为基准，$\text{NSL}_B = \frac{2{,}250}{4{,}500} = \mathbf{0.50}$，意味着 B 在自注意力计算量上可降低至 A 的 $(0.5)^2 = 25\%$，KV Cache 减半。

{% enddetails %}

{% details 自测 2：基于 VOLT 的 MUV 曲线判断最优词表拐点 %}

**问题**：在某机器翻译语料上测得四个候选词表规模的归一化熵 $\mathcal{H}(v)$ 如下：
- $|\mathcal{V}| = 2{,}000$：$\mathcal{H} = 4.00$
- $|\mathcal{V}| = 4{,}000$：$\mathcal{H} = 3.94$
- $|\mathcal{V}| = 6{,}000$：$\mathcal{H} = 3.82$
- $|\mathcal{V}| = 8{,}000$：$\mathcal{H} = 3.78$

计算各相邻区间的 MUV 值，判断哪一个词表规模最可能对应最佳下游 BLEU 性价比点，并解释为何不能直接选择归一化熵最小的 $|\mathcal{V}| = 8{,}000$。

**解答**：
1. 根据 $M_{v_k \to v_{k+m}} = \frac{\mathcal{H}(v_k) - \mathcal{H}(v_{k+m})}{m}$（每档步长 $m = 2{,}000$）：
   - $2\text{k} \to 4\text{k}$：$M = \frac{4.00 - 3.94}{2000} = \mathbf{3.0 \times 10^{-5}}$
   - $4\text{k} \to 6\text{k}$：$M = \frac{3.94 - 3.82}{2000} = \mathbf{6.0 \times 10^{-5}}$（**最大值**）
   - $6\text{k} \to 8\text{k}$：$M = \frac{3.82 - 3.78}{2000} = \mathbf{2.0 \times 10^{-5}}$
2. **$|\mathcal{V}| = 6{,}000$** 对应 MUV 峰值，说明从 4k 扩到 6k 时每新增一个词元带来的每字符熵降幅最大；继续扩到 8k 时边际收益骤降 3 倍，但新增的低频词元会显著加剧嵌入层数据稀疏与输出 Softmax 竞争难度，导致验证集 BLEU 不升反降。

{% enddetails %}

{% details 自测 3：定量核算 LLaMA 2（32k）升级至 LLaMA 3（128k）的训练显存代价 %}

**问题**：假设模型隐藏维度 $d = 4096$，输入嵌入与输出头未共享权重（Untied），微批大小 $B = 2$、序列长度 $L = 8{,}192$。当词表从 $|\mathcal{V}|_1 = 32{,}000$ 扩容至 $|\mathcal{V}|_2 = 128{,}256$ 时：
1. 嵌入层与输出头合计增加多少参数量？在标准混合精度 Adam 训练（$16\text{ Bytes/param}$ 静态状态）下增加多少静态显存？
2. 若不采用分块融合交叉熵（Chunked Cross-Entropy），单步前向计算的 FP32 Logits 张量显存从多少 GB 涨至多少 GB？

**解答**：
1. 新增参数量：
   $$
   \Delta \Phi = 2 \cdot (128{,}256 - 32{,}000) \cdot 4096 = 2 \times 96{,}256 \times 4096 \approx \mathbf{7.885 \times 10^8} \approx \mathbf{0.79\text{B}}
   $$
   在混合精度 Adam（2B 权重 + 2B 梯度 + 12B FP32 优化器状态 = $16\text{ Bytes/param}$）下，单副本静态显存增加：
   $$
   \Delta M_{\text{static}} = 16 \times 0.7885\text{ GB} \approx \mathbf{12.6\text{ GB}}
   $$
2. 前向 FP32 Logits 张量（$4\text{ Bytes/element}$）显存占用：
   - 32k 词表：$4 \times 2 \times 8192 \times 32{,}000 \approx \mathbf{2.10\text{ GB}}$；
   - 128k 词表：$4 \times 2 \times 8192 \times 128{,}256 \approx \mathbf{8.41\text{ GB}}$（暴涨 $4\times$）。
   因此，使用超大词表训练时，必须在系统层结合 **Fused / Chunked Cross-Entropy**（按序列块在线计算 LogSumExp，不落盘完整 $B \times L \times |\mathcal{V}|$ 张量）与 **ZeRO / 词表并行（Vocab Parallel）**。

{% enddetails %}

{% details 自测 4：为何 LLaMA 微调低资源停滞语种时，Shortening 优于 Extend Vocab？ %}

**问题**：面对高棉语（`km`）或古吉拉特语（`gu`）在 10k 平行句对上的指令微调，请从**序列长度**与**嵌入参数优化统计量**两个维度，解释为何移除公共 UTF-8 字节前缀（Shortening）大幅优于直接扩充新词表（Extend Vocab）。

**解答**：
1. **序列长度维度（两者都能缩短序列，但 Shortening 零副作用）**：UTF-8 对南亚/东南亚文字使用 3 字节编码，其中最高位首字节在同语种内高度恒定（如 `227`）。Shortening 直接剔除该无信息前缀，立即将字符对应的 Token 数从 3 压至 2（缩短约 $33\%$），减轻了长程注意力的稀释效应。
2. **参数统计维度（决定性差异）**：Extend Vocab 引入了数千个随机初始化的新嵌入向量与 LM Head 行向量；在 10k 句对的极低资源条件下，新词元更新步数极少，处于严重欠拟合状态（甚至令 `en→gu` 得分暴跌至 `~0.5`）。相反，Shortening **零新增词表项**，完全复用预训练阶段已经充分收敛的底层字节嵌入表，因此在小样本微调中稳健提升所有停滞象限语种性能。

{% enddetails %}

<div class="takeaway">

**本讲核心收束**
- **分词即系统前端编译**：子词分词（BPE / BBPE / SentencePiece）在词表大小、零 OOV 与序列压缩率之间取得平衡；词表压缩率直接通过序列长度 $L$ 放大为 $O(L^2)$ 注意力算力与 $O(L)$ KV Cache 显存杠杆。
- **信息论选型替代盲搜**：VOLT 用归一化熵 $\mathcal{H}(v)$ 与边际信息效用 MUV 精准定位最优词表规模，并将离散词表构造转化为可由 Sinkhorn 高效求解的熵正则最优传输问题。
- **工程决定上线下限**：三级语料去重与 KL 散度过滤保障词表纯净；GPT-4 正则预分词保护代码结构与缩进；xVal 以连续标量调制嵌入突破数值离散化困境；LLaMA 3 扩容至 128k 缓解英语中心偏差。
- **跨语言与无分词器演进**：双语微调呈四象限分化，停滞象限的 BBPE 过度切分在小样本下应优先用零新增参数的 **Byte Shortening** 解决；长远来看，**BLT** 以熵驱动的动态 Patch 打破静态词表枷锁，将算力精准投向高信息密度字节边界。

</div>

<div class="next-section">
下一讲预告：深入自回归解码采样策略、Beam Search、KV Cache 与无损加速的投机解码 → <a href="../lec07-decoding/">Lecture 07：自回归生成与投机解码（Decoding &amp; Speculative）</a>
</div>
