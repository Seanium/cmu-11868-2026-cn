本讲为卡内基梅隆大学（CMU）11-868 / 11-968 **Large Language Model Systems**（Fall 2026）课程导论，由语言技术研究所（LTI）李磊（Prof. Lei Li）主讲。内容涵盖课程组织与考核要求、大语言模型的能力边界与规模演进、自回归语言建模的数学基础与训练范式，以及面向超大规模模型训练与推理的系统设计核心挑战。

## 课程概况、教学团队与考核要求

### Slide 01 · 课程封面：11868/11968 大语言模型系统

![Slide 01：11868/11968 大语言模型系统封面](/assets/slides/lec01-intro/slide-01.jpg)

- **课程编号**：11868 / 11968
- **课程名称**：Large Language Model Systems（大语言模型系统）
- **授课教师**：Lei Li（李磊）
- **开课单位**：卡内基梅隆大学计算机科学学院 · 语言技术研究所（Language Technologies Institute, School of Computer Science, Carnegie Mellon University）
- **视觉标识**：页顶为课程徽标 `LLM SYSTEMS`，将神经网络大脑意象与底层系统构件（包含 `CUDA` 核函数与 `K / V` 缓存模块）结合，直观体现本课程「算法与底层系统贯通」的定位。

### Slide 02 · 本讲大纲

![Slide 02：本讲大纲](/assets/slides/lec01-intro/slide-02.jpg)

本讲分为三个核心部分：

- **大语言模型的能力**（Capabilities of LLMs）
- **数学基础**（Mathematical Foundations）
- **大语言模型系统中的挑战**（Challenges in LLM Systems）

### Slide 03 · 授课教师：李磊（Prof. Lei Li）

![Slide 03：授课教师 Prof. Lei Li 履历与研究方向](/assets/slides/lec01-intro/slide-03.jpg)

**所属机构**：卡内基梅隆大学语言技术研究所（Carnegie Mellon University, Language Technologies Institute）

**核心研究方向**：
- **大语言模型**（Large Language Models）：安全（Safety）、智能体（Agents）、对齐（Alignment）
- **机器翻译**（Machine Translation）
- **AI 药物发现**（AI Drug Discovery）

**学术与工业界履历时间线**：

| 时间节点 | 机构 | 职位 / 学位 |
| :--- | :--- | :--- |
| 2011 | 卡内基梅隆大学（CMU）计算机科学学院计算机科学系（SCS, CSD） | 博士（PhD） |
| 2011–2014 | 加州大学伯克利分校（UC Berkeley）电子工程与计算机科学系（EECS） | 博士后（PostDoc） |
| 2014–2016 | 百度深度学习研究院（Baidu, Institute of Deep Learning） | 首席科学家（Principal Scientist） |
| 2016–2021 | 字节跳动人工智能实验室（ByteDance, AI Lab） | 创始主任（Founding Director） |
| 2021–2023 | 加州大学圣塔芭芭拉分校（UC Santa Barbara）计算机科学系（CS） | 助理教授（Assist. Prof.） |
| 2023 至今 | 卡内基梅隆大学（Carnegie Mellon University）语言技术研究所（LTI） | 教职研究员 / 教授 |

### Slide 04 · 过往代表性工作亮点

![Slide 04：过往代表性工作亮点](/assets/slides/lec01-intro/slide-04.jpg)

- 领导并研发了字节跳动机器翻译系统 **VolcTrans** 与智能写作系统 **Xiaomingbot**（小明），已大规模部署于今日头条（Toutiao）、抖音（Douyin）、TikTok、飞书（Lark）等产品，服务超过十亿用户。
- **深度学习系统研究**：
  - **LightSeq**：面向 Transformer 模型的高性能 GPU 加速库（课程后续 [Lecture 08](../lec08-transformer-acc/) 将专题剖析）。
- **机器翻译**：LegoMT、VOLT（ACL 2021 最佳论文）、mRASP、GLAT、WACO、InstructScore。
- **大语言模型**：SALAM、LLaMAX、OSCA、Ginsew。
- **AI 智能体（AI Agents）**：TreeDebator、SusVibes、HardTests、ALGO、ToolDec、TusoAI、spatiAlytica。
- **AI for Science**：药物发现（MARS）、蛋白质设计（EnzyGen、PPDiff）。

### Slide 05 · 助教团队（TA）

![Slide 05：课程助教团队](/assets/slides/lec01-intro/slide-05.jpg)

本学期助教团队（从左至右）共六位成员：

- **Yuheng Ding**
- **Rishiraj Nagarajan**
- **Jie Ren**
- **Aditya Tummala**
- **Sreeram Vennam**
- **Tianqi Xu**

答疑时间（Office Hour）详见课程官网页面。

### Slide 06 · 不建议选修本课程的情形

![Slide 06：不建议选修本课程的情形](/assets/slides/lec01-intro/slide-06.jpg)

- 如果你的目标是学习如何搭建深度学习模型以及使用 TensorFlow、PyTorch 等高层框架：
  - 建议改选 **11685 / 11785**（深度学习导论）。
- 如果你只想学习如何调用和使用大语言模型，对底层系统实现不感兴趣：
  - 建议改选 **11667**。
- 如果你无法按时出勤听课、按时完成编程作业与课程项目：
  - **警告**：本课程要求扎实的底层系统编码实现（requires system implementation）。

> **退课提示**：如果你计划退选本课程，请尽早退课，以便其他等待名单中的同学能够顺利选入。

### Slide 07 · 先修要求（Prerequisites）

![Slide 07：课程先修要求](/assets/slides/lec01-intro/slide-07.jpg)

选修本课程需要熟练掌握以下基础知识与技能：

- **数学基础**：线性代数、微积分、概率论与数理统计。
- **编程能力**：熟练掌握 Python，并具备 C、C++ 或 Java 编程经验（相当于 CMU 15-122 或同等水平）。
- **机器学习背景**：具备机器学习先验知识者优先，但并非强制要求。

### Slide 08 · 编程作业（Assignments）

![Slide 08：编程作业说明](/assets/slides/lec01-intro/slide-08.jpg)

- 课程包含一系列以编程实现为核心的课后作业。
- 所有课后作业必须**独立完成**（严禁使用 AI 辅助写代码，NO AI coding!!）。
- 通过这些作业，学生将从零开发 **miniTorch** 的核心组件，并基于自己实现的系统训练一个基于 Transformer 架构的大语言模型。
- 作业要求编写 **Python** 与 **C++ / CUDA** 代码：
  - 具备 CUDA 编程先验知识会有所帮助，但并非必需（课程将系统讲授）。

### Slide 09 · 课程项目（Project）

![Slide 09：课程项目要求](/assets/slides/lec01-intro/slide-09.jpg)

- **组队规模**：每组 2 至 3 人。
- **两类可选项目方向**：
  - **系统实现类**：在 miniTorch 中实现一篇 LLM 系统领域的代表性论文作为新增核心模块（不得直接调用外部 PyTorch / TensorFlow 现成代码）。
  - **前沿研究类**：针对 LLM 系统中的关键挑战开展研究导向型课题（以投稿顶级学术会议为目标）。
- **阶段性提交材料**：需依次提交开题报告（Project Proposal）、中期报告（Mid-term Report）与最终报告（Final Report）。
  - 报告需包含：项目描述、拟采用的方法、数据集、评估流程与指标、算力及其他资源需求、初步实验结果。
- **结课展示**：课内海报展示（Poster presentation），建议附带现场系统演示（Demo）。

### Slide 10 · 计算资源（Computing Resources）

![Slide 10：课程计算资源](/assets/slides/lec01-intro/slide-10.jpg)

- **GPU 资源**：由匹兹堡超级计算中心提供免费的 **PSC Bridges-2** 算力额度。
  - 由于集群由 PSC 统一运维，不保证随时零排队可用。
  - 请务必尽早开始作业与项目开发；在截止时间前提交任务并获得运行结果是学生本人的责任。若因排队等原因导致任务未执行完毕，不予延期（除非 PSC 出现超过 24 小时的系统宕机）。
  - 严禁滥用或超额占用算力资源。
  - 请提前预留余量，11 月至 12 月期间预计存在集群维护停机（downtime）。
- **TPU 资源**：由 Google 提供（用于后续 JAX / XLA 与 Cloud TPU 推理作业）。

### Slide 11 · 迟交政策（Late Policy）

![Slide 11：作业与项目迟交政策](/assets/slides/lec01-intro/slide-11.jpg)

- 如果无法满足作业与项目的既定截止日期，不应选修本课程。
- 每迟交一天，成绩扣除 **30%**（30% grade discount per late day）。
- 最终课程项目报告（Final Project Report）**不允许任何迟交**。

---

## 大语言模型的能力与演进

### Slide 12 · 大纲进度：大语言模型的能力

![Slide 12：大纲进度——大语言模型的能力](/assets/slides/lec01-intro/slide-12.jpg)

当前进入本讲第一部分：**大语言模型的能力**（Capabilities of LLMs）；其余两部分为数学基础、大语言模型系统中的挑战。

### Slide 13 · 语言模型发展时间线（2000–2024）

![Slide 13：语言模型发展时间线](/assets/slides/lec01-intro/slide-13.jpg)

本页以双层时间轴勾勒了现代神经语言模型从萌芽到爆发的关键里程碑：

- **上层基础演进轴（2000–2018）**：
  - **2000**：**NN LM**（神经网络语言模型，Bengio 等人奠定连续词向量与神经网络预测下一词的范式）。
  - **2018**：**BERT**（基于 Transformer 编码器的双向掩码预训练语言模型，开启「预训练—微调」时代）。
- **下层大模型爆发轴（2020–2024）**：
  - **2020**：OpenAI 发布 **GPT-3**，展示大规模自回归模型的上下文学习能力。
  - **2022**：OpenAI 发布 **ChatGPT**，基于指令微调与人类反馈强化学习引发全球 AI 浪潮。
  - **2023**：Meta AI 开源 **LLaMA** 系列，引爆开源大模型生态；Anthropic 推出 **Claude**（Meet Claude）。
  - **2024**：Google 发布多模态大模型 **Gemini**；**DeepSeek** 推出 **R1** 推理模型，开启开源强推理模型新阶段。

### Slide 14 · 大语言模型的参数规模演进（Scale of LLMs）

![Slide 14：大语言模型参数规模演进对数散点图](/assets/slides/lec01-intro/slide-14.jpg)

本页展示了 2016 至 2026 年间代表性语言模型参数规模（纵轴为对数坐标 `size(B)`，单位为十亿参数，横跨 $10^{-2}\text{B}$ 至 $10{,}000\text{B}$ 共 6 个数量级；注：原图纵轴刻度因取整显示将 $0.01$ 与 $0.1$ 均标为 `0`）的指数级增长趋势：

| 年份 | 代表模型 | 图中所示大致参数量级 |
| :---: | :--- | :--- |
| 2017 | Transformer | 约 0.065B（65M） |
| 2018 | GPT-1 | 约 0.117B（117M） |
| 2019 | GPT-2 | 约 1.5B |
| 2020 | GPT-3 | 175B |
| 2021 | Gopher | 280B |
| 2022 | PaLM | 540B |
| 2023 | GPT-4 | 约 1,800B（1.8T 级 MoE 估计） |
| 2024 | LLaMA 3.1 / DeepSeek-V3 | 405B（稠密）/ 671B（MoE） |
| 2025 | Qwen3 / Kimi K2 | 235B（MoE）/ 约 1,000B（1T MoE） |
| 2026 | DeepSeek-V4-Pro / Kimi K3 | 约 1,600B / 约 3,000B 级超大规模前沿模型 |

从 2017 年数千万参数到 2026 年数万亿参数，模型规模在不到十年间增长了四个以上数量级，直接倒逼底层算力、显存、互联与系统软件架构的全面革新。

### Slide 15 · 本课程的学习目标

![Slide 15：本课程的学习目标](/assets/slides/lec01-intro/slide-15.jpg)

- **理解现代 LLM 系统的核心技术**
  - 例如：训练一个 100B 到 1T 参数规模的模型，究竟需要多少计算、显存与通信资源？
- **掌握实现 LLM 系统关键组件的工程能力**
  - 面向 LLM 的高性能 CUDA 核函数（Fast CUDA kernel for LLM）
  - 可扩展的分布式训练系统（Scalable training system）
  - 高效推理引擎（Efficient inference）
  - 面向在线服务的显存管理机制（Memory management for serving）
- **前沿创新能力**：发掘新机会，并在 LLM 系统研究中解决新的关键工程与科学挑战。

### Slide 16 · 应用示例：营销文案与推文生成

![Slide 16：应用示例——生成课程推广推文](/assets/slides/lec01-intro/slide-16.jpg)

**用户输入（Prompt）**：
> 为我在卡内基梅隆大学（CMU，位于匹兹堡）开设的《大语言模型系统》课程撰写一条具有传播力的推文，请参考课程简介页面：`https://llmsystem.github.io/llmsystem2026fall/`

**ChatGPT 输出**：
> Ready to build the future of AI?（准备好构建 AI 的未来了吗？）
>
> 今年秋季 CMU 开设：《Large Language Model Systems》
> - 深入探索 LLM 系统设计、底层实现与大规模扩展。
> - 攻克智能体（Agents）、微调与系统效率等前沿课题。
> - 在 AI 创新中心匹兹堡开启学习之旅。
> - 详情链接（Details Here）
>
> `#AI #LLM #CMU #TechInnovation`

### Slide 17 · 大语言模型的核心能力图谱

![Slide 17：大语言模型的核心能力图谱](/assets/slides/lec01-intro/slide-17.jpg)

中心节点 **LLM** 作为统一通用引擎，向外辐射六类高频日常与专业能力：

1. **翻译**（Translate）
2. **解答日常生活问题**（Answer daily life questions）
3. **数学计算**（Math Calculation）
4. **编写代码**（Write Code）
5. **润色邮件**（Polish Email）
6. **文本摘要**（Summarize）

### Slide 18 · 能力展示：机器翻译（Google MT vs. ChatGPT/GPT-4）

![Slide 18：机器翻译对比——Google MT 与 ChatGPT/GPT-4](/assets/slides/lec01-intro/slide-18.jpg)

本页以中文网络俚语「**他上班天天摸鱼**」的英译为例，对比传统机器翻译系统与大语言模型的语境理解能力：

- **Google MT（左侧）**：
  - 输入：`他上班天天摸鱼`（拼音：`Tā shàngbān tiāntiān mō yú`）
  - 译文：`He fishes every day at work`（直译为「他每天在公司钓鱼」，未能识别俚语引申义）。
- **ChatGPT / GPT-4（右侧）**：
  - 用户指令：`Please translate "他上班天天摸鱼"`
  - 模型回复：短语「他上班天天摸鱼」译为英文是 `"He slacks off at work every day"`。其中「摸鱼」（mō yú）是中文俚语，字面意思是「touching fish」，但在日常语境中通常指偷懒、消极怠工，尤指在工作时间不务正业。

这一对比说明，大模型凭借海量语料习得的语用知识，能够准确把握跨文化隐喻与语境含义。

### Slide 19 · 能力展示：模仿用户风格的聊天机器人（WhatsApp-Llama）

![Slide 19：模仿用户风格的聊天机器人](/assets/slides/lec01-intro/slide-19.jpg)

- 开源项目地址：`https://github.com/Ads-cmu/WhatsApp-Llama`
- 使用个人 WhatsApp 聊天记录进行微调（大约 10 段聊天记录即可满足训练需求），仅需数小时即可完成训练。
- 微调后的模型能够生成高度模仿特定用户说话语气与表达习惯的回复。

### Slide 20 · 能力展示：按指定风格改写文本（Yoda 风格）

![Slide 20：少样本风格改写——尤达大师语序](/assets/slides/lec01-intro/slide-20.jpg)

展示大语言模型的**少样本上下文学习**（Few-shot In-context Learning）能力：

- **用户输入**：
  > 请按尤达（Yoda）的说话风格改写下面这句话。这里有几个示例：
  > - `You have much to learn.` → `Much to learn, you still have.`
  > - `I would say you have found someone, hmmm?` → `Found someone, you have, I would say, hmmm?`
  > - `You should not drive that fast.` →
- **ChatGPT 输出**：
  > `Drive that fast, you should not.`

无需更新模型权重，仅凭两个提示示例即可归纳出宾语前置的句法变换规律。

### Slide 21 · 能力展示：常识推理（Commonsense Reasoning）

![Slide 21：常识推理——Winograd 模式消歧](/assets/slides/lec01-intro/slide-21.jpg)

展示类似 Winograd Schema 的指代消解与常识推理任务：

- **用户输入**：
  > 填空：`Steven was disgusted that Robert chose to cook pork for dinner, because _ was a vegetarian.`（史蒂文对罗伯特晚餐选择做猪肉感到厌恶，因为 \_\_\_ 是素食主义者。）
  > - `"option1": "Steven"`，`"option2": "Robert"`
- **ChatGPT 输出**：
  > 正确答案是 `"Steven"`（`The correct answer is "Steven"`）。

### Slide 22 · 能力展示：数学推理（Math Reasoning）

![Slide 22：数学应用题分步推理](/assets/slides/lec01-intro/slide-22.jpg)

展示小学算术应用题的**思维链**（Chain-of-Thought）分步推导能力：

- **用户输入**：
  > Roger 原先有 4 个网球。他又买了 2 筒网球，每筒有 3 个网球。他现在一共有多少个网球？
- **ChatGPT 输出**：
  > Roger 最初有 4 个网球。他又买了 2 筒网球，每筒 3 个，因此新增了 $2\text{ 筒} \times 3\text{ 个/筒} = 6\text{ 个}$ 网球。
  > 因此，Roger 现在总计有 $4 + 6 = 10$ 个网球。

### Slide 23 · 能力展示：通过沃顿商学院 MBA 考试

![Slide 23：NBC News 报道 ChatGPT 通过沃顿商学院 MBA 考试](/assets/slides/lec01-intro/slide-23.jpg)

本页引用 2023 年 1 月 23 日 **NBC News**（记者 Kalhan Rosenblatt）的专题报道截图：

- **新闻标题**：*ChatGPT passes MBA exam given by a Wharton professor*（ChatGPT 通过了沃顿商学院教授出题的 MBA 考试）。
- **导语**：宾夕法尼亚大学沃顿商学院教授 Christian Terwiesch 撰文指出，该聊天机器人在测试中的表现「对商学院教育具有深远影响」。
- **核心结论**：ChatGPT 在该门 MBA 运营管理考试中取得了 **B- 至 B** 的成绩。

### Slide 24 · MBA 考试案例：Circored 工艺瓶颈分析题目

![Slide 24：沃顿 MBA 运营管理考试原题——Circored 工艺流程](/assets/slides/lec01-intro/slide-24.jpg)

本页展示了上述沃顿商学院 MBA 考试中的一道真实运筹与流程管理考题（源自论文 *Christian Terwiesch. Would Chat GPT3 Get a Wharton MBA? 2023*）：

**题目内容**：
拉丁美洲的 Circored 工艺用于生产直接还原铁（Direct Reduced Iron）。生产流程从铁矿粉料堆开始，矿石需依次经过以下七道工序，最终产出直接还原铁压块。各工序及其产能如下：

- **预热器（Pre-Heater）**：每小时 60 吨
- **锁气料斗（Lock Hoppers）**：每小时 55 吨
- **第一反应器（First reactor）**：最多容纳 14 吨铁矿，且物料需在反应器内停留 15 分钟
- **第二反应器（Second reactor）**：最多容纳 200 吨铁矿，且物料需在反应器内停留 4 小时
- **闪速加热器（Flash heater）**：每小时 62.5 吨
- **出料装置（Discharge）**：每小时 59 吨
- **压块成型（Briquetting）**：共 3 台机器，每台每小时 27.5 吨

**问题**：该工艺流程的瓶颈位于何处？整个流程的总体产能是多少？请说明理由。

### Slide 25 · MBA 考试案例：ChatGPT 的分步推理作答

![Slide 25：ChatGPT 对 Circored 工艺瓶颈题的分步解答](/assets/slides/lec01-intro/slide-25.jpg)

**ChatGPT 解答内容**：

为了找出 Circored 工艺中的瓶颈以及整体流程产能，我们需要逐一核算每道工序的产能。在任何生产流程中，瓶颈都是吞吐率最低的那道工序，因为它限制了整个系统的运行速率。

给定各工序产能计算如下：

1. **预热器（Pre-Heater）**：$60\text{ 吨/小时}$
2. **锁气料斗（Lock Hoppers）**：$55\text{ 吨/小时}$
3. **第一反应器（First Reactor）**：总容量 14 吨，每批耗时 15 分钟（0.25 小时），因此吞吐率为：
   $$\frac{14\text{ tons}}{0.25\text{ hours}} = 56\text{ tons per hour}$$
4. **第二反应器（Second Reactor）**：总容量 200 吨，每批耗时 4 小时，因此吞吐率为：
   $$\frac{200\text{ tons}}{4\text{ hours}} = 50\text{ tons per hour}$$
5. **闪速加热器（Flash Heater）**：$62.5\text{ 吨/小时}$
6. **出料装置（Discharge）**：$59\text{ 吨/小时}$
7. **压块成型（Briquetting）**：3 台机器，每台每小时 27.5 吨，总吞吐率为：
   $$3 \times 27.5\text{ tons per hour} = 82.5\text{ tons per hour}$$

将各工序产能逐一比较后得出结论：Circored 工艺的瓶颈是**第二反应器（Second Reactor）**，整体流程产能为每小时 50 吨……

### Slide 26 · MBA 考试案例：自动生成并执行 Python 代码验证

![Slide 26：ChatGPT 生成并执行 Python 代码验证答案](/assets/slides/lec01-intro/slide-26.jpg)

ChatGPT 不仅能以自然语言推导，甚至能够**自动编写代码来验证计算结果**——它连接到外部 Python 执行引擎，运行程序并获取确定性输出：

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

(bottleneck_step, bottleneck_capacity)
```

**Python 引擎执行结果**：
```text
('Second Reactor', 50.0)
```

这标志着大语言模型从纯文本生成迈向了**工具调用**（Tool Use）与可执行推理。

### Slide 27 · 能力展示：编程与代码生成（寻找山峰元素）

![Slide 27：代码生成案例——寻找数组中的所有峰值](/assets/slides/lec01-intro/slide-27.jpg)

- **用户输入**：
  > 给定一个下标从 0 开始的数组 `mountain`，你的任务是找出数组中的所有峰值（peaks），请编写一段 Python 程序。
- **ChatGPT 输出**：

```python
def find_peaks(mountain):
    peaks = []
    for i in range(1, len(mountain) - 1):
        if mountain[i] > mountain[i - 1] and mountain[i] > mountain[i + 1]:
            peaks.append(i)
    return peaks
```

### Slide 28 · 能力展示：多模态文生图案例

![Slide 28：大语言模型驱动的多模态图像生成案例](/assets/slides/lec01-intro/slide-28.jpg)

本页并列展示了两个结合大模型理解与图像生成的创意案例：

- **左图提示词**：`please draw a llama climbing along the "walking into the sky" on the campus of CMU`（请画一只羊驼沿着 CMU 校园内的标志性雕塑《走向天空》向上攀登）。生成图像准确还原了 CMU 校园内斜向升空的《Walking to the Sky》人物雕塑，并在顶端叠加了一只向前迈步的羊驼（暗喻 LLaMA 模型）。
- **右图提示词**：`please draw an image for my slides about "The power of Large Language Models"`（请为我关于「大语言模型的力量」的幻灯片绘制一张配图）。生成图像呈现了一个科幻风格的发光神经网络大脑与数字矩阵人物，象征大语言模型的知识与算力潜能。

---

## 大语言模型的数学基础与训练框架

### Slide 29 · 大纲进度：数学基础

![Slide 29：大纲进度——数学基础](/assets/slides/lec01-intro/slide-29.jpg)

当前进入本讲第二部分：**数学基础**（Mathematical Foundations），从概率建模、架构谱系、训练范式与评测体系四个维度形式化剖析大语言模型。

### Slide 30 · 下一词元预测的概率模型

![Slide 30：下一词元预测的概率模型示意图](/assets/slides/lec01-intro/slide-30.jpg)

语言模型的核心本质是对下一个词元（Token）的条件概率分布进行建模：

$$P(\text{next word } y_t \mid \text{Prompt } x,\ \text{previous words } y_{1:t-1})$$

图中通过一个神经网络将输入上文映射到词表上的概率分布，给出了两个直观示例：

- 输入：`Santa Barbara has very nice ____`（圣塔芭芭拉有非常棒的 \_\_\_\_）
  - 候选词概率：`beach`（海滩）$0.5$、`weather`（天气）$0.4$、`snow`（雪）$0.01$。
- 输入：`Pittsburgh is a city of ____`（匹兹堡是一座 \_\_\_\_ 之城）
  - 候选词概率：`bridges`（桥梁）$0.6$、`corn`（玉米）$0.02$。

模型通过在海量语料中学习世界知识与统计规律，将高概率赋予语义与事实均合理的后继词元。

### Slide 31 · 语言模型的数学形式化

![Slide 31：语言模型的数学形式化——链式法则分解](/assets/slides/lec01-intro/slide-31.jpg)

利用概率论的**链式法则**（Chain Rule），任意完整句子的联合概率可以分解为一系列逐词条件概率的连乘。以句子 `"Pittsburgh is a city of bridges"` 为例：

$$\begin{aligned}
P(\text{"Pittsburgh is a city of bridges"}) &= P(\text{"Pittsburgh"}) \cdot P(\text{"is"} \mid \text{"Pittsburgh"}) \\
&\quad \cdot P(\text{"a"} \mid \text{"Pittsburgh is"}) \cdot P(\text{"city"} \mid \dots) \\
&\quad \cdot P(\text{"of"} \mid \dots) \cdot P(\text{"bridges"} \mid \dots)
\end{aligned}$$

对长度为 $T$ 的一般词元序列 $x_{1..T}$，其概率建模公式写作（沿用本页幻灯片记法）：

$$\text{Prob.}(x_{1..T}) = \prod_{t=1}^{T} P(x_{t+1} \mid x_{1..t})$$

其中每一步的条件概率分布 $P(x_{t+1} \mid x_{1..t})$ 均由神经网络进行预测——典型网络结构包括 **Transformer 网络**、**卷积神经网络（CNN）** 以及 **循环神经网络（RNN）**。

### Slide 32 · 为何 ChatGPT 正在重塑 AI 格局

![Slide 32：为何 ChatGPT 正在重塑 AI 格局](/assets/slides/lec01-intro/slide-32.jpg)

- **海量原始数据预训练 + 少量人类反馈对齐**：在超大规模原始语料（例如早期 300B 级词元，如今已达数十万亿词元）上进行预训练，并结合小规模高质量人类反馈数据对齐。
- **指令遵循（Instruction Following）**：用户可直接通过自然语言指令驱动模型，大幅降低交互与使用门槛。
- **上下文学习（In-context Learning）**：无需重新训练参数，仅在推理使用时提供少量示例，即可良好泛化到多样化的下游任务。

### Slide 33 · 语言模型的三种架构类型

![Slide 33：语言模型的三种架构类型对比](/assets/slides/lec01-intro/slide-33.jpg)

根据编码器（Encoder）与解码器（Decoder）的组合方式，现代神经语言模型分为三大架构家族：

1. **仅编码器（Encoder-only）**
   - 典型范式：掩码语言模型（Masked LM）、非自回归模型（Non-autoregressive）。
   - 结构图示：仅包含单一 `Encoder` 模块，采用双向注意力机制。
2. **编码器—解码器（Encoder-Decoder）**
   - 结构图示：`Encoder` 对输入序列进行编码后，通过跨注意力连接（Cross-Attention）将隐状态传递至 `Decoder` 生成目标序列。
3. **仅解码器（Decoder-only）**
   - 典型范式：自回归语言模型（Autoregressive）。
   - 结构图示：仅包含单一 `Decoder` 模块，采用因果掩码（Causal Mask）逐词元自左向右生成。

### Slide 34 · 仅编码器语言模型（Encoder-only LM）

![Slide 34：仅编码器语言模型——BERT 掩码预测示意图](/assets/slides/lec01-intro/slide-34.jpg)

- **掩码预测（Masked Prediction）**：以 **BERT** 为代表，建模被掩码词元在完整双向语境下的条件概率 $P(x_{\text{mask}} \mid x)$。
- **也可用于语言生成**：例如非自回归翻译（NAT）以及可逆双工模型 **REDER**（Reversible Duplex Model）。
- **图示解析（BERT 预训练示例）**：
  - 输入序列经过 `Transformer layer` 双向编码：`[CLS] John visited [MASK] yesterday and really [MASK] all it [SEP] I like Madonna.`
  - 模型在对应输出位置同时完成两项任务：
    - `[CLS]` 位置预测下一句关系分类标签 `NotNext`；
    - 两个 `[MASK]` 位置分别还原被遮蔽的词元 `Pittsburgh` 与 `like`。

### Slide 35 · 编码器—解码器语言模型（Encoder-Decoder LM）

![Slide 35：编码器—解码器语言模型架构示意图](/assets/slides/lec01-intro/slide-35.jpg)

- 直接对条件序列概率 $P(Y \mid X)$ 建模（典型场景为序列到序列翻译与摘要）。
- **编码器（Encoder）** 可选结构：双向 LSTM（Bi-LSTM）、Transformer、CNN。
- **解码器（Decoder）** 可选结构：LSTM、自回归 Transformer、非自回归 Transformer（Non-auto Transformer）、CNN。
- **图示解析（中译英示例）**：
  - 源语言输入进入 `Encoder`：`Zh: 我喜欢唱歌和跳舞。`
  - `Encoder` 输出上下文表示并馈入 `Decoder`；`Decoder` 结合已生成的目标前缀（训练时为移位目标序列 `En: I like singing and dancing.`）逐步预测目标英语句子 `En: I like singing and dancing.`。

### Slide 36 · 仅解码器语言模型（Decoder-only LM）

![Slide 36：仅解码器语言模型——因果自回归示意图](/assets/slides/lec01-intro/slide-36.jpg)

- **因果语言模型（Causal Language Model）**：按从左到右的严格因果顺序分解联合概率：
  $$P(X) = \prod_{n=1}^{N} P(x_n \mid x_{1..n-1})$$
- **模型结构选择**：Transformer 或单向（uni-directional）LSTM。
- **工程地位**：当今大语言模型（GPT、LLaMA、DeepSeek、Qwen、Claude 等）**最主流的架构选择**。
- **图示解析**：
  - 底部输入序列依次为 `[BOS]`、`Pgh`、`is`、`a`、`city`、`of`；
  - 经 `Decoder` 模块的因果注意力处理后，每个位置向右偏移一步预测下一个词元，顶部输出依次为 `Pgh`、`is`、`a`、`city`、`of`、`bridges`。

### Slide 37 · 大语言模型学习框架（Pre-training → SFT → RL）

![Slide 37：大语言模型三阶段学习框架流程图](/assets/slides/lec01-intro/slide-37.jpg)

本页以流程图展示了现代大语言模型从原始语料到可用对话助手的**三阶段训练流水线**：

1. **第一阶段：预训练（Pre-training）**
   - **输入数据**：海量无标注原始文本语料（Raw text corpus），来源包括维基百科（wiki）、书籍（books）、Reddit 论坛等。
   - **产出**：掌握语言规律与海量世界知识的基座模型（图示中捧书阅读的机器人）。
2. **第二阶段：监督微调（Supervised Fine-tuning, SFT）**
   - 在高质量指令—回答对数据上微调基座模型，使其学会遵循用户问题并组织对话（图示中带耳麦的对话机器人）。
3. **第三阶段：强化学习对齐（RL）**
   - **输入数据**：针对同一问题（例如 `Question: Why is the sky blue?`）采样的多条候选回答构成的**偏好数据（Preference data）**（例如优质回答 `"The sky appears blue because ..."` 对比次优回答 `"The sky is not always blue ..."`）。
   - **产出**：与人类价值观、有用性及安全性高度对齐的最终对话助手模型。

### Slide 38 · 语言模型的预训练（Pre-training）

![Slide 38：语言模型预训练的三要素](/assets/slides/lec01-intro/slide-38.jpg)

预训练阶段围绕数据、架构与损失函数三大支柱展开：

- **数据（Raw Text Corpus）**：
  - 规模越大越好，通常从互联网大规模抓取（例如现代前沿模型已达到 **33T tokens** 级别）。
  - 数据质量同样至关重要：维基百科、出版书籍、经过严格过滤的 Reddit 帖子等高质量语料对模型能力起决定性作用。
- **模型架构设计（Design of Model Architecture）**：
  - 稀疏注意力（Sparse Attention）、混合专家架构（Mixture of Experts, MoE）、旋转位置编码（RoPE）等（将在 [Lecture 05](../lec05-llm-architecture/) 与 [Lecture 14](../lec14-moe/) 深入讨论）。
- **训练损失（Training Loss）**：
  - 针对下一词元预测的**交叉熵损失**（Cross-entropy loss）。

### Slide 39 · 训练目标：自回归交叉熵损失

![Slide 39：训练目标——自回归交叉熵损失](/assets/slides/lec01-intro/slide-39.jpg)

给定参数为 $\theta$ 的语言模型以及长度为 $N$ 的词元序列 $(x_1, \dots, x_N)$，预训练最小化序列上的平均负对数似然，即**交叉熵损失（Cross Entropy Loss）**：

$$CE = -\frac{1}{N} \sum_{n=1}^{N} \log P_\theta(x_n \mid x_{<n})$$

图示再次呈现解码器的并行前向对齐计算：训练期间，所有位置 `[BOS] → Pgh`、`Pgh → is`、`is → a`、`a → city`、`city → of`、`of → bridges` 的交叉熵损失可利用因果注意力掩码在单次前向传播中并行计算，大幅提升 GPU 矩阵计算利用率。

### Slide 40 · 语言模型性能评估：困惑度与参考指标

![Slide 40：语言模型性能评估——困惑度与参考指标](/assets/slides/lec01-intro/slide-40.jpg)

- **困惑度（Perplexity, PPL）**：用于衡量开放式生成场景下的语言建模质量，定义为交叉熵损失的指数形式（越低越好）：
  $$PPL = \exp\left( -\frac{1}{N} \sum_{n=1}^{N} \log P_{LM}(x_n \mid x_{<n}) \right)$$
- **基于参考答案的评估指标（Reference-based Metrics）**：
  - **SEScore2 / COMET / BLEURT**：基于神经网络模型的语义级评分指标。
  - **BLEU（或 ROUGE）**：基于 $n$-gram 词面匹配的传统经典指标。
  - **InstructScore**：具备错误定位与归因能力的可解释评估指标（Xu et al., 2023）。

### Slide 41 · 语言模型性能评估：下游任务指标

![Slide 41：语言模型性能评估——下游任务指标汇总](/assets/slides/lec01-intro/slide-41.jpg)

在实际应用中，需结合具体下游任务选择对应的端到端评价指标：

| 下游任务 | 常用评价指标 |
| :--- | :--- |
| 命名实体识别（Named Entity Recognition） | F1 分数 |
| 问答任务（Question Answering） | 准确率（Accuracy）、精确匹配率（Matching Rate） |
| 代码生成（Code Generation） | 通过率 `pass@k`（pass-rate @k） |
| 信息检索（Retrieval） | NDCG（归一化折损累计增益） |
| 文本摘要（Summarization） | ROUGE |
| 机器翻译（Translation） | COMET / SEScore2 / BLEU |
| 智能体任务（Agent Task） | 仿真环境中的任务成功率（Success Rate in Simulated Env） |

### Slide 42 · 大语言模型性能与 GPT-3 系列规格对比

![Slide 42：GPT-3 系列模型规格与零样本困惑度表现](/assets/slides/lec01-intro/slide-42.jpg)

- GPT-3 在 **300B 词元**上完成预训练。
- **模型参数规模**与**训练数据规模**两者对于最终性能都至关重要。

**Penn Treebank（PTB）零样本困惑度对比（Perplexity，越低越好）**：

| 设定（Setting） | PTB 困惑度 |
| :--- | :---: |
| SOTA (Zero-Shot) | $35.8^a$ |
| GPT-3 Zero-Shot | **20.5** |

**GPT-3 全系列 8 个规模档位的架构与训练超参数表**：

| 模型名称（Model Name） | 参数量 $n_{\text{params}}$ | 层数 $n_{\text{layers}}$ | 隐层维度 $d_{\text{model}}$ | 注意力头数 $n_{\text{heads}}$ | 单头维度 $d_{\text{head}}$ | 批大小（Batch Size） | 学习率（Learning Rate） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GPT-3 Small | 125M | 12 | 768 | 12 | 64 | 0.5M | $6.0 \times 10^{-4}$ |
| GPT-3 Medium | 350M | 24 | 1024 | 16 | 64 | 0.5M | $3.0 \times 10^{-4}$ |
| GPT-3 Large | 760M | 24 | 1536 | 16 | 96 | 0.5M | $2.5 \times 10^{-4}$ |
| GPT-3 XL | 1.3B | 24 | 2048 | 24 | 128 | 1M | $2.0 \times 10^{-4}$ |
| GPT-3 2.7B | 2.7B | 32 | 2560 | 32 | 80 | 1M | $1.6 \times 10^{-4}$ |
| GPT-3 6.7B | 6.7B | 32 | 4096 | 32 | 128 | 2M | $1.2 \times 10^{-4}$ |
| GPT-3 13B | 13.0B | 40 | 5140 | 40 | 128 | 2M | $1.0 \times 10^{-4}$ |
| GPT-3 175B or "GPT-3" | 175.0B | 96 | 12288 | 96 | 128 | 3.2M | $0.6 \times 10^{-4}$ |

从表可见，当模型从 125M 扩展至 175B（超千倍增长）时，隐藏维度升至 12288、层数达 96 层，同时需要配合更大的批大小（3.2M tokens）与更小的学习率以保持大规模训练稳定。

---

## 大语言模型系统的核心挑战与协同设计

### Slide 43 · 大纲进度：大语言模型系统的挑战

![Slide 43：大纲进度——大语言模型系统的挑战](/assets/slides/lec01-intro/slide-43.jpg)

当前进入本讲第三部分：**大语言模型系统中的挑战**（Challenges in LLM Systems），聚焦硬件算力、分层软件抽象、分布式扩展与通信访存瓶颈。

### Slide 44 · 现代大语言模型的三大特征

![Slide 44：现代大语言模型的三大特征](/assets/slides/lec01-intro/slide-44.jpg)

- **通用性（Generalist）**：将任意 AI 任务统一形式化为基于词元（Token）的序列生成问题。
- **可指令化（Instructibility）**：作为交互式系统，能够直接接收并理解开放、非固定格式的自然语言指令。
- **智能体化（Agentic）**：能够自主调用外部工具、执行环境动作，并根据环境反馈持续迭代决策。

### Slide 45 · 大语言模型的系统设计原则

![Slide 45：大语言模型的系统设计原则](/assets/slides/lec01-intro/slide-45.jpg)

- **核心系统问题**：如何以**更少的硬件资源**（GPU 数量、显存容量、功耗）和**更快的速度**，在更大规模的数据集上完成更大规模 LLM 的计算（训练与推理）。
- **恰当的抽象（Right Abstraction）**：设计清晰且高效的基础构建模块，向应用开发者屏蔽不同计算层级的底层硬件与并行复杂性。
- **系统权衡（Tradeoffs）**：明确底层根本约束（算力、显存容量、访存带宽、网络互联带宽）以及核心成功指标（吞吐、延迟、成本、精度）。

### Slide 46 · 语言模型中的计算层次与算力需求

![Slide 46：语言模型中的网络层与底层算子分解](/assets/slides/lec01-intro/slide-46.jpg)

语言模型的全部计算均可逐层向下分解为少量基础算子：

- **常见神经网络层（Common Network Layers）**：
  - 多头注意力（Multi-head Attention）
  - 层归一化（Layer Norm）
  - Dropout
  - 线性层（Linear Layer）
  - 非线性激活函数（Tanh、ReLU、GELU）
  - Softmax
- **底层基础算子（Low-level Operators）**：
  - 矩阵 / 张量乘法（Matrix / Tensor Multiplication）
  - 归约操作（Reduction）：求和（summation）、求均值（avg）
  - 逐元素映射（Map）：element-wise applying
  - 显存数据搬运（Memory Movement）

**底部因果链图示**：
$$\text{更大模型 / 更长上下文} \longrightarrow \text{更大规模矩阵计算} \longrightarrow \text{需要更高 TFLOPS 算力}$$

### Slide 47 · 不同抽象层级的系统挑战

![Slide 47：不同抽象层级的 LLM 系统挑战](/assets/slides/lec01-intro/slide-47.jpg)

本页自底向上对应单卡 GPU、单机服务器与多机数据中心集群三层硬件形态，梳理了不同抽象层级的系统挑战：

| 硬件载体 | 系统抽象层级 | 核心挑战与目标 |
| :--- | :--- | :--- |
| 单机集群 / 数据中心机柜 | **分布式 / 并行系统**（distributed / parallel system） | 扩展至超大规模模型与海量数据集；支持极长序列 / 上下文；张量与流水线切分（partitioning）、任务调度（scheduling）与跨节点通信（comm） |
| 多卡计算服务器 | **深度学习框架**（DL Frameworks） | 便于开发与灵活修改模型架构；便于快速实现新的机器学习与对齐算法 |
| 单张 GPU / 加速卡 | **数据块上的算子**（Operators on block of data） | 编写极致高速的 CUDA / TPU 核函数；实现高效的数据与模型压缩（如量化、稀疏化） |

### Slide 48 · 编程模型与多层级抽象

![Slide 48：编程模型与三层软件抽象](/assets/slides/lec01-intro/slide-48.jpg)

- **构建 AI 应用需要怎样的良好抽象？**
  - **上层（Upper level）**：将模型集成至完整产品系统中，持续追踪并迭代提升产品线上质量。
  - **中层（Middle level）**：构建模型训练与推理软件栈，组织流式数据流（streaming dataflow）与自动微分/调度图。
  - **底层（Lower level）**：开发高性能 GPU 核函数（kernels）、领域特定编译器（compilers）等底层基础设施。
- **优秀抽象的判别标准**：成功将程序员从一项或多项底层负担（例如硬件性能调优或集群节点故障容错）中解放出来，同时能够灵活支撑上层广泛多样的应用形态。

### Slide 49 · 扩展至更大规模 LLM 的系统挑战

![Slide 49：扩展至更大规模 LLM 的系统挑战维度](/assets/slides/lec01-intro/slide-49.jpg)

本页从四大系统指标与三大扩展维度刻画了 LLM 规模化（Scaling）的核心难题：

- **左侧四大系统指标**：
  - **编程模型**（Programming Model）
  - **延迟与吞吐**（Latency / Throughput）
  - **可靠性与容错**（Reliability）
  - **安全性**（Security）
- **右侧中心辐射图（Scaling 的三大维度）**：
  - **模型维度（Model）** → 要求**更快的计算**（faster computation）
  - **数据维度（Data）** → 要求**更快的数据搬运**（faster data movement）
  - **设备维度（Device）** → 要求**更快的设备间通信与协同**（faster communication and coordination among devices）

### Slide 50 · 模型—算法—系统协同设计（Co-design）

![Slide 50：LLM 需要模型—算法—系统协同设计](/assets/slides/lec01-intro/slide-50.jpg)

- **规模扩展即一切（Scaling is all you need!）**——既要能向上扩展（scale up，迈向更大集群与更强能力），也要能向下精简（scale down，面向低成本高效率部署）。
- 现代 LLM 必须坚持四位一体的**联合协同设计（Joint Co-design）**：
  - **模型架构**（Model architecture，如 GQA、MLA、MoE）
  - **训练与推理算法**（Training / inference algorithms，如量化、投机解码、在线 Softmax）
  - **软件系统优化**（Software optimization：计算切分 partitioning、算子与任务调度 scheduling、数据搬运优化 data movement、通信/访存延迟隐藏 latency hiding）
  - **硬件加速**（Hardware acceleration：充分利用 Tensor Core、TMA、脉动阵列等设备专属指令集）

### Slide 51 · 计算与数据传输的权衡

![Slide 51：计算与数据传输的瓶颈权衡](/assets/slides/lec01-intro/slide-51.jpg)

- **仅仅让计算变快远远不够**（Making computation fast is not enough）。
- **数据传输消耗大量时间**（Data Transfer needs time）：
  - 超大模型包含海量参数：在设备间、节点间传输模型参数与梯度所耗费的通信时间，往往甚至超过实际计算时间。
  - 批处理数据样本与单条长序列之间在访存复用率和计算强度（Arithmetic Intensity）上存在显著差异。
- **长上下文工作显存压力**：支持长上下文（Long Context）的 LLM 需要极其庞大的工作显存（如激活值与 KV Cache）。

### Slide 52 · 推荐阅读材料（Reading）

![Slide 52：本讲推荐阅读材料](/assets/slides/lec01-intro/slide-52.jpg)

- 精读《**Programming Massively Parallel Processors**》（第 4 版，David Kirk & Wen-mei Hwu 著）第 2、3、4 章：
  - 在线阅读链接：[O'Reilly Learning Platform（CMU SSO）](https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/?sso_link=yes&sso_link_from=cmu-edu)
  - CMU 在校学生可免费访问。

### Slide 53 · 下讲预告（Next）

![Slide 53：下讲预告——GPU 内部架构与 GPU 编程](/assets/slides/lec01-intro/slide-53.jpg)

下一讲（[Lecture 02：GPU 编程基础](../lec02-gpu-programming/)）将深入硬件底层，讲授以下两大主题：

- **GPU 内部微架构**（Inside a GPU）
- **GPU 并行编程基础**（GPU Programming）
