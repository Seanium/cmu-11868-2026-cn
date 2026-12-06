本讲基于芝加哥大学教授、LMCache 与 TensorMesh 创始人 Junchen Jiang 于 2026 年 4 月 22 日在 CMU 所作的特邀报告，系统阐述 **KV Cache 作为新一代 AI 内存抽象** 的演进脉络。内容涵盖工业界大规模 KV Cache 存储与传输的经济学及系统瓶颈、学术界在非前缀融合（CacheBlend）与在线流式压缩（CacheGen）方向的前沿突破、LMCache 解耦式架构设计与多级卸载实测表现，以及对 2026 年 LLM 推理分层架构、API 僵化风险与开源商业模式拐点的深度反思。

## 一、演讲背景与工业界的 KV Cache 演进（Slide 01–12）

### Slide 01 · 主题封面：KV Cache——全新的 AI 内存抽象

![Slide 01：KV Cache 全新 AI 内存抽象报告封面](/assets/slides/lec26-lmcache/slide-01.jpg)

- **主标题**：KV Cache：一种全新的 AI 内存抽象（KV Cache: A New AI Memory Abstraction）
- **演讲者**：Junchen Jiang
- **关联机构与项目标识**：**LMCache**、**TensorMesh**、**芝加哥大学**（The University of Chicago）
- **地点与日期**：卡内基梅隆大学（CMU），2026 年 4 月 22 日（4/22/2026）

---

### Slide 02 · 演进历程：从网络系统研究到 LMCache 与 TensorMesh

![Slide 02：主讲人从 2017 年至 2025 年的研究与创业时间轴](/assets/slides/lec26-lmcache/slide-02.jpg)

- **页面标题**：是什么引领我走到这里（What led me here）
- **时间轴节点图示**（从左至右依次展示机构标识、时间、里程碑与关键成果）：
  1. **2017 年 · 卡内基梅隆大学**（Carnegie Mellon University）
     - 研究方向：机器学习与网络系统交叉领域（ML + Networking）；
     - 荣誉：获 **CMU 计算机科学优秀博士论文奖**（CMU CS Dissertation Award）。
  2. **2023 年 1 月 · 芝加哥大学**（The University of Chicago）
     - 研究方向：开启 KV Cache 优化与系统研究（Research on KV cache optimization & systems）；
     - 学术首发：发表该领域首批关于 **KV Cache 流式传输**（streaming）、**融合**（blending）与 **跨 LLM 共享**（cross-LLM sharing）的奠基性论文。
  3. **2024 年 4 月 · LMCache**
     - 开源里程碑：推出首个面向 KV Cache 的开源系统（1st open-source system for KV cache）；
     - 社区影响力：累计获得 **8K GitHub Stars**，每日 Docker 镜像下载量达 **3K** 次。
  4. **2025 年 1 月 · TensorMesh**
     - 商业化落地：首家提供专业 KV Cache 优化服务的公司（1st to offer KV cache optimization）；
     - 投资方阵容：获得 CoreWeave、AMD、NVIDIA、Laude Ventures、Valley Capitals 支持。

---

### Slide 03 · 报告议程

![Slide 03：本次讲座的四大部分议程概览](/assets/slides/lec26-lmcache/slide-03.jpg)

本场报告围绕以下四个核心部分展开：

1. **工业界中的 KV Cache**（KV cache in industry）
2. **学术研究中的 KV Cache**（KV cache in research）
3. **为什么需要 LMCache？**（Why LMCache?）
4. **经验与行业反思？**（Lessons??）

---

### Slide 04 · KV Cache：高效 LLM 推理的关键枢纽

![Slide 04：KV Cache 在 LLM 推理链路中的位置与四大核心收益](/assets/slides/lec26-lmcache/slide-04.jpg)

- **页面标题**：KV Cache：高效 LLM 推理的关键（KV Cache: Key To Efficient LLM Inference）
- **架构交互图示**：
  - 居中自上而下为推理链路：用户 **请求**（Request）进入 **大语言模型**（LLM），LLM 与底层的 **KV Cache**（以二维张量网格表示）进行高频双向读写交互。
- **KV Cache 带来的四大核心收益**（以四个双向箭头连接至 KV Cache）：
  - **降低 GPU 算力成本**（Cut GPU Costs）；
  - **降低请求响应延迟**（Reduce Request Latency）；
  - **提升系统可扩展性**（Better Scalability）；
  - **避免冗余计算**（Avoid Redundant Computation）。
- **图示致谢**：Courtesy Yihua Cheng

---

### Slide 05 · KV Cache 如何避免重复计算

![Slide 05：注意力层 Q-K-V 矩阵乘法通过复用 KV Cache 将复杂度从二次降为线性](/assets/slides/lec26-lmcache/slide-05.jpg)

- **页面标题**：KV Cache 如何避免重复计算（How KV cache avoids repeated computation）
- **输入序列构成与图示**：
  - 顶部输入总计包含 $M$ 个 token（Input: $M$ tokens），由两部分拼接而成：
    - **已复用部分**（蓝色长条，Reused tokens）：$N$ 个历史 token（例如共享上下文 context）；
    - **新增部分**（橙白斜纹短条）：$s$ 个新 token（例如用户当前查询 user query），满足 $M = N + s$。
  - 右上角标注蓝色强调文字：**驻留在 GPU 显存中的 KV Cache**（KV Cache in GPU RAM）。
- **逐层注意力计算与复杂度降维**：
  - 左侧展示模型的多层堆叠结构（包含 `Layer i` 等各层），自上而下逐层计算并输出 **下一个 token**（Next token）。
  - 右侧展开 `Layer i` 内部的注意力计算：每一层都必须执行 **Q-K-V 矩阵乘法**（Each layer has to perform Q-K-V multiplication）：
    - 在无缓存的情况下，完整的 $Q$、$K$、$V$ 矩阵长度均为 $M$，计算复杂度为 $O(M^2)$；
    - 复用 GPU 显存中的 KV Cache 后，图示将 $Q$ 矩阵中对应前 $N$ 个历史 token 的区域打上红色大叉（无需重新计算），仅保留新增 $s$ 个 token 的查询向量，与包含全部 $M = N + s$ 个 token 的 $K$、$V$ 矩阵（其中前 $N$ 列直接读取缓存、后 $s$ 列实时计算）相乘，即执行 $(Q)^T \times K \times (V)^T$ 的精简形式：
    $$O(M^2) \Longrightarrow O(Ms)$$
- **图示致谢**：Courtesy Yuhan Liu

---

### Slide 06 · KV Cache 正占据 AI 基础设施的中心舞台

![Slide 06：Google Trends 显示 KV Cache 搜索热度首次超越 Attention 机制](/assets/slides/lec26-lmcache/slide-06.jpg)

- **页面标题**：KV Cache 正走向 AI 基础设施的中心舞台（KV cache is taking the central stage of AI infra）
- **Google Trends 趋势图解析**：
  - **时间跨度**：2025 年 5 月 3 日（5/3/25）至 2026 年初（跨越 6/22/25、8/11/25、9/30/25、11/19/25、1/8/26 等节点）；
  - **纵轴**：搜索热度指数（0 至 100）；
  - **曲线对比**：蓝色曲线代表 **KV Cache**，橙色曲线代表 **Attention mechanism**（注意力机制）。2025 年 5 月至 11 月期间两者平缓上升且 KV Cache 略低；2025 年底两曲线交汇，进入 2026 年 1 月后 KV Cache 热度陡峭飙升至 80 以上，显著拉开与 Attention mechanism（约 58）的差距。
  - **背景媒体报道水印**：图表后方隐约可见多家技术媒体与云厂商的新闻截图，如关于 NVIDIA 新一代 KV Cache 系统引发存储生态热议，以及在 OCI 上借助 LMCache 加速 LLM 推理的技术博文。
- **底部核心结语**：**有史以来第一次，作为 LLM 注意力机制一部分的 KV Cache，获得了比「Attention（注意力）」本身更多的关注**（For the first time, KV cache, a part of LLM Attention, gets more attention than Attention.）。

---

### Slide 07 · KV Cache 的崛起：工业界与学术界双轮驱动

![Slide 07：KV Cache 崛起的双轮驱动——工业界存储传输与学术界优化，本节聚焦工业界](/assets/slides/lec26-lmcache/slide-07.jpg)

- **页面标题**：KV Cache 的崛起（The Rise of KV Cache）
- **双柱结构图示**（左右两侧分别以橙色箭头向上汇聚至标题）：
  - **工业界**（Industry，本页以橙色手绘圆角框高亮选中，标志进入第一部分讨论）：越来越多的 KV Cache 正在被持久化存储与跨层传输（More KV caches are stored / transferred）。
  - **学术界**（Academia）：越来越多基于 KV Cache 的算法与系统优化工作涌现（More KV cache-based optimizations）。

---

### Slide 08 · 单张 GPU 每天即可生成海量 KV Cache

![Slide 08：单张 AMD MI300X GPU 运行 DeepSeek R1 FP16 每日生成 15 TB KV Cache 的定量测算](/assets/slides/lec26-lmcache/slide-08.jpg)

- **页面标题**：GPU 会生成 **海量** 的 KV Cache（GPUs generate lots of KV cache）
- **核心测算问题**：**一张 MI300X GPU 每天会生成多少 KV Cache？**（How much KV cache is generated by one MI300X GPU per day?）
- **定量计算公式**（以 DeepSeek R1 FP16 模型为例）：
  $$\text{日生成量} = \text{每日秒数} \times \text{每秒处理 token 数} \times \text{每 token 对应的 KV 大小}$$
  $$= 86{,}400\ \text{s/day} \times 2{,}625\ \text{tokens/s} \times \sim 68.6\ \text{KB/token} \approx \mathbf{15\ TB}$$
- **工程含义**：仅单张 GPU 每日产出的 KV Cache 体量就高达 **15 TB**，远超单卡显存容量，直接催生了大规模外部存储与卸载需求。

---

### Slide 09 · 为什么要存储 KV Cache？经济账与盈亏平衡点

![Slide 09：存储 KV Cache 的成本收益模型与 1000 节点三年节省 2900 万美元测算](/assets/slides/lec26-lmcache/slide-09.jpg)

- **页面标题**：为什么要存储 KV Cache？（Why storing KV cache?）
- **核心结论**：**存储更多 KV Cache 可以直接省钱！**（Storing more KV caches saves money!）
- **成本假设**（Assume）：
  - **GPU 算力**：大型模型部署在 8 卡 GPU 节点上，单卡成本为 **\$2/GPU/小时**（\$2/GPU/hour）；
  - **外部存储**：1 TB 二级存储（tier-2 storage），具备相对低廉的存储单价，仅 **\$0.15/小时**（\$0.15/hr）。
- **盈亏平衡点**（Break-even point）：需要多大比例的请求命中缓存，才能让整个缓存系统收回成本？
  - **1.06%**（等价于一条特定的已缓存提示词每周只需被命中 2–3 次即可回本）。
- **规模化收益测算**：如果有 **10%** 的查询命中了已缓存的提示词，能节省多少开销？
  - 在一个 **1,000 节点** 的集群部署上，3 年周期内可节省约 **\$3,300 万**（Saves ~\$33M over 3 years）；
  - 扣除 **\$400 万** 的存储成本（\$4M storage cost），净节省高达 **\$2,900 万**（saves \$29M）。
- **在线测算工具链接**：[TensorMesh AI Inference Cost Calculator](https://www.tensormesh.ai/blog-posts/ai-inference-cost-calculator)

---

### Slide 10 · 绝大多数 KV Cache 并不驻留在 GPU 显存中（增长趋势）

![Slide 10：连续五周归一化 KV Cache 规模堆叠柱状图，显示绝大多数数据位于 GPU 显存之外](/assets/slides/lec26-lmcache/slide-10.jpg)

- **页面标题**：绝大多数 KV Cache **并不** 在 GPU 显存中（Most KV cache is not in GPU RAM）
- **堆叠柱状图解析**：
  - **横轴**：时间推移，从第 1 周（Week 1）到第 5 周（Week 5）；
  - **纵轴**：归一化 KV Cache 规模（`(Normalized) KV cache size`，范围 0 至 100）；
  - **数据分布**：底部蓝色区块代表 **GPU 显存内**（GPU RAM）的 KV Cache，上方橙色区块代表 **GPU 显存外**（Not in GPU RAM）的 KV Cache。
  - 随着业务运行与历史累积，第 1 周至第 5 周的总 KV Cache 规模呈指数级攀升（从约 9 增长至约 90）；到第 5 周时，**GPU 显存中仅容纳了约 10 个单位（约占 1/9）**，而高达 **约 80 个单位（近 90%）** 的 KV Cache 全部存储在 GPU 显存之外的各级介质中。

---

### Slide 11 · KV Cache 的多级存储演进路线（2023–2025 Q4）

![Slide 11：2023 年至 2025 年 Q4 KV Cache 存储层级向 CPU RAM、SSD 内存池和远程云存储扩展的路线图](/assets/slides/lec26-lmcache/slide-11.jpg)

- **页面标题**：绝大多数 KV Cache **并不** 在 GPU 显存中（Most KV cache is not in GPU RAM）
- **存储层级演进时间轴图示**（左侧用户携带文档输入至 GPU，生成绿色立方体表示的 KV Cache，随后通过蓝色箭头逐级卸载至右侧三层灰色存储池）：
  1. **2023 年起**（Since 2023）：仅驻留在 **GPU 显存**（GPU RAM）中；
  2. **2025 年 Q1**：卸载扩展至主机 **CPU 内存**（CPU RAM）；
  3. **2025 年 Q3**：进一步下沉至 **SSD 与内存池化层**（SSD, memory pooling）；
  4. **2025 年 Q4**：延伸至 **远程存储**，包括对象存储 S3、跨云存储等（Remote: S3, cross-cloud, ...）。

---

### Slide 12 · 工业界面临的两大核心挑战

![Slide 12：工业界在多级 KV Cache 架构下面临的容量上限与跨层加载延迟两大瓶颈](/assets/slides/lec26-lmcache/slide-12.jpg)

- **页面标题**：工业界面临的挑战（Challenges facing industry）
- **图示解析**：上方用户请求驱动 GPU 生成 KV Cache，下方另一用户携带历史文档请求复用缓存，系统需通过三条红色箭头将 KV Cache 从 CPU RAM、SSD/内存池或远程存储（S3/跨云）回载到 GPU。图中用两个红色标注气泡精准点出两大痛点：
  1. **容量挑战**：**如何在 GPU/CPU 内存中装下更多 KV Cache，以支撑最大批处理规模（max batch size）？**（How to fit more KV cache in GPU/CPU RAM for max batch size?）
  2. **带宽与延迟挑战**：**如何更快地在外部存储与 GPU 之间搬运 KV Cache？**（How to move KV cache between storage and GPU faster?）

---

## 二、学术界的 KV Cache 研究：Blending 与 Compression（Slide 13–29）

### Slide 13 · 转向学术界视角：低成本存储与高效利用

![Slide 13：KV Cache 崛起双轮驱动切换至学术界视角，聚焦存储成本与利用效率两大问题](/assets/slides/lec26-lmcache/slide-13.jpg)

- **页面标题**：KV Cache 的崛起（The Rise of KV Cache）
- **视角切换图示**：
  - 左侧 **工业界**（更多 KV Cache 被存储与传输）下方以红字总结出上一节遗留的两个根本问题：
    - **如何以更低成本存储更多 KV Cache？**（How to store more KV cache cheaply?）
    - **如何高效地利用已存储的 KV Cache？**（How to use stored KV cache efficiently?）
  - 右侧 **学术界**（Academia：越来越多基于 KV Cache 的优化）被橙色手绘框高亮选中，标志报告正式进入第二部分。

---

### Slide 14 · KV Cache 是面向未来的新型 AI 原生数据

![Slide 14：从中间计算状态、模型内部理解与直接影响输出三个维度重新定义 KV Cache](/assets/slides/lec26-lmcache/slide-14.jpg)

- **页面标题**：KV Cache 是全新的 **AI 原生数据**（KV Cache is the new AI-Native Data）
- **本质与能力映射表**（左侧绿色 KV Cache 立方体引出三条「KV cache 是什么」到「因此 KV cache 可以做什么」的映射关系）：

| KV Cache 是……（KV cache is...） | 因此 KV Cache 可以被……（So KV cache can be...） |
| :--- | :--- |
| **中间计算状态**（The intermediate compute states） | **直接复用以跳过重复计算并降低延迟**（Reused to skip compute and reduce delay） |
| **LLM 的内部语义理解**（LLM's internal understanding） | **在保持语义的前提下进行近似压缩**（Approximated while preserving its semantics） |
| **直接决定下一个生成 token 的要素**（What directly affects next token，黄底高亮） | **被主动操控以影响模型输出准确率**（Manipulated to influence output accuracy，黄底高亮） |

- **底部绿色横幅核心论断**：**KV Cache 不仅仅是普通的张量，它是面向未来的 AI 原生数据！**（KV cache is not mere tensors, it's the AI-native data for the future!）

---

### Slide 15 · 学术界爆发：2025 年 KV Cache 论文量增长 40 倍

![Slide 15：KV Cache 相关论文数暴涨 40 倍与沿性能提升曲线展开的技术演进光谱](/assets/slides/lec26-lmcache/slide-15.jpg)

- **页面标题**：2025 年关于 KV Cache 的研究论文数量是 2023 年的 **40 倍**（40x more papers on KV cache in 2025 than in 2023）
- **性能演进曲线图示**：
  - 纵轴为 **系统性能**（Performance），一条向上加速弯曲的灰色演进曲线自左下向右上延伸，沿曲线依次标注了从基础内存管理到前沿语义操控的完整研究谱系：
    1. 分页注意力（Paged attention）
    2. Prefill-Decode 分离（PD disagg.）
    3. CPU 与远程卸载（CPU/remote offloading）
    4. 分布式管理（Distributed mngmnt）
    5. 应用感知管理（App-aware mngmnt）
    6. KV Cache 压缩（KV cache compression）
    7. KV Cache 融合（KV cache blending）
    8. 误差校正（Error correction）
    9. 语义级缓存复用（Semantic cache reuse）
    10. 跨模型缓存复用（Cross-model cache reuse）
    11. 可训练 KV Cache（Trainable KV cache）
    12. 用于检索的 KV Cache（KV cache for retrieval）
    13. 注意力引导/操控（Attention steering）
    14. 以及更多前沿方向（`...`）

---

### Slide 16 · 工业界与学术界的技术断层：聚焦压缩与融合

![Slide 16：橙色虚线划分存储管理与高级优化，指出工业界与多数开源系统尚未跨过该界线](/assets/slides/lec26-lmcache/slide-16.jpg)

- **页面标题**：2025 年关于 KV Cache 的研究论文数量是 2023 年的 **40 倍**（40x more papers on KV cache in 2025 than in 2023）
- **演进光谱分区解析**（在 Slide 15 的基础上增加橙色虚线分界与高亮标注）：
  - **虚线左侧 · KV Cache 存储与管理**（KV cache storage & mngmnt，灰色标签）：包含 Paged attention、PD disagg.、CPU/remote offloading、Distributed mngmnt、App-aware mngmnt。
  - **虚线右侧 · 高级 KV Cache 优化**（Advanced KV cache optimizations，绿色高亮标签）：包含 KV cache compression、KV cache blending、Error correction、Semantic cache reuse、Cross-model cache reuse、Trainable KV cache、KV cache for retrieval、Attention steering 等。
  - **关键现状标注**：橙色气泡指向虚线处直言——**工业界以及大多数开源软件尚未抵达此处！**（Industry & most OSS aren't here yet!）
  - **后续重点框选**：图中以两个绿色圆角矩形重点框出 **KV cache compression**（压缩）与 **KV cache blending**（融合），作为接下来深入剖析的两项代表性技术。

---

### Slide 17 · 专题引入：什么是 KV Cache Blending？

![Slide 17：过渡页——什么是 KV Cache 融合（KV Cache Blending）](/assets/slides/lec26-lmcache/slide-17.jpg)

- **页面标题**：什么是 **KV Cache 融合**？（What is KV Cache Blending?）

---

### Slide 18 · 传统前缀缓存（Prefix Caching）为何不够用？

![Slide 18：两段已缓存文本块拼接组合时，第二段属于非前缀复用而无法直接命中前缀缓存](/assets/slides/lec26-lmcache/slide-18.jpg)

- **页面标题**：前缀缓存远远不够（Prefix caching not sufficient）
- **交互示意图解析**：
  - 首位用户发送 **黄色文本块**，经 LLM 计算后将其对应的黄色 KV Cache 存入右侧的 **KV Cache 存储池**（Storage of KV caches）；
  - 第二位用户发送 **绿色文本块**，同样经 LLM 计算后将绿色 KV Cache 存入存储池；
  - 第三位用户发送由 **[黄色文本块 + 绿色文本块]** 拼接而成的新请求（典型于 RAG 多文档检索场景）：
    - 黄色块处于提示词最前端（严格前缀），可直接从存储池加载复用；
    - 绿色块位于黄色块之后，属于 **非前缀复用**（Non-prefix reuse），其加载连线上被打上了醒目的 **红色大叉**——传统前缀缓存机制无法直接复用非前缀位置的 KV Cache。

---

### Slide 19 · 根因剖析：直接拼接导致跨块注意力缺失

![Slide 19：热力图对比全量计算与直接拼接 KV Cache，展示 Chunk 2 对 Chunk 1 的跨块注意力完全丢失](/assets/slides/lec26-lmcache/slide-19.jpg)

- **页面标题**：为什么？缺失的跨块注意力（Why? Missing cross-attention）
- **左右注意力矩阵热力图对比**（横纵坐标均为 token 索引 `0–25`，前段为 `Chunk 1`，后段为 `Chunk 2`）：
  - **左侧 · 正常全量 Prefill**（`Chunk 1` + `Chunk 2` + `[Query]` 一起送入 LLM）：
    - 在左下角黄框标出的 `Chunk 2`（行）对 `Chunk 1`（列）的注意力子矩阵中，存在若干高亮色块，代表 **文档 1 与文档 2 之间的跨块注意力**（Cross-attention of Doc1 and Doc2），模型借此融合两段上下文的关联信息。
  - **右侧 · 简单拼接预计算 KV Cache**（`KV cache Chunk 1` + `KV cache Chunk 2` + `[Query]` 送入 LLM）：
    - 由于 `Chunk 2` 的 KV Cache 是独立预计算的，当时它并未「见过」`Chunk 1`，因此左下角黄框区域呈现一片空白（全零）：**简单拼接 KV Cache 会完全忽略跨块注意力**（Cross-attention is ignored when simply concatenating KV cache），导致生成质量严重退化。
- **图示致谢**：Courtesy Jiayi Yao

---

### Slide 20 · CacheBlend 的核心洞见

![Slide 20：CacheBlend 论文首页与核心思想——选择性更新非前缀 KV Cache 以恢复跨块注意力](/assets/slides/lec26-lmcache/slide-20.jpg)

- **页面标题**：CacheBlend 的核心洞见（CacheBlend's Key Insight）
- **左侧论文展示**：
  - 论文标题：*CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion*（ACM EuroSys 2025，获最佳 artifact 徽章）
  - 作者：Jiayi Yao、Hanchen Li、Yuhan Liu、Siddhant Ray、Yihua Cheng、Qizheng Zhang 等（芝加哥大学 / 香港中文大学（深圳） / 斯坦福大学）
  - 醒目收益框：**在不损失生成质量的前提下，为 RAG 查询带来 2–4 倍的 Prefill 加速**（2–4x faster prefill for RAG queries without hurting quality）。
- **右侧与底部绿色标注框核心思想**：
  - 指向右侧热力图中缺失跨块注意力的黄框区域，提出 **CacheBlend 的核心思路**：**选择性地更新非前缀部分的 KV Cache，以恢复跨块注意力**（Selectively update non-prefix KV cache to recover the cross-attention.）。

---

### Slide 21 · Prefill 计算量与生成质量的权衡空间

![Slide 21：二维坐标图展示直接复用、全量 Prefill 与 CacheBlend 选择性 Prefill 的帕累托位置](/assets/slides/lec26-lmcache/slide-21.jpg)

- **页面标题**：计算量与生成质量的权衡（Computation vs. quality）
- **二维权衡坐标系解析**（横轴：Prefill 阶段的计算量 `Amount of computation during prefill`；纵轴：生成质量 `Generation quality`）：
  - **右上角黑点**：**全量 Prefill 所有 token**（Fully prefill all tokens）——生成质量最高，但计算开销极大；
  - **左下角黑点**：**直接复用 KV Cache**（Directly reusing KV caches）——计算开销极低，但因丢失跨块注意力导致生成质量大幅滑坡；
  - **左上角绿点（理想目标区域）**：「**如何到达这里？**」（How to get here?）——兼具极低计算量与媲美全量计算的高质量；
  - **破局方案**（中央绿色斜体）：**只选择性地对极少数 token 执行 Prefill 如何？这就是 CacheBlend**（How about selectively prefill just a few tokens? CacheBlend）。
- **底部文献引用**：CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion, ACM EuroSys 2025

---

### Slide 22 · 全量 Prefill vs. 选择性 Prefill（CacheBlend）的层级执行机制

![Slide 22：24 层 Transformer 示意图对比全量重算 Doc 2 与 CacheBlend 逐层仅重算少数关键 token](/assets/slides/lec26-lmcache/slide-22.jpg)

- **页面标题**：全量 Prefill 与选择性 Prefill（CacheBlend）对比（Full prefill vs. Selective prefill (CacheBlend)）
- **图例说明**：浅灰色块代表 **复用的缓存**（Reused cache），浅绿色块代表 **重新计算的缓存**（Recomputed cache）。底部输入均为 `Chunk 1`（黄）拼接 `Chunk 2`（绿）。
- **左侧 · 全量 Prefill**（Full prefill）：
  - 从 `Layer 0`、`Layer 1`、`Layer 2` 直至 `Layer 23`，`Chunk 1` 的 KV 得以复用（灰），但 **在所有层上都必须重新计算 Doc 2（Chunk 2）全部 token 的 KV**（整块为绿，Compute the KV of all tokens of Doc 2 on all layers）。
- **右侧 · 选择性 Prefill（CacheBlend）**：
  - 仅在底层（如 `Layer 0`）评估 token 偏差后，从 `Layer 1`、`Layer 2` 到 `Layer 23`，**每一层仅重新计算极少数被选中的关键 token（HKVD tokens）的 KV**（绿色竖条逐层收窄，其余绝大部分区域保持灰色复用，Only recompute the KV of a few selected tokens on each layer）。
- **底部文献引用**：CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion, ACM EuroSys 2025

---

### Slide 23 · CacheBlend 实测效果：首字延迟提速 3 倍

![Slide 23：2WikiMQA 基准测试结果图，展示 CacheBlend 在保持同等 F1 分数下 TTFT 提速 3 倍](/assets/slides/lec26-lmcache/slide-23.jpg)

- **页面标题**：CacheBlend 的效果：更快的响应速度（Effect of CacheBlend: Faster response）
- **实验设置**（Setup）：
  - **数据集**（Dataset）：`2WikiMQA`，每条查询检索 Top 6 个文本块（每块 512 tokens）；
  - **样本规模**：采样 1.5K 条查询（1.5K sampled queries）；
  - **模型**（Model）：Llama 70B；
  - **硬件**（GPU）：2x A40；
  - **初始缓存位置**：KV Cache 初始存储在磁盘上（KV cache initially stored on disk）。
- **右侧性能对比图解析**（横轴：首 token 生成延迟 `Time to first token (TTFT)`，单位秒，范围 0–3+；纵轴：问答准确度 `F1 score`，范围 0.0–0.4；灰框箭头指向左上方标注 **Better**，即越低延迟、越高 F1 越优）：
  - **全量 KV 重算**（Full KV recompute）：TTFT 超过 3 秒；
  - **仅缓存前缀**（Caching prefix only）：TTFT 约 2.5 秒，F1 约 0.35–0.4；
  - **直接复用 KV（无重算）**（KV reuse, no recompute）：TTFT 低于 1 秒，但 F1 骤降至 0.1 以下；
  - **CacheBlend（选择性重算）**（CacheBlend, selective recompute）：保持与全量/前缀缓存相当的高 F1 分数（约 0.35–0.4），同时绿色向左箭头标示其 TTFT 缩减至约 1 秒左右，实现 **3 倍提速**（3x faster）。
- **底部文献引用**：CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion, ACM EuroSys 2025

---

### Slide 24 · CacheBlend 实测效果：反超全量计算的更高准确率

![Slide 24：代码补全任务中不同重算比例下的归一化编辑相似度曲线，重算比例 0.2–0.3 时准确率超越全量 Prefill](/assets/slides/lec26-lmcache/slide-24.jpg)

- **页面标题**：CacheBlend 的效果：更高的回答准确率（Effect of CacheBlend: Higher response accuracy）
- **左侧实验配置**：
  - **模型**（Model）：`gpt-oss-20b`（图表标题标注为 `openai-gpt-oss-20b`）；
  - **任务**（Task）：代码补全（Code completion，数据集为 `repobench-p_e`，样本数 `sample num: 300`，图例标注 `Chunk Size: 512, Chunk Num: 5`）；
  - **评测指标**（Accuracy）：输出编辑相似度（Output edit similarity，纵轴以全量重算为基准做归一化，即 `Normalized Edit Similarity Score`）。
- **右侧折线图趋势解析**（横轴：`Recompute Ratio` 重算比例，0.0 至 1.0；纵轴：归一化编辑相似度，0.95 至 1.07）：
  - 当重算比例为 `0.0`（纯拼接不重算）时，归一化得分约为 `0.955`；
  - 当重算比例提升至 `0.05` 与 `0.1` 时，得分迅速跃升至约 `1.037` 与 `1.055`，已反超全量重算基准（`1.00`）；
  - 当重算比例处于 `0.2` 至 `0.3` 区间时达到峰值（约 `1.068`），图中以粗绿色向上箭头标示 **Higher accuracy**（高出全量基线约 6.8%）；
  - 当重算比例继续增加至 `1.0`（全量 Prefill）时，得分回落至基准线 `1.00`。
- **底部绿色横幅结论**：**除了提速之外，CacheBlend 甚至能够提升推理准确率**（Beyond speedup, CacheBlend can also improve inference accuracy.）。

---

### Slide 25 · 专题引入：什么是 KV Cache Compression？

![Slide 25：过渡页——什么是 KV Cache 压缩（KV Cache Compression）](/assets/slides/lec26-lmcache/slide-25.jpg)

- **页面标题**：什么是 **KV Cache 压缩**？（What is KV Cache Compression?）

---

### Slide 26 · KV Cache 压缩是打破存储与传输瓶颈的关键

![Slide 26：KV Cache 压缩在多级存储体系中同时提升存储容量与向 GPU 加载速度的示意图](/assets/slides/lec26-lmcache/slide-26.jpg)

- **页面标题**：KV Cache 压缩是关键所在（KV cache compression is the key）
- **架构图与双重收益**（复用 Slide 12 的多级存储拓扑：GPU 对接 CPU RAM、SSD/内存池与远程 S3/跨云存储，三条红色箭头表示从各级存储回载 KV Cache 至 GPU）：
  - **上方绿色结语（容量维度）**：**压缩让各级存储得以容纳更多的 KV Cache**（Compression allows more KV caches be stored）；
  - **下方绿色结语（带宽维度）**：**借助压缩，KV Cache 能够以更快的速度加载到 GPU 中**（With compression, KV cache can be loaded to GPU faster）。

---

### Slide 27 · 在线（In-line）KV Cache 压缩：像编码视频一样编码 KV Cache

![Slide 27：原始 3D KV Cache 张量经量化后依然庞大，提出放弃张量形状并以类视频编码思路进行压缩](/assets/slides/lec26-lmcache/slide-27.jpg)

- **页面标题**：在线 KV Cache 压缩（In-line KV cache compression）
- **张量压缩图示**：
  - **左侧 · 原始 KV Cache**（Original KV cache）：三维张量块，纵轴为 LLM 层数（`# of LLM layers`），横轴为 token 数量（`# of tokens`），内部包含浮点数元素（如 `0.6, 0.4, ..., 3.3, 3.6` 与 `5.2, 5.1, ..., 1.5, 1.8`）；
  - **中间箭头 · 量化**（Quantization）：转换为右侧的 **量化后张量**（Quantized，元素变为整数如 `1, 1, ..., 3, 3` 与 `5, 5, ..., 2, 2`）；
  - **右侧橙色警示气泡**：**依然是一个庞大的三维张量！（例如每 1K tokens 就包含 10 亿个元素）——在网络上传输仍然太大！！**（A big 3-D tensor! e.g., 1B elements for 1K tokens. Still too big to transfer!!）
- **核心洞见**（白底绿框）：
  - **如果目标是缩减 KV Cache 在网络链路或存储介质上的体积，我们就不再需要保留它的张量形状！**（Insight: No longer need to keep KV cache's tensor shape if the goal is to reduce its size on network link or storage）
- **技术范式**（绿色底条）：
  - **像编码视频一样对（量化后的）KV Cache 进行编码**（Encoding (quantized) KV cache like encoding videos）。
- **图示致谢**：Courtesy Yuhan Liu

---

### Slide 28 · KV Cache 压缩流水线（CacheGen 工作流）

![Slide 28：KV Cache 压缩三阶段流水线——自适应量化、统计差分变换与 GPU 并行算术编码](/assets/slides/lec26-lmcache/slide-28.jpg)

- **页面标题**：KV Cache 压缩工作流（KV cache compression workflow）
- **三阶段编码流水线图示**（从左至右依次演变）：
  1. **原始 KV Cache**（Original KV cache）$\xrightarrow{\text{自适应量化（Adaptive quantization）}}$ **量化后 KV Cache**（Quantized KV cache）
     - 上方绿色气泡说明：例如，量化对不同的层（layer）、注意力头（head）和 token 造成的影响各不相同，因此需采用分层/分头自适应位宽量化（E.g., Quantization has different impact on each layer/head/token）。
  2. **量化后 KV Cache** $\xrightarrow{\text{统计计算与变换（Statistical computation）}}$ **变换后 KV Cache**（Transformed KV cache）
     - 下方绿色气泡说明：例如，相邻 token 的 KV 数值高度相似 $\Rightarrow$ 改为对它们之间的 **差值（deltas）** 进行压缩（E.g., Neighboring tokens have similar values $\Rightarrow$ Compress their deltas instead）。
  3. **变换后 KV Cache** $\xrightarrow{\text{智能算术编码（Smart arithmetic coding）}}$ **紧凑二进制比特流**（Compact binary representation，如 `001101001110010...`）
     - 上方绿色气泡说明：**可由 GPU 高度并行化执行 $\Rightarrow$ 相较于 LLM 推理本身，编解码开销微乎其微**（Parallelizable by GPU $\Rightarrow$ little overhead compared to LLM inference）。
- **图示致谢**：Courtesy Yuhan Liu

---

### Slide 29 · KV Cache 压缩领域的研究文献全景

![Slide 29：以 ACM SIGCOMM 2024 CacheGen 为代表的 KV Cache 压缩研究进展与 11 篇代表性论文叠展](/assets/slides/lec26-lmcache/slide-29.jpg)

- **页面标题**：研究文献概览（Research literature）
- **左侧要点**：
  - 该方向已涌现大量研究论文（Many research papers in this direction）。
  - **代表案例**：发表于 **ACM SIGCOMM 2024** 的 **CacheGen**：
    - 实现 **3–10 倍** 的 KV Cache 体积压缩（3–10x compression of KV cache size）；
    - 实现 **2–8 倍** 的 KV Cache 传输加速（2–8x faster transfer of KV cache）。
  - **工程侵入性低**：对推理引擎的改动极小（Minimum changes to inference engines）。
  - **常见核心技术**：量化（Quantization）、token 剪枝/丢弃（token dropping）、比特级熵编码（bit-level coding）等。
- **右侧论文首页叠展**（自上而下清晰可见 11 篇代表性工作）：
  1. *CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving*（ACM SIGCOMM'24）
  2. *PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling*
  3. *KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction*
  4. *Fast KVzip: Efficient and Accurate LLM Inference with Gated KV Eviction*
  5. *Q-Filters: Leveraging Query-Key Geometry for Efficient Key-Value Cache Compression*
  6. *Efficient Streaming Language Models with Attention Sinks*（StreamingLLM）
  7. *SnapKV: LLM Knows What You are Looking for Before Generation*
  8. *LagKV: Lag-Relative Information of the KV Cache Tells Which Tokens Are Important*
  9. *KVCompose: Efficient Structured KV Cache Compression with Composite Tokens*
  10. *Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation for Efficient LLM Inference*
  11. *ChunkKV: Semantic-Preserving KV Cache Compression for Efficient Long-Context Inference*

---

## 三、为什么需要 LMCache？解耦架构、生态与基准评测（Slide 30–41）

### Slide 30 · 章节过渡：为什么选择 LMCache？

![Slide 30：议程页高亮第 3 部分——Why LMCache](/assets/slides/lec26-lmcache/slide-30.jpg)

- **当前聚焦议题**（其余三项灰显，第 3 项高亮）：
  - **3. 为什么需要 LMCache？**（Why LMCache?）

---

### Slide 31 · LMCache 的使命：将学术前沿带入生产环境

![Slide 31：LMCache 跨越存储管理与高级优化之间的鸿沟，将学术研究带入生产系统](/assets/slides/lec26-lmcache/slide-31.jpg)

- **页面标题**：大量前沿研究构想尚未产品化（Many research ideas, yet to be productized）
- **视觉叠加解析**：
  - 背景淡化呈现 Slide 16 中的 KV Cache 性能演进光谱（左侧为存储与管理，右侧为压缩、融合、语义复用、跨模型复用等高级优化，中间以「工业界与多数开源软件尚未抵达此处」的虚线相隔）；
  - 正中央以超大号粗体横贯整个演进轴：**LMCache 将学术研究带入生产环境**（LMCache brings research to production）。

---

### Slide 32 · 痛点剖析：为何不能把 KV Cache 逻辑塞进推理引擎进程内？

![Slide 32：现有 KV Cache 库内嵌于 vLLM 或 SGL 进程内部导致的性能开销、难以修改与接口受限三大痛点](/assets/slides/lec26-lmcache/slide-32.jpg)

- **页面标题**：人们希望围绕 KV Cache 做更多事情（People want to do more things about KV cache）
- **左侧架构现状**：
  - **所有现有的 KV Cache 库**（All Existing KV cache libraries）均以 **代码库（library）的形式运行在推理引擎进程内部**（Running within the inference engine as a library）。
  - 图示为两个独立的 `vLLM/SGL process` 进程，各自内部嵌套一个 `KV Library` 模块；下方来自 **学术研究构想**（Research ideas）、**存储厂商**（Storage vendors）与 **推理编排器**（Inference orchestrators）的需求箭头不得不直接冲击各自孤立的推理引擎进程。
- **右侧三大痛点**（配以苦恼表情图示）：
  - **然而，在推理引擎进程内部做这些事情非常痛苦**（However, it's painful to do it within inference engine process）：
    1. **KV Cache 操作会给推理主路径引入额外开销**（KV Cache operations incurs overhead in inference）；
    2. **在线推理引擎代码极难魔改与二次开发**（Serving engine is very difficult to hack）；
    3. **推理引擎对外暴露的 KV Cache 操作接口极其有限**（Interface for KV cache operations is so limited）。

---

### Slide 33 · LMCache 的架构范式转换：将 KV Cache 与推理引擎解耦

![Slide 33：架构对比图——从进程内嵌 KV 库演进为 LMCache 独立多进程 KV Cache 管理服务](/assets/slides/lec26-lmcache/slide-33.jpg)

- **页面标题**：LMCache 将 **KV Cache** 从 **推理引擎** 中分离（LMCache separates KV cache from inference）
- **左右架构对比图示**：
  - **左侧 · 传统模式**（All Existing KV cache libraries）：作为内嵌库运行在每个 `vLLM/SGL process` 内部，研究构想、存储厂商与编排器均需直接耦合推理引擎。
  - **右侧 · LMCache 模式**（Running as a separated KV cache management service）：作为 **独立的 KV Cache 管理服务** 运行，底部是一个统一跨实例的 **`LMCache MP Process`**（多进程共享服务），上方多个 `vLLM/SGL process` 仅作为无状态/轻状态计算引擎接入该服务；所有 **学术研究构想**、**存储厂商** 与 **推理编排器** 均直接对接 `LMCache MP Process`，实现彻底解耦。

---

### Slide 34 · LMCache：事实上的开源 KV Cache 标准库与产业生态

![Slide 34：LMCache 生态全景图，覆盖主流存储厂商、GPU 厂商、推理引擎、编排器与推理云服务商](/assets/slides/lec26-lmcache/slide-34.jpg)

- **页面标题**：LMCache：事实上的开源 KV Cache 标准库（LMCache: De-facto OSS KV cache library）
- **生态版图图示**（`LMCache` 居中，四周环绕五大产业阵营）：
  - **存储厂商**（Storage vendors）：SAMSUNG、DELL、DDN、Redis、WEKA、IBM Storage、Valkey 等；
  - **GPU / 芯片厂商**（GPU vendors）：NVIDIA、AMD、Ascend（华为昇腾）；
  - **主流推理引擎**（Mainstream inference engines）：vLLM、SGL（SGLang）、TensorRT（TensorRT-LLM）；
  - **主流推理编排器**（Mainstream orchestrators）：llm-d、NVIDIA Dynamo（原页拼写为 `Dynaom`）、vLLM Production Stack、KServe；
  - **推理云与模型服务商**（Inference providers）：Google Cloud、AWS、BentoML、CoreWeave、Cohere 等。
- **底部总结**：**已被所有主流推理引擎与编排器采用，并获得越来越多商业厂商（芯片与存储领域）的接入支持**（Used by all mainstream engines and orchestrators, and growing number of commercial vendors (chips & storage)）。

---

### Slide 35 · 多元化的开源社区贡献者

![Slide 35：2026 年 1 月至 2 月参与 LMCache 开源贡献的 16 家全球科技机构标识矩阵](/assets/slides/lec26-lmcache/slide-35.jpg)

- **页面标题**：背后拥有多元化的开源贡献者（Backed by diverse open-source contributors）
- **贡献机构列表**（按 4×4 标识矩阵展示）：
  - 第一行：**Tencent**（腾讯）、**AWS**、**SAMSUNG**（三星）、**IBM**
  - 第二行：**WEKA**、**NVIDIA**、**AMD**、**Intel**
  - 第三行：**NETFLIX**、**WorldFlow AI**、**XCENA**、**Valkey**
  - 第四行：**MOREH**、**Novita**、**Mooncake**、**DaoCloud**
- **底部注释**：仅列出了 **2026 年 1 月至 2 月期间** 贡献过代码的组织机构（Only organizations who contributed between Jan–Feb 2026 are listed）。

---

### Slide 36 · 架构优势实战：零拷贝 CPU 内存共享

![Slide 36：对比远程池中转（2 次额外拷贝）、跨进程本地拷贝（1 次额外拷贝）与 LMCache MP 共享 CPU 池（0 次额外拷贝）](/assets/slides/lec26-lmcache/slide-36.jpg)

- **页面标题**：零拷贝 CPU 共享（Zero-copy CPU sharing）
- **三种跨实例 KV Cache 共享路径对比**（以两个同机 vLLM 实例 `GPU A` 向 `GPU B` 传递 KV Cache 为例）：
  1. **左列 · 经由远程 KV 池中转（2 次额外拷贝）**：
     - 架构：两个 vLLM 进程各自维护独立的 `LMCache CPU` 缓冲区，底部共用一个 `Remote KV pool`。
     - 数据路径：`GPU A` $\rightarrow$ `Local CPU A` $\rightarrow$ `Remote pool` $\rightarrow$ `Local CPU B` $\rightarrow$ `GPU B`。
     - 代价：**2 次额外内存拷贝**（2 Extra copies）。
  2. **中列 · 跨进程点对点 CPU 拷贝（1 次额外拷贝）**：
     - 架构：进程 A 的 `LMCache CPU` 直接向进程 B 的 `LMCache CPU` 复制数据。
     - 数据路径：`GPU A` $\rightarrow$ `Local CPU A` $\rightarrow$ `Local CPU B` $\rightarrow$ `GPU B`。
     - 代价：**1 次额外内存拷贝**（1 Extra copies）。
  3. **右列 · LMCache MP 独立共享 CPU 池（0 次额外拷贝）**：
     - 架构：两个 vLLM 进程共享同一个独立的 **`LMCache MP CPU Pool`**（多进程统一内存池）。
     - 数据路径：`GPU A` $\rightarrow$ `LMCache CPU` $\rightarrow$ `GPU B`。
     - 收益：**0 次额外拷贝**（0 Extra copies），显著减少 CPU 内存带宽占用与端到端传输延迟。
- **图示致谢**：Courtesy Yihua Cheng

---

### Slide 37 · 性能基准测试：DP-EP 分布式 MoE 推理服务

![Slide 37：Qwen3-235B 模型在 4 卡 MI300 节点 DP=4 EP=4 配置下 LMCache 与进程内卸载的 TTFT 与解码速度对比表](/assets/slides/lec26-lmcache/slide-37.jpg)

- **页面标题**：基准测试：DP-EP 推理服务（Benchmark: DP-EP serving）
- **性能对比数据表**：

| 指标（Metric） | 统计量（Statistic） | LMCache | 进程内卸载（In-Process Offload） |
| :--- | :--- | :--- | :--- |
| **TTFT (s)** | 均值（Mean） | **0.33**（提升 **2.4 倍**） | 0.80 |
| **TTFT (s)** | p99 | **0.52** | 1.58 |
| **解码速度（Decoding Speed）** | 均值（Mean） | **14.93 Tok/s**（提升 **2.27 倍**） | 6.56 Tok/s |
| **解码速度（Decoding Speed）** | p99 | **17.4 Tok/s** | 12.6 Tok/s |

- **测试配置**：
  - **模型**（Model）：`Qwen3-235B-A22B-Instruct-2507-FP8`；
  - **负载**（Workload）：380 名并发用户的多轮对话场景，每位用户约占 `~0.4 GB` KV Cache；
  - **部署配置**（Setup）：数据并行 `DP = 4`、专家并行 `EP = 4`，运行于单台 `4x MI300` 节点。
- **数据致谢**：Courtesy Shaoting Feng

---

### Slide 38 · 性能基准测试：CPU + 磁盘分级卸载

![Slide 38：Llama-3.1-70B 模型在单卡 MI300X 上开启磁盘卸载时 LMCache 与进程内 CPU 卸载的性能对比表](/assets/slides/lec26-lmcache/slide-38.jpg)

- **页面标题**：基准测试：CPU + 磁盘卸载（Benchmark: CPU+Disk offloading）
- **性能对比数据表**：

| 指标（Metric） | 统计量（Statistic） | LMCache | 进程内 CPU 卸载（In-Process CPU Offload） |
| :--- | :--- | :--- | :--- |
| **TTFT (s)** | 均值（Mean） | **0.15**（提升 **10.8 倍**） | 1.63 |
| **TTFT (s)** | p99 | **0.24** | 1.85 |
| **解码速度（Decoding Speed）** | 均值（Mean） | **25.59 Tok/s**（提升 **2.19 倍**） | 11.64 Tok/s |
| **解码速度（Decoding Speed）** | p99 | **26.82 Tok/s** | 21.26 Tok/s |

- **测试配置**：
  - **模型**（Model）：`meta-llama/Llama-3.1-70B-Instruct`；
  - **负载**（Workload）：19 名用户的多轮对话场景，每位用户约占 `~1.6 GB` KV Cache；
  - **部署配置**（Setup）：LMCache 开启磁盘卸载（disk offloading），运行于单张 `1x MI300X` GPU。
- **数据致谢**：Courtesy Shaoting Feng

---

### Slide 39 · LMCache 现状总结与未来呼吁

![Slide 39：LMCache 的四大核心优势总结与下一步呼吁更多开放协作](/assets/slides/lec26-lmcache/slide-39.jpg)

- **页面标题**：LMCache 已成为事实上的 KV Cache 标准库（LMCache is the de-facto KV cache library）
- **当前四大特征**：
  - 卓越的性能表现（Good performance）
  - 充满活力的开源社区（Vibrant community）
  - 广泛的行业采用（Wide adoption）
  - 极快的迭代演进速度（Moving fast）
- **下一步走向**（What's next?）：
  - **呼吁更广泛的产学研协作**（Call for more collaboration）。

---

### Slide 40 · 面向学术研究扩展接口：LMCache 插件化架构全景

![Slide 40：LMCache 模块化插件架构图，清晰标注数据面张量流、控制面消息流以及研究人员可定制的钩子与逻辑插件](/assets/slides/lec26-lmcache/slide-40.jpg)

- **页面标题**：为学术研究扩展接口（Expanding interface for research）
- **图例说明**：
  - 实线双向箭头（$\longleftrightarrow$）：**KV Cache 张量数据流**（KV cache tensors）；
  - 虚线双向箭头（$\dashleftarrow\dashrightarrow$）：**控制与配置消息流**（Control/config messages）。
- **分层插件架构详细拆解**：
  - **顶层 · 推理引擎集群**：多个配备 GPU 的 **Inference engine**，底部带有与 LMCache 对接的绿色适配层。
  - **核心中枢 · LMCache 服务层**：内置对 **CPU、SSD、RDMA** 的底层存储与传输管理，并暴露 `Get/Put KV cache` 标准化接口。左侧绿色气泡标注：**研究人员可以直接在 LMCache 中编写钩子**（Researchers can write the hooks in LMCache）。
  - **数据面插件**（橙色模块，接入 KV Cache 张量通路）：
    - **上行/下行在线压缩插件**（Compression plugins，支持 GPU 加速）：分别位于推理引擎与 LMCache 之间、LMCache 与底层存储之间；
    - **KV Cache 优化插件**（KV cache optimization plugins，涵盖 blending 融合、translation 跨模型转换、training 训练等）：内部嵌入基于 `vLLM/SGL/HF` 的 GPU **转换引擎**（Transformation engine），与 LMCache 双向交换张量；
    - **离线压缩插件**（Offline compression plugins，支持 GPU 加速）：直接对接远程存储执行离线压缩转换；
    - **存储后端插件**（Storage plugins，例如 NVIDIA **NIXL**）：衔接底层的 **远程存储**（Remote Storage）。
  - **控制面与逻辑插件**（右侧橙色模块，通过虚线接入控制/配置通路；右侧橙色气泡标注：**研究人员可以自定义核心调度逻辑**，Researchers can write the logic）：
    - **自定义注意力后端**（Custom attention backend）：直接下发至推理引擎；
    - **可观测性插件**（Observability plugins）：采集推理引擎与 LMCache 的运行时状态与指标；
    - **编排逻辑插件**（Orchestration logic plugins）：支持定制淘汰策略（eviction policy）、语义匹配（semantic matching）等高级调度算法。

---

### Slide 41 · LMCache 的生态枢纽愿景

![Slide 41：LMCache 汇聚学术界技术、工业界缓存规模与新构想，并向下赋能推理引擎、推理 SaaS 与存储伙伴](/assets/slides/lec26-lmcache/slide-41.jpg)

- **页面标题与生态流向图**：
  - **上方三大源头输入**（绿色箭头汇入中央的 **LMCache**）：
    1. 来自学术界的 KV Cache 前沿技术（KV cache techniques from academia）；
    2. 工业界日益增长的 KV Cache 存储规模（More KV cache stored by the industry）；
    3. 你的下一个创新构想！（Your next idea!）
  - **下方三大落地赋能出口**（绿色箭头由 **LMCache** 向外输出）：
    1. **主流推理引擎**（Inference engines：vLLM、SGLang、TensorRT）；
    2. **推理 SaaS 服务**（TensorMesh Inference SaaS）；
    3. **存储生态伙伴**（Storage partners）。

---

## 四、系统演进与行业反思（Lessons）（Slide 42–51）

### Slide 42 · 章节过渡：经验与反思（Lessons??）

![Slide 42：议程页高亮第 4 部分——Lessons](/assets/slides/lec26-lmcache/slide-42.jpg)

- **当前聚焦议题**（前三项灰显，第 4 项橙色高亮）：
  - **4. 经验与反思？**（Lessons??）

---

### Slide 43 · 新的分层架构正在浮现：2023 至 2025 的亲历演进史

![Slide 43：从 2023 年 1 月至 2025 年 1 月团队推动 KV Cache 外部存储、LMCache 与 vLLM Production Stack 的时间轴](/assets/slides/lec26-lmcache/slide-43.jpg)

- **页面标题**：一种新的分层架构正在缓慢浮现（A new layered architecture is slowly emerging）
- **演进时间轴详述**：
  - **2023 年 1 月**（Jan 2023）：团队开始研究 KV Cache 压缩与存储优化（We started optimizing KV cache compression and storage）。
  - **2024 年初**（Early 2024）：然而当时 KV Cache 仍极少被保存到 GPU 显存之外——至少工业界几乎没有人这么做。
    - 现场引用 UC Berkeley 教授 Ion Stoica 于 2024 年 2 月的质疑：「**GPU 显存难道还不够存储所有活跃的 KV Cache 吗？**」（*"Isn't GPU RAM enough to store all active KV caches?" – Ion Stoica, Feb 2024*）。
  - **2024 年 4 月**（April 2024）：团队发布了 **LMCache**，用于实现 KV Cache 与 vLLM 之间的高效换入换出：
    - 这是 **首个开源 KV Cache 库**（1st open-source KV cache library）；
    - 起初发布它的唯一目的，仅仅是让工业界能够试用团队的学术研究成果（At first, only to enable the industry to try our research）。
  - **2024 年底**（Late 2024）：当时业界仍缺乏在生产规模下部署 vLLM 及 KV Cache 存储的标准方案——**Ray 和原生 Kubernetes 都不太适配**（Ray and Kubernetes were ill-fit）。
  - **2025 年 1 月**（Jan 2025）：团队发布了 **vLLM Production Stack**，用于在生产环境中弹性扩展推理服务：
    - 这是 **首个基于 K8s 的开源推理编排器**（1st open-source K8S-based inference orchestrator）；
    - 初衷是为了帮助工业界真正用起 LMCache（To enable the industry to use LMCache）；
    - 如今已被 **Red Hat 的 llm-d** 与 **NVIDIA 的 Dynamo** 工程师共同用作性能基准参考（Used as a performance reference by both llm-d (Red Hat) and Dynamo (NVIDIA) engineers）。

---

### Slide 44 · 2026 LLM 推理软件栈 vs. 经典计算机体系结构

![Slide 44：四列架构对照图，展示 2023 单体式推理如何演进为 2026 分层推理栈并精确对应经典计算机的分层抽象](/assets/slides/lec26-lmcache/slide-44.jpg)

- **页面标题**：一种新的分层架构正在缓慢浮现（A new layered architecture is slowly emerging）
- **演化对比**：
  - **最左侧 · 2023 年的 LLM 推理**（LLM inference @ 2023）：扁平的单层结构——用户直接调用 `HuggingFace Transformer`。
  - **2026 年 LLM 推理栈 vs. 经典计算机体系结构 vs. 分层抽象原理**（自顶向下逐层精确映射）：

| 2026 LLM 推理栈（LLM inference stack @ 2026） | 经典计算机（Classic computer） | 分层与抽象角色（Layering & abstraction） |
| :--- | :--- | :--- |
| **Agent + LLM** | 用户态程序（User-space program） | **高层程序**：表达用户意图（High-level program / user intent） |
| $\downarrow$ **OpenAI API** | $\downarrow$ 系统调用（System calls） | **接口层**：中间表示边界（Interface / IR boundary） |
| **推理编排器**（Inference orchestrator） | 进程调度（Process scheduling） | **调度器**：资源仲裁（Scheduler / Resource arbitration） |
| $\downarrow$ **AI 原生数据存储（LMCache）** | $\downarrow$ 文件系统（File system） | **数据存储**：状态与内存管理（Data store / State, memory） |
| $\downarrow$ **Tokens, KV cache, LLM** | $\downarrow$ 指令集（Instruction set, x86） | **细腰抽象层**（Narrow waist） |
| **推理引擎（vLLM, SGL）** | 处理器（Processors） | **底层处理器**：执行底座（Low-level processor / Execution substrate） |

- **最右侧双向纵轴权衡**：
  - 越往 **上层**，系统 **表达力越强但执行越慢**（Expressive but slow）；
  - 越往 **下层**，系统 **高度专用化但执行极快**（Specialized but fast）。

---

### Slide 45 · OpenAI API 是事实上的「IP 层」

![Slide 45：分析 OpenAI API 成为应用与推理后端之间事实标准接口的产业格局及其信息屏蔽效应](/assets/slides/lec26-lmcache/slide-45.jpg)

- **页面标题**：OpenAI API 是事实上的「IP 层」（OpenAI API is the de-facto "IP layer"）
- **核心产业观察**：
  - **全栈垂直整合者极少**：只有极少数巨头同时掌控用户应用与推理后端（Only a few companies control both user application and inference backend）。
  - **绝大多数企业只居其一**：大多数公司要么只提供用户侧应用，要么只提供推理后端服务（Most companies provide either user application or inference backend）。
  - **OpenAI API 成为事实标准接口**（OpenAI API is the de-facto standard interface between app and backend）：
    - 所有面向公众的应用均通过 OpenAI API 调用推理后端；
    - 所有主流推理后端都兼容支持它（GPT、Claude、Gemini、Fireworks、Together 等）。
  - **严峻的信息黑盒效应**：除了纯粹的输入/输出 token 序列外，**后端看不到任何用户级或应用级语义信息**（No user/app-level info is visible, other than input/output tokens）：
    - 例如：后端无法事先知晓哪段输入是从历史中复用的、哪段输出未来绝不会被再次引用等（e.g., which input is reused from the past, which output will never be used again, ...）。

---

### Slide 46 · OpenAI API 会沦为下一个僵化的 IPv4 吗？

![Slide 46：将 OpenAI API 僵化类比于 IPv4 向 IPv6 迁移的困境，分析破局的三种可能路径](/assets/slides/lec26-lmcache/slide-46.jpg)

- **页面标题**：OpenAI API 可能会成为新的 IPv4？（OpenAI API might become the new IPv4?）
- **接口僵化（Ossification）现状**：
  - OpenAI API 已经高度僵化，未来可能极难改动（OpenAI API is so ossified that it may be too difficult to change）。
  - 应用开发者希望能够毫无阻力地在不同推理服务商之间随时切换（App developers want to easily switch between inference providers）。
  - **真实前车之鉴**：Anthropic 曾尝试引入用户自定义缓存生存时间（user-defined cache TTL），但在推行一年后不得不回滚取消（Anthropic tried to add user-defined cache TTL but rolled back after a year）。
- **历史类比**：
  - **就像互联网的 IPv4 一样**——从 IPv4 向 IPv6 迁移步履维艰；
  - 人们曾对 IP 层本身的协议创新寄予厚望，但最终未能大规模落地（Innovations at the IP layer were highly anticipated but ultimately didn't happen at scale）。
- **改变这一僵局的三种可能场景**（This could change in three scenarios）：
  1. 每一个推理后端都共同支持新接口（Every inference backend supports the new interface）；
  2. 所有上层应用都找到了强烈的内在动机，自发推动接口变革（All applications find a strong reason to change by themselves）；
  3. 架构的「细腰层」（narrow waist）设法向栈的更高层移动——例如所有应用都统一构建在类似 `OpenClaw` 这样的高层框架之上（The narrow waist somehow moves up the stack, e.g., all applications were based on OpenClaw）。
- **警示结语**：
  - 否则，接口僵化将在未来数年内严重束缚技术创新（Otherwise, it could severely limit innovation in the coming years）；
  - 大量优秀的学术研究构想，仅仅因为跨不过这道 API 边界，就永远无法获得工业界采纳（Many research ideas will not see adoption simply because of this）。

---

### Slide 47 · ML 与系统的深层融合正在涌现

![Slide 47：传统 MLSys 的两大铁律——排斥有损优化与避免绑定单一模型架构——在 LLM 时代均已被打破](/assets/slides/lec26-lmcache/slide-47.jpg)

- **页面标题**：机器学习与系统的融合正在浮现（An emergent synthesis of ML and system）
- **传统 MLSys 的两大旧假设**：大多数传统「MLSys」系统只是忠实地执行 ML 算法既定的计算步骤（Most traditional "MLSys" faithfully perform the steps set by ML algorithms），其背后隐含两条假设：
  - **假设 #1**：通常排斥 **有损优化**，即任何会改变模型输出结果的优化都不被鼓励（lossy optimizations — those that change ML output — were generally discouraged）；
  - **假设 #2**：ML 模型架构迭代太快——针对某一种特定 ML 模型做深度特化不是好主意（ML changed fast — being specialized for one ML model was not a good idea）。
- **LLM 时代，这两条假设都已发生根本逆转**（Both have changed with LLMs）：
  - **对输出微变的容忍度提升**：工业界正在习惯 LLM 输出的细微变化——毕竟即便问同一个问题，ChatGPT 每次给出的回答本来就不完全相同（Industry is getting used to minor changes in LLM's output; ChatGPT gives different answers to the same question anyway）。
  - **Transformer 与注意力机制正在成为新的「MapReduce」**：尽管各类架构微创新仍在持续涌现，但大体都稳定在同一个核心范式框架之内（Transformer and attention mechanism are becoming the new "MapReduce"; many innovations are still happening but largely in the same framework）。

---

### Slide 48 · 对学术研究与系统方向学生的启示

![Slide 48：ML 与系统协同释放大量有损压缩与语义复用等新课题，并建议系统方向学生深入掌握主流模型架构](/assets/slides/lec26-lmcache/slide-48.jpg)

- **页面标题**：对学术研究的启示（Implications to research）
- **跨界创新空间大爆发**：
  - 大量将机器学习与底层系统深度结合的新想法被彻底释放（A LOT of new ideas are unleashed that combine ML and systems）；
  - 典型方向包括：**KV Cache 有损压缩**（Lossy compression of KV cache）、**历史生成结果的语义复用**（semantic reuse of previously generated results）、**模型路由**（model routing）等。
- **工业界态度趋于开放，但需注意适用边界**：
  - 工业界对这类融合思想的接受度越来越高（The industry is more amenable to these ideas）；
  - **前提与边界**（caveats）：不适用于强事实性查询或对输出格式高度敏感的查询（not for factual queries or format-sensitive queries）；
  - **反方观点思考**（Counter argument）：也有人质疑，当下一代 LLM 变得更加强大时，这些优化是否会全部失去意义（none of these would matter when new LLMs get more powerful）。
- **给系统方向学生的务实建议**：
  - **对 LLM 基础设施感兴趣的系统方向学生，应当至少深入透彻地掌握一种主流 ML 模型架构**（System students interested in LLM infra should know deeply about at least one popular ML model architecture.）。

---

### Slide 49 · 「开源游戏」正在改变（上）：开源权重模型与地缘格局

![Slide 49：探讨 AI 基础设施所依赖的开源模型能否追上闭源模型，正反两方面论据对比](/assets/slides/lec26-lmcache/slide-49.jpg)

- **页面标题**：「开源游戏」正在发生改变（The "open-source game" is changing）
- **背景依赖**：AI 基础设施领域的大量工作高度依赖于开源/开放权重模型（Much work in AI infra relies on open-source/weight models）。
- **核心之问**：*开源模型有朝一日能追上闭源模型吗？*（*Will open models ever catch-up close ones?*）
- **为何能追上 / 乐观理由**（Why not?）：
  - 相当优秀的开放权重模型及其绝大多数训练配方（recipe）已经进入公共领域（Decent open-weight models and most of their recipe are already in public domain）；
  - **主权 AI**（Sovereign AI）服务商更有可能偏好开源生态，而非商业闭源体系（Sovereign AI providers will likely prefer open-source ecosystems over commercial ones）。
- **为何可能受阻 / 担忧理由**（Why?）：
  - 多家曾经的开源模型厂商开始撤回或收紧其开源策略（Multiple open-source model providers start to revert their open-source policies）；
  - 全球地缘政治正日益转向技术孤立主义（Global geopolitics start to embrace technology isolationism）。

---

### Slide 50 · 「开源游戏」正在改变（下）：AI 编程对开源商业模式的冲击

![Slide 50：分析过去十年开源创业的两大基石假设如何在 AI 编程（Vibe Coding）浪潮下面临失效风险](/assets/slides/lec26-lmcache/slide-50.jpg)

- **页面标题**：「开源游戏」正在发生改变（The "open-source game" is changing）
- **过去十年的开源商业化范式**：过去十年间，许多创业公司都是从成功的开源项目起步的（For a decade, many start-ups started as successful open-source projects），其背后依赖两大核心假设：
  - **假设 #1**：复刻一个大型项目的完整功能非常困难，因此模仿者/抄袭者寥寥无几（Replicating functionality of a large project is hard, so copycats are rare）；
  - **假设 #2**：企业自研比直接采购更昂贵，因此公司愿意为商业版付费（Building is more expensive than buying, so companies are willing to pay）。
- **为什么「开源」可能不再是一种有效的商业模式？**（Why "open source" might not be a valid business model anymore?）
  - **AI 编程让功能复刻变得极其容易**（AI coding makes replicating functionality very easy）：
    - 例如：有人甚至可以在完全不了解底层细节的情况下，直接用 AI「氛围编程」（vibe code）写出一套 C 语言版本的 LMCache（E.g., someone can vibe code a C-version of LMCache without even knowing it.）。
  - **计算机专业毕业生供给过剩**：大量 CS 毕业生需要通过深度定制开源项目来证明自身价值——而他们所依赖的同样是 AI 编程工具（Too many CS graduates, and they need to justify their values by customizing open-source projects, again by AI coding）。

---

### Slide 51 · 全篇启示总结（Lessons）

![Slide 51：全篇三大核心启示总结——分层架构浮现、ML 与系统融合、开源拐点](/assets/slides/lec26-lmcache/slide-51.jpg)

- **页面标题**：经验与启示（Lessons）
- **三大核心洞察**：
  - **一种新的分层架构正在浮现**（A new layered architecture is emerging）
  - **机器学习与底层系统迎来全新融合**（A new synthesis of ML and systems）
  - **「开源」生态与商业模式正处于历史拐点**（An inflection point for "open-source"）
