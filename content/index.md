卡内基梅隆大学语言技术研究所（CMU LTI / Li Lab）开设的 **CMU 11-868: Large Language Model Systems（Fall 2026）** 系统性地讲授大语言模型（LLM）从底层硬件算子到集群级训练与推理服务的全栈工程体系。课程贯穿 CUDA 核函数编程、自动微分框架（MiniTorch）、Transformer 架构与解码、JAX/XLA/TPU 编译栈、多维分布式并行（DDP、流水线、张量并行、MoE、ZeRO）、量化压缩与参数高效微调（PEFT），以及以 FlashAttention、PagedAttention、SGLang、LMCache、PD 分离与异构硬件部署为核心的生产级推理系统。

- **官方课程主页**：[CMU 11-868 Fall 2026](https://llmsystem.github.io/llmsystem2026fall/)（[Logistics](https://llmsystem.github.io/llmsystem2026fall/docs/Logistics) · [Syllabus](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus) · [Projects](https://llmsystem.github.io/llmsystem2026fall/docs/Projects) · [FAQ](https://llmsystem.github.io/llmsystem2026fall/docs/FAQ)）
- **官方作业平台**：[CMU 11868 LLM Systems Assignments](https://llmsystem.github.io/llmsystemhomework/)
- **本站点覆盖范围**：完整精译并梳理全课程 **27 讲核心讲义** 与 **7 项系统实践作业**，所有章节均支持在页面右上角切换「讲义精译版」与「交互精学版」。

## 课程模块与 27 讲目录

### 一、基础架构、GPU 编程与框架（L01–L07）

| 编号 | 讲义章节 | 核心工程主题 |
| :--- | :--- | :--- |
| L01 | [Lecture 01：大语言模型系统导论（Introduction to LLM）](lec01-intro/) | LLM 演进脉络、算力/显存瓶颈与全栈系统架构全景 |
| L02 | [Lecture 02：GPU 编程基础（GPU Programming Basics）](lec02-gpu-programming/) | CUDA 线程层次、SIMT 执行模型、全局内存访问与基础核函数 |
| L03 | [Lecture 03：GPU 性能加速（GPU Acceleration）](lec03-gpu-acceleration/) | Shared Memory 分块、并行归约、Warp 同步、合并访存与计算访存比优化 |
| L04 | [Lecture 04：深度学习框架与自动微分（DL Frameworks & Autodiff）](lec04-dlframework/) | 计算图抽象、前向/反向自动微分、Tensor 步长视图与 MiniTorch 设计 |
| L05 | [Lecture 05：大语言模型架构与预训练（LLM Architecture）](lec05-llm-architecture/) | Transformer 结构演进、位置编码、GQA/MLA、归一化与预训练目标 |
| L06 | [Lecture 06：分词与嵌入系统（Tokenization & Embedding）](lec06-tokenization/) | BPE、SentencePiece、Unigram、VOLT 与大词表嵌入层计算开销 |
| L07 | [Lecture 07：自回归生成与投机解码（Decoding & Speculative）](lec07-decoding/) | 采样策略、Beam Search、KV Cache 与投机解码无损验证算法 |

### 二、硬件加速、JAX/TPU 与分布式训练（L08–L15）

| 编号 | 讲义章节 | 核心工程主题 |
| :--- | :--- | :--- |
| L08 | [Lecture 08：GPU 上的 Transformer 加速（LightSeq / LightSeq2）](lec08-transformer-acc/) | 算子融合、动态显存复用、FP16 混合精度与训练/推理核函数优化 |
| L10 | [Lecture 10：JAX、XLA 编译栈与 TPU 架构](lec10-jax-xla-tpu/) | 函数式变换 `jit`/`vmap`/`pmap`、XLA HLO 融合、脉动阵列与 SPMD 分片 |
| L11 | [Lecture 11：Pallas 内核编程与 Splash Attention](lec11-pallas-splash-attention/) | TPU VMEM/DMA 异步流水线、Mosaic 编译器与块稀疏注意力内核 |
| L12 | [Lecture 12：分布式数据并行训练（Distributed Data Parallel）](lec12-data-parallel/) | 集合通信原语、Ring/Tree AllReduce、梯度分桶与通信计算重叠 |
| L13 | [Lecture 13：模型并行训练（GPipe & Megatron-LM）](lec13-model-parallel/) | 张量并行切分与通信量分析、微批次流水线气泡建模与 1F1B 调度 |
| L14 | [Lecture 14：混合专家模型系统（Systems for MoE）](lec14-moe/) | GShard、Switch Transformer、DeepSpeed-MoE、DeepSeek-MoE 与 All-to-All 路由 |
| L15 | [Lecture 15：分布式训练显存优化（DeepSpeed ZeRO）](lec15-zero/) | 训练显存账本、ZeRO Stage 1/2/3、Offload、激活重计算与通信开销分析 |

### 三、量化压缩、高效微调与注意力内核（L16–L19）

| 编号 | 讲义章节 | 核心工程主题 |
| :--- | :--- | :--- |
| L16 | [Lecture 16：模型量化基础（Model Quantization I）](lec16-quantization1/) | 仿射/对称量化、PTQ/QAT、AdaQuant 与 LLM.int8() 离群通道分解 |
| L17 | [Lecture 17：模型量化进阶（Model Quantization II · GPTQ）](lec17-quantization2/) | 二阶海森矩阵误差补偿、OBQ/GPTQ 逐块量化与权重量化推理加速 |
| L18 | [Lecture 18：大模型高效微调（LoRA / QLoRA / PEFT）](lec18-peft/) | 低秩适配原理、NF4 双重量化、Paged Optimizers 与多租户 LoRA 服务 |
| L19 | [Lecture 19：现代硬件注意力优化（FlashAttention 1–4）](lec19-flashattention/) | IO 感知分块、Online Softmax、反向重计算、Hopper WGMMA/TMA 与 Blackwell 演进 |

### 四、大规模推理、KV Cache 与异构服务（L20–L30）

| 编号 | 讲义章节 | 核心工程主题 |
| :--- | :--- | :--- |
| L20 | [Lecture 20：LLM 推理服务与 PagedAttention（vLLM / ORCA）](lec20-pagedattention/) | Continuous Batching、虚拟显存分页 KV Cache、写时复制与吞吐优化 |
| L21 | [Lecture 21：SGLang 结构化生成与高效推理](lec21-sglang-serving/) | RadixAttention 前缀树缓存、有限状态机压缩解码与前端运行时协同 |
| L22 | [Lecture 22：TPU 上的 LLM 推理优化（上）](lec22-tpu-inference1/) | Prefill/Decode Roofline、TPU 显存带宽与张量分片推理性能建模 |
| L23 | [Lecture 23：TPU 上的 LLM 推理优化（下）](lec23-tpu-inference2/) | 大规模 TPU 集群批处理调度、量化推理与生产级延迟/吞吐调优实践 |
| L24 | [Lecture 24：Prefill-Decode 分离推理架构](lec24-disaggregated-pd/) | Prefill 与 Decode 干扰分析、异构并行配比与跨节点 KV Cache 传输 |
| L26 | [Lecture 26：面向 LLM 服务的高效 KV 缓存（LMCache）](lec26-lmcache/) | CacheGen 压缩传输、CacheBlend 非前缀复用与多级 KV Cache 存储层 |
| L28 | [Lecture 28：异构硬件上的 LLM 服务（Mooncake & KTransformers）](lec28-mooncake-ktransformers/) | 以 KV Cache 为中心的分离式架构、CPU/GPU 异构 MoE 卸载与高性价比部署 |
| L29 | [Lecture 29：DistServe：Goodput 驱动的 PD 分离系统](lec29-distserve-hao-zhang/) | TTFT/TPOT 双 SLO 约束建模、并行策略解耦与集群放置优化 |
| L30 | [Lecture 30：LLM 应用栈与生产级模型服务（Triton / LightLLM）](lec30-app-stack-serving/) | TokenAttention、异步流式服务栈、路由网关与端到端系统工程 |

## 完整教学大纲与参考文献（Fall 2026 Syllabus）

下表完整保留官方 [Syllabus](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus) 全部周次、课程主题、习题课（Recitation）、原始幻灯片、推荐论文及作业/项目截止节点。

### 常规周次安排（Week 1–Week 15）

| 周次 | 日期 | 主题与讲义 | 推荐阅读与参考资料 | 作业 / 项目节点 |
| :--- | :--- | :--- | :--- | :--- |
| Week 1 | 8/24 | [L01：大语言模型导论（Introduction to LLM）](lec01-intro/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-01-intro.pdf) | — | — |
| | 8/26 | [L02：GPU 编程基础 1（GPU Programming Basics 1）](lec02-gpu-programming/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-02-gpu-programming.pdf) | [Programming Massively Parallel Processors, 4th Ed](https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/?sso_link=yes&sso_link_from=cmu-edu) 第 2、3、4 章 | — |
| | 8/28 | Recitation 1：PSC 集群使用规范、基础 CUDA 演示、HW1 · [演示文稿](https://docs.google.com/presentation/d/1v5IT8XZeWZ4FIlQzRLmEfcZv-kmfAyBIFyqYJkR5Lk8/edit?usp=sharing) | — | — |
| Week 2 | 8/31 | [L03：GPU 性能加速（GPU Acceleration）](lec03-gpu-acceleration/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-03-gpu-acceleration.pdf) | [Programming Massively Parallel Processors, 4th Ed](https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/?sso_link=yes&sso_link_from=cmu-edu) 第 5、6 章 | — |
| | 9/2 | [L04：深度学习框架与自动微分（Deep Learning Frameworks and Auto Differentiation）](lec04-dlframework/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-04-dlframework.pdf) | [TensorFlow](https://www.usenix.org/system/files/conference/osdi16/osdi16-abadi.pdf)、[Auto Diff Survey](https://arxiv.org/abs/1502.05767)、[Differentiable Programming](https://arxiv.org/abs/2403.14606) | [HW1](hw1-cuda/) 截止 |
| | 9/4 | Recitation 2：HW2、MiniTorch 框架与进阶 GPU 编程 | — | — |
| Week 3 | 9/7 | 无课（No Class） | — | — |
| | 9/9 | [L05：大语言模型架构与预训练（LLM Architecture and Pre-training）](lec05-llm-architecture/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-05-LLM-architecture.pdf) | [Attention Is All You Need](https://arxiv.org/abs/1706.03762)、[DeepSeek-V2](https://arxiv.org/abs/2405.04434)、[GPT-3](https://arxiv.org/abs/2005.14165) | [HW2](hw2-minitorch/) 截止 |
| | 9/11 | Recitation 3：Annotated Transformers 精读 | [Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) | — |
| Week 4 | 9/14 | [L06：分词与词嵌入（Tokenization and Embedding）](lec06-tokenization/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-06-tokenization.pdf) | [BPE](https://aclanthology.org/P16-1162/)、[SentencePiece](https://aclanthology.org/D18-2012/)、[VOLT](https://aclanthology.org/2021.acl-long.571/) | — |
| | 9/16 | [L07：自回归生成与投机解码（Generation and Speculative Decoding）](lec07-decoding/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-07-decoding.pdf) | [Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf) | 项目分组（Project Team）截止 |
| | 9/18 | Recitation 4：分词与解码实践（Tokens and Decoding） · [演示文稿](https://docs.google.com/presentation/d/12GC-OW55eIX59W-DSfSQ0MPbVD8vQqG0/edit?usp=sharing&ouid=106741546184784039741&rtpof=true&sd=true) | — | — |
| Week 5 | 9/21 | [L08：GPU 上的 Transformer 加速（上）](lec08-transformer-acc/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-08-transformer-acc.pdf) | [LightSeq](https://arxiv.org/abs/2010.13887) | — |
| | 9/23 | [L08：GPU 上的 Transformer 加速（下）](lec08-transformer-acc/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-08-transformer-acc.pdf) | [LightSeq2](https://arxiv.org/abs/2110.05722) | [HW3](hw3-transformer/) 截止 |
| | 9/25 | Recitation 5：LightSeq 演示（LightSeq Demo） | — | — |
| Week 6 | 9/28 | [L10：TPU 与 JAX（Srinath Mandalapu, Google）](lec10-jax-xla-tpu/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-10-Introduction_to_JAX_XLA_TPU.pdf) | — | — |
| | 9/30 | [L11：Pallas 与 Splash Attention（Srinath Mandalapu, Google）](lec11-pallas-splash-attention/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-11-pallas_splash_attention_srinath_mandalapu.pdf) | — | 项目开题报告（Project Proposal）截止 |
| | 10/2 | Recitation 6：JAX 与 TPU 实战 | — | — |
| Week 7 | 10/5 | [L12：分布式数据并行训练（Distributed Data Parallel Training）](lec12-data-parallel/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-12-data-parallel-training.pdf) | [DDP](https://www.vldb.org/pvldb/vol13/p3005-li.pdf) | — |
| | 10/7 | [L13：模型并行训练（Model Parallel Training）](lec13-model-parallel/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-13-model-parallel.pdf) | [GPipe](https://arxiv.org/abs/1811.06965)、[Megatron-LM](https://arxiv.org/abs/2104.04473) | [HW4](hw4-transformer-cuda/) 截止 |
| | 10/9 | Recitation 7：分布式训练（Distributed Training） | — | — |
| Week 8 | 10/12 | 假期停课（官方大纲标注为 spring break / 期中假期） | — | — |
| Week 9 | 10/19 | [L14：混合专家模型系统（Systems for Mixture-of-Expert Models）](lec14-moe/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-14-MoE.pdf) | [GShard](https://openreview.net/forum?id=qrwe7XHTmYb)、[Switch Transformer](https://arxiv.org/abs/2101.03961)、[DeepSpeed-MoE](https://arxiv.org/pdf/2201.05596.pdf)、[DeepSeek-MoE](https://arxiv.org/abs/2401.06066) | — |
| | 10/21 | [L15：分布式训练显存优化（Memory Optimization in Distributed Training）](lec15-zero/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-15-zero.pdf) | [ZeRO (DeepSpeed)](https://arxiv.org/pdf/1910.02054.pdf) | — |
| | 10/23 | Recitation 8：MoE 系统实践 | — | — |
| Week 10 | 10/26 | [L16：模型量化基础（Model Quantization）](lec16-quantization1/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-16-quantization.pdf) | [NN Quantization](https://arxiv.org/abs/2106.08295)、[AdaQuant](https://arxiv.org/abs/2006.10518)、[LLM.int8()](https://arxiv.org/abs/2208.07339) | [HW5](hw5-distributed/) 截止 |
| | 10/28 | [L17：模型量化进阶（Model Quantization II）](lec17-quantization2/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-17-quantization2.pdf) | [GPTQ](https://arxiv.org/abs/2210.17323) | — |
| | 10/30 | Recitation 9：模型量化（Quantization） | — | — |
| Week 11 | 11/2 | [L18：大模型高效微调（Efficient Fine-tuning for Large Models）](lec18-peft/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-18-peft.pdf) | [CIAT](https://arxiv.org/abs/2104.08154)、[LoRA](https://arxiv.org/abs/2106.09685)、[QLoRA](https://arxiv.org/abs/2305.14314) | — |
| | 11/4 | [L19：现代硬件注意力优化（Optimizing Attention for Modern Hardware）](lec19-flashattention/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-19-FlashAttention.pdf) | [FlashAttention](https://arxiv.org/pdf/2205.14135.pdf)、[FlashAttention-2](https://arxiv.org/abs/2307.08691)、[FlashAttention-3](https://arxiv.org/abs/2407.08608)、[FlashAttention-4](https://arxiv.org/abs/2603.05451) | 期中报告（Mid-term Report）截止 |
| | 11/6 | Recitation 10：LoRA 与 FlashAttention | — | — |
| Week 12 | 11/9 | [L20：LLM 推理服务与 PagedAttention（LLM Serving and PagedAttention）](lec20-pagedattention/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-20-PagedAttention.pdf) | [vLLM](https://arxiv.org/abs/2309.06180)、[ORCA](https://www.usenix.org/system/files/osdi22-yu.pdf) | — |
| | 11/11 | [L21：基于 SGLang 的大模型推理服务（LLM Serving with SGL）](lec21-sglang-serving/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-21-sglang_serving.pdf) | [SGLang](https://arxiv.org/abs/2312.07104) | — |
| | 11/13 | Recitation 11：SGLang 与 vLLM | — | [HW6](hw6-rlhf/) 截止 |
| Week 13 | 11/16 | [L22：TPU 上的 LLM 推理优化（Srinath Mandalapu, Google）](lec22-tpu-inference1/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-22-llm_inference_on_tpus.pdf) | — | — |
| | 11/18 | [L23：TPU 上的 LLM 推理优化 II（Srinath Mandalapu, Google）](lec23-tpu-inference2/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-23-llm_inference_on_tpus2.pdf) | — | — |
| | 11/20 | Recitation 12：工业界经验分享（Srinath Mandalapu） | 分布式训练（Distributed Training） | — |
| Week 14 | 11/23 | [L24：Prefill-Decode 分离推理服务（Serving with Disaggregated Prefill-Decoding）](lec24-disaggregated-pd/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-24-disaggregated_prefill_decode.pdf) | [DistServe](https://arxiv.org/abs/2401.09670) | — |
| | 11/25 | 感恩节停课（Thanksgiving, No Class） | — | — |
| Week 15 | 11/30 | 大语言模型高效强化学习系统（Efficient Reinforcement Learning System for LLMs，官网暂未发布独立幻灯片；对应实践见 [HW6](hw6-rlhf/)） | [ReaLHF](https://arxiv.org/abs/2406.14088) | — |
| | 12/2 | [L26：面向 LLM 服务的高效 KV 缓存（Better KV Cache for LLM Serving，Junchen Jiang）](lec26-lmcache/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-26-LMCache_junchenjiang.pdf) | [CacheGen](https://arxiv.org/abs/2310.07240)、[CacheBlend](https://arxiv.org/abs/2405.16444) | — |
| | 12/4 | 期末项目展示（Final Project Presentation） | — | — |
| | 12/6 | — | — | 期末报告（Final Report）截止 |

### 特邀报告与拓展专题（官方大纲未排定日期模块）

| 主题与讲义 | 推荐阅读与参考资料 | 说明 |
| :--- | :--- | :--- |
| [L29：DistServe：Prefill-Decode 分离推理（Hao Zhang）](lec29-distserve-hao-zhang/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-29-disaggregating_prefill_decode_hao_zhang.pdf) | [DistServe](https://arxiv.org/abs/2401.09670) | 特邀讲座，已完整精译 |
| [L30：应用栈与模型服务（App Stack and Model Serving）](lec30-app-stack-serving/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-30-serving.pdf) | [Triton](https://developer.nvidia.com/triton-inference-server)、[LightLLM](https://github.com/ModelTC/lightllm/blob/main/docs/LightLLM.md) | 专题讲义，已完整精译 |
| 基于 Triton 的核函数优化（Triton for Kernel Optimization） | [JAX](https://mlsys.org/Conferences/doc/2018/146.pdf) | 拓展阅读主题（无独立幻灯片） |
| 检索增强语言模型（Retrieval-augmented Language Models） | [RAG](https://arxiv.org/abs/2005.11401) | 拓展阅读主题（无独立幻灯片） |
| 向量嵌入近邻检索（Nearest Vector Search for Embeddings） | [HNSW](https://arxiv.org/abs/1603.09320) | 拓展阅读主题（无独立幻灯片） |
| 多模态大语言模型（Multimodal LLMs） | [Flamingo](https://arxiv.org/abs/2204.14198) | 拓展阅读主题（无独立幻灯片） |
| 基于 Attention Sinks 的高效流式语言模型（Efficient Streaming Language Models with Attention Sinks） | [Attention Sink](https://arxiv.org/abs/2309.17453) | 拓展阅读主题（无独立幻灯片） |
| [L28：异构硬件上的 LLM 推理服务（LLM Serving on Heterogeneous Hardware）](lec28-mooncake-ktransformers/) · [原版幻灯片](https://llmsystem.github.io/llmsystem2026fall/slides/llmsys-28-mooncake-kTransformer.pdf) | [Mooncake](https://arxiv.org/abs/2407.00079)、[KTransformers](https://dl.acm.org/doi/10.1145/3731569.3764843) | 专题讲义，已完整精译 |

## 实践作业与 MiniTorch 框架总览

课程前半程（Assignment 1–4）将从零构建一个基础深度学习框架 **MiniTorch**，支持张量（Tensor）运算、自动微分（Automatic Differentiation）及核心神经网络算子。MiniTorch 最初由 [Sasha Rush 教授](https://rush-nlp.com/) 为教学目的开发；本课程对其进行了深度扩展，使其支持原生 CUDA 核函数（CUDA Kernels）及多项 GPU 加速技术。课程后半程（Assignment 5–7）则延伸至多机多卡分布式训练与微调、RLHF 强化学习对齐系统，以及基于 JAX 的 Cloud TPU v5e 大模型推理优化。

### MiniTorch 代码目录结构

```text
minitorch/                  # The minitorch source code
    autodiff.py             # Automatic differentiation implementation
    cuda_kernel_ops.py      # Connects Tensor backend with the CUDA kernels
    tensor.py               # Defines the Tensor class
    tensor_data.py          # Defines the TensorData class 
                              used in the Tensor class
    tensor_functions.py     # Defines the functions 
                              used in the Tensor class
    tensor_ops.py           # Defines the TensorBackend class
                              used in the Tensor class
src/
    combine.cu              # CUDA kernels implementation
project/
    run_sentiment.py        # Network and training codes for training for
                              the sentence sentiment classification task
```

### 7 项系统实践作业索引

| 编号 | 作业章节 | 核心实现与评测任务 |
| :--- | :--- | :--- |
| HW1 | [Assignment 1：CUDA 并行核函数编程](hw1-cuda/) | 在 MiniTorch 后端实现 `map`、`zip`、`reduce` 与共享内存分块矩阵乘 CUDA Kernel |
| HW2 | [Assignment 2：MiniTorch 张量与自动微分框架](hw2-minitorch/) | 反向传播引擎、张量算子模块、基础神经网络层及句子情感分类训练 |
| HW3 | [Assignment 3：基于 MiniTorch 构建 Transformer 与解码](hw3-transformer/) | 多头注意力、LayerNorm、前馈网络、GPT 解码器与语言模型训练及采样生成 |
| HW4 | [Assignment 4：Transformer 高性能 CUDA 融合算子](hw4-transformer-cuda/) | 手写融合 Softmax、LayerNorm 及其反向传播 CUDA Kernel 加速 Transformer 训练 |
| HW5 | [Assignment 5：分布式数据/流水线并行与高效微调](hw5-distributed/) | 多卡 DDP、流水线并行（Pipeline Parallelism）与大语言模型参数高效微调实战 |
| HW6 | [Assignment 6：RLHF 强化学习对齐系统实践](hw6-rlhf/) | 奖励模型、策略优化、KL 散度约束与分布式后训练对齐流水线实现 |
| HW7 | [Assignment 7：基于 JAX 的 TPU v5e LLM 推理优化](hw7-tpu-inference/) | JAX/XLA 编译优化、KV Cache 管理与 Cloud TPU v5e 端到端大模型推理加速 |
