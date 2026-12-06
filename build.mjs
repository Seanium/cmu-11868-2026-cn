import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const GUIDE_DIR = path.join(ROOT, 'content-guide');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');

export const CHAPTERS = [
  { file: 'index.md',                         slug: '',                              part: '总览',   short: '课程总览',                 title: 'CMU 11-868: Large Language Model Systems (Fall 2026)',     subtitle: 'GPU 编程、深度学习框架、分布式训练、量化压缩与大模型推理系统全栈精讲',            group: '课程总览' },
  { file: 'lec01-intro.md',                   slug: 'lec01-intro',                   part: 'L01',    short: 'L01 · LLM 系统导论',       title: 'Lecture 01：大语言模型系统导论（Introduction to LLM）',      subtitle: 'LLM 发展演进、算力/显存瓶颈与全栈系统架构全景',                                  group: '基础架构、GPU 编程与框架' },
  { file: 'lec02-gpu-programming.md',         slug: 'lec02-gpu-programming',         part: 'L02',    short: 'L02 · GPU 编程基础',       title: 'Lecture 02：GPU 编程基础（GPU Programming Basics）',        subtitle: 'CUDA 线程层次、SIMT 执行模型、全局内存访问与基础核函数',                          group: '基础架构、GPU 编程与框架' },
  { file: 'lec03-gpu-acceleration.md',        slug: 'lec03-gpu-acceleration',        part: 'L03',    short: 'L03 · GPU 性能加速',       title: 'Lecture 03：GPU 性能加速（GPU Acceleration）',              subtitle: 'Shared Memory 分块、归约、Warp 同步、合并访存与计算访存比优化',                   group: '基础架构、GPU 编程与框架' },
  { file: 'lec04-dlframework.md',             slug: 'lec04-dlframework',             part: 'L04',    short: 'L04 · 深度学习框架与自动微分', title: 'Lecture 04：深度学习框架与自动微分（DL Frameworks & Autodiff）', subtitle: '计算图抽象、前向/反向自动微分、Tensor 视图步长与 MiniTorch 设计',            group: '基础架构、GPU 编程与框架' },
  { file: 'lec05-llm-architecture.md',        slug: 'lec05-llm-architecture',        part: 'L05',    short: 'L05 · LLM 架构与预训练',   title: 'Lecture 05：大语言模型架构与预训练（LLM Architecture）',     subtitle: 'Transformer 演进、位置编码、GQA/MLA、归一化与预训练目标',                        group: '基础架构、GPU 编程与框架' },
  { file: 'lec06-tokenization.md',            slug: 'lec06-tokenization',            part: 'L06',    short: 'L06 · 分词与词嵌入',       title: 'Lecture 06：分词与嵌入系统（Tokenization & Embedding）',     subtitle: 'BPE、SentencePiece、Unigram、VOLT 与大词表嵌入层计算开销',                       group: '基础架构、GPU 编程与框架' },
  { file: 'lec07-decoding.md',                slug: 'lec07-decoding',                part: 'L07',    short: 'L07 · 生成与投机解码',     title: 'Lecture 07：自回归生成与投机解码（Decoding & Speculative）', subtitle: '采样策略、Beam Search、KV Cache 与投机解码无损验证算法',                        group: '基础架构、GPU 编程与框架' },
  { file: 'lec08-transformer-acc.md',         slug: 'lec08-transformer-acc',         part: 'L08',    short: 'L08 · Transformer GPU 加速', title: 'Lecture 08：GPU 上的 Transformer 加速（LightSeq / LightSeq2）', subtitle: '算子融合、动态显存复用、FP16 混合精度与训练/推理核函数优化',                  group: '硬件加速、JAX/TPU 与分布式训练' },
  { file: 'lec10-jax-xla-tpu.md',             slug: 'lec10-jax-xla-tpu',             part: 'L10',    short: 'L10 · JAX、XLA 与 TPU',    title: 'Lecture 10：JAX、XLA 编译栈与 TPU 架构',                    subtitle: '函数式变换 jit/vmap/pmap、XLA HLO 融合、脉动阵列与 SPMD 分片',                   group: '硬件加速、JAX/TPU 与分布式训练' },
  { file: 'lec11-pallas-splash-attention.md', slug: 'lec11-pallas-splash-attention', part: 'L11',    short: 'L11 · Pallas 与 SplashAttn', title: 'Lecture 11：Pallas 内核编程与 Splash Attention',          subtitle: 'TPU VMEM/DMA 异步流水线、Mosaic 编译器与块稀疏注意力内核',                       group: '硬件加速、JAX/TPU 与分布式训练' },
  { file: 'lec12-data-parallel.md',           slug: 'lec12-data-parallel',           part: 'L12',    short: 'L12 · 分布式数据并行 DDP', title: 'Lecture 12：分布式数据并行训练（Distributed Data Parallel）', subtitle: '集合通信原语、Ring/Tree AllReduce、梯度分桶与通信计算重叠',                     group: '硬件加速、JAX/TPU 与分布式训练' },
  { file: 'lec13-model-parallel.md',          slug: 'lec13-model-parallel',          part: 'L13',    short: 'L13 · 模型与流水线并行',   title: 'Lecture 13：模型并行训练（GPipe & Megatron-LM）',           subtitle: '张量并行切分通信量、微批次流水线气泡分析与 1F1B 调度',                           group: '硬件加速、JAX/TPU 与分布式训练' },
  { file: 'lec14-moe.md',                     slug: 'lec14-moe',                     part: 'L14',    short: 'L14 · MoE 混合专家系统',   title: 'Lecture 14：混合专家模型系统（Systems for MoE）',           subtitle: 'GShard、Switch Transformer、DeepSpeed-MoE、DeepSeek-MoE 与 All-to-All 路由',     group: '硬件加速、JAX/TPU 与分布式训练' },
  { file: 'lec15-zero.md',                    slug: 'lec15-zero',                    part: 'L15',    short: 'L15 · ZeRO 显存优化',      title: 'Lecture 15：分布式训练显存优化（DeepSpeed ZeRO）',           subtitle: '训练显存账本、ZeRO Stage 1/2/3、Offload、激活重计算与通信开销分析',               group: '硬件加速、JAX/TPU 与分布式训练' },
  { file: 'lec16-quantization1.md',           slug: 'lec16-quantization1',           part: 'L16',    short: 'L16 · 模型量化基础',       title: 'Lecture 16：模型量化基础（Model Quantization I）',          subtitle: '仿射/对称量化、PTQ/QAT、AdaQuant 与 LLM.int8() 离群通道分解',                    group: '量化压缩、高效微调与注意力内核' },
  { file: 'lec17-quantization2.md',           slug: 'lec17-quantization2',           part: 'L17',    short: 'L17 · 模型量化进阶 GPTQ',  title: 'Lecture 17：模型量化进阶（Model Quantization II · GPTQ）',  subtitle: '二阶海森矩阵误差补偿、OBQ/GPTQ 逐块量化与权重量化推理加速',                      group: '量化压缩、高效微调与注意力内核' },
  { file: 'lec18-peft.md',                    slug: 'lec18-peft',                    part: 'L18',    short: 'L18 · 参数高效微调 PEFT',  title: 'Lecture 18：大模型高效微调（LoRA / QLoRA / PEFT）',         subtitle: '低秩适配原理、NF4 双重量化、Paged Optimizers 与多租户 LoRA 服务',                group: '量化压缩、高效微调与注意力内核' },
  { file: 'lec19-flashattention.md',          slug: 'lec19-flashattention',          part: 'L19',    short: 'L19 · FlashAttention 1–4', title: 'Lecture 19：现代硬件注意力优化（FlashAttention 1–4）',      subtitle: 'IO 感知分块、Online Softmax、反向重计算、Hopper WGMMA/TMA 与 Blackwell 演进',    group: '量化压缩、高效微调与注意力内核' },
  { file: 'lec20-pagedattention.md',          slug: 'lec20-pagedattention',          part: 'L20',    short: 'L20 · PagedAttention/vLLM', title: 'Lecture 20：LLM 推理服务与 PagedAttention（vLLM / ORCA）', subtitle: 'Continuous Batching、虚拟显存分页 KV Cache、写时复制与吞吐优化',                group: '大规模推理、KV Cache 与异构服务' },
  { file: 'lec21-sglang-serving.md',          slug: 'lec21-sglang-serving',          part: 'L21',    short: 'L21 · SGLang 推理系统',    title: 'Lecture 21：SGLang 结构化生成与高效推理',                   subtitle: 'RadixAttention 前缀树缓存、有限状态机压缩解码与前端运行时协同',                  group: '大规模推理、KV Cache 与异构服务' },
  { file: 'lec22-tpu-inference1.md',          slug: 'lec22-tpu-inference1',          part: 'L22',    short: 'L22 · TPU 推理优化 I',     title: 'Lecture 22：TPU 上的 LLM 推理优化（上）',                   subtitle: 'Prefill/Decode Roofline、TPU 显存带宽与张量分片推理性能建模',                    group: '大规模推理、KV Cache 与异构服务' },
  { file: 'lec23-tpu-inference2.md',          slug: 'lec23-tpu-inference2',          part: 'L23',    short: 'L23 · TPU 推理优化 II',    title: 'Lecture 23：TPU 上的 LLM 推理优化（下）',                   subtitle: '大规模 TPU 集群批处理调度、量化推理与生产级延迟/吞吐调优实践',                   group: '大规模推理、KV Cache 与异构服务' },
  { file: 'lec24-disaggregated-pd.md',        slug: 'lec24-disaggregated-pd',        part: 'L24',    short: 'L24 · PD 分离推理架构',    title: 'Lecture 24：Prefill-Decode 分离推理架构',                   subtitle: 'Prefill 与 Decode 干扰分析、异构并行配比与跨节点 KV Cache 传输',                 group: '大规模推理、KV Cache 与异构服务' },
  { file: 'lec26-lmcache.md',                 slug: 'lec26-lmcache',                 part: 'L26',    short: 'L26 · LMCache KV 缓存',    title: 'Lecture 26：面向 LLM 服务的高效 KV 缓存（LMCache）',        subtitle: 'CacheGen 压缩传输、CacheBlend 非前缀复用与多级 KV Cache 存储层',                 group: '大规模推理、KV Cache 与异构服务' },
  { file: 'lec28-mooncake-ktransformers.md',  slug: 'lec28-mooncake-ktransformers',  part: 'L28',    short: 'L28 · Mooncake 与异构推理', title: 'Lecture 28：异构硬件上的 LLM 服务（Mooncake & KTransformers）', subtitle: '以 KV Cache 为中心的分离式架构、CPU/GPU 异构 MoE 卸载与极致性价比部署',      group: '大规模推理、KV Cache 与异构服务' },
  { file: 'lec29-distserve-hao-zhang.md',     slug: 'lec29-distserve-hao-zhang',     part: 'L29',    short: 'L29 · DistServe（特邀）',  title: 'Lecture 29：DistServe：Goodput 驱动的 PD 分离系统',         subtitle: 'TTFT/TPOT 双 SLO 约束建模、并行策略解耦与集群放置优化',                          group: '大规模推理、KV Cache 与异构服务' },
  { file: 'lec30-app-stack-serving.md',       slug: 'lec30-app-stack-serving',       part: 'L30',    short: 'L30 · 应用栈与模型服务',   title: 'Lecture 30：LLM 应用栈与生产级模型服务（Triton / LightLLM）', subtitle: 'TokenAttention、异步流式服务栈、路由网关与端到端系统工程',                     group: '大规模推理、KV Cache 与异构服务' },
  { file: 'hw1-cuda.md',                      slug: 'hw1-cuda',                      part: 'HW1',    short: 'HW1 · CUDA 编程',          title: 'Assignment 1：CUDA 并行核函数编程',                        subtitle: '在 MiniTorch 后端实现 map、zip、reduce 与共享内存分块矩阵乘 CUDA Kernel',         group: 'MiniTorch 与系统实践作业' },
  { file: 'hw2-minitorch.md',                 slug: 'hw2-minitorch',                 part: 'HW2',    short: 'HW2 · MiniTorch 框架',     title: 'Assignment 2：MiniTorch 张量与自动微分框架',                subtitle: '反向传播引擎、算子模块与基础神经网络层从零搭建',                                 group: 'MiniTorch 与系统实践作业' },
  { file: 'hw3-transformer.md',               slug: 'hw3-transformer',               part: 'HW3',    short: 'HW3 · Transformer 构建',   title: 'Assignment 3：基于 MiniTorch 构建 Transformer 与解码',      subtitle: '多头注意力、LayerNorm、前馈网络、GPT 解码器与语言模型训练',                      group: 'MiniTorch 与系统实践作业' },
  { file: 'hw4-transformer-cuda.md',          slug: 'hw4-transformer-cuda',          part: 'HW4',    short: 'HW4 · Transformer 融合核', title: 'Assignment 4：Transformer 高性能 CUDA 融合算子',            subtitle: '手写融合 Softmax、LayerNorm 与反向传播 CUDA Kernel 加速训练',                    group: 'MiniTorch 与系统实践作业' },
  { file: 'hw5-distributed.md',               slug: 'hw5-distributed',               part: 'HW5',    short: 'HW5 · 分布式训练与微调',   title: 'Assignment 5：分布式数据/流水线并行与高效微调',             subtitle: '多卡 DDP、Pipeline Parallelism 与大模型微调实战',                                group: 'MiniTorch 与系统实践作业' },
  { file: 'hw6-rlhf.md',                      slug: 'hw6-rlhf',                      part: 'HW6',    short: 'HW6 · RLHF 对齐系统',      title: 'Assignment 6：RLHF 强化学习对齐系统实践',                   subtitle: '奖励模型、策略优化、KL 约束与分布式后训练流程实现',                              group: 'MiniTorch 与系统实践作业' },
  { file: 'hw7-tpu-inference.md',             slug: 'hw7-tpu-inference',             part: 'HW7',    short: 'HW7 · TPU v5e 推理',       title: 'Assignment 7：基于 JAX 的 TPU v5e LLM 推理优化',            subtitle: 'JAX/XLA 编译优化、KV Cache 管理与 Cloud TPU v5e 端到端推理加速',                 group: 'MiniTorch 与系统实践作业' }
];

const UPSTREAM_URL = 'https://llmsystem.github.io/llmsystem2026fall/';
const REPO_URL = 'https://github.com/Seanium/cmu-11868-2026-cn';

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function makeMd() {
  return new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(str, lang) {
      if (lang && hljs.getLanguage(lang)) {
        try { return `<pre><code class="hljs language-${lang}">${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`; } catch {}
      }
      return `<pre><code class="hljs">${escapeHtml(str)}</code></pre>`;
    }
  });
}

function stripFrontmatter(mdText) {
  const m = mdText.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  return m ? mdText.slice(m[0].length) : mdText;
}

function normalizeKramdownMath(rawText, forceInline = false) {
  return rawText.replace(/\$\$([\s\S]*?)\$\$/g, (match, inner, offset, full) => {
    const hasBlockEnv = /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}/.test(inner);
    if (hasBlockEnv || inner.includes('\n')) return `\\[${inner}\\]`;
    if (forceInline) return `\\(${inner}\\)`;
    const lineStart = full.lastIndexOf('\n', offset - 1) + 1;
    let lineEnd = full.indexOf('\n', offset + match.length);
    if (lineEnd === -1) lineEnd = full.length;
    const before = full.slice(lineStart, offset).trim().replace(/^[>\s]+/, '');
    const after = full.slice(offset + match.length, lineEnd).trim();
    return (before === '' && after === '') ? `\\[${inner}\\]` : `\\(${inner}\\)`;
  });
}

function renderMarkdownProtected(rawMd, mdEngine) {
  const store = [];
  const hold = (text) => { const id = store.length; store.push(text); return `@@HOLD_${id}@@`; };
  let s = rawMd;
  s = s.replace(/(^|\n)(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)/g, (_, pre, block) => pre + hold(block));
  s = s.replace(/`[^`\n]+`/g, (m) => hold(m));
  s = normalizeKramdownMath(s, false);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => hold(m));
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => hold(m));
  s = s.replace(/\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}[\s\S]*?\\end\{\1\}/g, (m) => hold(m));
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => hold(m));
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => hold(m));
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  const mathPlaceholders = new Set();
  for (let i = 0; i < store.length; i++) {
    const v = store[i];
    if (v.startsWith('```') || v.startsWith('~~~') || v.startsWith('`')) s = s.replace(`@@HOLD_${i}@@`, () => v);
    else mathPlaceholders.add(i);
  }
  let html = mdEngine.render(s);
  for (const i of mathPlaceholders) html = html.replaceAll(`@@HOLD_${i}@@`, () => store[i]);
  return html;
}

function renderInlineProtected(rawText, mdEngine) {
  const store = [];
  let s = rawText;
  s = s.replace(/`[^`\n]+`/g, (m) => { const i = store.length; store.push({ t: m, code: true }); return `@@IH_${i}@@`; });
  s = normalizeKramdownMath(s, true);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  for (let i = 0; i < store.length; i++) if (store[i].code) s = s.replace(`@@IH_${i}@@`, () => store[i].t);
  let html = mdEngine.renderInline(s);
  for (let i = 0; i < store.length; i++) if (!store[i].code) html = html.replaceAll(`@@IH_${i}@@`, () => store[i].t);
  return html;
}

function slugify(text) {
  return text.toLowerCase().replace(/<[^>]+>/g, '').replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-').slice(0, 64) || 'section';
}

function processChapterContent(rawMd, assetPrefix, mdEngine) {
  const footnotes = [];
  let text = rawMd;
  const stashed = [];
  const stash = (html) => { const id = stashed.length; stashed.push(html); return `\n\n<div data-stash="${id}"></div>\n\n`; };

  text = text.replace(/\{%\s*details\s+((?:(?!%\})[^\n])+?)\s*%\}([\s\S]*?)\{%\s*enddetails\s*%\}/g, (_, summary, inner) => {
    const innerHtml = renderMarkdownProtected(inner.trim(), mdEngine);
    return stash(`<details class="details-box"><summary>${renderInlineProtected(summary.trim(), mdEngine)}</summary><div class="details-body">${innerHtml}</div></details>`);
  });

  text = text.replace(/!\[((?:[^\[\]]|\[[^\]]*\])*)\]\(\/?(assets\/[^)]+)\)/g, (_, alt, relPath) => {
    return stash(`<figure class="book-figure"><img src="${assetPrefix}${relPath}" alt="${escapeHtml(alt)}" loading="lazy" />${alt ? `<figcaption>${escapeHtml(alt)}</figcaption>` : ''}</figure>`);
  });

  let html = renderMarkdownProtected(text, mdEngine);
  html = html.replace(/<div data-stash="(\d+)"><\/div>/g, (_, id) => stashed[Number(id)]);
  html = html.replace(/src="\/?(assets\/[^"]+)"/g, (_, p) => `src="${assetPrefix}${p}"`);
  html = html.replace(/<table>/g, '<div class="table-wrap"><table>').replace(/<\/table>/g, '</table></div>');

  const toc = [];
  const usedIds = new Map();
  html = html.replace(/<(h[23])([^>]*)>([\s\S]*?)<\/\1>/g, (m, tag, attrs, inner) => {
    const plain = inner.replace(/<[^>]+>/g, '').trim();
    let id = slugify(plain);
    const n = (usedIds.get(id) || 0) + 1;
    usedIds.set(id, n);
    if (n > 1) id = `${id}-${n}`;
    toc.push({ tag, id, text: plain });
    return `<${tag}${attrs} id="${id}">${inner}</${tag}>`;
  });
  return { html, toc, footnotes };
}

function buildSidebar(activeSlug, editionPrefix) {
  let html = '', lastGroup = null;
  for (const ch of CHAPTERS) {
    if (ch.group !== lastGroup) {
      if (lastGroup !== null) html += `</ul></div>`;
      html += `<div class="nav-group"><div class="nav-group-title">${escapeHtml(ch.group)}</div><ul>`;
      lastGroup = ch.group;
    }
    const href = ch.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${ch.slug}/`;
    const active = ch.slug === activeSlug ? ' class="active"' : '';
    html += `<li><a href="${href}"${active}><span class="nav-part">${escapeHtml(ch.part)}</span><span class="nav-label">${escapeHtml(ch.short)}</span></a></li>`;
  }
  if (lastGroup !== null) html += `</ul></div>`;
  return html;
}

function buildPageHtml(ch, idx, rendered, edition) {
  const isGuide = edition === 'guide';
  const isRoot = ch.slug === '';
  const assetPrefix = isGuide ? (isRoot ? '../' : '../../') : (isRoot ? './' : '../');
  const editionPrefix = isRoot ? './' : '../';
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  const prevHref = prev ? (prev.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${prev.slug}/`) : null;
  const nextHref = next ? `${editionPrefix}${next.slug}/` : null;
  const fullHref = isGuide ? (isRoot ? '../index.html' : `../../${ch.slug}/`) : (isRoot ? './index.html' : './');
  const guideHref = isGuide ? (isRoot ? './index.html' : './') : (isRoot ? './guide/' : `../guide/${ch.slug}/`);
  const tocHtml = rendered.toc.length
    ? `<aside class="toc-sidebar" aria-label="本页目录"><div class="toc-title">本页目录</div><ul class="toc-list">${rendered.toc.map(t => `<li class="toc-${t.tag}"><a href="#${t.id}">${escapeHtml(t.text)}</a></li>`).join('')}</ul></aside>`
    : `<aside class="toc-sidebar"></aside>`;
  const footnotesHtml = rendered.footnotes.length
    ? `<section class="endnotes-section" id="footnotes"><h2>本节注释</h2><ol>${rendered.footnotes.map(f => `<li id="fn-${f.idx}">${f.html} <a class="fn-back" href="#fnref-${f.idx}">↩ 返回正文</a></li>`).join('')}</ol></section>`
    : '';

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(ch.title)} · ${isGuide ? '交互精学版' : '讲义精译版'} · CMU 11-868 (Fall 2026)</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${assetPrefix}assets/styles.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.10.0/styles/github-dark.min.css" />
  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']], processEscapes: true, tags: 'ams' },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
    };
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
  <div class="progress-bar" id="readProgress"></div>
  <header class="site-header">
    <div class="header-left">
      <button type="button" class="menu-btn" id="menuToggle" aria-label="打开章节目录">☰</button>
      <a class="brand" href="${editionPrefix}index.html">CMU 11-868 (Fall 2026)<span>${isGuide ? '交互精学版' : '讲义精译版'}</span></a>
    </div>
    <div class="header-right">
      <nav class="version-switch" aria-label="切换阅读版本">
        <a href="${guideHref}" class="${isGuide ? 'active' : ''}">交互精学版</a>
        <a href="${fullHref}" class="${!isGuide ? 'active' : ''}">讲义精译版</a>
      </nav>
      <a class="icon-btn" href="https://seanium.github.io/ai-infra-learning-hub/" target="_blank" rel="noopener" aria-label="AI Infra 学习导航" title="AI Infra 学习导航">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="2" width="4.5" height="4.5" rx="1"/><rect x="9.5" y="2" width="4.5" height="4.5" rx="1"/><rect x="2" y="9.5" width="4.5" height="4.5" rx="1"/><rect x="9.5" y="9.5" width="4.5" height="4.5" rx="1"/></svg>
      </a>
      <a class="icon-btn" href="${UPSTREAM_URL}" target="_blank" rel="noopener">课程官网 ↗</a>
      <a class="icon-btn" href="${REPO_URL}" target="_blank" rel="noopener" aria-label="GitHub 仓库" title="查看 GitHub 仓库">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
      </a>
      <button type="button" class="icon-btn" id="themeToggle">☾ 深色</button>
    </div>
  </header>
  <div class="sidebar-backdrop" id="sidebarBackdrop" hidden></div>
  <div class="page-shell">
    <aside class="sidebar" id="sidebarNav" aria-label="全书章节导航">${buildSidebar(ch.slug, editionPrefix)}</aside>
    <main class="article-wrap">
      <header class="chapter-header">
        <div class="chapter-kicker">${escapeHtml(ch.part)} · ${isGuide ? '交互精学版' : '讲义精译版'}</div>
        <h1 class="chapter-title">${escapeHtml(ch.title)}</h1>
        <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        <div class="chapter-meta">
          <span>原课：<a href="${UPSTREAM_URL}" target="_blank" rel="noopener">CMU 11-868 LLM Systems (Fall 2026) ↗</a></span>
          <span>·</span>
          <a href="${isGuide ? fullHref : guideHref}">${isGuide ? '切换至讲义精译版 →' : '切换至交互精学版 →'}</a>
        </div>
      </header>
      <article class="prose">${rendered.html}</article>
      ${footnotesHtml}
      <nav class="chapter-pager" aria-label="章节导航">
        ${prev ? `<a class="pager-card prev" href="${prevHref}"><span class="pager-dir">← 上一节 (${escapeHtml(prev.part)})</span><span class="pager-title">${escapeHtml(prev.short)}</span></a>` : '<div></div>'}
        ${next ? `<a class="pager-card next" href="${nextHref}"><span class="pager-dir">下一节 (${escapeHtml(next.part)}) →</span><span class="pager-title">${escapeHtml(next.short)}</span></a>` : '<div></div>'}
      </nav>
    </main>
    ${tocHtml}
  </div>
  <div class="lightbox" id="imgLightbox" hidden><img id="lightboxImg" src="" alt="" /></div>
  <script src="${assetPrefix}assets/app.js"></script>
  ${isGuide ? `<script src="${assetPrefix}assets/widgets.js"></script>` : ''}
</body>
</html>`;
}

function pruneStaleDirs(dir, allowed) {
  if (!fs.existsSync(dir)) return;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.isDirectory() && !allowed.has(entry.name)) {
      fs.rmSync(path.join(dir, entry.name), { recursive: true, force: true });
    }
  }
}

function build() {
  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  fs.mkdirSync(path.join(OUT_DIR, 'guide'), { recursive: true });
  const allowedRoot = new Set(['assets', 'guide', ...CHAPTERS.map(c => c.slug).filter(Boolean)]);
  const allowedGuide = new Set(CHAPTERS.map(c => c.slug).filter(Boolean));
  pruneStaleDirs(OUT_DIR, allowedRoot);
  pruneStaleDirs(path.join(OUT_DIR, 'guide'), allowedGuide);

  fs.copyFileSync(path.join(SRC_DIR, 'styles.css'), path.join(OUT_DIR, 'assets', 'styles.css'));
  fs.copyFileSync(path.join(SRC_DIR, 'app.js'), path.join(OUT_DIR, 'assets', 'app.js'));
  fs.copyFileSync(path.join(SRC_DIR, 'widgets.js'), path.join(OUT_DIR, 'assets', 'widgets.js'));
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');

  const mdEngine = makeMd();
  let fullCount = 0, guideCount = 0;

  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const fullPath = path.join(CONTENT_DIR, ch.file);
    if (fs.existsSync(fullPath)) {
      const raw = stripFrontmatter(fs.readFileSync(fullPath, 'utf8'));
      const assetPrefix = ch.slug === '' ? './' : '../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? OUT_DIR : path.join(OUT_DIR, ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'full'));
      fullCount++;
    }
    const guidePath = path.join(GUIDE_DIR, ch.file);
    if (fs.existsSync(guidePath)) {
      const raw = stripFrontmatter(fs.readFileSync(guidePath, 'utf8'));
      const assetPrefix = ch.slug === '' ? '../' : '../../';
      const rendered = processChapterContent(raw, assetPrefix, mdEngine);
      const outDir = ch.slug === '' ? path.join(OUT_DIR, 'guide') : path.join(OUT_DIR, 'guide', ch.slug);
      fs.mkdirSync(outDir, { recursive: true });
      fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, 'guide'));
      guideCount++;
    }
  }
  console.log(`Built Full: ${fullCount}/${CHAPTERS.length} | Guide: ${guideCount}/${CHAPTERS.length}`);
}

build();
