<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. LLaMA 核心算子与精度控制</div>
    <p>实现 <code>rms_norm</code>、rotate-half <code>apply_rope</code> 与 <code>swiglu_mlp</code>，掌握 BF16 权重推理下的 <code>float32</code> 归约约束。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 静态形状 KV Cache 与左填充</div>
    <p>基于左填充对齐与 <code>lax.dynamic_update_slice</code> 实现定形缓存原地式函数更新，保证 XLA 单次追踪零重编译。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. 零复制 GQA 与两阶段推理</div>
    <p>用 <code>[B, T, H_kv, G, D]</code> 分组视图直接计算 GQA，解耦计算受限 Prefill 与访存受限 Decode 执行路径。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. lax.scan 批生成与 v5e Roofline</div>
    <p>用 <code>@jax.jit</code> + <code>jax.lax.scan</code> 消除 Python 解码循环，达成 $\ge 100\times$ 缓存加速并对照 TPU v5e 屋顶线验证吞吐。</p>
  </div>
</div>

本实战指南对应 CMU 11-868 **Assignment 7: LLM Inference with JAX on TPU v5e**。任务要求在纯 **JAX** 中从零构建面向单颗 **Google Cloud TPU v5e** 的高性能 LLaMA 解码器推理引擎，完整覆盖核心 Transformer 算子、静态形状 KV Cache、分组查询注意力（GQA）、计算受限 Prefill、访存受限 Decode 与基于 `jax.lax.scan` 的 JIT 变长批生成。先修架构与硬件背景详见 [Lecture 05：LLM 架构与预训练](../lec05-llm-architecture/)、[Lecture 07：自回归生成与投机解码](../lec07-decoding/)、[Lecture 10：JAX、XLA 与 TPU 架构](../lec10-jax-xla-tpu/)，生产级 TPU 推理系统进阶详见 [Lecture 22：TPU 推理优化（上）](../lec22-tpu-inference1/) 与 [Lecture 23：TPU 推理优化（下）](../lec23-tpu-inference2/)。

---

## 1. 任务全景、运行环境与端到端系统架构

### 1.1 五大题目、源码模块与增量验收闭环

本次作业围绕起始代码仓 `llmsys-hw7` 展开。所有正确性校验（对比 `data/test_data.npz` 中的预计算黄金基准）与性能测试均在 `hw_inference.ipynb` 内以进程内（in-process）方式执行：

| 题目 | 目标文件 | 核心实现函数 | 阶段验收命令 | 核心系统考点 |
| :--- | :--- | :--- | :--- | :--- |
| **Problem 1** | `model/layers.py` | `rms_norm`、`apply_rope`、`swiglu_mlp` | `run_section(model, "1")` | `float32` 数值累加、rotate-half 复数旋转、SwiGLU 门控 |
| **Problem 2** | `model/kv_cache.py` | `init_kv_cache`、`update_kv_cache` | `run_section(model, "2")` | 静态定形预分配、左填充槽位对齐、XLA 零重编译切片更新 |
| **Problem 3** | `model/attention.py` | `make_attention_mask`、`gqa_attention` | `run_section(model, "3")` | 有效位与因果双重掩码、`[B, T, H_kv, G, D]` 零复制 GQA |
| **Problem 4** | `model/transformer.py` | `transformer_block`、`prefill`、`decode_step` | `run_section(model, "4")` | Pre-norm 残差流、左填充独立 RoPE 位置、单步 Decode 缓存写入 |
| **Problem 5** | `model/generate.py` | `sample_next_token`、`generate` | `run_section(model, "5")` | Greedy / Top-$k$ 温度采样、`@jax.jit` + `lax.scan` 无循环批解码 |
| **Full Suite** | `hw_inference.ipynb` | 端到端正确性与 TPU v5e 基准测试 | `run_all(model, benchmark=True)` | 单次 XLA 编译计数、$\ge 100\times$ 缓存加速、$B \in \{1,4,16,32\}$ Roofline |

### 1.2 运行环境要求与官方背景资料

- **硬性运行环境**：作业必须在 **TPU v5e** Notebook 运行时中完成（例如课程提供的 **TPU v5e JupyterHub** 环境）。按照课程 JupyterHub Guide 登入后，直接在 TPU v5e JupyterHub 终端克隆 `llmsys-hw7` 起始代码仓，并在 `hw_inference.ipynb` 中分节验证与运行完整 Roofline 基准。
- **三组官方前置阅读材料**：
  - **JAX & TPU 基础**：*Train a GPT-2 Model with JAX on TPU*
  - **推理系统与 Roofline 理论**：Google DeepMind *How To Scale Your Model — Part 7: All About Transformer Inference*
  - **JAX 语法与编程范式**：*JAX Key Concepts* · *JAX API Reference* · *Thinking in JAX*

### 1.3 纯 JAX 推理引擎端到端数据流

```text
左填充 Prompt 批输入
prompt_ids: [B, P], prompt_mask: [B, P]
  │
  ▼  ① Prefill 阶段 (Compute-Bound, T = P, cache_index = 0)
  │    • init_kv_cache -> 预分配静态缓冲 [B, max_seq_len, H_kv, D]
  │    • 由 prompt_mask 推导每条序列独立 RoPE 位置 positions: [B, P]
  │    • 逐层 transformer_block: RMSNorm -> QKV+RoPE -> update_kv_cache[0:P] -> GQA -> SwiGLU
  │    • 产出末位 logits[:, -1, :] ([B, V])、cache、cache_valid_mask ([B, S])、next_positions ([B])
  ▼
  │  ② 采样首个生成 Token (step 0)
  │    • first_token = sample_next_token(logits, key_0, temperature, top_k)  -> [B]
  ▼
  │  ③ jax.lax.scan 自回归 Decode 循环 (Memory-Bound, T = 1, 迭代 max_new_tokens - 1 步)
  │    ┌────────────────────────────────────────────────────────────────────┐
  │    │ Carry = (cur_token [B], cur_pos [B], cache, valid_mask, cache_idx, rng_key) │
  │    │   1. decode_step(..., cache_index=cache_idx) 写入 K/V 至单一槽位 cache_idx  │
  │    │   2. 构造 [B, 1, 1, S] 因果+有效掩码，执行零复制 GQA 与 SwiGLU              │
  │    │   3. rng_key, step_key = jax.random.split(rng_key)                         │
  │    │   4. next_token = sample_next_token(step_logits, step_key, ...)            │
  │    │   5. Carry 更新: cur_pos += 1, cache_idx += 1                              │
  │    └────────────────────────────────────────────────────────────────────┘
  ▼
  ④ 拼接输出 generated_ids: [B, max_new_tokens] (int32，不含原始 Prompt)
```

<div class="intuition-box">
<div class="box-label">系统范式切换 · 为何 JAX/TPU 推理不能照搬 PyTorch 写法</div>

PyTorch GPU 推理常在 Eager 模式下用 Python `for` 循环逐 Token 拼接 `torch.cat([k_cache, k_new], dim=1)`，每次动态扩张张量形状。这套写法在 **JAX + XLA + TPU** 栈中会引发三重灾难：

1. **形状变化触发全图重编译**：XLA 编译器要求计算图中所有张量形状在编译期静态确定；若 KV Cache 随解码步数递增改变形状，每生成一个 Token 都会触发一次秒级 XLA 重编译。
2. **函数式不可变数组**：JAX 数组不可原地修改（No In-Place Mutation）。必须通过 `jax.lax.dynamic_update_slice` 返回新缓冲句柄，由 XLA 缓冲区捐赠与别名分析（Buffer Aliasing）在物理 HBM 中自动复用原位内存。
3. **Python 循环展开与调度气泡**：在 `@jax.jit` 中写 Python `for _ in range(max_new_tokens)` 会把每一步解码复制展开进同一张巨型 HLO 图，导致编译时间线性爆炸；放在 `@jax.jit` 外则会引入大量 Host-to-Device 调度开销。使用 `jax.lax.scan` 可将循环体编译为单个 HLO `while` 指令，全程驻留 TPU 芯片内无停顿执行。

</div>

---

## 2. Problem 1：核心 LLaMA 算子与数值精度（`model/layers.py`）

LLaMA 系列解码器架构用 **RMSNorm + 旋转位置编码（RoPE）+ SwiGLU** 取代了原始 GPT-2 的 LayerNorm + 绝对位置嵌入 + GELU FFN。在 `bfloat16` 推理模式下，算子数值稳定性直接决定与 `data/test_data.npz` 黄金基准的误差是否达标。

### 2.1 `rms_norm(x, weight, eps=1e-6)`

RMSNorm 去掉了 LayerNorm 的均值中心化项 $\mu = \frac{1}{d}\sum x_i$，仅依据均方根（Root Mean Square）对隐状态最后一维做重缩放：

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot w$$

<div class="formula-card">
<div class="box-label">精度推导 · 为何必须在 float32 中执行平方与归约</div>

TPU v5e 的 `bfloat16` 拥有与 `float32` 相同的 8 位指数域，但尾数（Mantissa）仅有 **7 位**（相对精度 $\varepsilon_{\text{bf16}} = 2^{-7} \approx 7.81 \times 10^{-3}$）。

当隐藏维 $d \ge 512$ 时，若直接在 `bfloat16` 中累加 $\sum_{i=1}^{d} x_i^2$：
- 累加和量级增长到单个 $x_i^2$ 的 $d$ 倍时，新加入的小项 $x_i^2$ 因尾数不足 7 位被直接舍弃（Swamping 吞噬效应）；
- $\epsilon = 10^{-6}$ 与方差相加时也可能因精度截断失真，进而放大至后续逐层残差流中。

**规范计算路径**：
1. 提升输入精度：`x_f32 = x.astype(jnp.float32)`；
2. 在 `float32` 中求均方值与倒数平方根：`rms_inv = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)`；
3. 归一化并按权重缩放：`out_f32 = x_f32 * rms_inv * weight.astype(jnp.float32)`（或先转回 `x.dtype` 再与 `weight` 相乘，需严格遵循 docstring 指定的 dtype 约定，一般全程 `float32` 完成归一化与缩放后再 `.astype(x.dtype)` 可获得最高精度）。

</div>

### 2.2 `apply_rope(x, positions, cos, sin)`

作业采用主流 LLaMA/HuggingFace 的 **rotate-half（半维切分旋转）** 约定：将每个注意力头向量 $x \in \mathbb{R}^{D}$ 沿最后一维对半切分为前半部 $x^{(1)} = x[\dots, :D/2]$ 与后半部 $x^{(2)} = x[\dots, D/2:]$，依据每个 Token 的位置索引 $p$ 查表取出 $(\cos_p, \sin_p) \in \mathbb{R}^{D/2}$，施加二维平面旋转：

$$\text{RoPE}(x, p) = \Big[\, x^{(1)} \odot \cos_p - x^{(2)} \odot \sin_p,\;\; x^{(1)} \odot \sin_p + x^{(2)} \odot \cos_p \,\Big]$$

{% details 数学推导：为何 rotate-half 等价于相对位置旋转，以及它与 interleaved 布局的区别 %}

1. **正交旋转矩阵表示**：对任意一对分量 $(x_j^{(1)}, x_j^{(2)})$（$j \in \{0, \dots, D/2 - 1\}$），记该频率槽的角频率为 $\theta_j = \text{base}^{-2j/D}$，位置 $p$ 对应的旋转矩阵为：
   $$R_j(p) = \begin{pmatrix} \cos(p\theta_j) & -\sin(p\theta_j) \\ \sin(p\theta_j) & \cos(p\theta_j) \end{pmatrix}$$
   作用在列向量 $\begin{pmatrix} x_j^{(1)} \\ x_j^{(2)} \end{pmatrix}$ 上即得：
   $$R_j(p)\begin{pmatrix} x_j^{(1)} \\ x_j^{(2)} \end{pmatrix} = \begin{pmatrix} x_j^{(1)}\cos(p\theta_j) - x_j^{(2)}\sin(p\theta_j) \\ x_j^{(1)}\sin(p\theta_j) + x_j^{(2)}\cos(p\theta_j) \end{pmatrix}$$
   将 $j = 0 \dots D/2 - 1$ 的第一行拼为前半部、第二行拼为后半部，正好就是题目公式。

2. **相对位置内积不变性**：设位置 $m$ 的 Query 子向量为 $q_j$，位置 $n$ 的 Key 子向量为 $k_j$。由于 $R_j(p)$ 是二维正交旋转群 $SO(2)$ 元素，满足 $R_j(m)^\top R_j(n) = R_j(n - m)$：
   $$\big(R_j(m) q_j\big)^\top \big(R_j(n) k_j\big) = q_j^\top R_j(m)^\top R_j(n) k_j = q_j^\top R_j(n - m) k_j$$
   对所有 $D/2$ 个频率子空间求和后，注意力点积 $q_m^\top k_n$ **严格只依赖于相对位移 $n - m$**，与绝对位置偏移无关。这正是左填充批处理中必须为每条序列单独维护真实 `positions` 的根本数学原因——若错误地用缓存物理槽位索引代替真实 `positions`，不同左填充长度的序列之间会产生错误的位置编码。

3. **rotate-half vs. interleaved 布局**：
   - **interleaved（相邻配对）**：把 $(x_0, x_1), (x_2, x_3), \dots$ 结对旋转；
   - **rotate-half（半维配对）**：把 $(x_0, x_{D/2}), (x_1, x_{D/2+1}), \dots$ 结对旋转。
   两者在数学上仅差一个固定置换矩阵 $P$，但在加载预训练或黄金测试权重时**绝对不可混用**！本作业明确要求 **rotate-half**，且查表后的 `cos[positions]`、`sin[positions]` 形状为 `[B, T, D/2]`（若预计算表为 `[max_seq_len, D/2]`），需在倒数第二维扩维为 `[B, T, 1, D/2]` 以广播至 `x: [B, T, H, D]` 或 `[B, T, H_kv, D]`。

{% enddetails %}

### 2.3 `swiglu_mlp(x, w_gate, w_up, w_down)`

SwiGLU 用可学习的双路投影门控替代单一激活函数：

$$\text{SwiGLU}(x) = \Big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\Big) W_{\text{down}}, \qquad \text{SiLU}(z) = z \cdot \sigma(z) = \frac{z}{1 + e^{-z}}$$

- **张量形状契约**：输入 `x: [B, T, d_model]`，权重 `w_gate, w_up: [d_model, d_ff]`，`w_down: [d_ff, d_model]`，输出 `[B, T, d_model]`。
- **参数量守恒背景**：相比标准 FFN（2 个矩阵 $2 \cdot d_{\text{model}} \cdot 4 d_{\text{model}} = 8 d_{\text{model}}^2$），SwiGLU 包含 3 个矩阵（$3 d_{\text{model}} d_{\text{ff}}$），因此 LLaMA 将隐藏维设为 $d_{\text{ff}} \approx \frac{8}{3} d_{\text{model}}$（并向上对齐至硬件友好倍数，如 128 或 256，以打满 TPU $128\times 128$ MXU 脉动阵列）。
- **单 Token 计算量推导**：每 Token 的 SwiGLU FLOPs 为三次矩阵乘之和：
  $$F_{\text{SwiGLU}} = 3 \times (2 \, d_{\text{model}} \, d_{\text{ff}}) = 6 \, d_{\text{model}} \, d_{\text{ff}}$$

{% details Problem 1 参考实现范式与高频排错点 %}

```python
import jax
import jax.numpy as jnp

def rms_norm(x: jnp.ndarray, weight: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    mean_sq = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
    normed = x_f32 * jax.lax.rsqrt(mean_sq + eps)
    return (normed * weight.astype(jnp.float32)).astype(orig_dtype)


def apply_rope(
    x: jnp.ndarray,          # [B, T, H_or_Hkv, D]
    positions: jnp.ndarray,  # [B, T]
    cos: jnp.ndarray,        # [max_seq_len, D // 2]
    sin: jnp.ndarray,        # [max_seq_len, D // 2]
) -> jnp.ndarray:
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    half = x_f32.shape[-1] // 2
    x1, x2 = x_f32[..., :half], x_f32[..., half:]

    # 查表 [B, T, D/2] -> 扩展头维 [B, T, 1, D/2]
    cos_p = cos[positions].astype(jnp.float32)[:, :, None, :]
    sin_p = sin[positions].astype(jnp.float32)[:, :, None, :]

    out1 = x1 * cos_p - x2 * sin_p
    out2 = x1 * sin_p + x2 * cos_p
    return jnp.concatenate([out1, out2], axis=-1).astype(orig_dtype)


def swiglu_mlp(
    x: jnp.ndarray,
    w_gate: jnp.ndarray,
    w_up: jnp.ndarray,
    w_down: jnp.ndarray,
) -> jnp.ndarray:
    gate = jax.nn.silu(x @ w_gate)
    up = x @ w_up
    return (gate * up) @ w_down
```

**高频排错检查表**：
1. **检查 `cos` / `sin` 表形状**：确认仓库 docstring 中预计算的 `cos`/`sin` 是 `[max_seq_len, D // 2]` 还是 `[max_seq_len, D]`；若为后者（重复拼接版），切片取 `[:, :half]` 即可。
2. **输出 dtype 必须与输入 `x` 一致**：`rms_norm` 与 `apply_rope` 内部提升至 `float32` 运算后，切记 `.astype(x.dtype)`，否则在 `bfloat16` Roofline 基准中会把激活全部意外升格为 `float32`，导致 HBM 带宽翻倍并触发黄金测试 dtype 断言失败。
3. **验证命令**：在 `hw_inference.ipynb` 中运行 `run_section(model, "1")`。

{% enddetails %}

---

## 3. Problem 2：静态形状 KV Cache 与左填充对齐（`model/kv_cache.py`）

在自回归解码中，每一步新生成 Token 都需要与历史所有 Token 的 Key/Value 做注意力交互。为了在 TPU/XLA 静态图架构下同时实现 **批量变长推理** 与 **零重编译**，Problem 2 引入两项核心机制：**左填充静态缓存布局** 与 **`dynamic_update_slice` 原地式函数更新**。

### 3.1 左填充静态 KV Cache 布局（$B = 2, P = 5, S = 8$）

假设批大小 $B = 2$，Prompt 批最大长度 $P = 5$，静态缓存总长度 $S = \text{max\_seq\_len} = 8$。其中序列 0 真实长度为 5，序列 1 真实长度为 3（左端补 2 个 PAD）。

```text
缓存物理槽位索引 s:     0      1      2      3      4   │   5      6      7
                      ├───────────────────────────────┤  ├───────────────────┤
                      │       Prefill 写入 [0, P)     │  │ Decode 写入 P + t │
                      │                               │  │  t=0    t=1   t=2 │
Seq 0 (真实长=5):     [t0]   [t1]   [t2]   [t3]   [t4]  │  [d0]   [d1]  [d2]
  valid_mask:          T      T      T      T      T    │   T      T     T
  RoPE position:       0      1      2      3      4    │   5      6     7
                                                        │
Seq 1 (真实长=3):    [PAD]  [PAD]   [t0]   [t1]   [t2]  │  [d0]   [d1]  [d2]
  valid_mask:          F      F      T      T      T    │   T      T     T
  RoPE position:       0*     0*     0      1      2    │   3      4     5
                                                        ▲
                                         所有序列的最后一个真实 Prompt Token
                                         均对齐于槽位 P - 1 = 4，
                                         故第 t 步 Decode 统一写入 cache_index = P + t！
```
*(注：Seq 1 槽位 0、1 的 RoPE 位置截断为 `0*`，因 `valid_mask = False`，它们在注意力计算中会被完全掩码屏蔽，绝不影响任何后续有效 Token。)*

**为何选择左填充（Left-Padding）而非右填充（Right-Padding）？**
- 若使用右填充，Seq 0 的下一写入槽位是 5，Seq 1 的下一写入槽位是 3——不同序列在同一解码步需要写入**不同索引**，迫使张量更新退化为昂贵的非规则 Scatter，且 Prefill 结束时提取每个序列的末位 logits 也必须按不同下标 Gather。
- 采用**左填充**后，所有序列的末尾真实 Token 齐平于 `P - 1`，因此：
  1. Prefill 末位 logits 统一取 `logits[:, -1, :]`；
  2. Decode 第 $t$ 步所有序列**共享同一个标量写入偏移** `cache_index = P + t`，一条规则的 `dynamic_update_slice` 即可批量写入整个 Batch；
  3. 序列长度差异仅体现在各自独立的标量 RoPE `positions`（Seq 0 为 `5, 6, 7`，Seq 1 为 `3, 4, 5`）以及初始化的 `cache_valid_mask`（前 `P - L_b` 位为 `False`）。

### 3.2 `init_kv_cache` 与静态显存预算推导

`init_kv_cache(config, batch_size, max_seq_len, dtype=jnp.float32)` 为模型全部 $L$ 层预先分配全零静态缓冲，每层包含形状为 `[B, max_seq_len, H_kv, D]` 的 `k` 与 `v` 两个张量（通常封装为 PyTree，例如 `LayerKVCache(k, v)` 的列表或元组，具体容器类型与仓库既有定义对齐）。

单层静态 KV Cache 的字节开销及全模型总显存为：

$$M_{\text{KV, static}} = \underbrace{2}_{\text{K 与 V}} \times L \times B \times S_{\max} \times H_{\text{kv}} \times D \times b_{\text{elem}}$$

其中 $b_{\text{elem}} = 2$（`bfloat16`）或 $4$（`float32`）。

<div class="interactive-widget"><div data-widget="llmsys-kv-paged"></div></div>

> **动手探索 · 静态 KV 预分配与 GQA 显存杠杆**：
> 1. 固定可用 KV 显存为 `12 GB`（接近单颗 TPU v5e 的 16 GB HBM 扣除模型权重后的可用额度），将 **GQA KV Heads** 从 `32`（标准 MHA）下拉至 `8`（Llama-3-8B 4:1 GQA）再到 `2`（16:1 GQA），观察单请求 KV Cache 线性缩小 $4\times \to 16\times$、最大并发批大小同比暴增的趋势。
> 2. 将 **平均序列长度** 拉升至 `16384` 与 `32768`，体会长上下文下静态按 `max_seq_len` 预分配（本作业单机简洁方案）与 [Lecture 20：PagedAttention](../lec20-pagedattention/) 按 16-token Block 动态分页之间的显存碎片权衡。

### 3.3 `update_kv_cache` 与 XLA 零重编译机制

`update_kv_cache(layer_cache, k_new, v_new, cache_index)` 必须将形状为 `[B, T, H_kv, D]` 的新键值对函数式地写入序列维槽位 `[cache_index, cache_index + T)`，且**在 `cache_index` 随解码步变化时绝不触发 XLA 重编译**。

<div class="formula-card">
<div class="box-label">编译机制剖析 · 为何 Python 切片会失败而 dynamic_update_slice 仅编译一次</div>

对比两种看似等价的 JAX 写法：

| 写法 | 代码形式 | 在 `@jax.jit` 下的行为 | 编译次数（解码 $G$ 步） |
| :--- | :--- | :--- | :---: |
| **错误写法 A（动态 Python 切片）** | `k.at[:, cache_index:cache_index+T, :, :].set(k_new)` | 直接抛出 `TracerIntegerConversionError`（切片起止点不能是 Tracer） | 编译报错 |
| **错误写法 B（静态 `cache_index`）** | 标记 `static_argnames=("cache_index",)` 后用上式 | 每个不同的 `cache_index` 视作不同编译签名，强制重新 Trace + Compile | $G$ 次（严重超时） |
| **正确写法（动态切片原语）** | `jax.lax.dynamic_update_slice(k, k_new, (0, cache_index, 0, 0))` | 更新块大小 `T = k_new.shape[1]` 在编译期静态固定，起始索引 `cache_index` 作为运行时 Tracer 标量传入单条 HLO `dynamic-update-slice` 指令 | **1 次（Single-Trace）** |

在 XLA HLO 后端，只要输入/输出绑定了相同的缓冲区生命周期（或处于 `jax.lax.scan` 的 carry 中），XLA 会自动对 `dynamic-update-slice` 启用 **In-Place Buffer Aliasing**，避免真正拷贝整个 `[B, S, H_kv, D]` 缓存张量。

</div>

{% details Problem 2 参考实现范式与排错清单 %}

```python
from typing import NamedTuple
import jax
import jax.numpy as jnp

class LayerKVCache(NamedTuple):
    k: jnp.ndarray  # [B, max_seq_len, H_kv, D]
    v: jnp.ndarray  # [B, max_seq_len, H_kv, D]


def init_kv_cache(config, batch_size: int, max_seq_len: int, dtype=jnp.float32):
    shape = (batch_size, max_seq_len, config.num_kv_heads, config.head_dim)
    return tuple(
        LayerKVCache(
            k=jnp.zeros(shape, dtype=dtype),
            v=jnp.zeros(shape, dtype=dtype),
        )
        for _ in range(config.num_layers)
    )


def update_kv_cache(
    layer_cache: LayerKVCache,
    k_new: jnp.ndarray,   # [B, T, H_kv, D]
    v_new: jnp.ndarray,   # [B, T, H_kv, D]
    cache_index: int,     # 标量 int 或 0-D int32 JAX Tracer
) -> LayerKVCache:
    # 保证写入值与缓存 dtype 一致，避免 dynamic_update_slice 报 dtype mismatch
    k_upd = k_new.astype(layer_cache.k.dtype)
    v_upd = v_new.astype(layer_cache.v.dtype)
    start_indices = (0, cache_index, 0, 0)
    k_out = jax.lax.dynamic_update_slice(layer_cache.k, k_upd, start_indices)
    v_out = jax.lax.dynamic_update_slice(layer_cache.v, v_upd, start_indices)
    return LayerKVCache(k=k_out, v=v_out)
```

**排错清单**：
1. **核对缓存容器类型与维度顺序**：先查看 `model/kv_cache.py` 已有数据结构定义（如 `LayerKVCache` 的字段名是 `k`/`v` 还是 `key`/`value`，张量布局是 `[B, S, H_kv, D]` 还是 `[B, H_kv, S, D]`），相应调整 `start_indices` 中 `cache_index` 所在的轴位置！
2. **Dtype 严格一致**：`jax.lax.dynamic_update_slice` 要求 `operand` 与 `update` 具有完全相同的 `dtype`，否则 XLA 立即报错。显式 `.astype(layer_cache.k.dtype)` 可杜绝 `float32`/`bfloat16` 混用异常。
3. **验证命令**：在 `hw_inference.ipynb` 中运行 `run_section(model, "2")`。

{% enddetails %}

---

## 4. Problem 3：因果有效掩码与零复制 GQA（`model/attention.py`）

当 KV Cache 被静态预分配至 `max_seq_len` 后，缓存中同时混杂着三类槽位：**左填充 PAD 槽位**、**已写入的历史/当前有效槽位** 以及 **尚未写入的未来全零槽位**。Problem 3 负责精确屏蔽非法槽位，并在不复制 KV Cache 的前提下执行 Grouped-Query Attention。

### 4.1 `make_attention_mask(cache_valid_mask, cache_index, query_len)`

构造形状为 `[B, 1, T, S]`（其中 $T = \text{query\_len}$，$S = \text{cache\_valid\_mask.shape}[1]$）的布尔注意力掩码，使得位置 `(b, 0, t, s)` 为 `True` 当且仅当同时满足两个条件：

1. **有效性约束**：键槽位 $s$ 对应真实非 PAD Token，即 `cache_valid_mask[b, s] == True`；
2. **因果性约束**：查询步 $t \in \{0, \dots, T-1\}$ 所处的物理缓存位置为 $\text{cache\_index} + t$，只能看见不晚于自身的键槽位：
   $$s \le \text{cache\_index} + t$$

合并写为布尔表达式：

$$\text{mask}[b, 0, t, s] = \text{cache\_valid\_mask}[b, s] \;\land\; \big(s \le \text{cache\_index} + t\big)$$

**两种推理阶段下的行为自动统一**：
- **Prefill 阶段（`cache_index = 0, T = P`）**：
  - `cache_valid_mask` 在 `[0, P)` 处为 `prompt_mask`，在 `[P, S)` 处为 `False`；
  - 因果条件 `s <= t` 给出标准下三角矩阵，与 `cache_valid_mask` 相与后，自动同时屏蔽左端 PAD 槽位、右侧未来 Prompt Token 以及 `[P, S)` 空闲缓存槽位。
- **Decode 阶段（`cache_index = P + step, T = 1`）**：
  - 在进入注意力之前，`cache_valid_mask[:, cache_index]` 已更新为 `True`；
  - 因果条件 `s <= cache_index` 允许当前单 Token 查询看到 `0 .. cache_index` 中的所有有效历史与自身，屏蔽所有左端 PAD 以及 `[cache_index + 1, S)` 尚未写入的槽位。
- **静态图兼容性**：`query_len` 在编译期为静态常量（Prefill 时为 $P$，Decode 时为 $1$），`cache_index` 可以是运行时 Tracer 标量；利用 `q_pos = cache_index + jnp.arange(query_len)[:, None]` 与 `k_pos = jnp.arange(max_seq_len)[None, :]` 直接广播比较，**全程零重编译**。

### 4.2 `gqa_attention(q, k_cache, v_cache, attn_mask)`：零复制分组视图与算术强度推导

标准多头注意力（MHA）中 $H = H_{\text{kv}}$，而 LLaMA 的 **Grouped-Query Attention（GQA）** 令 $H = G \cdot H_{\text{kv}}$（例如作业图示 $H = 4, H_{\text{kv}} = 2, G = H / H_{\text{kv}} = 2$），每 $G$ 个 Query 头共享同一组 Key/Value 头：

```text
Query 头分组视图:  q       [B, T, H, D]  ──reshape──►  [B, T, H_kv, G, D]
                                                                │    ▲
                                                 无需 repeat!   │    │ 组内 G 个 Q 头
                                                 直接共享读取   ▼    │ 复用同一 KV 头
Key/Value 静态缓存: k_cache [B, S, H_kv, D]  ───────────────────┘    │
                   v_cache [B, S, H_kv, D]  ─────────────────────────┘
```

缩放点积注意力公式：

$$\text{Attn}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{D}} + M\right) V$$

- **零复制实现**：切忌对 `k_cache` 和 `v_cache` 调用 `jnp.repeat(..., G, axis=2)`——那会在 HBM 中把长达 `max_seq_len` 的整个 KV Cache 复制扩大 $G$ 倍，彻底破坏 GQA 节省带宽的初衷！正确做法是仅将维度极小的 `q`（Decode 时 $T=1$）reshape 为 `[B, T, H_kv, G, D]`，再通过 `jnp.einsum` 直接沿共享维度 `H_kv`（记为下标 `k`）和 `D`（记为 `d`）计算：
  - 注意力分数：`scores = jnp.einsum("btkgd,bskd->bkgts", q_grouped, k_cache)`（对应形状 `[B, H_kv, G, T, S]`），除以 $\sqrt{D}$；
  - 将 `attn_mask`（形状 `[B, 1, T, S]`）扩展一维为 `[B, 1, 1, T, S]` 以广播至 `[B, H_kv, G, T, S]`；
  - 在 `float32` 中施加掩码并执行 `jax.nn.softmax(masked_scores, axis=-1)`；
  - 聚合输出：`out = jnp.einsum("bkgts,bskd->btkgd", probs, v_cache)`，再 reshape 回 `[B, T, H, D]`。

<div class="formula-card">
<div class="box-label">核心推导 · GQA 如何将 Decode 注意力算术强度放大 G 倍</div>

考虑单层 Decode（$T = 1$），批大小 $B$，当前有效上下文长度 $S$，精度为 `bfloat16`（2 Bytes/元素）：

1. **注意力算力（FLOPs）**：每个 Query 头与 $S$ 个 Key 做点积（$2 S D$ FLOPs），再对 $S$ 个 Value 加权求和（$2 S D$ FLOPs），总计 $4 S D$ FLOPs/头。全 Batch 共 $B \cdot H$ 个 Query 头：
   $$F_{\text{attn}} = 4 \, B \, H \, S \, D$$
2. **HBM 访存量（Bytes）**：在零复制 GQA 下，每个序列只需从 HBM 读入 $H_{\text{kv}}$ 个 K 头和 $H_{\text{kv}}$ 个 V 头（忽略极小的 $Q$ 与输出）：
   $$V_{\text{attn}} = 2 \times 2 \times B \, H_{\text{kv}} \, S \, D = 4 \, B \, H_{\text{kv}} \, S \, D\;\text{Bytes}$$
3. **Decode 注意力算术强度**：
   $$\text{AI}_{\text{attn, decode}} = \frac{F_{\text{attn}}}{V_{\text{attn}}} = \frac{4 B H S D}{4 B H_{\text{kv}} S D} = \frac{H}{H_{\text{kv}}} = G\;\text{FLOP/Byte}$$

**关键结论**：
- 注意力计算中，不同请求的 KV Cache 彼此独立，因此增大批大小 $B$ **无法**像线性层那样提升注意力的算术强度（分子分母的 $B$ 相互抵消）！
- 在标准 MHA（$G = 1$）下，注意力算术强度被死死钉在 **$1\;\text{FLOP/Byte}$**，远远低于 TPU v5e 的 $240\;\text{FLOP/Byte}$ 屋顶线拐点。
- GQA 通过让 $G$ 个 Query 头复用同一份 HBM 中的 KV 向量，直接把注意力算术强度放大 **$G$ 倍**，同时将 KV Cache 显存占用与 HBM 读取流量同步压缩 **$G$ 倍**。

</div>

{% details Problem 3 参考实现范式与全掩码 NaN 陷阱 %}

```python
import jax
import jax.numpy as jnp

def make_attention_mask(
    cache_valid_mask: jnp.ndarray,  # [B, S] (bool)
    cache_index: int,               # int 或 0-D int32 Tracer
    query_len: int,                 # 静态编译期整数 T
) -> jnp.ndarray:
    max_seq_len = cache_valid_mask.shape[1]
    # 查询槽位: [T, 1], 键槽位: [1, S]
    q_positions = cache_index + jnp.arange(query_len, dtype=jnp.int32)[:, None]
    k_positions = jnp.arange(max_seq_len, dtype=jnp.int32)[None, :]
    causal_mask = k_positions <= q_positions                     # [T, S]
    valid_mask = cache_valid_mask[:, None, None, :]              # [B, 1, 1, S]
    return valid_mask & causal_mask[None, None, :, :]            # [B, 1, T, S]


def gqa_attention(
    q: jnp.ndarray,          # [B, T, H, D]
    k_cache: jnp.ndarray,    # [B, S, H_kv, D]
    v_cache: jnp.ndarray,    # [B, S, H_kv, D]
    attn_mask: jnp.ndarray,  # [B, 1, T, S] (bool)
) -> jnp.ndarray:
    orig_dtype = q.dtype
    B, T, H, D = q.shape
    H_kv = k_cache.shape[2]
    G = H // H_kv

    # 零复制分组: [B, T, H_kv, G, D]
    q_grouped = q.reshape(B, T, H_kv, G, D)

    # 在 float32 中计算缩放注意力分数与 Softmax，保证数值稳定
    scale = 1.0 / jnp.sqrt(jnp.array(D, dtype=jnp.float32))
    scores = jnp.einsum(
        "btkgd,bskd->bkgts",
        q_grouped.astype(jnp.float32),
        k_cache.astype(jnp.float32),
    ) * scale

    mask_5d = attn_mask[:, :, None, :, :]  # [B, 1, 1, T, S]
    # 使用大负数（如 -1e30）而非 -inf，避免左填充 PAD 查询行出现全 False 导致 0/0 = NaN
    neg_large = jnp.array(-1e30, dtype=jnp.float32)
    masked_scores = jnp.where(mask_5d, scores, neg_large)

    probs = jax.nn.softmax(masked_scores, axis=-1)
    # 若该查询行完全无有效键（例如左填充 PAD 位置），显式清零概率防止泄漏
    probs = jnp.where(mask_5d, probs, 0.0)

    out = jnp.einsum("bkgts,bskd->btkgd", probs, v_cache.astype(jnp.float32))
    # 还原为 [B, T, H, D]（若仓库 docstring 要求合并头维，则改为 reshape(B, T, H * D)）
    return out.reshape(B, T, H, D).astype(orig_dtype)
```

**为什么左填充 PAD 行极易触发 `NaN`？**
在 Prefill 阶段，考虑序列 1 的左填充槽位 $t = 0$（对应 `prompt_mask = [0, 0, 1, 1, 1]`）。其因果区间仅包含 $s \le 0$，而 `cache_valid_mask[1, 0] == False`——这导致第 $t = 0$ 行的掩码**全部为 `False`**！
- 如果用 `-jnp.inf` 填充，则 `softmax([-inf, -inf, ...])` 计算 `exp(-inf - (-inf)) = exp(NaN) = NaN`！尽管该行是 PAD，但在后续 `bfloat16` 测试或梯度/全张量校验中，单个 `NaN` 可能污染检查断言。
- 使用有限大负数（如 `-1e30`）配合 `jnp.where(mask_5d, probs, 0.0)`，全 `False` 行在 `softmax` 时得到有限值，随后立即被置为精确的 `0.0`，彻底根除 `NaN`。
- **验证命令**：在 `hw_inference.ipynb` 中运行 `run_section(model, "3")`。

{% enddetails %}

---

## 5. Problem 4：Transformer Block、Prefill 与 Decode（`model/transformer.py`）

Problem 4 将前三个模块组装为完整的 Pre-norm LLaMA 解码器，并拆出两条执行路径：一次性并行吞吐整段 Prompt 的 **`prefill`**，以及每次推进单个 Token 的 **`decode_step`**。

### 5.1 `transformer_block(...)`：Pre-norm LLaMA 残差数据流

```text
输入 x: [B, T, d_model]
  │
  ├──────────────────────────────────────────────┐  (残差通路 1)
  ▼                                              │
RMSNorm(x, attn_norm_w)                          │
  ├──► Q = h @ W_q  -> reshape [B, T, H, D]    ──► apply_rope(Q, positions, cos, sin)
  ├──► K = h @ W_k  -> reshape [B, T, H_kv, D] ──► apply_rope(K, positions, cos, sin) ──┐
  └──► V = h @ W_v  -> reshape [B, T, H_kv, D] ─────────────────────────────────────────┤
                                                                                        ▼
                                                         new_layer_cache = update_kv_cache(layer_cache, K, V, cache_index)
                                                                                        │
  ┌─────────────────────────────────────────────────────────────────────────────────────┘
  ▼
attn_out = gqa_attention(Q, new_layer_cache.k, new_layer_cache.v, attn_mask)   # [B, T, H, D]
  ▼
proj_out = attn_out.reshape(B, T, H * D) @ W_o                                  # [B, T, d_model]
  │                                                                             │
  ▼─────────────────────────────────────────────(+)◄────────────────────────────┘
h_mid: [B, T, d_model]
  │
  ├──────────────────────────────────────────────┐  (残差通路 2)
  ▼                                              │
RMSNorm(h_mid, ffn_norm_w)                       │
  ▼                                              │
mlp_out = swiglu_mlp(h_norm, W_gate, W_up, W_down)
  │                                              │
  ▼─────────────────────────────────────────────(+)◄────────────────────────────┘
输出 (out: [B, T, d_model], new_layer_cache: LayerKVCache)
```

<div class="intuition-box">
<div class="box-label">关键执行顺序 · RoPE 必须先于 KV Cache 写入</div>

`apply_rope` 必须作用在 **写入 KV Cache 之前的 `K`**（与 `Q` 同步施加），而不是把未旋转的原始 `K` 存进缓存。原因有二：
1. 每条序列的每个历史 Token 在写入那一刻其绝对位置 $p$ 就已唯一确定，存入旋转后的 `K_rot` 后，未来成百上千步 Decode 无需重复对全历史 Key 再算 RoPE；
2. Value 向量 `V` **不施加 RoPE**，直接写入 `layer_cache.v`。

</div>

### 5.2 `prefill(params, prompt_ids, prompt_mask, config, max_seq_len, cos, sin)`

Prefill 接收左填充的批 Prompt（`prompt_ids: [B, P]`、`prompt_mask: [B, P]`），执行以下五个确定性步骤：

1. **初始化静态缓存与有效掩码**：
   - `cache = init_kv_cache(config, B, max_seq_len, dtype=compute_dtype)`；
   - `cache_valid_mask = jnp.zeros((B, max_seq_len), dtype=jnp.bool_)`，并将前 $P$ 列写入 `prompt_mask.astype(jnp.bool_)`。
2. **推导每条序列独立的 RoPE 位置（核心数学）**：
   给定二值左填充掩码 $m_{b, i} \in \{0, 1\}$（左侧若干 0 后紧跟右侧连续 1），真实 Token 的从 0 起始递增位置为：
   $$\text{positions}[b, i] = \max\!\left(\sum_{j=0}^{i} m_{b, j} - 1,\; 0\right) = \operatorname{clip}\!\big(\operatorname{cumsum}(m_b) - 1,\; 0\big)$$
   同时，每条序列在进入第一步 Decode 时的下一个 RoPE 位置为该序列的真实 Prompt 长度：
   $$\text{next\_positions}[b] = \sum_{j=0}^{P-1} m_{b, j} \in \mathbb{Z}_{\ge 0}$$
   *算例校验*：若 `prompt_mask[1] = [0, 0, 1, 1, 1]`，则 `cumsum = [0, 0, 1, 2, 3]`，减 1 后裁剪下界 0 得 `positions[1] = [0, 0, 0, 1, 2]`，`next_positions[1] = 3`——与无填充单条序列 `[t0, t1, t2]` 的位置序列 `[0, 1, 2]` 和下一步位置 `3` 完全吻合！
3. **构造 Prefill 因果有效掩码**：`attn_mask = make_attention_mask(cache_valid_mask, cache_index=0, query_len=P)`。
4. **词嵌入与逐层前向**：查表 `x = params.embed_tokens[prompt_ids]`（形状 `[B, P, d_model]`），依次流经全部 $L$ 层 `transformer_block`（每层均传入 `cache_index=0`，将 K/V 写入 `[0, P)`）。
5. **末位归一化与词表投影**：施加最终 `rms_norm(x, params.final_norm_weight)` 并乘以 `lm_head` 得到 logits（注意核对仓库 `prefill` 返回的是末位 `[B, V]` 还是全序列 `[B, P, V]`——因左填充把每条序列最后真实 Token 对齐到 `P - 1`，取 `[:, -1, :]` 即可获得每条序列预测首个生成 Token 的 logits）。

### 5.3 `decode_step(params, token_ids, positions, cache, cache_valid_mask, cache_index, cos, sin, config)`

`decode_step` 执行单步自回归推理（$T = 1$）：

1. **统一形状**：若输入 `token_ids` 为 `[B]`、`positions` 为 `[B]`，先扩维为 `[B, 1]`；
2. **激活当前缓存槽位有效位**：将 `cache_valid_mask` 在 `cache_index` 处全部置为 `True`：
   ```python
   # 使用 dynamic_update_slice 或标量索引 .at[:, cache_index].set(True) 均兼容 XLA 单次编译
   ones_col = jnp.ones((B, 1), dtype=jnp.bool_)
   cache_valid_mask = jax.lax.dynamic_update_slice(cache_valid_mask, ones_col, (0, cache_index))
   ```
   *(必须先更新 `cache_valid_mask` 再调用 `make_attention_mask`，否则当前新写入槽位 `cache_index` 自身会被掩码屏蔽！)*
3. **构造单步掩码**：`attn_mask = make_attention_mask(cache_valid_mask, cache_index, query_len=1)`（形状 `[B, 1, 1, S]`）。
4. **词嵌入 + 逐层 `transformer_block` + Final RMSNorm + `lm_head`**：写入新 K/V 至单一槽位 `cache_index`，返回下一步词表 logits（`[B, V]`）、更新后的 `cache` 以及更新后的 `cache_valid_mask`。

### 5.4 Prefill 与 Decode 系统画像对比

| 维度 | Prefill 阶段 (`T = P`) | Decode 阶段 (`T = 1`) |
| :--- | :--- | :--- |
| **线性投影形态** | 矩阵-矩阵乘（GEMM）：`[B·P, d] @ [d, d']` | 窄矩阵乘（GEMV / 小 Batch GEMM）：`[B, d] @ [d, d']` |
| **权重算术强度（BF16）** | $\text{AI} \approx B \cdot P\;\text{FLOP/Byte}$ | $\text{AI} \approx B\;\text{FLOP/Byte}$ |
| **TPU v5e 性能瓶颈** | 当 $B \cdot P > 240$ 时进入 **MXU 计算受限** | $B \in \{1, 4, 16, 32\} \ll 240$，深度 **HBM 带宽受限** |
| **主要性能指标** | TTFT（首字延迟，Time To First Token） | TPOT（每生成 Token 延迟）与吞吐（`tok/s`） |
| **KV Cache 访问模式** | 写入 `[0, P)` 连续块，注意力读取自身 `[0, P)` | 仅写入单槽位 `cache_index`，但需**读取全部历史 `[0, cache_index]`** |

{% details Problem 4 参考实现范式与左填充等价性自查 %}

```python
def transformer_block(
    x, layer_params, layer_cache, positions, cos, sin, cache_index, attn_mask, config
):
    B, T, _ = x.shape
    # 1. Pre-norm + Attention
    h = rms_norm(x, layer_params.attn_norm, config.rms_norm_eps)
    q = (h @ layer_params.w_q).reshape(B, T, config.num_heads, config.head_dim)
    k = (h @ layer_params.w_k).reshape(B, T, config.num_kv_heads, config.head_dim)
    v = (h @ layer_params.w_v).reshape(B, T, config.num_kv_heads, config.head_dim)

    q = apply_rope(q, positions, cos, sin)
    k = apply_rope(k, positions, cos, sin)

    new_layer_cache = update_kv_cache(layer_cache, k, v, cache_index)
    attn_out = gqa_attention(q, new_layer_cache.k, new_layer_cache.v, attn_mask)
    x = x + (attn_out.reshape(B, T, config.num_heads * config.head_dim) @ layer_params.w_o)

    # 2. Pre-norm + SwiGLU MLP
    h_mlp = rms_norm(x, layer_params.ffn_norm, config.rms_norm_eps)
    x = x + swiglu_mlp(h_mlp, layer_params.w_gate, layer_params.w_up, layer_params.w_down)
    return x, new_layer_cache


def prefill(params, prompt_ids, prompt_mask, config, max_seq_len, cos, sin):
    B, P = prompt_ids.shape
    mask_bool = prompt_mask.astype(jnp.bool_)
    # 独立 RoPE 位置与下一步起始位置
    positions = jnp.maximum(jnp.cumsum(mask_bool.astype(jnp.int32), axis=1) - 1, 0)
    next_positions = jnp.sum(mask_bool.astype(jnp.int32), axis=1)

    x = params.embed_tokens[prompt_ids]
    cache = init_kv_cache(config, B, max_seq_len, dtype=x.dtype)

    cache_valid_mask = jnp.zeros((B, max_seq_len), dtype=jnp.bool_)
    cache_valid_mask = jax.lax.dynamic_update_slice(cache_valid_mask, mask_bool, (0, 0))
    attn_mask = make_attention_mask(cache_valid_mask, cache_index=0, query_len=P)

    new_cache = []
    for layer_params, layer_cache in zip(params.layers, cache):
        x, updated_lc = transformer_block(
            x, layer_params, layer_cache, positions, cos, sin, 0, attn_mask, config
        )
        new_cache.append(updated_lc)

    x = rms_norm(x, params.final_norm, config.rms_norm_eps)
    # 仅取最后真实位置 P - 1（若 docstring 要求返回全序列 [B, P, V]，则不切片直接投影）
    logits = x[:, -1, :] @ params.lm_head
    return logits, tuple(new_cache), cache_valid_mask, next_positions


def decode_step(
    params, token_ids, positions, cache, cache_valid_mask, cache_index, cos, sin, config
):
    B = token_ids.shape[0]
    tok_2d = token_ids[:, None] if token_ids.ndim == 1 else token_ids
    pos_2d = positions[:, None] if positions.ndim == 1 else positions

    # 先将当前 cache_index 槽位标记为有效，再生成掩码
    cache_valid_mask = jax.lax.dynamic_update_slice(
        cache_valid_mask, jnp.ones((B, 1), dtype=jnp.bool_), (0, cache_index)
    )
    attn_mask = make_attention_mask(cache_valid_mask, cache_index, query_len=1)

    x = params.embed_tokens[tok_2d]  # [B, 1, d_model]
    new_cache = []
    for layer_params, layer_cache in zip(params.layers, cache):
        x, updated_lc = transformer_block(
            x, layer_params, layer_cache, pos_2d, cos, sin, cache_index, attn_mask, config
        )
        new_cache.append(updated_lc)

    x = rms_norm(x, params.final_norm, config.rms_norm_eps)
    logits = (x[:, 0, :] @ params.lm_head)  # [B, V]
    return logits, tuple(new_cache), cache_valid_mask
```

**自查要点**：
1. 核对 `params` 字段名（例如 `embed_tokens` / `w_tok`、`lm_head` 是否与嵌入矩阵共享权重即 weight tying：`params.embed_tokens.T`）以及 `prefill` 返回的 `logits` 形状约定（`[B, V]` 还是 `[B, P, V]`）。
2. 验证 `decode_step` 单次追踪：用 `@jax.jit` 包裹后以 `cache_index = 5, 6, 7` 连续调用，应仅触发 **1 次** Python trace。
3. **验证命令**：在 `hw_inference.ipynb` 中运行 `run_section(model, "4")`。

{% enddetails %}

---

## 6. Problem 5：采样策略与 `jax.lax.scan` 批生成引擎（`model/generate.py`）

Problem 5 把 `prefill`、`decode_step` 和采样器组装成完整的 JIT 编译批生成接口，要求满足严苛的编译、随机性与批等价契约。

### 6.1 `sample_next_token(logits, rng_key, temperature=0.0, top_k=0)`

- **输入/输出契约**：`logits: [B, V]` $\to$ `next_token: [B]`（强制 `int32`）。
- **分支语义**：
  1. **贪婪解码（`temperature <= 0.0`）**：确定性取最大值索引 `jnp.argmax(logits, axis=-1).astype(jnp.int32)`，忽略 `rng_key` 与 `top_k`。
  2. **温度缩放随机采样（`temperature > 0.0`）**：
     - 当 `0 < top_k < V` 时，仅保留每行前 `top_k` 高的 logits，其余词表位置屏蔽为 $-\infty$：
       $$\tilde{\ell}_{b, v} = \begin{cases} \ell_{b, v} / \tau, & \ell_{b, v} \ge \ell_{b, (k)} \\ -\infty, & \ell_{b, v} < \ell_{b, (k)} \end{cases}$$
       其中 $\ell_{b, (k)}$ 为第 $b$ 行第 $k$ 大的 logit（通过 `top_vals, _ = jax.lax.top_k(logits, top_k)` 取 `kth = top_vals[:, -1:]` 获得，相比对全词表排序 $O(V \log V)$ 更高效）。
     - 当 `top_k <= 0` 或 `top_k >= V` 时，直接计算 $\tilde{\ell} = \ell / \tau$；
     - 调用 `jax.random.categorical(rng_key, scaled_logits, axis=-1).astype(jnp.int32)` 完成 Gumbel-Max 类别采样。

<div class="intuition-box">
<div class="box-label">采样细节 · 为什么 Top-k 过滤可在除以 temperature 前后等价进行，但必须在 float32 中执行</div>

由于 $\tau = \text{temperature} > 0$ 是严格正标量，缩放不改变任意两个 logits 的大小次序；但若输入 `logits` 为 `bfloat16`，直接除以极小温度（如 $\tau = 0.1$）可能造成上溢，且 `jax.random.categorical` 内部使用 `float32` Gumbel 噪声。先将 `logits` 转为 `jnp.float32`，再做 Top-$k$ 阈值屏蔽与温度缩放，可彻底避免数值失真。

此外，当多个词元恰好与第 $k$ 大 logit 数值相等时，`logits >= kth` 掩码法与直接对 `top_k` 索引空间采样在极少数并列边界上可能略有差异；若要严格只从 `jax.lax.top_k` 返回的恰好 $k$ 个候选中采样，可直接对 `top_vals / temperature` 调 `jax.random.categorical`，再用 `jnp.take_along_axis(top_indices, sampled[:, None], axis=-1).squeeze(-1)` 还原词表 ID——既更快（只在长度 $k$ 而非全词表 $V$ 上做 Gumbel-Max）又严格无并列歧义！

</div>

### 6.2 `generate(...)` 与 `jax.lax.scan` 状态机设计

- **函数签名与静态参数契约**：
  ```python
  @functools.partial(
      jax.jit,
      static_argnames=("config", "max_new_tokens", "temperature", "top_k"),
  )
  def generate(
      params, prompt_ids, prompt_mask, config, max_new_tokens, rng_key,
      temperature=0.0, top_k=0,
  ):
  ```
  四个静态参数缺一不可：`config` 决定层数与头数循环展开、`max_new_tokens` 决定静态 `max_seq_len = P + max_new_tokens` 及 `scan` 长度、`temperature` 与 `top_k` 让采样分支和 `lax.top_k` 的 $k$ 在编译期静态折叠。
- **精确处理 `max_new_tokens == 1` 与首步拼接**：
  - `prefill` 结束时已经产出了第 1 个新 Token 对应的 logits，采样得到 `first_token: [B]`（占用输出序列的第 0 位）；
  - 剩余需要通过 `decode_step` 生成的 Token 数为 `num_decode_steps = max_new_tokens - 1`；
  - 若 `max_new_tokens == 1`：直接返回 `first_token[:, None]`（不进入额外解码步，避免无意义冗余前向）；
  - 若 `max_new_tokens > 1`：启动 `jax.lax.scan(scan_body, init_carry, xs=None, length=max_new_tokens - 1)`，每步用 `cur_token` 跑 `decode_step` 写入 `cache_index`、采样 `next_token`，并将 `next_token` 作为该步输出 `y`；最终 `scan` 返回形状 `[max_new_tokens - 1, B]`，转置为 `[B, max_new_tokens - 1]` 后与 `first_token[:, None]` 沿 `axis=1` 拼接，输出 `[B, max_new_tokens]`（`int32`，不含 Prompt）。
- **每步 PRNG 密钥分裂**：
  - 首步采样前先 `rng_key, first_key = jax.random.split(rng_key)`；
  - `scan_body` 内部每步执行 `rng_key, step_key = jax.random.split(rng_key)`，把 `step_key` 传给 `sample_next_token`，把新的 `rng_key` 放回 `carry`。切忌在循环中复用同一个 `rng_key`（会导致每步使用完全相同的 Gumbel 噪声序列）。
- **左填充批等价性保证**：
  在贪婪采样下，对任意一条序列，无论它单独以 `B = 1` 无填充运行，还是混入 `B > 1` 的左填充批次中运行，生成的每一个 Token 都必须**逐位完全一致**。这同时检验了前面全部 4 道题的正确性：
  1. `prefill` 中 `positions` 与 `next_positions` 对 PAD 的精确剔除；
  2. `make_attention_mask` 对 PAD 键槽位的彻底屏蔽；
  3. `gqa_attention` 无 `NaN` 泄漏；
  4. `decode_step` 同步递增标量 `cache_index += 1` 与向量 `positions += 1`。

{% details Problem 5 参考实现范式与静态图避坑指南 %}

```python
import functools
import jax
import jax.numpy as jnp

def sample_next_token(
    logits: jnp.ndarray,   # [B, V]
    rng_key: jax.Array,
    temperature: float = 0.0,
    top_k: int = 0,
) -> jnp.ndarray:
    if temperature <= 0.0:
        return jnp.argmax(logits, axis=-1).astype(jnp.int32)

    logits_f32 = logits.astype(jnp.float32)
    vocab_size = logits_f32.shape[-1]
    if 0 < top_k < vocab_size:
        # 直接在 top_k 候选集内采样，兼顾 O(k) 采样效率与严格 k 个候选语义
        top_vals, top_idx = jax.lax.top_k(logits_f32, top_k)     # [B, k]
        sampled_local = jax.random.categorical(
            rng_key, top_vals / temperature, axis=-1
        )                                                        # [B]
        sampled = jnp.take_along_axis(
            top_idx, sampled_local[:, None], axis=-1
        ).squeeze(-1)
        return sampled.astype(jnp.int32)

    return jax.random.categorical(
        rng_key, logits_f32 / temperature, axis=-1
    ).astype(jnp.int32)


@functools.partial(
    jax.jit,
    static_argnames=("config", "max_new_tokens", "temperature", "top_k"),
)
def generate(
    params,
    prompt_ids: jnp.ndarray,    # [B, P]
    prompt_mask: jnp.ndarray,   # [B, P]
    config,
    max_new_tokens: int,
    rng_key: jax.Array,
    temperature: float = 0.0,
    top_k: int = 0,
) -> jnp.ndarray:
    B, P = prompt_ids.shape
    max_seq_len = P + max_new_tokens
    cos, sin = precompute_rope_freqs(max_seq_len, config.head_dim, config.rope_theta)

    # 1. Prefill: 填充 KV Cache [0, P)
    logits, cache, cache_valid_mask, next_positions = prefill(
        params, prompt_ids, prompt_mask, config, max_seq_len, cos, sin
    )
    # 若 prefill 返回 [B, P, V]，取 logits[:, -1, :]
    first_logits = logits[:, -1, :] if logits.ndim == 3 else logits

    rng_key, first_key = jax.random.split(rng_key)
    first_token = sample_next_token(first_logits, first_key, temperature, top_k)  # [B]

    if max_new_tokens == 1:
        return first_token[:, None]

    # 2. Decode: jax.lax.scan 迭代 max_new_tokens - 1 步
    def scan_body(carry, _):
        cur_token, cur_pos, cur_cache, cur_valid_mask, cur_idx, cur_key = carry
        step_logits, next_cache, next_valid_mask = decode_step(
            params,
            cur_token,
            cur_pos,
            cur_cache,
            cur_valid_mask,
            cur_idx,
            cos,
            sin,
            config,
        )
        next_key, step_key = jax.random.split(cur_key)
        next_token = sample_next_token(step_logits, step_key, temperature, top_k)
        next_carry = (
            next_token,
            cur_pos + 1,
            next_cache,
            next_valid_mask,
            cur_idx + 1,
            next_key,
        )
        return next_carry, next_token

    init_carry = (
        first_token,
        next_positions,
        cache,
        cache_valid_mask,
        jnp.int32(P),
        rng_key,
    )
    _, rest_tokens = jax.lax.scan(scan_body, init_carry, None, length=max_new_tokens - 1)
    # rest_tokens: [max_new_tokens - 1, B] -> [B, max_new_tokens - 1]
    rest_tokens = jnp.swapaxes(rest_tokens, 0, 1)
    return jnp.concatenate([first_token[:, None], rest_tokens], axis=1).astype(jnp.int32)
```

**常见编译坑排查**：
1. **`init_carry` 的 `cur_idx` 必须是 `jnp.int32(P)`**：若直接传 Python `int` 而 `scan_body` 里 `cur_idx + 1` 变成 JAX `int32` 数组，在部分 JAX 版本或开启 `x64` 时可能引发 carry pytree weak_type/dtype 不匹配错误。统一显式用 `jnp.int32(P)` 初始化最稳妥。
2. **`max_seq_len` 容量边界**：最后一步 `decode_step` 写入的槽位是 $P + (\text{max\_new\_tokens} - 2)$，因此 `max_seq_len = P + max_new_tokens`（甚至 $P + \text{max\_new\_tokens} - 1$）已绝对充足，不会越界截断。
3. **随机采样下的批等价性说明**：在 `temperature > 0` 时，若批量对整个 `[B, V]` 传入同一个 `rng_key`，`jax.random.categorical` 沿批维生成的噪声流与单独 `B = 1` 运行不同（因为随机数生成器切分形状不同）；批等价性测试针对确定性贪婪解码（`temperature = 0.0`），或当每条样本使用独立 key 时亦等价。
4. **验证命令**：在 `hw_inference.ipynb` 中运行 `run_section(model, "5")`。

{% enddetails %}

---

## 7. 完整验收套件、TPU v5e Roofline 理论建模与提交清单

### 7.1 四重验收测试（`run_all`）

在 `hw_inference.ipynb` 底部执行全量验收单元格：

```python
exit_code = run_all(model, benchmark=True)
assert exit_code == 0, "Some tests failed! See output above."
```

该套件在单颗 TPU v5e 运行时上一次性验证四项指标：
1. **5 个分节正确性**：逐一核对 `layers`、`kv_cache`、`attention`、`transformer`、`generate` 与 `data/test_data.npz` 黄金基准的数值精度；
2. **XLA 单次追踪编译（Single-Trace）**：验证 `update_kv_cache` 与 `decode_step` 在不同 `cache_index` 下仅触发 1 次编译；
3. **KV-Cache 端到端加速比**：JIT + `jax.lax.scan` 静态 KV Cache 相比无缓存逐步重算必须达到 **$\ge 100\times$** 加速；
4. **TPU v5e 批大小 Roofline 基准**：在 `bfloat16` 下评测 $B \in \{1, 4, 16, 32\}$ 的实测 TPOT 与吞吐量（`tok/s`），并与 TPU v5e HBM/MXU 理论屋顶线比对。

### 7.2 理论推导一：为何 KV Cache + `lax.scan` 可达 $\ge 100\times$ 加速？

设 Prompt 长度为 $P$，新生成 Token 数为 $G$，模型有 $L$ 层、隐维 $d$：

1. **无 KV Cache 逐步重算的计算复杂度**：
   第 $t$ 步（$t = 0, \dots, G - 1$）必须把长度为 $N_t = P + t$ 的完整序列重新过一遍全部线性层与注意力层：
   $$F_{\text{no-cache}} = L \sum_{t=0}^{G-1} \Big(\underbrace{c_{\text{proj}} \, d^2 (P + t)}_{\text{QKV/O/SwiGLU 线性层}} + \underbrace{4 \, d \, (P + t)^2}_{\text{二次注意力}}\Big)$$
   利用求和公式 $\sum_{t=0}^{G-1}(P+t) = G P + \frac{G(G-1)}{2}$ 与 $\sum_{t=0}^{G-1}(P+t)^2 = G P^2 + P G(G-1) + \frac{G(G-1)(2G-1)}{6}$，总计算量按 **$O(G P d^2 + G^2 d^2 + G^3 d)$** 增长！同时在无缓存的逐步拼接循环中，每步输入长度 $P+t$ 改变还会触发 XLA 重编译或 Host-Device 同步停顿。
2. **静态 KV Cache + `lax.scan` 的计算复杂度**：
   Prefill 仅执行一次 $O(P d^2 + P^2 d)$，随后 $G$ 步 Decode 每步只需处理 1 个 Token：
   $$F_{\text{kv-cache}} = L \Big[c_{\text{proj}} d^2 (P + G) + 4 d \Big(P^2 + G P + \frac{G(G-1)}{2}\Big)\Big]$$
   - 仅从 FLOPs 账本看，线性投影计算量直接压缩了约 $\frac{P + G/2}{1 + P/G} \approx G$ 倍；
   - 叠加 `@jax.jit` + `jax.lax.scan` 将 $G$ 步循环压入单次设备端可执行程序，消除全部 Python 解释器调度与 Host-TPU 同步延迟，实测总加速比可轻松跨越 **$100\times$** 门槛。

### 7.3 理论推导二：TPU v5e HBM / MXU Roofline 性能模型

单颗 **Google Cloud TPU v5e** 芯片的核心硬件参数如下（源自 Google DeepMind *How To Scale Your Model* 与 Cloud TPU v5e 架构规格）：

| 硬件指标 | TPU v5e 单芯片规格 | 工程含义 |
| :--- | :--- | :--- |
| **MXU 算力（`bfloat16`）** | **$197\;\text{TFLOPS}$**（$1.97 \times 10^{14}\;\text{FLOP/s}$） | 决定计算受限区（Prefill / 大 Batch）的理论上限 |
| **HBM2e 带宽** | **$819\;\text{GB/s}$**（$8.19 \times 10^{11}\;\text{B/s}$） | 决定访存受限区（中小 Batch Decode）的 TPOT 下界 |
| **HBM2e 容量** | **$16\;\text{GB}$** | 约束模型权重 + 静态 KV Cache 的总容量上限 |
| **临界算术强度（Ridge Point）** | $\text{OI}_{\text{ridge}} = \dfrac{197 \times 10^{12}}{819 \times 10^{9}} \approx \mathbf{240.5\;\text{FLOP/Byte}}$ | 算术强度低于此值为带宽受限，高于此值为算力受限 |

<div class="formula-card">
<div class="box-label">TPU v5e Decode 阶段 Roofline 闭式方程（bfloat16）</div>

设模型总活跃权重参数量为 $P_{\text{params}}$（不含词表外冗余），层数为 $L$，查询头数 $H$、KV 头数 $H_{\text{kv}}$、头维 $D$，批大小为 $B$，当前平均上下文长度为 $S$，权重与 KV Cache 均以 `bfloat16`（2 Bytes/元素）存储。

1. **单步 Decode 的 HBM 数据搬运量**：
   - 读取整网权重（所有 $B$ 条请求**共享同一份权重读取**）：$V_{\text{weights}} = 2 \, P_{\text{params}}\;\text{Bytes}$；
   - 读取全部 $B$ 条请求的静态 KV Cache（每层 K 与 V 各一份）：$V_{\text{KV}}(B, S) = 2 \times 2 \times B L H_{\text{kv}} D S = 4 B L H_{\text{kv}} D S\;\text{Bytes}$；
   - 总 HBM 流量与**访存下界时间**：
     $$T_{\text{HBM}}(B, S) = \frac{2 P_{\text{params}} + 4 B L H_{\text{kv}} D S}{\text{BW}_{\text{HBM}}}$$

2. **单步 Decode 的 MXU 计算量与算力下界时间**：
   - 线性投影 FLOPs：$2 B P_{\text{params}}$；注意力 FLOPs：$4 B L H D S$；
     $$T_{\text{MXU}}(B, S) = \frac{2 B P_{\text{params}} + 4 B L H D S}{\text{FLOPS}_{\text{MXU}}}$$

3. **Roofline 理论 TPOT 与吞吐上限**：
   $$\text{TPOT}_{\text{roofline}}(B, S) = \max\!\big(T_{\text{HBM}}(B, S),\; T_{\text{MXU}}(B, S)\big), \qquad \text{Throughput}_{\text{roofline}}(B, S) = \frac{B}{\text{TPOT}_{\text{roofline}}(B, S)}$$

4. **临界批大小推导（权重主导区）**：
   当 $V_{\text{KV}} \ll V_{\text{weights}}$ 时，令 $T_{\text{HBM}} = T_{\text{MXU}}$：
   $$\frac{2 P_{\text{params}}}{\text{BW}_{\text{HBM}}} = \frac{2 B_{\text{crit}} P_{\text{params}}}{\text{FLOPS}_{\text{MXU}}} \implies B_{\text{crit}} = \frac{\text{FLOPS}_{\text{MXU}}}{\text{BW}_{\text{HBM}}} \approx \mathbf{240}$$

</div>

**对照作业基准（$B = 1, 4, 16, 32$，`bfloat16`）应当观察到的典型现象**：

| 批大小 $B$ | 相对临界点 $B_{\text{crit}} \approx 240$ | 性能瓶颈机制 | TPOT 变化趋势 | 总吞吐（$\text{tok/s} = B/\text{TPOT}$）趋势 |
| :---: | :---: | :--- | :--- | :--- |
| **$B = 1$** | $B \ll 240$（$\text{AI} \approx 1$） | 极度 HBM 带宽受限（MXU 利用率 $< 0.5\%$） | 接近单次读取整网权重的下界 $2 P_{\text{params}} / 819\;\text{GB/s}$ | 最低（单路延迟最优） |
| **$B = 4$** | $B \ll 240$（$\text{AI} \approx 4$） | 仍深度 HBM 带宽受限 | 与 $B = 1$ **几乎持平**（略增少量 KV 流量） | 相对 $B=1$ 接近 **$4\times$ 线性提升** |
| **$B = 16$** | $B \ll 240$（$\text{AI} \approx 16$） | HBM 带宽受限，KV 读取占比开始抬头 | 轻微上升（取决于序列长 $S$ 与 $H_{\text{kv}}$） | 接近 **$12\times\text{–}15\times$ 提升** |
| **$B = 32$** | $B < 240$（$\text{AI} \approx 32$） | 权重仍处带宽受限区；若 $S$ 较大则 KV 流量显著占比 | 温和上升，但远慢于 $B$ 的增幅 | 持续大幅攀升，系统有效带宽利用率最高 |

<div class="takeaway">

**为什么实测 TPOT 会略高于理论 Roofline？**
1. **非融合与 VPU 开销**：RMSNorm、RoPE、Softmax 与掩码操作运行在向量处理单元（VPU）上；虽经 XLA 自动融合，但短小测试模型下固定核发射与片上调度开销不可忽略；
2. **静态全长 KV 扫描**：本作业用 `gqa_attention` 直接对整个 `[B, max_seq_len, H_kv, D]` 执行 `einsum` 并用掩码置零未写入区，意味着每一步 Decode 实际读取的 KV 字节数对应 **`max_seq_len`** 而非当前有效长度 $S$！当 `max_seq_len` 远大于当前步数时，实际 KV HBM 流量高于理想有效长度模型（在生产级 TPU 引擎中会通过 [Lecture 11：Pallas 内核](../lec11-pallas-splash-attention/) 动态提前退出循环消除这部分无效读取）；
3. **TPU 内存填充对齐（Layout Padding）**：TPU XLA 内部偏好将张量次要维按 `(8, 128)` 瓦片对齐；若小模型的 `head_dim` 或 `batch_size`（如 $B=1, 4$）远小于 8/128，硬件会插入隐式对齐填充，降低有效 HBM 带宽利用率。

</div>

### 7.4 工程自检 Q&A 与排错速查

{% details 工程自检 Q&A：6 道高频系统与调试追问 %}

**Q1：`run_all` 报 `update_kv_cache` 或 `decode_step` 触发了多次 XLA 编译（Single-Trace 检查失败），如何定位？**
- 检查是否把 `cache_index` 放进了 `static_argnames`，或者在函数内部对 `cache_index` 做了 Python `int(cache_index)`、`if cache_index == 0:` 或 Python 切片 `cache[:, cache_index:cache_index+T]`；
- 检查 `make_attention_mask` 中 `cache_index` 是否保持为 JAX 标量运算（`cache_index + jnp.arange(query_len)`），而不是 `jnp.arange(cache_index, cache_index + query_len)`——注意 `jnp.arange(start, stop)` 要求边界在编译期静态确定，传入 Tracer 会直接报错或触发重编译！

**Q2：为什么 `jnp.arange(cache_index, cache_index + query_len)` 非法，而 `cache_index + jnp.arange(query_len)` 合法？**
- `jnp.arange` 的输出形状由起止差决定，JAX 在 trace 阶段无法静态证明 `stop - start == query_len`（两个 Tracer 相减的结果仍是 Tracer）；
- 改写为 `cache_index + jnp.arange(query_len)` 后，`jnp.arange(query_len)` 的长度在编译期完全静态已知（`query_len` 为静态整数），再做一次逐元素加法即可。

**Q3：单条 `B = 1` 运行与左填充 `B = 2` 批运行生成的第 1 个 Token 一致，但从第 2 个 Token 开始分叉，原因是什么？**
- 最常见原因有两个：（1）`decode_step` 忘记更新 `cur_pos = cur_pos + 1` 或更新了 `cache_index` 却误将标量 `cache_index` 当作 RoPE `positions` 传给 `apply_rope`（对左填充序列，二者差了左填充 PAD 数量！）；（2）在 `decode_step` 中，先调用了 `make_attention_mask` 才把 `cache_valid_mask[:, cache_index]` 设为 `True`，导致当前新 Token 看不到自己。

**Q4：为什么 `gqa_attention` 在 `float32` 测试全通过，切到 `bfloat16` Roofline 基准时数值误差超标或出现 `NaN`？**
- 检查三处是否完成 `float32` 累加：`rms_norm` 的平方均值与 `rsqrt`、`apply_rope` 的三角旋转与拼接、`gqa_attention` 的注意力分数缩放与 `softmax`；同时确认掩码使用的是有限大负值（`-1e30`）配合掩码清零，而非 `-jnp.inf`。

**Q5：为什么 `bfloat16` 基准测试下 `B = 1` 到 `B = 32` 的吞吐几乎线性增长，但延迟（TPOT）没有跟着扩大 32 倍？**
- 因为 TPU v5e 的 BF16 屋顶线拐点在 $B_{\text{crit}} \approx 240$。当 $B \le 32$ 时，读完一遍权重的时间远大于 MXU 做 $B$ 倍乘加的时间——多塞进来的请求免费复用了已经在片上的模型权重，只要 KV Cache 读取量尚未反超权重体积，TPOT 几乎保持恒定，吞吐随之线性放大。

**Q6：如果把 `generate` 的 `jax.lax.scan` 换成普通 Python `for` 循环会发生什么？**
- 若循环在 `@jax.jit` 内部：XLA 会把 `max_new_tokens - 1` 份 `decode_step` 物理复制展开成一张超长计算图，编译耗时暴增甚至 OOM；
- 若循环在 `@jax.jit` 外部：每一步都必须回到 Python 主线程下发一次设备调度并同步标量/控制流，Host 调度延迟彻底淹没小模型单步毫秒级计算，难以通过 $\ge 100\times$ 加速测试。

{% enddetails %}

### 7.5 打包与 Canvas 提交检查清单

提交前请逐项核对以下要求：

1. 在 **TPU v5e** 运行时中完整执行 `hw_inference.ipynb`，确保所有单元测试与 `run_all(model, benchmark=True)` 输出 `exit_code == 0`，且 Notebook 中**完整保留**所有评分与 Roofline 基准输出（不要 Clear Outputs）；
2. 将整个 `llmsys-hw7` 文件夹（包含已完成的 `model/` 源码文件与带输出的 `hw_inference.ipynb`）打包为 `.zip` 压缩包上传至 Canvas；
3. 打包时**必须排除**隐藏与缓存目录（`.git`、`__pycache__`、`.ipynb_checkpoints`），可使用如下命令干净打包：

```bash
cd /path/to/parent_of_llmsys-hw7
zip -r llmsys-hw7.zip llmsys-hw7 \
  -x "llmsys-hw7/.git/*" \
  -x "*/__pycache__/*" \
  -x "*/.ipynb_checkpoints/*" \
  -x "*.pyc"
```
