本作业要求使用纯 JAX 从零构建一套面向单颗 **Google Cloud TPU v5e** 芯片的高性能 **LLaMA 风格仅解码器（Decoder-Only）大语言模型推理引擎**。你需要完整实现核心 Transformer 算子层、静态形状 KV Cache、分组查询注意力（Grouped-Query Attention，GQA）、计算受限（Compute-Bound）的预填充（Prefill）阶段、访存带宽受限（Memory-Bandwidth-Bound）的解码（Decode）单步，以及基于 `jax.lax.scan` 与 JIT 编译的批量变长自回归生成流水线。

> 配套理论基础详见 [Lecture 10：JAX、XLA 编译栈与 TPU 架构](../lec10-jax-xla-tpu/)、[Lecture 22：TPU 上的 LLM 推理优化（上）](../lec22-tpu-inference1/) 与 [Lecture 23：TPU 上的 LLM 推理优化（下）](../lec23-tpu-inference2/)；模型架构与解码基础可回顾 [Lecture 05：大语言模型架构与预训练](../lec05-llm-architecture/) 及 [Lecture 07：自回归生成与投机解码](../lec07-decoding/)。

### 作业模块总览

| 模块 | 目标文件 | 实现函数 | 核心技术要点 | Notebook 校验命令 |
| :--- | :--- | :--- | :--- | :--- |
| **Problem 1**（`1.1`–`1.3`） | `model/layers.py` | `rms_norm`、`apply_rope`、`swiglu_mlp` | 纯 JAX 算子、`float32` 高精度累加、Rotate-Half RoPE | `run_section(model, "1")` |
| **Problem 2**（`2.1`–`2.2`） | `model/kv_cache.py` | `init_kv_cache`、`update_kv_cache` | PyTree `NamedTuple` 缓存、静态形状、`jax.lax.dynamic_update_slice` | `run_section(model, "2")` |
| **Problem 3**（`3.1`–`3.2`） | `model/attention.py` | `make_attention_mask`、`gqa_attention` | 因果与有效槽位联合掩码、零拷贝 GQA 头部重组、NaN 安全掩码 | `run_section(model, "3")` |
| **Problem 4**（`4.1`–`4.3`） | `model/transformer.py` | `transformer_block`、`prefill`、`decode_step` | Pre-Norm LLaMA 块、Prefill vs Decode、单次 XLA Trace 验证 | `run_section(model, "4")` |
| **Problem 5**（`5.1`–`5.2`） | `model/generate.py` | `sample_next_token`、`generate` | 显式 PRNG Key、Top-k 采样、`@jax.jit` + `jax.lax.scan`、左填充批处理 | `run_section(model, "5")` |

## 背景阅读（Background Reading）

- **JAX 与 TPU 基础**：[Train a GPT-2 Model with JAX on TPU](https://developers.googleblog.com/train-gpt2-model-with-jax-on-tpu/)
- **推理系统与 Roofline 分析**：Google DeepMind 著 [How To Scale Your Model — Part 7: All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/)
- **JAX 语法参考手册**：[JAX Key Concepts](https://docs.jax.dev/en/latest/key-concepts.html) · [JAX API Reference](https://docs.jax.dev/en/latest/jax.html) · [Thinking in JAX](https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html)

## 环境配置与代码结构（Setting up the Code）

初始代码仓库地址为 [llmsys-hw7](https://github.com/llmsystem/llmsys-hw7)。

> **运行环境要求**：本作业必须在 **TPU v5e** Notebook 运行时环境中执行（例如课程提供的 [TPU v5e JupyterHub](https://llmsys11868.duckdns.org/hub/home) 环境）。所有评分校验与性能基准测试均在 `hw_inference.ipynb` 进程内完成。

关于 JupyterHub 的登录与入门操作，请参阅官方 [JupyterHub Guide](https://docs.google.com/document/d/1-WfckZnbztSuLM5QEwBHwNPd4SQq9audxvvobouHCS4/edit?tab=t.0)。你可以直接在课程 [TPU v5e JupyterHub](https://llmsys11868.duckdns.org/hub/home) 环境中克隆该 Git 仓库。

### 仓库目录布局

```text
.
├── configs/
│   ├── model_tiny.json             # Default small model config
│   ├── model_test.json             # Unit-test model config
│   └── model_benchmark.json        # Roofline benchmark model config
├── data/
│   └── test_data.npz               # Precomputed golden test fixtures
├── figures/
│   ├── llama_block.png             # Pre-Norm LLaMA Transformer block diagram
│   ├── kv_cache_left_pad.png       # Left-padded static KV cache layout diagram
│   └── gqa_grouping.png            # Zero-copy GQA head-grouping diagram
├── model/
│   ├── __init__.py                 # Public package exports
│   ├── config.py                   # ModelConfig (JSON loader) & LayerKVCache / ModelKVCache
│   ├── layers.py                   # Part 1 (1.1–1.3): rms_norm, apply_rope, swiglu_mlp
│   ├── kv_cache.py                 # Part 2 (2.1–2.2): init_kv_cache, update_kv_cache
│   ├── attention.py                # Part 3 (3.1–3.2): make_attention_mask, gqa_attention
│   ├── transformer.py              # Part 4 (4.1–4.3): transformer_block, prefill, decode_step
│   ├── generate.py                 # Part 5 (5.1–5.2): sample_next_token, generate
│   └── utils.py                    # Provided helpers (init, left-pad, roofline, HF loader)
├── tests/
│   ├── __init__.py
│   └── test_inference.py           # Pytest correctness & TPU speedup test suite
├── hw_inference.ipynb              # Student notebook (specs, illustrations, checks, grading)
└── README.md
```

在 **TPU v5e** 运行时中打开 `hw_inference.ipynb`，依次在 `model/` 下各文件的 `# BEGIN Part X.Y` 与 `# END Part X.Y` 标记之间完成实现，并运行 Notebook 中对应的分步校验单元与最终评分单元；也可以直接通过命令行运行 `pytest`：

```bash
pytest -v tests/test_inference.py -k part_1   # single part
pytest -v tests/test_inference.py             # full suite (TPU v5e)
```

### 预置数据结构与配置约定

初始代码在 `model/config.py` 中定义了不可变模型配置类 `ModelConfig` 以及静态 KV Cache 容器类型 `LayerKVCache` 与 `ModelKVCache`：

```python
@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 512
    n_layers: int = 4
    d_model: int = 128
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    @property
    def n_groups(self) -> int:
        assert self.n_heads % self.n_kv_heads == 0
        return self.n_heads // self.n_kv_heads


class LayerKVCache(NamedTuple):
    k: jax.Array  # [B, max_seq_len, n_kv_heads, head_dim]
    v: jax.Array  # [B, max_seq_len, n_kv_heads, head_dim]


ModelKVCache = tuple[LayerKVCache, ...]
```

由于 `LayerKVCache` 继承自 `NamedTuple`，JAX 会自动将其注册为原生 **PyTree**，从而可以直接作为输入/输出在 `jax.jit` 与 `jax.lax.scan` 间无障碍传递。

`model/utils.py` 中的 `init_model_params` 与 `load_hf_llama_weights` 定义了统一的参数 PyTree 字典键名（供 Problem 4 与 Problem 5 读取）：

| 参数路径 | 张量形状 | 说明 |
| :--- | :--- | :--- |
| `params["embed_tokens"]` | `[vocab_size, d_model]` | 词嵌入权重表 |
| `params["layers"][i]["attn_norm"]` | `[d_model]` | 第 `i` 层注意力前置 RMSNorm 缩放权重 |
| `params["layers"][i]["w_q"]` | `[d_model, d_model]` | Query 线性投影矩阵（$H \cdot D = d_{\text{model}}$） |
| `params["layers"][i]["w_k"]` | `[d_model, n_kv_heads * head_dim]` | Key 线性投影矩阵 |
| `params["layers"][i]["w_v"]` | `[d_model, n_kv_heads * head_dim]` | Value 线性投影矩阵 |
| `params["layers"][i]["w_o"]` | `[d_model, d_model]` | 注意力输出投影矩阵 $W_o$ |
| `params["layers"][i]["mlp_norm"]` | `[d_model]` | 第 `i` 层前馈网络前置 RMSNorm 缩放权重 |
| `params["layers"][i]["w_gate"]` | `[d_model, d_ff]` | SwiGLU 门控分支投影矩阵 $W_{\text{gate}}$ |
| `params["layers"][i]["w_up"]` | `[d_model, d_ff]` | SwiGLU 上升分支投影矩阵 $W_{\text{up}}$ |
| `params["layers"][i]["w_down"]` | `[d_ff, d_model]` | SwiGLU 下降投影矩阵 $W_{\text{down}}$ |
| `params["final_norm"]` | `[d_model]` | 最终输出层前置 RMSNorm 缩放权重 |
| `params["lm_head"]` | `[d_model, vocab_size]` | 仅当 `config.tie_word_embeddings == False` 时存在；共享权重时使用 `embed_tokens.T` |

仓库内置的三套模型配置文件参数如下：

| 配置文件 | `vocab_size` | `n_layers` | `d_model` | `n_heads` | `n_kv_heads` | `d_ff` | 用途 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `configs/model_test.json` | 64 | 2 | 32 | 4 | 2 | 64 | 单元测试与 Golden Fixture 校验 |
| `configs/model_tiny.json` | 512 | 4 | 128 | 4 | 2 | 256 | 默认小型模型与 TPU 加速比测试 |
| `configs/model_benchmark.json` | 4096 | 6 | 256 | 8 | 2 | 768 | TPU v5e Roofline 吞吐基准测试 |

## 问题 1：核心 LLaMA 算子层（`model/layers.py`）

在 `model/layers.py` 中实现 LLaMA 架构的三个基础计算模块（具体张量形状、数据类型及 `float32` 累加精度约束详见各函数文档字符串）。

`model/layers.py` 中已预先提供用于生成 `float32` 精度旋转位置编码（RoPE）余弦/正弦查表的辅助函数 `precompute_rope_freqs`：

```python
def precompute_rope_freqs(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[jax.Array, jax.Array]:
    """Precompute RoPE cosine and sine tables in float32.

    Returns:
        (cos, sin), each of shape [max_seq_len, head_dim // 2] in float32.
    """
    half_dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (jnp.arange(0, half_dim, dtype=jnp.float32) * 2.0 / head_dim))
    positions = jnp.arange(max_seq_len, dtype=jnp.float32)
    angles = jnp.outer(positions, inv_freq)  # [max_seq_len, head_dim // 2]
    return jnp.cos(angles), jnp.sin(angles)
```

### 1.1 `rms_norm(x, weight, eps=1e-6)`

实现均方根层归一化（Root Mean Square Layer Normalization，RMSNorm）：

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot w
$$

```python
def rms_norm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    """Root Mean Square Layer Normalization.

    Args:
        x: Input activations of shape [..., d_model].
        weight: Scale parameter of shape [d_model].
        eps: Small constant for numerical stability.

    Returns:
        Normalized activations of shape [..., d_model] with the same dtype as `x`.

    Constraints:
        Accumulate normalization in float32 and cast back to `x.dtype` (preserving bfloat16).
    """
```

- **接口契约**：输入 `x` 形状为 `[..., d_model]`，缩放参数 `weight` 形状为 `[d_model]`；输出形状与数据类型均与 `x` 一致。
- **数值约束**：必须在 `float32` 精度下执行平方均值累加与归一化计算，随后再转换回 `x.dtype`（保证 `bfloat16` 推理时的数值稳定性且不改变张量类型）。

### 1.2 `apply_rope(x, positions, cos, sin)`

采用 **rotate-half** 约定对 Query 或 Key 张量施加旋转位置编码（Rotary Position Embeddings，RoPE）：将每个注意力头向量按前后两半拆分为 $x = [x^{(1)}, x^{(2)}]$，其中 $x^{(1)}, x^{(2)} \in \mathbb{R}^{D/2}$，并按照 token 位置 $p$ 索引查表得到的 $(\cos_p, \sin_p)$ 执行旋转：

$$
\text{RoPE}(x, p) = \big[x^{(1)} \odot \cos_p - x^{(2)} \odot \sin_p,\;\; x^{(1)} \odot \sin_p + x^{(2)} \odot \cos_p\big]
$$

```python
def apply_rope(
    x: jax.Array,
    positions: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
) -> jax.Array:
    """Apply Rotary Position Embeddings (rotate-half convention) to Q or K.

    Args:
        x: Tensor of shape [B, T, H, head_dim].
        positions: Integer token positions of shape [B, T] (int32).
        cos: Precomputed cosines of shape [max_seq_len, head_dim // 2] (float32).
        sin: Precomputed sines of shape [max_seq_len, head_dim // 2] (float32).

    Returns:
        Rotated tensor of shape [B, T, H, head_dim] with the same dtype as `x`.

    Constraints:
        Compute rotation in float32; preserve `x.dtype`, vector norms, and
        relative-position inner products.
    """
```

- **接口契约**：输入 `x` 形状为 `[B, T, H, head_dim]`，`positions` 为 `[B, T]`（`int32`），`cos`/`sin` 为 `[max_seq_len, head_dim // 2]`（`float32`）；返回同形状、同 `x.dtype` 的旋转后张量。
- **数值约束**：在 `float32` 下完成旋转运算并转回 `x.dtype`，保持向量模长不变性及相对位置内积不变性。

### 1.3 `swiglu_mlp(x, w_gate, w_up, w_down)`

实现 LLaMA 门控前馈网络 SwiGLU MLP：

$$
\text{SwiGLU}(x) = \big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\big) W_{\text{down}}
$$

```python
def swiglu_mlp(
    x: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
) -> jax.Array:
    """SwiGLU feed-forward network: (SiLU(x @ W_gate) * (x @ W_up)) @ W_down.

    Args:
        x: Input activations of shape [B, T, d_model].
        w_gate: Gate projection of shape [d_model, d_ff].
        w_up: Up projection of shape [d_model, d_ff].
        w_down: Down projection of shape [d_ff, d_model].

    Returns:
        Output activations of shape [B, T, d_model].
    """
```

在 `hw_inference.ipynb` 中运行 `run_section(model, "1")`（或执行 `pytest -v tests/test_inference.py -k part_1`）以验证本部分实现。

## 问题 2：静态形状 KV Cache（`model/kv_cache.py`）

在 XLA / TPU 编译器模型下，张量形状在编译期必须静态固定，不能像 PyTorch 动态拼接那样在每个解码步增长 KV 缓冲区的长度。本作业采用 **左填充静态 KV Cache**（Left-Padded Static KV Cache）布局（对应课程示意图 `figures/kv_cache_left_pad.png`）：

> **左填充静态 KV Cache 布局示意（$B = 2,\; P = 5,\; S = 8$）**：将每条样本的最后一个真实提示词（Prompt）token 统一对齐到索引 $P - 1$，使批次中所有序列在第 $t$ 个解码步都能写入完全相同的缓存槽位 `cache_index = P + t`，同时各自独立维护真实的 RoPE 位置编号。

```text
缓存槽位索引 s :   0      1      2      3      4  │   5        6        7
                  ◄──────── Prefill [0, P) ──────►│◄── Decode [P, S) ────►
Seq 0 (L_0 = 5): [t0]   [t1]   [t2]   [t3]   [t4] │ [d0]     [d1]     [空]
  RoPE pos     :  0      1      2      3      4   │  5        6        —
  valid_mask   :  T      T      T      T      T   │  T (t=0)  T (t=1)  F

Seq 1 (L_1 = 3): [PAD]  [PAD]  [t0]   [t1]   [t2] │ [d0]     [d1]     [空]
  RoPE pos     :  0      0      0      1      2   │  3        4        —
  valid_mask   :  F      F      T      T      T   │  T (t=0)  T (t=1)  F
                                              ▲       ▲
                                            P - 1   cache_index = P + t
```

在 `model/kv_cache.py` 中实现以下两个函数：

### 2.1 `init_kv_cache(config, batch_size, max_seq_len, dtype=jnp.float32)`

为全部 Transformer 层分配全零初始化的静态形状 KV Cache。

```python
def init_kv_cache(
    config: ModelConfig,
    batch_size: int,
    max_seq_len: int,
    dtype: jnp.dtype = jnp.float32,
) -> ModelKVCache:
    """Allocate a zero-initialized, static-shape KV cache for all layers.

    Args:
        config: ModelConfig specifying n_layers, n_kv_heads, and head_dim.
        batch_size: Static batch size B.
        max_seq_len: Maximum total sequence length (prompt + generated tokens).
        dtype: Data type for cached keys and values (e.g., bfloat16 on TPU).

    Returns:
        Tuple of `config.n_layers` LayerKVCache entries, each with `k` and `v`
        zero-initialized to shape [B, max_seq_len, n_kv_heads, head_dim] and `dtype`.
    """
```

### 2.2 `update_kv_cache(layer_cache, k_new, v_new, cache_index)`

以纯函数方式将新计算的 `k_new` 与 `v_new` 写入单层缓存的序列槽位 `[cache_index, cache_index + T)` 中，并且在不同 `cache_index` 取值之间 **不得触发 XLA 重新编译**。

```python
def update_kv_cache(
    layer_cache: LayerKVCache,
    k_new: jax.Array,
    v_new: jax.Array,
    cache_index: jax.Array | int,
) -> LayerKVCache:
    """Write new K/V tensors into a static-shape layer cache at `cache_index`.

    Args:
        layer_cache: Existing LayerKVCache with k, v of shape [B, S, n_kv_heads, head_dim].
        k_new: New keys of shape [B, T, n_kv_heads, head_dim].
        v_new: New values of shape [B, T, n_kv_heads, head_dim].
        cache_index: Scalar int32 start offset along the sequence axis (axis 1).

    Returns:
        Updated LayerKVCache with the same static shapes.

    Constraints:
        - Functionally write into slots [cache_index, cache_index + T) without mutating
          the input cache, casting `k_new`/`v_new` to match the cache dtype.
        - Must trace only once under `@jax.jit` across varying `cache_index` values
          (e.g., via `jax.lax.dynamic_update_slice`).
    """
```

- **实现要点**：写入前需将 `k_new` 与 `v_new` 转换为与 `layer_cache.k.dtype` / `layer_cache.v.dtype` 一致的数据类型；通过 `jax.lax.dynamic_update_slice` 沿序列轴（axis 1）进行动态偏移写入，避免依赖 Python 静态切片导致 XLA 多次重编译。

在 `hw_inference.ipynb` 中运行 `run_section(model, "2")`（或执行 `pytest -v tests/test_inference.py -k part_2`）以验证本部分实现。

## 问题 3：注意力掩码与分组查询注意力（`model/attention.py`）

在分组查询注意力（Grouped-Query Attention，GQA，对应课程示意图 `figures/gqa_grouping.png`）中，当查询头数 $H$ 大于键值头数 $H_{\text{kv}}$ 时（例如 $H = 4,\; H_{\text{kv}} = 2,\; G = H / H_{\text{kv}} = 2$），应将 Query 头直接重塑分组为 `[B, T, H_kv, G, D]`，使每个 KV 头无需复制 `k_cache` 或 `v_cache` 即可被同组的 $G$ 个 Query 头零拷贝共享，从而避免不必要的 HBM 显存带宽消耗。

```text
Query 张量 q : [B, T, H=4, D]  ──reshape──►  [B, T, H_kv=2, G=2, D]
                                                   │          │
                                    Group 0 (q0, q1) ──共享──► k_cache[:, :, 0, :] / v_cache[:, :, 0, :]
                                    Group 1 (q2, q3) ──共享──► k_cache[:, :, 1, :] / v_cache[:, :, 1, :]
```

在 `model/attention.py` 中实现以下两个函数：

### 3.1 `make_attention_mask(cache_valid_mask, cache_index, query_len)`

构造结合「缓存有效槽位」与「自回归因果顺序」的布尔注意力掩码：位置 `(b, 0, t, s)` 为 `True` 当且仅当键槽位 `s` 是有效 token（即 `cache_valid_mask[b, s]` 为 `True`）**并且**满足因果约束 $s \le \text{cache\_index} + t$。

```python
def make_attention_mask(
    cache_valid_mask: jax.Array,
    cache_index: jax.Array | int,
    query_len: int,
) -> jax.Array:
    """Build a combined causal + valid-token boolean attention mask.

    Args:
        cache_valid_mask: Boolean mask of shape [B, max_seq_len] indicating which
            KV cache slots hold valid (non-pad, already-written) tokens.
        cache_index: Scalar int32 starting cache slot of the current queries.
        query_len: Static Python int T (number of query tokens in this step).

    Returns:
        Boolean attention mask of shape [B, 1, query_len, max_seq_len] where
        entry (b, 0, t, s) is True iff `cache_valid_mask[b, s]` is True and
        `s <= cache_index + t`.
    """
```

### 3.2 `gqa_attention(q, k_cache, v_cache, attn_mask)`

基于静态形状 KV Cache 计算分组查询注意力：

$$
\text{Attn}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{D}} + M\right) V
$$

```python
def gqa_attention(
    q: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    attn_mask: jax.Array,
) -> jax.Array:
    """Grouped-Query Attention over a static-shape KV cache.

    Args:
        q: Query tensor of shape [B, T, n_heads, head_dim].
        k_cache: Key cache of shape [B, max_seq_len, n_kv_heads, head_dim].
        v_cache: Value cache of shape [B, max_seq_len, n_kv_heads, head_dim].
        attn_mask: Boolean mask of shape [B, 1, T, max_seq_len] (True = attend).

    Returns:
        Attention output of shape [B, T, n_heads, head_dim] with dtype `q.dtype`.

    Constraints:
        - Group query heads so each KV head serves `n_heads // n_kv_heads` query heads
          without copying `k_cache` or `v_cache`.
        - Compute attention scores and softmax in float32.
        - Masked-out slots must have zero effect on outputs, and all-masked query rows
          (from left-padding) must produce finite values (no NaN/Inf).
    """
```

- **实现约束**：
  1. 将 Query 头按 `n_kv_heads` 与 `n_heads // n_kv_heads` 分组，直接与 `k_cache`、`v_cache` 计算点积与加权和，禁止通过 `jnp.repeat` 复制扩展 KV Cache。
  2. 注意力打分（logits）与 Softmax 必须在 `float32` 精度下执行，最终输出转换回 `q.dtype`。
  3. 被掩码屏蔽的槽位不得对输出产生任何贡献；特别注意左填充（Left-Padding）位置对应的查询行可能整行均为 `False`（全掩码行），必须确保输出为有限数值（不得产生 `NaN` 或 `Inf`）。

在 `hw_inference.ipynb` 中运行 `run_section(model, "3")`（或执行 `pytest -v tests/test_inference.py -k part_3`）以验证本部分实现。

## 问题 4：Transformer 块、Prefill 与 Decode 单步（`model/transformer.py`）

本作业采用 **Pre-Norm LLaMA Transformer 解码器块** 结构（对应课程示意图 `figures/llama_block.png`）：输入隐藏状态 `x`（`[B, T, d_model]`）经过两段带残差连接的子层，输出更新后的隐藏状态（`[B, T, d_model]`）以及更新后的单层缓存 `LayerKVCache`。

```text
x [B, T, d_model]
  ├─► RMSNorm (attn_norm)
  │     ├─► W_q ──► reshape [B, T, H, D]    ──► apply_rope ───────────────────────┐
  │     ├─► W_k ──► reshape [B, T, H_kv, D] ──► apply_rope ──► update_kv_cache ──►┼─► gqa_attention
  │     └─► W_v ──► reshape [B, T, H_kv, D] ─────────────────► (new_layer_cache) ─┘        │
  │                                                                                        ▼
  └───────────────────────────────────────────────────────── (+) ◄── W_o ◄── reshape [B, T, d_model]
                                                              │
                                                              ▼ h
  ┌───────────────────────────────────────────────────────────┘
  ├─► RMSNorm (mlp_norm) ──► SwiGLU (w_gate, w_up, w_down) ──► (+) ──► out [B, T, d_model]
  └─────────────────────────────────────────────────────────────▲
```

在 `model/transformer.py` 中实现以下三个函数：

### 4.1 `transformer_block(x, layer_params, layer_cache, positions, cos, sin, cache_index, attn_mask, config)`

实现上述 Pre-Norm LLaMA 解码器块完整数据流：$\text{RMSNorm} \rightarrow \text{QKV} + \text{RoPE} \rightarrow \text{KV Cache 更新} \rightarrow \text{GQA} + W_o + \text{残差连接} \rightarrow \text{RMSNorm} \rightarrow \text{SwiGLU} + \text{残差连接}$。

```python
def transformer_block(
    x: jax.Array,
    layer_params: dict[str, jax.Array],
    layer_cache: LayerKVCache,
    positions: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    cache_index: jax.Array | int,
    attn_mask: jax.Array,
    config: ModelConfig,
) -> tuple[jax.Array, LayerKVCache]:
    """Run one pre-norm LLaMA Transformer block with KV cache update.

    Args:
        x: Hidden states of shape [B, T, d_model].
        layer_params: Dictionary of weights for this layer.
        layer_cache: Existing LayerKVCache for this layer.
        positions: Token RoPE positions of shape [B, T] (int32).
        cos, sin: RoPE tables of shape [max_seq_len, head_dim // 2].
        cache_index: Scalar int32 start offset in the KV cache.
        attn_mask: Boolean mask of shape [B, 1, T, max_seq_len].
        config: ModelConfig.

    Returns:
        (out, new_layer_cache) where `out` has shape [B, T, d_model].
    """
```

### 4.2 `prefill(params, prompt_ids, prompt_mask, config, max_seq_len, cos, sin)`

对左填充的提示词批次执行计算受限的 Prefill 前向传播，填充 KV Cache 的 `[0, P)` 槽位，并返回输出 logits、已填充的 `ModelKVCache`、有效槽位掩码 `cache_valid_mask` 以及每条序列首个解码 token 对应的下一个 RoPE 位置 `next_positions`。

```python
def prefill(
    params: dict[str, Any],
    prompt_ids: jax.Array,
    prompt_mask: jax.Array,
    config: ModelConfig,
    max_seq_len: int,
    cos: jax.Array,
    sin: jax.Array,
) -> tuple[jax.Array, ModelKVCache, jax.Array, jax.Array]:
    """Run the compute-bound prefill phase over a left-padded prompt batch.

    Args:
        params: Model parameter PyTree.
        prompt_ids: Left-padded prompt token IDs of shape [B, P] (int32).
        prompt_mask: Boolean/int mask of shape [B, P] (True/1 for real tokens).
        config: ModelConfig.
        max_seq_len: Static maximum sequence length for the KV cache.
        cos, sin: RoPE tables of shape [max_seq_len, head_dim // 2].

    Returns:
        logits: Output logits of shape [B, P, vocab_size].
        cache: Populated ModelKVCache with prompts written to slots [0, P).
        cache_valid_mask: Boolean mask of shape [B, max_seq_len].
        next_positions: True RoPE position for the first decode token, shape [B, 1] (int32).

    Constraints:
        - Support left-padded prompts: real tokens of sequence b receive RoPE positions
          0, 1, ..., L_b - 1 (pad tokens receive 0), and `next_positions[b, 0] == L_b`.
        - Support both tied (`embed_tokens.T`) and untied (`lm_head`) output projections.
    """
```

- **实现约束**：
  - 正确支持左填充提示词：对于第 $b$ 条包含 $L_b$ 个真实 token 的序列，其真实 token 获得的 RoPE 位置依次为 $0, 1, \dots, L_b - 1$（左侧填充位置均置为 `0`），且返回的 `next_positions[b, 0] == L_b`。
  - 同时兼容词嵌入共享（`config.tie_word_embeddings == True`，使用 `params["embed_tokens"].T`）与独立语言模型头（`config.tie_word_embeddings == False`，使用 `params["lm_head"]`）两种输出投影方式。

### 4.3 `decode_step(params, token_ids, positions, cache, cache_valid_mask, cache_index, cos, sin, config)`

执行单 token（$T = 1$）访存带宽受限的自回归解码步：将当前步的 K/V 写入 `cache_index` 槽位，并返回下一 token 的 logits、更新后的 `ModelKVCache` 以及更新后的 `cache_valid_mask`。

```python
def decode_step(
    params: dict[str, Any],
    token_ids: jax.Array,
    positions: jax.Array,
    cache: ModelKVCache,
    cache_valid_mask: jax.Array,
    cache_index: jax.Array | int,
    cos: jax.Array,
    sin: jax.Array,
    config: ModelConfig,
) -> tuple[jax.Array, ModelKVCache, jax.Array]:
    """Run one memory-bandwidth-bound autoregressive decode step (T = 1).

    Args:
        params: Model parameter PyTree.
        token_ids: Current input token IDs of shape [B, 1] (int32).
        positions: Per-sequence true RoPE positions of shape [B, 1] (int32).
        cache: Current ModelKVCache.
        cache_valid_mask: Boolean mask of shape [B, max_seq_len].
        cache_index: Scalar int32 write slot in the KV cache (P + step).
        cos, sin: RoPE tables of shape [max_seq_len, head_dim // 2].
        config: ModelConfig.

    Returns:
        logits: Next-token logits of shape [B, 1, vocab_size].
        new_cache: Updated ModelKVCache.
        new_cache_valid_mask: Updated boolean mask of shape [B, max_seq_len].

    Constraints:
        Marks column `cache_index` valid, writes single-token K/V at `cache_index`,
        and must trace only once under `@jax.jit` across consecutive decode steps.
    """
```

- **实现约束**：将 `cache_valid_mask` 的第 `cache_index` 列标记为有效（`True`），向 `cache_index` 槽位写入单步 K/V，并且在 `@jax.jit` 装饰下跨连续解码步执行时 **只能触发一次 XLA Trace**。

在 `hw_inference.ipynb` 中运行 `run_section(model, "4")`（或执行 `pytest -v tests/test_inference.py -k part_4`）以验证本部分实现。

## 问题 5：采样策略与批量自回归生成（`model/generate.py`）

在 `model/generate.py` 中实现以下两个函数：

### 5.1 `sample_next_token(logits, rng_key, temperature=0.0, top_k=0)`

```python
def sample_next_token(
    logits: jax.Array,
    rng_key: jax.Array,
    temperature: float = 0.0,
    top_k: int = 0,
) -> jax.Array:
    """Sample the next token ID for each sequence in the batch.

    Args:
        logits: Unnormalized logits of shape [B, vocab_size].
        rng_key: JAX PRNG key.
        temperature: Sampling temperature. If <= 0.0, perform greedy argmax.
        top_k: If > 0 (and temperature > 0), restrict sampling to the top-k logits.

    Returns:
        Sampled token IDs of shape [B] (int32).
    """
```

- **接口契约**：输入 `logits: [B, V]`，输出形状 `[B]`、数据类型为 `int32` 的采样 token ID。
- **采样语义**：当 `temperature <= 0.0` 时执行贪婪解码 `argmax`；否则执行按温度缩放的分类分布采样（Temperature-Scaled Categorical Sampling），且当 `0 < top_k < V` 时，仅在概率最高的 `top_k` 个 logits 候选中进行采样。

### 5.2 `generate(params, prompt_ids, prompt_mask, config, max_new_tokens, rng_key, temperature=0.0, top_k=0)`

```python
@functools.partial(
    jax.jit,
    static_argnames=("config", "max_new_tokens", "temperature", "top_k"),
)
def generate(
    params: dict[str, Any],
    prompt_ids: jax.Array,
    prompt_mask: jax.Array,
    config: ModelConfig,
    max_new_tokens: int,
    rng_key: jax.Array,
    temperature: float = 0.0,
    top_k: int = 0,
) -> jax.Array:
    """End-to-end JIT-compiled prefill + jax.lax.scan batched decode.

    Args:
        params: Model parameter PyTree.
        prompt_ids: Left-padded prompt token IDs of shape [B, P] (int32).
        prompt_mask: Boolean/int mask of shape [B, P] (True/1 for real tokens).
        config: ModelConfig (static).
        max_new_tokens: Number of new tokens to generate (static, >= 1).
        rng_key: JAX PRNG key.
        temperature: Sampling temperature (static; <= 0.0 for greedy).
        top_k: Top-k cutoff (static; 0 disables top-k filtering).

    Returns:
        Generated token IDs of shape [B, max_new_tokens] (int32), excluding the prompt.
    """
```

- **接口契约**：输入 `prompt_ids`、`prompt_mask`（形状 `[B, P]`），输出 `generated_ids`（形状 `[B, max_new_tokens]`，`int32`，不包含原始提示词部分）。
- **核心约束**：
  - 使用 `@jax.jit` 编译，静态参数为 `config`、`max_new_tokens`、`temperature`、`top_k`；自回归解码循环必须使用 `jax.lax.scan` 实现（禁止编写 Python 解码 `for` 循环，以免展开庞大计算图并大幅拖慢 XLA 编译）。
  - 必须正确处理 `max_new_tokens == 1` 的边界情形（此时仅需 Prefill 与一次采样即可产出全部新 token）。
  - 每一步解码显式切分（split）PRNG key，确保相同随机种子下的随机采样完全可复现。
  - 左填充变长批量提示词的生成结果必须与逐条无填充 `B = 1` 独立运行的结果逐 token 完全一致。

在 `hw_inference.ipynb` 中运行 `run_section(model, "5")`（或执行 `pytest -v tests/test_inference.py -k part_5`）以验证本部分实现。

## 完整评分测试集与 TPU v5e Roofline 基准测试（Full Grading Suite & TPU v5e Roofline Benchmark）

完成全部 5 个部分后，在 **TPU v5e** 运行时中执行 `hw_inference.ipynb` 底部的最终评分单元：

```python
exit_code = run_all(model, benchmark=True)
assert exit_code == 0, "Some tests failed! See output above."
```

该评分流程会自动校验以下四类指标：

- **全量正确性校验**：将全部 5 个模块的输出与 `data/test_data.npz` 中预计算的参考基准（Golden Fixtures）逐项比对。
- **单次 XLA Trace 校验**：验证 `update_kv_cache` 与 `decode_step` 在 `@jax.jit` 下跨越不同 `cache_index` 步进时仅触发一次 XLA 编译追踪。
- **TPU v5e KV Cache 加速比测试**：基于 `configs/model_tiny.json`（$B = 2,\; P = 16,\; \text{max\_new\_tokens} = 12$），要求 JIT + `jax.lax.scan` 的 KV Cache 生成实现不仅在输出 token 上与无缓存逐步重算完全一致，还必须在 TPU v5e 上达到 **$\ge 100\times$** 的实测加速比。
- **批大小 Roofline 基准测试**：在 `bfloat16` 精度下测试不同批大小（`B = 1, 4, 16, 32`）的实测单 token 生成延迟（Time Per Output Token，TPOT）与系统吞吐量（`tok/s`），并与 TPU v5e HBM/MXU 理论 Roofline 边界进行对比。

### TPU v5e 单芯片 Roofline 理论建模参考

`model/utils.py` 中的 `estimate_tpu_v5e_roofline` 依据单颗 Google Cloud TPU v5e 芯片的硬件规格建立单步解码性能界限：

| 硬件参数 | TPU v5e 单芯片规格 |
| :--- | :--- |
| BF16 MXU 峰值算力 | $197\text{ TFLOP/s}$ ($1.97 \times 10^{14}\text{ FLOP/s}$) |
| HBM 峰值访存带宽 | $819\text{ GB/s}$ ($8.19 \times 10^{11}\text{ bytes/s}$) |
| 临界计算强度（Critical Arithmetic Intensity） | $\approx 240.5\text{ FLOP/byte}$ |

单步解码的访存时间下界与计算时间下界由模型权重读取、KV Cache 读取以及线性层/注意力 FLOPs 共同决定：

$$
T_{\text{mem}} = \frac{\text{Bytes}_{\text{weight}} + \text{Bytes}_{\text{KV}}}{819\text{ GB/s}}, \qquad
T_{\text{math}} = \frac{\text{FLOPs}_{\text{linear}} + \text{FLOPs}_{\text{attn}}}{197\text{ TFLOP/s}}, \qquad
\text{TPOT}_{\text{roofline}} = \max(T_{\text{mem}}, T_{\text{math}})
$$

### 自动化测试用例索引（`tests/test_inference.py`）

| 测试函数 | 对应模块 | 校验内容 |
| :--- | :---: | :--- |
| `test_part_1_1_rms_norm` | Part 1.1 | `rms_norm` 数值精度、`float32` 累加与 `bfloat16` 类型保持 |
| `test_part_1_2_apply_rope` | Part 1.2 | `apply_rope` 旋转结果、模长不变性与相对位置内积不变性 |
| `test_part_1_3_swiglu_mlp` | Part 1.3 | `swiglu_mlp` 输出与参考基准比对 |
| `test_part_2_1_init_kv_cache` | Part 2.1 | `init_kv_cache` 层数、全零初始化、静态形状与 PyTree 结构 |
| `test_part_2_2_update_kv_cache` | Part 2.2 | `update_kv_cache` 函数式切片写入、类型转换与单次 XLA Trace 验证 |
| `test_part_3_1_make_attention_mask` | Part 3.1 | `make_attention_mask` 因果 + 有效槽位联合布尔掩码 |
| `test_part_3_2_gqa_attention` | Part 3.2 | `gqa_attention` 零拷贝分组计算、掩码隔离与全掩码行无 NaN/Inf |
| `test_part_4_2_prefill` | Part 4.1 / 4.2 | 左填充提示词 Prefill（覆盖 tied 与 untied 输出头） |
| `test_part_4_3_decode_step` | Part 4.1 / 4.3 | 单步自回归解码输出、掩码更新与单次 XLA Trace 验证 |
| `test_part_5_1_sample_next_token` | Part 5.1 | 贪婪解码与温度 / Top-k 采样契约 |
| `test_part_5_2_generate` | Part 5.2 | 变长批处理与 `B = 1` 逐 token 一致性、`max_new_tokens == 1`、确定性随机采样 |
| `test_tpu_kv_cache_speedup` | 全链路性能 | TPU v5e 上 KV Cache + JIT + `jax.lax.scan` 达到 $\ge 100\times$ 加速比 |

## 提交要求（Submission）

将整个 `llmsys-hw7` 文件夹打包为 ZIP 压缩包并提交至 Canvas，需满足以下要求：

- 包含你已完成修改的全部 `model/` 源码文件。
- 包含保留完整评分校验与基准测试输出结果的 `hw_inference.ipynb`。
- 打包时排除所有隐藏目录与缓存目录（`.git`、`__pycache__`、`.ipynb_checkpoints`）。
