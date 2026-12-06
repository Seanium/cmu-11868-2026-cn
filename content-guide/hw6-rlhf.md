<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 偏好数据与奖励建模</div>
    <p>基于 Anthropic HH-RLHF 偏好对与左截断分词，训练 DistilBERT 标量奖励模型并实现 <code>MarginRankingLoss</code>（验证偏好准确率 $\ge 60\%$）。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. verl 风格解耦与单步 TD 优势</div>
    <p>拆解 Rollout 生成与 Policy 更新分离框架，严格对齐自回归状态移位、首个 EOS 动作与响应掩码边界，实现单步 TD 优势函数。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. PPO 裁剪目标与分类熵正则</div>
    <p>推导对数空间重要性采样比、双边裁剪梯度截断区间与数值稳定 LogSumExp 分类熵，规避 <code>NaN</code> 与符号反转陷阱。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 同分布评测与 Reward Hacking</div>
    <p>在同一测试提示集与同一奖励模型下对比 Base 与 RLHF 策略，从 KL 约束闭式解剖析奖励劫持根源与四模型显存扩展瓶颈。</p>
  </div>
</div>

本实战指南对应 CMU 11-868 **Assignment 6: Introduction to RLHF**（Fall 2026，满分 100 分）。作业要求在单机 PyTorch 环境下构建完整的强化学习人类反馈对齐（RLHF）流水线：先在人类偏好对上训练奖励模型，再借鉴 **verl** 与 **HybridFlow** 的 Rollout/Learner 解耦思想，使用近端策略优化（PPO）微调 **GPT-2** 策略模型，最后对训练前后策略执行受控评估与奖励劫持（Reward Exploitation）分析。前置理论与关联系统见 [L01 · LLM 系统导论](../lec01-intro/)、[L07 · 自回归生成与采样](../lec07-decoding/)、[L15 · ZeRO 显存优化](../lec15-zero/)、[L18 · 参数高效微调 PEFT](../lec18-peft/) 与 [L21 · SGLang 推理系统](../lec21-sglang-serving/)；后续推理部署见 [HW7 · TPU v5e 推理优化](../hw7-tpu-inference/)。

<div class="takeaway">

**版本与仓库命名说明**：Fall 2026 的 Assignment 6 主题为 **RLHF 对齐系统**，其官方克隆命令指向历史仓库 `llmsys_hw7.git` 并检出为本地目录 `llmsys_hw6`（因为 Fall 2025 曾将 DeepSpeed ZeRO+LoRA 与 SGLang 推理编为 HW6，而将 RLHF 编为 HW7）。本文第 1–7 节完整覆盖 Fall 2026 现行 RLHF 作业的全部规范、推导与排错；第 8 节作为延伸附录完整保留 Fall 2025 历史版 HW6（`llmsys_f25_hw6`：DeepSpeed ZeRO + LoRA 与 SGLang 推理系统）的全部实验细节。

</div>

---

## 1. 任务全景、系统架构与环境准备

### 1.1 分值结构、源码定位与验收门槛

本次作业共包含 3 个核心任务、4 处代码标记区间，总分 100 分：

| 任务模块 | 分值 | 目标源码与函数 | 源码标记 | 核心交付与硬性验收标准 |
| :--- | :---: | :--- | :--- | :--- |
| **Problem 1：奖励模型** | **40** | `src/reward_model.py` 中的 `RewardModelTrainer.compute_loss` | `ASSIGN6_1` | 基于 `MarginRankingLoss(margin=1)` 计算可微标量损失与 `[batch_size]` 奖励张量；通过单元测试且验证偏好准确率 **$\ge 60\%$** |
| **Problem 2：RLHF 训练器** | **40** | `src/rlhf_trainer.py` 中的 `_compute_gae`、`_train_step_custom`、`_compute_entropy` | `ASSIGN6_2_1`、`ASSIGN6_2_2`、`ASSIGN6_2_3` | 完成单步 TD 优势、PPO 裁剪代理目标与分类熵；通过全部单元测试并在 `plots/rlhf_training_curves.png` 中展示奖励提升 |
| **Problem 3：评估与分析** | **20** | `scripts/evaluate.py` 端到端评估流水线 | — | 在同一测试集与同一训练好的奖励模型下对比 Base 与 RLHF 策略，提交 `plots/reward_comparison.png`、指标 JSON 与生成样本并分析 Reward Exploitation |

<div class="intuition-box">
<div class="box-label">实验边界与先修阅读</div>

- **合理预期**：小型 DistilBERT 奖励模型搭配基础 GPT-2 底座**并不能保证**输出真正有用（Helpful）或无害（Harmless）的回答。作业的核心目标是打通奖励学习、Token 级优势估计、PPO 策略更新的数学与工程链路，并亲眼观测优化代理奖励时的失效模式。
- **官方推荐阅读**：RLHF 导论、PPO 原论文（Schulman et al., 2017）、**verl** 官方文档与 **HybridFlow** 论文（提供大规模分布式 RLHF 系统背景；课程 Week 15 的 **ReaLHF** 亦属同类架构，但本作业无需实现分布式多机调度）。

</div>

### 1.2 单机 verl 风格流水线与四模型显存架构

在标准 PPO-RLHF 系统中，训练循环同时耦合**自回归推理**（Rollout 生成轨迹）与**密集反向传播**（Policy / Value 参数更新）两类截然不同的计算负载。本作业的代码框架借鉴 verl / HybridFlow 的数据流解耦设计，将单步迭代拆分为两大阶段：

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ 阶段 A · Rollout 生成与轨迹评分（纯前向推理，无梯度图）                       │
│                                                                            │
│  Prompt Batch ──► Actor / Policy (π_old, T=1, top_p=1, 无 top_k)           │
│                       │ 自回归生成完整序列（Prompt + Response + 首个 EOS）   │
│                       ▼                                                    │
│        ┌──────────────┼──────────────┬──────────────────────┐              │
│        ▼              ▼              ▼                      ▼              │
│  旧策略对数概率   冻结参考策略 π_ref  价值网络 V_old      奖励模型 R_ψ      │
│  log π_old(a|s)   log π_ref(a|s)     V(s_t) 估值       DistilBERT 序列分   │
│        └──────────────┴──────────────┴──────────────────────┘              │
│                       │ 构造 response_mask、每步 KL 惩罚与末端序列奖励       │
│                       ▼                                                    │
│              _compute_gae (ASSIGN6_2_1)：单步 TD 目标 y_t 与优势 A_t        │
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │ 整批轨迹冻结为固定经验池
                                        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 阶段 B · Policy / Value 更新（重复执行 verl.ppo_epochs 轮）                  │
│                                                                            │
│  当前策略 π_θ 前向 ──► 新对数概率 log π_θ(a|s) + 词表 logits                │
│                       ├─► _compute_entropy (ASSIGN6_2_3)：掩码平均分类熵 H  │
│                       └─► _train_step_custom (ASSIGN6_2_2)：               │
│                             L_policy (PPO Clip) + c_v L_value - c_e H      │
│                                     │                                      │
│                                     ▼ 反向传播 + Adam 更新 π_θ 与 V_φ      │
└────────────────────────────────────────────────────────────────────────────┘
```

**为什么单机运行也会迅速吃紧显存？**

框架默认在单设备上**未启用混合精度（纯 FP32）也未启用分布式分片**，并且同时在内存中维护独立的 **Policy**、**Reference** 与 **Value** 三个 GPT-2 主干网络（评分阶段还需加载 DistilBERT 奖励模型）：

| 模型角色 | 主干结构 | 是否可训练 | FP32 静态状态构成（参数量记为 $\Phi$） | 单副本静态开销 |
| :--- | :--- | :---: | :--- | :--- |
| **Policy（Actor）$\pi_\theta$** | GPT-2（~124M） | 是 | 权重 $4\Phi$ + 梯度 $4\Phi$ + Adam 状态 $8\Phi$ | $16\Phi$（约 2.0 GB） |
| **Value（Critic）$V_\phi$** | GPT-2 + 标量头 | 是 | 权重 $4\Phi$ + 梯度 $4\Phi$ + Adam 状态 $8\Phi$ | $16\Phi$（约 2.0 GB） |
| **Reference $\pi_{\text{ref}}$** | 冻结 GPT-2 | 否 | 仅 FP32 权重 $4\Phi$（无梯度与优化器） | $4\Phi$（约 0.5 GB） |
| **Reward $R_\psi$** | 冻结 DistilBERT（~66M） | 否 | 仅 FP32 权重 $4\Phi_{\text{RM}}$ | $4\Phi_{\text{RM}}$（约 0.26 GB） |

单在 GPT-2（124M）规模下，纯静态状态已达约 4.8 GB；一旦叠加上下文长度 `rollout_max_length` 与批次大小 `rollout_batch_size` 对应的前向激活（含 $[B, T, |V|]$ 词表 Logits 张量，GPT-2 词表 $|V| = 50{,}257$，仅单份 FP32 logits 在 $B=8, T=256$ 时即占 $8 \times 256 \times 50{,}257 \times 4 \approx 412\text{ MB}$，保留多份计算图会迅速成倍放大），消费级 GPU 便可能触发 OOM。**因此显存不足时的第一调优手段是调低 `verl.rollout_batch_size` 与 `verl.rollout_max_length`**。

当这套四模型架构放大至工业级 7B–70B 大模型时，Actor 与 Critic 两套可训练副本各自都要承受混合精度 Adam 的 $16\Phi$ 静态显存（合计超过 $32\Phi$，外加冻结 Reference 与 Reward 模型的 $4\Phi$ 权重）。正是为了突破这一显存墙，生产级 RLHF 系统（verl / HybridFlow / ReaLHF / DeepSpeed-Chat）必须结合 [L15 · ZeRO 显存优化](../lec15-zero/) 对参数、梯度和优化器状态分片，或在 Rollout 与 Training 阶段间执行参数重分片（Resharding）与 CPU Offload。通过下方交互模拟器定量感受多卡规模下的静态显存切分：

<div class="interactive-widget" data-widget="llmsys-zero-mem"></div>

- **动手实验 1**：将模型规模设为 `7B`、`N_d = 8`、`ZeRO Stage = 0 (DDP)`，读取单模型静态显存（`112.0 GB`）；在四模型 RLHF 中，Actor + Critic 两套可训练状态将令静态需求直接翻倍至 `224+ GB`，单张 80 GB H100 完全无法承载。
- **动手实验 2**：将 `ZeRO Stage` 依次切至 `Stage 1 → 2 → 3`，观察单卡静态显存如何逐步降至 `24.5 GB → 15.8 GB → 14.0 GB`，理解为何 verl / HybridFlow 在训练阶段用 ZeRO-3 / FSDP 切分 Actor 与 Critic，而在 Rollout 阶段又需重新聚合权重以换取高吞吐解码。

### 1.3 开发环境搭建与 Anthropic HH-RLHF 数据预处理

作业要求 **Python 3.10–3.13**。完整训练强烈推荐使用 CUDA GPU；离线单元测试在纯 CPU 上即可快速跑通，但完整 PPO 训练在 CPU 上耗时极长。所有命令均须在**仓库根目录**下执行（首次下载模型和数据集需要联网并预留充足磁盘空间）：

```bash
# 1. 克隆仓库（注意官方仓库名为 llmsys_hw7.git，检出至本地目录 llmsys_hw6）
git clone https://github.com/llmsystem/llmsys_hw7.git llmsys_hw6
cd llmsys_hw6

# 2. 创建并激活 Python 虚拟环境
python3 -m venv .venv
source .venv/bin/activate

# 3. 安装依赖包
python -m pip install -r requirements.txt
```

在运行任何训练脚本前，必须先执行数据准备与完整性校验：

```bash
# 下载、过滤并切分 Anthropic/hh-rlhf 数据集
python scripts/prepare_data.py \
  --dataset Anthropic/hh-rlhf \
  --output_dir data \
  --max_samples 10000 \
  --seed 42

# 校验生成的 6 个 JSON 数据文件格式与切分一致性
python scripts/prepare_data.py --output_dir data --validate
```

**数据清洗、采样与切分规则**（`scripts/prepare_data.py` 内部契约）：

1. **双源采样**：同时从 `Anthropic/hh-rlhf` 的 `helpful-base` 与 `harmless-base` 子集抽样 chosen/rejected 对话对。
2. **前缀一致性**：强制要求 chosen 与 rejected 对话共享完全一致的对话前缀（Prompt）。
3. **长度过滤**：仅保留最终回复（Final Response）字符长度位于 **$[10, 500]$ 字符**区间内的样本。
4. **提示去重与确定性切分**：每个唯一 Prompt 仅保留一对样本；在切分前通过 `--max_samples` 截断总接收样本上限；随后以固定种子（`--seed 42`）确定性打乱，并按 **80% 训练 / 10% 验证 / 10% 测试**（含取整）切分为 6 个文件：

| 生成文件路径 | 数据来源切分 | 核心用途与使用纪律 |
| :--- | :---: | :--- |
| `data/preference_data.json` | Train (80%) | 奖励模型训练集偏好对 |
| `data/preference_data_val.json` | Val (10%) | 奖励模型验证集：用于最佳检查点选择与超参调优 |
| `data/preference_data_test.json` | Test (10%) | 奖励模型留出测试集：仅用于最终报告，严禁参与调参 |
| `data/train_prompts.json` | Train (80%) | PPO 策略 Rollout 训练提示词 |
| `data/val_prompts.json` | Val (10%) | PPO 策略验证与 `best_rlhf_model` 检查点选择 |
| `data/eval_prompts.json` | Test (10%) | Problem 3 最终 Base vs RLHF 策略评测提示词 |

---

## 2. Problem 1：奖励模型与 MarginRankingLoss（40 分）

### 2.1 DistilBERT 奖励模型结构与左截断机制

Problem 1 要求补全 `src/reward_model.py` 中标记为 `ASSIGN6_1` 的 `RewardModelTrainer.compute_loss`。框架已提供奖励模型定义，其前向计算链路非常清晰：

```text
(Prompt + Response) ──► 左截断分词（保留末尾最终回复）
                    ──► DistilBERT 编码器
                    ──► 首 Token 隐状态 h_0 ∈ R^{B × d}（[CLS] 表示）
                    ──► 标量线性回归头 Linear(d → 1) + squeeze(-1)
                    ──► 标量奖励 r ∈ R^{B}
```

<div class="intuition-box">
<div class="box-label">为什么奖励模型分词必须采用左截断（Left Truncation）？</div>

Anthropic HH-RLHF 包含大量多轮对话，而 chosen 与 rejected 两条样本的**前缀历史完全相同，差异仅出现在最后一轮回复**。如果按常规右截断（丢弃尾部），超出最大长度（例如 512 tokens）的长对话会直接把最后一轮回复截掉，导致 chosen 与 rejected 的输入 token 序列完全一致——模型收到的是完全相同的特征却被要求给出不同分数，梯度必然充满噪声。采用**左截断**（优先丢弃过长的早期历史前缀）可确保最终回复始终留在 DistilBERT 感受野内。

</div>

### 2.2 MarginRankingLoss 数学推导与梯度剖析

给定一个包含 $B$ 个偏好对的 mini-batch，设第 $i$ 个样本的优选回答与劣选回答经奖励模型前向得到的标量分数分别为 $r_c^{(i)} = R_\psi(x^{(i)}, y_c^{(i)})$ 与 $r_r^{(i)} = R_\psi(x^{(i)}, y_r^{(i)})$。

<div class="formula-card">
<div class="box-label">Problem 1 核心损失：Pairwise MarginRankingLoss（margin = 1, target = +1）</div>

PyTorch 的 `nn.MarginRankingLoss(margin=m, reduction="mean")` 接收三元组 $(x_1, x_2, y)$，其中 $y \in \{+1, -1\}$：

$$\mathcal{L}_{\text{margin}}(r_c, r_r, y) = \frac{1}{B} \sum_{i=1}^{B} \max\!\Bigl(0,\; -y_i \cdot \bigl(r_c^{(i)} - r_r^{(i)}\bigr) + m\Bigr)$$

在本作业中固定 $m = 1$、$y_i = +1$（要求 $r_c^{(i)}$ 高于 $r_r^{(i)}$ 至少 1 个单位间隔），代入化简得：

$$\mathcal{L}_{\text{margin}}(r_c, r_r) = \frac{1}{B} \sum_{i=1}^{B} \max\!\Bigl(0,\; 1 - \bigl(r_c^{(i)} - r_r^{(i)}\bigr)\Bigr)$$

</div>

进一步展开单样本损失 $\ell_i = \max(0,\, 1 - \Delta_i)$（记间隔 $\Delta_i = r_c^{(i)} - r_r^{(i)}$）对两路奖励输出的次梯度：

$$\frac{\partial \ell_i}{\partial r_c^{(i)}} = \begin{cases} -1, & \Delta_i < 1 \\ 0, & \Delta_i \ge 1 \end{cases}, \qquad \frac{\partial \ell_i}{\partial r_r^{(i)}} = \begin{cases} +1, & \Delta_i < 1 \\ 0, & \Delta_i \ge 1 \end{cases}$$

当执行梯度下降 $\psi \leftarrow \psi - \eta \nabla_\psi \mathcal{L}_{\text{margin}}$ 时：
- **未满足间隔的活跃样本**（$r_c^{(i)} - r_r^{(i)} < 1$）：沿 $-\nabla_\psi \ell_i = +\nabla_\psi r_c^{(i)} - \nabla_\psi r_r^{(i)}$ 方向更新，直接拉高 $r_c^{(i)}$、压低 $r_r^{(i)}$；
- **已达间隔的饱和样本**（$r_c^{(i)} - r_r^{(i)} \ge 1$）：梯度严格归零，模型停止在已经区分充分的样本上过度放大奖励绝对值。

{% details 展开推导：MarginRankingLoss 与 Bradley-Terry（InstructGPT）损失的数学对比 %}

工业界 RLHF（如 InstructGPT、Llama 2）最常使用的偏好损失是 **Bradley-Terry 对数似然损失**：

$$\mathcal{L}_{\text{BT}}(r_c, r_r) = -\frac{1}{B} \sum_{i=1}^{B} \log \sigma\!\bigl(r_c^{(i)} - r_r^{(i)}\bigr), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

对其关于间隔 $\Delta_i = r_c^{(i)} - r_r^{(i)}$ 求导：

$$\frac{\partial \bigl(-\log \sigma(\Delta_i)\bigr)}{\partial \Delta_i} = -\frac{\sigma(\Delta_i)\bigl(1 - \sigma(\Delta_i)\bigr)}{\sigma(\Delta_i)} = -\bigl(1 - \sigma(\Delta_i)\bigr) = -\sigma(-\Delta_i)$$

对比两种损失的动力学特性：

| 对比维度 | `MarginRankingLoss(margin=1)`（本作业） | Bradley-Terry $-\log\sigma(\Delta)$ |
| :--- | :--- | :--- |
| **$\Delta_i \ge 1$ 时的梯度** | 严格为 $0$（硬间隔截断，天然抑制奖励发散） | $-\sigma(-\Delta_i) < 0$（永不为零，若无 L2/均值正则易导致奖励尺度无限膨胀） |
| **$\Delta_i \ll 0$ 错分样本梯度** | 恒定为 $-1$（线性惩罚，对标注噪声较稳健） | 趋近于 $-1$（同样近似线性惩罚） |
| **$\Delta_i \in (0, 1)$ 边界样本** | 仍给予全额梯度 $-1$，强迫拉大间隔至 $1$ | 梯度从 $-0.5$ 平滑衰减至 $-0.269$ |
| **概率校准解释** | 仅排序间隔，不直接输出偏好概率 | $\sigma(r_c - r_r)$ 直接对应人类偏好 chosen 的后验概率 |

此外，两类损失都仅依赖**差值** $r_c - r_r$，因此对全局平移 $R_\psi \mapsto R_\psi + c$ 完全不变——这也是为什么评估不同策略时必须使用**同一个**奖励模型检查点做相对比较，而不能跨不同奖励模型比较绝对分数。

{% enddetails %}

### 2.3 实现契约、参考模式与训练验收

`RewardModelTrainer.compute_loss` 必须严格满足四项接口约束：
1. 分别对 chosen 序列与 rejected 序列执行前向计算，各输出一个标量奖励；
2. 将两路输出整理为形状严格等于 **`[batch_size]`** 的一维浮点张量 `chosen_rewards` 与 `rejected_rewards`（若模型返回 `[batch_size, 1]`，需使用 `.squeeze(-1)`，切忌用 `.squeeze()` 导致 `batch_size == 1` 时坍缩成 0 维标量！）；
3. 构造全 `+1` 目标张量 `targets = torch.ones_like(chosen_rewards)`（自动匹配设备与浮点类型），送入框架提供的 `MarginRankingLoss(margin=1.0)`；
4. 返回三元组 **`(loss, chosen_rewards, rejected_rewards)`**，并确保 `loss` 完整挂接计算图（**严禁**对模型输出调用 `.detach()`、`.item()` 或包裹 `torch.no_grad()`）。

{% details 参考实现模式：Problem 1 `RewardModelTrainer.compute_loss`（ASSIGN6_1） %}

```python
# src/reward_model.py — ASSIGN6_1 参考模式
# 注意：实际方法签名与模型前向参数名（如 input_ids / attention_mask）请以仓库现有骨架为准

def compute_loss(
    self,
    chosen_input_ids: torch.Tensor,
    chosen_attention_mask: torch.Tensor,
    rejected_input_ids: torch.Tensor,
    rejected_attention_mask: torch.Tensor,
):
    # 1. 前向计算 chosen 与 rejected 的标量奖励，保持计算图可微
    chosen_rewards = self.model(
        input_ids=chosen_input_ids,
        attention_mask=chosen_attention_mask,
    ).squeeze(-1)   # 保证形状为 [batch_size]，避免 batch_size=1 时变成 0D

    rejected_rewards = self.model(
        input_ids=rejected_input_ids,
        attention_mask=rejected_attention_mask,
    ).squeeze(-1)   # 保证形状为 [batch_size]

    # 2. 正目标张量 (+1)，要求 chosen_rewards > rejected_rewards 至少达到 margin=1
    targets = torch.ones_like(chosen_rewards)

    # 3. 使用框架初始化的 MarginRankingLoss(margin=1.0)
    loss = self.criterion(chosen_rewards, rejected_rewards, targets)

    return loss, chosen_rewards, rejected_rewards
```

**细节核对**：
- 若 `self.model(...)` 已返回 `[batch_size]`，`.squeeze(-1)` 仍是安全幂等操作（仅当尾维大小为 1 时移除）；若 `batch_size = 1` 且模型输出 `[1]`，`.squeeze(-1)` 会将其压缩成 0D 标量！更防御性的写法是 `.reshape(-1)`（当且仅当确定每个样本输出 1 个标量时，`reshape(-1)` 恒保证输出 `[batch_size]`，哪怕 `batch_size == 1` 也是 `[1]`）。
- 验证集计算偏好准确率时严格按 `chosen_reward > rejected_reward` 统计，**相等（ties）记为错误**。

{% enddetails %}

**启动训练与产物核对**：

```bash
python scripts/train_reward_model.py
```

脚本运行结束后会自动产生以下关键产物：
- `outputs/reward_model/best_reward_model.pt`：按**验证偏好准确率**（`chosen_reward > rejected_reward` 占比，平局算错）筛选的最佳检查点；
- 最终轮次模型检查点（独立保存，不覆盖 best）；
- `logs/reward_model_metrics.json`、`logs/reward_model_config.yaml` 与 `logs/reward_model_training_curves.png`。

**验收硬门槛**：实验必须达到 **$\ge 60\%$ 验证偏好准确率**，并且必须**分别报告验证集准确率与测试集准确率**。若最终运行低于 60%，必须附上诊断分析（检查数据量是否过小、学习率是否过高导致 MarginLoss 震荡、或是否因未用 `reshape(-1)`/`squeeze(-1)` 引发广播错误）。

---

## 3. Problem 2：verl 风格 PPO 训练器实现（40 分）

Problem 2 集中在 `src/rlhf_trainer.py` 的三个标记区间：`_compute_gae`（`ASSIGN6_2_1`）、`_train_step_custom`（`ASSIGN6_2_2`）与 `_compute_entropy`（`ASSIGN6_2_3`）。这三段代码共同构成了 PPO 策略梯度更新的数学内核。

### 3.1 核心系统难点：自回归状态移位、响应掩码与 EOS 边界

在动手实现任何一行 PPO 公式之前，必须先彻底理清语言模型 MDP 中**状态（State）、动作（Action）与响应掩码（Response Mask）的下标对齐关系**。作业中超过一半的单元测试失败都源于 1 位下标偏移（Off-by-one）。

在自回归语言模型中，给定长度为 $L$ 的完整拼接序列 $x_0, x_1, \dots, x_{L-1}$：
- 位置 $t$ 的前缀状态 $s_t = (x_0, \dots, x_t)$ 用于**预测并采样下一个 Token** $a_t = x_{t+1}$；
- 因此有效决策步共有 $T = L - 1$ 个状态位置：$t \in \{0, 1, \dots, L - 2\}$，每个状态 $t$ 对应的动作是 $x_{t+1}$。

假设某条样本包含 3 个 Prompt Token（$p_0, p_1, p_2$）、2 个 Response Token（$y_0, y_1$）、1 个首个 `<EOS>` Token 以及 2 个 `<PAD>` Token（总长 $L=8$，决策步长 $T=7$）：

```text
序列下标 i:        0       1       2       3       4       5       6       7
Token 序列:      [ p_0 |   p_1 |   p_2 |   y_0 |   y_1 | <EOS> | <PAD> | <PAD> ]
                  ├─────── Prompt ─────┤├────── Response ─────┤├── Padding ──┤

状态下标 t:          0       1       2       3       4       5       6
预测动作 a_t:       p_1     p_2     y_0     y_1   <EOS>   <PAD>   <PAD>
                    ───     ───     ───     ───    ─────   ─────   ─────
归属类型:          Prompt  Prompt  Resp    Resp   首 EOS   Pad     Pad
response_mask[t]:    0       0       1       1       1       0       0
next_mask[t]:        0       1       1       1       0       0       0
                                     ▲       ▲       ▲
                                  首响应态 中间态  末响应态(末步自举=0, 挂载序列奖励 R_RM)
```

<div class="intuition-box">
<div class="box-label">三条不可违背的掩码边界规则</div>

1. **排除纯 Prompt 状态**：预测 $p_1, p_2$ 的状态 $t=0, 1$ 属于用户输入，策略模型并未做决策，掩码必须为 `0`；但预测**首个回复 Token** $y_0$ 的状态 $t=2$（即最后一个 Prompt Token 所在位置）已经属于策略动作，掩码为 `1`。
2. **包含首个 EOS 动作**：预测第一个 `<EOS>` 的状态（上例 $t=4$）决定了模型何时主动停止生成，必须包含在掩码内（`mask = 1`）。若把 `<EOS>` 屏蔽掉，策略将失去停止生成的梯度信号，极易退化为无休止重复输出直至撞上 `rollout_max_length`。
3. **排除 EOS 之后的 Padding 与无效状态**：`<EOS>` 之后的所有位置掩码均为 `0`，且 `_compute_gae` 返回的优势与目标张量在掩码外**必须严格为零**。

</div>

### 3.2 `ASSIGN6_2_1`：单步 TD 优势函数与 GAE 退化推导

框架中函数名仍保留通用命名 `_compute_gae`，但作业明确要求实现**简化版单步时序差分（One-step TD）优势计算**，并且配置项 `ppo_gae_lambda` 在此简化计算中**不使用**。

<div class="formula-card">
<div class="box-label">Problem 2.1 核心公式：单步 TD 目标与优势函数（ASSIGN6_2_1）</div>

设状态步长为 $T$，输入包括每步奖励 $r_{b, t}$、价值网络估计 $V_{b, t}$、折扣因子 $\gamma \in (0, 1]$ 与二值响应掩码 $M_{b, t} \in \{0, 1\}$（形状均为 `[batch_size, seq_len]`）。

定义下一步有效掩码与下一步价值：

$$M^{\text{next}}_{b, t} = \begin{cases} M_{b, t+1}, & t < T - 1 \\ 0, & t = T - 1 \end{cases}, \qquad V^{\text{next}}_{b, t} = \begin{cases} V_{b, t+1}, & t < T - 1 \\ 0, & t = T - 1 \end{cases}$$

则每个状态的 **单步 TD 目标**（Return）与 **优势**（Advantage）为：

$$y_{b, t} = M_{b, t} \cdot \Bigl(r_{b, t} + \gamma \cdot M^{\text{next}}_{b, t} \cdot V^{\text{next}}_{b, t}\Bigr)$$

$$A_{b, t} = M_{b, t} \cdot \Bigl(y_{b, t} - V_{b, t}\Bigr) = M_{b, t} \cdot \Bigl(r_{b, t} + \gamma \cdot M^{\text{next}}_{b, t} \cdot V^{\text{next}}_{b, t} - V_{b, t}\Bigr)$$

</div>

{% details 展开推导：为什么 λ = 0 时完整 GAE(γ, λ) 严格退化为单步 TD 优势？ %}

一般形式的广义优势估计 **GAE($\gamma, \lambda$)** 定义为多步 TD 残差的指数加权和：

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

$$\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{T - 1 - t} (\gamma \lambda)^l \delta_{t+l} = \delta_t + (\gamma\lambda)\delta_{t+1} + (\gamma\lambda)^2 \delta_{t+2} + \cdots$$

改写为反向递推形式：

$$\hat{A}_t = \delta_t + \gamma \lambda \cdot M^{\text{next}}_t \cdot \hat{A}_{t+1}$$

现在考察两个极端情形：
1. **当 $\lambda = 1$（蒙特卡洛回报）**：所有中间价值项两两抵消（Telescoping Sum），$\hat{A}_t = \sum_{l=0}^{T-1-t} \gamma^l r_{t+l} - V(s_t)$，无偏但方差最大；
2. **当 $\lambda = 0$（单步 TD，本作业采用）**：$(\gamma \lambda)^0 = 1$，而所有 $l \ge 1$ 的项系数均为 $0$，于是：
   $$\hat{A}_t^{\text{GAE}(\gamma, 0)} = \delta_t = r_t + \gamma \cdot M^{\text{next}}_t \cdot V(s_{t+1}) - V(s_t)$$
   对应的 TD 目标即为 $y_t = \hat{A}_t + V(s_t) = r_t + \gamma \cdot M^{\text{next}}_t \cdot V(s_{t+1})$。

**末端边界验证**：回顾上节示例（有效掩码 $M = [0, 0, 1, 1, 1, 0, 0]$，序列末尾有效状态为 $t=4$）：
- 在 $t=3$：$M^{\text{next}}_3 = M_4 = 1$，故 $y_3 = r_3 + \gamma V_4$，$A_3 = r_3 + \gamma V_4 - V_3$；
- 在 $t=4$（最终响应态）：$M^{\text{next}}_4 = M_5 = 0$，自举项 $\gamma \cdot 0 \cdot V_5 = 0$，故 $y_4 = r_4$（即整条回复的奖励模型分数 $R_{\text{RM}}$ 加上该步可选 KL 惩罚），$A_4 = r_4 - V_4$；
- 在 $t=0, 1, 5, 6$（Prompt 与 Padding 态）：$M_t = 0$，乘以 $M_t$ 后严格输出 $y_t = 0, A_t = 0$。

特别注意：若你在 $t=4$ 忘记乘以 $M^{\text{next}}_4$，就会把 Padding 位置 $t=5$ 的垃圾价值估计 $V_5$ 错误自举进最终响应态，直接污染整个序列的奖励归因！

{% enddetails %}

{% details 参考实现模式：Problem 2.1 `_compute_gae`（ASSIGN6_2_1） %}

```python
# src/rlhf_trainer.py — ASSIGN6_2_1 参考模式（全向量化实现，无 Python 循环）
# 注意：确认仓库中 _compute_gae 的确切返回值数量与顺序（常见为 advantages, returns）

def _compute_gae(
    self,
    rewards: torch.Tensor,         # [B, T]
    values: torch.Tensor,          # [B, T]
    response_mask: torch.Tensor,   # [B, T]，1 表示有效响应状态，0 表示 Prompt/Pad
    gamma: float,
):
    mask = response_mask.to(dtype=values.dtype)

    # 构造右移一位后的 next_values 与 next_mask，末位补 0
    next_values = torch.zeros_like(values)
    next_values[:, :-1] = values[:, 1:]

    next_mask = torch.zeros_like(mask)
    next_mask[:, :-1] = mask[:, 1:]

    # 单步 TD 目标：末响应态因 next_mask == 0 自动零自举
    returns = (rewards + gamma * next_values * next_mask) * mask

    # 优势函数 = TD 目标 - 当前价值估计，掩码外严格清零
    advantages = (returns - values) * mask

    return advantages, returns
```

**工程要点**：
- `mask = response_mask.to(dtype=values.dtype)` 可兼容 `bool`、`long`、`float32` 任意输入掩码类型。
- 检查仓库中调用方是否对 `advantages` 做额外的掩码归一化（Advantage Normalization / Whitening），以及 `_compute_gae` 单元测试是否断言**未归一化**的精确单步 TD 数值——切勿在 `_compute_gae` 内部私自添加未要求的归一化，以免破坏单元测试数值比对。

{% enddetails %}

### 3.3 `ASSIGN6_2_2`：PPO 裁剪代理目标、总损失与采样一致性

在阶段 B 的每次内循环更新中（对同一 Rollout 批次执行 `verl.ppo_epochs` 轮优化），当前策略 $\pi_\theta$ 相对采样时的旧策略 $\pi_{\theta_{\text{old}}}$ 已经发生偏移。PPO 通过 **重要性采样比**（Importance Sampling Ratio）修正分布差异，并施加硬裁剪以限制单次更新步幅。

<div class="formula-card">
<div class="box-label">Problem 2.2 核心公式：PPO-Clip 策略损失与总目标（ASSIGN6_2_2）</div>

1. **对数空间计算重要性采样比**：
   $$\rho_{b, t}(\theta) = \frac{\pi_\theta(a_{b,t} \mid s_{b,t})}{\pi_{\theta_{\text{old}}}(a_{b,t} \mid s_{b,t})} = \exp\!\Bigl(\log \pi_\theta(a_{b,t} \mid s_{b,t}) - \log \pi_{\theta_{\text{old}}}(a_{b,t} \mid s_{b,t})\Bigr)$$

2. **双路代理目标与悲观下界（Pessimistic Lower Bound）**：
   $$L^{(1)}_{b, t}(\theta) = \rho_{b, t}(\theta)\, \hat{A}_{b, t}, \qquad L^{(2)}_{b, t}(\theta) = \operatorname{clip}\!\bigl(\rho_{b, t}(\theta),\, 1 - \epsilon,\, 1 + \epsilon\bigr)\, \hat{A}_{b, t}$$

   $$\mathcal{L}_{\text{policy}}(\theta) = -\frac{\sum_{b, t} M_{b, t} \cdot \min\!\bigl(L^{(1)}_{b, t}(\theta),\, L^{(2)}_{b, t}(\theta)\bigr)}{\max\!\bigl(\sum_{b, t} M_{b, t},\; 10^{-8}\bigr)}$$

3. **包含价值回归与熵奖励的总最小化损失**：
   $$\mathcal{L}_{\text{total}}(\theta, \phi) = \mathcal{L}_{\text{policy}}(\theta) + c_v\, \mathcal{L}_{\text{value}}(\phi) - c_e\, \mathcal{H}(\pi_\theta)$$
   其中 $c_v =$ `training.ppo_value_coef`，$c_e =$ `training.ppo_entropy_coef`，$\epsilon =$ `verl.ppo_clip_eps`。

</div>

**分段梯度剖析：为什么 `min` + `clip` 能精确构成信赖域护栏？**

对单个有效响应位置 $(b, t)$ 的最大化目标 $J_{b,t}(\theta) = \min\bigl(\rho \hat{A},\; \operatorname{clip}(\rho, 1-\epsilon, 1+\epsilon)\hat{A}\bigr)$ 分两种符号情形展开：

| 优势符号 | 比率区间 $\rho_t(\theta)$ | 生效分支 $J_{b,t}$ | 梯度 $\nabla_\theta J_{b,t}$ | 物理含义 |
| :--- | :--- | :--- | :--- | :--- |
| **$\hat{A}_t > 0$（好动作，应提高概率）** | $\rho_t \le 1 + \epsilon$ | $\rho_t \hat{A}_t$ | $\hat{A}_t \nabla_\theta \rho_t \ne 0$ | 正常鼓励提高 $\pi_\theta(a_t \mid s_t)$ |
| **$\hat{A}_t > 0$（好动作，已过度提高）** | $\rho_t > 1 + \epsilon$ | $(1 + \epsilon)\hat{A}_t$ | **$0$（梯度截断）** | 禁止继续拉大概率，防止策略单步崩塌 |
| **$\hat{A}_t < 0$（差动作，应降低概率）** | $\rho_t \ge 1 - \epsilon$ | $\rho_t \hat{A}_t$ | $\hat{A}_t \nabla_\theta \rho_t \ne 0$ | 正常惩罚压低 $\pi_\theta(a_t \mid s_t)$ |
| **$\hat{A}_t < 0$（差动作，已过度降低）** | $\rho_t < 1 - \epsilon$ | $(1 - \epsilon)\hat{A}_t$ | **$0$（梯度截断）** | 禁止继续压低概率，维持旧策略邻域稳定 |

**关键细节校验**：
- **负号与熵正则方向**：优化器执行**最小化**，而我们希望**最大化**策略代理目标 $J$ 与策略熵 $\mathcal{H}(\pi_\theta)$（鼓励探索、防止分布过早坍缩到单一高频词）。因此策略损失取 $-\bar{J}$，熵奖励项在总损失中必须是**减号** `- ppo_entropy_coef * entropy`！若错写成加号，优化器会主动最小化熵，导致 GPT-2 迅速退化为复读机。
- **首轮 PPO 内循环验证**：在每个 Rollout 批次的第 1 轮更新（`ppo_epoch == 0`）且参数尚未更新前，当前策略与旧策略完全一致，故 $\log \pi_\theta - \log \pi_{\text{old}} = 0 \implies \rho_t \equiv 1.0$，此时裁剪比例（Clip Fraction）必然为 `0.0`；从第 2 轮更新开始，$\rho_t$ 偏离 $1.0$，裁剪机制正式介入。
- **Rollout 采样分布与评估采样的本质差异**：
  - **训练 Rollout 阶段**：必须从**未经修改的原始策略分布**采样（`temperature = 1.0`、`top_p = 1.0`、禁用 `top_k`），使其与 PPO 计算的 $\log \pi_{\theta_{\text{old}}}(a_t \mid s_t)$ 严格同分布。若在 Rollout 时擅自开启低温或 Top-p 截断，实际采样的动作分布 $q(a_t \mid s_t) \ne \pi_{\theta_{\text{old}}}(a_t \mid s_t)$，导致真实重要性权重本应为 $\pi_\theta / q$ 却被错算成 $\pi_\theta / \pi_{\theta_{\text{old}}}$，引入系统性 Off-policy 偏差甚至梯度发散。
  - **推理评估阶段**：评估不涉及策略梯度反传，可以自由启用 `temperature` 与 `top_p` 采样以提升可读性（但 Base 与 RLHF 策略必须使用完全相同的采样超参）。
- **长度截断与整批内循环**：`verl.rollout_max_length` 定义的是 **Prompt + Response 的总 Token 上限**，框架会自动将过长 Prompt 截断至其一半（`rollout_max_length // 2`），确保至少留出一半上下文空间供策略生成回复。每个 Rollout 批次作为整体执行 `verl.ppo_epochs` 次策略与价值更新。

{% details 参考实现模式：Problem 2.2 `_train_step_custom` 中的 PPO 裁剪损失与熵奖励（ASSIGN6_2_2） %}

```python
# src/rlhf_trainer.py — ASSIGN6_2_2 参考模式
# 需结合仓库上下文确认 log_probs、old_log_probs、advantages、response_mask、logits 等变量命名

mask = response_mask.to(dtype=log_probs.dtype)
mask_sum = mask.sum().clamp_min(1e-8)

# 1. 对数空间计算重要性采样比（可按需对 log_ratio 做安全裁剪，但注意不破坏正常梯度）
log_ratio = log_probs - old_log_probs
ratio = torch.exp(log_ratio)

# 2. PPO 双路代理目标与悲观下界
clip_eps = self.config.verl.ppo_clip_eps
surr1 = ratio * advantages
surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
policy_loss = -(torch.min(surr1, surr2) * mask).sum() / mask_sum

# 3. 分类熵奖励（由 ASSIGN6_2_3 计算）
entropy = self._compute_entropy(logits, response_mask)
entropy_coef = self.config.training.ppo_entropy_coef

# 4. 组合策略总损失（减去 entropy_coef * entropy 等价于最大化熵）
# 注：若仓库中 value_loss 在同一函数内合并，则加上 value_coef * value_loss；
# 若仓库将 policy 优化与 value 优化分离，则按骨架注释仅组合 policy_loss - entropy_coef * entropy
total_policy_loss = policy_loss - entropy_coef * entropy
```

**易错核查**：
- `old_log_probs` 与 `advantages` 在计算 `policy_loss` 时必须是**脱离计算图**的常量张量（`.detach()`），梯度只能回传至当前策略生成的 `log_probs` 与 `logits`；
- 分母必须是有效响应 Token 总数 `mask.sum()`，而**不是** `batch_size * seq_len`（用全局 `.mean()` 会因大量 Prompt 与 Padding 零项把梯度按响应占比稀释掉）。

{% enddetails %}

### 3.4 `ASSIGN6_2_3`：数值稳定的分类熵计算

`_compute_entropy` 接收策略模型在各决策步输出的原始词表 logits $z_{b, t} \in \mathbb{R}^{|V|}$ 与响应掩码 $M_{b, t}$，要求计算所有有效响应状态上的平均分类熵。

<div class="formula-card">
<div class="box-label">Problem 2.3 核心公式：对数空间数值稳定分类熵（ASSIGN6_2_3）</div>

对任意位置 $(b, t)$ 的词表未归一化 logits $z \in \mathbb{R}^{|V|}$，利用 Log-Sum-Exp 技巧先稳定求取对数概率：

$$m = \max_{k} z_k, \qquad \log p_v = z_v - m - \log \sum_{k=1}^{|V|} \exp(z_k - m) = \operatorname{log\_softmax}(z)_v$$

$$p_v = \exp(\log p_v), \qquad H(p_{b, t}) = -\sum_{v=1}^{|V|} p_{b, t, v} \log p_{b, t, v}$$

在有效响应状态上取掩码均值（若掩码全零则返回 `0.0`）：

$$\bar{H} = \frac{\sum_{b, t} M_{b, t}\, H(p_{b, t})}{\sum_{b, t} M_{b, t}}$$

</div>

{% details 展开推导：为什么朴素写法 `-(p * torch.log(p)).sum(-1)` 会在 GPT-2 词表上触发 NaN？ %}

GPT-2 词表规模 $|V| = 50{,}257$。当策略对某个上下文较有把握时，大量无关词的 logits 比最大值低 $100$ 以上：
1. 若先算 `p = torch.softmax(logits, dim=-1)`，这些极小概率会在 FP32 下溢为精确的 `0.0`（低于 $\approx 1.4 \times 10^{-45}$）；
2. 紧接着计算 `torch.log(p)`，在 `p == 0.0` 处得到 `-inf`；
3. 再执行 `p * torch.log(p)`，在 IEEE-754 浮点标准下 **`0.0 * (-inf) = NaN`**！只要 50,257 个词里有一个下溢，整个位置的熵与反向梯度就全部污染为 `NaN`。

反观 `log_probs = F.log_softmax(logits, dim=-1)` 与 `probs = torch.exp(log_probs)`：
- `log_softmax` 在对数域执行减法 $z_v - \operatorname{LSE}(z)$，结果始终是**有限负数**（例如 `-120.0`，绝不会产生 `-inf`）；
- 此时即便 `probs = exp(-120.0)` 在 FP32 下溢为 `0.0`，乘积 `0.0 * (-120.0)` 仍精确等于 `0.0`（且与极限 $\lim_{p \to 0^+} p \log p = 0$ 一致），前向与反向均零 `NaN` 风险。

边界自检：
- 均匀分布（所有 logits 相等）：$H = \log |V|$（对 GPT-2 约为 $\ln 50257 \approx 10.825$ nats）；
- 极端尖峰分布（单点概率趋近 1）：$H \to 0^+$；
- 分类熵恒满足 $0 \le H(p) \le \log |V|$，若出现负值说明漏掉负号或对错误维度做了 `log_softmax`。

{% enddetails %}

{% details 参考实现模式：Problem 2.3 `_compute_entropy`（ASSIGN6_2_3） %}

```python
# src/rlhf_trainer.py — ASSIGN6_2_3 参考模式
import torch
import torch.nn.functional as F

def _compute_entropy(
    self,
    logits: torch.Tensor,          # [B, T, V]
    response_mask: torch.Tensor,   # [B, T]
) -> torch.Tensor:
    # 1. 沿词表维度 (-1) 计算数值稳定的对数概率与概率
    log_probs = F.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)

    # 2. 每个位置的分类熵 H(p) = -sum_v p_v * log p_v，形状 [B, T]
    token_entropy = -(probs * log_probs).sum(dim=-1)

    # 3. 仅在有效响应状态上求均值；若全掩码为 0 则安全返回 0 标量
    mask = response_mask.to(dtype=token_entropy.dtype)
    mask_sum = mask.sum()
    if mask_sum.item() == 0:
        return token_entropy.new_zeros(())

    return (token_entropy * mask).sum() / mask_sum
```

**维度核查**：务必确认 `logits` 与 `response_mask` 的序列长度 $T$ 一致。若调用方传入的是完整序列 logits（长度 $L$）而掩码长度为 $L-1$，需检查骨架注释是否已完成 `logits[:, :-1, :]` 切片；在 `_compute_entropy` 内部通常假定调用方传入的 `logits` 与 `response_mask` 在前两维 `[B, T]` 上已经对齐。

{% enddetails %}

### 3.5 Rollout 生成的系统瓶颈：为什么真实 verl 要接入 vLLM / SGLang？

在单机作业中跑起 `scripts/run_rlhf.py` 后，你会立刻注意到一个系统现象：**超过 70% 的墙钟时间都耗费在阶段 A 的 Rollout 自回归生成上**，而不是阶段 B 的反向传播。

从硬件 Roofline 模型看，这源于两阶段截然不同的计算特性：
- **阶段 B（Policy/Value 更新）**：整条序列的所有 Token 并行前向与反向，属于高算术强度的 **Compute-Bound** 矩阵乘法；
- **阶段 A（Rollout 自回归采样）**：每生成一个 Token 都要把完整模型权重与历史 **KV Cache** 从 HBM 读入片上计算一次，属于典型的 **Memory-Bandwidth-Bound** 解码负载。如果缺乏高效 KV Cache 管理（详见 [L20 · PagedAttention/vLLM](../lec20-pagedattention/) 与 [L21 · SGLang](../lec21-sglang-serving/)），Rollout 批次只能设得很小，GPU 算力严重空转。

这也正是 **verl / HybridFlow** 将 Rollout Engine（vLLM / SGLang）与 Training Engine（FSDP / Megatron-LM）解耦的根本原因。使用下方交互模拟器估算不同序列长度与并发批大小下的 KV Cache 显存开销，理解 Rollout 并发度如何受限于 KV 显存墙：

<div class="interactive-widget" data-widget="llmsys-kv-paged"></div>

- **动手实验 1**：固定可用 KV 显存为 `32 GB`、`GQA KV Heads = 8`，将平均序列长度从 `512` 拖至 `8192`，观察单请求 KV 占用飙升 16 倍、最大并发 Rollout 批大小骤降的现象。
- **动手实验 2**：将 `GQA KV Heads` 从 `8` 调高至 `32`（近似无 GQA 的传统 MHA，如 GPT-2 / Llama-7B），观察每 Token KV 开销翻 4 倍，直观理解为何长上下文 RLHF（如推理模型 GRPO/PPO 长思维链采样）极度依赖 GQA 与分页 KV Cache。

### 3.6 启动 RLHF 训练与检查点体积管理

完成三处 TODO 并通过单元测试后，运行完整训练：

```bash
python scripts/run_rlhf.py --model_name gpt2
```

脚本执行流程与产物管理：
- 使用验证提示集 `data/val_prompts.json` 筛选并保存最佳策略推理目录 `outputs/rlhf_model/best_rlhf_model`；
- 额外保存最终策略 `final_rlhf_model` 与逐 Epoch 完整训练检查点；
- 输出训练曲线 `plots/rlhf_training_curves.png`、指标 `logs/rlhf_training_metrics.json` 与生效配置 `logs/rlhf_config.yaml`。

<div class="intuition-box">
<div class="box-label">磁盘空间警示</div>

**逐 Epoch 完整训练检查点**同时打包了 Optimizer 状态、Reference 模型与 Value 网络权重，体积远大于纯推理目录（`best_rlhf_model`）。请提前确认磁盘配额充足，并且在最终打包提交时**切勿**将 `outputs/` 下的任何模型权重与训练检查点打进 ZIP。

</div>

---

## 4. Problem 3：评估协议与 Reward Exploitation 深度分析（20 分）

### 4.1 受控评估命令与检查点自动查找规则

使用 `scripts/evaluate.py` 对基础 GPT-2 与 RLHF 微调后策略执行同分布对比评估：

```bash
python scripts/evaluate.py \
  --base_model gpt2 \
  --rlhf_model outputs/rlhf_model/best_rlhf_model \
  --reward_model outputs/reward_model/best_reward_model.pt \
  --num_samples 3 \
  --max_prompts 100
```

参数解析与回退规则：
- `--rlhf_model`：必须传入包含 Hugging Face 模型与分词器的**实际目录路径**（如 `outputs/rlhf_model/best_rlhf_model`）。
- `--reward_model`：必须传入精确的奖励模型检查点**文件路径**（`.pt`）。
- **缺省回退**：若省略 `--rlhf_model` 或 `--reward_model`，脚本会在默认输出目录中优先查找 `best` 检查点，若不存在则回退至 `final` 检查点；若未找到任何策略检查点，则仅评估 Base 模型。
- **公平对比硬原则**：Base 与 RLHF 两个策略必须在**同一组留出测试提示词**（`data/eval_prompts.json`）、**同一套生成采样超参**以及**同一个训练好的奖励模型**下打分比较。

运行后重点检查以下文件：
- `plots/reward_comparison.png`：Base 与 RLHF 策略在测试集上的奖励分布对比图；
- `evaluation_results/detailed_comparison.json`、`evaluation_results/base_model_outputs.json`、`evaluation_results/rlhf_model_outputs.json`：定量统计与具体生成文本样本。

### 4.2 Reward Exploitation 的数学根源与定性诊断

查看 `evaluation_results/` 中的真实生成样本时，你很可能会观察到一个反直觉的现象：**RLHF 策略的代理奖励分数显著高于 Base 模型，但实际文本却出现重复套话、礼貌词堆砌、偏题甚至语无伦次**。这就是 RLHF 领域最经典的 **Reward Exploitation（奖励劫持 / Reward Hacking）**。

其底层数学机理可直接通过 KL 正则化 RLHF 目标的闭式最优解看清：

<div class="formula-card">
<div class="box-label">KL 正则化 RLHF 的闭式最优策略与 β → 0 退化分析</div>

考虑带参考策略 KL 惩罚的 RLHF 最大化目标（其中 $\beta =$ `training.ppo_kl_penalty`）：

$$\max_{\pi} \; \mathbb{E}_{y \sim \pi(\cdot \mid x)}\!\bigl[R_\psi(x, y)\bigr] - \beta\, D_{\mathrm{KL}}\!\bigl(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\bigr)$$

对 $\pi(y \mid x)$ 引入拉格朗日乘子 $\lambda$ 约束 $\sum_y \pi(y \mid x) = 1$ 并令泛函导数为零：

$$R_\psi(x, y) - \beta \left(\log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + 1\right) - \lambda = 0$$

解得全局最优策略的精确解析式（Gibbs / Boltzmann 重加权分布）：

$$\pi^*_\beta(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x)\, \exp\!\left(\frac{1}{\beta}\, R_\psi(x, y)\right), \qquad Z(x) = \sum_{y} \pi_{\text{ref}}(y \mid x)\, \exp\!\left(\frac{1}{\beta}\, R_\psi(x, y)\right)$$

</div>

观察本作业的默认配置：**`training.ppo_kl_penalty` 默认值为 `0`**！当 $\beta \to 0^+$ 时：
1. 指数因子 $\exp(R_\psi / \beta)$ 迅速尖锐化，参考分布 $\pi_{\text{ref}}$ 提供的自然语言流利度先验完全失效；
2. 最优策略坍缩为代理奖励模型的狄拉克极大值点 $\pi^*_0(y \mid x) = \mathbb{I}\!\bigl[y = \arg\max_{y'} R_\psi(x, y')\bigr]$；
3. 因为小型 DistilBERT 奖励模型仅在有限分布上训练过（验证准确率仅 60%–75%），其在分布外（OOD）文本空间存在大量「盲区高分点」——PPO 梯度会精准发掘这些对抗性捷径（例如反复输出特定高频模板词或截断句式），在 **Goodhart 定律** 作用下推高代理奖励 $R_\psi$，却令真实人类质量大幅下滑。

**撰写评估分析时必须严守的三条科学口径**：
1. **高代理奖励 $\neq$ 更有用或更无害**：代理奖励提升仅证明 PPO 成功优化了给定的 $R_\psi$，必须结合 `evaluation_results/` 中的人工抽样文本质量共同判断。
2. **独立采样奖励差 $\neq$ 人类偏好胜率**：对同一 Prompt 独立采样得到的两串文本的标量奖励差值（或 $r_{\text{RLHF}} > r_{\text{base}}$ 比例），只是代理模型上的相对分差，不能等同于真实人类成对盲评胜率（Human Preference Win Rate）。
3. **若奖励未提升如何处理**：评分标准明确规定——如果实验曲线中奖励未出现明显提升，不要伪造数据，应在报告/说明中基于学习率、KL 系数、Rollout 长度、价值函数拟合度或奖励模型方差给出简洁清晰的原因分析。

---

## 5. 配置管理、离线测试与自检工具

### 5.1 YAML 配置体系与 CLI 覆盖优先级

三大脚本（`train_reward_model.py`、`run_rlhf.py`、`evaluate.py`）均支持 `--config path/to/config.yaml`。配置结构定义于 `src/config.py`，遵循严格的参数覆盖优先级：

$$\text{显式命令行参数（CLI）} \;>\; \text{YAML 配置文件值} \;>\; \text{src/config.py 内置默认值}$$

未在命令行显式传入的参数会自动保留 YAML 中的设定。官方示例配置如下：

```yaml
training:
  reward_num_epochs: 3
  ppo_num_epochs: 2
  ppo_learning_rate: 1.0e-6
verl:
  rollout_batch_size: 2
  rollout_max_length: 128
  ppo_epochs: 4
experiment:
  seed: 42
```

核心 PPO 超参数作用一览：

| 配置键路径 | 物理含义 | 默认值 / 调参影响 |
| :--- | :--- | :--- |
| `training.ppo_kl_penalty` | 参考策略 $\pi_{\text{ref}}$ 的 KL 惩罚系数 $\beta$ | **默认 `0`**；调大（如 `0.01`–`0.1`）可有效抑制 Reward Exploitation，过大则会锁死策略导致奖励几乎不涨 |
| `training.ppo_value_coef` | 价值网络回归损失权重 $c_v$ | 控制 Critic 拟合 TD 目标的梯度权重，避免 Value 估计滞后引发高方差优势 |
| `training.ppo_entropy_coef` | 分类熵正则系数 $c_e$ | 过小易导致策略过早坍缩到重复短语；过大则会抵消策略梯度、令输出发散随机 |
| `verl.ppo_clip_eps` | PPO 比率裁剪阈值 $\epsilon$ | 典型值 `0.2`；限制单步比率变化在 $[1-\epsilon, 1+\epsilon]$ 内 |
| `verl.rollout_batch_size` | 每次 Rollout 采样的批次大小 | 直接决定前向激活与 logits 显存峰值；OOM 时优先下调 |
| `verl.rollout_max_length` | Prompt + Response 总长度上限 | Prompt 截断至其一半；显存吃紧时优先下调 |
| `verl.ppo_epochs` | 每个 Rollout 批次的 PPO 内循环更新轮数 | 增大可提升样本复用效率，但过大易加速偏离旧策略触发高 Clip Fraction |

每次运行训练或评估脚本后，系统会自动将**解析完 CLI 覆盖与随机种子后的最终生效配置**持久化至：
- `logs/reward_model_config.yaml`
- `logs/rlhf_config.yaml`
- `logs/evaluation_config.yaml`

### 5.2 离线单元测试与学生自检工具

在投入 GPU 运行完整实验前，务必先用离线测试套件验证全部 4 处实现：

```bash
# 运行完整 pytest 单元测试套件（离线 CPU，使用小型本地初始化模型）
python -m pytest tests/ -v

# 运行官方学生自检工具（禁用 Hugging Face 联网下载）
python scripts/check_implementation.py
```

`scripts/check_implementation.py` 的行为规范：
- 强制离线模式运行公开测试，逐条输出诊断反馈并写入 **`self_check.json`** 与 **`self_check.log`**；
- 未完成的 TODO 区间默认抛出 `NotImplementedError`；
- 默认超时时间为 **300 秒**，可通过 `--timeout <seconds>` 调整；
- 退出码语义明确：
  - **`0`**：全部测试通过；
  - **`1`**：存在失败（failed）或被跳过（skipped）的测试用例；
  - **`2`**：环境/配置错误（setup error）或执行超时（timeout）——**提交打包前必须彻底解决所有退出码 `2` 的问题**。

---

## 6. 高频调试排错手册

下表汇总了 HW6 中最隐蔽、最容易在测试或训练阶段踩中的 8 类工程缺陷及其快速定位方法：

| 序号 | 典型症状 | 根因剖析 | 精准修复方案 |
| :---: | :--- | :--- | :--- |
| **1** | 奖励模型训练 `loss` 不下降或反传报错 `element 0 of tensors does not require grad` | 在 `compute_loss` 内误用了 `torch.no_grad()`、`.detach()` 或 `.item()` 切断计算图 | 移除断图操作，确保返回可微标量 `loss` 及 `[batch_size]` 奖励张量 |
| **2** | 奖励模型 `batch_size=1` 单测形状报错，或准确率恒在 50% | 用 `.squeeze()` 将 `[1, 1]` 压成 0D 标量，或将 `MarginRankingLoss` 的 `target` 误设为 `0` / `-1` | 改用 `.reshape(-1)`（或确认后用 `.squeeze(-1)`），`target` 严格为全 `+1`（`torch.ones_like`） |
| **3** | `_compute_gae` 末位响应态优势偏大/偏小，单测数值不符 | 最终有效响应态未将下一步自举清零，把 `<PAD>` 位置的垃圾 `values[:, t+1]` 算了进去 | 构造右移掩码 `next_mask`，令 `returns = (rewards + gamma * next_values * next_mask) * mask` |
| **4** | `_compute_gae` 掩码外位置（Prompt/Pad）出现非零值 | 仅在计算 `returns` 时乘了掩码，算 `advantages = returns - values` 时忘记再乘 `mask`，导致掩码外等于 `-values` | 对 `returns` 与 `advantages` 均显式乘以 `mask` |
| **5** | PPO 训练几步后输出彻底退化为单一重复字符，熵迅速跌至 0 | 总损失中把熵奖励的符号写反成了 `+ ppo_entropy_coef * entropy`（变成最小化熵） | 修正为 **`policy_loss - ppo_entropy_coef * entropy`** |
| **6** | `_compute_entropy` 出现 `NaN` 导致梯度爆炸 | 先算 `softmax` 再算 `torch.log(probs)`，极端小概率下溢后触发 `0.0 * (-inf) = NaN` | 改用 `log_probs = F.log_softmax(logits, dim=-1)` 与 `probs = torch.exp(log_probs)` |
| **7** | `policy_loss` 或 `entropy` 数值比预期小几倍、策略几乎学不动 | 用了全局 `.mean()` 而非有效响应掩码均值 `.sum() / mask.sum()`，大量 Prompt 与 Pad 零值稀释了梯度 | 严格按有效掩码总数求平均，并对 `mask_sum == 0` 做零除保护 |
| **8** | RLHF 训练前期平稳，随后出现极端重复词且奖励飙升 | 典型 Reward Exploitation：默认 `ppo_kl_penalty = 0` 下策略跑进 DistilBERT 代理奖励的 OOD 高分盲区 | 在分析报告中记录样本与现象；如需调优对照实验，可适度调高 `training.ppo_kl_penalty`（如 `0.02`–`0.05`）并控制 `ppo_learning_rate` |

---

## 7. 提交打包规范与 11 项必交证据核对清单

### 7.1 打包命令与硬性体积限制

完成三项实验并确认使用**默认输出目录**后，在仓库根目录运行官方打包脚本：

```bash
# 基础打包命令（生成 assignment6_YOUR_ANDREW_ID.zip）
python scripts/submission.py --andrew-id YOUR_ANDREW_ID

# 可选：附加实验分析报告（Markdown 或 PDF）与精确复现命令清单
python scripts/submission.py \
  --andrew-id YOUR_ANDREW_ID \
  --report report.md \
  --commands commands.txt

# 若目标 zip 已存在（脚本永不覆盖已有压缩包），可用 --output 指定新文件名
python scripts/submission.py \
  --andrew-id YOUR_ANDREW_ID \
  --output assignment6_YOUR_ANDREW_ID_v2.zip
```

**打包器强制约束与安全机制**：
- **严禁上传大体积目录与权重**：`outputs/`、`data/`、隐藏文件、缓存目录、模型权重文件、虚拟环境目录（`.venv/`）均被自动排除；**符号链接（Symlinks）会被直接拒绝**。本地选定的奖励与策略检查点请保留在本地（课程组必要时会单独索取），脚本永不删除本地检查点。
- **体积硬上限**：压缩包**压缩后与解压后均不得超过 50 MiB**，且**单文件不得超过 10 MiB**。若某张图表或评估 JSON 超限，请降低图像分辨率或减少保存的评估样本数量后重新打包。
- **缺件熔断与内置自检**：若任意必需实验证据缺失，打包脚本会立即中止并明确报出缺失路径；脚本还会自动运行 `check_implementation.py` 并将 `self_check.json` 写入压缩包（允许在实现测试未全通过时打包提交，但所有环境/配置报错必须先解决）。
- **只提交生成的 ZIP**：切勿手工压缩整个仓库目录或 `outputs/` 目录上传。

### 7.2 压缩包组成与 11 项必交实验证据清单

最终生成的 `assignment6_YOUR_ANDREW_ID.zip` 仅包含：
1. `src/`、`scripts/`、`tests/` 下的 Python 源码，以及 `README`、`requirements.txt`；
2. 自动生成的 `package_versions.txt`、`self_check.json`、`submission_manifest.json`（记录 Andrew ID、文件大小与 SHA-256 哈希），以及可选的 `--report` / `--commands` 文件；
3. 下表列出的全部 **11 项必需实验证据文件**：

| 分类 | 序号 | 必需文件路径 | 生成来源脚本 |
| :--- | :---: | :--- | :--- |
| **训练指标** | 1 | `logs/reward_model_metrics.json` | `scripts/train_reward_model.py` |
| | 2 | `logs/rlhf_training_metrics.json` | `scripts/run_rlhf.py` |
| **生效配置** | 3 | `logs/reward_model_config.yaml` | `scripts/train_reward_model.py` |
| | 4 | `logs/rlhf_config.yaml` | `scripts/run_rlhf.py` |
| | 5 | `logs/evaluation_config.yaml` | `scripts/evaluate.py` |
| **可视化曲线** | 6 | `logs/reward_model_training_curves.png` | `scripts/train_reward_model.py` |
| | 7 | `plots/rlhf_training_curves.png` | `scripts/run_rlhf.py` |
| | 8 | `plots/reward_comparison.png` | `scripts/evaluate.py` |
| **评估结果与样本** | 9 | `evaluation_results/detailed_comparison.json` | `scripts/evaluate.py` |
| | 10 | `evaluation_results/base_model_outputs.json` | `scripts/evaluate.py` |
| | 11 | `evaluation_results/rlhf_model_outputs.json` | `scripts/evaluate.py` |

---

## 8. 延伸附录：Fall 2025 历史版 Assignment 6（DeepSpeed ZeRO + LoRA 与 SGLang 推理系统）

> **阅读提示**：本节完整整理自上游仓库 `upstream/hw/llmsys_hw6.md`（Fall 2025 `llmsys_f25_hw6`：*Assignment 6: Advanced Training and Inference Systems*），涵盖 **DeepSpeed ZeRO + LoRA 微调**与 **SGLang 高吞吐推理**两大系统模块。虽然 Fall 2026 已将 HW6 调整为上述 RLHF 流水线，但这两项技术恰好分别对应工业级 RLHF 系统的 **Training 后端**（ZeRO + PEFT，见 [L15](../lec15-zero/)、[L18](../lec18-peft/)）与 **Rollout 推理后端**（SGLang RadixAttention，见 [L21](../lec21-sglang-serving/)），值得作为系统延伸精学。

### 8.1 PSC 双卡集群环境搭建与缓存重定向

起始代码仓：`https://github.com/llmsystem/llmsys_f25_hw6`。依赖环境需创建 **Python 3.9** 的 Conda 环境以避免版本冲突，在 PSC 集群上按以下步骤申请 2 卡交互会话、加载工具链并重定向 Hugging Face 缓存（防止写爆主目录配额触发 `Disk Quota Exceed` 错误）：

```bash
# 1. 在 PSC 申请 2 卡交互式节点（4 小时）
srun --partition=GPU-shared --gres=gpu:2 --time=4:00:00 --pty bash

# 2. 重定向 Hugging Face 缓存至项目大空间目录，避免 Home 目录超配额
export HF_HOME=/ocean/projects/cis240137p/<access-id>/huggingface
export HF_HUB_CACHE=/ocean/projects/cis240137p/<access-id>/huggingface_cache

# 3. 加载 CUDA 与 GCC 模块并安装 datasets、SGLang 与 FlashInfer 后端
module load cuda/12.6.1
module load gcc/10.2.0
pip install datasets
pip install "sglang[all]>=0.4.4.post3" \
  --find-links https://flashinfer.ai/whl/cu124/torch2.5/flashinfer-python
```

### 8.2 Problem 1：DeepSpeed ZeRO + LoRA 微调 Llama-2-7B（5 分）

- **目标**：先在 Hugging Face 申请 [meta-llama/Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf) 访问权限，再修改 `deepspeed/run_llama2_7b_lora.sh` 启用 **LoRA** 并调优配置，使 7B 模型能够在 **2 × V100（单卡仅 16 GB 显存）** 上完成训练。
- **执行命令**：

```bash
cd deepspeed
pip install -r requirements.txt
huggingface-cli login
bash run_llama2_7b_lora.sh
```

- **双卡 16 GB V100 显存预算分析**：
  - **全参数混合精度训练**：Llama-2-7B 静态显存需 $16\Phi \approx 112\text{ GB}$，远超双卡总容量 $32\text{ GB}$；
  - **LoRA + ZeRO 协同压缩**：冻结主体 FP16 权重（全量 $14\text{ GB}$；配合 ZeRO-3 分片至 2 卡后单卡仅占 $7\text{ GB}$），仅对低秩适配器（参数量占比通常 $< 1\%$，约 $10\text{M}$–$40\text{M}$）维护梯度与 FP32 Adam 优化器状态（不足 $0.6\text{ GB}$），为前向激活与通信缓冲区留出约 $8\text{ GB}$/卡的安全余量。

### 8.3 Problem 2：基于 SGLang 的高吞吐推理（5 分）

[SGLang (arXiv:2312.07104)](https://arxiv.org/abs/2312.07104) 由前端语言原语与高效运行时组成，底层注意力内核依托 [FlashInfer (arXiv:2501.01005)](https://arxiv.org/abs/2501.01005) 构建。其运行时通过两大核心技术（三项关键机制）大幅拉升吞吐：

**机制 A：RadixAttention 前缀树复用与 LRU 叶节点淘汰**

传统推理引擎在请求结束后直接丢弃 KV Cache；**RadixAttention** 将所有提示词与生成结果的 KV Cache 保留在一棵**基数树（Radix Tree）**中（相较普通 Trie 合并单分支路径，空间效率更高，支持高速前缀检索、复用、插入与淘汰）。当显存不足时，**LRU 淘汰策略**优先驱逐**最近最少使用的叶节点**，从而最大限度保留被多条请求共享的公共祖先前缀，直至祖先节点自身退化为叶节点后才会被回收：

```text
                       [Root: System Prompt]  (被多请求共享，暂不淘汰)
                      /                     \
        [Few-shot Ex 1+2]                 [Doc A Prefix]
        /               \                        |
  [User Q1+A1]     [User Q2+A2]           [User Q3+A3]
  (最早访问叶节点)   (近期访问)              (近期访问)
       ▲
       └── 显存满时优先按 LRU 淘汰此叶节点，公共祖先 [Few-shot Ex 1+2] 与 [Root] 仍完整复用
```

**机制 B：缓存感知调度（Cache-Aware Scheduling）**

批处理调度器不再采用简单的先到先服务（FIFO），而是将等待队列中的请求按**在基数树中匹配到的最长前缀长度**排序，优先调度前缀命中更长的请求，从而显著提高整体 KV Cache 命中率。

**机制 C：压缩有限状态机约束解码（Compressed FSM）**

针对 JSON、正则表达式等结构化输出约束，SGLang 分析词法有限状态机（FSM），将连续的**单一出边转移链（Singular-Transition Edges）**压缩合并为一条直达跳转边，使解码器在确定性结构片段（如固定的 JSON 字段名 `{"summary": "`）上无需逐 Token 调用大模型前向，直接**单步解码多个 Token**：

```text
原始 FSM（需 4 次前向）:  s0 ─'{'─► s1 ─'"'─► s2 ─'i'─► s3 ─'d'─► s4 ─'"'─► s5 (分支起点)
压缩 FSM（仅 1 次跳转）:  s0 ═════════ '{"id"'（多 Token 单步解码）═════════► s5 (分支起点)
```

**任务执行与目标**：补全 `sglang/run_sglang.py` 中的 TODO 并运行，目标在 **15 分钟内**完成全部样本生成（鼓励探索批大小、并发或缓存参数以进一步提速）：

```bash
cd sglang
python run_sglang.py
```

---

## 9. 工程自检 Q&A

{% details 自检 1：为什么在 _compute_gae 中，当响应掩码包含首个 EOS 位置时，该位置的 next_mask 必须为 0？如果把它错设为 1 会发生什么？ %}

**解析**：状态下标 $t$ 预测 Token $x_{t+1}$。当 $t = t_{\text{last}}$ 预测出首个 `<EOS>` 时，整条生成轨迹在动作 `<EOS>` 发出后已经终止——后续位置 $t_{\text{last}} + 1$ 是无效的 `<PAD>` 或截断外区域，不存在合法的转移后继状态，因此真实马尔可夫终止回报为 $y_{t_{\text{last}}} = r_{t_{\text{last}}} + 0$（零自举）。

若错将 `next_mask[t_last]` 设为 `1`，则会把价值网络在 `<PAD>` 位置胡乱输出的 $V(s_{t_{\text{last}}+1})$ 乘以 $\gamma$ 叠加到末端序列奖励 $R_{\text{RM}}$ 上。由于 `<PAD>` 位置本身从未被价值回归损失监督过（掩码为 0），其输出是一个随权重漂移的任意噪声值，会系统性扭曲末端优势信号并沿价值回归反向污染所有前序响应步的 $V(s_t)$。

{% enddetails %}

{% details 自检 2：为什么训练 Rollout 阶段严禁使用 temperature < 1 或 top_p < 1，而 Problem 3 评估阶段却可以开启？ %}

**解析**：PPO 策略梯度依赖无偏的重要性采样比 $\rho_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\text{old}}}(a_t \mid s_t)$，其数学前提是轨迹动作 $a_t$ 确实是从分布 $\pi_{\theta_{\text{old}}}(\cdot \mid s_t)$ 中采样的。如果在 Rollout 时使用 `temperature = 0.7` 或 `top_p = 0.9`，实际行为策略变成了经温度缩放与核截断后的分布 $q(a_t \mid s_t)$，但训练器记录的 `old_log_probs` 仍是未修改 logits 算出的 $\log \pi_{\theta_{\text{old}}}(a_t \mid s_t)$：
1. 这破坏了第 1 轮内循环 $\rho_t \equiv 1$ 的精确同分布条件，并令原本低概率被 `top_p` 截掉的尾部分布永远无法被采样修正；
2. 而在评估阶段不计算策略梯度与重要性权重，只需要在相同生成配置下衡量 Base 与 RLHF 模型产出的文本分布质量，因此开启温度或 Top-p 采样是完全合法的。

{% enddetails %}

{% details 自检 3：在 PPO 裁剪损失中，如果某条样本在第 2 轮内循环出现了 ρ_t = 1.5（ε = 0.2）且优势 A_t < 0，该位置会被裁剪吗？梯度是否为零？ %}

**解析**：**不会被裁剪，梯度非零**！这是理解 PPO `min` 算子的经典试金石。代入数值验算（设 $A_t = -2.0, \epsilon = 0.2$）：
- 未裁剪项：$L^{(1)} = \rho_t A_t = 1.5 \times (-2.0) = -3.0$；
- 裁剪项：$\operatorname{clip}(1.5, 0.8, 1.2) = 1.2$，故 $L^{(2)} = 1.2 \times (-2.0) = -2.4$；
- 取悲观下界：$\min(-3.0, -2.4) = -3.0 = L^{(1)}$！

物理直觉极其清晰：$A_t < 0$ 说明这是一个**坏动作**，而 $\rho_t = 1.5 > 1$ 说明新策略反而把坏动作的概率拉高了 50%！此时 PPO 绝不应该切断梯度去「放任错误」，而是保留未裁剪分支 $L^{(1)}$ 的全额梯度，强力把坏动作概率拉回 $1.0$ 附近；只有当坏动作概率已经被压得过低（$\rho_t < 1 - \epsilon = 0.8$）时，PPO 才会触发裁剪以防步子迈得太大。

{% enddetails %}

{% details 自检 4：为什么把 training.ppo_kl_penalty 从默认 0 调高能缓解 Reward Hacking，但调得过大又会导致训练曲线停滞？ %}

**解析**：从第 4.2 节推导出的闭式解 $\pi^*_\beta(y \mid x) \propto \pi_{\text{ref}}(y \mid x) \exp\bigl(R_\psi(x, y) / \beta\bigr)$ 可以直接看到两个极限行为：
- **$\beta \to 0^+$**：策略完全摆脱 $\pi_{\text{ref}}$ 的自然语言先验束缚，全力追逐代理奖励模型 $R_\psi$ 的全局极大值，极易钻进 DistilBERT 奖励模型的 OOD 漏洞，表现为奖励暴涨而文本崩溃；
- **$\beta \to +\infty$**：指数项 $\exp(R_\psi / \beta) \to 1$，最优解退化为 $\pi^*_\infty = \pi_{\text{ref}}$，任何偏离参考策略的更新都会遭到巨额 KL 惩罚，导致 RLHF 策略几乎冻结在 Base GPT-2 附近，奖励曲线完全停滞。

因此 $\beta$ 本质上是控制「代理奖励优化收益」与「偏离预训练语言先验风险」之间的帕累托权衡旋钮。

{% enddetails %}

{% details 自检 5：本作业单机框架同时驻留 Policy、Reference、Value 与 Reward 四个模型；在工业级 verl / HybridFlow 集群中如何消除这套四模型带来的严重显存与算力浪费？ %}

**解析**：工业级 RLHF 框架主要采用三项系统架构优化（对应课程 [L15](../lec15-zero/)、[L20](../lec20-pagedattention/)、[L21](../lec21-sglang-serving/) 与 Week 15 ReaLHF）：
1. **时分复用与权重重分片（Hybrid Engine / Resharding）**：Rollout 生成阶段与 Policy 训练阶段在时间上互斥；同一批 GPU 在 Rollout 阶段按张量并行（TP）运行 vLLM / SGLang 引擎以最大化解码带宽，进入训练阶段后原地通过 AllGather/Scatter 切换为 ZeRO-3 / FSDP 切分，避免为 Rollout 与 Training 分别预留两套独立物理集群导致的 GPU 空转；
2. **优化器与冻结模型状态卸载（Offloading）**：在 Rollout 阶段可将 Actor/Critic 庞大的 Adam 优化器状态（$12\Phi$）异步卸载至主机 CPU 内存，为大批量 Rollout 的 KV Cache 腾出 HBM；
3. **无 Critic 算法演进（如 GRPO / RLOO）**：用同一 Prompt 采样一组（Group）回复的组内相对奖励标准化取代独立的 Value（Critic）网络，直接砍掉一套完整的 $16\Phi$ 可训练大模型副本，从算法层面将 RLHF 训练静态显存近乎腰斩。

{% enddetails %}
