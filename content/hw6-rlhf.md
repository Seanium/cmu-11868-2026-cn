本作业属于 **CMU 11-868 LLM Systems — Fall 2026**，要求实现一套精简的基于人类反馈的强化学习（Reinforcement Learning from Human Feedback，RLHF）端到端流水线：在人类偏好对话对上训练奖励模型（Reward Model），并利用近端策略优化（Proximal Policy Optimization，PPO）微调 GPT-2 策略模型，最后在保留测试集上完成系统性评测与奖励利用（Reward Exploitation）分析。

### 题目与分值总览

| 题目 | 核心任务 | 涉及文件与标记 | 分值 |
| :--- | :--- | :--- | :---: |
| **Problem 1** | 奖励模型成对偏好损失实现与训练验证 | `src/reward_model.py`（`ASSIGN6_1`） | 40 分 |
| **Problem 2** | 类 verl 框架下的单步 TD 优势、PPO 裁剪目标与熵计算 | `src/rlhf_trainer.py`（`ASSIGN6_2_1`、`ASSIGN6_2_2`、`ASSIGN6_2_3`） | 40 分 |
| **Problem 3** | 基座与对齐策略对比评测及奖励利用分析 | `scripts/evaluate.py`、`evaluation_results/`、`plots/` | 20 分 |
| **总计** | | | **100 分** |

## 作业概述（Overview）

本作业要求实现一套小型 RLHF 流水线：首先在人类偏好成对数据上训练奖励模型，然后使用近端策略优化（PPO）对 GPT-2 进行策略优化。代码结构借鉴了 [verl](https://verl.readthedocs.io/en/latest/) 与 [HybridFlow](https://arxiv.org/abs/2409.19256) 的设计思路，将采样生成（Rollout Generation）与策略更新（Policy Updates）解耦。提供的框架基于 PyTorch，在单设备上运行。

本作业的核心目标是理解奖励学习、Token 级优势（Token-level Advantages）以及 PPO 算法，并审视优化学习得到的奖励函数所面临的固有局限性。规模较小的奖励模型与基础版 GPT-2 模型本身并不能保证生成有用（Helpful）或无害（Harmless）的回复。

## 学习目标与推荐阅读（Learning Objectives and Reading）

完成本作业后，你将掌握以下核心能力：

- 训练并验证成对偏好（Pairwise Preference）奖励模型。
- 实现给定的 Token 级优势计算、裁剪版 PPO 目标函数（Clipped PPO Objective）以及熵奖励项（Entropy Bonus）。
- 正确处理回复掩码（Response Masks）、序列结束符（EOS Token）以及冻结的参考策略（Frozen Reference Policy）。
- 在保留测试集上对比奖励得分与生成文本质量，识别并分析奖励利用（Reward Exploitation）现象的证据。

推荐阅读材料：请阅读 [RLHF 导论（Hugging Face Blog）](https://huggingface.co/blog/rlhf) 与 [PPO 原始论文](https://arxiv.org/abs/1707.06347)。verl 官方文档与 HybridFlow 论文用于补充大规模 RLHF 系统的工程背景；实现它们的分布式系统架构不在本作业要求范围内。

## 环境配置（Setup）

请使用 **Python 3.10–3.13**。完整训练流程建议使用配备 CUDA 的 GPU；离线单元测试在 CPU 上即可正常运行，但若在 CPU 上执行完整训练，耗时将大幅增加。默认流水线会在显存/内存中同时维护独立的策略模型（Policy）、参考模型（Reference）与价值模型（Value）骨干网络；如果显存或内存受限，请调小采样批次大小（Rollout Batch Size）与序列最大长度。当前框架未实现混合精度训练（Mixed Precision）与分布式训练。

```bash
git clone https://github.com/llmsystem/llmsys_hw7.git llmsys_hw6
cd llmsys_hw6
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

所有命令均须在**代码仓库根目录**下执行。首次下载预训练模型与数据集需要网络连接以及充足的本地磁盘空间。

## 数据准备（Prepare Data）

运行以下命令下载、预处理并校验偏好数据集与提示词集合：

```bash
python scripts/prepare_data.py --dataset Anthropic/hh-rlhf --output_dir data --max_samples 10000 --seed 42
python scripts/prepare_data.py --output_dir data --validate
```

[Anthropic HH-RLHF 数据集](https://huggingface.co/datasets/Anthropic/hh-rlhf) 包含优选回复与劣选回复（chosen / rejected）成对对话。数据准备脚本会同时从 `helpful-base` 与 `harmless-base` 子集采样，要求成对样本共享相同的对话前缀，并仅保留最终回复长度在 **10 至 500 个字符**之间的样本。脚本对每个唯一提示词（Unique Prompt）保留一组偏好对，按固定随机种子进行确定性打乱（Deterministic Shuffle），并按 **80% 训练集、10% 验证集、10% 测试集**（含取整）的比例划分数据。参数 `--max_samples` 用于限制划分前接收的样本总数上限。

| 文件路径 | 用途说明 |
| :--- | :--- |
| `data/preference_data.json` | 奖励模型训练用偏好对 |
| `data/preference_data_val.json` | 奖励模型验证用偏好对 |
| `data/preference_data_test.json` | 奖励模型保留测试集（Held-out Test）偏好对 |
| `data/train_prompts.json` | 来自训练集的策略采样（Rollout）提示词 |
| `data/val_prompts.json` | 策略验证与最优检查点选择用提示词 |
| `data/eval_prompts.json` | 测试集上的最终策略评测提示词 |

运行任何训练脚本前请先完成数据准备。请仅使用验证集进行检查点选择与超参数调优，将测试集严格保留至最终评测阶段。奖励模型的分词（Tokenization）过程采用**左侧截断**（Left Truncation）以尽可能保留最终回复内容；因此较长的历史对话前缀可能会被裁切丢弃。

## Problem 1：奖励模型（40 分）

请在 `src/reward_model.py` 中补全 `RewardModelTrainer.compute_loss` 方法（代码标记为 `ASSIGN6_1`）。框架提供的奖励模型基于预训练 DistilBERT 编码器，提取其首个 Token 的隐藏表征，并接一个标量奖励输出头（Scalar Reward Head）。

具体实现要求如下：

1. 为每一组优选对话（chosen）与劣选对话（rejected）分别计算一个标量奖励分数。
2. 使用代码已提供的 `MarginRankingLoss`，设置边界值（margin）为 `1` 且目标标签为正（`+1`），使得优选回复获得比劣选回复更高的分数。
3. 返回三元组 `(loss, chosen_rewards, rejected_rewards)`：其中 `loss` 为标量平均损失，两个奖励张量的形状均为 `[batch_size]`。整个计算图必须保持可微（Differentiable）。

> **公式参考**：当间隔 $m = 1$、目标标签 $y_i = +1$ 时，批大小 $B$ 上的 `MarginRankingLoss` 定义为：
>
> $$\mathcal{L}_{\text{margin}} = \frac{1}{B} \sum_{i=1}^{B} \max\Bigl(0,\; -y_i \bigl(r_{\text{chosen}}^{(i)} - r_{\text{rejected}}^{(i)}\bigr) + m\Bigr) = \frac{1}{B} \sum_{i=1}^{B} \max\Bigl(0,\; 1 - \bigl(r_{\text{chosen}}^{(i)} - r_{\text{rejected}}^{(i)}\bigr)\Bigr)$$

完成实现后，运行以下命令训练奖励模型：

```bash
python scripts/train_reward_model.py
```

训练脚本依据**验证集偏好准确率**（Validation Preference Accuracy）筛选并保存最优模型 `outputs/reward_model/best_reward_model.pt`，同时单独保存训练结束时的最终模型，并输出指标日志与训练曲线图 `logs/reward_model_training_curves.png`。

偏好准确率定义为满足 `chosen_reward > rejected_reward` 的样本对所占比例；**平局（相等）计为预测错误**。请分别汇报验证集准确率与测试集准确率。奖励模型实验必须达到**至少 60% 的验证集偏好准确率**；若你的运行结果低于该标准，须附上相应的诊断分析说明。

## Problem 2：基于类 verl 框架的 RLHF 训练（40 分）

请在 `src/rlhf_trainer.py` 中补全以下三个标记区域：

- `_compute_gae`（`ASSIGN6_2_1`）：按代码注释说明实现简化版单步时序差分（One-step TD）优势计算。
- `_train_step_custom`（`ASSIGN6_2_2`）：实现裁剪版 PPO 代理策略损失（Clipped Surrogate Policy Loss）与熵奖励项（Entropy Bonus）。
- `_compute_entropy`（`ASSIGN6_2_3`）：从词表 Logits 计算分类分布熵（Categorical Entropy），并在给定的有效回复状态上求平均。

### 核心算法与掩码约束

**单步 TD 优势计算**：采用单步 TD 目标值（One-step TD Targets）：每个有效回复状态获得的回报目标等于其即时奖励加上折扣后的下一状态价值，其优势值（Advantage）等于该 TD 目标减去当前状态价值。序列的**最后一个有效回复状态**接收整条序列的奖励，且其自举下一状态价值（Bootstrap Value）为 `0`。在该简化计算中，配置项 `ppo_gae_lambda` 不参与计算。

**回复状态掩码**（Response-state Mask）：调用方会传入回复状态掩码，其中状态位置 `t` 对应预测位置 `t+1` 的 Token（相关自回归生成机制可参考 [Lecture 07：自回归生成与投机解码](../lec07-decoding/)）。掩码必须**包含首个 EOS 动作**，**排除填充符（Padding）与纯提示词（Prompt-only）状态**，并在掩码之外的位置返回 `0`。其余两处 TODO 实现标准的裁剪 PPO 代理目标与分类熵。

> **公式参考**：对应 `src/rlhf_trainer.py` 中三处 TODO 的数学定义如下：
>
> 1. **单步 TD 目标与优势**（`_compute_gae`）：设有效回复状态掩码集合为 $\mathcal{M}$，序列最后一个有效回复状态索引为 $T_{\text{last}}$，折扣因子为 $\gamma$：
>
> $$y_t = r_t + \gamma V(s_{t+1}) \cdot \mathbb{I}(t < T_{\text{last}}), \qquad A_t = \begin{cases} y_t - V(s_t), & t \in \mathcal{M} \\ 0, & t \notin \mathcal{M} \end{cases}$$
>
> 2. **裁剪 PPO 策略损失与熵正则**（`_train_step_custom`）：记新旧策略概率比 $\rho_t(\theta) = \exp\bigl(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t)\bigr)$，裁剪阈值 $\epsilon = \texttt{verl.ppo\_clip\_eps}$：
>
> $$\mathcal{L}_{\text{policy}}(\theta) = -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \min\Bigl(\rho_t(\theta)\hat{A}_t,\; \operatorname{clip}\bigl(\rho_t(\theta),\, 1-\epsilon,\, 1+\epsilon\bigr)\hat{A}_t\Bigr)$$
>
> 结合熵系数 $c_{\text{ent}} = \texttt{training.ppo\_entropy\_coef}$，最大化策略熵对应在总最小化损失中加入 $-c_{\text{ent}} \cdot H(\pi_\theta)$。
>
> 3. **分类分布熵**（`_compute_entropy`）：给定词表维度为 $|V|$ 的 Logits 向量 $z_t$ 与概率分布 $p_t = \operatorname{softmax}(z_t)$：
>
> $$H\bigl(\pi_\theta(\cdot \mid s_t)\bigr) = -\sum_{v=1}^{|V|} p_t(v) \log p_t(v), \qquad \bar{H} = \frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} H\bigl(\pi_\theta(\cdot \mid s_t)\bigr)$$

### 采样设置与训练执行

训练阶段的 Rollout 从**未修饰的原始策略分布**中采样（温度 `temperature = 1`、`top-p = 1`、关闭 `top-k`），以确保采样分布与 PPO 更新时计算的对数概率严格一致。评测阶段允许启用 temperature 或 top-p 采样。`rollout_max_length` 表示提示词与生成回复合计的总 Token 上限，提示词本身会被截断至该长度的一半。每个 Rollout 批次作为一个整体连续执行 `verl.ppo_epochs` 轮策略更新。

运行以下命令启动 RLHF 训练：

```bash
python scripts/run_rlhf.py --model_name gpt2
```

该脚本利用验证集提示词筛选并保存最优模型目录 `outputs/rlhf_model/best_rlhf_model`，同时保存最终模型 `final_rlhf_model` 与逐 Epoch 的完整训练检查点，并绘制训练曲线 `plots/rlhf_training_curves.png`。请注意，完整训练检查点包含优化器状态、参考模型权重与价值模型权重，其磁盘占用会明显大于纯推理模型目录。

## Problem 3：评测与分析（20 分）

运行以下命令，在同一组保留测试提示词上对比原始基座模型与 RLHF 训练后模型：

```bash
python scripts/evaluate.py --base_model gpt2 \
  --rlhf_model outputs/rlhf_model/best_rlhf_model \
  --reward_model outputs/reward_model/best_reward_model.pt \
  --num_samples 3 --max_prompts 100
```

参数说明与回退逻辑：

- `--rlhf_model` 接收包含 Hugging Face 模型权重与分词器的实际目录路径。
- `--reward_model` 接收精确的奖励模型检查点文件路径。
- 若省略上述参数，评测脚本会按配置的输出目录依次查找最优检查点（best）与最终检查点（final）。
- 若未找到策略模型检查点，脚本将仅评测基座模型（base model）。

请检查 `plots/reward_comparison.png` 以及 `evaluation_results/` 目录下的生成文本样例，对基座策略与训练后策略展开对比分析。务必确保两个模型使用**完全相同的保留测试提示词与生成解码参数**。

> **关于奖励利用（Reward Exploitation）的重要提示**：在实验结果中，你可能会观察到语义不连贯甚至退化的生成文本却获得了很高的奖励分数——这正是奖励利用（Reward Hacking / Exploitation）的典型信号。学习得到的奖励分数升高，本身并不足以证明模型回复变得更有用或更无害。此外，独立采样得到的两组奖励均值差异，**并不等同于**人类偏好胜率（Human Preference Win Rate）。

## 配置说明（Configuration）

三个核心脚本（奖励模型训练、RLHF 训练、评测脚本）均支持通过 `--config path/to/config.yaml` 加载配置文件。命令行显式传入的参数会覆盖 YAML 中的对应值；未在命令行指定的参数则保留 YAML 配置。所有配置段均定义在 `src/config.py` 中，示例如下：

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

PPO 关键超参数说明：

- `training.ppo_kl_penalty`：控制相对参考策略的 KL 散度惩罚系数（默认为 `0`）。
- `training.ppo_value_coef`：价值函数回归损失（Value Regression Loss）的权重。
- `training.ppo_entropy_coef`：策略熵正则化（Entropy Regularization）的权重。
- `verl.ppo_clip_eps`：PPO 概率比裁剪范围 $\epsilon$。

提交打包脚本会自动收集实际生效的配置文件以及 Python 依赖包版本信息。

## 测试与自检（Tests）

在提交前运行单元测试与官方自检脚本：

```bash
python -m pytest tests/ -v
python scripts/check_implementation.py
```

所有测试用例均使用小型本地初始化模型，在 CPU 上**完全离线**运行。请在提交前补全所有标记的 TODO 代码并运行测试；尚未完成的函数段会抛出 `NotImplementedError`。

`scripts/check_implementation.py` 是面向学生的自检工具：它会在禁用 Hugging Face 网络下载的离线环境下执行公开测试集，并将逐项测试反馈写入 `self_check.json` 与 `self_check.log`。脚本退出码含义如下：

- `0`：全部测试通过。
- `1`：存在失败（Failed）或跳过（Skipped）的测试。
- `2`：发生环境配置错误或执行超时（默认超时时间为 `300` 秒，可通过 `--timeout` 调整）。

## 提交与评分标准（Submission and Grading）

| 题目 | 分值 | 评分依据与提交证据 |
| :--- | :---: | :--- |
| 奖励模型（Reward model） | 40 | 通过奖励模型相关单元测试，且验证集偏好准确率达到至少 60% |
| RLHF 训练（RLHF training） | 40 | 补全训练器三处 TODO、通过相关单元测试，并在 `plots/rlhf_training_curves.png` 中展示奖励提升趋势 |
| 评测与分析（Evaluation） | 20 | 完成基座模型与训练后模型的对比评测，提交 `plots/reward_comparison.png` 及配套指标与生成样例 |

请使用**同一个训练好的奖励模型**对比 RLHF 训练前后的奖励得分。如果训练后奖励未能提升，请在提交结果中附上一份简短的原因分析说明。

### 构建提交压缩包（Build the Submission）

**严禁上传模型权重、训练检查点、数据集或 Python 虚拟环境目录**。请在本地妥善保留选定的奖励模型与策略模型检查点，课程助教如有需要可能会另行要求提供。常规提交压缩包的大小限制为：**压缩后与解压后均不得超过 50 MiB**，且**单个文件不得超过 10 MiB**。

完成三项实验后，运行下方的提交打包命令。训练与评测脚本会自动将最终生效的配置（包含随机种子与命令行覆盖后的实际参数）分别保存为 `logs/reward_model_config.yaml`、`logs/rlhf_config.yaml` 与 `logs/evaluation_config.yaml`。请保持使用默认输出目录以便顺利打包提交：

```bash
python scripts/submission.py --andrew-id YOUR_ANDREW_ID
```

你还可以选择通过 `--report report.md`（或 PDF 文件）附加分析说明文档，以及通过 `--commands commands.txt` 附加精确的复现命令记录。

脚本将生成 `assignment6_YOUR_ANDREW_ID.zip`。如果缺少任何一项必需的实验证据文件，打包流程将立即中止并指明缺失文件。打包脚本还会自动运行公开的学生自检流程，并将其 JSON 反馈结果一并纳入压缩包。即便部分实现测试未通过，脚本仍允许打包提交；但环境配置类错误必须在打包前解决。脚本永远不会删除本地检查点，也不会覆盖已存在的同名压缩包；如需生成新的压缩包，请使用 `--output another_name.zip`。

生成的提交压缩包**仅包含**以下内容：

- `src/`、`scripts/` 与 `tests/` 目录下的 Python 源代码，以及 `README` 与 `requirements.txt`。
- 自动生成的 `package_versions.txt` 与学生自检反馈 `self_check.json`，以及你手动附加的说明文档或命令文件（若提供）。
- 来自 `logs/`、`plots/` 与 `evaluation_results/` 的轻量级指标文件、配置文件、图表与文本生成样例。
- 记录你的 Andrew ID、各文件体积与 SHA-256 校验和的清单文件 `submission_manifest.json`。

必需的 11 项实验证据文件列表如下：

```text
logs/reward_model_metrics.json
logs/rlhf_training_metrics.json
logs/reward_model_config.yaml
logs/rlhf_config.yaml
logs/evaluation_config.yaml
logs/reward_model_training_curves.png
plots/rlhf_training_curves.png
plots/reward_comparison.png
evaluation_results/detailed_comparison.json
evaluation_results/base_model_outputs.json
evaluation_results/rlhf_model_outputs.json
```

以下内容会被自动排除：`outputs/`、`data/`、隐藏文件、缓存目录、模型权重格式文件以及虚拟环境目录；符号链接（Symlinks）会被直接拒绝。如果某张图表或 JSON 文件超出单文件大小上限，请适当降低图像分辨率或减少保存的评测样例数量后重新生成压缩包。最终请提交脚本生成的 ZIP 压缩包，**切勿**直接上传整个代码仓库目录或手动压缩 `outputs/` 目录。

---

## 附录：历史版本 Assignment 6 参考（Fall 2025：高级训练与推理系统）

> **版本说明**：Fall 2026 学期将上述 RLHF 流水线调整为 Assignment 6（沿用仓库 `llmsys_hw7.git`），而上游存档 `llmsys_hw6.md` 记录的是 **Fall 2025 学期的 Assignment 6**（Advanced Training and Inference Systems）。该版本聚焦于工业界常用的大模型高效训练框架 DeepSpeed（ZeRO + LoRA）与高性能推理框架 SGLang，与本课程的 [Lecture 15：分布式训练显存优化（DeepSpeed ZeRO）](../lec15-zero/)、[Lecture 18：大模型高效微调（LoRA / QLoRA / PEFT）](../lec18-peft/) 和 [Lecture 21：SGLang 结构化生成与高效推理](../lec21-sglang-serving/) 直接对应。以下完整保留原文全部规范与配置命令供对照学习。

本历史作业旨在帮助学生熟悉大模型训练与推理阶段广泛采用的工业级系统框架。

### 代码获取与依赖安装（Setting up the code）

初始代码仓库地址为 [https://github.com/llmsystem/llmsys_f25_hw6](https://github.com/llmsystem/llmsys_f25_hw6)。首先需要安装依赖包，**请创建 Python 3.9 的 conda 虚拟环境以避免依赖冲突**：

```bash
module load cuda/12.6.1
module load gcc/10.2.0
pip install datasets
pip install "sglang[all]>=0.4.4.post3" --find-links https://flashinfer.ai/whl/cu124/torch2.5/flashinfer-python
```

### 计算环境配置（Set up environment）

推荐使用 PSC 集群完成本作业，可按如下命令申请包含 2 张 GPU 的交互式计算会话：

```bash
srun --partition=GPU-shared --gres=gpu:2 --time=4:00:00 --pty bash
```

为避免模型权重下载到个人主目录（Home Directory）触发磁盘配额超限错误（Disk Quota Exceeded），请预先指定 Hugging Face 的默认缓存目录：

```bash
export HF_HOME=/ocean/projects/cis240137p/<access-id>/huggingface
export HF_HUB_CACHE=/ocean/projects/cis240137p/<access-id>/huggingface_cache
```

### 历史 Problem 1：基于 DeepSpeed ZeRO 与 LoRA 的训练（5 分）

本任务延续课程示例中的训练流程，要求启用 LoRA 使 7B 规模模型能够在 2 张 GPU 上完成训练。

首先需要在 Hugging Face 页面 [https://huggingface.co/meta-llama/Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf) 申请 Llama-2-7b 模型访问权限。接着修改 `deepspeed/run_llama2_7b_lora.sh` 以启用 LoRA，并探索可行的超参数与 ZeRO 配置，确保训练能够在 **2 张 V100 GPU**（单卡 16GB 显存）上顺利运行：

```bash
cd deepspeed
pip install -r requirements.txt
huggingface-cli login
bash run_llama2_7b_lora.sh
```

### 历史 Problem 2：基于 SGLang 的高效推理（5 分）

[SGLang](https://arxiv.org/abs/2312.07104) 是一套旨在大幅提升大模型服务吞吐量的高效推理系统，由前端编程原语（Frontend Language Primitives）与后端运行时加速引擎（Runtime Acceleration）两部分组成。具体到运行时加速层面，SGLang 引入了以下核心机制：

- **基于 RadixAttention 的高效 KV Cache 复用**

  为了实现跨多次调用与多实例的 KV Cache 共享，SGLang 提出了 **RadixAttention**，在生成结束后不再直接丢弃提示词与生成结果的 KV Cache，而是将其保留在一棵基数树（Radix Tree）中。相较于传统的字典树（Trie Tree），基数树具有更高的空间效率，能够支持更快速的前缀查找、缓存复用、节点插入与淘汰。

  系统同时实现了 **LRU 淘汰策略**（LRU Eviction Policy）与**缓存感知调度策略**（Cache-aware Scheduling Policy）以进一步提高缓存命中率。其中，LRU 淘汰策略每次优先驱逐最近最少使用的叶子节点，从而尽可能保留公共祖先节点的前缀缓存供后续请求复用，直到祖先节点自身也成为叶子并被淘汰为止。（原文配图路径：`hw6/SGLang-LRU-example.png`，展示 RadixAttention 基数树按 LRU 顺序淘汰叶子节点的示例。）

- **缓存感知调度**（Cache-aware Scheduling）

  在批处理（Batch Processing）调度阶段，请求会按照其在前缀树中匹配到的缓存前缀长度进行排序；与传统的先入先出（FIFO）调度不同，拥有更长已匹配前缀的请求将被赋予更高优先级，从而最大化 KV Cache 命中率。

- **基于压缩有限状态机的高效受限解码**（Efficient Constrained Decoding with Compressed FSM）

  SGLang 构建了一套基于压缩有限状态机（Compressed Finite State Machine，FSM）的高速受限解码运行时。通过对状态转移图进行静态分析，系统将相邻的单一转移边（Singular-transition Edges）压缩合并为单条跳转边，从而在解码阶段实现**单步前向一次解码多个确定性 Token**。（原文配图路径：`hw6/SGLang-FSM-example.png`，展示压缩有限状态机合并连续单一转移边以实现多 Token 跳跃解码的示例。）

SGLang 的底层注意力算子后端构建于 [FlashInfer](https://arxiv.org/abs/2501.01005) 之上。

使用 SGLang 执行推理的接口非常简洁：请补全 `sglang/run_sglang.py` 中的 TODO 代码。全部生成任务应当能够在 **15 分钟以内**完成；欢迎尝试不同的并行与调度参数配置以进一步加快运行速度：

```bash
cd sglang
python run_sglang.py
```
