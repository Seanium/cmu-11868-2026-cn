<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 手写数据并行（Part A · 35 分）</div>
    <p>基于 <code>torch.distributed</code> 实现确定性均衡分片、原地梯度 <code>AllReduce</code> 与多卡训练步，在双 V100 上冲刺 <strong>≥ 1.40×</strong> 实测加速。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 同步流水线并行（Part B · 35 分）</div>
    <p>推导对角微批次波次调度 <code>clock_cycles</code> 与跨线程异步执行 <code>Pipe.forward</code>，保持跨卡自动微分并在双 V100 达成 <strong>≥ 1.10×</strong> 加速。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. DeepSpeed ZeRO-2 与 LoRA（Part C · 30 分）</div>
    <p>构建真实双卡 <strong>ZeRO Stage 2</strong> 配置与微批次累积闭环，完成原子化 <code>LoRALinear</code> 注入及纯适配器权重的跨设备序列化。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 双卡评测与自动化基准</div>
    <p>本地 CPU 可验证 <strong>58 分</strong>正确性，PSC Bridges-2 双 V100 节点跑满 <strong>100 分</strong>（含 16 分真实 ZeRO 引擎与 26 分加速基准）。</p>
  </div>
</div>

本实战指南对应 CMU 11-868 **Assignment 5: Distributed Training and Fine-Tuning**（满分 100 分）。作业要求在不依赖高层封装黑盒（如 `DistributedDataParallel`）的前提下，分别实现大规模训练三大核心支柱的最小完备系统：**数据并行**（Part A）、**流水线并行**（Part B）与 **DeepSpeed ZeRO-2 + LoRA 参数高效微调**（Part C）。三部分为相互独立的实验模块，无需拼装成单一混合运行时。前置原理详见 [Lecture 12：分布式数据并行训练](../lec12-data-parallel/)、[Lecture 13：模型并行训练](../lec13-model-parallel/)、[Lecture 15：分布式训练显存优化](../lec15-zero/) 与 [Lecture 18：大模型高效微调](../lec18-peft/)；前置与后续作业衔接见 [Assignment 4：Transformer 融合核](../hw4-transformer-cuda/) 与 [Assignment 6：RLHF 对齐系统](../hw6-rlhf/)。

---

## 1. 任务全景、代码架构与双卡环境搭建

### 1.1 三大模块架构与算力分档

本次作业完全由 `grade.py` 自动评测，所有测试模型与输入张量均在本地即时生成，**不需要**下载外部数据集、预训练权重或注册 Hugging Face 账号，也无需依赖前四次作业的代码或提交任何图表与日志。代码注释及 README 中将 Problem 1 / 2 / 3 分别记为 **Part A / Part B / Part C**。

按运行硬件条件，100 分拆分为三档：

| 分档类型 | 涉及判分项 | 分值 | 运行硬件要求 |
| :--- | :--- | :---: | :--- |
| **本地 CPU 可验证正确性** | Part A（1.1–1.3）、Part B（2.1–2.2）、Part C（3.1 静态配置、3.2、3.4） | **58** | 任意 Linux / macOS 机器（Windows 需使用 WSL） |
| **真实 ZeRO-2 引擎验证** | Part C（3.1 `zero_runtime` 4 分 + 3.3 `zero_updates` 12 分） | **16** | 单节点双 CUDA GPU + 固定版本 **DeepSpeed 0.16.9** |
| **双 V100 端到端加速基准** | Part A（1.4 `dp_performance` 14 分）+ Part B（2.3 `pipeline_performance` 12 分） | **26** | **单节点双 NVIDIA V100 GPU**（PSC Bridges-2 `v100-16:2`） |

### 1.2 仓库目录与可编辑边界

在 PSC 集群上，请务必将仓库克隆至项目存储目录 `$PROJECT` 而非容量受限的 `$HOME`（Python 虚拟环境及依赖包需要数 GB 空间）：

```bash
cd $PROJECT   # PSC 集群推荐路径；本地机器可放任意目录
git clone https://github.com/llmsystem/llmsys_hw5.git
cd llmsys_hw5
```

仓库文件结构与只读约束如下：

```text
llmsys_hw5/
├── assignment/
│   ├── data_parallel.py          # Problem 1 / Part A（唯一允许编辑的数据并行文件）
│   ├── pipeline.py               # Problem 2 / Part B（唯一允许编辑的流水线并行文件）
│   ├── finetune.py               # Problem 3 / Part C（唯一允许编辑的 ZeRO + LoRA 文件）
│   └── runtime.py                # 官方提供：StageWorkers 线程池与 LoRALinear 层（严禁修改）
├── grade.py                      # 自动评测入口：隔离进程运行各项检查并输出 JSON 报告
├── grading/                      # 评测逻辑与加速基准脚本（严禁修改）
├── tests/merged/, tests/grader/  # 评测测试套件（严禁修改）
├── scripts/
│   ├── grade_bridges.sbatch      # PSC Bridges-2 双 V100 批处理评测脚本
│   └── create_submission_zip.sh  # 打包脚本：仅提取 assignment/ 下三个学生文件
└── docs/environments/
    └── core-lock.txt             # Linux 精确评测环境锁文件
```

<div class="intuition-box">
<div class="box-label">工程红线 · 历史目录与提交约束</div>

- **遗留参考目录不计分**：仓库中的 `data_parallel/`、`pipeline/`、`project/`、`tests/test_data_parallel.py`、`tests/test_pipeline.py`、`scripts/run_benchmarks.py` 以及 `legacy/HW5_README.md` 均为旧版作业遗留文件，**不参与评测**。
- **代码区间与导入规范**：所有实现必须写在 `assignment/` 下三个文件的 `# BEGIN_STUDENT` 与 `# END_STUDENT` 标记之间，保持所有公开函数签名和脚手架完整；允许在文件顶部添加标准库、PyTorch 或 `requirements.txt` 内的 `import` 语句，但**不可新建外部模块**，也不可依赖对其他文件的修改（评测端会用官方副本覆盖其余全部文件）。
- **明确禁止事项**：禁止用 `torch.nn.parallel.DistributedDataParallel` 替代手写数据并行；禁止用串行执行替代流水线并发调度；禁止修改 `runtime.py`、测试与基准脚本；禁止对测试样例硬编码输出。

</div>

### 1.3 环境配置与 PSC Bridges-2 节点申请

完整评测环境要求 Linux + **Python 3.11** + 固定版本 **DeepSpeed 0.16.9**（评测器不支持其他版本），且作业刻意限定精度为 **FP32 / FP16**（V100 不支持原生 BF16 Tensor Core，故排除 BF16）。

**方案一：完整 Linux / PSC GPU 环境（含 DeepSpeed 0.16.9）**

```bash
# 1. PSC 集群必须先加载 CUDA 工具链（即使不编译自定义内核，DeepSpeed 也会探测 CUDA）
module load cuda/12.4.0

# 2. 将 pip/uv 缓存重定向至 $PROJECT，防止撑爆 $HOME 配额
export PIP_CACHE_DIR=$PROJECT/.cache/pip
export UV_CACHE_DIR=$PROJECT/.cache/uv

# 3. 创建 Python 3.11 虚拟环境（未安装 uv 时可用 curl -LsSf https://astral.sh/uv/install.sh | sh）
uv venv --python 3.11 --seed .venv
# 若系统已有 Python 3.11，也可用：python3.11 -m venv .venv
source .venv/bin/activate

# 4. 升级 pip 并安装依赖（DS_BUILD_OPS=0 跳过本作业不使用的自定义 CUDA 算子编译）
pip install --upgrade pip
DS_BUILD_OPS=0 pip install -r requirements.txt

# 若 requirements.txt 安装失败或报版本冲突，直接回退到 Linux 精确评测锁文件：
# DS_BUILD_OPS=0 pip install -r docs/environments/core-lock.txt
```

**方案二：本地笔记本 CPU 预览环境（可验证 58 分，无需 DeepSpeed）**

```bash
grep -v '^deepspeed' requirements-merged.txt > requirements-cpu.txt
pip install -r requirements-cpu.txt
```

**PSC Bridges-2 双 V100 节点使用流程**

请在申请 GPU 计算节点**之前**先在登录节点装完所有 Python 依赖，避免浪费 GPU 机时。参考 [PSC Bridges-2 交互式会话文档](https://www.psc.edu/resources/bridges-2/user-guide/#interactive-sessions)：

```bash
# 方式 A：交互式调试会话（申请同一节点两张 16GB V100；调试完务必执行 exit 释放节点）
interact -A <your-allocation> -p GPU-shared --gres=gpu:v100-16:2 -n 5 -t 01:00:00
# （若仅快速跑评测，可将时长设为 -t 00:20:00）

# 进入计算节点提示符后：
module load cuda/12.4.0
cd /path/to/llmsys_hw5
source .venv/bin/activate
python grade.py --device cuda
exit

# 方式 B：非交互批处理作业（sbatch，自动写入 hw56-grade-<jobid>.log 与 artifacts/grade-<jobid>.json）
sbatch -A <your-allocation> scripts/grade_bridges.sbatch

# 若虚拟环境不在仓库根目录 .venv 下，显式指定解释器：
CORE_PYTHON=/absolute/path/to/.venv/bin/python sbatch -A <your-allocation> scripts/grade_bridges.sbatch
```

### 1.4 评测命令与报告解读

`grade.py` 会在独立子进程中依次运行每个判分项，并每完成一项就增量更新 `artifacts/grade.json`（包含得分、状态、耗时、失败原因、日志路径、源码哈希、包版本与 GPU 型号）：

```bash
python grade.py --device cpu                            # 运行全部 CPU 可测项（最高 58 分）
python grade.py --device cpu --section dp               # 仅测 Part A（可选：dp / pipeline / finetune）
python grade.py --device cuda                           # 在双 V100 节点运行全量 100 分评测
python grade.py --device cuda --output artifacts/my-grade.json
```

进程退出码与状态字段含义：
- **退出码 `0`**：所选全部判分项通过。
- **退出码 `1`**：存在测试失败或超时，查看报告中对应项的 log 文件定位断言或 traceback。
- **退出码 `2`**：部分判分项处于 `blocked` 状态。`blocked` 仅代表当前机器缺少所需硬件或依赖（例如在 CPU 或非 V100 显卡上运行双 V100 加速基准），**既不是通过，也不是完整评测后的零分**。

---

## 2. Problem 1（Part A）：数据并行（35 分）

在数据并行（Data Parallelism, DP）中，$W = \text{world\_size}$ 张 GPU 各自持有完整模型副本 $\theta$，在同一迭代步处理全局批次 $\mathcal{B}$ 的不同数据切片 $\mathcal{B}_r$，在反向传播结束后通过集合通信同步梯度，保证所有副本执行完全一致的参数更新。

### 2.1 第一性原理推导：梯度等价性与双卡加速比上限

#### 1. 全局批次梯度与局部平均梯度的数学等价条件

设全局批次 $\mathcal{B}$ 包含 $B = W \cdot b$ 条样本，均分为 $W$ 个互不相交的子批 $\mathcal{B}_0, \dots, \mathcal{B}_{W-1}$（每个子批大小为 $b$），且损失函数采用样本均值归约（mean reduction）：

$$\mathcal{L}(\theta; \mathcal{B}) = \frac{1}{B} \sum_{x \in \mathcal{B}} \ell(\theta; x) = \frac{1}{W \cdot b} \sum_{r=0}^{W-1} \sum_{x \in \mathcal{B}_r} \ell(\theta; x) = \frac{1}{W} \sum_{r=0}^{W-1} \underbrace{\left(\frac{1}{b} \sum_{x \in \mathcal{B}_r} \ell(\theta; x)\right)}_{\mathcal{L}_r(\theta)}$$

由微分算子的线性性质，对 $\theta$ 求梯度得：

$$\nabla_\theta \mathcal{L}(\theta; \mathcal{B}) = \frac{1}{W} \sum_{r=0}^{W-1} \nabla_\theta \mathcal{L}_r(\theta) = \frac{1}{W} \sum_{r=0}^{W-1} g_r$$

<div class="formula-card">
<div class="box-label">等价性边界条件 · 何时“简单按 Rank 求均值”成立？</div>

上述等式严格依赖两个前提：（1）所有 Rank 的局部子批样本数严格相等（$|\mathcal{B}_r| = b$）；（2）损失函数按样本数做等权均值归约。本作业的评测数据加载器保证各 Rank 每步批大小与步数一致，因此 `SUM / world_size` 与单卡全局批次梯度精确等价。若实际工程中遇到变长序列 Token 数不均或最后一个不完整批次，则必须按全局有效 Token 总数加权归约，不能直接除以 `world_size`。

</div>

#### 2. 为什么双 V100 加速比阈值定在 1.40× 而非 2.00×？

设单卡处理 $B = 8192$ 行的前向加反向计算时间为 $T_{\text{comp}}$，优化器原地更新时间为 $T_{\text{opt}}$，模型参数总字节数为 $\Psi$（Problem 1.4 的 8 层 width-2048 FP32 残差 MLP 约含 $8 \times 2 \times 2048^2 \approx 6.7 \times 10^7$ 参数，FP32 下 $\Psi \approx 268\text{ MB}$）。

单卡单步总耗时为：

$$T_1 = T_{\text{comp}} + T_{\text{opt}}$$

在双卡（$W = 2$）手工同步数据并行中，每个参数张量都在反向结束后同步执行一次 `AllReduce`。对于 $W$ 卡 Ring AllReduce，单卡总收发数据量为 $2 \frac{W-1}{W} \Psi$；当 $W = 2$ 时简化为单向发送 $\frac{\Psi}{2}$ 并接收 $\frac{\Psi}{2}$，总传输 $\Psi$ 字节。记双卡互联有效带宽为 $\text{BW}$，多张量独立发起集合通信的启动开销总和为 $T_{\text{launch}}$，则双卡单步耗时为：

$$T_2 = \frac{T_{\text{comp}}}{2} + T_{\text{opt}} + \frac{\Psi}{\text{BW}} + T_{\text{launch}}$$

端到端加速比为：

$$S_{\text{DP}} = \frac{T_1}{T_2} = \frac{T_{\text{comp}} + T_{\text{opt}}}{\frac{1}{2} T_{\text{comp}} + T_{\text{opt}} + \frac{\Psi}{\text{BW}} + T_{\text{launch}}} < 2$$

由于手写版本未做 PyTorch DDP 的 **Gradient Bucketing（梯度分桶）** 与 **反向计算-通信重叠（Backward-Comm Overlap）**（详见 [Lecture 12](../lec12-data-parallel/)），逐参数 `all_reduce` 的通信延迟与优化器步时间无法被掩盖，但大批量 8,192 行的 GEMM 计算时间仍占主导，因此双 V100 实测可稳定超越 **1.40×** 门槛。

### 2.2 子任务规格与工程实现要点（`assignment/data_parallel.py`）

#### Problem 1.1：`partition_indices(size, world_size, seed=1234)`（7 分 · ID: `partitions`）

| 约束维度 | 精确规格要求 | 常见踩坑点 |
| :--- | :--- | :--- |
| **输入校验** | `size < 0` 或 `world_size < 1` 时抛出 `ValueError` | 忽略 `size == 0` 合法场景（应返回 `world_size` 个空列表） |
| **随机打乱** | 使用局部实例 `rng = random.Random(seed)` 执行 `rng.shuffle(indices)` | 调用全局 `random.seed()` / `random.shuffle()` 污染全局随机状态 |
| **均衡切片** | Rank `r` 分得 `base + (1 if r < rem else 0)` 个索引，其中 `base, rem = divmod(size, world_size)` | 使用浮点比例 `int(size * 0.5)` 切片导致余数样本静默丢失 |
| **完备性与边界** | 返回长度为 `world_size` 的列表的列表；并集恰为 `range(size)` 且无重复；`size < world_size` 时允许后置 Rank 为空列表 | `world_size > size` 时提前截断返回列表长度不足 `world_size` |
| **确定性验证** | 相同 `seed` 必须输出完全一致；不同 `seed` 应产生不同划分（评测使用 `size=100, world_size=3`，对比 `seed=19` 与 `20`） | 未实际打乱或步长切分忽略了 `seed` |

#### Problem 1.2：`average_gradients(model)`（7 分 · ID: `gradients`）

评测器会提前初始化进程组，给两个 Rank 各自喂入半个批次并完成反向传播，随后调用你的 `average_gradients(model)`，逐参数校验梯度是否与单进程全批次精确一致。核心约束如下：

1. **必须通过模块属性调用 `all_reduce`**：写作 `dist.all_reduce(...)` 或 `torch.distributed.all_reduce(...)`。评测器通过拦截模块属性统计通信调用次数，**严禁**写成 `from torch.distributed import all_reduce`，否则调用计数为 0 直接判错。
2. **必须用 `SUM` 后原地除以 `world_size`**：CPU 测试使用 `gloo` 后端，`gloo` 不支持 `dist.ReduceOp.AVG`。正确写法是先 `dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)`，再 `param.grad.div_(world_size)`（原地修改，不产生新张量引用）。
3. **跳过未参与前向计算的参数**：未参与计算的模型参数在所有 Rank 上满足 `param.grad is None`，必须跳过并保持为 `None`，不可为其分配零张量或调用通信。

#### Problem 1.3：`train_step(model, optimizer, inputs, targets, loss_fn)`（7 分 · ID: `updates`）

严格按以下五步顺序执行，并返回局部损失的 Python `float` 标量（`float(loss.item())`）：

```text
optimizer.zero_grad() ──► loss = loss_fn(model(inputs), targets)
                      ──► loss.backward()
                      ──► average_gradients(model)
                      ──► optimizer.step()
                      ──► return float(loss.item())
```

> **判分隔离机制**：评测 1.3 时，测试框架会用官方正确的 `average_gradients` 替换你的实现并在双 Rank 上连跑 3 步与单进程比对，因此 1.2 的错误不会连带扣除 1.3 的分数。

#### Problem 1.4：双 V100 加速基准（14 分 · ID: `dp_performance`）

- **基准负载**：FP32 残差 MLP（8 个 width-2048 的 Linear/GELU 残差块），全局批大小 **8,192 行**，SGD 优化器；单卡基线一次跑满 8,192 行，双卡各自跑 4,096 行并同步梯度。
- **计时边界与统计协议**：计入前向、损失计算、反向传播、梯度通信与优化器更新（排除模型构建、输入生成与进程启动）。先运行 **2 步热身（warmup）**，再交替先后顺序执行 **5 组配对测量**（每组包含 **3 次更新**），在边界强制 CUDA 同步，DP 耗时取最慢 Rank 的时间。取 5 组 `baseline_time / parallel_time` 的**中位数**，要求 **$\ge 1.40\times$**。
- **反作弊数值校验**：每组测量后都会逐参数比对双卡权重与单卡基线权重；同时，1.4 性能分要求 1.1、1.2、1.3 全部通过才能获得。

{% details 参考实现模式：assignment/data_parallel.py（点击展开核对边界与细节） %}

```python
import random
import torch
import torch.distributed as dist


def partition_indices(size, world_size, seed=1234):
    if size < 0 or world_size < 1:
        raise ValueError(f"Invalid size={size} or world_size={world_size}")

    indices = list(range(size))
    rng = random.Random(seed)
    rng.shuffle(indices)

    base, rem = divmod(size, world_size)
    partitions = []
    offset = 0
    for rank in range(world_size):
        count = base + (1 if rank < rem else 0)
        partitions.append(indices[offset : offset + count])
        offset += count
    return partitions


def average_gradients(model):
    world_size = dist.get_world_size()
    for param in model.parameters():
        if param.grad is None:
            continue
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
        param.grad.div_(world_size)


def train_step(model, optimizer, inputs, targets, loss_fn):
    optimizer.zero_grad()
    outputs = model(inputs)
    loss = loss_fn(outputs, targets)
    loss.backward()
    average_gradients(model)
    optimizer.step()
    return float(loss.item())
```

**工程自查要点**：
- `partition_indices` 在 `size=0, world_size=3` 时返回 `[[], [], []]`，满足完备性与均衡性。
- `average_gradients` 全程使用 `dist.all_reduce` + `div_`，避免任何额外显存拷贝，同时兼容 `gloo` 与 `nccl`。
- 若未来希望在 `average_gradients` 中进一步压榨通信延迟，可在保证仍调用 `dist.all_reduce` 的前提下注意不要破坏评测器对单次调用或同步语义的预期——对于 8 层 width-2048 MLP（仅约 16–32 个大张量），上述简洁实现在双 V100 上即可轻松超过 1.40×。

{% enddetails %}

---

## 3. Problem 2（Part B）：流水线并行（35 分）

当模型参数与激活超出单卡显存容量时，需要按层切分到多张 GPU 上执行 **模型并行（Model Parallelism）**。若直接将整个批次串行流过各阶段（Stage），任意时刻只有一张 GPU 在工作，其余 $N-1$ 张全部空转。**流水线并行（Pipeline Parallelism）** 将全局批次切分为 $M$ 个微批次（Microbatches），使阶段 $j$ 在处理微批次 $i$ 的同时，阶段 $j-1$ 已并发处理微批次 $i+1$。

### 3.1 第一性原理推导：波次调度、气泡率与加速极限

设模型被切分为 $N$ 个连续阶段（$j \in \{0, \dots, N-1\}$），输入批次被切分为 $M$ 个微批次（$i \in \{0, \dots, M-1\}$）。在 GPipe 风格的同步前向波次调度中，第 $k$ 个时钟周期（Clock Tick）同时活跃的微批次-阶段对满足对角线不变式：

$$i + j = k, \qquad 0 \le i < M, \qquad 0 \le j < N$$

#### 1. 严格推导每个时钟周期 $k$ 的有效阶段区间

将 $i = k - j$ 代入 $0 \le i \le M - 1$，得：

$$0 \le k - j \le M - 1 \iff k - M + 1 \le j \le k$$

与阶段范围 $0 \le j \le N - 1$ 取交集，得到第 $k$ 波次中活跃阶段 $j$ 的精确闭区间：

$$j \in \Big[\max(0,\; k - M + 1),\;\; \min(N - 1,\; k)\Big]$$

总波次数由最大下标和决定：当 $i = M - 1, j = N - 1$ 时，$k_{\max} = M + N - 2$，因此 $k \in \{0, 1, \dots, M + N - 2\}$，共 $M + N - 1$ 个非空波次（当 $M = 0$ 时产生 0 个波次）。

以 $M = 3, N = 3$ 为例，对角波次表展开如下（注意索引顺序的**高频陷阱**：论文图示常用 $F_{a,b}$ 表示**阶段 $a$、微批次 $b$**，而本作业代码接口相反，元组格式为 `(microbatch, stage)` 即 `(i, j)`）：

| 时钟周期 $k$ | 阶段 0（$j=0$） | 阶段 1（$j=1$） | 阶段 2（$j=2$） | 代码 `yield` 输出（按 `stage` 升序） |
| :---: | :---: | :---: | :---: | :--- |
| **0** | `(0, 0)` | 空闲（气泡） | 空闲（气泡） | `[(0, 0)]` |
| **1** | `(1, 0)` | `(0, 1)` | 空闲（气泡） | `[(1, 0), (0, 1)]` |
| **2** | `(2, 0)` | `(1, 1)` | `(0, 2)` | `[(2, 0), (1, 1), (0, 2)]` |
| **3** | 空闲（气泡） | `(2, 1)` | `(1, 2)` | `[(2, 1), (1, 2)]` |
| **4** | 空闲（气泡） | 空闲（气泡） | `(2, 2)` | `[(2, 2)]` |

#### 2. 流水线气泡率与双 V100 理论加速比推导

假设各阶段均衡，单个阶段处理一个微批次耗时 $t_{\text{mb}}$，处理全批次耗时 $M \cdot t_{\text{mb}}$：

- **非流水线（串行）模型并行耗时**：全批次依次经过 $N$ 个阶段，耗时 $T_{\text{serial}} = N \cdot M \cdot t_{\text{mb}}$。
- **流水线并行耗时**：经历 $M + N - 1$ 个波次，总设备时间槽为 $N(M + N - 1)$，其中有效计算槽为 $NM$，空闲气泡槽为 $N(M + N - 1) - NM = N(N - 1)$。

<div class="formula-card">
<div class="box-label">核心定量公式 · GPipe 气泡率与理论加速比</div>

$$f_{\text{bubble}} = \frac{N(N - 1)}{N(M + N - 1)} = \frac{N - 1}{M + N - 1}, \qquad S_{\text{ideal}}(M, N) = \frac{N \cdot M}{M + N - 1} = \frac{N}{1 + \frac{N - 1}{M}}$$

代入 **Problem 2.3** 的实际参数（$N = 2$ 张 V100，$M = 8$ 个微批次，每微批 1,024 行）：

$$f_{\text{bubble}} = \frac{2 - 1}{8 + 2 - 1} = \frac{1}{9} \approx 11.1\%, \qquad S_{\text{ideal}}(8, 2) = \frac{16}{9} \approx 1.78\times$$

</div>

为什么官方双 V100 实测参考解落在实际加速比 **1.42–1.52×**（评测门槛 **1.10×**），而不是 $1.78\times$？
1. **反向传播阶段并非完全并行化**：`Pipe.forward` 仅显式调度了前向微批次波次，随后调用 `loss.backward()` 依赖 PyTorch Autograd 引擎跨设备异步回传梯度（按 DAG 依赖自动并行，但存在引擎调度与同步等待）。
2. **微批次粒度带来的额外开销**：8 次跨卡激活拷贝、Python 线程池唤醒与事件同步、末尾 `torch.cat` 与优化器更新时间都会摊薄理论加速比。
3. **主线程搬运的灾难性退化**：如果在主调用线程执行 `.to(device)` 同步拷贝，会强行等待前序 GPU 内核完成，导致两张卡实质退化为串行执行——官方实测主线程拷贝仅能达到 **~1.06×**（直接低于 1.10× 失败），而将跨卡拷贝放入提交给 worker 的闭包内执行则可达 **1.42–1.52×**！

### 3.2 子任务规格与工程实现要点（`assignment/pipeline.py`）

#### Problem 2.1：`clock_cycles(microbatches, stages)`（5 分 · ID: `schedule`）

- 实现为 Python 生成器（generator），每次 `yield` 一个 `list[tuple[int, int]]`，元素为 `(microbatch, stage)`。
- 共产生 `microbatches + stages - 1` 个非空波次；当 `microbatches == 0` 时不产出任何波次（空生成器）。
- 同一波次 `k` 内包含所有满足 `0 <= i < microbatches`、`0 <= j < stages` 且 `i + j == k` 的二元组，**严格按 `stage` 升序排列**。
- 当 `microbatches < 0` 或 `stages < 1` 时抛出 `ValueError`（在首次迭代生成器时抛出即可，若在调用瞬间抛出亦合法）。

#### Problem 2.2：`Pipe.forward(self, inputs)`（18 分：`forward` 6 分 + `backward` 12 分）

动手前先通读官方提供的 `assignment/runtime.py` 中的 `StageWorkers` 接口：
- `self.stages[j]` 已由构造函数放置在设备 `self.devices[j]` 上并完成子模块注册。
- 支持任意阶段数（评测覆盖 1、2、3 个阶段，且**多阶段可共享同一设备**，例如 3 阶段映射到双卡的 `cuda:0, cuda:1, cuda:0`），**绝不可硬编码设备名**，必须始终读取 `self.devices[...]`。
- `StageWorkers` 提供两个核心原语：
  - `self.workers.submit(stage, fn)`：将无参可调用对象 `fn` 投递到阶段 `stage` 的专属工作线程执行。
  - `self.workers.receive(stage)`：阻塞等待该阶段当前任务完成并返回结果；若工作线程抛出异常，则原样重新抛出。

**严格执行契约（评测器会逐次录制每一次 `submit` 与 `receive` 调用序列！）**：

```text
Step 1: batches = list(torch.split(inputs, self.split_size, dim=0))
        （保留尾部较小微批，支持 split_size > batch_size；转 list 以便原地写回）
          │
Step 2: for wave in clock_cycles(len(batches), len(self.stages)):
          ├── Phase A (并发投递)：严格按 wave 顺序，对每个 (mb, stage) 调用一次 submit(stage, fn)
          │                       禁止插入任何额外 submit（如独立的拷贝任务）
          │                       所有 submit 完成后，才能开始调用 receive！
          └── Phase B (同步回收)：严格按相同 wave 顺序，对每个 (mb, stage) 调用一次 receive(stage)
                                  将结果写回 batches[mb]；整波全部回收完毕后再进入下一波
          │
Step 3: return torch.cat(batches, dim=0)   # 输出必须位于 self.devices[-1]，且保持原样本顺序
```

<div class="intuition-box">
<div class="box-label">四大致命实现陷阱 · 踩中任一条即失分</div>

1. **跨卡拷贝位置错误（吞吐杀手）**：必须将 `.to(target_device)` 放进提交给 `submit` 的函数内部执行（两种策略等价：**入站拉取** `stage_mod(x.to(self.devices[stage]))`，或 **出站推送** 在计算完后推往 `self.devices[stage + 1]`）。放在主循环里搬运虽然数值正确，但会阻塞并发，直接导致 Problem 2.3 跌至 ~1.06×。
2. **Python 闭包晚绑定（Late Binding）**：`fn` 在工作线程中延后执行。如果写 `lambda: self.stages[stage](batches[mb].to(self.devices[stage]))`，由于循环变量 `stage` 和 `mb` 按引用捕获，所有线程看到的都将是当前波次最后一个迭代的值！必须通过默认参数按值冻结：`lambda mod=..., x=..., dev=...: ...`。
3. **`torch.no_grad()` 的线程局部性（Thread-Local State）**：PyTorch 的求导开关（grad mode）是**线程局部状态**！当外部评测以 `with torch.no_grad(): pipe(x)` 调用时，主线程的 `torch.is_grad_enabled()` 为 `False`，但长期驻留的工作线程内部默认仍为 `True`！必须在 `forward` 入口捕获 `grad_enabled = torch.is_grad_enabled()`，并在提交给 worker 的函数内包裹 `with torch.set_grad_enabled(grad_enabled):`，否则 `no_grad` 检查极易因工作线程仍构建计算图而失败。
4. **破坏自动微分图与吞吐异常**：跨卡 `.to()` 严禁使用 `.detach()`（否则梯度在设备边界断裂，上游阶段全无梯度）；遇到阶段抛错时，必须让原始异常按原类型和原消息透传，不可 `try/except` 吞掉或改包为其他异常类型。

</div>

**判分隔离说明**：2.2 的两项测试（`forward` 6 分、`backward` 12 分）均使用评测器自带的正确 `clock_cycles`，因此 2.1 的错误不会影响 2.2；但若 `forward` 自身有错，自然也会连带导致 `backward` 失败。数值验证样例全部采用批次无关的确定性层（不含训练态 BatchNorm 或 Dropout）。

#### Problem 2.3：流水线双卡加速基准（12 分 · ID: `pipeline_performance`）

- **基准负载**：与 Part A 相同的 8 层 width-2048 FP32 残差 MLP、8,192 行全局批次与 SGD，拆为 **每张 V100 各 4 层**。基线采用普通非流水线模型并行（整批 8,192 行先完整跑完 GPU 0，再完整送入 GPU 1）；你的 `Pipe` 将批次拆为 **8 个 1,024 行微批次**。
- **通过门槛**：5 组配对测量（每组 3 步，含 2 步热身、交替执行顺序与参数一致性校验）的中位数加速比 **$\ge 1.10\times$**，且需先通过 Problem 2 全部正确性项（2.1 + 2.2）。

{% details 参考实现模式：assignment/pipeline.py（点击展开核对闭包、线程求导态与设备搬运） %}

```python
import torch
import torch.nn as nn


def clock_cycles(microbatches, stages):
    if microbatches < 0 or stages < 1:
        raise ValueError(
            f"Invalid microbatches={microbatches} or stages={stages}"
        )
    if microbatches == 0:
        return

    total_ticks = microbatches + stages - 1
    for k in range(total_ticks):
        start_stage = max(0, k - microbatches + 1)
        end_stage = min(stages - 1, k)
        wave = [(k - j, j) for j in range(start_stage, end_stage + 1)]
        yield wave


class Pipe(nn.Module):
    # 假设 __init__ 已由脚手架初始化 self.stages, self.devices, self.split_size, self.workers
    def forward(self, inputs):
        batches = list(torch.split(inputs, self.split_size, dim=0))
        num_microbatches = len(batches)
        num_stages = len(self.stages)
        grad_enabled = torch.is_grad_enabled()

        for wave in clock_cycles(num_microbatches, num_stages):
            # Phase A: 先严格按波次顺序提交本波次全部任务（无额外 submit）
            for mb_idx, stage_idx in wave:
                module = self.stages[stage_idx]
                device = self.devices[stage_idx]
                x = batches[mb_idx]

                def task(m=module, inp=x, dev=device, ge=grad_enabled):
                    with torch.set_grad_enabled(ge):
                        if inp.device != dev:
                            inp = inp.to(dev)
                        return m(inp)

                self.workers.submit(stage_idx, task)

            # Phase B: 按完全相同的顺序回收本波次全部结果
            for mb_idx, stage_idx in wave:
                batches[mb_idx] = self.workers.receive(stage_idx)

        # 所有微批在最后一个波次结束后均位于 self.devices[-1]
        return torch.cat(batches, dim=0)
```

**边界与异常说明**：
- 当单阶段（`num_stages == 1`）或多阶段共享同一 GPU（`cuda:0, cuda:1, cuda:0`）时，每个微批最终经过 `self.stages[-1]`，因此结果天然落在 `self.devices[-1]` 上，无需额外跨卡搬运。
- `inp.to(dev)` 是 PyTorch 可微算子（反向传播时自动插入逆向设备搬运），严格保留梯度流，且在 `grad_enabled=False` 时不建立计算图。
- 若某波次中某个 `task` 抛出异常，`self.workers.receive(stage_idx)` 会原样将其重新抛出，满足“保留异常类型与消息”的要求。

{% enddetails %}

---

## 4. Problem 3（Part C）：DeepSpeed ZeRO-2 与 LoRA（30 分）

传统数据并行（Part A）在每张卡上都完整冗余保存了参数、梯度与优化器状态；即便单卡只算一小份数据，大模型微调仍会迅速撞上显存墙。Part C 将 **ZeRO Stage 2 分布式显存分片** 与 **LoRA 参数高效微调** 结合到真实的双卡 DeepSpeed 引擎中。

### 4.1 显存账本与交互模拟：ZeRO Stage 0–3 切分分析

设模型参数量为 $\Phi$，采用工业界标准的 **FP16/BF16 + FP32 主权重混合精度 Adam** 训练时，单副本静态显存由三部分构成：
- **模型参数（$P$）**：FP16 权重占 $2\Phi$ 字节；
- **梯度（$G$）**：FP16 梯度占 $2\Phi$ 字节；
- **优化器状态（$O_s$）**：FP32 主权重副本 $4\Phi$ + Adam 一阶动量 $4\Phi$ + 二阶动量 $4\Phi$ = $12\Phi$ 字节。

三项合计 $16\Phi$ 字节。在 $N_d$ 卡数据并行集群中，DeepSpeed ZeRO 按三个阶段渐进消除跨卡状态冗余：

<div class="formula-card">
<div class="box-label">核心定量公式 · ZeRO Stage 0–3 单卡静态显存与集合通信量</div>

$$M_{\text{DDP}} = 16\Phi, \qquad M_{\text{ZeRO-1}} = 4\Phi + \frac{12\Phi}{N_d}, \qquad M_{\text{ZeRO-2}} = 2\Phi + \frac{14\Phi}{N_d}, \qquad M_{\text{ZeRO-3}} = \frac{16\Phi}{N_d}$$

| 并行级别 | 切分对象 | 单卡静态显存 | 每步集合通信量 | 相对 DDP 通信开销 |
| :--- | :--- | :---: | :---: | :---: |
| **DDP（Stage 0）** | 无（全量冗余） | $16\Phi$ | $2\Phi$（AllReduce） | $1.0\times$ |
| **ZeRO-1** | 优化器状态 $O_s$ | $2\Phi + 2\Phi + 12\Phi/N_d$ | $2\Phi$（ReduceScatter + AllGather） | $1.0\times$ |
| **ZeRO-2（本作业）** | $O_s$ + 梯度 $G$ | $2\Phi + 14\Phi/N_d$ | $2\Phi$（ReduceScatter + AllGather） | $1.0\times$ |
| **ZeRO-3** | $O_s$ + $G$ + 参数 $P$ | $16\Phi/N_d$ | $3\Phi$（AllGather×2 + ReduceScatter） | $1.5\times$ |

</div>

> **补充说明（SGD 与本作业 FP32 数值对照）**：Part C 评测时传入无动量 `torch.optim.SGD` 与 `precision="fp32"` 以消除低精度舍入与动量状态干扰；而在真实 LLM 微调场景（如 AdamW + FP16），ZeRO-2 恰好处于“显存削减幅度极大、且相比 DDP **零额外通信量**”的工程甜点区。

<div class="interactive-widget"><div data-widget="llmsys-zero-mem"></div></div>

**动手观察建议（操作上方模拟器）**：
- **实验 1（定位 ZeRO-2 的显存-通信甜点区）**：保持 $\Phi = 7\text{B}$、$N_d = 8$，依次将 `ZeRO Stage` 从 `0` 滑到 `2`。观察单卡静态显存如何从 `112.0 GB` 降至 `38.5 GB`（Stage 1），再降至 `26.3 GB`（Stage 2，梯度从 `14.0 GB` 压缩为 `1.8 GB`），而每步集合通信量始终锁死在 **`2.0Φ`** 不变。
- **实验 2（观察 ZeRO-2 到 ZeRO-3 的相变代价）**：将 $\Phi$ 调至 `32B`、`N_d = 8`，对比 `Stage 2`（单卡 `120.0 GB`，其中权重独占 `64.0 GB`，超出单张 80GB H100）与 `Stage 3`（单卡降至 `64.0 GB` 可容纳，但通信量从 `2.0Φ` 跳升至 `3.0Φ`——增加 50% 通信代价）。
- **实验 3（双卡场景下的收益量化）**：将 $N_d$ 拨到与本作业一致的 `2`、$\Phi = 7\text{B}$，对比 `Stage 0`（`112.0 GB`）与 `Stage 2`（`63.0 GB`），直观体会哪怕仅有两张 GPU，ZeRO-2 也能砍掉 **43.75%** 的静态显存占用。

### 4.2 LoRA 低秩适配数学推导与非对称初始化原理

对于冻结的线性层权重 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 与偏置 $b \in \mathbb{R}^{d_{\text{out}}}$，**LoRA（Low-Rank Adaptation）** 并联一条秩为 $r \ll \min(d_{\text{in}}, d_{\text{out}})$ 的低秩旁路（由 `assignment/runtime.py` 中提供的 `LoRALinear` 实现）：

$$h = W_0 x + b + \frac{\alpha}{r} B A x$$

其中 $A \in \mathbb{R}^{r \times d_{\text{in}}}$（`lora_A`），$B \in \mathbb{R}^{d_{\text{out}} \times r}$（`lora_B`），冻结基座权重 $W_0, b$ 不参与梯度更新，仅训练 $A, B$。

#### 1. 参数压缩比与梯度流推导

- **可训练参数占比**：
  $$\rho = \frac{r(d_{\text{in}} + d_{\text{out}})}{d_{\text{in}} d_{\text{out}}} = r\left(\frac{1}{d_{\text{in}}} + \frac{1}{d_{\text{out}}}\right)$$
  当 $d_{\text{in}} = d_{\text{out}} = 4096, r = 8$ 时，$\rho = \frac{16}{4096} \approx 0.39\%$，结合 ZeRO-2 后仅需对极少量的适配器参数维护优化器状态与梯度分片。
- **为什么必须采用非对称初始化（$B = 0$ 而 $A \neq 0$）？**
  设上游传回的输出梯度为 $g_h = \frac{\partial \mathcal{L}}{\partial h} \in \mathbb{R}^{d_{\text{out}}}$，由矩阵求导法则可得：
  $$\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r} \, g_h (Ax)^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r} \, B^\top g_h x^\top$$
  1. 初始令 $B = 0$，保证第 0 步时 $\Delta W x = \frac{\alpha}{r} B A x = 0$，适配后的模型输出与原预训练基座**逐比特等价**，不会破坏预训练表征。
  2. 若错误地将 $A$ 和 $B$ 同时初始化为 0，则第 1 步 $\frac{\partial \mathcal{L}}{\partial B} = 0$ 且 $\frac{\partial \mathcal{L}}{\partial A} = 0$，陷入永久零梯度鞍点；保持 $A$ 随机初始化（如 Kaiming/高斯初始化）而 $B = 0$，则第 1 步 $\frac{\partial \mathcal{L}}{\partial B} \neq 0$，更新出非零 $B_1$ 后，第 2 步起 $\frac{\partial \mathcal{L}}{\partial A}$ 也随之激活。

### 4.3 子任务规格与工程实现要点（`assignment/finetune.py`）

#### Problem 3.1：`build_config(world_size, micro_batch, accumulation, precision="fp32")`（6 分：`config` 2 分 + `zero_runtime` 4 分 GPU）

返回的 DeepSpeed 配置字典必须严格满足下表契约：

| 配置键 | 必须设置的值 | 工程理由与禁忌 |
| :--- | :--- | :--- |
| `train_micro_batch_size_per_gpu` | `micro_batch` | 每张 GPU 单次前向/反向处理的微批大小 |
| `gradient_accumulation_steps` | `accumulation` | 两次权重更新之间每张 GPU 累积的微批次数 |
| `train_batch_size` | `world_size * micro_batch * accumulation` | DeepSpeed 强制校验的全局有效批大小恒等式 |
| `zero_optimization` | `{"stage": 2}` | **禁止**添加任何 CPU 或 NVMe offload 配置项 |
| `zero_allow_untested_optimizer` | `True` | 允许评测器传入原生 `torch.optim.SGD` 配合 ZeRO-2 运行 |
| `gradient_clipping` | `0` | 关闭梯度裁剪，确保与单卡参考实现数值严格对齐 |
| `fp16` | `precision == "fp16"` 时为 `{"enabled": True}`；`fp32` 时省略或 `{"enabled": False}` | **禁止**启用 `bf16`；**禁止**包含 `optimizer` 或 `scheduler` 字段 |

- **输入校验**：若 `world_size < 1`、`micro_batch < 1`、`accumulation < 1`，或 `precision not in ("fp32", "fp16")`（包括 `"bf16"`），抛出 `ValueError`。
- **双卡实战检验（`zero_runtime` 4 分）**：评测器在双 GPU 上调用 `build_config(2, 2, 2, "fp32")` 启动真实双 Rank DeepSpeed ZeRO-2 引擎并训练 3 步，与参考模型比对参数。

#### Problem 3.2：`apply_lora(model, target_names, rank=2, alpha=4)`（6 分 · ID: `lora`）

将模型中与 `target_names` 精确匹配的 `nn.Linear` 模块替换为 `LoRALinear(module, rank, alpha)`（名称来自 `model.named_modules()` 的点分路径，如 `"0.2"` 或 `"encoder.proj"`）。

**四大原子化与冻结契约**：
1. **先全量校验，再做任何修改（Transactional Semantics）**：只要遇到以下任一非法条件，必须立刻抛出 `ValueError`，且抛出异常后模型状态必须**完全保持原样**（未替换任何模块、未修改任何 `requires_grad` 标志）：
   - `target_names` 为空；
   - `target_names` 中存在重复名称；
   - 某个名称不在 `model` 中；
   - 对应路径的模块不是 `nn.Linear`；
   - `rank < 1`。
2. **全局冻结基座**：校验全部通过后，冻结原模型**所有**已有参数（包括未被 `target_names` 选中的层！）。替换完成后，整个模型中唯一满足 `requires_grad=True` 的参数只能是目标层新注入的 `lora_A` 与 `lora_B`。
3. **保持设备与精度不变**：不可把模型迁往其他设备或更改其 `dtype`，并确保新创建的 `LoRALinear` 参数与原线性层处于相同设备与精度。
4. **原地返回**：返回传入的同一个 `model` 对象引用。

#### Problem 3.3：`train_microbatch(engine, inputs, targets, loss_fn)`（12 分 · ID: `zero_updates`，双 GPU）

评测器在双 GPU 上配置每 Rank 每步 2 个微批次、连续执行 3 个优化器步（每 Rank 共调用 6 次 `train_microbatch`），每步结束后核对适配器权重与单进程参考完全一致、且冻结基座权重丝毫未变。

调用逻辑极其精炼，但与 Part A 的 `train_step` 存在**本质区别**：

```text
loss = loss_fn(engine(inputs), targets)
  ──► engine.backward(loss)    # DeepSpeed 内部自动完成损失缩放与 ZeRO-2 梯度归约/分片
  ──► engine.step()            # 仅在累积窗口末尾更新参数并自动清零梯度
  ──► return float(loss.item())
```

<div class="intuition-box">
<div class="box-label">与 Part A 的关键反差 · 严禁手动清梯度或除损失</div>

在 DeepSpeed 引擎接管训练循环后，**引擎自身完全掌管梯度累积、梯度清零与损失缩放**。以下三类惯性写法全部会导致 12 分清零：
1. **严禁手动清零梯度**：绝不能调用 `engine.zero_grad()`、`optimizer.zero_grad()` 或 `model.zero_grad()`——这会在累积窗口中间把前面微批次辛苦累积的梯度直接抹掉！
2. **严禁手动缩放损失**：绝不能把 `loss` 除以 `gradient_accumulation_steps`——`engine.backward(loss)` 内部已自动执行缩放，手动再除一次会导致有效学习率缩小为 $1/K$。
3. **严禁绕过引擎直调底层**：绝不能调用 `loss.backward()` 或 `optimizer.step()`。

</div>

#### Problem 3.4：`save_adapter(model, path)` 与 `load_adapter(model, path)`（6 分 · ID: `adapter`）

这两个接口接收的是普通完整参数模型（非 ZeRO-3 分片状态），`path` 可能是 `str` 或 `pathlib.Path`（父目录保证已存在），用于仅持久化体积极小的 LoRA 适配器权重：

- **`save_adapter(model, path)`**：
  - 仅提取 `model.named_parameters()` 中名为 `lora_A` 或 `lora_B` 的参数（如 `"0.lora_A"`、`"encoder.proj.lora_B"`），打包为**扁平字典** `{name: param.detach().cpu().clone()}`。
  - 若模型中没有任何适配器参数，抛出 `ValueError`。
  - 使用 `torch.save` 落盘，且**必须是 CPU 张量副本**并能被 `torch.load(path, weights_only=True)` 无报错加载（若误存了 CUDA 张量，评测端在 GPU 检查中会立刻暴露设备泄漏或跨设备加载异常）。
- **`load_adapter(model, path)`**：
  - 使用 `torch.load(path, map_location="cpu", weights_only=True)` 加载字典。
  - **全量原子校验后才允许写入**：比对文件中的键集合与模型当前全部 `lora_A` / `lora_B` 参数名集合，若存在**缺失键**、**多余键**、非张量值或任意**形状不匹配（shape mismatch）**，立刻抛出 `ValueError` 且**不修改模型任何参数**。
  - 校验全部通过后，在 `with torch.no_grad():` 上下文内调用 `param.copy_(tensor.to(device=param.device, dtype=param.dtype))` 原地拷入数值，**不可替换 `nn.Parameter` 对象本身**，也不可触碰任何基座权重。

{% details 参考实现模式：assignment/finetune.py（点击展开核对原子校验与跨设备安全加载） %}

```python
import torch
import torch.nn as nn
from assignment.runtime import LoRALinear


def build_config(world_size, micro_batch, accumulation, precision="fp32"):
    if world_size < 1 or micro_batch < 1 or accumulation < 1:
        raise ValueError(
            f"world_size={world_size}, micro_batch={micro_batch}, "
            f"accumulation={accumulation} must all be >= 1"
        )
    if precision not in ("fp32", "fp16"):
        raise ValueError(f"Unsupported precision: {precision!r}")

    cfg = {
        "train_micro_batch_size_per_gpu": micro_batch,
        "gradient_accumulation_steps": accumulation,
        "train_batch_size": world_size * micro_batch * accumulation,
        "zero_optimization": {"stage": 2},
        "zero_allow_untested_optimizer": True,
        "gradient_clipping": 0,
    }
    if precision == "fp16":
        cfg["fp16"] = {"enabled": True}
    return cfg


def _get_parent_and_attr(model, dotted_name):
    if "." in dotted_name:
        parent_name, attr_name = dotted_name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
    else:
        parent, attr_name = model, dotted_name
    return parent, attr_name


def apply_lora(model, target_names, rank=2, alpha=4):
    target_list = list(target_names)
    if not target_list:
        raise ValueError("target_names must be non-empty")
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    if len(set(target_list)) != len(target_list):
        raise ValueError("Duplicate module names in target_names")

    named_mods = dict(model.named_modules())
    # Phase 1: 严格全量前置校验（任何异常均零副作用退出）
    for name in target_list:
        if name not in named_mods:
            raise ValueError(f"Module {name!r} not found in model")
        mod = named_mods[name]
        if type(mod) is not nn.Linear:
            raise ValueError(
                f"Module {name!r} is {type(mod).__name__}, expected nn.Linear"
            )

    # Phase 2: 冻结全部原始参数
    for param in model.parameters():
        param.requires_grad = False

    # Phase 3: 逐个替换为 LoRALinear（保持原设备与精度）
    for name in target_list:
        orig = named_mods[name]
        parent, attr = _get_parent_and_attr(model, name)
        lora_mod = LoRALinear(orig, rank=rank, alpha=alpha)
        # 显式确保新注入的适配器参数与原权重同设备、同精度
        ref_dev = orig.weight.device
        ref_dtype = orig.weight.dtype
        lora_mod.to(device=ref_dev, dtype=ref_dtype)
        setattr(parent, attr, lora_mod)

    return model


def train_microbatch(engine, inputs, targets, loss_fn):
    outputs = engine(inputs)
    loss = loss_fn(outputs, targets)
    engine.backward(loss)
    engine.step()
    return float(loss.item())


def _collect_adapter_params(model):
    adapters = {}
    for name, param in model.named_parameters():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("lora_A", "lora_B"):
            adapters[name] = param
    return adapters


def save_adapter(model, path):
    adapters = _collect_adapter_params(model)
    if not adapters:
        raise ValueError("Model contains no LoRA adapter parameters")
    payload = {
        name: param.detach().cpu().clone() for name, param in adapters.items()
    }
    torch.save(payload, path)


def load_adapter(model, path):
    adapters = _collect_adapter_params(model)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError("Adapter file must contain a state dict")

    expected_keys = set(adapters.keys())
    loaded_keys = set(loaded.keys())
    if expected_keys != loaded_keys:
        missing = sorted(expected_keys - loaded_keys)
        extra = sorted(loaded_keys - expected_keys)
        raise ValueError(
            f"Adapter key mismatch: missing={missing}, extra={extra}"
        )

    # Phase 1: 逐张量类型与形状全量预校验
    for name, param in adapters.items():
        val = loaded[name]
        if not isinstance(val, torch.Tensor):
            raise ValueError(f"Adapter entry {name!r} is not a Tensor")
        if val.shape != param.shape:
            raise ValueError(
                f"Shape mismatch for {name!r}: expected {tuple(param.shape)}, "
                f"got {tuple(val.shape)}"
            )

    # Phase 2: 原地拷贝（不替换 Parameter 对象，不修改基座权重）
    with torch.no_grad():
        for name, param in adapters.items():
            param.copy_(loaded[name].to(device=param.device, dtype=param.dtype))
```

**细节说明**：
- `apply_lora` 中使用 `type(mod) is not nn.Linear` 可以避免把已经被封装过的 `nn.Linear` 子类（或潜在的 `LoRALinear` 子类）重复套壳；如果确定只需校验原生线性层，这是最严谨的判断。同时注意 `orig` 内部权重已被 Phase 2 冻结，而 `LoRALinear(orig, ...)` 新建的 `lora_A` / `lora_B` 默认 `requires_grad=True`。
- `save_adapter` 显式 `.detach().cpu().clone()` 保证落盘的是干净、独立存储的 CPU 张量，不携带原张量的 view 大存储块或 CUDA 设备句柄。

{% enddetails %}

---

## 5. 完整评分细则、调试避坑清单与提交流程

### 5.1 全量 13 项自动评测细则表

所有判分项均采用 **全有或全无（all-or-nothing）** 计分制；课程助教会在双 V100 节点上运行 `python grade.py --device cuda` 重新评测全部 13 项。

| 题目 | Grader ID | 评测验收标准 | GPU 需求 | 分值 |
| :---: | :--- | :--- | :---: | :---: |
| **1.1** | `partitions` | 数据集划分：完备性、均衡性、局部随机种子确定性 | CPU / GPU | **7** |
| **1.2** | `gradients` | 多 Rank 平均梯度与单进程全批次精确一致 | CPU / GPU | **7** |
| **1.3** | `updates` | 连续 3 个训练步权重与单进程参考精确一致 | CPU / GPU | **7** |
| **1.4** | `dp_performance` | 双 V100 数据并行训练加速比 **$\ge 1.40\times$** | **双 V100** | **14** |
| **2.1** | `schedule` | 对角微批次时钟波次调度器 | CPU / GPU | **5** |
| **2.2** | `forward` | `submit`/`receive` 顺序、输出数值与设备、`no_grad`、异常透传 | CPU / GPU | **6** |
| **2.2** | `backward` | 输入梯度、全部参数梯度与连续 3 次优化器更新对齐串行基线 | CPU / GPU | **12** |
| **2.3** | `pipeline_performance` | 双 V100 流水线加速比 **$\ge 1.10\times$** | **双 V100** | **12** |
| **3.1** | `config` | 静态批大小与精度配置字典校验 | CPU / GPU | **2** |
| **3.1** | `zero_runtime` | 使用 `build_config` 启动真实双 Rank ZeRO-2 引擎训练 3 步 | **双 GPU** | **4** |
| **3.2** | `lora` | LoRA 原子目标替换、全局基座冻结、设备与精度保持 | CPU / GPU | **6** |
| **3.3** | `zero_updates` | 真实双卡梯度累积 ZeRO-2 连续 3 个优化器步对齐参考 | **双 GPU** | **12** |
| **3.4** | `adapter` | 纯适配器保存/重载与非法文件原子拒收 | CPU / GPU | **6** |
| **合计** | — | — | — | **100** |

> **关键判分规则提醒**：
> 1. **CPU 通过不等于 GPU 必过**：在正式 GPU 评测中，1.2、1.3、2.2、3.2、3.4 均运行在 CUDA 设备上，能够捕获 CPU 测不出的设备错位（如输出留在错误 GPU、`save_adapter` 误保存 CUDA 张量、新注入 LoRA 层留在 CPU）。
> 2. **性能分门槛与隔离**：Part A / Part B 的加速分（14 分与 12 分）要求同模块的全部正确性项均通过才能获得；但性能未达标不会扣除已拿到的正确性分，也不会影响 Part C。若在非 V100 显卡上运行，两项加速基准将显示为 `blocked`。
> 3. **规格权威来源**：若作业网页与仓库 `README.md` 偶有措辞差异，以评测源码 `tests/merged/` 与 `grading/` 为最终依据。

### 5.2 高频故障诊断速查表

| 所属模块 | 故障现象 / 报错信息 | 根因定位 | 修复方案 |
| :---: | :--- | :--- | :--- |
| **环境** | PSC 上 `import deepspeed` 报错找不到 `nvcc` 或 `CUDA_HOME` | 未加载 CUDA 模块，DeepSpeed 初始化时会探测工具链 | 先执行 `module load cuda/12.4.0`，安装依赖时前缀 `DS_BUILD_OPS=0` |
| **Part A** | `gloo` 后端报 `ReduceOp.AVG is not supported` | 在 CPU 测试中直接使用了 `dist.ReduceOp.AVG` | 改为 `dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)` 后 `p.grad.div_(world_size)` |
| **Part A** | 梯度数值正确，但 `gradients` 仍判失败（调用次数为 0） | 顶部写了 `from torch.distributed import all_reduce` | 改为模块属性调用 `dist.all_reduce(...)` 或 `torch.distributed.all_reduce(...)` |
| **Part A** | `partitions` 报全局 RNG 状态被改动 | 调用了 `random.seed()` 或全局 `random.shuffle()` | 改用局部对象 `rng = random.Random(seed); rng.shuffle(...)` |
| **Part B** | `forward`/`backward` 全过，但双 V100 加速仅 ~1.06× | 跨卡 `.to()` 写在主线程循环里，强行串行化了两张 GPU | 将 `.to(device)` 移入提交给 `self.workers.submit` 的任务函数内部 |
| **Part B** | 输出张量全变成最后一个微批次的结果或设备不匹配 | 闭包未绑定循环变量，产生 Python Late Binding | 在 `def task(m=..., inp=..., dev=...):` 中通过默认参数按值捕获 |
| **Part B** | `with torch.no_grad():` 下输出仍有 `requires_grad=True` | `no_grad` 为线程局部状态，工作线程未继承主线程求导开关 | 在 `forward` 开头捕获 `ge = torch.is_grad_enabled()` 并在 worker 内 `with torch.set_grad_enabled(ge):` |
| **Part B** | 前序 Stage 权重梯度全为 `None` 或全 0 | 跨卡搬运时误加了 `.detach()` 切断 Autograd 计算图 | 直接调用 `inp.to(dev)`，绝不 `detach()` |
| **Part C** | `zero_updates` 权重更新幅度仅为参考值的 $1/2$ | 手动做了 `loss / accumulation` 或多调用了 `zero_grad()` | 删除手动除步数与 `zero_grad()`，完全交给 `engine.backward(loss)` + `engine.step()` |
| **Part C** | `lora` 或 `adapter` 在异常输入用例后判失败 | 校验与修改交织在一起，抛异常前已改了部分模块或权重 | 拆成独立两阶段：Phase 1 全量校验通过后，Phase 2 再统一写入 |

### 5.3 打包与提交清单

在仓库根目录且**已激活虚拟环境**（打包脚本内部依赖 `python3`）的前提下执行：

```bash
source .venv/bin/activate
bash scripts/create_submission_zip.sh
```

脚本会生成 `dist/hw56_submission_<timestamp>.zip` 并打印其路径，压缩包内**仅包含 `assignment/` 下的三个学生源文件**（`data_parallel.py`、`pipeline.py`、`finetune.py`）。将该 zip 文件直接上传至 **Canvas**；切勿手动打包整个仓库、`.venv`、checkpoint、日志或截图。

<div class="takeaway">

**HW5 核心系统工程 Takeaway**

1. **分布式等价性的数学契约**：数据并行的梯度平均依赖等批大小与均值归约；流水线并行的前向/反向等价依赖跨卡不切断 Autograd 图与批次无关算子；ZeRO-2 梯度累积的数值等价依赖把缩放与清零控制权完整交还给 DeepSpeed 引擎。
2. **并发与延迟掩盖的第一性法则**：在多卡流水线中，哪怕把仅仅一行 `.to(device)` 留在主线程，都会引发隐式流同步，将 1.45× 并发加速腰斩至 1.06×——**凡是触发跨设备同步的操作，必须下沉到并发工作线程中执行**。
3. **生产级状态修改的原子性**：`apply_lora` 与 `load_adapter` 均遵循「先只读全量校验，再原地变更」的事务语义，保证任意非法配置或损坏检查点都不会将模型留在半修改的脏状态。

</div>

---

## 6. 工程自测题（点击展开解析）

{% details 自测题 1：在 Part A 中，若模型某层存在仅在前向分支偶尔执行的条件参数，导致 Rank 0 有梯度而 Rank 1 上 `param.grad is None`，直接运行我们的 `average_gradients` 会发生什么？ %}

会发生**永久分布式死锁（NCCL / Gloo Hang）**。

`dist.all_reduce` 是阻塞式集合通信原语，要求进程组内**所有 Rank 按完全相同的顺序参与同一次通信**。如果 Rank 0 看到 `param.grad is not None` 并进入 `all_reduce`，而 Rank 1 因为 `param.grad is None` 执行了 `continue` 跳过该参数，Rank 0 将无限期等待 Rank 1 加入，最终触发分布式通信超时。

本作业保证所有 Rank 具有相同的梯度存在模式；在工业界 PyTorch DDP 中，处理动态条件分支（如 `find_unused_parameters=True`）则需要遍历 Autograd 图识别未触达参数并注入零梯度占位后再统一归约。

{% enddetails %}

{% details 自测题 2：在 Part B 中，如果模型固定拆成 $N = 4$ 个阶段，想要把流水线气泡率压到 $10\%$ 以下，至少需要切分多少个微批次 $M$？这会带来什么显存权衡？ %}

代入气泡率公式 $f_{\text{bubble}} = \frac{N - 1}{M + N - 1} < 0.10$，将 $N = 4$ 代入：

$$\frac{3}{M + 3} < 0.10 \implies M + 3 > 30 \implies M \ge 28$$

即在 4 阶段同步 GPipe 调度下，至少需要 $M = 28$ 个微批次才能把气泡率压到 $10\%$ 以下。

**显存与算术强度双重权衡**：
1. 在 GPipe 调度中，所有 $M$ 个微批次的激活值都必须滞留在显存中直到整轮前向结束才开始反向释放，激活峰值显存随 $M$（等价于总批大小）线性放大；工业界因此衍生出 **1F1B（One Forward One Backward）调度**，将各阶段同时在飞的激活微批数封顶至 $O(N)$（详见 [Lecture 13](../lec13-model-parallel/)）。
2. 若固定全局批大小 $B$ 而一味增大 $M$，单微批大小 $b = B / M$ 会不断缩小，导致矩阵乘算术强度跌破 GPU Roofline 拐点，退化为访存受限，反而抵消气泡减少带来的收益。

{% enddetails %}

{% details 自测题 3：为什么 `Pipe.forward` 必须写成“两个分离的 `for` 循环（先全部 `submit`，再全部 `receive`）”，而不能合并成一个循环里紧接着 `submit` 后立刻 `receive`？ %}

如果把同一波次写为：

```python
for mb_idx, stage_idx in wave:
    self.workers.submit(stage_idx, task)
    batches[mb_idx] = self.workers.receive(stage_idx)  # 错误！
```

当 `wave = [(1, 0), (0, 1)]` 时，主线程提交阶段 0 的任务后会立刻在 `receive(0)` 阻塞等待 GPU 0 算完微批次 1，**直到 GPU 0 彻底完工后才把微批次 0 提交给 GPU 1**。这彻底消灭了波次内不同 GPU 之间的并行重叠，使流水线退化为比单批串行还要慢的“逐微批串行”，既通不过评测器对 `submit`/`receive` 顺序的严格断言，也无法获得任何并发加速。

{% enddetails %}

{% details 自测题 4：在 Part C 的 `load_adapter` 中，为什么必须用 `with torch.no_grad(): param.copy_(...)` 原地拷贝，而不能直接执行 `setattr(module, "lora_A", nn.Parameter(loaded_tensor))`？ %}

如果用 `setattr` 替换了原有的 `nn.Parameter` 实例，会立刻破坏所有外部引用旧参数对象身份（Python object identity / memory pointer）的系统组件：
1. **优化器失联**：已构造的 `optimizer = torch.optim.SGD(model.parameters(), ...)` 内部参数组仍持有**旧 `nn.Parameter` 对象**的引用；替换对象后，优化器更新的仍是旧张量，模型实际前向所用的新参数永远不会再被更新！
2. **DeepSpeed / 钩子绑定失效**：分布式引擎注册在原 `Parameter` 上的梯度归约钩子（grad hooks）与分片映射表同样绑定到原对象指针。

使用 `with torch.no_grad(): param.copy_(...)` 在保留原 `nn.Parameter` 对象地址与 `requires_grad` 属性的同时安全覆盖底层数据，且避免在 Autograd 图中记录不必要的原地写操作历史。

{% enddetails %}

{% details 自测题 5：为什么 `build_config` 必须设置 `train_batch_size = world_size * micro_batch * accumulation`，而若把三者中任意一个改错会引发什么问题？ %}

DeepSpeed 在 `deepspeed.initialize` 阶段会强制执行全局批大小守恒断言：

$$B_{\text{global}} = N_d \times B_{\text{micro}} \times K_{\text{accum}}$$

若三者不满足该乘积关系，DeepSpeed 会直接抛出 `AssertionError` 拒绝启动引擎；更深一层看，DeepSpeed 内部依赖 $K_{\text{accum}}$ 对每次 `engine.backward(loss)` 的梯度自动执行 $1 / K_{\text{accum}}$ 缩放，并依赖 $N_d$ 在 ZeRO-2 的 `ReduceScatter` 阶段执行跨卡平均，使得经过 $K_{\text{accum}}$ 次微批次累积后，每个优化器步拿到的分片梯度严格等于 $B_{\text{global}}$ 样本上的全局平均梯度。

{% enddetails %}
