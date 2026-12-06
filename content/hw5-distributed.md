本作业要求实现多 GPU 大模型训练与微调中三项核心技术的关键组件：**数据并行**（Data Parallelism）、**流水线并行**（Pipeline Parallelism）以及基于 **DeepSpeed ZeRO 与 LoRA** 的高效微调。三个部分相互独立、各自构成完整实验，无需将它们整合到同一个运行时中。其中 Problem 1 与 Problem 2 包含由评测脚本自动测量的训练加速比基准，Problem 3 仅评测正确性；本作业不要求完成完整训练轮次（epoch）、达到特定准确率阈值，也无需提交图表或日志。

> 配套理论课程可参考 [Lecture 12：数据并行](../lec12-data-parallel/)、[Lecture 13：模型并行与流水线并行](../lec13-model-parallel/)、[Lecture 15：DeepSpeed ZeRO](../lec15-zero/) 以及 [Lecture 18：参数高效微调与 LoRA](../lec18-peft/)。

整份作业由随附的自动评测脚本 `grade.py` 评分，满分 **100 分**。课程组将在两张 V100 GPU 上对提交的压缩包运行同一份评测脚本以计算最终成绩（详见下文「评分标准」一节）。提交前你可以自行运行评测脚本验证：

- **58 分**：正确性检查，也可在无 GPU 的 Linux 或 macOS 机器上运行（Windows 环境请使用 WSL）。
- **16 分**：验证真实的 DeepSpeed ZeRO 引擎，需要两张 CUDA GPU 与 DeepSpeed 0.16.9。
- **26 分**：数据并行与流水线并行的训练加速比基准，仅在两张 V100 GPU 上测量。

所有测试模型与输入数据（fixtures）均在本地生成，无需下载数据集或预训练权重，无需 Hugging Face 账号，也不依赖先前作业的代码。仓库 `README.md` 与代码注释中将 Problem 1、2、3 分别称为 Part A、Part B 与 Part C。

## 代码获取与环境配置（Setting up the Code）

初始代码仓库为 [llmsystem/llmsys_hw5](https://github.com/llmsystem/llmsys_hw5)。在 PSC 集群上，请将其克隆到项目存储目录 `$PROJECT` 下而非家目录（home directory），因为后续在仓库内创建的 Python 虚拟环境需要占用数 GB 空间：

```bash
cd $PROJECT                 # on PSC; anywhere you like on other machines
git clone https://github.com/llmsystem/llmsys_hw5.git
cd llmsys_hw5
```

### 代码文件布局（Code files layout）

```text
assignment/
    data_parallel.py        # Problem 1: data parallelism (you edit this file)
    pipeline.py             # Problem 2: pipeline parallelism (you edit this file)
    finetune.py             # Problem 3: ZeRO + LoRA (you edit this file)
    runtime.py              # Provided: pipeline workers and the LoRA layer (do not edit)
grade.py                    # The grader: runs every criterion and writes a JSON report
grading/                    # Grader checks and speedup benchmarks (do not edit)
tests/merged/, tests/grader/  # Grader tests (do not edit)
scripts/
    grade_bridges.sbatch    # Runs the full grader on two V100s on PSC Bridges-2
    create_submission_zip.sh
```

目录 `data_parallel/`、`pipeline/`、`project/` 以及 `tests/test_data_parallel.py`、`tests/test_pipeline.py`、`scripts/run_benchmarks.py` 均为旧版 HW5 的历史遗留文件，仅作参考，**不参与评分**；旧版作业说明保留在 `legacy/HW5_README.md` 中。

### 环境配置（Environment Setup）

完整评测环境需在 Linux 上使用 **Python 3.11**。请在仓库根目录执行以下命令，在仓库内创建 `.venv` 虚拟环境：

```bash
# On PSC, load the CUDA module first. DeepSpeed checks the CUDA toolkit
# even though this assignment does not compile any custom kernels.
module load cuda/12.4.0

# On PSC, keep package caches out of your small home directory
export PIP_CACHE_DIR=$PROJECT/.cache/pip UV_CACHE_DIR=$PROJECT/.cache/uv

# Create a Python 3.11 environment. If uv is not installed yet:
#   curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
pip install --upgrade pip
DS_BUILD_OPS=0 pip install -r requirements.txt
```

如果机器上已安装 Python 3.11，也可以直接使用标准库 `python3.11 -m venv .venv` 替代 `uv venv`：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
DS_BUILD_OPS=0 pip install -r requirements.txt
python grade.py --device cpu
```

环境配置注意事项：

- 必须使用锁定版本 **DeepSpeed 0.16.9**；评测脚本不支持其他版本。
- `DS_BUILD_OPS=0` 指示 DeepSpeed 在安装阶段跳过可选 CUDA 核函数的编译，本作业不会用到这些核函数。
- 在 V100 上请使用 FP32 或 FP16；本作业有意排除 BF16。
- 在个人笔记本等纯 CPU 机器上，你可以运行 58 分的 CPU 正确性检查，此时不需要安装 DeepSpeed。可先过滤掉 DeepSpeed 再安装其余锁定依赖：

```bash
grep -v '^deepspeed' requirements-merged.txt > requirements-cpu.txt
pip install -r requirements-cpu.txt
```

- 如果 `pip install -r requirements.txt` 失败，或评测脚本报依赖包版本错误，请使用与官方评测完全一致的锁定文件重新安装（仅限 Linux；该环境快照包含 Linux CUDA 依赖，不适用于 macOS）：

```bash
DS_BUILD_OPS=0 pip install -r docs/environments/core-lock.txt
```

### 在 PSC Bridges-2 上申请 GPU（Requesting GPUs on PSC）

运行 GPU 评测项需要在**同一计算节点上申请两张 V100 GPU**（`GPU-shared` 分区的 `v100-16:2`）。运行完整评测前必须加载 `module load cuda/12.4.0`——即便不使用自定义优化器或核函数，DeepSpeed 仍会探测 CUDA 工具链。

如需交互式调试，请使用分配给本课程的 GPU 配额（请勿复制其他同学的账号名称）：

```bash
# Use the GPU allocation assigned to this course
interact -A <your-allocation> -p GPU-shared --gres=gpu:v100-16:2 -n 5 -t 01:00:00

# After the compute-node prompt appears:
module load cuda/12.4.0
cd /path/to/llmsys_hw5
source .venv/bin/activate
python grade.py --device cuda
exit
```

（若使用仓库外部的虚拟环境，在计算节点中可直接调用 `/path/to/venv/bin/python grade.py --device cuda`；快速验证时也可参考仓库 README 将 `-t` 设为 `00:20:00`。）

也可以直接在仓库根目录提交随附的批处理作业脚本：

```bash
sbatch -A <your-allocation> scripts/grade_bridges.sbatch

# If your environment is not .venv inside the repository:
CORE_PYTHON=/absolute/path/to/.venv/bin/python sbatch -A <your-allocation> scripts/grade_bridges.sbatch
```

该脚本在 `GPU-shared` 分区申请两张 `v100-16` GPU（课程官网说明上限为 1 小时，仓库 README 标注为 20 分钟，具体时长以脚本内配置为准），将得分打印到 `hw56-grade-<jobid>.log`，并将评测报告写入 `artifacts/grade-<jobid>.json`，各评测项的详细日志保存在 `artifacts/grade-<jobid>-logs/` 下。

请务必在**申请 GPU 之前**完成所有依赖包的安装（若家目录配额紧张，将虚拟环境与包缓存放在 `$PROJECT` 目录），并在交互式调试结束后务必执行 `exit` 以释放 GPU 资源。详情参阅 [PSC 交互式会话使用指南](https://www.psc.edu/resources/bridges-2/user-guide/#interactive-sessions)。

### 代码实现区域与规则（Implementation Markers）

你需要编写的所有代码均位于 `assignment/` 目录下三个文件的 `# BEGIN_STUDENT` 与 `# END_STUDENT` 标记之间：

- `assignment/data_parallel.py`
- `assignment/pipeline.py`
- `assignment/finetune.py`

请保持公共函数签名和已提供的脚手架代码完整不变。除了上述标记区域内的代码外，你可以在这三个文件的顶部添加所需的 `import` 语句（仅限 Python 标准库、PyTorch 或 `requirements.txt` 中已包含的包，无需额外第三方依赖）。

最终仅提交并评测这三个文件；评测系统会使用自带副本覆盖其余所有文件，因此不要新建额外模块，也不要依赖对其他文件的修改。允许使用常规 Python 与 PyTorch 操作，但**严禁**：

- 使用 `DistributedDataParallel`（DDP）替代手动数据并行实现；
- 用按顺序逐阶段执行的串行模型替代流水线并行；
- 修改随附的 `runtime.py`、评测脚本或测试文件；
- 针对测试夹具（fixtures）硬编码输出结果。

### 运行评测与解读结果（Checking Your Work）

评测脚本会在独立的新进程中逐项执行每个评测标准，并打印所得分数：

```bash
python grade.py --device cpu                        # all CPU-checkable criteria (up to 58 points)
python grade.py --device cpu --section dp           # only Problem 1 (also: pipeline, finetune)
python grade.py --device cuda                       # full grade inside a two-V100 allocation
python grade.py --device cuda --output artifacts/my-grade.json
```

评测报告默认写入 `artifacts/grade.json`，每完成一项评测便会实时更新，内容涵盖每项标准的得分、状态、耗时、失败原因、对应日志路径（记录失败时的断言或异常回溯）、源文件哈希值、依赖包版本以及 GPU 型号。

状态说明与退出码：

- `blocked` 表示当前机器缺少运行该评测项所需的硬件或依赖包（例如在 CPU 或非 V100 GPU 上运行加速比基准）。它**既不是测试通过，也不是完整评测后的零分或失败**；在两张 V100 GPU 上重新运行即可执行全部评测项。
- **退出码**（Exit codes）：`0` 表示所有选中的评测项全部通过；`1` 表示存在测试失败或超时；`2` 表示评测未完成（至少有一项处于 `blocked` 状态）。
- 在尚未编写任何代码的初始状态下，所有实现类评测项都会失败，这是正常现象。

## Problem 1：数据并行 / Part A（35 分）

在数据并行（Data Parallelism）中，每张 GPU（即每个 rank）都持有一份完整的模型副本，并处理全局批次（global batch）的不同切分。反向传播结束后，各 rank 对梯度求平均，从而保证每个模型副本执行完全相同的优化器更新——效果等价于单张 GPU 处理整个全局批次。

所有进程间通信均通过 `torch.distributed` 完成，进程组（process group）由评测框架预先创建并初始化。

### Problem 1.1：划分数据集（7 分）

在 `assignment/data_parallel.py` 中实现 `partition_indices`：

```python
def partition_indices(size, world_size, seed=1234):
    ...
```

实现要求：

- 返回一个长度为 `world_size` 的列表，其中每个元素是一个列表（按 rank 顺序排列），所有子列表合在一起必须不重不漏地包含 `range(size)` 中的每一个索引（彼此互不相交）。
- 使用**局部**随机数生成器 `random.Random(seed)` 打乱索引。切勿调用 `random.seed` 或 `random.shuffle`，以免污染全局随机状态。
- 保证划分均衡：rank `r` 分得 `size // world_size` 个索引；若 `r < size % world_size`，则额外多分得 1 个索引。当样本总数小于 `world_size` 时，允许部分 rank 的划分为空列表。
- 相同 `seed` 必须产生完全相同的划分；不同 `seed` 应产生不同的划分——评测器会使用 `size=100`、`world_size=3` 以及种子 `19` 和 `20` 对此进行检验。
- 当 `size` 为负数或 `world_size < 1` 时，抛出 `ValueError`。

> **提示**：使用类似 `int(len * 0.5)` 的浮点比例切片可能会静默丢弃余数样本。请直接使用整除与取模运算计算每个分区的大小。

### Problem 1.2：平均梯度（7 分）

实现 `average_gradients`：

```python
def average_gradients(model):
    ...
```

实现要求：

- 遍历模型参数，将每个参数的梯度**原地**（in-place）替换为所有 rank 上的梯度均值。
- 必须通过 `dist.all_reduce(...)`（或 `torch.distributed.all_reduce(...)`）调用 `all_reduce`。评测器会统计该调用次数，无法检测到经由 `from torch.distributed import all_reduce` 发起的调用。
- 使用 `dist.ReduceOp.SUM` 求和后再除以 `world_size`。**不要使用** `ReduceOp.AVG`，因为 CPU 评测使用 `gloo` 后端，不支持该规约操作。
- 所有 rank 的梯度存在模式一致；未参与前向传播的参数在所有 rank 上均有 `grad=None`。请跳过这些参数，使其保持为 `None`。

评测方式：评测器将同一批次平均分给两个 rank，调用你的函数后，逐一比对每个参数的梯度是否与单进程处理完整批次得到的梯度一致。

### Problem 1.3：训练步（7 分）

实现 `train_step`：

```python
def train_step(model, optimizer, inputs, targets, loss_fn):
    ...
```

实现要求：

- 严格按以下顺序执行：
  1. 使用优化器清零梯度；
  2. 计算损失 `loss_fn(model(inputs), targets)`；
  3. 调用 `loss.backward()`；
  4. 调用你实现的 `average_gradients(model)`；
  5. 执行一次 `optimizer.step()`。
- 将当前 rank 的局部损失与计算图分离后，作为 Python `float` 返回（例如 `loss.item()`）。

评测说明：评测使用等大小的局部批次与均值归约（mean-reduced）的损失函数，因此简单的跨 rank 梯度均值严格等于串行全局批次梯度。本接口不要求处理不等 token 数量的加权平均，也不要求独立耗尽长度不等的数据分区；评测夹具保证所有 rank 执行相同的步数。评测器在两个 rank 上连续运行 3 步训练，并在每步结束后与单进程处理完整批次的参考结果比对参数。该评测项会使用评测器自带的正确 `average_gradients` 替代你的实现，因此 Problem 1.2 的错误不会连带扣除本题分数。

### Problem 1.4：双卡加速比（14 分）

在两张 V100 GPU 上，评测器以两种方式训练同一个残差 MLP 并对比耗时：基线为单张 GPU 处理包含 8,192 行样本的完整全局批次；并行版本使用你的 `train_step` 在两张 GPU 上各自处理一半样本（每卡 4,096 行）并平均梯度。要求至少达到 **1.40× 加速比**：

```bash
python grade.py --device cuda --section dp
```

工作负载与测量协议（Problem 1.4 与 Problem 2.3 通用）：

- **模型与数据规模**：使用 FP32 残差 MLP，包含 8 个宽度为 2048 的 Linear/GELU 模块，全局批次大小为 8,192 行，优化器为 SGD。这一较大规模工作负载与小型正确性夹具互补，使有效计算时间占主导，避免被调度开销淹没。
- **计时范围**：涵盖前向传播、损失计算、反向传播、梯度通信（Problem 1）以及优化器更新；不包含模型构建、输入生成与进程启动时间。
- **采样与统计**：两种版本先各执行 2 次预热更新（warmup updates），随后进行 5 组成对测量（每组包含 3 次更新），并交替安排哪一版本先运行。测量边界执行 CUDA 同步；数据并行取较慢 rank 的耗时。以 5 次「基线耗时 / 并行耗时」比值的**中位数**作为最终加速比判定依据。由于每次对比处理的样本行数相同，吞吐量比值等价于耗时加速比；评测报告会记录全部实测耗时、加速比以及吞吐量（rows/second）。
- **数值一致性与前置条件**：每组成对测量后都会将你的模型参数与单卡基线比对，因此跳过计算无法得分。获得性能分的前提是通过 Problem 1 的全部正确性评测项；性能不达标不会扣除已获得的正确性分数，也不影响 Problem 3。
- **硬件限定**：加速比阈值针对标准双 V100 环境标定；在 CPU 预览或其他型号 GPU 上，该评测项报告为 `blocked`。如果遇到集群节点不稳定或基础设施异常，请向课程组反馈，切勿自行修改基准测试脚本。

## Problem 2：流水线并行 / Part B（35 分）

在流水线并行（Pipeline Parallelism）中，模型被切分为部署在不同 GPU 上的连续**阶段**（stages），每个批次则被进一步划分为若干**微批次**（microbatches）。当 stage 1 处理微批次 0 时，stage 0 即可立即开始处理微批次 1，从而让多张 GPU 并行工作，避免彼此空等。

### Problem 2.1：时钟周期调度（5 分）

在 `assignment/pipeline.py` 中实现生成器函数 `clock_cycles`，按时钟节拍逐波（wave）生成对角线调度表：

```python
def clock_cycles(microbatches, stages):
    ...
```

例如，当有 3 个微批次与 3 个阶段时，调度如下：

```text
k  (i,j)  (i,j)  (i,j)
-  -----  -----  -----
0  (0,0)
1  (1,0)  (0,1)
2  (2,0)  (1,1)  (0,2)
3         (2,1)  (1,2)
4                (2,2)
```

其中 $k$（亦记作 $t$）表示时钟节拍，$i$ 表示微批次编号，$j$ 表示阶段编号。

> **索引顺序注意**：在课程示意图中，每一行对应一台设备，$F_{a,b}$ 表示阶段 $a$ 正在处理微批次 $b$；而在本作业的代码接口中，二元组的顺序恰好相反，写作 `(microbatch, stage)`。

实现要求：

- 每次 `yield` 返回一波调度，类型为 Python `list`，元素为 `(microbatch, stage)` 元组，例如 `[(1, 0), (0, 1)]`。
- 总共产生 `microbatches + stages - 1` 个非空波次。第 $k$ 波恰好包含满足 $0 \le i < \text{microbatches}$、$0 \le j < \text{stages}$ 且 $i + j = k$ 的全部 `(i, j)` 对，并按**阶段编号 $j$ 递增**排序。
- 当 `microbatches == 0` 时，不产生任何波次（0 波）。
- 当微批次数量为负数（`microbatches < 0`）或阶段数小于 1（`stages < 1`）时，抛出 `ValueError`（在生成器首次迭代时抛出即可）。

### Problem 2.2：流水线前向与反向传播（18 分）

实现 `Pipe.forward`：

```python
class Pipe(nn.Module):
    def forward(self, inputs):
        ...
```

评测框架在构造 `Pipe` 时已将各个阶段注册并放置到对应设备上（`self.stages[j]` 位于 `self.devices[j]`），且每个阶段配有一个专属工作线程（工作线程管理与异常传播机制由框架提供）。`Pipe` 必须支持任意数量的阶段：评测器会测试 1、2 和 3 个阶段的情形，且多个阶段可能共享同一张设备（例如在两张 GPU 上运行 3 个阶段时，设备列表为 `cuda:0`、`cuda:1`、`cuda:0`）。请始终读取 `self.devices[...]`，切勿硬编码设备名称。输入批次保证非空，数值测试夹具均采用确定性且与批次统计无关的网络层（不包含训练模式下的 BatchNorm 或 Dropout）。

实现前请先阅读 `assignment/runtime.py` 中的 `StageWorkers`，其核心接口如下：

- `self.workers.submit(stage, fn)`：将无参可调用对象 `fn()` 提交到指定 `stage` 的工作线程执行。
- `self.workers.receive(stage)`：阻塞等待该 `stage` 的执行结果，若工作线程中发生异常则将其重新抛出。

你的 `forward` 方法需要完成以下步骤：

1. 沿 batch 维度将 `inputs` 切分为大小为 `self.split_size` 的微批次。最后一个微批次可以更小；若 `split_size` 大于批次大小，则只产生一个微批次（与 `torch.split` 的默认行为一致）。
2. 调用 `clock_cycles(number_of_microbatches, number_of_stages)` 获取调度波次。
3. 对于每一个波次，先按该波次列出的顺序，为每个 `(microbatch, stage)` 对**恰好调用一次** `submit`（此时不要调用任何 `receive`）；随后再按相同顺序为该波次的每一对调用一次 `receive`。必须接收完当前波次的全部结果后，再提交下一波次的任何任务。每个提交的函数应当完成该 `(microbatch, stage)` 对的全部工作，包括必要的跨设备张量传输和该阶段的前向计算；不要额外提交独立的拷贝任务。
4. 将所有微批次的输出按原始样本顺序在**最后一个设备**（`self.devices[-1]`）上拼接并返回。

评测器会记录每一次 `submit` 和 `receive` 调用，并严格校验步骤 3 的调用顺序。本题由以下两项评测标准评分：

- **Forward**（前向传播，6 分）：检验 `submit`/`receive` 调用顺序、输出数值、输出张量所在设备、对同一 `Pipe` 实例重复调用、`torch.no_grad()` 上下文下不追踪梯度，以及错误处理。若某个 stage 抛出异常，`forward` 必须让原始异常直接向上传播（保持相同的异常类型与错误信息），切勿吞掉异常或将其重新包装为其他异常。
- **Backward**（反向传播，12 分）：检验输入张量梯度、全部参数梯度以及连续三次优化器更新后的参数，必须与不使用流水线、按顺序串行执行相同各阶段的结果一致。

这两项标准均使用评测器提供的正确调度表替代你的 `clock_cycles`，因此 Problem 2.1 的错误不会影响本题得分（但若 `Pipe.forward` 实现有误，自然也会导致反向传播测试无法通过）。

> **实现提示**：
> - **所有跨设备传输都必须放在提交给工作线程的回调函数内部执行**，而不能放在主调用线程中。两种策略均可：要么回调函数在执行阶段前将输入搬移到本 stage 所在设备，要么在返回前将输出搬移到下一 stage 所在设备。如果把搬移写在调用线程里，虽然结果仍然正确，但会使各阶段退化为串行执行——课程组在两张 V100 上的实测表明，主线程搬移仅能达到约 `1.06×` 加速比，低于性能门槛；而在提交的回调函数内完成搬移则可达到 `1.42–1.52×`。
> - 提交的函数会在另一线程中延迟执行。务必通过默认参数绑定循环变量，例如 `lambda m=module, x=batch: m(x)`；否则所有闭包都会引用循环最后一次迭代的变量值。
> - `torch.split` 返回的是元组（`tuple`），如需按索引原地写回微批次结果，请先将其转换为 `list`。
> - 跨设备移动张量时切勿调用 `.detach()`，必须保留 autograd 计算图，否则前面的阶段将无法接收到反向传播的梯度。

### Problem 2.3：流水线加速比（12 分）

在两张 V100 GPU 上，评测器将你实现的 `Pipe` 与普通的非流水线模型并行（将完整批次按顺序依次送过相同的两个阶段）对比训练耗时。两者使用相同的模型结构（8 个宽度为 2048 的 FP32 残差 MLP 模块，每卡放置 4 个模块）、相同的层放置方式以及相同的 8,192 行全局批次与 SGD 优化器；流水线版本使用 8 个大小为 1,024 行的微批次。要求至少达到 **1.10× 加速比**：

```bash
python grade.py --device cuda --section pipeline
```

测量协议与 Problem 1.4 完全一致（2 次预热更新、5 组各 3 步的交替成对测量、CUDA 边界同步、取中位数加速比，且每组比对模型参数），并且必须通过 Problem 2 的全部正确性评测项才能获得性能分。

## Problem 3：DeepSpeed ZeRO 与 LoRA / Part C（30 分）

标准数据并行会在每张 GPU 上完整复制模型参数、梯度以及优化器状态。**ZeRO**（Zero Redundancy Optimizer，零冗余优化器）通过将训练状态切分到各个数据并行 rank 上来消除这类显存冗余：

- **Stage 1**：切分优化器状态（optimizer states）。
- **Stage 2**：同时切分梯度（gradients）。
- **Stage 3**：同时切分模型参数（parameters）。

在本题中，你将配置并驱动一个来自 **DeepSpeed** 的真实 **ZeRO Stage 2** 训练引擎。

**LoRA**（Low-Rank Adaptation，低秩适配）通过冻结大模型的原始权重，仅为选定的线性层训练小型低秩增量矩阵来实现参数高效微调。对于原始权重为 $W_0$、偏置为 $b$ 的冻结线性层，适配后的层计算如下：

$$h = W_0 x + b + \frac{\alpha}{r} B A x$$

其中 $r$ 为秩（rank），矩阵 $A$ 的形状为 $(r, \text{in\_features})$，矩阵 $B$ 的形状为 $(\text{out\_features}, r)$，训练过程中仅更新 $A$ 与 $B$（即 `lora_A` 和 `lora_B`）。由于 $B$ 初始化为零矩阵，适配后的模型在训练开始前的输出与原模型完全一致。`assignment/runtime.py` 中已提供实现上述数学公式的 `LoRALinear` 模块；你的任务是将其正确注入模型、使用 ZeRO 引擎进行训练，并实现仅针对适配器权重的保存与加载。

### Problem 3.1：DeepSpeed 配置（6 分）

在 `assignment/finetune.py` 中实现 `build_config`：

```python
def build_config(world_size, micro_batch, accumulation, precision="fp32"):
    ...
```

返回一个包含以下字段的 DeepSpeed 配置字典：

| 键（Key） | 值（Value） |
| :--- | :--- |
| `train_micro_batch_size_per_gpu` | `micro_batch` |
| `gradient_accumulation_steps` | `accumulation` |
| `train_batch_size` | `world_size * micro_batch * accumulation` |
| `zero_optimization` | `{"stage": 2}`，不启用 CPU 或 NVMe 卸载（省略 offload 相关配置） |
| `zero_allow_untested_optimizer` | `True`，允许评测器将 `torch.optim.SGD` 与 ZeRO 配合使用 |
| `gradient_clipping` | `0`（关闭梯度裁剪），便于与参考实现进行精确数值比对 |
| `fp16` | 仅当 `precision == "fp16"` 时为 `{"enabled": True}`；否则省略该键或设为 `{"enabled": False}` |

其他要求：

- 不要启用 `bf16`，也不要添加 `optimizer` 或 `scheduler` 字段——评测器会自行将 SGD 优化器传入 DeepSpeed（运行时校验使用 FP32 以消除精度歧义）。
- 当 `world_size`、`micro_batch` 或 `accumulation` 小于 1，或 `precision` 不是 `"fp32"` 或 `"fp16"`（包括 `"bf16"`）时，抛出 `ValueError`。

本题包含两项评测标准：

- **Configuration**（静态配置检查，2 分）：针对多种批次规模与两种精度，直接校验返回的字典内容。
- **Live ZeRO-2 engine**（真实双卡 ZeRO-2 引擎，4 分，仅限 GPU）：评测器基于 `build_config(2, 2, 2, "fp32")` 启动真实的双进程 DeepSpeed 引擎，训练 3 步并与参考实现比对结果。

### Problem 3.2：注入 LoRA（6 分）

实现 `apply_lora`：

```python
def apply_lora(model, target_names, rank=2, alpha=4):
    ...
```

实现要求：

- 将名称精确匹配 `target_names` 的 `nn.Linear` 模块替换为 `LoRALinear(module, rank, alpha)`。模块名称采用 `model.named_modules()` 返回的点分路径格式，例如 `"0.2"` 或 `"encoder.proj"`。
- **在修改模型之前先校验所有目标参数**。若 `target_names` 为空列表、包含重复名称、存在模型中找不到的名称、目标模块不是 `nn.Linear`，或 `rank < 1`，必须抛出 `ValueError`。被拒绝的调用不得对模型产生任何副作用：不替换任何模块，也不改动任何参数的 `requires_grad` 标志。
- 冻结模型中**所有**原有参数（包括未被选作目标的层）。函数返回后，整个模型中 `requires_grad=True` 的参数必须且仅包含各目标层新增的 `lora_A` 与 `lora_B`。
- 不要将模型迁移到其他设备或改变其 `dtype`，并原地返回同一个模型对象。

### Problem 3.3：基于 ZeRO 训练单个微批次（12 分）

实现 `train_microbatch`：

```python
def train_microbatch(engine, inputs, targets, loss_fn):
    ...
```

实现要求：

- 计算 `loss = loss_fn(engine(inputs), targets)`，依次调用 `engine.backward(loss)` 与 `engine.step()`，并将当前局部损失作为 Python `float` 返回。评测器会在每个微批次上调用一次该函数。
- **梯度累积、梯度清零与损失缩放均由 DeepSpeed 引擎接管**。`engine.step()` 仅在每个累积窗口结束时真正更新权重并自动清零梯度，而 `engine.backward` 内部已按累积步数对损失做了缩放。因此：
  - 不要手动对 `loss` 做除法缩放；
  - 不要手动清零梯度——与 Problem 1.3 的 `train_step` 不同，切勿调用 `engine.zero_grad()`、`optimizer.zero_grad()` 或 `model.zero_grad()`，否则会丢弃当前累积窗口内前序微批次的梯度；
  - 不要直接调用 `loss.backward()` 或 `optimizer.step()`。

评测方式：评测器在两张 GPU 上运行训练，每个 rank 每次优化器更新累积 2 个微批次，共执行 3 次优化器更新。每次更新后均与单进程参考实现逐一比对全部模型权重：适配器权重必须严格匹配，且被冻结的基础权重不得发生任何变化。

### Problem 3.4：保存与加载适配器权重（6 分）

实现 `save_adapter` 与 `load_adapter`：

```python
def save_adapter(model, path):
    ...

def load_adapter(model, path):
    ...
```

实现要求：

- `path` 可以是 `str` 或 `pathlib.Path`，其父目录保证已经存在。
- `save_adapter` 使用 `torch.save` **仅保存**模型中的 `lora_A` 与 `lora_B` 参数，格式为扁平字典：键为 `model.named_parameters()` 中的参数名（例如 `"0.lora_A"`），值为对应张量的 **CPU 副本**。保存的文件必须支持 `torch.load(path, weights_only=True)` 读取。若模型中不包含任何适配器参数，抛出 `ValueError`。
- `load_adapter` 将上述张量恢复到已具备相同基础权重与相同适配器结构的模型中（适配器文件刻意不包含基础权重与优化器状态；这两个接口接收的是参数完整的常规模型，而非 ZeRO-3 分片模型）。文件中的键集合必须与模型现有的 `lora_A`/`lora_B` 参数名**完全一致**且形状匹配；若存在缺键、多余键或张量形状不匹配，均须抛出 `ValueError`。
- **在复制任何参数之前先完成全部条目的校验**，确保遇到不兼容文件时模型保持原样不受污染。加载时请将数值原地复制到现有参数张量中（例如在 `torch.no_grad()` 下执行 `param.copy_(value)`），不要替换参数对象本身，也不要改动任何基础权重。

保存、加载以及输出一致性的验证与你的 `apply_lora` 实现相互隔离，独立评分。

## 评分标准（Grading）

| 题目 | Grader ID | 评测标准 | GPU 要求 | 分值 |
| :--- | :--- | :--- | :--- | :---: |
| 1.1 | `partitions` | 数据划分：完整性、均衡性与随机种子确定性 | — | 7 |
| 1.2 | `gradients` | 平均梯度与单进程完整批次结果一致 | — | 7 |
| 1.3 | `updates` | 连续三次训练更新与单进程参考一致 | — | 7 |
| 1.4 | `dp_performance` | 数据并行训练加速比 $\ge 1.40\times$ | 双 V100 | 14 |
| **Problem 1 小计** | | | | **35** |
| 2.1 | `schedule` | 时钟周期对角线调度表 | — | 5 |
| 2.2 | `forward` | 前向传播：`submit`/`receive` 顺序、输出值、输出设备、`no_grad` 与异常传播 | — | 6 |
| 2.2 | `backward` | 反向传播：输入/参数梯度及三次优化器更新 | — | 12 |
| 2.3 | `pipeline_performance` | 流水线并行训练加速比 $\ge 1.10\times$ | 双 V100 | 12 |
| **Problem 2 小计** | | | | **35** |
| 3.1 | `config` | 静态批大小与精度配置字典 | — | 2 |
| 3.1 | `zero_runtime` | 基于 `build_config` 启动的真实双卡 ZeRO-2 引擎 | 双 GPU | 4 |
| 3.2 | `lora` | LoRA 目标选择、基础权重冻结、设备与 `dtype` 保持 | — | 6 |
| 3.3 | `zero_updates` | 真实梯度累积下的三次 ZeRO 优化器更新与参考一致 | 双 GPU | 12 |
| 3.4 | `adapter` | 仅适配器保存/加载及拒绝不兼容文件 | — | 6 |
| **Problem 3 小计** | | | | **30** |
| **总计** | | | | **100** |

其中 `Grader ID` 即 `grade.py` 为各项评测打印的标识符。评分细则如下：

- 课程组会在两张 V100 GPU 上运行完整评测（`python grade.py --device cuda`）重新执行所有评测项。此时 1.2、1.3、2.2、3.2 与 3.4 都会在 GPU 上运行，能够暴露 CPU 运行无法发现的设备相关缺陷（例如输出张量留在错误 GPU 上，或将适配器保存为 GPU 张量）。因此，在 CPU 上通过这些测试并不等同于确保拿分。
- 每项评测按表中粒度采用全有或全无（all-or-nothing）计分。
- 评测器尽可能通过自带夹具隔离各模块：单个函数的错误通常不会波及其他评测项。例如，调度表错误（2.1）不会扣除前向/反向传播分数（2.2），LoRA 目标注入错误（3.2）不会影响配置（3.1）或微批次训练（3.3）的得分；不过流水线前向实现有误自然会令其反向传播测试无法通过。
- Problem 1 或 Problem 2 的加速比性能分要求先通过同一部分的全部正确性评测，并通过基准的数值一致性与加速比检查；性能未达标不会扣除已获得的正确性分数，也不影响 Problem 3。
- 加速比阈值针对双 V100 环境标定；在其他型号 GPU 上，性能评测项将标记为 `blocked`。
- 课程官网说明与仓库 `README.md` 描述的是同一套需求；若二者存在细微差异，以 `tests/merged/` 与 `grading/` 中的评测代码为准，并欢迎向课程组反馈。

## 提交方式（Submission）

激活虚拟环境后（打包脚本会调用 `python3`），在仓库根目录运行：

```bash
bash scripts/create_submission_zip.sh
```

脚本会生成 `dist/hw56_submission_<timestamp>.zip` 并打印其路径。该压缩包仅包含 `assignment/` 目录下你需要编辑的三个 Python 文件。请将该 `.zip` 文件上传至 Canvas，切勿提交虚拟环境、模型权重检查点、日志文件、截图或整个代码仓库。
