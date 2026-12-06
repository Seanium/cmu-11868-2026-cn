<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">01 · 低精度数值与硬件加速</div>
    <p>从 IEEE 754 位布局拆解 FP32、BF16、FP16 与 INT8 的动态范围与精度权衡，并追踪 A100 128B 缓存行与 CUDA <code>__hfma2</code> 打包流水线。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">02 · 直接均匀量化与有效位宽</div>
    <p>推导对称 Absmax 与非对称 Zero-Point 量化/反量化映射、仿射矩阵乘交叉项代价及分组量化有效位宽模型，并结合交互模拟器估算 H100 推理吞吐。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">03 · 量化谱系与 AdaQuant</div>
    <p>梳理 QAT 与 PTQ 的工程分叉，推导逐层输出重构目标与 AdaQuant 连续偏置 $V$ 优化，量化分析 MobileNet-v2 精度修复效果。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">04 · ZeroQuant 与 LLM.int8()</div>
    <p>剖析面向大规模 Transformer 的逐层知识蒸馏、INT8 算子融合，以及 6.7B 涌现离群特征触发的向量级量化 + FP16 混合精度分解。</p>
  </div>
</div>

本讲聚焦大语言模型低比特量化的数学基础与第一代规模化后训练量化（PTQ）方法，依次建立底层数值表示、CUDA 半精度向量化执行、均匀线性量化、逐层重构校准（**AdaQuant**）、逐层知识蒸馏与融合内核（**ZeroQuant**），以及针对百亿级离群激活的混合精度矩阵乘（**LLM.int8()**）。前序 GPU 内存层次与线程束模型见 [Lecture 02 · GPU 编程基础](../lec02-gpu-programming/) 与 [Lecture 03 · GPU 硬件加速](../lec03-gpu-acceleration/)，分布式显存优化见 [Lecture 15 · ZeRO 分布式显存优化](../lec15-zero/)，后续二阶 Hessian 4-bit 量化（GPTQ / AWQ / SmoothQuant）见 [Lecture 17 · 模型量化进阶](../lec17-quantization2/)。

---

## 一、大模型显存瓶颈与计算机低精度数值表示

### 1. 大模型训练与推理的资源账本

大语言模型的参数规模使训练算力与推理显存同时逼近单机硬件极限。以两类代表性开源模型为例：

| 模型 | 参数规模与特征 | 训练算力消耗 | 推理显存需求 | 硬件部署含义 |
| :--- | :--- | :--- | :--- | :--- |
| **Llama-70B** | 70B 稠密模型 | **39.3M** H100-80GB GPU 小时 | **140 GB**（FP16/BF16 仅权重即占 $70 \times 2 = 140\text{ GB}$） | 单张 80 GB H100 无法容纳，未量化至少需要 2 卡张量并行 |
| **DeepSeek V3** | 671B MoE（课程幻灯片按 FP8 权重记作 671 GB） | **2.8M** H800 GPU 小时 | **> 400 GB**（含激活权重、KV Cache 与路由开销） | 即使低精度压缩后仍需多卡甚至多节点协同部署 |

**模型量化**（Model Quantization，综述参考 *A White Paper on Neural Network Quantization*, Nagel et al., 2021）的核心定义是：**使用更低的比特位宽存储模型参数（Weights）与层间输出（Activations）**。从系统第一性原理看，量化在推理端同时带来两项直接收益与一项核心代价：

1. **压缩显存占用 $\to$ 扩大批大小（Batch Size）**：权重显存减半或降至 $1/4$ 后，原本被权重挤占的 HBM 空间得以释放给 KV Cache，支持更高并发请求数；在单请求自回归 Decode 阶段（访存受限，算术强度 $I \approx 1\text{ FLOP/byte}$），读取权重所需的字节数成比例减少，直接按比例抬高 Token 生成速度。
2. **提升计算吞吐 $\to$ 单周期更多运算**：更窄的数据宽度允许在相同位宽的寄存器与 SIMD/Tensor Core 运算单元中打包更多元素，在单个时钟周期内并行执行更多乘加操作。
3. **核心代价 $\to$ 潜在精度下降**：离散化引入的舍入噪声与动态范围截断可能在深层网络中逐层放大，导致困惑度（PPL）上升或下游准确率坍塌。

---

### 2. 浮点数与定点数位布局：FP32、BF16、FP16 与 INT8

在 IEEE 754 标准中，任意正规浮点数（Normal Float）由 1 位符号位 $s \in \{0, 1\}$、$k$ 位无符号指数位 $E \in \{1, \dots, 2^k - 2\}$ 以及 $p$ 位小数尾数位 $M \in \{0, \dots, 2^p - 1\}$ 共同编码。课程幻灯片给出的简记形式为 $\pm 1.(\text{mantissa}) \times 2^{a - 2^{\text{exponent}-1}}$，其严格的 IEEE 754 标准展开如下：

<div class="formula-card">
<div class="box-label">IEEE 754 正规浮点数通用编码公式与动态特性推导</div>

设指数位宽为 $k$、尾数位宽为 $p$，指数偏置（Bias）定义为 $b = 2^{k-1} - 1$，则该格式表示的正规实数值为：
$$
x = (-1)^s \cdot \left(1 + \sum_{i=1}^{p} m_i 2^{-i}\right) \cdot 2^{E - b}, \qquad E \in [1, 2^k - 2]
$$

由此可直接推导出该格式的四个关键数值指标：
- **最大有限正规数（动态范围上限）**：取 $E_{\max} = 2^k - 2$ 且所有尾数位为 $1$，得
  $$x_{\max} = (2 - 2^{-p}) \cdot 2^{(2^k - 2) - (2^{k-1} - 1)} = (2 - 2^{-p}) \cdot 2^{2^{k-1} - 1}$$
- **最小正正规数**：取 $E_{\min} = 1$ 且尾数全 $0$，得 $x_{\min,\text{norm}} = 2^{1 - b} = 2^{2 - 2^{k-1}}$。
- **最小正非正规数（Subnormal，$E = 0$）**：取消隐藏前导 $1$，得 $x_{\min,\text{sub}} = 2^{-p} \cdot 2^{1 - b} = 2^{2 - 2^{k-1} - p}$。
- **机器精度（Machine Epsilon，$\varepsilon_{\text{mach}}$）**：即 $1.0$ 与下一个可表示浮点数之间的间距（相对分辨率），严格等于 $2^{-p}$。

</div>

将 FP32、BF16、FP16 与有符号整数 INT8 的比特布局并排对齐，可以直观看到 **BF16 与 FP32 拥有完全相同的 8 位指数域**：

```text
Bit:  31  30      23 22                                            0
FP32: [S][E E E E E E E E][M M M M M M M M M M M M M M M M M M M M M M M]   (1 + 8 + 23 = 32 bits)
      ├──┴────────────────┴──────────────────────────────────────────────┤
Bit:  15  14       7  6           0
BF16: [S][E E E E E E E E][M M M M M M M]                                   (1 + 8 + 7  = 16 bits, 半精度)
FP16: [S][E E E E E][M M M M M M M M M M]                                   (1 + 5 + 10 = 16 bits, 半精度)
      ├──┴─────────┴────────────────────┤
Bit:   7  6             0
INT8: [S][D D D D D D D]                                                    (二进制补码, 8 bits)
```

| 数据格式 | 位宽分布（S / E / M） | 严格 IEEE 754 动态范围（$\pm x_{\max}$） | 机器精度 $\varepsilon_{\text{mach}} = 2^{-p}$ | 最小正正规数 / 非正规数 | 典型用途 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **FP32** | 1 / 8 / 23 | $\pm 3.40 \times 10^{38}$ | $2^{-23} \approx 1.19 \times 10^{-7}$ | $1.18 \times 10^{-38}$ / $1.40 \times 10^{-45}$ | 优化器主权重、累加器 |
| **BF16** | 1 / 8 / 7 | $\pm 3.39 \times 10^{38}$（与 FP32 同量级） | $2^{-7} \approx 7.81 \times 10^{-3}$ | $1.18 \times 10^{-38}$ / $9.18 \times 10^{-41}$ | 大模型混合精度训练与推理首选 |
| **FP16** | 1 / 5 / 10 | $\pm 65504 \approx \pm 6.55 \times 10^{4}$ | $2^{-10} \approx 9.77 \times 10^{-4}$ | $6.10 \times 10^{-5}$ / $5.96 \times 10^{-8}$ | 推理、需 Loss Scaling 的训练 |
| **INT8** | 二进制补码 8 bit | $[-128, 127]$ | 步长恒为 $1$（整数） | 均匀网格，无指数缩放 | 权重量化、INT8 GEMM 推理 |

<div class="intuition-box">
<div class="box-label">工程洞察与幻灯片表格勘误注记</div>

1. **为何 BF16 更适合机器学习**（BF16 favors Dynamic Range over Precision）：神经网络对权重和激活的小幅噪声具有天然容忍度，却对**梯度/激活上溢与下溢**（Overflow $\to \text{NaN}$ / Underflow $\to 0$）极其敏感。FP16 上限仅为 $65504$，训练时极易溢出，必须维护动态 Loss Scaling；而 BF16 直接截取 FP32 的高 16 位（保留完整 8 位指数），动态范围达 $\pm 3.39 \times 10^{38}$，与 FP32 互转只需零开销的位截断或低位补零。
2. **Slide 6 引用图表勘误**：课程第 6 页引用的 DeepRec 对比表中，将 FP16 的动态范围误标为 `-8.59×10^9 ~ 8.59×10^9`（正确值为 $\pm 65504$，即 $(2 - 2^{-10})\times 2^{15}$），且其 "Precision" 列混用了不同口径（FP32 的 `7×10^-46` 接近最小非正规数，BF16 标为 `3.05×10^-5` 即 $2^{-15}$，FP16 标为 `2.98×10^-8` 即 $2^{-25}$）。工程计算请以上表严格按 IEEE 754 推导的数值为准。

</div>

---

### 3. 半精度硬件加速机理：128B 缓存行与 `HFMA2` 向量化执行

BF16 与 FP16 不仅将显存占用减半，还能直接在 GPU 微架构上实现**带宽与算力的双重翻倍**。以 NVIDIA **A100 / A6000**（Ampere 及更新架构起原生支持 BF16）为例，单条 `HFMA2`（Half-precision Fused Multiply-Add for 2 elements）指令在一个时钟周期内可并行完成两组半精度乘加运算，相对标量单元素指令实现 **$2\times$ 吞吐加速**：

```text
Global Memory (HBM)
   │   Warp (32 threads) 每线程加载 2 个 BF16/FP16 = 4 Bytes
   │   单次合并访存总量：32 threads × 4 Bytes = 128 Bytes = 恰好 1 条 A100 Cache Line
   ▼
L1 / L2 Cache Line (128 Bytes for A100)
   ├── 加载操作数 A: [a1, a2] ──▶ 32-bit Register A (打包存放 2 个 16-bit 元素)
   └── 加载操作数 B: [b1, b2] ──▶ 32-bit Register B (打包存放 2 个 16-bit 元素)
                                        │
                  单条 HFMA2 指令（1 个周期内并行执行两个通道）
                   ┌────────────────────┴────────────────────┐
                   ▼                                         ▼
           a1 * b1 + c1                              a2 * b2 + c2
                   └────────────────────┬────────────────────┘
                                        ▼
                       写回 32-bit Register C: [c1, c2]
```

上述硬件微架构对齐的数学巧合并非偶然：
- **缓存行零浪费**：一个 CUDA Warp 包含 32 个线程，每个线程读取一个 32-bit 打包向量（`__half2` 或 `__nv_bfloat162`，含 2 个 16-bit 元素），整个 Warp 单次发起的合并访存恰好为 $32 \times 4\text{ B} = 128\text{ B}$，完美填满 A100 单条 128 字节 Cache Line，一次内存事务即可为 Warp 搬运 **64 个参数**（FP32 模式下仅能搬运 32 个）。
- **寄存器零闲置**：GPU 寄存器文件以 32-bit 为基本槽位宽度。若单独存放一个 16-bit 半精度数会浪费一半寄存器位宽；将两个半精度数打包进单个 32-bit 寄存器后，算术逻辑单元可通过 SIMD 指令同步执行双通道运算。

CUDA 提供的半精度打包向量设备端（Device）核心原语如下（默认采用 IEEE 754 **向最近偶数舍入**，round-to-nearest-even，以消除系统性舍入偏置）：

```cpp
// 以 round-to-nearest-even 模式执行 half2 向量加法：[a.x + b.x, a.y + b.y]
__device__ __half2 __hadd2(const __half2 a, const __half2 b);

// 以 round-to-nearest-even 模式执行 half2 向量融合乘加：[a.x * b.x + c.x, a.y * b.y + c.y]
__device__ __half2 __hfma2(const __half2 a, const __half2 b, const __half2 c);
```

> 注：除 CUDA Core 上的 `__hfma2`（$2\times$ 加速）外，在矩阵乘法密集场景中，A100/H100 的 **Tensor Core** 针对 FP16/BF16 与 INT8 提供了更宽的硬件脉动阵列（如 A100 上 FP32 约 19.5 TFLOPS、BF16 Tensor Core 达 312 TFLOPS、INT8 Tensor Core 达 624 TOPS），这也是将 LLM 线性层映射到低精度 GEMM 的底层硬件动因。

---

## 二、直接均匀量化：Absmax、Zero-Point 与组量化代价

### 1. 直接量化的三类精度退化根源

最直观的量化策略称为**直接量化**（Direct Quantization）：直接将 FP32 参数映射到 INT8 或 INT4，并在低精度下执行全部计算。然而不加校准的直接量化往往导致严重掉点，其误差严格来源于三大机制：

1. **精度损失（Loss of Precision）**：离散网格间距增大，量化噪声在数十层 Transformer 的矩阵乘与非线性变换中逐层累积。
2. **量程失配（Range Mismatch）**：若截断阈值设得过窄，超出边界的张量元素会被硬性裁剪（Clipping），直接造成高幅值关键信息丢失；若为了迁就极少数极大离群值而拉宽量程，则会使绝大多数常规值挤占极少数整数刻度。
3. **量化舍入误差（Quantization / Rounding Error）**：连续实数向最近离散整数取整时不可避免地产生截断残差。

{% details 数学推导：均匀量化的舍入噪声方差与 6.02 dB/bit 法则（SQNR） %}

设一个均匀量化器将连续区间 $[-r, r]$ 均匀划分为 $2^b - 1$ 个间隔（$b$ 比特有符号整数），量化步长（Step Size）为：
$$
\Delta = \frac{2r}{2^b - 1} \approx \frac{r}{2^{b-1}}
$$
在无裁剪区域内，任何输入实数 $x$ 与其反量化值 $\hat{x}$ 之间的舍入误差 $e = \hat{x} - x$ 严格满足 $|e| \le \frac{\Delta}{2}$。在高分辨率假设下，误差 $e$ 近似服从区间 $[-\Delta/2, \Delta/2]$ 上的均匀分布，其均方误差（量化噪声功率）为：
$$
\mathbb{E}[e^2] = \frac{1}{\Delta}\int_{-\Delta/2}^{\Delta/2} e^2\,\mathrm{d}e = \frac{\Delta^2}{12}
$$
假设输入信号 $x$ 均匀分布于 $[-r, r]$，其信号功率为 $\mathbb{E}[x^2] = \frac{(2r)^2}{12} = \frac{r^2}{3}$。于是信号与量化噪声之比（SQNR）为：
$$
\text{SQNR}_{\text{dB}} = 10\log_{10}\!\left(\frac{\mathbb{E}[x^2]}{\mathbb{E}[e^2]}\right) = 10\log_{10}\!\left(\frac{(2^b - 1)^2}{1}\right) \approx 20\log_{10}(2^b) = 6.02\,b\text{ dB}
$$
**工程启示**：每减少 1 比特，量化噪声功率就会增大约 $4\times$（SQNR 下降 $6.02\text{ dB}$）。从 INT8（$\approx 48\text{ dB}$）降至 INT4（$\approx 24\text{ dB}$），单层舍入噪声方差直接暴涨 $(2^4)^2 = \mathbf{256\times}$！这正是朴素直接量化在 8-bit 尚可勉强运行、在 4-bit 迅速崩溃的数学根源。

{% enddetails %}

---

### 2. 对称量化（Absmax）与非对称仿射量化（Zero-Point）

针对有符号 8-bit 整数域 $[-128, 127]$，线性均匀量化分为**对称的 Absmax 量化**与**非对称的 Zero-Point 量化**两种基础方案：

<div class="formula-card">
<div class="box-label">Absmax 量化（对称映射） vs. Zero-Point 量化（非对称仿射映射）</div>

**方案 A：Absmax 量化（Symmetric Quantization）**  
将张量绝对值最大值 $\max|\mathbf{X}|$ 对称映射到 $\pm 127$（零点严格对齐 $0 \mapsto 0$，不使用 $-128$ 以保持正负对称）：
$$
\begin{aligned}
s &= \frac{127}{\max|\mathbf{X}|} \\
\mathbf{X}_{\text{quant}} &= \operatorname{round}\!\left(\frac{127}{\max|\mathbf{X}|}\cdot \mathbf{X}\right) \\
\mathbf{X}_{\text{dequant}} &= \frac{\max|\mathbf{X}|}{127}\cdot \mathbf{X}_{\text{quant}} = \frac{\mathbf{X}_{\text{quant}}}{s}
\end{aligned}
$$

**方案 B：Zero-Point 量化（Asymmetric / Affine Quantization）**  
将张量实际取值区间 $[\min(\mathbf{X}), \max(\mathbf{X})]$ 完整铺满整个 255 个间隔的 $[-128, 127]$ 整数域：
$$
\begin{aligned}
\text{scale} &= \frac{255}{\max(\mathbf{X}) - \min(\mathbf{X})} \\
\text{zeropoint} &= -\operatorname{round}\!\bigl(\text{scale}\cdot \min(\mathbf{X})\bigr) - 128 \\
\mathbf{X}_{\text{quant}} &= \operatorname{clip}\!\Bigl(\operatorname{round}\!\bigl(\text{scale}\cdot \mathbf{X} + \text{zeropoint}\bigr),\; -128,\; 127\Bigr) \\
\mathbf{X}_{\text{dequant}} &= \frac{\mathbf{X}_{\text{quant}} - \text{zeropoint}}{\text{scale}}
\end{aligned}
$$

</div>

#### 数值实例逐拍对照：输入 $\mathbf{X} = [-3.0,\; 0.1,\; 3.2]$

以课程第 10 页图示中的张量 $\mathbf{X} = [-3.0,\; 0.1,\; 3.2]$ 为例，追踪两种映射的精确中间状态：

1. **Absmax 对称量化**：
   - $\max|\mathbf{X}| = 3.2$，缩放因子 $s = \frac{127}{3.2} = 39.6875$。
   - 逐元素映射：
     - $x = 3.2 \mapsto \operatorname{round}(3.2 \times 39.6875) = 127$，反量化得 $3.2000$；
     - $x = 0.1 \mapsto \operatorname{round}(0.1 \times 39.6875) = \operatorname{round}(3.96875) = \mathbf{4}$，反量化得 $4 / 39.6875 \approx 0.1008$；
     - $x = -3.0 \mapsto \operatorname{round}(-3.0 \times 39.6875) = \operatorname{round}(-119.0625) = -119$（负半轴 $[-128, -120]$ 共 9 个刻度闲置；幻灯片示意图用外侧蓝线示意最大对称边界 $\pm 127$）。
2. **Zero-Point 非对称两阶段量化**：
   - 值域宽度 $x_{\text{range}} = 3.2 - (-3.0) = 6.2$，缩放因子 $\text{scale} = \frac{255}{6.2} \approx 41.1290$。
   - **第一阶段（仅缩放 $\text{scale}\cdot \mathbf{X}$）**：
     $$[-3.0,\; 0.1,\; 3.2] \xrightarrow{\times 41.1290} [-123.39,\; 4.11,\; 131.61] \approx [\mathbf{-123},\; \mathbf{4},\; \mathbf{132}]$$
     可见右端 $132$ 已超出 INT8 上界 $127$，而左端 $-123$ 距离下界 $-128$ 尚余 5 个刻度。
   - **第二阶段（零点平移 $+\text{zeropoint}$）**：
     $$\text{zeropoint} = -\operatorname{round}(41.1290 \times (-3.0)) - 128 = -(-123) - 128 = \mathbf{-5}$$
     所有缩放结果统一加 $-5$（左移 5 格），精准对齐 $[-128, 127]$ 全区间：
     $$[-123,\; 4,\; 132] + (-5) = [\mathbf{-128},\; \mathbf{-1},\; \mathbf{127}]$$
   - 反量化检验：$x = 0.1$ 对应 $\frac{-1 - (-5)}{41.1290} = \frac{4}{41.1290} \approx 0.0973$，而左端点 $-3.0$ 与右端点 $3.2$ 完整覆盖了全部 256 个可用整数状态。

{% details 深入推导：为什么 Zero-Point 量化在 GEMM 硬件执行时会带来额外交叉项开销？ %}

设线性层计算 $Y = W X$，权重与激活均采用非对称仿射量化（用步长 $\Delta = 1/\text{scale}$ 表示更紧凑）：
$$
W \approx \Delta_W (W_q - z_W), \qquad X \approx \Delta_X (X_q - z_X)
$$
代入矩阵乘法并展开四项：
$$
\begin{aligned}
Y = W X &\approx \Delta_W \Delta_X (W_q - z_W)(X_q - z_X) \\
&= \Delta_W \Delta_X \Bigl(\underbrace{W_q X_q}_{\text{核心 INT8 GEMM}} - \underbrace{z_W \sum_k X_{q,k}}_{\text{需运行时对 } X_q \text{ 求列和}} - \underbrace{z_X \sum_k W_{q,k}}_{\text{可离线预计算}} + \underbrace{K\, z_W z_X}_{\text{常数项}}\Bigr)
\end{aligned}
$$
**关键工程结论**：
- 第三项与第四项仅涉及权重 $W_q$ 与标量，可离线预计算或轻量融合；
- 但**第二项 $-z_W \sum_k X_{q,k}$ 依赖运行时动态输入的激活张量 $X_q$**，若 $z_W \neq 0$，推理内核必须在每次前向时额外扫描一遍输入矩阵求归约和！
- 因此，绝大多数 GPU 高性能推理引擎采用**对称权重量化 + 非对称激活量化**的混合设计（权重保持 $z_W = 0$ 如 Absmax，激活针对 ReLU/GeLU 等偏态分布可选非对称）：一旦 $z_W = 0$，动态交叉项瞬间消失，仅剩核心 INT8 GEMM 与离线预计算的偏置补偿项。

{% enddetails %}

---

### 3. PyTorch 完整参考实现与工程边界

课程第 11 页给出了 Absmax 与 Zero-Point 的标准 PyTorch 原型实现（配套实验见 [Direct Quantization Colab ↗](https://colab.research.google.com/drive/1DPr4mUQ92Cc-xf4GgAaB6dFcFnWIvqYi?usp=sharing)）：

```python
import torch

def absmax_quantize(X):
    # Calculate scale
    scale = 127 / torch.max(torch.abs(X))
    # Quantize
    X_quant = (scale * X).round()
    # Dequantize
    X_dequant = X_quant / scale
    return X_quant.to(torch.int8), X_dequant

def zeropoint_quantize(X):
    # Calculate value range (denominator)
    x_range = torch.max(X) - torch.min(X)
    x_range = 1 if x_range == 0 else x_range
    # Calculate scale
    scale = 255 / x_range
    # Shift by zero-point
    zeropoint = (-scale * torch.min(X) - 128).round()
    # Scale and round the inputs
    X_quant = torch.clip((X * scale + zeropoint).round(), -128, 127)
    # Dequantize
    X_dequant = (X_quant - zeropoint) / scale
    return X_quant.to(torch.int8), X_dequant
```

**生产级代码的三个工程边界检查点**：
1. **全零张量除零保护**：`zeropoint_quantize` 已用 `x_range = 1 if x_range == 0 else x_range` 防范常数张量除零；`absmax_quantize` 在生产代码中同样应加入 `torch.clamp(torch.max(torch.abs(X)), min=1e-8)` 防止全零权重块产生 `inf`/`NaN`。
2. **为何 `zeropoint_quantize` 必须显式调用 `torch.clip(..., -128, 127)`**：由于 `zeropoint` 经过了独立的 `.round()` 取整，可能带来最多 $\pm 0.5$ 的偏移，导致原本恰在极值点的元素在 `X * scale + zeropoint` 再次取整后落在 `-129` 或 `128`；若不先 `clip` 就直接 `.to(torch.int8)`，二进制补码回绕（Wrap-around）会把 `+128` 翻转为 `-128`，造成灾难性符号翻转！
3. **张量级（Per-Tensor）到分组级（Group-Wise）的粒度演化**：上述函数对整个张量 `X` 仅计算 1 个 `scale`。当张量内部存在离群值或通道间方差差异悬殊时，工程上会将权重划分为固定大小 $G$（如 $G = 128$ 或 $64$）的连续分组，每组独立存储一套量化参数。

---

### 4. 分组量化有效位宽与 H100 Decode 吞吐估算

采用分组大小为 $G$ 的 $b$-bit 非对称量化时，每 $G$ 个低比特权重需要额外存储 1 个 FP16 缩放因子（16 bits）与 1 个 $b$-bit 零点（$b$ bits），因此**单参数有效位宽**（Effective Bits per Parameter）为：

<div class="formula-card">
<div class="box-label">分组量化有效位宽与单流 Decode 带宽上限</div>

$$
b_{\text{eff}}(b, G) = \begin{cases} 16, & b = 16 \text{（FP16/BF16 无额外元数据）} \\[6pt] b + \dfrac{16 + b}{G}, & b < 16 \end{cases}
$$

对于参数量为 $P$（单位：Billion）的模型，其量化权重总显存与在 NVIDIA H100（HBM3 带宽 $\text{BW} = 3.35\text{ TB/s} = 3350\text{ GB/s}$）上的单请求（$B = 1$）Decode 理论吞吐上限为：
$$
M_{\text{weight}} = \frac{P \cdot b_{\text{eff}}}{8}\text{ GB}, \qquad \text{TPS}_{\max}(B=1) = \frac{3350\text{ GB/s}}{M_{\text{weight}}}
$$

</div>

例如，对于 $P = 70\text{B}$ 的 Llama-70B，当 $b = 4$、$G = 128$ 时，有效位宽 $b_{\text{eff}} = 4 + \frac{20}{128} = 4.15625\text{ bits/param}$，总权重显存从 FP16 的 **140.0 GB** 骤降至 **36.4 GB**（压缩比 $3.85\times$），不仅能轻松装入单张 80 GB H100 并留出 40+ GB 给 KV Cache，单流理论带宽极限也从 $23.9\text{ tok/s}$ 跃升至 **$92.1\text{ tok/s}$**。

下面使用交互式量化模拟器验证不同参数规模、位宽与分组粒度的显存-吞吐权衡：

<div class="interactive-widget"><div data-widget="llmsys-quant-sim"></div></div>

**动手观察建议**：
1. **单卡装机拐点**：保持模型规模 `70B`、分组大小 `128`，将位宽从 `16-bit` 依次拖动至 `8-bit`、`4-bit`、`2-bit`，观察权重显存何时跨过单张 80 GB H100 的容量红线（`8-bit` 为 71.3 GB 勉强装下但几乎无 KV Cache 余量，`4-bit` 降至 36.4 GB 实现单卡高并发服务）。
2. **元数据开销敏感度**：将位宽锁定在 `4-bit` 或 `2-bit`，把 Group Size 从 `256` 逐步缩小到 `32`，观察有效位宽 $b_{\text{eff}}$ 的抬升幅度（当 $b=2, G=32$ 时，元数据占比高达 $\frac{18/32}{2.5625} \approx 22\%$，显著侵蚀低比特红利）。
3. **千亿模型单流延迟壁垒**：将参数量调至 `120B`、`4-bit`、`G=128`，对比其显存需求（62.3 GB）与单流 H100 理论极限（53.7 tok/s），直观理解为何超大模型必须同时结合量化与高带宽/多卡切分。

---

## 三、模型量化方法谱系：QAT、PTQ 与规模化困境

直接按全局极值做一次最近邻舍入（Round-to-Nearest, RTN）在低比特下极易掉点。为在压缩率与模型精度之间寻找平衡，学术界与工业界发展出了清晰的量化方法谱系（对应课程第 14–16、20 页）：

```text
模型量化（Model Quantization）
├── 训练中量化（Quantization-Aware Training, QAT）
│     └── 在训练/微调前向插入伪量化算子（Fake Quantization）
│     └── [LLM 痛点] 重新训练或全量微调成本过高（百万级 GPU 小时），百亿级以上难以承受
│
└── 后训练量化（Post-Training Quantization, PTQ）── 无需重训练，仅需少量校准数据或零样本
      ├── 路线一：高精度重构派（逐层 / 逐连续块精细优化）
      │     ├── AdaQuant (Hubara et al., 2020/2021)
      │     ├── BRECQ (Li et al., 2021)
      │     ├── OBQ (Frantar et al., 2022)
      │     └── [LLM 痛点] 迭代优化或二阶求逆计算量过大，难以扩展到十亿/百亿参数规模
      │
      └── 路线二：大规模扩展派（面向十亿至千亿级 Transformer，侧重最近邻/轻量校准）
            ├── ZeroQuant (Yao et al., 2022)
            ├── LLM.int8() (Dettmers et al., 2022)
            └── [LLM 痛点] 在 8-bit 可近乎无损，但压到更低位宽（如 3-bit、4-bit）时精度显著下滑
                  └── 催生下一讲核心方法：GPTQ (Frantar et al., ICLR 2023) 等高精度低比特扩展算法
```

| 范式类别 | 代表方法 | 核心机制 | 显存/计算开销 | 面向 LLM 的主要局限 |
| :--- | :--- | :--- | :--- | :--- |
| **QAT（训练中量化）** | 伪量化微调 | 反向传播经 STE 适应量化噪声 | 极高（等同再训练或长周期微调） | 百亿级 LLM 重训成本不可接受 |
| **精细校准 PTQ** | AdaQuant、BRECQ、OBQ | 逐层或逐块最小化输出重构误差，调整量化步长与权重舍入 | 较高（需多轮梯度优化或逐行 Hessian 求逆） | 难以在可接受时间内扩展至十亿/百亿级参数 |
| **规模化 PTQ（8-bit 时代）** | ZeroQuant、LLM.int8() | 逐层蒸馏/算子融合，或离群特征混合精度分解 | 中低（支持 20B–175B 模型） | 压至 3-bit / 4-bit 权重时 RTN 舍入误差剧增，导致精度损失 |

---

## 四、逐层重构与自适应校准：Layer-Wise 与 AdaQuant

### 1. 逐层线性投影重构目标

既然端到端重新训练 LLM 的成本不可承受，PTQ 的核心替代方案是将全局网络损失解耦为**逐层线性投影的输出重构问题**（Layer-Wise Quantization）：对 Transformer 中每一层的线性权重矩阵 $W$（覆盖注意力机制的 $W_Q, W_K, W_V, W_O$ 与 FFN 的投影层）及一批校准输入激活 $X$，寻找量化权重 $\widehat{W}$ 使该层输出与全精度输出之间的 $L_2$ 距离最小：

<div class="formula-card">
<div class="box-label">逐层量化重构目标及其二阶 Hessian 等价形式</div>

$$
\widehat{W}^* = \arg\min_{\widehat{W}} \| W X - \widehat{W} X \|_2^2
$$

记权重扰动矩阵 $\delta W = \widehat{W} - W$，将矩阵 Frobenius 范数的平方展开（设 $H = X X^\top$ 为输入激活的二阶协方差/近似 Hessian 矩阵）：
$$
\| W X - \widehat{W} X \|_F^2 = \|\delta W \cdot X\|_F^2 = \operatorname{Tr}\!\bigl(\delta W\, X X^\top\, \delta W^\top\bigr) = \sum_{i} \delta w_i\, H\, \delta w_i^\top
$$

</div>

这个简洁的二次型揭示了两个决定后续整个量化领域演进的关键事实：
1. **输入加权效应**：各行权重 $\delta w_i$ 相互解耦，但同一行内不同列权重的误差通过 $H = X X^\top$ 强烈耦合——输入激活幅值更大的列（$H_{jj}$ 极大），其权重量化误差会被平方级放大！单纯最小化 $\|W - \widehat{W}\|_F^2$（即朴素最近邻舍入）相当于错误地假设 $H = I$，无视了输入分布的各向异性。
2. **固有局限**：纯逐层独立优化在每一层仍会残留微小误差 $\epsilon_l$，当网络深达 32–80 层时，这些残差仍可能沿残差流发生**跨层误差累积**（Error Accumulation）。

---

### 2. AdaQuant：连续偏置 $V$ 与量化步长联合优化

**AdaQuant**（Hubara et al., *Improving Post Training Neural Quantization: Layer-wise Calibration and Integer Programming*, 2020/2021）打破了「权重只能向最近整数刻度舍入」的僵硬约束。它在每一层同时优化三个变量——权重步长 $\Delta_w$、激活步长 $\Delta_x$，以及一个叠加在原始权重上的**连续偏置矩阵 $V$**：

<div class="formula-card">
<div class="box-label">AdaQuant 逐层联合校准目标</div>

$$
\bigl(\widehat{\Delta}_w,\; \widehat{\Delta}_x,\; \widehat{V}\bigr) = \arg\min_{\Delta_w,\, \Delta_x,\, V} \Bigl\| W X - Q_{\Delta_w}(W + V) \cdot Q_{\Delta_x}(X) \Bigr\|_2^2
$$

- $Q_{\Delta_w}(W + V)$：先将连续变量 $V$ 加到原始全精度权重 $W$ 上，再以步长 $\Delta_w$ 执行离散量化；
- $Q_{\Delta_x}(X)$：对层输入激活 $X$ 以步长 $\Delta_x$ 执行量化；
- 量化步长 $\Delta_w$ 与 $\Delta_x$ 既可通过校准集统计分布预先设定，也可与 $V$ 联合进行梯度学习。

</div>

**为何引入连续变量 $V$ 至关重要？** 传统舍入 $Q_\Delta(w)$ 将每个权重机械锁定在最近的网格点，无法利用同一行其他权重之间的误差抵消机会（即上文 $\delta w_i H \delta w_i^\top$ 中的非对角交叉项）。允许添加连续修正项 $V$ 后，某些原本略低于中点的权重可以向上跨越舍入边界、抵消高敏感度通道的截断误差，且这一优化**不改变最终部署时的整数格式**——校准结束后只需保存离散整数结果 $Q_{\widehat{\Delta}_w}(W + \widehat{V})$ 即可，推理期零额外计算开销。

{% details 数学推导：AdaQuant 如何通过直通估计器（STE）对不可微的取整函数求导？ %}

设均匀量化算子写为 $Q_\Delta(u) = \Delta \cdot \operatorname{clip}\!\bigl(\operatorname{round}(u / \Delta),\, q_{\min},\, q_{\max}\bigr)$。由于 $\operatorname{round}(\cdot)$ 的真实导数几乎处处为 $0$（在半整数点无定义），无法直接执行梯度下降。AdaQuant 在反向传播中采用**直通估计器**（Straight-Through Estimator, STE），令截断区间内的取整导数近似为 $1$：
$$
\frac{\partial \operatorname{round}(z)}{\partial z} \approx 1 \implies \frac{\partial Q_\Delta(u)}{\partial u} \approx \mathbf{1}\!\left[q_{\min} \le \frac{u}{\Delta} \le q_{\max}\right]
$$
记逐层残差矩阵 $R = Q_{\Delta_w}(W + V)\cdot Q_{\Delta_x}(X) - W X$，由链式法则立得连续偏置 $V$ 的梯度：
$$
\frac{\partial \mathcal{L}}{\partial V} = 2\Bigl(R \cdot Q_{\Delta_x}(X)^\top\Bigr) \odot \mathbf{1}\!\left[q_{\min} \le \frac{W + V}{\Delta_w} \le q_{\max}\right]
$$
对步长 $\Delta_w$ 求导时，令 $z = (W + V)/\Delta_w$、$\bar{z} = \operatorname{clip}(\operatorname{round}(z), q_{\min}, q_{\max})$，由乘积法则并应用 STE（$\partial \bar{z}/\partial z \approx \mathbf{1}_{\text{in}}$）：
$$
\frac{\partial Q_{\Delta_w}(W+V)}{\partial \Delta_w} = \bar{z} + \Delta_w \cdot \mathbf{1}_{\text{in}} \cdot \left(-\frac{W+V}{\Delta_w^2}\right) = \begin{cases} \bar{z} - z, & q_{\min} \le z \le q_{\max} \\ q_{\min} \text{ 或 } q_{\max}, & \text{超出截断边界} \end{cases}
$$
可见：在区间内部，步长梯度由舍入残差 $(\bar{z} - z)$ 驱动；在截断区外部，梯度驱动 $\Delta_w$ 扩张以挽回裁剪损失——由此自动在**舍入噪声**与**裁剪失真**之间寻得最优平衡点。

{% enddetails %}

---

### 3. 量化精度实证：MobileNet-v2 基准对比

对于结构紧凑、深度可分离卷积通道方差极大的 MobileNet-v2（低比特量化极难保持精度的经典试金石），直接量化与 AdaQuant 的对比数据充分说明了逐层校准的威力（课程第 19 页）：

| 模型配置（MobileNet-v2） | 模型体积（Model Size） | Top-1 准确率（Prec@1） | Top-5 准确率（Prec@5） | 相对全精度变化 |
| :--- | :---: | :---: | :---: | :--- |
| **Float Model（FP32 基线）** | 8.4 MB | 65.4% | 85.7% | 基准（$1.0\times$ 体积） |
| **Direct Quantized Model（直接量化）** | 2.3 MB | **1.7%** | **5.6%** | 体积压缩 $3.65\times$，但准确率彻底崩塌（$-63.7\%$） |
| **Quantized Model with AdaQuant** | 2.4 MB | **52.3%** | **75.7%** | 体积压缩 $3.50\times$，Prec@1 暴力拉回 **+50.6 个百分点** |

<div class="intuition-box">
<div class="box-label">为什么 AdaQuant 难以直接照搬到百亿级大语言模型？</div>

尽管 AdaQuant 在百万级参数的视觉网络上效果显著，但它需要在每一层对参数矩阵 $V$ 执行大量小批量 SGD 迭代（通常数百至上千步）。当参数量跃升至 70B 甚至 175B（如 GPT-3 / Llama-70B）时，逐层反向传播的显存占用与校准耗时将急剧膨胀至数天乃至不可行。因此，LLM 量化必须探索**更轻量、且直击 Transformer 结构特征**的规模化路径——这引出了 **ZeroQuant** 与 **LLM.int8()**。

</div>

---

## 五、面向十亿至千亿级 Transformer 的 PTQ：ZeroQuant

**ZeroQuant**（Yao et al., *ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers*, NeurIPS 2022）面向大规模 Transformer 模型，从**算法校准**与**系统算子**两个层面协同突破，并深度集成进 **DeepSpeed** 推理框架。

### 1. 逐层知识蒸馏（Layer-by-Layer Knowledge Distillation, LKD）

传统知识蒸馏（KD）必须同时将整个全精度教师模型（Teacher）与量化学生模型（Student）加载进显存并做端到端反向传播——对百亿级模型而言，仅加载两份完整模型就会直接触发 OOM。ZeroQuant 提出**逐层知识蒸馏（LKD）**：以原始全精度模型为 Teacher，以量化模型为 Student，逐层对齐单层输出，**任意时刻仅需在 GPU 上为当前第 $k$ 层维护梯度与优化状态**：

<div class="formula-card">
<div class="box-label">ZeroQuant 逐层知识蒸馏目标函数</div>

设全精度网络由 $L_1, L_2, \dots, L_N$ 顺次复合而成，$\widehat{L}_k$ 表示第 $k$ 层的量化学生模块，则第 $k$ 层的蒸馏损失定义为：
$$
\mathcal{L}_{\text{LKD}, k} = \Bigl\| L_k \cdot L_{k-1} \cdot L_{k-2} \cdots L_1(X) \;-\; \widehat{L}_k \cdot L_{k-1} \cdot L_{k-2} \cdots L_1(X) \Bigr\|_2^2
$$

</div>

其逐层闭环数据流如下（对应课程第 21 页）：

```text
           来自前序全精度层的隐藏状态 h_{k-1} = L_{k-1} ∘ ... ∘ L_1(X)
                         ┌──────────┴──────────┐
                         ▼                     ▼
                [ Teacher Layer L_k ]   [ Student Layer L̂_k ]
                  (冻结全精度权重)         (待校准低精度层)
                         │                     │
                         └──────────┬──────────┘
                                    ▼
                        ( Distillation Loss L_{LKD,k} )
                                    │
                                    ▼
                       反向更新第 k 层量化学生参数与方案
```

**LKD 的关键系统优势**：
- **显存复杂度降维**：不再需要同时驻留整套 Teacher + Student 激活图与优化器状态；前序层 $L_1 \dots L_{k-1}$ 仅做无梯度推理以生成输入 $h_{k-1}$，反向传播只跨越单层 $\widehat{L}_k$（仅占整个模型 $1/N_{\text{layer}}$ 的参数与激活显存）。
- **无标签数据校准**：因为监督信号完全来自全精度教师层 $L_k(h_{k-1})$，LKD 无需原始训练集标注，甚至仅使用极少量无监督文本（或合成校准样本）即可完成逐层精度修复。
- **配合细粒度量化**：在原始论文中，ZeroQuant 还将权重按组（Group-wise）量化、激活按 Token 动态（Token-wise）量化，以缓解 Transformer 各 Token 间动态范围剧烈波动的问题。

---

### 2. 量化感知 Transformer 算子融合（Kernel Fusion）

量化压缩了权重体积，但如果直接在原有计算图上外挂独立的 `Quantize` 和 `Dequantize` 算子，反而会因为额外的 CUDA Kernel 启动开销与中间张量反复读写 HBM 导致**推理不快反慢**。ZeroQuant 设计了面向 INT8 的融合 Transformer 内核（课程第 22 页 Figure 2）：

```text
【普通非融合 INT8 GeMM：4 个独立 Kernel，多次读写全局 HBM】
  X ──▶ ( LN / GeLU ) ──[写/读 FP16]──▶ [ Quantize ] ──[写/读 INT8]──▶ [ GeMM ] ──[写/读 INT32]──▶ [ Dequantize ]

【ZeroQuant 融合 INT8 GeMM：2 个融合 Kernel，消除中间量化/反量化访存】
  X ──▶ ( LN / GeLU + Quantize ) ──────[仅传 INT8]──────▶ [ GeMM + Dequantize ]
```

**融合的访存收益分析**：
1. **前融合（`LN/GeLU + Quantize`）**：LayerNorm 或 GeLU 在片上共享内存/寄存器中刚刚算出每个 Token 的激活值，顺手在片上直接规约出该 Token 的最大绝对值与缩放因子，完成 INT8 量化后一次性写回 HBM——**省去一次完整的 FP16 中间激活写回与重读**。
2. **后融合（`GeMM + Dequantize`）**：INT8 矩阵乘在 Tensor Core 累加寄存器中生成 INT32 部分和后，直接在写回 HBM 的 Epilogue 阶段乘以反量化缩放因子并转为 FP16 输出——**彻底消除 INT32 中间结果落盘 HBM 的巨大带宽开销**（INT32 体积是 INT8 的 $4\times$、FP16 的 $2\times$）。

---

### 3. 扩展性评估与工程定位

课程第 22 页给出了 ZeroQuant 的实测规模与效率坐标：
- **模型规模验证**：可扩展验证至 **20B 参数量**（`GPT-NeoX_20B`），显著突破了此前 AdaQuant/BRECQ 局限于数千万至数亿参数的天花板。
- **校准计算耗时**：在 **1.3B** 模型规模下，LKD 校准耗时约 **3 小时**。
- **与后续二阶方法对比**：虽然 ZeroQuant 已能支持数十亿模型，但相比下一讲的 **GPTQ**（能在约 **4 小时**内完成 **$100\times$ 更大规模**的 175B 模型高精度 3/4-bit 量化），基于梯度蒸馏的 LKD 在超百亿规模下校准速度依然偏慢。
- **生态落地**：已原生集成至 **DeepSpeed** 推理引擎，可直接配合其量化算子部署。

---

## 六、涌现离群特征与混合精度分解：LLM.int8()

### 1. 6.7B 参数相变：涌现离群特征（Emergent Outlier Features）

当参数规模跨越数十亿门槛后，朴素的 8-bit 矩阵乘量化（`8-bit baseline`）会出现一种令人意外的**悬崖式精度崩塌**。Dettmers 等人在 **LLM.int8()**（*LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*, NeurIPS 2022）中首次系统揭示了这一相变现象（课程第 23 页 OPT 系列 125M–175B 基准曲线）：

| OPT 模型规模 | 16-bit 基线（平均零样本准确率） | 常规 8-bit 基线 | LLM.int8() | 物理现象解读 |
| :---: | :---: | :---: | :---: | :--- |
| **125M → 2.7B** | $\approx 0.45 \to 0.65$ | $\approx 0.45 \to 0.65$（紧贴 FP16） | $\approx 0.45 \to 0.65$ | 离群特征尚未全局涌现，朴素 INT8 几乎无损 |
| **6.7B（相变临界点）** | $\approx 0.69$ | **骤降至 $\approx 0.46$** | **$\approx 0.69$（无损）** | 系统性大离群激活在全网突发涌现 |
| **13B → 175B** | $\approx 0.70 \to 0.77$ | **跌至 $\approx 0.34 \to 0.32$（近随机）** | **$\approx 0.70 \to 0.77$（完全贴合 FP16）** | 未隔离离群值导致 99.9% 常规通道精度毁灭 |

论文对触发精度崩塌的**系统性离群特征**（Systematic Emergent Outliers）给出了精确的定量判据（课程第 24 页）：
- **幅值巨大**：激活值绝对值 **$\ge 6.0$**（在更大模型中甚至可达数十至上百）；
- **跨层贯通**：影响至少 **$\ge 25\%$** 的 Transformer 层；
- **跨 Token 持续出现**：影响至少 **$\ge 6\%$** 的序列位置维度（Sequence Dimensions）。

更关键的结构性发现是：**这些极端离群值并非随机散落于整个激活矩阵中，而是高度集中在极少数固定的特征维度（即激活矩阵 $X$ 的特定列）**，通常仅占全部隐藏维度的 **$\sim 0.1\%$**。一旦使用单一缩放因子对整行或整个张量做 INT8 量化，这 $0.1\%$ 的巨大离群值就会把量程强行拉大数十倍，导致其余 $99.9\%$ 的正常特征全部被压缩到 $0, \pm 1, \pm 2$ 等屈指可数的整数刻度中，信息彻底丢失。

---

### 2. 向量级量化与离群通道 16-bit 混合精度分解

基于上述结构特征，**LLM.int8()** 利用线性代数最基本的**分块矩阵乘法可加性**，将任意全连接层计算 $X_{\text{FP16}} W_{\text{FP16}}$ 拆解为两条并行通路：将约 $99.9\%$ 的常规特征送入 **8-bit 向量级量化（Vector-wise Quantization）**，仅将约 $0.1\%$ 含离群值的特征列及其对应权重行保留在 **FP16 精确计算**，最后相加合并：

<div class="formula-card">
<div class="box-label">LLM.int8() 混合精度分解与外积反量化公式</div>

设激活矩阵 $X \in \mathbb{R}^{s \times h}$、权重矩阵 $W \in \mathbb{R}^{h \times o}$。记含离群激活（存在元素 $|X_{ij}| \ge \alpha$，默认阈值 $\alpha = 6.0$）的特征列下标集合为 $\mathcal{O} \subset \{1, \dots, h\}$，其余常规列下标集合为 $\mathcal{R} = \{1, \dots, h\} \setminus \mathcal{O}$，则严格有恒等式：
$$
X W = \underbrace{X_{:,\mathcal{R}}\, W_{\mathcal{R},:}}_{\text{常规通路（~99.9%，INT8 向量级矩阵乘）}} \;+\; \underbrace{X_{:,\mathcal{O}}\, W_{\mathcal{O},:}}_{\text{离群通路（~0.1%，FP16 精确矩阵乘）}}
$$

**常规通路的 4 步向量级量化流程**：
1. **逐行/逐列提取归一化常数**：对 $X_{\text{reg}} = X_{:,\mathcal{R}}$ 的每一行 $i$ 计算绝对最大值 $c_{X,i} = \max_k |X_{\text{reg}, ik}|$，构成列向量 $c_X \in \mathbb{R}^{s \times 1}$；对 $W_{\text{reg}} = W_{\mathcal{R},:}$ 的每一列 $j$ 计算绝对最大值 $c_{W,j} = \max_k |W_{\text{reg}, kj}|$，构成行向量 $c_W \in \mathbb{R}^{1 \times o}$。
2. **向量级 INT8 量化**：
   $$X_{\text{I8}} = \operatorname{round}\!\left(X_{\text{F16}} \cdot \frac{127}{c_X}\right), \qquad W_{\text{I8}} = \operatorname{round}\!\left(W_{\text{F16}} \cdot \frac{127}{c_W}\right)$$
3. **INT8 矩阵乘（INT32 累加防溢出）**：
   $$\text{Out}_{\text{I32}} = X_{\text{I8}} W_{\text{I8}}$$
4. **外积反量化（Outer-Product Dequantization）**：
   $$\text{Out}_{\text{F16}}^{(\text{reg})} = \frac{\text{Out}_{\text{I32}} \odot \bigl(c_X \otimes c_W\bigr)}{127 \times 127}$$

**最终输出融合**：
$$
\text{Out}_{\text{FP16}} = \text{Out}_{\text{F16}}^{(\text{reg})} + X_{\text{F16}}^{(\text{out})}\, W_{\text{F16}}^{(\text{out})}
$$

</div>

**为何向量级缩放常数能完美提至矩阵乘之后通过外积 $c_X \otimes c_W$ 还原？** 考察输出矩阵的第 $(i, j)$ 个元素：
$$
\bigl(X_{\text{reg}} W_{\text{reg}}\bigr)_{ij} = \sum_{k \in \mathcal{R}} X_{ik} W_{kj} \approx \sum_{k \in \mathcal{R}} \left(\frac{c_{X,i}}{127} X_{\text{I8}, ik}\right)\left(\frac{c_{W,j}}{127} W_{\text{I8}, kj}\right) = \frac{c_{X,i}\, c_{W,j}}{127^2} \sum_{k \in \mathcal{R}} X_{\text{I8}, ik} W_{\text{I8}, kj}
$$
因为行常数 $c_{X,i}$ 仅依赖行标 $i$、列常数 $c_{W,j}$ 仅依赖列标 $j$，二者均与求和哑指标 $k$ 无关，可直接公因子提出到求和号之外，形成秩-1 外积矩阵 $(c_X \otimes c_W)_{ij} = c_{X,i} c_{W,j}$！这就是为何 LLM.int8() 能够为**每一个独立的内积**都提供专属的缩放粒度（同时沿 $X$ 的行和 $W$ 的列归一化），却依然只需调用一次标准的 INT8 GEMM 内核。

```text
                       ┌─────────────────── 8-bit 向量级量化通路（常规列）────────────────────┐
                       │ (1) 提取行常数 c_X 与列常数 c_W                                      │
  X_FP16, W_FP16 ──────┤ (2) X_I8 = round(X_F16 * 127/c_X),  W_I8 = round(W_F16 * 127/c_W)   ├───┐
  (检测 |X_ij| >= 6.0) │ (3) Out_I32 = X_I8 @ W_I8                                            │   │
                       │ (4) Out_F16_reg = Out_I32 * (c_X ⊗ c_W) / (127 * 127)                │   ▼
                       └──────────────────────────────────────────────────────────────────────┘  (+) ──▶ Out_FP16
                       ┌─────────────────── 16-bit 分解通路（离群列）─────────────────────────┐   ▲
                       │ (1) 提取离群特征列 X_out 与对应权重行 W_out（仅占 ~0.1% 维度）          ├───┘
                       │ (2) Out_F16_out = X_F16_out @ W_F16_out                              │
                       └──────────────────────────────────────────────────────────────────────┘
```

{% details 完整数值演练：逐步验证 Slide 24 矩阵实例（Exact FP16 vs LLM.int8() vs 朴素 INT8） %}

取课程第 24 页图中的原始输入矩阵 $X_{\text{FP16}} \in \mathbb{R}^{3 \times 5}$ 与权重矩阵 $W_{\text{FP16}} \in \mathbb{R}^{5 \times 2}$（下标 0 起）：
$$
X = \begin{bmatrix} 2 & \mathbf{45} & -1 & \mathbf{-17} & -1 \\ 0 & \mathbf{12} & 3 & \mathbf{-63} & 2 \\ -1 & \mathbf{37} & -1 & \mathbf{-83} & 0 \end{bmatrix}, \qquad
W = \begin{bmatrix} -1 & 0 \\ \mathbf{2} & \mathbf{0} \\ 0 & -2 \\ \mathbf{3} & \mathbf{-2} \\ -1 & 2 \end{bmatrix}
$$
其中列 1 与列 3 出现大幅离群值（$45, 12, 37, -17, -63, -83$，均 $\ge 6.0$）。

**第一步：精确 FP16 基准结果**
$$
XW = \begin{bmatrix}
2(-1)+45(2)+(-1)(0)+(-17)(3)+(-1)(-1) & 2(0)+45(0)+(-1)(-2)+(-17)(-2)+(-1)(2) \\
0(-1)+12(2)+3(0)+(-63)(3)+2(-1) & 0(0)+12(0)+3(-2)+(-63)(-2)+2(2) \\
(-1)(-1)+37(2)+(-1)(0)+(-83)(3)+0(-1) & (-1)(0)+37(0)+(-1)(-2)+(-83)(-2)+0(2)
\end{bmatrix}
= \begin{bmatrix} 38 & 34 \\ -167 & 124 \\ -174 & 168 \end{bmatrix}
$$

**第二步：LLM.int8() 常规通路（列 0, 2, 4）**
$$
X_{\text{reg}} = \begin{bmatrix} 2 & -1 & -1 \\ 0 & 3 & 2 \\ -1 & -1 & 0 \end{bmatrix}, \quad
W_{\text{reg}} = \begin{bmatrix} -1 & 0 \\ 0 & -2 \\ -1 & 2 \end{bmatrix}
$$
1. 提取常数：$c_X = [2,\; 3,\; 1]^\top$，$c_W = [1,\; 2]$，外积 $c_X \otimes c_W = \begin{bmatrix} 2 & 4 \\ 3 & 6 \\ 1 & 2 \end{bmatrix}$。
2. 量化取整（round-to-nearest-even）：
   $$X_{\text{I8}} = \begin{bmatrix} 127 & -64 & -64 \\ 0 & 127 & 85 \\ -127 & -127 & 0 \end{bmatrix}, \qquad W_{\text{I8}} = \begin{bmatrix} -127 & 0 \\ 0 & -127 \\ -127 & 127 \end{bmatrix}$$
3. INT32 矩阵乘：
   $$\text{Out}_{\text{I32}} = X_{\text{I8}} W_{\text{I8}} = \begin{bmatrix} -8001 & 0 \\ -10795 & -5334 \\ 16129 & 16129 \end{bmatrix}$$
4. 除以 $127^2 = 16129$ 并逐元素乘以 $c_X \otimes c_W$：
   $$\text{Out}_{\text{F16}}^{(\text{reg})} = \begin{bmatrix} -0.9921 & 0.0000 \\ -2.0079 & -1.9843 \\ 1.0000 & 2.0000 \end{bmatrix} \quad\text{（精确值 } \begin{bmatrix} -1 & 0 \\ -2 & -2 \\ 1 & 2 \end{bmatrix}\text{，最大绝对误差仅 } 0.0157\text{）}$$

**第三步：LLM.int8() 16-bit 离群通路（列 1, 3）与结果合并**
$$
\text{Out}_{\text{F16}}^{(\text{out})} = \begin{bmatrix} 45 & -17 \\ 12 & -63 \\ 37 & -83 \end{bmatrix} \begin{bmatrix} 2 & 0 \\ 3 & -2 \end{bmatrix} = \begin{bmatrix} 39 & 34 \\ -165 & 126 \\ -175 & 166 \end{bmatrix}
$$
合并两通路得：
$$
\text{Out}_{\text{FP16}} = \begin{bmatrix} 38.008 & 34.000 \\ -167.008 & 124.016 \\ -174.000 & 168.000 \end{bmatrix}
$$
对比精确值 $\begin{bmatrix} 38 & 34 \\ -167 & 124 \\ -174 & 168 \end{bmatrix}$，**相对误差低于 $0.02\%$**！

**反面对比（若不做离群分解，直接对 $X$ 做全局 Absmax 量化）**：$\max|X| = 83 \implies s_X = 127/83 \approx 1.530$。常规值 $-1$ 量化为 $\operatorname{round}(-1.53) = -2$（单元素误差高达 $100\%$），常规值 $2$ 量化为 $3$（误差 $50\%$），所有绝对值小于 $0.33$ 的微小特征则全部归零——这正是 6.7B 以上朴素 INT8 崩塌的微观机制。

{% enddetails %}

---

## 七、全讲核心总结、下节预告与工程自测

<div class="takeaway">

**Model Quantization I 核心速查卡**

1. **低精度数值表示与硬件提速**：
   - **BF16** 保留与 FP32 相同的 8 位指数（动态范围 $\pm 3.39 \times 10^{38}$），以尾数精度换取抗溢出稳定性，是深度学习首选半精度格式；**INT8** 提供 $[-128, 127]$ 均匀整数网格。
   - **A100/A6000 及更新 GPU** 通过 32-bit 寄存器打包 2 个 16-bit 元素，单 Warp 一次合并加载恰好命中 1 条 128B 缓存行，配合 CUDA `__hadd2` / `__hfma2` 单周期执行双路运算。
2. **直接均匀量化（Direct Quantization）**：
   - **Absmax（对称）**：按 $127 / \max|\mathbf{X}|$ 线性缩放，零点恒为 $0$，在 INT8 GEMM 中无动态零点交叉项开销；
   - **Zero-Point（非对称）**：计算缩放因子 $255/(\max-\min)$ 与零点偏移 $-\operatorname{round}(\text{scale}\cdot \min)-128$，充分利用 $[-128, 127]$ 全区间，须配合 `clip` 防止补码回绕。
3. **逐层校准与大规模 PTQ 演进**：
   - **AdaQuant**：在逐层输出重构中引入连续权重偏置 $V$ 与可学习步长 $(\Delta_w, \Delta_x)$，将 MobileNet-v2 直接量化 Prec@1 从 1.7% 救回至 52.3%，但迭代开销难以扩展到百亿 LLM；
   - **ZeroQuant**：通过逐层知识蒸馏（LKD）与 `LN/GeLU+Quantize` / `GeMM+Dequantize` 算子融合，验证至 20B（GPT-NeoX-20B）并集成入 DeepSpeed，但 1.3B 仍需约 3 小时校准；
   - **LLM.int8()**：针对 6.7B 以上涌现的系统性激活离群特征（幅值 $\ge 6.0$、覆盖 $\ge 25\%$ 层与 $\ge 6\%$ 序列维），将 $\sim 0.1\%$ 离群通道抽离至 FP16 精确计算、其余 $\sim 99.9\%$ 通道采用向量级 INT8 量化与外积反量化，在最高 175B 规模上几乎零损恢复 FP16 精度。

</div>

**下节预习文献（对应 [Lecture 17 · 模型量化进阶](../lec17-quantization2/)）**：
- Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh, *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (ICLR 2023) — 突破 8-bit 局限，在约 4 小时内完成 175B 级模型的 3-bit / 4-bit 高精度二阶量化。

---

{% details 自测题 1：为什么 BF16 与 FP32 之间互转几乎不需要复杂硬件电路，而将 FP32 转为 FP16 却必须进行指数重偏置（Re-biasing）与溢出/非正规化判断？ %}

比较三者的 IEEE 754 位布局：
- **FP32**：1 位符号 + **8 位指数（偏置 127）** + 23 位尾数；
- **BF16**：1 位符号 + **8 位指数（偏置 127）** + 7 位尾数；
- **FP16**：1 位符号 + **5 位指数（偏置 15）** + 10 位尾数。

由于 BF16 与 FP32 共享完全相同的 8 位指数域与偏置值 $127$，任何 FP32 数值（包括 $\pm\infty$、$\text{NaN}$、正规数与非正规数）转换为 BF16 只需截断（或向最近偶数舍入）低 16 位尾数即可，反向扩展为 FP32 则直接在低 16 位补零，指数域原封不动。

而 FP32 转换为 FP16 时，必须将指数减去 $127 - 15 = 112$：若原数值 $> 65504$ 则必须饱和为 $\pm\infty$；若原数值落入 $(2^{-24}, 2^{-14})$ 区间，则原本在 FP32 中是正规数的数值在 FP16 中必须转换为非正规数（右移尾数并丢弃隐含前导 1），硬件转换逻辑与数值异常风险均显著高于 BF16。

{% enddetails %}

{% details 自测题 2：在 Llama-70B 推理部署中，假设单张 H100 显存为 80 GB，系统需至少预留 30 GB 给 KV Cache 与前向激活缓冲区。若采用 Group Size $G = 128$ 的非对称分组权重量化，最高可以使用多少比特的权重位宽（在 2 / 4 / 6 / 8-bit 中选择）？此时的单卡 $B = 1$ 理论 Decode 吞吐极限是多少？ %}

单卡留给量化权重的显存预算为 $80 - 30 = 50\text{ GB}$。代入分组量化有效位宽公式 $b_{\text{eff}} = b + \frac{16 + b}{128}$ 与权重显存 $M = \frac{70 \cdot b_{\text{eff}}}{8}\text{ GB}$：

- **$b = 8$**：$b_{\text{eff}} = 8 + \frac{24}{128} = 8.1875\text{ bits} \implies M = 71.64\text{ GB} > 50\text{ GB}$（超预算）；
- **$b = 6$**：$b_{\text{eff}} = 6 + \frac{22}{128} = 6.1719\text{ bits} \implies M = 54.00\text{ GB} > 50\text{ GB}$（仍超 4 GB）；
- **$b = 4$**：$b_{\text{eff}} = 4 + \frac{20}{128} = 4.15625\text{ bits} \implies M = \mathbf{36.37\text{ GB}} \le 50\text{ GB}$（满足要求，且额外富余 $13.6\text{ GB}$）。

因此最高可选 **4-bit** 权重量化。在 H100（HBM3 带宽 $3350\text{ GB/s}$）上，$B = 1$ Decode 阶段受限于每生成一个 Token 完整读取一次权重矩阵，理论吞吐上限为：
$$
\text{TPS}_{\max} = \frac{3350\text{ GB/s}}{36.37\text{ GB}} \approx \mathbf{92.1\text{ tok/s}}
$$

{% enddetails %}

{% details 自测题 3：LLM.int8() 能在 175B 规模上以 8-bit 权重实现几乎无损的推理精度，为何在实际低延迟在线服务中，LLM.int8() 的端到端推理速度常常反而不如 FP16，最终促使社区转向 W4A16（GPTQ / AWQ）或 SmoothQuant？ %}

核心瓶颈在于 **LLM.int8() 的运行时动态离群检测与分支拆解开销**：
1. **额外访存与动态索引开销**：每次线性层前向都必须在运行时扫描输入激活张量 $X$，找出满足 $|X_{ij}| \ge 6.0$ 的动态离群列下标，将 $X$ 和 $W$ 分别切片拷贝/重组为常规子矩阵与离群子矩阵，再分别调用 INT8 GEMM、外积反量化内核与 FP16 GEMM，最后求和写回。
2. **小 Batch 场景下 Kernel Launch 占主导**：在自回归 Decode（$B$ 很小）阶段，计算量极小，单层原本只需 1 次高效 CuBLAS GEMM；LLM.int8() 将其拆成多条小规模内核与不规则内存收集（Gather），调度延迟与非连续访存开销很容易吃掉 8-bit 带来的带宽红利。
3. **演进方向**：为了兼得精度与真实硬件加速，后续工作（见 [Lecture 17](../lec17-quantization2/)）走向两条路线——**W4A16 仅权重量化**（如 GPTQ/AWQ，将权重压至 4-bit 大幅降低 HBM 读取，激活保持 FP16 从而彻底绕开激活离群值）；或 **SmoothQuant**，通过离线数学等价变换将激活离群通道的缩放因子平滑转移到权重侧，使全 INT8 W8A8 无需运行时分支即可稳定执行。

{% enddetails %}

{% details 自测题 4：为什么说逐层重构目标 $\min_{\widehat{W}} \|W X - \widehat{W} X\|_2^2$ 虽然优于直接最小化权重误差 $\min_{\widehat{W}} \|W - \widehat{W}\|_2^2$，但在深层网络中仍可能产生误差累积？如何缓解这一问题？ %}

1. **优于权重空间误差的原因**：将 $\|W X - \widehat{W} X\|_F^2$ 展开为 $\operatorname{Tr}\!\bigl((\widehat{W}-W) X X^\top (\widehat{W}-W)^T\bigr)$ 可见，逐层输出重构自动按输入激活的能量分布 $H = X X^\top$ 给权重误差加权——激活幅值大、方差高的输入通道被赋予更高惩罚权重，从而保护对层输出真正敏感的权重。
2. **为何仍会累积误差**：在朴素逐层独立量化中，第 $l$ 层以**全精度前序层的输出** $X_l$ 作为校准输入，但推理部署时第 $l$ 层实际接收到的是**已被前 $l-1$ 层量化污染过的激活** $\widehat{X}_l = X_l + \Delta X_l$。每层未消除的微小输出偏差会沿残差连接向后传播并与后续层的量化误差叠加放大。
3. **两类经典缓解手段**：
   - **顺序误差感知输入（Sequential Calibration）**：校准第 $l$ 层时，用前 $l-1$ 层**已量化网络**产生的实际激活 $\widehat{X}_l$ 作为学生层输入，而继续以全精度网络输出 $W_l X_l$ 作为回归目标（使第 $l$ 层的量化调整主动补偿前序累积偏差）；
   - **跨层块重构（Block-wise Reconstruction，如 BRECQ）**：不再以单个线性层为粒度，而是以整个残差块 / Transformer Block（包含非线性激活与残差支路）为优化单元联合校准。

{% enddetails %}
