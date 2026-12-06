## 一、课程导论与低精度数值表示

### Slide 01 · 大语言模型量化基础（课程封面）

![Slide 01：大语言模型量化基础课程封面](/assets/slides/lec16-quantization1/slide-01.jpg)

- **课程主题**：LLM Quantization -- Basic methods（大语言模型量化——基础方法）
- **主讲人**：Lei Li（李磊）
- **开课院系**：卡内基梅隆大学计算机科学学院语言技术研究所（Language Technologies Institute, School of Computer Science, Carnegie Mellon University）
- **课程系列**：LLM Systems（大语言模型系统）
- **致谢**（Ack）：Kath Choi、Aashiq Muhamed、Zhen Wu、Hongyi Jin、Wayne Wang

---

### Slide 02 · 本讲主题大纲

![Slide 02：本讲内容主题大纲](/assets/slides/lec16-quantization1/slide-02.jpg)

**今日主题**（Today's Topic）：

- **计算机中的低精度数值表示**（Low precision numbers in computer）
- **基础量化方法**（Basic Quantization Methods）

---

### Slide 03 · 大语言模型训练与推理的高昂成本

![Slide 03：Llama-70B 与 DeepSeek V3 的训练算力及推理显存开销](/assets/slides/lec16-quantization1/slide-03.jpg)

**大语言模型的训练与推理极其昂贵**（LLM Training and Inference are Costly!）。页面以两个代表性大模型为例展示算力与显存门槛：

- **Llama-70B**：
  - 训练耗时：39.3M H100-80GB GPU 小时（39.3M H100-80GB GPU hours to train）
  - 推理显存：需要 140GB GPU 显存（requires 140GB GPU memory for inference，对应 70B 参数在 FP16/BF16 下每参数占 2 字节）
- **Deepseek V3 (671GB)**（注：原幻灯片标注为 671GB，实际对应 671B 总参数量）：
  - 训练耗时：2.8M H800 GPU 小时（2.8M H800 GPU hours to train）
  - 推理显存：需要超过 400GB GPU 显存（requires > 400GB GPU memory for inference）

---

### Slide 04 · 模型量化核心概念与权衡

![Slide 04：模型量化的定义、收益与精度代价](/assets/slides/lec16-quantization1/slide-04.jpg)

**模型量化**（Model Quantization）：

- **核心做法**：使用低比特精度存储模型参数与各层输出（Use low-bit precision to store parameters and layer outputs）。
- **量化收益**（Quantization can）：
  - 降低显存占用 $\rightarrow$ 支持更大的批处理大小（reduce memory $\rightarrow$ larger batch size）。
  - 加速数值计算，在单个时钟周期内执行更多运算（speed up calculation, more operations in one cycle）。
- **主要缺点**（Cons）：可能降低模型精度（potentially reduce accuracy）。

**页脚参考文献**：*A White Paper on Neural Network Quantization* (Nagel et al., 2021)

---

### Slide 05 · 计算机中的低精度数值格式（FP32 / BF16 / FP16 / INT8）

![Slide 05：FP32、BF16、FP16 与 INT8 的比特布局及动态范围与精度对比](/assets/slides/lec16-quantization1/slide-05.jpg)

**精度格式**（Precision Formats）。页面顶部给出浮点数的数值表示公式（保留原幻灯片记法）：

$$\pm 1.(\text{mantissa}) \times 2^{\{a - 2^{\{\text{exponent}-1\}}\}}$$

（注：式中 $a$ 为指数位编码值；严格按 IEEE-754 规格化浮点数标准，指数偏置为 $2^{e-1}-1$，即实际指数为 $a - (2^{e-1}-1)$，其中 $e$ 为指数位宽。）

**各格式比特位布局图示**（符号位为蓝色，指数位为绿色，尾数位为红色）：

- **FP32**（32 位，位序 `31` 至 `0`）：1 位符号位 + 8 位指数位（8 bits exponent）+ 23 位尾数位（23 bits mantissa）。
- **BF16**（16 位半精度，位序 `15` 至 `0`）：1 位符号位 + 8 位指数位（8 bits exponent）+ 7 位尾数位（7 bits mantissa）。灰色底纹标注出 BF16 的前 16 位布局与 FP32 的高 16 位完全一致，截断低 16 位尾数即可转换。
- **FP16**（16 位半精度，位序 `15` 至 `0`）：1 位符号位 + 5 位指数位（5 bits exponent）+ 10 位尾数位（10 bits mantissa）。左侧花括号将 BF16 与 FP16 共同归类为**半精度**（half precision）。
- **INT8**（8 位有符号整数，位序 `7` 至 `0`，1 位符号位为蓝色、7 位数值位为灰色）：取值范围 `-128~127`，精度为整数（INT8 range: -128~127, Precision: integer）。

**动态范围与精度对比表**（按原图数据忠实列出）：

| 数据类型（Data Type） | 动态范围（Dynamic Range） | 精度（Precision） |
| :--- | :--- | :--- |
| **FP32** | $-3.4 \times 10^{38} \sim 3.4 \times 10^{38}$ | $7 \times 10^{-46}$ |
| **BF16** | $-3.4 \times 10^{38} \sim 3.4 \times 10^{38}$ | $3.05 \times 10^{-5}$ |
| **FP16** | $-8.59 \times 10^{9} \sim 8.59 \times 10^{9}$ | $2.98 \times 10^{-8}$ |

（注：图中红色椭圆高亮了 FP32 与 BF16 拥有相同的动态范围 $-3.4 \times 10^{38} \sim 3.4 \times 10^{38}$；另注，原引图表格中 FP16 的动态范围标注为 $-8.59 \times 10^{9} \sim 8.59 \times 10^{9}$，而标准 IEEE-754 FP16 最大规格化数实际约为 $\pm 6.55 \times 10^{4}$。）

- **红色结论标注**：BF16 相比精度更侧重动态范围（BF16 favors Dynamic Range than Precision.），这使得它在大模型训练中能有效避免梯度上溢与下溢。
- **图片来源**：[https://deeprec.readthedocs.io/en/latest/BFloat16.html](https://deeprec.readthedocs.io/en/latest/BFloat16.html)

---

### Slide 06 · 为什么 BF16/FP16 计算更快：HFMA2 硬件级并行机制

![Slide 06：基于 HFMA2 指令的双半精度打包并行乘加执行流程图](/assets/slides/lec16-quantization1/slide-06.jpg)

**BF16/FP16 计算更快**（BF16/FP16 Calculations are faster!）。

- **核心硬件指令**：**HFMA2**（Half-precision Fused Multiply-Add for 2 elements in one cycle），在单个时钟周期内对 2 个半精度元素执行融合乘加，实现 **2 倍加速**（2x speedup）。

**GPU 访存与寄存器并行执行流程图解**：

1. **全局显存到缓存行**（Global Memory $\rightarrow$ Cache Line）：在 A100 上单条缓存行（Cache Line）为 128 字节；一个线程束（warp，包含 32 个线程）中每个线程加载 2 个 BF16 元素（`32 × 2 × 2 bytes = 128 bytes`，恰好填满一条 128 字节缓存行）。
2. **双半精度打包进单 32 位寄存器**（Pack two bf16 into one 32-bits register）：
   - 将两个操作数 `[a1, a2]` 打包加载至 32 位寄存器 **Register A**；
   - 将两个操作数 `[b1, b2]` 打包加载至 32 位寄存器 **Register B**。
3. **并行计算并写回**（Then, compute in parallel, and write back to register C）：
   - 硬件单元在同一周期内并行执行两条乘加运算 `a1*b1 + c1` 与 `a2*b2 + c2`；
   - 将计算结果 `[c1, c2]` 打包写回 32 位寄存器 **Register C**。

- **硬件支持说明**：NVIDIA A100 / A6000 及更新架构的 GPU 原生支持 BF16（A100/A6000 or later GPUs support BF16）。

---

### Slide 07 · 半精度向量计算的 CUDA 编程接口

![Slide 07：CUDA 半精度双元素向量加法与融合乘加设备端 API](/assets/slides/lec16-quantization1/slide-07.jpg)

**半精度 CUDA API**（CUDA APIs for Half Precision）。页面列出 CUDA 提供的两个核心 `__half2` 向量化设备端内建函数：

1. **半精度双元素向量加法**：以向最近偶数舍入（round-to-nearest-even）模式执行 `half2` 向量加法（Performs half2 vector addition in round-to-nearest-even mode.）：

```cuda
__device__ __half2 __hadd2(const __half2 a, const __half2 b)
```

2. **半精度双元素向量融合乘加**：以向最近偶数舍入（round-to-nearest-even）模式执行 `half2` 向量融合乘加（Performs half2 vector fused multiply-add in round-to-nearest-even mode.）：

```cuda
__device__ __half2 __hfma2(const __half2 a, const __half2 b, const __half2 c)
```

---

## 二、直接量化方法与代码实现

### Slide 08 · 直接量化方法及其精度损失来源

![Slide 08：直接量化方法概述与三大精度退化原因](/assets/slides/lec16-quantization1/slide-08.jpg)

**直接量化方法**（Direct Quantization Approach）：

- **使用更低精度**（Using lower precision）：
  - 将模型参数从 FP32 转换为 INT8 或 INT4（converting parameters from FP32 to INT8 or INT4）。
  - 在更低精度下执行全部计算（perform all computation in lower precision；原片拼写为 `prevision`）。
- **导致模型精度下降的三大原因**（Reduce model accuracy）：
  - **精度损失**（Loss of Precision）$\rightarrow$ 逐层累积量化噪声（accumulate quantization noise）。
  - **数值范围不匹配**（Range mismatch）$\rightarrow$ 超出表示范围的数值被截断（clipped），造成信息丢失（values are clipped and lead to information loss）。
  - **量化误差**（Quantization error）$\rightarrow$ 离散化引入舍入误差（rounding errors）。

---

### Slide 09 · 数值量化公式与映射图示：Absmax 与 Zero-point 量化

![Slide 09：Absmax 对称量化与 Zero-point 非对称量化的公式及数值映射图解](/assets/slides/lec16-quantization1/slide-09.jpg)

**如何量化一个数值**（Quantize a number）。页面左右并列对比两种基础线性量化方案（目标格式为有符号 INT8）：

#### 1. 最大绝对值量化（Absmax quant / 对称量化）

将浮点张量 $\mathbf{X}$ 按绝对值最大值线性缩放至对称整数区间 $[-127, 127]$：

$$\mathbf{X}_{\text{quant}} = \text{round}\left(\frac{127}{\max |\mathbf{X}|} \cdot \mathbf{X}\right)$$

$$\mathbf{X}_{\text{dequant}} = \frac{\max |\mathbf{X}|}{127} \cdot \mathbf{X}_{\text{quant}}$$

- **左侧映射图解**：输入实数（Inputs）范围为 `-3.0` 至 `3.2`，其中绿色标注点为 `0.1`。经过单一缩放因子 $127 / 3.2 \approx 39.69$ 线性映射后，输出整数（Outputs）落在 `[-127, 127]` 区间内，且 `0.1` 被精确映射至 $\text{round}(39.69 \times 0.1) = 4$（图示中两端蓝色箭头示意浮点区间直接映射至对称整数边界 `-127` 与 `127`，绿色箭头标示 `0.1 -> 4`）。

#### 2. 零点量化（Zero-point quant / 非对称仿射量化）

根据张量的实际最小值与最大值确定缩放因子 $\text{scale}$ 与整数偏移量 $\text{zeropoint}$，充分利用有符号 INT8 的完整区间 $[-128, 127]$（共 255 个间隔）：

$$\text{scale} = \frac{255}{\max(\mathbf{X}) - \min(\mathbf{X})}$$

$$\text{zeropoint} = -\text{round}\big(\text{scale} \cdot \min(\mathbf{X})\big) - 128$$

$$\mathbf{X}_{\text{quant}} = \text{round}\big(\text{scale} \cdot \mathbf{X} + \text{zeropoint}\big)$$

$$\mathbf{X}_{\text{dequant}} = \frac{\mathbf{X}_{\text{quant}} - \text{zeropoint}}{\text{scale}}$$

- **右侧两阶段映射图解**：对同一组输入（Inputs）`[-3.0, 0.1, 3.2]`，跨度为 $3.2 - (-3.0) = 6.2$，缩放因子 $\text{scale} = 255 / 6.2 \approx 41.13$：
  1. **第一步缩放**（乘以 $\text{scale}$）：将 `[-3.0, 0.1, 3.2]` 映射至中间量 `[-123, 4, 132]`；此时最大端 `132` 超出 INT8 上限 `127`。
  2. **第二步零点平移**（加上 $\text{zeropoint} = -(-123) - 128 = -5$）：整体左移 5 个单位，将中间量 `[-123, 4, 132]` 平移至最终输出（Outputs）`[-128, -1, 127]`，使原区间精确铺满 $[-128, 127]$。

---

### Slide 10 · 量化与反量化的 PyTorch 代码实现

![Slide 10：absmax_quantize 与 zeropoint_quantize 的完整 PyTorch 实现代码](/assets/slides/lec16-quantization1/slide-10.jpg)

**`quant(.)` 的代码实现**（Code implementation for quant(.)）。原幻灯片完整给出了基于 PyTorch 的 `absmax_quantize` 与 `zeropoint_quantize` 两个函数，分别返回量化后的 `torch.int8` 张量以及反量化重建后的浮点张量：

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

（代码要点：`zeropoint_quantize` 中当 `x_range == 0` 时将分母保护设为 `1` 以避免除零错误，并在量化后通过 `torch.clip(..., -128, 127)` 防止舍入导致的数值越界。）

---

### Slide 11 · 直接量化实践 Colab 链接

![Slide 11：直接量化实验 Google Colab 笔记本链接](/assets/slides/lec16-quantization1/slide-11.jpg)

**直接量化 Colab 实验**（Direct Quantization Colab）：

- 课程演示笔记本链接：[https://colab.research.google.com/drive/1DPr4mUQ92Cc-xf4GgAaB6dFcFnWIvqYi?usp=sharing](https://colab.research.google.com/drive/1DPr4mUQ92Cc-xf4GgAaB6dFcFnWIvqYi?usp=sharing)

---

## 三、模型量化方法谱系与逐层校准（AdaQuant）

### Slide 12 · 章节过渡：基础量化方法

![Slide 12：课程进度指示页，进入基础量化方法章节](/assets/slides/lec16-quantization1/slide-12.jpg)

**今日主题**（Today's Topic）：

- 计算机中的低精度数值表示（Low precision numbers in computer）
- $\Rightarrow$ **基础量化方法**（Basic Quantization Methods，页面左侧红色箭头标示当前进入第二部分主题）

---

### Slide 13 · 模型量化方法分类（一）：训练期量化与训练后量化

![Slide 13：量化方法顶层分类树，指出训练期量化重训练成本高昂](/assets/slides/lec16-quantization1/slide-13.jpg)

**模型量化方法**（Model Quantization Approaches）。分类树首先将量化（Quantization）划分为两大范式：

- **训练期量化**（during training，即量化感知训练 QAT，图中以红框高亮）$\Rightarrow$ **需要昂贵的重新训练或微调**（expensive re-training / finetuning），对大语言模型而言成本难以承受。
- **训练后量化**（post training，即 PTQ）：在模型训练完成后直接压缩权重与激活。

---

### Slide 14 · 模型量化方法分类（二）：训练后量化的两条技术路线

![Slide 14：排除训练期量化后，训练后量化细分为保精度与扩展至大参数两条分支](/assets/slides/lec16-quantization1/slide-14.jpg)

**模型量化方法**（Model Quantization Approaches）。在排除了开销过高的 ~~训练期量化（during training）~~ 后，**训练后量化**（post training）进一步细分为两大分支：

1. **注重保持精度**（preserve accuracy）：
   - **AdaQuant** (Hubara et al., 2021)
   - **BRECQ** (Li et al., 2021)
   - **OBQ** (Frantar et al., 2022)
2. **注重扩展至大规模参数**（scale to large parameters）：
   - **ZeroQuant** (Yao et al., 2022)
   - **LLM.int8()** (Dettmers et al., 2022)

---

### Slide 15 · 模型量化方法分类（三）：保精度逐层方法的可扩展性瓶颈

![Slide 15：红框高亮保精度分支，指出逐层或连续层优化难以扩展至十亿级参数模型](/assets/slides/lec16-quantization1/slide-15.jpg)

**模型量化方法**（Model Quantization Approaches）。页面用红框高亮「保持精度」分支，揭示其核心机制与局限：

- **保精度分支机制**（preserve accuracy）：通过对单个层或连续若干层分别执行精细化量化校准来维持精度（by quantizing each individual / consecutive layers），代表工作包括 AdaQuant (Hubara et al., 2021)、BRECQ (Li et al., 2021) 与 OBQ (Frantar et al., 2022)。
- **核心瓶颈**（右上角灰色框标注）：**难以扩展到十亿级大规模参数**（hard to scale to large parameters (billions)）。
- 下方的「扩展至大规模参数」（scale to large parameters）分支则包含 ZeroQuant (Yao et al., 2022) 与 LLM.int8() (Dettmers et al., 2022)。

---

### Slide 16 · 基础方法：逐层量化（Layer-Wise Quantization）

![Slide 16：逐层线性投影量化的最小二乘优化目标与误差累积局限](/assets/slides/lec16-quantization1/slide-16.jpg)

**基础方法：逐层量化**（Basic Approach: Layer-Wise Quantization）：

- **优化思路**：寻找量化后的权重矩阵 $\widehat{W}$，使该线性层的输出重建误差最小化（Find the quantized matrix $\widehat{W}$ that minimizes the linear layer's output [error]）。
- **逐层线性投影量化目标**（Performs quantization layer-by-layer linear projection）：

$$\operatorname*{argmin}_{\widehat{W}} \| W X - \widehat{W} X \|_2^2$$

其中：
  - $W$：线性投影层的权重矩阵，例如前馈网络（FFN）和注意力机制（attention）中的线性层权重（linear projection weights, e.g. in FFN and attention）。
  - $X$：该层的输入激活（layer input）。
- **局限性**（Limitation）：逐层独立优化仍可能导致跨层的量化误差不断累积（could still lead to accumulation of quantization error）。

---

### Slide 17 · AdaQuant：引入连续补偿项的逐层校准优化

![Slide 17：AdaQuant 优化目标公式，引入连续偏移矩阵 V 并联合优化权重与激活量化步长](/assets/slides/lec16-quantization1/slide-17.jpg)

**AdaQuant**：

- **核心思想**：
  - 针对每一层，最小化量化后层输出与全精度层输出之间的误差（minimize the error between the quantized / full-precision layer outputs for each layer）。
  - 在原始权重 $W$ 上叠加一个连续优化变量 $V$ 后再进行量化（adding continuous $V$ to $W$ and quantize），从而允许权重在舍入到离散网格时具备超越简单就近取整的调节自由度。
- **优化公式**：

$$\left(\widehat{\Delta_w}, \widehat{\Delta_x}, \widehat{V}\right) = \operatorname*{argmin}_{\Delta_w, \Delta_x, V} \left\| W X - Q_{\Delta_w}(W + V) \cdot Q_{\Delta_x}(X) \right\|^2$$

  - 图中红框重点圈出待求解的连续调整量 $\widehat{V}$ 与 $V$；
  - 底部双箭头将 $Q_{\Delta_w}(W + V)$ 与 $Q_{\Delta_x}(X)$ 标注为**量化结果**（quantized results）；
  - 权重量化步长 $\Delta_w$ 与激活量化步长 $\Delta_x$ 既可以人工设定，也可以作为参数通过校准学习得到（the quantization step size $\Delta_w$ and $\Delta_x$ can be set or learned.）。

**页脚参考文献**：Hubara et al. *Improving Post Training Neural Quantization: Layer-wise Calibration and Integer Programming*. 2020.

---

### Slide 18 · 量化精度实测对比（MobileNet-v2）

![Slide 18：MobileNet-v2 在浮点模型、直接量化与 AdaQuant 下的体积及准确率对比表](/assets/slides/lec16-quantization1/slide-18.jpg)

**量化是否准确**（Is Quantization Accurate?）。下表展示 MobileNet-v2 在浮点原始模型、直接量化模型与基于 AdaQuant 校准后的量化模型上的体积和准确率对比：

| MobileNet-v2 指标 | 浮点模型（Float Model） | 直接量化模型（Direct Quantized Model） | AdaQuant 量化模型（Quantized Model with ADAQUANT） |
| :--- | :---: | :---: | :---: |
| **模型体积**（Model Size） | 8.4 MB | 2.3 MB | 2.4 MB |
| **Top-1 准确率**（P rec@1） | 65.4 % | 1.7 % | 52.3 % |
| **Top-5 准确率**（P rec@5） | 85.7 % | 5.6 % | 75.7 % |

数据清晰表明：直接量化虽将模型体积压缩至约四分之一（8.4 MB $\rightarrow$ 2.3 MB），但精度几乎完全崩塌（Top-1 跌至 1.7%）；引入 AdaQuant 逐层校准后，在几乎相同的压缩体积（2.4 MB）下，Top-1 准确率大幅恢复至 52.3%、Top-5 恢复至 75.7%。

---

## 四、面向大规模参数的训练后量化（ZeroQuant 与 LLM.int8()）

### Slide 19 · 为何量化大语言模型如此困难

![Slide 19：分类树高亮可扩展大参数分支，指出 3-4 bit 等更低比特量化时的精度损失难题](/assets/slides/lec16-quantization1/slide-19.jpg)

**为什么量化大语言模型很困难**（Why is Quantizing LLMs Difficult?）。页面回到量化方法分类树，并用红框将焦点转向右下角的**扩展至大规模参数**（scale to large parameters）分支：

- **实现方式**：通常通过将权重直接舍入到最近的量化等级来实现大参数量下的可扩展性（by rounding weights to the nearest quantization level），代表方法为 ZeroQuant (Yao et al., 2022) 与 LLM.int8() (Dettmers et al., 2022)。
- **核心难题**（左下角灰色框标注）：当进一步压低位宽（例如每参数 3 比特或 4 比特）时，这类面向大规模参数的轻量方法会出现明显的精度损失（accuracy loss when lower-bit precision, ex. 3, 4 bits per parameter）。这也引出了下一讲将介绍的 [GPTQ](../lec17-quantization2/) 等二阶误差补偿方法。

---

### Slide 20 · ZeroQuant（一）：逐层知识蒸馏（Layer-by-Layer KD）

![Slide 20：ZeroQuant 逐层知识蒸馏目标公式与师生层结构示意图](/assets/slides/lec16-quantization1/slide-20.jpg)

**ZeroQuant**（逐层知识蒸馏）：

- **核心方法**：采用**逐层知识蒸馏**（Layer-by-layer knowledge distillation，简称 LKD）：
  - 将原始全精度模型作为**教师模型**（Teacher）；
  - 将量化后的模型作为**学生模型**（student）。
- **第 $k$ 层蒸馏损失函数**：

$$\mathcal{L}_{LKD, k} = \left| L_k \cdot L_{k-1} \cdot L_{k-2} \cdot \cdots \cdot L_1(X) - \widehat{L}_k \cdot L_{k-1} \cdot L_{k-2} \cdot \cdots \cdot L_1(X) \right|^2$$

  其中 $L_1, \dots, L_k$ 为原始全精度模型的各层，$\widehat{L}_k$ 为第 $k$ 层的量化版本。两者共享前 $k-1$ 层的输出作为输入，仅最小化当前第 $k$ 层输出的均方误差，因此无需在显存中同时保留完整模型的反向计算图。

- **结构图解**：
  - 顶部的 `Layer L_{k-1}` 输出同时分流输入至左侧蓝色模块 `Teacher Layer L_k` 与右侧绿色模块 `Student Layer` $\widehat{L}_k$；
  - 两路输出汇入底部的橙色椭圆节点计算 `Distillation Loss`；
  - 左侧弯曲反馈箭头依据该蒸馏损失反向更新第 $k$ 层的量化方案与权重参数（Update quantization scheme for $L_k$）。

**页脚参考文献**：Yao et al. *ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers*. NeurIPS 2022.

---

### Slide 21 · ZeroQuant（二）：量化算子融合内核与可扩展性分析

![Slide 21：ZeroQuant 融合 INT8 GeMM 核函数对比图及 20B 规模可扩展性评估](/assets/slides/lec16-quantization1/slide-21.jpg)

**ZeroQuant**（系统核函数优化与工程特性）：

- **面向量化优化的 Transformer 算子融合内核**（Quantization-Optimized Transformer Kernels (fusion)）：
  - 图中引用论文 Figure 2（*The illustration of normal (left) and our fused (right) INT8 GeMM*）对比常规实现与融合内核的数据流：
    - **常规未融合流程（左侧）**：输入 `X` 依次经过独立执行的 `LN/GeLU` $\rightarrow$ `Quantize`（红虚线框）$\rightarrow$ `GeMM` $\rightarrow$ `Dequantize`（红虚线框）。独立的量化与反量化核函数会引入额外的显存读写与核函数启动开销。
    - **ZeroQuant 融合流程（右侧）**：绿色箭头指示将相邻算子合并为两个融合核函数——`LN/GeLU + Quantize`（绿虚线框）将归一化/激活与动态量化融合在片上完成，随后由 `GeMM + Dequante`（蓝虚线框，原图拼写为 `Dequante`，即 Dequantize）将整数矩阵乘与反量化融合输出，大幅削减 HBM 访存流量。
- **可扩展性验证**：已在最大 20B 参数量级的模型（$\text{GPT-NeoX}_{\text{20B}}$）上验证可扩展性（The scalability is verified up to 20B models）。
- **量化校准耗时**：在 1.3B 规模模型上的计算耗时约 3 小时（At 1.3B scale, computation time is ~3 hours）：
  - 但仍慢于 GPTQ——GPTQ 可在约 4 小时内完成规模大 100 倍的模型量化（but slower than GPTQ, x100 larger in ~4 hours）。
- **生态集成**：已集成于 DeepSpeed 框架中（integrated in Deepspeed）。

**页脚参考文献**：Yao et al. *ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers*. NeurIPS 2022.

---

### Slide 22 · LLM.int8()（一）：大规模激活离群值的涌现与 8-bit 精度崩塌

![Slide 22：LLM.int8() 与 8-bit/16-bit 基线随模型参数规模变化的零样本准确率曲线图](/assets/slides/lec16-quantization1/slide-22.jpg)

**LLM.int8() 方法**（问题发现与动机）：

- **基本目标**：使用 8-bit 量化加速 Transformer 中的矩阵乘法（Using 8-bit quantization for matrix multiplications）。
- **核心瓶颈——激活特征中的极端离群值**（extreme outliers in features / activation values）：
  - 极端离群值要求更宽的数值动态范围（need for wider numerical ranges）；
  - 如果不加区分地对所有参数和激活统一执行 8-bit 量化，会导致普通数值被过度压缩到极少数离散等级，从而引发严重的精度退化（Quantize all parameters without distinguishing them separately can result in accuracy degradation）。

**右侧实验曲线图解读**（横轴为模型参数量 `Parameters`，涵盖 `125M`、`350M`、`1.3B`、`2.7B`、`6.7B`、`13B`、`30B`、`66B`、`175B`；纵轴为平均零样本准确率 `Mean zeroshot accuracy`，范围 `0.3` 至 `~0.77`）：

- 图例包含三条曲线：`LLM.int8()`（蓝色）、`8-bit baseline`（橙色）、`16-bit baseline`（绿色）。
- 当模型规模在 `125M` 至 `2.7B` 之间时，三条曲线紧密重合，随规模上升从约 `0.45` 提升至约 `0.65`。
- 到达 `6.7B` 处的灰色竖直虚线时，出现**离群特征涌现现象**（emergence of outlier features）：
  - 常规 **8-bit baseline**（橙色曲线）断崖式下跌——在 `6.7B` 处骤降至约 `0.46`，到 `13B`–`30B` 跌至约 `0.33`，在 `66B`–`175B` 进一步退化至约 `0.31`–`0.32`（接近随机猜测）；
  - 与之形成鲜明对比，**LLM.int8()**（蓝色曲线）在直至 `175B` 的全尺度范围内几乎与 **16-bit baseline**（绿色曲线）完全重合，最终稳定达到约 `0.76` 的平均零样本准确率。

**页脚参考文献**：*LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. Dettmers et al. NeurIPS 2022.

---

### Slide 23 · LLM.int8()（二）：混合精度分解与向量级 8-bit 矩阵乘法

![Slide 23：LLM.int8() 混合精度分解与向量级 INT8 量化矩阵乘法完整计算图](/assets/slides/lec16-quantization1/slide-23.jpg)

**LLM.int8() 方法**（混合精度分解算法）：

- **核心策略**：将离群特征维度保留在更高精度（FP16）中计算，而将其余绝大部分常规特征量化为 8-bit 进行计算（Keep outliers in higher precision (FP16) while quantizing the rest (8bit)）。
- **离群特征的经验判定条件**（Outliers）：特征幅值大（$\ge 6.0$），且系统性地出现在 $\ge 25\%$ 的网络层以及 $\ge 6\%$ 的序列位置维度中（large magnitude (>= 6.0), affects >= 25% layers, and affects >= 6% sequence dimensions）。

**底部算法计算流程详图解析**：

输入为 FP16 激活矩阵 $X$（$3 \times 5$）与 FP16 权重矩阵 $W$（$5 \times 2$）。图例以浅蓝色标注**常规数值**（Regular values），以黄色标注**离群值**（Outliers）：
- $X$ 的第 2 列 `[45, 12, 37]` 与第 4 列 `[-17, -63, -83]` 属于离群特征列（黄色），其余 3 列为常规值（浅蓝色）；
- 对应地，抽取 $W$ 的第 2 行 `[2, 0]` 与第 4 行 `[3, -2]`（黄色）参与高精度支路，其余 3 行（浅蓝色）进入 8-bit 支路。

矩阵乘 $X W$ 被等价拆分为上下两条并行支路：

1. **上支路：8-bit 向量级量化**（8-bit Vector-wise Quantization，处理常规子矩阵）：
   - **(1) 提取向量级缩放常数 $C_w$ 与 $C_x$**（Find vector-wise constants: $C_w$ & $C_x$）：对常规激活子矩阵 $X_{\text{F16}}$（$3 \times 3$，元素为 `[[2, -1, -1], [0, 3, 2], [-1, -1, 0]]`）按**行**求最大绝对值得到 $C_x = [2, 3, 1]^T$；对常规权重子矩阵 $W_{\text{F16}}$（$3 \times 2$，元素为 `[[-1, 0], [0, -2], [-1, 2]]`）按**列**求最大绝对值得到 $C_w = [1, 2]$。
   - **(2) 量化**（Quantize）：

$$X_{\text{I8}} = X_{\text{F16}} \cdot \frac{127}{C_x}, \qquad W_{\text{I8}} = W_{\text{F16}} \cdot \frac{127}{C_w}$$

   - **(3) INT8 矩阵乘**（Int8 Matmul）：执行整数矩阵乘并以 INT32 累加防止溢出：

$$\text{Out}_{\text{I32}} = X_{\text{I8}} W_{\text{I8}}$$

   - **(4) 反量化**（Dequantize）：利用向量外积 $C_x \otimes C_w$ 恢复 FP16 尺度：

$$\text{Out}_{\text{F16}} = \frac{\text{Out}_{\text{I32}} \cdot (C_x \otimes C_w)}{127 \times 127}$$

2. **下支路：16-bit 离群分解计算**（16-bit Decomposition，处理占比极小的离群子矩阵）：
   - **(1) 分解离群维度**（Decompose outliers）：分离出 $X_{\text{F16}}$（$3 \times 2$，`[[45, -17], [12, -63], [37, -83]]`）与对应权重行 $W_{\text{F16}}$（$2 \times 2$，`[[2, 0], [3, -2]]`）。
   - **(2) FP16 矩阵乘**（FP16 Matmul）：直接以 FP16 计算 $\text{Out}_{\text{F16}} = X_{\text{F16}} W_{\text{F16}}$。

3. **结果汇总**：两条支路输出的 FP16 结果通过加法节点（`+`）逐元素相加，得到最终无损精度的输出矩阵 $\text{Out}_{\text{FP16}}$。

**页脚参考文献**：*LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. Dettmers et al. NeurIPS 2022.

---

## 五、全讲总结、预习阅读与随堂测验

### Slide 24 · 全讲总结

![Slide 24：本讲低精度格式、直接量化与逐层量化方法核心要点总结](/assets/slides/lec16-quantization1/slide-24.jpg)

**总结**（Summary）：

- **计算机中的低比特数值表示**（low-bit number representation in computer）：
  - **BF16**：16 位半精度浮点数，动态范围与 FP32 一致，更适合机器学习负载（16-bit half precision floating point numbers, better for ML）。
  - **INT8**：8 位有符号整数表示。
- **直接量化**（Direct quantization）：
  - **absmax**：依据最大绝对值进行对称线性缩放（linearly scale according to max abs value）。
  - **zero-point**：通过计算零点偏移与缩放因子实现非对称线性映射（finding zero-point and scale）。
- **逐层量化与训练后量化方法**（Layer-wise quantization approaches）：
  - **AdaQuant**
  - **基于知识蒸馏（KD）的方法**：ZeroQuant
  - **混合精度离群值分解**：`LLM.int8()`

---

### Slide 25 · 下一讲预习阅读材料

![Slide 25：下一讲 GPTQ 论文预习阅读清单](/assets/slides/lec16-quantization1/slide-25.jpg)

**下一讲阅读材料**（Reading for Next，对应 [Lecture 17：模型量化进阶（GPTQ）](../lec17-quantization2/)）：

- *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. Frantar et al. ICLR 2023.

---

### Slide 26 · 随堂测验（Quiz）

![Slide 26：随堂测验过渡页](/assets/slides/lec16-quantization1/slide-26.jpg)

**随堂测验**（Quiz）：本页为课堂随堂测验环节过渡页，无正文题目文本。
