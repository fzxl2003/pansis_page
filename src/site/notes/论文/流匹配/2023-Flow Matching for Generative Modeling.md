---
{"dg-publish":true,"permalink":"///2023-flow-matching-for-generative-modeling/","dg-note-properties":{}}
---

# Flow Matching for Generative Modeling


## 1、元信息

**Date**: 2023
**PDF**: [PDF](file:///Users/pan1pansis/Zotero/storage/MCUDRNU7/Lipman%20等%20-%202023%20-%20Flow%20Matching%20for%20Generative%20Modeling.pdf)
**Zotero**: [PDF](zotero://select/library/items/MCUDRNU7)
**DOI**: 10.48550/arXiv.2210.02747
**Publication**: 
### 2、摘要
We introduce a new paradigm for generative modeling built on Continuous Normalizing Flows (CNFs), allowing us to train CNFs at unprecedented scale. Specifically, we present the notion of Flow Matching (FM), a simulation-free approach for training CNFs based on regressing vector fields of fixed conditional probability paths. Flow Matching is compatible with a general family of Gaussian probability paths for transforming between noise and data samples -- which subsumes existing diffusion paths as specific instances. Interestingly, we find that employing FM with diffusion paths results in a more robust and stable alternative for training diffusion models. Furthermore, Flow Matching opens the door to training CNFs with other, non-diffusion probability paths. An instance of particular interest is using Optimal Transport (OT) displacement interpolation to define the conditional probability paths. These paths are more efficient than diffusion paths, provide faster training and sampling, and result in better generalization. Training CNFs using Flow Matching on ImageNet leads to consistently better performance than alternative diffusion-based methods in terms of both likelihood and sample quality, and allows fast and reliable sample generation using off-the-shelf numerical ODE solvers.

我们提出了一种基于连续归一化流（CNF）的生成建模新范式，使得我们能够以前所未有的规模训练CNF。具体而言，我们提出了流匹配（FM）的概念，这是一种基于回归固定条件概率路径向量场的无模拟CNF训练方法。流匹配与用于在噪声和数据样本之间转换的一般高斯概率路径族兼容——这涵盖了现有的扩散路径作为其具体实例。有趣的是，我们发现将FM应用于扩散路径可以得到一种更稳健、更稳定的扩散模型训练方法。此外，流匹配也为使用其他非扩散概率路径训练CNF打开了大门。一个特别值得关注的例子是使用最优传输（OT）位移插值来定义条件概率路径。这些路径比扩散路径更高效，能够提供更快的训练和采样速度，并带来更好的泛化能力。使用 ImageNet 上的流匹配训练 CNF 在似然性和样本质量方面都比其他基于扩散的方法表现更好，并且可以使用现成的数值 ODE 求解器快速可靠地生成样本。


## **一、研究动机

**现有生成模型存在的问题**

近年来生成模型主要由 Diffusion Model 主导，其训练稳定、可扩展性强，因此在图像生成领域取得了巨大成功。然而现有方法仍存在以下不足：

Maximum Likelihood训练的CNF：
- 需要数值ODE求解；
- 前向与反向传播成本高；
- 时间复杂度大。

无仿真CNF方法：
- 存在难以求解的积分；
- Mini-batch训练存在梯度偏差问题。

扩散模型：
- 概率路径受扩散过程约束；
- 去噪路径通常较长；
- 训练迭代次数大；
- 快速采样需要特殊设计。
- 存在曲线路径、存在回溯（overshoot），导致路径冗余，效率低

 **核心思想**

**Flow Matching (FM)**：通过直接学习生成概率路径对应的向量场，而不是依赖扩散过程定义训练目标。   噪声分布 → 定义概率路径 → 构造目标向量场 → 向量场回归 → ODE生成样本

相比扩散模型：

- 不依赖随机扩散过程；
- 支持任意概率路径；
- 无需ODE仿真训练；
- 支持更高效路径设计。

## **二、研究方法（Method）**

整体框架由两部分构成：Flow Matching目标+条件概率路径设计

其中条件概率路径又包含：Diffusion Path  扩散路径、OT Path  最优传输路径
#### **2.1 Flow Matching目标**

给定目标概率路径 $p_t(x)$ 及对应向量场 $u_t(x)$

训练网络：$v_t(x;\theta)$

回归目标向量场：$L_{FM}(\theta)=E_{t,x\sim p_t}\left[\|v_t(x)-u_t(x)\|^2\right]$
其中：$u_t$ 目标向量场   $v_t$  网络预测向量场

其本质表示：学习数据从噪声分布到真实分布的连续变化方向。
#### **2.2 Conditional Flow Matching**

由于直接计算整体向量场困难，因此提出：

Conditional Flow Matching（CFM）

目标函数：$L_{CFM}(\theta)=E_{t,q(x_1),p_t(x|x_1)}\left[\|v_t(x)-u_t(x|x_1)\|^2\right]$

作者证明了：$\nabla_\theta L_{FM} = \nabla_\theta L_{CFM}$

即：CFM与FM具有完全相同的梯度。其本质表示利用单样本条件路径代替难以计算的整体路径。

#### **2.3 条件概率路径设计**

作者采用高斯条件路径  $p_t(x|x_1) = N(x|\mu_t,\sigma_t^2I)$

对应向量场： $u_t(x|x_1)=\frac{\sigma_t'}{\sigma_t}(x-\mu_t)+\mu_t'$

向量场由两部分构成  

- 尺度变化项：$\frac{\sigma_t'}{\sigma_t}(x-\mu_t)$

- 均值移动项：$\mu_t'$

其本质表示：同时控制数据分布的位置变化和尺度变化。

#### **2.4 OT路径设计**

均值与方差采用线性变化： $\mu_t=tx_1$     $\sigma_t = 1-(1-\sigma_{min})t$

对应向量场：$u_t(x|x_1)=\frac{x_1-(1-\sigma_{min})x}{1-(1-\sigma_{min})t}$

OT路径特点：直线路径、方向恒定

Diffusion路径：曲线路径、存在回溯

其本质表示：使样本沿最短路径移动，从而减少冗余变化。
#### **2.5 训练流程**

采样真实样本 x1 → 采样高斯噪声 x0 → 随机采样时间 t → 构造条件概率路径 ψt(x0) → 

计算目标向量场 ut(x|x1) → 网络预测 vt(x) → 计算CFM Loss → 更新网络参数

## **三、实验（Experiments）**

1. Flow Matching是否有效；
2. OT路径是否优于Diffusion路径；
3. 是否能够提高采样效率。

实验数据集：CIFAR-10、ImageNet32、ImageNet64、ImageNet128

评价指标：NLL：概率建模能力   FID：图像质量   NFE：ODE求解次数
#### **3.1 密度建模与生成质量实验**

比较方法：

- DDPM：噪声预测
- Score Matching：Score学习
- Score Flow：Likelihood优化
- FM-Diffusion：Flow Matching+扩散路径
- FM-OT：Flow Matching+OT路径

FM-OT在 图像质量、概率建模能力、推理效率三个方面均取得最佳性能。
其本质表示：OT路径比扩散路径更容易学习。

#### **3.2 采样效率实验**

固定低NFE条件：Euler求解器、Midpoint求解器、RK4求解器

结果：FM-OT达到相同误差仅需要约60% NFE

OT路径能够显著减少ODE求解开销。

#### **3.3 条件生成实验**

任务：64×64图像 → 256×256图像超分辨率

FM不仅适用于无条件生成，也能扩展至条件生成任务。

