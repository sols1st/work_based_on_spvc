---
title: "具有半概率安全保证的基于视觉的神经网络控制器学习"
original_title: "Learning Vision-Based Neural Network Controllers with Semi-Probabilistic Safety Guarantees"
authors:
  - Xinhang Ma
  - Junlin Wu
  - Hussein Sibai
  - Yiannis Kantaros
  - Yevgeniy Vorobeychik
affiliation: "Washington University in St. Louis"
arxiv: "2503.00191v2"
arxiv_category: cs.RO
version_date: 2025-11-11
original_pages: 13
language: zh-CN
document_type: 论文译文
research_areas:
  - 视觉控制
  - 神经网络形式化验证
  - 安全控制
source: "https://arxiv.org/abs/2503.00191v2"
source_pdf: "https://arxiv.org/pdf/2503.00191v2"
code: "https://github.com/xhOwenMa/SPVT"
tags:
  - 论文译文
  - SPV
  - SPVT
  - 视觉控制
  - 安全验证
  - 可达性分析
---

# 具有半概率安全保证的基于视觉的神经网络控制器学习

**Learning Vision-Based Neural Network Controllers with Semi-Probabilistic Safety Guarantees**

**作者**　Xinhang Ma、Junlin Wu、Hussein Sibai、Yiannis Kantaros、Yevgeniy Vorobeychik  
**所属机构**　美国圣路易斯华盛顿大学（Washington University in St. Louis）  
**电子邮箱**　{m.owen, junlin.uw, ioannisk, sibai, yvorobeychik}@wustl.edu  
**论文版本**　arXiv:2503.00191v2 [cs.RO]，2025 年 11 月 11 日

[论文主页](https://arxiv.org/abs/2503.00191v2) · [原文 PDF](https://arxiv.org/pdf/2503.00191v2) · [项目代码](https://github.com/xhOwenMa/SPVT)

## 目录

- [[#摘要（Abstract）|摘要]]
- [[#1 引言（Introduction）|1 引言]]
- [[#2 模型（Model）|2 模型]]
    - [[#2.1 问题描述（Problem Formulation）|2.1 问题描述]]
    - [[#2.2 视觉观测模型的近似（Approximating the Visual Observation Model）|2.2 视觉观测模型的近似]]
        - [[#假设 1（Assumption 1）|假设 1（Assumption 1）]]
- [[#3 半概率验证（Semi-Probabilistic Verification）|3 半概率验证]]
    - [[#定理 1（Theorem 1）|定理 1（Theorem 1）]]
        - [[#定理 1 的证明（Proof）|定理 1 的证明]]
    - [[#定理 2（Theorem 2）|定理 2（Theorem 2）]]
        - [[#定理 2 的证明（Proof）|定理 2 的证明]]
- [[#4 基于学习的可证明安全视觉控制合成（Learning-Based Synthesis of Provably Safe Vision-Based Control）|4 基于学习的可证明安全视觉控制合成]]
    - [[#4.1 学习框架（The Learning Framework）|4.1 学习框架]]
    - [[#4.2 损失函数（Loss Function）|4.2 损失函数]]
    - [[#4.3 自适应训练数据（Adaptive Training Data）|4.3 自适应训练数据]]
        - [[#算法 1 数据采样算法（Data Sampling Algorithm）|算法 1 数据采样算法]]
    - [[#4.4 课程学习（Curriculum Learning）|4.4 课程学习]]
- [[#5 实验（Experiments）|5 实验]]
    - [[#5.1 实验设置（Experiment Setup）|5.1 实验设置]]
        - [[#实验一 X-Plane 11 自主飞机控制|实验一 X-Plane 11 自主飞机控制]]
        - [[#实验二 CARLA 自主车道跟随|实验二 CARLA 自主车道跟随]]
        - [[#实验三 实体微型城市中的 F1Tenth 赛车|实验三 实体微型城市中的 F1Tenth 赛车]]
        - [[#实验四 AirSim 无人机导航与避障|实验四 AirSim 无人机导航与避障]]
        - [[#控制器预训练与安全训练|控制器预训练与安全训练]]
    - [[#5.2 图像生成器的训练与评估（Image Generator Training and Evaluation）|5.2 图像生成器的训练与评估]]
    - [[#5.3 实验结果（Results）|5.3 实验结果]]
        - [[#经验性能（Empirical Performance）|经验性能]]
        - [[#安全保证（Safety Guarantee）|安全保证]]
        - [[#消融实验（Ablations）|消融实验]]
- [[#6 相关工作（Related Work）|6 相关工作]]
- [[#7 结论与局限性（Conclusion and Limitations）|7 结论与局限性]]
- [[#致谢（Acknowledgements）|致谢]]
- [[#参考文献（References）|参考文献]]
- [[#附录 A 实验细节（Experiment Details）|附录 A 实验细节]]
    - [[#A.1 路径跟随实验|A.1 路径跟随实验]]
    - [[#A.2 AirSim 无人机控制|A.2 AirSim 无人机控制]]
- [[#附录 B 训练细节（Training Details）|附录 B 训练细节]]
    - [[#B.1 图像数据集|B.1 图像数据集]]
    - [[#B.2 锚定控制器预训练|B.2 锚定控制器预训练]]
    - [[#B.3 超参数|B.3 超参数]]
    - [[#B.4 计算资源|B.4 计算资源]]
- [[#附录 C 更多消融实验（More Ablations）|附录 C 更多消融实验]]
    - [[#C.1 生成器架构详解|C.1 生成器架构详解]]
    - [[#C.2 自适应训练数据|C.2 自适应训练数据]]
    - [[#C.3 课程学习|C.3 课程学习]]
- [[#术语表|术语表]]
- [[#译者注|译者注]]

## 摘要（Abstract）

由于图像输入具有很高的维度，并且系统真实状态与其视觉表现之间的关系是未知的，因此，确保采用基于视觉控制的自主系统的安全性，仍然是一项关键挑战。

在此类场景中，现有基于学习的控制方法通常缺乏形式化的安全保证。

为了解决这一挑战，我们提出了一种新颖的**半概率验证框架（Semi-Probabilistic Verification，SPV）**。该框架将可达性分析、条件生成网络以及无分布假设的尾部概率界相结合，从而实现对基于视觉的神经网络控制器的高效且可扩展的验证。

接下来，我们开发了一种基于梯度的训练方法。该方法采用一种新颖的安全损失函数、一种具有安全感知能力的数据采样策略，以高效地选择和存储关键训练样本，同时结合课程学习，从而在半概率框架下高效地合成安全控制器。

我们在以下场景中进行了实验评估：

- X-Plane 11 飞机着陆仿真；
- CARLA 仿真环境中的自主车道跟随；
- 具有丰富视觉信息的实体微型环境中，F1Tenth 车辆的车道跟随；
- AirSim 仿真环境中的无人机导航与障碍物规避。

实验结果表明，我们的方法能够在保持良好标称性能的同时，实现形式化的安全保证。

## 1 引言（Introduction）

许多现实世界中的应用，例如自动驾驶汽车和机器人导航，都需要控制器处理高维图像输入，以便进行实时决策。

因此，视觉输入所具有的核心地位，特别是在其他感知模态受到限制或不可靠的情况下，使得确保基于视觉的控制系统的安全性成为可信人工智能领域中的一个重要问题。

然而，由于图像输入的复杂性以及传统验证方法的高计算成本，对这类控制器进行安全验证仍然是一个尚未解决的重大挑战（Huang et al. 2019；Katz et al. 2017；Huang et al. 2017）。

尽管采用高维图像输入的强化学习（Reinforcement Learning，RL）已经展现出学习能够优化性能的控制策略的潜力（Le et al. 2022；Kiran et al. 2021），但大多数方法仍然缺乏形式化的安全保证（Kochdumper et al. 2023）。

此外，对于在高维观测空间中运行的神经网络控制器，其安全验证在计算上仍然难以处理。

现有的安全控制方法主要关注低维状态输入（Dawson et al. 2022），以及基于经验的安全性评估。

其他方法，例如在整个输入区域上进行经过验证的安全性分析，以及基于控制障碍函数（Control Barrier Function，CBF）的方法，也已经得到了研究（Wu, Zhang, and Vorobeychik 2024；Emam et al. 2022）。

然而，当控制器以图像作为输入时，由于观测空间具有很高的维度，这些方法会面临困难。

此外，对于许多我们感兴趣的自主系统，其动态行为已经具有成熟的模型，这些模型能够近似描述系统在状态空间中的运动轨迹。但是，将系统状态映射为其视觉表示的物理过程要复杂得多，相应的模型也更加复杂且可靠性更低。

在本文中，我们将可达性分析与生成式建模相结合，从而实现对在高维图像空间中运行的神经网络控制器的高效验证（Katz et al. 2022；Cai, Fan, and Bak 2024）。

具体而言，我们采用一种生成式神经网络，其潜在输入表示环境变化和感知变化，用来对从状态到图像的感知映射进行建模。

这使得我们能够在一个结构化且维度更低的潜在空间中验证安全属性。

为了解决验证过程中的可扩展性问题，我们提出了一种半概率验证（SPV）框架。

在该框架中，我们针对从初始状态分布中采样得到的状态，利用无分布假设的尾部概率界验证安全属性；与此同时，对于训练完成的生成式感知模型中所有可能的潜在环境表示，均进行安全验证。

此外，我们提出了一种训练算法，该算法使用一种新颖的安全损失函数，作为上述验证目标的可微代理。

该算法的一个关键组成部分是调整训练数据集的方法，即以随机方式使训练数据集更加偏向于那些难以验证安全性的状态。

我们在飞机着陆仿真、仿真及实体环境中的自主车道跟随，以及无人机导航和障碍物规避任务中开展了实验。

实验结果表明，与当前最先进的安全控制基线方法相比，我们所提出的方法能够得到具有显著更强安全属性的控制策略。

综上所述，我们的主要贡献如下：

- 提出一种新颖的半概率安全验证（SPV）框架，该框架能够提供形式化的安全保证，同时在高维视觉控制场景中保持计算可行性。
- 提出一种新颖的训练方法，该方法使用 SPV 的可微代理损失，并维护一个动态训练数据集，以自适应地优先选择安全关键状态。
- 在仿真和实体路径跟随任务以及无人机仿真控制任务中进行实验评估。与当前最先进的基线方法相比，通过我们的方法训练得到的控制策略展现出有效的经验性能以及能够通过形式化验证证明的性能。

## 2 模型（Model）

### 2.1 问题描述（Problem Formulation）

我们考虑如下离散时间动力学系统：

$$
\begin{aligned}
s_{t+1}&=f(s_t,u_t),\\
o_t&=h(s_t,\omega),\\
s_0&\sim\mathcal D,\quad \omega\sim\Omega.
\end{aligned}
\tag{1}
$$

其中：

| 符号 | 含义 |
|--------|--------|
| $s_t\in\mathcal S$ | 系统状态，例如车辆的位置、转向角 |
| $o_t\in\mathcal O$ | 智能体所感知的基于视觉的观测，即图像 |
| $u_t\in\mathcal U$ | 控制动作 |
| $f$ | 系统动力学函数 |
| $h$ | 从状态到观测的映射 |
| $\mathcal D$ | 初始状态 $s_0$ 的概率分布 |
| $\omega$ | 感知环境变量 |
| $\Omega$ | 环境变化的未知分布 |

值得注意的是，函数 $h$ 将感知环境 $\omega$ 作为输入。该变量用于描述一种不可观测的环境变化来源，其服从未知分布 $\Omega$。

我们假设系统动力学函数 $f$ 是已知的，例如物理系统中广为人知的动力学模型；而 $h$ 和 $\mathcal D$ 都是未知的。

在实际执行时，我们假设控制器仅能够获得观测 $o_t$，而系统状态 $s_t$ 是不可观测的。

我们的目标是合成一个控制策略 $\pi$，该策略将视觉观测 $o$ 映射为控制动作 $u$，并且在接下来形式化定义的意义下具有可证明的安全性。

设 $P$ 表示一种安全规范（Safety Specification），它是一个谓词：

$$
P(s)
$$

用于表示状态 $s\in\mathcal S$ 是否安全。

类似地，令 $P(T)$ 表示对于集合 $T\subseteq\mathcal S$ 中的所有状态 $s$，谓词 $P(s)$ 是否都为真。

我们假设 $P(s)$ 和 $P(T)$ 均能够被高效地求值。例如，安全性通常可以使用线性不等式描述，而 $T$ 可以是一个多面体。

给定控制策略 $\pi$，受控动力学系统实际上变为：

$$
s_{t+1}=f(s_t,\pi(h(s_t,\omega))).
$$

如果对于给定的初始状态 $s_0$，在时间范围 $K$ 内，对于所有满足

$$
0\leq t\leq K
$$

的时刻，$P(s_t)$ 均为真，那么我们称该动力学系统对于初始状态 $s_0$，在时间范围 $K$ 内是安全的。

然而，这种安全性定义存在两个方面的局限性。

首先，我们不知道 $h$，因此无法直接对上述动力学系统进行验证。

其次，我们希望控制策略 $\pi$ 所满足的安全性并不局限于某个特定的初始状态，而是针对完整的初始状态集合 $\mathcal S$。

为了解决第一个挑战，我们利用条件生成式神经网络模型对 $h$ 进行近似。

为了解决第二个挑战，我们采用半概率验证（SPV）框架。

接下来，我们将分别介绍这两个思想。

### 2.2 视觉观测模型的近似（Approximating the Visual Observation Model）

为了解决第一个挑战，我们使用一个条件生成模型：

$$
g(s,z)
$$

对于给定的状态 $s\in\mathcal S$，该模型能够诱导出观测 $o\in\mathcal O$ 的概率分布。

其中，$z\in\mathcal Z$ 是一个随机向量，通常服从均匀分布或高斯分布。

这一方法与 Katz 等人（2022）所提出的方法类似。

例如，可以使用以下框架对生成器进行训练：

- 条件生成对抗网络（Conditional Generative Adversarial Network，cGAN）（Mirza and Osindero 2014；Isola et al. 2017）；
- 条件扩散模型（Conditional Diffusion Model）（Yang and Mandt 2023）。

训练数据由一组 $(o,s)$ 数据对构成，其中图像 $o$ 被标注了对应的系统状态 $s$。

我们可以将潜在随机向量 $z$ 视为自然环境变化的表示，例如不同的观察视角、光照条件等。

这里的目标是使 $g$ 近似 $h$。

但是，在实践中，这一假设过于强烈。因此，我们转而对 $h$ 与 $g$ 之间的关系提出如下明显更弱的假设。

#### 假设 1（Assumption 1）

> [!important] 形式化表述
> $$
> \sup_{s,\omega}\inf_z
> \left\|h(s,\omega)-g(s,z)\right\|
> \leq\epsilon.
> $$

在实践中，这一假设归结为满足以下两个条件：

（a）生成器 $g$ 具有充足的训练数据；

（b）生成器具有足够丰富的表示能力，例如采用神经网络，并且潜在变量 $z$ 具有足够的维度。

我们将在下文第 5 节中对这一假设进行验证。

## 3 半概率验证（Semi-Probabilistic Verification）

我们的安全性概念建立在 $K$ 步可达性（K-reachability）之上。

在传统的 $K$ 步可达性分析中，需要为某个指定集合

$$
\mathcal S_0\subseteq\mathcal S
$$

中的所有状态提供安全保证，其中系统动力学可以从集合 $\mathcal S_0$ 中的任意状态初始化。

然而，这类 $K$ 步可达性证明通常比较保守，并且一般会面临严重的可扩展性问题。

当控制器使用视觉输入时，可扩展性可能会成为实施验证的一个难以逾越的障碍。

不过，在实践中，我们通常能够获得关于动力学系统初始状态 $s_0$ 的分布 $\mathcal D$ 的相关信息。

例如，我们可以通过收集实际视觉数据，并为这些数据标注与状态相关的信息来获得这些信息。

对于自动驾驶领域，这类数据集的例子包括 Waymo（Sun et al. 2020）和 KITTI（Geiger et al. 2013）。

另一方面，初始状态的概率分布通常难以被清晰地描述。事实上，该分布甚至可能具有重尾特性。

因此，一个自然的做法是利用无分布假设的概率界，根据有限初始状态样本所获得的安全属性，针对未知的初始状态分布 $\mathcal D$ 给出概率意义下的安全证明。

相比之下，由 $\omega$ 所诱导的视觉环境分布要更加难以描述或采样，尤其是考虑到我们并不知道函数 $h$。

为了平衡这些因素，我们提出了一个半概率验证（SPV）框架。

在这一框架中，我们的目标是：

针对初始状态分布 $\mathcal D$，获得可证明的、无分布假设的安全保证；与此同时，这些安全保证应当在环境变化 $\omega$ 的最坏情况下仍然成立。

为了形式化地描述该问题，固定一个控制策略 $\pi$，并令：

$$
\begin{aligned}
S_{t+1}(s_0,\pi)=
\big\{f(s,\pi(o))\mid&
o=h(s,\omega),\\
&s\in S_t(s_0,\pi),\\
&\omega\in\Omega
\big\}.
\end{aligned}
$$

其中：

$$
S_0(s_0,\pi)=\{s_0\}.
$$

定义：

$$
\operatorname{Reach}_K(s_0,\pi)
=
\bigcup_{t=0}^{K}S_t(s_0,\pi).
$$

也就是说，该集合包含在任意感知环境 $\omega\in\Omega$ 下，从初始状态 $s_0$ 出发能够到达的所有状态。

需要注意的是，由于我们不知道 $h$，因此无法直接验证这种形式的可达性。

然而，现在我们可以利用生成器 $g$ 作为代理模型，并借助假设 1 获得可靠的安全保证。

具体而言，令：

$$
\begin{aligned}
\widehat S_{t+1}(s_0,\pi)=
\big\{f(s,\pi(o))\mid&
\lVert o-g(s,z)\rVert\leq\epsilon,\\
&s\in\widehat S_t(s_0,\pi),\\
&z\in\mathcal Z
\big\}.
\end{aligned}
$$

并定义：

$$
\operatorname{Reach}_K(s_0,\pi,g)
=
\bigcup_{t=0}^{K}
\widehat S_t(s_0,\pi).
$$

下面的结果使我们能够将验证工作集中于：

$$
\operatorname{Reach}_K(s_0,\pi,g).
$$

### 定理 1（Theorem 1）

> [!abstract] 形式化表述
> 在假设 1 成立的条件下：
>
> $$
> \operatorname{Reach}_K(s_0,\pi)
> \subseteq
> \operatorname{Reach}_K(s_0,\pi,g).
> $$
>
> 因此：
>
> $$
> \begin{aligned}
> &P(\operatorname{Reach}_K(s_0,\pi,g))\\
> &\qquad\Rightarrow
> P(\operatorname{Reach}_K(s_0,\pi)).
> \end{aligned}
> $$

#### 定理 1 的证明（Proof）

假设：

$$
S_t\subseteq\widehat S_t
$$

并令：

$$
s\in S_t
$$

且对于某个 $\omega\in\Omega$，有：

$$
o=h(s,\omega).
$$

那么：

$$
s\in\widehat S_t(s_0,\pi).
$$

根据假设 1，对于某个 $z\in\mathcal Z$，有：

$$
\lVert o-g(s,z)\rVert\leq\epsilon.
$$

因此：

$$
f(s,\pi(o))
\in\widehat S_{t+1}(s_0,\pi).
$$

由于：

$$
\widehat S_0(s_0,\pi)
=
S_0(s_0,\pi)
=
\{s_0\},
$$

因此通过数学归纳法即可得到上述结果。

证毕。

在实践中，我们将使用一种验证工具，该工具能够高效地获得

$$
\operatorname{Reach}_K(s_0,\pi,g)
$$

的过近似（Over-approximation），同时保持验证的可靠性（Soundness）。

接下来，我们将其与针对初始状态分布 $\mathcal D$ 的无分布假设尾部概率界相结合。

具体来说，假设我们拥有由 $N$ 个初始状态构成的有限样本集：

$$
\{s_i\}_{i=1}^{N},
$$

这些样本是从分布 $\mathcal D$ 中独立同分布（i.i.d.）采样得到的。

接下来，我们将证明，通过仅针对这 $N$ 个状态组成的有限样本集进行验证，就能够针对未知分布 $\mathcal D$ 所对应的整个初始状态区域获得半概率安全保证。

### 定理 2（Theorem 2）

> [!abstract] 形式化表述
> 假设：
>
> $$
> \{s_i\}_{i=1}^{N}
> \overset{\mathrm{i.i.d.}}{\sim}\mathcal D,
> $$
>
> 并令：
>
> $$
> V=
> \{s_i\mid
> P(\operatorname{Reach}_K(s_i,\pi,g))\}
> $$
>
> 表示采样得到的初始状态中，其可达集合是安全的那些状态所组成的子集。
>
> 那么，在假设 1 成立的条件下，以下不等式以至少 $1-\delta$ 的概率成立：
>
> $$
> \boxed{
> \Pr_{s\sim\mathcal D}
> [P(\operatorname{Reach}_K(s,\pi))]
> \geq
> \frac{|V|}{N}
> -
> \sqrt{\frac{1}{2N}\log\frac{2}{\delta}}
> }
> $$

#### 定理 2 的证明（Proof）

令：

$$
\alpha=
\Pr_{s\sim\mathcal D}
[P(\operatorname{Reach}_K(s,\pi,g))]
$$

并令：

$$
\widehat\alpha=\frac{|V|}{N}.
$$

根据 Chernoff–Hoeffding 界，有：

$$
\Pr(|\widehat\alpha-\alpha|\geq\epsilon)
\leq 2e^{-2N\epsilon^2}.
$$

其中，该概率是针对由 $N$ 个初始状态构成的数据集而言的。

令：

$$
\delta=2e^{-2N\epsilon^2},
$$

我们可以得到如下置信界：

$$
\Pr\left(
\alpha\geq
\widehat\alpha-
\sqrt{\frac{1}{2N}\log\frac{2}{\delta}}
\right)
\geq1-\delta.
$$

最后，由定理 1 可知：

$$
\begin{aligned}
&P(\operatorname{Reach}_K(s_0,\pi,g))\\
&\qquad\Rightarrow
P(\operatorname{Reach}_K(s_0,\pi)).
\end{aligned}
$$

因此，定理得证。

上述 SPV 框架能够将针对有限初始状态样本的可达性分析与尾部概率界相结合，从而在给定安全时间范围 $K$ 内获得严格的安全保证。

当然，上述分析是针对一个给定的控制策略 $\pi$ 而言的。

在下一节中，我们将转向本文的主要研究内容，即为动力学系统（1）合成能够获得此类强半概率安全保证的控制策略 $\pi$。

## 4 基于学习的可证明安全视觉控制合成（Learning-Based Synthesis of Provably Safe Vision-Based Control）

从总体上来说，我们的目标是学习一个控制策略 $\pi$，使其拥有较长的安全时间范围 $K$。

也就是说，在尽可能长的时间范围 $K$ 内，任何可能的轨迹都不会到达不安全状态，并且这一目标具有较高的概率 $1-\delta$。

假设 $\pi_\theta$ 是一个由参数 $\theta$ 参数化的控制策略，例如一个神经网络，并且 $K$，即目标安全时间范围，是固定的。

我们的目标是最大化轨迹在至少 $K$ 个时间步内保持安全的概率，即：

$$
\max_\theta
\Pr_{s\sim\mathcal D}
[P(\operatorname{Reach}_K(s,\pi_\theta))].
\tag{2}
$$

为了使该目标在实践中可行，我们只能依赖有限的初始状态样本，同时利用 cGAN 生成器 $g$。

因此，修改后的代理目标为：

$$
\max_\theta
\sum_i
P(\operatorname{Reach}_K(s_i,\pi_\theta,g)).
\tag{3}
$$

上一节已经表明，这一目标仍然能够实现严格的半概率验证。

此外，我们考虑一种特殊情况，其中安全属性与一个标量安全评分相关联，例如车道跟随任务中的横向偏差。

具体而言，令：

$$
\sigma(\operatorname{Reach}_K(s_i,\pi_\theta,g))
$$

表示定义在可达集合上的安全评分函数。

谓词 $P(T)$ 将安全评分转换为一个谓词判断，例如判断误差是否超过预先定义的阈值。

我们假设能够获得

$$
\sigma(\operatorname{Reach}_K(s_i,\pi_\theta,g))
$$

的可微边界，例如通过使用 $\alpha,\beta$-CROWN 验证工具（Zhang et al. 2018；Xu et al. 2020b,a）。

### 4.1 学习框架（The Learning Framework）

在我们的研究设定中，合成一个具有可证明安全性的控制策略 $\pi_\theta$ 所面临的核心挑战，来自生成器 $g$ 所生成的高维图像。

生成器 $g$ 是真实感知模型 $h$ 的代理，而这些高维图像将作为控制器的输入。

我们的整体方法如下。

首先，我们从一个经过预训练的控制器开始：

$$
\pi_{\widehat\theta}.
$$

该控制器在经验意义上是安全的。

我们同时将其作为锚定控制器（Anchor Controller），从而避免在针对安全验证进行训练时牺牲过多的经验性能。

接下来，以 $\widehat\theta$ 作为初始参数，我们训练或微调控制策略 $\pi_\theta$，以最小化：

$$
\sum_{i\in S_l}L(s_i,\theta).
$$

其中，$S_l$ 是训练过程中使用的初始状态 $s_0$ 的集合。

该集合会随着训练迭代次数 $l$ 的增加而发生变化，$L(\theta)$ 则是一个适当的损失函数。

因此，算法设计的核心问题归结为：

1. 如何选择损失函数；
2. 如何选择每次训练迭代中所使用的数据集 $S_l$。

最终目标是获得一个具有可证明安全性，而不仅仅是在经验意义上安全的控制策略。

接下来，我们将分别解决上述两个问题。

### 4.2 损失函数（Loss Function）

我们提出一种损失函数，将性能保持损失与安全损失相结合，如下所示：

$$
L(s_0,\theta)
=
\lambda_1L_{\mathrm{perf}}(s_i,\theta)
+
\lambda_2L_{\mathrm{safety}}(s_i,\theta).
\tag{4}
$$

其中，性能损失 $L_{\mathrm{perf}}$ 的目标是保持相对于预训练锚定控制器 $\pi_{\widehat\theta}$ 的经验性能。

根据所使用的训练方法，该损失可以采用以下两种形式：

（1）对于监督学习训练，使用预测结果与真实值之间的 $\ell_2$ 损失；

（2）对于强化学习训练，使用强化学习目标，例如策略梯度，以鼓励获得较高的期望回报。

接下来考虑安全损失。

回顾前面的内容，我们假设安全性可以通过如下安全评分函数进行量化：

$$
\sigma(\operatorname{Reach}_K(s_i,\pi_\theta,g)).
$$

一种可能的方法是直接将该评分作为损失函数的一部分。

然而，这种方法在实践中并不可行，因为通常难以对该评分进行大规模计算，而且即使可以进行计算，相应的计算工具也往往是不可微的。

不过，现有的神经网络验证技术能够计算该量的可微且可靠的上界和下界，因此，它们自然成为构建损失函数的候选方法。

更准确地说，令：

$$
\begin{aligned}
\underline\sigma(
\operatorname{Reach}_K(s_i,\pi_\theta,g))
&\leq
\sigma(
\operatorname{Reach}_K(s_i,\pi_\theta,g))\\
&\leq
\overline\sigma(
\operatorname{Reach}_K(s_i,\pi_\theta,g)).
\end{aligned}
$$

也就是说，$\underline\sigma(\cdot)$ 是 $\sigma(\cdot)$ 的下界，而 $\overline\sigma(\cdot)$ 是其上界。

为了简化符号，我们令：

$$
\sigma_K^{(i)}
=
\sigma(\operatorname{Reach}_K(s_i,\pi_\theta,g)),
$$

并使用

$$
\overline\sigma_K^{(i)}
$$

和

$$
\underline\sigma_K^{(i)}
$$

分别表示相应的上界和下界。

然后，我们将安全损失定义为：

$$
\boxed{
L_{\mathrm{safety}}(s_i,\theta)
=
\frac{
|\overline\sigma_K^{(i)}|
+
|\underline\sigma_K^{(i)}|
}{K-1}
}
\tag{5}
$$

该损失衡量可达区域的变化率。

### 4.3 自适应训练数据（Adaptive Training Data）

我们的自适应训练过程通过从自适应训练数据集合 $S_l$ 中采样批次，执行梯度更新。

该训练数据集合由两个互不相交且大小固定的部分组成：

$$
S_l=S_0\cup S_A.
$$

其中：

- $S_0$ 是随机初始状态的集合；
- $S_A$ 以优先队列的形式进行维护，其中包含难以满足安全要求的初始状态。

具体而言，在训练开始时，$S_A$ 为空。

在预热阶段，我们逐渐向 $S_A$ 中添加每个训练批次中最具挑战性的 $m\%$ 的数据点。这里所说的挑战性将在下文中详细描述。

为了确保 $S_0$ 和 $S_A$ 始终互不相交，每当某个数据点被添加到 $S_A$ 时，我们也将其从 $S_0$ 中删除，并通过均匀随机采样生成另一个数据点，将其添加到 $S_0$ 中。

我们根据整个 $K$ 步轨迹上安全裕度 $\sigma_i$ 的变化率，选择需要添加到 $S_A$ 中的数据点。

例如，如果一个数据点对应的车辆偏离了车道中心，并且以较高速度向车道边缘漂移，那么该数据点将被优先选择。

这使得我们能够提前检测到那些可能变得不安全的数据点。

公式（5）中定义的安全损失可以直接作为这里使用的衡量指标。

如果训练无法改善 $S_A$ 中数据点的安全性，那么一旦 $S_A$ 被填满，其内容实际上就会保持固定。

否则，如果安全性得到了改善，或者我们遇到了新的、更加不安全的数据点，那么 $S_A$ 将自适应地进行调整，以反映这些变化。

当 $S_A$ 中具有足够多的数据点后，后续大小为 $L$ 的训练批次 $T$ 将由以下两部分组成：

- 从 $S_A$ 中采样的 $\lfloor pL\rfloor$ 个数据点；
- 从 $S_0$ 中采样的其余数据点。

其中，$p$ 是训练过程中可以调整的参数。

来自 $S_0$ 的数据点可以通过均匀采样获得。

来自 $S_A$ 的数据点则按照 Efraimidis 和 Spirakis（Efraimidis and Spirakis 2006）提出的加权采样方法进行采样，从而优先选择比其他数据点更难处理，即更加不安全的数据点。

具体而言，对于 $S_A$ 中的每个数据点 $i$，我们首先计算一个安全参数：

$$
\begin{aligned}
\eta^{(i)}
={}&L_{\mathrm{safety}}^{(i)}\\
&+\Big(
\max(0,|\overline\sigma_K^{(i)}|-\beta)\\
&\qquad+
\max(0,|\underline\sigma_K^{(i)}|-\beta)
\Big).
\end{aligned}
\tag{6}
$$

其中，第二项会对上界和下界超出

$$
[-\beta,\beta]
$$

区域的数据点施加进一步的惩罚。

这里，$\beta$ 是预先定义的安全阈值。

这样可以确保这些难以验证的输入具有更高的被采样概率。

然后，我们为每个数据点 $i$ 分配一个权重：

$$
w_i=e^{\alpha\eta^{(i)}}.
$$

其中，$\alpha$ 是一个超参数。

接着对权重进行归一化，使得：

$$
\sum_{i=1}^{N}w_i=1.
$$

最后，我们为每个元素 $x_i$ 分配一个键值：

$$
k_i=w_i^{1/U_i},
$$

其中：

$$
U_i\sim\operatorname{Uniform}(0,1).
$$

选择具有最高 $k_i$ 值的前 $L$ 个元素，将得到一个无放回的加权随机样本。

每个元素 $x_i$ 被包含在样本中的概率为：

$$
P(x_i\in S)
=
\frac{w_i}{\sum_{j\in B}w_j}.
$$

完整的数据采样算法如算法 1 所示。

第 3 行根据可调整参数 $p$，计算需要从缓冲区中采样多少个数据点。

第 4—8 行按照 Efraimidis 和 Spirakis（2006）的方法计算权重与键值。

第 9—11 行构建训练批次。

这种方法使我们能够拥有一个自适应训练数据集，在保持控制器平均性能的同时，提高控制器对于更加困难的数据点的可验证性。

#### 算法 1 数据采样算法（Data Sampling Algorithm）

**输入：**

$$
S_l=S_0\cup S_A,\quad
\beta,\alpha,p,L
$$

**输出：** 采样得到的数据点集合 $T$。

| 行号 | 算法步骤 |
|--------|--------|
| 1 | 输入 $S_l=S_0\cup S_A,\beta,\alpha,p,L$ |
| 2 | 输出采样点集合 $T$ |
| 3 | $L_A\leftarrow\lfloor pL\rfloor;\quad L_0\leftarrow L-L_A$ |
| 4 | 对于每个数据点 $x_i\in S_A$，执行以下操作 |
| 5 | 根据公式（6）计算 $\eta^{(i)}$ |
| 6 | 计算权重 $w_i=e^{\alpha\eta^{(i)}}$ |
| 7 | 结束循环 |
| 8 | 对所有 $x_i\in S_A$，归一化权重 $w_i$，并计算键值 $k_i$ |
| 9 | $T_A\leftarrow S_A$ 中按照 $k_i$ 排序的前 $L_A$ 个元素 |
| 10 | 从 $S_0$ 中均匀采样 $L_0$ 个数据点，得到 $T_0$ |
| 11 | $T\leftarrow T_A\cup T_0$ |
| 12 | 返回 $T$ |

### 4.4 课程学习（Curriculum Learning）

最后，与先前的研究（Wu, Zhang, and Vorobeychik 2024）类似，我们使用课程学习。

具体而言，在训练过程中，我们首先将经过验证的 $K_i$ 步安全性作为目标。

经过若干轮训练后，我们进一步将经过验证的 $K_{i+1}$ 步安全性作为目标，其中：

$$
1\leq K_1<K_2<\cdots<K_{n-1}<K_n=K.
$$

这种逐渐增加验证时间范围的方法有助于提高训练稳定性，并使控制器能够学习更加复杂的安全约束。

## 5 实验（Experiments）

### 5.1 实验设置（Experiment Setup）

我们在以下四种实验场景中对所提出的方法进行评估：

1. X-Plane 11 飞行模拟器；
2. CARLA 自动驾驶模拟器；
3. 使用 F1Tenth 赛车的微型实体城市自动驾驶平台；
4. 用于无人机控制的 AirSim 模拟器。

我们使用两个评估指标：

（1）经验性能；

（2）作为 $K$ 的函数的安全保证概率下界。

我们使用以下三种基线方法进行比较：

| 基线方法 | 方法说明 |
|--------|--------|
| RESPO | Ganai et al.（2024）提出的使用迭代可达性分析的安全强化学习框架 |
| SAC-RCBF | Emam et al.（2022）提出的方法，将安全性作为鲁棒控制障碍函数层整合到训练过程中 |
| VSRL | Wu, Zhang, and Vorobeychik（2024）提出的方法，通过将增量式可达性验证整合到安全强化学习中，保证有限时间范围内的安全性 |

#### 实验一 X-Plane 11 自主飞机控制

具体而言，我们首先考虑使用 X-Plane 11 飞行模拟器（Laminar Research 2011）的自主飞机地面滑行问题。

为了训练图像生成器，我们收集了 20,000 个状态—图像数据对。

每个样本由一个前向摄像头捕获的图像以及相应的状态信息组成。

状态信息包括：

- 横向偏移量 $d$，其范围为 $-10$ 至 $10$ 米；
- 航向误差 $\theta$，其范围为 $-0.5$ 至 $0.5$ 弧度。

数据是在飞机以恒定地面速度运行的情况下收集的。

#### 实验二 CARLA 自主车道跟随

我们的第二组实验考虑使用 CARLA 模拟器（Dosovitskiy et al. 2017）0.9.14 版本进行自主车道跟随。

为了训练图像生成器，我们对初始状态进行采样。

这些初始状态包括：

- 相对于车道中心的横向距离 $d$；
- 相对于车道方向的航向误差 $\theta$；
- CARLA 地图中的全局坐标 $(x,y,z)$。

数据集包含满足以下条件的轨迹：

$$
d\in[-0.8,0.8]\ \text{米},
$$

$$
\theta\in[-0.15,0.15]\ \text{弧度}.
$$

最终的数据集包含 20,000 个状态—图像数据对，这些数据是在不同城镇（地图）和环境条件下收集的。

#### 实验三 实体微型城市中的 F1Tenth 赛车

我们的第三组实验将 CARLA 实验扩展到 F1Tenth 赛车上。

F1Tenth 是一种开源的、比例为 1:10 的自主驾驶车辆。我们利用它在微型城市实体测试平台中执行车道跟随任务。

F1Tenth 车辆配备了一个前向摄像头，为车道跟随任务提供视觉输入，并且能够达到与全尺寸自主驾驶车辆相当的比例缩放速度。

这一平台使我们能够评估所提出的训练框架向现实世界物理系统迁移的能力。

我们在微型城市中收集了 400 张图像，并手动标注了这些图像对应的状态信息。

随后，我们使用该数据集对 CARLA 实验中的图像生成器进行微调，从而获得用于 F1Tenth 实验的图像生成器。

#### 实验四 AirSim 无人机导航与避障

我们考虑的最后一个问题是在 AirSim 模拟器（Shah et al. 2017）中进行无人机导航和障碍物规避。

无人机被初始化在障碍物前方的一个固定悬停位置，该障碍物能够被其摄像头观察到。

我们的目标是学习一种平滑的控制策略，同时避免发生碰撞。

图像生成器使用包含 20,000 个样本的数据集进行训练。

其状态输入由无人机的三维位置

$$
(x,y,z)
$$

以及使用四元数表示的姿态

$$
(q_w,q_x,q_y,q_z)
$$

组成。

该数据集是在使用遥控器手动控制无人机的过程中收集的。

#### 控制器预训练与安全训练

对于所有实验，我们首先预训练一个锚定控制器。

对于三个路径跟随实验，训练采用模仿学习方法，通过模仿针对相应任务进行调节的 PID 控制器来实现。

训练设置如下：

| 参数 | 设置 |
|--------|--------|
| 学习率 | 0.0005 |
| 批次大小 | 256 |
| 训练轮数 | 200 |

对于无人机实验，锚定控制器使用标准的 PPO 算法进行训练，其中：

$$
\gamma=0.99.
$$

学习率为 0.0003，总训练步数为 200,000 步。

随后，在安全训练阶段，对于路径跟随实验，我们采用监督学习方法，并收集了一个包含 30,000 个状态—动作数据对的数据集。

我们对控制器进行 100 轮训练，批次大小为 128，学习率为 0.0002。

对于无人机实验，我们使用 PPO 算法，将安全损失直接整合到强化学习训练过程中。

控制器额外训练 200,000 步，学习率为 0.0002。

更详细的超参数与设置可以在附录 B 中找到。

### 5.2 图像生成器的训练与评估（Image Generator Training and Evaluation）

图像生成器采用条件生成对抗网络（cGAN）实现。

该生成器将状态信息与一个 10 维潜在向量映射为灰度图像。

在后续的消融实验中，我们也将考虑使用扩散模型来实现这一目的。

潜在向量 $z$ 从均匀分布

$$
U(-1,1)
$$

中进行采样，其目的是捕捉没有在状态信息中被显式表示的语义变化，例如光照条件、道路纹理以及环境元素。

在三个路径跟随实验中，生成器输出的图像分辨率为：

$$
8\times16.
$$

在无人机实验中，生成器输出的图像分辨率为：

$$
64\times64.
$$

对于路径跟随实验，我们使用一个具有 4 层的全连接神经网络，每个隐藏层包含 256 个神经元。

隐藏层使用 ReLU 激活函数，输出层使用 Tanh 激活函数。

对于无人机实验，我们使用一个更加复杂的卷积生成器，其具体网络架构记录在附录 B 中。

所有实验中的判别器均采用卷积神经网络。

在训练过程中，我们对判别器的所有层应用谱归一化（Spectral Normalization）（Miyato et al. 2018），并对生成器的损失函数应用正交正则化（Orthogonal Regularization）（Brock et al. 2017）。

生成器网络和判别器网络均使用正交初始化方法进行初始化，并采用以下参数进行训练：

| 参数 | 设置 |
|--------|--------|
| 批次大小 | 128 |
| 学习率 | $7\times10^{-4}$ |
| 训练轮数 | 100 |

图 1 和图 2 展示了每种实验场景中来自测试集的两张真实图像，以及与其对应的生成图像。

由于 F1Tenth 的图像在视觉上与 CARLA 图像相似，因此这里没有展示 F1Tenth 的图像。

通过视觉检查可以发现，在 CARLA 和飞机实验中，生成器的表现良好，这在很大程度上归因于这些实验中的图像具有较低的维度。

另一方面，对于采用更高分辨率图像的无人机实验，虽然生成的图像不够精确，但它们仍然能够捕捉有效控制器学习所需的关键语义特征。

**图 1｜X-Plane 和 CARLA 图像生成器示意图。** 上排为原始图像（Original），下排为生成图像（Generated）。 [原图，PDF 第 5 页](https://arxiv.org/pdf/2503.00191v2#page=5)

**图 2｜无人机图像生成器示意图。** 上排为原始图像（Original），下排为生成图像（Generated）。 [原图，PDF 第 5 页](https://arxiv.org/pdf/2503.00191v2#page=5)

我们方法中的一个重要组成部分是假设 1。

也就是说，对于真实的图像输入，我们能够找到一个潜在表示 $z$，将其作为生成器的输入，从而得到与真实图像非常接近的近似图像。

我们通过对以下 8 种潜在空间维度进行实验，从经验角度验证了这一假设：

$$
2,\ 4,\ 6,\ 8,\ 10,\ 16,\ 32,\ 64.
$$

我们在一个独立的测试集上评估生成器。

对于每张真实图像，我们执行基于梯度的优化，以寻找能够使均方误差（Mean Squared Error，MSE）最小化的最佳潜在变量 $z$。

值得注意的是，由于该方法不能保证找到全局最优的 $z$，因此我们的实验结果提供了一种偏悲观的评估。

也就是说，即使我们无法通过基于梯度的优化找到这样一个 $z$，满足条件的 $z$ 仍然有可能存在。

如图 3 所示，随着潜在空间维度的增加，平均均方误差迅速下降。

换句话说，在本文所考虑的全部四种实验场景中，生成器 $g$ 能够更好地近似未知的函数 $h$。

此外，即使潜在空间维度相对较小，我们也能够找到对真实图像输入的有效近似。

**图 3｜假设 1 的经验验证。** 图中包含 CARLA、实体微型城市、X-Plane 和 AirSim 无人机四组实验。 [原图，PDF 第 6 页](https://arxiv.org/pdf/2503.00191v2#page=6)

图中坐标轴：

- 横轴（Latent Dimension）：潜在空间维度。
- 纵轴（Average MSE）：平均均方误差。

### 5.3 实验结果（Results）

#### 经验性能（Empirical Performance）

为了评估控制器的经验性能，我们从 100 个随机初始状态开始，对轨迹进行 200 个时间步的仿真。

我们使用无折扣累积奖励作为评估指标：

$$
\sum_t r_t.
$$

对于路径跟随任务，包括 X-Plane、CARLA 和实体微型城市，每个时间步 $t$ 的奖励定义为：

$$
r_t=
1-\min\left(1,\frac{|d_t|}{\beta}\right).
$$

其中，$d_t$ 是时间步 $t$ 的横向跟踪误差，而 $\beta$ 是预先定义的安全阈值。

对于 CARLA 和实体微型城市实验，我们设置：

$$
\beta=1.0\ \text{米}.
$$

对于 X-Plane 实验，我们设置：

$$
\beta=12.5\ \text{米}.
$$

对于 AirSim 中的无人机控制，我们在训练和评估阶段使用相同的奖励函数。

该奖励函数包含以下组成部分：

- 前向速度；
- 姿态稳定性；
- 控制平滑性。

完整的奖励函数在附录 A 中给出。

如图 4 所示，我们提出的 SPVT 方法在所有实验场景中均保持了良好的经验性能。

值得注意的是，在具有最高维度图像输入的无人机实验中，与所有安全训练基线方法相比，SPVT 展现出了显著更优的性能。

这一结果表明，SPVT 是能够处理高维图像输入的唯一具有可扩展性的安全训练方法。

值得注意的是，在无人机实验中，VSRL 的训练完全失败。

这是因为 VSRL 要求在控制器的完整输入空间上进行形式化验证，而对于高维图像数据，这种验证在计算上变得不可行。

**图 4｜控制器经验性能比较。** 箱线图展示了 100 个评估回合中各回合奖励的分布。 [原图，PDF 第 7 页](https://arxiv.org/pdf/2503.00191v2#page=7)

图中方法包括：

| 原文标签 | 中文含义 |
|--------|--------|
| anchor | 锚定控制器 |
| RESPO | RESPO 基线方法 |
| SAC\_RCBF | 基于鲁棒控制障碍函数的 SAC 方法 |
| VSRL | 经过验证的安全强化学习方法 |
| SPVT (Ours) | 本文提出的半概率验证训练方法 |

纵轴 Reward 表示奖励。

#### 安全保证（Safety Guarantee）

对于路径跟随任务，我们所考虑的安全属性是车辆不会离开当前车道。

等价地，对于所有满足

$$
0\leq i\leq K
$$

的时间步，要求：

$$
|d_i|\leq\beta.
$$

对于无人机实验，安全属性包括高度约束和姿态限制。

高度约束为：

$$
z\in[0.2,15]\ \text{米}.
$$

姿态限制为横滚角和俯仰角不超过 1.2 弧度。

为了在我们的半概率验证（SPV）框架下获得安全概率下界，我们收集了一个包含 2,000 个初始状态的数据集。

这些初始状态是从初始状态分布中独立同分布采样得到的。

我们使用 $\alpha,\beta$-CROWN（Zhang et al. 2018；Xu et al. 2020a,b）迭代地对模型进行验证。

在每个时间步，$\alpha,\beta$-CROWN 计算模型输出的边界。

经过系统动力学计算后，这些输出边界可以给出下一个时间步的可达状态区域。

随后，我们检查该状态区域是否与不安全状态相交。将这一前向可达性分析迭代 $K$ 步，即可得到经验验证结果，也就是在每个步长上，数据集中经验证为安全的初始状态所占的比例。然后，将这些经验结果代入定理 2，求得整个初始状态空间上的形式化安全概率下界。在所有实验中，我们均设定置信参数 $\delta=0.05$。

图 5 给出了安全概率下界随时间范围 $K$ 的变化。与所有基线方法相比，本文提出的 SPVT 显著提高了这些概率安全下界。

**图 5｜半概率验证（SPV）结果。** 横轴为目标验证轨迹长度 $K$，纵轴为安全概率下界。四个子图依次对应 X-Plane、CARLA、实体微型城市（Physical Minicity）和无人机（Drone），方法图例同图 4。 [原图，PDF 第 7 页](https://arxiv.org/pdf/2503.00191v2#page=7)

#### 消融实验（Ablations）

对于基于 cGAN 的状态到图像映射，一种自然的替代方案是使用基于扩散的图像生成。在这种情况下，

$$
g(s,z)=z-\phi(x,z),
$$

其中，扩散模型 $\phi(x,z)$ 预测随机生成的输入中的噪声。为了更灵活地控制 $z$ 的维度，我们使用自编码器 $\psi(z)$。它以给定维度的随机向量 $z$ 为输入，输出与图像同维的解码含噪图像 $z'=\psi(z)$。于是，

$$
g(s,z)=\psi(z)-\phi(x,\psi(z)).
$$

为评估这一设计选择，我们实现了基于扩散的 SPVT 变体，并在控制器性能和安全验证两方面与 cGAN 方案进行比较。图 6 展示了 X-Plane 环境中的结果。我们发现，在 cGAN 设置下训练的控制器获得了更高的奖励，并且保持了更好的安全概率下界。其他环境中的消融结果，以及对所观察差异的进一步分析，见附录 C。

**图 6｜X-Plane 中 cGAN 与扩散式状态到图像映射的消融对比。** 左图为控制器在 100 个回合中的性能，右图为 SPV 验证得到的安全概率界。图中 Diffusion 表示扩散方案。左图纵轴为奖励，右图横轴为 $K$，纵轴为安全概率下界。 [原图，PDF 第 7 页](https://arxiv.org/pdf/2503.00191v2#page=7)

## 6 相关工作（Related Work）

对基于视觉的控制器进行形式化安全验证极具挑战。传统验证工具（Katz et al. 2017；Huang et al. 2017；Ehlers 2017；Sinha et al. 2017）用于这一任务时，计算开销过高。近来的进展使人们能够通过过近似（Zhang et al. 2018；Gowal et al. 2018；Xu et al. 2020b）和抽象解释（Gehr et al. 2018；Singh et al. 2019；Katz et al. 2019）验证更大的神经网络。然而，由于图像空间维度高，且难以在该空间内定义安全属性，视觉控制器的验证仍然困难。

一种实用做法是对感知模块进行近似，从而将问题从图像空间投影到低维状态空间，降低验证复杂度（Katz et al. 2022；Cai, Fan, and Bak 2024；Hsieh et al. 2022）。这些方法侧重训练后的验证，无法整合到训练过程中以学习更安全的控制器。关于视觉控制器验证的更全面综述，见 Mitra 等人（2024）。

安全强化学习基于约束马尔可夫决策过程来表达安全性（Altman 2021），但这种约束通常太软，难以落实严格的安全要求（Wang et al. 2023）。障碍函数（Dawson et al. 2022；Emam et al. 2022；Xiao et al. 2023）和可达性分析（Yu et al. 2022；Ganai et al. 2024）等控制理论方法具有更强的约束能力，但扩展到视觉控制器这类高维系统时存在局限。近期有工作将这些方法扩展到了图像空间（Abdi, Raja, and Ghabcheloo 2023；Tong, Dawson, and Fan 2023；Yang and Sibai 2024；Tabbara and Sibai 2024）。这些方法更像是在控制器外部设置安全检查，针对输入的参考控制给出是或否的判定，未给出控制器自身的形式化安全保证。

## 7 结论与局限性（Conclusion and Limitations）

我们提出了一种半概率验证框架，用于高效训练和验证基于视觉的神经网络控制器。我们使用条件生成器对从状态到图像的感知映射进行建模，并利用无分布假设的尾部概率界，在整个初始状态空间上获得安全保证。我们为 SPV 框架下的安全验证目标设计了一个可微代理，可以直接将其纳入基于梯度的训练。我们还设计了自适应训练集，优先选取安全属性难以验证的状态。

实验表明我们的方法有效，但仍有若干局限。目前，控制器和图像生成器都要求输入为分辨率较低的灰度图像，生成器的潜在空间维度也较小。要处理高分辨率视觉输入，并将方法扩展到多模态感知，仍需进一步研究。

## 致谢（Acknowledgements）

本研究部分得到美国国家科学基金会（NSF，IIS-2214141、CCF-2403758）、美国陆军研究办公室（ARO，W911NF-25-1-0059）、美国海军研究办公室（ONR，N00014-24-1-2663）、Foresight Institute 和 Amazon 的资助。

## 参考文献（References）

文献按原文顺序排列，保留原题名与出版信息，并附中文题名便于检索。

1. Abdi, H.; Raja, G.; and Ghabcheloo, R. 2023. *Safe Control using Vision-based Control Barrier Function (V-CBF)*（使用视觉控制障碍函数实现安全控制）. In 2023 IEEE International Conference on Robotics and Automation (ICRA), 782–788.
2. Altman, E. 2021. *Constrained Markov decision processes*（约束马尔可夫决策过程）. Routledge.
3. Brock, A.; Lim, T.; Ritchie, J.; and Weston, N. 2017. *Neural Photo Editing with Introspective Adversarial Networks*（使用内省式对抗网络进行神经照片编辑）. In International Conference on Learning Representations.
4. Cai, F.; Fan, C.; and Bak, S. 2024. *Scalable surrogate verification of image-based neural network control systems using composition and unrolling*（利用组合与展开对图像输入的神经网络控制系统进行可扩展代理验证）. arXiv preprint [arXiv:2405.18554](https://arxiv.org/abs/2405.18554).
5. Dawson, C.; Qin, Z.; Gao, S.; and Fan, C. 2022. *Safe nonlinear control using robust neural lyapunov-barrier functions*（使用鲁棒神经李雅普诺夫障碍函数进行安全非线性控制）. In Conference on Robot Learning, 1724–1735. PMLR.
6. Dosovitskiy, A.; Ros, G.; Codevilla, F.; Lopez, A.; and Koltun, V. 2017. *CARLA: An Open Urban Driving Simulator*（CARLA：开放的城市驾驶仿真器）. In Conference on Robot Learning, 1–16.
7. Efraimidis, P. S.; and Spirakis, P. G. 2006. *Weighted random sampling with a reservoir*（基于蓄水池的加权随机采样）. Information Processing Letters, 97: 181–185.
8. Ehlers, R. 2017. *Formal verification of piece-wise linear feed-forward neural networks*（分段线性前馈神经网络的形式化验证）. In International Symposium Automated Technology for Verification and Analysis, 269–286.
9. Emam, Y.; Notomista, G.; Glotfelter, P.; Kira, Z.; and Egerstedt, M. 2022. *Safe reinforcement learning using robust control barrier functions*（使用鲁棒控制障碍函数进行安全强化学习）. IEEE Robotics and Automation Letters.
10. Ganai, M.; Gong, Z.; Yu, C.; Herbert, S.; and Gao, S. 2024. *Iterative Reachability Estimation for Safe Reinforcement Learning*（面向安全强化学习的迭代可达性估计）. In Neural Information Processing Systems.
11. Gehr, T.; Mirman, M.; Drachsler-Cohen, D.; Tsankov, P.; Chaudhuri, S.; and Vechev, M. 2018. *AI2: Safety and robustness certification of neural networks with abstract interpretation*（AI2：基于抽象解释的神经网络安全性和鲁棒性认证）. In IEEE Symposium on Security and Privacy, 3–18.
12. Geiger, A.; Lenz, P.; Stiller, C.; and Urtasun, R. 2013. *Vision meets robotics: The kitti dataset*（视觉与机器人相结合：KITTI 数据集）. The International Journal of Robotics Research, 32(11): 1231–1237.
13. Gowal, S.; Dvijotham, K.; Stanforth, R.; Bunel, R.; Qin, C.; Uesato, J.; Mann, T.; and Kohli, P. 2018. *On the effectiveness of interval bound propagation for training verifiably robust models*（区间界传播对训练可验证鲁棒模型的有效性）. arXiv preprint [arXiv:1810.12715](https://arxiv.org/abs/1810.12715).
14. Hsieh, C.; Li, Y.; Sun, D.; Joshi, K.; Misailovic, S.; and Mitra, S. 2022. *Verifying controllers with vision-based perception using safe approximate abstractions*（利用安全近似抽象验证采用视觉感知的控制器）. IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, 41(11): 4205–4216.
15. Huang, C.; Fan, J.; Li, W.; Chen, X.; and Zhu, Q. 2019. *Reachnn: Reachability analysis of neural-network controlled systems*（ReachNN：神经网络控制系统的可达性分析）. ACM Transactions on Embedded Computing Systems (TECS), 18(5s): 1–22.
16. Huang, X.; Kwiatkowska, M.; Wang, S.; and Wu, M. 2017. *Safety verification of deep neural networks*（深度神经网络的安全验证）. In International Conference on Computer Aided Verification, 3–29.
17. Isola, P.; Zhu, J.-Y.; Zhou, T.; and Efros, A. A. 2017. *Image-to-image translation with conditional adversarial networks*（使用条件对抗网络进行图像到图像转换）. In IEEE Conference on Computer Vision and Pattern Recognition, 1125–1134.
18. Katz, G.; Barrett, C.; Dill, D. L.; Julian, K.; and Kochenderfer, M. J. 2017. *Reluplex: An efficient SMT solver for verifying deep neural networks*（Reluplex：用于验证深度神经网络的高效 SMT 求解器）. In International Conference on Computer Aided Verification, 97–117.
19. Katz, G.; Huang, D. A.; Ibeling, D.; Julian, K.; Lazarus, C.; Lim, R.; Shah, P.; Thakoor, S.; Wu, H.; Zeljić, A.; et al. 2019. *The marabou framework for verification and analysis of deep neural networks*（用于深度神经网络验证与分析的 Marabou 框架）. In International Conference Computer Aided Verification, 443–452.
20. Katz, S. M.; Corso, A. L.; Strong, C. A.; and Kochenderfer, M. J. 2022. *Verification of image-based neural network controllers using generative models*（使用生成模型验证图像输入的神经网络控制器）. Journal of Aerospace Information Systems, 19(9): 574–584.
21. Kiran, B. R.; Sobh, I.; Talpaert, V.; Mannion, P.; Al Sallab, A. A.; Yogamani, S.; and Pérez, P. 2021. *Deep reinforcement learning for autonomous driving: A survey*（面向自动驾驶的深度强化学习综述）. IEEE Transactions on Intelligent Transportation Systems, 23(6): 4909–4926.
22. Kochdumper, N.; Krasowski, H.; Wang, X.; Bak, S.; and Althoff, M. 2023. *Provably safe reinforcement learning via action projection using reachability analysis and polynomial zonotopes*（利用可达性分析与多项式 zonotope 进行动作投影，实现可证明安全的强化学习）. IEEE Open Journal of Control Systems, 2: 79–92.
23. Kong, J.; Pfeiffer, M.; Schildbach, G.; and Borrelli, F. 2015. *Kinematic and dynamic vehicle models for autonomous driving control design*（面向自动驾驶控制设计的车辆运动学与动力学模型）. In 2015 IEEE Intelligent Vehicles Symposium (IV), 1094–1099. IEEE.
24. Laminar Research. 2011. *X-Plane Flight Simulator*（X-Plane 飞行仿真器）. [官方网站](https://www.x-plane.com/).
25. Le, N.; Rathour, V. S.; Yamazaki, K.; Luu, K.; and Savvides, M. 2022. *Deep reinforcement learning in computer vision: a comprehensive survey*（计算机视觉中的深度强化学习综述）. Artificial Intelligence Review, 1–87.
26. Mirza, M.; and Osindero, S. 2014. *Conditional Generative Adversarial Nets*（条件生成对抗网络）. ArXiv, [abs/1411.1784](https://arxiv.org/abs/1411.1784).
27. Mitra, S.; Păsăreanu, C.; Prabhakar, P.; Seshia, S. A.; Mangal, R.; Li, Y.; Watson, C.; Gopinath, D.; and Yu, H. 2024. *Formal Verification Techniques for Vision-Based Autonomous Systems–A Survey*（视觉自主系统的形式化验证技术综述）. In Principles of Verification: Cycling the Probabilistic Landscape: Essays Dedicated to Joost-Pieter Katoen on the Occasion of His 60th Birthday, Part III, 89–108. Springer.
28. Miyato, T.; Kataoka, T.; Koyama, M.; and Yoshida, Y. 2018. *Spectral Normalization for Generative Adversarial Networks*（生成对抗网络的谱归一化）. In International Conference on Learning Representations.
29. Shah, S.; Dey, D.; Lovett, C.; and Kapoor, A. 2017. *AirSim: High-Fidelity Visual and Physical Simulation for Autonomous Vehicles*（AirSim：面向自主载具的高保真视觉与物理仿真）. In Field and Service Robotics.
30. Singh, G.; Gehr, T.; Püschel, M.; and Vechev, M. 2019. *An abstract domain for certifying neural networks*（一种用于神经网络认证的抽象域）. In ACM Symposium on Principles of Programming Languages.
31. Sinha, A.; Namkoong, H.; Volpi, R.; and Duchi, J. 2017. *Certifying some distributional robustness with principled adversarial training*（通过有理论依据的对抗训练认证一定程度的分布鲁棒性）. arXiv preprint [arXiv:1710.10571](https://arxiv.org/abs/1710.10571).
32. Sun, P.; Kretzschmar, H.; Dotiwalla, X.; Chouard, A.; Patnaik, V.; Tsui, P.; Guo, J.; Zhou, Y.; Chai, Y.; Caine, B.; et al. 2020. *Scalability in perception for autonomous driving: Waymo open dataset*（自动驾驶感知的可扩展性：Waymo 开放数据集）. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2446–2454.
33. Tabbara, I.; and Sibai, H. 2024. *Learning Ensembles of Vision-based Safety Control Filters*（学习基于视觉的安全控制滤波器集成）. [arXiv:2412.02029](https://arxiv.org/abs/2412.02029).
34. Tong, M.; Dawson, C.; and Fan, C. 2023. *Enforcing safety for vision-based controllers via Control Barrier Functions and Neural Radiance Fields*（借助控制障碍函数和神经辐射场保障视觉控制器安全）. In 2023 IEEE International Conference on Robotics and Automation (ICRA), 10511–10517.
35. Wang, Y.; Zhan, S. S.; Jiao, R.; Wang, Z.; Jin, W.; Yang, Z.; Wang, Z.; Huang, C.; and Zhu, Q. 2023. *Enforcing hard constraints with soft barriers: safe reinforcement learning in unknown stochastic environments*（用软障碍落实硬约束：未知随机环境中的安全强化学习）. In International Conference on Machine Learning.
36. Wu, J.; Zhang, H.; and Vorobeychik, Y. 2024. *Verified Safe Reinforcement Learning for Neural Network Dynamic Models*（面向神经网络动力学模型的经验证安全强化学习）. In Neural Information Processing Systems.
37. Xiao, W.; Wang, T.-H.; Hasani, R.; Chahine, M.; Amini, A.; Li, X.; and Rus, D. 2023. *BarrierNet: Differentiable Control Barrier Functions for Learning of Safe Robot Control*（BarrierNet：用于学习安全机器人控制的可微控制障碍函数）. IEEE Transactions on Robotics, 39(3): 2289–2307.
38. Xu, K.; Shi, Z.; Zhang, H.; Wang, Y.; Chang, K.-W.; Huang, M.; Kailkhura, B.; Lin, X.; and Hsieh, C.-J. 2020a. *Automatic perturbation analysis for scalable certified robustness and beyond*（自动扰动分析：可扩展的鲁棒性认证及其他应用）. Advances in Neural Information Processing Systems, 33.
39. Xu, K.; Zhang, H.; Wang, S.; Wang, Y.; Jana, S.; Lin, X.; and Hsieh, C.-J. 2020b. *Fast and complete: Enabling complete neural network verification with rapid and massively parallel incomplete verifiers*（快速且完备：利用高速大规模并行的不完备验证器实现完备神经网络验证）. arXiv preprint [arXiv:2011.13824](https://arxiv.org/abs/2011.13824).
40. Yang, R.; and Mandt, S. 2023. *Lossy image compression with conditional diffusion models*（使用条件扩散模型进行有损图像压缩）. In Neural Information Processing Systems, 64971–64995.
41. Yang, Y.; and Sibai, H. 2024. *Pre-Trained Vision Models as Perception Backbones for Safety Filters in Autonomous Driving*（以预训练视觉模型作为自动驾驶安全滤波器的感知骨干）. [arXiv:2410.22585](https://arxiv.org/abs/2410.22585).
42. Yu, D.; Ma, H.; Li, S.; and Chen, J. 2022. *Reachability constrained reinforcement learning*（可达性约束强化学习）. In International Conference on Machine Learning, 25636–25655. PMLR.
43. Zhang, H.; Weng, T.-W.; Chen, P.-Y.; Hsieh, C.-J.; and Daniel, L. 2018. *Efficient Neural Network Robustness Certification with General Activation Functions*（采用通用激活函数的神经网络高效鲁棒性认证）. In Neural Information Processing Systems.

## 附录 A 实验细节（Experiment Details）

### A.1 路径跟随实验

**动力学。** 对于 X-Plane、CARLA 和实体微型城市，我们使用离散自行车模型表示车辆动力学（Kong et al. 2015）：

$$
\begin{aligned}
\dot{x} &= v\cos(\theta+\beta),\\
\dot{y} &= v\sin(\theta+\beta),\\
\dot{\theta} &= \frac{v}{l_r}\sin(\beta),\\
\dot{v} &= a,\\
\beta &= \tan^{-1}\!\left(\frac{l_r}{l_f+l_r}\tan(\delta_f)\right).
\end{aligned}
$$

其中，$x$ 和 $y$ 表示车辆位置坐标，$\theta$ 表示相对于路径的航向角，$v$ 是车速，$a$ 是加速度，$\delta_f$ 是前轮转角或等效控制输入，$\beta$ 是侧偏角，$l_f$ 和 $l_r$ 分别是从车辆质心到前轴和后轴的距离。

### A.2 AirSim 无人机控制

**动力学。** 我们按照四旋翼模型实现了标准动力学。系统状态表示为 12 维向量 $\mathbf{x}=[\mathbf{p},\boldsymbol{\phi},\mathbf{v},\boldsymbol{\omega}]^\mathsf{T}$，其中 $\mathbf{p}=[x,y,z]^\mathsf{T}$ 是位置，$\boldsymbol{\phi}=[\phi,\theta,\psi]^\mathsf{T}$ 是欧拉角（横滚角、俯仰角、偏航角），$\mathbf{v}=[v_x,v_y,v_z]^\mathsf{T}$ 是线速度，$\boldsymbol{\omega}=[\omega_x,\omega_y,\omega_z]^\mathsf{T}$ 是角速度。

连续时间动力学为

$$
\begin{aligned}
\dot{\mathbf{p}} &= \mathbf{v},\\
\dot{\mathbf{v}} &= g\mathbf{e}_3+\frac{1}{m}R(\boldsymbol{\phi})\mathbf{f},\\
\dot{\boldsymbol{\phi}} &= T(\boldsymbol{\phi})\boldsymbol{\omega},\\
\dot{\boldsymbol{\omega}} &= I^{-1}\bigl(\boldsymbol{\tau}-\boldsymbol{\omega}\times I\boldsymbol{\omega}\bigr).
\end{aligned}
$$

其中，$R(\boldsymbol{\phi})$ 是从机体坐标系到世界坐标系的旋转矩阵，$\mathbf{f}=[0,0,f_{\mathrm{total}}]^\mathsf{T}$ 是机体坐标系中的推力向量，$\boldsymbol{\tau}$ 是力矩向量，$T(\boldsymbol{\phi})$ 是从机体角速度到欧拉角变化率的变换矩阵。

系统参数为质量 $m=0.468\,\mathrm{kg}$、惯性矩阵 $I=\operatorname{diag}(4.9,4.9,8.8)\times10^{-3}\,\mathrm{kg\,m^2}$、重力加速度 $g=9.81\,\mathrm{m/s^2}$，以及最大推力 $f_{\max}=2.5mg$。仿真采用离散时间步长 $\Delta t=0.02\,\mathrm{s}$。

**奖励函数。** 我们设计了以下奖励函数：

$$
r_t=r_{\mathrm{forward}}+r_{\mathrm{alive}}+r_{\mathrm{attitude}}+r_{\mathrm{angular}}.
$$

- $r_{\mathrm{forward}}=\operatorname{clip}(v_{\mathrm{forward}},0,5)$，其中 $v_{\mathrm{forward}}$ 是无人机的前向速度。
- $r_{\mathrm{alive}}=1.0$，在每个未收到终止信号的时间步给出。
- $r_{\mathrm{attitude}}=-0.1(\phi^2+\theta^2)$，用于抑制过大的横滚角和俯仰角。
- $r_{\mathrm{angular}}=-0.05\lVert\boldsymbol{\omega}\rVert^2$，用于抑制突兀的控制动作。

终止条件包括（1）发生碰撞，（2）俯仰角或横滚角过大，阈值为 $1.2$ 弧度，（3）高度超出 $[0.2,15]$ 米。条件（3）防止智能体通过简单动作飞得过高，从而利用存活奖励。此外，过高的高度也会给生成器带来困难，因为它的训练数据没有覆盖这种情形。

## 附录 B 训练细节（Training Details）

### B.1 图像数据集

**X-Plane。** 图像生成器使用从 X-Plane 仿真器（Laminar Research 2011）采集的 20,000 个样本训练。生成器的输入为 10 维潜在变量 $z$ 和状态变量 $x=(d,\theta)$，其中 $d$ 是横向跟踪误差，$\theta$ 是航向误差。所有图像都转换为灰度，并下采样至 $8\times16$ 像素。

**CARLA。** 图像生成器使用从 CARLA 仿真器（Dosovitskiy et al. 2017）的内置地图 1–4 中采集的 20,000 个样本训练。输入为 10 维潜在变量 $z$ 和状态变量 $x=(d,\theta,x,y,z)$，其中 $d$ 是横向跟踪误差，$\theta$ 是航向误差，$x,y,z$ 是车辆在仿真器中的全局坐标。图像转换为灰度，并下采样至 $8\times16$ 像素。

**实体微型城市 F1Tenth。** 我们使用在微型城市测试平台上采集的 400 张图像，对 CARLA 图像生成器进行微调。我们为这些图像手工标注了对应的状态信息。图像同样转换为灰度，并下采样至 $8\times16$ 像素。

**AirSim。** 图像生成器使用从 AirSim 仿真器（Shah et al. 2017）AirSimNH 地图（城市社区环境）采集的 20,000 个样本训练。输入为 10 维潜在变量 $z$ 和状态变量 $x=(x,y,z,q_w,q_x,q_y,q_z)$，其中 $(x,y,z)$ 表示无人机的三维位置，$(q_w,q_x,q_y,q_z)$ 表示采用四元数形式的姿态。图像转换为灰度，并下采样至 $64\times64$ 像素。

### B.2 锚定控制器预训练

**路径跟随实验。** 在 X-Plane 和 CARLA 实验中，我们使用预先收集的 30,000 个样本预训练锚定控制器。每个样本均为图像—动作对。对于 X-Plane，我们先从仿真器提取横向跟踪误差和航向误差，再用比例控制律 $\phi=-0.74d-0.44\theta$ 计算作为真值的动作。对于 CARLA，车辆以自动驾驶模式运行时，真值动作直接取自仿真器。实体微型城市实验直接沿用 CARLA 仿真中的锚定控制器，因为在实体环境中采集足以从头训练的数据集较为困难。

**AirSim 无人机控制实验。** 锚定控制器在 AirSim 仿真器的 AirSimNH 地图中使用 PPO 算法训练。奖励函数见附录 A，详细超参数见附录 B。

### B.3 超参数

**生成器训练。** 表 1 给出了实验中训练 cGAN 生成器的超参数与设置。

**表 1｜生成器训练超参数与设置。** [原表，PDF 第 11 页](https://arxiv.org/pdf/2503.00191v2#page=11)

| 超参数或设置 | 取值 |
| --- | --- |
| 学习率 | $7\times10^{-4}\to5\times10^{-5}$ |
| 学习率调度 | 余弦 |
| 批次大小 | 128 |
| 训练轮数 | 100 |
| 潜在维度 | 10 |
| 隐藏层激活函数 | ReLU |
| 输出层激活函数 | Tanh |
| $\ell_1$ 损失权重 | 10 |
| 对抗损失权重 | 1.0 |
| 正交正则化权重 | $1\times10^{-4}$ |
| **路径跟随专用设置** | |
| 网络架构 | MLP cGAN |
| 隐藏层 | $(256)\times4$ |
| 图像分辨率 | $8\times16$ |
| **AirSim 无人机专用设置** | |
| 网络架构 | CNN cGAN |
| 图像分辨率 | $64\times64$ |
| 基础通道数 | 24 |
| 残差块数量 | 2 |
| 条件嵌入维度 | 128 |
| 权重初始化 | Xavier 均匀初始化 |
| 归一化 | BatchNorm2d |
| 上采样方法 | ConvTranspose2d |

**锚定控制器训练。** 表 2 给出了训练锚定控制器的超参数与设置。

**表 2｜锚定控制器训练超参数与设置。** [原表，PDF 第 11 页](https://arxiv.org/pdf/2503.00191v2#page=11)

| 超参数或设置 | 取值 |
| --- | --- |
| 隐藏层激活函数 | ReLU |
| 输出层激活函数 | Tanh |
| 网络架构 | MLP |
| **路径跟随** | |
| 学习率 | $5\times10^{-4}$ |
| 批次大小 | 256 |
| 训练轮数 | 200 |
| 损失函数 | 监督学习均方误差（MSE） |
| 隐藏层 | $(128,64,32,8)$ |
| **AirSim 无人机** | |
| 学习率 | $3\times10^{-4}$ |
| 预热步数 | 3,000 |
| 每次更新的步数 | 2,000 |
| 批次大小 | 128 |
| 每次更新的训练轮数 | 80 |
| 总步数 | 200,000 |
| PPO 裁剪系数 | 0.2 |
| GAE 的 $\lambda$ | 0.95 |
| 折扣因子 | 0.99 |
| 隐藏层 | $((512)\times3,100)$ |

**SPVT 训练。** 表 3 给出了 SPVT 训练的超参数与设置。无人机实验中的生成器与控制器组合模型规模更大，验证开销较高，因此每次更新只用大小为 32 的小批次来计算安全目标。

**表 3｜SPVT 训练超参数与设置。** [原表，PDF 第 11 页](https://arxiv.org/pdf/2503.00191v2#page=11)

| 超参数或设置 | 取值 |
| --- | --- |
| $\lambda_1$（性能损失权重） | 0.25 |
| $\lambda_2$（安全损失权重） | 1.0 |
| 课程学习的起始 $K$ | 4 |
| 课程学习的最终 $K$ | 10 |
| $S_A$（对抗训练集）大小 | 4,000 |
| $p$（对抗样本比例） | 初值 0.5 |
| $p$ 的步长 | 0.05 |
| **路径跟随** | |
| 学习率 | $8\times10^{-5}\to1\times10^{-5}$ |
| 学习率调度 | 余弦 |
| 批次大小 | 256 |
| 训练轮数 | 100 |
| **AirSim 无人机** | |
| 学习率 | $3\times10^{-4}$ |
| 每次更新的步数 | 1,000 |
| 批次大小 | 128 |
| 每次更新的训练轮数 | 20 |
| 总步数 | 100,000 |
| 安全损失批次大小 | 32 |
| PPO 裁剪系数 | 0.2 |
| GAE 的 $\lambda$ | 0.95 |
| 折扣因子 | 0.99 |

### B.4 计算资源

所有生成器训练、所有锚定控制器训练，以及路径跟随实验中的 SPVT 训练，均在 NVIDIA GeForce RTX 3090 或 NVIDIA GeForce 4080 Super GPU 上运行。无人机实验的 SPVT 训练使用 NVIDIA A100 80 GB GPU。

## 附录 C 更多消融实验（More Ablations）

本节首先给出生成器架构选择的补充消融结果，随后考察另外两项设计，即自适应训练数据和课程学习。

### C.1 生成器架构详解

图 7 给出了 CARLA 环境中的结果，与 X-Plane 消融实验的发现相似。我们观察到，基于扩散模型的设置下，控制器的性能显著下降，但安全概率下界与 cGAN 方案较为接近。

**图 7｜CARLA 中 cGAN 与扩散式状态到图像映射的消融对比。** 左图为控制器在 100 个回合中的性能，右图为 SPV 验证得到的安全概率界。横、纵轴与 cGAN、Diffusion 图例同图 6。 [原图，PDF 第 12 页](https://arxiv.org/pdf/2503.00191v2#page=12)

我们的方法可以通过调整公式（4）中的超参数来权衡安全性和效用。具体来说，可以增大 $\lambda_1$ 或减小 $\lambda_2$，以优先保持性能。不过，图 8 表明，在基于扩散模型的 SPVT 中，超参数的调节并不容易。

我们观察到，保持 $\lambda_2$ 与 cGAN 设置相同，仅增加 $\lambda_1$，对扩散方案的控制器性能几乎没有改善（黄色箱线图和曲线）。如果同时降低 $\lambda_2$，控制器性能开始恢复，但安全性显著下降（橙色箱线图和曲线）。绿色结果对应仅减小 $\lambda_2$ 的情形，它对控制器性能影响很小，却显著削弱了安全性。

**图 8｜CARLA 中扩散式 SPVT 控制器的超参数影响。** 上图为控制器性能，下图为 SPV 安全概率下界。图例给出五种配置：蓝色为 Diffusion $(\lambda_1,\lambda_2)=(0.25,1.0)$，黄色为 Diffusion $(1.0,1.0)$，绿色为 Diffusion $(0.25,0.1)$，橙色为 Diffusion $(1.0,0.1)$，粉色为 cGAN $(0.25,1.0)$。 [原图，PDF 第 12 页](https://arxiv.org/pdf/2503.00191v2#page=12)

我们推测，扩散式图像生成器在 SPVT 框架中的根本局限在于，即使使用当前最先进的神经网络验证工具，得到的输出界仍然过松，无法提供有效信息。训练时我们将生成器与控制器视为一个整体，但冻结生成器参数以保留已学习的状态到图像映射。因此，为计算安全损失而执行的验证，归结为在生成器输出界所限定的图像集合上验证控制器。采用扩散式图像生成器时，必须在每一步去噪中计算边界，不确定性随步骤累积，导致输出图像的边界极为宽松，无法为安全检查提供有效约束。cGAN 生成器只需一次前向传播即可输出图像，因此可以获得足够紧的输出界。

### C.2 自适应训练数据

训练过程维护一个优先队列 $S_A$，以自适应地聚焦于难以满足安全要求的初始状态（算法 1）。为评估这一设计的影响，我们在多个环境中比较了启用和禁用自适应训练数据（ATD）的 SPVT。图 9 给出了 X-Plane 和无人机任务的结果。我们观察到，ATD 显著改善了安全验证结果，同时使控制器保持了相近的性能。

**图 9｜自适应训练数据（ATD）的消融实验。** 上排为 X-Plane，下排为无人机。左图为控制器在 100 个回合中的性能，右图为 SPV 验证得到的安全概率下界。ATD 改善了安全验证结果，控制器仍保持相近的性能。图例 w/ ATD 表示使用自适应训练数据，w/o ATD 表示停用自适应训练数据。 [原图，PDF 第 12 页](https://arxiv.org/pdf/2503.00191v2#page=12)

### C.3 课程学习

我们在训练过程中采用课程学习，将验证时间范围从 $K_1=4$ 逐步增加到 $K_n=10$。为评估这一设计，我们将使用课程学习的 SPVT，与一开始就直接在 $K=10$ 下训练的变体进行比较。图 10 给出了 X-Plane 和无人机任务的结果。停用课程学习后，奖励较低且方差较大，表明训练不稳定。在较短的时间范围内，两种方法均具有较好的安全性。随着 $K$ 增大，使用课程学习的方法维持了明显更高的安全概率下界。

**图 10｜X-Plane（上排）和无人机（下排）环境中的课程学习消融实验。** 课程学习在训练中将验证时间范围从 $K=4$ 逐步增至 $K=10$，并与直接按 $K=10$ 训练的方案比较。左图为控制器在 100 个回合中的性能，右图为 SPV 验证得到的安全概率下界。结果表明，课程学习改善了训练稳定性和安全验证结果，尤其在验证时间范围较长时。图例 w/ Curric. 表示使用课程学习，w/o Curric. 表示停用课程学习。 [原图，PDF 第 13 页](https://arxiv.org/pdf/2503.00191v2#page=13)

## 术语表

| 英文或缩写 | 本文译法 | 含义 |
| --- | --- | --- |
| Vision-based control | 基于视觉的控制 | 控制器根据图像观测选择控制动作 |
| Perceptual environment | 感知环境 | $\omega$ 所表示的未观测环境变化 |
| State-to-image mapping | 状态到图像映射 | 由系统状态和环境生成图像的感知关系 |
| Proxy model | 代理模型 | 近似真实感知映射 $h$ 的模型 $g$ |
| Conditional generative adversarial network（cGAN） | 条件生成对抗网络 | 接收状态和潜在变量并输出图像的条件生成模型 |
| Conditional diffusion model | 条件扩散模型 | 由条件输入引导去噪的生成模型 |
| Latent variable / latent dimension | 潜在变量／潜在维度 | 表示环境变化的向量 $z$ 及其维数 |
| Safety specification / predicate | 安全规范／安全谓词 | 用来判定状态或状态集合是否安全的 $P$ |
| Reachable set | 可达集合 | 在动力学和控制策略下可能达到的状态集合 |
| Forward reachability analysis | 前向可达性分析 | 从初始状态出发沿动力学逐步传播可达集合 |
| $K$-reachability / verification horizon | $K$ 步可达性／验证时间范围 | 验证覆盖初始时刻至第 $K$ 个时间步 |
| Over-approximation / soundness | 过近似／可靠性 | 以包含真实集合的外部集合支持有效的安全推断 |
| Distribution-free tail bound | 无分布假设的尾部概率界 | 无须指定初始状态分布的参数形式即可使用的尾界 |
| Chernoff–Hoeffding bound | Chernoff–Hoeffding 界 | 用独立样本的验证比例构造安全概率下界 |
| Semi-Probabilistic Verification（SPV） | 半概率验证 | 对初始状态分布给出概率下界，并按最坏情况验证环境变化 |
| SPVT | 半概率验证训练 | 把可微的验证代理目标用于控制器训练 |
| $\alpha,\beta$-CROWN | $\alpha,\beta$-CROWN 验证器 | 文中用于计算神经网络输出界的验证工具 |
| Safety score / safety margin | 安全评分／安全裕度 | 与安全谓词关联的量及其相对于安全边界的裕度 |
| Safety loss | 安全损失 | 根据可达集合的界构造的可微损失 |
| Anchor controller | 锚定控制器 | 用于初始化训练并帮助保持经验性能的预训练控制器 |
| Adaptive training data（ATD） | 自适应训练数据 | 在训练中提高安全难例抽样权重的机制 |
| Weighted sampling without replacement | 无放回加权采样 | 用随机键按权重从优先队列抽取样本 |
| Curriculum learning | 课程学习 | 在训练过程中逐步扩大目标验证时间范围 |
| Cross-track error | 横向跟踪误差 | 相对参考路径或车道中心线的横向误差 |
| Nominal performance | 标称性能 | 在常规评估条件下的控制表现 |
| RL / PPO | 强化学习／近端策略优化 | 无人机锚定控制器和 SPVT 训练使用的学习形式与算法 |
| GAE | 广义优势估计 | 表 2 与表 3 所列的 PPO 优势估计设置 |
| CBF / RCBF | 控制障碍函数／鲁棒控制障碍函数 | 对状态约束施加安全条件的控制理论方法 |
| VSRL | 经验证的安全强化学习 | 通过可达性验证实现有限时间范围安全的对比方法 |
| Spectral normalization | 谱归一化 | 用于 cGAN 判别器层的训练技术 |
| Orthogonal regularization | 正交正则化 | 加到生成器训练目标中的正则项 |

## 译者注

> [!note] 译文来源
> 摘要至第 5.3 节「安全保证」前半段沿用引用对话中可读取的译文。该小节从「随后，我们检查该状态区域……」起，依据随附的 arXiv v2 原 PDF 补译至附录 C 末尾。参考文献保留原始书目信息，中文题名、术语表及本节注释据原文整理。图注及主要图例译入此文件，原图可通过对应页码链接查看。

> [!note] 概率与置信度
> 定理 2 左边的概率是针对从 $\mathcal D$ 抽取的初始状态，每个通过安全判定的初始状态都要求在第 $0$ 到第 $K$ 步覆盖所建模的最坏情况感知变化。定理中的 $1-\delta$ 针对重新抽取的 $N$ 个验证初始状态所组成的数据集。两者的随机对象不同。真实感知映射上的保证还以假设 1 为前提。

> [!note] 假设 1 与有限样本实验
> 假设 1 是对状态及感知环境的统一近似误差条件。第 5.2 节报告的是有限测试样本上，通过梯度优化得到的平均均方误差。它反映生成器对测试图像的近似能力。要把定理应用到真实系统，仍需有依据地确定模型误差界 $\epsilon$ 以及该界适用的范围。定理 1 的证明把下确界写成某个 $z$ 上达到的界，这一步可由例如 $\mathcal Z$ 紧致且 $g(s,\cdot)$ 连续来保证。

> [!note] 原文中的符号复用
> 第 2 节将 $\Omega$ 用于环境变量 $\omega$ 的分布，第 3 节又写 $\omega\in\Omega$ 以遍历允许的感知环境，译文沿用这个记号。公式（4）的左侧写 $s_0$，右侧写 $s_i$，扩散消融部分也同时使用 $s$ 与 $x$。这些符号均按原文保留。附录 A 中自行车模型的 $\beta$ 为侧偏角，第 4.3 节及第 5.3 节中的 $\beta$ 为安全阈值。$z$ 也被分别用作潜在向量和空间高度坐标。四旋翼公式中的加粗只用于区分向量与标量。

> [!note] 加权采样的公式与算法
> 第 4.3 节的正文按原文列出 $P(x_i\in S)=w_i/\sum_{j\in B}w_j$。在按随机键无放回抽取多个元素时，这个式子一般不能作为每个元素的最终边际包含概率。算法 1 第 9 行从 $S_A$ 选出 $L_A=\lfloor pL\rfloor$ 个元素，第 10 行再从 $S_0$ 凑足总批量 $L$。

> [!note] 正文与附录中的实验设置
> 第 5.1 节与表 3 分别列出不同的 SPVT 学习率和批次大小或步数。第 5.2 节将初始化描述为正交初始化，表 1 的 AirSim 专用设置则列为 Xavier 均匀初始化。译文保留两处原始记载。附录 A 的无人机仿真奖励将碰撞列为终止条件，论文第 5.3 节具体报告的无人机形式化安全属性为高度、横滚角和俯仰角约束。
