---
title: "面向基于视觉的神经网络控制系统的可证明概率安全控制器综合"
original_title: "Provably Probabilistic Safe Controller Synthesis for Vision-Based Neural Network Control Systems"
aliases:
  - "SafePVC"
authors:
  - "Qianlong Hu"
  - "Hanrui Zhao"
  - "Liqian Chen"
  - "Zhengfeng Yang"
  - "Banghu Yin"
  - "Ji Wang"
year: 2026
venue: "63rd ACM/IEEE Design Automation Conference (DAC 2026)"
doi: "10.1145/3770743.3804025"
source: "https://doi.org/10.1145/3770743.3804025"
source_language: "en"
language: "zh-CN"
license: "CC BY 4.0"
tags:
  - 论文翻译
  - 视觉控制
  - 形式化验证
  - 随机屏障证书
  - 概率安全
---

# 面向基于视觉的神经网络控制系统的可证明概率安全控制器综合

**Provably Probabilistic Safe Controller Synthesis for Vision-Based Neural Network Control Systems**

**作者：** Qianlong Hu、Hanrui Zhao、Liqian Chen、Zhengfeng Yang、Banghu Yin、Ji Wang

**作者单位：**

1. 中国长沙，国防科技大学计算机科学与技术学院
2. 中国上海，华东师范大学上海市可信计算重点实验室

**发表会议：** 第63届 ACM/IEEE 设计自动化大会（DAC 2026），2026年7月26日至29日，美国加利福尼亚州长滩。

**DOI：** <https://doi.org/10.1145/3770743.3804025>

> 本笔记沿用引用对话中可读取的中文译文，并从第 4.2 节末句起依据上传的 7 页论文补齐。图 1 至图 4 裁自该论文，图注为中文译文。中英文术语表附在文末。

---

## 目录

- [[#摘要（Abstract）]]
- [[#1. 引言（Introduction）]]
- [[#2. 预备知识（Preliminaries）]]
  - [[#假设 1（Assumption 1）]]
  - [[#定义 2.1 概率安全性（Probabilistic Safety）]]
  - [[#定理 2.2（Theorem 2.2）]]
- [[#3. 可证明概率安全控制器综合框架]]
  - [[#图 1 SafePVC 的整体工作流程]]
  - [[#3.1 可验证闭环系统的构建]]
    - [[#（1）基于 cGAN 的感知模型]]
    - [[#（2）具有 Lipschitz 正则化的 MLP 蒸馏]]
    - [[#（3）基于 PPO 的视觉控制器训练]]
    - [[#备注 1 数据驱动的扰动估计]]
  - [[#3.2 随机屏障证书指导的可证明概率安全控制器综合]]
    - [[#3.2.1 神经网络随机屏障证书综合]]
      - [[#定理 3.1（Theorem 3.1）]]
      - [[#定理 3.1 的证明（Proof）]]
    - [[#3.2.2 SBC 指导的控制器策略综合]]
    - [[#备注 2 交替优化]]
  - [[#3.3 整体算法（Overall Algorithm）]]
    - [[#算法 1 SafePVC 概率安全视觉控制器]]
- [[#4. 实验（Experiments）]]
  - [[#4.1 实验设置（Experiment Setup）]]
    - [[#（1）X-Plane11 轨迹跟踪]]
    - [[#（2）CARLA 紧急制动]]
  - [[#4.2 感知模型的训练]]
    - [[#图 2 感知模型近似结果对比]]
  - [[#4.3 SafePVC 的性能评估]]
    - [[#表 1 可验证的安全概率下界]]
    - [[#图 3 综合得到的随机屏障证书]]
    - [[#图 4 不同扰动强度下的最大可验证安全概率]]
- [[#5. 结论（Conclusion）]]
- [[#参考文献]]
- [[#中英文术语表]]

## 摘要（Abstract）

非线性系统在安全关键领域中的广泛应用，要求控制器具备安全性保证。然而，基于视觉的控制依赖于高维图像，这使得不确定性条件下的决策过程和形式化安全分析都变得更加复杂。

本文提出了一种面向基于视觉的神经网络控制系统的可证明安全控制器综合方法。

首先，我们采用条件生成对抗网络（Conditional Generative Adversarial Network，cGAN）来近似系统状态到视觉观测之间的映射，并将其与基于强化学习的预训练相结合，从而构建一个可验证的闭环结构。

随后，利用数据驱动模型对环境扰动所引起的不确定性进行量化，并借助鞅理论指导随机屏障证书（Stochastic Barrier Certificate，SBC）的学习，从而提供严格的概率安全性界限。

此外，我们利用验证过程中产生的反例，交替优化控制器网络和证书网络，最终获得一个具有形式化可证明概率安全保证的控制器。

在广泛研究的基准测试上的实验结果表明，本文所提出的方法具有较高的效率和有效性。

**关键词：** 基于视觉的神经网络控制系统；形式化验证；鞅；随机屏障证书；强化学习。

**ACM参考文献格式：**

Qianlong Hu、Hanrui Zhao、Liqian Chen、Zhengfeng Yang、Banghu Yin 和 Ji Wang，2026。《面向基于视觉的神经网络控制系统的可证明概率安全控制器综合》。收录于第63届 ACM/IEEE 设计自动化大会（DAC ’26），2026年7月26日至29日，美国加利福尼亚州长滩。ACM，美国纽约，共7页。

## 1. 引言（Introduction）

具有强大非线性表示能力的神经网络控制系统（Neural Network Control Systems，NNCSs）\[12, 28\]，已经广泛应用于自动驾驶、机器人以及无人机等安全关键领域\[6, 18\]。

然而，神经网络（NNs）本质上容易受到扰动的影响\[3, 4\]，这引发了人们对其安全性和可靠性的担忧。基于视觉的神经网络控制系统依赖于传感器采集的高维图像\[15, 22\]，进一步引入了显著的复杂性，使得安全控制器的综合和形式化验证变得更加困难。

尽管神经网络控制系统的形式化验证已经取得了显著进展\[7, 19, 32, 36\]，但基于视觉的神经网络控制系统的验证仍处于早期阶段。

其主要挑战源于视觉感知网络的复杂性。这类网络通常采用卷积神经网络或基于 Transformer 的架构，同时，从理论上对所有可能的高维视觉输入进行推理也十分困难。

一种关键的解决方案是对视觉观测模型进行近似，使基于视觉的控制器能够将系统状态映射为图像观测，并根据这些观测确定控制动作。

现有方法通常采用条件生成对抗网络（cGANs）\[21\]对感知系统进行近似，并将 cGAN 与控制器集成为一个统一的网络。

这样便可以获得一个从显式定义的低维状态空间及潜变量到控制动作的、易于处理的映射，从而能够直接利用现有的神经网络验证技术评估基于视觉的神经网络控制系统的安全性。

然而，将传统神经网络验证方法应用于这一领域时，仍然存在明显的局限性。

例如，将 cGAN 与系统分析相结合的基于可达性的框架\[20\]，往往会产生较大的过近似误差，导致验证结果过于保守、计算成本较高，并且在多步时序推理过程中频繁出现误报。

此外，这些方法通常只能提供定性的安全性评估，无法在环境扰动条件下给出定量的安全性保证。

相比之下，基于屏障证书（Barrier Certificates，BCs）\[23\]的演绎式验证方法，能够在无限时间范围内提供形式化的安全性保证。

近年来，神经网络屏障证书方面的进展显著提高了计算效率和可扩展性\[9, 37\]，但其在基于视觉的验证问题中的应用仍然没有得到充分探索。

尽管已有一些研究尝试\[10, 33\]将基于视觉的控制器安全综合与控制屏障函数（Control Barrier Function，CBF）\[2\]相结合，但这些方法依赖于执行过程中的在线优化，因而引入了大量的计算开销，并且仍然缺乏形式化的全局安全保证。

除此之外，监督学习范式通常还存在表达能力有限以及损失函数收敛不稳定的问题。

为应对上述挑战，我们提出了一种面向基于视觉的神经网络控制系统的可证明概率安全控制器综合框架，并建立了一个能够通过形式化方法计算的安全概率下界。

该框架采用基于 cGAN 的视觉观测模型，从原始观测中近似获得系统状态。随后，利用这些估计状态，通过强化学习对高性能控制器进行预训练。

接下来，通过数据对环境扰动引起的状态扰动进行建模，并在整个策略更新过程中跟踪其变化。这就构建了一个可验证的闭环系统，支持在不确定性条件下进行形式化安全分析。

在此基础上，我们将鞅理论\[5, 13\]与随机屏障证书（SBC）\[24\]相结合，以验证系统在无限时间范围内的概率安全性，并推导出严格的安全概率下界。

为了提高计算效率，我们使用神经网络证书来构建和训练 SBC，同时利用验证过程中生成的反例，迭代优化控制器网络和候选证书，最终获得一个有效的 SBC，以及相对于该 SBC 具有可证明安全性的控制器。

据我们所知，本文的方法是首个同时利用强化学习和随机屏障证书综合高性能视觉控制器，并且能够在无界时间步范围内提供形式化概率安全界限保证的方法。

所提出的方法同时实现了较强的控制性能与高概率安全性，证明了其在基于视觉的神经网络控制系统安全控制器综合方面的有效性与实用性。

本文的主要贡献可以总结如下：

- 提出了一种面向基于视觉的神经网络控制系统的可证明概率安全控制器综合框架，能够提供形式化概率安全保证。
- 开发了一种可学习的随机屏障证书，利用鞅理论和数据驱动的扰动模型实现概率验证，并提供经过形式化认证的安全概率下界。
- 在随机屏障证书的指导下综合具有可证明安全性的控制器，并利用反例迭代优化证书网络和控制器网络，从而提高效率和实用性。

**基金资助及作者说明：**

本研究得到中国国家重点研发计划（编号：2022YFA1005101）以及湖南省自然科学基金（编号：2026JJ70102）的资助。

Qianlong Hu 和 Hanrui Zhao 对本研究作出了同等贡献。

通讯作者：Hanrui Zhao、Liqian Chen。

电子邮件：<hrzhao@nudt.edu.cn>、<lqchen@nudt.edu.cn>。

本作品采用[知识共享署名 4.0 国际许可协议（CC BY 4.0）](https://creativecommons.org/licenses/by/4.0/)授权。2026年版权归作者所有。ACM ISBN：979-8-4007-2254-7/2026/07。

---

## 2. 预备知识（Preliminaries）

我们考虑如下离散时间动力学系统：

$$
\begin{aligned}
s_{t+1}&=f(s_t,u_t),\\
o_t&=g(s_t,z_t),\\
u_t&=\pi(o_t).
\end{aligned}
$$

其初始状态为：

$$
s_0\in S_0.
$$

其中：

- $f:S\times U\rightarrow S$ 表示系统动力学；
- $S\subseteq\mathbb R^m$ 表示连续状态空间；
- $U\subseteq\mathbb R^n$ 表示控制动作空间；
- $s_t$ 和 $u_t$ 分别表示时间步 $t$ 时的系统状态和控制输入；
- $g:S\times Z\rightarrow O$ 表示观测过程的映射；
- $z_t\in Z$ 表示未被观测到的环境扰动；
- $Z\subseteq\mathbb R^p$ 表示扰动空间；
- $o_t\in O$ 表示相应的视觉观测；
- $O\subseteq\mathbb R^{H\times W}$ 表示由 $H\times W$ 的灰度图像组成的观测空间。

策略

$$
\pi:O\rightarrow U
$$

表示一种基于视觉的控制机制，它将观测 $o_t$ 映射为控制动作 $u_t$。

在这一建模形式中，$m,n,p\in\mathbb N$ 分别表示相应空间的维度，而 $H,W\in\mathbb N$ 分别表示观测图像的高度和宽度。

在这一设定下，假定系统动力学 $f$ 已知，而观测函数 $g$ 和控制策略 $\pi$ 均未知。

为了获得一个易于处理的观测过程替代模型，我们采用 cGAN 来近似 $g$。该 cGAN 学习从系统状态 $s$ 和潜变量 $z$ 所组成的二元组 $(s,z)$ 到视觉观测 $o$ 的映射\[16\]。

其中，生成器在条件对抗学习框架\[14, 21\]下，利用标注了相应系统状态的图像数据集进行训练。

系统的随机性来自未观测到的环境变量 $z_t$。这一变量影响视觉观测 $o_t$，随后通过控制策略 $\pi(o_t)$ 进行传播，并最终影响闭环系统的状态演化。

为了便于开展不确定性分析，我们引入如下假设。

### 假设 1（Assumption 1）

设 $z_0$ 表示一个参考环境条件。

存在一个由系统动力学 $f$、观测函数 $g$ 和控制策略 $\pi$ 共同决定的映射：

$$
F:S\times Z\rightarrow S.
$$

对于给定的系统状态 $s\in S$ 和环境条件 $z\in Z$，系统的下一时刻状态为：

$$
s'=F(s,z).
$$

将环境变化相对于参考环境条件 $z_0$ 所引起的系统状态偏差定义为：

$$
\Delta s=F(s,z)-F(s,z_0)\in\Omega_\Delta,
$$

其中：

$$
\Omega_\Delta\subset\mathbb R^m.
$$

这里，$\Delta s$ 是一个服从博雷尔（Borel）概率测度的随机变量：

$$
\Delta s\sim\mu,\qquad
\mu\in\mathcal P(\Omega_\Delta),
$$

并且独立于当前状态 $s$。

因此，闭环系统动力学可以写为：

$$
s'=\widetilde F(s,z_0,\Delta s)
=F(s,z_0)+\Delta s,
$$

其中，$\Delta s$ 从固定的概率分布 $\mu$ 中采样得到。

基于上述假设，我们考虑一个随机离散时间系统：

$$
s_{t+1}=\widetilde F(s_t,z_0,\Delta s),
$$

其中具有博雷尔可测的状态空间：

$$
S\subseteq\mathbb R^m,
$$

初始状态集合：

$$
S_0\subseteq S,
$$

以及扰动空间：

$$
\Omega_\Delta\subseteq\mathbb R^m.
$$

我们假设 $S$ 是紧集，并且 $\widetilde F$ 是 Lipschitz 连续的，从而保证系统在随机扰动 $\Delta s$ 下的演化是良定义的。

系统轨迹定义为序列：

$$
(s_t,\Delta s)_{t\in\mathbb N_0}.
$$

该序列诱导了一个离散时间马尔可夫过程\[25\]。对于任意初始状态 $s_0\in S_0$，该过程具有相应的概率测度 $\mathbb P_{s_0}$ 和期望算子 $\mathbb E_{s_0}$。

由此，可以对概率安全问题作出如下定义。

### 定义 2.1 概率安全性（Probabilistic Safety）

设

$$
X_u\subseteq S
$$

为状态空间 $S\subseteq\mathbb R^m$ 中一个博雷尔可测的不安全状态集合。

设

$$
p\in[0,1)
$$

表示概率阈值。

我们的目标是学习一个控制策略 $\pi$，使得对于任意初始状态 $s_0\in S_0$，系统均能够以至少为 $p$ 的概率避免进入不安全集合 $X_u$。

形式化地说，我们希望找到一个满足下列条件的控制策略 $\pi$：

$$
\mathbb P_{s_0}
\left[\operatorname{Safe}(X_u)\right]
\geq p.
$$

其中：

$$
\begin{aligned}
\operatorname{Safe}(X_u)=
\big\{&(s_t,\Delta s)_{t\in\mathbb N_0}\mid\\
&\forall t\in\mathbb N_0,\ s_t\notin X_u
\big\}.
\end{aligned}
$$

它表示所有永远不会进入不安全集合 $X_u$ 的系统轨迹所组成的集合。

这里，$\mathbb P_{s_0}$ 是由初始状态 $s_0$ 和随机扰动 $\Delta s$ 共同诱导的概率测度，用于保证系统在无限时间范围内以至少为 $p$ 的概率始终处于安全区域：

$$
S\setminus X_u.
$$

为了形式化地描述此类安全保证，我们引入随机屏障证书（SBC）\[24\]，用于刻画系统状态、扰动以及安全约束之间的关系。

作为一种类似于李雅普诺夫函数的证书\[31\]，随机屏障证书能够保证所综合的控制策略在整个闭环系统演化过程中满足所期望的安全概率界限。

### 定理 2.2（Theorem 2.2）

设 $S$ 为状态空间，$S_0\subseteq S$ 为初始状态集合，$X_u\subseteq S$ 为不安全状态集合，并设

$$
p\in[0,1)
$$

为概率阈值。

如果一个连续函数

$$
B:S\rightarrow\mathbb R
$$

满足以下条件，则称其为关于 $S_0$、$X_u$ 和 $p$ 的随机屏障证书（SBC）。

**条件（i）：非负性条件**

对于任意 $s\in S$，有：

$$
\boxed{B(s)\geq0}
$$

**条件（ii）：初始状态条件**

对于任意 $s\in S_0$，有：

$$
\boxed{B(s)\leq1}
$$

**条件（iii）：不安全区域条件**

对于任意 $s\in X_u$，有：

$$
\boxed{B(s)\geq\frac{1}{1-p}}
$$

**条件（iv）：期望下降条件**

存在 $\epsilon>0$，使得对于任意满足

$$
s\in S\setminus X_u
$$

且

$$
B(s)\leq\frac{1}{1-p}
$$

的状态 $s$，均有：

$$
\boxed{
B(s)\geq
\mathbb E_{\Delta s\sim\mu}
\left[B\left(\widetilde F(s,z_0,\Delta s)\right)\right]
+\epsilon
}
$$

如果能够找到一个满足上述条件的随机屏障证书，那么系统进入不安全区域的概率可以保证小于 $1-p$。

这意味着，系统的安全概率可以保证至少为 $p$。

---

## 3. 可证明概率安全控制器综合框架

（The Framework of Provably Probabilistic Safe Controller Synthesis）

在本节中，我们提出一个名为 **SafePVC** 的闭环框架，用于为基于视觉的神经网络控制系统综合具有可证明概率安全性的控制器。

如图1所示，该框架由两个核心组件组成：观测近似器（Observation Approximator）和控制器生成器（Controller Generator）。

观测近似器提供一个显式的、便于分析处理的视觉输入模型，并利用强化学习预训练具有良好性能的控制策略。

控制器生成器利用神经网络随机屏障证书（SBC），评估这些策略在环境感知条件下的概率安全性，并使用验证过程中识别出的反例优化控制器网络。

这一迭代过程持续进行，直到获得一个配备有效 SBC 的基于视觉的深度神经网络（DNN）控制器，从而提供形式化、可证明的概率安全保证。

### 图 1 SafePVC 的整体工作流程

![图 1 SafePVC 的整体工作流程](safepvc-figures/figure-01.png)

**图 1.** SafePVC 的工作流程。左侧模块展示了观测近似器，该模块采用基于 cGAN 的状态—图像映射以及基于强化学习的预训练，构建一个具有初始控制器 $\pi_0$ 的可验证闭环系统（Verifiable Closed-loop System，VCLS）。

获得 $\pi_0$ 后，VCLS 在环境扰动条件下运行，以获得数据驱动的状态扰动分布。

随后，该分布与完整的 VCLS 一起被传递到右侧模块中的控制器生成器。

通过综合一个 SBC，对预训练控制器进行评估。该 SBC 能够在由离散化状态 $\tilde s$ 得到的扰动 $\Delta s$ 下，对控制器的概率安全性进行认证。

如果 SBC 不满足后验可行性要求，则提取反例（cex），用于交替优化控制器网络和 SBC 网络。

优化后的控制器被重新插入 VCLS 中，以更新扰动分布。

这一循环持续进行，直到同时获得一个有效的 SBC $B(s)$，以及一个具有可证明概率安全性的控制器 $\pi$。

### 3.1 可验证闭环系统的构建

（Verifiable Closed-loop System Construction）

在本小节中，我们构建一个端到端的可验证闭环控制系统，将原本难以处理的基于视觉的神经网络控制系统转换为一种适合开展形式化分析的形式。

该系统将状态 $s$ 和潜变量 $z$ 映射到基于视觉的控制策略，并对环境扰动进行定量估计。

如图1左侧模块所示，该过程由三个紧密关联的步骤组成：

1. 用于感知的条件生成模型；
2. 生成便于验证的多层感知机（MLP）模型的蒸馏过程；
3. 用于预训练鲁棒控制策略网络的强化学习模块。

#### （1）基于 cGAN 的感知模型

（cGAN-based Perception Model）

我们采用一个条件生成对抗网络（cGAN）。

其中，生成器

$$
\mathcal G(s,z)
$$

根据系统状态 $s$ 和环境扰动 $z$ 生成相应的观测，而判别器 $\mathcal D$ 则负责区分真实观测和生成观测。

该模型采用正交初始化方法，并利用如下目标函数进行预训练：

$$
\begin{aligned}
\min_{\mathcal G}\max_{\mathcal D}\quad&
\mathbb E_{(o,s)\sim p_{\mathrm{data}}}
[\log\mathcal D(o,s)]\\
&+\mathbb E_{s\sim p_s,z\sim p_z}
\left[
\log\left(1-\mathcal D(\mathcal G(s,z),s)\right)
\right].
\end{aligned}
$$

其中：

- $p_{\mathrm{data}}$ 为真实状态—观测数据对的联合概率分布；
- $p_s$ 为系统状态分布；
- $p_z$ 为环境扰动分布。

判别器通过正确分类真实样本和生成样本，最大化这一目标函数；而生成器则通过欺骗判别器，使该目标函数最小化。

#### （2）具有 Lipschitz 正则化的 MLP 蒸馏

（MLP Distillation with Lipschitz Regularization）

为了提高验证效率，我们将训练完成的 cGAN 生成器蒸馏为一个紧凑的多层感知机模型：

$$
g(s,z).
$$

给定教师模型 $\mathcal G$ 生成的成对样本，通过最小化以下蒸馏损失函数，对学生 MLP 模型进行优化：

$$
\boxed{
\mathcal L_{\mathrm{distill}}
=
\|\mathcal G(s,z)-g(s,z)\|_2^2
+\lambda_{\mathrm{lip}}\mathcal L_{\mathrm{lip}}
}
$$

其中，平方 $\ell_2$ 范数项

$$
\|\mathcal G(s,z)-g(s,z)\|_2^2
$$

用于保证两个模型输出的一致性。

而 $\mathcal L_{\mathrm{lip}}$ 是谱 Lipschitz 损失，用于控制模型 $g$ 的全局 Lipschitz 常数。

这能够保证蒸馏后的感知模型在保留 cGAN 表达能力的同时，通过有界的 Lipschitz 连续性获得可验证性。

具体而言，损失项 $\mathcal L_{\mathrm{lip}}$ 的计算方法是：首先利用幂迭代法估计每一个线性层的谱范数，然后将其与激活函数层以及批归一化（BatchNorm）层的 Lipschitz 因子相结合。

其中，批归一化层通过其缩放系数对 Lipschitz 常数产生贡献。

这种方法能够以具有理论依据的方式近似估计神经网络的全局 Lipschitz 常数。

#### （3）基于 PPO 的视觉控制器训练

（Vision-Based Controller Training with PPO）

我们采用近端策略优化（Proximal Policy Optimization，PPO）算法\[29\]训练基于视觉的控制器：

$$
\pi_\theta(a\mid o).
$$

其中，控制策略根据从感知观测

$$
o=g(s,z)
$$

中获得的状态估计结果进行决策。

PPO 的截断代理目标函数为：

$$
\begin{aligned}
L(\theta)=\widehat{\mathbb E}_t
\big[\min\big(&r_t(\theta)\widehat A_t,\\
&\operatorname{clip}
(r_t(\theta),1-\epsilon,1+\epsilon)
\widehat A_t\big)\big].
\end{aligned}
$$

其中，$\widehat{\mathbb E}_t$ 表示在各个时间步上的经验期望。

概率比率定义为：

$$
r_t(\theta)
=
\frac{\pi_\theta(a_t\mid o_t)}
{\pi_{\theta_{\mathrm{old}}}(a_t\mid o_t)}.
$$

其中，$\theta_{\mathrm{old}}$ 表示上一次更新时的策略参数，而 $\widehat A_t$ 表示优势估计量。

我们利用上述状态估计结果，并借助第三方强化学习框架\[26\]，预训练得到一个控制器 $\pi_0$。

#### 备注 1 数据驱动的扰动估计

（Remark 1: Data-Driven Disturbance Estimation）

构建闭环系统之后，我们采用一种数据驱动的方法对扰动项 $\Delta s$ 进行定量描述，以刻画环境扰动对系统动力学的影响。

对于一个给定的状态集合：

$$
\mathcal S=\{s_1,\ldots,s_{N_{\mathcal S}}\},
$$

我们为每一个状态 $s_i$ 生成 $N$ 个扰动样本，分别计算参考条件 $z_0$ 下的下一步系统状态：

$$
s'_{i,z_0},
$$

以及扰动条件 $z$ 下的下一步系统状态：

$$
s'_{i,z}.
$$

由此，将状态扰动定义为：

$$
\boxed{
\Delta s_i=s'_{i,z}-s'_{i,z_0}
}
$$

通过对所有状态和扰动样本对应的 $\Delta s$ 分布进行统计分析，我们可以获得相应的状态扰动分布。

该分布将作为后续系统验证的基础。

### 3.2 随机屏障证书指导的可证明概率安全控制器综合

（SBC-Guided Provably Probabilistic Safe Controller Synthesis）

在本节中，如图1右侧模块所示，我们首先采用定理2.2中的 SBC 条件，对先前通过强化学习获得的基于视觉的控制器 $\pi_0$ 的概率安全性进行严格验证。

随后，验证过程中发现的条件违背将触发反例引导的优化过程，从而迭代改进控制策略，直到实现由 SBC 所保证的概率安全性。

#### 3.2.1 神经网络随机屏障证书综合

（Neural SBC Synthesis）

基于已有研究表明神经网络证书构建方法具有有效性\[9, 37\]，我们采用一种学习与验证相结合的范式来构建神经网络 SBC。

我们使用神经网络 $B(s)$ 作为代理模型，通过最小化一个复合损失函数来近似候选随机屏障函数：

$$
\boxed{
\mathcal L_L=
\mathcal L_{\mathrm{dec\_L}}
+\lambda_R\mathcal L_{\mathrm{region}}
+\lambda_L\mathcal L_{\mathrm{lip\_L}}
}
$$

该损失函数被设计用于惩罚对定理2.2中各项条件的违反。

**【期望下降条件：$\mathcal L_{\mathrm{dec\_L}}$】**

（Expected Decrease Condition）

主要损失项 $\mathcal L_{\mathrm{dec\_L}}$ 实现了基于鞅理论的期望下降条件\[17\]。

该条件促使下一时刻状态的 SBC 值的条件期望严格小于当前 SBC 值经过比例缩放后的结果：

$$
\begin{aligned}
\mathcal L_{\mathrm{dec\_L}}
=\mathbb E_{s_t}\big[
\max\big(&0,\mathbb E[B(s_{t+1})\mid s_t]\\
&-\gamma B(s_t)+\epsilon
\big)\big].
\end{aligned}
$$

其中：

$$
\gamma\in(0,1],\qquad \epsilon>0,
$$

两者共同施加一个严格的下降裕量。

内部期望项通常利用蒙特卡洛采样（Monte Carlo Sampling）\[30\]进行估计。

具体而言，在给定当前状态 $s_t$ 的条件下，根据系统动力学采样得到多个下一时刻的状态 $s_{t+1}$，进而估计该期望值。

**【区域约束：$\mathcal L_{\mathrm{region}}$】**

（Region Constraints）

为了满足初始状态条件与安全性要求，损失项 $\mathcal L_{\mathrm{region}}$ 对来自初始状态集合 $S_0$ 和不安全集合 $S_u$ 的样本违反边界条件的情况进行惩罚。

此外，我们将正则化项 $\mathcal L_{\mathrm{lip\_L}}$ 纳入 $B(s)$ 的损失函数中，以约束其 Lipschitz $\ell_2$ 常数，从而便于开展定理3.1中所描述的后续验证过程。

为了形式化地检查学习得到的候选 SBC 的有效性，必须对定理2.2中的每一项 SBC 条件进行严格验证。

条件（i）可以通过适当设计神经网络架构来满足，而条件（ii）和条件（iii）则通过区间传播技术\[11, 34\]进行验证。

具体而言，我们采用目前先进的神经网络验证工具 $\alpha$-$\beta$-CROWN \[35\]，并依据所计算得到的区间界限判断相应条件是否得到满足。

对于条件（iv），我们建立如下定理。

##### 定理 3.1（Theorem 3.1）

设

$$
\widetilde F(s,z_0,\Delta s)
=f(s,\pi(g(s,z_0)))+\Delta s,
$$

并设

$$
B:S\rightarrow\mathbb R
$$

是一个 Lipschitz 连续函数，其 Lipschitz 常数为 $L_B$。

假设 $f$、$\pi$ 和 $g$ 分别具有 Lipschitz 常数：

$$
L_f,\qquad L_\pi,\qquad L_g.
$$

设 $\tau>0$ 是状态距离的上界，对于 $s,\tilde s\in S$，有：

$$
\|s-\tilde s\|_2\leq\tau.
$$

定义：

$$
\boxed{
K=\tau L_B
\left(
1+L_f\sqrt{1+(L_\pi L_g)^2}
\right)
}
$$

如果存在 $\tilde s\in S$，使得：

$$
B(\tilde s)
-\mathbb E_{\Delta s\sim\mu}
\left[
B(\widetilde F(\tilde s,z_0,\Delta s))
\right]
-K\geq\epsilon,
$$

那么，对于任意满足

$$
s\in S,\qquad
\|s-\tilde s\|_2\leq\tau
$$

的状态 $s$，我们均有：

$$
\boxed{
B(s)
-\mathbb E_{\Delta s\sim\mu}
\left[
B(\widetilde F(s,z_0,\Delta s))
\right]
\geq\epsilon
}
$$

##### 定理 3.1 的证明（Proof）

设状态 $s\in S$ 满足：

$$
\|s-\tilde s\|_2\leq\tau.
$$

由于 $B$ 是 Lipschitz 连续函数，其 Lipschitz 常数为 $L_B$，因此有：

$$
\begin{aligned}
B(s)
&\geq B(\tilde s)-L_B\|s-\tilde s\|_2\\
&\geq B(\tilde s)-\tau L_B.
\end{aligned}
\tag{1}
$$

对于期望项，利用 $B$、$f$、$\pi$ 和 $g$ 的 Lipschitz 性质，以及它们相应的 Lipschitz 常数 $L_B$、$L_f$、$L_\pi$ 和 $L_g$，我们可以得到：

$$
\begin{aligned}
&\mathbb E_{\Delta s\sim\mu}
[B(\widetilde F(s,z_0,\Delta s))]\\
={}&\mathbb E_{\Delta s\sim\mu}
[B(f(s,\pi(g(s,z_0)))+\Delta s)].
\end{aligned}
$$

进一步有：

$$
\begin{aligned}
&\mathbb E_{\Delta s\sim\mu}
[B(\widetilde F(s,z_0,\Delta s))]\\
\leq{}&
\mathbb E_{\Delta s\sim\mu}
[B(f(\tilde s,\pi(g(\tilde s,z_0)))+\Delta s)]\\
&+L_B\|f(s,\pi(g(s,z_0)))\\
&\qquad-f(\tilde s,\pi(g(\tilde s,z_0)))\|_2.
\end{aligned}
$$

因此：

$$
\begin{aligned}
&\mathbb E_{\Delta s\sim\mu}
[B(\widetilde F(s,z_0,\Delta s))]\\
\leq{}&
\mathbb E_{\Delta s\sim\mu}
[B(\widetilde F(\tilde s,z_0,\Delta s))]\\
&+L_BL_f
\sqrt{\begin{aligned}
&\|s-\tilde s\|_2^2\\
&+\|\pi(g(s,z_0))-\pi(g(\tilde s,z_0))\|_2^2
\end{aligned}}.
\end{aligned}
$$

最终得到：

$$
\begin{aligned}
&\mathbb E_{\Delta s\sim\mu}
[B(\widetilde F(s,z_0,\Delta s))]\\
\leq{}&
\mathbb E_{\Delta s\sim\mu}
[B(\widetilde F(\tilde s,z_0,\Delta s))]\\
&+\tau L_BL_f\sqrt{1+(L_\pi L_g)^2}.
\end{aligned}
\tag{2}
$$

将公式（1）和公式（2）相结合，可以得到：

$$
\begin{aligned}
&B(s)-\mathbb E_{\Delta s\sim\mu}
[B(\widetilde F(s,z_0,\Delta s))]\\
\geq{}&
B(\tilde s)-\mathbb E_{\Delta s\sim\mu}
[B(\widetilde F(\tilde s,z_0,\Delta s))]\\
&-\tau L_B
\left(1+L_f\sqrt{1+(L_\pi L_g)^2}\right)\\
={}&B(\tilde s)
-\mathbb E_{\Delta s\sim\mu}
[B(\widetilde F(\tilde s,z_0,\Delta s))]
-K.
\end{aligned}
\tag{3}
$$

根据定理中的假设：

$$
B(\tilde s)
-\mathbb E_{\Delta s\sim\mu}
[B(\widetilde F(\tilde s,z_0,\Delta s))]
-K\geq\epsilon.
$$

因此有：

$$
B(s)-\mathbb E_{\Delta s\sim\mu}
[B(\widetilde F(s,z_0,\Delta s))]
\geq\epsilon.
$$

证毕。 $\square$

#### 3.2.2 SBC 指导的控制器策略综合

（SBC-Guided Controller Policy Synthesis）

在遵守鲁棒性约束和行为约束的同时，对控制策略 $\pi$ 进行优化，使其尽可能充分地满足相对于当前候选 SBC $B(s)$ 的期望下降条件。

控制器的损失函数 $\mathcal L_P$ 定义为：

$$
\boxed{
\mathcal L_P=
\mathcal L_{\mathrm{dec\_P}}
+\lambda_P\mathcal L_{\mathrm{lip\_P}}
+\lambda_M\mathcal L_{\mathrm{mse}}
}
$$

**【下降最大化：$\mathcal L_{\mathrm{dec\_P}}$】**

（Decrease Maximization）

损失项 $\mathcal L_{\mathrm{dec\_P}}$ 与 $\mathcal L_{\mathrm{dec\_L}}$ 具有相同的基于鞅理论的损失结构。

当验证失败时，策略 $\pi$ 收集验证过程中生成的反例，并据此计算该损失。

随后，通过最小化这一损失对控制策略进行更新，从而促使控制器选择能够使 SBC 值产生更大期望下降量的控制动作。

**【Lipschitz 正则化：$\mathcal L_{\mathrm{lip\_P}}$】**

（Lipschitz Regularization）

损失项 $\mathcal L_{\mathrm{lip\_P}}$ 对控制器网络关于其输入的局部 Lipschitz $\ell_2$ 常数进行约束。

根据定理3.1的要求，这种正则化方法能够增强控制策略的平滑性，并提高策略抵抗输入扰动的鲁棒性。

为了在安全性和控制性能之间取得平衡，我们引入一个行为相似性约束 $\mathcal L_{\mathrm{mse}}$，用于惩罚当前控制策略相对于预训练基准策略 $\pi_0$ 的偏离：

$$
\boxed{
\mathcal L_{\mathrm{mse}}
=
\mathbb E_o
\left[
\|\pi(o)-\pi_0(o)\|_2^2
\right]
}
$$

#### 备注 2 交替优化

（Remark 2: Alternating Optimization）

为了提高控制器网络和 SBC 网络的训练效率及收敛性，综合过程采用一种交替优化方案。

具体而言，该过程在以下两个步骤之间反复迭代。

**SBC 更新（固定 $\pi$）：**

通过最小化损失函数 $\mathcal L_L$，优化 SBC 的参数，从而为当前控制策略获得更加紧致的概率安全界限。

**策略更新（固定 $B$）：**

通过最小化损失函数 $\mathcal L_P$，优化控制策略的参数，引导控制器产生满足当前 SBC 所建立的概率安全约束的控制动作。

这种交替优化方案建立了一种相互促进的关系：

SBC 对控制策略的安全性进行认证，而控制策略则不断得到优化，以满足越来越严格的安全条件。

与采用监督学习同时训练控制器和屏障函数的方法相比，例如基于 CBF 的方法\[1, 33\]，本文提出的方法具有更高的训练效率和更快的收敛速度。

### 3.3 整体算法（Overall Algorithm）

在本节中，我们通过算法1对名为 SafePVC 的综合过程进行总结。

该算法用于为基于视觉的神经网络控制系统综合具有可证明概率安全性的控制器。

#### 算法 1 SafePVC 概率安全视觉控制器

**输入（Require）：**

数据集：

$$
D=\{(s_i,o_i)\},
$$

系统动力学：

$$
f,
$$

潜变量：

$$
z\sim U[-1,1],
$$

以及离散化的系统状态空间：

$$
S.
$$

**输出（Ensure）：**

随机屏障证书 $B(s)$ 和控制器网络 $\pi$。

~~~text
01  G ← cGAN(D, z)
02  g ← Distill(G)
03  π₀ ← InitController()
04  π₀ ← PPO(π₀, f, S), π ← π₀
05  VCLS ← Concat(g, π₀)
06  B(s) ← InitSBC()
07  Δs ← Distribution_Estimation(VCLS, f, z₀, z, S)
08  iters ← 0
09  while (B(s), VCLS, z₀, Δs, S) 不满足定理 2.2 do
10      收集验证过程中遇到的反例 Cexs
11      SBC ← Update_B(s)(B(s), Loss_B(s)(Cexs))
12      if iters mod m == 0 then
13          π ← Update_π(π, Loss_π(Cexs))
14          Δs ← Distribution_Estimation(VCLS, f, z₀, z, S)
15      end if
16      iters ← iters + 1
17  end while
18  return B(s), π
~~~

在算法1中，第1至2行对应观测模型的训练与蒸馏过程。

第3至4行描述采用 PPO 算法对控制器进行预训练的过程。

第5行将观测模型与控制器网络进行集成，从而构建完整的可验证闭环系统（VCLS）。

第7行计算当前 VCLS 结构和环境扰动条件下的状态扰动分布。

第9行判断当前的 VCLS 和 SBC 是否满足预先定义的安全约束。

最后，第10至15行描述了由反例引导的 SBC 网络与控制器网络之间的交替训练过程。

该过程迭代地改进安全验证和控制性能。

---

## 4. 实验（Experiments）

在本节中，我们在两个仿真环境中对所提出的工具 SafePVC 进行评估：

- X-Plane 11 飞行模拟器\[27\]；
- CARLA 自动驾驶模拟器\[8\]。

对于这两个基准测试，首先利用所提出的基于 cGAN 的、具有 Lipschitz 正则化的 MLP 蒸馏技术构建可验证闭环系统。

随后，开展两项消融研究，分别评估：

1. 基于 SBC 验证引导的控制器训练方法的有效性；
2. 在不同扰动强度下，控制器经过认证的概率安全下界所体现的算法鲁棒性。

所有实验均在一台运行 Windows 11 操作系统的计算机上进行。

其硬件配置为32 GB内存，以及主频为3.2 GHz的 AMD Ryzen 7 5800H CPU。

源代码和更多实验细节可以通过以下链接获取：

<https://github.com/QLong01/artical>

### 4.1 实验设置（Experiment Setup）

#### （1）X-Plane11 轨迹跟踪

（X-Plane11 Trajectory Tracking）

该任务评估飞机沿预定义路径进行地面滑行的能力，要求控制器保持稳定性，并准确遵循轨迹约束。

系统动力学由如下离散时间方程描述：

$$
\boxed{
p_{k+1}=p_k+v\Delta t\sin\theta_k
}
$$

$$
\boxed{
\theta_{k+1}
=\theta_k+\frac{v}{L}\Delta t\tan\phi_k
}
$$

其中，飞机的状态由其横向偏差 $p$ 和航向角偏差 $\theta$ 定义：

$$
p\in[-11,11]\ \mathrm m,
$$

$$
\theta\in[-30,30]^\circ.
$$

各参数分别为：

| 参数 | 数值 | 含义 |
|--------|--------|--------|
| $v$ | 5 m/s | 飞机地面滑行速度 |
| $\Delta t$ | 0.05 s | 控制器更新周期 |
| $L$ | 5 m | 轴距 |
| $p$ | −11 至 11 m | 横向偏差 |
| $\theta$ | −30° 至 30° | 航向角偏差 |

其中，$\phi_k$ 为飞机的控制信号。

#### （2）CARLA 紧急制动

（CARLA Emergency Braking）

该任务要求车辆尽可能快速地接近目标点，同时保证车辆在到达指定距离之前，其速度能够降低至安全阈值以下。

系统动力学由如下离散时间方程描述：

$$
\boxed{
d_{k+1}=d_k-v_k\Delta t
}
$$

$$
\boxed{
v_{k+1}=v_k-a_k\Delta t
}
$$

其中，车辆状态由其与目标地点之间的距离 $d$ 以及当前速度 $v$ 进行定义：

$$
d\in[5,16]\ \mathrm m,
$$

$$
v\in[0,3]\ \mathrm{m/s}.
$$

参数

$$
\Delta t=0.05\ \mathrm s
$$

表示控制器的更新周期。

| 参数 | 数值 | 含义 |
|--------|--------|--------|
| $d$ | 5 至 16 m | 车辆与目标地点的距离 |
| $v$ | 0 至 3 m/s | 车辆当前速度 |
| $\Delta t$ | 0.05 s | 控制器更新周期 |

其中，$a_k$ 为车辆的控制信号。

此外，飞机的控制信号 $\phi_k$ 和车辆的控制信号 $a_k$ 均由一个基于图像的控制器生成。

该控制器首先根据感知模块提供的图像估计系统状态，其中感知模块用于近似实际系统。随后，通过深度神经网络（DNN）计算相应的控制动作。

在实验的预训练阶段，DNN 控制器采用 PPO 强化学习算法进行训练。

超参数设置如下：

| 超参数 | 数值 |
|--------|--------|
| 学习率（Learning Rate） | $3\times10^{-4}$ |
| 批大小（Batch Size） | 64 |
| 训练步数（Training Steps） | 200,000 |

### 4.2 感知模型的训练

（Training of the Perception Model）

我们采用第3.1节中介绍的方法进行感知模型训练。

在 X-Plane11 和 CARLA 两个仿真环境中，潜变量均服从均匀分布：

$$
z\sim U[-1,1].
$$

潜变量 $z$ 的维度分别设置为2和4。

相应地，模型所生成的灰度图像分辨率分别为：

$$
8\times16
$$

和

$$
32\times32.
$$

为了使 cGAN 能够学习环境感知过程，我们分别在 X-Plane11 和 CARLA 环境中，在指定的时间区间内收集10,000组和400组状态—图像数据对，随后对图像进行下采样处理。

在实验过程中，我们观察到，利用小规模数据集训练 cGAN 会导致模式崩塌（Mode Collapse）。

在这种情况下，对 MLP 进行监督式微调能够获得更好的结果。

如图 2 所示，本文提出的观测模型能够有效学习从系统状态到环境感知观测的映射。

#### 图 2 感知模型近似结果对比

![图 2 感知模型近似结果对比](safepvc-figures/figure-02.png)

**图 2.** X-Plane11（左）和 CARLA（右）仿真环境中的感知模型近似结果对比。每组从上到下展示原始输入、下采样图像和生成的灰度图像。相应的状态参数标在图像上方，包括距离 $d$（米）和航向角 $\theta$（度）。

### 4.3 SafePVC 的性能评估

现有基线方法通常在有限时域内衡量控制器的安全性，难以确保随机系统在无限或较长时域内的可靠安全性。本节评估本文方法在这类长时域场景中的实际效果。

#### 表 1 可验证的安全概率下界

| 基准任务 | 固定控制器 | 验证引导的联合更新 | 验证引导的交替更新 |
| --- | ---: | ---: | ---: |
| X-Plane11 轨迹跟踪 | 84.9%（40 次迭代） | OT | 92.1%（35 次迭代） |
| CARLA 紧急制动 | 72.6%（100 次迭代） | OT | 94.2%（100 次迭代） |

具体而言，我们首先通过消融研究，评估验证引导训练方法提供安全保证的效果。在冻结感知模型参数并预训练 DNN 策略网络的条件下，我们比较两种 SBC 综合设置。一种是在后续训练中使用验证反例，另一种是固定策略网络参数。对于采用反例的设置，我们将本文方法与文献\[38\]的方法进行比较。文献\[38\]使用联合损失函数，同步更新屏障函数和学习网络。本文的验证引导训练采用交替优化，每训练屏障函数 10 轮，就更新策略网络参数 1 轮。屏障函数和策略网络的学习率分别设为 $1\times10^{-3}$ 和 $5\times10^{-3}$。实验结果见表 1，综合得到的 SBC 如图 3 所示。

表 1 显示，固定控制器能够提供中等水平的安全保证。联合更新方案在 100 次迭代内未收敛，表中以「OT」标记，这表明同时更新两个网络可能带来不稳定性。本文报告，验证引导的交替优化能够以较少的迭代获得更高的可验证安全下界。这些结果表明，交替更新能够有效利用反例来改进学得的 SBC，所得安全保证比固定控制器和联合更新两种方案更可靠。

#### 图 3 综合得到的随机屏障证书

![图 3 综合得到的随机屏障证书](safepvc-figures/figure-03.png)

**图 3.** 验证引导训练下综合得到的 SBC 的可视化结果。左图为 X-Plane11 轨迹跟踪，右图为 CARLA 紧急制动。

#### 图 4 不同扰动强度下的最大可验证安全概率

![图 4 不同扰动强度下的最大可验证安全概率](safepvc-figures/figure-04.png)

**图 4.** 不同扰动条件下，最大可验证安全概率随训练步数的变化。左图为 X-Plane11 轨迹跟踪，右图为 CARLA 紧急制动。

随后，我们详细分析了控制器在不同状态扰动下的安全保证，如图 4 所示。该实验在状态层面直接施加扰动，跳过了对真实环境扰动的系统级网络分析。我们将状态扰动建模为人工指定范围内的均匀分布，以近似潜在的极端与不利条件。扰动幅度按状态空间各维度跨度的百分比设置。我们计算了多种扰动幅度下控制器的安全概率，以近似评估算法在不同扰动强度下的鲁棒性。

## 5. 结论（Conclusion）

本文提出了一个面向基于视觉的神经网络控制系统的可证明概率安全控制器综合框架。该框架利用基于 cGAN 的视觉观测模型和强化学习来预训练高性能控制策略，同时刻画环境扰动所引发的状态扰动。在鞅理论指导下，随机屏障证书在无界时域内提供形式化的概率安全保证。反例引导的优化进一步改进了控制器网络和证书网络。基准任务上的实验验证了该方法的有效性、可扩展性和鲁棒性。

未来，我们计划探索分辨率更高的图像生成技术，以刻画更复杂的环境潜变量，从而能够验证基于视觉的神经网络控制系统的更多类型属性，并综合相应的控制器。

## 参考文献

书目信息、排列顺序和编号沿用原文。每条末附题名中译。

[1] Hossein Abdi, Golnaz Raja, and Reza Ghabcheloo. 2023. Safe control using vision-based control barrier function (V-CBF). In *IEEE International Conference on Robotics and Automation*. IEEE, 782–788.  
题名中译《使用基于视觉的控制屏障函数（V-CBF）实现安全控制》

[2] Aaron D Ames, Samuel Coogan, Magnus Egerstedt, Gennaro Notomista, Koushil Sreenath, and Paulo Tabuada. 2019. Control barrier functions: Theory and applications. In *2019 18th European Control Conference (ECC)*. IEEE, 3420–3431.  
题名中译《控制屏障函数的理论与应用》

[3] Adith Boloor, Karthik Garimella, Xin He, Christopher Gill, Yevgeniy Vorobeychik, and Xuan Zhang. 2020. Attacking vision-based perception in end-to-end autonomous driving models. *Journal of Systems Architecture* 110 (2020), 101766.  
题名中译《针对端到端自动驾驶模型中视觉感知的攻击》

[4] Feiyang Cai, Jiani Li, and Xenofon Koutsoukos. 2020. Detecting adversarial examples in learning-enabled cyber-physical systems using variational autoencoder for regression. In *2020 IEEE Security and Privacy Workshops (SPW)*. IEEE, 208–214.  
题名中译《使用变分自编码器回归检测学习型信息物理系统中的对抗样本》

[5] Aleksandar Chakarov and Sriram Sankaranarayanan. 2013. Probabilistic program analysis with martingales. In *International Conference on Computer Aided Verification*. Springer, 511–526.  
题名中译《基于鞅的概率程序分析》

[6] Chenyi Chen, Ari Seff, Alain Kornhauser, and Jianxiong Xiao. 2015. Deepdriving: Learning affordance for direct perception in autonomous driving. In *Proceedings of the IEEE International Conference on Computer Vision*. 2722–2730.  
题名中译《DeepDriving：面向自动驾驶直接感知的可供性学习》

[7] Liqian Chen, Yuan Zhou, and Ji Wang. 2025. Verifying Neural Network Controlled Systems by Combining Taylor Models. In *Engineering of Complex Computer Systems: 29th International Conference, ICECCS 2025, Hangzhou, China, July 2–4, 2025, Proceedings*. Springer Nature, 358.  
题名中译《结合泰勒模型验证神经网络控制系统》

[8] Alexey Dosovitskiy, German Ros, Felipe Codevilla, Antonio Lopez, and Vladlen Koltun. 2017. CARLA: An open urban driving simulator. In *Conference on Robot Learning*. PMLR, 1–16.  
题名中译《CARLA：开放的城市驾驶仿真器》

[9] Alec Edwards, Andrea Peruffo, and Alessandro Abate. 2024. Fossil 2.0: Formal certificate synthesis for the verification and control of dynamical models. In *Proceedings of the 27th ACM International Conference on Hybrid Systems: Computation and Control*. 1–10.  
题名中译《Fossil 2.0：面向动力学模型验证与控制的形式化证书综合》

[10] Yousef Emam, Gennaro Notomista, Paul Glotfelter, Zsolt Kira, and Magnus Egerstedt. 2022. Safe reinforcement learning using robust control barrier functions. *IEEE Robotics and Automation Letters* 10, 3 (2022), 2886–2893.  
题名中译《使用鲁棒控制屏障函数实现安全强化学习》

[11] Sven Gowal, Krishnamurthy Dvijotham, Robert Stanforth, Rudy Bunel, Chongli Qin, Jonathan Uesato, Relja Arandjelovic, Timothy Mann, and Pushmeet Kohli. 2018. On the effectiveness of interval bound propagation for training verifiably robust models. *arXiv preprint arXiv:1810.12715* (2018).  
题名中译《论区间界传播对可验证鲁棒模型训练的有效性》

[12] Martin T Hagan, Howard B Demuth, and Orlando De Jesús. 2002. An introduction to the use of neural networks in control systems. *International Journal of Robust and Nonlinear Control: IFAC-Affiliated Journal* 12, 11 (2002), 959–985.  
题名中译《神经网络在控制系统中的应用导论》

[13] Wassily Hoeffding. 1963. Probability inequalities for sums of bounded random variables. *Journal of the American Statistical Association* 58, 301 (1963), 13–30.  
题名中译《有界随机变量之和的概率不等式》

[14] Phillip Isola, Jun-Yan Zhu, Tinghui Zhou, and Alexei A Efros. 2017. Image-to-image translation with conditional adversarial networks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*. 1125–1134.  
题名中译《使用条件对抗网络进行图像到图像的转换》

[15] Ismet Burak Kadron, Divya Gopinath, Corina S Păsăreanu, and Huafeng Yu. 2021. Case study: Analysis of autonomous center line tracking neural networks. In *International Workshop on Numerical Software Verification*. Springer, 104–121.  
题名中译《案例研究：自主中心线跟踪神经网络分析》

[16] Sydney M Katz, Anthony L Corso, Christopher A Strong, and Mykel J Kochenderfer. 2022. Verification of image-based neural network controllers using generative models. *Journal of Aerospace Information Systems* 19, 9 (2022), 574–584.  
题名中译《使用生成模型验证基于图像的神经网络控制器》

[17] Mathias Lechner, Krishnendu Chatterjee, and Thomas A Henzinger. 2022. Stability verification in stochastic control systems via neural network supermartingales. In *Proceedings of the AAAI Conference on Artificial Intelligence*, Vol. 36. 7326–7336.  
题名中译《使用神经网络上鞅验证随机控制系统的稳定性》

[18] Sergey Levine, Peter Pastor, Alex Krizhevsky, Julian Ibarz, and Deirdre Quillen. 2018. Learning hand-eye coordination for robotic grasping with deep learning and large-scale data collection. *The International Journal of Robotics Research* 37, 4–5 (2018), 421–436.  
题名中译《利用深度学习和大规模数据采集学习机器人抓取的手眼协调》

[19] Diego Manzanas Lopez, Sung Woo Choi, Hoang-Dung Tran, and Taylor T Johnson. 2023. NNV 2.0: The neural network verification tool. In *International Conference on Computer Aided Verification*. Springer, 397–412.  
题名中译《NNV 2.0：神经网络验证工具》

[20] Xinhang Ma, Junlin Wu, Hussein Sibai, Yiannis Kantaros, and Yevgeniy Vorobeychik. 2025. Learning Vision-Based Neural Network Controllers with Semi-Probabilistic Safety Guarantees. *arXiv preprint arXiv:2503.00191* (2025).  
题名中译《学习具有半概率安全保证的视觉神经网络控制器》

[21] Mehdi Mirza and Simon Osindero. 2014. Conditional generative adversarial nets. *arXiv preprint arXiv:1411.1784* (2014).  
题名中译《条件生成对抗网络》

[22] Jose Maurıcio ST Motta, Guilherme C De Carvalho, and RS McMaster. 2001. Robot calibration using a 3D vision-based measurement system with a single camera. *Robotics and Computer-Integrated Manufacturing* 17, 6 (2001), 487–497.  
题名中译《使用单摄像机三维视觉测量系统进行机器人标定》

[23] Stephen Prajna and Ali Jadbabaie. 2004. Safety verification of hybrid systems using barrier certificates. In *International Workshop on Hybrid Systems: Computation and Control*. Springer, 477–492.  
题名中译《使用屏障证书验证混杂系统的安全性》

[24] Stephen Prajna, Ali Jadbabaie, and George J Pappas. 2004. Stochastic safety verification using barrier certificates. In *2004 43rd IEEE Conference on Decision and Control (CDC) (IEEE Cat. No. 04CH37601)*, Vol. 1. IEEE, 929–934.  
题名中译《使用屏障证书进行随机安全性验证》

[25] Martin L Puterman. 2014. *Markov decision processes: discrete stochastic dynamic programming*. John Wiley & Sons.  
题名中译《马尔可夫决策过程：离散随机动态规划》

[26] Antonin Raffin, Ashley Hill, Adam Gleave, Anssi Kanervisto, Maximilian Ernestus, and Noah Dormann. 2021. Stable-baselines3: Reliable reinforcement learning implementations. *Journal of Machine Learning Research* 22, 268 (2021), 1–8.  
题名中译《Stable-Baselines3：可靠的强化学习算法实现》

[27] Laminar Research. 2017. X-Plane Flight Simulator. [X-Plane](https://www.x-plane.com).  
题名中译《X-Plane 飞行仿真器》

[28] Jagannathan Sarangapani. 2018. *Neural network control of nonlinear discrete-time systems*. CRC Press.  
题名中译《非线性离散时间系统的神经网络控制》

[29] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. 2017. Proximal Policy Optimization Algorithms. arXiv:1707.06347 \[cs.LG\]. [arXiv](https://arxiv.org/abs/1707.06347).  
题名中译《近端策略优化算法》

[30] Alexander Shapiro. 2003. Monte Carlo sampling methods. *Handbooks in Operations Research and Management Science* 10 (2003), 353–425.  
题名中译《蒙特卡洛采样方法》

[31] Zhikun She, Dan Song, and Meilun Li. 2015. Safety verification of hybrid systems using certified multiple Lyapunov-like functions. In *International Workshop on Computer Algebra in Scientific Computing*. Springer, 440–456.  
题名中译《使用经认证的多个类李雅普诺夫函数验证混杂系统的安全性》

[32] Xinyu Wang, Liqian Chen, Zengyu Liu, Minghao Li, and Banghu Yin. 2025. Verifying Neural Network Controlled Systems by Combining Forward and Backward Reachability Analysis. In *2025 25th International Conference on Software Quality, Reliability and Security (QRS)*. IEEE, 315–326.  
题名中译《结合前向和后向可达性分析验证神经网络控制系统》

[33] Wei Xiao, Tsun-Hsuan Wang, Makram Chahine, Alexander Amini, Ramin Hasani, and Daniela Rus. 2022. Differentiable control barrier functions for vision-based end-to-end autonomous driving. *arXiv preprint arXiv:2203.02401* (2022).  
题名中译《面向基于视觉的端到端自动驾驶的可微控制屏障函数》

[34] Kaidi Xu, Zhouxing Shi, Huan Zhang, Yihan Wang, Kai-Wei Chang, Minlie Huang, Bhavya Kailkhura, Xue Lin, and Cho-Jui Hsieh. 2020. Automatic perturbation analysis for scalable certified robustness and beyond. *Advances in Neural Information Processing Systems* 33 (2020), 1129–1141.  
题名中译《面向可扩展鲁棒性认证及其他任务的自动扰动分析》

[35] Huan Zhang, Shiqi Wang, Kaidi Xu, Linyi Li, Bo Li, Suman Jana, Cho-Jui Hsieh, and J Zico Kolter. 2022. General cutting planes for bound-propagation-based neural network verification. *Advances in Neural Information Processing Systems* 35 (2022), 1656–1670.  
题名中译《面向基于界传播的神经网络验证的通用割平面》

[36] Huan Zhang, Tsui-Wei Weng, Pin-Yu Chen, Cho-Jui Hsieh, and Luca Daniel. 2018. Efficient neural network robustness certification with general activation functions. *Advances in Neural Information Processing Systems* 31 (2018).  
题名中译《适用于一般激活函数的高效神经网络鲁棒性认证》

[37] Hanrui Zhao, Niuniu Qi, Lydia Dehbi, Xia Zeng, and Zhengfeng Yang. 2023. Formal synthesis of neural barrier certificates for continuous systems via counterexample guided learning. *ACM Transactions on Embedded Computing Systems* 22, 5s (2023), 1–21.  
题名中译《通过反例引导学习对连续系统的神经屏障证书进行形式化综合》

[38] Ðorđe Žikelić, Mathias Lechner, Thomas A Henzinger, and Krishnendu Chatterjee. 2023. Learning control policies for stochastic systems with reach-avoid guarantees. In *Proceedings of the AAAI Conference on Artificial Intelligence*, Vol. 37. 11926–11935.  
题名中译《学习具有可达规避保证的随机系统控制策略》

## 中英文术语表

| 中文 | 英文或缩写 | 本文中的含义 |
| --- | --- | --- |
| 基于视觉的神经网络控制系统 | Vision-based Neural Network Control System（NNCS） | 控制器根据图像观测 $o_t$ 产生控制动作 $u_t$ 的闭环系统。 |
| 可验证闭环系统 | Verifiable Closed-loop System（VCLS） | 将观测模型 $g$、视觉策略 $\pi$ 与系统动力学 $f$ 组成闭环，用于扰动估计与验证。 |
| 观测近似器 | Observation Approximator | 用生成模型与蒸馏模型近似从状态和潜变量到图像观测的映射，并支持策略预训练。 |
| 控制器生成器 | Controller Generator | 利用随机屏障证书验证策略并根据反例修正策略的框架模块。 |
| 控制器综合 | Controller Synthesis | 在给定动力学、观测模型与安全要求下生成控制策略。 |
| 形式化验证 | Formal Verification | 检查候选证书在指定状态集合和扰动模型下是否满足数学条件。 |
| 条件生成对抗网络 | Conditional Generative Adversarial Network（cGAN） | 使用状态 $s$ 和潜变量 $z$ 生成对应图像的感知模型。 |
| 生成器、判别器 | Generator, Discriminator | $\mathcal G$ 生成样本，$\mathcal D$ 区分真实样本和生成样本。 |
| 多层感知机、深度神经网络 | Multilayer Perceptron（MLP）, Deep Neural Network（DNN） | MLP 用作蒸馏后的感知模型，DNN 用于表征视觉控制策略。 |
| 蒸馏 | Distillation | 训练轻量 MLP 模仿 cGAN 生成器的输出。 |
| 模式崩塌 | Mode Collapse | 生成模型的输出只覆盖目标分布中的少数模式。 |
| 潜变量、参考环境条件 | Latent Variable, Reference Environmental Condition | $z$ 表示影响视觉观测的未观测环境因素，$z_0$ 是计算状态偏差的参考条件。 |
| 状态扰动 | State Disturbance | $\Delta s$ 表示受扰与参考条件下的一步后继状态之差，$\mu$ 是其分布。 |
| 强化学习 | Reinforcement Learning（RL） | 本文在闭环环境中通过强化学习预训练初始控制策略 $\pi_0$。 |
| 近端策略优化 | Proximal Policy Optimization（PPO） | 用截断代理目标训练视觉控制器的强化学习算法。 |
| 概率安全性 | Probabilistic Safety | 从给定初始集合出发，无限时域内始终避开 $X_u$ 的概率至少为 $p$。 |
| 随机屏障证书 | Stochastic Barrier Certificate（SBC） | 满足定理 2.2 的非负性、区域界和期望下降条件的函数 $B(s)$。 |
| 控制屏障函数 | Control Barrier Function（CBF） | 与安全控制约束有关的函数，本文用它指代若干相关方法采用的工具。 |
| 鞅、上鞅 | Martingale, Supermartingale | 给定当前信息时，下一步条件期望分别等于或不超过当前值的随机过程。 |
| 期望下降条件 | Expected Decrease Condition | 在定理指定的状态区域内，当前屏障值比下一步屏障值的期望至少大 $\epsilon$。 |
| 蒙特卡洛采样 | Monte Carlo Sampling | 用随机生成的后继状态估计屏障值的期望。 |
| Lipschitz 常数与正则化 | Lipschitz Constant and Regularization | 常数量化输入变化对输出变化的放大上界，正则化在训练中约束该量。 |
| 状态离散化 | State Discretization | 使用离散状态 $\tilde s$ 检查条件，并利用定理 3.1 将结果扩展到邻域。 |
| 区间传播 | Interval Propagation | 传播输入区间的界，从而约束网络输出并检查区域条件。 |
| 反例 | Counterexample（cex） | 在验证中发现的条件违反实例，可用于更新证书或策略。 |
| 交替优化 | Alternating Optimization | 固定策略更新证书，再固定证书更新策略，并随策略更新重新估计扰动分布。 |
| 行为相似性约束 | Behavioral Similarity Constraint | 用均方误差惩罚更新后的策略与预训练策略 $\pi_0$ 的动作偏差。 |
| 安全概率下界 | Safety Probability Lower Bound | 在规定的初始集合和扰动模型下，由证书支持的安全概率下界。 |
| 可达规避保证 | Reach-avoid Guarantee | 有关到达目标区域并避开不安全区域的保证，为参考文献 \[38\] 所用术语。 |
