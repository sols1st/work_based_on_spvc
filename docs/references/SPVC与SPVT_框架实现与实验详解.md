# SPVC 与 SPVT 详解：框架、实现、理论结果与实验复盘

> **阅读导航**：本文基于仓库内的两篇原论文全文（[SafePVC / SPVC 原文](<Provably Probabilistic Safe Controller Synthesis for Vision-Based Neural Network Control Systems.pdf>)、[SPVT 原文](<Learning Vision-Based Neural Network Controllers with Semi-Probabilistic.pdf>)）以及对应的开源代码（[artical-F122](../../artical-F122/) 与 [external/SPVT](../../external/SPVT/)）整理，按**“框架是什么 → 具体实现了什么 → 得到了什么保证 → 实验做了什么 → 实验体现了什么”**五条主线分别拆解两项工作，并在最后给出两者的横向对比及与你当前改进方案的衔接关系。

---

## 一句话先分清两篇工作

两篇论文面对的是**同一个核心难题**：控制器看的是高维相机图像，而安全约束定义在低维物理状态上，“真实状态 $\to$ 相机图像”的物理渲染过程未知且难以直接做形式化验证。

两者的**共同起点**都是训练一个**“状态 + 环境潜变量 $z \to$ 低分辨率灰度图”的条件生成模型（cGAN）**作为离线视觉代理，把“高维图像验证”变成“低维状态与潜变量空间上的验证”；但往后的**控制器训练方式、形式化验证机制和安全保证类型**走了两条截然不同的路：

| 维度 | **SPVC**（原文名 **SafePVC**，DAC '26） | **SPVT**（WashU，arXiv:2503.00191 / IROS '25） |
|---|---|---|
| **一句话概括** | 用 cGAN+MLP 蒸馏构建闭环，把视觉扰动压成固定状态噪声分布，**交替训练神经随机屏障证书（SBC）与 PPO 控制器** | 用 cGAN 代理视觉，将 **$\alpha,\beta$-CROWN 的 $K$ 步可达界变成可微损失**，配合难例队列和课程学习直接训练端到端图像控制器 |
| **验证核心机制** | **单步超鞅（Supermartingale）期望下降** + Lipschitz 网格外推 | **有限 $K$ 步前向可达集外包** + 初态抽样 Hoeffding 尾界 |
| **控制器在线输入** | 灰度图 $\to$ 状态估计 MLP `state_net` $\to$ 估计状态（拼真实车速）$\to$ PPO 策略 | 灰度图直接进端到端 MLP/CNN 控制器输出动作（在线不经过生成器） |
| **最终得到的保证** | **无限时域、逐初态**的随机模型安全概率下界 $\mathbb{P}_{s_0}(\forall t\ge 0, s_t\notin X_u)\ge p$ | **有限 $K$ 步、初态分布统计意义下**的半概率安全下界（以 $1-\delta$ 置信度保证随机初态在最坏环境变化下 $K$ 步安全的比例） |

---

## 第一部分：SPVC（原文 SafePVC）

- **论文信息**：Qianlong Hu, Hanrui Zhao, Liqian Chen, Zhengfeng Yang, Banghu Yin, Ji Wang（国防科技大学、华东师范大学），*Provably Probabilistic Safe Controller Synthesis for Vision-Based Neural Network Control Systems*，DAC 2026。
- **对应代码**：上游 `QLong01/artical`，本地早期基线位于 [artical-F122/Aebs/](../../artical-F122/Aebs/)（含 `cGAN/`、`controller/`、`VT/`）。

### 1. SPVC 的框架是什么样的？

SPVC 提出了一个由**“观测近似器（Observation Approximator）”**与**“控制器综合器（Controller Generator）”**组成的双模块闭环框架（见原文 Fig. 1 与 Algorithm 1）：

```mermaid
flowchart LR
    subgraph A["模块一：可验证闭环系统（VCLS）构建"]
        D["状态-图像数据集 (s, o)"] --> CGAN["1. 训练 cGAN 生成器 G(s, z)"]
        CGAN --> DIST["2. 谱 Lipschitz 正则蒸馏为紧凑 MLP g(s, z)"]
        DIST --> EST["3. 状态估计头 + PPO 预训练初始策略 π0"]
        EST --> DISTURB["4. 采样潜变量 z 统计单步状态扰动分布 Δs ~ μ"]
    end
    subgraph B["模块二：SBC 引导的反例交替综合（CEGIS）"]
        DISTURB --> SBC["5. 训练非负神经随机屏障 B(s)"]
        SBC --> VERIFY["6. α,β-CROWN / IBP 区间界 + Lipschitz 网格验证"]
        VERIFY -- "未通过：提取违规反例 cex" --> ALT["7. 交替更新：10 轮 B(s) + 1 轮控制器 π"]
        ALT --> VERIFY
        VERIFY -- "满足定理 2.2" --> OUT["输出认证控制器 π 与概率安全下界 p"]
    end
```

它的核心逻辑分四步理解：
1. **用生成器绕开未知相机**：真实观测 $o_t = g_{\text{true}}(s_t, z_t)$ 未知，于是先学条件生成代理 $g(s, z)$，其中物理状态 $s$ 是已知标签，潜变量 $z \sim U[-1,1]^p$ 用来吸收光照、天气、路面纹理等环境变化。
2. **把视觉不确定性折算成状态转移噪声**：选定参考潜变量 $z_0$（如 $z_0=0$），定义闭环单步映射 $F(s, z) = f(s, \pi(g(s, z)))$。SPVC 引入关键假设（**Assumption 1**）：环境潜变量 $z$ 造成的下一步状态偏差 $\Delta s = F(s, z) - F(s, z_0)$ 可以建模为一个**独立于当前状态 $s$ 的固定概率分布 $\Delta s \sim \mu$**，从而把整个视觉闭环简化为离散时间随机马尔可夫系统：
   $$s_{t+1} = \tilde{F}(s_t, z_0, \Delta s) = F(s_t, z_0) + \Delta s, \quad \Delta s \sim \mu.$$
3. **用超鞅随机屏障（SBC）代替多步可达展开**：不去一步步展开未来轨迹（避免可达集爆炸），而是找一个类似能量函数的非负神经网络 $B(s) \ge 0$——初态能量低（$\le 1$）、危险区能量高（$\ge \frac{1}{1-p}$），且每走一步能量的**条件期望严格下降**。由超鞅最大不等式，直接推出无限步内撞入危险区的概率不超过 $1-p$。
4. **反例引导的交替优化**：初始 PPO 策略 $\pi_0$ 只顾奖励不顾安全证明，直接验往往安全下界不高；但同时联合训练策略 $\pi$ 和屏障 $B$ 又极易发散。因此 SPVC 在验证失败处收集反例（Counterexamples），**交替固定一方更新另一方**，直到验证通过。

---

### 2. SPVC 具体实现了什么？

结合论文第 3 节与本地源码（`Aebs/cGAN/`、`Aebs/controller/`、`Aebs/VT/`），它具体落地了以下组件：

1. **视觉生成与蒸馏模块（`Aebs/cGAN/`）**：
   - 先用正交初始化训练条件 GAN $G(s, z)$，再通过带谱范数正则的蒸馏损失 $\mathcal{L}_{\text{distill}} = \|G(s,z) - g(s,z)\|_2^2 + \lambda_{\text{lip}}\mathcal{L}_{\text{lip}}$ 蒸馏成验证友好的纯 MLP 生成器 `AebsMLPGenerator`（幂迭代估计每层线性权重最大奇异值以约束全局 Lipschitz 常数）。
   - **实现注记**：论文 4.2 节指出，在小样本（CARLA 仅 400 张图）上直接训 cGAN 会发生模式坍塌（mode collapse），因此实际对 MLP 生成器采用有监督 MSE 微调效果更好。在 AEBS 代码中，生成的是 $32\times 32$（展平 1024 维）灰度图。
2. **状态估计头与 PPO 初始控制器（`Aebs/controller/`）**：
   - 在 AEBS 源码中，生成图先经过状态估计 MLP `state_net`（层宽 `1024 -> 256 -> 64 -> 1`，训练时带谱 Lipschitz 惩罚 $L_{\max}=2.0$）估计归一化车距，再与真实车速 $v$ 拼接成 2 维向量输入给 Stable-Baselines3 训练的 PPO 策略网络（预训练 200k 步，batch 64，lr $3\times 10^{-4}$）。
3. **神经随机屏障网络 $B(s)$ 与训练损失（`Aebs/VT/train.py`）**：
   - 网络结构：输入为物理状态（AEBS 为 `2 -> 16 -> 8 -> 1` 的 Tanh MLP，输出加平方或 Softplus 保证全域 $B(s) \ge 0$）。
   - 屏障损失 $\mathcal{L}_L = \mathcal{L}_{\text{dec\_L}} + \lambda_R \mathcal{L}_{\text{region}} + \lambda_L \mathcal{L}_{\text{lip\_L}}$：
     - **期望下降项** $\mathcal{L}_{\text{dec\_L}} = \mathbb{E}_{s_t}\big[\max(0, \mathbb{E}[B(s_{t+1})\mid s_t] - \gamma B(s_t) + \epsilon)\big]$（源码中对每个状态采 16 个三角分布噪声样本做 Monte-Carlo 平均）；
     - **区域约束项** $\mathcal{L}_{\text{region}}$：约束初态集最大值 $\le 1$、危险集最小值 $\ge \frac{1}{1-p}$（源码还加了零点锚定项）；
     - **Lipschitz 正则项** $\mathcal{L}_{\text{lip\_L}}$：对自动微分求出的局部梯度范数 $\|\nabla_s B(s)\|_2$ 超出阈值部分做 ReLU 惩罚。
4. **反例引导的控制器微调与区间验证器（`Aebs/VT/verify.py` & `loop.py`）**：
   - **策略微调损失**：$\mathcal{L}_P = \mathcal{L}_{\text{dec\_P}} + \lambda_P \mathcal{L}_{\text{lip\_P}} + \lambda_M \|\pi(o) - \pi_0(o)\|_2^2$，在降低后继期望屏障值、限制策略局部 Lipschitz 常数的同时，用 MSE 锚定初始 PPO 动作防止控制器“为了安全干脆不走”。
   - **网格 + 区间验证**：将状态空间划分为 $100\times 100$ 网格，用 `auto_LiRPA` 的 IBP/CROWN 算初态集上界 `ub_init`、危险集下界 `lb_unsafe` 和全域下界 `domain_min`；将加性噪声空间划分为 $10\times 10$ 等体积网格，用每格概率质量 `pmass` 乘后继 $B$ 的 IBP 上界求期望上界，并加上网格半径 $\tau$ 对应的 Lipschitz 裕度 $K$。
   - **交替节奏**：每轮迭代先训 **10 个 epoch 屏障网络 $B$**，跑一次网格验证，再在违规反例上训 **1 个 epoch 控制器 $\pi$**，最多迭代 100 轮。
   - **源码与论文正文的细节差异**（本项目此前审计复核发现）：
     1. 论文 4.3 节末尾说明，实验中的状态扰动并未真正用端到端网络传播出的经验分布，而是直接按状态空间跨度的固定百分比设为**人工均匀分布**；
     2. 源码 `verify.py` 在检查期望下降时仅筛选了归一化屏障值处于 $[0.95, 1.0)\times \text{unsafe\_min}$ 窄带内的网格中心，且允许不超过 $0.1\%$ 的硬违规点，因此源码输出的安全概率严格来说是“源码判据下的近似分数”（见[原生 SPVC 复跑与审计报告](../experiments/AEBS/AEBS_原SPVC随机SBC复跑与前后端交叉_20261117.md)）。

---

### 3. SPVC 得到了什么？

SPVC 在理论上给出了两个核心定理：

1. **定理 2.2（随机屏障证书的无限时域概率安全下界）**：
   在随机离散系统 $s_{t+1} = \tilde{F}(s_t, z_0, \Delta s)$ 下，若连续函数 $B: S \to \mathbb{R}$ 满足：
   - (i) 全域非负：$\forall s \in S,\ B(s) \ge 0$；
   - (ii) 初态有界：$\forall s \in S_0,\ B(s) \le 1$；
   - (iii) 危险区高阈值：$\forall s \in X_u,\ B(s) \ge \frac{1}{1-p}$；
   - (iv) 严格超鞅期望下降：存在 $\epsilon > 0$，对所有满足 $B(s) \le \frac{1}{1-p}$ 的安全状态 $s \in S \setminus X_u$，有
     $$\mathbb{E}_{\Delta s \sim \mu}\big[B(\tilde{F}(s, z_0, \Delta s))\big] \le B(s) - \epsilon,$$
   则**对任意初态 $s_0 \in S_0$，系统在无限步长（$\forall t \in \mathbb{N}_0$）内永不进入危险集 $X_u$ 的概率至少为 $p$**：
   $$\mathbb{P}_{s_0}\big(\forall t \in \mathbb{N}_0,\ s_t \notin X_u\big) \ge p.$$

2. **定理 3.1（有限离散点验证向连续状态域的推广）**：
   利用 $B, f, \pi, g$ 各自的 Lipschitz 常数 $L_B, L_f, L_\pi, L_g$ 和网格覆盖半径 $\tau$，构造补偿常数
   $$K = \tau L_B \left(1 + L_f \sqrt{1 + (L_\pi L_g)^2}\right).$$
   只要离散网格中心 $\tilde{s}$ 满足 $B(\tilde{s}) - \mathbb{E}[B(\tilde{F}(\tilde{s}, z_0, \Delta s))] - K \ge \epsilon$，则以 $\tilde{s}$ 为球心、$\tau$ 为半径的连续球内所有真实状态都满足严格期望下降。

> [!IMPORTANT]
> **如何准确理解 SPVC 得到的保证？**
> - **优点**：它是**无限时域**保证，且只要求后继屏障值**按分布求平均后下降**（允许个别极端扰动让 $B$ 短暂上升），比最坏情况硬约束宽松得多。
> - **局限**：该概率安全界建立在“生成代理无失配”以及“视觉误差可写成与当前状态无关的固定加性分布 $\mu$”之上；它**没有校准真实相机读数与 cGAN 生成图之间的 Sim-to-Real / 生成失配残差**。

---

### 4. SPVC 的实验做了什么？

论文在两个经典的 2 维状态视觉控制仿真基准上做了评估：

| 实验基准 | 物理状态与范围 | 视觉输入与 cGAN 配置 | 控制动作 | 数据规模与预训练 |
|---|---|---|---|---|
| **X-Plane 11 飞机滑行跟踪** | 横向偏差 $p \in [-11, 11]\text{ m}$<br>航向偏差 $\theta \in [-30^\circ, 30^\circ]$<br>（定速 $v=5\text{ m/s}, \Delta t=0.05\text{ s}, L=5\text{ m}$） | $8 \times 16$ 灰度图<br>潜变量 $z \in U[-1,1]^2$（2 维） | 1 维前轮转角 $\phi_k$ | 采集 **10,000 对**状态-图像数据；PPO 预训练 200k 步 |
| **CARLA 自动紧急制动（AEBS）** | 障碍车距 $d \in [5, 16]\text{ m}$<br>当前车速 $v \in [0, 3]\text{ m/s}$<br>（初态 $d\in[15,16], v\in[2.5,3]$；危险集 $d\in[5,6], v\in[0.5,3]$） | $32 \times 32$ 灰度图<br>潜变量 $z \in U[-1,1]^4$（4 维） | 1 维制动加速度 $a_k \in [-3, 3]\text{ m/s}^2$ | 采集 **400 对**状态-图像数据；PPO 预训练 200k 步 |

围绕这两个基准，作者设计了**三组实验**：
1. **感知代理重建质量对比（Fig. 2）**：定性展示原始高分辨率仿真图、下采样灰度图与蒸馏生成模型的输出图，对比纯 cGAN 与有监督 MLP 微调在小样本下的表现。
2. **控制器安全综合策略消融（Table 1 & Fig. 3）**：固定相同的冻结感知模块与初始 PPO 策略，比较三种训练策略在 100 轮预算内的最高可验证安全概率下界与收敛轮数：
   - **Fixed**：冻结初始 PPO 策略不改，只训练 SBC 网络去认证它；
   - **Joint**（对比基线 [38]）：用单一联合损失同步更新控制器和 SBC 网络；
   - **Alternating**（SafePVC 方法）：每训 10 轮 SBC 后用反例更新 1 轮控制器。
3. **扰动强度鲁棒性扫描（Fig. 4）**：把均匀状态扰动的幅度设为状态空间各维跨度的不同百分比，记录最大可验证安全概率随训练步数的演化曲线。

**论文核心定量结果（Table 1）**：

| 基准任务 | Fixed（仅验证初始 PPO） | Joint（同步联合更新） | Alternating（SafePVC 交替综合） |
|---|---:|---:|---:|
| **X-Plane 11 滑行跟踪** | 84.9%（40 轮） | OT（100 轮超时未收敛） | **92.1%**（35 轮） |
| **CARLA 紧急制动（AEBS）** | 72.6%（100 轮） | OT（100 轮超时未收敛） | **94.2%**（100 轮） |

---

### 5. SPVC 的实验体现了什么？

1. **只靠 RL 预训练远远不够“可证明安全”，必须反过来修控制器**：Fixed 组在 CARLA 上只能证到 72.6%，说明单纯追求奖励的 PPO 在靠近危险区时缺乏足够的安全裕度；把屏障反例回传去微调策略后，安全概率下界跃升到 94.2%（+21.6 个百分点）。
2. **在屏障与策略联合综合中，“交替更新”显著优于“同步更新”**：Joint 组在两个任务上全部发散超时（OT），因为策略一变后继分布就变、屏障目标跟着漂移；“10 轮屏障 + 1 轮策略 + 锚定原 PPO 的 MSE 约束”有效稳住了非凸博弈过程，不仅能收敛而且迭代轮数更少（X-Plane 仅需 35 轮）。
3. **低维状态屏障避开了多步时域爆炸，但暴露了前端与噪声假设的短板**：
   - 一方面，SBC 在 2 维状态空间做单步期望检查就能给出无限步保证；
   - 另一方面，实验自己也暴露出：**400 张图训 cGAN 会模式坍塌**，不得不压缩成 $32\times 32$ / $8\times 16$ 灰度图；且验证时实际用的是人工设定的状态均匀噪声而非真实相机残差——这也是后来把原发布权重放到多天气真实 CARLA RGB 相机回放时会出现明显测距偏差和迁移失配的根源。

---

## 第二部分：SPVT（半概率验证与引导训练）

- **论文信息**：Xinhang Ma, Junlin Wu, Hussein Sibai, Yiannis Kantaros, Yevgeniy Vorobeychik（圣路易斯华盛顿大学），*Learning Vision-Based Neural Network Controllers with Semi-Probabilistic Safety Guarantees*，arXiv:2503.00191v2（IROS 2025 投稿）。
- **对应代码**：上游 `xhOwenMa/SPVT`，本地位于 [external/SPVT/](../../external/SPVT/)。
- **术语区分**：文中 **SPV** 指*半概率验证框架*（Semi-Probabilistic Verification），**SPVT** 指*结合 SPV 可微代理损失的控制器训练算法*（SPV-guided Training）。

### 1. SPVT 的框架是什么样的？

SPVT **不使用屏障函数（SBC/CBF）**，而是走**“前向 $K$ 步可达性分析（Reachability Analysis）+ 统计抽样尾界 + 验证感知梯度训练”**路线：

```mermaid
flowchart LR
    subgraph P1["离线准备：代理与锚点策略"]
        DATA["状态-图像数据 (s, o)"] --> GEN["1. 训练条件生成器 g(s, z) 表征环境变化"]
        TEACHER["PID 专家 / PPO 预训练"] --> ANCHOR["2. 获得锚点图像控制器 π_anchor(o)"]
    end
    subgraph P2["SPVT：验证引导的控制器训练"]
        GEN & ANCHOR --> COMB["拼接冻结 g 与可训 π_θ：(z, s) -> g(s,z) -> π_θ(o) -> u"]
        POOL["互斥双数据集：随机初态集 S0 ∪ 难例优先队列 SA"] --> CURR["课程学习 K = 4..10：auto_LiRPA 传播 K 步可达上下界"]
        CURR --> LOSS["复合损失反向传播更新 π_θ：性能 L_perf + 可达安全代理 L_safety"]
        LOSS -- "筛选高风险/越界初态更新 SA" --> POOL
    end
    subgraph P3["SPV：最终半概率验证（部署只用 π_θ(o)）"]
        LOSS --> SAMPLE["从初态分布 D 独立抽 N=2000 个初态"]
        SAMPLE --> CROWN["α,β-CROWN 验证每个初态在全潜变量 z 下 K 步可达安全"]
        CROWN --> TAIL["统计通过数 |V| 代入 Hoeffding 尾界输出安全概率下界"]
    end
```

它的设计巧思集中在三个问题上：
1. **为什么叫“半概率（Semi-Probabilistic）”？**
   - 如果对整个初态集合 $S_0$ 切网格做全称可达验证，状态维稍高或步数稍长就会算不动；而真实环境光照、纹理的分布 $\Omega$ 又根本不知道长什么样，没法靠随机采样图像给保证。
   - 所以 SPVT **把两者拆开处理**：对**环境视觉变化 $\omega$（对应潜变量 $z \in Z$）做最坏情况的全称区间验证**（forall $z$），而对**初始状态 $s_0 \sim \mathcal{D}$ 做独立随机抽样 + 无分布假设的 Hoeffding 统计下界**（probabilistic over $s_0$）。一头概率、一头全称，故称“半概率”。
2. **生成器在运行时用不用？**
   - **在线运行完全不用生成器**：真实摄像头画面缩成灰度图后，直接喂给端到端控制器 $u_t = \pi_\theta(o_t)$ 输出动作。
   - **生成器 $g(s, z)$ 只在离线安全训练与离线 SPV 验证时充当桥梁**，把“状态区间 + 10 维潜变量区间”映射成“像素上下界区间”，从而让 $\alpha,\beta$-CROWN 能一路算到动作上下界和下一步状态区间。
3. **怎样避免以前“只能事后验证、不能指导训练”的死结？**
   - 直接统计通过验证的初态个数不可微；SPVT 利用 `auto_LiRPA`（$\alpha,\beta$-CROWN）算出的 $K$ 步安全指标上下界本身**对控制器权重可微**这一性质，把可达集扩张速度写成可微损失，配合**难例优先队列**和**步数递增课程**，直接把控制器训成“既开得好、区间界又紧”的形态。

---

### 2. SPVT 具体实现了什么？

结合论文第 4 节、附录 B 以及本地源码（[external/SPVT/train.py](../../external/SPVT/train.py)、[spvt/loss.py](../../external/SPVT/spvt/loss.py)、[model/model.py](../../external/SPVT/model/model.py)），具体实现包含五大模块：

1. **条件图像生成器 $g(s, z)$**：
   - 在三个路径跟随任务（X-Plane、CARLA、F1Tenth）中：采用 4 层全连接 `MLPGenerator`（`[10维潜变量 + 状态] -> 256 -> 256 -> 256 -> 128`，隐藏层 ReLU，输出层 Tanh），直接输出 $8\times 16$ 灰度图；判别器为带谱归一化（Spectral Normalization）的 CNN，生成器加正交正则（Orthogonal Regularization）和 $\ell_1$ 重建项。
   - 在 AirSim 无人机任务中：采用带残差块与反卷积上采样的条件 `CNN cGAN`，输出 $64\times 64$ 灰度图。
2. **预训练锚点控制器（Anchor Controller $\pi_{\hat{\theta}}$）**：
   - 路径跟随任务：用 **30,000 对图像-动作样本做有监督模仿学习（MSE）**（X-Plane 模仿比例控制律 $\phi = -0.74d - 0.44\theta$；CARLA 模仿内置自动驾驶专家；F1Tenth 直接复用 CARLA 预训练控制器）。本地代码中控制器 `E2ENetworkBN` 结构为 `128 -> 64 -> 32 -> 8 -> 1`（Linear + BatchNorm1d + ReLU，末层 Tanh 映射到 $[-30^\circ, +30^\circ]$ 转角，车速在动力学中固定为 $5\text{ m/s}$）。
   - AirSim 无人机任务：用标准 **PPO** 在仿真器里预训练 200,000 步（网络层宽 `512×3 -> 100`）。
3. **可微 $K$ 步可达展开与复合安全损失（`spvt/loss.py`）**：
   - **论文核心公式**：总损失 $L(s_0, \theta) = \lambda_1 L_{\text{perf}}(s_i, \theta) + \lambda_2 L_{\text{safety}}(s_i, \theta)$，其中安全代理损失用第 $K$ 步安全指标（如横偏 CTE $\sigma_K$）的可微上下界定义为：
     $$L_{\text{safety}}(s_i, \theta) = \frac{|\overline{\sigma}_K^{(i)}| + |\underline{\sigma}_K^{(i)}|}{K - 1}.$$
   - **源码完整工程实现**：在 `sim_trajectory` 中，每一步把当前状态盒 $[x_L, x_U]$ 与潜变量盒 $z \in [-0.8, 0.8]^{10}$ 包装成 `BoundedTensor`，调用 `model.compute_bounds(..., method=args.bound_method)` 得到转角上下界 $[lb, ub]$，再代入自行车运动学的四个端点组合推出下一步横偏和航向的最小/最大外包。除了 `pred_loss` 和 `safety_loss` 外，源码还额外加入了：
     - **`bound_gap_loss`**：单步动作上下界宽度 $\|ub - lb\|_1$，迫使网络压缩区间传播松弛；
     - **`reg_loss` 与 `lp_loss`**：ReLU 激活稳定性正则 + 对状态和潜变量的局部 Lipschitz 正则；
     - **动态超参调节（`adjust_hyperparameters`）**：根据每个 epoch 的模仿误差自动调节性能与安全的权重比 `dynamic_lambda` 以及难例采样比例 `batch_fraction`。
4. **互斥双集合自适应采样（Adaptive Training Data, ATD，Algorithm 1）**：
   - 维护随机初态集 $S_0$ 与固定容量（4,000）的难例优先队列 $S_A$，**严格保持 $S_0 \cap S_A = \emptyset$**（一旦某个初态因难验证被移入 $S_A$，立刻从 $S_0$ 删除并重新均匀采样一个新状态补进 $S_0$）。
   - 难例优先级指标同时考虑可达集扩张速率和越界幅度：
     $$\eta^{(i)} = L_{\text{safety}}^{(i)} + \max(0, |\overline{\sigma}_K^{(i)}| - \beta) + \max(0, |\underline{\sigma}_K^{(i)}| - \beta).$$
   - 组 batch 时，$\lfloor p\cdot L \rfloor$ 个样本按权重 $w_i = e^{\alpha \eta^{(i)}}$ 用 Efraimidis & Spirakis 加权无放回蓄水池算法从 $S_A$ 抽取，其余从 $S_0$ 均匀抽取。
5. **验证时域课程学习（Curriculum Learning，`KScheduler`）**：
   - 训练时不直接上手算 $K=10$ 步可达界，而是从 $K_1 = 4$ 开始，每隔若干轮逐步把展开步数递增到 $K_n = 10$，防止初期区间外包过宽导致梯度爆炸或控制器退化。

---

### 3. SPVT 得到了什么？

SPVT 建立了“生成覆盖假设 + 两个递进定理”的形式化保证体系：

1. **生成覆盖假设（Assumption 1）**：
   假设对所有状态 $s$ 和真实环境变化 $\omega \in \Omega$，生成模型 $g(s, z)$ 在潜变量空间 $Z$ 内都能以像素误差 $\epsilon$ 覆盖真实相机观测 $h(s, \omega)$：
   $$\sup_{s, \omega} \inf_{z \in Z} \|h(s, \omega) - g(s, z)\| \le \epsilon.$$
2. **定理 1（单初态代理可达集的完备性）**：
   若 Assumption 1 成立，将单步代理后继定义为 $\hat{S}_{t+1}(s_0, \pi) = \{f(s, \pi(o)) \mid \|o - g(s, z)\| \le \epsilon,\ s \in \hat{S}_t,\ z \in Z\}$，则真实 $K$ 步可达集必包含于代理 $K$ 步可达集：
   $$\mathrm{Reach}_K(s_0, \pi) \subseteq \mathrm{Reach}_K(s_0, \pi, g).$$
   因此只要验证器证明代理外包 $\mathrm{Reach}_K(s_0, \pi, g)$ 安全，真实系统从 $s_0$ 出发在**任意环境变化序列**下 $K$ 步内必定安全。
3. **定理 2（初态分布上的半概率安全下界）**：
   从未知初态分布 $\mathcal{D}$ 中独立同分布抽取 $N$ 个初态 $\{s_i\}_{i=1}^N$，设通过上述 $K$ 步验证的子集为 $V$。由 Chernoff-Hoeffding 集中不等式，在 Assumption 1 下，**至少以 $1-\delta$ 的统计置信度**有：
   $$\Pr_{s \sim \mathcal{D}}\big[\mathcal{P}(\mathrm{Reach}_K(s, \pi))\big] \ge \frac{|V|}{N} - \sqrt{\frac{\ln(2/\delta)}{2N}}.$$

> [!NOTE]
> **阅读 SPVT 数字时的两个关键细节**：
> 1. **统计惩罚项**：论文正文中取 $N=2000,\ \delta=0.05$，此时尾界减项 $\sqrt{\ln(40)/4000} \approx 3.04\%$。也就是说即便 $2000/2000$ 个初态 100% 全部通过验证，定理给出的 95% 置信下界最高也是 **$96.96\%$**（本地 `spv/plot_prob_bound.py` 脚本默认设 $\alpha=0.01$，对应最高约 $96.36\%$）。
> 2. **核心未闭合缺口在 Assumption 1**：定理要求对**最坏**真实图像都有 $\inf_z \|h(s,\omega)-g(s,z)\| \le \epsilon$，但论文只用测试集平均 MSE 做了经验说明，且开源代码在训练与验证中只对潜变量盒 $z \in [-0.8, 0.8]^{10}$ 做区间传播，并未在图像像素上叠加经过严格校准的 $\epsilon$ 邻域。

---

### 4. SPVT 的实验做了什么？

SPVT 的实验规模更大，涵盖了 **3 个仿真环境 + 1 个实体微缩车平台**，并与 **3 个主流安全强化学习/验证基线**（**RESPO**、**SAC-RCBF**、**VSRL**）做了系统对比：

| 实验环境 | 状态维与生成器输入 | 图像尺寸与潜变量 | 锚点预训练与安全训练 | 安全约束规范 $\mathcal{P}(s)$ |
|---|---|---|---|---|
| **1. X-Plane 11 滑行** | 2D $(d, \theta)$<br>$d\in[-10,10]\text{ m}, \theta\in[-0.5,0.5]\text{ rad}$ | $8\times 16$ 灰度图<br>MLP cGAN，$z\in\mathbb{R}^{10}$<br>（20,000 对样本） | 30,000 样本模仿比例控制；<br>SPVT 有监督微调 100 epochs | 全程不偏离跑道 $|d_t| \le \beta$ |
| **2. CARLA 车道跟随** | 2D 控制状态 $(d, \theta)$（生成器含地图坐标，20,000 对跨 Town 1–4 样本） | $8\times 16$ 灰度图<br>MLP cGAN，$z\in\mathbb{R}^{10}$ | 30,000 样本模仿自动驾驶；<br>SPVT 有监督微调 100 epochs | 全程不偏出车道 $|d_t| \le 0.8\text{ m}$ |
| **3. F1Tenth 实体小车**<br>（微缩城市实物测试台） | 2D $(d, \theta)$<br>**仅采集 400 张实车图像手工标注** | $8\times 16$ 灰度图<br>用 400 张实图微调 CARLA 生成器 | 直接复用 CARLA 锚点策略 + SPVT 微调 | 实车车道保持 $|d_t| \le \beta$ |
| **4. AirSim 无人机避障** | **12D 动力学状态** $[p,\phi,v,\omega]^T$<br>生成器输入 **7D**（位置+四元数） | **$64\times 64$ 灰度图**<br>CNN cGAN，$z\in\mathbb{R}^{10}$<br>（20,000 对遥控样本） | PPO 预训练 200k 步 +<br>SPVT 融入 PPO 再训 100k–200k 步 | 高度 $z\in[0.2,15]\text{ m}$、横滚/俯仰角 $\le 1.2\text{ rad}$ 且无碰撞 |

具体跑了**五项实验**：
1. **Assumption 1 经验检验（Fig. 3）**：在测试集真实图上用梯度优化反搜最优潜变量 $z$，测试潜变量维度取 $2, 4, 6, 8, 10, 16, 32, 64$ 时的最小图像重建 MSE。
2. **闭环经验性能对比（Fig. 4）**：每个环境随机采 100 个初态跑 200 步，统计无折扣累计奖励，对比 SPVT、RESPO、SAC-RCBF、VSRL。
3. **SPV 形式化安全概率下界曲线（Fig. 5）**：采 $N=2000$ 个独立初态（$\delta=0.05$），用 $\alpha,\beta$-CROWN 逐个做前向 $K$ 步可达验证，画出安全概率下界随步数 $K$ 的衰减曲线。根据作者仓库 `spv/verification_results/` 原始 CSV 重算的代表性结果如下：
   - **CARLA 车道跟随**：$K=5$ 时 Anchor $1996/2000$（下界 96.76%）vs SPVT **$2000/2000$（下界 96.96%）**；到 **$K=10$** 时 Anchor 暴跌至 $718/2000$（**32.86%**），SPVT 仍保持 **$1857/2000$（89.81%）**；到 **$K=20$** 时 Anchor 仅剩 $115/2000$（2.71%），SPVT 也因多步区间膨胀降至 $444/2000$（**19.16%**）。
   - **X-Plane 滑行**：$K=20$ 时 Anchor $1831/2000$（88.51%）vs SPVT **$2000/2000$（96.96%）**；$K=50$ 时 Anchor $1552/2000$（74.56%）vs SPVT **$1912/2000$（92.56%）**；$K=65$ 时 SPVT 仍保持 **$1707/2000$（82.31%）**。
4. **生成器架构消融：cGAN vs. Diffusion 扩散模型（Fig. 6–8）**：对比单步前向的 cGAN 与多步去噪的条件扩散模型在奖励、SPV 安全界以及损失权重调节（$\lambda_1, \lambda_2$）上的表现。
5. **训练机制消融：自适应难例集 ATD（Fig. 9）与课程学习（Fig. 10）**：在 X-Plane 和无人机上分别去掉难例优先队列 $S_A$ 或去掉 $K=4\to 10$ 课程（改为直接训 $K=10$），对比任务回报与安全验证曲线。

---

### 5. SPVT 的实验体现了什么？

1. **“生成代理降维 + 初态抽样尾界”打破了高维图像验证的算力死结**：最典型的证据在 $64\times 64$ 图像的 AirSim 无人机任务中——需要在完整图像输入空间做形式化验证的 **VSRL 完全无法运行（彻底失败）**，而 SPVT 不仅跑通了 12 维动力学 + CNN 生成器的安全训练，还在经验奖励和 $K$ 步安全概率下界上同时大幅击败 RESPO 和 SAC-RCBF。
2. **少量真机图片微调生成器即可支撑 Sim-to-Real 安全控制器迁移**：F1Tenth 实验仅用 400 张微缩城市实拍标注图微调 CARLA 的 cGAN，就能把仿真预训练策略安全迁移到物理小车上。
3. **验证友好的网络结构比更强的生成模型更重要（cGAN 胜过 Diffusion）**：这是论文非常有洞察力的一个消融结论——扩散模型虽然生成能力强，但每一步去噪迭代都会在 $\alpha,\beta$-CROWN 里把区间界放大一轮，多步叠加后输出的“有界图像”极其松散，导致安全损失失去有效方向；而 cGAN 单次前向传播即可成图，能给出紧得多的验证界。
4. **难例回放（ATD）和由短及长的课程学习是可微验证训练不崩的关键**：没有 ATD，梯度被大量原本就安全的普通初态稀释，边界难例得不到修正；没有 $K=4\to 10$ 课程，一上来算 10 步区间传播会导致外包过宽、训练方差剧增。
5. **前向可达集方法在长时域上依然躲不开“包裹效应（Wrapping Effect）”**：从 CARLA 验证曲线能清楚看到，$K=10$ 时 SPVT 还能证出 89.81% 的下界，但到了 $K=20$（仅对应 $1\text{ s}$），每一步区间传播累积的保守外包仍然让可验证比例掉到 19.16%；并且代码为迁就验证器，仍不得不把车道图像压成 $8\times 16$ 灰度图。

---

## 第三部分：SPVC 与 SPVT 横向对比及与当前项目的关系

把两篇工作放在一起看，可以非常清楚地看到它们的互补性与共同瓶颈：

| 对比维度 | **SPVC（SafePVC）** | **SPVT** | **对当前改进项目的启示（为什么你现在这么做）** |
|---|---|---|---|
| **视觉前端怎么建** | 状态 + $z \to$ cGAN/MLP 生成 $32\times 32$ 或 $8\times 16$ 灰度图 $\to$ 状态估计头 | 状态 + $z \to$ cGAN 生成 $8\times 16$ 或 $64\times 64$ 灰度图 $\to$ 端到端控制器 | 两者的 cGAN 都按**像素重建**训练，分辨率低，且生成图与真实 RGB 相机图存在域落差 $\Rightarrow$ 你改用**冻结 DINOv2 + 低维物理/语义读出 + 状态代理**，让前端直接在真实 RGB 图上对准控制所需物理量 |
| **视觉误差怎么进验证** | 假设潜变量变化等价于**状态无关的固定加性随机噪声 $\Delta s \sim \mu$** | 假设所有真实图都落在生成图的 **$\epsilon$ 邻域**内，实际代码只传播 $z \in [-0.8, 0.8]^{10}$ | 两者都**缺乏对真实相机部署残差的严格统计校准** $\Rightarrow$ 你引入**整轨分割保形预测（Trajectory-level Split CP）**，直接用真实闭环轨迹校准出具有 $1-\alpha$ 整趟覆盖保证的误差集合（可进一步做成状态/方向/动作相关误差管） |
| **安全验证怎么证** | **单步超鞅随机屏障 $B(s)$**（期望下降 $\mathbb{E}[B(s^+)]\le B(s)-\epsilon$） | **前向 $K$ 步区间可达展开**（$\alpha,\beta$-CROWN 逐步传播状态盒） | SPVT 多步展开在长时域（如 80–400 步）下区间爆炸；SPVC 期望下降允许单步变坏且依赖噪声分布假设 $\Rightarrow$ 你保留了 SPVC **单步归纳证明长时域不变性**的优势，但把期望条件升级为**误差集合内最坏后继都不增的确定性鲁棒屏障证书** |
| **控制器怎么训** | PPO 预训练 + **屏障反例交替微调**（10 轮 $B$ : 1 轮 $\pi$） | PID 模仿 / PPO 预训练 + **可微可达界损失 + 难例队列 + 课程学习** | 你吸收了两边的长处：训练策略时纳入开发误差盒内的困难扰动与多步跟踪代价，验证发现涨分见证（反例）时回灌修复屏障或控制器 |
| **证明的时域与口径** | 声明随机模型下的**无限时域、逐初态概率下界** | 声明生成覆盖下的**有限 $K$ 步、初态抽样置信下界** | 你的框架给出**“整轨 CP 统计覆盖（$\ge 95\%$）+ 集合内全时域确定性鲁棒避险”**的清晰两段式保证，既能处理高分辨率彩色相机，又能证完 AEBS 400 步与车道 160 步长时域 |

---

## 延伸查阅（仓库内关联资料）

- **原论文 PDF**：
  - SPVC（SafePVC）：[Provably Probabilistic Safe Controller Synthesis for Vision-Based Neural Network Control Systems.pdf](<Provably Probabilistic Safe Controller Synthesis for Vision-Based Neural Network Control Systems.pdf>)（同题匿名稿：[720_file_Paper.pdf](720_file_Paper.pdf)）
  - SPVT：[Learning Vision-Based Neural Network Controllers with Semi-Probabilistic.pdf](<Learning Vision-Based Neural Network Controllers with Semi-Probabilistic.pdf>)
- **原实现源码入口**：
  - SPVC 早期 AEBS 实现：[artical-F122/Aebs/VT/loop.py](../../artical-F122/Aebs/VT/loop.py)、[train.py](../../artical-F122/Aebs/VT/train.py)、[verify.py](../../artical-F122/Aebs/VT/verify.py)
  - SPVT 原仓库代码：[external/SPVT/train.py](../../external/SPVT/train.py)、[spvt/loss.py](../../external/SPVT/spvt/loss.py)、[model/model.py](../../external/SPVT/model/model.py)
- **项目内复跑审计与同图包对照**：
  - [AEBS 原生 SPVC 随机屏障复跑与前后端交叉](../experiments/AEBS/AEBS_原SPVC随机SBC复跑与前后端交叉_20261117.md)
  - [AEBS 同图包整链路重训：SPVC 与 RGB DINO](../experiments/AEBS/AEBS同图包整链路重训_SPVC与RGB_DINO_20261125.md)
  - [车道保持同图包整链路重训：SPVT 与 RGB DINO](../experiments/车道保持/车道保持同图包整链路重训_SPVT与RGB_DINO_20261125.md)
  - [五个视觉控制实验与 SPVC、SPVT 的方法对照及收益分析](../experiments/跨实验对照/五个实验与SPVC_SPVT的方法对照与收益分析_20261118.md)
