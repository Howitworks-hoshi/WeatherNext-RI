# 01 Alet et al. (2025) — FGN / WeatherNext 2：从边缘分布训练出协调的联合概率集合

> 笔记状态：待核对（摘要翻译见第五节）
> 所属模块：B（AI 全球气象与概率集合大模型）
> 对应本项目：阶段一（集合来源与 4×8 成员设计）、阶段三（固定 FGN 种子的配对反事实）

---

## 一、 完整题录信息

- **作者**：Alet, F., Price, I., El-Kadi, A., Masters, D., Markou, S., Andersson, T. R., Stott, J., Lam, R., Willson, M., Sanchez-Gonzalez, A., & Battaglia, P.
- **年份**：2025
- **题名**：*Skillful joint probabilistic weather forecasting from marginals*
- **来源**：arXiv 预印本 `arXiv:2506.10772`
- **链接 / DOI**：https://arxiv.org/abs/2506.10772
- **说明**：WeatherNext 2（FGN 架构）的方法论文；本项目 `WN2 <2025` 与主力模型 `WNC <2024` 均基于该架构。

---

## 二、 解决的核心科学/工程问题

1. 确定性 AI 气象模型只能给出单一预报，无法量化不确定性；已有的概率 AI 模型（如 GenCast 的扩散采样）在训练与采样效率上仍有改进空间。
2. 如何**只在逐位置边缘分布（marginals）上训练**，却生成具有协调联合空间结构（joint structure）的集合预报——这是高维概率天气预报的核心难题。
3. 提出 FGN（Functional Generative Networks）这一简单、可扩展、灵活的建模范式，同时在边缘技巧、集合校准、极端事件、热带气旋路径与联合空间结构上达到当时最先进水平。

---

## 三、 关键物理方程、指标定义或方法设计

1. **FGN 噪声注入与成员生成（与本文直接相关）**
   - 模型内部使用一个**低维全局高斯噪声向量** $z \sim \mathcal{N}(0,1)^{32}$，通过**条件归一化层（conditional normalization）**注入，在空间上是共享的。
   - 论文原文指出：87 百万维输出分布中的全部随机性都来自这个 32 维向量，即给定输入后输出只有 32 个自由度；这种“低维 + 全局共享 + 学习到的条件归一化”约束鼓励模型在仅用边缘损失训练的情况下产生空间协调的变率。
   - 参数扰动可理解为 $\theta_i = \theta^* + \Delta \cdot \epsilon_i$，其中 $\theta^*$ 为确定性均值模型，$\Delta$ 学习协方差结构，$\epsilon_i$ 为采样的低维噪声。
2. **两类不确定性来源**
   - **认知不确定性（epistemic）**：由多个独立训练的模型组成 model ensemble（不同权重），每个模型各生成若干成员，再合并。
   - **偶然不确定性（aleatoric）**：在同一模型内由不同的 $z_i$ 产生不同成员。
   - 这与本项目的 `model1..4 × 8 个固定种子 = 32 成员` 设计一一对应。
3. **训练目标： CRPS（逐位置边缘）**
   - 连续排序概率评分（CRPS）：$\mathrm{CRPS}(F, y) = \int_{-\infty}^{+\infty} \left[ F(x) - \mathbf{1}\{x \ge y\} \right]^2 \mathrm{d}x$，越小越好；训练直接最小化逐位置预报分布的 CRPS。
   - 训练数据：ERA5 再分析 + ECMWF HRES 业务初值；模型架构与 GenCast 的 denoiser 相近（GNN 编解码器 + 球面网格 graph-transformer）。
4. **本项目中的配对反事实定义（借用该文噪声机制）**
   - 固定同一权重与同一噪声向量 $z_m$，仅替换初值 $X_0 \to \tilde X_0$：
     $$\Delta Y_m(t) = Y(\tilde X_0, z_m; t) - Y(X_0, z_m; t), \qquad \mathrm{ACE}(t)=\frac{1}{M}\sum_{m=1}^{M}\Delta Y_m(t)$$
   - 只有同一模型权重内，$z_m$ 才具有“逐成员配对”语义。

---

## 四、 对本项目大作业的具体支撑点

- **支撑“4 套权重 × 8 个种子 = 32 成员”的实验设计**：FGN 的认知不确定性来自多模型集合、偶然不确定性来自 32 维噪声；本项目的 `model1..4 × 8 个 FGN 种子` 正是这一结构的直接实现。项目 ANOVA 结果显示 `+24..+60 h` 组内均方占总方差 `86.5%–100.8%`（组内平方和占比 `78.1%–91.1%`，$p=0.071\text{–}0.447$），即集合分岔主要来自 $z_m$ 采样而非某套权重槽偏置，与 FGN 的两类不确定性划分吻合。
- **支撑阶段三“固定 FGN 种子配对反事实”的合法性**：因为给定权重后，模型输出是输入与 32 维 $z$ 的确定性函数，固定 $z_m$ 只改初值即可得到逐成员配对的因果差异（`Exp-Dry`：开阔洋面诊断头 $\Delta V_{\max}=-2.48$ m/s，$p=2.1\times10^{-4}$；网格 $\bar\zeta_{850}$ 32/32 成员下降）。
- **支撑“跨模型同种子不可配对”的反面结论**：独立训练的 `WN2 <2025` 与 `WNC` 具有不同的参数流形，同一噪声编号不具备物理配对语义；项目实测同种子强度相关 $r=-0.035,\ p=0.849$，因此跨模型比较只能作集合均值差检验。
- **可写进讨论的边界**：FGN 的全部随机性由 32 维全局噪声控制，自由度有限且强调全局协调——这为山陀儿压力测试中“弱引导鞍型场下集合欠离散、路径误差放大 2–3 倍（逐成员 SSR 0.377–0.450）”提供了一个可讨论的结构性原因（推测性关联，不宜写成已被该文证明的结论）。
- **对比 GenCast**：GenCast 依赖扩散采样，而 FGN 是“给定 $z$ 的确定性函数”，这是本项目能做严格逐成员反事实实验、而扩散类模型难以直接照搬的方法论差异。

---

## 五、 摘要原文与中文翻译

### 英文原文（arXiv 摘要，逐字）

> Machine learning (ML)-based weather models have rapidly risen to prominence due to their greater accuracy and speed than traditional forecasts based on numerical weather prediction (NWP), recently outperforming traditional ensembles in global probabilistic weather forecasting. This paper presents FGN, a simple, scalable and flexible modeling approach which significantly outperforms the current state-of-the-art models. FGN generates ensembles via learned model-perturbations with an ensemble of appropriately constrained models. It is trained directly to minimize the continuous rank probability score (CRPS) of per-location forecasts. It produces state-of-the-art ensemble forecasts as measured by a range of deterministic and probabilistic metrics, makes skillful ensemble tropical cyclone track predictions, and captures joint spatial structure despite being trained only on marginals.

### 中文翻译

> 基于机器学习（ML）的天气预报模型，因其比基于数值天气预报（NWP）的传统预报更准确、更快速，已经迅速崛起，近来在全球概率天气预报中超过了传统集合预报。本文提出 FGN——一种简单、可扩展且灵活的建模方法，显著优于当前最先进的模型。FGN 通过一个经过适当约束的模型集合（model ensemble）所产生的、学习得到的模型扰动（model-perturbations）来生成集合成员。它直接以最小化逐位置预报的连续排序概率评分（CRPS）为训练目标。在一系列确定性与概率性指标的评估下，它给出最先进的集合预报，能够做出有技巧的热带气旋路径集合预报，并且尽管只在边缘分布（marginals）上训练，却能捕捉到联合空间结构。

### 翻译核对点（供验证）

- “continuous rank probability score”按原文保留；中文常译“连续排序概率评分”，也见“连续分级概率评分”。
- “an ensemble of appropriately constrained models”：指 FGN 内部的“由多个受约束模型构成的模型集合”（对应认知不确定性），不要与“集合预报成员”混淆；下文“generates ensembles”中的 ensembles 指预报集合。
- “makes skillful ensemble tropical cyclone track predictions”译作“有技巧的热带气旋路径集合预报”；“skillful”在预报评估语境通常译“有技巧的/有预报技巧的”。
- 摘要中未出现 “32-dimensional” 与 “conditional normalization”；这些细节来自论文正文（见第三节）。
