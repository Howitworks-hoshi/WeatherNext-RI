# 05 Runge et al. (2019) — 地球系统科学中的时间序列因果推断

> 笔记状态：待核对（摘要翻译见第五节）
> 所属模块：C（地球系统因果推断方法）
> 对应本项目：阶段三（固定 FGN 种子的初值反事实干预）、全文因果措辞边界

---

## 一、 完整题录信息

- **作者**：Runge, J., Bathiany, S., Bollt, E., Camps-Valls, G., Coumou, D., Deyle, E., Glymour, C., Kretschmer, M., Mahecha, M. D., Muñoz-Marí, J., van Nes, E. H., Peters, J., Quax, R., Reichstein, M., Scheffer, M., Schölkopf, B., Spirtes, P., Sugihara, G., Sun, J., Zhang, K., & Zscheischler, J.
- **年份**：2019
- **题名**：*Inferring causation from time series in Earth system sciences*
- **期刊**：*Nature Communications*
- **卷期页码**：10, 2553（文章号）
- **DOI**：10.1038/s41467-019-10105-3
- **链接**：https://www.nature.com/articles/s41467-019-10105-3

---

## 二、 解决的核心科学/工程问题

1. 在地球系统这类大尺度复杂动力系统中，难以开展真实可重复的控制实验，但观测和模拟数据迅速增长，需要超越“相关性分析”的数据驱动因果推断方法。
2. 系统梳理适用于地球系统的因果推断框架（Granger 因果、非线性状态空间方法、因果网络学习、结构因果模型等），并给出典型应用场景。
3. 讨论自相关、混杂、同期因果、非平稳性、高维和未观测变量等方法挑战，并发起因果推断基准平台 `causeme.net` 以缩小方法使用者与开发者之间的差距。

---

## 三、 关键物理方程、指标定义或方法设计

1. **文中的四类因果推断路径（据该文目录与正文）**
   - **Granger causality（GC）**：基于“过去值是否提升对未来的预测”定义因果，但对混杂因子、同期因果与瞬时效应不敏感；
   - **非线性状态空间方法**：如基于吸引子重构的收敛交叉映射（CCM）等；
   - **因果网络学习算法**：如 PC、FCI、面向自相关高维非线性时间序列的 PCMCI（先条件选择 PC，再做瞬时条件独立性 MCI 检验）；
   - **结构因果模型（SCM）框架**：用结构方程与干预/反事实刻画因果，需要机制独立性等假设。
2. **关键挑战（可直接用于报告讨论）**
   - 混杂因子（common driver）会产生伪相关/伪因果；
   - 自相关、时间聚合和同期因果会干扰滞后相关；
   - 非平稳性、高维性、未观测变量、空间依赖等；
   - 真实干预实验“要么不可行，要么在伦理上有问题”，**反事实世界通常只能借助模式构造**（原文在讨论气候变化归因时明确指出：counterfactual worlds can only be constructed with climate models, which are then statistically analyzed）。
3. **本项目使用的对应统计工具（不是该文原公式，而是其因果框架下的具体实现）**
   - 模型内反事实配对差：
     $$\Delta Y_m(t) = Y(\tilde X_0, z_m; t) - Y(X_0, z_m; t),\qquad \mathrm{ACE}(t)=\frac{1}{M}\sum_{m=1}^{M}\Delta Y_m(t)$$
   - 推断：10,000 次配对 Bootstrap 95% 置信区间、双侧配对 $t$ 检验 $p$ 值、Wilcoxon 符号秩检验 $p$ 值、同号成员占比；
   - 阶段性诊断（强/弱增强组对比、相关分析）定位为“关联/机制线索”，不以因果口吻表述；阶段三的固定种子干预算作“**模型内反事实因果效应**”。

---

## 四、 对本项目大作业的具体支撑点

- **为“用 AI 模式构造反事实世界”提供方法论合法性**：本项目无法在真实大气中做“若把南海中低层水汽削减 20%，摩羯会不会减弱”的对照实验；Runge et al. 明确指出在地球系统中反事实世界只能借助模式构造。于是本项目把 `WeatherNextCyclones_<2024` 当作“数值实验室”：固定 32 维 FGN 噪声 $z_m$，仅替换初始场（`Exp-Dry` / `Exp-Shear5` / `Exp-Shear10`），在 32 个成员上做配对差，规避了观测因果推断中的混杂因子问题。
- **支撑“区分相关与因果”的写作逻辑**：阶段二按强/弱增强组做 Welch 检验、全 32 成员相关（如 `core_div850` 与后续强度的 $r=-0.45$、`Peak ζ850` 与强度 $r=+0.80$）只能说明**关联**；阶段三的配对 ACE 才是干预因果检验。报告中可引 Runge et al. 的“相关 ≠ 因果 / 混杂与自相关导致伪联系”来强化这一界限。
- **支撑对“跨模型同种子不可配对”的解释**：跨独立训练的 `WN2 <2025` 与 `WNC` 沿用同一批种子编号只是“集合均值差检验”，不是因果干预；项目实测同种子强度相关 $r=-0.035,\ p=0.849$，因此不把跨模型结果写成因果效应。这符合 Runge et al. 强调的“方法假设必须与数据结构匹配”。
- **支撑“AI 模式内因果 ≠ 真实大气因果”的诚实边界**：即便阶段三得到贯穿“初值 → 三维流场 → 诊断头”的一致响应（`Exp-Dry`：开阔洋面 $\Delta V_{\max}=-2.48$ m/s，网格 $\bar\zeta_{850}$ 32/32 成员为负），结论也只能限定为**在该 AI 模式内部**的反事实因果效应；真实大气的定量归因仍依赖观测与多模式/多物理方案交叉验证。阶段三还发现注入的切变异常 12 h 内衰减至 2%–4%，说明“初值干预”并不等于“持续外强迫”，是模式内因果实验必须说明的机制边界。

---

## 五、 摘要原文与中文翻译

### 英文原文（Nature Communications 摘要，文献上标编号已略去）

> The heart of the scientific enterprise is a rational effort to understand the causes behind the phenomena we observe. In large-scale complex dynamical systems such as the Earth system, real experiments are rarely feasible. However, a rapidly increasing amount of observational and simulated data opens up the use of novel data-driven causal methods beyond the commonly adopted correlation techniques. Here, we give an overview of causal inference frameworks and identify promising generic application cases common in Earth system sciences and beyond. We discuss challenges and initiate the benchmark platform causeme.net to close the gap between method users and developers.

（期刊 editors' summary，可与正文摘要区分：*Questions of causality are ubiquitous in Earth system sciences and beyond, yet correlation techniques still prevail. This Perspective provides an overview of causal inference methods, identifies promising applications and methodological challenges, and initiates a causality benchmark platform.*）

### 中文翻译

> 科学事业的核心，是理性地理解我们所观察到的现象背后的原因。在地球系统这样的大尺度复杂动力系统中，真实的实验很少可行。然而，迅速增长的观测和模拟数据，为超越通常采用的相关分析技术、使用新的数据驱动因果方法提供了可能。在本文中，我们概述了因果推断的各类框架，并指出了地球系统科学及其以外领域常见且有前景的通用应用场景。我们讨论了相关挑战，并发起了基准平台 causeme.net，以缩小方法使用者与开发者之间的差距。

（编辑概要的中文：因果性问题在地球系统科学及其以外领域无处不在，但相关分析技术仍然盛行。本篇 Perspective 文章概述了因果推断方法，指出了有前景的应用场景和方法学挑战，并发起了一个因果性基准测试平台。）

### 翻译核对点（供验证）

- “real experiments are rarely feasible” 译为“真实的实验很少可行”（非“不可能”）。
- “data-driven causal methods” 为“数据驱动的因果方法”，与后文的相关分析相对。
- “promising generic application cases” 译为“有前景的通用应用场景/用例”，`generic` 指跨领域可泛化的类型，不是“一般/普通”。
- “Perspective” 是 Nature 系列的一类评论/观点文章体裁，不必硬译；注明体裁即可。
- 本文是方法综述/观点文，不是提出某个具体新算法；它没有给出本项目所用的配对 $t$ 检验或 Bootstrap 公式，引用时应把它用于“因果推断框架与挑战/用模式构造反事实”的背景，而不是作为统计检验方法的出处。
