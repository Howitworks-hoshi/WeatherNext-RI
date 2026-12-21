# 18 Pearl (2009) — Causality：结构因果模型、do-算子与反事实

> 笔记状态：待核对（“摘要翻译”见第五节：本书无论文摘要，采用出版社内容简介并翻译）
> 所属模块：C（因果推断方法，原清单第 14 条）
> 对应本项目：阶段三固定 FGN 种子的配对反事实 $ \Delta Y_m(t) $ 与 ACE 的理论根基

---

## 一、 完整题录信息

- **作者**：Pearl, J.
- **年份**：2009（第 2 版；初版 2000）
- **题名**：*Causality: Models, Reasoning, and Inference*（2nd ed.）
- **出版**：Cambridge University Press
- **DOI**：10.1017/CBO9780511803161
- **链接**：https://doi.org/10.1017/CBO9780511803161
- **说明**：经典专著，无期刊式摘要；第五节给出出版社内容简介原文与中文翻译。

---

## 二、 解决的核心科学/工程问题

1. 建立关于“因果”的数学理论：如何从统计关联（相关/条件独立）中识别因果结构，如何定义和计算**干预（intervention）**与**反事实（counterfactual）**。
2. 统一概率、操纵（manipulative）、反事实和结构（structural）四类因果分析路径，给出简洁的数学工具（如图模型、do-算子、结构因果模型 SCM、后门/前门准则、do-演算等）来连接因果联系与统计关联。
3. 应用于统计学、人工智能、经济学、哲学、认知科学、健康与社会科学的因果推断与决策问题。

---

## 三、 关键物理方程、指标定义或方法设计

1. **结构因果模型（Structural Causal Model, SCM）**
   - 每个变量由结构方程给出：$V_i = f_i(\mathrm{Pa}_i, U_i)$，其中 $\mathrm{Pa}_i$ 为其父节点，$U_i$ 为外生（不可观测）扰动；外生变量联合分布 $P(U)$。
   - 一个 SCM 同时规定观测分布、干预分布与反事实分布，因此可以形式化地回答“若对 $X$ 做干预会怎样”。
2. **干预与 do-算子**
   - 对 $X$ 的干预记为 $do(X=x)$：在模型中**删除** $X$ 原有的结构方程，把 $X$ 固定为常量 $x$，其他方程不变；得到干预分布 $P(Y \mid do(X=x))$。
   - $P(Y\mid do(X=x)) \neq P(Y\mid X=x)$ 当存在混杂因子/后门路径时；可通过后门准则/前门准则或 **do-演算（三条规则）** 从观测分布识别因果效应。
3. **反事实与潜在结果**
   - 个体 $u$ 的反事实：$Y_{X=x}(u)$，即在同一外生状态 $u$ 下若将 $X$ 设为 $x$ 时的 $Y$ 值。
   - 个体层面的因果效应：$Y_{X=x_1}(u)-Y_{X=x_0}(u)$；平均因果效应：$\mathrm{ACE}=\mathbb{E}_U[Y_{X=x_1}(U)-Y_{X=x_0}(U)]$。
   - 计算反事实常用“孪生网络/平行世界（twin network）”思路：复制原模型、对处理变量施加不同设置、共享同一组外生 $U$，再比较两个世界的输出。

---

## 四、 对本项目大作业的具体支撑点

- **为阶段三“固定 $z_m$ 配对反事实”提供形式化依据**：在本项目的 FGN 模型里，给定模型权重后，预报 $Y = f(X_0, z)$ 是初值 $X_0$ 与 32 维噪声 $z\sim\mathcal{N}(0,1)^{32}$ 的确定性函数；把 $z_m$ 视为外生变量 $U_m$ 的一个抽样，把初值干预 $X_0\to\tilde X_0$（如 `Exp-Dry` 的比湿 −20%、`Exp-Shear5/10` 的切变改变）视为 $do(\text{初值})$，则同一 $z_m$ 下的配对差
  $$\Delta Y_m(t) = Y(\tilde X_0, z_m; t) - Y(X_0, z_m; t)$$
  正是“同一外生状态下的个体反事实效应”，$\mathrm{ACE}=\frac{1}{M}\sum_{m=1}^{M}\Delta Y_m(t)$ 是其 32 成员平均；10,000 次配对 Bootstrap 95% CI、配对 $t$ 检验、Wilcoxon 符号秩检验与同号成员占比（如 `Exp-Dry` 网格 $\bar\zeta_{850}$ 32/32 成员为负）都是在估计/检验这个模型内平均因果效应。
- **区分“关联”与“因果”，支撑报告表述边界**：阶段二强/弱增强组的 Welch 检验、全 32 成员相关（如 `core_div850` 与 `+36..+54 h` 强度的 $r=-0.45$、`Peak ζ850` 与强度 $r=+0.80$）属于**关联性证据**；根据 Pearl 的框架，它们可能受共同原因、选择或自相关影响，不能自动解释为因果。阶段三的干预 ACE 才是模型内的因果证据——报告应把两者分开叙述（并可配 Runge et al. 2019 篇）。
- **解释“为什么必须固定同一组噪声/同一模型权重”**：Pearl 的反事实要求共享同一外生变量 $U$。本项目用 4 套权重 × 8 个固定种子；ANOVA 显示组内（同权重不同种子）方差占 `78.1%–91.1%`；但跨独立训练模型（`WN2` vs `WNC`）同一“种子编号”并不共享相同的外生结构，实测同种子强度相关 $r=-0.035$（$p=0.849$），因此跨模型只能做集合均值差，不能做“配对反事实”。
- **明确“模型内因果 ≠ 真实大气因果”**：Pearl 的 SCM 因果结论依赖模型结构假设；本项目中的 SCM 是 AI 模式本身（且只含大气侧、无海洋耦合、输出 6 h/13 层/0.25°），因此阶段三结论应限定为“**该 AI 模式内部的反事实因果效应**”。真实大气的因果识别仍需观测/多模式/物理模式交叉验证；这一边界应在摘要、结论和 PPT 中统一措辞。
- **可写进讨论的“干预持续性”问题**：Pearl 的反事实干预是“把变量固定住”（do），而本项目 `Exp-Shear` 只改变初始场一次的切变异常，随后按模式自身动力演化并迅速衰减（半衰期约 6 h、`+12 h` 残留 2%–4%），更像“初始状态扰动”而非持续 $do$；`Exp-Dry` 的比湿亏缺因对流潜热反馈维持更久（`+24..+60 h` 仍保留 5%–15%）。这解释了两类干预幅值差异，也可作为未来“持续强迫实验”（每一步都重新施加干预/ nudging）的动机。

---

## 五、 摘要原文与中文翻译（出版社内容简介，非论文摘要）

### 英文原文（Cambridge University Press / Crossref 内容简介，逐字）

> Written by one of the preeminent researchers in the field, this book provides a comprehensive exposition of modern analysis of causation. It shows how causality has grown from a nebulous concept into a mathematical theory with significant applications in the fields of statistics, artificial intelligence, economics, philosophy, cognitive science, and the health and social sciences. Judea Pearl presents and unifies the probabilistic, manipulative, counterfactual, and structural approaches to causation and devises simple mathematical tools for studying the relationships between causal connections and statistical associations. Cited in more than 2,100 scientific publications, it continues to liberate scientists from the traditional molds of statistical thinking. In this revised edition, Judea Pearl elucidates thorny issues, answers readers' questions, and offers a panoramic view of recent advances in this field of research. Causality will be of interest to students and professionals in a wide variety of fields. Dr Judea Pearl has received the 2011 Rumelhart Prize for his leading research in Artificial Intelligence (AI) and systems from The Cognitive Science Society.

### 中文翻译

> 本书由该领域最杰出的研究者之一撰写，全面阐述了现代因果性分析。它展示了因果性如何从一个模糊不清的概念发展成为一门数学理论，并在统计学、人工智能、经济学、哲学、认知科学以及健康与社会科学等领域得到重要应用。Judea Pearl 提出并统一了因果性的概率、操纵、反事实和结构四类研究路径，并设计了简洁的数学工具来研究因果联系与统计关联之间的关系。本书被 2,100 余篇科学文献引用，持续把科学家们从传统统计思维的桎梏中解放出来。在这一修订版中，Judea Pearl 阐明了棘手的问题，回答了读者的疑问，并全景式地展示了该研究领域的近期进展。《因果性》适合众多领域的学生与专业研究人员阅读。Judea Pearl 博士因在人工智能（AI）与系统领域的开创性研究，获得了认知科学学会颁发的 2011 年 Rumelhart 奖。

### 翻译核对点（供验证）

- 本材料为**出版社内容简介**（book description），不是期刊论文摘要；写作时请注明“Pearl (2009) 专著”。
- “probabilistic, manipulative, counterfactual, and structural approaches” = “概率、操纵、反事实与结构（因果）路径”，不要将 manipulative 译为“操控性”的贬义。
- “nebulous concept” = 模糊不清的概念；“liberate scientists from the traditional molds of statistical thinking” = 把科学家从传统统计思维的桎梏/模式中解放出来。
- “Rumelhart Prize” 保留音译“Rumelhart 奖”。
- 书中核心方法名（SCM、do-calculus、后门/前门准则、孪生网络等）的中文译名以中文统计/因果推断界通用译法为准；如报告引用具体定理，请标注章节/页码。
- 出版年份/版本：本笔记写 2009 第 2 版（Cambridge University Press）；引用时建议写 “Pearl, J. (2009). Causality: Models, Reasoning, and Inference (2nd ed.). Cambridge University Press.”
