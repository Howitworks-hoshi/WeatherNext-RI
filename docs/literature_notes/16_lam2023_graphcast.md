# 16 Lam et al. (2023) — GraphCast：直接由再分析数据学习的全球中期天气预报

> 笔记状态：待核对（摘要翻译见第五节）
> 所属模块：B（近 5 年 AI 全球气象大模型，原清单第 8 条）
> 对应本项目：报告引言、AI 模型 0.25° 网格平滑与极端强度低估、确定性 vs 概率对照

---

## 一、 完整题录信息

- **作者**：Lam, R., Sanchez-Gonzalez, A., Willson, M., Wirnsberger, P., Fortunato, M., Alet, F., Ravuri, S., Ewalds, T., Eaton-Rosen, Z., Hu, W., Merose, A., Hoyer, S., Holland, G., Vinyals, O., Stott, J., Pritzel, A., Mohamed, S., & Battaglia, P.
- **年份**：2023
- **题名**：*Learning skillful medium-range global weather forecasting*
- **期刊**：*Science*
- **卷期页码**：382(6677), 1416–1421
- **DOI**：10.1126/science.adi2336
- **链接**：
  - DOI：https://doi.org/10.1126/science.adi2336
  - 期刊页：https://www.science.org/doi/10.1126/science.adi2336

---

## 二、 解决的核心科学/工程问题

1. 全球中期天气预报对社会经济决策至关重要；传统 NWP 依赖增加算力提升精度，但**不直接利用历史天气数据**改进模型本身。
2. 提出 GraphCast：直接从再分析数据训练的机器学习天气预报方法。
3. 在 0.25° 全球分辨率上 1 分钟内预报未来 10 天的数百个天气变量，并评估其相对业务确定性系统的精度及对严重天气事件（热带气旋、大气河、极端温度）的预报能力。

---

## 三、 关键物理方程、指标定义或方法设计

1. **方法形态**：基于机器学习的确定性全球中期天气预报模型，直接由再分析资料训练；生成 10 天、0.25° 全球预报，计算时间 <1 分钟（原文未在摘要中说明网络结构；GraphCast 正文采用多尺度图神经网络 encoder–processor–decoder，具体以原文为准）。
2. **关键结果（摘要）**
   - 在 **1,380 个检验目标中的 90%** 上显著优于最准确的业务确定性系统；
   - 对严重事件预报更好：**热带气旋路径追踪**、大气河、极端温度。
3. **确定性 MSE 训练的平滑问题（背景知识，非摘要原文）**
   - 确定性模型通常以均方误差类损失训练，会给出“条件期望”式的平滑场，对极端值/峰值强度存在低估倾向；这也是后续概率模型（GenCast、FGN、WN-C）强调“概率集合 + 极端事件技巧”的动机之一。本项目实测的 ERA5 / WNC / WN2 网格极值低估正是该问题的具体体现（见第四节）。

---

## 四、 对本项目大作业的具体支撑点

- **支撑“AI 气象模型先强于路径、弱于强度”的叙事**：GraphCast 摘要明确列举热带气旋路径追踪是其优势应用之一，但它是 0.25° 确定性预报。本项目指出：0.25° 网格对台风极值有系统性平滑上限——实况 IBTrACS 峰值 74.6 m/s / 907.0 hPa；同分辨率 ERA5 网格峰值 $V_{10\mathrm{m}}$ 26.9 m/s（36%）、MSLP 969.0 hPa；`WNC <2024` 网格峰值 30.7 m/s（约 41%）、MSLP 959.2 hPa；而标定诊断头恢复到 58.4 m/s（78.3%）/ 935.5 hPa。GraphCast/Pangu 一系文献可作为“为什么 AI 全局网格风低估内核极值”的背景引用。
- **阶段四风电极端载荷的直接联系**：GraphCast 与 GenCast 都把极端天气/可再生能源作为应用；本项目在文昌近海（距中心 16.7 km，实况 $V_{\max}=64.3$ m/s、RMW 22.2 km）发现 `WN2` 原生 0.25° 100 m 网格风速集合均值仅 26.2 m/s、32 成员最大 35.4 m/s（ERA5 100 m 为 28.8 m/s），≥32.9 m/s 触发概率仅 21.9%（徐闻 31.2%、阳江 12.5%），明显低估 IEC I 类风机 50 m/s 极端参考风速量级的载荷风险。
- **确定性 vs 概率的范式对照**：GraphCast 是确定性单预报；本项目基于 FGN 架构的 32 成员概率集合，评估的是 RI 概率、累计风圈概率、集合离散度—技巧比（SSR）。引用 GraphCast 时注意它不提供成员不确定性，它是 GenCast/FGN 的对照基线（WN-C 论文中也将微调后的 GenCast 作为强基线）。
- **对报告“AI 如何帮助本研究”的表述**：GraphCast/Pangu 证明了 AI 在中期全球天气预报（尤其路径）上的技巧与速度，但无法回答本项目的核心问题（RI 概率与物理机制）；本项目选择 WN-C/WN2 这类带气旋专用通道的概率 FGN 模型，才能开展集合分岔与初值反事实分析。
- **引用注意**：GraphCast 训练数据与模型版本与本项目 `WNC <2024` 不同，仅作背景文献，不进入样本外消融。

---

## 五、 摘要原文与中文翻译

### 英文原文（Science 摘要，逐字）

> Global medium-range weather forecasting is critical to decision-making across many social and economic domains. Traditional numerical weather prediction uses increased compute resources to improve forecast accuracy but does not directly use historical weather data to improve the underlying model. Here, we introduce GraphCast, a machine learning–based method trained directly from reanalysis data. It predicts hundreds of weather variables for the next 10 days at 0.25° resolution globally in under 1 minute. GraphCast significantly outperforms the most accurate operational deterministic systems on 90% of 1380 verification targets, and its forecasts support better severe event prediction, including tropical cyclone tracking, atmospheric rivers, and extreme temperatures. GraphCast is a key advance in accurate and efficient weather forecasting and helps realize the promise of machine learning for modeling complex dynamical systems.

### 中文翻译

> 全球中期天气预报对于许多社会和经济领域的决策至关重要。传统数值天气预报通过增加计算资源来提高预报准确性，但并不直接利用历史天气数据来改进其底层模型。本文提出 GraphCast，一种直接由再分析资料训练的基于机器学习的方法。它可在不到 1 分钟内以 0.25° 分辨率全球预测未来 10 天的数百个天气变量。GraphCast 在 1380 个检验目标中的 90% 上显著优于最准确的业务确定性系统，且其预报能更好地支持严重事件的预测，包括热带气旋路径追踪、大气河和极端温度。GraphCast 是准确、高效天气预报的一项重要进展，有助于实现机器学习用于复杂动力系统建模的前景。

### 翻译核对点（供验证）

- “medium-range” 中期（通常 3–10/15 天）；“verification targets” 检验目标；“operational deterministic systems” 业务确定性系统。
- “atmospheric rivers” = 大气河（大气长河）。
- “trained directly from reanalysis data” = 直接由再分析资料训练。
- 摘要未提及网络结构；“图神经网络（GNN）/多尺度网格”等细节来自正文，报告若写需引正文。
- 该文是确定性预报模型，不直接给出概率分布；不要与 GenCast/FGN 的概率集合混淆。
