# 03 Kaplan & DeMaria (2003) — 北大西洋快速增强（RI）的大尺度特征与 30 kt/24 h 阈值

> 笔记状态：待核对（摘要翻译见第五节）
> 所属模块：A（台风快速增强经典机理）
> 对应本项目：阶段一（RI 阈值与 Brier Score）、阶段二/三（环境因子：切变、水汽、高层出流）

---

## 一、 完整题录信息

- **作者**：Kaplan, J., & DeMaria, M.
- **年份**：2003
- **题名**：*Large-scale characteristics of rapidly intensifying tropical cyclones in the North Atlantic Basin*
- **期刊**：*Weather and Forecasting*
- **卷期页码**：18(6), 1093–1108
- **DOI**：10.1175/1520-0434(2003)018<1093:LCORIT>2.0.CO;2
- **链接**：
  - 出版社页：https://journals.ametsoc.org/view/journals/wefo/18/6/1520-0434_2003_018_1093_lcorit_2_0_co_2.xml
  - 公开 PDF：https://rammb-data.cira.colostate.edu/ships/docs/2003_WAF_Kaplan_RII.pdf

---

## 二、 解决的核心科学/工程问题

1. 快速增强（Rapid Intensification, RI）是热带气旋强度预报的关键难点，需要先给出**客观的 RI 定义**及其统计代表性。
2. 基于美国国家飓风中心（NHC）与统计飓风强度预测方案（SHIPS）数据库，系统对比发生 RI 与未发生 RI 的北大西洋热带气旋在初始时刻的大尺度环境条件差异。
3. 给出一套仅用少量环境阈值即可估计 RI 概率的简单业务方法。

---

## 三、 关键物理方程、指标定义或方法设计

1. **RI 定义（本项目直接采用）**
   - 定义为 1989—2000 年北大西洋热带气旋**洋面上 24 小时强度变化的约第 95 百分位**：
     $$\Delta V_{\max,24\mathrm{h}} \ge 15.4\ \mathrm{m\,s^{-1}} \approx 30\ \mathrm{kt}$$
   - 本项目在摩羯与山陀儿评估中采用同一口径：$\Delta V_{\max,24\mathrm{h}} \ge 30\ \mathrm{kt}$（15.43 m/s），并另报极端 RI（$\ge 50$ kt/24 h）概率。
2. **RI 的气候学发生率（1989—2000 北大西洋）**
   - 31% 的全部热带气旋、60% 的飓风、83% 的强飓风（major hurricanes）、全部 4 级和 5 级飓风在其生命期内至少经历一次 RI。
3. **RI 个例 vs 非 RI 个例的初始条件差异（$t=0$ h）**
   - RI 个例生成位置更偏南、偏西，移动向西分量更强；前 12 h 增强速率更快；
   - 离最大可能强度（MPI）更远，海表温度（SST）更高，低对流层相对湿度更大；
   - 高层气流更偏东风，**垂直风切变更弱**，高层槽/冷涡的外强迫更弱；
   - 倾向于随更高层的大气气流移动。
4. **简单 RI 概率估计**
   - 利用 RI 与非 RI 间存在显著差异的预报因子，或组合单独概率最高的 5 个预报因子；
   - 满足阈值的预报因子数从 0 增至 5 时，RI 概率由 **1% 升至 41%**；2001 年大西洋飓风季作为联合飓风试验台（JHT）一部分首次投入实时使用。

---

## 四、 对本项目大作业的具体支撑点

- **RI 阈值的直接出处**：本项目阶段一“24 h RI 概率技巧与 Brier Score”、阶段二“开阔洋面 RI 窗口（`+36..+54 h`）分组”以及山陀儿压力测试（全程 RI 概率 96.9%、16 个时次平均 Brier Score 0.0378）均采用 Kaplan & DeMaria 的 30 kt/24 h 阈值；写报告时应明确引用本文作为阈值来源。
- **三个环境强迫因子的理论依据**：README 中提出的“天气尺度环境强迫（200–850 hPa 垂直风切变、高层辐散流出、中低层水汽输送）调制 RI”与 Kaplan & DeMaria 统计出的低切变、高层东风/弱槽强迫、低层高湿三个环境因子对应；本项目的 `Exp-Dry`（850–500 hPa 比湿 −20%）与 `Exp-Shear5/10`（200–850 hPa 切变 +5/+10 m/s）正是在 AI 模型内部对这些环境因子做**初值反事实干预**。
- **与本项目集合分岔结果的呼应和边界**：本项目发现强、弱增强组在 `+36 h` 都降到低切变背景（2.5–2.8 m/s，ERA5 同期 0.6 m/s），组间切变无显著差异——这符合 Kaplan & DeMaria “低切变为 RI 有利环境”的结论，说明集合内强度分岔主要由内核结构（RMW、垂直对齐、眼墙峰值涡度）决定，而不是环境切变的组间差别。
- **必须写明的外推边界**：Kaplan & DeMaria 的 RI 统计源自 1989—2000 年**北大西洋**；本项目将其作为国际业务/IBTrACS 通用阈值用于 2024 年西北太平洋/南海的“摩羯”和“山陀儿”，存在海域与年代差异，应在报告局限性或方法说明中注明。

---

## 五、 摘要原文与中文翻译

### 英文原文（Weather and Forecasting 摘要；PDF 中的 OCR 符号已按标准记法恢复，如 m s⁻¹、(24 h)⁻¹、t = 0 h）

> The National Hurricane Center (NHC) and Statistical Hurricane Intensity Prediction Scheme (SHIPS) databases are employed to examine the large-scale characteristics of rapidly intensifying Atlantic basin tropical cyclones. In this study, rapid intensification (RI) is defined as approximately the 95th percentile of over-water 24-h intensity changes of Atlantic basin tropical cyclones that developed from 1989 to 2000. This equates to a maximum sustained surface wind speed increase of 15.4 m s⁻¹ (30 kt) over a 24-h period. It is shown that 31% of all tropical cyclones, 60% of all hurricanes, 83% of all major hurricanes, and all category 4 and 5 hurricanes underwent RI at least once during their lifetimes. The mean initial (t = 0 h) conditions of cases that undergo RI are compared to those of the non-RI cases. These comparisons show that the RI cases form farther south and west and have a more westward component of motion than the non-RI cases. In addition, the RI cases are typically intensifying at a faster rate during the previous 12 h than the non-RI cases. The statistical analysis also shows that the RI cases are further from their maximum potential intensity and form in regions with warmer SSTs and higher lower-tropospheric relative humidity than the non-RI cases. The RI cases are also embedded in regions where the upper-level flow is more easterly and the vertical shear and upper-level forcing from troughs or cold lows is weaker than is observed for the non-RI cases. Finally, the RI cases tend to move with the flow within a higher layer of the atmosphere than the non-RI cases. A simple technique for estimating the probability of RI is described. Estimates of the probability of RI are determined using the predictors for which statistically significant differences are found between the RI and non-RI cases. Estimates of the probability of RI are also determined by combining the five predictors that had the highest individual probabilities of RI. The probability of RI increases from 1% to 41% when the total number of thresholds satisfied increases from zero to five. This simple technique was used in real time for the first time during the 2001 Atlantic hurricane season as part of the Joint Hurricane Testbed (JHT).

### 中文翻译

> 本文利用美国国家飓风中心（NHC）和统计飓风强度预测方案（SHIPS）的数据库，考察北大西洋盆地快速增强热带气旋的大尺度特征。在本研究中，快速增强（RI）定义为 1989—2000 年期间北大西洋盆地热带气旋洋面上 24 小时强度变化的约第 95 百分位，这相当于 24 小时内最大持续地面风速增加 15.4 m s⁻¹（30 kt）。研究表明，31% 的全部热带气旋、60% 的飓风、83% 的强飓风，以及全部 4 级和 5 级飓风在其生命期内至少经历过一次 RI。本文将经历 RI 个例与未经历 RI 个例在初始时刻（t = 0 h）的平均条件进行对比。比较表明，RI 个例生成位置更偏南、偏西，移动具有更强的向西分量。此外，RI 个例在前 12 小时内的增强速率通常快于非 RI 个例。统计分析还表明，RI 个例距离其最大可能强度更远，其生成区域的海表温度更高、低对流层相对湿度更大。RI 个例还处于上层气流更偏东风、垂直切变以及来自槽或冷涡的高层强迫更弱的环境中。最后，与非 RI 个例相比，RI 个例倾向于随更高层的大气气流移动。文中描述了一种估计 RI 概率的简单方法：RI 概率通过 RI 与未 RI 个例之间存在统计显著差异的预报因子来确定；也通过组合单独 RI 概率最高的 5 个预报因子来确定。当满足阈值的预报因子总数从 0 增加到 5 时，RI 概率从 1% 升至 41%。该简单方法于 2001 年大西洋飓风季作为联合飓风试验台（JHT）的一部分首次投入实时使用。

### 翻译核对点（供验证）

- “over-water 24-h intensity changes” 指“洋面上 24 小时强度变化”（统计时只计海上时段），不是“24 小时以上”。
- “all category 4 and 5 hurricanes” 按萨菲尔-辛普森等级指全部 4 级和 5 级飓风。
- “major hurricanes” 业务上指 3–5 级飓风（“强飓风/大型飓风”）。
- “upper-level forcing from troughs or cold lows” 译“高层槽或冷涡的强迫”。
- 摘要里没有给出 30 kt 阈值对应的具体不确定区间，它是 1989–2000 北大西洋样本的第 95 百分位经验值，不应改写成“普适物理常数”。
