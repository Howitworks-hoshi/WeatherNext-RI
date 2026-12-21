# 14 胡景瀚等 (2026) — 基于 XGBoost 的高空出流型与西北太平洋台风快速强度变化对比分析（中文核心）

> 笔记状态：待核对（摘要英文翻译见第五节；该文为网络首发，卷期页码待补）
> 所属模块：A（高层出流通道，原清单第 6 条候选，中文）
> 对应本项目：高层辐散/出流因子（阶段二）、AI 分类与物理诊断结合（主题 A2）

---

## 一、 完整题录信息

- **作者**：胡景瀚, 梁佳, 李艳, 倪钟萍
- **年份**：2026（网络首发日期 2026-04-14；卷期页码待正式出版后补）
- **题名**：基于XGBoost算法的高空出流影响西北太平洋台风强度快速变化的对比分析
- **期刊**：大气科学（Chinese Journal of Atmospheric Sciences）
- **卷期页码**：网络首发（暂无卷期页码）
- **DOI**：10.3878/j.issn.1006-9895.2604.26024
- **链接**：https://www.iapjournals.ac.cn/dqkx/article/doi/10.3878/j.issn.1006-9895.2604.26024

---

## 二、 解决的核心科学/工程问题

1. 西北太平洋台风的高空出流形态如何影响其**快速增强（RI）**与**快速减弱（RW）**事件？
2. 基于 Chen and Gray (1985) 提出的四种台风高空出流型，利用 1979–2022 年 6–10 月西北太平洋台风多源观测资料，用 **XGBoost** 实现客观出流分型。
3. 对比不同出流型下 RI 与 RW 事件的统计特征、大尺度环境条件以及台风内部结构（暖心、次级环流）差异，为理解 RI/RW 物理机制提供观测依据。

---

## 三、 关键物理方程、指标定义或方法设计

1. **四种出流型（Chen & Gray 1985 分类）**
   - **SE**：Single-channel Outflow equatorward，单通道向赤道型；
   - **SP**：Single-channel Outflow poleward，单通道向极地型；
   - **D**：Dual-channel Outflow，双通道型；
   - **N**：No Outflow Channel，无出流通道型。
2. **方法**
   - **XGBoost（极端梯度提升）** 用于出流客观分型；
   - 资料：1979–2022 年 6–10 月（JJA–OCT）西北太平洋台风多源观测资料；
   - 事件：RI（快速增强）与 RW（快速减弱）——摘要未给出具体阈值，引用时标“按该文定义”。
3. **主要结论（摘要）**
   - 频次：SE 最高，多出现在 8–9 月；D 与 SP 较少，但多出现在 10 月，且出流较强时分别更有利于 RI 和 RW。
   - 时间：RI 事件多集中在台风生成后 **12–60 h**，其中 N 型起始强度最弱；RW 事件集中在最大强度后 **12–72 h**，SE 型发生最快、SP 型最慢。
   - 空间：RI 事件集中在热带地区呈纬向分布，SP 型位置偏北；RW 事件呈西南—东北走向，N 型偏南。
   - 环境：高海温、湿中层、弱垂直切变对各类 RI 均有重要贡献；RW 因出流型而异——D 型与 SP 型主要受海温下降、中层干空气侵入及切变增大影响，N 型受干空气与切变共同作用，SE 型则处于相对有利 RI 的环境中（其 RW 机制需特别关注）。
   - 结构：RI-D 与 RI-SE 暖心增温显著且伸展深厚，低层辐合加强；RW 过程中 D 型暖心迅速减弱下移，SP 型变化滞后，SE 型相对稳定；高空辐散与出流减弱是重要特征。

---

## 四、 对本项目大作业的具体支撑点

- **为“高层辐散流出”环境因子提供更细的出流型视角**：本项目在 README/阶段二把“高层辐散流出”列为天气尺度环境强迫之一，并在阶段二计算了 `core_div200_300km`（内核 200 hPa 高层辐散）；该文表明，仅看面积平均出流不够，**出流通道类型（SE/SP/D/N）** 也与 RI/RW 及环境条件显著相关。本项目阶段二 `+18 h` 组间 `core_div200_300km` 差异边缘显著（`p=0.041`）但全 32 成员相关不显著（`r=+0.13`），且 `+24..+54 h` 转为负相关——可用本文为“平均高层辐散不足以代表有效出流结构”提供中文文献支撑，并将“在 WN-C 13 层输出（顶层 50 hPa，200 hPa 为高空出流标准层）上开展 200 hPa 方位角出流通道分型”列为未来工作（注：实际限制在于区域裁剪边界范围及尚未实现方位角通道分类）。
- **与本项目 `Exp-Shear` 的呼应**：该文指出弱垂直切变、湿中层、高海温对各类 RI 都重要；RW 事件多与中层干空气侵入和切变增大有关——与本项目 `Exp-Dry`（中低层水汽削减导致削弱）和 `Exp-Shear10`（切变增强导致网格 $\bar\zeta_{850}$ 单调减弱）的方向一致，可用于结果讨论中作为观测统计证据。
- **AI + 物理诊断的方法论范例（主题 A2）**：该文用 XGBoost 做客观分型再结合动力诊断，与本项目“用 AI 概率模式 + 涡度/因果诊断审计机制”的思路同属“AI 作为研究工具”；可在报告“AI 对本研究的帮助”部分作为对照（机器学习用于特征分类 vs 本项目用于生成概率情景与反事实试验）。
- **样本外与个例边界**：该文资料覆盖 1979–2022 年，不包含 2024 年“摩羯/山陀儿”，可作为**独立气候统计背景**；它给出的是西北太平洋统计规律，不能直接外推为“摩羯”的因果结论；而本项目提供的是 2024 年严格样本外个例的过程级证据，两者互补。
- **引用注意**：该文为 2026 年网络首发，正式卷期页码尚未见刊；报告参考文献可写“胡景瀚, 梁佳, 李艳, 等. 基于XGBoost算法的高空出流影响西北太平洋台风强度快速变化的对比分析[J]. 大气科学, 网络首发, DOI: 10.3878/j.issn.1006-9895.2604.26024.” 并在提交前查是否已更新正式卷期页码。

---

## 五、 摘要原文与翻译

### 中文摘要原文（大气科学，逐字，已去除 HTML 标签）

> 本研究基于Chen and Gray（1985）提出的四种台风高空出流型，利用1979～2022年6～10月西北太平洋台风的多源观测资料，采用极端梯度提升算法（XGBoost）实现出流客观分型，对比了不同出流型下典型台风快速增强（Rapid intensification，RI）与快速减弱（Rapid Weakening，RW）事件的统计特征、大尺度环境条件及台风内部结构差异。单通道向赤道（Single-channel Outflow equatorward，SE）型频次最高，多见于8～9月；双通道（Dual-channel Outflow，D）型和单通道向极地（Single-channel Outflow poleward，SP）型频次较少但多现于10月，当其出流较强时分别更有利于RI和RW发生。RI事件多集中在台风生成后12～60小时，其中无通道（No Outflow Channel，N）型起始强度最弱；RW事件则集中于最大强度后12～72小时，SE型发生最快，SP型最慢。RI事件集中在热带地区呈纬向分布，但SP型位置偏北；RW事件则呈西南-东北走向，但N型偏南。合成对比分析表明，高海温、潮湿中层和弱垂直风切变对各类RI均有重要贡献，而RW事件因出流型而异：D型与SP型主要受海温下降、中层干空气侵入及垂直风切变增大影响，N型受干空气与切变共同作用，SE型则处于相对有利RI的环境中，其RW机制需特别关注。台风暖心与次级环流演变表明，RI-D与RI-SE台风暖心增温显著且伸展深厚，低层辐合加强；RW过程中D型台风暖心迅速减弱下移，SP型变化滞后，SE型结构相对稳定，高空辐散与出流减弱是重要特征。本研究揭示了不同高空出流型影响下的台风强度快速变化事件的特征和差异，为深入理解RI与RW的物理机制提供了观测依据。

### 英文参考翻译（笔记作者自译，供报告英文摘要/图注参考）

> Based on the four upper-level outflow types for typhoons proposed by Chen and Gray (1985), this study uses multi-source observational data of western North Pacific typhoons during June–October in 1979–2022 and applies the extreme gradient boosting (XGBoost) algorithm to achieve objective outflow classification. It compares the statistical characteristics, large-scale environmental conditions, and inner-core structural differences of typical rapid intensification (RI) and rapid weakening (RW) events under different outflow types. The single-channel outflow equatorward (SE) type is the most frequent, mostly occurring in August–September; the dual-channel outflow (D) type and the single-channel outflow poleward (SP) type are less frequent but mostly occur in October, and when their outflow is strong they favor RI and RW occurrence, respectively. RI events are mostly concentrated 12–60 h after typhoon formation, with the no-outflow-channel (N) type having the weakest initial intensity; RW events are concentrated 12–72 h after maximum intensity, occurring fastest in the SE type and slowest in the SP type. RI events are concentrated in the tropics with a zonal distribution, but the SP type is located farther north; RW events show a southwest–northeast orientation, but the N type lies farther south. Composite comparison analyses show that high sea surface temperatures, moist mid-levels, and weak vertical wind shear make important contributions to all types of RI, whereas RW events vary by outflow type: the D and SP types are mainly affected by SST decrease, mid-level dry-air intrusion, and increased vertical wind shear; the N type is affected by the combined effects of dry air and shear; and the SE type is in an environment relatively favorable for RI, and its RW mechanism needs particular attention. Evolution of the typhoon warm core and secondary circulation shows that warm-core warming in RI-D and RI-SE typhoons is significant and extends deeply, with strengthened low-level convergence; during RW, the warm core of the D type weakens rapidly and descends, the SP type changes with a lag, and the SE type remains relatively stable; weakened upper-level divergence and outflow are important features. This study reveals the characteristics and differences of typhoon rapid intensity change events under the influence of different upper-level outflow types, providing an observational basis for an in-depth understanding of the physical mechanisms of RI and RW.

### 翻译核对点（供验证）

- 四类缩写规范：SE = single-channel outflow equatorward；SP = single-channel outflow poleward；D = dual-channel outflow；N = no outflow channel。
- “快速减弱” = Rapid Weakening (RW)，注意不是“快速增强”。
- “极端梯度提升算法” = extreme gradient boosting (XGBoost)。
- “暖心” = warm core；“次级环流” = secondary circulation；“中层干空气侵入” = mid-level dry-air intrusion。
- “呈纬向分布/呈西南—东北走向” = zonal distribution / southwest–northeast orientation。
- 该文为网络首发，原文摘要与卷期信息请以期刊页面最终版本为准。
