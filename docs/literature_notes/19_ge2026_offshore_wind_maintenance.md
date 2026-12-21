# 19 葛晓琳等 (2026) — 考虑台风灾害链的海上风电预测性维护策略（中文核心，行业交叉候选）

> 笔记状态：待核对（摘要英文翻译见第五节）
> 所属模块：D（台风与近海风电安全运行交叉应用，原清单第 15 条候选）
> 对应本项目：阶段四（近海风电风险）的行业背景；多灾害/可靠性视角的扩展

---

## 一、 完整题录信息

- **作者**：葛晓琳, 潘彬宇, 符杨, 刘璐洁, 黄逸伟
- **年份**：2026
- **题名**：考虑台风灾害链的海上风电预测性维护策略
- **期刊**：中国电机工程学报（Proceedings of the CSEE）
- **卷期页码**：46(2), 582–594
- **DOI**：10.13334/j.0258-8013.pcsee.241888
- **链接**：
  - 中文页：https://epjournal.csee.org.cn/zh/article/doi/10.13334/j.0258-8013.pcsee.241888/
  - 英文页：https://epjournal.csee.org.cn/en/article/doi/10.13334/j.0258-8013.pcsee.241888/

---

## 二、 解决的核心科学/工程问题

1. 台风极端天气会诱发强风、暴雨、风暴潮等**灾害链**，传统海上风电运维策略只考虑台风风速，难以全面刻画台风对风机可靠度的影响。
2. 台风及其灾害链对海上风机各部件冲击机理与载荷特性不同，导致可靠度建模困难；SCADA 关联数据隐含的时空关系复杂，难以准确描述机组态势。
3. 提出考虑台风灾害链的海上风电**预测性维护策略**：在部件故障率差异化建模、机组态势感知和不同时间尺度维护策略协调三方面进行改进。

---

## 三、 关键物理方程、指标定义或方法设计

1. **三部分方法设计（摘要）**
   - **多灾害联合建模**：构建基于 **3-D Vine Copula** 的多灾害联合模型，对台风灾害链下各部件**故障率增量**进行差异化建模；
   - **机组态势感知**：将**信息熵**和**循环神经网络（RNN）** 引入**时序卷积网络（TCN）**，构建机组态势感知模型，并修正台风灾害链下基于态势感知的可靠度；
   - **多时间粒度分层预测性维护**：针对态势变化与台风灾害链耦合导致可靠度下降、不同时间尺度维护策略需要协调的问题，构建海上风电机组多时间粒度分层预测性维护策略。
2. **验证**：通过算例仿真验证模型和方法有效性。
3. **与本项目“单一致灾因子/单阈值”的关系**
   - 本项目阶段四主要用**风速阈值**判据：`WNC` 四象限 50/64 kt 风圈（50 kt ≈ 25.7 m/s，紧贴风机 25 m/s 切出阈值）与 `WN2` 原生 100 m 风速 ≥25 m/s 的集合超越概率；
   - 该文则把风速放进“强风—暴雨—风暴潮”**灾害链**和部件故障率/维护决策框架；可引用于本项目局限性/展望，说明风电风险不只是瞬时切出，还涉及多灾种联合、可靠度与维修策略。

---

## 四、 对本项目大作业的具体支撑点

- **行业交叉部分的权威中文文献支撑**：本项目的交叉问题是“面向近海风电场的抗台风切出（cut-out）预警决策”，该文来自《中国电机工程学报》海上风电方向（上海电力大学团队），可作为“台风—海上风电”交叉研究的代表性文献，说明本项目切入的行业问题真实且有工程需求。
- **为“只看风速不够”提供依据**：本项目用 25 m/s 切出阈值与 50/64 kt 风圈评估风电场风险，该文指出传统运维仅考虑台风风速难以全面刻画风机可靠度，需要考虑强风、暴雨、风暴潮的灾害链与部件故障率；报告可在“局限与展望”中写明本项目仅评估风速阈值/暴风圈覆盖概率，未涉及降水、海浪、风暴潮与部件可靠性建模。
- **与“提前量”的衔接**：本项目给出 `WNC <2024` 对文昌/徐闻风电场的累计 `R50` 概率提前量 72–90 h（如 `09-02 12Z` 起报文昌 78.1% @84 h、徐闻 81.2% @90 h；`09-03 00Z` 起报达到 81.2% @72 h、93.8% @78 h），并指出 `WN2` 的 `R50_NE` 通道塌缩（39.0 km vs `WNC` 163.7 km vs 实况 222.2 km）与 100 m 网格对 ≥32.9 m/s 载荷的概率低估（12.5%–31.2%）。这些可作为“预测性维护/有序避险调度”的上游气象输入；该文聚焦下游可靠度/维护模型，两者结合正好构成从“集合概率预警”到“运维决策”的链条。
- **注意区分尺度与对象**：该文面向单台风机部件故障率/检修决策，本项目面向风电场点位是否落入台风风圈/切出阈值的概率时间曲线；引用时不要把“预测性维护策略”与本项目的“切出（cut-out）预警”混为一谈，可写“互补的下游决策环节”。
- **引用注意**：该文卷期页码与出版时间以期刊页面元数据为准（页面显示 2026, 46(2): 582–594；如提交前发现更新请以官网为准）。

---

## 五、 摘要原文与翻译

### 中文摘要原文（中国电机工程学报，逐字）

> 台风极端天气会诱发强风、暴雨、风暴潮等灾害链，传统海上风电运维策略仅考虑台风风速，难以全面地刻画台风对风机可靠度的影响，为此该文提出一种考虑台风灾害链的海上风电预测性维护策略。首先，针对台风及其灾害链对海上风机各部件冲击机理与载荷特性不同导致可靠度建模困难的问题，构建一种基于3-D Vine Copula的多灾害联合模型，对部件故障率增量进行差异化建模；其次，为解决台风等复杂海况下数据采集与监视控制系统(supervisory control and data acquisition，SCADA)关联数据隐含时空关系复杂难以准确描述态势的问题，将信息熵和循环神经网络引入时序卷积网络中，提出一种机组态势感知模型并修正台风灾害链下基于态势感知的可靠度；最后，针对态势变化和台风灾害链耦合影响下风机可靠度下降引发的不同时间尺度维护策略协调问题，构建海上风电机组多时间粒度分层预测性维护策略。通过算例仿真验证所提模型和方法的有效性。

### 英文参考翻译（笔记作者自译，供报告英文摘要/图注参考）

> Extreme typhoon weather can induce disaster chains such as strong winds, heavy rainfall, and storm surges. Conventional offshore wind operation and maintenance (O&M) strategies consider only typhoon wind speed, making it difficult to comprehensively characterize the impact of typhoons on wind turbine reliability. Therefore, this paper proposes a predictive maintenance strategy for offshore wind power considering typhoon disaster chains. First, to address the difficulty of reliability modeling caused by different impact mechanisms and load characteristics of typhoons and their disaster chains on offshore wind turbine components, a multi-hazard joint model based on a 3-D Vine Copula is constructed to model the increments of component failure rates differentially. Second, to address the problem that the implicit spatiotemporal relationships in supervisory control and data acquisition (SCADA) data under complex sea conditions such as typhoons are complex and difficult to accurately describe the situation, information entropy and a recurrent neural network are introduced into a temporal convolutional network to propose a wind turbine situation awareness model, and the situation-awareness-based reliability under typhoon disaster chains is corrected. Finally, to address the coordination problem of maintenance strategies at different time scales caused by reliability degradation under the coupled influence of situation changes and typhoon disaster chains, a multi-time-granularity hierarchical predictive maintenance strategy for offshore wind turbines is constructed. The effectiveness of the proposed model and method is verified by case simulations.

### 翻译核对点（供验证）

- “灾害链” = disaster chain；“预测性维护” = predictive maintenance；“风电运维” = wind power operation and maintenance (O&M)。
- “3-D Vine Copula” 为 Copula 函数专名，保留英文写法；“部件故障率增量” = increments of component failure rates。
- “态势感知” = situation awareness；“时序卷积网络” = temporal convolutional network (TCN)；“循环神经网络” = recurrent neural network (RNN)。
- “多时间粒度分层” = multi-time-granularity hierarchical；“算例仿真” = case simulations。
- 原文中的“数据采集与监视控制系统（SCADA）”英文全称按原文保留；英文参考翻译中为规范写法补上了括号缩写。
