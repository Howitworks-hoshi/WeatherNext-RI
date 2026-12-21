# 20 葛晓琳等 (2025) — 基于降尺度台风模拟的海上风电有序避险时空优化调度策略（中文核心，行业交叉候选）

> 笔记状态：待核对（摘要见第五节：中文原文 + 期刊官方英文摘要）
> 所属模块：D（台风与近海风电安全运行交叉应用，原清单第 15 条候选）
> 对应本项目：阶段四（切出/暴风圈概率）→ 有序避险调度；AI 预报分辨率与降尺度需求

---

## 一、 完整题录信息

- **作者**：葛晓琳, 严鑫, 符杨, 沈文涛, 魏书荣, 郑小霞
- **年份**：2025
- **题名**：基于降尺度台风模拟的海上风电有序避险时空优化调度策略
- **期刊**：中国电机工程学报（Proceedings of the CSEE）
- **卷期页码**：45(19), 7575–7588
- **DOI**：10.13334/j.0258-8013.pcsee.240911
- **链接**：
  - PDF：https://epjournal.csee.org.cn/rc-pub/front/front-article/download/130481590/lowqualitypdf/基于降尺度台风模拟的海上风电有序避险时空优化调度策略.pdf
  - DOI：https://doi.org/10.13334/j.0258-8013.pcsee.240911
- **备注**：文章编号 0258-8013(2025)19-7575-14；与 19 篇同一团队（上海电力大学/教育部海上风电技术工程研究中心）。

---

## 二、 解决的核心科学/工程问题

1. 台风侵袭下，海上风机若全部按**传统自动切出策略**同时停机，会造成大规模停运，并引发显著的风电功率**爬坡事件（ramping）**，严重冲击并网系统。
2. 提出一种基于**降尺度台风模拟**的海上风电**有序避险时空优化调度策略**：先后解决“避险风况评估所需的高精度风场”“风机避险策略的差异化制定”“爬坡事件下风电波动的不确定性刻画”三个问题。
3. 通过算例仿真验证模型在兼顾经济性的同时实现海上风机安全有序避险。

---

## 三、 关键物理方程、指标定义或方法设计

1. **三部分方法（摘要）**
   - **降尺度台风模拟**：考虑到台风风圈预测精度难以适用于风机避险的风况评估，利用中尺度天气研究与预报模式（WRF）设计满足避险调度需求的降尺度模拟方案，在考虑海洋复杂情况的同时推演海上风电场风速风向信息；
   - **动态谱聚类**：针对台风路径演变过程中风机运行特性差异，构建海上风电场**尾流有向图**以实现风机**动态谱聚类**，避免风机自动切出的无序性；
   - **分布鲁棒优化**：引入**爬坡特征量**改进基于 **Wasserstein 距离**的不确定集，建立海上风电避险分布鲁棒优化模型。
2. **与本项目“风况预报”接口的关系**
   - 本文明确指出业务台风**风圈预测精度**难以直接用于风机级别的避险风况评估，因此用 WRF 降尺度；
   - 本项目则检验了 AI 集合模式在**风圈半径通道**（`WNC` 四象限 50/64 kt）与 **100 m 轮毂风场**（`WN2` 原生）两轨上的能力与边界：`WNC` 风圈可用（文昌/徐闻累计 `R50` 概率 78%–94%），而 `WN2` 的 `R50_NE` 通道塌缩（39.0 km vs 实况 222.2 km），100 m 网格在近眼墙强梯度区严重低估极值（≥32.9 m/s 概率仅 12.5%–31.2%）。

---

## 四、 对本项目大作业的具体支撑点

- **支撑“为什么不能直接把粗网格 AI 风场用来做风机级风险评估”**：本文的出发点是“台风风圈预测精度难以适用于风机避险风况评估”，于是采用 WRF 降尺度；本项目从 AI 模式角度给出定量证据：0.25° `WN2` 100 m 风速在文昌近海（距中心 16.7 km、实况峰值 64.3 m/s）均值仅 26.2 m/s、成员最大 35.4 m/s；`WN2` 风圈通道塌缩。两者共同指出：**AI 概率预报适合做风电场级/点位级提前预警，但要进入风机级载荷/调度决策，需要降尺度、标定风圈或站点订正**。
- **“自动切出导致大规模停运和功率爬坡” ↔ 本项目风险曲线的应用价值**：本项目给出风电场点位超越切出阈值（25 m/s）的**概率时间曲线**与累计概率（如 `WNC <2024` 对文昌/徐闻提前 72–90 h 的 `R50` 累计概率 78.1%–93.8%，`R64` 徐闻 53.1%；正常切出平均持续时长 9.6 h / 10.9 h）；这些概率时间曲线可以作为本文这类“有序避险时空优化调度”的上游输入，用于提前安排不同风机错峰切出、避开爬坡冲击。报告“行业交叉”一节可引用本文说明下游调度需求。
- **多时间尺度接口**：本项目给出 6 h 步长、120 h（5 天）的集合预报与提前 3 天以上预警窗口；本文的调度模型需要风速风向时空序列（降尺度）与爬坡不确定集。两者可衔接为“AI 集合 → 概率风况/风圈 → 降尺度/订正 → 避险调度”的链条，作为报告展望或行业建议。
- **山陀儿个例的警示**：本项目发现山陀儿这类弱引导滞留台风中，AI 集合单时刻 `R50` 概率峰值出现偏早（`10-01 18Z` 62.5% / `10-02 06Z` 75.0%），在实际登陆时刻 `10-03 06Z` 已降到 0.0% / 9.4%，存在“过早解除警报”风险；对有序避险调度而言，应使用**宽时间窗累计概率 + 移速/引导风订正**，不能只看单时刻曲线（可作为引用本文调度框架时的注意事项）。
- **与本项目“只算风速/风圈”的差别**：本文的调度模型考虑功率爬坡与经济性、尾流有向图与动态谱聚类；本项目只评估切出风速阈值与暴风圈覆盖概率，没有涉及机组调度、尾流或爬坡优化——可在局限性中说明，并建议作为后续交叉工作。

---

## 五、 摘要原文与翻译

### 中文摘要原文（中国电机工程学报，逐字，已整理 PDF 换行）

> 台风侵袭下海上风机受传统自动切出策略的影响致使大规模停运，引发的风电功率爬坡事件严重冲击并网系统，为此提出一种基于降尺度台风模拟的海上风电有序避险时空优化调度策略。首先，考虑到台风风圈预测精度难以适用于风机避险风况评估，利用中尺度天气研究与预报模式设计一种满足避险调度需求的降尺度台风模拟方案，在充分计及海洋复杂情况的同时推演海上风电场风速风向信息；其次，针对台风路径演变过程中风机运行特性差异导致避险策略的制定困难，构建海上风电场的尾流有向图以实现风机动态谱聚类，避免风机自动切出的无序性；最后，针对爬坡事件下风电波动规律无法准确刻画的问题，引入爬坡特征量改进基于Wasserstein距离的不确定集，建立海上风电避险分布鲁棒优化模型，以提升运行策略应对风电随机波动的能力。仿真结果表明，所提模型能够充分描述台风时空特性，在兼顾经济性的同时，实现海上风机安全有序避险。

### 期刊官方英文摘要（PDF 原文，逐字，断行已合并）

> The conventional automatic cut-out strategy for offshore wind farms during typhoons leads to large-scale shutdowns and triggers significant wind power ramping events. To address this issue, this paper proposes a spatiotemporal optimization scheduling strategy for the orderly avoidance of these ramping events. First, considering that the accuracy of typhoon prediction is difficult to apply to the assessment of wind conditions, a downscaled typhoon simulation scheme is designed using WRF to meet the needs of avoidance scheduling. Then, in response to the differences in operational features of wind turbines during the evolution of typhoon paths, complex risk avoidance strategies are formulated. A directed wake graph of offshore wind farms is constructed to achieve dynamic spectral clustering, avoiding the disorder of wind turbines automatically cutting out. Finally, in response to inaccurate description of wind power fluctuations under climbing events, the ramping feature is introduced to improve the uncertainty set based on Wasserstein distance, and a robust optimization model for risk avoidance distribution is established. The rationality and effectiveness of the proposed model is verified through numerical simulations.

### 翻译核对点（供验证）

- 本笔记的中英文摘要均来自期刊 PDF；官方英文与中文表述一一对应，可直接用于英文报告/图注。
- “传统自动切出策略”官方英文为 “conventional automatic cut-out strategy”；“有序避险” 官方英文为 “orderly avoidance”。
- “风圈预测精度难以适用于风机避险风况评估”官方英文作 “the accuracy of typhoon prediction is difficult to apply to the assessment of wind conditions”，含义是台风（风圈）预报精度不足以支撑风机级风况评估。
- “尾流有向图” = directed wake graph；“动态谱聚类” = dynamic spectral clustering；“分布鲁棒优化” = distributionally robust optimization；“Wasserstein 距离” 保留原名。
- “中尺度天气研究与预报模式” = WRF（Weather Research and Forecasting model）。
