# 02 Price et al. (2025) — GenCast：基于扩散的全球概率集合预报

> 笔记状态：待核对（摘要翻译见第五节）
> 所属模块：B（AI 全球气象与概率集合大模型）
> 对应本项目：阶段一（0.25° 网格平滑上限、概率集合范式对照）、阶段四（极端风速与风电）

---

## 一、 完整题录信息

- **作者**：Price, I., Sanchez-Gonzalez, A., Alet, F., Andersson, T. R., El-Kadi, A., Masters, D., Ewalds, T., Stott, J., Mohamed, S., Battaglia, P., Lam, R., & Willson, M.
- **年份**：2025
- **题名**：*Probabilistic weather forecasting with machine learning*
- **期刊**：*Nature*
- **卷期页码**：637(8044), 84–90
- **DOI**：10.1038/s41586-024-08252-9
- **链接**：https://www.nature.com/articles/s41586-024-08252-9

---

## 二、 解决的核心科学/工程问题

1. 天气预报本质上具有不确定性，决策需要知道可能情景的范围及其概率，而此前多数 AI 气象模型只做单一确定性预报，无法表达不确定性与估计风险。
2. 已有的机器学习天气预报（MLWP）在概率技巧上仍不及最先进的数值集合预报（ECMWF ENS）。
3. 提出 GenCast：一种基于机器学习的概率天气模型，生成全球 15 天随机集合预报，在技巧和速度上超过 ENS，并改进极端天气、热带气旋路径与风电功率的预测。

---

## 三、 关键物理方程、指标定义或方法设计

1. **模型形态**：生成式概率天气预报模型（扩散模型范式），从学到的条件分布中采样生成集合成员，而不是给出单一确定性状态。
2. **关键规格（摘要与正文）**
   - 起报至 **15 天**，时间步长 **12 h**；
   - 全球 **0.25°** 经纬度分辨率；
   - 覆盖 **80+** 个地面与大气变量；
   - 生成一次集合仅需约 **8 分钟**；
   - 训练数据：数十年再分析资料。
3. **评估指标与基准**
   - 与 ECMWF 业务集合预报 **ENS** 对比：在所评估的 **1,320 个目标中 97.2%** 上技巧更高；
   - 对极端天气、热带气旋路径、风电功率的预测更优。
4. **与 FGN 的关系**：FGN（WeatherNext 2 架构，见 01 篇）的模型骨架与 GenCast 的 denoiser 类似，但用“32 维全局噪声注入条件归一化层 + 边缘 CRPS 训练”替代了扩散采样；WN-C 论文中把在 HRES-fc0 上微调并做强度去偏的 GenCast 作为强基线。

---

## 四、 对本项目大作业的具体支撑点

- **支撑阶段一“0.25° 网格平滑上限”的文献背景**：GenCast 这类 0.25° 全球 AI 模型使用的粗分辨率分析场无法分辨台风眼墙峰值风速，直接影响强度预报（WN-C 论文也明确指出这一点）。本项目的定量对照：实况 IBTrACS 峰值 74.6 m/s、最低气压 907.0 hPa；同分辨率 ERA5 网格峰值 $V_{10\mathrm{m}}$ 仅 26.9 m/s（约实况 36%）、MSLP 969.0 hPa；`WNC <2024` 网格峰值 30.7 m/s（约 41%）、MSLP 959.2 hPa；末端诊断头把峰值恢复到 58.4 m/s（78.3%）。这说明“网格极值”与“台风极值”之间存在系统性尺度差，适合用 GenCast/GraphCast 一系文献来解释。
- **支撑 `WN2` 原生 100 m 风场低估极端载荷的讨论**：在文昌近海（距实况中心 16.7 km，实况 $V_{\max}=64.3$ m/s、RMW 22.2 km），`WN2` 0.25° 原生 100 m 网格风速集合均值仅 26.2 m/s、32 成员最大 35.4 m/s（ERA5 100 m 为 28.8 m/s），超过 32.9 m/s 的概率仅 21.9%，难以反映 IEC I 类风机 50 m/s 极端参考风速量级的眼墙载荷。
- **支撑行业交叉（阶段四）**：GenCast 原论文就把**风电功率**列为评估应用之一，与本项目“近海风电切出（cut-out）预警”的交叉方向一致；本项目进一步指出：常规 25 m/s 切出阈值可由 `WN2` 100 m 风场检出（文昌/徐闻/阳江累计概率 75.0%/71.9%/68.8%），但极端载荷仍需台风专用版 WN-C 的标定风圈（`R50`/`R64`）双轨融合。
- **方法对照**：GenCast 的扩散采样没有 FGN 那种“固定一个低维噪声向量即可逐成员配对”的确定性结构，因此本项目的初值反事实因果实验选择在 FGN 架构的 `WNC <2024` 上以 `固定 z_m` 实现；这是两类概率生成范式在“可干预性”上的差异，可写进报告方法或讨论部分。

---

## 五、 摘要原文与中文翻译

### 英文原文（Nature 摘要，原文文献上标编号已略去）

> Weather forecasts are fundamentally uncertain, so predicting the range of probable weather scenarios is crucial for important decisions, from warning the public about hazardous weather to planning renewable energy use. Traditionally, weather forecasts have been based on numerical weather prediction (NWP), which relies on physics-based simulations of the atmosphere. Recent advances in machine learning (ML)-based weather prediction (MLWP) have produced ML-based models with less forecast error than single NWP simulations. However, these advances have focused primarily on single, deterministic forecasts that fail to represent uncertainty and estimate risk. Overall, MLWP has remained less accurate and reliable than state-of-the-art NWP ensemble forecasts. Here we introduce GenCast, a probabilistic weather model with greater skill and speed than the top operational medium-range weather forecast in the world, ENS, the ensemble forecast of the European Centre for Medium-Range Weather Forecasts. GenCast is an ML weather prediction method, trained on decades of reanalysis data. GenCast generates an ensemble of stochastic 15-day global forecasts, at 12-h steps and 0.25° latitude–longitude resolution, for more than 80 surface and atmospheric variables, in 8 min. It has greater skill than ENS on 97.2% of 1,320 targets we evaluated and better predicts extreme weather, tropical cyclone tracks and wind power production. This work helps open the next chapter in operational weather forecasting, in which crucial weather-dependent decisions are made more accurately and efficiently.

### 中文翻译

> 天气预报从根本上具有不确定性，因此预测可能天气情景的范围对于重要决策至关重要——从向公众发布危险天气预警，到规划可再生能源利用。传统上，天气预报基于数值天气预报（NWP），依赖对大气物理过程的模拟。近期，基于机器学习（ML）的天气预报（MLWP）取得了进展，产生了比单一 NWP 模拟预报误差更小的机器学习模型。然而，这些进展主要集中于单一的确定性预报，无法表达不确定性并估计风险。总体而言，MLWP 在准确性和可靠性上仍不如最先进的 NWP 集合预报。本文提出 GenCast：一种概率天气模型，其技巧和速度均优于世界上顶级的业务中期天气预报系统——欧洲中期天气预报中心（ECMWF）的集合预报系统 ENS。GenCast 是一种机器学习天气预报方法，用数十年的再分析数据训练。GenCast 可在 8 分钟内生成时间步长 12 h、0.25° 经纬度分辨率、覆盖 80 多个地面与大气变量的 15 天全球随机集合预报。在我们评估的 1,320 个目标中，它在 97.2% 的目标上技巧优于 ENS，并能更好地预测极端天气、热带气旋路径和风电功率。这项工作有助于开启业务天气预报的新篇章：依赖天气的关键决策将能更准确、更高效地作出。

### 翻译核对点（供验证）

- “stochastic 15-day global forecasts” 译为“15 天全球随机集合预报”，“stochastic” 指每次采样具有随机性。
- “at 12-h steps” 原文指时间步长 12 小时（不是 12 小时间隔的初始场频率）。
- “top operational medium-range weather forecast” 指 ENS（ECMWF 集合预报系统），ENS 是具体系统名，翻译中保留缩写。
- 摘要原文中的上标文献编号（如 references 1–4）已按要求略去，不影响语义。
