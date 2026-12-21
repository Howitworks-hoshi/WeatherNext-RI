# 文献阅读清单与笔记规范（已完成 26 篇：25 篇中英文文献 + 1 项国际标准）

根据课程要求，小组需共同完成不少于 **15 篇**高质量文献精读与整理，兼顾**热带气旋动力学经典文献**、**近 5 年 AI 气象大模型前沿文献**、**因果推断方法文献**、**中文核心期刊文献**以及**近海风电行业交叉文献**。当前已完成 **26 篇**单篇卡片（英文 18 篇/标准、中文 8 篇，其中已同步补齐“山陀儿”双台风对比所需的引导气流、冷尾流与 SSR 口径文献），索引与核对备忘见 [00_INDEX.md](00_INDEX.md)。

---

## 一、 核心文献模块结构

- **模块 A（台风快速增强、涡度收支、路径引导与海气冷尾流机理）**：涵盖 Emanuel (1986)、Kaplan & DeMaria (2003)、Rogers et al. (2013)、Montgomery & Smith (2014，*AMOJ*)、Chan & Gray (1982)、Price (1981)、Shi & Chen (2021)，以及《气象》(2026 摩羯专文)、《应用气象学报》(2017 威马逊)、《气候与环境研究》(2022 海高斯/天鸽)、《热带气象学报》(2018 SANBA)、《大气科学》(2026 XGBoost 出流分型) 5 篇中文核心论文。
- **模块 B（近 5 年 AI 气象大模型、动力学审计与集合可靠性）**：涵盖 Pangu-Weather (2023)、GraphCast (2023)、GenCast (2025)、FGN / WeatherNext 2 (2025)、WeatherNext Cyclones (*Nature*, 2026)、Hakim & Masanam (2024，*AIES*，*Dynamical Tests of a Deep Learning Weather Prediction Model*)，以及集合离散度—技巧比（SSR）口径出处 Fortin et al. (2014，*JHM*)。
- **模块 C（地球系统因果推断与反事实方法论）**：涵盖 Runge et al. (2019，*Nature Communications*) 与 Pearl (2009，*Causality* 第 2 版)。
- **模块 D（台风与近海风电安全运行交叉应用）**：涵盖《中国电机工程学报》(2025、2026) 与《中国工程科学》(2014) 3 篇中文核心论文、*PNAS* (2012) 海上风电飓风概率风险经典论文，以及国际工程标准 IEC 61400-1:2019（Ed. 4.0，含热带气旋 Class T `57 m/s` 规范）。

---

## 二、 文献阅读进度登记表

| 编号 | 第一作者与年份 | 标题简写 / 核心主题 | 语言 | 所属模块 | 状态 | 笔记链接 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 01 | Alet et al. (2025) | FGN / WeatherNext 2 (`arXiv:2506.10772`) | 英文 | B | 已完成并核对 | [01_alet2025_fgn.md](01_alet2025_fgn.md) |
| 02 | Price et al. (2025) | GenCast (*Nature*, 637: 84–90) | 英文 | B | 已完成并核对 | [02_price2025_gencast.md](02_price2025_gencast.md) |
| 03 | Kaplan & DeMaria (2003) | 北大西洋 RI 30 kt/24 h 阈值与环境特征 (*WAF*) | 英文 | A | 已完成并核对 | [03_kaplan_demaria2003.md](03_kaplan_demaria2003.md) |
| 04 | Rogers et al. (2013) | 增强中与稳态台风内核多普勒结构差异 (*MWR*) | 英文 | A | 已完成并核对 | [04_rogers2013_inner_core.md](04_rogers2013_inner_core.md) |
| 05 | Runge et al. (2019) | 地球系统时间序列因果推断框架 (*Nat. Commun.*) | 英文 | C | 已完成并核对 | [05_runge2019_causal.md](05_runge2019_causal.md) |
| 06 | Alet et al. (2026) | WeatherNext Cyclones 业务热带气旋预报 (*Nature*) | 英文 | B | 已完成并核对 | [06_weathernext_cyclones_2026.md](06_weathernext_cyclones_2026.md) |
| 07 | Emanuel (1986) | 热带气旋海气相互作用理论与 MPI (*JAS*) | 英文 | A | 已完成并核对 | [07_emanuel1986_mpi.md](07_emanuel1986_mpi.md) |
| 08 | Montgomery & Smith (2014) | 热带气旋增强的四种范式 (*AMOJ*) | 英文 | A | 已完成并核对 | [08_montgomery_smith2014_paradigms.md](08_montgomery_smith2014_paradigms.md) |
| 09 | 杨国杰等 (2026) | 超强台风“摩羯”强度异常变化特征及成因（《气象》） | 中文 | A | 已完成并核对 | [09_yang2026_yagi.md](09_yang2026_yagi.md) |
| 10 | 程正泉等 (2017) | 超强台风威马逊快速增强及环流特征（《应用气象学报》） | 中文 | A | 已完成并核对 | [10_cheng2017_rammasun.md](10_cheng2017_rammasun.md) |
| 11 | 周冠博等 (2022) | “海高斯”和“天鸽”快速加强对比（《气候与环境研究》） | 中文 | A | 已完成并核对 | [11_zhou2022_haigao_tiange.md](11_zhou2022_haigao_tiange.md) |
| 12 | 温晓培等 (2018) | 超强台风 SANBA 涡度及环流收支诊断（《热带气象学报》） | 中文 | A | 已完成并核对 | [12_wen2018_sanba_vorticity_budget.md](12_wen2018_sanba_vorticity_budget.md) |
| 13 | Shi & Chen (2021) | 垂直风切变下高空出流结构对 RI 的意义 (*MWR*) | 英文 | A | 已完成并核对 | [13_shi2021_outflow_vws.md](13_shi2021_outflow_vws.md) |
| 14 | 胡景瀚等 (2026) | XGBoost 高空出流分型与 RI/RW 对比（《大气科学》网络首发） | 中文 | A | 已完成并核对 | [14_hu2026_xgboost_outflow.md](14_hu2026_xgboost_outflow.md) |
| 15 | Bi et al. (2023) | Pangu-Weather 三维深度网络中期预报 (*Nature*) | 英文 | B | 已完成并核对 | [15_bi2023_pangu.md](15_bi2023_pangu.md) |
| 16 | Lam et al. (2023) | GraphCast 全球中期天气预报 (*Science*) | 英文 | B | 已完成并核对 | [16_lam2023_graphcast.md](16_lam2023_graphcast.md) |
| 17 | Hakim & Masanam (2024) | 深度学习天气模式动力学检验 (*AIES*) | 英文 | B | 已完成并核对 | [17_hakim_masanam2024_dynamical_tests.md](17_hakim_masanam2024_dynamical_tests.md) |
| 18 | Pearl (2009) | *Causality* 结构因果模型与反事实（第 2 版专著） | 英文 | C | 已完成并核对 | [18_pearl2009_causality.md](18_pearl2009_causality.md) |
| 19 | 葛晓琳等 (2026) | 考虑台风灾害链的海上风电预测性维护（《中国电机工程学报》） | 中文 | D | 已完成并核对 | [19_ge2026_offshore_wind_maintenance.md](19_ge2026_offshore_wind_maintenance.md) |
| 20 | 葛晓琳等 (2025) | 降尺度台风模拟海上风电有序避险调度（《中国电机工程学报》） | 中文 | D | 已完成并核对 | [20_ge2025_downscaled_typhoon_scheduling.md](20_ge2025_downscaled_typhoon_scheduling.md) |
| 21 | 申新贺等 (2014) | 风电机组台风适应性设计方法研究（《中国工程科学》） | 中文 | D | 已完成并核对 | [21_shen2014_wind_turbine_typhoon_design.md](21_shen2014_wind_turbine_typhoon_design.md) |
| 22 | Chan & Gray (1982) | 热带气旋移动与环境引导气流关系 (*MWR*) | 英文 | A | 已完成并核对 | [22_chan_gray1982_steering.md](22_chan_gray1982_steering.md) |
| 23 | Price (1981) | 上层海洋对飓风响应与冷尾流机制 (*JPO*) | 英文 | A | 已完成并核对 | [23_price1981_cold_wake.md](23_price1981_cold_wake.md) |
| 24 | Fortin et al. (2014) | 集合离散度与集合平均 RMSE 匹配关系 (*JHM*) | 英文 | B/C | 已完成并核对 | [24_fortin2014_ssr.md](24_fortin2014_ssr.md) |
| 25 | Rose et al. (2012) | 飓风对海上风电机组损毁风险量化 (*PNAS*) | 英文 | D | 已完成并核对 | [25_rose2012_hurricane_offshore_wind.md](25_rose2012_hurricane_offshore_wind.md) |
| 26 | IEC (2019) | IEC 61400-1:2019 (Ed. 4.0) 热带气旋 Class T 标准 | 英文 | D | 已完成并核对 | [26_iec61400_1_2019_class_t.md](26_iec61400_1_2019_class_t.md) |

---

## 三、 单篇文献笔记命名与内容规范

本目录单篇卡片按 `<编号>_<第一作者><年份>_<主题简写>.md` 命名，统一包含五部分内容，便于后续直接整合为报告综述与参考文献列表：

1. **完整题录信息**（作者、年份、期刊/出版社、卷期页码与 DOI）
2. **解决的核心科学/工程问题**
3. **关键物理方程、指标定义或方法设计**
4. **对本项目大作业的具体支撑点**（精确对应阶段 1–4 及山陀儿实验图号与统计量）
5. **摘要原文与中文翻译 / 标准适用范围说明**（附术语翻译核对点）
