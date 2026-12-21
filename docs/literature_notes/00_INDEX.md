# 文献笔记总索引（26 篇：25 篇中英文论文/专著 + 1 项国际工程标准）

> 本目录共 26 份单篇卡片，每篇包含：一、完整题录信息；二、核心科学/工程问题；三、关键物理方程、指标或方法；四、对本项目大作业的支撑点；五、摘要原文与翻译（或核心要点与标准说明）。
> 课程要求 $\ge 15$ 篇中英文文献；本批完整覆盖原“摩羯”主线线索池全部 15 条，并补充了“山陀儿”双台风对比（引导气流、冷尾流、SSR 口径）与国际海上风电英文顶刊/IEC 标准共 5 篇。

## 一、与研究模块及线索池的对应关系

| 模块与方向 | 对应笔记文件 | 说明 |
|---|---|---|
| A1. 海气相互作用与 MPI / 冷尾流 | `07_emanuel1986_mpi.md`、`23_price1981_cold_wake.md` | MPI 理论基础；慢移/滞留台风上层海洋冷尾流负反馈（支撑山陀儿衰减讨论） |
| A2. RI 阈值与内核/范式经典机理 | `03_kaplan_demaria2003.md`、`04_rogers2013_inner_core.md`、`08_montgomery_smith2014_paradigms.md` | 30 kt/24 h 阈值；机载多普勒内核结构差异；四种增强范式（已修正期刊名为 AMOJ） |
| A3. 中文核心 RI / 涡度与动能诊断 | `09_yang2026_yagi.md`、`10_cheng2017_rammasun.md`、`11_zhou2022_haigao_tiange.md`、`12_wen2018_sanba_vorticity_budget.md` | 摩羯（2026 观测专文）/ 威马逊 / 海高斯与天鸽 / SANBA 涡度及环流收支 |
| A4. 垂直风切变与高层出流通道 | `13_shi2021_outflow_vws.md`、`14_hu2026_xgboost_outflow.md` | 逆切变侧出流阻塞机制（MWR）；XGBoost 高空出流分型（大气科学） |
| A5. 路径引导气流与移速诊断 | `22_chan_gray1982_steering.md` | 环区气压加权深层引导气流与移速关系（支撑山陀儿滞留转向诊断） |
| B1. 确定性与概率 AI 全球气象模型 | `15_bi2023_pangu.md`、`16_lam2023_graphcast.md`、`02_price2025_gencast.md`、`01_alet2025_fgn.md` | Pangu-Weather / GraphCast / GenCast / FGN (WeatherNext 2) 演进脉络 |
| B2. 本项目核心模型与动力学审计 | `06_weathernext_cyclones_2026.md`、`17_hakim_masanam2024_dynamical_tests.md` | WeatherNext Cyclones 正式 *Nature* (2026) 论文；AI 模式动力学检验（已核正 AIES 题名） |
| B3. 集合离散度—技巧比（SSR）口径 | `24_fortin2014_ssr.md` | 有限集合订正 $\sqrt{(M+1)/M}$ 与成员口径 $1/\sqrt{2}$ 的概率论出处 |
| C. 地球系统因果推断与反事实框架 | `05_runge2019_causal.md`、`18_pearl2009_causality.md` | 地球科学因果综述（*Nat. Commun.*）；结构因果模型与反事实专著（第 2 版） |
| D. 台风与近海风电安全运行交叉 | `19_ge2026_offshore_wind_maintenance.md`、`20_ge2025_downscaled_typhoon_scheduling.md`、`21_shen2014_wind_turbine_typhoon_design.md`、`25_rose2012_hurricane_offshore_wind.md`、`26_iec61400_1_2019_class_t.md` | 3 篇中文核心（维护/调度/设计）+ 1 篇英文 *PNAS* 概率风险经典 + IEC 61400-1:2019 Class T 国际标准 |

## 二、已完成的审查修正与核对备注

- **已完成的关键技术修正（2026-12-21 审查）**：
  - `15_bi2023_pangu.md`：分层时间步长已由误写的 `1/3/7 h` 修正为 `1 h、3 h、6 h、24 h`；
  - `07_emanuel1986_mpi.md`：修正“SST 为初值静态输入”的误述，改为准确说明 `sst` 为开源 `WNC` 动态预测变量之一（但缺少显式海洋动力学冷尾流耦合）；
  - `06_weathernext_cyclones_2026.md`：补充注明论文“6 个地面变量”与开源权重输入端“5 个动态地面变量（不含降水输入）”的口径差异；
  - `14_hu2026_xgboost_outflow.md`：修正“200 hPa 为 13 层顶层附近”的表述（顶层为 50 hPa，200 hPa 为标准高空出流层）；
  - `05_runge2019_causal.md`、`08_montgomery_smith2014_paradigms.md`：修正文字笔误。
- **提交前保留核对提醒**：
  - `14_hu2026_xgboost_outflow.md`：网络首发，正式卷期页码待见刊后补；
  - `19_ge2026_offshore_wind_maintenance.md`：期刊页显示 `2026, 46(2): 582–594`，以官网最终页为准；
  - `06_weathernext_cyclones_2026.md`：在线发表 `2026-08-06`，*Nature* `657(8132): 680–688`；
  - `23_price1981_cold_wake.md` 与 `24_fortin2014_ssr.md` 第五节为基于出版社页面整理的要点概览，若需逐字摘录英文摘要请核对原刊页面。

## 三、使用建议

- 写报告综述正文时，建议按五条逻辑主线整合串联，避免逐篇罗列：
  1. 台风快速增强机理、涡度收支与高层出流（`03, 04, 07–14`）；
  2. 弱引导路径预报边界、冷尾流衰减与集合可靠性（`22–24`）；
  3. 全球 AI 气象模型从确定性到概率集合的演进与物理审计（`01, 02, 06, 15–17`）；
  4. 地球系统因果推断与模式内反事实干预方法论（`05, 18`）；
  5. 近海风电抗台风设计标准、风险量化与预警调度交叉（`19–21, 25, 26`）。
- 完整登记表同步维护于 [README.md](README.md)。
