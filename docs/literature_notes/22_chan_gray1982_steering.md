# 22 Chan & Gray (1982) — 热带气旋移动与环境引导气流的关系（经典文献）

> 笔记状态：已核对题录与摘要
> 所属模块：A（热带气旋路径与引导气流经典机理，支撑“山陀儿”双台风对比）
> 对应本项目：“山陀儿”压力测试（深层引导气流诊断、移速高估与提前 24–36 h 登陆分析）

---

## 一、 完整题录信息

- **作者**：Chan, J. C. L., & Gray, W. M.
- **年份**：1982
- **题名**：*Tropical Cyclone Movement and Surrounding Flow Relationships*
- **期刊**：*Monthly Weather Review*
- **卷期页码**：110(10), 1354–1374
- **DOI**：10.1175/1520-0493(1982)110<1354:TCMASF>2.0.CO;2
- **链接**：
  - DOI：https://doi.org/10.1175/1520-0493(1982)110%3C1354:TCMASF%3E2.0.CO;2

---

## 二、 解决的核心科学/工程问题

1. 热带气旋移动矢量与周围大尺度环境风场之间存在怎样的定量关系？不同气压层次（单一等压面 vs 气压加权深层平均）和不同径向环区中，哪一层、哪一环区的引导气流与气旋实际移速和移向相关性最高？
2. 综合西北太平洋、北大西洋和澳大利亚—南太平洋三个海区的观测合成，按气旋移向、移速、纬度、强度变化及外围尺度分层，检验“引导气流概念（steering flow concept）”的普适性与系统性偏差。
3. 量化气旋实际移动相对于环境引导风的方向偏角与速度差（与 $\beta$ 漂移及环境垂直风切变调制相关）。

---

## 三、 关键物理方程、指标定义或方法设计

1. **气压加权深层引导气流定义（本项目直接采用同口径环区平均）**
   - 在距台风中心一定径向环区（本文发现 **$5^\circ\text{–}7^\circ$ 纬距，约 `555–777 km`**，常规业务与研究亦常用 `300–800 km` 环区）内对水平风做等压面气压加权平均：
     $$\mathbf{V}_{\text{steer}} = \frac{\int_{p_{\text{top}}}^{p_{\text{bot}}} \overline{\mathbf{V}}_h(p)\,\mathrm{d}p}{p_{\text{bot}} - p_{\text{top}}}$$
   - 本项目在山陀儿诊断脚本 [extract_krathon_diagnostics.py](../../scripts/local/extract_krathon_diagnostics.py) 中采用 `300–800 km` 环区、`850–300 hPa` 气压加权平均定义深层引导气流 `steer_deep_u` / `steer_deep_v`。
2. **主要统计规律（摘要与正文）**
   - 在所有分层中，距中心 $5^\circ\text{–}7^\circ$ 纬距处的**中对流层风场（500–700 hPa）**与热带气旋移动相关性最高；整层对流层平均风（地面至 100 hPa）以及高低层平均风（200–900 hPa）在多数情形下同样具有良好相关性。
   - **北半球气旋系统性偏向环境引导风左侧约 $10^\circ\text{–}20^\circ$**（南半球偏向右侧约 $10^\circ$），且**平均移速比环区中层引导风快约 $1\text{ m s}^{-1}$**（后继理论归因于涡旋与行星涡度梯度相互作用产生的 $\beta$ 漂移，其幅值随涡旋外核尺度与强度变化）。
   - 当环境垂直风切变较弱时，中层引导风与深层平均风的表征能力相近；当存在较强垂直切变或气旋纬向分量变化时，引导关系会受到调制。

---

## 四、 对本项目大作业的具体支撑点

- **直接支撑“山陀儿”深层引导气流诊断口径**：本项目在山陀儿压力测试中计算了 `300–800 km` 环区、`850–300 hPa` 深层引导气流（图 7c、图 8b），发现滞留窗口期（`2024-10-01 00Z` 至 `10-02 18Z`）ERA5 深层引导风速均值为 `3.33 m/s`（IBTrACS 实况移速均值 `1.35 m/s`），而 `WNC <2024` 两组起报分别高估至 `4.47 m/s`（`09-28 12Z`）与 `3.99 m/s`（`09-30 00Z`），对应风暴移速达实况的 `2.06` 倍与 `1.69` 倍，导致登陆中位时间提前 `-36.0 h` / `-24.0 h`。本文为这一引导气流环区与深层平均定义提供了经典出处。
- **支撑成员路径分岔与引导风相关分析及双向耦合边界**：本项目检验显示，`09-28 12Z` 成员在 `10-03 06Z` 的中心经度与 `steer_deep_u` 呈强正相关（`r = +0.7917, p < 10^-7`），`09-30 00Z` 成员经度与 `steer_deep_v`（`r = +0.6585`）和 `steer_deep_u`（`r = +0.5385`）显著相关；结合本文“外围环区随气旋移动”的定义，同时指出已偏北成员会更早进入中纬度西风带，因此相关性包含引导驱动与位置反馈的双向耦合。
- **辅助讨论“摩羯”反事实实验中的路径南移效应**：本文记录的“北半球气旋偏左且快于环境引导风”现象与气旋尺度/强度驱动的 $\beta$ 漂移相关，为本项目阶段三中三组削弱干预（`Exp-Dry`、`Exp-Shear10`、`Exp-Shear5`）在 `+54 h` 后按前期减弱幅度单调偏南（`+90 h` 分别为 `-0.71°`、`-0.59°`、`-0.28°`）提供了经典天气学背景（同时维持报告的审慎表述：本项目尚未开展显式 $\beta$ 涡旋分解）。

---

## 五、 摘要原文与中文翻译

### 英文原文（Monthly Weather Review 摘要）

> This paper presents results of a comprehensive study of the relationship between the movement of tropical cyclones and the large-scale circulation which surrounds them. Cyclones have been stratified by direction and speed of movement, latitude, intensity change and size (as determined by the radius of the outermost closed surface isobar) in three ocean basins: the northwest Pacific, the west Atlantic and the Australian-South Pacific region. Twenty-one different stratifications are available in the northwest Pacific, 13 in the west Atlantic and 6 in the Australian-South Pacific area. Cyclone movement and surrounding flow relationships were studied at different pressure levels and a variety of radii. Pressure-weighted layer-averages were also analyzed in search of such relationships. Results show an important relationship between surrounding large-scale flow and tropical cyclone movement. For all stratifications, the winds in the mid-troposphere (500–700 mb) at 5–7° latitude radius from the cyclone center have the best correlation with cyclone movement. Tropical cyclones in the Northern Hemisphere move ~10–20° to the left of their surrounding mid-tropospheric flow at 5–7° latitude radius, and those in the Southern Hemisphere move ~10° to the right. It is also found that cyclones, in general, move ~1 m s⁻¹ faster than this flow. These general relationships appear to be modified by the vertical shear of the environmental wind, the zonal component of the cyclone velocity and other characteristics of the cyclone. The mean tropospheric flow (surface to 100 mb) at 5–7° latitude radius also correlates well with cyclone movement in most cases. For cyclones embedded in an environment with relatively small vertical wind shear, the mid-tropospheric flow is as good a descriptor of cyclone motion as the mean tropospheric flow. The average wind between the upper (200 mb) and lower (900 mb) troposphere also appears to correlate reasonably well with cyclone movement.

### 中文翻译

> 本文系统研究了热带气旋移动与其周围大尺度环流之间的关系。研究针对西北太平洋、西大西洋和澳大利亚—南太平洋三个海区，按移向、移速、纬度、强度变化和尺度（由最外围闭合地面等压线半径确定）对热带气旋进行分层（西北太平洋 21 类、西大西洋 13 类、澳大利亚—南太平洋 6 类），在不同等压面和不同半径处考察气旋移动与环境气流的关系，并进一步分析了气压加权层平均风场。结果表明，周围大尺度气流与热带气旋移动之间存在密切关系。在所有分层中，距气旋中心 5–7° 纬距处的中对流层风（500–700 hPa）与气旋移动相关性最高。北半球热带气旋的移动方向相对该处中层环境气流偏左约 10–20°，南半球偏右约 10°；总体上，气旋移速比该环境气流快约 1 m s⁻¹。这些一般关系会受到环境垂直风切变、气旋纬向移速分量及其他气旋特征的调制。多数情况下，距中心 5–7° 纬距处的整层对流层平均风（地面至 100 hPa）也与气旋移动高度相关。对于处于较弱垂直风切变环境中的气旋，中对流层风对移动的表征能力与整层平均风相当；高低层（200 hPa 与 900 hPa）平均风同样与气旋移动具有较好的相关性。

### 翻译核对点（供验证）

- 原文气压单位 `mb`（毫巴）在中文译文中按现行国际标准写作 `hPa`（数值相等）。
- “radius of the outermost closed surface isobar” 简称 ROCI，译为“最外围闭合地面等压线半径”。
- “pressure-weighted layer-averages” 译为“气压加权层平均”。
- 引用格式建议：Chan, J. C. L., & Gray, W. M. (1982). Tropical cyclone movement and surrounding flow relationships. *Monthly Weather Review*, 110(10), 1354–1374.
