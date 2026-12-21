# 10 程正泉等 (2017) — 超强台风威马逊快速增强及大尺度环流特征（中文核心）

> 笔记状态：待核对（摘要英文翻译见第五节）
> 所属模块：A（中文 RI 文献，原清单第 5 条候选）
> 对应本项目：南海超强台风 RI 背景、环境因子与动能诊断对照

---

## 一、 完整题录信息

- **作者**：程正泉, 林良勋, 杨国杰, 沙天阳
- **年份**：2017
- **题名**：超强台风威马逊快速增强及大尺度环流特征
- **期刊**：应用气象学报（Journal of Applied Meteorological Science）
- **卷期页码**：28(3), 318–326
- **DOI**：10.11898/1001-7313.20170306
- **链接**：
  - 全文页：https://html.rhhz.net/yyqxxb/html/20170306.htm
  - 期刊 DOI 页：http://qikan.camscma.cn/cn/article/doi/10.11898/1001-7313.20170306

---

## 二、 解决的核心科学/工程问题

1. 2014 年超强台风威马逊（1409）在登陆前发生快速增强，并成为当时我国有气象记录以来最强登陆台风；本文分析这次罕见的近海快速增强过程及其大尺度环流背景。
2. 利用 CMA 台风最佳路径资料、NCEP FNL 分析资料、NOAA 高分辨率逐日最优插值海温融合资料，结合天气学与动力学诊断，解释威马逊快速增强的有利环境因子和动能来源。
3. 为南海近海台风“登陆前快速增强”这一业务难点提供观测诊断证据。

---

## 三、 关键物理方程、指标定义或方法设计

1. **有利环境条件（文中结论）**
   - 海温异常偏暖；
   - 低空急流与越赤道气流增强；
   - 环境风垂直切变维持较小；
   - 高层维持较强流出气流；
   - 台风下游大气处于热力不稳定，台风移入热力不稳定环境场，有利于台风环流内部对流活动增强和对流凝结潜热效率提高，从而有利于强度增加。
2. **动能诊断方程（文中方法）**
   - 动能收支：低层动能主要来源于**风穿越等压线所作的功**（气压梯度力对动能的制造），与台风环流内强降水释放的对流凝结潜热驱动“中心附近上升、外围下沉”的垂直环流圈加强紧密联系。
   - 可记为（常见形式，具体项以原文为准）：$\partial K/\partial t \sim -\mathbf{V}\cdot\nabla\Phi + \text{通量散度/耗散项}$，其中 $-\mathbf{V}\cdot\nabla\Phi$ 即气压梯度力做功项。
3. **与“涡度拉伸”视角的关系**
   - 本文偏重动能/热力环流诊断；本项目偏重涡度方程中的拉伸项 $\text{Stretch}=-(\zeta+f)\nabla_h\cdot\mathbf{V}_h$ 与平流项 $\text{Adv}_\eta=-\mathbf{V}_h\cdot\nabla_h(\zeta+f)$。两者可互为补充：低层辐合/上升增强在涡度方程中表现为拉伸，在动能方程中表现为气压梯度力做功与垂直环流加强。

---

## 四、 对本项目大作业的具体支撑点

- **同为南海超强台风 RI 的中文对照个例**：威马逊（2014）与“摩羯”（2024）都是我国近海/南海超强台风快速增强的典型案例；该文列出的有利因子（暖海温、低空急流与越赤道气流、弱垂直切变、强高层流出、下游热力不稳定）与 09 篇《气象》2026“摩羯”观测分析以及 Kaplan & DeMaria (2003) 的统计结论高度一致，可用于报告的文献综述与讨论。
- **注意样本外边界**：威马逊发生在 2014 年，属于主力模型 `WNC <2024`（训练截止 2023 年底）的**训练期内历史个例**，不能作为样本外检验；但可作为“机制背景/观测类比”，与本项目两个 2024 年严格样本外个例（摩羯、山陀儿）区分表述。
- **支撑 `Exp-Dry` 的潜热/水汽机制**：该文把强降水释放的对流凝结潜热与低层动能制造、垂直环流加强联系起来；本项目 `Exp-Dry` 减少中低层水汽后，诊断头 $V_{\max}$ 降低、底层 $\bar\zeta_{850}$ 32/32 成员减弱、眼墙 `Peak ζ850` 27/32 下降、盘面涡管拉伸减弱（`-0.80 × 10^-9 s^-2`，$p=0.031$），与“水汽—潜热—对流—涡旋增强”链条方向一致。
- **本项目未覆盖的因子（可写展望）**：该文特别提到**低空急流与越赤道气流增强**和**下游热力不稳定**，本项目 `Exp-Shear` 只改变环境垂直风切变，没有对低空急流、越赤道气流或下游不稳定度做初值干预；未来可在 WN-C 中设计相应的配对反事实实验。
- **动能 vs 涡度诊断的互补性**：报告可引该文说明“同一 RI 过程可用不同方程体系诊断”，并明确本项目选择球面涡度收支的原因（与主题 A2 对齐、能直接连接涡管拉伸与内核涡度集中），避免把涡度项的作用夸大为唯一机制。

---

## 五、 摘要原文与翻译

### 中文摘要原文（应用气象学报，逐字）

> 超强台风威马逊（1409）登陆前发生快速增强现象，并成为我国有气象记录以来的最强登陆台风。该文利用中国气象局台风最佳路径资料、NCEP FNL分析资料、NOAA高分辨率逐日最优插值海表温度融合分析资料和天气学、动力学诊断分析方法，分析这次罕见的台风快速增强过程。研究结果表明：威马逊（1409）快速增强与持续有利背景场有关，如海温异常偏暖、低空急流和越赤道气流的增强、环境风垂直切变维持较小、高层维持较强流出气流等。尤其是台风下游大气处于热力不稳定，在其他有利因子的共同作用下，台风移入热力不稳定环境场中，有利于台风环流内部对流活动的增强和对流凝结潜热效率的增加，从而有利于台风强度增加。动能诊断方程表明：威马逊（1409）快速增强期间低层动能主要来源于风穿越等压线所作的功，这与台风环流内强降雨释放的对流凝结潜热驱动台风中心附近上升、外围下沉的垂直环流圈的加强紧密联系。

### 英文参考翻译（笔记作者自译，供报告英文摘要/图注参考）

> Super Typhoon Rammasun (1409) underwent rapid intensification before landfall and became the strongest landfalling typhoon on record in China. Using the China Meteorological Administration (CMA) best-track data, NCEP FNL analysis data, NOAA high-resolution daily optimum interpolation sea surface temperature (OISST) blended analysis data, and synoptic and dynamic diagnostic methods, this study analyzes this rare rapid intensification event. The results show that the rapid intensification of Rammasun (1409) was associated with persistently favorable background conditions, such as anomalously warm SSTs, strengthened low-level jets and cross-equatorial flow, persistently weak environmental vertical wind shear, and strong upper-level outflow. In particular, the atmosphere downstream of the typhoon was thermally unstable; under the combined action of other favorable factors, the typhoon moved into a thermally unstable environment, which favored enhanced convective activity within the typhoon circulation and increased efficiency of convective latent heat release, thereby favoring typhoon intensification. The kinetic energy diagnostic equation indicates that the low-level kinetic energy during Rammasun's rapid intensification mainly came from the work done by wind crossing isobars, which is closely linked to the strengthening of the vertical circulation cell—ascent near the typhoon center and subsidence in the outer region—driven by convective latent heat released by heavy rainfall within the typhoon circulation.

### 翻译核对点（供验证）

- “越赤道气流” = cross-equatorial flow；“低空急流” = low-level jet。
- “最优插值海表温度融合分析资料” = optimum interpolation sea surface temperature (OISST) blended analysis data。
- “风穿越等压线所作的功” 即气压梯度力做功（work done by wind crossing isobars）；英文参考翻译保留了原文表述。
- “对流凝结潜热效率” 原文直译 “efficiency of convective latent heat release”；也有文献译 “efficiency of convective condensation latent heat”。
- “热力不稳定环境场” = thermally unstable environment。
- 引用格式建议：程正泉, 林良勋, 杨国杰, 等. 超强台风威马逊快速增强及大尺度环流特征[J]. 应用气象学报, 2017, 28(3): 318–326.
