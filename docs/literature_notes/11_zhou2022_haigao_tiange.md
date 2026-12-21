# 11 周冠博等 (2022) — 台风“海高斯”和“天鸽”快速加强成因的对比分析（中文核心）

> 笔记状态：待核对（摘要英文翻译见第五节）
> 所属模块：A（中文 RI 文献，原清单第 5 条候选）
> 对应本项目：近海 RI 的位涡/涡度收支诊断方法、环境因子对照

---

## 一、 完整题录信息

- **作者**：周冠博, 董林, 吕心艳, 柳龙生
- **年份**：2022（页面发布日期 2022-03-02）
- **题名**：台风“海高斯”和“天鸽”快速加强成因的对比分析
- **期刊**：气候与环境研究（Climatic and Environmental Research）
- **卷期页码**：27(2), 285–298
- **DOI**：10.3878/j.issn.1006-9585.2021.21018
- **链接**：
  - 文章页：https://www.iapjournals.ac.cn/qhhj/article/doi/10.3878/j.issn.1006-9585.2021.21018
  - HTML：https://www.iapjournals.ac.cn/qhhj/cn/article/doi/10.3878/j.issn.1006-9585.2021.21018?viewType=HTML

---

## 二、 解决的核心科学/工程问题

1. 2020 年第 7 号台风“海高斯”和 2017 年第 13 号台风“天鸽”都出现了**近海快速加强**过程，且尺度较小、生成时间和移动路径相似。
2. 利用 ERA-Interim 逐 6 h 再分析资料和国家气象中心逐小时台风业务资料，对比分析二者的环流形势与强度结构特征。
3. 从**位涡垂直分布、涡度收支和涡度拟能（enstrophy）**等角度诊断，给出两者近海快速加强的共同原因与不同原因。

---

## 三、 关键物理方程、指标定义或方法设计

1. **共同环境因子（文中结论）**
   - 海温异常偏高；
   - 环境风垂直切变较小；
   - 有利的高低层环流配置。
2. **诊断量**
   - **位涡垂直分布**、**涡度收支**、**涡度拟能**。
   - 常用垂直涡度收支方程（形式因文献/坐标略有差异，本项目报告引用时以原文式号为准）：
     $$\frac{\partial \zeta}{\partial t} = \underbrace{-\mathbf{V}_h\cdot\nabla_h \zeta}_{\text{平流}} \underbrace{-\;w\frac{\partial \zeta}{\partial p}}_{\text{垂直输送}} \underbrace{-\;(\zeta+f)\nabla_h\cdot\mathbf{V}_h}_{\text{辐合/拉伸}} + \text{倾斜项} + \text{摩擦/扩散项}$$
     涡度拟能（enstrophy）常定义为 $\mathcal{E}=\tfrac{1}{2}\zeta^2$（或相对涡度平方的时空平均），用于表征涡旋强度与尺度结构。
3. **与本项目诊断的对应**
   - 本项目使用的 `Stretch = -(ζ+f)∇_h·V_h` 与 `Adv_η = -V_h·∇_h(ζ+f)` 正是上述涡度收支中的核心项，只是以球面有限差分在同网格（0.25°）上与 ERA5 做公平对照。

---

## 四、 对本项目大作业的具体支撑点

- **支撑“涡度收支诊断 RI”的方法脉络（主题 A2）**：本文与 SANBA 一文（12 篇）共同构成中文核心期刊中“用涡度收支/位涡诊断台风快速增强”的文献基础；本项目的球面涡度收支、眼墙峰值涡度 `Peak ζ850` 与 `850 hPa` 拉伸偶极子分析可放在这一研究脉络中介绍。
- **共同环境因子与本项目一致**：该文近海快速加强的共同原因是异常偏高海温、较弱垂直风切变、有利高低层环流配置；对应本项目阶段一/二的环境统计（强、弱增强组都在低切变背景）与 `Exp-Shear` 切变干预实验（`+5/+10 m/s`；开阔洋面 $\bar\zeta_{850}$ 32/32 成员分别减弱 `-0.08` / `-0.15 × 10^-4 s^-1`，呈剂量—效应单调关系）。
- **“同中有异”的个例差异**：该文强调两个近海 RI 个例在共同背景之外还有各自的涡度收支/位涡差异；这提醒本项目对单一个例（摩羯）的定量幅值不要过度外推到所有台风——这也正是补充山陀儿压力测试、并分析弱引导流型边界的原因。
- **与样本外设置的关系**：海高斯（2020）和天鸽（2017）均早于 2024 年，属于 `WNC <2024` 训练期内的历史个例（`WNC <2024` 训练约截至 2023 年底），只能作为机制背景与中英文对照，不应计入本项目的样本外检验。
- **本项目未做的诊断**：该文用了位涡垂直分布和涡度拟能；本项目阶段二/三主要用相对涡度、拉伸项、倾侧距离与 RMW/Peak $\zeta$，未做完整位涡与涡度拟能收支——可作为“未来工作”写入报告。

---

## 五、 摘要原文与翻译

### 中文摘要原文（气候与环境研究，逐字）

> 利用欧洲中心ERA-Interim逐6 h再分析资料和国家气象中心提供的逐小时台风业务资料，对比分析了2020年第7号台风“海高斯”和2017年第13号台风“天鸽”的环流形势和强度结构特征，发现二者的尺度都比较小；生成的时间和移动路径比较相似；并且都出现了近海快速加强的过程。从对比分析来看，造成两个台风近海快速加强的共同原因主要有海温异常偏高、环境风的垂直切变较小以及有利的高低层环流配置等，而造成两个台风近海快速加强的不同原因也较为显著，分别从位涡垂直分布、涡度收支和涡度拟能等方面进行诊断分析，得到一些有利于台风强度快速增长的不同因素。

### 英文参考翻译（笔记作者自译，供报告英文摘要/图注参考）

> Using 6-hourly ERA-Interim reanalysis data from the European Centre for Medium-Range Weather Forecasts and hourly operational typhoon data provided by the National Meteorological Centre, this study compares and analyzes the circulation and intensity-structure characteristics of Typhoon Higos (No. 7 of 2020) and Typhoon Hato (No. 13 of 2017). It is found that both typhoons were relatively small in size, had similar formation times and motion tracks, and both underwent rapid intensification in the offshore region. The comparison shows that the common causes of their rapid offshore intensification were mainly anomalously high sea surface temperatures, weak environmental vertical wind shear, and favorable upper- and lower-level circulation configurations. The different causes of their rapid offshore intensification were also notable; diagnostic analyses in terms of the vertical distribution of potential vorticity, the vorticity budget, and vorticity enstrophy identified several differing factors favorable for rapid typhoon intensification.

### 翻译核对点（供验证）

- “逐6 h再分析资料”= 6-hourly reanalysis data；“逐小时台风业务资料”= hourly operational typhoon data。
- “涡度拟能”英文对应 “vorticity enstrophy”（或简称 enstrophy）。
- “位涡垂直分布”= vertical distribution of potential vorticity。
- “高低层环流配置”= upper- and lower-level circulation configuration（也可译 “circulation pattern”）。
- 引用格式建议：周冠博, 董林, 吕心艳, 等. 台风“海高斯”和“天鸽”快速加强成因的对比分析[J]. 气候与环境研究, 2022, 27(2): 285–298.
