# 21 申新贺等 (2014) — 风力发电机组的台风适应性设计方法研究（中文核心，行业交叉候选）

> 笔记状态：待核对（摘要英文翻译见第五节）
> 所属模块：D（台风与近海风电安全运行交叉应用，原清单第 15 条候选）
> 对应本项目：阶段四（IEC I 类 50 m/s 极端参考风速、切出阈值、100 m 轮毂风载荷低估）

---

## 一、 完整题录信息

- **作者**：申新贺, 叶杭冶, 潘东浩, 张秀芝, 方郁锋
- **年份**：2014
- **题名**：风力发电机组的台风适应性设计方法研究
- **期刊**：中国工程科学（Strategic Study of CAE）
- **卷期页码**：16(3), 70–75
- **DOI**：页面未标注 DOI（以期刊官网为准）
- **链接**：
  - 文章页：https://www.engineering.org.cn/sscae/CN/1160097755613945949
  - 直接链接：https://www.engineering.org.cn/sscae/CN/Y2014/V16/I3/70

---

## 二、 解决的核心科学/工程问题

1. 设计工况决定风电机组的外部载荷和运行环境；但当时的风电设计标准**没有考虑台风环境的影响**，导致运行于台风地区的风电机组破坏风险增大、制造与运营成本增加。
2. 利用观测到的热带气旋数据，分析台风过程中的**湍流强度、阵风特性和风向变化特性**。
3. 提出一套系统性的风电机组**台风适应性设计方法**，包括台风特性、台风工况、结构失效分析设计、台风控制策略和运维策略，并基于该方法计算分析不同工况下的风电机组载荷。

---

## 三、 关键物理方程、指标定义或方法设计

1. **五个组成部分（摘要）**
   - 台风特性（turbulence intensity 湍流强度、gust 阵风特性、wind direction change 风向变化特性）；
   - 台风工况（typhoon conditions）；
   - 结构失效分析设计（structural failure analysis design）；
   - 台风控制策略（typhoon control strategy，如偏航/顺桨/停机策略等）；
   - 运维策略（operation and maintenance strategy）。
2. **关键指标/背景**
   - 风电设计标准中的**设计工况（design conditions）**决定外部载荷与运行环境；台风环境具有与常规风况不同的高湍流、强阵风、风向快速变化等特征。
   - 本项目阶段四引用的 **IEC 61400-1 I 类风机 50 m/s 极端参考风速** 属于常规设计标准语境；该文正是指出需针对台风环境补充适应性设计与载荷分析。
3. **本项目采用的切出阈值**
   - 风机切出风速 25 m/s（对应本项目 50 kt ≈ 25.7 m/s 的 `R50` 暴风圈判据与 `WN2` 100 m 风速 ≥25 m/s 判据）；
   - 更高载荷等级对应 64 kt ≈ 32.9 m/s（本项目 `R64` 风圈）以及 IEC I 类 50 m/s 极端参考风速。该文关注的正是台风工况下风机载荷/结构安全，而不仅是日常切出。

---

## 四、 对本项目大作业的具体支撑点

- **支撑阶段四行业交叉的“抗台风设计”视角**：本项目阶段四指出“在近眼墙强梯度区（文昌距实况中心 16.7 km，实况 $V_{\max}=64.3$ m/s、RMW 22.2 km），`WN2` 0.25° 原生 100 m 网格风速集合均值仅 26.2 m/s、32 成员最大 35.4 m/s（ERA5 100 m 为 28.8 m/s），对 ≥32.9 m/s 强台风载荷的触发概率仅 21.9%（徐闻 31.2%），难以反映超过 IEC 61400-1 I 类风机 50 m/s 极端参考风速基准的眼墙载荷风险”。该文从风电设计标准出发指出标准未考虑台风环境，正好为本项目“AI 网格风会低估台风极端载荷、需台风专用标定风圈与高分辨率/降尺度”的结论提供工程背景。
- **支撑“台风工况 = 高湍流 + 强阵风 + 风向急变”而非单一平均风速**：本项目使用的是 6 h 间隔、0.25° 的网格风速/集合概率与风圈半径，无法刻画湍流强度、阵风因子和风向快速变化；该文提示这些是台风适应性设计的关键输入，可作为本项目局限性（“只评估风速阈值/暴风圈覆盖，未涉及湍流、阵风与风向变化”）和未来工作的引用。
- **与“控制策略/运维策略”的衔接**：本项目对风电场的预警时间曲线（文昌/徐闻累计 `R50` 概率提前 72–90 h；`R64` 徐闻 53.1%；反事实 `Exp-Dry`/`Exp-Shear10` 因路径南移使阳江风险由 81.2% 降至 40.6%/37.5%、文昌升至 87.5%/93.8%）可作为“提前安排偏航顺桨锁定、备用电源切换、船舶撤离”等控制/运维决策的气象输入；该文提供了这些工程措施的分类框架。
- **个例与尺度边界**：该文基于观测热带气旋统计分析给出设计方法（2014 年），不针对 2024 年“摩羯”；本项目提供的 2024 年样本外个例结果可看作其“台风工况”输入在 AI 预报情景下的一次具体演示，两者层次不同（设计标准 vs 事件预警），引用时注意区分。
- **与 19、20 篇的配合**：19 篇（预测性维护/灾害链）、20 篇（降尺度/有序避险调度）、21 篇（台风适应性设计与载荷）分别补齐“维护—调度—设计”三个行业环节，构成阶段四“近海风电”的完整文献支撑。

---

## 五、 摘要原文与翻译

### 中文摘要原文（中国工程科学，逐字）

> 设计工况决定了风电机组的外部载荷和运行环境。由于目前的风电设计标准没有考虑台风环境的影响，运行于台风地区的风电机组遭到破坏的风险增大，制造和运营成本增加。利用观测到的热带气旋数据分析了台风过程中的湍流强度、阵风特性和风向变化特性，提出了包括台风特性、台风工况、结构失效分析设计、台风控制策略和运维策略的系统性的风电机组台风适应性设计方法。文章基于上述方法，计算分析了风电机组在不同工况条件下的载荷；结果表明，采用本文方法设计的风电机组，应用于台风多发地区，具有更好的经济性和安全性。

### 英文参考翻译（笔记作者自译，供报告英文摘要/图注参考）

> Design conditions determine the external loads and operating environment of wind turbines. Because current wind power design standards do not account for the impact of the typhoon environment, wind turbines operating in typhoon-prone regions face increased risk of damage, and manufacturing and operating costs increase. Using observed tropical cyclone data, this paper analyzes the characteristics of turbulence intensity, gusts, and wind direction changes during typhoons, and proposes a systematic typhoon-adaptive design method for wind turbines that includes typhoon characteristics, typhoon conditions, structural failure analysis and design, typhoon control strategies, and operation and maintenance strategies. Based on the above method, the loads of wind turbines under different operating conditions are calculated and analyzed. The results show that wind turbines designed with the proposed method have better economy and safety when applied in typhoon-prone areas.

### 翻译核对点（供验证）

- “设计工况” = design conditions；“外部载荷和运行环境” = external loads and operating environment。
- “湍流强度、阵风特性和风向变化特性” = turbulence intensity, gust characteristics, and wind direction change characteristics。
- “结构失效分析设计” = structural failure analysis and design；“台风控制策略” = typhoon control strategy；“运维策略” = operation and maintenance (O&M) strategy。
- “台风适应性设计方法” = typhoon-adaptive design method。
- 该文摘要未直接写“IEC 61400-1”字样（该标准号来自本项目阶段四报告自身引用）；报告写作时把二者联系起来时应表述为“结合 IEC 61400-1 I 类 50 m/s 极端参考风速与本篇台风适应性设计文献”。
- 引用格式建议：申新贺, 叶杭冶, 潘东浩, 等. 风力发电机组的台风适应性设计方法研究[J]. 中国工程科学, 2014, 16(3): 70–75.
