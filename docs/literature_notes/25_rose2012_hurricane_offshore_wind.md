# 25 Rose et al. (2012) — 飓风对海上风电机组的损毁风险概率量化（英文顶刊经典）

> 笔记状态：已核对题录与摘要
> 所属模块：D（台风与近海风电安全运行交叉应用，补充英文高水平期刊文献）
> 对应本项目：阶段四（近海风电暴风圈风险、偏航顺桨提前量与极端载荷低估的国际工程背景）

---

## 一、 完整题录信息

- **作者**：Rose, S., Jaramillo, P., Small, M. J., Grossmann, I., & Apt, J.
- **年份**：2012
- **题名**：*Quantifying the hurricane risk to offshore wind turbines*
- **期刊**：*Proceedings of the National Academy of Sciences of the United States of America* (*PNAS*)
- **卷期页码**：109(9), 3247–3252
- **DOI**：10.1073/pnas.1111769109
- **链接**：
  - DOI：https://doi.org/10.1073/pnas.1111769109
  - PMC 全文：https://pmc.ncbi.nlm.nih.gov/articles/PMC3295275/

---

## 二、 解决的核心科学/工程问题

1. 发展近海海上风电是能源转型的重要路径，但在热带气旋多发海域，强台风/飓风导致的风机塔筒屈曲倒塌（tower buckling）构成严峻风险。
2. 构建概率风险模型，结合飓风风速分布与风机结构易损性曲线，定量评估美国大西洋及墨西哥湾四个代表性海域海上风电场在 20 年设计寿命期内遭遇飓风损毁的风机数量。
3. 对比不同工程与运行缓解措施（提高极端设计参考风速、保障极端风向变化下的机舱主动偏航对风能力、优化选址）对降低海上风电台风风险的效果。

---

## 三、 关键物理方程、指标定义或方法设计

1. **概率风险建模框架**
   - 将热带气旋发生率与最大风速分布（极端风速超越概率）同风机塔筒在不同风速及偏航状态（能否正常偏航对风 vs 失电导致无法偏航）下的结构失效概率耦合。
   - **关键定量结论（摘要）**：在最易受飓风影响的规划开发海域，若不采取针对性抗台措施，风电场内**近半数风机在 20 年内面临损毁风险**。
2. **三类核心缓解措施**
   - 提高设计参考风载荷标准（呼应后续 IEC 61400-1 增设热带气旋 T 类标准，见 26 篇）；
   - **确保机舱在风向剧烈变化时能够可靠偏航对风**（需要提前切换备用电源并在暴风圈抵达前完成防台准备）；
   - 在低风险海域优先布局。

---

## 四、 对本项目大作业的具体支撑点

- **补齐模块 D 的英文顶刊视角**：此前模块 D 的 3 篇文献（19–21 篇）均为中文核心且其中两篇出自同一团队；本文发表于 *PNAS*，是国际上“热带气旋—海上风电风险量化”的代表性经典论文，使报告的行业交叉综述兼具国际视野与国内工程背景。
- **直接支撑本项目“提前 72–90 h 预警与偏航顺桨锁定”的工程价值**：本文明确强调在热带气旋风向剧烈变化时，风机能否可靠偏航对风对降低塔筒屈曲倒塌风险至关重要，而台风过境期往往伴随电网失电风险。本项目阶段四实测显示，`WNC <2024` 早在台风尚在穿越吕宋岛时即对文昌/徐闻给出提前 `72–90 h`、累计 `78.1%–93.8%` 的 `R50` 切出概率预警（徐闻 `R64` 达 `53.1%`），为风电场在失电前提前完成备用电源切换、偏航顺桨锁定与人员船只撤离提供了量化调度窗口。
- **呼应本项目对 0.25° 网格极值低估的警示**：由于塔筒屈曲失效概率对极端风速呈高度非线性陡增，本项目发现 `WN2` 0.25° 原生 100 m 网格风速在文昌近眼墙处（实况 $V_{\max}=64.3\text{ m/s}$）均值仅 `26.2 m/s`、最大值 `35.4 m/s`，若直接用粗网格 AI 风速驱动本文这类易损性风险模型，将严重低估风机损毁概率。

---

## 五、 摘要原文与中文翻译

### 英文原文（PNAS 摘要，逐字）

> The U.S. Department of Energy has estimated that if the United States is to generate 20% of its electricity from wind, over 50 GW will be required from shallow offshore turbines. Hurricanes are a potential risk to these turbines. Turbine tower buckling has been observed in typhoons, but no offshore wind turbines have yet been built in the United States. We present a probabilistic model to estimate the number of turbines that would be destroyed by hurricanes in an offshore wind farm. We apply this model to estimate the risk to offshore wind farms in four representative locations in the Atlantic and Gulf Coastal waters of the United States. In the most vulnerable areas now being actively considered by developers, nearly half the turbines in a farm are likely to be destroyed in a 20-y period. Reasonable mitigation measures—increasing the design reference wind load, ensuring that the nacelle can be turned into rapidly changing winds, and building most wind plants in the areas with lower risk—can greatly enhance the probability that offshore wind can help to meet the United States' electricity needs.

### 中文翻译

> 美国能源部估计，如果美国要实现 20% 的电力来自风电，将需要超过 50 GW 的近海浅水风电机组装机容量。飓风对这些风电机组构成潜在风险。尽管在台风中已观测到风机塔筒屈曲倒塌现象，但当时美国尚未建成海上风电机组。本文提出一种概率模型，用于估计飓风可能在一座海上风电场中损毁的风机数量，并将该模型应用于美国大西洋及墨西哥湾沿岸四个代表性海域的海上风电场风险评估。在开发商正积极考虑的最脆弱海域，一座风电场内近半数风机在 20 年内可能遭到损毁。采取合理的缓解措施——提高设计参考风载荷、确保机舱能够随快速变化的风向转向对风、以及将大多数风电场建在风险较低的区域——可以显著提升海上风电助力满足美国电力需求的可能性。

### 翻译核对点（供验证）

- “turbine tower buckling” 译为“风机塔筒屈曲（倒塌）”，指强风载荷下钢制塔筒发生结构失稳折断（2024 年“摩羯”登陆海南文昌期间即出现类似倒塔案例）。
- “ensuring that the nacelle can be turned into rapidly changing winds” 指机舱在台风风向急剧变化时保持有效偏航对风（yawing）。
- 引用格式建议：Rose, S., Jaramillo, P., Small, M. J., Grossmann, I., & Apt, J. (2012). Quantifying the hurricane risk to offshore wind turbines. *Proceedings of the National Academy of Sciences*, 109(9), 3247–3252.
