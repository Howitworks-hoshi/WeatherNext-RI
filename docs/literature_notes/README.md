# 文献阅读清单与笔记规范（目标：$\ge 15$ 篇，中英文兼具）

根据课程要求，小组需共同完成不少于 **15 篇**高质量文献精读与整理，兼顾**热带气旋动力学经典文献**、**近 5 年 AI 气象大模型前沿文献**、**因果推断方法文献**以及**中文核心期刊（如《气象学报》《大气科学》等）文献**。

---

## 一、 推荐文献线索池（分为四大模块，请在核实原文后补全卷期页码并撰写笔记）

### 模块 A：台风快速增强（RI）与涡度/位涡诊断经典机理（英文 + 中文）
1. **Emanuel, K. A. (1986)** — *An air-sea interaction theory for tropical cyclones. Part I: Steady-state maintenance*. Journal of the Atmospheric Sciences. （海气相互作用与潜在最大强度 MPI 经典理论基础）
2. **Kaplan, J., & DeMaria, M. (2003)** — *Large-scale characteristics of rapidly intensifying tropical cyclones in the North Atlantic basin*. Weather and Forecasting. （业务 RI 阈值 $30\text{ kt}/24\text{h}$ 定义及环境因子如垂直风切变、高层流出、水汽条件统计基准）
3. **Rogers, R., Reasor, P., & Lorsolo, S. (2013)** — *Airborne Doppler observations of the inner-core structural differences between intensifying and steady-state tropical cyclones*. Monthly Weather Review. （快速增强与稳态台风在涡旋垂直对齐、RMW 内侧深对流与低层涡管拉伸上的核心结构差异）
4. **Montgomery, M. T., & Smith, R. K. (2014)** — *Paradigms for tropical cyclone intensification*. Annual Review of Fluid Mechanics. （旋转对流、涡旋热塔与边界层内流自旋加速机制综述）
5. **中文文献方向 1（待组员检索选定具体篇目）** — 建议检索《气象学报》或《大气科学》近 5 年关于**南海超强台风（如“威马逊”“彩虹”或 2024 年“摩羯”）快速增强过程涡度收支/位涡诊断**的中文研究论文（如陈联寿、端义宏、谈哲敏、费建芳、雷小途等团队相关成果）。
6. **中文文献方向 2（待组员检索选定具体篇目）** — 建议检索《大气科学》或《热带气象学报》关于**环境垂直风切变与高层流出通道对西北太平洋/南海台风快速增强影响**的中文论文。

### 模块 B：近 5 年 AI 全球气象与概率集合大模型（2023–2026）
7. **Bi, K., Xie, L., Zhang, H., et al. (2023)** — *Accurate medium-range global weather forecasting with 3D neural networks* (Pangu-Weather). Nature. （三维地球特定 Transformer 架构及确定性模型在热带气旋路径预报上的表现）
8. **Lam, R., Sanchez-Gonzalez, A., Willson, M., et al. (2023)** — *Learning skillful medium-range global weather forecasting* (GraphCast). Science. （多尺度图神经网络气象预报及确定性 MSE 平滑局限讨论）
9. **Price, I., Sanchez-Gonzalez, A., Alet, F., et al. (2025)** — *Probabilistic weather forecasting with machine learning* (GenCast). Nature. （基于扩散模型的 $0.25^\circ$ 全球集合气象预报与极端天气不确定性量化）
10. **Alet, F., Price, I., El-Kadi, A., et al. (2025)** — *Skillful joint probabilistic weather forecasting from marginals* (Functional Generative Networks / WeatherNext 2, `arXiv:2506.10772`). （本项目核心模型架构：阐述 FGN 如何通过低维噪声调制归一化层直接由边缘分布训练出协调的联合概率集合轨迹）
11. **Google DeepMind / Weather Lab Tropical Cyclone Model 相关技术报告与论文 (2025)** — 关于结合 IBTrACS 与重分析场开展热带气旋路径与强度联合概率预测的方法与业务评估。
12. **Hakim, G. J., & Masanam, S. (2024)** — *Dynamical tests of tropical cyclones and baroclinic waves in AI weather models*（或近年评估 AI 气象大模型动力学一致性、地转/梯度风平衡及初值扰动响应的代表性论文，如 *AGU Advances* / *JAMES* / *NPJ Climate and Atmospheric Science*）。

### 模块 C：地球系统因果推断与物理一致性检验
13. **Runge, J., Bathiany, S., Bollt, E., et al. (2019)** — *Inferring causation from time series in Earth system sciences*. Nature Communications / Science Advances. （地球科学时序因果发现标准框架，厘清自相关、混杂因子与普通相关性的本质区别）
14. **Pearl, J. (2009)** — *Causality: Models, Reasoning, and Inference*（或地球科学领域应用结构因果模型/反事实干预 `do`-calculus 的综述文献，支撑本项目阶段三配对反事实实验的方法论）。

### 模块 D：台风与近海风电安全运行交叉应用（中文 / 英文）
15. **中文/英文行业交叉文献（待组员检索选定 1–2 篇）** — 建议检索《中国电机工程学报》《电网技术》或 *Renewable Energy* / *Wind Energy* 中关于**超强台风影响下我国南海/东南沿海海上风电场极端风速特征、切出停机策略与抗台预警**的研究论文。

---

## 二、 文献阅读进度登记表

| 编号 | 第一作者与年份 | 标题简写 | 语言 | 所属模块 | 负责精读人 | 状态 | 笔记链接 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 01 | Alet et al. (2025) | FGN / WeatherNext 2 (`arXiv:2506.10772`) | 英文 | B | 待认领 | 待读 | - |
| 02 | Price et al. (2025) | GenCast (*Nature*) | 英文 | B | 待认领 | 待读 | - |
| 03 | Kaplan & DeMaria (2003) | Atlantic RI Large-Scale Characteristics | 英文 | A | 待认领 | 待读 | - |
| 04 | Rogers et al. (2013) | Inner-Core Structural Differences in RI | 英文 | A | 待认领 | 待读 | - |
| ... | ... | ... | ... | ... | ... | ... | ... |

---

## 三、 单篇文献笔记命名与内容模板

建议在 `docs/literature_notes/` 下按 `01_alet2025_fgn.md` 格式新建单篇卡片，每篇简要记录以下四项即可，便于后期直接拼入报告综述：

1. **完整题录信息**（作者、年份、期刊、卷期页码 / DOI）
2. **解决的核心科学/工程问题**（2–3 句话）
3. **关键物理方程、指标定义或方法设计**（与本项目直接相关的公式或阈值）
4. **对本项目大作业的具体支撑点**（例如：用于解释为什么 $0.25^\circ$ 模型低估内核风速，或用于论证垂直风切变抑制涡管拉伸的机理）
