# 09 杨国杰等 (2026) — 超强台风“摩羯”强度异常变化特征及成因（中文核心，主个例）

> 笔记状态：待核对（摘要英文翻译见第五节）
> 所属模块：A（中文 RI 文献，原清单第 5 条候选）
> 对应本项目：**主线个例“摩羯”的独立观测诊断**；阶段一/二/三环境因子讨论

---

## 一、 完整题录信息

- **作者**：杨国杰, 韩浦城, 程正泉, 龚月婷, 韦凯华, 沙天阳
- **年份**：2026
- **题名**：超强台风“摩羯”强度异常变化特征及成因
- **期刊**：气象（Meteorological Monthly）
- **卷期页码**：52(1), 16–28
- **DOI**：10.7519/j.issn.1000-0526.2025.053001
- **链接**：
  - 全文页：http://qxqk.nmc.cn/html/2026/1/20260102.html
  - 摘要页：http://qxqk.nmc.cn/qx/ch/reader/view_abstract.aspx?file_no=20260102&flag=1
  - PDF：http://qxqk.nmc.cn/qx/ch/reader/create_pdf.aspx?falg=1&file_no=20260102&quarter_id=1&year_id=2026

---

## 二、 解决的核心科学/工程问题

1. 系统刻画 2024 年第 11 号超强台风“摩羯”的强度异常变化特征（多轮快速增强、维持时间、极端强度等）。
2. 基于站点监测、探空、FY-4B 卫星、多普勒天气雷达和 ERA5 再分析等多源资料，从季风、副高/大陆气流、海温、垂直风切变、高层出流和动能收支等角度诊断其成因。
3. 为“摩羯”这类南海超强台风的 RI 机制提供独立于 AI 模式的观测/再分析证据。

---

## 三、 关键物理方程、指标定义或方法设计

1. **主要结论性特征**
   - “摩羯”是 1981 年以来登陆我国最强的秋季台风；
   - 在南海维持超强台风级达 **64 h**，是维持超强台风级最久的南海台风；
   - 出现 **三次快速增强（RI）**，其中一次达到**极端快速增强（ERI）**；12 h、24 h 增强幅度均为 1981 年以来南海台风最大。
   - （注：该文摘要未给出 RI/ERI 的具体数值阈值，若报告需要与 30 kt/24 h 口径对齐，请查正文定义并注明。）
2. **环境条件诊断**
   - 强盛西南季风提供充足水汽；
   - 稳定副热带高压和大陆气流把陆地上对流不稳定气团输送到台风中心附近，增强台风环流附近的大气位势不稳定；
   - 减弱的**环境垂直风切变**与良好的**高层出流**条件共同有利于 RI 与高强度维持；
   - 南海北部海表温度**超过 30℃**、较常年偏高 1–2℃，向大气提供大量潜热通量。
3. **动能诊断**
   - 快速增强时台风范围内动能增长明显；**动能制造项（kinetic energy production）迅速增大**是动能增长的主要因子，动能的垂直与水平输送也有重要贡献。
   - 常用动能收支方程形式（报告写作时以原文式号为准）：$\partial K/\partial t = -\nabla\cdot(\mathbf{V}K) - \mathbf{V}\cdot\nabla\Phi + \text{制造/耗散项}$；该文把“动能制造项快速增大”列为最主要因子。

---

## 四、 对本项目大作业的具体支撑点

- **主个例的独立观测“标准答案”**：本项目研究 2024 年“摩羯”RI，该文提供同一个个例的中文核心期刊观测诊断：三次 RI、一次 ERI、南海维持超强台风 64 h、SST >30℃、西南季风、弱切变与良好高层出流——可直接用于报告引言与结果讨论，把 AI 模式的诊断结论与真实观测对应起来。
- **与 `Exp-Dry` / `Exp-Shear` 干预的机制对应**：该文强调水汽（西南季风）和海温潜热通量、弱垂直切变、高层出流是“摩羯”RI 的有利环境。本项目 `Exp-Dry`（850–500 hPa 比湿 −20%）在模式内显著减弱涡旋（开阔洋面诊断头 $\Delta V_{\max}=-2.48$ m/s、网格 MSLP `+3.99 hPa`、$\bar\zeta_{850}$ 32/32 成员下降），`Exp-Shear5/10` 检验切变敏感性——可与该文观测分析构成“观测有利因子 → 模式内干预检验”的呼应。
- **解释本项目的强度低估与观测差异**：该文记录的“摩羯”三次 RI、极端增强幅度，对照本项目 `WNC <2024` 诊断头峰值 58.4 m/s / 935.5 hPa、实况 IBTrACS 74.6 m/s / 907 hPa，说明 AI 模型虽能提前 30–54 h 捕捉 RI 概率（Brier Score 0.058–0.121），峰值强度仍有明显低估；底层 0.25° 网格更低（峰值 $V_{10\mathrm{m}}=30.7$ m/s、MSLP 959.2 hPa），需诊断头与网格双轨汇报。
- **方法互补与研究空白**：该文用动能收支与多源观测，本项目用球面涡度收支（`Stretch`、`Adv_η`、倾侧、Peak $\zeta_{850}$）与集合分岔/反事实；可在讨论中说明两者尚未闭合（该文也指出台风强度变化机理仍未完全解决），并注意：本项目 `WNC` 输入只用 ERA5 两帧初值，未同化 FY-4B/雷达/探空，因此无法分辨该文所述的对流尺度细节。

---

## 五、 摘要原文与翻译

### 中文摘要原文（期刊摘要，逐字）

> 利用站点监测、探空、FY-4B卫星、多普勒天气雷达、ERA5再分析数据等资料，对2024年第11号超强台风“摩羯”的强度变化特征及其原因进行了分析。发现“摩羯”是1981年以来登陆我国最强的秋季台风，在南海维持超强台风级达64 h，是维持超强台风级最久的南海台风，出现了三次快速增强，其中一次达到极端快速增强，12 h、24 h增强幅度均是自1981年以来最大的南海台风。强盛西南季风为台风发展提供充足水汽，稳定的副热带高压和大陆气流将陆地上的对流不稳定气团输送至台风中心附近，加强了台风环流附近的大气位势不稳定，减弱的环境垂直风切变和良好的高层出流条件均有利于台风快速增强和维持高强度。南海北部海面温度超过30℃，较常年偏高1~2℃，向大气提供了大量的潜热通量。“摩羯”快速增强时台风范围内动能增长明显，动能制造项的迅速增大是动能增长的主要因子，动能垂直和水平输送对动能增长也有重要贡献。

### 英文参考翻译（笔记作者自译，供报告英文摘要/图注参考）

> Based on station observations, sounding data, FY-4B satellite images, Doppler weather radar data, and ERA5 reanalysis data, this study analyzes the characteristics and causes of the anomalous intensity changes of Super Typhoon Yagi (the 11th typhoon of 2024). It is found that Yagi is the strongest landfalling autumn typhoon in China since 1981 and maintained super typhoon intensity in the South China Sea for 64 h, making it the longest-lasting super typhoon in this region. Yagi experienced three rapid intensification (RI) processes, one of which reached extreme rapid intensification (ERI), with 12-h and 24-h intensity increases both being the largest among South China Sea typhoons since 1981. A robust southwest monsoon provided abundant moisture for typhoon development, while the stable subtropical high and continental airflow transported convectively unstable air masses from land toward the typhoon center, enhancing atmospheric potential instability near the typhoon circulation. Weakened environmental vertical wind shear and favorable upper-level outflow conditions both favored the rapid intensification and maintenance of high intensity. Sea surface temperatures in the northern South China Sea exceeded 30°C, 1–2°C above normal, providing substantial latent heat flux to the atmosphere. During Yagi's rapid intensification, the kinetic energy within the typhoon domain increased markedly; the rapid increase in the kinetic energy production term was the main factor for kinetic energy growth, and vertical and horizontal kinetic energy transport also contributed importantly.

### 翻译核对点（供验证）

- “登陆我国最强的秋季台风”：官方英文摘要作 “strongest landfalling autumn typhoon in China since 1981”，注意 “landfalling” 与 “autumn”。
- “对流不稳定气团” 译为 “convectively unstable air masses”；“大气位势不稳定” 官方英文作 “atmospheric potential instability”。
- “动能制造项” 官方英文用 “kinetic energy production”；“动能垂直和水平输送” 译 “vertical and horizontal kinetic energy transport”。
- 该文是《气象》2026 年正式发表文章，引用格式建议：杨国杰, 韩浦城, 程正泉, 等. 超强台风“摩羯”强度异常变化特征及成因[J]. 气象, 2026, 52(1): 16–28.
- 摘要未给出 RI/ERI 具体阈值；引用“三次 RI、一次 ERI”时可写“据该文定义”，不要默认与 30 kt/24 h 完全一致。
