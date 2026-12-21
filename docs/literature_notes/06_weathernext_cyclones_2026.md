# 06 Alet et al. (2026) — WeatherNext Cyclones：AI 业务化热带气旋集合预报

> 笔记状态：待核对（摘要翻译见第五节）
> 所属模块：B（AI 全球气象与概率集合大模型）
> 对应本项目：全篇核心模型（`WNC <2024` 主力 + `<2025`/`WN2` 对照）；直接研究对象，建议作为第一篇精读文献

---

## 一、 完整题录信息

- **作者**：Alet, F., Andersson, T. R., Price, I., Markou, S., El-Kadi, A., Masters, D., Li, A., Merchant, S., Williams, N., Thornton, G., MacKay, K., Graham, O., Uddin, A., Gaiarin, B., Shah, D., Kruse, E., Hogsett, W., Zelinsky, D., Cangialosi, J., Martinez, J., Franklin, J., DeMaria, M., Musgrave, K., Bain, C. L., Titley, H., Stott, J., Lam, R., Bell, A., Komarek, P., Willson, M., Sanchez-Gonzalez, A., & Battaglia, P.（共 32 位作者）
- **年份**：2026（在线发表 2026-08-06）
- **题名**：*Operational tropical cyclone forecasting with AI*
- **期刊**：*Nature*
- **卷期页码**：657(8132), 680–688
- **DOI**：10.1038/s41586-026-10953-2
- **链接**：
  - 出版社页：https://www.nature.com/articles/s41586-026-10953-2
  - 免费全文（PMC）：https://pmc.ncbi.nlm.nih.gov/articles/PMC13581599/
- **备注**：`docs/progress_memory.md` 中记录的正式出处即为此文，文献清单第 11 条可直接用它替换“Google DeepMind / Weather Lab 技术报告 (2025)”。

---

## 二、 解决的核心科学/工程问题

1. 热带气旋是最危险、损失最惨重的天气现象之一，但其**路径、强度和尺度（size）**的预报仍然困难；传统业务模式存在“路径准则强度弱、强度强则路径弱”的分辨率—区域尺度困境。
2. 现有 AI 气象模型虽路径预报优异，但继承了 0.25° 全球分析场（约 28 km）的**强度低偏**，强度技巧不足。
3. 提出 WeatherNext Cyclones（WN-C）：把全球大气分析与近 5,000 个历史热带气旋的 IBTrACS 资料进行**联合训练（co-training）**，并配合直接气旋追踪器，输出全球热带气旋路径、强度和风圈半径的概率集合预报。

---

## 三、 关键物理方程、指标定义或方法设计

1. **联合概率建模与自回归（原文 Problem formulation）**
   - 同时预测大气状态序列 $X_{1:T}$ 与气旋状态序列 $C_{1:T}$：
     $$p(\{X, C\}_{1:T} \mid X_0, X_{-1}) = \prod_{t=1}^{T} p(\{X, C\}_t \mid X_{t-2:t-1})$$
   - 时间步长 **6 h**，自回归推理至 **15 天**；输入为 $X_0, X_{-1}$ 两个时次，**不使用初始条件不确定性**（确定性分析初值）。
   - 输入 $X$：**0.25° 经纬网格**上 13 个等压面的 6 个大气变量 + 6 个地面变量（注：论文对大气/地面总变量计为 6 个地面变量；本项目实测开源 `WeatherNextCyclones_<2024` 推理输入端需 5 个动态地面变量 `t2m, mslp, u10, v10, sst`，第 6 个地面变量 `total_precipitation_6hr` 仅作为预测输出目标而非输入，见 `docs/progress_memory.md`）。
   - 气旋状态 $s_i^t$ 包含：最大持续风速 $V_{\max}$、最低海平面气压 $P_{\min}$、最大风速半径 RMW，以及四象限 34/50/64 kt 风圈半径（即本项目使用的诊断头/风圈通道的原始定义）。
2. **训练数据与训练策略**
   - 全球分析资料：1979–2018 年 ERA5 + 2016 年起的业务 HRES-fc0；
   - IBTrACS：近 5,000 个历史热带气旋的路径、强度与风圈观测；
   - 通过“栅格化（griddification）”把表格气旋状态映射到 0.25° 网格张量（如气旋存在概率张量 $E_t$），并设计 direct tracker 从输出张量中提取气旋轨迹；
   - 训练目标为 **CRPS**；分阶段训练：先 ERA5 预训练，再在 ERA5 + HRES-fc0 + IBTrACS（direct cyclone targets, DCT）上联合微调。
   - **评估年份严格性**：对 2023–2025 每个测试年份，模型都用截至前一年年底的数据重新训练，以保证时间上的严格分离——这正对应本项目使用 `<2024` 权重评估 2024 年“摩羯”“山陀儿”的样本外设计。
3. **关键规格与评估结果**
   - 集合规模：**50 个或更多成员**；可扩展到 **1,000 个成员**，对罕见事件捕捉更好（例如 4 天窗口内 34/50/64 kt 风圈累计影响概率）；
   - 2023–2025 年热带气旋检验：路径、强度、风圈半径相较主流业务模式平均有 **1 天或以上** 的提前量优势；
   - 相对 ECMWF ENS：在 300 km 路径误差阈值下有效预报时效延长约 **27 h**；相对 HWRF：在 15 kt 强度误差阈值下延长约 **40 h**；
   - 集合离散度—技巧比校准良好；将 WN-C 纳入加权平均共识集合能显著提升技巧。
   - 论文明确承认：**0.25° 粗分辨率分析场系统性低估气旋强度**；训练大气状态本身不能给气旋特征提供直接监督信号，因此需要 IBTrACS 联合训练和 direct tracker。

---

## 四、 对本项目大作业的具体支撑点

- **本项目直接研究对象的权威出处**：本项目所有 `WNC` 诊断头（$V_{\max}$、$P_{\min}$、RMW、四象限 34/50/64 kt 风圈半径）正是该文的 $s_i^t$ 气旋状态向量；主力权重 `WeatherNextCyclones_<2024` 与该文“每个测试年份用前一年底前数据重新训练”的严格样本外设置一致（评估 2024 年“摩羯”和“山陀儿”）。
- **支撑阶段一“三向消融”的动机**：该文 Extended Data Fig. 4 的消融表明，相比只做分析场训练的 FGN，**co-training（IBTrACS 联合训练）+ direct tracker** 显著降低路径与强度误差。本项目进一步追问：诊断头变强究竟来自底层三维涡旋结构的改进，还是末端统计映射？结果（图 2）：`WN2 <2025` 诊断头 $V_{\max}$ 比 `WNC <2025` 高 `+7.00 kt`（$p=0.0081$）、$P_{\min}$ 偏深 `-6.08 hPa`，但 `WN2` 底层网格气压反而偏浅 `+2.92 hPa`（$p=0.012$）、眼墙峰值涡度 `Peak ζ850` 更弱 `-2.41 × 10^-4 s^-1`（$p=0.00018$）；而 `WNC <2025 − WNC <2024` 的诊断头差异不显著（`+3.81 kt`，$p=0.104$），网格无显著差异——说明总差异中约 65% 来自 `WN2 − WNC25` 配方、约 35% 来自训练截止年份，并且 `WN2` 的高 $V_{\max}$ 并非来自更深的底层涡旋。
- **支撑“0.25° 网格强度低偏”的量化**：WN-C 论文指出 0.25° 分析初值无法分辨气旋峰值风速；本项目可据此讨论同分辨率 `ERA5` 网格峰值 $V_{10\mathrm{m}}$ 仅 26.9 m/s（实况 74.6 m/s 的 36%）、`WNC <2024` 网格 30.7 m/s（约 41%）而标定诊断头恢复到 58.4 m/s（78.3%）的“网格—诊断头双轨”结果，并解释 `WN2` 100 m 网格风对极值载荷的低估（文昌近海 ≥32.9 m/s 概率仅 21.9%，32 成员最大 35.4 m/s，远低于实况 64.3 m/s）。
- **支撑山陀儿“成熟期初值分辨率瓶颈”**：WN-C 使用确定性分析初值 $X_0,X_{-1}$ 且不输入 IBTrACS 实况强度；本项目山陀儿 `09-30 00Z` 起报时实况已达 120 kt，但 0.25° ERA5 网格仅分辨 26.1 m/s（50.7 kt），导致 `+24 h` 相对实况存在 `-40.2 kt` 的短期强度负偏差（见压力测试报告）。这是对该文“0.25° 分析场低强度偏”局限的个例化、定量化验证。
- **支撑风圈通道与行业交叉（阶段四）**：WN-C 是少数同时预报四象限 34/50/64 kt 风圈半径的模型；本项目据此提出近海风电“双轨”预警：`WNC <2024` 在文昌/徐闻给出提前 72–90 h、累计 78.1%–93.8% 的 `R50` 触发概率；而通用版 `WN2` 的 `R50_NE` 在逼近文昌时塌缩到 39.0 km（`WNC <2024` 163.7 km、`IBTrACS` 222.2 km），产生严重漏报风险，业务风圈预警必须使用台风专用版。
- **可写进讨论的“聚合评估 vs 个例边界”**：WN-C 论文报告的是 2023–2025 年**所有热带气旋的总体统计技巧**；本项目补充了两个个例的过程级审计与失效模式：在弱引导鞍型场“山陀儿”中，模型虽能提前 114 h 以 81.2% 成员捕捉 90° 急转向，但滞留期高估深层引导气流（4.47/3.99 vs ERA5 3.33 m/s）使移速偏快 1.7–2.1 倍、登陆时间偏早 24–36 h、逐成员 SSR 仅 0.377–0.450（欠离散）。这说明总体平均技巧不能替代特定流型下的预报边界分析。

---

## 五、 摘要原文与中文翻译

### 英文原文（Nature 摘要，文献上标编号已略去）

> Tropical cyclones are among the most dangerous and costly weather phenomena, but forecasting them remains challenging. Here we introduce WeatherNext Cyclones (WN-C), an artificial intelligence (AI)-based operational weather model that produces state-of-the-art ensemble forecasts of the track, intensity and size of tropical cyclones worldwide. Trained on a combination of global analysis data and a global database of historical tropical cyclones, WN-C generates large ensembles of possible global weather and cyclone scenarios extending 15 days into the future. When evaluated on tropical cyclones from 2023 to 2025, the track, intensity and wind-radius predictions from WN-C offer an average lead-time advantage of 1 day or more over leading operational models—an improvement in accuracy comparable to the progress seen in the last decade of operational development. We achieved these results using inputs that are orders of magnitude coarser than regional models, suggesting that high resolution is not a strict prerequisite for state-of-the-art intensity forecasting and that these coarse atmospheric data contain more intensity signal than has been previously recognized. Including predictions from WN-C in a weighted-average consensus ensemble improves its skill substantially. The scalability of WN-C enables ensembles of up to 1,000 members, which are better at capturing rare events than conventional 50-member ensembles. By providing advanced operational ensemble guidance to human forecasters, this work represents a step change towards more reliable and timely forecasts and warnings that can help to protect lives and to mitigate the devastating effects of tropical cyclones.

### 中文翻译

> 热带气旋是危险性最高、造成损失最大的天气现象之一，但其预报仍然充满挑战。本文介绍 WeatherNext Cyclones（WN-C），一种基于人工智能（AI）的业务化天气模型，可对全球热带气旋的路径、强度和尺度生成最先进的集合预报。WN-C 使用全球分析资料与全球历史热带气旋数据库的联合数据进行训练，能够生成向前延伸 15 天的大型集合，给出可能的全球天气与气旋情景。在 2023—2025 年热带气旋上的评估表明，WN-C 的路径、强度和风圈半径预报相较主流业务模式平均具有 1 天或以上的提前量优势——这一精度提升可与过去十年业务预报发展所取得的进步相媲美。我们使用比区域模式粗多个数量级的输入场取得了这些结果，这表明高分辨率并非获得最先进强度预报的必要前提，而且这些粗分辨率大气数据中包含的强度信号比以往认识到的更多。将 WN-C 的预报纳入加权平均共识集合，可显著提升其预报技巧。WN-C 的可扩展性使其能够生成多达 1,000 个成员的集合，在捕捉罕见事件方面优于传统的 50 成员集合。通过向人类预报员提供先进的业务集合指导，这项工作向更可靠、更及时的预报与预警迈出了变革性的一步，有助于保护生命并减轻热带气旋的破坏性影响。

### 翻译核对点（供验证）

- “size” 在台风语境指气旋**尺度**（风圈半径/范围），不是“大小”的泛称；“wind-radius predictions” 译“风圈半径预报”更贴合该文。
- “lead-time advantage of 1 day or more” 指在同等误差阈值下可多提前约 1 天以上（正文具体为路径延长约 27 h、强度延长约 40 h，见第三节），不是“预报时效为 1 天”。
- “orders of magnitude coarser than regional models” 意为“比区域模式粗糙多个数量级”，指水平分辨率差距，不是数据量大小。
- “weighted-average consensus ensemble” 指业务中常用的加权平均共识集合（multi-model consensus），不是 WN-C 自身内部的集合平均。
- 论文标题在 Nature 页面为 *Operational tropical cyclone forecasting with AI*；《progress_memory》中记录的 DOI 即 10.1038/s41586-026-10953-2，卷期页码 657(8132): 680–688 来自出版社元数据，请以官网页面最终核对为准。
