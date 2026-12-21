# 15 Bi et al. (2023) — Pangu-Weather：三维深度网络实现全球中期天气预报

> 笔记状态：待核对（摘要翻译见第五节）
> 所属模块：B（近 5 年 AI 全球气象大模型，原清单第 7 条）
> 对应本项目：报告引言（AI 气象模型发展脉络）、AI 路径技巧与确定性模型局限、Hakim & Masanam 动力学测试对象

---

## 一、 完整题录信息

- **作者**：Bi, K., Xie, L., Zhang, H., Chen, X., Gu, X., & Tian, Q.
- **年份**：2023
- **题名**：*Accurate medium-range global weather forecasting with 3D neural networks*
- **期刊**：*Nature*
- **卷期页码**：619(7970), 533–538
- **DOI**：10.1038/s41586-023-06185-3
- **链接**：https://www.nature.com/articles/s41586-023-06185-3

---

## 二、 解决的核心科学/工程问题

1. 传统数值天气预报（NWP）精度高但计算代价巨大；此前的 AI 气象方法能大幅加速，但预报精度仍明显低于 NWP。
2. 提出 Pangu-Weather：一种基于人工智能的全球中期确定性天气预报方法，用三维深度网络处理天气数据的复杂空间结构。
3. 验证其在再分析资料上的全球中期预报技巧、极端天气预报、集合预报应用以及热带气旋路径追踪能力。

---

## 三、 关键物理方程、指标定义或方法设计

1. **关键架构设计**
   - **三维深度网络 + 地球特定先验（Earth-specific priors）**：针对经纬度网格与等压面三维结构设计，而不是把大气当作普通图像；
   - **分层时间聚合策略（hierarchical temporal aggregation）**：分别训练不同预报时间步长（如 1 h、3 h、7 h 等）的模型并按层级组合，以减少自回归预报的累积误差（具体步长配置以原文为准）；
   - 训练数据：**39 年全球数据**（再分析资料）。
2. **关键结果（摘要）**
   - 在再分析数据上，对所有测试变量均取得比 ECMWF 业务 IFS 更强的确定性预报；
   - 对极端天气预报和集合预报也表现良好；
   - 以再分析资料起报时，**热带气旋路径追踪**的准确率高于 ECMWF-HRES。
3. **与本项目模型的关系**
   - Pangu-Weather 是**确定性单预报**模型（预测单一状态），不直接输出概率分布；后续 GenCast/FGN/WN-C 走向概率集合框架。
   - Pangu-Weather 输出的 0.25° 网格强度同样受粗分辨率平滑限制（AI 模型强度偏弱的共性问题），并非本项目所用的气旋专用模型。

---

## 四、 对本项目大作业的具体支撑点

- **报告引言的“AI 气象发展线”**：Pangu-Weather（确定性 3D Transformer）→ GraphCast（GNN 确定性）→ GenCast（扩散概率集合）→ FGN/WeatherNext 2（低维噪声条件归一化）→ WeatherNext Cyclones（气旋联合训练 + 诊断头）。本项目站在这一脉络上追问：**当 AI 模型从“路径强”走向“强度/RI 概率强”时，其技巧究竟来自底层三维物理场的改善，还是末端统计映射？**（对应图 2 的 `WN2` vs `WNC` 拆分）。
- **支撑“热带气旋路径强、强度弱”的文献背景**：Pangu-Weather 报告热带气旋追踪优于 ECMWF-HRES（路径能力），但其 0.25° 网格无法分辨眼墙峰值风速；本项目实测同分辨率 ERA5 网格峰值 $V_{10\mathrm{m}}$ 仅 26.9 m/s（实况 74.6 m/s 的 36%），而 `WNC <2024` 标定诊断头恢复到 58.4 m/s（78.3%），可引 Pangu/GraphCast 一系说明“路径技巧高不等于极值强度报得准”。
- **与 Hakim & Masanam (2024) 的衔接**：后者以 Pangu-Weather 为对象做四类经典动力学实验（Matsuno–Gill 响应、斜压波/锋面、地转调整、飓风生成），检验 AI 模式是否编码了真实物理规律；本项目则在 WN-C 上做真实个例的初值反事实干预（`Exp-Dry`/`Exp-Shear`），两者在方法论上直接呼应（见 17 篇）。
- **确定性 vs 概率的边界**：Pangu-Weather 是单一确定性预报，无法表达不确定性；本项目工作基于 32 成员概率集合（`WNC <2024`），并在山陀儿压力测试中发现集合欠离散（逐成员 SSR 0.377–0.450），正是对“从确定性到概率”这一跨越后仍需检验的集合可靠性问题。
- **引用注意**：Pangu-Weather 训练数据截至约 2022/2023 年，与本项目 2024 年严格样本外评估的模型 `WNC <2024` 不是同一模型；它在报告中只作为 AI NWP 发展背景，不参与本项目的样本外消融比较。

---

## 五、 摘要原文与中文翻译

### 英文原文（Nature 摘要，原文文献上标编号已略去；末句为 Nature 页面连排的概述句）

> Weather forecasting is important for science and society. At present, the most accurate forecast system is the numerical weather prediction (NWP) method, which represents atmospheric states as discretized grids and numerically solves partial differential equations that describe the transition between those states. However, this procedure is computationally expensive. Recently, artificial-intelligence-based methods have shown potential in accelerating weather forecasting by orders of magnitude, but the forecast accuracy is still significantly lower than that of NWP methods. Here we introduce an artificial-intelligence-based method for accurate, medium-range global weather forecasting. We show that three-dimensional deep networks equipped with Earth-specific priors are effective at dealing with complex patterns in weather data, and that a hierarchical temporal aggregation strategy reduces accumulation errors in medium-range forecasting. Trained on 39 years of global data, our program, Pangu-Weather, obtains stronger deterministic forecast results on reanalysis data in all tested variables when compared with the world's best NWP system, the operational integrated forecasting system of the European Centre for Medium-Range Weather Forecasts (ECMWF). Our method also works well with extreme weather forecasts and ensemble forecasts. When initialized with reanalysis data, the accuracy of tracking tropical cyclones is also higher than that of ECMWF-HRES. Three-dimensional deep neural networks can be trained to forecast global weather patterns, including extreme weather, with accuracy greater than or equal to that of the best numerical weather prediction models.

### 中文翻译

> 天气预报对科学和社会都很重要。目前最准确的预报系统是数值天气预报（NWP）方法，它把大气状态表示为离散网格，并用数值方法求解描述这些状态之间转换的偏微分方程。然而，这一过程的计算代价很高。近来，基于人工智能的方法已显示出将天气预报加速数个数量级的潜力，但其预报准确率仍显著低于 NWP 方法。本文提出一种基于人工智能的准确全球中期天气预报方法。我们表明，配备地球特定先验的三维深度网络能够有效处理天气数据中的复杂模式，且分层时间聚合策略可以减少中期预报中的累积误差。我们的程序 Pangu-Weather 使用 39 年全球数据训练，在再分析资料上对所有被测试的变量都取得了比世界上最强的 NWP 系统——欧洲中期天气预报中心（ECMWF）的业务综合预报系统——更强的确定性预报结果。我们的方法在极端天气预报和集合预报上也表现良好。当用再分析资料起报时，追踪热带气旋的准确率也高于 ECMWF-HRES。三维深度神经网络可以被训练来预报全球天气模式（包括极端天气），其准确率达到或超过最好的数值天气预报模型。

### 翻译核对点（供验证）

- “Earth-specific priors” 译“地球特定先验”（也可译“地球特异性先验”/“地球先验知识”）。
- “hierarchical temporal aggregation strategy” 译“分层时间聚合策略”，指用多个时间步长模型层级式组合预报，不是“时间平均”。
- “operational integrated forecasting system of ECMWF” 即 ECMWF 的 IFS，译为“业务综合预报系统”；“ECMWF-HRES” 保留缩写，指 ECMWF 高分辨率确定性预报。
- “deterministic forecast” = 确定性预报；“ensemble forecasts” = 集合预报。
- 摘要原文中的文献上标编号已略去；最后一句在 Nature 页面中与摘要连排，属于概述/总结句，引用时可只引前面主体。
