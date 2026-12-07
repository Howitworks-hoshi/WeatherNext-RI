# 本地诊断、统计与出图脚本目录说明（`scripts/local/`）

本目录存放全部在本地环境（无需 GPU）运行的后处理分析与可视化脚本，按研究阶段划分为：

1. **双模型路径、极值强度与平滑偏差对比**：读取 `data/wnc_*.nc`、`data/wn2_*.nc` 与最佳路径，对比 `WeatherNext Cyclones` 标定诊断头（$V_{\max}, P_{\min}, \text{RMW}$）与两模型底层 $0.25^\circ$ 网格极值，输出二级统计表至 `results/tables/`。
2. **球面涡度收支与垂直对齐计算**：调用 `src/weathernext_ri/diagnostics.py` 计算强增强组、弱增强组、ERA5 以及 `WeatherNext 2` 对照组的 $850\text{ hPa}$ 涡管拉伸项、水平平流项及高低层涡旋中心偏移距离。
3. **配对反事实因果检验**：对比固定随机种子下 `WeatherNext Cyclones` 控制组与干预组的末端诊断头强度差及底层涡管拉伸差，计算平均因果效应（ACE）及置信区间。
4. **近海风电暴风圈与 $100\text{ m}$ 风速交叉风险评估**：针对文昌、徐闻、阳江近海风电场代表坐标，并列绘制 `WeatherNext Cyclones` 四象限 50/64 kt 风圈覆盖概率与 `WeatherNext 2` 原生 $100\text{ m}$ 风速超越切出阈值（$25\text{ m/s}$）的概率演变图至 `results/figures/`。
