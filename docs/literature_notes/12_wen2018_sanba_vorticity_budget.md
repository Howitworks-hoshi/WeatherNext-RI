# 12 温晓培等 (2018) — 超强台风 SANBA 发展演变过程中涡度及环流收支的诊断分析（中文核心）

> 笔记状态：待核对（摘要英文翻译见第五节）
> 所属模块：A（中文 RI 文献，原清单第 5 条候选）
> 对应本项目：涡度方程中的散度/倾斜项、尺度分离与“区域平均会抵消”的方法论

---

## 一、 完整题录信息

- **作者**：温晓培, 隆霄, 田畅, 袁铁, 荆肖军
- **年份**：2018
- **题名**：超强台风SANBA发展演变过程中涡度及环流收支的诊断分析
- **期刊**：热带气象学报（Journal of Tropical Meteorology）
- **卷期页码**：34(1), 87–101
- **DOI**：10.16032/j.issn.1004-4965.2018.01.009
- **链接**：
  - 文章页：https://rdqxxb.itmm.org.cn/cn/article/doi/10.16032/j.issn.1004-4965.2018.01.009
  - HTML：https://rdqxxb.itmm.org.cn/cn/article/doi/10.16032/j.issn.1004-4965.2018.01.009?viewType=HTML

---

## 二、 解决的核心科学/工程问题

1. 台风增强过程与气旋性涡度的急剧发展相伴；本文利用 WRF 模式模拟结果，诊断超强台风 SANBA（2012）突然增强过程中垂直涡度与环流的发展演变特征。
2. 使用**滑动平均的空间滤波方法**对模拟结果进行**尺度分离**，区分不同尺度对涡旋增强的贡献。
3. 揭示从热带风暴 → 强热带风暴 → 强台风不同阶段，对流层低层散度项、倾斜项、低层径向入流与环流收支的变化。

---

## 三、 关键物理方程、指标定义或方法设计

1. **主要结论**
   - 台风突然增强过程中：眼壁区上升速度增大、暖心结构增强、垂直涡度迅速增强。
   - **热带风暴 → 强热带风暴阶段**：对流层低层辐散辐合及垂直速度分布的不均匀对涡旋结构增强的贡献相当；台风内部以增强区域为主，同时与减弱区域**交错分布**。
   - **强热带风暴 → 强台风阶段**：对流层低层**散度项**与**倾斜项**在台风中心附近均表现为强的正中心；台风低层**径向入流增强**导致低层辐合加强，对台风增强起主要作用。
   - 台风中心区域平均环流强度随台风增强而增大，并从 900 hPa 不断向高层发展；环流方程中的 **EED/EET 项**（原文缩写，具体展开见原文）的发展变化可以表征发展初期散度项和倾斜项的主要变化。
2. **常用垂直涡度方程（与本项目对应；具体形式以原文为准）**
   $$\frac{\partial \zeta}{\partial t} = -\mathbf{V}_h\cdot\nabla_h\zeta - w\frac{\partial\zeta}{\partial p} - (\zeta+f)\nabla_h\cdot\mathbf{V}_h + \text{倾斜项} + \text{摩擦/扩散项}$$
   - 散度项 $ -(\zeta+f)\nabla_h\cdot\mathbf{V}_h $ 即本项目的 `Stretch`（涡管拉伸）；
   - 倾斜项反映水平涡度被垂直速度/斜压结构扭转为垂直涡度；
   - 本项目由于 6 h 时间间隔与 13 层等压面，不强行闭合含摩擦与次网格残差的全收支，只做同网格算子的相对量级与组间/配对对照。
3. **方法要点：滑动平均空间滤波做尺度分离**
   - 通过空间滑动平均把场分解为不同尺度分量，从而分别考察尺度相互作用项（如 EED/EET 项）对涡度和环流演变的贡献。
   - 本项目采用的诊断场为 0.25° 原始输出，未做显式尺度分离；仅用台风中心相对坐标合成与方位角分解（一波偶极子）定性区分对称/非对称部分。

---

## 四、 对本项目大作业的具体支撑点

- **支撑“低层辐合/散度项与倾斜项在增强中起主要作用”**：本文在 SANBA 强台风阶段发现低层散度项与倾斜项在中心附近均为强正中心，低层径向入流增强导致低层辐合加强——与本项目阶段二强增强组 `+18 h` 更强 `core_div850`（`-1.44` vs `-0.64 × 10^-5 s^-1`，$p=0.036$）、`+24 h` 更大 `Peak ζ850`（`12.59` vs `9.08 × 10^-4 s^-1`，$p=0.004$）和更强垂直对齐相互印证。
- **支撑“不要只看区域平均”的诊断态度**：本文明确指出增强过程中“增强区域与减弱区域交错分布”；本项目也发现 `850 hPa` 涡管拉伸在 $r\le200$ km 内呈方位角一波偶极子（强增强组西南/西侧正、东/东北侧负），全盘面平均会正负抵消（`Strong − Weak` 二维差值极值达 `+85.8` / `-115.7 × 10^-9 s^-2`），因此用二维合成与眼墙峰值涡度联合判读。这与本文“空间不均匀/交错分布”的结论一致，可作为方法学引用。
- **为“倾斜项”提供背景**：本项目在阶段二用到倾侧距离 `tilt_500_850`、`tilt_200_850` 以及 `Exp-Shear` 对倾侧的影响（`Shear10 − Shear5` 在早期使 500–850 hPa 倾侧距离显著增大 `+1.69 km`，$p=0.011$），但未直接计算涡度方程中的倾斜项；本文可作为“倾斜项在增强中可能重要”的中文文献依据，并提示未来可在 WN-C 13 层输出上补充倾斜项诊断。
- **与样本外设置的关系**：SANBA（2012）属于 `WNC <2024` 训练期内历史个例，仅作机制与方法背景参考，不计入本项目样本外检验；同时本文用 WRF 模拟结果诊断，与 AI 模式诊断存在模式差异，引用时需说明。
- **尺度分离的局限与展望**：本文用滑动平均滤波分离尺度；本项目 0.25° 网格、6 h 输出只能解析大尺度部分。报告中可写“未来可在更高分辨率或嵌套降尺度输出上做尺度分离，检验 `Exp-Dry`/`Exp-Shear` 响应中涡动—平均相互作用（EED/EET 类项）的贡献”。

---

## 五、 摘要原文与翻译

### 中文摘要原文（热带气象学报，逐字）

> 台风的增强过程与气旋性涡度的急剧发展相伴。使用滑动平均的空间滤波方法对WRF模式的模拟结果进行尺度分离, 进而诊断分析台风SANBA突然增强过程中垂直涡度及环流的发展演变特征。结果表明, 台风突然增强的过程中, 眼壁区上升速度增大, 暖心结构增强, 同时垂直涡度迅速增强。当SANBA从热带风暴发展为强热带风暴时, 对流层低层辐散辐合及垂直速度分布的不均匀对台风涡旋结构的增强强度相当, 在台风内部以增强区域为主同时与减弱区域交错分布; 当SANBA发展增强为强台风时, 对流层低层的散度项与倾斜项在台风中心附近均表现为强的正中心, 台风低层径向入流的增强导致低层辐合加强对台风的增强起到主要作用。台风中心区域平均环流强度随台风的不断增强而不断增大, 且从900 hPa高度不断向高层发展, 其中环流方程中的EED/EET项的发展变化可以表征台风发展初期散度项和倾斜项的主要变化。

### 英文参考翻译（笔记作者自译，供报告英文摘要/图注参考）

> Typhoon intensification is accompanied by rapid development of cyclonic vorticity. In this study, a moving-average spatial filtering method is used to perform scale separation on the simulation results of the WRF model, and the evolution of vertical vorticity and circulation during the sudden intensification of Typhoon SANBA is then diagnosed. The results show that during the sudden intensification, the updraft in the eyewall region strengthens, the warm-core structure intensifies, and the vertical vorticity increases rapidly. When SANBA developed from a tropical storm into a severe tropical storm, the inhomogeneity of lower-tropospheric divergence/convergence and vertical velocity distribution contributed comparably to the strengthening of the vortex structure; inside the typhoon, regions of enhancement dominated but were interleaved with regions of weakening. When SANBA intensified into a severe typhoon, the divergence term and tilting term in the lower troposphere both exhibited strong positive centers near the typhoon center, and enhanced low-level radial inflow led to strengthened low-level convergence, which played the main role in typhoon intensification. The mean circulation intensity in the typhoon-center region increased continuously with typhoon intensification and developed upward from the 900 hPa level. The evolution of the EED/EET terms in the circulation equation can characterize the main changes in the divergence and tilting terms during the early stage of typhoon development.

### 翻译核对点（供验证）

- “滑动平均的空间滤波方法” = moving-average spatial filtering method；“尺度分离” = scale separation。
- “热带风暴/强热带风暴/强台风” = tropical storm / severe tropical storm / severe typhoon（中国热带气旋等级标准译法）。
- “散度项” = divergence term；“倾斜项” = tilting term；“径向入流” = radial inflow。
- “EED/EET项”在摘要中为原文缩写，未展开；英文翻译保留 EED/EET，若报告需写全称请查原文定义。
- “暖心结构” = warm-core structure；“眼壁区上升速度” = updraft (vertical velocity) in the eyewall region。
- 引用格式建议：温晓培, 隆霄, 田畅, 等. 超强台风SANBA发展演变过程中涡度及环流收支的诊断分析[J]. 热带气象学报, 2018, 34(1): 87–101.
