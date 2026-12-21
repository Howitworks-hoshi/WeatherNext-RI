# 24 Fortin et al. (2014) — 集合离散度与集合平均 RMSE 的理论匹配关系（SSR 口径标准出处）

> 笔记状态：已核对题录与核心公式（第五节为基于出版社页面整理的摘要概览，正式引用逐字原文请核对原刊）
> 所属模块：B / C（集合预报统计检验与可靠性评估，支撑双台风 SSR 校准分析）
> 对应本项目：阶段一（摩羯有限集合订正 SSR）与山陀儿双台风同口径 SSR 欠离散判定

---

## 一、 完整题录信息

- **作者**：Fortin, V., Abaza, M., Anctil, F., & Turcotte, R.
- **年份**：2014
- **题名**：*Why Should Ensemble Spread Match the RMSE of the Ensemble Mean?*
- **期刊**：*Journal of Hydrometeorology*
- **卷期页码**：15(4), 1708–1713
- **DOI**：10.1175/JHM-D-14-0008.1
- **链接**：
  - DOI：https://doi.org/10.1175/JHM-D-14-0008.1

---

## 二、 解决的核心科学/工程问题

1. 在气象与水文集合预报可靠性评估中，“集合离散度（ensemble spread）应当与集合平均的均方根误差（RMSE）相匹配”是广泛使用的标准判据，但既有文献在跨时次/空间汇总离散度时长期混用两种不等价算法：**先求方差均值再开方** vs **直接对标准差求平均**。
2. 基于概率论与可交换性假设（exchangeability，即观测与各集合成员同分布），严格推导有限集合规模 $M$ 下集合平均均方误差与集合样本方差的精确期望关系。
3. 证明直接平均标准差在数学上受 Jensen 不等式影响而存在系统偏差，并给出集合离散度—技巧比（Spread–Skill Ratio, SSR）的规范计算公式。

---

## 三、 关键物理方程、指标定义或方法设计

1. **有限集合规模 $M$ 下的精确期望关系（可交换性假设）**
   - 设 $M$ 个集合成员与观测真值满足统计可交换性，则集合平均误差的期望均方（MSE）与无偏样本方差 $s^2 = \frac{1}{M-1}\sum_{m=1}^M (x_m - \bar{x})^2$ 的期望满足：
     $$\mathbb{E}\left[(\bar{x} - y)^2\right] = \frac{M+1}{M}\,\mathbb{E}[s^2]$$
   - 因此，经**有限集合订正**后的理想校准条件为：
     $$\mathrm{SSR}_{\text{mean}} = \frac{\sqrt{\frac{M+1}{M}\,\overline{s^2}}}{\mathrm{RMSE}(\bar{x}, y)} \approx 1$$
   - 若以**单成员误差均方根（member RMSE）**为分母，由于 $\mathbb{E}[(x_m - y)^2] = 2\,\mathbb{E}[s^2]$，理想校准基准为：
     $$\mathrm{SSR}_{\text{member}} = \frac{\sqrt{\overline{s^2}}}{\mathrm{RMSE}_{\text{member}}} \approx \frac{1}{\sqrt{2}} \approx 0.707$$
2. **方法纠偏要点**
   - 跨样本聚合离散度必须计算**均方根方差**（root mean variance，$\sqrt{\overline{s^2}}$），而不是标准差的算术平均（$\overline{s}$），否则会系统性低估集合离散度。
   - **判读准则**：当 SSR 显著小于理想基准（集合平均口径 $<1$，或逐成员口径 $<0.707$）时，表明集合**欠离散（under-dispersive / 过度自信）**；显著大于理想基准则表明过离散。

---

## 四、 对本项目大作业的具体支撑点

- **为本项目两套 SSR 口径提供严格数学出处**：
  - 在摩羯阶段一报告（[stage4_analysis_report.md](../stage4_analysis_report.md)）中，本项目采用含有限集合订正的集合平均口径 $\text{Spread}_{\text{adj}} = \sqrt{(M+1)/M}\cdot\text{Spread}$，测得锚点 `09-03 00Z` 在 `+72..+96 h` 的 SSR 介于 `1.24–1.85`（仅 `+18/+36 h` 略低于 1，为 `0.95 / 0.97`），说明稳定副高流型下 `WNC <2024` 未出现明显欠离散。
  - 在双台风同口径对比表（[krathon_stress_test_report.md](../krathon_stress_test_report.md)）中，本项目统一采用逐成员口径 $\text{SSR} = \text{spread} / \text{member\_RMSE}$（理想校准线 $1/\sqrt{2} \approx 0.707$）：摩羯稳定在 `0.753–0.898`（略高于 `0.707`，校准良好），而山陀儿 `09-28 12Z` 在 `+48..+120 h` 跌至 **`0.377–0.450`**（`09-30 00Z` 在 `+24/+72 h` 为 `0.555 / 0.531`），定量证实弱引导鞍型场系统性移速偏差导致了严重的集合欠离散。
- **区分两套口径，避免读者混淆**：引用本文可在方法学一节清晰交代为何本项目阶段一以 `1.0` 为基准、双台风逐成员对比表以 `0.707` 为基准，消除审稿人/评委对数字口径的疑问。

---

## 五、 核心摘要要点与中文整理

### 摘要要点说明（基于出版社与文献库页面整理，非逐字原文）

> 本文探讨气象与水文集合预报可靠性评估中一个基础但常被误用的诊断关系：为何在可靠（可交换）的集合预报系统中，集合离散度应当等于集合平均预报的均方根误差（RMSE）。作者指出，既往研究在计算平均集合离散度时混用了“平均方差开方（root mean variance）”与“标准差算术平均（mean standard deviation）”两种方法；论文利用概率论严格推导了有限集合成员数 $M$ 下集合平均误差方差与样本方差的理论关系（包含 $(M+1)/M$ 有限样本订正因子），并证明只有先求方差均值再开方的定义与概率论一致，直接平均标准差在数学上不成立，应当在集合离散度—技巧评估中予以弃用。

### 核对提示（供验证）

- 若最终报告中需要直接逐字摘录英文摘要，请通过 DOI 链接查阅 *Journal of Hydrometeorology* 官网原刊页面确认。
- 引用格式建议：Fortin, V., Abaza, M., Anctil, F., & Turcotte, R. (2014). Why should ensemble spread match the RMSE of the ensemble mean? *Journal of Hydrometeorology*, 15(4), 1708–1713.
