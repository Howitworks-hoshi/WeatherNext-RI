# 本地与云端后处理诊断、统计及出图脚本目录（`scripts/local/`）

本目录存放全部无需 GPU 的后处理诊断、因果统计与论文级出图脚本，覆盖主线个例“摩羯”（Yagi）阶段 1–4 与样本外压力测试“山陀儿”（Krathon），支持在本地 `weathernext-ri` 环境（读取 `data/`）或在挂载 Google Drive 的 Colab CPU 节点（读取 `/content/drive/MyDrive/WeatherNext_Yagi_0p25`）直接运行：

## 一、 台风“摩羯”（Yagi）阶段 1–4 脚本

1. **`extract_3d_diagnostics.py`**（一级 3D 网格 $\to$ 二级诊断表与二维合成场）：
   流式读取 ERA5 0.25° 基准场与全部 8 组 32 成员集合 `.nc` 切片（含 `--stage-local-tmp` 本地暂存加速与按变量整块读入优化），调用 `src/weathernext_ri/diagnostics.py` 与 `perturbations.py` 提取：
   - `yagi_0p25_member_diagnostics.csv`（全部 8 组 32 成员 + 锚点 `t=0h` 干预初值 + ERA5 基准的涡度拉伸、平流、切变、倾侧、暖心、水汽、网格极值与海陆占比）；
   - `yagi_0p25_offshore_wind_sites.csv`（文昌、徐闻、阳江三座近海风电场四象限 34/50/64 kt 暴风圈判定与双线性插值 10 m / 原生 100 m 风速）；
   - `yagi_0p25_composites_2d.npz`（台风中心相对坐标二维合成场、0.25° 精确海陆掩膜及 `WN2`/`ERA5` 100 m 峰值风速空间分布；该文件受 `.gitignore` 忽略，不入库）。
2. **`run_statistical_analysis.py`**（二级表 $\to$ 阶段 1–4 统计检验表与核心摘要 JSON）：
   基于轻量化二级表在数秒内完成全部 4 阶段定量分析，输出 `stage1_*` 至 `stage4_*` 共 9 份统计 CSV 与 `stage1_4_key_metrics.json`（含路径/强度误差、Spread-Skill Ratio、24h RI 概率与 Brier Score、`<2024`/`<2025`/`WN2` 三向配对消融分解、集合分岔 Welch/MWU 检验、固定 FGN 种子配对反事实 ACE 与 Bootstrap 95% 置信区间、初值扰动松弛曲线及近海风电切出提前量汇总）。
3. **`plot_all_figures.py`**（二级表 + 二维合成场 $\to$ `fig1`–`fig6` 论文级多子图 PNG/PDF）：
   无 `cartopy` 依赖，生成 `fig1_stage1_track_intensity_ri` 至 `fig6_stage2_3_spatial_composites` 共 6 套 300-DPI PNG 与矢量 PDF 图件至 `results/figures/`。

## 二、 台风“山陀儿”（Krathon）压力测试与双台风对照脚本

4. **`extract_krathon_diagnostics.py`**（一级 3D 网格 $\to$ 山陀儿二级诊断表与天气尺度二维场）：
   保持与 `extract_3d_diagnostics.py` 一致的球面涡度收支与风圈口径，并补充提取 6 h 移速/移向、850–300 hPa 深层引导气流、500 hPa 副高/北槽/大陆高压区位势高度、核心 SST 及台湾海峡风电点位（高雄、云林、彰化）风圈风险，输出：
   - `krathon_0p25_member_diagnostics.csv`
   - `krathon_0p25_offshore_wind_sites.csv`
   - `krathon_0p25_synoptic_2d.npz`（受 `.gitignore` 忽略，不入库）
5. **`analyze_and_plot_krathon.py`**（二级表 + 二维场 $\to$ 统计对照表与 `fig7`、`fig8`）：
   生成 `krathon_track_intensity_skill.csv`、`krathon_member_summary.csv`、`krathon_vs_yagi_comparison.csv`、`krathon_offshore_wind_risk.csv` 与 `krathon_key_metrics.json`，并绘制 `fig7_krathon_stress_test.{png,pdf}` 与 `fig8_krathon_steering_yagi_compare.{png,pdf}`。

## 三、 历史归档脚本

6. **`summarize_smoke_diagnostics.py`**：
   阶段 1A `WeatherNextCyclones_Mini`（$1.0^\circ$）冒烟实验的诊断与四宫格汇总脚本。

## 复现命令示例

```bash
# === 1. 台风“摩羯”主线 ===
# 1a. 从一级网格提取二级诊断表与二维合成场（本地 data/ 或挂载 Drive 的 Colab CPU）
python3 scripts/local/extract_3d_diagnostics.py \
  --data-dir data \
  --out-dir results/tables \
  --stage-local-tmp /tmp/wn_nc_stage

# 1b. 运行阶段 1-4 全部统计与因果检验
python3 scripts/local/run_statistical_analysis.py \
  --in-dir results/tables \
  --tracks-dir results/tables \
  --out-dir results/tables

# 1c. 生成 fig1–fig6 论文级成稿图（PNG + PDF）
python3 scripts/local/plot_all_figures.py \
  --tables-dir results/tables \
  --fig-dir results/figures

# === 2. 台风“山陀儿”样本外压力测试与双台风对照 ===
# 2a. 从一级网格提取山陀儿三维/引导气流诊断与二维天气尺度场
python3 scripts/local/extract_krathon_diagnostics.py \
  --data-dir data/krathon_2024 \
  --out-dir results/tables

# 2b. 运行统计对照并生成 fig7–fig8（PNG + PDF）
python3 scripts/local/analyze_and_plot_krathon.py \
  --krathon-diag-dir results/tables \
  --yagi-tables-dir results/tables \
  --out-tables-dir results/tables \
  --out-fig-dir results/figures
```
