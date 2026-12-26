# Example 01：2024 超强台风“摩羯”（Yagi）集合分岔与初值反事实干预

本案例展示如何使用 `wn-runtime` 在 **NVIDIA GPU (A100-40GB / H100)** 上部署并流式推演 8 组 $0.25^\circ$、$M=32$ 成员集合（`ctrl`、`dry20`、`shear5`、`shear10` 及 `<2025` / `WeatherNext 2` 跨模型消融），并利用 `wn_runtime.diagnostics` 与 `wn_runtime.interventions` 完成球面涡度动力学提取、配对因果推断与近海风电切出风险评估。

## 目录结构

- `config.yaml`：实验时间窗、南海裁剪域（$5^\circ\text{–}35^\circ\text{N},\ 105^\circ\text{–}135^\circ\text{E}$）、初值扰动搜索框与近海风电场坐标
- `run_rollout_nvidia.sh`：调用 `wn-runtime rollout` 运行全部 8 组集合（或使用 `--model wnc_mini` 在单卡 T4 上快速冒烟）
- `extract_3d_diagnostics.py`：从一级三维 `.nc` 切片流式提取二级诊断表与二维台风中心相对合成场
- `run_statistical_analysis.py`：生成路径/强度技巧、三向消融、集合分岔检验与固定种子配对反事实 ACE 统计表
- `plot_figures.py`：绘制 `fig1`–`fig6` 全部 300-DPI PNG / PDF 图件
- `report.md`：完整定量分析报告
- `results/`：入库二级统计表（`tables/`）与成稿图（`figures/`）

## 复现命令

```bash
# 1. 云端 NVIDIA GPU 流式集合推演（亦可用 --model wnc_mini --num-members 4 做 1.0° 快速冒烟）
bash examples/01_typhoon_yagi_2024/run_rollout_nvidia.sh

# 2. 从一级裁剪 .nc (默认读取 ../../data) 提取二级物理诊断表
python3 examples/01_typhoon_yagi_2024/extract_3d_diagnostics.py

# 3. 运行统计与配对反事实因果检验（秒级完成，无需 GPU）
python3 examples/01_typhoon_yagi_2024/run_statistical_analysis.py

# 4. 生成 fig1–fig6 论文级图表
python3 examples/01_typhoon_yagi_2024/plot_figures.py
```
