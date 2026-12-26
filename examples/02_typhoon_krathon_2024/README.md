# Example 02：2024 超强台风“山陀儿”（Krathon）弱引导鞍型场压力测试（Cloud TPU v6e-1）

本案例展示如何使用 `wn-runtime` 在 **GCP Cloud TPU v6e-1**（启用稠密布尔掩膜与 24 层 Splash Attention 缓存，`block_q=1024, block_kv=512`，单成员 20 步仅 `~14 s`）上推演 2024 年超强台风“山陀儿”两组严格样本外 $M=32$ 集合（`2024-09-28T12Z` 与 `2024-09-30T00Z`），并与 [Example 01（台风“摩羯”）](../01_typhoon_yagi_2024/) 进行同口径双台风预报边界对比。

## 目录结构

- `config.yaml`：实验起报时间、西北太平洋裁剪域（$8^\circ\text{–}38^\circ\text{N},\ 108^\circ\text{–}138^\circ\text{E}$）与台湾海峡离岸风电坐标
- `run_rollout_tpu.sh`：调用 `wn-runtime rollout` 在 Cloud TPU v6e-1 上批量推演两组 32 成员集合（总耗时约 33 分钟）
- `extract_diagnostics.py`：提取球面涡度收支、850–300 hPa 深层环境引导气流、500 hPa 鞍型场位势高度与风电风险表
- `analyze_and_plot.py`：生成双台风对比统计表与 `fig7`、`fig8` 成稿图
- `report.md`：压力测试与双台风预报边界定量报告
- `results/`：入库二级统计表（`tables/`）与成稿图（`figures/`）

## 复现命令

```bash
# 1. GCP Cloud TPU v6e-1 批量集合推演
bash examples/02_typhoon_krathon_2024/run_rollout_tpu.sh

# 2. 从一级裁剪 .nc (默认读取 ../../data/krathon_2024) 提取诊断表与 500 hPa 天气尺度二维场
python3 examples/02_typhoon_krathon_2024/extract_diagnostics.py

# 3. 运行双台风对比统计并生成 fig7–fig8
python3 examples/02_typhoon_krathon_2024/analyze_and_plot.py
```
