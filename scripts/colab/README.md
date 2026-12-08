# Colab 远端集合推理脚本目录说明（`scripts/colab/`）

本目录存放需要在 Google Colab `A100` / `H100` 实例上执行的模型加载、ARCO-ERA5 初值读取、初值平滑物理扰动、FGN 集合滚动推理以及南海区域实时裁剪脚本：

- `run_mini_smoke.py`：阶段 1A `WeatherNextCyclones_Mini`（$1.0^\circ$，`<2024` 样本外权重）全链路冒烟与 `Exp-Dry` 探路脚本（适配 `T4`）。
- `benchmark_0p25_hardware.py`：阶段 1B 正式 $0.25^\circ$ 显存水位、单步吞吐、`Exp-Dry`/`Exp-Shear` 真实 ERA5 初值校验及 `direct_tracker` 测速探针。
- `run_0p25_experiments.py`：阶段 2 & 3 正式 $0.25^\circ$、$M=32$（`model1..4 × 8` 固定种子）、$120\text{ h}$ 流式裁剪推理与 `part_model{1..4}` 断点续跑主脚本（同时支持 `wnc`、`wnc25` 与 `wn2`，以及 `ctrl`、`dry20`、`shear5`、`shear10`）。

## 运行与计费安全准则

1. **混合精度与显存分配器（`A100-40GB` 已验证）**：脚本默认固定启用官方 `Bfloat16Cast`（`--precision bf16`，保持 `float32` 权重、残差封装与输出，内部 GNN/Transformer 激活为 `bfloat16`，跨不同显存规格 GPU 保持推理精度严格一致），并注入 `TF_GPU_ALLOCATOR=cuda_malloc_async` 与 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.88`（实测峰值显存 `21.50 GB`，稳态 `3.35 s/step`），请勿开启 `jax_enable_x64`。
2. **固定随机种子配对（方案 B）**：主力模型 `WeatherNext Cyclones`（`<2024`）的控制组（`ctrl`）、反事实干预组（`dry20`、`shear5`、`shear10`）、同截止年份消融组（`wnc25` `ctrl`）及通用版 `WeatherNext 2`（`<2025`）对照均共享 `fgn_base_seed = 20240911`，保证逐成员（`member_idx = 0..31`）随机噪声向量严格一一对应。
3. **流式即时追踪与南海裁剪**：每个成员完成 20 步全球积分后立即在内存中调用 `direct_tracker` 提取台风路径/极值/四象限风圈，随后裁剪保留南海窗口（$5^\circ\text{–}35^\circ\text{N},\ 105^\circ\text{–}135^\circ\text{E}$）并释放全球张量，最后经 `drive.flush_and_unmount()` 归档至 Google Drive。
4. **及时释放算力**：数据刷写至云盘并完成校验后，立即执行 `colab stop -s <session>` 释放远端实例，避免空转消耗计算单元。
