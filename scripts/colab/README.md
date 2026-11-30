# Colab 远端集合推理脚本目录说明（`scripts/colab/`）

本目录存放需要在 Google Colab `A100` / `H100` 实例上执行的模型加载、ARCO-ERA5 初值读取、初值平滑物理扰动、FGN 集合滚动推理以及南海区域实时裁剪脚本。

## 运行与计费安全准则

1. **精度设置**：WeatherNext 2 推理采用原生 `bfloat16` / `float32`，不要开启 `jax_enable_x64`，以控制 40–80 GB 显存开销。
2. **单会话合并执行**：实例分配成功后，尽量在同一会话内连续完成控制组（`ctrl`）与反事实干预组（`dry`、`shear`）的整批推理；固定相同的 `fgn_base_seed` 保证逐成员随机噪声向量严格配对。
3. **云端裁剪后再回传**：全球 $0.25^\circ$ 32 成员多步输出体积较大，必须在 `/content` 内先按 `configs/yagi_2024_exp.yaml` 中的 `domain_crop`（$5^\circ\text{–}35^\circ\text{N},\ 105^\circ\text{–}135^\circ\text{E}$）切片压缩为 `.nc` 后再下载至本地 `data/`。
4. **及时释放算力**：数据下载校验无误后，立即执行 `colab stop -s <session>` 释放远端虚拟机，避免空转消耗计算单元。
