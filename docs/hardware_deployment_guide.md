# WeatherNext 在 NVIDIA GPU 与 Cloud TPU 上的部署与调优指南

本文档汇总 `wn_runtime` 在 **NVIDIA GPU（A100-40GB / H100 / T4）** 与 **Google Cloud TPU（v6e-1 / v5e-1）** 上部署 $0.25^\circ$ `WeatherNext 2` 与 `WeatherNext Cyclones` 的核心工程细节与实测踩坑经验。

---

## 一、 模型权重、分辨率与输入输出契约

1. **上游公开存储桶**：匿名直读 `gs://dm_graphcast/weathernext2/`（`params/` 存放 `.npz` 检查点，`dataset/` 存放 HRES 格式标准坐标模板 `.nc`）。
2. **模型变体注册表（`wn_runtime.constants.MODEL_SPECS`）**：
   - `wnc`：`WeatherNextCyclones_<2024_model1..4.npz`（$0.25^\circ$，单文件 `701.3 MB`，训练严格截止 2023 年底，4 套独立网络权重）；
   - `wnc25`：`WeatherNextCyclones_<2025_model1..4.npz`（$0.25^\circ$，训练截止 2024 年底）；
   - `wn2`：`WeatherNext2_<2025_model1..4.npz`（$0.25^\circ$，经 ECMWF HRES 初值微调，**额外要求输入并原生输出 `100m_u/v_component_of_wind`**）；
   - `wnc_mini`：`WeatherNextCyclones_Mini_<2024.npz`（$1.0^\circ$，单文件 `216.4 MB`，适合单卡 T4 或快速开发验证）。
3. **ARCO-ERA5 张量对齐红线（已内置于 `wn_runtime.io_era5`）**：
   - `ARCO-ERA5` 原始 `latitude` 为降序（`90 -> -90`），输入模型前必须重排为**升序 `-90 -> 90` (`float32`)**，`lon` 为 `0 -> 359.75` (`float32`)，`level` 为升序 `int32`（13 层：`50..1000 hPa`）；
   - 一维 `time` 坐标须为从 `0h` 起算的 `timedelta64[ns]`（前两帧对应 `-6h` 与 `0h` 输入），绝对日历时间置于二维坐标 `datetime(batch, time)`；
   - 陆地格点的 `sea_surface_temperature` 保持原始 `NaN`（由模型内部 `nan_cleaning` 处理），静态 `geopotential_at_surface` 与 `land_sea_mask` 严格复用官方同分辨率样例模板；
   - **禁止流式随机 `seek` 云端 NetCDF**：必须先整包 `download_to_filename` 落盘再交由 `h5netcdf` 读取；拉取区域 ERA5 验证场时务必先 `.sel(latitude=..., longitude=...)` 再 `.load()`。

---

## 二、 NVIDIA GPU 部署调优（A100-40GB / H100）

### 1. 显存水位与混合精度策略
- 在 $0.25^\circ$ 分辨率下，GPU 端需将稀疏网格 Transformer 切换为 `attention_type = "triblockdiag_mha"`（`mask_block_size = 40,946`）。
- **为什么 40GB A100 必须开启 `Bfloat16Cast`**：纯 `float32` 下 XLA 静态 HLO 峰值需要 **`61.27 GiB`**，直接超出 `A100-40GB`。启用上游官方 `weathernext.utils.casting.Bfloat16Cast`（保持 `float32` 权重、归一化、残差连接与输出，仅将内部 GNN/Transformer 激活转为 `bfloat16`）后，静态 HLO 降至 `31.60 GiB`。
- **CUDA 分配器参数**：
  ```bash
  export TF_GPU_ALLOCATOR=cuda_malloc_async
  export XLA_PYTHON_CLIENT_MEM_FRACTION=0.88
  ```
  - 切勿设 `MEM_FRACTION=0.95`（会挤占 CUDA 驱动加载内存 CUBIN 的空间，报 `CUDA_ERROR_OUT_OF_MEMORY`）；
  - 切勿使用默认 `BFC` 分配器配 `PREALLOCATE=false`（会产生约 `17.2 GiB` 显存碎片）；
  - 切勿在 GPU 上启用 `edge_update_remat_block_size > 0`（上游 GPU 路径的 `gather_scatter_kwargs` 会触发 `TracerArrayConversionError`，`wn_runtime.backends` 已自动拦截）。
- **A100-SXM4-40GB 实测结果**（存档见 [bench_0p25_a100_result.json](benchmarks/bench_0p25_a100_result.json)）：峰值显存 **`21.50 GiB`**，首次 JIT 编译+首步 `262.38 s`，稳态单步 **`3.353 s/step`**。

### 2. Colab / 容器环境隔离
在预装特定 CUDA 插件（如 `jax_cuda13_plugin`）的容器或 Colab 实例中，切勿用 `pip install --system` 覆盖底层 `jaxlib`。`env/setup_nvidia_colab.sh` 采用 `uv venv --system-site-packages` 复用底层 CUDA `jax`，并单独以 `--no-deps` 固定 `xarray==2026.2.0`（满足 `xarray_jax@v0.1.1` 的 `arithmetic_compat='override'` 接口）与 `pandas<3`（兼容上游 `ibtracs_netcdf_to_csv.py`）。

---

## 三、 Google Cloud TPU 部署调优（`v6e-1` / `v5e-1`）

### 1. Splash Attention 稀疏掩膜追踪从 `>10 min` 降至 `~11 s`
上游默认配置 `mask_type="lazy"` 在构建 24 层 Mesh Transformer 的 Splash Attention 核时，会对 `41216×41216`（约 $1.27 \times 10^8$ 非零元）的 `scipy.sparse.csr_matrix` 执行约 15 万次二维切片，在单台 TPU VM 上仅 Python 追踪阶段即耗时超过 10 分钟。

`wn_runtime.backends.install_tpu_splash_mask_cache()` 做了两项数学完全等价的无损加速：
1. **`FastWeatherMeshMask`**：首次访问时用 `0.33 s` 将 CSR 矩阵一次性物化为共享的 `1.58 GiB` 连续 `np.bool_` 数组，后续所有二维切片退化为 $O(1)$ NumPy 视图；
2. **`_make_splash_mha` 跨层记忆化**：24 层完全同构的网格注意力共享同一份编译好的掩膜描述符（耗时 `~9.3 s`），总 XLA 追踪耗时压至 **`~11.1 s`**。

### 2. `TPU v6e-1` 分块尺寸选型（关键反直觉结论）
- 单芯 `TPU v6e-1`（`ct6e-standard-1t`）实测可用 HBM 为 `31.24 GiB`（略低于纯 FP32 所需的 `~33.3 GiB`），因此同样使用 `Bfloat16Cast`（`--precision bf16`）。
- **务必保留 `block_q=1024, block_kv=512, block_kv_compute=256`**（`wn-runtime` 默认值）：
  - 若盲目套用 `v5e-1` Mini Demo 中的 `256×256`，索引表体积达 `1.23 MB`，超出 `v6e` 单核 `1.00 MB` SMEM 上限；
  - 若设为 `512×256`，会触发 `676 KB > 629 KB` SMEM 告警与 VMEM 碎片溢出，单步延迟暴跌至 `~43 s/step`；
  - 使用 **`1024×512`（compute `256`）** 时，SMEM 占用仅 `149.3 KB`，单步稳态约 **`0.70 s/step`**，单成员 20 步（120 h，含 `direct_tracker`）稳定在 **`13.9–14.3 s`**，比 `A100-40GB` 快近 **5 倍**！
- *(注：若在仅 `15.75 GiB` 可用 HBM 的 `TPU v5e-1` 上运行，再通过 `--tpu-block-q 128 --tpu-block-kv 128` 下调分块。)*

### 3. 单芯 TPU HBM 与主机内存防溢出守则
- 设置 `export XLA_PYTHON_CLIENT_PREALLOCATE=false`；
- 单芯 TPU 推演时 `rollout.py` 自动采用 `pmap_devices=None`，每完成一步立即 `chunk.as_numpy()` 将 `419.5 MB` 全球单步输出迁回主机 RAM，避免 20 步输出驻留 HBM 触发 `RuntimeProgramAllocationFailure`；
- `jax.jit(run_forward.apply)` 将 `params` 作为显式参数而非闭包捕获，避免在 TPU HBM 中内联复制 `~2.36 GiB` HLO 常量，并在 `model1..4` 4 套检查点循环外仅编译一次。
