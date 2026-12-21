# 项目进展与工程经验备忘录（Progress & Memory）

> **用途说明**：本文档持续沉淀本项目在模型调用、云端算力调度、数据张量对齐及天气学物理诊断中已探明的事实与踩坑经验，供小组成员协作及后续实验会话直接复用，避免重复试错。  
> **最近更新**：2026-12-19（完成阶段 1–4 摩羯全量分析后，新增 2024 台风“山陀儿” Krathon `2024270N24128` 样本外压力测试：在 GCP `asia-northeast1-b` 独占 `TPU v6e-1` 上完成两组 32 成员 0.25° 推演与三维/引导气流/风电诊断，生成图 7、图 8 与 [docs/krathon_stress_test_report.md](krathon_stress_test_report.md)）

---

## 一、 当前进度与里程碑清单

- [x] **选题与双模型方案定型（方案 B）**：申报主题 B2 并融合 A2 球面涡度收支；以 **2024 年第 11 号超强台风“摩羯”（Yagi，IBTrACS 编号 `2024244N09137`）** 为主个例，`WeatherNext Cyclones` 承担全部起报与反事实干预实验，通用版 `WeatherNext 2` 承担锚点时刻（`2024-09-03T00Z`）同随机种子跨模型与 $100\text{ m}$ 风场对照。
- [x] **本地工程骨架、物理干预算子与解析校验**：建立两级数据分层目录、兼容 `conda`/`mamba` 的 [environment.yml](../environment.yml)、球面涡度/倾侧/切向风/双线性插值/四象限风圈/配对因果统计模块 [diagnostics.py](../src/weathernext_ri/diagnostics.py)，以及初值反事实干预模块 [perturbations.py](../src/weathernext_ri/perturbations.py)（7 项解析极限与守恒性单元测试全部通过）。
- [x] **阶段 1A：`WeatherNextCyclones_Mini`（$1.0^\circ$）全链路冒烟跑通**：在 Colab `T4` 上打通 `ARCO-ERA5` 初值切片 $\to$ 固定 FGN 种子配对推理（`ctrl` vs `dry20`）$\to$ 官方 `direct_tracker` 诊断头解码 $\to$ 南海窗口实时裁剪 $\to$ 涡度拉伸诊断与四宫格出图（见 [run_mini_smoke.py](../scripts/colab/run_mini_smoke.py)、[summarize_smoke_diagnostics.py](../scripts/local/summarize_smoke_diagnostics.py) 及 [wnc_mini_yagi_smoke_summary.png](../results/figures/wnc_mini_yagi_smoke_summary.png)）。
- [x] **阶段 1B：Colab `A100-40GB` 0.25° 端到端硬件基准测试与正式流式脚本升级**：通过 [benchmark_0p25_hardware.py](../scripts/colab/benchmark_0p25_hardware.py) 完成真实 0.25°“摩羯”全链路实测（结果见 [bench_0p25_a100_result.json](../results/tables/bench_0p25_a100_result.json)）：采用官方 `Bfloat16Cast` + `TF_GPU_ALLOCATOR=cuda_malloc_async` + `XLA_PYTHON_CLIENT_MEM_FRACTION=0.88`，峰值显存 `21.50 GB`，首次 XLA 编译 `262.38 s`，稳态单步 `3.353 s/step`（单成员 20 步约 `67.1 s`），南海裁剪压缩切片单组 32 成员约 `2.48 GiB`。正式脚本 [run_0p25_experiments.py](../scripts/colab/run_0p25_experiments.py) 已合入该显存配置并将 `jax.jit` 提至 `model1..4` 循环外复用编译缓存（单组 32 成员耗时约 `44 min`）。
- [x] **阶段 2 & 3：正式 $0.25^\circ$、$M=32$ 集合预报、水汽/风切变梯度反事实干预及跨模型截止年份消融**：已完成全部 8 组集合（`wnc_<2024` 三组起报 `0902T12Z`/`0903T00Z`/`0903T12Z` 控制组、`0903T00Z` 配对 `dry20`、`shear5` 与强切变梯度 `shear10`，同截止年份 `wnc_<2025` `0903T00Z` 控制组 `wnc25_ctrl`，以及 `wn2_<2025` `0903T00Z` 同种子跨模型对照，合计 `256` 成员、`5,120` 积分步）与南海 0.25° `ERA5` 基准切片（含原生 `100m` 风场），全部 8 份 `*_tracks.csv`、`ibtracs_yagi_2024.csv` 与 `manifest_0p25_sha256.json` 已落盘至本地 `results/tables/`。
- [x] **阶段 4A：全量三维动力诊断、统计检验与论文级出图**：通过 [extract_3d_diagnostics.py](../scripts/local/extract_3d_diagnostics.py)、[run_statistical_analysis.py](../scripts/local/run_statistical_analysis.py) 与 [plot_all_figures.py](../scripts/local/plot_all_figures.py) 完成全量 8 组集合 + ERA5 提取、四阶段统计/因果检验及 `fig1` 至 `fig6` 全部 6 套 PNG/PDF 图件制作，综合定量报告已整理至 [docs/stage4_analysis_report.md](stage4_analysis_report.md)。
- [x] **阶段 4A+：2024 台风“山陀儿”（Krathon, `2024270N24128`）样本外压力测试**：在 GCP `asia-northeast1-b` 独占 `TPU v6e-1` 上跑完 `2024-09-28 12Z` 与 `2024-09-30 00Z` 两组严格样本外 `WNC <2024`（`M=32`、`120 h`、`8–38°N, 108–138°E`），提取深层引导气流与 500 hPa 鞍型场诊断，输出 `fig7`/`fig8` 及 [docs/krathon_stress_test_report.md](krathon_stress_test_report.md)。
- [x] **阶段 4B（文献部分）：文献精读笔记补齐与核验（26 篇）**：已完成并审查修正 25 篇中英文核心文献/专著及 1 项 IEC 61400-1:2019 国际标准卡片（覆盖摩羯 RI 机理、山陀儿引导气流/冷尾流/SSR 口径、AI 气象大模型与物理审计、地球系统因果推断及近海风电交叉），汇总于 [docs/literature_notes/README.md](literature_notes/README.md) 与 [docs/literature_notes/00_INDEX.md](literature_notes/00_INDEX.md)。
- [ ] **阶段 4C：综述正文整合与最终课程报告/汇报 PPT 排版定稿**。

---

## 二、 模型架构、权重版本与防数据泄露准则

1. **官方代码库、最新论文与匿名存储桶结构**
   - 源码仓库：`https://github.com/google-deepmind/weathernext`（核心模块：`weathernext/weathernext2/fgn.py`、`weathernext/utils/rollout.py`、`weathernext/cyclones/direct_tracker.py`；官方演示笔记：`docs/weathernext2/wn2_demo.ipynb`）。
   - 核心文献：`WeatherNext Cyclones` 正式论文 *Operational tropical cyclone forecasting with AI*（*Nature*, 2026, `doi:10.1038/s41586-026-10953-2`）；FGN 架构报告 `arXiv:2506.10772`。
   - 匿名公开 GCS 桶：`gs://dm_graphcast/weathernext2/`，包含 `params/`（预训练 `.npz` 权重）与 `dataset/`（官方 HRES 格式标准样例 `.nc`）。
2. **训练截止年份、微调数据源与样本外红线（Out-of-Sample Split）**
   - 命名中的 `<YYYY` 表示**训练数据严格截止于 `YYYY - 1` 年底**。
   - 针对 **2024 年 9 月台风“摩羯”**：
     - `WeatherNextCyclones_Mini_<2024.npz`（`216.4 MB`）与正式版 `WeatherNextCyclones_<2024_model1..4.npz`（4 个独立网络权重，单文件 `701.3 MB`）基于 ERA5 + IBTrACS 训练至 2023 年底（对应 *Nature* 2026 论文复现 2024 年结果的样本外权重），与 `ARCO-ERA5` 初值分布完全匹配且严格样本外，正式主力实验必须使用 `<2024` 版本。
     - 通用版 `WeatherNext 2` 在官方桶中仅公开了 `WeatherNext2_<2025_model1..4.npz`（训练涵盖 2024 年，且官方 `README` 指明该版本针对业务 ECMWF HRES 初值做过微调）。在执行方案 B 跨模型与 `100m` 风场对比时，报告中须如实写明这两项混杂差异（训练年份 `<2025` 及 HRES 初值微调）；若算力充裕可补跑一组 `WeatherNextCyclones_<2025` 以分离年份切分效应。
3. **双模型输入输出精确差异（经阶段 1B 源码与实测核正）**
   - **输入端差异（关键修正）**：
     - `WeatherNext Cyclones`（含 `Mini`）输入需要间隔 $6\text{ h}$ 的两帧 **11 个动态大气/地面变量**（13 层等压面 `T, Z, u, v, w, q` + 地面 `t2m, mslp, u10, v10, sst`）+ 静态地形与海陆掩膜 + 日历派生强迫；**推理初值不需要输入 IBTrACS 路径点，也不输入 `100m` 风**。
     - `WeatherNext 2` 通用版在 `config.task.input_variables` 中**额外要求输入 `100m_u_component_of_wind` 与 `100m_v_component_of_wind`**（共 13 个动态 ERA5 变量；已实测 `ARCO-ERA5` 完整包含这两个变量，全球 0.25° 两帧拉取耗时 `17.2–21.3 s`）。
   - **输出端差异（关键修正）**：
     - 经实测比对两套 Fiddle 配置并核对官方 `README`：**`WeatherNext 2` 与 `WeatherNext Cyclones` 均包含完全相同的 17 个离散分箱台风诊断通道**（`set(wnc_targets) - set(wn2_targets) == []`），两者采用相同的台风追踪预测算法，仅因独立训练运行而权重不同。
     - 两者的输出变量差异仅在于：`WeatherNext 2` 独有原生 `100m_u_component_of_wind` 与 `100m_v_component_of_wind`，而 `WeatherNext Cyclones`（含 `Mini`）不含原生 `100m` 风。
   - **32 成员深度集合与随机噪声配对机制**：0.25° 正式版由 `model1..4` 共 4 套独立网络权重组成（单文件 `701.3 MB`，载入设备显存实测占用 `0.685 GiB`）。正式实验为每套权重分配 8 个独立种子（`member_idx = 0..31`，`jax.random.fold_in(PRNGKey(20240911), member_idx)`），保证控制组、两组初值干预组及跨模型对照逐成员严格一一对应。
   - **`xarray_jax` 并行封装注意事项**：多样本设备映射必须使用 `xarray_jax.pmap(run_forward_jitted, dim="sample")`，不能直接套用裸 `jax.pmap`。

---

## 三、 数据接口与张量规范踩坑备忘

1. **`ARCO-ERA5` 坐标方向与类型必须重排**
   - 数据源：`gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`（Colab 内匿名直读；注意该表时间轴预分配至 `2050` 年，未来部分为 `NaN`，`2024-09` 时段实测完整无缺失）。
   - **纬度方向相反**：`ARCO-ERA5` 原始 `latitude` 为降序（`90.0 -> -90.0`），而 `weathernext` 要求 `lat` 严格为**升序**（`-90.0 -> 90.0`，`float32`），`lon` 为 `0.0 -> 359.75`（`float32`），`level` 为升序 `int32`（`[50, 100, ..., 1000]`）。
   - **时间坐标约定**：Dataset 的一维 `time` 坐标须为从 `0h` 起算的 `timedelta64[ns]`（其中索引 `0, 1` 对应起报前 `-6h` 与起报 `0h` 两帧输入），绝对日历时间存于二维坐标 `datetime(batch, time)`，交由 `data_utils.extract_inputs_targets_forcings` 自动生成 `year/day_progress_sin/cos`。
2. **静态场与陆地海温 `NaN` 处理**
   - 静态变量 `geopotential_at_surface` 与 `land_sea_mask` 直接拷贝官方同分辨率样例文件（`source-hres_forecast_init-..._steps-01.nc`），保证海陆边界与模型归一化统计严格一致。
   - 经实测核对，官方样例中陆地格点的 `sea_surface_temperature` 保留 `NaN`（由模型内部 `nan_cleaning` 自动处理），直接保留 `ERA5` 原始海温掩膜即可。
3. **GCS 与 IBTrACS 读取加速经验**
   - **禁止流式随机寻址 `.nc`**：不要将 `bucket.blob(...).open("rb")` 直接传给 `xarray.load_dataset`（底层 `h5netcdf` 的高频小块 `seek` 会在云端触发数十秒静默超时），应先用 `blob.download_to_filename("/tmp/...")` 整包落盘（几秒即完）再读取。
   - **轻量拉取 IBTrACS**：使用 NOAA NCEI 的 `IBTrACS.last3years.v04r01.nc`（仅约 `12 MB`，含完整 2024 年“摩羯”记录），替代 `400+ MB` 的全历史 `ALL` 文件；注意 `ibtracs_netcdf_to_csv` 导出的列名为全拼 `maximum_sustained_wind_speed_knots` 与 `minimum_sea_level_pressure_hpa`（非缩写 `max_`/`min_`）。
   - **验证场切片顺序**：从 `ARCO-ERA5` 拉取多时次验证场时，先 `.sel(latitude=slice(35, 5), longitude=slice(105, 135))` 再 `.load()`，避免拉取全球分块浪费数分钟 I/O。

---

## 四、 Colab 远端环境与 CLI 操作守则

1. **隔离虚拟环境装包（严禁直接 `--system` 覆盖系统科学计算栈）**
   - 直接在系统 Python 运行 `uv pip install --system` 安装 `weathernext` 依赖会升级 `jaxlib` 至不兼容版本，破坏 Colab 预装的 `jax_cuda13_plugin`（报 `PJRT_Client_Create: memory_fraction_policy` 错误）甚至导致 Jupyter 内核失联。
   - **已验证稳健方案**：
     ```bash
     uv venv --system-site-packages /content/venv
     uv pip install --python /content/venv/bin/python chex dinosaur-dycore dm-haiku dm-tree fiddle h5netcdf jraph pyproj rtree trimesh xarray_tensorstore zarr netCDF4 git+https://github.com/google-deepmind/xarray_jax.git@v0.1.1
     uv pip uninstall --python /content/venv/bin/python jax jaxlib numpy pandas scipy
     uv pip install --python /content/venv/bin/python --no-deps xarray==2026.2.0 -e /content/weathernext_repo
     ```
     *(注：`xarray_jax@v0.1.1` 依赖 `xarray==2026.2.0` 的 `arithmetic_compat='override'` 选项，故需单独保留该纯 Python 包而不动底层的 CUDA `jax` 与 `numpy`。)*
2. **`colab exec` 稳定性保障**
   - **防 30s 静默超时**：调用 `colab exec` 时显式加 `--timeout 600`；同时在外部脚本中通过 `subprocess.Popen(..., stdout=subprocess.PIPE)` 启动 `/content/venv/bin/python -u` 子进程并配 `10 s` 守护心跳线程转发打印（Jupyter 内核中不经 `PIPE` 转发的子进程原生输出不会进入 WebSocket `iopub`）。
   - **首次握手竞态重试**：跨区实例刚就绪或空闲后首次连接偶发触发 `colab_cli/runtime.py` 中的 `Connection was lost` 竞态并挂起本地进程，取消该次本地命令立即重发一次即可恢复。
3. **正式 $0.25^\circ$ 算力、主机内存与配额注意事项（经阶段 1B 实测补充）**
   - **主机内存（Host RAM）防溢出结构**：0.25° 全球单成员单步输出（101 个二维层片）约 `419.5 MB`，单份 20 步 `eval_targets` 模板约 `8.39 GB`（若朴素缓存 32 成员完整全球轨迹将达 `268 GB`）。正式脚本 [run_0p25_experiments.py](../scripts/colab/run_0p25_experiments.py) 已实现：① 多组实验共享同一份只读 `NaN` 目标模板（省去 `eval_targets * np.nan` 额外拷贝）；② 参数通过 `jax.device_put` 移入设备后立即释放主机副本；③ 按 `model1..4` 分片、逐成员滚动完成后即时执行 `direct_tracker` 并裁剪南海窗口（`5°–35°N, 105°–135°E`，体积缩减 `98.6%`），将全程主机内存压制在 `~12 GB` 以内，同时支持按 `part_model{1..4}.nc` 断点续跑。
   - **GPU（`A100-40GB`）专属显存与混合精度配置（经阶段 1B 实测验证）**：
     - 0.25° 纯 `float32` 在 GPU `triblockdiag_mha`（`mask_block_size = 40,946`）下静态 HLO 需要 `61.27 GiB`，超出 `A100-40GB`；若设 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95` 会抢占外部 CUDA 驱动空间报 `Failed to load in-memory CUBIN: CUDA_ERROR_OUT_OF_MEMORY`；若设 `PREALLOCATE=false` 配默认 `BFC` 分配器会产生 `17.23 GiB` 碎片溢出。
     - **已验证通过方案**（已内置于 [benchmark_0p25_hardware.py](../scripts/colab/benchmark_0p25_hardware.py) 与 [run_0p25_experiments.py](../scripts/colab/run_0p25_experiments.py)）：启用官方 `weathernext.utils.casting.Bfloat16Cast`（保持 `float32` 权重、归一化/残差封装与输出，内部 GNN/Transformer 激活采用 `bfloat16`；报告中须注明混合精度推理配置）+ `TF_GPU_ALLOCATOR=cuda_malloc_async` + `XLA_PYTHON_CLIENT_MEM_FRACTION=0.88`，实测峰值显存降至 `21.50 GB`（HLO `31.60 GiB`），稳态 `3.353 s/step`。同时严禁在未改造 `gather_scatter_kwargs` 时启用 `edge_update_remat_block_size`（会触发 `TracerArrayConversionError`）。
   - **TPU 专属显存与环境配置（来自官方 `wn2_demo.ipynb` 第 3、12 节及 `v5e1`/`v6e-1` 实测）**：
     - 未覆盖分块参数时，0.25° 纯 `float32` 单步 XLA HLO 临时张量需要 `32.73–33.32 GiB`，超出 `TPU v5e1`（`15.75 GiB` 可用 HBM）及单芯 `TPU v6e-1`（实测可用 HBM `31.24 GiB`，同样需开启 `Bfloat16Cast` 混合精度）；
     - 在 TPU 后端须同时配置：① 安装 `gcsfs`、`h5py` 并升级最新版 `jax[tpu]`；② 将 `transformer_kwargs` 中的 `block_q/kv` 等分块参数覆盖为 `128`（`v5e1`）或 `256`（`v6e-1`）；③ 在 GCP 原生 Cloud TPU VM（通过 `gcloud compute tpus tpu-vm create --accelerator-type=v6e-1 --version=v2-alpha-tpuv6e` 创建，备选脚本见 `scripts/gcp/`）上，上游默认 `mask_type="lazy"` 会对 `1.27e8` 非零元 CSR 稀疏矩阵逐块切片约 15 万次（耗时 `>10 min`），预物化共享 `1.58 GiB` 稠密 `bool` 掩膜并跨 24 层缓存 `_make_splash_mha` 可将追踪耗时压缩至 `11.1 s`。
   - **加速器规格参数与错峰申请建议**：
     - **严禁对 `H100` 与 `G4` 加 `--high-mem`**：Colab 服务端中 `H100` 与 `G4` 仅提供单一默认高内存机型，不支持 `shape=hm` 参数；当前 `colab-cli 0.8.0` 的 `HIGH_MEM_ONLY_ACCELERATORS` 仅排除了 `{L4, V5E1, V6E1}`，若对 `H100` 或 `G4` 附加 `--high-mem`，服务端会因非法参数 `shape=hm` 返回 HTTP `400`（并被 CLI 误报为无权限）。不加 `--high-mem` 直接请求 `--gpu H100` 或 `--gpu G4` 均可正常通过 `GET /tun/m/assign` 权限校验。
     - **错峰与残留会话检查**：当前美欧白天高峰期 `H100`、`G4`、`A100`（含 `--high-mem`）、`L4`、`TPU v6e1` 临时返回 `503 Service Unavailable`（资源满载，不扣费）。注意 TPU 实例偶发在客户端超时取消后于后台完成异步分配（显示为 `[?]` 孤儿会话），取消请求后务必运行 `colab sessions` 复核并及时清理。建议错峰优先申请 `--gpu H100`、`--gpu G4`、`--gpu A100` 或 `--tpu v6e1` 执行正式批次。
   - 推演完毕确认分片合并与回传无误后，**立即执行 `colab stop -s <session>`**。

---

## 五、 Mini 探路实验核心发现与正式实验修正准则

基于 `2024-09-03T00Z` 起报、$M=4$、96 小时 `ctrl` 与 `dry20`（$850\text{–}500\text{ hPa}$ 高斯窗比湿 $-20\%$）实测结果（详表见 `results/tables/`）：

1. **已验证的物理规律**
   - **RI 捕捉与跨层差异**：`ctrl` 组 4 成员中有 3 个越过 $\Delta V_{\max, 24\text{h}} \ge 30\text{ kt}$ 标准阈值（达 `+41` 至 `+52 kt`）。在 `+54 h` 海上高点，底层 $1.0^\circ$ 网格最低气压（`973.0 hPa`）与同分辨率 `ERA5`（`973.7 hPa`）一致，而诊断头恢复至 `947.4 hPa`（均风 `50.0 m/s`），但受 $1.0^\circ$ 分辨率上限约束，仍低于 IBTrACS 峰值（`907 hPa`、`74.6 m/s`）。
   - **环境切变—涡管拉伸同相性**：模型准确复现了 `+24 h` 至 `+36..60 h` 环境垂直风切变由 `7.5 m/s` 骤降至 `1.7–3.1 m/s` 的过程，伴随内核 $850\text{ hPa}$ 涡管拉伸项由 `1.30` 放大至 `5.20`（$\times 10^{-9}\text{ s}^{-2}$）。
   - **三维动力主干对水汽削减响应一致**：在登陆前开阔海面阶段（`+6..+66 h`）的全部 11 个时次中，`dry20` 内核 $850\text{ hPa}$ 相对涡度 $\zeta_{850}$ 均低于 `ctrl`，`+6 h` 初始涡管拉伸减半（`0.82` vs `1.83` $\times 10^{-9}\text{ s}^{-2}$）。
2. **正式 $0.25^\circ$ 实验必须落实的三项设计修正**
   - **准则一（锁定登陆前开阔洋面因果评估窗 `+6 h` 至 `+54 h`）**：Mini 实验揭示，`ctrl` 前期更强的涡旋产生了更明显的西北向 $\beta$ 漂移（路径偏北 `0.3°–0.8°`），于 `+66 h` 后率先擦过粤西/雷州陆地摩擦减弱；而前期较弱的 `dry20` 偏南留在海面继续发展，造成后期强度反超。正式因果检验必须截断在登陆前开阔海面阶段，并将该“强度—$\beta$ 漂移—登陆时机”耦合机制作为报告中的专门物理讨论小节。
   - **准则二（扩充集合数至 $M=32$）**：消除离散分箱诊断头（`*_disc`）在 $M=4$ 小样本下因单成员跨分箱跳变带来的均值抖动。
   - **准则三（底层连续流场与末端诊断头双轨同报）**：所有干预实验均同时汇报底层网格 $\zeta_{850}$ / 涡管拉伸项与末端诊断头 $V_{\max}/P_{\min}/\text{RMW}$，相互校验物理一致性。

---

## 六、 `Exp-Shear` 干预算子物理构造与 0.25° ERA5 实测核验

1. **避免反向抵消南海背景东/东北风切变**
   - 实测 2024-09-02T18Z 与 2024-09-03T00Z 两帧 0.25° `ARCO-ERA5` 场中，“摩羯”外围 `200–800 km` 环区的 `200–850 hPa` 环境垂直风切变矢量分别为 `(-2.012, -4.340) m/s`（模长 `4.784 m/s`）与 `(-3.528, -4.484) m/s`（模长 `5.706 m/s`），均为显著**偏东北风切变**。
   - 若简单叠加 `+5 m/s` 西风切变，将抵消纬向东风切变分量（使切变模长仅微增约 `+0.5 m/s`）。[perturbations.py](../src/weathernext_ri/perturbations.py) 严格沿每帧瞬时环区背景切变单位矢量 $\hat{\mathbf{e}}_s = \mathbf{S}_0 / \|\mathbf{S}_0\|$ 同向叠加，实测干预后两帧切变模长精确增至 `9.784 m/s` 与 `10.706 m/s`（$\Delta\text{VWS} = +5.000\text{ m/s}$）。
2. **零引导气流偏移与平顶紧支集窗口**
   - 垂直权重廓线 $\alpha(p)$ 在 `[200, 850] hPa` 取反对称线性分布 `(525 - p) / 650`，并在 `[50, 200]` 与 `[850, 1000] hPa` 对称线性衰减至 `0`，使 `200–850 hPa` 深层引导层与 `50–1000 hPa` 整层的离散梯形气压积分均精确为 `0`，且不改动 `1000 hPa` 及地面 `10 m` 初始风速。
   - 水平采用半幅半径 `1200 km`、平顶半径 `800 km`（外缘 `1600 km` 归零）的升余弦窗，使内核与整个 `200–800 km` 切变诊断环区内水平窗口梯度恒为 `0`，850 hPa 内核附加涡度与散度绝对值均小于 `5e-7 s^-1`。

---

## 七、 阶段 4 全量 0.25° 诊断工程经验与关键科学发现备忘

1. **云端 20 GB 压缩 NetCDF 高速流式读取经验**
   - 直接在 Google Drive FUSE 上逐成员切片 `isel(member=mi)` 会触发 `h5netcdf` 对跨成员 `zlib` 分块重复解压 32 次，单组 2.5 GB 文件耗时约 `228 s`；先整文件顺序拷贝至 `/content/tmp_nc` 并按变量一次性读入所需等压面（单组峰值内存约 `850 MB`）后，单组耗时降至 `77–113 s`（其中核计算仅 `17 s`），全部 8 组提取总耗时 `12.6 min`。
   - 登陆后期（`+96..+120 h`）部分成员西移越过 `105°E` 裁剪域进入中南半岛/云南内陆，[extract_3d_diagnostics.py](../scripts/local/extract_3d_diagnostics.py) 已对越界时次自动保留追踪器字段并将三维网格诊断置 `NaN`。
2. **阶段 1–4 实测探明的四项关键物理与模型机制（详数见 [docs/stage4_analysis_report.md](stage4_analysis_report.md)）**
   - **诊断头与底层三维涡旋背离（`WN2` vs `WNC`）**：峰值窗口（`+48..+66 h`）内 `WN2 <2025` 诊断头 $V_{\max}$ 比同截止年份 `WNC <2025` 高 `+7.00 kt`（$p=0.008$），但底层网格 MSLP 反而偏浅 `+2.92 hPa`（$p=0.012$）、眼墙峰值涡度 `Peak ζ850` 偏弱 `-2.41 × 10^-4 s^-1`（$p=0.00018$）。
   - **成熟台风 `850 hPa` 涡度结构与一波偶极拉伸**：强/弱增强组均再现了天气尺度 VWS 骤降，分岔由内核紧凑度（`RMW` `17.5–19.3` vs `35.7–39.3 km`）、垂直对齐（`Tilt` `5.75` vs `9.79 km`）与眼墙峰值涡度 `Peak ζ850`（连续 9 个时次 $p \le 0.004$）主导；`850 hPa` 涡管拉伸在 `r <= 200 km` 呈方位角一波偶极结构（`ERA5` 南/西南正、北/西北负；`WNC` 强增强组西南/西侧正、东/东北侧负），盘面平均存在正负抵消。
   - **局地风切变脉冲的 12 h 快速动力松弛与路径南移耦合**：`Exp-Shear5`/`Exp-Shear10` 注入的环区切变异常半衰期约 `6 h`、至 `+12 h` 即衰减至 `2%–4%`，但在底层 $\bar{\zeta}_{850}$ 上仍使 `32/32` 成员呈接近 2 倍（实测 `1.98`）单调减弱（`-0.08` vs `-0.15 × 10^-4 s^-1`）；三组削弱干预在 `+54 h` 后均按幅值单调偏南（`+90 h` 为 `-0.28°` / `-0.59°` / `-0.71°`），推迟登陆摩擦并在 `+78..+108 h` 触发单调强度反超。
   - **通用版 `WN2` 的 `R50`/`R64` 通道塌缩**：在逼近海南文昌时（`09-06 06Z`），`WN2` 的 `R50_NE` 均值仅 `39.0 km`（4 套权重槽一致塌缩），远低于 `WNC <2024`（`163.7 km`）与 IBTrACS（`222.2 km`），故近海风电暴风圈预警必须以台风专用版 `WNC` 为主并结合 `WN2` 原生 `100 m` 风场。

---

## 八、 GCP `TPU v6e-1` 正式量产调优与“山陀儿”压力测试经验备忘

1. **`TPU v6e-1` 正式 0.25° 推演关键配置（实测 `13.9–14.3 s / 成员`，约 `0.7 s/step`）**
   - **保留官方原生分块 `block_q=1024, block_kv=512, block_kv_compute=256`**：切勿将 `wn2_demo.ipynb` 中针对 `v5e-1` Mini 的 `block_size=128/256` 套用到 `0.25° v6e-1`——实测 `256×256` 会因 `[6, 161, 161]` 索引表达 `1.23 MB` 超出 `1.00 MB` SMEM；`512×256` 触发 `676 KB > 629 KB` SMEM 告警与 VMEM 碎片化，单步暴跌至 `~43 s/step`；改回官方原生 `1024×512`（compute `256`）后 SMEM 仅 `149.3 KB`，单成员 20 步（含 `direct_tracker`）稳定在 **`13.9–14.3 s`**，比 Colab `A100` 快近 5 倍（两组 32 成员总耗时仅 `32m 46s`）。
   - **显存与依赖必选项**：① `setup_tpu_env.sh` 须固定 `pandas<3`（`pandas 3.1.2` 移除了上游 `ibtracs_netcdf_to_csv.py` 所用的 `to_numeric(..., errors="ignore")`）；② 单芯 TPU 须使用 `pmap_devices=None`、每步立即 `chunk.as_numpy()` 回写主机内存并设 `XLA_PYTHON_CLIENT_PREALLOCATE=false`，防止 `targets_template` 与 20 步输出滞留 HBM 触发 `RuntimeProgramAllocationFailure`；③ 保留 `_FastWeatherMeshMask` + `_cached_make_splash_mha`（掩膜预物化 `0.33 s` + 核构建 `9.30 s`）。
   - **配额通道**：`asia-northeast1-b` 支持 On-Demand 独占 `v6e-1`，而 `us-east1-d` / `us-central1-b` 默认仅开放 `--spot`。
2. **双台风对照（摩羯 vs 山陀儿）核心结论（详数见 [docs/krathon_stress_test_report.md](krathon_stress_test_report.md)）**
   - **空间几何成功与时效系统性失准并存**：`WNC <2024` 提前 4–5 天即捕获山陀儿罕见 90° 急转向登陆台湾西岸（`09-28 12Z` 命中率 `26/32 = 81.2%`；`09-30 00Z` 达 `32/32 = 100%`，高雄最近距离中位数 `33.4 km`），但滞留期高估深层引导气流（`3.99–4.47` vs ERA5 `3.33 m/s`）使移速偏快 1.7–2.1 倍，导致登陆中位时间提前 **`-36.0 h` / `-24.0 h`**，路径误差较摩羯放大 2–3 倍（`+48..+120 h` 达 `140.8–640.5 km`）且出现严重欠离散（`SSR = 0.377–0.450`）。
   - **“以错得对”的衰减混杂**：开阔洋面滞留期（`09-30 18Z..10-02 00Z`，实况陆地占比 `≤1.1%`）IBTrACS 减弱 `-35 kt`，而 `WNC 09-30` 仅降 `-7.7 kt`；模型后期大幅衰减与提前 24–36 h 撞击台湾陆地（`center_on_land` 峰值 `43.8%–46.9%`）的地形摩擦高度同步。
