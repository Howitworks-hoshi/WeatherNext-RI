# 一级气象网格数据目录说明（`data/`）

本目录用于存放从 Colab GPU 及 GCP Cloud TPU v6e-1 云端推理裁剪传回的 NetCDF（`.nc`）切片、ARCO-ERA5 局部参照场以及 CMA/IBTrACS 最佳路径文件。

> **注意**：`.gitignore` 已屏蔽 `data/` 下除本说明文件以外的所有数据文件，请勿使用 `git add -f` 强行提交大体积网格数据。

---

## 一、 文件命名约定

### 1. 主线个例：2024 台风“摩羯”（Yagi, 2411，置于 `data/` 根目录）

- `era5_yagi_20240902_20240908_scs0p25.nc`：南海及邻近区域（$5^\circ\text{–}35^\circ\text{N},\ 105^\circ\text{–}135^\circ\text{E}$）ERA5 再分析基准场（13 层等压面 + 地面变量 + 原生 100 m 风）
- `ibtracs_yagi_2024.csv`：台风“摩羯”最佳路径观测记录（同步保留轻量副本于 `examples/01_typhoon_yagi_2024/results/tables/`）
- `wnc_ctrl_init20240903T00Z_ens32_scs.nc`：`WeatherNext Cyclones`（`<2024`）控制组集合裁剪切片（含 13 层三维场 + 17 项台风极值/风圈诊断量；其余起报时刻按时间戳命名）
- `wnc_dry20_init20240903T00Z_ens32_scs.nc`：`WeatherNext Cyclones` 中低层比湿下调 $20\%$ 反事实干预集合切片
- `wnc_shear5_init20240903T00Z_ens32_scs.nc`：`WeatherNext Cyclones` 环境垂直风切变增强 $5\text{ m/s}$ 反事实干预集合切片
- `wnc_shear10_init20240903T00Z_ens32_scs.nc`：`WeatherNext Cyclones` 环境垂直风切变增强 $10\text{ m/s}$（强切变阈值对照）反事实干预集合切片
- `wnc25_ctrl_init20240903T00Z_ens32_scs.nc`：`WeatherNextCyclones_<2025` 同截止年份样本内对照集合切片（用于剥离 `<2024` 与 `<2025` 训练年份效应）
- `wn2_ctrl_init20240903T00Z_ens32_scs.nc`：`WeatherNext 2` 通用版同随机种子基准对照集合切片（含原生 $100\text{ m}$ 风场）

### 2. 样本外压力测试：2024 台风“山陀儿”（Krathon, 2418，置于 `data/krathon_2024/` 子目录）

- `era5_krathon_20240928_20241004_wnp0p25.nc`：西北太平洋/巴士海峡与台湾周边（$8^\circ\text{–}38^\circ\text{N},\ 108^\circ\text{–}138^\circ\text{E}$）ERA5 再分析基准场
- `ibtracs_krathon_2024.csv`：台风“山陀儿”（`2024270N24128`）最佳路径观测记录（同步保留轻量副本于 `examples/02_typhoon_krathon_2024/results/tables/`）
- `wnc_ctrl_init20240928T12Z_ens32_wnp.nc` / `wnc_ctrl_init20240930T00Z_ens32_wnp.nc`：严格样本外 `WeatherNextCyclones_<2024` 两组 $M=32$、$120\text{ h}$ 集合裁剪切片（`fgn_base_seed=20240928`，GCP `TPU v6e-1` 推演）

---

## 二、 数据共享与校验登记表

生成一级数据并上传至团队云盘后，在下方登记版本、体积与 `sha256sum` 校验值（由于单组 32 成员 $0.25^\circ$ 切片约 `2.5 GB`，超出 GitHub Releases 单文件 `2 GB` 上限，统一通过 Google Drive 文件夹共享）：

### 1. 台风“摩羯”（Yagi, 2024）主线数据集

- **Google Drive 共享目录**：[`WeatherNext_Yagi_0p25`](https://drive.google.com/drive/folders/1WNUjutZE2ROP5LAJXZSKGa04EGZ0K642)

| 文件名 | 起报时间 / 时间范围 | 模型与变量概述 | 体积 | SHA256 前 16 位 | 获取链接（云盘） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `era5_yagi_20240902_20240908_scs0p25.nc` | `2024-09-02 00Z` 至 `09-08 18Z`（6h 间隔） | ARCO-ERA5 南海 0.25° 基准场（13 层等压面 + 地面 + 原生 100m 风，共 13 变量） | `89.29 MB` | `cc3b571aff0da18c` | [Google Drive](https://drive.google.com/drive/folders/1WNUjutZE2ROP5LAJXZSKGa04EGZ0K642) |
| `ibtracs_yagi_2024.csv` | `2024-09-01` 至 `2024-09-09` | IBTrACS `v04r01` 台风“摩羯”（`2024244N09137`）南海最佳路径观测表 | `7.22 KB` | `3f6f6078021e5a60` | 同上（已入库 `examples/01_typhoon_yagi_2024/results/tables/`） |
| `wnc_ctrl_init20240902T12Z_ens32_scs.nc` | `2024-09-02T12Z`（`+6..+120h`） | `WeatherNextCyclones_<2024` 控制组（`M=32`，`seed=20240911`，`Bfloat16Cast`） | `2532.99 MB` | `e67e4ff9279b04c9` | [Google Drive](https://drive.google.com/drive/folders/1WNUjutZE2ROP5LAJXZSKGa04EGZ0K642) |
| `wnc_ctrl_init20240903T00Z_ens32_scs.nc` | `2024-09-03T00Z`（`+6..+120h`） | `WeatherNextCyclones_<2024` 主锚点控制组（`M=32`，含 13 层流场 + 17 项气旋诊断通道） | `2531.56 MB` | `d17e7d17f7ba7160` | [Google Drive](https://drive.google.com/drive/folders/1WNUjutZE2ROP5LAJXZSKGa04EGZ0K642) |
| `wnc_dry20_init20240903T00Z_ens32_scs.nc` | `2024-09-03T00Z`（`+6..+120h`） | `WeatherNextCyclones_<2024` 配对干预 `Exp-Dry`（850–500 hPa 高斯窗比湿 $-20\%$，`M=32`） | `2530.86 MB` | `360fe1d66f95388b` | [Google Drive](https://drive.google.com/drive/folders/1WNUjutZE2ROP5LAJXZSKGa04EGZ0K642) |
| `wnc_shear5_init20240903T00Z_ens32_scs.nc` | `2024-09-03T00Z`（`+6..+120h`） | `WeatherNextCyclones_<2024` 配对干预 `Exp-Shear`（200–850 hPa 同向环境风切变 $+5.0\text{ m/s}$，`M=32`） | `2531.43 MB` | `f0f58d1ad0d09bd4` | [Google Drive](https://drive.google.com/drive/folders/1WNUjutZE2ROP5LAJXZSKGa04EGZ0K642) |
| `wnc_shear10_init20240903T00Z_ens32_scs.nc` | `2024-09-03T00Z`（`+6..+120h`） | `WeatherNextCyclones_<2024` 强切变梯度对照（200–850 hPa 同向环境风切变 $+10.0\text{ m/s} \to 15.71\text{ m/s}$，`M=32`） | `2531.30 MB` | `2e5226f3f17ce78d` | [Google Drive](https://drive.google.com/drive/folders/1WNUjutZE2ROP5LAJXZSKGa04EGZ0K642) |
| `wnc_ctrl_init20240903T12Z_ens32_scs.nc` | `2024-09-03T12Z`（`+6..+120h`） | `WeatherNextCyclones_<2024` RI 启动初期控制组（`M=32`） | `2531.09 MB` | `ac3aaadc74482c38` | [Google Drive](https://drive.google.com/drive/folders/1WNUjutZE2ROP5LAJXZSKGa04EGZ0K642) |
| `wnc25_ctrl_init20240903T00Z_ens32_scs.nc` | `2024-09-03T00Z`（`+6..+120h`） | `WeatherNextCyclones_<2025` 同截止年份消融对照（`M=32`，用于定量剥离 `<2025` 年份切分效应与 `wn2` 微调配方效应） | `2530.71 MB` | `1ae000d8e96fa0fa` | [Google Drive](https://drive.google.com/drive/folders/1WNUjutZE2ROP5LAJXZSKGa04EGZ0K642) |
| `wn2_ctrl_init20240903T00Z_ens32_scs.nc` | `2024-09-03T00Z`（`+6..+120h`） | `WeatherNext2_<2025` 同种子跨模型对照（`M=32`，含原生 100m 风场；注：权重训练截止 `<2025` 且经 HRES 微调） | `2594.66 MB` | `98412a309b46842a` | [Google Drive](https://drive.google.com/drive/folders/1WNUjutZE2ROP5LAJXZSKGa04EGZ0K642) |
| `*_ens32_tracks.csv`（共 8 份） | 对应上述 8 组集合 | `direct_tracker` 解码路径、最大风速、最低气压及四象限 34/50/64 kt 风圈表 | `0.29–0.32 MB` / 份 | 见 [manifest_0p25_sha256.json](../examples/01_typhoon_yagi_2024/results/tables/manifest_0p25_sha256.json) | 同上（已入库 `examples/01_typhoon_yagi_2024/results/tables/`） |

### 2. 台风“山陀儿”（Krathon, 2024）样本外压力测试数据集

- **Google Drive 共享子目录**：[`WeatherNext_Yagi_0p25/krathon_2024`](https://drive.google.com/drive/folders/16KsaEzg7JWrVbAfqQsYHryNgBV9W8Bap)

| 文件名 | 起报时间 / 时间范围 | 模型与变量概述 | 体积 | SHA256 前 16 位 | 获取链接（云盘） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `era5_krathon_20240928_20241004_wnp0p25.nc` | `2024-09-28 00Z` 至 `10-04 18Z`（6h 间隔） | ARCO-ERA5 巴士海峡/台湾周边 0.25° 基准场（13 层等压面 + 地面 + 原生 100m 风） | `89.34 MB` | `0e1626a7d38bd8f8` | [Google Drive](https://drive.google.com/drive/folders/16KsaEzg7JWrVbAfqQsYHryNgBV9W8Bap) |
| `ibtracs_krathon_2024.csv` | `2024-09-26` 至 `2024-10-06` | IBTrACS `v04r01` 台风“山陀儿”（`2024270N24128`）最佳路径观测表 | `8.79 KB` | `9d6d3b7194a0ecb0` | 同上（已入库 `examples/02_typhoon_krathon_2024/results/tables/`） |
| `wnc_ctrl_init20240928T12Z_ens32_wnp.nc` | `2024-09-28T12Z`（`+6..+120h`） | `WeatherNextCyclones_<2024` 样本外控制组（`M=32`，`seed=20240928`，`Bfloat16Cast`，TPU v6e-1） | `2545.88 MB` | `582f4edc3f639bb4` | [Google Drive](https://drive.google.com/drive/folders/16KsaEzg7JWrVbAfqQsYHryNgBV9W8Bap) |
| `wnc_ctrl_init20240930T00Z_ens32_wnp.nc` | `2024-09-30T00Z`（`+6..+120h`） | `WeatherNextCyclones_<2024` 滞留转向前期控制组（`M=32`，`seed=20240928`，`Bfloat16Cast`，TPU v6e-1） | `2542.56 MB` | `03fd7c36d853bdd8` | [Google Drive](https://drive.google.com/drive/folders/16KsaEzg7JWrVbAfqQsYHryNgBV9W8Bap) |
| `*_ens32_tracks.csv`（共 2 份） | 对应上述 2 组集合 | `direct_tracker` 解码路径、最大风速、最低气压及四象限 34/50/64 kt 风圈表 | `0.57–0.69 MB` / 份 | 见 [manifest_krathon_0p25_sha256.json](../examples/02_typhoon_krathon_2024/results/tables/manifest_krathon_0p25_sha256.json) | 同上（已入库 `examples/02_typhoon_krathon_2024/results/tables/`） |
