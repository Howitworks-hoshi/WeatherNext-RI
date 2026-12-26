# WeatherNext Runtime (`wn-runtime`)

面向 Google DeepMind **WeatherNext 2** 与 **WeatherNext Cyclones**（基于函数生成网络 Functional Generative Networks, FGN）的 **NVIDIA GPU 与 Google Cloud TPU 部署、流式集合推演、硬件测速与微调工具箱**。

本仓库将 $0.25^\circ$ 全球气象大模型在单卡 **NVIDIA A100/H100** 与单芯 **Cloud TPU v6e-1** 上落地时的显存瓶颈、稀疏注意力编译优化、ARCO-ERA5 云端数据流、Spot 实例断点续跑以及选择性参数微调（CRPS / MSE）封装为统一的 `wn_runtime` Python 包与 `wn-runtime` CLI，并提供两个完整的 $M=32$ 成员超强台风动力学与反事实干预端到端案例（`examples/`）。

---

## 一、 核心工程特性与硬件实测指标

| 加速器平台 | 关键后端优化 (`wn_runtime.backends`) | $0.25^\circ$ 峰值显存 / HBM | 首次编译 + 首步 | 稳态单步耗时 | 单成员 120h (20步 + Tracker) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **NVIDIA A100-40GB** | `triblockdiag_mha` + 官方 `Bfloat16Cast` + `cuda_malloc_async` (`0.88`) | `21.50 GiB` / `40 GiB` | `262.4 s` | `3.35 s` | `~68 s` |
| **GCP Cloud TPU v6e-1** | `41216×41216` 稠密布尔掩膜 + 24 层 Splash 核缓存 (`1024×512×256`) + `Bfloat16Cast` | `<28 GiB` / `31.24 GiB` | `~21 s` (Tracing `~11 s`) | `~0.70 s` | **`~14.1 s`** (较 A100 快 ~4.8×) |
| **NVIDIA T4 (16GB)** | `WeatherNextCyclones_Mini` ($1.0^\circ$) 轻量冒烟模式 | `<8 GiB` / `15 GiB` | `~35 s` | `~0.45 s` | `~9 s` |

1. **跨后端零侵入加速补丁**
   - **NVIDIA GPU**：自动切换 `triblockdiag_mha` 并在显存 `< 65 GiB` 时开启官方 `Bfloat16Cast`（保持 `float32` 权重、归一化/残差与输出，仅在 GNN/Transformer 内部使用 `bfloat16`，规避纯 FP32 `61.27 GiB` 静态 HLO 溢出）。
   - **Cloud TPU**：内置 `FastWeatherMeshMask` 将 `41216×41216` CSR 稀疏掩膜一次性物化为共享稠密 `bool` 缓冲区，并跨 24 层 Transformer 记忆化 `_make_splash_mha`，将默认 `> 10 min`（约 15 万次 `scipy.sparse` 切片）的 XLA 追踪耗时压缩至 `~11 s`；保留 `v6e-1` 最优分块 `block_q=1024, block_kv=512, compute=256`（SMEM 仅 `149.3 KB`，避免小分块 SMEM/VMEM 溢出退化）。
2. **低内存流式集合推演 (`wn-runtime rollout`)**
   - `params` 作为显式追踪入参传入单次 `jax.jit`，跨 `model1..4` 四套独立检查点零重编译复用，消除 `~2.36 GiB` HLO 常量内联膨胀；
   - 多组配对干预实验共享单份只读 `NaN` 目标模板（每多跑一组实验节省 `~8.4 GB` 主机内存）；
   - 每步即时 `chunk.as_numpy()` 卸载设备显存，单成员积分完成后在内存中运行 `direct_tracker` 解码气旋路径/四象限风圈，随即按目标区域裁剪（如南海/西北太平洋 $30^\circ \times 30^\circ$ 子域，体积缩减 `98.6%`）并支持 `part{1..4}.nc` Spot 抢占断点续跑。
3. **FGN 概率微调骨架 (`wn-runtime finetune`)**
   - 支持按正则表达式分区冻结重型主干（如仅解冻 `mesh_to_grid` / `readout` / `cyclone` 输出头在单卡 32–40 GB 显存内微调，或配合 `jax.checkpoint` 梯度重计算与多芯片 `jax.pmap` 数据并行做全量微调）；
   - 内置球面 $\cos(\phi)$ 面积加权的无偏 **Fair CRPS（Energy Score，$K \ge 2$ 噪声样本）** 与加权 MSE 损失，导出权重直接兼容上游 `fgn.CheckPoint` `.npz` 格式。

---

## 二、 仓库目录结构

```text
WeatherNext/
├── README.md                              # 框架总览、快速上手与 CLI 指南
├── pyproject.toml                         # wn-runtime 包配置与命令行入口声明
├── environment.yml                        # 本地开发、测试与动力学后处理 Conda/Mamba 环境
├── env/
│   ├── setup_nvidia_colab.sh              # NVIDIA GPU (Colab A100/H100 / Linux CUDA) 环境一键引导
│   └── setup_gcp_tpu.sh                   # GCP Cloud TPU VM (v6e / v5e) 环境一键引导
├── src/wn_runtime/
│   ├── backends.py                        # GPU/TPU 精度策略、Triblock/Splash 注意力与稠密掩膜缓存
│   ├── io_era5.py                         # ARCO-ERA5 拉取、模板组装、IBTrACS 对接与 SHA256 校验同步
│   ├── rollout.py                         # 流式集合推演引擎（共享 JIT、实时裁剪、Tracker、断点续跑）
│   ├── benchmark.py                       # GPU/TPU 显存水位、编译耗时与分块尺寸子进程扫描探针
│   ├── finetune.py                        # Haiku + Optax 选择性参数冻结、Fair CRPS 损失与多卡 pmap 微调
│   ├── interventions.py                   # 可插拔初值物理扰动算子（高斯水汽缩放、质量中性环境风切变）
│   ├── diagnostics.py                     # 球面等压面涡度收支、风切变、涡旋倾侧与配对因果统计工具
│   └── cli.py                             # 统一 CLI 入口 (wn-runtime info | bench | rollout | finetune)
├── docs/
│   ├── hardware_deployment_guide.md       # NVIDIA GPU 与 Cloud TPU 显存调优、Splash 分块与踩坑手册
│   ├── finetuning_guide.md                # WeatherNext (FGN) 选择性参数微调与 CRPS 训练指南
│   ├── benchmarks/                        # 实测硬件基准 JSON 存档
│   └── literature_notes/                  # 气象大模型、FGN/GenCast 与热带气旋动力学文献笔记
├── examples/
│   ├── 01_typhoon_yagi_2024/              # 案例 1：2024 超强台风“摩羯”快速增强分岔与初值反事实干预 (NVIDIA GPU)
│   └── 02_typhoon_krathon_2024/           # 案例 2：2024 超强台风“山陀儿”弱引导鞍型场急转向压力测试 (Cloud TPU v6e)
├── data/
│   └── README.md                          # 一级裁剪三维网格 (.nc) 存放规范与云端校验清单
└── tests/                                 # 后端补丁、微调损失/分区、干预算子与球面诊断单元测试
```

---

## 三、 快速安装与环境配置

### 1. NVIDIA GPU（Colab A100 / H100 / T4 或 Linux CUDA 主机）

```bash
bash env/setup_nvidia_colab.sh
export PATH="/content/venv/bin:$PATH"
export TF_GPU_ALLOCATOR=cuda_malloc_async
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.88
wn-runtime info
```

### 2. Google Cloud TPU VM（`v6e-1` / `v5e-1`）

```bash
bash env/setup_gcp_tpu.sh
export PATH="$HOME/wn_work/venv/bin:$PATH"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
wn-runtime info
```

### 3. 本地开发、动力学后处理与测试环境（无需 GPU/TPU）

```bash
mamba env create -f environment.yml   # 或 conda env create -f environment.yml
mamba activate wn-runtime
pytest
```

---

## 四、 `wn-runtime` 核心命令行用法

### 1. 硬件显存水位与吞吐测速 (`bench`)

```bash
# NVIDIA GPU 0.25° 基准测速
wn-runtime bench --model wnc --bench-steps 3 --precision bf16 --out-json bench_gpu.json

# Cloud TPU v6e-1 Splash Attention 分块尺寸隔离子进程扫描
wn-runtime bench --model wnc --tpu-sweep-blocks 1024,512,256 --out-json bench_tpu_v6e.json
```

### 2. 流式集合推演与配对反事实实验 (`rollout`)

```bash
# 基于 YAML 配置运行 32 成员控制组 + 初值水汽/切变干预（支持 Spot 中断自动续跑）
wn-runtime rollout \
  --config examples/01_typhoon_yagi_2024/config.yaml \
  --model wnc \
  --init-time 2024-09-03T00:00:00 \
  --experiments ctrl,dry20,shear5 \
  --save-era5-benchmark \
  --out-dir ./data

# 不依赖特定个例的自定义区域裁剪推演（可加 --no-tracker 关闭气旋追踪）
wn-runtime rollout \
  --model wn2 \
  --init-time 2024-10-01T00:00:00 \
  --num-members 8 --models-to-use 1 \
  --lead-steps 20 \
  --crop-lat-min 10 --crop-lat-max 50 --crop-lon-min 110 --crop-lon-max 150 \
  --region-tag east_asia --no-tracker \
  --out-dir ./wn_out
```

### 3. 选择性参数冻结与 FGN 概率微调 (`finetune`)

```bash
# 本地快速验证 JAX 参数正则分区、Fair CRPS 梯度反传与 AdamW 更新（无需下载权重）
wn-runtime finetune --synthetic-smoke --max-steps 5

# 在 GPU / TPU 上冻结 GNN+Transformer 主干，使用 Fair CRPS (K=2) 微调输出头并导出 .npz 检查点
wn-runtime finetune \
  --model wnc_mini \
  --trainable-patterns "mesh_to_grid,readout,cyclone" \
  --loss-type crps --num-fgn-samples 2 \
  --learning-rate 1e-4 --max-steps 50 \
  --train-init-times 2024-09-03T00:00:00 \
  --out-dir ./wn_finetune_out
```

详细的跨硬件显存与编译原理请参阅 [docs/hardware_deployment_guide.md](docs/hardware_deployment_guide.md)，微调架构与显存预算请参阅 [docs/finetuning_guide.md](docs/finetuning_guide.md)。

---

## 五、 端到端应用案例 (`examples/`)

- **[Example 01：2024 超强台风“摩羯”（Yagi）快速增强分岔与初值反事实干预](examples/01_typhoon_yagi_2024/README.md)**  
  在 NVIDIA A100/H100 上完成 8 组 32 成员集合推演，定量剥离训练截止年份（`<2024` vs `<2025`）与模型架构（`WeatherNext Cyclones` vs `WeatherNext 2`）效应，检验底层 $850\text{ hPa}$ 球面涡管拉伸与配对水汽/风切变干预的因果响应，并评估华南近海风电切出风险。
- **[Example 02：2024 超强台风“山陀儿”（Krathon）弱引导鞍型场急转向压力测试](examples/02_typhoon_krathon_2024/README.md)**  
  在 GCP Cloud TPU v6e-1 上完成两组 32 成员严格样本外推演，剖析 AI 集合在 500 hPa 鞍型场滞留、$90^\circ$ 急转向登陆台湾高雄及移速偏快引发的欠离散边界。

---

## 六、 开源协议与上游致谢

- 本仓库原创的跨硬件部署/推演/微调引擎、初值干预算子与球面动力学诊断模块采用 **[MIT License](LICENSE)** 开源；分析报告与图件采用 **CC BY 4.0** 许可。
- 上游 `WeatherNext 2` 与 `WeatherNext Cyclones` 模型代码及 `gs://dm_graphcast` 预训练参数遵循 Google DeepMind [weathernext](https://github.com/google-deepmind/weathernext) 官方许可条款（本仓库不二次分发任何上游权重文件）。
- `ARCO-ERA5` 再分析资料遵循 Copernicus C3S 开放数据许可；热带气旋最佳路径资料遵循 NOAA NCEI `IBTrACS v04r01` 公开规范。
