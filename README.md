# WeatherNext-RI：基于集合分岔与初值反事实干预的台风快速增强诊断与预测


## 一、 研究主旨与问题

本项目以 Google DeepMind 台风联合训练概率大模型 **WeatherNext Cyclones**（`<2024` 严格样本外权重为主力）为研究对象，并以同架构通用全球模型 **WeatherNext 2**（均基于函数生成网络 Functional Generative Networks, FGN）与 `<2025` 同截止年份对照作为消融基准，以 **2024 年第 11 号超强台风“摩羯”（Yagi, 2411）** 为四阶段主线个例，并补充同为 2024 严格样本外的 **第 18 号超强台风“山陀儿”（Krathon, 2418）** 弱引导鞍型场压力测试，回应三个核心问题：

1. **基于的问题**  
   热带气旋快速增强（Rapid Intensification, RI）阶段的多尺度海气与动力学耦合机制，即天气尺度环境强迫（$200\text{–}850\text{ hPa}$ 垂直风切变、高层辐散流出、中低层水汽输送）如何调制高低层涡旋垂直对齐与低层（$850\text{ hPa}$）涡管拉伸项 $-(\zeta + f)\nabla_h \cdot \mathbf{V}_h$，进而触发内核强度突变；以及在弱引导鞍型场滞留、$90^\circ$ 急转向与登陆前近海衰减等高误差流型下，AI 概率集合的预报边界所在。
2. **AI 对本研究的帮助与物理局限**  
   - **正面价值**：FGN 架构可在分钟级生成多成员协调概率集合；集合成员在 RI 窗口期的自然分岔（增强组 vs. 弱增强组）提供了同初值准对照样本，固定 32 维随机噪声向量 $z_m$ 后可进一步开展逐成员配对的初值反事实干预实验。
   - **尺度边界与机制审计**：通用版 WeatherNext 2 受 $0.25^\circ$（约 $28\text{ km}$）网格平滑限制，对超强台风峰值风速存在系统性低估；而融合 IBTrACS 联合训练的 WeatherNext Cyclones 同时输出标定后的台风极值诊断量（$V_{\max}$、$P_{\min}$、RMW、风圈半径）与 13 层三维网格流场。通过跨模型、同截止年份消融及双台风（摩羯 vs. 山陀儿）对照，本研究定量检验模型报准 RI 究竟源于底层三维涡度动力学结构的改善还是诊断头统计映射，并揭示弱引导流型下系统性移速偏快导致的欠离散与“提前登陆摩擦”衰减混杂。
3. **交叉结合问题**  
   面向近海风电场的抗台风切出（Cut-out）预警决策：在“摩羯”个例中综合利用 WeatherNext Cyclones 标定的**四象限 50/64 kt 暴风圈覆盖概率**与 WeatherNext 2 原生输出的 **$100\text{ m}$ 轮毂高度风场集合**，评估琼州海峡与粤西风电场超越切出风速（$25\text{ m/s}$）的风险时间曲线并揭示纯网格风低估与通用版风圈通道塌缩风险；在“山陀儿”个例中进一步对照台湾海峡风电走廊（高雄、云林、彰化），指出弱引导滞留型台风中单时刻概率曲线因移速偏快引发的过早解除警报风险。

---

## 二、 仓库目录结构

```text
WeatherNext/
├── README.md                          # 项目总览、成果索引与数据共享规范
├── environment.yml                    # Conda / Mamba 统一环境配置文件（conda-forge）
├── pyproject.toml                     # Python 包结构与依赖声明
├── configs/
│   ├── yagi_2024_exp.yaml             # 台风“摩羯”实验时间窗、裁剪域、干预参数与风电场坐标
│   └── krathon_2024_exp.yaml          # 台风“山陀儿”样本外压力测试配置与台湾海峡风电点位
├── docs/
│   ├── progress_memory.md             # 项目阶段进展、数据/环境踩坑经验与实验修正备忘录
│   ├── task_requirements.md           # 课程大作业要求整理与考核指标核对表
│   ├── research_plan.md               # 四阶段详细实验方案与动力学/统计口径说明
│   ├── stage4_analysis_report.md      # 台风“摩羯”阶段 1–4 综合定量分析报告
│   ├── krathon_stress_test_report.md  # 台风“山陀儿”压力测试与双台风预报边界分析报告
│   └── literature_notes/
│       └── README.md                  # 文献阅读进度表与笔记模板（要求 >= 15 篇中英文文献）
├── data/
│   └── README.md                      # 一级数据（裁剪网格 .nc）存放规范、网盘链接与 SHA256 登记
├── src/
│   └── weathernext_ri/                # 球面涡度收支、倾侧算子、风切变与初值反事实干预公共模块
├── scripts/
│   ├── colab/                         # 远端 Colab A100/H100 硬件测速、流式集合推理与区域裁剪脚本
│   ├── gcp/                           # GCP Cloud TPU v6e-1 环境引导、硬件测速与山陀儿量产批量脚本
│   └── local/                         # 本地三维动力诊断提取、因果统计检验与论文级出图脚本
├── tests/                             # 球面微分算子与初值干预算子解析极限/守恒性单元测试
└── results/
    ├── tables/                        # 二级数据：入库的轨迹表、诊断汇总表、统计检验表与 SHA256 清单（.csv/.json）
    └── figures/                       # 论文与汇报成稿图（fig1–fig8 的 .pdf/.png 及 Mini 冒烟汇总图）
```

---

## 三、 核心实验进展与成果索引

目前已完成全部 $0.25^\circ$ 正式集合推理（共 **10 组、320 成员、6,400 积分步**）与全链路三维动力/统计分析：

- **主线个例：2024 台风“摩羯”（Yagi, 2411）四阶段全量分析**（8 组 $M=32$ 集合：`WNC <2024` 3 个起报控制组 + `Exp-Dry` / `Exp-Shear5` / `Exp-Shear10` 配对反事实干预 + `WNC <2025` 同截止年份消融 + `WN2 <2025` 跨模型对照）
  - 综合定量分析报告：[docs/stage4_analysis_report.md](docs/stage4_analysis_report.md)
  - 成稿图件（`results/figures/`）：
    - `fig1_stage1_track_intensity_ri.{png,pdf}`：多起报路径、强度与 24 h RI 概率技巧
    - `fig2_stage1_ablation_grid_vs_head.{png,pdf}`：$0.25^\circ$ 网格平滑上限与 `<2024`/`<2025`/`WN2` 三向消融分解
    - `fig3_stage2_bifurcation_dynamics.{png,pdf}`：集合强/弱增强分岔组内动力学链条（切变、倾侧、RMW、眼墙峰值涡度）
    - `fig4_stage3_counterfactual_causal.{png,pdf}`：固定 FGN 种子配对反事实因果效应（ACE）与路径南移—登陆推迟耦合
    - `fig5_stage4_offshore_wind_risk.{png,pdf}`：琼州海峡与粤西近海风电场暴风圈覆盖概率及 $100\text{ m}$ 轮毂风风险评估
    - `fig6_stage2_3_spatial_composites.{png,pdf}`：台风中心相对坐标 $850\text{ hPa}$ 涡管拉伸一波偶极子与反事实二维合成场
- **样本外压力测试：2024 台风“山陀儿”（Krathon, 2418）与双台风对照**（2 组严格样本外 `WNC <2024` $M=32$ 集合：`2024-09-28 12Z` 与 `2024-09-30 00Z`，GCP `TPU v6e-1` 推演）
  - 压力测试与双台风边界报告：[docs/krathon_stress_test_report.md](docs/krathon_stress_test_report.md)
  - 成稿图件（`results/figures/`）：
    - `fig7_krathon_stress_test.{png,pdf}`：山陀儿 $90^\circ$ 急转向路径、双阶段强度演变、滞留移速与物理因子诊断
    - `fig8_krathon_steering_yagi_compare.{png,pdf}`：$500\text{ hPa}$ 鞍型场偏差、双台风路径误差/离散度对比与台湾海峡风电切出风险
- **复现入口**：从一级 `.nc` 提取二级表至生成全部 `fig1–fig8` 的完整命令见 [scripts/local/README.md](scripts/local/README.md)。

---

## 四、 小组协作与两级数据共享规范

为避免超限二进制文件污染 Git 历史，项目数据实行**两级分层管理**：

- **一级数据（台风区域裁剪三维网格场，`.nc` / `.zarr`，百 MB 至 GB 级）**  
  存放在本地 `data/` 目录（已由 `.gitignore` 自动忽略，严禁直接 `git add`）。摩羯与山陀儿全部一级网格切片均已上传至 Google Drive，下载链接与 `SHA256` 校验值见 [data/README.md](data/README.md)。
- **二级数据（提炼后的物理诊断、路径强度与统计检验表，`.csv` / `.json`，MB 级以内）**  
  由脚本从一级网格场提取后直接提交至 `results/tables/`。负责统计检验、行业风险评估与排版时拉取代码库后即可直接读取，无需在本地安装大模型推理环境。（注：用于绘制二维合成图的中间压缩场 `*.npz` 由 `.gitignore` 忽略，如需重绘 `fig6`–`fig8` 可从一级数据重新运行提取脚本生成。）
- **分支与提交约定**  
  日常开发建议使用功能分支（如 `feat/diagnostics`、`feat/colab-rollout`、`docs/lit-review`）并通过 Pull Request 合并至 `main`；`.ipynb` 文件提交前请清空大图输出，核心可复用逻辑统一沉淀至 `src/weathernext_ri/`。

---

## 五、 本地开发环境快速配置

仓库提供统一的 [environment.yml](environment.yml)（已配置 `conda-forge` 与 `nodefaults` 以避免源冲突，并自动以可编辑模式挂载本地 `src/weathernext_ri` 模块），兼容 Anaconda 与 Miniforge：

```bash
# 使用 Anaconda (conda) 的成员：
conda env create -f environment.yml
conda activate weathernext-ri

# 使用 Miniforge (mamba) 的成员：
mamba env create -f environment.yml
mamba activate weathernext-ri
```

---

## 六、 开源协议与第三方资料许可说明

- **原创代码与文档图表**：本仓库原创的球面动力学诊断算子、初值反事实干预算子、统计检验与绘图脚本采用 **[MIT License](LICENSE)** 协议开源；项目分析报告、文献整理文档及自制统计图件采用 **CC BY 4.0**（署名共享）许可。
- **上游气象大模型**：实验所调用的 `WeatherNext Cyclones` 与 `WeatherNext 2` 代码及预训练模型参数遵循 Google DeepMind [weathernext](https://github.com/google-deepmind/weathernext) 官方仓库许可条款（本仓库不打包或二次分发上游预训练权重文件）。
- **气象再分析与观测资料**：`ARCO-ERA5` 再分析资料遵循欧洲中期天气预报中心哥白尼气候变化服务（Copernicus C3S）开放数据许可；热带气旋最佳路径数据遵循美国国家海洋和大气管理局 `NOAA NCEI IBTrACS v04r01` 公开数据使用规范。



