# WeatherNext-RI：基于集合分岔与初值反事实干预的台风快速增强诊断与预测


## 一、 研究主旨与问题

本项目以 Google DeepMind 台风联合训练概率大模型 **WeatherNext Cyclones** 为主力研究对象，并以同架构通用全球模型 **WeatherNext 2**（均基于函数生成网络 Functional Generative Networks, FGN）作为基准对照，针对热带气旋预报中的重点难点问题——快速增强（Rapid Intensification, RI）开展四阶段递进探究，回应三个核心问题：

1. **基于的问题**  
   热带气旋快速增强阶段的多尺度海气与动力学耦合机制，即天气尺度环境强迫（$200\text{–}850\text{ hPa}$ 垂直风切变、高层辐散流出、中低层水汽输送）如何调制高低层涡旋垂直对齐与低层（$850\text{ hPa}$）涡管拉伸项 $-(\zeta + f)\nabla_h \cdot \mathbf{V}_h$，进而触发内核强度突变。
2. **AI 对本研究的帮助与物理局限**  
   - **正面价值**：FGN 架构可在分钟级生成多成员协调概率集合；集合成员在 RI 窗口期的自然分岔（增强组 vs. 弱增强组）提供了同初值准对照样本，固定 32 维随机噪声向量 $z_m$ 后可进一步开展逐成员配对的初值反事实干预实验。
   - **尺度边界与机制审计**：通用版 WeatherNext 2 受 $0.25^\circ$（约 $28\text{ km}$）网格平滑限制，对超强台风峰值风速存在系统性低估；而融合 IBTrACS 联合训练的 WeatherNext Cyclones 同时输出标定后的台风极值诊断量（$V_{\max}$、$P_{\min}$、RMW、风圈半径）与 13 层三维网格流场。通过跨模型及对照 ERA5、CMA/IBTrACS 基准的联合诊断，本研究定量检验模型报准 RI 究竟源于底层三维涡度动力学结构的改善，还是主要依赖末端诊断头的统计映射。
3. **交叉结合问题**  
   面向琼州海峡与粤西近海风电场的抗台风切出（Cut-out）预警决策。综合利用 WeatherNext Cyclones 标定的**四象限 50/64 kt 暴风圈覆盖概率**与 WeatherNext 2 原生输出的 **$100\text{ m}$ 轮毂高度风场集合**，评估风机超越切出风速（$25\text{ m/s}$）的风险时间曲线并揭示纯网格风在近眼墙处的平滑低估风险，量化提前捕捉 RI 为风机偏航停机争取的调度窗口。

---

## 二、 仓库目录结构

```text
WeatherNext/
├── README.md                     # 项目总览与数据共享规范
├── environment.yml               # Conda / Mamba 统一环境配置文件（conda-forge）
├── pyproject.toml                # Python 包结构与依赖声明
├── configs/
│   └── yagi_2024_exp.yaml        # 台风“摩羯”实验时间窗、裁剪域、干预参数与风电场坐标
├── docs/
│   ├── progress_memory.md        # 项目阶段进展、数据/环境踩坑经验与实验修正备忘录
│   ├── task_requirements.md      # 课程大作业要求整理与考核指标核对表
│   ├── research_plan.md          # 四阶段详细实验方案与动力学/统计口径说明
│   └── literature_notes/
│       └── README.md             # 文献阅读进度表与笔记模板（要求 >= 15 篇中英文文献）
├── data/
│   └── README.md                 # 一级数据（裁剪网格 .nc/.zarr）存放规范与校验码登记
├── src/
│   └── weathernext_ri/           # 球面涡度收支、倾侧算子、风切变与初值反事实干预公共模块
├── scripts/
│   ├── colab/                    # 远端 Colab A100/H100 硬件测速、流式集合推理与区域裁剪脚本
│   ├── gcp/                      # 备选 GCP Cloud TPU v6e-1 环境引导与硬件测速脚本
│   └── local/                    # 本地动力诊断、反事实因果统计与成稿出图脚本
├── tests/                        # 球面微分算子与初值干预算子解析极限/守恒性单元测试
└── results/
    ├── tables/                   # 二级数据：直接入库的轨迹表、基准测速与 SHA256 清单（.csv/.json）
    └── figures/                  # 论文与汇报成稿图（.pdf/.png）
```

---

## 三、 小组协作与两级数据共享规范

为避免超限二进制文件污染 Git 历史，同时降低组员本地环境配置门槛，项目数据实行**两级分层管理**：

- **一级数据（台风区域裁剪三维网格场，`.nc` / `.zarr`，百 MB 至 GB 级）**  
  存放在本地 `data/` 目录（已由 `.gitignore` 自动忽略，严禁直接 `git add`）。由负责云端推理的同学打包上传至本仓库的 **GitHub Releases 附件**（单文件上限 `2 GB`）或团队云盘，并在 [data/README.md](data/README.md) 登记下载链接与 `SHA256` 校验值。
- **二级数据（提炼后的物理诊断与路径强度序列，`.csv` / `.json`，MB 级以内）**  
  由脚本从一级网格场提取后直接提交至 `results/tables/`。负责统计检验、行业风险评估与排版的同学拉取代码库后即可直接读取作图，无需在本地安装大模型推理环境。
- **分支与提交约定**  
  日常开发建议使用功能分支（如 `feat/diagnostics`、`feat/colab-rollout`、`docs/lit-review`）并通过 Pull Request 合并至 `main`；`.ipynb` 文件提交前请清空大图输出，核心可复用逻辑统一沉淀至 `src/weathernext_ri/`。

---

## 四、 本地开发环境快速配置

仓库提供统一的 [environment.yml](environment.yml)（已配置 `conda-forge` 与 `nodefaults` 以避免源冲突，并自动以可编辑模式挂载本地 `src/weathernext_ri` 模块），兼容 Anaconda 与 Miniforge：

```bash
# 使用 Anaconda (conda) 的成员：
conda env create -f environment.yml
conda activate weathernext-ri

# 使用 Miniforge (mamba) 的成员：
mamba env create -f environment.yml
mamba activate weathernext-ri
```


