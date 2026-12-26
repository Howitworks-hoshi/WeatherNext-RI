# WeatherNext (`wn-runtime`) Case Study Examples

本目录包含两个基于 `wn_runtime` 框架完成的 $0.25^\circ$、$M=32$ 成员、$120\text{ h}$ 端到端热带气旋应用案例，分别展示了在 **NVIDIA GPU (A100/H100)** 与 **GCP Cloud TPU (v6e-1)** 上的流式集合推演、初值反事实干预与球面动力学后处理流程：

1. **[01_typhoon_yagi_2024/](01_typhoon_yagi_2024/) — 超强台风“摩羯”（Yagi, 2411）快速增强分岔与初值反事实干预（NVIDIA GPU 推演）**
   - 8 组 32 成员集合（256 成员，5,120 积分步）：涵盖 `WeatherNext Cyclones (<2024)` 多起报时次、固定 FGN 种子配对水汽/风切变初值反事实干预（`dry20`、`shear5`、`shear10`）、`<2025` 截止年份消融与通用版 `WeatherNext 2` 跨模型及原生 `100 m` 近海风电风险对照。
2. **[02_typhoon_krathon_2024/](02_typhoon_krathon_2024/) — 超强台风“山陀儿”（Krathon, 2418）弱引导鞍型场 90° 急转向压力测试（Cloud TPU v6e-1 推演）**
   - 2 组 32 成员严格样本外集合（64 成员，1,280 积分步，`v6e-1` 单成员仅需 `~14 s`）：检验气象大模型在 500 hPa 弱引导鞍型场滞留、罕见 $90^\circ$ 急转向登陆台湾高雄与近岸快速衰减流型下的集合离散度与物理边界。

> **数据分层说明**：各案例提炼后的二级诊断与统计表（`.csv` / `.json`）及论文级成稿图（`fig1–fig8`）已直接随案例保存在各自 `results/` 目录下；原始 GB 级三维网格裁剪切片（`.nc`）统一存放于仓库根目录 [data/](../data/README.md)。
