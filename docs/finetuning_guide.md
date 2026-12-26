# WeatherNext (FGN) 微调与训练指南 (`wn_runtime.finetune`)

`WeatherNext 2` 与 `WeatherNext Cyclones` 基于 **函数生成网络（Functional Generative Networks, FGN）** 构建：模型在单步（$6\text{ h}$）自回归转移中接收一个 32 维标准正态随机向量 $z_k \sim \mathcal{N}(0, I_d)$，通过条件层归一化调制全网格物理场的空间协方差，从而在单次前向传播中直接生成空间协调的集合成员。

`src/wn_runtime/finetune.py` 提供了在 **NVIDIA GPU** 与 **Cloud TPU** 上对预训练 WeatherNext 检查点进行微调的完整骨架。

---

## 一、 显存预算与参数分区冻结策略

$0.25^\circ$ 预训练检查点单套参数约 $1.84 \times 10^8$ 个（FP32 约 `701 MB`），内部包含高分辨率网格 $\leftrightarrow$ 二十面体多尺度网格 GNN 以及 24 层 41,216 节点稀疏注意力 Transformer。

根据手头算力规格，可通过 `--trainable-patterns`（正则表达式，匹配 `module_name/param_name`）灵活控制微调粒度：

| 微调模式 | `--trainable-patterns` 示例 | 推荐硬件 | 说明 |
| :--- | :--- | :--- | :--- |
| **输出头 / 解码器微调（推荐起步）** | `"mesh_to_grid,readout,cyclone"` | 单卡 `A100-40GB` / 单芯 `TPU v6e-1 (32GB)` | 冻结 GNN 编码器与 24 层 Mesh Transformer，仅针对区域极值、近地面 `100m` 风场或气旋分箱诊断头分配梯度与 AdamW 状态 |
| **顶层注意力 + 解码器微调** | `"layer_2[0-3],mesh_to_grid,readout"` | `A100-80GB` / `H100-80GB` + `jax.checkpoint` | 解冻末端 4 层网格 Transformer 与输出层，兼顾天气尺度流型修正与单卡显存上限 |
| **全参数微调** | `".*"` | 多卡 `H100` / 多芯 `TPU v6e-4` / `v6e-8` (`--multi-device-pmap`) | 开启 `--precision bf16`（FP32 主权重 + BF16 激活）与默认开启的 `jax.checkpoint` 梯度重计算，跨设备 `jax.lax.pmean` 同步梯度 |

---

## 二、 概率损失函数：无偏 Fair CRPS vs 球面加权 MSE

所有空间损失均按纬度球面面积权重 $w(\phi) = \cos\phi / \overline{\cos\phi}$ 归一化，消除高纬经纬格点加密导致的极区过拟合：

1. **无偏 Fair CRPS（`--loss-type crps --num-fgn-samples K`，$K \ge 2$，默认推荐）**  
   对同一初值独立采样 $K$ 个 FGN 噪声向量 $\{z_1, \dots, z_K\}$，生成预测集合 $\{\hat{y}^{(1)}, \dots, \hat{y}^{(K)}\}$，最小化无偏能量分数估计量：
   $$\mathcal{L}_{\text{CRPS}} = \frac{1}{K}\sum_{k=1}^{K} \mathbb{E}_{\phi,\lambda}\!\left[w(\phi)\,\frac{|\hat{y}^{(k)} - y|}{\sigma_v}\right] - \frac{1}{2 K (K - 1)}\sum_{k \neq k'} \mathbb{E}_{\phi,\lambda}\!\left[w(\phi)\,\frac{|\hat{y}^{(k)} - \hat{y}^{(k')}|}{\sigma_v}\right]$$
   其中第一项约束集合成员贴近真值 $y$，第二项惩罚集合坍缩（欠离散），与 FGN 预训练目标严格一致。
2. **球面面积加权 MSE（`--loss-type mse --num-fgn-samples 1`）**  
   仅需单次前向/反向传播（显存与耗时约为 $K=2$ CRPS 的一半），适合确定性偏差校正或学习率探路。

---

## 三、 使用示例

### 1. 本地 CPU/GPU 冒烟测试（验证梯度链路与参数分区）

```bash
wn-runtime finetune \
  --synthetic-smoke \
  --trainable-patterns "mesh_to_grid,readout" \
  --loss-type crps \
  --num-fgn-samples 2 \
  --max-steps 10 \
  --out-dir ./tmp_ft_smoke
```

### 2. 基于真实 ARCO-ERA5 转移对微调并导出检查点

```bash
wn-runtime finetune \
  --model wnc_mini \
  --base-slot 1 \
  --trainable-patterns "mesh_to_grid,readout,cyclone" \
  --loss-type crps \
  --num-fgn-samples 2 \
  --learning-rate 1e-4 \
  --grad-clip-norm 1.0 \
  --max-steps 50 \
  --train-init-times 2024-09-03T00:00:00 \
  --out-dir ./wn_finetune_out
```

训练完成后，`./wn_finetune_out/` 下将生成标准 `fgn.CheckPoint` 格式的 `.npz` 权重文件及 `finetune_summary.json` 损失曲线记录，可直接替换或加载回 `wn-runtime rollout` 进行 120 h 集合推演验证。
