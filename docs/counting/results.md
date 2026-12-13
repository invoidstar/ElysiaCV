# GWHD 2021 计数基准：最终结果

> 数据：GWHD 2021 官方 split，train 5,209 / val 1,127 / **test 652**。
> 口径：512×512 输入、60 epochs（TransCrowd 用官方 384 px / 200 epochs）、**最后 epoch 权重**、test 只评估一次。
> 每条数字均来自 `tools/test.py --split test --dump-preds` 的逐图预测，可用 `tools/analyze_counting_preds.py` 与 `tools/viz_counting_results.py` 复算。

---

## 一、主表（test 652 张）

| # | 方法 | 监督 | 表示 | 阈值 | MAE ↓ | RMSE ↓ | NAE ↓ | SRE ↓ | Bias | R² ↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **CSNet** | 计数 | 标量 | — | **4.2455** | **6.1949** | **0.1191** | **0.2008** | −1.0597 | **0.9248** |
| 2 | TasselNetV2 | 点 | 局部块计数 | — | 4.5771 | 7.2252 | 0.1259 | 0.2480 | −1.6935 | 0.8977 |
| 3 | CSRNet | 点 | 密度图 | — | 5.2322 | 7.7887 | 0.1535 | 0.2518 | **+0.1094** | 0.8811 |
| 4 | YOLO11s | 框 | 检测框 | 0.42 | 5.6503 | 9.2061 | 0.1461 | 0.2220 | −0.9908 | 0.8340 |
| 5 | MCNN | 点 | 密度图 | — | 5.6817 | 8.2179 | 0.1563 | 0.2700 | −2.0377 | 0.8677 |
| 6 | P2PNet | 点 | 点集 | 0.65 | 7.3021 | 10.7707 | 0.1991 | 0.3721 | −0.8788 | 0.7727 |
| 7 | TransCrowd-GAP | 计数 | 标量 | — | 12.2980 | 16.7656 | 0.4209 | 0.9777 | +1.0053 | 0.4493 |
| 8 | TransCrowd-Token | 计数 | 标量 | — | 12.6306 | 17.6373 | 0.4113 | 1.0139 | −1.4633 | 0.3905 |
| 9 | FCOS-R50 | 框 | 检测框 | 0.47 | 17.4954 | 23.8155 | 0.4621 | 0.6510 | −1.6917 | **−0.1112** |

CSNet 相对次优的 TasselNetV2 低 0.33（7.2%），相对密度图最强的 CSRNet 低 **0.99（18.9%）**。

两点值得单独记录：

- **FCOS 的 R² 为负**（−0.1112），比直接输出均值还差。1–4 px 的目标在 stride 8 特征图上不足 0.5 像素，框监督在该尺度上不仅精度低，连图像间的相对排序都无法保持。这是范式层面的结论，不是调参问题。
- **YOLO11s 的 MAE 低于 MCNN（5.6503 vs 5.6817），但 RMSE 更高（9.2061 vs 8.2179）、R² 更低（0.8340 vs 0.8677）**：它在多数图上更准，却在少数困难图上误差更大，因此 MAE 占优而误差分布更重尾。两者在配对检验中不可区分（p=0.095），不应据 MAE 的高低排序下结论。

## 二、配对显著性（Wilcoxon + 10,000 次 bootstrap 95% CI）

以 CSNet 为基准（ΔMAE = MAE_CSNet − MAE_基线，负值表示 CSNet 更优）：

| 对比 | ΔMAE | 95% CI | p | 判定 |
|---|---|---|---|---|
| vs TasselNetV2 | −0.3317 | [−0.6832, +0.0051] | 0.109 | **不可区分** |
| vs CSRNet | −0.9868 | [−1.3947, −0.5965] | 3.1e−05 | 显著 |
| vs YOLO11s | −1.4048 | [−1.8906, −0.9410] | 4.7e−05 | 显著 |
| vs MCNN | −1.4362 | [−1.8327, −1.0605] | 5.9e−12 | 显著 |
| vs P2PNet | −3.0567 | [−3.5718, −2.5729] | 2.1e−31 | 显著 |
| vs TransCrowd-GAP | −8.0525 | [−8.8596, −7.2654] | 3.2e−72 | 显著 |
| vs TransCrowd-Token | −8.3851 | [−9.2572, −7.5376] | 3.6e−71 | 显著 |
| vs FCOS-R50 | −13.2499 | [−14.3846, −12.1427] | 2.1e−87 | 显著 |

### 等价类

$$\{\text{CSNet},\ \text{TasselNetV2}\} \prec \{\text{CSRNet},\ \text{YOLO11s},\ \text{MCNN}\} \prec \text{P2PNet} \prec \text{TransCrowd} \prec \text{FCOS}$$

类内**并非完全不可区分**：CSRNet 显著优于 MCNN（Δ=−0.4495，CI [−0.8112, −0.0814]，p=0.022），而 YOLO11s 与两者都不可区分。成对检验中的“平局不传递”是正常现象，写论文时**不能**简化成一条全序。

### 可辩护的表述

> CSNet 取得最低误差，并且显著优于全部密度图基线（CSRNet、MCNN）、全部检测基线（YOLO11s、FCOS）、点监督基线（P2PNet）与 Webly 回归基线（TransCrowd）；唯一无法与之区分的是 TasselNetV2 的局部计数回归。

**不能**写“显著优于全部 baseline”：TasselNetV2 就是反例，其 CI 上界 +0.0051 紧贴 0。

## 三、检测器阈值校准

框监督方法以「统计 score ≥ 阈值的框数」计数，阈值是超参。协议要求**仅在 val 上按 MAE 选阈值，冻结后对 test 评估一次**（工具 `tools/sweep_score_thr.py`）。

| 模型 | 默认阈值 | 默认 MAE | val 校准阈值 | 校准后 MAE | 差值 |
|---|---|---|---|---|---|
| P2PNet | 0.50 | 8.2473 | **0.65** | 7.3021 | −0.95 |
| YOLO11s | 0.25 | 10.1982 | **0.42** | 5.6503 | −4.55 |
| FCOS-R50 | 0.25 | 54.8863 | **0.47** | 17.4954 | −37.39 |

三个最优点**全部落在网格内部**，不是撞边界的伪最优；校准后 Bias 收敛到 ±1.7 以内。若按默认阈值上报，三行都会低估模型，FCOS 的 54.89 更是完全不可用。

## 四、TasselNetV2 修复记录（可复现性要求）

首轮训练的 test 预测**全部为 0**（MAE 41.7653 = GT 均值，NAE=SRE=1.0000，Bias=−41.7653，R²=−3.42），属训练失败而非方法效果。根因是两层叠加：

1. **稠密逐 cell L1 不合理**。64×64=4,096 个 cell 对应每图约 42 个头，非空率约 1%；对 4,064 个空 cell，L1 的最优解是精确的 0，其梯度（+1/格）压过有目标的 cell（−1/格）。
2. **末端 ReLU 有死区**。ReLU 在 0 处梯度同样为 0，一旦输出被压到 0 就永久锁死。仅改为图像级 L1 时 loss 仍卡在 41.6（≈GT 均值），证实此层是真正的锁。

修复（`src/elysia_cv/models/counting/tasselnet/`）：

- 损失改为**图像级 L1**（patch 计数之和 vs 图像计数），符合 TasselNet 原文目标；
- 末端激活 ReLU → **softplus**（非负且处处可导）；
- 初始 bias 设为 −4.7，使初始单图计数 37.0（GT 中位数 36.5），避免冷启动偏移。

重训 39,060 步 / 2h22m，val MAE 5.1861，test MAE 4.5771。预测分布正常：652 张图 628 个不同值，std 21.37（GT 22.59），范围 0.7–142.4。

> 附录需说明：我们的 TasselNetV2 采用图像级计数监督，patch 图仅作中间量求和，**没有逐 cell 空间监督**，因此它能准确计数但无法定位。这与 TransCrowd 同属全局计数监督，7.7 个点的差距来自端到端训练 VGG16 与仅训练 CLIP 注意力池化的区别。

## 五、图表索引

| 文件 | 内容 |
|---|---|
| `fig1_main_mae.png` | MAE 与 R² 横向条形图，按表示范式着色 |
| `fig2_scatter_grid.png` | 9 模型 predicted vs ground-truth 散点（含 y=x） |
| `fig3_error_violin.png` | 逐图绝对误差的小提琴+箱线分布 |
| `fig4_forest_delta.png` | 以 CSNet 为基准的 ΔMAE 森林图（bootstrap 95% CI） |
| `fig5_error_by_count.png` | 按 GT 计数分箱的 MAE 增长曲线（分箱样本 30/115/278/217/12） |
| `fig6_qualitative.png` | 4 张典型 test 图的逐模型预测对比 |
| `fig7_training_curves.png` | 各模型 val MAE 随训练步的收敛曲线（默认阈值；CSRNet 日志已丢失，仅 8 条） |
| `fig8_paradigm_grid.png` | 同一张图在四种表示下的输出：GT 点 → CSRNet 密度图 → TasselNetV2 局部计数图 → YOLO11s 检测点 → CSNet 标量（3 行稀疏/中等/密集） |
| `fig9_failure_modes.png` | CSRNet 与 YOLO11s 各自最差的 3 张 test 图及误差 |

`fig8`/`fig9` 需要前向推理，脚本会先用 CSV 里的逐图计数校验进程内结果（检测器容差 ±2 框：阈值附近的框会因 batch 形状改变 cudnn 算法而翻转一两个），对不上就中止，不画图。

生成命令：

```bash
python tools/viz_counting_results.py                     # fig1–fig6，PNG+PDF
python tools/viz_counting_results.py --only fig4_forest_delta
python tools/viz_counting_results.py --with-training-curves   # 追加 fig7
python tools/viz_counting_qualitative.py                 # fig8–fig9，需 GPU
```

全部图均为 PNG(300 dpi) + PDF(矢量、Type-42 字体)。版面检查：文字无重叠、无越界、无缺字，四边留白 ≥4 px。

## 六、局限

1. **单 split**。652 张 test 上的配对检验只对该划分成立；跨 split 的方差未估计。
2. **CSNet 未达论文 400-epoch 的 3.87**。60 epoch 下为 4.2455，属于同预算可比，但绝对差距来自训练预算，需在正文说明。
3. **TasselNetV2 与 CSNet 不可区分**，因此“最优”只能在“与 TasselNetV2 并列最优”的意义上主张。
4. **TransCrowd 保 200 epoch / 384 px**，对其有利，故对比是保守的。
