# 公平对比实验安排（GWHD 2021）

> 目标：所有 baseline 在同一份数据、同一评估口径下可比，结论可直接写进论文。
> 资源：**仅 GPU 6 和 GPU 7**（2 × RTX 3090 24 GB），串行排队。

---

## 一、公平对比协议

### 1.1 五条统一项（硬约束）

| 项 | 设定 | 理由 |
|---|---|---|
| 数据划分 | GWHD 2021 官方 split：train 5,209 / val 1,127 / test 652 | 唯一可复现的划分 |
| 输入分辨率 | **512 × 512** | 原图 1024²，统一 2× 下采样；TasselNetV2 原 224 会额外损失 4.6× 细节，构成系统性劣势 |
| 训练预算 | **60 epochs** | 唯一一个所有方法都已处于或接近的预算；统一后不存在「谁的 schedule 更慷慨」 |
| 权重选取 | **最后 epoch 权重**（`checkpoint_final.pt`），test 只评估一次 | 杜绝用 val 选模型带来的选择性偏差；也顺带解决 csrnet/mcnn 的 `best_MAE.pt` 已被旧清理 bug 删除的问题 |
| 评估 | 同一 652 张 test 图，MAE / RMSE / R² / Bias，配对 Wilcoxon + bootstrap 95% CI | 单 split 下唯一站得住的显著性主张 |

### 1.1b 检测类 baseline 的阈值校准（第六条规定）

框监督方法靠「统计 score ≥ 阈值的框数」转成计数器，**阈值本身就是超参**。固定用 config 默认的 0.25 会把它变成稻草人：FCOS 在 0.25 下平均预测 97.7 个框（GT 43.4），MAE 55.24；同一权重换到 0.40 立刻降到 24.10。

因此协议规定：**阈值只在 val 上按 MAE 最优选定，冻结后再对 test 评估一次**，FCOS 与 YOLO11s 对称适用。工具为 `tools/sweep_score_thr.py`。test 数据从不参与选择，因此 test MAE 仍是干净的留出数。

### 1.2 三条保守偏离（对 baseline 有利，必须写进附录）

| 方法 | 偏离 | 方向 |
|---|---|---|
| TransCrowd-GAP / Token | 保留官方 384 px 输入 + 200 epochs | 训练更久、分辨率更低——**对我们有利**，因此 MAE 12.30/12.63 的差距不是「欠训练」造成的 |
| TasselNetV2 | 输入 512 而非官方 224，patch 仍为 8×8 px（网格 64×64 而非 28×28）；损失取图像级计数 L1，patch 图仅作中间量求和 | patch 尺度与原设定一致，仅网格更密；图像级监督符合原文目标，但**无逐 cell 空间监督**，故能计数不能定位（见 `results.md` §四） |
| P2PNet | 点数 M=256（原文 128），坐标项权重 5e-4 × 512 | GWHD 单图最多 179 个穗，128 个 proposal 不够 |

> 论文写法：*"All methods share the dataset, input resolution, training budget and evaluation protocol. TransCrowd keeps its official 384-px / 200-epoch recipe, which favours the baseline; the comparison is therefore conservative."*

### 1.3 损失函数不统一（也不该统一）

TasselNetV2 用 L1 局部计数、CSRNet/MCNN 用 MSE 密度图、CSNet 用计数 L1、P2PNet 用 CE+坐标 L1、FCOS/YOLO 用分类+回归。**损失是方法定义的一部分**，统一损失等于换掉方法。公平性只体现在数据、预算、评估三处。

---

## 二、主表（9 行）与当前状态

| # | 方法 | 监督 | 表示 | 输入 | epochs | MAE ↓ | 状态 |
|---|---|---|---|---|---|---|---|
| 1 | MCNN | 点 | 密度图 | 512 | 60 | **5.6817** | ✅ 定稿 |
| 2 | CSRNet | 点 | 密度图 | 512 | 60 | **5.2322** | ✅ 定稿 |
| 3 | P2PNet | 点 | 点集 | 512 | 60 | **7.3021** | ✅ 定稿（thr 0.65） |
| 4 | TasselNetV2 | 点 | 局部块计数 | 512 | 60 | **4.5771** | ✅ 定稿（首轮塌缩，已修复重训） |
| 5 | CSNet | 计数 | 标量 | 512 | 60 | **4.2455** | ✅ 定稿（论文 400-epoch 值 3.87） |
| 6 | TransCrowd-GAP | 计数 | 标量 | 384 | 200 | **12.2980** | ✅ 定稿 |
| 7 | TransCrowd-Token | 计数 | 标量 | 384 | 200 | **12.6306** | ✅ 定稿 |
| 8 | FCOS-R50 | 框 | 检测框 | 512 | 60 | **17.4954** | ✅ 定稿（thr 0.47） |
| 9 | YOLO11s | 框 | 检测框 | 512 | 60 | **5.6503** | ✅ 定稿（thr 0.42） |

**9/9 全部定稿。**完整六项指标、显著性检验与图表见 `docs/counting/results.md`，成对检验明细见 `docs/counting/significance.md`。

排名：CSNet 4.2455 ≺ TasselNetV2 4.5771 ≺ CSRNet 5.2322 ≺ YOLO11s 5.6503 ≺ MCNN 5.6817 ≺ P2PNet 7.3021 ≺ TransCrowd 12.2980/12.6306 ≺ FCOS 17.4954。

---

## 三、GPU 6 / 7 串行时间线

启动时间 17:45，两个队列互不依赖：

| 卡 | 顺序 | 任务 | 剩余步数 | 预计耗时 | 完成时刻 |
|---|---|---|---|---|---|
| **6** | 1 | FCOS-R50 续训（step 13,020 → 39,060） | 26,040 | 3.3 h | 21:00 |
| **6** | 2 | P2PNet（从 0） | 39,060 | 5.4 h | 02:25 |
| **6** | 3 | TasselNetV2（从 0） | 39,060 | 4.9 h | 07:15 |
| **7** | 1 | CSNet（从 0，batch 32） | 9,780 | 2.6 h | 20:20 |
| **7** | 2 | YOLO11s 续训（step 6,500 → 19,560） | 13,060 | 8.0 h | 04:20 |

**总墙钟约 13.6 小时**（17:45 启动 → 次日 07:15 全部结束）。

### 实际完成情况

| 任务 | 计划完成 | 实际完成 | 备注 |
|---|---|---|---|
| FCOS-R50 | 21:00 | 21:11 | 39,060 步 |
| P2PNet | 02:25 | 23:57 | 39,060 步 |
| TasselNetV2 | 07:15 | **07:41** | 首轮 03:44 结束时全零塌缩，修复后重训 2h22m |
| CSNet | 20:20 | 20:19 | 9,780 步 |
| YOLO11s | 04:20 | 21:12 | 19,560 步 |

TasselNetV2 的塌缩与修复根因见 `results.md` §四，属于**训练失败而非方法效果**，修复后 test MAE 4.5771。

### 为什么 FCOS 与 YOLO11s 续训而不从头跑

两者都是被中断的 run。MultiStepLR 在 `warmup` 结束后、80% milestone 之前保持**峰值学习率恒定**，而中断点（FCOS 13,020 / YOLO11s 6,500）远早于两个旧预算的 milestone（26,040 / 26,000）。因此 step 1…中断点 在「旧 100/50 epoch」与「新 60 epoch」两种预算下**数值完全相同**，续训等价于从头跑 60 epoch，且省下 ~5.5 小时计算。

### 为什么 CSNet 必须重训

`csnet_gwhd2021_1gpu_bs32/` 里残留上一轮 400-epoch run 的 `checkpoint_step_64800.pt`。`--resume` 会取最大 step（64,800），远大于新预算 9,780，会直接判定「已训练完毕」。因此队列脚本先清空该目录再重训。

---

## 四、每个任务的验收标准

| 任务 | 验收 |
|---|---|
| FCOS-R50 | ① cls loss 从 ~19 单调下降（focal 修复生效）；② test MAE 报出 |
| P2PNet | ① 预测点数均值落在 30–60（GT 43.4）；② val MAE < 8；③ 阈值 0.5 敏感性记入附录 |
| YOLO11s | ① 续训后 step 19,560 正常写出 `checkpoint_final.pt`；② MAE 优于 5.7454 |
| CSNet | ① 稳定到 60 epoch 不崩；② 接近论文值 3.87 量级 |
| TasselNetV2 | ① 单格预测 ≤ 该格 GT 上界 3 倍；② val MAE < 10 |

---

## 五、收尾（已完成）

1. ✅ 9 个模型各跑 `tools/test.py --split test --dump-preds`，逐图预测落在 `outputs/counting_predictions/`；
2. ✅ `tools/analyze_counting_preds.py` 输出 9×9 配对 Wilcoxon + bootstrap 95% CI（`docs/counting/significance.md`）；
3. ✅ 结果汇总 `docs/counting/results.md`；7 张论文图由 `tools/viz_counting_results.py` 生成到 `outputs/figures/counting/`；
4. ⏳ §4 结果分析的正文写作：**同一份框标注降级为「点 → 密度图/点集/局部块计数」和「计数 → 标量」的二维消融**。

## 六、风险

| 风险 | 概率 | 回退 | 结果 |
|---|---|---|---|
| CSNet 60 epoch 明显差于论文 400 epoch（3.87 拿不到） | 高 | 结论改为「同预算下密度图最优」，并说明 400-epoch 不可比 | **已发生**：60 epoch 得 4.2455，已按此口径表述 |
| P2PNet 点集在 512 稠密场景点数不足 | 中 | M 提到 512，或输出 stride 4 | 未触发，M=256 下 MAE 7.3021 |
| TasselNetV2 在 512 下局部计数图过稀疏 | 中 | patch 改 16×16（网格 32×32），附录说明 | **已发生且更严重**：稠密逐 cell L1 + ReLU 死区导致全零塌缩，改图像级 L1 + softplus 后修复 |
| YOLO11s 续训后反而不如 step 6,500 | 低 | 保留 step 6,500 结果，两者都报 | **部分发生**：末轮 10.1982，阈值校准到 0.42 后 5.6503 |
